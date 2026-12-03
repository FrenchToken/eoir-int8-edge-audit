"""
Track 2 — Official Full DroneVehicle Test Evaluation (8,980 pairs, 159,616 vehicles)
+ 100x Thermal INT8 Gatekeeper (90 labels = 1% of 8,980, 1,000 draws).
"""
from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from torch.utils.data import DataLoader

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from src.dataset import DroneVehicleEOIRDataset, collate_detection
from src.evaluator import evaluate_suite
from dv_int8_controlled import compute_coco_preds_disagreement, predict_onnx_fast
from ltdv2_gatekeeper_eval import (
    PrecomputedModelMatches,
    allocate_month_budgets,
    calibrate_pps_probs,
    systematic_pps_sample,
    weighted_ap50_subset,
)
from train_dv_cuda import remap_records_paths

DV_REGIMES = ["pitch_dark", "night", "dusk", "day"]
DV_REGIME_TO_IDX = {r: i for i, r in enumerate(DV_REGIMES)}


def coco_to_uid_dict(coco_gt_path: Path, preds_list: list[dict[str, Any]] | None = None) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    coco = json.loads(coco_gt_path.read_text())
    targets: dict[str, dict[str, Any]] = {}
    for im in coco["images"]:
        targets[str(int(im["id"]))] = {"boxes": [], "labels": []}
    for a in coco["annotations"]:
        uid = str(int(a["image_id"]))
        x, y, w, h = a["bbox"]
        targets[uid]["boxes"].append([x, y, x + w, y + h])
        targets[uid]["labels"].append(int(a["category_id"]))

    preds: dict[str, dict[str, Any]] = {u: {"boxes": [], "scores": [], "labels": []} for u in targets}
    if preds_list is not None:
        for r in preds_list:
            uid = str(int(r["image_id"]))
            if uid not in preds:
                continue
            x, y, w, h = r["bbox"]
            preds[uid]["boxes"].append([x, y, x + w, y + h])
            preds[uid]["scores"].append(float(r["score"]))
            preds[uid]["labels"].append(int(r["category_id"]))
    return targets, preds


def compute_dv_regime_score(
    pm: PrecomputedModelMatches,
    reg_ids: np.ndarray,
    sample_indices: np.ndarray,
    sample_weights: np.ndarray,
) -> dict[str, Any]:
    pooled, _ = weighted_ap50_subset(pm, sample_indices, sample_weights)
    s_regs = reg_ids[sample_indices]
    per_reg = {}
    vals = []
    for r_idx, r_name in enumerate(DV_REGIMES):
        mask = s_regs == r_idx
        ap = weighted_ap50_subset(pm, sample_indices[mask], sample_weights[mask])[0] if mask.any() else 0.0
        per_reg[r_name] = ap
        vals.append(ap)
    mean_r = float(np.mean(vals))
    cv = float(np.std(vals, ddof=1) / mean_r) if mean_r > 1e-12 else 1.0
    bal = float((1.0 - cv) * pooled)
    return {"pooled_ap50": pooled, "per_regime_ap50": per_reg, "regime_cv": cv, "balanced_score": bal}


def run_dv_gatekeeper(
    uids: list[str],
    reg_ids: np.ndarray,
    pm0: PrecomputedModelMatches,
    pm1: PrecomputedModelMatches,
    dis: np.ndarray,
    budget: int = 90,
    n_draws: int = 1000,
    seed: int = 20261202,
) -> dict[str, Any]:
    n = len(uids)
    all_idx = np.arange(n, dtype=np.int32)
    ones = np.ones(n, dtype=np.float64)
    full0 = compute_dv_regime_score(pm0, reg_ids, all_idx, ones)
    full1 = compute_dv_regime_score(pm1, reg_ids, all_idx, ones)
    true_delta_ap50 = full1["pooled_ap50"] - full0["pooled_ap50"]
    true_delta_bal = full1["balanced_score"] - full0["balanced_score"]

    reg_indices = [np.where(reg_ids == r)[0] for r in range(len(DV_REGIMES))]
    reg_counts = np.array([len(ix) for ix in reg_indices], dtype=np.int32)
    reg_budgets = allocate_month_budgets(reg_counts, budget, mode="balanced")

    dis_score = np.power(np.maximum(dis, 0.0), 0.75)
    global_probs = calibrate_pps_probs(dis_score, budget, min_floor_ratio=0.20)
    reg_pps_probs = [calibrate_pps_probs(dis_score[reg_indices[r]], int(reg_budgets[r]), min_floor_ratio=0.20) for r in range(len(DV_REGIMES))]

    methods = [
        "ours_regime_strat_disagreement_ht",
        "uniform_frames",
        "regime_strat_random",
        "unweighted_disagreement",
        "zero_label_guess",
    ]
    out: dict[str, Any] = {
        "budget": budget,
        "n_images": n,
        "n_draws": n_draws,
        "true_delta_pooled_ap50": round(true_delta_ap50, 6),
        "true_delta_balanced": round(true_delta_bal, 6),
        "methods": {},
    }

    for m_idx, meth in enumerate(methods):
        rng = np.random.default_rng(seed + 100 * m_idx)
        if meth == "zero_label_guess":
            err_ap = abs(0.0 - true_delta_ap50)
            err_bal = abs(0.0 - true_delta_bal)
            out["methods"][meth] = {
                "pooled_ap50": {"rmse": round(err_ap, 6), "p95_abs_err": round(err_ap, 6), "fail_rate_0_010": 1.0 if err_ap > 0.010 else 0.0},
                "balanced": {"rmse": round(err_bal, 6), "p95_abs_err": round(err_bal, 6), "fail_rate_0_010": 1.0 if err_bal > 0.010 else 0.0},
            }
            continue

        d_ap = np.empty(n_draws, dtype=np.float64)
        d_bal = np.empty(n_draws, dtype=np.float64)
        for d in range(n_draws):
            if meth == "uniform_frames":
                s_idx = rng.choice(n, size=budget, replace=False)
                s_w = np.full(len(s_idx), n / float(budget), dtype=np.float64)
            elif meth == "regime_strat_random":
                all_i, all_w = [], []
                for r in range(len(DV_REGIMES)):
                    br = int(reg_budgets[r])
                    ch = rng.choice(reg_indices[r], size=br, replace=False)
                    all_i.append(ch)
                    all_w.append(np.full(br, len(reg_indices[r]) / float(br), dtype=np.float64))
                s_idx = np.concatenate(all_i)
                s_w = np.concatenate(all_w)
            elif meth == "unweighted_disagreement":
                s_idx, _ = systematic_pps_sample(all_idx, global_probs, None, rng)
                s_w = np.ones(len(s_idx), dtype=np.float64)
            elif meth == "ours_regime_strat_disagreement_ht":
                all_i, all_w = [], []
                for r in range(len(DV_REGIMES)):
                    ch, cp = systematic_pps_sample(reg_indices[r], reg_pps_probs[r], None, rng)
                    all_i.append(ch)
                    all_w.append(1.0 / cp)
                s_idx = np.concatenate(all_i)
                s_w = np.concatenate(all_w)
            else:
                raise ValueError(meth)
            r0 = compute_dv_regime_score(pm0, reg_ids, s_idx, s_w)
            r1 = compute_dv_regime_score(pm1, reg_ids, s_idx, s_w)
            d_ap[d] = r1["pooled_ap50"] - r0["pooled_ap50"]
            d_bal[d] = r1["balanced_score"] - r0["balanced_score"]

        e_ap = np.abs(d_ap - true_delta_ap50)
        e_bal = np.abs(d_bal - true_delta_bal)
        out["methods"][meth] = {
            "pooled_ap50": {
                "mean_est": round(float(d_ap.mean()), 6),
                "bias": round(float(d_ap.mean() - true_delta_ap50), 6),
                "rmse": round(float(np.sqrt(np.mean((d_ap - true_delta_ap50) ** 2))), 6),
                "p95_abs_err": round(float(np.percentile(e_ap, 95)), 6),
                "fail_rate_0_010": round(float(np.mean(e_ap > 0.010)), 4),
            },
            "balanced": {
                "mean_est": round(float(d_bal.mean()), 6),
                "bias": round(float(d_bal.mean() - true_delta_bal), 6),
                "rmse": round(float(np.sqrt(np.mean((d_bal - true_delta_bal) ** 2))), 6),
                "p95_abs_err": round(float(np.percentile(e_bal, 95)), 6),
                "fail_rate_0_010": round(float(np.mean(e_bal > 0.010)), 4),
            },
        }
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--models_json", required=True, help="JSON mapping model_key -> {onnx_path, modality}")
    p.add_argument("--data_dir", required=True)
    p.add_argument("--splits_dir", required=True)
    p.add_argument("--out_dir", required=True)
    p.add_argument("--n_draws", type=int, default=1000)
    args = p.parse_args()

    data_dir = Path(args.data_dir)
    splits_dir = Path(args.splits_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    preds_dir = out_dir / "test_8980_preds"
    preds_dir.mkdir(parents=True, exist_ok=True)

    test_rec = remap_records_paths(splits_dir / "test_8980.json", data_dir, out_dir / "_remapped_test_8980.json")
    test_coco = splits_dir / "test_8980_coco.json"

    models_spec = json.loads(Path(args.models_json).read_text())
    all_results: dict[str, Any] = {"split": "test_8980", "models": {}}

    for mkey, spec in models_spec.items():
        onnx_p = Path(spec["onnx_path"])
        mod = spec["modality"]
        regs = spec.get("regimes", ["clean", "parallax_12px", "eo_dead", "ir_washout"])
        clean_preds_path = preds_dir / f"{mkey}_clean.json"
        t0 = time.time()
        print(f"\nEvaluating {mkey} ({onnx_p.name}) on full test_8980 ({regs})...", flush=True)
        res = evaluate_suite(
            lambda l, p=onnx_p: predict_onnx_fast(p, l),
            test_rec,
            test_coco,
            modality=mod,
            regimes=regs,
            batch_size=16,
            num_workers=2,
            save_clean_preds_path=clean_preds_path,
        )
        gc.collect()
        res["eval_sec"] = round(time.time() - t0, 1)
        res["onnx_path"] = str(onnx_p)
        all_results["models"][mkey] = res
        print(
            f"[{mkey}] clean={res['regimes']['clean']['mAP50']:.4f} day={res['regimes']['day']['mAP50']:.4f} "
            f"dark={res['regimes']['pitch_dark']['mAP50']:.4f} "
            f"parallax={res['regimes'].get('parallax_12px', {}).get('mAP50', 0):.4f} "
            f"eo_dead={res['regimes'].get('eo_dead', {}).get('mAP50', 0):.4f} "
            f"ir_wash={res['regimes'].get('ir_washout', {}).get('mAP50', 0):.4f} "
            f"OpRob={res['operational_robustness_mAP50']:.4f} ({res['eval_sec']}s)",
            flush=True,
        )
        # Checkpoint after every model
        (out_dir / "dv_test_8980_results.json").write_text(json.dumps(all_results, indent=2))

    # Run 100x Gatekeeper (90 labels = 1% of 8,980, 1,000 draws) on GateEOIR FP32 vs INT8 variants!
    recs = json.loads(test_rec.read_text())
    uids = sorted(str(int(r["image_id"])) for r in recs)
    reg_map = {str(int(r["image_id"])): DV_REGIME_TO_IDX[r["regime"]] for r in recs}
    reg_ids = np.array([reg_map[u] for u in uids], dtype=np.int32)
    img_ids_int = [int(u) for u in uids]

    gk_pairs = [
        ("gate_int8_strat_vs_fp32", "GateEOIR_full_FP32", "GateEOIR_full_INT8_strat256"),
        ("gate_int8_selfrepair_vs_fp32", "GateEOIR_full_FP32", "GateEOIR_full_INT8_selfrepair256"),
        ("gate_int8_bad_vs_fp32", "GateEOIR_full_FP32", "GateEOIR_full_INT8_bad"),
        ("gate_identical_control", "GateEOIR_full_FP32", "GateEOIR_full_FP32"),
    ]
    targets_dict, _ = coco_to_uid_dict(test_coco, None)
    pm_cache: dict[str, PrecomputedModelMatches] = {}
    raw_preds_cache: dict[str, list[dict[str, Any]]] = {}

    def get_pm(k: str) -> PrecomputedModelMatches:
        if k not in pm_cache:
            raw = json.loads((preds_dir / f"{k}_clean.json").read_text())
            raw_preds_cache[k] = raw
            _, pdict = coco_to_uid_dict(test_coco, raw)
            pm_cache[k] = PrecomputedModelMatches(uids, pdict, targets_dict, classes=[1, 2, 3, 4, 5], iou_thr=0.50, max_det=100)
        return pm_cache[k]

    gk_results: dict[str, Any] = {}
    for pk, m0, m1 in gk_pairs:
        if not (preds_dir / f"{m0}_clean.json").exists() or not (preds_dir / f"{m1}_clean.json").exists():
            continue
        pm0 = get_pm(m0)
        pm1 = get_pm(m1)
        dis_map = compute_coco_preds_disagreement(img_ids_int, raw_preds_cache[m0], raw_preds_cache[m1])
        dis_arr = np.array([dis_map[i] for i in img_ids_int], dtype=np.float64)
        gk = run_dv_gatekeeper(uids, reg_ids, pm0, pm1, dis_arr, budget=90, n_draws=args.n_draws)
        gk_results[pk] = gk
        ours = gk["methods"]["ours_regime_strat_disagreement_ht"]
        unif = gk["methods"]["uniform_frames"]
        print(
            f"\n[DV Gatekeeper 90 labels | {pk}] true_dAP50={gk['true_delta_pooled_ap50']:+.4f} "
            f"| Ours fail>0.01={ours['pooled_ap50']['fail_rate_0_010']*100:.1f}% (RMSE={ours['pooled_ap50']['rmse']:.4f}) "
            f"| Unif fail>0.01={unif['pooled_ap50']['fail_rate_0_010']*100:.1f}% (RMSE={unif['pooled_ap50']['rmse']:.4f})",
            flush=True,
        )

    (out_dir / "dv_gatekeeper_90_results.json").write_text(json.dumps(gk_results, indent=2))
    print(f"Saved DroneVehicle 100x Gatekeeper results to {out_dir / 'dv_gatekeeper_90_results.json'}", flush=True)


if __name__ == "__main__":
    main()
