"""Round 6: Final ONE-SHOT locked test_locked_1500 evaluation + paired bootstrap 95% CIs."""
from __future__ import annotations

import argparse
import contextlib
import io
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from pycocotools.coco import COCO
from torch.utils.data import DataLoader

from src.dataset import DroneVehicleEOIRDataset, collate_detection
from src.evaluator import coco_eval_from_results, evaluate_suite, predict_onnx, predict_pytorch
from src.models import build_model
from src.quant_int8 import audit_int8_graph, benchmark_latency_bs1

ROOT = Path(__file__).resolve().parents[1]
SPLITS_DIR = ROOT / "artifacts" / "splits"
RUNS_DIR = ROOT / "runs"


def compute_per_image_f1_50(coco_gt: COCO, preds: list[dict[str, Any]], img_ids: list[int], conf: float = 0.25) -> dict[int, float]:
    """Per-image detection F1@0.50 for fast paired bootstrap significance tests."""
    from collections import defaultdict

    gt_by_img = defaultdict(list)
    for ann in coco_gt.dataset["annotations"]:
        gt_by_img[ann["image_id"]].append((ann["category_id"], ann["bbox"]))

    pr_by_img = defaultdict(list)
    for p in preds:
        if p["score"] >= conf:
            pr_by_img[p["image_id"]].append((p["category_id"], p["bbox"], p["score"]))

    scores: dict[int, float] = {}
    for iid in img_ids:
        gts = gt_by_img[iid]
        prs = sorted(pr_by_img[iid], key=lambda x: -x[2])
        if not gts and not prs:
            scores[iid] = 1.0
            continue
        if not gts or not prs:
            scores[iid] = 0.0
            continue
        matched = [False] * len(gts)
        tp = 0
        for pcat, pb, _ in prs:
            px1, py1, pw, ph = pb
            px2, py2 = px1 + pw, py1 + ph
            best_iou, best_j = 0.0, -1
            for j, (gcat, gb) in enumerate(gts):
                if matched[j] or gcat != pcat:
                    continue
                gx1, gy1, gw, gh = gb
                gx2, gy2 = gx1 + gw, gy1 + gh
                ix1, iy1 = max(px1, gx1), max(py1, gy1)
                ix2, iy2 = min(px2, gx2), min(py2, gy2)
                inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
                union = pw * ph + gw * gh - inter
                iou = inter / max(union, 1e-6)
                if iou > best_iou:
                    best_iou, best_j = iou, j
            if best_iou >= 0.50 and best_j >= 0:
                matched[best_j] = True
                tp += 1
        prec = tp / len(prs)
        rec = tp / len(gts)
        scores[iid] = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    return scores


def paired_bootstrap_ci(
    scores_a: dict[int, float], scores_b: dict[int, float], n_boot: int = 2000, seed: int = 20261202
) -> dict[str, float]:
    """Paired bootstrap 95% CI on mean(B - A) across identical test images."""
    ids = sorted(set(scores_a.keys()) & set(scores_b.keys()))
    a = np.array([scores_a[i] for i in ids], dtype=np.float64)
    b = np.array([scores_b[i] for i in ids], dtype=np.float64)
    diff = b - a
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(ids), size=(n_boot, len(ids)))
    boot_means = diff[idx].mean(axis=1)
    lo, hi = np.percentile(boot_means, [2.5, 97.5])
    p_val = float((boot_means <= 0.0).mean())
    return {
        "mean_a": round(float(a.mean()), 4),
        "mean_b": round(float(b.mean()), 4),
        "delta": round(float(diff.mean()), 4),
        "ci95_lo": round(float(lo), 4),
        "ci95_hi": round(float(hi), 4),
        "p_one_sided": round(p_val, 5),
    }


def eval_pt_model_locked(run_name: str, device: str, save_preds_dir: Path) -> dict[str, Any]:
    ckpt = torch.load(RUNS_DIR / run_name / "best.pt", map_location=device, weights_only=False)
    cfg = ckpt["config"]
    model = build_model(cfg["model_type"], arch=cfg["arch"], nc=5).to(device)
    model.load_state_dict(ckpt.get("ema_state_dict") or ckpt["model_state_dict"])
    model.eval()

    rec_p = SPLITS_DIR / "test_locked_1500.json"
    coco_p = SPLITS_DIR / "test_locked_1500_coco.json"
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        coco_gt = COCO(str(coco_p))
    records = json.loads(rec_p.read_text())
    all_ids = [r["image_id"] for r in records]
    dark_ids = [r["image_id"] for r in records if r["regime"] == "pitch_dark"]
    day_ids = [r["image_id"] for r in records if r["regime"] == "day"]

    out: dict[str, Any] = {"name": run_name, "backend": "pytorch_fp32", "modality": model.modality, "regimes": {}, "per_img_f1": {}}
    for reg in ["clean", "parallax_12px", "eo_dead", "ir_washout"]:
        ds = DroneVehicleEOIRDataset(rec_p, coco_p, modality=model.modality, augment=False, stress_regime=reg)
        ldr = DataLoader(ds, batch_size=32, shuffle=False, num_workers=4, collate_fn=collate_detection)
        preds, ms = predict_pytorch(model, ldr, device=device)
        out["regimes"][reg] = coco_eval_from_results(coco_gt, preds)
        out["regimes"][reg]["ms_per_img"] = ms
        out["per_img_f1"][reg] = compute_per_image_f1_50(coco_gt, preds, all_ids)
        if reg == "clean":
            out["regimes"]["pitch_dark"] = coco_eval_from_results(coco_gt, preds, img_ids=dark_ids)
            out["regimes"]["day"] = coco_eval_from_results(coco_gt, preds, img_ids=day_ids)
            out["per_img_f1"]["pitch_dark"] = compute_per_image_f1_50(coco_gt, preds, dark_ids)
        # Save predictions for visual proof rendering
        (save_preds_dir / f"{run_name}_{reg}.json").write_text(json.dumps(preds))

    core = ["clean", "pitch_dark", "parallax_12px", "eo_dead", "ir_washout"]
    out["operational_robustness_mAP50"] = round(float(np.mean([out["regimes"][k]["mAP50"] for k in core])), 4)
    return out


def eval_onnx_locked(tag: str, onnx_path: Path, modality: str, save_preds_dir: Path) -> dict[str, Any]:
    rec_p = SPLITS_DIR / "test_locked_1500.json"
    coco_p = SPLITS_DIR / "test_locked_1500_coco.json"
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        coco_gt = COCO(str(coco_p))
    records = json.loads(rec_p.read_text())
    all_ids = [r["image_id"] for r in records]
    dark_ids = [r["image_id"] for r in records if r["regime"] == "pitch_dark"]
    day_ids = [r["image_id"] for r in records if r["regime"] == "day"]

    in_ch = 4 if modality == "eoir" else 3
    audit = audit_int8_graph(onnx_path)
    audit["bs1_cpu_ms"] = benchmark_latency_bs1(onnx_path, in_channels=in_ch)

    out: dict[str, Any] = {"name": tag, "backend": "onnx_int8", "modality": modality, "audit": audit, "regimes": {}, "per_img_f1": {}}
    for reg in ["clean", "parallax_12px", "eo_dead", "ir_washout"]:
        ds = DroneVehicleEOIRDataset(rec_p, coco_p, modality=modality, augment=False, stress_regime=reg)
        ldr = DataLoader(ds, batch_size=16, shuffle=False, num_workers=4, collate_fn=collate_detection)
        preds, ms = predict_onnx(onnx_path, ldr, num_threads=8)
        out["regimes"][reg] = coco_eval_from_results(coco_gt, preds)
        out["regimes"][reg]["ms_per_img"] = ms
        out["per_img_f1"][reg] = compute_per_image_f1_50(coco_gt, preds, all_ids)
        if reg == "clean":
            out["regimes"]["pitch_dark"] = coco_eval_from_results(coco_gt, preds, img_ids=dark_ids)
            out["regimes"]["day"] = coco_eval_from_results(coco_gt, preds, img_ids=day_ids)
            out["per_img_f1"]["pitch_dark"] = compute_per_image_f1_50(coco_gt, preds, dark_ids)
        (save_preds_dir / f"{tag}_{reg}.json").write_text(json.dumps(preds))

    core = ["clean", "pitch_dark", "parallax_12px", "eo_dead", "ir_washout"]
    out["operational_robustness_mAP50"] = round(float(np.mean([out["regimes"][k]["mAP50"] for k in core])), 4)
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--models", nargs="*", default=[])
    p.add_argument("--onnx_int8", nargs="*", default=[], help="Pairs of tag:modality:path")
    p.add_argument("--champion", default="M3_gate_eoir_distilled")
    p.add_argument("--out", default="artifacts/locked_test_results.json")
    args = p.parse_args()

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    save_preds_dir = ROOT / "artifacts" / "locked_test_preds"
    save_preds_dir.mkdir(parents=True, exist_ok=True)

    # Load existing results if appending across chunks
    out_path = ROOT / args.out
    if out_path.exists():
        data = json.loads(out_path.read_text())
    else:
        data = {"split": "test_locked_1500", "models": {}, "bootstrap_vs_champion": {}}

    f1_cache_path = ROOT / "artifacts" / "locked_test_f1_cache.json"
    f1_cache = json.loads(f1_cache_path.read_text()) if f1_cache_path.exists() else {}

    t0 = time.perf_counter()
    for name in args.models:
        print(f"=== LOCKED TEST (PyTorch FP32): {name} ===", flush=True)
        res = eval_pt_model_locked(name, device=device, save_preds_dir=save_preds_dir)
        f1_cache[name] = {reg: {str(k): v for k, v in d.items()} for reg, d in res.pop("per_img_f1").items()}
        data["models"][name] = res
        r = res["regimes"]
        print(
            f"  -> clean={r['clean']['mAP50']:.4f} dark={r['pitch_dark']['mAP50']:.4f} day={r['day']['mAP50']:.4f} "
            f"small={r['clean']['AP_small']:.4f} par={r['parallax_12px']['mAP50']:.4f} "
            f"eo_dead={r['eo_dead']['mAP50']:.4f} ir_wash={r['ir_washout']['mAP50']:.4f} | OpRob={res['operational_robustness_mAP50']:.4f}",
            flush=True,
        )

    for spec in args.onnx_int8:
        tag, mod, path_str = spec.split(":", 2)
        print(f"=== LOCKED TEST (ONNX INT8): {tag} ===", flush=True)
        res = eval_onnx_locked(tag, Path(path_str), mod, save_preds_dir=save_preds_dir)
        f1_cache[tag] = {reg: {str(k): v for k, v in d.items()} for reg, d in res.pop("per_img_f1").items()}
        data["models"][tag] = res
        r = res["regimes"]
        print(
            f"  -> clean={r['clean']['mAP50']:.4f} dark={r['pitch_dark']['mAP50']:.4f} par={r['parallax_12px']['mAP50']:.4f} "
            f"eo_dead={r['eo_dead']['mAP50']:.4f} ir_wash={r['ir_washout']['mAP50']:.4f} | OpRob={res['operational_robustness_mAP50']:.4f}",
            flush=True,
        )

    # Compute paired bootstrap 95% CIs vs champion whenever champion is present
    if args.champion in f1_cache:
        champ_f1 = f1_cache[args.champion]
        for other, other_f1 in f1_cache.items():
            if other == args.champion:
                continue
            ci_map = {}
            for reg in ["clean", "pitch_dark", "parallax_12px", "eo_dead", "ir_washout"]:
                if reg in champ_f1 and reg in other_f1:
                    sa = {int(k): v for k, v in other_f1[reg].items()}
                    sb = {int(k): v for k, v in champ_f1[reg].items()}
                    ci_map[reg] = paired_bootstrap_ci(sa, sb)
            data["bootstrap_vs_champion"][other] = ci_map

    f1_cache_path.write_text(json.dumps(f1_cache))
    out_path.write_text(json.dumps(data, indent=2))
    print(f"Updated {out_path} in {time.perf_counter() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
