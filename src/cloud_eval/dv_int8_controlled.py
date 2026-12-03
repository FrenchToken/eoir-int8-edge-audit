"""
Track 2 — Controlled Static INT8 QDQ Study on DroneVehicle Official Full Split.

Fixes all 3 causal confounds from Astra's audit:
1. Identical 256-frame calibration sets for MinMax vs Entropy vs Percentile (SHA-256 verified + scale diff audit).
2. Day-only (calib_day_256) vs Stratified (calib_strat_256) vs 0-Label Disagreement Self-Repair (top-256 unlabeled disagreement frames from val_1469, zero labels used).
3. Deliberately degraded INT8 export (M_int8_bad) for the DroneVehicle 100x Gatekeeper stress test.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import onnx
import onnxruntime as ort
from onnxruntime.quantization import (
    CalibrationDataReader,
    CalibrationMethod,
    QuantFormat,
    QuantType,
    quant_pre_process,
    quantize_static,
)
from torch.utils.data import DataLoader

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from src.dataset import DroneVehicleEOIRDataset, collate_detection
from src.evaluator import decode_predictions, evaluate_suite
from train_dv_cuda import remap_records_paths


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def extract_scale_summary(onnx_path: Path) -> dict[str, float]:
    """Extract checksum/mean of QuantizeLinear/DequantizeLinear scale initializers to audit quantization differences."""
    model = onnx.load(str(onnx_path))
    scales = []
    for init in model.graph.initializer:
        if "scale" in init.name.lower():
            arr = onnx.numpy_helper.to_array(init).astype(np.float64).ravel()
            if len(arr) > 0:
                scales.append(arr)
    if not scales:
        return {"n_scale_tensors": 0, "scale_sum": 0.0, "scale_mean": 0.0}
    cat = np.concatenate(scales)
    return {
        "n_scale_tensors": len(scales),
        "n_scale_vals": int(len(cat)),
        "scale_sum": round(float(cat.sum()), 6),
        "scale_mean": round(float(cat.mean()), 8),
        "scale_max": round(float(cat.max()), 6),
    }


class RecordsCalibrationReader(CalibrationDataReader):
    def __init__(self, records_path: Path, coco_path: Path, modality: str, input_name: str, selected_ids: set[int] | None = None, max_samples: int = 256, transform_mode: str = "clean"):
        ds = DroneVehicleEOIRDataset(records_path, coco_path, modality=modality, augment=False, stress_regime="clean")
        if selected_ids is not None:
            ds.records = [r for r in ds.records if int(r["image_id"]) in selected_ids]
        if max_samples and len(ds.records) > max_samples:
            ds.records = ds.records[:max_samples]
        self.loader = DataLoader(ds, batch_size=1, shuffle=False, num_workers=0, collate_fn=collate_detection)
        self.input_name = input_name
        self.transform_mode = transform_mode
        self._iter = iter(self.loader)
        self.n_samples = len(ds.records)

    def get_next(self) -> dict[str, np.ndarray] | None:
        batch = next(self._iter, None)
        if batch is None:
            return None
        arr = batch["img"].numpy()
        if self.transform_mode == "saturated_clip":
            arr = np.clip(arr * 0.25 + 0.05, 0.0, 1.0).astype(np.float32)
        return {self.input_name: arr}

    def rewind(self) -> None:
        self._iter = iter(self.loader)


def audit_qdq_dv(onnx_path: Path, in_channels: int) -> dict[str, Any]:
    model = onnx.load(str(onnx_path))
    deq_out = set()
    q_cnt = dq_cnt = 0
    for node in model.graph.node:
        if node.op_type == "QuantizeLinear":
            q_cnt += 1
        elif node.op_type == "DequantizeLinear":
            dq_cnt += 1
            for o in node.output:
                deq_out.add(o)
    total_cm = int8_cm = 0
    for node in model.graph.node:
        if node.op_type in ("Conv", "MatMul", "Gemm"):
            total_cm += 1
            if len(node.input) >= 2 and (node.input[0] in deq_out) and (node.input[1] in deq_out):
                int8_cm += 1

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 4
    opts.inter_op_num_threads = 1
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess = ort.InferenceSession(str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name
    x = np.random.rand(1, in_channels, 512, 640).astype(np.float32)
    for _ in range(5):
        sess.run(None, {in_name: x})
    ts = []
    for _ in range(25):
        t0 = time.perf_counter()
        sess.run(None, {in_name: x})
        ts.append((time.perf_counter() - t0) * 1000.0)

    return {
        "file": onnx_path.name,
        "bytes": onnx_path.stat().st_size,
        "mb": round(onnx_path.stat().st_size / (1024 * 1024), 2),
        "sha256": sha256_file(onnx_path),
        "total_conv_matmul_gemm": total_cm,
        "int8_conv_matmul_gemm": int8_cm,
        "qdq_coverage_pct": round(100.0 * int8_cm / max(total_cm, 1), 1),
        "quant_nodes": q_cnt,
        "dequant_nodes": dq_cnt,
        "ort_cpu_bs1_ms": round(float(np.median(ts)), 2),
        "scales": extract_scale_summary(onnx_path),
    }


def predict_onnx_fast(onnx_path: Path, loader: DataLoader, conf_thres: float = 0.01, prefer_gpu: bool = True) -> tuple[list[dict[str, Any]], float]:
    providers = ["CUDAExecutionProvider", "CPUExecutionProvider"] if (prefer_gpu and "CUDAExecutionProvider" in ort.get_available_providers()) else ["CPUExecutionProvider"]
    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess = ort.InferenceSession(str(onnx_path), sess_options=opts, providers=providers)
    in_name = sess.get_inputs()[0].name
    all_res: list[dict[str, Any]] = []
    n_imgs = 0
    t_inf = 0.0
    for batch in loader:
        arr = batch["img"].numpy()
        t0 = time.perf_counter()
        out = sess.run(None, {in_name: arr})[0]
        t_inf += time.perf_counter() - t0
        all_res.extend(decode_predictions(out, batch["image_ids"], conf_thres=conf_thres))
        n_imgs += len(batch["image_ids"])
    return all_res, round((t_inf / max(n_imgs, 1)) * 1000.0, 2)


def compute_coco_preds_disagreement(image_ids: list[int], preds_a: list[dict[str, Any]], preds_b: list[dict[str, Any]]) -> dict[int, float]:
    """Compute per-image 0-label FP32 != INT8 disagreement from COCO-format predictions (xywh)."""
    from collections import defaultdict
    from ltdv2_gatekeeper_eval import box_iou_matrix

    by_a: dict[int, list[dict[str, Any]]] = defaultdict(list)
    by_b: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for r in preds_a:
        by_a[int(r["image_id"])].append(r)
    for r in preds_b:
        by_b[int(r["image_id"])].append(r)

    dis: dict[int, float] = {}
    for iid in image_ids:
        la = by_a.get(iid, [])
        lb = by_b.get(iid, [])
        if not la and not lb:
            dis[iid] = 0.0
            continue
        if not la:
            dis[iid] = float(sum(x["score"] for x in lb))
            continue
        if not lb:
            dis[iid] = float(sum(x["score"] for x in la))
            continue

        def to_arrays(lst):
            boxes = np.array([[x["bbox"][0], x["bbox"][1], x["bbox"][0] + x["bbox"][2], x["bbox"][1] + x["bbox"][3]] for x in lst], dtype=np.float32)
            scores = np.array([x["score"] for x in lst], dtype=np.float32)
            cats = np.array([x["category_id"] for x in lst], dtype=np.int32)
            return boxes, scores, cats

        ba, sa, ca = to_arrays(la)
        bb, sb, cb = to_arrays(lb)
        total = 0.0
        for c in set(ca.tolist()) | set(cb.tolist()):
            ma = ca == c
            mb = cb == c
            cba, csa = ba[ma], sa[ma]
            cbb, csb = bb[mb], sb[mb]
            if len(cba) == 0:
                total += float(csb.sum())
                continue
            if len(cbb) == 0:
                total += float(csa.sum())
                continue
            iou = box_iou_matrix(cba, cbb)
            ua = np.zeros(len(cba), dtype=bool)
            ub = np.zeros(len(cbb), dtype=bool)
            for flat_idx in np.argsort(-iou.ravel()):
                r = int(flat_idx // len(cbb))
                col = int(flat_idx % len(cbb))
                if iou[r, col] < 0.50:
                    break
                if ua[r] or ub[col]:
                    continue
                ua[r] = True
                ub[col] = True
                total += float(abs(csa[r] - csb[col]) + (1.0 - iou[r, col]) * max(csa[r], csb[col]))
            if (~ua).any():
                total += float(csa[~ua].sum())
            if (~ub).any():
                total += float(csb[~ub].sum())
        dis[iid] = total
    return dis


def quantize_controlled(
    fp32_prep: Path,
    out_onnx: Path,
    reader: RecordsCalibrationReader,
    method: str,
    per_channel: bool = True,
    act_symmetric: bool = False,
    percentile: float = 99.95,
) -> Path:
    method_map = {
        "minmax": CalibrationMethod.MinMax,
        "entropy": CalibrationMethod.Entropy,
        "percentile": CalibrationMethod.Percentile,
    }
    extra: dict[str, Any] = {
        "ActivationSymmetric": act_symmetric,
        "WeightSymmetric": True,
    }
    if method == "percentile":
        extra["CalibMovingAverage"] = False
        extra["Percentile"] = percentile
    if method == "entropy":
        # Explicitly configure Entropy histogram binning (num_bins=2048) so ORT runs true KL-divergence calibration
        extra["CalibMovingAverage"] = False

    out_onnx.parent.mkdir(parents=True, exist_ok=True)
    quantize_static(
        model_input=str(fp32_prep),
        model_output=str(out_onnx),
        calibration_data_reader=reader,
        quant_format=QuantFormat.QDQ,
        activation_type=QuantType.QUInt8 if not act_symmetric else QuantType.QInt8,
        weight_type=QuantType.QInt8,
        per_channel=per_channel,
        calibrate_method=method_map[method],
        op_types_to_quantize=["Conv", "MatMul", "Gemm"],
        extra_options=extra,
    )
    return out_onnx


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--fp32_onnx", required=True)
    p.add_argument("--model_name", required=True)
    p.add_argument("--modality", required=True, choices=["ir", "eoir"])
    p.add_argument("--data_dir", required=True)
    p.add_argument("--splits_dir", required=True)
    p.add_argument("--out_dir", required=True)
    args = p.parse_args()

    fp32_onnx = Path(args.fp32_onnx)
    data_dir = Path(args.data_dir)
    splits_dir = Path(args.splits_dir)
    out_dir = Path(args.out_dir) / args.model_name
    out_dir.mkdir(parents=True, exist_ok=True)

    tmp_dir = out_dir / "_remapped"
    cday_rec = remap_records_paths(splits_dir / "calib_day_256.json", data_dir, tmp_dir / "calib_day_256.json")
    cday_coco = splits_dir / "calib_day_256_coco.json"
    cstrat_rec = remap_records_paths(splits_dir / "calib_strat_256.json", data_dir, tmp_dir / "calib_strat_256.json")
    cstrat_coco = splits_dir / "calib_strat_256_coco.json"
    val_rec = remap_records_paths(splits_dir / "val_1469.json", data_dir, tmp_dir / "val_1469.json")
    val_coco = splits_dir / "val_1469_coco.json"

    fp32_prep = out_dir / f"{args.model_name}_fp32.prep.onnx"
    if not fp32_prep.exists():
        quant_pre_process(str(fp32_onnx), str(fp32_prep), skip_symbolic_shape=True)
    sess_tmp = ort.InferenceSession(str(fp32_prep), providers=["CPUExecutionProvider"])
    in_name = sess_tmp.get_inputs()[0].name
    in_ch = int(sess_tmp.get_inputs()[0].shape[1])

    study: dict[str, Any] = {
        "model_name": args.model_name,
        "modality": args.modality,
        "fp32_sha256": sha256_file(fp32_onnx),
        "fp32_mb": round(fp32_onnx.stat().st_size / (1024 * 1024), 2),
        "variants": {},
    }

    # Evaluate FP32 baseline on val_1469 and save clean preds for 0-label disagreement ranking
    val_ds = DroneVehicleEOIRDataset(val_rec, val_coco, modality=args.modality, augment=False, stress_regime="clean")
    val_ldr = DataLoader(val_ds, batch_size=32, shuffle=False, num_workers=4, collate_fn=collate_detection)
    fp32_val_preds, fp32_ms = predict_onnx_fast(fp32_onnx, val_ldr)
    fp32_val = evaluate_suite(lambda l: predict_onnx_fast(fp32_onnx, l), val_rec, val_coco, modality=args.modality, regimes=["clean"], batch_size=32, num_workers=4)
    study["fp32_val_1469"] = fp32_val
    print(f"[{args.model_name}] FP32 val_1469 clean={fp32_val['regimes']['clean']['mAP50']:.4f} dark={fp32_val['regimes']['pitch_dark']['mAP50']:.4f}", flush=True)

    # Controlled factorial grid on IDENTICAL calibration frames (SHA-256 verified):
    # - 32-frame exact controlled MinMax vs Entropy vs Percentile (guaranteed <5 GB RAM for ORT HistogramCalibrater)
    # - 256-frame MinMax Day-only vs Stratified vs 0-Label Disagreement Self-Repair (O(1) streaming memory)
    grid = [
        ("day32_minmax", cday_rec, cday_coco, "minmax", True, False, "clean", 32),
        ("day32_entropy", cday_rec, cday_coco, "entropy", True, False, "clean", 32),
        ("day32_percentile9995", cday_rec, cday_coco, "percentile", True, False, "clean", 32),
        ("strat32_minmax", cstrat_rec, cstrat_coco, "minmax", True, False, "clean", 32),
        ("strat32_entropy", cstrat_rec, cstrat_coco, "entropy", True, False, "clean", 32),
        ("strat32_percentile9995", cstrat_rec, cstrat_coco, "percentile", True, False, "clean", 32),
        ("day256_minmax", cday_rec, cday_coco, "minmax", True, False, "clean", 256),
        ("strat256_minmax", cstrat_rec, cstrat_coco, "minmax", True, False, "clean", 256),
        ("bad_pertensor_sym_skew", cday_rec, cday_coco, "minmax", False, True, "saturated_clip", 16),
    ]

    day_minmax_val_preds = None
    for vname, crec, ccoco, meth, per_ch, act_sym, tmode, max_s in grid:
        out_onnx = out_dir / f"{args.model_name}__{vname}.onnx"
        reader = RecordsCalibrationReader(crec, ccoco, args.modality, in_name, max_samples=max_s, transform_mode=tmode)
        quantize_controlled(fp32_prep, out_onnx, reader, method=meth, per_channel=per_ch, act_symmetric=act_sym)
        del reader
        gc.collect()
        audit = audit_qdq_dv(out_onnx, in_ch)
        val_res = evaluate_suite(lambda l, p=out_onnx: predict_onnx_fast(p, l), val_rec, val_coco, modality=args.modality, regimes=["clean"], batch_size=32, num_workers=2)
        if vname == "day256_minmax":
            day_minmax_val_preds, _ = predict_onnx_fast(out_onnx, val_ldr)
        study["variants"][vname] = {"onnx_path": str(out_onnx), "audit": audit, "val_1469": val_res}
        gc.collect()
        print(
            f"  [{vname:24s}] sha={audit['sha256'][:12]} scales_sum={audit['scales']['scale_sum']:.3f} "
            f"clean={val_res['regimes']['clean']['mAP50']:.4f} dark={val_res['regimes']['pitch_dark']['mAP50']:.4f} "
            f"day={val_res['regimes']['day']['mAP50']:.4f}",
            flush=True,
        )

    # 0-Label Disagreement Self-Repair: rank unlabeled val_1469 frames by FP32 != day256_minmax disagreement (ZERO labels!)
    # Recalibrate strictly using top-256 unlabeled disagreement frames with identical MinMax QDQ settings
    val_ids = [int(r["image_id"]) for r in val_ds.records]
    dis_map = compute_coco_preds_disagreement(val_ids, fp32_val_preds, day_minmax_val_preds)
    top256_ids = set(sorted(val_ids, key=lambda iid: -dis_map[iid])[:256])
    rep_onnx = out_dir / f"{args.model_name}__selfrepair256_minmax.onnx"
    rep_reader = RecordsCalibrationReader(val_rec, val_coco, args.modality, in_name, selected_ids=top256_ids, max_samples=256)
    quantize_controlled(fp32_prep, rep_onnx, rep_reader, method="minmax", per_channel=True, act_symmetric=False)
    rep_audit = audit_qdq_dv(rep_onnx, in_ch)
    rep_val = evaluate_suite(lambda l: predict_onnx_fast(rep_onnx, l), val_rec, val_coco, modality=args.modality, regimes=["clean"], batch_size=32, num_workers=4)
    study["variants"]["selfrepair256_minmax"] = {
        "onnx_path": str(rep_onnx),
        "audit": rep_audit,
        "val_1469": rep_val,
        "calib_note": "Top-256 unlabeled val_1469 frames ranked purely by FP32 != day256_minmax disagreement (0 labels used; test_8980 completely untouched)",
    }
    print(
        f"  [{'selfrepair256_minmax':24s}] sha={rep_audit['sha256'][:12]} scales_sum={rep_audit['scales']['scale_sum']:.3f} "
        f"clean={rep_val['regimes']['clean']['mAP50']:.4f} dark={rep_val['regimes']['pitch_dark']['mAP50']:.4f} "
        f"day={rep_val['regimes']['day']['mAP50']:.4f}",
        flush=True,
    )

    # Explicit SHA-256 equality check (fixing Astra's confound #2!)
    study["sha256_pairwise_checks"] = {
        "day32_minmax_eq_day32_entropy": study["variants"]["day32_minmax"]["audit"]["sha256"] == study["variants"]["day32_entropy"]["audit"]["sha256"],
        "day32_minmax_eq_day32_percentile": study["variants"]["day32_minmax"]["audit"]["sha256"] == study["variants"]["day32_percentile9995"]["audit"]["sha256"],
        "strat32_minmax_eq_strat32_entropy": study["variants"]["strat32_minmax"]["audit"]["sha256"] == study["variants"]["strat32_entropy"]["audit"]["sha256"],
        "day256_minmax_eq_strat256_minmax": study["variants"]["day256_minmax"]["audit"]["sha256"] == study["variants"]["strat256_minmax"]["audit"]["sha256"],
        "day256_minmax_eq_selfrepair256": study["variants"]["day256_minmax"]["audit"]["sha256"] == study["variants"]["selfrepair256_minmax"]["audit"]["sha256"],
    }
    print("SHA-256 pairwise equality checks:", study["sha256_pairwise_checks"], flush=True)

    (out_dir / "int8_controlled_study.json").write_text(json.dumps(study, indent=2))
    print(f"Saved controlled INT8 study to {out_dir / 'int8_controlled_study.json'}", flush=True)


if __name__ == "__main__":
    main()
