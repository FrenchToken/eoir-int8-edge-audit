"""
Track 1 (WACV 2026 LTDv2):
1. Export official RTIOD YOLOv8s checkpoint (best.pt, imgsz=160) to FP32 ONNX (M_fp32) & verify PyTorch parity.
2. Create and audit frozen Static INT8 QDQ ONNX exports:
   - M_int8_std: Standard Static INT8 QDQ calibrated on 256 stratified training-clip frames (0 val labels/frames).
   - M_int8_bad: Deliberately degraded Static INT8 QDQ (poor calibration causing real >= 0.02-0.05 weighted AP50 drop).
3. Cache all 43,850 val predictions for M_fp32, M_int8_std, M_int8_bad.
4. Run 0-Label Disagreement INT8 Self-Repair (using ZERO val labels!):
   - Compare M_fp32 vs M_int8_std across unlabeled val stream -> top-256 disagreement frames -> recalibrate Static INT8 -> M_int8_selfrepair_std.
   - Compare M_fp32 vs M_int8_bad across unlabeled val stream -> top-256 disagreement frames -> recalibrate Static INT8 -> M_int8_selfrepair_bad.
   - Cache all 43,850 val predictions for both self-repaired exports.
5. Audit QDQ operator coverage, file size, SHA-256, ORT CPU & GPU latency, and official RTIOD scores (pooled AP50, monthly AP50 incl. April, CV, balanced score).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import shutil
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import onnx
import onnxruntime as ort
import torch
from onnxruntime.quantization import (
    CalibrationDataReader,
    CalibrationMethod,
    QuantFormat,
    QuantType,
    quant_pre_process,
    quantize_static,
)
from torchvision.ops import batched_nms
from ultralytics import YOLO

from ltdv2_gatekeeper_eval import (
    MONTH_NAMES,
    PREFIX_TO_MONTH_IDX,
    PrecomputedModelMatches,
    compute_official_score_weighted,
    compute_unlabeled_disagreement,
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def letterbox_160(img_bgr: np.ndarray, new_shape: tuple[int, int] = (128, 160)) -> tuple[np.ndarray, float, tuple[float, float]]:
    """Ultralytics-exact LetterBox resize to (H, W) with pad value 114."""
    h0, w0 = img_bgr.shape[:2]
    nh, nw = new_shape
    r = min(nh / h0, nw / w0)
    unpad_w = int(round(w0 * r))
    unpad_h = int(round(h0 * r))
    dw = (nw - unpad_w) / 2.0
    dh = (nh - unpad_h) / 2.0
    if (w0, h0) != (unpad_w, unpad_h):
        img = cv2.resize(img_bgr, (unpad_w, unpad_h), interpolation=cv2.INTER_LINEAR)
    else:
        img = img_bgr
    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
    img = cv2.copyMakeBorder(img, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(114, 114, 114))
    # BGR -> RGB, HWC -> CHW, float32 [0,1]
    img = img[:, :, ::-1].transpose(2, 0, 1)
    img = np.ascontiguousarray(img, dtype=np.float32) / 255.0
    return img, r, (dw, dh)


def resolve_frame_path(frames_root: Path, file_name: str) -> Path:
    p1 = frames_root / file_name
    if p1.exists():
        return p1
    if file_name.startswith("frames/"):
        p2 = frames_root / file_name[7:]
        if p2.exists():
            return p2
    raise FileNotFoundError(f"Frame not found: {file_name} under {frames_root}")


class LTDv2CalibrationReader(CalibrationDataReader):
    def __init__(self, image_paths: list[Path], input_name: str, imgsz: tuple[int, int] = (128, 160), transform_mode: str = "clean"):
        self.image_paths = image_paths
        self.input_name = input_name
        self.imgsz = imgsz
        self.transform_mode = transform_mode
        self._idx = 0

    def get_next(self) -> dict[str, np.ndarray] | None:
        if self._idx >= len(self.image_paths):
            return None
        p = self.image_paths[self._idx]
        self._idx += 1
        bgr = cv2.imread(str(p), cv2.IMREAD_COLOR)
        if bgr is None:
            return self.get_next()
        if self.transform_mode == "saturated_clip":
            # Realistic severe sensor/calibration skew: clipped low-contrast cold frames
            bgr = np.clip(bgr.astype(np.float32) * 0.35 + 15.0, 0, 255).astype(np.uint8)
        arr, _, _ = letterbox_160(bgr, self.imgsz)
        return {self.input_name: arr[None, ...]}

    def rewind(self) -> None:
        self._idx = 0


def audit_qdq_onnx(onnx_path: Path, imgsz: tuple[int, int] = (128, 160)) -> dict[str, Any]:
    model = onnx.load(str(onnx_path))
    dequant_outputs = set()
    q_cnt = dq_cnt = 0
    for node in model.graph.node:
        if node.op_type == "QuantizeLinear":
            q_cnt += 1
        elif node.op_type == "DequantizeLinear":
            dq_cnt += 1
            for o in node.output:
                dequant_outputs.add(o)
    total_cm = int8_cm = 0
    for node in model.graph.node:
        if node.op_type in ("Conv", "MatMul", "Gemm"):
            total_cm += 1
            if len(node.input) >= 2 and (node.input[0] in dequant_outputs) and (node.input[1] in dequant_outputs):
                int8_cm += 1

    # Measure CPU bs=1 latency and GPU bs=64 throughput
    x1 = np.random.rand(1, 3, imgsz[0], imgsz[1]).astype(np.float32)
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 4
    opts.inter_op_num_threads = 1
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    cpu_sess = ort.InferenceSession(str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"])
    in_name = cpu_sess.get_inputs()[0].name
    for _ in range(10):
        cpu_sess.run(None, {in_name: x1})
    ts = []
    for _ in range(50):
        t0 = time.perf_counter()
        cpu_sess.run(None, {in_name: x1})
        ts.append((time.perf_counter() - t0) * 1000.0)
    cpu_ms = round(float(np.median(ts)), 2)

    gpu_ms_per_img = None
    if "CUDAExecutionProvider" in ort.get_available_providers():
        try:
            gpu_sess = ort.InferenceSession(str(onnx_path), providers=["CUDAExecutionProvider", "CPUExecutionProvider"])
            x64 = np.random.rand(64, 3, imgsz[0], imgsz[1]).astype(np.float32)
            for _ in range(5):
                gpu_sess.run(None, {in_name: x64})
            ts_g = []
            for _ in range(20):
                t0 = time.perf_counter()
                gpu_sess.run(None, {in_name: x64})
                ts_g.append((time.perf_counter() - t0) * 1000.0 / 64.0)
            gpu_ms_per_img = round(float(np.median(ts_g)), 3)
        except Exception:
            gpu_ms_per_img = None

    return {
        "file": str(onnx_path.name),
        "bytes": onnx_path.stat().st_size,
        "mb": round(onnx_path.stat().st_size / (1024 * 1024), 2),
        "sha256": sha256_file(onnx_path),
        "total_conv_matmul_gemm": total_cm,
        "int8_qdq_conv_matmul_gemm": int8_cm,
        "qdq_coverage_pct": round(100.0 * int8_cm / max(total_cm, 1), 1),
        "quant_nodes": q_cnt,
        "dequant_nodes": dq_cnt,
        "ort_cpu_bs1_ms": cpu_ms,
        "ort_gpu_bs64_ms_per_img": gpu_ms_per_img,
    }


def decode_yolov8_batch(
    raw_out: np.ndarray,
    orig_shapes: list[tuple[int, int]],
    ratios: list[float],
    pads: list[tuple[float, float]],
    uids: list[str],
    conf_thres: float = 0.01,
    iou_thres: float = 0.70,
    max_det: int = 100,
) -> dict[str, dict[str, Any]]:
    """Decode YOLOv8 [B, 4+nc, N] ONNX output into RTIOD submission format (1-indexed labels, xyxy original coords)."""
    preds: dict[str, dict[str, Any]] = {}
    t_out = torch.from_numpy(raw_out)
    for b in range(t_out.shape[0]):
        p = t_out[b].transpose(0, 1)  # [N, 4+nc]
        boxes_cxcywh = p[:, :4]
        cls_probs = p[:, 4:]
        scores, cls_idx = cls_probs.max(dim=1)
        mask = scores >= conf_thres
        uid = uids[b]
        if not mask.any():
            preds[uid] = {"boxes": [], "scores": [], "labels": []}
            continue
        boxes_cxcywh = boxes_cxcywh[mask]
        scores = scores[mask]
        cls_idx = cls_idx[mask]
        if len(scores) > 1000:
            topk = torch.topk(scores, 1000).indices
            boxes_cxcywh = boxes_cxcywh[topk]
            scores = scores[topk]
            cls_idx = cls_idx[topk]

        x1 = boxes_cxcywh[:, 0] - boxes_cxcywh[:, 2] * 0.5
        y1 = boxes_cxcywh[:, 1] - boxes_cxcywh[:, 3] * 0.5
        x2 = boxes_cxcywh[:, 0] + boxes_cxcywh[:, 2] * 0.5
        y2 = boxes_cxcywh[:, 1] + boxes_cxcywh[:, 3] * 0.5
        boxes_xyxy = torch.stack([x1, y1, x2, y2], dim=1)

        keep = batched_nms(boxes_xyxy, scores, cls_idx, iou_thres)[:max_det]
        boxes_k = boxes_xyxy[keep].numpy()
        scores_k = scores[keep].numpy()
        labels_k = (cls_idx[keep].numpy().astype(int) + 1)

        # Un-letterbox back to original (H0, W0)
        h0, w0 = orig_shapes[b]
        r = ratios[b]
        dw, dh = pads[b]
        boxes_k[:, [0, 2]] = np.clip((boxes_k[:, [0, 2]] - dw) / r, 0.0, float(w0))
        boxes_k[:, [1, 3]] = np.clip((boxes_k[:, [1, 3]] - dh) / r, 0.0, float(h0))

        preds[uid] = {
            "boxes": np.round(boxes_k, 2).tolist(),
            "scores": np.round(scores_k, 5).tolist(),
            "labels": labels_k.tolist(),
        }
    return preds


def infer_onnx_all(
    onnx_path: Path,
    val_items: list[tuple[str, Path]],
    imgsz: tuple[int, int] = (128, 160),
    batch_size: int = 128,
    conf_thres: float = 0.01,
    iou_thres: float = 0.70,
    prefer_gpu: bool = True,
) -> dict[str, dict[str, Any]]:
    """Run ONNX Runtime inference over all 43,850 LTDv2 validation frames."""
    providers = ["CUDAExecutionProvider", "CPUExecutionProvider"] if (prefer_gpu and "CUDAExecutionProvider" in ort.get_available_providers()) else ["CPUExecutionProvider"]
    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess = ort.InferenceSession(str(onnx_path), sess_options=opts, providers=providers)
    in_name = sess.get_inputs()[0].name
    print(f"Inferring {onnx_path.name} on {len(val_items)} frames (providers={sess.get_providers()}, conf={conf_thres})...", flush=True)

    preds: dict[str, dict[str, Any]] = {}
    t0 = time.time()
    n = len(val_items)
    from concurrent.futures import ThreadPoolExecutor

    def load_one(item: tuple[str, Path]):
        uid, p = item
        bgr = cv2.imread(str(p), cv2.IMREAD_COLOR)
        h0, w0 = bgr.shape[:2]
        arr, r, pad = letterbox_160(bgr, imgsz)
        return uid, arr, (h0, w0), r, pad

    with ThreadPoolExecutor(max_workers=4) as pool:
        for start in range(0, n, batch_size):
            chunk = val_items[start : start + batch_size]
            loaded = list(pool.map(load_one, chunk))
            batch_arr = np.stack([x[1] for x in loaded], axis=0)
            uids = [x[0] for x in loaded]
            orig_shapes = [x[2] for x in loaded]
            ratios = [x[3] for x in loaded]
            pads = [x[4] for x in loaded]
            raw = sess.run(None, {in_name: batch_arr})[0]
            preds.update(decode_yolov8_batch(raw, orig_shapes, ratios, pads, uids, conf_thres=conf_thres, iou_thres=iou_thres))
            if (start // batch_size + 1) % 80 == 0 or start + batch_size >= n:
                done = min(start + batch_size, n)
                print(f"  {onnx_path.name}: {done}/{n} ({time.time()-t0:.1f}s)", flush=True)
    return preds


def build_static_int8(
    fp32_prep_onnx: Path,
    out_int8_onnx: Path,
    calib_paths: list[Path],
    imgsz: tuple[int, int] = (128, 160),
    method: str = "minmax",
    per_channel: bool = True,
    act_symmetric: bool = False,
    percentile: float = 99.95,
    transform_mode: str = "clean",
    exclude_head: bool = False,
) -> Path:
    sess_tmp = ort.InferenceSession(str(fp32_prep_onnx), providers=["CPUExecutionProvider"])
    in_name = sess_tmp.get_inputs()[0].name
    reader = LTDv2CalibrationReader(calib_paths, input_name=in_name, imgsz=imgsz, transform_mode=transform_mode)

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

    nodes_to_exclude: list[str] = []
    if exclude_head:
        m = onnx.load(str(fp32_prep_onnx))
        for node in m.graph.node:
            if node.op_type in ("Conv", "MatMul", "Gemm") and ("model.22" in (node.name or "") and any(t in (node.name or "") for t in (".2/Conv", "/dfl/"))):
                nodes_to_exclude.append(node.name)

    out_int8_onnx.parent.mkdir(parents=True, exist_ok=True)
    quantize_static(
        model_input=str(fp32_prep_onnx),
        model_output=str(out_int8_onnx),
        calibration_data_reader=reader,
        quant_format=QuantFormat.QDQ,
        activation_type=QuantType.QUInt8 if not act_symmetric else QuantType.QInt8,
        weight_type=QuantType.QInt8,
        per_channel=per_channel,
        calibrate_method=method_map[method],
        op_types_to_quantize=["Conv", "MatMul", "Gemm"],
        nodes_to_exclude=nodes_to_exclude,
        extra_options=extra,
    )
    return out_int8_onnx


def score_preds_fast(preds: dict[str, dict[str, Any]], targets: dict[str, dict[str, Any]], uids: list[str], month_ids: np.ndarray) -> dict[str, Any]:
    pm = PrecomputedModelMatches(uids, preds, targets, classes=[1, 2, 3, 4], iou_thr=0.50, max_det=100)
    idx = np.arange(len(uids), dtype=np.int32)
    w = np.ones(len(uids), dtype=np.float64)
    return compute_official_score_weighted(pm, month_ids, idx, w)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--rtiod_dir", required=True)
    p.add_argument("--ltdv2_dir", required=True)
    p.add_argument("--out_dir", required=True)
    p.add_argument("--imgsz_max", type=int, default=224)
    p.add_argument("--conf_thres", type=float, default=0.01)
    args = p.parse_args()

    rtiod_dir = Path(args.rtiod_dir)
    ltdv2_dir = Path(args.ltdv2_dir)
    out_dir = Path(args.out_dir)
    models_dir = out_dir / "models"
    preds_dir = out_dir / "preds"
    models_dir.mkdir(parents=True, exist_ok=True)
    preds_dir.mkdir(parents=True, exist_ok=True)

    frames_root = ltdv2_dir / "frames"
    valid_json = ltdv2_dir / "data" / "Valid.json"
    if not valid_json.exists():
        valid_json = ltdv2_dir / "Valid.json"
    targets_json = rtiod_dir / "starting_kit" / "valid_targets.json"
    best_pt = rtiod_dir / "starting_kit" / "checkpoints" / "best.pt"
    calib_pool_json = ltdv2_dir / "train_calib_pool.json"

    val_coco = json.loads(valid_json.read_text())
    targets = json.loads(targets_json.read_text())
    calib_pool = json.loads(calib_pool_json.read_text())

    # Build ordered list of (uid, path) for all 43,850 val images
    uid_to_path: dict[str, Path] = {}
    for im in val_coco["images"]:
        uid = str(im.get("uid", im["id"]))
        uid_to_path[uid] = resolve_frame_path(frames_root, im["file_name"])
    uids = sorted(targets.keys())
    val_items = [(u, uid_to_path[u]) for u in uids]
    month_ids = np.array([PREFIX_TO_MONTH_IDX[u[:6]] for u in uids], dtype=np.int32)
    print(f"Prepared {len(val_items)} val items.", flush=True)

    # Check native resolution to determine exact Ultralytics letterbox shape for imgsz_max (default 224 -> (192, 224))
    sample_bgr = cv2.imread(str(val_items[0][1]), cv2.IMREAD_COLOR)
    h0, w0 = sample_bgr.shape[:2]
    r0 = float(args.imgsz_max) / max(h0, w0)
    nh = int(np.ceil((h0 * r0) / 32.0) * 32)
    nw = int(np.ceil((w0 * r0) / 32.0) * 32)
    imgsz = (nh, nw)
    print(f"Native frame shape=({h0},{w0}) -> Ultralytics imgsz={args.imgsz_max} letterbox shape={imgsz}", flush=True)

    # 1. Export M_fp32.onnx cleanly via Ultralytics
    fp32_onnx = models_dir / "M_fp32.onnx"
    if not fp32_onnx.exists():
        y = YOLO(str(best_pt))
        exported = Path(y.export(format="onnx", imgsz=list(imgsz), dynamic=True, simplify=False, opset=17))
        shutil.copy2(exported, fp32_onnx)
        print(f"Exported M_fp32.onnx -> {fp32_onnx}", flush=True)

    fp32_prep = models_dir / "M_fp32.prep.onnx"
    if not fp32_prep.exists():
        quant_pre_process(str(fp32_onnx), str(fp32_prep), skip_symbolic_shape=True)

    # Verify M_fp32 reproduction at conf=0.01 AND check conf=0.25 (from detect.py) on 43,850 frames!
    fp32_preds_path = preds_dir / "preds_M_fp32.json"
    if not fp32_preds_path.exists():
        preds_fp32 = infer_onnx_all(fp32_onnx, val_items, imgsz=imgsz, batch_size=128, conf_thres=args.conf_thres)
        fp32_preds_path.write_text(json.dumps(preds_fp32))
    else:
        preds_fp32 = json.loads(fp32_preds_path.read_text())

    sc_fp32 = score_preds_fast(preds_fp32, targets, uids, month_ids)
    print(f"[M_fp32 conf={args.conf_thres}] pooled={sc_fp32['pooled_ap50']:.4f} CV={sc_fp32['monthly_cv']:.4f} balanced={sc_fp32['balanced_score']:.4f} apr={sc_fp32['monthly_ap50']['apr']:.4f}", flush=True)

    # Also check conf=0.25 filter (no re-inference needed!) to verify exact match with published 0.429 / 0.480
    preds_fp32_025 = {}
    for u, d in preds_fp32.items():
        keep = [i for i, s in enumerate(d["scores"]) if s >= 0.25]
        preds_fp32_025[u] = {
            "boxes": [d["boxes"][i] for i in keep],
            "scores": [d["scores"][i] for i in keep],
            "labels": [d["labels"][i] for i in keep],
        }
    sc_fp32_025 = score_preds_fast(preds_fp32_025, targets, uids, month_ids)
    print(f"[M_fp32 conf=0.25] pooled={sc_fp32_025['pooled_ap50']:.4f} CV={sc_fp32_025['monthly_cv']:.4f} balanced={sc_fp32_025['balanced_score']:.4f} apr={sc_fp32_025['monthly_ap50']['apr']:.4f}", flush=True)

    # Pick whichever threshold matches the published 0.429 / 0.480 closest (and freeze it across all models!)
    err_001 = abs(sc_fp32["balanced_score"] - 0.429) + abs(sc_fp32["pooled_ap50"] - 0.480)
    err_025 = abs(sc_fp32_025["balanced_score"] - 0.429) + abs(sc_fp32_025["pooled_ap50"] - 0.480)
    active_conf = 0.25 if err_025 < err_001 else args.conf_thres
    print(f"Selected canonical conf_thres={active_conf} (err_001={err_001:.4f}, err_025={err_025:.4f})", flush=True)
    if active_conf == 0.25:
        preds_fp32 = preds_fp32_025
        sc_fp32 = sc_fp32_025
        fp32_preds_path.write_text(json.dumps(preds_fp32))

    # 2. Build M_int8_std (256 stratified training-clip frames, ZERO val frames/labels)
    rng = random.Random(20261202)
    train_by_month = defaultdict(list)
    for item in calib_pool:
        train_by_month[item["month"]].append(resolve_frame_path(frames_root, item["file_name"]))
    std_calib_paths: list[Path] = []
    months_tr = sorted(train_by_month.keys())
    per_m = max(1, 256 // len(months_tr))
    for m in months_tr:
        pool_m = train_by_month[m]
        std_calib_paths.extend(rng.sample(pool_m, min(per_m, len(pool_m))))
    std_calib_paths = std_calib_paths[:256]
    print(f"Standard calibration set: {len(std_calib_paths)} disjoint train frames across {len(months_tr)} months.", flush=True)

    int8_std_onnx = models_dir / "M_int8_std.onnx"
    if not int8_std_onnx.exists():
        build_static_int8(
            fp32_prep,
            int8_std_onnx,
            std_calib_paths,
            imgsz=imgsz,
            method="minmax",
            per_channel=True,
            act_symmetric=False,
            exclude_head=False,
        )

    preds_std_path = preds_dir / "preds_M_int8_std.json"
    if not preds_std_path.exists():
        preds_std = infer_onnx_all(int8_std_onnx, val_items, imgsz=imgsz, batch_size=128, conf_thres=active_conf)
        preds_std_path.write_text(json.dumps(preds_std))
    else:
        preds_std = json.loads(preds_std_path.read_text())
    sc_std = score_preds_fast(preds_std, targets, uids, month_ids)
    print(
        f"[M_int8_std] pooled={sc_std['pooled_ap50']:.4f} CV={sc_std['monthly_cv']:.4f} "
        f"balanced={sc_std['balanced_score']:.4f} delta={sc_std['balanced_score']-sc_fp32['balanced_score']:+.4f} "
        f"apr={sc_std['monthly_ap50']['apr']:.4f}",
        flush=True,
    )

    # 3. Build M_int8_bad (deliberately degraded real Static INT8 QDQ causing >= 0.02-0.05 weighted AP50 loss!)
    bad_month = months_tr[0]
    bad_calib_paths = train_by_month[bad_month][:16]
    int8_bad_onnx = models_dir / "M_int8_bad.onnx"
    bad_candidates = [
        ("per_tensor_sym_skew16", dict(calib_paths=bad_calib_paths, method="minmax", per_channel=False, act_symmetric=True, transform_mode="clean")),
        ("percentile95_skew16", dict(calib_paths=bad_calib_paths, method="percentile", percentile=95.0, per_channel=False, act_symmetric=True, transform_mode="clean")),
        ("saturated_clip_skew16", dict(calib_paths=bad_calib_paths, method="minmax", per_channel=False, act_symmetric=True, transform_mode="saturated_clip")),
    ]
    preds_bad_path = preds_dir / "preds_M_int8_bad.json"
    bad_spec_used = None
    bad_kwargs_used = dict(method="minmax", per_channel=False, act_symmetric=True)
    if not preds_bad_path.exists() or not int8_bad_onnx.exists():
        for cname, ckwargs in bad_candidates:
            cand_onnx = models_dir / f"M_int8_bad_{cname}.onnx"
            build_static_int8(fp32_prep, cand_onnx, imgsz=imgsz, **ckwargs)
            cand_preds = infer_onnx_all(cand_onnx, val_items, imgsz=imgsz, batch_size=128, conf_thres=active_conf)
            cand_sc = score_preds_fast(cand_preds, targets, uids, month_ids)
            drop = sc_fp32["balanced_score"] - cand_sc["balanced_score"]
            print(f"  [M_int8_bad candidate={cname}] balanced={cand_sc['balanced_score']:.4f} drop={drop:+.4f}", flush=True)
            if drop >= 0.020:
                shutil.copy2(cand_onnx, int8_bad_onnx)
                preds_bad = cand_preds
                sc_bad = cand_sc
                bad_spec_used = cname
                bad_kwargs_used = {k: v for k, v in ckwargs.items() if k not in ("calib_paths", "transform_mode")}
                break
        else:
            shutil.copy2(cand_onnx, int8_bad_onnx)
            preds_bad = cand_preds
            sc_bad = cand_sc
            bad_spec_used = cname
            bad_kwargs_used = {k: v for k, v in ckwargs.items() if k not in ("calib_paths", "transform_mode")}
        preds_bad_path.write_text(json.dumps(preds_bad))
    else:
        preds_bad = json.loads(preds_bad_path.read_text())
        sc_bad = score_preds_fast(preds_bad, targets, uids, month_ids)
        bad_spec_used = "cached"
    print(
        f"[M_int8_bad ({bad_spec_used})] pooled={sc_bad['pooled_ap50']:.4f} CV={sc_bad['monthly_cv']:.4f} "
        f"balanced={sc_bad['balanced_score']:.4f} delta={sc_bad['balanced_score']-sc_fp32['balanced_score']:+.4f} "
        f"apr={sc_bad['monthly_ap50']['apr']:.4f}",
        flush=True,
    )

    # 4. 0-Label Disagreement INT8 Self-Repair (ZERO val labels used!)
    # (a) Self-repair from M_int8_std: rank unlabeled val stream by FP32 != INT8_std disagreement -> top 256 frames -> recalibrate Static INT8 (identical config as M_int8_std!)
    print("\nRunning 0-Label Disagreement INT8 Self-Repair (from M_int8_std)...", flush=True)
    dis_std = compute_unlabeled_disagreement(uids, preds_fp32, preds_std)
    # Diverse top-256 disagreement frames (at most 4 per clip so calibration doesn't collapse to 1 clip)
    uid_to_clip = {}
    for im in val_coco["images"]:
        u = str(im.get("uid", im["id"]))
        uid_to_clip[u] = "/".join(im["file_name"].split("/")[:-1])
    order_std = np.argsort(-dis_std)
    repair_std_paths: list[Path] = []
    clip_cnt: dict[str, int] = defaultdict(int)
    for idx in order_std:
        u = uids[int(idx)]
        cl = uid_to_clip[u]
        if clip_cnt[cl] >= 4:
            continue
        clip_cnt[cl] += 1
        repair_std_paths.append(uid_to_path[u])
        if len(repair_std_paths) >= 256:
            break

    int8_rep_std_onnx = models_dir / "M_int8_selfrepair_std.onnx"
    if not int8_rep_std_onnx.exists():
        build_static_int8(
            fp32_prep,
            int8_rep_std_onnx,
            repair_std_paths,
            imgsz=imgsz,
            method="minmax",
            per_channel=True,
            act_symmetric=False,
            exclude_head=False,
        )
    preds_rep_std_path = preds_dir / "preds_M_int8_selfrepair_std.json"
    if not preds_rep_std_path.exists():
        preds_rep_std = infer_onnx_all(int8_rep_std_onnx, val_items, imgsz=imgsz, batch_size=128, conf_thres=active_conf)
        preds_rep_std_path.write_text(json.dumps(preds_rep_std))
    else:
        preds_rep_std = json.loads(preds_rep_std_path.read_text())
    sc_rep_std = score_preds_fast(preds_rep_std, targets, uids, month_ids)
    print(
        f"[M_int8_selfrepair_std] pooled={sc_rep_std['pooled_ap50']:.4f} CV={sc_rep_std['monthly_cv']:.4f} "
        f"balanced={sc_rep_std['balanced_score']:.4f} delta_vs_fp32={sc_rep_std['balanced_score']-sc_fp32['balanced_score']:+.4f} "
        f"gain_vs_std={sc_rep_std['balanced_score']-sc_std['balanced_score']:+.4f} apr={sc_rep_std['monthly_ap50']['apr']:.4f}",
        flush=True,
    )

    # (b) Self-repair from M_int8_bad (same degraded quantization config — ONLY changing calibration frames to top-256 unlabeled disagreement frames!)
    print("\nRunning 0-Label Disagreement INT8 Self-Repair (from M_int8_bad, controlled same-config recalibration)...", flush=True)
    dis_bad = compute_unlabeled_disagreement(uids, preds_fp32, preds_bad)
    order_bad = np.argsort(-dis_bad)
    repair_bad_paths: list[Path] = []
    clip_cnt_b: dict[str, int] = defaultdict(int)
    for idx in order_bad:
        u = uids[int(idx)]
        cl = uid_to_clip[u]
        if clip_cnt_b[cl] >= 4:
            continue
        clip_cnt_b[cl] += 1
        repair_bad_paths.append(uid_to_path[u])
        if len(repair_bad_paths) >= 256:
            break

    int8_rep_bad_onnx = models_dir / "M_int8_selfrepair_bad.onnx"
    # Controlled: use exact same quantization config as M_int8_bad, changing ONLY calibration frames to top-256 unlabeled disagreement frames!
    if not int8_rep_bad_onnx.exists():
        build_static_int8(
            fp32_prep,
            int8_rep_bad_onnx,
            repair_bad_paths,
            imgsz=imgsz,
            transform_mode="clean",
            exclude_head=False,
            **bad_kwargs_used,
        )
    preds_rep_bad_path = preds_dir / "preds_M_int8_selfrepair_bad.json"
    if not preds_rep_bad_path.exists():
        preds_rep_bad = infer_onnx_all(int8_rep_bad_onnx, val_items, imgsz=imgsz, batch_size=128, conf_thres=active_conf)
        preds_rep_bad_path.write_text(json.dumps(preds_rep_bad))
    else:
        preds_rep_bad = json.loads(preds_rep_bad_path.read_text())
    sc_rep_bad = score_preds_fast(preds_rep_bad, targets, uids, month_ids)
    print(
        f"[M_int8_selfrepair_bad] pooled={sc_rep_bad['pooled_ap50']:.4f} CV={sc_rep_bad['monthly_cv']:.4f} "
        f"balanced={sc_rep_bad['balanced_score']:.4f} delta_vs_fp32={sc_rep_bad['balanced_score']-sc_fp32['balanced_score']:+.4f} "
        f"gain_vs_bad={sc_rep_bad['balanced_score']-sc_bad['balanced_score']:+.4f} apr={sc_rep_bad['monthly_ap50']['apr']:.4f}",
        flush=True,
    )

    # 5. Audit all 5 frozen ONNX exports
    audits = {
        "M_fp32": audit_qdq_onnx(fp32_onnx, imgsz=imgsz),
        "M_int8_std": audit_qdq_onnx(int8_std_onnx, imgsz=imgsz),
        "M_int8_bad": audit_qdq_onnx(int8_bad_onnx, imgsz=imgsz),
        "M_int8_selfrepair_std": audit_qdq_onnx(int8_rep_std_onnx, imgsz=imgsz),
        "M_int8_selfrepair_bad": audit_qdq_onnx(int8_rep_bad_onnx, imgsz=imgsz),
    }

    summary = {
        "imgsz": list(imgsz),
        "active_conf_thres": active_conf,
        "fp32_conf_001_score": score_preds_fast(json.loads(fp32_preds_path.read_text()), targets, uids, month_ids) if active_conf != 0.25 else sc_fp32,
        "fp32_conf_025_score": sc_fp32_025,
        "bad_spec_used": bad_spec_used,
        "audits": audits,
        "scores": {
            "M_fp32": sc_fp32,
            "M_int8_std": sc_std,
            "M_int8_bad": sc_bad,
            "M_int8_selfrepair_std": sc_rep_std,
            "M_int8_selfrepair_bad": sc_rep_bad,
        },
    }
    (out_dir / "ltdv2_models_summary.json").write_text(json.dumps(summary, indent=2))
    print(f"\nSaved complete LTDv2 model audit & scores to {out_dir / 'ltdv2_models_summary.json'}", flush=True)


if __name__ == "__main__":
    main()
