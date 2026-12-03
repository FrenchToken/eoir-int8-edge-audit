"""Audited COCO evaluator across EO+IR operational regimes for PyTorch & ONNX (FP32/INT8)."""
from __future__ import annotations

import contextlib
import io
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
import torch
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from torch.utils.data import DataLoader
from torchvision.ops import batched_nms

from src.dataset import DroneVehicleEOIRDataset, IMG_H, IMG_W, collate_detection

CLASSES = ["car", "freight_car", "truck", "bus", "van"]


def decode_predictions(
    raw_out: torch.Tensor | np.ndarray,
    image_ids: list[int],
    conf_thres: float = 0.01,
    iou_thres: float = 0.60,
    max_det: int = 300,
) -> list[dict[str, Any]]:
    """
    Decode YOLO [B, 4+nc, N] (cx, cy, w, h in pixels + class probs in [0,1]) into COCO results.
    Uses class-aware batched_nms identical across PyTorch, ONNX FP32, and ONNX INT8.
    """
    if isinstance(raw_out, np.ndarray):
        pred = torch.from_numpy(raw_out)
    else:
        pred = raw_out.detach().cpu()

    results: list[dict[str, Any]] = []
    bs = pred.shape[0]
    for b in range(bs):
        p = pred[b].transpose(0, 1)  # [N, 4+nc]
        boxes_xywh = p[:, :4]
        cls_probs = p[:, 4:]
        scores, cls_idx = cls_probs.max(dim=1)
        mask = scores >= conf_thres
        if not mask.any():
            continue

        boxes_xywh = boxes_xywh[mask]
        scores = scores[mask]
        cls_idx = cls_idx[mask]

        # Pre-filter top-K before NMS for speed
        if len(scores) > 2000:
            topk = torch.topk(scores, 2000).indices
            boxes_xywh = boxes_xywh[topk]
            scores = scores[topk]
            cls_idx = cls_idx[topk]

        # Convert cx, cy, w, h -> x1, y1, x2, y2
        x1 = (boxes_xywh[:, 0] - boxes_xywh[:, 2] * 0.5).clamp(0.0, float(IMG_W))
        y1 = (boxes_xywh[:, 1] - boxes_xywh[:, 3] * 0.5).clamp(0.0, float(IMG_H))
        x2 = (boxes_xywh[:, 0] + boxes_xywh[:, 2] * 0.5).clamp(0.0, float(IMG_W))
        y2 = (boxes_xywh[:, 1] + boxes_xywh[:, 3] * 0.5).clamp(0.0, float(IMG_H))
        boxes_xyxy = torch.stack([x1, y1, x2, y2], dim=1)

        keep = batched_nms(boxes_xyxy, scores, cls_idx, iou_thres)[:max_det]
        img_id = int(image_ids[b])
        for k in keep.tolist():
            bx1, by1, bx2, by2 = boxes_xyxy[k].tolist()
            bw = bx2 - bx1
            bh = by2 - by1
            if bw < 1.0 or bh < 1.0:
                continue
            results.append(
                {
                    "image_id": img_id,
                    "category_id": int(cls_idx[k].item()) + 1,  # 1..5
                    "bbox": [round(bx1, 2), round(by1, 2), round(bw, 2), round(bh, 2)],
                    "score": round(float(scores[k].item()), 5),
                }
            )
    return results


def coco_eval_from_results(
    coco_gt: COCO,
    results: list[dict[str, Any]],
    img_ids: list[int] | None = None,
) -> dict[str, Any]:
    if not results:
        return {
            "mAP50": 0.0,
            "mAP50_95": 0.0,
            "AP_small": 0.0,
            "AP_medium": 0.0,
            "AP_large": 0.0,
            "per_class_AP50": {c: 0.0 for c in CLASSES},
            "n_preds": 0,
        }

    # Filter results if subset of images requested
    if img_ids is not None:
        id_set = set(img_ids)
        sub_res = [r for r in results if r["image_id"] in id_set]
        if not sub_res:
            return {
                "mAP50": 0.0,
                "mAP50_95": 0.0,
                "AP_small": 0.0,
                "AP_medium": 0.0,
                "AP_large": 0.0,
                "per_class_AP50": {c: 0.0 for c in CLASSES},
                "n_preds": 0,
            }
    else:
        sub_res = results

    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        coco_dt = coco_gt.loadRes(sub_res)
        ev = COCOeval(coco_gt, coco_dt, iouType="bbox")
        if img_ids is not None:
            ev.params.imgIds = sorted(img_ids)
        ev.evaluate()
        ev.accumulate()
        ev.summarize()

    stats = ev.stats
    # Per-class AP@50 from precision tensor [T, R, K, A, M] where T=0 is IoU=0.50, A=0 is all, M=2 is maxDet=100
    prec = ev.eval["precision"]  # [10, 101, 5, 4, 3]
    per_class_ap50 = {}
    for k, cname in enumerate(CLASSES):
        p = prec[0, :, k, 0, 2]
        valid = p[p > -1]
        per_class_ap50[cname] = round(float(valid.mean()), 4) if len(valid) > 0 else 0.0

    def _safe(v: float) -> float:
        return round(float(v), 4) if v >= 0 else 0.0

    return {
        "mAP50": _safe(stats[1]),
        "mAP50_95": _safe(stats[0]),
        "AP_small": _safe(stats[3]),
        "AP_medium": _safe(stats[4]),
        "AP_large": _safe(stats[5]),
        "per_class_AP50": per_class_ap50,
        "n_preds": len(sub_res),
    }


@torch.no_grad()
def predict_pytorch(
    model: torch.nn.Module,
    loader: DataLoader,
    device: str = "mps",
    conf_thres: float = 0.01,
) -> tuple[list[dict[str, Any]], float]:
    model.eval()
    all_res: list[dict[str, Any]] = []
    t0 = time.perf_counter()
    n_imgs = 0
    for batch in loader:
        imgs = batch["img"].to(device)
        out = model.forward_export(imgs)
        all_res.extend(decode_predictions(out, batch["image_ids"], conf_thres=conf_thres))
        n_imgs += len(batch["image_ids"])
    elapsed = time.perf_counter() - t0
    ms_per_img = (elapsed / max(n_imgs, 1)) * 1000.0
    return all_res, round(ms_per_img, 2)


def predict_onnx(
    onnx_path: Path | str,
    loader: DataLoader,
    conf_thres: float = 0.01,
    num_threads: int = 8,
) -> tuple[list[dict[str, Any]], float]:
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = num_threads
    opts.inter_op_num_threads = 1
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess = ort.InferenceSession(str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name

    all_res: list[dict[str, Any]] = []
    n_imgs = 0
    t_infer = 0.0
    for batch in loader:
        arr = batch["img"].numpy()
        t0 = time.perf_counter()
        out = sess.run(None, {in_name: arr})[0]
        t_infer += time.perf_counter() - t0
        all_res.extend(decode_predictions(out, batch["image_ids"], conf_thres=conf_thres))
        n_imgs += len(batch["image_ids"])
    ms_per_img = (t_infer / max(n_imgs, 1)) * 1000.0
    return all_res, round(ms_per_img, 2)


def evaluate_suite(
    predictor_fn,
    records_path: Path | str,
    coco_path: Path | str,
    modality: str,
    regimes: list[str] | None = None,
    batch_size: int = 16,
    num_workers: int = 4,
    save_clean_preds_path: Path | None = None,
) -> dict[str, Any]:
    """
    Evaluate across clean (+ pitch_dark & day slices) AND stress regimes (parallax_12px, eo_dead, ir_washout).
    """
    if regimes is None:
        regimes = ["clean", "parallax_12px", "eo_dead", "ir_washout"]

    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        coco_gt = COCO(str(coco_path))

    records = json.loads(Path(records_path).read_text())
    pitch_dark_ids = [r["image_id"] for r in records if r["regime"] == "pitch_dark"]
    day_ids = [r["image_id"] for r in records if r["regime"] == "day"]

    out: dict[str, Any] = {"regimes": {}}
    clean_ms = None

    for reg in regimes:
        ds = DroneVehicleEOIRDataset(
            records_path=records_path,
            coco_path=coco_path,
            modality=modality,
            augment=False,
            stress_regime=reg,
        )
        loader = DataLoader(
            ds,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            collate_fn=collate_detection,
            persistent_workers=False,
        )
        preds, ms_img = predictor_fn(loader)
        if reg == "clean":
            clean_ms = ms_img
            if save_clean_preds_path is not None:
                save_clean_preds_path.parent.mkdir(parents=True, exist_ok=True)
                save_clean_preds_path.write_text(json.dumps(preds))

        metrics = coco_eval_from_results(coco_gt, preds)
        metrics["ms_per_img"] = ms_img
        out["regimes"][reg] = metrics

        if reg == "clean":
            out["regimes"]["pitch_dark"] = coco_eval_from_results(coco_gt, preds, img_ids=pitch_dark_ids)
            out["regimes"]["day"] = coco_eval_from_results(coco_gt, preds, img_ids=day_ids)

    # Operational Robustness Score (OpRob): equal-weighted mean mAP@50 across 5 operational realities
    core_keys = ["clean", "pitch_dark", "parallax_12px", "eo_dead", "ir_washout"]
    present = [out["regimes"][k]["mAP50"] for k in core_keys if k in out["regimes"]]
    out["operational_robustness_mAP50"] = round(float(np.mean(present)), 4) if present else 0.0
    out["clean_ms_per_img"] = clean_ms
    return out


def run_audit() -> None:
    """Verify evaluator soundness: oracle == 1.0, negative control < 0.01, PyTorch==ONNX parity."""
    from src.models import build_model, export_to_onnx

    root = Path(__file__).resolve().parents[1]
    coco_path = root / "artifacts/splits/val_1469_coco.json"
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        coco_gt = COCO(str(coco_path))

    # 1. Oracle check: feed exact GT boxes as predictions with score=1.0
    oracle_preds = [
        {
            "image_id": a["image_id"],
            "category_id": a["category_id"],
            "bbox": a["bbox"],
            "score": 1.0,
        }
        for a in coco_gt.dataset["annotations"]
    ]
    oracle_res = coco_eval_from_results(coco_gt, oracle_preds)
    print(f"[AUDIT 1 - ORACLE]   mAP50={oracle_res['mAP50']:.4f} mAP50:95={oracle_res['mAP50_95']:.4f} AP_small={oracle_res['AP_small']:.4f}")
    assert oracle_res["mAP50"] > 0.995 and oracle_res["mAP50_95"] > 0.995, "Oracle audit failed!"

    # 2. Negative control check: shift all boxes by +200 px and permute categories
    neg_preds = [
        {
            "image_id": a["image_id"],
            "category_id": (a["category_id"] % 5) + 1,
            "bbox": [(a["bbox"][0] + 200) % 600, (a["bbox"][1] + 200) % 480, a["bbox"][2], a["bbox"][3]],
            "score": 0.9,
        }
        for a in coco_gt.dataset["annotations"]
    ]
    neg_res = coco_eval_from_results(coco_gt, neg_preds)
    print(f"[AUDIT 2 - NEGATIVE] mAP50={neg_res['mAP50']:.4f} mAP50:95={neg_res['mAP50_95']:.4f}")
    assert neg_res["mAP50"] < 0.01, "Negative control audit failed!"

    # 3. PyTorch vs ONNX FP32 decoding parity on GateEOIR-YOLO26n
    m = build_model("gate_eoir", arch="yolo26n", nc=5).eval()
    tmp_onnx = root / "artifacts/audit_gate_eoir.onnx"
    export_to_onnx(m, tmp_onnx)
    x = torch.rand(2, 4, IMG_H, IMG_W)
    with torch.no_grad():
        pt_out = m.forward_export(x).numpy()
    sess = ort.InferenceSession(str(tmp_onnx), providers=["CPUExecutionProvider"])
    ort_out = sess.run(None, {"images": x.numpy()})[0]
    tmp_onnx.unlink()
    max_diff = float(np.abs(pt_out - ort_out).max())
    pt_dec = decode_predictions(pt_out, [1, 2], conf_thres=0.05)
    ort_dec = decode_predictions(ort_out, [1, 2], conf_thres=0.05)
    print(f"[AUDIT 3 - ONNX PARITY] max_diff={max_diff:.2e} pt_dets={len(pt_dec)} ort_dets={len(ort_dec)}")
    assert max_diff < 5e-3 and len(pt_dec) == len(ort_dec), "ONNX parity audit failed!"
    print("ALL 3 EVALUATOR AUDITS PASSED.")


if __name__ == "__main__":
    import sys

    if "--audit" in sys.argv:
        run_audit()
