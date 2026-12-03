"""Paired EO (RGB) + LWIR Dataset with synchronized & robust sensor augmentations."""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

IMG_W = 640
IMG_H = 512


def shift_image(img: np.ndarray, dx: int, dy: int) -> np.ndarray:
    """Shift an image by (dx, dy) pixels with border replication (simulates EO<->IR parallax)."""
    if dx == 0 and dy == 0:
        return img
    M = np.float32([[1.0, 0.0, float(dx)], [0.0, 1.0, float(dy)]])
    return cv2.warpAffine(img, M, (img.shape[1], img.shape[0]), borderMode=cv2.BORDER_REPLICATE)


def apply_stress_regime(
    rgb: np.ndarray,
    ir: np.ndarray,
    regime: str,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Deterministic test-time stress perturbations on RGB (H,W,3 uint8) & IR (H,W uint8)."""
    if regime in ("clean", "pitch_dark", "day"):
        return rgb, ir
    if regime == "parallax_12px":
        return shift_image(rgb, 12, 6), ir
    if regime == "eo_dead":
        return np.zeros_like(rgb), ir
    if regime == "ir_washout":
        rng = np.random.default_rng(seed)
        flat = np.clip(128.0 + rng.normal(0.0, 4.0, size=ir.shape), 0, 255).astype(np.uint8)
        return rgb, flat
    if regime == "eo_glare_ir_noise":
        rng = np.random.default_rng(seed)
        h, w = ir.shape
        yy, xx = np.mgrid[0:h, 0:w]
        cx, cy = w * 0.45, h * 0.45
        flare = np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2.0 * (140.0 ** 2)))
        rgb_out = np.clip(rgb.astype(np.float32) + flare[:, :, None] * 190.0, 0, 255).astype(np.uint8)
        stripe = rng.normal(0.0, 14.0, size=(1, w)).astype(np.float32)
        noise = rng.normal(0.0, 10.0, size=(h, w)).astype(np.float32)
        ir_out = np.clip(ir.astype(np.float32) * 0.7 + 38.0 + stripe + noise, 0, 255).astype(np.uint8)
        return rgb_out, ir_out
    raise ValueError(f"Unknown stress regime: {regime}")


def pack_tensor(rgb: np.ndarray, ir: np.ndarray, modality: str) -> torch.Tensor:
    if modality == "rgb":
        arr = rgb.transpose(2, 0, 1).astype(np.float32) / 255.0
    elif modality == "ir":
        ir3 = np.repeat(ir[:, :, None], 3, axis=2)
        arr = ir3.transpose(2, 0, 1).astype(np.float32) / 255.0
    elif modality == "eoir":
        arr = np.empty((4, IMG_H, IMG_W), dtype=np.float32)
        arr[:3] = rgb.transpose(2, 0, 1) / 255.0
        arr[3] = ir / 255.0
    else:
        raise ValueError(f"Unknown modality: {modality}")
    return torch.from_numpy(np.ascontiguousarray(arr))


class DroneVehicleEOIRDataset(Dataset):
    """Paired RGB+IR DroneVehicleNoBorder dataset with exact COCO boxes & gate supervision tags."""

    def __init__(
        self,
        records_path: Path | str,
        coco_path: Path | str,
        modality: str = "eoir",
        augment: bool = False,
        robust_aug: bool = False,
        robust_mode: str = "heavy",
        stress_regime: str = "clean",
        rare_oversample: bool = False,
    ):
        self.records = json.loads(Path(records_path).read_text())
        coco = json.loads(Path(coco_path).read_text())
        self.modality = modality
        self.augment = augment
        self.robust_aug = robust_aug
        self.robust_mode = robust_mode
        self.stress_regime = stress_regime

        anns_by_img: dict[int, list[tuple[int, float, float, float, float]]] = defaultdict(list)
        for a in coco["annotations"]:
            x, y, w, h = a["bbox"]
            x1 = max(0.0, min(float(IMG_W), float(x)))
            y1 = max(0.0, min(float(IMG_H), float(y)))
            x2 = max(0.0, min(float(IMG_W), float(x + w)))
            y2 = max(0.0, min(float(IMG_H), float(y + h)))
            bw = x2 - x1
            bh = y2 - y1
            if bw < 2.0 or bh < 2.0:
                continue
            cls_id = int(a["category_id"]) - 1
            cx = (x1 + x2) * 0.5 / IMG_W
            cy = (y1 + y2) * 0.5 / IMG_H
            nw = bw / IMG_W
            nh = bh / IMG_H
            anns_by_img[int(a["image_id"])].append((cls_id, cx, cy, nw, nh))

        self.anns_by_img = anns_by_img

        if rare_oversample and augment:
            extra = [r for r in self.records if r.get("n_rare", 0) >= 2]
            self.records = self.records + extra

    def __len__(self) -> int:
        return len(self.records)

    def _load_pair(self, rec: dict) -> tuple[np.ndarray, np.ndarray]:
        bgr = cv2.imread(rec["rgb_path"], cv2.IMREAD_COLOR)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        ir = cv2.imread(rec["ir_path"], cv2.IMREAD_GRAYSCALE)
        if rgb.shape[0] != IMG_H or rgb.shape[1] != IMG_W:
            rgb = cv2.resize(rgb, (IMG_W, IMG_H), interpolation=cv2.INTER_LINEAR)
        if ir.shape[0] != IMG_H or ir.shape[1] != IMG_W:
            ir = cv2.resize(ir, (IMG_W, IMG_H), interpolation=cv2.INTER_LINEAR)
        return rgb, ir

    def _apply_geom_aug(
        self, rgb: np.ndarray, ir: np.ndarray, boxes: np.ndarray, rng: np.random.Generator
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if rng.random() < 0.5:
            rgb = rgb[:, ::-1, :].copy()
            ir = ir[:, ::-1].copy()
            if len(boxes) > 0:
                boxes[:, 1] = 1.0 - boxes[:, 1]
        if rng.random() < 0.2:
            rgb = rgb[::-1, :, :].copy()
            ir = ir[::-1, :].copy()
            if len(boxes) > 0:
                boxes[:, 2] = 1.0 - boxes[:, 2]
        if rng.random() < 0.7:
            scale = float(rng.uniform(0.75, 1.25))
            tx = float(rng.uniform(-0.10, 0.10)) * IMG_W
            ty = float(rng.uniform(-0.10, 0.10)) * IMG_H
            M = np.float32([[scale, 0.0, (1.0 - scale) * IMG_W * 0.5 + tx], [0.0, scale, (1.0 - scale) * IMG_H * 0.5 + ty]])
            rgb = cv2.warpAffine(rgb, M, (IMG_W, IMG_H), borderValue=(0, 0, 0))
            ir = cv2.warpAffine(ir, M, (IMG_W, IMG_H), borderValue=114)
            if len(boxes) > 0:
                cx = boxes[:, 1] * IMG_W
                cy = boxes[:, 2] * IMG_H
                bw = boxes[:, 3] * IMG_W
                bh = boxes[:, 4] * IMG_H
                x1 = np.clip((cx - bw * 0.5) * scale + M[0, 2], 0, IMG_W)
                y1 = np.clip((cy - bh * 0.5) * scale + M[1, 2], 0, IMG_H)
                x2 = np.clip((cx + bw * 0.5) * scale + M[0, 2], 0, IMG_W)
                y2 = np.clip((cy + bh * 0.5) * scale + M[1, 2], 0, IMG_H)
                nbw = x2 - x1
                nbh = y2 - y1
                keep = (nbw >= 4.0) & (nbh >= 4.0) & ((nbw * nbh) / np.maximum(bw * bh * scale * scale, 1.0) >= 0.25)
                if keep.any():
                    boxes = np.stack(
                        [
                            boxes[keep, 0],
                            (x1[keep] + x2[keep]) * 0.5 / IMG_W,
                            (y1[keep] + y2[keep]) * 0.5 / IMG_H,
                            nbw[keep] / IMG_W,
                            nbh[keep] / IMG_H,
                        ],
                        axis=1,
                    )
                else:
                    boxes = np.zeros((0, 5), dtype=np.float32)

        if rng.random() < 0.6:
            gain = float(rng.uniform(0.78, 1.22))
            bias = float(rng.uniform(-10.0, 10.0))
            rgb = np.clip(rgb.astype(np.float32) * gain + bias, 0, 255).astype(np.uint8)
        if rng.random() < 0.6:
            gain_ir = float(rng.uniform(0.86, 1.14))
            bias_ir = float(rng.uniform(-10.0, 10.0))
            ir = np.clip(ir.astype(np.float32) * gain_ir + bias_ir, 0, 255).astype(np.uint8)
        return rgb, ir, boxes

    def _apply_robust_sensor_aug(
        self, rgb: np.ndarray, ir: np.ndarray, rng: np.random.Generator
    ) -> tuple[np.ndarray, np.ndarray, float]:
        """
        Returns (rgb, ir, gate_target):
          gate_target = -1.0 -> unconstrained (both sensors alive)
          gate_target = 0.02 -> EO dead -> gate should route to pure IR
          gate_target = 0.98 -> IR washout -> gate should route to pure EO
        """
        gate_target = -1.0
        if self.robust_mode == "balanced":
            # Balanced curriculum: 72% clean sensor pairs + 35% parallax + 28% sensor corruption
            p_par = 0.35
            p_eo_dead = 0.10
            p_eo_glare = 0.15
            p_ir_wash = 0.25
            p_ir_noise = 0.30
        else:
            p_par = 0.55
            p_eo_dead = 0.16
            p_eo_glare = 0.28
            p_ir_wash = 0.42
            p_ir_noise = 0.52

        if rng.random() < p_par:
            dx = int(rng.integers(-14, 15))
            dy = int(rng.integers(-8, 9))
            rgb = shift_image(rgb, dx, dy)

        u = rng.random()
        if u < p_eo_dead:
            rgb = np.zeros_like(rgb)
            gate_target = 0.02
        elif u < p_eo_glare:
            h, w = ir.shape
            cx = float(rng.uniform(0.15, 0.85) * w)
            cy = float(rng.uniform(0.15, 0.85) * h)
            rad = float(rng.uniform(80.0, 180.0))
            yy, xx = np.mgrid[0:h, 0:w]
            flare = np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2.0 * rad * rad))
            rgb = np.clip(rgb.astype(np.float32) + flare[:, :, None] * float(rng.uniform(140.0, 220.0)), 0, 255).astype(np.uint8)
        elif u < p_ir_wash:
            mean_val = float(rng.uniform(100.0, 155.0))
            ir = np.clip(mean_val + rng.normal(0.0, 5.0, size=ir.shape), 0, 255).astype(np.uint8)
            gate_target = 0.98
        elif u < p_ir_noise:
            h, w = ir.shape
            stripe = rng.normal(0.0, 12.0, size=(1, w)).astype(np.float32)
            noise = rng.normal(0.0, 10.0, size=(h, w)).astype(np.float32)
            ir = np.clip(ir.astype(np.float32) * 0.7 + 38.0 + stripe + noise, 0, 255).astype(np.uint8)
        return rgb, ir, gate_target

    def __getitem__(self, idx: int) -> dict[str, Any]:
        rec = self.records[idx]
        rgb, ir = self._load_pair(rec)
        raw_anns = self.anns_by_img.get(int(rec["image_id"]), [])
        boxes = np.array(raw_anns, dtype=np.float32) if raw_anns else np.zeros((0, 5), dtype=np.float32)
        gate_target = -1.0

        if self.augment:
            rng = np.random.default_rng()
            rgb, ir, boxes = self._apply_geom_aug(rgb, ir, boxes, rng)
            if self.robust_aug and self.modality == "eoir":
                rgb, ir, gate_target = self._apply_robust_sensor_aug(rgb, ir, rng)
        else:
            rgb, ir = apply_stress_regime(rgb, ir, self.stress_regime, seed=int(rec["image_id"]) + 991)

        img_tensor = pack_tensor(rgb, ir, self.modality)
        return {
            "img": img_tensor,
            "boxes": torch.from_numpy(boxes),
            "image_id": int(rec["image_id"]),
            "regime": rec["regime"],
            "file_name": rec["file_name"],
            "gate_target": gate_target,
        }


def collate_detection(batch: list[dict[str, Any]]) -> dict[str, Any]:
    imgs = torch.stack([b["img"] for b in batch], dim=0)
    batch_idx_list = []
    cls_list = []
    bbox_list = []
    for i, b in enumerate(batch):
        bx = b["boxes"]
        if len(bx) > 0:
            batch_idx_list.append(torch.full((len(bx),), float(i), dtype=torch.float32))
            cls_list.append(bx[:, 0:1])
            bbox_list.append(bx[:, 1:5])
    if batch_idx_list:
        batch_idx = torch.cat(batch_idx_list, dim=0)
        cls = torch.cat(cls_list, dim=0)
        bboxes = torch.cat(bbox_list, dim=0)
    else:
        batch_idx = torch.zeros((0,), dtype=torch.float32)
        cls = torch.zeros((0, 1), dtype=torch.float32)
        bboxes = torch.zeros((0, 4), dtype=torch.float32)
    gate_targets = torch.tensor([float(b.get("gate_target", -1.0)) for b in batch], dtype=torch.float32)
    return {
        "img": imgs,
        "batch_idx": batch_idx,
        "cls": cls,
        "bboxes": bboxes,
        "gate_targets": gate_targets,
        "image_ids": [b["image_id"] for b in batch],
        "regimes": [b["regime"] for b in batch],
    }
