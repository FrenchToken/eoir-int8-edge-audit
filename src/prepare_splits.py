"""Prepare deterministic, leakage-free DroneVehicleNoBorder splits & protocol manifest."""
from __future__ import annotations

import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
ARTIFACTS_DIR = ROOT / "artifacts"
SEED = 20261202


def classify_regime(rgb_lum: float) -> str:
    if rgb_lum < 25.0:
        return "pitch_dark"
    if rgb_lum < 55.0:
        return "night"
    if rgb_lum < 95.0:
        return "dusk"
    return "day"


def scan_split(split: str) -> list[dict]:
    ir_json_path = DATA_DIR / f"DV_{split}_ir.json"
    rgb_json_path = DATA_DIR / f"DV_{split}_rgb.json"
    ir_coco = json.loads(ir_json_path.read_text())
    rgb_coco = json.loads(rgb_json_path.read_text())

    ir_img_dir = DATA_DIR / f"{split}_extracted" / split / "ir" / "images"
    rgb_img_dir = DATA_DIR / f"{split}_extracted" / split / "rgb" / "images"

    ir_anns_by_img = defaultdict(list)
    for ann in ir_coco["annotations"]:
        ir_anns_by_img[ann["image_id"]].append(ann)

    rgb_anns_by_img = defaultdict(list)
    for ann in rgb_coco["annotations"]:
        rgb_anns_by_img[ann["image_id"]].append(ann)

    records = []
    for img_info in ir_coco["images"]:
        fname = img_info["file_name"]
        img_id = img_info["id"]
        rgb_path = rgb_img_dir / fname
        ir_path = ir_img_dir / fname
        if not rgb_path.exists() or not ir_path.exists():
            continue

        # Fast luminance estimate on 8x downsampled image (exact to <0.5 lum units)
        rgb_img = cv2.imread(str(rgb_path), cv2.IMREAD_REDUCED_COLOR_8)
        ir_img = cv2.imread(str(ir_path), cv2.IMREAD_REDUCED_GRAYSCALE_8)
        if rgb_img is None or ir_img is None:
            continue
        rgb_lum = float(rgb_img.mean())
        ir_lum = float(ir_img.mean())
        regime = classify_regime(rgb_lum)

        anns = ir_anns_by_img.get(img_id, [])
        rgb_anns = rgb_anns_by_img.get(img_id, [])
        small_cnt = sum(1 for a in anns if a["bbox"][2] * a["bbox"][3] < 32 * 32)
        rare_cnt = sum(1 for a in anns if a["category_id"] in (2, 3, 4, 5))

        records.append(
            {
                "split": split,
                "image_id": img_id,
                "file_name": fname,
                "rgb_path": str(rgb_path),
                "ir_path": str(ir_path),
                "width": int(img_info["width"]),
                "height": int(img_info["height"]),
                "rgb_lum": round(rgb_lum, 2),
                "ir_lum": round(ir_lum, 2),
                "regime": regime,
                "n_ir_anns": len(anns),
                "n_rgb_anns": len(rgb_anns),
                "n_small": small_cnt,
                "n_rare": rare_cnt,
            }
        )
    return records


def stratified_sample(
    records: list[dict], target_total: int, rng: np.random.Generator, per_regime: dict[str, int] | None = None
) -> list[dict]:
    by_regime = defaultdict(list)
    for r in records:
        by_regime[r["regime"]].append(r)

    regimes = ["pitch_dark", "night", "dusk", "day"]
    selected = []
    if per_regime is None:
        base = target_total // len(regimes)
        per_regime = {reg: base for reg in regimes}

    for reg in regimes:
        pool = list(by_regime[reg])
        idx = rng.permutation(len(pool))
        k = min(per_regime[reg], len(pool))
        selected.extend(pool[i] for i in idx[:k])

    # Top up if any bucket had fewer than requested
    if len(selected) < target_total:
        chosen_ids = {r["image_id"] for r in selected}
        rem = [r for r in records if r["image_id"] not in chosen_ids]
        idx = rng.permutation(len(rem))
        need = target_total - len(selected)
        selected.extend(rem[i] for i in idx[:need])

    selected.sort(key=lambda r: r["image_id"])
    return selected


def build_coco_subset(orig_coco_path: Path, selected_records: list[dict], out_path: Path) -> dict:
    coco = json.loads(orig_coco_path.read_text())
    keep_ids = {r["image_id"] for r in selected_records}
    images = [im for im in coco["images"] if im["id"] in keep_ids]
    anns = [a for a in coco["annotations"] if a["image_id"] in keep_ids]
    sub = {
        "categories": coco["categories"],
        "images": images,
        "annotations": anns,
    }
    out_path.write_text(json.dumps(sub))
    return {"n_images": len(images), "n_annotations": len(anns)}


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]


def summarize(records: list[dict]) -> dict:
    reg_counts = Counter(r["regime"] for r in records)
    return {
        "n_images": len(records),
        "n_ir_anns": sum(r["n_ir_anns"] for r in records),
        "n_small": sum(r["n_small"] for r in records),
        "n_rare": sum(r["n_rare"] for r in records),
        "regimes": dict(sorted(reg_counts.items())),
    }


def main() -> None:
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    splits_dir = ARTIFACTS_DIR / "splits"
    splits_dir.mkdir(parents=True, exist_ok=True)

    print("Scanning DroneVehicleNoBorder splits...")
    train_all = scan_split("train")
    val_all = scan_split("val")
    test_all = scan_split("test")

    print("Full train:", summarize(train_all))
    print("Full val:  ", summarize(val_all))
    print("Full test: ", summarize(test_all))

    rng = np.random.default_rng(SEED)

    # 1. Stratified training split (4,000 paired frames: 1,000 per illumination regime)
    train_4000 = stratified_sample(train_all, 4000, rng)
    # 2. Larger stratified training split (8,000 paired frames, superset of train_4000)
    t4_ids = {r["image_id"] for r in train_4000}
    train_rem = [r for r in train_all if r["image_id"] not in t4_ids]
    train_extra_4000 = stratified_sample(train_rem, 4000, rng)
    train_8000 = sorted(train_4000 + train_extra_4000, key=lambda r: r["image_id"])

    # 3. Calibration splits from train_all (disjoint from val and test)
    # Day-only 128 vs Day+Night Stratified 128 for Static INT8 calibration skew study!
    t4_day = [r for r in train_4000 if r["regime"] == "day"]
    calib_day_128 = [t4_day[i] for i in rng.permutation(len(t4_day))[:128]]
    calib_day_128.sort(key=lambda r: r["image_id"])
    calib_strat_128 = stratified_sample(train_4000, 128, rng)

    # 4. Full official val (1,469 pairs) — development benchmark
    val_1469 = sorted(val_all, key=lambda r: r["image_id"])

    # 5. Locked official test subset (1,500 stratified pairs: 375 per illumination regime)
    # Untouched until final Round 6 reporting!
    test_locked_1500 = stratified_sample(test_all, 1500, rng)

    # Disjointness audit
    assert not ({r["rgb_path"] for r in train_8000} & {r["rgb_path"] for r in val_1469})
    assert not ({r["rgb_path"] for r in train_8000} & {r["rgb_path"] for r in test_locked_1500})
    assert not ({r["rgb_path"] for r in val_1469} & {r["rgb_path"] for r in test_locked_1500})

    outputs = {
        "train_4000": (train_4000, DATA_DIR / "DV_train_ir.json"),
        "train_8000": (train_8000, DATA_DIR / "DV_train_ir.json"),
        "calib_day_128": (calib_day_128, DATA_DIR / "DV_train_ir.json"),
        "calib_strat_128": (calib_strat_128, DATA_DIR / "DV_train_ir.json"),
        "val_1469": (val_1469, DATA_DIR / "DV_val_ir.json"),
        "test_locked_1500": (test_locked_1500, DATA_DIR / "DV_test_ir.json"),
    }

    manifest = {
        "project": "sonora-eoir-int8",
        "dataset": "DroneVehicleNoBorder (640x512 paired RGB + LWIR)",
        "canonical_gt": "DV_*_ir.json (IR ground truth so pitch-dark targets are never dropped)",
        "seed": SEED,
        "classes": ["car", "freight_car", "truck", "bus", "van"],
        "splits": {},
    }

    for name, (recs, coco_src) in outputs.items():
        rec_path = splits_dir / f"{name}.json"
        coco_path = splits_dir / f"{name}_coco.json"
        rec_path.write_text(json.dumps(recs))
        coco_stats = build_coco_subset(coco_src, recs, coco_path)
        manifest["splits"][name] = {
            **summarize(recs),
            "coco_annotations_verified": coco_stats["n_annotations"],
            "records_file": str(rec_path),
            "coco_file": str(coco_path),
            "sha256": sha256_file(rec_path),
        }
        print(f"Saved {name}: {manifest['splits'][name]['n_images']} imgs, {manifest['splits'][name]['n_ir_anns']} anns, regimes={manifest['splits'][name]['regimes']}")

    manifest_path = ARTIFACTS_DIR / "protocol_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2))
    print(f"Wrote frozen protocol manifest to {manifest_path}")


if __name__ == "__main__":
    main()
