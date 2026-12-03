"""Prepare full official DroneVehicleNoBorder splits (17,990 train / 1,469 val / 8,980 test)."""
from __future__ import annotations

import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
OUT_SPLITS_DIR = ROOT / "artifacts" / "dv_splits"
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
        img_id = int(img_info["id"])
        rgb_path = rgb_img_dir / fname
        ir_path = ir_img_dir / fname
        if not rgb_path.exists() or not ir_path.exists():
            continue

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
                "rgb_rel": f"{split}_extracted/{split}/rgb/images/{fname}",
                "ir_rel": f"{split}_extracted/{split}/ir/images/{fname}",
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
    records.sort(key=lambda r: r["image_id"])
    return records


def stratified_sample(records: list[dict], target_total: int, rng: np.random.Generator) -> list[dict]:
    by_regime = defaultdict(list)
    for r in records:
        by_regime[r["regime"]].append(r)
    regimes = ["pitch_dark", "night", "dusk", "day"]
    base = target_total // len(regimes)
    selected = []
    for reg in regimes:
        pool = list(by_regime[reg])
        idx = rng.permutation(len(pool))
        k = min(base, len(pool))
        selected.extend(pool[i] for i in idx[:k])
    if len(selected) < target_total:
        chosen = {r["image_id"] for r in selected}
        rem = [r for r in records if r["image_id"] not in chosen]
        idx = rng.permutation(len(rem))
        selected.extend(rem[i] for i in idx[: target_total - len(selected)])
    selected.sort(key=lambda r: r["image_id"])
    return selected


def build_coco_subset(orig_coco_path: Path, selected_records: list[dict], out_path: Path) -> dict:
    coco = json.loads(orig_coco_path.read_text())
    keep_ids = {r["image_id"] for r in selected_records}
    images = [im for im in coco["images"] if int(im["id"]) in keep_ids]
    anns = [a for a in coco["annotations"] if int(a["image_id"]) in keep_ids]
    sub = {"categories": coco["categories"], "images": images, "annotations": anns}
    out_path.write_text(json.dumps(sub))
    return {"n_images": len(images), "n_annotations": len(anns)}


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
    OUT_SPLITS_DIR.mkdir(parents=True, exist_ok=True)
    train_all = scan_split("train")
    val_all = scan_split("val")
    test_all = scan_split("test")

    rng = np.random.default_rng(SEED)
    day_pool = [r for r in train_all if r["regime"] == "day"]
    calib_day_256 = [day_pool[i] for i in rng.permutation(len(day_pool))[:256]]
    calib_day_256.sort(key=lambda r: r["image_id"])
    calib_strat_256 = stratified_sample(train_all, 256, rng)

    assert not ({r["rgb_rel"] for r in train_all} & {r["rgb_rel"] for r in val_all})
    assert not ({r["rgb_rel"] for r in train_all} & {r["rgb_rel"] for r in test_all})
    assert not ({r["rgb_rel"] for r in val_all} & {r["rgb_rel"] for r in test_all})

    outputs = {
        "train_17990": (train_all, DATA_DIR / "DV_train_ir.json"),
        "val_1469": (val_all, DATA_DIR / "DV_val_ir.json"),
        "test_8980": (test_all, DATA_DIR / "DV_test_ir.json"),
        "calib_day_256": (calib_day_256, DATA_DIR / "DV_train_ir.json"),
        "calib_strat_256": (calib_strat_256, DATA_DIR / "DV_train_ir.json"),
    }

    manifest = {"seed": SEED, "splits": {}}
    for name, (recs, coco_src) in outputs.items():
        rec_path = OUT_SPLITS_DIR / f"{name}.json"
        coco_path = OUT_SPLITS_DIR / f"{name}_coco.json"
        rec_path.write_text(json.dumps(recs))
        cstats = build_coco_subset(coco_src, recs, coco_path)
        manifest["splits"][name] = {
            **summarize(recs),
            "coco_annotations": cstats["n_annotations"],
            "sha256": hashlib.sha256(rec_path.read_bytes()).hexdigest()[:16],
        }
        print(f"Saved {name}: {manifest['splits'][name]}", flush=True)

    (OUT_SPLITS_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
