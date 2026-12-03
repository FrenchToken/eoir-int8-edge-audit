"""Generate clean real DroneVehicle before/after comparison PNGs from locked test predictions."""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

from src.dataset import apply_stress_regime

ROOT = Path(__file__).resolve().parents[1]
SPLITS_DIR = ROOT / "artifacts" / "splits"
PREDS_DIR = ROOT / "artifacts" / "locked_test_preds"
OUT_DIR = ROOT / "page" / "assets"

CLASSES = {1: "car", 2: "freight", 3: "truck", 4: "bus", 5: "van"}


def iou_xywh(a: list[float], b: list[float]) -> float:
    ax1, ay1, aw, ah = a
    bx1, by1, bw, bh = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax1 + aw, bx1 + bw), min(ay1 + ah, by1 + bh)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    return inter / max(aw * ah + bw * bh - inter, 1e-6)


def score_image(gts: list[dict], preds: list[dict], conf: float = 0.30) -> tuple[int, int, int]:
    """Return (tp, fn, fp) at IoU>=0.50, conf>=conf."""
    ps = sorted([p for p in preds if p["score"] >= conf], key=lambda x: -x["score"])
    matched = [False] * len(gts)
    tp = 0
    for p in ps:
        best_iou, best_j = 0.0, -1
        for j, g in enumerate(gts):
            if matched[j] or g["category_id"] != p["category_id"]:
                continue
            ov = iou_xywh(p["bbox"], g["bbox"])
            if ov > best_iou:
                best_iou, best_j = ov, j
        if best_iou >= 0.50 and best_j >= 0:
            matched[best_j] = True
            tp += 1
    fn = len(gts) - tp
    fp = len(ps) - tp
    return tp, fn, fp


def draw_panel(img_bgr: np.ndarray, gts: list[dict], preds: list[dict], title: str, badge_color: tuple[int, int, int], conf: float = 0.30) -> np.ndarray:
    vis = img_bgr.copy()
    ps = sorted([p for p in preds if p["score"] >= conf], key=lambda x: -x["score"])
    matched_g = [False] * len(gts)
    matched_p = [False] * len(ps)

    for i, p in enumerate(ps):
        best_iou, best_j = 0.0, -1
        for j, g in enumerate(gts):
            if matched_g[j] or g["category_id"] != p["category_id"]:
                continue
            ov = iou_xywh(p["bbox"], g["bbox"])
            if ov > best_iou:
                best_iou, best_j = ov, j
        if best_iou >= 0.50 and best_j >= 0:
            matched_g[best_j] = True
            matched_p[i] = True

    # Draw missed GT boxes in crisp red dashed/solid outline
    for j, g in enumerate(gts):
        if not matched_g[j]:
            x, y, w, h = [int(round(v)) for v in g["bbox"]]
            cv2.rectangle(vis, (x, y), (x + w, y + h), (55, 55, 235), 2)
            cv2.putText(vis, "MANQUE", (x, max(14, y - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (60, 60, 255), 1, cv2.LINE_AA)

    # Draw FP predictions in orange
    for i, p in enumerate(ps):
        if not matched_p[i]:
            x, y, w, h = [int(round(v)) for v in p["bbox"]]
            cv2.rectangle(vis, (x, y), (x + w, y + h), (0, 155, 255), 2)

    # Draw TP predictions in crisp bright green
    for i, p in enumerate(ps):
        if matched_p[i]:
            x, y, w, h = [int(round(v)) for v in p["bbox"]]
            cv2.rectangle(vis, (x, y), (x + w, y + h), (70, 220, 95), 2)
            lbl = f"{CLASSES[p['category_id']]} {int(p['score']*100)}%"
            cv2.putText(vis, lbl, (x, max(14, y - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (90, 240, 115), 1, cv2.LINE_AA)

    tp = sum(matched_g)
    fn = len(gts) - tp
    fp = sum(1 for m in matched_p if not m)

    # Clean top header bar
    overlay = vis.copy()
    cv2.rectangle(overlay, (0, 0), (vis.shape[1], 34), (18, 18, 22), -1)
    cv2.addWeighted(overlay, 0.80, vis, 0.20, 0, vis)
    cv2.rectangle(vis, (0, 0), (6, 34), badge_color, -1)
    cv2.putText(vis, f"{title}  |  Trouves: {tp}/{len(gts)}  Manques: {fn}  Faux: {fp}", (14, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.54, (245, 245, 245), 1, cv2.LINE_AA)
    return vis


def load_preds_by_img(path: Path) -> dict[int, list[dict]]:
    by_img = defaultdict(list)
    for p in json.loads(path.read_text()):
        by_img[p["image_id"]].append(p)
    return by_img


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    recs = json.loads((SPLITS_DIR / "test_locked_1500.json").read_text())
    coco = json.loads((SPLITS_DIR / "test_locked_1500_coco.json").read_text())
    gt_by_img = defaultdict(list)
    for a in coco["annotations"]:
        gt_by_img[a["image_id"]].append(a)
    rec_by_id = {r["image_id"]: r for r in recs}

    scenarios = [
        {
            "key": "case_pitch_dark",
            "regime": "clean",
            "filter_regime": "pitch_dark",
            "base_model": "B1_rgb_yolo26n",
            "base_label": "Camera couleur seule (B1)",
            "champ_model": "M3_INT8_100pct",
            "champ_label": "Notre GateEOIR INT8 (2,81 Mo)",
            "display": "ir_tint",
        },
        {
            "key": "case_ir_washout",
            "regime": "ir_washout",
            "filter_regime": "day",
            "base_model": "B4_naive4ch_yolo26n",
            "base_label": "Fusion naive 4-ch (B4)",
            "champ_model": "M3_INT8_100pct",
            "champ_label": "Notre GateEOIR INT8 (gate -> EO)",
            "display": "rgb",
        },
        {
            "key": "case_parallax",
            "regime": "parallax_12px",
            "filter_regime": "day",
            "base_model": "B4_naive4ch_yolo26n",
            "base_label": "Fusion naive 4-ch (B4)",
            "champ_model": "M3_INT8_100pct",
            "champ_label": "Notre GateEOIR INT8 (ParallaxAlign)",
            "display": "ir",
        },
        {
            "key": "case_eo_dead",
            "regime": "eo_dead",
            "filter_regime": None,
            "base_model": "B4_naive4ch_yolo26n",
            "base_label": "Fusion naive 4-ch (B4)",
            "champ_model": "M3_INT8_100pct",
            "champ_label": "Notre GateEOIR INT8 (gate -> IR)",
            "display": "ir",
        },
    ]

    picked_meta = {}
    for sc in scenarios:
        base_p = load_preds_by_img(PREDS_DIR / f"{sc['base_model']}_{sc['regime']}.json")
        champ_p = load_preds_by_img(PREDS_DIR / f"{sc['champ_model']}_{sc['regime']}.json")

        best_score = -999
        best_id = None
        for r in recs:
            if sc["filter_regime"] and r["regime"] != sc["filter_regime"]:
                continue
            iid = r["image_id"]
            gts = gt_by_img[iid]
            if not (4 <= len(gts) <= 10):
                continue
            btp, bfn, bfp = score_image(gts, base_p[iid])
            ctp, cfn, cfp = score_image(gts, champ_p[iid])
            # Prefer clean frames where champion catches almost all GT with few FPs and beats baseline clearly
            gain = (ctp - btp) * 3 - (cfp - bfp) - cfn * 2 - cfp
            if ctp >= len(gts) - 1 and ctp > btp + 1 and gain > best_score:
                best_score = gain
                best_id = iid

        assert best_id is not None, f"No candidate found for {sc['key']}"
        r = rec_by_id[best_id]
        rgb = cv2.cvtColor(cv2.imread(r["rgb_path"]), cv2.COLOR_BGR2RGB)
        ir = cv2.imread(r["ir_path"], cv2.IMREAD_GRAYSCALE)
        rgb_s, ir_s = apply_stress_regime(rgb, ir, sc["regime"], seed=best_id + 991)

        if sc["display"] == "rgb":
            bg_base = cv2.cvtColor(rgb_s, cv2.COLOR_RGB2BGR)
            bg_champ = bg_base.copy()
        elif sc["display"] == "ir_tint":
            # Left shows dark RGB (what B1 sees), Right shows IR (what GateEOIR routes to!)
            bg_base = cv2.cvtColor(rgb_s, cv2.COLOR_RGB2BGR)
            bg_champ = cv2.cvtColor(ir_s, cv2.COLOR_GRAY2BGR)
        else:
            bg_base = cv2.cvtColor(ir_s, cv2.COLOR_GRAY2BGR)
            bg_champ = bg_base.copy()

        gts = gt_by_img[best_id]
        p_left = draw_panel(bg_base, gts, base_p[best_id], sc["base_label"], (55, 55, 235))
        p_right = draw_panel(bg_champ, gts, champ_p[best_id], sc["champ_label"], (70, 220, 95))

        sep = np.full((p_left.shape[0], 6, 3), 24, dtype=np.uint8)
        combo = np.concatenate([p_left, sep, p_right], axis=1)
        out_file = OUT_DIR / f"{sc['key']}.png"
        cv2.imwrite(str(out_file), combo)

        btp, bfn, bfp = score_image(gts, base_p[best_id])
        ctp, cfn, cfp = score_image(gts, champ_p[best_id])
        picked_meta[sc["key"]] = {
            "image_id": best_id,
            "file_name": r["file_name"],
            "rgb_lum": r["rgb_lum"],
            "n_gt": len(gts),
            "base": {"tp": btp, "fn": bfn, "fp": bfp},
            "champ": {"tp": ctp, "fn": cfn, "fp": cfp},
            "out": str(out_file),
        }
        print(f"Saved {sc['key']} ({r['file_name']}, lum={r['rgb_lum']}): base={btp}/{len(gts)} (fp={bfp}) -> champ={ctp}/{len(gts)} (fp={cfp})")

    (OUT_DIR / "visuals_meta.json").write_text(json.dumps(picked_meta, indent=2))


if __name__ == "__main__":
    main()
