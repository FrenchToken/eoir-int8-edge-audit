"""
100x Thermal INT8 Gatekeeper — Exact Horvitz-Thompson Paired AP50 & Monthly-CV Scorer.

Preregistered protocol (work-2026-12-02-thermal-vision-literature.md):
- Metric: S(M) = pooled_AP50(M) * (1 - CV(monthly_AP50(M))), delta = S(INT8) - S(FP32)
- Sampling rule uses ZERO validation labels (computed strictly from frozen FP32 vs INT8 predictions + frame metadata).
- Validation labels stay strictly behind the scorer.
- Compares our method (Month-Stratified Clip + Disagreement PPS + Horvitz-Thompson 1/p_i)
  against 4 strict baselines + temporal-unstratified ablation across 1,000 preregistered draws.
- Evaluates pre-registered KILL criteria honestly without spin.
"""
from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

INTERVALS = {
    "jan": "202101",
    "feb": "202102",
    "mar": "202103",
    "apr": "202104",
    "may": "202005",
    "jun": "202006",
    "jul": "202007",
    "aug": "202008",
}
MONTH_NAMES = list(INTERVALS.keys())
PREFIX_TO_MONTH_IDX = {v: idx for idx, (_, v) in enumerate(INTERVALS.items())}
REC_THRS = np.linspace(0.0, 1.0, 101, dtype=np.float64)


def box_iou_matrix(boxes1: np.ndarray, boxes2: np.ndarray) -> np.ndarray:
    """Compute [N, M] pairwise IoU for xyxy boxes."""
    if len(boxes1) == 0 or len(boxes2) == 0:
        return np.zeros((len(boxes1), len(boxes2)), dtype=np.float32)
    area1 = np.maximum(0.0, boxes1[:, 2] - boxes1[:, 0]) * np.maximum(0.0, boxes1[:, 3] - boxes1[:, 1])
    area2 = np.maximum(0.0, boxes2[:, 2] - boxes2[:, 0]) * np.maximum(0.0, boxes2[:, 3] - boxes2[:, 1])
    lt = np.maximum(boxes1[:, None, :2], boxes2[None, :, :2])
    rb = np.minimum(boxes1[:, None, 2:], boxes2[None, :, 2:])
    wh = np.maximum(0.0, rb - lt)
    inter = wh[:, :, 0] * wh[:, :, 1]
    union = area1[:, None] + area2[None, :] - inter
    return np.where(union > 0.0, inter / union, 0.0).astype(np.float32)


def compute_unlabeled_disagreement(
    uids: list[str],
    preds_fp32: dict[str, dict[str, Any]],
    preds_int8: dict[str, dict[str, Any]],
    iou_match_thr: float = 0.50,
) -> np.ndarray:
    """
    Compute per-frame 0-label FP32 != INT8 disagreement score strictly from frozen predictions.
    Higher score = more detections dropped, hallucinated, shifted, or confidence-divergent.
    """
    n = len(uids)
    dis = np.zeros(n, dtype=np.float64)
    for i, uid in enumerate(uids):
        p0 = preds_fp32.get(uid, {"boxes": [], "scores": [], "labels": []})
        p1 = preds_int8.get(uid, {"boxes": [], "scores": [], "labels": []})
        b0 = np.asarray(p0["boxes"], dtype=np.float32).reshape(-1, 4)
        s0 = np.asarray(p0["scores"], dtype=np.float32).reshape(-1)
        l0 = np.asarray(p0["labels"], dtype=np.int32).reshape(-1)
        b1 = np.asarray(p1["boxes"], dtype=np.float32).reshape(-1, 4)
        s1 = np.asarray(p1["scores"], dtype=np.float32).reshape(-1)
        l1 = np.asarray(p1["labels"], dtype=np.int32).reshape(-1)

        if len(b0) == 0 and len(b1) == 0:
            continue
        if len(b0) == 0:
            dis[i] = float(s1.sum())
            continue
        if len(b1) == 0:
            dis[i] = float(s0.sum())
            continue

        total = 0.0
        classes = set(l0.tolist()) | set(l1.tolist())
        for c in classes:
            m0 = l0 == c
            m1 = l1 == c
            cb0, cs0 = b0[m0], s0[m0]
            cb1, cs1 = b1[m1], s1[m1]
            if len(cb0) == 0:
                total += float(cs1.sum())
                continue
            if len(cb1) == 0:
                total += float(cs0.sum())
                continue
            iou = box_iou_matrix(cb0, cb1)
            used0 = np.zeros(len(cb0), dtype=bool)
            used1 = np.zeros(len(cb1), dtype=bool)
            # Greedy match by highest IoU
            flat_order = np.argsort(-iou.ravel())
            for flat_idx in flat_order:
                r = int(flat_idx // len(cb1))
                col = int(flat_idx % len(cb1))
                if iou[r, col] < iou_match_thr:
                    break
                if used0[r] or used1[col]:
                    continue
                used0[r] = True
                used1[col] = True
                total += float(abs(cs0[r] - cs1[col]) + (1.0 - iou[r, col]) * max(cs0[r], cs1[col]))
            if (~used0).any():
                total += float(cs0[~used0].sum())
            if (~used1).any():
                total += float(cs1[~used1].sum())
        dis[i] = total
    return dis


class PrecomputedModelMatches:
    """
    Holds per-image COCO-exact AP50 matching outcomes for one model across all N validation images.
    Matching is per-image and independent of sampling weights, allowing exact Horvitz-Thompson
    reweighting in milliseconds across 1,000+ draws.
    """

    def __init__(
        self,
        uids: list[str],
        preds: dict[str, dict[str, Any]],
        targets: dict[str, dict[str, Any]],
        classes: list[int],
        iou_thr: float = 0.50,
        max_det: int = 100,
    ):
        self.n_images = len(uids)
        self.classes = classes
        self.n_classes = len(classes)
        cls_to_idx = {c: idx for idx, c in enumerate(classes)}

        self.gt_counts = np.zeros((self.n_images, self.n_classes), dtype=np.int32)
        # Flat arrays per class for ultra-fast vectorized indexing by image
        # Store per-image detection slices: starts[c, img], ends[c, img]
        det_img_lists: list[list[int]] = [[] for _ in range(self.n_classes)]
        det_score_lists: list[list[float]] = [[] for _ in range(self.n_classes)]
        det_tp_lists: list[list[int]] = [[] for _ in range(self.n_classes)]

        for img_i, uid in enumerate(uids):
            t = targets[uid]
            tb = np.asarray(t["boxes"], dtype=np.float32).reshape(-1, 4)
            tl = np.asarray(t["labels"], dtype=np.int32).reshape(-1)
            for c_val in tl.tolist():
                c_idx = cls_to_idx.get(c_val)
                if c_idx is not None:
                    self.gt_counts[img_i, c_idx] += 1

            p = preds.get(uid, {"boxes": [], "scores": [], "labels": []})
            pb = np.asarray(p["boxes"], dtype=np.float32).reshape(-1, 4)
            ps = np.asarray(p["scores"], dtype=np.float32).reshape(-1)
            pl = np.asarray(p["labels"], dtype=np.int32).reshape(-1)
            if len(pb) == 0:
                continue

            # Per-class greedy matching following COCOeval / torchmetrics (maxDet=100 per image per class)
            for c_idx, c_val in enumerate(classes):
                pm = pl == c_val
                if not pm.any():
                    continue
                cpb = pb[pm]
                cps = ps[pm]
                order = np.argsort(-cps, kind="mergesort")[:max_det]
                cpb = cpb[order]
                cps = cps[order]

                tm = tl == c_val
                if not tm.any():
                    det_img_lists[c_idx].extend([img_i] * len(cps))
                    det_score_lists[c_idx].extend(cps.tolist())
                    det_tp_lists[c_idx].extend([0] * len(cps))
                    continue

                ctb = tb[tm]
                iou = box_iou_matrix(cpb, ctb)
                gt_matched = np.zeros(len(ctb), dtype=bool)
                tps = np.zeros(len(cps), dtype=np.int8)
                for d_i in range(len(cps)):
                    best_iou = iou_thr - 1e-9
                    best_g = -1
                    row = iou[d_i]
                    for g_i in range(len(ctb)):
                        if not gt_matched[g_i] and row[g_i] >= best_iou:
                            best_iou = float(row[g_i])
                            best_g = g_i
                    if best_g >= 0:
                        gt_matched[best_g] = True
                        tps[d_i] = 1

                det_img_lists[c_idx].extend([img_i] * len(cps))
                det_score_lists[c_idx].extend(cps.tolist())
                det_tp_lists[c_idx].extend(tps.tolist())

        # Convert to contiguous CSR-like structures per class (sorted by img_i)
        self.det_img = [np.asarray(x, dtype=np.int32) for x in det_img_lists]
        self.det_score = [np.asarray(x, dtype=np.float32) for x in det_score_lists]
        self.det_tp = [np.asarray(x, dtype=np.float64) for x in det_tp_lists]

        # Build fast lookup offsets per image per class
        self.img_offsets = []
        for c_idx in range(self.n_classes):
            counts = np.bincount(self.det_img[c_idx], minlength=self.n_images)
            offs = np.zeros(self.n_images + 1, dtype=np.int32)
            offs[1:] = np.cumsum(counts)
            self.img_offsets.append(offs)


def weighted_ap50_subset(
    pm: PrecomputedModelMatches,
    sample_indices: np.ndarray,
    sample_weights: np.ndarray,
) -> tuple[float, list[float]]:
    """
    Compute Horvitz-Thompson weighted 101-point COCO AP50 over sample_indices with weights w_i = 1/p_i.
    Matches COCOeval / torchmetrics exactly when sample_indices = all images and sample_weights = 1.
    """
    aps = []
    for c_idx in range(pm.n_classes):
        total_gt_w = float(np.dot(pm.gt_counts[sample_indices, c_idx], sample_weights))
        if total_gt_w <= 0.0:
            continue

        offs = pm.img_offsets[c_idx]
        starts = offs[sample_indices]
        ends = offs[sample_indices + 1]
        lens = ends - starts
        total_dets = int(lens.sum())
        if total_dets == 0:
            aps.append(0.0)
            continue

        # Gather detection indices & weights for the sampled images
        scores = np.empty(total_dets, dtype=np.float32)
        tps = np.empty(total_dets, dtype=np.float64)
        ws = np.empty(total_dets, dtype=np.float64)
        pos = 0
        ds_arr = pm.det_score[c_idx]
        dt_arr = pm.det_tp[c_idx]
        for k in range(len(sample_indices)):
            ln = int(lens[k])
            if ln == 0:
                continue
            s0 = int(starts[k])
            s1 = int(ends[k])
            scores[pos : pos + ln] = ds_arr[s0:s1]
            tps[pos : pos + ln] = dt_arr[s0:s1]
            ws[pos : pos + ln] = sample_weights[k]
            pos += ln

        order = np.argsort(-scores, kind="mergesort")
        tps_sorted = tps[order]
        ws_sorted = ws[order]

        tp_cum = np.cumsum(tps_sorted * ws_sorted)
        fp_cum = np.cumsum((1.0 - tps_sorted) * ws_sorted)
        prec = tp_cum / np.maximum(tp_cum + fp_cum, 1e-12)
        rec = tp_cum / total_gt_w

        # Monotonic precision envelope from right to left (COCO standard)
        prec_env = np.maximum.accumulate(prec[::-1])[::-1]
        inds = np.searchsorted(rec, REC_THRS, side="left")
        q = np.zeros(101, dtype=np.float64)
        valid = inds < len(prec_env)
        q[valid] = prec_env[inds[valid]]
        aps.append(float(q.mean()))

    if not aps:
        return 0.0, []
    return float(np.mean(aps)), aps


def compute_official_score_weighted(
    pm: PrecomputedModelMatches,
    month_ids: np.ndarray,
    sample_indices: np.ndarray,
    sample_weights: np.ndarray,
) -> dict[str, Any]:
    """Compute pooled AP50, 8 monthly AP50s, monthly CV (ddof=1), and S = pooled_AP50 * (1 - CV)."""
    pooled_ap50, _ = weighted_ap50_subset(pm, sample_indices, sample_weights)
    s_months = month_ids[sample_indices]
    monthly = {}
    monthly_vals = []
    for m_idx, m_name in enumerate(MONTH_NAMES):
        mask = s_months == m_idx
        if mask.any():
            m_ap, _ = weighted_ap50_subset(pm, sample_indices[mask], sample_weights[mask])
        else:
            m_ap = 0.0
        monthly[m_name] = m_ap
        monthly_vals.append(m_ap)

    mean_m = float(np.mean(monthly_vals))
    cv = float(np.std(monthly_vals, ddof=1) / mean_m) if mean_m > 1e-12 else 1.0
    bal = float((1.0 - cv) * pooled_ap50)
    return {
        "pooled_ap50": pooled_ap50,
        "monthly_ap50": monthly,
        "monthly_cv": cv,
        "balanced_score": bal,
    }


def calibrate_pps_probs(weights: np.ndarray, budget: int, min_floor_ratio: float = 0.20) -> np.ndarray:
    """
    Convert nonnegative importance weights into exact inclusion probabilities p_i in (0, 1]
    such that sum(p_i) == budget and every p_i >= min_floor_ratio * (budget / N).
    Uses iterative capping so no probability exceeds 1.0.
    """
    n = len(weights)
    if budget >= n:
        return np.ones(n, dtype=np.float64)
    base_p = budget / float(n)
    w = np.maximum(weights.astype(np.float64), 0.0)
    if w.sum() <= 1e-12:
        return np.full(n, base_p, dtype=np.float64)
    w = w / w.sum()
    # Mix uniform floor + importance distribution so every frame has strictly positive p_i
    raw_p = budget * (min_floor_ratio / n + (1.0 - min_floor_ratio) * w)

    # Water-filling cap at 1.0 preserving exact sum == budget
    p = raw_p.copy()
    for _ in range(30):
        over = p > 1.0
        if not over.any():
            break
        excess = float((p[over] - 1.0).sum())
        p[over] = 1.0
        under = p < 1.0
        if not under.any():
            break
        p[under] += excess * (p[under] / p[under].sum())
    p = np.clip(p, 1e-9, 1.0)
    return p


def systematic_pps_sample(
    indices: np.ndarray,
    probs: np.ndarray,
    clip_order_groups: np.ndarray | None,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Exact fixed-size Systematic PPS sampling without replacement.
    Randomly permutes clips (preserving temporal spread across clips!) and draws U ~ Uniform(0, 1).
    Exact marginal inclusion probability of item k is literally probs[k]!
    """
    if clip_order_groups is not None:
        # Permute clip IDs, and randomly permute frames inside each clip
        unique_clips = np.unique(clip_order_groups)
        rng.shuffle(unique_clips)
        clip_rank = {int(c): r for r, c in enumerate(unique_clips)}
        ranks = np.array([clip_rank[int(c)] for c in clip_order_groups], dtype=np.int64)
        jitter = rng.random(len(indices))
        order = np.lexsort((jitter, ranks))
    else:
        order = rng.permutation(len(indices))

    ord_idx = indices[order]
    ord_p = probs[order]
    cdf = np.cumsum(ord_p)
    target_n = int(round(float(cdf[-1])))
    if target_n <= 0:
        return np.empty(0, dtype=np.int32), np.empty(0, dtype=np.float64)
    u = float(rng.random())
    targets = u + np.arange(target_n, dtype=np.float64)
    chosen_pos = np.searchsorted(cdf, targets, side="right")
    chosen_pos = np.clip(chosen_pos, 0, len(ord_idx) - 1)
    # Deduplicate safety (impossible when all p_i <= 1.0 except float rounding at end)
    chosen_pos = np.unique(chosen_pos)
    return ord_idx[chosen_pos], ord_p[chosen_pos]


def allocate_month_budgets(month_counts: np.ndarray, total_budget: int, mode: str = "balanced") -> np.ndarray:
    """Allocate integer budgets across the 8 months summing to total_budget."""
    m = len(month_counts)
    if mode == "balanced":
        # Equal across months (since CV weights every month equally 1/8!), capped by month_counts
        raw = np.full(m, total_budget / float(m), dtype=np.float64)
    else:
        raw = total_budget * (month_counts / float(month_counts.sum()))
    raw = np.minimum(raw, month_counts.astype(np.float64))
    b = np.floor(raw).astype(int)
    rem = total_budget - int(b.sum())
    if rem > 0:
        frac = raw - b
        order = np.argsort(-frac)
        for idx in order:
            if rem <= 0:
                break
            if b[idx] < month_counts[idx]:
                b[idx] += 1
                rem -= 1
    return b


def run_sampler_draws(
    method_name: str,
    pm_fp32: PrecomputedModelMatches,
    pm_int8: PrecomputedModelMatches,
    month_ids: np.ndarray,
    clip_ids: np.ndarray,
    disagreement: np.ndarray,
    budget: int,
    n_draws: int,
    seed: int,
    true_delta: float,
    gamma_floor: float = 0.20,
    dis_power: float = 0.75,
) -> dict[str, Any]:
    """Run n_draws independent draws for one sampling method and evaluate against true_delta."""
    n = len(month_ids)
    rng = np.random.default_rng(seed)

    if method_name == "zero_label_guess":
        errs = np.abs(0.0 - true_delta)
        return {
            "method": method_name,
            "budget": 0,
            "n_draws": n_draws,
            "true_delta": round(true_delta, 6),
            "mean_est_delta": 0.0,
            "bias": round(-true_delta, 6),
            "rmse": round(float(errs), 6),
            "mae": round(float(errs), 6),
            "p95_abs_err": round(float(errs), 6),
            "p99_abs_err": round(float(errs), 6),
            "fail_rate_0_010": 1.0 if errs > 0.010 else 0.0,
            "pass_100x_criterion": bool(errs <= 0.010),
        }

    # Pre-build month partitions and probabilities once per method
    month_indices = [np.where(month_ids == m)[0] for m in range(len(MONTH_NAMES))]
    month_counts = np.array([len(ix) for ix in month_indices], dtype=np.int32)
    month_budgets = allocate_month_budgets(month_counts, budget, mode="balanced")

    # Precompute probabilities for PPS methods
    dis_score = np.power(np.maximum(disagreement, 0.0), dis_power)
    # Add small positive baseline in case disagreement is identically 0 (identical-export control!)
    global_probs = calibrate_pps_probs(dis_score, budget, min_floor_ratio=gamma_floor)
    month_pps_probs = [
        calibrate_pps_probs(dis_score[month_indices[m]], int(month_budgets[m]), min_floor_ratio=gamma_floor)
        for m in range(len(MONTH_NAMES))
    ]
    month_unif_probs = [
        np.full(len(month_indices[m]), month_budgets[m] / max(len(month_indices[m]), 1), dtype=np.float64)
        for m in range(len(MONTH_NAMES))
    ]
    # Precompute clips per month for month-stratified random clips baseline
    month_clips = []
    for m in range(len(MONTH_NAMES)):
        ix = month_indices[m]
        c_to_frames = defaultdict(list)
        for frame_i in ix:
            c_to_frames[int(clip_ids[frame_i])].append(int(frame_i))
        month_clips.append(list(c_to_frames.values()))

    est_deltas = np.empty(n_draws, dtype=np.float64)
    est_s0 = np.empty(n_draws, dtype=np.float64)
    est_s1 = np.empty(n_draws, dtype=np.float64)

    for d in range(n_draws):
        if method_name == "uniform_frames":
            s_idx = rng.choice(n, size=budget, replace=False)
            s_w = np.full(len(s_idx), n / float(budget), dtype=np.float64)

        elif method_name == "month_strat_random_clips":
            # Sample clips randomly within each month (systematic across clips -> exact inclusion prob = b_m / N_m)
            all_idx = []
            all_w = []
            for m in range(len(MONTH_NAMES)):
                bm = int(month_budgets[m])
                if bm == 0:
                    continue
                clips = list(month_clips[m])
                rng.shuffle(clips)
                # Take frames from randomly selected clips (up to 4 frames per clip to spread across clips, or full clip)
                # Using 2-stage cluster: pick clips without replacement, sample fixed fraction inside -> exact p_i = bm / N_m
                flat = np.concatenate([rng.permutation(c) for c in clips])
                # Take contiguous block with random start on circle -> exact marginal p_i = bm / len(flat)
                start = int(rng.integers(0, len(flat)))
                chosen = np.take(flat, np.arange(start, start + bm), mode="wrap")
                all_idx.append(chosen)
                all_w.append(np.full(len(chosen), len(flat) / float(bm), dtype=np.float64))
            s_idx = np.concatenate(all_idx)
            s_w = np.concatenate(all_w)

        elif method_name == "month_strat_random_frames":
            all_idx = []
            all_w = []
            for m in range(len(MONTH_NAMES)):
                bm = int(month_budgets[m])
                if bm == 0:
                    continue
                chosen = rng.choice(month_indices[m], size=bm, replace=False)
                all_idx.append(chosen)
                all_w.append(np.full(bm, len(month_indices[m]) / float(bm), dtype=np.float64))
            s_idx = np.concatenate(all_idx)
            s_w = np.concatenate(all_w)

        elif method_name == "unweighted_disagreement":
            # Oversample disagreement frames WITHOUT temporal stratification and WITHOUT 1/p_i correction!
            chosen, _ = systematic_pps_sample(np.arange(n, dtype=np.int32), global_probs, None, rng)
            s_idx = chosen
            s_w = np.ones(len(s_idx), dtype=np.float64)  # Unweighted -> biased!

        elif method_name == "disagreement_pps_ht_no_month_strat":
            chosen, chosen_p = systematic_pps_sample(np.arange(n, dtype=np.int32), global_probs, clip_ids, rng)
            s_idx = chosen
            s_w = 1.0 / chosen_p

        elif method_name == "ours_month_clip_disagreement_ht":
            all_idx = []
            all_w = []
            for m in range(len(MONTH_NAMES)):
                ix = month_indices[m]
                if int(month_budgets[m]) == 0:
                    continue
                chosen, chosen_p = systematic_pps_sample(ix, month_pps_probs[m], clip_ids[ix], rng)
                all_idx.append(chosen)
                all_w.append(1.0 / chosen_p)
            s_idx = np.concatenate(all_idx)
            s_w = np.concatenate(all_w)
        else:
            raise ValueError(f"Unknown method: {method_name}")

        r0 = compute_official_score_weighted(pm_fp32, month_ids, s_idx, s_w)
        r1 = compute_official_score_weighted(pm_int8, month_ids, s_idx, s_w)
        est_s0[d] = r0["balanced_score"]
        est_s1[d] = r1["balanced_score"]
        est_deltas[d] = r1["balanced_score"] - r0["balanced_score"]

    abs_err = np.abs(est_deltas - true_delta)
    fail_rate = float(np.mean(abs_err > 0.010))
    return {
        "method": method_name,
        "budget": budget,
        "n_draws": n_draws,
        "true_delta": round(float(true_delta), 6),
        "mean_est_delta": round(float(est_deltas.mean()), 6),
        "std_est_delta": round(float(est_deltas.std(ddof=1)), 6),
        "bias": round(float(est_deltas.mean() - true_delta), 6),
        "rmse": round(float(np.sqrt(np.mean((est_deltas - true_delta) ** 2))), 6),
        "mae": round(float(abs_err.mean()), 6),
        "p90_abs_err": round(float(np.percentile(abs_err, 90)), 6),
        "p95_abs_err": round(float(np.percentile(abs_err, 95)), 6),
        "p99_abs_err": round(float(np.percentile(abs_err, 99)), 6),
        "max_abs_err": round(float(abs_err.max()), 6),
        "fail_rate_0_010": round(fail_rate, 4),
        "pass_100x_criterion": bool(fail_rate <= 0.05),
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--targets_json", required=True, help="Official RTIOD valid_targets.json")
    p.add_argument("--valid_coco_json", required=True, help="Valid.json for clip metadata")
    p.add_argument("--preds_fp32", required=True)
    p.add_argument("--preds_int8_std", required=True)
    p.add_argument("--preds_int8_bad", required=True)
    p.add_argument("--preds_int8_selfrepair", default="")
    p.add_argument("--preds_int8_selfrepair_bad", default="")
    p.add_argument("--out_json", required=True)
    p.add_argument("--n_draws", type=int, default=1000)
    p.add_argument("--seed", type=int, default=20261202)
    args = p.parse_args()

    t0 = time.time()
    print("Loading valid_targets.json and clip metadata...", flush=True)
    targets = json.loads(Path(args.targets_json).read_text())
    val_coco = json.loads(Path(args.valid_coco_json).read_text())

    # Map uid -> clip_id using file_name (e.g. frames/20200514/clip_21_2239/image_0015.jpg)
    uid_to_clip_str = {}
    for im in val_coco["images"]:
        uid = str(im.get("uid", im["id"]))
        fn = im["file_name"]
        parts = fn.split("/")
        clip_key = "/".join(parts[:-1]) if len(parts) > 1 else uid[:8]
        uid_to_clip_str[uid] = clip_key

    uids = sorted(targets.keys())
    n = len(uids)
    month_ids = np.zeros(n, dtype=np.int32)
    clip_strs = []
    for i, uid in enumerate(uids):
        pref = uid[:6]
        month_ids[i] = PREFIX_TO_MONTH_IDX[pref]
        clip_strs.append(uid_to_clip_str.get(uid, uid[:12]))
    unique_clip_strs = sorted(set(clip_strs))
    clip_map = {c: idx for idx, c in enumerate(unique_clip_strs)}
    clip_ids = np.array([clip_map[c] for c in clip_strs], dtype=np.int32)

    print(f"Loaded {n} frames, {len(unique_clip_strs)} clips, {len(MONTH_NAMES)} months in {time.time()-t0:.1f}s", flush=True)

    # Load model predictions
    model_files = {
        "M_fp32": args.preds_fp32,
        "M_int8_std": args.preds_int8_std,
        "M_int8_bad": args.preds_int8_bad,
    }
    if args.preds_int8_selfrepair and Path(args.preds_int8_selfrepair).exists():
        model_files["M_int8_selfrepair_std"] = args.preds_int8_selfrepair
    if args.preds_int8_selfrepair_bad and Path(args.preds_int8_selfrepair_bad).exists():
        model_files["M_int8_selfrepair_bad"] = args.preds_int8_selfrepair_bad

    preds_by_model = {}
    pm_by_model = {}
    full_scores = {}
    all_idx = np.arange(n, dtype=np.int32)
    ones_w = np.ones(n, dtype=np.float64)

    for mname, fpath in model_files.items():
        t1 = time.time()
        preds = json.loads(Path(fpath).read_text())
        preds_by_model[mname] = preds
        pm = PrecomputedModelMatches(uids, preds, targets, classes=[1, 2, 3, 4], iou_thr=0.50, max_det=100)
        pm_by_model[mname] = pm
        sc = compute_official_score_weighted(pm, month_ids, all_idx, ones_w)
        full_scores[mname] = sc
        print(
            f"  [{mname}] FULL ({time.time()-t1:.1f}s) pooled_AP50={sc['pooled_ap50']:.4f} "
            f"CV={sc['monthly_cv']:.4f} balanced={sc['balanced_score']:.4f} apr={sc['monthly_ap50']['apr']:.4f}",
            flush=True,
        )

    # Pairs to evaluate under preregistered protocol
    pairs = [
        ("int8_std_vs_fp32", "M_fp32", "M_int8_std"),
        ("identical_control", "M_fp32", "M_fp32"),
        ("int8_bad_vs_fp32", "M_fp32", "M_int8_bad"),
    ]
    if "M_int8_selfrepair_std" in pm_by_model:
        pairs.append(("int8_selfrepair_std_vs_fp32", "M_fp32", "M_int8_selfrepair_std"))
    if "M_int8_selfrepair_bad" in pm_by_model:
        pairs.append(("int8_selfrepair_bad_vs_fp32", "M_fp32", "M_int8_selfrepair_bad"))

    methods = [
        "ours_month_clip_disagreement_ht",
        "uniform_frames",
        "month_strat_random_clips",
        "month_strat_random_frames",
        "unweighted_disagreement",
        "disagreement_pps_ht_no_month_strat",
        "zero_label_guess",
    ]
    budgets = {
        "0.5pct_219": 219,
        "1.0pct_438": 438,
        "2.0pct_877": 877,
        "5.0pct_2192": 2192,
    }

    results: dict[str, Any] = {
        "dataset": {"n_frames": n, "n_clips": len(unique_clip_strs), "months": MONTH_NAMES},
        "n_draws": args.n_draws,
        "seed": args.seed,
        "full_label_scores": full_scores,
        "pairs": {},
    }

    for pair_key, m0, m1 in pairs:
        print(f"\n=== PAIR: {pair_key} ({m1} - {m0}) ===", flush=True)
        dis = compute_unlabeled_disagreement(uids, preds_by_model[m0], preds_by_model[m1])
        true_delta = full_scores[m1]["balanced_score"] - full_scores[m0]["balanced_score"]
        pair_res = {
            "m0": m0,
            "m1": m1,
            "true_delta": round(true_delta, 6),
            "disagreement_stats": {
                "mean": round(float(dis.mean()), 4),
                "p50": round(float(np.percentile(dis, 50)), 4),
                "p90": round(float(np.percentile(dis, 90)), 4),
                "p99": round(float(np.percentile(dis, 99)), 4),
                "nonzero_frac": round(float(np.mean(dis > 0.0)), 4),
            },
            "budgets": {},
        }
        for b_label, b_val in budgets.items():
            b_res = {}
            for m_idx, meth in enumerate(methods):
                r = run_sampler_draws(
                    method_name=meth,
                    pm_fp32=pm_by_model[m0],
                    pm_int8=pm_by_model[m1],
                    month_ids=month_ids,
                    clip_ids=clip_ids,
                    disagreement=dis,
                    budget=b_val,
                    n_draws=args.n_draws,
                    seed=args.seed + 1000 * m_idx + b_val,
                    true_delta=true_delta,
                )
                b_res[meth] = r
                if b_val == 438:
                    print(
                        f"  [B=438] {meth:36s} | true={true_delta:+.4f} est={r['mean_est_delta']:+.4f} "
                        f"RMSE={r['rmse']:.4f} p95={r['p95_abs_err']:.4f} fail>0.01={r['fail_rate_0_010']*100:5.1f}% "
                        f"{'PASS' if r['pass_100x_criterion'] else 'KILL'}",
                        flush=True,
                    )
            pair_res["budgets"][b_label] = b_res
        results["pairs"][pair_key] = pair_res

    # Evaluate PREREGISTERED KILL CRITERIA explicitly at B=438 across the 3 required arms
    required_arms = ["int8_std_vs_fp32", "identical_control", "int8_bad_vs_fp32"]
    ours_passes_all = all(
        results["pairs"][arm]["budgets"]["1.0pct_438"]["ours_month_clip_disagreement_ht"]["pass_100x_criterion"]
        for arm in required_arms
    )
    baseline_names = [
        "uniform_frames",
        "month_strat_random_clips",
        "month_strat_random_frames",
        "unweighted_disagreement",
        "zero_label_guess",
    ]
    baselines_passing_all = [
        bname
        for bname in baseline_names
        if all(results["pairs"][arm]["budgets"]["1.0pct_438"][bname]["pass_100x_criterion"] for arm in required_arms)
    ]

    verdicts = {
        "claim_100x_438_labels": "PASS" if ours_passes_all else "KILL",
        "claim_method_beats_all_baselines_at_438": "PASS" if (ours_passes_all and not baselines_passing_all) else "KILL",
        "ours_fail_rates_at_438": {
            arm: results["pairs"][arm]["budgets"]["1.0pct_438"]["ours_month_clip_disagreement_ht"]["fail_rate_0_010"]
            for arm in required_arms
        },
        "baselines_passing_all_3_arms_at_438": baselines_passing_all,
    }
    results["preregistered_verdicts"] = verdicts
    print("\n=== PREREGISTERED VERDICTS (B=438, 1,000 draws, tol=0.010, max fail=5%) ===", flush=True)
    print(json.dumps(verdicts, indent=2), flush=True)

    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2))
    print(f"Saved Gatekeeper results to {out_path}", flush=True)


if __name__ == "__main__":
    main()
