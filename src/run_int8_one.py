"""Fast single-model Round 5 Static INT8 QDQ & Calibration Skew runner (saves incrementally)."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

from src.evaluator import evaluate_suite, predict_onnx
from src.quant_int8 import benchmark_latency_bs1, quantize_model

ROOT = Path(__file__).resolve().parents[1]
SPLITS_DIR = ROOT / "artifacts" / "splits"
RUNS_DIR = ROOT / "runs"
INT8_DIR = ROOT / "artifacts" / "int8_models"


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--run_name", required=True)
    p.add_argument("--modality", required=True, choices=["rgb", "ir", "eoir"])
    p.add_argument("--eval_split", default="val_1469")
    p.add_argument("--regimes", nargs="+", default=["clean"])
    p.add_argument(
        "--variants",
        nargs="+",
        default=[
            "fp32",
            "minmax:calib_day_128:full_int8",
            "entropy:calib_day_128:full_int8",
            "entropy:calib_strat_128:full_int8",
            "entropy:calib_strat_128:head_protected",
        ],
    )
    args = p.parse_args()

    INT8_DIR.mkdir(parents=True, exist_ok=True)
    out_path = ROOT / "artifacts" / f"int8_{args.run_name}_{args.eval_split}.json"
    data: dict[str, Any] = json.loads(out_path.read_text()) if out_path.exists() else {
        "run_name": args.run_name,
        "modality": args.modality,
        "eval_split": args.eval_split,
        "variants": {},
    }

    fp32 = RUNS_DIR / args.run_name / "best_fp32.onnx"
    in_ch = 4 if args.modality == "eoir" else 3
    t0 = time.perf_counter()

    for spec in args.variants:
        if spec == "fp32":
            ms_bs1 = benchmark_latency_bs1(fp32, in_channels=in_ch)
            res = evaluate_suite(
                lambda ldr: predict_onnx(fp32, ldr, num_threads=8),
                SPLITS_DIR / f"{args.eval_split}.json",
                SPLITS_DIR / f"{args.eval_split}_coco.json",
                modality=args.modality,
                regimes=args.regimes,
                batch_size=16,
                num_workers=4,
            )
            data["variants"]["fp32"] = {
                "onnx_path": str(fp32),
                "audit": {
                    "file_mb": round(fp32.stat().st_size / (1024 * 1024), 2),
                    "bs1_cpu_ms": ms_bs1,
                    "int8_op_coverage_pct": 0.0,
                },
                "metrics": res,
            }
            r = res["regimes"]
            print(
                f"[{args.run_name} FP32] clean={r['clean']['mAP50']:.4f} day={r['day']['mAP50']:.4f} "
                f"dark={r['pitch_dark']['mAP50']:.4f} small={r['clean']['AP_small']:.4f} "
                f"| {data['variants']['fp32']['audit']['file_mb']}MB | {ms_bs1}ms",
                flush=True,
            )
        else:
            method, calib, policy = spec.split(":")
            tag = f"{args.run_name}__{method}__{calib}__{policy}"
            out_onnx = INT8_DIR / f"{tag}.onnx"
            audit = quantize_model(fp32, out_onnx, modality=args.modality, calib_split=calib, method=method, policy=policy)
            res = evaluate_suite(
                lambda ldr: predict_onnx(out_onnx, ldr, num_threads=8),
                SPLITS_DIR / f"{args.eval_split}.json",
                SPLITS_DIR / f"{args.eval_split}_coco.json",
                modality=args.modality,
                regimes=args.regimes,
                batch_size=16,
                num_workers=4,
            )
            data["variants"][spec] = {"onnx_path": str(out_onnx), "audit": audit, "metrics": res}
            r = res["regimes"]
            extra = ""
            if "parallax_12px" in r:
                extra = f" par={r['parallax_12px']['mAP50']:.4f} eo_dead={r['eo_dead']['mAP50']:.4f} ir_wash={r['ir_washout']['mAP50']:.4f} OpRob={res['operational_robustness_mAP50']:.4f}"
            print(
                f"[{args.run_name} {spec}] clean={r['clean']['mAP50']:.4f} day={r['day']['mAP50']:.4f} "
                f"dark={r['pitch_dark']['mAP50']:.4f} small={r['clean']['AP_small']:.4f}{extra} "
                f"| {audit['file_mb']}MB | {audit['int8_op_coverage_pct']}% INT8 | {audit['bs1_cpu_ms']}ms",
                flush=True,
            )
        out_path.write_text(json.dumps(data, indent=2))

    print(f"Saved {out_path} in {time.perf_counter() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
