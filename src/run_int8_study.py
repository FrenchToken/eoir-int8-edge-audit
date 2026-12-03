"""Round 5: Real Static INT8 QDQ ONNX Quantization, Calibration Skew & Architecture Study."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

from src.evaluator import evaluate_suite, predict_onnx
from src.quant_int8 import audit_int8_graph, benchmark_latency_bs1, quantize_model

ROOT = Path(__file__).resolve().parents[1]
SPLITS_DIR = ROOT / "artifacts" / "splits"
RUNS_DIR = ROOT / "runs"
INT8_DIR = ROOT / "artifacts" / "int8_models"


def eval_fp32_onnx(run_name: str, modality: str, eval_split: str, regimes: list[str]) -> dict[str, Any]:
    fp32 = RUNS_DIR / run_name / "best_fp32.onnx"
    in_ch = 4 if modality == "eoir" else 3
    ms_bs1 = benchmark_latency_bs1(fp32, in_channels=in_ch)
    res = evaluate_suite(
        lambda ldr: predict_onnx(fp32, ldr, num_threads=8),
        SPLITS_DIR / f"{eval_split}.json",
        SPLITS_DIR / f"{eval_split}_coco.json",
        modality=modality,
        regimes=regimes,
        batch_size=16,
        num_workers=4,
    )
    return {
        "onnx_path": str(fp32),
        "file_mb": round(fp32.stat().st_size / (1024 * 1024), 2),
        "bs1_cpu_ms": ms_bs1,
        "int8_op_coverage_pct": 0.0,
        "metrics": res,
    }


def eval_int8_variant(
    run_name: str,
    modality: str,
    calib_split: str,
    method: str,
    policy: str,
    eval_split: str,
    regimes: list[str],
) -> dict[str, Any]:
    fp32 = RUNS_DIR / run_name / "best_fp32.onnx"
    tag = f"{run_name}__{method}__{calib_split}__{policy}"
    out_onnx = INT8_DIR / f"{tag}.onnx"
    audit = quantize_model(fp32, out_onnx, modality=modality, calib_split=calib_split, method=method, policy=policy)
    res = evaluate_suite(
        lambda ldr: predict_onnx(out_onnx, ldr, num_threads=8),
        SPLITS_DIR / f"{eval_split}.json",
        SPLITS_DIR / f"{eval_split}_coco.json",
        modality=modality,
        regimes=regimes,
        batch_size=16,
        num_workers=4,
    )
    return {
        "tag": tag,
        "onnx_path": str(out_onnx),
        "audit": audit,
        "metrics": res,
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--champion", default="M3_gate_eoir_distilled")
    p.add_argument("--eval_split", default="val_1469")
    p.add_argument("--part", choices=["arch_dfl", "calib_skew", "champion_full"], required=True)
    args = p.parse_args()

    INT8_DIR.mkdir(parents=True, exist_ok=True)
    out_path = ROOT / "artifacts" / f"int8_study_{args.part}_{args.eval_split}.json"
    results: dict[str, Any] = {"part": args.part, "eval_split": args.eval_split, "runs": {}}
    t0 = time.perf_counter()

    if args.part == "arch_dfl":
        # Head-to-head REAL Static INT8: YOLO11n (DFL reg_max=16) vs YOLO26n (DFL-free reg_max=1)
        for run_name in ["B3_ir_yolo11n", "B2_ir_yolo26n"]:
            print(f"=== {run_name} FP32 ONNX ===", flush=True)
            results["runs"][f"{run_name}__fp32"] = eval_fp32_onnx(run_name, "ir", args.eval_split, ["clean"])
            for method, policy in [
                ("minmax", "full_int8"),
                ("entropy", "full_int8"),
                ("entropy", "head_only_protected"),
            ]:
                key = f"{run_name}__{method}__{policy}"
                print(f"=== {key} ===", flush=True)
                results["runs"][key] = eval_int8_variant(
                    run_name, "ir", "calib_strat_128", method, policy, args.eval_split, ["clean"]
                )
                m = results["runs"][key]["metrics"]["regimes"]["clean"]
                a = results["runs"][key]["audit"]
                print(
                    f"  -> clean={m['mAP50']:.4f} dark={results['runs'][key]['metrics']['regimes']['pitch_dark']['mAP50']:.4f} "
                    f"small={m['AP_small']:.4f} | {a['file_mb']}MB | {a['int8_op_coverage_pct']}% INT8 | {a['bs1_cpu_ms']}ms",
                    flush=True,
                )

    elif args.part == "calib_skew":
        # Calibration skew & fusion architecture study: Naive 4-ch vs GateEOIR under Day-only vs Stratified calib
        for run_name in ["B4_naive4ch_yolo26n", "M2b_gate_eoir_supgate"]:
            print(f"=== {run_name} FP32 ONNX ===", flush=True)
            results["runs"][f"{run_name}__fp32"] = eval_fp32_onnx(run_name, "eoir", args.eval_split, ["clean"])
            for calib, method, policy in [
                ("calib_day_128", "minmax", "full_int8"),
                ("calib_day_128", "entropy", "full_int8"),
                ("calib_strat_128", "entropy", "full_int8"),
                ("calib_strat_128", "entropy", "head_protected"),
            ]:
                key = f"{run_name}__{method}__{calib}__{policy}"
                print(f"=== {key} ===", flush=True)
                results["runs"][key] = eval_int8_variant(
                    run_name, "eoir", calib, method, policy, args.eval_split, ["clean"]
                )
                r = results["runs"][key]["metrics"]["regimes"]
                a = results["runs"][key]["audit"]
                print(
                    f"  -> clean={r['clean']['mAP50']:.4f} day={r['day']['mAP50']:.4f} dark={r['pitch_dark']['mAP50']:.4f} "
                    f"small={r['clean']['AP_small']:.4f} | {a['file_mb']}MB | {a['int8_op_coverage_pct']}% INT8 | {a['bs1_cpu_ms']}ms",
                    flush=True,
                )

    elif args.part == "champion_full":
        run_name = args.champion
        regs = ["clean", "parallax_12px", "eo_dead", "ir_washout"]
        print(f"=== CHAMPION {run_name} FP32 ONNX ===", flush=True)
        results["runs"][f"{run_name}__fp32"] = eval_fp32_onnx(run_name, "eoir", args.eval_split, regs)
        for calib, method, policy in [
            ("calib_day_128", "minmax", "full_int8"),
            ("calib_strat_128", "entropy", "full_int8"),
            ("calib_strat_128", "entropy", "head_protected"),
            ("calib_strat_128", "percentile", "head_protected"),
        ]:
            key = f"{run_name}__{method}__{calib}__{policy}"
            print(f"=== {key} ===", flush=True)
            results["runs"][key] = eval_int8_variant(
                run_name, "eoir", calib, method, policy, args.eval_split, regs
            )
            res = results["runs"][key]["metrics"]
            r = res["regimes"]
            a = results["runs"][key]["audit"]
            print(
                f"  -> clean={r['clean']['mAP50']:.4f} dark={r['pitch_dark']['mAP50']:.4f} "
                f"parallax={r['parallax_12px']['mAP50']:.4f} eo_dead={r['eo_dead']['mAP50']:.4f} "
                f"ir_washout={r['ir_washout']['mAP50']:.4f} OpRob={res['operational_robustness_mAP50']:.4f} "
                f"| {a['file_mb']}MB | {a['int8_op_coverage_pct']}% INT8 | {a['bs1_cpu_ms']}ms",
                flush=True,
            )

    results["elapsed_sec"] = round(time.perf_counter() - t0, 1)
    out_path.write_text(json.dumps(results, indent=2))
    print(f"Saved {out_path} in {results['elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()
