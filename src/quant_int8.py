"""Real Static INT8 QDQ ONNX Quantization, Calibration Skew Study & Operator Audit."""
from __future__ import annotations

import argparse
import json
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

from src.dataset import DroneVehicleEOIRDataset, collate_detection
from src.evaluator import evaluate_suite, predict_onnx

ROOT = Path(__file__).resolve().parents[1]
SPLITS_DIR = ROOT / "artifacts" / "splits"


class EOIRCalibrationReader(CalibrationDataReader):
    """Feeds real paired DroneVehicle frames into ONNX Runtime Static INT8 calibration."""

    def __init__(self, records_path: Path, coco_path: Path, modality: str, input_name: str, max_samples: int = 128):
        ds = DroneVehicleEOIRDataset(records_path, coco_path, modality=modality, augment=False, stress_regime="clean")
        if max_samples and len(ds.records) > max_samples:
            ds.records = ds.records[:max_samples]
        self.loader = DataLoader(ds, batch_size=1, shuffle=False, num_workers=0, collate_fn=collate_detection)
        self.input_name = input_name
        self._iter = iter(self.loader)

    def get_next(self) -> dict[str, np.ndarray] | None:
        batch = next(self._iter, None)
        if batch is None:
            return None
        return {self.input_name: batch["img"].numpy()}

    def rewind(self) -> None:
        self._iter = iter(self.loader)


def audit_int8_graph(onnx_path: Path) -> dict[str, Any]:
    """Verify exact QDQ Static INT8 coverage on Conv & MatMul operators in the ONNX graph."""
    model = onnx.load(str(onnx_path))
    graph = model.graph
    dequant_outputs = set()
    q_count = 0
    dq_count = 0
    for node in graph.node:
        if node.op_type == "QuantizeLinear":
            q_count += 1
        elif node.op_type == "DequantizeLinear":
            dq_count += 1
            for o in node.output:
                dequant_outputs.add(o)

    total_compute = 0
    int8_compute = 0
    protected_nodes = []
    for node in graph.node:
        if node.op_type in ("Conv", "MatMul", "Gemm"):
            total_compute += 1
            # In QDQ format, quantized Conv/MatMul receives activation & weight from DequantizeLinear
            if len(node.input) >= 2 and (node.input[0] in dequant_outputs) and (node.input[1] in dequant_outputs):
                int8_compute += 1
            else:
                protected_nodes.append(node.name or node.output[0])

    cov = round(100.0 * int8_compute / max(total_compute, 1), 1)
    return {
        "file_mb": round(onnx_path.stat().st_size / (1024 * 1024), 2),
        "total_conv_matmul": total_compute,
        "int8_conv_matmul": int8_compute,
        "int8_op_coverage_pct": cov,
        "quant_nodes": q_count,
        "dequant_nodes": dq_count,
        "fp32_protected_count": len(protected_nodes),
    }


def find_head_and_gate_nodes(onnx_path: Path, protect_gate: bool = True, protect_head: bool = True) -> list[str]:
    """Identify sensitive final Detect head (cv2/cv3) and ReliabilityGate Conv nodes to keep in FP32."""
    model = onnx.load(str(onnx_path))
    exclude = []
    for node in model.graph.node:
        if node.op_type not in ("Conv", "MatMul", "Gemm"):
            continue
        name = node.name or ""
        # Only the final Detect output layers (model.23 final 1x1 head convs + DFL conv) and the 2-layer reliability gate_net
        is_head = ("model.23" in name) and (any(tok in name for tok in (".2/Conv", "/dfl/")))
        is_gate = ("gate_net" in name)
        if (protect_head and is_head) or (protect_gate and is_gate):
            exclude.append(name)
    return exclude


def benchmark_latency_bs1(onnx_path: Path, in_channels: int, num_threads: int = 8, warmup: int = 15, runs: int = 60) -> float:
    """Measure real single-frame (batch=1, 512x640) CPU ONNXRuntime latency in ms."""
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = num_threads
    opts.inter_op_num_threads = 1
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess = ort.InferenceSession(str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name
    x = np.random.rand(1, in_channels, 512, 640).astype(np.float32)
    for _ in range(warmup):
        sess.run(None, {in_name: x})
    times = []
    for _ in range(runs):
        t0 = time.perf_counter()
        sess.run(None, {in_name: x})
        times.append((time.perf_counter() - t0) * 1000.0)
    return round(float(np.median(times)), 2)


def quantize_model(
    fp32_onnx: Path,
    out_int8_onnx: Path,
    modality: str,
    calib_split: str = "calib_strat_128",
    method: str = "entropy",
    policy: str = "head_protected",
) -> dict[str, Any]:
    """Run real ONNX Runtime Static QDQ INT8 quantization and return graph audit."""
    out_int8_onnx.parent.mkdir(parents=True, exist_ok=True)
    prep_onnx = out_int8_onnx.with_suffix(".prep.onnx")
    quant_pre_process(str(fp32_onnx), str(prep_onnx), skip_symbolic_shape=True)

    sess_tmp = ort.InferenceSession(str(prep_onnx), providers=["CPUExecutionProvider"])
    in_name = sess_tmp.get_inputs()[0].name
    in_ch = int(sess_tmp.get_inputs()[0].shape[1])

    reader = EOIRCalibrationReader(
        SPLITS_DIR / f"{calib_split}.json",
        SPLITS_DIR / f"{calib_split}_coco.json",
        modality=modality,
        input_name=in_name,
        max_samples=128,
    )

    method_map = {
        "minmax": CalibrationMethod.MinMax,
        "entropy": CalibrationMethod.Entropy,
        "percentile": CalibrationMethod.Percentile,
    }
    calib_method = method_map[method]

    nodes_to_exclude: list[str] = []
    if policy == "head_protected":
        nodes_to_exclude = find_head_and_gate_nodes(prep_onnx, protect_gate=True, protect_head=True)
    elif policy == "head_only_protected":
        nodes_to_exclude = find_head_and_gate_nodes(prep_onnx, protect_gate=False, protect_head=True)
    elif policy == "full_int8":
        nodes_to_exclude = []
    else:
        raise ValueError(f"Unknown policy: {policy}")

    extra_options: dict[str, Any] = {
        "ActivationSymmetric": False,
        "WeightSymmetric": True,
    }
    if method == "percentile":
        extra_options["CalibMovingAverage"] = False
        extra_options["Percentile"] = 99.95

    quantize_static(
        model_input=str(prep_onnx),
        model_output=str(out_int8_onnx),
        calibration_data_reader=reader,
        quant_format=QuantFormat.QDQ,
        activation_type=QuantType.QUInt8,
        weight_type=QuantType.QInt8,
        per_channel=True,
        calibrate_method=calib_method,
        op_types_to_quantize=["Conv", "MatMul", "Gemm"],
        nodes_to_exclude=nodes_to_exclude,
        extra_options=extra_options,
    )
    if prep_onnx.exists():
        prep_onnx.unlink()

    audit = audit_int8_graph(out_int8_onnx)
    audit["bs1_cpu_ms"] = benchmark_latency_bs1(out_int8_onnx, in_channels=in_ch)
    audit["calib_split"] = calib_split
    audit["method"] = method
    audit["policy"] = policy
    audit["excluded_nodes_count"] = len(nodes_to_exclude)
    return audit


def run_cli() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--fp32_onnx", required=True)
    p.add_argument("--out_int8", required=True)
    p.add_argument("--modality", required=True, choices=["rgb", "ir", "eoir"])
    p.add_argument("--calib_split", default="calib_strat_128", choices=["calib_day_128", "calib_strat_128"])
    p.add_argument("--method", default="entropy", choices=["minmax", "entropy", "percentile"])
    p.add_argument("--policy", default="head_protected", choices=["full_int8", "head_only_protected", "head_protected"])
    p.add_argument("--eval_split", default="val_1469")
    p.add_argument("--regimes", nargs="+", default=["clean", "parallax_12px", "eo_dead", "ir_washout"])
    p.add_argument("--out_json", default="")
    args = p.parse_args()

    fp32 = Path(args.fp32_onnx)
    out_int8 = Path(args.out_int8)
    audit = quantize_model(fp32, out_int8, args.modality, args.calib_split, args.method, args.policy)
    print(f"Quantized {out_int8.name}: {audit}", flush=True)

    res = evaluate_suite(
        lambda ldr: predict_onnx(out_int8, ldr, num_threads=8),
        SPLITS_DIR / f"{args.eval_split}.json",
        SPLITS_DIR / f"{args.eval_split}_coco.json",
        modality=args.modality,
        regimes=args.regimes,
        batch_size=16,
        num_workers=4,
    )
    payload = {"audit": audit, "eval_split": args.eval_split, "metrics": res}
    if args.out_json:
        Path(args.out_json).write_text(json.dumps(payload, indent=2))
    print(
        f"[INT8 {args.method}/{args.calib_split}/{args.policy}] "
        f"clean={res['regimes']['clean']['mAP50']:.4f} dark={res['regimes']['pitch_dark']['mAP50']:.4f} "
        f"small={res['regimes']['clean']['AP_small']:.4f} OpRob={res['operational_robustness_mAP50']:.4f} "
        f"| {audit['file_mb']} MB | {audit['int8_op_coverage_pct']}% INT8 ops | {audit['bs1_cpu_ms']} ms/frame",
        flush=True,
    )


if __name__ == "__main__":
    run_cli()
