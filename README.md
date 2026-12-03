# EO+IR Drone Ground-Vehicle Detection: What Static INT8 Conversion Changes

> **[Read the Interactive Report & Live ONNX Figures →](https://theregie-web-tpmirtw4mq-ew.a.run.app/eoir-int8/)** · **[Download Audited ONNX Weights (`v1.0-weights`) →](https://github.com/FrenchToken/eoir-int8-edge-audit/releases/tag/v1.0-weights)**

Built, audited, and falsified offline in **48 hours (~$3 cloud NVIDIA L4 Spot)** with pre-registered kill criteria — measuring **silent Static INT8 losses**, **SHA-256 ONNX export bugs**, **dual-camera gated fusion under synthetic sensor faults**, and **100× seasonal label-budget auditing** across **8,980 paired aerial frames (DroneVehicle)** and **43,850 seasonal thermal frames (WACV 2026 LTDv2)**.

<p align="center">
  <img src="assets/hero-summary.png" alt="DroneVehicle 8,980-pair benchmark and silent Static INT8 failure audit" width="100%">
</p>

## TL;DR

- **The silent INT8 failure:** Two valid Static INT8 ONNX exports of the exact same `2.56M`-param detector run cleanly in ONNX Runtime with zero exceptions while differing by **45+ AP50 points** (**70.7% vs. 25.4%** clean AP50 on DroneVehicle). Day-only calibration looks normal by day (`71.5%`) while hiding a **−2.5 pt drop at night** (`val_1469`), and SHA-256 hashing caught ONNX Runtime silently outputting **byte-identical binaries** for MinMax and Entropy calibration.
- **What we built & what held up:** Starting from `YOLO26n`, we trained three equal-budget (`15` epochs, `17,990` pairs, seed `20261202`) models ourselves: two controlled reference runs (*Thermal-Only*, *Simple 4-Channel*) and our proposed **+59K-param Gated Fusion** variant (**2.81 MiB** Static INT8, `117/117` quantized layers). On the official **8,980-pair test split** (`159,616` ground vehicles), our gated fusion reaches **67.3%** 5-regime average in FP32 and **66.0%** in offline-recalibrated 8-bit — beating the Simple 4-Channel control across all 6 regimes and surviving synthetic thermal washout where Thermal-Only drops to `0.0%` (while Thermal-Only still leads on intact clean/dark thermal frames).
- **What failed and was killed openly:** Our hypothesis that labeling just **1% of frames (100× fewer labels)** via FP32-vs-INT8 disagreement sampling could estimate seasonal 8-bit accuracy loss within `±1.0 pt` **failed on both datasets** (`38.7%`–`50.7%` fail rate on LTDv2; `21.1%`–`50.3%` on DroneVehicle). At **5% (exploratory only)**, disagreement sampling cuts RMSE by **58%–77%** vs. labeling random video clips, though it still crosses the `5%` fail bar on broken 8-bit exports (`12.5%` fail).
- **What is not measured yet:** `2.81 MiB` is an ONNX file size; speeds are cloud L4 (`6.74`–`8.48 ms/img`) and CPU (`68.0 ms` bs=1). End-to-end **Jetson Orin TensorRT latency, watts, and thermal throttling are not measured**. Both benchmarks use 8-bit preprocessed ground-vehicle frames with synthetic faults and single-frame scoring (no raw 14-bit LWIR, no airborne targets, no tracker).

---

## Real Exported ONNX Detections Under Synthetic Thermal Washout

Every bounding box below is decoded directly from the released `.onnx` binaries on DroneVehicle test pair `00450.jpg` (`640×512`, 10 ground vehicles) under daytime synthetic thermal washout (`IR = flat 128 + σ=4 noise`):

<p align="center">
  <img src="assets/real-detections.png" alt="Real ONNX detections comparing Thermal-Only, Simple 4-Ch, and Gated Fusion under thermal washout" width="100%">
</p>

Explore all regimes (Clean, EO Dead, IR Washout, 12 px Shift, and Pitch Dark `00089.jpg`) interactively in the **[live web report](https://theregie-web-tpmirtw4mq-ew.a.run.app/eoir-int8/)**.

---

## Official DroneVehicle Test Results (`8,980` EO+IR Pairs · `159,616` Vehicles)

All three architectures below were trained by us on the exact same open-source `YOLO26n` backbone (`~2.5M` params, `15` epochs on all `17,990` training pairs, seed `20261202`). **5-Regime Avg (OpRob)** is the equal average of *Clean, Pitch Dark, 12 px Shift, EO Dead,* and *IR Washout* (all HBB AP50).

| Model & Precision | File Size | Clean | Day | Pitch Dark | 12 px Shift | EO Dead | IR Washout | **5-Regime Avg** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `YOLO26n · Thermal-Only` *(Control · FP32)* | 9.18 MiB | **71.9%** | 66.3% | **75.9%** | **71.9%** | **71.9%** | 0.0% | 58.3% |
| `YOLO26n · Simple 4-Channel` *(Control · FP32)* | 9.18 MiB | 70.4% | 66.6% | 74.1% | 69.1% | 67.4% | 48.4% | 65.9% |
| `YOLO26n · Simple 4-Channel` *(Control · Static 8-bit)* | 2.74 MiB | 69.8% | 66.1% | 73.2% | 68.7% | 66.9% | 46.5% | 65.0% |
| **`YOLO26n · + Our Gated Fusion`** *(Proposed · FP32)* | **9.40 MiB** | **71.4%** | **67.3%** | **74.9%** | **70.0%** | **68.8%** | **51.2%** | **67.3%** |
| **`YOLO26n · + Our Gated Fusion`** *(Offline Recalib 8-bit · 117/117)* | **2.81 MiB** | **70.7%** | **66.9%** | **74.1%** | **69.5%** | **68.3%** | **47.4%** | **66.0%** |
| `YOLO26n · + Our Gated Fusion` *(Day-Only 8-bit)* | 2.81 MiB | 70.5% | 66.8% | 74.0% | 69.1% | 67.8% | 44.2% | 65.1% |
| `YOLO26n · + Our Gated Fusion` *(Balanced Day+Night 8-bit)* | 2.81 MiB | 70.4% | 66.5% | 73.9% | 69.1% | 68.0% | 43.0% | 64.9% |
| `YOLO26n · + Our Gated Fusion` *(Broken Per-Tensor 8-bit · 0 errors)* | 2.70 MiB | **25.4%** | **15.1%** | **30.3%** | — | — | — | **27.8%** |

> **Comparison scope vs. published SOTA:** Published DroneVehicle SOTA papers (*C2Former, TSFADet, InfraNet*; ~74–82% clean AP50) use heavy server backbones (`40M`–`150M+` FP32 params) evaluated on **rotated boxes (OBB)** without sensor-fault or INT8 quantization audits. This table evaluates **axis-aligned boxes (HBB)** at `2.56M` edge scale against controlled internal runs. On Track 2 (**LTDv2**), we start directly from the **official published WACV 2026 baseline checkpoint** (`YOLOv8s`, reproduced to `<0.0001` parity).

> **Disclosed confounds:** (1) `Offline Recalib 8-bit` selected its 256 unlabeled frames from `val_1469` while standard calibrations used `train` (selection rule and source split changed together); (2) results are from a single training seed (`20261202`); (3) `1,500` of the `8,980` test pairs had been evaluated once in an earlier local prototype (zero test labels were ever used for training or calibration).

---

## Seasonal Thermal Drift & Why 100× Auditing Was Killed (WACV 2026 LTDv2)

On the official published **WACV 2026 LTDv2** checkpoint (`YOLOv8s`, `43,850` thermal frames across 8 months), monthly AP50 swings **21.7 points** between May (`33.8%`) and August (`55.5%`). Standard Static 8-bit (`64/64` layers, `42.5 → 11.0 MiB`) drops **−2.95 pts** balanced score; broken per-tensor 8-bit drops **−6.61 pts** (`−9.8 pts` in January).

<p align="center">
  <img src="assets/ltdv2-audit.png" alt="WACV 2026 LTDv2 8-month seasonal drift and 1,000-draw label-budget kill chart" width="100%">
</p>

---

## Audited ONNX Weights & 30-Second Verification

All five SHA-256 verified ONNX binaries are published in **[Release `v1.0-weights`](https://github.com/FrenchToken/eoir-int8-edge-audit/releases/tag/v1.0-weights)** (and mirrored on the [interactive report](https://theregie-web-tpmirtw4mq-ew.a.run.app/eoir-int8/#limits)).

- **Input tensor:** `images [1, 4, 512, 640]` `float32` in `[0, 1]` (`[R, G, B, Thermal]`)
- **Output tensor:** `preds [1, 9, 6720]` (`[cx, cy, w, h]` + 5 DroneVehicle class scores: `car, freight_car, truck, bus, van`)

| Weight Binary | Variant | Size | 8-Bit Layers | SHA-256 (first 16 hex) |
|---|---|---:|---:|---|
| [`GateEOIR_full__selfrepair256_minmax.onnx`](https://github.com/FrenchToken/eoir-int8-edge-audit/releases/download/v1.0-weights/GateEOIR_full__selfrepair256_minmax.onnx) | **+ Our Gated Fusion · Offline Recalib 8-bit (66.0% avg)** | **2.81 MiB** | **117 / 117** | `4f656f4a86b6d8c5` |
| [`GateEOIR_full_FP32.onnx`](https://github.com/FrenchToken/eoir-int8-edge-audit/releases/download/v1.0-weights/GateEOIR_full_FP32.onnx) | + Our Gated Fusion · FP32 reference (67.3% avg) | 9.40 MiB | 0 / 117 | `9aa8c812d125967e` |
| [`GateEOIR_full__strat256_minmax.onnx`](https://github.com/FrenchToken/eoir-int8-edge-audit/releases/download/v1.0-weights/GateEOIR_full__strat256_minmax.onnx) | + Our Gated Fusion · Balanced Day+Night 8-bit (64.9% avg) | 2.81 MiB | 117 / 117 | `2432d038fa40875c` |
| [`GateEOIR_full__day256_minmax.onnx`](https://github.com/FrenchToken/eoir-int8-edge-audit/releases/download/v1.0-weights/GateEOIR_full__day256_minmax.onnx) | + Our Gated Fusion · Day-Only 8-bit ablation (65.1% avg) | 2.81 MiB | 117 / 117 | `0af6f7cee93aa449` |
| [`B4_full__strat256_minmax.onnx`](https://github.com/FrenchToken/eoir-int8-edge-audit/releases/download/v1.0-weights/B4_full__strat256_minmax.onnx) | Simple 4-Channel Control · Balanced 8-bit (65.0% avg) | 2.74 MiB | 106 / 106 | `d44c7c7a8952416d` |

Verify checksums and run a local ONNX Runtime smoke test in one command:

```bash
pip install numpy onnxruntime
python scripts/verify_onnx.py --download
```

---

## Repository Structure

```text
eoir-int8-edge-audit/
├── assets/                          # High-DPI summary charts rendered from primary JSONs
├── results/
│   ├── dv_test_8980_results.json    # Official 8,980-pair DroneVehicle test split (all regimes)
│   ├── dv_gatekeeper_90_results.json# 1% (90-label) DroneVehicle gatekeeper audit
│   ├── int8_study_GateEOIR_full.json# 10-variant Static INT8 ablation + SHA-256 hashes (Gated)
│   ├── int8_study_B4_full.json      # 10-variant Static INT8 ablation + SHA-256 hashes (4-Ch Control)
│   ├── weights.sha256               # Full SHA-256 manifest for the 5 released .onnx binaries
│   └── ltdv2/                       # WACV 2026 LTDv2 8-month & 1,000-draw Monte Carlo JSONs
├── scripts/
│   └── verify_onnx.py               # Download, SHA-256 check, and ONNX Runtime smoke test
└── src/
    ├── models.py                    # YOLO26n controls (B2, B4) & GateEOIRYOLO (+59K gate)
    ├── dataset.py                   # DroneVehicle EO+IR loader + deterministic synthetic faults
    ├── evaluator.py                 # COCO AP50 & 5-regime Operational Robustness scoring
    ├── quant_int8.py                # Static INT8 QDQ export, layer coverage & SHA-256 auditing
    ├── train.py                     # Local training & feature/logit distillation
    └── cloud_eval/
        ├── prepare_dv_full.py       # Official 17,990 / 1,469 / 8,980 DroneVehicle split prep
        ├── train_dv_cuda.py         # Full-split CUDA training (seed 20261202, 15 epochs)
        ├── dv_int8_controlled.py    # 10-variant Static INT8 matrix + offline disagreement recalib
        ├── dv_full_test_and_gatekeeper.py # Full 8,980 test sweep & 1% label-budget audit
        ├── ltdv2_export_and_infer.py# Official WACV 2026 YOLOv8s export & 43,850-frame inference
        └── ltdv2_gatekeeper_eval.py # 1,000-draw Horvitz-Thompson vs. clip/uniform baselines
```

## Real-Flight Limitations (Not Measured Yet)

- **Target edge hardware unmeasured:** Jetson Orin TensorRT latency, power draw (W), and thermal throttling are not measured yet (reported speeds are cloud NVIDIA L4 and desktop CPU).
- **Synthetic faults ≠ real flight failures:** Zeroed RGB, flat `128 + σ=4` IR, and fixed `12×6 px` shift do not cover frozen last-good-frame lockups, lens frost/rain, local solar glare/NUC banding, or 3D dynamic gimbal parallax / rolling-shutter desync.
- **Gate α is not a calibrated hardware-fault probability:** Supervised on synthetic faults; it indicates feature blending weight, not sensor health confidence.
- **8-bit ground vehicles only, single-frame:** No raw 14-bit LWIR with live AGC pumping, no `8–16 px` airborne targets, and no multi-frame tracker.

## License & Datasets

- Code in this repository is released under the [MIT License](LICENSE).
- Experiments use two public datasets (not redistributed here): **DroneVehicle** (VisDrone) and **LTDv2** (WACV 2026 Thermal Object Detection Benchmark).
