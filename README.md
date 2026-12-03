# Ground-Vehicle Detection from an EO+IR Drone: What Static INT8 Conversion Changes

> **[Read the Interactive Web Report (live ONNX sliders & toggles) →](https://theregie-web-tpmirtw4mq-ew.a.run.app/eoir-int8/)** · **[Download Audited ONNX Weights (`v1.0-weights`) →](https://github.com/FrenchToken/eoir-int8-edge-audit/releases/tag/v1.0-weights)**

Built, audited, and falsified offline in **48 hours (~$3 cloud NVIDIA L4 Spot)** using an agentic loop with pre-registered kill criteria — measuring Static INT8 losses, SHA-256 export bugs, and synthetic sensor faults across **8,980 aerial vehicle pairs** and **43,850 seasonal thermal frames**.

<p align="center">
  <img src="assets/hero-summary.png" alt="DroneVehicle 8,980-pair benchmark and silent Static INT8 failure audit" width="100%">
</p>

## TL;DR — What this project is, in plain English

An autonomous drone carries two cameras — visible color (**EO**) and long-wave thermal (**IR**) — to spot vehicles on the ground. To fit on a small onboard chip, neural networks are compressed from 32-bit floats (FP32) down to 8-bit integers (**Static INT8**, ~3.4× smaller). The danger is silence: two valid 8-bit exports of the exact same detector both run with zero errors while differing by **45+ accuracy points** (**70.7% vs. 25.4%** clean AP50 on DroneVehicle).

- **What we built:** Starting from the open-source `YOLO26n` detector (`2.5M` parameters), we trained three compact models ourselves on DroneVehicle: two standard control runs (thermal-only, and simple 4-channel color+thermal stacking) plus our proposed **2.81 MiB** 8-bit gated fusion variant (`+59K` parameters that blend color and thermal features when one sensor degrades).
- **What held up:** On `8,980` aerial pairs (`159,616` ground vehicles), adding our gated fusion reaches **67.3%** average accuracy across 5 sensor regimes in FP32 and **66.0%** in offline-recalibrated 8-bit — beating our simple 4-channel control on all 6 regimes and surviving synthetic thermal washout where the thermal-only control drops to `0.0%` (though thermal-only still leads on intact clean/dark frames).
- **What failed and was killed openly:** Our hypothesis that labeling just **1% of frames (100× fewer labels)** could audit seasonal 8-bit accuracy loss within `±1.0` point **failed on both datasets** (`38.7%`–`50.7%` fail rate on seasonal thermal video; `21.1%`–`50.3%` on DroneVehicle). At `5%` (exploratory only), error drops sharply vs. random video clips (`58%–77%` RMSE reduction), but still crosses the `5%` fail bar on broken 8-bit exports.
- **What is not measured yet:** `2.81 MiB` is an ONNX file size; speeds are cloud NVIDIA L4 (`6.74`–`8.48 ms/img`) and CPU (`68.0 ms` bs=1). End-to-end **Jetson Orin TensorRT latency, watts, and thermal throttling are not measured**. Both datasets are 8-bit preprocessed ground-vehicle images with synthetic faults and single-frame scoring (no raw 14-bit LWIR, no airborne targets, no tracker).

**Contents:** [1. Hypotheses (48h)](#1-the-hypotheses-and-how-we-found-them-in-48-hours) · [2. Data & Processing](#2-where-the-data-came-from-and-how-we-processed-it) · [3. Models & SOTA](#3-the-three-models-we-trained--and-where-published-sota-stands) · [4. Training & 8-bit](#4-how-we-trained-and-compressed-them-static-int8--sha-256-audit) · [5. Results & Kills](#5-validation--falsification-what-held-up-vs-what-failed) · [6. Limits & Weights](#6-real-drone-limitations-and-reproducible-weights) · [Repo Layout](#repository-structure)

---

## 1. The hypotheses (and how we found them in 48 hours)

With coding and GPU agents, running experiments is cheap — which means generating convincing false confidence is even cheaper. The real risk is shipping a model whose green offline dashboard hides silent failure modes: identical exports, leaked splits, or synthetic tests that do not survive real flight conditions.

Before training anything, we did a quick state-of-the-art check across 9 recent 2024–2026 thermal vision papers (*Thermal-Det*, *InfraNet*, *FreqKD*, *TIR-GDINO*, and the WACV 2026 *LTDv2* benchmark). That check immediately cut two dead ends: claiming novelty on RGB→thermal teacher distillation (already established) or claiming a novel EO+IR quality gate (already published). Instead, we focused our 48-hour build (~10 hours on one NVIDIA L4 Spot GPU, ~$3 total compute) on two concrete engineering hypotheses with written kill thresholds:

- **Hypothesis 1 (Dual-camera edge resilience + 8-bit conversion):** Can a `~2.8 MiB` Static 8-bit detector switch between color and thermal features when one camera degrades, and which 8-bit calibration choices silently break it?
- **Hypothesis 2 (100× cheaper seasonal 8-bit auditing):** When thermal imagery drifts across seasons, can we measure the true 8-bit accuracy loss within `±1.0` point (AP50) by labeling only **1% of frames** where float32 and 8-bit predictions disagree most?

An independent audit of our early 4,000-image local prototype caught three bugs before we scaled to the cloud: ONNX Runtime silently emitting byte-identical files for MinMax and Entropy calibration, an uneven training schedule, and a float32 lead mistakenly attributed to 8-bit quantization. We fixed all three, locked exact pass/kill rules, and ran the full cloud study.

---

## 2. Where the data came from and how we processed it

We used two public benchmarks, keeping all data 100% open and reproducible. Both datasets contain **8-bit preprocessed images** (not raw 14-bit thermal sensor streams with live automatic gain control).

- **Dataset 1 — DroneVehicle (paired aerial color + thermal):** Published by VisDrone, containing **28,439** co-registered drone pairs looking down at five classes of ground vehicles (*car, freight car, truck, bus, van* — zero airborne drones). We used the official split: **17,990** training pairs, **1,469** validation pairs, and **8,980** test pairs (`159,616` ground vehicles; note that `1,500` of the `8,980` test pairs had been evaluated once in our earlier local prototype, and zero test labels were ever used for training or calibration).
  - *Processing:* Original oriented bounding boxes were converted to standard axis-aligned boxes at `640×512`. Alongside natural **Clean**, **Day**, and **Pitch Dark** subsets, we constructed three deterministic **synthetic test faults**: *Dead Color Camera* (RGB set to all zeros), *Washed-Out Thermal* (IR replaced with flat gray `128` + Gaussian noise `σ=4`), and *12 px Shift* (fixed `12×6 px` RGB translation simulating bore-sight parallax).
- **Dataset 2 — LTDv2 (8-month seasonal thermal video, WACV 2026):** Public validation set of **43,850** thermal frames across **401** video clips collected over 8 months (January–August) at Aalborg harbor, with weather logs (ambient temperature, humidity, solar radiation). Here we did not train a new model: we started directly from the **official published WACV 2026 baseline checkpoint** (`YOLOv8s`, `best.pt`, reproduced to `<0.0001` parity) and quantized it to 8-bit.

---

## 3. The three models we trained — and where published SOTA stands

**All three DroneVehicle models below were trained by us** from the exact same open-source `YOLO26n` backbone (`~2.5M` parameters, fine-tuned from pretrained weights on the same `17,990` pairs). The first two are **controlled reference runs** using the standard off-the-shelf architecture — we trained them specifically to isolate whether our **gated fusion block** (`+59K` parameters) actually beats simpler ways of feeding the same cameras:

| Role | Model | Architecture & Size | Purpose |
|---|---|---|---|
| **Control 1** *(Trained by us)* | `YOLO26n · Thermal-Only` | Standard off-the-shelf `YOLO26n` (`2.51M` params, `9.18 MiB` FP32) fed thermal only | Reference for what thermal alone achieves — strong at night, drops to `0%` if thermal washes out |
| **Control 2** *(Trained by us)* | `YOLO26n · Simple 4-Channel` | Same `YOLO26n` (`2.51M` params, `9.18 MiB` FP32 / `2.74 MiB` 8-bit), layer 0 widened from 3→4 channels (`[R,G,B,IR]`), no gate | Reference for the simplest possible dual-camera fusion |
| **Proposed** *(Trained by us)* | `YOLO26n · + Our Gated Fusion` | Same `YOLO26n` backbone + two tiny stems, local alignment block, and learned mixing gate (`+59K` params; `9.40 MiB` FP32 / `2.81 MiB` 8-bit) | Weights color vs. thermal features per image when one sensor degrades |

> **Where does external published State of the Art stand (and why isn't it in the DroneVehicle table)?**
> Published DroneVehicle SOTA papers (e.g., *C2Former*, *TSFADet*, *InfraNet*; `~74–82%` AP50 on clean frames) use heavy server-class backbones (**40M–150M+ FP32 parameters**), evaluate on **rotated boxes (OBB)** rather than axis-aligned boxes (HBB), and report clean frames only with no fault tests or 8-bit quantization audits. Putting server OBB numbers next to a `2.81 MiB` HBB edge model would be apples to oranges. On DroneVehicle we therefore test our gated block against our two controlled `YOLO26n` runs above. On **LTDv2**, we do start directly from the **external official published WACV 2026 baseline checkpoint** (`YOLOv8s`, `best.pt`).

---

## 4. How we trained and compressed them (Static INT8 + SHA-256 audit)

- **Training schedule:** All three `~2.5M` models were fine-tuned from pretrained YOLO26 weights for an identical **15 epochs** on all `17,990` DroneVehicle pairs (seed `20261202`) with identical COCO evaluation code. To guide feature fusion cleanly, the **+ Our Gated Fusion** model also distilled logits and feature maps from a larger 12-epoch teacher we trained on the same split (`YOLO26s`, `10.2M` parameters).
- **Static 8-bit conversion (INT8 QDQ):** Static quantization replaces 32-bit floating-point convolutions with 8-bit integer ops calibrated on a small set of unlabeled images (no labels needed). On our gated architecture, **117 of 117** Conv/MatMul layers quantize cleanly, shrinking the ONNX binary **3.35×** (`9.40 MiB → 2.81 MiB`; our Simple 4-Channel control shrinks `9.18 → 2.74 MiB` with `106/106` layers).
- **10-variant audit + SHA-256 catch:** To see what actually breaks Static 8-bit conversion, we exported **10 controlled 8-bit variants** per model — varying calibration frames (day-only vs. balanced day+night), sample count (`32` vs. `256`), algorithm (MinMax, Entropy, Percentile 99.95), an **offline disagreement recalibration** pass (picking the top-256 unlabeled frames where FP32 and 8-bit disagreed most), and a misconfigured per-tensor symmetric export — and verified every file's **SHA-256 hash**. Hashing caught ONNX Runtime silently outputting byte-identical binaries for MinMax and Entropy.

---

## 5. Validation & falsification: what held up vs. what failed

### 5A. DroneVehicle: Dual-camera detection under synthetic faults (`8,980` test pairs)

We score detection accuracy with **AP50** (standard precision-recall at 50% box overlap) and summarize cross-fault resilience with **5-Regime Avg (OpRob)** (the equal average of Clean, Pitch Dark, 12 px Shift, Dead Color Camera, and Washed-Out Thermal).

| Model & Precision | Size | Clean | Day | Pitch Dark | 12 px Shift | EO Dead | IR Washout | **5-Regime Avg** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `YOLO26n · Thermal-Only` *(Control · FP32)* | 9.18 MiB | **71.9%** | 66.3% | **75.9%** | **71.9%** | **71.9%** | 0.0% | 58.3% |
| `YOLO26n · Simple 4-Channel` *(Control · FP32)* | 9.18 MiB | 70.4% | 66.6% | 74.1% | 69.1% | 67.4% | 48.4% | 65.9% |
| `YOLO26n · Simple 4-Channel` *(Control · Static 8-bit · 106/106)* | 2.74 MiB | 69.8% | 66.1% | 73.2% | 68.7% | 66.9% | 46.5% | 65.0% |
| **`YOLO26n · + Our Gated Fusion`** *(Proposed · FP32)* | **9.40 MiB** | **71.4%** | **67.3%** | **74.9%** | **70.0%** | **68.8%** | **51.2%** | **67.3%** |
| **`YOLO26n · + Our Gated Fusion`** *(Offline Recalib 8-bit · 117/117 · val-256)* | **2.81 MiB** | **70.7%** | **66.9%** | **74.1%** | **69.5%** | **68.3%** | **47.4%** | **66.0%** |
| `YOLO26n · + Our Gated Fusion` *(Day-Only 8-bit · train-256)* | 2.81 MiB | 70.5% | 66.8% | 74.0% | 69.1% | 67.8% | 44.2% | 65.1% |
| `YOLO26n · + Our Gated Fusion` *(Balanced Day+Night 8-bit · train-256)* | 2.81 MiB | 70.4% | 66.5% | 73.9% | 69.1% | 68.0% | 43.0% | 64.9% |
| `YOLO26n · + Our Gated Fusion` *(Broken Per-Tensor 8-bit · 0 errors)* | 2.70 MiB | **25.4%** | **15.1%** | **30.3%** | — | — | — | **27.8%** |

Read the trade-off honestly: on intact thermal frames (*Clean*, *Pitch Dark*, *EO Dead*, *12 px Shift*), the **Thermal-Only control still leads** (`71.9%` clean, `75.9%` dark vs. `71.4%` / `74.9%` FP32 with our gate). Adding color slightly dilutes pure thermal accuracy when thermal is clean, but **+ Our Gated Fusion** beats the **Simple 4-Channel control** across all 6 regimes and gains **+8.9 points** over Thermal-Only on the 5-regime average specifically because it survives synthetic thermal washout (`51.2%` FP32 / `47.4%` 8-bit vs. `0.0%`).

<p align="center">
  <img src="assets/real-detections.png" alt="Real ONNX detections under daytime synthetic thermal washout on 00450.jpg" width="100%">
</p>

*Figure 1 — Every box is decoded from the exported `.onnx` binaries on real test pair `00450.jpg` (`640×512`). Under daytime synthetic thermal washout, Thermal-Only drops to `0/10`, Simple 4-Channel gets `8/10` (`1 FP`), and our gated 8-bit model gets `10/10` (`0 FP`). Under simultaneous pitch dark + washout (`00089.jpg`), detections drop to `6/13`, `5/13`, and `0/13`. [Inspect all faults interactively →](https://theregie-web-tpmirtw4mq-ew.a.run.app/eoir-int8/)*

### 5B. Static INT8 audit: silent 46-point failure and offline recalibration

Our strongest engineering finding is how quietly 8-bit quantization fails. On this same `8,980`-pair split, a misconfigured per-tensor 8-bit export of our gated model (`GateEOIR_full_INT8_bad`, `2.70 MiB`) ran without a single error while collapsing to **25.4% clean AP50** (`15.1%` day, `30.3%` dark — a **−46.0 pt** drop vs. FP32). On validation (`1,469` pairs), calibrating on daytime images alone looked normal by day (`71.5%`) while silently dropping **−2.5 pts at night**.

On the `8,980`-pair test split, **offline disagreement recalibration** (calibrating 8-bit scales on the `256` unlabeled images where FP32 and 8-bit disagreed most) outperformed both standard calibrations across all 6 regimes: **66.0%** 5-regime average and **47.4%** on synthetic thermal washout (`+4.4` pts over balanced calibration, `+3.2` pts over day-only, and `+0.14` pt above our `3.3×` larger FP32 Simple 4-Channel control). **Two confounds must be disclosed:** (1) its 256 unlabeled frames came from `val_1469` whereas the standard calibrations came from `train` (selection rule and source split changed together), and (2) this is a single training seed (`20261202`), where `+0.14` pt over the FP32 4-channel control has no multi-seed confidence interval and ~78% of its gain over balanced 8-bit comes from synthetic thermal washout alone.

<p align="center">
  <img src="assets/int8-ablation.png" alt="10-variant Static INT8 audit on DroneVehicle val_1469 and real pitch-dark detections on 00089.jpg" width="100%">
</p>

*Figure 2 — 10 controlled 8-bit exports of our gated detector on `val_1469`. Hashing caught byte-identical MinMax and Entropy outputs in ONNX Runtime. On pitch-dark `00089.jpg`, balanced 8-bit matches FP32 recall (`13/13`), while day-only 8-bit drops a right-edge vehicle (`12/13`) and adds a false positive.*

#### DroneVehicle Validation Split (`1,469` Pairs — Includes 4× Larger Teacher T1)

| Model | Params / FP32 | Clean | Pitch Dark | 12 px Shift | EO Dead | IR Washout | **5-Regime Avg** |
|---|---:|---:|---:|---:|---:|---:|---:|
| `YOLO26n · Thermal-Only` *(Control)* | 2.51M / 9.18 MiB | 71.7% | 74.3% | 71.7% | 71.7% | 0.0% | 57.9% |
| `YOLO26n · Simple 4-Channel` *(Control)* | 2.51M / 9.18 MiB | 70.1% | 70.4% | 67.7% | 67.7% | 50.3% | 65.3% |
| `YOLO26s · + Gated Fusion Teacher` *(12 ep)* | 10.18M / 37.11 MiB | 72.3% | 73.2% | 70.2% | 69.9% | 54.9% | **68.1%** |
| **`YOLO26n · + Our Gated Fusion Student`** *(15 ep)* | **2.56M / 9.40 MiB** | **71.1%** | **71.9%** | **69.4%** | **69.1%** | **54.6%** | **67.2%** |

### 5C. Seasonal thermal drift & why Hypothesis 2 (100× audit) was killed

On the official published **WACV 2026 LTDv2** checkpoint (`YOLOv8s`, `43,850` thermal frames across 8 months), monthly accuracy swings **21.7 AP50 points** between May (`33.8%`) and August (`55.5%`). Standard Static 8-bit (`64/64` layers, `42.5 → 11.0 MiB`) drops **−2.95 pts** balanced score; broken per-tensor 8-bit drops **−6.61 pts** (up to `−9.8` pts in January). Offline disagreement recalibration on this `YOLOv8s` DFL-head model was mixed: pooled AP50 nudged up (`+0.42` pt, `41.7% → 42.1%`), balanced score stayed flat (`34.9% → 34.9%`), and broken per-tensor quantization was not repaired (`31.2% → 31.1%`).

- **Pre-registered verdict on Hypothesis 2 (`100×` fewer labels = `1%`): KILL on both datasets.** At `1%` labels on LTDv2 (`438` frames, `1,000` draws), our planned Horvitz-Thompson disagreement sampler missed the `±1.0` pt bar in **38.7%** of draws on standard 8-bit (`p95 ±2.62` pts) and **50.7%** on broken 8-bit (`p95 ±3.62` pts; identical-export null control read `0.0%`; zero baselines passed). On DroneVehicle at `1%` (`90` labels of `8,980`), fail rates were **21.1% / 25.0%** on pooled AP50 (where a naive "zero change" guess passes only because the true delta is `<1` pt, while disagreement sampling cuts RMSE `14%` vs. uniform: `0.82` vs. `0.95` pt) and **49.3% / 50.3%** on balanced score.
- **Exploratory finding at `5%` (`20×` = `2,192` LTDv2 frames):** Not a pre-registered pass. Our planned month-stratified sampler still fails **9.1%** on standard 8-bit (`±1.16` pts) and **16.3%** on broken 8-bit (`±1.45` pts). Only the unstratified variant dips under `5%` on standard 8-bit at **4.6% fail** (95% CI **[3.5%, 6.1%]**, which crosses `5%`; `p95 ±0.97` pt), and still fails on broken 8-bit (**12.5% fail**, `±1.33` pts). What remains practically useful is variance reduction: it cuts RMSE by **58%–65%** (up to **77%** on broken 8-bit) compared to labeling random seasonal video clips.

<p align="center">
  <img src="assets/ltdv2-audit.png" alt="WACV 2026 LTDv2 8-month seasonal drift and 1,000-draw label-budget kill chart" width="100%">
</p>

*Figure 3 — 8-month seasonal drift across `43,850` thermal frames (left) and 1,000-draw fail rates at `1%` (KILL) vs. `5%` exploratory budgets (right).*

---

## 6. Real drone limitations and reproducible weights

### What held up vs. Real flight limits

| What held up | Real flight limits & not measured yet |
|---|---|
| **Silent Static INT8 failure proof:** Two valid DroneVehicle 8-bit binaries run with zero errors at **70.7% vs. 25.4%** clean AP50 (`−46.0` pts); day-only calibration hides `−2.5` pts night loss; SHA-256 hashing caught byte-identical ORT MinMax/Entropy exports. | **Target edge silicon not measured:** `2.81 MiB` is an ONNX file size; latency is cloud NVIDIA L4 (`6.74`–`8.48 ms`) and CPU (`68.0 ms` bs=1). End-to-end **Jetson Orin TensorRT latency, power (W), and thermal throttling** remain unmeasured. |
| **Compact `2.81 MiB` EO+IR baseline:** `117/117` layers statically quantized (`3.35×` smaller than FP32), beating naive 4-channel fusion on all 6 DroneVehicle regimes and surviving synthetic thermal washout where thermal-only fails (`0.0%`). | **Synthetic faults ≠ flight failures:** Black RGB, flat `128 + noise` IR, and fixed `12×6 px` translation do not test frozen last-good-frame lockups, lens frost, local solar glare/NUC banding, or 3D dynamic gimbal parallax / rolling-shutter desync. |
| **Clean falsification of `100×` label audits:** Killed on both LTDv2 (`38.7%` / `50.7%` fail) and DroneVehicle (`21%–25%` pooled / `49%–50%` balanced fail), showing realistic `5%` exploratory error bars and `58%–77%` RMSE savings over random clips. | **Gate α is not a fault probability:** Supervised on synthetic faults; measures feature blending, not hardware health confidence. **8-bit ground vehicles only, single-frame:** no raw 14-bit LWIR with live AGC pumping, no `8–16 px` airborne targets, no tracker. |
| **Architecture-dependent recalibration signal:** Offline disagreement recalibration won `6/6` DroneVehicle regimes on DFL-free `YOLO26n` (`+4.4` pts on thermal washout), while proving mixed on DFL-head `YOLOv8s` LTDv2. | **Disclosed experimental limits:** `1,500` of `8,980` test pairs scored once in earlier local prototype (zero test labels trained/calibrated on); offline recalibration used `val_1469` vs. `train` on a single training seed; HBB internal comparison is not directly comparable to heavy OBB SOTA. |

### Audited ONNX Weights & 30-Second Verification

All five SHA-256 verified ONNX binaries are published in **[Release `v1.0-weights`](https://github.com/FrenchToken/eoir-int8-edge-audit/releases/tag/v1.0-weights)**.

- **Input tensor:** `images [1, 4, 512, 640]` `float32` in `[0, 1]` (`[R, G, B, Thermal]`)
- **Output tensor:** `preds [1, 9, 6720]` (`[cx, cy, w, h]` + 5 DroneVehicle ground-vehicle class scores: `car, freight_car, truck, bus, van`)

| Filename | Model & Calibration Source | File Size | 8-Bit Layers | SHA-256 (16 hex) |
|---|---|---:|---:|---|
| [`GateEOIR_full__selfrepair256_minmax.onnx`](https://github.com/FrenchToken/eoir-int8-edge-audit/releases/download/v1.0-weights/GateEOIR_full__selfrepair256_minmax.onnx) | **+ Our Gated Fusion · Offline disagreement recalib 8-bit (`256 val`, 66.0% avg)** | **2.81 MiB** (`2,947,135 B`) | **117 / 117** | `4f656f4a86b6d8c5` |
| [`GateEOIR_full_FP32.onnx`](https://github.com/FrenchToken/eoir-int8-edge-audit/releases/download/v1.0-weights/GateEOIR_full_FP32.onnx) | + Our Gated Fusion · Full-precision FP32 reference (`67.3%` avg) | 9.40 MiB (`9,859,518 B`) | 0 / 117 | `9aa8c812d125967e` |
| [`GateEOIR_full__strat256_minmax.onnx`](https://github.com/FrenchToken/eoir-int8-edge-audit/releases/download/v1.0-weights/GateEOIR_full__strat256_minmax.onnx) | + Our Gated Fusion · Balanced Day+Night 8-bit (`256 train`, 64.9% avg) | 2.81 MiB (`2,947,135 B`) | 117 / 117 | `2432d038fa40875c` |
| [`GateEOIR_full__day256_minmax.onnx`](https://github.com/FrenchToken/eoir-int8-edge-audit/releases/download/v1.0-weights/GateEOIR_full__day256_minmax.onnx) | + Our Gated Fusion · Day-only 8-bit ablation (`256 train day`, 65.1% avg) | 2.81 MiB (`2,947,133 B`) | 117 / 117 | `0af6f7cee93aa449` |
| [`B4_full__strat256_minmax.onnx`](https://github.com/FrenchToken/eoir-int8-edge-audit/releases/download/v1.0-weights/B4_full__strat256_minmax.onnx) | Simple 4-Channel Control · Balanced 8-bit (`256 train`, 65.0% avg) | 2.74 MiB (`2,875,096 B`) | 106 / 106 | `d44c7c7a8952416d` |

Verify checksums and run a local ONNX Runtime smoke test in one command:

```bash
pip install numpy onnxruntime
python scripts/verify_onnx.py --download
```

---

## Repository Structure

```text
eoir-int8-edge-audit/
├── assets/                          # 4 high-DPI figures rendered from primary JSONs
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

## License & Datasets

- Code in this repository is released under the [MIT License](LICENSE).
- Public datasets only (not redistributed here): **DroneVehicle** (VisDrone) and **LTDv2** (WACV 2026 Thermal Object Detection Benchmark).
