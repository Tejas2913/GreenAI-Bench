# GreenAI Bench: How Much Accuracy Does Saving Energy Cost?

A full-stack **React + FastAPI + C++ TensorFlow Lite Micro** benchmarking, evaluation, and interactive inference platform comparing **FP32**, **FP16**, and **INT8** TensorFlow Lite exports of the same neural network trained on **UCI Human Activity Recognition (UCI HAR)**, extended with software TinyML analyses and a native **host-based TensorFlow Lite Micro (TFLM) C++ deployment simulation** under **UN SDG 13 – Climate Action**.

---

## Research Objective & SDG 13 Connection

**Research question:** *How much accuracy do we sacrifice when reducing model precision and model storage, and what runtime and memory trade-offs emerge?*

Under **UN SDG 13 (Climate Action)**, GreenAI Bench investigates whether post-training quantization (`FP32 → FP16 → INT8`) preserves predictive accuracy and calibration while shrinking model storage and runtime footprint for resource-constrained edge deployments. Edge inference is motivated by:

- **On-device privacy:** Activity classification executes locally without streaming personal motion windows to remote servers.
- **Reduced connectivity dependence:** Lightweight models run offline without continuous wireless transmission or cloud round-trips.
- **Tight embedded resource budgets:** Microcontrollers have strict Flash and SRAM limits that make compact quantized models practical first candidates.

*Scope qualifier: No electricity consumption (`mJ/inference`), battery drain, or carbon reduction (`gCO₂e`) was physically measured in this project.*

---

## Research Methodology & Workflow

### Problem, Dataset & Leakage-Free Preprocessing

- **Task:** 6-class human activity recognition (`WALKING`, `WALKING_UPSTAIRS`, `WALKING_DOWNSTAIRS`, `SITTING`, `STANDING`, `LAYING`) from smartphone accelerometer and gyroscope signals.
- **Input representation:** **561** pre-engineered time- and frequency-domain features per `2.56 s` sliding window (`50%` overlap, `1280 ms` hop). The application uses these existing 561-feature vectors directly rather than extracting features from raw IMU streams.
- **Subject-disjoint split (`30` volunteers, confirmed in `GreenAI_Bench_TinyML_Research_Complete.ipynb`):**
  - **Training fit (`5,952` windows):** Official training split excluding 4 held-out validation subjects (`[3, 16, 22, 23]`).
  - **Validation (`1,400` windows):** Held-out subjects from the training pool used for early stopping (`patience=5`).
  - **Official test (`2,947` windows):** `9` unseen test subjects (`backend/artifacts/har_test_samples.npz`).
- **Leakage prevention:** Z-score standardization statistics (`mean` and `std`) were computed strictly on the `5,952` training-fit split and saved to `backend/artifacts/models/normalization_stats.npz`. Validation and official test splits—and pre-standardized rows in `har_test_samples.npz`—are never re-fitted or double-normalized.

### Model Architecture & Conversion

- **Base Model:** Keras multilayer perceptron (`har_fp32.keras`) with architecture `561 → 256 → 128 → 64 → 6` (`185,414` trainable parameters; `184,960` MACs per inference across all precision formats).
- **TFLite Exports:**
  - **FP32 (`har_fp32.tflite`):** `float32` weights, activations, and I/O tensors.
  - **FP16 (`har_fp16.tflite`):** `float16` constant weights with `DEQUANTIZE` ops and `float32` I/O tensors.
  - **INT8 (`har_int8.tflite`):** Full-integer quantized weights and activations (`int32` biases) with quantized `int8` I/O tensors (`[1, 561]` input, `[1, 6]` output).

### End-to-End Pipeline

```text
UCI HAR Dataset (561 engineered features)          [External Pre-Engineered Dataset]
  └──▶ Subject-Disjoint Split & Train-Only Z-Score [Actual Implemented Stage]
         └──▶ Keras MLP Training (561→256→128→64→6) [Actual Implemented Stage]
                └──▶ TFLite Conversion (FP32 / FP16 / INT8) [Actual Implemented Stage]
                       └──▶ Evaluation: Confusion Matrix, ECE, Noise, McNemar [Actual Implemented Stage]
                              ├──▶ C++ TFLite Micro Host Runner (INT8) [Native Host Simulation]
                              └──▶ FastAPI + React Interactive Dashboard [Actual Implemented App]
```

---

## Authoritative Sources

- **Completed Research Notebook:** [`GreenAI_Bench_TinyML_Research_Complete.ipynb`](GreenAI_Bench_TinyML_Research_Complete.ipynb)
- **Exported Research & Simulation Artifacts:** [`backend/artifacts/`](backend/artifacts/) (69 baseline/TinyML artifacts plus [`backend/artifacts/tflm_deployment/tflm_deployment_report.json`](backend/artifacts/tflm_deployment/tflm_deployment_report.json))
- **TFLite Micro Host Runner Documentation:** [`tflm_host/README.md`](tflm_host/README.md)

---

## Experimental Results (FP32 vs FP16 vs INT8)

Verified against `backend/artifacts/reports/consolidated_comparison.csv`, `backend/artifacts/results/final_comparison.csv`, and `backend/artifacts/evaluation/experiment_summary.json`:

| Variant | Test Accuracy | Macro F1 | Model Size (KB) | Est. Peak Live Tensor Mem | Host Batch-1 Median | Host Batch-64 Median | Host Streaming Mean | Static TFLM Compatibility |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| **FP32** | 92.47% | 92.53% | 726.8 KB | 3.20 KB | 0.0275 ms | 0.0063 ms | 0.0317 ms | Suitable w/ considerations |
| **FP16** | 92.47% | 92.53% | 365.8 KB (-49.7%) | 727.48 KB | 0.0271 ms | 0.0062 ms | 0.0308 ms | Potential compatibility limitations |
| **INT8** | 92.47% | 92.52% | 195.9 KB (-73.0%) | 0.81 KB | 0.0361 ms | 0.0079 ms | 0.0455 ms | Suitable based on static inspection |

**Memory interpretation:** Estimated peak live runtime tensor memory is a software-derived estimate, not measured MCU RAM. The FP16 estimate includes dequantized weight copies, which explains its higher value. These figures should not be interpreted as actual TensorFlow Lite Micro tensor arena requirements.

**Latency interpretation:** Latency figures are software benchmarks from the notebook's host execution environment, not measurements from a physical microcontroller. Batch-64 results represent the configured batch benchmark and should not be interpreted as single-sample streaming latency. In both the Section 12 baseline host CPU benchmark (FP32 `0.0326 ms` vs INT8 `0.0438 ms`, `0.745×` speedup) and the Batch-1 experiment (`0.0275 ms` vs `0.0361 ms`), INT8 ran slower than FP32 on the host x86 CPU due to input/output quantization wrapper overhead relative to the compact MLP's float SIMD execution.

*Scientific honesty note: No microcontroller, physical sensor, or power meter was attached. Physical electricity (`mJ/inference`), battery life, and carbon emissions were not measured.*

---

## TensorFlow Lite Micro (TFLM) Host Deployment Simulation

> **This is a native host-based TFLite Micro deployment simulation. It is not a physical ESP32 deployment.**
>
> No physical ESP32 SRAM profiling, live IMU sensor integration, hardware latency measurement, or power/energy measurement has been performed. Course examination guidelines permit an approved simulation when ESP32 hardware is unavailable; formal faculty approval must be obtained and documented outside this repository.

The [`tflm_host/`](tflm_host/) module compiles the upstream C++ TensorFlow Lite Micro runtime natively on Windows and executes the exported INT8 model through FastAPI and the React **TFLite Micro Simulation** page. Verified details from [`tflm_host/tflm_version.json`](tflm_host/tflm_version.json), [`tflm_host/src/main.cpp`](tflm_host/src/main.cpp), and [`backend/artifacts/tflm_deployment/tflm_deployment_report.json`](backend/artifacts/tflm_deployment/tflm_deployment_report.json):

- **Upstream TFLite Micro Runtime:** Official [`tensorflow/tflite-micro`](https://github.com/tensorflow/tflite-micro) pinned to commit `dfa2fe57c3cb6bb3460dac5e3d001176349ae8f1` (`2026-12-10`), TFLite schema v3.
- **Host Build Environment:** Windows 10 AMD64, CMake + Ninja, MinGW-w64 `g++ 15.2.0` (`-O2 -std=c++17 -fno-rtti -fno-exceptions`).
- **Model & Conversion:** `har_int8.tflite` (`200,640` bytes / `195.94 KB`), converted into 16-byte-aligned C++ arrays (`g_har_int8_model_data[]`) via [`tflm_host/scripts/convert_model_to_cc.py`](tflm_host/scripts/convert_model_to_cc.py).
- **Operator Resolver:** `tflite::MicroMutableOpResolver<2>` registering only `FULLY_CONNECTED` and `SOFTMAX` across all `5` subgraph layers (`FULLY_CONNECTED` ×4, `SOFTMAX` ×1). `AllocateTensors()` returns `kTfLiteOk`.
- **Quantised I/O Pipeline (Read Dynamically from TFLM Tensors):**
  - **Input (`[1, 561]`, `int8`, `561` B):** `scale = 0.115762085`, `zero_point = -67`. Pre-standardized features are quantized via `clamp(nearbyintf(x / scale) + zero_point, -128, 127)`.
  - **Output (`[1, 6]`, `int8`, `6` B):** `scale = 0.00390625`, `zero_point = -128`. Raw `int8` outputs are dequantized via `(int8_out - zero_point) * scale`.
- **Tensor Arena Measurements (Standard Interpreter vs Recording Allocator):**
  - **Configured tensor arena capacity:** `16,384` bytes (`16.00 KB`).
  - **Actual `MicroInterpreter::arena_used_bytes()`:** **`6,080` bytes** (`37.11%` of configured arena capacity).
  - **Separate `RecordingMicroInterpreter` audit (`24,576` B recording arena):** `6,288` bytes total (`832` B non-persistent head, `5,456` B persistent tail including `456` B recording allocator overhead and `36` B alignment padding). Recording allocator figures include profiling structures and are kept strictly separate from standard `MicroInterpreter::arena_used_bytes()`.
- **Validation Against Python INT8 TFLite (`2,947` official test samples):**
  - **Prediction agreement:** **`2,947 / 2,947` (`100.00%`, `0` mismatches)**.
  - **Accuracy:** `92.4669%` (macro precision `92.7578%`, macro recall `92.4908%`, macro F1 `92.5173%`), matching Python INT8 (`92.4669%`).
  - **Output score delta (`|py_int8 - tflm|`):** Max `0.042969`, mean `0.0000851` (minor integer fixed-point softmax rounding differences with zero class flips).
- **Host C++ Benchmark (`std::chrono::steady_clock`, `100` warm-up, `2,947` official test windows, host CPU only):**
  - Initialization `0.0545 ms`, tensor allocation `0.1052 ms`, `2,947` succeeded, `0` failed.
  - End-to-end latency: median **`0.0983 ms`**, mean `0.1044 ms`, min `0.0904 ms`, max `0.9367 ms`, std `0.0385 ms`.
  - Invoke-only latency: median **`0.0821 ms`**, mean `0.0876 ms`, min `0.0754 ms`, max `0.9186 ms`, std `0.0369 ms`.
- **Backend & Frontend Integration:** Exposed via `/api/tflm/*` (`tflm_service.py` caching a persistent `--mode serve` worker) and visualized in the **TFLite Micro Simulation** page ([`TflmSimulation.tsx`](frontend/src/pages/TflmSimulation.tsx)).

---

## Application Evaluation & Limitations

### Evaluation Evidence (`backend/artifacts/evaluation/` & `reports/`)

- **Confusion Matrix & Per-Class Metrics (`per_class_metrics.csv`, `confusion_matrix_int8.csv`):**
  - Dynamic posture and locomotion classes achieve strong F1 scores under INT8: `LAYING` (`97.13%`), `WALKING` (`95.45%`), `WALKING_DOWNSTAIRS` (`93.15%`), and `WALKING_UPSTAIRS` (`92.12%`).
  - **Hard / ambiguous classes:** Stationary postures `SITTING` (`88.24%` F1; `36` test windows misclassified as `STANDING`) and `STANDING` (`89.02%` F1; `66` misclassified as `SITTING`) account for the largest error cluster due to similar gravity orientation without dynamic motion cues, alongside moderate confusion between `WALKING_DOWNSTAIRS` and `WALKING_UPSTAIRS` (`34` windows).
- **Macro Metrics:** Across all `2,947` test samples, INT8 retains `92.47%` accuracy, `92.76%` macro precision, `92.49%` macro recall, and `92.52%` macro F1.
- **Confidence & Calibration (`prediction_confidence.csv`, `calibration_analysis.csv`):** Expected Calibration Error (ECE across 10 bins) is `0.0142` for FP32/FP16 and `0.0133` for INT8.
- **Noise Robustness (`noise_robustness.csv`):** Under controlled additive Gaussian noise (`σ ∈ {0.0, 0.05, 0.15, 0.30}`) in standardized feature space, test accuracy declines mildly from `92.47%` (clean) to `92.16%` (FP32/FP16) and `92.13%` (INT8) at `σ = 0.30`.
- **Model Disagreement & McNemar Test (`statistical_comparison.csv`):** FP32 vs FP16 shows `100.00%` agreement (`0` changed predictions, `p = 1.0`). FP32 vs INT8 agrees on `99.73%` (`2,939 / 2,947`), with `8` discordant windows (`4` only FP32 correct, `4` only INT8 correct, McNemar `p = 1.0`, no statistically significant accuracy difference).

### Scope & Methodological Distinctions

- **Closed-set six-class classifier:** The model always predicts one of the 6 UCI HAR classes (`WALKING`, `WALKING_UPSTAIRS`, `WALKING_DOWNSTAIRS`, `SITTING`, `STANDING`, `LAYING`). No unknown/background rejection class or out-of-distribution rejection threshold is implemented.
- **Pre-engineered features:** Inference uses 561 pre-computed UCI HAR features; raw accelerometer/gyroscope filtering and FFT/time-domain feature extraction are not implemented on-device or in the backend.
- **Key scientific distinctions:**
  1. **Model storage ≠ runtime RAM:** `.tflite` file size (`195.9 KB` Flash footprint) is distinct from runtime tensor arena/RAM usage (e.g., FP16 shrinks on disk yet requires `727.48 KB` estimated runtime tensor memory because weights dequantize to `float32`).
  2. **Software-estimated memory ≠ physical MCU memory:** Python shape-based estimates (`3.20 / 727.48 / 0.81 KB`) and host TFLM arena measurements (`6,080` B) do not include total ESP32 firmware Flash, RTOS stacks, or driver buffers.
  3. **Host inference latency ≠ microcontroller latency:** Colab Xeon CPU and Windows host AMD64 timings reflect desktop/server x86 CPUs, not ESP32 clock speeds or memory buses.
  4. **Model compression ≠ measured energy savings:** Smaller models and integer weights are efficiency proxies, not verified energy (`mJ`) or carbon (`gCO₂e`) reductions.
  5. **Dataset test samples ≠ live sensor measurements:** Interactive live predictions replay pre-standardized `har_test_samples.npz` windows or uploaded 561-feature `.csv` rows rather than live physical IMU streams.

---

## Project Structure

```text
TinyML_CIA3/
├── GreenAI_Bench_TinyML_Research_Complete.ipynb  # Authoritative completed notebook
├── .gitignore
├── README.md
│
├── backend/
│   ├── main.py                         # FastAPI app, startup warm-up, TFLM worker lifecycle & CORS
│   ├── requirements.txt
│   ├── api/routes.py                   # REST API endpoints (/api/* & /api/tflm/*)
│   ├── services/
│   │   ├── config.py
│   │   ├── model_loader.py             # Cached FP32/FP16/INT8 TFLite interpreters
│   │   ├── preprocessing.py            # Normalization stats & CSV validation
│   │   ├── inference.py                # Quantization-aware Python TFLite inference
│   │   ├── dataset_service.py          # Official har_test_samples.npz loader
│   │   ├── metrics_service.py          # CSV/JSON loaders for baseline, TinyML & evaluation suite
│   │   ├── benchmarking.py             # Live local CPU Python TFLite benchmarking
│   │   └── tflm_service.py             # Cached persistent C++ TFLM worker & report service
│   └── artifacts/                      # 69 exported research artifacts + tflm_deployment report
│
├── tflm_host/
│   ├── README.md                       # Dedicated TFLite Micro host simulation documentation
│   ├── CMakeLists.txt                  # CMake build for pinned TFLM core + host runner
│   ├── tflm_version.json               # Pinned tensorflow/tflite-micro commit manifest
│   ├── src/main.cpp                    # C++ TFLM MicroInterpreter / RecordingMicroInterpreter runner
│   └── scripts/
│       ├── setup_tflm.py               # Fetches pinned upstream TFLM & verified dependencies
│       ├── convert_model_to_cc.py      # Converts har_int8.tflite to C++ byte array
│       ├── build_tflm_host.py          # Orchestrates fetch, conversion, CMake & Ninja build
│       └── generate_report.py          # Validates 2,947 samples & writes JSON deployment report
│
└── frontend/
    ├── package.json
    ├── package-lock.json
    ├── vite.config.ts                  # Dev proxy (/api → http://127.0.0.1:8000)
    └── src/
        ├── App.tsx
        ├── types/index.ts
        ├── services/api.ts
        ├── components/
        └── pages/
            ├── Overview.tsx
            ├── ModelComparison.tsx
            ├── LivePrediction.tsx
            ├── SideBySidePrediction.tsx
            ├── EfficiencyAnalysis.tsx
            ├── DeploymentCompatibility.tsx
            ├── BatchBenchmarking.tsx
            ├── StreamingInference.tsx
            ├── TflmSimulation.tsx
            └── SDG13.tsx
```

---

## Setup & Execution Instructions (Windows PowerShell)

### 1. Build the C++ TFLite Micro Host Runner (Optional if already built locally)

Requires Git, Python 3.11+, CMake, Ninja, and MinGW-w64 `gcc`/`g++` (tested with `C:\mingw64\bin`, GCC `15.2.0`):

```powershell
python tflm_host\scripts\build_tflm_host.py
```

To regenerate `backend\artifacts\tflm_deployment\tflm_deployment_report.json` after building:

```powershell
python tflm_host\scripts\generate_report.py
```

### 2. Start the FastAPI Backend (Terminal 1)

```powershell
cd backend
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
uvicorn main:app --reload --port 8000
```

### 3. Start the React Frontend (Terminal 2)

`frontend/package-lock.json` is committed in the repository, so reproducible installation via `npm ci` is supported:

```powershell
cd frontend
npm ci
npm run dev
```

### 4. Access the Application

- Open `http://localhost:5173` in your browser.
- Select **TFLite Micro Simulation** in the sidebar under **TINYML EXPERIMENTS** to inspect tensor arena usage, operator compatibility, interactive C++ TFLM inference, host latency benchmarks, and 2,947-sample validation against Python INT8 TFLite.

---

## Backend API Endpoints

- `GET /api/health` — Backend status, loaded TFLite models, test dataset & TFLM availability
- `GET /api/metrics` — Saved baseline CSVs, consolidated comparison, McNemar test, training history, and summaries
- `GET /api/evaluation` — Per-class metrics, confusion matrices, confidence distributions, calibration (ECE), noise robustness, and Pareto analysis
- `GET /api/models` — Model metadata, file sizes, tensor dtypes, and quantization parameters
- `GET /api/memory` — Experiment 1: model storage, estimated peak live tensor memory, and `tensor_details.csv`
- `GET /api/deployment` — Experiment 2: software static compatibility & `operator_analysis.csv`
- `GET /api/benchmarking` — Experiment 3: batch-size sweep (`1, 8, 16, 32, 64`)
- `GET /api/streaming` — Experiment 4: software streaming simulation summary & sampled pass-1 trace
- `GET /api/samples` / `GET /api/samples/{sample_id}` — Pre-normalized official test samples (`har_test_samples.npz`)
- `GET /api/samples/disagreements` — Official test rows where FP32 and INT8 disagree
- `POST /api/predict` — Single-model Python TFLite inference (`FP32`, `FP16`, or `INT8`)
- `POST /api/compare` (and `/api/predict/compare`) — Simultaneous FP32, FP16, and INT8 inference
- `POST /api/batch` (and `/api/predict/batch`) — Multi-row batch scoring
- `POST /api/predict/csv` — Validated 561-feature `.csv` upload inference
- `POST /api/benchmark/local` — Live local CPU Python TFLite benchmarking
- `GET /api/tflm/deployment` — Complete TFLM host deployment report & executable readiness
- `GET /api/tflm/operators` — TFLM `MicroMutableOpResolver<2>` and subgraph operator compatibility
- `GET /api/tflm/memory` — Configured vs actual TFLM tensor arena & `RecordingMicroAllocator` breakdown
- `GET /api/tflm/validation` — 2,947-sample C++ TFLM vs Python INT8 validation & confusion matrix
- `GET /api/tflm/benchmark` / `POST /api/tflm/benchmark` — Saved or live host CPU C++ TFLM latency benchmark
- `POST /api/tflm/infer` — Interactive single-sample C++ TFLM inference via cached `--mode serve` worker

---

## Evaluation Alignment (CO1–CO5)

| Outcome | Repository Evidence | Scope / Pending Items |
|---|---|---|
| **CO1** | HAR problem framing, UN SDG 13 motivation, subject-disjoint leakage-free split (`5,952 / 1,400 / 2,947`), and lightweight MLP (`561 → 256 → 128 → 64 → 6`, `185,414` params, `184,960` MACs). | Pre-engineered 561-feature representation used; no measured carbon/wattage values. |
| **CO2** | FP32 / FP16 / INT8 TFLite conversion, storage (`726.8 → 365.8 → 195.9 KB`), equal `92.47%` accuracy, host CPU latency, batch-size sweeps (`1..64`), and memory analysis. | Software/host CPU metrics only; smaller storage does not imply energy savings. |
| **CO3** | Per-class precision/recall/F1, 6×6 confusion matrices, `SITTING` vs `STANDING` hard-case analysis, confidence/ECE (`0.0133` INT8), Gaussian noise robustness, disagreement analysis, and McNemar's test (`p = 1.0`). | Closed 6-class taxonomy without background/unknown rejection. |
| **CO4** | Genuine C++ TFLM host simulation (`dfa2fe5`), `MicroMutableOpResolver<2>`, runtime quantization, `6,080` B actual arena usage (`16,384` B configured), `2,947 / 2,947` Python agreement, and `0.0983 ms` host median. | **Host-based simulation only (not ESP32 hardware); requires formal faculty approval for simulation substitution.** |
| **CO5** | Working React + FastAPI + C++ TFLM web application with live single, comparison, CSV, and TFLM simulation views. | **Demonstration video and presentation slides are not included in this repository** and must be prepared separately for viva/submission. |

---

## Acknowledgements and Third-Party Sources

### A. Dataset

This project uses the **UCI Human Activity Recognition Using Smartphones** dataset:

> Reyes-Ortiz, J., Anguita, D., Ghio, A., Oneto, L., & Parra, X. (2013). *Human Activity Recognition Using Smartphones*. UCI Machine Learning Repository. https://doi.org/10.24432/C54S4K

- **Dataset Page:** https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones
- **Licence:** Creative Commons Attribution 4.0 International (**CC BY 4.0**).
- **Attribution Note:** The project consumes the authors' pre-engineered 561-feature window representation (`X_train.txt`, `X_test.txt`, `y_train.txt`, `y_test.txt`, `subject_train.txt`); raw sensor feature extraction is external work by the dataset authors.

### B. TensorFlow Lite Micro

- **Upstream Repository:** https://github.com/tensorflow/tflite-micro
- **Licence:** Apache License 2.0
- **Pinned Commit Used:** `dfa2fe57c3cb6bb3460dac5e3d001176349ae8f1` (`2026-12-10`)
- **Integration Note:** GreenAI Bench compiles the upstream C++ TFLite Micro core and kernels directly into a native Windows host executable ([`tflm_host/`](tflm_host/)) for host-based deployment simulation.

### C. Third-Party Libraries & Build Dependencies

All external libraries retain their respective upstream copyrights and licences:

- **TFLite Micro Bundled C/C++ Dependencies** (fetched via upstream `download_dependencies.py`):
  - [Google FlatBuffers](https://github.com/google/flatbuffers) (`v25.9.23`) — Apache-2.0
  - [KissFFT](https://github.com/mborgerding/kissfft) (`131.2.0`, Copyright 2003–2010 Mark Borgerding) — BSD-3-Clause
  - [eyalroz/printf](https://github.com/eyalroz/printf) (commit `f8ed5a9bd9fa8384430973465e94aa14c925872d`, Copyright 2014 Marco Paland, 2021 Eyal Rozenberg) — MIT
- **Python Backend & ML Stack** (versions from active environment matching [`backend/requirements.txt`](backend/requirements.txt)):
  - [FastAPI](https://github.com/fastapi/fastapi) (`0.129.1`) — MIT
  - [Uvicorn](https://uvicorn.dev/) (`0.41.0`) — BSD-3-Clause
  - [Pydantic](https://github.com/pydantic/pydantic) (`2.12.5`) — MIT
  - [python-multipart](https://github.com/Kludex/python-multipart) (`0.0.22`) — Apache-2.0
  - [Requests](https://github.com/psf/requests) (`2.34.2`) — Apache-2.0
  - [Certifi](https://github.com/certifi/python-certifi) (`2026.10.23`) — MPL-2.0
  - [TensorFlow](https://www.tensorflow.org/) (`2.21.0`) — Apache-2.0
  - [Protocol Buffers (`protobuf`)](https://developers.google.com/protocol-buffers/) (`6.33.6`) — 3-Clause BSD
  - [NumPy](https://numpy.org/) (`2.4.2`) — BSD-3-Clause (with bundled third-party permissive notices)
  - [pandas](https://pandas.pydata.org/) (`2.3.3`) — BSD-3-Clause
  - [scikit-learn](https://scikit-learn.org/) (`1.7.2`) — BSD-3-Clause
  - [SciPy](https://scipy.org/) (`1.16.3`) — BSD-3-Clause (SciPy Developers)
- **React Frontend Stack** (resolved versions from [`frontend/package-lock.json`](frontend/package-lock.json)):
  - [React & React DOM](https://react.dev/) (`18.3.1`) — MIT
  - [Vite](https://vite.dev/) (`5.4.21`) — MIT
  - [TypeScript](https://www.typescriptlang.org/) (`5.9.3`) — Apache-2.0
  - [Tailwind CSS](https://tailwindcss.com/) (`3.4.19`) — MIT
  - [Recharts](https://recharts.org/) (`2.15.4`) — MIT
  - [Axios](https://axios-http.com/) (`1.22.0`) — MIT
  - [Lucide React](https://lucide.dev/) (`0.453.0`) — ISC
  - [clsx](https://github.com/lukeed/clsx) (`2.1.1`) — MIT · [tailwind-merge](https://github.com/dcastil/tailwind-merge) (`2.6.2`) — MIT · [class-variance-authority](https://github.com/joe-bell/cva) (`0.7.1`) — Apache-2.0 · [Autoprefixer](https://github.com/postcss/autoprefixer) (`10.7.1`) — MIT · [PostCSS](https://postcss.org/) (`8.5.34`) — MIT

### D. Original Project Work

The following components constitute original project work built on top of the external dataset and upstream frameworks listed above:

- Subject-disjoint Keras MLP training pipeline, FP32/FP16/INT8 TFLite conversion, and TinyML software experiment suite ([`GreenAI_Bench_TinyML_Research_Complete.ipynb`](GreenAI_Bench_TinyML_Research_Complete.ipynb)).
- Per-class, confusion-matrix, confidence/calibration (ECE), additive Gaussian noise robustness, Pareto, and McNemar evaluation analyses.
- FastAPI backend architecture (`backend/api/`, `backend/services/`) including quantization-aware I/O handling, CSV validation, and cached worker management.
- Native C++ TFLite Micro host runner ([`tflm_host/src/main.cpp`](tflm_host/src/main.cpp)), reproducible CMake/Python build & conversion scripts (`tflm_host/scripts/`), and 2,947-sample validation pipeline.
- React + TypeScript + Tailwind CSS dashboard (`frontend/src/`) including live prediction, side-by-side comparison, evaluation charts, and the TFLite Micro host simulation view.

---

## Author

**Tejas R M**  
M.Sc. Artificial Intelligence and Machine Learning  
CHRIST University

GitHub: [@Tejas2913](https://github.com/Tejas2913)
