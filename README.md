# GreenAI Bench: How Much Accuracy Does Saving Energy Cost?

A full-stack **React + FastAPI** benchmarking and live inference application comparing **FP32**, **FP16**, and **INT8** TensorFlow Lite variants of the same neural network trained on **UCI Human Activity Recognition (UCI HAR)**, extended with four software-only TinyML experiments under **UN SDG 13 – Climate Action**.

---

## Research Objective & SDG 13 Connection

**Research question:** *How much accuracy do we sacrifice when reducing model precision and model storage, and what runtime and memory trade-offs emerge?*

Under **UN SDG 13 (Climate Action)**, GreenAI Bench investigates whether post-training quantization (`FP32 → FP16 → INT8`) preserves predictive quality while shrinking model storage and runtime footprint for resource-constrained edge deployments.

---

## UCI HAR Dataset Description

- **Task:** 6-class human activity recognition (`WALKING`, `WALKING_UPSTAIRS`, `WALKING_DOWNSTAIRS`, `SITTING`, `STANDING`, `LAYING`) from smartphone accelerometer and gyroscope signals.
- **Input representation:** **561** time- and frequency-domain engineered features per `2.56 s` sliding window (`50%` overlap, `1280 ms` hop).
- **Subject-disjoint split (30 subjects):** `5,952` training fit · `1,400` validation · `2,947` official test samples (`backend/artifacts/har_test_samples.npz`, pre-standardized using training statistics in `normalization_stats.npz`).

---

## Architecture Overview

- **Application Stack:** React + Vite + TypeScript + Tailwind CSS + Recharts frontend (`frontend/`) → FastAPI REST backend (`backend/`) → cached TensorFlow Lite interpreters (`FP32`, `FP16`, `INT8`) with quantization-aware input scaling and output dequantization.
- **Evaluated MLP Model:** Same trained `561 → 256 → 128 → 64 → 6` multilayer perceptron across all three exports (`185,414` parameters; `184,960` MACs per inference).

---

## Authoritative Sources

- **Completed Research Notebook:** `GreenAI_Bench_TinyML_Research_Complete.ipynb`
- **Extracted Artifact Package:** `backend/artifacts/` (69 files extracted from `greenai_bench_artifacts.zip`)

---

## Key Experimental Findings (From Exported Artifacts)

| Variant | Test Accuracy | Size (KB) | Est. Peak Live Tensor Mem | Batch-1 Median | Batch-64 Median | Streaming Mean | Static TFLM Compatibility |
|---|---:|---:|---:|---:|---:|---:|---|
| **FP32** | 92.47% | 726.8 KB | 3.20 KB | 0.0275 ms | 0.0063 ms | 0.0317 ms | Suitable w/ considerations |
| **FP16** | 92.47% | 365.8 KB (-49.7%) | 727.48 KB | 0.0271 ms | 0.0062 ms | 0.0308 ms | Potential compatibility limitations |
| **INT8** | 92.47% | 195.9 KB (-73.0%) | 0.81 KB | 0.0361 ms | 0.0079 ms | 0.0455 ms | Suitable based on static inspection |

**Memory interpretation:** Estimated peak live runtime tensor memory is a software-derived estimate, not measured MCU RAM. The FP16 estimate includes dequantized weight copies, which explains its higher value. These figures should not be interpreted as actual TensorFlow Lite Micro tensor arena requirements.

**Latency interpretation:** Latency figures are software benchmarks from the notebook's host execution environment, not measurements from a physical microcontroller. Batch-64 results represent the configured batch benchmark and should not be interpreted as single-sample streaming latency.

*Scientific honesty note: No microcontroller, physical sensor, or power meter was attached. Physical electricity (`mJ/inference`), battery life, and carbon emissions were not measured.*

---

## Project Structure

```text
TinyML_CIA3/
├── GreenAI_Bench_TinyML_Research_Complete.ipynb  # Authoritative completed notebook
├── .gitignore
├── README.md
│
├── backend/
│   ├── main.py                         # FastAPI app, startup warm-up & CORS
│   ├── requirements.txt
│   ├── api/routes.py                   # REST API endpoints (/api/*)
│   ├── services/
│   │   ├── config.py
│   │   ├── model_loader.py             # Cached FP32/FP16/INT8 TFLite interpreters
│   │   ├── preprocessing.py            # Normalization stats & CSV validation
│   │   ├── inference.py                # Quantization-aware inference & compare
│   │   ├── dataset_service.py          # Official har_test_samples.npz loader
│   │   ├── metrics_service.py          # CSV/JSON loaders for baseline, TinyML & evaluation suite
│   │   └── benchmarking.py             # Live local CPU runtime benchmarking
│   └── artifacts/                      # 69 extracted files from greenai_bench_artifacts.zip
│       ├── har_test_samples.npz        # Already-normalized 2947 × 561 test samples & labels
│       ├── models/                     # har_fp32.tflite, har_fp16.tflite, har_int8.tflite, normalization_stats.npz
│       ├── evaluation/                 # Per-class metrics, confusion matrices, confidence, ECE, noise, Pareto
│       ├── results/                    # Baseline benchmark CSVs & training_history.csv
│       ├── memory_analysis/            # memory_results.csv, memory_summary.json, tensor_details.csv
│       ├── deployment_analysis/        # deployment_compatibility.json, operator_analysis.csv
│       ├── benchmarking/               # batch_size_results.csv (batch sizes 1..64)
│       ├── streaming/                  # streaming_summary.csv, streaming_results.csv
│       ├── reports/                    # consolidated_comparison.csv, tinyml_analysis_report.txt, etc.
│       └── figures/                    # Exported notebook plots
│
└── frontend/
    ├── package.json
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
            └── SDG13.tsx
```

---

## Setup & Local Execution

### 1. Start the FastAPI Backend

```powershell
cd backend
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
uvicorn main:app --reload --port 8000
```

### 2. Start the React Frontend

In a second terminal:

```powershell
cd frontend
npm ci
npm run dev
```

Open `http://localhost:5173` in your browser.

---

## Backend API Endpoints

- `GET /api/health` — Backend status, loaded TFLite models, test dataset & TinyML experiment status
- `GET /api/metrics` — Saved baseline CSVs, consolidated comparison, McNemar test, training history, and summaries
- `GET /api/evaluation` — Per-class metrics, confusion matrices, confidence distributions, calibration (ECE), noise robustness, and Pareto analysis
- `GET /api/models` — Model metadata, file sizes, tensor dtypes, and quantization parameters
- `GET /api/memory` — Experiment 1: model storage, estimated peak live tensor memory, and `tensor_details.csv`
- `GET /api/deployment` — Experiment 2: software static compatibility & `operator_analysis.csv`
- `GET /api/benchmarking` — Experiment 3: batch-size sweep (`1, 8, 16, 32, 64`)
- `GET /api/streaming` — Experiment 4: software streaming simulation summary & sampled pass-1 trace
- `GET /api/samples` / `GET /api/samples/{sample_id}` — Pre-normalized official test samples (`har_test_samples.npz`)
- `GET /api/samples/disagreements` — Official test rows where FP32 and INT8 disagree
- `POST /api/predict` — Single-model inference (`FP32`, `FP16`, or `INT8`)
- `POST /api/compare` (and `/api/predict/compare`) — Simultaneous FP32, FP16, and INT8 inference
- `POST /api/batch` (and `/api/predict/batch`) — Multi-row batch scoring
- `POST /api/predict/csv` — Validated 561-feature `.csv` upload inference
- `POST /api/benchmark/local` — Live local CPU runtime benchmarking

---

## Research Limitations & Scientific Honesty

- **Model Size Reduction ≠ Measured Energy Savings:** Actual electricity consumption (`mJ/inference`), battery drain, and carbon emissions (`gCO₂e`) were **not measured** because Colab VMs lack physical wattage meters.
- **Software-Only TinyML Evaluation:** Compatibility checks, tensor memory figures (`estimated_peak_live_runtime_tensor_memory_kb`), and streaming latency traces are static inspections or host-CPU software simulations—no physical ESP32, Arduino, or ARM Cortex-M microcontroller deployment was performed.
- **Feature Extraction Excluded:** Inference timings reflect TFLite forward passes on pre-extracted 561-feature vectors and exclude raw IMU sensor sampling and signal-processing compute.

---

## Author

**Tejas R M**  
M.Sc. Artificial Intelligence and Machine Learning  
CHRIST University

GitHub: [@Tejas2913](https://github.com/Tejas2913)
