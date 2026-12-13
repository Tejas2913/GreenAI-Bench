# GreenAI Bench — TensorFlow Lite Micro (TFLM) Host Deployment Simulation

This module builds and runs a **genuine C++ TensorFlow Lite Micro (TFLM) host deployment simulation** using the existing quantized INT8 UCI HAR model (`backend/artifacts/models/har_int8.tflite`) and official pre-standardised UCI HAR test samples (`backend/artifacts/har_test_samples.npz`).

> **Limitations Notice:** This is a host-based TensorFlow Lite Micro deployment simulation. No physical ESP32 deployment, live sensor acquisition, MCU RAM measurement or hardware power measurement was performed.

---

## 1. Architecture

```text
React Frontend (TflmSimulation.tsx)
   │  HTTP JSON (/api/tflm/*)
   ▼
FastAPI Backend (backend/services/tflm_service.py)
   │  Cached persistent worker (--mode serve) / report loader
   ▼
C++ Host Binary (tflm_host/build/tflm_har_runner.exe)
   ├── tflite::MicroInterpreter / RecordingMicroInterpreter
   ├── tflite::MicroMutableOpResolver<2> (FULLY_CONNECTED, SOFTMAX)
   ├── 16 KB Static Tensor Arena + RecordingMicroAllocator
   └── C++ INT8 Model FlatBuffer Array (generated/model_data.cc)
```

---

## 2. Runtime Dependency & Pinned Version

- **Official Repository:** `https://github.com/tensorflow/tflite-micro.git`
- **Pinned Commit:** `dfa2fe57c3cb6bb3460dac5e3d001176349ae8f1` (`2026-12-10`)
- **Version Manifest:** `tflm_host/tflm_version.json`
- **Bundled TFLM Dependencies (fetched via TFLM `download_dependencies.py`):**
  - `flatbuffers` (`v25.9.23`)
  - `kissfft` (`131.2.0`)
  - `eyalroz_printf` (`f8ed5a9bd9fa8384430973465e94aa14c925872d`)

---

## 3. Build Instructions (Windows PowerShell)

### Prerequisites
- Python 3.11+
- Git
- CMake (4.x), Ninja, and MinGW-w64 `gcc`/`g++` (`C:\mingw64\bin`, GCC 15.2.0)

### Automated Fetch, Convert, and Build

From the project root (`TinyML_CIA3`):

```powershell
python tflm_host\scripts\build_tflm_host.py
```

This script executes three reproducible steps:
1. `tflm_host\scripts\setup_tflm.py` — Clones/verifies `tensorflow/tflite-micro` at commit `dfa2fe57c3cb6bb3460dac5e3d001176349ae8f1` and downloads verified `flatbuffers`, `kissfft`, and `eyalroz_printf`.
2. `tflm_host\scripts\convert_model_to_cc.py` — Converts `backend\artifacts\models\har_int8.tflite` (`200,640` bytes) into `tflm_host\generated\model_data.h` and `model_data.cc`.
3. Configures CMake + Ninja (`-O2 -std=c++17 -fno-rtti -fno-exceptions`) and compiles `tflm_host\build\tflm_har_runner.exe`.

For a clean rebuild:

```powershell
python tflm_host\scripts\build_tflm_host.py --clean
```

---

## 4. Model Conversion

`convert_model_to_cc.py` reads the existing `har_int8.tflite` FlatBuffer without modifying or retraining it and emits a 16-byte-aligned C++ byte array (`g_har_int8_model_data[]`), length constant (`g_har_int8_model_data_len`), SHA-256 checksum, and pinned TFLM commit string into `tflm_host\generated\`.

---

## 5. Operator Resolver & Compatibility

Inspecting `har_int8.tflite` shows 5 subgraph operators across all layers:
- `FULLY_CONNECTED` (layers `#0`–`#3`)
- `SOFTMAX` (output layer `#4`)

`tflm_host\src\main.cpp` registers **only** these two operators using `tflite::MicroMutableOpResolver<2>`:
- `resolver.AddFullyConnected()`
- `resolver.AddSoftmax()`

`AllocateTensors()` returns `kTfLiteOk`, and all 5 subgraph operators execute natively in TFLite Micro without fallbacks or regular TFLite substitution.

---

## 6. Tensor Arena & Memory Analysis

`main.cpp` evaluates both:
1. Standard `tflite::MicroInterpreter` (`configured_arena_bytes = 16,384` B) reporting `actual_arena_used_bytes = 6,080` B (`37.11%` utilization).
2. `tflite::RecordingMicroInterpreter` (`24,576` B recording arena) capturing:
   - `head_non_persistent_bytes`: `832` B
   - `tail_persistent_bytes`: `5,456` B (including `456` B recording allocator overhead)
   - `alignment_padding_overhead_bytes`: `36` B
   - Per-bucket recorded allocations (`eval_tensor_data`, `persistent_tflite_tensor_data`, `persistent_quantization_data`, `persistent_buffer_data`, `node_and_registration_array`)

Configured arena capacity (`16,384` B) is strictly separated from actual runtime allocation (`6,080` B) and does not represent total ESP32 firmware RAM/flash.

---

## 7. Quantisation Pipeline

Quantisation metadata is queried dynamically from `interpreter.input(0)` and `interpreter.output(0)` at runtime (never hardcoded):
- **Input Tensor (`[1, 561]`, `int8`, `561` B):** `scale = 0.115762085`, `zero_point = -67`
- **Output Tensor (`[1, 6]`, `int8`, `6` B):** `scale = 0.00390625`, `zero_point = -128`

Pre-standardised UCI HAR features (`561` floats from `har_test_samples.npz`) are **not** normalised again. In C++:
- Quantise input: `clamp(nearbyintf(x / in_scale) + in_zp, -128, 127)`
- Dequantise output: `(int8_out - out_zp) * out_scale`

---

## 8. Running Inference, Benchmarking & Validation

### Inspect Runtime Metadata & Arena Breakdown
```powershell
.\tflm_host\build\tflm_har_runner.exe --mode info
```

### Run Host Benchmark (Monotonic `std::chrono::steady_clock`)
```powershell
.\tflm_host\build\tflm_har_runner.exe --mode benchmark --warmup 100 --iterations 2947
```

### Regenerate Full 2,947-Sample Validation & JSON Deployment Report
```powershell
python tflm_host\scripts\generate_report.py
```

Outputs `backend\artifacts\tflm_deployment\tflm_deployment_report.json`:
- **Samples evaluated:** `2,947`
- **Python INT8 vs TFLM C++ agreement:** `2,947 / 2,947` (`100.0000%`, `0` mismatches)
- **TFLite Micro accuracy:** `92.4669%` (matching Python INT8 `92.4669%`)
- **Output score delta (`|py_int8 - tflm|`):** max `0.042969`, mean `0.0000851` (caused by minor integer fixed-point softmax differences without affecting any top-1 prediction)
- **Host Benchmark (`2,947` official windows):** mean `0.1044 ms`, median `0.0983 ms`, min `0.0904 ms`, max `0.9367 ms`, std `0.0385 ms`, `0` failed inferences

### FastAPI Endpoints
- `GET /api/tflm/deployment`
- `GET /api/tflm/operators`
- `GET /api/tflm/memory`
- `GET /api/tflm/validation`
- `GET /api/tflm/benchmark`
- `POST /api/tflm/infer` (uses cached persistent `--mode serve` C++ process)
- `POST /api/tflm/benchmark`

---

## 9. Troubleshooting

- **`cmake` / `g++` not found on Windows:** Ensure `C:\mingw64\bin` (MinGW-w64 GCC 15+) is installed and on `PATH`. `build_tflm_host.py` automatically prepends `C:\mingw64\bin` if present.
- **`tflm_deployment_report.json` missing (HTTP 503):** Run `python tflm_host\scripts\build_tflm_host.py` followed by `python tflm_host\scripts\generate_report.py`.
- **`AllocateTensors()` fails:** Increase `--arena-bytes` above `6080` bytes (or `8192` bytes with recording allocator).
- **Double-normalisation pitfall:** Never apply `normalization_stats.npz` to rows loaded from `har_test_samples.npz`; those features are already Z-score standardised.

---

## 10. Limitations

- Host CPU execution (`Windows 10 AMD64` / MinGW-w64) differs fundamentally from ESP32 Xtensa/RISC-V instruction pipelines, clock speeds, cache behavior, and SRAM layout.
- Actual ESP32 firmware binary size, RTOS stack overhead, accelerometer/gyroscope SPI/I2C acquisition, and 561-feature extraction cost are excluded.
- Electricity consumption (`mJ/inference`), battery life, and carbon emissions are **not** measured.
