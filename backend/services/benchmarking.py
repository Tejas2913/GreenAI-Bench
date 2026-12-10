"""Live local runtime benchmarking (strictly separated from saved Colab CSVs)."""

from __future__ import annotations

import platform
import time
from typing import Any

import numpy as np

from .config import NUM_FEATURES, PRECISION_ORDER
from .inference import dequantize_output, quantize_input
from .model_loader import ModelBundle


def run_local_runtime_benchmark(
    bundles: dict[str, ModelBundle],
    sample_inputs: np.ndarray,
    warmup_iterations: int = 30,
    measured_iterations: int = 200,
    rounds: int = 3,
    input_source: str = "Official UCI HAR test windows",
) -> dict[str, Any]:
    """Benchmark FP32, FP16, and INT8 on the current local machine."""
    inputs = np.asarray(sample_inputs, dtype=np.float32)
    if inputs.ndim != 2 or inputs.shape[1] != NUM_FEATURES or len(inputs) == 0:
        raise ValueError(f"Expected inputs shape (N, {NUM_FEATURES}), got {inputs.shape}.")

    n_pool = len(inputs)
    records = {p: {"e2e": [], "invoke": []} for p in PRECISION_ORDER}

    for r in range(rounds):
        order = PRECISION_ORDER[r % 3 :] + PRECISION_ORDER[: r % 3]
        for precision in order:
            bundle = bundles[precision]
            interp = bundle.interpreter
            inp = bundle.input_detail
            out = bundle.output_detail

            for i in range(warmup_iterations):
                x = inputs[i % n_pool : (i % n_pool) + 1]
                interp.set_tensor(inp["index"], quantize_input(x, inp))
                interp.invoke()
                _ = dequantize_output(interp.get_tensor(out["index"]), out)

            e2e = np.empty(measured_iterations, dtype=np.float64)
            inv = np.empty(measured_iterations, dtype=np.float64)
            for i in range(measured_iterations):
                x = inputs[i % n_pool : (i % n_pool) + 1]
                t0 = time.perf_counter_ns()
                interp.set_tensor(inp["index"], quantize_input(x, inp))
                t1 = time.perf_counter_ns()
                interp.invoke()
                t2 = time.perf_counter_ns()
                _ = dequantize_output(interp.get_tensor(out["index"]), out)
                t3 = time.perf_counter_ns()
                e2e[i] = (t3 - t0) / 1e6
                inv[i] = (t2 - t1) / 1e6

            records[precision]["e2e"].append(e2e)
            records[precision]["invoke"].append(inv)

    fp32_med = float(np.median(np.concatenate(records["FP32"]["e2e"])))
    results = []
    for precision in PRECISION_ORDER:
        all_e2e = np.concatenate(records[precision]["e2e"])
        all_inv = np.concatenate(records[precision]["invoke"])
        med = float(np.median(all_e2e))
        mean = float(np.mean(all_e2e))
        results.append(
            {
                "precision": precision,
                "mean_latency_ms": round(mean, 5),
                "median_latency_ms": round(med, 5),
                "std_latency_ms": round(float(np.std(all_e2e, ddof=1)), 5),
                "p95_latency_ms": round(float(np.percentile(all_e2e, 95)), 5),
                "invoke_median_ms": round(float(np.median(all_inv)), 5),
                "single_sample_rate_sps": round(float(1000.0 / mean), 2),
                "speedup_vs_fp32": round(float(fp32_med / med) if med > 0 else 0.0, 4),
            }
        )

    return {
        "measurement_type": "live_local_runtime",
        "input_source": input_source,
        "warmup_iterations": warmup_iterations,
        "measured_iterations": measured_iterations,
        "rounds": rounds,
        "environment": {
            "platform": platform.platform(),
            "processor": platform.processor() or "Unknown CPU",
            "python": platform.python_version(),
            "tflite_threads": 1,
        },
        "results": results,
    }
