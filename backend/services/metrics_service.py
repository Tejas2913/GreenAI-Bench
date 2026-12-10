"""Saved experimental CSV and JSON loaders for baseline and TinyML extension experiments."""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .config import (
    BENCHMARKING_DIR,
    CLASS_NAMES,
    DEPLOYMENT_DIR,
    EVALUATION_DIR,
    MEMORY_DIR,
    PRECISION_ORDER,
    REPORTS_DIR,
    RESULTS_DIR,
    STREAMING_DIR,
)
from .dataset_service import load_test_dataset
from .inference import predict_batch
from .model_loader import ensure_artifacts_extracted, model_registry


class BenchmarkDataError(RuntimeError):
    """Raised when expected experimental CSV or JSON artifacts are missing or invalid."""


def _load_csv(
    directory: Path,
    filename: str,
    required_cols: list[str],
    index_col: int | None = None,
) -> pd.DataFrame:
    path = directory / filename
    if not path.exists():
        raise BenchmarkDataError(f"Missing experimental artifact file: {path}")
    try:
        df = pd.read_csv(path, index_col=index_col)
    except Exception as exc:
        raise BenchmarkDataError(f"Failed to read '{filename}': {exc}") from exc

    missing = [col for col in required_cols if col not in df.columns]
    if missing:
        raise BenchmarkDataError(
            f"'{filename}' is missing required column(s): {missing}"
        )
    return df


def _load_json(directory: Path, filename: str) -> dict[str, Any]:
    path = directory / filename
    if not path.exists():
        raise BenchmarkDataError(f"Missing JSON artifact file: {path}")
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise BenchmarkDataError(f"Failed to parse '{filename}': {exc}") from exc


def _clean_value(v: Any) -> Any:
    if isinstance(v, (float, np.floating)):
        if np.isnan(v) or np.isinf(v):
            return None
        return float(v)
    if isinstance(v, (int, np.integer)):
        return int(v)
    return str(v)


def _speed_verdict(bench_df: pd.DataFrame, model: str) -> str:
    if model == "FP32":
        return "baseline (1.00x)"
    ratio = float(bench_df.loc["FP32", "latency_median_ms"]) / float(
        bench_df.loc[model, "latency_median_ms"]
    )
    if float(bench_df.loc[model, "round_median_max_ms"]) < float(
        bench_df.loc["FP32", "round_median_min_ms"]
    ):
        return f"consistently faster than FP32 ({ratio:.2f}x median speedup)"
    if float(bench_df.loc[model, "round_median_min_ms"]) > float(
        bench_df.loc["FP32", "round_median_max_ms"]
    ):
        return f"consistently slower than FP32 ({ratio:.2f}x median speedup)"
    return f"not clearly different from FP32 ({ratio:.2f}x; round-to-round ranges overlap)"


@lru_cache(maxsize=1)
def load_all_metrics_payload() -> dict[str, Any]:
    """Load all baseline benchmark CSVs, consolidated comparison, and research summaries."""
    ensure_artifacts_extracted()

    final_df = _load_csv(RESULTS_DIR, "final_comparison.csv", ["Metric", *PRECISION_ORDER]).set_index("Metric")
    bench_df = _load_csv(
        RESULTS_DIR,
        "benchmark_results.csv",
        [
            "model",
            "size_kb",
            "size_mb",
            "latency_mean_ms",
            "latency_median_ms",
            "latency_std_ms",
            "latency_p95_ms",
            "round_median_min_ms",
            "round_median_max_ms",
            "invoke_median_ms",
            "single_sample_rate_sps",
            "batch_throughput_sps",
            "batch_throughput_std_sps",
            "cpu_ms_per_inference",
            "size_reduction_pct",
        ],
    ).set_index("model")
    rounds_df = _load_csv(
        RESULTS_DIR,
        "benchmark_rounds.csv",
        [
            "round",
            "model",
            "mean_latency_ms",
            "median_latency_ms",
            "invoke_median_ms",
            "cpu_ms_per_inference",
            "batch_throughput_sps",
        ],
    )
    mcnemar_df = _load_csv(
        RESULTS_DIR,
        "mcnemar_test.csv",
        [
            "only FP32 correct",
            "only quantized correct",
            "predictions differing from FP32",
            "McNemar p-value",
        ],
        index_col=0,
    )
    eff_df = _load_csv(RESULTS_DIR, "efficiency_proxies.csv", PRECISION_ORDER, index_col=0)
    hist_df = _load_csv(
        RESULTS_DIR,
        "training_history.csv",
        ["epoch", "accuracy", "loss", "val_accuracy", "val_loss"],
    )

    consolidated_path = REPORTS_DIR / "consolidated_comparison.csv"
    consolidated_rows: list[dict[str, Any]] = []
    if consolidated_path.exists():
        cons_df = pd.read_csv(consolidated_path)
        for _, row in cons_df.iterrows():
            consolidated_rows.append(
                {
                    "metric": str(row["Metric"]),
                    **{p: _clean_value(row[p]) for p in PRECISION_ORDER},
                }
            )

    summary_path = RESULTS_DIR / "research_summary.txt"
    research_summary = summary_path.read_text(encoding="utf-8") if summary_path.exists() else ""

    updated_summary_path = REPORTS_DIR / "updated_research_summary.txt"
    updated_research_summary = (
        updated_summary_path.read_text(encoding="utf-8")
        if updated_summary_path.exists()
        else ""
    )

    tinyml_report_path = REPORTS_DIR / "tinyml_analysis_report.txt"
    tinyml_analysis_report = (
        tinyml_report_path.read_text(encoding="utf-8")
        if tinyml_report_path.exists()
        else ""
    )

    models_summary: dict[str, dict[str, Any]] = {}
    for p in PRECISION_ORDER:
        models_summary[p] = {
            "precision": p,
            "accuracy_pct": float(final_df.loc["Accuracy (%)", p]),
            "precision_macro_pct": float(final_df.loc["Precision, macro (%)", p]),
            "recall_macro_pct": float(final_df.loc["Recall, macro (%)", p]),
            "f1_macro_pct": float(final_df.loc["F1-score, macro (%)", p]),
            "accuracy_diff_pp": float(final_df.loc["Accuracy difference vs FP32 (pp)", p]),
            "size_kb": float(bench_df.loc[p, "size_kb"]),
            "size_mb": float(bench_df.loc[p, "size_mb"]),
            "size_reduction_pct": float(bench_df.loc[p, "size_reduction_pct"]),
            "latency_mean_ms": float(bench_df.loc[p, "latency_mean_ms"]),
            "latency_median_ms": float(bench_df.loc[p, "latency_median_ms"]),
            "latency_std_ms": float(bench_df.loc[p, "latency_std_ms"]),
            "latency_p95_ms": float(bench_df.loc[p, "latency_p95_ms"]),
            "round_median_min_ms": float(bench_df.loc[p, "round_median_min_ms"]),
            "round_median_max_ms": float(bench_df.loc[p, "round_median_max_ms"]),
            "invoke_median_ms": float(bench_df.loc[p, "invoke_median_ms"]),
            "single_sample_rate_sps": float(bench_df.loc[p, "single_sample_rate_sps"]),
            "batch_throughput_sps": float(bench_df.loc[p, "batch_throughput_sps"]),
            "batch_throughput_std_sps": float(bench_df.loc[p, "batch_throughput_std_sps"]),
            "cpu_ms_per_inference": float(bench_df.loc[p, "cpu_ms_per_inference"]),
            "speedup_vs_fp32_median": float(final_df.loc["Speedup vs FP32 (median)", p]),
            "batch_speedup_vs_fp32": float(final_df.loc["Batch speedup vs FP32", p]),
            "acc_loss_per_10pct_size_pp": _clean_value(
                final_df.loc["Accuracy loss per 10% storage reduction (pp)", p]
            ),
            "macs_per_inference": int(float(eff_df.loc["MACs per inference", p])),
            "weight_storage_kb": float(eff_df.loc["Weight matrix storage (KB)", p]),
            "energy_consumption": str(final_df.loc["Energy consumption (mJ/inference)", p]),
        }

    max_red_model = max(PRECISION_ORDER, key=lambda p: models_summary[p]["size_reduction_pct"])
    best_lat_model = min(PRECISION_ORDER, key=lambda p: models_summary[p]["latency_median_ms"])
    best_thr_model = max(PRECISION_ORDER, key=lambda p: models_summary[p]["batch_throughput_sps"])

    int8_diff = int(float(mcnemar_df.loc["INT8", "predictions differing from FP32"]))
    int8_p = float(mcnemar_df.loc["INT8", "McNemar p-value"])
    fp16_diff = int(float(mcnemar_df.loc["FP16", "predictions differing from FP32"]))

    fp16_verdict = _speed_verdict(bench_df, "FP16")
    int8_verdict = _speed_verdict(bench_df, "INT8")

    tradeoff_notes = {
        "predictive_stability": (
            f"All three precision variants achieved {models_summary['FP32']['accuracy_pct']:.2f}% test accuracy "
            f"across 2,947 official test windows. FP16 produced {fp16_diff} prediction differences vs FP32, "
            f"and INT8 differed on {int8_diff} of 2,947 windows (4 only FP32 correct, 4 only INT8 correct; "
            f"McNemar p = {int8_p:.3g})."
        ),
        "storage_efficiency": (
            f"{max_red_model} cuts model file size by {models_summary[max_red_model]['size_reduction_pct']:.1f}% "
            f"({models_summary[max_red_model]['size_kb']:.1f} KB vs {models_summary['FP32']['size_kb']:.1f} KB for FP32), "
            f"while FP16 reduces file size by {models_summary['FP16']['size_reduction_pct']:.1f}% "
            f"({models_summary['FP16']['size_kb']:.1f} KB) with 0.000 pp net accuracy drop."
        ),
        "latency_and_hardware": (
            f"On the Colab Intel Xeon CPU (1 thread), {best_lat_model} had the lowest baseline median latency "
            f"({models_summary[best_lat_model]['latency_median_ms']:.4f} ms) and {best_thr_model} achieved the highest "
            f"batch throughput ({models_summary[best_thr_model]['batch_throughput_sps']:,.0f} samples/s). "
            f"FP16 is {fp16_verdict}; INT8 is {int8_verdict}. Although INT8 had the fastest pure invoke() kernel "
            f"({models_summary['INT8']['invoke_median_ms']:.4f} ms vs {models_summary['FP32']['invoke_median_ms']:.4f} ms), "
            f"end-to-end INT8 latency ({models_summary['INT8']['latency_median_ms']:.4f} ms) reflects NumPy/Python "
            f"quantize/dequantize overhead around a compact 185K-parameter MLP."
        ),
    }

    final_table_rows = [
        {"metric": str(metric_name), **{p: _clean_value(row[p]) for p in PRECISION_ORDER}}
        for metric_name, row in final_df.iterrows()
    ]

    mcnemar_rows = [
        {
            "model": str(idx),
            "only_fp32_correct": int(float(row["only FP32 correct"])),
            "only_quantized_correct": int(float(row["only quantized correct"])),
            "predictions_differing": int(float(row["predictions differing from FP32"])),
            "p_value": float(row["McNemar p-value"]),
        }
        for idx, row in mcnemar_df.iterrows()
    ]

    rounds_rows = [
        {
            "round": int(row["round"]),
            "model": str(row["model"]),
            "mean_latency_ms": float(row["mean_latency_ms"]),
            "median_latency_ms": float(row["median_latency_ms"]),
            "invoke_median_ms": float(row["invoke_median_ms"]),
            "cpu_ms_per_inference": float(row["cpu_ms_per_inference"]),
            "batch_throughput_sps": float(row["batch_throughput_sps"]),
        }
        for _, row in rounds_df.iterrows()
    ]

    training_rows = [
        {
            "epoch": int(row["epoch"]),
            "accuracy": float(row["accuracy"]),
            "loss": float(row["loss"]),
            "val_accuracy": float(row["val_accuracy"]),
            "val_loss": float(row["val_loss"]),
        }
        for _, row in hist_df.iterrows()
    ]

    return {
        "kpis": {
            "max_size_reduction_model": max_red_model,
            "max_size_reduction_pct": models_summary[max_red_model]["size_reduction_pct"],
            "best_latency_model": best_lat_model,
            "best_latency_ms": models_summary[best_lat_model]["latency_median_ms"],
            "best_throughput_model": best_thr_model,
            "best_throughput_sps": models_summary[best_thr_model]["batch_throughput_sps"],
        },
        "models": models_summary,
        "final_comparison_table": final_table_rows,
        "consolidated_comparison": consolidated_rows,
        "mcnemar_test": mcnemar_rows,
        "benchmark_rounds": rounds_rows,
        "training_history": training_rows,
        "tradeoff_notes": tradeoff_notes,
        "research_summary": research_summary,
        "updated_research_summary": updated_research_summary,
        "tinyml_analysis_report": tinyml_analysis_report,
    }


@lru_cache(maxsize=1)
def load_memory_analysis() -> dict[str, Any]:
    """Load TinyML Experiment 1: memory footprint & tensor breakdown."""
    ensure_artifacts_extracted()
    mem_df = _load_csv(
        MEMORY_DIR,
        "memory_results.csv",
        [
            "model",
            "file_size_bytes",
            "file_size_kb",
            "constant_weight_bias_kb",
            "input_tensor_bytes",
            "output_tensor_bytes",
            "runtime_tensors_sum_kb",
            "dequantized_weight_copies_kb",
            "estimated_peak_live_runtime_tensor_memory_kb",
            "tensor_count",
        ],
    )
    tensor_df = _load_csv(
        MEMORY_DIR,
        "tensor_details.csv",
        ["model", "index", "name", "role", "shape", "dtype", "bytes"],
    )
    summary_json = _load_json(MEMORY_DIR, "memory_summary.json")

    models_rows = []
    for _, row in mem_df.iterrows():
        models_rows.append(
            {
                "model": str(row["model"]),
                "file_size_bytes": int(float(row["file_size_bytes"])),
                "file_size_kb": float(row["file_size_kb"]),
                "constant_weight_bias_kb": float(row["constant_weight_bias_kb"]),
                "input_tensor_bytes": int(float(row["input_tensor_bytes"])),
                "output_tensor_bytes": int(float(row["output_tensor_bytes"])),
                "runtime_tensors_sum_kb": float(row["runtime_tensors_sum_kb"]),
                "dequantized_weight_copies_kb": float(row["dequantized_weight_copies_kb"]),
                "estimated_peak_live_runtime_tensor_memory_kb": float(
                    row["estimated_peak_live_runtime_tensor_memory_kb"]
                ),
                "tensor_count": int(float(row["tensor_count"])),
            }
        )

    tensors = [
        {
            "model": str(r["model"]),
            "index": int(r["index"]),
            "name": str(r["name"]),
            "role": str(r["role"]),
            "shape": str(r["shape"]),
            "dtype": str(r["dtype"]),
            "bytes": int(r["bytes"]),
        }
        for _, r in tensor_df.iterrows()
    ]

    return {
        "summary": summary_json,
        "models": models_rows,
        "tensor_details": tensors,
    }


@lru_cache(maxsize=1)
def load_deployment_compatibility() -> dict[str, Any]:
    """Load TinyML Experiment 2: software-based static deployment compatibility & operator analysis."""
    ensure_artifacts_extracted()
    compat_json = _load_json(DEPLOYMENT_DIR, "deployment_compatibility.json")
    ops_df = _load_csv(
        DEPLOYMENT_DIR,
        "operator_analysis.csv",
        ["model", "position", "operator", "input_types", "output_types", "note"],
    )

    operators = [
        {
            "model": str(r["model"]),
            "position": int(r["position"]),
            "operator": str(r["operator"]),
            "input_types": str(r["input_types"]),
            "output_types": str(r["output_types"]),
            "note": str(r["note"]),
        }
        for _, r in ops_df.iterrows()
    ]

    return {
        "analysis_type": compat_json.get(
            "analysis_type", "software-based static inspection; no hardware deployment"
        ),
        "tensorflow_version": compat_json.get("tensorflow_version", "unknown"),
        "models": compat_json.get("models", {}),
        "operators": operators,
    }


@lru_cache(maxsize=1)
def load_batch_benchmarking() -> dict[str, Any]:
    """Load TinyML Experiment 3: batch size sweep (1, 8, 16, 32, 64)."""
    ensure_artifacts_extracted()
    df = _load_csv(
        BENCHMARKING_DIR,
        "batch_size_results.csv",
        [
            "model",
            "batch_size",
            "total_time_per_pass_ms",
            "mean_latency_per_sample_ms",
            "median_latency_per_sample_ms",
            "std_latency_per_sample_ms",
            "median_batch_latency_ms",
            "p95_batch_latency_ms",
            "median_invoke_per_sample_ms",
            "round_median_min_ms",
            "round_median_max_ms",
            "throughput_sps",
            "estimated_peak_live_runtime_tensor_memory_kb",
        ],
    )

    rows = [
        {
            "model": str(r["model"]),
            "batch_size": int(r["batch_size"]),
            "total_time_per_pass_ms": float(r["total_time_per_pass_ms"]),
            "mean_latency_per_sample_ms": float(r["mean_latency_per_sample_ms"]),
            "median_latency_per_sample_ms": float(r["median_latency_per_sample_ms"]),
            "std_latency_per_sample_ms": float(r["std_latency_per_sample_ms"]),
            "median_batch_latency_ms": float(r["median_batch_latency_ms"]),
            "p95_batch_latency_ms": float(r["p95_batch_latency_ms"]),
            "median_invoke_per_sample_ms": float(r["median_invoke_per_sample_ms"]),
            "round_median_min_ms": float(r["round_median_min_ms"]),
            "round_median_max_ms": float(r["round_median_max_ms"]),
            "throughput_sps": float(r["throughput_sps"]),
            "estimated_peak_live_runtime_tensor_memory_kb": float(
                r["estimated_peak_live_runtime_tensor_memory_kb"]
            ),
        }
        for _, r in df.iterrows()
    ]

    batch_sizes = sorted({r["batch_size"] for r in rows})
    summary_by_model: dict[str, dict[str, Any]] = {}
    for p in PRECISION_ORDER:
        m_rows = [r for r in rows if r["model"] == p]
        b1 = next(r for r in m_rows if r["batch_size"] == 1)
        b_max = max(m_rows, key=lambda r: r["batch_size"])
        summary_by_model[p] = {
            "batch1_median_ms": b1["median_latency_per_sample_ms"],
            "batch_max_size": b_max["batch_size"],
            "batch_max_median_ms": b_max["median_latency_per_sample_ms"],
            "batch1_throughput_sps": b1["throughput_sps"],
            "best_throughput_sps": max(r["throughput_sps"] for r in m_rows),
            "throughput_gain_vs_batch1": (
                b_max["throughput_sps"] / b1["throughput_sps"]
                if b1["throughput_sps"] > 0
                else 0.0
            ),
        }

    return {
        "note": (
            "Measured on 1,024 official test windows on host CPU (1 thread). "
            "Latencies for batch_size > 1 are amortised per sample, not single-window response times."
        ),
        "batch_sizes": batch_sizes,
        "results": rows,
        "summary_by_model": summary_by_model,
    }


@lru_cache(maxsize=1)
def load_streaming_inference() -> dict[str, Any]:
    """Load TinyML Experiment 4: software streaming inference simulation results."""
    ensure_artifacts_extracted()
    sum_df = _load_csv(
        STREAMING_DIR,
        "streaming_summary.csv",
        [
            "model",
            "mean_ms",
            "median_ms",
            "p95_ms",
            "max_ms",
            "min_ms",
            "std_ms",
            "windows_per_second",
            "windows_over_period",
            "predictions_differing_from_batch_eval",
        ],
    )

    summary_rows = [
        {
            "model": str(r["model"]),
            "mean_ms": float(r["mean_ms"]),
            "median_ms": float(r["median_ms"]),
            "p95_ms": float(r["p95_ms"]),
            "max_ms": float(r["max_ms"]),
            "min_ms": float(r["min_ms"]),
            "std_ms": float(r["std_ms"]),
            "windows_per_second": float(r["windows_per_second"]),
            "windows_over_period": int(float(r["windows_over_period"])),
            "predictions_differing_from_batch_eval": int(
                float(r["predictions_differing_from_batch_eval"])
            ),
            "p95_to_median_ratio": float(r["p95_ms"]) / float(r["median_ms"]),
        }
        for _, r in sum_df.iterrows()
    ]

    # Sample pass-1 window sequence evenly for lightweight chart rendering (~295 points)
    trace_rows: list[dict[str, Any]] = []
    running_acc_trace: list[dict[str, Any]] = []
    transition_events: list[dict[str, Any]] = []
    sequence_preview: list[dict[str, Any]] = []
    stream_stats_extra: dict[str, Any] = {}

    stream_path = STREAMING_DIR / "streaming_results.csv"
    raw_stream = (
        _load_csv(
            STREAMING_DIR,
            "streaming_results.csv",
            ["model", "pass", "window", "latency_ms"],
        )
        if stream_path.exists()
        else None
    )

    pass1_pivot = None
    if raw_stream is not None:
        pass1 = raw_stream[raw_stream["pass"] == 1]
        pass1_pivot = (
            pass1.pivot(index="window", columns="model", values="latency_ms")
            .sort_index()
        )
        step = 10
        for win_idx in pass1_pivot.index[::step]:
            row = pass1_pivot.loc[win_idx]
            trace_rows.append(
                {
                    "window": int(win_idx),
                    **{p: round(float(row[p]), 6) for p in PRECISION_ORDER if p in row},
                }
            )

    # Pair pass-1 sequential timings with actual labels & sequential model predictions
    ds = load_test_dataset()
    if ds is not None:
        bundles = model_registry.get_bundles()
        preds_by_model = {
            p: predict_batch(bundles[p], ds.X_test).argmax(axis=1)
            for p in PRECISION_ORDER
        }
        y_true = ds.y_test
        n_total = len(y_true)

        actual_transitions = int(np.sum(y_true[1:] != y_true[:-1]))
        stream_stats_extra = {
            "actual_activity_transitions": actual_transitions,
            "predicted_transitions": {
                p: int(np.sum(preds_by_model[p][1:] != preds_by_model[p][:-1]))
                for p in PRECISION_ORDER
            },
        }

        cum_correct = {
            p: np.cumsum(preds_by_model[p] == y_true) for p in PRECISION_ORDER
        }
        indices_arr = np.arange(1, n_total + 1)

        # Sample running accuracy every 20 windows + final window
        sample_steps = list(range(19, n_total, 20))
        if sample_steps[-1] != n_total - 1:
            sample_steps.append(n_total - 1)
        for idx in sample_steps:
            running_acc_trace.append(
                {
                    "window": int(idx),
                    **{
                        p: round(float(cum_correct[p][idx] / indices_arr[idx] * 100.0), 3)
                        for p in PRECISION_ORDER
                    },
                }
            )

        # Activity transition points in official sequence (up to first 40 transitions)
        trans_indices = np.flatnonzero(y_true[1:] != y_true[:-1]) + 1
        for idx in trans_indices[:40]:
            lat_row = (
                pass1_pivot.loc[int(idx)]
                if pass1_pivot is not None and int(idx) in pass1_pivot.index
                else None
            )
            transition_events.append(
                {
                    "window": int(idx),
                    "from_activity": CLASS_NAMES[int(y_true[idx - 1])],
                    "to_activity": CLASS_NAMES[int(y_true[idx])],
                    "fp32_pred": CLASS_NAMES[int(preds_by_model["FP32"][idx])],
                    "fp16_pred": CLASS_NAMES[int(preds_by_model["FP16"][idx])],
                    "int8_pred": CLASS_NAMES[int(preds_by_model["INT8"][idx])],
                    "fp32_ms": round(float(lat_row["FP32"]), 5) if lat_row is not None else None,
                    "int8_ms": round(float(lat_row["INT8"]), 5) if lat_row is not None else None,
                }
            )

        # Compact sequential preview across windows 0..199 (includes multiple transitions)
        for idx in range(min(200, n_total)):
            lat_row = (
                pass1_pivot.loc[idx]
                if pass1_pivot is not None and idx in pass1_pivot.index
                else None
            )
            sequence_preview.append(
                {
                    "window": int(idx),
                    "actual": CLASS_NAMES[int(y_true[idx])],
                    "is_transition": bool(idx > 0 and y_true[idx] != y_true[idx - 1]),
                    "FP32": CLASS_NAMES[int(preds_by_model["FP32"][idx])],
                    "FP16": CLASS_NAMES[int(preds_by_model["FP16"][idx])],
                    "INT8": CLASS_NAMES[int(preds_by_model["INT8"][idx])],
                    "FP32_running_acc": round(float(cum_correct["FP32"][idx] / (idx + 1) * 100.0), 2),
                    "INT8_running_acc": round(float(cum_correct["INT8"][idx] / (idx + 1) * 100.0), 2),
                    "FP32_ms": round(float(lat_row["FP32"]), 5) if lat_row is not None else None,
                    "FP16_ms": round(float(lat_row["FP16"]), 5) if lat_row is not None else None,
                    "INT8_ms": round(float(lat_row["INT8"]), 5) if lat_row is not None else None,
                }
            )

    return {
        "simulation_type": "Software-only streaming simulation replaying 2,947 normalized UCI HAR test windows (batch=1); no physical sensors or MCU hardware.",
        "window_period_ms": 1280.0,
        "passes": 3,
        "windows_per_pass": 2947,
        "summary": summary_rows,
        "pass1_sampled_trace": trace_rows,
        "running_accuracy_trace": running_acc_trace,
        "transition_summary": stream_stats_extra,
        "transitions": transition_events,
        "sequence_preview": sequence_preview,
    }


@lru_cache(maxsize=1)
def load_evaluation_suite() -> dict[str, Any]:
    """Load all research evaluation CSV/JSON artifacts from evaluation/."""
    ensure_artifacts_extracted()

    per_class_df = _load_csv(
        EVALUATION_DIR,
        "per_class_metrics.csv",
        ["model", "class", "precision", "recall", "f1_score", "support"],
    )
    stat_df = _load_csv(
        EVALUATION_DIR,
        "statistical_comparison.csv",
        [
            "comparison",
            "n_test_samples",
            "agreement_pct",
            "predictions_changed",
            "only_fp32_correct",
            "only_quantized_correct",
            "discordant_pairs",
            "mcnemar_p_value",
            "significant_at_5pct",
            "interpretation",
        ],
    )
    noise_df = _load_csv(
        EVALUATION_DIR,
        "noise_robustness.csv",
        [
            "noise_level",
            "sigma",
            "model",
            "accuracy",
            "macro_precision",
            "macro_recall",
            "macro_f1",
        ],
    )
    pareto_df = _load_csv(
        EVALUATION_DIR,
        "pareto_analysis.csv",
        [
            "model",
            "accuracy_pct",
            "size_kb",
            "batch1_latency_ms",
            "pareto_size",
            "pareto_latency",
        ],
    )
    calib_df = _load_csv(
        EVALUATION_DIR,
        "calibration_analysis.csv",
        ["model", "bin_lo", "bin_hi", "bin_mid", "n", "mean_conf", "mean_acc", "ece_overall"],
    )
    conf_df = _load_csv(
        EVALUATION_DIR,
        "prediction_confidence.csv",
        ["model", "sample", "max_confidence", "correct"],
    )
    exp_summary_json = _load_json(EVALUATION_DIR, "experiment_summary.json")
    exp_table_df = _load_csv(
        EVALUATION_DIR,
        "experiment_summary_table.csv",
        ["Metric", *PRECISION_ORDER],
    )

    # Confusion matrices (raw counts + row-normalized %)
    confusion_matrices: dict[str, Any] = {}
    for p in PRECISION_ORDER:
        cm_df = pd.read_csv(EVALUATION_DIR / f"confusion_matrix_{p.lower()}.csv", index_col=0)
        counts = cm_df.loc[CLASS_NAMES, CLASS_NAMES].to_numpy(dtype=int).tolist()
        row_sums = np.maximum(np.sum(counts, axis=1, keepdims=True), 1)
        normalized = np.round(np.asarray(counts, dtype=float) / row_sums * 100.0, 2).tolist()
        confusion_matrices[p] = {
            "labels": CLASS_NAMES,
            "counts": counts,
            "normalized_pct": normalized,
        }

    # Per-class rows
    per_class_rows = [
        {
            "model": str(r["model"]),
            "class": str(r["class"]),
            "precision": float(r["precision"]),
            "recall": float(r["recall"]),
            "f1_score": float(r["f1_score"]),
            "support": int(r["support"]),
        }
        for _, r in per_class_df.iterrows()
    ]

    # Confidence summary & histogram bins (10 bins across 0..1)
    confidence_summary: list[dict[str, Any]] = []
    bin_edges = np.linspace(0.0, 1.0, 11)
    hist_bins: list[dict[str, Any]] = []
    for idx in range(10):
        lo, hi = float(bin_edges[idx]), float(bin_edges[idx + 1])
        bin_entry: dict[str, Any] = {"bin_label": f"{lo:.1f}–{hi:.1f}"}
        for p in PRECISION_ORDER:
            sub = conf_df[conf_df["model"] == p]
            vals = sub["max_confidence"].to_numpy()
            corr = sub["correct"].to_numpy(dtype=bool)
            if idx == 9:
                mask = (vals >= lo) & (vals <= hi)
            else:
                mask = (vals >= lo) & (vals < hi)
            bin_entry[f"{p}_correct"] = int(np.sum(mask & corr))
            bin_entry[f"{p}_wrong"] = int(np.sum(mask & ~corr))
            bin_entry[f"{p}_total"] = int(np.sum(mask))
        hist_bins.append(bin_entry)

    for p in PRECISION_ORDER:
        sub = conf_df[conf_df["model"] == p]
        corr_vals = sub[sub["correct"]]["max_confidence"].to_numpy()
        wrong_vals = sub[~sub["correct"]]["max_confidence"].to_numpy()
        all_vals = sub["max_confidence"].to_numpy()
        confidence_summary.append(
            {
                "model": p,
                "n_total": int(len(all_vals)),
                "n_correct": int(len(corr_vals)),
                "n_wrong": int(len(wrong_vals)),
                "mean_all": float(np.mean(all_vals)),
                "median_all": float(np.median(all_vals)),
                "mean_correct": float(np.mean(corr_vals)) if len(corr_vals) else None,
                "mean_wrong": float(np.mean(wrong_vals)) if len(wrong_vals) else None,
                "pct_ge_90_correct": float(np.mean(corr_vals >= 0.9) * 100.0) if len(corr_vals) else None,
                "pct_ge_90_wrong": float(np.mean(wrong_vals >= 0.9) * 100.0) if len(wrong_vals) else None,
            }
        )

    # Calibration curve & ECE
    calibration_ece: dict[str, float] = {}
    calibration_bins: list[dict[str, Any]] = []
    for _, r in calib_df.iterrows():
        m = str(r["model"])
        calibration_ece[m] = float(r["ece_overall"])
        calibration_bins.append(
            {
                "model": m,
                "bin_lo": float(r["bin_lo"]),
                "bin_hi": float(r["bin_hi"]),
                "bin_mid": float(r["bin_mid"]),
                "n": int(r["n"]),
                "mean_conf": _clean_value(r["mean_conf"]),
                "mean_acc": _clean_value(r["mean_acc"]),
            }
        )

    statistical_rows = [
        {
            "comparison": str(r["comparison"]),
            "n_test_samples": int(r["n_test_samples"]),
            "agreement_pct": float(r["agreement_pct"]),
            "predictions_changed": int(r["predictions_changed"]),
            "only_fp32_correct": int(r["only_fp32_correct"]),
            "only_quantized_correct": int(r["only_quantized_correct"]),
            "discordant_pairs": int(r["discordant_pairs"]),
            "mcnemar_p_value": float(r["mcnemar_p_value"]),
            "significant_at_5pct": bool(r["significant_at_5pct"]),
            "interpretation": str(r["interpretation"]),
        }
        for _, r in stat_df.iterrows()
    ]

    noise_rows = [
        {
            "noise_level": str(r["noise_level"]),
            "sigma": float(r["sigma"]),
            "model": str(r["model"]),
            "accuracy_pct": float(r["accuracy"]) * 100.0,
            "macro_precision_pct": float(r["macro_precision"]) * 100.0,
            "macro_recall_pct": float(r["macro_recall"]) * 100.0,
            "macro_f1_pct": float(r["macro_f1"]) * 100.0,
        }
        for _, r in noise_df.iterrows()
    ]

    pareto_rows = [
        {
            "model": str(r["model"]),
            "accuracy_pct": float(r["accuracy_pct"]),
            "size_kb": float(r["size_kb"]),
            "batch1_latency_ms": float(r["batch1_latency_ms"]),
            "pareto_size": bool(r["pareto_size"]),
            "pareto_latency": bool(r["pareto_latency"]),
        }
        for _, r in pareto_df.iterrows()
    ]

    summary_table_rows = [
        {"metric": str(r["Metric"]), **{p: str(r[p]) for p in PRECISION_ORDER}}
        for _, r in exp_table_df.iterrows()
    ]

    return {
        "per_class_metrics": per_class_rows,
        "confusion_matrices": confusion_matrices,
        "confidence_summary": confidence_summary,
        "confidence_histogram": hist_bins,
        "calibration_ece": calibration_ece,
        "calibration_bins": calibration_bins,
        "statistical_comparison": statistical_rows,
        "noise_robustness": noise_rows,
        "pareto_analysis": pareto_rows,
        "experiment_summary_table": summary_table_rows,
        "experiment_summary": exp_summary_json,
    }
