"""Run C++ TFLite Micro validation & host benchmark against Python INT8 TFLite and export JSON report."""

from __future__ import annotations

import json
import os
import platform
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support

TFLM_HOST_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = TFLM_HOST_DIR.parent
BACKEND_DIR = REPO_ROOT / "backend"
EXE_PATH = TFLM_HOST_DIR / "build" / ("tflm_har_runner.exe" if sys.platform == "win32" else "tflm_har_runner")
REPORT_DIR = BACKEND_DIR / "artifacts" / "tflm_deployment"
REPORT_PATH = REPORT_DIR / "tflm_deployment_report.json"

sys.path.insert(0, str(BACKEND_DIR))
from services.config import CLASS_NAMES  # noqa: E402
from services.dataset_service import load_test_dataset  # noqa: E402
from services.inference import predict_batch  # noqa: E402
from services.model_loader import model_registry  # noqa: E402


def _run_exe(args: list[str]) -> dict[str, Any]:
    if not EXE_PATH.exists():
        raise FileNotFoundError(f"TFLM host executable not found: {EXE_PATH}")
    proc = subprocess.run(
        [str(EXE_PATH), *args],
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"tflm_har_runner failed ({proc.returncode}): {proc.stdout}\n{proc.stderr}")
    return json.loads(proc.stdout.strip().splitlines()[-1])


def generate_tflm_report() -> Path:
    ds = load_test_dataset()
    if ds is None:
        raise RuntimeError("har_test_samples.npz is required for TFLM validation.")

    info = _run_exe(["--mode", "info"])
    assert info.get("ok") is True

    # Run Python INT8 TFLite baseline on identical normalized test samples
    bundles = model_registry.initialize()
    py_int8_bundle = bundles["INT8"]
    t_py0 = time.perf_counter()
    py_probs = predict_batch(py_int8_bundle, ds.X_test)
    t_py1 = time.perf_counter()
    py_preds = py_probs.argmax(axis=1)

    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_path = Path(tmp_dir)
        feat_bin = tmp_path / "x_test_f32.bin"
        out_jsonl = tmp_path / "tflm_preds.jsonl"

        # Ensure contiguous little-endian float32 (2947, 561)
        x_f32 = np.ascontiguousarray(ds.X_test, dtype=np.float32)
        feat_bin.write_bytes(x_f32.tobytes())

        n_samples = int(x_f32.shape[0])
        val_summary = _run_exe(
            [
                "--mode",
                "validate-bin",
                "--input-bin",
                str(feat_bin),
                "--count",
                str(n_samples),
                "--output-jsonl",
                str(out_jsonl),
            ]
        )
        assert val_summary.get("ok") is True and val_summary["succeeded"] == n_samples

        tflm_preds = np.zeros(n_samples, dtype=np.int32)
        tflm_scores = np.zeros((n_samples, len(CLASS_NAMES)), dtype=np.float32)
        tflm_raw_int8 = np.zeros((n_samples, len(CLASS_NAMES)), dtype=np.int32)
        with out_jsonl.open("r", encoding="utf-8") as f:
            for line in f:
                row = json.loads(line)
                idx = int(row["sample_id"])
                tflm_preds[idx] = int(row["predicted_index"])
                tflm_scores[idx] = np.asarray(row["scores"], dtype=np.float32)
                tflm_raw_int8[idx] = np.asarray(row["raw_int8"], dtype=np.int32)

        bench = _run_exe(
            [
                "--mode",
                "benchmark",
                "--warmup",
                "100",
                "--iterations",
                str(n_samples),
                "--input-bin",
                str(feat_bin),
                "--count",
                str(n_samples),
            ]
        )
        assert bench.get("ok") is True

    agree_mask = py_preds == tflm_preds
    agree_count = int(np.sum(agree_mask))
    mismatch_indices = np.flatnonzero(~agree_mask).tolist()

    max_score_diff = float(np.max(np.abs(py_probs - tflm_scores)))
    mean_score_diff = float(np.mean(np.abs(py_probs - tflm_scores)))

    tflm_acc = float(accuracy_score(ds.y_test, tflm_preds) * 100.0)
    py_acc = float(accuracy_score(ds.y_test, py_preds) * 100.0)
    prec, rec, f1, _ = precision_recall_fscore_support(
        ds.y_test, tflm_preds, average="macro", zero_division=0
    )
    cm = confusion_matrix(ds.y_test, tflm_preds, labels=list(range(len(CLASS_NAMES))))

    mismatches = []
    for idx in mismatch_indices[:50]:
        mismatches.append(
            {
                "sample_id": int(idx),
                "true_label": CLASS_NAMES[int(ds.y_test[idx])],
                "python_int8_label": CLASS_NAMES[int(py_preds[idx])],
                "tflm_label": CLASS_NAMES[int(tflm_preds[idx])],
                "python_confidence": round(float(np.max(py_probs[idx])), 6),
                "tflm_confidence": round(float(np.max(tflm_scores[idx])), 6),
                "max_score_diff": round(float(np.max(np.abs(py_probs[idx] - tflm_scores[idx]))), 6),
            }
        )

    report = {
        "simulation_type": "Host-based TensorFlow Lite Micro C++ deployment simulation (no physical ESP32 hardware)",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "runtime": {
            "name": info["runtime"],
            "repository": info["tflm_repository"],
            "pinned_commit": info["tflm_pinned_commit"],
            "schema_version": info["schema_version"],
            "compiler": info["compiler"],
        },
        "build_environment": {
            "os": f"{platform.system()} {platform.release()}",
            "machine": platform.machine(),
            "compiler": info["compiler"],
            "build_system": "CMake + Ninja (-O2 -std=c++17 -fno-rtti -fno-exceptions)",
            "cpu_count": os.cpu_count(),
        },
        "model_specifications": {
            "model_filename": info["model_filename"],
            "model_sha256": info["model_sha256"],
            "model_binary_bytes": info["model_binary_bytes"],
            "model_binary_kb": round(info["model_binary_bytes"] / 1024.0, 4),
            "class_names": CLASS_NAMES,
            "num_features": 561,
            "input_tensor": info["input_tensor"],
            "output_tensor": info["output_tensor"],
        },
        "operator_compatibility": {
            "op_resolver": info["op_resolver"],
            "subgraph_operators": info["subgraph_operators"],
            "operator_count": len(info["subgraph_operators"]),
            "all_ops_supported": info["all_ops_supported"],
            "allocate_tensors_status": info["allocate_tensors_status"],
        },
        "memory_measurements": {
            "scope_note": "Host-measured TFLite Micro tensor arena allocation bytes; not physical ESP32 SRAM.",
            **info["memory"],
        },
        "benchmark_statistics": {
            "scope_note": "Measured on local host CPU using C++ std::chrono::steady_clock with official UCI HAR test windows; not ESP32 microcontroller speed or energy.",
            "init_ms": bench["init_ms"],
            "alloc_ms": bench["alloc_ms"],
            "warmup_runs": bench["warmup_runs"],
            "iterations": bench["iterations"],
            "successful_inferences": bench["successful_inferences"],
            "failed_inferences": bench["failed_inferences"],
            "end_to_end_latency_ms": bench["end_to_end_latency_ms"],
            "invoke_only_latency_ms": bench["invoke_only_latency_ms"],
        },
        "validation": {
            "samples_evaluated": n_samples,
            "python_int8_accuracy_pct": round(py_acc, 6),
            "tflm_int8_accuracy_pct": round(tflm_acc, 6),
            "tflm_macro_precision_pct": round(float(prec) * 100.0, 6),
            "tflm_macro_recall_pct": round(float(rec) * 100.0, 6),
            "tflm_macro_f1_pct": round(float(f1) * 100.0, 6),
            "prediction_agreement_count": agree_count,
            "prediction_agreement_pct": round(100.0 * agree_count / n_samples, 6),
            "mismatch_count": len(mismatch_indices),
            "mismatches": mismatches,
            "max_output_score_diff": round(max_score_diff, 8),
            "mean_output_score_diff": round(mean_score_diff, 8),
            "python_batch_eval_seconds": round(t_py1 - t_py0, 4),
            "confusion_matrix": {
                "labels": CLASS_NAMES,
                "counts": cm.tolist(),
            },
        },
        "limitations": [
            "This is a host-based TensorFlow Lite Micro deployment simulation.",
            "No physical ESP32 deployment, live sensor acquisition, MCU RAM measurement or hardware power measurement was performed.",
            "Host CPU latency and memory figures do not equal ESP32 Xtensa LX6/LX7 or RISC-V microcontroller timing or total firmware binary size.",
            "The 561 engineered UCI HAR features are pre-extracted and pre-standardized; sensor sampling and feature computation are outside model inference.",
        ],
    }

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved TFLM deployment report -> {REPORT_PATH}")
    print(
        f"Validation: {n_samples} samples | Py INT8 acc={py_acc:.4f}% | TFLM acc={tflm_acc:.4f}% | "
        f"Agreement={agree_count}/{n_samples} ({100.0 * agree_count / n_samples:.4f}%) | "
        f"Max score diff={max_score_diff:.8f}"
    )
    print(
        f"Arena: configured={info['memory']['configured_arena_bytes']} B | "
        f"actual_used={info['memory']['actual_arena_used_bytes']} B | "
        f"head={info['memory'].get('head_non_persistent_bytes')} B | "
        f"tail={info['memory'].get('tail_persistent_bytes')} B"
    )
    print(
        f"Host Benchmark ({bench['iterations']} iters): "
        f"e2e mean={bench['end_to_end_latency_ms']['mean']:.4f} ms, "
        f"median={bench['end_to_end_latency_ms']['median']:.4f} ms, "
        f"min={bench['end_to_end_latency_ms']['min']:.4f} ms, "
        f"max={bench['end_to_end_latency_ms']['max']:.4f} ms, "
        f"std={bench['end_to_end_latency_ms']['std']:.4f} ms"
    )
    return REPORT_PATH


if __name__ == "__main__":
    generate_tflm_report()
