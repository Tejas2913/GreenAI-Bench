"""TensorFlow Lite inference engine with quantization-aware I/O handling."""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass
from typing import Any

import numpy as np

from .config import CLASS_NAMES, NUM_CLASSES, NUM_FEATURES, PRECISION_ORDER
from .model_loader import ModelBundle, create_interpreter


class InferenceError(RuntimeError):
    """Raised when TFLite inference fails or receives invalid dimensions."""


_INTERPRETER_LOCKS = {p: threading.Lock() for p in PRECISION_ORDER}


@dataclass(frozen=True)
class PredictionResult:
    precision: str
    predicted_index: int
    predicted_label: str
    confidence: float
    probabilities: list[float]
    probabilities_map: dict[str, float]
    raw_probability_sum: float
    end_to_end_ms: float
    invoke_only_ms: float
    input_dtype: str
    output_dtype: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "precision": self.precision,
            "predicted_index": self.predicted_index,
            "predicted_label": self.predicted_label,
            "confidence": round(self.confidence, 6),
            "probabilities": [round(p, 6) for p in self.probabilities],
            "probabilities_by_class": {
                k: round(v, 6) for k, v in self.probabilities_map.items()
            },
            "raw_probability_sum": round(self.raw_probability_sum, 6),
            "end_to_end_ms": round(self.end_to_end_ms, 5),
            "invoke_only_ms": round(self.invoke_only_ms, 5),
            "input_dtype": self.input_dtype,
            "output_dtype": self.output_dtype,
        }


def quantize_input(x: np.ndarray, input_detail: dict[str, Any]) -> np.ndarray:
    """Convert float32 inputs to the model's expected dtype (quantizing int8 via scale & zero_point)."""
    dtype = input_detail["dtype"]
    if not np.issubdtype(dtype, np.integer):
        return x.astype(dtype)

    scale, zero_point = input_detail["quantization"]
    if scale == 0:
        raise InferenceError("Quantized input tensor has invalid scale=0.")
    limits = np.iinfo(dtype)
    q = np.round(x / scale) + zero_point
    return np.clip(q, limits.min, limits.max).astype(dtype)


def dequantize_output(q: np.ndarray, output_detail: dict[str, Any]) -> np.ndarray:
    """Convert model output tensor to float32 probabilities (dequantizing int8 when required)."""
    dtype = output_detail["dtype"]
    if not np.issubdtype(dtype, np.integer):
        return q.astype(np.float32)

    scale, zero_point = output_detail["quantization"]
    return (q.astype(np.float32) - zero_point) * scale


def _validate_single(x: np.ndarray) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    if arr.shape != (1, NUM_FEATURES):
        raise InferenceError(
            f"Single-sample inference requires shape (1, {NUM_FEATURES}), got {arr.shape}."
        )
    if not np.all(np.isfinite(arr)):
        raise InferenceError("Input sample contains NaN or infinite values.")
    return arr


def predict_single(bundle: ModelBundle, x_standardized: np.ndarray) -> PredictionResult:
    """Run thread-safe single-sample inference using a cached TFLite interpreter."""
    sample = _validate_single(x_standardized)
    inp = bundle.input_detail
    out = bundle.output_detail
    lock = _INTERPRETER_LOCKS[bundle.precision]

    with lock:
        try:
            t0 = time.perf_counter_ns()
            tensor_in = quantize_input(sample, inp)
            bundle.interpreter.set_tensor(inp["index"], tensor_in)
            t1 = time.perf_counter_ns()
            bundle.interpreter.invoke()
            t2 = time.perf_counter_ns()
            raw_out = bundle.interpreter.get_tensor(out["index"])
            probs_2d = dequantize_output(raw_out, out)
            t3 = time.perf_counter_ns()
        except InferenceError:
            raise
        except Exception as exc:
            raise InferenceError(
                f"TFLite inference failed for {bundle.precision}: {exc}"
            ) from exc

    if probs_2d.shape != (1, NUM_CLASSES):
        raise InferenceError(
            f"{bundle.precision} returned unexpected shape {probs_2d.shape}."
        )

    probs = probs_2d[0].astype(np.float32)
    pred_idx = int(np.argmax(probs))
    probs_list = [float(v) for v in probs.tolist()]
    return PredictionResult(
        precision=bundle.precision,
        predicted_index=pred_idx,
        predicted_label=CLASS_NAMES[pred_idx],
        confidence=float(probs[pred_idx]),
        probabilities=probs_list,
        probabilities_map={CLASS_NAMES[i]: probs_list[i] for i in range(NUM_CLASSES)},
        raw_probability_sum=float(np.sum(probs)),
        end_to_end_ms=(t3 - t0) / 1e6,
        invoke_only_ms=(t2 - t1) / 1e6,
        input_dtype=bundle.input_dtype_name,
        output_dtype=bundle.output_dtype_name,
    )


def predict_compare(
    bundles: dict[str, ModelBundle],
    x_standardized: np.ndarray,
) -> dict[str, Any]:
    """Pass identical preprocessed features through FP32, FP16, and INT8."""
    sample = _validate_single(x_standardized)
    results = {p: predict_single(bundles[p], sample) for p in PRECISION_ORDER}
    labels = [results[p].predicted_label for p in PRECISION_ORDER]
    unique_labels = list(dict.fromkeys(labels))

    fp32_probs = np.array(results["FP32"].probabilities, dtype=np.float32)
    fp16_probs = np.array(results["FP16"].probabilities, dtype=np.float32)
    int8_probs = np.array(results["INT8"].probabilities, dtype=np.float32)

    fp16_diff = (fp16_probs - fp32_probs).tolist()
    int8_diff = (int8_probs - fp32_probs).tolist()

    return {
        "results": {p: results[p].to_dict() for p in PRECISION_ORDER},
        "all_agree": len(unique_labels) == 1,
        "agreed_label": unique_labels[0] if len(unique_labels) == 1 else None,
        "unique_labels": unique_labels,
        "max_prob_diff_fp16": round(float(np.max(np.abs(fp16_probs - fp32_probs))), 6),
        "max_prob_diff_int8": round(float(np.max(np.abs(int8_probs - fp32_probs))), 6),
        "probability_deltas_vs_fp32": {
            "FP16": {CLASS_NAMES[i]: round(float(fp16_diff[i]), 6) for i in range(NUM_CLASSES)},
            "INT8": {CLASS_NAMES[i]: round(float(int8_diff[i]), 6) for i in range(NUM_CLASSES)},
        },
    }


def predict_batch(bundle: ModelBundle, X_standardized: np.ndarray) -> np.ndarray:
    """Score multiple rows without mutating the cached single-sample interpreter."""
    arr = np.asarray(X_standardized, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[1] != NUM_FEATURES:
        raise InferenceError(
            f"Batch inference requires shape (N, {NUM_FEATURES}), got {arr.shape}."
        )
    if len(arr) == 0:
        raise InferenceError("Cannot score 0 rows.")
    if len(arr) == 1:
        return np.array(predict_single(bundle, arr).probabilities, dtype=np.float32).reshape(1, -1)

    batch_interp = create_interpreter(bundle.path, num_threads=1)
    input_index = batch_interp.get_input_details()[0]["index"]
    outputs = []
    current_size = None
    chunk_size = 128

    try:
        for start in range(0, len(arr), chunk_size):
            chunk = arr[start : start + chunk_size]
            if len(chunk) != current_size:
                batch_interp.resize_tensor_input(input_index, [len(chunk), NUM_FEATURES])
                batch_interp.allocate_tensors()
                current_size = len(chunk)
            inp = batch_interp.get_input_details()[0]
            out = batch_interp.get_output_details()[0]
            batch_interp.set_tensor(inp["index"], quantize_input(chunk, inp))
            batch_interp.invoke()
            outputs.append(dequantize_output(batch_interp.get_tensor(out["index"]), out))
    except Exception as exc:
        raise InferenceError(f"Batch inference failed for {bundle.precision}: {exc}") from exc

    return np.concatenate(outputs, axis=0)
