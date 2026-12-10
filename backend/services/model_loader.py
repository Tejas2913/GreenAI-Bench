"""TensorFlow Lite model loading, validation, and cached interpreter management."""

from __future__ import annotations

import os
import warnings
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
warnings.filterwarnings("ignore", message=".*tf.lite.Interpreter is deprecated.*")

import numpy as np

from .config import (
    ARTIFACTS_DIR,
    MODEL_FILENAMES,
    MODELS_DIR,
    NUM_CLASSES,
    NUM_FEATURES,
    PRECISION_DESCRIPTIONS,
    PRECISION_ORDER,
    ZIP_ARCHIVE_PATH,
)


class ArtifactError(RuntimeError):
    """Raised when required artifacts or archive files are missing or invalid."""


class ModelLoadError(RuntimeError):
    """Raised when a TensorFlow Lite model fails to load or validate."""


@dataclass(frozen=True)
class ModelBundle:
    """Loaded TFLite interpreter paired with validated tensor specifications."""

    precision: str
    path: Path
    interpreter: Any
    input_detail: dict[str, Any]
    output_detail: dict[str, Any]
    size_bytes: int

    @property
    def size_kb(self) -> float:
        return self.size_bytes / 1024.0

    @property
    def size_mb(self) -> float:
        return self.size_bytes / (1024.0 ** 2)

    @property
    def input_dtype_name(self) -> str:
        return np.dtype(self.input_detail["dtype"]).name

    @property
    def output_dtype_name(self) -> str:
        return np.dtype(self.output_detail["dtype"]).name

    @property
    def input_quantization(self) -> tuple[float, int]:
        scale, zp = self.input_detail.get("quantization", (0.0, 0))
        return float(scale), int(zp)

    @property
    def output_quantization(self) -> tuple[float, int]:
        scale, zp = self.output_detail.get("quantization", (0.0, 0))
        return float(scale), int(zp)

    def to_metadata_dict(self) -> dict[str, Any]:
        in_scale, in_zp = self.input_quantization
        out_scale, out_zp = self.output_quantization
        return {
            "precision": self.precision,
            "filename": self.path.name,
            "description": PRECISION_DESCRIPTIONS[self.precision],
            "size_bytes": self.size_bytes,
            "size_kb": round(self.size_kb, 4),
            "size_mb": round(self.size_mb, 6),
            "input_shape": [int(d) for d in self.input_detail["shape"]],
            "output_shape": [int(d) for d in self.output_detail["shape"]],
            "input_dtype": self.input_dtype_name,
            "output_dtype": self.output_dtype_name,
            "input_quantization": {"scale": in_scale, "zero_point": in_zp},
            "output_quantization": {"scale": out_scale, "zero_point": out_zp},
        }


def ensure_artifacts_extracted() -> Path:
    """Ensure backend/artifacts is populated from greenai_bench_artifacts.zip if needed."""
    marker = ARTIFACTS_DIR / "results" / "final_comparison.csv"
    models_ok = all((MODELS_DIR / MODEL_FILENAMES[p]).exists() for p in PRECISION_ORDER)
    if marker.exists() and models_ok:
        return ARTIFACTS_DIR

    if not ZIP_ARCHIVE_PATH.exists():
        raise ArtifactError(
            f"Backend artifacts are missing and archive '{ZIP_ARCHIVE_PATH.name}' was not found."
        )
    if not zipfile.is_zipfile(ZIP_ARCHIVE_PATH):
        raise ArtifactError(f"Archive '{ZIP_ARCHIVE_PATH.name}' is not a valid ZIP file.")

    try:
        ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(ZIP_ARCHIVE_PATH, "r") as archive:
            archive.extractall(ARTIFACTS_DIR)
    except zipfile.BadZipFile as exc:
        raise ArtifactError(f"Corrupted ZIP archive '{ZIP_ARCHIVE_PATH.name}': {exc}") from exc
    except OSError as exc:
        raise ArtifactError(f"Filesystem error extracting '{ZIP_ARCHIVE_PATH.name}': {exc}") from exc

    return ARTIFACTS_DIR


def _import_tflite_interpreter():
    try:
        import tensorflow as tf

        return tf.lite.Interpreter
    except Exception as exc:
        try:
            from ai_edge_litert.interpreter import Interpreter

            return Interpreter
        except Exception:
            raise ModelLoadError(
                f"Unable to import TensorFlow Lite Interpreter: {exc}"
            ) from exc


def create_interpreter(model_path: Path, num_threads: int = 1) -> Any:
    """Create and allocate a TensorFlow Lite interpreter for a single model file."""
    if not model_path.exists():
        raise ModelLoadError(f"Model file not found: {model_path}")
    if model_path.stat().st_size == 0:
        raise ModelLoadError(f"Model file is empty: {model_path}")

    interpreter_cls = _import_tflite_interpreter()
    try:
        interpreter = interpreter_cls(model_path=str(model_path), num_threads=num_threads)
        interpreter.allocate_tensors()
    except Exception as exc:
        raise ModelLoadError(f"Failed to initialize '{model_path.name}': {exc}") from exc
    return interpreter


def _validate_bundle(precision: str, model_path: Path, interpreter: Any) -> ModelBundle:
    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()
    if not input_details or not output_details:
        raise ModelLoadError(f"Model '{model_path.name}' missing input/output tensor metadata.")

    inp = input_details[0]
    out = output_details[0]
    in_shape = tuple(int(dim) for dim in inp["shape"])
    out_shape = tuple(int(dim) for dim in out["shape"])

    if len(in_shape) != 2 or in_shape[1] != NUM_FEATURES:
        raise ModelLoadError(
            f"{precision} model expects input shape (?, {NUM_FEATURES}), got {in_shape}."
        )
    if len(out_shape) != 2 or out_shape[1] != NUM_CLASSES:
        raise ModelLoadError(
            f"{precision} model expects output shape (?, {NUM_CLASSES}), got {out_shape}."
        )

    return ModelBundle(
        precision=precision,
        path=model_path,
        interpreter=interpreter,
        input_detail=inp,
        output_detail=out,
        size_bytes=model_path.stat().st_size,
    )


class ModelRegistry:
    """Singleton-style registry that loads TFLite interpreters once at startup."""

    def __init__(self) -> None:
        self._bundles: dict[str, ModelBundle] = {}

    def initialize(self) -> dict[str, ModelBundle]:
        if self._bundles:
            return self._bundles
        ensure_artifacts_extracted()
        loaded: dict[str, ModelBundle] = {}
        for precision in PRECISION_ORDER:
            path = MODELS_DIR / MODEL_FILENAMES[precision]
            interp = create_interpreter(path, num_threads=1)
            loaded[precision] = _validate_bundle(precision, path, interp)
        self._bundles = loaded
        return self._bundles

    def get_bundles(self) -> dict[str, ModelBundle]:
        if not self._bundles:
            return self.initialize()
        return self._bundles

    def get(self, precision: str) -> ModelBundle:
        key = precision.upper().strip()
        bundles = self.get_bundles()
        if key not in bundles:
            raise ModelLoadError(
                f"Unsupported precision '{precision}'. Expected one of {PRECISION_ORDER}."
            )
        return bundles[key]


model_registry = ModelRegistry()
