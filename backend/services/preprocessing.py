"""Preprocessing, saved normalization statistics loader, and CSV validation."""

from __future__ import annotations

import io
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import pandas as pd

from .config import MODELS_DIR, NUM_FEATURES
from .model_loader import ensure_artifacts_extracted

OPTIONAL_METADATA_COLUMNS = {
    "activity",
    "label",
    "target",
    "y",
    "class",
    "class_name",
    "subject",
    "sample_id",
    "id",
    "index",
}


class PreprocessingError(ValueError):
    """Raised when normalization stats, feature vectors, or CSV uploads are invalid."""


@dataclass(frozen=True)
class NormalizationStats:
    """Saved training-set mean and standard deviation (fit subset only)."""

    mean: np.ndarray
    std: np.ndarray


@dataclass(frozen=True)
class ParsedCSVPayload:
    """Validated feature matrix extracted from an uploaded CSV."""

    features: np.ndarray
    feature_columns: list[str]
    metadata: list[dict[str, str]] | None
    likely_standardized: bool
    range_summary: dict[str, float]


@lru_cache(maxsize=1)
def load_normalization_stats() -> NormalizationStats:
    """Load and validate normalization_stats.npz from model artifacts."""
    ensure_artifacts_extracted()
    stats_path = MODELS_DIR / "normalization_stats.npz"
    if not stats_path.exists():
        raise PreprocessingError(f"Normalization statistics file not found: {stats_path}")

    try:
        with np.load(stats_path, allow_pickle=False) as data:
            if "mean" not in data.files or "std" not in data.files:
                raise PreprocessingError(
                    f"'{stats_path.name}' must contain 'mean' and 'std'; found {data.files}."
                )
            mean = np.asarray(data["mean"], dtype=np.float32)
            std = np.asarray(data["std"], dtype=np.float32)
    except PreprocessingError:
        raise
    except Exception as exc:
        raise PreprocessingError(f"Failed to read '{stats_path.name}': {exc}") from exc

    if mean.shape != (NUM_FEATURES,) or std.shape != (NUM_FEATURES,):
        raise PreprocessingError(
            f"Invalid normalization stats shape: mean={mean.shape}, std={std.shape}."
        )
    if not (np.all(np.isfinite(mean)) and np.all(np.isfinite(std))):
        raise PreprocessingError("Normalization statistics contain NaN or Inf values.")

    safe_std = std.copy()
    safe_std[safe_std < 1e-8] = 1.0
    return NormalizationStats(mean=mean, std=safe_std)


def detect_normalization_state(features: np.ndarray) -> tuple[bool, dict[str, float]]:
    """Heuristically detect whether features are already standardized or raw UCI HAR [-1, 1]."""
    arr = np.asarray(features, dtype=np.float32)
    f_min = float(np.min(arr))
    f_max = float(np.max(arr))
    f_mean = float(np.mean(arr))
    f_std = float(np.std(arr))
    outside_unit = float(np.mean((arr < -1.02) | (arr > 1.02)))
    likely_standardized = outside_unit > 0.01 or f_min < -1.05 or f_max > 1.05
    return likely_standardized, {
        "min": round(f_min, 4),
        "max": round(f_max, 4),
        "mean": round(f_mean, 4),
        "std": round(f_std, 4),
        "pct_outside_unit_range": round(outside_unit * 100.0, 2),
    }


def preprocess_features(
    features: np.ndarray | list[float] | list[list[float]],
    stats: NormalizationStats,
    already_standardized: bool = False,
) -> np.ndarray:
    """Validate shape (N, 561), check finiteness, and normalize only when raw."""
    arr = np.asarray(features, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    if arr.ndim != 2 or arr.shape[1] != NUM_FEATURES:
        raise PreprocessingError(
            f"Expected input with {NUM_FEATURES} features per row, got shape {arr.shape}."
        )
    if arr.shape[0] == 0:
        raise PreprocessingError("Input feature matrix contains 0 rows.")
    if not np.all(np.isfinite(arr)):
        raise PreprocessingError("Input features contain NaN or infinite values.")

    if already_standardized:
        return arr.astype(np.float32, copy=False)

    return ((arr - stats.mean) / stats.std).astype(np.float32)


def parse_uploaded_csv_bytes(raw_bytes: bytes) -> ParsedCSVPayload:
    """Parse and strictly validate a 561-feature CSV file upload."""
    if not raw_bytes:
        raise PreprocessingError("Uploaded CSV file is empty.")

    try:
        df = pd.read_csv(io.BytesIO(raw_bytes))
    except Exception as exc:
        raise PreprocessingError(f"Could not parse CSV file: {exc}") from exc

    if df.empty:
        raise PreprocessingError("Uploaded CSV file contains no data rows.")

    lower_map = {str(col).strip().lower(): col for col in df.columns}
    meta_cols = [
        orig_col
        for lower_name, orig_col in lower_map.items()
        if lower_name in OPTIONAL_METADATA_COLUMNS
    ]

    if df.shape[1] == NUM_FEATURES:
        feature_df = df.copy()
        meta_records = None
    elif meta_cols and (df.shape[1] - len(meta_cols)) == NUM_FEATURES:
        meta_df = df[meta_cols].astype(str)
        meta_records = meta_df.to_dict(orient="records")
        feature_df = df.drop(columns=meta_cols).copy()
    else:
        raise PreprocessingError(
            f"Expected {NUM_FEATURES} numeric feature columns (optionally plus recognized metadata "
            f"columns such as 'activity' or 'label'), but received {df.shape[1]} columns."
        )

    numeric_df = feature_df.apply(pd.to_numeric, errors="coerce")
    bad_cols = [str(col) for col in numeric_df.columns if numeric_df[col].isna().any()]
    if bad_cols:
        sample_bad = ", ".join(bad_cols[:5])
        raise PreprocessingError(
            f"Non-numeric, blank, or NaN entries found in {len(bad_cols)} feature column(s), "
            f"including: {sample_bad}."
        )

    features = numeric_df.to_numpy(dtype=np.float32)
    if not np.all(np.isfinite(features)):
        raise PreprocessingError("Uploaded CSV contains infinite (+/-inf) feature values.")

    likely_std, summary = detect_normalization_state(features)
    return ParsedCSVPayload(
        features=features,
        feature_columns=[str(c) for c in feature_df.columns],
        metadata=meta_records,
        likely_standardized=likely_std,
        range_summary=summary,
    )
