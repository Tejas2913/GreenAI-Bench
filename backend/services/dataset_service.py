"""Official UCI HAR test dataset loading from finalized har_test_samples.npz and SSL-verified fallback."""

from __future__ import annotations

import io
import time
import zipfile
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import certifi
import numpy as np
import pandas as pd
import requests
from requests.exceptions import RequestException, SSLError

from .config import (
    ARTIFACTS_DIR,
    CLASS_NAMES,
    DATA_DIR,
    NUM_CLASSES,
    NUM_FEATURES,
    RAW_UCI_DIR,
    TEST_SAMPLES_NPZ,
    UCI_HAR_MIRRORS,
)
from .preprocessing import load_normalization_stats, preprocess_features


class DatasetError(RuntimeError):
    """Raised when official test dataset download, validation, or loading fails."""


@dataclass(frozen=True)
class TestDatasetArtifact:
    """Processed official UCI HAR test split loaded from har_test_samples.npz."""

    X_test: np.ndarray  # shape (2947, 561), float32, ALREADY normalized
    y_test: np.ndarray  # shape (2947,), int32 in 0..5
    subjects: np.ndarray | None
    class_names: list[str]
    feature_names: list[str]
    already_standardized: bool


def _find_uci_har_root(base_dir: Path) -> Path | None:
    if not base_dir.exists():
        return None
    for match in base_dir.rglob("X_test.txt"):
        if "__MACOSX" not in match.parts:
            return match.parent.parent
    return None


def _extract_nested_zip(zip_path: Path, dest_dir: Path) -> Path:
    if not zipfile.is_zipfile(zip_path):
        raise DatasetError(f"Downloaded file '{zip_path.name}' is not a valid ZIP archive.")

    with zipfile.ZipFile(zip_path, "r") as archive:
        archive.extractall(dest_dir)

    for inner_zip in list(dest_dir.rglob("*.zip")):
        if inner_zip != zip_path and zipfile.is_zipfile(inner_zip):
            with zipfile.ZipFile(inner_zip, "r") as inner_archive:
                inner_archive.extractall(dest_dir)

    root = _find_uci_har_root(dest_dir)
    if root is None:
        raise DatasetError("ZIP archive extracted successfully, but 'test/X_test.txt' was not found.")
    return root


def download_uci_har_archive(dest_dir: Path = RAW_UCI_DIR, max_retries: int = 2) -> tuple[Path, str]:
    """Download the official UCI HAR ZIP archive using requests + certifi CA verification."""
    existing_root = _find_uci_har_root(dest_dir)
    if existing_root is not None:
        return existing_root, "Local cached UCI HAR directory"

    dest_dir.mkdir(parents=True, exist_ok=True)
    zip_path = dest_dir / "uci_har_dataset.zip"
    if zip_path.exists() and zipfile.is_zipfile(zip_path):
        return _extract_nested_zip(zip_path, dest_dir), "Local cached UCI HAR ZIP"

    ca_bundle = certifi.where()
    session = requests.Session()
    session.headers.update({"User-Agent": "GreenAI-Bench/2.1 (Python requests)"})

    errors: list[str] = []
    for source_name, url in UCI_HAR_MIRRORS:
        for attempt in range(1, max_retries + 1):
            partial_path = dest_dir / "uci_har_dataset.zip.part"
            try:
                with session.get(
                    url,
                    stream=True,
                    timeout=(15, 90),
                    verify=ca_bundle,
                    allow_redirects=True,
                ) as resp:
                    resp.raise_for_status()
                    with open(partial_path, "wb") as out_f:
                        for chunk in resp.iter_content(chunk_size=1024 * 128):
                            if chunk:
                                out_f.write(chunk)

                if not zipfile.is_zipfile(partial_path):
                    raise DatasetError("Downloaded response is not a valid ZIP archive.")

                partial_path.replace(zip_path)
                root = _extract_nested_zip(zip_path, dest_dir)
                return root, source_name

            except SSLError as exc:
                partial_path.unlink(missing_ok=True)
                errors.append(
                    f"{source_name} (attempt {attempt}): SSL certificate verification failed "
                    f"using certifi ({ca_bundle}): {exc}"
                )
                break
            except (RequestException, DatasetError, OSError) as exc:
                partial_path.unlink(missing_ok=True)
                errors.append(f"{source_name} (attempt {attempt}): {type(exc).__name__}: {exc}")
                if attempt < max_retries:
                    time.sleep(2 * attempt)

    raise DatasetError(
        "Unable to download the official UCI HAR dataset from any verified source.\n"
        + "\n".join(f"- {err}" for err in errors)
    )


def prepare_har_test_samples_npz(force_rebuild: bool = False) -> tuple[Path, str]:
    """Ensure har_test_samples.npz exists, downloading & preprocessing via saved stats only if missing."""
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    if TEST_SAMPLES_NPZ.exists() and not force_rebuild:
        return TEST_SAMPLES_NPZ, "Existing finalized har_test_samples.npz"

    root, source_used = download_uci_har_archive(RAW_UCI_DIR)
    x_path = root / "test" / "X_test.txt"
    y_path = root / "test" / "y_test.txt"
    act_path = root / "activity_labels.txt"

    if not (x_path.exists() and y_path.exists()):
        raise DatasetError(f"Required UCI HAR test files missing under '{root}'.")

    X_test_raw = pd.read_csv(x_path, sep=r"\s+", header=None).to_numpy(dtype=np.float32)
    y_test_raw = pd.read_csv(y_path, sep=r"\s+", header=None)[0].to_numpy(dtype=np.int64)

    if act_path.exists():
        act_table = pd.read_csv(act_path, sep=r"\s+", header=None)
        label_to_index = {int(code): idx for idx, code in enumerate(act_table[0])}
        class_names = act_table[1].astype(str).tolist()
    else:
        label_to_index = {i + 1: i for i in range(NUM_CLASSES)}
        class_names = list(CLASS_NAMES)

    if class_names != CLASS_NAMES:
        raise DatasetError(f"Activity label mismatch: expected {CLASS_NAMES}, got {class_names}.")
    if X_test_raw.shape != (2947, NUM_FEATURES):
        raise DatasetError(
            f"Unexpected UCI HAR test shape {X_test_raw.shape}; expected (2947, {NUM_FEATURES})."
        )

    y_test = np.array([label_to_index[int(v)] for v in y_test_raw], dtype=np.int32)
    stats = load_normalization_stats()
    X_test_std = preprocess_features(X_test_raw, stats, already_standardized=False)

    np.savez_compressed(TEST_SAMPLES_NPZ, X_test=X_test_std, y_test=y_test)
    load_test_dataset.cache_clear()
    return TEST_SAMPLES_NPZ, source_used


def _resolve_npz_path() -> Path | None:
    if TEST_SAMPLES_NPZ.exists():
        return TEST_SAMPLES_NPZ
    fallback_path = DATA_DIR / "har_test_samples.npz"
    if fallback_path.exists():
        return fallback_path
    return None


@lru_cache(maxsize=1)
def load_test_dataset() -> TestDatasetArtifact | None:
    """Load preprocessed official test samples locally from har_test_samples.npz."""
    npz_path = _resolve_npz_path()
    if npz_path is None:
        return None

    try:
        with np.load(npz_path, allow_pickle=False) as data:
            required = {"X_test", "y_test"}
            missing = required - set(data.files)
            if missing:
                raise DatasetError(
                    f"'{npz_path.name}' is missing required arrays: {sorted(missing)}"
                )
            X_test = np.asarray(data["X_test"], dtype=np.float32)
            y_test = np.asarray(data["y_test"], dtype=np.int32)
            subjects = (
                np.asarray(data["subjects"], dtype=np.int64)
                if "subjects" in data.files
                else None
            )
            class_names = (
                [str(v) for v in data["class_names"].tolist()]
                if "class_names" in data.files
                else list(CLASS_NAMES)
            )
            feature_names = (
                [str(v) for v in data["feature_names"].tolist()]
                if "feature_names" in data.files
                else [f"f_{i}" for i in range(NUM_FEATURES)]
            )
            already_std = (
                bool(data["already_standardized"].item())
                if "already_standardized" in data.files
                else True
            )
    except DatasetError:
        raise
    except Exception as exc:
        raise DatasetError(f"Failed to read '{npz_path.name}': {exc}") from exc

    if X_test.ndim != 2 or X_test.shape[1] != NUM_FEATURES:
        raise DatasetError(
            f"Invalid X_test shape in '{npz_path.name}': {X_test.shape}; expected (N, {NUM_FEATURES})."
        )
    if len(X_test) == 0 or len(X_test) != len(y_test):
        raise DatasetError(
            f"Mismatched X_test ({len(X_test)}) and y_test ({len(y_test)}) lengths in '{npz_path.name}'."
        )
    if not np.all(np.isfinite(X_test)):
        raise DatasetError(f"X_test in '{npz_path.name}' contains NaN or Inf values.")
    unique_labels = set(np.unique(y_test).tolist())
    if not unique_labels.issubset(set(range(NUM_CLASSES))):
        raise DatasetError(
            f"y_test in '{npz_path.name}' contains invalid class indices: {sorted(unique_labels)}"
        )

    return TestDatasetArtifact(
        X_test=X_test,
        y_test=y_test,
        subjects=subjects,
        class_names=class_names,
        feature_names=feature_names,
        already_standardized=already_std,
    )


def get_dataset_summary(limit: int = 100, activity: str | None = None) -> dict[str, Any]:
    """Return metadata and filtered sample index list for /api/samples."""
    ds = load_test_dataset()
    if ds is None:
        return {
            "available": False,
            "total_samples": 0,
            "num_features": NUM_FEATURES,
            "class_names": CLASS_NAMES,
            "standardized": True,
            "artifact_path": TEST_SAMPLES_NPZ.name,
            "message": (
                "Official UCI HAR test samples are not present locally. "
                "You can prepare them from a verified official mirror or upload a 561-feature CSV."
            ),
            "class_counts": {},
            "samples": [],
        }

    class_counts = {
        ds.class_names[idx]: int(np.sum(ds.y_test == idx))
        for idx in range(len(ds.class_names))
    }

    indices = np.arange(len(ds.y_test))
    if activity and activity != "ALL":
        if activity not in ds.class_names:
            raise DatasetError(f"Unknown activity filter '{activity}'.")
        cls_idx = ds.class_names.index(activity)
        indices = indices[ds.y_test == cls_idx]

    selected = indices[: max(1, min(limit, len(indices)))] if len(indices) > 0 else []
    samples = [
        {
            "sample_id": int(idx),
            "subject": int(ds.subjects[idx]) if ds.subjects is not None else None,
            "label_index": int(ds.y_test[idx]),
            "activity": ds.class_names[int(ds.y_test[idx])],
        }
        for idx in selected
    ]

    return {
        "available": True,
        "total_samples": int(len(ds.y_test)),
        "matching_samples": int(len(indices)),
        "num_features": NUM_FEATURES,
        "class_names": ds.class_names,
        "standardized": ds.already_standardized,
        "artifact_path": TEST_SAMPLES_NPZ.name,
        "class_counts": class_counts,
        "samples": samples,
    }


def get_sample_by_id(sample_id: int) -> dict[str, Any]:
    """Return one already-normalized official test sample and its official label."""
    ds = load_test_dataset()
    if ds is None:
        raise DatasetError(
            "Official UCI HAR test samples are not available locally. "
            "Trigger dataset preparation or upload a 561-feature CSV."
        )
    if sample_id < 0 or sample_id >= len(ds.X_test):
        raise DatasetError(
            f"sample_id {sample_id} out of range (valid: 0 to {len(ds.X_test) - 1})."
        )

    label_idx = int(ds.y_test[sample_id])
    return {
        "sample_id": int(sample_id),
        "subject": int(ds.subjects[sample_id]) if ds.subjects is not None else None,
        "label_index": label_idx,
        "activity": ds.class_names[label_idx],
        "already_standardized": ds.already_standardized,
        "features": [float(v) for v in ds.X_test[sample_id].tolist()],
        "feature_names": ds.feature_names,
    }


def build_csv_template_bytes(sample_id: int = 0) -> bytes:
    """Create a downloadable 561-feature CSV template (using a real test sample if available)."""
    ds = load_test_dataset()
    cols = ds.feature_names if ds is not None else [f"f_{i}" for i in range(NUM_FEATURES)]
    seen: dict[str, int] = {}
    unique_cols: list[str] = []
    for col in cols:
        cnt = seen.get(col, 0)
        unique_cols.append(col if cnt == 0 else f"{col}_{cnt}")
        seen[col] = cnt + 1

    if ds is not None and 0 <= sample_id < len(ds.X_test):
        row = ds.X_test[sample_id : sample_id + 1]
        df = pd.DataFrame(row, columns=unique_cols)
        df.insert(0, "activity", ds.class_names[int(ds.y_test[sample_id])])
    else:
        df = pd.DataFrame(np.zeros((1, NUM_FEATURES), dtype=np.float32), columns=unique_cols)

    buf = io.StringIO()
    df.to_csv(buf, index=False)
    return buf.getvalue().encode("utf-8")
