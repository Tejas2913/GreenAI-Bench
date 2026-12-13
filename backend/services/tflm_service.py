"""Service layer for genuine C++ TensorFlow Lite Micro (TFLM) host simulation."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import threading
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeout
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np

from .config import (
    CLASS_NAMES,
    NUM_FEATURES,
    TFLM_EXE_PATH,
    TFLM_HOST_DIR,
    TFLM_REPORT_PATH,
)
from .dataset_service import load_test_dataset


class TflmSimulationError(RuntimeError):
    """Raised when the TFLite Micro C++ runtime or deployment report is unavailable."""


def _resolve_executable() -> Path | None:
    candidates = [
        TFLM_EXE_PATH,
        TFLM_HOST_DIR / "build" / "tflm_har_runner",
    ]
    for candidate in candidates:
        if candidate.exists() and candidate.is_file():
            return candidate
    return None


@lru_cache(maxsize=1)
def load_tflm_report() -> dict[str, Any]:
    if not TFLM_REPORT_PATH.exists():
        raise TflmSimulationError(
            "TFLite Micro deployment report not found. Run tflm_host/scripts/generate_report.py first."
        )
    try:
        return json.loads(TFLM_REPORT_PATH.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise TflmSimulationError(f"Failed to read TFLite Micro deployment report: {exc}") from exc


class TflmWorker:
    """Thread-safe persistent C++ TFLite Micro MicroInterpreter worker process."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._proc: subprocess.Popen[str] | None = None
        self._req_counter = 0
        self._reader_pool = ThreadPoolExecutor(max_workers=1)
        self._boot_info: dict[str, Any] | None = None

    def is_executable_available(self) -> bool:
        return _resolve_executable() is not None

    def _terminate_unlocked(self) -> None:
        if self._proc is not None:
            try:
                if self._proc.poll() is None:
                    self._proc.terminate()
                    self._proc.wait(timeout=2)
            except Exception:
                try:
                    self._proc.kill()
                except Exception:
                    pass
            finally:
                self._proc = None
                self._boot_info = None

    def _readline_with_timeout(self, timeout_s: float) -> str:
        assert self._proc is not None and self._proc.stdout is not None
        fut = self._reader_pool.submit(self._proc.stdout.readline)
        try:
            return fut.result(timeout=timeout_s)
        except FutureTimeout as exc:
            self._terminate_unlocked()
            raise TflmSimulationError("TFLite Micro runtime timed out waiting for response.") from exc

    def _ensure_started_unlocked(self) -> None:
        if self._proc is not None and self._proc.poll() is None:
            return

        exe = _resolve_executable()
        if exe is None:
            raise TflmSimulationError(
                "Compiled TFLite Micro C++ runner is not built on this host."
            )

        self._proc = subprocess.Popen(
            [str(exe), "--mode", "serve"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
        )
        boot_line = self._readline_with_timeout(timeout_s=5.0).strip()
        if not boot_line:
            self._terminate_unlocked()
            raise TflmSimulationError("TFLite Micro C++ runner exited before becoming ready.")
        try:
            boot_payload = json.loads(boot_line)
        except json.JSONDecodeError as exc:
            self._terminate_unlocked()
            raise TflmSimulationError("Invalid handshake from TFLite Micro runtime.") from exc
        if not boot_payload.get("ready"):
            err = boot_payload.get("error", "Initialization failed")
            self._terminate_unlocked()
            raise TflmSimulationError(f"TFLite Micro initialization failed: {err}")
        self._boot_info = boot_payload

    def warm_up(self) -> bool:
        with self._lock:
            if not self.is_executable_available():
                return False
            try:
                self._ensure_started_unlocked()
                return True
            except TflmSimulationError:
                return False

    def shutdown(self) -> None:
        with self._lock:
            if self._proc is not None and self._proc.poll() is None and self._proc.stdin is not None:
                try:
                    self._proc.stdin.write("QUIT\n")
                    self._proc.stdin.flush()
                    self._proc.wait(timeout=2)
                except Exception:
                    pass
            self._terminate_unlocked()

    def infer_single(self, features: np.ndarray) -> dict[str, Any]:
        arr = np.asarray(features, dtype=np.float32).reshape(-1)
        if arr.shape != (NUM_FEATURES,) or not np.all(np.isfinite(arr)):
            raise TflmSimulationError(
                f"TFLite Micro inference requires {NUM_FEATURES} finite numeric features."
            )

        feat_str = " ".join(f"{float(v):.8g}" for v in arr.tolist())
        with self._lock:
            self._ensure_started_unlocked()
            assert self._proc is not None and self._proc.stdin is not None
            self._req_counter += 1
            req_id = self._req_counter
            try:
                self._proc.stdin.write(f"{req_id}\t{feat_str}\n")
                self._proc.stdin.flush()
                line = self._readline_with_timeout(timeout_s=5.0).strip()
            except OSError as exc:
                self._terminate_unlocked()
                raise TflmSimulationError("Lost connection to TFLite Micro runtime process.") from exc

        if not line:
            raise TflmSimulationError("Empty response from TFLite Micro runtime.")

        try:
            payload = json.loads(line)
        except json.JSONDecodeError as exc:
            raise TflmSimulationError("Malformed JSON output from TFLite Micro runtime.") from exc

        if not payload.get("ok"):
            raise TflmSimulationError(payload.get("error", "TFLite Micro inference failed."))

        scores = payload.get("scores", [])
        scores_by_class = {
            CLASS_NAMES[i]: round(float(scores[i]), 6)
            for i in range(min(len(CLASS_NAMES), len(scores)))
        }
        return {
            "runtime": "TensorFlow Lite Micro C++",
            "predicted_index": int(payload["predicted_index"]),
            "predicted_label": str(payload["predicted_label"]),
            "confidence": round(float(payload["confidence"]), 6),
            "scores": [round(float(s), 6) for s in scores],
            "scores_by_class": scores_by_class,
            "raw_score_sum": round(float(payload["raw_score_sum"]), 6),
            "raw_int8_output": [int(v) for v in payload.get("raw_int8_output", [])],
            "quantize_ms": round(float(payload["quantize_ms"]), 5),
            "invoke_ms": round(float(payload["invoke_ms"]), 5),
            "dequantize_ms": round(float(payload["dequantize_ms"]), 5),
            "end_to_end_ms": round(float(payload["end_to_end_ms"]), 5),
            "input_dtype": str(payload["input_dtype"]),
            "output_dtype": str(payload["output_dtype"]),
            "cached_worker_reused": True,
        }

    def run_host_benchmark(self, warmup_runs: int = 100, iterations: int = 1000) -> dict[str, Any]:
        exe = _resolve_executable()
        if exe is None:
            raise TflmSimulationError(
                "Compiled TFLite Micro C++ runner is not built on this host."
            )

        ds = load_test_dataset()
        with tempfile.TemporaryDirectory() as tmp_dir:
            args = [
                str(exe),
                "--mode",
                "benchmark",
                "--warmup",
                str(warmup_runs),
                "--iterations",
                str(iterations),
            ]
            input_source = "Synthetic feature test vector"
            if ds is not None and len(ds.X_test) > 0:
                pool = np.ascontiguousarray(ds.X_test[: min(len(ds.X_test), iterations)], dtype=np.float32)
                bin_path = Path(tmp_dir) / "pool_f32.bin"
                bin_path.write_bytes(pool.tobytes())
                args.extend(["--input-bin", str(bin_path), "--count", str(len(pool))])
                input_source = f"Official UCI HAR normalized test windows (n={len(pool)})"

            try:
                proc = subprocess.run(
                    args,
                    capture_output=True,
                    text=True,
                    timeout=30,
                    check=False,
                )
            except subprocess.TimeoutExpired as exc:
                raise TflmSimulationError("TFLite Micro host benchmark timed out.") from exc

        if proc.returncode != 0:
            raise TflmSimulationError("TFLite Micro host benchmark returned an error.")

        try:
            payload = json.loads(proc.stdout.strip().splitlines()[-1])
        except (IndexError, json.JSONDecodeError) as exc:
            raise TflmSimulationError("Failed to parse TFLite Micro host benchmark output.") from exc

        if not payload.get("ok"):
            raise TflmSimulationError(payload.get("error", "Benchmark failed."))

        return {
            **payload,
            "measurement_type": "live_host_tflm_cpp_benchmark",
            "input_source": input_source,
            "scope_note": (
                "Host-measured TensorFlow Lite Micro C++ latency using std::chrono::steady_clock. "
                "Not ESP32 microcontroller timing or power."
            ),
        }


tflm_worker = TflmWorker()


def get_tflm_deployment_payload() -> dict[str, Any]:
    report = load_tflm_report()
    return {
        **report,
        "executable_ready": tflm_worker.is_executable_available(),
        "live_inference_ready": tflm_worker.is_executable_available(),
    }
