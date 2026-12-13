"""Reproducible build orchestrator for the TFLite Micro C++ host runner."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

from convert_model_to_cc import DEFAULT_MODEL_PATH, DEFAULT_OUT_DIR, convert_model
from setup_tflm import ensure_tflm_sources

TFLM_HOST_DIR = Path(__file__).resolve().parents[1]
BUILD_DIR = TFLM_HOST_DIR / "build"


def _find_tool(preferred_paths: list[str], fallback_name: str) -> str:
    for p in preferred_paths:
        if Path(p).exists():
            return p
    found = shutil.which(fallback_name)
    if found:
        return found
    raise FileNotFoundError(f"Required build tool '{fallback_name}' not found.")


def build_tflm_runner(clean: bool = False) -> Path:
    ensure_tflm_sources()
    convert_model(DEFAULT_MODEL_PATH, DEFAULT_OUT_DIR)

    if clean and BUILD_DIR.exists():
        shutil.rmtree(BUILD_DIR)
    BUILD_DIR.mkdir(parents=True, exist_ok=True)

    cmake_bin = _find_tool([r"C:\mingw64\bin\cmake.exe"], "cmake")
    ninja_bin = shutil.which("ninja") or (
        r"C:\mingw64\bin\ninja.exe" if Path(r"C:\mingw64\bin\ninja.exe").exists() else ""
    )

    env = os.environ.copy()
    configure_cmd = [cmake_bin, "-S", str(TFLM_HOST_DIR), "-B", str(BUILD_DIR)]

    if sys.platform == "win32":
        mingw64_bin = Path(r"C:\mingw64\bin")
        if mingw64_bin.exists():
            env["PATH"] = f"{mingw64_bin};{env.get('PATH', '')}"
            gcc_bin = mingw64_bin / "gcc.exe"
            gxx_bin = mingw64_bin / "g++.exe"
            if gcc_bin.exists() and gxx_bin.exists():
                configure_cmd.extend(
                    [
                        f"-DCMAKE_C_COMPILER={gcc_bin.as_posix()}",
                        f"-DCMAKE_CXX_COMPILER={gxx_bin.as_posix()}",
                    ]
                )
    if ninja_bin:
        configure_cmd.extend(["-G", "Ninja", f"-DCMAKE_MAKE_PROGRAM={Path(ninja_bin).as_posix()}"])

    subprocess.run(configure_cmd, check=True, env=env)
    subprocess.run([cmake_bin, "--build", str(BUILD_DIR), "--parallel"], check=True, env=env)

    exe_name = "tflm_har_runner.exe" if sys.platform == "win32" else "tflm_har_runner"
    exe_path = BUILD_DIR / exe_name
    if not exe_path.exists():
        raise FileNotFoundError(f"Expected built executable not found: {exe_path}")
    print(f"Built TFLite Micro host runner: {exe_path} ({exe_path.stat().st_size:,} bytes)")
    return exe_path


if __name__ == "__main__":
    build_tflm_runner(clean="--clean" in sys.argv)
