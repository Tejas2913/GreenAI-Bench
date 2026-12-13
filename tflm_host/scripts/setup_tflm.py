"""Fetch and verify the pinned official TensorFlow Lite Micro C++ runtime."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
VERSION_FILE = ROOT_DIR / "tflm_version.json"
TFLM_DIR = ROOT_DIR / "third_party" / "tflite-micro"


def _run(cmd: list[str], cwd: Path | None = None) -> None:
    proc = subprocess.run(cmd, cwd=str(cwd) if cwd else None, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"Command failed ({proc.returncode}): {' '.join(cmd)}")


def ensure_tflm_sources() -> Path:
    meta = json.loads(VERSION_FILE.read_text(encoding="utf-8"))
    repo_url = meta["repository"]
    pinned_commit = meta["pinned_commit"]

    TFLM_DIR.parent.mkdir(parents=True, exist_ok=True)
    if not (TFLM_DIR / ".git").exists():
        _run(["git", "init", str(TFLM_DIR)])
        _run(["git", "-C", str(TFLM_DIR), "remote", "add", "origin", repo_url])

    head_proc = subprocess.run(
        ["git", "-C", str(TFLM_DIR), "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        check=False,
    )
    if head_proc.returncode != 0 or head_proc.stdout.strip() != pinned_commit:
        _run(["git", "-C", str(TFLM_DIR), "fetch", "--depth", "1", "origin", pinned_commit])
        _run(["git", "-C", str(TFLM_DIR), "checkout", "--force", "FETCH_HEAD"])

    verified_head = subprocess.check_output(
        ["git", "-C", str(TFLM_DIR), "rev-parse", "HEAD"], text=True
    ).strip()
    if verified_head != pinned_commit:
        raise RuntimeError(
            f"TFLM commit mismatch: expected {pinned_commit}, got {verified_head}"
        )

    downloads_dir = TFLM_DIR / "tensorflow" / "lite" / "micro" / "tools" / "make" / "downloads"
    dl_script = TFLM_DIR / "tensorflow" / "lite" / "micro" / "tools" / "make" / "download_dependencies.py"
    _run(
        [
            sys.executable,
            str(dl_script),
            "--downloads_dir",
            str(downloads_dir),
            "--tensorflow_root",
            str(TFLM_DIR) + "/",
        ]
    )
    print(f"TFLM sources ready at {TFLM_DIR} (commit {verified_head}).")
    return TFLM_DIR


if __name__ == "__main__":
    ensure_tflm_sources()
