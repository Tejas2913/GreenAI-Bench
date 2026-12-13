"""Convert a .tflite FlatBuffer binary into C++ model_data.h / model_data.cc arrays."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

TFLM_HOST_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = TFLM_HOST_DIR.parent
DEFAULT_MODEL_PATH = REPO_ROOT / "backend" / "artifacts" / "models" / "har_int8.tflite"
DEFAULT_OUT_DIR = TFLM_HOST_DIR / "generated"
VERSION_FILE = TFLM_HOST_DIR / "tflm_version.json"


def convert_model(model_path: Path, out_dir: Path) -> tuple[Path, Path]:
    if not model_path.exists():
        raise FileNotFoundError(f"TFLite model not found: {model_path}")

    raw = model_path.read_bytes()
    sha256 = hashlib.sha256(raw).hexdigest()
    meta = json.loads(VERSION_FILE.read_text(encoding="utf-8"))
    pinned_commit = meta["pinned_commit"]

    out_dir.mkdir(parents=True, exist_ok=True)
    header_path = out_dir / "model_data.h"
    source_path = out_dir / "model_data.cc"

    header_content = """#ifndef TFLM_HOST_MODEL_DATA_H_
#define TFLM_HOST_MODEL_DATA_H_

#include <cstddef>

extern const unsigned char g_har_int8_model_data[];
extern const std::size_t g_har_int8_model_data_len;
extern const char* g_har_int8_model_filename;
extern const char* g_har_int8_model_sha256;
extern const char* g_tflm_pinned_commit;

#endif  // TFLM_HOST_MODEL_DATA_H_
"""

    hex_lines: list[str] = []
    for i in range(0, len(raw), 16):
        chunk = raw[i : i + 16]
        hex_lines.append("  " + ", ".join(f"0x{b:02x}" for b in chunk))
    joined_bytes = ",\n".join(hex_lines)

    source_content = f"""#include "model_data.h"

alignas(16) const unsigned char g_har_int8_model_data[] = {{
{joined_bytes}
}};

const std::size_t g_har_int8_model_data_len = {len(raw)}u;
const char* g_har_int8_model_filename = "{model_path.name}";
const char* g_har_int8_model_sha256 = "{sha256}";
const char* g_tflm_pinned_commit = "{pinned_commit}";
"""

    if not header_path.exists() or header_path.read_text(encoding="utf-8") != header_content:
        header_path.write_text(header_content, encoding="utf-8")
    if not source_path.exists() or source_path.read_text(encoding="utf-8") != source_content:
        source_path.write_text(source_content, encoding="utf-8")

    print(
        f"Converted {model_path.name} ({len(raw):,} bytes, sha256={sha256[:12]}...) -> {source_path}"
    )
    return header_path, source_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert INT8 TFLite flatbuffer to C++ byte array.")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    args = parser.parse_args()
    convert_model(args.model.resolve(), args.out_dir.resolve())


if __name__ == "__main__":
    main()
