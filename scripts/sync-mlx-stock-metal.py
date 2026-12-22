#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Extract Stock MLX metal::utils() verbatim from the pinned mlx-metal wheel or libmlx.dylib.

Single owner for populating `packages/mlx_stock_metal/jit/utils_preamble.metal` and
`packages/mlx_stock_metal/MANIFEST.sha256` from the pinned `mlx-metal` archive in
`scripts/ci/pins.tsv` (no compiler or Xcode path filtering).
"""
from __future__ import annotations

import argparse
import hashlib
import pathlib
import sys
import zipfile

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
PKG_DIR = REPO_ROOT / "packages" / "mlx_stock_metal"
OUT_PREAMBLE = PKG_DIR / "jit" / "utils_preamble.metal"
MANIFEST_PATH = PKG_DIR / "MANIFEST.sha256"
PINS_TSV = REPO_ROOT / "scripts" / "ci" / "pins.tsv"
UTILS_MARKER = b"// Auto generated source for mlx/backend/metal/kernels/utils.h"


def read_mlx_metal_pin(pins_path: pathlib.Path) -> tuple[str, str]:
    for raw in pins_path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or line.startswith("name\t"):
            continue
        parts = line.split("\t")
        if len(parts) >= 5 and parts[0] == "mlx-metal":
            return parts[3], parts[4]
    raise RuntimeError(f"mlx-metal row not found in {pins_path}")


def extract_utils_from_bytes(lib_bytes: bytes) -> bytes:
    matches: list[bytes] = []
    pos = 0
    while True:
        idx = lib_bytes.find(UTILS_MARKER, pos)
        if idx < 0:
            break
        start = lib_bytes.rfind(b"\x00", 0, idx) + 1
        end = lib_bytes.find(b"\x00", idx)
        if end < 0:
            raise RuntimeError("unterminated metal::utils() string in libmlx.dylib")
        chunk = lib_bytes[start:end]
        if b"bfloat16_t" in chunk and b"complex64_t" in chunk:
            matches.append(chunk)
        pos = end + 1
    if len(matches) != 1:
        raise RuntimeError(f"expected exactly 1 metal::utils() string, found {len(matches)}")
    return matches[0]


def load_libmlx_bytes(src_path: pathlib.Path, expected_wheel_sha: str | None) -> bytes:
    if src_path.suffix == ".whl":
        whl_bytes = src_path.read_bytes()
        got_sha = hashlib.sha256(whl_bytes).hexdigest()
        if expected_wheel_sha and got_sha != expected_wheel_sha:
            raise RuntimeError(f"wheel sha256 mismatch: got {got_sha}, want {expected_wheel_sha}")
        with zipfile.ZipFile(src_path, "r") as zf:
            lib_members = [m for m in zf.namelist() if m.endswith("/libmlx.dylib") or m == "libmlx.dylib"]
            if len(lib_members) != 1:
                raise RuntimeError(f"expected 1 libmlx.dylib in wheel, found {lib_members}")
            return zf.read(lib_members[0])
    return src_path.read_bytes()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("source", type=pathlib.Path, help="Path to pinned mlx_metal-*.whl or libmlx.dylib")
    ap.add_argument("--check-only", action="store_true", help="Verify committed file matches source without writing")
    args = ap.parse_args()

    wheel_url, wheel_sha = read_mlx_metal_pin(PINS_TSV)
    lib_bytes = load_libmlx_bytes(args.source, wheel_sha if args.source.suffix == ".whl" else None)
    utils_bytes = extract_utils_from_bytes(lib_bytes)
    digest = hashlib.sha256(utils_bytes).hexdigest()

    if args.check_only:
        committed = OUT_PREAMBLE.read_bytes()
        if committed != utils_bytes:
            print(
                f"FAIL: {OUT_PREAMBLE} differs from {args.source} "
                f"(committed={hashlib.sha256(committed).hexdigest()}, extracted={digest})",
                file=sys.stderr,
            )
            return 1
        print(f"OK: {OUT_PREAMBLE} matches {args.source} verbatim ({len(utils_bytes)} bytes, sha256={digest})")
        return 0

    OUT_PREAMBLE.parent.mkdir(parents=True, exist_ok=True)
    OUT_PREAMBLE.write_bytes(utils_bytes)
    manifest_text = (
        "# Stock MLX 0.33.0 Metal files extracted verbatim from the pinned mlx-metal wheel.\n"
        f"# Wheel pin (scripts/ci/pins.tsv): {wheel_url}\n"
        f"# Wheel SHA-256: {wheel_sha}\n"
        "# License: MIT (Copyright Apple Inc.); see NOTICE.\n"
        f"{digest}  jit/utils_preamble.metal\n"
    )
    MANIFEST_PATH.write_text(manifest_text, encoding="utf-8")
    print(f"Wrote {OUT_PREAMBLE} ({len(utils_bytes)} bytes, sha256={digest}) and {MANIFEST_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
