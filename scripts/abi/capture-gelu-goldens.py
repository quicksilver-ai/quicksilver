#!/usr/bin/env python3
"""Capture independent Stock MLX 0.33.0 SHA-256 goldens for compiled nn.gelu / nn.gelu_approx.

Used by `packages/quickgroup-ops/test/gpu/copy_elem.zig` (`#504 ops.gelu & ops.geluApprox 0-ULP parity`).
Runs upstream PyPI `mlx==0.33.0` + `mlx-metal==0.33.0` (never a Quicksilver wheel) on GPU, verifies
that `nn.gelu` and `nn.gelu_approx` match `mx.compile(nn.gelu)` / `mx.compile(nn.gelu_approx)`
bit-for-bit, canonicalizes NaN payloads (bf16 -> 0x7fc0, f16 -> 0x7e00, f32 -> 0x7fc00000) without
touching Inf or finite values, and prints the 6 SHA-256 digests over:
  - bf16: all 65,536 uint16 bit patterns (0..65535)
  - f16:  all 65,536 uint16 bit patterns (0..65535)
  - f32:  exact IEEE-754 grid `(float(i) - 32768.0) / 2048.0` for `i in 0..65535` ([-16, +15.99951171875])

Pinned upstream PyPI wheels (macOS arm64, Python 3.12):
  - mlx==0.33.0       (mlx-0.33.0-cp312-cp312-macosx_27_0_arm64.whl)
    sha256: a5bfc218a80489e212fbb80759775671f40faf520176df9369ee72070ef03b6f
  - mlx-metal==0.33.0 (mlx_metal-0.33.0-py3-none-macosx_27_0_arm64.whl)
    sha256: badd3decd5bbd9ddd905a6f35e5ac6111a72a43294acd0679b5414ab9dafc6e0
  (macOS 26.0 wheel pinned in scripts/ci/pins.tsv:
    mlx_metal-0.33.0-py3-none-macosx_26_0_arm64.whl
    sha256: a9d7fdb8586e99280ab25e3d9b978a00951f8147e8f23e2cec54c85bbd299fb)

Usage (inside a fresh venv with upstream PyPI mlx==0.33.0 mlx-metal==0.33.0):
  python3 scripts/abi/capture-gelu-goldens.py [--verify]
"""

import argparse
import hashlib
import struct
import sys

import mlx.core as mx
import mlx.nn as nn

EXPECTED_MLX_VERSION = "0.33.0"
EXPECTED_DIGESTS = {
    ("bf16", "gelu"): "2e97583b9c162785dbc7b94b7b9503274a34f17f0b7a58301808c95ed06fee60",
    ("bf16", "gelu_approx"): "30d7e11e9db9ee2cfc10faa1da0176bd39653cbbe73795ed2e7edc181a09e7f2",
    ("f16", "gelu"): "5cecd44143770666ab0e572f346ccbd2bed04859385124e06c1975447a2cd89d",
    ("f16", "gelu_approx"): "de929e36b1bd5c16f37549b6357074f59e344b8f27bb91b00fd3b0e41641ac5e",
    ("f32", "gelu"): "08c88a1eda14e751862665541bb3c9e32d03fb0731251e9d38a28cd4c7296885",
    ("f32", "gelu_approx"): "0751226a18f01bad344031cc00f7189ab711418c75066875fda0594386c64e1f",
}


def canon_bytes(arr: mx.array, kind: str) -> bytes:
    if kind == "bf16":
        u = arr.view(mx.uint16)
        mx.eval(u)
        out = bytearray(len(u) * 2)
        for i, v in enumerate(u.tolist()):
            struct.pack_into("<H", out, i * 2, 0x7FC0 if (v & 0x7FFF) > 0x7F80 else v)
        return bytes(out)
    if kind == "f16":
        u = arr.view(mx.uint16)
        mx.eval(u)
        out = bytearray(len(u) * 2)
        for i, v in enumerate(u.tolist()):
            struct.pack_into("<H", out, i * 2, 0x7E00 if (v & 0x7FFF) > 0x7C00 else v)
        return bytes(out)
    if kind == "f32":
        u = arr.view(mx.uint32)
        mx.eval(u)
        out = bytearray(len(u) * 4)
        for i, v in enumerate(u.tolist()):
            struct.pack_into(
                "<I", out, i * 4, 0x7FC00000 if (v & 0x7FFFFFFF) > 0x7F800000 else v
            )
        return bytes(out)
    raise ValueError(f"unsupported kind: {kind}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--verify",
        action="store_true",
        help="fail with exit 1 if any digest differs from EXPECTED_DIGESTS",
    )
    args = ap.parse_args()

    if mx.__version__ != EXPECTED_MLX_VERSION:
        print(
            f"error: expected upstream mlx {EXPECTED_MLX_VERSION}, got {mx.__version__}",
            file=sys.stderr,
        )
        return 1
    if mx.default_device().type != mx.DeviceType.gpu:
        print(f"error: expected GPU device, got {mx.default_device()}", file=sys.stderr)
        return 1

    gelu_c = mx.compile(nn.gelu)
    gelu_ap_c = mx.compile(nn.gelu_approx)

    u16_all = mx.arange(65536, dtype=mx.uint16)
    inputs = {
        "bf16": u16_all.view(mx.bfloat16),
        "f16": u16_all.view(mx.float16),
        "f32": mx.array([(float(i) - 32768.0) / 2048.0 for i in range(65536)], dtype=mx.float32),
    }
    mx.eval(*inputs.values())

    mismatches = 0
    for kind, x in inputs.items():
        for op_name, fn_direct, fn_compiled in (
            ("gelu", nn.gelu, gelu_c),
            ("gelu_approx", nn.gelu_approx, gelu_ap_c),
        ):
            b_direct = canon_bytes(fn_direct(x), kind)
            b_compiled = canon_bytes(fn_compiled(x), kind)
            if b_direct != b_compiled:
                print(f"error: direct != mx.compile for {kind} {op_name}", file=sys.stderr)
                return 1
            digest = hashlib.sha256(b_compiled).hexdigest()
            print(f"{kind}\t{op_name}\t{digest}")
            if args.verify and digest != EXPECTED_DIGESTS[(kind, op_name)]:
                print(
                    f"MISMATCH {kind} {op_name}: got={digest} want={EXPECTED_DIGESTS[(kind, op_name)]}",
                    file=sys.stderr,
                )
                mismatches += 1
    return 1 if mismatches else 0


if __name__ == "__main__":
    raise SystemExit(main())
