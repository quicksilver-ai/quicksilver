#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Checks which macOS the installed `mlx` package accepts: <min> and no older one.

usage: mlx-wheel-min-macos.py <min>, for example 27.0

`scripts/verify-mlx-wheel-omlx-suite.sh` runs it with the Python into which it installed the wheel, and gives it
`MIN_MACOS` of Quicksilver. It loads no native code and needs no GPU.
"""
import sys

import mlx

want = sys.argv[1]
major, minor = (int(part) for part in want.split("."))
below = f"{major}.{minor - 1}" if minor else f"{major - 1}.99"

try:
    mlx._check_macos_min(want)
except ImportError as exc:
    sys.exit(f"mlx-wheel-min-macos: the wheel must accept macOS {want}, but: {exc}")
try:
    mlx._check_macos_min(below)
except ImportError as exc:
    text = str(exc)
    if f"requires macOS {want} or newer" not in text or below not in text:
        sys.exit(f"mlx-wheel-min-macos: the refusal of macOS {below} must name {want} and {below}, but: {text}")
else:
    sys.exit(f"mlx-wheel-min-macos: the wheel must refuse macOS {below}, but accepts it")
print(f"mlx-wheel-min-macos: PASS, accepts macOS {want}, refuses {below}")
