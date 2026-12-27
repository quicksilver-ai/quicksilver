#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0 AND MIT
# Copyright 2026 Quicksilver Contributors (Apache-2.0)
# Generates Quicksilver Wave 2A-1 AMDGPU assembly units from ROCm/plasm 63fd4bb
# (Copyright (C) 2026 Advanced Micro Devices, Inc., MIT License).
"""Reproducibly generate or verify the Wave 2A-1 ROCm/plasm 63fd4bb INT8-WMMA Q8_0xQ8_1 `.s` file.

Covers:
  - `packages/groups/rdna_drafter/kernels/gfx1151/k_df_q8_wmma_i8.s`
    Native RDNA 3.5 (`gfx1151`) Pure INT8-WMMA `Q8_0 x Q8_1` GEMM (`B = 1..16`, Split-K, 0 LDS,
    64 VGPRs, 80 B kernarg) used by both DFlash-2 drafter (`B = 8` / `B = 6`) and trunk dense
    `Q8_0` decode/verify projections (`B = 4` MTP=3 / `B = 6` DFlash-2, including `output.weight`).

Transformations applied deterministically from pinned `ROCm/plasm` `63fd4bb`:
  - Strip `.amdhsa_forward_progress 1` if present (`GFX1151_SPEC.fwd_progress = 0`).
  - Ensure all 4 `GFX1151_SPEC` precise-FP directives are present before `.end_amdhsa_kernel`:
    `.amdhsa_ieee_mode 0`, `.amdhsa_dx10_clamp 0`, `.amdhsa_float_denorm_mode_32 3`,
    `.amdhsa_float_denorm_mode_16_64 3`.

Usage:
  python3 scripts/gen-rdna-plasm63-df-wmma.py --plasm-dir /path/to/plasm --check
  python3 scripts/gen-rdna-plasm63-df-wmma.py --plasm-dir /path/to/plasm --write
"""

import argparse
import hashlib
import re
import subprocess
import sys
from pathlib import Path

PIN_SHA = "63fd4bb1407148209e4ceb8939e872fa95b6218f"

REQUIRED_FP_DIRECTIVES = [
    (".amdhsa_ieee_mode", "    .amdhsa_ieee_mode 0\n"),
    (".amdhsa_dx10_clamp", "    .amdhsa_dx10_clamp 0\n"),
    (".amdhsa_float_denorm_mode_32", "    .amdhsa_float_denorm_mode_32 3\n"),
    (".amdhsa_float_denorm_mode_16_64", "    .amdhsa_float_denorm_mode_16_64 3\n"),
]

TARGET_REL = "packages/groups/rdna_drafter/kernels/gfx1151/k_df_q8_wmma_i8.s"
SOURCE_REL = "arch/gfx1151/engines/qwen4ctx/k_df_q8_wmma_i8.s"


def normalize_gfx1151(asm_text: str) -> str:
    out = re.sub(r"^[ \t]*\.amdhsa_forward_progress[ \t]+1[ \t]*\n", "", asm_text, flags=re.MULTILINE)
    if ".end_amdhsa_kernel" not in out:
        raise RuntimeError("Missing .end_amdhsa_kernel in gfx1151 asm")
    missing = "".join(line for key, line in REQUIRED_FP_DIRECTIVES if key not in out)
    if missing:
        out = out.replace(".end_amdhsa_kernel", missing + ".end_amdhsa_kernel", 1)
    return out


def generate_all(plasm_dir: Path) -> dict[str, str]:
    head = subprocess.check_output(["git", "-C", str(plasm_dir), "rev-parse", "HEAD"], text=True).strip()
    if head != PIN_SHA:
        raise RuntimeError(f"Expected ROCm/plasm HEAD {PIN_SHA}, got {head}")
    src = plasm_dir / SOURCE_REL
    if not src.is_file():
        raise RuntimeError(f"Missing upstream source: {src}")
    return {TARGET_REL: normalize_gfx1151(src.read_text())}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--plasm-dir", required=True, type=Path)
    ap.add_argument("--repo-root", default=Path(__file__).resolve().parent.parent, type=Path)
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", action="store_true")
    mode.add_argument("--write", action="store_true")
    args = ap.parse_args()

    outputs = generate_all(args.plasm_dir)
    if args.write:
        for rel, content in sorted(outputs.items()):
            dst = args.repo_root / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_text(content)
            sha = hashlib.sha256(content.encode("utf-8")).hexdigest()
            print(f"WROTE {rel} sha256={sha}")
        return 0

    mismatches = 0
    for rel, content in sorted(outputs.items()):
        dst = args.repo_root / rel
        if not dst.is_file():
            print(f"MISSING {rel}", file=sys.stderr)
            mismatches += 1
            continue
        actual = dst.read_text()
        if actual != content:
            print(f"MISMATCH {rel}", file=sys.stderr)
            mismatches += 1
    if mismatches:
        return 1
    print(f"PASS {len(outputs)}/{len(outputs)} Wave 2A-1 files match ROCm/plasm {PIN_SHA}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
