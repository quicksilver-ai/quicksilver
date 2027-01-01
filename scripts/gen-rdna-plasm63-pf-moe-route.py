#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0 AND MIT
# Copyright 2026 Quicksilver Contributors (Apache-2.0)
# Generates Quicksilver Wave 1.5 AMDGPU assembly units from ROCm/plasm 63fd4bb
# (Copyright (C) 2026 Advanced Micro Devices, Inc., MIT License).
"""Reproducibly generate or verify Wave 1.5 ROCm/plasm 63fd4bb prefill MoE routing `.s` files.

Covers (`packages/quickgroup-rdna-moe`, `gfx1151`):
  - `pf_moe_topk.s`: wave32 softmax + top-8 + renormalization for arbitrary `1 <= C <= 16384`.
  - `pf_moe_group.s`: single-WG (1024 threads, 53248 B LDS) deterministic `(token, expert)`
    grouping for arbitrary `1 <= C <= 16384` (no global atomics, exact ascending token order).

Transformation applied deterministically from pinned `ROCm/plasm` `63fd4bb`:
  - Remove `.amdhsa_forward_progress 1` (matches `GFX1151_SPEC.fwd_progress = 0`).
  - Ensure the 4 `GFX1151_SPEC` precise-FP `.amdhsa_*` lines are present before `.end_amdhsa_kernel`.

Usage:
  python3 scripts/gen-rdna-plasm63-pf-moe-route.py --plasm-dir /path/to/plasm --check
  python3 scripts/gen-rdna-plasm63-pf-moe-route.py --plasm-dir /path/to/plasm --write
"""

import argparse
import hashlib
import re
import subprocess
import sys
import tempfile
from pathlib import Path

PIN_SHA = "63fd4bb1407148209e4ceb8939e872fa95b6218f"

PRECISE_FP_LINES = (
    "    .amdhsa_ieee_mode 0\n"
    "    .amdhsa_dx10_clamp 0\n"
    "    .amdhsa_float_denorm_mode_32 3\n"
    "    .amdhsa_float_denorm_mode_16_64 3\n"
)

KERNELS = ("pf_moe_group", "pf_moe_topk")


def normalize_gfx1151(asm_text: str) -> str:
    out = re.sub(r"^[ \t]*\.amdhsa_forward_progress[ \t]+1[ \t]*\n", "", asm_text, flags=re.MULTILINE)
    if ".amdhsa_ieee_mode" not in out:
        if ".end_amdhsa_kernel" not in out:
            raise RuntimeError("Missing .end_amdhsa_kernel in gfx1151 asm")
        out = out.replace(".end_amdhsa_kernel", PRECISE_FP_LINES + ".end_amdhsa_kernel", 1)
    return out


def generate_all(plasm_dir: Path) -> dict[str, str]:
    head = subprocess.check_output(["git", "-C", str(plasm_dir), "rev-parse", "HEAD"], text=True).strip()
    if head != PIN_SHA:
        raise RuntimeError(f"Expected ROCm/plasm HEAD {PIN_SHA}, got {head}")

    qwen4ctx = plasm_dir / "arch/gfx1151/engines/qwen4ctx"
    outputs: dict[str, str] = {}
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        subprocess.check_call([sys.executable, "-I", str(qwen4ctx / "gen_pf_route.py"), str(tmp)], stdout=subprocess.DEVNULL)
        for name in KERNELS:
            rel = f"packages/quickgroup-rdna-moe/kernels/gfx1151/{name}.s"
            outputs[rel] = normalize_gfx1151((tmp / f"{name}.s").read_text())
    return outputs


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--plasm-dir", required=True, type=Path, help="Path to ROCm/plasm checkout at pinned commit")
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", action="store_true", help="Verify committed .s files match generator output")
    mode.add_argument("--write", action="store_true", help="Write generated .s files into the repository")
    args = ap.parse_args()

    repo_root = Path(__file__).resolve().parent.parent
    outputs = generate_all(args.plasm_dir.resolve())
    assert len(outputs) == len(KERNELS), f"Expected {len(KERNELS)} Wave 1.5 .s files, got {len(outputs)}"

    mismatches = 0
    for rel, content in sorted(outputs.items()):
        dst = repo_root / rel
        if args.write:
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_text(content)
            sha = hashlib.sha256(content.encode()).hexdigest()
            print(f"WROTE {rel} ({len(content)} B, sha256={sha[:12]}...)")
        else:
            if not dst.exists():
                print(f"MISSING {rel}", file=sys.stderr)
                mismatches += 1
            elif dst.read_text() != content:
                print(f"MISMATCH {rel}", file=sys.stderr)
                mismatches += 1

    if args.check:
        if mismatches:
            print(f"FAIL: {mismatches} Wave 1.5 .s files do not match pinned {PIN_SHA}", file=sys.stderr)
            return 1
        print(f"PASS: all {len(outputs)}/{len(outputs)} Wave 1.5 .s files match pinned {PIN_SHA} deterministically")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
