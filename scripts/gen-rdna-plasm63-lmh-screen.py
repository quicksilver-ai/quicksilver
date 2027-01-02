#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0 AND MIT
# Copyright 2026 Quicksilver Contributors (Apache-2.0)
# Generates Quicksilver Wave 2B AMDGPU assembly units from ROCm/plasm 63fd4bb
# (Copyright (C) 2026 Advanced Micro Devices, Inc., MIT License).
"""Reproducibly generate or verify all 3 Wave 2B ROCm/plasm 63fd4bb gfx1151 MTP draft-only screen & pack `.s` files.

Covers:
  - `packages/quickgroup-rdna-matmul/kernels/gfx1151/`:
    - `k_lmh_screen_b1.s`          (`gen_lmh.py`, 64K MTP draft-only 2-bit screen B=1)
    - `k_lmh_pick.s`               (`gen_lmh.py`, draft-only Q4_0 candidate scorer for `k_lmh_screen_b1`)
  - `packages/quickgroup-rdna-recurrent/kernels/gfx1151/`:
    - `pf_misc_mtp_pack.s`         (`gen_pf.py`, MTP `eh_proj` row packer `[e_q8 | h_q8]`)

Transformation applied deterministically from pinned `ROCm/plasm` `63fd4bb`:
  - Remove `.amdhsa_forward_progress 1` (matches `GFX1151_SPEC.fwd_progress = 0`).
  - Ensure all 4 `GFX1151_SPEC` precise-FP `.amdhsa_*` lines are present before `.end_amdhsa_kernel`.

Usage:
  python3 scripts/gen-rdna-plasm63-lmh-screen.py --plasm-dir /path/to/plasm --check
  python3 scripts/gen-rdna-plasm63-lmh-screen.py --plasm-dir /path/to/plasm --write
"""

import argparse
import hashlib
import re
import subprocess
import sys
import tempfile
from pathlib import Path

PIN_SHA = "63fd4bb1407148209e4ceb8939e872fa95b6218f"

REQ_FP_LINES = (
    "    .amdhsa_ieee_mode 0\n",
    "    .amdhsa_dx10_clamp 0\n",
    "    .amdhsa_float_denorm_mode_32 3\n",
    "    .amdhsa_float_denorm_mode_16_64 3\n",
)


def normalize_gfx1151(asm_text: str) -> str:
    out = re.sub(r"^[ \t]*\.amdhsa_forward_progress[ \t]+1[ \t]*\n", "", asm_text, flags=re.MULTILINE)
    # LLVM 19 (CI clang-19) does not accept True16 `.l`/`.h` VGPR subregister suffixes on gfx1151:
    # - `.l` suffixes on `_e32` encode identically without `.l`.
    # - `.h` suffix on `v_cmp_le_u16_e32` in `.Lbis` uses dead scratch VGPR `v47` for `>> 16`.
    out = re.sub(r"\bv_cvt_f32_f16_e32\s+(v\d+),\s*(v\d+)\.l\b", r"v_cvt_f32_f16_e32 \1, \2", out)
    out = re.sub(r"\bv_cmp_le_u16_e32\s+(vcc_lo,\s*s\d+,\s*v\d+)\.l\b", r"v_cmp_le_u16_e32 \1", out)
    out = re.sub(
        r"([ \t]*)v_cmp_le_u16_e32\s+(vcc_lo,\s*s\d+),\s*(v\d+)\.h\b",
        r"\1v_lshrrev_b32_e32 v47, 16, \3\n\1v_cmp_le_u16_e32 \2, v47",
        out,
    )
    add = "".join(line for line in REQ_FP_LINES if line.strip() not in out)
    if add:
        if ".end_amdhsa_kernel" not in out:
            raise RuntimeError("Missing .end_amdhsa_kernel in gfx1151 asm")
        out = out.replace(".end_amdhsa_kernel", add + ".end_amdhsa_kernel", 1)
    return out


def generate_all(plasm_dir: Path) -> dict[str, str]:
    head = subprocess.check_output(["git", "-C", str(plasm_dir), "rev-parse", "HEAD"], text=True).strip()
    if head != PIN_SHA:
        raise RuntimeError(f"Expected ROCm/plasm HEAD {PIN_SHA}, got {head}")

    qwen4ctx = plasm_dir / "arch/gfx1151/engines/qwen4ctx"
    outputs: dict[str, str] = {}

    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        lmh_dir = tmp / "lmh"
        pf_dir = tmp / "pf"
        lmh_dir.mkdir()
        pf_dir.mkdir()

        subprocess.check_call([sys.executable, "-I", str(qwen4ctx / "gen_lmh.py"), str(lmh_dir)], stdout=subprocess.DEVNULL)
        outputs["packages/quickgroup-rdna-matmul/kernels/gfx1151/k_lmh_screen_b1.s"] = normalize_gfx1151(
            (lmh_dir / "lmh_screen_b1.s").read_text()
        )
        outputs["packages/quickgroup-rdna-matmul/kernels/gfx1151/k_lmh_pick.s"] = normalize_gfx1151(
            (lmh_dir / "lmh_pick.s").read_text()
        )

        subprocess.check_call([sys.executable, "-I", str(qwen4ctx / "gen_pf.py"), str(pf_dir)], stdout=subprocess.DEVNULL)
        outputs["packages/quickgroup-rdna-recurrent/kernels/gfx1151/pf_misc_mtp_pack.s"] = normalize_gfx1151(
            (pf_dir / "pf_misc_mtp_pack.s").read_text()
        )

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
    assert len(outputs) == 3, f"Expected 3 Wave 2B .s files, got {len(outputs)}"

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
            print(f"FAIL: {mismatches} Wave 2B .s files do not match pinned {PIN_SHA}", file=sys.stderr)
            return 1
        print(f"PASS: all {len(outputs)}/{len(outputs)} Wave 2B .s files match pinned {PIN_SHA} deterministically")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
