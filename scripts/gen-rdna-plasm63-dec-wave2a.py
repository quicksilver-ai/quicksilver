#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0 AND MIT
# Copyright 2026 Quicksilver Contributors (Apache-2.0)
# Generates Quicksilver Wave 2A AMDGPU assembly units from ROCm/plasm 63fd4bb
# (Copyright (C) 2026 Advanced Micro Devices, Inc., MIT License).
"""Reproducibly generate or verify all 6 Wave 2A ROCm/plasm 63fd4bb gfx1151 decode `.s` files.

Every kernel included here beat today's Quicksilver decode kernel by >= 0.5% of a decode step in
live Strix Halo A B B A timing and passed #204 0-ULP B=1 vs B=b bit-identity verification:
  - `packages/quickgroup-rdna-matmul/kernels/gfx1151/`:
    - `k_gemv_bf16.s`        (`gemv/gen_bf16.py`)
    - `k_gemv_q8_b4_k256.s`  (`gemv/gen_q8_b4_k256.py`)
    - `k_dec_q8hc_k8192.s`   (`gen_q8hc.py`)
    - `k_gemv_q4_0_b4_fast.s`(`gen_q4gemv.py`)
  - `packages/quickgroup-rdna-recurrent/kernels/gfx1151/`:
    - `k_dec_hc_comb_norm.s` (`gen_dec.py`)
  - `packages/quickgroup-rdna-moe/kernels/gfx1151/`:
    - `k_dec_router_dedup.s` (`dec_router_dedup.s`, hand-written upstream)

Transformation applied deterministically from pinned `ROCm/plasm` `63fd4bb`:
  - Remove `.amdhsa_forward_progress 1` (matches `GFX1151_SPEC.fwd_progress = 0`).
  - Verify all 4 `GFX1151_SPEC` precise-FP `.amdhsa_*` lines are present.

Usage:
  python3 scripts/gen-rdna-plasm63-dec-wave2a.py --plasm-dir /path/to/plasm --check
  python3 scripts/gen-rdna-plasm63-dec-wave2a.py --plasm-dir /path/to/plasm --write
"""

import argparse
import hashlib
import re
import subprocess
import sys
import tempfile
from pathlib import Path

PIN_SHA = "63fd4bb1407148209e4ceb8939e872fa95b6218f"


def normalize_gfx1151(asm_text: str) -> str:
    out = re.sub(r"^[ \t]*\.amdhsa_forward_progress[ \t]+1[ \t]*\n", "", asm_text, flags=re.MULTILINE)
    # LLVM 19 (CI clang-19) does not accept True16 `.l`/`.h` VGPR subregister suffixes on gfx1151:
    # - `v_cvt_f32_f16_e32 vD, vS.l` encodes identically to `v_cvt_f32_f16_e32 vD, vS`.
    # - `v_cvt_f32_f16_e64 vD, vS.h` shifts high half into `vD` before converting (0 extra VGPRs).
    out = re.sub(r"\bv_cvt_f32_f16_e32\s+(v\d+),\s*(v\d+)\.l\b", r"v_cvt_f32_f16_e32 \1, \2", out)
    out = re.sub(
        r"([ \t]*)v_cvt_f32_f16_e64\s+(v\d+),\s*(v\d+)\.h\b",
        r"\1v_lshrrev_b32_e64 \2, 16, \3\n\1v_cvt_f32_f16_e64 \2, \2",
        out,
    )
    for req in (
        ".amdhsa_ieee_mode 0",
        ".amdhsa_dx10_clamp 0",
        ".amdhsa_float_denorm_mode_32 3",
        ".amdhsa_float_denorm_mode_16_64 3",
    ):
        if req not in out:
            raise RuntimeError(f"Missing required precise-FP directive: {req}")
    return out


def compact_q8hc_vgprs(asm_text: str) -> str:
    """Deterministic VGPR compaction (69 -> 54 VGPRs, <=64 for 2x occupancy) on dec_q8hc_k8192."""
    def map_v(n: int) -> int:
        if n == 10:
            return 3
        if n == 12:
            return 4
        if n in (13, 14, 15):
            return n - 8
        if 20 <= n <= 68:
            return n - 15
        return n

    def repl_range(m: re.Match[str]) -> str:
        a, b = int(m.group(1)), int(m.group(2))
        return f"v[{map_v(a)}:{map_v(b)}]"

    def repl_single(m: re.Match[str]) -> str:
        return f"v{map_v(int(m.group(1)))}"

    out = re.sub(r"\bv\[(\d+):(\d+)\]", repl_range, asm_text)
    out = re.sub(r"\bv(\d+)\b", repl_single, out)
    out = out.replace(".amdhsa_next_free_vgpr 69", ".amdhsa_next_free_vgpr 54")
    return out


def generate_all(plasm_dir: Path) -> dict[str, str]:
    head = subprocess.check_output(["git", "-C", str(plasm_dir), "rev-parse", "HEAD"], text=True).strip()
    if head != PIN_SHA:
        raise RuntimeError(f"Expected ROCm/plasm HEAD {PIN_SHA}, got {head}")

    qwen4ctx = plasm_dir / "arch/gfx1151/engines/qwen4ctx"
    outputs: dict[str, str] = {}

    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)

        bf16_txt = subprocess.check_output([sys.executable, "-I", str(qwen4ctx / "gemv/gen_bf16.py")], text=True)
        outputs["packages/quickgroup-rdna-matmul/kernels/gfx1151/k_gemv_bf16.s"] = normalize_gfx1151(bf16_txt)

        q8k256_txt = subprocess.check_output(
            [sys.executable, "-I", str(qwen4ctx / "gemv/gen_q8_b4_k256.py")], text=True
        )
        outputs["packages/quickgroup-rdna-matmul/kernels/gfx1151/k_gemv_q8_b4_k256.s"] = normalize_gfx1151(q8k256_txt)

        q8hc_dir = tmp / "q8hc"
        q8hc_dir.mkdir()
        subprocess.check_call([sys.executable, "-I", str(qwen4ctx / "gen_q8hc.py"), str(q8hc_dir)], stdout=subprocess.DEVNULL)
        outputs["packages/quickgroup-rdna-matmul/kernels/gfx1151/k_dec_q8hc_k8192.s"] = compact_q8hc_vgprs(
            normalize_gfx1151((q8hc_dir / "dec_q8hc_k8192.s").read_text())
        )

        q4_out = tmp / "k_gemv_q4_0_b4_fast.s"
        subprocess.check_call([sys.executable, "-I", str(qwen4ctx / "gen_q4gemv.py"), str(q4_out)], stdout=subprocess.DEVNULL)
        outputs["packages/quickgroup-rdna-matmul/kernels/gfx1151/k_gemv_q4_0_b4_fast.s"] = normalize_gfx1151(q4_out.read_text())

        dec_dir = tmp / "dec"
        dec_dir.mkdir()
        subprocess.check_call([sys.executable, "-I", str(qwen4ctx / "gen_dec.py"), str(dec_dir)], stdout=subprocess.DEVNULL)
        outputs["packages/quickgroup-rdna-recurrent/kernels/gfx1151/k_dec_hc_comb_norm.s"] = normalize_gfx1151(
            (dec_dir / "dec_hc_comb_norm.s").read_text()
        )

        outputs["packages/quickgroup-rdna-moe/kernels/gfx1151/k_dec_router_dedup.s"] = normalize_gfx1151(
            (qwen4ctx / "dec_router_dedup.s").read_text()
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
    assert len(outputs) == 6, f"Expected 6 Wave 2A .s files, got {len(outputs)}"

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
            print(f"FAIL: {mismatches} Wave 2A .s files do not match pinned {PIN_SHA}", file=sys.stderr)
            return 1
        print(f"PASS: all {len(outputs)}/{len(outputs)} Wave 2A .s files match pinned {PIN_SHA} deterministically")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
