#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0 AND MIT
# Copyright 2026 Quicksilver Contributors (Apache-2.0)
# Generates Quicksilver Wave 2D-2R AMDGPU assembly units from ROCm/plasm 63fd4bb
# (Copyright (C) 2026 Advanced Micro Devices, Inc., MIT License).
"""Reproducibly generate or verify all 10 upstream-generated/verbatim Wave 2D-2R gfx1151 `.s` files.

Covers:
  - `packages/groups/rdna_attn/kernels/gfx1151/`:
    - `qsa_score.s`              (`qsa_score.s`, batched nrows>8 + flat nrows<=8 QSA indexer scorer)
    - `k_qsa_iprep.s`            (`qsa_iprep.s`, QSA indexer Q/K prep + pooling)
    - `k_qsa_attn_pf_i8_kv16.s`  (`gen_qsa_attn_pf_i8.py --kv16`, FP16-WMMA QSA prefill attention)
  - `packages/groups/rdna_moe/kernels/gfx1151/`:
    - `k_dec_moe_dn_q5k_b128.s`  (`gen_moedn.py`, B<=4 decode MoE down Q5_K)
    - `k_dec_moe_dn_q6k_b128.s`  (`gen_moedn.py`, B<=4 decode MoE down Q6_K)
  - `packages/groups/rdna_recurrent/kernels/gfx1151/`:
    - `k_dec_quant_q8_1.s`       (`gen_dec.py`, native Q8_1 quantizer)
    - `k_dec_scale_silu.s`       (`gen_dec.py`, native scaled SiLU + Q8_1)
    - `k_dec_swiglu.s`           (`gen_dec.py`, native SwiGLU + optional Q8_1)
    - `k_dec_hc_norm.s`          (`gen_dec.py`, native HC RMSNorm + optional Q8_1)
    - `k_dec_hc_pre_mix.s`       (`gen_dec.py`, native HC pre-mix + Q8_1)

Usage:
  python3 scripts/gen-rdna-plasm63-dec-wave2r.py --plasm-dir /path/to/plasm --check
  python3 scripts/gen-rdna-plasm63-dec-wave2r.py --plasm-dir /path/to/plasm --write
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
        dec_dir = tmp / "dec"
        moedn_dir = tmp / "moedn"
        dec_dir.mkdir()
        moedn_dir.mkdir()

        outputs["packages/groups/rdna_attn/kernels/gfx1151/qsa_score.s"] = normalize_gfx1151(
            (qwen4ctx / "qsa_score.s").read_text()
        )
        iprep_txt = (qwen4ctx / "qsa_iprep.s").read_text()
        iprep_txt = iprep_txt.replace(
            '.include "qsa_rope.inc"',
            "// --- inlined qsa_rope.inc ---\n" + (qwen4ctx / "qsa_rope.inc").read_text() + "\n// --- end qsa_rope.inc ---",
        )
        iprep_txt = iprep_txt.replace(
            '.include "qsa_rope_tab.inc"',
            "// --- inlined qsa_rope_tab.inc ---\n" + (qwen4ctx / "qsa_rope_tab.inc").read_text() + "\n// --- end qsa_rope_tab.inc ---",
        )
        outputs["packages/groups/rdna_attn/kernels/gfx1151/k_qsa_iprep.s"] = normalize_gfx1151(iprep_txt)

        i8_out = tmp / "k_qsa_attn_pf_i8_kv16.s"
        subprocess.check_call(
            [sys.executable, "-I", str(qwen4ctx / "gen_qsa_attn_pf_i8.py"), "--arch", "gfx1151", "--kv16", "-o", str(i8_out)],
            stdout=subprocess.DEVNULL,
        )
        outputs["packages/groups/rdna_attn/kernels/gfx1151/k_qsa_attn_pf_i8_kv16.s"] = normalize_gfx1151(
            i8_out.read_text().replace("k_qsa_attn_pf_i8", "k_qsa_attn_pf_i8_kv16")
        )

        subprocess.check_call(
            [sys.executable, "-I", str(qwen4ctx / "gen_moedn.py"), str(moedn_dir)],
            stdout=subprocess.DEVNULL,
        )
        for src_name, dst_name in (
            ("dec_moe_dn_q5k_b128.s", "k_dec_moe_dn_q5k_b128.s"),
            ("dec_moe_dn_q6k_b128.s", "k_dec_moe_dn_q6k_b128.s"),
        ):
            outputs[f"packages/groups/rdna_moe/kernels/gfx1151/{dst_name}"] = normalize_gfx1151(
                (moedn_dir / src_name).read_text()
            )

        subprocess.check_call(
            [sys.executable, "-I", str(qwen4ctx / "gen_dec.py"), str(dec_dir)],
            stdout=subprocess.DEVNULL,
        )
        for name in ("dec_quant_q8_1", "dec_scale_silu", "dec_swiglu", "dec_hc_norm", "dec_hc_pre_mix"):
            outputs[f"packages/groups/rdna_recurrent/kernels/gfx1151/k_{name}.s"] = normalize_gfx1151(
                (dec_dir / f"{name}.s").read_text()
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
    assert len(outputs) == 10, f"Expected 10 Wave 2D-2R upstream .s files, got {len(outputs)}"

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
            print(f"FAIL: {mismatches} Wave 2D-2R .s files do not match pinned {PIN_SHA}", file=sys.stderr)
            return 1
        print(f"PASS: all {len(outputs)}/{len(outputs)} Wave 2D-2R upstream .s files match pinned {PIN_SHA} deterministically")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
