#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0 AND MIT
# Copyright 2026 Quicksilver Contributors (Apache-2.0)
# Generates Quicksilver Wave 2D-2R AMDGPU assembly units from ROCm/plasm 63fd4bb
# (Copyright (C) 2026 Advanced Micro Devices, Inc., MIT License).
"""Reproducibly generate or verify Wave 2D-2R gfx1151 `.s` files from ROCm/plasm 63fd4bb.

Upstream-generated / verbatim files (4, regenerated & byte-checked against pinned 63fd4bb):
  - `packages/groups/rdna_attn/kernels/gfx1151/`:
    - `qsa_score.s`              (`qsa_score.s`, batched nrows>8 + flat nrows<=8 QSA indexer scorer)
    - `k_qsa_iprep.s`            (`qsa_iprep.s` with inlined `qsa_rope{,_tab}.inc`, QSA indexer prep + pool)
    - `k_qsa_attn_pf_i8_kv16.s`  (`gen_qsa_attn_pf_i8.py --kv16`, FP16-WMMA QSA prefill attention)
  - `packages/groups/rdna_recurrent/kernels/gfx1151/`:
    - `k_dec_hc_norm.s`          (`gen_dec.py`, native HC RMSNorm + optional Q8_1)

Translated via upstream `arch/gfx1151/translate/plasm_isa.py` (1, instruction stream checked
against `build/isa/work/qwen4/k_delta128_b4_fast/k.gfx11.s` when present):
  - `packages/groups/rdna_recurrent/kernels/gfx1151/k_delta128_b4_fast.s`

Hand-modified gfx1151 derivatives (6, explicitly marked `Modified from ROCm/plasm 63fd4bb` in
their file headers and verified on live Strix Halo hardware by `scripts/run-rdna-wave2r-hsa-parity.sh`
and `scripts/run-rdna-plasm63-lmh-screen-hsa-parity.sh`):
  - `packages/groups/rdna_attn/kernels/gfx1151/k_qsa_combine_q8.s`
  - `packages/groups/rdna_matmul/kernels/gfx1151/k_gemv_bf16_b4_fast.s`
  - `packages/groups/rdna_matmul/kernels/gfx1151/k_gemv_q5k_b4.s`
  - `packages/groups/rdna_matmul/kernels/gfx1151/k_head_pick_toph.s`
  - `packages/groups/rdna_moe/kernels/gfx1151/k_router_dedup_b8.s`
  - `packages/groups/rdna_recurrent/kernels/gfx1151/k_gdn_norm_gate_q8.s`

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

HAND_MODIFIED_FILES = (
    "packages/groups/rdna_attn/kernels/gfx1151/k_qsa_combine_q8.s",
    "packages/groups/rdna_matmul/kernels/gfx1151/k_gemv_bf16_b4_fast.s",
    "packages/groups/rdna_matmul/kernels/gfx1151/k_gemv_q5k_b4.s",
    "packages/groups/rdna_matmul/kernels/gfx1151/k_head_pick_toph.s",
    "packages/groups/rdna_moe/kernels/gfx1151/k_router_dedup_b8.s",
    "packages/groups/rdna_recurrent/kernels/gfx1151/k_gdn_norm_gate_q8.s",
)


def normalize_gfx1151(asm_text: str) -> str:
    out = re.sub(r"^[ \t]*\.amdhsa_forward_progress[ \t]+1[ \t]*\n", "", asm_text, flags=re.MULTILINE)
    add = "".join(line for line in REQ_FP_LINES if line.strip() not in out)
    if add:
        if ".end_amdhsa_kernel" not in out:
            raise RuntimeError("Missing .end_amdhsa_kernel in gfx1151 asm")
        out = out.replace(".end_amdhsa_kernel", add + ".end_amdhsa_kernel", 1)
    return out


def extract_insn_body(asm_text: str, entry_label: str) -> list[str]:
    """Extract instruction lines from entry label through s_endpgm for translator parity check."""
    lines = asm_text.splitlines()
    start = None
    for i, line in enumerate(lines):
        if line.strip() == f"{entry_label}:":
            start = i + 1
            break
    if start is None:
        raise RuntimeError(f"Missing entry label {entry_label}:")
    body: list[str] = []
    for line in lines[start:]:
        body.append(line.rstrip())
        if line.strip() == "s_endpgm":
            return body
    raise RuntimeError(f"Missing s_endpgm after {entry_label}:")


def generate_all(plasm_dir: Path) -> dict[str, str]:
    head = subprocess.check_output(["git", "-C", str(plasm_dir), "rev-parse", "HEAD"], text=True).strip()
    if head != PIN_SHA:
        raise RuntimeError(f"Expected ROCm/plasm HEAD {PIN_SHA}, got {head}")

    qwen4ctx = plasm_dir / "arch/gfx1151/engines/qwen4ctx"
    outputs: dict[str, str] = {}

    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        dec_dir = tmp / "dec"
        dec_dir.mkdir()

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
            [sys.executable, "-I", str(qwen4ctx / "gen_dec.py"), str(dec_dir)],
            stdout=subprocess.DEVNULL,
        )
        outputs["packages/groups/rdna_recurrent/kernels/gfx1151/k_dec_hc_norm.s"] = normalize_gfx1151(
            (dec_dir / "dec_hc_norm.s").read_text()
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
    plasm_dir = args.plasm_dir.resolve()
    outputs = generate_all(plasm_dir)
    assert len(outputs) == 4, f"Expected 4 Wave 2D-2R upstream .s files, got {len(outputs)}"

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
        # Verify plasm_isa.py-translated k_delta128_b4_fast.s instruction stream when translated artifact exists.
        translated_ref = plasm_dir / "arch/gfx1151/build/isa/work/qwen4/k_delta128_b4_fast/k.gfx11.s"
        delta_dst = repo_root / "packages/groups/rdna_recurrent/kernels/gfx1151/k_delta128_b4_fast.s"
        if translated_ref.exists():
            ref_body = extract_insn_body(translated_ref.read_text(), "plasm_kernel")
            got_body = extract_insn_body(delta_dst.read_text(), "k_delta128_b4_fast")
            if ref_body != got_body:
                print("MISMATCH packages/groups/rdna_recurrent/kernels/gfx1151/k_delta128_b4_fast.s vs plasm_isa.py output", file=sys.stderr)
                mismatches += 1
        else:
            print(f"SKIP: k_delta128_b4_fast translated artifact not present at {translated_ref}")
        # Verify all 6 hand-modified gfx1151 files carry explicit Modified provenance headers.
        for rel in HAND_MODIFIED_FILES:
            p = repo_root / rel
            if not p.exists():
                print(f"MISSING hand-modified {rel}", file=sys.stderr)
                mismatches += 1
                continue
            head_txt = "\n".join(p.read_text().splitlines()[:10])
            if "Modified from ROCm/plasm 63fd4bb" not in head_txt:
                print(f"MISSING 'Modified from ROCm/plasm 63fd4bb' header in {rel}", file=sys.stderr)
                mismatches += 1

        if mismatches:
            print(f"FAIL: {mismatches} Wave 2D-2R check failures against pinned {PIN_SHA}", file=sys.stderr)
            return 1
        extra = " + 1 plasm_isa.py-translated (k_delta128_b4_fast)" if translated_ref.exists() else ""
        print(
            f"PASS: all {len(outputs)}/{len(outputs)} Wave 2D-2R upstream .s files{extra} + "
            f"{len(HAND_MODIFIED_FILES)}/{len(HAND_MODIFIED_FILES)} hand-modified headers match pinned {PIN_SHA}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
