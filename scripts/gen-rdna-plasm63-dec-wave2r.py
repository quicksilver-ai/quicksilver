#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0 AND MIT
# Copyright 2026 Quicksilver Contributors (Apache-2.0)
# Generates Quicksilver Wave 2D-2R AMDGPU assembly units from ROCm/plasm 63fd4bb
# (Copyright (C) 2026 Advanced Micro Devices, Inc., MIT License).
"""Reproducibly generate or verify Wave 2D-2S gfx1151 `.s` files from ROCm/plasm 63fd4bb.

Upstream-generated / verbatim files (3, regenerated & byte-checked against pinned 63fd4bb):
  - `packages/quickgroup-rdna-attn/kernels/gfx1151/`:
    - `qsa_score.s`              (`qsa_score.s`, batched nrows>8 + flat nrows<=8 QSA indexer scorer)
    - `k_qsa_attn_pf_i8_kv16.s`  (`gen_qsa_attn_pf_i8.py --kv16`, FP16-WMMA QSA prefill attention)
  - `packages/quickgroup-rdna-recurrent/kernels/gfx1151/`:
    - `k_dec_hc_norm.s`          (`gen_dec.py`, native HC RMSNorm + optional Q8_1)

Translated via live upstream `arch/gfx1151/translate/{nasm_lite.py,plasm_isa.py}` + ROCm LLVM (3,
translated on the fly from `arch/gfx1201/engines/qwen4/kernels/*.asm` and instruction-stream checked;
fail-closed, never skipped):
  - `packages/quickgroup-rdna-matmul/kernels/gfx1151/k_lmhead_q4_0_b4_r128.s`
  - `packages/quickgroup-rdna-matmul/kernels/gfx1151/k_gemv_q8_b4_fast.s`
  - `packages/quickgroup-rdna-recurrent/kernels/gfx1151/k_delta128_b4_fast.s`

Hand-modified gfx1151 derivatives (4, explicitly marked `Modified from ROCm/plasm 63fd4bb` in
their file headers and verified on live Strix Halo hardware by `scripts/run-rdna-wave2r-hsa-parity.sh`
and `scripts/run-rdna-plasm63-lmh-screen-hsa-parity.sh`):
  - `packages/quickgroup-rdna-matmul/kernels/gfx1151/k_gemv_bf16_b4_fast.s`
  - `packages/quickgroup-rdna-matmul/kernels/gfx1151/k_gemv_q5k_b4.s`
  - `packages/quickgroup-rdna-matmul/kernels/gfx1151/k_head_pick_toph.s`
  - `packages/quickgroup-rdna-moe/kernels/gfx1151/k_router_dedup_b8.s`

Usage:
  python3 scripts/gen-rdna-plasm63-dec-wave2r.py --plasm-dir /path/to/plasm --check
  python3 scripts/gen-rdna-plasm63-dec-wave2r.py --plasm-dir /path/to/plasm --write
"""

import argparse
import hashlib
import os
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

TRANSLATED_FILES = (
    ("k_lmhead_q4_0_b4_r128", "packages/quickgroup-rdna-matmul/kernels/gfx1151/k_lmhead_q4_0_b4_r128.s"),
    ("k_gemv_q8_b4_fast", "packages/quickgroup-rdna-matmul/kernels/gfx1151/k_gemv_q8_b4_fast.s"),
    ("k_delta128_b4_fast", "packages/quickgroup-rdna-recurrent/kernels/gfx1151/k_delta128_b4_fast.s"),
)

HAND_MODIFIED_FILES = (
    "packages/quickgroup-rdna-matmul/kernels/gfx1151/k_gemv_bf16_b4_fast.s",
    "packages/quickgroup-rdna-matmul/kernels/gfx1151/k_gemv_q5k_b4.s",
    "packages/quickgroup-rdna-matmul/kernels/gfx1151/k_head_pick_toph.s",
    "packages/quickgroup-rdna-moe/kernels/gfx1151/k_router_dedup_b8.s",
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
    """Extract instruction lines from entry label through s_endpgm for translator parity check.

    Normalizes LLVM 20 True16 `.l` suffix on `v_cvt_f32_f16_e32` (identical 4-byte gfx1151 encoding
    as the LLVM 19-compatible form without `.l`).
    """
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
        s = re.sub(r"(\bv_cvt_f32_f16_e32\s+v\d+,\s*v\d+)\.l\b", r"\1", line.rstrip())
        body.append(s)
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

        outputs["packages/quickgroup-rdna-attn/kernels/gfx1151/qsa_score.s"] = normalize_gfx1151(
            (qwen4ctx / "qsa_score.s").read_text()
        )

        i8_out = tmp / "k_qsa_attn_pf_i8_kv16.s"
        subprocess.check_call(
            [sys.executable, "-I", str(qwen4ctx / "gen_qsa_attn_pf_i8.py"), "--arch", "gfx1151", "--kv16", "-o", str(i8_out)],
            stdout=subprocess.DEVNULL,
        )
        outputs["packages/quickgroup-rdna-attn/kernels/gfx1151/k_qsa_attn_pf_i8_kv16.s"] = normalize_gfx1151(
            i8_out.read_text().replace("k_qsa_attn_pf_i8", "k_qsa_attn_pf_i8_kv16")
        )

        subprocess.check_call(
            [sys.executable, "-I", str(qwen4ctx / "gen_dec.py"), str(dec_dir)],
            stdout=subprocess.DEVNULL,
        )
        outputs["packages/quickgroup-rdna-recurrent/kernels/gfx1151/k_dec_hc_norm.s"] = normalize_gfx1151(
            (dec_dir / "dec_hc_norm.s").read_text()
        )

    return outputs


def translate_via_plasm_isa(plasm_dir: Path, llvm_dir: Path, kernel_name: str) -> str:
    """Run upstream nasm_lite.py + plasm_isa.py + llvm-mc/llvm-objdump live (fail-closed)."""
    tr = plasm_dir / "arch/gfx1151/translate"
    q4 = plasm_dir / "arch/gfx1201/engines/qwen4"
    mc = llvm_dir / "llvm-mc"
    objdump = llvm_dir / "llvm-objdump"
    for tool in (mc, objdump):
        if not tool.is_file():
            raise RuntimeError(f"Required ROCm LLVM tool not found: {tool} (pass --llvm-dir)")
    with tempfile.TemporaryDirectory() as td:
        w = Path(td)
        subprocess.check_call(
            [
                sys.executable, "-I", str(tr / "nasm_lite.py"),
                f"kernels/{kernel_name}.asm", f"kernels:{plasm_dir}/toolchain/isa",
                "--bin", str(w / "k.bin"),
            ],
            cwd=q4,
            stdout=subprocess.DEVNULL,
        )
        subprocess.check_call(
            [sys.executable, "-I", str(tr / "plasm_isa.py"), "split", str(w / "k.bin"), str(w / "k.code"), str(w / "k.desc.json")],
            stdout=subprocess.DEVNULL,
        )
        (w / "k.wrap.s").write_text(f'.text\n.p2align 8\nplasm_kernel:\n.incbin "{w / "k.code"}"\n')
        subprocess.check_call(
            [str(mc), "-triple=amdgcn-amd-amdhsa", "-mcpu=gfx1201", "-mattr=+wavefrontsize32", "-filetype=obj", str(w / "k.wrap.s"), "-o", str(w / "k.wrap.o")],
            stdout=subprocess.DEVNULL,
        )
        dis = subprocess.check_output(
            [str(objdump), "-d", "--mcpu=gfx1201", "--mattr=+wavefrontsize32", str(w / "k.wrap.o")],
            text=True,
        )
        (w / "k.dis").write_text(dis)
        subprocess.check_call(
            [
                sys.executable, "-I", str(tr / "plasm_isa.py"), "translate",
                f"qwen4/{kernel_name}", str(w / "k.dis"), str(w / "k.desc.json"),
                str(w / "k.gfx11.s"), str(w / "report.json"),
            ],
            stdout=subprocess.DEVNULL,
        )
        return (w / "k.gfx11.s").read_text()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--plasm-dir", required=True, type=Path, help="Path to ROCm/plasm checkout at pinned commit")
    ap.add_argument("--llvm-dir", type=Path, default=Path(os.environ.get("LLVM", "/opt/rocm/llvm/bin")), help="Path to ROCm LLVM bin dir")
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", action="store_true", help="Verify committed .s files match generator output")
    mode.add_argument("--write", action="store_true", help="Write generated .s files into the repository")
    args = ap.parse_args()

    repo_root = Path(__file__).resolve().parent.parent
    plasm_dir = args.plasm_dir.resolve()
    outputs = generate_all(plasm_dir)
    assert len(outputs) == 3, f"Expected 3 Wave 2D-2S upstream .s files, got {len(outputs)}"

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
        # Live plasm_isa.py translation check for all 3 translated gfx1151 kernels (fail-closed, zero SKIP).
        # k_lmhead_q4_0_b4_r128 carries the exact 4-row lowest-index tie-break patch on top of upstream translation.
        for kname, rel in TRANSLATED_FILES:
            dst = repo_root / rel
            if not dst.exists():
                print(f"MISSING translated {rel}", file=sys.stderr)
                mismatches += 1
                continue
            ref_asm = translate_via_plasm_isa(plasm_dir, args.llvm_dir, kname)
            ref_body = extract_insn_body(ref_asm, "plasm_kernel")
            got_text = dst.read_text()
            got_body = extract_insn_body(got_text, kname)
            if kname == "k_lmhead_q4_0_b4_r128":
                head_txt = "\n".join(got_text.splitlines()[:10])
                if "Modified from ROCm/plasm 63fd4bb" not in head_txt:
                    print(f"MISSING 'Modified from ROCm/plasm 63fd4bb' header in {rel}", file=sys.stderr)
                    mismatches += 1
                # Strip exactly the 4 tie-break insertions (4 lines each) after v_cmp_gt_f32_e32 vcc_lo, vA, vB
                stripped = []
                i = 0
                patches = 0
                while i < len(got_body):
                    if (
                        i + 4 < len(got_body)
                        and got_body[i].strip().startswith("v_cmp_gt_f32_e32 vcc_lo, ")
                        and got_body[i + 1].strip().startswith("v_cmp_eq_f32_e64 s29, ")
                        and got_body[i + 2].strip().startswith("v_cmp_lt_u32_e64 s30, ")
                        and got_body[i + 3].strip() == "s_and_b32 s29, s29, s30"
                        and got_body[i + 4].strip() == "s_or_b32 vcc_lo, vcc_lo, s29"
                        and got_body[i].strip().split("vcc_lo, ", 1)[1] == got_body[i + 1].strip().split("s29, ", 1)[1]
                    ):
                        stripped.append(got_body[i])
                        i += 5
                        patches += 1
                        continue
                    stripped.append(got_body[i])
                    i += 1
                if patches != 4 or stripped != ref_body:
                    print(
                        f"MISMATCH {rel} vs live plasm_isa.py + 4 tie-break patches "
                        f"(patches={patches}, {len(stripped)} vs {len(ref_body)} insns)",
                        file=sys.stderr,
                    )
                    mismatches += 1
            elif ref_body != got_body:
                print(f"MISMATCH {rel} vs live plasm_isa.py translation ({len(got_body)} vs {len(ref_body)} insns)", file=sys.stderr)
                mismatches += 1
        # Verify all 4 hand-modified gfx1151 files carry explicit Modified provenance headers.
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
            print(f"FAIL: {mismatches} Wave 2D-2S check failures against pinned {PIN_SHA}", file=sys.stderr)
            return 1
        print(
            f"PASS: all {len(outputs)}/{len(outputs)} Wave 2D-2S upstream .s files + "
            f"{len(TRANSLATED_FILES)}/{len(TRANSLATED_FILES)} live plasm_isa.py translations "
            f"({', '.join(k for k, _ in TRANSLATED_FILES)}) + "
            f"{len(HAND_MODIFIED_FILES)}/{len(HAND_MODIFIED_FILES)} hand-modified headers match pinned {PIN_SHA}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
