#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0 AND MIT
# Copyright 2026 Quicksilver Contributors (Apache-2.0)
# Generates Quicksilver Wave 1B AMDGPU assembly units from ROCm/plasm 63fd4bb
# (Copyright (C) 2026 Advanced Micro Devices, Inc., MIT License).
"""Reproducibly generate or verify all 24 Wave 1B ROCm/plasm 63fd4bb auxiliary prefill & KV16 QSA `.s` files.

Covers:
  - `packages/groups/rdna_recurrent` (13 units: 8 `gfx1151`, 5 `gfx1201`):
    - `gfx1151`: `pf_gdn_scan_h`, `pf_conv_c`, `pf_hc_cn`, `pf_hc_silu`,
      `pf_misc_{ple_gate,ple_conv,rowdot,rowcopy}`
    - `gfx1201`: `pf_conv_c`, `pf_misc_{ple_gate,ple_conv,rowdot,rowcopy}`
  - `packages/groups/rdna_attn` (11 units: 6 `gfx1151`, 5 `gfx1201`):
    - `gfx1151`: `pf_qsa_fattn_kv16`, `k_qsa_attn_pf_i8_kv16`,
      `qsa_qk_rope_kv16`, `qsa_attn_kv16`, `qsa_attn_pf_kv16`, `pf_misc_attn_dense`
    - `gfx1201`: `k_qsa_attn_pf_i8_kv16`, `qsa_qk_rope_kv16`, `qsa_attn_kv16`,
      `qsa_attn_pf_kv16`, `pf_misc_attn_dense`

Transformations applied deterministically from pinned `ROCm/plasm` `63fd4bb`:
  - `gfx1151`: remove `.amdhsa_forward_progress 1` (matches `GFX1151_SPEC.fwd_progress = 0`);
    ensure the 4 `GFX1151_SPEC` precise-FP `.amdhsa_*` lines are present before `.end_amdhsa_kernel`.
  - `qsa_*_kv16`: prepend `.set QSA_KV_F16, 1`, inline `.include "qsa_rope*.inc"` for standalone
    assembly without include flags, and suffix entry symbols with `_kv16` (`k_qsa_qk_rope_kv16`,
    `k_qsa_attn_kv16`, `k_qsa_attn_pf_kv16`) so F16-KV and F32-KV kernels coexist in one HSACO.
  - `gfx1201`: generated via upstream `gen_pf.py --arch gfx1201`, `gen_qsa_attn_pf_i8.py --arch gfx1201`,
    and `gfx12_asm.py` (without `gfx1151`-only `.amdhsa_ieee_mode` / `.amdhsa_dx10_clamp`).

Usage:
  python3 scripts/gen-rdna-plasm63-pf-aux.py --plasm-dir /path/to/plasm --check
  python3 scripts/gen-rdna-plasm63-pf-aux.py --plasm-dir /path/to/plasm --write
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

GEN_PF_RECURRENT_G11 = [
    "pf_gdn_scan_h",
    "pf_conv_c",
    "pf_misc_ple_gate",
    "pf_misc_ple_conv",
    "pf_misc_rowdot",
    "pf_misc_rowcopy",
]

GEN_PF_RECURRENT_G12 = [
    "pf_conv_c",
    "pf_misc_ple_gate",
    "pf_misc_ple_conv",
    "pf_misc_rowdot",
    "pf_misc_rowcopy",
]

GEN_PF_HC_G11 = [
    "pf_hc_cn",
    "pf_hc_silu",
]

QSA_KV16_SPECS = [
    ("qsa_qk_rope.s", "qsa_qk_rope_kv16.s", "k_qsa_qk_rope", "k_qsa_qk_rope_kv16"),
    ("qsa_attn.s", "qsa_attn_kv16.s", "k_qsa_attn", "k_qsa_attn_kv16"),
    ("qsa_attn_pf.s", "qsa_attn_pf_kv16.s", "k_qsa_attn_pf", "k_qsa_attn_pf_kv16"),
]


def normalize_gfx1151(asm_text: str) -> str:
    # Match GFX1151_SPEC.fwd_progress = 0 (LLVM defaults forward_progress to 0 when omitted)
    out = re.sub(r"^[ \t]*\.amdhsa_forward_progress[ \t]+1[ \t]*\n", "", asm_text, flags=re.MULTILINE)
    if ".amdhsa_ieee_mode" not in out:
        if ".end_amdhsa_kernel" not in out:
            raise RuntimeError("Missing .end_amdhsa_kernel in gfx1151 asm")
        out = out.replace(".end_amdhsa_kernel", PRECISE_FP_LINES + ".end_amdhsa_kernel", 1)
    return out


def inline_includes(asm_text: str, qwen4ctx_dir: Path) -> str:
    def repl(m: re.Match) -> str:
        inc_path = qwen4ctx_dir / m.group(1)
        return f"// --- inlined {m.group(1)} ---\n" + inc_path.read_text() + f"\n// --- end {m.group(1)} ---\n"

    return re.sub(r'^[ \t]*\.include[ \t]+"([^"]+)"[ \t]*$', repl, asm_text, flags=re.MULTILINE)


def make_qsa_kv16(src_path: Path, qwen4ctx_dir: Path, old_sym: str, new_sym: str) -> str:
    txt = src_path.read_text()
    txt = inline_includes(txt, qwen4ctx_dir)
    # Rename entry symbol & end label cleanly while preserving internal labels
    txt = txt.replace(f".L{old_sym}_end", f".L{new_sym}_end")
    txt = re.sub(rf"\b{re.escape(old_sym)}\b", new_sym, txt)
    txt = ".set QSA_KV_F16, 1\n" + txt
    return normalize_gfx1151(txt)


def generate_all(plasm_dir: Path) -> dict[str, str]:
    head = subprocess.check_output(["git", "-C", str(plasm_dir), "rev-parse", "HEAD"], text=True).strip()
    if head != PIN_SHA:
        raise RuntimeError(f"Expected ROCm/plasm HEAD {PIN_SHA}, got {head}")

    qwen4ctx = plasm_dir / "arch/gfx1151/engines/qwen4ctx"
    outputs: dict[str, str] = {}

    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        g11_pf = tmp / "g11_pf"
        g12_pf = tmp / "g12_pf"
        g11_hc = tmp / "g11_hc"
        g11_pf.mkdir()
        g12_pf.mkdir()
        g11_hc.mkdir()

        subprocess.check_call([sys.executable, "-I", str(qwen4ctx / "gen_pf.py"), str(g11_pf)], stdout=subprocess.DEVNULL)
        subprocess.check_call([sys.executable, "-I", str(qwen4ctx / "gen_pf.py"), "--arch", "gfx1201", str(g12_pf)], stdout=subprocess.DEVNULL)
        subprocess.check_call([sys.executable, "-I", str(qwen4ctx / "gen_pf_hc.py"), str(g11_hc)], stdout=subprocess.DEVNULL)

        # 1. rdna_recurrent gfx1151 (8 units)
        for name in GEN_PF_RECURRENT_G11:
            rel = f"packages/groups/rdna_recurrent/kernels/gfx1151/{name}.s"
            outputs[rel] = normalize_gfx1151((g11_pf / f"{name}.s").read_text())
        for name in GEN_PF_HC_G11:
            rel = f"packages/groups/rdna_recurrent/kernels/gfx1151/{name}.s"
            outputs[rel] = normalize_gfx1151((g11_hc / f"{name}.s").read_text())

        # 2. rdna_recurrent gfx1201 (5 units)
        for name in GEN_PF_RECURRENT_G12:
            rel = f"packages/groups/rdna_recurrent/kernels/gfx1201/{name}.s"
            outputs[rel] = (g12_pf / f"{name}.s").read_text()

        # 3. rdna_attn gfx1151 (6 units)
        fattn_out = tmp / "pf_qsa_fattn_kv16.s"
        subprocess.check_call([sys.executable, "-I", str(qwen4ctx / "gen_pf_qsa_fattn.py"), "--kv16", str(fattn_out)], stdout=subprocess.DEVNULL)
        outputs["packages/groups/rdna_attn/kernels/gfx1151/pf_qsa_fattn_kv16.s"] = normalize_gfx1151(fattn_out.read_text())

        outputs["packages/groups/rdna_attn/kernels/gfx1151/pf_misc_attn_dense.s"] = normalize_gfx1151(
            (g11_pf / "pf_misc_attn_dense.s").read_text()
        )
        outputs["packages/groups/rdna_attn/kernels/gfx1201/pf_misc_attn_dense.s"] = (
            g12_pf / "pf_misc_attn_dense.s"
        ).read_text()

        i8_g11 = tmp / "k_qsa_attn_pf_i8_kv16.gfx1151.s"
        i8_g12 = tmp / "k_qsa_attn_pf_i8_kv16.gfx1201.s"
        subprocess.check_call(
            [sys.executable, "-I", str(qwen4ctx / "gen_qsa_attn_pf_i8.py"), "--kv16", "--arch", "gfx1151", "-o", str(i8_g11)],
            stdout=subprocess.DEVNULL,
        )
        subprocess.check_call(
            [sys.executable, "-I", str(qwen4ctx / "gen_qsa_attn_pf_i8.py"), "--kv16", "--arch", "gfx1201", "-o", str(i8_g12)],
            stdout=subprocess.DEVNULL,
        )
        i8_g11_txt = re.sub(r"\bk_qsa_attn_pf_i8\b", "k_qsa_attn_pf_i8_kv16", i8_g11.read_text()).replace(
            ".Lk_qsa_attn_pf_i8_end", ".Lk_qsa_attn_pf_i8_kv16_end"
        )
        i8_g12_txt = re.sub(r"\bk_qsa_attn_pf_i8\b", "k_qsa_attn_pf_i8_kv16", i8_g12.read_text()).replace(
            ".Lk_qsa_attn_pf_i8_end", ".Lk_qsa_attn_pf_i8_kv16_end"
        )
        outputs["packages/groups/rdna_attn/kernels/gfx1151/k_qsa_attn_pf_i8_kv16.s"] = normalize_gfx1151(i8_g11_txt)
        outputs["packages/groups/rdna_attn/kernels/gfx1201/k_qsa_attn_pf_i8_kv16.s"] = i8_g12_txt

        # 4. QSA KV16 dual-chip (6 units: 3 gfx1151 + 3 gfx1201)
        for src_name, dst_name, old_sym, new_sym in QSA_KV16_SPECS:
            g11_txt = make_qsa_kv16(qwen4ctx / src_name, qwen4ctx, old_sym, new_sym)
            outputs[f"packages/groups/rdna_attn/kernels/gfx1151/{dst_name}"] = g11_txt
            g11_tmp = tmp / f"g11_{dst_name}"
            g12_tmp = tmp / f"g12_{dst_name}"
            g11_tmp.write_text(g11_txt)
            subprocess.check_call(
                [sys.executable, "-I", str(qwen4ctx / "gfx12_asm.py"), str(g11_tmp), str(g12_tmp)],
                stdout=subprocess.DEVNULL,
            )
            outputs[f"packages/groups/rdna_attn/kernels/gfx1201/{dst_name}"] = g12_tmp.read_text()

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
    assert len(outputs) == 24, f"Expected 24 Wave 1B .s files, got {len(outputs)}"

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
            print(f"FAIL: {mismatches} Wave 1B .s files do not match pinned {PIN_SHA}", file=sys.stderr)
            return 1
        print(f"PASS: all {len(outputs)}/{len(outputs)} Wave 1B .s files match pinned {PIN_SHA} deterministically")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
