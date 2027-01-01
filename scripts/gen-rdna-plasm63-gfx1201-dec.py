#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0 AND MIT
# Copyright 2026 Quicksilver Contributors (Apache-2.0)
# Verifies the 8 hand-written ROCm/plasm 63fd4bb gfx1201 decode `.s` kernels
# (Copyright (C) 2026 Advanced Micro Devices, Inc., MIT License) against pinned upstream.
"""Verify assembled `.text` fidelity of the 8 ROCm/plasm 63fd4bb gfx1201 decode kernels.

Covers:
  - `packages/quickgroup-rdna-matmul/kernels/gfx1201/` (4):
      `k_gemv_q4_0_b4_fast.s`, `k_gemv_q8_b4_fast.s`, `k_gemv_q8_b4_k8192.s`, `k_lmhead_q4_0_b4_r128.s`
  - `packages/quickgroup-rdna-moe/kernels/gfx1201/` (1):
      `k_router_dedup_b8.s`
  - `packages/quickgroup-rdna-recurrent/kernels/gfx1201/` (3):
      `k_hc_comb_norm.s`, `k_hc_norm.s`, `k_delta128_b4_fast.s`

(The 9th gfx1201 kernel, `packages/quickgroup-rdna-recurrent/kernels/gfx1201/pf_misc_mtp_pack.s`,
is generated & byte-checked by `scripts/gen-rdna-plasm63-pf-aux.py --check`.)

6 of 8 decode kernels assemble to byte-identical `.text` against `ROCm/plasm@63fd4bb`'s
NASM binary output (`nasm -f bin -Itoolchain/isa/ -Iarch/gfx1201/runtime/`). `k_lmhead_q4_0_b4_r128.s`
adds the 4-row strict lowest-index-wins tie-break (plus GFX12 `s_wait_alu depctr_sa_sdst(0)` hazards)
with zero other instruction diffs against upstream. `k_delta128_b4_fast.s`
expands its 134 same-bank VOPD dual-issue pairs (`v_dual_{mul,fmac}_f32`) 1:1 into their constituent
VALU instructions (`v_{mul,fmac}_f32_e32`) for ROCm LLVM `llvm-mc` compatibility (zero other
instruction differences across all 524 instructions).

Usage:
  python3 scripts/gen-rdna-plasm63-gfx1201-dec.py --plasm-dir /path/to/plasm --check
"""

import argparse
import difflib
import hashlib
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

PIN_SHA = "63fd4bb1407148209e4ceb8939e872fa95b6218f"

# (repo_rel_path, upstream_asm_rel_path, mode: "exact" | "vopd" | "tie_break_b4")
KERNELS = [
    ("packages/quickgroup-rdna-matmul/kernels/gfx1201/k_gemv_q4_0_b4_fast.s", "arch/gfx1201/engines/qwen4/kernels/k_gemv_q4_0_b4_fast.asm", "exact"),
    ("packages/quickgroup-rdna-matmul/kernels/gfx1201/k_gemv_q8_b4_fast.s", "arch/gfx1201/engines/qwen4/kernels/k_gemv_q8_b4_fast.asm", "exact"),
    ("packages/quickgroup-rdna-matmul/kernels/gfx1201/k_gemv_q8_b4_k8192.s", "arch/gfx1201/engines/qwen4/kernels/k_gemv_q8_b4_k8192.asm", "exact"),
    ("packages/quickgroup-rdna-matmul/kernels/gfx1201/k_lmhead_q4_0_b4_r128.s", "arch/gfx1201/engines/qwen4/kernels/k_lmhead_q4_0_b4_r128.asm", "tie_break_b4"),
    ("packages/quickgroup-rdna-moe/kernels/gfx1201/k_router_dedup_b8.s", "arch/gfx1201/engines/qwen4/kernels/k_router_dedup_b8.asm", "exact"),
    ("packages/quickgroup-rdna-recurrent/kernels/gfx1201/k_hc_comb_norm.s", "arch/gfx1201/engines/qwen4/kernels/k_hc_comb_norm.asm", "exact"),
    ("packages/quickgroup-rdna-recurrent/kernels/gfx1201/k_hc_norm.s", "arch/gfx1201/engines/qwen4/kernels/k_hc_norm.asm", "exact"),
    ("packages/quickgroup-rdna-recurrent/kernels/gfx1201/k_delta128_b4_fast.s", "arch/gfx1201/engines/qwen4/kernels/k_delta128_b4_fast.asm", "vopd"),
]


def strip_tie_break_b4(insns: list[str]) -> tuple[list[str], int]:
    """Verify and strip the exact 4-row lowest-index-wins tie-break patch from disassembled gfx1201 insns."""
    out: list[str] = []
    i = 0
    found = 0
    while i < len(insns):
        # Expected patch immediately after `v_cmp_gt_f32_e32 vcc_lo, vA, vB`:
        #   v_cmp_eq_f32_e64 s29, vA, vB
        #   v_cmp_lt_u32_e64 s30, vC, vD
        #   s_and_b32 s29, s29, s30
        #   s_wait_alu depctr_sa_sdst(0)
        #   s_or_b32 vcc_lo, vcc_lo, s29
        #   s_wait_alu depctr_sa_sdst(0)
        if (
            i + 6 < len(insns)
            and insns[i].startswith("v_cmp_gt_f32_e32 vcc_lo, ")
            and insns[i + 1].startswith("v_cmp_eq_f32_e64 s29, ")
            and insns[i + 2].startswith("v_cmp_lt_u32_e64 s30, ")
            and insns[i + 3] == "s_and_b32 s29, s29, s30"
            and insns[i + 4] == "s_wait_alu depctr_sa_sdst(0)"
            and insns[i + 5] == "s_or_b32 vcc_lo, vcc_lo, s29"
            and insns[i + 6] == "s_wait_alu depctr_sa_sdst(0)"
        ):
            # Also require v_cmp_eq_f32 operands to match v_cmp_gt_f32 operands exactly
            gt_ops = insns[i].split("vcc_lo, ", 1)[1]
            eq_ops = insns[i + 1].split("s29, ", 1)[1]
            if gt_ops == eq_ops:
                out.append(insns[i])
                i += 7
                found += 1
                continue
        out.append(insns[i])
        i += 1
    return out, found


def disasm_normalized(raw_bytes: bytes, llvm_bin: Path, expand_vopd: bool) -> tuple[list[str], int]:
    """Disassemble raw GFX12 code bytes via llvm-mc and optionally expand VOPD pairs 1:1."""
    b = raw_bytes
    while len(b) >= 4 and b[-4:] == b"\x00\x00\x00\x00":
        b = b[:-4]
    hex_in = " ".join(f"0x{x:02x}" for x in b)
    out = subprocess.check_output(
        [str(llvm_bin / "llvm-mc"), "-disassemble", "-triple=amdgcn-amd-amdhsa", "-mcpu=gfx1201", "-mattr=+wavefrontsize32"],
        input=hex_in,
        text=True,
    )
    insns: list[str] = []
    vopd_expanded = 0
    for line in out.splitlines():
        s = re.sub(r"\s+", " ", line.strip())
        if not s or s.startswith("."):
            continue
        if "invalid" in s.lower() or "<unknown>" in s.lower():
            raise RuntimeError(f"Invalid instruction in disassembly: {s}")
        s = re.sub(r"(s_cbranch_\w+)\s+-?\d+", r"\1 <REL>", s)
        if expand_vopd and " :: " in s:
            lhs, rhs = s.split(" :: ", 1)
            for part in (lhs.strip(), rhs.strip()):
                m = re.match(r"v_dual_(mul|fmac)_f32\s+(.*)", part)
                if not m:
                    raise RuntimeError(f"Unexpected VOPD instruction: {part}")
                insns.append(f"v_{m.group(1)}_f32_e32 {m.group(2)}")
            vopd_expanded += 1
        else:
            insns.append(s)
    return insns, vopd_expanded


def extract_text_bytes(obj_path: Path, llvm_bin: Path) -> bytes:
    with tempfile.NamedTemporaryFile(suffix=".bin", delete=False) as tf:
        out_bin = Path(tf.name)
    try:
        subprocess.check_call(
            [str(llvm_bin / "llvm-objcopy"), "--dump-section", f".text={out_bin}", str(obj_path)],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        return out_bin.read_bytes()
    finally:
        out_bin.unlink(missing_ok=True)


def check_all(repo: Path, plasm_dir: Path, llvm_bin: Path) -> int:
    head = subprocess.check_output(["git", "-C", str(plasm_dir), "rev-parse", "HEAD"], text=True).strip()
    if head != PIN_SHA:
        print(f"ERROR: expected ROCm/plasm HEAD {PIN_SHA}, got {head}", file=sys.stderr)
        return 1

    isa_inc = plasm_dir / "toolchain/isa"
    rt_inc = plasm_dir / "arch/gfx1201/runtime"
    if not isa_inc.is_dir() or not rt_inc.is_dir():
        print(f"ERROR: missing {isa_inc} or {rt_inc}", file=sys.stderr)
        return 1

    failures = 0
    exact_count = 0
    with tempfile.TemporaryDirectory(prefix="qs-g12-check-") as td:
        tmp = Path(td)
        for rel, up_rel, mode in KERNELS:
            local_s = repo / rel
            up_asm = plasm_dir / up_rel
            if not local_s.exists():
                print(f"FAIL missing local {rel}", file=sys.stderr)
                failures += 1
                continue
            if not up_asm.exists():
                print(f"FAIL missing upstream {up_rel}", file=sys.stderr)
                failures += 1
                continue

            name = local_s.stem
            local_o = tmp / f"{name}.local.o"
            up_bin = tmp / f"{name}.up.bin"

            subprocess.check_call(
                [
                    str(llvm_bin / "llvm-mc"),
                    "-triple=amdgcn-amd-amdhsa",
                    "-mcpu=gfx1201",
                    "-mattr=+wavefrontsize32",
                    "-filetype=obj",
                    str(local_s),
                    "-o",
                    str(local_o),
                ],
                stderr=subprocess.PIPE,
            )
            local_text = extract_text_bytes(local_o, llvm_bin)

            subprocess.check_call(
                [
                    "nasm",
                    "-f",
                    "bin",
                    f"-I{isa_inc}/",
                    f"-I{rt_inc}/",
                    f"-I{up_asm.parent}/",
                    str(up_asm),
                    "-o",
                    str(up_bin),
                ],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
            )
            up_raw = up_bin.read_bytes()
            # Upstream asm_gfx12.py emits a 64-byte AMDHSA kernel descriptor followed by `.text` (padded to 256 B).
            if len(up_raw) < 256:
                print(f"FAIL {name}: upstream binary too small ({len(up_raw)} B)", file=sys.stderr)
                failures += 1
                continue
            if mode == "exact":
                if local_text == up_raw[256 : 256 + len(local_text)]:
                    exact_count += 1
                    h = hashlib.sha256(local_text).hexdigest()[:16]
                    print(f"PASS {name:<28s} exact .text match ({len(local_text):5d} B, sha256={h})")
                else:
                    print(
                        f"FAIL {name:<28s} .text mismatch (local={len(local_text)} B, up_raw={len(up_raw)} B)",
                        file=sys.stderr,
                    )
                    failures += 1
            elif mode == "tie_break_b4":
                up_insns, _ = disasm_normalized(up_raw[256:], llvm_bin, expand_vopd=False)
                loc_insns, _ = disasm_normalized(local_text, llvm_bin, expand_vopd=False)
                stripped, n_patches = strip_tie_break_b4(loc_insns)
                if n_patches == 4 and stripped == up_insns:
                    print(
                        f"PASS {name:<28s} exact upstream + 4 verified lowest-index tie-break patches "
                        f"({len(loc_insns)} insns, 0 other diffs)"
                    )
                else:
                    diff = list(difflib.unified_diff(up_insns, stripped, n=1))
                    print(
                        f"FAIL {name:<28s} tie-break patch mismatch (patches={n_patches}, expected=4, diff_lines={len(diff)})",
                        file=sys.stderr,
                    )
                    for dl in diff[:20]:
                        print("  " + dl, file=sys.stderr)
                    failures += 1
            else:
                # Verify exact 1:1 VOPD dual-issue expansion (zero other instruction diffs).
                up_insns, n_vopd = disasm_normalized(up_raw[256:], llvm_bin, expand_vopd=True)
                loc_insns, _ = disasm_normalized(local_text, llvm_bin, expand_vopd=False)
                if up_insns == loc_insns:
                    print(
                        f"PASS {name:<28s} exact 1:1 VOPD expansion ({n_vopd} VOPD pairs -> "
                        f"{len(loc_insns)} insns, 0 other diffs)"
                    )
                else:
                    diff = list(difflib.unified_diff(up_insns, loc_insns, n=1))
                    print(f"FAIL {name:<28s} instruction mismatch ({len(diff)} diff lines)", file=sys.stderr)
                    for dl in diff[:20]:
                        print("  " + dl, file=sys.stderr)
                    failures += 1

    print(f"SUMMARY: {exact_count}/6 exact .text match + 1 verified tie-break patch + 1 verified 1:1 VOPD expansion, {failures} failures")
    return 1 if failures else 0


def default_llvm_bin() -> Path:
    if env := os.environ.get("LLVM"):
        return Path(env)
    for cand in ("/opt/rocm/llvm/bin", "/usr/lib/llvm-21/bin", "/usr/lib/llvm-20/bin", "/usr/lib/llvm-19/bin", "/usr/bin"):
        if (Path(cand) / "llvm-mc").exists():
            return Path(cand)
    return Path("/opt/rocm/llvm/bin")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--plasm-dir", required=True, type=Path)
    ap.add_argument("--llvm-bin", default=default_llvm_bin(), type=Path)
    ap.add_argument("--check", action="store_true", required=True)
    args = ap.parse_args()
    repo = Path(__file__).resolve().parent.parent
    return check_all(repo, args.plasm_dir, args.llvm_bin)


if __name__ == "__main__":
    raise SystemExit(main())
