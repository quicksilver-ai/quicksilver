#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0 AND MIT
# Copyright 2026 Quicksilver Contributors (Apache-2.0)
# Verifies the 8 hand-written ROCm/plasm 63fd4bb gfx1201 decode `.s` kernels
# (Copyright (C) 2026 Advanced Micro Devices, Inc., MIT License) against pinned upstream.
"""Verify assembled `.text` fidelity of the 8 ROCm/plasm 63fd4bb gfx1201 decode kernels.

Covers:
  - `packages/groups/rdna_matmul/kernels/gfx1201/` (4):
      `k_gemv_q4_0_b4_fast.s`, `k_gemv_q8_b4_fast.s`, `k_gemv_q8_b4_k8192.s`, `k_lmhead_q4_0_b4_r128.s`
  - `packages/groups/rdna_moe/kernels/gfx1201/` (1):
      `k_router_dedup_b8.s`
  - `packages/groups/rdna_recurrent/kernels/gfx1201/` (3):
      `k_hc_comb_norm.s`, `k_hc_norm.s`, `k_delta128_b4_fast.s`

(The 9th gfx1201 kernel, `packages/groups/rdna_recurrent/kernels/gfx1201/pf_misc_mtp_pack.s`,
is generated & byte-checked by `scripts/gen-rdna-plasm63-pf-aux.py --check`.)

7 of 8 decode kernels assemble to byte-identical `.text` against `ROCm/plasm@63fd4bb`'s
NASM binary output (`nasm -f bin -Itoolchain/isa/ -Iarch/gfx1201/runtime/`). `k_delta128_b4_fast.s`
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

# (repo_rel_path, upstream_asm_rel_path, allow_vopd_split_delta_bytes)
KERNELS = [
    ("packages/groups/rdna_matmul/kernels/gfx1201/k_gemv_q4_0_b4_fast.s", "arch/gfx1201/engines/qwen4/kernels/k_gemv_q4_0_b4_fast.asm", 0),
    ("packages/groups/rdna_matmul/kernels/gfx1201/k_gemv_q8_b4_fast.s", "arch/gfx1201/engines/qwen4/kernels/k_gemv_q8_b4_fast.asm", 0),
    ("packages/groups/rdna_matmul/kernels/gfx1201/k_gemv_q8_b4_k8192.s", "arch/gfx1201/engines/qwen4/kernels/k_gemv_q8_b4_k8192.asm", 0),
    ("packages/groups/rdna_matmul/kernels/gfx1201/k_lmhead_q4_0_b4_r128.s", "arch/gfx1201/engines/qwen4/kernels/k_lmhead_q4_0_b4_r128.asm", 0),
    ("packages/groups/rdna_moe/kernels/gfx1201/k_router_dedup_b8.s", "arch/gfx1201/engines/qwen4/kernels/k_router_dedup_b8.asm", 0),
    ("packages/groups/rdna_recurrent/kernels/gfx1201/k_hc_comb_norm.s", "arch/gfx1201/engines/qwen4/kernels/k_hc_comb_norm.asm", 0),
    ("packages/groups/rdna_recurrent/kernels/gfx1201/k_hc_norm.s", "arch/gfx1201/engines/qwen4/kernels/k_hc_norm.asm", 0),
    ("packages/groups/rdna_recurrent/kernels/gfx1201/k_delta128_b4_fast.s", "arch/gfx1201/engines/qwen4/kernels/k_delta128_b4_fast.asm", 4),
]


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
        for rel, up_rel, expected_delta in KERNELS:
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
            up_text = up_raw[256 : 256 + len(local_text) - expected_delta]
            # Strip trailing 4-byte s_code_end/alignment padding if needed when comparing exact instruction body.
            if expected_delta == 0:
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

    print(f"SUMMARY: {exact_count}/7 exact .text match + 1 verified 1:1 VOPD expansion, {failures} failures")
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
