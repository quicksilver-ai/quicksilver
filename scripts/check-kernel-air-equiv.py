#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Generalized Metal LLVM AIR equivalence verifier across kernel groups (#922 PR 0 / PR 0b).

Compiles baseline (from a git revision, default `HEAD`, or explicit file) and candidate
Metal sources with `xcrun -sdk macosx metal -S -emit-llvm`, extracts every kernel function
definition, normalizes only translation-unit-local numeric IDs (`#N` attr refs, `!N` metadata
refs, and `nuw`/`nsw` integer flags), and asserts exact AIR equivalence.

Supports both raw `.qk.hpp`/`.metal` units and `#include "qs_kernel.h"`-assembled units.
"""
from __future__ import annotations

import argparse
import difflib
import pathlib
import re
import subprocess
import sys
import tempfile

HEADER_REL = "packages/groups/common/include/qs_kernel.h"
INCLUDE_MARKER = '#include "qs_kernel.h"'

MODE_FLAGS: dict[str, list[str]] = {
    "precise": ["-fmetal-math-mode=safe", "-DQS_REQUIRE_PRECISE=1"],
    "mlx_safe": ["-fmetal-math-mode=safe", "-DQS_REQUIRE_PRECISE=1", "-DQS_FP_CONTRACT_ON=1"],
    "fast": ["-fmetal-math-mode=fast", "-DQS_FAST_MATH=1"],
    "relaxed": ["-fmetal-math-mode=relaxed"],
}

STD_FLAGS: dict[str, list[str]] = {
    "metal3.2": ["-std=metal3.2", "-mmacosx-version-min=15.0"],
    "metal4.0": ["-std=metal4.0", "-mmacosx-version-min=26.0"],
}


def assemble_source(src: str, header_src: str) -> str:
    idx = src.find(INCLUDE_MARKER)
    if idx < 0:
        return src
    return src[:idx] + header_src + "\n" + src[idx + len(INCLUDE_MARKER) :]


def compile_to_air(msl_src: str, mode: str, metal_std: str, include_dirs: list[pathlib.Path]) -> str:
    with tempfile.TemporaryDirectory() as td:
        src_path = pathlib.Path(td) / "unit.metal"
        ll_path = pathlib.Path(td) / "unit.ll"
        src_path.write_text(msl_src, encoding="utf-8")
        cmd = [
            "xcrun", "-sdk", "macosx", "metal",
            *STD_FLAGS[metal_std],
            *MODE_FLAGS[mode],
            *[f"-I{d}" for d in include_dirs],
            "-S", "-emit-llvm",
            str(src_path),
            "-o", str(ll_path),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode != 0:
            raise RuntimeError(f"metal compile failed ({mode}/{metal_std}):\n{res.stderr}")
        return ll_path.read_text(encoding="utf-8")


def extract_kernels(air_ll: str) -> dict[str, str]:
    """Extract `define ... void @<name>(...) { ... }` blocks for kernel functions."""
    kernels: dict[str, str] = {}
    lines = air_ll.splitlines()
    i = 0
    while i < len(lines):
        m = re.match(r"^define\s+.*\bvoid\s+@([A-Za-z0-9_$.]+)\(", lines[i])
        if m:
            name = m.group(1)
            body = [lines[i]]
            i += 1
            while i < len(lines):
                body.append(lines[i])
                if lines[i].strip() == "}":
                    break
                i += 1
            kernels[name] = "\n".join(body)
        i += 1
    return kernels


def normalize_air(fn_ir: str) -> str:
    out = re.sub(r"#[0-9]+", "#ATTR", fn_ir)
    out = re.sub(r"![0-9]+", "!MD", out)
    out = re.sub(r"\b(nuw|nsw)\b\s*", "", out)
    # Strip trailing debug/comment suffixes if any.
    return "\n".join(line.rstrip() for line in out.splitlines())


def git_show(repo_root: pathlib.Path, rev: str, rel: str) -> str:
    res = subprocess.run(
        ["git", "-C", str(repo_root), "show", f"{rev}:{rel}"],
        capture_output=True,
        text=True,
    )
    if res.returncode != 0:
        raise RuntimeError(f"git show {rev}:{rel} failed: {res.stderr.strip()}")
    return res.stdout


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=pathlib.Path, default=pathlib.Path(__file__).resolve().parents[1])
    ap.add_argument("--base-rev", default="HEAD", help="Git revision for baseline source (default: HEAD)")
    ap.add_argument("--mode", choices=sorted(MODE_FLAGS.keys()), default="precise")
    ap.add_argument("--std", choices=sorted(STD_FLAGS.keys()), default="metal3.2")
    ap.add_argument("--include-dir", action="append", default=[], help="Extra -I dir(s)")
    ap.add_argument("units", nargs="+", help="Repo-relative kernel unit paths to verify")
    args = ap.parse_args()

    repo_root = args.root.resolve()
    base_header = git_show(repo_root, args.base_rev, HEADER_REL)
    cand_header = (repo_root / HEADER_REL).read_text(encoding="utf-8")
    inc_dirs = [repo_root / d for d in args.include_dir]

    total_kernels = 0
    failed = 0
    for rel in args.units:
        base_src = assemble_source(git_show(repo_root, args.base_rev, rel), base_header)
        cand_src = assemble_source((repo_root / rel).read_text(encoding="utf-8"), cand_header)

        base_air = compile_to_air(base_src, args.mode, args.std, inc_dirs)
        cand_air = compile_to_air(cand_src, args.mode, args.std, inc_dirs)

        bk = extract_kernels(base_air)
        ck = extract_kernels(cand_air)
        if set(bk.keys()) != set(ck.keys()):
            print(f"[DIFF] {rel}: kernel set changed: base={sorted(bk.keys())} cand={sorted(ck.keys())}", file=sys.stderr)
            failed += 1
            continue

        unit_diffs = 0
        for kname in sorted(bk.keys()):
            total_kernels += 1
            nb = normalize_air(bk[kname])
            nc = normalize_air(ck[kname])
            if nb != nc:
                unit_diffs += 1
                failed += 1
                diff = list(difflib.unified_diff(
                    nb.splitlines(), nc.splitlines(),
                    fromfile=f"{rel}:{kname} ({args.base_rev})",
                    tofile=f"{rel}:{kname} (worktree)",
                    lineterm="",
                ))
                print(f"[AIR-DIFF] {rel} :: {kname} ({len(diff)} diff lines)", file=sys.stderr)
                for dl in diff[:40]:
                    print("  " + dl, file=sys.stderr)
        if unit_diffs == 0:
            print(f"[AIR-OK] {rel}: {len(bk)}/{len(bk)} kernels identical ({args.mode}, {args.std})")

    if failed:
        print(f"check-kernel-air-equiv: FAILED ({failed} kernel/unit diffs)", file=sys.stderr)
        return 1
    print(f"check-kernel-air-equiv: PASS ({total_kernels}/{total_kernels} kernels identical)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
