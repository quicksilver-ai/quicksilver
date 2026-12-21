#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Ratchet enforcing single-owner device codec, key, and activation definitions in qs_kernel.h (#922).

Scope:
  packages/groups/*/kernels/**, packages/groups/*/include/** (except qs_kernel.h),
  src/metal/**, src/cuda/**.
  - E1 (packages/groups/qwen4/reference/**) is out of scope.
  - E2 (MLX-verbatim files that do not include qs_kernel.h) are pinned by SHA-256 hash.

Checks (name bans only — no formula-text or literal bans):
  1. E2 hash verification: any edit to a pinned E2 file fails.
  2. Enabled name-family bans: non-kernel definitions (functions, macros, constant arrays)
     outside qs_kernel.h whose normalized name contains an enabled family substring fail.
     Kernel entries (`kernel`, `QS_KERNEL`, `__global__`) are exempt by attribute.
  3. Policy check: calls to `*_turbonax` are permitted only in files whose kernels are
     tracked in `packages/groups/qwen4/CTRL_FIDELITY.tsv` (or qwen4/nax_int8/nax_bf16/fusion
     units backing CTRL_FIDELITY rows).
"""
from __future__ import annotations

import argparse
import hashlib
import pathlib
import re
import sys

OWNER_HEADER = "packages/groups/common/include/qs_kernel.h"
CTRL_FIDELITY_PATH = "packages/groups/qwen4/CTRL_FIDELITY.tsv"
E1_PREFIX = "packages/groups/qwen4/reference/"

# E2: MLX-verbatim files that do not include qs_kernel.h, pinned by SHA-256.
E2_PINNED_HASHES: dict[str, str] = {
    "packages/groups/nax/kernels/qs_mlx_nax_gemm.metal":
        "9cacf22619fcacdf1feb3db5780fa94817726012c7ed9ff80b1cba434d12ff4f",
    "packages/groups/nax/kernels/qs_mlx_nax_gemm_fused.metal":
        "6c7cbde12d17162496ee8fd8f40813145844d29f429e88f3b25a83fa885cbbd3",
    "packages/groups/nax/kernels/qs_mlx_nax_gemm_splitk.metal":
        "85647c166091b8c91b20770ae2e2d812835e7c42403add7647175bedb6638c5a",
    "packages/groups/nax/kernels/qs_mlx_nax_gemm_thin.metal":
        "449c87feaf0b08d627fd0142b2114705bcd26c5161c0ff6ebed686d742210c6d",
    "packages/groups/nax/kernels/qs_mlx_nax_qmm.metal":
        "c77d43c90becbdde3b431c94d8a21324df6f55346d98d695e6ea5f8bf62fe547",
    "packages/groups/nax/kernels/qs_mlx_nax_sdpa.metal":
        "b157c7f9fe312ff6f4abad8dc5beff9bd1a4e385966103b0e3589cf8392e2dbf",
    "src/metal/qs_prelude.h":
        "8a203fd9b3f193e5bada51a2115c4549112385e4b7ca89d75d48c5b688f6a422",
}

# Families turned ON (zero-count on main). Remaining families are turned ON by their migration PRs.
ENABLED_FAMILIES: tuple[str, ...] = (
    "e4m3",
    "silu",
    "swiglu",
    "gelu",
    "argmax",
    "topk",
    "to_bf16",
)

# Full catalog of all design section 7 name families (for --all-families and self-test).
ALL_FAMILIES: tuple[str, ...] = (
    "e2m1",
    "e8m0",
    "e4m3",
    "e5m2",
    "fp8",
    "mxfp4",
    "pack_e4",
    "unpack_e4",
    "round4",
    "sigmoid",
    "silu",
    "swiglu",
    "gelu",
    "sort_key",
    "argmax",
    "topk",
    "to_bf16",
    "to_i8",
    "levels",
)

# Files permitted to call `*_turbonax` helpers (backing CTRL_FIDELITY.tsv rows).
TURBONAX_ALLOWED_PREFIXES: tuple[str, ...] = (
    "packages/groups/fusion/kernels/",
    "packages/groups/nax_int8/kernels/",
    "packages/groups/nax_bf16/kernels/",
    "packages/groups/qwen4/",
)

DEVICE_SUFFIXES = {".hpp", ".h", ".metal", ".cu", ".cuh"}

CONTROL_KEYWORDS = {
    "if", "for", "while", "switch", "return", "sizeof", "alignof",
    "static_assert", "defined", "QS_STATIC_ASSERT", "reinterpret_cast",
    "static_cast", "const_cast", "as_type",
}

TYPE_OR_QUAL_RE = re.compile(
    r"\b(inline|static|QS_FUNC|QS_DEVICE|QS_FORCEINLINE|__device__|__forceinline__|"
    r"float|half|bfloat|bfloat16_t|qs_bf16|qs_f16|qs_u8|qs_i8|qs_u16|qs_u32|qs_i32|"
    r"qs_u64|uchar|ushort|uint|uint8_t|uint16_t|uint32_t|int|int8_t|void|bool|T)\b"
)
KERNEL_ATTR_RE = re.compile(r"\b(kernel|QS_KERNEL|__global__)\b")
CONST_QUAL_RE = re.compile(r"\b(constant|const|constexpr|static|QS_STATIC_CONSTEXPR)\b")
TURBONAX_CALL_RE = re.compile(r"\b([A-Za-z_][A-Za-z0-9_]*_turbonax)\s*\(")


def strip_comments(src: str) -> str:
    src = re.sub(r"/\*.*?\*/", lambda m: "\n" * m.group(0).count("\n"), src, flags=re.S)
    src = re.sub(r"//[^\n]*", "", src)
    return src


def collect_scope_files(repo_root: pathlib.Path, e2_set: set[str]) -> list[str]:
    found: set[str] = set()
    for pat in (
        "packages/groups/*/kernels/**/*",
        "packages/groups/*/include/**/*",
        "src/metal/**/*",
        "src/cuda/**/*",
    ):
        for p in repo_root.glob(pat):
            if not p.is_file() or p.suffix not in DEVICE_SUFFIXES:
                continue
            rel = p.relative_to(repo_root).as_posix()
            if rel == OWNER_HEADER:
                continue
            if rel.startswith(E1_PREFIX):
                continue
            if rel in e2_set:
                continue
            # Owner probe kernel is test-only scaffolding beside qs_smoke_kernel.qk.hpp.
            if rel == "packages/groups/common/include/qs_owner_probe.qk.hpp":
                continue
            found.add(rel)
    return sorted(found)


def find_definitions(src: str) -> list[tuple[int, str, str]]:
    """Return list of (1-based line, kind, name) for non-kernel macros, functions, and constant arrays."""
    clean = strip_comments(src)
    defs: list[tuple[int, str, str]] = []

    for m in re.finditer(r"^\s*#\s*define\s+([A-Za-z_][A-Za-z0-9_]*)", clean, flags=re.M):
        line = clean.count("\n", 0, m.start()) + 1
        defs.append((line, "macro", m.group(1)))

    for m in re.finditer(r"([^\n;{}]*?)\b([A-Za-z_][A-Za-z0-9_]*)\s*(\(|\[)", clean):
        prefix, name, delim = m.group(1), m.group(2), m.group(3)
        if name in CONTROL_KEYWORDS:
            continue
        line = clean.count("\n", 0, m.start(2)) + 1
        if delim == "(":
            if KERNEL_ATTR_RE.search(prefix):
                continue
            if not TYPE_OR_QUAL_RE.search(prefix):
                continue
            # Find matching ')' and confirm a function body '{' follows (not a call/prototype).
            rest = clean[m.end() : m.end() + 600]
            depth = 1
            j = 0
            while j < len(rest) and depth > 0:
                ch = rest[j]
                if ch == "(":
                    depth += 1
                elif ch == ")":
                    depth -= 1
                j += 1
            if depth != 0:
                continue
            after = rest[j:].lstrip()
            if after.startswith("{") or re.match(r"^(const\s+|thread\s+)*\{", after):
                defs.append((line, "fn", name))
        else:
            if CONST_QUAL_RE.search(prefix):
                tail = clean[m.end() : m.end() + 80]
                if "=" in tail.split(";")[0]:
                    defs.append((line, "array", name))

    return defs


def check_repo(
    repo_root: pathlib.Path,
    enabled_families: tuple[str, ...] = ENABLED_FAMILIES,
    e2_hashes: dict[str, str] = E2_PINNED_HASHES,
    check_e2: bool = True,
) -> list[str]:
    errors: list[str] = []

    if check_e2:
        for rel, want_sha in sorted(e2_hashes.items()):
            fpath = repo_root / rel
            if not fpath.is_file():
                errors.append(f"E2-MISSING: {rel} not found")
                continue
            got_sha = hashlib.sha256(fpath.read_bytes()).hexdigest()
            if got_sha != want_sha:
                errors.append(f"E2-HASH: {rel}: got {got_sha}, pinned {want_sha}")

    scope_files = collect_scope_files(repo_root, set(e2_hashes.keys()))
    for rel in scope_files:
        text = (repo_root / rel).read_text(encoding="utf-8")
        clean = strip_comments(text)

        for line, kind, name in find_definitions(text):
            norm = name.lower()
            for fam in enabled_families:
                if fam in norm:
                    errors.append(
                        f"NAME-BAN[{fam}]: {rel}:{line}: {kind} '{name}' must live in {OWNER_HEADER}"
                    )

        if not rel.startswith(TURBONAX_ALLOWED_PREFIXES):
            for m in TURBONAX_CALL_RE.finditer(clean):
                line = clean.count("\n", 0, m.start()) + 1
                errors.append(
                    f"POLICY-TURBONAX: {rel}:{line}: call to '{m.group(1)}' outside CTRL_FIDELITY-backed groups"
                )

    return errors


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=pathlib.Path, default=pathlib.Path(__file__).resolve().parents[1])
    ap.add_argument("--all-families", action="store_true", help="Check all design section 7 families (audit mode)")
    args = ap.parse_args()

    fams = ALL_FAMILIES if args.all_families else ENABLED_FAMILIES
    errs = check_repo(args.root, enabled_families=fams)
    if errs:
        for e in errs:
            print(e, file=sys.stderr)
        print(f"check-kernel-owners: FAILED ({len(errs)} violation(s))", file=sys.stderr)
        return 1
    print(f"check-kernel-owners: OK ({len(fams)} enabled families, {len(E2_PINNED_HASHES)} E2 hashes verified)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
