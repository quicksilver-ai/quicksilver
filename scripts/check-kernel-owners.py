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
     Kernel entries (`kernel`, `QS_KERNEL`, `__global__`) are exempt by attribute ONLY when
     their body calls a `qs_kernel.h` owner of that family (Design Section 7).
  3. Policy check: calls to `*_turbonax` are permitted only in files that cite an
     active CTRL ID parsed from `packages/groups/qwen4/reference/CTRL_FIDELITY.tsv`
     (the strongest check the TSV schema supports until a CTRL-ID-to-kernel/file map exists).
"""
from __future__ import annotations

import argparse
import hashlib
import pathlib
import re
import sys

OWNER_HEADER = "packages/groups/common/include/qs_kernel.h"
# Sibling common owner header family exemptions (#922 Ruling 3: double-float deterministic
# RoPE math owns `qs_rope_df_to_bf16` and stays separate from `qs_kernel.h`, but remains
# checked against all other 18 owner families so rogue copies in `qs_rope_math.h` fail).
SIBLING_OWNER_FAMILY_EXEMPTIONS: dict[str, frozenset[str]] = {
    "packages/groups/common/include/qs_rope_math.h": frozenset({"to_bf16"}),
}
CTRL_FIDELITY_PATH = "packages/groups/qwen4/reference/CTRL_FIDELITY.tsv"
E1_PREFIX = "packages/groups/qwen4/reference/"

# E2: MLX-verbatim files that do not include qs_kernel.h, pinned by SHA-256.
# Pin update (#519 D1): parameter struct definitions and banners in
# qs_mlx_nax_{gemm,gemm_thin,qmm,sdpa}.metal moved to Zig-generated
# packages/groups/nax/qs_nax_{gemm,qmm,sdpa}_abi.zig (0 kernel code changes,
# 0 Metal LLVM AIR diff verified across all declared modes).
E2_PINNED_HASHES: dict[str, str] = {
    "packages/groups/nax/kernels/qs_mlx_nax_gemm.metal":
        "be0089adeb0ae4ec01c084c5770745d35aa0a21a616bfb1a98d9053ccbddc39e",
    "packages/groups/nax/kernels/qs_mlx_nax_gemm_fused.metal":
        "6c7cbde12d17162496ee8fd8f40813145844d29f429e88f3b25a83fa885cbbd3",
    "packages/groups/nax/kernels/qs_mlx_nax_gemm_splitk.metal":
        "85647c166091b8c91b20770ae2e2d812835e7c42403add7647175bedb6638c5a",
    "packages/groups/nax/kernels/qs_mlx_nax_gemm_thin.metal":
        "7da529d81188f7e28353b068c95b5e944bd97e1bdcb317aaf9286d08eb1d2ffc",
    "packages/groups/nax/kernels/qs_mlx_nax_qmm.metal":
        "0182db2a7f1500365fb159ae94885f26ad214dc4cda7e66a32d16d920f891b36",
    "packages/groups/nax/kernels/qs_mlx_nax_sdpa.metal":
        "3ab8739ac6a90cae3f153c709e8949142f1eaef5ac40e8b5002b98128b833be0",
}

# All 19 design section 7 name families turned ON (zero violations under BOTH
# non-kernel definitions and the Design Section 7 exempt-kernel K-owner rule).
ENABLED_FAMILIES: tuple[str, ...] = (
    "e2m1",
    "e8m0",
    "e4m3",
    "e5m2",
    "fp8",
    "mxfp4",
    "pack_e4",
    "unpack_e4",
    "round4",
    "levels",
    "sigmoid",
    "silu",
    "swiglu",
    "gelu",
    "sort_key",
    "argmax",
    "topk",
    "to_bf16",
    "to_i8",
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

# Required `qs_kernel.h` owner call prefixes for exempt kernel entries matching each family
# (Design Section 7: "An exempt entry must call a K owner of its family").
FAMILY_K_OWNERS: dict[str, tuple[str, ...]] = {
    "e2m1": ("qs_fmt_e2m1_", "qs_fmt_f32_to_e2m1"),
    "e8m0": ("qs_fmt_e8m0_", "qs_fmt_choose_e8m0"),
    "e4m3": ("qs_fmt_fp8_e4m3_", "qs_fmt_f32_to_fp8_e4m3"),
    "e5m2": ("qs_fmt_fp8_e5m2_",),
    "fp8": ("qs_fmt_fp8_", "qs_fmt_f32_to_fp8_"),
    "mxfp4": ("qs_fmt_mxfp4_", "qs_fmt_e2m1_", "qs_fmt_e8m0_"),
    "pack_e4": ("qs_fmt_f32_to_fp8_e4m3",),
    "unpack_e4": ("qs_fmt_fp8_e4m3_to_f32",),
    "round4": ("qs_fmt_f32_to_e2m1",),
    "sigmoid": ("qs_sigmoid_",),
    "silu": ("qs_silu_",),
    "swiglu": ("qs_swiglu_", "qs_silu_mul_"),
    "gelu": ("qs_gelu_", "qs_geglu_"),
    "sort_key": ("qs_f32_to_ord", "qs_f32_sort_key_mlx", "qs_i32_to_ord"),
    "argmax": ("QS_GREEDY_ARGMAX_", "qs_argmax_"),
    "topk": ("qs_topk_", "qs_f32_to_ord"),
    "to_bf16": ("qs_f32_to_bf16", "qs_bf16_from_f32", "qs_f32_to_nbf16", "qs_i32_to_nbf16"),
    "to_i8": ("qs_round_rne_clamp_i8",),
    "levels": ("qs_fmt_e2m1_",),
}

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


def load_ctrl_fidelity_ids(repo_root: pathlib.Path) -> set[str]:
    """Parse active CTRL IDs (e.g. `EPI-01`, `DRF-04`, `MOE-02`, `SMP-05`) from CTRL_FIDELITY.tsv."""
    tsv = repo_root / CTRL_FIDELITY_PATH
    if not tsv.is_file():
        return set()
    ids: set[str] = set()
    for i, raw in enumerate(tsv.read_text(encoding="utf-8").splitlines()):
        line = raw.strip()
        if not line or line.startswith("#") or (i == 0 and line.startswith("family\t")):
            continue
        cols = line.split("\t")
        if len(cols) >= 2 and "/" in cols[1]:
            ctrl_id = cols[1].split("/", 1)[0].strip()
            if ctrl_id:
                ids.add(ctrl_id)
    return ids


def find_kernel_entries(src: str) -> list[tuple[int, str, str]]:
    """Return list of (1-based line, name, body) for `kernel` / `QS_KERNEL` / `__global__` entries."""
    clean = strip_comments(src)
    entries: list[tuple[int, str, str]] = []
    for m in re.finditer(r"([^\n;{}]*?)\b([A-Za-z_][A-Za-z0-9_]*)\s*\(", clean):
        prefix, name = m.group(1), m.group(2)
        if name in CONTROL_KEYWORDS or not KERNEL_ATTR_RE.search(prefix):
            continue
        line = clean.count("\n", 0, m.start(2)) + 1
        j = m.end()
        depth = 1
        while j < len(clean) and depth > 0:
            if clean[j] == "(":
                depth += 1
            elif clean[j] == ")":
                depth -= 1
            j += 1
        if depth != 0:
            continue
        while j < len(clean) and clean[j].isspace():
            j += 1
        if j >= len(clean) or clean[j] != "{":
            continue
        body_start = j
        bdepth = 1
        j += 1
        while j < len(clean) and bdepth > 0:
            if clean[j] == "{":
                bdepth += 1
            elif clean[j] == "}":
                bdepth -= 1
            j += 1
        if bdepth == 0:
            entries.append((line, name, clean[body_start:j]))
    return entries


def check_repo(
    repo_root: pathlib.Path,
    enabled_families: tuple[str, ...] = ENABLED_FAMILIES,
    e2_hashes: dict[str, str] = E2_PINNED_HASHES,
    check_e2: bool = True,
    require_ctrl_tsv: bool = True,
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

    ctrl_ids = load_ctrl_fidelity_ids(repo_root)
    if require_ctrl_tsv and not ctrl_ids:
        errors.append(f"CTRL-TSV-MISSING: {CTRL_FIDELITY_PATH} missing or contains 0 CTRL IDs")
    ctrl_id_re = (
        re.compile(r"\b(" + "|".join(re.escape(cid) for cid in sorted(ctrl_ids)) + r")\b")
        if ctrl_ids
        else None
    )

    scope_files = collect_scope_files(repo_root, set(e2_hashes.keys()))
    for rel in scope_files:
        text = (repo_root / rel).read_text(encoding="utf-8")
        clean = strip_comments(text)

        exempt_fams = SIBLING_OWNER_FAMILY_EXEMPTIONS.get(rel, frozenset())

        for line, kind, name in find_definitions(text):
            norm = name.lower()
            for fam in enabled_families:
                if fam in exempt_fams:
                    continue
                if fam in norm:
                    errors.append(
                        f"NAME-BAN[{fam}]: {rel}:{line}: {kind} '{name}' must live in {OWNER_HEADER}"
                    )

        for line, kname, body in find_kernel_entries(text):
            norm = kname.lower()
            for fam in enabled_families:
                if fam in exempt_fams:
                    continue
                if fam in norm:
                    owners = FAMILY_K_OWNERS.get(fam, ())
                    if not any(re.search(rf"\b{re.escape(ow)}[A-Za-z0-9_]*\s*\(", body) for ow in owners):
                        errors.append(
                            f"EXEMPT-ENTRY-NO-K-OWNER[{fam}]: {rel}:{line}: kernel '{kname}' matches "
                            f"family '{fam}' but does not call any {OWNER_HEADER} owner {owners}"
                        )

        has_ctrl_ref = bool(ctrl_id_re and ctrl_id_re.search(text))
        if not has_ctrl_ref:
            for m in TURBONAX_CALL_RE.finditer(clean):
                line = clean.count("\n", 0, m.start()) + 1
                errors.append(
                    f"POLICY-TURBONAX: {rel}:{line}: call to '{m.group(1)}' in file without an active "
                    f"CTRL_FIDELITY.tsv ID reference"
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
