#!/usr/bin/env python3
from __future__ import annotations
# SPDX-License-Identifier: Apache-2.0
"""Verify Metal AIR equivalence for `quickgroup-llm` using build-emitted unit dumps.

Single-owner architecture (#1297):
  - Assembled MSL sources, math-mode compiler flags, Metal language standards, and kernel
    entry points are owned exclusively by the Zig build (`metal_units` + `math_mode.zig` +
    `quickgroup-llm` via `zig build dump-metal-units` / `qs-aot --dump-units`).
  - This script performs only four jobs:
      1. Obtain the build-emitted unit dump (`qs-aot-unit-dump-v1`) for baseline and candidate.
      2. Compile both to LLVM/AIR IR using each dump's emitted compiler flags.
      3. Normalize AIR using only the approved normalizations below.
      4. Compare emitted entry points, compile flags, `!air.kernel` metadata, and normalized AIR.
  - Baselines predating the `dump-metal-units` build step are refused with no fallback.
  - Intentional AIR, flag, or entry-point changes must be declared via commit trailer (#1340):
      AIR-Change: <unit_id> #<issue>
      AIR-Change: header:<repo-relative-path> #<issue>  (covers only units including that header)
    Undeclared changes, declared units/headers with no AIR/flag/entry change, unmodified headers,
    missing/invalid issue numbers, and wildcards all fail closed. No skip flag or env var exists.

Allowed AIR normalization (exact, nothing else):
  1. Fold `qs_bf16 { bits }` struct-field GEPs into plain `bfloat` element GEPs.
  2. Ignore `nuw`/`nsw` flags on integer instructions (`add`, `sub`, `mul`, `shl`).
  (Plus translation-unit-local numeric IDs: `#N` attribute group refs and `!N` metadata refs.)

NOT normalized (strictly enforced):
  - Kernel function signature (unused Metal system-value arguments fail the check).
  - Instruction sequence, opcodes, operand order, vector widths, load/store alignment.
  - Address spaces, fast-math flags, `air.*`/`llvm.*` intrinsic calls, and loop/CFG structure.
  - Build-emitted math-mode CLI flags, Metal language standard, and declared entry-point list.
"""

import argparse
import dataclasses
import difflib
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

UNIT_DUMP_FORMAT = "qs-aot-unit-dump-v1"


class BaselineError(RuntimeError):
    """User-facing failure when baseline revision or unit dump cannot be resolved."""


def read_text(path: str | Path) -> str:
    with open(path, "r", encoding="utf-8") as f:
        return f.read()


def metal_compiler_version() -> str:
    out = subprocess.check_output(
        ["xcrun", "-sdk", "macosx", "metal", "--version"],
        text=True,
        stderr=subprocess.STDOUT,
    )
    parts = [
        line.strip()
        for line in out.strip().splitlines()
        if line.strip() and not line.strip().startswith("InstalledDir:")
    ]
    return " | ".join(parts)


def resolve_git_rev(repo_root: str, git_args: list[str], label: str) -> str:
    res = subprocess.run(
        ["git", "-C", repo_root, *git_args],
        capture_output=True,
        text=True,
    )
    if res.returncode != 0:
        detail = (res.stderr or res.stdout).strip()
        raise BaselineError(
            f"cannot resolve {label} (pass --baseline-rev or --base-ref; git: {detail})"
        )
    return res.stdout.strip()


def resolve_merge_base(repo_root: str, base_ref: str) -> str:
    return resolve_git_rev(repo_root, ["merge-base", "HEAD", base_ref], f"merge-base HEAD {base_ref}")


def find_first_dump_commit(repo_root: str) -> str:
    res = subprocess.run(
        ["git", "-C", repo_root, "log", "--reverse", "--format=%H", "-S", "dump-metal-units", "--", "build.zig"],
        capture_output=True,
        text=True,
    )
    if res.returncode == 0:
        for line in res.stdout.splitlines():
            sha = line.strip()
            if sha:
                return f"{sha[:12]} ({sha})"
    return "the first commit introducing build step 'dump-metal-units' (#1297)"


_SHA256_HEX_RE = re.compile(r"^[0-9a-f]{64}$")


def _validate_unit_record(
    unit: object,
    idx: int,
    dump_path: Path,
    dump_root: Path,
    label: str,
) -> None:
    if not isinstance(unit, dict):
        raise BaselineError(f"{label}: malformed unit dump manifest (units[{idx}] is not a JSON object)")

    name = unit.get("name")
    if not isinstance(name, str) or not name.strip():
        raise BaselineError(f"{label}: malformed unit dump manifest (units[{idx}] missing non-empty string 'name')")

    uid = unit.get("id")
    if uid is not None and (not isinstance(uid, str) or not uid.strip()):
        raise BaselineError(f"{label}: unit {name!r} has invalid 'id' (expected null or non-empty string)")

    std_flag = unit.get("std_flag")
    if not isinstance(std_flag, str) or not std_flag.strip():
        raise BaselineError(f"{label}: unit {name!r} missing non-empty string 'std_flag'")

    source_file = unit.get("source_file")
    if not isinstance(source_file, str) or not source_file.strip():
        raise BaselineError(f"{label}: unit {name!r} missing non-empty string 'source_file'")
    rel_path = Path(source_file)
    if "\x00" in source_file or rel_path.is_absolute() or ".." in rel_path.parts:
        raise BaselineError(f"{label}: unit {name!r} source_file {source_file!r} escapes dump directory")
    cand_path = dump_path / rel_path
    if cand_path.is_symlink():
        raise BaselineError(f"{label}: unit {name!r} source_file {source_file!r} must not be a symlink")
    try:
        resolved_path = cand_path.resolve(strict=True)
    except OSError as exc:
        raise BaselineError(
            f"{label}: unit {name!r} source_file {source_file!r} not found in dump directory: {exc}"
        ) from exc
    if not resolved_path.is_relative_to(dump_root) or not resolved_path.is_file():
        raise BaselineError(
            f"{label}: unit {name!r} source_file {source_file!r} escapes dump directory or is not a regular file"
        )

    source_sha256 = unit.get("source_sha256")
    if not isinstance(source_sha256, str) or not _SHA256_HEX_RE.fullmatch(source_sha256):
        raise BaselineError(f"{label}: unit {name!r} missing valid 64-hex 'source_sha256'")
    try:
        actual_sha256 = hashlib.sha256(resolved_path.read_bytes()).hexdigest()
    except OSError as exc:
        raise BaselineError(f"{label}: unit {name!r} cannot read {source_file!r}: {exc}") from exc
    if actual_sha256 != source_sha256:
        raise BaselineError(
            f"{label}: unit {name!r} source_sha256 mismatch for {source_file!r} "
            f"(expected {source_sha256}, got {actual_sha256})"
        )

    entries = unit.get("entries")
    if not isinstance(entries, list) or any(not isinstance(e, str) or not e.strip() for e in entries):
        raise BaselineError(f"{label}: unit {name!r} missing valid string list 'entries'")

    if "headers" in unit:
        headers = unit.get("headers")
        if not isinstance(headers, list):
            raise BaselineError(f"{label}: unit {name!r} has invalid 'headers' (expected list)")
        for hi, h in enumerate(headers):
            if not isinstance(h, dict):
                raise BaselineError(f"{label}: unit {name!r} headers[{hi}] is not a JSON object")
            h_path = h.get("path")
            if (
                not isinstance(h_path, str)
                or not h_path.strip()
                or "\x00" in h_path
                or "\\" in h_path
                or h_path.startswith("/")
                or h_path.startswith("./")
                or h_path.endswith("/")
                or ".." in h_path.split("/")
                or any(ch in h_path for ch in "*?[]")
            ):
                raise BaselineError(f"{label}: unit {name!r} headers[{hi}] has invalid 'path' {h_path!r}")
            h_sha = h.get("sha256")
            if not isinstance(h_sha, str) or not _SHA256_HEX_RE.fullmatch(h_sha):
                raise BaselineError(f"{label}: unit {name!r} headers[{hi}] missing valid 64-hex 'sha256'")

    modes = unit.get("modes")
    if not isinstance(modes, list) or not modes:
        raise BaselineError(f"{label}: unit {name!r} missing non-empty list 'modes'")
    for mi, m in enumerate(modes):
        if not isinstance(m, dict):
            raise BaselineError(f"{label}: unit {name!r} modes[{mi}] is not a JSON object")
        m_name = m.get("mode")
        if not isinstance(m_name, str) or not m_name.strip():
            raise BaselineError(f"{label}: unit {name!r} modes[{mi}] missing non-empty string 'mode'")
        cli_flags = m.get("cli_flags")
        if not isinstance(cli_flags, list) or any(not isinstance(f, str) for f in cli_flags):
            raise BaselineError(f"{label}: unit {name!r} modes[{mi}] missing valid string list 'cli_flags'")


def load_unit_dump(dump_dir: str | Path, label: str) -> dict:
    dump_path = Path(dump_dir)
    manifest_path = dump_path / "manifest.json"
    if not manifest_path.is_file():
        raise BaselineError(f"{label}: unit dump manifest not found: {manifest_path}")
    try:
        data = json.loads(read_text(manifest_path))
    except (OSError, json.JSONDecodeError) as exc:
        raise BaselineError(f"{label}: malformed unit dump manifest {manifest_path}: {exc}") from exc
    if not isinstance(data, dict) or data.get("format") != UNIT_DUMP_FORMAT:
        got = data.get("format") if isinstance(data, dict) else type(data).__name__
        raise BaselineError(
            f"{label}: unsupported unit dump format {got!r} (expected {UNIT_DUMP_FORMAT!r})"
        )
    units = data.get("units")
    if not isinstance(units, list) or not units:
        raise BaselineError(f"{label}: malformed unit dump manifest (missing or empty units list)")
    dump_root = dump_path.resolve()
    for idx, unit in enumerate(units):
        _validate_unit_record(unit, idx, dump_path, dump_root, label)
    return {"dir": dump_root, "units": units}


def build_unit_dump(worktree_dir: str | Path, prefix_dir: str | Path, label: str, baseline_sha: str | None = None, repo_root: str | None = None) -> dict:
    cmd = [
        "zig",
        "build",
        "dump-metal-units",
        "-Dprecompile-metal=false",
        "--prefix",
        str(prefix_dir),
    ]
    res = subprocess.run(
        cmd,
        cwd=str(worktree_dir),
        capture_output=True,
        text=True,
    )
    if res.returncode != 0:
        combined = "\n".join(p for p in (res.stderr.strip(), res.stdout.strip()) if p)
        if baseline_sha is not None:
            if (
                "no step named 'dump-metal-units'" in combined
                or "no such step: dump-metal-units" in combined
            ):
                first_commit = find_first_dump_commit(repo_root or str(worktree_dir))
                raise BaselineError(
                    f"baseline commit {baseline_sha[:12]} ({baseline_sha}) predates build step "
                    f"'dump-metal-units' ({UNIT_DUMP_FORMAT}); first accepted commit: {first_commit}. "
                    f"Old baselines are refused with no fallback (pass --baseline-rev / --base-ref "
                    f"at or after {first_commit}, or pass --baseline-dump)."
                )
            raise BaselineError(
                f"baseline commit {baseline_sha[:12]} ({baseline_sha}) failed 'zig build dump-metal-units':\n{combined}"
            )
        raise BaselineError(f"{label}: 'zig build dump-metal-units' failed:\n{combined}")

    dump_dir = Path(prefix_dir) / "metal_units_dump"
    return load_unit_dump(dump_dir, label)


def build_baseline_dump_for_rev(repo_root: str, baseline_sha: str, tmpdir: str) -> dict:
    wt_dir = Path(tmpdir) / "baseline-worktree"
    prefix_dir = Path(tmpdir) / "baseline-prefix"
    add_res = subprocess.run(
        ["git", "-C", repo_root, "worktree", "add", "--detach", "--quiet", str(wt_dir), baseline_sha],
        capture_output=True,
        text=True,
    )
    if add_res.returncode != 0:
        detail = (add_res.stderr or add_res.stdout).strip()
        raise BaselineError(f"cannot check out baseline worktree for {baseline_sha[:12]}: {detail}")
    try:
        return build_unit_dump(
            wt_dir,
            prefix_dir,
            f"baseline {baseline_sha[:12]}",
            baseline_sha=baseline_sha,
            repo_root=repo_root,
        )
    finally:
        subprocess.run(
            ["git", "-C", repo_root, "worktree", "remove", "--force", str(wt_dir)],
            capture_output=True,
            text=True,
        )
        shutil.rmtree(wt_dir, ignore_errors=True)


def is_llm_unit(unit: dict) -> bool:
    uid = unit.get("id")
    if isinstance(uid, str) and uid.startswith("kg_llm_"):
        return True
    name = unit.get("name")
    return (
        bool(unit.get("is_generated"))
        and isinstance(name, str)
        and name.startswith("llm_")
        and name.endswith("_metal.metal")
    )


def unit_key(unit: dict) -> str:
    uid = unit.get("id")
    if isinstance(uid, str) and uid:
        return uid
    return str(unit["name"])


def unit_aliases(unit: dict) -> set[str]:
    aliases: set[str] = {str(unit["name"])}
    uid = unit.get("id")
    if isinstance(uid, str) and uid:
        aliases.add(uid)
        if uid.startswith("kg_llm_"):
            aliases.add(uid[len("kg_llm_") :])
    elif is_llm_unit(unit):
        aliases.add(str(unit["name"]).removesuffix("_metal.metal"))
    return aliases


def unit_display_name(unit: dict) -> str:
    uid = unit.get("id")
    if isinstance(uid, str) and uid.startswith("kg_llm_"):
        return uid[len("kg_llm_") :]
    if is_llm_unit(unit):
        return str(unit["name"]).removesuffix("_metal.metal")
    return unit_key(unit)


def index_units(dump: dict) -> dict[str, dict]:
    by_key: dict[str, dict] = {}
    for u in dump["units"]:
        by_key[unit_key(u)] = u
    return by_key


def resolve_unit_spec(spec: str, base_units: dict[str, dict], cand_units: dict[str, dict]) -> str:
    matches: list[str] = []
    seen: set[str] = set()
    for mapping in (cand_units, base_units):
        for key, u in mapping.items():
            if key in seen:
                continue
            if spec in unit_aliases(u):
                matches.append(key)
                seen.add(key)
    if not matches:
        known = sorted({unit_display_name(u) for u in cand_units.values() if is_llm_unit(u)})
        raise BaselineError(f"unknown unit {spec!r} (known LLM units: {known})")
    if len(matches) > 1:
        raise BaselineError(f"ambiguous unit selector {spec!r}; matched {matches}")
    return matches[0]


def default_llm_unit_keys(base_units: dict[str, dict], cand_units: dict[str, dict]) -> list[str]:
    keys: set[str] = set()
    for mapping in (base_units, cand_units):
        for key, u in mapping.items():
            if is_llm_unit(u):
                keys.add(key)
    return sorted(keys)


def compile_file_to_air_ll(
    src_path: str | Path,
    tmpdir: str,
    tag: str,
    std_flag: str,
    cli_flags: list[str] | tuple[str, ...],
) -> str:
    safe_tag = re.sub(r"[^A-Za-z0-9._-]+", "_", tag)
    ll_path = os.path.join(tmpdir, f"{safe_tag}.ll")
    cmd = [
        "xcrun",
        "-sdk",
        "macosx",
        "metal",
        std_flag,
        *cli_flags,
        "-O2",
        "-S",
        "-emit-llvm",
        str(src_path),
        "-o",
        ll_path,
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(
            f"metal compile ({std_flag} {' '.join(cli_flags)}) failed for {tag}:\n{res.stderr}"
        )
    return read_text(ll_path)


def compile_source_to_air_ll(
    msl_src: str,
    tmpdir: str,
    tag: str,
    std_flag: str,
    cli_flags: list[str] | tuple[str, ...],
) -> str:
    safe_tag = re.sub(r"[^A-Za-z0-9._-]+", "_", tag)
    src_path = os.path.join(tmpdir, f"{safe_tag}.metal")
    with open(src_path, "w", encoding="utf-8") as f:
        f.write(msl_src)
    return compile_file_to_air_ll(src_path, tmpdir, safe_tag, std_flag, cli_flags)


def extract_function_ir(ll_text: str, fn_name: str) -> str:
    pat = re.compile(rf"^define .*@{re.escape(fn_name)}\(", re.M)
    m = pat.search(ll_text)
    if not m:
        raise KeyError(f"kernel @{fn_name} not found in compiled AIR")
    start = m.start()
    end = ll_text.find("\n}\n", start)
    if end < 0:
        return ll_text[start:]
    return ll_text[start : end + 3]


def parse_attribute_groups(ll_text: str) -> dict[str, str]:
    """Map numeric LLVM attribute group IDs ('0', '1', ...) to their exact `{ ... }` contents."""
    attrs: dict[str, str] = {}
    for m in re.finditer(r"^attributes #(\d+)\s*=\s*(\{.*\})\s*$", ll_text, re.M):
        attrs[m.group(1)] = re.sub(r"\s+", " ", m.group(2).strip())
    return attrs


def parse_metadata_nodes(ll_text: str) -> dict[str, str]:
    """Map numeric LLVM metadata IDs ('0', '1', ...) to their raw RHS definitions."""
    mds: dict[str, str] = {}
    for m in re.finditer(r"^!(\d+)\s*=\s*(.*)$", ll_text, re.M):
        mds[m.group(1)] = m.group(2).strip()
    return mds


def expand_md(md_id: str, mds: dict[str, str], seen: set[str] | None = None) -> str:
    """Recursively expand a metadata node, replacing numeric IDs with their exact contents."""
    if seen is None:
        seen = set()
    if md_id in seen or md_id not in mds:
        return f"!{md_id}"
    next_seen = seen | {md_id}
    rhs = mds[md_id]
    rhs = re.sub(r"^distinct\s+", "", rhs)
    return re.sub(r"!(\d+)", lambda m: expand_md(m.group(1), mds, next_seen), rhs)


def extract_air_kernel_metadata(ll_text: str, fn_name: str) -> list[str]:
    """Extract and canonicalize the module-level `!air.kernel` descriptor subtree for `@fn_name`."""
    mds = parse_metadata_nodes(ll_text)
    km = re.search(r"^!air\.kernel\s*=\s*!\{([^}]*)\}\s*$", ll_text, re.M)
    if not km:
        raise KeyError("!air.kernel metadata root not found in compiled AIR")
    target_token = f"@{fn_name},"
    kernel_md_id = None
    for mid in re.findall(r"!(\d+)", km.group(1)):
        if target_token in mds.get(mid, ""):
            kernel_md_id = mid
            break
    if kernel_md_id is None:
        raise KeyError(f"!air.kernel entry for @{fn_name} not found in compiled AIR")

    entry_rhs = mds[kernel_md_id]
    child_ids = re.findall(r"!(\d+)", entry_rhs)
    if len(child_ids) < 2:
        raise KeyError(f"malformed !air.kernel entry for @{fn_name}: {entry_rhs}")
    kattrs_id, args_id = child_ids[-2], child_ids[-1]

    def normalize_md_line(s: str) -> str:
        # Approved normalization #1: fold `qs_bf16` 2-byte struct wrapper to `bfloat`.
        s = s.replace('!"qs_bf16"', '!"bfloat"')
        # Ignore debug reflection parameter spelling (`air.arg_name`) while keeping
        # address space, access (`air.read` vs `air.read_write`), location index,
        # arg_type_size, arg_type_align_size, buffer_size, struct_type_info, and
        # system-value semantics exact.
        s = re.sub(r'(!"air\.arg_name",\s*!)"[^"]*"', r'\1"<ARG>"', s)
        return s

    out = [f"air.kernel.attrs: {normalize_md_line(expand_md(kattrs_id, mds))}"]
    args_rhs = mds.get(args_id, "")
    arg_ids = re.findall(r"!(\d+)", args_rhs)
    for idx, aid in enumerate(arg_ids):
        out.append(f"air.kernel.arg[{idx}]: {normalize_md_line(expand_md(aid, mds))}")
    return out


def normalize_air(fn_ir: str, ll_text: str) -> list[str]:
    """Apply ONLY the two approved normalizations while resolving attribute-group contents."""
    attr_map = parse_attribute_groups(ll_text)
    out: list[str] = []
    for raw_line in fn_ir.splitlines():
        line = raw_line
        # 1. Fold `qs_bf16 { bits }` struct-field GEPs/bitcasts into plain `bfloat` element GEPs.
        line = line.replace("%struct.qs_bf16", "bfloat")
        line = re.sub(
            r"(getelementptr(?: inbounds)? bfloat, bfloat addrspace\(\d+\)\* %\d+, i64 %\d+), i32 0",
            r"\1",
            line,
        )
        if re.match(r"^\s*%\d+ = bitcast (?:bfloat|i16) addrspace\(\d+\)\* %\d+ to bfloat addrspace\(\d+\)\*\s*$", line):
            continue
        line = line.replace("!tbaa.struct ", "!tbaa ")
        # 2. Ignore nuw/nsw flags on integer arithmetic.
        line = re.sub(r"\b(add|sub|mul|shl)\s+(?:nuw\s+nsw|nsw\s+nuw|nuw|nsw)\b", r"\1", line)
        # Resolve attribute-group numeric IDs to their exact `{ ... }` contents.
        line = re.sub(
            r"#([0-9]+)",
            lambda m: f"#ATTR{attr_map.get(m.group(1), '{MISSING:' + m.group(1) + '}')}",
            line,
        )
        # TU-local per-instruction metadata numeric IDs (file-order dependent across TUs).
        line = re.sub(r"![0-9]+", "!MD", line)
        out.append(line)
    return out


def compare_kernel(baseline_ll: str, candidate_ll: str, fn_name: str) -> tuple[bool, list[str], int, int]:
    base_body = normalize_air(extract_function_ir(baseline_ll, fn_name), baseline_ll)
    cand_body = normalize_air(extract_function_ir(candidate_ll, fn_name), candidate_ll)
    base_meta = extract_air_kernel_metadata(baseline_ll, fn_name)
    cand_meta = extract_air_kernel_metadata(candidate_ll, fn_name)
    base_ir = base_meta + base_body
    cand_ir = cand_meta + cand_body
    diff = list(
        difflib.unified_diff(
            base_ir,
            cand_ir,
            fromfile=f"baseline:{fn_name}",
            tofile=f"candidate:{fn_name}",
            lineterm="",
            n=2,
        )
    )
    return (len(diff) == 0, diff, len(base_body), len(cand_body))


def run_negative_fixtures(tmpdir: str, std_flag: str, cli_flags: list[str]) -> bool:
    base_src = """#include <metal_stdlib>
using namespace metal;
kernel void neg_test_fn(
    const device float* a [[buffer(0)]],
    const device float* b [[buffer(1)]],
    device float* out [[buffer(2)]],
    uint tid [[thread_position_in_grid]]) {
    out[tid] = metal::fma(a[tid], b[tid], 1.0f);
}
"""
    mut_fma_src = """#include <metal_stdlib>
using namespace metal;
kernel void neg_test_fn(
    const device float* a [[buffer(0)]],
    const device float* b [[buffer(1)]],
    device float* out [[buffer(2)]],
    uint tid [[thread_position_in_grid]]) {
    #pragma STDC FP_CONTRACT OFF
    out[tid] = a[tid] * b[tid] + 1.0f;
}
"""
    mut_attr_src = """#include <metal_stdlib>
using namespace metal;
kernel void neg_test_fn(
    const device float* a [[buffer(0)]],
    const device float* b [[buffer(1)]],
    device float* out [[buffer(2)]],
    uint tid [[thread_position_in_grid]],
    uint unused_lane [[thread_index_in_simdgroup]]) {
    (void)unused_lane;
    out[tid] = metal::fma(a[tid], b[tid], 1.0f);
}
"""
    main_advanced_src = """#include <metal_stdlib>
using namespace metal;
kernel void neg_test_fn(
    const device float* a [[buffer(0)]],
    const device float* b [[buffer(1)]],
    device float* out [[buffer(2)]],
    uint tid [[thread_position_in_grid]]) {
    out[tid] = metal::fma(a[tid], b[tid], 2.0f);
}
"""
    mut_drop_const_src = """#include <metal_stdlib>
using namespace metal;
kernel void neg_test_fn(
    device float* a [[buffer(0)]],
    const device float* b [[buffer(1)]],
    device float* out [[buffer(2)]],
    uint tid [[thread_position_in_grid]]) {
    out[tid] = metal::fma(a[tid], b[tid], 1.0f);
}
"""
    base_ll = compile_source_to_air_ll(base_src, tmpdir, "neg_base", std_flag, cli_flags)
    fma_ll = compile_source_to_air_ll(mut_fma_src, tmpdir, "neg_fma", std_flag, cli_flags)
    attr_ll = compile_source_to_air_ll(mut_attr_src, tmpdir, "neg_attr", std_flag, cli_flags)
    main_adv_ll = compile_source_to_air_ll(main_advanced_src, tmpdir, "neg_main_adv", std_flag, cli_flags)
    drop_const_ll = compile_source_to_air_ll(mut_drop_const_src, tmpdir, "neg_drop_const", std_flag, cli_flags)

    ok_fma, _, _, _ = compare_kernel(base_ll, fma_ll, "neg_test_fn")
    ok_attr, _, _, _ = compare_kernel(base_ll, attr_ll, "neg_test_fn")
    ok_stale_revert, _, _, _ = compare_kernel(main_adv_ll, base_ll, "neg_test_fn")
    ok_drop_const, _, _, _ = compare_kernel(base_ll, drop_const_ll, "neg_test_fn")
    if ok_fma:
        print("[FAIL] negative fixture (fma -> mul+add) unexpectedly PASSED", file=sys.stderr)
        return False
    if ok_attr:
        print("[FAIL] negative fixture (unused system-value attr) unexpectedly PASSED", file=sys.stderr)
        return False
    if ok_stale_revert:
        print("[FAIL] negative fixture (stale-base revert after main change) unexpectedly PASSED", file=sys.stderr)
        return False
    if ok_drop_const:
        print("[FAIL] negative fixture (drop const on input buffer: read -> read_write) unexpectedly PASSED", file=sys.stderr)
        return False
    print("[PASS] negative fixture: fma -> mul+add rejected")
    print("[PASS] negative fixture: unused system-value attribute rejected")
    print("[PASS] negative fixture: stale-base revert against advanced main rejected")
    print("[PASS] negative fixture: drop const on input buffer (air.read -> air.read_write) rejected")
    return True


def std_flags_for_unit(requested: str, declared_std_flag: str) -> list[str]:
    if requested == "unit":
        return [declared_std_flag]
    if requested == "both":
        return ["-std=metal3.2", "-std=metal4.0"]
    return [f"-std={requested}"]


def format_mode_flags(std_flag: str, mode_rec: dict) -> str:
    return f"mode={mode_rec['mode']} std={std_flag} flags={' '.join(mode_rec['cli_flags'])}"


_TRAILER_LINE_RE = re.compile(r"^([A-Za-z][A-Za-z0-9-]*):(.*)$")
_ISSUE_FOOTER_RE = re.compile(r"^(?:Closes|Fixes|Resolves|Part\s+of|Refs?)\s+#[1-9][0-9]*\b.*$", re.I)
_ISSUE_NUM_RE = re.compile(r"^#[1-9][0-9]*$")
_UNIT_ID_RE = re.compile(r"^[A-Za-z0-9_.-]+$")
_WILDCARD_WORDS = frozenset({"*", "all", "any", "none"})


@dataclasses.dataclass
class AirChangeDecl:
    kind: str  # "unit" or "header"
    target: str
    issue: str
    commit: str
    raw: str
    used: bool = False

    def display(self) -> str:
        prefix = "header:" if self.kind == "header" else ""
        return f"{prefix}{self.target} {self.issue}"


def extract_air_change_trailers(repo_root: str, rev_range: str) -> list[tuple[str, str]]:
    """Extract raw `(commit_sha, value)` pairs for `AIR-Change:` trailers in `rev_range`."""
    res = subprocess.run(
        ["git", "-C", repo_root, "log", "--format=%H%x1f%B%x1e", rev_range],
        capture_output=True,
        text=True,
    )
    if res.returncode != 0:
        detail = (res.stderr or res.stdout).strip()
        raise BaselineError(f"cannot read commit trailers for {rev_range!r}: {detail}")

    out: list[tuple[str, str]] = []
    for raw_rec in res.stdout.split("\x1e"):
        rec = raw_rec.strip("\r\n")
        if not rec or "\x1f" not in rec:
            continue
        sha, body = rec.split("\x1f", 1)
        sha = sha.strip()
        paragraphs = [p for p in re.split(r"\r?\n[ \t]*\r?\n", body.strip()) if p.strip()]
        if len(paragraphs) < 2:
            continue
        last_lines = [ln.rstrip("\r") for ln in paragraphs[-1].splitlines() if ln.strip()]
        if not last_lines:
            continue

        # A final paragraph is a trailer block iff every line is a trailer (`Key: val`),
        # an RFC-822 continuation of a trailer, or a standard GitHub issue footer (`Closes #N`).
        unfolded: list[tuple[str, str]] = []
        is_trailer_block = True
        for line in last_lines:
            if line[0] in (" ", "\t"):
                if not unfolded:
                    is_trailer_block = False
                    break
                prev_key, prev_val = unfolded[-1]
                unfolded[-1] = (prev_key, f"{prev_val} {line.strip()}".strip())
                continue
            m = _TRAILER_LINE_RE.match(line)
            if m:
                unfolded.append((m.group(1), m.group(2).strip()))
            elif _ISSUE_FOOTER_RE.match(line):
                continue
            else:
                is_trailer_block = False
                break

        if not is_trailer_block:
            continue
        for key, val in unfolded:
            if key.lower() == "air-change":
                out.append((sha, val))
    return out


def parse_air_change_trailers(
    raw_trailers: list[tuple[str, str]],
    known_unit_keys: set[str],
) -> tuple[list[AirChangeDecl], list[str]]:
    decls: list[AirChangeDecl] = []
    errors: list[str] = []
    for sha, val in raw_trailers:
        short = sha[:12]
        parts = val.split()
        if len(parts) != 2:
            errors.append(
                f"invalid AIR-Change trailer in commit {short}: {val!r}; "
                f"expected 'AIR-Change: <unit_id> #<issue>' or 'AIR-Change: header:<path> #<issue>'"
            )
            continue
        target, issue = parts
        if not _ISSUE_NUM_RE.fullmatch(issue):
            errors.append(
                f"AIR-Change trailer in commit {short} has missing or invalid issue number {issue!r} "
                f"({val!r}; expected #<issue>)"
            )
            continue
        if any(ch in target for ch in "*?[]") or target.lower() in _WILDCARD_WORDS:
            errors.append(
                f"wildcards are forbidden in AIR-Change trailer (commit {short}: {val!r})"
            )
            continue
        if target.startswith("header:"):
            hdr_path = target[len("header:") :]
            if (
                not hdr_path
                or "\x00" in hdr_path
                or "\\" in hdr_path
                or hdr_path.startswith("/")
                or hdr_path.startswith("./")
                or hdr_path.endswith("/")
                or ".." in hdr_path.split("/")
                or hdr_path.lower() in _WILDCARD_WORDS
            ):
                errors.append(
                    f"invalid header path in AIR-Change trailer (commit {short}: {val!r})"
                )
                continue
            decls.append(AirChangeDecl(kind="header", target=hdr_path, issue=issue, commit=sha, raw=val))
        else:
            if not _UNIT_ID_RE.fullmatch(target) or target not in known_unit_keys:
                errors.append(
                    f"unknown unit_id {target!r} in AIR-Change trailer (commit {short}: {val!r}; "
                    f"checked units: {sorted(known_unit_keys)})"
                )
                continue
            decls.append(AirChangeDecl(kind="unit", target=target, issue=issue, commit=sha, raw=val))
    return decls, errors


def git_changed_paths_since(repo_root: str, baseline_sha: str, include_worktree: bool) -> set[str]:
    changed: set[str] = set()
    cmds = [["git", "-C", repo_root, "diff", "--name-only", baseline_sha, "HEAD"]]
    if include_worktree:
        cmds.append(["git", "-C", repo_root, "diff", "--name-only", baseline_sha])
    for cmd in cmds:
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode != 0:
            detail = (res.stderr or res.stdout).strip()
            raise BaselineError(f"cannot compute git diff against {baseline_sha[:12]}: {detail}")
        for line in res.stdout.splitlines():
            p = line.strip()
            if p:
                changed.add(p)
    return changed


def unit_header_map(unit: dict | None) -> dict[str, str]:
    if not unit or "headers" not in unit:
        return {}
    return {h["path"]: h["sha256"] for h in unit["headers"]}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--base-ref",
        default="origin/main",
        help="git ref for `git merge-base HEAD <base-ref>` baseline (default: origin/main)",
    )
    ap.add_argument(
        "--baseline-rev",
        help="explicit git commit/rev for baseline unit dump",
    )
    ap.add_argument(
        "--baseline-dump",
        help="pre-generated baseline metal_units_dump directory (skips baseline git worktree build)",
    )
    ap.add_argument(
        "--candidate-dump",
        help="pre-generated candidate metal_units_dump directory (skips candidate zig build)",
    )
    ap.add_argument(
        "--trailer-range",
        help="git commit range (<base>..<head>) for reading AIR-Change trailers when using --baseline-dump",
    )
    ap.add_argument(
        "--unit",
        action="append",
        default=[],
        help="repeatable unit id/name/alias filter (default: all quickgroup-llm static and generated units from the build dump)",
    )
    ap.add_argument("--repo-root", default=".", help="repository root")
    ap.add_argument(
        "--kernels",
        nargs="+",
        help="optional unit:kernel_name pairs (default: every entry emitted by the selected LLM units)",
    )
    ap.add_argument(
        "--metal-std",
        choices=("unit", "both", "metal3.2", "metal4.0"),
        default="unit",
        help="Metal language standard(s) to compile (default: unit's build-emitted std_flag)",
    )
    ap.add_argument("--skip-negative", action="store_true", help="skip AIR negative fixtures")
    args = ap.parse_args()

    with tempfile.TemporaryDirectory(prefix="qs-air-equiv.") as tmp:
        try:
            if args.trailer_range and not args.baseline_dump:
                raise BaselineError("--trailer-range may only be used together with --baseline-dump")

            if args.candidate_dump:
                cand_dump = load_unit_dump(args.candidate_dump, "candidate dump")
                cand_desc = str(Path(args.candidate_dump).resolve())
            else:
                cand_prefix = Path(tmp) / "candidate-prefix"
                cand_dump = build_unit_dump(args.repo_root, cand_prefix, "candidate")
                cand_desc = f"build({os.path.realpath(args.repo_root)})"

            baseline_sha: str | None = None
            if args.baseline_dump:
                base_dump = load_unit_dump(args.baseline_dump, "baseline dump")
                baseline_desc = str(Path(args.baseline_dump).resolve())
            else:
                if args.baseline_rev:
                    baseline_sha = resolve_git_rev(
                        args.repo_root,
                        ["rev-parse", "--verify", f"{args.baseline_rev}^{{commit}}"],
                        f"--baseline-rev {args.baseline_rev!r}",
                    )
                    baseline_desc = f"{baseline_sha[:12]} (explicit --baseline-rev {args.baseline_rev})"
                else:
                    baseline_sha = resolve_merge_base(args.repo_root, args.base_ref)
                    baseline_desc = f"{baseline_sha[:12]} (git merge-base HEAD {args.base_ref})"
                base_dump = build_baseline_dump_for_rev(args.repo_root, baseline_sha, tmp)

            base_units = index_units(base_dump)
            cand_units = index_units(cand_dump)

            selected_plan: list[tuple[str, list[str] | None]] = []
            if args.kernels:
                by_unit: dict[str, list[str]] = {}
                order: list[str] = []
                for spec in args.kernels:
                    if ":" not in spec:
                        raise BaselineError(f"invalid kernel spec {spec!r}; expected unit:kernel_name")
                    u_spec, fn_name = spec.split(":", 1)
                    u_key = resolve_unit_spec(u_spec, base_units, cand_units)
                    if u_key not in by_unit:
                        by_unit[u_key] = []
                        order.append(u_key)
                    by_unit[u_key].append(fn_name)
                selected_plan = [(u_key, by_unit[u_key]) for u_key in order]
            elif args.unit:
                seen_u: set[str] = set()
                for u_spec in args.unit:
                    u_key = resolve_unit_spec(u_spec, base_units, cand_units)
                    if u_key not in seen_u:
                        seen_u.add(u_key)
                        selected_plan.append((u_key, None))
            else:
                for u_key in default_llm_unit_keys(base_units, cand_units):
                    selected_plan.append((u_key, None))

            if not selected_plan:
                raise BaselineError("no units selected from build dump")

            selected_unit_keys = {u_key for u_key, _ in selected_plan}
            trailer_rev_range: str | None = None
            if baseline_sha is not None:
                trailer_rev_range = f"{baseline_sha}..HEAD"
            elif args.trailer_range:
                trailer_rev_range = args.trailer_range

            raw_trailers: list[tuple[str, str]] = []
            if trailer_rev_range is not None:
                raw_trailers = extract_air_change_trailers(args.repo_root, trailer_rev_range)
            decls, trailer_errs = parse_air_change_trailers(raw_trailers, selected_unit_keys)
            if trailer_errs:
                raise BaselineError("\n".join(trailer_errs))

            git_changed_paths: set[str] | None = None
            if baseline_sha is not None:
                git_changed_paths = git_changed_paths_since(
                    args.repo_root,
                    baseline_sha,
                    include_worktree=not bool(args.candidate_dump),
                )
        except BaselineError as exc:
            print(f"[FAIL] {exc}", file=sys.stderr)
            return 1

        print(f"metal_compiler: {metal_compiler_version()}")
        print(f"baseline_dump: {baseline_desc}")
        print(f"candidate_dump: {cand_desc}")

        if not args.skip_negative:
            neg_u = cand_units.get(selected_plan[0][0]) or next(iter(cand_units.values()))
            neg_std = neg_u["std_flag"]
            neg_flags = list(neg_u["modes"][0]["cli_flags"])
            if not run_negative_fixtures(tmp, neg_std, neg_flags):
                return 1

        # Build header membership and modification status across selected units.
        unit_headers: dict[str, set[str]] = {}
        header_to_units: dict[str, set[str]] = {}
        modified_headers: set[str] = set()
        for u_key, _ in selected_plan:
            base_u = base_units.get(u_key)
            cand_u = cand_units.get(u_key)
            b_hdrs = unit_header_map(base_u)
            c_hdrs = unit_header_map(cand_u)
            all_hdrs = set(b_hdrs) | set(c_hdrs)
            unit_headers[u_key] = all_hdrs
            for h_path in all_hdrs:
                header_to_units.setdefault(h_path, set()).add(u_key)
                if h_path in b_hdrs and h_path in c_hdrs:
                    if b_hdrs[h_path] != c_hdrs[h_path]:
                        modified_headers.add(h_path)
                elif base_u is not None and "headers" in base_u and cand_u is not None and "headers" in cand_u:
                    # Header was added to or removed from the unit's include set.
                    modified_headers.add(h_path)
                elif git_changed_paths is not None and h_path in git_changed_paths:
                    modified_headers.add(h_path)

        all_ok = True
        declared_summary: list[tuple[str, list[AirChangeDecl], list[str]]] = []

        for u_key, explicit_entries in selected_plan:
            base_u = base_units.get(u_key)
            cand_u = cand_units.get(u_key)

            hard_fail_lines: list[str] = []
            change_reasons: list[str] = []
            change_lines: list[str] = []
            pass_lines: list[str] = []

            if base_u is None:
                change_reasons.append("unit added")
                change_lines.append(f"{u_key}: unit present in candidate dump but missing from baseline dump")
            elif cand_u is None:
                change_reasons.append("unit removed")
                change_lines.append(f"{u_key}: unit present in baseline dump but missing from candidate dump")
            else:
                disp = unit_display_name(cand_u)
                base_entries = list(base_u["entries"])
                cand_entries = list(cand_u["entries"])
                if not base_entries:
                    hard_fail_lines.append(f"[FAIL] {disp}: baseline unit dump has no declared entries")
                if not cand_entries:
                    hard_fail_lines.append(f"[FAIL] {disp}: candidate unit dump has no declared entries")
                if base_entries and cand_entries and base_entries != cand_entries:
                    change_reasons.append("entries changed")
                    change_lines.append(f"{disp}: emitted entry-point list mismatch:")
                    change_lines.append(f"  baseline:  {base_entries}")
                    change_lines.append(f"  candidate: {cand_entries}")

                if explicit_entries is not None:
                    entries_to_check = explicit_entries
                    for fn_name in explicit_entries:
                        if fn_name not in base_entries:
                            hard_fail_lines.append(
                                f"[FAIL] {disp}:{fn_name}: entry missing from baseline emitted entries {base_entries}"
                            )
                        if fn_name not in cand_entries:
                            hard_fail_lines.append(
                                f"[FAIL] {disp}:{fn_name}: entry missing from candidate emitted entries {cand_entries}"
                            )
                else:
                    entries_to_check = list(dict.fromkeys([*base_entries, *cand_entries]))

                if entries_to_check:
                    base_modes = list(base_u["modes"])
                    cand_modes = list(cand_u["modes"])
                    if len(base_modes) != len(cand_modes):
                        change_reasons.append(f"mode count changed ({len(base_modes)}->{len(cand_modes)})")
                        change_lines.append(
                            f"{disp}: mode count mismatch (baseline={len(base_modes)}, candidate={len(cand_modes)})"
                        )

                    if base_u["std_flag"] != cand_u["std_flag"]:
                        change_reasons.append(f"std_flag changed ({base_u['std_flag']}->{cand_u['std_flag']})")
                        change_lines.append(
                            f"{disp}: emitted std_flag mismatch "
                            f"(baseline={base_u['std_flag']!r}, candidate={cand_u['std_flag']!r})"
                        )
                    base_std_flags = std_flags_for_unit(args.metal_std, base_u["std_flag"])
                    cand_std_flags = std_flags_for_unit(args.metal_std, cand_u["std_flag"])

                    mode_pairs = list(zip(base_modes, cand_modes))
                    base_src_path = base_dump["dir"] / base_u["source_file"]
                    cand_src_path = cand_dump["dir"] / cand_u["source_file"]

                    compiled_pairs: list[tuple[str, str, dict, dict, str, str]] = []
                    for mode_idx, (bm, cm) in enumerate(mode_pairs):
                        if bm["mode"] != cm["mode"] or bm["cli_flags"] != cm["cli_flags"]:
                            change_reasons.append(f"compile options changed ({bm['mode']}->{cm['mode']})")
                            change_lines.append(f"{disp}: emitted compile-option mismatch:")
                            change_lines.append(f"  baseline:  {format_mode_flags(base_u['std_flag'], bm)}")
                            change_lines.append(f"  candidate: {format_mode_flags(cand_u['std_flag'], cm)}")

                        for std_idx, (b_std, c_std) in enumerate(zip(base_std_flags, cand_std_flags)):
                            try:
                                base_ll = compile_file_to_air_ll(
                                    base_src_path,
                                    tmp,
                                    f"base_{u_key}_m{mode_idx}_s{std_idx}",
                                    b_std,
                                    bm["cli_flags"],
                                )
                                cand_ll = compile_file_to_air_ll(
                                    cand_src_path,
                                    tmp,
                                    f"cand_{u_key}_m{mode_idx}_s{std_idx}",
                                    c_std,
                                    cm["cli_flags"],
                                )
                            except RuntimeError as exc:
                                print(f"[FAIL] {exc}", file=sys.stderr)
                                return 1
                            compiled_pairs.append((b_std, c_std, bm, cm, base_ll, cand_ll))

                    for fn_name in entries_to_check:
                        ok = True
                        diff: list[str] = []
                        n_base = 0
                        n_cand = 0
                        missing_err: str | None = None
                        std_labels: list[str] = []
                        mode_labels: list[str] = []

                        for b_std, c_std, bm, cm, base_ll, cand_ll in compiled_pairs:
                            std_labels.append(c_std.removeprefix("-std="))
                            mode_labels.append(cm["mode"])
                            try:
                                ok_s, diff_s, nb_s, nc_s = compare_kernel(base_ll, cand_ll, fn_name)
                            except KeyError as exc:
                                ok = False
                                missing_err = str(exc)
                                break
                            if n_base == 0:
                                n_base, n_cand = nb_s, nc_s
                            if not ok_s and ok:
                                ok = False
                                diff = diff_s
                                n_base, n_cand = nb_s, nc_s

                        if missing_err is not None:
                            in_base = fn_name in base_entries
                            in_cand = fn_name in cand_entries
                            if in_base != in_cand:
                                kind_lbl = "removed" if in_base else "added"
                                change_reasons.append(f"{fn_name} ({kind_lbl})")
                                change_lines.append(f"{disp}:{fn_name} ({missing_err})")
                            else:
                                hard_fail_lines.append(f"[FAIL] {disp}:{fn_name} ({missing_err})")
                        elif ok:
                            std_label = "+".join(dict.fromkeys(std_labels))
                            mode_label = "+".join(dict.fromkeys(mode_labels))
                            flags_str = " ".join(cand_modes[0]["cli_flags"])
                            pass_lines.append(
                                f"[PASS] {disp}:{fn_name} "
                                f"(AIR+attrs+!air.kernel identical {std_label}, mode={mode_label}, "
                                f"flags=[{flags_str}], {n_base} IR lines, unit={cand_u['name']})"
                            )
                        else:
                            change_reasons.append(f"{fn_name} (diff={len(diff)} lines)")
                            change_lines.append(
                                f"{disp}:{fn_name} (baseline={n_base}, candidate={n_cand}, diff={len(diff)} lines)"
                            )
                            for line in diff[:80]:
                                change_lines.append("  " + line)
                            if len(diff) > 80:
                                change_lines.append(f"  ... ({len(diff) - 80} more diff lines)")

            for line in pass_lines:
                print(line)

            if hard_fail_lines:
                all_ok = False
                for line in hard_fail_lines:
                    print(line)

            if change_reasons:
                covering = [
                    d
                    for d in decls
                    if (d.kind == "unit" and d.target == u_key)
                    or (
                        d.kind == "header"
                        and d.target in unit_headers.get(u_key, set())
                        and d.target in modified_headers
                    )
                ]
                if covering and not hard_fail_lines:
                    for d in covering:
                        d.used = True
                    issues_str = ", ".join(dict.fromkeys(d.issue for d in covering))
                    via_str = ", ".join(dict.fromkeys(d.display() for d in covering))
                    print(f"[DECLARED] {u_key} ({issues_str}; via {via_str})")
                    for line in change_lines:
                        if line.startswith("  "):
                            print(line)
                        else:
                            print(f"[DECLARED] {line}")
                    declared_summary.append((u_key, covering, change_reasons))
                else:
                    all_ok = False
                    for line in change_lines:
                        if line.startswith("  "):
                            print(line)
                        else:
                            print(f"[FAIL] {line}")
                    if not covering:
                        print(f"[FAIL] {u_key}: undeclared AIR/flag/entry change. If intentional, add commit trailer:")
                        print(f"  AIR-Change: {u_key} #<issue>")
                        mod_unit_hdrs = sorted(unit_headers.get(u_key, set()) & modified_headers)
                        for h_path in mod_unit_hdrs:
                            print(f"  (or for shared header change: AIR-Change: header:{h_path} #<issue>)")

        # Fail closed on any unused, unknown-header, or unmodified-header AIR-Change trailer.
        for d in decls:
            short = d.commit[:12]
            if d.kind == "unit":
                if not d.used:
                    all_ok = False
                    print(
                        f"[FAIL] AIR-Change: {d.display()} (commit {short}): "
                        f"declared unit has no AIR, flag, or entry-point change"
                    )
            else:
                if d.target not in header_to_units:
                    all_ok = False
                    print(
                        f"[FAIL] AIR-Change: {d.display()} (commit {short}): "
                        f"header is not included by any checked unit"
                    )
                elif d.target not in modified_headers:
                    all_ok = False
                    print(
                        f"[FAIL] AIR-Change: {d.display()} (commit {short}): "
                        f"header was not modified between baseline and candidate"
                    )
                elif not d.used:
                    all_ok = False
                    print(
                        f"[FAIL] AIR-Change: {d.display()} (commit {short}): "
                        f"declared header produced no AIR, flag, or entry-point change in any including unit"
                    )

        if declared_summary:
            print("Declared AIR changes (reviewer verdict must name these units):")
            for u_key, covering, reasons in declared_summary:
                issues_str = ", ".join(dict.fromkeys(d.issue for d in covering))
                via_str = ", ".join(dict.fromkeys(d.display() for d in covering))
                print(f"  - {u_key} ({issues_str}; via {via_str}): {', '.join(reasons)}")

    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
