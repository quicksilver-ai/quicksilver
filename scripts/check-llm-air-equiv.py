#!/usr/bin/env python3
from __future__ import annotations
# SPDX-License-Identifier: Apache-2.0
"""Verify Metal AIR + host launch-geometry + runtime compile-option equivalence for `quickgroup-llm`.

Baseline resolution:
  - By default, resolves `git merge-base HEAD <base-ref>` (default `origin/main`) for
    each requested unit's repo-relative shader path, `src/ext/llm.zig`, and `src/c/qs_metal.m`,
    and prints the exact baseline SHA.
  - Pass `--baseline-path` (with optional `--baseline-rev`) or `--baseline-file` to compare
    against a different shader path (for example, a pre-migration monolith).
  - Never hard-codes a fixed commit SHA.

Allowed AIR normalization (exact, nothing else):
  1. Fold `qs_bf16 { bits }` struct-field GEPs into plain `bfloat` element GEPs.
  2. Ignore `nuw`/`nsw` flags on integer instructions (`add`, `sub`, `mul`, `shl`).
  (Plus translation-unit-local numeric IDs: `#N` attribute group refs and `!N` metadata refs.)

NOT normalized (strictly enforced):
  - Kernel function signature (unused Metal system-value arguments fail the check).
  - Instruction sequence, opcodes, operand order, vector widths, load/store alignment.
  - Address spaces, fast-math flags, `air.*`/`llvm.*` intrinsic calls, and loop/CFG structure.
  - Host launch tuple `(dispatch_kind, grid, tg, buf_slots, setBytes_slot, setBytes_size)`.
  - Runtime MTLLibrary compile-option & PSO-descriptor tuple (`math_mode`, `lang_ver`,
    `mtl_math_mode`, `fast_math`, `preserve_invariance`, `macros`, `pso_options`).
"""

import argparse
import difflib
import os
import re
import subprocess
import sys
import tempfile


KERNEL_TO_HOST_DISPATCH = {
    "qs_llm_greedy_argmax_bf16": ("dispatchGreedyArgmaxMetal", 8),
    "qs_llm_greedy_argmax_f32": ("dispatchGreedyArgmaxMetal", 8),
    "qs_llm_gdn_step_bf16": ("dispatchGdnStepMetal", 16),
    "qs_llm_combine_bf16": ("dispatchCombineMetal", 12),
    "qs_llm_rmsnorm_residual_bf16": ("dispatchRmsNormResidualMetal", 16),
    "qs_llm_fused_gate_up_bf16": ("dispatchFusedGateUpImpl", 16),
    "qs_llm_moe_route_topk_bf16": ("dispatchMoeRouteTopKMetal", 32),
    "qs_llm_moe_route_topk_bf16_out_bf16": ("dispatchMoeRouteTopKMetal", 32),
    "qs_llm_rope_paged_kv_bf16": ("dispatchRopePagedKvMetal", 48),
    "qs_llm_rope_positions_bf16": ("dispatchRopePositionsMetal", 88),
    "qs_llm_rope_positions_f32": ("dispatchRopePositionsMetal", 88),
    "qs_llm_paged_gqa_attn_bf16": ("dispatchPagedGqaAttnMetal", 48),
    "qs_llm_dense_gqa_attn_bf16": ("dispatchDenseGqaAttnMetal", 96),
}


def read_text(path: str) -> str:
    with open(path, "r", encoding="utf-8") as f:
        return f.read()


def assemble_portable(header_src: str, kernel_src: str) -> str:
    needle = '#include "qs_kernel.h"'
    idx = kernel_src.find(needle)
    if idx < 0:
        raise RuntimeError('missing `#include "qs_kernel.h"` in kernel unit')
    return kernel_src[:idx] + header_src + "\n" + kernel_src[idx + len(needle):]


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


class BaselineError(RuntimeError):
    """User-facing failure when baseline git revision, path, or file cannot be resolved."""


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


def git_show(repo_root: str, rev: str, rel_path: str) -> str:
    res = subprocess.run(
        ["git", "-C", repo_root, "show", f"{rev}:{rel_path}"],
        capture_output=True,
        text=True,
    )
    if res.returncode != 0:
        detail = (res.stderr or res.stdout).strip()
        raise BaselineError(
            f"baseline path {rel_path!r} not found at rev {rev[:12]} "
            f"(pass --baseline-path, --baseline-rev, or --baseline-file; git: {detail})"
        )
    return res.stdout


def git_show_optional(repo_root: str, rev: str, rel_path: str) -> str | None:
    res = subprocess.run(
        ["git", "-C", repo_root, "show", f"{rev}:{rel_path}"],
        capture_output=True,
        text=True,
    )
    return res.stdout if res.returncode == 0 else None


def compile_to_air_ll(
    msl_src: str,
    tmpdir: str,
    tag: str,
    std: str = "metal3.2",
    math_mode: str = "precise",
) -> str:
    src_path = os.path.join(tmpdir, f"{tag}_{std}_{math_mode}.metal")
    ll_path = os.path.join(tmpdir, f"{tag}_{std}_{math_mode}.ll")
    with open(src_path, "w", encoding="utf-8") as f:
        f.write(msl_src)
    # Match `src/backend/math_mode.zig` `spec(mode, .metal_cli)` exactly.
    mode_flags = {
        "precise": ["-fmetal-math-mode=safe", "-fmetal-math-fp32-functions=precise", "-DQS_REQUIRE_PRECISE=1"],
        "mlx_safe": ["-fmetal-math-mode=safe", "-fmetal-math-fp32-functions=fast", "-DQS_REQUIRE_PRECISE=1", "-DQS_FP_CONTRACT_ON=1"],
        "fast": ["-fmetal-math-mode=fast", "-fmetal-math-fp32-functions=fast", "-DQS_FAST_MATH=1"],
    }
    if math_mode not in mode_flags:
        raise ValueError(f"unsupported math_mode '{math_mode}' (relaxed is deleted)")
    cmd = [
        "xcrun",
        "-sdk",
        "macosx",
        "metal",
        f"-std={std}",
        *mode_flags[math_mode],
        "-O2",
        "-S",
        "-emit-llvm",
        src_path,
        "-o",
        ll_path,
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"metal compile ({std}, {math_mode}) failed for {tag}:\n{res.stderr}")
    return read_text(ll_path)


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

    # Entry format: !{void (...)* @fn_name, !kernel_attrs, !arg_list}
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


def extract_zig_fn_body(zig_src: str, fn_name: str) -> str:
    m = re.search(rf"fn {re.escape(fn_name)}\([^)]*\)[^{{]*\{{", zig_src)
    if not m:
        raise KeyError(f"host function {fn_name} not found")
    depth = 0
    i = m.end() - 1
    while i < len(zig_src):
        if zig_src[i] == "{":
            depth += 1
        elif zig_src[i] == "}":
            depth -= 1
            if depth == 0:
                break
        i += 1
    return zig_src[m.end() : i]


def extract_launch_tuple(zig_src: str, dispatch_fn: str, expected_param_bytes: int) -> dict:
    body = extract_zig_fn_body(zig_src, dispatch_fn)
    buf_slots = tuple(int(s) for s in re.findall(r"enc\.setTensor(?:ReadOnly)?\([^,]+,\s*(\d+)\)", body))
    val_slots = tuple(int(s) for s in re.findall(r"enc\.setValue\([^,]+,\s*&[^,]+,\s*(\d+)\)", body))
    lm = re.search(r"enc\.(launchThreadgroups|launchThreads)\(ticket,\s*(\.\{[^}]+\}),\s*(\.\{[^}]+\})\)", body)
    if not lm:
        raise KeyError(f"launch call not found in {dispatch_fn}")
    kind = lm.group(1)
    grid = re.sub(r"\s+", " ", lm.group(2).strip())
    tg = re.sub(r"\s+", " ", lm.group(3).strip())
    pm = re.search(r"(getLlmPso|getGroupLlmPso|getGroupLlmTranscendentalPso)\(", body)
    pso_helper = pm.group(1) if pm else "inline"
    return {
        "dispatch": kind,
        "grid": grid,
        "tg": tg,
        "buf_count": len(buf_slots),
        "buf_slots": buf_slots,
        "setBytes_slots": val_slots,
        "setBytes_size": expected_param_bytes,
        "pso_helper": pso_helper,
    }


def parse_manifest_math_modes(tsv_text: str) -> dict[str, str]:
    """Parse `packages/groups/llm/backends.tsv` math modes keyed by `quickgroup_llm` constant names."""
    rel_to_const = {
        "kernels/qs_llm_core.qk.hpp": "CORE_MATH_MODE",
        "kernels/qs_llm_transcendental.qk.hpp": "TRANSCENDENTAL_MATH_MODE",
    }
    modes: dict[str, str] = {}
    for raw in tsv_text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        cols = line.split("\t")
        if len(cols) >= 3 and cols[0] in rel_to_const:
            modes[rel_to_const[cols[0]]] = cols[2]
    return modes


def load_manifest_math_modes(repo_root: str) -> dict[str, str]:
    """Read single-owner `backends.tsv` math modes keyed by `quickgroup_llm` constant names."""
    path = os.path.join(repo_root, "packages/groups/llm/backends.tsv")
    if not os.path.isfile(path):
        return {}
    return parse_manifest_math_modes(read_text(path))


def extract_compile_tuple(
    zig_src: str,
    metal_m_src: str,
    dispatch_fn: str,
    manifest_modes: dict[str, str] | None = None,
    metal_units_src: str | None = None,
) -> dict:
    body = extract_zig_fn_body(zig_src, dispatch_fn)
    pm = re.search(r"(getLlmPso|getGroupLlmPso|getGroupLlmTranscendentalPso)\(", body)
    if pm:
        helper_body = extract_zig_fn_body(zig_src, pm.group(1))
    else:
        helper_body = body

    def parse_mode(src: str) -> str | None:
        m = re.search(
            r"\.math_mode\s*=\s*(?:if\s*\([^)]*==\s*\.metal\)\s*)?\.([a-zA-Z0-9_]+)",
            src,
        )
        if m:
            return m.group(1)
        rm = re.search(r"\.math_mode\s*=\s*resolveGroupMathMode\([^,]+,\s*kg_llm\.([A-Z0-9_]+)\)", src)
        if rm:
            cname = rm.group(1)
            if not manifest_modes or cname not in manifest_modes:
                raise KeyError(f"manifest math mode {cname} not found in backends.tsv")
            declared = manifest_modes[cname]
            rbody = extract_zig_fn_body(zig_src, "resolveGroupMathMode")
            arm_m = re.search(
                rf"\.{re.escape(declared)}\s*=>\s*(?:if\s*\([^)]*==\s*\.metal\)\s*)?\.([a-zA-Z0-9_]+)",
                rbody,
            )
            if arm_m:
                return arm_m.group(1)
            # Post-#520 MM-1: resolveGroupMathMode delegates to metal_units.llmUnitMathMode.
            if "metal_units.llmUnitMathMode(" in rbody:
                if not metal_units_src:
                    raise KeyError("resolveGroupMathMode delegates to metal_units.llmUnitMathMode, but src/metal_units.zig was not loaded")
                mu_body = extract_zig_fn_body(metal_units_src, "llmUnitMathMode")
                mu_arm = re.search(
                    rf"\.{re.escape(declared)}\s*=>\s*(?:if\s*\([^)]*\)\s*)?\.([a-zA-Z0-9_]+)",
                    mu_body,
                )
                if mu_arm:
                    return mu_arm.group(1)
                raise KeyError(f"metal_units.llmUnitMathMode arm for .{declared} not found")
            raise KeyError(f"resolveGroupMathMode arm for .{declared} not found")
        return None

    math_mode = parse_mode(helper_body)
    if not math_mode:
        bm = re.search(r"(groupLlm[A-Za-z0-9_]*Bundle)\(", helper_body)
        if bm:
            helper_body = extract_zig_fn_body(zig_src, bm.group(1))
            math_mode = parse_mode(helper_body)
    if not math_mode:
        raise KeyError(f".math_mode not found for {dispatch_fn}")
    # Extract actual MTLCompileOptions & MTLComputePipelineDescriptor flags from qs_metal.m.
    lang_ver = "detect_metal_version()" if "opts.languageVersion = lang_ver;" in metal_m_src else "unknown"
    preserve_inv = "YES" if "opts.preserveInvariance = YES" in metal_m_src else "default(NO)"
    pso_opts_m = re.search(r"newComputePipelineStateWithDescriptor:pdesc\s+options:([A-Za-z0-9_| ]+)", metal_m_src)
    pso_opts = re.sub(r"\s+", " ", pso_opts_m.group(1).strip()) if pso_opts_m else "unknown"
    pso_helper = pm.group(1) if pm else "direct"
    if math_mode == "precise":
        mtl_math = "MTLMathModeSafe(fp32=Precise)"
        macros = "QS_REQUIRE_PRECISE=1"
        # Raw `qs_llm.metal` (getLlmPso) has no qs_kernel.h `#pragma STDC FP_CONTRACT OFF`,
        # so MTLMathModeSafe defaults to FP contraction ON; qs_kernel.h units default to OFF.
        fp_contract = "default(ON)" if pso_helper == "getLlmPso" else "OFF"
    elif math_mode == "mlx_safe":
        mtl_math = "MTLMathModeSafe(fp32=Fast)"
        macros = "QS_REQUIRE_PRECISE=1,QS_FP_CONTRACT_ON=1"
        fp_contract = "ON"
    elif math_mode == "fast":
        mtl_math = "MTLMathModeFast(fp32=Fast)"
        macros = "QS_FAST_MATH=1"
        fp_contract = "ON"
    else:
        raise ValueError(f"unsupported math_mode '{math_mode}' (relaxed is deleted)")
    return {
        "math_mode": math_mode,
        "lang_ver": lang_ver,
        "mtl_math": mtl_math,
        "preserve_invariance": preserve_inv,
        "macros": macros,
        "fp_contract": fp_contract,
        "pso_options": pso_opts,
    }


def compile_tuples_equiv(base_c: dict, cand_c: dict) -> bool:
    """Compare effective runtime compile options.

    A raw `src/metal/qs_llm.metal` baseline (`getLlmPso`, `.precise` without `qs_kernel.h`)
    compiles with `MTLMathModeSafe` + default FP contraction ON; a moved `qs_kernel.h` unit
    compiles with identical effective options under `.mlx_safe` (`MTLMathModeSafe` +
    `QS_REQUIRE_PRECISE=1` + `QS_FP_CONTRACT_ON=1`) or `.precise` (when AIR is identical).
    """
    for k in ("lang_ver", "mtl_math", "preserve_invariance", "pso_options"):
        if base_c[k] != cand_c[k]:
            return False
    if base_c["math_mode"] == cand_c["math_mode"]:
        return True
    if base_c["math_mode"] == "precise" and base_c["fp_contract"] == "default(ON)" and cand_c["math_mode"] == "mlx_safe":
        return True
    return False


def format_launch(t: dict) -> str:
    return (
        f"dispatch={t['dispatch']} grid={t['grid']} tg={t['tg']} "
        f"bufs={t['buf_count']}{list(t['buf_slots'])} setBytes={t['setBytes_size']}B@{list(t['setBytes_slots'])}"
    )


def format_compile(c: dict) -> str:
    return (
        f"math_mode=.{c['math_mode']} mtl={c['mtl_math']} lang={c['lang_ver']} "
        f"preserveInv={c['preserve_invariance']} macros={c['macros']} pso={c['pso_options']}"
    )


def run_negative_fixtures(tmpdir: str, metal_m_src: str) -> bool:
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
    base_ll = compile_to_air_ll(base_src, tmpdir, "neg_base")
    fma_ll = compile_to_air_ll(mut_fma_src, tmpdir, "neg_fma")
    attr_ll = compile_to_air_ll(mut_attr_src, tmpdir, "neg_attr")
    main_adv_ll = compile_to_air_ll(main_advanced_src, tmpdir, "neg_main_adv")
    drop_const_ll = compile_to_air_ll(mut_drop_const_src, tmpdir, "neg_drop_const")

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
    host_a = "fn dispatchNeg() void { const b = .{ .math_mode = .precise }; try enc.setTensorReadOnly(a, 0); try enc.setValue(P, &p, 1); try enc.launchThreads(ticket, .{ n, 1, 1 }, .{ 256, 1, 1 }); }"
    host_b = "fn dispatchNeg() void { const b = .{ .math_mode = .precise }; try enc.setTensorReadOnly(a, 0); try enc.setValue(P, &p, 1); try enc.launchThreadgroups(ticket, .{ g, 1, 1 }, .{ 256, 1, 1 }); }"
    host_c = "fn dispatchNeg() void { const b = .{ .math_mode = .fast }; try enc.setTensorReadOnly(a, 0); try enc.setValue(P, &p, 1); try enc.launchThreads(ticket, .{ n, 1, 1 }, .{ 256, 1, 1 }); }"
    if extract_launch_tuple(host_a, "dispatchNeg", 16) == extract_launch_tuple(host_b, "dispatchNeg", 16):
        print("[FAIL] negative fixture (launch kind mismatch) unexpectedly PASSED", file=sys.stderr)
        return False
    if extract_compile_tuple(host_a, metal_m_src, "dispatchNeg") == extract_compile_tuple(host_c, metal_m_src, "dispatchNeg"):
        print("[FAIL] negative fixture (compile-option math_mode mismatch) unexpectedly PASSED", file=sys.stderr)
        return False
    print("[PASS] negative fixture: fma -> mul+add rejected")
    print("[PASS] negative fixture: unused system-value attribute rejected")
    print("[PASS] negative fixture: stale-base revert against advanced main rejected")
    print("[PASS] negative fixture: drop const on input buffer (air.read -> air.read_write) rejected")
    print("[PASS] negative fixture: launch kind/grid mismatch rejected")
    print("[PASS] negative fixture: runtime compile-option math_mode mismatch rejected")
    return True


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--base-ref",
        default="origin/main",
        help="git ref for `git merge-base HEAD <base-ref>` baseline (default: origin/main)",
    )
    ap.add_argument(
        "--baseline-rev",
        help="explicit git rev override (only for re-checking ops already moved before merge-base)",
    )
    ap.add_argument(
        "--baseline-path",
        default=None,
        help="repo-relative baseline Metal shader path in git (default: each requested unit's own repo-relative path at baseline rev)",
    )
    ap.add_argument("--baseline-file", help="optional baseline Metal file override")
    ap.add_argument(
        "--unit",
        action="append",
        default=[],
        help="repeatable unit=repo_rel_path override (default: quickgroup-llm core & transcendental)",
    )
    ap.add_argument("--repo-root", default=".", help="repository root containing packages/groups and src/")
    ap.add_argument("--kernels", nargs="+", required=True, help="unit:kernel_name pairs")
    ap.add_argument(
        "--metal-std",
        choices=("both", "metal3.2", "metal4.0"),
        default="both",
        help="Metal language standard(s) to compile and compare (default: both)",
    )
    ap.add_argument("--skip-negative", action="store_true", help="skip negative fixtures")
    args = ap.parse_args()

    unit_paths: dict[str, str] = {}
    unit_rel_paths: dict[str, str | None] = {}
    if args.unit:
        abs_root = os.path.realpath(args.repo_root)
        for u_spec in args.unit:
            if "=" not in u_spec:
                ap.error(f"invalid --unit {u_spec!r}; expected name=path")
            u_name, u_raw = u_spec.split("=", 1)
            if os.path.isabs(u_raw):
                unit_paths[u_name] = u_raw
                rel = os.path.relpath(os.path.realpath(u_raw), abs_root)
                unit_rel_paths[u_name] = None if rel.startswith("..") else rel.replace(os.sep, "/")
            else:
                unit_paths[u_name] = os.path.join(args.repo_root, u_raw)
                unit_rel_paths[u_name] = os.path.normpath(u_raw).replace(os.sep, "/")
    else:
        default_units = {
            "core": "packages/groups/llm/kernels/qs_llm_core.qk.hpp",
            "transcendental": "packages/groups/llm/kernels/qs_llm_transcendental.qk.hpp",
        }
        for u_name, u_rel in default_units.items():
            unit_paths[u_name] = os.path.join(args.repo_root, u_rel)
            unit_rel_paths[u_name] = u_rel

    parsed_kernels: list[tuple[str, str]] = []
    for spec in args.kernels:
        if ":" not in spec:
            ap.error(f"invalid kernel spec {spec!r}; expected unit:kernel_name")
        unit, fn_name = spec.split(":", 1)
        if unit not in unit_paths:
            ap.error(f"unknown unit {unit!r}; expected one of {sorted(unit_paths)}")
        parsed_kernels.append((unit, fn_name))

    try:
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

        unit_baseline_msl: dict[str, tuple[str, str]] = {}
        if args.baseline_file:
            if not os.path.isfile(args.baseline_file):
                raise BaselineError(f"baseline file not found: {args.baseline_file!r}")
            shared_base_msl = read_text(args.baseline_file)
            for unit, _ in parsed_kernels:
                unit_baseline_msl[unit] = ("baseline", shared_base_msl)
            msl_source_desc = args.baseline_file
        elif args.baseline_path is not None:
            shared_base_msl = git_show(args.repo_root, baseline_sha, args.baseline_path)
            for unit, _ in parsed_kernels:
                unit_baseline_msl[unit] = ("baseline", shared_base_msl)
            msl_source_desc = f"{baseline_sha[:12]}:{args.baseline_path}"
        else:
            desc_parts: list[str] = []
            for unit, _ in parsed_kernels:
                if unit in unit_baseline_msl:
                    continue
                u_rel = unit_rel_paths[unit]
                if not u_rel:
                    raise BaselineError(
                        f"unit {unit!r} path {unit_paths[unit]!r} is outside repo root "
                        "(pass --baseline-path or --baseline-file)"
                    )
                unit_baseline_msl[unit] = (f"base_{unit}", git_show(args.repo_root, baseline_sha, u_rel))
                desc_parts.append(f"{unit}={u_rel}")
            msl_source_desc = f"{baseline_sha[:12]}:per-unit ({', '.join(desc_parts)})"

        base_host_zig = git_show(args.repo_root, baseline_sha, "src/ext/llm.zig")
        cand_host_zig = read_text(os.path.join(args.repo_root, "src/ext/llm.zig"))
        base_metal_units = git_show_optional(args.repo_root, baseline_sha, "src/metal_units.zig")
        cand_metal_units_path = os.path.join(args.repo_root, "src/metal_units.zig")
        cand_metal_units = read_text(cand_metal_units_path) if os.path.isfile(cand_metal_units_path) else None
        base_metal_m = git_show(args.repo_root, baseline_sha, "src/c/qs_metal.m")
        cand_metal_m = read_text(os.path.join(args.repo_root, "src/c/qs_metal.m"))
        base_backends_tsv = git_show_optional(args.repo_root, baseline_sha, "packages/groups/llm/backends.tsv")
        base_manifest_modes = parse_manifest_math_modes(base_backends_tsv) if base_backends_tsv is not None else {}
        cand_manifest_modes = load_manifest_math_modes(args.repo_root)

        hdr_src = read_text(os.path.join(args.repo_root, "packages/groups/common/include/qs_kernel.h"))
        needs_base_hdr = any('#include "qs_kernel.h"' in src for _, src in unit_baseline_msl.values())
        base_hdr_src = (
            git_show(args.repo_root, baseline_sha, "packages/groups/common/include/qs_kernel.h")
            if needs_base_hdr
            else ""
        )
    except BaselineError as exc:
        print(f"[FAIL] {exc}", file=sys.stderr)
        return 1

    print(f"metal_compiler: {metal_compiler_version()}")
    print(f"baseline_sha: {baseline_desc}")
    print(f"baseline_msl: {msl_source_desc}")
    print(f"baseline_host: {baseline_sha[:12]}:src/ext/llm.zig")
    all_ok = True
    with tempfile.TemporaryDirectory() as tmp:
        if not args.skip_negative:
            if not run_negative_fixtures(tmp, cand_metal_m):
                return 1

        stds = ("metal3.2", "metal4.0") if args.metal_std == "both" else (args.metal_std,)
        compiled_baselines: dict[tuple[str, tuple[str, ...], str], str] = {}
        compiled_units: dict[tuple[tuple[str, tuple[str, ...]], str], str] = {}

        for unit, fn_name in parsed_kernels:
            base_tag, raw_base_msl = unit_baseline_msl[unit]
            base_mode = "precise"
            cand_mode = "precise"
            if fn_name in KERNEL_TO_HOST_DISPATCH:
                dfn_pre, _ = KERNEL_TO_HOST_DISPATCH[fn_name]
                cand_mode = extract_compile_tuple(
                    cand_host_zig, cand_metal_m, dfn_pre, cand_manifest_modes, cand_metal_units
                )["math_mode"]
                if '#include "qs_kernel.h"' in raw_base_msl:
                    base_mode = extract_compile_tuple(
                        base_host_zig, base_metal_m, dfn_pre, base_manifest_modes, base_metal_units
                    )["math_mode"]
            base_key = (base_tag, (base_mode,))
            unit_key = (unit, (cand_mode,))
            for std in stds:
                if (base_key[0], base_key[1], std) not in compiled_baselines:
                    b_msl = assemble_portable(base_hdr_src, raw_base_msl) if '#include "qs_kernel.h"' in raw_base_msl else raw_base_msl
                    compiled_baselines[(base_key[0], base_key[1], std)] = compile_to_air_ll(
                        b_msl, tmp, f"{base_tag}_{base_mode}", std=std, math_mode=base_mode
                    )
                if (unit_key, std) not in compiled_units:
                    unit_src = read_text(unit_paths[unit])
                    msl = assemble_portable(hdr_src, unit_src) if '#include "qs_kernel.h"' in unit_src else unit_src
                    compiled_units[(unit_key, std)] = compile_to_air_ll(
                        msl, tmp, f"{unit}_{cand_mode}", std=std, math_mode=cand_mode
                    )

            ok = True
            diff: list[str] = []
            n_base = 0
            n_cand = 0
            for std in stds:
                ok_s, diff_s, nb_s, nc_s = compare_kernel(
                    compiled_baselines[(base_key[0], base_key[1], std)],
                    compiled_units[(unit_key, std)],
                    fn_name,
                )
                if n_base == 0:
                    n_base, n_cand = nb_s, nc_s
                if not ok_s and ok:
                    ok = False
                    diff = diff_s
                    n_base, n_cand = nb_s, nc_s

            extra_info = ""
            if fn_name in KERNEL_TO_HOST_DISPATCH:
                dfn, pbytes = KERNEL_TO_HOST_DISPATCH[fn_name]
                cand_launch = extract_launch_tuple(cand_host_zig, dfn, pbytes)
                base_launch = extract_launch_tuple(base_host_zig, dfn, pbytes)
                # Compare launch geometry ignoring pso_helper name (getLlmPso -> getGroupLlm*Pso).
                cand_l_cmp = {k: v for k, v in cand_launch.items() if k != "pso_helper"}
                base_l_cmp = {k: v for k, v in base_launch.items() if k != "pso_helper"}
                cand_compile = extract_compile_tuple(
                    cand_host_zig, cand_metal_m, dfn, cand_manifest_modes, cand_metal_units
                )
                base_compile = extract_compile_tuple(
                    base_host_zig, base_metal_m, dfn, base_manifest_modes, base_metal_units
                )
                extra_info = f" | {format_launch(cand_launch)} | {format_compile(cand_compile)}"
                if base_l_cmp != cand_l_cmp:
                    all_ok = False
                    print(f"[FAIL] {unit}:{fn_name} launch mismatch:")
                    print(f"  baseline:  {format_launch(base_launch)}")
                    print(f"  candidate: {format_launch(cand_launch)}")
                    continue
                if not compile_tuples_equiv(base_compile, cand_compile):
                    all_ok = False
                    print(f"[FAIL] {unit}:{fn_name} runtime compile-option mismatch:")
                    print(f"  baseline:  {format_compile(base_compile)}")
                    print(f"  candidate: {format_compile(cand_compile)}")
                    continue

            std_label = "+".join(stds)
            if ok:
                print(f"[PASS] {unit}:{fn_name} (AIR+attrs+!air.kernel identical {std_label}, {n_base} IR lines{extra_info})")
            else:
                all_ok = False
                print(f"[FAIL] {unit}:{fn_name} (baseline={n_base}, candidate={n_cand}, diff={len(diff)} lines)")
                for line in diff[:80]:
                    print("  " + line)
                if len(diff) > 80:
                    print(f"  ... ({len(diff) - 80} more diff lines)")

    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
