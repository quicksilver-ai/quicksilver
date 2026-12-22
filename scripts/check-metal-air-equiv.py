#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Full-closure Metal AIR equivalence verifier across static units in src/metal_units.zig (#922).

Reads actual unit sources and declared modes from git `<base>` vs `<cand>` (or the working tree),
compiles each `(unit, mode)` with the pinned Metal toolchain using `qs_aot.zig`'s exact flags,
expands attribute groups and metadata references, walks every kernel's transitive helper/global
call-graph closure, and asserts exact AIR equivalence (with optional explicit `--rename OLD=NEW`
entries and `--override-cand-mode UNIT=MODE` negative controls).
"""
from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

INCLUDE_MARKER = '#include "qs_kernel.h"'

# Default 14 units covered by #922 PR 0b (all eligible non-#1190, non-E2 units).
DEFAULT_PR0B_UNITS: tuple[str, ...] = (
    "kg_elem_movement",
    "kg_elem_index_sort_quant",
    "kg_elem_nn_sdpa",
    "kg_ops_copy",
    "kg_ops_layout",
    "kg_ops_matmul",
    "kg_ops_matmul_mlx",
    "kg_ops_sdpa",
    "kg_attn_merge",
    "kg_attn_dense_nax_bf16",
    "kg_attn_lane_bf16",
    "kg_attn_qkv_packed_bf16",
    "qs_nax_ops",
    "qs_mlx_nax_splitk_accum",
)

# Single-file static units assembled by expanding `#include "qs_kernel.h"` (mirroring
# packages/groups/*/root.zig and packages/groups/*/msl.zig).
SIMPLE_UNIT_PATHS: dict[str, str] = {
    "kg_elem_unary_binary": "packages/groups/elem/kernels/qs_elem_unary_binary.qk.hpp",
    "kg_elem_movement": "packages/groups/elem/kernels/qs_elem_movement.qk.hpp",
    "kg_elem_reduce_tile": "packages/groups/elem/kernels/qs_elem_reduce_tile.qk.hpp",
    "kg_elem_index_sort_quant": "packages/groups/elem/kernels/qs_elem_index_sort_quant.qk.hpp",
    "kg_elem_nn_sdpa": "packages/groups/elem/kernels/qs_elem_nn_sdpa.qk.hpp",
    "kg_ops_copy": "packages/groups/ops/kernels/qs_ops_copy.qk.hpp",
    "kg_ops_layout": "packages/groups/ops/kernels/qs_ops_layout.qk.hpp",
    "kg_ops_norm_reduce": "packages/groups/ops/kernels/qs_ops_norm_reduce.qk.hpp",
    "kg_ops_matmul": "packages/groups/ops/kernels/qs_ops_matmul.qk.hpp",
    "kg_ops_matmul_mlx": "packages/groups/ops/kernels/qs_ops_matmul_mlx.qk.hpp",
    "kg_ops_sdpa": "packages/groups/ops/kernels/qs_ops_sdpa.qk.hpp",
    "kg_llm_core": "packages/groups/llm/kernels/qs_llm_core.qk.hpp",
    "kg_llm_argmax_partials": "packages/groups/llm/kernels/qs_llm_argmax_partials.qk.hpp",
    "kg_llm_transcendental": "packages/groups/llm/kernels/qs_llm_transcendental.qk.hpp",
    "kg_formats_decode": "packages/groups/formats/kernels/qs_formats_decode.qk.hpp",
    "kg_formats_quant": "packages/groups/formats/kernels/qs_formats_quant.qk.hpp",
    "kg_attn_merge": "packages/groups/attn/kernels/shared/attn_merge.qk.hpp",
    "qs_nax_ops": "packages/groups/nax/kernels/qs_nax_ops.metal",
    "qs_mlx_nax_splitk_accum": "packages/groups/nax/kernels/qs_mlx_nax_splitk_accum.metal",
    "qs_mxfp": "packages/groups/nax/kernels/qs_mxfp.metal",
}

ALL_SUPPORTED_UNITS: tuple[str, ...] = tuple(
    list(SIMPLE_UNIT_PATHS.keys())
    + [
        "kg_attn_dense_nax_bf16",
        "kg_attn_lane_bf16",
        "kg_attn_qkv_packed_bf16",
    ]
)


def git_show(repo: Path, rev: str, rel: str) -> str:
    return subprocess.check_output(["git", "-C", str(repo), "show", f"{rev}:{rel}"], text=True)


def read_side(repo: Path, rev: str | None, rel: str) -> str:
    if rev is None:
        return (repo / rel).read_text(encoding="utf-8")
    return git_show(repo, rev, rel)


def assemble_static(k_hdr: str, src: str) -> str:
    idx = src.find(INCLUDE_MARKER)
    if idx < 0:
        return src
    return src[:idx] + k_hdr + "\n" + src[idx + len(INCLUDE_MARKER):]


def parse_unit_modes(metal_units_src: str) -> dict[str, tuple[str, list[str]]]:
    """Parse `(metal_std, modes)` for every `static_units` entry in `src/metal_units.zig`."""
    out: dict[str, tuple[str, list[str]]] = {}
    pat = re.compile(
        r"\.id\s*=\s*\.([a-z0-9_]+),\s*"
        r"\.name\s*=\s*\"([^\"]+)\",\s*"
        r"\.source\s*=\s*[^,]+,\s*"
        r"\.modes\s*=\s*&\.(\{[^}]+\}),\s*"
        r"\.metal_std\s*=\s*\.(metal3_2|metal4_0),",
        re.S,
    )
    for m in pat.finditer(metal_units_src):
        uid = m.group(1)
        mstd = "metal3.2" if m.group(4) == "metal3_2" else "metal4.0"
        modes = re.findall(r"\.(precise|mlx_safe|fast|relaxed)", m.group(3))
        out[uid] = (mstd, modes)
    return out


def get_toolchain(repo: Path, use_xcrun: bool) -> tuple[str, str, str]:
    env = os.environ.copy()
    if use_xcrun:
        metal_bin = subprocess.check_output(
            ["xcrun", "-sdk", "macosx", "--find", "metal"], env=env, text=True
        ).strip()
        ver_raw = subprocess.check_output(
            [metal_bin, "--version"], env=env, text=True, stderr=subprocess.STDOUT
        ).strip()
        ver = " | ".join(
            ln.strip() for ln in ver_raw.splitlines() if ln.strip() and not ln.strip().startswith("InstalledDir:")
        )
        sdk = subprocess.check_output(
            ["xcrun", "--sdk", "macosx", "--show-sdk-path"], env=env, text=True
        ).strip()
        return metal_bin, sdk, ver

    out = subprocess.check_output(
        ["bash", str(repo / "scripts/ci/fetch-pinned.sh"), "--verify", "metal-toolchain"],
        env=env,
        text=True,
    ).strip()
    parts = out.split("\t")
    metal_bin = parts[0]
    admitted_ver = parts[3] if len(parts) > 3 else parts[2]
    sdk = subprocess.check_output(
        ["xcrun", "--sdk", "macosx", "--show-sdk-path"], env=env, text=True
    ).strip()
    return metal_bin, sdk, admitted_ver


def compile_ll(
    metal_bin: str,
    sdk: str,
    src: str,
    metal_std: str,
    mode: str,
    tmpdir: Path,
    tag: str,
) -> str:
    src_p = tmpdir / f"{tag}.metal"
    ll_p = tmpdir / f"{tag}.ll"
    src_p.write_text(src, encoding="utf-8")
    argv = [metal_bin, "-isysroot", sdk, f"-std={metal_std}"]
    argv.append("-mmacosx-version-min=26.0" if metal_std == "metal4.0" else "-mmacosx-version-min=15.0")
    argv.append("-O2")
    if mode == "precise":
        argv.extend(["-fmetal-math-mode=safe", "-DQS_REQUIRE_PRECISE=1"])
    elif mode == "mlx_safe":
        argv.extend(["-fmetal-math-mode=safe", "-DQS_REQUIRE_PRECISE=1", "-DQS_FP_CONTRACT_ON=1"])
    elif mode == "fast":
        argv.extend(["-fmetal-math-mode=fast", "-DQS_FAST_MATH=1"])
    elif mode == "relaxed":
        argv.extend(["-fmetal-math-mode=relaxed"])
    else:
        raise ValueError(f"unsupported mode: {mode}")
    argv.extend(["-S", "-emit-llvm", str(src_p), "-o", str(ll_p)])
    res = subprocess.run(argv, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"metal compile failed ({tag}):\n{res.stderr[:2000]}")
    return ll_p.read_text(encoding="utf-8")


def parse_ll(ll: str):
    header: list[str] = []
    defs: dict[str, str] = {}
    decls: dict[str, str] = {}
    globals_map: dict[str, str] = {}
    attrs: dict[str, str] = {}
    mds: dict[str, str] = {}
    named_mds: dict[str, str] = {}

    lines = ll.splitlines()
    i = 0
    while i < len(lines):
        ln = lines[i]
        if ln.startswith(("target datalayout =", "target triple =")):
            header.append(ln)
            i += 1
        elif ln.startswith("define "):
            m = re.search(r"@([A-Za-z0-9_.$]+|\"[^\"]+\")\s*\(", ln)
            if not m:
                raise RuntimeError(f"Unparsed define: {ln}")
            name = m.group(1)
            body = [ln]
            i += 1
            while i < len(lines):
                body.append(lines[i])
                if lines[i] == "}":
                    i += 1
                    break
                i += 1
            defs[name] = "\n".join(body)
        elif ln.startswith("declare "):
            m = re.search(r"@([A-Za-z0-9_.$]+|\"[^\"]+\")\s*\(", ln)
            if not m:
                raise RuntimeError(f"Unparsed declare: {ln}")
            decls[m.group(1)] = ln
            i += 1
        elif ln.startswith("@"):
            m = re.match(r"^@([A-Za-z0-9_.$]+|\"[^\"]+\")\s*=", ln)
            if m:
                globals_map[m.group(1)] = ln
            i += 1
        elif ln.startswith("attributes #"):
            m = re.match(r"^attributes #(\d+)\s*=\s*(\{.*\})\s*$", ln)
            if m:
                attrs[m.group(1)] = re.sub(r"\s+", " ", m.group(2).strip())
            i += 1
        elif ln.startswith("!"):
            m_num = re.match(r"^!(\d+)\s*=\s*(.*)$", ln)
            m_nam = re.match(r"^!([A-Za-z0-9_.]+)\s*=\s*(.*)$", ln)
            if m_num:
                mds[m_num.group(1)] = m_num.group(2).strip()
            elif m_nam:
                named_mds[m_nam.group(1)] = m_nam.group(2).strip()
            i += 1
        else:
            i += 1
    return header, defs, decls, globals_map, attrs, mds, named_mds


def expand_md(mid: str, mds: dict[str, str], seen: frozenset[str] = frozenset()) -> str:
    if mid in seen or mid not in mds:
        return f"!{mid}"
    rhs = re.sub(r"^distinct\s+", "", mds[mid])
    nxt = seen | {mid}
    return re.sub(r"!(\d+)", lambda m: expand_md(m.group(1), mds, nxt), rhs)


def expand_line(ln: str, attrs: dict[str, str], mds: dict[str, str]) -> str:
    ln = re.sub(r"#(\d+)", lambda m: attrs.get(m.group(1), f"#{m.group(1)}"), ln)
    ln = re.sub(r"!(\d+)", lambda m: expand_md(m.group(1), mds), ln)
    return ln


def closure_fingerprint(ll: str, rename_map: dict[str, str] | None = None):
    header, defs, decls, globals_map, attrs, mds, named_mds = parse_ll(ll)
    ak_raw = named_mds.get("air.kernel", "")
    kernel_mds: dict[str, str] = {}
    for mid in re.findall(r"!(\d+)", ak_raw):
        rhs = mds.get(mid, "")
        m = re.search(r"@([A-Za-z0-9_.$]+|\"[^\"]+\")", rhs)
        if not m:
            raise RuntimeError(f"Unparsed !air.kernel entry: {rhs}")
        kernel_mds[m.group(1)] = expand_md(mid, mds)
    if not kernel_mds:
        raise RuntimeError("No !air.kernel entries found")

    mod_parts = list(header)
    for k in sorted(named_mds):
        if k in ("air.source_file_name", "air.kernel"):
            continue
        mod_parts.append(f"!{k} = {expand_line(named_mds[k], attrs, mds)}")
    mod_fp = "\n".join(mod_parts)

    per_kernel: dict[str, str] = {}
    helpers_seen: set[str] = set()
    for kname in sorted(kernel_mds):
        visited_fns: set[str] = set()
        visited_globals: set[str] = set()
        visited_decls: set[str] = set()
        queue = [kname]
        while queue:
            fn = queue.pop(0)
            if fn in visited_fns:
                continue
            visited_fns.add(fn)
            if fn != kname:
                helpers_seen.add(fn)
            for sym in re.findall(r"@([A-Za-z0-9_.$]+|\"[^\"]+\")", defs[fn]):
                if sym in defs and sym not in visited_fns:
                    queue.append(sym)
                elif sym in decls:
                    visited_decls.add(sym)
                elif sym in globals_map:
                    visited_globals.add(sym)

        parts = [f"KERNEL_MD: {kernel_mds[kname]}"]
        for fn in sorted(visited_fns):
            parts.append(
                f"DEFINE {fn}:\n" + "\n".join(expand_line(l, attrs, mds) for l in defs[fn].splitlines())
            )
        for dc in sorted(visited_decls):
            parts.append(f"DECLARE {dc}: {expand_line(decls[dc], attrs, mds)}")
        for gl in sorted(visited_globals):
            parts.append(f"GLOBAL {gl}: {expand_line(globals_map[gl], attrs, mds)}")
        fp = "\n".join(parts)
        key = kname
        if rename_map:
            for old_s, new_s in rename_map.items():
                fp = fp.replace(old_s, new_s)
                if key == old_s:
                    key = new_s
        per_kernel[key] = fp
    return per_kernel, mod_fp, len(helpers_seen)


def build_unit_source(repo: Path, rev: str | None, uid: str) -> str:
    k_hdr = read_side(repo, rev, "packages/groups/common/include/qs_kernel.h")
    if uid in SIMPLE_UNIT_PATHS:
        return assemble_static(k_hdr, read_side(repo, rev, SIMPLE_UNIT_PATHS[uid]))
    if uid in ("kg_attn_dense_nax_bf16", "kg_attn_lane_bf16", "kg_attn_qkv_packed_bf16"):
        tiles = assemble_static(k_hdr, read_side(repo, rev, "packages/groups/attn/kernels/shared/attn_tiles.h"))
        hooks = read_side(repo, rev, "packages/groups/attn/kernels/shared/attn_score_hooks.h")
        if uid == "kg_attn_dense_nax_bf16":
            return tiles + "\n" + hooks + "\n" + read_side(
                repo, rev, "packages/groups/attn/kernels/bf16/attn_dense_nax_bf16.metal"
            )
        if uid == "kg_attn_lane_bf16":
            return tiles + "\n" + hooks + "\n" + read_side(
                repo, rev, "packages/groups/attn/kernels/bf16/attn_lane_bf16.metal"
            )
        return tiles + "\n" + read_side(
            repo, rev, "packages/groups/attn/kernels/bf16/attn_qkv_packed_bf16.metal"
        )
    raise ValueError(f"unsupported unit id: {uid}")


def parse_kv_pairs(items: list[str], flag: str) -> dict[str, str]:
    out: dict[str, str] = {}
    for item in items:
        if "=" not in item:
            raise ValueError(f"{flag} expects K=V, got '{item}'")
        k, v = item.split("=", 1)
        out[k] = v
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--repo", default=".", help="Repository root (default: .)")
    ap.add_argument("--base", default="origin/main", help="Git revision for baseline (default: origin/main)")
    ap.add_argument("--cand", default=None, help="Git revision for candidate (default: working tree)")
    ap.add_argument(
        "--unit",
        action="append",
        dest="units",
        help="Static unit ID to check (repeatable; default: 14 PR 0b units)",
    )
    ap.add_argument(
        "--rename",
        action="append",
        default=[],
        help="Allow an explicit kernel rename NEW=OLD when comparing candidate to base (repeatable)",
    )
    ap.add_argument(
        "--override-cand-mode",
        action="append",
        default=[],
        help="Override candidate primary math mode for a unit (UNIT=MODE) as a negative control",
    )
    ap.add_argument(
        "--use-xcrun",
        action="store_true",
        help="Use `xcrun -sdk macosx --find metal` instead of pinned fetch-pinned.sh verification",
    )
    args = ap.parse_args(argv)

    repo = Path(args.repo).resolve()
    units = tuple(args.units) if args.units else DEFAULT_PR0B_UNITS
    for uid in units:
        if uid not in ALL_SUPPORTED_UNITS:
            print(f"ERROR: unsupported unit '{uid}'", file=sys.stderr)
            return 2

    renames = parse_kv_pairs(args.rename, "--rename")
    mode_overrides = parse_kv_pairs(args.override_cand_mode, "--override-cand-mode")

    base_sha = subprocess.check_output(
        ["git", "-C", str(repo), "rev-parse", args.base], text=True
    ).strip()
    cand_label = (
        subprocess.check_output(["git", "-C", str(repo), "rev-parse", args.cand], text=True).strip()
        if args.cand
        else "WORKTREE"
    )
    metal_bin, sdk, ver = get_toolchain(repo, args.use_xcrun)

    base_units = parse_unit_modes(read_side(repo, base_sha, "src/metal_units.zig"))
    cand_units = parse_unit_modes(read_side(repo, args.cand, "src/metal_units.zig"))

    print(f"AOT AIR, toolchain metal {ver}, base {base_sha[:12]} -> cand {cand_label[:12]}")
    total_kernels = 0
    matched_kernels = 0
    total_helpers = 0
    failures = 0

    with tempfile.TemporaryDirectory(prefix="qs_metal_air_equiv_") as td:
        tmp = Path(td)
        for uid in units:
            b_std, b_modes = base_units[uid]
            c_std, c_modes = cand_units[uid]
            if b_std != c_std or len(b_modes) != len(c_modes):
                print(f"FAIL {uid}: std/mode-count mismatch base=({b_std},{b_modes}) cand=({c_std},{c_modes})")
                failures += 1
                continue
            b_src = build_unit_source(repo, base_sha, uid)
            c_src = build_unit_source(repo, args.cand, uid)
            for idx, (bm, cm_orig) in enumerate(zip(b_modes, c_modes)):
                cm = mode_overrides[uid] if (idx == 0 and uid in mode_overrides) else cm_orig
                b_ll = compile_ll(metal_bin, sdk, b_src, b_std, bm, tmp, f"base_{uid}_{bm}")
                c_ll = compile_ll(metal_bin, sdk, c_src, c_std, cm, tmp, f"cand_{uid}_{cm}")
                b_k, b_mod, b_h = closure_fingerprint(b_ll)
                c_k, c_mod, c_h = closure_fingerprint(c_ll, rename_map=renames or None)
                total_helpers += c_h
                same = 0
                diffs: list[str] = []
                if b_mod != c_mod:
                    diffs.append("MODULE_META")
                if set(b_k.keys()) != set(c_k.keys()):
                    diffs.append(
                        f"KERNEL_SET_DIFF missing={sorted(set(b_k)-set(c_k))} extra={sorted(set(c_k)-set(b_k))}"
                    )
                for kname in sorted(set(b_k) & set(c_k)):
                    if b_k[kname] == c_k[kname]:
                        same += 1
                    else:
                        diffs.append(kname)
                n_k = len(b_k)
                total_kernels += n_k
                matched_kernels += same
                status = "IDENTICAL" if not diffs and same == n_k else "DIFF"
                if status != "IDENTICAL":
                    failures += 1
                print(
                    f"  {uid:26s} {b_std:8s} {bm:8s}->{cm:8s}  "
                    f"kernels={same}/{n_k} helpers={c_h}  {status}"
                    + (f"  diffs={diffs[:5]}" if diffs else "")
                )

    print(
        f"SUMMARY: {matched_kernels}/{total_kernels} kernel-mode pairs IDENTICAL "
        f"(helpers in closure={total_helpers}, failures={failures})"
    )
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
