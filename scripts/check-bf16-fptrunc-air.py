#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Global AIR gate for runtime float->bfloat conversions (`fptrunc ... bfloat`, #1328).

Scans every compiled Metal kernel function across all precompiled metallibs built from
`src/metal_units.zig` (`zig build precompile-metallibs -Dprecompile-metal=true`).

One plain rule:
  Any compiled Metal kernel containing `fptrunc ... bfloat` (scalar or vector) FAILS
  unless it is declared in `scripts/bf16-fptrunc-allowlist.tsv`.
  Every row in `scripts/bf16-fptrunc-allowlist.tsv` must match at least one compiled
  kernel that actually contains `fptrunc ... bfloat` (stale rows fail).
  When `--stock-metallib` is provided, every `stock_converts` row's `stock_ref` kernel
  is verified to exist in Stock MLX 0.33.0's `mlx.metallib` and contain `fptrunc ... bfloat`.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import fnmatch
import os
import pathlib
import re
import struct
import subprocess
import sys

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
DEFAULT_ALLOWLIST = REPO_ROOT / "zig-out" / "precompiled_metallibs" / "bf16-fptrunc-allowlist.tsv"
GROUPS_DIR = REPO_ROOT / "packages" / "groups"
GLOBAL_WILDCARD_ROWS = (
    {"unit": "*_metal.metal", "kernel": "qs_fus__*", "category": "native_only", "ref": "-"},
    {"unit": "*_metal.metal", "kernel": "qs_fus__mlx_q4_swiglu_nax_bf16", "category": "stock_converts", "ref": "affine_qmm_t_nax_bfloat16_t_gs_64_b_4_hgs_0_alN_1_batch_0_bm_64_bn_64_wm_4_wn_1"},
    {"unit": "*_metal.metal", "kernel": "qs_fus__mlx_q4_swiglu_qmv_bf16", "category": "stock_converts", "ref": "affine_qmv_fast_bfloat16_t_gs_64_b_4_hgs_0_batch_0_pr_0_r_4"},
    {"unit": "qs_mlx_*.metal", "kernel": "*", "category": "stock_converts", "ref": "vv_Powerbfloat16"},
)
EXPECTED_HEADER = "unit\tkernel\tcategory\tref"
VALID_CATEGORIES = frozenset({"stock_converts", "native_only", "to_be_replaced"})
ISSUE_REF_RE = re.compile(r"^#[1-9][0-9]*$")
FPTRUNC_BF16_RE = re.compile(r"(?:\bfptrunc\b[^\n]*\bbfloat\b|@air\.convert\.f\.bf16\.f\.f32\b)")
MODE_NAMES = {0: "fast", 1: "precise", 2: "relaxed", 3: "mlx_safe", 4: "mlx_stock"}


def resolve_air_opt(explicit: str | None) -> str:
    if explicit:
        if not (os.path.isfile(explicit) and os.access(explicit, os.X_OK)):
            sys.exit(f"[bf16-air] ERROR: --air-opt not executable: {explicit}")
        return explicit
    try:
        metal = subprocess.check_output(
            ["xcrun", "-sdk", "macosx", "-f", "metal"],
            text=True,
            stderr=subprocess.PIPE,
        ).strip()
    except (OSError, subprocess.CalledProcessError) as exc:
        sys.exit(f"[bf16-air] ERROR: failed to resolve Metal toolchain via xcrun: {exc}")
    air_opt = str(pathlib.Path(metal).parent / "air-opt")
    if not (os.path.isfile(air_opt) and os.access(air_opt, os.X_OK)):
        sys.exit(f"[bf16-air] ERROR: air-opt not found next to metal binary: {air_opt}")
    return air_opt


def parse_mtlb_functions(data: bytes) -> list[tuple[str, bytes]]:
    if len(data) < 88 or data[:4] != b"MTLB":
        raise ValueError("not an MTLB metallib")
    fl_off, fl_sz = struct.unpack_from("<QQ", data, 24)
    bc_off, _ = struct.unpack_from("<QQ", data, 72)
    pos = fl_off + 4
    end = fl_off + fl_sz
    out: list[tuple[str, bytes]] = []
    while pos < end:
        entry_sz = struct.unpack_from("<I", data, pos)[0]
        if entry_sz == 0:
            break
        p, eend = pos + 4, pos + entry_sz
        name: str | None = None
        off_in_bc: int | None = None
        bc_len: int | None = None
        while p < eend:
            tag = data[p : p + 4]
            if tag == b"ENDT":
                break
            tlen = struct.unpack_from("<H", data, p + 4)[0]
            val = data[p + 6 : p + 6 + tlen]
            if tag == b"NAME":
                name = val.rstrip(b"\x00").decode("utf-8")
            elif tag == b"OFFT":
                _, _, off_in_bc = struct.unpack_from("<QQQ", val, 0)
            elif tag == b"MDSZ":
                bc_len = struct.unpack_from("<Q", val, 0)[0]
            p += 6 + tlen
        if name is not None and off_in_bc is not None and bc_len is not None:
            out.append((name, data[bc_off + off_in_bc : bc_off + off_in_bc + bc_len]))
        pos = eend
    return out


def disassemble_fptrunc_bf16(air_opt: str, bitcode: bytes) -> list[str]:
    res = subprocess.run(
        [air_opt, "-S", "-o", "-"],
        input=bitcode,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    if res.returncode != 0:
        err = res.stderr.decode("utf-8", "ignore").strip()
        raise RuntimeError(f"air-opt -S exited {res.returncode}: {err[:200]}")
    ir = res.stdout.decode("utf-8", "ignore")
    return [line.strip() for line in ir.splitlines() if FPTRUNC_BF16_RE.search(line)]


def load_allowlist(path: pathlib.Path) -> list[dict[str, str]]:
    if path.is_symlink() or not path.is_file():
        sys.exit(f"[bf16-air] ERROR: allowlist must be a regular file (not symlink/missing): {path}")
    raw = path.read_bytes()
    if b"\r" in raw or not raw.endswith(b"\n"):
        sys.exit(f"[bf16-air] ERROR: {path.name}: must use LF line endings and end with newline")
    text = raw.decode("utf-8")
    lines = text[:-1].split("\n")
    data_lines = [l for l in lines if l and not l.startswith("#")]
    if not data_lines or data_lines[0] != EXPECTED_HEADER:
        sys.exit(f"[bf16-air] ERROR: {path.name}: header must be {EXPECTED_HEADER!r}")
    rows: list[dict[str, str]] = []
    seen: set[tuple[str, str]] = set()
    prev_key: tuple[str, str] | None = None
    for idx, line in enumerate(data_lines[1:], start=2):
        cols = line.split("\t")
        if len(cols) != 4 or not all(cols):
            sys.exit(f"[bf16-air] ERROR: {path.name} row {idx}: expected 4 non-empty tab columns: {line!r}")
        unit, kernel, cat, ref = cols
        if cat not in VALID_CATEGORIES:
            sys.exit(f"[bf16-air] ERROR: {path.name} row {idx}: invalid category {cat!r}")
        if cat == "stock_converts" and (ref == "-" or ref.startswith("#")):
            sys.exit(f"[bf16-air] ERROR: {path.name} row {idx}: stock_converts requires stock kernel name in ref, got {ref!r}")
        if cat == "native_only" and ref != "-":
            sys.exit(f"[bf16-air] ERROR: {path.name} row {idx}: native_only must use '-' for ref")
        if cat == "to_be_replaced" and not ISSUE_REF_RE.match(ref):
            sys.exit(f"[bf16-air] ERROR: {path.name} row {idx}: to_be_replaced requires '#<issue>' in ref, got {ref!r}")
        key = (unit, kernel)
        if key in seen:
            sys.exit(f"[bf16-air] ERROR: {path.name} row {idx}: duplicate entry {key}")
        if prev_key is not None and key < prev_key:
            sys.exit(f"[bf16-air] ERROR: {path.name} row {idx}: unsorted entry {key} after {prev_key}")
        seen.add(key)
        prev_key = key
        rows.append({"unit": unit, "kernel": kernel, "category": cat, "ref": ref})
    # Forbid mixing a wildcard kernel row and an explicit kernel row for the same unit pattern.
    wildcard_units = {r["unit"] for r in rows if r["kernel"] == "*"}
    for r in rows:
        if r["kernel"] != "*" and r["unit"] in wildcard_units:
            sys.exit(
                f"[bf16-air] ERROR: {path.name}: unit {r['unit']!r} mixes '*' and explicit kernel {r['kernel']!r}"
            )
    return rows


def match_row(rows: list[dict[str, str]], unit: str, kernel: str) -> int | None:
    """The row that names the kernel exactly, else the first whose patterns match."""
    matches = [i for i, r in enumerate(rows) if fnmatch.fnmatchcase(unit, r["unit"]) and fnmatch.fnmatchcase(kernel, r["kernel"])]
    exact = [i for i in matches if rows[i]["kernel"] == kernel]
    return next(iter(exact or matches), None)


def scan_metallibs(met_dir: pathlib.Path, air_opt: str) -> tuple[int, dict[tuple[str, str], dict[str, list[str]]]]:
    index_zig = met_dir / "precompiled_metallibs.zig"
    if not index_zig.is_file():
        sys.exit(f"[bf16-air] ERROR: missing {index_zig} (build with: zig build precompile-metallibs -Dprecompile-metal=true)")
    zig_txt = index_zig.read_text(encoding="utf-8")
    if "pub const precompile_enabled: bool = true;" not in zig_txt:
        sys.exit(f"[bf16-air] ERROR: {index_zig} has precompile_enabled=false")
    entries: list[tuple[str, str, pathlib.Path]] = []
    for m in re.finditer(
        r'\.name = "([^"]+)".*?\.math_mode = (\d+),.*?\.metallib = @embedFile\("([^"]+)"\)',
        zig_txt,
        re.S,
    ):
        unit = m.group(1)
        mode = MODE_NAMES.get(int(m.group(2)), m.group(2))
        entries.append((unit, mode, met_dir / m.group(3)))
    if not entries:
        sys.exit(f"[bf16-air] ERROR: no metallib entries parsed from {index_zig}")

    def scan_one(item: tuple[str, str, pathlib.Path]):
        unit, mode, path = item
        funcs = parse_mtlb_functions(path.read_bytes())
        hits: list[tuple[str, str, str, list[str]]] = []
        for kname, bc in funcs:
            fps = disassemble_fptrunc_bf16(air_opt, bc)
            if fps:
                hits.append((unit, mode, kname, fps))
        return len(funcs), hits

    total_funcs = 0
    converting: dict[tuple[str, str], dict[str, list[str]]] = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=min(12, os.cpu_count() or 4)) as ex:
        for nfuncs, hits in ex.map(scan_one, entries):
            total_funcs += nfuncs
            for unit, mode, kname, fps in hits:
                converting.setdefault((unit, kname), {})[mode] = fps
    return total_funcs, converting


def verify_stock_refs(rows: list[dict[str, str]], stock_metallib: pathlib.Path, air_opt: str) -> list[str]:
    if not stock_metallib.is_file():
        return [f"stock metallib missing: {stock_metallib}"]
    needed = sorted({r["ref"] for r in rows if r["category"] == "stock_converts"})
    needed_set = set(needed)
    funcs = parse_mtlb_functions(stock_metallib.read_bytes())
    bc_by_name = {name: bc for name, bc in funcs if name in needed_set}
    errors: list[str] = []
    for ref in needed:
        if ref not in bc_by_name:
            errors.append(f"stock_ref {ref!r} not found in {stock_metallib.name}")
            continue
        fps = disassemble_fptrunc_bf16(air_opt, bc_by_name[ref])
        if not fps:
            errors.append(f"stock_ref {ref!r} in {stock_metallib.name} has 0 fptrunc->bfloat instructions")
    return errors


def check_all(
    allowlist_path: pathlib.Path,
    met_dir: pathlib.Path,
    air_opt: str,
    stock_metallib: pathlib.Path | None,
) -> int:
    rows = load_allowlist(allowlist_path)
    total_funcs, converting = scan_metallibs(met_dir, air_opt)

    matched_counts = [0] * len(rows)
    undeclared: list[tuple[str, str, dict[str, list[str]]]] = []
    for (unit, kernel), by_mode in sorted(converting.items()):
        idx = match_row(rows, unit, kernel)
        if idx is None:
            undeclared.append((unit, kernel, by_mode))
        else:
            matched_counts[idx] += 1

    errors: list[str] = []
    for unit, kernel, by_mode in undeclared:
        modes = ", ".join(f"{m}:{len(v)}" for m, v in sorted(by_mode.items()))
        sample = next(iter(by_mode.values()))[0]
        errors.append(f"UNDECLARED fptrunc->bfloat in {unit} :: @{kernel} [{modes}] ({sample})")

    for idx, r in enumerate(rows):
        if matched_counts[idx] == 0:
            errors.append(f"STALE allowlist row matches 0 converting kernels: {r['unit']}\t{r['kernel']}")

    stock_checked = 0
    if stock_metallib is not None:
        stock_errs = verify_stock_refs(rows, stock_metallib, air_opt)
        errors.extend(stock_errs)
        stock_checked = len({r["ref"] for r in rows if r["category"] == "stock_converts"})

    if errors:
        for e in errors:
            print(f"[bf16-air] FAIL: {e}", file=sys.stderr)
        print(
            f"[bf16-air] FAILED ({len(errors)} error(s); scanned {total_funcs} compiled kernels, "
            f"{len(converting)} converting, {len(rows)} allowlist rows)",
            file=sys.stderr,
        )
        return 1

    stock_note = f", verified {stock_checked} unique stock_ref kernels in mlx.metallib" if stock_metallib else ""
    print(
        f"[bf16-air] PASS: scanned {total_funcs} compiled Metal kernels "
        f"({len(converting)} converting covered by {len(rows)} allowlist rows, 0 undeclared, 0 stale{stock_note})"
    )
    return 0


def load_allowlist_from_units(groups_dir: pathlib.Path = GROUPS_DIR) -> list[dict[str, str]]:
    """Derive the sorted allowlist directly from `packages/groups/**/*.unit` for `--selftest`."""
    rows: list[dict[str, str]] = [dict(r) for r in GLOBAL_WILDCARD_ROWS]
    for upath in sorted(groups_dir.rglob("*.unit")):
        unit_name = upath.name[: -len(".unit")]
        for raw in upath.read_text(encoding="utf-8").splitlines():
            line = raw.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = [p.strip() for p in line.split("=", 1)]
            if k != "bf16_allow":
                continue
            cols = v.split("\t")
            if len(cols) != 3 or any(not c for c in cols):
                sys.exit(f"[bf16-air] ERROR: {upath}: malformed bf16_allow row: {v!r}")
            rows.append({"unit": unit_name, "kernel": cols[0], "category": cols[1], "ref": cols[2]})
    rows.sort(key=lambda r: (r["unit"], r["kernel"]))
    lines = [EXPECTED_HEADER] + [f"{r['unit']}\t{r['kernel']}\t{r['category']}\t{r['ref']}" for r in rows]
    import tempfile
    with tempfile.NamedTemporaryFile("w", suffix=".tsv", delete=False, encoding="utf-8") as tf:
        tf.write("\n".join(lines) + "\n")
        tmp_path = pathlib.Path(tf.name)
    try:
        return load_allowlist(tmp_path)
    finally:
        tmp_path.unlink(missing_ok=True)


def run_selftest(allowlist_path: pathlib.Path | None) -> int:
    # Static validation of unit-derived (or explicit generated) allowlist + regex unit tests.
    rows = load_allowlist(allowlist_path) if allowlist_path is not None else load_allowlist_from_units()
    assert FPTRUNC_BF16_RE.search("  %10 = fptrunc float %9 to bfloat")
    assert FPTRUNC_BF16_RE.search("  %10 = fptrunc <4 x float> %9 to <4 x bfloat>")
    assert FPTRUNC_BF16_RE.search("  %10 = tail call bfloat @air.convert.f.bf16.f.f32(float %7)")
    assert not FPTRUNC_BF16_RE.search("  %10 = fpext bfloat %9 to float")
    assert not FPTRUNC_BF16_RE.search("  %10 = fptrunc float %9 to half")
    assert not FPTRUNC_BF16_RE.search("  %10 = tail call bfloat @air.convert.f.bf16.f.f16(half %7)")
    assert ISSUE_REF_RE.match("#1362")
    assert ISSUE_REF_RE.match("#1356")
    assert not ISSUE_REF_RE.match("-")
    assert not ISSUE_REF_RE.match("#0")
    assert not ISSUE_REF_RE.match("1362")
    tbr = sum(1 for r in rows if r["category"] == "to_be_replaced")
    print(f"[bf16-air] selftest PASS ({len(rows)} allowlist rows valid, {tbr} to_be_replaced)")
    return 0


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--allowlist", type=pathlib.Path, default=None)
    ap.add_argument("--metallibs-dir", type=pathlib.Path)
    ap.add_argument("--stock-metallib", type=pathlib.Path)
    ap.add_argument("--air-opt", type=str)
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args(argv)

    if args.selftest:
        return run_selftest(args.allowlist)
    if args.metallibs_dir is None:
        ap.error("--metallibs-dir is required unless --selftest is set")
    allowlist_path = args.allowlist if args.allowlist is not None else (args.metallibs_dir / "bf16-fptrunc-allowlist.tsv")
    air_opt = resolve_air_opt(args.air_opt)
    return check_all(allowlist_path, args.metallibs_dir, air_opt, args.stock_metallib)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
