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
GROUPS_DIR = REPO_ROOT / "packages" / "groups"
LEGACY_ALLOWLIST = REPO_ROOT / "scripts" / "bf16-fptrunc-allowlist.tsv"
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


def validate_rows(rows: list[dict[str, str]], source_label: str) -> list[dict[str, str]]:
    seen: set[tuple[str, str]] = set()
    prev_key: tuple[str, str] | None = None
    for idx, r in enumerate(rows, start=1):
        unit, kernel, cat, ref = r["unit"], r["kernel"], r["category"], r["ref"]
        if cat not in VALID_CATEGORIES:
            sys.exit(f"[bf16-air] ERROR: {source_label} row {idx}: invalid category {cat!r}")
        if cat == "stock_converts" and (ref == "-" or ref.startswith("#")):
            sys.exit(f"[bf16-air] ERROR: {source_label} row {idx}: stock_converts requires stock kernel name in ref, got {ref!r}")
        if cat == "native_only" and ref != "-":
            sys.exit(f"[bf16-air] ERROR: {source_label} row {idx}: native_only must use '-' for ref")
        if cat == "to_be_replaced" and not ISSUE_REF_RE.match(ref):
            sys.exit(f"[bf16-air] ERROR: {source_label} row {idx}: to_be_replaced requires '#<issue>' in ref, got {ref!r}")
        key = (unit, kernel)
        if key in seen:
            sys.exit(f"[bf16-air] ERROR: {source_label} row {idx}: duplicate entry {key}")
        if prev_key is not None and key < prev_key:
            sys.exit(f"[bf16-air] ERROR: {source_label} row {idx}: unsorted entry {key} after {prev_key}")
        seen.add(key)
        prev_key = key
    wildcard_units = {r["unit"] for r in rows if r["kernel"] == "*"}
    for r in rows:
        if r["kernel"] != "*" and r["unit"] in wildcard_units:
            sys.exit(
                f"[bf16-air] ERROR: {source_label}: unit {r['unit']!r} mixes '*' and explicit kernel {r['kernel']!r}"
            )
    return rows


def load_allowlist_from_units(groups_dir: pathlib.Path) -> list[dict[str, str]]:
    if LEGACY_ALLOWLIST.exists():
        sys.exit(
            f"[bf16-air] ERROR: {LEGACY_ALLOWLIST.name} must not be checked in "
            "(generated at build time from per-unit .unit files, #1424)"
        )
    rows: list[dict[str, str]] = []
    for upath in sorted(groups_dir.rglob("*.unit")):
        if not upath.is_file():
            continue
        raw = upath.read_bytes()
        if b"\r" in raw:
            sys.exit(f"[bf16-air] ERROR: {upath}: must use LF line endings")
        wildcard_unit: str | None = None
        unit_rows: list[tuple[str, str, str]] = []
        for lineno, line in enumerate(raw.decode("utf-8").splitlines(), 1):
            s = line.strip()
            if not s or s.startswith("#"):
                continue
            if "=" not in s:
                sys.exit(f"[bf16-air] ERROR: {upath}:{lineno}: malformed line: {line!r}")
            key, val = (p.strip() for p in s.split("=", 1))
            if key == "wildcard_unit":
                wildcard_unit = val
            elif key == "bf16_fptrunc":
                parts = val.split()
                if len(parts) != 3:
                    sys.exit(f"[bf16-air] ERROR: {upath}:{lineno}: bf16_fptrunc expects 3 columns: {val!r}")
                unit_rows.append((parts[0], parts[1], parts[2]))
        unit_name = wildcard_unit if wildcard_unit is not None else upath.name[: -len(".unit")]
        for kernel, cat, ref in unit_rows:
            rows.append({"unit": unit_name, "kernel": kernel, "category": cat, "ref": ref})
    rows.sort(key=lambda r: (r["unit"], r["kernel"]))
    return validate_rows(rows, f"{groups_dir}/**/*.unit")


def load_allowlist(path: pathlib.Path | None) -> list[dict[str, str]]:
    if path is None:
        return load_allowlist_from_units(GROUPS_DIR)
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
    for idx, line in enumerate(data_lines[1:], start=2):
        cols = line.split("\t")
        if len(cols) != 4 or not all(cols):
            sys.exit(f"[bf16-air] ERROR: {path.name} row {idx}: expected 4 non-empty tab columns: {line!r}")
        unit, kernel, cat, ref = cols
        rows.append({"unit": unit, "kernel": kernel, "category": cat, "ref": ref})
    return validate_rows(rows, path.name)


def match_row(rows: list[dict[str, str]], unit: str, kernel: str) -> int | None:
    for idx, r in enumerate(rows):
        if fnmatch.fnmatchcase(unit, r["unit"]) and fnmatch.fnmatchcase(kernel, r["kernel"]):
            return idx
    return None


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
    allowlist_path: pathlib.Path | None,
    met_dir: pathlib.Path,
    air_opt: str,
    stock_metallib: pathlib.Path | None,
) -> int:
    if allowlist_path is None:
        gen_allow = met_dir / "bf16-fptrunc-allowlist.tsv"
        if gen_allow.is_file():
            allowlist_path = gen_allow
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


def run_selftest(allowlist_path: pathlib.Path | None) -> int:
    # Static validation of per-unit allowlist rows + regex unit tests (runs on Linux or macOS).
    rows = load_allowlist(allowlist_path)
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
    air_opt = resolve_air_opt(args.air_opt)
    return check_all(args.allowlist, args.metallibs_dir, air_opt, args.stock_metallib)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
