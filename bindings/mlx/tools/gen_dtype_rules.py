#!/usr/bin/env python3
"""Turn Quicksilver's committed dtype facts into the binding's dtype_rules.h (a build output).

    python3 -I bindings/mlx/tools/gen_dtype_rules.py <dtype_rules.tsv> <out dtype_rules.h>

The facts have one owner: Quicksilver's packages/quickmlx/src/dtype_rules.tsv, generated from the
MLX 0.33.0 wheel by scripts/abi/dtype-rules.py. The binding commits no copy and writes no
fallback; the build fails if the file is missing, a section is missing, or a row is malformed.

Layout (tab-separated; lines starting with # are comments). Each section opens with a header
row whose first cell names it; in its data rows the first cell is a dtype or category name.
Every section below must appear exactly once:
  promote                    14 x 14 dtypes, cells: dtype name = promote_types(row, col)
  issubdtype                 14 dtypes x 8 categories, cells 1/0
  issubdtype_dtype           14 x 14 dtypes, cells 1/0 = issubdtype(row, col)
  issubdtype_category_dtype  8 categories x 14 dtypes, cells 1/0
  issubcategory              8 x 8 categories, cells 1/0
  kind                       columns kind (b u i f c V) and size (bytes), one row per dtype
  finfo                      columns dtype bits min max eps smallest_normal, one row per inexact
                             dtype (dtype is what finfo(row).dtype reports)
  iinfo                      columns bits min max, one row per integer dtype
Dtype names are MLX's in mlx_dtype order (bool written "bool"); category names are MLX's.
Header cells must list the dtypes/categories in that order.
"""
import pathlib
import sys

DTYPES = ["bool", "uint8", "uint16", "uint32", "uint64", "int8", "int16", "int32", "int64",
          "float16", "float32", "float64", "bfloat16", "complex64"]
CATS = ["complexfloating", "floating", "inexact", "signedinteger", "unsignedinteger",
        "integer", "number", "generic"]
INEXACT = ["float16", "float32", "float64", "bfloat16", "complex64"]
INTEGER = ["uint8", "uint16", "uint32", "uint64", "int8", "int16", "int32", "int64"]
KINDS = {"b", "u", "i", "f", "c", "V"}
# section -> (row names, column header cells)
SECTIONS = {
    "promote": (DTYPES, DTYPES),
    "issubdtype": (DTYPES, CATS),
    "issubdtype_dtype": (DTYPES, DTYPES),
    "issubdtype_category_dtype": (CATS, DTYPES),
    "issubcategory": (CATS, CATS),
    "kind": (DTYPES, ["kind", "size"]),
    "finfo": (INEXACT, ["dtype", "bits", "min", "max", "eps", "smallest_normal"]),
    "iinfo": (INTEGER, ["bits", "min", "max"]),
}


def fail(msg):
    sys.exit(f"gen_dtype_rules: {msg}")


def parse(src):
    sections, cur = {}, None
    for n, line in enumerate(src.read_text().splitlines(), 1):
        if not line.strip() or line.startswith("#"):
            continue
        cols = line.split("\t")
        if cols[0] in SECTIONS:
            name = cols[0]
            if name in sections:
                fail(f"{src}:{n}: section {name} appears twice")
            rows, header = SECTIONS[name]
            got = cols[1:]
            # finfo and kind name their columns; any order, each once.
            if name in ("finfo", "kind", "iinfo"):
                if sorted(got) != sorted(header):
                    fail(f"{src}:{n}: {name} columns {got}, need {header}")
            elif got != header:
                fail(f"{src}:{n}: {name} header {got}, need {header}")
            cur = {"name": name, "cols": got, "rows": {}}
            sections[name] = cur
            continue
        if cur is None:
            fail(f"{src}:{n}: data row before any section header")
        rows, _ = SECTIONS[cur["name"]]
        if cols[0] not in rows:
            fail(f"{src}:{n}: {cols[0]!r} is not a row of section {cur['name']}")
        if cols[0] in cur["rows"]:
            fail(f"{src}:{n}: row {cols[0]} twice in section {cur['name']}")
        if len(cols) != len(cur["cols"]) + 1:
            fail(f"{src}:{n}: {len(cols) - 1} cells, section {cur['name']} has "
                 f"{len(cur['cols'])} columns")
        cur["rows"][cols[0]] = dict(zip(cur["cols"], cols[1:]))
    missing = [s for s in SECTIONS if s not in sections]
    if missing:
        fail(f"{src}: missing section(s) {', '.join(missing)}")
    for name, (rows, _) in SECTIONS.items():
        absent = [r for r in rows if r not in sections[name]["rows"]]
        if absent:
            fail(f"{src}: section {name} lacks rows {', '.join(absent)}")
    return {k: v["rows"] for k, v in sections.items()}


def bit(v, where):
    if v not in ("0", "1"):
        fail(f"{where}: {v!r} is not 0 or 1")
    return "true" if v == "1" else "false"


def num(v, where, kind):
    try:
        int(v) if kind is int else float(v)
    except ValueError:
        fail(f"{where}: {v!r} is not a number")
    return v


def main():
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    src, out = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2])
    if not src.is_file():
        fail(f"{src} is missing. The dtype facts come from Quicksilver's committed "
             "packages/quickmlx/src/dtype_rules.tsv; the binding has no fallback.")
    t = parse(src)
    idx = {d: i for i, d in enumerate(DTYPES)}
    L = [f"// Generated by bindings/mlx/tools/gen_dtype_rules.py from {src.name}. Build output;",
         "// not committed. Indices follow mlx::core::Dtype::Val and Dtype::Category.",
         "#pragma once",
         "#include <cstdint>",
         "namespace mlx::core::dtype_rules {",
         "inline constexpr int kPromote[14][14] = {"]
    for a in DTYPES:
        cells = []
        for b in DTYPES:
            v = t["promote"][a][b]
            if v not in idx:
                fail(f"promote {a} {b}: {v!r} is not a dtype")
            cells.append(str(idx[v]))
        L.append("  {" + ", ".join(cells) + "},")
    L.append("};")
    # issubdtype over dtype (0..13) and category (14..21) indices, from the four sections.
    L.append("inline constexpr bool kSubdtype[22][22] = {")
    for a in DTYPES:
        L.append("  {" + ", ".join(
            [bit(t["issubdtype_dtype"][a][b], f"issubdtype_dtype {a} {b}") for b in DTYPES] +
            [bit(t["issubdtype"][a][c], f"issubdtype {a} {c}") for c in CATS]) + "},")
    for c in CATS:
        L.append("  {" + ", ".join(
            [bit(t["issubdtype_category_dtype"][c][b], f"issubdtype_category_dtype {c} {b}")
             for b in DTYPES] +
            [bit(t["issubcategory"][c][d], f"issubcategory {c} {d}") for d in CATS]) + "},")
    L.append("};")
    for d in DTYPES:
        if t["kind"][d]["kind"] not in KINDS:
            fail(f"kind {d}: {t['kind'][d]['kind']!r}")
        num(t["kind"][d]["size"], f"kind {d} size", int)
    L.append("inline constexpr char kKind[14] = {" +
             ", ".join(f"'{t['kind'][d]['kind']}'" for d in DTYPES) + "};")
    L.append("inline constexpr int kSize[14] = {" +
             ", ".join(t["kind"][d]["size"] for d in DTYPES) + "};")
    L.append("struct FInfo { bool valid; int dtype; int bits; double min, max, eps, smallest_normal; };")
    L.append("inline constexpr FInfo kFinfo[14] = {")
    for d in DTYPES:
        f = t["finfo"].get(d)
        if f is None:
            L.append("  {false, 0, 0, 0, 0, 0, 0},")
            continue
        if f["dtype"] not in idx:
            fail(f"finfo {d} dtype {f['dtype']!r}")
        w = f"finfo {d}"
        L.append(f"  {{true, {idx[f['dtype']]}, {num(f['bits'], w, int)}, {num(f['min'], w, float)}, "
                 f"{num(f['max'], w, float)}, {num(f['eps'], w, float)}, "
                 f"{num(f['smallest_normal'], w, float)}}},")
    L.append("};")
    L.append("struct IInfo { bool valid; int bits; int64_t min; uint64_t max; };")
    L.append("inline constexpr IInfo kIinfo[14] = {")
    for d in DTYPES:
        f = t["iinfo"].get(d)
        if f is None:
            L.append("  {false, 0, 0, 0},")
            continue
        w = f"iinfo {d}"
        mn, mx = int(num(f["min"], w, int)), int(num(f["max"], w, int))
        mn_s = "INT64_MIN" if mn == -(2 ** 63) else f"{mn}LL"
        L.append(f"  {{true, {int(num(f['bits'], w, int))}, {mn_s}, {mx}ULL}},")
    L.append("};")
    L.append("} // namespace mlx::core::dtype_rules")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
