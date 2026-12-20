#!/usr/bin/env python3
"""List the mlx-c functions the binding can call that libquicksilver does not export.

    python3 -I bindings/mlx/tools/unexported.py [--omlx-usage <omlx-usage.tsv>] [--check]

Reads every MLXC_FN / MLXC_CALL / MLXC_HAS name in bindings/mlx/src (hand-written and
generated) and the export list in src/mlx_compat/exports.zig, and writes
bindings/mlx/unexported.tsv:
  mlx_c      the mlx-c function libquicksilver does not export
  cxx        the MLX C++ functions of the binding that call it
  fallback   for an _axes/_axis variant: the exported sibling the binding uses instead when
             the arguments allow it (see tools/gen_api.py call_lines), else -
  omlx       the oMLX path's use from omlx-usage.tsv (on_hot_path of the APIs that lower to
             it: yes, load-only, no), or - when the scan lists no API for it
With --check, fail if the committed file differs.
"""
import pathlib
import re
import sys

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent
REPO = ROOT.parent.parent
OUT = ROOT / "unexported.tsv"


def main():
    argv = sys.argv[1:]
    check = "--check" in argv
    usage = None
    if "--omlx-usage" in argv:
        usage = pathlib.Path(argv[argv.index("--omlx-usage") + 1])
    exports = set(re.findall(r'"(mlx_\w+)"', (REPO / "src/mlx_compat/exports.zig").read_text()))
    # Exported beside the generated list (scripts/check-mlx-abi.sh adds the same two).
    exports |= {"mlx_slice_update_inplace", "mlx_empty"}

    # name -> C++ functions calling it. Generated definitions name their mlx-c function in a
    # `// mlx_x` comment line above the signature; hand-written files are attributed by file.
    callers = {}
    gen = (ROOT / "src/gen/api_gen.cpp").read_text().splitlines()
    current, ns = None, ""
    for line in gen:
        m = re.match(r"namespace (mlx::core[\w:]*) \{", line)
        if m:
            ns = m.group(1)
        m = re.match(r"\S.*?\b(\w+)\(.*\) \{$", line)
        if m and not line.startswith("//"):
            current = f"{ns}::{m.group(1)}".replace("mlx::core::", "")
        for name in re.findall(r"MLXC_(?:FN|CALL|HAS)\((mlx_\w+)", line):
            callers.setdefault(name, set()).add(current)
    for path in sorted((ROOT / "src").glob("*.cpp")):
        for name in re.findall(r"MLXC_(?:FN|CALL|HAS)\((mlx_\w+)", path.read_text()):
            callers.setdefault(name, set()).add(f"src/{path.name}")

    # Fallbacks: `if (!MLXC_HAS(primary) && ... && MLXC_HAS(sibling))`.
    fallback = {}
    for p, sib in re.findall(r"!MLXC_HAS\((mlx_\w+)\) && .*? && MLXC_HAS\((mlx_\w+)\)", "\n".join(gen)):
        fallback.setdefault(p, []).append(sib)

    hot = {}
    if usage:
        rows = usage.read_text().splitlines()
        head = rows[0].split("\t")
        ci, hi = head.index("mlx_c_fns"), head.index("on_hot_path")
        rank = {"yes": 3, "load-only": 2, "no": 1}
        for row in rows[1:]:
            cols = row.split("\t")
            for fn in re.findall(r"mlx_\w+", cols[ci]):
                h = cols[hi]
                if rank.get(h, 0) > rank.get(hot.get(fn, ""), 0):
                    hot[fn] = h

    lines = ["mlx_c\tcxx\tfallback\tomlx"]
    for name in sorted(n for n in callers if n not in exports):
        cx = ",".join(sorted(c for c in callers[name] if c))
        fb = ",".join(f for f in fallback.get(name, []) if f in exports) or "-"
        lines.append(f"{name}\t{cx}\t{fb}\t{hot.get(name, '-')}")
    text = "\n".join(lines) + "\n"
    if check:
        if not OUT.exists() or OUT.read_text() != text:
            sys.exit(f"unexported: {OUT} is out of date")
        print("unexported: up to date")
        return
    OUT.write_text(text)
    n = len(lines) - 1
    print(f"unexported: {n} functions the binding can call are not exported by libquicksilver "
          f"({sum(1 for l in lines[1:] if l.endswith(chr(9) + 'yes'))} on the oMLX hot path)")


if __name__ == "__main__":
    main()
