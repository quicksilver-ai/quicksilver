#!/usr/bin/env python3
"""List the mlx-c functions the binding can call that libquicksilver does not export.

    python3 -I bindings/mlx/tools/unexported.py [--check]

Reads every MLXC_FN / MLXC_CALL / MLXC_HAS name in bindings/mlx/src (hand-written and
generated) and the export list in src/mlx_compat/exports.zig, and writes
bindings/mlx/unexported.tsv:
  mlx_c      the mlx-c function libquicksilver does not export
  cxx        the MLX C++ functions of the binding that call it
It reads only files in this repository. With --check, fail if the committed file differs.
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
    if any(a != "--check" for a in argv):
        sys.exit(__doc__)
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

    lines = ["mlx_c\tcxx"]
    for name in sorted(n for n in callers if n not in exports):
        cx = ",".join(sorted(c for c in callers[name] if c))
        lines.append(f"{name}\t{cx}")
    text = "\n".join(lines) + "\n"
    if check:
        if not OUT.exists() or OUT.read_text() != text:
            sys.exit(f"unexported: {OUT} is out of date")
        print("unexported: up to date")
        return
    OUT.write_text(text)
    n = len(lines) - 1
    print(f"unexported: {n} functions the binding can call are not exported by libquicksilver")


if __name__ == "__main__":
    main()
