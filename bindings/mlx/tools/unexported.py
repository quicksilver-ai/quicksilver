#!/usr/bin/env python3
"""List the mlx-c functions the binding can call that libquicksilver does not export.

    python3 -I bindings/mlx/tools/unexported.py [--check | --print-imports]

Reads every MLXC_FN / MLXC_CALL / MLXC_HAS and direct dlsym(..., "mlx_*") name in
bindings/mlx/src (hand-written and generated) and the export list in
packages/quickmlx/src/exports.zig, and writes bindings/mlx/unexported.tsv:
  mlx_c      the mlx-c function libquicksilver does not export
  cxx        the MLX C++ functions of the binding that call it
It reads only files in this repository. With --check, fail if the committed file differs.
With --print-imports, print every sorted mlx_* symbol the binding resolves (one per line).
"""
import pathlib
import re
import sys

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent
REPO = ROOT.parent.parent
OUT = ROOT / "unexported.tsv"

DLSYM_RE = re.compile(r'\bdlsym\s*\([^,]+,\s*"(mlx_\w+)"\s*\)')


def collect_callers():
    # name -> C++ functions/files calling it. Generated definitions name their mlx-c function in a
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
        for name in DLSYM_RE.findall(line):
            callers.setdefault(name, set()).add(current)
    for pattern in ("*.cpp", "*.h"):
        for path in sorted((ROOT / "src").glob(pattern)):
            text = path.read_text()
            for name in re.findall(r"MLXC_(?:FN|CALL|HAS)\((mlx_\w+)", text):
                callers.setdefault(name, set()).add(f"src/{path.name}")
            for name in DLSYM_RE.findall(text):
                callers.setdefault(name, set()).add(f"src/{path.name}")
    return callers


def main():
    argv = sys.argv[1:]
    if any(a not in ("--check", "--print-imports") for a in argv):
        sys.exit(__doc__)
    check = "--check" in argv
    print_imports = "--print-imports" in argv
    if check and print_imports:
        sys.exit(__doc__)

    callers = collect_callers()
    if print_imports:
        for name in sorted(callers):
            print(name)
        return

    exports = set(re.findall(r'"(mlx_\w+)"', (REPO / "packages/quickmlx/src/exports.zig").read_text()))
    # Exported beside the generated list (scripts/check-mlx-abi.sh adds the same two).
    exports |= {"mlx_slice_update_inplace", "mlx_empty"}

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
