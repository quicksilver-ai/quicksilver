"""The proof gate's text guard (README.md, "The text guard").

    python3 -I text-guard.py ROOT MANIFEST

ROOT is the generator's Lean package folder after regeneration: the regenerated sources and the
pinned Lean library they import. MANIFEST is the theorem manifest. The guard fails (exit 1) when:

- any file under ROOT (build output in .lake/build excepted) contains `skipKernelTC`, or a Lean
  file contains `set_option debug.`, or a lakefile names a `debug.` option;
- a manifest module has no source file under ROOT;
- a manifest module's source contains `implemented_by` or `extern`.

It reads text, so a refusal can only keep a theorem from `proved`, never grant it. It does not see
an option set any other way, for example from code that runs at build time.
"""
import json
import pathlib
import re
import sys

EVERY_FILE = [re.compile(rb"skipKernelTC")]
LEAN_FILE = [re.compile(rb"\bset_option\s+debug\.")]
LAKEFILE = [re.compile(rb"\bdebug\.[A-Za-z]")]
THEOREM_MODULE = [re.compile(rb"\b(implemented_by|extern)\b")]


def is_build_output(rel):
    parts = rel.parts
    return any(parts[i] == ".lake" and parts[i + 1] == "build" for i in range(len(parts) - 1))


def hits(path, patterns):
    data = path.read_bytes()
    return [p.pattern.decode() for p in patterns if p.search(data)]


def problems(root, manifest):
    out = []
    for path in sorted(root.rglob("*")):
        rel = path.relative_to(root)
        if path.is_symlink() or not path.is_file() or is_build_output(rel):
            continue
        patterns = list(EVERY_FILE)
        if path.suffix == ".lean":
            patterns += LEAN_FILE
        if path.name.startswith("lakefile"):
            patterns += LAKEFILE
        out += [f"{rel}: contains /{p}/" for p in hits(path, patterns)]
    with open(manifest, encoding="utf-8") as f:
        modules = sorted({t["module"] for t in json.load(f)["theorems"]})
    for m in modules:
        src = root.joinpath(*m.split(".")).with_suffix(".lean")
        if src.is_symlink() or not src.is_file():
            out.append(f"theorem module {m} has no source file in the regenerated tree")
            continue
        out += [f"theorem module {m}: contains /{p}/" for p in hits(src, THEOREM_MODULE)]
    return out


def main(argv):
    if len(argv) != 3:
        print(__doc__, file=sys.stderr)
        return 2
    found = problems(pathlib.Path(argv[1]), argv[2])
    for p in found:
        print(f"text guard: {p}", file=sys.stderr)
    if found:
        print("text guard: FAIL (no theorem from this tree can be proved)", file=sys.stderr)
        return 1
    print("text guard: no kernel-check or compiler escape found")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
