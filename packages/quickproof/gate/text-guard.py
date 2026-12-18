"""The proof gate's text guard (README.md, "The text guard").

    python3 -I text-guard.py ROOT MANIFEST

ROOT is the generator's Lean package folder after regeneration: the regenerated sources and the
pinned Lean library they import. MANIFEST is the theorem manifest. The guard fails (exit 1) when:

- a Lean file has a `set_option` whose option is not in ALLOWED_OPTIONS;
- a Lean file contains one of REFUSED_WORDS (`native_decide` is allowed in manifest theorem
  modules only: the gate accepts a theorem's own native_decide axiom, see ProofGate.lean);
- any file contains `skipKernelTC`, or a lakefile names a `debug.` option;
- a manifest module has no source file under ROOT.

Build output in .lake/build is skipped. Comments are not skipped: a refused word in a comment
fails too. The guard reads text, so a refusal can only keep a theorem from `proved`, never grant
it. It does not see an option set any other way, for example by code that runs at build time.
"""
import json
import pathlib
import re
import sys

# Options that only raise elaboration limits; none of them turns a check off.
ALLOWED_OPTIONS = {"maxRecDepth", "maxHeartbeats", "synthInstance.maxHeartbeats"}
# `implemented_by` and `extern` would swap the compiled body native_decide runs; a hand `axiom`
# could imitate native_decide's own axiom by name and type.
REFUSED_WORDS = ["unsafe", "implemented_by", "extern", "native_decide", "axiom"]
THEOREM_MODULE_ALLOWED = {"native_decide"}

SET_OPTION = re.compile(rb"\bset_option\s+(\S+)")
WORDS = [(w, re.compile(rb"\b" + w.encode() + rb"\b")) for w in REFUSED_WORDS]
EVERY_FILE = re.compile(rb"skipKernelTC")
LAKEFILE = re.compile(rb"\bdebug\.[A-Za-z]")


def is_build_output(rel):
    parts = rel.parts
    return any(parts[i] == ".lake" and parts[i + 1] == "build" for i in range(len(parts) - 1))


def file_problems(path, theorem_module):
    data = path.read_bytes()
    out = []
    if EVERY_FILE.search(data):
        out.append("contains skipKernelTC")
    if path.name.startswith("lakefile") and LAKEFILE.search(data):
        out.append("lakefile names a debug. option")
    if path.suffix == ".lean":
        for m in SET_OPTION.finditer(data):
            opt = m.group(1).decode(errors="replace")
            if opt not in ALLOWED_OPTIONS:
                out.append(f"set_option {opt} is not in {sorted(ALLOWED_OPTIONS)}")
        out += [f"contains {w}" for w, p in WORDS
                if p.search(data) and not (theorem_module and w in THEOREM_MODULE_ALLOWED)]
    return out


def problems(root, manifest):
    out = []
    with open(manifest, encoding="utf-8") as f:
        modules = sorted({t["module"] for t in json.load(f)["theorems"]})
    theorem_sources = set()
    for m in modules:
        src = root.joinpath(*m.split(".")).with_suffix(".lean")
        if src.is_symlink() or not src.is_file():
            out.append(f"theorem module {m} has no source file in the regenerated tree")
        else:
            theorem_sources.add(src.relative_to(root))
    for path in sorted(root.rglob("*")):
        rel = path.relative_to(root)
        if path.is_symlink() or not path.is_file() or is_build_output(rel):
            continue
        out += [f"{rel}: {p}" for p in file_problems(path, rel in theorem_sources)]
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
    print("text guard: no refused option or word found")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
