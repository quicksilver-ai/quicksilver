"""The proof gate's text guard (README.md, "The text guard").

    python3 -I text-guard.py ROOT MANIFEST

ROOT is the generator's Lean package folder after regeneration: the regenerated sources and the
pinned Lean library they import. MANIFEST is the theorem manifest. The guard fails (exit 1) when:

- a Lean file has a `set_option` whose option is not in ALLOWED_OPTIONS;
- a Lean file contains one of REFUSED_WORDS (`native_decide` is allowed in manifest theorem
  modules only: the gate accepts a theorem's own native_decide axiom, see ProofGate.lean);
- any file contains `skipKernelTC`, or a lakefile names a `debug.` option;
- a manifest module has no source file under ROOT, or its path has a symlink component or
  resolves outside ROOT;
- any entry under ROOT is a symlink (to a file or a directory) or not a regular file.

The contents of .lake/build (what Lake built from the sources read here) are not read; the entry
itself is checked like any other, so it cannot be a symlink. Comments are not skipped: a refused word in a comment
fails too. The guard reads text, so a refusal can only keep a theorem from `proved`, never grant
it. It does not see an option set any other way, for example by code that runs at build time.
"""
import json
import os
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


def module_source(root, m):
    """The source file of module m under root, or None. Every path component from root down must
    be a real directory or file (no symlink), and the file must resolve inside root."""
    rel = pathlib.Path(*m.split(".")).with_suffix(".lean")
    path = root
    for part in rel.parts:
        path = path / part
        if path.is_symlink():
            return None
    real_root = root.resolve()
    if not path.is_file() or real_root not in path.resolve().parents:
        return None
    return rel


def problems(root, manifest):
    out = []
    with open(manifest, encoding="utf-8") as f:
        modules = sorted({t["module"] for t in json.load(f)["theorems"]})
    theorem_sources = set()
    for m in modules:
        rel = module_source(root, m)
        if rel is None:
            out.append(f"theorem module {m} has no source file inside the regenerated tree (or its path has a symlink)")
        else:
            theorem_sources.add(rel)
    # Every entry under root is read or refused: a symlink (to a file or a directory) is refused,
    # because the guard does not follow it and could miss what it points to.
    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        here = pathlib.Path(dirpath)
        for name in sorted(dirnames + filenames):
            path = here / name
            rel = path.relative_to(root)
            if path.is_symlink():
                out.append(f"{rel}: is a symlink")
            elif name in filenames and path.is_file():
                out += [f"{rel}: {p}" for p in file_problems(path, rel in theorem_sources)]
            elif name in filenames:
                out.append(f"{rel}: is not a regular file")
        # Descend into real directories only, and not into build output: the entry .lake/build
        # itself is checked above, its contents (what Lake built from the sources read here) not.
        dirnames[:] = sorted(d for d in dirnames
                             if not (here / d).is_symlink() and not is_build_output((here / d).relative_to(root)))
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
