#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Check the kernel pages beside the kernel group sources.

A kernel page is a Markdown file in packages/groups/<group>/kernels/ (any depth).
Its first line is `# <kernel file name>`. The AMD assembly groups (rdna_*) keep
one README per group and have no kernel pages.

Rules:
  P1  Every kernel page names, on line 1, a file that exists in the same folder
      (the full file name, or a name without extensions that matches one file).
  P2  Every KGDAG core (`*_core.qkh.hpp`, `*_cores.qkh.hpp`) and every kernel file
      with a `.unit` sidecar has a page that names it on line 1.
  P3  Every file a page names exists: a backticked path with a slash is relative to
      the repository root or the page's folder, or is the tail of a tracked path
      (an include-relative name such as `steel/gemm/gemm.h`); a bare file name with a source
      extension exists in the page's folder or anywhere in the repository.
  P4  No line numbers: no `name.ext:123` and no "line 12" / "lines 3-9".
  P5  The text between the `generated` markers of a page is what
      `kernel_page_tables.py` makes from the sources now. A page without the
      markers has no generated text.
  P6  `scripts/kernel-pages-missing.txt` lists the kernel files that may lack a
      page for now; P2 skips them. An entry that has a page, or no longer needs
      one, is an error, so the list only shrinks.

`--write` brings the text between the markers up to date and changes nothing else.

Before it checks the repository, the script runs a self-test that plants one
violation of each rule and requires each to be reported.
"""
from __future__ import annotations

import pathlib
import posixpath
import re
import subprocess
import sys
import tempfile

import kernel_page_tables

GROUPS_PREFIX = "packages/groups/"
SOURCE_EXTS = (
    ".metal", ".qkh.hpp", ".qk.hpp", ".hpp", ".h", ".zig", ".md",
    ".py", ".sh", ".tsv", ".yaml", ".c", ".cpp", ".s",
    ".metal.unit", ".qk.hpp.unit", ".s.unit",
)
SYSTEM_HEADERS = ("MetalPerformancePrimitives/", "metal_", "simd/")
# Files that the build writes into its cache, and source names that the fusion
# graphs declare for the generator; pages may name them.
GENERATED = frozenset({
    "backends.tsv", "fusion_metal_units.zig", "fusion_kernels.zig", "manifest.tsv",
    "fusion_metal.qk.hpp", "rope_core.qk.hpp",
})
BACKTICK = re.compile(r"`([^`\n]+)`")
LINK = re.compile(r"\]\(([^)\s#]+)(?:#[^)]*)?\)")
PATH_TOKEN = re.compile(r"^[A-Za-z0-9_./-]+$")
LINE_REF = re.compile(r"\.[A-Za-z0-9]+:\d+\b|\blines? \d+")


WRITE_COMMAND = "python3 scripts/check-kernel-pages.py --write"
MISSING_LIST = "scripts/kernel-pages-missing.txt"


def read_missing(root: pathlib.Path) -> set[str]:
    path = root / MISSING_LIST
    if not path.is_file():
        return set()
    entries = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            entries.add(line)
    return entries


def group_of(path: str) -> str:
    return path[len(GROUPS_PREFIX):].split("/", 1)[0]


def in_scope(path: str) -> bool:
    if not path.startswith(GROUPS_PREFIX):
        return False
    if group_of(path).startswith("rdna_"):
        return False
    parts = path[len(GROUPS_PREFIX):].split("/")
    return len(parts) >= 3 and parts[1] == "kernels"


def is_page(path: str) -> bool:
    return in_scope(path) and path.endswith(".md") and not path.endswith("/README.md")


def needs_page(path: str, files: set[str]) -> bool:
    if not in_scope(path) or path.endswith((".md", ".unit")):
        return False
    name = posixpath.basename(path)
    if name.endswith(("_core.qkh.hpp", "_cores.qkh.hpp")):
        return True
    return f"{path}.unit" in files


def has_source_ext(token: str) -> bool:
    return token.endswith(SOURCE_EXTS)


def stem(name: str) -> str:
    return name.split(".", 1)[0]


def title_target(folder: str, title: str, files: set[str]) -> str | None:
    name = title.strip().strip("`").strip()
    exact = posixpath.join(folder, name)
    if exact in files:
        return exact
    if "." in name:
        return None
    matches = [
        f for f in files
        if posixpath.dirname(f) == folder
        and stem(posixpath.basename(f)) == name
        and not f.endswith((".md", ".unit"))
    ]
    return matches[0] if len(matches) == 1 else None


def path_exists(token: str, page: str, files: set[str]) -> bool:
    folder = posixpath.dirname(page)
    if token in files:
        return True
    if posixpath.normpath(posixpath.join(folder, token)) in files:
        return True
    # Include-relative or group-relative paths, such as `steel/gemm/gemm.h`.
    return any(f.endswith("/" + token) for f in files)


def check(root: pathlib.Path, files: set[str], missing: frozenset[str] = frozenset()) -> list[str]:
    errors: list[str] = []
    basenames = {posixpath.basename(f) for f in files}
    covered: set[str] = set()
    for page in sorted(f for f in files if is_page(f)):
        folder = posixpath.dirname(page)
        text = (root / page).read_text(encoding="utf-8")
        lines = text.splitlines()
        first = lines[0] if lines else ""
        if not first.startswith("# "):
            errors.append(f"P1 {page}: line 1 must be '# <kernel file name>'")
        else:
            target = title_target(folder, first[2:], files)
            if target is None:
                errors.append(f"P1 {page}: names '{first[2:].strip()}', which is not in {folder}/")
            else:
                covered.add(target)
                try:
                    current = kernel_page_tables.updated_page(root, page, target, files)
                except kernel_page_tables.TableError as err:
                    errors.append(f"P5 {page}: {err}")
                else:
                    if current is not None and current != text:
                        errors.append(f"P5 {page}: the generated tables are out of date; run {WRITE_COMMAND}")
        tokens = [m.group(1).strip() for m in BACKTICK.finditer(text)]
        tokens += [m.group(1).strip() for m in LINK.finditer(text) if "://" not in m.group(1)]
        for token in tokens:
            if token.startswith(".") and "/" not in token:
                continue
            if token.startswith(SYSTEM_HEADERS) or posixpath.basename(token) in GENERATED:
                continue
            if not PATH_TOKEN.match(token) or not has_source_ext(token):
                continue
            if "/" in token:
                if not path_exists(token, page, files):
                    errors.append(f"P3 {page}: names '{token}', which does not exist")
            elif posixpath.join(folder, token) not in files and token not in basenames:
                errors.append(f"P3 {page}: names '{token}', which does not exist")
        for number, line in enumerate(lines, 1):
            if LINE_REF.search(line):
                errors.append(f"P4 {page}:{number}: line number reference: {line.strip()[:80]}")
    for source in sorted(f for f in files if needs_page(f, files)):
        if source not in covered and source not in missing:
            errors.append(f"P2 {source}: no kernel page names this file")
    for entry in sorted(missing):
        if entry in covered:
            errors.append(f"P6 {entry}: has a page now; remove it from {MISSING_LIST}")
        elif entry not in files or not needs_page(entry, files):
            errors.append(f"P6 {entry}: needs no page (gone or not a kernel); remove it from {MISSING_LIST}")
    return errors


def write_tables(root: pathlib.Path, files: set[str]) -> list[str]:
    """Update the generated text of every page. Returns the pages that changed."""
    changed: list[str] = []
    for page in sorted(f for f in files if is_page(f)):
        text = (root / page).read_text(encoding="utf-8")
        target = title_target(posixpath.dirname(page), text.split("\n", 1)[0][2:], files)
        if target is None:
            continue
        current = kernel_page_tables.updated_page(root, page, target, files)
        if current is not None and current != text:
            (root / page).write_text(current, encoding="utf-8")
            changed.append(page)
    return changed


def tracked_files(root: pathlib.Path) -> set[str]:
    out = subprocess.run(
        ["git", "ls-files", "--cached", "--others", "--exclude-standard"],
        cwd=root, check=True, capture_output=True, text=True,
    ).stdout
    return {line for line in out.splitlines() if line and (root / line).is_file()}


def selftest() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = pathlib.Path(tmp)
        good = {
            "packages/groups/g/kernels/a_core.qkh.hpp": "",
            "packages/groups/g/kernels/a_core.md": "# a_core.qkh.hpp\n\nSee `packages/groups/g/kernels/a_core.qkh.hpp` and `b.metal`.\n",
            "packages/groups/g/kernels/b.metal": "",
            "packages/groups/g/kernels/b.metal.unit": "",
            "packages/groups/g/kernels/b.md": "# b.metal\n\nUses `a_core.qkh.hpp`.\n",
            "packages/groups/rdna_x/kernels/k.s": "",
            "packages/groups/rdna_x/kernels/k.s.unit": "",
        }
        for rel, body in good.items():
            (root / rel).parent.mkdir(parents=True, exist_ok=True)
            (root / rel).write_text(body, encoding="utf-8")
        clean = check(root, set(good))
        if clean:
            raise SystemExit(f"selftest: clean tree reported errors: {clean}")
        planted = {
            "packages/groups/g/kernels/gone.md": ("# gone.metal\n", "P1"),
            "packages/groups/g/kernels/c_core.qkh.hpp": ("", "P2"),
            "packages/groups/g/kernels/bad_path.md": ("# b.metal\n\nSee `src/missing.zig`.\n", "P3"),
            "packages/groups/g/kernels/line_ref.md": ("# b.metal\n\nSee `b.metal:12`.\n", "P4"),
        }
        for rel, (body, rule) in planted.items():
            (root / rel).write_text(body, encoding="utf-8")
            errors = check(root, set(good) | {rel})
            if not any(e.startswith(rule) for e in errors):
                raise SystemExit(f"selftest: planted {rule} in {rel} was not reported: {errors}")
            (root / rel).unlink()
        core = "packages/groups/g/kernels/c_core.qkh.hpp"
        (root / core).write_text("", encoding="utf-8")
        if check(root, set(good) | {core}, frozenset({core})):
            raise SystemExit("selftest: a listed missing page was reported")
        for entry in ("packages/groups/g/kernels/a_core.qkh.hpp", "packages/groups/g/kernels/gone_core.qkh.hpp"):
            if not any(e.startswith("P6") for e in check(root, set(good), frozenset({entry}))):
                raise SystemExit(f"selftest: stale missing-list entry {entry} was not reported")
        (root / core).unlink()
    with tempfile.TemporaryDirectory() as tmp:
        kernel_page_tables.selftest(pathlib.Path(tmp))
    with tempfile.TemporaryDirectory() as tmp:
        root = pathlib.Path(tmp)
        page = "packages/groups/g/kernels/a.md"
        stale = f"# a.metal\n\n{kernel_page_tables.BEGIN}\nold\n{kernel_page_tables.END}\n"
        files = kernel_page_tables.write_selftest_tree(root) | {page}
        (root / page).write_text(stale, encoding="utf-8")
        if not any(e.startswith("P5") for e in check(root, files)):
            raise SystemExit("selftest: a stale table was not reported")
        if write_tables(root, files) != [page] or check(root, files):
            raise SystemExit("selftest: --write did not bring the table up to date")


def main() -> int:
    selftest()
    root = pathlib.Path(__file__).resolve().parent.parent
    args = sys.argv[1:]
    if args == ["--write"]:
        try:
            for page in write_tables(root, tracked_files(root)):
                print(f"updated {page}")
        except kernel_page_tables.TableError as err:
            print(f"check-kernel-pages: {err}", file=sys.stderr)
            return 1
        return 0
    if args:
        print("usage: check-kernel-pages.py [--write]", file=sys.stderr)
        return 2
    errors = check(root, tracked_files(root), frozenset(read_missing(root)))
    for error in errors:
        print(error, file=sys.stderr)
    if errors:
        print(f"check-kernel-pages: {len(errors)} problem(s)", file=sys.stderr)
        return 1
    print("check-kernel-pages: OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
