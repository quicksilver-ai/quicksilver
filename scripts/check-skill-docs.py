#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Check what the quickpack skill page and the READMEs tell a reader to use.

These are facts of documents, so the check needs no qpk binary and runs for every
PR, also for one that changes only documents:
  - each adapter and recipe file that the skill page names exists,
  - the skill page and README.md explain `qpk approve` and `--allow-builds`,
  - both pin the same turbonax commit in their example,
  - the `qpk add` lines in the README of a package name every package that its build needs (#1784).

Usage: check-skill-docs.py [repository root]
"""
from __future__ import annotations

import pathlib
import re
import sys

SKILL = "packages/quickpack/skills/quickpack/SKILL.md"
README = "README.md"
REQUIRED_PATH = "adapters/mlx-serve-primitives.yaml"
PIN = re.compile(r"github:davidtai/turbonax@([0-9a-f]{40})")
ADD = re.compile(r"^qpk add --kind lib github:quicksilver-ai/quicksilver//packages/(\S+)$", re.M)
NEIGHBOUR = re.compile(r'\.path = "\.\./([^"]+)"')
PATHS = "scripts/qpk-paths.tsv"


def neighbours(root: pathlib.Path, name: str) -> set[str]:
    """The packages that the build of `name` finds beside itself, and theirs."""
    seen, todo = set(), [name]
    while todo:
        zon = (root / "packages" / todo.pop() / "build.zig.zon").read_text(encoding="utf-8")
        new = set(NEIGHBOUR.findall(zon)) - seen
        seen |= new
        todo += new
    return seen


def install_problems(root: pathlib.Path) -> list[str]:
    # `qpk add` brings the neighbours of a package with an own list, so its README names only the package.
    sections = {line.split("\t")[0] for line in (root / PATHS).read_text(encoding="utf-8").splitlines()}
    found, checked = [], 0
    for readme in sorted((root / "packages").glob("*/README.md")):
        name = readme.parent.name
        named = set(ADD.findall(readme.read_text(encoding="utf-8")))
        if not named or f"{name}_files" in sections:
            continue
        checked += 1
        rel = readme.relative_to(root)
        needed = neighbours(root, name) | {name}
        found += [f"{rel}: the build needs packages/{p}, but no `qpk add` line names it" for p in sorted(needed - named)]
        found += [f"{rel}: a `qpk add` line names packages/{p}, which the build does not need" for p in sorted(named - needed)]
    if checked < 5:
        found.append(f"only {checked} package READMEs with `qpk add` lines found; did the form of the command change?")
    return found


def problems(root: pathlib.Path) -> list[str]:
    skill = (root / SKILL).read_text(encoding="utf-8")
    readme = (root / README).read_text(encoding="utf-8")
    found = []
    paths = set(re.findall(r"(?:adapters|recipes)/[A-Za-z0-9_./-]+\.yaml", skill))
    if REQUIRED_PATH not in paths:
        found.append(f"{SKILL}: does not name {REQUIRED_PATH}")
    found += [f"{SKILL}: names {rel}, which does not exist"
              for rel in sorted(paths) if not (root / rel).is_file()]
    pins = {}
    for name, text in ((SKILL, skill), (README, readme)):
        found += [f"{name}: does not mention `{word}`"
                  for word in ("qpk approve", "--allow-builds") if word not in text]
        pin = PIN.search(text)
        if pin is None:
            found.append(f"{name}: has no github:davidtai/turbonax@<40-digit commit> example")
        else:
            pins[name] = pin.group(1)
    if len(set(pins.values())) > 1:
        found.append(f"turbonax pins differ: {SKILL} has {pins[SKILL]}, {README} has {pins[README]}")
    return found + install_problems(root)


def main(argv: list[str]) -> int:
    root = pathlib.Path(argv[1]) if len(argv) > 1 else pathlib.Path(__file__).resolve().parent.parent
    found = problems(root)
    for problem in found:
        print(f"check-skill-docs: {problem}", file=sys.stderr)
    if not found:
        print("check-skill-docs: OK")
    return 1 if found else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
