#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Check what the quickpack skill page and README.md tell a reader to use.

These are facts of two documents, so the check needs no qpk binary and runs for every
PR, also for one that changes only documents:
  - each adapter and recipe file that the skill page names exists,
  - both documents explain `qpk approve` and `--allow-builds`,
  - both documents pin the same turbonax commit in their example.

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
    return found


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
