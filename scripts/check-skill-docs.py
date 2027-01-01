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
PKG_SKILLS_DIR = "packages/quickpack/skills"
AGENTS_SKILLS_DIR = ".agents/skills"
BUILD_ZIG_PATH = "packages/quickpack/build.zig"
SKILLS_ZIG_PATH = "packages/quickpack/src/skills.zig"
README = "README.md"
REQUIRED_PATH = "adapters/mlx-serve-primitives.yaml"
PIN = re.compile(r"github:davidtai/turbonax@([0-9a-f]{40})")
ADD = re.compile(r"^qpk add --kind lib github:quicksilver-ai/quicksilver//packages/(\S+)$", re.M)
NEIGHBOUR = re.compile(r'\.path = "\.\./([^"]+)"')
PATHS = "packages/quickpack/qpk-paths.tsv"
SKILL_NAME_RE = re.compile(r"^[a-z0-9][a-z0-9-]*[a-z0-9]$|^[a-z0-9]$")
HYGIENE_RULES = (
    ("secret-token", re.compile(r"(?:\bsk-[A-Za-z0-9]{20,}|\bghp_[A-Za-z0-9]{20,}|\bgho_[A-Za-z0-9]{20,}|\bhf_[A-Za-z0-9]{20,}|\bAKIA[0-9A-Z]{16}\b|BEGIN [A-Z ]*PRIVATE KEY)")),
    ("local-user-path", re.compile(r"(?:/Users/|/home/[A-Za-z0-9._-]+/|/root/|C:\\Users\\)")),
)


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


def bundled_skill_problems(root: pathlib.Path) -> list[str]:
    """Validate bundled skills under packages/quickpack/skills/ and .agents/skills/."""
    found: list[str] = []
    pkg_dir = root / PKG_SKILLS_DIR
    agents_dir = root / AGENTS_SKILLS_DIR

    # Zero symlinks anywhere under either skill tree.
    for tree in (pkg_dir, agents_dir):
        if not tree.exists():
            found.append(f"missing skill directory: {tree.relative_to(root)}")
            continue
        for entry in [tree] + sorted(tree.rglob("*")):
            if entry.is_symlink():
                found.append(f"{entry.relative_to(root)}: symlinks are forbidden in skill trees")

    if not pkg_dir.is_dir():
        return found

    pkg_names: set[str] = set()
    for sub in sorted(pkg_dir.iterdir()):
        if not sub.is_dir():
            continue
        name = sub.name
        pkg_names.add(name)
        rel = (sub / "SKILL.md").relative_to(root)
        if not SKILL_NAME_RE.match(name):
            found.append(f"{rel}: invalid skill directory name '{name}'")
        skill_md = sub / "SKILL.md"
        if not skill_md.is_file():
            found.append(f"{rel}: missing SKILL.md")
            continue
        text = skill_md.read_text(encoding="utf-8")
        if not text.startswith("---\n"):
            found.append(f"{rel}: missing YAML frontmatter")
        else:
            parts = text.split("---\n", 2)
            if len(parts) < 3:
                found.append(f"{rel}: unterminated YAML frontmatter")
            else:
                fm = parts[1]
                m = re.search(r"^name:\s*(\S+)\s*$", fm, re.M)
                if m is None or m.group(1) != name:
                    found.append(f"{rel}: frontmatter name does not match directory '{name}'")
                if not re.search(r"^description:\s*\S+", fm, re.M):
                    found.append(f"{rel}: frontmatter missing non-empty description")
        for idx, line in enumerate(text.splitlines(), 1):
            for rule_name, pat in HYGIENE_RULES:
                if pat.search(line):
                    found.append(f"{rel}:{idx}: failed hygiene rule '{rule_name}'")

    # Dev skills (every bundled skill except paranoid `quickpack`) must mirror byte-for-byte
    # into `.agents/skills/<name>/SKILL.md` for automatic repo-local agent discovery.
    expected_agents = pkg_names - {"quickpack"}
    if agents_dir.is_dir():
        actual_agents = {p.name for p in agents_dir.iterdir() if p.is_dir()}
        for missing in sorted(expected_agents - actual_agents):
            found.append(f"{AGENTS_SKILLS_DIR}/{missing}/SKILL.md: missing repo-local mirror")
        for extra in sorted(actual_agents - expected_agents):
            found.append(f"{AGENTS_SKILLS_DIR}/{extra}: unexpected entry not mirrored from {PKG_SKILLS_DIR}")
        for name in sorted(expected_agents & actual_agents):
            src = pkg_dir / name / "SKILL.md"
            dst = agents_dir / name / "SKILL.md"
            if not dst.is_file():
                found.append(f"{dst.relative_to(root)}: missing SKILL.md")
            elif src.read_bytes() != dst.read_bytes():
                found.append(f"{dst.relative_to(root)}: out of sync with {src.relative_to(root)}")

    # Verify build.zig skill imports and src/skills.zig ALL stay in lockstep with disk.
    build_zig = (root / BUILD_ZIG_PATH).read_text(encoding="utf-8")
    mod_build_names = set(re.findall(r'mod\.addAnonymousImport\("skill_([^"]+)"', build_zig))
    test_build_names = set(re.findall(r'qpk_test_mod\.addAnonymousImport\("skill_([^"]+)"', build_zig))
    for label, bset in (("createQpkModule", mod_build_names), ("qpk_test_mod", test_build_names)):
        for n in sorted(pkg_names - bset):
            found.append(f"{BUILD_ZIG_PATH}: {label} is missing skill_{n}")
        for n in sorted(bset - pkg_names):
            found.append(f"{BUILD_ZIG_PATH}: {label} imports missing skill_{n}")

    skills_zig = (root / SKILLS_ZIG_PATH).read_text(encoding="utf-8")
    zig_names = set(re.findall(r'\.name = "([^"]+)"', skills_zig))
    for n in sorted(pkg_names - zig_names):
        found.append(f"{SKILLS_ZIG_PATH}: ALL is missing '{n}'")
    for n in sorted(zig_names - pkg_names):
        found.append(f"{SKILLS_ZIG_PATH}: ALL names missing skill '{n}'")

    agents_md = root / "AGENTS.md"
    if agents_md.is_file():
        for idx, line in enumerate(agents_md.read_text(encoding="utf-8").splitlines(), 1):
            for rule_name, pat in HYGIENE_RULES:
                if pat.search(line):
                    found.append(f"AGENTS.md:{idx}: failed hygiene rule '{rule_name}'")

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
    return found + install_problems(root) + bundled_skill_problems(root)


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
