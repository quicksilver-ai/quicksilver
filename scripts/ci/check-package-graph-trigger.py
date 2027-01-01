#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Decides whether the macOS `package-graph` job (E1-E4) must run for a PR diff (#905 Option 2).

Triggers E1-E4 when ANY of the following holds:
  1. Path rule: a changed path matches a dependency fact:
     - `**/quickpack.yaml` (or root `quickpack.yaml`)
     - `**/build.zig` (or root `build.zig`)
     - `**/build.zig.zon` (or root `build.zig.zon`)
     - `**/.paths` (or root `.paths`)
     - `scripts/qpk-source-archive.sh`
     - `packages/quickpack/qpk-paths.tsv`
     - `scripts/install-qpk.sh`
     - `scripts/check-package-graph.sh`
     - `scripts/test-consumer-fixture.sh`
     - `scripts/test-qpk-installer.sh`
     - `scripts/ci/check-package-graph-trigger.py`
     - `packages/quickpack/test/stage_e4_test.zig`
     - `packages/quickpack/src/e4_api.zig`
     - `tools/zigcheck/roots.tsv`
     - `tests/consumer/**`
  2. File-lifecycle rule: a `.zig` file under a package root (`packages/**`) is added, deleted, or renamed.
  3. Import rule: an added (`+`) or removed (`-`) diff line in any `.zig` file under a package
     root or `src/**` contains a non-relative `@import("...")` (i.e. target does not end with `.zig`).

The package roots come from `tools/zigcheck/roots.tsv`, the table that zigcheck and the Zig checks read.
"""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import repo_roots  # noqa: E402

EXACT_FILES = {
    "quickpack.yaml",
    "build.zig",
    "build.zig.zon",
    ".paths",
    "scripts/qpk-source-archive.sh",
    "packages/quickpack/qpk-paths.tsv",
    "scripts/install-qpk.sh",
    "scripts/check-package-graph.sh",
    "scripts/test-consumer-fixture.sh",
    "scripts/test-qpk-installer.sh",
    "scripts/ci/check-package-graph-trigger.py",
    "packages/quickpack/test/stage_e4_test.zig",
    "packages/quickpack/src/e4_api.zig",
    "tools/zigcheck/roots.tsv",
}

CORE_SOURCE_ROOT = "src"
PACKAGE_ROOTS = repo_roots.package_roots()


def under_any(path: str, roots: tuple[str, ...]) -> bool:
    return any(path.startswith(r + "/") for r in roots)

BASENAME_FILES = {
    "quickpack.yaml",
    "build.zig",
    "build.zig.zon",
    ".paths",
}

IMPORT_RE = re.compile(r'@import\s*\(\s*"([^"]+)"\s*\)')
ZIG_BUILTIN_MODULES = frozenset({"std", "builtin", "root"})


def path_matches_dep_fact(path: str) -> bool:
    if path in EXACT_FILES:
        return True
    if os.path.basename(path) in BASENAME_FILES:
        return True
    if path.startswith("tests/consumer/"):
        return True
    return False


def is_tracked_zig_source(path: str) -> bool:
    return path.endswith(".zig") and under_any(path, PACKAGE_ROOTS + (CORE_SOURCE_ROOT,))


def line_has_non_relative_import(line: str) -> bool:
    for m in IMPORT_RE.finditer(line):
        target = m.group(1)
        if not target.endswith(".zig") and target not in ZIG_BUILTIN_MODULES:
            return True
    return False


def evaluate_diff(name_status_lines: list[str], unified_diff_text: str) -> tuple[bool, list[str]]:
    reasons: list[str] = []

    for raw in name_status_lines:
        raw = raw.strip()
        if not raw:
            continue
        parts = raw.split("\t")
        status = parts[0]
        paths = parts[1:]
        for p in paths:
            if path_matches_dep_fact(p):
                reasons.append(f"path:{p}")
        if status.startswith(("A", "D", "R")):
            for p in paths:
                if under_any(p, PACKAGE_ROOTS) and p.endswith(".zig"):
                    reasons.append(f"zig_file_{status}:{p}")

    cur_file: str | None = None
    for line in unified_diff_text.splitlines():
        if line.startswith("diff --git "):
            cur_file = None
            continue
        if line.startswith("+++ b/"):
            cur_file = line[len("+++ b/") :]
            continue
        if line.startswith("+++ /dev/null"):
            continue
        if line.startswith("--- a/") and cur_file is None:
            cur_file = line[len("--- a/") :]
            continue
        if cur_file is None or not is_tracked_zig_source(cur_file):
            continue
        if (line.startswith("+") and not line.startswith("+++")) or (
            line.startswith("-") and not line.startswith("---")
        ):
            body = line[1:]
            if line_has_non_relative_import(body):
                reasons.append(f"import:{cur_file}:{body.strip()}")

    # Deduplicate preserving order.
    dedup = list(dict.fromkeys(reasons))
    return (len(dedup) > 0, dedup)


def git_capture(repo: str, args: list[str]) -> str:
    res = subprocess.run(
        ["git", "-C", repo, *args],
        check=True,
        capture_output=True,
        text=True,
    )
    return res.stdout


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Evaluate package-graph E1-E4 trigger for a git diff range.")
    ap.add_argument("--repo", default=".", help="Repository path")
    ap.add_argument("--base", required=True, help="Base commit/ref")
    ap.add_argument("--head", default="HEAD", help="Head commit/ref")
    ap.add_argument("--github-output", default="", help="Optional GITHUB_OUTPUT file to write run_e_checks=true|false")
    args = ap.parse_args(argv)

    ns_out = git_capture(args.repo, ["diff", "--name-status", f"{args.base}...{args.head}"])
    diff_out = git_capture(args.repo, ["diff", "-U0", f"{args.base}...{args.head}", "--", *PACKAGE_ROOTS, CORE_SOURCE_ROOT])
    should_run, reasons = evaluate_diff(ns_out.splitlines(), diff_out)

    val = "true" if should_run else "false"
    print(f"package-graph-trigger: run_e_checks={val} reasons={len(reasons)}")
    for r in reasons[:10]:
        print(f"  - {r}")

    if args.github_output:
        with open(args.github_output, "a", encoding="utf-8") as fh:
            fh.write(f"run_e_checks={val}\n")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
