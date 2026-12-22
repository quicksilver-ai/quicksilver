#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Single-table fail-closed CI path router (#1229 Step 3).

Reads `scripts/ci/ci-paths.tsv` and decides which CI parts must run for an event:
  - Non-`pull_request` events (`push`, `merge_group`, etc.) ALWAYS run every part
    with `docs_only=false`.
  - For `pull_request`:
      * Every changed path is matched against all rows in `ci-paths.tsv` (union of
        matches, order-independent).
      * Any path matching ZERO rows is unknown -> fail-closed: run ALL parts.
      * An empty changed-file list -> fail-closed: run ALL parts.
      * `docs_only=true` ONLY when every changed path matched at least one row and
        the union of required parts is empty.
"""

from __future__ import annotations

import argparse
import fnmatch
import json
import pathlib
import re
import subprocess
import sys

ALL_PARTS = (
    "macos-qpk",
    "macos-cpu",
    "macos-gpu",
    "fsopen-core-linux",
    "quickpack-linux",
    "quickpack-projects-linux",
    "mg1-selftests",
)
ALL_PARTS_SET = frozenset(ALL_PARTS)

MACOS_PARTS = ("macos-qpk", "macos-cpu", "macos-gpu")

PART_TO_OUTPUT_KEY = {
    "macos-qpk": "run_macos_qpk",
    "macos-cpu": "run_macos_cpu",
    "macos-gpu": "run_macos_gpu",
    "fsopen-core-linux": "run_fsopen_core",
    "quickpack-linux": "run_qpk_linux",
    "quickpack-projects-linux": "run_qpk_projects",
    "mg1-selftests": "run_mg1",
}

# Protected infrastructure/build files that MUST always resolve to ALL_PARTS.
PROTECTED_ALL_PATHS = frozenset(
    {
        ".github/workflows/ci.yml",
        ".github/workflows/darkbloom-route.yml",
        "build.zig",
        "build.zig.zon",
        "scripts/ci/ci-paths.tsv",
        "scripts/ci/ci-path-router.py",
        "scripts/ci/test-ci-path-router.py",
        "scripts/ci/pins.tsv",
        "scripts/ci/fetch-pinned.sh",
        "scripts/ci/run-test",
        "scripts/gate-runners.tsv",
        "scripts/check-gate-runners.py",
        "scripts/check-workflow-pipefail.rb",
    }
)

SHA40_RE = re.compile(r"^[0-9a-f]{40}$")
HEADER = "pattern\tparts\treason"


def normalize_rel_path(rel_path: str) -> str:
    norm = rel_path.strip()
    while norm.startswith("./"):
        norm = norm.removeprefix("./")
    return norm


def _match_segments(pat_parts: list[str], path_parts: list[str]) -> bool:
    memo: dict[tuple[int, int], bool] = {}

    def dp(pi: int, si: int) -> bool:
        key = (pi, si)
        if key in memo:
            return memo[key]
        if pi == len(pat_parts):
            res = si == len(path_parts)
        elif pat_parts[pi] == "**":
            res = dp(pi + 1, si) or (si < len(path_parts) and dp(pi, si + 1))
        elif si < len(path_parts) and fnmatch.fnmatchcase(path_parts[si], pat_parts[pi]):
            res = dp(pi + 1, si + 1)
        else:
            res = False
        memo[key] = res
        return res

    return dp(0, 0)


def pattern_matches(pattern: str, rel_path: str) -> bool:
    norm = normalize_rel_path(rel_path)
    if not norm:
        return False
    pat_parts = [p for p in pattern.split("/") if p]
    path_parts = [p for p in norm.split("/") if p]
    if not pat_parts or not path_parts:
        return False
    return _match_segments(pat_parts, path_parts)


def load_table(table_path: pathlib.Path) -> list[tuple[str, frozenset[str], str]]:
    if table_path.is_symlink() or not table_path.is_file():
        raise ValueError(f"path table missing or not a regular file: {table_path}")

    rules: list[tuple[str, frozenset[str], str]] = []
    seen_patterns: set[str] = set()
    header_seen = False

    for line_no, raw in enumerate(table_path.read_text(encoding="utf-8").splitlines(), start=1):
        stripped = raw.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if not header_seen:
            if stripped != HEADER:
                raise ValueError(f"{table_path}:{line_no}: expected header {HEADER!r}, got {stripped!r}")
            header_seen = True
            continue
        cols = raw.split("\t")
        if len(cols) != 3:
            raise ValueError(f"{table_path}:{line_no}: expected 3 tab-separated columns, got {len(cols)}")
        pattern, parts_raw, reason = (c.strip() for c in cols)
        if not pattern:
            raise ValueError(f"{table_path}:{line_no}: empty pattern")
        if pattern.startswith("/") or ".." in pattern.split("/"):
            raise ValueError(f"{table_path}:{line_no}: unsafe pattern {pattern!r}")
        if pattern in seen_patterns:
            raise ValueError(f"{table_path}:{line_no}: duplicate pattern {pattern!r}")
        if not reason:
            raise ValueError(f"{table_path}:{line_no}: empty reason for {pattern!r}")

        tokens = [tok.strip() for tok in parts_raw.split(",") if tok.strip()]
        if not tokens:
            raise ValueError(f"{table_path}:{line_no}: empty parts for {pattern!r}")
        if len(set(tokens)) != len(tokens):
            raise ValueError(f"{table_path}:{line_no}: duplicate part in {parts_raw!r}")

        if "none" in tokens:
            if len(tokens) != 1:
                raise ValueError(f"{table_path}:{line_no}: 'none' cannot be combined with other parts ({parts_raw!r})")
            parts_set: frozenset[str] = frozenset()
        elif "all" in tokens:
            if len(tokens) != 1:
                raise ValueError(f"{table_path}:{line_no}: 'all' cannot be combined with other parts ({parts_raw!r})")
            parts_set = ALL_PARTS_SET
        else:
            bad = [t for t in tokens if t not in ALL_PARTS_SET]
            if bad:
                raise ValueError(f"{table_path}:{line_no}: unknown part(s) {bad!r} (valid: {list(ALL_PARTS)})")
            parts_set = frozenset(tokens)

        seen_patterns.add(pattern)
        rules.append((pattern, parts_set, reason))

    if not header_seen or not rules:
        raise ValueError(f"{table_path}: table has no rules")

    # Verify every protected path resolves to ALL_PARTS (never downgraded or docs-only).
    for protected in sorted(PROTECTED_ALL_PATHS):
        matched_parts, matched_any = resolve_path(protected, rules)
        if not matched_any or matched_parts != ALL_PARTS_SET:
            raise ValueError(
                f"{table_path}: protected path {protected!r} must resolve to all parts "
                f"(got matched={matched_any}, parts={sorted(matched_parts)})"
            )

    return rules


def resolve_path(
    rel_path: str,
    rules: list[tuple[str, frozenset[str], str]],
) -> tuple[frozenset[str], bool]:
    """Return `(required_parts, matched_any)` for a single path using union of all matches."""
    matched_any = False
    parts: set[str] = set()
    for pattern, rule_parts, _reason in rules:
        if pattern_matches(pattern, rel_path):
            matched_any = True
            parts.update(rule_parts)
    if not matched_any:
        return ALL_PARTS_SET, False
    return frozenset(parts), True


def route_changes(
    *,
    event: str,
    changed_files: list[str],
    rules: list[tuple[str, frozenset[str], str]],
) -> dict[str, object]:
    # Non-PR events (`push` to main, `merge_group`, etc.) ALWAYS run everything.
    if event != "pull_request":
        parts = set(ALL_PARTS)
        unknown: list[str] = []
        docs_only = False
        reason = f"event={event} always runs all parts"
    else:
        norm_files = [normalize_rel_path(f) for f in changed_files if normalize_rel_path(f)]
        if not norm_files:
            # Fail closed on empty diff.
            parts = set(ALL_PARTS)
            unknown = []
            docs_only = False
            reason = "empty changed-file list (fail-closed: run all parts)"
        else:
            parts = set()
            unknown = []
            for p in norm_files:
                path_parts, matched = resolve_path(p, rules)
                if not matched:
                    unknown.append(p)
                parts.update(path_parts)
            docs_only = (len(parts) == 0) and (len(unknown) == 0)
            if unknown:
                reason = f"{len(unknown)} unknown path(s) -> run all parts"
            elif docs_only:
                reason = f"docs-only ({len(norm_files)} file(s), no builds required)"
            else:
                reason = f"{len(norm_files)} file(s) -> {len(parts)}/{len(ALL_PARTS)} part(s)"

    outputs: dict[str, str] = {
        "docs_only": "true" if docs_only else "false",
        "run_any_macos": "true" if any(p in parts for p in MACOS_PARTS) else "false",
    }
    for part in ALL_PARTS:
        outputs[PART_TO_OUTPUT_KEY[part]] = "true" if part in parts else "false"

    return {
        "event": event,
        "docs_only": docs_only,
        "parts": sorted(parts),
        "unknown_paths": unknown,
        "reason": reason,
        "outputs": outputs,
    }


def git_changed_files(repo: pathlib.Path, base_sha: str, head_sha: str) -> list[str]:
    if not SHA40_RE.match(base_sha) or not SHA40_RE.match(head_sha):
        raise ValueError(f"invalid 40-char git SHAs: base={base_sha!r} head={head_sha!r}")
    proc = subprocess.run(
        ["git", "-C", str(repo), "diff", "--name-only", "--no-renames", "-z", f"{base_sha}...{head_sha}"],
        capture_output=True,
        check=False,
    )
    if proc.returncode != 0:
        err = proc.stderr.decode("utf-8", errors="replace").strip()
        raise RuntimeError(f"git diff {base_sha}...{head_sha} failed (rc={proc.returncode}): {err}")
    return [raw.decode("utf-8", errors="surrogateescape") for raw in proc.stdout.split(b"\x00") if raw]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Fail-closed single-table CI path router.")
    ap.add_argument("--table", required=True, type=pathlib.Path, help="Path to scripts/ci/ci-paths.tsv")
    ap.add_argument("--check-table", action="store_true", help="Validate path table only and exit")
    ap.add_argument("--event", default="pull_request", help="GitHub event_name (pull_request, push, merge_group, ...)")
    ap.add_argument("--repo", default=".", type=pathlib.Path, help="Git repository path")
    ap.add_argument("--base", default="", help="PR base 40-char SHA")
    ap.add_argument("--head", default="", help="PR head 40-char SHA")
    ap.add_argument("--changed-files-stdin", action="store_true", help="Read changed file paths from stdin")
    ap.add_argument("--github-output", default="", help="Append key=value outputs to GITHUB_OUTPUT")
    ap.add_argument("--json", action="store_true", help="Print JSON decision payload to stdout")
    args = ap.parse_args(argv)

    try:
        rules = load_table(args.table)
        if args.check_table:
            print(f"ci-path-router: table valid ({len(rules)} rules, {len(PROTECTED_ALL_PATHS)} protected paths)")
            return 0

        changed: list[str] = []
        if args.event == "pull_request":
            if args.changed_files_stdin:
                changed = [line.strip() for line in sys.stdin.read().splitlines() if line.strip()]
            else:
                changed = git_changed_files(args.repo, args.base, args.head)

        plan = route_changes(event=args.event, changed_files=changed, rules=rules)
    except (ValueError, RuntimeError) as exc:
        sys.stderr.write(f"ci-path-router: ERROR: {exc}\n")
        return 2

    if args.github_output:
        out_path = pathlib.Path(args.github_output)
        with out_path.open("a", encoding="utf-8") as fh:
            for k, v in plan["outputs"].items():  # type: ignore[union-attr]
                fh.write(f"{k}={v}\n")

    if args.json:
        print(json.dumps(plan, sort_keys=True))
    else:
        print(f"ci-path-router: {plan['reason']}")
        for k, v in plan["outputs"].items():  # type: ignore[union-attr]
            print(f"  {k}={v}")
        unknown = plan["unknown_paths"]
        if unknown:
            print("  unknown paths (fail-closed -> all):")
            for p in unknown[:20]:  # type: ignore[index]
                print(f"    - {p}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
