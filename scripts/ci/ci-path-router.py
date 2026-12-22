#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Fail-closed docs-only CI router (#1229 Step 3).

Default: every CI part runs (`run_builds=true`, `docs_only=false`).
Exception (`docs_only=true`, `run_builds=false`): ONLY on `pull_request` when the
diff is non-empty and EVERY changed path (both old and new names for renames/deletes):
  1. is NOT under `packages/`,
  2. is a `.md` file or an image under `docs/` (`.png/.jpg/.jpeg/.gif/.svg/.webp`),
  3. is NOT named in any other tracked file (base OR head tree) by full path,
     basename, or parent directory strictly below `docs/`.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import re
import subprocess
import sys

SHA40_RE = re.compile(r"^[0-9a-f]{40}$")
IMAGE_EXTS = frozenset({".png", ".jpg", ".jpeg", ".gif", ".svg", ".webp"})


def is_candidate_doc(rel_path: str) -> bool:
    if not rel_path or rel_path.startswith("/") or ".." in rel_path.split("/"):
        return False
    if "/" not in rel_path:
        return rel_path.endswith(".md")
    if rel_path.startswith("docs/"):
        return rel_path.endswith(".md") or pathlib.PurePosixPath(rel_path).suffix in IMAGE_EXTS
    return False


def needles_for_path(rel_path: str) -> list[str]:
    p = pathlib.PurePosixPath(rel_path)
    out = [rel_path, p.name]
    parts = p.parts
    if len(parts) >= 3 and parts[0] == "docs":
        for i in range(2, len(parts)):
            out.append("/".join(parts[:i]))
    return list(dict.fromkeys(n for n in out if n))


def is_referenced_in_tree(repo: pathlib.Path, tree: str, needles: list[str], exclude: set[str]) -> bool:
    # Search all tracked files EXCEPT root *.md and docs/**/*.md prose (packages/**,
    # build.zig*, quickpack.yaml, docs/*.tsv, docs/*.json, scripts/, src/, .github/ all stay in scope).
    cmd = ["git", "-C", str(repo), "grep", "-l", "-F"]
    for n in needles:
        cmd.extend(["-e", n])
    cmd.extend([tree, "--", ".", ":(exclude,glob)*.md", ":(exclude,glob)docs/**/*.md"])
    for ex in sorted(exclude):
        cmd.append(f":(exclude,literal){ex}")
    proc = subprocess.run(cmd, capture_output=True, check=False)
    if proc.returncode == 0:
        return True
    if proc.returncode == 1:
        return False
    raise RuntimeError(f"git grep {tree} failed (rc={proc.returncode}): {proc.stderr.decode(errors='replace').strip()}")


def git_changed_files(repo: pathlib.Path, base_sha: str, head_sha: str) -> list[str]:
    if not SHA40_RE.match(base_sha) or not SHA40_RE.match(head_sha):
        raise ValueError(f"invalid 40-char git SHAs: base={base_sha!r} head={head_sha!r}")
    proc = subprocess.run(
        ["git", "-C", str(repo), "diff", "--name-only", "--no-renames", "-z", f"{base_sha}...{head_sha}"],
        capture_output=True,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"git diff failed (rc={proc.returncode}): {proc.stderr.decode(errors='replace').strip()}")
    return [raw.decode("utf-8", errors="surrogateescape") for raw in proc.stdout.split(b"\x00") if raw]


def _norm(p: str) -> str:
    s = p.strip()
    while s.startswith("./"):
        s = s[2:]
    return s


def decide(repo: pathlib.Path, event: str, changed_files: list[str], trees: list[str]) -> dict[str, object]:
    if event != "pull_request":
        docs_only, reason = False, f"event={event} always runs all builds"
    else:
        files = [_norm(p) for p in changed_files if p.strip()]
        if not files:
            docs_only, reason = False, "empty diff (fail-closed: run all builds)"
        elif any(not is_candidate_doc(p) for p in files):
            docs_only, reason = False, "non-doc path changed -> run all builds"
        else:
            needles = list(dict.fromkeys(n for p in files for n in needles_for_path(p)))
            exclude = set(files)
            if any(is_referenced_in_tree(repo, t, needles, exclude) for t in trees):
                docs_only, reason = False, "changed doc is referenced in repo -> run all builds"
            else:
                docs_only, reason = True, f"docs-only ({len(files)} unreferenced doc/image file(s))"
    return {
        "event": event,
        "docs_only": docs_only,
        "run_builds": not docs_only,
        "reason": reason,
        "outputs": {"docs_only": "true" if docs_only else "false", "run_builds": "false" if docs_only else "true"},
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Fail-closed docs-only CI router.")
    ap.add_argument("--event", required=True)
    ap.add_argument("--repo", default=".", type=pathlib.Path)
    ap.add_argument("--base", default="")
    ap.add_argument("--head", default="")
    ap.add_argument("--changed-files-stdin", action="store_true")
    ap.add_argument("--github-output", default="")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)
    try:
        changed, trees = [], ["HEAD"]
        if args.event == "pull_request":
            if args.changed_files_stdin:
                changed = [ln.strip() for ln in sys.stdin.read().splitlines() if ln.strip()]
            else:
                changed = git_changed_files(args.repo, args.base, args.head)
                trees = [args.base, args.head]
        plan = decide(args.repo, args.event, changed, trees)
    except (ValueError, RuntimeError) as exc:
        sys.stderr.write(f"ci-path-router: ERROR: {exc}\n")
        return 2
    if args.github_output:
        with pathlib.Path(args.github_output).open("a", encoding="utf-8") as fh:
            for k, v in plan["outputs"].items():  # type: ignore[union-attr]
                fh.write(f"{k}={v}\n")
    print(json.dumps(plan, sort_keys=True) if args.json else f"ci-path-router: {plan['reason']} ({plan['outputs']})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
