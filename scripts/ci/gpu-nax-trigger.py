#!/usr/bin/env python3
"""Decide and optionally post the Lane B commit status (`quicksilver/gpu-nax` / `-main`).

Fail-closed exclude filter: reads known non-GPU paths from `scripts/ci/gpu-nax-paths.txt`.
A PR skips Lane B ONLY when every changed path matches the exclude list and none touches
a Lane B trigger file; any new, unnamed, or GPU-relevant path queues Lane B.
"""

from __future__ import annotations

import argparse
import fnmatch
import json
import os
import pathlib
import re
import subprocess
import sys
import urllib.error
import urllib.request

CONTEXT_PR = "quicksilver/gpu-nax"
CONTEXT_MAIN = "quicksilver/gpu-nax-main"
CONTEXT_BATCH = "quicksilver/gpu-nax-batch"
VALID_CONTEXTS = (CONTEXT_PR, CONTEXT_MAIN, CONTEXT_BATCH)
BATCH_REF_PREFIX = "refs/heads/ci-batch/"

DESC_QUEUED = "queued for the NAX GPU lane"
DESC_SKIPPED = "skipped: no GPU-relevant paths"
DESC_FORK = "gpu-nax: fork PRs are not run on the box"

ALWAYS_QUEUE_PATHS = frozenset(
    {
        ".github/workflows/gpu-nax-trigger.yml",
        "scripts/ci/ci-path-router.py",
        "scripts/ci/gpu-nax-paths.txt",
        "scripts/ci/gpu-nax-trigger.py",
        "scripts/ci/test-gpu-nax-trigger.py",
    }
)

SHA40_RE = re.compile(r"^[0-9a-f]{40}$")
REPO_RE = re.compile(r"^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$")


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


def match_path(rel_path: str, patterns: list[str]) -> str | None:
    norm = normalize_rel_path(rel_path)
    if not norm:
        return None
    path_parts = [p for p in norm.split("/") if p]
    for pat in patterns:
        pat_parts = [p for p in pat.split("/") if p]
        if _match_segments(pat_parts, path_parts):
            return pat
    return None


def load_patterns(path: pathlib.Path) -> list[str]:
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"path filter file missing or not a regular file: {path}")
    patterns: list[str] = []
    seen: set[str] = set()
    for line_no, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line in seen:
            raise ValueError(f"{path}:{line_no}: duplicate path pattern: {line!r}")
        for protected in sorted(ALWAYS_QUEUE_PATHS):
            if match_path(protected, [line]) is not None:
                raise ValueError(
                    f"{path}:{line_no}: pattern {line!r} would exclude protected Lane B file {protected!r}"
                )
        seen.add(line)
        patterns.append(line)
    if not patterns:
        raise ValueError(f"path filter file is empty: {path}")
    return patterns


def find_triggering_paths(changed_files: list[str], exclude_patterns: list[str]) -> list[str]:
    triggering: list[str] = []
    for raw in changed_files:
        norm = normalize_rel_path(raw)
        if not norm:
            continue
        if match_path(norm, exclude_patterns) is None:
            triggering.append(norm)
    return triggering


def _api_get_json(api_url: str, path: str, token: str) -> object | None:
    if not api_url.startswith("https://") or not token:
        return None
    req = urllib.request.Request(
        f"{api_url.rstrip('/')}/{path.lstrip('/')}",
        method="GET",
        headers={
            "Accept": "application/vnd.github+json",
            "Authorization": f"Bearer {token}",
            "X-GitHub-Api-Version": "2022-11-28",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            if resp.status < 200 or resp.status >= 300:
                return None
            return json.loads(resp.read().decode("utf-8", errors="replace"))
    except (urllib.error.URLError, ValueError, OSError):
        return None


def find_verified_batch_sha_for_tree(
    head_tree: str,
    runs_payload: object,
    fetch_statuses,
) -> str | None:
    """Return matching ci-batch SHA iff a green ci-batch push run already passed `quicksilver/gpu-nax-batch` on `head_tree`."""
    if not SHA40_RE.match(head_tree) or not isinstance(runs_payload, dict):
        return None
    runs = runs_payload.get("workflow_runs")
    if not isinstance(runs, list):
        return None
    for run in runs:
        if not isinstance(run, dict):
            continue
        if run.get("event") != "push" or run.get("conclusion") != "success":
            continue
        branch = str(run.get("head_branch") or "")
        if not branch.startswith("ci-batch/"):
            continue
        hc = run.get("head_commit") or {}
        if not isinstance(hc, dict) or hc.get("tree_id") != head_tree:
            continue
        batch_sha = str(run.get("head_sha") or "")
        if not SHA40_RE.match(batch_sha):
            continue
        statuses = fetch_statuses(batch_sha)
        if not isinstance(statuses, list):
            continue
        for st in statuses:
            if isinstance(st, dict) and st.get("context") == CONTEXT_BATCH:
                if st.get("state") == "success":
                    return batch_sha
                break
    return None


def check_batch_nax_for_main_tree(*, api_url: str, repo: str, sha: str, token: str) -> str | None:
    """Fail-closed check: return verified ci-batch SHA for `sha^{tree}`, or None."""
    if not token:
        return None
    proc = subprocess.run(["git", "rev-parse", f"{sha}^{{tree}}"], capture_output=True, text=True, check=False)
    head_tree = proc.stdout.strip()
    if proc.returncode != 0 or not SHA40_RE.match(head_tree):
        return None
    runs_payload = _api_get_json(api_url, f"repos/{repo}/actions/workflows/ci.yml/runs?event=push&status=success&per_page=30", token)
    return find_verified_batch_sha_for_tree(
        head_tree,
        runs_payload,
        lambda bsha: _api_get_json(api_url, f"repos/{repo}/commits/{bsha}/statuses?per_page=100", token),
    )


def decide_status(
    *,
    event: str,
    sha: str,
    repo: str,
    head_repo: str | None,
    changed_files: list[str],
    exclude_patterns: list[str],
    context_override: str | None = None,
    ref: str = "",
    verified_batch_sha: str | None = None,
) -> tuple[str, str, str, list[str]]:
    if not SHA40_RE.match(sha):
        raise ValueError(f"invalid 40-char commit SHA: {sha!r}")
    if not REPO_RE.match(repo):
        raise ValueError(f"invalid repository name: {repo!r}")

    if event == "push":
        if ref.startswith(BATCH_REF_PREFIX):
            return CONTEXT_BATCH, "pending", DESC_QUEUED, []
        if ref == "refs/heads/main" and verified_batch_sha and SHA40_RE.match(verified_batch_sha):
            return CONTEXT_MAIN, "success", f"verified on identical tree via ci-batch {verified_batch_sha[:8]}", []
        return CONTEXT_MAIN, "pending", DESC_QUEUED, []

    if event == "workflow_dispatch":
        ctx = context_override or CONTEXT_PR
        if ctx not in VALID_CONTEXTS:
            raise ValueError(f"invalid status context: {ctx!r} (expected one of {VALID_CONTEXTS})")
        return ctx, "pending", DESC_QUEUED, []

    if event == "pull_request":
        if not head_repo or head_repo != repo:
            return CONTEXT_PR, "failure", DESC_FORK, []
        triggering = find_triggering_paths(changed_files, exclude_patterns)
        if triggering:
            return CONTEXT_PR, "pending", DESC_QUEUED, triggering
        return CONTEXT_PR, "success", DESC_SKIPPED, []

    raise ValueError(f"unsupported event: {event!r}")


def git_changed_files(base_sha: str, head_sha: str) -> list[str]:
    if not SHA40_RE.match(base_sha) or not SHA40_RE.match(head_sha):
        raise ValueError(f"invalid git diff SHAs: base={base_sha!r} head={head_sha!r}")
    proc = subprocess.run(
        ["git", "diff", "--name-only", "--no-renames", "-z", f"{base_sha}...{head_sha}"],
        capture_output=True,
        check=False,
    )
    if proc.returncode != 0:
        err = proc.stderr.decode("utf-8", errors="replace").strip()
        raise RuntimeError(f"git diff {base_sha}...{head_sha} failed (rc={proc.returncode}): {err}")
    return [raw.decode("utf-8", errors="surrogateescape") for raw in proc.stdout.split(b"\x00") if raw]


def post_commit_status(
    *,
    api_url: str,
    repo: str,
    sha: str,
    context: str,
    state: str,
    description: str,
    token: str,
    target_url: str | None = None,
) -> None:
    if not api_url.startswith("https://"):
        raise ValueError(f"refusing non-https GitHub API URL: {api_url!r}")
    url = f"{api_url.rstrip('/')}/repos/{repo}/statuses/{sha}"
    payload: dict[str, str] = {
        "state": state,
        "context": context,
        "description": description,
    }
    if target_url:
        payload["target_url"] = target_url
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=body,
        method="POST",
        headers={
            "Accept": "application/vnd.github+json",
            "Authorization": f"Bearer {token}",
            "Content-Type": "application/json",
            "X-GitHub-Api-Version": "2022-11-28",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            if resp.status < 200 or resp.status >= 300:
                raise RuntimeError(f"GitHub status API returned HTTP {resp.status}")
    except urllib.error.HTTPError as exc:
        err_body = exc.read().decode("utf-8", errors="replace")[:300]
        raise RuntimeError(f"GitHub status API failed (HTTP {exc.code}): {err_body}") from exc


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Decide and post Lane B gpu-nax commit status.")
    parser.add_argument("--event", required=True, choices=["pull_request", "push", "workflow_dispatch"])
    parser.add_argument("--sha", required=True, help="40-char commit SHA to receive status")
    parser.add_argument("--repo", required=True, help="Repository owner/name")
    parser.add_argument("--head-repo", default="", help="PR head repository owner/name")
    parser.add_argument("--base-sha", default="", help="PR base commit SHA for --git-diff")
    parser.add_argument("--paths-file", required=True, type=pathlib.Path, help="Path to gpu-nax-paths.txt")
    parser.add_argument("--context", default="", help="Context override for workflow_dispatch")
    parser.add_argument("--ref", default="", help="Git ref for push events (e.g. refs/heads/ci-batch/...)")
    parser.add_argument("--check-batch-tree", action="store_true", help="Reuse green ci-batch NAX result for identical main tree")
    parser.add_argument("--git-diff", action="store_true", help="Read changed files from git diff base...sha")
    parser.add_argument("--changed-files-stdin", action="store_true", help="Read changed files from stdin")
    parser.add_argument("--post", action="store_true", help="POST status to GitHub API using GITHUB_TOKEN")
    parser.add_argument("--api-url", default=os.environ.get("GITHUB_API_URL", "https://api.github.com"))
    parser.add_argument("--target-url", default="")
    args = parser.parse_args(argv)

    try:
        exclude_patterns = load_patterns(args.paths_file)
        changed: list[str] = []
        if args.event == "pull_request":
            if args.git_diff and args.changed_files_stdin:
                raise ValueError("cannot pass both --git-diff and --changed-files-stdin")
            if args.head_repo == args.repo:
                if args.git_diff:
                    changed = git_changed_files(args.base_sha, args.sha)
                elif args.changed_files_stdin:
                    changed = [line.strip() for line in sys.stdin.read().splitlines() if line.strip()]
                else:
                    raise ValueError("pull_request requires --git-diff or --changed-files-stdin")

        verified_batch_sha: str | None = None
        if args.event == "push" and args.ref == "refs/heads/main" and args.check_batch_tree:
            verified_batch_sha = check_batch_nax_for_main_tree(
                api_url=args.api_url,
                repo=args.repo,
                sha=args.sha,
                token=os.environ.get("GITHUB_TOKEN", ""),
            )

        context, state, description, triggering = decide_status(
            event=args.event,
            sha=args.sha,
            repo=args.repo,
            head_repo=args.head_repo or None,
            changed_files=changed,
            exclude_patterns=exclude_patterns,
            context_override=args.context or None,
            ref=args.ref,
            verified_batch_sha=verified_batch_sha,
        )
    except (ValueError, RuntimeError) as exc:
        sys.stderr.write(f"gpu-nax-trigger: {exc}\n")
        return 2

    out = {
        "context": context,
        "state": state,
        "description": description,
        "sha": args.sha,
        "triggering_count": len(triggering),
        "sample_triggering": triggering[:5],
    }
    sys.stdout.write(json.dumps(out) + "\n")
    sys.stdout.flush()

    if args.post:
        token = os.environ.get("GITHUB_TOKEN", "")
        if not token:
            sys.stderr.write("gpu-nax-trigger: GITHUB_TOKEN is required with --post\n")
            return 2
        try:
            post_commit_status(
                api_url=args.api_url,
                repo=args.repo,
                sha=args.sha,
                context=context,
                state=state,
                description=description,
                token=token,
                target_url=args.target_url or None,
            )
        except (ValueError, RuntimeError) as exc:
            sys.stderr.write(f"gpu-nax-trigger: {exc}\n")
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
