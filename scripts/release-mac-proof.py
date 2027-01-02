#!/usr/bin/env python3
# Copyright 2026 Quicksilver AI
# SPDX-License-Identifier: Apache-2.0
"""Do the full Mac tests of a merged pull request already cover this release commit?

usage: scripts/release-mac-proof.py <commit>

Before a merge into main, the maintainers' own Macs run every Mac step of ci.yml on the head of the pull request. Only
when all of them have passed, the commit status quicksilver/mac-tests becomes a success. If the merge commit has the
same tree as that head, the same files were tested, and release-qpk.yml need not repeat the suites in SUITES on a Mac.

Exit 0 prints the proof. Everything else exits 1 and names what is wrong; release-qpk.yml then runs the suites itself.
This covers source suites of Quickpack only: no GPU or kernel suite, and no test of the packed files.
"""
import json
import re
import subprocess
import sys

REPO = "quicksilver-ai/quicksilver"
CONTEXT = "quicksilver/mac-tests"
# Everybody with write access can post a status, so only one from the maintainer's account counts.
CREATOR = "davidtai"
SUITES = ("zig build quickpack-test", "zig build quickdevice-test", "scripts/check-qpk-recovery.sh", "scripts/test-qpk-projects.sh",
          "scripts/test-qpk-other-repository.py")
# The job `source` runs this one too, but the Mac tests do not have it. It checks the licenses and the source of each
# package, which are the same on every host. It also builds them; on the Mac the last suite above does that.
LINUX_SUITES = ("scripts/test-qpk-own-archives.sh",)


class Refused(Exception):
    pass


def run(*cmd):
    try:
        done = subprocess.run(cmd, capture_output=True, text=True)
    except OSError as error:
        raise Refused(f"cannot run {cmd[0]}: {error}") from error
    if done.returncode:
        raise Refused(f"{' '.join(cmd[:3])} failed: {done.stderr.strip()[:300]}")
    return done.stdout.strip()


def prove(commit):
    merge, *parents = run("git", "rev-list", "--parents", "--max-count=1", commit).split()
    if len(parents) != 2:
        raise Refused(f"{merge} has {len(parents)} parent(s), not the two of a merged pull request")
    head = parents[1]
    merge_tree, head_tree = (run("git", "rev-parse", "--verify", f"{c}^{{tree}}") for c in (merge, head))
    if merge_tree != head_tree:
        raise Refused(f"the merge {merge} has the tree {merge_tree}, but the tested head {head} has {head_tree}")
    # The newest status comes first, and only the newest one of a context counts.
    statuses = json.loads(run("gh", "api", f"repos/{REPO}/commits/{head}/statuses?per_page=100"))
    status = next((s for s in statuses if s["context"] == CONTEXT), None)
    if status is None:
        raise Refused(f"{head} has no status {CONTEXT}")
    creator = (status["creator"] or {}).get("login")
    if creator != CREATOR:
        raise Refused(f"{CONTEXT} on {head} is from {creator}, not from {CREATOR}")
    if status["state"] != "success":
        raise Refused(f"{CONTEXT} on {head} is {status['state']}, not success")
    # A pull request that changes only documentation gets the same status without a Mac test, with another text.
    counts = re.fullmatch(r"([1-9][0-9]*) of ([1-9][0-9]*) Mac steps passed", status["description"] or "")
    if not counts or counts[1] != counts[2]:
        raise Refused(f"{CONTEXT} on {head} does not report a full Mac test: {status['description']!r}")
    return "\n".join([
        "Not repeated on the Mac, because the same files passed there before the merge:",
        *(f"- `{suite}`" for suite in SUITES),
        "",
        "Run only on the two Linux hosts:",
        *(f"- `{suite}`" for suite in LINUX_SUITES),
        "",
        f"- merge commit {merge}, tree {merge_tree}",
        f"- tested head {head}, tree {head_tree}",
        f"- status {CONTEXT} by {creator}: {status['description']} ({status['url']})",
    ])


def main(argv):
    if len(argv) != 1 or not re.fullmatch(r"[0-9a-f]{40}", argv[0]):
        sys.exit(__doc__)
    try:
        print(prove(argv[0]))
    except (Refused, KeyError, TypeError, ValueError) as error:
        sys.exit(f"release-mac-proof: no proof: {error}")


if __name__ == "__main__":
    main(sys.argv[1:])
