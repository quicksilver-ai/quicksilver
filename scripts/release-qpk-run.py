#!/usr/bin/env python3
# Copyright 2026 Quicksilver AI
# SPDX-License-Identifier: Apache-2.0
"""Prepare a release: run release-qpk.yml on the newest commit of main until a run is green. It publishes nothing.

usage: scripts/release-qpk-run.py

Sometimes GitHub has no Mac for a job and ends it as cancelled. Only then this starts a new run. A test that failed
stops it. While a run of the commit is under way, it waits for that one instead of starting another. The last line is
the command for scripts/publish-qpk-release.sh. Needs `gh` with write access to the repository.
"""
import json
import subprocess
import sys
import time

REPO = "quicksilver-ai/quicksilver"
WORKFLOW = "release-qpk.yml"
MAX_RUNS = 6


def gh(*args):
    done = subprocess.run(("gh", *args), capture_output=True, text=True)
    if done.returncode:
        raise RuntimeError(f"gh {' '.join(args[:2])}: {done.stderr.strip()[:300]}")
    return done.stdout


def ask(path, tries=5):
    """A read. A network error must not end a wait of half an hour."""
    for n in range(tries):
        try:
            return json.loads(gh("api", f"repos/{REPO}/{path}"))
        except (RuntimeError, ValueError):
            if n == tries - 1:
                raise
            time.sleep(15)


def without_mac(jobs):
    """The jobs that GitHub ended before any runner took them."""
    return [j["name"] for j in jobs if j["conclusion"] == "cancelled" and not j["runner_name"]]


def decide(run, jobs):
    """What the newest run of the commit asks for: start, wait, done, or the reason to stop."""
    if run is None:
        return "start"
    if run["status"] != "completed":
        return "wait"
    if run["conclusion"] == "success":
        return "done"
    failed = [j["name"] for j in jobs if j["conclusion"] not in ("success", "skipped", "cancelled")]
    # `qualify` fails whenever another job is not green, so on its own it says nothing about a test.
    failed = [name for name in failed if name != "qualify"]
    if failed or not without_mac(jobs):
        return f"stop: {', '.join(failed) or run['conclusion']}"
    return "start"


def newest(commit):
    runs = ask(f"actions/workflows/{WORKFLOW}/runs?event=workflow_dispatch&branch=main&head_sha={commit}&per_page=100")["workflow_runs"]
    return max(runs, key=lambda r: r["id"], default=None)


def jobs_of(run):
    return ask(f"actions/runs/{run['id']}/jobs?per_page=100")["jobs"]


def main():
    commit = ask("git/ref/heads/main")["object"]["sha"]
    print(f"release-qpk-run: commit {commit}", flush=True)
    started = 0
    while True:
        if ask("git/ref/heads/main")["object"]["sha"] != commit:
            sys.exit(f"release-qpk-run: main is no longer at {commit}")
        run = newest(commit)
        jobs = jobs_of(run) if run else []
        step = decide(run, jobs)
        if step == "done":
            print(f"release-qpk-run: green: {run['html_url']}")
            print(f"scripts/publish-qpk-release.sh --run {run['id']} --tag <tag> --sign-key <file>")
            return
        if step.startswith("stop"):
            sys.exit(f"release-qpk-run: {step}\n{run['html_url']}")
        if step == "wait":
            time.sleep(30)
            continue
        if run:
            print(f"release-qpk-run: run {run['id']} got no Mac for: {', '.join(without_mac(jobs))}", flush=True)
        if started == MAX_RUNS:
            sys.exit(f"release-qpk-run: {MAX_RUNS} runs without a Mac")
        gh("workflow", "run", WORKFLOW, "-R", REPO, "--ref", "main", "-f", "dry_run=true")
        started += 1
        old = run["id"] if run else 0
        for _ in range(20):
            time.sleep(6)
            run = newest(commit)
            if run and run["id"] > old:
                break
        else:
            sys.exit("release-qpk-run: the new run does not appear")
        print(f"release-qpk-run: started {run['html_url']}", flush=True)


if __name__ == "__main__":
    main()
