#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Gate-runner table static checker and run-time receipt verifier (#469, #1141).

Two modes:
  --check-static (default):
    Verifies scripts/gate-runners.tsv covers every gate script under scripts/
    (test-* / check-*, excluding scripts/ci/test-lib.sh), has no stale,
    duplicate, unsorted, or symlink rows, and that every ci:<workflow>:<job>
    referenced in the table exists (parsed via qsyaml-to-json), is not disabled,
    sets QS_GATE_RECEIPT_FILE in job env:, and ends with an unconditional,
    non-continue-on-error --verify-receipts step for that exact runner.

  --verify-receipts <file> --runner <ci:workflow:job> --event <event_name>:
    Pure-Python run-time check (no Zig/qsyaml required). Reads the 1-column
    receipt file written by scripts/ci/run-test and fails if any gate script
    expected for <runner> on <event_name> did not run and pass.
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import re
import shlex
import subprocess
import sys

REPO_ROOT_DEFAULT = pathlib.Path(__file__).resolve().parent.parent
EXPECTED_HEADER = "script\trunners\twhen\towner\treason"
NON_GATE_LIBRARIES = frozenset({"scripts/ci/test-lib.sh"})
VALID_WHEN = frozenset({"always", "push", "pull_request"})
EXPR_WRAP_RE = re.compile(r"^\$\{\{(.*)\}\}$", re.S)

QSYAML_SOURCES = (
    "packages/qsyaml/src/qsyaml.zig",
    "packages/qsyaml/src/json_cli.zig",
    "packages/qsyaml/build.zig",
)


def resolve_qsyaml_bin(repo_root: pathlib.Path, explicit_bin: str | None) -> pathlib.Path:
    if explicit_bin:
        p = pathlib.Path(explicit_bin)
        if not (p.is_file() and os.access(p, os.X_OK)):
            raise RuntimeError(f"qsyaml-to-json binary missing or not executable: {explicit_bin}")
        return p

    default_bin = repo_root / "zig-out" / "bin" / "qsyaml-to-json"
    fresh = default_bin.is_file() and os.access(default_bin, os.X_OK)
    if fresh:
        bin_mtime = default_bin.stat().st_mtime
        for rel in QSYAML_SOURCES:
            src = repo_root / rel
            if src.exists() and src.stat().st_mtime > bin_mtime:
                fresh = False
                break
    if fresh:
        return default_bin

    try:
        res = subprocess.run(
            ["zig", "build", "qsyaml-to-json", "-Dprecompile-metal=false"],
            cwd=repo_root,
            capture_output=True,
            text=True,
        )
    except OSError as exc:
        raise RuntimeError(f"cannot build qsyaml-to-json: {exc}") from exc
    if res.returncode != 0 or not (default_bin.is_file() and os.access(default_bin, os.X_OK)):
        detail = res.stderr.strip() or f"zig build qsyaml-to-json exited {res.returncode}"
        raise RuntimeError(f"cannot build qsyaml-to-json: {detail}")
    return default_bin


def parse_workflow_yaml(qsyaml_bin: pathlib.Path, wf_path: pathlib.Path) -> dict:
    res = subprocess.run(
        [str(qsyaml_bin)],
        input=wf_path.read_text(encoding="utf-8"),
        capture_output=True,
        text=True,
    )
    if res.returncode != 0:
        detail = res.stderr.strip() or f"qsyaml-to-json exited {res.returncode}"
        raise RuntimeError(f"{wf_path}: {detail}")
    doc = json.loads(res.stdout)
    if not isinstance(doc, dict):
        raise RuntimeError(f"{wf_path}: workflow root must be a mapping")
    return doc


def unwrap_expr(val: str) -> str:
    s = val.strip()
    m = EXPR_WRAP_RE.match(s)
    if m:
        s = m.group(1).strip()
    return s


def is_disabled_by_if(val: object) -> bool:
    if val is None:
        return False
    if isinstance(val, bool):
        return not val
    if isinstance(val, (int, float)):
        return val == 0
    if isinstance(val, str):
        return unwrap_expr(val).lower() in ("false", "0", "!true", "''", '""')
    return False


def is_continue_on_error(val: object) -> bool:
    if val is None:
        return False
    if isinstance(val, bool):
        return val
    if isinstance(val, str):
        return unwrap_expr(val).lower() != "false"
    return True


def discover_gate_scripts(repo_root: pathlib.Path) -> list[str]:
    scripts_dir = repo_root / "scripts"
    found: list[str] = []
    if not scripts_dir.is_dir():
        return found
    for path in scripts_dir.rglob("*"):
        if "__pycache__" in path.parts:
            continue
        if not (path.is_file() or path.is_symlink()):
            continue
        if path.suffix in (".pyc", ".pyo"):
            continue
        name = path.name
        if not (name.startswith("test-") or name.startswith("check-")):
            continue
        rel = path.relative_to(repo_root).as_posix()
        if rel in NON_GATE_LIBRARIES:
            continue
        found.append(rel)
    return sorted(found)


def parse_table(table_path: pathlib.Path, errs: list[str]) -> list[tuple[int, str, str, str, str, str]]:
    if not table_path.is_file():
        errs.append(f"{table_path}: missing gate-runners table")
        return []
    rows: list[tuple[int, str, str, str, str, str]] = []
    header_seen = False
    for line_no, raw in enumerate(table_path.read_text(encoding="utf-8").splitlines(), 1):
        stripped = raw.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if not header_seen:
            header_seen = True
            if raw != EXPECTED_HEADER:
                errs.append(f"{table_path}:{line_no}: expected header {EXPECTED_HEADER!r}, got {raw!r}")
            continue
        cols = raw.split("\t")
        if len(cols) != 5 or any(not c.strip() for c in cols):
            errs.append(f"{table_path}:{line_no}: expected 5 non-empty tab-separated columns: {raw!r}")
            continue
        rows.append((line_no, cols[0], cols[1], cols[2], cols[3], cols[4]))
    if not header_seen:
        errs.append(f"{table_path}: empty table (missing header)")
    return rows


def check_verifier_step_cmd(
    step: object,
    runner: str,
    expected_receipt_arg: str,
    ctx: str,
    errs: list[str],
    *,
    require_unconditional: bool,
) -> bool:
    if not isinstance(step, dict):
        if require_unconditional:
            errs.append(f"{ctx}: verifier step must be a mapping")
        return False
    run_val = step.get("run")
    if not isinstance(run_val, str):
        if require_unconditional:
            errs.append(f"{ctx}: final step must be a run: step invoking check-gate-runners.py --verify-receipts")
        return False

    lines = [ln.strip() for ln in run_val.splitlines() if ln.strip() and not ln.strip().startswith("#")]
    if len(lines) != 1:
        if require_unconditional:
            errs.append(f"{ctx}: final receipt-verification step must contain exactly one command line")
        return False

    try:
        tokens = shlex.split(lines[0])
    except ValueError as exc:
        if require_unconditional:
            errs.append(f"{ctx}: final receipt-verification command failed to parse: {exc}")
        return False

    expected = [
        "python3",
        "scripts/check-gate-runners.py",
        "--verify-receipts",
        expected_receipt_arg,
        "--runner",
        runner,
        "--event",
        "${{ github.event_name }}",
    ]
    if tokens != expected:
        if require_unconditional:
            errs.append(
                f"{ctx}: final step command must be exact "
                f"`python3 scripts/check-gate-runners.py --verify-receipts \"{expected_receipt_arg}\" "
                f"--runner {runner} --event \"${{{{ github.event_name }}}}\"`, got {lines[0]!r}"
            )
        return False

    if require_unconditional and "if" in step:
        errs.append(f"{ctx}: final receipt-verification step must be unconditional (no if:)")
    elif is_disabled_by_if(step.get("if")):
        errs.append(f"{ctx}: receipt-verification step is disabled by constant-false if:")
    if is_continue_on_error(step.get("continue-on-error")):
        errs.append(f"{ctx}: receipt-verification step must not set continue-on-error")
    return True


def check_final_verifier_step(step: object, runner: str, ctx: str, errs: list[str]) -> None:
    check_verifier_step_cmd(step, runner, "$QS_GATE_RECEIPT_FILE", ctx, errs, require_unconditional=True)


def check_static(
    repo_root: pathlib.Path,
    table_path: pathlib.Path,
    qsyaml_bin: pathlib.Path,
) -> tuple[list[str], int]:
    errs: list[str] = []
    rows = parse_table(table_path, errs)
    by_script: dict[str, tuple[int, list[str], str, str, str]] = {}
    prev_script: str | None = None
    ci_runners: set[str] = set()

    for line_no, script, runners_raw, when, owner, reason in rows:
        ctx = f"{table_path}:{line_no} ({script})"
        if script in by_script:
            errs.append(f"{ctx}: duplicate row for {script!r}")
            continue
        if prev_script is not None and script < prev_script:
            errs.append(f"{ctx}: table must be sorted by script ({script!r} after {prev_script!r})")
        prev_script = script

        full = repo_root / script
        if full.is_symlink():
            errs.append(f"{ctx}: {script!r} must not be a symlink")
        elif not full.is_file():
            errs.append(f"{ctx}: stale row, script does not exist: {script!r}")

        if runners_raw in ("manual", "box-queue"):
            if when != "-":
                errs.append(f"{ctx}: {runners_raw} row must set when to '-', got {when!r}")
            if reason == "-":
                errs.append(f"{ctx}: {runners_raw} row must provide a non-empty reason (not '-')")
            by_script[script] = (line_no, [runners_raw], when, owner, reason)
            continue

        runner_list = [r.strip() for r in runners_raw.split(",")]
        if not runner_list or any(not r for r in runner_list):
            errs.append(f"{ctx}: invalid runners list {runners_raw!r}")
            by_script[script] = (line_no, [], when, owner, reason)
            continue
        if len(set(runner_list)) != len(runner_list):
            errs.append(f"{ctx}: duplicate runner in {runners_raw!r}")

        for r in runner_list:
            parts = r.split(":")
            if len(parts) not in (3, 4) or parts[0] != "ci" or any(not p for p in parts[1:]):
                errs.append(
                    f"{ctx}: malformed runner {r!r} "
                    "(expected ci:<workflow>:<job>[:<group>], box-queue, or manual)"
                )
            else:
                ci_runners.add(r)

        if when not in VALID_WHEN:
            errs.append(f"{ctx}: ci row must set when to one of {sorted(VALID_WHEN)}, got {when!r}")
        if reason != "-":
            errs.append(f"{ctx}: ci row must set reason to '-', got {reason!r}")

        by_script[script] = (line_no, runner_list, when, owner, reason)

    for script in discover_gate_scripts(repo_root):
        if script not in by_script:
            errs.append(f"{table_path}: unlisted gate script {script!r} (add a row to scripts/gate-runners.tsv)")

    wf_cache: dict[str, dict | None] = {}
    for runner in sorted(ci_runners):
        parts = runner.split(":")
        wf_name = parts[1]
        job_id = parts[2]
        group_id = parts[3] if len(parts) == 4 else None
        ctx = f"{runner} (.github/workflows/{wf_name})"
        if wf_name not in wf_cache:
            wf_path = repo_root / ".github" / "workflows" / wf_name
            if not wf_path.is_file() or wf_path.is_symlink():
                errs.append(f"{ctx}: workflow file not found")
                wf_cache[wf_name] = None
            else:
                try:
                    wf_cache[wf_name] = parse_workflow_yaml(qsyaml_bin, wf_path)
                except RuntimeError as exc:
                    errs.append(f"{ctx}: {exc}")
                    wf_cache[wf_name] = None
        doc = wf_cache[wf_name]
        if doc is None:
            continue
        jobs = doc.get("jobs")
        if not isinstance(jobs, dict) or job_id not in jobs or not isinstance(jobs[job_id], dict):
            errs.append(f"{ctx}: job {job_id!r} not found")
            continue
        job = jobs[job_id]
        if is_disabled_by_if(job.get("if")):
            errs.append(f"{ctx}: job {job_id!r} is disabled by constant-false if:")
        if is_continue_on_error(job.get("continue-on-error")):
            errs.append(f"{ctx}: job {job_id!r} must not set continue-on-error")

        job_env = job.get("env")
        receipt_env = job_env.get("QS_GATE_RECEIPT_FILE") if isinstance(job_env, dict) else None
        if not isinstance(receipt_env, str) or not receipt_env.strip():
            errs.append(f"{ctx}: job {job_id!r} must set non-empty env.QS_GATE_RECEIPT_FILE")
        elif "runner." in receipt_env:
            errs.append(
                f"{ctx}: job {job_id!r} env.QS_GATE_RECEIPT_FILE must not reference runner.* context "
                "(unavailable in jobs.<id>.env)"
            )

        steps = job.get("steps")
        if not isinstance(steps, list) or not steps:
            errs.append(f"{ctx}: job {job_id!r} has no steps")
            continue
        if group_id is None:
            check_final_verifier_step(steps[-1], runner, ctx, errs)
        else:
            expected_file = f"${{QS_GATE_RECEIPT_FILE}}.{group_id}"
            matched = False
            for step in steps:
                if check_verifier_step_cmd(step, runner, expected_file, ctx, errs, require_unconditional=False):
                    matched = True
                    break
            if not matched:
                errs.append(
                    f"{ctx}: job {job_id!r} missing verifier step invoking "
                    f"`python3 scripts/check-gate-runners.py --verify-receipts \"{expected_file}\" "
                    f"--runner {runner} --event \"${{{{ github.event_name }}}}\"`"
                )

    return errs, len(by_script)


def event_matches(when: str, event_name: str) -> bool:
    if when == "always":
        return True
    if when == "push":
        return event_name == "push"
    if when == "pull_request":
        return event_name in ("pull_request", "pull_request_target")
    return False


def verify_receipts(
    table_path: pathlib.Path,
    receipt_path: pathlib.Path,
    runner: str,
    event_name: str,
) -> tuple[list[str], int]:
    errs: list[str] = []
    rows = parse_table(table_path, errs)
    if errs:
        return errs, 0

    expected: list[str] = []
    runner_known = False
    for _line_no, script, runners_raw, when, _owner, _reason in rows:
        if runners_raw in ("manual", "box-queue"):
            continue
        runner_list = [r.strip() for r in runners_raw.split(",")]
        if runner in runner_list:
            runner_known = True
            if event_matches(when, event_name):
                expected.append(script)

    if not runner_known:
        return [f"unknown runner {runner!r}: no rows in {table_path}"], 0
    if not expected:
        return [f"no expected gate scripts for runner {runner!r} on event {event_name!r}"], 0

    if not receipt_path.is_file():
        return [f"receipt file missing: {receipt_path} ({len(expected)} expected gate(s) did not run)"], 0

    recorded = {
        line.strip()
        for line in receipt_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    }
    missing = [s for s in expected if s not in recorded]
    for script in missing:
        errs.append(f"missing receipt for {script!r} (runner={runner}, event={event_name})")
    return errs, len(expected)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Gate-runner table checker and receipt verifier.")
    parser.add_argument("--repo-root", default=str(REPO_ROOT_DEFAULT))
    parser.add_argument("--table", default=None)
    parser.add_argument("--qsyaml-bin", default=None)
    parser.add_argument("--check-static", action="store_true", help="Run static table/workflow check (default).")
    parser.add_argument("--verify-receipts", default=None, metavar="RECEIPT_FILE", help="Verify runtime receipts.")
    parser.add_argument("--runner", default=None, help="Runner ID (ci:<workflow>:<job>) for --verify-receipts.")
    parser.add_argument("--event", default=None, help="GitHub event_name for --verify-receipts.")
    args = parser.parse_args(argv)

    repo_root = pathlib.Path(args.repo_root).resolve()
    table_path = pathlib.Path(args.table).resolve() if args.table else (repo_root / "scripts" / "gate-runners.tsv")

    if args.verify_receipts is not None:
        if not args.runner or not args.event:
            print("FAIL: --verify-receipts requires --runner and --event", file=sys.stderr)
            return 2
        errs, count = verify_receipts(table_path, pathlib.Path(args.verify_receipts), args.runner, args.event)
        if errs:
            for e in errs:
                print(f"FAIL: {e}", file=sys.stderr)
            return 1
        print(f"gate-runners verify ({args.runner}, event={args.event}): {count}/{count} gate script(s) verified")
        return 0

    try:
        qsyaml_bin = resolve_qsyaml_bin(repo_root, args.qsyaml_bin)
    except RuntimeError as exc:
        print(f"FAIL: {exc}", file=sys.stderr)
        return 1

    errs, count = check_static(repo_root, table_path, qsyaml_bin)
    if errs:
        for e in errs:
            print(f"FAIL: {e}", file=sys.stderr)
        return 1

    print(f"gate-runners static check: {count} gate script(s) verified")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
