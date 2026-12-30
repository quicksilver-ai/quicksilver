#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Fail-closed runner & comparator for MLX 0.33.0 and oMLX compatibility test suites (#1484 item 1).

Runs once for each merge batch on a Mac with a GPU, against Quicksilver's `mlx` Python package, and compares failing tests strictly against committed expected-failure lists:
  - Any failing test NOT in expected-failures (after excluding named skip list) -> FAIL.
  - Any test in expected-failures or on the skip list that fails with another error than the listed one -> FAIL.
  - Any test in expected-failures that now PASSES -> FAIL ("delete its line").
  - Missing pytest summary, worker crash, or timeout -> FAIL (fail-closed).

Usage:
  check-compat-suites.py --check-static
  check-compat-suites.py --suite mlx --python <py> --tests-dir <dir> [--out-dir <dir>]
  check-compat-suites.py --suite omlx --python <py> --omlx-dir <dir> [--out-dir <dir>]
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import re
import subprocess
import sys
import tempfile
import time
from typing import NamedTuple

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
SUITES_DIR = REPO_ROOT / "scripts" / "abi" / "compat-suites"

SKIP_HEADER = ["test_id", "failure", "reason"]
EXPECTED_HEADER = ["test_id", "issue", "failure", "reason"]
ISSUE_RE = re.compile(r"^#[1-9][0-9]*$")
# pytest adds this line for a test whose subtests failed; each subtest has its own line.
SUBTESTS_RE = re.compile(r"^contains \d+ failed subtests?$")
ANY_FAILURE = "*"
# Between two texts in `failure`: the error contains one of them.
EITHER = " || "


class Expected(NamedTuple):
    issue: str
    # Text (or one of the texts, see EITHER) that the error of every failure of this test (and of its subtests) contains; "*" for any.
    failure: str
    reason: str


class Skip(NamedTuple):
    # As in Expected, but never "*": a listed test with a wrong value must be red.
    failure: str
    reason: str


# Matches pytest -rfE / -vv summary lines for FAILED, ERROR, and subtests SUBFAILED(...).
PYTEST_SUMMARY_RE = re.compile(r"\b\d+\s+(?:passed|failed|error|errors|skipped|xfailed)\b.*\bin\s+\d+(?:\.\d+)?s\b")
WORKER_CRASH_RE = re.compile(r"worker\s+'[^']+'\s+crashed\s+while\s+running\s+'([^']+)'")


def _extract_failure_node_id(line: str, suite: str) -> str | None:
    """Extract a pytest node id or module path from FAILED / ERROR / SUBFAILED(...) lines."""
    is_error = False
    if line.startswith("ERROR collecting "):
        tok = line[len("ERROR collecting ") :].strip().split()[0] if line[len("ERROR collecting ") :].strip() else ""
        if suite == "mlx" and tok.startswith("test_") and tok.endswith(".py"):
            return tok
        if suite == "omlx" and tok.startswith("tests/") and tok.endswith(".py"):
            return tok
        return None
    if line.startswith("ERROR "):
        is_error = True
        rest = line.split(None, 1)[1].lstrip()
    elif line.startswith(("FAILED ", "SUBFAILED ")):
        rest = line.split(None, 1)[1].lstrip()
    elif line.startswith("SUBFAILED("):
        depth = 0
        quote: str | None = None
        escaped = False
        close_idx = -1
        for i in range(len("SUBFAILED"), len(line)):
            ch = line[i]
            if quote is not None:
                if escaped:
                    escaped = False
                elif ch == "\\":
                    escaped = True
                elif ch == quote:
                    quote = None
            else:
                if ch in ("'", '"'):
                    quote = ch
                elif ch == "(":
                    depth += 1
                elif ch == ")":
                    depth -= 1
                    if depth == 0:
                        close_idx = i
                        break
        if close_idx < 0:
            return None
        rest = line[close_idx + 1 :].lstrip()
    else:
        return None

    tid = rest.split(" - ", 1)[0].strip()
    if suite == "mlx":
        tid = tid.split()[0] if tid else ""
        if tid.startswith("test_") and (".py::" in tid or (is_error and tid.endswith(".py"))):
            return tid
        return None
    if tid.startswith("tests/") and ("::" in tid or (is_error and tid.endswith(".py"))):
        return tid
    return None


def _load_tsv(path: pathlib.Path, expected_header: list[str], *, check_issue: bool = False) -> dict[str, list[str]]:
    """Validate and parse a compat-suite TSV (regular file, LF, trailing newline, sorted, unique) into {test_id: other columns}."""
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"{path}: must be a regular file, not a symlink or missing")
    raw = path.read_bytes()
    if b"\r" in raw or not raw.endswith(b"\n") or b"\n\n" in raw:
        raise ValueError(f"{path}: must use LF line endings, end with a newline, and contain no blank lines")
    lines = [ln for ln in raw.decode("utf-8").split("\n")[:-1] if not ln.startswith("#")]
    if not lines or lines[0].split("\t") != expected_header:
        raise ValueError(f"{path}: header must be {chr(9).join(expected_header)!r}")
    out: dict[str, list[str]] = {}
    prev_key: str | None = None
    for idx, line in enumerate(lines[1:], start=2):
        cols = line.split("\t")
        if len(cols) != len(expected_header) or not all(cols):
            raise ValueError(f"{path}:{idx}: expected {len(expected_header)} non-empty tab-separated columns: {line!r}")
        tid = cols[0]
        if any(c != c.strip() for c in cols):
            raise ValueError(f"{path}:{idx}: leading/trailing whitespace forbidden: {line!r}")
        if "::" not in tid:
            raise ValueError(f"{path}:{idx}: test_id must be a pytest node id containing '::': {tid!r}")
        if tid in out:
            raise ValueError(f"{path}:{idx}: duplicate test_id: {tid!r}")
        if prev_key is not None and tid < prev_key:
            raise ValueError(f"{path}:{idx}: entries must be sorted lexicographically ({tid!r} < {prev_key!r})")
        if check_issue and not ISSUE_RE.match(cols[1]):
            raise ValueError(f"{path}:{idx}: issue must match #N, got {cols[1]!r}")
        out[tid] = cols[1:]
        prev_key = tid
    return out


def load_suite_lists(suite: str, suites_dir: pathlib.Path = SUITES_DIR) -> tuple[dict[str, Skip], dict[str, Expected]]:
    """Load and cross-check (<suite>-skip.tsv, <suite>-expected-failures.tsv)."""
    if suite not in ("mlx", "omlx"):
        raise ValueError(f"unknown suite {suite!r} (expected 'mlx' or 'omlx')")
    skips = {t: Skip(*c) for t, c in _load_tsv(suites_dir / f"{suite}-skip.tsv", SKIP_HEADER).items()}
    unnamed = [t for t, s in skips.items() if s.failure == ANY_FAILURE]
    if unnamed:
        raise ValueError(f"{suite}: a skip row must name its error, not {ANY_FAILURE!r}: {unnamed[:10]}")
    listed = _load_tsv(suites_dir / f"{suite}-expected-failures.tsv", EXPECTED_HEADER, check_issue=True)
    expected = {t: Expected(*c) for t, c in listed.items()}
    for tid, row in [*skips.items(), *expected.items()]:
        if not all(text.strip() for text in row.failure.split(EITHER)):
            raise ValueError(f"{suite}: an empty text between {EITHER!r} matches every error: {tid}")
    overlap = sorted(set(skips) & set(expected))
    if overlap:
        raise ValueError(f"{suite}: test_id(s) appear in both skip and expected-failures: {overlap[:10]}")
    return skips, expected


def parse_pytest_failures(output_text: str, suite: str) -> tuple[dict[str, set[str]], bool, list[str]]:
    """Extract {failing test id: its error texts} (FAILED, ERROR, SUBFAILED), summary presence, and crashed worker tests."""
    failures: dict[str, set[str]] = {}
    crashed: list[str] = []
    has_summary = False
    for raw_line in output_text.splitlines():
        line = raw_line.strip()
        tid = _extract_failure_node_id(line, suite)
        if tid is not None:
            # The error follows the id. A subtest's label can hold " - " too, so look behind the id.
            error = line.split(tid, 1)[1].partition(" - ")[2].strip()
            texts = failures.setdefault(tid, set())
            if not SUBTESTS_RE.match(error):
                texts.add(error)
        mc = WORKER_CRASH_RE.search(line)
        if mc:
            crashed.append(mc.group(1))
            failures.setdefault(mc.group(1), set()).add("worker crashed")
        if PYTEST_SUMMARY_RE.search(line):
            has_summary = True
    return failures, has_summary, sorted(set(crashed))


def compare_suite_results(
    actual_failures: dict[str, set[str]],
    expected_failures: dict[str, Expected],
    skips: dict[str, Skip],
    *,
    missing_summary: list[str] | None = None,
    timed_out: list[str] | None = None,
    bad_exit_codes: list[str] | None = None,
    crashed: list[str] | None = None,
) -> tuple[bool, list[str]]:
    """Strict exact-set comparison against expected failures after excluding named skips.
    Returns (passed, report_lines). Fail-closed on any unexpected failure, any expected failure or skipped
    test with another error than the listed one, any expected failure that now passes, any missing
    pytest summary, any timeout, or any pytest exit code outside {0, 1}."""
    missing_summary = list(missing_summary or [])
    timed_out = list(timed_out or [])
    bad_exit_codes = list(bad_exit_codes or [])
    crashed = list(crashed or [])

    filtered_actual = {t for t in actual_failures if t not in skips}
    expected_set = set(expected_failures)
    unexpected = sorted(filtered_actual - expected_set)
    now_passing = sorted(expected_set - filtered_actual)
    matched = sorted(filtered_actual & expected_set)
    listed = {t: row.failure for rows in (expected_failures, skips) for t, row in rows.items()}
    other_error = [
        (t, e)
        for t in sorted(actual_failures.keys() & listed.keys())
        for e in sorted(actual_failures[t] or {""})
        if listed[t] != ANY_FAILURE and not any(text in e for text in listed[t].split(EITHER))
    ]

    lines: list[str] = []
    lines.append(
        f"compat-suite summary: {len(matched)} expected failures matched; "
        f"{len(unexpected)} unexpected failures; {len(other_error)} other errors; {len(now_passing)} now passing; "
        f"{len(actual_failures.keys() & skips.keys())} of {len(skips)} tests on the skip list failed"
    )
    if missing_summary:
        lines.append(f"ERROR: pytest printed no summary line (fail-closed) in {len(missing_summary)} run(s): {missing_summary[:10]}")
    if timed_out:
        lines.append(f"ERROR: timed out in {len(timed_out)} run(s): {timed_out[:10]}")
    if bad_exit_codes:
        lines.append(f"ERROR: pytest exited outside {{0, 1}} (fail-closed) in {len(bad_exit_codes)} run(s): {bad_exit_codes[:10]}")
    if crashed:
        lines.append(f"NOTE: crashed worker test(s) captured ({len(crashed)}): {crashed[:10]}")
    for tid in unexpected:
        lines.append(f"UNEXPECTED FAILURE (not in expected-failures): {tid}")
    for tid, error in other_error:
        lines.append(f"ANOTHER ERROR than the listed {listed[tid]!r}: {tid}: {error[:300]}")
    for tid in now_passing:
        lines.append(f"NOW PASSING (delete its line from expected-failures, {expected_failures[tid].issue}): {tid}")

    ok = not (missing_summary or timed_out or bad_exit_codes or unexpected or other_error or now_passing)
    return ok, lines


def _write_failures(out_dir: pathlib.Path, failures: dict[str, set[str]], skips: dict[str, Skip]) -> None:
    """Write failures.txt (failing tests that are not skipped) and skip-failures.json ({skipped test that failed: its errors})."""
    (out_dir / "failures.txt").write_text("".join(f"{t}\n" for t in sorted(failures.keys() - skips.keys())), encoding="utf-8")
    skipped = {t: sorted(failures[t]) for t in sorted(failures.keys() & skips.keys())}
    (out_dir / "skip-failures.json").write_text(json.dumps(skipped, indent=2) + "\n", encoding="utf-8")


def _verify_quicksilver_mlx(python_bin: pathlib.Path, env: dict[str, str]) -> str:
    """Fail-closed check: verify `python_bin` imports Quicksilver's mlx binding, never stock MLX."""
    code = (
        "import mlx.core as mx, pathlib, sys; "
        "p = pathlib.Path(mx.__file__).resolve(); "
        "lib = p.parent / 'lib' / 'libquicksilver.dylib'; "
        "ver = getattr(mx, '__version__', ''); "
        "print(f'{ver} {p} lib_exists={lib.is_file()}'); "
        "sys.exit(0 if (lib.is_file() and 'quicksilver' in ver) else 1)"
    )
    res = subprocess.run([str(python_bin), "-c", code], env=env, capture_output=True, text=True, check=False)
    if res.returncode != 0:
        raise RuntimeError(f"python did not load Quicksilver mlx binding: {res.stdout.strip()} {res.stderr.strip()}")
    return res.stdout.strip()


# Many of MLX's tests draw random inputs without a seed. For some inputs MLX's own result differs from numpy's, for example the float16
# quotient of divmod when it rounds up to a whole number. So each test starts from the same seed: one library gives one result.
MLX_SEED = 0
SEED_PLUGIN = f"""
import random

import pytest


@pytest.hookimpl(tryfirst=True)
def pytest_runtest_setup(item):
    import mlx.core as mx
    import numpy as np
    random.seed({MLX_SEED})
    np.random.seed({MLX_SEED})
    mx.random.seed({MLX_SEED})
"""


def run_mlx_suite(
    python_bin: pathlib.Path,
    tests_dir: pathlib.Path,
    out_dir: pathlib.Path,
    skips: dict[str, Skip],
    expected: dict[str, Expected],
    *,
    file_timeout: int = 300,
) -> int:
    if not tests_dir.is_dir():
        sys.exit(f"mlx tests dir missing: {tests_dir}")
    test_files = sorted(tests_dir.glob("test_*.py"))
    if not test_files:
        sys.exit(f"no test_*.py files found in {tests_dir}")
    out_dir.mkdir(parents=True, exist_ok=True)
    home_dir = out_dir / "home"
    home_dir.mkdir(parents=True, exist_ok=True)

    env = dict(os.environ)
    env["HOME"] = str(home_dir)
    env["COLUMNS"] = "4000"  # pytest cuts the error text at the width of the terminal
    prev_pp = env.get("PYTHONPATH", "")
    plugin_dir = out_dir / "plugin"
    plugin_dir.mkdir(exist_ok=True)
    (plugin_dir / "qs_fixed_seed.py").write_text(SEED_PLUGIN, encoding="utf-8")
    env["PYTHONPATH"] = f"{tests_dir}:{plugin_dir}:{prev_pp}" if prev_pp else f"{tests_dir}:{plugin_dir}"
    print(f"mlx-suite: seed {MLX_SEED} for random, numpy.random and mx.random before each test", flush=True)
    print(f"mlx-suite: verified provider: {_verify_quicksilver_mlx(python_bin, env)}", flush=True)

    all_failures: dict[str, set[str]] = {}
    missing_summary: list[str] = []
    timed_out: list[str] = []
    bad_exit_codes: list[str] = []
    all_crashed: list[str] = []
    t0 = time.monotonic()

    for tf in test_files:
        cmd = [
            str(python_bin), "-m", "pytest", "-q", "-p", "no:cacheprovider", "-p", "qs_fixed_seed",
            "-n", "1", "--max-worker-restart", "100",
            "-o", "faulthandler_timeout=60", "-o", "faulthandler_exit_on_timeout=true",
            "-rfE", "--tb=short", tf.name,
        ]
        log_path = out_dir / f"{tf.stem}.log"
        ft0 = time.monotonic()
        try:
            res = subprocess.run(
                cmd, cwd=tests_dir, env=env, capture_output=True, text=True, timeout=file_timeout, check=False
            )
            text = res.stdout + ("\n" + res.stderr if res.stderr else "")
            rc = res.returncode
        except subprocess.TimeoutExpired as exc:
            out_s = exc.stdout.decode("utf-8", errors="replace") if isinstance(exc.stdout, bytes) else (exc.stdout or "")
            err_s = exc.stderr.decode("utf-8", errors="replace") if isinstance(exc.stderr, bytes) else (exc.stderr or "")
            text = out_s + ("\n" + err_s if err_s else "")
            rc = 124
            timed_out.append(tf.name)
        log_path.write_text(text, encoding="utf-8")
        fails, has_summary, crashed = parse_pytest_failures(text, "mlx")
        for tid, errors in fails.items():
            all_failures.setdefault(tid, set()).update(errors)
        all_crashed.extend(crashed)
        if tf.name not in timed_out:
            if not has_summary:
                missing_summary.append(tf.name)
            if rc not in (0, 1):
                bad_exit_codes.append(f"{tf.name} (rc={rc})")
        dt = time.monotonic() - ft0
        last_line = next((ln.strip() for ln in reversed(text.splitlines()) if ln.strip()), "(empty)")
        print(f"mlx-suite [{tf.name}] rc={rc} ({dt:.1f}s) fails={len(fails)} | {last_line[:120]}", flush=True)

    print(f"mlx-suite: completed {len(test_files)} files in {time.monotonic() - t0:.1f}s", flush=True)
    _write_failures(out_dir, all_failures, skips)
    ok, report = compare_suite_results(
        all_failures, expected, skips,
        missing_summary=missing_summary, timed_out=timed_out,
        bad_exit_codes=bad_exit_codes, crashed=all_crashed,
    )
    for line in report:
        print(f"mlx-suite: {line}", flush=True)
    return 0 if ok else 1


def run_omlx_suite(
    python_bin: pathlib.Path,
    omlx_dir: pathlib.Path,
    out_dir: pathlib.Path,
    skips: dict[str, Skip],
    expected: dict[str, Expected],
    *,
    workers: int = 3,
    suite_timeout: int = 900,
    rerun_unexpected: bool = True,
) -> int:
    if not (omlx_dir / "tests" / "conftest.py").is_file():
        sys.exit(f"omlx tests/conftest.py missing under {omlx_dir}")
    out_dir.mkdir(parents=True, exist_ok=True)
    home_dir = out_dir / "home"
    home_dir.mkdir(parents=True, exist_ok=True)

    env = dict(os.environ)
    env["HOME"] = str(home_dir)
    env["COLUMNS"] = "4000"  # pytest cuts the error text at the width of the terminal
    prev_pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{omlx_dir}:{prev_pp}" if prev_pp else str(omlx_dir)
    print(f"omlx-suite: verified provider: {_verify_quicksilver_mlx(python_bin, env)}", flush=True)

    cmd = [
        str(python_bin), "-m", "pytest", "-q", "-p", "no:cacheprovider",
        "tests", "-m", "not slow and not integration",
        "-n", str(workers), "--dist", "loadgroup", "--no-loadscope-reorder",
        "--max-worker-restart", "200", "-vv",
        "-o", "faulthandler_timeout=120", "-o", "faulthandler_exit_on_timeout=true",
    ]
    t0 = time.monotonic()
    timed_out: list[str] = []
    bad_exit_codes: list[str] = []
    flaky: list[str] = []
    try:
        res = subprocess.run(
            cmd, cwd=omlx_dir, env=env, capture_output=True, text=True, timeout=suite_timeout, check=False
        )
        text = res.stdout + ("\n" + res.stderr if res.stderr else "")
        rc = res.returncode
    except subprocess.TimeoutExpired as exc:
        out_s = exc.stdout.decode("utf-8", errors="replace") if isinstance(exc.stdout, bytes) else (exc.stdout or "")
        err_s = exc.stderr.decode("utf-8", errors="replace") if isinstance(exc.stderr, bytes) else (exc.stderr or "")
        text = out_s + ("\n" + err_s if err_s else "")
        rc = 124
        timed_out.append("omlx-main")
    (out_dir / "omlx-main.log").write_text(text, encoding="utf-8")
    fails, has_summary, crashed = parse_pytest_failures(text, "omlx")
    missing_summary = [] if (has_summary or timed_out) else ["omlx-main"]
    if "omlx-main" not in timed_out and rc not in (0, 1):
        bad_exit_codes.append(f"omlx-main (rc={rc})")
    last_line = next((ln.strip() for ln in reversed(text.splitlines()) if ln.strip()), "(empty)")
    print(f"omlx-suite: pass 1 rc={rc} ({time.monotonic() - t0:.1f}s) fails={len(fails)} | {last_line[:160]}", flush=True)

    # Confirm any unexpected parallel-run failures serially (-n 1) so parallel resource contention
    # does not cause false reds while real failures stay red.
    unexpected_pass1 = sorted(set(fails) - set(skips) - set(expected))
    if rerun_unexpected and unexpected_pass1 and not missing_summary and not timed_out and not bad_exit_codes:
        print(f"omlx-suite: confirming {len(unexpected_pass1)} unexpected failure(s) serially (-n 1)...", flush=True)
        rerun_cmd = [
            str(python_bin), "-m", "pytest", "-q", "-p", "no:cacheprovider",
            "-n", "1", "-o", "faulthandler_timeout=120", "-o", "faulthandler_exit_on_timeout=true",
            *unexpected_pass1,
        ]
        try:
            rres = subprocess.run(
                rerun_cmd, cwd=omlx_dir, env=env, capture_output=True, text=True, timeout=suite_timeout, check=False
            )
            rtext = rres.stdout + ("\n" + rres.stderr if rres.stderr else "")
            rrc = rres.returncode
        except subprocess.TimeoutExpired as exc:
            out_s = exc.stdout.decode("utf-8", errors="replace") if isinstance(exc.stdout, bytes) else (exc.stdout or "")
            err_s = exc.stderr.decode("utf-8", errors="replace") if isinstance(exc.stderr, bytes) else (exc.stderr or "")
            rtext = out_s + ("\n" + err_s if err_s else "")
            rrc = 124
            timed_out.append("omlx-confirm")
        (out_dir / "omlx-confirm.log").write_text(rtext, encoding="utf-8")
        rfails, rsum, rcrashed = parse_pytest_failures(rtext, "omlx")
        crashed.extend(rcrashed)
        if "omlx-confirm" not in timed_out:
            if not rsum:
                missing_summary.append("omlx-confirm")
            if rrc not in (0, 1):
                bad_exit_codes.append(f"omlx-confirm (rc={rrc})")
        if not missing_summary and not timed_out and not bad_exit_codes:
            # Drop only tests that passed on serial confirmation; keep all confirmed failures.
            flaky = sorted(set(unexpected_pass1) - set(rfails))
            fails = {t: e for t, e in fails.items() if t not in flaky} | rfails

    _write_failures(out_dir, fails, skips)
    ok, report = compare_suite_results(
        fails, expected, skips,
        missing_summary=missing_summary, timed_out=timed_out,
        bad_exit_codes=bad_exit_codes, crashed=crashed,
    )
    for tid in flaky:
        report.append(f"NOTE: failed only beside other tests and passed alone, which can be a race: {tid}")
    for line in report:
        print(f"omlx-suite: {line}", flush=True)
    return 0 if ok else 1


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Fail-closed MLX/oMLX compat suite runner & list gate (#1484).")
    ap.add_argument("--check-static", action="store_true", help="Validate committed skip & expected-failure TSVs.")
    ap.add_argument("--suites-dir", type=pathlib.Path, default=SUITES_DIR)
    ap.add_argument("--suite", choices=("mlx", "omlx"))
    ap.add_argument("--python", type=pathlib.Path)
    ap.add_argument("--tests-dir", type=pathlib.Path)
    ap.add_argument("--omlx-dir", type=pathlib.Path)
    ap.add_argument("--out-dir", type=pathlib.Path)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--timeout", type=int, default=0)
    ap.add_argument("--no-rerun-unexpected", action="store_true")
    args = ap.parse_args(argv)

    if args.check_static:
        for s in ("mlx", "omlx"):
            skips, expected = load_suite_lists(s, args.suites_dir)
            print(f"compat-suites static check ({s}): {len(expected)} expected failures, {len(skips)} skips OK")
        return 0

    if not args.suite or not args.python:
        ap.error("--suite and --python are required unless --check-static is set")
    skips, expected = load_suite_lists(args.suite, args.suites_dir)
    out_dir = args.out_dir or pathlib.Path(tempfile.mkdtemp(prefix=f"qs-compat-{args.suite}."))
    if args.suite == "mlx":
        if not args.tests_dir:
            ap.error("--tests-dir is required for --suite mlx")
        return run_mlx_suite(
            args.python, args.tests_dir, out_dir, skips, expected,
            file_timeout=args.timeout or 300,
        )
    if not args.omlx_dir:
        ap.error("--omlx-dir is required for --suite omlx")
    return run_omlx_suite(
        args.python, args.omlx_dir, out_dir, skips, expected,
        workers=args.workers,
        suite_timeout=args.timeout or 900,
        rerun_unexpected=not args.no_rerun_unexpected,
    )


if __name__ == "__main__":
    raise SystemExit(main())
