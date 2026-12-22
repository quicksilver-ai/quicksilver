#!/usr/bin/env python3
"""Fail-closed drift gate for docs/MLX-COVERAGE.tsv parity_kind against docs/METAL-TESTS.tsv."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_COVERAGE = REPO_ROOT / "docs" / "MLX-COVERAGE.tsv"
DEFAULT_TESTS = REPO_ROOT / "docs" / "METAL-TESTS.tsv"


def check_parity_kinds(coverage_path: Path, tests_path: Path) -> tuple[int, int, int]:
    tests_lines = tests_path.read_text(encoding="utf-8").splitlines()
    if not tests_lines or tests_lines[0] != "symbol\ttest_sources\tparity_cases":
        sys.exit(f"{tests_path}: unexpected header")
    tests_map: dict[str, str] = {}
    for line_no, raw in enumerate(tests_lines[1:], start=2):
        cols = raw.split("\t")
        if len(cols) != 3:
            sys.exit(f"{tests_path}:{line_no}: expected 3 columns, got {len(cols)}")
        sym, _srcs, cases = cols
        if sym in tests_map:
            sys.exit(f"{tests_path}:{line_no}: duplicate symbol {sym!r}")
        tests_map[sym] = cases

    cov_lines = coverage_path.read_text(encoding="utf-8").splitlines()
    if not cov_lines or not cov_lines[0].startswith("symbol\t"):
        sys.exit(f"{coverage_path}: unexpected header")

    drift: list[str] = []
    n_device = 0
    n_export_only = 0
    n_none = 0
    for line_no, raw in enumerate(cov_lines[1:], start=2):
        cols = raw.split("\t")
        if len(cols) != 9:
            sys.exit(f"{coverage_path}:{line_no}: expected 9 columns, got {len(cols)}")
        sym, exp, pkind = cols[0], cols[3], cols[7]
        if exp == "missing":
            want = "none"
            n_none += 1
        elif exp == "native":
            if tests_map.get(sym, "-") != "-":
                want = "device"
                n_device += 1
            else:
                want = "export-only"
                n_export_only += 1
        else:
            sys.exit(f"{coverage_path}:{line_no}: unexpected quicksilver_export={exp!r} for {sym}")

        if pkind != want:
            drift.append(f"{sym} (got {pkind!r}, want {want!r})")

    if drift:
        sample = ", ".join(drift[:8])
        sys.exit(f"MLX-COVERAGE.tsv parity_kind drift ({len(drift)} row(s)): {sample}")
    return n_device, n_export_only, n_none


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--coverage", type=Path, default=DEFAULT_COVERAGE)
    parser.add_argument("--tests", type=Path, default=DEFAULT_TESTS)
    args = parser.parse_args(argv)
    n_device, n_export_only, n_none = check_parity_kinds(args.coverage, args.tests)
    print(f"MLX-COVERAGE.tsv parity_kind OK: device={n_device}, export-only={n_export_only}, none={n_none}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
