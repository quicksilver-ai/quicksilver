#!/usr/bin/env python3
"""Regression tests for C08/C13 (check-mlx-abi.sh, MLX-COVERAGE.tsv) and C16 withdrawal."""

from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

REPO_ROOT = Path(__file__).resolve().parents[2]
CHECK_MLX_ABI = REPO_ROOT / "scripts" / "check-mlx-abi.sh"
RUN_TEST = REPO_ROOT / "scripts" / "ci" / "run-test"
CHECK_COVERAGE = REPO_ROOT / "scripts" / "abi" / "check-coverage-tsv.py"
PARITY_PY = REPO_ROOT / "scripts" / "abi" / "parity.py"
COVERAGE_TSV = REPO_ROOT / "docs" / "MLX-COVERAGE.tsv"
TESTS_TSV = REPO_ROOT / "docs" / "METAL-TESTS.tsv"


class MlxAbiGatesTests(unittest.TestCase):
    def test_c08_status_reports_not_run_when_metal_tests_disabled(self) -> None:
        env = os.environ.copy()
        env.pop("QS_GATE_RECEIPT_FILE", None)
        env["QS_METAL_TESTS"] = "0"
        res = subprocess.run(
            [str(RUN_TEST), str(CHECK_MLX_ABI), "--print-status"],
            cwd=REPO_ROOT,
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(res.returncode, 0, res.stderr + res.stdout)
        self.assertIn("export inventory and static test map ONLY", res.stdout)
        self.assertIn("stock-MLX device parity, and math-order NOT run", res.stdout)

    def test_c08_status_reports_device_parity_only_when_metal_tests_enabled(self) -> None:
        env = os.environ.copy()
        env.pop("QS_GATE_RECEIPT_FILE", None)
        env["QS_METAL_TESTS"] = "1"
        res = subprocess.run(
            [str(RUN_TEST), str(CHECK_MLX_ABI), "--print-status"],
            cwd=REPO_ROOT,
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(res.returncode, 0, res.stderr + res.stdout)
        self.assertIn("stock-MLX device parity, and math-order checked", res.stdout)
        self.assertNotIn("NOT run", res.stdout)

    def test_c08_parity_check_states_no_device_parity_run(self) -> None:
        res = subprocess.run(
            [sys.executable, str(PARITY_PY), "--check"],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(res.returncode, 0, res.stderr + res.stdout)
        self.assertIn("no device parity run", res.stdout)

    def test_c13_coverage_tsv_matches_metal_tests_tsv(self) -> None:
        res = subprocess.run(
            [sys.executable, str(CHECK_COVERAGE)],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(res.returncode, 0, res.stderr + res.stdout)
        self.assertIn("export-only=", res.stdout)

    def test_c13_false_device_claim_on_export_only_row_refused(self) -> None:
        with tempfile.TemporaryDirectory(prefix="test-c13.") as td:
            mutated = Path(td) / "MLX-COVERAGE.tsv"
            lines = COVERAGE_TSV.read_text(encoding="utf-8").splitlines()
            replaced = False
            for i in range(1, len(lines)):
                cols = lines[i].split("\t")
                if cols[3] == "native" and cols[7] == "export-only":
                    cols[7] = "device"
                    lines[i] = "\t".join(cols)
                    replaced = True
                    break
            self.assertTrue(replaced, "expected at least one export-only native row")
            mutated.write_text("\n".join(lines) + "\n", encoding="utf-8")
            res = subprocess.run(
                [sys.executable, str(CHECK_COVERAGE), "--coverage", str(mutated), "--tests", str(TESTS_TSV)],
                cwd=REPO_ROOT,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertNotEqual(res.returncode, 0)
            self.assertIn("parity_kind drift", res.stderr)

    def test_c13_device_row_downgraded_to_export_only_refused(self) -> None:
        with tempfile.TemporaryDirectory(prefix="test-c13-down.") as td:
            mutated = Path(td) / "MLX-COVERAGE.tsv"
            lines = COVERAGE_TSV.read_text(encoding="utf-8").splitlines()
            replaced = False
            for i in range(1, len(lines)):
                cols = lines[i].split("\t")
                if cols[3] == "native" and cols[7] == "device":
                    cols[7] = "export-only"
                    lines[i] = "\t".join(cols)
                    replaced = True
                    break
            self.assertTrue(replaced, "expected at least one device native row")
            mutated.write_text("\n".join(lines) + "\n", encoding="utf-8")
            res = subprocess.run(
                [sys.executable, str(CHECK_COVERAGE), "--coverage", str(mutated), "--tests", str(TESTS_TSV)],
                cwd=REPO_ROOT,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertNotEqual(res.returncode, 0)
            self.assertIn("parity_kind drift", res.stderr)

    def test_c16_unattested_check_qwen4_script_removed(self) -> None:
        self.assertFalse((REPO_ROOT / "scripts" / "abi" / "check-qwen4.py").exists())


if __name__ == "__main__":
    unittest.main()
