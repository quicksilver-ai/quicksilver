#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Unit tests for scripts/ci/check-compat-suites.py (#1484 item 1)."""
from __future__ import annotations

import importlib.util
import json
import pathlib
import random
import subprocess
import sys
import tempfile
import types
import unittest
from unittest import mock

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
SCRIPT = REPO_ROOT / "scripts" / "ci" / "check-compat-suites.py"

spec = importlib.util.spec_from_file_location("check_compat_suites", SCRIPT)
assert spec and spec.loader
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)


class CheckCompatSuitesTests(unittest.TestCase):
    def test_01_exact_match_passes_and_skips_ignored(self) -> None:
        skips = {"test_export.py::TestExport::test_a": mod.Skip("E", "graph export disabled (#1484)")}
        expected = {"test_ops.py::TestOps::test_b": mod.Expected("#1468", "*", "why")}
        ok, lines = mod.compare_suite_results(
            {t: {"E"} for t in ("test_export.py::TestExport::test_a", "test_ops.py::TestOps::test_b",)},
            expected,
            skips,
        )
        self.assertTrue(ok, lines)
        self.assertIn("1 expected failures matched; 0 unexpected failures; 0 other errors; 0 now passing; 1 of 1 tests on the skip list failed", lines[0])

    def test_02_new_failure_fails_closed(self) -> None:
        skips = {}
        expected = {"test_ops.py::TestOps::test_a": mod.Expected("#1468", "*", "why")}
        ok, lines = mod.compare_suite_results(
            {t: {"E"} for t in ("test_ops.py::TestOps::test_a", "test_ops.py::TestOps::test_new_bug",)},
            expected,
            skips,
        )
        self.assertFalse(ok, lines)
        self.assertTrue(any("UNEXPECTED FAILURE" in ln and "test_new_bug" in ln for ln in lines), lines)

    def test_03_listed_failure_now_passing_fails_closed(self) -> None:
        skips = {}
        expected = {
            "test_ops.py::TestOps::test_a": mod.Expected("#1468", "*", "why"),
            "test_ops.py::TestOps::test_fixed": mod.Expected("#1484", "*", "why"),
        }
        ok, lines = mod.compare_suite_results(
            {t: {"E"} for t in ("test_ops.py::TestOps::test_a",)},
            expected,
            skips,
        )
        self.assertFalse(ok, lines)
        self.assertTrue(any("NOW PASSING" in ln and "delete its line" in ln and "test_fixed" in ln for ln in lines), lines)

    def test_04_missing_summary_and_timeout_fail_closed(self) -> None:
        ok1, lines1 = mod.compare_suite_results({}, {}, {}, missing_summary=["test_foo.py"])
        self.assertFalse(ok1, lines1)
        self.assertTrue(any("no summary line" in ln for ln in lines1), lines1)

        ok2, lines2 = mod.compare_suite_results({}, {}, {}, timed_out=["test_hang.py"])
        self.assertFalse(ok2, lines2)
        self.assertTrue(any("timed out" in ln for ln in lines2), lines2)

    def test_05_parse_pytest_failures_captures_failed_error_subfailed_and_crash(self) -> None:
        mlx_out = "\n".join([
            "FAILED test_ops.py::TestOps::test_one - AssertionError: mismatch",
            "SUBFAILED test_ops.py::TestOps::test_sub [dtype=bf16] - AssertionError",
            "SUBFAILED(shape='(3, 4)', axis='0', op=\"'max'\") test_autograd.py::TestAutograd::test_cummax - AssertionError: (1, 2)",
            "ERROR test_init.py::TestInit::test_err - RuntimeError",
            "[gw0] node down: Not properly terminated",
            "worker 'gw0' crashed while running 'test_einsum.py::TestEinsum::test_crash'",
            "4 failed, 10 passed in 4.21s",
        ])
        fails, has_sum, crashed = mod.parse_pytest_failures(mlx_out, "mlx")
        self.assertTrue(has_sum)
        self.assertEqual(
            set(fails),
            {
                "test_ops.py::TestOps::test_one",
                "test_ops.py::TestOps::test_sub",
                "test_autograd.py::TestAutograd::test_cummax",
                "test_init.py::TestInit::test_err",
                "test_einsum.py::TestEinsum::test_crash",
            },
        )
        self.assertEqual(crashed, ["test_einsum.py::TestEinsum::test_crash"])

        omlx_out = "\n".join([
            "FAILED tests/test_oq.py::TestOQ::test_x[True] - AssertionError",
            "FAILED tests/test_param.py::test_spaced[a b] - AssertionError: (extra)",
            "SUBFAILED(k='(1, 2)') tests/test_sub.py::test_s - AssertionError",
            "ERROR tests/test_a.py::test_y - RuntimeError",
            "4 failed, 100 passed in 12.34s",
        ])
        ofails, ohas_sum, ocrashed = mod.parse_pytest_failures(omlx_out, "omlx")
        self.assertTrue(ohas_sum)
        self.assertEqual(ocrashed, [])
        self.assertEqual(
            set(ofails),
            {
                "tests/test_oq.py::TestOQ::test_x[True]",
                "tests/test_param.py::test_spaced[a b]",
                "tests/test_sub.py::test_s",
                "tests/test_a.py::test_y",
            },
        )

        _, no_sum, _ = mod.parse_pytest_failures("Segmentation fault\n", "omlx")
        self.assertFalse(no_sum)

    def test_06_tsv_parser_guards(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            d = pathlib.Path(td)
            (d / "mlx-skip.tsv").write_text("# comment\ntest_id\tfailure\treason\ntest_a.py::test_1\tan error\ta reason\n", encoding="utf-8")
            (d / "mlx-expected-failures.tsv").write_text("test_id\tissue\tfailure\treason\ntest_b.py::test_2\t#1484\t*\twhy\n", encoding="utf-8")
            sk, ex = mod.load_suite_lists("mlx", d)
            self.assertEqual(sk, {"test_a.py::test_1": mod.Skip("an error", "a reason")})
            self.assertEqual(ex, {"test_b.py::test_2": mod.Expected("#1484", "*", "why")})

            # Overlap between skip and expected must fail.
            (d / "mlx-expected-failures.tsv").write_text("test_id\tissue\tfailure\treason\ntest_a.py::test_1\t#1484\t*\twhy\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "both skip and expected"):
                mod.load_suite_lists("mlx", d)

            # Unsorted entries must fail.
            (d / "mlx-expected-failures.tsv").write_text(
                "test_id\tissue\tfailure\treason\ntest_z.py::t\t#1484\t*\twhy\ntest_b.py::t\t#1484\t*\twhy\n", encoding="utf-8"
            )
            with self.assertRaisesRegex(ValueError, "sorted"):
                mod.load_suite_lists("mlx", d)

            # Bad issue format must fail.
            (d / "mlx-expected-failures.tsv").write_text("test_id\tissue\tfailure\treason\ntest_b.py::t\t1484\t*\twhy\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "issue must match"):
                mod.load_suite_lists("mlx", d)

            # Duplicate entry must fail.
            (d / "mlx-expected-failures.tsv").write_text(
                "test_id\tissue\tfailure\treason\ntest_b.py::t\t#1484\t*\twhy\ntest_b.py::t\t#1484\t*\twhy\n", encoding="utf-8"
            )
            with self.assertRaisesRegex(ValueError, "duplicate"):
                mod.load_suite_lists("mlx", d)

            # Symlink must fail.
            link = d / "omlx-skip.tsv"
            link.symlink_to(d / "mlx-skip.tsv")
            (d / "omlx-expected-failures.tsv").write_text("test_id\tissue\tfailure\treason\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "symlink"):
                mod.load_suite_lists("omlx", d)

            # CRLF must fail.
            link.unlink()
            (d / "omlx-skip.tsv").write_bytes(b"test_id\tfailure\treason\r\ntest_a.py::t\te\tx\r\n")
            with self.assertRaisesRegex(ValueError, "LF line endings"):
                mod.load_suite_lists("omlx", d)

    def test_07_live_suite_lists(self) -> None:
        # Live committed TSVs must pass static check.
        self.assertEqual(mod.main(["--check-static"]), 0)
        mlx_skips, mlx_exp = mod.load_suite_lists("mlx")
        omlx_skips, omlx_exp = mod.load_suite_lists("omlx")
        self.assertGreaterEqual(len(mlx_skips), 28)
        self.assertGreaterEqual(len(omlx_skips), 7)
        self.assertGreater(len(mlx_exp), 0)
        self.assertGreater(len(omlx_exp), 0)

    def test_08_collection_import_errors_and_bad_exit_codes_fail_closed(self) -> None:
        # Module-level import/collection ERROR lines have no '::' and must still be captured and fail closed.
        mlx_err_out = "\n".join([
            "ERROR collecting test_broken_import.py",
            "ERROR test_broken_mod.py - ImportError: cannot import name 'foo'",
            "2 errors in 0.14s",
        ])
        mfails, msum, _ = mod.parse_pytest_failures(mlx_err_out, "mlx")
        self.assertTrue(msum)
        self.assertEqual(set(mfails), {"test_broken_import.py", "test_broken_mod.py"})
        ok_m, lines_m = mod.compare_suite_results(mfails, {}, {})
        self.assertFalse(ok_m, lines_m)

        omlx_err_out = "\n".join([
            "ERROR collecting tests/test_bad_collect.py",
            "ERROR tests/test_bad_import.py - ModuleNotFoundError: No module named 'missing'",
            "2 errors in 0.22s",
        ])
        ofails, osum, _ = mod.parse_pytest_failures(omlx_err_out, "omlx")
        self.assertTrue(osum)
        self.assertEqual(set(ofails), {"tests/test_bad_collect.py", "tests/test_bad_import.py"})
        ok_o, lines_o = mod.compare_suite_results(ofails, {}, {})
        self.assertFalse(ok_o, lines_o)

        # Any pytest exit code outside {0, 1} (e.g. rc=2 collection error, rc=5 no tests collected, rc=139 crash)
        # must fail closed even if parsed failures happen to match expected_failures.
        ok_rc, lines_rc = mod.compare_suite_results({}, {}, {}, bad_exit_codes=["test_broken.py (rc=2)"])
        self.assertFalse(ok_rc, lines_rc)
        self.assertTrue(any("exited outside {0, 1}" in ln and "rc=2" in ln for ln in lines_rc), lines_rc)


    def test_09_a_listed_test_with_another_error_is_red(self) -> None:
        tid = "test_ops.py::TestOps::test_trig"
        expected = {tid: mod.Expected("#1484", "Function transformations", "gradients")}
        grad = "SUBFAILED(op=\"'sin'\", name='a - b') " + tid + " - RuntimeError: [vjp] Function transformations (grad) is not available"
        total = "FAILED " + tid + " - contains 2 failed subtests"
        value = "SUBFAILED(dtype='float16') " + tid + " - AssertionError: False is not true"
        for lines, want in (([grad, total], True), ([grad, value, total], False), (["FAILED " + tid + " - AssertionError: got 3"], False), (["FAILED " + tid], False)):
            fails, _, _ = mod.parse_pytest_failures("\n".join(lines), "mlx")
            ok, report = mod.compare_suite_results(fails, expected, {})
            self.assertEqual(ok, want, report)
            self.assertEqual(any("ANOTHER ERROR" in ln for ln in report), not want, report)

    def test_12_a_skipped_test_with_another_error_is_red(self) -> None:
        tid = "test_autograd.py::TestAutograd::test_grad"
        skips = {tid: mod.Skip("Function transformations", "gradients are not supported")}
        grad = "SUBFAILED(op=\"'sin'\") " + tid + " - RuntimeError: [vjp] Function transformations (grad) is not available"
        value = "FAILED " + tid + " - AssertionError: array(3) != array(4)"
        crash = "worker 'gw0' crashed while running '" + tid + "'"
        for lines, want in (([], True), ([grad], True), ([value], False), ([grad, value], False), (["FAILED " + tid], False), ([crash], False)):
            fails, _, _ = mod.parse_pytest_failures("\n".join(lines), "mlx")
            ok, report = mod.compare_suite_results(fails, {}, skips)
            self.assertEqual(ok, want, report)
            self.assertEqual(any("ANOTHER ERROR" in ln and tid in ln for ln in report), not want, report)

    def test_13_a_skip_row_names_its_error(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            d = pathlib.Path(td)
            (d / "mlx-expected-failures.tsv").write_text("test_id\tissue\tfailure\treason\n", encoding="utf-8")
            (d / "mlx-skip.tsv").write_text("test_id\tfailure\treason\ntest_a.py::t\t*\twhy\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "must name its error"):
                mod.load_suite_lists("mlx", d)

    def test_15_a_row_with_two_texts_accepts_exactly_these(self) -> None:
        # The committed row: the library of the repository and the release wheel have different version texts.
        tid = "tests/test_mlx0330_compat.py::test_runtime_uses_exact_mlx_0330"
        skips = {tid: mod.load_suite_lists("omlx")[0][tid]}
        for version, want in (
            ("0.33.0+quicksilver", True), ("0.33.0+quicksilver.1", True), ("0.33.0+quicksilver.2", False),
            ("0.33.0+quicksilver.11", False), ("0.33.1+quicksilver.1", False), ("0.33.0", False),
        ):
            fails, _, _ = mod.parse_pytest_failures(f"FAILED {tid} - AssertionError: assert '{version}' == '0.33.0'", "omlx")
            ok, report = mod.compare_suite_results(fails, {}, skips)
            self.assertEqual(ok, want, (version, report))
        ok, report = mod.compare_suite_results({tid: {"ImportError: mlx || mlx"}}, {}, skips)
        self.assertFalse(ok, report)

    def test_16_an_empty_text_in_a_row_is_refused(self) -> None:
        empty, row = "test_id\tissue\tfailure\treason\n", "test_a.py::t\t#1\ta ||  || b\twhy\n"
        for skip, expected in (("test_a.py::t\ta ||  || b\twhy\n", empty), ("", empty + row)):
            with tempfile.TemporaryDirectory() as td:
                pathlib.Path(td, "mlx-skip.tsv").write_text("test_id\tfailure\treason\n" + skip, encoding="utf-8")
                pathlib.Path(td, "mlx-expected-failures.tsv").write_text(expected, encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "matches every error"):
                    mod.load_suite_lists("mlx", pathlib.Path(td))

    def test_14_the_errors_of_skipped_tests_are_kept(self) -> None:
        tid = "test_a.py::T::test_grad"
        line = "FAILED " + tid + " - RuntimeError: [vjp] Function transformations\n1 failed in 0.10s\n"
        with tempfile.TemporaryDirectory() as td:
            tests, out = pathlib.Path(td, "tests"), pathlib.Path(td, "out")
            tests.mkdir()
            (tests / "test_a.py").touch()
            done = subprocess.CompletedProcess([], 1, line, "")
            with mock.patch.object(mod.subprocess, "run", lambda *a, **kw: done), mock.patch.object(mod, "_verify_quicksilver_mlx", lambda *a: "ok"):
                self.assertEqual(mod.run_mlx_suite(pathlib.Path("python"), tests, out, {tid: mod.Skip("Function", "why")}, {}), 0)
            kept = json.loads((out / "skip-failures.json").read_text(encoding="utf-8"))
        self.assertEqual(kept, {tid: ["RuntimeError: [vjp] Function transformations"]})

    def test_10_each_mlx_test_starts_from_the_fixed_seed(self) -> None:
        calls: list[tuple[str, int]] = []

        def module(name: str, **parts: object) -> types.ModuleType:
            m = types.ModuleType(name)
            vars(m).update(parts)
            return m

        def seeded(name: str) -> types.SimpleNamespace:
            return types.SimpleNamespace(seed=lambda n: calls.append((name, n)))

        core = module("mlx.core", random=seeded("mlx"))
        stand_ins = {
            "mlx": module("mlx", core=core), "mlx.core": core, "numpy": module("numpy", random=seeded("numpy")),
            "pytest": module("pytest", hookimpl=lambda **kw: lambda f: f),
        }
        plugin: dict = {}
        draws = []
        with mock.patch.dict(sys.modules, stand_ins):
            exec(mod.SEED_PLUGIN, plugin)
            self.assertEqual(calls, [])  # nothing at import: pytest's own process loads it too
            for _ in range(2):
                plugin["pytest_runtest_setup"](None)
                draws.append(random.random())
        self.assertEqual(calls, [("numpy", mod.MLX_SEED), ("mlx", mod.MLX_SEED)] * 2)
        self.assertEqual(draws[0], draws[1])

    def test_11_the_mlx_suite_runs_with_the_seed_plugin(self) -> None:
        seen = []

        def run(cmd: list[str], **kw: object) -> subprocess.CompletedProcess:
            seen.append((cmd, kw["env"]))
            return subprocess.CompletedProcess(cmd, 0, "1 passed in 0.10s\n", "")

        with tempfile.TemporaryDirectory() as td:
            tests, out = pathlib.Path(td, "tests"), pathlib.Path(td, "out")
            tests.mkdir()
            (tests / "test_a.py").touch()
            with mock.patch.object(mod.subprocess, "run", run), mock.patch.object(mod, "_verify_quicksilver_mlx", lambda *a: "ok"):
                self.assertEqual(mod.run_mlx_suite(pathlib.Path("python"), tests, out, {}, {}), 0)
            cmd, env = seen[0]
            self.assertIn(("-p", "qs_fixed_seed"), list(zip(cmd, cmd[1:])))
            self.assertTrue(any(pathlib.Path(d, "qs_fixed_seed.py").is_file() for d in env["PYTHONPATH"].split(":")))
            self.assertEqual([p.name for p in tests.iterdir()], ["test_a.py"])  # MLX's folder is untouched


if __name__ == "__main__":
    unittest.main()
