#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Unit tests for scripts/ci/check-package-graph-trigger.py (#905 Option 2, Case 1t)."""

from __future__ import annotations

import importlib.util
import os
import subprocess
import tempfile
import unittest

SCRIPT_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "check-package-graph-trigger.py")
spec = importlib.util.spec_from_file_location("check_package_graph_trigger", SCRIPT_PATH)
assert spec is not None and spec.loader is not None
trig = importlib.util.module_from_spec(spec)
spec.loader.exec_module(trig)


class PackageGraphTriggerTests(unittest.TestCase):
    def test_case_1t_non_relative_import_in_package_triggers(self) -> None:
        """Case 1t: replay #994 / 798bb8b6 shape — add @import("fsopen") in weight_stream.zig
        with zero manifest/build/zon edits; trigger MUST select E1-E4."""
        ns = ["M\tpackages/quickstream/src/weight_stream.zig"]
        diff = "\n".join(
            [
                "diff --git a/packages/quickstream/src/weight_stream.zig b/packages/quickstream/src/weight_stream.zig",
                "--- a/packages/quickstream/src/weight_stream.zig",
                "+++ b/packages/quickstream/src/weight_stream.zig",
                "@@ -1,0 +2,1 @@",
                '+const fsopen = @import("fsopen");',
            ]
        )
        should_run, reasons = trig.evaluate_diff(ns, diff)
        self.assertTrue(should_run, f"Case 1t must trigger E1-E4, got reasons={reasons}")
        self.assertTrue(any(r.startswith("import:packages/quickstream/src/weight_stream.zig:") for r in reasons))

    def test_removed_non_relative_import_in_core_triggers(self) -> None:
        ns = ["M\tpackages/quicksilver-core/root.zig"]
        diff = "\n".join(
            [
                "diff --git a/packages/quicksilver-core/root.zig b/packages/quicksilver-core/root.zig",
                "--- a/packages/quicksilver-core/root.zig",
                "+++ b/packages/quicksilver-core/root.zig",
                "@@ -3,1 +3,0 @@",
                '-const qf = @import("quickformats");',
            ]
        )
        should_run, reasons = trig.evaluate_diff(ns, diff)
        self.assertTrue(should_run)
        self.assertTrue(any(r.startswith("import:packages/quicksilver-core/root.zig:") for r in reasons))

    def test_relative_import_and_ordinary_edits_do_not_trigger(self) -> None:
        ns = [
            "M\tpackages/quickstream/src/weight_stream.zig",
            "M\tpackages/quickgroup-ops-host/src/ops.zig",
            "M\tdocs/" "ARCHI" "TECTURE.md",
        ]
        diff = "\n".join(
            [
                "diff --git a/packages/quickstream/src/weight_stream.zig b/packages/quickstream/src/weight_stream.zig",
                "--- a/packages/quickstream/src/weight_stream.zig",
                "+++ b/packages/quickstream/src/weight_stream.zig",
                "@@ -1,0 +2,2 @@",
                '+const helper = @import("helper.zig");',
                '+const std = @import("std");',
                '+const builtin = @import("builtin");',
                '+const root = @import("root");',
                "+pub const x: u32 = 42;",
                "diff --git a/packages/quickgroup-ops-host/src/ops.zig b/packages/quickgroup-ops-host/src/ops.zig",
                "--- a/packages/quickgroup-ops-host/src/ops.zig",
                "+++ b/packages/quickgroup-ops-host/src/ops.zig",
                "@@ -10,1 +10,1 @@",
                "-const a = 1;",
                "+const a = 2;",
            ]
        )
        should_run, reasons = trig.evaluate_diff(ns, diff)
        self.assertFalse(should_run, f"Expected no trigger, got {reasons}")

    def test_added_deleted_renamed_package_zig_files_trigger(self) -> None:
        for line in (
            "A\tpackages/quickterm/src/new_file.zig",
            "D\tpackages/quickterm/src/old_file.zig",
            "R100\tpackages/quickterm/src/a.zig\tpackages/quickterm/src/b.zig",
        ):
            should_run, reasons = trig.evaluate_diff([line], "")
            self.assertTrue(should_run, f"Expected trigger for {line}, got {reasons}")

    def test_dependency_fact_paths_trigger(self) -> None:
        for p in (
            "quickpack.yaml",
            "packages/quickserve/quickpack.yaml",
            "build.zig",
            "packages/quickstream/build.zig",
            "build.zig.zon",
            "packages/quickgroup-common/build.zig.zon",
            "scripts/qpk-source-archive.sh",
            "scripts/install-qpk.sh",
            "packages/quickpack/test/stage_e4_test.zig",
            "packages/quickpack/src/e4_api.zig",
            "tests/consumer/build.zig",
            "packages/foo/.paths",
        ):
            should_run, reasons = trig.evaluate_diff([f"M\t{p}"], "")
            self.assertTrue(should_run, f"Expected path trigger for {p}, got {reasons}")

    def test_cli_on_real_git_repo_case_1t(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            def git(*args: str) -> None:
                subprocess.run(["git", "-C", tmp, *args], check=True, capture_output=True)

            git("init", "-q")
            git("config", "user.email", "test@example.invalid")
            git("config", "user.name", "Test")
            os.makedirs(os.path.join(tmp, "packages/quickstream/src"), exist_ok=True)
            ws = os.path.join(tmp, "packages/quickstream/src/weight_stream.zig")
            with open(ws, "w", encoding="utf-8") as fh:
                fh.write('const std = @import("std");\n')
            git("add", ".")
            git("commit", "-q", "-m", "base")
            base = subprocess.check_output(["git", "-C", tmp, "rev-parse", "HEAD"], text=True).strip()

            with open(ws, "a", encoding="utf-8") as fh:
                fh.write('const fsopen = @import("fsopen");\n')
            git("commit", "-q", "-am", "plant case 1t")
            head = subprocess.check_output(["git", "-C", tmp, "rev-parse", "HEAD"], text=True).strip()

            gh_out = os.path.join(tmp, "gh_out.txt")
            res = subprocess.run(
                [
                    "python3",
                    SCRIPT_PATH,
                    "--repo",
                    tmp,
                    "--base",
                    base,
                    "--head",
                    head,
                    "--github-output",
                    gh_out,
                ],
                check=True,
                capture_output=True,
                text=True,
            )
            self.assertIn("run_e_checks=true", res.stdout)
            with open(gh_out, encoding="utf-8") as fh:
                self.assertIn("run_e_checks=true\n", fh.read())

    def test_package_roots_come_from_roots_tsv(self) -> None:
        self.assertEqual(trig.PACKAGE_ROOTS, ("packages",))
        should_run, _ = trig.evaluate_diff(["M\ttools/zigcheck/roots.tsv"], "")
        self.assertTrue(should_run)
        with tempfile.TemporaryDirectory() as tmp:
            table = os.path.join(tmp, "roots.tsv")
            with open(table, "w", encoding="utf-8") as fh:
                fh.write("# root\tkind\npackages\tpackage\ncommon\tpackage\nsrc\tsource\n")
            self.assertEqual(trig.repo_roots.package_roots(table), ("packages", "common"))
            for bad in (
                "packages\tpkg\n",
                "packages\n",
                "src\tsource\n",
                "a\tpackage\textra\n",
                "packages\tpackage\npackages\tsource\n",
                "packages/x\tpackage\n",
                "\tpackage\n",
            ):
                with open(table, "w", encoding="utf-8") as fh:
                    fh.write(bad)
                with self.assertRaises(ValueError, msg=bad):
                    trig.repo_roots.load(table)


if __name__ == "__main__":
    unittest.main()
