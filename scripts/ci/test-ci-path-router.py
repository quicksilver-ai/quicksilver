#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Unit tests for scripts/ci/ci-path-router.py and scripts/ci/ci-paths.tsv (#1229 Step 3)."""

from __future__ import annotations

import json
import pathlib
import subprocess
import sys
import tempfile
import unittest

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
ROUTER = REPO_ROOT / "scripts" / "ci" / "ci-path-router.py"
TABLE = REPO_ROOT / "scripts" / "ci" / "ci-paths.tsv"

ALL_PARTS = [
    "fsopen-core-linux",
    "macos-cpu",
    "macos-gpu",
    "macos-qpk",
    "mg1-selftests",
    "quickpack-linux",
    "quickpack-projects-linux",
]


class CiPathRouterTests(unittest.TestCase):
    def _run(self, *args: str, stdin_text: str = "") -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [sys.executable, "-I", str(ROUTER), *args],
            input=stdin_text,
            text=True,
            capture_output=True,
            check=False,
        )

    def _route(self, paths: list[str], *, event: str = "pull_request", table: pathlib.Path = TABLE) -> dict:
        res = self._run(
            "--table", str(table),
            "--event", event,
            "--changed-files-stdin",
            "--json",
            stdin_text="\n".join(paths) + ("\n" if paths else ""),
        )
        self.assertEqual(res.returncode, 0, res.stderr + res.stdout)
        return json.loads(res.stdout)

    def test_01_live_table_passes_check_table(self) -> None:
        res = self._run("--table", str(TABLE), "--check-table")
        self.assertEqual(res.returncode, 0, res.stderr + res.stdout)
        self.assertIn("table valid", res.stdout)

    def test_02_docs_only_pr_skips_all_builds(self) -> None:
        plan = self._route([
            "README.md",
            "docs/ARCHITECTURE.md",
            "docs/plans/2026-12-16-cuda-backend.md",
            "docs/evidence/README.md",
            ".gitignore",
        ])
        self.assertTrue(plan["docs_only"])
        self.assertEqual(plan["parts"], [])
        self.assertEqual(plan["unknown_paths"], [])
        self.assertEqual(plan["outputs"]["docs_only"], "true")
        self.assertEqual(plan["outputs"]["run_any_macos"], "false")
        for key in (
            "run_macos_qpk",
            "run_macos_cpu",
            "run_macos_gpu",
            "run_fsopen_core",
            "run_qpk_linux",
            "run_qpk_projects",
            "run_mg1",
        ):
            self.assertEqual(plan["outputs"][key], "false", key)

    def test_03_embedded_and_tested_docs_are_not_skipped(self) -> None:
        for doc_path, expected_part in (
            ("docs/ENVIRONMENT.md", "macos-cpu"),
            ("docs/YAML-SUBSET.md", "macos-cpu"),
            ("packages/quickpack/skills/quickpack/SKILL.md", "macos-qpk"),
        ):
            with self.subTest(doc_path=doc_path):
                plan = self._route([doc_path])
                self.assertFalse(plan["docs_only"])
                self.assertIn(expected_part, plan["parts"])

    def test_04_qpk_suites_skipped_when_qpk_inputs_untouched(self) -> None:
        for paths in (
            ["src/ops.zig"],
            ["packages/groups/attn/rdna_ref.zig"],
            ["bindings/python/quicksilver.py"],
            ["packages/quickengine/src/root.zig"],
        ):
            with self.subTest(paths=paths):
                plan = self._route(paths)
                self.assertFalse(plan["docs_only"])
                self.assertEqual(plan["outputs"]["run_macos_qpk"], "false")
                self.assertEqual(plan["outputs"]["run_qpk_linux"], "false")
                self.assertEqual(plan["outputs"]["run_qpk_projects"], "false")

    def test_05_qpk_changes_run_qpk_and_skip_unrelated_gpu_and_mg1(self) -> None:
        plan = self._route(["packages/quickpack/src/main.zig"])
        self.assertFalse(plan["docs_only"])
        self.assertEqual(plan["outputs"]["run_macos_qpk"], "true")
        self.assertEqual(plan["outputs"]["run_qpk_linux"], "true")
        self.assertEqual(plan["outputs"]["run_qpk_projects"], "true")
        self.assertEqual(plan["outputs"]["run_any_macos"], "true")
        self.assertEqual(plan["outputs"]["run_macos_gpu"], "false")
        self.assertEqual(plan["outputs"]["run_mg1"], "false")

    def test_06_shell_scripts_always_trigger_shellcheck_leg(self) -> None:
        for sh_path in (
            "scripts/check-mlx-abi.sh",
            "scripts/test-qpk-metal.sh",
            "scripts/run-rdna-hsa-parity.sh",
            "scripts/test-mg1-core-graph.sh",
        ):
            with self.subTest(sh_path=sh_path):
                plan = self._route([sh_path])
                self.assertEqual(plan["outputs"]["run_fsopen_core"], "true")

    def test_07_unknown_path_fails_closed_to_all_parts(self) -> None:
        for unknown in ("brand_new_dir/foo.zig", "unclassified.txt", "scripts/brand-new-check.py"):
            with self.subTest(unknown=unknown):
                plan = self._route(["docs/ARCHITECTURE.md", unknown])
                self.assertFalse(plan["docs_only"])
                self.assertEqual(plan["parts"], ALL_PARTS)
                self.assertEqual(plan["unknown_paths"], [unknown])
                self.assertEqual(plan["outputs"]["run_any_macos"], "true")

    def test_08_empty_changed_files_on_pr_fails_closed_to_all_parts(self) -> None:
        plan = self._route([])
        self.assertFalse(plan["docs_only"])
        self.assertEqual(plan["parts"], ALL_PARTS)

    def test_09_push_and_merge_group_always_run_all_parts(self) -> None:
        for event in ("push", "merge_group"):
            with self.subTest(event=event):
                plan = self._route(["docs/ARCHITECTURE.md"], event=event)
                self.assertFalse(plan["docs_only"])
                self.assertEqual(plan["parts"], ALL_PARTS)
                self.assertEqual(plan["outputs"]["run_any_macos"], "true")

    def test_10_invalid_or_downgraded_table_fails_closed(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_path = pathlib.Path(td)

            # Duplicate pattern rejected.
            dup = td_path / "dup.tsv"
            dup.write_text(
                "pattern\tparts\treason\ndocs/**\tnone\ta\ndocs/**\tnone\tb\n",
                encoding="utf-8",
            )
            self.assertNotEqual(self._run("--table", str(dup), "--check-table").returncode, 0)

            # Unknown part rejected.
            bad_part = td_path / "bad-part.tsv"
            bad_part.write_text(
                "pattern\tparts\treason\ndocs/**\tnot-a-part\ta\n",
                encoding="utf-8",
            )
            self.assertNotEqual(self._run("--table", str(bad_part), "--check-table").returncode, 0)

            # Downgrading protected ci.yml to docs-only rejected.
            downgraded = td_path / "downgraded.tsv"
            live_text = TABLE.read_text(encoding="utf-8")
            downgraded.write_text(
                live_text.replace(
                    ".github/workflows/ci.yml\tall\t",
                    ".github/workflows/ci.yml\tnone\t",
                ),
                encoding="utf-8",
            )
            res = self._run("--table", str(downgraded), "--check-table")
            self.assertNotEqual(res.returncode, 0)
            self.assertIn("protected path", res.stderr)

            # Symlink table refused.
            sym = td_path / "sym.tsv"
            sym.symlink_to(TABLE)
            self.assertNotEqual(self._run("--table", str(sym), "--check-table").returncode, 0)

    def test_11_real_git_diff_mode_and_github_output(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            repo = pathlib.Path(td) / "repo"
            repo.mkdir()
            env = {
                "GIT_AUTHOR_NAME": "test",
                "GIT_AUTHOR_EMAIL": "test@example.com",
                "GIT_COMMITTER_NAME": "test",
                "GIT_COMMITTER_EMAIL": "test@example.com",
                "PATH": "/usr/bin:/bin",
            }
            subprocess.run(["git", "-C", str(repo), "init", "-q"], check=True, env=env)
            (repo / "README.md").write_text("v1\n", encoding="utf-8")
            subprocess.run(["git", "-C", str(repo), "add", "README.md"], check=True, env=env)
            subprocess.run(["git", "-C", str(repo), "commit", "-q", "-m", "base"], check=True, env=env)
            base_sha = subprocess.check_output(
                ["git", "-C", str(repo), "rev-parse", "HEAD"], text=True, env=env
            ).strip()

            (repo / "README.md").write_text("v2\n", encoding="utf-8")
            subprocess.run(["git", "-C", str(repo), "commit", "-q", "-am", "docs edit"], check=True, env=env)
            head_sha = subprocess.check_output(
                ["git", "-C", str(repo), "rev-parse", "HEAD"], text=True, env=env
            ).strip()

            gh_out = pathlib.Path(td) / "github_output.txt"
            res = self._run(
                "--table", str(TABLE),
                "--event", "pull_request",
                "--repo", str(repo),
                "--base", base_sha,
                "--head", head_sha,
                "--github-output", str(gh_out),
                "--json",
            )
            self.assertEqual(res.returncode, 0, res.stderr + res.stdout)
            plan = json.loads(res.stdout)
            self.assertTrue(plan["docs_only"])
            out_lines = dict(line.split("=", 1) for line in gh_out.read_text(encoding="utf-8").splitlines())
            self.assertEqual(out_lines["docs_only"], "true")
            self.assertEqual(out_lines["run_macos_qpk"], "false")
            self.assertEqual(out_lines["run_any_macos"], "false")

    def test_12_ci_aggregators_fail_closed_on_plan_or_part_failures(self) -> None:
        """Execute the real aggregator shell scripts from ci.yml across pass/skip/fail/cancel/non-PR cases."""
        ci_text = (REPO_ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")

        def extract_run_block(job_id: str) -> str:
            import re

            m_job = re.search(
                rf"(?ms)^  {re.escape(job_id)}:\n(.*?)(?=^  [a-zA-Z0-9_-]+:\n|\Z)",
                ci_text,
            )
            self.assertIsNotNone(m_job, f"{job_id} missing from ci.yml")
            assert m_job is not None
            m_run = re.search(r"(?ms)        run: \|\n((?:          .*\n|\n)+)", m_job.group(1))
            self.assertIsNotNone(m_run, f"{job_id} run block missing")
            assert m_run is not None
            return "\n".join(ln[10:] if ln.startswith("          ") else ln for ln in m_run.group(1).splitlines())

        macos_script = extract_run_block("build-and-test-macos")
        linux_script = extract_run_block("fsopen-linux")

        def run_agg(script: str, env_vars: dict[str, str]) -> int:
            res = subprocess.run(
                ["bash", "-eo", "pipefail", "-c", script],
                env={"PATH": "/usr/bin:/bin", **env_vars},
                capture_output=True,
                text=True,
                check=False,
            )
            return res.returncode

        base_mac = {
            "EVENT_NAME": "pull_request",
            "RES_PLAN": "success",
            "WANT_ANY_MACOS": "true",
            "WANT_QPK": "true",
            "WANT_CPU": "true",
            "WANT_GPU": "true",
            "RES_ROUTE": "success",
            "RES_SEED": "success",
            "RES_QPK": "success",
            "RES_CPU": "success",
            "RES_GPU": "success",
        }
        self.assertEqual(run_agg(macos_script, base_mac), 0)
        # Docs-only PR: all want=false, all skipped -> PASS.
        docs_mac = {
            **base_mac,
            "WANT_ANY_MACOS": "false",
            "WANT_QPK": "false",
            "WANT_CPU": "false",
            "WANT_GPU": "false",
            "RES_ROUTE": "skipped",
            "RES_SEED": "skipped",
            "RES_QPK": "skipped",
            "RES_CPU": "skipped",
            "RES_GPU": "skipped",
        }
        self.assertEqual(run_agg(macos_script, docs_mac), 0)
        # Non-PR event with want=false MUST fail closed.
        self.assertNotEqual(run_agg(macos_script, {**docs_mac, "EVENT_NAME": "push"}), 0)
        # ci-plan failure MUST fail closed even if parts are skipped.
        self.assertNotEqual(run_agg(macos_script, {**docs_mac, "RES_PLAN": "failure"}), 0)
        # Required part skipped/failed/cancelled/missing MUST fail closed.
        for bad_res in ("failure", "cancelled", "skipped", ""):
            self.assertNotEqual(run_agg(macos_script, {**base_mac, "RES_QPK": bad_res}), 0)
        # Invalid/empty want flag MUST fail closed.
        self.assertNotEqual(run_agg(macos_script, {**base_mac, "WANT_CPU": ""}), 0)
        # Skipped part that actually failed MUST fail closed.
        self.assertNotEqual(run_agg(macos_script, {**docs_mac, "RES_GPU": "failure"}), 0)

        base_lin = {
            "EVENT_NAME": "pull_request",
            "RES_PLAN": "success",
            "WANT_FSOPEN": "true",
            "WANT_QPK": "true",
            "WANT_QPK_PROJECTS": "true",
            "RES_FSOPEN": "success",
            "RES_QPK": "success",
            "RES_QPK_PROJECTS": "success",
        }
        self.assertEqual(run_agg(linux_script, base_lin), 0)
        docs_lin = {
            **base_lin,
            "WANT_FSOPEN": "false",
            "WANT_QPK": "false",
            "WANT_QPK_PROJECTS": "false",
            "RES_FSOPEN": "skipped",
            "RES_QPK": "skipped",
            "RES_QPK_PROJECTS": "skipped",
        }
        self.assertEqual(run_agg(linux_script, docs_lin), 0)
        self.assertNotEqual(run_agg(linux_script, {**docs_lin, "EVENT_NAME": "push"}), 0)
        self.assertNotEqual(run_agg(linux_script, {**docs_lin, "RES_PLAN": "cancelled"}), 0)
        for bad_res in ("failure", "cancelled", "skipped", ""):
            self.assertNotEqual(run_agg(linux_script, {**base_lin, "RES_QPK": bad_res}), 0)
        self.assertNotEqual(run_agg(linux_script, {**base_lin, "WANT_FSOPEN": ""}), 0)


if __name__ == "__main__":
    unittest.main()
