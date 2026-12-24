#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Unit tests for scripts/ci/ci-path-router.py and ci.yml wiring (#1229 Step 3)."""

from __future__ import annotations

import json
import pathlib
import re
import subprocess
import sys
import tempfile
import unittest

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
ROUTER = REPO_ROOT / "scripts" / "ci" / "ci-path-router.py"
CI_YML = REPO_ROOT / ".github" / "workflows" / "ci.yml"


def _init_git_repo(repo: pathlib.Path) -> dict[str, str]:
    repo.mkdir(parents=True, exist_ok=True)
    env = {
        "GIT_AUTHOR_NAME": "test",
        "GIT_AUTHOR_EMAIL": "test@example.com",
        "GIT_COMMITTER_NAME": "test",
        "GIT_COMMITTER_EMAIL": "test@example.com",
        "PATH": "/usr/bin:/bin",
    }
    subprocess.run(["git", "-C", str(repo), "init", "-q"], check=True, env=env)
    return env


def _commit_all(repo: pathlib.Path, msg: str, env: dict[str, str]) -> str:
    subprocess.run(["git", "-C", str(repo), "add", "-A"], check=True, env=env)
    subprocess.run(["git", "-C", str(repo), "commit", "-q", "-m", msg], check=True, env=env)
    return subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True, env=env).strip()


class CiPathRouterTests(unittest.TestCase):
    def _run(self, *args: str, stdin_text: str = "") -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [sys.executable, "-I", str(ROUTER), *args],
            input=stdin_text,
            text=True,
            capture_output=True,
            check=False,
        )

    def _decide(self, paths: list[str], *, event: str = "pull_request", repo: pathlib.Path = REPO_ROOT) -> dict:
        res = self._run(
            "--repo", str(repo),
            "--event", event,
            "--changed-files-stdin",
            "--json",
            stdin_text="\n".join(paths) + ("\n" if paths else ""),
        )
        self.assertEqual(res.returncode, 0, res.stderr + res.stdout)
        return json.loads(res.stdout)

    def test_01_required_data_and_referenced_repo_files_always_run_builds(self) -> None:
        # Data files under docs/, code-referenced docs, root README.md (named in build.zig.zon),
        # packages/**, and non-docs .md (e.g. src/**/x.md scanned by `qpk scan src/`) MUST run all builds.
        must_run = [
            "docs/" "MLX-COVERAGE.tsv",
            "docs/" "QUICKPACK-PIN-PATHS.tsv",
            "docs/evidence/" "qpk-adapters.json",
            "docs/" "ENVIRONMENT.md",
            "docs/" "YAML-SUBSET.md",
            "README" ".md",
            "packages/quickdevice/" "README.md",
            "packages/quickpack/skills/quickpack/" "SKILL.md",
            "src/notes.md",
            "src/subdir/README.md",
            "src/ops.zig",
            "assets/logo.png",
        ]
        for path in must_run:
            with self.subTest(path=path):
                plan = self._decide([path])
                self.assertFalse(plan["docs_only"])
                self.assertTrue(plan["run_builds"])
                self.assertEqual(plan["outputs"]["docs_only"], "false")
                self.assertEqual(plan["outputs"]["run_builds"], "true")

    def test_02_plain_unreferenced_doc_and_docs_image_skip_builds(self) -> None:
        # Use a temp repo so committed test literals cannot self-match via `git grep HEAD`.
        with tempfile.TemporaryDirectory() as td:
            repo = pathlib.Path(td) / "repo"
            env = _init_git_repo(repo)
            (repo / "docs").mkdir()
            (repo / "src").mkdir()
            (repo / "README.md").write_text("See docs/note.md and docs/other.md\n", encoding="utf-8")
            (repo / "docs" / "other.md").write_text("Links to docs/note.md\n", encoding="utf-8")
            (repo / "docs" / "note.md").write_text("design note\n", encoding="utf-8")
            (repo / "docs" / "diagram.png").write_bytes(b"\x89PNG\r\n")
            (repo / "src" / "main.zig").write_text("pub fn main() void {}\n", encoding="utf-8")
            _commit_all(repo, "init", env)

            # Doc-to-doc links (README.md / docs/other.md) do NOT force builds; both doc & image skip.
            plan = self._decide(["docs/note.md", "docs/diagram.png"], repo=repo)
            self.assertTrue(plan["docs_only"])
            self.assertFalse(plan["run_builds"])
            self.assertEqual(plan["outputs"]["docs_only"], "true")
            self.assertEqual(plan["outputs"]["run_builds"], "false")

    def test_03_empty_diff_and_non_pr_events_always_run_builds(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            repo = pathlib.Path(td) / "repo"
            env = _init_git_repo(repo)
            (repo / "docs").mkdir()
            (repo / "docs" / "note.md").write_text("v1\n", encoding="utf-8")
            _commit_all(repo, "init", env)

            self.assertTrue(self._decide([], repo=repo)["run_builds"])
            self.assertEqual(self._decide([], repo=repo)["parity_scope"], "full")
            self.assertEqual(self._decide([], repo=repo)["gpu_test_scope"], "full")
            for event in ("push", "merge_group"):
                with self.subTest(event=event):
                    plan = self._decide(["docs/note.md"], event=event, repo=repo)
                    self.assertFalse(plan["docs_only"])
                    self.assertTrue(plan["run_builds"])
                    self.assertEqual(plan["parity_scope"], "full")
                    self.assertEqual(plan["gpu_test_scope"], "full")

    def test_04_root_file_basename_and_subdir_references_trigger_builds(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            repo = pathlib.Path(td) / "repo"
            env = _init_git_repo(repo)
            (repo / "docs" / "evidence").mkdir(parents=True)
            (repo / "scripts").mkdir(parents=True)
            # 1. Root manifest (outside src/scripts/packages/build.zig/.github) names a doc.
            (repo / "build.zig.zon").write_text('.paths = .{ "root-doc.md" },\n', encoding="utf-8")
            (repo / "root-doc.md").write_text("root v1\n", encoding="utf-8")
            # 2. Code builds path from parts (only basename appears, not full path).
            (repo / "scripts" / "check.py").write_text('p = ROOT / "docs" / "split-part.md"\n', encoding="utf-8")
            (repo / "docs" / "split-part.md").write_text("split v1\n", encoding="utf-8")
            # 3. Workflow references parent folder below docs/ (`docs/evidence/`).
            (repo / "scripts" / "copy.sh").write_text('cp -r docs/evidence/ out/\n', encoding="utf-8")
            (repo / "docs" / "evidence" / "notes.md").write_text("ev v1\n", encoding="utf-8")
            # 4. Completely unreferenced plain note.
            (repo / "docs" / "plain.md").write_text("plain v1\n", encoding="utf-8")
            _commit_all(repo, "init", env)

            # Plain unreferenced note skips builds.
            self.assertTrue(self._decide(["docs/plain.md"], repo=repo)["docs_only"])
            # Root manifest reference runs builds.
            self.assertFalse(self._decide(["root-doc.md"], repo=repo)["docs_only"])
            # Basename-only reference runs builds.
            self.assertFalse(self._decide(["docs/split-part.md"], repo=repo)["docs_only"])
            # Parent-folder-below-docs reference runs builds.
            self.assertFalse(self._decide(["docs/evidence/notes.md"], repo=repo)["docs_only"])

    def test_05_base_and_head_tree_search_catches_delete_and_rename(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            repo = pathlib.Path(td) / "repo"
            env = _init_git_repo(repo)
            (repo / "docs").mkdir()
            (repo / "src").mkdir()
            (repo / "docs" / "plain.md").write_text("v1\n", encoding="utf-8")
            (repo / "docs" / "ref.md").write_text("ref v1\n", encoding="utf-8")
            (repo / "src" / "check.zig").write_text('const p = "ref.md";\n', encoding="utf-8")
            base_sha = _commit_all(repo, "base", env)

            # Commit 1: plain doc edit -> docs-only skips builds.
            (repo / "docs" / "plain.md").write_text("v2\n", encoding="utf-8")
            plain_sha = _commit_all(repo, "plain edit", env)
            gh_out = pathlib.Path(td) / "gh_out.txt"
            res = self._run(
                "--repo", str(repo), "--event", "pull_request",
                "--base", base_sha, "--head", plain_sha,
                "--github-output", str(gh_out), "--json",
            )
            self.assertEqual(res.returncode, 0, res.stderr + res.stdout)
            self.assertTrue(json.loads(res.stdout)["docs_only"])
            kv = dict(ln.split("=", 1) for ln in gh_out.read_text(encoding="utf-8").splitlines())
            self.assertEqual(kv["docs_only"], "true")
            self.assertEqual(kv["run_builds"], "false")

            # Commit 2: delete referenced doc -> base tree still names it -> runs builds.
            (repo / "docs" / "ref.md").unlink()
            del_sha = _commit_all(repo, "delete ref doc", env)
            res_del = self._run(
                "--repo", str(repo), "--event", "pull_request",
                "--base", plain_sha, "--head", del_sha, "--json",
            )
            self.assertEqual(res_del.returncode, 0, res_del.stderr + res_del.stdout)
            self.assertFalse(json.loads(res_del.stdout)["docs_only"])

            # Commit 3: rename plain doc to a name referenced in head -> runs builds.
            (repo / "docs" / "ref.md").write_text("restored\n", encoding="utf-8")
            restored_sha = _commit_all(repo, "restore", env)
            subprocess.run(["git", "-C", str(repo), "mv", "docs/ref.md", "docs/renamed.md"], check=True, env=env)
            ren_sha = _commit_all(repo, "rename ref", env)
            res_ren = self._run(
                "--repo", str(repo), "--event", "pull_request",
                "--base", restored_sha, "--head", ren_sha, "--json",
            )
            self.assertEqual(res_ren.returncode, 0, res_ren.stderr + res_ren.stdout)
            self.assertFalse(json.loads(res_ren.stdout)["docs_only"])

    def test_06_ci_plan_checkout_uses_literal_fetch_depth_zero(self) -> None:
        ci_text = CI_YML.read_text(encoding="utf-8")
        m_job = re.search(r"(?ms)^  ci-plan:\n(.*?)(?=^  [a-zA-Z0-9_-]+:\n|\Z)", ci_text)
        self.assertIsNotNone(m_job, "ci-plan job missing from ci.yml")
        assert m_job is not None
        self.assertRegex(
            m_job.group(1),
            r"(?m)^\s+fetch-depth:\s*0\s*$",
            "ci-plan checkout must set literal `fetch-depth: 0` (no ternary expression)",
        )

    def test_07_ci_aggregators_fail_closed_across_all_matrices(self) -> None:
        ci_text = CI_YML.read_text(encoding="utf-8")

        def extract_job_block(job_id: str) -> str:
            m_job = re.search(rf"(?ms)^  {re.escape(job_id)}:\n(.*?)(?=^  [a-zA-Z0-9_-]+:\n|\Z)", ci_text)
            self.assertIsNotNone(m_job, f"{job_id} missing from ci.yml")
            assert m_job is not None
            return m_job.group(1)

        def extract_run_block(job_body: str, job_id: str) -> str:
            blocks = [b for b in re.findall(r"        run: \|\n((?:          .*\n|\n)+)", job_body) if "failed=0" in b]
            self.assertEqual(len(blocks), 1, f"{job_id} must have exactly one aggregator run block")
            return "\n".join(ln[10:] if ln.startswith("          ") else ln for ln in blocks[0].splitlines())

        def assert_aggregator_wiring(job_id: str, expected_parts: dict[str, str]) -> str:
            body = extract_job_block(job_id)
            m_needs = re.search(r"(?m)^\s+needs:\s*\[([^\]]+)\]", body)
            self.assertIsNotNone(m_needs, f"{job_id} missing needs:")
            assert m_needs is not None
            needs = {tok.strip() for tok in m_needs.group(1).split(",")}
            self.assertIn("ci-plan", needs, f"{job_id} must depend on ci-plan")
            script = extract_run_block(body, job_id)
            for part_job, env_var in expected_parts.items():
                self.assertIn(part_job, needs, f"{job_id} needs: missing {part_job}")
                self.assertRegex(
                    body,
                    rf"(?m)^\s+{re.escape(env_var)}:\s*\$\{{\{{\s*needs\.{re.escape(part_job)}\.result\s*\}}\}}\s*$",
                    f"{job_id} env missing {env_var}: ${{{{ needs.{part_job}.result }}}}",
                )
                self.assertRegex(
                    script,
                    rf'"{re.escape(part_job)}:(?:\$\{{[A-Z0-9_]+\}}:)?\$\{{{re.escape(env_var)}\}}"',
                    f"{job_id} loop missing {part_job}:...:${{{env_var}}}",
                )
            return script

        macos_script = assert_aggregator_wiring(
            "build-and-test-macos",
            {
                "route": "RES_ROUTE",
                "seed-mlx-wheel": "RES_SEED",
                "macos-ci": "RES_MACOS_CI",
                "air-equiv": "RES_AIR_EQUIV",
                "quicktok": "RES_QUICKTOK",
            },
        )
        macos_body = extract_job_block("build-and-test-macos")
        self.assertRegex(
            macos_body,
            r"(?m)^\s+needs:\s*\[[^\]]*\bpr-fast-gate\b[^\]]*\]",
            "build-and-test-macos needs: missing pr-fast-gate",
        )
        self.assertRegex(
            macos_body,
            r"(?m)^\s+RES_FAST_GATE:\s*\$\{\{\s*needs\.pr-fast-gate\.result\s*\}\}\s*$",
            "build-and-test-macos env missing RES_FAST_GATE: ${{ needs.pr-fast-gate.result }}",
        )
        self.assertRegex(
            macos_body,
            r"(?m)^\s+RUN_E_CHECKS:\s*\$\{\{\s*needs\.pr-fast-gate\.outputs\.run_e_checks\s*\}\}\s*$",
            "build-and-test-macos env missing RUN_E_CHECKS: ${{ needs.pr-fast-gate.outputs.run_e_checks }}",
        )
        linux_script = assert_aggregator_wiring(
            "fsopen-linux",
            {
                "static-checks-linux": "RES_STATIC",
                "portable-tests-linux": "RES_PORTABLE",
                "tsan-linux": "RES_TSAN",
                "fsopen-core-linux": "RES_FSOPEN",
                "quickpack-linux": "RES_QPK",
                "quickpack-projects-linux": "RES_QPK_PROJECTS",
            },
        )

        def run_agg(script: str, env_vars: dict[str, str]) -> int:
            return subprocess.run(
                ["bash", "-eo", "pipefail", "-c", script],
                env={"PATH": "/usr/bin:/bin", **env_vars},
                capture_output=True,
                text=True,
                check=False,
            ).returncode

        base_mac = {
            "EVENT_NAME": "pull_request",
            "RES_PLAN": "success",
            "RUN_BUILDS": "true",
            "RUN_MACOS": "false",
            "BATCH_TREE_VERIFIED": "false",
            "PARITY_SCOPE": "scoped",
            "GPU_TEST_SCOPE": "scoped",
            "RES_ROUTE": "skipped",
            "RES_SEED": "skipped",
            "RES_MACOS_CI": "skipped",
            "RES_AIR_EQUIV": "skipped",
            "RES_QUICKTOK": "skipped",
            "RES_FAST_GATE": "success",
            "RUN_E_CHECKS": "true",
        }
        pr_skip_pkg_mac = {
            **base_mac,
            "RUN_E_CHECKS": "false",
        }
        docs_mac = {
            **pr_skip_pkg_mac,
            "RUN_BUILDS": "false",
            "RES_ROUTE": "skipped",
            "RES_SEED": "skipped",
            "RES_MACOS_CI": "skipped",
            "RES_AIR_EQUIV": "skipped",
            "RES_QUICKTOK": "skipped",
        }
        push_mac = {
            **base_mac,
            "EVENT_NAME": "push",
            "RUN_MACOS": "true",
            "PARITY_SCOPE": "full",
            "GPU_TEST_SCOPE": "full",
            "RES_ROUTE": "success",
            "RES_SEED": "success",
            "RES_MACOS_CI": "success",
            "RES_AIR_EQUIV": "success",
            "RES_QUICKTOK": "success",
            "RES_FAST_GATE": "skipped",
            "RUN_E_CHECKS": "",
        }
        push_batch_verified_mac = {
            **push_mac,
            "RUN_BUILDS": "false",
            "RUN_MACOS": "false",
            "BATCH_TREE_VERIFIED": "true",
            "RES_ROUTE": "skipped",
            "RES_SEED": "skipped",
            "RES_MACOS_CI": "skipped",
            "RES_AIR_EQUIV": "skipped",
            "RES_QUICKTOK": "skipped",
        }
        pr_batch_verified_mac = {
            **base_mac,
            "RUN_BUILDS": "false",
            "BATCH_TREE_VERIFIED": "true",
            "PARITY_SCOPE": "full",
            "GPU_TEST_SCOPE": "full",
            "RES_ROUTE": "skipped",
            "RES_SEED": "skipped",
            "RES_MACOS_CI": "skipped",
            "RES_AIR_EQUIV": "skipped",
            "RES_QUICKTOK": "skipped",
        }
        merge_group_mac = {**push_mac, "EVENT_NAME": "merge_group"}

        # Happy paths: PR with package-graph run, PR with package-graph skip, docs-only PR,
        # push, batch-verified push, merge_group.
        self.assertEqual(run_agg(macos_script, base_mac), 0)
        self.assertEqual(run_agg(macos_script, pr_skip_pkg_mac), 0)
        self.assertEqual(run_agg(macos_script, docs_mac), 0)
        # A pull request never reuses a tree by itself: only the batch verdict step can make its rerun green.
        self.assertNotEqual(run_agg(macos_script, pr_batch_verified_mac), 0)
        self.assertEqual(run_agg(macos_script, push_mac), 0)
        self.assertEqual(run_agg(macos_script, push_batch_verified_mac), 0)
        self.assertEqual(run_agg(macos_script, merge_group_mac), 0)
        self.assertEqual(run_agg(macos_script, {**push_batch_verified_mac, "EVENT_NAME": "schedule"}), 0)

        # Only a full Mac run, or a tree a green batch already tested, may report the required check name. GitHub counts a
        # skipped required check as passed, so the job must always run.
        self.assertIn(
            "    name: ${{ (github.event_name != 'pull_request' || github.run_attempt > 1"
            " || needs.ci-plan.outputs.docs_only == 'true')"
            " && 'build-and-test-macos' || 'macOS tests run in the merge batch' }}\n",
            macos_body,
        )
        self.assertRegex(macos_body, r"(?m)^    if: \$\{\{ always\(\) \}\}$")
        # On a rerun of a pull request (docs-only apart) the batch verdict must run first and can fail the job.
        cond = "github.event_name == 'pull_request' && github.run_attempt > 1 && needs.ci-plan.outputs.docs_only != 'true'"
        self.assertEqual(macos_body.count("        if: ${{ " + cond + " }}\n"), 2)
        self.assertIn("--pr-batch-verdict", macos_body)
        self.assertNotIn("continue-on-error", macos_body)
        self.assertLess(macos_body.index("--pr-batch-verdict"), macos_body.index("Require every planned macOS"))
        # A pull request must not run a Mac job, and every other event must not drop it.
        self.assertNotEqual(run_agg(macos_script, {**base_mac, "RUN_MACOS": "true"}), 0)
        for bad in ("false", "", "maybe"):
            self.assertNotEqual(run_agg(macos_script, {**push_mac, "RUN_MACOS": bad}), 0)
            self.assertNotEqual(
                run_agg(
                    macos_script,
                    {**push_mac, "RUN_MACOS": bad, "RES_ROUTE": "skipped", "RES_SEED": "skipped", "RES_MACOS_CI": "skipped",
                     "RES_AIR_EQUIV": "skipped", "RES_QUICKTOK": "skipped"},
                ),
                0,
            )

        # Non-PR events must fail closed if parity_scope or gpu_test_scope is not `full`,
        # or if batch_tree_verified is true on non-push/non-PR, or if batch_tree_verified=true with run_builds=true,
        # or if run_builds=false without batch_tree_verified=true.
        self.assertNotEqual(run_agg(macos_script, {**push_mac, "PARITY_SCOPE": "scoped"}), 0)
        self.assertNotEqual(run_agg(macos_script, {**push_mac, "GPU_TEST_SCOPE": "scoped"}), 0)
        self.assertNotEqual(run_agg(macos_script, {**merge_group_mac, "PARITY_SCOPE": "scoped"}), 0)
        self.assertNotEqual(run_agg(macos_script, {**base_mac, "PARITY_SCOPE": ""}), 0)
        self.assertNotEqual(run_agg(macos_script, {**base_mac, "GPU_TEST_SCOPE": "bogus"}), 0)
        self.assertNotEqual(run_agg(macos_script, {**push_batch_verified_mac, "EVENT_NAME": "merge_group"}), 0)
        self.assertNotEqual(run_agg(macos_script, {**push_batch_verified_mac, "BATCH_TREE_VERIFIED": "false"}), 0)
        self.assertNotEqual(run_agg(macos_script, {**base_mac, "BATCH_TREE_VERIFIED": "true"}), 0)
        self.assertNotEqual(run_agg(macos_script, {**pr_batch_verified_mac, "RES_FAST_GATE": "skipped"}), 0)
        self.assertNotEqual(run_agg(macos_script, {**pr_batch_verified_mac, "RES_MACOS_CI": "failure"}), 0)
        self.assertNotEqual(run_agg(macos_script, {**base_mac, "BATCH_TREE_VERIFIED": ""}), 0)

        # ci-plan / macOS build parts fail-closed checks.
        self.assertNotEqual(run_agg(macos_script, {**docs_mac, "EVENT_NAME": "push"}), 0)
        self.assertNotEqual(run_agg(macos_script, {**docs_mac, "RES_PLAN": "failure"}), 0)
        self.assertNotEqual(run_agg(macos_script, {**base_mac, "RUN_BUILDS": ""}), 0)
        for bad in ("failure", "cancelled", "success", ""):
            self.assertNotEqual(run_agg(macos_script, {**base_mac, "RES_ROUTE": bad}), 0)
            self.assertNotEqual(run_agg(macos_script, {**base_mac, "RES_SEED": bad}), 0)
            self.assertNotEqual(run_agg(macos_script, {**base_mac, "RES_MACOS_CI": bad}), 0)
        for bad in ("failure", "cancelled", "skipped", ""):
            self.assertNotEqual(run_agg(macos_script, {**push_mac, "RES_ROUTE": bad}), 0)
            self.assertNotEqual(run_agg(macos_script, {**push_mac, "RES_SEED": bad}), 0)
            for part in ("RES_MACOS_CI", "RES_AIR_EQUIV", "RES_QUICKTOK"):
                self.assertNotEqual(run_agg(macos_script, {**push_mac, part: bad}), 0)
            self.assertNotEqual(run_agg(macos_script, {**merge_group_mac, "RES_MACOS_CI": bad}), 0)
        for bad in ("failure", "cancelled", "success", ""):
            self.assertNotEqual(run_agg(macos_script, {**docs_mac, "RES_ROUTE": bad}), 0)
            self.assertNotEqual(run_agg(macos_script, {**docs_mac, "RES_MACOS_CI": bad}), 0)

        # pr-fast-gate fail-closed checks (PR must succeed; non-PR must be skipped).
        for bad in ("failure", "cancelled", "skipped", ""):
            self.assertNotEqual(run_agg(macos_script, {**base_mac, "RES_FAST_GATE": bad}), 0)
            self.assertNotEqual(run_agg(macos_script, {**docs_mac, "RES_FAST_GATE": bad}), 0)
        for bad in ("", "maybe"):
            self.assertNotEqual(run_agg(macos_script, {**base_mac, "RUN_E_CHECKS": bad}), 0)
        for bad in ("failure", "cancelled", "success", ""):
            self.assertNotEqual(run_agg(macos_script, {**push_mac, "RES_FAST_GATE": bad}), 0)

        base_lin = {
            "EVENT_NAME": "pull_request",
            "RES_PLAN": "success",
            "RUN_BUILDS": "true",
            "BATCH_TREE_VERIFIED": "false",
            "RUN_LINUX_QPK": "true",
            "RUN_LINUX_FSOPEN": "true",
            "RUN_LINUX_TSAN": "true",
            "RES_STATIC": "success",
            "RES_PORTABLE": "success",
            "RES_TSAN": "success",
            "RES_FSOPEN": "success",
            "RES_QPK": "success",
            "RES_QPK_PROJECTS": "success",
        }
        scoped_lin = {
            **base_lin,
            "RUN_LINUX_QPK": "false",
            "RUN_LINUX_FSOPEN": "false",
            "RUN_LINUX_TSAN": "false",
            "RES_TSAN": "skipped",
            "RES_FSOPEN": "skipped",
            "RES_QPK": "skipped",
            "RES_QPK_PROJECTS": "skipped",
        }
        docs_lin = {
            **scoped_lin,
            "RUN_BUILDS": "false",
            "RES_STATIC": "skipped",
            "RES_PORTABLE": "skipped",
        }
        pr_batch_verified_lin = {
            **docs_lin,
            "BATCH_TREE_VERIFIED": "true",
        }
        push_batch_verified_lin = {
            **docs_lin,
            "EVENT_NAME": "push",
            "BATCH_TREE_VERIFIED": "true",
        }
        self.assertEqual(run_agg(linux_script, base_lin), 0)
        self.assertEqual(run_agg(linux_script, scoped_lin), 0)
        self.assertEqual(run_agg(linux_script, docs_lin), 0)
        self.assertNotEqual(run_agg(linux_script, pr_batch_verified_lin), 0)
        self.assertEqual(run_agg(linux_script, push_batch_verified_lin), 0)
        self.assertNotEqual(run_agg(linux_script, {**base_lin, "BATCH_TREE_VERIFIED": "true"}), 0)
        # Non-PR events with run_builds=true must fail closed if any RUN_LINUX_* flag is false.
        self.assertNotEqual(run_agg(linux_script, {**scoped_lin, "EVENT_NAME": "push"}), 0)
        self.assertNotEqual(run_agg(linux_script, {**scoped_lin, "EVENT_NAME": "merge_group"}), 0)
        self.assertNotEqual(run_agg(linux_script, {**base_lin, "RUN_LINUX_QPK": ""}), 0)
        self.assertNotEqual(run_agg(linux_script, {**scoped_lin, "RES_QPK": "failure"}), 0)
        self.assertNotEqual(run_agg(linux_script, {**docs_lin, "EVENT_NAME": "push"}), 0)
        self.assertNotEqual(run_agg(linux_script, {**push_batch_verified_lin, "EVENT_NAME": "merge_group"}), 0)
        self.assertNotEqual(run_agg(linux_script, {**docs_lin, "RES_PLAN": "cancelled"}), 0)
        self.assertNotEqual(run_agg(linux_script, {**base_lin, "RUN_BUILDS": ""}), 0)
        for bad in ("failure", "cancelled", "skipped", ""):
            self.assertNotEqual(run_agg(linux_script, {**base_lin, "RES_STATIC": bad}), 0)
            self.assertNotEqual(run_agg(linux_script, {**base_lin, "RES_PORTABLE": bad}), 0)
            self.assertNotEqual(run_agg(linux_script, {**base_lin, "RES_TSAN": bad}), 0)
            self.assertNotEqual(run_agg(linux_script, {**base_lin, "RES_QPK": bad}), 0)

    def test_08_ci_yml_wires_all_skippable_jobs_and_pr_fast_gate_docs_only(self) -> None:
        ci_text = CI_YML.read_text(encoding="utf-8")

        def job_body(job_id: str) -> str:
            m = re.search(rf"(?ms)^  {re.escape(job_id)}:\n(.*?)(?=^  [a-zA-Z0-9_-]+:\n|\Z)", ci_text)
            self.assertIsNotNone(m, f"{job_id} missing from ci.yml")
            assert m is not None
            return m.group(1)

        skippable = (
            "route",
            "seed-mlx-wheel",
            "macos-ci",
            "air-equiv",
            "quicktok",
            "static-checks-linux",
            "portable-tests-linux",
            "tsan-linux",
            "fsopen-core-linux",
            "quickpack-linux",
            "quickpack-projects-linux",
            "mg1-selftests",
        )
        for job_id in skippable:
            with self.subTest(job_id=job_id):
                body = job_body(job_id)
                m_needs = re.search(r"(?m)^\s+needs:\s*\[([^\]]+)\]", body)
                self.assertIsNotNone(m_needs, f"{job_id} missing needs:")
                assert m_needs is not None
                needs = {tok.strip() for tok in m_needs.group(1).split(",")}
                self.assertIn("ci-plan", needs, f"{job_id} must depend on ci-plan")
                flag = "run_macos" if job_id in ("route", "seed-mlx-wheel", "macos-ci", "air-equiv", "quicktok") else "run_builds"
                self.assertRegex(
                    body,
                    rf"(?m)^\s+if:.*needs\.ci-plan\.outputs\.{flag}\s*==\s*'true'",
                    f"{job_id} if: must gate on needs.ci-plan.outputs.{flag} == 'true'",
                )

        fast_body = job_body("pr-fast-gate")
        self.assertRegex(
            fast_body,
            r"(?m)^\s+CI_DOCS_ONLY:\s*\$\{\{\s*needs\.ci-plan\.outputs\.docs_only\s*\}\}\s*$",
            "pr-fast-gate must bind CI_DOCS_ONLY directly to needs.ci-plan.outputs.docs_only",
        )

    def test_09_git_diff_and_grep_errors_fail_closed_with_rc_2(self) -> None:
        # Non-existent 40-hex SHAs must fail closed with rc=2 (never silently treat as empty diff).
        res_diff = self._run(
            "--repo", str(REPO_ROOT),
            "--event", "pull_request",
            "--base", "0" * 40,
            "--head", "1" * 40,
        )
        self.assertEqual(res_diff.returncode, 2, res_diff.stdout + res_diff.stderr)
        self.assertIn("ERROR", res_diff.stderr)

        # Non-git directory causes `git grep` to fail -> must fail closed with rc=2.
        with tempfile.TemporaryDirectory() as td:
            res_grep = self._run(
                "--repo", td,
                "--event", "pull_request",
                "--changed-files-stdin",
                stdin_text="docs/" + "unreferenced-design-note-example.md\n",
            )
            self.assertEqual(res_grep.returncode, 2, res_grep.stdout + res_grep.stderr)
            self.assertIn("ERROR", res_grep.stderr)

    def test_10_case_sensitive_extensions_and_dot_slash_normalization(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            repo = pathlib.Path(td) / "repo"
            env = _init_git_repo(repo)
            (repo / "docs").mkdir()
            (repo / "docs" / "note.md").write_text("v1\n", encoding="utf-8")
            _commit_all(repo, "init", env)

            # Case-sensitive extensions: uppercase .MD / .PNG are NOT treated as docs-only.
            self.assertFalse(self._decide(["docs/UPPER.MD"], repo=repo)["docs_only"])
            self.assertFalse(self._decide(["docs/UPPER.PNG"], repo=repo)["docs_only"])
            # Leading `./` (including repeated `././`) normalizes identically to canonical path.
            self.assertTrue(self._decide(["./docs/note.md"], repo=repo)["docs_only"])
            self.assertTrue(self._decide(["././docs/note.md"], repo=repo)["docs_only"])
            self.assertFalse(self._decide(["./packages/quickdevice/README.md"], repo=repo)["docs_only"])
            self.assertFalse(self._decide(["./src/notes.md"], repo=repo)["docs_only"])
            # Live repo referenced doc with `./` prefix still runs builds.
            self.assertFalse(self._decide(["./docs/" + "ENVIRONMENT.md"])["docs_only"])

    def test_11_scoped_kernel_and_package_prs_narrow_parity_and_gpu_tests(self) -> None:
        # Non-GPU package PR (quickpack/quickserve only) -> smoke-only parity + smoke GPU filter.
        qpk = self._decide(["packages/quickpack/src/main.zig", "packages/quickserve/src/tests.zig"])
        self.assertEqual(qpk["parity_scope"], "scoped")
        self.assertEqual(qpk["parity_exports"], [])
        self.assertEqual(qpk["gpu_test_scope"], "scoped")
        self.assertEqual(qpk["gpu_test_filters"], ["gpu_tests.device_nax.test."])

        # SDPA kernel PR -> scoped to SDPA exports + SDPA GPU filters.
        sdpa = self._decide(["packages/groups/ops/kernels/qs_mlx_steel_attention_nax.metal", "src/mlx_nax_sdpa.zig"])
        self.assertEqual(sdpa["parity_scope"], "scoped")
        self.assertIn("mlx_fast_scaled_dot_product_attention", sdpa["parity_exports"])
        self.assertNotIn("mlx_matmul", sdpa["parity_exports"])
        self.assertEqual(sdpa["gpu_test_scope"], "scoped")
        self.assertIn("gpu_tests.sdpa.test.", sdpa["gpu_test_filters"])

        # Softmax kernel PR -> scoped to norm family.
        sm = self._decide(["packages/groups/ops/kernels/qs_mlx_softmax.metal"])
        self.assertEqual(sm["parity_scope"], "scoped")
        self.assertIn("mlx_softmax_axis", sm["parity_exports"])
        self.assertIn("gpu_tests.norm_reduce.test.", sm["gpu_test_filters"])

    def test_12_unmapped_kernel_shared_headers_and_core_paths_fail_closed_full(self) -> None:
        # #1427 acceptance criterion: a changed kernel without a mapped row, shared headers,
        # core runtime paths, and packages imported by core src/ (quickdevice, quickformats,
        # fsopen, qsyaml, qslifecycle) MUST run the full set.
        must_full = [
            "packages/groups/ops/kernels/qs_mlx_brand_new_unmapped.metal",
            "packages/groups/elem/kernels/qs_unknown_op.qk.hpp",
            "packages/mlx_stock_metal/mlx/backend/metal/kernels/bf16.h",
            "packages/mlx_stock_metal/mlx/backend/metal/kernels/utils.h",
            "packages/groups/common/include/qs_kernel.h",
            "packages/quickdevice/src/capability.zig",
            "packages/quickformats/src/root.zig",
            "packages/fsopen/src/fsopen.zig",
            "packages/qsyaml/src/qsyaml.zig",
            "packages/qslifecycle/src/root.zig",
            "src/encoder.zig",
            "src/buffer.zig",
            "src/device.zig",
            "src/backend/backend.zig",
            "scripts/ci/ci-path-router.py",
            ".github/workflows/ci.yml",
            "scripts/qs_aot.zig",
        ]
        for path in must_full:
            with self.subTest(path=path):
                plan = self._decide([path])
                self.assertEqual(plan["parity_scope"], "full", plan)
                self.assertEqual(plan["gpu_test_scope"], "full", plan)

        # Even a mapped kernel fails closed to full on push / merge_group.
        for event in ("push", "merge_group"):
            plan = self._decide(["packages/groups/ops/kernels/qs_mlx_softmax.metal"], event=event)
            self.assertEqual(plan["parity_scope"], "full")
            self.assertEqual(plan["gpu_test_scope"], "full")

    def test_13_hub_file_diff_scoping_and_fail_closed(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            repo = pathlib.Path(td) / "repo"
            env = _init_git_repo(repo)
            (repo / "src" / "mlx_compat").mkdir(parents=True)
            (repo / "scripts" / "abi").mkdir(parents=True)
            (repo / "src" / "mlx_compat" / "exports.zig").write_text(
                'pub const exports = .{ "mlx_fast_scaled_dot_product_attention", "mlx_softmax_axis" };\n',
                encoding="utf-8",
            )
            (repo / "scripts" / "abi" / "cases").mkdir(parents=True)
            (repo / "scripts" / "abi" / "forms").mkdir(parents=True)
            (repo / "scripts" / "abi" / "known-red").mkdir(parents=True)
            (repo / "scripts" / "abi" / "cases" / "sdpa.tsv").write_text(
                "id\texports\tform\tparam\tdtype\tshape\tseeds\n"
                "attention.bf16\tmlx_fast_scaled_dot_product_attention\tsdpa\t-\tbfloat16\t1x1x5x64\t1,2,3\n",
                encoding="utf-8",
            )
            (repo / "scripts" / "abi" / "cases" / "norm.tsv").write_text(
                "id\texports\tform\tparam\tdtype\tshape\tseeds\n"
                "mlx_softmax_axis\tmlx_softmax_axis\taxis\t-\tfloat32\t2x17\t1\n",
                encoding="utf-8",
            )
            (repo / "src" / "ops.zig").write_text(
                "pub fn sdpaMlxBf16Map() void {\n"
                "    const x = 1;\n"
                "    _ = x;\n"
                "}\n"
                "pub fn dispatchInferenceAlloc() void {\n"
                "    const y = 1;\n"
                "    _ = y;\n"
                "}\n",
                encoding="utf-8",
            )
            (repo / "scripts" / "abi" / "forms" / "sdpa.c").write_text(
                "// FORM: sdpa seeds=3 rank=4..4 param=-\n"
                "static void f_sdpa(const row *r) {\n"
                "    (void)r;\n"
                "}\n",
                encoding="utf-8",
            )
            (repo / "scripts" / "abi" / "parity.c").write_text(
                '#include "forms.inc"\n'
                "int main(void) {\n"
                "    return 0;\n"
                "}\n",
                encoding="utf-8",
            )
            base_sha = _commit_all(repo, "base", env)

            # Edit inside sdpaMlxBf16Map + forms/sdpa.c + add a new cases/sdpa_extra.tsv -> scoped!
            (repo / "src" / "ops.zig").write_text(
                "pub fn sdpaMlxBf16Map() void {\n"
                "    const x = 2;\n"
                "    _ = x;\n"
                "}\n"
                "pub fn dispatchInferenceAlloc() void {\n"
                "    const y = 1;\n"
                "    _ = y;\n"
                "}\n",
                encoding="utf-8",
            )
            (repo / "scripts" / "abi" / "forms" / "sdpa.c").write_text(
                "// FORM: sdpa seeds=3 rank=4..4 param=-\n"
                "static void f_sdpa(const row *r) {\n"
                "    int k = 1; (void)k; (void)r;\n"
                "}\n",
                encoding="utf-8",
            )
            (repo / "scripts" / "abi" / "cases" / "sdpa_extra.tsv").write_text(
                "id\texports\tform\tparam\tdtype\tshape\tseeds\n"
                "attention.extra\tmlx_fast_scaled_dot_product_attention\tsdpa\t-\tbfloat16\t1x1x5x64\t1,2,3\n",
                encoding="utf-8",
            )
            scoped_sha = _commit_all(repo, "scoped sdpa edit", env)
            res_ok = self._run(
                "--repo", str(repo), "--event", "pull_request",
                "--base", base_sha, "--head", scoped_sha, "--json",
            )
            self.assertEqual(res_ok.returncode, 0, res_ok.stderr)
            d_ok = json.loads(res_ok.stdout)
            self.assertEqual(d_ok["parity_scope"], "scoped", d_ok)
            self.assertEqual(d_ok["parity_exports"], ["mlx_fast_scaled_dot_product_attention"])
            self.assertIn("gpu_tests.sdpa.test.", d_ok["gpu_test_filters"])

            # Edit inside shared dispatchInferenceAlloc -> MUST fail closed to full!
            (repo / "src" / "ops.zig").write_text(
                "pub fn sdpaMlxBf16Map() void {\n"
                "    const x = 2;\n"
                "    _ = x;\n"
                "}\n"
                "pub fn dispatchInferenceAlloc() void {\n"
                "    const y = 2;\n"
                "    _ = y;\n"
                "}\n",
                encoding="utf-8",
            )
            shared_sha = _commit_all(repo, "shared helper edit", env)
            res_shared = self._run(
                "--repo", str(repo), "--event", "pull_request",
                "--base", base_sha, "--head", shared_sha, "--json",
            )
            self.assertEqual(res_shared.returncode, 0, res_shared.stderr)
            d_shared = json.loads(res_shared.stdout)
            self.assertEqual(d_shared["parity_scope"], "full", d_shared)
            self.assertEqual(d_shared["gpu_test_scope"], "full", d_shared)

            # Edit inside parity.c main() -> MUST fail closed to full!
            (repo / "src" / "ops.zig").write_text(
                "pub fn sdpaMlxBf16Map() void {\n"
                "    const x = 2;\n"
                "    _ = x;\n"
                "}\n"
                "pub fn dispatchInferenceAlloc() void {\n"
                "    const y = 1;\n"
                "    _ = y;\n"
                "}\n",
                encoding="utf-8",
            )
            (repo / "scripts" / "abi" / "parity.c").write_text(
                '#include "forms.inc"\n'
                "int main(void) {\n"
                "    return 1;\n"
                "}\n",
                encoding="utf-8",
            )
            harness_sha = _commit_all(repo, "harness main edit", env)
            res_h = self._run(
                "--repo", str(repo), "--event", "pull_request",
                "--base", base_sha, "--head", harness_sha, "--json",
            )
            self.assertEqual(res_h.returncode, 0, res_h.stderr)
            self.assertEqual(json.loads(res_h.stdout)["parity_scope"], "full")

    def test_14_live_repo_kernel_map_integrity(self) -> None:
        import importlib.util
        spec = importlib.util.spec_from_file_location("ci_path_router", ROUTER)
        assert spec and spec.loader
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)

        # No stale kernel paths or GPU test files.
        stale_k = [p for p in mod.KERNEL_PATH_EXACT if not (REPO_ROOT / p).is_file()]
        self.assertEqual(stale_k, [], f"stale KERNEL_PATH_EXACT entries: {stale_k}")
        stale_t = [p for p in mod.GPU_TEST_FILE_MAP if not (REPO_ROOT / p).is_file()]
        self.assertEqual(stale_t, [], f"stale GPU_TEST_FILE_MAP entries: {stale_t}")

        # Every family's exports exist in exports.zig and appear in parity-cases.tsv.
        native = mod._load_native_exports(REPO_ROOT, None)
        _, table_exps = mod._load_parity_table_info(REPO_ROOT, None)
        for fam, entry in mod.FAMILIES.items():
            self.assertTrue(entry["exports"], f"family {fam} has no exports")
            missing_nat = sorted(set(entry["exports"]) - native)
            self.assertEqual(missing_nat, [], f"family {fam} exports not in exports.zig: {missing_nat}")
            self.assertTrue(set(entry["exports"]) & table_exps, f"family {fam} has no rows in parity-cases.tsv")

        # Symbol classifier collision guards (review #1436):
        self.assertIsNone(mod._classify_zig_symbol("computeOuterAxisInner"))
        self.assertEqual(mod._classify_zig_symbol("mlx_outer"), ("matmul",))
        self.assertEqual(mod._classify_zig_symbol("mlx_maximum"), ("elem_unary_binary",))
        self.assertEqual(mod._classify_zig_symbol("mlx_minimum"), ("elem_unary_binary",))
        self.assertEqual(mod._classify_zig_symbol("mlx_max_axis"), ("reduce",))

    def test_15_ci_yml_and_nax_trigger_wire_scopes_and_batch_branch(self) -> None:
        ci_text = CI_YML.read_text(encoding="utf-8")
        self.assertIn("'ci-batch/**'", ci_text)
        for out_key in ("batch_tree_verified", "parity_scope", "parity_exports", "parity_rows", "gpu_test_scope", "gpu_test_filters"):
            self.assertIn(f"steps.plan.outputs.{out_key}", ci_text)
            self.assertIn(f"needs.ci-plan.outputs.{out_key}", ci_text)
        nax_text = (REPO_ROOT / ".github" / "workflows" / "gpu-nax-trigger.yml").read_text(encoding="utf-8")
        self.assertIn("'ci-batch/**'", nax_text)
        self.assertIn("quicksilver/gpu-nax-batch", nax_text)
        self.assertIn("--check-batch-tree", nax_text)

    def test_16_match_verified_batch_run_identical_tree_and_fail_closed(self) -> None:
        import importlib.util
        spec = importlib.util.spec_from_file_location("ci_path_router", ROUTER)
        assert spec and spec.loader
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)

        tree = "a" * 40
        other_tree = "b" * 40
        bsha = "c" * 40
        good_runs = {
            "workflow_runs": [{
                "id": 999,
                "event": "push",
                "conclusion": "success",
                "head_branch": "ci-batch/20261223T140000Z-1-1",
                "head_sha": bsha,
                "head_commit": {"tree_id": tree},
            }]
        }
        good_jobs = lambda _rid: {"jobs": [
            {"name": "build-and-test-macos", "conclusion": "success"},
            {"name": "fsopen Linux tests", "conclusion": "success"},
        ]}
        good_statuses = lambda _sha: [{"context": "quicksilver/gpu-nax-batch", "state": "success"}]

        ok, why = mod.match_verified_batch_run(tree, good_runs, good_jobs, good_statuses)
        self.assertTrue(ok, why)
        self.assertIn("ci-batch/", why)

        # Fail closed on tree mismatch, non-batch branch, missing job, failed NAX status, or missing API data.
        self.assertFalse(mod.match_verified_batch_run(other_tree, good_runs, good_jobs, good_statuses)[0])
        non_batch = {"workflow_runs": [{**good_runs["workflow_runs"][0], "head_branch": "main"}]}
        self.assertFalse(mod.match_verified_batch_run(tree, non_batch, good_jobs, good_statuses)[0])
        bad_jobs = lambda _rid: {"jobs": [{"name": "build-and-test-macos", "conclusion": "success"}]}
        self.assertFalse(mod.match_verified_batch_run(tree, good_runs, bad_jobs, good_statuses)[0])
        bad_nax = lambda _sha: [{"context": "quicksilver/gpu-nax-batch", "state": "pending"}]
        self.assertFalse(mod.match_verified_batch_run(tree, good_runs, good_jobs, bad_nax)[0])
        self.assertFalse(mod.match_verified_batch_run(tree, None, good_jobs, good_statuses)[0])

        # decide() sets run_builds=false ONLY on push with batch_tree_verified=True.
        p_ok = mod.decide(REPO_ROOT, "push", [], ["HEAD"], batch_tree_verified=True, batch_reason="ok")
        self.assertFalse(p_ok["run_builds"])
        self.assertTrue(p_ok["batch_tree_verified"])
        self.assertEqual(p_ok["outputs"]["batch_tree_verified"], "true")
        self.assertEqual(p_ok["outputs"]["run_builds"], "false")

        # Never skips on merge_group even if batch_tree_verified=True.
        mg = mod.decide(REPO_ROOT, "merge_group", [], ["HEAD"], batch_tree_verified=True, batch_reason="ok")
        self.assertTrue(mg["run_builds"])
        self.assertFalse(mg["batch_tree_verified"])

    def test_17_edited_mlx_exports_go_straight_to_parity_exports_or_fail_closed(self) -> None:
        # Regression test for PR #1436 review finding: editing mlx_maximum, mlx_minimum,
        # mlx_cumsum_axis, mlx_cumprod_axis, mlx_linspace_endpoint, or an unmapped mlx_*
        # helper in src/mlx_compat/mlx.zig MUST either include that exact export in
        # parity_exports or fail closed to full (never misroute to another family).
        with tempfile.TemporaryDirectory() as td:
            repo = pathlib.Path(td) / "repo"
            env = _init_git_repo(repo)
            (repo / "src" / "mlx_compat").mkdir(parents=True)
            (repo / "scripts" / "abi").mkdir(parents=True)
            (repo / "src" / "mlx_compat" / "exports.zig").write_text(
                'pub const exports = .{\n'
                '  "mlx_maximum",\n'
                '  "mlx_minimum",\n'
                '  "mlx_cumsum_axis",\n'
                '  "mlx_cumprod_axis",\n'
                '  "mlx_linspace",\n'
                '  "mlx_no_rows_export",\n'
                '};\n',
                encoding="utf-8",
            )
            (repo / "scripts" / "abi" / "parity-cases.tsv").write_text(
                "id\texports\tform\tparam\tdtype\tshape\tseeds\n"
                "mlx_maximum\tmlx_maximum\tbinary\t-\tfloat32\t2x17\t1,2\n"
                "mlx_minimum\tmlx_minimum\tbinary\t-\tfloat32\t2x17\t1,2\n"
                "mlx_cumsum_axis\tmlx_cumsum_axis\tcumsum_axis\t-\tfloat32\t2x17\t1\n"
                "mlx_cumprod_axis\tmlx_cumprod_axis\tcumprod_axis\t0\tfloat32\t2x17\t1\n"
                "mlx_linspace\tmlx_linspace\tlinspace\t0\tfloat32\t17\t-\n",
                encoding="utf-8",
            )
            base_mlx = (
                "pub fn mlx_maximum() i32 { return 5; }\n"
                "pub fn mlx_minimum() i32 { return 6; }\n"
                "pub fn mlx_cumsum_axis() i32 { return 1; }\n"
                "pub fn mlx_cumprod_axis() i32 { return 1; }\n"
                "pub fn mlx_linspace_endpoint() i32 { return 1; }\n"
                "pub fn mlx_fast_gated_delta_update() i32 { return 1; }\n"
                "pub fn mlx_no_rows_export() i32 { return 1; }\n"
            )
            (repo / "src" / "mlx_compat" / "mlx.zig").write_text(base_mlx, encoding="utf-8")
            base_sha = _commit_all(repo, "base", env)

            # 1. Mutant in mlx_maximum (5 -> 6): MUST include mlx_maximum in parity_exports!
            #    (Also check mlx_minimum, mlx_cumsum_axis, mlx_cumprod_axis, mlx_linspace_endpoint.)
            for old_line, new_line, want_exp in [
                ("pub fn mlx_maximum() i32 { return 5; }", "pub fn mlx_maximum() i32 { return 6; }", "mlx_maximum"),
                ("pub fn mlx_minimum() i32 { return 6; }", "pub fn mlx_minimum() i32 { return 5; }", "mlx_minimum"),
                ("pub fn mlx_cumsum_axis() i32 { return 1; }", "pub fn mlx_cumsum_axis() i32 { return 2; }", "mlx_cumsum_axis"),
                ("pub fn mlx_cumprod_axis() i32 { return 1; }", "pub fn mlx_cumprod_axis() i32 { return 2; }", "mlx_cumprod_axis"),
                ("pub fn mlx_linspace_endpoint() i32 { return 1; }", "pub fn mlx_linspace_endpoint() i32 { return 2; }", "mlx_linspace"),
            ]:
                with self.subTest(want_exp=want_exp):
                    (repo / "src" / "mlx_compat" / "mlx.zig").write_text(
                        base_mlx.replace(old_line, new_line, 1), encoding="utf-8"
                    )
                    head_sha = _commit_all(repo, f"edit {want_exp}", env)
                    res = self._run(
                        "--repo", str(repo), "--event", "pull_request",
                        "--base", base_sha, "--head", head_sha, "--json",
                    )
                    self.assertEqual(res.returncode, 0, res.stderr)
                    plan = json.loads(res.stdout)
                    self.assertEqual(plan["parity_scope"], "scoped", plan)
                    self.assertIn(want_exp, plan["parity_exports"], plan)

            # 2. Unmapped mlx_* helper (mlx_fast_gated_delta_update) and native export with 0 rows
            #    (mlx_no_rows_export) MUST fail closed to full!
            for old_line, new_line in [
                ("pub fn mlx_fast_gated_delta_update() i32 { return 1; }", "pub fn mlx_fast_gated_delta_update() i32 { return 2; }"),
                ("pub fn mlx_no_rows_export() i32 { return 1; }", "pub fn mlx_no_rows_export() i32 { return 2; }"),
            ]:
                with self.subTest(case=old_line):
                    (repo / "src" / "mlx_compat" / "mlx.zig").write_text(
                        base_mlx.replace(old_line, new_line, 1), encoding="utf-8"
                    )
                    head_sha = _commit_all(repo, "edit unmapped", env)
                    res = self._run(
                        "--repo", str(repo), "--event", "pull_request",
                        "--base", base_sha, "--head", head_sha, "--json",
                    )
                    self.assertEqual(res.returncode, 0, res.stderr)
                    plan = json.loads(res.stdout)
                    self.assertEqual(plan["parity_scope"], "full", plan)
                    self.assertEqual(plan["gpu_test_scope"], "full", plan)

    def test_18_docs_only_excludes_markdown_and_svg_refs(self) -> None:
        # #1440 regression: editing top-level docs/*.md linked only from other *.md / docs/*.svg
        # MUST be docs_only=true; genuinely code/workflow-checked docs MUST stay run_builds=true.
        docs_pr = [
            "docs/" "ARCHI" "TECTURE.md",
            "docs/" "EP" "IC.md",
            "docs/" "KERNEL-" "GROUPS.md",
            "docs/" "METAL-" "DESIGN.md",
            "docs/" "METAL-" "EP" "IC.md",
            "docs/" "QUICKPACK-" "DESIGN.md",
            "docs/" "sp" "ecs/" "kv-" "ownership.md",
        ]
        plan = self._decide(docs_pr)
        self.assertTrue(plan["docs_only"], plan)
        self.assertFalse(plan["run_builds"], plan)
        for k in ("run_linux_quickpack", "run_linux_fsopen", "run_linux_tsan", "run_linux_mg1"):
            self.assertEqual(plan["outputs"][k], "false", plan)

        for checked_doc in ("docs/" "ENVIRON" "MENT.md", "docs/" "YAML-" "SUBSET.md", "docs/" "QUICKPACK-" "SUPPORT.md"):
            with self.subTest(checked_doc=checked_doc):
                p = self._decide([checked_doc])
                self.assertFalse(p["docs_only"], p)
                self.assertTrue(p["run_builds"], p)

    def test_19_linux_job_scoping_and_kernel_globs(self) -> None:
        # 1-file kernel PR: scoped parity + skips heavy non-relevant Linux subsystem jobs.
        p_kern = self._decide(["packages/groups/elem/kernels/qs_mlx_compiled_extra.metal"])
        self.assertEqual(p_kern["parity_scope"], "scoped", p_kern)
        self.assertIn("mlx_compile", p_kern["parity_exports"], p_kern)
        self.assertFalse(p_kern["run_linux_quickpack"], p_kern)
        self.assertFalse(p_kern["run_linux_fsopen"], p_kern)
        self.assertFalse(p_kern["run_linux_tsan"], p_kern)
        self.assertFalse(p_kern["run_linux_mg1"], p_kern)

        # Stock-ported qs_mlx_* glob routing vs unmapped/future kernel fail-closed.
        p_sdpa = self._decide(["packages/groups/ops/kernels/qs_mlx_sdpa_d512_bf16.metal"])
        self.assertEqual(p_sdpa["parity_scope"], "scoped", p_sdpa)
        self.assertIn("mlx_fast_scaled_dot_product_attention", p_sdpa["parity_exports"], p_sdpa)
        for unmapped_k in (
            "packages/groups/ops/kernels/qs_mystery_unmapped.metal",
            "packages/groups/ops/kernels/qs_mlx_copy.metal",
            "packages/groups/ops/kernels/qs_mlx_random.metal",
            "packages/groups/ops/kernels/qs_mlx_sort.metal",
            "src/mlx_compat/stock_binary.zig",
            "src/mlx_compat/stock_unary.zig",
            "src/mlx_compat/stock_reduce.zig",
        ):
            with self.subTest(unmapped_k=unmapped_k):
                p_unk_k = self._decide([unmapped_k])
                self.assertEqual(p_unk_k["parity_scope"], "full", p_unk_k)

        # Runtime/residency PR -> runs tsan-linux, skips quickpack/fsopen/mg1.
        p_rt = self._decide(["src/residency_hold_tests.zig", "src/mlx_compat/mlx.zig"])
        self.assertTrue(p_rt["run_linux_tsan"], p_rt)
        self.assertFalse(p_rt["run_linux_quickpack"], p_rt)
        self.assertFalse(p_rt["run_linux_fsopen"], p_rt)
        self.assertFalse(p_rt["run_linux_mg1"], p_rt)

        # Packages linked into tsan-linux binaries (qsrv / core / registry / quickserve / quicktok) MUST run tsan-linux.
        for tsan_pkg in (
            "packages/quickdevice/src/cabi_error.zig",
            "packages/fsopen/src/fsopen.zig",
            "packages/qsyaml/src/qsyaml.zig",
            "packages/qsenv/src/qsenv.zig",
            "packages/quickpack/src/lookup.zig",
        ):
            with self.subTest(tsan_pkg=tsan_pkg):
                p_tp = self._decide([tsan_pkg])
                self.assertTrue(p_tp["run_linux_tsan"], p_tp)

        # Quickpack CLI PR (non-lookup) -> runs quickpack, skips tsan/fsopen/mg1.
        p_qpk = self._decide(["packages/quickpack/src/main.zig"])
        self.assertTrue(p_qpk["run_linux_quickpack"], p_qpk)
        self.assertFalse(p_qpk["run_linux_tsan"], p_qpk)
        self.assertFalse(p_qpk["run_linux_fsopen"], p_qpk)
        self.assertFalse(p_qpk["run_linux_mg1"], p_qpk)

        # Core/build/unknown path or push event -> fail-closed: all 4 Linux jobs run.
        for files, ev in (
            (["build.zig"], "pull_request"),
            (["unclassified/path.txt"], "pull_request"),
            (["packages/groups/ops/kernels/qs_mlx_sdpa_d512_bf16.metal"], "push"),
        ):
            with self.subTest(files=files, ev=ev):
                p = self._decide(files, event=ev)
                for k in ("run_linux_quickpack", "run_linux_fsopen", "run_linux_tsan", "run_linux_mg1"):
                    self.assertTrue(p[k], p)

    def test_20_all_workflow_zig_downloads_are_cached_and_bounded(self) -> None:
        wf_dir = REPO_ROOT / ".github" / "workflows"
        uncached: list[str] = []
        unbounded: list[str] = []
        for wf in sorted(wf_dir.glob("*.yml")):
            lines = wf.read_text(encoding="utf-8").splitlines()
            cur_job = None
            has_zig_fetch = False
            has_zig_cache = False
            cur_step_name = ""
            cur_step_timeout_10 = False

            def check_job() -> None:
                if cur_job and has_zig_fetch and not has_zig_cache:
                    uncached.append(f"{wf.name}:{cur_job}")

            for ln in lines:
                m = re.match(r"^  ([a-zA-Z0-9_-]+):\s*$", ln)
                if m and m.group(1) not in ("push", "pull_request", "workflow_dispatch", "merge_group", "schedule"):
                    check_job()
                    cur_job = m.group(1)
                    has_zig_fetch = False
                    has_zig_cache = False
                    cur_step_name = ""
                    cur_step_timeout_10 = False
                if cur_job:
                    ms = re.match(r"^\s+- name:\s*(.+)$", ln)
                    if ms:
                        cur_step_name = ms.group(1).strip()
                        cur_step_timeout_10 = False
                    if re.match(r"^\s+timeout-minutes:\s*10\s*$", ln):
                        cur_step_timeout_10 = True
                    if re.search(r'fetch-pinned\.sh"?\s+zig\b', ln):
                        has_zig_fetch = True
                        if not cur_step_timeout_10:
                            unbounded.append(f"{wf.name}:{cur_job}:{cur_step_name}")
                    if "zig_cache_dir" in ln:
                        has_zig_cache = True
            check_job()
        self.assertEqual(uncached, [], f"Workflow jobs downloading Zig without actions/cache: {uncached}")
        self.assertEqual(unbounded, [], f"Zig install steps missing timeout-minutes: 10: {unbounded}")

    def test_21_daily_schedule_and_macos_parity_split(self) -> None:
        p = self._decide([], event="schedule")
        self.assertTrue(p["run_builds"], p)
        self.assertEqual(p["parity_scope"], "full", p)
        self.assertEqual(p["gpu_test_scope"], "full", p)
        for k in ("run_linux_quickpack", "run_linux_fsopen", "run_linux_tsan", "run_linux_mg1"):
            self.assertTrue(p[k], p)
        ci_text = CI_YML.read_text(encoding="utf-8")
        self.assertIn("schedule:", ci_text)
        self.assertIn("--all-arms", ci_text)
        # The Mac suite runs for every full event and never for a pull request.
        self.assertEqual(p["outputs"]["run_macos"], "true", p)
        for ev in ("push", "merge_group"):
            self.assertEqual(self._decide([], event=ev)["outputs"]["run_macos"], "true")
        for files in (["src/ops.zig"], ["build.zig"], [], ["docs/x.md"]):
            self.assertEqual(self._decide(files, event="pull_request")["outputs"]["run_macos"], "false")
        # A scheduled run is skipped only when an earlier scheduled run passed on the same main commit.
        import importlib.util

        spec = importlib.util.spec_from_file_location("ci_path_router_mod21", ROUTER)
        assert spec and spec.loader
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        sha = "a" * 40
        good = {"id": 1, "event": "schedule", "conclusion": "success", "head_branch": "main", "head_sha": sha}
        self.assertTrue(mod.match_verified_scheduled_run(sha, {"workflow_runs": [good]})[0])
        for bad in ({"event": "push"}, {"conclusion": "cancelled"}, {"head_branch": "x"}, {"head_sha": "b" * 40}):
            self.assertFalse(mod.match_verified_scheduled_run(sha, {"workflow_runs": [{**good, **bad}]})[0])
        self.assertFalse(mod.match_verified_scheduled_run(sha, None)[0])
        self.assertFalse(mod.match_verified_scheduled_run("", {"workflow_runs": [good]})[0])
        self.assertIn("macos-ci macos_arm64 xcode-27", ci_text)
        self.assertIn("zig build lib precompile-metallibs -Doptimize=ReleaseFast -Dexport-mlx-abi=true", ci_text)
        self.assertIn("scripts/test-mg1-core-graph.sh --macos-only", ci_text)
        self.assertIn("packages/quickpack/src/store_policy_test.sh", ci_text)
        self.assertIn("check_jit_alive", ci_text)
        self.assertIn("trap cleanup_jit EXIT", ci_text)

    def test_22_verified_full_pr_reuse_on_ci_batch_and_fail_closed(self) -> None:
        import importlib.util

        spec = importlib.util.spec_from_file_location("ci_path_router_mod22", ROUTER)
        assert spec and spec.loader
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)

        tree = "a" * 40
        other_tree = "b" * 40
        pr_sha = "c" * 40
        repo_name = "quicksilver-ai/quicksilver"
        good_receipt = mod.format_plan_receipt("pull_request", tree, "full", "full", True)

        def make_jobs(
            gpu_names=("macOS GPU tests, bindings & backends", "macOS MLX ABI & parity"),
            overrides=None,
            heavy_dylib_conclusion="success",
        ):
            overrides = overrides or {}
            names = list(mod.PR_FULL_COMMON_JOBS) + list(gpu_names)
            out = []
            for idx, n in enumerate(names, start=100):
                job = {"id": idx, "name": n, "conclusion": overrides.get(n, "success")}
                if n == mod.MACOS_CPU_JOB_NAME:
                    if heavy_dylib_conclusion is None:
                        job["steps"] = []
                    else:
                        job["steps"] = [
                            {
                                "name": f"{mod.MACOS_HEAVY_DYLIB_STEP_PREFIX} (push or full-scope PR; full Linux suites run on every PR)",
                                "conclusion": heavy_dylib_conclusion,
                            }
                        ]
                out.append(job)
            return {"jobs": out}

        def make_runs(repo_full=repo_name, conclusion="success", event="pull_request"):
            return {
                "workflow_runs": [
                    {
                        "id": 9001,
                        "event": event,
                        "conclusion": conclusion,
                        "head_sha": pr_sha,
                        "head_repository": {"full_name": repo_full},
                    }
                ]
            }

        def make_consolidated_jobs(
            overrides=None,
            heavy_dylib_conclusion="success",
            mac_pkg_conclusion="success",
            portable_pkg_conclusion="success",
            include_portable=True,
        ):
            overrides = overrides or {}
            names = list(mod.PR_FULL_SHARED_JOBS) + [mod.MACOS_CI_JOB_NAME]
            if include_portable:
                names.append(mod.PORTABLE_LINUX_JOB_NAME)
            out = []
            for idx, n in enumerate(names, start=200):
                job = {"id": idx, "name": n, "conclusion": overrides.get(n, "success")}
                if n == mod.MACOS_CI_JOB_NAME:
                    steps = []
                    if heavy_dylib_conclusion is not None:
                        steps.append({"name": f"{mod.MACOS_HEAVY_DYLIB_STEP_PREFIX} (push or full-scope PR)", "conclusion": heavy_dylib_conclusion})
                    if mac_pkg_conclusion is not None:
                        flag = "--macos-e-only" if include_portable else "--e-only"
                        steps.append({"name": f"{mod.MACOS_PKG_GRAPH_STEP_PREFIX} (`scripts/check-package-graph.sh {flag}`)", "conclusion": mac_pkg_conclusion})
                    job["steps"] = steps
                elif n == mod.PORTABLE_LINUX_JOB_NAME:
                    steps = []
                    if portable_pkg_conclusion is not None:
                        steps.append({"name": f"{mod.PORTABLE_PKG_GRAPH_STEP_PREFIX} (`scripts/check-package-graph.sh --portable-only`)", "conclusion": portable_pkg_conclusion})
                    job["steps"] = steps
                out.append(job)
            return {"jobs": out}

        # Happy path 0a: consolidated single-Mac + portable-Linux layout (#1427 Commit 2).
        ok0a, reason0a = mod.match_verified_full_pr_run(
            tree,
            repo_name,
            make_runs(),
            lambda rid: make_consolidated_jobs(include_portable=True),
            lambda jid: f"2026-12-24T00:00:00Z {good_receipt}\n",
        )
        self.assertTrue(ok0a, reason0a)

        # Happy path 0b: consolidated single-Mac-only layout (#1427 Commit 1, full --e-only on Mac).
        ok0b, reason0b = mod.match_verified_full_pr_run(
            tree,
            repo_name,
            make_runs(),
            lambda rid: make_consolidated_jobs(include_portable=False),
            lambda jid: f"2026-12-24T00:00:00Z {good_receipt}\n",
        )
        self.assertTrue(ok0b, reason0b)

        # Consolidated negative mutants MUST fail closed.
        for label, jp in (
            ("consolidated skipped portable-tests-linux", make_consolidated_jobs(overrides={mod.PORTABLE_LINUX_JOB_NAME: "skipped"})),
            ("consolidated skipped macos-ci", make_consolidated_jobs(overrides={mod.MACOS_CI_JOB_NAME: "skipped"})),
            ("consolidated skipped heavy dylib step", make_consolidated_jobs(heavy_dylib_conclusion="skipped")),
            ("consolidated skipped mac package-graph step", make_consolidated_jobs(mac_pkg_conclusion="skipped")),
            ("consolidated skipped portable package-graph step", make_consolidated_jobs(portable_pkg_conclusion="skipped")),
            ("mac-only without portable refuses --macos-e-only", {
                "jobs": [
                    {**j, "steps": [
                        {**s, "name": s["name"].replace("--e-only", "--macos-e-only")} for s in j.get("steps", [])
                    ]} if j["name"] == mod.MACOS_CI_JOB_NAME else j
                    for j in make_consolidated_jobs(include_portable=False)["jobs"]
                ]
            }),
        ):
            with self.subTest(mutant=label):
                mok, _ = mod.match_verified_full_pr_run(
                    tree, repo_name, make_runs(), lambda rid, p=jp: p, lambda jid: good_receipt
                )
                self.assertFalse(mok, f"mutant {label!r} unexpectedly matched")

        # Happy path 1: split macOS GPU + parity jobs, all full-suite jobs green, exact receipt.
        ok, reason = mod.match_verified_full_pr_run(
            tree,
            repo_name,
            make_runs(),
            lambda rid: make_jobs(),
            lambda jid: f"2026-12-24T00:00:00Z {good_receipt}\n",
        )
        self.assertTrue(ok, reason)

        # Happy path 2: legacy combined macOS GPU & parity job name also accepted.
        ok2, reason2 = mod.match_verified_full_pr_run(
            tree,
            repo_name,
            make_runs(),
            lambda rid: make_jobs(gpu_names=("macOS library, GPU & parity",)),
            lambda jid: good_receipt,
        )
        self.assertTrue(ok2, reason2)

        # Negative mutants: every single one MUST fail closed.
        negatives = [
            ("wrong tree in receipt", make_runs(), make_jobs(), mod.format_plan_receipt("pull_request", other_tree, "full", "full", True)),
            ("scoped parity", make_runs(), make_jobs(), mod.format_plan_receipt("pull_request", tree, "scoped", "full", True)),
            ("scoped gpu", make_runs(), make_jobs(), mod.format_plan_receipt("pull_request", tree, "full", "scoped", True)),
            ("run_builds=false", make_runs(), make_jobs(), mod.format_plan_receipt("pull_request", tree, "full", "full", False)),
            ("skipped tsan-linux", make_runs(), make_jobs(overrides={"TSan & ReleaseSafe race tests (Linux)": "skipped"}), good_receipt),
            ("skipped package-graph", make_runs(), make_jobs(overrides={"Package graph E1-E4 (macOS)": "skipped"}), good_receipt),
            ("skipped macos-parity", make_runs(), make_jobs(overrides={"macOS MLX ABI & parity": "skipped"}), good_receipt),
            ("skipped heavy macos dylib step", make_runs(), make_jobs(heavy_dylib_conclusion="skipped"), good_receipt),
            ("missing heavy macos dylib step", make_runs(), make_jobs(heavy_dylib_conclusion=None), good_receipt),
            ("fork PR", make_runs(repo_full="attacker/quicksilver"), make_jobs(), good_receipt),
            ("failed PR run", make_runs(conclusion="failure"), make_jobs(), good_receipt),
            ("missing job log", make_runs(), make_jobs(), None),
        ]
        for label, runs_p, jobs_p, log_p in negatives:
            with self.subTest(mutant=label):
                mok, _ = mod.match_verified_full_pr_run(
                    tree, repo_name, runs_p, lambda rid, jp=jobs_p: jp, lambda jid, lp=log_p: lp
                )
                self.assertFalse(mok, f"mutant {label!r} unexpectedly matched")

        # Main push still requires gpu-nax-batch=success (require_nax=True); ci-batch push can reuse green ci-batch without waiting on NAX.
        batch_runs = {
            "workflow_runs": [
                {
                    "id": 777,
                    "event": "push",
                    "conclusion": "success",
                    "head_branch": "ci-batch/test-1",
                    "head_sha": "d" * 40,
                    "head_commit": {"tree_id": tree},
                }
            ]
        }
        batch_jobs = {"jobs": [{"name": n, "conclusion": "success"} for n in mod.BATCH_REQUIRED_JOBS]}
        ok_main_no_nax, _ = mod.match_verified_batch_run(tree, batch_runs, lambda rid: batch_jobs, lambda sha: [], require_nax=True)
        self.assertFalse(ok_main_no_nax)
        ok_batch_no_nax, _ = mod.match_verified_batch_run(tree, batch_runs, lambda rid: batch_jobs, lambda sha: [], require_nax=False)
        self.assertTrue(ok_batch_no_nax)

    def test_23_pr_required_check_only_for_next_merge_of_green_batch(self) -> None:
        import importlib.util
        import unittest.mock as mock

        spec = importlib.util.spec_from_file_location("ci_path_router_mod23", ROUTER)
        assert spec and spec.loader
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)

        # ci-plan ignores a verified tree on a pull request.
        p_pr = mod.decide(REPO_ROOT, "pull_request", ["src/ops.zig"], ["HEAD"], batch_tree_verified=True, batch_reason="ok")
        self.assertTrue(p_pr["run_builds"], p_pr)
        self.assertFalse(p_pr["batch_tree_verified"], p_pr)

        with tempfile.TemporaryDirectory() as td:
            origin, work = pathlib.Path(td) / "origin", pathlib.Path(td) / "work"
            env = _init_git_repo(origin)

            def git(*args: str) -> str:
                return subprocess.check_output(["git", "-C", str(origin), *args], text=True, env=env).strip()

            def commit(branch: str, start: str, files: dict[str, str]) -> str:
                git("checkout", "-q", "-B", branch, start)
                for name, text in files.items():
                    (origin / name).write_text(text, encoding="utf-8")
                return _commit_all(origin, branch, env)

            def merge(branch: str, start: str, *heads: str) -> list[str]:
                git("checkout", "-q", "-B", branch, start)
                out = []
                for h in heads:
                    git("merge", "-q", "--no-ff", "--no-edit", h)
                    out.append(git("rev-parse", "HEAD"))
                return out

            git("checkout", "-q", "-b", "main")
            (origin / "f").write_text("base\n", encoding="utf-8")
            base = _commit_all(origin, "base", env)
            a1 = commit("a", base, {"a": "1\n"})
            b1 = commit("b", base, {"b": "1\n"})
            c1 = commit("c", base, {"c": "1\n"})
            batch = merge("ci-batch/x", base, a1, b1, c1)[-1]
            after_a, after_b = merge("m-ab", base, a1, b1)
            after_b_first = merge("m-b", base, b1)[0]
            other_main = commit("m-other", base, {"z": "1\n"})
            # A batch with a fix commit of its own between the merges.
            merge("fix", base, a1)
            fix = commit("fix", "fix", {"fix": "1\n"})
            batch_fix = merge("ci-batch/fix", fix, b1)[-1]
            # A hand-made batch pushed as the head of one pull request: merges plus a fix commit.
            merge("hand", base, a1, b1)
            hand = commit("hand", "hand", {"fix": "1\n"})
            batch_hand = merge("ci-batch/hand", base, hand)[-1]
            # A batch commit whose merge carries content that is in no pull request.
            merge("ci-batch/evil", base, a1)
            (origin / "evil").write_text("1\n", encoding="utf-8")
            git("add", "-A")
            git("commit", "-q", "--amend", "--no-edit")
            evil = git("rev-parse", "HEAD")

            cases = [
                ("first PR on the batch base", a1, base, batch, True),
                ("second PR after the first merged", b1, after_a, batch, True),
                ("last PR after two merged", c1, after_b, batch, True),
                ("hand-made batch as one PR", hand, base, batch_hand, True),
                ("second PR before the first merged", b1, base, batch, False),
                ("PR already merged", a1, after_a, batch, False),
                ("other merge order", a1, after_b_first, batch, False),
                ("main moved outside the batch", a1, other_main, batch, False),
                ("fix commit of the batch is not on main", b1, after_a, batch_fix, False),
                ("part of a hand-made batch", a1, base, batch_hand, False),
                ("batch merge with extra content", a1, base, evil, False),
                ("head not in the batch", other_main, base, batch, False),
                ("unknown batch commit", a1, base, "f" * 40, False),
                ("unknown main commit", a1, "f" * 40, batch, False),
                ("empty head", "", base, batch, False),
            ]
            for label, head, main, batch_sha, want in cases:
                with self.subTest(case=label):
                    self.assertEqual(mod.pr_is_next_in_batch(origin, head, main, batch_sha)[0], want)

            # Whole verdict: real fetches, faked GitHub answers.
            git("checkout", "-q", "--detach", base)
            git("branch", "-f", "main", base)
            git("config", "uploadpack.allowAnySHA1InWant", "true")
            subprocess.run(["git", "clone", "-q", str(origin), str(work)], check=True, env=env)
            jobs = [{"name": n, "conclusion": "success", "steps": []} for n in mod.BATCH_REQUIRED_JOBS]
            jobs.append({"name": mod.MACOS_CI_JOB_NAME, "conclusion": "success", "steps": [{"name": "s", "conclusion": "success"}]})
            jobs.append({"name": mod.PR_ONLY_JOB_NAME, "conclusion": "skipped", "steps": []})
            run = {"id": 7, "event": "push", "conclusion": "success", "head_branch": "ci-batch/x", "head_sha": batch}

            def verdict(run=run, jobs=jobs, total=None, nax="success", head=a1, token="tok"):
                def api(_url, path, _token):
                    if "/workflows/ci.yml/runs" in path:
                        return None if run is None else {"workflow_runs": [run]}
                    if path.endswith("/runs/7/jobs?per_page=100"):
                        return None if jobs is None else {"total_count": len(jobs) if total is None else total, "jobs": jobs}
                    if f"/commits/{batch}/statuses" in path:
                        return None if nax is None else [{"context": mod.BATCH_NAX_CONTEXT, "state": nax}]
                    raise AssertionError(path)

                with mock.patch.object(mod, "_gh_api_json", side_effect=api):
                    return mod.verify_pr_next_in_green_batch(work, "o/r", "https://x", token, head)[0]

            mac = next(i for i, j in enumerate(jobs) if j["name"] == mod.MACOS_CI_JOB_NAME)

            def with_mac(**kw):
                return [{**j, **kw} if i == mac else j for i, j in enumerate(jobs)]

            self.assertTrue(verdict())
            bad_verdicts = {
                "no answer from GitHub": dict(run=None),
                "no job list": dict(jobs=None),
                "job list cut off": dict(total=len(jobs) + 1),
                "red run": dict(run={**run, "conclusion": "failure"}),
                "cancelled run": dict(run={**run, "conclusion": "cancelled"}),
                "not a batch branch": dict(run={**run, "head_branch": "main"}),
                "Mac job skipped": dict(jobs=with_mac(conclusion="skipped")),
                "Mac job missing": dict(jobs=jobs[:mac] + jobs[mac + 1 :]),
                "Mac step skipped": dict(jobs=with_mac(steps=[{"name": "s", "conclusion": "skipped"}])),
                "Mac steps missing": dict(jobs=with_mac(steps=[])),
                "another job failed": dict(jobs=jobs + [{"name": "x", "conclusion": "failure", "steps": []}]),
                "another job skipped": dict(jobs=jobs + [{"name": "x", "conclusion": "skipped", "steps": []}]),
                "GPU status pending": dict(nax="pending"),
                "GPU status missing": dict(nax=None),
                "not next in the batch": dict(head=b1),
                "no token": dict(token=""),
            }
            for label, kw in bad_verdicts.items():
                with self.subTest(verdict=label):
                    self.assertFalse(verdict(**kw))
            git("branch", "-f", "ci-batch/x", base)
            self.assertFalse(verdict(), "batch branch moved")
            git("branch", "-D", "ci-batch/x")
            self.assertFalse(verdict(), "batch withdrawn by deleting its branch")

        # Command line: an unexpected error is red, never green.
        res = self._run("--event", "pull_request", "--pr-batch-verdict", "--repo-name", "o/r", "--head", "a" * 40)
        self.assertEqual(res.returncode, 1, res.stdout + res.stderr)
        self.assertIn("pr-batch-verdict: red", res.stdout)

    def test_24_release_workflows_and_dist_scripts_never_enable_aot_cache(self):
        # Release builds must never enable the qs-aot metallib disk cache (#1427 Step 3).
        rel_wf = REPO_ROOT / ".github" / "workflows" / "release-qpk.yml"
        rel_text = rel_wf.read_text(encoding="utf-8")
        self.assertIn('QS_AOT_CACHE_DIR: "off"', rel_text)
        self.assertNotIn("qs-aot-metallib-cache", rel_text)
        for line in rel_text.splitlines():
            if "QS_AOT_CACHE_DIR" in line:
                self.assertIn("off", line, f"release-qpk.yml must keep QS_AOT_CACHE_DIR off: {line!r}")

        for rel_script in (
            "scripts/package-qpk.sh",
            "scripts/install-qpk.sh",
            "scripts/tag-qpk-packages.sh",
        ):
            p = REPO_ROOT / rel_script
            self.assertTrue(p.is_file(), f"missing release script {rel_script}")
            txt = p.read_text(encoding="utf-8")
            self.assertNotIn("QS_AOT_CACHE_DIR", txt, f"{rel_script} must not set QS_AOT_CACHE_DIR")
            self.assertNotIn("qs-aot", txt, f"{rel_script} must not invoke qs-aot directly with a cache")

        # build.zig must never hard-enable --cache-dir on run_aot (cache is strictly opt-in).
        bz_text = (REPO_ROOT / "build.zig").read_text(encoding="utf-8")
        self.assertNotIn('run_aot.addArg("--cache-dir")', bz_text)

        # CI macos-ci opts in explicitly under RUNNER_TEMP (cleaned by runner on job exit).
        ci_text = CI_YML.read_text(encoding="utf-8")
        self.assertIn('QS_AOT_CACHE_DIR=${RUNNER_TEMP}/qs-aot-metallib-cache', ci_text)


if __name__ == "__main__":
    unittest.main()
