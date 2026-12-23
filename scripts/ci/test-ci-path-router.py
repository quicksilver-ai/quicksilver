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
                self.assertEqual(plan["outputs"], {"docs_only": "false", "run_builds": "true"})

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
            self.assertEqual(plan["outputs"], {"docs_only": "true", "run_builds": "false"})

    def test_03_empty_diff_and_non_pr_events_always_run_builds(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            repo = pathlib.Path(td) / "repo"
            env = _init_git_repo(repo)
            (repo / "docs").mkdir()
            (repo / "docs" / "note.md").write_text("v1\n", encoding="utf-8")
            _commit_all(repo, "init", env)

            self.assertTrue(self._decide([], repo=repo)["run_builds"])
            for event in ("push", "merge_group"):
                with self.subTest(event=event):
                    plan = self._decide(["docs/note.md"], event=event, repo=repo)
                    self.assertFalse(plan["docs_only"])
                    self.assertTrue(plan["run_builds"])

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
            self.assertEqual(kv, {"docs_only": "true", "run_builds": "false"})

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
            m_run = re.search(r"(?ms)        run: \|\n((?:          .*\n|\n)+)", job_body)
            self.assertIsNotNone(m_run, f"{job_id} run block missing")
            assert m_run is not None
            return "\n".join(ln[10:] if ln.startswith("          ") else ln for ln in m_run.group(1).splitlines())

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
                self.assertIn(f'"{part_job}:${{{env_var}}}"', script, f"{job_id} loop missing {part_job}:${{{env_var}}}")
            return script

        macos_script = assert_aggregator_wiring(
            "build-and-test-macos",
            {
                "route": "RES_ROUTE",
                "seed-mlx-wheel": "RES_SEED",
                "macos-cpu": "RES_CPU",
                "macos-gpu": "RES_GPU",
                "route-package-graph": "RES_ROUTE_PKG",
                "package-graph": "RES_PKG_GRAPH",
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
            "RES_ROUTE": "success",
            "RES_SEED": "success",
            "RES_CPU": "success",
            "RES_GPU": "success",
            "RES_FAST_GATE": "success",
            "RUN_E_CHECKS": "true",
            "RES_ROUTE_PKG": "success",
            "RES_PKG_GRAPH": "success",
        }
        pr_skip_pkg_mac = {
            **base_mac,
            "RUN_E_CHECKS": "false",
            "RES_ROUTE_PKG": "skipped",
            "RES_PKG_GRAPH": "skipped",
        }
        docs_mac = {
            **pr_skip_pkg_mac,
            "RUN_BUILDS": "false",
            "RES_ROUTE": "skipped",
            "RES_SEED": "skipped",
            "RES_CPU": "skipped",
            "RES_GPU": "skipped",
        }
        push_mac = {
            **base_mac,
            "EVENT_NAME": "push",
            "RES_FAST_GATE": "skipped",
            "RUN_E_CHECKS": "",
        }
        merge_group_mac = {**push_mac, "EVENT_NAME": "merge_group"}

        # Happy paths: PR with package-graph run, PR with package-graph skip, docs-only PR, push, merge_group.
        self.assertEqual(run_agg(macos_script, base_mac), 0)
        self.assertEqual(run_agg(macos_script, pr_skip_pkg_mac), 0)
        self.assertEqual(run_agg(macos_script, docs_mac), 0)
        self.assertEqual(run_agg(macos_script, push_mac), 0)
        self.assertEqual(run_agg(macos_script, merge_group_mac), 0)

        # ci-plan / macOS build parts fail-closed checks.
        self.assertNotEqual(run_agg(macos_script, {**docs_mac, "EVENT_NAME": "push"}), 0)
        self.assertNotEqual(run_agg(macos_script, {**docs_mac, "RES_PLAN": "failure"}), 0)
        self.assertNotEqual(run_agg(macos_script, {**base_mac, "RUN_BUILDS": ""}), 0)
        for bad in ("failure", "cancelled", "skipped", ""):
            self.assertNotEqual(run_agg(macos_script, {**base_mac, "RES_CPU": bad}), 0)
        for bad in ("failure", "cancelled", "success", ""):
            self.assertNotEqual(run_agg(macos_script, {**docs_mac, "RES_GPU": bad}), 0)

        # pr-fast-gate fail-closed checks (PR must succeed; non-PR must be skipped).
        for bad in ("failure", "cancelled", "skipped", ""):
            self.assertNotEqual(run_agg(macos_script, {**base_mac, "RES_FAST_GATE": bad}), 0)
            self.assertNotEqual(run_agg(macos_script, {**docs_mac, "RES_FAST_GATE": bad}), 0)
        for bad in ("", "maybe"):
            self.assertNotEqual(run_agg(macos_script, {**base_mac, "RUN_E_CHECKS": bad}), 0)
        for bad in ("failure", "cancelled", "success", ""):
            self.assertNotEqual(run_agg(macos_script, {**push_mac, "RES_FAST_GATE": bad}), 0)

        # route-package-graph & package-graph fail-closed checks:
        # - trigger=run (PR RUN_E_CHECKS=true, push, merge_group): only `success` passes.
        for bad in ("failure", "cancelled", "skipped", ""):
            self.assertNotEqual(run_agg(macos_script, {**base_mac, "RES_ROUTE_PKG": bad}), 0)
            self.assertNotEqual(run_agg(macos_script, {**base_mac, "RES_PKG_GRAPH": bad}), 0)
            self.assertNotEqual(run_agg(macos_script, {**push_mac, "RES_ROUTE_PKG": bad}), 0)
            self.assertNotEqual(run_agg(macos_script, {**push_mac, "RES_PKG_GRAPH": bad}), 0)
            self.assertNotEqual(run_agg(macos_script, {**merge_group_mac, "RES_PKG_GRAPH": bad}), 0)
        # - trigger=skip (PR RUN_E_CHECKS=false): only `skipped` passes (red, cancelled, missing, or unexpected success fail).
        for bad in ("failure", "cancelled", "success", ""):
            self.assertNotEqual(run_agg(macos_script, {**pr_skip_pkg_mac, "RES_ROUTE_PKG": bad}), 0)
            self.assertNotEqual(run_agg(macos_script, {**pr_skip_pkg_mac, "RES_PKG_GRAPH": bad}), 0)
            self.assertNotEqual(run_agg(macos_script, {**docs_mac, "RES_PKG_GRAPH": bad}), 0)

        base_lin = {
            "EVENT_NAME": "pull_request",
            "RES_PLAN": "success",
            "RUN_BUILDS": "true",
            "RES_STATIC": "success",
            "RES_TSAN": "success",
            "RES_FSOPEN": "success",
            "RES_QPK": "success",
            "RES_QPK_PROJECTS": "success",
        }
        docs_lin = {
            **base_lin,
            "RUN_BUILDS": "false",
            "RES_STATIC": "skipped",
            "RES_TSAN": "skipped",
            "RES_FSOPEN": "skipped",
            "RES_QPK": "skipped",
            "RES_QPK_PROJECTS": "skipped",
        }
        self.assertEqual(run_agg(linux_script, base_lin), 0)
        self.assertEqual(run_agg(linux_script, docs_lin), 0)
        self.assertNotEqual(run_agg(linux_script, {**docs_lin, "EVENT_NAME": "push"}), 0)
        self.assertNotEqual(run_agg(linux_script, {**docs_lin, "RES_PLAN": "cancelled"}), 0)
        self.assertNotEqual(run_agg(linux_script, {**base_lin, "RUN_BUILDS": ""}), 0)
        for bad in ("failure", "cancelled", "skipped", ""):
            self.assertNotEqual(run_agg(linux_script, {**base_lin, "RES_STATIC": bad}), 0)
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
            "macos-cpu",
            "macos-gpu",
            "static-checks-linux",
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
                self.assertRegex(
                    body,
                    r"(?m)^\s+if:.*needs\.ci-plan\.outputs\.run_builds\s*==\s*'true'",
                    f"{job_id} if: must gate on needs.ci-plan.outputs.run_builds == 'true'",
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


if __name__ == "__main__":
    unittest.main()
