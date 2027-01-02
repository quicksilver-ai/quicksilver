#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Unit tests for scripts/ci/ci-path-router.py and ci.yml wiring (#1229 Step 3)."""

from __future__ import annotations

import contextlib
import io
import json
import pathlib
import re
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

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

    # A pull request into a batch with the label full-linux: there the changed paths decide which jobs run.
    BY_PATHS = ("--base-ref", "batch/7-open", "--draft", "false", "--labels", '["bug", "full-linux"]')

    def _decide(self, paths: list[str], *extra: str, event: str = "pull_request", repo: pathlib.Path = REPO_ROOT, pr: tuple[str, ...] = BY_PATHS) -> dict:
        res = self._run(
            *pr,
            "--repo", str(repo),
            "--event", event,
            "--changed-files-stdin",
            "--json",
            *extra,
            stdin_text="\n".join(paths) + ("\n" if paths else ""),
        )
        self.assertEqual(res.returncode, 0, res.stderr + res.stdout)
        return json.loads(res.stdout)

    def test_01_required_data_and_referenced_repo_files_always_run_builds(self) -> None:
        # Data files under docs/, code-referenced docs, root README.md (named in build.zig.zon),
        # packages/**, and non-docs .md (e.g. packages/quicksilver-core/**/x.md scanned by `qpk scan packages/quicksilver-core/`) MUST run all builds.
        must_run = [
            "docs/" "MLX-COVERAGE.tsv",
            "docs/" "QUICKPACK-PIN-PATHS.tsv",
            "docs/evidence/" "qpk-adapters.json",
            "docs/" "ENVIRONMENT.md",
            "docs/" "YAML-SUBSET.md",
            "README" ".md",
            "packages/quickdevice/" "README.md",
            "packages/quickpack/skills/quickpack/" "SKILL.md",
            "packages/quicksilver-core/notes.md",
            "packages/quicksilver-core/subdir/README.md",
            "unlisted/notes.md",
            "packages/quickgroup-ops-host/src/ops.zig",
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

        linux_script = assert_aggregator_wiring(
            "fsopen-linux",
            {
                "static-checks-linux": "RES_STATIC",
                "portable-tests-linux": "RES_PORTABLE",
                "tsan-linux": "RES_TSAN",
                "quickserve-linux": "RES_QSRV",
                "fsopen-core-linux": "RES_FSOPEN",
                "quickpack-linux": "RES_QPK",
                "quickpack-projects-linux": "RES_QPK_PROJECTS",
                "quickpack-release-linux": "RES_QPK_RELEASE",
                "quicktok": "RES_QUICKTOK",
                "pr-fast-gate": "RES_FAST_GATE",
            },
        )
        linux_body = extract_job_block("fsopen-linux")
        self.assertRegex(linux_body, r"(?m)^\s+RUN_E_CHECKS:\s*\$\{\{\s*needs\.pr-fast-gate\.outputs\.run_e_checks\s*\}\}\s*$")
        # GitHub counts a skipped required check as passed, so the job must always run.
        self.assertRegex(linux_body, r"(?m)^    if: \$\{\{ always\(\) \}\}$")
        self.assertNotIn("continue-on-error", linux_body)
        self.assertNotIn("build-and-test-macos", ci_text, "our own Mac test run reports quicksilver/mac-tests instead")

        def run_agg(script: str, env_vars: dict[str, str]) -> int:
            return subprocess.run(
                ["bash", "-eo", "pipefail", "-c", script],
                env={"PATH": "/usr/bin:/bin", **env_vars},
                capture_output=True,
                text=True,
                check=False,
            ).returncode

        base_lin = {
            "EVENT_NAME": "pull_request",
            "REF": "refs/pull/7/merge",
            "RES_PLAN": "success",
            "RUN_BUILDS": "true",
            "ALREADY_TESTED": "false",
            "LINUX_SET": "labeled",
            "RUN_LINUX_QPK": "true",
            "RUN_LINUX_FSOPEN": "true",
            "RUN_LINUX_TSAN": "true",
            "RUN_LINUX_PROJECTS": "true",
            "RUN_LINUX_RELEASE": "true",
            "RES_STATIC": "success",
            "RES_PORTABLE": "success",
            "RES_TSAN": "success",
            "RES_QSRV": "success",
            "RES_FSOPEN": "success",
            "RES_QPK": "success",
            "RES_QPK_PROJECTS": "success",
            "RES_QPK_RELEASE": "success",
            "RES_QUICKTOK": "skipped",
            "RES_FAST_GATE": "success",
            "RUN_E_CHECKS": "true",
        }
        scoped_lin = {
            **base_lin,
            "RUN_LINUX_QPK": "false",
            "RUN_LINUX_FSOPEN": "false",
            "RUN_LINUX_TSAN": "false",
            "RUN_LINUX_PROJECTS": "false",
            "RUN_LINUX_RELEASE": "false",
            "RES_TSAN": "skipped",
            "RES_QSRV": "skipped",
            "RES_FSOPEN": "skipped",
            "RES_QPK": "skipped",
            "RES_QPK_PROJECTS": "skipped",
            "RES_QPK_RELEASE": "skipped",
        }
        docs_lin = {
            **scoped_lin,
            "RUN_BUILDS": "false",
            "RES_STATIC": "skipped",
            "RES_PORTABLE": "skipped",
        }
        push_lin = {
            **base_lin,
            "EVENT_NAME": "push",
            "REF": "refs/heads/main",
            "RES_QUICKTOK": "success",
            "RES_FAST_GATE": "skipped",
            "RUN_E_CHECKS": "",
        }
        # A scheduled run on a commit that an earlier scheduled run passed.
        unchanged_lin = {
            **docs_lin,
            "EVENT_NAME": "schedule",
            "REF": "refs/heads/main",
            "ALREADY_TESTED": "true",
            "RES_FAST_GATE": "skipped",
            "RUN_E_CHECKS": "",
        }
        self.assertEqual(run_agg(linux_script, base_lin), 0)
        self.assertEqual(run_agg(linux_script, scoped_lin), 0)
        self.assertEqual(run_agg(linux_script, docs_lin), 0)
        self.assertEqual(run_agg(linux_script, push_lin), 0)
        self.assertEqual(run_agg(linux_script, {**push_lin, "EVENT_NAME": "merge_group", "REF": "refs/heads/gh-readonly-queue/main/x"}), 0)
        self.assertEqual(run_agg(linux_script, unchanged_lin), 0)
        self.assertEqual(run_agg(linux_script, {**unchanged_lin, "EVENT_NAME": "push"}), 0)
        # A pull request into main has quicktok in its set; without builds it has not.
        into_main = {**base_lin, "LINUX_SET": "complete", "RES_QUICKTOK": "success"}
        self.assertEqual(run_agg(linux_script, into_main), 0)
        self.assertEqual(run_agg(linux_script, {**docs_lin, "LINUX_SET": "complete"}), 0)
        for bad in ("failure", "cancelled", "skipped", ""):
            self.assertNotEqual(run_agg(linux_script, {**into_main, "RES_QUICKTOK": bad}), 0)
        # Only a scheduled run on main or a push to it may skip its builds.
        for other in ({"EVENT_NAME": "push", "REF": "refs/heads/ci-batch/x"}, {"REF": "refs/heads/x"}, {"EVENT_NAME": "pull_request", "RES_FAST_GATE": "success", "RUN_E_CHECKS": "true"},
                      {"EVENT_NAME": "merge_group"}, {"RUN_BUILDS": "true"}, {"ALREADY_TESTED": "false"}, {"ALREADY_TESTED": ""}):
            self.assertNotEqual(run_agg(linux_script, {**unchanged_lin, **other}), 0, other)
        self.assertNotEqual(run_agg(linux_script, {**base_lin, "ALREADY_TESTED": "true"}), 0)
        # A draft runs no job, and nothing but a draft may leave out the fast gate.
        draft = {**docs_lin, "LINUX_SET": "draft", "RES_FAST_GATE": "skipped", "RUN_E_CHECKS": ""}
        self.assertEqual(run_agg(linux_script, draft), 0)
        for other in ({"LINUX_SET": "quick"}, {"LINUX_SET": "complete"}, {"LINUX_SET": ""}, {"RES_FAST_GATE": "failure"}, {"RES_FAST_GATE": "cancelled"}, {"RUN_BUILDS": "true"}):
            self.assertNotEqual(run_agg(linux_script, {**draft, **other}), 0, other)
        # The fast gate must pass on any other pull request and run nowhere else; quicktok runs everywhere but on a pull request without the whole set.
        for bad in ("failure", "cancelled", "skipped", ""):
            self.assertNotEqual(run_agg(linux_script, {**base_lin, "RES_FAST_GATE": bad}), 0)
            self.assertNotEqual(run_agg(linux_script, {**docs_lin, "RES_FAST_GATE": bad}), 0)
            self.assertNotEqual(run_agg(linux_script, {**push_lin, "RES_QUICKTOK": bad}), 0)
        for bad in ("failure", "cancelled", "success", ""):
            self.assertNotEqual(run_agg(linux_script, {**push_lin, "RES_FAST_GATE": bad}), 0)
            self.assertNotEqual(run_agg(linux_script, {**base_lin, "RES_QUICKTOK": bad}), 0)
        for bad in ("", "maybe"):
            self.assertNotEqual(run_agg(linux_script, {**base_lin, "RUN_E_CHECKS": bad}), 0)
        # Non-PR events with run_builds=true must fail closed if any RUN_LINUX_* flag is false.
        self.assertNotEqual(run_agg(linux_script, {**scoped_lin, "EVENT_NAME": "push", "RES_QUICKTOK": "success", "RES_FAST_GATE": "skipped"}), 0)
        self.assertNotEqual(run_agg(linux_script, {**scoped_lin, "EVENT_NAME": "merge_group", "RES_QUICKTOK": "success", "RES_FAST_GATE": "skipped"}), 0)
        for flag in ("RUN_LINUX_QPK", "RUN_LINUX_PROJECTS", "RUN_LINUX_RELEASE"):
            self.assertNotEqual(run_agg(linux_script, {**base_lin, flag: ""}), 0, flag)
            self.assertNotEqual(run_agg(linux_script, {**push_lin, flag: "false"}), 0, flag)
        # A pull request in review: Quickpack core runs, the project suites and the release dry run do not.
        quick = {**base_lin, "RUN_LINUX_PROJECTS": "false", "RUN_LINUX_RELEASE": "false", "RES_QPK_PROJECTS": "skipped", "RES_QPK_RELEASE": "skipped"}
        self.assertEqual(run_agg(linux_script, quick), 0)
        self.assertNotEqual(run_agg(linux_script, {**quick, "RUN_LINUX_PROJECTS": "true"}), 0)
        self.assertNotEqual(run_agg(linux_script, {**quick, "RUN_LINUX_RELEASE": "true"}), 0)
        self.assertNotEqual(run_agg(linux_script, {**scoped_lin, "RES_QPK": "failure"}), 0)
        self.assertNotEqual(run_agg(linux_script, {**docs_lin, "EVENT_NAME": "push", "RES_FAST_GATE": "skipped"}), 0)
        self.assertNotEqual(run_agg(linux_script, {**docs_lin, "RES_PLAN": "cancelled"}), 0)
        self.assertNotEqual(run_agg(linux_script, {**base_lin, "RUN_BUILDS": ""}), 0)
        for bad in ("failure", "cancelled", "skipped", ""):
            self.assertNotEqual(run_agg(linux_script, {**base_lin, "RES_STATIC": bad}), 0)
            self.assertNotEqual(run_agg(linux_script, {**base_lin, "RES_PORTABLE": bad}), 0)
            self.assertNotEqual(run_agg(linux_script, {**base_lin, "RES_TSAN": bad}), 0)
            self.assertNotEqual(run_agg(linux_script, {**base_lin, "RES_QSRV": bad}), 0)
            self.assertNotEqual(run_agg(linux_script, {**base_lin, "RES_QPK": bad}), 0)

    def test_07b_how_much_of_the_linux_set_a_pull_request_runs(self) -> None:
        jobs = ("run_linux_quickpack", "run_linux_fsopen", "run_linux_tsan", "run_linux_mg1", "run_linux_projects", "run_linux_release")
        on = lambda p: {k for k in jobs if p["outputs"][k] == "true"}
        everything, long = ["build.zig"], {"run_linux_tsan", "run_linux_mg1", "run_linux_projects"}

        def pr(base: str, draft: str = "false", labels: str = "[]", head: str = "fix/x") -> tuple[str, ...]:
            return ("--base-ref", base, "--head-ref", head, "--draft", draft, "--labels", labels)

        quick = self._decide(everything, pr=pr("batch/7-open"))
        self.assertEqual((quick["linux_set"], on(quick), quick["run_builds"]), ("quick", {"run_linux_quickpack", "run_linux_fsopen"}, True))
        labeled = self._decide(everything, pr=pr("batch/7-open", labels='["full-linux"]'))
        self.assertEqual((labeled["linux_set"], on(labeled)), ("labeled", on(quick) | long))
        # The release dry run: with the label, and only for a change to qpk or to a release file.
        for path, want in (
            ("packages/quickpack/src/publish_release.zig", True),
            ("packages/quickpack/qpk-paths.tsv", True),
            ("scripts/install-qpk.sh", True),
            ("scripts/prepare-qpk-release.sh", True),
            ("scripts/rehearse-qpk-release.py", True),
            ("scripts/package-qsrv.sh", True),
            ("packages/quickserve/quickpack.yaml", True),
            ("scripts/test_releases_fixture.py", True),
            (".github/workflows/release-qpk.yml", True),
            ("packages/quickdevice/src/lib.zig", False),
            ("scripts/ci/run-test", False),
        ):
            with self.subTest(path=path):
                p = self._decide([path], pr=pr("batch/7-open", labels='["full-linux"]'))
                self.assertEqual("run_linux_release" in on(p), want, p["linux_reason"])
                self.assertNotIn("run_linux_release", on(self._decide([path], pr=pr("batch/7-open"))))
        # Into main it is the same while nobody has asked for the merge.
        small = ["packages/quickgroup-elem/kernels/qs_mlx_compiled_extra.metal"]
        for base in ("batch/7-open", "main"):
            for paths, want in ((everything, on(quick)), (small, set())):
                review = self._decide(paths, pr=pr(base, labels='["bug"]'))
                self.assertEqual((review["linux_set"], on(review), review["run_builds"]), ("quick", want, True), (base, paths))
            draft = self._decide(everything, pr=pr(base, "true", '["full-linux"]'))
            self.assertEqual((draft["linux_set"], on(draft), draft["run_builds"], draft["docs_only"]), ("draft", set(), False, False), base)
        # Everything runs: into main with the label, a merge batch in any state, without a branch or a draft flag, or with a similar name.
        for who in (pr("main", labels='["full-linux"]'), pr("main", head="batch/7"), pr("main", "true", head="batch/7"), pr("main", head=""), pr("main", ""), pr("main2"), pr(""), pr("batch/7-open", ""), pr("my-batch/x"), pr("batch"), ()):
            with self.subTest(who=who):
                p = self._decide(small, pr=who)
                self.assertEqual((p["linux_set"], on(p), p["run_builds"]), ("complete", set(jobs), True))
        for event in ("push", "merge_group", "schedule", "workflow_dispatch"):
            p = self._decide(small, event=event, pr=pr("batch/7-open", "true"))
            self.assertEqual((p["linux_set"], on(p), p["run_builds"]), ("complete", set(jobs), True), event)
        self.assertEqual(self._run("--event", "pull_request", "--changed-files-stdin", "--labels", '"full-linux"', stdin_text="build.zig\n").returncode, 2)

    def test_07d_the_labels_are_those_of_now_and_not_of_the_event(self) -> None:
        import importlib.util
        spec = importlib.util.spec_from_file_location("ci_path_router_mod07d", ROUTER)
        assert spec and spec.loader
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        asked: list[str] = []

        def linux_set(answer: object, event_labels: str = "[]", event_draft: str = "false", number: str = "7", repo_name: str = "o/r") -> str:
            def api(url: str, path: str, token: str) -> object:
                asked.append(path)
                return answer

            mod._gh_api_json = api
            out = io.StringIO()
            with mock.patch.object(sys, "stdin", io.StringIO("build.zig\n")), contextlib.redirect_stdout(out), contextlib.redirect_stderr(io.StringIO()):
                rc = mod.main(["--event", "pull_request", "--changed-files-stdin", "--json", "--repo", str(REPO_ROOT), "--base-ref", "main", "--head-ref", "fix/x",
                               "--draft", event_draft, "--labels", event_labels, "--pr-number", number, "--repo-name", repo_name])
            self.assertEqual(rc, 0)
            return json.loads(out.getvalue())["linux_set"]

        label, other = {"name": "full-linux"}, {"name": "bug"}
        self.assertEqual(linux_set({"draft": False, "labels": [other, label]}), "complete", "event without the label, pull request with it")
        self.assertEqual(asked, ["repos/o/r/pulls/7"])
        self.assertEqual(linux_set({"draft": False, "labels": [other]}, event_labels='["full-linux"]'), "quick")
        self.assertEqual(linux_set({"draft": False, "labels": [label]}, event_draft="true"), "complete")
        self.assertEqual(linux_set({"draft": True, "labels": [label]}), "draft")
        # No clear answer: the whole set, also if the event says less.
        for bad in (None, [], {}, {"draft": False}, {"labels": []}, {"draft": "false", "labels": []}, {"draft": False, "labels": None}, {"draft": False, "labels": ["bug"]},
                    {"draft": False, "labels": [{}]}):
            self.assertEqual(linux_set(bad, event_draft="true"), "complete", bad)
        asked.clear()
        for odd in ({"number": "7/files"}, {"repo_name": "bad"}):
            self.assertEqual(linux_set({"draft": False, "labels": []}, **odd), "complete", odd)
        self.assertEqual(asked, [])

        plan = re.search(r"(?ms)^  ci-plan:\n(.*?)(?=^  [a-zA-Z0-9_-]+:\n)", CI_YML.read_text(encoding="utf-8")).group(1)
        self.assertIn('            --pr-number "${{ github.event.pull_request.number }}" \\\n', plan)
        self.assertIn("      pull-requests: read\n", plan)
        self.assertNotRegex(plan, r"pull_request\.(draft|labels)")

    def test_07c_the_check_names_a_missing_linux_set_and_fails_closed(self) -> None:
        body = re.search(r"(?ms)^  full-linux-set:\n(.*?)(?=^  [a-zA-Z0-9_-]+:\n|\Z)", CI_YML.read_text(encoding="utf-8")).group(1)
        self.assertRegex(body, r"(?m)^    if: \$\{\{ always\(\) \}\}$")
        self.assertIn("needs: [ci-plan, fsopen-linux, mg1-selftests]", body)
        self.assertIn("'Full Linux set not run yet' || github.base_ref == 'main' && 'Full Linux set for main' || 'Full Linux set'", body)
        # Branch protection of main requires `fsopen Linux tests`: only the whole set may give that name. A change of the base to main starts no new run, so a labelled
        # pull request into a batch must not have it either.
        self.assertIn("  fsopen-linux:\n    name: ${{ needs.ci-plan.outputs.linux_set == 'complete' && 'fsopen Linux tests' || 'Linux tests of a part of the set' }}\n",
                      CI_YML.read_text(encoding="utf-8"))
        script = "\n".join(ln[10:] for ln in body.split("        run: |\n", 1)[1].splitlines())

        def rc(**env: str) -> int:
            base = {"PATH": "/usr/bin:/bin", "EVENT_NAME": "pull_request", "BASE_REF": "batch/7-open", "LINUX_SET": "labeled", "RUN_BUILDS": "true",
                    "RUN_LINUX_MG1": "true", "RES_PARTS": "success", "RES_MG1": "success"}
            return subprocess.run(["bash", "-eo", "pipefail", "-c", script], env={**base, **env}, capture_output=True).returncode

        main_pr, push = {"BASE_REF": "main", "LINUX_SET": "complete"}, {"EVENT_NAME": "push", "BASE_REF": "", "LINUX_SET": "complete"}
        for who in ({}, main_pr, push):
            self.assertEqual(rc(**who), 0, who)
            self.assertEqual(rc(**who, RUN_LINUX_MG1="false", RES_MG1="skipped"), 0, who)
            self.assertEqual(rc(**who, RUN_BUILDS="false", RUN_LINUX_MG1="false", RES_MG1="skipped"), 0, who)
            for bad in ("failure", "cancelled", "skipped", ""):
                self.assertNotEqual(rc(**who, RES_PARTS=bad), 0, (who, bad))
                self.assertNotEqual(rc(**who, RES_MG1=bad), 0, (who, bad))
            self.assertNotEqual(rc(**who, RUN_LINUX_MG1="", RES_MG1="skipped"), 0, who)
        for less in ("quick", "draft"):
            self.assertEqual(rc(LINUX_SET=less, RES_MG1="skipped"), 0)
            self.assertEqual(rc(BASE_REF="main", LINUX_SET=less, RES_MG1="skipped"), 0)
            self.assertNotEqual(rc(BASE_REF="other", LINUX_SET=less), 0)
            self.assertNotEqual(rc(**{**push, "LINUX_SET": less}), 0)
        for unknown in ("", "other"):
            self.assertNotEqual(rc(LINUX_SET=unknown), 0)
        self.assertNotEqual(rc(**{**main_pr, "LINUX_SET": "labeled"}), 0)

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
            "quickserve-linux",
            "fsopen-core-linux",
            "quickpack-linux",
            "quickpack-projects-linux",
            "quickpack-release-linux",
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
                flag = "run_macos" if job_id in ("route", "seed-mlx-wheel", "macos-ci", "air-equiv") else "run_builds"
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
        self.assertIn("    if: github.event_name == 'pull_request' && needs.ci-plan.outputs.linux_set != 'draft'\n", fast_body)
        self.assertIn('            --head-ref "$PR_HEAD_REF" \\\n', job_body("ci-plan"))
        self.assertIn("          PR_HEAD_REF: ${{ github.head_ref }}\n", job_body("ci-plan"))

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
            self.assertFalse(self._decide(["./packages/quicksilver-core/notes.md"], repo=repo)["docs_only"])
            # Live repo referenced doc with `./` prefix still runs builds.
            self.assertFalse(self._decide(["./docs/" + "ENVIRONMENT.md"])["docs_only"])

    def test_11_scoped_kernel_and_package_prs_narrow_parity_and_gpu_tests(self) -> None:
        # Non-GPU package PR (quickpack/quickserve only) -> smoke-only parity + smoke GPU filter.
        qpk = self._decide(["packages/quickpack/src/main.zig", "packages/quickserve/src/tests.zig"])
        self.assertEqual(qpk["parity_scope"], "scoped")
        self.assertEqual(qpk["parity_exports"], [])
        self.assertEqual(qpk["gpu_test_scope"], "scoped")
        self.assertEqual(qpk["gpu_test_filters"], ["packages.quickgroup-ops.test.gpu.device_nax.test."])

        # SDPA kernel PR -> scoped to SDPA exports + SDPA GPU filters.
        sdpa = self._decide(["packages/quickgroup-ops/kernels/qs_mlx_steel_attention_nax.metal", "packages/quickgroup-ops-host/src/mlx_nax_sdpa.zig"])
        self.assertEqual(sdpa["parity_scope"], "scoped")
        self.assertIn("mlx_fast_scaled_dot_product_attention", sdpa["parity_exports"])
        self.assertNotIn("mlx_matmul", sdpa["parity_exports"])
        self.assertEqual(sdpa["gpu_test_scope"], "scoped")
        self.assertIn("packages.quickgroup-ops.test.gpu.sdpa.test.", sdpa["gpu_test_filters"])

        # The dispatchers of the two NAX groups belong to the fusion family, like the files of these groups.
        for path in ("packages/quickgroup-nax-bf16-host/src/dispatch.zig", "packages/quickgroup-nax-int8-host/src/dispatch.zig"):
            with self.subTest(path=path):
                nax = self._decide([path])
                self.assertEqual(nax["gpu_test_scope"], "scoped", nax)
                self.assertEqual(nax["gpu_test_filters"], self._decide(["packages/quickgroup-nax-bf16/src/root.zig"])["gpu_test_filters"])

        # Softmax kernel PR -> scoped to norm family.
        sm =self._decide(["packages/quickgroup-ops/kernels/qs_mlx_softmax.metal"])
        self.assertEqual(sm["parity_scope"], "scoped")
        self.assertIn("mlx_softmax_axis", sm["parity_exports"])
        self.assertIn("packages.quickgroup-ops.test.gpu.norm_reduce.test.", sm["gpu_test_filters"])

    def test_12_unmapped_kernel_shared_headers_and_core_paths_fail_closed_full(self) -> None:
        # #1427 acceptance criterion: a changed kernel without a mapped row, shared headers,
        # core runtime paths, and packages imported by packages/quicksilver-core/ (quickdevice, quickformats,
        # fsopen, qsyaml, qslifecycle) MUST run the full set.
        must_full = [
            "packages/quickgroup-ops/kernels/qs_mlx_brand_new_unmapped.metal",
            "packages/quickgroup-elem/kernels/qs_unknown_op.qk.hpp",
            "packages/mlx_stock_metal/mlx/backend/metal/kernels/bf16.h",
            "packages/mlx_stock_metal/mlx/backend/metal/kernels/utils.h",
            "packages/quickgroup-common/include/qs_kernel.h",
            "packages/quickgroup-common/metal_toolchain.sh",
            "packages/quickgroup-common/metal_toolchain.tsv",
            "packages/quickdevice/src/capability.zig",
            "packages/quickformats/src/root.zig",
            "packages/fsopen/src/fsopen.zig",
            "packages/qsyaml/src/qsyaml.zig",
            "packages/qslifecycle/src/root.zig",
            "packages/quickgroup-llm-host/src/host.zig",
            "packages/quickgroup-llm-host/src/kv.zig",
            "packages/quickgroup-llm-host/src/llm.zig",
            "packages/quickgroup-ops-host/src/cuda_tuning.zig",
            "packages/quickgroup-ops-host/src/host.zig",
            "packages/quicksilver-core/encoder.zig",
            "packages/quicksilver-core/buffer.zig",
            "packages/quicksilver-core/device.zig",
            "packages/quicksilver-core/backend/backend.zig",
            "packages/quicksilver-core/include/quicksilver_backend.h",
            "packages/quickgroup-new/src/root.zig",
            "packages/quickgroup-new/kernels/qs_unknown.h",
            "scripts/ci/ci-path-router.py",
            ".github/workflows/ci.yml",
            "packages/quickgroup-catalog/src/qs_aot.zig",
        ]
        for path in must_full:
            with self.subTest(path=path):
                plan = self._decide([path])
                self.assertEqual(plan["parity_scope"], "full", plan)
                self.assertEqual(plan["gpu_test_scope"], "full", plan)

        # Even a mapped kernel fails closed to full on push / merge_group.
        for event in ("push", "merge_group"):
            plan = self._decide(["packages/quickgroup-ops/kernels/qs_mlx_softmax.metal"], event=event)
            self.assertEqual(plan["parity_scope"], "full")
            self.assertEqual(plan["gpu_test_scope"], "full")

    def test_13_hub_file_diff_scoping_and_fail_closed(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            repo = pathlib.Path(td) / "repo"
            env = _init_git_repo(repo)
            (repo / "packages" / "quickgroup-ops-host" / "src").mkdir(parents=True)
            (repo / "packages" / "quickmlx" / "src").mkdir(parents=True)
            (repo / "scripts" / "abi").mkdir(parents=True)
            (repo / "packages" / "quickmlx" / "src" / "exports.zig").write_text(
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
            (repo / "packages" / "quickgroup-ops-host" / "src" / "ops.zig").write_text(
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
            (repo / "packages" / "quickgroup-ops-host" / "src" / "ops.zig").write_text(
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
            self.assertIn("packages.quickgroup-ops.test.gpu.sdpa.test.", d_ok["gpu_test_filters"])

            # Edit inside shared dispatchInferenceAlloc -> MUST fail closed to full!
            (repo / "packages" / "quickgroup-ops-host" / "src" / "ops.zig").write_text(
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
            (repo / "packages" / "quickgroup-ops-host" / "src" / "ops.zig").write_text(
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
        # KERNEL_GROUPS names every packages/quickgroup-* folder that is a kernel group, and no other.
        groups = {
            p.parent.name.removeprefix("quickgroup-")
            for p in (REPO_ROOT / "packages").glob("quickgroup-*/quickpack.yaml")
            if not p.parent.name.endswith("-host") and p.parent.name != "quickgroup-catalog"
        }
        self.assertEqual(set(mod.KERNEL_GROUPS), groups)
        self.assertLessEqual(set(mod.GROUP_SCAFFOLD_DEFAULTS), groups)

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
        for out_key in ("already_tested", "parity_scope", "parity_exports", "parity_rows", "gpu_test_scope", "gpu_test_filters"):
            self.assertIn(f"steps.plan.outputs.{out_key}", ci_text)
            self.assertIn(f"needs.ci-plan.outputs.{out_key}", ci_text)
        nax_text = (REPO_ROOT / ".github" / "workflows" / "gpu-nax-trigger.yml").read_text(encoding="utf-8")
        self.assertIn("'ci-batch/**'", nax_text)
        self.assertIn("quicksilver/gpu-nax-batch", nax_text)
        self.assertIn("--check-batch-tree", nax_text)

    def test_16_only_a_scheduled_run_or_a_push_can_skip_its_builds(self) -> None:
        import importlib.util
        spec = importlib.util.spec_from_file_location("ci_path_router", ROUTER)
        assert spec and spec.loader
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)

        skipped = mod.decide(REPO_ROOT, "schedule", [], ["HEAD"], already_tested=True, already_tested_reason="ok")
        self.assertFalse(skipped["run_builds"])
        self.assertTrue(skipped["already_tested"])
        self.assertFalse(mod.decide(REPO_ROOT, "push", [], ["HEAD"], already_tested=True, already_tested_reason="ok")["run_builds"])
        for event, files in (("merge_group", []), ("workflow_dispatch", []), ("pull_request", ["packages/quickgroup-ops-host/src/ops.zig"])):
            p = mod.decide(REPO_ROOT, event, files, ["HEAD"], already_tested=True, already_tested_reason="ok")
            self.assertTrue(p["run_builds"], p)
            self.assertFalse(p["already_tested"], p)

    def test_16b_a_push_to_main_is_skipped_only_for_the_tree_that_passed(self) -> None:
        import importlib.util
        spec = importlib.util.spec_from_file_location("ci_path_router_mod16b", ROUTER)
        assert spec and spec.loader
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        self.assertTrue({f"name: {n}" for n in mod.WHOLE_SET_JOBS - {"Full Linux set for main", "fsopen Linux tests"}} <= {ln.strip() for ln in CI_YML.read_text(encoding="utf-8").splitlines()})

        with tempfile.TemporaryDirectory() as tmp:
            repo = pathlib.Path(tmp)
            env = _init_git_repo(repo)
            git = lambda *a: subprocess.run(["git", "-C", tmp, *a], check=True, capture_output=True, text=True, env=env).stdout.strip()

            def commit(name: str) -> str:
                (repo / name).write_text(name, encoding="utf-8")
                return _commit_all(repo, name, env)

            commit("a")
            git("branch", "-M", "main")
            git("checkout", "-q", "-b", "batch")
            head = commit("b")
            git("checkout", "-q", "main")
            self.assertEqual(mod.merged_head_with_this_tree(repo)[0], "", "no merge")
            git("merge", "-q", "--no-ff", "-m", "m", "batch")
            merge = git("rev-parse", "HEAD")
            self.assertEqual(mod.merged_head_with_this_tree(repo)[0], head)

            run = {"id": 5, "event": "pull_request", "head_sha": head, "conclusion": "success", "run_attempt": 1}
            jobs = [{"name": n, "conclusion": "success"} for n in sorted(mod.WHOLE_SET_JOBS)] + [{"name": "air-equiv", "conclusion": "skipped"}]
            answers: dict[str, object] = {}
            asked: list[str] = []

            def api(url: str, path: str, token: str) -> object:
                asked.append(path)
                return answers["jobs" if "/jobs?" in path else "runs"]

            mod._gh_api_json = api
            tested = lambda ref="refs/heads/main", name="o/r", token="t": mod.merge_is_tested(repo, name, "https://x", token, ref)[0]
            good = {"runs": {"workflow_runs": [run]}, "jobs": {"total_count": len(jobs), "jobs": jobs}}
            answers.update(good)
            self.assertTrue(tested())
            self.assertIn(f"head_sha={head}&", asked[0])
            self.assertFalse(tested(ref="refs/heads/ci-batch/x") or tested(name="bad") or tested(token=""))
            # Anything unclear in the answers of GitHub.
            for runs in (None, {}, {"workflow_runs": None}, {"workflow_runs": []}, {"workflow_runs": ["x"]}, {"workflow_runs": [{**run, "id": "5"}]},
                         *({"workflow_runs": [{**run, k: v}]} for k, v in (("event", "push"), ("head_sha", merge), ("conclusion", "failure"), ("conclusion", None),
                                                                                    ("run_attempt", 2), ("run_attempt", 0), ("run_attempt", None), ("run_attempt", "1"), ("run_attempt", True))),
                         {"workflow_runs": [{k: v for k, v in run.items() if k != "run_attempt"}]}):
                answers["runs"] = runs
                self.assertFalse(tested(), runs)
            answers.update(good)
            for n in sorted(mod.WHOLE_SET_JOBS):
                for end in ("skipped", "failure", None):
                    answers["jobs"] = {"total_count": len(jobs), "jobs": [{**j, "conclusion": end} if j["name"] == n else j for j in jobs]}
                    self.assertFalse(tested(), (n, end))
                without = [j for j in jobs if j["name"] != n]
                answers["jobs"] = {"total_count": len(without), "jobs": without}
                self.assertFalse(tested(), n)
            for bad in (None, {}, {"total_count": 101, "jobs": jobs}, {"total_count": len(jobs) + 1, "jobs": [*jobs, jobs[0]]}, {"total_count": 1, "jobs": ["x"]}):
                answers["jobs"] = bad
                self.assertFalse(tested(), bad)
            answers.update(good)
            self.assertTrue(tested())
            # A merge that changed something, one whose pull request did not contain main, and a direct push.
            (repo / "b").write_text("changed in the merge", encoding="utf-8")
            git("commit", "-q", "-a", "--amend", "-m", "m")
            self.assertFalse(tested())
            git("reset", "-q", "--hard", merge)
            self.assertTrue(tested())
            # The next batch starts on the head of this one, not on its merge commit. Both have the same tree, so nothing of main is missing.
            git("checkout", "-q", "-b", "next", "batch")
            head2 = commit("e")
            git("checkout", "-q", "main")
            git("merge", "-q", "--no-ff", "-m", "next", "next")
            self.assertEqual(mod.merged_head_with_this_tree(repo)[0], head2)
            git("reset", "-q", "--hard", merge)
            git("checkout", "-q", "-b", "old", merge + "^1")
            commit("c")
            git("checkout", "-q", "main")
            git("merge", "-q", "--no-ff", "-m", "m2", "old")
            self.assertFalse(tested())
            # Also with a tree equal to the head's, if main had moved on: here main undoes "b", and the merge takes the old state again.
            git("reset", "-q", "--hard", merge)
            git("rm", "-q", "b")
            git("commit", "-q", "-m", "main moved on")
            git("checkout", "-q", "-b", "stale", "batch")
            stale = commit("f")
            git("checkout", "-q", "main")
            git("merge", "-q", "--no-ff", "--no-commit", "stale")
            git("checkout", "-q", "stale", "--", ".")
            git("commit", "-q", "-m", "m3")
            self.assertEqual(git("rev-parse", "HEAD^{tree}"), git("rev-parse", stale + "^{tree}"))
            self.assertEqual(mod.merged_head_with_this_tree(repo)[0], "")
            commit("d")
            self.assertFalse(tested())

    def test_16c_a_push_with_mac_jobs_is_never_skipped(self) -> None:
        text = ROUTER.read_text(encoding="utf-8")
        self.assertIn('elif args.event == "push" and args.check_tested and args.mac_ci != "on":', text)
        wf = (REPO_ROOT / ".github" / "workflows" / "quicktok.yml").read_text(encoding="utf-8")
        self.assertIn("  pull_request:\n    branches: ['batch/**']\n", wf)
        self.assertNotRegex(wf, r"(?m)^  push:")
        self.assertIn("if: ${{ (github.event_name != 'pull_request' || needs.ci-plan.outputs.linux_set == 'complete') && needs.ci-plan.outputs.run_builds == 'true' }}\n"
                      "    uses: ./.github/workflows/quicktok.yml", CI_YML.read_text(encoding="utf-8"))

    def test_17_edited_mlx_exports_go_straight_to_parity_exports_or_fail_closed(self) -> None:
        # Regression test for PR #1436 review finding: editing mlx_maximum, mlx_minimum,
        # mlx_cumsum_axis, mlx_cumprod_axis, mlx_linspace_endpoint, or an unmapped mlx_*
        # helper in packages/quickmlx/src/mlx.zig MUST either include that exact export in
        # parity_exports or fail closed to full (never misroute to another family).
        with tempfile.TemporaryDirectory() as td:
            repo = pathlib.Path(td) / "repo"
            env = _init_git_repo(repo)
            (repo / "packages" / "quickmlx" / "src").mkdir(parents=True)
            (repo / "scripts" / "abi").mkdir(parents=True)
            (repo / "packages" / "quickmlx" / "src" / "exports.zig").write_text(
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
            (repo / "packages" / "quickmlx" / "src" / "mlx.zig").write_text(base_mlx, encoding="utf-8")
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
                    (repo / "packages" / "quickmlx" / "src" / "mlx.zig").write_text(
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
                    (repo / "packages" / "quickmlx" / "src" / "mlx.zig").write_text(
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
        p_kern = self._decide(["packages/quickgroup-elem/kernels/qs_mlx_compiled_extra.metal"])
        self.assertEqual(p_kern["parity_scope"], "scoped", p_kern)
        self.assertIn("mlx_compile", p_kern["parity_exports"], p_kern)
        self.assertFalse(p_kern["run_linux_quickpack"], p_kern)
        self.assertFalse(p_kern["run_linux_fsopen"], p_kern)
        self.assertFalse(p_kern["run_linux_tsan"], p_kern)
        self.assertFalse(p_kern["run_linux_mg1"], p_kern)

        # The Metal check has files in a package, but fetch-pinned.sh needs them: the same jobs as for pins.tsv.
        for path in ("scripts/ci/pins.tsv", "packages/quickgroup-common/metal_toolchain.sh", "packages/quickgroup-common/metal_toolchain.tsv"):
            with self.subTest(path=path):
                p = self._decide([path])
                for k in ("run_linux_quickpack", "run_linux_fsopen", "run_linux_tsan", "run_linux_mg1"):
                    self.assertTrue(p[k], p)

        # Stock-ported qs_mlx_* glob routing vs unmapped/future kernel fail-closed.
        p_sdpa = self._decide(["packages/quickgroup-ops/kernels/qs_mlx_sdpa_d512_bf16.metal"])
        self.assertEqual(p_sdpa["parity_scope"], "scoped", p_sdpa)
        self.assertIn("mlx_fast_scaled_dot_product_attention", p_sdpa["parity_exports"], p_sdpa)
        for unmapped_k in (
            "packages/quickgroup-ops/kernels/qs_mystery_unmapped.metal",
            "packages/quickgroup-ops/kernels/qs_mlx_copy.metal",
            "packages/quickgroup-ops/kernels/qs_mlx_random.metal",
            "packages/quickgroup-ops/kernels/qs_mlx_sort.metal",
            "packages/quickmlx/src/stock_binary.zig",
            "packages/quickmlx/src/stock_unary.zig",
            "packages/quickmlx/src/stock_reduce.zig",
        ):
            with self.subTest(unmapped_k=unmapped_k):
                p_unk_k = self._decide([unmapped_k])
                self.assertEqual(p_unk_k["parity_scope"], "full", p_unk_k)

        # Runtime/residency PR -> runs tsan-linux, skips quickpack/fsopen/mg1.
        p_rt = self._decide(["packages/quicksilver-core/residency_hold_tests.zig", "packages/quickmlx/src/mlx.zig"])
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
            "packages/quickpack/src/program.zig",
            # Files of the core, and code in packages/quickgroup-catalog, which is no kernel group.
            "packages/quicksilver-core/encoder.zig",
            "packages/quicksilver-core/cuda_driver_test.zig",
            "packages/quicksilver-core/include/quicksilver_backend.h",
            "packages/quickgroup-catalog/src/root.zig",
            "packages/quickgroup-catalog/test/catalog_tests.zig",
            # Scripts of the step quickserve-test.
            "scripts/test-qsrv-stdio.sh",
            "scripts/test-qpk-init-template.py",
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
            (["packages/quicksilver-core/pool.zig"], "pull_request"),
            (["packages/quickgroup-catalog/src/qs_aot.zig"], "pull_request"),
            (["packages/quickgroup-new/src/root.zig"], "pull_request"),
            (["packages/quickgroup-ops/kernels/qs_mlx_sdpa_d512_bf16.metal"], "push"),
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
        # GitHub starts a Mac job only while the repository variable MAC_CI is `on`, and never for a pull request.
        for ev in ("push", "merge_group", "schedule"):
            for off in ((), ("--mac-ci", ""), ("--mac-ci", "off"), ("--mac-ci", "true"), ("--mac-ci", "ON")):
                self.assertEqual(self._decide([], *off, event=ev)["outputs"]["run_macos"], "false", (ev, off))
            self.assertEqual(self._decide([], "--mac-ci", "on", event=ev)["outputs"]["run_macos"], "true")
        for files in (["packages/quickgroup-ops-host/src/ops.zig"], ["build.zig"], [], ["docs/x.md"]):
            self.assertEqual(self._decide(files, "--mac-ci", "on", event="pull_request")["outputs"]["run_macos"], "false")
        self.assertEqual(ci_text.count("vars.MAC_CI"), 1, "one switch, read in one place")
        self.assertIn('--mac-ci "${{ vars.MAC_CI }}"', ci_text)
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

    def test_23_no_workflow_starts_a_mac_job_on_its_own(self) -> None:
        wf = REPO_ROOT / ".github" / "workflows"
        texts = {p.name: p.read_text(encoding="utf-8") for p in sorted(wf.glob("*.yml"))}
        mac = {name for name, text in texts.items() if re.search(r"macos_arm64|xcode-|macos-\d|macos-latest|self-hosted", re.sub(r"(?m)^\s*#.*$", "", text))}
        self.assertEqual(
            mac - {"darkbloom-route.yml"},
            {"air-equiv.yml", "ci.yml", "quicktok.yml", "release-mlx-wheel.yml", "release-qpk.yml"},
            "a new workflow uses a Mac",
        )

        def job(name: str, job_id: str) -> str:
            m = re.search(rf"(?ms)^  {re.escape(job_id)}:\n(.*?)(?=^  [a-zA-Z0-9_-]+:\n|\Z)", texts[name])
            assert m is not None, (name, job_id)
            return m.group(1)

        gate = "needs.ci-plan.outputs.run_macos == 'true'"
        for job_id in ("route", "seed-mlx-wheel", "macos-ci", "air-equiv"):
            self.assertIn(gate, re.search(r"(?m)^    if: .*$", job("ci.yml", job_id)).group(0), job_id)
        self.assertIn("      mac: ${{ " + gate + " }}\n", job("ci.yml", "quicktok"))
        # air-equiv has no trigger of its own, and quicktok's Mac row needs the input that only ci.yml sets.
        self.assertRegex(texts["air-equiv.yml"], r'(?m)^"on":\n  workflow_call: \{\}\n\n')
        self.assertIn("    if: ${{ inputs.mac }}\n", job("quicktok.yml", "route-mac"))
        self.assertIn("fromJSON(inputs.mac\n", job("quicktok.yml", "verify"))
        # A release may use a Mac: a manual start, never a push to main.
        release = "github.event_name == 'workflow_dispatch'"
        self.assertIn("    if: ${{ " + release + " }}\n", job("release-qpk.yml", "route-mac"))
        # The job `hosts` makes every list of hosts. It names a Mac once, behind the same condition.
        before, found, after = job("release-qpk.yml", "hosts").partition('if [[ "$GITHUB_EVENT_NAME" == workflow_dispatch ]]; then\n')
        self.assertTrue(found)
        self.assertNotIn("xcode-27", before)
        self.assertEqual(after.count("xcode-27"), 1)
        for job_id in ("stage", "source"):
            self.assertRegex(job("release-qpk.yml", job_id), r"(?m)^        include: \$\{\{ fromJSON\(needs\.hosts\.outputs\.(all|source)\) \}\}$")
        self.assertIn("&& " + release + " }}\n", job("release-qpk.yml", "quickstart"))
        self.assertIn("&& " + release + " }}\n", job("release-qpk.yml", "qualify"))
        self.assertIn(
            "    if: ${{ github.event_name == 'workflow_dispatch' && inputs.build_run_id == '' }}\n",
            job("release-mlx-wheel.yml", "route-mac"),
        )
        self.assertNotIn("branches:", texts["release-mlx-wheel.yml"])

    def test_24_release_workflows_and_dist_scripts_never_enable_aot_cache(self):
        # Release builds must never enable the qs-aot metallib disk cache (#1427 Step 3).
        rel_wf = REPO_ROOT / ".github" / "workflows" / "release-qpk.yml"
        rel_text = rel_wf.read_text(encoding="utf-8")
        self.assertIn('QS_AOT_CACHE_DIR: "off"', rel_text)
        self.assertNotIn("qs-aot-metallib-cache", rel_text)
        mlx_rel_text = (REPO_ROOT / ".github" / "workflows" / "release-mlx-wheel.yml").read_text(encoding="utf-8")
        self.assertIn('QS_AOT_CACHE_DIR: "off"', mlx_rel_text)
        self.assertNotIn("qs-aot-metallib-cache", mlx_rel_text)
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
