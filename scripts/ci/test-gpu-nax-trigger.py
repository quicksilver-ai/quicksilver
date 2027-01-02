#!/usr/bin/env python3
"""Unit tests for scripts/ci/gpu-nax-trigger.py and scripts/ci/gpu-nax-paths.txt."""

from __future__ import annotations

import json
import pathlib
import subprocess
import sys
import tempfile
import unittest

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
SCRIPT = REPO_ROOT / "scripts" / "ci" / "gpu-nax-trigger.py"
PATHS_FILE = REPO_ROOT / "scripts" / "ci" / "gpu-nax-paths.txt"
SHA = "a" * 40
REPO = "quicksilver-ai/quicksilver"


class GpuNaxTriggerTests(unittest.TestCase):
    def _run(self, *args: str, stdin_text: str = "") -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [sys.executable, "-I", str(SCRIPT), *args],
            input=stdin_text,
            text=True,
            capture_output=True,
            check=False,
        )

    def test_excluded_non_gpu_paths_post_skip_success(self) -> None:
        excluded = [
            "docs/README.md",
            "docs/nested/design.txt",
            "README.md",
            "packages/quickgroup-nax/README.md",
            "bindings/python/quicksilver.py",
            "packages/quickpack/src/main.zig",
            ".github/workflows/release-qpk.yml",
            "./.github/workflows/darkbloom-route.yml",
            ".github/workflows/quickcuda.yml",
            "scripts/ci/run-test",
            "scripts/ci/test-run-test.sh",
            "scripts/ci/test-lib.sh",
            "scripts/ci/test-fetch-pinned.sh",
            "scripts/ci/nvrtc-12.6.85.requirements.txt",
        ]
        res = self._run(
            "--event", "pull_request",
            "--sha", SHA,
            "--repo", REPO,
            "--head-repo", REPO,
            "--paths-file", str(PATHS_FILE),
            "--changed-files-stdin",
            stdin_text="\n".join(excluded) + "\n",
        )
        self.assertEqual(res.returncode, 0, res.stderr)
        data = json.loads(res.stdout)
        self.assertEqual(data["context"], "quicksilver/gpu-nax")
        self.assertEqual(data["state"], "success")
        self.assertEqual(data["description"], "skipped: no GPU-relevant paths")
        self.assertEqual(data["triggering_count"], 0)

    def test_gpu_relevant_and_unnamed_paths_queue_lane_b(self) -> None:
        must_queue = [
            "packages/quickgroup-ops/kernels/qs_mlx_softmax.metal",
            "packages/quickgroup-ops-host/src/ops.zig",
            "packages/quicksilver-core/types.zig",
            "packages/quicksilver-core/backend/registry.zig",
            "packages/quicksilver-core/c/qs_metal.h",
            "gpu_tests.zig",
            "packages/quicksilver-core/gpu_tests_skip_allowlist.txt",
            "packages/quickdevice/src/c/qd_metal.m",
            "packages/fsopen/src/root.zig",
            "packages/qsyaml/src/root.zig",
            "packages/quickformats/src/root.zig",
            "packages/backends/quickmetal/src/plugin.zig",
            "packages/quickgroup-nax/kernels/qmm.qk.hpp",
            ".github/workflows/ci.yml",
            ".github/workflows/kernel-groups-aot.yml",
            ".github/workflows/gpu-nax-trigger.yml",
            ".github/workflows/new-workflow.yml",
            "scripts/ci/pins.tsv",
            "scripts/ci/fetch-pinned.sh",
            "packages/quickgroup-common/metal_toolchain.sh",
            "packages/quickgroup-common/metal_toolchain.tsv",
            "scripts/ci/run-gpu-tests.py",
            "scripts/ci/gpu-nax-paths.txt",
            "scripts/ci/gpu-nax-trigger.py",
            "scripts/ci/test-gpu-nax-trigger.py",
            "scripts/ci/brand-new-script.sh",
            "packages/quickgroup-catalog/src/qs_aot.zig",
            "build.zig",
            "build.zig.zon",
            "unclassified_new_dir/new_file.zig",
        ]
        for path in must_queue:
            with self.subTest(path=path):
                res = self._run(
                    "--event", "pull_request",
                    "--sha", SHA,
                    "--repo", REPO,
                    "--head-repo", REPO,
                    "--paths-file", str(PATHS_FILE),
                    "--changed-files-stdin",
                    stdin_text=f"docs/notes.md\n{path}\n",
                )
                self.assertEqual(res.returncode, 0, res.stderr)
                data = json.loads(res.stdout)
                self.assertEqual(data["context"], "quicksilver/gpu-nax")
                self.assertEqual(data["state"], "pending")
                self.assertEqual(data["description"], "queued for the NAX GPU lane")
                self.assertEqual(data["triggering_count"], 1)

    def test_fork_pr_fails_without_queueing(self) -> None:
        res = self._run(
            "--event", "pull_request",
            "--sha", SHA,
            "--repo", REPO,
            "--head-repo", "attacker/quicksilver",
            "--paths-file", str(PATHS_FILE),
            "--changed-files-stdin",
            stdin_text="docs/README.md\n",
        )
        self.assertEqual(res.returncode, 0, res.stderr)
        data = json.loads(res.stdout)
        self.assertEqual(data["context"], "quicksilver/gpu-nax")
        self.assertEqual(data["state"], "failure")
        self.assertEqual(data["description"], "gpu-nax: fork PRs are not run on the box")

    def test_push_to_main_always_queues_main_context(self) -> None:
        res = self._run(
            "--event", "push",
            "--sha", SHA,
            "--repo", REPO,
            "--paths-file", str(PATHS_FILE),
        )
        self.assertEqual(res.returncode, 0, res.stderr)
        data = json.loads(res.stdout)
        self.assertEqual(data["context"], "quicksilver/gpu-nax-main")
        self.assertEqual(data["state"], "pending")
        self.assertEqual(data["description"], "queued for the NAX GPU lane")

    def test_push_to_batch_branch_queues_batch_context(self) -> None:
        res = self._run(
            "--event", "push",
            "--sha", SHA,
            "--ref", "refs/heads/ci-batch/20261223T063000Z-1234",
            "--repo", REPO,
            "--paths-file", str(PATHS_FILE),
        )
        self.assertEqual(res.returncode, 0, res.stderr)
        data = json.loads(res.stdout)
        self.assertEqual(data["context"], "quicksilver/gpu-nax-batch")
        self.assertEqual(data["state"], "pending")
        self.assertEqual(data["description"], "queued for the NAX GPU lane")

    def test_main_push_reuses_green_batch_nax_for_identical_tree(self) -> None:
        import importlib.util
        spec = importlib.util.spec_from_file_location("gpu_nax_trigger", SCRIPT)
        assert spec and spec.loader
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)

        tree = "1" * 40
        bsha = "2" * 40
        runs = {
            "workflow_runs": [{
                "event": "push",
                "conclusion": "success",
                "head_branch": "ci-batch/20261223T140000Z-1-1",
                "head_sha": bsha,
                "head_commit": {"tree_id": tree},
            }]
        }
        good_st = lambda _s: [{"context": "quicksilver/gpu-nax-batch", "state": "success"}]
        self.assertEqual(mod.find_verified_batch_sha_for_tree(tree, runs, good_st), bsha)
        # Fail closed on pending NAX status or different tree.
        self.assertIsNone(mod.find_verified_batch_sha_for_tree(tree, runs, lambda _s: [{"context": "quicksilver/gpu-nax-batch", "state": "pending"}]))
        self.assertIsNone(mod.find_verified_batch_sha_for_tree("3" * 40, runs, good_st))

        ctx, st, desc, _ = mod.decide_status(
            event="push",
            sha=SHA,
            repo=REPO,
            head_repo=None,
            changed_files=[],
            exclude_patterns=[],
            ref="refs/heads/main",
            verified_batch_sha=bsha,
        )
        self.assertEqual(ctx, "quicksilver/gpu-nax-main")
        self.assertEqual(st, "success")
        self.assertIn(bsha[:8], desc)

    def test_workflow_dispatch_valid_and_invalid_sha(self) -> None:
        res_ok = self._run(
            "--event", "workflow_dispatch",
            "--sha", SHA,
            "--repo", REPO,
            "--paths-file", str(PATHS_FILE),
            "--context", "quicksilver/gpu-nax-main",
        )
        self.assertEqual(res_ok.returncode, 0, res_ok.stderr)
        data = json.loads(res_ok.stdout)
        self.assertEqual(data["context"], "quicksilver/gpu-nax-main")
        self.assertEqual(data["state"], "pending")
        self.assertEqual(data["description"], "queued for the NAX GPU lane")

        for bad_sha in ("main", "a" * 39, "A" * 40, "../" + "a" * 37):
            with self.subTest(bad_sha=bad_sha):
                res_bad = self._run(
                    "--event", "workflow_dispatch",
                    "--sha", bad_sha,
                    "--repo", REPO,
                    "--paths-file", str(PATHS_FILE),
                )
                self.assertEqual(res_bad.returncode, 2)

        res_bad_ctx = self._run(
            "--event", "workflow_dispatch",
            "--sha", SHA,
            "--repo", REPO,
            "--paths-file", str(PATHS_FILE),
            "--context", "other/context",
        )
        self.assertEqual(res_bad_ctx.returncode, 2)

    def test_invalid_or_tampered_paths_file_refused(self) -> None:
        with tempfile.TemporaryDirectory(prefix="test-gpu-nax-paths.") as td_str:
            td = pathlib.Path(td_str)
            dup = td / "dup.txt"
            dup.write_text("docs/**\ndocs/**\n", encoding="utf-8")
            self.assertEqual(
                self._run("--event", "push", "--sha", SHA, "--repo", REPO, "--paths-file", str(dup)).returncode,
                2,
            )
            empty = td / "empty.txt"
            empty.write_text("# comment only\n", encoding="utf-8")
            self.assertEqual(
                self._run("--event", "push", "--sha", SHA, "--repo", REPO, "--paths-file", str(empty)).returncode,
                2,
            )
            tamper = td / "tamper.txt"
            tamper.write_text(".github/**\n", encoding="utf-8")
            res_t = self._run("--event", "push", "--sha", SHA, "--repo", REPO, "--paths-file", str(tamper))
            self.assertEqual(res_t.returncode, 2)
            self.assertIn("protected Lane B file", res_t.stderr)

            tamper_scripts = td / "tamper2.txt"
            tamper_scripts.write_text("scripts/ci/**\n", encoding="utf-8")
            res_t2 = self._run("--event", "push", "--sha", SHA, "--repo", REPO, "--paths-file", str(tamper_scripts))
            self.assertEqual(res_t2.returncode, 2)
            self.assertIn("protected Lane B file", res_t2.stderr)

            sym = td / "sym.txt"
            sym.symlink_to(PATHS_FILE)
            self.assertEqual(
                self._run("--event", "push", "--sha", SHA, "--repo", REPO, "--paths-file", str(sym)).returncode,
                2,
            )

    def test_git_diff_mode_handles_renames_and_non_ascii_paths(self) -> None:
        with tempfile.TemporaryDirectory(prefix="test-gpu-nax-git.") as td_str:
            td = pathlib.Path(td_str)
            git_env = {
                "GIT_AUTHOR_NAME": "test",
                "GIT_AUTHOR_EMAIL": "test@example.com",
                "GIT_COMMITTER_NAME": "test",
                "GIT_COMMITTER_EMAIL": "test@example.com",
                "PATH": "/usr/bin:/bin",
            }

            def git(*args: str) -> str:
                p = subprocess.run(["git", *args], cwd=td, env=git_env, text=True, capture_output=True, check=True)
                return p.stdout.strip()

            git("init", "-q")
            (td / "src" / "metal").mkdir(parents=True)
            (td / "src" / "metal" / "k.zig").write_text("pub const x = 1;\n", encoding="utf-8")
            git("add", "src/metal/k.zig")
            git("-c", "commit.gpgsign=false", "commit", "-q", "-m", "base")
            base_sha = git("rev-parse", "HEAD")

            # Non-ASCII docs-only change must NOT be C-quoted into a miss (-z).
            (td / "docs").mkdir()
            (td / "docs" / "caf\u00e9.md").write_text("hi\n", encoding="utf-8")
            git("add", "docs/caf\u00e9.md")
            git("-c", "commit.gpgsign=false", "commit", "-q", "-m", "docs non-ascii")
            docs_sha = git("rev-parse", "HEAD")

            r_docs = subprocess.run(
                [
                    sys.executable, "-I", str(SCRIPT),
                    "--event", "pull_request", "--sha", docs_sha, "--base-sha", base_sha,
                    "--repo", REPO, "--head-repo", REPO, "--paths-file", str(PATHS_FILE), "--git-diff",
                ],
                cwd=td, text=True, capture_output=True, check=False,
            )
            self.assertEqual(r_docs.returncode, 0, r_docs.stderr)
            self.assertEqual(json.loads(r_docs.stdout)["state"], "success")

            # Moving src/metal/k.zig into docs/k.md (excluded dest) MUST still queue (--no-renames).
            git("mv", "src/metal/k.zig", "docs/k.md")
            git("-c", "commit.gpgsign=false", "commit", "-q", "-m", "move out of src/metal into docs")
            move_sha = git("rev-parse", "HEAD")

            r_move = subprocess.run(
                [
                    sys.executable, "-I", str(SCRIPT),
                    "--event", "pull_request", "--sha", move_sha, "--base-sha", base_sha,
                    "--repo", REPO, "--head-repo", REPO, "--paths-file", str(PATHS_FILE), "--git-diff",
                ],
                cwd=td, text=True, capture_output=True, check=False,
            )
            self.assertEqual(r_move.returncode, 0, r_move.stderr)
            d_move = json.loads(r_move.stdout)
            self.assertEqual(d_move["state"], "pending")
            self.assertIn("src/metal/k.zig", d_move["sample_triggering"])


if __name__ == "__main__":
    unittest.main()
