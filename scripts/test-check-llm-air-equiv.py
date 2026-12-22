#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Unit and regression tests for scripts/check-llm-air-equiv.py (#716)."""

from __future__ import annotations

import os
import shutil
import stat
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPT = REPO_ROOT / "scripts" / "check-llm-air-equiv.py"


def _make_mock_xcrun(bin_dir: Path) -> None:
    """Install a mock xcrun that emits deterministic LLVM IR from the .metal input."""
    xcrun = bin_dir / "xcrun"
    xcrun.write_text(
        """#!/usr/bin/env python3
import hashlib, sys
args = sys.argv[1:]
if "--version" in args:
    print("Apple metal version 32023.921 (metalfe-32023.921.6)")
    sys.exit(0)
if "-o" in args:
    out_idx = args.index("-o") + 1
    out_path = args[out_idx]
    src_path = args[out_idx - 2]
    src = open(src_path, "r", encoding="utf-8").read()
    digest = hashlib.sha256(src.encode("utf-8")).hexdigest()[:16]
    ir = (
        f'define void @qs_llm_greedy_argmax_bf16() #0 {{\\n'
        f'  ; hash={digest}\\n'
        f'  ret void\\n'
        f'}}\\n'
        f'define void @qs_llm_fused_gate_up_bf16() #0 {{\\n'
        f'  ; hash={digest}\\n'
        f'  ret void\\n'
        f'}}\\n'
        f'attributes #0 = {{ nounwind }}\\n'
        f'!air.kernel = !{{!0, !1}}\\n'
        f'!0 = !{{void ()* @qs_llm_greedy_argmax_bf16, !10, !11}}\\n'
        f'!1 = !{{void ()* @qs_llm_fused_gate_up_bf16, !10, !11}}\\n'
        f'!10 = !{{}}\\n'
        f'!11 = !{{}}\\n'
    )
    with open(out_path, "w", encoding="utf-8") as fh:
        fh.write(ir)
    sys.exit(0)
sys.exit(1)
""",
        encoding="utf-8",
    )
    xcrun.chmod(xcrun.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)


def _has_real_metal() -> bool:
    if sys.platform != "darwin":
        return False
    res = subprocess.run(
        ["xcrun", "-sdk", "macosx", "--find", "metal"],
        capture_output=True,
        text=True,
    )
    return res.returncode == 0 and bool(res.stdout.strip())


def _run_checker(
    args: list[str],
    *,
    mock_bin: Path | None = None,
) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    if mock_bin is not None:
        env["PATH"] = f"{mock_bin}:{env.get('PATH', '')}"
    return subprocess.run(
        [sys.executable, str(SCRIPT), *args],
        capture_output=True,
        text=True,
        env=env,
    )


class CheckLlmAirEquivTests(unittest.TestCase):
    def setUp(self) -> None:
        self._td = tempfile.TemporaryDirectory(prefix="test-check-llm-air.")
        self.tmp = Path(self._td.name)
        self.mock_bin = self.tmp / "mock-bin"
        self.mock_bin.mkdir()
        _make_mock_xcrun(self.mock_bin)

    def tearDown(self) -> None:
        self._td.cleanup()

    def _make_mini_repo(self) -> Path:
        repo = self.tmp / "repo"
        (repo / "packages/groups/common/include").mkdir(parents=True)
        (repo / "packages/groups/llm/kernels").mkdir(parents=True)
        (repo / "src/ext").mkdir(parents=True)
        (repo / "src/c").mkdir(parents=True)
        for rel in (
            "packages/groups/common/include/qs_kernel.h",
            "packages/groups/llm/backends.tsv",
            "packages/groups/llm/kernels/qs_llm_core.qk.hpp",
            "packages/groups/llm/kernels/qs_llm_transcendental.qk.hpp",
            "src/ext/llm.zig",
            "src/metal_units.zig",
            "src/c/qs_metal.m",
        ):
            shutil.copy2(REPO_ROOT / rel, repo / rel)
        subprocess.run(["git", "-C", str(repo), "init", "-q", "-b", "main"], check=True)
        subprocess.run(["git", "-C", str(repo), "add", "-A"], check=True)
        subprocess.run(
            [
                "git",
                "-C",
                str(repo),
                "-c",
                "commit.gpgsign=false",
                "-c",
                "user.name=test",
                "-c",
                "user.email=test",
                "commit",
                "-qm",
                "init",
            ],
            check=True,
        )
        return repo

    def test_default_core_invocation_succeeds_without_called_process_error(self) -> None:
        res = _run_checker(
            [
                "--repo-root",
                str(REPO_ROOT),
                "--base-ref",
                "HEAD",
                "--skip-negative",
                "--kernels",
                "core:qs_llm_greedy_argmax_bf16",
            ],
            mock_bin=self.mock_bin,
        )
        self.assertEqual(res.returncode, 0, f"stdout:\n{res.stdout}\nstderr:\n{res.stderr}")
        self.assertNotIn("CalledProcessError", res.stderr)
        self.assertNotIn("Traceback", res.stderr)
        self.assertIn("[PASS] core:qs_llm_greedy_argmax_bf16", res.stdout)
        self.assertIn("packages/groups/llm/kernels/qs_llm_core.qk.hpp", res.stdout)

    def test_default_transcendental_invocation_resolves_manifest_and_unit(self) -> None:
        res = _run_checker(
            [
                "--repo-root",
                str(REPO_ROOT),
                "--base-ref",
                "HEAD",
                "--skip-negative",
                "--kernels",
                "transcendental:qs_llm_fused_gate_up_bf16",
            ],
            mock_bin=self.mock_bin,
        )
        self.assertEqual(res.returncode, 0, f"stdout:\n{res.stdout}\nstderr:\n{res.stderr}")
        self.assertNotIn("Traceback", res.stderr)
        self.assertIn("[PASS] transcendental:qs_llm_fused_gate_up_bf16", res.stdout)
        self.assertIn("packages/groups/llm/kernels/qs_llm_transcendental.qk.hpp", res.stdout)

    def test_default_baseline_reads_git_rev_and_detects_working_tree_diff(self) -> None:
        repo = self._make_mini_repo()
        core_path = repo / "packages/groups/llm/kernels/qs_llm_core.qk.hpp"
        core_path.write_text(core_path.read_text(encoding="utf-8") + "\n// candidate change\n", encoding="utf-8")
        res = _run_checker(
            [
                "--repo-root",
                str(repo),
                "--base-ref",
                "HEAD",
                "--skip-negative",
                "--kernels",
                "core:qs_llm_greedy_argmax_bf16",
            ],
            mock_bin=self.mock_bin,
        )
        self.assertNotEqual(res.returncode, 0, f"expected diff failure, got stdout:\n{res.stdout}")
        self.assertNotIn("Traceback", res.stderr)
        self.assertIn("[FAIL] core:qs_llm_greedy_argmax_bf16", res.stdout)

    def test_missing_explicit_baseline_path_fails_cleanly_without_traceback(self) -> None:
        res = _run_checker(
            [
                "--repo-root",
                str(REPO_ROOT),
                "--base-ref",
                "HEAD",
                "--baseline-path",
                "src/metal/qs_llm.metal",
                "--skip-negative",
                "--kernels",
                "core:qs_llm_greedy_argmax_bf16",
            ],
            mock_bin=self.mock_bin,
        )
        self.assertNotEqual(res.returncode, 0)
        self.assertNotIn("CalledProcessError", res.stderr)
        self.assertNotIn("Traceback", res.stderr)
        self.assertIn("--baseline-path", res.stderr)
        self.assertIn("--baseline-rev", res.stderr)

    def test_missing_per_unit_baseline_at_rev_fails_cleanly_without_traceback(self) -> None:
        repo = self._make_mini_repo()
        new_shader = repo / "packages/groups/llm/kernels/uncommitted.qk.hpp"
        new_shader.write_text('// uncommitted unit\n', encoding="utf-8")
        res = _run_checker(
            [
                "--repo-root",
                str(repo),
                "--base-ref",
                "HEAD",
                "--unit",
                "newu=packages/groups/llm/kernels/uncommitted.qk.hpp",
                "--skip-negative",
                "--kernels",
                "newu:qs_llm_greedy_argmax_bf16",
            ],
            mock_bin=self.mock_bin,
        )
        self.assertNotEqual(res.returncode, 0)
        self.assertNotIn("CalledProcessError", res.stderr)
        self.assertNotIn("Traceback", res.stderr)
        self.assertIn("--baseline-path", res.stderr)
        self.assertIn("--baseline-rev", res.stderr)

    def test_bad_baseline_rev_fails_cleanly_without_traceback(self) -> None:
        res = _run_checker(
            [
                "--repo-root",
                str(REPO_ROOT),
                "--baseline-rev",
                "nonexistent-rev-000000000000",
                "--skip-negative",
                "--kernels",
                "core:qs_llm_greedy_argmax_bf16",
            ],
            mock_bin=self.mock_bin,
        )
        self.assertNotEqual(res.returncode, 0)
        self.assertNotIn("CalledProcessError", res.stderr)
        self.assertNotIn("Traceback", res.stderr)
        self.assertIn("--baseline-rev", res.stderr)

    def test_missing_baseline_file_fails_cleanly_without_traceback(self) -> None:
        res = _run_checker(
            [
                "--repo-root",
                str(REPO_ROOT),
                "--base-ref",
                "HEAD",
                "--baseline-file",
                str(self.tmp / "does-not-exist.metal"),
                "--skip-negative",
                "--kernels",
                "core:qs_llm_greedy_argmax_bf16",
            ],
            mock_bin=self.mock_bin,
        )
        self.assertNotEqual(res.returncode, 0)
        self.assertNotIn("Traceback", res.stderr)
        self.assertIn("baseline file not found", res.stderr)

    def test_explicit_baseline_file_succeeds(self) -> None:
        base_file = REPO_ROOT / "packages/groups/llm/kernels/qs_llm_core.qk.hpp"
        res = _run_checker(
            [
                "--repo-root",
                str(REPO_ROOT),
                "--base-ref",
                "HEAD",
                "--baseline-file",
                str(base_file),
                "--skip-negative",
                "--kernels",
                "core:qs_llm_greedy_argmax_bf16",
            ],
            mock_bin=self.mock_bin,
        )
        self.assertEqual(res.returncode, 0, f"stdout:\n{res.stdout}\nstderr:\n{res.stderr}")
        self.assertIn("[PASS] core:qs_llm_greedy_argmax_bf16", res.stdout)

    @unittest.skipUnless(_has_real_metal(), "real xcrun metal compiler unavailable")
    def test_real_metal_default_invocation_passes(self) -> None:
        res = _run_checker(
            [
                "--repo-root",
                str(REPO_ROOT),
                "--base-ref",
                "HEAD",
                "--skip-negative",
                "--kernels",
                "core:qs_llm_greedy_argmax_bf16",
                "transcendental:qs_llm_fused_gate_up_bf16",
            ]
        )
        self.assertEqual(res.returncode, 0, f"stdout:\n{res.stdout}\nstderr:\n{res.stderr}")
        self.assertNotIn("CalledProcessError", res.stderr)
        self.assertIn("[PASS] core:qs_llm_greedy_argmax_bf16", res.stdout)
        self.assertIn("[PASS] transcendental:qs_llm_fused_gate_up_bf16", res.stdout)


if __name__ == "__main__":
    unittest.main()
