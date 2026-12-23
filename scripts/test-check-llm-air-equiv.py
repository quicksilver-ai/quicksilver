#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Unit and regression tests for scripts/check-llm-air-equiv.py (#716, #1297)."""

from __future__ import annotations

import json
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
    """Install a mock xcrun that emits deterministic LLVM IR reflecting both source and CLI flags."""
    xcrun = bin_dir / "xcrun"
    xcrun.write_text(
        """#!/usr/bin/env python3
import hashlib, re, sys
args = sys.argv[1:]
if "--version" in args:
    print("Apple metal version 32023.922 (metalfe-32023.922.4)")
    sys.exit(0)
if "-o" in args:
    out_idx = args.index("-o") + 1
    out_path = args[out_idx]
    src_path = args[out_idx - 2]
    flag_args = [a for a in args if a.startswith("-std=") or a.startswith("-f") or a.startswith("-D")]
    src = open(src_path, "r", encoding="utf-8").read()
    digest = hashlib.sha256((src + "\\n" + " ".join(flag_args)).encode("utf-8")).hexdigest()[:16]
    flags_str = " ".join(flag_args)
    # Extract kernel function names from the assembled source so entry-point mutations are visible.
    names = re.findall(r"\\b(?:QS_KERNEL|kernel\\s+void)\\s+([A-Za-z_][A-Za-z0-9_]*)\\s*\\(", src)
    if not names:
        names = ["neg_test_fn"]
    seen = []
    for n in names:
        if n not in seen:
            seen.append(n)
    lines = []
    for n in seen:
        lines.append(f"define void @{n}() #0 {{")
        lines.append(f"  ; hash={digest} flags={flags_str}")
        lines.append("  ret void")
        lines.append("}")
    lines.append("attributes #0 = { nounwind }")
    md_refs = ", ".join(f"!{i}" for i in range(len(seen)))
    lines.append(f"!air.kernel = !{{{md_refs}}}")
    for i, n in enumerate(seen):
        lines.append(f"!{i} = !{{void ()* @{n}, !1000, !1001}}")
    lines.append("!1000 = !{}")
    lines.append("!1001 = !{}")
    with open(out_path, "w", encoding="utf-8") as fh:
        fh.write("\\n".join(lines) + "\\n")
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


def _build_dump(repo_dir: Path, prefix_dir: Path) -> Path:
    res = subprocess.run(
        [
            "zig",
            "build",
            "dump-metal-units",
            "-Dprecompile-metal=false",
            "--prefix",
            str(prefix_dir),
        ],
        cwd=str(repo_dir),
        capture_output=True,
        text=True,
    )
    if res.returncode != 0:
        raise AssertionError(f"zig build dump-metal-units failed:\nstdout:\n{res.stdout}\nstderr:\n{res.stderr}")
    dump_dir = prefix_dir / "metal_units_dump"
    if not (dump_dir / "manifest.json").is_file():
        raise AssertionError(f"manifest.json missing under {dump_dir}")
    return dump_dir


def _copy_worktree_for_mutant(tmp_dir: Path, name: str) -> Path:
    """Create a standalone mutable repo copy (committed + working tree files, excluding caches)."""
    dst = tmp_dir / name
    res = subprocess.run(
        ["git", "-C", str(REPO_ROOT), "ls-files", "-z", "--cached", "--others", "--exclude-standard"],
        capture_output=True,
        check=True,
    )
    for raw in res.stdout.split(b"\x00"):
        if not raw:
            continue
        rel = raw.decode("utf-8")
        src_path = REPO_ROOT / rel
        if not src_path.exists() and not src_path.is_symlink():
            continue
        out_path = dst / rel
        out_path.parent.mkdir(parents=True, exist_ok=True)
        if src_path.is_symlink():
            os.symlink(os.readlink(src_path), out_path)
        elif src_path.is_file():
            shutil.copy2(src_path, out_path)
    return dst


class CheckLlmAirEquivTests(unittest.TestCase):
    _shared_td: tempfile.TemporaryDirectory[str]
    _shared_dump: Path

    @classmethod
    def setUpClass(cls) -> None:
        cls._shared_td = tempfile.TemporaryDirectory(prefix="test-check-llm-air-shared.")
        shared_prefix = Path(cls._shared_td.name) / "shared-prefix"
        cls._shared_dump = _build_dump(REPO_ROOT, shared_prefix)

    @classmethod
    def tearDownClass(cls) -> None:
        cls._shared_td.cleanup()

    def setUp(self) -> None:
        self._td = tempfile.TemporaryDirectory(prefix="test-check-llm-air.")
        self.tmp = Path(self._td.name)
        self.mock_bin = self.tmp / "mock-bin"
        self.mock_bin.mkdir()
        _make_mock_xcrun(self.mock_bin)

    def tearDown(self) -> None:
        self._td.cleanup()

    def _active_mock_bin(self) -> Path | None:
        return None if _has_real_metal() else self.mock_bin

    def test_default_core_invocation_succeeds_from_build_dump(self) -> None:
        res = _run_checker(
            [
                "--baseline-dump",
                str(self._shared_dump),
                "--candidate-dump",
                str(self._shared_dump),
                "--skip-negative",
                "--kernels",
                "core:qs_llm_greedy_argmax_bf16",
            ],
            mock_bin=self.mock_bin,
        )
        self.assertEqual(res.returncode, 0, f"stdout:\n{res.stdout}\nstderr:\n{res.stderr}")
        self.assertNotIn("Traceback", res.stderr)
        self.assertIn("[PASS] core:qs_llm_greedy_argmax_bf16", res.stdout)
        self.assertIn("unit=qs_llm_core.qk.hpp", res.stdout)

    def test_default_transcendental_invocation_succeeds_from_build_dump(self) -> None:
        res = _run_checker(
            [
                "--baseline-dump",
                str(self._shared_dump),
                "--candidate-dump",
                str(self._shared_dump),
                "--skip-negative",
                "--kernels",
                "transcendental:qs_llm_fused_gate_up_bf16",
            ],
            mock_bin=self.mock_bin,
        )
        self.assertEqual(res.returncode, 0, f"stdout:\n{res.stdout}\nstderr:\n{res.stderr}")
        self.assertNotIn("Traceback", res.stderr)
        self.assertIn("[PASS] transcendental:qs_llm_fused_gate_up_bf16", res.stdout)
        self.assertIn("mode=mlx_safe", res.stdout)
        self.assertIn("unit=qs_llm_transcendental.qk.hpp", res.stdout)

    def test_old_baseline_commit_refused_without_fallback(self) -> None:
        repo = self.tmp / "old-baseline-repo"
        repo.mkdir()
        (repo / "build.zig").write_text(
            'const std = @import("std");\npub fn build(_: *std.Build) void {}\n',
            encoding="utf-8",
        )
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
                "pre-dump baseline",
            ],
            check=True,
        )
        old_sha = subprocess.check_output(
            ["git", "-C", str(repo), "rev-parse", "HEAD"], text=True
        ).strip()

        res = _run_checker(
            [
                "--repo-root",
                str(repo),
                "--baseline-rev",
                old_sha,
                "--candidate-dump",
                str(self._shared_dump),
                "--skip-negative",
                "--kernels",
                "core:qs_llm_greedy_argmax_bf16",
            ],
            mock_bin=self.mock_bin,
        )
        self.assertNotEqual(res.returncode, 0, f"expected old baseline refusal, stdout:\n{res.stdout}")
        self.assertNotIn("Traceback", res.stderr)
        self.assertIn(old_sha[:12], res.stderr)
        self.assertIn("dump-metal-units", res.stderr)
        self.assertIn("first accepted commit", res.stderr)
        self.assertIn("no fallback", res.stderr)

    def test_bad_baseline_rev_fails_cleanly_without_traceback(self) -> None:
        res = _run_checker(
            [
                "--repo-root",
                str(REPO_ROOT),
                "--baseline-rev",
                "nonexistent-rev-000000000000",
                "--candidate-dump",
                str(self._shared_dump),
                "--skip-negative",
                "--kernels",
                "core:qs_llm_greedy_argmax_bf16",
            ],
            mock_bin=self.mock_bin,
        )
        self.assertNotEqual(res.returncode, 0)
        self.assertNotIn("Traceback", res.stderr)
        self.assertIn("--baseline-rev", res.stderr)

    def test_missing_baseline_dump_fails_cleanly_without_traceback(self) -> None:
        res = _run_checker(
            [
                "--baseline-dump",
                str(self.tmp / "does-not-exist"),
                "--candidate-dump",
                str(self._shared_dump),
                "--skip-negative",
                "--kernels",
                "core:qs_llm_greedy_argmax_bf16",
            ],
            mock_bin=self.mock_bin,
        )
        self.assertNotEqual(res.returncode, 0)
        self.assertNotIn("Traceback", res.stderr)
        self.assertIn("unit dump manifest not found", res.stderr)

    def test_malformed_manifest_fails_cleanly_without_traceback(self) -> None:
        bad_dir = self.tmp / "bad-dump"
        bad_dir.mkdir()
        (bad_dir / "manifest.json").write_text('{"format": "wrong-v0", "units": []}\n', encoding="utf-8")
        res = _run_checker(
            [
                "--baseline-dump",
                str(bad_dir),
                "--candidate-dump",
                str(self._shared_dump),
                "--skip-negative",
                "--kernels",
                "core:qs_llm_greedy_argmax_bf16",
            ],
            mock_bin=self.mock_bin,
        )
        self.assertNotEqual(res.returncode, 0)
        self.assertNotIn("Traceback", res.stderr)
        self.assertIn("unsupported unit dump format", res.stderr)

    def test_unknown_unit_fails_cleanly_without_traceback(self) -> None:
        res = _run_checker(
            [
                "--baseline-dump",
                str(self._shared_dump),
                "--candidate-dump",
                str(self._shared_dump),
                "--skip-negative",
                "--kernels",
                "nonexistent_unit:qs_llm_greedy_argmax_bf16",
            ],
            mock_bin=self.mock_bin,
        )
        self.assertNotEqual(res.returncode, 0)
        self.assertNotIn("Traceback", res.stderr)
        self.assertIn("unknown unit", res.stderr)

    def test_mutant_changed_header_reaches_air_comparison(self) -> None:
        """Mutating qs_rope_math.h flows through build dump into AIR comparison with zero script edits."""
        mut_repo = _copy_worktree_for_mutant(self.tmp, "mut-header")
        hdr = mut_repo / "packages/groups/common/include/qs_rope_math.h"
        orig = hdr.read_text(encoding="utf-8")
        needle = "const float e = (a - (s - v)) + (b - v);"
        self.assertIn(needle, orig)
        hdr.write_text(orig.replace(needle, "const float e = 0.0f;", 1), encoding="utf-8")

        res = _run_checker(
            [
                "--repo-root",
                str(mut_repo),
                "--baseline-dump",
                str(self._shared_dump),
                "--skip-negative",
                "--kernels",
                "transcendental:qs_llm_rope_positions_bf16",
            ],
            mock_bin=self._active_mock_bin(),
        )
        self.assertNotEqual(res.returncode, 0, f"expected header mutant to fail AIR diff:\n{res.stdout}")
        self.assertNotIn("Traceback", res.stderr)
        self.assertIn("[FAIL] transcendental:qs_llm_rope_positions_bf16", res.stdout)
        self.assertIn("diff=", res.stdout)

    def test_mutant_changed_math_mode_reaches_air_comparison(self) -> None:
        """Mutating backends.tsv math mode flows through build dump into AIR comparison with zero script edits."""
        mut_repo = _copy_worktree_for_mutant(self.tmp, "mut-math-mode")
        tsv = mut_repo / "packages/groups/llm/backends.tsv"
        orig = tsv.read_text(encoding="utf-8")
        needle = "kernels/qs_llm_transcendental.qk.hpp\tmetal\tmlx_safe"
        self.assertIn(needle, orig)
        tsv.write_text(
            orig.replace(needle, "kernels/qs_llm_transcendental.qk.hpp\tmetal\tprecise", 1),
            encoding="utf-8",
        )

        res = _run_checker(
            [
                "--repo-root",
                str(mut_repo),
                "--baseline-dump",
                str(self._shared_dump),
                "--skip-negative",
                "--kernels",
                "transcendental:qs_llm_fused_gate_up_bf16",
            ],
            mock_bin=self._active_mock_bin(),
        )
        self.assertNotEqual(res.returncode, 0, f"expected math-mode mutant to fail:\n{res.stdout}")
        self.assertNotIn("Traceback", res.stderr)
        self.assertIn("emitted compile-option mismatch", res.stdout)
        self.assertIn("[FAIL] transcendental:qs_llm_fused_gate_up_bf16", res.stdout)
        self.assertIn("diff=", res.stdout)

    def test_mutant_changed_entry_point_reaches_air_comparison(self) -> None:
        """Renaming an entry point in quickgroup-llm flows through build dump into AIR comparison with zero script edits."""
        mut_repo = _copy_worktree_for_mutant(self.tmp, "mut-entry-point")
        root_zig = mut_repo / "packages/groups/llm/root.zig"
        core_qk = mut_repo / "packages/groups/llm/kernels/qs_llm_core.qk.hpp"
        orig_root = root_zig.read_text(encoding="utf-8")
        orig_core = core_qk.read_text(encoding="utf-8")
        self.assertIn('"qs_llm_combine_bf16"', orig_root)
        self.assertIn("qs_llm_combine_bf16", orig_core)
        root_zig.write_text(
            orig_root.replace('"qs_llm_combine_bf16"', '"qs_llm_combine_bf16_mut"', 1),
            encoding="utf-8",
        )
        core_qk.write_text(
            orig_core.replace("qs_llm_combine_bf16", "qs_llm_combine_bf16_mut", 1),
            encoding="utf-8",
        )

        res = _run_checker(
            [
                "--repo-root",
                str(mut_repo),
                "--baseline-dump",
                str(self._shared_dump),
                "--skip-negative",
                "--unit",
                "core",
            ],
            mock_bin=self._active_mock_bin(),
        )
        self.assertNotEqual(res.returncode, 0, f"expected entry-point mutant to fail:\n{res.stdout}")
        self.assertNotIn("Traceback", res.stderr)
        self.assertIn("emitted entry-point list mismatch", res.stdout)
        self.assertIn("qs_llm_combine_bf16_mut", res.stdout)
        self.assertIn("[FAIL] core:qs_llm_combine_bf16", res.stdout)
        self.assertIn("[FAIL] core:qs_llm_combine_bf16_mut", res.stdout)

    @unittest.skipUnless(_has_real_metal(), "real xcrun metal compiler unavailable")
    def test_real_metal_default_invocation_passes(self) -> None:
        res = _run_checker(
            [
                "--baseline-dump",
                str(self._shared_dump),
                "--candidate-dump",
                str(self._shared_dump),
                "--kernels",
                "core:qs_llm_greedy_argmax_bf16",
                "transcendental:qs_llm_fused_gate_up_bf16",
            ]
        )
        self.assertEqual(res.returncode, 0, f"stdout:\n{res.stdout}\nstderr:\n{res.stderr}")
        self.assertNotIn("Traceback", res.stderr)
        self.assertIn("[PASS] core:qs_llm_greedy_argmax_bf16", res.stdout)
        self.assertIn("[PASS] transcendental:qs_llm_fused_gate_up_bf16", res.stdout)

    @unittest.skipUnless(_has_real_metal(), "real xcrun metal compiler unavailable")
    def test_real_metal_all_llm_units_pass(self) -> None:
        manifest = json.loads((self._shared_dump / "manifest.json").read_text(encoding="utf-8"))
        expected_entries = []
        for u in manifest["units"]:
            uid = u.get("id") or ""
            if uid.startswith("kg_llm_"):
                disp = uid[len("kg_llm_") :]
                for entry in u["entries"]:
                    expected_entries.append(f"{disp}:{entry}")
        self.assertGreaterEqual(len(expected_entries), 14)

        res = _run_checker(
            [
                "--baseline-dump",
                str(self._shared_dump),
                "--candidate-dump",
                str(self._shared_dump),
            ]
        )
        self.assertEqual(res.returncode, 0, f"stdout:\n{res.stdout}\nstderr:\n{res.stderr}")
        self.assertNotIn("Traceback", res.stderr)
        for pair in expected_entries:
            self.assertIn(f"[PASS] {pair}", res.stdout)


if __name__ == "__main__":
    unittest.main()
