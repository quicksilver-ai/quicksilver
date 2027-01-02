#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Unit and regression tests for scripts/check-llm-air-equiv.py (#716, #1297)."""

from __future__ import annotations

import hashlib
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
    CheckLlmAirEquivTests.last_run = subprocess.run(
        [sys.executable, str(SCRIPT), *args],
        capture_output=True,
        text=True,
        env=env,
    )
    return CheckLlmAirEquivTests.last_run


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
    last_run: subprocess.CompletedProcess[str] | None = None

    def _formatMessage(self, msg: str | None, standardMsg: str) -> str:
        """Every failed assertion shows all that the checker wrote."""
        text = super()._formatMessage(msg, standardMsg)
        if self.last_run is None:
            return text
        return f"{text}\nchecker exit {self.last_run.returncode}\nstdout:\n{self.last_run.stdout}\nstderr:\n{self.last_run.stderr}"

    @classmethod
    def setUpClass(cls) -> None:
        cls._shared_td = tempfile.TemporaryDirectory(prefix="test-check-llm-air-shared.")
        shared_prefix = Path(cls._shared_td.name) / "shared-prefix"
        cls._shared_dump = _build_dump(REPO_ROOT, shared_prefix)

    @classmethod
    def tearDownClass(cls) -> None:
        cls._shared_td.cleanup()

    def setUp(self) -> None:
        type(self).last_run = None
        self._td = tempfile.TemporaryDirectory(prefix="test-check-llm-air.")
        self.tmp = Path(self._td.name)
        self.mock_bin = self.tmp / "mock-bin"
        self.mock_bin.mkdir()
        _make_mock_xcrun(self.mock_bin)

    def tearDown(self) -> None:
        self._td.cleanup()

    def _active_mock_bin(self) -> Path | None:
        return None if _has_real_metal() else self.mock_bin

    def _copy_shared_dump(self, name: str) -> tuple[Path, Path, dict]:
        dst = self.tmp / name
        shutil.copytree(self._shared_dump, dst)
        manifest_path = dst / "manifest.json"
        data = json.loads(manifest_path.read_text(encoding="utf-8"))
        return dst, manifest_path, data

    @staticmethod
    def _find_unit(data: dict, unit_id: str) -> dict:
        for u in data["units"]:
            if isinstance(u, dict) and (u.get("id") == unit_id or (u.get("id") is None and u.get("name") == unit_id)):
                return u
        raise AssertionError(f"unit {unit_id!r} not found in shared dump")

    def _make_trailer_repo(self, name: str, commit_messages: list[str]) -> tuple[Path, str]:
        """Create a tiny git repo with a base commit followed by commits with `commit_messages`."""
        repo = self.tmp / name
        repo.mkdir()
        subprocess.run(["git", "-C", str(repo), "init", "-q", "-b", "main"], check=True)
        (repo / "marker.txt").write_text("base\n", encoding="utf-8")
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
                "base commit",
            ],
            check=True,
        )
        base_sha = subprocess.check_output(
            ["git", "-C", str(repo), "rev-parse", "HEAD"], text=True
        ).strip()
        for idx, msg in enumerate(commit_messages):
            (repo / "marker.txt").write_text(f"step {idx}\n", encoding="utf-8")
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
                    msg,
                ],
                check=True,
            )
        head_sha = subprocess.check_output(
            ["git", "-C", str(repo), "rev-parse", "HEAD"], text=True
        ).strip()
        return repo, f"{base_sha}..{head_sha}"

    @staticmethod
    def _mutate_unit_source(dump_dir: Path, data: dict, unit_id: str, suffix: str) -> None:
        unit = CheckLlmAirEquivTests._find_unit(data, unit_id)
        src_path = dump_dir / unit["source_file"]
        updated = src_path.read_text(encoding="utf-8") + suffix
        src_path.write_text(updated, encoding="utf-8")
        unit["source_sha256"] = hashlib.sha256(updated.encode("utf-8")).hexdigest()

    def test_default_core_invocation_succeeds_from_build_dump(self) -> None:
        res = _run_checker(
            [
                "--baseline-dump",
                str(self._shared_dump),
                "--candidate-dump",
                str(self._shared_dump),
                "--skip-negative",
                "--kernels",
                "llm_greedy_argmax_bf16:qs_fus__llm_greedy_argmax_bf16",
            ],
            mock_bin=self.mock_bin,
        )
        self.assertEqual(res.returncode, 0, f"stdout:\n{res.stdout}\nstderr:\n{res.stderr}")
        self.assertNotIn("Traceback", res.stderr)
        self.assertIn("[PASS] llm_greedy_argmax_bf16:qs_fus__llm_greedy_argmax_bf16", res.stdout)
        self.assertIn("unit=llm_greedy_argmax_bf16_metal.metal", res.stdout)

    def test_default_transcendental_invocation_succeeds_from_build_dump(self) -> None:
        res = _run_checker(
            [
                "--baseline-dump",
                str(self._shared_dump),
                "--candidate-dump",
                str(self._shared_dump),
                "--skip-negative",
                "--kernels",
                "llm_fused_gate_up_bf16:qs_fus__llm_fused_gate_up_bf16",
            ],
            mock_bin=self.mock_bin,
        )
        self.assertEqual(res.returncode, 0, f"stdout:\n{res.stdout}\nstderr:\n{res.stderr}")
        self.assertNotIn("Traceback", res.stderr)
        self.assertIn("[PASS] llm_fused_gate_up_bf16:qs_fus__llm_fused_gate_up_bf16", res.stdout)
        self.assertIn("mode=mlx_safe", res.stdout)
        self.assertIn("unit=llm_fused_gate_up_bf16_metal.metal", res.stdout)

    def test_old_baseline_commit_refused_without_fallback(self) -> None:
        repo = self.tmp / "old-baseline-repo"
        repo.mkdir()
        (repo / "build.zig").write_text(
            'const std = @import("std");\n'
            'pub fn build(b: *std.Build) void {\n'
            '    _ = b.option(bool, "precompile-metal", "dummy");\n'
            '}\n',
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
                "llm_greedy_argmax_bf16:qs_fus__llm_greedy_argmax_bf16",
            ],
            mock_bin=self.mock_bin,
        )
        self.assertNotEqual(res.returncode, 0, f"expected old baseline refusal, stdout:\n{res.stdout}")
        self.assertNotIn("Traceback", res.stderr)
        self.assertIn(old_sha[:12], res.stderr)
        self.assertIn("predates build step", res.stderr)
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
                "llm_greedy_argmax_bf16:qs_fus__llm_greedy_argmax_bf16",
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
                "llm_greedy_argmax_bf16:qs_fus__llm_greedy_argmax_bf16",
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
                "llm_greedy_argmax_bf16:qs_fus__llm_greedy_argmax_bf16",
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
                "nonexistent_unit:qs_fus__llm_greedy_argmax_bf16",
            ],
            mock_bin=self.mock_bin,
        )
        self.assertNotEqual(res.returncode, 0)
        self.assertNotIn("Traceback", res.stderr)
        self.assertIn("unknown unit", res.stderr)

    def test_failing_baseline_build_shows_zig_stderr_not_predates(self) -> None:
        """#1319 item 1: baseline with dump-metal-units that fails to build prints zig stderr, not 'predates'."""
        repo = self.tmp / "broken-baseline-repo"
        repo.mkdir()
        sentinel = "intentional-broken-dump-metal-units-sentinel"
        (repo / "build.zig").write_text(
            'const std = @import("std");\n'
            "pub fn build(b: *std.Build) void {\n"
            '    _ = b.option(bool, "precompile-metal", "dummy");\n'
            f'    const run = b.addSystemCommand(&.{{ "sh", "-c", "echo {sentinel} >&2; exit 3" }});\n'
            '    const step = b.step("dump-metal-units", "broken step");\n'
            "    step.dependOn(&run.step);\n"
            "}\n",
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
                "broken dump-metal-units baseline",
            ],
            check=True,
        )
        bad_sha = subprocess.check_output(
            ["git", "-C", str(repo), "rev-parse", "HEAD"], text=True
        ).strip()

        res = _run_checker(
            [
                "--repo-root",
                str(repo),
                "--baseline-rev",
                bad_sha,
                "--candidate-dump",
                str(self._shared_dump),
                "--skip-negative",
                "--kernels",
                "llm_greedy_argmax_bf16:qs_fus__llm_greedy_argmax_bf16",
            ],
            mock_bin=self.mock_bin,
        )
        self.assertNotEqual(res.returncode, 0)
        self.assertNotIn("Traceback", res.stderr)
        self.assertIn(sentinel, res.stderr, f"expected zig stderr sentinel, got:\n{res.stderr}")
        self.assertNotIn("predates", res.stderr.lower(), f"misclassified failing build as predates:\n{res.stderr}")

    def test_kernels_flag_enforces_emitted_entries_parity_and_non_empty(self) -> None:
        """#1319 item 2: --kernels still enforces non-empty equal emitted entry lists."""
        # Case A: one sibling entry dropped while selected kernel remains present.
        base_extra, m_base, data_base = self._copy_shared_dump("base-extra-sibling")
        base_u = self._find_unit(data_base, "llm_greedy_argmax_bf16_metal.metal")
        base_u["entries"] = ["qs_fus__llm_greedy_argmax_bf16", "qs_fus__llm_greedy_argmax_sibling"]
        m_base.write_text(json.dumps(data_base), encoding="utf-8")

        res = _run_checker(
            [
                "--baseline-dump",
                str(base_extra),
                "--candidate-dump",
                str(self._shared_dump),
                "--skip-negative",
                "--kernels",
                "llm_greedy_argmax_bf16:qs_fus__llm_greedy_argmax_bf16",
            ],
            mock_bin=self.mock_bin,
        )
        self.assertNotEqual(res.returncode, 0, f"expected dropped sibling entry to fail:\n{res.stdout}")
        self.assertNotIn("Traceback", res.stderr)
        self.assertIn("emitted entry-point list mismatch", res.stdout)

        # Case B: empty entries list.
        cand_empty, m_empty, data_empty = self._copy_shared_dump("cand-empty-entries")
        self._find_unit(data_empty, "llm_greedy_argmax_bf16_metal.metal")["entries"] = []
        m_empty.write_text(json.dumps(data_empty), encoding="utf-8")

        res_empty = _run_checker(
            [
                "--baseline-dump",
                str(self._shared_dump),
                "--candidate-dump",
                str(cand_empty),
                "--skip-negative",
                "--kernels",
                "llm_greedy_argmax_bf16:qs_fus__llm_greedy_argmax_bf16",
            ],
            mock_bin=self.mock_bin,
        )
        self.assertNotEqual(res_empty.returncode, 0, f"expected empty entries to fail:\n{res_empty.stdout}")
        self.assertNotIn("Traceback", res_empty.stderr)
        self.assertIn("no declared entries", res_empty.stdout)

        # Case C: missing entries key altogether.
        cand_missing, m_missing, data_missing = self._copy_shared_dump("cand-missing-entries")
        del self._find_unit(data_missing, "llm_greedy_argmax_bf16_metal.metal")["entries"]
        m_missing.write_text(json.dumps(data_missing), encoding="utf-8")

        res_missing = _run_checker(
            [
                "--baseline-dump",
                str(self._shared_dump),
                "--candidate-dump",
                str(cand_missing),
                "--skip-negative",
                "--kernels",
                "llm_greedy_argmax_bf16:qs_fus__llm_greedy_argmax_bf16",
            ],
            mock_bin=self.mock_bin,
        )
        self.assertNotEqual(res_missing.returncode, 0, f"expected missing entries key to fail:\n{res_missing.stdout}")
        self.assertNotIn("Traceback", res_missing.stderr)
        self.assertIn("[FAIL]", res_missing.stderr)

    def test_metal_std_override_still_enforces_emitted_std_flag(self) -> None:
        """#1319 item 3: --metal-std both|metal3.2|metal4.0 still compares emitted std_flag."""
        cand_std, m_std, data_std = self._copy_shared_dump("cand-std-drift")
        core_u = self._find_unit(data_std, "llm_greedy_argmax_bf16_metal.metal")
        orig_std = core_u["std_flag"]
        core_u["std_flag"] = "-std=metal4.0" if orig_std != "-std=metal4.0" else "-std=metal3.2"
        m_std.write_text(json.dumps(data_std), encoding="utf-8")

        for opt in ("both", "metal3.2", "metal4.0", "unit"):
            with self.subTest(metal_std=opt):
                res = _run_checker(
                    [
                        "--baseline-dump",
                        str(self._shared_dump),
                        "--candidate-dump",
                        str(cand_std),
                        "--skip-negative",
                        "--metal-std",
                        opt,
                        "--kernels",
                        "llm_greedy_argmax_bf16:qs_fus__llm_greedy_argmax_bf16",
                    ],
                    mock_bin=self.mock_bin,
                )
                self.assertNotEqual(res.returncode, 0, f"--metal-std {opt} let std_flag drift pass:\n{res.stdout}")
                self.assertNotIn("Traceback", res.stderr)
                self.assertIn("emitted std_flag mismatch", res.stdout)

    def test_malformed_unit_records_fail_cleanly_without_traceback(self) -> None:
        """#1319 item 4: malformed unit records and empty units list report [FAIL] with no traceback."""
        cases = [
            ("missing_std_flag", lambda d: self._find_unit(d, "llm_greedy_argmax_bf16_metal.metal").pop("std_flag")),
            ("missing_source_file", lambda d: self._find_unit(d, "llm_greedy_argmax_bf16_metal.metal").pop("source_file")),
            ("missing_cli_flags", lambda d: self._find_unit(d, "llm_greedy_argmax_bf16_metal.metal")["modes"][0].pop("cli_flags")),
            ("non_dict_unit", lambda d: d["units"].insert(0, "not-an-object")),
            ("empty_modes", lambda d: self._find_unit(d, "llm_greedy_argmax_bf16_metal.metal").__setitem__("modes", [])),
            ("empty_units", lambda d: d.__setitem__("units", [])),
        ]
        for case_name, mutate in cases:
            with self.subTest(case=case_name):
                cand_dir, m_path, data = self._copy_shared_dump(f"cand-malformed-{case_name}")
                mutate(data)
                m_path.write_text(json.dumps(data), encoding="utf-8")

                # Keep negative fixtures enabled on empty_units to cover the StopIteration path.
                extra = [] if case_name == "empty_units" else ["--skip-negative"]
                res = _run_checker(
                    [
                        "--baseline-dump",
                        str(self._shared_dump),
                        "--candidate-dump",
                        str(cand_dir),
                        *extra,
                        "--kernels",
                        "llm_greedy_argmax_bf16:qs_fus__llm_greedy_argmax_bf16",
                    ],
                    mock_bin=self.mock_bin,
                )
                self.assertNotEqual(res.returncode, 0, f"expected {case_name} to fail")
                self.assertNotIn("Traceback", res.stderr, f"{case_name} raised traceback:\n{res.stderr}")
                self.assertIn("[FAIL]", res.stderr, f"{case_name} missing [FAIL]:\n{res.stderr}")

    def test_source_sha256_mismatch_fails_closed(self) -> None:
        """#1319 item 5: mismatched source_sha256 or tampered .metal file fails closed."""
        # Case A: manifest source_sha256 disagrees with identical .metal bytes (would pass AIR on main).
        cand_hash, m_hash, data_hash = self._copy_shared_dump("cand-sha-wrong")
        core_u = self._find_unit(data_hash, "llm_greedy_argmax_bf16_metal.metal")
        core_u["source_sha256"] = "0" * 64 if core_u["source_sha256"] != "0" * 64 else "1" * 64
        m_hash.write_text(json.dumps(data_hash), encoding="utf-8")

        res_hash = _run_checker(
            [
                "--baseline-dump",
                str(self._shared_dump),
                "--candidate-dump",
                str(cand_hash),
                "--skip-negative",
                "--kernels",
                "llm_greedy_argmax_bf16:qs_fus__llm_greedy_argmax_bf16",
            ],
            mock_bin=self.mock_bin,
        )
        self.assertNotEqual(res_hash.returncode, 0, f"expected wrong source_sha256 to fail:\n{res_hash.stdout}")
        self.assertNotIn("Traceback", res_hash.stderr)
        self.assertIn("[FAIL]", res_hash.stderr)
        self.assertIn("source_sha256", res_hash.stderr)

        # Case B: .metal file tampered on disk without updating manifest source_sha256.
        cand_dir, _m_path, data = self._copy_shared_dump("cand-sha-tamper")
        core_u2 = self._find_unit(data, "llm_greedy_argmax_bf16_metal.metal")
        src_path = cand_dir / core_u2["source_file"]
        src_path.write_text(src_path.read_text(encoding="utf-8") + "\n// tampered\n", encoding="utf-8")

        res = _run_checker(
            [
                "--baseline-dump",
                str(self._shared_dump),
                "--candidate-dump",
                str(cand_dir),
                "--skip-negative",
                "--kernels",
                "llm_greedy_argmax_bf16:qs_fus__llm_greedy_argmax_bf16",
            ],
            mock_bin=self.mock_bin,
        )
        self.assertNotEqual(res.returncode, 0)
        self.assertNotIn("Traceback", res.stderr)
        self.assertIn("[FAIL]", res.stderr)
        self.assertIn("source_sha256", res.stderr)

    def test_source_file_escape_refused(self) -> None:
        """#1319 item 5: source_file paths escaping dump_dir (../, absolute, symlink) are refused."""
        # Copy the real llm_greedy_argmax_bf16_metal.metal source outside dump_dir so AIR compilation would pass if confinement were missing.
        shared_manifest = json.loads((self._shared_dump / "manifest.json").read_text(encoding="utf-8"))
        shared_core = self._find_unit(shared_manifest, "llm_greedy_argmax_bf16_metal.metal")
        outside = self.tmp / "outside.metal"
        outside_bytes = (self._shared_dump / shared_core["source_file"]).read_bytes()
        outside.write_bytes(outside_bytes)
        outside_sha = hashlib.sha256(outside_bytes).hexdigest()

        for kind in ("dotdot", "absolute", "symlink"):
            with self.subTest(kind=kind):
                cand_dir, m_path, data = self._copy_shared_dump(f"cand-escape-{kind}")
                core_u = self._find_unit(data, "llm_greedy_argmax_bf16_metal.metal")
                if kind == "dotdot":
                    core_u["source_file"] = "../outside.metal"
                elif kind == "absolute":
                    core_u["source_file"] = str(outside.resolve())
                else:
                    link_name = "escape_link.metal"
                    os.symlink(outside, cand_dir / link_name)
                    core_u["source_file"] = link_name
                core_u["source_sha256"] = outside_sha
                m_path.write_text(json.dumps(data), encoding="utf-8")

                res = _run_checker(
                    [
                        "--baseline-dump",
                        str(self._shared_dump),
                        "--candidate-dump",
                        str(cand_dir),
                        "--skip-negative",
                        "--kernels",
                        "llm_greedy_argmax_bf16:qs_fus__llm_greedy_argmax_bf16",
                    ],
                    mock_bin=self.mock_bin,
                )
                self.assertNotEqual(res.returncode, 0, f"expected {kind} escape to fail:\n{res.stdout}")
                self.assertNotIn("Traceback", res.stderr)
                self.assertIn("[FAIL]", res.stderr)

    def test_mutant_changed_header_reaches_air_comparison(self) -> None:
        """Mutating qs_rope_math.h flows through build dump into AIR comparison with zero script edits."""
        mut_repo = _copy_worktree_for_mutant(self.tmp, "mut-header")
        hdr = mut_repo / "packages/quickgroup-common/include/qs_rope_math.h"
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
                "llm_rope_positions_bf16:qs_fus__llm_rope_positions_bf16",
            ],
            mock_bin=self._active_mock_bin(),
        )
        self.assertNotEqual(res.returncode, 0, f"expected header mutant to fail AIR diff:\n{res.stdout}")
        self.assertNotIn("Traceback", res.stderr)
        self.assertIn("[FAIL] llm_rope_positions_bf16:qs_fus__llm_rope_positions_bf16", res.stdout)
        self.assertIn("diff=", res.stdout)

    def test_mutant_changed_math_mode_reaches_air_comparison(self) -> None:
        """Mutating a KGDAG graph math group flows through build dump into AIR comparison with zero script edits."""
        mut_repo = _copy_worktree_for_mutant(self.tmp, "mut-math-mode")
        gfile = mut_repo / "packages/quickgroup-llm/src/graphs.zig"
        orig = gfile.read_text(encoding="utf-8")
        needle = "const GROUP_DEFAULTS: fusion.gen_table.GroupDefaults = .{"
        self.assertIn(needle, orig)
        gfile.write_text(
            orig.replace(
                needle,
                "pub const meta_llm_fused_gate_up_bf16: fusion.gen_table.GraphMeta = .{ .group = .native_precise };\n"
                + needle,
                1,
            ),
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
                "llm_fused_gate_up_bf16:qs_fus__llm_fused_gate_up_bf16",
            ],
            mock_bin=self._active_mock_bin(),
        )
        self.assertNotEqual(res.returncode, 0, f"expected math-mode mutant to fail:\n{res.stdout}")
        self.assertNotIn("Traceback", res.stderr)
        self.assertIn("emitted compile-option mismatch", res.stdout)
        self.assertIn("[FAIL] llm_fused_gate_up_bf16:qs_fus__llm_fused_gate_up_bf16", res.stdout)
        self.assertIn("diff=", res.stdout)

    def test_mutant_changed_entry_point_reaches_air_comparison(self) -> None:
        """Renaming an entry point in quickgroup-llm flows through build dump into AIR comparison with zero script edits."""
        mut_repo = _copy_worktree_for_mutant(self.tmp, "mut-entry-point")
        root_zig = mut_repo / "packages/quickgroup-llm/root.zig"
        part_qk = mut_repo / "packages/quickgroup-llm/kernels/qs_llm_argmax_partials.qk.hpp"
        orig_root = root_zig.read_text(encoding="utf-8")
        orig_part = part_qk.read_text(encoding="utf-8")
        self.assertIn('"qs_llm_argmax_partials_f32"', orig_root)
        self.assertIn("qs_llm_argmax_partials_f32", orig_part)
        root_zig.write_text(
            orig_root.replace('"qs_llm_argmax_partials_f32"', '"qs_llm_argmax_partials_f32_mut"', 1),
            encoding="utf-8",
        )
        part_qk.write_text(
            orig_part.replace("qs_llm_argmax_partials_f32", "qs_llm_argmax_partials_f32_mut", 1),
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
                "argmax_partials",
            ],
            mock_bin=self._active_mock_bin(),
        )
        self.assertNotEqual(res.returncode, 0, f"expected entry-point mutant to fail:\n{res.stdout}")
        self.assertNotIn("Traceback", res.stderr)
        self.assertIn("emitted entry-point list mismatch", res.stdout)
        self.assertIn("qs_llm_argmax_partials_f32_mut", res.stdout)
        self.assertIn("[FAIL] argmax_partials:qs_llm_argmax_partials_f32", res.stdout)
        self.assertIn("[FAIL] argmax_partials:qs_llm_argmax_partials_f32_mut", res.stdout)

    @unittest.skipUnless(_has_real_metal(), "real xcrun metal compiler unavailable")
    def test_real_metal_default_invocation_passes(self) -> None:
        res = _run_checker(
            [
                "--baseline-dump",
                str(self._shared_dump),
                "--candidate-dump",
                str(self._shared_dump),
                "--kernels",
                "llm_greedy_argmax_bf16:qs_fus__llm_greedy_argmax_bf16",
                "llm_fused_gate_up_bf16:qs_fus__llm_fused_gate_up_bf16",
            ]
        )
        self.assertEqual(res.returncode, 0, f"stdout:\n{res.stdout}\nstderr:\n{res.stderr}")
        self.assertNotIn("Traceback", res.stderr)
        self.assertIn("[PASS] llm_greedy_argmax_bf16:qs_fus__llm_greedy_argmax_bf16", res.stdout)
        self.assertIn("[PASS] llm_fused_gate_up_bf16:qs_fus__llm_fused_gate_up_bf16", res.stdout)

    @unittest.skipUnless(_has_real_metal(), "real xcrun metal compiler unavailable")
    def test_real_metal_all_llm_units_pass(self) -> None:
        manifest = json.loads((self._shared_dump / "manifest.json").read_text(encoding="utf-8"))
        expected_entries = []
        for u in manifest["units"]:
            uid = u.get("id") or ""
            name = u.get("name") or ""
            if uid.startswith("kg_llm_"):
                disp = uid[len("kg_llm_") :]
                for entry in u["entries"]:
                    expected_entries.append(f"{disp}:{entry}")
            elif u.get("is_generated") and name.startswith("llm_") and name.endswith("_metal.metal"):
                disp = name.removesuffix("_metal.metal")
                for entry in u["entries"]:
                    expected_entries.append(f"{disp}:{entry}")
        self.assertGreaterEqual(len(expected_entries), 16)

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

    def test_undeclared_kernel_change_prints_exact_trailer_hint(self) -> None:
        """#1340: undeclared kernel AIR change fails and prints the exact AIR-Change trailer to add."""
        cand_dir, m_path, data = self._copy_shared_dump("cand-1340-undeclared")
        self._mutate_unit_source(cand_dir, data, "llm_greedy_argmax_bf16_metal.metal", "\n// air mutation\n")
        m_path.write_text(json.dumps(data), encoding="utf-8")

        res = _run_checker(
            [
                "--baseline-dump",
                str(self._shared_dump),
                "--candidate-dump",
                str(cand_dir),
                "--skip-negative",
            ],
            mock_bin=self.mock_bin,
        )
        self.assertNotEqual(res.returncode, 0, f"expected undeclared change to fail:\n{res.stdout}")
        self.assertNotIn("Traceback", res.stderr)
        self.assertIn("AIR-Change: llm_greedy_argmax_bf16_metal.metal #<issue>", res.stdout)

    def test_declared_unit_trailer_passes_and_prints_declared_summary(self) -> None:
        """#1340: adding AIR-Change: <unit_id> #<issue> passes and lists the unit as [DECLARED] with diff summary."""
        cand_dir, m_path, data = self._copy_shared_dump("cand-1340-declared")
        self._mutate_unit_source(cand_dir, data, "llm_greedy_argmax_bf16_metal.metal", "\n// intentional air change\n")
        m_path.write_text(json.dumps(data), encoding="utf-8")
        repo, rev_range = self._make_trailer_repo(
            "repo-1340-declared",
            ["feat(llm): intentional core kernel update\n\nAIR-Change: llm_greedy_argmax_bf16_metal.metal #1340\nCloses #1340"],
        )

        res = _run_checker(
            [
                "--repo-root",
                str(repo),
                "--baseline-dump",
                str(self._shared_dump),
                "--candidate-dump",
                str(cand_dir),
                "--trailer-range",
                rev_range,
                "--skip-negative",
            ],
            mock_bin=self.mock_bin,
        )
        self.assertEqual(res.returncode, 0, f"stdout:\n{res.stdout}\nstderr:\n{res.stderr}")
        self.assertNotIn("Traceback", res.stderr)
        self.assertIn("[DECLARED] llm_greedy_argmax_bf16_metal.metal", res.stdout)
        self.assertIn("#1340", res.stdout)
        self.assertIn("Declared AIR changes", res.stdout)
        self.assertIn("diff=", res.stdout)

    def test_declared_unit_without_change_fails(self) -> None:
        """#1340: declaring AIR-Change for a unit with no AIR/flag/entry change fails."""
        repo, rev_range = self._make_trailer_repo(
            "repo-1340-unchanged",
            ["chore(llm): stale declaration\n\nAIR-Change: llm_greedy_argmax_bf16_metal.metal #1340"],
        )

        res = _run_checker(
            [
                "--repo-root",
                str(repo),
                "--baseline-dump",
                str(self._shared_dump),
                "--candidate-dump",
                str(self._shared_dump),
                "--trailer-range",
                rev_range,
                "--skip-negative",
            ],
            mock_bin=self.mock_bin,
        )
        self.assertNotEqual(res.returncode, 0, f"expected unchanged declared unit to fail:\n{res.stdout}")
        self.assertNotIn("Traceback", res.stderr)
        self.assertIn("[FAIL]", res.stdout + res.stderr)
        self.assertIn("no AIR, flag, or entry-point change", res.stdout + res.stderr)

    def test_trailer_without_issue_number_or_wildcard_fails(self) -> None:
        """#1340: missing/invalid issue number, wildcards, and unknown unit IDs all fail closed."""
        cand_dir, m_path, data = self._copy_shared_dump("cand-1340-bad-trailers")
        self._mutate_unit_source(cand_dir, data, "llm_greedy_argmax_bf16_metal.metal", "\n// mutation\n")
        m_path.write_text(json.dumps(data), encoding="utf-8")

        bad_trailers = [
            ("missing_issue", "AIR-Change: llm_greedy_argmax_bf16_metal.metal"),
            ("no_hash_issue", "AIR-Change: llm_greedy_argmax_bf16_metal.metal 1340"),
            ("zero_issue", "AIR-Change: llm_greedy_argmax_bf16_metal.metal #0"),
            ("extra_tokens", "AIR-Change: llm_greedy_argmax_bf16_metal.metal #1340 extra"),
            ("wildcard_star", "AIR-Change: * #1340"),
            ("wildcard_all", "AIR-Change: all #1340"),
            ("header_wildcard", "AIR-Change: header:packages/quickgroup-* #1340"),
            ("unknown_unit", "AIR-Change: kg_llm_nonexistent #1340"),
        ]
        for label, trailer_line in bad_trailers:
            with self.subTest(case=label):
                repo, rev_range = self._make_trailer_repo(
                    f"repo-1340-bad-{label}",
                    [f"feat(llm): test {label}\n\n{trailer_line}"],
                )
                res = _run_checker(
                    [
                        "--repo-root",
                        str(repo),
                        "--baseline-dump",
                        str(self._shared_dump),
                        "--candidate-dump",
                        str(cand_dir),
                        "--trailer-range",
                        rev_range,
                        "--skip-negative",
                    ],
                    mock_bin=self.mock_bin,
                )
                self.assertNotEqual(res.returncode, 0, f"{label} unexpectedly passed:\n{res.stdout}")
                self.assertNotIn("Traceback", res.stderr)
                self.assertIn("[FAIL]", res.stderr + res.stdout)

    def test_flag_only_change_requires_declaration_and_passes_when_declared(self) -> None:
        """#1340: compile-flag-only change (math_mode.zig) fails without trailer and passes with trailer."""
        cand_dir, m_path, data = self._copy_shared_dump("cand-1340-flag-only")
        trans_u = self._find_unit(data, "llm_fused_gate_up_bf16_metal.metal")
        trans_u["modes"][0]["mode"] = "precise"
        trans_u["modes"][0]["cli_flags"] = [
            "-fmetal-math-mode=safe",
            "-fmetal-math-fp32-functions=precise",
            "-DQS_REQUIRE_PRECISE=1",
        ]
        m_path.write_text(json.dumps(data), encoding="utf-8")

        res_undeclared = _run_checker(
            [
                "--baseline-dump",
                str(self._shared_dump),
                "--candidate-dump",
                str(cand_dir),
                "--skip-negative",
            ],
            mock_bin=self.mock_bin,
        )
        self.assertNotEqual(res_undeclared.returncode, 0, f"expected undeclared flag change to fail:\n{res_undeclared.stdout}")
        self.assertIn("AIR-Change: llm_fused_gate_up_bf16_metal.metal #<issue>", res_undeclared.stdout)

        repo, rev_range = self._make_trailer_repo(
            "repo-1340-flag-declared",
            ["feat(metal): switch transcendental math mode\n\nAIR-Change: llm_fused_gate_up_bf16_metal.metal #1340"],
        )
        res_declared = _run_checker(
            [
                "--repo-root",
                str(repo),
                "--baseline-dump",
                str(self._shared_dump),
                "--candidate-dump",
                str(cand_dir),
                "--trailer-range",
                rev_range,
                "--skip-negative",
            ],
            mock_bin=self.mock_bin,
        )
        self.assertEqual(res_declared.returncode, 0, f"stdout:\n{res_declared.stdout}\nstderr:\n{res_declared.stderr}")
        self.assertIn("[DECLARED] llm_fused_gate_up_bf16_metal.metal", res_declared.stdout)

    def test_header_trailer_scope_and_anti_wildcard_enforcement(self) -> None:
        """#1340: AIR-Change: header:<path> #<issue> covers only including units when the header actually changed."""
        abi_hdr = "packages/quickgroup-llm/kernels/qs_llm_abi.h"
        kernel_hdr = "packages/quickgroup-common/include/qs_kernel.h"

        # Case A: qs_llm_abi.h changed + kg_llm_argmax_partials AIR changed -> PASS with header trailer.
        cand_ok, m_ok, data_ok = self._copy_shared_dump("cand-1340-hdr-ok")
        self._mutate_unit_source(cand_ok, data_ok, "kg_llm_argmax_partials", "\n// abi header change\n")
        for hdr in self._find_unit(data_ok, "kg_llm_argmax_partials")["headers"]:
            if hdr["path"] == abi_hdr:
                hdr["sha256"] = "a" * 64
        m_ok.write_text(json.dumps(data_ok), encoding="utf-8")
        repo_ok, range_ok = self._make_trailer_repo(
            "repo-1340-hdr-ok",
            [f"feat(llm): update llm abi header\n\nAIR-Change: header:{abi_hdr} #1340"],
        )
        res_ok = _run_checker(
            [
                "--repo-root",
                str(repo_ok),
                "--baseline-dump",
                str(self._shared_dump),
                "--candidate-dump",
                str(cand_ok),
                "--trailer-range",
                range_ok,
                "--skip-negative",
            ],
            mock_bin=self.mock_bin,
        )
        self.assertEqual(res_ok.returncode, 0, f"stdout:\n{res_ok.stdout}\nstderr:\n{res_ok.stderr}")
        self.assertIn("[DECLARED] kg_llm_argmax_partials", res_ok.stdout)
        self.assertIn(f"header:{abi_hdr}", res_ok.stdout)

        # Case B: qs_llm_abi.h changed, but llm_greedy_argmax_bf16_metal.metal ALSO changed (does not include qs_llm_abi.h) -> FAIL.
        cand_leak, m_leak, data_leak = self._copy_shared_dump("cand-1340-hdr-leak")
        self._mutate_unit_source(cand_leak, data_leak, "kg_llm_argmax_partials", "\n// abi header change\n")
        self._mutate_unit_source(cand_leak, data_leak, "llm_greedy_argmax_bf16_metal.metal", "\n// unrelated core change\n")
        for hdr in self._find_unit(data_leak, "kg_llm_argmax_partials")["headers"]:
            if hdr["path"] == abi_hdr:
                hdr["sha256"] = "b" * 64
        m_leak.write_text(json.dumps(data_leak), encoding="utf-8")
        res_leak = _run_checker(
            [
                "--repo-root",
                str(repo_ok),
                "--baseline-dump",
                str(self._shared_dump),
                "--candidate-dump",
                str(cand_leak),
                "--trailer-range",
                range_ok,
                "--skip-negative",
            ],
            mock_bin=self.mock_bin,
        )
        self.assertNotEqual(res_leak.returncode, 0, f"header:qs_llm_abi.h must not cover llm_greedy_argmax_bf16_metal.metal:\n{res_leak.stdout}")
        self.assertIn("AIR-Change: llm_greedy_argmax_bf16_metal.metal #<issue>", res_leak.stdout)

        # Case C: anti-wildcard — kg_llm_argmax_partials changed, qs_kernel.h NOT modified, header:qs_kernel.h declared -> FAIL.
        cand_wild, m_wild, data_wild = self._copy_shared_dump("cand-1340-hdr-wild")
        self._mutate_unit_source(cand_wild, data_wild, "kg_llm_argmax_partials", "\n// direct partials change\n")
        m_wild.write_text(json.dumps(data_wild), encoding="utf-8")
        repo_wild, range_wild = self._make_trailer_repo(
            "repo-1340-hdr-wild",
            [f"feat(llm): attempt wildcard via unchanged header\n\nAIR-Change: header:{kernel_hdr} #1340"],
        )
        res_wild = _run_checker(
            [
                "--repo-root",
                str(repo_wild),
                "--baseline-dump",
                str(self._shared_dump),
                "--candidate-dump",
                str(cand_wild),
                "--trailer-range",
                range_wild,
                "--skip-negative",
            ],
            mock_bin=self.mock_bin,
        )
        self.assertNotEqual(res_wild.returncode, 0, f"unmodified header must not act as wildcard:\n{res_wild.stdout}")
        self.assertIn("was not modified", res_wild.stdout + res_wild.stderr)

        # Case D: header sha changed (comment-only), but 0 units changed AIR/flags/entries -> FAIL.
        cand_noop, m_noop, data_noop = self._copy_shared_dump("cand-1340-hdr-noop")
        for hdr in self._find_unit(data_noop, "kg_llm_argmax_partials")["headers"]:
            if hdr["path"] == abi_hdr:
                hdr["sha256"] = "c" * 64
        m_noop.write_text(json.dumps(data_noop), encoding="utf-8")
        res_noop = _run_checker(
            [
                "--repo-root",
                str(repo_ok),
                "--baseline-dump",
                str(self._shared_dump),
                "--candidate-dump",
                str(cand_noop),
                "--trailer-range",
                range_ok,
                "--skip-negative",
            ],
            mock_bin=self.mock_bin,
        )
        self.assertNotEqual(res_noop.returncode, 0, f"header declaration with 0 changed units must fail:\n{res_noop.stdout}")
        self.assertIn("no AIR, flag, or entry-point change", res_noop.stdout + res_noop.stderr)

    def test_prose_air_change_in_commit_body_is_ignored(self) -> None:
        """#1340: AIR-Change mentioned in commit prose (not trailer block) neither satisfies nor fails a check."""
        repo, rev_range = self._make_trailer_repo(
            "repo-1340-prose",
            [
                "docs(ci): describe trailer format\n\n"
                "Prose paragraph mentioning:\n"
                "AIR-Change: llm_greedy_argmax_bf16_metal.metal #1340\n"
                "is not a commit trailer block.\n\n"
                "Closes #1340"
            ],
        )
        # Unchanged dumps + prose mention -> PASS (not treated as unused trailer).
        res_same = _run_checker(
            [
                "--repo-root",
                str(repo),
                "--baseline-dump",
                str(self._shared_dump),
                "--candidate-dump",
                str(self._shared_dump),
                "--trailer-range",
                rev_range,
                "--skip-negative",
            ],
            mock_bin=self.mock_bin,
        )
        self.assertEqual(res_same.returncode, 0, f"prose should be ignored:\n{res_same.stdout}\n{res_same.stderr}")

        # Changed dump + prose mention only -> FAIL (prose cannot declare a change).
        cand_dir, m_path, data = self._copy_shared_dump("cand-1340-prose-change")
        self._mutate_unit_source(cand_dir, data, "llm_greedy_argmax_bf16_metal.metal", "\n// real change\n")
        m_path.write_text(json.dumps(data), encoding="utf-8")
        res_diff = _run_checker(
            [
                "--repo-root",
                str(repo),
                "--baseline-dump",
                str(self._shared_dump),
                "--candidate-dump",
                str(cand_dir),
                "--trailer-range",
                rev_range,
                "--skip-negative",
            ],
            mock_bin=self.mock_bin,
        )
        self.assertNotEqual(res_diff.returncode, 0, f"prose must not satisfy declaration:\n{res_diff.stdout}")

    @unittest.skipUnless(_has_real_metal(), "real xcrun metal compiler unavailable")
    def test_real_metal_comment_only_change_passes_without_declaration_and_fails_if_declared(self) -> None:
        """#1340: comment-only source change with identical real-Metal AIR passes undeclared and fails if declared."""
        cand_dir, m_path, data = self._copy_shared_dump("cand-1340-comment-only")
        self._mutate_unit_source(cand_dir, data, "llm_greedy_argmax_bf16_metal.metal", "\n// comment-only edit with identical AIR\n")
        m_path.write_text(json.dumps(data), encoding="utf-8")

        # Undeclared: PASS!
        res_pass = _run_checker(
            [
                "--baseline-dump",
                str(self._shared_dump),
                "--candidate-dump",
                str(cand_dir),
                "--skip-negative",
                "--unit",
                "llm_greedy_argmax_bf16",
            ]
        )
        self.assertEqual(res_pass.returncode, 0, f"stdout:\n{res_pass.stdout}\nstderr:\n{res_pass.stderr}")
        self.assertNotIn("[DECLARED]", res_pass.stdout)

        # Declared despite identical AIR: FAIL!
        repo, rev_range = self._make_trailer_repo(
            "repo-1340-comment-declared",
            ["style(llm): comment edit\n\nAIR-Change: llm_greedy_argmax_bf16_metal.metal #1340"],
        )
        res_fail = _run_checker(
            [
                "--repo-root",
                str(repo),
                "--baseline-dump",
                str(self._shared_dump),
                "--candidate-dump",
                str(cand_dir),
                "--trailer-range",
                rev_range,
                "--skip-negative",
                "--unit",
                "llm_greedy_argmax_bf16",
            ]
        )
        self.assertNotEqual(res_fail.returncode, 0, f"comment-only change with AIR-Change trailer must fail:\n{res_fail.stdout}")
        self.assertIn("no AIR, flag, or entry-point change", res_fail.stdout + res_fail.stderr)


if __name__ == "__main__":
    unittest.main()
