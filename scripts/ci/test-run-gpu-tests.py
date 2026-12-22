#!/usr/bin/env python3
"""Unit and live-binary tests for scripts/ci/run-gpu-tests.py."""

from __future__ import annotations

import os
import pathlib
import re
import shutil
import stat
import subprocess
import sys
import tempfile
import unittest

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
RUNNER = REPO_ROOT / "scripts" / "ci" / "run-gpu-tests.py"
FIXTURE_ZIG = REPO_ROOT / "scripts" / "ci" / "gpu-test-runner-fixture.zig"

MOCK_SERVER_TEMPLATE = """#!/usr/bin/env python3
import os, struct, sys, time

TESTS = {tests!r}
OUTCOMES = {outcomes!r}
STDERR_MSGS = {stderr_msgs!r}
EXIT_CODE = {exit_code!r}
ZIG_VERSION = {zig_version!r}
STARTUP_DELAY_SECS = {startup_delay_secs!r}

def send(tag, body=b""):
    sys.stdout.buffer.write(struct.pack("<II", tag, len(body)) + body)
    sys.stdout.buffer.flush()

def recv():
    hdr = sys.stdin.buffer.read(8)
    if len(hdr) < 8:
        return None, b""
    tag, blen = struct.unpack("<II", hdr)
    body = sys.stdin.buffer.read(blen) if blen else b""
    return tag, body

assert sys.argv[1:] == ["--listen=-"], f"bad args: {{sys.argv}}"
if STARTUP_DELAY_SECS > 0:
    time.sleep(STARTUP_DELAY_SECS)
send(0, ZIG_VERSION.encode("utf-8"))

while True:
    tag, body = recv()
    if tag is None or tag == 0:
        sys.exit(EXIT_CODE)
    if tag == 4:
        str_bytes = bytearray(b"\\x00")
        offsets = []
        for name in TESTS:
            offsets.append(len(str_bytes))
            str_bytes.extend(name.encode("utf-8") + b"\\x00")
        payload = struct.pack("<II", len(str_bytes), len(TESTS))
        for off in offsets:
            payload += struct.pack("<I", off)
        for _ in TESTS:
            payload += struct.pack("<I", 0)
        payload += bytes(str_bytes)
        send(3, payload)
    elif tag == 5:
        (idx,) = struct.unpack("<I", body)
        send(5)
        if idx in STDERR_MSGS:
            sys.stderr.write(STDERR_MSGS[idx])
            sys.stderr.flush()
        action = OUTCOMES[idx]
        if action == "crash":
            os._exit(134)
        if action == "hang":
            time.sleep(60)
        status, log_errs, leaks = action
        flags = (status & 0x3) | ((log_errs & ((1 << 30) - 1)) << 3) | ((leaks & ((1 << 31) - 1)) << 33)
        send(4, struct.pack("<IQ", idx, flags))
"""


def write_mock_binary(
    td: pathlib.Path,
    name: str,
    tests: list[str],
    outcomes: list,
    stderr_msgs: dict[int, str] | None = None,
    exit_code: int = 0,
    zig_version: str = "0.17.1",
    startup_delay_secs: float = 0.0,
) -> pathlib.Path:
    p = td / name
    p.write_text(
        MOCK_SERVER_TEMPLATE.format(
            tests=tests,
            outcomes=outcomes,
            stderr_msgs=stderr_msgs or {},
            exit_code=exit_code,
            zig_version=zig_version,
            startup_delay_secs=startup_delay_secs,
        ),
        encoding="utf-8",
    )
    p.chmod(p.stat().st_mode | stat.S_IXUSR)
    return p


def parse_summary(text: str) -> dict[str, object]:
    lines = text.splitlines()
    counts_match = re.match(
        r"^total: (\d+), executed: (\d+), passed: (\d+), skipped_allowed: (\d+), skipped_disallowed: (\d+), failed: (\d+)$",
        lines[3] if len(lines) > 3 else "",
    )
    assert counts_match is not None, f"malformed summary counts line:\n{text}"
    failed_entries: dict[str, str] = {}
    skipped_allowed: list[str] = []
    skipped_disallowed: list[str] = []
    for line in lines[4:]:
        if line.startswith("  FAIL: "):
            rest = line[len("  FAIL: "):]
            name, _, reason = rest.rpartition(" [")
            failed_entries[name] = reason.rstrip("]")
        elif line.startswith("  SKIP (allowed): "):
            skipped_allowed.append(line[len("  SKIP (allowed): "):])
        elif line.startswith("  SKIP (DISALLOWED): "):
            skipped_disallowed.append(line[len("  SKIP (DISALLOWED): "):])
    return {
        "header": lines[0],
        "zig_version": lines[1].removeprefix("zig_version: "),
        "total": int(counts_match.group(1)),
        "executed": int(counts_match.group(2)),
        "passed": int(counts_match.group(3)),
        "skipped_allowed_count": int(counts_match.group(4)),
        "skipped_disallowed_count": int(counts_match.group(5)),
        "failed_count": int(counts_match.group(6)),
        "skipped_allowed": skipped_allowed,
        "skipped_disallowed": skipped_disallowed,
        "failed": failed_entries,
    }


class RunGpuTestsUnit(unittest.TestCase):
    def setUp(self) -> None:
        self._td = tempfile.TemporaryDirectory(prefix="test-run-gpu-tests.")
        self.td = pathlib.Path(self._td.name)

    def tearDown(self) -> None:
        self._td.cleanup()

    def _run(self, *args: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [sys.executable, "-I", str(RUNNER), *args],
            text=True,
            capture_output=True,
            check=False,
        )

    def test_all_pass_and_allowed_skip_succeeds(self) -> None:
        mock = write_mock_binary(
            self.td,
            "mock-ok",
            ["gpu_tests.test.a", "gpu_tests.test.b_nax"],
            [(0, 0, 0), (2, 0, 0)],
            stderr_msgs={0: "[quicksilver] Skipping NAX section of mixed (Metal 4.0 NAX unavailable)\n"},
        )
        allow = self.td / "allow.txt"
        allow.write_text("# comment\ngpu_tests.test.b_nax\n", encoding="utf-8")
        summary = self.td / "summary.txt"
        res = self._run("--binary", str(mock), "--allowlist", str(allow), "--summary-out", str(summary))
        self.assertEqual(res.returncode, 0, res.stderr + res.stdout)
        text = summary.read_text(encoding="utf-8")
        self.assertTrue(text.startswith("pass 1, skip 1 (allowed), fail 0\n"), text)
        self.assertIn("SKIP (allowed): gpu_tests.test.b_nax", text)
        self.assertIn("Skipping NAX section of mixed", text)

    def test_disallowed_skip_fails_closed(self) -> None:
        mock = write_mock_binary(
            self.td,
            "mock-bad-skip",
            ["gpu_tests.test.a", "gpu_tests.test.unexpected_skip"],
            [(0, 0, 0), (2, 0, 0)],
        )
        allow = self.td / "allow.txt"
        allow.write_text("gpu_tests.test.other_nax\n", encoding="utf-8")
        summary = self.td / "summary.txt"
        res = self._run("--binary", str(mock), "--allowlist", str(allow), "--summary-out", str(summary))
        self.assertEqual(res.returncode, 1)
        text = summary.read_text(encoding="utf-8")
        self.assertIn("skip_disallowed 1", text)
        self.assertIn("SKIP (DISALLOWED): gpu_tests.test.unexpected_skip", text)

    def test_failed_test_and_leaks_and_log_errors_fail_closed(self) -> None:
        mock = write_mock_binary(
            self.td,
            "mock-fails",
            ["t_fail", "t_leak", "t_logerr"],
            [(1, 0, 0), (0, 0, 2), (0, 1, 0)],
        )
        allow = self.td / "allow.txt"
        allow.write_text("", encoding="utf-8")
        res = self._run("--binary", str(mock), "--allowlist", str(allow))
        self.assertEqual(res.returncode, 1)
        self.assertIn("fail 3 (first: t_fail)", res.stdout)
        self.assertIn("FAIL: t_leak [memory leaks=2]", res.stdout)
        self.assertIn("FAIL: t_logerr [log errors=1]", res.stdout)

    def test_mid_test_crash_names_crashing_test(self) -> None:
        mock = write_mock_binary(
            self.td,
            "mock-crash",
            ["t_ok", "t_boom", "t_never"],
            [(0, 0, 0), "crash", (0, 0, 0)],
        )
        allow = self.td / "allow.txt"
        allow.write_text("", encoding="utf-8")
        res = self._run("--binary", str(mock), "--allowlist", str(allow))
        self.assertEqual(res.returncode, 1)
        self.assertIn("FAIL: t_boom [crashed/exited early", res.stdout)

    def test_timeout_kills_hung_binary(self) -> None:
        # Simulate a slow mock startup (2 s) so a tight --timeout-secs that starves
        # startup fails on <startup> instead of reaching t_hang.
        mock = write_mock_binary(
            self.td, "mock-hang", ["t_hang"], ["hang"], startup_delay_secs=2.0
        )
        allow = self.td / "allow.txt"
        allow.write_text("", encoding="utf-8")
        res = self._run("--binary", str(mock), "--allowlist", str(allow), "--timeout-secs", "10")
        self.assertEqual(res.returncode, 1)
        self.assertIn("FAIL: t_hang [timeout", res.stdout)

    def test_missing_or_duplicate_allowlist_and_zero_tests_refused(self) -> None:
        mock0 = write_mock_binary(self.td, "mock-zero", [], [])
        allow_dup = self.td / "dup.txt"
        allow_dup.write_text("a\na\n", encoding="utf-8")
        self.assertEqual(self._run("--binary", str(mock0), "--allowlist", str(allow_dup)).returncode, 2)
        self.assertEqual(self._run("--binary", str(mock0), "--allowlist", str(self.td / "missing.txt")).returncode, 2)
        allow_empty = self.td / "empty.txt"
        allow_empty.write_text("", encoding="utf-8")
        res0 = self._run("--binary", str(mock0), "--allowlist", str(allow_empty))
        self.assertEqual(res0.returncode, 1)
        self.assertIn("reported 0 tests", res0.stdout)

    def test_probe_mode_records_skips_without_allowlist(self) -> None:
        mock = write_mock_binary(self.td, "mock-probe", ["t_ok", "t_skip"], [(0, 0, 0), (2, 0, 0)])
        res = self._run("--binary", str(mock), "--probe-mode")
        self.assertEqual(res.returncode, 0, res.stderr + res.stdout)
        self.assertIn("pass 1, skip 1 (allowed), fail 0", res.stdout)
        self.assertIn("SKIP (allowed): t_skip", res.stdout)

    def test_nonzero_shutdown_exit_fails_closed(self) -> None:
        mock = write_mock_binary(self.td, "mock-bad-exit", ["t_ok"], [(0, 0, 0)], exit_code=7)
        allow = self.td / "allow.txt"
        allow.write_text("", encoding="utf-8")
        res = self._run("--binary", str(mock), "--allowlist", str(allow))
        self.assertEqual(res.returncode, 1)
        self.assertIn("exited with status 7 after shutdown", res.stdout)

    def test_symlink_allowlist_refused(self) -> None:
        real_allow = self.td / "real.txt"
        real_allow.write_text("t_skip\n", encoding="utf-8")
        sym_allow = self.td / "sym.txt"
        sym_allow.symlink_to(real_allow)
        mock = write_mock_binary(self.td, "mock-sym", ["t_ok"], [(0, 0, 0)])
        self.assertEqual(self._run("--binary", str(mock), "--allowlist", str(sym_allow)).returncode, 2)

    def test_zig_version_mismatch_refused(self) -> None:
        mock = write_mock_binary(self.td, "mock-old-zig", ["t_ok"], [(0, 0, 0)], zig_version="0.99.0")
        allow = self.td / "allow.txt"
        allow.write_text("", encoding="utf-8")
        res = self._run("--binary", str(mock), "--allowlist", str(allow))
        self.assertEqual(res.returncode, 2)
        self.assertIn("zig_version mismatch", res.stderr)

    def test_relative_dot_binary_path_works(self) -> None:
        write_mock_binary(self.td, "rel-bin", ["t_ok"], [(0, 0, 0)])
        allow = self.td / "allow.txt"
        allow.write_text("", encoding="utf-8")
        res = subprocess.run(
            [sys.executable, "-I", str(RUNNER), "--binary", "./rel-bin", "--allowlist", str(allow)],
            cwd=self.td,
            text=True,
            capture_output=True,
            check=False,
        )
        self.assertEqual(res.returncode, 0, res.stderr + res.stdout)
        self.assertTrue(res.stdout.startswith("pass 1, skip 0 (allowed), fail 0\n"))

    def test_real_zig_fixture_binary_protocol_fidelity(self) -> None:
        fixture_bin_env = os.environ.get("QS_GPU_RUNNER_FIXTURE_BIN", "")
        if fixture_bin_env:
            fixture_bin = pathlib.Path(fixture_bin_env)
        else:
            zig = os.environ.get("ZIG") or shutil.which("zig")
            self.assertIsNotNone(zig, "zig must be on PATH or QS_GPU_RUNNER_FIXTURE_BIN must be set")
            fixture_bin = self.td / "gpu-runner-fixture"
            build = subprocess.run(
                [zig, "test", str(FIXTURE_ZIG), "--test-no-exec", f"-femit-bin={fixture_bin}"],
                cwd=self.td,
                text=True,
                capture_output=True,
                check=False,
            )
            self.assertEqual(build.returncode, 0, f"zig test build failed: {build.stderr}")

        allow = self.td / "fixture-allow.txt"
        allow.write_text("gpu-test-runner-fixture.test.skip\n", encoding="utf-8")
        summary_path = self.td / "fixture-summary.txt"
        res = self._run(
            "--binary", str(fixture_bin),
            "--allowlist", str(allow),
            "--summary-out", str(summary_path),
        )
        self.assertEqual(res.returncode, 1, res.stderr + res.stdout)
        parsed = parse_summary(summary_path.read_text(encoding="utf-8"))
        self.assertTrue(
            str(parsed["header"]).startswith("pass 1, skip 1 (allowed), skip_disallowed 0, fail 3"),
            parsed["header"],
        )
        self.assertEqual(parsed["total"], 5)
        self.assertEqual(parsed["executed"], 5)
        self.assertEqual(parsed["passed"], 1)
        self.assertEqual(parsed["skipped_allowed_count"], 1)
        self.assertEqual(parsed["skipped_disallowed_count"], 0)
        self.assertEqual(parsed["failed_count"], 3)
        self.assertEqual(parsed["skipped_allowed"], ["gpu-test-runner-fixture.test.skip"])
        failed = parsed["failed"]
        assert isinstance(failed, dict)
        self.assertIn("gpu-test-runner-fixture.test.fail", failed)
        self.assertIn("test failed", failed["gpu-test-runner-fixture.test.fail"])
        self.assertIn("gpu-test-runner-fixture.test.leak", failed)
        self.assertIn("memory leaks=1", failed["gpu-test-runner-fixture.test.leak"])
        self.assertIn("gpu-test-runner-fixture.test.log_err", failed)
        self.assertIn("log errors=1", failed["gpu-test-runner-fixture.test.log_err"])

        # Same real Zig binary with empty allow-list must flag skip as disallowed.
        empty_allow = self.td / "empty-allow.txt"
        empty_allow.write_text("", encoding="utf-8")
        summary_empty = self.td / "fixture-summary-empty.txt"
        res_empty = self._run(
            "--binary", str(fixture_bin),
            "--allowlist", str(empty_allow),
            "--summary-out", str(summary_empty),
        )
        self.assertEqual(res_empty.returncode, 1)
        parsed_empty = parse_summary(summary_empty.read_text(encoding="utf-8"))
        self.assertEqual(parsed_empty["skipped_allowed_count"], 0)
        self.assertEqual(parsed_empty["skipped_disallowed_count"], 1)
        self.assertEqual(parsed_empty["skipped_disallowed"], ["gpu-test-runner-fixture.test.skip"])
        self.assertEqual(parsed_empty["failed_count"], 3)

    def test_checked_in_allowlist_valid_and_matches_gpu_tests_zig(self) -> None:
        allow_path = REPO_ROOT / "src" / "gpu_tests_skip_allowlist.txt"
        entries = []
        seen = set()
        for raw in allow_path.read_text(encoding="utf-8").splitlines():
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            self.assertNotIn(line, seen, f"duplicate allow-list entry: {line}")
            seen.add(line)
            entries.append(line)
        self.assertGreater(len(entries), 0)
        # Zig names a test by its file: `gpu_tests.test.<name>` is in src/gpu_tests.zig and
        # `gpu_tests.<area>.test.<name>` is in src/gpu_tests/<area>.zig.
        for entry in entries:
            module, sep, test_name = entry.partition(".test.")
            parts = module.split(".")
            self.assertTrue(sep and parts[0] == "gpu_tests" and len(parts) <= 2, f"unexpected prefix: {entry}")
            src_path = REPO_ROOT / "src" / ("/".join(parts) + ".zig")
            self.assertTrue(src_path.is_file(), f"allow-list entry names no file: {entry}")
            gpu_tests_src = src_path.read_text(encoding="utf-8")
            self.assertIn(f'test "{test_name}"', gpu_tests_src, f"stale allow-list entry: {entry}")


if __name__ == "__main__":
    unittest.main()
