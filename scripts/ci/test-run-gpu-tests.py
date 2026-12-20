#!/usr/bin/env python3
"""Unit and live-binary tests for scripts/ci/run-gpu-tests.py."""

from __future__ import annotations

import os
import pathlib
import stat
import subprocess
import sys
import tempfile
import unittest

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
RUNNER = REPO_ROOT / "scripts" / "ci" / "run-gpu-tests.py"

MOCK_SERVER_TEMPLATE = """#!/usr/bin/env python3
import os, struct, sys, time

TESTS = {tests!r}
OUTCOMES = {outcomes!r}
STDERR_MSGS = {stderr_msgs!r}
EXIT_CODE = {exit_code!r}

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
send(0, b"0.17.1")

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
            time.sleep(30)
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
) -> pathlib.Path:
    p = td / name
    p.write_text(
        MOCK_SERVER_TEMPLATE.format(
            tests=tests,
            outcomes=outcomes,
            stderr_msgs=stderr_msgs or {},
            exit_code=exit_code,
        ),
        encoding="utf-8",
    )
    p.chmod(p.stat().st_mode | stat.S_IXUSR)
    return p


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
        mock = write_mock_binary(self.td, "mock-hang", ["t_hang"], ["hang"])
        allow = self.td / "allow.txt"
        allow.write_text("", encoding="utf-8")
        res = self._run("--binary", str(mock), "--allowlist", str(allow), "--timeout-secs", "1")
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

    def test_checked_in_allowlist_valid_and_matches_gpu_tests_zig(self) -> None:
        allow_path = REPO_ROOT / "src" / "gpu_tests_skip_allowlist.txt"
        gpu_tests_src = (REPO_ROOT / "src" / "gpu_tests.zig").read_text(encoding="utf-8")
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
        prefix = "gpu_tests.test."
        for entry in entries:
            self.assertTrue(entry.startswith(prefix), f"unexpected prefix: {entry}")
            test_name = entry[len(prefix):]
            self.assertIn(f'test "{test_name}"', gpu_tests_src, f"stale allow-list entry: {entry}")


if __name__ == "__main__":
    unittest.main()
