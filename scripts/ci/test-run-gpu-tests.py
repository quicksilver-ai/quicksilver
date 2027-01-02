#!/usr/bin/env python3
"""Unit and live-binary tests for scripts/ci/run-gpu-tests.py."""

from __future__ import annotations

import errno
import importlib.util
import os
import pathlib
import re
import shlex
import shutil
import stat
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
RUNNER = REPO_ROOT / "scripts" / "ci" / "run-gpu-tests.py"
FIXTURE_ZIG = REPO_ROOT / "scripts" / "ci" / "gpu-test-runner-fixture.zig"
TEST_RUNNER_ZIG = REPO_ROOT / "scripts" / "ci" / "gpu_test_runner.zig"

# Zig names a test by the path of its file below the test root, gpu_tests.zig at the top of the repository:
# `packages.quicksilver-core.gpu_tests.<area>.test.<name>` is in packages/quicksilver-core/gpu_tests/<area>.zig.
GPU_TEST_NAME_RE = re.compile(r"(packages\.quicksilver-core\.gpu_tests\.\w+|packages\.(?:[\w-]+\.)+test\.gpu\.\w+)\.test\.(.+)")


def gpu_test_source(full_name: str) -> tuple[pathlib.Path, str]:
    """The file and the name in it of a GPU test."""
    m = GPU_TEST_NAME_RE.fullmatch(full_name)
    if m is None:
        raise AssertionError(f"not a GPU test name: {full_name}")
    return REPO_ROOT / (m.group(1).replace(".", "/") + ".zig"), m.group(2)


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
        if action == "close_stdout_and_hang":
            sys.stdout.flush()
            os.close(1)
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
                [zig, "test", str(FIXTURE_ZIG), "--test-runner", str(TEST_RUNNER_ZIG), "--test-no-exec", f"-femit-bin={fixture_bin}"],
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
        allow_path = REPO_ROOT / "packages" / "quicksilver-core" / "gpu_tests_skip_allowlist.txt"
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
        for entry in entries:
            src_path, test_name = gpu_test_source(entry)
            self.assertTrue(src_path.is_file(), f"allow-list entry names no file: {entry}")
            gpu_tests_src = src_path.read_text(encoding="utf-8")
            self.assertIn(f'test "{test_name}"', gpu_tests_src, f"stale allow-list entry: {entry}")

        # Reverse check: every GPU test in gpu_tests.zig's imported modules that unconditionally
        # skips on non-NAX hardware (via `try [common.]requireNax(<ctx>.info, ...)` or
        # `if (!<ctx>.supportsNax()) return error.SkipZigTest`) must be registered in either
        # packages/quicksilver-core/gpu_tests_skip_allowlist.txt or scripts/abi/parity-host-dependent.tsv, otherwise
        # Lane A (non-NAX CI Mac) fails with SKIP (DISALLOWED).
        spec = importlib.util.spec_from_file_location("run_gpu_tests_allowlist_check", RUNNER)
        assert spec and spec.loader
        runner_mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(runner_mod)
        host_dep_entries = runner_mod.load_host_dependent_gpu_tests(
            REPO_ROOT / "scripts" / "abi" / "parity-host-dependent.tsv"
        )
        allowed_all = seen | host_dep_entries
        gpu_root = (REPO_ROOT / "gpu_tests.zig").read_text(encoding="utf-8")
        imported_files = re.findall(r'@import\("([^"]+\.zig)"\)', gpu_root)
        self.assertGreater(len(imported_files), 20)
        test_hdr_re = re.compile(r'(?m)^test\s+"([^"]+)"\s*\{')
        nax_skip_re = re.compile(
            r'try\s+(?:common\.)?requireNax\([^,]*\.info\b'
            r'|if\s*\(\s*![^)]*\.supportsNax\(\)\s*\)\s*return\s+error\.SkipZigTest\b'
        )
        unlisted_nax_skips: list[str] = []
        for fname in imported_files:
            module = fname.removesuffix(".zig").replace("/", ".")
            src = (REPO_ROOT / fname).read_text(encoding="utf-8")
            matches = list(test_hdr_re.finditer(src))
            for idx, m in enumerate(matches):
                end = matches[idx + 1].start() if idx + 1 < len(matches) else len(src)
                body = src[m.start():end]
                if nax_skip_re.search(body):
                    full_name = f"{module}.test.{m.group(1)}"
                    if full_name not in allowed_all:
                        unlisted_nax_skips.append(full_name)
        self.assertEqual(
            unlisted_nax_skips,
            [],
            f"NAX-skipping GPU tests missing from packages/quicksilver-core/gpu_tests_skip_allowlist.txt: {unlisted_nax_skips}",
        )

    def test_no_skips_names_the_skipped_test_and_excludes_the_lists(self) -> None:
        allow = self.td / "allow.txt"
        allow.write_text("gpu_tests.test.b\n", encoding="utf-8")
        skips = write_mock_binary(self.td, "mock-skips", ["gpu_tests.test.a", "gpu_tests.test.b"], [(0, 0, 0), (2, 0, 0)])
        self.assertEqual(self._run("--binary", str(skips), "--allowlist", str(allow)).returncode, 0)
        res = self._run("--binary", str(skips), "--no-skips")
        self.assertEqual(res.returncode, 1, res.stderr + res.stdout)
        self.assertIn("SKIP (DISALLOWED): gpu_tests.test.b", res.stdout)

        clean = write_mock_binary(self.td, "mock-clean", ["gpu_tests.test.a"], [(0, 0, 0)])
        self.assertEqual(self._run("--binary", str(clean), "--no-skips").returncode, 0)
        for more in (["--allowlist", str(allow)], ["--host-dependent-tsv", str(allow)], ["--probe-mode"]):
            res = self._run("--binary", str(clean), "--no-skips", *more)
            self.assertEqual(res.returncode, 2, res.stderr + res.stdout)
            self.assertIn("--no-skips excludes", res.stderr)

    def test_require_test_passes_when_required_tests_pass(self) -> None:
        mock = write_mock_binary(
            self.td,
            "mock-req-ok",
            ["gpu_tests.test.req_a", "gpu_tests.test.req_b", "gpu_tests.test.skip_ok"],
            [(0, 0, 0), (0, 0, 0), (2, 0, 0)],
        )
        allow = self.td / "allow.txt"
        allow.write_text("gpu_tests.test.skip_ok\n", encoding="utf-8")
        res = self._run(
            "--binary", str(mock),
            "--allowlist", str(allow),
            "--require-test", "gpu_tests.test.req_a",
            "--require-test", "gpu_tests.test.req_b",
        )
        self.assertEqual(res.returncode, 0, res.stderr + res.stdout)
        parsed = parse_summary(res.stdout)
        self.assertEqual(parsed["passed"], 2)
        self.assertEqual(parsed["skipped_allowed_count"], 1)
        self.assertEqual(parsed["failed_count"], 0)

    def test_require_test_fails_when_missing_from_binary(self) -> None:
        mock = write_mock_binary(
            self.td,
            "mock-req-missing",
            ["gpu_tests.test.req_a"],
            [(0, 0, 0)],
        )
        allow = self.td / "allow.txt"
        allow.write_text("", encoding="utf-8")
        res = self._run(
            "--binary", str(mock),
            "--allowlist", str(allow),
            "--require-test", "gpu_tests.test.req_a",
            "--require-test", "gpu_tests.test.dropped_by_filter",
        )
        self.assertEqual(res.returncode, 1, res.stderr + res.stdout)
        parsed = parse_summary(res.stdout)
        failed = parsed["failed"]
        assert isinstance(failed, dict)
        self.assertIn("gpu_tests.test.dropped_by_filter", failed)
        self.assertIn("required test", failed["gpu_tests.test.dropped_by_filter"])

    def test_require_test_fails_when_skipped_even_if_allowlisted(self) -> None:
        mock = write_mock_binary(
            self.td,
            "mock-req-skip",
            ["gpu_tests.test.req_skip"],
            [(2, 0, 0)],
        )
        allow = self.td / "allow.txt"
        allow.write_text("gpu_tests.test.req_skip\n", encoding="utf-8")
        res = self._run(
            "--binary", str(mock),
            "--allowlist", str(allow),
            "--require-test", "gpu_tests.test.req_skip",
        )
        self.assertEqual(res.returncode, 1, res.stderr + res.stdout)
        parsed = parse_summary(res.stdout)
        failed = parsed["failed"]
        assert isinstance(failed, dict)
        self.assertIn("gpu_tests.test.req_skip", failed)
        self.assertIn("required test", failed["gpu_tests.test.req_skip"])

    def test_require_test_rejects_empty_name(self) -> None:
        mock = write_mock_binary(
            self.td,
            "mock-req-empty",
            ["gpu_tests.test.a"],
            [(0, 0, 0)],
        )
        allow = self.td / "allow.txt"
        allow.write_text("", encoding="utf-8")
        res = self._run(
            "--binary", str(mock),
            "--allowlist", str(allow),
            "--require-test", "",
        )
        self.assertEqual(res.returncode, 2, res.stderr + res.stdout)
        self.assertIn("--require-test must be non-empty", res.stderr)

    def test_ci_wires_verify_readonly_inputs_gates(self) -> None:
        ci_text = (REPO_ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")

        def extract_job_body(job_id: str) -> str:
            m = re.search(
                rf"(?ms)^  {re.escape(job_id)}:\n(.*?)(?=^  [a-zA-Z0-9_-]+:\n|\Z)",
                ci_text,
            )
            self.assertIsNotNone(m, f"{job_id} job missing from ci.yml")
            assert m is not None
            return m.group(1)

        # 1. Core headless read-only verification (`-Dverify-readonly-inputs=true`) and GPU read-only verification in `macos-ci`.
        mac_body = extract_job_body("macos-ci")
        self.assertRegex(
            mac_body,
            r"zig build verify-readonly-headless-test[^\n]*-Dprecompile-metal=false[^\n]*-Dverify-readonly-inputs=true",
            "ci.yml macos-ci must run zig build verify-readonly-headless-test -Dprecompile-metal=false -Dverify-readonly-inputs=true",
        )

        # 2. GPU read-only input verification build + run-gpu-tests.py enforcement in `macos-ci`.
        joined = re.sub(r"\\\n\s*", " ", mac_body)
        self.assertRegex(
            joined,
            r"zig build gpu-test-build[^\n]*-Doptimize=ReleaseFast[^\n]*-Dprecompile-metal=true[^\n]*-Dverify-readonly-inputs=true",
            "ci.yml macos-ci must build gpu-test-build with ReleaseFast, -Dprecompile-metal=true, -Dverify-readonly-inputs=true",
        )
        verify_runner_lines = [
            line.strip()
            for line in joined.splitlines()
            if "scripts/ci/run-gpu-tests.py" in line and "--require-test" in line
        ]
        self.assertEqual(
            len(verify_runner_lines),
            1,
            f"expected one verify-readonly-inputs run-gpu-tests.py invocation with --require-test, found {verify_runner_lines}",
        )
        tokens = shlex.split(verify_runner_lines[0])
        self.assertIn("--no-skips", tokens)
        req_tests: list[str] = []
        for idx, tok in enumerate(tokens):
            if tok == "--require-test" and idx + 1 < len(tokens):
                req_tests.append(tokens[idx + 1])

        lane_a_runner_lines = [
            line.strip()
            for line in joined.splitlines()
            if "scripts/ci/run-gpu-tests.py" in line and "--require-test" not in line
        ]
        # The whole suite runs twice: as it is, where nothing may skip, and with NAX hidden. The pool test has a program for each Metal layer.
        runs = [shlex.split(line) for line in lane_a_runner_lines]
        self.assertEqual(
            [(pathlib.Path(r[r.index("--binary") + 1]).name, "--no-skips" in r, "--host-dependent-tsv" in r) for r in runs],
            [
                ("quicksilver-gpu-test", True, False),
                ("objc-pool-gpu-test", True, False),
                ("objc-pool-gpu-test-dbg", True, False),
                ("quicksilver-gpu-test", False, True),
            ],
        )
        coalescing_off = ["OBJC_DISABLE_AUTORELEASE_COALESCING=YES", "OBJC_DISABLE_AUTORELEASE_COALESCING_LRU=YES"]
        self.assertEqual(runs[1][:3], [*coalescing_off, "python3"])
        self.assertEqual(runs[2][:4], [*coalescing_off, "MTL_DEBUG_LAYER=1", "python3"])
        gpu_step = mac_body[mac_body.index("- name: Run Metal GPU test binary with skip allow-list") :].split("- name:", 2)[1]
        self.assertIn("          ./zig-out/bin/qs-quant-admit-rows || failed=1\n", gpu_step)
        self.assertEqual(gpu_step.count("|| failed=1\n"), 4)
        self.assertIn('          [ -z "${failed:-}" ]\n', gpu_step)
        hidden_step = mac_body[mac_body.index("- name: Run Metal GPU test binary with NAX hidden") :].split("- name:", 2)[1]
        self.assertIn('          QS_TEST_HIDE_NAX: "1"\n', hidden_step)
        self.assertEqual(mac_body.count("QS_TEST_HIDE_NAX"), 1)

        expected_required = {
            "packages.quickmlx.test.gpu.runtime.test.gpu: CustomKernel (MLX-compatible body + template + shape_infos) & ReplayGraph + SharedEvent",
            "packages.quickmlx.test.gpu.runtime.test.gpu: Wave 3B NativeGraph multi-round output lifetime & self-feedback 0-ULP vs PG=0",
            "packages.quickllm.test.gpu.runtime.test.gpu: #1022 WrapCache overlapping unequal spans (whole<->slice, reverse convergence, raw dual-handle refusal)",
            "packages.quickmlx.test.gpu.runtime.test.gpu: #875 CbC Metal reflection, compiler const refusal, and verify-readonly-inputs",
            "packages.quickmlx.test.gpu.runtime.test.gpu: #875 live encoder qs_ck dispatch refused under verify mode",
            "packages.quickllm.test.gpu.runtime.test.gpu: #875 MPP tensor<device const half> compile probe",
            "packages.quickmlx.test.gpu.residency.test.gpu: #875 CbC M03: declared in-place write orders cleanly and undeclared cast escape fails verify mode",
            "packages.quickmlx.test.gpu.residency.test.gpu: custom_kernel declared write_in_mask enforces immutable-storage and QUICKSILVER_STRICT_COW guards (#813)",
            "packages.quickmlx.test.gpu.residency.test.gpu: NativeGraph replay of a verified custom kernel, then eager operations (#1341)",
        }
        self.assertTrue(
            expected_required.issubset(set(req_tests)),
            f"ci.yml --require-test missing expected verify tests: {sorted(expected_required - set(req_tests))}",
        )
        for entry in req_tests:
            src_path, test_name = gpu_test_source(entry)
            self.assertTrue(src_path.is_file(), f"required test names no file: {entry}")
            self.assertIn(f'test "{test_name}"', src_path.read_text(encoding="utf-8"), f"stale required test: {entry}")

    def _load_runner_module(self):
        spec = importlib.util.spec_from_file_location("run_gpu_tests_under_test", RUNNER)
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod

    def test_killpg_eperm_on_crash_still_reports_crashing_test(self) -> None:
        # Regression test for #1245: if the binary crashes and _kill_proc_group sees poll()==None
        # while macOS killpg raises PermissionError (EPERM on an unreaped/dying process group),
        # run_suite must still reap the process and return the summary naming the crashed test.
        mod = self._load_runner_module()
        mock_bin = write_mock_binary(
            self.td,
            "mock-crash-eperm",
            ["t_ok", "t_boom", "t_never"],
            [(0, 0, 0), "crash", (0, 0, 0)],
        )
        log_out = self.td / "crash.log"
        orig_poll = subprocess.Popen.poll
        killpg_calls: list[tuple[int, int]] = []

        def fake_poll(proc_self):
            if not killpg_calls:
                return None
            return orig_poll(proc_self)

        def fake_killpg(pgid: int, sig: int) -> None:
            killpg_calls.append((pgid, sig))
            raise PermissionError(errno.EPERM, "Operation not permitted")

        with mock.patch.object(subprocess.Popen, "poll", autospec=True, side_effect=fake_poll), \
             mock.patch.object(mod.os, "killpg", side_effect=fake_killpg):
            rc, summary = mod.run_suite(
                binary=mock_bin,
                allowlist=set(),
                expected_zig_version="0.17.1",
                timeout_secs=10.0,
                probe_mode=False,
                log_out=log_out,
            )

        self.assertEqual(rc, 1)
        self.assertGreaterEqual(len(killpg_calls), 1, "expected _kill_proc_group to invoke os.killpg")
        self.assertIn("FAIL: t_boom [crashed/exited early", summary)
        self.assertTrue(log_out.is_file())

    def test_killpg_eperm_on_live_child_falls_back_to_terminate_and_reports(self) -> None:
        # When stdout hits EOF while the child is still alive and killpg raises PermissionError,
        # _kill_proc_group must fall back to proc.terminate()/kill(), reap it, and still report.
        mod = self._load_runner_module()
        mock_bin = write_mock_binary(
            self.td,
            "mock-eof-live",
            ["t_ok", "t_eof_live"],
            [(0, 0, 0), "close_stdout_and_hang"],
        )
        spawned: list[subprocess.Popen] = []
        orig_popen = subprocess.Popen

        def capture_popen(*args, **kwargs):
            p = orig_popen(*args, **kwargs)
            spawned.append(p)
            return p

        def fake_killpg(pgid: int, sig: int) -> None:
            raise PermissionError(errno.EPERM, "Operation not permitted")

        with mock.patch.object(mod.subprocess, "Popen", side_effect=capture_popen), \
             mock.patch.object(mod.os, "killpg", side_effect=fake_killpg):
            rc, summary = mod.run_suite(
                binary=mock_bin,
                allowlist=set(),
                expected_zig_version="0.17.1",
                timeout_secs=10.0,
                probe_mode=False,
                log_out=None,
            )

        self.assertEqual(rc, 1)
        self.assertIn("FAIL: t_eof_live [crashed/exited early", summary)
        self.assertEqual(len(spawned), 1)
        self.assertIsNotNone(spawned[0].poll(), "live child must be terminated and reaped")

    def test_host_dependent_tsv_allows_gpu_test_skips_and_rejects_overlap_and_bad_format(self) -> None:
        mock = write_mock_binary(
            self.td,
            "mock-hd",
            ["packages.quickgroup-ops.test.gpu.sdpa.test.a", "packages.quickgroup-ops.test.gpu.sdpa.test.hd_skip", "packages.quickgroup-ops.test.gpu.sdpa.test.allow_skip"],
            [(0, 0, 0), (2, 0, 0), (2, 0, 0)],
        )
        allow = self.td / "allow.txt"
        allow.write_text("packages.quickgroup-ops.test.gpu.sdpa.test.allow_skip\n", encoding="utf-8")
        tsv = self.td / "hd.tsv"
        tsv.write_text(
            "# comment\n"
            "kind\tid\tdevice\tremover\n"
            "parity\tmlx_log2\tApple Paravirtual device\t#919\n"
            "gpu_test\tpackages.quickgroup-ops.test.gpu.sdpa.test.hd_skip\tM5\t#667\n",
            encoding="utf-8",
        )
        res = self._run("--binary", str(mock), "--allowlist", str(allow), "--host-dependent-tsv", str(tsv))
        self.assertEqual(res.returncode, 0, res.stderr + res.stdout)
        parsed = parse_summary(res.stdout)
        self.assertEqual(parsed["passed"], 1)
        self.assertEqual(parsed["skipped_allowed_count"], 2)
        self.assertEqual(parsed["skipped_disallowed_count"], 0)

        # A parity row id must NOT be allowed as a GPU test skip.
        mock_parity = write_mock_binary(self.td, "mock-hd-parity", ["mlx_log2"], [(2, 0, 0)])
        res_p = self._run("--binary", str(mock_parity), "--allowlist", str(allow), "--host-dependent-tsv", str(tsv))
        self.assertEqual(res_p.returncode, 1)
        self.assertIn("SKIP (DISALLOWED): mlx_log2", res_p.stdout)

        # Overlap between --allowlist and --host-dependent-tsv must fail closed (rc 2).
        allow_dup = self.td / "allow-dup.txt"
        allow_dup.write_text("packages.quickgroup-ops.test.gpu.sdpa.test.hd_skip\n", encoding="utf-8")
        res_ov = self._run("--binary", str(mock), "--allowlist", str(allow_dup), "--host-dependent-tsv", str(tsv))
        self.assertEqual(res_ov.returncode, 2)
        self.assertIn("duplicate skip entries", res_ov.stderr)

        # Symlink / bad header / unknown kind / duplicate gpu_test row must fail closed (rc 2).
        sym_tsv = self.td / "sym.tsv"
        sym_tsv.symlink_to(tsv)
        self.assertEqual(self._run("--binary", str(mock), "--allowlist", str(allow), "--host-dependent-tsv", str(sym_tsv)).returncode, 2)
        bad_hdr = self.td / "bad-hdr.tsv"
        bad_hdr.write_text("id\tdevice\tremover\n", encoding="utf-8")
        self.assertEqual(self._run("--binary", str(mock), "--allowlist", str(allow), "--host-dependent-tsv", str(bad_hdr)).returncode, 2)
        bad_kind = self.td / "bad-kind.tsv"
        bad_kind.write_text("kind\tid\tdevice\tremover\nweird\tpackages.quickgroup-ops.test.gpu.sdpa.test.hd_skip\tM5\t#667\n", encoding="utf-8")
        self.assertEqual(self._run("--binary", str(mock), "--allowlist", str(allow), "--host-dependent-tsv", str(bad_kind)).returncode, 2)

    def test_parity_py_has_the_same_gpu_test_name_pattern(self) -> None:
        # Read as text: parity.py checks its tables when it is imported.
        parity = (REPO_ROOT / "scripts" / "abi" / "parity.py").read_text(encoding="utf-8")
        found = re.findall(r"(?m)^GPU_TEST_NAME_RE = re\.compile\(r'(.*)'\)$", parity)
        self.assertEqual(found, [GPU_TEST_NAME_RE.pattern])
        self.assertEqual(parity.count("test\\.gpu"), 1, "parity.py must use GPU_TEST_NAME_RE, not another copy")

    def test_checked_in_host_dependent_tsv_matches_gpu_tests_and_disjoint_from_allowlist(self) -> None:
        allow_path = REPO_ROOT / "packages" / "quicksilver-core" / "gpu_tests_skip_allowlist.txt"
        allow_entries = {
            line.strip()
            for line in allow_path.read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.strip().startswith("#")
        }
        tsv_path = REPO_ROOT / "scripts" / "abi" / "parity-host-dependent.tsv"
        lines = [line for line in tsv_path.read_text(encoding="utf-8").splitlines() if line and not line.startswith("#")]
        self.assertEqual(lines[0].split("\t"), ["kind", "id", "device", "remover"])
        gpu_entries = []
        for line in lines[1:]:
            kind, rid, device, remover = line.split("\t")
            if kind != "gpu_test":
                continue
            self.assertNotIn(rid, allow_entries, f"duplicate across allowlist and host-dependent TSV: {rid}")
            self.assertIn(device, {"M1", "M2", "M3", "M4", "M5"}, f"unexpected chip family: {device}")
            self.assertRegex(remover, r"^#[1-9][0-9]*$")
            src_path, test_name = gpu_test_source(rid)
            self.assertTrue(src_path.is_file(), f"host-dependent entry names no file: {rid}")
            self.assertIn(f'test "{test_name}"', src_path.read_text(encoding="utf-8"), f"stale host-dependent entry: {rid}")
            gpu_entries.append(rid)
        self.assertGreater(len(gpu_entries), 0)


if __name__ == "__main__":
    unittest.main()
