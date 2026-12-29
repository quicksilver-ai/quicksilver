#!/usr/bin/env python3
"""Run a Zig test binary over --listen=- and enforce an exact skip allow-list.

Shared by macOS CI (Lane A) and NAX hardware runs (Lane B). Speaks Zig's
std.zig.Server / std.zig.Client binary protocol so per-test pass/skip/fail,
memory leaks, log errors, and crashes are recorded unambiguously without
scraping interleaved stderr.
"""

from __future__ import annotations

import argparse
import os
import pathlib
import re
import select
import signal
import struct
import subprocess
import sys
import threading
import time

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
DEFAULT_ZIG_ZON = REPO_ROOT / "build.zig.zon"
MIN_ZIG_VER_RE = re.compile(r'\.minimum_zig_version\s*=\s*"([^"]+)"')

# std.zig.Client.Message.Tag
CLIENT_EXIT = 0
CLIENT_QUERY_TEST_METADATA = 4
CLIENT_RUN_TEST = 5

# std.zig.Server.Message.Tag
SERVER_ZIG_VERSION = 0
SERVER_TEST_METADATA = 3
SERVER_TEST_RESULTS = 4
SERVER_TEST_STARTED = 5

# std.zig.Server.Message.TestResults.Status (2-bit LSB of packed u64 flags)
STATUS_PASS = 0
STATUS_FAIL = 1
STATUS_SKIP = 2

NAX_SECTION_SKIP_PREFIX = "[quicksilver] Skipping NAX section of "


class ProtocolError(RuntimeError):
    pass


class RunTimeoutError(RuntimeError):
    pass


class VersionMismatchError(ValueError):
    pass


def load_pinned_zig_version(zon_path: pathlib.Path) -> str:
    if zon_path.is_symlink() or not zon_path.is_file():
        raise ValueError(f"build.zig.zon missing or not a regular file: {zon_path}")
    text = zon_path.read_text(encoding="utf-8")
    matches = MIN_ZIG_VER_RE.findall(text)
    if len(matches) != 1 or not matches[0].strip():
        raise ValueError(f"cannot read unique .minimum_zig_version from {zon_path}")
    return matches[0].strip()


HOST_DEPENDENT_COLUMNS = ["kind", "id", "device", "remover"]


def load_host_dependent_gpu_tests(path: pathlib.Path) -> set[str]:
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"host-dependent TSV missing or not a regular file: {path}")
    text = path.read_bytes().decode("utf-8")
    if "\r" in text or not text.endswith("\n") or "\n\n" in text:
        raise ValueError(f"{path}: lines must end in \\n with no \\r or blank lines")
    lines = [line for line in text[:-1].split("\n") if not line.startswith("#")]
    if not lines or lines[0].split("\t") != HOST_DEPENDENT_COLUMNS:
        raise ValueError(f"{path}: header must be: " + "\t".join(HOST_DEPENDENT_COLUMNS))
    entries: set[str] = set()
    for line_no, line in enumerate(lines[1:], start=2):
        parts = line.split("\t")
        if len(parts) != len(HOST_DEPENDENT_COLUMNS) or not all(parts):
            raise ValueError(f"{path}:{line_no}: expected {len(HOST_DEPENDENT_COLUMNS)} non-empty columns")
        kind, rid, _, _ = parts
        if kind not in ("parity", "gpu_test"):
            raise ValueError(f"{path}:{line_no}: unknown kind {kind!r}")
        if kind != "gpu_test":
            continue
        if rid in entries:
            raise ValueError(f"{path}:{line_no}: duplicate gpu_test entry: {rid!r}")
        entries.add(rid)
    return entries


def load_allowlist(path: pathlib.Path) -> set[str]:
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"allow-list file missing or not a regular file: {path}")
    entries: set[str] = set()
    for line_no, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line in entries:
            raise ValueError(f"{path}:{line_no}: duplicate allow-list entry: {line!r}")
        entries.add(line)
    return entries


def _read_exact_with_deadline(fd: int, n: int, deadline: float) -> bytes:
    chunks: list[bytes] = []
    remaining = n
    while remaining > 0:
        wait = deadline - time.monotonic()
        if wait <= 0:
            raise RunTimeoutError("timed out waiting for test runner response")
        rlist, _, _ = select.select([fd], [], [], min(wait, 0.5))
        if not rlist:
            continue
        data = os.read(fd, remaining)
        if not data:
            raise EOFError("unexpected EOF from test binary stdout")
        chunks.append(data)
        remaining -= len(data)
    return b"".join(chunks)


def _recv_message(fd: int, deadline: float) -> tuple[int, bytes]:
    hdr = _read_exact_with_deadline(fd, 8, deadline)
    tag, body_len = struct.unpack("<II", hdr)
    if body_len > 64 * 1024 * 1024:
        raise ProtocolError(f"unreasonable message size {body_len} for tag {tag}")
    body = _read_exact_with_deadline(fd, body_len, deadline) if body_len else b""
    return tag, body


def _send_message(stdin_file, tag: int, body: bytes = b"") -> None:
    stdin_file.write(struct.pack("<II", tag, len(body)))
    if body:
        stdin_file.write(body)
    stdin_file.flush()


def _parse_test_metadata(body: bytes) -> list[str]:
    if len(body) < 8:
        raise ProtocolError("truncated test_metadata header")
    string_bytes_len, tests_len = struct.unpack("<II", body[:8])
    expected_len = 8 + (tests_len * 8) + string_bytes_len
    if len(body) != expected_len:
        raise ProtocolError(
            f"test_metadata size mismatch: got {len(body)}, expected {expected_len}"
        )
    names_off = 8
    str_base = 8 + (tests_len * 8)
    str_table = body[str_base:]
    names: list[str] = []
    for i in range(tests_len):
        (offset,) = struct.unpack_from("<I", body, names_off + i * 4)
        if offset >= len(str_table):
            raise ProtocolError(f"test_metadata name offset {offset} out of bounds")
        end = str_table.find(b"\x00", offset)
        if end == -1:
            raise ProtocolError(f"test_metadata name at offset {offset} not NUL-terminated")
        names.append(str_table[offset:end].decode("utf-8", errors="replace"))
    return names


def _parse_test_results(body: bytes) -> tuple[int, int, int, int]:
    if len(body) != 12:
        raise ProtocolError(f"test_results body must be 12 bytes, got {len(body)}")
    index, flags = struct.unpack("<IQ", body)
    status = flags & 0x3
    log_err_count = (flags >> 3) & ((1 << 30) - 1)
    leak_count = (flags >> 33) & ((1 << 31) - 1)
    return index, status, log_err_count, leak_count


def _kill_proc_group(proc: subprocess.Popen) -> None:
    if proc.poll() is not None:
        return
    for sig, fallback in ((signal.SIGTERM, proc.terminate), (signal.SIGKILL, proc.kill)):
        try:
            os.killpg(proc.pid, sig)
        except (ProcessLookupError, PermissionError):
            # On macOS, killpg on a just-exited/zombie process group can fail with EPERM
            # (PermissionError) before wait() reaps it. Fall back to signaling the child
            # directly if still running, then reap via wait().
            if proc.poll() is not None:
                return
            try:
                fallback()
            except (ProcessLookupError, PermissionError):
                pass
        try:
            proc.wait(timeout=3.0)
            return
        except subprocess.TimeoutExpired:
            pass


def run_suite(
    binary: pathlib.Path,
    allowlist: set[str],
    expected_zig_version: str,
    timeout_secs: float,
    probe_mode: bool,
    log_out: pathlib.Path | None,
    required_tests: list[str] | None = None,
) -> tuple[int, str]:
    if not binary.is_file() or not os.access(binary, os.X_OK):
        raise ValueError(f"test binary missing or not executable: {binary}")

    stderr_chunks: list[bytes] = []
    log_fp = log_out.open("wb") if log_out else None

    proc = subprocess.Popen(
        [str(binary.resolve()), "--listen=-"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        start_new_session=True,
    )

    def _drain_stderr() -> None:
        assert proc.stderr is not None
        while True:
            chunk = proc.stderr.read(4096)
            if not chunk:
                break
            stderr_chunks.append(chunk)
            sys.stderr.buffer.write(chunk)
            sys.stderr.buffer.flush()
            if log_fp is not None:
                log_fp.write(chunk)
                log_fp.flush()

    stderr_thread = threading.Thread(target=_drain_stderr, daemon=True)
    stderr_thread.start()

    passed: list[str] = []
    skipped_allowed: list[str] = []
    skipped_disallowed: list[str] = []
    failed: list[tuple[str, str]] = []
    total_tests = 0
    executed_tests = 0
    protocol_failure: str | None = None
    zig_version = ""
    current_test = "<startup>"

    deadline = time.monotonic() + timeout_secs
    try:
        assert proc.stdin is not None and proc.stdout is not None
        out_fd = proc.stdout.fileno()

        tag, body = _recv_message(out_fd, deadline)
        if tag != SERVER_ZIG_VERSION:
            raise ProtocolError(f"expected zig_version (0), got tag {tag}")
        zig_version = body.decode("utf-8", errors="replace")
        if zig_version != expected_zig_version:
            raise VersionMismatchError(
                f"zig_version mismatch: test binary reported {zig_version!r}, "
                f"expected {expected_zig_version!r} from build.zig.zon"
            )

        _send_message(proc.stdin, CLIENT_QUERY_TEST_METADATA)
        tag, body = _recv_message(out_fd, deadline)
        if tag != SERVER_TEST_METADATA:
            raise ProtocolError(f"expected test_metadata (3), got tag {tag}")
        names = _parse_test_metadata(body)
        total_tests = len(names)
        if total_tests == 0:
            raise ProtocolError("test binary reported 0 tests")

        for idx, name in enumerate(names):
            current_test = name
            _send_message(proc.stdin, CLIENT_RUN_TEST, struct.pack("<I", idx))
            tag, _ = _recv_message(out_fd, deadline)
            if tag != SERVER_TEST_STARTED:
                raise ProtocolError(f"expected test_started (5) for {name!r}, got tag {tag}")
            tag, body = _recv_message(out_fd, deadline)
            if tag != SERVER_TEST_RESULTS:
                raise ProtocolError(f"expected test_results (4) for {name!r}, got tag {tag}")
            res_idx, status, log_err_count, leak_count = _parse_test_results(body)
            if res_idx != idx:
                raise ProtocolError(
                    f"test_results index mismatch: expected {idx}, got {res_idx}"
                )
            executed_tests += 1

            reasons: list[str] = []
            if status == STATUS_FAIL:
                reasons.append("test failed")
            if leak_count > 0:
                reasons.append(f"memory leaks={leak_count}")
            if log_err_count > 0:
                reasons.append(f"log errors={log_err_count}")

            if reasons:
                failed.append((name, ", ".join(reasons)))
            elif status == STATUS_SKIP:
                if probe_mode or name in allowlist:
                    skipped_allowed.append(name)
                else:
                    skipped_disallowed.append(name)
            elif status == STATUS_PASS:
                passed.append(name)
            else:
                failed.append((name, f"unknown status={status}"))

        current_test = "<shutdown>"
        _send_message(proc.stdin, CLIENT_EXIT)
        proc.stdin.close()
        wait_left = max(1.0, deadline - time.monotonic())
        rc = proc.wait(timeout=wait_left)
        if rc != 0:
            protocol_failure = f"test binary exited with status {rc} after shutdown"
    except VersionMismatchError:
        raise
    except (RunTimeoutError, subprocess.TimeoutExpired) as exc:
        failed.append((current_test, f"timeout after {timeout_secs:.0f}s: {exc}"))
    except EOFError:
        rc = proc.poll()
        failed.append((current_test, f"crashed/exited early (rc={rc})"))
    except (ProtocolError, BrokenPipeError, OSError) as exc:
        protocol_failure = f"protocol error during {current_test}: {exc}"
    finally:
        _kill_proc_group(proc)
        stderr_thread.join(timeout=5.0)
        if log_fp is not None:
            log_fp.close()

    stderr_text = b"".join(stderr_chunks).decode("utf-8", errors="replace")
    nax_section_skips = [
        line.strip()
        for line in stderr_text.splitlines()
        if NAX_SECTION_SKIP_PREFIX in line
    ]

    if protocol_failure:
        failed.append(("<runner>", protocol_failure))

    if required_tests:
        passed_set = set(passed)
        failed_names = {name for name, _ in failed}
        for req in required_tests:
            if req not in passed_set and req not in failed_names:
                failed.append((req, "required test did not pass (missing or skipped)"))

    total_fail = len(failed)
    total_disallowed = len(skipped_disallowed)
    if total_fail == 0 and total_disallowed == 0 and executed_tests == total_tests and total_tests > 0:
        header = f"pass {len(passed)}, skip {len(skipped_allowed)} (allowed), fail 0"
        exit_code = 0
    else:
        first_fail_name = failed[0][0] if failed else (skipped_disallowed[0] if skipped_disallowed else "<none>")
        header = (
            f"pass {len(passed)}, skip {len(skipped_allowed)} (allowed), "
            f"skip_disallowed {total_disallowed}, fail {total_fail} (first: {first_fail_name})"
        )
        exit_code = 1

    lines = [
        header,
        f"zig_version: {zig_version}",
        f"mode: {'probe' if probe_mode else 'enforce'}",
        f"total: {total_tests}, executed: {executed_tests}, passed: {len(passed)}, "
        f"skipped_allowed: {len(skipped_allowed)}, skipped_disallowed: {total_disallowed}, failed: {total_fail}",
    ]
    if skipped_allowed:
        lines.append("SKIPPED_ALLOWED:")
        for name in skipped_allowed:
            lines.append(f"  SKIP (allowed): {name}")
    if skipped_disallowed:
        lines.append("SKIPPED_DISALLOWED:")
        for name in skipped_disallowed:
            lines.append(f"  SKIP (DISALLOWED): {name}")
    if failed:
        lines.append("FAILED:")
        for name, reason in failed:
            lines.append(f"  FAIL: {name} [{reason}]")
    if nax_section_skips:
        lines.append("NAX_SECTIONS_SKIPPED:")
        for msg in nax_section_skips:
            lines.append(f"  {msg}")

    summary = "\n".join(lines) + "\n"
    return exit_code, summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run Zig GPU test binary and enforce skip allow-list.")
    parser.add_argument("--binary", required=True, type=pathlib.Path, help="Path to compiled Zig test binary")
    parser.add_argument("--allowlist", type=pathlib.Path, help="Path to skip allow-list file")
    parser.add_argument(
        "--host-dependent-tsv",
        type=pathlib.Path,
        help="Optional path to shared parity-host-dependent.tsv (adds kind=gpu_test rows to allowed skips)",
    )
    parser.add_argument(
        "--no-skips",
        action="store_true",
        help="Fail on every skipped test (instead of --allowlist)",
    )
    parser.add_argument(
        "--zig-version-zon",
        type=pathlib.Path,
        default=DEFAULT_ZIG_ZON,
        help="Path to build.zig.zon owning .minimum_zig_version",
    )
    parser.add_argument("--summary-out", type=pathlib.Path, help="Path to write pass/skip/fail summary")
    parser.add_argument("--log-out", type=pathlib.Path, help="Optional path to capture test stderr log")
    parser.add_argument("--timeout-secs", type=float, default=600.0, help="Overall run timeout in seconds")
    parser.add_argument(
        "--probe-mode",
        action="store_true",
        help="Record all skips without failing on unlisted skips (still fails on test failures/crashes)",
    )
    parser.add_argument(
        "--require-test",
        action="append",
        default=[],
        help="Exact test name that must be present and pass (repeatable)",
    )
    args = parser.parse_args(argv)

    if args.timeout_secs <= 0:
        sys.stderr.write("run-gpu-tests: --timeout-secs must be > 0\n")
        return 2

    if any(not req.strip() for req in args.require_test):
        sys.stderr.write("run-gpu-tests: --require-test must be non-empty\n")
        return 2

    if args.no_skips and (args.probe_mode or args.allowlist is not None or args.host_dependent_tsv is not None):
        sys.stderr.write("run-gpu-tests: --no-skips excludes --allowlist, --host-dependent-tsv and --probe-mode\n")
        return 2

    if not args.probe_mode and not args.no_skips and args.allowlist is None:
        sys.stderr.write("run-gpu-tests: --allowlist or --no-skips is required unless --probe-mode is set\n")
        return 2

    try:
        expected_zig_version = load_pinned_zig_version(args.zig_version_zon)
        allowlist = load_allowlist(args.allowlist) if args.allowlist is not None else set()
        if args.host_dependent_tsv is not None:
            host_dep = load_host_dependent_gpu_tests(args.host_dependent_tsv)
            overlap = allowlist & host_dep
            if overlap:
                raise ValueError(
                    f"duplicate skip entries present in both --allowlist and --host-dependent-tsv: {sorted(overlap)!r}"
                )
            allowlist = allowlist | host_dep
        exit_code, summary = run_suite(
            binary=args.binary,
            allowlist=allowlist,
            expected_zig_version=expected_zig_version,
            timeout_secs=args.timeout_secs,
            probe_mode=args.probe_mode,
            log_out=args.log_out,
            required_tests=args.require_test,
        )
    except ValueError as exc:
        sys.stderr.write(f"run-gpu-tests: {exc}\n")
        return 2

    if args.summary_out is not None:
        args.summary_out.parent.mkdir(parents=True, exist_ok=True)
        args.summary_out.write_text(summary, encoding="utf-8")

    sys.stdout.write(summary)
    sys.stdout.flush()
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
