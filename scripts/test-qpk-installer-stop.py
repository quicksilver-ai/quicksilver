#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""What scripts/install-qpk.sh leaves behind when it is stopped (#2032), and its platform check (#2025).

Needs no release and no network: a stand-in for curl waits until the test ends it. The full installer
runs in scripts/test-qpk-installer.sh, which only the release workflow starts.
Usage: test-qpk-installer-stop.py [path-to-install-qpk.sh]
"""

from __future__ import annotations

import ast
import os
from pathlib import Path
import shutil
import signal
import struct
import subprocess
import sys
import tempfile
import time

INSTALLER = Path(sys.argv[1] if len(sys.argv) > 1 else Path(__file__).with_name("install-qpk.sh")).resolve()


class Install:
    """An installer that waits in its first download, in an install folder of its own or a given one.

    `started`: a file that `script` writes earlier than that, when the test wants to act earlier.
    """

    def __init__(self, work: Path, dest: Path, script: Path = INSTALLER, started: Path | None = None):
        self.dest = dest
        self.pid_file = work / f"curl-{time.monotonic_ns()}"
        env = {**os.environ, "HOME": str(work / "home"), "QPK_INSTALL_DIR": str(dest),
               "PATH": f"{work / 'bin'}:{os.environ['PATH']}", "CURL_PID": str(self.pid_file)}
        env.pop("QPK_RELEASE_KEY", None)
        before = stages(dest)
        # In a process group of its own, as a job of a shell.
        self.run = subprocess.Popen(["sh", str(script), "--version", "0.7.0", "--no-modify-path"], env=env,
                                    stdin=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True, preexec_fn=os.setpgrp)
        wait_for((started or self.pid_file).exists, "the installer did not start a download")
        new = stages(dest) - before
        assert len(new) == 1, f"expected one new staging folder, found {new}"
        self.stage = new.pop()

    @property
    def curl(self) -> int | None:
        return int(self.pid_file.read_text()) if self.pid_file.exists() else None

    def signal(self, number: int) -> None:
        # As the terminal does it: to the whole group.
        os.killpg(self.run.pid, number)

    def stop(self, number: int) -> tuple[int, str]:
        self.signal(number)
        return self.end(number)

    def end(self, number: int) -> tuple[int, str]:
        err = self.run.communicate(timeout=30)[1]
        curl_ran_on = state(self.curl) not in ("", "Z")
        # Nothing else ends the stand-in for curl after SIGKILL.
        if curl_ran_on:
            os.kill(self.curl, signal.SIGKILL)
        assert number == signal.SIGKILL or not curl_ran_on, f"{signal.Signals(number).name} left the download running"
        return self.run.returncode, err


def state(pid: int | None) -> str:
    """The first letter that ps shows, for example T for a stopped process, or nothing when there is none."""
    if pid is None:
        return ""
    if sys.platform != "linux":
        return subprocess.run(["ps", "-o", "stat=", "-p", str(pid)], capture_output=True, text=True).stdout[:1]
    try:
        return Path(f"/proc/{pid}/stat").read_text().rpartition(")")[2].split()[0]
    except (FileNotFoundError, ProcessLookupError):
        return ""


def stages(dest: Path) -> set[Path]:
    # By what they are, not by their name, so that the test also fails on an older installer.
    return {p for p in dest.glob(".qpk-*") if p.is_dir() and p.name != ".qpk-generations"} if dest.is_dir() else set()


def wait_for(done, problem: str, seconds: int = 30) -> None:
    for _ in range(seconds * 20):
        if done():
            return
        time.sleep(0.05)
    raise AssertionError(problem)


def recover(work: Path, dest: Path) -> str:
    r = subprocess.run(["sh", str(INSTALLER), "--recover"], env={**os.environ, "HOME": str(work / "home"), "QPK_INSTALL_DIR": str(dest)},
                       capture_output=True, text=True, timeout=30)
    assert r.returncode == 0, r.stderr
    return r.stderr


def a_stop_signal_cleans_up(work: Path) -> None:
    for number in (signal.SIGTERM, signal.SIGHUP, signal.SIGINT, signal.SIGQUIT):
        install = Install(work, work / f"dest-{number}")
        status, err = install.stop(number)
        assert not stages(install.dest), f"{number.name} left {stages(install.dest)}"
        assert status == 128 + number and "install-qpk.sh: stopped" in err, f"{number.name}: status {status}: {err}"


def ctrl_z_also_stops_the_download(work: Path) -> None:
    install = Install(work, work / "dest")
    both = (install.run.pid, install.curl)
    try:
        for _ in range(2):
            install.signal(signal.SIGTSTP)
            wait_for(lambda: state(install.run.pid) == "T", "Ctrl-Z does not stop the installer", 5)
            wait_for(lambda: state(install.curl) == "T", "Ctrl-Z does not stop the download", 5)
            install.signal(signal.SIGCONT)
            wait_for(lambda: "T" not in map(state, both), "the installer or the download does not go on", 5)
        install.signal(signal.SIGTSTP)
        wait_for(lambda: all(state(pid) == "T" for pid in both), "a third Ctrl-Z does not stop both", 5)
        # What a stopped job gets when its terminal closes.
        install.signal(signal.SIGHUP)
        status, err = install.stop(signal.SIGCONT)
        assert status == 128 + signal.SIGHUP and not stages(install.dest), f"status {status}, {stages(install.dest)}: {err}"
    finally:
        for pid in both:
            if state(pid) not in ("", "Z"):
                os.kill(pid, signal.SIGKILL)


def a_signal_reaches_a_program_that_is_being_started(work: Path) -> None:
    # A copy of the installer whose new process waits just before, or just after, it gets its own group.
    source, step, delay = INSTALLER.read_text(), "    os.setpgrp()\n", 0.6
    assert source.count(step) == 1, "the installer has no single place where a program gets its group"
    installs = []
    try:
        for place in ("before", "after"):
            for number in (signal.SIGINT, signal.SIGQUIT, signal.SIGTERM, signal.SIGTSTP):
                name = f"{number.name} {place} setpgrp"
                script, started = work / f"{name}.sh", work / f"{name}.started"
                wait = f"    open({str(started)!r}, 'w').close(); time.sleep({delay})\n"
                script.write_text(source.replace(step, wait + step if place == "before" else step + wait))
                install = Install(work, work / f"dest {name}", script, started)
                installs.append((name, number, install))
                install.signal(number)
        # By now a program that the signal missed runs.
        time.sleep(delay + 1)
        for name, number, install in installs:
            if number == signal.SIGTSTP:
                wait_for(lambda: state(install.run.pid) == "T", f"{name}: the installer does not stop", 5)
                assert state(install.curl) in ("", "T"), f"{name}: the download runs while the installer is stopped"
                install.signal(signal.SIGCONT)
                wait_for(lambda: state(install.curl) not in ("", "T"), f"{name}: the download does not go on", 5)
                number = signal.SIGTERM
                install.signal(number)
            status, err = install.end(number)
            assert status == 128 + number and not stages(install.dest), f"{name}: status {status}, {stages(install.dest)}: {err}"
    finally:
        for _, _, install in installs:
            for pid in (install.run.pid, install.curl):
                if state(pid) not in ("", "Z"):
                    os.kill(pid, signal.SIGKILL)


def the_next_run_cleans_up(work: Path) -> None:
    dest = work / "dest"
    killed = Install(work, dest)
    killed.stop(signal.SIGKILL)
    assert killed.stage.is_dir(), "the test needs a staging folder that stays"
    os.symlink(".qpk-generations/current/qpk", dest / ".qpk.123.0123abcd.tmp")
    (dest / ".qpk-staging-mine").write_text("a file of the user")

    running = Install(work, dest)
    assert not killed.stage.exists(), "a new install does not remove the staging folder of a killed one"
    assert not os.path.lexists(dest / ".qpk.123.0123abcd.tmp"), "a temporary link stays"

    # While it runs, neither another install nor --recover touches its folder.
    other = Install(work, dest)
    assert running.stage.is_dir(), "an install removes the staging folder of a running one"
    other.stop(signal.SIGKILL)
    err = recover(work, dest)
    assert running.stage.is_dir(), "--recover removes the staging folder of a running install"
    assert not other.stage.exists() and str(other.stage) in err, f"--recover does not remove and name the folder of a killed install: {err}"
    running.stop(signal.SIGTERM)
    assert not stages(dest), stages(dest)
    assert (dest / ".qpk-staging-mine").read_text() == "a file of the user"


def macho(*builds: tuple[int, int, int]) -> bytes:
    """A 64-bit Mach-O header with one LC_BUILD_VERSION for each (platform, major, minor)."""
    commands = b"".join(struct.pack("<6I", 0x32, 24, platform, major << 16 | minor << 8, 0, 0) for platform, major, minor in builds)
    return struct.pack("<8I", 0xFEEDFACF, 0x0100000C, 0, 2, len(builds), len(commands), 0, 0) + commands


def only_macos_programs(work: Path) -> None:
    # The functions of the installer itself, because a Linux host never calls them.
    source = INSTALLER.read_text().split("<<'PY'\n", 1)[1].rsplit("\nPY", 1)[0]
    wanted = [n for n in ast.parse(source).body if isinstance(n, ast.FunctionDef) and n.name in ("macos_build", "macos_minimum", "require_macos")]
    space = {"re": __import__("re"), "subprocess": subprocess, "version": "0.7.0",
             "run_tool": lambda *_, **__: subprocess.CompletedProcess([], 0, stdout="15.2\n")}
    exec(compile(ast.Module(wanted, []), str(INSTALLER), "exec"), space)

    program = work / "qpk"
    for builds, problem in (
        ([(1, 15, 0)], None),
        ([(1, 26, 0)], "needs macOS 26.0"),
        ([(2, 15, 0)], "not built for macOS"),  # iOS
        ([(6, 15, 0)], "not built for macOS"),  # Mac Catalyst
        ([(6, 18, 0), (1, 15, 0)], None),
        ([], "not built for macOS"),
    ):
        program.write_bytes(macho(*builds))
        try:
            space["require_macos"](program)
            got = None
        except SystemExit as exc:
            got = str(exc)
        assert (got is None) if problem is None else (got is not None and problem in got), f"{builds}: {got}"


def main() -> int:
    # A shell starts background jobs, as test-qpk-projects.sh does, with SIGINT and SIGQUIT ignored,
    # and the installer would inherit that.
    signal.signal(signal.SIGINT, signal.default_int_handler)
    signal.signal(signal.SIGQUIT, signal.SIG_DFL)
    red = 0
    for case in (a_stop_signal_cleans_up, ctrl_z_also_stops_the_download,
                 a_signal_reaches_a_program_that_is_being_started, the_next_run_cleans_up, only_macos_programs):
        work = Path(tempfile.mkdtemp(prefix="qpk-installer-stop."))
        try:
            (work / "bin").mkdir()
            (work / "home").mkdir()
            curl = work / "bin/curl"
            curl.write_text('#!/bin/sh\necho $$ > "$CURL_PID.new" && mv "$CURL_PID.new" "$CURL_PID"\nexec sleep 60\n')
            curl.chmod(0o755)
            case(work)
            print(f"PASS {case.__name__}")
        except (AssertionError, subprocess.TimeoutExpired) as exc:
            red += 1
            print(f"FAIL {case.__name__}: {exc}", file=sys.stderr)
        finally:
            shutil.rmtree(work, ignore_errors=True)
    return min(red, 1)


if __name__ == "__main__":
    sys.exit(main())
