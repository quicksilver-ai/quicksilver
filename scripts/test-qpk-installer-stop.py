#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""What scripts/install-qpk.sh leaves behind when it is stopped (#2032), its platform check (#2025), and
whose signature it accepts.

Needs no release and no network: a stand-in for curl waits until the test ends it. The full installer
runs in scripts/test-qpk-installer.sh, which only the release workflow starts.
Usage: test-qpk-installer-stop.py [path-to-install-qpk.sh]
"""

from __future__ import annotations

import ast
import contextlib
import errno
import fcntl
import io
import os
from pathlib import Path
import re
import shutil
import signal
import struct
import subprocess
import sys
import tempfile
import time
import types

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
    # Without its check of ssh-keygen, so that the first program is the download.
    first = "\n    check_ssh_keygen()\n"
    assert source.count(first) == 1, "the installer does not check ssh-keygen in one place"
    source = source.replace(first, "\n")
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


def functions(names: tuple[str, ...], space: dict) -> dict:
    """The functions `names` of the installer itself, with `space` as the rest of the program."""
    source = INSTALLER.read_text().split("<<'PY'\n", 1)[1].rsplit("\nPY", 1)[0]
    wanted = [n for n in ast.parse(source).body if isinstance(n, ast.FunctionDef) and n.name in names]
    assert len(wanted) == len(names), f"the installer has not all of {names}"
    exec(compile(ast.Module(wanted, []), str(INSTALLER), "exec"), space)
    return space


def a_failed_cleanup_is_always_shown(work: Path) -> None:
    class Stage:
        def __init__(self, prefix: str, dir: Path):
            self.name = str(dir / f"{prefix}test")
            os.mkdir(self.name)

        def cleanup(self) -> None:
            raise OSError(5, "Input/output error")

    for fails in (True, False):
        dest = work / f"dest-{fails}"
        dest.mkdir()
        notes: list[str] = []
        space = functions(("stage_dir",), {
            "contextlib": contextlib, "errno": errno, "fcntl": fcntl, "sys": sys, "Path": Path,
            "dest": dest, "stage_prefix": ".qpk-staging-", "stage_lock_name": ".in-use", "late_notes": notes,
            "tempfile": types.SimpleNamespace(TemporaryDirectory=Stage), "remove_leftovers": lambda: None,
            "open_install_lock": lambda: (dest / ".qpk-install.lock").open("a"), "sh_single_quote": repr})
        shown = io.StringIO()
        with contextlib.redirect_stderr(shown), contextlib.suppress(SystemExit):
            with space["stage_dir"]():
                if fails:
                    raise SystemExit("the download failed")
        # After an error nothing shows late_notes, and after an install they come last.
        now, later = ("could not remove the temporary folder" in text for text in (shown.getvalue(), "".join(notes)))
        assert (now, later) == (fails, not fails), f"failed install: {fails}, shown at once: {now}, kept for the end: {later}"


def only_macos_programs(work: Path) -> None:
    # Not in a run of the installer, because a Linux host never calls them.
    space = functions(("macos_build", "require_macos"), {
        "re": re, "subprocess": subprocess, "version": "0.7.0",
        "run_tool": lambda *_, **__: subprocess.CompletedProcess([], 0, stdout="15.2\n")})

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


SIGNED = "missing or incorrect checksum for provenance.json"  # the first check after the signature
NOT_SIGNED = "install-qpk.sh: SHA256SUMS is not signed by a key of quicksilver-ai (ssh-keygen: "


def new_key(work: Path, name: str) -> Path:
    subprocess.run(["ssh-keygen", "-q", "-t", "ed25519", "-N", "", "-C", name, "-f", str(work / name)], check=True, stdin=subprocess.DEVNULL)
    return work / name


def public(key: Path) -> str:
    return key.with_name(key.name + ".pub").read_text().strip()


def installer_with(script: Path, *keys: Path) -> Path:
    """The installer with the public halves of `keys` in place of its own."""
    source, count = re.subn(r"(?ms)^release_keys = '''\n.*?^'''", lambda _: "\n".join(["release_keys = '''", *map(public, keys), "'''"]), INSTALLER.read_text())
    assert count == 1, "the installer has no single list of release keys"
    script.write_text(source)
    return script


def signed_release(folder: Path, key: Path, namespace: str = "qpk-release") -> Path:
    """A release whose list names a wrong checksum, so that an installer stops right after the signature."""
    folder.mkdir()
    (folder / "provenance.json").write_text("{}\n")
    (folder / "SHA256SUMS").write_text("0" * 64 + "  provenance.json\n")
    shutil.copy(f"{key}.pub", folder / "release.pub")
    subprocess.run(["ssh-keygen", "-q", "-Y", "sign", "-n", namespace, "-f", str(key), str(folder / "SHA256SUMS")],
                   check=True, stdin=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return folder


def refusal(work: Path, script: Path, release: Path, **env: str) -> str:
    """How an install of `release` ends. It never succeeds, and never leaves anything but its lock."""
    dest = work / "dest"
    # The config folder is the one in HOME, where a test puts keys that must not count.
    inherited = {name: value for name, value in os.environ.items() if name != "XDG_CONFIG_HOME"}
    r = subprocess.run(["/bin/sh", str(script), "--release-dir", str(release), "--version", "0.7.0", "--no-modify-path"],
                       env={**inherited, "HOME": str(work / "home"), "QPK_INSTALL_DIR": str(dest), **env},
                       stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=60)
    assert r.returncode == 1 and "Traceback" not in r.stderr, f"status {r.returncode}: {r.stderr}"
    left = {p.name for p in dest.iterdir()} - {".qpk-install.lock"} if dest.is_dir() else set()
    assert not left, f"a refused install left {left}"
    return r.stderr


def expect(case: str, got: str, wanted: str) -> None:
    assert wanted in got, f"{case}: expected {wanted!r}, got: {got}"


def only_a_built_in_key_signs(work: Path) -> None:
    ours, second, third = (new_key(work, name) for name in ("ours", "second", "third"))
    one, two = installer_with(work / "one.sh", ours), installer_with(work / "two.sh", ours, second)
    by = {key.name: signed_release(work / f"by-{key.name}", key) for key in (ours, second, third)}

    expect("the key", refusal(work, one, by["ours"]), SIGNED)
    # During a change of the key, the installer has both.
    expect("the old key of two", refusal(work, two, by["ours"]), SIGNED)
    expect("the new key of two", refusal(work, two, by["second"]), SIGNED)

    # A release brings its own release.pub, and nothing at run time adds a key.
    config = work / "home/.config/qpk"
    config.mkdir(parents=True)
    (config / "allowed_signers").write_text("quicksilver-ai " + " ".join(public(third).split()[:2]) + "\n")
    shutil.copy(f"{third}.pub", config / "release.pem")
    for script, name in ((one, "one key"), (two, "two keys"), (INSTALLER, "the real key")):
        expect(f"another key against {name}", refusal(work, script, by["third"]), NOT_SIGNED)

    expect("another purpose", refusal(work, one, signed_release(work / "purpose", ours, "git")), NOT_SIGNED)
    changed = signed_release(work / "changed", ours)
    (changed / "SHA256SUMS").write_text("1" * 64 + "  provenance.json\n")
    expect("a changed list", refusal(work, one, changed), NOT_SIGNED)
    cut = signed_release(work / "cut", ours)
    signature = (cut / "SHA256SUMS.sig").read_text()
    (cut / "SHA256SUMS.sig").write_text(signature[:len(signature) // 2])
    expect("a cut signature", refusal(work, one, cut), NOT_SIGNED)

    missing = signed_release(work / "missing", ours)
    (missing / "SHA256SUMS.sig").unlink()
    expect("no signature", refusal(work, one, missing), "SHA256SUMS.sig")
    old = signed_release(work / "old", ours)
    (old / "SHA256SUMS.sig").write_bytes(b"\x30\x45 raw OpenSSL bytes")
    (old / "release.pem").write_text("-----BEGIN PUBLIC KEY-----\n")
    expect("only the old OpenSSL signature", refusal(work, one, old), "qpk-v0.7.0 has no SSH signature")


def ssh_keygen_that_cannot_check(work: Path) -> None:
    ours = new_key(work, "ours")
    script, release = installer_with(work / "one.sh", ours), signed_release(work / "release", ours)
    tools = work / "only"
    tools.mkdir()

    def stand_in(name: str, body: str) -> None:
        (tools / name).write_text(f"#!/bin/sh\n{body}\n")
        (tools / name).chmod(0o755)

    for name in ("python3", "uname"):
        stand_in(name, f'exec "{shutil.which(name)}" "$@"')
    got = refusal(work, script, release, PATH=str(tools))
    expect("no ssh-keygen", got, "install-qpk.sh: ssh-keygen was not found.")
    expect("no ssh-keygen", got, "apt install openssh-client")
    # How the option is refused depends on the getopt of the system.
    for text in ("unknown option -- Y", "illegal option -- Y", "invalid option -- 'Y'", "unrecognized option: Y"):
        stand_in("ssh-keygen", f'echo "ssh-keygen: {text}" >&2; exit 1')
        expect(text, refusal(work, script, release, PATH=str(tools)), "install-qpk.sh: this ssh-keygen is too old.")
    stand_in("ssh-keygen", 'echo "No user exists for uid 1234" >&2; exit 255')
    expect("a user without a name", refusal(work, script, release, PATH=str(tools)), NOT_SIGNED + "No user exists for uid 1234)")


def the_same_keys_everywhere(work: Path) -> None:
    root = INSTALLER.parents[1]
    names = ("packages/quickpack/release-keys.pub", "scripts/install-qpk.sh", "docs/QUICKPACK-SUPPORT.md")

    def compare(case: str, changed: str | None = None, change=None) -> subprocess.CompletedProcess:
        copy = work / case
        for name in names:
            (copy / name).parent.mkdir(parents=True, exist_ok=True)
            text = (root / name).read_text()
            (copy / name).write_text(change(text) if name == changed else text)
            assert name != changed or (copy / name).read_text() != text, f"{case}: the test changed nothing in {name}"
        return subprocess.run(["bash", "-c", 'source "$1/scripts/release-lib.sh"; qs_release_keys test "$2"', "bash", str(root), str(copy)],
                              capture_output=True, text=True)

    keys, installer, support = names
    # scripts/prepare-mlx-wheel-release.sh makes no release without it.
    wheel_key = (root / "scripts/mlx-wheel-release-key.sha256").read_text().strip()
    assert wheel_key in (root / support).read_text(), f"{support} does not name the key of the wheels, {wheel_key}"
    same = compare("same")
    assert same.returncode == 0 and same.stdout.startswith("ssh-ed25519 "), f"the keys differ: {same.stderr}"
    key = same.stdout.split()[1]
    other = key[:40] + ("A" if key[40] != "A" else "B") + key[41:]
    for case, name, change, problem in (
        ("a letter in the installer", installer, lambda text: text.replace(key, other), "are not those of"),
        ("a key only in the file", keys, lambda text: f"{text}ssh-ed25519 {other}\n", "are not those of"),
        ("a key only in the installer", installer, lambda text: text.replace(f"ssh-ed25519 {key}", f"ssh-ed25519 {key}\nssh-ed25519 {other}"), "are not those of"),
        ("no key in the file", keys, lambda text: text.replace("ssh-ed25519 ", "# "), "no key in"),
        ("another key in the documentation", support, lambda text: text.replace(key, other), "does not name the release key"),
    ):
        got = compare(case, name, change)
        assert got.returncode != 0 and problem in got.stderr, f"{case}: status {got.returncode}: {got.stderr}"


def main() -> int:
    # The installer keeps a signal ignored that its caller ignores: SIGHUP under nohup, SIGINT and SIGQUIT
    # in a background job of a shell, as test-qpk-projects.sh starts them.
    signal.signal(signal.SIGINT, signal.default_int_handler)
    for number in (signal.SIGHUP, signal.SIGQUIT, signal.SIGTERM, signal.SIGTSTP):
        signal.signal(number, signal.SIG_DFL)
    red = 0
    for case in (a_stop_signal_cleans_up, ctrl_z_also_stops_the_download,
                 a_signal_reaches_a_program_that_is_being_started, the_next_run_cleans_up,
                 a_failed_cleanup_is_always_shown, only_macos_programs,
                 only_a_built_in_key_signs, ssh_keygen_that_cannot_check, the_same_keys_everywhere):
        work = Path(tempfile.mkdtemp(prefix="qpk-installer-stop."))
        try:
            (work / "bin").mkdir()
            (work / "home").mkdir()
            curl = work / "bin/curl"
            curl.write_text('#!/bin/sh\necho $$ > "$CURL_PID.new" && mv "$CURL_PID.new" "$CURL_PID"\nexec sleep 60\n')
            curl.chmod(0o755)
            case(work)
            print(f"PASS {case.__name__}")
        except (AssertionError, subprocess.SubprocessError) as exc:
            red += 1
            print(f"FAIL {case.__name__}: {exc}", file=sys.stderr)
        finally:
            shutil.rmtree(work, ignore_errors=True)
    return min(red, 1)


if __name__ == "__main__":
    sys.exit(main())
