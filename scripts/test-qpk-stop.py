#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Stopping qpk also stops the program that it runs (#2028).

Usage: scripts/test-qpk-stop.py <path-to-qpk> [case ...]

The cases run side by side, each in a process of its own. `Shell` runs a job on a terminal as an
interactive shell does: own process group, in front of the terminal, reports a stop, continues it.
"""

import ctypes
import errno
import os
import pty
import select
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

LIMIT_S = 60
REPO = Path(__file__).resolve().parent.parent
RESET = ("SIGINT", "SIGQUIT", "SIGTERM", "SIGHUP", "SIGTSTP", "SIGTTIN", "SIGTTOU")

# A program with a helper of its own. It writes both numbers to <dir>/pids when it is ready.
#   save: at a stop signal it notes the signal, works for 3 more seconds, writes <dir>/saved and ends
#   deaf: neither of the two ends at a stop signal
WORKER = """
import os, signal, subprocess, sys, time
out, how = sys.argv[1], sys.argv[2]
stops = (signal.SIGINT, signal.SIGQUIT, signal.SIGTERM, signal.SIGHUP)
for s in stops:
    signal.signal(s, signal.SIG_IGN if how == 'deaf' else signal.SIG_DFL)
helper = subprocess.Popen(['/bin/sleep', '50'])
def save(number, frame):
    with open(out + '/signals', 'a') as f:
        f.write(signal.Signals(number).name + chr(10))
    end = time.monotonic() + 3
    while time.monotonic() < end:
        time.sleep(0.05)
    open(out + '/saved', 'w').close()
    os._exit(0)
if how == 'save':
    for s in stops:
        signal.signal(s, save)
with open(out + '/pids.new', 'w') as f:
    f.write(f'{os.getpid()} {helper.pid}')
os.rename(out + '/pids.new', out + '/pids')
time.sleep(50)
"""


def default_signals():
    # The test can run as a background job of a shell that ignores some of them.
    for name in RESET:
        signal.signal(getattr(signal, name), signal.SIG_DFL)


def until(what, condition, limit=LIMIT_S):
    end = time.monotonic() + limit
    while time.monotonic() < end:
        value = condition()
        if value:
            return value
        time.sleep(0.02)
    raise AssertionError(f"waited {limit} s for: {what}")


def runs(pid):
    try:
        os.kill(pid, 0)
        # In a container without an init nobody collects an orphan that has ended.
        if sys.platform == "linux":
            return Path(f"/proc/{pid}/stat").read_text().rpartition(")")[2].split()[0] not in ("Z", "X")
    except (ProcessLookupError, FileNotFoundError):
        return False
    return True


class Project:
    def __init__(self, qpk, work):
        self.qpk, self.work = qpk, work
        self.dir = work / "project"
        self.dir.mkdir()
        self.env = dict(os.environ, QUICKPACK_HOME=str(work / "home"), QPK_DEVICE="apple-m4")
        (work / "worker.py").write_text(WORKER)

    def worker(self, how):
        # `; true` keeps a shell between qpk and the worker, as in most scripts.
        return f"'{sys.executable}' '{self.work}/worker.py' '{self.work}' {how}; true"

    def scripts(self, **scripts):
        lines = ["package:", "  name: demo", "  version: 0.1.0", "scripts:"]
        for name, command in scripts.items():
            text = command.replace("\\", "\\\\").replace('"', '\\"')
            lines.append(f'  {name}: "{text}"')
        (self.dir / "quickpack.yaml").write_text("\n".join(lines) + "\n")

    def dependency_build(self, command):
        package = self.work / "dep"
        package.mkdir()
        (package / "LICENSE").write_text("MIT License\nPermission is hereby granted, free of charge.\n")
        (package / "quickpack.yaml").write_text(
            "package:\n  name: dep\n  version: 0.1.0\n  kind: lib\n  license: MIT\n"
        )
        for args in (
            ["init", "demo"],
            ["add", f"path:{package}", "--build", command, "--endpoint", "cpu"],
            ["approve", "dep", "--endpoint", "cpu"],
        ):
            done = subprocess.run([self.qpk, *args], cwd=self.dir, env=self.env, capture_output=True, text=True, stdin=subprocess.DEVNULL)
            assert done.returncode == 0, f"qpk {args[0]}: {done.stderr}"
        return ["install", "--endpoint", "cpu"]

    def start(self, argv, **env):
        # The output goes to a file: a pipe stays open as long as a program that outlived qpk, and a test
        # that waits for its end sees that program only after it has ended by itself.
        with open(self.work / "output", "wb") as output:
            return subprocess.Popen(
                argv, cwd=self.dir, env=dict(self.env, **env), stdin=subprocess.DEVNULL,
                stdout=output, stderr=subprocess.STDOUT, start_new_session=True, preexec_fn=default_signals,
            )

    def output(self):
        return (self.work / "output").read_text(errors="replace")

    def pids(self, started=None):
        def ready():
            assert started is None or started.poll() is None, f"ended with {started.returncode}:\n{self.output()}"
            return (self.work / "pids").exists()

        until("the worker", ready)
        return [int(n) for n in (self.work / "pids").read_text().split()]

    def gone(self, pids):
        # The first process of the system collects an orphan a moment after its end.
        until("the end of the program and its helper", lambda: not any(runs(p) for p in pids), 0.5)


class Shell:
    def __init__(self, argv, cwd, env, front=True):
        self.seen, self.mark = b"", 0
        control, self.control = os.pipe()
        self.pid, self.tty = pty.fork()
        if self.pid == 0:
            try:
                self.run(argv, cwd, env, front, control)
            finally:
                os._exit(99)
        os.close(control)
        self.job = int(self.expect(b"[job ", b"]"))

    @staticmethod
    def run(argv, cwd, env, front, control):
        signal.signal(signal.SIGTTOU, signal.SIG_IGN)
        os.chdir(cwd)
        go, ready = os.pipe()
        job = os.fork()
        if job == 0:
            os.close(ready)
            os.read(go, 1)
            default_signals()
            os.execve(argv[0], argv, env)
        os.setpgid(job, job)
        if front:
            os.tcsetpgrp(0, job)
        os.write(1, b"[job %d]" % job)
        os.close(ready)
        while True:
            _, status = os.waitpid(job, os.WUNTRACED)
            os.tcsetpgrp(0, os.getpid())
            if not os.WIFSTOPPED(status):
                os.write(1, b"[ended %d]" % status)
                os.read(control, 1)
                os._exit(0)
            os.write(1, b"[stopped %d]" % os.WSTOPSIG(status))
            if os.read(control, 1) == b"f":
                os.tcsetpgrp(0, job)
            os.killpg(job, signal.SIGCONT)

    def expect(self, start, end=b"", limit=LIMIT_S):
        """Returns the text between `start` and `end`."""
        stop = time.monotonic() + limit
        while True:
            at = self.seen.find(start, self.mark)
            to = self.seen.find(end, at + len(start)) if at >= 0 else -1
            if to >= 0:
                self.mark = to + len(end)
                return self.seen[at + len(start):to]
            if time.monotonic() > stop:
                raise AssertionError(f"waited {limit} s for {start!r}, saw:\n{self.seen.decode(errors='replace')}")
            if select.select([self.tty], [], [], 0.1)[0]:
                try:
                    self.seen += os.read(self.tty, 4096)
                except OSError as e:
                    if e.errno != errno.EIO:
                        raise
                    time.sleep(0.1)

    def type(self, text):
        os.write(self.tty, text)

    def fg(self):
        os.write(self.control, b"f")

    def bg(self):
        os.write(self.control, b"b")

    def ended_by(self, sig):
        status = int(self.expect(b"[ended ", b"]"))
        assert os.WIFSIGNALED(status) and os.WTERMSIG(status) == sig, f"status {status}, expected {sig!r}:\n{self.seen.decode(errors='replace')}"

    def ended_ok(self):
        status = int(self.expect(b"[ended ", b"]"))
        assert status == 0, f"status {status}:\n{self.seen.decode(errors='replace')}"


def stop_without_terminal(project, args, sig):
    qpk = project.start([project.qpk, *args])
    pids = project.pids(qpk)
    qpk.send_signal(sig)
    qpk.wait(LIMIT_S)
    project.gone(pids)
    assert qpk.returncode == -sig, f"qpk ended with {qpk.returncode}, expected {-sig}:\n{project.output()}"


def case_run_shell_form_term(p):
    p.scripts(server=p.worker("plain"))
    stop_without_terminal(p, ["run", "server"], signal.SIGTERM)


def case_run_shell_form_int(p):
    p.scripts(server=p.worker("plain"))
    stop_without_terminal(p, ["run", "server"], signal.SIGINT)


def case_local_build_list_form_hup(p):
    (p.dir / "quickpack.yaml").write_text(
        "package:\n  name: demo\n  version: 0.1.0\nscripts:\n"
        f'  build: ["{sys.executable}", "{p.work}/worker.py", "{p.work}", "plain"]\n'
    )
    stop_without_terminal(p, ["build"], signal.SIGHUP)


def case_local_build_quit(p):
    p.scripts(build=p.worker("plain"))
    stop_without_terminal(p, ["build"], signal.SIGQUIT)


def case_hook_term(p):
    p.scripts(preserver=p.worker("plain"), server=f"touch '{p.work}/late'")
    stop_without_terminal(p, ["run", "server"], signal.SIGTERM)
    assert not (p.work / "late").exists(), "the script ran after its hook was stopped"


def case_server_has_time_to_save(p):
    p.scripts(server=p.worker("save"))
    stop_without_terminal(p, ["run", "server"], signal.SIGTERM)
    assert (p.work / "saved").exists(), "qpk ended before the server had saved"


if sys.platform == "linux":

    def case_first_process_that_never_collects(p):
        # As in a container without an init: what qpk's programs leave behind comes to this test, which
        # never collects it. The worker is such a process, because its shell ends first.
        set_child_subreaper = 36
        assert ctypes.CDLL(None, use_errno=True).prctl(set_child_subreaper, 1, 0, 0, 0) == 0, os.strerror(ctypes.get_errno())
        p.scripts(server=p.worker("plain"))
        qpk = p.start([p.qpk, "run", "server"])
        p.pids(qpk)
        qpk.terminate()
        assert qpk.wait(20) == -signal.SIGTERM, p.output()


def case_dependency_build_that_does_not_listen(p):
    args = p.dependency_build(p.worker("deaf"))
    began = time.monotonic()
    stop_without_terminal(p, args, signal.SIGTERM)
    assert time.monotonic() - began < 30, "the build kept qpk waiting"


def case_server_left_behind_on_purpose(p):
    p.scripts(server=f"sleep 50 >/dev/null 2>&1 & echo $! > '{p.work}/left'")
    qpk = p.start([p.qpk, "run", "server"])
    assert qpk.wait(LIMIT_S) == 0, p.output()
    left = int((p.work / "left").read_text())
    assert runs(left), "qpk ended a server that the script left running"
    os.kill(left, signal.SIGKILL)


def case_installer_term(p):
    tools = p.work / "bin"
    tools.mkdir()
    (tools / "curl").write_text(f"#!/bin/sh\n{p.worker('plain')}\n")
    (tools / "curl").chmod(0o755)
    installer = p.start(
        ["/bin/sh", str(REPO / "scripts/install-qpk.sh"), "--no-modify-path"],
        PATH=f"{tools}:{os.environ['PATH']}", QPK_INSTALL_DIR=str(p.work / "installed"),
    )
    pids = p.pids(installer)
    installer.terminate()
    installer.wait(LIMIT_S)
    p.gone(pids)
    assert installer.returncode == 128 + signal.SIGTERM, f"{installer.returncode}:\n{p.output()}"


def case_terminal_ctrl_c_once(p):
    p.scripts(server=f"exec {p.worker('save').removesuffix('; true')}")
    shell = Shell([p.qpk, "run", "server"], p.dir, p.env)
    pids = p.pids()
    shell.type(b"\x03")
    shell.ended_ok()
    p.gone(pids)
    assert (p.work / "saved").exists(), "qpk ended before the server had saved"
    assert (p.work / "signals").read_text() == "SIGINT\n", "the server got Ctrl-C more than once"


def case_terminal_prompt_goes_on_after_ctrl_c(p):
    p.scripts(prompt="trap 'echo dropped' INT; echo ready; until read x; do :; done; echo got-$x")
    shell = Shell([p.qpk, "run", "prompt"], p.dir, p.env)
    shell.expect(b"\nready")
    shell.type(b"\x03")
    shell.expect(b"^Cdropped")
    shell.type(b"hello\n")
    shell.expect(b"got-hello")
    shell.ended_ok()


def case_terminal_kill(p):
    p.scripts(server=f"exec {p.worker('save').removesuffix('; true')}")
    shell = Shell([p.qpk, "run", "server"], p.dir, p.env)
    server = p.pids()[0]
    os.kill(shell.job, signal.SIGTERM)
    shell.ended_by(signal.SIGTERM)
    p.gone([server])
    assert (p.work / "saved").exists(), "qpk ended before the server had saved"


def ctrl_z(p, args):
    ticks = p.work / "ticks"
    shell = Shell([p.qpk, *args], p.dir, p.env)
    until("the first tick", ticks.exists)
    for _ in range(2):
        shell.type(b"\x1a")
        shell.expect(b"[stopped ", b"]")
        before = ticks.stat().st_size
        time.sleep(1.5)
        assert ticks.stat().st_size == before, "the program went on after Ctrl-Z"
        shell.fg()
        until("a tick after fg", lambda: ticks.stat().st_size > before)
    shell.type(b"\x03")
    shell.ended_by(signal.SIGINT)
    after = ticks.stat().st_size
    time.sleep(0.4)
    assert ticks.stat().st_size == after, "the program went on after Ctrl-C"


def ticker(p):
    return f"while :; do echo x >> '{p.work}/ticks'; sleep 0.1; done"


def case_terminal_ctrl_z_script(p):
    p.scripts(tick=ticker(p))
    ctrl_z(p, ["run", "tick"])


def case_terminal_ctrl_z_build(p):
    ctrl_z(p, p.dependency_build(ticker(p)))


def case_terminal_script_reads(p):
    p.scripts(ask="read x; echo got-$x")
    shell = Shell([p.qpk, "run", "ask"], p.dir, p.env)
    shell.type(b"hello\n")
    shell.expect(b"got-hello")
    shell.ended_ok()


def case_terminal_pager_beside_qpk(p):
    p.scripts(log="sleep 0.5; echo line; sleep 1")
    pager = "(read line; echo ready-$line; read key < /dev/tty; echo key-$key; cat > /dev/null)"
    shell = Shell(["/bin/sh", "-c", f"'{p.qpk}' run log | {pager}"], p.dir, p.env)
    shell.expect(b"ready-line")
    shell.type(b"q\n")
    shell.expect(b"key-q")
    shell.ended_ok()


def case_terminal_background_then_fg(p):
    p.scripts(ask="read x; echo got-$x; read y; echo and-$y")
    shell = Shell([p.qpk, "run", "ask"], p.dir, p.env, front=False)
    assert int(shell.expect(b"[stopped ", b"]")) == signal.SIGTTIN
    shell.bg()
    assert int(shell.expect(b"[stopped ", b"]")) == signal.SIGTTIN
    shell.fg()
    shell.type(b"hello\n")
    shell.expect(b"got-hello")
    shell.type(b"\x1a")
    shell.expect(b"[stopped ", b"]")
    shell.fg()
    shell.type(b"again\n")
    shell.expect(b"and-again")
    shell.ended_ok()


def case_terminal_build_cannot_ask(p):
    shell = Shell([p.qpk, *p.dependency_build("read x < /dev/tty; true")], p.dir, p.env)
    shell.expect(b"builds and downloads cannot ask questions")
    status = int(shell.expect(b"[ended ", b"]"))
    assert os.WIFEXITED(status) and os.WEXITSTATUS(status) != 0, status


CASES = {name[5:]: value for name, value in list(globals().items()) if name.startswith("case_")}


def run_case(qpk, name):
    work = Path(tempfile.mkdtemp(prefix="qpk-stop-")).resolve()
    try:
        CASES[name](Project(qpk, work))
    finally:
        if (work / "pids").exists():
            for pid in (work / "pids").read_text().split():
                try:
                    os.kill(int(pid), signal.SIGKILL)
                except ProcessLookupError:
                    pass
        shutil.rmtree(work, ignore_errors=True)


def main():
    if len(sys.argv) == 4 and sys.argv[1] == "--one":
        run_case(sys.argv[2], sys.argv[3])
        return 0
    if len(sys.argv) < 2 or not os.path.isfile(sys.argv[1]):
        print(__doc__, file=sys.stderr)
        return 2
    qpk = os.path.abspath(sys.argv[1])
    names = sys.argv[2:] or list(CASES)

    def start(name):
        return subprocess.run([sys.executable, __file__, "--one", qpk, name], capture_output=True, text=True, stdin=subprocess.DEVNULL)

    failed = 0
    with ThreadPoolExecutor(6) as pool:
        for name, done in zip(names, pool.map(start, names)):
            print(f"{'ok  ' if done.returncode == 0 else 'FAIL'} {name}", flush=True)
            if done.returncode != 0:
                failed += 1
                print(done.stdout + done.stderr)
    print(f"test-qpk-stop: {len(names) - failed} of {len(names)} cases passed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
