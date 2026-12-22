#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""End-to-end CLI and PTY tests for #1271 default-build `qpk install` + first-time prompt.

Verifies:
  1. `qpk add` downloads and locks without running builds.
  2. `qpk install --no-build` skips builds cleanly.
  3. `qpk install` without a TTY and without a permit fails closed (`BuildApprovalRequired`).
  4. Real PTY `qpk install`:
     - empty Enter and `n` decline cleanly without saving a permit or running the build;
     - `y` saves a user-global `qpk-build-v4` permit under `$QUICKPACK_HOME/approvals/`
       and runs the build directly without `--allow-builds`.
  5. A second project referencing the exact same pinned package + build command + target
     reuses the user-global permit on non-TTY with zero prompt.
  6. Modifying the source or build command revokes the permit (`BuildApprovalRequired`).
  7. After a default-build `qpk install`, `qpk verify`, `qpk install --frozen`, and
     `qpk install --offline` succeed without `--allow-builds`, while `--frozen --no-build`
     fails with `ResolutionDrift`.
  8. A non-backend (`kind: kernel`) package whose approved build produces its declared
     entrypoint shared library passes the paranoid binary scanner (`fetcher.zig`).
"""

import os
import platform
import pty
import select
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path


def run_no_tty(cmd, cwd, env):
    return subprocess.run(
        cmd,
        cwd=cwd,
        env=env,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        timeout=60,
    )


def run_with_pty(cmd, cwd, env, send_on_prompt=b"y\n", timeout=60.0):
    payloads = list(send_on_prompt) if isinstance(send_on_prompt, (list, tuple)) else [send_on_prompt]
    master_fd, slave_fd = pty.openpty()
    try:
        proc = subprocess.Popen(
            cmd,
            cwd=cwd,
            env=env,
            stdin=slave_fd,
            stdout=slave_fd,
            stderr=slave_fd,
            close_fds=True,
        )
    finally:
        os.close(slave_fd)

    buf = bytearray()
    sent_count = 0
    deadline = time.monotonic() + timeout
    try:
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                proc.kill()
                raise TimeoutError(f"PTY timeout running {cmd}; output:\n{buf.decode('utf-8', 'replace')}")
            rlist, _, _ = select.select([master_fd], [], [], min(0.2, remaining))
            if rlist:
                try:
                    chunk = os.read(master_fd, 4096)
                except OSError:
                    chunk = b""
                if chunk:
                    buf.extend(chunk)
                    prompts_seen = buf.count(b"Approve and run this build? [y/N]")
                    while sent_count < len(payloads) and prompts_seen > sent_count:
                        os.write(master_fd, payloads[sent_count])
                        sent_count += 1
                else:
                    break
            elif proc.poll() is not None:
                while True:
                    r2, _, _ = select.select([master_fd], [], [], 0.05)
                    if not r2:
                        break
                    try:
                        chunk = os.read(master_fd, 4096)
                    except OSError:
                        break
                    if not chunk:
                        break
                    buf.extend(chunk)
                break
        rc = proc.wait(timeout=10)
    finally:
        os.close(master_fd)
    return rc, buf.decode("utf-8", "replace"), sent_count


def main():
    if len(sys.argv) < 2:
        print("usage: test-qpk-build-prompt.py <path-to-qpk>", file=sys.stderr)
        return 2
    qpk = os.path.abspath(sys.argv[1])
    if not os.path.isfile(qpk):
        print(f"missing qpk binary: {qpk}", file=sys.stderr)
        return 2

    work = Path(tempfile.mkdtemp(prefix="qpk-build-prompt-"))
    try:
        home = work / "qpk-home"
        home.mkdir()
        env = os.environ.copy()
        env["QUICKPACK_HOME"] = str(home)
        env.pop("QPK_DEVICE", None)
        env.pop("QPK_RECIPES", None)

        # Fixture 1: source-built lib package (writes build_marker.txt when built).
        pkg = work / "builder_pkg"
        pkg.mkdir()
        (pkg / "LICENSE").write_text("MIT License\nPermission is hereby granted, free of charge.\n")
        (pkg / "data.txt").write_text("v1\n")
        (pkg / "quickpack.yaml").write_text(
            "package:\n"
            "  name: builder_pkg\n"
            "  version: 0.1.0\n"
            "  kind: lib\n"
            "  license: MIT\n"
        )

        proj_a = work / "proj_a"
        proj_a.mkdir()
        r = run_no_tty([qpk, "init", "proj_a"], proj_a, env)
        assert r.returncode == 0, f"init proj_a failed: {r.stderr}"

        # 1. `qpk add` downloads and locks without running builds.
        build_cmd = "printf built-v1 > build_marker.txt"
        env_add = dict(env, QPK_DEVICE="apple-m4")
        r = run_no_tty([qpk, "add", f"path:{pkg}", "--build", build_cmd, "--endpoint", "cpu"], proj_a, env_add)
        assert r.returncode == 0, f"add failed: {r.stderr}"
        marker_a = proj_a / ".quickpack" / "libs" / "builder_pkg" / "build_marker.txt"
        assert not marker_a.exists(), "qpk add must not run builds"

        # 2. `qpk install --no-build` skips builds cleanly without prompting.
        r = run_no_tty([qpk, "install", "--no-build", "--endpoint", "cpu", "--device", "apple-m4"], proj_a, env)
        assert r.returncode == 0, f"install --no-build failed: {r.stderr}"
        assert not marker_a.exists(), "qpk install --no-build must not run builds"

        # 3. Bare `qpk install` on non-TTY without permit fails closed.
        r = run_no_tty([qpk, "install", "--endpoint", "cpu", "--device", "apple-m4"], proj_a, env)
        assert r.returncode != 0, "non-TTY unapproved install unexpectedly succeeded"
        assert "BuildApprovalRequired" in r.stderr, f"expected BuildApprovalRequired, got: {r.stderr}"
        assert not marker_a.exists(), "failed install must not run build"

        # 3b. stdin=PTY with stderr=pipe must also fail closed without prompting or hanging.
        master_fd, slave_fd = pty.openpty()
        try:
            proc = subprocess.Popen(
                [qpk, "install", "--endpoint", "cpu", "--device", "apple-m4"],
                cwd=proj_a,
                env=env,
                stdin=slave_fd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                close_fds=True,
            )
        finally:
            os.close(slave_fd)
        try:
            _, err_pipe = proc.communicate(timeout=30)
        finally:
            os.close(master_fd)
        assert proc.returncode != 0, "stdin=PTY + stderr=pipe unapproved install unexpectedly succeeded"
        assert "Approve and run this build?" not in err_pipe, f"unexpected prompt on piped stderr: {err_pipe}"
        assert "BuildApprovalRequired" in err_pipe, f"expected BuildApprovalRequired, got: {err_pipe}"
        assert not marker_a.exists(), "piped-stderr install must not run build"

        # 4a. Real PTY decline on `n` and empty Enter -> BuildApprovalRequired, no permit written.
        for ans in (b"n\n", b"\n"):
            rc, out, seen = run_with_pty(
                [qpk, "install", "--endpoint", "cpu", "--device", "apple-m4"],
                proj_a,
                env,
                send_on_prompt=ans,
            )
            assert rc != 0, f"PTY decline ({ans!r}) unexpectedly succeeded: {out}"
            assert seen == 1, f"expected 1 prompt on decline ({ans!r}), saw {seen}: {out}"
            assert "builder_pkg" in out and "printf built-v1 > build_marker.txt" in out, out
            assert not marker_a.exists(), "declined build must not execute"
            approvals_dir = home / "approvals"
            assert not approvals_dir.exists() or not any(approvals_dir.iterdir()), "declined build must not write permit"

        # 4b. Real PTY `y` -> persists permit and runs build directly (no --allow-builds).
        rc, out, seen = run_with_pty(
            [qpk, "install", "--endpoint", "cpu", "--device", "apple-m4"],
            proj_a,
            env,
            send_on_prompt=b"y\n",
        )
        assert rc == 0, f"PTY approve failed rc={rc}:\n{out}"
        assert seen == 1, f"expected 1 prompt on first-time approve, saw {seen}:\n{out}"
        assert marker_a.exists() and marker_a.read_text() == "built-v1", "build marker missing after approved install"
        permits = list((home / "approvals").iterdir())
        assert len(permits) == 1, f"expected 1 permit file, got {permits}"

        # 7. Verify, frozen, and offline replay succeed without --allow-builds; --frozen --no-build fails.
        r = run_no_tty([qpk, "verify", "--endpoint", "cpu", "--device", "apple-m4"], proj_a, env)
        assert r.returncode == 0, f"verify after build failed: {r.stderr}"
        r = run_no_tty([qpk, "install", "--frozen", "--endpoint", "cpu", "--device", "apple-m4"], proj_a, env)
        assert r.returncode == 0, f"install --frozen after build failed: {r.stderr}"
        r = run_no_tty([qpk, "install", "--offline", "--endpoint", "cpu", "--device", "apple-m4"], proj_a, env)
        assert r.returncode == 0, f"install --offline after build failed: {r.stderr}"
        r = run_no_tty([qpk, "install", "--frozen", "--no-build", "--endpoint", "cpu", "--device", "apple-m4"], proj_a, env)
        assert r.returncode != 0 and "ResolutionDrift" in r.stderr, f"expected ResolutionDrift on --frozen --no-build: {r.stderr}"

        # 5. Second project reuses the user-global qpk-build-v4 permit on non-TTY with ZERO prompt.
        proj_b = work / "proj_b"
        proj_b.mkdir()
        r = run_no_tty([qpk, "init", "proj_b"], proj_b, env)
        assert r.returncode == 0, f"init proj_b failed: {r.stderr}"
        r = run_no_tty([qpk, "add", f"path:{pkg}", "--build", build_cmd, "--endpoint", "cpu"], proj_b, env_add)
        assert r.returncode == 0, f"add in proj_b failed: {r.stderr}"
        r = run_no_tty([qpk, "install", "--endpoint", "cpu", "--device", "apple-m4"], proj_b, env)
        assert r.returncode == 0, f"cross-project install failed without prompt: {r.stderr}"
        marker_b = proj_b / ".quickpack" / "libs" / "builder_pkg" / "build_marker.txt"
        assert marker_b.exists() and marker_b.read_text() == "built-v1", "proj_b did not run build"

        # 6. Changing source revokes the permit -> fails closed on non-TTY.
        (pkg / "data.txt").write_text("v2\n")
        r = run_no_tty([qpk, "install", "--endpoint", "cpu", "--device", "apple-m4"], proj_b, env)
        assert r.returncode != 0 and "BuildApprovalRequired" in r.stderr, f"expected BuildApprovalRequired after source change: {r.stderr}"

        # 8. Non-backend (kind: kernel) package building its declared shared library passes scanner.
        ext = ".dylib" if platform.system() == "Darwin" else ".so"
        cc = shutil.which("cc") or shutil.which("clang") or shutil.which("gcc")
        if cc is not None:
            kpkg = work / "kdemo"
            kpkg.mkdir()
            (kpkg / "LICENSE").write_text("MIT License\nPermission is hereby granted, free of charge.\n")
            (kpkg / "kdemo.c").write_text("int kdemo_ping(void) { return 42; }\n")
            shared_flag = "-dynamiclib" if platform.system() == "Darwin" else "-shared -fPIC"
            (kpkg / "quickpack.yaml").write_text(
                "package:\n"
                "  name: kdemo\n"
                "  version: 0.1.0\n"
                "  kind: kernel\n"
                "  license: MIT\n"
                "entrypoints:\n"
                "  default:\n"
                f"    library: libkdemo{ext}\n"
                "    symbol: kdemo_ping\n"
                f"    build: {cc} {shared_flag} -o libkdemo{ext} kdemo.c\n"
            )
            proj_k = work / "proj_k"
            proj_k.mkdir()
            assert run_no_tty([qpk, "init", "proj_k"], proj_k, env).returncode == 0
            r = run_no_tty([qpk, "add", f"path:{kpkg}", "--kind", "kernel", "--endpoint", "cpu"], proj_k, env_add)
            assert r.returncode == 0, f"add kdemo failed: {r.stderr}"
            rc, out, seen = run_with_pty(
                [qpk, "install", "--endpoint", "cpu", "--device", "apple-m4"],
                proj_k,
                env,
                send_on_prompt=b"y\n",
            )
            assert rc == 0, f"kernel shared-lib build failed scanner/install rc={rc}:\n{out}"
            assert seen == 1, f"expected 1 prompt for kdemo, saw {seen}:\n{out}"
            assert (proj_k / ".quickpack" / "plugins" / f"libkdemo{ext}").exists(), "kernel shared lib not wired to .quickpack/plugins/"

        print("PASS test-qpk-build-prompt: all 8 #1271 checks passed")
        return 0
    finally:
        shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
