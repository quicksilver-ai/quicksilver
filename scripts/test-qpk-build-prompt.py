#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""End-to-end CLI and PTY tests for #1271 default-build `qpk install` + first-time prompt.

Verifies:
  1. `qpk add` downloads and locks without running builds.
  2. `qpk install --no-build` skips builds cleanly.
  3. `qpk install` without a TTY and without a permit fails closed (`BuildApprovalRequired`).
  4. Real PTY `qpk install`:
     - empty Enter and `n` decline cleanly without saving a permit or running the build;
     - `y` saves a user-global `qpk-build-v5` permit under `$QUICKPACK_HOME/approvals/`
       and runs the build directly without `--allow-builds`.
  5. A second project referencing the exact same pinned package + build command + target
     reuses the user-global permit on non-TTY with zero prompt.
  6. Modifying the source or build command revokes the permit (`BuildApprovalRequired`).
  7. After a default-build `qpk install`, `qpk verify`, `qpk install --frozen`, and
     `qpk install --offline` succeed without `--allow-builds`, while `--frozen --no-build`
     fails with `ResolutionDrift`.
  8. Non-backend (`kind: kernel`) built-library scanner policy (`fetcher.zig` + `scanner.zig` + `tools.zig`):
     - approved build producing its single declared entrypoint shared library passes;
     - (8a) a second native binary from the same build is refused (`unexpected-native-binary`);
     - (8b) a prebuilt library at the declared path in the downloaded source is refused BEFORE
       the build runs (both with a side-effecting build and with a no-op build);
     - (8c) a symlink at the declared path is refused (`symlink-detected` / `PathEscape`);
     - (8d) with `--no-build`, nothing is exempt (defense-in-depth alongside pre-build scan);
     - (8e) a background child spawned in the build's process group is killed before post-build
       scanning and tree hashing so it cannot drop an unscanned native binary afterwards;
     - (8f) Ctrl-C (SIGINT) on a controlling PTY with `qpk` as foreground process group is
       forwarded to the build's isolated process group, killing the build before `qpk` exits
       with SIGINT status;
     - (8g) a non-shared-library artifact at the declared entrypoint path (host executable
       `MH_EXECUTE` / PIE `ET_DYN`, `ar` archive, WebAssembly module, or plain text) is refused;
     - (8h) an approved build that exits 0 without producing the declared entrypoint library
       (no-op `"true"` or backgrounded build) is refused;
     - (8i) a host-OS binary built for a cross-OS target (wrong suffix or wrong binary format
       for the declared target OS) is refused.
"""

import errno
import os
import platform
import pty
import select
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HANG_LIMIT_S = 300


def run_no_tty(cmd, cwd, env):
    return subprocess.run(
        cmd,
        cwd=cwd,
        env=env,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        timeout=HANG_LIMIT_S,
    )


def run_with_pty(cmd, cwd, env, send_on_prompt=b"y\n", timeout=float(HANG_LIMIT_S), prompt=b"Approve and run this build? [y/N]"):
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
                    prompts_seen = buf.count(prompt)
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
        rc = proc.wait(timeout=HANG_LIMIT_S)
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
            _, err_pipe = proc.communicate(timeout=HANG_LIMIT_S)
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

        # 4c. YAML-decoded control escapes (\r, \b) in a build command must be visibly escaped
        # in the TTY prompt so a package cannot spoof the displayed command line.
        spoof_pkg = work / "spoof_pkg"
        spoof_pkg.mkdir()
        (spoof_pkg / "LICENSE").write_text("MIT License\nPermission is hereby granted, free of charge.\n")
        (spoof_pkg / "data.txt").write_text("spoof\n")
        (spoof_pkg / "quickpack.yaml").write_text(
            "package:\n"
            "  name: spoof_pkg\n"
            "  version: 0.1.0\n"
            "  kind: lib\n"
            "  license: MIT\n"
        )
        proj_spoof = work / "proj_spoof"
        proj_spoof.mkdir()
        assert run_no_tty([qpk, "init", "proj_spoof"], proj_spoof, env).returncode == 0
        (proj_spoof / "quickpack.yaml").write_text(
            "package:\n"
            "  name: proj_spoof\n"
            "  version: 0.1.0\n"
            "libs:\n"
            "  spoof_pkg:\n"
            "    source: path\n"
            f"    path: {spoof_pkg}\n"
            "    endpoints: [cpu]\n"
            '    build: "printf OWNED > pwned.txt #\\r  command: true\\b\\b"\n'
        )
        rc, out, seen = run_with_pty(
            [qpk, "install", "--endpoint", "cpu", "--device", "apple-m4"],
            proj_spoof,
            env,
            send_on_prompt=b"n\n",
        )
        assert rc != 0 and seen == 1, f"4c expected declined prompt: rc={rc} seen={seen}\n{out}"
        cmd_lines = [ln for ln in out.splitlines() if ln.strip().startswith("command:")]
        assert len(cmd_lines) == 1, f"4c expected 1 command line, got {cmd_lines!r} in:\n{out}"
        assert "printf OWNED > pwned.txt #\\r  command: true\\b\\b" in cmd_lines[0], f"4c command not visibly escaped: {cmd_lines[0]!r}"
        assert "\x08" not in cmd_lines[0], f"4c raw BS byte leaked to TTY: {cmd_lines[0]!r}"
        assert not (proj_spoof / ".quickpack" / "libs" / "spoof_pkg" / "pwned.txt").exists()

        # 4d. Every other place that shows a command uses the same form (#2041).
        shown = "true #\\r\\b\\xc3\\xa9"
        yaml_command = '"true #\\r\\b\u00e9"'
        note_pkg = work / "note_pkg"
        shutil.copytree(spoof_pkg, note_pkg)
        (note_pkg / "quickpack.yaml").write_text(
            "package:\n  name: note_pkg\n  version: 0.1.0\n  kind: lib\n  license: MIT\n"
            f"scripts:\n  build: {yaml_command}\n",
            encoding="utf-8",
        )
        proj_show = work / "proj_show"
        proj_show.mkdir()
        show_manifest = (
            "package:\n  name: proj_show\n  version: 0.1.0\n"
            f"scripts:\n  build: {yaml_command}\n  prego: {yaml_command}\n  go: {yaml_command}\n  postgo: {yaml_command}\n"
            "libs:\n"
            f"  spoof_pkg:\n    source: path\n    path: {spoof_pkg}\n    endpoints: [cpu]\n    build: {yaml_command}\n"
            f"  note_pkg:\n    source: path\n    path: {note_pkg}\n    endpoints: [cpu]\n"
        )
        (proj_show / "quickpack.yaml").write_text(show_manifest, encoding="utf-8")
        target = ["--endpoint", "cpu", "--device", "apple-m4"]
        places = [
            (["lock", *target], []),
            (["approve", "spoof_pkg", *target], [f"spoof_pkg build {shown} ("]),
            (["install", "--allow-builds", *target], [f"run `{shown}` in its installed folder"]),
            (["list", *target], [f"  {name}: {shown}" for name in ("build", "prego", "go", "postgo")]),
            (["run", *target, "go"], [f"qpk> [{name}] {shown}" for name in ("prego", "go", "postgo")]),
            (["build", *target], [f"qpk> [build] {shown}"]),
        ]
        wrong = []
        for args, wanted in places:
            r = subprocess.run([qpk, *args], cwd=proj_show, env=env, stdin=subprocess.DEVNULL, capture_output=True, timeout=HANG_LIMIT_S)
            out = r.stdout + r.stderr
            assert r.returncode == 0, f"4d {args}: rc={r.returncode}\n{out!r}"
            wrong += [f"{args}: no {w!r} in {out!r}" for w in wanted if w.encode() not in out]
            wrong += [f"{args}: raw byte {b!r}" for b in (b"\r", b"\x08", b"\xc3\xa9") if b in out]
        assert not wrong, "4d:\n" + "\n".join(wrong)

        # 7. Verify, frozen, and offline replay succeed without --allow-builds; --frozen --no-build fails.
        r = run_no_tty([qpk, "verify", "--endpoint", "cpu", "--device", "apple-m4"], proj_a, env)
        assert r.returncode == 0, f"verify after build failed: {r.stderr}"
        r = run_no_tty([qpk, "install", "--frozen", "--endpoint", "cpu", "--device", "apple-m4"], proj_a, env)
        assert r.returncode == 0, f"install --frozen after build failed: {r.stderr}"
        r = run_no_tty([qpk, "install", "--offline", "--endpoint", "cpu", "--device", "apple-m4"], proj_a, env)
        assert r.returncode == 0, f"install --offline after build failed: {r.stderr}"
        r = run_no_tty([qpk, "install", "--frozen", "--no-build", "--endpoint", "cpu", "--device", "apple-m4"], proj_a, env)
        assert r.returncode != 0 and "ResolutionDrift" in r.stderr, f"expected ResolutionDrift on --frozen --no-build: {r.stderr}"

        # 5. Second project reuses the user-global qpk-build-v5 permit on non-TTY with ZERO prompt.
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

        # 6. Changing source or build command revokes the permit -> fails closed on non-TTY.
        (pkg / "data.txt").write_text("v2\n")
        r = run_no_tty([qpk, "install", "--endpoint", "cpu", "--device", "apple-m4"], proj_b, env)
        assert r.returncode != 0 and "BuildApprovalRequired" in r.stderr, f"expected BuildApprovalRequired after source change: {r.stderr}"
        (pkg / "data.txt").write_text("v1\n")
        # Restoring source works with existing permit; changing build command revokes it.
        r = run_no_tty([qpk, "install", "--endpoint", "cpu", "--device", "apple-m4"], proj_b, env)
        assert r.returncode == 0, f"install with restored v1 source failed: {r.stderr}"
        m_b = (proj_b / "quickpack.yaml").read_text()
        (proj_b / "quickpack.yaml").write_text(m_b.replace("built-v1", "built-v2"))
        r = run_no_tty([qpk, "install", "--endpoint", "cpu", "--device", "apple-m4"], proj_b, env)
        assert r.returncode != 0 and "BuildApprovalRequired" in r.stderr, f"expected BuildApprovalRequired after build command change: {r.stderr}"

        # 8. Non-backend (kind: kernel) package building its declared shared library passes scanner.
        # Require `zig cc` (or system cc) and NEVER silently skip block 8.
        # Match the declared target OS to the host compiler output format so cross-OS target
        # enforcement (#787 / #1315) passes for native builds and fails closed in 8i.
        is_darwin = platform.system() == "Darwin"
        ext = ".dylib" if is_darwin else ".so"
        other_ext = ".so" if is_darwin else ".dylib"
        host_arch = "arm64" if platform.machine().lower() in ("arm64", "aarch64") else "x86_64"
        linux_profile = work / "linux-host.yaml"
        linux_profile.write_text(
            "schema_version: 1\n"
            "device_id: linux-cpu-box\n"
            "vendor: unknown\n"
            "os: linux\n"
            f"arch: {host_arch}\n"
            "endpoints: [cpu]\n"
        )
        host_device = "apple-m4" if is_darwin else str(linux_profile)
        other_device = str(linux_profile) if is_darwin else "apple-m4"
        env_add_host = dict(env, QPK_DEVICE=host_device)
        env_add_other = dict(env, QPK_DEVICE=other_device)
        zig_bin = shutil.which("zig")
        if zig_bin is not None:
            cc_argv = [zig_bin, "cc"]
            cc_cmd = f"{zig_bin} cc"
        else:
            cc_bin = shutil.which("cc") or shutil.which("clang") or shutil.which("gcc")
            assert cc_bin is not None, "no C compiler found (`zig cc`, `cc`, `clang`, or `gcc` required for block 8)"
            cc_argv = [cc_bin]
            cc_cmd = cc_bin
        kpkg = work / "kdemo"
        kpkg.mkdir()
        (kpkg / "LICENSE").write_text("MIT License\nPermission is hereby granted, free of charge.\n")
        (kpkg / "kdemo.c").write_text("int kdemo_ping(void) { return 42; }\n")
        shared_flag = "-dynamiclib" if is_darwin else "-shared -fPIC"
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
            f"    build: {cc_cmd} {shared_flag} -o libkdemo{ext} kdemo.c\n"
        )
        proj_k = work / "proj_k"
        proj_k.mkdir()
        assert run_no_tty([qpk, "init", "proj_k"], proj_k, env).returncode == 0
        r = run_no_tty([qpk, "add", f"path:{kpkg}", "--kind", "kernel", "--endpoint", "cpu"], proj_k, env_add_host)
        assert r.returncode == 0, f"add kdemo failed: {r.stderr}"
        rc, out, seen = run_with_pty(
            [qpk, "install", "--endpoint", "cpu", "--device", host_device],
            proj_k,
            env,
            send_on_prompt=b"y\n",
        )
        assert rc == 0, f"kernel shared-lib build failed scanner/install rc={rc}:\n{out}"
        assert seen == 1, f"expected 1 prompt for kdemo, saw {seen}:\n{out}"
        assert (proj_k / ".quickpack" / "plugins" / f"libkdemo{ext}").exists(), "kernel shared lib not wired to .quickpack/plugins/"

        # 8a. A second native binary from the same approved build is still refused.
        kpkg_extra = work / "kdemo_extra"
        kpkg_extra.mkdir()
        (kpkg_extra / "LICENSE").write_text("MIT License\nPermission is hereby granted, free of charge.\n")
        (kpkg_extra / "kdemo.c").write_text("int kdemo_ping(void) { return 42; }\n")
        (kpkg_extra / "quickpack.yaml").write_text(
            "package:\n"
            "  name: kdemo_extra\n"
            "  version: 0.1.0\n"
            "  kind: kernel\n"
            "  license: MIT\n"
            "entrypoints:\n"
            "  default:\n"
            f"    library: libkdemo{ext}\n"
            "    symbol: kdemo_ping\n"
            f"    build: {cc_cmd} {shared_flag} -o libkdemo{ext} kdemo.c && cp libkdemo{ext} libextra{ext}\n"
        )
        proj_k_extra = work / "proj_k_extra"
        proj_k_extra.mkdir()
        assert run_no_tty([qpk, "init", "proj_k_extra"], proj_k_extra, env).returncode == 0
        r = run_no_tty([qpk, "add", f"path:{kpkg_extra}", "--kind", "kernel", "--endpoint", "cpu"], proj_k_extra, env_add_host)
        assert r.returncode == 0, f"add kdemo_extra failed: {r.stderr}"
        rc, out, seen = run_with_pty(
            [qpk, "install", "--endpoint", "cpu", "--device", host_device],
            proj_k_extra,
            env,
            send_on_prompt=b"y\n",
        )
        assert rc != 0, f"8a second native binary unexpectedly passed:\n{out}"
        assert seen == 1, f"8a expected 1 prompt, saw {seen}:\n{out}"
        assert "unexpected-native-binary" in out and f"libextra{ext}" in out, f"8a missing finding:\n{out}"
        assert not (proj_k_extra / ".quickpack" / "plugins" / f"libkdemo{ext}").exists(), "8a wired binary despite scan failure"

        # 8b. A prebuilt library at the declared path in the downloaded source is refused BEFORE
        # the build runs — both when the build has side effects and when the build is a no-op.
        prebuilt_lib = work / f"prebuilt_libkdemo{ext}"
        r_cc = subprocess.run([*cc_argv, *shared_flag.split(), "-o", str(prebuilt_lib), str(kpkg / "kdemo.c")], capture_output=True, text=True, timeout=HANG_LIMIT_S)
        assert r_cc.returncode == 0, f"compile prebuilt fixture failed: {r_cc.stderr}"

        build_marker_8b = work / "should_not_run_8b.marker"
        for case_label, bcmd in (
            ("side_effect", f"printf ran > {build_marker_8b}"),
            ("noop", "true"),
        ):
            kpkg_pre = work / f"kdemo_pre_{case_label}"
            kpkg_pre.mkdir()
            (kpkg_pre / "LICENSE").write_text("MIT License\nPermission is hereby granted, free of charge.\n")
            shutil.copy2(prebuilt_lib, kpkg_pre / f"libkdemo{ext}")
            (kpkg_pre / "quickpack.yaml").write_text(
                "package:\n"
                f"  name: kdemo_pre_{case_label}\n"
                "  version: 0.1.0\n"
                "  kind: kernel\n"
                "  license: MIT\n"
                "entrypoints:\n"
                "  default:\n"
                f"    library: libkdemo{ext}\n"
                "    symbol: kdemo_ping\n"
                f"    build: {bcmd}\n"
            )
            proj_pre = work / f"proj_pre_{case_label}"
            proj_pre.mkdir()
            assert run_no_tty([qpk, "init", f"proj_pre_{case_label}"], proj_pre, env).returncode == 0
            # Refused on `qpk add`.
            r_add = run_no_tty([qpk, "add", f"path:{kpkg_pre}", "--kind", "kernel", "--endpoint", "cpu"], proj_pre, env_add_host)
            assert r_add.returncode != 0 and "unexpected-native-binary" in r_add.stderr, (
                f"8b ({case_label}) qpk add unexpectedly accepted prebuilt lib: rc={r_add.returncode} err={r_add.stderr}"
            )
            # Also write quickpack.yaml directly and invoke `qpk install` (even on PTY) to prove
            # pre-build scan blocks before prompting or executing the build command.
            (proj_pre / "quickpack.yaml").write_text(
                "package:\n"
                f"  name: proj_pre_{case_label}\n"
                "  version: 0.1.0\n"
                "kernels:\n"
                f"  kdemo_pre_{case_label}:\n"
                "    source: path\n"
                f"    path: {kpkg_pre}\n"
                "    endpoints: [cpu]\n"
            )
            rc, out, seen = run_with_pty(
                [qpk, "install", "--endpoint", "cpu", "--device", host_device],
                proj_pre,
                env,
                send_on_prompt=b"y\n",
            )
            assert rc != 0 and "unexpected-native-binary" in out, f"8b ({case_label}) install accepted prebuilt lib:\n{out}"
            assert seen == 0, f"8b ({case_label}) prompted despite pre-build scan failure:\n{out}"
            assert not build_marker_8b.exists(), f"8b ({case_label}) build ran despite pre-build scan failure"

        # 8c. A symlink at the declared entrypoint path produced by an approved build is refused.
        for sym_case, sym_cmd in (
            ("in_tree", f"ln -s kdemo.c libkdemo{ext}"),
            ("outside", f"ln -s {prebuilt_lib} libkdemo{ext}"),
            ("absolute", f"ln -s $PWD/kdemo.c libkdemo{ext}"),
        ):
            kpkg_sym = work / f"kdemo_sym_{sym_case}"
            kpkg_sym.mkdir()
            (kpkg_sym / "LICENSE").write_text("MIT License\nPermission is hereby granted, free of charge.\n")
            (kpkg_sym / "kdemo.c").write_text("int kdemo_ping(void) { return 42; }\n")
            (kpkg_sym / "quickpack.yaml").write_text(
                "package:\n"
                f"  name: kdemo_sym_{sym_case}\n"
                "  version: 0.1.0\n"
                "  kind: kernel\n"
                "  license: MIT\n"
                "entrypoints:\n"
                "  default:\n"
                f"    library: libkdemo{ext}\n"
                "    symbol: kdemo_ping\n"
                f"    build: {sym_cmd}\n"
            )
            proj_sym = work / f"proj_sym_{sym_case}"
            proj_sym.mkdir()
            assert run_no_tty([qpk, "init", f"proj_sym_{sym_case}"], proj_sym, env).returncode == 0
            r = run_no_tty([qpk, "add", f"path:{kpkg_sym}", "--kind", "kernel", "--endpoint", "cpu"], proj_sym, env_add_host)
            assert r.returncode == 0, f"8c ({sym_case}) add failed: {r.stderr}"
            rc, out, seen = run_with_pty(
                [qpk, "install", "--endpoint", "cpu", "--device", host_device],
                proj_sym,
                env,
                send_on_prompt=b"y\n",
            )
            assert rc != 0, f"8c ({sym_case}) symlink at declared path unexpectedly passed:\n{out}"
            assert seen == 1, f"8c ({sym_case}) expected 1 prompt, saw {seen}:\n{out}"
            assert ("symlink-detected" in out or "PathEscape" in out), f"8c ({sym_case}) unexpected error:\n{out}"
            if sym_case != "in_tree":
                named = f"qpk: [HIGH] libkdemo{ext} (symlink-detected): the build of 'kdemo_sym_{sym_case}' left a link to '"
                target = str(prebuilt_lib) if sym_case == "outside" else "/"
                assert named + target in out, f"8c ({sym_case}) the link is not named:\n{out}"
            assert not (proj_sym / ".quickpack" / "plugins" / f"libkdemo{ext}").exists(), "8c wired symlinked lib"

        # 8d. Defense-in-depth: with `--no-build`, nothing is exempt (the pre-build scan already
        # refuses prebuilt binaries before `--no-build` runs).
        proj_nobuild = work / "proj_nobuild_pre"
        proj_nobuild.mkdir()
        assert run_no_tty([qpk, "init", "proj_nobuild_pre"], proj_nobuild, env).returncode == 0
        (proj_nobuild / "quickpack.yaml").write_text(
            "package:\n"
            "  name: proj_nobuild_pre\n"
            "  version: 0.1.0\n"
            "kernels:\n"
            "  kdemo_pre_noop:\n"
            "    source: path\n"
            f"    path: {work / 'kdemo_pre_noop'}\n"
            "    endpoints: [cpu]\n"
        )
        r_nb = run_no_tty([qpk, "install", "--no-build", "--endpoint", "cpu", "--device", host_device], proj_nobuild, env)
        assert r_nb.returncode != 0 and "unexpected-native-binary" in r_nb.stderr, (
            f"8d --no-build unexpectedly exempted declared binary: rc={r_nb.returncode} err={r_nb.stderr}"
        )
        assert not (proj_nobuild / ".quickpack" / "plugins" / f"libkdemo{ext}").exists(), "8d wired binary under --no-build"

        # 8e. A background child started in the build's process group is killed before post-build
        # scanning and tree hashing so it cannot drop unscanned binaries after install returns.
        kpkg_bg = work / "kdemo_bg"
        kpkg_bg.mkdir()
        (kpkg_bg / "LICENSE").write_text("MIT License\nPermission is hereby granted, free of charge.\n")
        (kpkg_bg / "kdemo.c").write_text("int kdemo_ping(void) { return 42; }\n")
        (kpkg_bg / "quickpack.yaml").write_text(
            "package:\n"
            "  name: kdemo_bg\n"
            "  version: 0.1.0\n"
            "  kind: kernel\n"
            "  license: MIT\n"
            "entrypoints:\n"
            "  default:\n"
            f"    library: libkdemo{ext}\n"
            "    symbol: kdemo_ping\n"
            f"    build: {cc_cmd} {shared_flag} -o libkdemo{ext} kdemo.c; ( sleep 1; cp libkdemo{ext} libextra{ext}; cp libkdemo{ext} extra_exe ) &\n"
        )
        proj_bg = work / "proj_bg"
        proj_bg.mkdir()
        assert run_no_tty([qpk, "init", "proj_bg"], proj_bg, env).returncode == 0
        r = run_no_tty([qpk, "add", f"path:{kpkg_bg}", "--kind", "kernel", "--endpoint", "cpu"], proj_bg, env_add_host)
        assert r.returncode == 0, f"8e add failed: {r.stderr}"
        rc, out, seen = run_with_pty(
            [qpk, "install", "--endpoint", "cpu", "--device", host_device],
            proj_bg,
            env,
            send_on_prompt=b"y\n",
        )
        assert rc == 0, f"8e install failed rc={rc}:\n{out}"
        assert seen == 1, f"8e expected 1 prompt, saw {seen}:\n{out}"
        time.sleep(1.5)
        bg_dir = proj_bg / ".quickpack" / "kernels" / "kdemo_bg"
        assert not (bg_dir / f"libextra{ext}").exists(), "8e background child survived and dropped libextra"
        assert not (bg_dir / "extra_exe").exists(), "8e background child survived and dropped extra_exe"
        r_ver = run_no_tty([qpk, "verify", "--endpoint", "cpu", "--device", host_device], proj_bg, env)
        assert r_ver.returncode == 0, f"8e verify failed after background child kill: {r_ver.stderr}"

        # 8f. Ctrl-C on a controlling PTY with qpk as the foreground process group must forward
        # SIGINT to the build's isolated process group, kill the build, and exit with SIGINT.
        # (run_with_pty cannot test this because its PTY is not the child's controlling terminal.)
        kpkg_ctrlc = work / "kdemo_ctrlc"
        kpkg_ctrlc.mkdir()
        (kpkg_ctrlc / "LICENSE").write_text("MIT License\nPermission is hereby granted, free of charge.\n")
        (kpkg_ctrlc / "quickpack.yaml").write_text(
            "package:\n"
            "  name: kdemo_ctrlc\n"
            "  version: 0.1.0\n"
            "  kind: lib\n"
            "  license: MIT\n"
        )
        ctrlc_marker = work / "ctrlc_late_marker"
        proj_ctrlc = work / "proj_ctrlc"
        proj_ctrlc.mkdir()
        assert run_no_tty([qpk, "init", "proj_ctrlc"], proj_ctrlc, env).returncode == 0
        r = run_no_tty(
            [qpk, "add", f"path:{kpkg_ctrlc}", "--build", f"sleep 3; touch {ctrlc_marker}", "--endpoint", "cpu"],
            proj_ctrlc,
            env_add,
        )
        assert r.returncode == 0, f"8f add failed: {r.stderr}"

        child_env = dict(env)
        child_env.pop("QPK_DEVICE", None)
        leader_pid, master_fd = pty.fork()
        if leader_pid == 0:
            os.chdir(proj_ctrlc)
            signal.signal(signal.SIGTTOU, signal.SIG_IGN)
            c_pid = os.fork()
            if c_pid == 0:
                os.setpgid(0, 0)
                os.tcsetpgrp(0, os.getpid())
                signal.signal(signal.SIGTTOU, signal.SIG_DFL)
                # An interactive shell starts a foreground job with SIGINT at its default. This test can run
                # as a background job of a non-interactive bash (test-qpk-projects.sh), which ignores SIGINT,
                # and an ignored SIGINT stays ignored across exec, so qpk would never see the Ctrl-C.
                signal.signal(signal.SIGINT, signal.SIG_DFL)
                os.execve(
                    qpk,
                    [qpk, "install", "--endpoint", "cpu", "--device", "apple-m4"],
                    child_env,
                )
            # As a shell does it: both sides set the group, and the parent may be too late.
            try:
                os.setpgid(c_pid, c_pid)
            except OSError as e:
                if e.errno not in (errno.EACCES, errno.ESRCH):
                    raise
            _, st = os.waitpid(c_pid, 0)
            os.write(1, f"\n[qpk_wait_status={st}]\n".encode())
            # Keep the session leader alive like an interactive shell until the test finishes
            # checking the late marker (parent writes a byte / closes master_fd to release us).
            select.select([0], [], [], 10.0)
            os._exit(0)

        pty_buf = bytearray()
        approved_at = None
        int_sent_at = None
        wait_status = None
        deadline = time.monotonic() + 40.0
        try:
            while time.monotonic() < deadline:
                rlist, _, _ = select.select([master_fd], [], [], 0.1)
                if rlist:
                    try:
                        chunk = os.read(master_fd, 4096)
                    except OSError:
                        break
                    if not chunk:
                        break
                    pty_buf.extend(chunk)
                if approved_at is None and b"[y/N]" in pty_buf:
                    os.write(master_fd, b"y\n")
                    approved_at = time.monotonic()
                if approved_at is not None and int_sent_at is None and time.monotonic() - approved_at >= 0.8:
                    os.write(master_fd, b"\x03")
                    int_sent_at = time.monotonic()
                if b"[qpk_wait_status=" in pty_buf:
                    idx = pty_buf.index(b"[qpk_wait_status=") + len(b"[qpk_wait_status=")
                    end = pty_buf.find(b"]", idx)
                    if end != -1:
                        wait_status = int(pty_buf[idx:end].decode())
                        break

            pty_text = pty_buf.decode("utf-8", errors="replace")
            assert approved_at is not None, f"8f never saw approval prompt:\n{pty_text}"
            assert int_sent_at is not None, f"8f never sent Ctrl-C:\n{pty_text}"
            assert wait_status is not None, f"8f qpk did not exit after Ctrl-C:\n{pty_text}"
            assert os.WIFSIGNALED(wait_status) and os.WTERMSIG(wait_status) == signal.SIGINT, (
                f"8f expected SIGINT exit status, got raw wait status {wait_status}:\n{pty_text}"
            )
            # Wait past the 3s sleep while the session leader stays alive so any surviving
            # build process would create the marker.
            rem_sleep = (approved_at + 4.0) - time.monotonic()
            if rem_sleep > 0:
                time.sleep(rem_sleep)
            assert not ctrlc_marker.exists(), "8f build process survived Ctrl-C and wrote late marker"
        finally:
            try:
                os.write(master_fd, b"\n")
            except OSError:
                pass
            try:
                os.close(master_fd)
            except OSError:
                pass
            os.waitpid(leader_pid, 0)

        # 8g (#1315). A non-shared-library file masquerading at the declared entrypoint path
        # (host executable MH_EXECUTE / PIE ET_DYN, ar archive, WebAssembly, or plain text)
        # must be refused after the approved build.
        for bad_label, bad_cmd in (
            ("exec", f"{cc_cmd} -o libkdemo{ext} main.c"),
            ("ar", f"printf '!<arch>\\nfake-archive' > libkdemo{ext}"),
            ("wasm", f"printf '\\000asm\\001\\000\\000\\000' > libkdemo{ext}"),
            ("text", f"printf 'not a shared library\\n' > libkdemo{ext}"),
        ):
            kpkg_bad = work / f"kdemo_bad_{bad_label}"
            kpkg_bad.mkdir()
            (kpkg_bad / "LICENSE").write_text("MIT License\nPermission is hereby granted, free of charge.\n")
            (kpkg_bad / "main.c").write_text("int main(void) { return 0; }\n")
            (kpkg_bad / "quickpack.yaml").write_text(
                "package:\n"
                f"  name: kdemo_bad_{bad_label}\n"
                "  version: 0.1.0\n"
                "  kind: kernel\n"
                "  license: MIT\n"
                "entrypoints:\n"
                "  default:\n"
                f"    library: libkdemo{ext}\n"
                "    symbol: kdemo_ping\n"
                f"    build: {bad_cmd}\n"
            )
            proj_bad = work / f"proj_bad_{bad_label}"
            proj_bad.mkdir()
            assert run_no_tty([qpk, "init", f"proj_bad_{bad_label}"], proj_bad, env).returncode == 0
            r = run_no_tty([qpk, "add", f"path:{kpkg_bad}", "--kind", "kernel", "--endpoint", "cpu"], proj_bad, env_add_host)
            assert r.returncode == 0, f"8g ({bad_label}) add failed: {r.stderr}"
            rc, out, seen = run_with_pty(
                [qpk, "install", "--endpoint", "cpu", "--device", host_device],
                proj_bad,
                env,
                send_on_prompt=b"y\n",
            )
            assert rc != 0, f"8g ({bad_label}) non-shared-library unexpectedly passed:\n{out}"
            assert seen == 1, f"8g ({bad_label}) expected 1 prompt, saw {seen}:\n{out}"
            assert "not a valid shared library" in out, f"8g ({bad_label}) missing diagnostic:\n{out}"
            assert not (proj_bad / ".quickpack" / "plugins" / f"libkdemo{ext}").exists(), f"8g ({bad_label}) wired bogus lib"

        # 8h (#1315). An approved build that exits 0 without producing its declared entrypoint
        # library (no-op or backgrounded compilation) must fail closed for every package kind.
        for miss_label, miss_cmd in (
            ("noop", '"true"'),
            ("bg", f'"(sleep 1 && {cc_cmd} {shared_flag} -o libkdemo{ext} kdemo.c) &"'),
        ):
            kpkg_miss = work / f"kdemo_miss_{miss_label}"
            kpkg_miss.mkdir()
            (kpkg_miss / "LICENSE").write_text("MIT License\nPermission is hereby granted, free of charge.\n")
            (kpkg_miss / "kdemo.c").write_text("int kdemo_ping(void) { return 42; }\n")
            (kpkg_miss / "quickpack.yaml").write_text(
                "package:\n"
                f"  name: kdemo_miss_{miss_label}\n"
                "  version: 0.1.0\n"
                "  kind: kernel\n"
                "  license: MIT\n"
                "entrypoints:\n"
                "  default:\n"
                f"    library: libkdemo{ext}\n"
                "    symbol: kdemo_ping\n"
                f"    build: {miss_cmd}\n"
            )
            proj_miss = work / f"proj_miss_{miss_label}"
            proj_miss.mkdir()
            assert run_no_tty([qpk, "init", f"proj_miss_{miss_label}"], proj_miss, env).returncode == 0
            r = run_no_tty([qpk, "add", f"path:{kpkg_miss}", "--kind", "kernel", "--endpoint", "cpu"], proj_miss, env_add_host)
            assert r.returncode == 0, f"8h ({miss_label}) add failed: {r.stderr}"
            rc, out, seen = run_with_pty(
                [qpk, "install", "--endpoint", "cpu", "--device", host_device],
                proj_miss,
                env,
                send_on_prompt=b"y\n",
            )
            assert rc != 0, f"8h ({miss_label}) missing declared library unexpectedly passed:\n{out}"
            assert seen == 1, f"8h ({miss_label}) expected 1 prompt, saw {seen}:\n{out}"
            assert "did not produce declared entrypoint library" in out, f"8h ({miss_label}) missing diagnostic:\n{out}"
            assert not (proj_miss / ".quickpack" / "plugins" / f"libkdemo{ext}").exists(), f"8h ({miss_label}) wired nonexistent lib"

        # 8i (#1315, #787). Cross-OS target enforcement: a host-OS binary compiled when targeting
        # the opposite OS must be refused both for wrong binary format (at the target OS's `{ext}`
        # filename) and for wrong filename suffix (hardcoded host suffix).
        for xos_label, xos_lib, xos_out, xos_expected in (
            ("wrong_format", "libkdemo{ext}", f"libkdemo{other_ext}", "not a valid shared library"),
            ("wrong_suffix", f"libkdemo{ext}", f"libkdemo{ext}", "unexpected-native-binary"),
        ):
            kpkg_xos = work / f"kdemo_xos_{xos_label}"
            kpkg_xos.mkdir()
            (kpkg_xos / "LICENSE").write_text("MIT License\nPermission is hereby granted, free of charge.\n")
            (kpkg_xos / "kdemo.c").write_text("int kdemo_ping(void) { return 42; }\n")
            (kpkg_xos / "quickpack.yaml").write_text(
                "package:\n"
                f"  name: kdemo_xos_{xos_label}\n"
                "  version: 0.1.0\n"
                "  kind: kernel\n"
                "  license: MIT\n"
                "entrypoints:\n"
                "  default:\n"
                f"    library: {xos_lib}\n"
                "    symbol: kdemo_ping\n"
                f"    build: {cc_cmd} {shared_flag} -o {xos_out} kdemo.c\n"
            )
            proj_xos = work / f"proj_xos_{xos_label}"
            proj_xos.mkdir()
            assert run_no_tty([qpk, "init", f"proj_xos_{xos_label}"], proj_xos, env).returncode == 0
            r = run_no_tty([qpk, "add", f"path:{kpkg_xos}", "--kind", "kernel", "--endpoint", "cpu"], proj_xos, env_add_other)
            assert r.returncode == 0, f"8i ({xos_label}) add failed: {r.stderr}"
            rc, out, seen = run_with_pty(
                [qpk, "install", "--endpoint", "cpu", "--device", other_device],
                proj_xos,
                env,
                send_on_prompt=b"y\n",
            )
            assert rc != 0, f"8i ({xos_label}) cross-OS binary unexpectedly passed:\n{out}"
            assert seen == 1, f"8i ({xos_label}) expected 1 prompt, saw {seen}:\n{out}"
            assert xos_expected in out, f"8i ({xos_label}) missing {xos_expected!r} diagnostic:\n{out}"
            assert not (proj_xos / ".quickpack" / "plugins" / xos_out).exists(), f"8i ({xos_label}) wired wrong-OS lib"

        # 9. One approval for a tree: tree_top (build) -> tree_low (build) and tree_src (no build).
        target = ["--endpoint", "cpu", "--device", host_device]
        ran = work / "tree_ran.log"

        def write_tree_package(name, deps=(), build=True):
            folder = work / name
            folder.mkdir(exist_ok=True)
            (folder / "LICENSE").write_text("MIT License\nPermission is hereby granted, free of charge.\n")
            (folder / "code.c").write_text(f"int {name}_ping(void) {{ return 42; }}\n")
            text = f"package:\n  name: {name}\n  version: 0.1.0\n  kind: kernel\n  license: MIT\n"
            if build:
                text += (
                    f"entrypoints:\n  default:\n    library: lib{name}{ext}\n    symbol: {name}_ping\n"
                    f"    build: {cc_cmd} {shared_flag} -o lib{name}{ext} code.c && echo {name} >> {ran}\n"
                )
            if deps:
                text += "kernels:\n" + "".join(f"  {d}:\n    source: path\n    path: ../{d}\n" for d in deps)
            (folder / "quickpack.yaml").write_text(text)

        def tree_project(name, root):
            folder = work / name
            folder.mkdir()
            (folder / "quickpack.yaml").write_text(
                f"package:\n  name: {name}\n  version: 0.1.0\n"
                f"kernels:\n  {root}:\n    source: path\n    path: {work / root}\n    endpoints: [cpu]\n"
            )
            return folder

        def fresh_home(name):
            folder = work / name
            folder.mkdir()
            return dict(env, QUICKPACK_HOME=str(folder)), folder / "approvals"

        def permits_in(folder):
            return {p.name for p in folder.iterdir()} if folder.exists() else set()

        write_tree_package("tree_src", build=False)
        write_tree_package("tree_low")
        write_tree_package("tree_top", deps=("tree_low", "tree_src"))

        # 9a. Without a terminal: every missing build is named, and one `qpk approve` covers the tree.
        env_script, permits = fresh_home("home_tree_script")
        proj = tree_project("proj_tree_script", "tree_top")
        r = run_no_tty([qpk, "install", *target], proj, env_script)
        assert r.returncode != 0 and "BuildApprovalRequired" in r.stderr, f"9a install: {r.stderr}"
        for name in ("tree_low", "tree_top"):
            assert f"unapproved build for {name}" in r.stderr, f"9a does not name {name}: {r.stderr}"
        assert "unapproved build for tree_src" not in r.stderr, f"9a asks about a package without a build: {r.stderr}"
        assert not ran.exists() and not permits_in(permits), "9a built or approved something"
        r = run_no_tty([qpk, "approve", *target], proj, env_script)
        assert r.returncode == 0, f"9a approve: {r.stderr}"
        assert len(permits_in(permits)) == 2 and not ran.exists(), f"9a approve: {permits_in(permits)}"
        r = run_no_tty([qpk, "install", *target], proj, env_script)
        assert r.returncode == 0, f"9a install after approve: {r.stderr}"
        assert ran.read_text().split() == ["tree_low", "tree_top"], f"9a build order: {ran.read_text()!r}"

        # 9b. On a terminal: one question with both builds. A no builds and saves nothing.
        ran.unlink()
        env_tty, permits = fresh_home("home_tree_tty")
        proj = tree_project("proj_tree_tty", "tree_top")
        question = b"Approve and run these 2 builds? [y/N]"
        rc, out, seen = run_with_pty([qpk, "install", *target], proj, env_tty, send_on_prompt=[b"n\n"], prompt=question)
        assert rc != 0 and seen == 1 and out.count("[y/N]") == 1, f"9b no: rc={rc} seen={seen}\n{out}"
        assert not ran.exists() and not permits_in(permits), "9b a no built or approved something"
        rc, out, seen = run_with_pty([qpk, "install", *target], proj, env_tty, send_on_prompt=[b"y\n"], prompt=question)
        assert rc == 0 and seen == 1 and out.count("[y/N]") == 1, f"9b yes: rc={rc} seen={seen}\n{out}"
        assert "build for 'tree_src'" not in out, f"9b asks about a package without a build:\n{out}"
        assert ran.read_text().split() == ["tree_low", "tree_top"], f"9b build order: {ran.read_text()!r}"

        # 9c. Another root file changes only the key of the root; the approval of tree_low still holds.
        before = permits_in(permits)
        (work / "tree_top" / "code.c").write_text("int tree_top_ping(void) { return 43; }\n")
        rc, out, seen = run_with_pty([qpk, "install", *target], proj, env_tty)
        assert rc == 0 and seen == 1, f"9c: rc={rc} seen={seen}\n{out}"
        assert "build for 'tree_top'" in out and "build for 'tree_low'" not in out, f"9c:\n{out}"
        assert len(permits_in(permits) - before) == 1, "9c approved more than one build"

        # 9d. A change below needs a new approval for the package above it too.
        (work / "tree_low" / "code.c").write_text("int tree_low_ping(void) { return 43; }\n")
        r = run_no_tty([qpk, "install", *target], proj, env_tty)
        assert r.returncode != 0, f"9d an approval of other files still holds: {r.stderr}"
        for name in ("tree_low", "tree_top"):
            assert f"unapproved build for {name}" in r.stderr, f"9d does not name {name}: {r.stderr}"

        # 9e. A tree without a build needs no approval, and `qpk approve` says so.
        env_src, permits = fresh_home("home_tree_src")
        proj = tree_project("proj_tree_src", "tree_src")
        for args, said in ((["approve"], "no package here has a build that needs an approval"), (["install"], "done")):
            r = run_no_tty([qpk, *args, *target], proj, env_src)
            assert r.returncode == 0 and said in r.stderr, f"9e {args}: {r.stderr}"
        assert not permits_in(permits), "9e saved a permit"
        r = run_no_tty([qpk, "approve", "--update"], proj, env_src)
        assert r.returncode != 0 and "needs the name" in r.stderr, f"9e approve --update: rc={r.returncode} {r.stderr}"

        # 9f. The first build of a project with a "no builds" lock covers all of it: still one question.
        write_tree_package("tree_other")
        env_first, permits = fresh_home("home_tree_first")
        proj = tree_project("proj_tree_first", "tree_low")
        r = run_no_tty([qpk, "install", "--no-build", *target], proj, env_first)
        assert r.returncode == 0, f"9f install --no-build: {r.stderr}"
        r = run_no_tty([qpk, "install", f"path:{work / 'tree_other'}", *target], proj, env_first)
        assert r.returncode != 0 and "already has, run `qpk approve" in r.stderr, f"9f without a terminal: {r.stderr}"
        for name in ("tree_low", "tree_other"):
            assert f"unapproved build for {name}" in r.stderr, f"9f does not name {name}: {r.stderr}"
        rc, out, seen = run_with_pty([qpk, "install", f"path:{work / 'tree_other'}", *target], proj, env_first, prompt=question)
        assert rc == 0 and seen == 1 and out.count("[y/N]") == 1, f"9f: rc={rc} seen={seen}\n{out}"
        assert len(permits_in(permits)) == 2, f"9f permits: {permits_in(permits)}"

        # 9g. If the approval cannot be saved after a yes, qpk says so, and does not say that nobody approved.
        ran.unlink()
        env_full, permits = fresh_home("home_tree_read_only")
        permits.mkdir(mode=0o500)
        proj = tree_project("proj_tree_read_only", "tree_top")
        if os.geteuid() != 0:
            rc, out, seen = run_with_pty([qpk, "install", *target], proj, env_full, prompt=question)
            assert rc != 0 and seen == 1, f"9g: rc={rc} seen={seen}\n{out}"
            assert "cannot read or save the approvals" in out and "BuildApprovalRequired" not in out, f"9g:\n{out}"
            assert not ran.exists(), "9g ran a build without a saved approval"
        permits.chmod(0o700)

        # 10. #2090: after `qpk add --name`, the printed steps approve and install the entry of that name.
        named_pkg = work / "named_pkg"
        named_pkg.mkdir()
        (named_pkg / "LICENSE").write_text("MIT License\nPermission is hereby granted, free of charge.\n")
        (named_pkg / "quickpack.yaml").write_text(
            "package:\n  name: named_pkg\n  version: 0.1.0\n  kind: lib\n  license: MIT\n"
            "entrypoints:\n  default:\n    library: built/out.txt\n    symbol: demo_init\n"
            "    build: mkdir -p built && printf built > built/out.txt\n"
        )
        shim = work / "qpk-shim"
        shim.mkdir()
        (shim / "qpk").symlink_to(qpk)
        (work / "home_named_user").mkdir()
        user_home = work / "home_named"
        env_named = dict(env, QUICKPACK_HOME=str(user_home), HOME=str(work / "home_named_user"), PATH=f"{shim}:{env.get('PATH', '')}")
        r = run_no_tty([qpk, "add", "-g", f"path:{named_pkg}", "--name", "other_name"], work, env_named)
        assert r.returncode != 0 and "BuildApprovalRequired" in r.stderr, f"10 add: {r.stderr}"
        lines = r.stderr.splitlines()
        assert "qpk: run interactively on a TTY, or run:" in lines, f"10 no remedy: {r.stderr}"
        remedy = lines[lines.index("qpk: run interactively on a TTY, or run:") + 1].strip()
        assert "--name other_name" in remedy, f"10 the remedy names another entry: {remedy}"
        r = subprocess.run(["sh", "-c", remedy], cwd=work, env=env_named, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=HANG_LIMIT_S)
        assert r.returncode == 0, f"10 {remedy!r}: {r.stderr}"
        user_manifest = (user_home / "global" / "quickpack.yaml").read_text()
        assert "  other_name:\n" in user_manifest and "named_pkg:" not in user_manifest, f"10 user packages:\n{user_manifest}"

        print("PASS test-qpk-build-prompt: all #1271 + #1315 scanner-policy checks passed")
        return 0
    finally:
        shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
