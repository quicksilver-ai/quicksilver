#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""End-to-end CLI and PTY tests for unknown-device OS/arch prompting.

Covers host-fallback-design.md rev 2.1 §5 items 1-5:
  1. `--device nvidia-h100` without a TTY exits 2, prints the candidate list and
     exact `quickdevice declare` commands, and writes nothing.
  2. Real PTY pick of row 2 gives `cuda/linux/arm64`, saves nothing, and a second
     run prompts again (now showing the locked row first under Matching targets).
  3. Unsupported rows appear after matching rows and are marked unsupported.
  4. Running the printed `quickdevice declare --file ... --device-id ... --os ... --arch ...`
     produces a profile with no host os/arch/cpu leakage that runs non-interactively
     with zero prompt; a profile file missing os/arch exits 2 without a TTY and
     prompts with a PTY.
  5. `--device apple-m4` gives `metal/macos/arm64` non-interactively with no prompt.
"""

import os
import pty
import select
import shutil
import subprocess
import sys
import tempfile
import time

QPK_HANG_TIMEOUT_S = 300


def run_no_tty(cmd, cwd, env):
    return subprocess.run(
        cmd,
        cwd=cwd,
        env=env,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        timeout=QPK_HANG_TIMEOUT_S,
    )


def run_with_pty(cmd, cwd, env, send_on_prompt=b"2\n", timeout=float(QPK_HANG_TIMEOUT_S)):
    """Run cmd with both stdin and stderr attached to a real PTY.

    `send_on_prompt` may be a single `bytes` payload or a list/tuple of `bytes`
    payloads sent one per `Pick [1-` prompt occurrence.
    """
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
                    prompts_seen = buf.count(b"Pick [1-")
                    while sent_count < len(payloads) and prompts_seen > sent_count:
                        os.write(master_fd, payloads[sent_count])
                        sent_count += 1
                else:
                    break
            elif proc.poll() is not None:
                # Drain any remaining bytes after exit.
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
        rc = proc.wait(timeout=QPK_HANG_TIMEOUT_S)
    finally:
        os.close(master_fd)
    return rc, buf.decode("utf-8", "replace"), sent_count


def run_pty_stdin_pipe_stderr(cmd, cwd, env, timeout=float(QPK_HANG_TIMEOUT_S)):
    """Run cmd with stdin on a real PTY and stderr redirected to a pipe (not a TTY)."""
    master_fd, slave_fd = pty.openpty()
    try:
        proc = subprocess.Popen(
            cmd,
            cwd=cwd,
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
        stdout, stderr = proc.communicate(timeout=timeout)
        return proc.returncode, stdout, stderr
    except subprocess.TimeoutExpired:
        proc.kill()
        stdout, stderr = proc.communicate()
        raise TimeoutError(
            f"command hung with stdin=PTY and stderr=pipe (stderr TTY check missing?)\nstderr:\n{stderr}"
        )
    finally:
        os.close(master_fd)


def resolve_quickdevice(repo, work, explicit_path):
    """Locate quickdevice matching scripts/test-qpk-device-profile.sh."""
    if explicit_path:
        explicit_path = os.path.abspath(explicit_path)
        assert os.access(explicit_path, os.X_OK), f"missing executable quickdevice at {explicit_path}"
        return explicit_path
    env_qd = os.environ.get("QUICKDEVICE")
    if env_qd:
        env_qd = os.path.abspath(env_qd)
        assert os.access(env_qd, os.X_OK), f"missing executable QUICKDEVICE at {env_qd}"
        return env_qd
    for cand in (
        os.path.join(repo, "zig-out", "bin", "quickdevice"),
        os.path.join(repo, "packages", "quickdevice", "zig-out", "bin", "quickdevice"),
    ):
        if os.access(cand, os.X_OK):
            return cand
    qd_out = os.path.join(work, "qd-out")
    subprocess.run(
        ["zig", "build", "quickdevice", "--prefix", qd_out],
        cwd=repo,
        check=True,
        timeout=QPK_HANG_TIMEOUT_S,
    )
    built = os.path.join(qd_out, "bin", "quickdevice")
    assert os.access(built, os.X_OK), f"missing built quickdevice at {built}"
    return built


def main():
    repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    qpk = os.path.abspath(sys.argv[1]) if len(sys.argv) > 1 else os.path.join(repo, "zig-out", "bin", "qpk")
    explicit_qd = sys.argv[2] if len(sys.argv) > 2 else None
    assert os.access(qpk, os.X_OK), f"missing executable qpk at {qpk}"

    work = tempfile.mkdtemp(prefix="qpk-unknown-dev-")
    try:
        qd = resolve_quickdevice(repo, work, explicit_qd)
        home = os.path.join(work, "home")
        qpk_home = os.path.join(work, "qpk-home")
        proj = os.path.join(work, "proj")
        dep = os.path.join(proj, "dep")
        recipes_cuda = os.path.join(proj, "recipes", "cuda")
        os.makedirs(home)
        os.makedirs(qpk_home)
        os.makedirs(dep)
        os.makedirs(recipes_cuda)

        with open(os.path.join(dep, "LICENSE"), "w") as fh:
            fh.write("MIT License\nPermission is hereby granted, free of charge, without restriction.\n")
        with open(os.path.join(dep, "data.txt"), "w") as fh:
            fh.write("hello\n")
        with open(os.path.join(proj, "quickpack.yaml"), "w") as fh:
            fh.write(
                "package:\n"
                "  name: prompt-app\n"
                "  version: 0.1.0\n"
                "libs:\n"
                "  demo:\n"
                "    source: path\n"
                "    path: ./dep\n"
                "scripts:\n"
                "  outer: 'printf \"OUTER DEV=%s OS=%s ARCH=%s\\n\" \"${QPK_DEVICE-unset}\" \"${QPK_TARGET_OS-unset}\" \"${QPK_TARGET_ARCH-unset}\" > nested.txt && qpk list > nested-list.txt 2>&1 && qpk run inner'\n"
                "  inner: 'printf \"INNER DEV=%s OS=%s ARCH=%s\\n\" \"${QPK_DEVICE-unset}\" \"${QPK_TARGET_OS-unset}\" \"${QPK_TARGET_ARCH-unset}\" >> nested.txt && qpk list >> nested-list.txt 2>&1'\n"
            )
        with open(os.path.join(recipes_cuda, "sm86-rtx-3090.yaml"), "w") as fh:
            fh.write(
                "recipe:\n"
                "  schema: 2\n"
                "target:\n"
                "  vendor: nvidia\n"
                '  chip: "NVIDIA GeForce RTX 3090"\n'
                "  gpu_family: sm86\n"
            )

        clean_env = {
            "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
            "HOME": home,
            "QUICKPACK_HOME": qpk_home,
        }

        # 1. Non-TTY --device nvidia-h100 -> exit 2, list + exact declare commands, nothing written.
        r1 = run_no_tty([qpk, "lock", "--device", "nvidia-h100"], proj, clean_env)
        assert r1.returncode == 2, f"expected exit 2, got {r1.returncode}\nstderr:\n{r1.stderr}"
        assert "cuda/linux/x86_64" in r1.stderr, r1.stderr
        assert "cuda/linux/arm64" in r1.stderr, r1.stderr
        assert "no recipe (unsupported)" in r1.stderr, r1.stderr
        assert "recipe: sm86-rtx-3090" in r1.stderr, r1.stderr
        assert "does not match this device: unsupported" in r1.stderr, r1.stderr
        assert (
            "quickdevice declare --file nvidia-h100-linux-x86_64.yaml --device-id nvidia-h100 --os linux --arch x86_64"
            in r1.stderr
        ), r1.stderr
        assert not os.path.exists(os.path.join(proj, "quickpack.lock")), "lock must not be written on exit 2"
        assert not os.path.exists(os.path.join(home, ".quickdevice", "choices")), "must not save choices"
        print("PASS U1: non-TTY --device nvidia-h100 exits 2 with list, note, and declare commands")

        # 1b. Stdin on a real PTY with stderr redirected to a pipe -> still non-interactive exit 2 (never hangs).
        rc1b, _, err1b = run_pty_stdin_pipe_stderr([qpk, "lock", "--device", "nvidia-h100"], proj, clean_env)
        assert rc1b == 2, f"expected exit 2 when stderr is not a TTY, got {rc1b}\nstderr:\n{err1b}"
        assert "cuda/linux/x86_64" in err1b, err1b
        assert "quickdevice declare --file nvidia-h100-linux-x86_64.yaml" in err1b, err1b
        assert not os.path.exists(os.path.join(proj, "quickpack.lock")), "lock must not be written when stderr is not a TTY"
        print("PASS U1b: stdin=PTY + stderr=pipe exits 2 with list and declare commands without prompting")

        # 2. PTY: bare Enter must repeat the prompt (never auto-pick row 1); explicit "2" picks cuda/linux/arm64, nothing saved.
        rc2, out2, sent2 = run_with_pty([qpk, "lock", "--device", "nvidia-h100"], proj, clean_env, [b"\n", b"2\n"])
        assert sent2 == 2, f"expected Enter to repeat prompt then accept '2', sent={sent2}:\n{out2}"
        assert "(default)" not in out2, f"prompt must not advertise a default row:\n{out2}"
        assert "Please enter a number between 1 and 2." in out2, out2
        assert rc2 == 0, f"expected exit 0 from PTY lock, got {rc2}\n{out2}"
        with open(os.path.join(proj, "quickpack.lock")) as fh:
            lock_txt = fh.read()
        assert "cuda/linux/arm64:" in lock_txt, lock_txt
        assert "cuda/macos/" not in lock_txt, lock_txt
        assert not os.path.exists(os.path.join(home, ".quickdevice", "choices")), "must not save pick"
        print("PASS U2: bare Enter repeats prompt (no default); explicit '2' locks cuda/linux/arm64 and saves nothing")

        # 3. Second PTY run prompts again; matching lock row precedes unsupported platform row.
        rc3, out3, sent3 = run_with_pty([qpk, "list", "--device", "nvidia-h100"], proj, clean_env, b"1\n")
        assert sent3 == 1, f"expected second run to prompt again, got:\n{out3}"
        assert rc3 == 0, f"expected exit 0 on second PTY run, got {rc3}\n{out3}"
        idx_match = out3.find("Matching targets:")
        idx_unsup = out3.find("Unsupported targets:")
        idx_arm64 = out3.find("cuda/linux/arm64")
        idx_x86 = out3.find("cuda/linux/x86_64")
        assert 0 <= idx_match < idx_arm64 < idx_unsup < idx_x86, (
            f"expected matching lock row before unsupported row:\n{out3}"
        )
        assert "in your lock" in out3, out3
        assert "no recipe (unsupported)" in out3, out3
        print("PASS U3: second PTY run prompts again with matching lock row before unsupported rows")

        # 3b. Nested qpk inside `qpk run --device nvidia-h100 outer` prompts ONCE in parent,
        #     exports picked OS/arch to child env only (nothing on disk), and child never re-prompts.
        rc3_inst, out3_inst, _ = run_with_pty([qpk, "install", "--frozen", "--device", "nvidia-h100"], proj, clean_env, b"1\n")
        assert rc3_inst == 0, f"expected exit 0 from frozen PTY install, got {rc3_inst}\n{out3_inst}"
        nested_env = dict(clean_env)
        nested_env["PATH"] = os.path.dirname(qpk) + os.pathsep + clean_env["PATH"]
        rc3b, out3b, sent3b = run_with_pty([qpk, "run", "--device", "nvidia-h100", "outer"], proj, nested_env, b"1\n")
        assert sent3b == 1, f"expected single parent prompt, sent={sent3b}:\n{out3b}"
        assert out3b.count("Pick [1-") == 1, f"nested child must not prompt a second time:\n{out3b}"
        assert rc3b == 0, f"expected exit 0 from nested PTY qpk run, got {rc3b}\n{out3b}"
        with open(os.path.join(proj, "nested.txt")) as fh:
            nested_txt = fh.read()
        assert "OUTER DEV=nvidia-h100 OS=linux ARCH=arm64" in nested_txt, nested_txt
        assert "INNER DEV=nvidia-h100 OS=linux ARCH=arm64" in nested_txt, nested_txt
        assert not os.path.exists(os.path.join(home, ".quickdevice", "choices")), "must not save pick to disk"
        print("PASS U3b: nested qpk inside qpk run inherits picked OS/arch via child env only without re-prompting")

        # 4a. Exact `quickdevice declare` command creates clean profile; qpk lock runs non-interactively.
        h100_x86 = os.path.join(work, "nvidia-h100-linux-x86_64.yaml")
        r4_decl = run_no_tty(
            [qd, "declare", "--file", h100_x86, "--device-id", "nvidia-h100", "--os", "linux", "--arch", "x86_64"],
            proj,
            clean_env,
        )
        assert r4_decl.returncode == 0, (r4_decl.returncode, r4_decl.stdout, r4_decl.stderr)
        with open(h100_x86) as fh:
            decl_yaml = fh.read()
        assert "os: linux" in decl_yaml and "arch: x86_64" in decl_yaml, decl_yaml
        assert "os: macos" not in decl_yaml and "cpu_cores:" not in decl_yaml, decl_yaml
        assert "vendor: nvidia" in decl_yaml and "cuda" in decl_yaml, decl_yaml

        r4_lock = run_no_tty([qpk, "lock", "--device", h100_x86], proj, clean_env)
        assert r4_lock.returncode == 0, (r4_lock.returncode, r4_lock.stdout, r4_lock.stderr)
        with open(os.path.join(proj, "quickpack.lock")) as fh:
            lock_txt = fh.read()
        assert "cuda/linux/x86_64:" in lock_txt, lock_txt
        assert "cuda/linux/arm64:" in lock_txt, lock_txt
        print("PASS U4a: declared profile file with os/arch locks cuda/linux/x86_64 with zero prompt")

        # 4b. Profile file without os/arch exits 2 non-TTY and prompts with PTY.
        no_os_file = os.path.join(work, "no-os.yaml")
        with open(no_os_file, "w") as fh:
            fh.write("schema_version: 1\ndevice_id: custom-cuda\nvendor: nvidia\nendpoints: [cuda]\n")
        r4b_notty = run_no_tty([qpk, "list", "--device", no_os_file], proj, clean_env)
        assert r4b_notty.returncode == 2, (r4b_notty.returncode, r4b_notty.stderr)
        assert f"quickdevice declare --file {no_os_file} --os linux --arch" in r4b_notty.stderr, r4b_notty.stderr
        rc4b_pty, out4b_pty, sent4b = run_with_pty([qpk, "list", "--device", no_os_file], proj, clean_env, b"1\n")
        assert sent4b and rc4b_pty == 0, (rc4b_pty, sent4b, out4b_pty)
        print("PASS U4b: profile file without os/arch exits 2 non-TTY and prompts in PTY")

        # 4c. Non-catalog `quickdevice declare --file <new> --device-id custom-x` starts clean
        #     (no host os/arch/cpu_cores leaked), and invalid --os / --arch values are refused.
        custom_file = os.path.join(work, "custom-x.yaml")
        r4c = run_no_tty(
            [qd, "declare", "--file", custom_file, "--device-id", "custom-x"],
            proj,
            clean_env,
        )
        assert r4c.returncode == 0, (r4c.returncode, r4c.stdout, r4c.stderr)
        with open(custom_file) as fh:
            custom_yaml = fh.read()
        assert "device_id: custom-x" in custom_yaml, custom_yaml
        for forbidden in ("\nos:", "\narch:", "\nchip:", "\nvendor:", "\nos_version:", "\ncpu_cores:"):
            assert forbidden not in ("\n" + custom_yaml), f"host field {forbidden.strip()} leaked:\n{custom_yaml}"

        no_id_file = os.path.join(work, "no-id.yaml")
        r4c_noid = run_no_tty(
            [qd, "declare", "--file", no_id_file, "--tag", "custom-tag"],
            proj,
            clean_env,
        )
        assert r4c_noid.returncode == 0, (r4c_noid.returncode, r4c_noid.stdout, r4c_noid.stderr)
        with open(no_id_file) as fh:
            no_id_yaml = fh.read()
        assert "custom-tag" in no_id_yaml, no_id_yaml
        for forbidden in ("\nos:", "\narch:", "\nchip:", "\nvendor:", "\nos_version:", "\ncpu_cores:"):
            assert forbidden not in ("\n" + no_id_yaml), f"host field {forbidden.strip()} leaked into no-id.yaml:\n{no_id_yaml}"

        bad_os_file = os.path.join(work, "bad-os.yaml")
        r4c_bad_os = run_no_tty([qd, "declare", "--file", bad_os_file, "--os", "plan9"], proj, clean_env)
        assert r4c_bad_os.returncode != 0, "expected invalid --os plan9 to be refused"
        assert not os.path.exists(bad_os_file), "failed declare must not create output file"

        bad_arch_file = os.path.join(work, "bad-arch.yaml")
        r4c_bad_arch = run_no_tty([qd, "declare", "--file", bad_arch_file, "--arch", "riscv64"], proj, clean_env)
        assert r4c_bad_arch.returncode != 0, "expected invalid --arch riscv64 to be refused"
        assert not os.path.exists(bad_arch_file), "failed declare must not create output file"
        print("PASS U4c: non-catalog declare writes no host os/arch and refuses invalid --os/--arch")

        # 5. --device apple-m4 gives metal/macos/arm64 with no prompt.
        r5 = run_no_tty([qpk, "lock", "--device", "apple-m4"], proj, clean_env)
        assert r5.returncode == 0, (r5.returncode, r5.stdout, r5.stderr)
        with open(os.path.join(proj, "quickpack.lock")) as fh:
            lock_txt = fh.read()
        assert "metal/macos/arm64:" in lock_txt, lock_txt
        print("PASS U5: --device apple-m4 locks metal/macos/arm64 non-interactively with no prompt")
        print("test-qpk-unknown-device-prompt: ALL 9 CHECKS PASSED")
    finally:
        shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
    main()
