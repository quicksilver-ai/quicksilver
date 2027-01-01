#!/usr/bin/env python3
# Copyright 2026 Quicksilver AI
# SPDX-License-Identifier: Apache-2.0
"""`qpk install qsrv` takes the signed, ready-built release of qsrv and never builds (#2011).

Packs qsrv for this host, puts it into a local release that a test key signs, and installs it with a
test build of qpk. Every compiler on PATH fails and leaves a mark, and only 127.0.0.1 can be reached, so
neither a build nor a download from elsewhere can pass.

Needs zig-out/bin/qpk and Zig (to pack qsrv and to build the test qpk).
Usage: scripts/test-qsrv-install.py [--archive-dir <dir with qsrv-*.tar.gz and .meta.json>]
"""

import argparse
import importlib.util
import json
import os
import platform
import shutil
import subprocess
import tempfile

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SLUG = "quicksilver-ai/quicksilver"


def load_helpers():
    """The local release server and the signing of test-qpk-prebuilt-local-smoke.py."""
    path = os.path.join(ROOT, "scripts/test-qpk-prebuilt-local-smoke.py")
    spec = importlib.util.spec_from_file_location("local_smoke", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--archive-dir", default="")
    args = parser.parse_args()
    h = load_helpers()
    # The user's git config (hooks, signing program) must not reach the test's repositories.
    os.environ["GIT_CONFIG_GLOBAL"] = "/dev/null"
    os.environ["GIT_CONFIG_NOSYSTEM"] = "1"

    target, os_dir = {
        ("Darwin", "arm64"): ("darwin-arm64", "macos"),
        ("Linux", "x86_64"): ("linux-x86_64", "linux"),
        ("Linux", "aarch64"): ("linux-arm64", "linux"),
    }[(platform.system(), platform.machine())]
    ver = h.parse_yaml_version(os.path.join(ROOT, "packages/quickserve/quickpack.yaml"))
    zig = os.environ.get("ZIG", "zig")
    work = os.path.realpath(tempfile.mkdtemp(prefix="test-qsrv-install."))
    srv = None
    try:
        # The key of the releases and tags, a qpk that has it built in, and qsrv as the release packs it.
        ssh_key = f"{work}/key"
        h.run_cmd(["ssh-keygen", "-q", "-t", "ed25519", "-N", "", "-f", ssh_key])
        h.run_cmd([zig, "build", "qpk", "-Dprecompile-metal=false", f"-Dtest-release-key={h.public_key(ssh_key)}", "--prefix", f"{work}/tk"], cwd=ROOT)
        qpk = f"{work}/tk/bin/qpk"
        packed = os.path.abspath(args.archive_dir) if args.archive_dir else f"{work}/packed"
        if not args.archive_dir:
            h.run_cmd(["bash", "scripts/package-qsrv.sh", "--out-dir", packed, target], cwd=ROOT)
        archive = f"qsrv-{ver}-{target}.tar.gz"
        with open(f"{packed}/{archive}.meta.json", encoding="utf-8") as f:
            meta = json.load(f)

        major, minor, _ = ver.split(".")
        newer = f"{major}.{int(minor) + 1}.0"
        tag, newer_tag = f"qsrv-v{ver}", f"qsrv-v{newer}"
        bare, commit = h.make_signed_bare_repo(work, "quicksilver", ssh_key, [tag, newer_tag])

        def release(version, assets):
            """Makes the folder of one release; `assets` are its ready-built archives."""
            folder = f"{work}/releases/qsrv-v{version}"
            os.makedirs(folder)
            source = f"quickserve-{version}-source.tar.gz"
            # As `qpk publish` packs it: the folder of the package, with the license of the repository.
            stage = f"{work}/source-{version}"
            os.makedirs(stage)
            h.run_cmd(["git", "archive", "-o", f"{stage}.tar", "HEAD:packages/quickserve"], cwd=ROOT)
            h.run_cmd(["tar", "-xf", f"{stage}.tar", "-C", stage])
            shutil.copyfile(f"{ROOT}/LICENSE", f"{stage}/LICENSE")
            h.pack_deterministic_tar_gz(stage, f"{folder}/{source}")
            entries = [{"name": source, "sha256": h.sha256_file(f"{folder}/{source}"), "kind": "source"}]
            for asset in assets:
                shutil.copyfile(f"{packed}/{asset['name']}", f"{folder}/{asset['name']}")
                entries.append({**{k: v for k, v in asset.items() if k not in ("schema", "toolchain")}, "kind": "prebuilt"})
            h.sign_release_dir(folder, ssh_key, {
                "schema": 1, "package": "quickserve", "version": version, "tag": f"qsrv-v{version}",
                "commit": commit, "source_archive": source, "source_layout": "package_root", "assets": entries,
            })
            return {"tag": f"qsrv-v{version}", "commit": commit, "dir": folder}

        releases = {SLUG: []}
        srv = h.start_local_release_server(f"{work}/releases", releases, {SLUG: bare})

        trap, mark = f"{work}/trap", f"{work}/compiler-was-called"
        os.makedirs(trap)
        for tool in ("zig", "cc", "gcc", "clang", "xcodebuild"):
            with open(f"{trap}/{tool}", "w", encoding="utf-8") as f:
                f.write(f'#!/bin/sh\necho "{tool} $*" >> "{mark}"\nexit 99\n')
            os.chmod(f"{trap}/{tool}", 0o755)

        def env_for(name):
            home = f"{work}/{name}/home"
            os.makedirs(home)
            env = {
                "PATH": f"{trap}:/usr/bin:/bin", "HOME": home, "QUICKPACK_HOME": f"{work}/{name}/qpk",
                "QPK_NO_MODIFY_PATH": "1",
                "QPK_GITHUB_API_URL": f"http://127.0.0.1:{srv.server_port}",
                # Nothing but this host: git reads files only, and every other download meets a dead proxy.
                "GIT_ALLOW_PROTOCOL": "file", "GIT_CONFIG_COUNT": "1",
                "GIT_CONFIG_KEY_0": f"url.file://{bare}.insteadOf", "GIT_CONFIG_VALUE_0": f"https://github.com/{SLUG}.git",
                "http_proxy": "http://127.0.0.1:1", "https_proxy": "http://127.0.0.1:1", "no_proxy": "127.0.0.1",
            }
            if os_dir == "macos":
                env["DEVELOPER_DIR"] = h.COMMAND_LINE_TOOLS
            return env

        def folder(name):
            os.makedirs(f"{work}/{name}/cwd")
            return f"{work}/{name}/cwd"

        def no_compiler(step):
            assert not os.path.exists(mark), f"{step} called a compiler: {open(mark, encoding='utf-8').read()}"

        def check_program(path, env):
            assert h.sha256_file(path) == meta["binaries"][0]["sha256"], f"{path} is not the released program"
            for flag in ("--version", "--help"):
                h.run_cmd([path, flag], env=env)

        # 1. Before the first release: a clear refusal, and nothing is built or written.
        env = env_for("early")
        r = h.run_cmd([qpk, "install", "qsrv"], cwd=folder("early"), env=env, check=False)
        assert r.returncode != 0 and "qsrv has no release yet that this qpk can install" in r.stderr, r.stderr
        assert "packages/quickserve/README.md#build-from-source" in r.stderr, r.stderr
        no_compiler("install without a release")
        assert not os.path.exists(f"{env['HOME']}/.local/bin/qsrv")
        print("PASS 1: without a release, qpk install qsrv says so and names the source build")

        # 2. For the user, outside a project: both commands, the released program, a version range.
        releases[SLUG].append(release(ver, [meta]))
        env = env_for("user")
        cwd = folder("user")
        r = h.run_cmd([qpk, "install", "qsrv"], cwd=cwd, env=env)
        no_compiler("qpk install qsrv")
        assert "qpk: quickserve: ready-built for " in r.stderr, r.stderr
        for command in ("qsrv", "qslv"):
            check_program(f"{env['HOME']}/.local/bin/{command}", env)
        with open(f"{env['QUICKPACK_HOME']}/global/quickpack.yaml", encoding="utf-8") as f:
            text = f.read()
        assert f"    version: ^{ver}\n" in text and "rev:" not in text, text
        with open(f"{env['QUICKPACK_HOME']}/global/quickpack.lock", encoding="utf-8") as f:
            assert tag in f.read()
        h.run_cmd([qpk, "verify", "-g"], cwd=cwd, env=env)
        no_compiler("qpk verify")
        print("PASS 2: qpk install qsrv links qsrv and qslv from the ready-built release")

        # 3. In a project, with `add` and with `install`, for each of the three names.
        for name, command in (("qsrv", "add"), ("qslv", "install"), ("quickserve", "install")):
            env = env_for(f"project-{name}")
            cwd = folder(f"project-{name}")
            with open(f"{cwd}/quickpack.yaml", "w", encoding="utf-8") as f:
                f.write("package:\n  name: app\n  version: 0.1.0\n  license: Apache-2.0\n")
            r = h.run_cmd([qpk, command, name], cwd=cwd, env=env)
            assert "qpk: quickserve: ready-built for " in r.stderr, r.stderr
            check_program(f"{cwd}/.quickpack/libs/quickserve/zig-out/bin/qsrv", env)
            h.run_cmd([qpk, "verify"], cwd=cwd, env=env)
            # The licences in the archive must not stop a user's own licence check (#2030).
            h.run_cmd([qpk, "licenses"], cwd=cwd, env=env)
            no_compiler(f"qpk {command} {name}")
        print("PASS 3: qpk add and qpk install take the ready-built release in a project")

        # 4. A project that pins a commit keeps it, and qpk says how to change it.
        env = env_for("pinned")
        cwd = folder("pinned")
        pinned = (
            "package:\n  name: app\n  version: 0.1.0\n"
            f"libs:\n  quickserve:\n    source: github\n    repo: {SLUG}\n    subdir: packages/quickserve\n    rev: {commit}\n"
        )
        with open(f"{cwd}/quickpack.yaml", "w", encoding="utf-8") as f:
            f.write(pinned)
        r = h.run_cmd([qpk, "add", "--no-install", "qsrv"], cwd=cwd, env=env)
        assert "keeping 'quickserve', already declared as" in r.stderr and "`qpk remove quickserve` first" in r.stderr, r.stderr
        with open(f"{cwd}/quickpack.yaml", encoding="utf-8") as f:
            assert f.read() == pinned
        print("PASS 4: a pinned commit stays, with the way to change it")

        # 5. A newer release outside the range: one line names it, and the range still decides.
        releases[SLUG].append(release(newer, []))
        env = env_for("newer")
        r = h.run_cmd([qpk, "install", "qsrv"], cwd=folder("newer"), env=env)
        line = f"qpk: quickserve {newer} is out, but not in the range '^{ver}'; upgrade qpk to install it as 'qsrv'"
        assert r.stderr.count(line) == 1, r.stderr
        check_program(f"{env['HOME']}/.local/bin/qsrv", env)
        no_compiler("install beside a newer release")
        print("PASS 5: one line names a newer release outside the range")

        # 6. The qpk that is released does not have the test key: it refuses, without a lock and with one.
        fingerprint = h.run_cmd(["ssh-keygen", "-lf", f"{ssh_key}.pub"]).stdout.split()[1]
        env = env_for("other-key")
        cwd = folder("other-key")
        for file, command in (("quickpack.yaml", ["lock"]), ("quickpack.lock", ["install"]), ("quickpack.lock", ["install", "--frozen"])):
            shutil.copyfile(f"{work}/project-qsrv/cwd/{file}", f"{cwd}/{file}")
            r = h.run_cmd([f"{ROOT}/zig-out/bin/qpk", *command], cwd=cwd, env=env, check=False)
            assert r.returncode != 0 and f"signed with unrecognized key {fingerprint}" in r.stderr, (command, r.stderr)
            assert not os.path.exists(f"{cwd}/.quickpack/libs/quickserve"), command
        no_compiler("a refused install")
        print("PASS 6: a qpk without the test key refuses the release, listed and locked")
    finally:
        if srv is not None:
            srv.shutdown()
            srv.server_close()
        subprocess.run(["chmod", "-R", "u+rwx", work], check=False, stderr=subprocess.DEVNULL)
        shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
    main()
