#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""A new user on Linux builds qsrv from source with qpk, and Zig has no network (#1291).

With an empty home folder: qpk init, qpk add --no-install qsrv, qpk lock --from-source, qpk install with each
`qpk approve` that it names, qpk verify. A second empty home folder repeats the install from the same lock.

  test-qpk-source-install.py --zig ZIG --qpk-version X.Y.Z
      the public qpk and the public releases. Set GH_TOKEN where many users share one address.
  test-qpk-source-install.py --zig ZIG --qpk-source DIR --packages DIR
      a qpk built from one checkout, and the packages of another one as releases on this machine, signed by a
      test key that only this qpk trusts. Packages of other repositories still come from GitHub.
"""

import argparse
import importlib.util
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import time

INSTALLER = "https://raw.githubusercontent.com/quicksilver-ai/quicksilver/main/scripts/install-qpk.sh"
SLUG = "quicksilver-ai/quicksilver"
OTHER_REPOSITORY = {"mlx_serve_text"}
TREE = OTHER_REPOSITORY | {
    "fsopen", "qsenv", "qsgate", "qslifecycle", "qsyaml", "quickcache", "quickdevice", "quickengine", "quickformats",
    "quickpack", "quickplan", "quickserve", "quickstream", "quickterm", "quicktok",
}
NO_NETWORK = "/usr/bin/unshare --user --map-current-user --net --"
start, failed, count = time.monotonic(), [], 0


def say(text):
    print(f"{time.monotonic() - start:7.1f}s {text}", flush=True)


def record(step, ok, note=""):
    global count
    count += 1
    if not ok:
        failed.append(step)
    say(f"{'PASS' if ok else 'FAIL'} {step}" + (f" - {note}" if note else ""))
    return ok


class User:
    def __init__(self, work, name, zig, path=(), env=None):
        self.name, self.calls = name, work / name / "zig-calls.log"
        home, tools, self.project = work / name / "home", work / name / "tools", work / name / "project"
        for folder in (home, tools, self.project):
            folder.mkdir(parents=True)
        self.calls.touch()
        wrapper = tools / "zig"
        wrapper.write_text(f"#!/bin/sh\necho \"$PWD: zig $*\" >> '{self.calls}'\nexec {NO_NETWORK} '{zig}' \"$@\"\n")
        wrapper.chmod(0o755)
        self.env = {
            "HOME": str(home), "USER": "user", "SHELL": "/bin/bash", "LANG": "C.UTF-8", "GIT_TERMINAL_PROMPT": "0",
            "PATH": ":".join([f"{home}/.local/bin", *map(str, path), str(tools), "/usr/bin", "/bin"]), **(env or {}),
        }

    def run(self, command, limit=2400):
        say(f"[{self.name}] $ {command}")
        r = subprocess.run(["/bin/bash", "-o", "pipefail", "-c", command], cwd=self.project, env=self.env, timeout=limit,
                           stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace")
        for line in r.stdout.splitlines()[-400:]:
            print("          | " + line[:400], flush=True)
        return r.returncode, r.stdout

    def check(self, command):
        rc, _ = self.run(command)
        return record(f"{self.name}: {command}", rc == 0, f"exit {rc}")

    def install(self):
        """qpk install without a terminal, with every approval that qpk asks for."""
        approved = []
        while True:
            rc, text = self.run("qpk install")
            asked = re.search(r"run `(qpk approve[^`]*)`", text)
            if rc == 0 or not asked or asked.group(1) in approved:
                break
            approved.append(asked.group(1))
            if self.run(asked.group(1))[0] != 0:
                break
        ok = record(f"{self.name}: qpk install", rc == 0, f"exit {rc}, {len(approved)} approvals: {'; '.join(approved)}")
        builds = [line for line in self.calls.read_text().splitlines() if ": zig build" in line]
        return record(f"{self.name}: Zig built something", bool(builds), f"{len(builds)} builds") and ok

    def licenses(self):
        """The new project has no license, and it does not take over quicktok's license exception for mlx_serve_text."""
        rc, text = self.run("qpk licenses")
        blocked = re.findall(r"(?m)^  \[\S+\] ([^\s:]+).*-> BLOCKED$", text)
        end = f"qpk licenses: FAIL ({len(blocked)} package(s) blocked by license policy)"
        ok = rc == 0 if not blocked else rc == 2 and set(blocked) <= {"project", "mlx_serve_text"} and end in text
        record(f"{self.name}: qpk licenses blocks only what is known", ok, f"exit {rc}, blocked: {' '.join(blocked) or 'none'}")

    def program_runs(self):
        programs = sorted((self.project / ".quickpack").rglob("zig-out/bin/qsrv"))
        if record(f"{self.name}: qsrv is there", len(programs) == 1, " ".join(map(str, programs))):
            self.check(f"'{programs[0]}' --version")


def locked_packages(lock):
    found, name = {}, None
    for line in lock.read_text().splitlines():
        entry, field = re.fullmatch(r"      ([\w.-]+):", line), re.fullmatch(r"        (\w+): (.+)", line)
        if entry:
            name = entry.group(1)
            found[name] = {}
        elif field and name:
            found[name][field.group(1)] = field.group(2).strip('"')
    return found


def check_lock(lock):
    locked = locked_packages(lock)
    say("in the lock: " + " ".join(sorted(locked)))
    for step, bad in (
        ("the lock holds the whole tree", TREE - set(locked)),
        ("each package has a commit", {n for n, p in locked.items() if not re.fullmatch(r"[0-9a-f]{40}", p.get("commit", ""))}),
        ("each package comes from a release", {n for n, p in locked.items() if "tag" not in p} - OTHER_REPOSITORY),
        ("nothing is ready-built", {n for n, p in locked.items() if p.get("archive_kind") == "prebuilt"}),
    ):
        record(step, bool(locked) and not bad, " ".join(sorted(bad)) or f"{len(locked)} packages")


def local_releases(work, zig, qpk_source, packages):
    """Returns the folder of the test qpk and the environment that leads it to the releases on this machine."""
    spec = importlib.util.spec_from_file_location("local_smoke", Path(__file__).with_name("test-qpk-prebuilt-local-smoke.py"))
    h = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(h)
    key, bare = f"{work}/key", f"{work}/quicksilver.git"
    h.run_cmd(["ssh-keygen", "-q", "-t", "ed25519", "-N", "", "-f", key])
    say(f"qpk from {h.run_cmd(['git', 'rev-parse', 'HEAD'], cwd=qpk_source).stdout.strip()}")
    h.run_cmd([zig, "build", "qpk", "-Dprecompile-metal=false", f"-Dtest-release-key={h.public_key(key)}", "--prefix", f"{work}/qpk"], cwd=qpk_source)

    commit = h.run_cmd(["git", "rev-parse", "HEAD"], cwd=packages).stdout.strip()
    say(f"packages from {commit}")
    h.run_cmd(["git", "init", "-q", "--bare", "-b", "main", bare])
    h.run_cmd(["git", "-C", bare, "fetch", "-q", "--no-tags", packages, "HEAD:refs/heads/main"])
    releases = []
    for manifest in sorted(Path(packages).glob("packages/*/quickpack.yaml")):
        field = dict(re.findall(r"(?m)^  (name|version|tag_prefix): (\S+)", manifest.read_text()))
        name = field["name"]
        if name not in TREE:
            continue
        tag, source = f"{field.get('tag_prefix', name)}-v{field['version']}", f"{name}-{field['version']}-source.tar.gz"
        h.run_cmd(["git", "-C", bare, "-c", "user.name=test", "-c", "user.email=test@example.invalid", "-c", "gpg.format=ssh",
                   "-c", f"user.signingkey={key}", "tag", "-s", "-m", tag, tag, commit])
        stage, folder = work / "stage" / name, work / "releases" / tag
        stage.mkdir(parents=True)
        folder.mkdir(parents=True)
        h.run_cmd(["bash", "-o", "pipefail", "-c", 'git -C "$0" archive "$1" | tar -x -C "$2"', bare, f"{commit}:packages/{manifest.parent.name}", str(stage)])
        if not (stage / "LICENSE").exists():
            shutil.copyfile(f"{packages}/LICENSE", stage / "LICENSE")
        h.pack_deterministic_tar_gz(str(stage), str(folder / source))
        h.sign_release_dir(str(folder), key, {
            "schema": 1, "package": name, "version": field["version"], "tag": tag, "commit": commit, "source_archive": source,
            "source_layout": "package_root", "assets": [{"name": source, "sha256": h.sha256_file(str(folder / source)), "kind": "source"}],
        })
        releases.append({"tag": tag, "commit": commit, "dir": str(folder)})
    say("releases on this machine: " + " ".join(r["tag"] for r in releases))
    server = h.start_local_release_server(str(work / "releases"), {SLUG: releases}, {SLUG: bare})
    return f"{work}/qpk/bin", {
        "QPK_GITHUB_API_URL": f"http://127.0.0.1:{server.server_port}", "GIT_ALLOW_PROTOCOL": "file:https", "GIT_CONFIG_COUNT": "1",
        "GIT_CONFIG_KEY_0": f"url.file://{bare}.insteadOf", "GIT_CONFIG_VALUE_0": f"https://github.com/{SLUG}.git",
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--zig", required=True, type=os.path.abspath)
    parser.add_argument("--qpk-version")
    parser.add_argument("--qpk-source", type=os.path.abspath)
    parser.add_argument("--packages", type=os.path.abspath)
    parser.add_argument("--notes", action="store_true", help="only the commands of the notes of qpk 0.7.4, in an empty folder, after the qpk init that they lack")
    args = parser.parse_args()
    if bool(args.qpk_source) != bool(args.packages) or bool(args.packages) == bool(args.qpk_version):
        parser.error("give --qpk-version, or --qpk-source and --packages")

    work = Path(tempfile.mkdtemp(prefix="qpk-source-install."))
    path, env = (), {"GH_TOKEN": os.environ.get("GH_TOKEN", "")}
    if args.packages:
        folder, env = local_releases(work, args.zig, args.qpk_source, args.packages)
        path = (folder,)

    def new_user(name):
        user = User(work, name, args.zig, path, env)
        ok = user.check("zig version")
        # Without a name, because Zig waits 100 s for a name server that it cannot reach.
        connect = "timeout 20 /bin/bash -c 'exec 3<>/dev/tcp/1.1.1.1/443'"
        open_rc, closed_rc = user.run(connect)[0], user.run(f"{NO_NETWORK} {connect}")[0]
        ok = record(f"{name}: no network where Zig runs, but outside", open_rc == 0 and closed_rc != 0, f"exit {closed_rc} and {open_rc}") and ok
        # GitHub answers only a few requests without a login from one address, and runners share theirs. The second
        # line is what the installer then tells the user.
        install = f"curl -fsSL {INSTALLER} | sh || curl -fsSL {INSTALLER} | sh -s -- --version {args.qpk_version}"
        return user, (args.packages or user.check(install)) and ok and user.check("qpk --version")

    first, ok = new_user("first")
    if args.notes:
        if ok and all(first.check(c) for c in ("qpk init", "qpk add --no-install qsrv", "qpk lock --from-source", "qpk approve", "qpk install")):
            check_lock(first.project / "quickpack.lock")
            first.check("qpk verify")
            first.program_runs()
    elif ok and all(first.check(c) for c in ("qpk init", "qpk add --no-install qsrv", "qpk lock --from-source")):
        check_lock(first.project / "quickpack.lock")
        if first.install():
            first.check("qpk verify")
            first.check("qpk scan")
            first.licenses()
            first.program_runs()
            second, ok = new_user("second")
            for name in ("quickpack.yaml", "quickpack.lock"):
                shutil.copyfile(first.project / name, second.project / name)
            if ok and second.install():
                same = (first.project / "quickpack.lock").read_bytes() == (second.project / "quickpack.lock").read_bytes()
                record("second: the lock is unchanged", same)
                second.check("qpk verify")
                second.program_runs()
    for step in failed:
        print(f"FAIL {step}")
    print(f"RESULT {'FAIL' if failed else 'PASS'} {count} checks, {len(failed)} failed", flush=True)
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
