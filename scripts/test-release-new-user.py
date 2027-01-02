#!/usr/bin/env python3
# Copyright 2026 Quicksilver AI
# SPDX-License-Identifier: Apache-2.0
"""What a new user and a user of today's versions get from release files that are not published yet.

Run it on an Apple silicon Mac after a green manual run of release-qpk.yml and before publish-qpk-release.sh.
--run-files is a folder with the artifacts prepared-quickpack/ and prepared-quickserve/ of that run. Releases of
qwen4 and omlx can be tested with them; without their options, the test takes their newest public version.

A local stand-in for GitHub gives qpk the real list of releases plus the candidates. Everything else is real:
  new       an empty home folder: the install script, then qsrv, qwen4 and omlx by their plain names, and a project
  update    an empty home folder: the public versions of today from GitHub, then the candidates over them
  homebrew  a Homebrew of its own: today's qpk, the upgrade to the candidate, brew test, a new install

What differs from the real release:
  - A key of this run signs the candidates. So a qpk that trusts it too, built here from the commit of the run,
    installs them. The qpk of the release gets installed as well, and works with the public releases.
  - With --mlx-wheels, the MLX wheel comes from this machine, and three addresses in the requirements of omlx differ.
  - It does not test `brew install zeromlx` and `brew audit --online`.

It needs the network, the Command Line Tools, the pinned Zig on PATH, Python 3.11 to 3.13 for omlx, and 50 GB. Without
GH_TOKEN, GitHub allows 60 API requests an hour. If they run out, the output says so. It
loads no model: scripts/test-release-serve.py does that afterwards, with the home folders that this test leaves.
It writes only into --work and removes nothing. At the end it compares the packages, commands, shell files and
Homebrew of the real user with their state before. Another program that changes them meanwhile makes that check fail.

--replay repeats the test with files that are already published: it leaves their versions, and newer ones, out of
the public releases. So a change of this script can be tested between two releases.
"""

import argparse
import importlib.util
import json
import os
import platform
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
QS, Q4, OM = "quicksilver-ai/quicksilver", "quicksilver-ai/qwen4", "quicksilver-ai/omlx"
# The name that a user types: repository, package, prefix of its tags.
PACKAGES = {"qpk": (QS, "quickpack", "qpk-v"), "qsrv": (QS, "quickserve", "qsrv-v"), "qwen4": (Q4, "qwen4", "v"), "omlx": (OM, "omlx", "omlx-v")}
TARGETS = {"darwin-arm64": ("macos", "arm64"), "linux-arm64": ("linux", "arm64"), "linux-x86_64": ("linux", "x86_64")}
SYSTEM_PATH = "/usr/bin:/bin:/usr/sbin:/sbin"

rows, t0, screen = [], time.monotonic(), threading.Lock()


def load_script(name):
    spec = importlib.util.spec_from_file_location(name.replace("-", "_"), ROOT / f"scripts/{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


h = load_script("test-qpk-prebuilt-local-smoke")    # the stand-in for GitHub and the signing


def say(text):
    with screen:
        print(f"{time.monotonic() - t0:7.1f}s {text}", flush=True)


def record(step, ok, note=""):
    rows.append((bool(ok), step))
    say(f"{'PASS' if ok else 'FAIL'} {step}" + (f" - {note}" if note else ""))
    return bool(ok)


def need(step, ok, note=""):
    if not record(step, ok, note):
        raise SystemExit(f"stopped: nothing after '{step}' can be tested")


def guarded(name, work):
    say(f"== {name}")
    try:
        work()
        return True
    except (Exception, SystemExit) as error:
        return record(f"{name}: the test itself stopped", False, str(error)[-2000:])


def finish(name):
    bad = [step for ok, step in rows if not ok]
    for step in bad:
        print(f"FAIL {step}")
    print(f"{name}: {'FAIL' if bad else 'PASS'} {len(rows)} checks, {len(bad)} failed", flush=True)
    return 1 if bad else 0


def together(*works):
    """Runs the works side by side and waits for all. The first error comes out after that."""
    with ThreadPoolExecutor(len(works)) as pool:
        running = [pool.submit(work) for work in works]
    for one in running:
        one.result()


def user_env(home, path):
    """Nothing of the real user's settings, and no Xcode."""
    return {"HOME": str(home), "USER": os.environ.get("USER", "user"), "SHELL": "/bin/zsh", "LANG": "en_US.UTF-8", "TMPDIR": os.environ.get("TMPDIR", "/tmp"),
            "PATH": path, "DEVELOPER_DIR": h.COMMAND_LINE_TOOLS, "GIT_TERMINAL_PROMPT": "0"}


def requests_left():
    """How many API requests GitHub still allows this hour. This question does not count."""
    code, body = h.ask_github("https://api.github.com/rate_limit")
    return json.loads(body)["resources"]["core"]["remaining"] if code == 200 else 0


def number(version):
    return tuple(int(n) for n in version.split("."))


def field(path, name):
    return re.search(rf"(?m)^  {name}: (\S+)$", Path(path).read_text()).group(1)


def allows(wanted, version):
    """A caret range or an exact version, as quickpack.yaml has it."""
    if not wanted.startswith("^"):
        return wanted == version
    low, v = number(wanted[1:]), number(version)
    fixed = next((i for i, n in enumerate(low) if n), 2) + 1
    return v >= low and v[:fixed] == low[:fixed]


def declared_range(home, package):
    text = (home / ".quickpack/global/quickpack.yaml").read_text()
    found = re.search(rf"(?m)^  {package}:\n(?:    .*\n)*?    version: \"?([^\"\n]+)\"?\n", text)
    return found.group(1) if found else None


def installed_hashes(text):
    return dict(re.findall(r"(?m)^qpk: installed (\S+) \(\S+\) -> \S+ \(sha256=(\w+)\)$", text))


def locks(lock, tag):
    return re.search(rf"(?m)^\s+tag: {re.escape(tag)}$", lock.read_text())


class Candidates:
    """The releases under test, in a stand-in for GitHub."""

    def __init__(self, args):
        self.args, self.work = args, args.work
        self.versions, self.commits = {}, {}        # of the candidates only
        self.public, self.today = {}, {}            # GitHub's lists of releases, and the newest public versions
        self.releases, self.repos = {}, {}
        (self.work / "build-home").mkdir()
        self.env = {"HOME": str(self.work / "build-home"), "PATH": f"{Path(args.zig).parent}:{SYSTEM_PATH}", "LANG": "en_US.UTF-8", "TMPDIR": os.environ.get("TMPDIR", "/tmp"),
                    "GIT_TERMINAL_PROMPT": "0", "GIT_CONFIG_GLOBAL": "/dev/null", "GIT_CONFIG_NOSYSTEM": "1", "ZIG_GLOBAL_CACHE_DIR": str(self.work / "zig-cache")}
        if "DEVELOPER_DIR" in os.environ:
            self.env["DEVELOPER_DIR"] = os.environ["DEVELOPER_DIR"]
        self.key = self.work / "test-key"
        self.run("ssh-keygen", "-q", "-t", "ed25519", "-N", "", "-f", self.key)
        self.check_files()
        server = h.start_local_release_server("", self.releases, self.repos, self.public)
        self.url = f"http://127.0.0.1:{server.server_port}"
        if args.replay:
            self.today_url = f"http://127.0.0.1:{h.start_local_release_server('', {}, {}, self.public).server_port}"
        together(*(lambda slug=slug: self.read_github(slug) for slug in (QS, Q4, OM)))
        for name, version in self.versions.items():
            need(f"build: {name} {version} is newer than the public {self.today[name]}", number(version) > number(self.today[name]))
        works = [self.quicksilver, self.test_qpk]
        works += [self.qwen4] if "qwen4" in self.versions else []
        works += [self.omlx] if "omlx" in self.versions else []
        together(*works)
        self.make_installer()

    def run(self, *command, cwd=None):
        return h.run_cmd([str(word) for word in command], cwd=cwd or self.work, env=self.env).stdout

    def check_files(self):
        """Before anything else: are these the files that will be published?"""
        args = self.args
        self.dist = {name: args.run_files / f"prepared-{PACKAGES[name][1]}" / "dist" for name in ("qpk", "qsrv")}
        for name, dist in self.dist.items():
            made = json.loads((dist / "provenance.json").read_text())
            need(f"files: {name} is from run {args.run}", f"/actions/runs/{args.run}/" in made["run"], made["run"])
            self.versions[name] = made["tag"][len(PACKAGES[name][2]):]
            self.commits[name] = made["commit"]
            for target in TARGETS:
                archive = dist / f"{name}-{self.versions[name]}-{target}.tar.gz"
                found = h.sha256_file(archive) if archive.is_file() else "no such file"
                need(f"files: {archive.name} is the one that the run tested", found == made["native"].get(target, {}).get("archive_sha256"), found)
        need("files: qpk and qsrv are from one commit", self.commits["qpk"] == self.commits["qsrv"], self.commits["qpk"])
        if args.qwen4_commit:
            self.commits["qwen4"] = args.qwen4_commit
            for archive in args.qwen4_archive:
                meta = json.loads(Path(f"{archive}.meta.json").read_text())
                found = h.sha256_file(archive)
                need(f"files: {archive.name} is the one that its receipt describes", (meta["name"], meta["sha256"]) == (archive.name, found), found)
            self.clone(Q4, args.qwen4_commit)
            self.versions["qwen4"] = field(self.source(Q4) / "quickpack.yaml", "version")
        if args.omlx_commit:
            self.commits["omlx"] = args.omlx_commit
            self.clone(OM, args.omlx_commit)
            self.versions["omlx"] = field(self.source(OM) / "packages/omlx/quickpack.yaml", "version")
        self.clone(QS, self.commits["qpk"])

    def source(self, slug):
        return self.work / "src" / slug.split("/")[1]

    def clone(self, slug, commit):
        bare = self.work / "repos" / (slug.split("/")[1] + ".git")
        self.run("git", "clone", "-q", "--bare", f"https://github.com/{slug}.git", bare)
        self.run("git", "clone", "-q", bare, self.source(slug))
        self.run("git", "checkout", "-q", "--detach", commit, cwd=self.source(slug))
        self.repos[slug] = str(bare)

    def read_github(self, slug):
        listed, page, rows = [], 0, h.RELEASES_PER_PAGE
        while rows == h.RELEASES_PER_PAGE:
            page += 1
            code, body = h.ask_github(f"https://api.github.com/repos/{slug}/releases?per_page={h.RELEASES_PER_PAGE}&page={page}")
            if code != 200:
                raise SystemExit(f"GitHub's list of releases of {slug}, page {page}: status {code}")
            got = json.loads(body)
            rows = len(got)
            listed += got
        if not listed:
            raise SystemExit(f"GitHub lists no releases of {slug}")
        for name, (repo, _, prefix) in PACKAGES.items():
            if repo != slug:
                continue
            found = {}
            for release in listed:
                m = re.fullmatch(re.escape(prefix) + r"(\d+\.\d+\.\d+)", release["tag_name"])
                if m and not release["draft"] and not release["prerelease"]:
                    found[m.group(1)] = release
            if self.args.replay and name in self.versions:
                for version in [v for v in found if number(v) >= number(self.versions[name])]:
                    listed.remove(found.pop(version))
            self.today[name] = max(found, key=number)
        self.public[slug] = listed

    def add(self, name, files, source, prebuilt, subdir=None):
        """One release as `qpk publish` makes it, with its signed tag. `prebuilt`: the receipts of the ready-built archives."""
        slug, package, prefix = PACKAGES[name]
        version, commit = self.versions[name], self.commits[name]
        tag, folder = f"{prefix}{version}", self.work / "releases" / f"{package}-{version}"
        folder.mkdir(parents=True)
        for file in files:
            shutil.copyfile(file, folder / file.name)
        assets = [{"name": source, "sha256": h.sha256_file(folder / source), "kind": "source"}]
        assets += [{**{k: v for k, v in one.items() if k not in ("schema", "toolchain")}, "kind": "prebuilt"} for one in prebuilt]
        layout = {"source_layout": "closure", "source_subdir": subdir} if subdir else {"source_layout": "package_root"}
        h.sign_release_dir(str(folder), str(self.key), {"schema": 1, "package": package, "version": version, "tag": tag, "commit": commit, "source_archive": source, **layout, "assets": assets})
        again = ["-f"] if self.args.replay else []
        self.run("git", "--git-dir", self.repos[slug], "-c", "gpg.format=ssh", "-c", f"user.signingkey={self.key}", "-c", "user.name=test", "-c", "user.email=test@example.invalid",
                 "tag", "-s", *again, "-m", tag, tag, commit)
        self.releases.setdefault(slug, []).append({"tag": tag, "commit": commit, "dir": str(folder)})
        say(f"candidate {tag}, commit {commit}")
        for file in sorted(folder.iterdir()):
            say(f"  {h.sha256_file(file)}  {file.name}")
        return folder

    def quicksilver(self):
        for name, dist in self.dist.items():
            _, package, _ = PACKAGES[name]
            if name == "qpk":
                archives = {target: dist / f"qpk-{self.versions[name]}-{target}.tar.gz" for target in TARGETS}
                receipts = [{"name": p.name, "sha256": h.sha256_file(p), "os": TARGETS[t][0], "arch": TARGETS[t][1]} for t, p in archives.items()]
            else:
                receipts = [json.loads(p.read_text()) for p in sorted(dist.glob("*.meta.json"))]
            files = [p for p in dist.iterdir() if not p.name.endswith(".meta.json")]
            source = f"{package}-{self.versions[name]}-source.tar.gz"
            if name == "qpk":
                self.qpk_release = self.add(name, files, source, receipts, f"packages/{package}")
            else:
                # The run makes no source archive of qsrv: `qpk publish` packs it.
                h.pack_package_source(str(self.source(QS)), package, str(self.work / f"{package}-source"), str(self.work / source))
                self.add(name, [*files, self.work / source], source, receipts)

    def qwen4(self):
        source = self.work / f"qwen4-{self.versions['qwen4']}-source.tar.gz"
        self.run("git", "archive", "--format=tar.gz", "-o", source, "HEAD", cwd=self.source(Q4))
        receipts = [json.loads(Path(f"{archive}.meta.json").read_text()) for archive in self.args.qwen4_archive]
        self.add("qwen4", [source, *self.args.qwen4_archive], source.name, receipts)

    def omlx(self):
        src, wheels = self.source(OM), self.args.mlx_wheels
        if wheels:
            # pip still checks the hashes that omlx pins.
            self.releases["local/wheels"] = [{"tag": "wheels", "commit": "", "dir": str(wheels)}]
            pins = src / "packages/omlx/qpk-requirements.txt"
            text, count = re.subn(r"https://github\.com/quicksilver-ai/quicksilver/releases/download/mlx-v[^/]+/", f"{self.url}/download/wheels/", pins.read_text())
            need("build: omlx pins three MLX wheels", count == 3, f"{count} addresses")
            pins.write_text(text)
            self.run("git", "-c", "user.name=test", "-c", "user.email=test@example.invalid", "commit", "-q", "--no-gpg-sign", "-am", "the wheels from this machine", cwd=src)
        source = self.work / f"omlx-{self.versions['omlx']}-source.tar.gz"
        self.run("bash", "scripts/package-qpk-source.sh", source, "HEAD", cwd=src)
        self.add("omlx", [source], source.name, [], "packages/omlx")

    def test_qpk(self):
        """A qpk of the commit of the run that trusts the release key and the key of this run."""
        src = self.source(QS)
        real = re.findall(r"(?m)^(ssh-ed25519 \S+)", (src / "packages/quickpack/release-keys.pub").read_text())
        need("build: one release key", len(real) == 1, f"{len(real)} keys; qpk takes two at most, and one is the key of this run")
        self.keys = "\n".join([real[0], h.public_key(str(self.key))])
        self.run(self.args.zig, "build", "qpk", "-Doptimize=ReleaseFast", "-Dprecompile-metal=false", f"-Dtest-release-key={self.keys}", "--prefix", self.work / "test-qpk", cwd=src)
        self.qpk = self.work / "test-qpk/bin/qpk"

    def make_installer(self):
        text, count = re.subn(r"(?m)^ssh-ed25519 \S+$", lambda m: self.keys, (self.qpk_release / "install-qpk.sh").read_text())
        need("build: the install script has one release key", count == 1, f"{count}")
        self.installer = self.work / "install-qpk-test-key.sh"
        self.installer.write_text(text)

    def version(self, name):
        """What a user gets after the release."""
        return self.versions.get(name, self.today[name])

    def before(self, env):
        """A user's environment before the release: the real GitHub, without the candidates if they are published already."""
        return {**env, "QPK_GITHUB_API_URL": self.today_url} if self.args.replay else env

    def after(self, env):
        """The same user after the release: qpk sees the candidates as the newest releases of GitHub."""
        git = {"GIT_CONFIG_COUNT": str(len(self.repos))}
        for i, (slug, bare) in enumerate(self.repos.items()):
            git[f"GIT_CONFIG_KEY_{i}"], git[f"GIT_CONFIG_VALUE_{i}"] = f"url.file://{bare}.insteadOf", f"https://github.com/{slug}.git"
        return {**env, **git, "QPK_GITHUB_API_URL": self.url}


class User:
    """An empty home folder. Each compiler on its PATH fails and leaves a mark."""

    def __init__(self, c, name):
        self.c, self.name, self.folder = c, name, c.work / name
        self.home, self.empty, self.mark, trap = self.folder / "home", self.folder / "empty", self.folder / "compiler-was-called", self.folder / "trap"
        for folder in (self.home, self.empty, trap):
            folder.mkdir(parents=True)
        for tool in ("zig", "cc", "gcc", "clang", "xcodebuild"):
            (trap / tool).write_text(f'#!/bin/sh\necho "{tool} $*" >> "{self.mark}"\nexit 99\n')
            (trap / tool).chmod(0o755)
        tokens = {name: os.environ[name] for name in ("GH_TOKEN", "GITHUB_TOKEN") if os.environ.get(name)}
        self.env = c.before({**user_env(self.home, f"{trap}:{SYSTEM_PATH}"), **tokens, "ZEROMLX_PYTHON": c.args.python})

    def sh(self, step, command, cwd=None, want=(), forbid=(), fails=False, **env):
        """Runs one command line in a new shell. Every text in `want` must be in its output and none of `forbid`. Returns (ok, output)."""
        step, limit, started = f"{self.name}: {step}", 2400, time.monotonic()
        log = self.c.work / "logs" / (re.sub(r"[^A-Za-z0-9]+", "-", step) + ".log")
        with log.open("w") as out:
            proc = subprocess.Popen(["/bin/zsh", "-c", command], cwd=cwd or self.empty, env={**self.env, **env}, stdin=subprocess.DEVNULL, stdout=out, stderr=subprocess.STDOUT, start_new_session=True)
            try:
                rc = proc.wait(limit)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait()
                rc = None
        text = log.read_text(errors="replace")
        missing, extra = [w for w in want if w not in text], [f for f in forbid if f in text]
        ok = rc is not None and (rc == 0) != fails and not missing and not extra
        end = f"exit {rc}" if rc is not None else f"stopped after {limit} s"
        record(step, ok, f"[{time.monotonic() - started:.0f} s] {end}" + (f", missing {missing}" if missing else "") + (f", has {extra}" if extra else ""))
        if not ok:
            say(f"$ {command}\n" + "\n".join("      | " + line[:300] for line in text.splitlines()[-25:]))
        return ok, text

    def no_compiler(self):
        record(f"{self.name}: no compiler was called", not self.mark.exists(), self.mark.read_text()[:300] if self.mark.exists() else "")


def new_user(c):
    u = User(c, "new")
    release, qpk = c.qpk_release, c.qpk
    u.sh("the install script refuses the key of this run", f"sh '{release}/install-qpk.sh' --release-dir '{release}'", want=["is not signed by a key of quicksilver-ai"], fails=True)
    u.sh("the install script", f"sh '{c.installer}' --release-dir '{release}'", want=[f"Installed qpk {c.version('qpk')}"])
    u.sh("a new shell finds qpk", "command -v qpk && qpk --version && quickdevice --version && quickdevice probe", want=[f"{u.home}/.local/bin/qpk", f"qpk {c.version('qpk')}"], forbid=["[test-key]"])
    u.sh("the same script again", f"sh '{c.installer}' --release-dir '{release}' && sh '{c.installer}' --recover")
    u.env = c.after(u.env)
    for name in ("qsrv", "qwen4", "omlx"):
        package = PACKAGES[name][1]
        u.sh(f"qpk install {name}", f"'{qpk}' install {name}", want=[] if name == "omlx" else [f"qpk: {package}: ready-built for "])
        found = declared_range(u.home, package)
        record(f"new: {name} has a range that takes {c.version(name)}", found is not None and allows(found, c.version(name)), str(found))
    u.sh("qpk list -g names the packages", f"'{qpk}' list -g", want=["] quickserve (", f"locked={c.version('qsrv')}@", f"locked={c.version('qwen4')}@", f"locked={c.version('omlx')}@"])
    u.sh("qpk verify -g", f"'{qpk}' verify -g")
    u.sh("qsrv --version", "command -v qsrv qslv && qsrv --version", want=[f"{u.home}/.local/bin/qsrv", f"qsrv {c.version('qsrv')}"])
    u.sh("qsrv finds qwen4 from an empty folder", "qsrv recipe show", want=["using your packages in ", "qwen4"])
    for variant in ("hint8", "oq4e"):
        u.sh(f"qsrv recipe show --variant {variant}", f"qsrv recipe show --variant {variant}", want=["@" + variant])
    u.sh("0mlx --version", "0mlx --version", want=[c.version("omlx")], PATH=SYSTEM_PATH)
    record("new: nothing was written into the current folder", not any(u.empty.iterdir()), " ".join(p.name for p in u.empty.iterdir()))
    project = u.folder / "qwen4-serve"
    project.mkdir()
    u.sh("qpk init and qpk install qwen4 in a project", f"'{qpk}' init && '{qpk}' install qwen4", project, want=["qpk: qwen4: ready-built for "])
    u.sh("that project verifies", f"'{qpk}' install --frozen && '{qpk}' verify", project)
    # The user's new project has no licence yet, and qpk licenses says so.
    _, text = u.sh("qpk licenses refuses a project without a licence", f"'{qpk}' licenses", project, want=["[project] qwen4-serve: spdx=MISSING"], fails=True)
    record("new: qpk licenses accepts qwen4", re.search(r"(?m)^\s*\[models\] qwen4 \(direct\): .* -> OK$", text))
    u.sh("qsrv recipe show in the project", "qsrv recipe show --variant hint8", project, want=["@hint8"], forbid=["using your packages in "])
    u.no_compiler()


def updating_user(c):
    u = User(c, "update")
    today, qpk = c.today, c.qpk
    say(f"public today: {today}")
    exact = f" -s -- --version {today['qpk']}" if c.args.replay else ""
    ok, _ = u.sh("today's qpk by the public script", f"curl -fsSL https://raw.githubusercontent.com/{QS}/main/scripts/install-qpk.sh | sh{exact}", want=[f"Installed qpk {today['qpk']}"])
    if not ok:
        return
    u.sh("today's qsrv", "qpk install qsrv && qsrv --version", want=[f"qsrv {today['qsrv']}"])
    u.sh("today's qwen4 for the user", f"qpk add -g github:{Q4}@^{today['qwen4']}", want=["qpk: qwen4: ready-built for "])
    u.sh("today's omlx", f"qpk add -g github:{OM}//packages/omlx@^{today['omlx']}")
    u.sh("today's 0mlx --version", "0mlx --version", want=[today["omlx"]], PATH=SYSTEM_PATH)
    project = u.folder / "qwen4-serve"
    project.mkdir()
    u.sh("a project with today's qwen4", f"qpk init && qpk add github:{Q4}@{today['qwen4']}", project)

    # The qpk of the release, and GitHub as it is today.
    u.sh("the install script over today's qpk", f"sh '{c.installer}' --release-dir '{c.qpk_release}' && qpk --version", want=[f"qpk {c.version('qpk')}"], forbid=["[test-key]"])
    u.sh("the new qpk accepts what today's qpk installed", "qpk list -g && qpk verify -g && qpk install -g", want=["] quickserve (", f"locked={today['qsrv']}@", f"locked={today['qwen4']}@", f"locked={today['omlx']}@"])
    u.sh("the new qpk takes today's lock with --frozen", "qpk install --frozen && qpk verify", project)

    u.env = c.after(u.env)
    _, updated = u.sh("qpk update -g", f"'{qpk}' update -g")
    _, again = u.sh("qpk install -g after it", f"'{qpk}' install -g")
    lock = u.home / ".quickpack/global/quickpack.lock"
    first, second = installed_hashes(updated), installed_hashes(again)
    for name in ("qsrv", "qwen4", "omlx"):
        _, package, prefix = PACKAGES[name]
        wanted = declared_range(u.home, package)
        reached = wanted is not None and allows(wanted, c.version(name))
        due = c.version(name) if reached else today[name]
        record(f"update: {name} is at {due}", locks(lock, prefix + due), f"range {wanted}")
        if not reached:
            say(f"NOTE the range {wanted} does not take {name} {c.version(name)}: the release notes must name the command that does")
        if due != today[name]:
            record(f"update: qpk update and qpk install give the same files of {name}", first.get(package) is not None and first.get(package) == second.get(package), f"{first.get(package)}, {second.get(package)}")
    u.sh("qpk verify -g", f"'{qpk}' verify -g")
    u.sh("the programs start", "qsrv --version && qsrv recipe show", want=[f"qsrv {c.version('qsrv')}", "qwen4"])
    u.sh("0mlx --version", "0mlx --version", want=[c.version("omlx")], PATH=SYSTEM_PATH)
    u.sh("an exact version in a project stays", f"'{qpk}' update && '{qpk}' install", project)
    record(f"update: the project still has qwen4 {today['qwen4']}", locks(project / "quickpack.lock", f"v{today['qwen4']}"))
    if "qwen4" in c.versions:
        u.sh("qpk add moves it", f"'{qpk}' add github:{Q4}@^{c.version('qwen4')} && '{qpk}' verify", project, want=["qpk: qwen4: ready-built for "])
        record(f"update: the project has qwen4 {c.version('qwen4')}", locks(project / "quickpack.lock", f"v{c.version('qwen4')}"))
    u.no_compiler()


def homebrew(c):
    u = User(c, "homebrew")
    brew, tap, version = u.folder / "brew", u.folder / "tap", c.version("qpk")
    u.env.update(PATH=f"{brew}/bin:{brew}/sbin:{u.home}/.local/bin:{SYSTEM_PATH}", TERM="dumb", HOMEBREW_NO_ANALYTICS="1")
    address = "https://github.com/quicksilver-ai/homebrew-tap"
    c.run("git", "clone", "-q", address, tap)
    if c.args.replay:
        for commit in c.run("git", "log", "--format=%H", "--", "Formula/qpk.rb", cwd=tap).split():
            if f'  version "{c.today["qpk"]}"\n' in c.run("git", "show", f"{commit}:Formula/qpk.rb", cwd=tap):
                c.run("git", "reset", "-q", "--hard", commit, cwd=tap)
                break
    ok, _ = u.sh("a Homebrew of its own", f"git clone -q https://github.com/Homebrew/brew '{brew}' && git config --global 'url.{tap}.insteadOf' {address} && brew update && brew --version", want=["Homebrew "])
    if not ok:
        return
    formula = tap / "Formula/qpk.rb"
    text = formula.read_text()
    old = re.search(r'(?m)^  version "([^"]+)"$', text).group(1)
    need(f"homebrew: the formula has an older version than {version}", number(old) < number(version), old)
    u.sh("install today's qpk", "brew install quicksilver-ai/tap/qpk && qpk --version", want=[f"qpk {old}"])
    archive = c.qpk_release / f"qpk-{version}-darwin-arm64.tar.gz"
    text, a = re.subn(r'(?m)^  version "[^"]+"$', f'  version "{version}"', text)
    text, b = re.subn(r'url "[^"]+darwin-arm64\.tar\.gz"\n(\s+)sha256 "[0-9a-f]{64}"', lambda m: f'url "{c.url}/download/qpk-v{version}/{archive.name}"\n{m.group(1)}sha256 "{h.sha256_file(archive)}"', text)
    need("homebrew: the formula takes the candidate", (a, b) == (1, 1), f"{a} version, {b} archive")
    formula.write_text(text)
    installed = brew / "Library/Taps/quicksilver-ai/homebrew-tap"
    u.sh("the tap has the new formula", f"git -C '{tap}' -c user.name=test -c user.email=test@example.invalid commit -q --no-gpg-sign -am candidate && git -C '{installed}' pull -q --ff-only")
    u.sh("brew upgrade qpk", "brew upgrade qpk && qpk --version && quickdevice --version", want=[f"qpk {version}"], forbid=["[test-key]"])
    u.sh("brew test qpk", "brew test quicksilver-ai/tap/qpk")
    u.sh("uninstall and a new install", "brew uninstall qpk && ! command -v qpk && brew install quicksilver-ai/tap/qpk && qpk --version", want=[f"qpk {version}"])
    u.sh("its qpk installs today's qwen4 by the plain name", "qpk install qwen4 && qpk list -g && qpk verify -g", want=[f"the newest release of qwen4 is {c.today['qwen4']}", "qpk: qwen4: ready-built for "])


def user_state():
    """What a faulty test could change of the real user: names and times two levels deep, and hashes of files."""
    home, state = Path.home(), {}
    names = [".quickpack", ".local/bin", ".config/qpk", ".config/fish/conf.d", ".cache/0mlx", "Library/Caches/Homebrew", ".zshenv", ".zprofile", ".zshrc", ".profile", ".bash_profile", ".bashrc", ".gitconfig"]
    for path in [home / name for name in names] + [Path("/opt/homebrew") / name for name in ("Cellar", "bin", "Library/Taps")]:
        if path.is_dir():
            for one in [path, *path.glob("*"), *path.glob("*/*")]:
                state[str(one)] = one.lstat().st_mtime_ns
        else:
            state[str(path)] = h.sha256_file(path) if path.is_file() else None
    return state


def find_python():
    for version in ("3.13", "3.12", "3.11"):
        found = shutil.which(f"python{version}", path=f"{os.environ['PATH']}:/opt/homebrew/bin")
        if found:
            return os.path.realpath(found)
    return None


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--work", type=Path, required=True, help="a new folder; it stays, for test-release-serve.py")
    parser.add_argument("--run", required=True, help="number of the run of release-qpk.yml")
    parser.add_argument("--run-files", type=Path, required=True, help="folder with prepared-quickpack/ and prepared-quickserve/ of that run")
    parser.add_argument("--qwen4-commit", help="commit of the qwen4 release")
    parser.add_argument("--qwen4-archive", type=Path, action="append", default=[], help="ready-built archive of that release, with its .meta.json beside it; repeatable")
    parser.add_argument("--omlx-commit", help="commit of the omlx release")
    parser.add_argument("--mlx-wheels", type=Path, help="folder with the MLX wheels that this omlx pins, if they are not published yet")
    parser.add_argument("--python", default=find_python(), help="Python 3.11 to 3.13 for omlx")
    parser.add_argument("--replay", action="store_true", help="the files are published already")
    args = parser.parse_args()
    if (platform.system(), platform.machine()) != ("Darwin", "arm64"):
        parser.error("needs an Apple silicon Mac")
    if bool(args.qwen4_commit) != bool(args.qwen4_archive):
        parser.error("--qwen4-commit and --qwen4-archive go together")
    if args.mlx_wheels and not args.omlx_commit:
        parser.error("--mlx-wheels needs --omlx-commit")
    for commit in filter(None, (args.qwen4_commit, args.omlx_commit)):
        if not re.fullmatch(r"[0-9a-f]{40}", commit):
            parser.error(f"'{commit}' is not a full commit")
    if not args.python:
        parser.error("found no Python 3.11 to 3.13; name one with --python")
    args.zig = shutil.which("zig")
    if not args.zig:
        parser.error("Zig must be on PATH")
    args.work, args.run_files = args.work.resolve(), args.run_files.resolve()
    args.qwen4_archive = [archive.resolve() for archive in args.qwen4_archive]
    args.mlx_wheels = args.mlx_wheels and args.mlx_wheels.resolve()
    args.work.mkdir(parents=True)
    for name in ("logs", "repos", "src"):
        (args.work / name).mkdir()

    before, made = user_state(), []
    if guarded("build", lambda: made.append(Candidates(args))):
        c = made[0]
        together(*(lambda name=name, work=work: guarded(name, lambda: work(c)) for name, work in (("new", new_user), ("update", updating_user), ("homebrew", homebrew))))
        ref = c.commits.get("qwen4", f"v{c.version('qwen4')}")
        (args.work / "tested.json").write_text(json.dumps({"qwen4_ref": ref, "versions": {name: c.version(name) for name in PACKAGES}}, indent=2) + "\n")
        left = requests_left()
        say(f"GitHub allows {left} more API requests this hour")
        if left == 0:
            say("NOTE GitHub refused requests, so a FAIL above can come from that. Run it again later, or set GH_TOKEN")
    after = user_state()
    changed = sorted(p for p in {*before, *after} if before.get(p) != after.get(p))
    record("the real user's packages, commands, shell files and Homebrew are as before", not changed, " ".join(changed[:10]))
    return finish("test-release-new-user")


if __name__ == "__main__":
    sys.exit(main())
