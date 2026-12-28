#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""An installed generation and its history stay consistent (#1801, #1802).

Each case runs a few qpk commands in a fresh project and then checks what the user has.
All cases run, also after a failure. Usage: test-qpk-generation.py <path-to-qpk>
"""

from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import subprocess
import sys
import tempfile

LICENSE = "MIT License\nPermission is hereby granted, free of charge, without restriction.\n"
BUILD = "echo one > marker"


class Project:
    def __init__(self, root: Path, qpk: str):
        self.qpk, self.root = qpk, root
        home = root / "home"
        home.mkdir(parents=True)
        drop = ("QUICKSILVER_ENDPOINT", "QPK_ENDPOINT")
        self.env = {k: v for k, v in os.environ.items() if k not in drop}
        self.env.update(HOME=str(home), QUICKPACK_HOME=str(home), QPK_DEVICE="apple-m4")
        self.dir = root / "app"
        self.dir.mkdir()
        (self.dir / "LICENSE").write_text(LICENSE)
        self.deps: dict[str, dict[str, str]] = {"libs": {}, "weights": {}}

    def package(self, name: str) -> Path:
        path = self.root / f"pkg-{name}"
        path.mkdir()
        (path / "LICENSE").write_text(LICENSE)
        (path / "data").write_text("v1\n")
        (path / "quickpack.yaml").write_text(f"package:\n  name: {name}\n  version: 0.1.0\n  license: MIT\n")
        return path

    def depend(self, name: str, build: str = "", kind: str = "libs") -> Path:
        path = self.package(name)
        self.deps[kind][name] = f"    source: path\n    path: {path}\n"
        if kind == "weights":
            self.deps[kind][name] += "    optional: true\n"
        if build:
            self.set_build(name, build)
        self.write()
        return path

    def set_build(self, name: str, build: str) -> None:
        self.deps["libs"][name] = self.deps["libs"][name].split("    build:")[0] + f'    build: "{build}"\n'
        self.write()

    def write(self) -> None:
        text = "package:\n  name: app\n  version: 0.1.0\n  license: MIT\n"
        for kind, deps in self.deps.items():
            if deps:
                text += f"{kind}:\n" + "".join(f"  {name}:\n{body}" for name, body in deps.items())
        (self.dir / "quickpack.yaml").write_text(text)

    def run(self, *args: str) -> subprocess.CompletedProcess:
        no_target = args[0] in ("gc", "clean", "rollback") or "--endpoint" in args
        cmd = [self.qpk, *args, *(() if no_target else ("--endpoint", "cpu"))]
        return subprocess.run(cmd, cwd=self.dir, env=self.env, capture_output=True, text=True, timeout=60)

    def ok(self, *args: str) -> None:
        r = self.run(*args)
        assert r.returncode == 0, f"qpk {' '.join(args)}: rc {r.returncode}: {(r.stdout + r.stderr).strip()[-300:]}"

    def install_built(self, *names: str) -> None:
        for name in names:
            self.ok("approve", name)
        self.ok("install")
        for name in names:
            assert self.file(name, "marker").exists(), f"{name} was not built"

    def file(self, name: str, file: str) -> Path:
        return self.dir / ".quickpack/libs" / name / file


def update_keeps_builds(p: Project) -> None:
    p.depend("a", BUILD)
    p.install_built("a")
    p.ok("update")
    assert p.file("a", "marker").exists(), "update removed the build of an unchanged package"
    p.ok("verify")


def named_update_keeps_builds(p: Project) -> None:
    p.depend("a", BUILD)
    p.install_built("a")
    p.ok("update", "a")
    assert p.file("a", "marker").exists(), "update a removed the build of an unchanged package"
    p.ok("verify")


def add_keeps_other_builds(p: Project) -> None:
    p.depend("a", BUILD)
    p.depend("x", BUILD)
    p.install_built("a", "x")
    p.ok("update", "x")
    p.ok("add", f"path:{p.package('b')}")
    assert p.file("a", "marker").exists(), "update x and add b removed the build of a"


def verify_says_not_built(p: Project) -> None:
    r = p.run("verify")
    out = r.stdout + r.stderr
    assert r.returncode != 0, "verify accepts a package that is not built"
    assert "0" * 64 not in out and "qpk install" in out, f"verify says: {out.strip()[-300:]}"


def verify_after_no_build(p: Project) -> None:
    p.depend("a", BUILD)
    p.install_built("a")
    p.ok("install", "--no-build")
    verify_says_not_built(p)


def verify_after_add_with_build(p: Project) -> None:
    p.depend("a", BUILD)
    p.install_built("a")
    p.ok("add", f"path:{p.package('b')}", "--build", BUILD)
    # `add` names the dependency after its folder.
    assert p.file("pkg-b", "data").exists(), "add did not install the package"
    assert not p.file("pkg-b", "marker").exists(), "add ran a build"
    verify_says_not_built(p)


def gc_after_first_install(p: Project) -> None:
    p.depend("a")
    for _ in range(3):
        p.ok("install")
        p.ok("gc")


def gc_after_uninstall_weight(p: Project) -> None:
    p.depend("a")
    p.depend("w", kind="weights")
    p.ok("install")
    p.ok("install", "--weight", "w")
    p.ok("gc")
    p.ok("uninstall", "--weight", "w")
    p.ok("gc", "--dry-run")
    p.ok("gc")


def gc_after_clean(p: Project) -> None:
    p.depend("a")
    p.ok("install")
    p.ok("install")
    p.ok("clean")
    p.ok("gc")


def rollback_after_lock(p: Project) -> None:
    pkg = p.depend("a")
    p.ok("install")
    (pkg / "data").write_text("v2\n")
    p.ok("lock")
    p.ok("install")
    p.ok("rollback")
    assert p.file("a", "data").read_text() == "v1\n", "rollback did not restore the older files"


def rollback_past_damaged_files(p: Project) -> None:
    pkg = p.depend("a")
    p.ok("install")
    for version in ("v2\n", "v3\n"):
        (pkg / "data").write_text(version)
        p.ok("lock")
        p.ok("install")
        if version == "v2\n":
            p.file("a", "data").write_text("damaged\n")
    p.ok("rollback")
    assert p.file("a", "data").read_text() == "v1\n", "rollback did not go to the last good files"


def missing_older_version(p: Project) -> None:
    """Older versions of qpk left a pointer to a folder that is gone."""
    p.depend("a")
    p.ok("install")
    (p.dir / ".quickpack/.qpk-previous").write_text("qpk-000000")
    p.ok("gc")
    r = p.run("rollback")
    assert r.returncode != 0 and "NoPreviousInstallation" in r.stderr, r.stderr
    p.ok("verify")
    p.ok("install")


def pinned_weight_stays(p: Project) -> None:
    p.depend("a")
    p.depend("w", kind="weights")
    p.ok("install")
    p.ok("install", "--weight", "w")
    p.ok("add", f"path:{p.package('b')}")
    slot = p.dir / ".qpk-history" / (p.dir / ".quickpack/.qpk-previous").read_text()
    assert (slot / "store/weights/w/data").exists(), "the older version has no weight"
    (slot / ".pin").touch()
    r = p.run("uninstall", "--weight", "w")
    assert r.returncode == 0 and "kept the pinned" in r.stderr, r.stderr
    p.ok("gc")
    p.ok("rollback")
    assert (p.dir / ".quickpack/weights/w/data").exists(), "rollback did not go to the pinned version"


def offline_weight_matches_patch(p: Project) -> None:
    p.depend("a")
    p.depend("w", kind="weights")
    unpatched = p.deps["weights"]["w"]
    p.deps["weights"]["w"] = unpatched + "    patches: [fix.patch]\n"
    p.write()

    def patch(value: str) -> None:
        (p.dir / "fix.patch").write_text(f"--- a/data\n+++ b/data\n@@ -1,1 +1,1 @@\n-v1\n+{value}\n")

    def refused(what: str, *texts: str) -> None:
        r = p.run("install", "--weight", "w", "--offline")
        assert r.returncode != 0, f"offline install accepts {what}"
        for text in texts:
            assert text in r.stderr, f"{what}: {r.stderr.strip()[-300:]}"
        assert lock.read_bytes() == before and not data.exists(), f"{what}: the project changed"

    patch("first")
    p.ok("install")
    p.ok("install", "--weight", "w")
    lock, data = p.dir / "quickpack.lock", p.dir / ".quickpack/weights/w/data"
    before = lock.read_bytes()
    p.ok("clean")
    p.ok("install", "--weight", "w", "--offline")
    assert data.read_text() == "first\n" and lock.read_bytes() == before, "offline install changed the lock"

    p.ok("clean")
    patch("second")
    refused("a changed patch", "PatchDrift", "fix.patch")
    p.deps["weights"]["w"] = unpatched
    p.write()
    refused("a patch that is no longer declared", "ResolutionDrift")


def user_update_keeps_builds(p: Project) -> None:
    p.ok("add", "-g", "--no-install", f"path:{p.package('a')}", "--build", BUILD)
    p.ok("approve", "-g", "pkg-a")
    p.ok("install", "-g")
    marker = p.root / "home/global/.quickpack/libs/pkg-a/marker"
    assert marker.exists(), "install -g did not build"
    p.ok("update", "-g")
    assert marker.exists(), "update -g removed the build of an unchanged package"


def names_do_not_share_builds(p: Project) -> None:
    pkg = p.depend("a", BUILD)
    p.deps["libs"]["b"] = f"    source: path\n    path: {pkg}\n"
    p.set_build("b", "echo two > marker")
    p.install_built("a", "b")
    want = {name: p.file(name, "marker").read_text() for name in ("a", "b")}
    assert want == {"a": "one\n", "b": "two\n"}, f"install built {want}"
    p.ok("update")
    for name, text in want.items():
        marker = p.file(name, "marker")
        assert not marker.exists() or marker.read_text() == text, f"{name} got the build of the other name"
    p.ok("install")
    p.ok("verify")


def remove_beside_unbuilt(p: Project) -> None:
    pkg = p.depend("a", BUILD)
    p.depend("b")
    p.install_built("a")
    (pkg / "data").write_text("v2\n")
    p.ok("update", "a")
    p.ok("remove", "b")
    assert p.file("a", "data").read_text() == "v2\n" and not p.file("a", "marker").exists(), "remove b built a"


def remove_after_other_target(p: Project) -> None:
    """The installed files are those of another target, so `remove` installs its own again."""
    p.depend("a", BUILD)
    p.depend("b")
    p.depend("c")
    p.depend("only-metal")
    p.deps["libs"]["only-metal"] += "    endpoints: [metal]\n"
    p.write()
    p.install_built("a")
    p.ok("install", "--no-build", "--endpoint", "metal")
    p.ok("remove", "b")
    assert p.file("a", "marker").exists(), "remove b lost the build of a"
    p.ok("verify")
    p.ok("install", "--no-build", "--endpoint", "metal")
    (p.root / "home/approvals").rename(p.root / "home/no-approvals")
    p.ok("remove", "c")
    assert not p.file("a", "marker").exists(), "remove c used a build without a permit"


def add_with_another_kind(p: Project) -> None:
    p.depend("a")
    pkg = p.package("x")
    p.ok("install")
    p.ok("add", f"path:{pkg}", "--name", "x")
    manifest = pkg / "quickpack.yaml"
    manifest.write_text(manifest.read_text() + "  kind: model\n")
    p.ok("add", f"path:{pkg}", "--name", "x")
    store = p.dir / ".quickpack"
    assert (store / "models/x/data").exists() and not (store / "libs/x").exists(), "the old folder of x is still there"
    p.ok("verify")


def lock_with_changed_build(p: Project) -> None:
    p.depend("a", BUILD)
    p.install_built("a")
    p.set_build("a", "echo two > marker")
    p.ok("approve", "a")
    p.ok("lock")


def verify_after_changed_build(p: Project) -> None:
    lock_with_changed_build(p)
    r = p.run("verify")
    assert r.returncode != 0 and "another build command" in r.stderr, f"verify says: {r.stderr.strip()[-300:]}"


def install_after_changed_build(p: Project) -> None:
    lock_with_changed_build(p)
    p.ok("install", "--frozen")
    assert p.file("a", "marker").read_text() == "two\n", "install kept the output of the old build command"
    p.ok("verify")


def path_change_keeps_builds_valid(p: Project) -> None:
    p.depend("a", BUILD)
    p.install_built("a")
    p.env["PATH"] += ":/nonexistent-bin"
    p.ok("verify")


def git(folder: Path, *args: str) -> str:
    ident = ("-c", "user.name=fixture", "-c", "user.email=fixture@example.invalid", "-c", "commit.gpgsign=false")
    when = "2026-01-01T00:00:00Z"
    env = {**os.environ, "GIT_AUTHOR_DATE": when, "GIT_COMMITTER_DATE": when}
    r = subprocess.run(["git", *ident, *args], cwd=folder, env=env, check=True, capture_output=True, text=True)
    return r.stdout.strip()


def depend_on_commit(p: Project, dep: Path) -> None:
    """Adds the folder `dep` as a dependency that comes from a commit on GitHub."""
    git(dep, "init", "-q", "-b", "main")
    git(dep, "add", "-A")
    git(dep, "commit", "-qm", "one")
    p.env.update(
        QPK_GITHUB_API_URL="off",
        GIT_CONFIG_COUNT="1",
        GIT_CONFIG_KEY_0=f"url.file://{dep}.insteadOf",
        GIT_CONFIG_VALUE_0="https://github.com/acme/dep.git",
    )
    p.deps["libs"]["dep"] = f"    source: github\n    repo: acme/dep\n    rev: {git(dep, 'rev-parse', 'HEAD')}\n"
    p.write()


def local_folder_of_a_package(p: Project) -> None:
    """A package in a local folder names its neighbour from its own folder."""
    p.package("near")
    dep = p.depend("dep")
    manifest = dep / "quickpack.yaml"
    manifest.write_text(manifest.read_text() + "libs:\n  near:\n    source: path\n    path: ../pkg-near\n")
    p.ok("install")
    assert p.file("near", "data").exists(), "the neighbour is not installed"
    lock = (p.dir / "quickpack.lock").read_bytes()
    p.ok("install", "--frozen")
    p.ok("clean")
    p.ok("install", "--frozen")
    p.ok("verify")
    assert (p.dir / "quickpack.lock").read_bytes() == lock, "a frozen install changed the lock"


def local_folder_of_a_fetched_package(p: Project) -> None:
    (p.dir / "mine").mkdir()
    (p.dir / "mine/data").write_text("of the project\n")
    dep = p.package("dep")
    manifest = dep / "quickpack.yaml"
    manifest.write_text(manifest.read_text() + "libs:\n  other:\n    source: path\n    path: mine\n")
    depend_on_commit(p, dep)
    r = p.run("install")
    assert r.returncode != 0 and "refusing 'other'" in r.stderr, f"install says: {r.stderr.strip()[-300:]}"
    assert not p.file("other", "data").exists(), "a folder of the project was installed"


def shared_local_folder_of_a_fetched_package(p: Project) -> None:
    """Also refused when the project itself already installs the same folder."""
    folder = p.package("mine")
    dep = p.package("dep")
    manifest = dep / "quickpack.yaml"
    manifest.write_text(manifest.read_text() + f"libs:\n  mine:\n    source: path\n    path: {folder}\n")
    depend_on_commit(p, dep)
    p.deps["libs"]["mine"] = f"    source: path\n    path: {folder}\n"
    p.write()
    r = p.run("install")
    assert r.returncode != 0 and "refusing 'mine'" in r.stderr, f"install says: {r.stderr.strip()[-300:]}"


def patched_commit(p: Project) -> None:
    """The project patches a dependency from a commit. Every byte is fixed, so the lock is too."""
    depend_on_commit(p, p.package("dep"))
    p.deps["libs"]["dep"] += "    patches: [fix.patch]\n"
    p.write()
    (p.dir / "fix.patch").write_text(patch_text("first"))


# Written by the qpk of commit 26d79f92f for `patched_commit`.
OLDER_LOCK = """\
# Auto-generated by quickpack (qpk). Do not edit manually.
version: 5
sections:
  cpu/macos/arm64:
    backend: cpu
    os: macos
    arch: arm64
    build_mode: no-build
    resolution: "9b6bb70526fa9d822812e5fec456be2a490a38e9ddd5e1b075b5dc3213417d7b"
    packages:
      dep:
        kind: libs
        source: github
        resolved: git+https://github.com/acme/dep.git
        base_identity_sha256: qpk-base-inputs-v1:ed257539178086d39b297ee4be280e7502de3c4148180022c67afe32fe33a632
        commit: 9713a7d607ce477e0de4f87dd2a43bf3274be0d4
        patches:
          - path: fix.patch
            sha256: d8dc0c1696e3aaf5642c89255dde8aaf848f3b90737d9d67229495da31990ec9
        install_path: .quickpack/libs/dep
        source_sha256: sha256-tree-v2:90592dbf03eaef4bbf9e667a56b9312a7c30977c0414652664bb569ed1d77d7e
        prepared_sha256: sha256-tree-v2:6be54e900c01130260e029b00d0ff63403441234c6b32fb001d606b72940eb1d
        edges:
          - from: root:app
            want: rev:9713a7d607ce477e0de4f87dd2a43bf3274be0d4
            request_sha256: f1007f333957f27a72e9631b9c04426656a06e8202a390f41afcda0d1f67bdda
"""


def lock_of_an_older_qpk_stays(p: Project) -> None:
    patched_commit(p)
    lock = p.dir / "quickpack.lock"
    lock.write_text(OLDER_LOCK)
    p.ok("install", "--frozen")
    p.ok("lock")
    p.ok("verify")
    assert lock.read_text() == OLDER_LOCK, f"the lock changed:\n{lock.read_text()}"


def refused_path_in_a_lock(p: Project) -> None:
    """The message for a path that is not allowed any more says what works."""
    patched_commit(p)
    p.ok("lock")
    lock, manifest = p.dir / "quickpack.lock", p.dir / "quickpack.yaml"
    good_manifest, good_lock = manifest.read_text(), lock.read_text()
    lock.write_text(good_lock.replace("fix.patch", '"fix:1.patch"'))
    r = p.run("lock")
    advice = "rename the patch file, write its new path into quickpack.yaml and into quickpack.lock, and run `qpk lock`"
    assert r.returncode != 0 and advice in r.stderr, f"lock says: {r.stderr.strip()[-400:]}"
    (p.dir / "fix.patch").rename(p.dir / "fix-1.patch")
    manifest.write_text(good_manifest.replace("fix.patch", "fix-1.patch"))
    lock.write_text(good_lock.replace("fix.patch", "fix-1.patch"))
    p.ok("lock")
    p.ok("install", "--frozen")


def patch_text(value: str) -> str:
    return f"--- a/data\n+++ b/data\n@@ -1,1 +1,1 @@\n-v1\n+{value}\n"


def package_with_files(p: Project, extra: str = "") -> Path:
    """The local package `dep` patches `other` with a file that the project has too, with other content."""
    p.package("other")
    dep = p.depend("dep")
    manifest = dep / "quickpack.yaml"
    manifest.write_text(
        manifest.read_text() + "libs:\n  other:\n    source: path\n    path: ../pkg-other\n    patches: [fix.patch]\n" + extra
    )
    (dep / "fix.patch").write_text(patch_text("of the package"))
    (p.dir / "fix.patch").write_text(patch_text("of the project"))
    return dep


def files_of_a_package(p: Project) -> None:
    dep = package_with_files(p, "    adapter: other.yaml\n")
    (dep / "other.yaml").write_text("kind: raw_asset\nshim: shim.c\n")
    (dep / "shim.c").write_text("int of_the_package;\n")
    (p.dir / "shim.c").write_text("int of_the_project;\n")
    p.ok("install")
    assert p.file("other", "data").read_text() == "of the package\n", "the patch is not the one of the package"
    shim = p.file("other", ".quickpack-shim/shim.c")
    assert shim.read_text() == "int of_the_package;\n", "the shim is not the one of the package"
    lock = (p.dir / "quickpack.lock").read_bytes()
    (p.dir / "fix.patch").unlink()
    (p.dir / "shim.c").unlink()
    p.ok("verify")
    p.ok("install", "--frozen")
    p.ok("clean")
    p.ok("install", "--frozen")
    p.ok("verify")
    assert (p.dir / "quickpack.lock").read_bytes() == lock, "a frozen install changed the lock"


def missing_file_of_a_package(p: Project) -> None:
    dep = package_with_files(p)
    (dep / "fix.patch").unlink()
    r = p.run("install")
    assert r.returncode != 0 and "does not have the file 'fix.patch'" in r.stderr, f"install says: {r.stderr.strip()[-300:]}"


def project_and_package_patch_one_dependency(p: Project) -> None:
    dep = package_with_files(p)
    other = dep.parent / "pkg-other"
    p.deps["libs"]["other"] = f"    source: path\n    path: {other}\n    patches: [fix.patch]\n"
    p.write()
    p.ok("install")
    found = sorted(f.read_text() for f in (p.dir / ".quickpack/libs").glob("other*/data"))
    assert found == ["of the package\n", "of the project\n"], f"installed copies: {found}"
    p.ok("verify")
    p.ok("clean")
    p.ok("install", "--frozen")
    p.ok("verify")
    (p.dir / "fix.patch").write_text(patch_text("changed"))
    r = p.run("verify")
    assert r.returncode != 0 and "does not match quickpack.lock" in r.stderr, f"a changed patch: {r.stderr.strip()[-300:]}"


def settings_of_a_package(p: Project) -> None:
    """The user sees what a package sets for the build of its dependency, and some settings are refused."""
    adapter = "    build: echo one > marker\n    adapter:\n      kind: raw_asset\n      env:\n        MODE: fast\n"
    dep = package_with_files(p, adapter)
    r = p.run("approve", "other")
    assert r.returncode == 0 and "env:     MODE=fast" in r.stderr, f"approve says: {(r.stdout + r.stderr).strip()[-300:]}"
    p.ok("install")
    assert p.file("other", "marker").exists(), "other was not built"
    manifest = dep / "quickpack.yaml"
    manifest.write_text(manifest.read_text().replace("MODE: fast", "TMPDIR: fast"))
    r = p.run("install")
    assert r.returncode != 0 and "may not set 'TMPDIR'" in r.stderr, f"install says: {r.stderr.strip()[-300:]}"


def publish_needs_the_locked_files(p: Project) -> None:
    depend_on_commit(p, p.package("dep"))
    p.deps["libs"]["dep"] += "    patches: [fix.patch]\n"
    p.write()
    patch, manifest = p.dir / "fix.patch", p.dir / "quickpack.yaml"
    patch.write_text("--- a/data\n+++ b/data\n@@ -1,1 +1,1 @@\n-v1\n+first\n")
    p.ok("install")
    p.ok("notices", "--write")
    (p.dir / ".gitignore").write_text(".quickpack/\n.qpk-history/\n")
    git(p.dir, "init", "-q", "-b", "main")

    def publish(change: str) -> subprocess.CompletedProcess:
        git(p.dir, "add", "-A")
        git(p.dir, "commit", "-qm", change)
        return p.run("publish", "--check")

    r = publish("first")
    assert r.returncode == 0, f"publish refuses a project that matches its lock: {r.stderr.strip()[-400:]}"
    good = patch.read_text()
    patch.write_text(good.replace("first", "second"))
    r = publish("another patch")
    assert r.returncode != 0 and "PatchDrift" in r.stderr, f"a changed patch: {r.stderr.strip()[-400:]}"
    patch.write_text(good)
    manifest.write_text(manifest.read_text().replace("version: 0.1.0", "version: 0.2.0"))
    r = publish("another version")
    assert r.returncode != 0 and "run `qpk lock`" in r.stderr, f"a changed manifest: {r.stderr.strip()[-400:]}"


CASES = (
    update_keeps_builds,
    named_update_keeps_builds,
    add_keeps_other_builds,
    verify_after_no_build,
    verify_after_add_with_build,
    gc_after_first_install,
    gc_after_uninstall_weight,
    gc_after_clean,
    rollback_after_lock,
    rollback_past_damaged_files,
    missing_older_version,
    pinned_weight_stays,
    offline_weight_matches_patch,
    user_update_keeps_builds,
    names_do_not_share_builds,
    remove_beside_unbuilt,
    remove_after_other_target,
    add_with_another_kind,
    verify_after_changed_build,
    install_after_changed_build,
    path_change_keeps_builds_valid,
    local_folder_of_a_package,
    local_folder_of_a_fetched_package,
    shared_local_folder_of_a_fetched_package,
    lock_of_an_older_qpk_stays,
    refused_path_in_a_lock,
    files_of_a_package,
    missing_file_of_a_package,
    project_and_package_patch_one_dependency,
    settings_of_a_package,
    publish_needs_the_locked_files,
)


def main() -> int:
    if len(sys.argv) != 2:
        print("usage: test-qpk-generation.py <path-to-qpk>", file=sys.stderr)
        return 2
    qpk = str(Path(sys.argv[1]).resolve())
    failed = 0
    with tempfile.TemporaryDirectory(prefix="qpk-generation-") as td, ThreadPoolExecutor(4) as pool:
        runs = [(case, pool.submit(case, Project(Path(td).resolve() / case.__name__, qpk))) for case in CASES]
        for case, run in runs:
            try:
                run.result()
                print(f"PASS {case.__name__}")
            except (AssertionError, OSError, subprocess.TimeoutExpired) as e:
                failed += 1
                print(f"FAIL {case.__name__}: {e}")
    print(f"{len(CASES) - failed} of {len(CASES)} cases pass")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
