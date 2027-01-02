#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""An installed generation and its history stay consistent (#1801, #1802).

Each case runs a few qpk commands in a fresh project and then checks what the user has.
All cases run, also after a failure. Usage: test-qpk-generation.py <path-to-qpk>
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import platform
import re
import shutil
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
        no_target = args[0] in ("gc", "clean", "rollback", "patch") or "--endpoint" in args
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


def update_names_running_programs(p: Project) -> None:
    """#2386. The shell stands for a server that was started from a package, as 0MLX is: only its command
    line names the folder."""
    for name in ("a", "b"):
        p.depend(name)

    def said(*command: str) -> str:
        r = p.run(*command)
        assert r.returncode == 0, f"{command}: {messages(r)}"
        assert "secret" not in r.stdout + r.stderr, "the output has a command line"
        return r.stderr

    text = said("install")
    assert "could not check" not in text, f"nothing was installed before: {text}"

    def start(*args: str, cwd: Path) -> subprocess.Popen:
        program = subprocess.Popen(["/bin/sh", "-c", "echo ready; read line", "secret", *args], cwd=cwd,
                                   stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
        assert program.stdout.readline() == "ready\n"
        return program

    folder = p.dir / ".quickpack/libs/a"
    runs = [start(str(folder), cwd=p.root)]
    try:
        (p.root / "pkg-b/data").write_text("v2\n")
        text = said("update")
        assert "still runs" not in text, f"a did not change: {text}"
        # This one works in the folder, so it keeps the old files. It starts here because each update
        # moves the folder of every package, and a program inside goes with it.
        runs.append(start(cwd=folder))
        named, inside = (f"(process {program.pid}) still runs a" for program in runs)
        (p.root / "pkg-a/data").write_text("v2\n")
        text = said("update")
        assert named in text and "mix files" in text, text
        assert inside in text and "use the new version" in text, text
        text = said("rollback")
        assert named in text, text
        said("install")
        for version in ("v3\n", "v4\n"):
            (p.root / "pkg-a/data").write_text(version)
            said("update")
        text = said("clean")
        assert named in text and "removed now" in text, text
        runs[0].kill()
        runs[0].wait()
        text = said("install")
        assert "still runs" not in text, text
    finally:
        for program in runs:
            program.kill()
            program.communicate()


def gc_keeps_a_version_in_use(p: Project) -> None:
    """#2386. A program that works in a folder of the installed store keeps that version after updates."""
    p.depend("a")
    p.ok("install")
    program = subprocess.Popen(["/bin/sh", "-c", "echo ready; read line; cat data"], cwd=p.file("a", "data").parent,
                               stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
    try:
        assert program.stdout.readline() == "ready\n"
        (p.root / "pkg-a/data").write_text("v2\n")
        p.ok("update")
        # Without the chain of `rollback`, nothing else keeps the older version.
        (p.dir / ".quickpack/.qpk-previous").unlink()
        r = p.run("gc")
        assert r.returncode == 0 and f"(process {program.pid}) still uses it" in r.stderr, messages(r)
        out, _ = program.communicate("go on\n", timeout=30)
        assert out == "v1\n", f"the program reads {out!r}"
    finally:
        program.kill()
        program.communicate()
    r = p.run("gc")
    assert "removed .qpk-history/" in r.stdout + r.stderr, f"gc keeps a version that nobody uses: {messages(r)}"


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


def previous_slot(p: Project, store: Path | None = None) -> Path:
    """The folder that the pointer of `store`, or of the installed store, names."""
    return p.dir / ".qpk-history" / ((store or p.dir / ".quickpack") / ".qpk-previous").read_text()


def rollback_past_a_version_of_an_older_qpk(p: Project) -> None:
    pkg = p.depend("a")
    p.ok("install")
    (pkg / "data").write_text("v2\n")
    p.ok("update")
    (p.dir / ".quickpack/.qpk-lock").write_text("version: 4\nsections: {}\n")
    (pkg / "data").write_text("v3\n")
    r = p.run("update")
    assert r.returncode == 0 and "an older qpk wrote its lock" in r.stderr, r.stderr
    r = p.run("gc")
    assert r.returncode == 0 and r.stderr.count("qpk gc: kept") == 1, r.stderr
    p.ok("rollback")
    assert p.file("a", "data").read_text() == "v1\n", "rollback did not go to the last version that fits"


def rollback_names_a_changed_version(p: Project) -> None:
    pkg = p.depend("a")
    p.ok("install")
    (pkg / "data").write_text("v2\n")
    p.ok("update")
    slot = previous_slot(p)
    (slot / "store/.DS_Store").write_text("x")
    r = p.run("rollback")
    assert r.returncode != 0 and "error: PreviousDamaged" in r.stderr, r.stderr
    assert f"{slot.name}: its files changed" in r.stderr and "qpk lock" not in r.stderr, r.stderr
    assert p.file("a", "data").read_text() == "v2\n", "a refused rollback changed the installed files"


def uninstall_weight_points_to_a_version_that_fits(p: Project) -> None:
    pkg = p.depend("a")
    p.depend("w", kind="weights")
    p.ok("install")
    (pkg / "data").write_text("v2\n")
    p.ok("update")
    changed = p.dir / ".quickpack/.qpk-lock"
    second = changed.read_bytes()
    p.ok("install", "--weight", "w")
    slot = previous_slot(p)
    assert (slot / "store/.qpk-lock").read_bytes() == second, "the pointer does not name the second version"
    (slot / "store/.DS_Store").write_text("x")
    p.ok("uninstall", "--weight", "w")
    p.ok("rollback")
    assert p.file("a", "data").read_text() == "v1\n", "rollback did not go to the last version that fits"


def uninstall_weight_with_a_broken_pointer(p: Project) -> None:
    p.depend("a")
    p.depend("w", kind="weights")
    p.ok("install")
    p.ok("install", "--weight", "w")
    p.ok("add", f"path:{p.package('b')}")
    (previous_slot(p) / "store/.qpk-previous").write_text("../outside")
    p.ok("uninstall", "--weight", "w")
    assert not list(p.dir.glob(".qpk-history/*/store/weights/w")), "an older version with the weight is still there"
    r = p.run("rollback")
    assert r.returncode != 0 and "NoPreviousInstallation" in r.stderr, r.stderr


def frozen_install_renews_the_lock_in_the_store(p: Project) -> None:
    pkg = p.depend("a")
    p.ok("install")
    (pkg / "data").write_text("v2\n")
    p.ok("update")
    lock, copy = p.dir / "quickpack.lock", p.dir / ".quickpack/.qpk-lock"
    before, inode = lock.read_bytes(), lock.stat().st_ino

    def slots() -> list[str]:
        return sorted(s.name for s in p.dir.glob(".qpk-history/*") if s.is_dir())

    older = slots()
    for option in ("--frozen", "--offline"):
        copy.write_text("version: 4\nsections: {}\n")
        p.ok("install", option)
        assert copy.read_bytes() == before, f"{option} left an old lock in .quickpack"
        assert slots() == older, f"{option} kept a second copy of the same files: {older} -> {slots()}"
        assert (lock.read_bytes(), lock.stat().st_ino) == (before, inode), f"{option} wrote quickpack.lock"
        installed = (p.dir / ".quickpack").stat().st_ino
        p.ok("install", option)
        assert (p.dir / ".quickpack").stat().st_ino == installed, f"{option} published a store that was good"
        p.ok("verify")
    p.ok("rollback")
    assert p.file("a", "data").read_text() == "v1\n", "the way back is gone"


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


def second_uninstall_frees_the_weight(p: Project) -> None:
    """`--keep-cache` keeps the older version with the weight, as a kill right after the commit does."""
    p.depend("a")
    p.depend("w", kind="weights")
    p.ok("install")
    p.ok("install", "--weight", "w")
    p.ok("uninstall", "--weight", "w", "--keep-cache")
    older = p.dir / ".qpk-history" / (p.dir / ".quickpack/.qpk-previous").read_text()
    data = older / "store/weights/w/data"
    p.ok("gc")
    assert data.exists(), "--keep-cache did not keep the older version"
    r = p.run("uninstall", "--weight", "w", "--keep-cache")
    assert r.returncode != 0 and data.exists(), "a second --keep-cache removed the older version"

    p.ok("uninstall", "--weight", "w")
    assert not older.exists(), "the older version with the weight is still there"
    p.ok("verify")
    p.ok("rollback")
    assert not (p.dir / ".quickpack/weights/w").exists(), "rollback went to a version with the weight"
    p.ok("verify")
    r = p.run("uninstall", "--weight", "w")
    assert r.returncode != 0 and "is not installed" in r.stderr, r.stderr


def printed_command_clears_the_shared_store(p: Project) -> None:
    """The older version is gone, but the shared store cannot be cleared: the lock of the user's packages is damaged."""
    p.depend("a")
    p.depend("w", kind="weights")
    p.ok("install")
    p.ok("install", "--weight", "w")
    home = Path(p.env["QUICKPACK_HOME"])

    def stored() -> list[Path]:
        return [f for f in home.glob("store/src/*/tree/quickpack.yaml") if "name: w\n" in f.read_text()]

    assert stored(), "the shared store does not hold the weight"
    user_lock = home / "global/quickpack.lock"
    user_lock.parent.mkdir(exist_ok=True)
    user_lock.write_text("damaged\n")
    r = p.run("uninstall", "--weight", "w")
    user_lock.unlink()
    assert r.returncode == 0 and "to repair, run: " in r.stderr, r.stderr
    assert not list(p.dir.glob(".qpk-history/*/store/weights/w")), "the older version with the weight is still there"
    assert stored(), "the shared store was cleared, so this case tests nothing"

    command = r.stderr.split("to repair, run: ")[1].splitlines()[0]
    env = {**p.env, "PATH": f"{Path(p.qpk).parent}:{p.env['PATH']}"}
    r = subprocess.run(["sh", "-c", command], cwd=p.dir, env=env, capture_output=True, text=True, timeout=60)
    assert r.returncode == 0 and not stored(), f"{command}: rc {r.returncode}: {r.stderr.strip()[-300:]}"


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


def set_zig(p: Project, text: str) -> None:
    zig = p.root / "bin/zig"
    zig.write_text(f"#!/bin/sh\n# {text}\necho 0.0.0\n")
    zig.chmod(0o755)


def set_xcode(p: Project, build: str) -> None:
    plist = p.root / "X.app/Contents/version.plist"
    plist.write_text(f"<dict>\n\t<key>ProductBuildVersion</key>\n\t<string>{build}</string>\n</dict>\n")


def set_git(p: Project, password: str, host: str) -> None:
    p.env.update({
        "GIT_CONFIG_COUNT": "2",
        "GIT_CONFIG_KEY_0": f"url.https://me:{password}@{host}/?token={password}.insteadOf",
        "GIT_CONFIG_VALUE_0": "https://unused.invalid/",
        "GIT_CONFIG_KEY_1": "http.extraHeader",
        "GIT_CONFIG_VALUE_1": f"Authorization: {password}",
    })


def built_with_known_tools(p: Project) -> None:
    (p.root / "bin").mkdir()
    (p.root / "X.app/Contents/Developer").mkdir(parents=True)
    p.env["PATH"] = f"{p.root}/bin:/usr/bin:/bin"
    p.env["DEVELOPER_DIR"] = str(p.root / "X.app/Contents/Developer")
    set_zig(p, "one")
    set_xcode(p, "17A1")
    set_git(p, "SECRET1", "one.invalid")
    p.depend("a", BUILD)
    p.install_built("a")
    expect_note(p, None)


def expect_note(p: Project, note: "str | None") -> None:
    """The installed files stay valid. `verify` and an offline install say what changed."""
    for args in (("verify",), ("install", "--offline")):
        r = p.run(*args)
        said = (r.stdout + r.stderr).strip()
        assert r.returncode == 0, f"{' '.join(args)}: rc {r.returncode}: {said[-300:]}"
        assert "SECRET" not in said, f"{' '.join(args)} shows a password"
        if note is None:
            assert "note: 'a'" not in said, f"{' '.join(args)} says: {said[-300:]}"
        else:
            assert note in said and "qpk install" in said, f"{' '.join(args)} says: {said[-300:]}"
    assert "SECRET" not in (p.dir / ".quickpack/.qpk-receipt").read_text(), "the receipt holds a password"


def expect_new_build(p: Project, note: str) -> None:
    expect_note(p, note)
    for args in (("install",), ("install", "--frozen")):
        r = p.run(*args)
        assert r.returncode != 0 and "unapproved build" in r.stderr, f"{' '.join(args)} asks nothing: {r.stderr.strip()[-300:]}"
    p.ok("approve", "a")
    p.ok("install", "--frozen")
    expect_note(p, None)


def another_zig_builds_again(p: Project) -> None:
    built_with_known_tools(p)
    set_zig(p, "two")
    expect_new_build(p, "another Zig (then: ")


def another_xcode_builds_again(p: Project) -> None:
    built_with_known_tools(p)
    if sys.platform != "darwin":
        return
    set_xcode(p, "17B2")
    expect_new_build(p, f"another Xcode (then: 17A1 {p.env['DEVELOPER_DIR']}, now: 17B2 ")


def another_xcode_folder_builds_again(p: Project) -> None:
    built_with_known_tools(p)
    if sys.platform != "darwin":
        return
    (p.root / "X.app").rename(p.root / "Y.app")
    p.env["DEVELOPER_DIR"] = str(p.root / "Y.app/Contents/Developer")
    expect_new_build(p, f"now: 17A1 {p.env['DEVELOPER_DIR']})")


def another_git_setting_builds_again(p: Project) -> None:
    built_with_known_tools(p)
    set_git(p, "SECRET2", "one.invalid")
    expect_note(p, None)
    p.ok("install", "--frozen")
    set_git(p, "SECRET2", "two.invalid")
    expect_new_build(p, "another setting 'git url.https://two.invalid/.insteadof'")


def without_tools(p: Project) -> None:
    built_with_known_tools(p)
    (p.root / "bin/zig").unlink()
    (p.root / "X.app").rename(p.root / "gone")


def missing_tools_keep_the_build(p: Project) -> None:
    without_tools(p)
    expect_note(p, None)
    p.ok("install", "--frozen")
    p.ok("install")
    assert p.file("a", "marker").exists(), "an install without the tools lost the build"
    expect_note(p, None)


def remove_without_the_tools(p: Project) -> None:
    without_tools(p)
    p.depend("c")
    p.ok("install")
    p.ok("remove", "c")
    assert p.file("a", "marker").exists() and not p.file("c", "data").exists(), "remove c kept c or lost the build of a"
    expect_note(p, None)


def lock_beside_a_damaged_receipt(p: Project) -> None:
    p.depend("a", BUILD)
    p.install_built("a")
    receipt = p.dir / ".quickpack/.qpk-receipt"
    receipt.chmod(0o644)
    receipt.write_text("format: 99\n")
    p.ok("lock")


def new_build_without_the_xcode(p: Project) -> None:
    """A new package must not be built under the key of an Xcode that is gone."""
    without_tools(p)
    if sys.platform != "darwin":
        return
    p.depend("b", BUILD)
    p.ok("approve", "b")
    r = p.run("install")
    assert r.returncode != 0 and "Xcode" in r.stderr and "17A1" in r.stderr, f"install says: {r.stderr.strip()[-300:]}"
    assert p.file("a", "marker").exists() and not p.file("b", "marker").exists(), "the refused install changed the packages"
    (p.root / "gone").rename(p.root / "X.app")
    set_zig(p, "one")
    r = p.run("install")
    assert r.returncode != 0 and "unapproved build for b" in r.stderr, f"the key of b does not say its Xcode: {r.stderr.strip()[-300:]}"
    p.ok("approve", "b")
    p.ok("install")
    assert p.file("b", "marker").exists(), "b was not built"


def receipt_of_an_older_qpk(p: Project) -> None:
    built_with_known_tools(p)
    receipt = p.dir / ".quickpack/.qpk-receipt"
    old = [line for line in receipt.read_text().splitlines(True) if not line.startswith(("    machine:", "      "))]
    receipt.chmod(0o644)
    receipt.write_text("".join(old))
    set_zig(p, "two")
    expect_note(p, None)
    p.ok("approve", "a")
    p.ok("install", "--frozen")
    assert "    machine:\n" in receipt.read_text(), "the next install did not write what the machine gave"


def git(folder: Path, *args: str) -> str:
    ident = ("-c", "user.name=fixture", "-c", "user.email=fixture@example.invalid", "-c", "commit.gpgsign=false")
    when = "2026-01-01T00:00:00Z"
    env = {**os.environ, "GIT_AUTHOR_DATE": when, "GIT_COMMITTER_DATE": when}
    r = subprocess.run(["git", *ident, *args], cwd=folder, env=env, check=True, capture_output=True, text=True)
    return r.stdout.strip()


def commit_on_github(p: Project, folder: Path, name: str) -> str:
    """Makes the folder a repository on GitHub, acme/<name>. Returns the text that asks for its commit."""
    git(folder, "init", "-q", "-b", "main")
    git(folder, "add", "-A")
    git(folder, "commit", "-qm", "one")
    n = int(p.env.get("GIT_CONFIG_COUNT", "0"))
    p.env.update({
        "QPK_GITHUB_API_URL": "off",
        "GIT_CONFIG_COUNT": str(n + 1),
        f"GIT_CONFIG_KEY_{n}": f"url.file://{folder}.insteadOf",
        f"GIT_CONFIG_VALUE_{n}": f"https://github.com/acme/{name}.git",
    })
    return f"    source: github\n    repo: acme/{name}\n    rev: {git(folder, 'rev-parse', 'HEAD')}\n"


def depend_on_commit(p: Project, dep: Path) -> None:
    """Adds the folder `dep` as a dependency that comes from a commit on GitHub."""
    p.deps["libs"]["dep"] = commit_on_github(p, dep, "dep")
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


class Monorepo:
    """The repository acme/mono with several packages. A package asks for another one by a version range."""

    def __init__(self, p: Project):
        self.p, self.dir = p, p.root / "mono"
        self.dir.mkdir()
        (self.dir / "LICENSE").write_text(LICENSE)

    def package(self, subdir: str, needs: str = "", version: str = "0.1.0", data: str = "v1") -> None:
        folder = self.dir / subdir
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "data").write_text(data + "\n")
        text = f"package:\n  name: {folder.name}\n  version: {version}\n  license: MIT\n"
        (folder / "quickpack.yaml").write_text(text + ("libs:\n" + needs if needs else ""))

    def need(self, subdir: str, build: str = "", version: str = "^0.1.0") -> str:
        name = subdir.rsplit("/", 1)[-1]
        text = f"  {name}:\n    source: github\n    repo: acme/mono\n    subdir: {subdir}\n    version: '{version}'\n"
        return text + (f'    build: "{build}"\n' if build else "")

    def release(self, *subdirs: str, version: str = "0.1.0") -> None:
        if (self.dir / ".git").exists():
            git(self.dir, "add", "-A")
            git(self.dir, "commit", "-qm", version)
        else:
            commit_on_github(self.p, self.dir, "mono")
        for subdir in subdirs:
            git(self.dir, "tag", f"{subdir.rsplit('/', 1)[-1]}-v{version}")

    def depend(self, subdir: str, build: str = "") -> None:
        name, body = self.need(subdir, build).split(":\n", 1)
        self.p.deps["libs"][name.strip()] = body
        self.p.write()
        self.p.ok("lock")


MID_BUILD = "cat ../base/data > marker"
TOP_BUILD = "cat ../mid/marker ../base/data > marker"


def three_levels(p: Project) -> Monorepo:
    """`top`, two folders down, needs `mid`, which needs `base`. `mid` and `top` have a build."""
    repo = Monorepo(p)
    repo.package("packages/base")
    repo.package("packages/mid", repo.need("packages/base"))
    repo.package("packages/nested/top", repo.need("packages/mid", MID_BUILD))
    repo.release("packages/base", "packages/mid", "packages/nested/top")
    repo.depend("packages/nested/top", TOP_BUILD)
    return repo


def build_finds_what_it_needs(p: Project) -> None:
    """A build runs after those of its dependencies, and finds them beside itself, as in the project."""
    three_levels(p)
    p.install_built("mid", "top")
    assert p.file("mid", "marker").read_text() == "v1\n"
    assert p.file("top", "marker").read_text() == "v1\nv1\n"
    files = sorted(f.name for f in p.file("top", "").iterdir())
    assert files == ["LICENSE", "data", "marker", "quickpack.yaml"], f"top holds {files}"
    p.ok("verify")
    p.ok("clean")
    p.ok("install", "--frozen")
    assert p.file("top", "marker").read_text() == "v1\nv1\n"


def no_build_before_all_permits(p: Project) -> None:
    """If one permit is missing, no build runs, also none that has its permit and comes first."""
    log = p.root / "log"
    repo = Monorepo(p)
    repo.package("packages/base")
    repo.package("packages/top", repo.need("packages/base", f"echo base >> {log}; echo x > marker"))
    repo.release("packages/base", "packages/top")
    repo.depend("packages/top", f"echo top >> {log}; echo x > marker")
    p.ok("approve", "base")
    r = p.run("install")
    assert r.returncode != 0 and r.stderr.strip().endswith("error: BuildApprovalRequired"), r.stderr[-400:]
    assert not log.exists(), f"a build ran: {log.read_text()}"
    p.ok("approve", "top")
    p.ok("install")
    assert log.read_text() == "base\ntop\n", f"order of the builds: {log.read_text()}"


def changed_dependency_builds_again(p: Project) -> None:
    """A new version of `base` changes the builds above it, over two levels, and they need a new permit."""
    repo = three_levels(p)
    p.install_built("mid", "top")
    repo.package("packages/base", version="0.1.1", data="v2")
    repo.release("packages/base", version="0.1.1")
    p.ok("update")
    r = p.run("install")
    assert r.returncode != 0 and r.stderr.strip().endswith("error: BuildApprovalRequired"), (
        f"install says: {r.stderr.strip()[-400:]}; top holds {p.file('top', 'marker').read_text()}"
    )
    p.install_built("mid", "top")
    assert p.file("top", "marker").read_text() == "v2\nv2\n"


def approval_of_an_update_covers_its_builds(p: Project) -> None:
    """The printed commands are enough, also for a build on top of the updated packages."""
    for count, names in enumerate((["left"], ["left", "right"])):
        q = Project(p.root / f"case{count}", p.qpk)
        copy = "cp data marker"
        folders = {name: q.depend(name, copy) for name in ("left", "right", "apart")}
        shared = q.depend("shared")
        for name in ("left", "apart"):
            text = folders[name] / "quickpack.yaml"
            text.write_text(text.read_text() + f"libs:\n  shared:\n    source: path\n    path: {shared}\n")
        top = q.depend("top", "cat .quickpack/libs/left/data .quickpack/libs/right/data > marker")
        manifest = top / "quickpack.yaml"
        # With the same folder and build as in the project, so that both name one installed package.
        manifest.write_text(manifest.read_text() + "libs:\n" + "".join(
            f'  {name}:\n    source: path\n    path: {folders[name]}\n    build: "{copy}"\n' for name in ("left", "right")))
        home = q.root / "home/global"
        home.mkdir(parents=True, exist_ok=True)
        (home / "quickpack.yaml").write_text((q.dir / "quickpack.yaml").read_text())
        q.ok("lock", "-g")
        q.ok("install", "-g", "--no-build")
        for name in names:
            (folders[name] / "data").write_text("v2\n")
        r = q.run("update", "-g", *names)
        assert r.returncode != 0 and r.stderr.strip().endswith("error: BuildApprovalRequired"), f"{names}: {r.stderr[-400:]}"
        lines = r.stderr.splitlines()
        remedy = lines[lines.index("qpk: run interactively on a TTY, or run:") + 1].strip()
        approve, update = (step.split()[1:] for step in remedy.split(" && "))
        # `apart` only shares a package with `left` that does not change, so the update does not approve it.
        r = q.run(*approve)
        assert r.returncode == 0 and "qpk: top build" in r.stderr and "qpk: apart build" not in r.stderr, f"{names}: {r.stderr[-600:]}"
        q.ok("approve", "-g")
        r = q.run(*update)
        assert r.returncode == 0, f"{names}: the printed update says: {r.stderr[-2500:]}"
        want = "v2\n" + ("v2\n" if "right" in names else "v1\n")
        got = (home / ".quickpack/libs/top/marker").read_text()
        assert got == want, f"{names}: top was built from {got!r}"
        q.ok("verify", "-g")
        q.ok("install", "-g", "--frozen")


def approval_by_name_has_the_key_of_the_install(p: Project) -> None:
    """Also in a project without builds so far, where the package that `top` needs is not built yet."""
    repo = Monorepo(p)
    repo.package("packages/base")
    repo.package("packages/top", repo.need("packages/base", MID_BUILD.replace("../base/", "")))
    repo.release("packages/base", "packages/top")
    repo.depend("packages/base", MID_BUILD.replace("../base/", ""))
    repo.depend("packages/top", "cat ../base/marker > marker")
    p.ok("install", "--no-build")
    p.install_built("base", "top")
    assert p.file("top", "marker").read_text() == "v1\n"
    p.ok("verify")


def approval_of_the_project_and_weights(p: Project) -> None:
    """`qpk approve` leaves out weights, which can be very large, but not one that has a build."""
    entry = f"    source: path\n    path: {p.package('w')}\n"
    p.deps["weights"]["w"] = entry
    p.depend("a", BUILD)
    r = p.run("approve")
    assert r.returncode == 0 and "qpk: a build" in r.stderr and "[weights] w" not in r.stderr, r.stderr[-600:]
    p.deps["weights"]["w"] = entry + f'    build: "{BUILD}"\n'
    p.write()
    r = p.run("install")
    assert r.returncode != 0 and "qpk: unapproved build for w" in r.stderr, r.stderr[-600:]
    p.ok("approve")
    p.ok("install")


def build_with_another_repository(p: Project) -> None:
    """A package from another repository lies beside the package too."""
    other = commit_on_github(p, p.package("other"), "other")
    repo = Monorepo(p)
    repo.package("packages/nested/top", "  other:\n" + other)
    repo.release("packages/nested/top")
    repo.depend("packages/nested/top", "cat ../other/data > marker")
    p.install_built("top")
    assert p.file("top", "marker").read_text() == "v1\n"


def package_at_the_top_keeps_only_its_files(p: Project) -> None:
    """The build folder of a package at the top of its repository holds the others. They do not stay in it."""
    other = commit_on_github(p, p.package("other"), "other")
    dep = p.package("dep")
    manifest = dep / "quickpack.yaml"
    manifest.write_text(manifest.read_text() + "libs:\n  other:\n" + other)
    depend_on_commit(p, dep)
    p.set_build("dep", "cat .quickpack/libs/other/data > marker")
    p.install_built("dep")
    files = sorted(f.name for f in p.file("dep", "").iterdir())
    assert files == ["LICENSE", "data", "marker", "quickpack.yaml"], f"dep holds {files}"


def builds_in_a_circle(p: Project) -> None:
    repo = Monorepo(p)
    repo.package("packages/one", repo.need("packages/two", BUILD))
    repo.package("packages/two", repo.need("packages/one", BUILD))
    repo.release("packages/one", "packages/two")
    p.deps["libs"]["one"] = repo.need("packages/one", BUILD).split(":\n", 1)[1]
    p.write()
    r = p.run("lock")
    assert r.returncode != 0 and "these packages need each other for their builds" in r.stderr, r.stderr[-400:]


def nested_packages_in_one_build(p: Project) -> None:
    """Two packages lie side by side in a build, also if one holds the other in their repository."""
    repo = Monorepo(p)
    repo.package("packages/in")
    repo.package("packages/in/side")
    repo.package("packages/top", repo.need("packages/in") + repo.need("packages/in/side"))
    repo.release("packages/in", "packages/in/side", "packages/top")
    repo.depend("packages/top", "cat ../in/data ../side/data > marker")
    p.install_built("top")
    assert p.file("top", "marker").read_text() == "v1\nv1\n"


def neighbour(folder: Path, *paths: str) -> None:
    """The build.zig.zon of the package names the folders `paths`. qpk only reads it."""
    text = "".join(f'.@"{i}" = .{{ .path = "{path}" }}, ' for i, path in enumerate(paths))
    (folder / "build.zig.zon").write_text(f".{{ .dependencies = .{{ {text}}} }}\n")


def two_versions(p: Project, later: str = "0.1.5", want: str = "^0.1.5") -> Monorepo:
    """The project has `one` with base 0.1.3. Then base `later` and `two`, which wants it, are released."""
    repo = Monorepo(p)
    repo.package("packages/base", version="0.1.3", data="old")
    repo.package("packages/one", repo.need("packages/base"))
    neighbour(repo.dir / "packages/one", "../base")
    repo.release("packages/base", version="0.1.3")
    git(repo.dir, "tag", "one-v0.1.0")
    repo.depend("packages/one")
    repo.package("packages/base", version=later, data="new")
    repo.package("packages/two", repo.need("packages/base", version=want))
    neighbour(repo.dir / "packages/two", "../base")
    repo.release("packages/base", version=later)
    git(repo.dir, "tag", "two-v0.1.0")
    return repo


def add_two(p: Project, repo: Monorepo) -> None:
    p.deps["libs"]["two"] = repo.need("packages/two").split(":\n", 1)[1]
    p.write()


def refuses_two_versions(p: Project, *command: str, users: "tuple[str, ...]" = ("one", "two")) -> None:
    before = (p.dir / "quickpack.lock").read_bytes()
    r = p.run(*command)
    end = r.stderr.strip()
    assert r.returncode != 0 and "error: DependencyVersionConflict" in end, f"{command}: rc {r.returncode}: {end[-600:]}"
    for text in ("two versions of 'base'", "`qpk update --endpoint cpu` takes it", *(f"'{user}'" for user in users)):
        assert text in end, f"{command}: no {text!r} in: {end[-900:]}"
    assert (p.dir / "quickpack.lock").read_bytes() == before, f"{command} changed the lock"


def two_versions_beside_a_neighbour(p: Project) -> None:
    """`one` and `two` both name ../base, and only one version can lie there. The printed update helps."""
    add_two(p, two_versions(p))
    refuses_two_versions(p, "lock")
    p.ok("update")
    p.ok("lock")
    p.ok("install", "--frozen")
    slots = sorted(f.name for f in (p.dir / ".quickpack/libs").iterdir())
    assert slots == ["base", "one", "two"], f"the project has {slots}"
    assert p.file("base", "data").read_text() == "new\n"


def two_versions_that_never_meet(p: Project) -> None:
    add_two(p, two_versions(p, "0.2.0", "^0.2.0"))
    for command in (("lock",), ("update", "one"), ("update",)):
        refuses_two_versions(p, *command)


def two_versions_and_another_repository(p: Project) -> None:
    """`one` names ../base, so the other user is refused wherever it comes from, also with a build of its own."""
    cases = ((("../base",), ""), ((".quickpack/libs/base", "../base"), ""), ((".quickpack/libs/base",), BUILD))
    for count, (places, build) in enumerate(cases):
        q = Project(p.root / f"case{count}", p.qpk)
        repo = two_versions(q, "0.2.0", "^0.2.0")
        far = q.package("far")
        text = far / "quickpack.yaml"
        text.write_text(text.read_text() + "libs:\n" + repo.need("packages/base", version="^0.2.0"))
        neighbour(far, *places)
        q.deps["libs"]["far"] = commit_on_github(q, far, "far") + (f'    build: "{build}"\n' if build else "")
        q.write()
        refuses_two_versions(q, "lock", users=("one", "far"))


def two_versions_in_two_builds(p: Project) -> None:
    """qpk builds both users, each in a folder of its own with its own version, so the project may have two."""
    repo = Monorepo(p)
    repo.package("packages/base", data="old")
    repo.release("packages/base")
    repo.package("packages/base", version="0.2.0", data="new")
    repo.release("packages/base", version="0.2.0")
    for name, want in (("left", "^0.1.0"), ("right", "^0.2.0")):
        folder = p.package(name)
        text = folder / "quickpack.yaml"
        text.write_text(text.read_text() + "libs:\n" + repo.need("packages/base", version=want))
        neighbour(folder, ".quickpack/libs/base", "../base")
        build = "cat .quickpack/libs/base/data > marker"
        p.deps["libs"][name] = commit_on_github(p, folder, name) + f'    build: "{build}"\n'
    p.write()
    p.ok("lock")
    p.ok("install", "--no-build")
    p.ok("install", "--no-build", "--frozen")
    p.ok("install", "--no-build", "left")
    p.install_built("left", "right")
    assert p.file("left", "marker").read_text() == "old\n"
    assert p.file("right", "marker").read_text() == "new\n"
    p.ok("install", "--frozen")
    p.ok("verify")
    # The build of the project reads the files of `left` too, and there ../base is only one version.
    neighbour(p.dir, ".quickpack/libs/left")
    for command in (("lock",), ("install", "--frozen")):
        refuses_two_versions(p, *command, users=("left", "right"))


def lock_with_two_versions(p: Project) -> None:
    """The lock of an older qpk with two versions beside a neighbour. Every byte is fixed."""
    add_two(p, two_versions(p))
    (p.dir / "quickpack.lock").write_text(OLDER_TWO_VERSIONS_LOCK)
    for command in (("install", "--frozen"), ("install",), ("lock",)):
        refuses_two_versions(p, *command)
    p.ok("update")
    p.ok("install", "--frozen")
    assert p.file("base", "data").read_text() == "new\n"


def installed_two_versions(p: Project) -> None:
    """An older qpk has installed both versions, so an install finds everything in place."""
    repo = two_versions(p)
    p.ok("install")
    libs, kept = p.dir / ".quickpack/libs", p.root / "kept"
    shutil.copytree(libs, kept)
    one = p.deps["libs"].pop("one")
    add_two(p, repo)
    p.ok("lock")
    p.ok("install")
    second = next(line.strip(" :") for line in OLDER_TWO_VERSIONS_LOCK.splitlines() if line.startswith("      base__qpk_"))
    (libs / "base").rename(libs / second)
    for name in ("one", "base"):
        shutil.copytree(kept / name, libs / name)
    p.deps["libs"] = {"one": one, "two": p.deps["libs"]["two"]}
    p.write()
    (p.dir / "quickpack.lock").write_text(OLDER_TWO_VERSIONS_LOCK)
    p.ok("verify")
    for command in (("install", "--frozen"), ("install", "--offline"), ("install",)):
        refuses_two_versions(p, *command)
    p.ok("update")
    p.ok("install", "--frozen")
    assert p.file("base", "data").read_text() == "new\n"


def only_version_gets_the_plain_name(p: Project) -> None:
    """The last user of the locked base goes away or moves on. The new base then lies where its user looks for it."""
    def slots(root: Path) -> list[str]:
        return sorted(f.name for f in (root / ".quickpack/libs").iterdir())

    q = Project(p.root / "replaced", p.qpk)
    repo = two_versions(q)
    q.ok("install")
    del q.deps["libs"]["one"]
    add_two(q, repo)
    q.ok("lock")
    q.ok("install")
    q.ok("install", "--frozen")
    assert slots(q.dir) == ["base", "two"], f"after another package: {slots(q.dir)}"
    assert q.file("base", "data").read_text() == "new\n"

    # A lock of an older qpk, which left the plain name to the version that is gone.
    lock = q.dir / "quickpack.lock"
    good = lock.read_text()
    second = next(line.strip(" :") for line in OLDER_TWO_VERSIONS_LOCK.splitlines() if line.startswith("      base__qpk_"))
    lock.write_text(good.replace("      base:\n", f"      {second}:\n").replace(".quickpack/libs/base\n", f".quickpack/libs/{second}\n"))
    q.ok("lock")
    assert lock.read_text() == good, f"qpk lock did not repair it:\n{lock.read_text()}"

    for scope in ((), ("-g",)):
        q = Project(p.root / f"moved{len(scope)}", p.qpk)
        repo = two_versions(q)
        root = q.dir
        if scope:
            root = q.root / "home/global"
            root.mkdir(parents=True, exist_ok=True)
            (root / "quickpack.yaml").write_text((q.dir / "quickpack.yaml").read_text())
            git(repo.dir, "tag", "-d", "base-v0.1.5")
            q.ok("lock", *scope)
            git(repo.dir, "tag", "base-v0.1.5")
        q.ok("install", *scope)
        repo.package("packages/one", repo.need("packages/base", version="^0.1.5"), version="0.1.1")
        repo.release("packages/one", version="0.1.1")
        q.ok("update", *scope, "one")
        # An update of the user's own packages installs them too.
        if not scope:
            q.ok("install")
        q.ok("install", *scope, "--frozen")
        q.ok("verify", *scope)
        assert slots(root) == ["base", "one"], f"after a new version {scope}: {slots(root)}"
        assert (root / ".quickpack/libs/base/data").read_text() == "new\n"


# Written by the qpk of commit 106c9341e for `lock_with_two_versions`.
OLDER_TWO_VERSIONS_LOCK = """\
# Auto-generated by quickpack (qpk). Do not edit manually.
version: 5
sections:
  cpu/macos/arm64:
    backend: cpu
    os: macos
    arch: arm64
    build_mode: no-build
    resolution: "276a26d053ae44dbf543ee7850009cd1fe59db350b5ca7466c05d4583c2917ef"
    packages:
      base:
        kind: libs
        source: github
        resolved: git+https://github.com/acme/mono.git
        subdir: packages/base
        base_identity_sha256: qpk-base-inputs-v1:82312ea5bfbc6a4847657559b185ed03bb582759f569ee77cf4809860a7bdcc6
        commit: 9d9a233e1aeec4ecd6c2d0ea9582de12d3d965a9
        install_path: .quickpack/libs/base
        source_sha256: sha256-tree-v2:34d124befea651f80027803a8f88d384d5747fa231b2a87645938713c6c88118
        prepared_sha256: sha256-tree-v2:34d124befea651f80027803a8f88d384d5747fa231b2a87645938713c6c88118
        edges:
          - from: one
            want: ^0.1.0
            tag: base-v0.1.3
      base__qpk_fda179bf3d3abe0b16c2384b:
        kind: libs
        source: github
        resolved: git+https://github.com/acme/mono.git
        subdir: packages/base
        base_identity_sha256: qpk-base-inputs-v1:82312ea5bfbc6a4847657559b185ed03bb582759f569ee77cf4809860a7bdcc6
        commit: df26a132215f461714f8b85692ca3565771d057f
        install_path: .quickpack/libs/base__qpk_fda179bf3d3abe0b16c2384b
        source_sha256: sha256-tree-v2:ba861a85b48cdc740916ef3a1fbb7d8565b0003ec8f8ce27a90af642a51de85b
        prepared_sha256: sha256-tree-v2:ba861a85b48cdc740916ef3a1fbb7d8565b0003ec8f8ce27a90af642a51de85b
        edges:
          - from: two
            want: ^0.1.5
            tag: base-v0.1.5
      one:
        kind: libs
        source: github
        resolved: git+https://github.com/acme/mono.git
        subdir: packages/one
        base_identity_sha256: qpk-base-inputs-v1:9b5da48b4041b826c2136c082cfa2ca2792d1c7c35310c454fdc4c116d71acd2
        commit: 9d9a233e1aeec4ecd6c2d0ea9582de12d3d965a9
        install_path: .quickpack/libs/one
        source_sha256: sha256-tree-v2:b8aff93f2cf16a68d59841ec9190e069f6e770c270f2be68185c09ac84ea398b
        prepared_sha256: sha256-tree-v2:b8aff93f2cf16a68d59841ec9190e069f6e770c270f2be68185c09ac84ea398b
        edges:
          - from: root:app
            want: ^0.1.0
            tag: one-v0.1.0
            request_sha256: 956f97f1fd7ea11868d8bff8326e5bb174e9b10c700ab97b20f46b4cc01637d6
      two:
        kind: libs
        source: github
        resolved: git+https://github.com/acme/mono.git
        subdir: packages/two
        base_identity_sha256: qpk-base-inputs-v1:d838adec921999b1f3d1ad5faa7943fdadd2d93b2a9ff24813b6b4158ca04103
        commit: df26a132215f461714f8b85692ca3565771d057f
        install_path: .quickpack/libs/two
        source_sha256: sha256-tree-v2:7f73a4ee5224db11b134f3947ccfde4b061d235b2e03d39f65a688d8710ba01e
        prepared_sha256: sha256-tree-v2:7f73a4ee5224db11b134f3947ccfde4b061d235b2e03d39f65a688d8710ba01e
        edges:
          - from: root:app
            want: ^0.1.0
            tag: two-v0.1.0
            request_sha256: 3f14bae4378704c0622780dab39177ca9712a8739f150508db451fa5f44cbfac
"""


def work_on_the_users_packages(p: Project) -> None:
    """From here on the project is the folder of the user's own packages, where qpk links commands."""
    p.dir = p.root / "home/global"
    p.dir.mkdir()
    (p.dir / "LICENSE").write_text(LICENSE)
    p.deps = {"libs": {}, "weights": {}}


def program_only_where_its_command_is_linked(p: Project) -> None:
    """A library with a program is built only for the user who installs it by name. A project gets its files (#2448)."""
    repo = Monorepo(p)
    repo.package("packages/tool")
    manifest = repo.dir / "packages/tool/quickpack.yaml"
    # `qpk add` takes a package that names no kind as a kernel, and `user` needs this one as a library.
    manifest.write_text(manifest.read_text() + "  kind: lib\nbin:\n  tool: marker\nscripts:\n  build: cp data marker && chmod 755 marker\n")
    repo.package("packages/user", repo.need("packages/tool"))
    repo.release("packages/tool", "packages/user")
    marker, command = "marker", p.root / "home/.local/bin/tool"

    note = "its command is installed with `qpk install -g tool`"

    def files_only(when: str) -> None:
        r = p.run("install")
        assert r.returncode == 0 and note not in r.stderr, f"{when}: {r.stderr[-600:]}"
        assert p.file("tool", "data").exists(), f"{when}: the files are not there: {r.stderr[-1500:]}"
        assert not p.file("tool", marker).exists(), f"{when}: the program was built: {r.stderr[-1500:]}"
        p.ok("verify")
        p.ok("install", "--frozen")
        p.ok("clean")
        p.ok("install", "--frozen")
        assert not p.file("tool", marker).exists(), "--frozen built the program"
        assert not command.is_symlink(), "the command is linked"

    def program() -> None:
        assert p.file("tool", marker).exists() and command.is_symlink(), "the program is not there"
        p.ok("verify")
        p.ok("install", "--frozen")
        p.ok("clean")
        p.ok("install", "--frozen")
        assert p.file("tool", marker).exists() and command.is_symlink(), "--frozen lost the program"

    repo.depend("packages/user")
    files_only("a project that needs it through another package")
    r = p.run("add", "github:acme/mono//packages/tool@^0.1.0")
    assert r.returncode == 0 and r.stderr.count(note) == 1, r.stderr[-600:]
    files_only("a project that names it")

    work_on_the_users_packages(p)
    repo.depend("packages/user")
    files_only("the user, through another package")
    repo.depend("packages/tool")
    r = p.run("install")
    assert r.returncode != 0 and r.stderr.strip().endswith("error: BuildApprovalRequired"), r.stderr[-400:]
    p.install_built("tool")
    program()
    p.ok("remove", "tool")
    files_only("the user, after the removal")
    p.ok("add", "github:acme/mono//packages/tool@^0.1.0")
    program()


def old_project_lock_that_builds_a_program(p: Project) -> None:
    """qpk 0.7.4 and 0.7.5 built a program in a project too. The command that the message names repairs such a lock."""
    work_on_the_users_packages(p)
    manifest = p.depend("dep") / "quickpack.yaml"
    manifest.write_text(manifest.read_text() + "bin:\n  tool: marker\nscripts:\n  build: cp data marker && chmod 755 marker\n")
    p.install_built("dep")
    # The lock of the user's packages has the form that those versions wrote for a project.
    user, by_lock, by_install = p.dir, p.root / "by-lock", p.root / "by-install"
    for project in (by_lock, by_install):
        shutil.copytree(user, project, symlinks=True)
        (project / ".qpk-bin-links.tsv").unlink()

    p.dir = by_lock
    assert "built: true" in (p.dir / "quickpack.lock").read_text(), "the old lock builds nothing, so this case tests nothing"
    for args in (("verify",), ("install", "--frozen")):
        r = p.run(*args)
        assert r.returncode != 0 and "(built=true, expected built=false); run `qpk lock --endpoint cpu`" in r.stderr, r.stderr[-400:]
    p.ok("lock")
    for p.dir in (by_lock, by_install):
        p.ok("install")
        assert p.file("dep", "data").exists() and not p.file("dep", "marker").exists(), "the program is still there"
        assert "built: true" not in (p.dir / "quickpack.lock").read_text(), "the lock still builds the program"
        p.ok("verify")
        p.ok("install", "--frozen")


def program_from_source(p: Project) -> None:
    """A package that brings a command is built with its own `scripts.build`, and must then have the program."""
    work_on_the_users_packages(p)
    dep = p.depend("dep")
    manifest = dep / "quickpack.yaml"
    plain = manifest.read_text()
    script = "scripts:\n  build: mkdir -p out && echo '#!/bin/sh' > out/tool && chmod 755 out/tool\n"
    manifest.write_text(plain + script)
    building = "qpk: building 'dep'"
    r = p.run("install")
    assert r.returncode == 0 and building not in r.stderr, r.stderr[-400:]
    assert not p.file("dep", "out").exists(), "the script of a package without a command ran"
    manifest.write_text(plain + "bin:\n  tool: out/tool\n" + script)
    r = p.run("install")
    assert r.returncode != 0 and r.stderr.strip().endswith("error: BuildApprovalRequired"), r.stderr[-400:]
    assert building not in r.stderr, r.stderr[-400:]
    p.ok("approve", "dep")
    r = p.run("install")
    assert r.returncode == 0 and r.stderr.count(building) == 1, r.stderr[-400:]
    assert p.file("dep", "out/tool").exists(), "the program was not built"
    p.ok("verify")
    p.ok("clean")
    r = p.run("install")
    assert r.returncode == 0 and building not in r.stderr, "qpk says that it builds, but it took the stored build"
    assert p.file("dep", "out/tool").exists(), "the stored build was not used"
    manifest.write_text(plain + "bin:\n  tool: out/other\n" + script)
    p.ok("approve", "dep")
    r = p.run("install")
    assert r.returncode != 0 and r.stderr.strip().endswith("error: BinTargetNotFound"), r.stderr[-400:]
    assert p.file("dep", "out/tool").exists(), "a failed install changed the project"


def compiled_program_from_source(p: Project) -> None:
    """A build may make the native programs of `bin:`, and no other native file. The running qpk is the program here."""
    if sys.platform == "linux":
        # The program must fit the target, so the target is this machine and not the Mac of the other cases.
        arm = platform.machine() == "aarch64"
        p.env.update(QPK_DEVICE="nvidia-gb10" if arm else "nvidia-rtx-3090",
                     QPK_TARGET_OS="linux", QPK_TARGET_ARCH="arm64" if arm else "x86_64")
    work_on_the_users_packages(p)
    dep = p.depend("dep")
    manifest = dep / "quickpack.yaml"
    plain = manifest.read_text() + "bin:\n  tool: out/tool\n"
    build = f"mkdir -p out && cp '{p.qpk}' out/tool"
    manifest.write_text(plain + f'scripts:\n  build: "{build}"\n')
    p.ok("approve", "dep")
    p.ok("install")
    assert p.file("dep", "out/tool").exists(), "the program was not built"
    p.ok("verify")
    p.ok("scan", ".")
    p.ok("clean")
    p.ok("install", "--frozen")

    manifest.write_text(plain + f"scripts:\n  build: \"{build} && cp '{p.qpk}' out/second\"\n")
    p.ok("approve", "dep")
    r = p.run("install")
    assert r.returncode != 0 and "out/second (unexpected-native-binary)" in r.stderr, r.stderr[-400:]
    assert "out/tool (unexpected" not in r.stderr, r.stderr[-400:]

    # The same program in the source itself is refused, also where `bin:` names it.
    (dep / "out").mkdir()
    shutil.copy(p.qpk, dep / "out/tool")
    for text in (plain, plain + 'scripts:\n  build: "true"\n'):
        manifest.write_text(text)
        r = p.run("install")
        assert r.returncode != 0 and "out/tool (unexpected-native-binary)" in r.stderr, r.stderr[-400:]


LIBRARY = "entrypoints:\n  default:\n    library: marker\n    symbol: tool_init\n    build: cp data marker\n"


def partial_runs_keep_the_rule_of_source_only(p: Project) -> None:
    """`qpk add` and `qpk update <name>` change who needs a package built. The lock must say so at once."""
    repo = Monorepo(p)
    repo.package("packages/tool")
    manifest = repo.dir / "packages/tool/quickpack.yaml"
    manifest.write_text(manifest.read_text() + LIBRARY)
    source = repo.need("packages/tool") + "    source_only: true\n"
    repo.package("packages/side", source)
    repo.package("packages/top", repo.need("packages/tool"))
    repo.release("packages/tool", "packages/side", "packages/top")
    repo.depend("packages/side", "cp ../tool/data marker")
    p.install_built("side")
    p.ok("add", "github:acme/mono//packages/top@^0.1.0")
    p.install_built("tool", "side")
    p.ok("verify")

    repo.package("packages/top", source, version="0.1.1")
    repo.release("packages/top", version="0.1.1")
    p.ok("update", "top")
    p.install_built("side")
    assert not p.file("tool", "marker").exists(), "the build stayed without a dependency that wants it"
    p.ok("verify")


def source_only_is_not_built(p: Project) -> None:
    """A package that is only used as source is not built. It is, as soon as one dependency wants it built."""
    repo = Monorepo(p)
    repo.package("packages/tool")
    manifest = repo.dir / "packages/tool/quickpack.yaml"
    manifest.write_text(manifest.read_text() + LIBRARY)
    repo.package("packages/top", repo.need("packages/tool") + "    source_only: true\n")
    repo.package("packages/user", repo.need("packages/tool"))
    repo.release("packages/tool", "packages/top", "packages/user")
    repo.depend("packages/top", "cp ../tool/data marker")
    p.install_built("top")
    assert not p.file("tool", "marker").exists(), "a package that is only used as source was built"
    p.ok("verify")
    p.ok("install", "--frozen")

    repo.depend("packages/user")
    r = p.run("install")
    assert r.returncode != 0 and r.stderr.strip().endswith("error: BuildApprovalRequired"), r.stderr[-400:]
    p.install_built("tool", "top")
    assert p.file("tool", "marker").exists(), "a package that one dependency wants built was not built"
    p.ok("verify")
    p.ok("install", "--frozen")

    del p.deps["libs"]["user"]
    p.write()
    p.ok("lock")
    p.install_built("top")
    assert not p.file("tool", "marker").exists(), "the build stayed without a dependency that wants it"
    p.ok("verify")


def failed_build_leaves_nothing(p: Project) -> None:
    """The second build fails. The project stays empty, and the next install runs only what is missing."""
    log = p.root / "log"
    repo = Monorepo(p)
    repo.package("packages/base")
    repo.package("packages/top", repo.need("packages/base", f"echo base >> {log}; echo x > marker"))
    repo.release("packages/base", "packages/top")
    gate = p.root / "gate"
    repo.depend("packages/top", f"test -e {gate} && echo x > marker")
    p.ok("approve", "base")
    p.ok("approve", "top")
    assert p.run("install").returncode != 0, "the build of top did not fail"
    assert not p.file("base", "data").exists(), "a failed install left files"
    gate.write_text("")
    p.ok("install")
    assert log.read_text() == "base\n", f"base was built again: {log.read_text()}"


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


REWRITE = """\
package:
  name: app
  version: 0.1.0
  license: MIT
licenses: {}
security:
  waive: []
libs:
  dep:
"""


def unusual_manifest(p: Project) -> None:
    """Blocks with only default values, and a build command as a list. Every byte is fixed."""
    depend_on_commit(p, p.package("dep"))
    build = '    build: [sh, -c, "echo a:b > marker"]\n'
    (p.dir / "quickpack.yaml").write_text(REWRITE + p.deps["libs"]["dep"] + build)


def rewrite_stays_readable(p: Project) -> None:
    """Each command that writes quickpack.yaml leaves a file that the next command reads."""
    unusual_manifest(p)
    manifest = p.dir / "quickpack.yaml"
    for step in (
        ("add", "--no-install", f"path:{p.package('other')}"),
        ("patch", "add", "dep", "fix.patch"),
        ("patch", "remove", "dep", "fix.patch"),
        ("remove", "pkg-other"),
        ("install", "--no-build", f"path:{p.package('third')}"),
    ):
        (p.dir / "fix.patch").write_text(patch_text("first"))
        p.ok(*step)
        text = manifest.read_text()
        assert text.startswith(REWRITE) and '    build: [sh, -c, "echo a:b > marker"]\n' in text, f"{step}:\n{text}"
        p.ok("list")


def settings_stay_at_another_version(p: Project) -> None:
    """`qpk add` with another version of the same package changes only the version."""
    dep = p.package("dep")
    depend_on_commit(p, dep)
    git(dep, "tag", "v2")
    manifest = p.dir / "quickpack.yaml"
    settings = "    endpoints: [cpu]   # not on a GPU\n    patches:\n    - fix.patch\n"
    (p.dir / "fix.patch").write_text(patch_text("first"))
    before = manifest.read_text() + settings
    manifest.write_text(before)
    p.ok("add", "--no-install", "github:acme/dep@v2", "--name", "dep")
    now = manifest.read_text()
    assert settings in now and "v2" in now, now
    changed = [line for line in now.splitlines() if line not in before.splitlines()]
    assert len(changed) == 1, f"more than the version changed: {changed}"


def declared_package_again_changes_nothing(p: Project) -> None:
    """`qpk add` and `qpk install` with the spec of a declared package keep its entry, byte for byte."""
    manifest = p.dir / "quickpack.yaml"
    dep = p.package("dep")
    (p.dir / "fix.patch").write_text(patch_text("first"))
    p.write()
    manifest.write_text(
        manifest.read_text() + f"libs:\n  # mine\n  pkg-dep:\n    path: '{dep}'   # next door\n    patches: [fix.patch]\n"
    )
    before = manifest.read_text()
    for step in (("add", "--no-install"), ("add",), ("install",)):
        p.ok(*step, f"path:{dep}")
        assert manifest.read_text() == before, f"{step}:\n{manifest.read_text()}"
    assert p.file("pkg-dep", "data").read_text() == "first\n", "the patch is gone"


def edit_during_the_install_stays(p: Project) -> None:
    """A build saves quickpack.yaml while qpk installs, as a person can in an editor."""
    manifest = p.dir / "quickpack.yaml"
    p.depend("a", f"echo '# saved in between' >> {manifest}; {BUILD}")
    p.ok("approve", "a")
    # A spec alone installs only its own package, so `a` is named too.
    p.ok("install", "a", f"path:{p.package('b')}")
    assert p.file("a", "marker").exists(), "a was not built, so nothing saved the file in between"
    text = manifest.read_text()
    assert "# saved in between\n" in text and "pkg-b" in text, text
    p.ok("list")


def deleted_manifest_stays_deleted(p: Project) -> None:
    manifest = p.dir / "quickpack.yaml"
    p.depend("a", f"rm -f {manifest}; {BUILD}")
    p.ok("approve", "a")
    r = p.run("install", "a", f"path:{p.package('b')}")
    assert r.returncode != 0 and "was deleted while this command ran" in r.stderr, r.stderr[-600:]
    assert not manifest.exists(), "qpk wrote the deleted file again"


def manifests_of_this_repository_stay_readable(p: Project) -> None:
    repo = Path(__file__).resolve().parents[1]
    other = p.package("other")
    names = git(repo, "ls-files", "quickpack.yaml", "*/quickpack.yaml").splitlines()
    assert len(names) > 10, f"found only {names}"
    for name in names:
        manifest = p.dir / "quickpack.yaml"
        before = (repo / name).read_text()
        manifest.write_text(before)
        for step in (("add", "--no-install", f"path:{other}"), ("patch", "list", "pkg-other")):
            r = p.run(*step)
            assert r.returncode == 0, f"{name}: {step[0]}: {r.stderr.strip()[-300:]}"
        # Only new lines, and `libs:` for a file without this section.
        added = [line for line in manifest.read_text().splitlines() if line.strip()]
        for line in (line for line in before.splitlines() if line.strip()):
            assert line in added, f"{name}: lost or changed: {line}"
            added.remove(line)
        assert len(added) <= 4, f"{name}: added {added}"


def unusual_lock_of_an_older_qpk_stays(p: Project) -> None:
    unusual_manifest(p)
    lock = p.dir / "quickpack.lock"
    lock.write_text(OLDER_UNUSUAL_LOCK)
    for step in (("install", "--frozen", "--no-build"), ("lock",), ("install", "--frozen", "--no-build")):
        p.ok(*step)
        assert lock.read_text() == OLDER_UNUSUAL_LOCK, f"{' '.join(step)} changed the lock:\n{lock.read_text()}"


# Written by the qpk of commit 3744b7b93 for `unusual_manifest`.
OLDER_UNUSUAL_LOCK = """\
# Auto-generated by quickpack (qpk). Do not edit manually.
version: 5
sections:
  cpu/macos/arm64:
    backend: cpu
    os: macos
    arch: arm64
    build_mode: no-build
    resolution: "203bdebc0aa9c6603b81170f2a8747844c70055bc7206cc25e62a128dbca1d5a"
    packages:
      dep:
        kind: libs
        source: github
        resolved: git+https://github.com/acme/dep.git
        base_identity_sha256: qpk-base-inputs-v1:d3e05d72bd12a007d451f8e2a8023bc83f25a0d63ce98343269ba7ad8774802d
        commit: 9713a7d607ce477e0de4f87dd2a43bf3274be0d4
        install_path: .quickpack/libs/dep
        source_sha256: sha256-tree-v2:90592dbf03eaef4bbf9e667a56b9312a7c30977c0414652664bb569ed1d77d7e
        prepared_sha256: sha256-tree-v2:90592dbf03eaef4bbf9e667a56b9312a7c30977c0414652664bb569ed1d77d7e
        edges:
          - from: root:app
            want: rev:9713a7d607ce477e0de4f87dd2a43bf3274be0d4
            request_sha256: 35e51f654c7ca4a12d6707a1cf2d9d474e00727a56897f62f1f470052ec4a561
"""


def closure_of_a_commit(p: Project) -> None:
    """A package in a subfolder that builds with its neighbour. Every byte is fixed."""
    repo = p.root / "repo"
    for name in ("demo", "near"):
        (repo / "packages" / name).mkdir(parents=True)
        (repo / "packages" / name / "data").write_text(f"{name}\n")
        text = f"package:\n  name: {name}\n  version: 0.1.0\n  license: MIT\n"
        if name == "demo":
            text += "libs:\n  near:\n    source: github\n    repo: acme/dep\n    subdir: packages/near\n    source_only: true\n"
        (repo / "packages" / name / "quickpack.yaml").write_text(text)
    (repo / "LICENSE").write_text(LICENSE)
    depend_on_commit(p, repo)
    p.deps["libs"]["dep"] += "    subdir: packages/demo\n    files: [LICENSE, packages]\n"
    p.write()


def package_patches_a_commit(p: Project) -> None:
    """A package from a commit patches another one. Every byte is fixed."""
    other = commit_on_github(p, p.package("other"), "other")
    dep = p.package("dep")
    manifest = dep / "quickpack.yaml"
    manifest.write_text(manifest.read_text() + "libs:\n  other:\n" + other + "    patches: [fix.patch]\n")
    for folder in (dep, p.dir):
        (folder / "fix.patch").write_text(patch_text("first"))
    depend_on_commit(p, dep)


# Written by the qpk of commit 913b4822e for `closure_of_a_commit`.
OLDER_CLOSURE_LOCK = """\
# Auto-generated by quickpack (qpk). Do not edit manually.
version: 5
sections:
  cpu/macos/arm64:
    backend: cpu
    os: macos
    arch: arm64
    build_mode: no-build
    resolution: "5c5615587623978ae573d5d2a08ec7340212fc60ba36bdc137cf4875c39d2cf4"
    packages:
      dep:
        kind: libs
        source: github
        resolved: git+https://github.com/acme/dep.git
        subdir: packages/demo
        base_identity_sha256: qpk-base-inputs-v1:fa8a18821869ba62493c04c102dc6dd78840a44f5c6e7c323c210f08569c1456
        commit: 12267cf2a9f6bfab9a403103fd15cee1a82cc7c1
        adapter: monorepo_closure
        install_path: .quickpack/libs/dep
        source_sha256: sha256-tree-v2:9fc92fc24edcfb76855c4cf3010a76546902a2b1fe804d08760cd0f4d5ae4daf
        prepared_sha256: sha256-tree-v2:3fb0afdce031fcd3ca109d41fb832ffa70a2d9dccb6e7e85c9b1398658df3e47
        edges:
          - from: root:app
            want: rev:12267cf2a9f6bfab9a403103fd15cee1a82cc7c1
            request_sha256: a255116b21404968d88cd1aa0a43ad256d129bd9ee3bea12c5938c1e238a8c38
"""

# Written by the qpk of commit 913b4822e for `package_patches_a_commit`.
OLDER_PACKAGE_PATCH_LOCK = """\
# Auto-generated by quickpack (qpk). Do not edit manually.
version: 5
sections:
  cpu/macos/arm64:
    backend: cpu
    os: macos
    arch: arm64
    build_mode: no-build
    resolution: "0dc208acb726743af8b0043bc39de2fead9885fb82aeeccd22aa7da61392cce0"
    packages:
      dep:
        kind: libs
        source: github
        resolved: git+https://github.com/acme/dep.git
        base_identity_sha256: qpk-base-inputs-v1:1a6068354f6c1e65b498c2eb9132616135168598b37581719bd1ee33c285ce6a
        commit: 75971791e820923d7d9d3d73153dd14c1266f4b3
        install_path: .quickpack/libs/dep
        source_sha256: sha256-tree-v2:6f3ce5fba23edbfdfb0bf2aa05931ac4b8dea16ee2ec3b83c75c6dd06c3958e8
        prepared_sha256: sha256-tree-v2:6f3ce5fba23edbfdfb0bf2aa05931ac4b8dea16ee2ec3b83c75c6dd06c3958e8
        edges:
          - from: root:app
            want: rev:75971791e820923d7d9d3d73153dd14c1266f4b3
            request_sha256: a664dac3053e739c293fa71b52ea53937c07e0c027658a059f3471c7b02578ae
      other:
        kind: libs
        source: github
        resolved: git+https://github.com/acme/other.git
        base_identity_sha256: qpk-base-inputs-v1:26a801414ceeea38b5e1a81cfcef4d30b465fa72943e8ab4f13320dd1b9ee043
        commit: 2a9feff3202077c9bc2e5eb0f4d1d67f770ffddf
        patches:
          - path: fix.patch
            sha256: d8dc0c1696e3aaf5642c89255dde8aaf848f3b90737d9d67229495da31990ec9
        install_path: .quickpack/libs/other
        source_sha256: sha256-tree-v2:d1f38c339422b016435bdc0aa5e448c9b53ecb3294a470fe979f510ad96f2592
        prepared_sha256: sha256-tree-v2:c03ceb11e0c68b735bf05cd5c15e2242e147a942e39595fcc2c41c9b5fc2a9ec
        edges:
          - from: dep
            want: rev:2a9feff3202077c9bc2e5eb0f4d1d67f770ffddf
"""


def closure_lock_of_an_older_qpk_stays(p: Project) -> None:
    closure_of_a_commit(p)
    lock = p.dir / "quickpack.lock"
    lock.write_text(OLDER_CLOSURE_LOCK)
    for step in (("install", "--frozen"), ("lock",), ("install", "--frozen"), ("verify",)):
        p.ok(*step)
        assert lock.read_text() == OLDER_CLOSURE_LOCK, f"{' '.join(step)} changed the lock:\n{lock.read_text()}"


def package_patch_in_an_older_lock(p: Project) -> None:
    """The lock of an older qpk does not say whose patch it is. The message names the way out, and it works."""
    package_patches_a_commit(p)
    lock = p.dir / "quickpack.lock"
    lock.write_text(OLDER_PACKAGE_PATCH_LOCK)
    r = p.run("install", "--frozen")
    assert r.returncode != 0 and "run `qpk lock --endpoint cpu`" in r.stderr, f"install says: {r.stderr.strip()[-300:]}"
    assert lock.read_text() == OLDER_PACKAGE_PATCH_LOCK, "a refused install changed the lock"
    p.ok("lock")
    (p.dir / "fix.patch").unlink()
    p.ok("install", "--frozen")
    p.ok("verify")
    found = [f.read_text() for f in (p.dir / ".quickpack/libs").glob("other*/data")]
    assert found == ["first\n"], f"installed copies: {found}"


def refused_path_in_a_lock(p: Project) -> None:
    """The message for a path that is not allowed any more says what works."""
    patched_commit(p)
    p.ok("lock")
    lock, manifest = p.dir / "quickpack.lock", p.dir / "quickpack.yaml"
    good_manifest, good_lock = manifest.read_text(), lock.read_text()
    lock.write_text(good_lock.replace("fix.patch", '"fix:1.patch"'))
    r = p.run("lock")
    advice = "rename the patch file, write its new path into quickpack.yaml and into quickpack.lock, and run `qpk lock --endpoint cpu`"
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
    assert r.returncode != 0 and r.stderr.count("'fix.patch'") == 1, f"install says: {r.stderr.strip()[-300:]}"
    assert "the package 'dep'" in r.stderr and "`files:` list" in r.stderr, f"install says: {r.stderr.strip()[-300:]}"


def unusable_file_of_another_endpoint(p: Project) -> None:
    dep = package_with_files(p, "    adapter: other.yaml\n    endpoints: [metal]\n")
    (dep / "other.yaml").write_text("no_such_key: 1\n")
    p.ok("install")
    r = p.run("install", "--endpoint", "metal")
    assert r.returncode != 0 and "cannot use the file 'other.yaml'" in r.stderr, f"install says: {r.stderr.strip()[-300:]}"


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
    manifest.write_text(manifest.read_text().replace("MODE: fast", "PATH: fast"))
    r = p.run("install")
    assert r.returncode != 0 and "may not set 'PATH'" in r.stderr, f"install says: {r.stderr.strip()[-300:]}"


def changed_shim(p: Project, adapter: str) -> None:
    """A shim that the project changed is refused like a patch, and a plain install takes it."""
    p.deps["libs"]["dep"] += adapter
    p.write()
    shim = p.dir / "shim.c"
    shim.write_text("int first;\n")
    builds = "    build:" in p.deps["libs"]["dep"]
    if builds:
        p.ok("approve", "dep")
    p.ok("install")
    p.ok("install", "--frozen")
    p.ok("verify")
    lock = (p.dir / "quickpack.lock").read_bytes()

    def refused(*args: str) -> None:
        r = p.run(*args)
        what = f"qpk {' '.join(args)} with a changed shim"
        assert r.returncode != 0, f"{what} succeeds"
        assert "'shim.c'" in r.stderr and "qpk install" in r.stderr, f"{what} says: {r.stderr.strip()[-300:]}"
        assert (p.dir / "quickpack.lock").read_bytes() == lock, f"{what} changed the lock"

    shim.write_text("int second;\n")
    refused("verify")
    refused("install", "--frozen")
    refused("install", "--offline")
    p.ok("clean")
    refused("install", "--frozen")
    refused("install", "--offline")
    shim.write_text("int first;\n")
    p.ok("install", "--offline")
    shim.write_text("int second;\n")
    if builds:
        r = p.run("install")
        assert r.returncode != 0 and "unapproved build for dep" in r.stderr, "the build of a changed shim needs no approval"
        p.ok("approve", "dep")
    p.ok("install")
    installed = p.file("dep", ".quickpack-shim/shim.c").read_text()
    assert installed == "int second;\n", f"a plain install keeps the old shim: {installed}"
    p.ok("verify")
    p.ok("install", "--frozen")


def changed_shim_of_a_folder(p: Project) -> None:
    p.depend("dep")
    changed_shim(p, "    build: cp .quickpack-shim/shim.c built.c\n    adapter:\n      kind: overlay\n      shim: shim.c\n")
    built = p.file("dep", "built.c").read_text()
    assert built == "int second;\n", f"a plain install did not build again: {built}"


def changed_shim_of_a_commit(p: Project) -> None:
    depend_on_commit(p, p.package("dep"))
    changed_shim(p, "    adapter:\n      kind: overlay\n      shim: shim.c\n")


def changed_shim_in_an_adapter_file(p: Project) -> None:
    depend_on_commit(p, p.package("dep"))
    (p.dir / "adapter.yaml").write_text("adapter:\n  kind: overlay\n  shim: shim.c\n")
    changed_shim(p, "    adapter: adapter.yaml\n")


def weight_of_two_models(p: Project, first: str, second: str) -> subprocess.CompletedProcess:
    """The models `m1` and `m2` declare the weight `w`, each with its own settings."""
    p.package("w")
    p.deps["models"] = {}
    for name, settings in (("m1", first), ("m2", second)):
        model = p.package(name)
        with (model / "quickpack.yaml").open("a") as f:
            f.write(f"  kind: model\nweights:\n  w:\n    source: path\n    optional: true\n{settings}")
        p.deps["models"][name] = f"    source: path\n    path: {model}\n"
    p.write()
    p.ok("install")
    r = p.run("install", "--weight", "w")
    assert "Double free" not in r.stderr, "the message comes with a crash: " + messages(r)
    return r


def messages(r: subprocess.CompletedProcess) -> str:
    """What qpk says, without the stack trace of a debug build."""
    return " | ".join(line for line in r.stderr.splitlines() if line.startswith(("qpk", "error")))


def weight_that_fits_the_second_model(p: Project) -> None:
    r = weight_of_two_models(p, "    path: ../pkg-w\n    endpoints: [metal]\n", "    path: ../pkg-w\n    endpoints: [cpu]\n")
    assert r.returncode == 0, messages(r)
    assert (p.dir / ".quickpack/weights/w/data").exists(), "the weight is not there"


def weight_that_fits_the_first_model(p: Project) -> None:
    """Another path does not matter if that declaration is for another endpoint."""
    r = weight_of_two_models(p, "    path: ../pkg-w\n    endpoints: [cpu]\n", "    path: ../pkg-m1\n    endpoints: [metal]\n")
    assert r.returncode == 0, messages(r)
    assert (p.dir / ".quickpack/weights/w/data").exists(), "the weight is not there"


def weight_that_fits_both_models(p: Project) -> None:
    r = weight_of_two_models(p, "    path: ../pkg-w\n", "    path: ../pkg-w\n    endpoints: [cpu]\n")
    assert r.returncode == 0, messages(r)


def weight_that_two_models_declare_differently(p: Project) -> None:
    r = weight_of_two_models(p, "    path: ../pkg-w\n", "    path: ../pkg-m1\n")
    assert r.returncode != 0 and "'m1'" in r.stderr and "'m2'" in r.stderr, messages(r)


def weight_that_fits_no_model(p: Project) -> None:
    r = weight_of_two_models(p, "    path: ../pkg-w\n    endpoints: [metal]\n", "    path: ../pkg-m1\n    endpoints: [cuda]\n")
    assert r.returncode != 0 and "UnsupportedEndpoint" in r.stderr, messages(r)


def table_of_two_weight_packs(p: Project) -> None:
    """The weight packs `a` and `b` share the weight `table`, which the project does not name."""
    p.package("table")
    for name in ("a", "b"):
        with (p.depend(name, kind="weights") / "quickpack.yaml").open("a") as f:
            f.write("  kind: weight\nweights:\n  table:\n    source: path\n    path: ../pkg-table\n")
    table = p.dir / ".quickpack/weights/table/data"
    p.ok("install")
    assert not table.exists(), "the table is there without a pack"
    p.ok("install", "--weight", "a")
    assert table.exists(), "the table did not come with the pack"
    p.ok("install", "--weight", "b")

    r = p.run("uninstall", "--weight", "table")
    assert r.returncode != 0 and "needs 'table'" in r.stderr, f"the table of a pack was removed: {messages(r)}"
    p.ok("verify")
    p.ok("uninstall", "--weight", "a")
    assert table.exists(), "the table is gone, and b needs it"
    p.ok("verify")
    p.ok("uninstall", "--weight", "b")
    assert not table.exists(), "the table stays without a pack"


def publish_needs_the_locked_files(p: Project) -> None:
    depend_on_commit(p, p.package("dep"))
    p.deps["libs"]["dep"] += "    patches: [fix.patch]\n"
    p.write()
    patch, manifest = p.dir / "fix.patch", p.dir / "quickpack.yaml"
    patch.write_text("--- a/data\n+++ b/data\n@@ -1,1 +1,1 @@\n-v1\n+first\n")
    p.ok("install")
    p.ok("notices", "--write")
    p.ok("citations", "--write")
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
    assert r.returncode != 0 and "run `qpk lock --endpoint cpu`" in r.stderr, f"a changed manifest: {r.stderr.strip()[-400:]}"

    # What an install of this package would refuse.
    patch.unlink()
    r = publish("no patch")
    assert r.returncode != 0 and "names the file 'fix.patch'" in r.stderr, f"a missing patch: {r.stderr.strip()[-400:]}"
    patch.write_text(good)
    manifest.write_text(manifest.read_text() + "    adapter:\n      env:\n        PATH: fast\n")
    r = publish("a refused setting")
    assert r.returncode != 0 and "may not set 'PATH'" in r.stderr, f"a refused setting: {r.stderr.strip()[-400:]}"


def publish_needs_the_installed_shim(p: Project) -> None:
    depend_on_commit(p, p.package("dep"))
    p.deps["libs"]["dep"] += "    adapter: adapter.yaml\n"
    p.write()
    (p.dir / "adapter.yaml").write_text("adapter:\n  kind: overlay\n  shim: shim.c\n")
    shim = p.dir / "shim.c"
    shim.write_text("int first;\n")
    p.ok("install")
    p.ok("notices", "--write")
    p.ok("citations", "--write")
    (p.dir / ".gitignore").write_text(".quickpack/\n.qpk-history/\n")
    git(p.dir, "init", "-q", "-b", "main")
    git(p.dir, "add", "-A")
    git(p.dir, "commit", "-qm", "first")

    # The commit counts, not the file in the folder.
    shim.write_text("int second;\n")
    r = p.run("publish", "--check")
    assert r.returncode == 0, f"publish refuses a commit that matches its lock: {messages(r)}"
    git(p.dir, "commit", "-qam", "another shim")
    shim.write_text("int first;\n")
    r = p.run("publish", "--check")
    assert r.returncode != 0, "publish takes a commit with another shim than the installed one"
    assert "qpk publish: the adapter shim 'shim.c' of 'dep' changed" in r.stderr, messages(r)
    assert "commit the shim and quickpack.lock" in r.stderr, messages(r)

    shim.write_text("int second;\n")
    p.ok("install")
    p.ok("notices", "--write")
    p.ok("citations", "--write")
    git(p.dir, "commit", "-qam", "the lock of the new shim")
    r = p.run("publish", "--check")
    assert r.returncode == 0, f"publish refuses the new shim after an install: {messages(r)}"


# #2090: a command that qpk prints runs as the user pastes it, without another option. `Project.run` passes
# `--endpoint cpu`, and without it qpk takes metal here, so a printed command that leaves the target out
# works on the other section.
def pasted(p: Project, command: str) -> subprocess.CompletedProcess:
    env = {**p.env, "PATH": f"{Path(p.qpk).parent}:{p.env['PATH']}"}
    return subprocess.run(["sh", "-c", command], cwd=p.dir, env=env, capture_output=True, text=True, timeout=120)


def last_advice(r: subprocess.CompletedProcess) -> str:
    found = re.findall(r"run `([^`]+)`", r.stderr)
    assert found, f"no command in the output: {messages(r)}"
    return found[-1]


def approval_remedy(r: subprocess.CompletedProcess) -> str:
    assert r.returncode != 0 and r.stderr.strip().endswith("error: BuildApprovalRequired"), messages(r)
    return r.stderr.split("on a TTY, or run:\n  ")[1].splitlines()[0]


def locked_names(p: Project, backend: str) -> set[str]:
    """The packages of the lock sections of one backend."""
    names, section = set(), ""
    for line in (p.dir / "quickpack.lock").read_text().splitlines():
        if m := re.match(r"^  (\S+):$", line):
            section = m.group(1)
        elif (m := re.match(r"^      ([^\s:]+):$", line)) and section.startswith(backend + "/"):
            names.add(m.group(1))
    return names


def printed_lock_for_a_missing_section(p: Project) -> None:
    """command_error NoSectionForBackend: the lock has only the section of metal."""
    p.depend("a")
    p.ok("lock", "--endpoint", "metal")
    r = p.run("install", "--frozen")
    assert r.returncode != 0, messages(r)
    command = last_advice(r)
    r = pasted(p, command)
    assert r.returncode == 0, f"{command}: {messages(r)}"
    p.ok("verify")


def printed_repair_of_a_missing_file(p: Project) -> None:
    """command_error HashMismatch: `qpk clean && qpk install --frozen` installs the section of the command."""
    p.depend("a")
    p.ok("install")
    p.file("a", "data").unlink()
    r = p.run("verify")
    assert r.returncode != 0, "verify accepts a missing file"
    command = last_advice(r)
    r = pasted(p, command)
    assert r.returncode == 0, f"{command}: {messages(r)}"
    assert p.file("a", "data").read_text() == "v1\n", f"{command} did not put the file back"
    p.ok("verify")


def printed_approval_of_the_project(p: Project) -> None:
    """fetcher requirePermits without a remedy of the command: the approval is for the target of the install."""
    p.depend("a", BUILD)
    r = p.run("install")
    assert r.returncode != 0 and r.stderr.strip().endswith("error: BuildApprovalRequired"), messages(r)
    command = r.stderr.split("on a TTY, or run ")[1].split("`")[1]
    r = pasted(p, command)
    assert r.returncode == 0, f"{command}: {messages(r)}"
    p.ok("install")
    assert p.file("a", "marker").exists(), f"{command} did not approve the build"


def printed_approval_of_a_new_package(p: Project) -> None:
    """The remedy of `qpk install <spec>`: it approves and installs the package for the target of the install."""
    pkg = p.package("b")
    (pkg / "quickpack.yaml").write_text(
        "package:\n  name: b\n  version: 0.1.0\n  license: MIT\n"
        "entrypoints:\n  default:\n    library: marker\n    symbol: b_init\n    build: echo one > marker\n"
    )
    command = approval_remedy(p.run("install", f"path:{pkg}"))
    r = pasted(p, command)
    assert r.returncode == 0, f"{command}: {messages(r)}"
    assert p.file("pkg-b", "marker").exists(), f"{command} did not build the package"
    p.ok("verify")


def printed_approval_of_a_user_update(p: Project) -> None:
    """The reported case: `qpk update -g <name>` without a terminal."""
    p.ok("add", "-g", "--no-install", f"path:{p.package('a')}", "--build", BUILD)
    p.ok("approve", "-g", "pkg-a")
    p.ok("install", "-g")
    manifest = p.root / "home/global/quickpack.yaml"
    manifest.write_text(manifest.read_text().replace(BUILD, "echo two > marker"))
    command = approval_remedy(p.run("update", "-g", "pkg-a"))
    r = pasted(p, command)
    assert r.returncode == 0, f"{command}: {messages(r)}"
    marker = p.root / "home/global/.quickpack/libs/pkg-a/marker"
    assert marker.read_text() == "two\n", f"{command} did not build the new command"
    p.ok("verify", "-g")


def printed_approval_of_a_user_add(p: Project) -> None:
    """`qpk add -g --name --build` without a terminal: the printed approval is for exactly that build."""
    pkg = p.package("b")
    command = approval_remedy(p.run("add", "-g", "--name", "tool", "--build", BUILD, f"path:{pkg}"))
    r = pasted(p, command)
    assert r.returncode == 0, f"{command}: {messages(r)}"
    marker = p.root / "home/global/.quickpack/libs/tool/marker"
    assert marker.exists() and marker.read_text() == "one\n", f"{command} did not add and build 'tool'"
    p.ok("verify", "-g")


def printed_weight_uninstall_keeps_other_sections(p: Project) -> None:
    """main.zig cmdUninstallWeight --keep-cache: the printed uninstall leaves the weight of metal alone."""
    p.depend("w", kind="weights")
    for target in (("--endpoint", "metal"), ()):
        p.ok("install", *target)
        p.ok("install", "--weight", "w", *target)
    assert "w" in locked_names(p, "metal") and "w" in locked_names(p, "cpu"), (p.dir / "quickpack.lock").read_text()
    r = p.run("uninstall", "--weight", "w", "--keep-cache")
    assert r.returncode == 0, messages(r)
    command = r.stderr.split("to free the disk space, run: ")[1].splitlines()[0].removesuffix(")")
    # Not `&&` in the command: the uninstall may find nothing to do, and the store is cleared after it.
    pasted(p, command)
    assert "w" in locked_names(p, "metal"), f"{command} uninstalled the weight of metal"
    assert "w" not in locked_names(p, "cpu"), "the weight of cpu is back"


CASES = (
    update_keeps_builds,
    named_update_keeps_builds,
    add_keeps_other_builds,
    verify_after_no_build,
    verify_after_add_with_build,
    update_names_running_programs,
    gc_keeps_a_version_in_use,
    gc_after_first_install,
    gc_after_uninstall_weight,
    gc_after_clean,
    rollback_after_lock,
    rollback_past_damaged_files,
    rollback_past_a_version_of_an_older_qpk,
    rollback_names_a_changed_version,
    uninstall_weight_points_to_a_version_that_fits,
    uninstall_weight_with_a_broken_pointer,
    frozen_install_renews_the_lock_in_the_store,
    missing_older_version,
    pinned_weight_stays,
    second_uninstall_frees_the_weight,
    printed_command_clears_the_shared_store,
    offline_weight_matches_patch,
    user_update_keeps_builds,
    names_do_not_share_builds,
    remove_beside_unbuilt,
    remove_after_other_target,
    add_with_another_kind,
    verify_after_changed_build,
    install_after_changed_build,
    path_change_keeps_builds_valid,
    another_zig_builds_again,
    another_xcode_builds_again,
    another_xcode_folder_builds_again,
    another_git_setting_builds_again,
    missing_tools_keep_the_build,
    remove_without_the_tools,
    lock_beside_a_damaged_receipt,
    new_build_without_the_xcode,
    receipt_of_an_older_qpk,
    local_folder_of_a_package,
    local_folder_of_a_fetched_package,
    shared_local_folder_of_a_fetched_package,
    build_finds_what_it_needs,
    no_build_before_all_permits,
    changed_dependency_builds_again,
    approval_of_an_update_covers_its_builds,
    approval_by_name_has_the_key_of_the_install,
    approval_of_the_project_and_weights,
    build_with_another_repository,
    package_at_the_top_keeps_only_its_files,
    builds_in_a_circle,
    nested_packages_in_one_build,
    two_versions_beside_a_neighbour,
    two_versions_that_never_meet,
    two_versions_and_another_repository,
    two_versions_in_two_builds,
    lock_with_two_versions,
    installed_two_versions,
    only_version_gets_the_plain_name,
    failed_build_leaves_nothing,
    program_only_where_its_command_is_linked,
    old_project_lock_that_builds_a_program,
    program_from_source,
    compiled_program_from_source,
    source_only_is_not_built,
    partial_runs_keep_the_rule_of_source_only,
    lock_of_an_older_qpk_stays,
    unusual_lock_of_an_older_qpk_stays,
    rewrite_stays_readable,
    manifests_of_this_repository_stay_readable,
    settings_stay_at_another_version,
    declared_package_again_changes_nothing,
    edit_during_the_install_stays,
    deleted_manifest_stays_deleted,
    closure_lock_of_an_older_qpk_stays,
    package_patch_in_an_older_lock,
    refused_path_in_a_lock,
    files_of_a_package,
    missing_file_of_a_package,
    unusable_file_of_another_endpoint,
    project_and_package_patch_one_dependency,
    settings_of_a_package,
    changed_shim_of_a_folder,
    changed_shim_of_a_commit,
    changed_shim_in_an_adapter_file,
    weight_that_fits_the_second_model,
    weight_that_fits_the_first_model,
    weight_that_fits_both_models,
    weight_that_two_models_declare_differently,
    weight_that_fits_no_model,
    table_of_two_weight_packs,
    publish_needs_the_locked_files,
    publish_needs_the_installed_shim,
    printed_lock_for_a_missing_section,
    printed_repair_of_a_missing_file,
    printed_approval_of_the_project,
    printed_approval_of_a_new_package,
    printed_approval_of_a_user_update,
    printed_approval_of_a_user_add,
    printed_weight_uninstall_keeps_other_sections,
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
