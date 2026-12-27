#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""An installed generation and its history stay consistent (#1801, #1802).

Each case runs a few qpk commands in a fresh project and then checks what the user has.
All cases run, also after a failure. Usage: test-qpk-generation.py <path-to-qpk>
"""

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
        no_target = args[0] in ("gc", "clean", "rollback")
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


def lock_with_changed_build(p: Project) -> None:
    p.depend("a", BUILD)
    p.install_built("a")
    p.set_build("a", "echo two > marker")
    p.ok("approve", "a")
    p.ok("lock")


def verify_after_changed_build(p: Project) -> None:
    lock_with_changed_build(p)
    if p.run("verify").returncode == 0:
        assert p.file("a", "marker").read_text() == "two\n", "verify accepts the output of the old build command"


def install_after_changed_build(p: Project) -> None:
    lock_with_changed_build(p)
    p.ok("install")
    assert p.file("a", "marker").read_text() == "two\n", "install kept the output of the old build command"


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
    verify_after_changed_build,
    install_after_changed_build,
)


def main() -> int:
    if len(sys.argv) != 2:
        print("usage: test-qpk-generation.py <path-to-qpk>", file=sys.stderr)
        return 2
    qpk = str(Path(sys.argv[1]).resolve())
    failed = 0
    with tempfile.TemporaryDirectory(prefix="qpk-generation-") as td:
        for case in CASES:
            try:
                case(Project(Path(td).resolve() / case.__name__, qpk))
                print(f"PASS {case.__name__}")
            except AssertionError as e:
                failed += 1
                print(f"FAIL {case.__name__}: {e}")
    print(f"{len(CASES) - failed} of {len(CASES)} cases pass")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
