#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""A project in another repository installs each of our libraries with qpk, builds a small program with it, and runs it (#1291).

`qpk publish --check` looks at a package inside our repository, where its neighbours are always there. Here
each library comes from a local release that a test key signs, with the files of the last commit and no
ready-built archive. The project uses only `qpk lock`, `qpk approve`, `qpk install` and `zig build`. The
builds have no network. If the package says how an install builds it, qpk must do that.
A package whose ranges also allow older public versions of our libraries is built a second time, with the
lowest ones: if it needs something newer, its range must say so.
Usage: test-qpk-other-repository.py [--qpk <tag>] [--all | package ...]
--qpk installs with the qpk of that tag, for example qpk-v0.7.5, in place of the one of this commit.
Without a name it tests the packages that are published. --all, or a name, also tests one with `publish: false`:
it must pass here before it gets its first release.
Needs Zig (also to build a qpk that knows the test key), git, and the network for our public versions and for
the code that quicktok takes from another repository.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import copy
import hashlib
import importlib.util
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys
import tempfile
import time
import zlib

ROOT = Path(__file__).resolve().parent.parent
SLUG = "quicksilver-ai/quicksilver"
# The commands. A project installs their source and builds them in their own folder, as quickserve's README says, and
# quickserve builds against quickpack. Ready-built: test-qpk-installer.sh and test-qsrv-install.py.
COMMANDS = {"quickpack": "qpk", "quickserve": "qsrv"}
# The module of a package, if it is not the name of the package with `_` for `-`.
MODULES = {
    "quicksilver-core": "quicksilver",
    "qs_nonfinite": "qs_nonfinite_lint",
    "quickgroup-common": "quickgroup_common_header",
}
# Packages that hold only kernel files. They hand out their folder `kernels`, and no module.
KERNEL_FILES = {"quickgroup-gather"}
# Packages that do not build there yet, with a part of the message of `zig build`. Such a package must fail
# with this message: remove the row when it is repaired.
BROKEN: dict[str, str] = {}
SECTIONS = {"lib": "libs", "kernel": "kernels"}

MAIN = """const std = @import("std");
const package = @import("package");

/// The compiler reads the type of every public declaration.
pub fn main() void {
    @setEvalBranchQuota(100_000);
    const names = @typeInfo(package).@"struct".decl_names;
    inline for (names) |name| _ = @TypeOf(@field(package, name));
    std.debug.print("{d} public declarations\\n", .{names.len});
}
"""
BUILD = """const std = @import("std");

pub fn build(b: *std.Build) void {
    const target = b.standardTargetOptions(.{});
    const optimize = b.standardOptimizeOption(.{});
    const exe = b.addExecutable(.{ .name = "app", .root_module = b.createModule(.{
        .root_source_file = b.path("main.zig"),
        .target = target,
        .optimize = optimize,
    }) });
    const dep = b.dependency("package", .{ .target = target, .optimize = optimize });
    exe.root_module.addImport("package", dep.module("MODULE"));
    b.installArtifact(exe);
}
"""
FILES_MAIN = """const std = @import("std");

pub fn main(init: std.process.Init) !void {
    var dir = try std.Io.Dir.cwd().openDir(init.io, "zig-out/kernels", .{ .iterate = true });
    defer dir.close(init.io);
    var it = dir.iterate();
    var count: usize = 0;
    while (try it.next(init.io)) |_| count += 1;
    if (count == 0) return error.NoKernels;
    std.debug.print("{d} kernel files\\n", .{count});
}
"""
FILES_LINE = 'b.installDirectory(.{ .source_dir = dep.namedLazyPath("kernels"), .install_dir = .prefix, .install_subdir = "kernels" });'


def load_helpers():
    """The local release server and the signing of test-qpk-prebuilt-local-smoke.py."""
    spec = importlib.util.spec_from_file_location("local_smoke", ROOT / "scripts/test-qpk-prebuilt-local-smoke.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


Version = tuple[int, int, int]


def parse_version(text: str) -> Version:
    major, minor, patch = text.split(".")
    return int(major), int(minor), int(patch)


def fits(version: Version, lowest: Version) -> bool:
    """Whether the range ^lowest allows the version."""
    fixed = next((i for i, part in enumerate(lowest) if part), 2) + 1
    return version >= lowest and version[:fixed] == lowest[:fixed]


def read_ranges(text: str) -> dict[str, Version]:
    """What a quickpack.yaml takes from our repository, with the lowest version of each range."""
    found = {}
    for name, body in re.findall(r"^  ([\w-]+):\n((?:    .*\n)+)", text, re.M):
        if f"repo: {SLUG}\n" not in body:
            continue
        version = re.search(r'^    version: *"?\^(\d+\.\d+\.\d+)"? *$', body, re.M)
        assert version, f"{name}: this test reads only ranges such as ^0.1.0"
        found[name] = parse_version(version[1])
    return found


class Package:
    def __init__(self, text: str, folder: str):
        section = re.search(r"^package:\n((?:[ #].*\n|\n)+)", text, re.M)
        assert section, f"{folder}/quickpack.yaml has no package: section"
        fields = dict(re.findall(r"^  (\w+): *\"?([^\"#\n]*[^\"#\s])", section[1], re.M))
        self.folder, self.name, self.version = folder, fields["name"], fields.get("version", "")
        self.kind = fields.get("kind", "lib")
        self.tag = f"{fields.get('tag_prefix', self.name)}-v{self.version}"
        self.published = fields.get("publish") != "false"
        self.label = f"{self.name} {self.version}"
        self.text, self.prefix = text, fields.get("tag_prefix", self.name)
        # Of an older public version. Null: the last commit.
        self.commit: "str | None" = None
        # The name on GitHub and the folder of a repository other than ours.
        self.repository: "tuple[str, str] | None" = None
        # How a project asks for it. qpk gives a package with `standalone: false` only as source.
        self.entry = f"    repo: {SLUG}\n    subdir: {folder}\n    version: \"^{self.version}\"\n"
        # How an install builds it. Empty: it does not.
        build = re.search(r"^entrypoints:\n(?:(?: .*)?\n)*?    build: *(.+)$", text, re.M)
        self.build = build[1].strip(" \"'") if build else ""
        if self.name in COMMANDS:
            self.build = re.search(r"^scripts:\n(?:  .*\n)*?  build: *(.+)$", text, re.M)[1]
        if fields.get("standalone") == "false":
            self.entry += "    source_only: true\n"
            self.build = ""


def zon(name: str, dependencies: str) -> str:
    fingerprint = zlib.crc32(name.encode()) << 32 | 1
    return (
        f'.{{\n    .name = .{name},\n    .version = "0.1.0",\n    .fingerprint = 0x{fingerprint:x},\n    .minimum_zig_version = "0.17.1",\n'
        f'    .paths = .{{""}},\n    .dependencies = .{{ {dependencies} }},\n}}\n'
    )


TOP_BUILD = """const std = @import("std");

/// The dependencies lie beside this package in a project, and below it when it is built itself.
fn beside(b: *std.Build) bool {
    const file = b.root.join(b.allocator, "../qsyaml/build.zig") catch return false;
    _ = file.root_dir.handle.statFile(b.graph.io, file.sub_path, .{}) catch return false;
    return true;
}

pub fn build(b: *std.Build) void {
    const args = .{ .target = b.standardTargetOptions(.{}), .optimize = b.standardOptimizeOption(.{}) };
    const qsyaml = b.dependency(if (beside(b)) "qsyaml" else "own_qsyaml", args).module("qsyaml");
    const quickpack = b.dependency(if (beside(b)) "quickpack" else "own_quickpack", args).module("quickpack_lookup");
    const mod = b.addModule("top", .{ .root_source_file = b.path("root.zig"), .target = args.target, .optimize = args.optimize });
    mod.addImport("qsyaml", qsyaml);
    mod.addImport("quickpack_lookup", quickpack);
    b.getInstallStep().dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = mod })).step);
}
"""


def packages_at_the_top(h, work: Path, packages: list[Package]) -> list[Package]:
    """A package at the top of a third repository that uses two of ours: once as source, once with a build by qpk.
    quickpack is one of them, because the folder where qpk builds must have it in the same place as a project."""
    folder = work / "top"
    folder.mkdir()
    used = [p for p in packages if p.name in ("qsyaml", "quickpack")]
    assert len(used) == 2, used
    manifest = "package:\n  name: top\n  version: 0.1.0\n  kind: lib\n  license: Apache-2.0\nlibs:\n" + "".join(
        f"  {p.name}:\n    source: github\n{p.entry}" for p in used)
    (folder / "quickpack.yaml").write_text(manifest)
    (folder / "build.zig.zon").write_text(zon("top", ", ".join(
        f'.{p.name} = .{{ .path = "../{p.name}" }}, .own_{p.name} = .{{ .path = ".quickpack/libs/{p.name}" }}' for p in used)))
    (folder / "build.zig").write_text(TOP_BUILD)
    (folder / "root.zig").write_text(
        'pub const yaml = @import("qsyaml");\npub const lookup = @import("quickpack_lookup");\n\ntest {\n    _ = yaml;\n    _ = lookup;\n}\n')
    shutil.copy(ROOT / "LICENSE", folder / "LICENSE")
    ident = ["-c", "user.name=fixture", "-c", "user.email=fixture@example.invalid", "-c", "commit.gpgsign=false"]
    h.run_cmd(["git", "init", "-q", "-b", "main"], cwd=folder)
    h.run_cmd(["git", "add", "-A"], cwd=folder)
    h.run_cmd(["git", *ident, "commit", "-qm", "one"], cwd=folder)
    commit = h.run_cmd(["git", "rev-parse", "HEAD"], cwd=folder).stdout.strip()
    found = []
    for how, build in (("as source", ""), ("built by qpk", "zig build && rm -rf zig-out .zig-cache")):
        p = Package(manifest, "")
        p.label, p.repository = f"a package at the top of its repository, {how}", ("acme/top", str(folder))
        line = f'build: "{build}"' if build else "source_only: true"
        p.entry, p.build = f"    repo: acme/top\n    rev: {commit}\n    {line}\n", build
        found.append(p)
    return found


def read_packages(h) -> list[Package]:
    """The packages that have a build of their own."""
    names = set(h.run_cmd(["git", "ls-tree", "-r", "--name-only", "HEAD", "packages"], cwd=ROOT).stdout.splitlines())
    found = []
    for name in sorted(names):
        folder = name.removesuffix("/quickpack.yaml")
        if folder != name and f"{folder}/build.zig.zon" in names:
            found.append(Package(h.run_cmd(["git", "show", f"HEAD:{name}"], cwd=ROOT).stdout, folder))
        elif folder != name and Package(h.run_cmd(["git", "show", f"HEAD:{name}"], cwd=ROOT).stdout, folder).published:
            print(f"NOTE: {folder} is published and has no build of its own, so it is not tested")
    return found


def without_network() -> list[str]:
    """What to write before a command so that it cannot reach a network."""
    if platform.system() == "Darwin":
        return ["sandbox-exec", "-p", "(version 1)(allow default)(deny network*)"]
    command = ["unshare", "--map-root-user", "--net"]
    if subprocess.run([*command, "true"], capture_output=True, check=False).returncode == 0:
        return command
    # Without this, a change of the CI machines could switch the check off and nobody would see it.
    assert not os.environ.get("CI"), "this machine cannot take the network away from a build (unshare --map-root-user --net)"
    print("NOTE: this machine cannot take the network away from a build, so that is not tested")
    return []


class Public:
    """The public versions of our libraries."""

    def __init__(self, h, source: Path):
        self.h, self.source, self.url = h, source, f"https://github.com/{SLUG}.git"
        self.tags = {line.split("refs/tags/")[1] for line in h.run_cmd(["git", "ls-remote", "--tags", "--refs", self.url]).stdout.splitlines()}

    def versions(self, p: Package) -> list[Version]:
        pattern = re.compile(re.escape(p.prefix) + r"-v(\d+\.\d+\.\d+)")
        return [parse_version(m[1]) for m in map(pattern.fullmatch, self.tags) if m]

    def package(self, p: Package, version: Version) -> Package:
        """`p` as it was in this version."""
        tag = f"{p.prefix}-v{'.'.join(map(str, version))}"
        ref = f"refs/public/{tag}"
        if self.h.run_cmd(["git", "for-each-ref", ref], cwd=self.source).stdout == "":
            # git stops with "shallow file has changed since we read it" if another git process writes that file at the
            # same moment. The fetch changes nothing else, so it can run again.
            for last in (False, False, True):
                if self.h.run_cmd(["git", "fetch", "-q", "--depth", "1", "--no-tags", self.url, f"refs/tags/{tag}:{ref}"], cwd=self.source, check=last).returncode == 0:
                    break
                time.sleep(2)
        commit = self.h.run_cmd(["git", "rev-parse", f"{ref}^{{commit}}"], cwd=self.source).stdout.strip()
        old = Package(self.h.run_cmd(["git", "show", f"{commit}:{p.folder}/quickpack.yaml"], cwd=self.source).stdout, p.folder)
        old.commit = commit
        return old

    def lowest(self, p: Package, packages: dict[str, Package]) -> list[Package]:
        """Everything that `p` needs, each in the lowest version that all the others allow. One that is not
        public yet comes from the last commit."""
        ranges: dict[str, set[Version]] = {}
        while True:
            seen: dict[str, set[Version]] = {}
            chosen: dict[str, Package] = {}
            todo = [p]
            while todo:
                for name, lowest in read_ranges(todo.pop().text).items():
                    seen.setdefault(name, set()).add(lowest)
                    if name in chosen or name == p.name:
                        continue
                    local, known = packages[name], ranges.get(name, set()) | seen[name]
                    own = parse_version(local.version)
                    fitting = [v for v in {*self.versions(local), own} if all(fits(v, r) for r in known)]
                    assert fitting, f"{p.name} needs {name}, but no version fits all of {sorted(known)}"
                    chosen[name] = local if min(fitting) == own else self.package(local, min(fitting))
                    todo.append(chosen[name])
            if all(fits(parse_version(c.version), r) for name, c in chosen.items() for r in seen[name]):
                return list(chosen.values())
            # A range that was read later needs a newer version, so choose again and know it from the start.
            for name, found in seen.items():
                ranges.setdefault(name, set()).update(found)


def with_lowest_versions(h, work: Path, source: Path, packages: list[Package], tested: list[Package]) -> list[tuple[Package, Path, list[dict]]]:
    """The packages of `tested` that have another build with the lowest versions, each with its releases."""
    public, by_name, found = Public(h, source), {p.name: p for p in packages}, []
    for p in tested:
        lowest = public.lowest(p, by_name)
        older = [f"{q.name} {q.version}" for q in lowest if q is not by_name[q.name]]
        if not older:
            continue
        again = copy.copy(p)
        again.label += f" with {', '.join(sorted(older))}"
        found.append((again, *make_releases(h, work / "lowest" / p.name, source, [p, *lowest])))
    return found


def make_releases(h, work: Path, source: Path, packages: list[Package]) -> tuple[Path, list[dict]]:
    """A copy of the repository `source` with a signed tag for each package, and the folders of the releases."""
    key, bare = str(source.parent / "key"), work / "quicksilver.git"
    h.run_cmd(["git", "clone", "-q", "--bare", "--no-tags", str(source), str(bare)])
    for name, value in (("user.name", "fixture"), ("user.email", "fixture@example.invalid"), ("gpg.format", "ssh"), ("user.signingkey", key)):
        h.run_cmd(["git", "config", name, value], cwd=bare)
    releases = []
    for p in packages:
        if p.commit:
            ref = f"refs/public/{p.tag}"
            h.run_cmd(["git", "fetch", "-q", "--depth", "1", "--no-tags", f"file://{source}", f"{ref}:{ref}"], cwd=bare)
        commit = p.commit or h.run_cmd(["git", "rev-parse", "HEAD"], cwd=ROOT).stdout.strip()
        h.run_cmd(["git", "tag", "-s", "-m", p.tag, p.tag, commit], cwd=bare)
        # As `qpk publish` packs it: the folder of the package, with the license of the repository.
        stage, folder = work / "stage" / p.name, work / "releases" / p.tag
        stage.mkdir(parents=True)
        folder.mkdir(parents=True)
        h.run_cmd(["git", "archive", "-o", f"{stage}.tar", f"{commit}:{p.folder}"], cwd=source)
        h.run_cmd(["tar", "-xf", f"{stage}.tar", "-C", str(stage)])
        shutil.copyfile(ROOT / "LICENSE", stage / "LICENSE")
        archive = f"{p.name}-{p.version}-source.tar.gz"
        h.pack_deterministic_tar_gz(str(stage), str(folder / archive))
        h.sign_release_dir(str(folder), key, {
            "schema": 1, "package": p.name, "version": p.version, "tag": p.tag, "commit": commit,
            "source_archive": archive, "source_layout": "package_root",
            "assets": [{"name": archive, "sha256": h.sha256_file(str(folder / archive)), "kind": "source"}],
        })
        releases.append({"tag": p.tag, "commit": commit, "dir": str(folder)})
    return bare, releases


def write_project(app: Path, p: Package) -> None:
    app.mkdir(parents=True)
    section = SECTIONS[p.kind]
    shutil.copy(ROOT / "LICENSE", app / "LICENSE")
    (app / "quickpack.yaml").write_text(
        f"package:\n  name: app\n  version: 0.1.0\n  license: Apache-2.0\n{section}:\n  {p.name}:\n    source: github\n{p.entry}"
    )
    (app / "build.zig.zon").write_text(zon("app", f'.package = .{{ .path = ".quickpack/{section}/{p.name}" }}'))
    build, program = BUILD.replace("MODULE", MODULES.get(p.name, p.name.replace("-", "_"))), MAIN
    if p.name in KERNEL_FILES:
        build = re.sub(r'exe\.root_module\.addImport\("package".*', FILES_LINE, build)
        build = build.replace('b.dependency("package", .{ .target = target, .optimize = optimize })', 'b.dependency("package", .{})')
        program = FILES_MAIN
    (app / "build.zig").write_text(build)
    (app / "main.zig").write_text(program)


def check(qpk: str, offline: list[str], bare: Path, port: int, work: Path, p: Package) -> tuple[bool, str]:
    # No comma: clang takes one in a path after -Wl as the end of the path.
    # Cut, with a hash: the label names every older package, and a file name has 255 bytes at most.
    name = p.label.replace(",", "").replace(" ", "-")
    user = work / "users" / f"{name[:60]}-{hashlib.sha256(name.encode()).hexdigest()[:8]}"
    app, home = user / "app", user / "home"
    home.mkdir(parents=True)
    write_project(app, p)
    drop = ("QUICKSILVER_ENDPOINT", "QPK_ENDPOINT", "GH_TOKEN", "GITHUB_TOKEN")
    env = {k: v for k, v in os.environ.items() if k not in drop}
    env.setdefault("ZIG_GLOBAL_CACHE_DIR", str(Path(env.get("XDG_CACHE_HOME") or Path.home() / ".cache") / "zig"))
    env.update(
        HOME=str(home), QUICKPACK_HOME=str(home), QPK_GITHUB_API_URL=f"http://127.0.0.1:{port}",
        GIT_CONFIG_COUNT="1", GIT_CONFIG_KEY_0=f"url.file://{bare}.insteadOf", GIT_CONFIG_VALUE_0=f"https://github.com/{SLUG}.git",
    )
    if p.repository:
        slug, folder = p.repository
        env.update(GIT_CONFIG_COUNT="2", GIT_CONFIG_KEY_1=f"url.file://{folder}.insteadOf", GIT_CONFIG_VALUE_1=f"https://github.com/{slug}.git")
    endpoint = ("--endpoint", "metal" if p.kind == "kernel" else "cpu")
    steps = [[qpk, *step, *endpoint] for step in (("lock",), ("approve",), ("install",), ("install", "--frozen"))]
    if p.build:
        # qpk needs the network for its install, so its command runs once more in a copy of the installed packages.
        steps.append(["sh", "-c", f"cp -R .quickpack ../again && chmod -R u+w ../again && cd ../again/{SECTIONS[p.kind]}/{p.name} && rm -rf zig-out && {p.build}"])
    command = COMMANDS.get(p.name)
    if command:
        steps.append([str(user / "again" / SECTIONS[p.kind] / p.name / "zig-out/bin" / command), "--version"])
    else:
        steps += [["zig", "build"], [str(app / "zig-out/bin/app")]]
    for cmd in steps:
        alone = cmd[0] in ("sh", "zig")
        try:
            r = subprocess.run([*(offline if alone else []), *cmd], cwd=app, env=env, capture_output=True, text=True, timeout=900)
        except subprocess.TimeoutExpired as late:
            return False, f"FAIL: {p.label}: {Path(cmd[0]).name} {' '.join(cmd[1:])}: stopped after {late.timeout:.0f} seconds"
        text = (r.stdout + r.stderr).strip()
        if r.returncode == 0:
            # `qpk lock` writes a lock without builds, and --frozen does what the lock says. So only a plain install builds.
            # A project does not build a command: only an install for the user does.
            if p.build and not command and cmd[1:2] == ["install"] and "--frozen" not in cmd and f"qpk: building '{p.name}'" not in text:
                return False, f"FAIL: {p.label}: qpk {' '.join(cmd[1:])} did not build it"
            continue
        known = BROKEN.get(p.name)
        if known and cmd[0] == "zig" and known in text:
            return True, f"KNOWN: {p.name} does not build in another repository yet: {known}"
        lines = "\n".join("    " + line for line in text.splitlines()[-30:])
        return False, f"FAIL: {p.label}: {Path(cmd[0]).name} {' '.join(cmd[1:])}: exit {r.returncode}\n{lines}"
    if p.name in BROKEN:
        return False, f"FAIL: {p.name} builds now. Remove its row in BROKEN"
    notes = ("" if p.published else " (publish: false)") + ("" if offline else " (the network was not taken away)")
    return True, f"PASS: {p.label}: {(r.stderr + r.stdout).strip()}{notes}"


def main() -> int:
    h = load_helpers()
    # The user's git config (hooks, signing program) must not reach the test's repositories.
    os.environ["GIT_CONFIG_GLOBAL"] = "/dev/null"
    os.environ["GIT_CONFIG_NOSYSTEM"] = "1"
    # Else git leaves a process behind that tidies the repository while the next command uses it.
    os.environ.update(GIT_CONFIG_COUNT="2", GIT_CONFIG_KEY_0="maintenance.auto", GIT_CONFIG_VALUE_0="false", GIT_CONFIG_KEY_1="gc.auto", GIT_CONFIG_VALUE_1="0")
    packages, wanted, old_qpk = read_packages(h), sys.argv[1:], None
    if wanted[:1] == ["--qpk"]:
        old_qpk, wanted = wanted[1], wanted[2:]
    if wanted == ["--all"]:
        wanted = [p.name for p in packages]
    unknown = (set(wanted) | set(BROKEN) | set(MODULES) | KERNEL_FILES) - {p.name for p in packages}
    assert not unknown, f"no library with a build of its own has the name: {', '.join(sorted(unknown))}"
    print(f"test-qpk-other-repository: commit {h.run_cmd(['git', 'rev-parse', 'HEAD'], cwd=ROOT).stdout.strip()}", flush=True)
    work = Path(tempfile.mkdtemp(prefix="qpk-other-repository.")).resolve()
    servers = []
    try:
        h.run_cmd(["ssh-keygen", "-q", "-t", "ed25519", "-N", "", "-f", str(work / "key")])
        qpk_source = ROOT
        if old_qpk:
            # Users of an older qpk install the new releases too.
            qpk_source = work / "old-qpk"
            h.run_cmd(["git", "clone", "-q", "--depth", "1", "--branch", old_qpk, f"https://github.com/{SLUG}.git", str(qpk_source)])
            print(f"NOTE: the packages are installed by {old_qpk}", flush=True)
        h.run_cmd(["zig", "build", "qpk", "-Dprecompile-metal=false", f"-Dtest-release-key={h.public_key(str(work / 'key'))}",
                   "--prefix", str(work / "tk")], cwd=qpk_source)
        source = work / "source.git"
        h.run_cmd(["git", "clone", "-q", "--bare", "--no-tags", str(ROOT), str(source)])

        def serve(folder: Path, bare: Path, releases: list[dict]) -> int:
            servers.append(h.start_local_release_server(str(folder / "releases"), {SLUG: releases}, {SLUG: str(bare)}))
            return servers[-1].server_port

        bare, releases = make_releases(h, work, source, packages)
        port = serve(work, bare, releases)
        # Metal kernels need a Mac.
        tested = [p for p in packages if (p.name in wanted if wanted else p.published) and (p.kind != "kernel" or platform.system() == "Darwin")]
        assert tested, "no package to test"
        runs = [(p, bare, port) for p in tested]
        for p, its_bare, its_releases in with_lowest_versions(h, work, source, packages, tested):
            runs.append((p, its_bare, serve(work / "lowest" / p.name, its_bare, its_releases)))
        runs += [(p, bare, port) for p in packages_at_the_top(h, work, packages)]
        # At most three at a time, because each one starts a build.
        offline = without_network()
        with ThreadPoolExecutor(3) as pool:
            results = list(pool.map(lambda run: check(str(work / "tk/bin/qpk"), offline, run[1], run[2], work, run[0]), runs))
    finally:
        for srv in servers:
            srv.shutdown()
            srv.server_close()
        subprocess.run(["chmod", "-R", "u+rwx", str(work)], check=False, stderr=subprocess.DEVNULL)
        shutil.rmtree(work, ignore_errors=True)
    for _, line in sorted(results, key=lambda result: not result[0]):
        print(line)
    failed = sum(not ok for ok, _ in results)
    print(f"test-qpk-other-repository: {len(results)} builds, {failed} failed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
