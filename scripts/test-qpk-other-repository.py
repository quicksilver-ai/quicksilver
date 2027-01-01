#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""A project in another repository installs each of our libraries with qpk, builds a small program with it, and runs it (#1291).

`qpk publish --check` looks at a package inside our repository, where its neighbours are always there. Here
each library comes from a local release that a test key signs, with the files of the last commit and no
ready-built archive. The project uses only `qpk lock`, `qpk approve`, `qpk install` and `zig build`, and its
own `zig build` has no network.
Usage: test-qpk-other-repository.py [--all | package ...]
Without a name it tests the packages that are published. --all, or a name, also tests one with `publish: false`:
it must pass here before it gets its first release.
Needs Zig (also to build a qpk that knows the test key), git, and the network for the code that quicktok
takes from another repository.
"""

from concurrent.futures import ThreadPoolExecutor
import importlib.util
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys
import tempfile
import zlib

ROOT = Path(__file__).resolve().parent.parent
SLUG = "quicksilver-ai/quicksilver"
# The commands have install tests of their own: test-qpk-installer.sh and test-qsrv-install.py.
COMMANDS = {"quickpack", "quickserve"}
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
        # The name on GitHub and the folder of a repository other than ours.
        self.repository: "tuple[str, str] | None" = None
        # How a project asks for it. qpk gives a package with `standalone: false` only as source.
        self.entry = f"    repo: {SLUG}\n    subdir: {folder}\n    version: \"^{self.version}\"\n"
        if fields.get("standalone") == "false":
            self.entry += "    source_only: true\n"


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
    const mod = b.addModule("top", .{ .root_source_file = b.path("root.zig"), .target = args.target, .optimize = args.optimize });
    mod.addImport("qsyaml", qsyaml);
    b.getInstallStep().dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = mod })).step);
}
"""


def packages_at_the_top(h, work: Path, qsyaml: Package) -> list[Package]:
    """A package at the top of a third repository that uses one of ours: once as source, once with a build by qpk."""
    folder = work / "top"
    folder.mkdir()
    manifest = f"package:\n  name: top\n  version: 0.1.0\n  kind: lib\n  license: Apache-2.0\nlibs:\n  qsyaml:\n    source: github\n{qsyaml.entry}"
    (folder / "quickpack.yaml").write_text(manifest)
    (folder / "build.zig.zon").write_text(zon("top", '.qsyaml = .{ .path = "../qsyaml" }, .own_qsyaml = .{ .path = ".quickpack/libs/qsyaml" }'))
    (folder / "build.zig").write_text(TOP_BUILD)
    (folder / "root.zig").write_text('pub const yaml = @import("qsyaml");\n\ntest {\n    _ = yaml;\n}\n')
    shutil.copy(ROOT / "LICENSE", folder / "LICENSE")
    ident = ["-c", "user.name=fixture", "-c", "user.email=fixture@example.invalid", "-c", "commit.gpgsign=false"]
    h.run_cmd(["git", "init", "-q", "-b", "main"], cwd=folder)
    h.run_cmd(["git", "add", "-A"], cwd=folder)
    h.run_cmd(["git", *ident, "commit", "-qm", "one"], cwd=folder)
    commit = h.run_cmd(["git", "rev-parse", "HEAD"], cwd=folder).stdout.strip()
    found = []
    for how, line in (("as source", "source_only: true"), ("built by qpk", 'build: "zig build && rm -rf zig-out .zig-cache"')):
        p = Package(manifest, "")
        p.label, p.repository = f"a package at the top of its repository, {how}", ("acme/top", str(folder))
        p.entry = f"    repo: acme/top\n    rev: {commit}\n    {line}\n"
        found.append(p)
    return found


def read_packages(h) -> list[Package]:
    """The libraries that have a build of their own."""
    names = set(h.run_cmd(["git", "ls-tree", "-r", "--name-only", "HEAD", "packages"], cwd=ROOT).stdout.splitlines())
    found = []
    for name in sorted(names):
        folder = name.removesuffix("/quickpack.yaml")
        if folder != name and f"{folder}/build.zig.zon" in names:
            package = Package(h.run_cmd(["git", "show", f"HEAD:{name}"], cwd=ROOT).stdout, folder)
            if package.name not in COMMANDS:
                found.append(package)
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
    print("NOTE: this machine cannot take the network away from `zig build`, so that is not tested")
    return []


def make_releases(h, work: Path, packages: list[Package]) -> tuple[Path, list[dict]]:
    """A copy of this repository with a signed tag for each package, and the folders of the releases."""
    key, bare = str(work / "key"), work / "quicksilver.git"
    h.run_cmd(["git", "clone", "-q", "--bare", "--no-tags", str(ROOT), str(bare)])
    commit = h.run_cmd(["git", "rev-parse", "HEAD"], cwd=ROOT).stdout.strip()
    for name, value in (("user.name", "fixture"), ("user.email", "fixture@example.invalid"), ("gpg.format", "ssh"), ("user.signingkey", key)):
        h.run_cmd(["git", "config", name, value], cwd=bare)
    releases = []
    for p in packages:
        h.run_cmd(["git", "tag", "-s", "-m", p.tag, p.tag, commit], cwd=bare)
        # As `qpk publish` packs it: the folder of the package, with the license of the repository.
        stage, folder = work / "stage" / p.name, work / "releases" / p.tag
        stage.mkdir(parents=True)
        folder.mkdir(parents=True)
        h.run_cmd(["git", "archive", "-o", f"{stage}.tar", f"HEAD:{p.folder}"], cwd=ROOT)
        h.run_cmd(["tar", "-xf", f"{stage}.tar", "-C", str(stage)])
        shutil.copyfile(ROOT / "LICENSE", stage / "LICENSE")
        source = f"{p.name}-{p.version}-source.tar.gz"
        h.pack_deterministic_tar_gz(str(stage), str(folder / source))
        h.sign_release_dir(str(folder), key, {
            "schema": 1, "package": p.name, "version": p.version, "tag": p.tag, "commit": commit,
            "source_archive": source, "source_layout": "package_root",
            "assets": [{"name": source, "sha256": h.sha256_file(str(folder / source)), "kind": "source"}],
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
    user = work / "users" / p.label.replace(" ", "-")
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
    for cmd in [*steps, ["zig", "build"], [str(app / "zig-out/bin/app")]]:
        r = subprocess.run([*(offline if cmd[0] == "zig" else []), *cmd], cwd=app, env=env, capture_output=True, text=True, timeout=900)
        if r.returncode == 0:
            continue
        text = (r.stdout + r.stderr).strip()
        known = BROKEN.get(p.name)
        if known and cmd[0] == "zig" and known in text:
            return True, f"KNOWN: {p.name} does not build in another repository yet: {known}"
        lines = "\n".join("    " + line for line in text.splitlines()[-30:])
        return False, f"FAIL: {p.label}: {Path(cmd[0]).name} {' '.join(cmd[1:])}: exit {r.returncode}\n{lines}"
    if p.name in BROKEN:
        return False, f"FAIL: {p.name} builds now. Remove its row in BROKEN"
    notes = ("" if p.published else " (publish: false)") + ("" if offline else " (the network was not taken away)")
    return True, f"PASS: {p.label}: {r.stderr.strip()}{notes}"


def main() -> int:
    h = load_helpers()
    # The user's git config (hooks, signing program) must not reach the test's repositories.
    os.environ["GIT_CONFIG_GLOBAL"] = "/dev/null"
    os.environ["GIT_CONFIG_NOSYSTEM"] = "1"
    packages, wanted = read_packages(h), sys.argv[1:]
    if wanted == ["--all"]:
        wanted = [p.name for p in packages]
    unknown = (set(wanted) | set(BROKEN) | set(MODULES) | KERNEL_FILES) - {p.name for p in packages}
    assert not unknown, f"no library with a build of its own has the name: {', '.join(sorted(unknown))}"
    print(f"test-qpk-other-repository: commit {h.run_cmd(['git', 'rev-parse', 'HEAD'], cwd=ROOT).stdout.strip()}", flush=True)
    work = Path(tempfile.mkdtemp(prefix="qpk-other-repository.")).resolve()
    srv = None
    try:
        h.run_cmd(["ssh-keygen", "-q", "-t", "ed25519", "-N", "", "-f", str(work / "key")])
        h.run_cmd(["zig", "build", "qpk", "-Dprecompile-metal=false", f"-Dtest-release-key={h.public_key(str(work / 'key'))}",
                   "--prefix", str(work / "tk")], cwd=ROOT)
        bare, releases = make_releases(h, work, packages)
        srv = h.start_local_release_server(str(work / "releases"), {SLUG: releases}, {SLUG: str(bare)})
        # Metal kernels need a Mac.
        tested = [p for p in packages if (p.name in wanted if wanted else p.published) and (p.kind != "kernel" or platform.system() == "Darwin")]
        assert tested, "no package to test"
        tested += packages_at_the_top(h, work, next(p for p in packages if p.name == "qsyaml"))
        # At most three at a time, because each one starts a build.
        offline = without_network()
        with ThreadPoolExecutor(3) as pool:
            results = list(pool.map(lambda p: check(str(work / "tk/bin/qpk"), offline, bare, srv.server_port, work, p), tested))
    finally:
        if srv is not None:
            srv.shutdown()
            srv.server_close()
        subprocess.run(["chmod", "-R", "u+rwx", str(work)], check=False, stderr=subprocess.DEVNULL)
        shutil.rmtree(work, ignore_errors=True)
    for _, line in sorted(results, key=lambda result: not result[0]):
        print(line)
    failed = sum(not ok for ok, _ in results)
    print(f"test-qpk-other-repository: {len(results)} packages, {failed} failed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
