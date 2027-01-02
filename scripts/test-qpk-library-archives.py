#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Releases of library packages with a ready-built archive, before the first real one (#1641).

The archives come from scripts/package-library.sh, the releases are on this machine and a test key signs them.

With a qpk that knows the test key, from --qpk-source:
  (a) without Zig and without a compiler, each library is installed ready-built, and loads;
  (b) a Zig project takes each library ready-built, and compiles it. So does a project that takes quickgroup-common,
      which has no archive and compiles quickdevice, which has one.
With the public qpk of --old-qpk, which does not know archives of libraries. It trusts no test key for
quicksilver-ai, so there all our packages come from another publisher, whom the user trusts:
  (c) it takes the source, builds it, and the same Zig project compiles;
  (d) without the key `library` in release.json it stops. This shows that (c) tests the right thing.
One lock on two computers. An install ends with the library or with a stop that names the package. After each install
the library loads, `qpk verify` passes, and a second install with --frozen changes nothing:
  (f) the new qpk locks the ready-built library, and the old one installs from this lock, plain and with --frozen;
  (g) the old qpk locks the source, and the new one installs from this lock, plain and with --frozen;
  (h) the new qpk installs with --frozen where the release has no archive for the computer: it builds the library if the
      lock comes from an install, and stops if the lock comes from `qpk lock` alone. With an archive each
      lock is enough, also without Zig.
An archive for newer processors, only on Linux x86_64 and only if --tests names it (#2449):
  (i) the archive of quickbatch says `min_cpu: x86_64_v3`. A computer of that level takes it, and one below takes the
      source and says why, also from the lock of the first one. --old-qpk does not know the key and takes the source.
      The level comes from QPK_TEST_X86_LEVEL, which only the qpk of `zig build fault-cli` reads.
Without archives:
  (e) the public qpk of --old-qpk installs each package of --source from its source, and a Zig project compiles it.

  test-qpk-library-archives.py --packages DIR --archives DIR --zig ZIG [--qpk-source DIR] [--old-qpk X.Y.Z] [--tests abcdfgh]
                               [--side-by-side]
  test-qpk-library-archives.py --packages DIR --zig ZIG --old-qpk X.Y.Z --source NAME...
"""

import argparse
import copy
import importlib.util
import json
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys
import tempfile

OFFICIAL, OTHER = "quicksilver-ai/quicksilver", "acme/tools"


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


ready = load(Path(__file__).with_name("test-qpk-ready-built.py"), "ready_built")
record = ready.record


def add_archives(h, folder, archives, key, manifest, drop=(), newer_processor=""):
    """Adds the archives of its version to one release, as `qpk publish --asset` does, and signs it again. qpk wants
    the same quickpack.yaml in all archives of a release, so each one gets the manifest of this publisher. The archive
    of the package `newer_processor` gets `min_cpu`."""
    release = json.loads((folder / "release.json").read_text())
    prefix = release["tag"].removesuffix(f"-v{release['version']}")
    for meta in sorted(archives.glob(f"{prefix}-{release['version']}-*.meta.json")):
        asset = json.loads(meta.read_text())
        with tempfile.TemporaryDirectory() as stage:
            h.run_cmd(["tar", "-xzf", str(archives / asset["name"]), "-C", stage])
            inside = Path(stage, "quickpack.yaml")
            if inside.read_bytes() == manifest.read_bytes():
                shutil.copyfile(archives / asset["name"], folder / asset["name"])
            else:
                shutil.copyfile(manifest, inside)
                h.pack_deterministic_tar_gz(stage, str(folder / asset["name"]))
                asset["sha256"] = h.sha256_file(str(folder / asset["name"]))
        if release["package"] == newer_processor:
            asset["min_cpu"] = "x86_64_v3"
        release["assets"].append({**{k: v for k, v in asset.items() if k not in ("toolchain", *drop)}, "kind": "prebuilt"})
    assert len(release["assets"]) > 1, f"no archive for {release['tag']} in {archives}"
    sign_again(h, folder, key, release)


def sign_again(h, folder, key, release):
    for name in ("SHA256SUMS", "SHA256SUMS.sig"):
        (folder / name).unlink()
    h.sign_release_dir(str(folder), key, release)


def parse():
    parser = argparse.ArgumentParser()
    for name in ("--packages", "--zig"):
        parser.add_argument(name, required=True, type=os.path.abspath)
    parser.add_argument("--archives", type=os.path.abspath)
    parser.add_argument("--qpk-source", type=os.path.abspath)
    parser.add_argument("--old-qpk")
    parser.add_argument("--tests", default="abcdfgh")
    parser.add_argument("--source", nargs="+", default=[])
    parser.add_argument("--side-by-side", action="store_true", help="runs the groups ab, cd, f, g, h and i at the same time")
    args = parser.parse_args()
    if args.source and not args.old_qpk or not args.source and not args.archives:
        parser.error("give --archives, or --source with --old-qpk")
    tests = set("e" if args.source else args.tests)
    missing = tests & set(("" if args.qpk_source else "abfghi") + ("" if args.old_qpk else "cdfgi"))
    # The default is every test that these arguments allow.
    if missing and args.tests != parser.get_default("tests"):
        parser.error(f"the tests {''.join(sorted(missing))} need --qpk-source or --old-qpk")
    args.tests = tests - missing
    if not args.tests:
        parser.error("give --qpk-source or --old-qpk")
    if "i" in args.tests and (platform.system(), platform.machine()) != ("Linux", "x86_64"):
        print("NOTE: this is not Linux x86_64, so test (i) does not run")
        args.tests.discard("i")
        if not args.tests:
            sys.exit(0)
    return args


def side_by_side(args):
    """One process for each group of tests. Prints their output one after the other, and returns the exit code."""
    given = [f"--{name.replace('_', '-')}={value}" for name in ("packages", "zig", "archives", "qpk_source", "old_qpk")
             if (value := getattr(args, name))]
    groups = ["".join(sorted(args.tests & set(group))) for group in ("ab", "cd", "f", "g", "h", "i")]
    runs, red = [], []
    with tempfile.TemporaryDirectory() as logs:
        try:
            for group in filter(None, groups):
                with open(Path(logs, group), "wb") as log:
                    command = [sys.executable, os.path.abspath(__file__), *given, "--tests", group]
                    runs.append((group, subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)))
            for group, run in runs:
                if run.wait() != 0:
                    red.append(group)
                print(f"===== tests {group}", flush=True)
                print(Path(logs, group).read_text(errors="replace"), flush=True)
        finally:
            for _, run in runs:
                if run.poll() is None:
                    run.terminate()
                    run.wait()
    print(f"ALL {'FAIL: ' + ' '.join(red) if red else 'PASS'}", flush=True)
    return 1 if red else 0


def main():
    args = parse()
    if args.side_by_side:
        sys.exit(side_by_side(args))
    tests = args.tests
    os.environ["GIT_CONFIG_GLOBAL"] = "/dev/null"
    os.environ["GIT_CONFIG_NOSYSTEM"] = "1"
    # Its ROOT is the checkout with the packages.
    other = load(Path(args.packages) / "scripts/test-qpk-other-repository.py", "other_repository")
    h = other.load_helpers()
    work = Path(tempfile.mkdtemp(prefix="qpk-library-archives.")).resolve()
    servers, published = [], {}
    try:
        key = str(work / "key")
        h.run_cmd(["ssh-keygen", "-q", "-t", "ed25519", "-N", "", "-f", key])
        packages = {p.name: p for p in other.read_packages(h)}
        libraries = h.run_cmd(["bash", f"{args.packages}/scripts/package-library.sh", "--list"]).stdout.split() if args.archives else []
        offline = " ".join(f"'{word}'" for word in other.without_network())

        def publish(name, slug, **how):
            """Releases of all packages in the checkout other.ROOT, the libraries with their archives. Returns what a
            user needs to reach them."""
            source = work / f"{name}-source.git"
            h.run_cmd(["git", "clone", "-q", "--bare", "--no-tags", str(other.ROOT), str(source)])
            bare, releases = other.make_releases(h, work / name, source, list(packages.values()))
            folders = {packages[library].tag: packages[library].folder for library in libraries}
            for release in releases:
                if folder := folders.get(release["tag"]):
                    manifest = Path(other.ROOT, folder, "quickpack.yaml")
                    add_archives(h, Path(release["dir"]), Path(args.archives), key, manifest, **how)
            published[name] = bare, releases
            return serve(name, slug)

        def for_the_other_processor(name, slug):
            """The same releases, byte for byte, as a computer with the other processor sees them: every archive is for
            this one."""
            bare, releases = published[name]
            there = f"{name}-elsewhere"
            shutil.copytree(work / name / "releases", work / there / "releases")
            copies = [{**release, "dir": str(work / there / "releases" / release["tag"])} for release in releases]
            for folder in (Path(each["dir"]) for each in copies):
                release = json.loads((folder / "release.json").read_text())
                archives = [asset for asset in release["assets"] if asset["kind"] == "prebuilt"]
                for asset in archives:
                    asset["arch"] = {"arm64": "x86_64", "x86_64": "arm64"}[asset["arch"]]
                if archives:
                    sign_again(h, folder, key, release)
            published[there] = bare, copies
            return serve(there, slug)

        def serve(name, slug):
            bare, releases = published[name]
            server = h.start_local_release_server(str(work / name / "releases"), {slug: releases}, {slug: str(bare)})
            servers.append(server)
            return slug, {
                "QPK_GITHUB_API_URL": f"http://127.0.0.1:{server.server_port}", "GIT_CONFIG_NOSYSTEM": "1", "GIT_CONFIG_COUNT": "1",
                "GIT_CONFIG_KEY_0": f"url.file://{bare}.insteadOf", "GIT_CONFIG_VALUE_0": f"https://github.com/{slug}.git",
                # One cache for the `zig build` of all users, because an empty one costs more than a minute. A build that qpk runs does not see it.
                "ZIG_GLOBAL_CACHE_DIR": str(work / "zig-cache"),
            }

        def user(name, package, place, **how):
            """A user with a project that takes this package from this publisher."""
            slug, env = place
            found = ready.User(work / "users", name, env=env, **how)
            p = copy.copy(packages[package])
            p.entry = p.entry.replace(f"repo: {OFFICIAL}", f"repo: {slug}")
            shutil.rmtree(found.project)
            other.write_project(found.project, p)
            return found

        def installs(who, command, want, refuse=()):
            """Installs with every approval."""
            who.run("qpk approve --endpoint cpu")
            rc, text = who.run(command)
            record(f"{who.name}: {command}", rc == 0, f"exit {rc}")
            for line in want:
                record(f"{who.name}: qpk says '{line}'", line in text)
            for line in refuse:
                record(f"{who.name}: qpk does not say '{line}'", line not in text)
            return rc == 0

        def builds(who):
            """Builds the Zig project without a network, and runs it."""
            if who.check(f"{offline} zig build"):
                who.check("zig-out/bin/app")

        def compiles(who, want, refuse=()):
            if who.check("qpk lock --endpoint cpu") and installs(who, "qpk install --endpoint cpu", want, refuse):
                builds(who)

        def copy_lock(writer, reader):
            for file in ("quickpack.yaml", "quickpack.lock"):
                shutil.copyfile(writer.project / file, reader.project / file)

        def holds(who, name):
            """After an install from the lock of somebody else."""
            lock = who.project / "quickpack.lock"
            who.use(name)
            who.check("qpk verify --endpoint cpu")
            before = lock.read_bytes()
            who.check("qpk install --endpoint cpu --frozen")
            record(f"{who.name}: the second install changes nothing in quickpack.lock", lock.read_bytes() == before)
            who.use(name)
            who.check("qpk verify --endpoint cpu")
            builds(who)

        def stops(who, command):
            """The install must name a library that is not there. Lines about the download name every package."""
            rc, text = who.run(command)
            other_lines = [line for line in text.splitlines() if not re.match(
                r"qpk: (device |installing |installed |[\w.-]+: (using|no ready-built|ready-built for))", line)]
            named = any(re.search(rf"\b{name}\b", line) for line in other_lines for name in libraries)
            record(f"{who.name}: {command} stops and names the package", rc != 0 and "NotBuilt" in text and named, f"exit {rc}")

        def from_source(name):
            return [f"qpk: {name}: no ready-built package for this machine: using the source archive", f"qpk: building '{name}'"]

        new = {"path": str(work / "qpk/bin")}
        if tests & set("abfgh"):
            h.run_cmd([args.zig, "build", "qpk", "-Dprecompile-metal=false", f"-Dtest-release-key={h.public_key(key)}",
                       "--prefix", str(work / "qpk")], cwd=args.qpk_source)
        if tests & set("ab"):
            place = publish("official", OFFICIAL)
            for name in libraries:
                if "a" in tests:
                    a = user(f"a-{name}", name, place, **new)
                    if a.check("qpk lock") and a.install("qpk install", name):
                        a.check("qpk verify")
                        a.use(name)
                if "b" in tests:
                    b = user(f"b-{name}", name, place, zig=args.zig, **new)
                    also = ["qpk: quickdevice: ready-built for "] if "\n  quickdevice:\n" in packages[name].text else []
                    compiles(b, [f"qpk: {name}: ready-built for ", *also])
            if "b" in tests:
                b = user("b-quickgroup-common", "quickgroup-common", place, zig=args.zig, **new)
                compiles(b, ["qpk: quickdevice: ready-built for "])

        if tests & set("cdefghi"):
            # qpk puts a dependency beside a package for its build only if both are from one repository.
            fork = work / "fork"
            h.run_cmd(["git", "clone", "-q", "--no-tags", args.packages, str(fork)])
            for manifest in fork.glob("packages/**/quickpack.yaml"):
                manifest.write_text(manifest.read_text().replace(f"repo: {OFFICIAL}\n", f"repo: {OTHER}\n"))
            h.run_cmd(["git", "-c", "user.name=fixture", "-c", "user.email=fixture@example.invalid", "-c", "commit.gpgsign=false",
                       "commit", "-qam", "Another publisher"], cwd=fork)
            other.ROOT = fork
            trust = f"qpk trust add acme '{h.public_key(key)}'"
            old = {"version": args.old_qpk}
            place = publish("other", OTHER)

            def acme(name, package, where=place, **how):
                """A user who trusts the other publisher, or None."""
                found = user(name, package, where, zig=args.zig, **how)
                return found if found.ready and found.check(trust) else None

            for name in libraries if "c" in tests else ():
                if c := acme(f"c-{name}", name, **old):
                    compiles(c, from_source(name), [f"qpk: {name}: ready-built for "])
            if "d" in tests and (d := acme("d-quickengine", "quickengine", publish("without-key", OTHER, drop=("library",)), **old)):
                rc, text = d.run("qpk lock --endpoint cpu")
                refused = re.search(r"prebuilt binaries count \(1\) does not match manifest allowlist \(0\)", text)
                record("d-quickengine: without the key, the old qpk stops", rc != 0 and bool(refused), f"exit {rc}")
            for name in args.source:
                if e := acme(f"e-{name}", name, **old):
                    library = re.search(r"(?m)^    library: ", packages[name].text)
                    compiles(e, [f"qpk: building '{name}'"] if library else [])
                    if library and any(e.project.glob(f".quickpack/*/{name}/zig-out")):
                        e.use(name)

            # quickbatch has a dependency with an archive of its own.
            for test, first, second in (("f", new, old), ("g", old, new)):
                for name in ("quickengine", "quickbatch") if test in tests else ():
                    writer = acme(f"{test}-{name}-writer", name, **first)
                    if not writer:
                        continue
                    ready_built = [f"qpk: {name}: ready-built for "]
                    compiles(writer, ready_built if test == "f" else from_source(name))
                    writer.run(f"grep -A 20 '^      {name}:$' quickpack.lock")
                    if not (writer.project / "quickpack.lock").exists():
                        continue
                    for how in ("", "--frozen"):
                        reader = acme(f"{test}-{name}-reader{how}", name, **second)
                        if not reader:
                            continue
                        copy_lock(writer, reader)
                        # The lock of the old qpk also says `archive_kind: prebuilt` for a package that it built. So the new
                        # one may take either archive, and the log shows which. Both have the same source files.
                        want, refuse = ([f"qpk: building '{name}'"], ready_built) if test == "f" else ([], [])
                        if installs(reader, f"qpk install --endpoint cpu {how}".strip(), want, refuse):
                            same = (reader.project / "quickpack.lock").read_bytes() == (writer.project / "quickpack.lock").read_bytes()
                            print(f"          NOTE {reader.name}: quickpack.lock is {'the same' if same else 'changed'}", flush=True)
                            holds(reader, name)

            if "h" in tests:
                elsewhere, frozen = for_the_other_processor("other", OTHER),"qpk install --endpoint cpu --frozen"
                for name in ("quickengine", "quickbatch"):
                    ready_built, building = f"qpk: {name}: ready-built for ", f"qpk: building '{name}'"
                    writer = acme(f"h-{name}-writer", name, **new)
                    if not writer or not writer.check("qpk lock --endpoint cpu"):
                        continue
                    # The lock of `qpk lock` alone.
                    if reader := acme(f"h-{name}-only-locked", name, **new):
                        copy_lock(writer, reader)
                        if installs(reader, frozen, [ready_built]):
                            holds(reader, name)
                    if reader := acme(f"h-{name}-only-locked-elsewhere", name, elsewhere, **new):
                        copy_lock(writer, reader)
                        reader.run("qpk approve --endpoint cpu")
                        stops(reader, frozen)
                    # The lock of an install.
                    if installs(writer, "qpk install --endpoint cpu", [ready_built], [building]):
                        writer.run(f"grep -A 20 '^      {name}:$' quickpack.lock")
                        # This lock may ask for a build. A user without Zig and without an approval needs none.
                        reader = user(f"h-{name}-installed-no-zig", name, place, **new)
                        copy_lock(writer, reader)
                        if reader.ready and reader.check(trust) and reader.install(frozen, name):
                            reader.use(name)
                            reader.check("qpk verify --endpoint cpu")
                        if reader := acme(f"h-{name}-installed-elsewhere", name, elsewhere, **new):
                            copy_lock(writer, reader)
                            if installs(reader, frozen, [building], [ready_built]):
                                holds(reader, name)

            if "i" in tests:
                h.run_cmd([args.zig, "build", "fault-cli", f"-Dtest-release-key={h.public_key(key)}", "--prefix", str(work / "fault")],
                          cwd=Path(args.qpk_source, "packages/quickpack"))
                (work / "fault/bin/qpk").symlink_to("qpk-fault-cli")
                fault, name = {"path": str(work / "fault/bin")}, "quickbatch"
                slug, env = publish("processor", OTHER, newer_processor=name)

                def computer(level):
                    return slug, {**env, **({"QPK_TEST_X86_LEVEL": level} if level else {})}

                def takes_the_archive(who):
                    """Without Zig."""
                    if who.ready and who.check(trust) and who.check("qpk lock --endpoint cpu") and who.install("qpk install --endpoint cpu", name):
                        who.use(name)
                        who.check("qpk verify --endpoint cpu")

                ready_built, building = f"qpk: {name}: ready-built for ", f"qpk: building '{name}'"
                too_old = (f"qpk: {name}: ready-built package needs an x86_64_v3 processor (this machine has x86_64_v2): "
                           "using the source archive")
                newer = user("i-v3", name, computer("x86_64_v3"), **fault)
                takes_the_archive(newer)
                if " avx2 " in Path("/proc/cpuinfo").read_text():
                    # The level that qpk itself reads from this processor.
                    takes_the_archive(user("i-this-processor", name, computer(None), **fault))
                else:
                    print("          NOTE: this processor has no AVX2, so qpk's own reading of it is not tested", flush=True)
                if older := acme("i-v2", name, computer("x86_64_v2"), **fault):
                    compiles(older, [too_old, building], [ready_built])
                if (newer.project / "quickpack.lock").exists() and (older := acme("i-v2--frozen", name, computer("x86_64_v2"), **fault)):
                    copy_lock(newer, older)
                    if installs(older, "qpk install --endpoint cpu --frozen", [too_old, building], [ready_built]):
                        holds(older, name)
                if public := acme("i-old-qpk", name, computer(None), **old):
                    compiles(public, from_source(name), [ready_built])
    finally:
        for server in servers:
            server.shutdown()
            server.server_close()
        ready.clean(work)
    ready.finish()


if __name__ == "__main__":
    main()
