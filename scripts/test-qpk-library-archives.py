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

  test-qpk-library-archives.py --packages DIR --archives DIR --zig ZIG [--qpk-source DIR] [--old-qpk X.Y.Z]
"""

import argparse
import copy
import importlib.util
import json
import os
from pathlib import Path
import re
import shutil
import tempfile

LIBRARIES = ("quickdevice", "quickengine", "quickbatch", "quickdraft")
OFFICIAL, OTHER = "quicksilver-ai/quicksilver", "acme/tools"


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


ready = load(Path(__file__).with_name("test-qpk-ready-built.py"), "ready_built")
record = ready.record


def add_archives(h, folder, archives, key, drop=()):
    """Adds the archives of its version to one release, as `qpk publish --asset` does, and signs it again."""
    release = json.loads((folder / "release.json").read_text())
    prefix = release["tag"].removesuffix(f"-v{release['version']}")
    for meta in sorted(archives.glob(f"{prefix}-{release['version']}-*.meta.json")):
        asset = json.loads(meta.read_text())
        shutil.copyfile(archives / asset["name"], folder / asset["name"])
        release["assets"].append({**{k: v for k, v in asset.items() if k not in ("toolchain", *drop)}, "kind": "prebuilt"})
    assert len(release["assets"]) > 1, f"no archive for {release['tag']} in {archives}"
    for name in ("SHA256SUMS", "SHA256SUMS.sig"):
        (folder / name).unlink()
    h.sign_release_dir(str(folder), key, release)


def main():
    parser = argparse.ArgumentParser()
    for name in ("--packages", "--archives", "--zig"):
        parser.add_argument(name, required=True, type=os.path.abspath)
    parser.add_argument("--qpk-source", type=os.path.abspath)
    parser.add_argument("--old-qpk")
    args = parser.parse_args()
    os.environ["GIT_CONFIG_GLOBAL"] = "/dev/null"
    os.environ["GIT_CONFIG_NOSYSTEM"] = "1"
    # Its ROOT is the checkout with the packages.
    other = load(Path(args.packages) / "scripts/test-qpk-other-repository.py", "other_repository")
    h = other.load_helpers()
    work = Path(tempfile.mkdtemp(prefix="qpk-library-archives.")).resolve()
    servers = []
    try:
        key = str(work / "key")
        h.run_cmd(["ssh-keygen", "-q", "-t", "ed25519", "-N", "", "-f", key])
        packages = {p.name: p for p in other.read_packages(h)}
        offline = " ".join(f"'{word}'" for word in other.without_network())

        def publish(name, slug, drop=()):
            """Releases of all packages in the checkout other.ROOT, the libraries with their archives. Returns what a
            user needs to reach them."""
            source = work / f"{name}-source.git"
            h.run_cmd(["git", "clone", "-q", "--bare", "--no-tags", str(other.ROOT), str(source)])
            bare, releases = other.make_releases(h, work / name, source, list(packages.values()))
            tags = {packages[library].tag for library in LIBRARIES}
            for release in releases:
                if release["tag"] in tags:
                    add_archives(h, Path(release["dir"]), Path(args.archives), key, drop)
            server = h.start_local_release_server(str(work / name / "releases"), {slug: releases}, {slug: str(bare)})
            servers.append(server)
            return slug, {
                "QPK_GITHUB_API_URL": f"http://127.0.0.1:{server.server_port}", "GIT_CONFIG_NOSYSTEM": "1", "GIT_CONFIG_COUNT": "1",
                "GIT_CONFIG_KEY_0": f"url.file://{bare}.insteadOf", "GIT_CONFIG_VALUE_0": f"https://github.com/{slug}.git",
                # One cache for all users, because an empty one costs more than a minute for each build.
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

        def compiles(who, want, refuse=()):
            """Installs with every approval, and builds the Zig project without a network."""
            if not who.check("qpk lock --endpoint cpu"):
                return
            who.run("qpk approve --endpoint cpu")
            rc, text = who.run("qpk install --endpoint cpu")
            record(f"{who.name}: qpk install", rc == 0, f"exit {rc}")
            for line in want:
                record(f"{who.name}: qpk says '{line}'", line in text)
            for line in refuse:
                record(f"{who.name}: qpk does not say '{line}'", line not in text)
            if rc == 0 and who.check(f"{offline} zig build"):
                who.check("zig-out/bin/app")

        if args.qpk_source:
            h.run_cmd([args.zig, "build", "qpk", "-Dprecompile-metal=false", f"-Dtest-release-key={h.public_key(key)}",
                       "--prefix", str(work / "qpk")], cwd=args.qpk_source)
            new = {"path": str(work / "qpk/bin")}
            place = publish("official", OFFICIAL)
            for name in LIBRARIES:
                a = user(f"a-{name}", name, place, **new)
                if a.check("qpk lock") and a.install("qpk install", name):
                    a.check("qpk verify")
                    a.use(name)
                b = user(f"b-{name}", name, place, zig=args.zig, **new)
                also = ["qpk: quickdevice: ready-built for "] if name in ("quickbatch", "quickdraft") else []
                compiles(b, [f"qpk: {name}: ready-built for ", *also])
            b = user("b-quickgroup-common", "quickgroup-common", place, zig=args.zig, **new)
            compiles(b, ["qpk: quickdevice: ready-built for "])

        if args.old_qpk:
            # qpk puts a dependency beside a package for its build only if both are from one repository.
            fork = work / "fork"
            h.run_cmd(["git", "clone", "-q", "--no-tags", args.packages, str(fork)])
            for manifest in fork.glob("packages/**/quickpack.yaml"):
                manifest.write_text(manifest.read_text().replace(f"repo: {OFFICIAL}\n", f"repo: {OTHER}\n"))
            h.run_cmd(["git", "-c", "user.name=fixture", "-c", "user.email=fixture@example.invalid", "-c", "commit.gpgsign=false",
                       "commit", "-qam", "Another publisher"], cwd=fork)
            other.ROOT = fork
            trust = f"qpk trust add acme '{h.public_key(key)}'"
            old = {"version": args.old_qpk, "zig": args.zig}
            place = publish("other", OTHER)
            for name in LIBRARIES:
                c = user(f"c-{name}", name, place, **old)
                if c.ready and c.check(trust):
                    compiles(c, [f"qpk: {name}: no ready-built package for this machine: using the source archive", f"qpk: building '{name}'"],
                             [f"qpk: {name}: ready-built for "])
            d = user("d-quickengine", "quickengine", publish("without-key", OTHER, drop=("library",)), **old)
            if d.ready and d.check(trust):
                rc, text = d.run("qpk lock --endpoint cpu")
                refused = re.search(r"prebuilt binaries count \(1\) does not match manifest allowlist \(0\)", text)
                record("d-quickengine: without the key, the old qpk stops", rc != 0 and bool(refused), f"exit {rc}")
    finally:
        for server in servers:
            server.shutdown()
            server.server_close()
        ready.clean(work)
    ready.finish()


if __name__ == "__main__":
    main()
