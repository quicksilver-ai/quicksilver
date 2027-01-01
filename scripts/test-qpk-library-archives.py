#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Releases of library packages with a ready-built archive, before the first real one (#1641).

The archives come from scripts/package-library.sh, the releases are on this machine and a test key signs them.

With a qpk that knows the test key, from --qpk-source:
  (a) without Zig and without a compiler, each library is installed ready-built, and loads;
  (b) a Zig project takes each library ready-built, and compiles it. So does a project that takes quickgroup-common,
      which has no archive and compiles quickdevice, which has one.
With the public qpk of --old-qpk, which does not know archives of libraries. It trusts no test key for
quicksilver-ai, so there the same release comes from another publisher, whom the user trusts:
  (c) it takes the source, builds it, and the same Zig project compiles;
  (d) without the key `library` in release.json it stops. This shows that (c) tests the right thing.

  test-qpk-library-archives.py --packages DIR --archives DIR --zig ZIG [--qpk-source DIR] [--old-qpk X.Y.Z]
"""

import argparse
import copy
import http.server
import importlib.util
import json
import os
from pathlib import Path
import re
import shutil
import tempfile
import threading
import urllib.error
import urllib.request

LIBRARIES = ("quickdevice", "quickengine", "quickbatch", "quickdraft")
OFFICIAL, OTHER, WITHOUT_KEY = "quicksilver-ai/quicksilver", "acme/tools", "acme/without-key"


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


def with_github(local_port, tag):
    """A release server that has one release on this machine, and asks GitHub for the public ones of quicksilver-ai.
    An install from a lock asks for /download/<tag>/<file>, without the repository, so only one tag can be from here."""

    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def do_GET(self):
            headers = {"User-Agent": "qpk-test"}
            if self.path.startswith(f"/repos/{OFFICIAL}/"):
                url = "https://api.github.com" + self.path
                if os.environ.get("GH_TOKEN"):
                    headers["Authorization"] = "Bearer " + os.environ["GH_TOKEN"]
            elif self.path.startswith(f"/download/{OFFICIAL}/"):
                url = f"https://github.com/{OFFICIAL}/releases" + self.path.replace(f"/{OFFICIAL}", "", 1)
            elif re.fullmatch(r"/download/[^/]+/[^/]+", self.path) and not self.path.startswith(f"/download/{tag}/"):
                url = f"https://github.com/{OFFICIAL}/releases{self.path}"
            else:
                url = f"http://127.0.0.1:{local_port}{self.path}"
            try:
                with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=60) as r:
                    status, body = r.status, r.read()
            except urllib.error.HTTPError as error:
                status, body = error.code, error.read()
            self.send_response(status)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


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
        source = work / "source.git"
        h.run_cmd(["git", "clone", "-q", "--bare", "--no-tags", args.packages, str(source)])
        packages = other.read_packages(h)
        by_name = {p.name: p for p in packages}
        bare, releases = other.make_releases(h, work, source, packages)
        plain = []
        for release in releases:
            folder = Path(release["dir"])
            if release["tag"] in {by_name[name].tag for name in LIBRARIES}:
                twin = work / "without-key" / release["tag"]
                shutil.copytree(folder, twin)
                add_archives(h, twin, Path(args.archives), key, drop=("library",))
                plain.append({**release, "dir": str(twin)})
                add_archives(h, folder, Path(args.archives), key)
        slugs = {OFFICIAL: releases, OTHER: releases, WITHOUT_KEY: plain}
        servers.append(h.start_local_release_server(str(work / "releases"), slugs, dict.fromkeys(slugs, str(bare))))
        offline = " ".join(f"'{word}'" for word in other.without_network())

        def user(name, package, slug, port, redirected, **how):
            """A user with a project that takes this package from this repository."""
            env = {"QPK_GITHUB_API_URL": f"http://127.0.0.1:{port}", "GIT_CONFIG_NOSYSTEM": "1", "GIT_CONFIG_COUNT": str(len(redirected))}
            for i, repo in enumerate(redirected):
                env[f"GIT_CONFIG_KEY_{i}"], env[f"GIT_CONFIG_VALUE_{i}"] = f"url.file://{bare}.insteadOf", f"https://github.com/{repo}.git"
            found = ready.User(work / "users", name, env=env, **how)
            p = copy.copy(by_name[package])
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
            local = (servers[0].server_port, [OFFICIAL])
            for name in LIBRARIES:
                a = user(f"a-{name}", name, OFFICIAL, *local, **new)
                if a.install("qpk install", name):
                    a.check("qpk verify")
                    a.use(name)
                b = user(f"b-{name}", name, OFFICIAL, *local, zig=args.zig, **new)
                also = ["qpk: quickdevice: ready-built for "] if name in ("quickbatch", "quickdraft") else []
                compiles(b, [f"qpk: {name}: ready-built for ", *also])
            b = user("b-quickgroup-common", "quickgroup-common", OFFICIAL, *local, zig=args.zig, **new)
            compiles(b, ["qpk: quickdevice: ready-built for "])

        if args.old_qpk:
            trust = f"qpk trust add acme '{h.public_key(key)}'"

            def mixed(name):
                servers.append(with_github(servers[0].server_port, by_name[name].tag))
                return servers[-1].server_port, [OTHER, WITHOUT_KEY]

            for name in LIBRARIES:
                c = user(f"c-{name}", name, OTHER, *mixed(name), version=args.old_qpk, zig=args.zig)
                if c.ready and c.check(trust):
                    compiles(c, [f"qpk: {name}: no ready-built package for this machine: using the source archive"], [f"qpk: {name}: ready-built for "])
            d = user("d-quickengine", "quickengine", WITHOUT_KEY, *mixed("quickengine"), version=args.old_qpk, zig=args.zig)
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
