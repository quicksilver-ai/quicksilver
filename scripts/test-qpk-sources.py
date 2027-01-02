"""Exercise path and URL sources with a disposable loopback server."""
import hashlib
import http.server
import io
import json
import os
import random
import re
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
import unittest
import zipfile

qpk = Path("zig-out/bin/qpk").resolve()
HANG_LIMIT_S = 300
data = b"SPDX-License-Identifier" b": MIT\nsample\n"
digest = hashlib.sha256(data).hexdigest()


def disk_keeps(folder, names):
    """Whether the disk of `folder` holds all `names` side by side."""
    probe = Path(tempfile.mkdtemp(dir=folder))
    for name in names:
        (probe/name).touch()
    return len(list(probe.iterdir())) == len(names)


class Inputs(unittest.TestCase):
    def setUp(self):
        root = tempfile.TemporaryDirectory()
        self.addCleanup(root.cleanup)
        self.project = Path(root.name) / "project with spaces"
        self.project.mkdir()
        self.lib = self.project.parent / "math"
        self.lib.mkdir()
        (self.lib/"LICENSE").write_text("MIT License\nPermission is hereby granted, free of charge, without restriction.\n")
        (self.lib/"data.txt").write_bytes(data)
        self.call("init", "demo")

    def call(self, *args, reject=False):
        r = subprocess.run([qpk, *args], cwd=self.project, capture_output=True, text=True, timeout=HANG_LIMIT_S)
        self.assertEqual(r.returncode != 0, reject, r.stderr[:600])
        return r.stdout.strip()

    def test_paths(self):
        self.call("add", "../math")
        self.call("add", self.lib, "--name", "absolute")
        self.call("install", self.lib.as_uri())
        self.call("add", "../math/data.txt", "--name", "file", "--kind", "asset")
        for name in ("math", "absolute", "file"):
            self.assertEqual((self.project/self.call("path", name)/"data.txt").read_bytes(), data)
        self.call("verify")

    def test_file_uri(self):
        target = self.lib.rename(self.lib.parent/"two words")
        self.call("add", target.as_uri(), "--name", "uri")
        self.assertEqual((self.project/self.call("path", "uri")/"data.txt").read_bytes(), data)
        self.call("add", target.as_uri()+"%00", "--name", "bad", reject=True)

    def test_named_replay(self):
        self.call("add", "path:../math")
        self.call("install", "--offline")
        self.call("install", "math")
        self.call("install", "--frozen")

    def test_filtered_install_preserves_drift(self):
        self.call("add", "../math")
        self.call("add", "../math", "--name", "second")
        manifest = self.project/"quickpack.yaml"
        alternate = self.lib.parent/"alternate"
        alternate.mkdir()
        (alternate/"LICENSE").write_bytes((self.lib/"LICENSE").read_bytes())
        (alternate/"data.txt").write_bytes(data+b"changed")
        manifest.write_text(manifest.read_text().replace("../math", "../alternate", 1))
        self.call("install", "second")
        self.call("install", "--frozen", reject=True)
        self.call("install")
        self.call("install", "--offline")
        self.assertEqual((self.project/self.call("path", "math")/"data.txt").read_bytes(), data+b"changed")

    def test_remove_offline(self):
        self.call("add", "../math")
        self.call("add", "../math", "--name", "second")
        self.lib.rename(self.lib.parent/"missing")
        self.call("remove", "math")
        self.call("path", "math", reject=True)
        self.assertFalse((self.project/".quickpack/libs/math").exists())
        self.assertTrue((self.project/".quickpack/libs/second").is_dir())
        self.call("install", "--offline")
        self.call("verify")
        self.call("remove", "second")
        # The last package is gone, also from the store. An empty project is not an error (#2090), but a
        # package that the lock does not name is.
        second = self.project/".quickpack/libs/second"
        self.assertFalse(second.exists())
        self.call("verify")
        second.mkdir(parents=True)
        (second/"left").write_text("x")
        self.call("verify", reject=True)
        shutil.rmtree(second)
        self.call("install", "--offline")

    def test_batch(self):
        manifest = self.project/"quickpack.yaml"
        before = manifest.read_bytes()
        self.call("install", "../math", "../missing", reject=True)
        self.assertEqual(manifest.read_bytes(), before)
        self.assertFalse((self.project/"quickpack.lock").exists())
        self.assertFalse((self.project/".quickpack/libs/math").exists())
        self.call("install", "../math", "unknown", reject=True)
        self.assertEqual(manifest.read_bytes(), before)
        self.call("install", "../math", self.lib.as_uri(), reject=True)
        self.assertEqual(manifest.read_bytes(), before)
        self.call("install", "../math", "../math/data.txt")
        self.call("install", "--offline")
        for name in ("math", "data_txt"):
            self.assertEqual((self.project/self.call("path", name)/"data.txt").read_bytes(), data)

    def test_bad_add_flags(self):
        for args in (("--sha265", digest), ("--sha256",), ("--name",), ("--extra",)):
            self.call("add", "../math", *args, reject=True)
        self.assertFalse((self.project/"quickpack.lock").exists())

    def test_project_lifecycle(self):
        """Compare incremental state to an independent set and periodic full installs."""
        rng = random.Random(192)
        names = [f"lib{i}" for i in range(24)]
        for name in names:
            root = self.project/name
            root.mkdir()
            (root/"LICENSE").write_bytes((self.lib/"LICENSE").read_bytes())
            (root/"value").write_text(name)

        def snapshot():
            return tuple((self.project/f).read_bytes() for f in ("quickpack.yaml", "quickpack.lock"))

        active = set(names[:12])
        self.call("install", *("./"+name for name in sorted(active)))
        store = self.project/".quickpack/libs"
        for step in range(60):
            name = rng.choice(names)
            with self.subTest(step=step, name=name):
                if step % 6 == 0:
                    before = snapshot()
                    self.call("install", "./"+name, "./missing", reject=True)
                    self.assertEqual(before, snapshot())
                elif name in active and step % 2 == 0:
                    self.call("remove", name)
                    active.remove(name)
                else:
                    self.call("install", name if name in active else "./"+name)
                    active.add(name)
                self.assertEqual({f.name for f in store.iterdir()}, active)
                for installed in active:
                    self.assertEqual((store/installed/"value").read_text(), installed)
                self.call("install", "--offline")
                if step % 10 == 9:
                    before = snapshot()
                    self.call("install")
                    self.assertEqual(before, snapshot())
                    self.call("verify")

    def test_typo(self):
        self.call("install", "typo", reject=True)
        self.assertFalse((self.project/"quickpack.lock").exists())

    def test_failed_add(self):
        path = self.project/"quickpack.yaml"
        original = path.read_bytes()
        self.call("add", "path:../missing", reject=True)
        self.assertEqual(path.read_bytes(), original)

    def test_skill_install_matches_print(self):
        printed = subprocess.run([qpk, "skill", "print"], cwd=self.project, capture_output=True, timeout=HANG_LIMIT_S)
        self.assertEqual(printed.returncode, 0, printed.stderr[:600])
        self.call("skill", "install", "--local")
        installed = self.project/".agents/skills/quickpack/SKILL.md"
        self.assertEqual(installed.read_bytes(), printed.stdout)

    def test_init_run_info(self):
        out = self.call("run", "info")
        self.assertRegex(out, r"QUICKPACK_ROOT=(.+?)/\.quickpack QPK_ENDPOINT=(\S+) "
                              r"QUICKSILVER_BACKEND_PATH=(.+?)/\.quickpack/backends(?: |$)")

    def test_http(self):
        archive = self.lib.parent/"demo.tar.gz"
        with tarfile.open(archive, "w:gz") as out:
            out.add(self.lib, arcname="nested/math")
        requests = []
        def serve(*args, **kw):
            requests.append(True)
            return http.server.SimpleHTTPRequestHandler(*args, directory=self.lib.parent, **kw)
        with http.server.ThreadingHTTPServer(("127.0.0.1", 0), serve) as server:
            thread = threading.Thread(target=server.serve_forever)
            thread.start()
            url = f"http://127.0.0.1:{server.server_port}"
            try:
                for suffix in ("", "#sha256=abc", "#sha256="+"z"*64):
                    self.call("add", f"{url}/math/data.txt{suffix}", "--name", "invalid", reject=True)
                self.assertEqual(requests, [])
                (self.lib.parent/"invalid.tar.gz").write_bytes(b"invalid archive")
                bad = subprocess.run([qpk, "install", f"{url}/invalid.tar.gz//nested/math#sha256={'0'*64}"],
                                     cwd=self.project, capture_output=True, text=True, timeout=HANG_LIMIT_S)
                self.assertNotEqual(bad.returncode, 0)
                self.assertIn("SHA-256 mismatch", bad.stderr)
                self.call("add", f"{url}/math/data.txt#sha256={digest}", "--name", "text")
                self.call("add", f"{url}/demo.tar.gz//nested/math", "--name", "archive",
                          "--sha256", hashlib.sha256(archive.read_bytes()).hexdigest())
                self.call("add", f"{url}/math/data.txt#sha256={'0'*64}", "--name", "wrong", reject=True)
                self.assertNotIn("wrong", (self.project/"quickpack.yaml").read_text())
                # The install that `qpk patch` names works for a URL too, with the patch and without it.
                patch = self.project/"patches/archive/data.txt"
                self.call("patch", "edit", "archive", "data.txt")
                patch.write_bytes(data+b"patched\n")
                self.call("install", "archive")
                self.assertEqual((self.project/self.call("path", "archive")/"data.txt").read_bytes(), data+b"patched\n")
                self.call("verify")
                self.call("patch", "remove", "archive", "patches/archive/data.txt")
                self.call("install", "archive")
            finally:
                server.shutdown()
                thread.join()
        for name in ("text", "archive"):
            self.assertEqual((self.project/self.call("path", name)/"data.txt").read_bytes(), data)
        self.call("install", "--offline")
        self.call("verify")

    def test_archive_names_that_a_disk_joins(self):
        """An archive with two names that are one on many disks is refused on every machine (#2033)."""
        served = self.lib.parent
        bodies = {"LICENSE": (self.lib/"LICENSE").read_text()}
        refused = {"files": ["Data", "data"], "folders": ["Src/a", "src/b"], "mixed": ["Part", "part/a"]}
        accents = {"accents": ["\u00c9", "\u00e9"], "forms": ["\u00e9", "e\u0301"]}
        accepted = {"plain": ["Data", "src/data"]}
        for name, members in (refused | accents | accepted).items():
            with zipfile.ZipFile(served/f"{name}.zip", "w") as z, tarfile.open(served/f"{name}.tar.gz", "w:gz") as t:
                for member, body in [*bodies.items(), *((m, m) for m in members)]:
                    z.writestr(f"pkg/{member}", body)
                    info = tarfile.TarInfo(f"pkg/{member}")
                    info.size = len(body.encode())
                    t.addfile(info, io.BytesIO(body.encode()))

        def serve(*args, **kw):
            return http.server.SimpleHTTPRequestHandler(*args, directory=served, **kw)

        env = os.environ | {"LC_ALL": "en_US.UTF-8" if os.uname().sysname == "Darwin" else "C.UTF-8"}
        with http.server.ThreadingHTTPServer(("127.0.0.1", 0), serve) as server:
            thread = threading.Thread(target=server.serve_forever)
            thread.start()
            try:
                for name, members in (refused | accents | accepted).items():
                    for suffix in ("zip", "tar.gz"):
                        archive = served/f"{name}.{suffix}"
                        spec = f"http://127.0.0.1:{server.server_port}/{archive.name}//pkg"
                        sha = hashlib.sha256(archive.read_bytes()).hexdigest()
                        lib = f"{name}_{suffix.replace('.', '_')}"
                        with self.subTest(archive=archive.name):
                            r = subprocess.run([qpk, "add", spec, "--name", lib, "--sha256", sha], cwd=self.project,
                                               env=env, capture_output=True, text=True, timeout=HANG_LIMIT_S)
                            if name in refused:
                                self.assertNotEqual(r.returncode, 0)
                                for shown in {m.partition("/")[0] for m in members}:
                                    self.assertIn(f"'pkg/{shown}'", r.stderr)
                            elif name in accents:
                                self.assertEqual(r.returncode == 0, disk_keeps(served, members), r.stderr[-1500:])
                            else:
                                self.assertEqual(r.returncode, 0, r.stderr[-1500:])
                                installed = self.project/self.call("path", lib)
                                for m in members:
                                    self.assertEqual((installed/m).read_text(), m)
            finally:
                server.shutdown()
                thread.join()

    def test_tar_name_with_an_accent(self):
        """A tar member with a non-ASCII name installs, whatever the language settings of the user are."""
        served = self.lib.parent
        members = {"LICENSE": (self.lib/"LICENSE").read_bytes(), "gr\u00fc\u00dfe.txt": b"hello\n", "\u65e5\u672c/\u8a9e.txt": b"text\n"}
        with tarfile.open(served/"accent.tar.gz", "w:gz") as out:
            for name, body in members.items():
                info = tarfile.TarInfo(f"pkg/{name}")
                info.size = len(body)
                out.addfile(info, io.BytesIO(body))
        sha = hashlib.sha256((served/"accent.tar.gz").read_bytes()).hexdigest()

        def serve(*args, **kw):
            return http.server.SimpleHTTPRequestHandler(*args, directory=served, **kw)

        plain = {k: v for k, v in os.environ.items() if k != "LANG" and not k.startswith("LC_")}
        with http.server.ThreadingHTTPServer(("127.0.0.1", 0), serve) as server:
            thread = threading.Thread(target=server.serve_forever)
            thread.start()
            try:
                for lib, language in {"unset": {}, "posix": {"LC_ALL": "C"}}.items():
                    with self.subTest(language=lib):
                        r = subprocess.run([qpk, "add", f"http://127.0.0.1:{server.server_port}/accent.tar.gz//pkg", "--name", lib, "--sha256", sha],
                                           cwd=self.project, env=plain | language, capture_output=True, text=True, timeout=HANG_LIMIT_S)
                        self.assertEqual(r.returncode, 0, r.stderr[-1500:])
                        installed = self.project/self.call("path", lib)
                        for name, body in members.items():
                            self.assertEqual((installed/name).read_bytes(), body)
            finally:
                server.shutdown()
                thread.join()

    def test_refused_archive_member_is_named(self):
        """The message names the member and the reason, not only `PathEscape`."""
        def member(name, kind=tarfile.REGTYPE, link=""):
            info = tarfile.TarInfo(name)
            info.type, info.linkname = kind, link
            return info

        cases = {
            "hard": (member("pkg/hard", tarfile.LNKTYPE, "pkg/LICENSE"), "'pkg/hard': a hard link is not allowed"),
            "outside": (member("pkg/../../out"), "'pkg/../../out': this path is not allowed in a package"),
            "twice": (member("pkg/LICENSE"), "'pkg/LICENSE': the archive has it twice"),
            "pipe": (member("pkg/pipe", tarfile.FIFOTYPE), "'pkg/pipe': only files, folders and symbolic links are allowed"),
        }
        served = self.lib.parent
        for name, (bad, _) in cases.items():
            with tarfile.open(served/f"{name}.tar.gz", "w:gz") as out:
                out.add(self.lib/"LICENSE", arcname="pkg/LICENSE")
                out.addfile(bad)

        def serve(*args, **kw):
            return http.server.SimpleHTTPRequestHandler(*args, directory=served, **kw)

        with http.server.ThreadingHTTPServer(("127.0.0.1", 0), serve) as server:
            thread = threading.Thread(target=server.serve_forever)
            thread.start()
            try:
                for name, (_, message) in cases.items():
                    with self.subTest(archive=name):
                        sha = hashlib.sha256((served/f"{name}.tar.gz").read_bytes()).hexdigest()
                        r = subprocess.run([qpk, "add", f"http://127.0.0.1:{server.server_port}/{name}.tar.gz//pkg", "--name", name, "--sha256", sha],
                                           cwd=self.project, capture_output=True, text=True, timeout=HANG_LIMIT_S)
                        self.assertNotEqual(r.returncode, 0)
                        self.assertIn(f"qpk: refusing archive member {message}\n", r.stderr)
            finally:
                server.shutdown()
                thread.join()

    def test_error_in_the_manifest_names_the_line_and_the_key(self):
        manifest = self.project/"quickpack.yaml"
        text = "package:\n  name: demo\n  version: 0.1.0\nlibs:\n  math:\n    pathh: ../math\n"
        manifest.write_text(text)
        r = subprocess.run([qpk, "install"], cwd=self.project, capture_output=True, text=True, timeout=HANG_LIMIT_S)
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("qpk: malformed 'quickpack.yaml': InvalidManifest: line 6, key 'pathh': unknown key\n", r.stderr)
        self.assertEqual(manifest.read_text(), text)

    def test_archive_keeps_mac_metadata_files(self):
        """Members named `._*` are files on every machine, also where tar would hide them."""
        served = self.lib.parent
        # The start of a file that a Mac writes beside `a.txt`: magic number, version, home system.
        mac = bytes.fromhex("0005160700020000") + b"Mac OS X        " + bytes(2)
        members = {"LICENSE": (self.lib/"LICENSE").read_bytes(), "._a.txt": mac, "a.txt": b"a\n", "._b.txt": b"text\n", "b.txt": b"b\n"}
        with tarfile.open(served/"mac.tar.gz", "w:gz") as out:
            for name, body in members.items():
                info = tarfile.TarInfo(f"pkg/{name}")
                info.size = len(body)
                out.addfile(info, io.BytesIO(body))
        sha = hashlib.sha256((served/"mac.tar.gz").read_bytes()).hexdigest()

        def serve(*args, **kw):
            return http.server.SimpleHTTPRequestHandler(*args, directory=served, **kw)

        with http.server.ThreadingHTTPServer(("127.0.0.1", 0), serve) as server:
            thread = threading.Thread(target=server.serve_forever)
            thread.start()
            try:
                self.call("add", f"http://127.0.0.1:{server.server_port}/mac.tar.gz//pkg", "--name", "mac", "--sha256", sha)
            finally:
                server.shutdown()
                thread.join()
        installed = self.project/self.call("path", "mac")
        self.assertEqual({f.name: f.read_bytes() for f in installed.iterdir() if f.name != ".quickpack-adapted.yaml"}, members)

    def test_archive_default_limits(self):
        """Default limits admit repositories above 4096 entries."""
        served = self.lib.parent
        many = served/"many.zip"
        with zipfile.ZipFile(many, "w", compression=zipfile.ZIP_STORED) as out:
            out.writestr("pkg/LICENSE", (self.lib/"LICENSE").read_text())
            for i in range(4200):
                out.writestr(f"pkg/f{i}", "")
        digest = hashlib.sha256(many.read_bytes()).hexdigest()

        def serve(*args, **kw):
            return http.server.SimpleHTTPRequestHandler(*args, directory=served, **kw)

        with http.server.ThreadingHTTPServer(("127.0.0.1", 0), serve) as server:
            thread = threading.Thread(target=server.serve_forever)
            thread.start()
            url = f"http://127.0.0.1:{server.server_port}"
            try:
                self.call("install", f"{url}/many.zip//pkg#sha256={digest}")
            finally:
                server.shutdown()
                thread.join()
        installed = self.project/self.call("path", "pkg")
        self.assertTrue((installed/"LICENSE").is_file())
        self.assertTrue((installed/"f4199").is_file())
        self.assertNotIn("limits:", (self.project/"quickpack.lock").read_text())
        self.call("install", "--frozen")
        self.call("install", "--offline")
        self.call("verify")

    def test_archive_limits(self):
        """Manifest limits reject crafted archives before staging, and are recorded in the lock."""
        served = self.lib.parent

        class Zeros(io.RawIOBase):
            def __init__(self, size):
                self.left = size

            def readable(self):
                return True

            def read(self, size=-1):
                if self.left <= 0:
                    return b""
                n = self.left if size is None or size < 0 else min(size, self.left)
                self.left -= n
                return b"\0" * n

        # A tiny tar.gz that expands past a lowered uncompressed byte limit.
        bomb = served/"bomb.tar.gz"
        with tarfile.open(bomb, "w:gz", compresslevel=1) as out:
            info = tarfile.TarInfo("pkg/big.bin")
            info.size = 8 * 1024 * 1024
            out.addfile(info, Zeros(info.size))
        many = served/"many.zip"
        with zipfile.ZipFile(many, "w", compression=zipfile.ZIP_STORED) as out:
            out.writestr("pkg/LICENSE", (self.lib/"LICENSE").read_text())
            for i in range(40):
                out.writestr(f"pkg/f{i}", "")
        bomb_sha = hashlib.sha256(bomb.read_bytes()).hexdigest()
        many_sha = hashlib.sha256(many.read_bytes()).hexdigest()

        def manifest(limits):
            return ("package:\n  name: demo\n  version: 0.1.0\nlibs:\n  pkg:\n"
                    f"    source: url\n    url: {url}/many.zip//pkg\n"
                    f"    sha256: {many_sha}\n{limits}")

        def serve(*args, **kw):
            return http.server.SimpleHTTPRequestHandler(*args, directory=served, **kw)

        with http.server.ThreadingHTTPServer(("127.0.0.1", 0), serve) as server:
            thread = threading.Thread(target=server.serve_forever)
            thread.start()
            url = f"http://127.0.0.1:{server.server_port}"
            try:
                # Invalid overrides are rejected before any lock or staging exists.
                for bad in ("    limits: {}\n", "    limits:\n      entries: 0\n",
                            "    limits:\n      bytes: -1\n", "    limits:\n      entries: many\n",
                            "    limits:\n      other: 5\n", "    limits: 5\n"):
                    (self.project/"quickpack.yaml").write_text(manifest(bad))
                    self.call("install", reject=True)
                    self.assertFalse((self.project/"quickpack.lock").exists(), bad)
                    self.assertEqual(list(self.project.rglob(".staging")), [], bad)

                # Over the entry limit: fails with ArchiveTooLarge and leaves no residue.
                (self.project/"quickpack.yaml").write_text(manifest("    limits:\n      entries: 10\n"))
                r = subprocess.run([qpk, "install"], cwd=self.project, capture_output=True, text=True, timeout=HANG_LIMIT_S)
                self.assertNotEqual(r.returncode, 0)
                self.assertIn("ArchiveTooLarge", r.stderr)
                self.assertEqual(list(self.project.rglob(".staging")), [])
                self.assertEqual(list((self.project/".qpk-history").glob("qpk-*"))
                                 if (self.project/".qpk-history").exists() else [], [])
                self.assertFalse((self.project/"quickpack.lock").exists())

                # Over the byte limit: a decompression bomb fails before extraction.
                (self.project/"quickpack.yaml").write_text(
                    "package:\n  name: demo\n  version: 0.1.0\nlibs:\n  pkg:\n"
                    f"    source: url\n    url: {url}/bomb.tar.gz//pkg\n    sha256: {bomb_sha}\n"
                    "    limits:\n      bytes: 1048576\n")
                r = subprocess.run([qpk, "install"], cwd=self.project, capture_output=True, text=True, timeout=HANG_LIMIT_S)
                self.assertNotEqual(r.returncode, 0)
                self.assertIn("ArchiveTooLarge", r.stderr)
                self.assertEqual(list(self.project.rglob(".staging")), [])
                self.assertFalse((self.project/"quickpack.lock").exists())

                # A sufficient override installs and is recorded in the lock.
                (self.project/"quickpack.yaml").write_text(manifest("    limits:\n      entries: 100\n      bytes: 4096\n"))
                self.call("install")
                lock = (self.project/"quickpack.lock").read_text()
                self.assertIn("        limits:\n          entries: 100\n          bytes: 4096\n", lock)
                self.call("install", "--frozen")
                self.call("install", "--offline")
                self.call("verify")
            finally:
                server.shutdown()
                thread.join()

    def test_git_add_respects_package_kind(self):
        """#1399: `qpk add git+/github:` reads `package.kind` from fetched `quickpack.yaml`."""
        repos = self.project.parent / "git-kind-repos"
        repos.mkdir()
        mit = "MIT License\nPermission is hereby granted, free of charge, without restriction.\n"

        def make_git_repo(name: str, files: dict[str, str], tag: str = "v1.0.0") -> Path:
            rdir = repos / name
            rdir.mkdir()
            subprocess.run(["git", "init", "-q"], cwd=rdir, check=True)
            for rel, body in files.items():
                p = rdir / rel
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text(body)
            subprocess.run(["git", "add", "-A"], cwd=rdir, check=True)
            subprocess.run(
                [
                    "git",
                    "-c",
                    "user.name=Test",
                    "-c",
                    "user.email=test@example.invalid",
                    "-c",
                    "commit.gpgsign=false",
                    "commit",
                    "-qm",
                    tag,
                ],
                cwd=rdir,
                check=True,
            )
            subprocess.run(["git", "-c", "tag.gpgsign=false", "tag", tag], cwd=rdir, check=True)
            return rdir

        lib_repo = make_git_repo("libpkg", {
            "LICENSE": mit,
            "quickpack.yaml": "package:\n  name: libpkg\n  version: 1.0.0\n  kind: lib\n  license: MIT\n",
            "src/m.txt": "lib\n",
        })
        library_repo = make_git_repo("librarypkg", {
            "LICENSE": mit,
            "quickpack.yaml": "package:\n  name: librarypkg\n  version: 1.0.0\n  kind: library\n  license: MIT\n",
            "src/m.txt": "library\n",
        })
        nokind_repo = make_git_repo("nokind", {
            "LICENSE": mit,
            "quickpack.yaml": "package:\n  name: nokind\n  version: 1.0.0\n  license: MIT\n",
            "src/m.txt": "nokind\n",
        })
        mono_repo = make_git_repo("monorepo", {
            "LICENSE": mit,
            "packages/sublib/LICENSE": mit,
            "packages/sublib/quickpack.yaml": "package:\n  name: sublib\n  version: 1.0.0\n  kind: lib\n  license: MIT\n",
            "packages/sublib/src/s.txt": "sublib\n",
        }, tag="sublib@1.0.0")

        # Put a poison curl on PATH and set QPK_GITHUB_API_URL=off so any code path
        # (including cmdAdd's package.kind probe or cmdRemove) that drops github_api_url
        # fails immediately instead of hitting live https://api.github.com.
        poison_bin = repos / "poison-bin"
        poison_bin.mkdir()
        poison_curl = poison_bin / "curl"
        poison_curl.write_text(
            "#!/bin/sh\necho 'POISON_CURL_DIAGNOSTIC: unexpected curl invocation' >&2\nexit 99\n"
        )
        poison_curl.chmod(0o755)

        env = os.environ.copy()
        env["PATH"] = f"{poison_bin}:{env.get('PATH', '')}"
        env["QPK_GITHUB_API_URL"] = "off"
        env["GIT_ALLOW_PROTOCOL"] = "file"
        mappings = [
            ("https://fixture.local/libpkg.git", lib_repo),
            ("https://fixture.local/librarypkg.git", library_repo),
            ("https://fixture.local/nokind.git", nokind_repo),
            ("https://github.com/fixture/monorepo.git", mono_repo),
        ]
        env["GIT_CONFIG_COUNT"] = str(len(mappings))
        for i, (fake, real) in enumerate(mappings):
            env[f"GIT_CONFIG_KEY_{i}"] = f"url.file://{real}.insteadOf"
            env[f"GIT_CONFIG_VALUE_{i}"] = fake

        def call_git(*args):
            r = subprocess.run([qpk, *args], cwd=self.project, env=env, capture_output=True, text=True, timeout=HANG_LIMIT_S)
            self.assertEqual(r.returncode, 0, r.stderr[:800])
            return r.stdout.strip()

        call_git("add", "git+https://fixture.local/libpkg.git@^1.0.0", "--name", "libpkg")
        self.assertTrue((self.project / ".quickpack/libs/libpkg/src/m.txt").is_file())
        self.assertFalse((self.project / ".quickpack/kernels/libpkg").exists())

        call_git("add", "git+https://fixture.local/librarypkg.git@^1.0.0", "--name", "librarypkg")
        self.assertTrue((self.project / ".quickpack/libs/librarypkg/src/m.txt").is_file())

        call_git("add", "git+https://fixture.local/nokind.git@^1.0.0", "--name", "nokind")
        self.assertTrue((self.project / ".quickpack/kernels/nokind/src/m.txt").is_file())

        # Explicit --kind overrides declared package.kind.
        call_git("add", "git+https://fixture.local/libpkg.git@^1.0.0", "--name", "forced_asset", "--kind", "asset")
        self.assertTrue((self.project / ".quickpack/assets/forced_asset/src/m.txt").is_file())

        # Monorepo github: shorthand reads package.kind from the selected subdir.
        call_git("add", "github:fixture/monorepo//packages/sublib@^1.0.0", "--name", "sublib")
        self.assertTrue((self.project / ".quickpack/libs/sublib/src/s.txt").is_file())

        call_git("verify")
        call_git("remove", "sublib")

    def test_quickserve_source_install_reaches_internal_packages(self):
        """#1784: a source install of quickserve walks this repository's real manifests, internal ones included."""
        source = Path(__file__).resolve().parent.parent
        repo = self.project.parent / "monorepo"
        tags = []
        manifests = subprocess.run(["git", "ls-files", ":(glob)packages/**/quickpack.yaml"], cwd=source, check=True,
                                   capture_output=True, text=True).stdout.split()
        for manifest in manifests:
            # The external tokenizer sources need the network; every dependency inside the repository stays.
            text = (source / manifest).read_text().split("  mlx_serve_text:\n")[0]
            text = text.replace("quicksilver-ai/quicksilver", "fixture/monorepo")
            package = (repo / manifest).parent
            if package.name == "quickmlx":  # Plays the internal package below; quickserve does not need it.
                text = text.replace("  kind: lib\n", "  standalone: false\n  kind: lib\n", 1)
            package.mkdir(parents=True)
            (package / "quickpack.yaml").write_text(text)
            (package / "LICENSE").write_bytes((source / "LICENSE").read_bytes())
            tags.append(f"{package.name}@{re.search(r'^  version: (.+)$', text, re.M)[1]}")
        git = ["git", "-c", "user.name=Test", "-c", "user.email=test@example.invalid",
               "-c", "commit.gpgsign=false", "-c", "tag.gpgsign=false"]
        for args in (["init", "-q"], ["add", "-A"], ["commit", "-qm", "packages"], *(["tag", t] for t in tags)):
            subprocess.run([*git, *args], cwd=repo, check=True)

        env = {**os.environ, "QPK_GITHUB_API_URL": "off", "GIT_ALLOW_PROTOCOL": "file", "GIT_CONFIG_COUNT": "1",
               "GIT_CONFIG_KEY_0": f"url.file://{repo}.insteadOf",
               "GIT_CONFIG_VALUE_0": "https://github.com/fixture/monorepo.git"}

        def add(name):
            return subprocess.run([qpk, "add", f"github:fixture/monorepo//packages/{name}@^0.1.0"], cwd=self.project,
                                  env=env, capture_output=True, text=True, timeout=HANG_LIMIT_S)

        refused = add("quickmlx")
        self.assertNotEqual(refused.returncode, 0)
        self.assertIn("'quickmlx' is an internal package", refused.stderr)
        installed = add("quickserve")
        self.assertEqual(installed.returncode, 0, installed.stderr[-800:])
        for name in ("quickserve", "quicktok", "quickformats"):
            self.assertTrue((self.project / ".quickpack/libs" / name / "quickpack.yaml").is_file(), name)

    def test_github_api_curl_failure_prints_diagnostic(self):
        """Non-zero curl exit from .github_api prints context, URL, exit code, and stderr (never bare CommandFailed)."""
        repo_dir = self.project.parent / "diag-monorepo"
        (repo_dir / "packages" / "sublib" / "src").mkdir(parents=True)
        (repo_dir / "LICENSE").write_text("MIT License\n")
        (repo_dir / "packages" / "sublib" / "LICENSE").write_text("MIT License\n")
        (repo_dir / "packages" / "sublib" / "quickpack.yaml").write_text(
            "package:\n  name: sublib\n  version: 1.0.0\n  kind: lib\n  license: MIT\n"
        )
        (repo_dir / "packages" / "sublib" / "src" / "s.txt").write_text("sublib\n")
        subprocess.run(["git", "init", "-q"], cwd=repo_dir, check=True)
        subprocess.run(["git", "add", "-A"], cwd=repo_dir, check=True)
        subprocess.run(
            [
                "git",
                "-c",
                "user.name=Test",
                "-c",
                "user.email=test@example.invalid",
                "-c",
                "commit.gpgsign=false",
                "commit",
                "-qm",
                "sublib@1.0.0",
            ],
            cwd=repo_dir,
            check=True,
        )
        subprocess.run(["git", "-c", "tag.gpgsign=false", "tag", "sublib@1.0.0"], cwd=repo_dir, check=True)

        poison_bin = self.project.parent / "poison-curl-bin"
        poison_bin.mkdir()
        poison_curl = poison_bin / "curl"
        poison_curl.write_text(
            "#!/bin/sh\necho 'POISON_CURL_DIAGNOSTIC: simulated connect failure' >&2\nexit 99\n"
        )
        poison_curl.chmod(0o755)

        env = os.environ.copy()
        env["PATH"] = f"{poison_bin}:{env.get('PATH', '')}"
        env["QPK_GITHUB_API_URL"] = "http://127.0.0.1:1"
        env["GIT_ALLOW_PROTOCOL"] = "file"
        env["GIT_CONFIG_COUNT"] = "1"
        env["GIT_CONFIG_KEY_0"] = f"url.file://{repo_dir}.insteadOf"
        env["GIT_CONFIG_VALUE_0"] = "https://github.com/fixture/monorepo.git"
        r = subprocess.run(
            [qpk, "add", "github:fixture/monorepo//packages/sublib@^1.0.0", "--name", "sublib"],
            cwd=self.project,
            env=env,
            capture_output=True,
            text=True,
            timeout=HANG_LIMIT_S,
        )
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("GitHub Releases API", r.stderr)
        self.assertIn("http://127.0.0.1:1/repos/fixture/monorepo/releases", r.stderr)
        self.assertIn("exited with code 99", r.stderr)
        self.assertIn("POISON_CURL_DIAGNOSTIC: simulated connect failure", r.stderr)

    def test_add_path_reads_package_kind_from_manifest(self):
        """qpk add on a local path reads package.kind from its quickpack.yaml (with/without --no-install and --subdir)."""
        mit = "MIT License\n\nCopyright (c) 2026 Test\n"
        model_dir = self.project.parent / "local_model"
        (model_dir / "src").mkdir(parents=True)
        (model_dir / "LICENSE").write_text(mit)
        (model_dir / "quickpack.yaml").write_text(
            "package:\n  name: local_model\n  version: 0.1.0\n  kind: model\n  license: MIT\n"
        )
        (model_dir / "src/m.txt").write_text("model\n")

        mono_dir = self.project.parent / "local_mono"
        sub_model = mono_dir / "packages" / "submodel"
        (sub_model / "src").mkdir(parents=True)
        (sub_model / "LICENSE").write_text(mit)
        (sub_model / "quickpack.yaml").write_text(
            "package:\n  name: submodel\n  version: 0.1.0\n  kind: model\n  license: MIT\n"
        )
        (sub_model / "src/s.txt").write_text("submodel\n")

        # 1. --no-install still inspects local path quickpack.yaml and writes under models:.
        self.call("add", f"path:{model_dir}", "--name", "local_model_noinst", "--no-install")
        manifest_txt = (self.project / "quickpack.yaml").read_text()
        self.assertIn("models:\n  local_model_noinst:", manifest_txt)

        # 2. Full add installs directly into .quickpack/models/ (not .quickpack/libs/).
        self.call("add", f"path:{model_dir}", "--name", "local_model")
        self.assertTrue((self.project / ".quickpack/models/local_model/src/m.txt").is_file())
        self.assertFalse((self.project / ".quickpack/libs/local_model").exists())

        # 3. Monorepo local path with //subdir reads package.kind from the subdir manifest.
        self.call("add", f"path:{mono_dir}//packages/submodel", "--name", "submodel")
        self.assertTrue((self.project / ".quickpack/models/submodel/src/s.txt").is_file())

        # 4. Explicit --kind overrides declared package.kind.
        self.call("add", f"path:{model_dir}", "--name", "forced_lib", "--kind", "lib")
        self.assertTrue((self.project / ".quickpack/libs/forced_lib/src/m.txt").is_file())
        self.assertFalse((self.project / ".quickpack/models/forced_lib").exists())

    def test_install_inline_path_reads_package_kind_from_manifest(self):
        """Inline `qpk install path:<model_dir>` (not `qpk add`) infers package.kind from quickpack.yaml."""
        mit = "MIT License\n\nCopyright (c) 2026 Test\n"
        inline_model = self.project.parent / "inline_model"
        (inline_model / "src").mkdir(parents=True)
        (inline_model / "LICENSE").write_text(mit)
        (inline_model / "quickpack.yaml").write_text(
            "package:\n  name: inline_model\n  version: 0.1.0\n  kind: model\n  license: MIT\n"
        )
        (inline_model / "src/i.txt").write_text("inline-model\n")
        self.call("install", f"path:{inline_model}")
        self.assertTrue((self.project / ".quickpack/models/inline_model/src/i.txt").is_file())
        self.assertFalse((self.project / ".quickpack/libs/inline_model").exists())
        manifest_txt = (self.project / "quickpack.yaml").read_text()
        self.assertIn("models:\n  inline_model:", manifest_txt)


class PackageArguments(unittest.TestCase):
    """#1891: every command gives a package argument the same meaning."""

    MIT = "MIT License\nPermission is hereby granted, free of charge, without restriction.\n"
    BUILD = ("entrypoints:\n  default:\n    library: built/out.txt\n    symbol: demo_init\n"
             "    build: mkdir -p built && printf 'built\\n' > built/out.txt\n")

    def setUp(self):
        root = tempfile.TemporaryDirectory()
        self.addCleanup(root.cleanup)
        self.root = Path(root.name)
        self.project = self.root/"project"
        self.project.mkdir()
        (self.root/"home").mkdir()
        # No network: git may only read local repositories, and curl always fails.
        poison = self.root/"poison-bin"
        poison.mkdir()
        (poison/"curl").write_text("#!/bin/sh\necho 'unexpected curl call' >&2\nexit 99\n")
        (poison/"curl").chmod(0o755)
        self.env = os.environ | {
            "HOME": str(self.root/"home"),
            "QUICKPACK_HOME": str(self.root/"qpk-home"),
            "PATH": f"{poison}:{os.environ.get('PATH', '')}",
            "QPK_GITHUB_API_URL": "off",
            "GIT_ALLOW_PROTOCOL": "file",
            "GIT_CONFIG_COUNT": "0",
        }
        self.env.pop("XDG_CONFIG_HOME", None)
        self.call("init", "demo")
        self.manifest = self.project/"quickpack.yaml"

    def call(self, *args, reject=False):
        r = subprocess.run([qpk, *args], cwd=self.project, env=self.env, capture_output=True, text=True, timeout=HANG_LIMIT_S)
        self.assertEqual(r.returncode != 0, reject, f"qpk {args}: rc={r.returncode}\n{r.stderr[-1500:]}")
        return r

    def clear(self, *paths):
        """Removes the folders that exist. The shared store makes its folders read-only, and rmtree cannot empty those."""
        for path in paths:
            if path.exists():
                for folder, _, _ in os.walk(path):
                    os.chmod(folder, 0o700)
                shutil.rmtree(path)

    def package(self, name, manifest):
        pkg = self.root/name
        pkg.mkdir()
        (pkg/"LICENSE").write_text(self.MIT)
        (pkg/"quickpack.yaml").write_text(manifest)
        (pkg/"src.txt").write_text(name+"\n")
        return pkg

    def git_package(self, name, manifest, fake=None):
        """Makes a git repository that `fake` redirects to, and returns its spec, pinned to a commit."""
        pkg = self.package(name, manifest)
        fake = fake or f"https://fixture.local/{name}.git"
        ident = ["-c", "user.name=Test", "-c", "user.email=test@example.invalid", "-c", "commit.gpgsign=false"]
        for args in (["init", "-q"], ["add", "-A"], ["commit", "-qm", "v1.0.0"]):
            subprocess.run(["git", *ident, *args], cwd=pkg, check=True)
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=pkg, text=True).strip()
        n = int(self.env["GIT_CONFIG_COUNT"])
        self.env |= {"GIT_CONFIG_COUNT": str(n+1),
                     f"GIT_CONFIG_KEY_{n}": f"url.file://{pkg}.insteadOf",
                     f"GIT_CONFIG_VALUE_{n}": fake}
        return f"git+{fake}@{commit}"

    def declared(self, kind, name, extra=""):
        return f"package:\n  name: {name}\n  version: 1.0.0\n{kind}  license: MIT\n{extra}"

    def pin_quickserve(self):
        """Declares `quickserve` as a local path, which the short name `qsrv` stands for."""
        pkg = self.package("local-serve", self.declared("  kind: lib\n  header: serve.h\n", "quickserve", self.BUILD))
        (pkg/"serve.h").write_text("int demo_init(void);\n")
        self.manifest.write_text(self.manifest.read_text()+"libs:\n  quickserve:\n    source: path\n    path: ../local-serve\n")
        self.call("lock")
        return self.manifest.read_bytes()

    def assert_installed(self, section, name, *path):
        others = [d for d in ("libs", "kernels", "models") if (self.project/".quickpack"/d/name).exists()]
        self.assertEqual(others, [section])
        self.assertTrue((self.project/".quickpack"/section/name).joinpath(*(path or ("src.txt",))).is_file())
        self.assertIn(f"{section}:\n  {name}:", self.manifest.read_text())

    def test_install_reads_kind_of_git_package(self):
        for kind, section in (("lib", "libs"), ("model", "models")):
            with self.subTest(kind=kind):
                name = f"git{kind}"
                self.call("install", self.git_package(name, self.declared(f"  kind: {kind}\n", name)))
                self.assert_installed(section, name)
        self.call("install", "--frozen")

    def leave_process_after_fetch(self):
        """Makes git leave a process in a session of its own, as `git maintenance --detach` does, but whatever the
        settings are. It writes `.git` again after its removal."""
        git = self.root/"poison-bin/git"
        late = ("import os, time\n"
                "for _ in range(30000):\n"
                "    if not os.path.lexists('.git'): break\n"
                "    time.sleep(0.001)\n"
                "os.mkdir('.git'); open('.git/late', 'w').close()\n")
        git.write_text(f"""#!{sys.executable}
import subprocess, sys
args = sys.argv[1:]
rc = subprocess.call([{shutil.which("git")!r}, *args])
if "fetch" in args and "-C" in args:
    open({str(self.root/"left")!r}, "w").close()
    subprocess.Popen([sys.executable, "-c", {late!r}], cwd=args[args.index("-C") + 1], start_new_session=True,
                     stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
sys.exit(rc)
""")
        git.chmod(0o755)

    def test_process_that_git_leaves_cannot_write_into_a_package(self):
        url = "https://fixture.local/late.git"
        self.git_package("late", self.declared("  kind: lib\n", "late"), url)
        repo = self.root/"late"
        (repo/"sub").mkdir()
        for name in ("LICENSE", "quickpack.yaml", "src.txt"):
            shutil.copy(repo/name, repo/"sub")
        subprocess.run(["git", "add", "-A"], cwd=repo, check=True)
        subprocess.run(["git", "-c", "user.name=Test", "-c", "user.email=test@example.invalid", "-c", "commit.gpgsign=false",
                        "commit", "-qm", "sub"], cwd=repo, check=True)
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip()
        self.leave_process_after_fetch()
        base = self.manifest.read_text()
        for shape in ("", "    subdir: sub\n", "    files: [src.txt, LICENSE, quickpack.yaml]\n"):
            with self.subTest(shape=shape):
                self.manifest.write_text(f"{base}libs:\n  late:\n    source: git\n    url: {url}\n    rev: {commit}\n{shape}")
                self.call("lock")
                self.call("install")
                self.assertTrue((self.project/".quickpack/libs/late/src.txt").is_file())
                self.assertFalse((self.project/".quickpack/libs/late/.git").exists())
                self.call("verify")
        self.assertTrue((self.root/"left").exists(), "the stand-in left no process")

    def test_git_names_that_a_disk_joins(self):
        """A commit with two names that are one on many disks is refused on every machine (#2033)."""
        fake = "https://fixture.local/joined.git"
        self.git_package("joined", self.declared("  kind: lib\n", "joined"), fake)
        repo = self.root/"joined"

        def git(*args, text=""):
            return subprocess.run(["git", "-c", "user.name=Test", "-c", "user.email=test@example.invalid", *args],
                                  cwd=repo, check=True, capture_output=True, text=True, input=text).stdout.strip()

        def commit(*names):
            # Written to the index only, because this disk may not hold all names.
            git("read-tree", "HEAD")
            for name in names:
                git("update-index", "--add", "--cacheinfo", f"100644,{git('hash-object', '-w', '--stdin', text=name)},{name}")
            done = git("commit-tree", git("write-tree"), "-p", "HEAD", "-m", "names")
            # A second commit with the same names in the same second is the same commit.
            git("update-ref", f"refs/heads/t{done}", done)
            return done

        base = self.manifest.read_text()
        clash = ("sub/Data", "sub/data")
        accents = ("\u00c9", "\u00e9")
        cases = (
            ("whole", commit("Data", "data"), "", True),
            ("accents", commit(*accents), "", not disk_keeps(self.root, accents)),
            ("folder", commit("sub/a", *clash), "    subdir: sub\n", True),
            ("folder-twin", commit("sub/a", "Sub/b"), "    subdir: sub\n", True),
            ("folder-above", commit("Lib/sub/a", "lib"), "    subdir: Lib/sub\n", True),
            ("folder-other-case", commit("Sub/a"), "    subdir: sub\n", True),
            ("files-twin", commit("sub/a", "Sub/b"), "    files: [sub]\n", True),
            ("folder-beside", commit("sub/a", "other/X", "other/x"), "    subdir: sub\n", False),
            ("files", commit("sub/a", *clash), "    files: [sub]\n", True),
            ("files-beside", commit("sub/a", "other/X", "other/x"), "    files: [sub]\n", False),
        )
        for name, sha, extra, refused in cases:
            with self.subTest(case=name):
                self.manifest.write_text(f"{base}libs:\n  joined:\n    source: git\n    url: {fake}\n    rev: {sha}\n{extra}")
                r = self.call("lock", reject=refused)
                if name == "accents":
                    self.assertEqual("treats some of its names as one" in r.stderr, refused)
                elif name == "folder-other-case":
                    self.assertIn("the commit has 'Sub/a', but not 'sub'", r.stderr)
                elif refused:
                    both = re.search("holds both '(.*?)' and '(.*?)'", r.stderr)
                    self.assertTrue(both, r.stderr[-1500:])
                    self.assertNotEqual(both[1], both[2])
                    self.assertEqual(both[1].lower(), both[2].lower())

    def test_install_reads_kind_of_github_package(self):
        spec = self.git_package("hublib", self.declared("  kind: lib\n", "hublib"), "https://github.com/fixture/hublib.git")
        self.call("install", "github:fixture/hublib@"+spec.rpartition("@")[2])
        self.assert_installed("libs", "hublib")

    def test_install_of_a_named_package_locks_its_moving_ref(self):
        """`install` finds the commit of a new package, as `add` does, and keeps it from then on."""
        pinned = self.git_package("moving", self.declared("  kind: lib\n", "moving"), "https://github.com/fixture/moving.git")
        commit = pinned.rpartition("@")[2]
        repo = self.root/"moving"
        ident = ["-c", "user.name=Test", "-c", "user.email=test@example.invalid", "-c", "commit.gpgsign=false"]
        subprocess.run(["git", "branch", "-M", "main"], cwd=repo, check=True)
        subprocess.run(["git", "tag", "v1.0.0"], cwd=repo, check=True)
        base = self.manifest.read_bytes()
        for spec in ("github:fixture/moving", "github:fixture/moving@v1.0.0", "github:fixture/moving@^1.0.0",
                     "fixture/moving@main", "fixture/moving"):
            with self.subTest(spec=spec):
                self.manifest.write_bytes(base)
                shutil.rmtree(self.project/".quickpack")
                (self.project/"quickpack.lock").unlink(missing_ok=True)
                self.call("install", spec)
                self.assert_installed("libs", "moving")
                self.assertIn("repo: fixture/moving\n", self.manifest.read_text())
                lock = (self.project/"quickpack.lock").read_bytes()
                self.assertIn(f"commit: {commit}", lock.decode())
                self.call("install", "--frozen")

        subprocess.run(["git", *ident, "commit", "-q", "--allow-empty", "-m", "later"], cwd=repo, check=True)
        self.call("install")
        self.call("install", "moving")
        self.assertEqual((self.project/"quickpack.lock").read_bytes(), lock)

    def registry(self, answers):
        """A stand-in for qsrv.ai. `answers` maps a plain name to (status, headers, body). Returns the names it was asked for."""
        asked = []

        class Serve(http.server.BaseHTTPRequestHandler):
            def do_GET(self):
                name = self.path.removeprefix("/api/packages/")
                asked.append(name)
                row = answers.get(name, (500, {}, "no such row"))
                status, headers, body = row() if callable(row) else row
                if status is None:  # silent until the client leaves
                    self.connection.settimeout(60)
                    self.connection.recv(1)
                    return
                self.send_response(status)
                for key, value in headers.items():
                    self.send_header(key, value)
                self.end_headers()
                self.wfile.write(body.encode())

            def log_message(self, *args):
                pass

        server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Serve)
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        # The real curl. Only this address is asked, because git reads local repositories only.
        self.env |= {"QPK_REGISTRY_URL": f"http://127.0.0.1:{server.server_port}", "PATH": os.environ["PATH"]}
        return asked

    def found(self, *names, repo, subdir=""):
        return 200, {}, json.dumps({"names": names, "repo": repo, "subdir": subdir, "kind": "lib", "description": "x"})

    def test_plain_name_from_the_registry(self):
        repo = self.git_package("hub", self.declared("  kind: lib\n", "hub"), "https://github.com/fixture/hub.git")
        folder = self.root/"hub/packages/tool"
        folder.mkdir(parents=True)
        (folder/"LICENSE").write_text(self.MIT)
        (folder/"quickpack.yaml").write_text(self.declared("  kind: lib\n", "tool"))
        (folder/"src.txt").write_text("tool\n")
        ident = ["-c", "user.name=Test", "-c", "user.email=test@example.invalid", "-c", "commit.gpgsign=false"]
        for args in (["add", "-A"], ["commit", "-qm", "tool"], ["branch", "-M", "main"]):
            subprocess.run(["git", *ident, *args], cwd=self.root/"hub", check=True)
        self.assertTrue(repo)
        row = self.found("0tool", "tool", repo="fixture/hub", subdir="packages/tool")
        asked = self.registry({"0tool": row, "tool": row})
        base = self.manifest.read_bytes()
        for command in ("add", "install"):
            with self.subTest(command=command):
                self.manifest.write_bytes(base)
                shutil.rmtree(self.project/".quickpack")
                (self.project/"quickpack.lock").unlink(missing_ok=True)
                asked.clear()
                r = self.call(command, "0tool")
                self.assertIn("0tool is fixture/hub//packages/tool", r.stderr)
                self.assertEqual(asked, ["0tool"])
                if command == "add":
                    self.call("install")
                self.assert_installed("libs", "tool")
                text = self.manifest.read_text()
                self.assertIn("repo: fixture/hub\n", text)
                self.assertNotIn("0tool", text+(self.project/"quickpack.lock").read_text())
        # `install` and `add` find the declared package behind its other name.
        asked.clear()
        before = self.manifest.read_bytes()
        for command in ("install", "add"):
            with self.subTest(command=command):
                self.call(command, "0tool")
                self.assertEqual(self.manifest.read_bytes(), before)
        self.assertEqual(asked, ["0tool", "0tool"])
        # Nothing else asks, and a declared name needs no registry.
        asked.clear()
        self.call("install", "tool")
        self.call("install", "--frozen")
        self.call("update", "tool")
        for args in (["update"], ["remove"], ["uninstall"], ["approve"], ["approve", "--update"]):
            with self.subTest(args=args):
                self.call(*args, "0tool", reject=True)
                self.assertEqual(self.manifest.read_bytes(), before)
        self.call("remove", "tool")
        self.assertNotIn("fixture/hub", self.manifest.read_text())
        self.assertEqual(asked, [])

    def test_approval_of_a_plain_name(self):
        """The commands that the refused install prints work, and need no registry."""
        self.git_package("built", self.declared("  kind: lib\n", "built", self.BUILD), "https://github.com/fixture/built.git")
        subprocess.run(["git", "branch", "-M", "main"], cwd=self.root/"built", check=True)
        asked = self.registry({"0built": self.found("0built", "built", repo="fixture/built")})
        r = self.call("install", "0built", reject=True)
        self.assertIn("BuildApprovalRequired", r.stderr)
        self.assertIn("qpk approve fixture/built && qpk install fixture/built\n", r.stderr)
        asked.clear()
        self.call("approve", "fixture/built")
        self.call("install", "fixture/built")
        self.assert_installed("libs", "built", "built", "out.txt")
        self.assertEqual(asked, [])

    def parent_and_child(self):
        """`parent` needs `child`, which builds. The registry knows another `child`, which is also declared as `other`."""
        other = self.git_package("other", self.declared("  kind: lib\n", "other", self.BUILD), "https://github.com/fixture/other.git")
        subprocess.run(["git", "branch", "-M", "main"], cwd=self.root/"other", check=True)
        self.package("child", self.declared("  kind: lib\n", "child", self.BUILD))
        self.package("parent", self.declared("  kind: lib\n", "parent", "libs:\n  child:\n    source: path\n    path: ../child\n"))
        self.manifest.write_text(self.manifest.read_text()+"libs:\n  parent:\n    source: path\n    path: ../parent\n"
                                 f"  other:\n    source: github\n    repo: fixture/other\n    rev: {other.rpartition('@')[2]}\n")
        return self.registry({"child": self.found("child", repo="fixture/other")})

    def test_a_dependency_of_a_dependency_keeps_its_name(self):
        """`approve` works on the package that is here, never on the one that the registry has."""
        asked = self.parent_and_child()
        child = self.project/".quickpack/libs/child/built/out.txt"
        for answers in ("the declared address", "no usable answer"):
            for locked in (False, True):
                # `--update` needs a lock.
                for args in (["approve"], ["approve", "--update"])[:1+locked]:
                    with self.subTest(answers=answers, locked=locked, args=args):
                        self.clear(self.root/"qpk-home", self.root/"home", self.project/".quickpack")
                        (self.root/"home").mkdir()
                        (self.project/"quickpack.lock").unlink(missing_ok=True)
                        if locked:
                            self.call("lock")
                        self.assertIn("approved child", self.call(*args, "child").stderr)
                        # The permit is for `child`, so only `other` stops the install now.
                        r = self.call("install", reject=True)
                        self.assertIn("unapproved build for other", r.stderr)
                        self.assertNotIn("unapproved build for child", r.stderr)
                        self.call("approve", "other")
                        self.call("install")
                        self.assertTrue(child.is_file())
            self.env |= {"QPK_REGISTRY_URL": "http://127.0.0.1:1"}
        # An entry of its own needs an address.
        before = self.manifest.read_bytes()
        for command in ("install", "add"):
            with self.subTest(command=command):
                r = self.call(command, "child", reject=True)
                self.assertIn("because another package needs it", r.stderr)
                self.assertIn(f"  qpk {command} <owner>/<repo>\n", r.stderr)
                self.assertEqual(self.manifest.read_bytes(), before)
        for command in ("lock", "update", "remove"):
            with self.subTest(command=command):
                self.assertIn("'child' is here only because another package needs it", self.call(command, "child", reject=True).stderr)
                self.assertNotIn("another package needs it", self.call(command, "nothing", reject=True).stderr)
                self.assertEqual(self.manifest.read_bytes(), before)
        self.assertEqual(asked, [])

    def test_a_bad_value_is_named_with_its_flag(self):
        """The user did not write it into quickpack.yaml, so the message names the flag, the variable or the file."""
        (self.root/"broken.yaml").write_text("kind: [\n")
        for args, said, error in (
            (("add", "../x", "--kind", "bogus"), "qpk add: --kind 'bogus' is not a kind; take one of: ", "InvalidKind"),
            (("adapt", "--kind", "bo\ngus"), "qpk adapt: --kind 'bo\\ngus' is not a kind", "InvalidKind"),
            (("lock", "--endpoint", "bad name"), "qpk: --endpoint: 'bad name' is not the name of a backend", "InvalidEndpoint"),
            (("adapt", "--overlay", str(self.root/"broken.yaml")), "broken.yaml', the file of --overlay (", None),
            (("adapt", "--overlay", str(self.root/"gone.yaml")), "gone.yaml', the file of --overlay (", None),
            (("install", "github:o/r@^bad"), "qpk install: invalid SemVer version range in 'github:o/r@^bad'", "InvalidVersion"),
            (("add", "github:o/r@^bad"), "qpk add: invalid SemVer version range in 'github:o/r@^bad'", "InvalidVersion"),
        ):
            with self.subTest(args=args):
                r = self.call(*args, reject=True)
                self.assertIn(said, r.stderr)
                self.assertNotIn("an entry in quickpack.yaml", r.stderr)
                if error:
                    self.assertTrue(r.stderr.endswith(f"\nerror: {error}\n"), r.stderr)
        self.env["QUICKSILVER_ENDPOINT"] = "bad name"
        self.assertIn("qpk: QUICKSILVER_ENDPOINT: 'bad name' is not", self.call("lock", reject=True).stderr)
        del self.env["QUICKSILVER_ENDPOINT"]

    def test_an_address_with_a_login_is_refused(self):
        """From the command line, a variable or quickpack.yaml: nothing is written, and the login is not shown."""
        secret = "Zx9token"
        https, ssh = f"https://me:{secret}@fixture.local/a", f"ssh://git:{secret}@fixture.local/a.git"
        base = self.manifest.read_text()

        def refused(*args, says):
            r = self.call(*args, reject=True)
            self.assertIn(says, r.stderr)
            self.assertTrue(r.stderr.endswith("\nerror: AddressHoldsLogin\n"), r.stderr)
            self.assertNotIn(secret, r.stdout+r.stderr)
            self.assertFalse((self.project/"quickpack.lock").exists())
            self.assertEqual([p for p in self.root.rglob("*") if p.is_file() and p != self.manifest and secret.encode() in p.read_bytes()], [])

        for args, place in (
            (("add", https), 2), (("add", f"git+{https}.git@v1", "--no-install"), 2), (("install", ssh), 2),
            (("install", "--frozen", f"HTTPS://{secret}@fixture.local/a"), 3), (("approve", https), 2), (("lock", https), 2),
            (("update", ssh), 2), (("remove", https), 2), (("why", https), 2), (("publish", "--remote", https), 3),
            (("publish", f"--remote={https}"), 2), (("add", "../a", "--unknown", https), 4), ((https,), 1),
        ):
            with self.subTest(args=args):
                refused(*args, says=f"qpk: argument {place} is an address with a login")
                self.assertEqual(self.manifest.read_text(), base)
        for name in ("QPK_REGISTRY_URL", "QPK_GITHUB_API_URL"):
            with self.subTest(variable=name):
                before = self.env.get(name)
                self.env[name] = https
                refused("install", "qwen4", says=f"qpk: {name} is an address with a login")
                self.env.pop(name) if before is None else self.env.update({name: before})
        for entry in (f"  dep: {https}\n", f"  dep:\n    source: git\n    url: {ssh}\n    rev: v1\n"):
            self.manifest.write_text(base+"libs:\n"+entry)
            for command in (("install",), ("lock",), ("list",), ("remove", "dep"), ("add", "qsrv", "--no-install")):
                with self.subTest(entry=entry, command=command):
                    refused(*command, says="the address of dependency 'dep' holds a login")
        # A user name without a password is how ssh works, and the words after `--` are for the script.
        self.manifest.write_text(base.replace("\nscripts:\n", "\nscripts:\n  show: echo\n"))
        self.call("add", "git+ssh://git@fixture.local/a.git@v1", "--name", "legal", "--kind", "lib", "--no-install")
        self.assertIn(https, self.call("run", "show", "--", https).stdout)

    def test_a_lock_with_a_login_in_an_address(self):
        """`qpk lock` and `qpk install` take it out and keep the versions; other commands stop and do not show it."""
        secret = "Zx9token"
        spec = self.git_package("dep", self.declared("  kind: lib\n", "dep"))
        self.call("install", spec)
        lock, installed = self.project/"quickpack.lock", self.project/".quickpack/.qpk-lock"
        good, commit = lock.read_text(), spec.rpartition("@")[2]
        address = "git+https://fixture.local/dep.git"
        self.assertEqual(good.count(address), 1)
        # The same entry for another kind of computer, and the login in both.
        here = re.search(r"(?m)^  (\S+/\S+/\S+):\n", good)
        other = good[here.start():].replace(here[1], "cuda/linux/x86_64", 1)
        backend, system, arch = here[1].split("/")
        for key, was, now in (("backend", backend, "cuda"), ("os", system, "linux"), ("arch", arch, "x86_64")):
            other = other.replace(f"    {key}: {was}\n", f"    {key}: {now}\n", 1)
        bad = (good+other).replace(address, f"git+https://me:{secret}@fixture.local/dep.git")
        self.assertEqual(bad.count(secret), 2)
        for command in (("install", "--frozen"), ("verify",)):
            with self.subTest(command=command):
                lock.write_text(bad)
                r = self.call(*command, reject=True)
                self.assertIn("the address of 'dep' holds a login", r.stderr)
                self.assertNotIn(secret, r.stdout+r.stderr)
                self.assertEqual(lock.read_text(), bad)
        # Only the installed copy confirms an edited lock.
        kept = installed.read_text()
        for command in (("notices",), ("citations",)):
            with self.subTest(command=command):
                r = self.call(*command, reject=True)
                self.assertTrue(r.stderr.endswith("\nerror: UnconfirmedLockEntries\n"), r.stderr[-600:])
                self.assertNotIn(secret, r.stdout+r.stderr)
                installed.write_text(bad)
                r = self.call(*command)
                installed.write_text(kept)
                self.assertIn(address, r.stdout)
                self.assertNotIn(secret, r.stdout+r.stderr)
        for command in ("install", "lock"):
            with self.subTest(command=command):
                lock.write_text(bad)
                r = self.call(command)
                self.assertNotIn(secret, r.stdout+r.stderr)
                text = lock.read_text()
                self.assertNotIn(secret, text)
                self.assertEqual(text.count(f"commit: {commit}"), 2)
                self.assertEqual(text.count("resolution: null"), 1)
                self.call("install", "--frozen")
        # The store has a copy of the lock. The next version of the store has a clean one, and rollback does not
        # bring the old one back: the install points past it, and a pointer of an older qpk is refused.
        reason = "the address of 'dep' in its lock holds a login"
        installed.write_text(installed.read_text().replace(address, f"git+https://{secret}@fixture.local/dep.git"))
        r = self.call("install", self.git_package("more", self.declared("  kind: lib\n", "more")))
        self.assertIn(reason, r.stderr)
        self.assertNotIn(secret, r.stdout+r.stderr+installed.read_text()+lock.read_text())
        slot, = (f.parents[1] for f in self.project.glob(".qpk-history/qpk-*/store/.qpk-lock") if secret in f.read_text())
        pointer = self.project/".quickpack/.qpk-previous"
        self.assertNotEqual(pointer.read_text() if pointer.exists() else None, slot.name)
        before = lock.read_bytes()
        pointer.write_text(slot.name)
        r = self.call("rollback", reject=True)
        self.assertIn(f"cannot go back to .qpk-history/{slot.name}: {reason}", r.stderr)
        self.assertTrue(r.stderr.endswith("\nerror: AddressHoldsLogin\n"), r.stderr)
        self.assertNotIn(secret, r.stdout+r.stderr)
        self.assertEqual(lock.read_bytes(), before)

    def test_the_commit_stays_when_the_login_goes(self):
        """One place decides whether an address holds or held a login, and the entry keeps its commit."""
        ident = ["-c", "user.name=Test", "-c", "user.email=test@example.invalid", "-c", "commit.gpgsign=false"]
        base, lock = self.manifest.read_text(), self.project/"quickpack.lock"
        for name, want in (("branch", "rev: main"), ("ranged", 'version: "^1.0.0"')):
            with self.subTest(want=want):
                address, _, commit = self.git_package(name, self.declared("  kind: lib\n", name))[4:].rpartition("@")
                repo = self.root/name
                subprocess.run(["git", "branch", "-M", "main"], cwd=repo, check=True)
                subprocess.run(["git", "tag", "v1.0.0"], cwd=repo, check=True)
                self.manifest.write_text(base+f"libs:\n  {name}:\n    source: git\n    url: {address}\n    {want}\n")
                lock.unlink(missing_ok=True)
                self.call("lock")
                good = lock.read_text()
                self.assertIn(f"commit: {commit}", good)
                # An entry with a login in its address, for this computer and for one of another kind.
                real = re.search(r'base_identity_sha256: "?(\S+?)"?\n', good)[1]
                here = re.search(r"(?m)^  (\S+/\S+/\S+):\n", good)
                other = good[here.start():].replace(here[1], "cuda/linux/x86_64", 1)
                for key, was, now in zip(("backend", "os", "arch"), here[1].split("/"), ("cuda", "linux", "x86_64")):
                    other = other.replace(f"    {key}: {was}\n", f"    {key}: {now}\n", 1)
                old = (good+other).replace(f"git+{address}", f"git+{address.replace('://', '://key@')}")
                old = old.replace(real, "qpk-base-inputs-v1:"+"ab"*32)
                lock.write_text(old)
                (repo/"src.txt").write_text("newer\n")
                subprocess.run(["git", *ident, "commit", "-qam", "newer"], cwd=repo, check=True)
                subprocess.run(["git", "tag", "v1.1.0"], cwd=repo, check=True)
                self.call("lock")
                text = lock.read_text()
                self.assertEqual(text.count(f"commit: {commit}"), 2, text)
                self.assertNotIn("key@", text)
                # Now the other computer. Its section has no login any more.
                self.call("lock", "--endpoint", "cuda", "--device", self.device("cuda", "linux", "x86_64"))
                text = lock.read_text()
                self.assertEqual(text.count(f"commit: {commit}"), 2, text)
                self.assertEqual(text.count(real), 2, text)

    def device(self, endpoint, system, arch):
        profile = self.root/f"{endpoint}-{system}.yaml"
        profile.write_text(f"schema_version: 1\ndevice_id: test-{endpoint}\nvendor: nvidia\nos: {system}\narch: {arch}\nendpoints: [{endpoint}]\n")
        return profile

    def test_notices_refuse_a_lock_that_nothing_confirms(self):
        """Notices and citations are published, so they come only from a lock that qpk wrote."""
        # `qpk licenses` checks the project too, so it needs a license of its own.
        (self.project/"LICENSE").write_text(self.MIT)
        self.call("install", self.git_package("dep", self.declared("  kind: lib\n", "dep")))
        lock = self.project/"quickpack.lock"
        good, address = lock.read_text(), "git+https://fixture.local/dep.git"
        self.assertEqual(good.count(address), 1)
        wrong = good.replace(address, "git+https://fixture.local/other.git")
        lock.write_text(wrong)
        written = (self.project/"THIRD_PARTY_NOTICES.md", self.project/"CITATIONS.md")
        for args in (("notices",), ("notices", "--write"), ("citations",), ("citations", "--write"), ("licenses", "--write-notices")):
            with self.subTest(args=args):
                r = self.call(*args, reject=True)
                self.assertIn("qpk cannot confirm the entries of quickpack.lock", r.stderr)
                self.assertTrue(r.stderr.endswith("\nerror: UnconfirmedLockEntries\n"), r.stderr[-600:])
                self.assertEqual(r.stdout, "")
                self.assertFalse(any(path.exists() for path in written))
        self.assertNotIn("cannot confirm", self.call("licenses").stderr)
        self.assertEqual(lock.read_text(), wrong)
        lock.write_text(good)
        self.assertIn(address, self.call("notices").stdout)
        self.call("citations", "--write")
        self.call("licenses", "--write-notices")
        self.assertTrue(all(path.exists() for path in written))

    def test_version_of_a_short_name(self):
        """`--version` replaces the range that qpk has for the short name. The user gave no other version."""
        self.call("add", "qsrv", "--version", "^0.0.7", "--no-install")
        text = self.manifest.read_text()
        self.assertRegex(text, r'version: "?\^0\.0\.7"?\n')
        self.assertNotIn("rev:", text)
        r = self.call("add", "quickdevice", "--version", "^0.0.7", "--no-install", reject=True)
        self.assertIn("'quickdevice' has no versions of its own", r.stderr)
        self.assertEqual(self.manifest.read_text(), text)

    def test_a_slot_name_is_not_a_plain_name(self):
        """Two packages need different `child` packages, so one gets a name with a suffix."""
        asked = self.parent_and_child()
        self.package("child2", self.declared("  kind: lib\n", "child", self.BUILD))
        self.package("second", self.declared("  kind: lib\n", "second", "libs:\n  child:\n    source: path\n    path: ../child2\n"))
        self.manifest.write_text(self.manifest.read_text()+"  second:\n    source: path\n    path: ../second\n")
        self.call("lock")
        slot = re.search(r"child__qpk_[0-9a-f]+", (self.project/"quickpack.lock").read_text())[0]
        self.assertIn(f"approved {slot}", self.call("approve", slot).stderr)
        for command in ("install", "add"):
            for name in (slot, "gone__qpk_0123456789abcdef"):
                with self.subTest(command=command, name=name):
                    self.call(command, name, reject=True)
        self.assertEqual(asked, [])

    def test_a_long_name_in_two_versions(self):
        """A second version adds 30 bytes to the name, and a name has at most 128 (#2090)."""
        base = self.manifest.read_text()
        for length in (98, 99):
            with self.subTest(length=length):
                name = "n" * length
                for parent, child in ((f"p{length}", f"one{length}"), (f"q{length}", f"two{length}")):
                    self.package(child, self.declared("  kind: lib\n", name))
                    self.package(parent, self.declared("  kind: lib\n", parent, f"libs:\n  {name}:\n    source: path\n    path: ../{child}\n"))
                (self.project/"quickpack.lock").unlink(missing_ok=True)
                entries = f"libs:\n  p{length}:\n    source: path\n    path: ../p{length}\n"
                self.manifest.write_text(base+entries)
                self.call("lock")
                self.manifest.write_text(base+entries+f"  q{length}:\n    source: path\n    path: ../q{length}\n")
                r = self.call("lock", reject=length > 98)
                if length > 98:
                    self.assertIn(f"qpk: 'libs/{name}' is needed in two versions, by 'p{length}' and by 'q{length}'. "
                                  f"A name that needs a second version may have at most 98 bytes, and this one has {length}.", r.stderr)
                    self.assertTrue(r.stderr.endswith("\nerror: DependencyVersionConflict\n"), r.stderr)
                else:
                    self.assertIn(f"{name}__qpk_", (self.project/"quickpack.lock").read_text())

    def test_a_dependency_of_a_user_package_keeps_its_name(self):
        asked = self.parent_and_child()
        home = self.root/"qpk-home/global"
        home.mkdir(parents=True)
        text = self.manifest.read_text().replace("path: ..", f"path: {self.root}")
        self.manifest.unlink()
        (home/"quickpack.yaml").write_text(text)
        self.call("lock", "-g")
        for args in (["approve", "-g"], ["approve"]):
            with self.subTest(args=args):
                self.assertIn("approved child", self.call(*args, "child").stderr)
        self.call("approve", "other")
        self.call("install", "-g")
        self.assertTrue((home/".quickpack/libs/child/built/out.txt").is_file())
        self.assertEqual(asked, [])

    def test_remove_of_a_left_command_removes_no_other_package(self):
        """`old` is only in the list of linked commands, and the registry gives the address of `kept` for it."""
        spec = self.git_package("kept", self.declared("  kind: lib\n", "kept"), "https://github.com/fixture/kept.git")
        asked = self.registry({"old": self.found("old", repo="fixture/kept")})
        old = self.package("old", self.declared("  kind: lib\n", "old", "bin:\n  old-cmd: src.txt\n"))
        (old/"src.txt").write_text("#!/bin/sh\n")
        (old/"src.txt").chmod(0o755)
        self.manifest.unlink()
        self.env |= {"QPK_INSTALL_DIR": str(self.root/"commands")}
        self.call("install", "fixture/kept@"+spec.rpartition("@")[2])
        listed = self.root/"qpk-home/global/quickpack.yaml"
        kept = listed.read_bytes()
        self.call("install", str(old))
        self.assertTrue((self.root/"commands/old-cmd").is_symlink())
        listed.write_bytes(kept)
        self.assertIn("stale command", self.call("remove", "old").stderr)
        self.assertFalse((self.root/"commands/old-cmd").is_symlink())
        self.assertEqual(listed.read_bytes(), kept)
        self.assertEqual(asked, [])

    def test_a_name_that_a_dependency_uses_stops_the_install(self):
        """Without a lock, qpk learns only from the download that `parent` needs another `child`. Both build."""
        self.parent_and_child()
        spec = self.git_package("hubchild", self.declared("  kind: lib\n", "child", self.BUILD), "https://github.com/fixture/child.git")
        subprocess.run(["git", "branch", "-M", "main"], cwd=self.root/"hubchild", check=True)
        self.registry({"child": self.found("child", repo="fixture/child")})
        before = self.manifest.read_bytes()
        for args in (["install", "child"], ["add", "child"]):
            with self.subTest(args=args):
                r = self.call(*args, reject=True)
                self.assertIn("'parent' needs another package with this name", r.stderr)
                self.assertIn("RegistryNameTaken", r.stderr)
                self.assertNotIn("unapproved build", r.stderr)
                self.assertEqual(self.manifest.read_bytes(), before)
                self.assertFalse((self.project/"quickpack.lock").exists())
                self.assertFalse((self.project/".quickpack/libs/child").exists())
        # The printed command gives the new one another name.
        self.call("add", "github:fixture/child", "--name", "mychild")
        self.assertIn(spec.rpartition("@")[2], (self.project/"quickpack.lock").read_text())
        self.assertIn("  mychild:\n", self.manifest.read_text())

    def test_another_command_waits_for_the_answer(self):
        self.git_package("hublib", self.declared("  kind: lib\n", "hublib"), "https://github.com/fixture/hublib.git")
        subprocess.run(["git", "branch", "-M", "main"], cwd=self.root/"hublib", check=True)
        self.package("local", self.declared("  kind: lib\n", "local"))
        self.call("install", "../local")
        go = threading.Event()
        self.addCleanup(go.set)
        row = self.found("hublib", repo="fixture/hublib")

        def answer():
            go.wait(4)
            return row

        asked = self.registry({"hublib": answer})
        run = {"cwd": self.project, "env": self.env, "stderr": subprocess.PIPE, "text": True}
        first = subprocess.Popen([qpk, "install", "hublib"], **run)
        while not asked and first.poll() is None:
            time.sleep(0.01)
        second = subprocess.Popen([qpk, "remove", "local"], **run)
        time.sleep(0.5)
        self.assertIsNone(second.poll(), "the second command did not wait")
        go.set()
        for process in (first, second):
            stderr = process.communicate(timeout=HANG_LIMIT_S)[1]
            self.assertEqual(process.returncode, 0, stderr)
        self.assert_installed("libs", "hublib")
        self.assertNotIn("local", self.manifest.read_text())

    def test_plain_name_in_an_empty_home(self):
        self.git_package("hublib", self.declared("  kind: lib\n", "hublib"), "https://github.com/fixture/hublib.git")
        subprocess.run(["git", "branch", "-M", "main"], cwd=self.root/"hublib", check=True)
        self.registry({"hublib": self.found("hublib", repo="fixture/hublib")})
        self.manifest.unlink()
        self.call("i", "hublib")
        self.assertFalse(self.manifest.exists())
        self.assertIn("repo: fixture/hublib\n", (self.root/"qpk-home/global/quickpack.yaml").read_text())
        self.assertTrue((self.root/"qpk-home/global/.quickpack/libs/hublib/src.txt").is_file())
        self.call("remove", "hublib")

    def test_registry_without_a_usable_answer(self):
        """One request, no second try, and nothing changes."""
        unknown = {"code": "unknown_package", "error": "x", "names": ["qwen4", "0mlx"]}
        others = [{"repo": "alice/tool", "subdir": ""}, {"repo": "bob/kit", "subdir": "packages/tool"}]
        answers = {
            "redirect": (302, {"Location": "/api/packages/other"}, ""),
            "other": self.found("other", "redirect", repo="fixture/other"),
            "wrong": self.found("else", repo="fixture/else"),
            "bad-repo": self.found("bad-repo", repo="../../x"),
            "html": (200, {}, "<html>"),
            "no-route": (404, {}, '{"error":"Not found"}'),
            "busy": (429, {}, "Too many requests"),
            "slow": (None, {}, ""),
            "quen4": (404, {}, json.dumps(unknown | {"matches": []})),
            "tool": (404, {}, json.dumps(unknown | {"matches": others})),
        }
        asked = self.registry(answers)
        before = self.manifest.read_bytes()
        for name in answers:
            for command in ("install", "add") if name == "tool" else ("install",):
                with self.subTest(name=name, command=command):
                    asked.clear()
                    start = time.monotonic()
                    r = self.call(command, name, reject=True)
                    self.assertLess(time.monotonic()-start, 60)
                    self.assertEqual(asked, [name])
                    self.assertEqual(self.manifest.read_bytes(), before)
                    self.assertFalse((self.project/"quickpack.lock").exists())
                    if name in ("quen4", "tool"):
                        self.assertIn(f"unknown package '{name}'", r.stderr)
                        for known in ("qwen4", "0mlx", "qsrv", "quickdevice"):
                            self.assertRegex(r.stderr, rf"Known names:.* {known}\b")
                    elif name != "other":
                        self.assertIn(f"qpk {command} <owner>/<repo>", r.stderr)
                    if name == "tool":
                        self.assertIn("  alice/tool\n  bob/kit//packages/tool\n", r.stderr)
        # The same outside a project, in an empty home: no package of the user appears.
        self.manifest.unlink()
        for name, questions, message in (
            ("busy", ["busy"], "'busy' is not declared, and its address was not found"),
            ("quen4", ["quen4"], "unknown package 'quen4'"),
            ("a$b", [], "'a$b' is not a package name or an address"),
        ):
            for command in ("install", "add"):
                with self.subTest(name=name, command=command, project=False):
                    asked.clear()
                    self.assertIn(message, self.call(command, name, reject=True).stderr)
                    self.assertEqual(asked, questions)
                    self.assertEqual(list((self.root/"qpk-home/global").iterdir()), [])

    def test_registry_is_not_asked(self):
        asked = self.registry({})
        self.call("add", "quickdevice", "--no-install")
        self.call("install", "--frozen", "typo", reject=True)
        for name in ("a$b", "a/b/c", "-", "../../../x", "caf\u00e9"):
            with self.subTest(name=name):
                self.call("install", name, reject=True)
        self.assertEqual(asked, [])
        # Only `add` and `install` take a new package, so only they ask.
        for command in ("remove", "update", "approve", "lock"):
            with self.subTest(command=command):
                self.call(command, "typo", reject=True)
        self.assertEqual(asked, [])

    def test_install_of_a_new_package_moves_no_other(self):
        """Not even when the new package builds, which installs the whole section again."""
        spec = self.git_package("kept", self.declared("  kind: lib\n", "kept"))
        url, _, old = spec[4:].rpartition("@")
        repo = self.root/"kept"
        subprocess.run(["git", "branch", "-M", "main"], cwd=repo, check=True)
        self.manifest.write_text(self.manifest.read_text()+f"libs:\n  kept:\n    source: git\n    url: {url}\n    rev: main\n")
        self.call("lock")
        (repo/"src.txt").write_text("moved\n")
        ident = ["-c", "user.name=Test", "-c", "user.email=test@example.invalid", "-c", "commit.gpgsign=false"]
        subprocess.run(["git", *ident, "commit", "-qam", "moved"], cwd=repo, check=True)
        for name, extra in (("plain", ""), ("builds", self.BUILD)):
            with self.subTest(name=name):
                new = self.git_package(name, self.declared("  kind: lib\n", name, extra))
                if extra:
                    self.call("approve", new)
                r = self.call("install", new)
                self.assertEqual("switching section" in r.stderr, bool(extra), r.stderr)
                self.assertTrue((self.project/".quickpack/libs"/name/("built/out.txt" if extra else "src.txt")).is_file())
                self.assertIn(f"commit: {old}",(self.project/"quickpack.lock").read_text())
                self.assertEqual((self.project/".quickpack/libs/kept/src.txt").read_text(), "kept\n")
        self.call("install", "--frozen")

    def test_install_without_a_name_resolves_nothing(self):
        """Only a package named on the command line is looked up; a new entry in the manifest needs `qpk lock`."""
        spec = self.git_package("moving", self.declared("  kind: lib\n", "moving")).rpartition("@")[0]
        self.manifest.write_text(self.manifest.read_text()+f"libs:\n  moving:\n    source: git\n    url: {spec[4:]}\n    rev: main\n")
        shutil.rmtree(self.root/"moving")
        r = self.call("install", reject=True)
        self.assertIn("UnboundEdge", r.stderr)
        self.assertFalse((self.project/"quickpack.lock").exists())

    def test_install_of_a_missing_ref_changes_nothing(self):
        self.git_package("moving", self.declared("  kind: lib\n", "moving"), "https://github.com/fixture/moving.git")
        before = self.manifest.read_bytes()
        for spec in ("fixture/moving@no-such-branch", "fixture/moving@^9.0.0", "fixture/moving@", "fixture/../x", "fixture/"):
            with self.subTest(spec=spec):
                self.call("install", spec, reject=True)
                self.assertEqual(self.manifest.read_bytes(), before)
                self.assertFalse((self.project/"quickpack.lock").exists())

    def test_install_keeps_kernel_without_declared_kind(self):
        self.call("install", self.git_package("nokind", self.declared("", "nokind")))
        self.assert_installed("kernels", "nokind")

    def test_approve_reads_kind_of_git_package(self):
        spec = self.git_package("approved", self.declared("  kind: lib\n", "approved", self.BUILD))
        self.call("approve", spec)
        self.call("install", spec)
        self.assert_installed("libs", "approved", "built", "out.txt")

    def test_unreadable_manifest_changes_nothing(self):
        spec = self.git_package("broken", "package: [\n")
        before = self.manifest.read_bytes()
        for command in ("add", "install"):
            with self.subTest(command=command):
                self.call(command, spec, reject=True)
                self.assertEqual(self.manifest.read_bytes(), before)
                self.assertFalse((self.project/"quickpack.lock").exists())

    def test_add_without_install_reads_kind(self):
        """#2380: `add --no-install` wrote each package from git under `kernels:`."""
        spec = self.git_package("later", self.declared("  kind: lib\n", "later"))
        self.call("add", spec, "--no-install")
        added = self.manifest.read_text()
        self.assertIn("libs:\n  later:\n", added)
        self.assertFalse((self.project/"quickpack.lock").exists())
        self.assertEqual([p for p in (self.project/".quickpack").rglob("*") if p.name in ("later", "src.txt")], [])
        # The wrong section that an older qpk wrote is corrected.
        self.manifest.write_text(added.replace("libs:\n  later:", "kernels:\n  later:"))
        self.call("add", spec, "--no-install")
        text = self.manifest.read_text()
        self.assertIn("libs:\n  later:\n", text)
        self.assertNotIn("kernels:\n", text)
        self.call("lock")
        self.call("install")
        self.assert_installed("libs", "later")

    def test_add_without_install_stops_without_a_kind(self):
        broken = self.git_package("broken", "package: [\n")
        gone = self.git_package("gone", self.declared("  kind: lib\n", "gone"))
        shutil.rmtree(self.root/"gone")
        before = self.manifest.read_bytes()
        for spec in (broken, gone):
            with self.subTest(spec=spec):
                self.assertIn("pass --kind", self.call("add", spec, "--no-install", reject=True).stderr)
                self.assertEqual(self.manifest.read_bytes(), before)
        self.call("add", gone, "--no-install", "--kind", "lib")
        self.assertIn("libs:\n  gone:\n", self.manifest.read_text())

    def test_short_name_with_another_folder(self):
        """The table knows the kind of `quickdevice`, not of another folder; `--kind` needs no download."""
        base = self.manifest.read_text()
        add = ("add", "quickdevice", "--subdir", "packages/fsopen", "--name", "part", "--no-install")
        self.assertIn("pass --kind", self.call(*add, reject=True).stderr)
        self.assertEqual(self.manifest.read_text(), base)
        self.manifest.write_text(base+"kernels:\n  part:\n    repo: quicksilver-ai/quicksilver\n"
                                 "    subdir: packages/fsopen\n    rev: old\n    size: 1 KiB   # mine\n")
        self.call(*add, "--kind", "kernel")
        text = self.manifest.read_text()
        self.assertIn("kernels:\n  part:\n", text)
        self.assertIn("    size: 1 KiB   # mine\n", text)
        self.assertNotIn("rev: old", text)

    def test_short_name_keeps_declared_pin(self):
        for command in ("install", "add"):
            with self.subTest(command=command):
                self.manifest.unlink()
                self.call("init", "demo")
                shutil.rmtree(self.root/"local-serve", ignore_errors=True)
                before = self.pin_quickserve()
                self.call("approve", "quickserve")
                self.call(command, "qsrv")
                self.assertEqual(self.manifest.read_bytes(), before)
                self.assert_installed("libs", "quickserve", "built", "out.txt")
                self.call("install", "--frozen")

    def test_add_says_that_the_package_is_declared(self):
        before = self.pin_quickserve()
        r = self.call("add", "qsrv", "--no-install")
        self.assertIn("'quickserve', already declared as path:../local-serve", r.stderr)
        self.assertIn("qpk remove quickserve", r.stderr)
        self.assertEqual(self.manifest.read_bytes(), before)
        # A flag that would change the entry is refused, not ignored.
        self.call("add", "qsrv", "--version", "^2.0.0", reject=True)
        self.assertEqual(self.manifest.read_bytes(), before)

    def test_only_confirmed_entries_get_a_resolution(self):
        """A command that names a package keeps the other entries. It may confirm them only if qpk wrote them."""
        for name in ("kept", "other", "extra"):
            self.package(name, self.declared("  kind: lib\n", name))
        self.manifest.write_text(self.manifest.read_text()+"libs:\n  kept:\n    source: path\n    path: ../kept\n"
                                 "  other:\n    source: path\n    path: ../other\n")
        self.call("install")
        lock = self.project/"quickpack.lock"
        start = {path: path.read_bytes() for path in (self.manifest, lock)}
        commands = (["add", "../extra"], ["install", "other"], ["update", "other"], ["remove", "other"])
        for edited in (False, True):
            for command in commands:
                with self.subTest(command=command, edited=edited):
                    for path, data in start.items():
                        path.write_bytes(data)
                    self.call("install")
                    # An edit of quickpack.yaml alone is the usual flow. It says nothing about the lock.
                    text, count = re.subn(r"(?m)^  version: .*$", "  version: 9.9.9", self.manifest.read_text(), count=1)
                    self.assertEqual(count, 1)
                    self.manifest.write_text(text)
                    if edited:
                        text = lock.read_text()
                        self.assertEqual(text.count("path:../kept"), 1)
                        lock.write_text(text.replace("path:../kept", "path:../nowhere"))
                    r = self.call(*command)
                    if edited:
                        self.assertIn("has entries that qpk cannot confirm", r.stderr)
                        self.assertIn("resolution: null", lock.read_text())
                        self.assertIn("incomplete resolution", self.call("verify", reject=True).stderr)
                        self.call("install")
                    else:
                        self.assertNotIn("cannot confirm", r.stderr)
                    self.assertNotIn("resolution: null", lock.read_text())
                    self.call("verify")

    def test_install_compares_a_commit_that_nothing_confirms(self):
        """A full install or lock derives the entries again. Another commit than the tag or the files show is refused."""
        for selector in ("version: ^1.0.0", "rev: main"):
            for command in ("install", "lock"):
                with self.subTest(selector=selector, command=command):
                    self.clear(self.root/"dep", self.project, self.root/"qpk-home")
                    self.project.mkdir()
                    self.call("init", "demo")
                    self.git_package("dep", self.declared("  kind: lib\n", "dep"))
                    def git(*args):
                        ident = ("-c", "user.name=Test", "-c", "user.email=test@example.invalid", "-c", "commit.gpgsign=false")
                        return subprocess.check_output(["git", *ident, *args], cwd=self.root/"dep", text=True).strip()
                    git("branch", "-M", "main")
                    git("tag", "v1.0.0")
                    good = git("rev-parse", "HEAD")
                    self.manifest.write_text(self.manifest.read_text()+"libs:\n  dep:\n    source: git\n"
                                             f"    url: https://fixture.local/dep.git\n    {selector}\n")
                    self.call("lock")
                    self.call("install")
                    (self.root/"dep/src.txt").write_text("another commit\n")
                    git("commit", "-qam", "next")
                    lock = self.project/"quickpack.lock"
                    text = lock.read_text()
                    self.assertIn(good, text)
                    wrong = text.replace(good, git("rev-parse", "HEAD"))
                    lock.write_text(wrong)
                    r = self.call(command, reject=True)
                    self.assertIn("'dep'", r.stderr)
                    self.assertIn("commit", r.stderr)
                    self.assertIn("qpk update dep", r.stderr)
                    # Not a crash after the message.
                    self.assertTrue(r.stderr.endswith("\nerror: LockedCommitMismatch\n"), r.stderr[-600:])
                    # Nothing changed, and both ways out work.
                    self.assertEqual(lock.read_text(), wrong)
                    self.assertEqual((self.project/".quickpack/libs/dep/src.txt").read_text(), "dep\n")
                    self.call("update", "dep")
                    lock.write_text(text)
                    self.call("install")
                    self.call("verify")
                    # Without the tag, the digest of the files decides.
                    git("tag", "-d", "v1.0.0")
                    lock.write_text(re.sub(r"(?m)^    resolution: .*$", "    resolution: null", text))
                    self.call(command)
                    self.assertEqual(lock.read_text(), text)
                    lock.write_text(wrong)
                    self.assertTrue(self.call(command, reject=True).stderr.endswith("\nerror: LockedCommitMismatch\n"))
                    self.assertEqual(lock.read_text(), wrong)

    def test_a_wrong_commit_is_refused_before_its_build(self):
        """A tag, and an entry without a digest, are checked before the fetch; the digest of the files before the build."""
        patch = "    patches:\n      - replace: src.txt\n        path: fix.txt\n"
        for selector, extra, drop_digest, fetched, version in (
            ("version: ^1.0.0", "", False, False, 5),
            ("rev: main", "", False, True, 5),
            ("rev: main", patch, True, False, 5),
            ("rev: main", patch, False, True, 5),
            ("rev: main", "", False, True, 4),
            ("rev: main", patch, True, False, 4),
        ):
            with self.subTest(selector=selector, patched=bool(extra), drop_digest=drop_digest, version=version):
                self.clear(self.root/"dep", self.project, self.root/"qpk-home")
                self.project.mkdir()
                self.call("init", "demo")
                (self.project/"fix.txt").write_text("patched\n")
                self.git_package("dep", self.declared("  kind: lib\n", "dep", self.BUILD if version == 5 else ""))
                def git(*args):
                    ident = ("-c", "user.name=Test", "-c", "user.email=test@example.invalid", "-c", "commit.gpgsign=false")
                    return subprocess.check_output(["git", *ident, *args], cwd=self.root/"dep", text=True).strip()
                git("branch", "-M", "main")
                git("tag", "v1.0.0")
                good = git("rev-parse", "HEAD")
                self.manifest.write_text(self.manifest.read_text()+"libs:\n  dep:\n    source: git\n"
                                         f"    url: https://fixture.local/dep.git\n    {selector}\n{extra}")
                self.call("lock")
                (self.root/"dep/other.txt").write_text("another commit\n")
                git("add", "-A")
                git("commit", "-qm", "next")
                lock = self.project/"quickpack.lock"
                wrong = lock.read_text().replace(good, git("rev-parse", "HEAD"))
                if drop_digest:
                    wrong, n = re.subn(r"(?m)^ +source_sha256: .*\n", "", wrong)
                    self.assertEqual(n, 1)
                if version == 4:
                    wrong = re.sub(r"(?m)^ +(build_mode|built): .*\n", "", wrong.replace("version: 5\n", "version: 4\n"))
                    wrong = re.sub(r"(?m)^( +)prepared_sha256: (.*)\n", r"\1sha256: \2\n\1prepared_sha256: \2\n", wrong)
                lock.write_text(wrong)
                # The second run finds what the first one left.
                for _ in range(2):
                    r = self.call("install", reject=True)
                    self.assertTrue(r.stderr.endswith("\nerror: LockedCommitMismatch\n"), r.stderr[-600:])
                    self.assertNotIn("approve", r.stderr)
                    self.assertEqual(lock.read_text(), wrong)
                    self.assertEqual(list((self.root/"qpk-home").rglob("other.txt")), [])
                self.assertFalse((self.project/".quickpack/libs/dep").exists())
                self.assertEqual("does not fit the digest of its files" in r.stderr, fetched, r.stderr[-600:])
                if version == 4:
                    self.call("update", "dep")
                    self.call("install")
                    self.call("verify")

    def test_approve_compares_a_commit_that_nothing_confirms(self):
        """`approve` writes no lock, so it compares the commits it approves, as a full install does."""
        self.git_package("dep", self.declared("  kind: lib\n", "dep", self.BUILD))
        def git(*args):
            ident = ("-c", "user.name=Test", "-c", "user.email=test@example.invalid", "-c", "commit.gpgsign=false")
            return subprocess.check_output(["git", *ident, *args], cwd=self.root/"dep", text=True).strip()
        git("branch", "-M", "main")
        good = git("rev-parse", "HEAD")
        self.manifest.write_text(self.manifest.read_text()+"libs:\n  dep:\n    source: git\n"
                                 "    url: https://fixture.local/dep.git\n    rev: main\n")
        self.call("lock")
        (self.root/"dep/other.txt").write_text("another commit\n")
        git("add", "-A")
        git("commit", "-qm", "next")
        lock = self.project/"quickpack.lock"
        text = lock.read_text()
        wrong = text.replace(good, git("rev-parse", "HEAD"))
        lock.write_text(wrong)
        unconfirmed = ("qpk approve: quickpack.lock has entries that qpk cannot confirm; run `qpk install` first, which compares them\n",
                       "\nerror: UnconfirmedLockEntries\n")
        # Named, it keeps the other entries, so it stops before the compare and says where the compare is.
        for args in (["approve"], ["approve", "dep"], ["approve", "--update", "dep"]):
            with self.subTest(args=args):
                r = self.call(*args, reject=True)
                if args == ["approve"]:
                    self.assertTrue(r.stderr.endswith("\nerror: LockedCommitMismatch\n"), r.stderr[-600:])
                else:
                    self.assertIn(unconfirmed[0], r.stderr)
                    self.assertTrue(r.stderr.endswith(unconfirmed[1]), r.stderr[-600:])
                self.assertNotIn("approved", r.stderr)
                self.assertEqual(lock.read_text(), wrong)
        # The step that the refusal prints compares the commits.
        r = self.call("install", reject=True)
        self.assertTrue(r.stderr.endswith("\nerror: LockedCommitMismatch\n"), r.stderr[-600:])
        self.assertEqual(lock.read_text(), wrong)
        # A new package is approved with the other entries as they are, so they must be confirmed.
        self.package("extra", self.declared("  kind: lib\n", "extra", self.BUILD))
        r = self.call("approve", "../extra", reject=True)
        self.assertIn(unconfirmed[0], r.stderr)
        self.assertTrue(r.stderr.endswith(unconfirmed[1]), r.stderr[-600:])
        self.assertEqual(lock.read_text(), wrong)
        # No refused run left a permit: the build of dep still asks for one.
        lock.write_text(text)
        r = self.call("install", reject=True)
        self.assertTrue(r.stderr.endswith("\nerror: BuildApprovalRequired\n"), r.stderr[-600:])
        r = self.call("approve")
        self.assertIn("\nqpk: dep build ", r.stderr)
        self.assertIn("\nqpk: approved the builds above.", r.stderr)
        self.call("install")
        # A right lock that nothing confirms: version 4 holds no proof. The printed `qpk install` confirms it.
        v4 = re.sub(r"(?m)^ +(build_mode|built): .*\n", "", lock.read_text().replace("version: 5\n", "version: 4\n"))
        v4 = re.sub(r"(?m)^( +)prepared_sha256: (.*)\n", r"\1sha256: \2\n\1prepared_sha256: \2\n", v4)
        lock.write_text(v4)
        r = self.call("approve", "../extra", reject=True)
        self.assertIn(unconfirmed[0], r.stderr)
        self.assertTrue(r.stderr.endswith(unconfirmed[1]), r.stderr[-600:])
        self.call("install")
        self.assertIn("approved extra", self.call("approve", "../extra").stderr)

    def test_install_accepts_the_files_of_another_umask(self):
        """The digest covers permissions, which come from the umask. A lock of a colleague with another one is right."""
        self.git_package("dep", self.declared("  kind: lib\n", "dep"))
        subprocess.run(["git", "branch", "-M", "main"], cwd=self.root/"dep", check=True)
        self.manifest.write_text(self.manifest.read_text()+"libs:\n  dep:\n    source: git\n"
                                 "    url: https://fixture.local/dep.git\n    rev: main\n")
        lock = self.project/"quickpack.lock"
        locks = {}
        def with_umask(mask, *args, reject=False):
            before = os.umask(mask)
            try:
                return self.call(*args, reject=reject)
            finally:
                os.umask(before)
        for mask in (0o022, 0o027, 0o077):
            lock.unlink(missing_ok=True)
            self.clear(self.project/".quickpack", self.root/"qpk-home")
            with_umask(mask, "lock")
            locks[mask] = lock.read_text()
        self.assertEqual(len(set(locks.values())), 3)
        for theirs, mine in ((0o077, 0o022), (0o022, 0o077), (0o027, 0o022)):
            with self.subTest(theirs=oct(theirs), mine=oct(mine)):
                self.clear(self.root/"qpk-home")
                lock.write_text(re.sub(r"(?m)^    resolution: .*$", "    resolution: null", locks[theirs]))
                self.assertIn("under another umask", with_umask(mine, "install").stderr)
                self.assertEqual(lock.read_text(), locks[mine])
        # An update looks up every commit again, so it needs no confirmation and refuses nothing.
        lock.write_text(re.sub(r"(?m)^    resolution: .*$", "    resolution: null", locks[0o077]))
        with_umask(0o022, "update")
        self.assertEqual(lock.read_text(), locks[0o022])
        # Other files are refused, whatever the umask.
        digest = re.search(r"prepared_sha256: .*:([0-9a-f]{64})", locks[0o022])[1]
        wrong = re.sub(r"(?m)^    resolution: .*$", "    resolution: null", locks[0o022]).replace(digest, "0"*64)
        lock.write_text(wrong)
        r = self.call("install", reject=True)
        self.assertTrue(r.stderr.endswith("\nerror: LockedCommitMismatch\n"), r.stderr[-600:])
        self.assertEqual(lock.read_text(), wrong)

    def test_rollback_confirms_only_a_lock_that_fits(self):
        """A rollback makes the lock and its copy in the store equal, so the copy confirms nothing after that."""
        for name in ("kept", "extra"):
            self.package(name, self.declared("  kind: lib\n", name))
        lock = self.project/"quickpack.lock"
        self.call("add", "../kept")
        before = self.manifest.read_bytes()
        self.call("add", "../extra")
        after = self.manifest.read_bytes()
        # quickpack.yaml still has `extra`, so the older lock does not fit.
        self.assertIn("quickpack.lock does not fit quickpack.yaml", self.call("rollback").stderr)
        self.assertIn("resolution: null", lock.read_text())
        self.assertIn("incomplete resolution", self.call("verify", reject=True).stderr)
        self.call("install")
        self.call("verify")
        self.assertEqual(self.manifest.read_bytes(), after)
        # With the older quickpack.yaml it fits.
        self.call("remove", "extra")
        self.manifest.write_bytes(after)
        self.assertNotIn("does not fit", self.call("rollback").stderr)
        self.call("verify")
        self.manifest.write_bytes(before)

    def test_rollback_names_the_commands_that_help(self):
        """Only `qpk lock` selects a version for a package that the older lock does not have."""
        self.package("kept", self.declared("  kind: lib\n", "kept"))
        self.call("add", "../kept")
        address = self.git_package("ranged", self.declared("  kind: lib\n", "ranged")).rpartition("@")[0]
        subprocess.run(["git", "tag", "v1.0.0"], cwd=self.root/"ranged", check=True)
        self.call("add", address+"@^1.0.0")
        self.assertIn("to complete it, run `qpk lock && qpk install`", self.call("rollback").stderr)
        self.call("install", reject=True)
        self.call("lock")
        self.call("install")
        self.call("verify")
        # A local folder needs no version, so `qpk install` is enough.
        self.package("near", self.declared("  kind: lib\n", "near"))
        self.call("add", "../near")
        self.assertIn("to complete it, run `qpk install`", self.call("rollback").stderr)
        self.call("install")
        self.call("verify")

    def test_add_says_what_it_replaces(self):
        for parent in ("x", "y"):
            (self.root/parent).mkdir()
            self.package(f"{parent}/util", self.declared("  kind: lib\n", "util"))
        for command in ("add", "install"):
            for old, new in (("x", "y"), ("y", "x")):
                with self.subTest(command=command, new=new):
                    self.call("add", f"../{old}/util")
                    self.assertNotIn("replaced", self.call(command, f"../{old}/util").stderr)
                    self.assertIn(f"replaced 'util' (was path:../{old}/util); to keep both, use `qpk add <spec> --name <other-name>`",
                                  self.call(command, f"../{new}/util").stderr)

    def test_plain_name_says_what_it_replaces(self):
        """The user typed only a plain name, so qpk must say that another package had the same name."""
        self.package("hublib", self.declared("  kind: lib\n", "hublib"))
        self.call("add", "../hublib")
        (self.root/"git").mkdir()
        self.git_package("git/hublib", self.declared("  kind: lib\n", "hublib"), "https://github.com/fixture/hublib.git")
        subprocess.run(["git", "branch", "-M", "main"], cwd=self.root/"git/hublib", check=True)
        self.registry({"0lib": self.found("0lib", repo="fixture/hublib")})
        self.assertIn("replaced 'hublib' (was path:../hublib)", self.call("install", "0lib").stderr)

    # Every command whose usage takes a package name, and the test that gives it a short name. `qpk resolve` was the
    # second command that missed the declared package (#1891, #2090), so a new command fails until it is listed here.
    PACKAGE_NAME_COMMANDS = {
        "why": "test_short_name_reaches_declared_package",
        "path": "test_short_name_reaches_declared_package",
        "inspect": "test_short_name_reaches_declared_package",
        "lock": "test_short_name_reaches_declared_package",
        "update": "test_short_name_reaches_declared_package",
        "approve": "test_short_name_reaches_declared_package",
        "resolve": "test_short_name_reaches_declared_package",
        "patch list": "test_short_name_reaches_declared_package",
        # One handler (runPatchOp) reads the name for every patch command.
        "patch edit": "test_short_name_reaches_declared_package",
        "patch add": "test_short_name_reaches_declared_package",
        "patch remove": "test_short_name_reaches_declared_package",
        "remove": "test_short_name_removes_declared_package",
        "uninstall": "test_short_name_removes_declared_package",
        "install": "test_short_name_keeps_declared_pin",
        "add": "test_add_says_that_the_package_is_declared",
    }
    # Names of other things: the new project, a signing key, a bundled skill.
    OTHER_NAME_COMMANDS = {"init", "key generate", "key select", "key show", "key export", "registry invite", "registry rotate",
                           "skill print", "skill install"}

    def test_every_command_with_a_package_name_is_tested(self):
        usage = self.call("--help")
        found = set()
        for line in (usage.stdout + usage.stderr).splitlines():
            if not line.startswith("  qpk "):
                continue
            words, command, alias = line.split()[1:], [], False
            for i, word in enumerate(words):
                if alias:
                    alias = False
                elif word == "|":
                    alias = True
                elif word.startswith(("<", "[")):
                    rest = words[i:]
                    end = next((j for j, w in enumerate(rest) if w.startswith("[-")), len(rest))
                    parts = {part.strip("<>[].") for token in rest[:end] for part in token.split("|")}
                    if command and parts & {"name", "dep", "spec", "target"}:
                        found.add(" ".join(command))
                    break
                else:
                    command.append(word)
        self.assertIn("resolve", found, usage.stderr)
        self.assertEqual(found, set(self.PACKAGE_NAME_COMMANDS) | self.OTHER_NAME_COMMANDS)
        for test in set(self.PACKAGE_NAME_COMMANDS.values()):
            self.assertTrue(hasattr(self, test), test)

    def test_short_name_reaches_declared_package(self):
        before = self.pin_quickserve()
        for command in (("lock",), ("approve", "--update"), ("update",), ("why",), ("path",), ("inspect",),
                        ("patch", "list")):
            for name in ("quickserve", "qsrv"):
                with self.subTest(command=command, name=name):
                    self.call(*command, name)
                    self.assertEqual(self.manifest.read_bytes(), before)
        self.call("approve", "quickserve")
        self.call("install")
        resolved = {name: self.call("resolve", name).stdout for name in ("quickserve", "qsrv")}
        self.assertIn("library: ", resolved["quickserve"])
        self.assertEqual(resolved["qsrv"], resolved["quickserve"])
        self.assertEqual(self.manifest.read_bytes(), before)

    def test_short_name_removes_declared_package(self):
        for command in ("remove", "uninstall"):
            for name in ("quickserve", "qsrv"):
                with self.subTest(command=command, name=name):
                    self.manifest.unlink()
                    self.call("init", "demo")
                    shutil.rmtree(self.root/"local-serve", ignore_errors=True)
                    self.pin_quickserve()
                    self.call(command, name)
                    self.assertNotIn("quickserve", self.manifest.read_text())

    def test_short_name_reaches_user_package(self):
        pkg = self.package("quickserve", self.declared("  kind: lib\n", "quickserve"))
        self.call("install", "-g", f"path:{pkg}")
        user = Path(self.env["QUICKPACK_HOME"])/"global/quickpack.yaml"
        before = user.read_bytes()
        for command in ("install", "update"):
            for name in ("quickserve", "qsrv"):
                with self.subTest(command=command, name=name):
                    self.call(command, "-g", name)
                    self.assertEqual(user.read_bytes(), before)

    def test_literal_name_wins_over_short_name(self):
        self.package("other", self.declared("  kind: lib\n", "other"))
        self.package("local-serve", self.declared("  kind: lib\n", "quickserve"))
        self.manifest.write_text(self.manifest.read_text()+"libs:\n  quickserve:\n    source: path\n    path: ../local-serve\n"
                                 "  qsrv:\n    source: path\n    path: ../other\n")
        self.call("lock")
        self.call("install")
        self.call("install", "qsrv")
        self.assertTrue(self.call("path", "qsrv").stdout.strip().endswith("/libs/qsrv"))
        self.assertEqual((self.project/".quickpack/libs/qsrv/src.txt").read_text(), "other\n")
        self.call("remove", "qsrv")
        self.assertFalse((self.project/".quickpack/libs/qsrv").exists())
        self.assertEqual((self.project/".quickpack/libs/quickserve/src.txt").read_text(), "local-serve\n")


if __name__ == "__main__":
    unittest.main()
