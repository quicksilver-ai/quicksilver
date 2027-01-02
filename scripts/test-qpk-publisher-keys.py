#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""`publisher_key:` names the key that must sign the release of a dependency.

Real signed releases of several publishers, on a loopback server in place of GitHub. Usage: [qpk]
"""
import hashlib
import http.server
import io
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import tarfile
import tempfile
import threading
import unittest

QPK = Path("zig-out/bin/qpk").resolve()
HANG_LIMIT_S = 300
MIT = "MIT License\nPermission is hereby granted, free of charge, to any person obtaining a copy.\n"
IDENT = ["-c", "user.name=Test", "-c", "user.email=test@example.invalid", "-c", "commit.gpgsign=false", "-c", "tag.gpgsign=false"]


class Key:
    def __init__(self, folder, name):
        self.path = folder/name
        subprocess.run(["ssh-keygen", "-q", "-t", "ed25519", "-N", "", "-C", "", "-f", self.path], check=True)
        self.line = " ".join(self.path.with_suffix(".pub").read_text().split()[:2])
        self.fingerprint = subprocess.check_output(["ssh-keygen", "-lf", self.path], text=True).split()[1]


class GitHub:
    """The release list and the release files of every repository. The download address has no repository in
    it, so each package needs its own tags."""

    def __init__(self):
        self.releases = {}
        self.files = {}
        self.asked = []
        hub = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_GET(self):
                path = self.path.split("?")[0]
                hub.asked.append(path)
                if path.startswith("/repos/"):
                    found = hub.releases.get(path.removeprefix("/repos/").removesuffix("/releases").lower())
                    body = None if found is None else json.dumps(found).encode()
                else:
                    body = hub.files.get(path)
                self.send_response(404 if body is None else 200)
                self.send_header("Content-Length", str(len(body or b"")))
                self.end_headers()
                self.wfile.write(body or b"")

        self.server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_port}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def stop(self):
        self.server.shutdown()
        self.server.server_close()


def archive(name, files):
    out = io.BytesIO()
    with tarfile.open(fileobj=out, mode="w:gz") as tar:
        for path, text in files.items():
            info = tarfile.TarInfo(path)
            info.size = len(text)
            tar.addfile(info, io.BytesIO(text.encode()))
    return out.getvalue()


class PublisherKeys(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.keys_dir = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.keys_dir.cleanup)
        cls.k1, cls.k2, cls.k3 = (Key(Path(cls.keys_dir.name), name) for name in ("k1", "k2", "k3"))

    def setUp(self):
        root = tempfile.TemporaryDirectory()
        self.addCleanup(root.cleanup)
        self.root = Path(root.name)
        self.hub = GitHub()
        self.addCleanup(self.hub.stop)
        self.count = 0
        (self.root/"home").mkdir()
        self.env = {k: v for k, v in os.environ.items() if k not in ("XDG_CONFIG_HOME", "XDG_DATA_HOME")} | {
            "HOME": str(self.root/"home"),
            "QUICKPACK_HOME": str(self.root/"qpk-home"),
            "QPK_GITHUB_API_URL": self.hub.url,
            "GIT_ALLOW_PROTOCOL": "file",
            "GIT_CONFIG_COUNT": "0",
        }

    def publish(self, repo, key, needs="", schema=1, ready_built=False, version="1.0.0"):
        """Releases the one package of `repo`, signed by `key` (None: without a signature). Returns its commit."""
        name = repo.split("/")[1]
        files = {
            "LICENSE": MIT,
            "quickpack.yaml": f"schema: {schema}\npackage:\n  name: {name}\n  version: {version}\n  kind: lib\n  license: MIT\n{needs}",
            "src.txt": f"{name} {version}\n",
        }
        folder = self.root/"repos"/repo
        if not folder.exists():
            folder.mkdir(parents=True)
            subprocess.run(["git", "init", "-q", "-b", "main"], cwd=folder, check=True)
            n = int(self.env["GIT_CONFIG_COUNT"])
            self.env |= {"GIT_CONFIG_COUNT": str(n+1), f"GIT_CONFIG_KEY_{n}": f"url.file://{folder}.insteadOf",
                         f"GIT_CONFIG_VALUE_{n}": f"https://github.com/{repo}.git"}
        for path, text in files.items():
            (folder/path).write_text(text)
        tag = f"{name}-v{version}"
        for args in (["add", "-A"], ["commit", "-qm", tag], ["tag", "-a", "-m", tag, tag]):
            subprocess.run(["git", *IDENT, *args], cwd=folder, check=True)
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=folder, text=True).strip()

        source = f"{name}-{version}-source.tar.gz"
        made = {source: archive(name, files)}
        assets = [{"name": source, "kind": "source"}]
        if ready_built:
            machine = {"os": {"Darwin": "macos"}.get(platform.system(), "linux"),
                       "arch": {"aarch64": "arm64", "arm64": "arm64"}.get(platform.machine(), "x86_64")}
            if machine["os"] == "macos":
                machine["min_os"] = "11.0"
            # Nobody gets to its content here: the tests only look at who asks for it.
            made[f"{name}-{version}-ready.tar.gz"] = b"not an archive"
            assets.append({"name": f"{name}-{version}-ready.tar.gz", "kind": "prebuilt", **machine,
                           "binaries": [{"path": "libx.so", "sha256": "a"*64}]})
        for asset in assets:
            asset["sha256"] = hashlib.sha256(made[asset["name"]]).hexdigest()
        made["release.json"] = json.dumps({
            "schema": 1, "package": name, "version": version, "tag": tag, "commit": commit,
            "source_archive": source, "source_layout": "package_root", "assets": assets}).encode()
        if key:
            made["release.pub"] = (key.line+"\n").encode()
        sums = "".join(f"{hashlib.sha256(data).hexdigest()}  {file}\n" for file, data in sorted(made.items()))
        made["SHA256SUMS"] = sums.encode()
        if key:
            made["SHA256SUMS.sig"] = subprocess.run(["ssh-keygen", "-q", "-Y", "sign", "-f", key.path, "-n", "qpk-release"],
                                                    input=sums.encode(), capture_output=True, check=True).stdout
        for file, data in made.items():
            self.hub.files[f"/download/{tag}/{file}"] = data
        self.hub.releases.setdefault(repo.lower(), []).append({
            "tag_name": tag, "draft": False, "prerelease": False, "target_commitish": "main",
            "assets": [{"name": file, "browser_download_url": f"{self.hub.url}/download/{tag}/{file}"} for file in made]})
        return commit

    @staticmethod
    def entry(repo, *keys, selector="version: ^1.0.0"):
        text = f"  {repo.split('/')[1]}:\n    source: github\n    repo: {repo}\n    {selector}\n"
        return text+("    publisher_key:\n"+"".join(f"      - {key.line}\n" for key in keys) if keys else "")

    def project(self, *entries, schema=2):
        """A new project with these dependencies."""
        self.count += 1
        folder = self.root/f"project{self.count}"
        folder.mkdir()
        (folder/"quickpack.yaml").write_text(f"schema: {schema}\npackage:\n  name: app\n  version: 0.1.0\nlibs:\n"+"".join(entries))
        return folder

    def qpk(self, folder, *args, refused=None, env=None):
        """Runs qpk without a terminal. With `refused`, it must stop and say each of these texts."""
        r = subprocess.run([QPK, *args], cwd=folder, env=self.env | (env or {}), stdin=subprocess.DEVNULL,
                           capture_output=True, text=True, timeout=HANG_LIMIT_S)
        said = f"qpk {args}: rc={r.returncode}\n{r.stdout[-800:]}{r.stderr[-3000:]}"
        self.assertEqual(r.returncode != 0, refused is not None, said)
        for text in refused or ():
            self.assertIn(text, r.stderr, said)
        return r

    def assert_installed(self, folder, *names):
        """Resolves and installs the project, and looks for these packages."""
        self.qpk(folder, "lock")
        self.qpk(folder, "install")
        for name in names:
            self.assertTrue((folder/".quickpack"/"libs"/name/"src.txt").is_file(), name)

    def assert_refused(self, folder, *texts):
        self.qpk(folder, "lock", refused=texts)
        self.assertFalse((folder/"quickpack.lock").exists())
        self.assertFalse((folder/".quickpack"/"libs").exists() and any((folder/".quickpack"/"libs").iterdir()))

    def test_the_named_key_must_sign(self):
        self.publish("bob/child", self.k1)
        self.publish("bob/plain", None)
        good = self.project(self.entry("bob/child", self.k1))
        self.assert_installed(good, "child")
        self.assert_refused(self.project(self.entry("bob/child", self.k2)), self.k1.fingerprint, f"'app' allows {self.k2.fingerprint}")
        self.assert_refused(self.project(self.entry("bob/plain", self.k1)), "no valid signature", self.k1.fingerprint)
        # A list is for the time when a publisher changes its key.
        both = self.project(self.entry("bob/child", self.k2, self.k1))
        self.assert_installed(both, "child")

        # The lock holds the files, also in a new copy and without the store of this computer.
        lock = (good/"quickpack.lock").read_bytes()
        copy = self.project(self.entry("bob/child", self.k1))
        (copy/"quickpack.lock").write_bytes(lock)
        self.qpk(copy, "install", "--frozen", env={"QUICKPACK_HOME": str(self.root/"other-store")})
        self.assertTrue((copy/".quickpack"/"libs"/"child"/"src.txt").is_file())
        self.assertEqual((copy/"quickpack.lock").read_bytes(), lock)

        # Another key in the file is a new question, although the version is the same.
        (good/"quickpack.yaml").write_text((good/"quickpack.yaml").read_text().replace(self.k1.line, self.k2.line))
        for command in "install", "lock":
            self.qpk(good, command, refused=[self.k2.fingerprint])
        self.assertEqual((good/"quickpack.lock").read_bytes(), lock)

    def test_a_changed_release_is_refused(self):
        self.publish("bob/child", self.k1)
        sums = "/download/child-v1.0.0/SHA256SUMS"
        self.hub.files[sums] = self.hub.files[sums]+b"0"*64+b"  more\n"
        self.assert_refused(self.project(self.entry("bob/child", self.k1)), "no valid signature")

    def parents(self, first, second):
        """Two packages that need `bob/child`, and name these keys for it."""
        for repo, keys in (("alice/one", first), ("carol/two", second)):
            self.publish(repo, self.k3, needs="libs:\n"+self.entry("bob/child", *keys), schema=2 if keys else 1)

    def test_every_parent_must_be_satisfied(self):
        for first, second, parent in ([self.k1], [self.k2], "two"), ([], [self.k2], "two"), ([self.k2], [], "one"):
            with self.subTest(first=len(first), second=len(second)):
                self.hub.releases.clear()
                self.env["GIT_CONFIG_COUNT"] = "0"
                shutil.rmtree(self.root/"repos", ignore_errors=True)
                self.publish("bob/child", self.k1)
                self.parents(first, second)
                for order in (["alice/one", "carol/two"], ["carol/two", "alice/one"]):
                    self.assert_refused(self.project(*map(self.entry, order), schema=1), self.k1.fingerprint, f"'{parent}' allows {self.k2.fingerprint}")

    def test_parents_that_agree_share_one_package(self):
        self.publish("bob/child", self.k1)
        self.parents([self.k1, self.k2], [self.k1])
        for order in (["alice/one", "carol/two"], ["carol/two", "alice/one"]):
            folder = self.project(*map(self.entry, order), schema=1)
            self.assert_installed(folder, "one", "two", "child")
            self.assertEqual(len(list((folder/".quickpack"/"libs").iterdir())), 3)

    def test_a_later_parent_asks_about_the_package_that_is_there(self):
        self.publish("bob/child", self.k1)
        self.parents([], [self.k1])
        folder = self.project(self.entry("alice/one"), schema=1)
        self.assert_installed(folder, "one", "child")
        self.qpk(folder, "add", "carol/two@^1.0.0")
        self.assert_installed(folder, "one", "two", "child")

        # The same with a key that the package there does not have.
        self.publish("dave/three", self.k3, needs="libs:\n"+self.entry("bob/child", self.k2), schema=2)
        before = [(folder/name).read_bytes() for name in ("quickpack.yaml", "quickpack.lock")]
        self.qpk(folder, "add", "dave/three@^1.0.0", refused=[self.k1.fingerprint, f"'three' allows {self.k2.fingerprint}"])
        self.assertEqual([(folder/name).read_bytes() for name in ("quickpack.yaml", "quickpack.lock")], before)

    def test_a_revoked_key_is_never_accepted(self):
        self.publish("bob/child", self.k1)
        home = self.project(self.entry("bob/child", self.k1))
        self.qpk(home, "trust", "revoke", "nonsense", refused=["SHA256:"])
        self.qpk(home, "trust", "revoke", self.k1.fingerprint)
        self.assertIn(self.k1.fingerprint, self.qpk(home, "trust", "list").stdout)
        self.assert_refused(home, self.k1.fingerprint, "revoked")
        # Also if the user trusts the publisher, and with the option.
        self.qpk(home, "trust", "add", "bob", self.k1.line)
        self.assert_refused(self.project(self.entry("bob/child"), schema=1), "revoked")
        self.assert_refused(home, "revoked")

    def test_a_named_key_never_stands_beside_a_known_one(self):
        self.publish("BOB/child", self.k1)
        folder = self.project(self.entry("BOB/child", self.k1))
        self.qpk(folder, "trust", "add", "bob", self.k2.line)
        self.assert_refused(folder, self.k1.fingerprint, self.k2.fingerprint)
        # With the user's key too, both hold.
        self.qpk(folder, "trust", "add", "bob", self.k1.line)
        self.assert_installed(folder, "child")

    def asks_for_ready_built(self, folder):
        self.hub.asked.clear()
        r = subprocess.run([QPK, "lock"], cwd=folder, env=self.env, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=HANG_LIMIT_S)
        return "/download/child-v1.0.0/child-1.0.0-ready.tar.gz" in self.hub.asked, r

    def test_which_file_can_take_the_place_of_the_question(self):
        """A ready-built archive of an unknown publisher needs a yes of the user, or a key that a trusted file names."""
        self.publish("bob/child", self.k1, ready_built=True)
        needs = "libs:\n"+self.entry("bob/child", self.k1)
        commit = self.publish("alice/parent", self.k2, needs=needs, schema=2)
        for what, entry, trusted in (
            ("the user's own file", self.entry("bob/child", self.k1), True),
            ("nobody names a key", self.entry("bob/child"), False),
            ("a release whose key the user's file names", self.entry("alice/parent", self.k2), True),
            ("a full commit that the user wrote", self.entry("alice/parent", selector=f"rev: {commit}"), True),
            ("a release of a publisher that nobody knows", self.entry("alice/parent"), False),
            ("a branch", self.entry("alice/parent", selector="rev: main"), False),
        ):
            with self.subTest(what=what):
                asked, r = self.asks_for_ready_built(self.project(entry))
                self.assertEqual(asked, trusted, r.stderr[-3000:])
                if not trusted:
                    self.assertEqual(r.returncode, 0, r.stderr[-3000:])
                    self.assertIn("is not trusted", r.stderr)

    def test_an_unknown_parent_still_restricts(self):
        self.publish("bob/child", self.k1)
        self.publish("alice/parent", None, needs="libs:\n"+self.entry("bob/child", self.k2), schema=2)
        self.assert_refused(self.project(self.entry("alice/parent"), schema=1), f"'parent' allows {self.k2.fingerprint}")

    def test_publish_asks_for_the_key_of_another_publisher(self):
        folder = self.root/"app"
        folder.mkdir()
        (folder/"LICENSE").write_text(MIT)
        for args in (["init", "-q", "-b", "main"], ["remote", "add", "origin", "https://github.com/alice/app.git"]):
            subprocess.run(["git", *args], cwd=folder, check=True)
        says = "'child' is from another publisher"
        for entry, refused in (
            (self.entry("bob/child"), True),
            (self.entry("bob/child", self.k1), False),
            (self.entry("alice/child"), False),
            (self.entry("quicksilver-ai/child"), False),
        ):
            with self.subTest(entry=entry):
                (folder/"quickpack.yaml").write_text("schema: 2\npackage:\n  name: app\n  version: 0.1.0\n  kind: lib\n  license: MIT\nlibs:\n"+entry)
                subprocess.run(["git", *IDENT, "add", "-A"], cwd=folder, check=True)
                subprocess.run(["git", *IDENT, "commit", "-qm", "app"], cwd=folder, check=True)
                # The other packages do not exist, so each check ends with an error, but not with this one.
                r = self.qpk(folder, "publish", "--check", refused=[says] if refused else [])
                self.assertEqual(says in r.stderr, refused, r.stderr[-2000:])

        # The message says that `qpk add` writes the key if the user trusts the publisher. Then the check passes.
        self.publish("bob/child", self.k1)
        self.qpk(folder, "trust", "add", "bob", self.k1.line)
        (folder/".gitignore").write_text(".quickpack/\n")
        (folder/"quickpack.yaml").write_text("package:\n  name: app\n  version: 0.1.0\n  kind: lib\n  license: MIT\nlibs:\n"+self.entry("bob/child"))
        for args in (["add", "-A"], ["commit", "-qm", "without a key"]):
            subprocess.run(["git", *IDENT, *args], cwd=folder, check=True)
        self.assertIn("`qpk add` writes both", self.qpk(folder, "publish", "--check", refused=[says]).stderr)
        self.qpk(folder, "add", "bob/child@^1.0.0")
        # Every release needs these two files.
        self.qpk(folder, "notices", "--write")
        self.qpk(folder, "citations", "--write")
        for args in (["add", "-A"], ["commit", "-qm", "with the key"]):
            subprocess.run(["git", *IDENT, *args], cwd=folder, check=True)
        self.assertIn("ok v0.1.0", self.qpk(folder, "publish", "--check").stdout)

    def test_add_names_the_keys_that_the_user_trusts(self):
        self.publish("bob/child", self.k1)
        folder = self.project("  x: {source: path, path: ../x}\n", schema=1)
        (folder/"quickpack.yaml").write_text("package:\n  name: app\n  version: 0.1.0\n")
        self.qpk(folder, "trust", "add", "bob", self.k1.line)
        self.qpk(folder, "add", "bob/child@^1.0.0")
        text = (folder/"quickpack.yaml").read_text()
        self.assertTrue(text.startswith("schema: 2\n"), text)
        self.assertIn(self.k1.line, text)
        # After a change of the key, the same command writes the new ones.
        self.qpk(folder, "trust", "add", "bob", self.k2.line)
        self.qpk(folder, "add", "bob/child@^1.0.0")
        text = (folder/"quickpack.yaml").read_text()
        self.assertIn(self.k1.line, text)
        self.assertIn(self.k2.line, text)
        self.qpk(folder, "install", "--frozen")


if __name__ == "__main__":
    if len(sys.argv) > 1 and not sys.argv[1].startswith("-") and "." not in sys.argv[1].split("/")[-1]:
        QPK = Path(sys.argv.pop(1)).resolve()
    unittest.main()
