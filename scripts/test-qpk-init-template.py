#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""`qpk init --template` (#2145) through the real program.

- Every listed template makes a package that builds against this repository and passes its own test.
- Without `qs_model_vtable` in the C or C++ file, the build fails and names it.
- The same with the Quicksilver commit that the template pins, which is what a user builds. Needs the network.
- That commit contains the previous qpk release, so a pull request with a new version must move it.
- With a qsrv: `qsrv check-abi` accepts each library, and a server answers with the prompt.
- A file or link in the way stops it before anything is written.

Usage: scripts/test-qpk-init-template.py <path-to-qpk> [path-to-qsrv]
"""

import json
import os
import pathlib
import re
import subprocess
import sys
import tempfile
import time
import unittest
import urllib.request

ROOT = pathlib.Path(__file__).resolve().parent.parent
QPK = ""
QSRV = None
SUFFIX = ".dylib" if sys.platform == "darwin" else ".so"
# Of the package name: the name in build.zig.zon and of the library.
IDENTS = {"my-model": "my_model", "3d": "_3d", "test": "_test"}
# On a Mac, so that qsrv does not depend on the machine of the test. On Linux, qsrv looks at the machine, as for a user.
DEVICE = """device_id: apple-m4
name: Apple M4
vendor: apple
os: macos
arch: arm64
gpu_family: apple9
endpoints: [metal, cpu]
"""


def snapshot(folder):
    found = {}
    for path in sorted(folder.rglob("*")):
        rel = str(path.relative_to(folder))
        found[rel] = os.readlink(path) if path.is_symlink() else path.read_bytes() if path.is_file() else None
    return found


class InitTemplate(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(prefix="qpk-init-template-")
        self.addCleanup(tmp.cleanup)
        self.top = pathlib.Path(tmp.name).resolve()
        self.work = self.top / "work"
        self.work.mkdir()
        home = self.top / "home"
        home.mkdir()
        self.env = {k: v for k, v in os.environ.items() if not k.startswith(("QPK_", "QSRV_", "QUICKPACK_", "QUICKSILVER_", "QUICKDEVICE_"))}
        self.env["HOME"] = str(home)

    def run_in(self, folder, *argv, env=None):
        return subprocess.run(argv, cwd=folder, env=env or self.env, capture_output=True, text=True, timeout=900)

    def init(self, *args):
        return self.run_in(self.work, QPK, "init", *args)

    def templates(self):
        listed = self.init("--list-templates")
        self.assertEqual(listed.returncode, 0, listed.stderr)
        return [line.split()[0] for line in listed.stdout.splitlines()]

    def test_list_writes_nothing(self):
        self.assertEqual(self.templates(), ["model-zig", "model-c", "model-cpp"])
        self.assertEqual(snapshot(self.work), {})

    def test_unknown_template(self):
        done = self.init("--template", "model-cobol")
        self.assertNotEqual(done.returncode, 0)
        self.assertIn("model-cobol", done.stderr)
        self.assertIn("model-zig", done.stderr)
        self.assertEqual(snapshot(self.work), {})

    def test_existing_file_stops_it(self):
        (self.work / "src").mkdir()
        (self.work / "src/model.zig").write_text("// mine\n")
        before = snapshot(self.work)
        done = self.init("--template", "model-zig", "my-model")
        self.assertNotEqual(done.returncode, 0)
        self.assertIn("src/model.zig", done.stderr)
        self.assertEqual(snapshot(self.work), before)

    def test_force_replaces_only_template_files(self):
        (self.work / "src").mkdir()
        (self.work / "src/model.zig").write_text("// mine\n")
        (self.work / "src/other.zig").write_text("// other\n")
        done = self.init("--template", "model-zig", "--force", "my-model")
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertIn("qs_model_vtable", (self.work / "src/model.zig").read_text())
        self.assertEqual((self.work / "src/other.zig").read_text(), "// other\n")

    def test_links_are_refused(self):
        outside = self.top / "outside"
        outside.mkdir()
        (outside / "file").write_text("keep\n")
        for link, target in (("src", outside), ("build.zig", outside / "file"), ("build.zig", outside / "missing")):
            for force in ([], ["--force"]):
                with self.subTest(link=link, target=target.name, force=force):
                    (self.work / link).symlink_to(target)
                    before = snapshot(self.work), snapshot(outside)
                    done = self.init("--template", "model-zig", *force, "my-model")
                    self.assertNotEqual(done.returncode, 0)
                    self.assertNotIn("--force", done.stderr)
                    self.assertEqual((snapshot(self.work), snapshot(outside)), before)
                    (self.work / link).unlink()

    @unittest.skipIf(os.geteuid() == 0, "root can write into every folder")
    def test_failed_write_says_how_to_go_on(self):
        recipes = self.work / "recipes"
        recipes.mkdir(mode=0o555)
        done = self.init("--template", "model-zig", "my-model")
        recipes.chmod(0o755)
        self.assertNotEqual(done.returncode, 0)
        self.assertIn("recipes/metal/default.yaml", done.stderr)
        self.assertRegex(done.stderr, r"\d+ of \d+ files are written\. .* --force")
        self.assertTrue((self.work / "quickpack.yaml").is_file())
        again = self.init("--template", "model-zig", "--force", "my-model")
        self.assertEqual(again.returncode, 0, again.stderr)
        self.assertTrue((recipes / "metal/default.yaml").is_file())

    def pinned_commit(self):
        return re.search(r"/archive/([0-9a-f]{40})\.tar\.gz", (self.work / "build.zig.zon").read_text())[1]

    def test_pin_contains_the_previous_release(self):
        done = self.init("--template", "model-zig", "my-model")
        self.assertEqual(done.returncode, 0, done.stderr)
        version = re.search(r"(?m)^  version: (\d+)\.(\d+)\.(\d+)$", (ROOT / "packages/quickpack/quickpack.yaml").read_text())
        own = tuple(int(n) for n in version.groups())
        repo = self.top / "repo"
        repo.mkdir()

        def git(*args):
            run = self.run_in(repo, "git", *args)
            self.assertEqual(run.returncode, 0, run.stderr)
            return run.stdout

        git("init", "-q")
        git("remote", "add", "origin", "https://github.com/quicksilver-ai/quicksilver")
        tags = re.findall(r"refs/tags/qpk-v(\d+)\.(\d+)\.(\d+)$", git("ls-remote", "--tags", "origin"), re.M)
        previous = "refs/tags/qpk-v{}.{}.{}".format(*max(t for t in (tuple(map(int, tag)) for tag in tags) if t < own))
        pin = self.pinned_commit()
        git("fetch", "-q", "--filter=tree:0", "origin", pin, f"{previous}:{previous}")
        contains = self.run_in(repo, "git", "merge-base", "--is-ancestor", previous, pin)
        self.assertEqual(contains.returncode, 0, f"move TEMPLATE_QUICKSILVER_COMMIT: {pin} does not contain {previous}. {contains.stderr}")

    def test_every_template_builds_with_its_pinned_commit(self):
        # A new global cache, so that Zig downloads the commit and checks its hash.
        env = dict(self.env, ZIG_LOCAL_CACHE_DIR=str(self.top / "cache"), ZIG_GLOBAL_CACHE_DIR=str(self.top / "global-cache"))
        for template in self.templates():
            with self.subTest(template=template):
                self.work = self.top / template
                self.work.mkdir()
                done = self.init("--template", template, "my-model")
                self.assertEqual(done.returncode, 0, done.stderr)
                built = self.run_in(self.work, "zig", "build", env=env)
                for wait in (10, 60):
                    if not re.search(r"bad HTTP response code: '5\d\d ", built.stderr):
                        break
                    time.sleep(wait)  # GitHub has a problem, not the template
                    built = self.run_in(self.work, "zig", "build", env=env)
                self.assertEqual(built.returncode, 0, built.stderr[-4000:])
                if QSRV and template.startswith("model-"):
                    self.check_abi(f"zig-out/lib/libmy_model{SUFFIX}")
                    self.serve(f"zig-out/lib/libmy_model{SUFFIX}")

    def use_this_repository(self):
        zon = self.work / "build.zig.zon"
        text, count = re.subn(
            r'\.url = "https://[^"]+",\s*\.hash = "[^"]+",',
            lambda _: f'.path = "{os.path.relpath(ROOT, self.work)}",',
            zon.read_text(),
        )
        self.assertEqual(count, 1, "the quicksilver dependency of build.zig.zon was not found")
        zon.write_text(text)

    def test_every_template_builds_and_serves(self):
        cache = self.top / "cache"
        env = dict(self.env, ZIG_LOCAL_CACHE_DIR=str(cache))
        # The caller's global cache: with the new HOME, Zig would build everything again.
        env["ZIG_GLOBAL_CACHE_DIR"] = os.environ.get("ZIG_GLOBAL_CACHE_DIR") or str(pathlib.Path.home() / ".cache/zig")
        for template in self.templates():
            # The names go through the same code for every template.
            for name in IDENTS if template == "model-zig" else ("my-model",):
                ident = IDENTS[name]
                with self.subTest(template=template, name=name):
                    self.work = self.top / f"{template}-{name}"
                    self.work.mkdir()
                    done = self.init("--template", template, name)
                    self.assertEqual(done.returncode, 0, done.stderr)
                    library = f"zig-out/lib/lib{ident}{SUFFIX}"
                    self.assertIn(f"qsrv --engine ./{library} --model ./model", done.stderr)
                    self.use_this_repository()
                    built = self.run_in(self.work, "zig", "build", "install", "test", env=env)
                    self.assertEqual(built.returncode, 0, built.stderr[-4000:])
                    self.assertTrue((self.work / library).is_file())
                    if QSRV and template.startswith("model-") and name == "my-model":
                        self.check_abi(library)
                        self.serve(library)
                    source = {"model-c": "src/model.c", "model-cpp": "src/model.cpp"}.get(template)
                    if source:
                        self.missing_function_stops_the_build(self.work / source, env)

    def missing_function_stops_the_build(self, source, env):
        text = source.read_text()
        self.assertEqual(text.count("qs_model_vtable("), 1)
        source.write_text(text.replace("qs_model_vtable(", "another_name("))
        built = self.run_in(self.work, "zig", "build", env=env)
        self.assertNotEqual(built.returncode, 0)
        self.assertIn("qs_model_vtable", built.stderr)

    def check_abi(self, library):
        done = self.run_in(self.work, QSRV, "check-abi", "--engine", f"./{library}", "--json")
        report = json.loads(done.stdout)
        self.assertTrue(report["ok"], report)
        status = {c["id"]: c["status"] for c in report["checks"]}
        self.assertEqual(status["model_registered"], "pass", report)
        self.assertEqual(status["open_missing_model"], "pass", report)

    def serve(self, library):
        env = dict(self.env)
        if sys.platform == "darwin":
            device = self.top / "device.yaml"
            device.write_text(DEVICE)
            env.update(QUICKDEVICE_FILE=str(device), QUICKSILVER_ENDPOINT="metal")
        log_path = self.top / "serve.log"
        with open(log_path, "wb") as log:
            server = subprocess.Popen(
                [QSRV, "--engine", f"./{library}", "--model", "./model", "--served-model-name", "echo", "--port", "0"],
                cwd=self.work, env=env, stdout=log, stderr=log,
            )
        try:
            end = time.monotonic() + 60
            while not (found := re.search(r"listening=127\.0\.0\.1:(\d+)", log_path.read_text(errors="replace"))):
                if server.poll() is not None or time.monotonic() > end:
                    self.fail(f"qsrv does not listen:\n{log_path.read_text(errors='replace')}")
                time.sleep(0.05)
            body = {"model": "echo", "temperature": 0, "messages": [{"role": "user", "content": "Hello"}]}
            request = urllib.request.Request(
                f"http://127.0.0.1:{found[1]}/v1/chat/completions",
                json.dumps(body).encode(), {"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(request, timeout=60) as reply:
                answer = json.load(reply)
            self.assertEqual(answer["choices"][0]["message"]["content"], "Hello")
        finally:
            server.terminate()
            server.wait(timeout=60)


if __name__ == "__main__":
    if len(sys.argv) not in (2, 3):
        sys.exit(__doc__)
    QPK = os.path.abspath(sys.argv[1])
    QSRV = os.path.abspath(sys.argv[2]) if len(sys.argv) == 3 else None
    unittest.main(argv=sys.argv[:1])
