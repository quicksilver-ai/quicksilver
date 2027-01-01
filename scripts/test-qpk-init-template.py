#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""`qpk init --template` (#2145) through the real program.

- Every listed template makes a package that builds against this repository and passes its own test.
- Without `qs_model_vtable` in the C or C++ file, or with a wrong return type, the build fails and names it.
- The same with the Quicksilver commit that the template pins, which is what a user builds. Needs the network.
- That commit contains the previous qpk release, so a pull request with a new version must move it.
- With a qsrv: `qsrv check-abi` accepts each library, and a server answers with the prompt.
- The kernel template checks its Metal shader on a Mac, and finds an array that is not in registers, a function
  that is not inlined, and a part of the wrong type. On Linux it says that the check did not run.
- With `--gpu`, on a Mac: only the test of the kernel template. The kernel also runs on the GPU, and one with a
  wrong result fails.
- Whatever is in the way of `qpk init`, with or without a template, stops it before anything is written.
- After a write that fails, the command that it prints finishes the project.

Usage: scripts/test-qpk-init-template.py <path-to-qpk> [path-to-qsrv] [--gpu]
"""

import json
import os
import pathlib
import re
import resource
import subprocess
import sys
import tempfile
import time
import unittest
import urllib.request

ROOT = pathlib.Path(__file__).resolve().parent.parent
QPK = ""
QSRV = None
GPU = False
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
        self.assertEqual(self.templates(), ["model-zig", "model-c", "model-cpp", "kernel-kgdag"])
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

    def refused_unchanged(self, name, make, template_only=False, mode=None):
        """`make` puts something at `name`. Then `init` must name it, and change nothing."""
        for template in ([], ["--template", "model-zig"]):
            if template_only and not template:
                continue
            for force in ([], ["--force"]):
                with self.subTest(name=name, make=make.__name__, mode=mode, template=template, force=force):
                    self.work = pathlib.Path(tempfile.mkdtemp(dir=self.top))
                    path = self.work / name
                    path.parent.mkdir(parents=True, exist_ok=True)
                    make(path)
                    before = snapshot(self.work)
                    if mode is not None:
                        path.chmod(mode)
                    done = self.init(*template, *force, "my-model")
                    if mode is not None:
                        path.chmod(0o755)
                    self.assertNotEqual(done.returncode, 0)
                    self.assertIn("this folder" if name == "." else f"'{name}'", done.stderr)
                    self.assertEqual(snapshot(self.work), before)

    def test_what_is_in_the_way_stops_it_before_the_first_write(self):
        outside = self.top / "outside"
        outside.mkdir()

        def folder(path):
            path.mkdir(exist_ok=True)

        def file(path):
            path.write_text("mine\n")

        def big_file(path):
            path.write_bytes(b"a" * (512 * 1024 + 1))

        def link(path):
            path.symlink_to(outside)

        def dangling_link(path):
            path.symlink_to(outside / "missing")

        for name in (".quickpack", ".quickpack/backends", ".quickpack/plugins", ".quickpack/bin", ".qpk-history"):
            for make in (file, link, dangling_link):
                self.refused_unchanged(name, make)
        for make in (folder, big_file, link, dangling_link):
            self.refused_unchanged(".gitignore", make)
        for name in ("src", "model", "recipes", "recipes/metal"):
            for make in (file, link, dangling_link):
                self.refused_unchanged(name, make, template_only=True)
        self.refused_unchanged("src/model.zig", folder, template_only=True)
        self.assertEqual(snapshot(outside), {})
        if os.geteuid() == 0:
            return  # root can read and write everything
        self.refused_unchanged(".", folder, mode=0o555)
        for mode in (0o555, 0o000):
            self.refused_unchanged(".quickpack", folder, mode=mode)
            for name in ("src", "recipes", "recipes/metal"):
                self.refused_unchanged(name, folder, template_only=True, mode=mode)
        self.refused_unchanged(".gitignore", file, mode=0o000)
        # A folder that cannot be read stops the check for qpk's own folder, which prints no path.
        self.work = pathlib.Path(tempfile.mkdtemp(dir=self.top))
        self.work.chmod(0o300)
        done = self.init("my-model")
        self.work.chmod(0o755)
        self.assertNotEqual(done.returncode, 0)
        self.assertEqual(snapshot(self.work), {})

    def init_with_file_limit(self, limit, *args):
        """`init` that cannot write a file of more than `limit` bytes. Python ignores SIGXFSZ, and `init` inherits that."""

        def set_limit():
            resource.setrlimit(resource.RLIMIT_FSIZE, (limit, resource.getrlimit(resource.RLIMIT_FSIZE)[1]))

        return subprocess.run(
            [QPK, "init", *args], cwd=self.work, env=self.env, capture_output=True, text=True, timeout=900,
            preexec_fn=set_limit, restore_signals=False,
        )

    def test_the_printed_command_finishes_the_project_after_a_failed_write(self):
        for args in (["my-model"], ["--template", "model-zig", "my-model"]):
            self.work = pathlib.Path(tempfile.mkdtemp(dir=self.top))
            self.assertEqual(self.init(*args).returncode, 0)
            whole = snapshot(self.work)
            project_files = {n for n, text in whole.items() if text is not None and not n.startswith((".qpk-history", ".gitignore"))}
            for size in sorted({len(whole[n]) for n in project_files | {".gitignore"}}):
                with self.subTest(args=args, limit=size - 1):
                    self.work = pathlib.Path(tempfile.mkdtemp(dir=self.top))
                    failed = self.init_with_file_limit(size - 1, *args)
                    self.assertNotEqual(failed.returncode, 0)
                    left = snapshot(self.work)
                    self.assertNotIn("quickpack.yaml", left)
                    command = re.search(r"then run: qpk init (.+)$", failed.stderr, re.M)
                    self.assertIsNotNone(command, failed.stderr)
                    self.assertEqual("--force" in command[1].split(), bool(project_files & set(left)))
                    again = self.init(*command[1].split())
                    self.assertEqual(again.returncode, 0, again.stderr)
                    self.assertEqual(set(snapshot(self.work)), set(whole))
                    self.assertEqual((self.work / "quickpack.yaml").read_bytes(), whole["quickpack.yaml"])

    def test_a_stopped_init_is_no_project(self):
        self.assertEqual(self.init("above").returncode, 0)
        above = (self.work / "quickpack.yaml").read_bytes()
        package = self.top / "package"
        package.mkdir()
        self.work = self.work / "below"
        self.work.mkdir()
        self.assertNotEqual(self.init_with_file_limit(0, "my-model").returncode, 0)
        left = snapshot(self.work)
        self.assertIn(".quickpack", left)
        self.assertNotIn("quickpack.yaml", left)
        added = self.run_in(self.work, QPK, "add", "--no-install", "--kind", "lib", "--name", "mine", f"path:{package}")
        self.assertEqual(added.returncode, 0, added.stderr)
        self.assertEqual(snapshot(self.work), left)
        self.assertEqual((self.work.parent / "quickpack.yaml").read_bytes(), above)
        self.assertIn("mine:", (self.top / "home/.quickpack/global/quickpack.yaml").read_text())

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
        # Else `git fetch` leaves a process behind that writes here while the folder is deleted.
        git("config", "maintenance.auto", "false")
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
                steps = ["install", "test"] if template.startswith("kernel-") else ["install"]
                built = self.run_in(self.work, "zig", "build", *steps, env=env)
                for wait in (10, 60):
                    if not re.search(r"bad HTTP response code: '5\d\d ", built.stderr):
                        break
                    time.sleep(wait)  # GitHub has a problem, not the template
                    built = self.run_in(self.work, "zig", "build", *steps, env=env)
                self.assertEqual(built.returncode, 0, built.stderr[-4000:])
                if template.startswith("kernel-"):
                    self.check_kernel_output(built)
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

    def build_env(self):
        env = dict(self.env, ZIG_LOCAL_CACHE_DIR=str(self.top / "cache"))
        # The caller's global cache: with the new HOME, Zig would build everything again.
        env["ZIG_GLOBAL_CACHE_DIR"] = os.environ.get("ZIG_GLOBAL_CACHE_DIR") or str(pathlib.Path.home() / ".cache/zig")
        return env

    def test_every_model_template_builds_and_serves(self):
        env = self.build_env()
        for template in self.templates():
            if template == "kernel-kgdag":
                continue  # test_kernel_template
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
                        self.wrong_function_stops_the_build(self.work / source, env)

    def check_kernel_output(self, built):
        """The Metal source is there. The check of the shader ran on a Mac, and says on Linux that it did not."""
        self.assertIn("qs_fus__scale", (self.work / "zig-out/kernels/scale.metal").read_text())
        passed, not_run = "and the check passed", "did NOT run"
        there, absent = (passed, not_run) if sys.platform == "darwin" else (not_run, passed)
        self.assertIn(there, built.stderr)
        self.assertNotIn(absent, built.stderr)

    def test_kernel_template(self):
        template, env = "kernel-kgdag", self.build_env()
        self.work = self.top / template
        self.work.mkdir()
        done = self.init("--template", template, "my-kernel")
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertIn("zig build test", done.stderr)
        self.assertNotIn("qsrv", done.stderr)
        self.use_this_repository()
        # The second run finds everything in the cache, and must still say what the check did.
        for _ in range(2):
            built = self.run_in(self.work, "zig", "build", "install", "test", env=env)
            self.assertEqual(built.returncode, 0, built.stderr[-4000:])
            self.check_kernel_output(built)
        if GPU or sys.platform != "darwin":
            ran = self.run_in(self.work, "zig", "build", "gpu-test", "--summary", "all", env=env)
            if GPU:
                self.assertEqual(ran.returncode, 0, ran.stderr[-4000:])
                # The one in src/gpu_test.zig, and the one in src/graph.zig, which it imports.
                self.assertIn("2/2 tests passed", ran.stderr)
            else:
                self.assertNotEqual(ran.returncode, 0)
                self.assertIn("did NOT run", ran.stderr)

        hook = "kernels/scale.qkh.hpp"
        result = "return x * ctx.qs__op_scale;"
        cases = [
            ("wrong type", "src/graph.zig", ".out = f32_type }", ".out = .{ .dtype = .bfloat16 } }", "KernelGroup edge invalid: .*child=scale "),
        ]
        if sys.platform == "darwin":
            cases += [
                ("array", hook, result, "float a[64]; for (qs_u32 i = 0u; i < 64u; ++i) a[i] = x * (float)i; return a[qs_f32_to_bits(x) & 63u] * ctx.qs__op_scale;", "UnexpectedAllocaInMetalAir"),
                ("not inlined", hook, "struct Scale {", "__attribute__((noinline)) float helper(float x) { return x * x; }\n\nstruct Scale {", "OutlinedHelperCallDetected"),
                ("not Metal", hook, result, "return y;", "use of undeclared identifier 'y'"),
            ]
            if GPU:
                cases.append(("wrong result", hook, result, "return x * ctx.qs__op_scale + 1.0f;", "TestExpectedEqual"))
        for case, name, old, new, message in cases:
            with self.subTest(template=template, case=case):
                path = self.work / name
                text = path.read_text()
                self.assertEqual(text.count(old), 1)
                changed = text.replace(old, new)
                if case == "not inlined":
                    changed = changed.replace(result, "return helper(x) * ctx.qs__op_scale;")
                path.write_text(changed)
                built = self.run_in(self.work, "zig", "build", "gpu-test" if case == "wrong result" else "test", env=env)
                path.write_text(text)
                self.assertNotEqual(built.returncode, 0)
                self.assertRegex(built.stderr, message)

    def wrong_function_stops_the_build(self, source, env):
        text = source.read_text()
        head, definition = text.rsplit("const QsModelVtable* qs_model_vtable(", 1)
        self.assertEqual(definition.count("return &vtable;"), 1)
        for case, changed, message in (
            ("missing", head + "const QsModelVtable* another_name(" + definition, "undefined symbol: _?qs_model_vtable"),
            ("wrong type", head + "QsModelVtable qs_model_vtable(" + definition.replace("return &vtable;", "return vtable;"), "conflicting types for 'qs_model_vtable'|differ only in their return type"),
        ):
            with self.subTest(source=source.name, case=case):
                source.write_text(changed)
                built = self.run_in(self.work, "zig", "build", env=env)
                self.assertNotEqual(built.returncode, 0)
                self.assertRegex(built.stderr, message)
        # Linux shows these functions only with the GNU standard. Zig builds for it from every host.
        if source.name == "model.c":
            source.write_text(text + "\n#include <sys/mman.h>\nvoid reads_weights(void* p);\nvoid reads_weights(void* p) { madvise(p, (size_t)pread(0, p, 1, 0), MADV_WILLNEED); }\n")
            built = self.run_in(self.work, "zig", "build", "-Dtarget=x86_64-linux-gnu", env=env)
            self.assertEqual(built.returncode, 0, built.stderr[-4000:])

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
    GPU = "--gpu" in sys.argv
    if GPU:
        sys.argv.remove("--gpu")
    if len(sys.argv) not in (2, 3):
        sys.exit(__doc__)
    QPK = os.path.abspath(sys.argv[1])
    QSRV = os.path.abspath(sys.argv[2]) if len(sys.argv) == 3 else None
    unittest.main(argv=sys.argv[:1] + ["InitTemplate.test_kernel_template"] * GPU)
