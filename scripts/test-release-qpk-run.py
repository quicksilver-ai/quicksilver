#!/usr/bin/env python3
# Copyright 2026 Quicksilver AI
# SPDX-License-Identifier: Apache-2.0
"""When release-qpk.yml may leave Mac suites out (release-mac-proof.py), and when a new run starts (release-qpk-run.py)."""
import importlib.util
import json
import os
import pathlib
import re
import subprocess
import sys
import tempfile
import unittest

ROOT = pathlib.Path(__file__).resolve().parent.parent
PROOF = ROOT / "scripts/release-mac-proof.py"
CI = (ROOT / ".github/workflows/ci.yml").read_text(encoding="utf-8")
RELEASE = (ROOT / ".github/workflows/release-qpk.yml").read_text(encoding="utf-8")


def load(path):
    spec = importlib.util.spec_from_file_location(path.stem.replace("-", "_"), path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def job(text, name):
    found = re.search(rf"(?ms)^  {re.escape(name)}:\n(.*?)(?=^  [a-zA-Z0-9_-]+:\n|\Z)", text)
    assert found, name
    return re.sub(r"(?m)^\s*#.*$", "", found[1])


GOOD = {"context": "quicksilver/mac-tests", "state": "success", "creator": {"login": "davidtai"},
        "description": "34 of 34 Mac steps passed", "url": "https://api.example.invalid/statuses/1"}


class MacProof(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory(prefix="release-mac-proof.")
        self.addCleanup(folder.cleanup)
        self.repo = pathlib.Path(folder.name, "repo")
        self.repo.mkdir()
        (self.repo.parent / "bin").mkdir()
        self.answer = self.repo.parent / "statuses.json"
        self.asked = self.repo.parent / "asked.txt"
        gh = self.repo.parent / "bin/gh"
        gh.write_text(f'#!/bin/sh\necho "$2" >> "{self.asked}"\nexec cat "{self.answer}"\n')
        gh.chmod(0o755)
        self.env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
        self.env.update(PATH=f"{gh.parent}:{os.environ['PATH']}", HOME=str(self.repo.parent), GIT_CONFIG_NOSYSTEM="1")
        self.git("init", "-q", "-b", "main")
        self.commit("base")
        self.git("switch", "-q", "-c", "topic")
        self.head = self.commit("topic")
        self.git("switch", "-q", "main")

    def git(self, *args):
        identity = ("-c", "user.name=Test", "-c", "user.email=test@example.invalid", "-c", "commit.gpgsign=false")
        return subprocess.run(("git", *identity, *args), cwd=self.repo, env=self.env, check=True, capture_output=True, text=True).stdout.strip()

    def commit(self, name):
        (self.repo / name).write_text(name)
        self.git("add", name)
        self.git("commit", "-q", "-m", name)
        return self.git("rev-parse", "HEAD")

    def merge(self):
        self.git("merge", "-q", "--no-ff", "-m", "merge", "topic")
        return self.git("rev-parse", "HEAD")

    def prove(self, commit, statuses):
        self.answer.write_text(statuses if isinstance(statuses, str) else json.dumps(statuses))
        return subprocess.run((sys.executable, str(PROOF), commit), cwd=self.repo, env=self.env, capture_output=True, text=True)

    def refused(self, commit, statuses, why):
        done = self.prove(commit, statuses)
        self.assertEqual((done.returncode, done.stdout), (1, ""), done)
        self.assertIn("release-mac-proof: no proof: ", done.stderr)
        self.assertIn(why, done.stderr)

    def test_accepts_the_same_tree(self):
        merge = self.merge()
        tree = self.git("rev-parse", "HEAD^{tree}")
        done = self.prove(merge, [{**GOOD, "context": "other", "state": "error"}, GOOD])
        self.assertEqual(done.returncode, 0, done.stderr)
        for part in (merge, self.head, "by davidtai", GOOD["description"], GOOD["url"], "test-qpk-projects.sh"):
            self.assertIn(part, done.stdout)
        self.assertEqual(done.stdout.count(tree), 2)
        self.assertIn(f"commits/{self.head}/statuses", self.asked.read_text())

    def test_refuses_another_shape_or_tree(self):
        self.refused(self.head, [GOOD], "has 1 parent(s)")
        self.commit("main moved")
        self.refused(self.merge(), [GOOD], "but the tested head")

    def test_refuses_three_parents(self):
        self.git("switch", "-q", "-c", "second")
        self.commit("second")
        self.git("switch", "-q", "main")
        self.commit("main moved")
        self.git("merge", "-q", "-m", "merge", "topic", "second")
        self.refused(self.git("rev-parse", "HEAD"), [GOOD], "has 3 parent(s)")

    def test_refuses_every_status_but_a_full_mac_test(self):
        merge = self.merge()
        for change, why in (
            ({"context": "quicksilver/other"}, "has no status quicksilver/mac-tests"),
            ({"creator": {"login": "somebody"}}, "is from somebody, not from davidtai"),
            ({"creator": None}, "is from None"),
            ({"state": "pending"}, "is pending, not success"),
            ({"state": "failure"}, "is failure, not success"),
            ({"description": "docs only: 2 .md files, no Mac run needed"}, "does not report a full Mac test"),
            ({"description": "33 of 34 Mac steps passed"}, "does not report a full Mac test"),
            ({"description": "33 of 33 Mac steps passed; steps removed since main: qpk-projects"}, "does not report a full Mac test"),
            ({"description": None}, "does not report a full Mac test"),
        ):
            with self.subTest(change=change):
                self.refused(merge, [{**GOOD, **change}], why)
                if "context" not in change:  # an older success does not repair a newer status
                    self.refused(merge, [{**GOOD, **change}, GOOD], why)
        self.refused(merge, [], "has no status")
        self.refused(merge, "not json", "")
        self.refused(merge, [{"context": GOOD["context"]}], "creator")

    def test_refuses_when_github_does_not_answer(self):
        merge = self.merge()
        (self.repo.parent / "bin/gh").write_text("#!/bin/sh\necho offline >&2\nexit 1\n")
        self.refused(merge, [GOOD], "offline")

    def test_the_mac_tests_still_hold_the_suites(self):
        """The status covers only what the Mac job of ci.yml and the project suites run."""
        mac = job(CI, "macos-ci")
        self.assertRegex(mac, r"(?m)^\s+zig build test-macos ")
        self.assertIn("scripts/check-qpk-recovery.sh", mac)
        self.assertIn("scripts/test-qpk-other-repository.py --all", mac)
        self.assertIn("scripts/test-qpk-projects.sh", CI)
        build = (ROOT / "build.zig").read_text(encoding="utf-8")
        self.assertIn('const test_step = b.step("test-macos",', build)
        for name, step in (("qpk_test_step", "run_qpk_lookup"), ("qpk_test_step", "run_qpk")):
            self.assertIn(f"{name}.dependOn(&{step}.step);", build)
            self.assertIn(f"        test_step.dependOn(&{step}.step);", build)
        # A new part of quickpack-test must reach test-macos too.
        self.assertEqual(len(re.findall(r"\bqpk_test_step\.dependOn\(&run_", build)), 2)
        self.assertIn("    test_step.dependOn(qdev_test_step);", build)

    def test_the_release_leaves_out_nothing_else(self):
        """Only `source` uses the shorter host list, and it runs exactly the suites that the proof names."""
        short = "fromJSON(needs.hosts.outputs.source)"
        users = [name for name in re.findall(r"(?m)^  ([a-z-]+):$", RELEASE.split("\njobs:\n")[1]) if short in job(RELEASE, name)]
        self.assertEqual(users, ["source"])
        ran = re.findall(r"(?m)^ +(?:scripts/ci/run-test )?((?:zig build|scripts/(?!ci/)) ?\S+)", job(RELEASE, "source"))
        proof = load(PROOF)
        self.assertEqual([r for r in ran if r != "zig build qpk"], [*proof.SUITES, *proof.LINUX_SUITES])


class Rerun(unittest.TestCase):
    def test_a_new_run_starts_only_when_a_mac_was_missing(self):
        decide = load(ROOT / "scripts/release-qpk-run.py").decide
        done = {"status": "completed", "conclusion": "failure"}

        def of(name, conclusion, runner="r"):
            return {"name": name, "conclusion": conclusion, "runner_name": runner}

        lost, final = of("stage (darwin-arm64)", "cancelled", ""), of("qualify", "failure")
        self.assertEqual(decide(None, []), "start")
        self.assertEqual(decide({"status": "in_progress", "conclusion": None}, [lost]), "wait")
        self.assertEqual(decide({"status": "queued", "conclusion": None}, []), "wait")
        self.assertEqual(decide({"status": "completed", "conclusion": "success"}, []), "done")
        self.assertEqual(decide(done, [lost, final, of("source", "success"), of("rehearse-publish", "skipped", "")]), "start")
        self.assertEqual(decide(done, [lost, final, of("source", "failure")]), "stop: source")
        self.assertEqual(decide(done, [lost, final, of("source", "timed_out")]), "stop: source")
        # Somebody stopped the run while its jobs were working.
        self.assertEqual(decide({**done, "conclusion": "cancelled"}, [of("source", "cancelled"), final]), "stop: cancelled")
        self.assertEqual(decide(done, [final]), "stop: failure")


if __name__ == "__main__":
    unittest.main()
