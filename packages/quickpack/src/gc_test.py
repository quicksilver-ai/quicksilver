"""Standalone fixture. Run python3 gc_test.py /absolute/path/to/qpk."""
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

QPK = str(Path(sys.argv.pop(1)).resolve())


class Collection(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.history = self.root / ".qpk-history"
        self.live = self.root / ".quickpack"
        self.live.mkdir()
        (self.live / ".qpk-lock").write_text("version: 5\nsections: {}\n")
        (self.live / ".qpk-previous").write_text("qpk-AAAAAA")
        self.head = self.slot("AAAAAA", "BBBBBB")
        self.tail = self.slot("BBBBBB")
        self.orphan = self.slot("CCCCCC", "CCCCCC")

    def slot(self, name, parent=None):
        slot = self.history / ("qpk-" + name)
        store = slot / "store"
        store.mkdir(parents=True)
        (store / ".qpk-lock").write_bytes((self.live / ".qpk-lock").read_bytes())
        if parent:
            (store / ".qpk-previous").write_text("qpk-" + parent)
        return slot

    def gc(self, *args, fail=False):
        result = subprocess.run([QPK, "gc", *args], cwd=self.root, capture_output=True)
        self.assertEqual(result.returncode != 0, fail, result.stderr)
        return result

    def test_chain_pins_and_dry_run(self):
        pinned = self.slot("DDDDDD", "EEEEEE")
        ancestor = self.slot("EEEEEE")
        (pinned / ".pin").touch()
        self.gc("--dry-run")
        self.assertTrue(self.orphan.exists())
        self.gc()
        self.assertFalse(self.orphan.exists())
        self.gc()
        for path in (self.live, self.head, self.tail, pinned, ancestor):
            self.assertTrue(path.is_dir())

    def test_slot_of_an_older_qpk_stays_and_is_named(self):
        (self.orphan / "store/.qpk-lock").write_text("version: 4\nsections: {}\n")
        said = self.gc().stderr.decode()
        self.assertTrue(self.orphan.exists())
        self.assertIn("kept .qpk-history/qpk-CCCCCC: an older qpk wrote its lock", said)

    def test_refuse_pending_and_keep_all_with_a_broken_pointer(self):
        pending = self.history / "pending"
        journal = self.history / "journal"
        pending.write_text("unrecoverable\n")
        journal.write_text("v1\nstage=.qpk-history/missing\ninode=999999\nprior=\n")
        self.gc(fail=True)
        pending.unlink()
        journal.unlink()
        (self.head / "store/.qpk-previous").write_text("../outside")
        empty = self.history / "qpk-ZZZZZZ"
        empty.mkdir()
        said = self.gc().stderr.decode()
        self.assertFalse(empty.exists())
        for slot in (self.head, self.tail, self.orphan):
            self.assertTrue(slot.exists())
        self.assertIn("qpk gc: .qpk-history/qpk-AAAAAA does not say which version comes before it", said)

    def test_unknown_and_external_paths_survive(self):
        unknown = self.history / "qpk-XXXXXX"
        unknown.mkdir()
        (unknown / "user").touch()
        (self.history / "qpk-YYYYYY").symlink_to(self.live)
        (self.orphan / "store/link").symlink_to(self.live)
        self.gc()
        self.assertTrue((unknown / "user").exists())
        self.assertTrue((self.history / "qpk-YYYYYY").is_symlink())
        self.assertTrue((self.live / ".qpk-lock").exists())

    def test_empty_slot_goes_and_unknown_slot_is_named(self):
        empty = self.history / "qpk-ZZZZZZ"
        empty.mkdir()
        unknown = self.history / "qpk-XXXXXX"
        unknown.mkdir()
        (unknown / "user").touch()
        said = self.gc().stderr.decode()
        self.assertFalse(empty.exists())
        self.assertTrue((unknown / "user").exists())
        self.assertIn("kept .qpk-history/qpk-XXXXXX: it has no store/", said)

    def test_real_rollbacks_after_collection(self):
        project = self.root / "project"
        upstream = project / "upstream"
        upstream.mkdir(parents=True)
        (upstream / "LICENSE").write_text(
            "MIT License\nPermission is hereby granted, free of charge, without restriction.\n"
        )
        (project / "quickpack.yaml").write_text(
            "package:\n  name: demo\nlibs:\n  fixture:\n    source: path\n    path: upstream\n"
        )

        def run(*args):
            env = os.environ.copy()
            env.pop("QPK_RECIPES", None)
            subprocess.run([QPK, *args], cwd=project, env=env, check=True)

        for version in ("one", "two", "three"):
            (upstream / "data").write_text(version)
            run("install")
        displaced = (project / ".quickpack/.qpk-previous").read_text()
        upstream.rename(project / "offline")
        run("gc")
        run("rollback")
        run("gc")
        self.assertFalse((project / ".qpk-history" / displaced).exists())
        self.assertEqual((project / ".quickpack/libs/fixture/data").read_text(), "two")
        run("rollback")
        self.assertEqual((project / ".quickpack/libs/fixture/data").read_text(), "one")

    def test_pin_marker_location_and_rollback(self):
        # store/.pin is inside the hashed store and must NOT protect a slot;
        # both --dry-run and real gc print a notice naming the slot and <slot>/.pin.
        store_pinned = self.slot("111111")
        (store_pinned / "store" / ".pin").touch()
        # <slot>/.pin is outside the hashed store and MUST protect the slot and its chain.
        slot_pinned = self.slot("222222", "333333")
        slot_ancestor = self.slot("333333")
        (slot_pinned / ".pin").touch()
        dry = self.gc("--dry-run")
        dry_err = dry.stderr.decode("utf-8", errors="replace")
        self.assertIn(".qpk-history/qpk-111111/store/.pin", dry_err)
        self.assertIn(".qpk-history/qpk-111111/.pin", dry_err)
        self.assertTrue(store_pinned.exists())
        real = self.gc()
        real_err = real.stderr.decode("utf-8", errors="replace")
        self.assertIn(".qpk-history/qpk-111111/store/.pin", real_err)
        self.assertIn(".qpk-history/qpk-111111/.pin", real_err)
        self.assertFalse(store_pinned.exists())
        self.assertTrue(slot_pinned.is_dir())
        self.assertTrue(slot_ancestor.is_dir())

        # Pinning <slot>/.pin must not break rollback tree verification (no HashMismatch),
        # and after rollback swaps the slot's store, <slot>/.pin protects the generation
        # now in that slot.
        project = self.root / "pinned_rollback"
        upstream = project / "upstream"
        upstream.mkdir(parents=True)
        (upstream / "LICENSE").write_text(
            "MIT License\nPermission is hereby granted, free of charge, without restriction.\n"
        )
        (project / "quickpack.yaml").write_text(
            "package:\n  name: pin-demo\nlibs:\n  fixture:\n    source: path\n    path: upstream\n"
        )

        def run(*args):
            env = os.environ.copy()
            env.pop("QPK_RECIPES", None)
            subprocess.run([QPK, *args], cwd=project, env=env, check=True)

        for version in ("one", "two"):
            (upstream / "data").write_text(version)
            run("install")
        prev_slot = project / ".qpk-history" / (project / ".quickpack/.qpk-previous").read_text()
        (prev_slot / ".pin").touch()
        run("rollback")
        self.assertEqual((project / ".quickpack/libs/fixture/data").read_text(), "one")
        run("gc")
        self.assertTrue(prev_slot.is_dir())
        self.assertEqual((prev_slot / "store/libs/fixture/data").read_text(), "two")
        (prev_slot / ".pin").unlink()
        run("gc")
        self.assertFalse(prev_slot.exists())

    def test_t6a_sweep_trash_without_live_store_and_t14_no_slots(self):
        # T6a: `.qpk-history/.trash-abc123/x` with no `.quickpack` -> gc exits 0 and sweeps trash.
        t6a = self.root / "t6a"
        trash = t6a / ".qpk-history" / ".trash-abc123"
        trash.mkdir(parents=True)
        (trash / "x").write_text("stale\n")
        res = subprocess.run([QPK, "gc"], cwd=t6a, capture_output=True)
        self.assertEqual(res.returncode, 0, res.stderr)
        self.assertFalse(trash.exists())

        # T14: `.quickpack` exists with no `.qpk-previous` and `.qpk-history` exists with no `qpk-*` slots -> gc exits 0.
        t14 = self.root / "t14"
        (t14 / ".quickpack").mkdir(parents=True)
        (t14 / ".qpk-history").mkdir(parents=True)
        res14 = subprocess.run([QPK, "gc"], cwd=t14, capture_output=True)
        self.assertEqual(res14.returncode, 0, res14.stderr)

    def test_item6_mode000_partial_dir_cleaned_and_slots_swept(self):
        # Nested mode-000 directories inside `.qpk-history/.partial/hf-*` must NOT abort
        # `qpk gc` before sweeping unreachable `qpk-*` slots.
        partial_hf = self.history / ".partial" / "hf-deadbeef00000000-11111111111111111111111111111111"
        deep = partial_hf / "locked" / "deep"
        deep.mkdir(parents=True)
        (deep / "payload.bin").write_bytes(b"locked-partial")
        os.chmod(deep, 0o000)
        os.chmod(partial_hf / "locked", 0o000)
        try:
            self.gc()
            self.assertFalse((self.history / ".partial").exists())
            self.assertFalse(self.orphan.exists())
        finally:
            for d in (partial_hf / "locked", deep):
                if d.exists():
                    os.chmod(d, 0o700)


if __name__ == "__main__":
    unittest.main()
