"""Tests of callscan.py's case names and comparison. No mlx needed."""
import contextlib
import importlib.util
import io
import json
from pathlib import Path
import tempfile
import types
import unittest

spec = importlib.util.spec_from_file_location("callscan", Path(__file__).with_name("callscan.py"))
callscan = importlib.util.module_from_spec(spec)
spec.loader.exec_module(callscan)


def array(dtype, *shape):
    return {"array": [dtype, list(shape)]}


class Key(unittest.TestCase):
    def test_size_counts_only_when_asked(self):
        a, b = array("float32", 2, 256), array("float32", 2, 512)
        self.assertEqual(callscan.key(a), callscan.key(b))
        self.assertNotEqual(callscan.key(a, True), callscan.key(b, True))

    def test_type_rank_and_modes_count(self):
        keys = [array("float32", 2), array("float16", 2), array("float32", 2, 2), {"value": 1}, {"value": 1.0}, {"value": True}]
        keys += [{"value": "causal"}, {"value": None}, {"slice": [{"value": None}] * 3}, {"dtype": "int32"}, {"ellipsis": 0}]
        self.assertEqual(len({callscan.key(k) for k in keys}), len(keys))


class Build(unittest.TestCase):
    def test_bool_is_named_bool_in_mlx(self):
        mx = types.SimpleNamespace(bool_="mlx bool", ones=lambda shape, dtype: (shape, dtype))
        self.assertEqual(callscan.build(mx, array("bool", 2, 3)), ([2, 3], "mlx bool"))
        self.assertEqual(callscan.build(mx, {"dtype": "bool"}), "mlx bool")


class Compare(unittest.TestCase):
    def cmp(self, stock, ours):
        with tempfile.TemporaryDirectory() as d:
            paths = [Path(d, "stock"), Path(d, "ours")]
            for path, rows in zip(paths, (stock, ours)):
                path.write_text("".join(json.dumps(r) + "\n" for r in rows))
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                code = callscan.cmp(*paths)
            return code, out.getvalue()

    @staticmethod
    def end(calls=2, failed=0, untried=0):
        return {"calls": calls, "failed": failed, "untried": untried}

    def test_lists_what_only_ours_refuses(self):
        both = {"call": "a(float64/1;)", "error": "float64"}
        mine = {"call": "b(float32/1;)", "error": "mlx_b: not exported"}
        code, out = self.cmp([both, self.end(failed=1)], [both, mine, self.end(failed=2)])
        self.assertEqual(code, 1)
        self.assertIn("mlx_b: not exported: 1 calls, e.g. b(float32/1;)", out)
        self.assertNotIn("e.g. a(", out)
        self.assertIn("refused by both, so not compared: a", out)

    def test_nothing_refused(self):
        self.assertEqual(self.cmp([self.end()], [self.end()])[0], 0)

    def test_a_replay_that_stopped_or_ran_nothing_is_not_a_pass(self):
        with self.assertRaisesRegex(SystemExit, "did not finish"):
            self.cmp([self.end()], [{"call": "a", "error": "x"}])
        with self.assertRaisesRegex(SystemExit, "same calls"):
            self.cmp([self.end(2)], [self.end(3)])
        self.assertEqual(self.cmp([self.end(0)], [self.end(0)])[0], 1)


if __name__ == "__main__":
    unittest.main()
