"""Tests of opdiff.py's comparison. No mlx needed."""
import importlib.util
from pathlib import Path
import unittest

spec = importlib.util.spec_from_file_location("opdiff", Path(__file__).with_name("opdiff.py"))
opdiff = importlib.util.module_from_spec(spec)
spec.loader.exec_module(opdiff)


def call(n, name, before, after, shape="f32[2]"):
    return [str(n), "prefill0", name, shape, "", before, shape, after]


class Compare(unittest.TestCase):
    def test_equal_runs(self):
        a = [call(0, "exp", "i0", "o0"), call(1, "add", "o0", "o1")]
        self.assertEqual(opdiff.compare(a, a), (2, 2, {}, None))

    def test_only_the_operation_with_equal_inputs_is_named(self):
        stock = [call(0, "exp", "i0", "o0"), call(1, "add", "o0", "o1"), call(2, "exp", "i0", "o0")]
        ours = [call(0, "exp", "i0", "xx"), call(1, "add", "xx", "yy"), call(2, "exp", "i0", "xx")]
        calls, comparable, wrong, split = opdiff.compare(stock, ours)
        self.assertEqual((calls, comparable, split), (3, 2, None))
        self.assertEqual(wrong, {("exp", "f32[2]", "", "f32[2]"): ["0", "prefill0", 2]})

    def test_runs_that_make_different_calls(self):
        a = [call(0, "exp", "i0", "o0"), call(1, "add", "o0", "o1")]
        self.assertEqual(opdiff.compare(a, [a[0], call(1, "mul", "o0", "o1")])[3], "1")
        self.assertEqual(opdiff.compare(a, a[:1])[3], "1")


if __name__ == "__main__":
    unittest.main()
