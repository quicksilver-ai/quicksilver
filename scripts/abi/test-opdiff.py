"""Tests of opdiff.py. No mlx needed: the recorder runs against a small stand-in."""
import contextlib
import importlib.util
import io
from pathlib import Path
import tempfile
import threading
from types import SimpleNamespace
import unittest

spec = importlib.util.spec_from_file_location("opdiff", Path(__file__).with_name("opdiff.py"))
opdiff = importlib.util.module_from_spec(spec)
spec.loader.exec_module(opdiff)


def call(n, name, before, after, shape="f32[2]", phase="prefill0", out="f32[2]"):
    return [str(n), phase, name, shape, "", before, out, after]


EQUAL = [call(0, "exp", "i0", "o0"), call(1, "add", "o0", "o1")]


class Cmp(unittest.TestCase):
    def cmp(self, stock, ours):
        with tempfile.TemporaryDirectory() as d:
            paths = []
            for name, rows in (("stock", stock), ("ours", ours)):
                paths.append(Path(d, name))
                paths[-1].write_text("".join("\t".join(r) + "\n" for r in rows))
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                code = opdiff.cmp(SimpleNamespace(stock=paths[0], ours=paths[1]))
            return code, out.getvalue()

    def test_equal_runs(self):
        code, out = self.cmp(EQUAL, EQUAL)
        self.assertEqual((code, out), (0, "2 calls, 2 of them with equal inputs, 0 operations differ\n"))

    def test_names_only_the_operation_with_equal_inputs(self):
        stock = [*EQUAL, call(2, "exp", "i0", "o0", phase="decode0"), call(3, "exp", "i0", "o0", "f32[3]", "decode1")]
        ours = [
            call(0, "exp", "i0", "o0"),
            call(1, "add", "o0", "xx"),
            call(2, "exp", "i0", "xx", phase="decode0"),
            call(3, "exp", "i0", "xx", "f32[3]", "decode1"),
        ]
        code, out = self.cmp(stock, ours)
        self.assertEqual(code, 1)
        self.assertIn("2 operations differ", out)
        self.assertIn("add(f32[2])  -> f32[2]: 1 times, first at call 1 in prefill0", out)
        self.assertIn("exp(f32[2])  -> f32[2]: 2 times, first at call 2 in decode0", out)

    def test_same_bytes_of_another_type_differ(self):
        ours = [EQUAL[0], call(1, "add", "o0", "o1", out="i32[2]")]
        self.assertEqual(self.cmp(EQUAL, ours)[0], 1)

    def test_inputs_that_differ_without_a_recorded_cause(self):
        code, out = self.cmp(EQUAL, [EQUAL[0], call(1, "add", "zz", "o2")])
        self.assertEqual(code, 1)
        self.assertIn("first call with other inputs: 1 in prefill0, add(f32[2])", out)
        self.assertIn("does not record", out)

    def test_a_later_wrong_operation_does_not_explain_earlier_inputs(self):
        stock, ours = [*EQUAL, call(2, "exp", "i0", "o0")], [EQUAL[0], call(1, "add", "zz", "o2"), call(2, "exp", "i0", "xx")]
        self.assertIn("does not record", self.cmp(stock, ours)[1])

    def test_inputs_that_differ_after_a_wrong_operation(self):
        code, out = self.cmp(EQUAL, [call(0, "exp", "i0", "xx"), call(1, "add", "xx", "yy")])
        self.assertEqual(code, 1)
        self.assertNotIn("does not record", out)

    def test_runs_that_make_different_calls(self):
        for ours in (
            [EQUAL[0], call(1, "mul", "o0", "o1")],
            [EQUAL[0], call(1, "add", "o0", "o1", "f32[1, 2]")],
            EQUAL[:1],
        ):
            code, out = self.cmp(EQUAL, ours)
            self.assertEqual(code, 1)
            self.assertIn("different calls from call 1 on", out)

    def test_empty_and_broken_records(self):
        self.assertEqual(self.cmp([], [])[0], 1)
        with self.assertRaises(SystemExit):
            self.cmp(EQUAL, [EQUAL[0], EQUAL[1][:7]])


class FakeArray:
    dtype, shape, size, itemsize = "fake.f32", (2,), 2, 4

    def __init__(self, value):
        self.value = value


class InStep(unittest.TestCase):
    def pair(self, stock_calls, our_calls, pack=lambda v: (FakeArray(v), 7), unpack=lambda r: r[0].value):
        """Runs both sides; each call is (name, function of one array). Returns the two records and the last values."""
        errors, records, last = [], {}, {}
        with tempfile.TemporaryDirectory(dir="/tmp") as d:
            path = f"{d}/s"
            ready = threading.Event()

            def side(name, serve, calls):
                try:
                    if serve:
                        ready.set()
                    out = io.StringIO()
                    for _ in range(200):
                        try:
                            peer = opdiff.Peer(path, serve)
                            break
                        except (FileNotFoundError, ConnectionRefusedError):
                            ready.wait(0.01)
                            threading.Event().wait(0.01)
                    mx = SimpleNamespace(array=FakeArray, eval=lambda x: None)
                    rec = opdiff.Recorder(mx, None, out, peer)
                    rec.digest = lambda a: f"h{a.value}"
                    rec.data = lambda a: str(a.value).encode()
                    rec.from_data = lambda like, data: FakeArray(int(data))
                    rec.phase = "prefill0"
                    value = FakeArray(1)
                    for fn_name, fn in calls:
                        value = FakeArray(unpack(rec.wrap(fn_name, lambda a, fn=fn: pack(fn(a.value)))(value)))
                    records[name] = [line.split("\t") for line in out.getvalue().splitlines()]
                    last[name] = value.value
                except Exception as e:
                    errors.append(e)
                finally:
                    with contextlib.suppress(Exception):
                        peer.sock.close()

            threads = [
                threading.Thread(target=side, args=("stock", True, stock_calls)),
                threading.Thread(target=side, args=("ours", False, our_calls)),
            ]
            for t in threads:
                t.start()
            for t in threads:
                t.join(20)
        return records, last, errors

    def test_finds_every_wrong_call_in_one_run(self):
        stock = [("a", lambda v: v + 1), ("b", lambda v: v * 2), ("c", lambda v: v + 5)]
        ours = [("a", lambda v: v + 9), ("b", lambda v: v * 2), ("c", lambda v: v + 6)]
        records, last, errors = self.pair(stock, ours)
        self.assertEqual(errors, [])
        calls, comparable, wrong, unequal, split = opdiff.compare(records["stock"], records["ours"])
        self.assertEqual((calls, comparable, unequal, split), (3, 3, None, None))
        self.assertEqual([key[0] for key in wrong], ["a", "c"])
        self.assertEqual(last, {"stock": 9, "ours": 9})

    def test_replaces_each_wrong_output_of_a_call_with_its_own(self):
        # Three outputs, nested; ours has the first right and the other two wrong.
        records, last, errors = self.pair(
            [("a", lambda v: (10, 20, 30))],
            [("a", lambda v: (10, 21, 31))],
            pack=lambda v: (FakeArray(v[0]), [FakeArray(v[1]), FakeArray(v[2])]),
            unpack=lambda r: (r[0].value, r[1][0].value, r[1][1].value),
        )
        self.assertEqual(errors, [])
        self.assertEqual(last, {"stock": (10, 20, 30), "ours": (10, 20, 30)})
        self.assertEqual(len(opdiff.compare(records["stock"], records["ours"])[2]), 1)

    def test_another_call_stops_the_run(self):
        errors = self.pair([("a", lambda v: v)], [("b", lambda v: v)])[2]
        self.assertTrue(any("stock calls 0 a" in str(e) for e in errors), errors)


class Recording(unittest.TestCase):
    def setUp(self):
        self.out = io.StringIO()
        mx = SimpleNamespace(array=FakeArray, eval=lambda x: None)
        self.rec = opdiff.Recorder(mx, None, self.out)
        self.rec.digest = lambda a: f"h{a.value}"
        self.rec.phase = "prefill0"

    def test_arrays_in_nested_arguments_and_scalar_options(self):
        a, b, c = map(FakeArray, (1, 2, 3))
        self.rec.wrap("f", lambda *args, **kwargs: [c])([a, (b,)], 64, mask={"m": c}, mode="a\tb")
        self.assertEqual(self.out.getvalue(), "0\tprefill0\tf\tf32[2] f32[2] f32[2]\t1=64,mode=a\\tb\th1 h2 h3\tf32[2]\th3\n")

    def test_only_the_outermost_call_is_recorded(self):
        inner = self.rec.wrap("inner", lambda a: a)
        outer = self.rec.wrap("outer", lambda a: inner(a))
        outer(FakeArray(1))
        inner(FakeArray(1))
        self.rec.phase = None
        outer(FakeArray(1))
        self.assertEqual([line.split("\t")[2] for line in self.out.getvalue().splitlines()], ["outer", "inner"])

    def test_recording_goes_on_after_an_error(self):
        def fail(a):
            raise ValueError

        with self.assertRaises(ValueError):
            self.rec.wrap("fail", fail)(FakeArray(1))
        self.rec.wrap("f", lambda a: a)(FakeArray(1))
        self.assertEqual(self.rec.count, 1)


if __name__ == "__main__":
    unittest.main()
