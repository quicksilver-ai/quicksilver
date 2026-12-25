"""Tests of sweep.py's case list and comparison. No mlx needed."""
import contextlib
import importlib.util
import io
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

spec = importlib.util.spec_from_file_location("sweep", Path(__file__).with_name("sweep.py"))
sweep = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sweep)


class Sweep(unittest.TestCase):
    def cmp(self, stock, ours, ends=None):
        with tempfile.TemporaryDirectory() as d:
            paths = [Path(d, "stock"), Path(d, "ours")]
            ends = ends or [["#end", str(len(rows)), ""] for rows in (stock, ours)]
            for path, rows, end in zip(paths, (stock, ours), ends):
                path.write_text("".join("\t".join(r) + "\n" for r in [*rows, end] if r))
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                code = sweep.cmp(SimpleNamespace(stock=paths[0], ours=paths[1], limit=1))
            return code, out.getvalue()

    def test_every_case_has_its_own_name(self):
        names = [sweep.key(*c) for c in sweep.cases()]
        self.assertGreater(len(names), 1000)
        self.assertEqual(len(names), len(set(names)))

    def test_known_differences_are_cases(self):
        names = {sweep.key(*c) for c in sweep.cases()}
        self.assertIn("qmm dtype=bfloat16 bits=4 group=64 m=2048 n=32 k=2560", names)
        self.assertIn("sdpa dtype=bfloat16 dim=256 heads=8 kv=4 q=2048 keys=3071 mask=bool", names)

    def test_equal(self):
        rows = [["a", "x", "k1"], ["b", "y", "k2"]]
        self.assertEqual(self.cmp(rows, [["a", "x", "q1"], ["b", "y", "k2"]])[0], 0)

    def test_other_bits(self):
        code, out = self.cmp([["a", "x", "k1"], ["b", "y", "k1"]], [["a", "z", "q1"], ["b", "w", "q1"]])
        self.assertEqual(code, 1)
        self.assertIn("2 cases, 2 with other bits", out)
        self.assertIn("1 more", out)
        self.assertIn("2     2  k1  ->  q1", out)

    def test_a_call_that_only_we_refuse_differs(self):
        code, out = self.cmp([["a", "x", "k1"]], [["a", "error", "no"]])
        self.assertEqual(code, 1)
        self.assertIn("refused by stock 0, by ours 1", out)

    def test_a_call_that_both_refuse_is_not_compared(self):
        code, out = self.cmp([["a", "error", "no"], ["b", "x", "k"]], [["a", "error", "other"], ["b", "x", "k"]])
        self.assertEqual(code, 1)
        self.assertIn("not compared, refused by both: 1", out)
        self.assertIn("a\n    stock: no\n    ours:  other", out)

    def test_a_run_that_stopped_early_is_not_a_pass(self):
        rows = [["a", "x", "k"]]
        for end in ([], ["#end", "2", ""]):
            with self.assertRaisesRegex(SystemExit, "did not finish"):
                self.cmp(rows, rows, [end, end])
        with self.assertRaisesRegex(SystemExit, "--only"):
            self.cmp(rows, rows, [["#end", "1", "a"], ["#end", "1", ""]])

    def test_a_call_without_kernel_names_is_not_a_pass(self):
        for names in (("", ""), ("?", "?"), ("k ?", "k ?"), ("k", "")):
            code, out = self.cmp(*[[["a", "x", n]] for n in names])
            self.assertEqual(code, 1, names)
            self.assertIn("kernel names missing: 1", out)

    def test_names_that_differ_only_by_input_size_are_one_pair(self):
        out = self.cmp([["a", "x", "k_K8"], ["b", "y", "k_K16"]], [["a", "x", "q"], ["b", "y", "q"]])[1]
        self.assertIn("2     0  k_K#  ->  q", out)

    def test_stocks_option_suffix_is_not_another_kernel(self):
        same = [
            ("gemv_wide_float32_nv2_kl32_nc0_axpby0", "gemv_wide_float32_nv2_kl32"),
            ("gemm_thin_ks4_00011 cast", "gemm_thin_ks4 cast"),
            ("gemm_wn4_has_batch_n_use_out_source_n_do_axpby_n_align_M_t_align_N_n_align_K_t", "gemm_wn4"),
        ]
        for a, b in same:
            self.assertEqual(sweep.without_options(a, b), b)
        for a, b in (("gemm_wn4_extra", "gemm_wn4"), ("gemm_wn42", "gemm_wn4"), ("gemm_nc0 cast", "gemm")):
            self.assertEqual(sweep.without_options(a, b), a)
        self.assertNotIn("->  gemm\n", self.cmp([["a", "x", "gemm_nc0"]], [["a", "x", "gemm"]])[1])

    def test_nothing_or_other_cases_is_not_a_pass(self):
        self.assertEqual(self.cmp([], [])[0], 1)
        with self.assertRaises(SystemExit):
            self.cmp([["a", "x", "k"]], [["b", "x", "k"]])

    def test_fixed_selection_is_valid_subset_with_full_coverage(self):
        sel_path = Path(__file__).with_name("sweep-selection.tsv")
        selected = [
            line.strip()
            for line in sel_path.read_text().splitlines()
            if line.strip() and not line.startswith("#")
        ]
        self.assertGreaterEqual(len(selected), 200)
        self.assertEqual(len(selected), len(set(selected)), "duplicate case in sweep-selection.tsv")

        all_cases = {sweep.key(name, p): (name, p) for name, p in sweep.cases()}
        missing = [c for c in selected if c not in all_cases]
        self.assertEqual(missing, [], f"selected cases not in sweep.cases(): {missing[:5]}")

        all_ops = {name for name, _ in all_cases.values()}
        sel_pairs = [all_cases[c] for c in selected]
        self.assertEqual({name for name, _ in sel_pairs}, all_ops)
        self.assertEqual({p["dtype"] for _, p in sel_pairs}, set(sweep.FLOATS))
        self.assertEqual({p["bits"] for n, p in sel_pairs if n == "qmm"}, {2, 3, 4, 5, 6, 8})
        self.assertEqual({p["group"] for n, p in sel_pairs if n == "qmm"}, {32, 64, 128})
        self.assertEqual({p["mask"] for n, p in sel_pairs if n == "sdpa"}, {"none", "causal", "bool", "float"})
        self.assertEqual({p["freqs"] for n, p in sel_pairs if n == "rope"}, {False, True})
        self.assertEqual({p["form"] for _, p in sel_pairs if "form" in p}, {"vs", "sv", "vv", "row", "odd"})


if __name__ == "__main__":
    unittest.main()
