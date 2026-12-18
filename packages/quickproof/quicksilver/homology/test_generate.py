#!/usr/bin/env python3
"""Unit tests for homology/generate.py and fail-closed homology-map gates (L43, L46, L47, L49, L50, L51)."""

from __future__ import annotations

import json
import os
import pathlib
import re
import subprocess
import sys
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import generate as gen  # noqa: E402

REPO_ROOT = pathlib.Path(__file__).resolve().parents[4]
MAP_PATH = REPO_ROOT / "packages/quickproof/quicksilver/targets/homology-map.tsv"
PRELUDES_PATH = REPO_ROOT / "packages/quickproof/quicksilver/targets/mlx-preludes.json"

# Hostile strings for a Lean string-literal escaper. The same cases, in the same order, are
# HOSTILE_STRINGS in packages/quickdevice/src/lean.zig (the other renderer's escaper test); change
# both together.
HOSTILE_STRINGS = [
    "",
    "plain_name",
    'quote"inside',
    '"',
    '""',
    "back\\slash",
    "\\",
    '\\"',
    'end"\n#eval IO.println "pwned"\n--',
    "/- block comment opener",
    "block comment closer -/",
    "-- line comment",
    "/-! doc -/ -/ /-",
    "new\nline",
    "carriage\rreturn",
    "tab\there",
    "nul\x00byte",
    "bell\x07 del\x7f esc\x1b",
    "unicode \u00e9 \u00fc \u00f1 \u4e2d\u6587",
    "rtl \u200f mark \u202e override \u2066 isolate",
    "zero width \u200b\u200d bom \ufeff",
    '{interpolation} s!"{x}"',
    "\u0085 next line \u2028 line separator",
]
# Characters no Lean escape can hold (refused, never emitted raw). The Zig test states its own
# (a lone surrogate is not UTF-8 there).
UNESCAPABLE_STRINGS = ["\ud800", "lone \udfff low", "emoji \U0001F600", "tag \U000E0041"]


def decode_lean_literal(text: str, start: int) -> tuple[str, int]:
    """The Lean string literal at `text[start]` (a `"`), decoded, and the index after it.

    The oracle restates Lean's own decoder (decodeStrLitAux / decodeQuotedChar): the literal
    ends at the first unescaped `"`; escapes are \\\\ \\" \\' \\n \\r \\t \\xHH \\uHHHH. It is stricter
    than Lean in one way: the escaper only ever emits printable ASCII, so any other raw character
    inside the literal fails.
    """
    if text[start] != '"':
        raise AssertionError(f"no literal at {start}: {text[start:start + 20]!r}")
    out = []
    i = start + 1
    while True:
        if i >= len(text):
            raise AssertionError(f"unterminated literal at {start}: {text[start:start + 40]!r}")
        c = text[i]
        if c == '"':
            return "".join(out), i + 1
        if not 0x20 <= ord(c) < 0x7F:
            raise AssertionError(f"raw {c!r} in the literal at {start}: {text[start:i + 1]!r}")
        if c != "\\":
            out.append(c)
            i += 1
            continue
        e = text[i + 1]
        if e in ('"', "\\", "'"):
            out.append(e)
            i += 2
        elif e in "nrt":
            out.append({"n": "\n", "r": "\r", "t": "\t"}[e])
            i += 2
        elif e in "xu":
            n = 2 if e == "x" else 4
            digits = text[i + 2 : i + 2 + n]
            if not re.fullmatch(r"[0-9A-Fa-f]{%d}" % n, digits):
                raise AssertionError(f"bad \\{e} escape in the literal at {start}: {digits!r}")
            out.append(chr(int(digits, 16)))
            i += 2 + n
        else:
            raise AssertionError(f"unknown escape \\{e} in the literal at {start}")


def scan_lean_module(text: str) -> tuple[list[str], str]:
    """Every string literal of a generated module, decoded, in order; and the code around them,
    with each literal replaced by `""`. The generator's own comments hold no `"`."""
    literals: list[str] = []
    code: list[str] = []
    i = 0
    while i < len(text):
        if text[i] == '"':
            value, i = decode_lean_literal(text, i)
            literals.append(value)
            code.append('""')
        else:
            code.append(text[i])
            i += 1
    return literals, "".join(code)


class HomologyGenerateTests(unittest.TestCase):
    def test_manifest_and_preludes_consistent(self) -> None:
        rows = gen.load_homology_map(MAP_PATH)
        self.assertGreaterEqual(len(rows), 500)
        preludes = json.loads(PRELUDES_PATH.read_text(encoding="utf-8"))
        seen: set[str] = set()
        for r in rows:
            qk = r["qs_kernel"]
            self.assertNotIn(qk, seen, f"duplicate qs_kernel {qk}")
            seen.add(qk)
            self.assertTrue((REPO_ROOT / r["qs_file"]).is_file(), f"missing {r['qs_file']}")
            if r["kind"] == "non-homologous":
                base = gen.base_kernel_name(qk)
                self.assertNotIn("_mlx_", base)
                self.assertFalse(base.startswith("qs_mlx_"))
                self.assertEqual(r["mlx_file"], "-")
                self.assertEqual(r["mlx_kernel"], "-")
                self.assertEqual(r["template_instantiation"], "-")
                reason = (r.get("notes") or "").strip()
                self.assertTrue(reason and reason != "-", f"missing reason for non-homologous row {qk}")
            else:
                self.assertIn(r["mlx_file"], preludes, f"missing prelude entry for {r['mlx_file']}")
                self.assertNotEqual(r["mlx_kernel"], "-")
                self.assertNotEqual(r["template_instantiation"], "-")
                if r["kind"] == "adapted":
                    self.assertTrue(
                        gen.parse_declared_buffer_mismatch(r.get("notes", "")),
                        f"adapted row missing buf_mismatch= in notes: {qk}",
                    )

        for rel, cfg in preludes.items():
            if not rel.endswith(".metal"):
                self.assertTrue(
                    cfg.get("preludes"),
                    f"non-.metal MLX header must specify non-empty preludes: {rel}",
                )

    def test_effective_mlx_preludes_never_compiles_header_as_c(self) -> None:
        self.assertEqual(
            gen.effective_mlx_preludes("mlx/backend/metal/kernels/dot.h", {"preludes": []}),
            ["#include <metal_stdlib>"],
        )
        self.assertEqual(
            gen.effective_mlx_preludes("mlx/backend/metal/kernels/rms_norm.metal", {"preludes": []}),
            [],
        )

    def test_extract_inline_splitk_accum(self) -> None:
        msl, start_line = gen.extract_inline_splitk_accum(REPO_ROOT / gen.INLINE_SPLITK_ACCUM_FILE)
        text = msl.decode("utf-8")
        self.assertIn("kernel void qs_mlx_gemm_splitk_accum_bf16_f32(", text)
        self.assertGreater(start_line, 1)

    def test_resolve_host_name_strict_fail_closed(self) -> None:
        direct_src = b'template [[host_name("qs_direct_k")]] [[kernel]] decltype(impl<4>) impl<4>;\n'
        direct_decl = gen.AstDecl(
            file="demo.metal",
            kind="kernel_instantiation",
            name="impl",
            short_name="impl",
            host_name="",
            template_args=["4"],
            template_type_params=[],
            start=0,
            stop=len(direct_src),
            template_start=0,
            template_stop=len(direct_src),
            switch_cases=[],
            op_eq_cases=[],
            attrs=[{"kind": "MetalHostNameAttr", "start": 11, "stop": 35, "strings": []}],
            params=[],
            fields=[],
        )
        host, s, e = gen.resolve_host_name(direct_decl, direct_src)
        self.assertEqual(host, "qs_direct_k")
        self.assertEqual(direct_src[s:e], b'host_name("qs_direct_k")')

        macro_src = b'QS_INST("qs_demo_k", impl, 4)\n'
        macro_decl = gen.AstDecl(
            file="demo.metal",
            kind="kernel_instantiation",
            name="impl",
            short_name="impl",
            host_name="",
            template_args=["4"],
            template_type_params=[],
            start=0,
            stop=10,
            template_start=0,
            template_stop=10,
            switch_cases=[],
            op_eq_cases=[],
            attrs=[{"kind": "MetalHostNameAttr", "start": 0, "stop": 7, "strings": []}],
            params=[],
            fields=[],
        )
        with self.assertRaises(RuntimeError):
            gen.resolve_host_name(macro_decl, macro_src)

        host, s, e = gen.resolve_host_name(
            macro_decl,
            macro_src,
            preprocessed_insts=[("qs_demo_k", "impl", ["4"], "template ...;")],
        )
        self.assertEqual(host, "qs_demo_k")
        self.assertEqual((s, e), (0, 7))

        no_attr_decl = gen.AstDecl(
            file="demo.metal",
            kind="kernel_instantiation",
            name="impl",
            short_name="impl",
            host_name="",
            template_args=["4"],
            template_type_params=[],
            start=0,
            stop=10,
            template_start=0,
            template_stop=10,
            switch_cases=[],
            op_eq_cases=[],
            attrs=[],
            params=[],
            fields=[],
        )
        with self.assertRaises(RuntimeError) as cm:
            gen.resolve_host_name(
                no_attr_decl,
                macro_src,
                preprocessed_insts=[("qs_demo_k", "impl", ["4"], "template ...;")],
            )
        self.assertIn("Missing HostNameAttr", str(cm.exception))

    def _base_fixtures(self):
        qs_kernels = {
            ("src/metal/a.metal", "qs_k"): {
                "span": "1-3",
                "bytes": [b"kernel void qs_k() {}"],
                "switch_cases": ["0", "1"],
                "kind": "kernel",
                "device_buffers": [("ro", "a", "float"), ("ro", "b", "float"), ("rw", "out", "float")],
                "template_type_params": [],
            }
        }
        qs_helpers: dict[tuple[str, str], dict] = {}
        mlx_decls = {
            ("mlx/a.h", "Add"): {"span": "mlx/a.h:1-5", "sha256": "a" * 64},
            ("mlx/a.h", "Subtract"): {"span": "mlx/a.h:6-10", "sha256": "b" * 64},
        }
        mlx_insts = {
            ("mlx/a.h", "v_Addfloat32float32"): {
                "template_name": "binary_v",
                "template_args": ["float", "float", "Add"],
                "device_buffers": [("ro", "a", "float"), ("ro", "b", "float"), ("rw", "out", "float")],
                "source_metal": "mlx/a.metal",
            },
            ("mlx/a.h", "v_Subtractfloat32float32"): {
                "template_name": "binary_v",
                "template_args": ["float", "float", "Subtract"],
                "device_buffers": [("ro", "a", "float"), ("ro", "b", "float"), ("rw", "out", "float")],
                "source_metal": "mlx/a.metal",
            },
        }
        base_rows = [
            {
                "qs_file": "src/metal/a.metal",
                "qs_kernel": "qs_k[op=0:add]",
                "qs_op": "0",
                "qs_helper": "-",
                "family": "elem_binary",
                "mlx_file": "mlx/a.h",
                "mlx_kernel": "Add",
                "template_instantiation": "v_Addfloat32float32",
                "kind": "homologous",
                "notes": "ok",
            },
            {
                "qs_file": "src/metal/a.metal",
                "qs_kernel": "qs_k[op=1:sub]",
                "qs_op": "1",
                "qs_helper": "-",
                "family": "elem_binary",
                "mlx_file": "mlx/a.h",
                "mlx_kernel": "Subtract",
                "template_instantiation": "v_Subtractfloat32float32",
                "kind": "homologous",
                "notes": "ok",
            },
        ]
        return qs_kernels, qs_helpers, mlx_decls, mlx_insts, base_rows

    def test_fail_closed_validation_and_qs_op(self) -> None:
        qs_kernels, qs_helpers, mlx_decls, mlx_insts, base_rows = self._base_fixtures()
        out = gen.build_tsv_rows(base_rows, qs_kernels, qs_helpers, mlx_decls, mlx_insts)
        by_k = {r[0]: r for r in out}
        self.assertEqual(by_k["qs_k[op=0:add]"][4], "homologous")
        self.assertEqual(by_k["qs_k[op=0:add]"][9], "-")
        self.assertEqual(by_k["qs_k[op=0:add]"][10], "-")
        self.assertEqual(by_k["qs_k[op=0:add]"][11], "-")
        self.assertEqual(by_k["qs_k[op=0:add]"][12], "unverified")
        self.assertEqual(by_k["qs_k[op=0:add]"][13], "-")

        for bad_note in ("", "   ", "-"):
            nh_k = {
                ("src/metal/a.metal", "qs_native_only"): {
                    "span": "1-3",
                    "bytes": [b"kernel void qs_native_only() {}"],
                    "switch_cases": [],
                    "kind": "kernel",
                    "device_buffers": [],
                    "template_type_params": [],
                }
            }
            nh_rows = [
                {
                    "qs_file": "src/metal/a.metal",
                    "qs_kernel": "qs_native_only",
                    "qs_op": "-",
                    "qs_helper": "-",
                    "family": "llm_fused",
                    "mlx_file": "-",
                    "mlx_kernel": "-",
                    "template_instantiation": "-",
                    "kind": "non-homologous",
                    "notes": bad_note,
                }
            ]
            with self.assertRaises(RuntimeError) as cm:
                gen.build_tsv_rows(nh_rows, nh_k, qs_helpers, mlx_decls, mlx_insts)
            self.assertIn("non-homologous row requires a non-empty reason", str(cm.exception))

        mlx_k = {
            ("src/metal/a.metal", "qs_bf16_mlx_demo"): {
                "span": "1-3",
                "bytes": [b"kernel void qs_bf16_mlx_demo() {}"],
                "switch_cases": [],
                "kind": "kernel",
                "device_buffers": [],
                "template_type_params": [],
            }
        }
        mlx_nh_rows = [
            {
                "qs_file": "src/metal/a.metal",
                "qs_kernel": "qs_bf16_mlx_demo",
                "qs_op": "-",
                "qs_helper": "-",
                "family": "norm",
                "mlx_file": "-",
                "mlx_kernel": "-",
                "template_instantiation": "-",
                "kind": "non-homologous",
                "notes": "trying to exempt an _mlx_ kernel",
            }
        ]
        with self.assertRaises(RuntimeError) as cm:
            gen.build_tsv_rows(mlx_nh_rows, mlx_k, qs_helpers, mlx_decls, mlx_insts)
        self.assertIn("MLX-homologous kernel cannot be marked non-homologous", str(cm.exception))

        with self.assertRaises(RuntimeError) as cm:
            gen.build_tsv_rows(base_rows[:1], qs_kernels, qs_helpers, mlx_decls, mlx_insts)
        self.assertIn("Unmapped switch cases", str(cm.exception))

        extra_op = list(base_rows) + [
            dict(base_rows[0], qs_kernel="qs_k[op=7:bogus]", qs_op="7")
        ]
        with self.assertRaises(RuntimeError) as cm:
            gen.build_tsv_rows(extra_op, qs_kernels, qs_helpers, mlx_decls, mlx_insts)
        self.assertIn("is not an AST op case", str(cm.exception))

        no_sw_k = {
            ("src/metal/a.metal", "qs_nosw"): {
                "span": "1-3",
                "bytes": [b"kernel void qs_nosw() {}"],
                "switch_cases": [],
                "kind": "kernel",
                "device_buffers": [("ro", "a", "float"), ("ro", "b", "float"), ("rw", "out", "float")],
                "template_type_params": [],
            }
        }
        no_sw_rows = [dict(base_rows[0], qs_kernel="qs_nosw[op=0:add]", qs_op="0")]
        with self.assertRaises(RuntimeError) as cm:
            gen.build_tsv_rows(no_sw_rows, no_sw_k, qs_helpers, mlx_decls, mlx_insts)
        self.assertIn("no AST op dispatch cases", str(cm.exception))

        dup_op = [
            base_rows[0],
            dict(base_rows[1], qs_kernel="qs_k[op=0:dup_sub]", qs_op="0"),
            base_rows[1],
        ]
        with self.assertRaises(RuntimeError) as cm:
            gen.build_tsv_rows(dup_op, qs_kernels, qs_helpers, mlx_decls, mlx_insts)
        self.assertIn("Duplicate (qs_file, kernel, qs_op)", str(cm.exception))

        extra_k = dict(qs_kernels)
        extra_k[("src/metal/a.metal", "qs_unmapped")] = {
            "span": "4-5",
            "bytes": [b"kernel void qs_unmapped() {}"],
            "switch_cases": [],
            "kind": "kernel",
            "device_buffers": [],
            "template_type_params": [],
        }
        with self.assertRaises(RuntimeError) as cm:
            gen.build_tsv_rows(base_rows, extra_k, qs_helpers, mlx_decls, mlx_insts)
        self.assertIn("Unmapped Quicksilver Metal kernel", str(cm.exception))

    def test_template_instantiation_and_buffer_type_validation(self) -> None:
        qs_kernels, qs_helpers, mlx_decls, mlx_insts, base_rows = self._base_fixtures()

        bogus = [dict(base_rows[0], template_instantiation="anything at all"), base_rows[1]]
        with self.assertRaises(RuntimeError) as cm:
            gen.build_tsv_rows(bogus, qs_kernels, qs_helpers, mlx_decls, mlx_insts)
        self.assertIn("is not a real MLX AST instantiation", str(cm.exception))

        wrong_functor = [
            dict(base_rows[0], template_instantiation="v_Subtractfloat32float32"),
            base_rows[1],
        ]
        with self.assertRaises(RuntimeError) as cm:
            gen.build_tsv_rows(wrong_functor, qs_kernels, qs_helpers, mlx_decls, mlx_insts)
        self.assertIn("does not match mlx_kernel 'Add'", str(cm.exception))

        sm_qs = {
            ("src/metal/qs_ops.metal", "qs_softmax_axis_small_bf16_to_f32"): {
                "span": "1-10",
                "bytes": [b"kernel void qs_softmax_axis_small_bf16_to_f32() {}"],
                "switch_cases": [],
                "kind": "kernel",
                "device_buffers": [("ro", "src", "bfloat16_t"), ("rw", "dst", "float")],
                "template_type_params": [],
            }
        }
        sm_decls = {
            ("mlx/softmax.h", "softmax_single_row"): {"span": "mlx/softmax.h:1-10", "sha256": "c" * 64}
        }
        sm_insts = {
            ("mlx/softmax.h", "block_softmax_precise_bfloat16"): {
                "template_name": "softmax_single_row",
                "template_args": ["bfloat16_t", "float"],
                "device_buffers": [("ro", "in", "bfloat16_t"), ("rw", "out", "bfloat16_t")],
                "source_metal": "mlx/softmax.metal",
            }
        }
        sm_rows = [
            {
                "qs_file": "src/metal/qs_ops.metal",
                "qs_kernel": "qs_softmax_axis_small_bf16_to_f32",
                "qs_op": "-",
                "qs_helper": "-",
                "family": "softmax",
                "mlx_file": "mlx/softmax.h",
                "mlx_kernel": "softmax_single_row",
                "template_instantiation": "block_softmax_precise_bfloat16",
                "kind": "homologous",
                "notes": "wrong output dtype",
            }
        ]
        with self.assertRaises(RuntimeError) as cm:
            gen.build_tsv_rows(sm_rows, sm_qs, {}, sm_decls, sm_insts)
        self.assertIn("rw:dst:float!=bfloat16_t", str(cm.exception))

        tpl_qs = {
            ("src/metal/g.metal", "qs_tpl"): {
                "span": "1-5",
                "bytes": [b"template <typename T> kernel void qs_tpl() {}"],
                "switch_cases": [],
                "kind": "kernel_template",
                "device_buffers": [("ro", "a", "T"), ("rw", "out", "T")],
                "template_type_params": ["T"],
            }
        }
        tpl_decls = {("mlx/g.h", "gemm"): {"span": "mlx/g.h:1-5", "sha256": "d" * 64}}
        tpl_inst_ok = {
            ("mlx/g.h", "gemm_bf16"): {
                "template_name": "gemm",
                "template_args": ["bfloat16_t"],
                "device_buffers": [("ro", "a", "bfloat16_t"), ("rw", "out", "bfloat16_t")],
                "source_metal": "mlx/g.metal",
            }
        }
        tpl_inst_bad = {
            ("mlx/g.h", "gemm_bf16_f32"): {
                "template_name": "gemm",
                "template_args": ["bfloat16_t", "float"],
                "device_buffers": [("ro", "a", "bfloat16_t"), ("rw", "out", "float")],
                "source_metal": "mlx/g.metal",
            }
        }
        tpl_row = [
            {
                "qs_file": "src/metal/g.metal",
                "qs_kernel": "qs_tpl",
                "qs_op": "-",
                "qs_helper": "-",
                "family": "gemm",
                "mlx_file": "mlx/g.h",
                "mlx_kernel": "gemm",
                "template_instantiation": "gemm_bf16",
                "kind": "homologous",
                "notes": "ok",
            }
        ]
        self.assertEqual(len(gen.build_tsv_rows(tpl_row, tpl_qs, {}, tpl_decls, tpl_inst_ok)), 1)
        tpl_row_bad = [dict(tpl_row[0], template_instantiation="gemm_bf16_f32")]
        with self.assertRaises(RuntimeError) as cm:
            gen.build_tsv_rows(tpl_row_bad, tpl_qs, {}, tpl_decls, tpl_inst_bad)
        self.assertIn("tparam:T:ro,rw!=none", str(cm.exception))

    def test_adapted_kind_rules(self) -> None:
        dot_qs = {
            ("src/metal/qs_ops.metal", "qs_bf16_mlx_dot_product_bf16"): {
                "span": "1-20",
                "bytes": [b"kernel void qs_bf16_mlx_dot_product_bf16() {}"],
                "switch_cases": [],
                "kind": "kernel",
                "device_buffers": [
                    ("ro", "a", "bfloat16_t"),
                    ("ro", "b", "bfloat16_t"),
                    ("rw", "out", "bfloat16_t"),
                ],
                "template_type_params": [],
            }
        }
        dot_decls = {("mlx/dot.h", "dot_product"): {"span": "mlx/dot.h:1-20", "sha256": "e" * 64}}
        dot_insts = {
            ("mlx/dot.h", "dot_product_bfloat16_it32_tg512_sg16"): {
                "template_name": "dot_product",
                "template_args": ["bfloat16_t", "32", "512", "16"],
                "device_buffers": [
                    ("ro", "a", "bfloat16_t"),
                    ("ro", "b", "bfloat16_t"),
                    ("rw", "output", "float"),
                ],
                "source_metal": "mlx/dot.metal",
            },
            ("mlx/dot.h", "dot_product_bf16_out"): {
                "template_name": "dot_product",
                "template_args": ["bfloat16_t"],
                "device_buffers": [
                    ("ro", "a", "bfloat16_t"),
                    ("ro", "b", "bfloat16_t"),
                    ("rw", "output", "bfloat16_t"),
                ],
                "source_metal": "mlx/dot.metal",
            },
        }
        good_adapted = [
            {
                "qs_file": "src/metal/qs_ops.metal",
                "qs_kernel": "qs_bf16_mlx_dot_product_bf16",
                "qs_op": "-",
                "qs_helper": "-",
                "family": "dot",
                "mlx_file": "mlx/dot.h",
                "mlx_kernel": "dot_product",
                "template_instantiation": "dot_product_bfloat16_it32_tg512_sg16",
                "kind": "adapted",
                "notes": "buf_mismatch=rw:out:bfloat16_t!=float — fuses sum+cast",
            }
        ]
        out = gen.build_tsv_rows(good_adapted, dot_qs, {}, dot_decls, dot_insts)
        self.assertEqual(len(out), 1)
        self.assertEqual(out[0][4], "adapted")
        self.assertEqual(out[0][9], "rw:out:bfloat16_t!=float")
        self.assertEqual(out[0][10], "-")
        self.assertEqual(out[0][11], "-")
        self.assertEqual(out[0][12], "unverified")
        self.assertEqual(out[0][13], "-")

        bad_inst = [dict(good_adapted[0], template_instantiation="nonexistent_host_name")]
        with self.assertRaises(RuntimeError) as cm:
            gen.build_tsv_rows(bad_inst, dot_qs, {}, dot_decls, dot_insts)
        self.assertIn("is not a real MLX AST instantiation", str(cm.exception))

        matching_adapted = [dict(good_adapted[0], template_instantiation="dot_product_bf16_out")]
        with self.assertRaises(RuntimeError) as cm:
            gen.build_tsv_rows(matching_adapted, dot_qs, {}, dot_decls, dot_insts)
        self.assertIn("must use kind='homologous'", str(cm.exception))

        missing_decl = [dict(good_adapted[0], notes="no mismatch tag")]
        with self.assertRaises(RuntimeError) as cm:
            gen.build_tsv_rows(missing_decl, dot_qs, {}, dot_decls, dot_insts)
        self.assertIn("must declare AST mismatch in notes", str(cm.exception))

        wrong_decl = [dict(good_adapted[0], notes="buf_mismatch=rw:out:half!=float")]
        with self.assertRaises(RuntimeError) as cm:
            gen.build_tsv_rows(wrong_decl, dot_qs, {}, dot_decls, dot_insts)
        self.assertIn("differs from AST mismatch", str(cm.exception))

    def test_binding_ast_validation(self) -> None:
        import hashlib
        import tempfile

        qs_params = [
            {"name": "x", "qual": "const device bfloat16_t *", "desugared": "const device bfloat16_t *", "addr_space": "device", "is_ptr": True, "is_ref": False, "attrs": ["MetalBufferIndexAttr"]},
            {"name": "w", "qual": "const device bfloat16_t *", "desugared": "const device bfloat16_t *", "addr_space": "device", "is_ptr": True, "is_ref": False, "attrs": ["MetalBufferIndexAttr"]},
            {"name": "out", "qual": "device bfloat16_t *", "desugared": "device bfloat16_t *", "addr_space": "device", "is_ptr": True, "is_ref": False, "attrs": ["MetalBufferIndexAttr"]},
            {"name": "p", "qual": "const constant QsRmsNormParams &", "desugared": "const constant QsRmsNormParams &", "addr_space": "constant", "is_ptr": False, "is_ref": True, "attrs": ["MetalBufferIndexAttr"]},
            {"name": "tgid", "qual": "uint", "desugared": "unsigned int", "addr_space": "", "is_ptr": False, "is_ref": False, "attrs": ["MetalThreadGroupPosGridAttr"]},
            {"name": "tid", "qual": "uint", "desugared": "unsigned int", "addr_space": "", "is_ptr": False, "is_ref": False, "attrs": ["MetalThreadIndexGroupAttr"]},
            {"name": "lsize", "qual": "uint", "desugared": "unsigned int", "addr_space": "", "is_ptr": False, "is_ref": False, "attrs": ["MetalThreadsPerGroupAttr"]},
            {"name": "lane", "qual": "uint", "desugared": "unsigned int", "addr_space": "", "is_ptr": False, "is_ref": False, "attrs": ["MetalThreadIndexSIMDGroupAttr"]},
            {"name": "sgi", "qual": "uint", "desugared": "unsigned int", "addr_space": "", "is_ptr": False, "is_ref": False, "attrs": ["MetalSIMDGroupIndexGroupAttr"]},
        ]
        mlx_params = [
            {"name": "x", "qual": "const device bfloat *", "desugared": "const device bfloat *", "addr_space": "device", "is_ptr": True, "is_ref": False, "attrs": []},
            {"name": "w", "qual": "const device bfloat *", "desugared": "const device bfloat *", "addr_space": "device", "is_ptr": True, "is_ref": False, "attrs": []},
            {"name": "out", "qual": "device bfloat *", "desugared": "device bfloat *", "addr_space": "device", "is_ptr": True, "is_ref": False, "attrs": []},
            {"name": "eps", "qual": "const constant float &", "desugared": "const constant float &", "addr_space": "constant", "is_ptr": False, "is_ref": True, "attrs": []},
            {"name": "axis_size", "qual": "const constant uint &", "desugared": "const constant unsigned int &", "addr_space": "constant", "is_ptr": False, "is_ref": True, "attrs": []},
            {"name": "w_stride", "qual": "const constant uint &", "desugared": "const constant unsigned int &", "addr_space": "constant", "is_ptr": False, "is_ref": True, "attrs": []},
            {"name": "gid", "qual": "uint", "desugared": "unsigned int", "addr_space": "", "is_ptr": False, "is_ref": False, "attrs": ["MetalThreadGroupPosGridAttr"]},
            {"name": "lid", "qual": "uint", "desugared": "unsigned int", "addr_space": "", "is_ptr": False, "is_ref": False, "attrs": ["MetalThreadPosGroupAttr"]},
            {"name": "lsize", "qual": "uint", "desugared": "unsigned int", "addr_space": "", "is_ptr": False, "is_ref": False, "attrs": ["MetalThreadsPerGroupAttr"]},
            {"name": "simd_lane_id", "qual": "uint", "desugared": "unsigned int", "addr_space": "", "is_ptr": False, "is_ref": False, "attrs": ["MetalThreadIndexSIMDGroupAttr"]},
            {"name": "simd_group_id", "qual": "uint", "desugared": "unsigned int", "addr_space": "", "is_ptr": False, "is_ref": False, "attrs": ["MetalSIMDGroupIndexGroupAttr"]},
        ]
        mlx_single_params = [p for p in mlx_params if p["name"] != "lsize"]

        def make_qs_k(params_list: list[dict]) -> dict:
            return {
                ("src/metal/qs_ops.metal", "qs_rms_norm_mlx_bf16"): {
                    "span": "290-395",
                    "bytes": [b"kernel void qs_rms_norm_mlx_bf16() {}"],
                    "switch_cases": [],
                    "op_eq_cases": [],
                    "kind": "kernel",
                    "params": params_list,
                    "device_buffers": gen.extract_device_buffers(params_list),
                    "template_type_params": [],
                }
            }

        qs_k = make_qs_k(qs_params)
        qs_structs = {("src/metal/qs_ops.metal", "QsRmsNormParams"): {"M", "H", "eps", "has_weight"}}
        mlx_decls = {
            ("mlx/backend/metal/kernels/rms_norm.metal", "rms_looped"): {
                "span": "mlx/backend/metal/kernels/rms_norm.metal:83-157",
                "sha256": "f" * 64,
            },
            ("mlx/backend/metal/kernels/rms_norm.metal", "rms_single_row"): {
                "span": "mlx/backend/metal/kernels/rms_norm.metal:13-81",
                "sha256": "e" * 64,
            },
        }

        def make_mlx_insts(looped_params: list[dict], single_params: list[dict] | None = None) -> dict:
            sp = single_params if single_params is not None else mlx_single_params
            return {
                ("mlx/backend/metal/kernels/rms_norm.metal", "rms_loopedbfloat16"): {
                    "template_name": "rms_looped",
                    "template_args": ["bfloat16_t", "4"],
                    "params": looped_params,
                    "device_buffers": gen.extract_device_buffers(looped_params),
                    "source_metal": "mlx/backend/metal/kernels/rms_norm.metal",
                },
                ("mlx/backend/metal/kernels/rms_norm.metal", "rmsbfloat16"): {
                    "template_name": "rms_single_row",
                    "template_args": ["bfloat16_t", "4"],
                    "params": sp,
                    "device_buffers": gen.extract_device_buffers(sp),
                    "source_metal": "mlx/backend/metal/kernels/rms_norm.metal",
                },
            }

        mlx_insts = make_mlx_insts(mlx_params)
        row = {
            "qs_file": "src/metal/qs_ops.metal",
            "qs_kernel": "qs_rms_norm_mlx_bf16[path=looped]",
            "qs_op": "-",
            "qs_helper": "-",
            "family": "norm_rope_softmax",
            "mlx_file": "mlx/backend/metal/kernels/rms_norm.metal",
            "mlx_kernel": "rms_looped",
            "template_instantiation": "rms_loopedbfloat16",
            "kind": "homologous",
            "binding": "targets/bindings/rms_norm.json",
            "notes": "rms_norm looped",
        }
        single_row = dict(
            row,
            qs_kernel="qs_rms_norm_mlx_bf16[path=single_row_aligned]",
            mlx_kernel="rms_single_row",
            template_instantiation="rmsbfloat16",
        )
        qs_dir = REPO_ROOT / "packages/quickproof/quicksilver"
        real_binding_bytes = (qs_dir / "targets/bindings/rms_norm.json").read_bytes()
        real_binding_sha = hashlib.sha256(real_binding_bytes).hexdigest()

        out = gen.build_tsv_rows(
            [row, single_row], qs_k, {}, mlx_decls, mlx_insts, qs_structs=qs_structs, qs_dir=qs_dir
        )
        self.assertEqual(out[0][10], "targets/bindings/rms_norm.json")
        self.assertEqual(out[0][11], real_binding_sha)
        self.assertEqual(out[1][11], real_binding_sha)

        def run_with_mutated_binding(mutate_fn, target_row=row, qk=qs_k, mi=mlx_insts, expected_err=""):
            with tempfile.TemporaryDirectory() as td:
                td_path = pathlib.Path(td)
                bdir = td_path / "targets/bindings"
                bdir.mkdir(parents=True)
                doc = json.loads(real_binding_bytes.decode("utf-8"))
                mutate_fn(doc)
                (bdir / "rms_norm.json").write_text(json.dumps(doc), encoding="utf-8")
                with self.assertRaises(RuntimeError) as cm:
                    gen.build_tsv_rows(
                        [target_row], qk, {}, mlx_decls, mi, qs_structs=qs_structs, qs_dir=td_path
                    )
                if expected_err:
                    self.assertIn(expected_err, str(cm.exception))

        renamed_struct = {("src/metal/qs_ops.metal", "QsRmsNormParams"): {"M", "hidden", "eps", "has_weight"}}
        with self.assertRaises(RuntimeError) as cm:
            gen.build_tsv_rows(
                [row], qs_k, {}, mlx_decls, mlx_insts, qs_structs=renamed_struct, qs_dir=qs_dir
            )
        self.assertIn("unknown field 'H'", str(cm.exception))

        renamed_qs_p = [dict(p, name="params") if p["name"] == "p" else p for p in qs_params]
        with self.assertRaises(RuntimeError) as cm:
            gen.build_tsv_rows(
                [row], make_qs_k(renamed_qs_p), {}, mlx_decls, mlx_insts, qs_structs=qs_structs, qs_dir=qs_dir
            )
        self.assertIn("unknown QS param 'p'", str(cm.exception))

        bad_mlx_scalar = [dict(p, name="dim") if p["name"] == "axis_size" else p for p in mlx_params]
        with self.assertRaises(RuntimeError) as cm:
            gen.build_tsv_rows(
                [row], qs_k, {}, mlx_decls, make_mlx_insts(bad_mlx_scalar), qs_structs=qs_structs, qs_dir=qs_dir
            )
        self.assertIn("unbound MLX scalar param", str(cm.exception))

        extra_mlx_buf = mlx_params + [
            {"name": "bias", "qual": "const device bfloat *", "desugared": "const device bfloat *", "addr_space": "device", "is_ptr": True, "is_ref": False, "attrs": []}
        ]
        with self.assertRaises(RuntimeError) as cm:
            gen.build_tsv_rows(
                [row], qs_k, {}, mlx_decls, make_mlx_insts(extra_mlx_buf), qs_structs=qs_structs, qs_dir=qs_dir
            )
        self.assertIn("unbound MLX device buffer(s): ['bias']", str(cm.exception))

        wrong_qs_attr = [
            dict(p, attrs=["MetalThreadIndexSIMDGroupAttr"]) if p["name"] == "tgid" else p
            for p in qs_params
        ]
        with self.assertRaises(RuntimeError) as cm:
            gen.build_tsv_rows(
                [row], make_qs_k(wrong_qs_attr), {}, mlx_decls, mlx_insts, qs_structs=qs_structs, qs_dir=qs_dir
            )
        self.assertIn("do not match builtin role 'threadgroup_position_in_grid'", str(cm.exception))

        wrong_mlx_attr = [
            dict(p, attrs=["MetalThreadIndexSIMDGroupAttr"]) if p["name"] == "gid" else p
            for p in mlx_params
        ]
        with self.assertRaises(RuntimeError) as cm:
            gen.build_tsv_rows(
                [row], qs_k, {}, mlx_decls, make_mlx_insts(wrong_mlx_attr), qs_structs=qs_structs, qs_dir=qs_dir
            )
        self.assertIn("MLX param 'gid' attrs", str(cm.exception))

        with self.assertRaises(RuntimeError) as cm:
            gen.build_tsv_rows(
                [dict(row, binding="../escape.json")],
                qs_k, {}, mlx_decls, mlx_insts, qs_structs=qs_structs, qs_dir=qs_dir,
            )
        self.assertIn("Invalid binding path", str(cm.exception))

        run_with_mutated_binding(
            lambda d: d["bindings"][row["qs_kernel"]]["builtins"].pop(),
            expected_err="unbound MLX builtin param(s): ['simd_group_id']",
        )
        run_with_mutated_binding(
            lambda d: d["bindings"][row["qs_kernel"]]["builtins"][2].update({"mlx_param": None, "reason": "fake"}),
            expected_err="mlx_param is null for role 'threads_per_threadgroup' but MLX AST has",
        )
        run_with_mutated_binding(
            lambda d: d["bindings"][single_row["qs_kernel"]].update(
                {"builtins": [b for b in d["bindings"][single_row["qs_kernel"]]["builtins"] if b["qs_param"] != "lsize"]}
            ),
            target_row=single_row,
            expected_err="unbound QS builtin param(s): ['lsize']",
        )

        run_with_mutated_binding(
            lambda d: d["bindings"][row["qs_kernel"]]["variants"]["weighted"]["buffers"]["out"].update({"qs_param": "x"}),
            expected_err="bound more than once",
        )
        run_with_mutated_binding(
            lambda d: (
                d["bindings"][row["qs_kernel"]]["variants"]["weighted"]["buffers"]["x"].update({"qs_param": "out"}),
                d["bindings"][row["qs_kernel"]]["variants"]["weighted"]["buffers"]["out"].update({"qs_param": "x"}),
            ),
            expected_err="writable MLX buffer 'out' cannot bind read-only QS buffer 'x'",
        )
        run_with_mutated_binding(
            lambda d: d["bindings"][row["qs_kernel"]]["variants"]["weighted"]["buffers"]["w"].update({"qs_param": "p"}),
            expected_err="qs_param 'p' is not a QS device buffer",
        )

        run_with_mutated_binding(
            lambda d: d["bindings"][row["qs_kernel"]]["variants"]["weighted"]["scalars"]["eps"].update({"expr": "p.epsilon"}),
            expected_err="unknown field 'epsilon'",
        )
        run_with_mutated_binding(
            lambda d: d["bindings"][row["qs_kernel"]]["variants"]["weighted"]["scalars"]["eps"].update({"qs_refs": ["p.eps"]}),
            expected_err="unknown key(s): ['qs_refs']",
        )
        run_with_mutated_binding(
            lambda d: d["bindings"][row["qs_kernel"]].update({"domain": "p.hidden > 4096"}),
            expected_err="unknown field 'hidden'",
        )
        run_with_mutated_binding(
            lambda d: d["bindings"][row["qs_kernel"]]["launch_grid"].update({"lsize_expr": "))((not an expr"}),
            expected_err="invalid expression",
        )
        run_with_mutated_binding(
            lambda d: d["bindings"][row["qs_kernel"]]["launch_grid"].update({"tgid_bound": "tgid < p.rows"}),
            expected_err="unknown field 'rows'",
        )
        run_with_mutated_binding(
            lambda d: d["bindings"][row["qs_kernel"]]["launch_grid"].update({"tgid_bound": "gid_bad < p.M"}),
            expected_err="unknown QS param 'gid_bad'",
        )
        run_with_mutated_binding(
            lambda d: d["bindings"][row["qs_kernel"]]["variants"]["weighted"]["buffers"]["x"].update({"row_slice": "tgid * p.width"}),
            expected_err="unknown field 'width'",
        )
        run_with_mutated_binding(
            lambda d: d["bindings"][row["qs_kernel"]]["variants"]["weighted"].update(
                {"preconditions": [
                    "disjoint(x, out)" if p.startswith("disjoint(") else p
                    for p in d["bindings"][row["qs_kernel"]]["variants"]["weighted"]["preconditions"]
                ]}
            ),
            expected_err="must include disjoint(...) covering all bound QS buffers",
        )
        run_with_mutated_binding(
            lambda d: d["bindings"][row["qs_kernel"]]["variants"]["unweighted"]["buffers"]["w"]["const_buffer"].update({"value": "one"}),
            expected_err="const_buffer.value: must be a finite number",
        )
        run_with_mutated_binding(
            lambda d: d["bindings"][row["qs_kernel"]]["variants"]["unweighted"]["buffers"]["w"]["const_buffer"].update({"len": 0}),
            expected_err="const_buffer.len: must be an integer >= 1",
        )
        run_with_mutated_binding(
            lambda d: d["bindings"][row["qs_kernel"]]["variants"]["unweighted"]["buffers"]["w"]["const_buffer"].update({"dtype": "float"}),
            expected_err="const_buffer.dtype: 'float'",
        )
        run_with_mutated_binding(
            lambda d: (
                d["bindings"][row["qs_kernel"]]["variants"]["weighted"].__setitem__(
                    "precondtions", d["bindings"][row["qs_kernel"]]["variants"]["weighted"].pop("preconditions")
                )
            ),
            expected_err="unknown key(s): ['precondtions']",
        )
        run_with_mutated_binding(
            lambda d: d["bindings"][row["qs_kernel"]]["variants"]["weighted"].update(
                {"preconditions": [p for p in d["bindings"][row["qs_kernel"]]["variants"]["weighted"]["preconditions"] if "has_weight" not in p]}
            ),
            expected_err="unconstrained QS struct field(s) on 'p': ['has_weight']",
        )

        # Pairing thread_index_in_threadgroup with thread_position_in_threadgroup needs a 1D grid.
        run_with_mutated_binding(
            lambda d: d["bindings"][row["qs_kernel"]]["launch_grid"].update({"threadgroup_dims": "2D"}),
            expected_err="requires launch_grid.threadgroup_dims == '1D'",
        )

        run_with_mutated_binding(
            lambda d: d.update({"schema": "quicksilver/homology-binding/v999"}),
            expected_err="has schema 'quicksilver/homology-binding/v999'",
        )
        run_with_mutated_binding(
            lambda d: d.update({"family": "elem_unary"}),
            expected_err="has family 'elem_unary' != row family 'norm_rope_softmax'",
        )
        run_with_mutated_binding(
            lambda d: d["bindings"][row["qs_kernel"]].update({"mlx_kernel": "rms_single_row"}),
            expected_err="mlx_kernel='rms_single_row' != 'rms_looped'",
        )
        run_with_mutated_binding(
            lambda d: d["bindings"][row["qs_kernel"]].update({"mlx_host_name": "rmsbfloat16"}),
            expected_err="mlx_host_name='rmsbfloat16' != 'rms_loopedbfloat16'",
        )
        run_with_mutated_binding(
            lambda d: d["bindings"][row["qs_kernel"]].update({"qs_kernel": "qs_other"}),
            expected_err="qs_kernel='qs_other' != 'qs_rms_norm_mlx_bf16'",
        )

        run_with_mutated_binding(
            lambda d: d["bindings"][row["qs_kernel"]]["variants"]["weighted"]["preconditions"].append("0 == 1"),
            expected_err="constant-only comparison is forbidden",
        )
        run_with_mutated_binding(
            lambda d: d["bindings"][row["qs_kernel"]]["variants"]["weighted"]["preconditions"].append("2 + 2 == 5"),
            expected_err="constant-only comparison is forbidden",
        )
        # Device facts are not binding names: the grammar has no environment constants.
        run_with_mutated_binding(
            lambda d: d["bindings"][row["qs_kernel"]]["variants"]["weighted"]["preconditions"].append(
                "threadgroup_dim_y == 1 && threadgroup_dim_z == 1"
            ),
            expected_err="unknown QS param 'threadgroup_dim_y'",
        )
        run_with_mutated_binding(
            lambda d: d["bindings"][row["qs_kernel"]]["variants"]["weighted"]["preconditions"].append(
                "mlx_max_total_threads_per_threadgroup == 1024"
            ),
            expected_err="unknown QS param 'mlx_max_total_threads_per_threadgroup'",
        )

        extra_qs_buf = qs_params + [
            {"name": "extra_buf", "qual": "const device bfloat16_t *", "desugared": "const device bfloat16_t *", "addr_space": "device", "is_ptr": True, "is_ref": False, "attrs": ["MetalBufferIndexAttr"]}
        ]
        with self.assertRaises(RuntimeError) as cm:
            gen.build_tsv_rows(
                [row], make_qs_k(extra_qs_buf), {}, mlx_decls, mlx_insts, qs_structs=qs_structs, qs_dir=qs_dir
            )
        self.assertIn("unbound QS device buffer(s): ['extra_buf']", str(cm.exception))

        # QS has only {x, out}, so 'out' is already bound when w's qs_unused_param is checked.
        qs_no_w = [p for p in qs_params if p["name"] != "w"]
        run_with_mutated_binding(
            lambda d: (
                d["bindings"][row["qs_kernel"]]["variants"].pop("weighted"),
                d["bindings"][row["qs_kernel"]]["variants"]["unweighted"]["buffers"]["w"].update({"qs_unused_param": "out"}),
            ),
            qk=make_qs_k(qs_no_w),
            expected_err="qs_unused_param: QS device buffer 'out' already bound in this variant",
        )

        run_with_mutated_binding(
            lambda d: [
                b.update({"reason": "   "})
                for b in d["bindings"][single_row["qs_kernel"]]["builtins"]
                if b["mlx_param"] is None
            ],
            target_row=single_row,
            expected_err="unpaired builtin requires non-empty reason",
        )
        run_with_mutated_binding(
            lambda d: [
                b.pop("reason", None)
                for b in d["bindings"][single_row["qs_kernel"]]["builtins"]
                if b["mlx_param"] is None
            ],
            target_row=single_row,
            expected_err="unpaired builtin requires non-empty reason",
        )

        run_with_mutated_binding(
            lambda d: d["bindings"][row["qs_kernel"]]["variants"]["weighted"].update(
                {"preconditions": [
                    "disjoint(x, w, out, x)" if p.startswith("disjoint(") else p
                    for p in d["bindings"][row["qs_kernel"]]["variants"]["weighted"]["preconditions"]
                ]}
            ),
            expected_err="duplicate buffer argument in disjoint(x, w, out, x)",
        )

        # Same ro dtype multiset on both sides, but the bound pair x -> x differs.
        qs_swap_dtype = [
            dict(p, qual="const device float *", desugared="const device float *") if p["name"] == "x" else p
            for p in qs_params
        ]
        mlx_swap_dtype = [
            dict(p, qual="const device float *", desugared="const device float *") if p["name"] == "w" else p
            for p in mlx_params
        ]
        run_with_mutated_binding(
            lambda d: d["bindings"][row["qs_kernel"]]["variants"].pop("unweighted"),
            qk=make_qs_k(qs_swap_dtype),
            mi=make_mlx_insts(mlx_swap_dtype),
            expected_err="QS buffer 'x' dtype 'float' != MLX buffer 'x' dtype 'bfloat16_t'",
        )

        run_with_mutated_binding(
            lambda d: d["bindings"][row["qs_kernel"]]["builtins"][2].update({"qs_param": None, "reason": "fake"}),
            expected_err="qs_param is null for role 'threads_per_threadgroup' but QS AST has",
        )

        # Name kinds per expression position, and literal division by zero.
        run_with_mutated_binding(
            lambda d: d["bindings"][row["qs_kernel"]]["variants"]["weighted"]["scalars"]["axis_size"].update({"expr": "x"}),
            expected_err="device buffer 'x' may only appear inside disjoint(...)",
        )
        run_with_mutated_binding(
            lambda d: d["bindings"][row["qs_kernel"]]["variants"]["weighted"]["scalars"]["axis_size"].update({"expr": "p"}),
            expected_err="struct param 'p' must select a field",
        )
        run_with_mutated_binding(
            lambda d: d["bindings"][row["qs_kernel"]]["variants"]["weighted"]["scalars"]["axis_size"].update({"expr": "tid"}),
            expected_err="builtin param 'tid' not allowed in scalar expression",
        )
        run_with_mutated_binding(
            lambda d: d["bindings"][row["qs_kernel"]]["variants"]["weighted"]["scalars"]["w_stride"].update({"expr": "1 / 0"}),
            expected_err="division or modulo by zero",
        )
        run_with_mutated_binding(
            lambda d: d["bindings"][row["qs_kernel"]]["variants"]["weighted"]["preconditions"].append("disjoint(x, w, out) && x == 0"),
            expected_err="device buffer 'x' may only appear inside disjoint(...)",
        )

        with self.assertRaises(RuntimeError) as cm:
            gen.extract_device_buffers([{"name": "x", "qual": "const device float *", "attrs": []}])
        self.assertIn("missing required 'addr_space' field", str(cm.exception))

        nh_k = {
            ("src/metal/qs_ops.metal", "qs_native_demo"): {
                "span": "1-3",
                "bytes": [b"kernel void qs_native_demo() {}"],
                "switch_cases": [],
                "op_eq_cases": [],
                "kind": "kernel",
                "params": [],
                "device_buffers": [],
                "template_type_params": [],
            }
        }
        nh_row = {
            "qs_file": "src/metal/qs_ops.metal",
            "qs_kernel": "qs_native_demo",
            "qs_op": "-",
            "qs_helper": "-",
            "family": "llm_fused",
            "mlx_file": "-",
            "mlx_kernel": "-",
            "template_instantiation": "-",
            "kind": "non-homologous",
            "binding": "targets/bindings/rms_norm.json",
            "notes": "native",
        }
        with self.assertRaises(RuntimeError) as cm:
            gen.build_tsv_rows([nh_row], nh_k, {}, mlx_decls, mlx_insts, qs_structs=qs_structs, qs_dir=qs_dir)
        self.assertIn("non-homologous row must not declare a binding", str(cm.exception))

        adapted_mlx_params = [
            dict(p, qual="device float *", desugared="device float *") if p["name"] == "out" else p
            for p in mlx_params
        ]
        adapted_row = dict(row, kind="adapted", notes="buf_mismatch=rw:out:bfloat16_t!=float")
        with self.assertRaises(RuntimeError) as cm:
            gen.build_tsv_rows(
                [adapted_row], qs_k, {}, mlx_decls, make_mlx_insts(adapted_mlx_params), qs_structs=qs_structs, qs_dir=qs_dir
            )
        self.assertIn("adapted row must not declare a 1:1 binding", str(cm.exception))

    def test_binding_lean_export(self) -> None:
        import hashlib
        import shutil
        import tempfile

        qs_dir = REPO_ROOT / "packages/quickproof/quicksilver"
        rows = gen.load_homology_map(MAP_PATH)
        src_ref = "targets/bindings/rms_norm.json"
        ref = "targets/bindings/rms_norm.lean"
        looped_name = "qs_rms_norm_mlx_bf16[path=looped]"

        rendered = gen.render_binding_exports(qs_dir, rows)
        self.assertEqual(sorted(rendered), [ref])
        self.assertEqual((qs_dir / ref).read_bytes(), rendered[ref].encode("utf-8"))
        self.assertEqual(gen.sync_binding_exports(qs_dir, rows, write=False), [])
        self.assertEqual(gen.render_binding_exports(qs_dir, rows), rendered)

        # llvmlean's types, one namespace, the schema; values are literals and constructors only.
        text = rendered[ref]
        self.assertIn("\nimport Llvmlean.Export\n", text)
        self.assertIn("\nnamespace Bindings.RmsNorm\n", text)
        self.assertIn("\ndef exported : Llvmlean.Binding.Export where\n", text)
        self.assertIn(f'\n  schema := "{gen.BINDING_EXPORT_SCHEMA}"\n', text)
        self.assertIn('\n  source := "targets/bindings/rms_norm.json"\n', text)
        self.assertTrue(text.endswith("\nend Bindings.RmsNorm\n"))
        self.assertIn('("w", .const (.bf16 0x3F80) 1 (some "w"))', text)
        self.assertIn('("w", .const (.f32 0x3F800000) 1 (some "w"))', text)
        self.assertIn(
            '      lsizeExpr := .call .min [.call .max [.binop .mul (.num 32) (.call .ceil '
            '[.binop .div (.var "p.H") (.num 128)]), .num 32], .num 1024],\n',
            text,
        )
        # Only the MLX-order single-row entries state the scope atom `lsize * 4 >= p.H`.
        atom = '.cmp .ge (.binop .mul (.var "lsize") (.num 4)) (.var "p.H")'
        doc, raw = gen.load_binding_file(qs_dir, src_ref)
        export = gen.build_binding_export(src_ref, doc, raw)
        for key in export["bindings"]:
            entry_text = text.split(f'    ("{key}", {{\n', 1)[1].split("\n      launchGrid", 1)[0]
            single_mlx = key.startswith("qs_rms_norm_mlx_") and "single_row" in key
            self.assertEqual(atom in entry_text, single_mlx, key)
            if single_mlx:
                bi = {b["role"]: b["qs_param"] for b in export["bindings"][key]["builtins"]}
                self.assertEqual(bi["threads_per_threadgroup"], "lsize")

        self.assertEqual(export["schema"], gen.BINDING_EXPORT_SCHEMA)
        self.assertEqual(export["source"], src_ref)
        self.assertEqual(
            export["source_sha256"], hashlib.sha256((qs_dir / src_ref).read_bytes()).hexdigest()
        )
        bound_rows = {r["qs_kernel"] for r in rows if r.get("binding") == src_ref}
        self.assertEqual(set(export["bindings"]), bound_rows)

        def assert_tree(node: object, kind: str) -> None:
            self.assertIsInstance(node, dict)
            if not {"binop", "call", "cmp"} & set(node):
                self.assertEqual(len(node), 1, f"single-tag node has extra keys: {node!r}")
            if "num" in node:
                self.assertEqual(kind, "arith")
                self.assertIs(type(node["num"]), int)
            elif "ident" in node:
                self.assertEqual(kind, "arith")
                self.assertTrue(node["ident"] and all(isinstance(p, str) and p.isidentifier() for p in node["ident"]))
            elif "neg" in node:
                self.assertEqual(kind, "arith")
                assert_tree(node["neg"], "arith")
            elif "binop" in node:
                self.assertEqual(set(node), {"binop", "l", "r"})
                self.assertIn(node["binop"], {"+", "-", "*", "/", "%"})
                assert_tree(node["l"], "arith")
                assert_tree(node["r"], "arith")
            elif "call" in node:
                self.assertEqual(set(node), {"call", "args"})
                self.assertEqual(len(node["args"]), {"min": 2, "max": 2, "ceil": 1}[node["call"]])
                for a in node["args"]:
                    assert_tree(a, "arith")
            elif "cmp" in node:
                self.assertEqual(kind, "bool")
                self.assertEqual(set(node), {"cmp", "l", "r"})
                self.assertIn(node["cmp"], {"==", "!=", "<", "<=", ">", ">="})
                assert_tree(node["l"], "arith")
                assert_tree(node["r"], "arith")
            elif "and" in node:
                self.assertEqual(kind, "bool")
                self.assertGreaterEqual(len(node["and"]), 2)
                for a in node["and"]:
                    assert_tree(a, "bool")
            elif "disjoint" in node:
                self.assertEqual(kind, "bool")
                self.assertTrue(all(isinstance(b, str) for b in node["disjoint"]))
            else:
                self.fail(f"node outside the closed export node set: {node!r}")

        for entry in export["bindings"].values():
            self.assertEqual(
                set(entry),
                {"qs_kernel", "mlx_kernel", "mlx_host_name", "domain", "launch_grid", "builtins", "variants"},
            )
            assert_tree(entry["domain"], "bool")
            assert_tree(entry["launch_grid"]["lsize_expr"], "arith")
            assert_tree(entry["launch_grid"]["tgid_bound"], "bool")
            for bi in entry["builtins"]:
                self.assertEqual(set(bi), {"role", "qs_param", "mlx_param"})
            for variant in entry["variants"].values():
                for buf in variant["buffers"].values():
                    if "row_slice" in buf:
                        assert_tree(buf["row_slice"], "arith")
                for scalar in variant["scalars"].values():
                    assert_tree(scalar, "arith")
                for pre in variant["preconditions"]:
                    assert_tree(pre, "bool")

        p_h = {"ident": ["p", "H"]}
        looped = export["bindings"][looped_name]
        self.assertEqual(looped["domain"], {"cmp": ">", "l": p_h, "r": {"num": 4096}})
        self.assertEqual(
            looped["launch_grid"]["lsize_expr"],
            {"call": "min", "args": [
                {"call": "max", "args": [
                    {"binop": "*", "l": {"num": 32}, "r": {"call": "ceil", "args": [
                        {"binop": "/", "l": p_h, "r": {"num": 128}}
                    ]}},
                    {"num": 32},
                ]},
                {"num": 1024},
            ]},
        )
        self.assertEqual(
            looped["variants"]["weighted"]["preconditions"],
            [{"cmp": "!=", "l": {"ident": ["p", "has_weight"]}, "r": {"num": 0}}, {"disjoint": ["x", "w", "out"]}],
        )
        self.assertEqual(
            looped["variants"]["weighted"]["buffers"]["x"],
            {"qs_param": "x", "row_slice": {"binop": "*", "l": {"ident": ["tgid"]}, "r": p_h}},
        )
        self.assertEqual(
            looped["variants"]["unweighted"]["buffers"]["w"],
            {"const_buffer": {"dtype": "bfloat16_t", "len": 1, "bits": 0x3F80}, "qs_unused_param": "w"},
        )
        self.assertEqual(looped["variants"]["unweighted"]["scalars"]["w_stride"], {"num": 0})
        self.assertEqual(
            export["bindings"]["qs_rms_norm_mlx_bf16[path=single_row_tail]"]["domain"],
            {"and": [
                {"cmp": "<=", "l": p_h, "r": {"num": 4096}},
                {"cmp": "!=", "l": {"binop": "%", "l": p_h, "r": {"num": 4}}, "r": {"num": 0}},
                {"cmp": ">=", "l": {"binop": "*", "l": {"ident": ["lsize"]}, "r": {"num": 4}}, "r": p_h},
            ]},
        )

        # Unary minus, n-ary conjunction, and fail-closed serialisation of unknown nodes.
        self.assertEqual(
            gen.binding_tree_to_json(gen.parse_binding_arith_expr("-p.H + -3")[0]),
            {"binop": "+", "l": {"neg": p_h}, "r": {"num": -3}},
        )
        self.assertEqual(
            gen.binding_tree_to_json(gen.parse_binding_bool_expr("p.M > 0 && p.H > 0 && tgid < p.M")[0])["and"][2],
            {"cmp": "<", "l": {"ident": ["tgid"]}, "r": {"ident": ["p", "M"]}},
        )
        with self.assertRaises(RuntimeError):
            gen.binding_tree_to_json(("or", (("ident", "a"), ("ident", "b"))))
        # In Lean, a negative literal is a negated natural; an unknown node or operator has no form.
        self.assertEqual(
            gen.lean_tree(gen.binding_tree_to_json(gen.parse_binding_arith_expr("-p.H + -3")[0])),
            '.binop .add (.neg (.var "p.H")) (.neg (.num 3))',
        )
        for bad_node in ({"or": []}, {"binop": "^", "l": {"num": 1}, "r": {"num": 2}}, {"num": True}, {"num": 1, "x": 2}):
            with self.assertRaises(RuntimeError):
                gen.lean_tree(bad_node)

        with tempfile.TemporaryDirectory() as td:
            td_path = pathlib.Path(td)
            bdir = td_path / "targets/bindings"
            bdir.mkdir(parents=True)
            shutil.copy(qs_dir / ref, bdir / "rms_norm.lean")
            base_doc = json.loads((qs_dir / src_ref).read_text(encoding="utf-8"))

            def write_doc(mutate) -> None:
                doc = json.loads(json.dumps(base_doc))
                mutate(doc)
                (td_path / src_ref).write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")

            # A mutated binding expression changes the export, and the committed copy goes stale.
            write_doc(lambda d: d["bindings"][looped_name].update({"domain": "p.H > 4095"}))
            mutated = gen.render_binding_exports(td_path, rows)
            self.assertNotEqual(mutated[ref], rendered[ref])
            self.assertIn('      domain := .cmp .gt (.var "p.H") (.num 4095),\n', mutated[ref])
            self.assertEqual(gen.sync_binding_exports(td_path, rows, write=False), [ref])
            self.assertEqual(gen.sync_binding_exports(td_path, rows, write=True), [ref])
            self.assertEqual(gen.sync_binding_exports(td_path, rows, write=False), [])
            self.assertEqual((bdir / "rms_norm.lean").read_text(encoding="utf-8"), mutated[ref])

            # -0.0 keeps its sign end to end: the binding's decimal, the bits, the Lean literal.
            def unweighted_value(value):
                def mutate(d) -> None:
                    for entry in d["bindings"].values():
                        entry["variants"]["unweighted"]["buffers"]["w"]["const_buffer"]["value"] = value
                return mutate

            write_doc(unweighted_value(-0.0))
            neg_zero = gen.render_binding_exports(td_path, rows)[ref]
            self.assertIn('("w", .const (.bf16 0x8000) 1 (some "w"))', neg_zero)
            self.assertIn('("w", .const (.f32 0x80000000) 1 (some "w"))', neg_zero)
            self.assertNotIn("0x3F80", neg_zero)
            write_doc(unweighted_value(0.0))
            pos_zero = gen.render_binding_exports(td_path, rows)[ref]
            self.assertIn('("w", .const (.bf16 0x0000) 1 (some "w"))', pos_zero)
            self.assertIn('("w", .const (.f32 0x00000000) 1 (some "w"))', pos_zero)
            # A decimal that bf16 cannot hold exactly is refused at export time, not rounded.
            write_doc(unweighted_value(0.1))
            with self.assertRaises(RuntimeError) as cm:
                gen.render_binding_exports(td_path, rows)
            self.assertIn("const_buffer.value: 0.1 is not exactly representable in bfloat16_t", str(cm.exception))
            # 1 + 2^-8 is exact in f32 but not in bf16: only the bf16 entries are refused.
            write_doc(unweighted_value(1.00390625))
            with self.assertRaises(RuntimeError) as cm:
                gen.render_binding_exports(td_path, rows)
            self.assertIn("const_buffer.value: 1.00390625 is not exactly representable in bfloat16_t", str(cm.exception))
            self.assertNotIn("representable in float", str(cm.exception))
            # A builtin a domain reads must be the QS argument of a threads_per_threadgroup row.
            aligned_name = "qs_rms_norm_mlx_bf16[path=single_row_aligned]"
            for domain, name, role in (
                ("p.H <= 4096 && (p.H % 4 == 0) && tid * 4 >= p.H", "tid", "'thread_in_threadgroup'"),
                ("p.H <= 4096 && (p.H % 4 == 0) && threads * 4 >= p.H", "threads", "None"),
            ):
                write_doc(lambda d, domain=domain: d["bindings"][aligned_name].update({"domain": domain}))
                with self.assertRaises(RuntimeError) as cm:
                    gen.render_binding_exports(td_path, rows)
                self.assertIn(
                    f"domain: `{name}` is not the QS argument of a builtin row with role in "
                    f"['threads_per_threadgroup'] (row role: {role})",
                    str(cm.exception),
                )
            write_doc(
                lambda d: d["bindings"][aligned_name].update(
                    {"builtins": [b for b in d["bindings"][aligned_name]["builtins"] if b["role"] != "threads_per_threadgroup"]}
                )
            )
            with self.assertRaises(RuntimeError) as cm:
                gen.render_binding_exports(td_path, rows)
            self.assertIn("domain: `lsize` is not the QS argument of a builtin row", str(cm.exception))
            write_doc(lambda d: None)
            self.assertEqual(gen.sync_binding_exports(td_path, rows, write=True), [ref])

            for orphan_ref in ("targets/bindings/old.lean", "targets/bindings/sub/deep/old.lean"):
                orphan = td_path / orphan_ref
                orphan.parent.mkdir(parents=True, exist_ok=True)
                orphan.write_text("{}\n", encoding="utf-8")
                stale = gen.sync_binding_exports(td_path, rows, write=False)
                self.assertEqual(stale, [f"{orphan_ref} (orphan: no homology-map row references its source)"])
                self.assertTrue(orphan.exists())
                self.assertEqual(len(gen.sync_binding_exports(td_path, rows, write=True)), 1)
                self.assertFalse(orphan.exists())
                self.assertEqual(gen.sync_binding_exports(td_path, rows, write=False), [])
            shutil.rmtree(bdir / "sub")

            # A missing export is stale.
            (bdir / "rms_norm.lean").unlink()
            self.assertEqual(gen.sync_binding_exports(td_path, rows, write=False), [f"{ref} (missing)"])
            gen.sync_binding_exports(td_path, rows, write=True)

            # Binding refs must be exactly targets/bindings/<name>.json.
            (bdir / "sub").mkdir()
            shutil.copy(td_path / src_ref, bdir / "sub/rms_norm.json")
            for bad_ref in (
                ref,
                "targets/bindings/sub/rms_norm.json",
                "targets/bindings/../bindings/rms_norm.json",
                "targets/rms_norm.json",
                "/targets/bindings/rms_norm.json",
                "targets/bindings/.rms_norm.json",
                "targets/bindings/rms_norm.yaml",
            ):
                with self.assertRaises(ValueError) as cm:
                    gen.binding_path(td_path, bad_ref)
                self.assertIn("Invalid binding path", str(cm.exception))
                bad_rows = [dict(r, binding=bad_ref) if r.get("binding") == src_ref else r for r in rows]
                with self.assertRaises(RuntimeError) as cm:
                    gen.render_binding_exports(td_path, bad_rows)
                self.assertIn(f"Invalid binding path {bad_ref!r}", str(cm.exception))
            shutil.rmtree(bdir / "sub")

            # disjoint(...) needs at least two buffers.
            with self.assertRaises(ValueError) as cm:
                gen.parse_binding_bool_expr("disjoint(x)")
            self.assertIn("requires at least 2 buffer arguments", str(cm.exception))
            write_doc(
                lambda d: d["bindings"][looped_name]["variants"]["weighted"]["preconditions"].append("disjoint(x)")
            )
            with self.assertRaises(RuntimeError) as cm:
                gen.render_binding_exports(td_path, rows)
            self.assertIn("requires at least 2 buffer arguments", str(cm.exception))

            # An expression the grammar cannot parse fails generation (no raw-text fallback).
            for bad in ("p.eps || 1", "!p.has_weight", "p.H >> 1", ""):
                write_doc(
                    lambda d, bad=bad: d["bindings"][looped_name]["variants"]["weighted"]["scalars"]["eps"].update(
                        {"expr": bad}
                    )
                )
                with self.assertRaises(RuntimeError) as cm:
                    gen.render_binding_exports(td_path, rows)
                self.assertIn("scalars.eps.expr: invalid expression", str(cm.exception))

            # Entries that no homologous row references (never AST-validated) fail generation.
            write_doc(lambda d: d["bindings"].__setitem__("qs_unrouted", d["bindings"][looped_name]))
            with self.assertRaises(RuntimeError) as cm:
                gen.render_binding_exports(td_path, rows)
            self.assertIn("not referenced by any homologous homology-map row", str(cm.exception))

            # A binding whose name gives no Lean identifier is refused; no name reaches code.
            write_doc(lambda d: None)
            for bad_name in ("Upper_case", "rms-norm", "rms.norm", "rms__norm", "_rms", "2rms", "rms_"):
                shutil.copy(td_path / src_ref, bdir / f"{bad_name}.json")
                bad_ref = f"targets/bindings/{bad_name}.json"
                bad_rows = [dict(r, binding=bad_ref) if r.get("binding") == src_ref else r for r in rows]
                with self.assertRaises(RuntimeError) as cm:
                    gen.render_binding_exports(td_path, bad_rows)
                self.assertIn(f"name {bad_name!r} has no Lean module name", str(cm.exception))
            self.assertEqual(gen.lean_module_name("targets/bindings/rms_norm.json"), "RmsNorm")
            self.assertEqual(gen.lean_module_name("targets/bindings/layer_norm2_x.json"), "LayerNorm2X")

    def test_float_bits(self) -> None:
        from decimal import Decimal

        bits = gen.float_bits
        self.assertEqual(bits(Decimal("1.0"), "bfloat16_t"), 0x3F80)
        self.assertEqual(bits(1, "float"), 0x3F800000)
        self.assertEqual(bits(Decimal("-2"), "bfloat16_t"), 0xC000)
        self.assertEqual(bits(Decimal("0.5"), "bfloat16_t"), 0x3F00)
        self.assertEqual(bits(Decimal("0.5"), "float"), 0x3F000000)
        self.assertEqual(bits(Decimal("1.5e1"), "float"), 0x41700000)
        self.assertEqual(bits(Decimal("0"), "bfloat16_t"), 0x0000)
        self.assertEqual(bits(0, "float"), 0x00000000)
        # The sign of zero is kept, from a decimal or from the JSON integer `-0`.
        self.assertEqual(bits(Decimal("-0.0"), "bfloat16_t"), 0x8000)
        self.assertEqual(bits(Decimal("-0.0"), "float"), 0x80000000)
        self.assertEqual(bits(Decimal("-0"), "float"), 0x80000000)
        self.assertEqual(gen._json_int("-0").is_signed(), True)
        self.assertEqual(gen._json_int("-7"), -7)
        # The smallest and largest normals of each format (Decimal(float) is exact).
        self.assertEqual(bits(Decimal(2.0**-126), "bfloat16_t"), 0x0080)
        self.assertEqual(bits(Decimal(2.0**-126), "float"), 0x00800000)
        self.assertEqual(bits(Decimal((2 - 2.0**-7) * 2.0**127), "bfloat16_t"), 0x7F7F)
        self.assertEqual(bits(Decimal((2 - 2.0**-23) * 2.0**127), "float"), 0x7F7FFFFF)
        self.assertEqual(bits(Decimal(-(2 - 2.0**-23) * 2.0**127), "float"), 0xFF7FFFFF)
        self.assertEqual(bits(Decimal(1 + 2.0**-23), "float"), 0x3F800001)
        self.assertEqual(bits(2**127, "float"), 0x7F000000)
        # Refused: not exact in the format (also when a binary64 parse would round to an exact
        # value), subnormal, beyond the range, not finite, not a number, unknown dtype.
        for value, dtype, why in (
            (Decimal("0.1"), "float", "not exactly representable"),
            (Decimal("1.00390625"), "bfloat16_t", "not exactly representable"),
            (Decimal("1.00000000000000000001"), "float", "not exactly representable"),
            (Decimal(2.0**-127), "bfloat16_t", "not a normal number"),
            (Decimal(2.0**128), "float", "not a normal number"),
            # f32 just past each end: above the largest normal (not exact, then out of range),
            # below the smallest (the largest and the smallest subnormal, and below those).
            (Decimal((2 - 2.0**-24) * 2.0**127), "float", "not exactly representable"),
            (Decimal(2.0**128), "bfloat16_t", "not a normal number"),
            (Decimal(2.0**-126 - 2.0**-149), "float", "not a normal number"),
            (Decimal(2.0**-149), "float", "not a normal number"),
            (Decimal(2.0**-150), "float", "not a normal number"),
            (Decimal(1 + 2.0**-24), "float", "not exactly representable"),
            (2**128, "float", "an integer of 129 bits is not a normal number"),
            # An exponent no format can need is refused before any exact arithmetic.
            (Decimal("1e999999999"), "float", "not a normal number"),
            (Decimal("-1e-999999999"), "bfloat16_t", "not a normal number"),
            (Decimal("1e40"), "float", "not a normal number"),
            (Decimal("1e-46"), "float", "not a normal number"),
            (Decimal("Infinity"), "float", "not a finite decimal"),
            (Decimal("NaN"), "float", "not a finite decimal"),
            (1.0, "float", "not a finite decimal"),
            (True, "float", "not a finite decimal"),
            (Decimal("1.0"), "half", "has no exact float encoding"),
        ):
            with self.assertRaises(ValueError) as cm:
                bits(value, dtype)
            self.assertIn(why, str(cm.exception), (value, dtype))
        self.assertEqual(bits(Decimal("1.0078125"), "bfloat16_t"), 0x3F81)

    def test_lean_string_hostile(self) -> None:
        """The one escaper gives one Lean literal that decodes to its input (decode_lean_literal,
        a restatement of Lean's own decoder, is the oracle)."""
        for s in HOSTILE_STRINGS:
            lit = gen.lean_string(s)
            value, end = decode_lean_literal(lit, 0)
            self.assertEqual((value, end), (s, len(lit)), s)
        self.assertEqual(gen.lean_string('a"b\\c\n\u202e'), '"a\\"b\\\\c\\u000A\\u202E"')
        # No Lean escape exists for these: refused, never emitted raw.
        for s in UNESCAPABLE_STRINGS:
            with self.assertRaises(ValueError):
                gen.lean_string(s)
        for not_str in (None, 1, b"bytes"):
            with self.assertRaises(ValueError):
                gen.lean_string(not_str)

    def test_lean_export_every_string_field_hostile(self) -> None:
        """Every string field the renderer writes holds a hostile value; each comes back from the
        module as exactly one literal (decode_lean_literal), and the code around the literals is
        the same as for plain values."""
        evil = 'x"\n-/ /- --\\\x00\u202e end Bindings.RmsNorm'

        def export_with(h) -> dict:
            """An export (the shape build_binding_export returns) with `h(field)` in every string
            field, one field per place the renderer emits a string."""
            return {
                "schema": h("schema"),
                "source": h("source"),
                "source_sha256": h("source_sha256"),
                "family": h("family"),
                "bindings": {
                    h("entry_key"): {
                        "qs_kernel": h("qs_kernel"),
                        "mlx_kernel": h("mlx_kernel"),
                        "mlx_host_name": h("mlx_host_name"),
                        "domain": {"cmp": ">=", "l": {"ident": ["p", h("domain_ident")]}, "r": {"num": 1}},
                        "launch_grid": {
                            "threadgroup_dims": h("threadgroup_dims"),
                            "lsize_expr": {"ident": [h("lsize_ident")]},
                            "tgid_bound": {"cmp": "<", "l": {"ident": [h("tgid_ident")]}, "r": {"num": 1}},
                        },
                        "builtins": [
                            {"role": h("role"), "qs_param": h("builtin_qs_param"), "mlx_param": h("builtin_mlx_param")},
                            {"role": h("role_qs_only"), "qs_param": h("builtin_qs_only"), "mlx_param": None},
                        ],
                        "variants": {
                            h("variant"): {
                                "buffers": {
                                    h("buffer_qs"): {"qs_param": h("buffer_qs_param"), "row_slice": {"ident": [h("row_slice_ident")]}},
                                    h("buffer_const"): {
                                        "const_buffer": {"dtype": "bfloat16_t", "len": 1, "bits": 0x8000},
                                        "qs_unused_param": h("qs_unused_param"),
                                    },
                                },
                                "scalars": {h("scalar"): {"ident": [h("scalar_ident")]}},
                                "preconditions": [{"disjoint": [h("disjoint_a"), h("disjoint_b")]}],
                            }
                        },
                    }
                },
            }

        fields = [
            "schema", "source", "source_sha256", "family", "entry_key", "qs_kernel", "mlx_kernel",
            "mlx_host_name", "domain_ident", "threadgroup_dims", "lsize_ident", "tgid_ident", "role",
            "builtin_qs_param", "builtin_mlx_param", "role_qs_only", "builtin_qs_only", "variant",
            "buffer_qs", "buffer_qs_param", "row_slice_ident", "buffer_const", "qs_unused_param",
            "scalar", "scalar_ident", "disjoint_a", "disjoint_b",
        ]
        # `p.<field>` joins its path with `.`.
        joined = {"domain_ident": "p."}
        for case in [evil, *HOSTILE_STRINGS]:
            hostile = export_with(lambda f, case=case: f"{f}:{case}")
            plain = export_with(lambda f: f)
            text = gen.render_lean_export("targets/bindings/rms_norm.json", hostile)
            literals, code = scan_lean_module(text)
            self.assertEqual(
                sorted(literals), sorted(joined.get(f, "") + f"{f}:{case}" for f in fields), repr(case)
            )
            # Nothing outside the literals depends on their values.
            self.assertEqual(code, scan_lean_module(gen.render_lean_export("targets/bindings/rms_norm.json", plain))[1])
            self.assertTrue(all(c == "\n" or 0x20 <= ord(c) < 0x7F for c in text), repr(case))
        # A value no Lean literal can hold is refused, in any field.
        for f in fields:
            with self.assertRaises(ValueError, msg=f):
                gen.render_lean_export(
                    "targets/bindings/rms_norm.json",
                    export_with(lambda g, f=f: f"{g}:emoji \U0001F600" if g == f else g),
                )

    def test_binding_export_cli_exit_codes(self) -> None:
        """Run generate.py as a process on a copied package and check its exit codes."""
        import shutil
        import tempfile

        qs_dir = REPO_ROOT / "packages/quickproof/quicksilver"
        src_ref = "targets/bindings/rms_norm.json"
        ref = "targets/bindings/rms_norm.lean"

        with tempfile.TemporaryDirectory() as td:
            pkg = pathlib.Path(td) / "pkg"
            outside = pathlib.Path(td) / "outside"
            (pkg / "homology").mkdir(parents=True)
            (pkg / "targets/bindings").mkdir(parents=True)
            outside.mkdir()
            shutil.copy(qs_dir / "homology/generate.py", pkg / "homology/generate.py")
            shutil.copy(qs_dir / src_ref, pkg / src_ref)
            shutil.copy(qs_dir / ref, pkg / ref)
            binding_bytes = (pkg / src_ref).read_bytes()
            fresh_bytes = (pkg / ref).read_bytes()
            export = pkg / ref

            def run(*extra: str) -> subprocess.CompletedProcess:
                return subprocess.run(
                    [sys.executable, str(pkg / "homology/generate.py"), "--binding-exports-only",
                     "--map", str(MAP_PATH), *extra],
                    capture_output=True,
                    text=True,
                )

            res = run()
            self.assertEqual(res.returncode, 0, res.stderr)
            self.assertIn("up to date", res.stdout)

            export.write_bytes(fresh_bytes.replace(b".num 4096", b".num 4097", 1))
            res = run()
            self.assertEqual(res.returncode, 1)
            self.assertIn(f"STALE: committed binding Lean export(s) differ from a fresh parse: {ref}", res.stderr)

            export.unlink()
            res = run()
            self.assertEqual(res.returncode, 1)
            self.assertIn(f"{ref} (missing)", res.stderr)

            res = run("--write-binding-exports")
            self.assertEqual(res.returncode, 0, res.stderr)
            self.assertFalse(export.is_symlink())
            self.assertEqual(export.read_bytes(), fresh_bytes)
            self.assertEqual(run().returncode, 0)

            # A symlinked export is never written through, in either mode.
            export.unlink()
            export.symlink_to("rms_norm.json")
            for extra in ((), ("--write-binding-exports",)):
                res = run(*extra)
                self.assertEqual(res.returncode, 1)
                self.assertIn(f"REFUSED: refusing binding export path(s) that are not regular files: {ref} is a symlink", res.stderr)
                self.assertEqual((pkg / src_ref).read_bytes(), binding_bytes)
                self.assertTrue(export.is_symlink())

            # A dangling symlink pointing outside the package writes nothing there.
            export.unlink()
            target = outside / "escaped.json"
            export.symlink_to(target)
            res = run("--write-binding-exports")
            self.assertEqual(res.returncode, 1)
            self.assertIn(f"{ref} is a symlink", res.stderr)
            self.assertFalse(target.exists())
            self.assertEqual(list(outside.iterdir()), [])
            self.assertEqual(sorted(p.name for p in (pkg / "targets/bindings").iterdir()), ["rms_norm.json", "rms_norm.lean"])

            # Flags that only the full generate path uses are refused, not ignored.
            res = run("--output", str(pkg / "x.tsv"))
            self.assertEqual(res.returncode, 2)
            self.assertIn("--output not used with --binding-exports-only", res.stderr)
            self.assertFalse((pkg / "x.tsv").exists())
            res = subprocess.run(
                [sys.executable, str(pkg / "homology/generate.py"), "--write-binding-exports",
                 "--map", str(MAP_PATH), "--output", str(pkg / "x.tsv")],
                capture_output=True,
                text=True,
            )
            self.assertEqual(res.returncode, 2)
            self.assertIn("--write-binding-exports requires --binding-exports-only", res.stderr)

            # A missing bindings folder fails with a message, not a traceback.
            shutil.rmtree(pkg / "targets/bindings")
            res = run()
            self.assertEqual(res.returncode, 1)
            self.assertIn("ERROR: Binding export failed", res.stderr)
            self.assertIn(f"Missing binding file {src_ref!r}", res.stderr)
            self.assertNotIn("Traceback", res.stderr)

    def test_binding_export_refusal_precedes_any_write(self) -> None:
        import contextlib
        import io
        import tempfile

        qs_dir = REPO_ROOT / "packages/quickproof/quicksilver"
        src_ref = "targets/bindings/rms_norm.json"
        looped_name = "qs_rms_norm_mlx_bf16[path=looped]"
        doc = json.loads((qs_dir / src_ref).read_text(encoding="utf-8"))
        rows = []
        for r in gen.load_homology_map(MAP_PATH):
            if r.get("binding") == src_ref:
                part = "a" if r["qs_kernel"] == looped_name else "b"
                r = dict(r, binding=f"targets/bindings/{part}.json")
            rows.append(r)

        def snapshot(root: pathlib.Path) -> dict[str, object]:
            out: dict[str, object] = {}
            for dirpath, dirnames, filenames in os.walk(root):
                for name in dirnames + filenames:
                    p = pathlib.Path(dirpath) / name
                    key = p.relative_to(root).as_posix()
                    if p.is_symlink():
                        out[key] = ("link", os.readlink(p))
                    elif p.is_file():
                        out[key] = ("file", p.read_bytes())
                    else:
                        out[key] = ("dir",)
            return out

        with tempfile.TemporaryDirectory() as td:
            pkg = pathlib.Path(td)
            bdir = pkg / "targets/bindings"
            (bdir / "sub").mkdir(parents=True)
            for part, entries in (
                ("a", {looped_name: doc["bindings"][looped_name]}),
                ("b", {k: v for k, v in doc["bindings"].items() if k != looped_name}),
            ):
                (bdir / f"{part}.json").write_text(json.dumps(dict(doc, bindings=entries)), encoding="utf-8")
            (bdir / "a.lean").symlink_to("a.json")
            (bdir / "b.lean").write_text("stale\n", encoding="utf-8")
            (bdir / "sub/old.lean").write_text("{}\n", encoding="utf-8")
            before = snapshot(pkg)

            with self.assertRaises(gen.BindingExportRefused) as cm:
                gen.sync_binding_exports(pkg, rows, write=True)
            self.assertIn("targets/bindings/a.lean is a symlink", str(cm.exception))
            err = io.StringIO()
            with contextlib.redirect_stderr(err):
                self.assertEqual(gen.sync_binding_exports_cli(pkg, rows, True), 1)
            self.assertIn("REFUSED:", err.getvalue())
            after = snapshot(pkg)
            self.assertEqual(after, before)
            self.assertEqual((bdir / "b.lean").read_text(encoding="utf-8"), "stale\n")
            self.assertTrue((bdir / "sub/old.lean").is_file())
            self.assertEqual([p for p in after if p.endswith(".tmp")], [])

            (bdir / "a.lean").unlink()
            self.assertEqual(
                gen.sync_binding_exports(pkg, rows, write=True),
                [
                    "targets/bindings/a.lean (missing)",
                    "targets/bindings/b.lean",
                    "targets/bindings/sub/old.lean (orphan: no homology-map row references its source)",
                ],
            )
            self.assertFalse((bdir / "sub/old.lean").exists())
            self.assertEqual(gen.sync_binding_exports(pkg, rows, write=False), [])

    def _package_and_outside(self, td: str) -> tuple[pathlib.Path, pathlib.Path, list[dict[str, str]]]:
        """A package copy holding the real binding and its fresh export, plus a folder outside it."""
        import shutil

        qs_dir = REPO_ROOT / "packages/quickproof/quicksilver"
        pkg = pathlib.Path(td) / "pkg"
        outside = pathlib.Path(td) / "outside"
        (pkg / "targets/bindings").mkdir(parents=True)
        outside.mkdir()
        for name in ("rms_norm.json", "rms_norm.lean"):
            shutil.copy(qs_dir / "targets/bindings" / name, pkg / "targets/bindings" / name)
        return pkg, outside, gen.load_homology_map(MAP_PATH)

    def test_orphan_scan_skips_symlinked_folder_and_only_unlinks_symlinked_orphan(self) -> None:
        """A symlinked folder is never descended into: it is not listed and files behind it stay.

        A symlink whose own name is `*.lean` is an orphan; write mode removes the link
        only, never its target.
        """
        import tempfile

        with tempfile.TemporaryDirectory() as td:
            pkg, outside, rows = self._package_and_outside(td)
            bdir = pkg / "targets/bindings"
            behind = outside / "old.lean"
            behind.write_bytes(b"{}\n")
            (bdir / "ext").symlink_to(outside, target_is_directory=True)

            self.assertEqual(gen.sync_binding_exports(pkg, rows, write=False), [])
            self.assertEqual(gen.sync_binding_exports(pkg, rows, write=True), [])
            self.assertTrue((bdir / "ext").is_symlink())
            self.assertEqual(behind.read_bytes(), b"{}\n")
            self.assertEqual(sorted(p.name for p in outside.iterdir()), ["old.lean"])

            (bdir / "ext.lean").symlink_to(outside, target_is_directory=True)
            orphan_msg = "targets/bindings/ext.lean (orphan: no homology-map row references its source)"
            self.assertEqual(gen.sync_binding_exports(pkg, rows, write=False), [orphan_msg])
            self.assertEqual(gen.sync_binding_exports(pkg, rows, write=True), [orphan_msg])
            self.assertFalse(os.path.lexists(bdir / "ext.lean"))
            self.assertEqual(behind.read_bytes(), b"{}\n")
            self.assertEqual(sorted(p.name for p in outside.iterdir()), ["old.lean"])

    def test_orphan_directory_named_like_an_export_is_refused(self) -> None:
        import contextlib
        import io
        import tempfile

        with tempfile.TemporaryDirectory() as td:
            pkg, _, rows = self._package_and_outside(td)
            odd = pkg / "targets/bindings/x.lean"
            odd.mkdir()
            for write in (False, True):
                with self.assertRaises(gen.BindingExportRefused) as cm:
                    gen.sync_binding_exports(pkg, rows, write=write)
                self.assertIn("targets/bindings/x.lean is not a regular file", str(cm.exception))
                err = io.StringIO()
                with contextlib.redirect_stderr(err):
                    self.assertEqual(gen.sync_binding_exports_cli(pkg, rows, write), 1)
                self.assertIn("REFUSED:", err.getvalue())
                self.assertTrue(odd.is_dir())

    def test_binding_file_symlinked_outside_the_package_is_refused(self) -> None:
        import tempfile

        with tempfile.TemporaryDirectory() as td:
            pkg, outside, rows = self._package_and_outside(td)
            src = pkg / "targets/bindings/rms_norm.json"
            escaped = outside / "rms_norm.json"
            escaped.write_bytes(src.read_bytes())
            src.unlink()
            src.symlink_to(escaped)
            with self.assertRaises(ValueError) as cm:
                gen.binding_path(pkg, "targets/bindings/rms_norm.json")
            self.assertIn("Binding path escapes package root", str(cm.exception))
            with self.assertRaises(RuntimeError) as cm:
                gen.render_binding_exports(pkg, rows)
            self.assertIn("Binding path escapes package root: 'targets/bindings/rms_norm.json'", str(cm.exception))
            self.assertEqual(escaped.read_bytes(), (REPO_ROOT / "packages/quickproof/quicksilver" / "targets/bindings/rms_norm.json").read_bytes())

    def test_check_sh_runs_the_single_export_check(self) -> None:
        import inspect

        qs_dir = REPO_ROOT / "packages/quickproof/quicksilver"
        text = (qs_dir / "homology/check.sh").read_text(encoding="utf-8")
        steps = [line.strip() for line in text.splitlines() if line.strip().startswith('python3 "$DIR/generate.py"')]
        self.assertEqual(len(steps), 2, steps)
        self.assertIn("--binding-exports-only", steps[0])
        self.assertNotIn("--write-binding-exports", text)
        self.assertNotIn("|| true", text)
        self.assertIn("set -euo pipefail", text)
        main_src = inspect.getsource(gen.main)
        self.assertEqual(main_src.count("sync_binding_exports"), 1)
        exports_only_branch = main_src.split("if args.binding_exports_only:", 1)[1].split("\n    if ", 1)[0]
        self.assertIn("return sync_binding_exports_cli(", exports_only_branch)

    def test_vl_d_fail_closed_gates(self) -> None:
        qs_dir = REPO_ROOT / "packages/quickproof/quicksilver"
        env = {k: v for k, v in os.environ.items() if k != "MLX_SRC"}

        res = subprocess.run(
            ["bash", str(qs_dir / "homology/check.sh")],
            env=env,
            capture_output=True,
            text=True,
        )
        self.assertNotEqual(res.returncode, 0)
        self.assertIn("INCOMPLETE:", res.stderr)

        self.assertFalse((qs_dir / "QuicksilverProofs/GeneratedHomology/RmsNorm.lean").exists())
        self.assertFalse((qs_dir / "homology/rms-norm-contract.lean").exists())
        self.assertFalse((REPO_ROOT / "docs/METAL-HOMOLOGY.tsv").exists())


if __name__ == "__main__":
    unittest.main()
