#!/usr/bin/env python3
"""Unit tests for homology/generate.py and fail-closed homology-map gates (L43, L46, L51)."""

from __future__ import annotations

import json
import os
import pathlib
import subprocess
import sys
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import generate as gen  # noqa: E402

REPO_ROOT = pathlib.Path(__file__).resolve().parents[4]
MAP_PATH = REPO_ROOT / "packages/quicklean/quicksilver/targets/homology-map.tsv"
PRELUDES_PATH = REPO_ROOT / "packages/quicklean/quicksilver/targets/mlx-preludes.json"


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
                reason = (r.get("notes") or "").strip()
                self.assertTrue(reason and reason != "-", f"missing reason for non-homologous row {qk}")
            else:
                self.assertIn(r["mlx_file"], preludes, f"missing prelude entry for {r['mlx_file']}")
                self.assertNotEqual(r["mlx_kernel"], "-")

    def test_extract_inline_splitk_accum(self) -> None:
        msl, start_line = gen.extract_inline_splitk_accum(REPO_ROOT / gen.INLINE_SPLITK_ACCUM_FILE)
        text = msl.decode("utf-8")
        self.assertIn("kernel void qs_mlx_gemm_splitk_accum_bf16_f32(", text)
        self.assertGreater(start_line, 1)

    def test_resolve_host_name_from_attr_and_macro(self) -> None:
        src = b'QS_INST("qs_demo_k", impl, 4)\n'
        decl = gen.AstDecl(
            file="demo.metal",
            kind="kernel_instantiation",
            name="impl",
            short_name="impl",
            host_name="",
            template_args=["4"],
            start=0,
            stop=10,
            template_start=0,
            template_stop=10,
            switch_cases=[],
            attrs=[{"kind": "MetalHostNameAttr", "start": 0, "stop": 7, "strings": []}],
        )
        host, s, e = gen.resolve_host_name(decl, src)
        self.assertEqual(host, "qs_demo_k")
        self.assertEqual(src[s:e], b'QS_INST("qs_demo_k", impl, 4)')

    def test_fail_closed_validation(self) -> None:
        qs_kernels = {
            ("src/metal/a.metal", "qs_k"): {
                "span": "1-3",
                "bytes": [b"kernel void qs_k() {}"],
                "switch_cases": ["0", "1"],
                "kind": "kernel",
            }
        }
        qs_helpers: dict[tuple[str, str], dict] = {}
        mlx_decls = {
            ("mlx/a.h", "mlx_k"): {
                "span": "mlx/a.h:1-5",
                "sha256": "a" * 64,
            }
        }
        base_rows = [
            {
                "qs_file": "src/metal/a.metal",
                "qs_kernel": "qs_k[op=0:add]",
                "qs_op": "0",
                "qs_helper": "-",
                "family": "elem_binary",
                "mlx_file": "mlx/a.h",
                "mlx_kernel": "mlx_k",
                "template_instantiation": "mlx_k<float>",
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
                "mlx_kernel": "mlx_k",
                "template_instantiation": "mlx_k<float>",
                "kind": "homologous",
                "notes": "ok",
            },
        ]
        out = gen.build_tsv_rows(base_rows, qs_kernels, qs_helpers, mlx_decls)
        by_k = {r[0]: r for r in out}
        self.assertEqual(by_k["qs_k[op=0:add]"][8], "unverified")
        self.assertEqual(by_k["qs_k[op=0:add]"][9], "-")
        self.assertEqual(by_k["qs_k[op=1:sub]"][8], "unverified")

        for bad_note in ("", "   ", "-"):
            nh_k = {
                ("src/metal/a.metal", "qs_native_only"): {
                    "span": "1-3",
                    "bytes": [b"kernel void qs_native_only() {}"],
                    "switch_cases": [],
                    "kind": "kernel",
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
                gen.build_tsv_rows(nh_rows, nh_k, qs_helpers, mlx_decls)
            self.assertIn("non-homologous row requires a non-empty reason", str(cm.exception))

        with self.assertRaises(RuntimeError) as cm:
            gen.build_tsv_rows(base_rows[:1], qs_kernels, qs_helpers, mlx_decls)
        self.assertIn("Unmapped switch cases", str(cm.exception))

        extra_k = dict(qs_kernels)
        extra_k[("src/metal/a.metal", "qs_unmapped")] = {
            "span": "4-5",
            "bytes": [b"kernel void qs_unmapped() {}"],
            "switch_cases": [],
            "kind": "kernel",
        }
        with self.assertRaises(RuntimeError) as cm:
            gen.build_tsv_rows(base_rows, extra_k, qs_helpers, mlx_decls)
        self.assertIn("Unmapped Quicksilver Metal kernel", str(cm.exception))

    def test_vl_d_fail_closed_gates(self) -> None:
        qs_dir = REPO_ROOT / "packages/quicklean/quicksilver"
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
