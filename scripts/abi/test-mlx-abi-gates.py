#!/usr/bin/env python3
"""Regression tests for C08/C13 (check-mlx-abi.sh, MLX-COVERAGE.tsv) and C16 withdrawal."""

from __future__ import annotations

import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import unittest

REPO_ROOT = Path(__file__).resolve().parents[2]
CHECK_MLX_ABI = REPO_ROOT / "scripts" / "check-mlx-abi.sh"
RUN_TEST = REPO_ROOT / "scripts" / "ci" / "run-test"
CHECK_COVERAGE = REPO_ROOT / "scripts" / "abi" / "check-coverage-tsv.py"
PARITY_PY = REPO_ROOT / "scripts" / "abi" / "parity.py"
COVERAGE_TSV = REPO_ROOT / "docs" / "MLX-COVERAGE.tsv"
CASES_DIR = REPO_ROOT / "scripts" / "abi" / "cases"


class MlxAbiGatesTests(unittest.TestCase):
    def test_c08_status_reports_not_run_when_metal_tests_disabled(self) -> None:
        env = os.environ.copy()
        env.pop("QS_GATE_RECEIPT_FILE", None)
        env["QS_METAL_TESTS"] = "0"
        res = subprocess.run(
            [str(RUN_TEST), str(CHECK_MLX_ABI), "--print-status"],
            cwd=REPO_ROOT,
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(res.returncode, 0, res.stderr + res.stdout)
        self.assertIn("export inventory and static test map ONLY", res.stdout)
        self.assertIn("stock-MLX device parity, and math-order NOT run", res.stdout)

    def test_c08_status_reports_device_parity_only_when_metal_tests_enabled(self) -> None:
        env = os.environ.copy()
        env.pop("QS_GATE_RECEIPT_FILE", None)
        env["QS_METAL_TESTS"] = "1"
        res = subprocess.run(
            [str(RUN_TEST), str(CHECK_MLX_ABI), "--print-status"],
            cwd=REPO_ROOT,
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(res.returncode, 0, res.stderr + res.stdout)
        self.assertIn("stock-MLX device parity, and math-order checked", res.stdout)
        self.assertNotIn("NOT run", res.stdout)

    def test_c08_parity_check_states_no_device_parity_run(self) -> None:
        res = subprocess.run(
            [sys.executable, str(PARITY_PY), "--check"],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(res.returncode, 0, res.stderr + res.stdout)
        self.assertIn("no device parity run", res.stdout)

    def test_c13_coverage_tsv_matches_in_memory_inventory(self) -> None:
        res = subprocess.run(
            [sys.executable, str(CHECK_COVERAGE)],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(res.returncode, 0, res.stderr + res.stdout)
        self.assertIn("export-only=", res.stdout)

    def test_c13_false_device_claim_on_export_only_row_refused(self) -> None:
        with tempfile.TemporaryDirectory(prefix="test-c13.") as td:
            mutated = Path(td) / "MLX-COVERAGE.tsv"
            lines = COVERAGE_TSV.read_text(encoding="utf-8").splitlines()
            replaced = False
            for i in range(1, len(lines)):
                cols = lines[i].split("\t")
                if cols[3] == "native" and cols[7] == "export-only":
                    cols[7] = "device"
                    lines[i] = "\t".join(cols)
                    replaced = True
                    break
            self.assertTrue(replaced, "expected at least one export-only native row")
            mutated.write_text("\n".join(lines) + "\n", encoding="utf-8")
            res = subprocess.run(
                [sys.executable, str(CHECK_COVERAGE), "--coverage", str(mutated)],
                cwd=REPO_ROOT,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertNotEqual(res.returncode, 0)
            self.assertIn("parity_kind drift", res.stderr)

    def test_c13_device_row_downgraded_to_export_only_refused(self) -> None:
        with tempfile.TemporaryDirectory(prefix="test-c13-down.") as td:
            mutated = Path(td) / "MLX-COVERAGE.tsv"
            lines = COVERAGE_TSV.read_text(encoding="utf-8").splitlines()
            replaced = False
            for i in range(1, len(lines)):
                cols = lines[i].split("\t")
                if cols[3] == "native" and cols[7] == "device":
                    cols[7] = "export-only"
                    lines[i] = "\t".join(cols)
                    replaced = True
                    break
            self.assertTrue(replaced, "expected at least one device native row")
            mutated.write_text("\n".join(lines) + "\n", encoding="utf-8")
            res = subprocess.run(
                [sys.executable, str(CHECK_COVERAGE), "--coverage", str(mutated)],
                cwd=REPO_ROOT,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertNotEqual(res.returncode, 0)
            self.assertIn("parity_kind drift", res.stderr)

    def test_c13_export_losing_parity_case_refused(self) -> None:
        # Red-first proof that deleting an export's parity case fails the coverage gate
        # even without a committed METAL-TESTS.tsv file.
        target = "mlx_block_masked_mm"
        with tempfile.TemporaryDirectory(prefix="test-c13-lost.") as td:
            mutated_cases = Path(td) / "cases.tsv"
            case_files = sorted(CASES_DIR.glob("*.tsv"))
            self.assertTrue(case_files, f"expected .tsv files under {CASES_DIR}")
            header = case_files[0].read_text(encoding="utf-8").splitlines()[0]
            all_rows = [
                line
                for p in case_files
                for line in p.read_text(encoding="utf-8").splitlines()[1:]
            ]
            kept = [header] + [
                line for line in all_rows if target not in line.split("\t")[1].split("+")
            ]
            self.assertLess(len(kept) - 1, len(all_rows), f"expected at least one parity row for {target}")
            mutated_cases.write_text("\n".join(kept) + "\n", encoding="utf-8")
            res = subprocess.run(
                [sys.executable, str(CHECK_COVERAGE), "--cases", str(mutated_cases)],
                cwd=REPO_ROOT,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertNotEqual(res.returncode, 0)
            self.assertIn("parity_kind drift", res.stderr)
            self.assertIn(target, res.stderr)

    def test_parity_print_and_derived_test_map_deleted(self) -> None:
        self.assertFalse((REPO_ROOT / "docs" / "METAL-TESTS.tsv").exists())
        res_print = subprocess.run(
            [sys.executable, str(PARITY_PY), "--print"],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(res_print.returncode, 0, res_print.stderr + res_print.stdout)
        out_lines = res_print.stdout.splitlines()
        self.assertGreater(len(out_lines), 250)
        self.assertEqual(out_lines[0], "symbol\ttest_sources\tparity_cases")
        self.assertTrue(any(l.startswith("mlx_abs\t") for l in out_lines[1:]))

        res_write = subprocess.run(
            [sys.executable, str(PARITY_PY), "--write"],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertNotEqual(res_write.returncode, 0)

    def test_c16_unattested_check_qwen4_script_removed(self) -> None:
        self.assertFalse((REPO_ROOT / "scripts" / "abi" / "check-qwen4.py").exists())

    def test_930_ci_mlx_parity_runs_gen_api_and_unexported_checks(self) -> None:
        ci_text = (REPO_ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
        m_step = re.search(
            r"(?ms)^      - name: MLX parity against stock MLX 0\.33\.0[^\n]*\n(.*?)(?=^      - name:|\n  [a-zA-Z0-9_-]+:|\Z)",
            ci_text,
        )
        self.assertIsNotNone(m_step, "MLX parity step missing from .github/workflows/ci.yml")
        assert m_step is not None
        step_body = m_step.group(1)
        lines = [line.strip() for line in step_body.splitlines()]
        run_idx = next((i for i, l in enumerate(lines) if l == "run: |"), -1)
        self.assertGreaterEqual(run_idx, 0, "MLX parity step must use a block run: |")
        cmd_lines = lines[run_idx + 1 :]
        oracle_idx = next(
            (i for i, l in enumerate(cmd_lines) if l == 'bash scripts/abi/oracle.sh "$RUNNER_TEMP/mlx-c" "$RUNNER_TEMP/oracle"'),
            -1,
        )
        parity_idx = next(
            (
                i for i, l in enumerate(cmd_lines)
                if l in (
                    'python3 scripts/abi/parity.py "$RUNNER_TEMP/mlx-c" "$RUNNER_TEMP/oracle" "$RUNNER_TEMP/qs-jit/lib"',
                    'python3 scripts/abi/parity.py "${parity_args[@]+"${parity_args[@]}"}" "$RUNNER_TEMP/mlx-c" "$RUNNER_TEMP/oracle" "$RUNNER_TEMP/qs-jit/lib"',
                )
            ),
            -1,
        )
        gen_api_idx = next(
            (i for i, l in enumerate(cmd_lines) if l == 'python3 -I bindings/mlx/tools/gen_api.py "$RUNNER_TEMP/oracle" --check'),
            -1,
        )
        unexp_idx = next(
            (i for i, l in enumerate(cmd_lines) if l == "python3 -I bindings/mlx/tools/unexported.py --check"),
            -1,
        )
        self.assertGreaterEqual(oracle_idx, 0, "oracle.sh missing from MLX parity step")
        self.assertGreater(parity_idx, oracle_idx, "parity.py must follow oracle.sh")
        self.assertGreater(gen_api_idx, oracle_idx, "gen_api.py --check must run after oracle.sh")
        self.assertLess(gen_api_idx, parity_idx, "gen_api.py --check must run before parity.py")
        self.assertGreater(unexp_idx, oracle_idx, "unexported.py --check must run after oracle.sh")
        self.assertLess(unexp_idx, parity_idx, "unexported.py --check must run before parity.py")

    def test_930_unexported_check_passes_from_clean_checkout(self) -> None:
        res = subprocess.run(
            [sys.executable, "-I", str(REPO_ROOT / "bindings" / "mlx" / "tools" / "unexported.py"), "--check"],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(res.returncode, 0, res.stderr + res.stdout)
        self.assertIn("up to date", res.stdout)

    def test_930_unexported_check_refuses_drifted_tsv(self) -> None:
        with tempfile.TemporaryDirectory(prefix="test-930-unexp.") as td:
            root = Path(td)
            shutil.copytree(REPO_ROOT / "bindings" / "mlx", root / "bindings" / "mlx")
            exp_dst = root / "packages" / "quickmlx" / "src" / "exports.zig"
            exp_dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(REPO_ROOT / "packages" / "quickmlx" / "src" / "exports.zig", exp_dst)
            tsv = root / "bindings" / "mlx" / "unexported.tsv"
            tsv.write_text(tsv.read_text(encoding="utf-8") + "mlx_fake_drift\tfake\n", encoding="utf-8")
            res = subprocess.run(
                [sys.executable, "-I", str(root / "bindings" / "mlx" / "tools" / "unexported.py"), "--check"],
                cwd=root,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertNotEqual(res.returncode, 0)
            self.assertIn("is out of date", res.stderr)

    def test_112_unexported_detects_direct_dlsym(self) -> None:
        res_imp = subprocess.run(
            [sys.executable, "-I", str(REPO_ROOT / "bindings" / "mlx" / "tools" / "unexported.py"), "--print-imports"],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(res_imp.returncode, 0, res_imp.stderr + res_imp.stdout)
        imports = set(res_imp.stdout.splitlines())
        self.assertIn("mlx_set_error_handler", imports)
        self.assertGreater(len(imports), 400)

        with tempfile.TemporaryDirectory(prefix="test-112-dlsym.") as td:
            root = Path(td)
            shutil.copytree(REPO_ROOT / "bindings" / "mlx", root / "bindings" / "mlx")
            exp_dst = root / "packages" / "quickmlx" / "src" / "exports.zig"
            exp_dst.parent.mkdir(parents=True, exist_ok=True)
            exp_text = (REPO_ROOT / "packages" / "quickmlx" / "src" / "exports.zig").read_text(encoding="utf-8")
            mutated = exp_text.replace('    "mlx_set_error_handler",\n', "")
            self.assertNotEqual(exp_text, mutated)
            exp_dst.write_text(mutated, encoding="utf-8")
            res = subprocess.run(
                [sys.executable, "-I", str(root / "bindings" / "mlx" / "tools" / "unexported.py"), "--check"],
                cwd=root,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertNotEqual(res.returncode, 0)
            self.assertIn("is out of date", res.stderr)

            exp_dst.write_text(exp_text, encoding="utf-8")
            bridge = root / "bindings" / "mlx" / "src" / "bridge.cpp"
            bridge.write_text(bridge.read_text(encoding="utf-8") + '\n// dlsym(h, "mlx_fake_direct_dlsym")\n', encoding="utf-8")
            res2 = subprocess.run(
                [sys.executable, "-I", str(root / "bindings" / "mlx" / "tools" / "unexported.py"), "--check"],
                cwd=root,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertNotEqual(res2.returncode, 0)
            self.assertIn("is out of date", res2.stderr)

    def test_112_mlx_c_layout_probe_matches_headers_and_catches_drift(self) -> None:
        zig = shutil.which("zig")
        cc = shutil.which("clang") or "/usr/bin/clang"
        self.assertTrue(zig, "zig not found on PATH")
        self.assertTrue(cc and Path(cc).is_file(), "clang not found")

        zig_res = subprocess.run(
            [
                zig,
                "run",
                "--dep",
                "abi_types",
                f"-Mroot={REPO_ROOT / 'scripts' / 'abi' / 'mlx_layout_probe.zig'}",
                f"-Mabi_types={REPO_ROOT / 'packages' / 'quickmlx' / 'src' / 'abi_types.zig'}",
            ],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(zig_res.returncode, 0, zig_res.stderr + zig_res.stdout)
        zig_lines = zig_res.stdout.splitlines()
        self.assertEqual(len(zig_lines), 29)

        # Verify mlx.zig defines no public mlx_* struct/enum outside abi_types.zig.
        mlx_src = (REPO_ROOT / "packages" / "quickmlx" / "src" / "mlx.zig").read_text(encoding="utf-8")
        rogue = re.findall(r"^\s*pub\s+const\s+(mlx_\w+)\s*=\s*(?:extern\s+struct|enum\s*\()", mlx_src, re.M)
        self.assertEqual(rogue, [])

        # Compile mlx-c-layout.c against a faithful header stub, then mutate an offset and an enum value.
        header_body = """
#pragma once
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
typedef struct { void* ctx; } mlx_array;
typedef struct { void* ctx; } mlx_stream;
typedef struct { void* ctx; } mlx_stream_thread_local;
typedef struct { void* ctx; } mlx_device;
typedef struct { void* ctx; } mlx_device_info;
typedef struct { void* ctx; } mlx_string;
typedef struct { void* ctx; } mlx_vector_array;
typedef struct { void* ctx; } mlx_vector_string;
typedef struct { void* ctx; } mlx_closure;
typedef struct { void* ctx; } mlx_compile_cache;
typedef struct { void* ctx; } mlx_map_string_to_array;
typedef struct { void* ctx; } mlx_map_string_to_string;
typedef struct { void* ctx; void* map_ctx; } mlx_map_string_to_array_iterator;
typedef struct { void* ctx; void* map_ctx; } mlx_map_string_to_string_iterator;
typedef struct { void* ctx; } mlx_fast_metal_kernel;
typedef struct { void* ctx; } mlx_fast_metal_kernel_config;
typedef struct { void* ctx; } mlx_fast_cuda_kernel;
typedef struct { void* ctx; } mlx_fast_cuda_kernel_config;
typedef struct { void* ctx; } mlx_io_gguf;
typedef struct { void* ctx; } mlx_io_reader;
typedef struct { void* ctx; } mlx_io_writer;
typedef struct {
  bool (*is_open)(void*);
  bool (*good)(void*);
  size_t (*tell)(void*);
  int (*seek)(void*, int64_t, int);
  size_t (*read)(void*, char*, size_t);
  size_t (*read_at_offset)(void*, char*, size_t, size_t);
  size_t (*write)(void*, const char*, size_t);
  const char* (*label)(void*);
  void (*free)(void*);
} mlx_io_vtable;
typedef void (*mlx_error_handler_func)(const char*, void*);
typedef enum { MLX_CPU = 0, MLX_GPU = 1 } mlx_device_type;
typedef enum {
  MLX_BOOL = 0, MLX_UINT8 = 1, MLX_UINT16 = 2, MLX_UINT32 = 3, MLX_UINT64 = 4,
  MLX_INT8 = 5, MLX_INT16 = 6, MLX_INT32 = 7, MLX_INT64 = 8,
  MLX_FLOAT16 = 9, MLX_FLOAT32 = 10, MLX_FLOAT64 = 11, MLX_BFLOAT16 = 12, MLX_COMPLEX64 = 13
} mlx_dtype;
typedef enum { MLX_FFT_NORM_BACKWARD = 0, MLX_FFT_NORM_ORTHO = 1, MLX_FFT_NORM_FORWARD = 2 } mlx_fft_norm;
typedef struct { int value; bool has_value; } mlx_optional_int;
typedef struct { float value; bool has_value; } mlx_optional_float;
typedef struct { mlx_dtype value; bool has_value; } mlx_optional_dtype;
"""
        with tempfile.TemporaryDirectory(prefix="test-112-layout.") as td:
            inc = Path(td) / "mlx" / "c"
            inc.mkdir(parents=True)
            hdr = inc / "mlx.h"
            bin_path = Path(td) / "layout"

            hdr.write_text(header_body, encoding="utf-8")
            c_build = subprocess.run(
                [cc, "-std=c11", "-Wall", "-Werror", f"-I{td}", str(REPO_ROOT / "scripts" / "abi" / "mlx-c-layout.c"), "-o", str(bin_path)],
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(c_build.returncode, 0, c_build.stderr)
            c_run = subprocess.run([str(bin_path)], capture_output=True, text=True, check=False)
            self.assertEqual(c_run.returncode, 0, c_run.stderr)
            self.assertEqual(c_run.stdout.splitlines(), zig_lines)

            # Mutate struct field order/offset -> must diverge.
            hdr.write_text(header_body.replace("int value; bool has_value;", "bool has_value; int value;"), encoding="utf-8")
            c_build2 = subprocess.run(
                [cc, "-std=c11", "-Wall", "-Werror", f"-I{td}", str(REPO_ROOT / "scripts" / "abi" / "mlx-c-layout.c"), "-o", str(bin_path)],
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(c_build2.returncode, 0, c_build2.stderr)
            c_run2 = subprocess.run([str(bin_path)], capture_output=True, text=True, check=False)
            self.assertEqual(c_run2.returncode, 0, c_run2.stderr)
            self.assertNotEqual(c_run2.stdout.splitlines(), zig_lines)

            # Mutate enum value -> must diverge.
            hdr.write_text(header_body.replace("MLX_BFLOAT16 = 12", "MLX_BFLOAT16 = 99"), encoding="utf-8")
            c_build3 = subprocess.run(
                [cc, "-std=c11", "-Wall", "-Werror", f"-I{td}", str(REPO_ROOT / "scripts" / "abi" / "mlx-c-layout.c"), "-o", str(bin_path)],
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(c_build3.returncode, 0, c_build3.stderr)
            c_run3 = subprocess.run([str(bin_path)], capture_output=True, text=True, check=False)
            self.assertEqual(c_run3.returncode, 0, c_run3.stderr)
            self.assertNotEqual(c_run3.stdout.splitlines(), zig_lines)


if __name__ == "__main__":
    unittest.main()
