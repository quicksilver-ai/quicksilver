#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Fail-closed CI path planner (#1229 Step 3, #1427).

Single planner for `ci-plan`:
1. `docs_only` / `run_builds`:
   Default: every CI part runs (`run_builds=true`, `docs_only=false`).
   Exception (`docs_only=true`, `run_builds=false`): ONLY on `pull_request` when the
   diff is non-empty and EVERY changed path (both old and new names for renames/deletes):
     - is NOT under `packages/`,
     - is a `.md` file or an image under `docs/` (`.png/.jpg/.jpeg/.gif/.svg/.webp`),
     - is NOT named in any other tracked file (base OR head tree) by full path,
       basename, or parent directory strictly below `docs/`.
2. `parity_scope` / `parity_exports` / `parity_rows` and `gpu_test_scope` / `gpu_test_filters`:
   - Non-PR events (`push`, `merge_group`, `workflow_dispatch`, etc.): ALWAYS `full`.
   - `pull_request` (non-docs-only): maps every changed path (and diff hunks of shared
     hub files when `--base` and `--head` SHAs are provided) to operation families,
     explicit `mlx_*` exports, explicit `parity-cases.tsv` row IDs, and GPU test name filters
     such as `packages.<package>.test.gpu.<area>.test.`.
   - Fail-closed: any unknown path, any unmapped kernel file, any changed kernel whose
     family has no mapped parity rows, any edit to core runtime/encoder/ABI/harness/CI
     plumbing, or any hub-file hunk outside a recognized op declaration falls back to `full`.
3. `linux_set` and the `run_linux_*` flags: how much of the Linux set a pull request runs (`linux_set_for`).
"""

from __future__ import annotations

import argparse
import fnmatch
import json
import os
import pathlib
import re
import subprocess
import sys
import urllib.error
import urllib.request

SHA40_RE = re.compile(r"^[0-9a-f]{40}$")
REPO_RE = re.compile(r"^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$")
IMAGE_EXTS = frozenset({".png", ".jpg", ".jpeg", ".gif", ".svg", ".webp"})
GENERIC_DOC_BASENAMES = frozenset({"README.md", "SKILL.md", "NOTICE"})
SMOKE_GPU_FILTER = "packages.quickgroup-ops.test.gpu.device_nax.test."
MAX_EXPLICIT_PARITY_ROWS = 200

# ---- Operation families: single owner of exports and GPU test filters per family. ----
FAMILIES: dict[str, dict[str, tuple[str, ...]]] = {
    "sdpa": {
        "exports": (
            "mlx_fast_scaled_dot_product_attention",
        ),
        "gpu_filters": (
            "packages.quickgroup-ops.test.gpu.sdpa.test.",
            "packages.quickmlx.test.gpu.sdpa.test.",
            "packages.quickgroup-nax.test.gpu.nax.test.",
            "packages.quickgroup-ops.test.gpu.ops_mlx_parity.test.",
        ),
    },
    "matmul": {
        "exports": (
            "mlx_matmul",
            "mlx_addmm",
            "mlx_gather_mm",
            "mlx_segmented_mm",
            "mlx_block_masked_mm",
            "mlx_outer",
        ),
        "gpu_filters": (
            "packages.quickgroup-ops.test.gpu.matmul.test.",
            "packages.quickgroup-nax.test.gpu.nax.test.",
            "packages.quickgroup-ops.test.gpu.ops_matmul_mlx_parity.test.",
            "packages.quickgroup-ops.test.gpu.ops_mlx_parity.test.",
        ),
    },
    "quant": {
        "exports": (
            "mlx_quantize",
            "mlx_dequantize",
            "mlx_quantized_matmul",
            "mlx_gather_qmm",
            "mlx_qqmm",
            "mlx_gather_qqmm",
            "mlx_to_fp8",
        ),
        "gpu_filters": (
            "packages.quickmlx.test.gpu.mxfp.test.",
            "packages.quickmlx.test.gpu.nax_mxfp_codecs_parity.test.",
            "packages.quickmlx.test.gpu.codec_edge_red.test.",
            "packages.quickgroup-formats.test.gpu.formats.test.",
            "packages.quickgroup-nax.test.gpu.nax.test.",
            "packages.quickgroup-ops.test.gpu.matmul.test.",
            "packages.quickmlx.test.gpu.mlx_compat.test.",
        ),
    },
    "norm": {
        "exports": (
            "mlx_fast_rms_norm",
            "mlx_fast_layer_norm",
            "mlx_softmax",
            "mlx_softmax_axis",
            "mlx_softmax_axes",
            "mlx_logsumexp",
            "mlx_logsumexp_axis",
            "mlx_logsumexp_axes",
        ),
        "gpu_filters": (
            "packages.quickgroup-ops.test.gpu.norm_reduce.test.",
            "packages.quickgroup-nax.test.gpu.nax.test.",
            "packages.quickgroup-ops.test.gpu.ops_mlx_parity.test.",
            "packages.quickgroup-ops.test.gpu.sdpa.test.",
            "packages.quickmlx.test.gpu.sdpa.test.",
        ),
    },
    "reduce": {
        "exports": (
            "mlx_sum",
            "mlx_sum_axis",
            "mlx_sum_axes",
            "mlx_prod",
            "mlx_prod_axis",
            "mlx_prod_axes",
            "mlx_mean",
            "mlx_mean_axis",
            "mlx_mean_axes",
            "mlx_max",
            "mlx_max_axis",
            "mlx_max_axes",
            "mlx_min",
            "mlx_min_axis",
            "mlx_min_axes",
            "mlx_all",
            "mlx_all_axis",
            "mlx_all_axes",
            "mlx_any",
            "mlx_any_axis",
            "mlx_any_axes",
            "mlx_var",
            "mlx_var_axis",
            "mlx_var_axes",
            "mlx_std",
            "mlx_std_axis",
            "mlx_std_axes",
            "mlx_argmax",
            "mlx_argmax_axis",
            "mlx_median_axes",
            "mlx_logsumexp",
            "mlx_logsumexp_axis",
            "mlx_logsumexp_axes",
        ),
        "gpu_filters": (
            "packages.quickgroup-ops.test.gpu.norm_reduce.test.",
            "packages.quickgroup-ops.test.gpu.ops_mlx_parity.test.",
            "packages.quickgroup-llm.test.gpu.argmax_partials.test.",
            "packages.quickgroup-llm.test.gpu.llm_ext.test.",
        ),
    },
    "rope": {
        "exports": (
            "mlx_fast_rope",
            "mlx_fast_rope_dynamic",
        ),
        "gpu_filters": (
            "packages.quickgroup-ops.test.gpu.ops_mlx_parity.test.",
            "packages.quickmlx.test.gpu.mlx_compat.test.",
            "packages.quickgroup-llm.test.gpu.llm_ext.test.",
        ),
    },
    "elem_unary_binary": {
        "exports": (
            "mlx_abs",
            "mlx_add",
            "mlx_subtract",
            "mlx_multiply",
            "mlx_divide",
            "mlx_floor_divide",
            "mlx_remainder",
            "mlx_power",
            "mlx_maximum",
            "mlx_minimum",
            "mlx_equal",
            "mlx_not_equal",
            "mlx_less",
            "mlx_less_equal",
            "mlx_greater",
            "mlx_greater_equal",
            "mlx_logical_and",
            "mlx_logical_or",
            "mlx_logical_not",
            "mlx_bitwise_and",
            "mlx_bitwise_or",
            "mlx_bitwise_xor",
            "mlx_bitwise_invert",
            "mlx_left_shift",
            "mlx_right_shift",
            "mlx_negative",
            "mlx_exp",
            "mlx_expm1",
            "mlx_log",
            "mlx_log2",
            "mlx_log1p",
            "mlx_sin",
            "mlx_cos",
            "mlx_tanh",
            "mlx_sqrt",
            "mlx_rsqrt",
            "mlx_square",
            "mlx_sigmoid",
            "mlx_erf",
            "mlx_erfinv",
            "mlx_floor",
            "mlx_ceil",
            "mlx_round",
            "mlx_sign",
            "mlx_isnan",
            "mlx_isfinite",
            "mlx_clip",
            "mlx_where",
            "mlx_stop_gradient",
            "mlx_logaddexp",
            "mlx_array_equal",
        ),
        "gpu_filters": (
            "packages.quickgroup-ops.test.gpu.copy_elem.test.",
            "packages.quickgroup-ops.test.gpu.ops_mlx_parity.test.",
            "packages.quickmlx.test.gpu.codec_edge_red.test.",
        ),
    },
    "movement": {
        "exports": (
            "mlx_copy",
            "mlx_contiguous",
            "mlx_astype",
            "mlx_reshape",
            "mlx_transpose",
            "mlx_transpose_axes",
            "mlx_swapaxes",
            "mlx_moveaxis",
            "mlx_squeeze",
            "mlx_squeeze_axis",
            "mlx_squeeze_axes",
            "mlx_expand_dims",
            "mlx_expand_dims_axes",
            "mlx_broadcast_to",
            "mlx_broadcast_arrays",
            "mlx_as_strided",
            "mlx_flatten",
            "mlx_unflatten",
            "mlx_slice",
            "mlx_slice_dynamic",
            "mlx_slice_update",
            "mlx_slice_update_dynamic",
            "mlx_slice_update_add",
            "mlx_slice_update_max",
            "mlx_slice_update_min",
            "mlx_slice_update_prod",
            "mlx_concatenate_axis",
            "mlx_stack_axis",
            "mlx_split",
            "mlx_split_sections",
            "mlx_pad",
            "mlx_repeat",
            "mlx_repeat_axis",
            "mlx_tile",
            "mlx_roll",
            "mlx_roll_axis",
            "mlx_roll_axes",
            "mlx_tril",
            "mlx_triu",
            "mlx_eye",
            "mlx_arange",
            "mlx_linspace",
            "mlx_full",
            "mlx_ones",
            "mlx_zeros",
            "mlx_ones_like",
            "mlx_zeros_like",
            "mlx_zeros_like_dtype",
            "mlx_ones_like_dtype",
            "mlx_meshgrid",
            "mlx_view",
            "mlx_take",
            "mlx_take_axis",
            "mlx_take_along_axis",
            "mlx_put_along_axis",
            "mlx_scatter_add_axis",
            "mlx_gather",
        ),
        "gpu_filters": (
            "packages.quickgroup-ops.test.gpu.copy_elem.test.",
            "packages.quickmlx.test.gpu.mlx_compat.test.",
        ),
    },
    "index_sort_scan_rand": {
        "exports": (
            "mlx_sort_axis",
            "mlx_argsort_axis",
            "mlx_topk",
            "mlx_topk_axis",
            "mlx_argpartition_axis",
            "mlx_cumsum",
            "mlx_cumsum_axis",
            "mlx_cumprod",
            "mlx_cumprod_axis",
            "mlx_cummax_axis",
            "mlx_random_bits",
            "mlx_random_key",
            "mlx_random_split",
            "mlx_random_split_num",
            "mlx_random_uniform",
            "mlx_random_normal",
            "mlx_random_randint",
            "mlx_random_categorical",
            "mlx_random_categorical_shape",
            "mlx_random_categorical_num_samples",
            "mlx_quantize",
            "mlx_dequantize",
            "mlx_quantized_matmul",
        ),
        "gpu_filters": (
            "packages.quickgroup-ops.test.gpu.copy_elem.test.",
            "packages.quickmlx.test.gpu.mlx_compat.test.",
            "packages.quickgroup-ops.test.gpu.ops_mlx_parity.test.",
        ),
    },
    "llm_conv": {
        "exports": (
            "mlx_conv1d",
            "mlx_fast_rms_norm",
            "mlx_fast_rope",
            "mlx_fast_rope_dynamic",
            "mlx_fast_scaled_dot_product_attention",
            "mlx_softmax_axis",
        ),
        "gpu_filters": (
            "packages.quickgroup-llm.test.gpu.argmax_partials.test.",
            "packages.quickgroup-llm.test.gpu.llm_ext.test.",
            "packages.quickgroup-llm.test.gpu.llm_native.test.",
            "packages.quickgroup-llm.test.gpu.kv_bounds.test.",
            "packages.quickmlx.test.gpu.mlx_compat.test.",
        ),
    },
    "fusion": {
        "exports": (
            "mlx_compile",
        ),
        "gpu_filters": (
            "packages.quickgroup-fusion.test.gpu.fusion.test.",
            "packages.quickgroup-fusion.test.gpu.fusion_x.test.",
            "packages.quickgroup-fusion.test.gpu.standalone.test.",
            "packages.quickgroup-nax-bf16.test.gpu.fusion_nax_bf16.test.",
            "packages.quickgroup-nax-int8.test.gpu.fusion_nax_int8.test.",
            "packages.quickgroup-common.test.gpu.owners.test.",
            "packages.quickgroup-common.test.gpu.smoke.test.",
            "packages.quickgroup-formats.test.gpu.formats.test.",
            "packages.quickgroup-llm.test.gpu.argmax_partials.test.",
            "packages.quickgroup-catalog.test.gpu.kernels.test.",
        ),
    },
    "host_f64_io": {
        "exports": (
            "mlx_load",
            "mlx_load_safetensors",
            "mlx_save_safetensors",
            "mlx_array_tostring",
        ),
        "gpu_filters": (
            "packages.quickmlx.test.gpu.mlx_compat.test.",
        ),
    },
}

# ---- Explicit kernel & op-file mapping. Any kernel file NOT listed here fails closed to `full`. ----
KERNEL_PATH_EXACT: dict[str, tuple[str, ...]] = {
    # The whole-file ports of MLX's kernels (`packages/quickgroup-ops/kernels/qs_mlx_*.metal`) are left out on
    # purpose: one file serves many exports, so a change to it runs the full set.
    # Attention / SDPA
    "packages/quickgroup-ops/kernels/qs_ops_sdpa.qk.hpp": ("sdpa",),
    "packages/mlx_stock_metal/mlx/backend/metal/kernels/sdpa_vector.h": ("sdpa",),
    "packages/mlx_stock_metal/mlx/backend/metal/kernels/steel/attn/kernels/steel_attention_nax.h": ("sdpa",),
    "packages/mlx_stock_metal/mlx/backend/metal/kernels/steel/attn/nax.h": ("sdpa",),
    "packages/mlx_stock_metal/mlx/backend/metal/kernels/steel/attn/params.h": ("sdpa",),
    "packages/mlx_stock_metal/mlx/backend/metal/kernels/steel/attn/transforms.h": ("sdpa",),
    # Matmul / GEMM / GEMV / dot
    "packages/quickgroup-ops/kernels/ops_matmul_core.qkh.hpp": ("matmul",),
    "packages/quickgroup-ops/kernels/qs_ops_matmul_mlx.qk.hpp": ("matmul",),
    "packages/mlx_stock_metal/mlx/backend/metal/kernels/dot.h": ("matmul",),
    "packages/mlx_stock_metal/mlx/backend/metal/kernels/gemv.h": ("matmul",),
    "packages/mlx_stock_metal/mlx/backend/metal/kernels/steel/gemm/gemm.h": ("matmul",),
    "packages/mlx_stock_metal/mlx/backend/metal/kernels/steel/gemm/gemm_nax.h": ("matmul",),
    "packages/mlx_stock_metal/mlx/backend/metal/kernels/steel/gemm/kernels/steel_gemm_fused.h": ("matmul",),
    "packages/mlx_stock_metal/mlx/backend/metal/kernels/steel/gemm/kernels/steel_gemm_fused_nax.h": ("matmul",),
    "packages/mlx_stock_metal/mlx/backend/metal/kernels/steel/gemm/kernels/steel_gemm_splitk.h": ("matmul",),
    "packages/mlx_stock_metal/mlx/backend/metal/kernels/steel/gemm/kernels/steel_gemm_splitk_nax.h": ("matmul",),
    "packages/mlx_stock_metal/mlx/backend/metal/kernels/steel/gemm/kernels/steel_gemm_thin_nax.h": ("matmul",),
    "packages/mlx_stock_metal/mlx/backend/metal/kernels/steel/gemm/loader.h": ("matmul",),
    "packages/mlx_stock_metal/mlx/backend/metal/kernels/steel/gemm/mma.h": ("matmul",),
    "packages/mlx_stock_metal/mlx/backend/metal/kernels/steel/gemm/nax.h": ("matmul",),
    "packages/mlx_stock_metal/mlx/backend/metal/kernels/steel/gemm/params.h": ("matmul",),
    "packages/mlx_stock_metal/mlx/backend/metal/kernels/steel/gemm/transforms.h": ("matmul",),
    # Quant / QMM / QMV / Gather-QMM / MXFP
    "packages/quickgroup-nax/kernels/nax_ops_core.qkh.hpp": ("matmul", "quant", "sdpa", "norm"),
    "packages/quickgroup-formats/kernels/qs_formats_quant.qk.hpp": ("quant",),
    "packages/mlx_stock_metal/mlx/backend/metal/kernels/fp4.h": ("quant",),
    "packages/mlx_stock_metal/mlx/backend/metal/kernels/fp8.h": ("quant",),
    "packages/mlx_stock_metal/mlx/backend/metal/kernels/fp_quantized.h": ("quant",),
    "packages/mlx_stock_metal/mlx/backend/metal/kernels/fp_quantized_nax.h": ("quant",),
    "packages/mlx_stock_metal/mlx/backend/metal/kernels/quantized.h": ("quant",),
    "packages/mlx_stock_metal/mlx/backend/metal/kernels/quantized_nax.h": ("quant",),
    "packages/mlx_stock_metal/mlx/backend/metal/kernels/quantized_utils.h": ("quant",),
    # Norm / Softmax
    "packages/quickgroup-ops/kernels/ops_norm_reduce_core.qkh.hpp": ("norm", "reduce", "rope"),
    "packages/mlx_stock_metal/mlx/backend/metal/kernels/layer_norm.metal": ("norm",),
    "packages/mlx_stock_metal/mlx/backend/metal/kernels/rms_norm.metal": ("norm",),
    "packages/mlx_stock_metal/mlx/backend/metal/kernels/softmax.h": ("norm",),
    "packages/mlx_stock_metal/mlx/backend/metal/kernels/softmax.metal": ("norm",),
    # Reduce / ArgReduce
    "packages/quickgroup-llm/kernels/qs_llm_argmax_partials.qk.hpp": ("reduce", "llm_conv"),
    "packages/mlx_stock_metal/mlx/backend/metal/kernels/arg_reduce.metal": ("reduce",),
    "packages/mlx_stock_metal/mlx/backend/metal/kernels/atomic.h": ("reduce",),
    "packages/mlx_stock_metal/mlx/backend/metal/kernels/reduce.h": ("reduce",),
    "packages/mlx_stock_metal/mlx/backend/metal/kernels/reduce_utils.h": ("reduce",),
    "packages/mlx_stock_metal/mlx/backend/metal/kernels/reduction/ops.h": ("reduce",),
    "packages/mlx_stock_metal/mlx/backend/metal/kernels/reduction/reduce_all.h": ("reduce",),
    "packages/mlx_stock_metal/mlx/backend/metal/kernels/reduction/reduce_col.h": ("reduce",),
    "packages/mlx_stock_metal/mlx/backend/metal/kernels/reduction/reduce_init.h": ("reduce",),
    "packages/mlx_stock_metal/mlx/backend/metal/kernels/reduction/reduce_row.h": ("reduce",),
    # RoPE
    "packages/quickgroup-common/include/qs_rope_math.h": ("rope",),
    "packages/mlx_stock_metal/mlx/backend/metal/kernels/rope.metal": ("rope",),
    # Unary / Binary
    "packages/mlx_stock_metal/mlx/backend/metal/kernels/binary.h": ("elem_unary_binary",),
    "packages/mlx_stock_metal/mlx/backend/metal/kernels/binary_ops.h": ("elem_unary_binary",),
    "packages/mlx_stock_metal/mlx/backend/metal/kernels/erf.h": ("elem_unary_binary",),
    "packages/mlx_stock_metal/mlx/backend/metal/kernels/expm1f.h": ("elem_unary_binary",),
    "packages/mlx_stock_metal/mlx/backend/metal/kernels/unary.h": ("elem_unary_binary",),
    "packages/mlx_stock_metal/mlx/backend/metal/kernels/unary_ops.h": ("elem_unary_binary",),
    # Movement / Layout
    "packages/quickgroup-ops/kernels/qs_ops_copy.qk.hpp": ("movement",),
    "packages/quickgroup-ops/kernels/qs_ops_layout.qk.hpp": ("movement",),
    # Index / Sort / Scan / Random / Quant
    "packages/quickgroup-elem/kernels/elem_gather_mm_core.qkh.hpp": ("index_sort_scan_rand", "quant"),
    # LLM / Conv1d / Transcendental
    "packages/quickgroup-llm/kernels/llm_core.qkh.hpp": ("llm_conv",),
    "packages/quickgroup-llm/kernels/llm_transcendental_core.qkh.hpp": ("llm_conv", "elem_unary_binary"),
}

# Family-prefix rules for generated/stock-ported `qs_mlx_*.metal` wrappers (#1369/#1427).
# Only patterns matching live repo files are listed; any unmapped kernel file fails closed to `full`.
KERNEL_PATH_GLOBS: tuple[tuple[str, tuple[str, ...]], ...] = (
    # Attention / SDPA
    ("packages/quickgroup-nax/kernels/qs_mlx_nax_sdpa*.metal", ("sdpa",)),
    ("packages/quickgroup-ops/kernels/qs_mlx_sdpa*.metal", ("sdpa",)),
    ("packages/quickgroup-ops/kernels/qs_mlx_steel_attention*.metal", ("sdpa",)),
    # Quant / QMM / QMV / Gather-QMM / MXFP
    ("packages/quickgroup-gather/kernels/qs_mlx_quantized_*.metal", ("quant",)),
    ("packages/quickgroup-nax/kernels/qs_mlx_nax_qmm*.metal", ("quant",)),
    ("packages/quickgroup-ops/kernels/qs_mlx_dequantize*.metal", ("quant",)),
    ("packages/quickgroup-ops/kernels/qs_mlx_fp_dequantize*.metal", ("quant",)),
    # Norm / Softmax
    ("packages/quickgroup-ops/kernels/qs_mlx_layer_norm*.metal", ("norm",)),
    ("packages/quickgroup-ops/kernels/qs_mlx_rms_norm*.metal", ("norm",)),
    ("packages/quickgroup-ops/kernels/qs_mlx_softmax*.metal", ("norm",)),
    # RoPE
    ("packages/quickgroup-ops/kernels/qs_mlx_rope*.metal", ("rope",)),
    # Compiled elementwise
    ("packages/quickgroup-elem/kernels/qs_mlx_compiled*.metal", ("elem_unary_binary", "fusion")),
    ("packages/quickgroup-elem/kernels/qs_erfinv.h", ("elem_unary_binary",)),
)

# Fusion / NAX-composable kernel globs (explicitly mapped to `fusion` family).
FUSION_KERNEL_GLOBS: tuple[str, ...] = (
    "packages/quickgroup-fusion/kernels/*.qkh.hpp",
    "packages/quickgroup-fusion/kernels/*.qk.hpp",
    "packages/quickgroup-nax/kernels/*.qkh.hpp",
    "packages/quickgroup-nax-bf16/kernels/*.qkh.hpp",
    "packages/quickgroup-nax-int8/kernels/*.qkh.hpp",
    "packages/quickgroup-ops/kernels/*.qkh.hpp",
)

# Op-specific Zig & GPU test files.
OP_ZIG_EXACT: dict[str, tuple[str, ...]] = {
    "packages/quickgroup-ops-host/src/mlx_nax_sdpa.zig": ("sdpa",),
    "packages/quickgroup-ops-host/src/mlx_sdpa_stock.zig": ("sdpa",),
    "packages/quickgroup-ops-host/src/mlx_nax_gemm.zig": ("matmul",),
    "packages/quickgroup-ops-host/src/mlx_nax_qmm.zig": ("quant",),
    "packages/quickgroup-nax-bf16-host/src/dispatch.zig": ("fusion",),
    "packages/quickgroup-nax-int8-host/src/dispatch.zig": ("fusion",),
    "packages/quickmlx/src/mlx_mxfp.zig": ("quant",),
    "packages/quickmlx/test/quant_admit_rows.zig": ("quant",),
    "packages/qs_test_support/src/rms_reference.zig": ("norm",),
    "packages/quickmlx/src/host_f64_ops.zig": ("host_f64_io",),
    "packages/quickmlx/src/host_f64_ops.tsv": ("host_f64_io",),
    "packages/quickmlx/src/array_format.zig": ("host_f64_io",),
    "packages/quickweights/src/weights.zig": ("host_f64_io",),
    "packages/quickllm/src/llm.zig": ("llm_conv",),
    "packages/qs_test_support/src/llm_ref.zig": ("llm_conv",),
    "packages/quickllm/src/llm_preflight.zig": ("llm_conv",),
    "packages/quickllm/src/llm_fusion.zig": ("fusion",),
    "packages/quickgroup-catalog/src/fusion_gen_main.zig": ("fusion",),
}

# GPU test files -> direct GPU filter (no extra parity exports beyond smoke).
GPU_TEST_FILE_MAP: dict[str, str] = {
    "packages/quickmlx/test/gpu/codec_edge_red.zig": "packages.quickmlx.test.gpu.codec_edge_red.test.",
    "packages/quickgroup-ops/test/gpu/device_nax.zig": "packages.quickgroup-ops.test.gpu.device_nax.test.",
    "packages/quickgroup-common/test/gpu/owners.zig": "packages.quickgroup-common.test.gpu.owners.test.",
    "packages/quickgroup-common/test/gpu/smoke.zig": "packages.quickgroup-common.test.gpu.smoke.test.",
    "packages/quickgroup-elem/test/gpu/gather_mm.zig": "packages.quickgroup-elem.test.gpu.gather_mm.test.",
    "packages/quickgroup-formats/test/gpu/formats.zig": "packages.quickgroup-formats.test.gpu.formats.test.",
    "packages/quickgroup-fusion/test/gpu/fusion.zig": "packages.quickgroup-fusion.test.gpu.fusion.test.",
    "packages/quickgroup-fusion/test/gpu/fusion_x.zig": "packages.quickgroup-fusion.test.gpu.fusion_x.test.",
    "packages/quickgroup-fusion/test/gpu/standalone.zig": "packages.quickgroup-fusion.test.gpu.standalone.test.",
    "packages/quickgroup-llm/test/gpu/argmax_partials.zig": "packages.quickgroup-llm.test.gpu.argmax_partials.test.",
    "packages/quickgroup-llm/test/gpu/kv_bounds.zig": "packages.quickgroup-llm.test.gpu.kv_bounds.test.",
    "packages/quickgroup-llm/test/gpu/llm_ext.zig": "packages.quickgroup-llm.test.gpu.llm_ext.test.",
    "packages/quickgroup-llm/test/gpu/llm_native.zig": "packages.quickgroup-llm.test.gpu.llm_native.test.",
    "packages/quickgroup-nax/test/gpu/nax.zig": "packages.quickgroup-nax.test.gpu.nax.test.",
    "packages/quickgroup-nax-bf16/test/gpu/fusion_nax_bf16.zig": "packages.quickgroup-nax-bf16.test.gpu.fusion_nax_bf16.test.",
    "packages/quickgroup-nax-int8/test/gpu/fusion_nax_int8.zig": "packages.quickgroup-nax-int8.test.gpu.fusion_nax_int8.test.",
    "packages/quickgroup-ops/test/gpu/copy_elem.zig": "packages.quickgroup-ops.test.gpu.copy_elem.test.",
    "packages/quickgroup-ops/test/gpu/matmul.zig": "packages.quickgroup-ops.test.gpu.matmul.test.",
    "packages/quickgroup-ops/test/gpu/norm_reduce.zig": "packages.quickgroup-ops.test.gpu.norm_reduce.test.",
    "packages/quickgroup-ops/test/gpu/ops_matmul_mlx_parity.zig": "packages.quickgroup-ops.test.gpu.ops_matmul_mlx_parity.test.",
    "packages/quickgroup-ops/test/gpu/ops_mlx_parity.zig": "packages.quickgroup-ops.test.gpu.ops_mlx_parity.test.",
    "packages/quickgroup-ops/test/gpu/sdpa.zig": "packages.quickgroup-ops.test.gpu.sdpa.test.",
    "packages/quickmlx/test/gpu/fusion_mlx.zig":"packages.quickmlx.test.gpu.fusion_mlx.test.",
    "packages/quickgroup-catalog/test/gpu/kernels.zig": "packages.quickgroup-catalog.test.gpu.kernels.test.",
    "packages/quickmlx/test/gpu/mlx_compat.zig": "packages.quickmlx.test.gpu.mlx_compat.test.",
    "packages/quickmlx/test/gpu/mxfp.zig": "packages.quickmlx.test.gpu.mxfp.test.",
    "packages/quickmlx/test/gpu/nax_mxfp_codecs_parity.zig": "packages.quickmlx.test.gpu.nax_mxfp_codecs_parity.test.",
    "packages/quicksilver-core/gpu_tests/residency.zig": "packages.quicksilver-core.gpu_tests.residency.test.",
    "packages/quickllm/test/gpu/runtime.zig": "packages.quickllm.test.gpu.runtime.test.",
    "packages/quickmlx/test/gpu/device_info.zig": "packages.quickmlx.test.gpu.device_info.test.",
    "packages/quickmlx/test/gpu/kernels.zig": "packages.quickmlx.test.gpu.kernels.test.",
    "packages/quickmlx/test/gpu/residency.zig": "packages.quickmlx.test.gpu.residency.test.",
    "packages/quickmlx/test/gpu/runtime.zig": "packages.quickmlx.test.gpu.runtime.test.",
    "packages/quickmlx/test/gpu/sdpa.zig": "packages.quickmlx.test.gpu.sdpa.test.",
}

# Group registration/scaffold files: inherit families from sibling kernel changes in the same group,
# or default to that group's families if edited alone. The keys are the names in the folder packages/quickgroup-<name>.
GROUP_SCAFFOLD_DEFAULTS: dict[str, tuple[str, ...]] = {
    "elem": ("elem_unary_binary", "reduce", "movement", "index_sort_scan_rand", "sdpa", "norm"),
    "formats": ("quant",),
    "fusion": ("fusion",),
    "gather": ("quant",),
    "llm": ("llm_conv", "reduce"),
    "nax": ("matmul", "quant", "sdpa", "norm"),
    "nax-bf16": ("fusion",),
    "nax-int8": ("fusion",),
    "ops": ("sdpa", "matmul", "quant", "norm", "reduce", "rope", "movement"),
}
# The host code in packages/quickgroup-*-host is no scaffold: tests of several families dispatch it, so a change runs the
# full set. Its files that belong to one family are in OP_ZIG_EXACT, and ops.zig is a hub file.
GROUP_SCAFFOLD_RE = re.compile(
    r"^packages/quickgroup-(elem|formats|fusion|gather|llm|nax|nax-bf16|nax-int8|ops)/"
    r"(backends\.tsv|root\.zig|msl\.zig|quickpack\.yaml|NOTICE|src/.*\.zig|test/.*\.zig)$"
)
GROUP_OF_PATH_RE = re.compile(r"^packages/quickgroup-([^/]+)/")

# Non-GPU packages, docs, bindings, CPU-only tests, and metadata manifests (smoke-only when changed).
NON_GPU_GLOBS: tuple[str, ...] = (
    "docs/**",
    "*.md",
    "**/*.md",
    "bindings/**",
    "packages/quickpack/**",
    "packages/quickserve/**",
    "packages/quickbatch/**",
    "packages/quickdraft/**",
    "packages/quickengine/**",
    "packages/quicktok/**",
    "packages/quickstream/**",
    "packages/quickquant/**",
    "packages/quickweights/**",
    "packages/quickkv/**",
    "packages/quickgroup-*-host/NOTICE",
    "packages/quickgroup-*-host/quickpack.yaml",
    "packages/quickllm/quickpack.yaml",
    "packages/quickllm/src/op_contract_tests.zig",
    "packages/quickllm/src/residency_hold_tests.zig",
    "packages/quickllm/src/tests.zig",
    "packages/quickmlx/NOTICE",
    "packages/quickmlx/quickpack.yaml",
    "packages/backends/quickcuda/**",
    "packages/backends/quickrdna4/**",
    "packages/backends/quickhip/**",
    "packages/mlx_stock_metal/**/*.sha256",
    "packages/mlx_stock_metal/NOTICE",
    "packages/mlx_stock_metal/quickpack.yaml",
    "packages/mlx_stock_metal/root.zig",
    "scripts/test-qpk-*",
    "scripts/check-qpk-*",
    "scripts/test-adapters.sh",
    "scripts/test-qsrv-*",
    "scripts/abi/callscan.py",
    "scripts/abi/test-callscan.py",
    "scripts/abi/opdiff.py",
    "scripts/abi/test-opdiff.py",
    "scripts/abi/sweep.py",
    "scripts/abi/sweep-selection.c",
    "scripts/abi/sweep-selection.tsv",
    "scripts/abi/test-sweep.py",
    "scripts/check-sweep-selection.sh",
    "scripts/abi/check-model.py",
    "scripts/abi/test-check-model.py",
    "packages/quicksilver-core/op_contract_tests.zig",
    "packages/quicksilver-core/tests.zig",
    "tests/abi_facts_tests.zig",
    "packages/quicksilver-core/residency_hold_tests.zig",
    "packages/quickmlx/test/env_load_order_test.zig",
    "packages/quickmlx/test/ext_cabi_tests.zig",
    "packages/quickmlx/test/op_contract_tests.zig",
    "packages/quickmlx/test/residency_hold_tests.zig",
    "packages/quickmlx/test/slice_a_epoch_tests.zig",
    "packages/quickmlx/test/tests.zig",
)

HUB_FILES = frozenset({
    "scripts/abi/parity-cases.tsv",
    "scripts/abi/parity-known-red.tsv",
    "scripts/abi/parity-host-dependent.tsv",
    "scripts/abi/parity.c",
    "scripts/abi/parity.py",
    "packages/quickgroup-ops-host/src/ops.zig",
    "packages/quickmlx/src/mlx.zig",
    "packages/quickmlx/src/stock_route.zig",
    "packages/quickmlx/src/exports.zig",
    "packages/quickgroup-catalog/src/metal_units.zig",
    "build.zig",
})

# Symbol-name classifier for diff hunks in packages/quickgroup-ops-host/src/ops.zig, packages/quickmlx/src/mlx.zig, packages/quickmlx/src/stock_route.zig.
# Ordered specifically; any shared/infrastructure declaration not matching fails closed to `full`.
ZIG_SYMBOL_RULES: tuple[tuple[re.Pattern[str], tuple[str, ...]], ...] = (
    (re.compile(r"(?:sdpa|attn|attention|scaled_dot_product)", re.I), ("sdpa",)),
    (re.compile(r"(?:qmm|qmv|qqmm|quantize|dequantize|mxfp|nvfp|fp8|gather_qmm|gatherqmm|gatherrhs|tablehasgather|quantkernel|quantmode)", re.I), ("quant",)),
    (re.compile(r"(?:gemm|gemv|matmul|addmm|splitk|steelaccum|segmented_mm|block_masked_mm|gather_mm|^mlx_outer$|dot_product|bf16dot|f16dot|f32dot|mlx_dot)", re.I), ("matmul",)),
    (re.compile(r"(?:norm_reduce|normreduce)", re.I), ("norm", "reduce")),
    (re.compile(r"(?:rms_norm|rmsnorm|layer_norm|layernorm|softmax|stocknorm|normparam)", re.I), ("norm",)),
    (re.compile(r"(?:reduce|argmax|argmin|logsumexp|median|^mlx_(?:sum|prod|mean|max|min|var|std|all|any)(?:_axis|_axes)?$|(?:^|_)(?:sum|prod|mean|var|std|all|any)_ax)", re.I), ("reduce",)),
    (re.compile(r"(?:^|_)rope|fast_rope|rope_", re.I), ("rope",)),
    (re.compile(r"(?:conv1d|gated_delta|gdn_?step|gdn_)", re.I), ("llm_conv",)),
    (re.compile(r"(?:^mlx_(?:abs|add|subtract|multiply|divide|floor_divide|remainder|power|maximum|minimum|equal|not_equal|less|less_equal|greater|greater_equal|logical_|bitwise_|left_shift|right_shift|negative|exp|expm1|log|log2|log1p|sin|cos|tanh|sqrt|rsqrt|square|sigmoid|erf|erfinv|floor|ceil|round|sign|isnan|isfinite|clip|where|stop_gradient|logaddexp|array_equal)$|stock_binary|binaryop|unaryop|elem_unary|elem_binary)", re.I), ("elem_unary_binary",)),
    (re.compile(r"(?:^mlx_(?:copy|contiguous|astype|reshape|transpose|swapaxes|moveaxis|squeeze|expand_dims|broadcast_|as_strided|flatten|unflatten|slice|concatenate|stack|split|pad|repeat|tile|roll|tril|triu|eye|arange|linspace|full|ones|zeros|meshgrid|view|take|put_along|scatter_add|gather)|slice_update|tilevec|qstile)", re.I), ("movement",)),
    (re.compile(r"(?:^mlx_(?:sort|argsort|topk|argpartition|cum|random)|threefry|cumsum|cumprod|cummax|cumaxis|cum_axis|argpartition)", re.I), ("index_sort_scan_rand",)),
    (re.compile(r"(?:f64_|host_f64|safetensors|load_npy|tostring)", re.I), ("host_f64_io",)),
)


def is_kernel_file(rel_path: str) -> bool:
    if rel_path.endswith((".metal", ".qk.hpp", ".qkh.hpp")):
        return True
    if rel_path.startswith("packages/mlx_stock_metal/mlx/"):
        return True
    if rel_path.startswith("packages/quickgroup-") and "/kernels/" in rel_path:
        return True
    return False


def _match_segments(pat_parts: list[str], path_parts: list[str]) -> bool:
    memo: dict[tuple[int, int], bool] = {}

    def dp(pi: int, si: int) -> bool:
        key = (pi, si)
        if key in memo:
            return memo[key]
        if pi == len(pat_parts):
            res = si == len(path_parts)
        elif pat_parts[pi] == "**":
            res = dp(pi + 1, si) or (si < len(path_parts) and dp(pi, si + 1))
        elif si < len(path_parts) and fnmatch.fnmatchcase(path_parts[si], pat_parts[pi]):
            res = dp(pi + 1, si + 1)
        else:
            res = False
        memo[key] = res
        return res

    return dp(0, 0)


def match_any_glob(rel_path: str, globs: tuple[str, ...]) -> bool:
    parts = [p for p in rel_path.split("/") if p]
    for g in globs:
        if _match_segments([p for p in g.split("/") if p], parts):
            return True
    return False


def is_candidate_doc(rel_path: str) -> bool:
    if not rel_path or rel_path.startswith("/") or ".." in rel_path.split("/"):
        return False
    if "/" not in rel_path:
        return rel_path.endswith(".md")
    if rel_path.startswith("docs/"):
        return rel_path.endswith(".md") or pathlib.PurePosixPath(rel_path).suffix in IMAGE_EXTS
    return False


def needles_for_path(rel_path: str) -> list[str]:
    p = pathlib.PurePosixPath(rel_path)
    out = [rel_path]
    if p.name not in GENERIC_DOC_BASENAMES:
        out.append(p.name)
    parts = p.parts
    if len(parts) >= 3 and parts[0] == "docs":
        for i in range(2, len(parts)):
            out.append("/".join(parts[:i]))
    return list(dict.fromkeys(n for n in out if n))


def is_referenced_in_tree(repo: pathlib.Path, tree: str, needles: list[str], exclude: set[str]) -> bool:
    cmd = ["git", "-C", str(repo), "grep", "-l", "-F"]
    for n in needles:
        cmd.extend(["-e", n])
    cmd.extend([
        tree,
        "--",
        ".",
        ":(exclude,glob)*.md",
        ":(exclude,glob)**/*.md",
        ":(exclude,glob)docs/**",
    ])
    for ex in sorted(exclude):
        cmd.append(f":(exclude,literal){ex}")
    proc = subprocess.run(cmd, capture_output=True, check=False)
    if proc.returncode == 0:
        return True
    if proc.returncode == 1:
        return False
    raise RuntimeError(f"git grep {tree} failed (rc={proc.returncode}): {proc.stderr.decode(errors='replace').strip()}")


def git_changed_files(repo: pathlib.Path, base_sha: str, head_sha: str) -> list[str]:
    if not SHA40_RE.match(base_sha) or not SHA40_RE.match(head_sha):
        raise ValueError(f"invalid 40-char git SHAs: base={base_sha!r} head={head_sha!r}")
    proc = subprocess.run(
        ["git", "-C", str(repo), "diff", "--name-only", "--no-renames", "-z", f"{base_sha}...{head_sha}"],
        capture_output=True,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"git diff failed (rc={proc.returncode}): {proc.stderr.decode(errors='replace').strip()}")
    return [raw.decode("utf-8", errors="surrogateescape") for raw in proc.stdout.split(b"\x00") if raw]


def _git_merge_base(repo: pathlib.Path, base_sha: str, head_sha: str) -> str:
    proc = subprocess.run(
        ["git", "-C", str(repo), "merge-base", base_sha, head_sha],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode == 0 and SHA40_RE.match(proc.stdout.strip()):
        return proc.stdout.strip()
    return base_sha


def _git_show(repo: pathlib.Path, rev: str, rel_path: str) -> str | None:
    proc = subprocess.run(
        ["git", "-C", str(repo), "show", f"{rev}:{rel_path}"],
        capture_output=True,
        check=False,
    )
    if proc.returncode != 0:
        return None
    return proc.stdout.decode("utf-8", errors="replace")


def _git_diff_u0(repo: pathlib.Path, base_sha: str, head_sha: str, rel_path: str) -> str | None:
    proc = subprocess.run(
        ["git", "-C", str(repo), "diff", "-U0", f"{base_sha}...{head_sha}", "--", rel_path],
        capture_output=True,
        check=False,
    )
    if proc.returncode != 0:
        return None
    return proc.stdout.decode("utf-8", errors="replace")


def _parse_hunk_ranges(diff_text: str) -> list[tuple[int, int, int, int, list[str], list[str]]]:
    """Return list of (old_start, old_count, new_start, new_count, del_lines, add_lines)."""
    hunks = []
    cur = None
    hunk_re = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")
    for line in diff_text.splitlines():
        m = hunk_re.match(line)
        if m:
            if cur is not None:
                hunks.append(cur)
            os_ = int(m.group(1))
            oc = int(m.group(2)) if m.group(2) is not None else 1
            ns = int(m.group(3))
            nc = int(m.group(4)) if m.group(4) is not None else 1
            cur = (os_, oc, ns, nc, [], [])
        elif cur is not None:
            if line.startswith("-") and not line.startswith("---"):
                cur[4].append(line[1:])
            elif line.startswith("+") and not line.startswith("+++"):
                cur[5].append(line[1:])
    if cur is not None:
        hunks.append(cur)
    return hunks


def _git_ls_tree(repo: pathlib.Path, rev: str, prefix: str) -> list[str]:
    proc = subprocess.run(
        ["git", "-C", str(repo), "ls-tree", "-r", "--name-only", rev, "--", prefix],
        capture_output=True,
        check=False,
    )
    if proc.returncode != 0:
        return []
    return sorted(ln for ln in proc.stdout.decode("utf-8", errors="replace").splitlines() if ln)


def _is_parity_cases_path(rel_path: str) -> bool:
    return rel_path == "scripts/abi/parity-cases.tsv" or (
        rel_path.startswith("scripts/abi/cases/") and rel_path.endswith(".tsv") and "/" not in rel_path[len("scripts/abi/cases/"):]
    )


def _is_parity_known_red_path(rel_path: str) -> bool:
    return rel_path == "scripts/abi/parity-known-red.tsv" or (
        rel_path.startswith("scripts/abi/known-red/") and rel_path.endswith(".tsv") and "/" not in rel_path[len("scripts/abi/known-red/"):]
    )


def _is_parity_forms_path(rel_path: str) -> bool:
    return (
        rel_path.startswith("scripts/abi/forms/")
        and rel_path.endswith(".c")
        and "/" not in rel_path[len("scripts/abi/forms/"):]
    )


def _load_parity_table_info(repo: pathlib.Path, rev: str | None) -> tuple[dict[str, tuple[list[str], str]], set[str]]:
    """Return ({row_id: (exports, form)}, all_exports_present) from scripts/abi/cases/*.tsv (or legacy parity-cases.tsv)."""
    texts: list[str] = []
    if rev:
        case_paths = [p for p in _git_ls_tree(repo, rev, "scripts/abi/cases") if p.endswith(".tsv")]
        for cp in case_paths:
            t = _git_show(repo, rev, cp)
            if t is not None:
                texts.append(t)
        if not texts:
            t = _git_show(repo, rev, "scripts/abi/parity-cases.tsv")
            if t is not None:
                texts.append(t)
    if not texts:
        cases_dir = repo / "scripts/abi/cases"
        if cases_dir.is_dir():
            for p in sorted(cases_dir.glob("*.tsv")):
                if p.is_file():
                    texts.append(p.read_text(encoding="utf-8", errors="replace"))
        else:
            p = repo / "scripts/abi/parity-cases.tsv"
            if p.is_file():
                texts.append(p.read_text(encoding="utf-8", errors="replace"))
    row_info: dict[str, tuple[list[str], str]] = {}
    all_exps: set[str] = set()
    for text in texts:
        lines = text.splitlines()
        for ln in lines[1:]:
            cols = ln.split("\t")
            if len(cols) >= 3:
                exps = [e for e in cols[1].split("+") if e]
                row_info[cols[0]] = (exps, cols[2])
                all_exps.update(exps)
    return row_info, all_exps


def _load_native_exports(repo: pathlib.Path, rev: str | None) -> set[str]:
    text = _git_show(repo, rev, "packages/quickmlx/src/exports.zig") if rev else None
    if text is None:
        p = repo / "packages/quickmlx/src/exports.zig"
        if not p.is_file():
            return set()
        text = p.read_text(encoding="utf-8", errors="replace")
    return set(re.findall(r'"(mlx_\w+)"', text))


def _export_to_families() -> dict[str, set[str]]:
    rev: dict[str, set[str]] = {}
    for fam, spec in FAMILIES.items():
        for exp in spec["exports"]:
            rev.setdefault(exp, set()).add(fam)
    return rev


EXPORT_TO_FAMILIES = _export_to_families()


def _enclosing_zig_decls(lines: list[str], line_1based: int) -> list[str]:
    """Return [innermost_decl, outer_col0_decl] enclosing line_1based (deduped)."""
    idx = min(max(line_1based - 1, 0), len(lines) - 1) if lines else -1
    inner_re = re.compile(r"^    (?:pub\s+)?(?:inline\s+)?fn\s+([A-Za-z_][A-Za-z0-9_]*)\b")
    outer_re = re.compile(r"^(?:pub\s+)?(?:inline\s+)?(?:fn|const|var)\s+([A-Za-z_][A-Za-z0-9_]*)\b")
    out: list[str] = []
    for i in range(idx, -1, -1):
        ln = lines[i]
        if not out:
            mi = inner_re.match(ln)
            if mi:
                out.append(mi.group(1))
                continue
        mo = outer_re.match(ln)
        if mo:
            if mo.group(1) not in out:
                out.append(mo.group(1))
            break
    return out


def _classify_zig_symbol(name: str) -> tuple[str, ...] | None:
    for pat, fams in ZIG_SYMBOL_RULES:
        if pat.search(name):
            return fams
    return None


def _analyze_zig_hub(
    repo: pathlib.Path,
    rel_path: str,
    base_sha: str,
    head_sha: str,
    known_imports: dict[str, tuple[str, ...]],
    native_exports: set[str],
    all_table_exports: set[str],
) -> tuple[bool, set[str], set[str], set[str], str]:
    """Return (ok, families, direct_exports, direct_gpu_filters, reason) for diff hunks in a Zig hub file."""
    diff_text = _git_diff_u0(repo, base_sha, head_sha, rel_path)
    if diff_text is None:
        return False, set(), set(), set(), f"{rel_path}: diff unavailable"
    hunks = _parse_hunk_ranges(diff_text)
    if not hunks:
        return True, set(), set(), set(), ""
    base_text = _git_show(repo, base_sha, rel_path) or ""
    head_text = _git_show(repo, head_sha, rel_path) or ""
    base_lines = base_text.splitlines()
    head_lines = head_text.splitlines()
    fams: set[str] = set()
    direct_exps: set[str] = set()
    direct_gpu: set[str] = set()
    import_re = re.compile(r'^\s*(?:pub\s+)?const\s+\w+\s*=\s*@import\("([^"]+)"\);')
    for os_, oc, ns, nc, del_lines, add_lines in hunks:
        # Pure comment/blank hunks are harmless.
        non_trivial = [l for l in del_lines + add_lines if l.strip() and not l.strip().startswith("//")]
        if not non_trivial:
            continue
        # Pure mapped @import lines (e.g. `const stock_reduce = @import("stock_reduce.zig");`).
        if all(import_re.match(l) for l in non_trivial):
            all_imp_ok = True
            for l in non_trivial:
                m = import_re.match(l)
                assert m is not None
                imp = m.group(1)
                imp_path = str((pathlib.PurePosixPath(rel_path).parent / imp))
                if imp_path in known_imports:
                    fams.update(known_imports[imp_path])
                else:
                    all_imp_ok = False
                    break
            if all_imp_ok:
                continue
        # Check enclosing declaration of every non-trivial line in both deleted (base) and added (head) hunks.
        checks: list[tuple[list[str], int, int]] = []
        if oc > 0:
            checks.append((base_lines, os_, os_ + oc - 1))
        if nc > 0:
            checks.append((head_lines, ns, ns + nc - 1))
        for src_lines, start_ln, end_ln in checks:
            seen_syms: set[tuple[str, ...]] = set()
            for ln_no in range(start_ln, end_ln + 1):
                if 1 <= ln_no <= len(src_lines):
                    s = src_lines[ln_no - 1].strip()
                    if not s or s.startswith("//"):
                        continue
                syms = _enclosing_zig_decls(src_lines, ln_no)
                if not syms:
                    return False, set(), set(), set(), f"{rel_path}:{ln_no} outside recognized op declaration"
                key = tuple(syms)
                if key in seen_syms:
                    continue
                seen_syms.add(key)
                # Direct native `mlx_*` export: put it straight into parity_exports (fail closed if it has no rows).
                if syms[0] in native_exports:
                    exp_sym = syms[0]
                    if all_table_exports and exp_sym not in all_table_exports:
                        return False, set(), set(), set(), f"{rel_path}:{ln_no} native export '{exp_sym}' has no parity rows (fail-closed)"
                    direct_exps.add(exp_sym)
                    exp_fams = EXPORT_TO_FAMILIES.get(exp_sym, set())
                    if exp_fams:
                        for ef in exp_fams:
                            direct_gpu.update(FAMILIES[ef]["gpu_filters"])
                    else:
                        direct_gpu.add("packages.quickmlx.test.gpu.mlx_compat.test.")
                    continue
                # Internal `mlx_*` helper (e.g. `mlx_linspace_endpoint`, `mlx_fast_gated_delta_update`):
                # fail closed unless a unique native export prefix matches with parity rows or a rule maps it cleanly.
                if syms[0].startswith("mlx_"):
                    prefix_matches = [e for e in native_exports if syms[0].startswith(e + "_")]
                    if prefix_matches:
                        best_exp = max(prefix_matches, key=len)
                        if all_table_exports and best_exp not in all_table_exports:
                            return False, set(), set(), set(), f"{rel_path}:{ln_no} export '{best_exp}' has no parity rows (fail-closed)"
                        direct_exps.add(best_exp)
                        for ef in EXPORT_TO_FAMILIES.get(best_exp, set()):
                            direct_gpu.update(FAMILIES[ef]["gpu_filters"])
                        direct_gpu.add("packages.quickmlx.test.gpu.mlx_compat.test.")
                        continue
                    return False, set(), set(), set(), f"{rel_path}:{ln_no} unmapped mlx helper '{syms[0]}' (fail-closed)"
                mapped = None
                for sym in syms:
                    mapped = _classify_zig_symbol(sym)
                    if mapped is not None:
                        break
                if mapped is None:
                    return False, set(), set(), set(), f"{rel_path}:{ln_no} in shared/unmapped declaration '{syms[0]}'"
                fams.update(mapped)
    return True, fams, direct_exps, direct_gpu, ""


def _analyze_exports_zig(
    repo: pathlib.Path, base_sha: str, head_sha: str
) -> tuple[bool, set[str], set[str], str]:
    diff_text = _git_diff_u0(repo, base_sha, head_sha, "packages/quickmlx/src/exports.zig")
    if diff_text is None:
        return False, set(), set(), "packages/quickmlx/src/exports.zig: diff unavailable"
    exps: set[str] = set()
    fams: set[str] = set()
    sym_line_re = re.compile(r'^\s*(?:\.\{\s*)?"(mlx_\w+)"')
    for _, _, _, _, del_lines, add_lines in _parse_hunk_ranges(diff_text):
        for ln in del_lines + add_lines:
            s = ln.strip()
            if not s or s.startswith("//"):
                continue
            m = sym_line_re.match(s)
            if not m:
                return False, set(), set(), f"packages/quickmlx/src/exports.zig: structural edit {s[:40]!r}"
            sym = m.group(1)
            exps.add(sym)
            fams.update(EXPORT_TO_FAMILIES.get(sym, ()))
    return True, exps, fams, ""


def _find_line_span(lines: list[str], start_pat: re.Pattern[str], end_pat: re.Pattern[str]) -> tuple[int, int] | None:
    start = None
    for i, ln in enumerate(lines, start=1):
        if start is None and start_pat.match(ln):
            start = i
        elif start is not None and end_pat.match(ln):
            return (start, i)
    return None


def _analyze_metal_units(
    repo: pathlib.Path, base_sha: str, head_sha: str
) -> tuple[bool, set[str], str]:
    rel = "packages/quickgroup-catalog/src/metal_units.zig"
    diff_text = _git_diff_u0(repo, base_sha, head_sha, rel)
    if diff_text is None:
        return False, set(), f"{rel}: diff unavailable"
    hunks = _parse_hunk_ranges(diff_text)
    if not hunks:
        return True, set(), ""

    def allowed_spans(text: str) -> list[tuple[int, int]]:
        lines = text.splitlines()
        spans = []
        s1 = _find_line_span(lines, re.compile(r"^pub const UnitId = enum\b"), re.compile(r"^};"))
        s2 = _find_line_span(lines, re.compile(r"^pub const static_units = \[_\]Unit\{"), re.compile(r"^};"))
        if s1:
            spans.append(s1)
        if s2:
            spans.append(s2)
        return spans

    b_spans = allowed_spans(_git_show(repo, base_sha, rel) or "")
    h_spans = allowed_spans(_git_show(repo, head_sha, rel) or "")
    if not b_spans or not h_spans:
        return False, set(), f"{rel}: could not locate UnitId/static_units spans"

    def in_spans(spans: list[tuple[int, int]], start: int, count: int) -> bool:
        if count <= 0:
            return True
        end = start + count - 1
        return any(a <= start and end <= b for a, b in spans)

    for os_, oc, ns, nc, del_lines, add_lines in hunks:
        if not in_spans(b_spans, os_, oc) or not in_spans(h_spans, ns, nc):
            return False, set(), f"{rel}: edit outside UnitId/static_units"
        for ln in del_lines + add_lines:
            if any(k in ln for k in ("compileOptions", "cli_flags", "math_mode", "fast_math")):
                return False, set(), f"{rel}: compiler/math-mode option changed"
    return True, set(), ""


def _analyze_build_zig(repo: pathlib.Path, base_sha: str, head_sha: str, has_mapped_kernel: bool) -> tuple[bool, str]:
    rel = "build.zig"
    if not has_mapped_kernel:
        return False, f"{rel}: edited without mapped kernel changes"
    diff_text = _git_diff_u0(repo, base_sha, head_sha, rel)
    if diff_text is None:
        return False, f"{rel}: diff unavailable"
    hunks = _parse_hunk_ranges(diff_text)
    if not hunks:
        return True, ""

    def qm_span(text: str) -> tuple[int, int] | None:
        return _find_line_span(text.splitlines(), re.compile(r"^fn quicksilverModules\("), re.compile(r"^}"))

    bs = qm_span(_git_show(repo, base_sha, rel) or "")
    hs = qm_span(_git_show(repo, head_sha, rel) or "")
    if not bs or not hs:
        return False, f"{rel}: could not locate quicksilverModules span"
    for os_, oc, ns, nc, _, _ in hunks:
        if oc > 0 and not (bs[0] <= os_ and os_ + oc - 1 <= bs[1]):
            return False, f"{rel}: edit outside quicksilverModules"
        if nc > 0 and not (hs[0] <= ns and ns + nc - 1 <= hs[1]):
            return False, f"{rel}: edit outside quicksilverModules"
    return True, ""


PARITY_CASES_HEADER = "id\texports\tform\tparam\tdtype\tshape\tseeds"


def _analyze_parity_cases(
    repo: pathlib.Path,
    base_sha: str,
    head_sha: str,
    head_rows: dict[str, tuple[list[str], str]],
    rel: str = "scripts/abi/parity-cases.tsv",
) -> tuple[bool, set[str], set[str], str]:
    diff_text = _git_diff_u0(repo, base_sha, head_sha, rel)
    if diff_text is None:
        return False, set(), set(), f"{rel}: diff unavailable"
    exps: set[str] = set()
    rids: set[str] = set()
    for os_, oc, ns, nc, del_lines, add_lines in _parse_hunk_ranges(diff_text):
        new_file = oc == 0 and os_ == 0 and ns == 1 and bool(add_lines) and add_lines[0] == PARITY_CASES_HEADER
        del_file = nc == 0 and ns == 0 and os_ == 1 and bool(del_lines) and del_lines[0] == PARITY_CASES_HEADER
        if ((oc > 0 and os_ == 1) and not del_file) or ((nc > 0 and ns == 1) and not new_file):
            return False, set(), set(), f"{rel}: header changed"
        eff_del = del_lines[1:] if del_file else del_lines
        eff_add = add_lines[1:] if new_file else add_lines
        for ln in eff_del + eff_add:
            if not ln.strip():
                continue
            cols = ln.split("\t")
            if len(cols) < 3:
                return False, set(), set(), f"{rel}: malformed row"
            rid = cols[0]
            if rid in head_rows:
                rids.add(rid)
            exps.update(e for e in cols[1].split("+") if e)
    return True, exps, rids, ""


def _analyze_parity_known_red(
    repo: pathlib.Path,
    base_sha: str,
    head_sha: str,
    head_rows: dict[str, tuple[list[str], str]],
    rel: str = "scripts/abi/parity-known-red.tsv",
) -> tuple[bool, set[str], set[str], str]:
    diff_text = _git_diff_u0(repo, base_sha, head_sha, rel)
    if diff_text is None:
        return False, set(), set(), f"{rel}: diff unavailable"
    exps: set[str] = set()
    rids: set[str] = set()
    for _, _, _, _, del_lines, add_lines in _parse_hunk_ranges(diff_text):
        for ln in del_lines + add_lines:
            s = ln.strip()
            if not s or s.startswith("#") or s.startswith("id\t"):
                continue
            rid = s.split("\t")[0]
            if rid in head_rows:
                rids.add(rid)
                exps.update(head_rows[rid][0])
    return True, exps, rids, ""


def _analyze_parity_host_dep(repo: pathlib.Path, base_sha: str, head_sha: str) -> tuple[bool, set[str], str]:
    rel = "scripts/abi/parity-host-dependent.tsv"
    diff_text = _git_diff_u0(repo, base_sha, head_sha, rel)
    if diff_text is None:
        return False, set(), f"{rel}: diff unavailable"
    filters: set[str] = set()
    for _, _, _, _, del_lines, add_lines in _parse_hunk_ranges(diff_text):
        for ln in del_lines + add_lines:
            s = ln.strip()
            if not s or s.startswith("#") or s.startswith("kind\t"):
                continue
            cols = s.split("\t")
            if len(cols) >= 2 and cols[0] == "gpu_test":
                m = re.match(r"^(gpu_tests\.[a-z0-9_]+\.test\.)", cols[1])
                if m:
                    filters.add(m.group(1))
                else:
                    return False, set(), f"{rel}: unrecognized gpu_test id {cols[1]!r}"
            else:
                return False, set(), f"{rel}: non-gpu_test change"
    return True, filters, ""


def _analyze_parity_c(
    repo: pathlib.Path,
    left_sha: str,
    head_sha: str,
    head_rows: dict[str, tuple[list[str], str]],
    rel: str = "scripts/abi/parity.c",
) -> tuple[bool, set[str], set[str], str]:
    diff_text = _git_diff_u0(repo, left_sha, head_sha, rel)
    if diff_text is None:
        return False, set(), set(), f"{rel}: diff unavailable"
    hunks = _parse_hunk_ranges(diff_text)
    if not hunks:
        return True, set(), set(), ""
    base_lines = (_git_show(repo, left_sha, rel) or "").splitlines()
    head_lines = (_git_show(repo, head_sha, rel) or "").splitlines()
    form_fn_re = re.compile(r"^static void f_(\w+)\(const row \*r\)")
    macro_form_re = re.compile(r"^(?:X?B?|MIXED|EDGE)_FORM\(f_(\w+),")
    form_tag_re = re.compile(r"^// FORM: ([a-z][a-z0-9_]*)\b")
    static_fn_re = re.compile(r"^static\s+[A-Za-z0-9_*\s]+\b([A-Za-z_][A-Za-z0-9_]*)\s*\(")
    static_var_re = re.compile(r"^static\s+(?:const\s+)?(?:struct\s*\{[^}]*\}\s*|[A-Za-z0-9_*\s]+)\b([A-Za-z_][A-Za-z0-9_]*)\s*(?:\[|=|;)")
    any_top_re = re.compile(r"^(?:static\s+|int\s+main\(|#define\s+)")

    def index_defs(lines: list[str]) -> list[tuple[int, str, str]]:
        """Return list of (1-based line, kind ('form'|'helper'|'other'), name)."""
        defs: list[tuple[int, str, str]] = []
        for idx, ln in enumerate(lines, start=1):
            m1 = form_fn_re.match(ln)
            if m1:
                defs.append((idx, "form", m1.group(1)))
                continue
            m2 = macro_form_re.match(ln)
            if m2:
                defs.append((idx, "form", m2.group(1)))
                continue
            if any_top_re.match(ln):
                if ln.startswith("static "):
                    mf = static_fn_re.match(ln)
                    mv = static_var_re.match(ln)
                    nm = mf.group(1) if mf else (mv.group(1) if mv else "")
                    # Forward declaration on one line ending in ';'
                    if nm and ln.rstrip().endswith(";") and "{" not in ln and "=" not in ln:
                        defs.append((idx, "fwd", nm))
                        continue
                    if nm:
                        defs.append((idx, "helper", nm))
                        continue
                defs.append((idx, "other", ln[:40]))
        return defs

    def enclosing_def(defs: list[tuple[int, str, str]], line_1based: int) -> tuple[str, str] | None:
        best = None
        for dln, kind, name in defs:
            if dln <= line_1based:
                best = (kind, name)
            else:
                break
        return best

    def helper_caller_forms(lines: list[str], defs: list[tuple[int, str, str]], helper_name: str) -> set[str] | None:
        """Return the set of f_<form> names that call/reference helper_name, or None if non-form harness code uses it."""
        pat = re.compile(rf"\b{re.escape(helper_name)}\b")
        callers: set[str] = set()
        for idx, ln in enumerate(lines, start=1):
            if not pat.search(ln):
                continue
            enc = enclosing_def(defs, idx)
            if enc is None:
                return None
            kind, name = enc
            if kind == "fwd" and name == helper_name:
                continue
            if kind == "helper" and name == helper_name:
                continue
            if kind == "form":
                callers.add(name)
            elif kind == "helper":
                # Helper called by another helper: resolve one hop, else fail closed.
                sub = helper_caller_forms_1hop(lines, defs, name, helper_name)
                if sub is None:
                    return None
                callers.update(sub)
            else:
                return None
        return callers if callers else None

    def helper_caller_forms_1hop(
        lines: list[str], defs: list[tuple[int, str, str]], mid_name: str, orig_name: str
    ) -> set[str] | None:
        pat = re.compile(rf"\b{re.escape(mid_name)}\b")
        callers: set[str] = set()
        for idx, ln in enumerate(lines, start=1):
            if not pat.search(ln):
                continue
            enc = enclosing_def(defs, idx)
            if enc is None:
                return None
            kind, name = enc
            if kind in ("fwd", "helper") and name in (mid_name, orig_name):
                continue
            if kind == "form":
                callers.add(name)
            else:
                return None
        return callers if callers else None

    b_defs = index_defs(base_lines)
    h_defs = index_defs(head_lines)
    forms: set[str] = set()
    for os_, oc, ns, nc, del_lines, add_lines in hunks:
        for ln in del_lines + add_lines:
            if ln.startswith("// FORM:"):
                mt = form_tag_re.match(ln)
                if not mt:
                    return False, set(), set(), f"{rel}: malformed FORM header {ln[:40]!r}"
                forms.add(mt.group(1))
        if not any(l.strip() and not l.strip().startswith("//") for l in del_lines + add_lines):
            continue
        for src_lines, defs, start_ln, count in ((base_lines, b_defs, os_, oc), (head_lines, h_defs, ns, nc)):
            if count <= 0:
                continue
            seen_encs: set[tuple[str, str]] = set()
            for ln_no in range(start_ln, start_ln + count):
                if 1 <= ln_no <= len(src_lines):
                    s = src_lines[ln_no - 1].strip()
                    if not s or s.startswith("//"):
                        continue
                enc = enclosing_def(defs, ln_no)
                if enc is None:
                    return False, set(), set(), f"{rel}:{ln_no} edits shared harness outside f_<form>"
                if enc in seen_encs:
                    continue
                seen_encs.add(enc)
                kind, name = enc
                if kind == "form":
                    forms.add(name)
                elif kind == "fwd":
                    continue
                elif kind == "helper":
                    cforms = helper_caller_forms(src_lines, defs, name)
                    if not cforms:
                        return False, set(), set(), f"{rel}:{ln_no} edits shared helper '{name}'"
                    forms.update(cforms)
                else:
                    return False, set(), set(), f"{rel}:{ln_no} edits shared harness ({name})"
    exps: set[str] = set()
    rids: set[str] = set()
    for rid, (row_exps, form) in head_rows.items():
        if form in forms:
            rids.add(rid)
            exps.update(row_exps)
    return True, exps, rids, ""


def _analyze_parity_py(
    repo: pathlib.Path,
    base_sha: str,
    head_sha: str,
    head_rows: dict[str, tuple[list[str], str]],
) -> tuple[bool, set[str], set[str], str]:
    rel = "scripts/abi/parity.py"
    diff_text = _git_diff_u0(repo, base_sha, head_sha, rel)
    if diff_text is None:
        return False, set(), set(), f"{rel}: diff unavailable"
    hunks = _parse_hunk_ranges(diff_text)
    if not hunks:
        return True, set(), set(), ""

    def forms_spans(text: str) -> list[tuple[int, int]]:
        lines = text.splitlines()
        spans = []
        s1 = _find_line_span(lines, re.compile(r"^FORMS = \{"), re.compile(r"^\}"))
        if s1:
            spans.append(s1)
        i = 0
        while i < len(lines):
            if lines[i].startswith("FORMS.update("):
                start = i + 1
                j = i
                while j < len(lines) and not lines[j].rstrip().endswith(")"):
                    j += 1
                spans.append((start, j + 1))
                i = j + 1
            else:
                i += 1
        return spans

    b_spans = forms_spans(_git_show(repo, base_sha, rel) or "")
    h_spans = forms_spans(_git_show(repo, head_sha, rel) or "")
    if not b_spans or not h_spans:
        return False, set(), set(), f"{rel}: could not locate FORMS spans"

    def in_spans(spans: list[tuple[int, int]], start: int, count: int) -> bool:
        if count <= 0:
            return True
        end = start + count - 1
        return any(a <= start and end <= b for a, b in spans)

    forms: set[str] = set()
    key_re = re.compile(r"'([a-z][a-z0-9_]*)'\s*:")
    for os_, oc, ns, nc, del_lines, add_lines in hunks:
        if not in_spans(b_spans, os_, oc) or not in_spans(h_spans, ns, nc):
            return False, set(), set(), f"{rel}: edit outside FORMS table"
        for ln in del_lines + add_lines:
            forms.update(key_re.findall(ln))
    exps: set[str] = set()
    rids: set[str] = set()
    for rid, (row_exps, form) in head_rows.items():
        if form in forms:
            rids.add(rid)
            exps.update(row_exps)
    return True, exps, rids, ""


def _norm(p: str) -> str:
    s = p.strip()
    while s.startswith("./"):
        s = s[2:]
    return s


def _plan_pr_scopes(
    repo: pathlib.Path,
    files: list[str],
    base_sha: str,
    head_sha: str,
) -> tuple[str, list[str], list[str], str, list[str], str]:
    """Compute (parity_scope, parity_exports, parity_rows, gpu_test_scope, gpu_test_filters, scope_reason)."""
    has_git_range = bool(SHA40_RE.match(base_sha) and SHA40_RE.match(head_sha))
    rev = head_sha if has_git_range else None
    head_rows, all_table_exports = _load_parity_table_info(repo, rev)
    native_exports = _load_native_exports(repo, rev)

    families: set[str] = set()
    parity_exports: set[str] = set()
    parity_rows: set[str] = set()
    gpu_filters: set[str] = {SMOKE_GPU_FILTER}
    kernel_groups_touched: set[str] = set()
    scaffold_groups: set[str] = set()
    hub_files_touched: list[str] = []
    has_mapped_kernel = False

    def full(why: str) -> tuple[str, list[str], list[str], str, list[str], str]:
        return ("full", [], [], "full", [], why)

    def _match_kernel_glob(path: str) -> tuple[str, ...] | None:
        for pat, fams in KERNEL_PATH_GLOBS:
            if match_any_glob(path, (pat,)):
                return fams
        return None

    for p in files:
        k_fams = KERNEL_PATH_EXACT.get(p) or _match_kernel_glob(p)
        if k_fams is not None:
            # Fail-closed invariant (#1427): a changed kernel without any mapped parity row runs full.
            fam_exps = {e for f in k_fams for e in FAMILIES[f]["exports"]}
            if all_table_exports and not (fam_exps & all_table_exports):
                return full(f"changed kernel has no mapped parity rows: {p}")
            families.update(k_fams)
            has_mapped_kernel = True
            m_grp = GROUP_OF_PATH_RE.match(p)
            if m_grp:
                kernel_groups_touched.add(m_grp.group(1))
            continue

        if match_any_glob(p, FUSION_KERNEL_GLOBS):
            families.add("fusion")
            has_mapped_kernel = True
            m_grp = GROUP_OF_PATH_RE.match(p)
            if m_grp:
                kernel_groups_touched.add(m_grp.group(1))
            continue

        if is_kernel_file(p):
            return full(f"unmapped kernel file (fail-closed): {p}")

        if p in OP_ZIG_EXACT:
            families.update(OP_ZIG_EXACT[p])
            has_mapped_kernel = True
            continue

        if p in GPU_TEST_FILE_MAP:
            gpu_filters.add(GPU_TEST_FILE_MAP[p])
            continue

        if p in HUB_FILES or _is_parity_cases_path(p) or _is_parity_known_red_path(p) or _is_parity_forms_path(p):
            hub_files_touched.append(p)
            continue

        m_scaf = GROUP_SCAFFOLD_RE.match(p)
        if m_scaf:
            scaffold_groups.add(m_scaf.group(1))
            continue

        if match_any_glob(p, NON_GPU_GLOBS):
            continue

        return full(f"unknown/core path (fail-closed): {p}")

    # Group scaffold files edited without a mapped kernel in the same group map to that group's families.
    for grp in sorted(scaffold_groups):
        if grp not in kernel_groups_touched:
            families.update(GROUP_SCAFFOLD_DEFAULTS[grp])

    # Analyze diff-scoped hub files (fail closed if git range is unavailable).
    if hub_files_touched:
        if not has_git_range:
            return full(f"hub file(s) changed without git range (fail-closed): {', '.join(hub_files_touched)}")
        # `git diff base...head` uses merge-base(base, head) as its left side, so left-side
        # line numbers belong to `left_sha`, not `base_sha`.
        left_sha = _git_merge_base(repo, base_sha, head_sha)
        for hp in hub_files_touched:
            if _is_parity_cases_path(hp):
                ok, exps, rids, why = _analyze_parity_cases(repo, left_sha, head_sha, head_rows, rel=hp)
                if not ok:
                    return full(why)
                parity_rows.update(rids)
                # Only promote exports that are NOT already covered by explicit rows in head_rows
                # (e.g., deleted rows still test their export), avoiding expanding helper prep ops
                # like `mlx_transpose_axes` into the entire movement family.
                for e in exps:
                    if not any(e in head_rows[r][0] for r in rids if r in head_rows):
                        parity_exports.add(e)
            elif _is_parity_known_red_path(hp):
                ok, exps, rids, why = _analyze_parity_known_red(repo, left_sha, head_sha, head_rows, rel=hp)
                if not ok:
                    return full(why)
                parity_rows.update(rids)
            elif hp == "scripts/abi/parity-host-dependent.tsv":
                ok, flts, why = _analyze_parity_host_dep(repo, left_sha, head_sha)
                if not ok:
                    return full(why)
                gpu_filters.update(flts)
            elif hp == "scripts/abi/parity.c" or _is_parity_forms_path(hp):
                ok, exps, rids, why = _analyze_parity_c(repo, left_sha, head_sha, head_rows, rel=hp)
                if not ok:
                    return full(why)
                parity_rows.update(rids)
            elif hp == "scripts/abi/parity.py":
                ok, exps, rids, why = _analyze_parity_py(repo, left_sha, head_sha, head_rows)
                if not ok:
                    return full(why)
                parity_rows.update(rids)
            elif hp == "packages/quickmlx/src/exports.zig":
                ok, exps, fams, why = _analyze_exports_zig(repo, left_sha, head_sha)
                if not ok:
                    return full(why)
                parity_exports.update(exps)
                families.update(fams)
            elif hp == "packages/quickgroup-catalog/src/metal_units.zig":
                ok, fams, why = _analyze_metal_units(repo, left_sha, head_sha)
                if not ok:
                    return full(why)
                families.update(fams)
            elif hp == "build.zig":
                ok, why = _analyze_build_zig(repo, left_sha, head_sha, has_mapped_kernel)
                if not ok:
                    return full(why)
            elif hp in ("packages/quickgroup-ops-host/src/ops.zig", "packages/quickmlx/src/mlx.zig", "packages/quickmlx/src/stock_route.zig"):
                ok, fams, direct_exps, direct_gpu, why = _analyze_zig_hub(
                    repo, hp, left_sha, head_sha, OP_ZIG_EXACT, native_exports, all_table_exports
                )
                if not ok:
                    return full(why)
                families.update(fams)
                parity_exports.update(direct_exps)
                gpu_filters.update(direct_gpu)

    # Expand all selected families into exports and GPU filters.
    for fam in sorted(families):
        spec = FAMILIES[fam]
        parity_exports.update(spec["exports"])
        gpu_filters.update(spec["gpu_filters"])

    # Keep only valid native exports; drop explicit parity_rows already covered by parity_exports
    # so `$GITHUB_OUTPUT` stays compact.
    if native_exports:
        parity_exports = {e for e in parity_exports if e in native_exports}
    if head_rows:
        parity_rows = {
            rid for rid in parity_rows
            if rid in head_rows and not (set(head_rows[rid][0]) & parity_exports)
        }
    if len(parity_rows) > MAX_EXPLICIT_PARITY_ROWS:
        return full(f"explicit parity_rows ({len(parity_rows)}) exceeds {MAX_EXPLICIT_PARITY_ROWS} -> full")

    sorted_exps = sorted(parity_exports)
    sorted_rows = sorted(parity_rows)
    sorted_filters = sorted(gpu_filters)
    fam_desc = ",".join(sorted(families)) if families else "smoke-only"
    return (
        "scoped",
        sorted_exps,
        sorted_rows,
        "scoped",
        sorted_filters,
        f"scoped PR ({fam_desc}: {len(sorted_exps)} exports, {len(sorted_rows)} extra rows, {len(sorted_filters)} GPU filters)",
    )


def _gh_api_json(api_url: str, path: str, token: str) -> object | None:
    if not api_url.startswith("https://") or not token:
        return None
    req = urllib.request.Request(
        f"{api_url.rstrip('/')}/{path.lstrip('/')}",
        method="GET",
        headers={
            "Accept": "application/vnd.github+json",
            "Authorization": f"Bearer {token}",
            "X-GitHub-Api-Version": "2022-11-28",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            if resp.status < 200 or resp.status >= 300:
                return None
            return json.loads(resp.read().decode("utf-8", errors="replace"))
    except (urllib.error.URLError, ValueError, OSError):
        return None


def match_verified_scheduled_run(head_sha: str, runs_payload: object) -> tuple[bool, str]:
    """Pure verifier: True iff an earlier scheduled run already passed on this exact main commit. Fail-closed."""
    runs = runs_payload.get("workflow_runs") if isinstance(runs_payload, dict) else None
    if not SHA40_RE.match(head_sha) or not isinstance(runs, list):
        return False, "invalid commit or scheduled runs payload"
    for run in runs:
        if (
            isinstance(run, dict)
            and run.get("event") == "schedule"
            and run.get("conclusion") == "success"
            and run.get("head_branch") == "main"
            and run.get("head_sha") == head_sha
        ):
            return True, f"main is unchanged since the green scheduled run {run.get('id')}"
    return False, "main changed since the last green scheduled run"


def scheduled_run_is_unchanged(repo: pathlib.Path, repo_name: str, api_url: str, token: str, ref: str) -> tuple[bool, str]:
    """Fail-closed: may this scheduled run be skipped, because an earlier one passed on the same main commit?"""
    if ref != "refs/heads/main" or not REPO_RE.match(repo_name) or not token:
        return False, "scheduled run without main ref, repository name or GITHUB_TOKEN"
    proc = subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"], capture_output=True, text=True, check=False)
    return match_verified_scheduled_run(
        proc.stdout.strip() if proc.returncode == 0 else "",
        _gh_api_json(api_url, f"repos/{repo_name}/actions/workflows/ci.yml/runs?event=schedule&status=success&per_page=10", token),
    )


# The jobs that show that a pull request into main had its whole Linux set, by their names in ci.yml. The last one is called so only for a pull
# request into main, and needs all others and quicktok (`full-linux-set`). The long ones are here too, because a documentation change skips them.
WHOLE_SET_JOBS = frozenset({
    "Fast host gate (Linux)", "Host static checks (Linux)", "Portable Zig & package tests (Linux)", "TSan & ReleaseSafe race tests (Linux)",
    "fsopen & ShellCheck (Linux)", "Quickpack core & recovery (Linux)", "Quickpack project suites (Linux)", "Quickpack release dry run (Linux)",
    "MG-1 checker self-tests (Linux)", "fsopen Linux tests", "Full Linux set for main",
})


def merged_head_with_this_tree(repo: pathlib.Path) -> tuple[str, str]:
    """(head of the merged pull request, why): only if HEAD is a merge that changed nothing against that head. Otherwise ("", why not)."""

    def git(*a: str) -> str:
        p = subprocess.run(["git", "-C", str(repo), *a], capture_output=True, text=True, check=False)
        return p.stdout.strip() if p.returncode == 0 else ""

    commits = git("rev-list", "--parents", "-n", "1", "HEAD").split()
    if len(commits) != 3 or not all(SHA40_RE.match(c) for c in commits):
        return "", "HEAD is not a merge of one pull request"
    _, base, head = commits
    # With main's old state in it, the merge that the pull request's run tested has the tree of the head itself. That also holds if main only had
    # another commit with the tree of their one common ancestor: a batch that started on the head of the batch before, not on its merge commit.
    common = git("merge-base", "--all", base, head).split()
    base_tree = git("rev-parse", f"{base}^{{tree}}")
    if len(common) != 1 or not SHA40_RE.match(base_tree) or git("rev-parse", f"{common[0]}^{{tree}}") != base_tree:
        return "", "the pull request did not contain main"
    tree = git("rev-parse", "HEAD^{tree}")
    if not SHA40_RE.match(tree) or git("rev-parse", f"{head}^{{tree}}") != tree:
        return "", "main's tree differs from the pull request's"
    return head, f"same tree {tree[:12]}"


def match_whole_set(head: str, run: object, jobs_payload: object) -> bool:
    """Pure verifier: this run of a pull request with this head passed the whole Linux set. Fail-closed."""
    if not isinstance(run, dict) or not isinstance(jobs_payload, dict) or not SHA40_RE.match(head):
        return False
    if (run.get("event"), run.get("head_sha"), run.get("conclusion")) != ("pull_request", head, "success"):
        return False
    # GitHub lists the jobs of the last attempt only. A job that was red and got green in a second attempt is no proof.
    if type(run.get("run_attempt")) is not int or run["run_attempt"] != 1:
        return False
    jobs = jobs_payload.get("jobs")
    if not isinstance(jobs, list) or jobs_payload.get("total_count") != len(jobs) or not all(isinstance(j, dict) for j in jobs):
        return False
    ends = [(j.get("name"), j.get("conclusion")) for j in jobs]
    return all([c for n, c in ends if n == name] == ["success"] for name in WHOLE_SET_JOBS)


def merge_is_tested(repo: pathlib.Path, repo_name: str, api_url: str, token: str, ref: str) -> tuple[bool, str]:
    """Fail-closed: may this push to main be skipped, because the merged pull request passed the whole Linux set on the same tree?"""
    if ref != "refs/heads/main" or not REPO_RE.match(repo_name) or not token:
        return False, "push without main ref, repository name or GITHUB_TOKEN"
    head, why = merged_head_with_this_tree(repo)
    if not head:
        return False, why
    api = f"repos/{repo_name}/actions"
    found = _gh_api_json(api_url, f"{api}/workflows/ci.yml/runs?event=pull_request&head_sha={head}&status=success&per_page=10", token)
    for run in (found.get("workflow_runs") if isinstance(found, dict) else None) or []:
        run_id = run.get("id") if isinstance(run, dict) else None
        if isinstance(run_id, int) and match_whole_set(head, run, _gh_api_json(api_url, f"{api}/runs/{run_id}/jobs?per_page=100", token)):
            return True, f"{why}: the whole Linux set passed in run {run_id} of the merged pull request"
    return False, f"{why}, but no run of {head[:12]} with the whole Linux set"


# ---- Linux subsystem job scoping on `pull_request` (#1427 follow-up). ----
# On `push` (including `ci-batch/**` and `main`) or any unrecognized path, ALL 4 Linux subsystem jobs run (fail-closed).
LINUX_CORE_ALL_GLOBS: tuple[str, ...] = (
    ".github/**",
    "build.zig",
    "build.zig.zon",
    "quickpack.yaml",
    "scripts/ci/**",
    # scripts/ci/fetch-pinned.sh sources the script and reads the table, so each CI download depends on them.
    "packages/quickgroup-common/metal_toolchain.sh",
    "packages/quickgroup-common/metal_toolchain.tsv",
    "scripts/check-*.py",
    "scripts/check-*.sh",
    "scripts/test-check-*.py",
    "scripts/gate-runners.tsv",
)

# The kernel groups, by the names of their folders packages/quickgroup-<name>. A glob packages/quickgroup-*/ would also match
# packages/quickgroup-catalog and the -host packages, and their files need more jobs. A group that is not listed runs every job.
KERNEL_GROUPS: tuple[str, ...] = (
    "common",
    "elem",
    "formats",
    "fusion",
    "gather",
    "llm",
    "nax",
    "nax-bf16",
    "nax-int8",
    "ops",
    "rdna-attn",
    "rdna-drafter",
    "rdna-matmul",
    "rdna-moe",
    "rdna-recurrent",
    "rdna-sampling",
)

LINUX_GPU_OP_ONLY_GLOBS: tuple[str, ...] = (
    "docs/**",
    "*.md",
    "**/*.md",
    "bindings/**",
    *(f"packages/quickgroup-{g}/{part}" for g in KERNEL_GROUPS for part in ("kernels/**", "root.zig", "msl.zig", "NOTICE", "src/**", "test/**")),
    "packages/quickgroup-*-host/src/**",
    "packages/quickgroup-catalog/src/fusion_gen_main.zig",
    "packages/mlx_stock_metal/**",
    "packages/backends/quickcuda/**",
    "packages/backends/quickrdna4/**",
    "packages/backends/quickhip/**",
    "packages/quickmlx/src/mlx_mxfp.zig",
    "packages/quickmlx/test/quant_admit_rows.zig",
    "packages/qs_test_support/src/rms_reference.zig",
    "packages/quicksilver-core/llm_*.zig",
    "packages/qs_test_support/src/llm_ref.zig",
    "packages/quickllm/src/llm.zig",
    "packages/quickllm/src/llm_*.zig",
    "packages/quickweights/src/weights.zig",
    "packages/quickgroup-catalog/src/metal_units.zig",
    "packages/quickgroup-catalog/src/llm_linear_kernels.zig",
    "packages/quicksilver-core/gpu_tests/**",
    "packages/quickgroup-catalog/test/gpu/**",
    "packages/quickllm/test/gpu/**",
    "packages/quickmlx/test/gpu/**",
    "packages/quickmlx/src/stock_*.zig",
    "packages/quickmlx/src/host_f64_ops.*",
    "packages/quickmlx/src/array_format.zig",
    "packages/quickmlx/src/exports.zig",
    "scripts/abi/parity*",
    "scripts/abi/cases/*.tsv",
    "scripts/abi/known-red/*.tsv",
    "scripts/abi/forms/*.c",
    "scripts/abi/values.h",
    "scripts/abi/callscan.py",
    "scripts/abi/opdiff.py",
    "scripts/abi/sweep.py",
    "scripts/abi/sweep-selection.c",
    "scripts/abi/sweep-selection.tsv",
    "scripts/check-sweep-selection.sh",
    "scripts/abi/check-model.py",
    "scripts/abi/test-*.py",
    "packages/quickgroup-*/**/*.unit",
)

# The jobs tsan-linux and quickserve-linux.
LINUX_TSAN_GLOBS: tuple[str, ...] = (
    "scripts/test-qsrv-*",
    "scripts/test-qpk-init-template.py",
    "include/**",
    "packages/quicksilver-core/include/**",
    "packages/quicksilver-core/backend/**",
    "packages/quicksilver-core/c/**",
    "packages/quickmlx/**",
    "packages/quickgroup-catalog/src/compiled_kernels.zig",
    "packages/quickgroup-catalog/src/precompiled_catalog.zig",
    "packages/quickgroup-catalog/src/aot_hook.zig",
    "packages/quickgroup-catalog/src/root.zig",
    "packages/quickgroup-catalog/src/*_jit_preamble.metal",
    "packages/quickgroup-catalog/test/**",
    "packages/quicksilver-core/aot_hook*.zig",
    "packages/quicksilver-core/buffer*.zig",
    "packages/quicksilver-core/encoder*.zig",
    "packages/quicksilver-core/registry*.zig",
    "packages/quicksilver-core/residency*.zig",
    "packages/quicksilver-core/hold*.zig",
    "packages/quicksilver-core/device*.zig",
    "packages/quicksilver-core/memory*.zig",
    "packages/quicksilver-core/root.zig",
    "packages/quicksilver-core/types.zig",
    "packages/quicksilver-core/tests.zig",
    "packages/quicksilver-core/*_test*.zig",
    "tests/abi_facts_tests.zig",
    "gpu_tests.zig",
    "packages/quickserve/**",
    "packages/quickengine/**",
    "packages/quicktok/**",
    "packages/quickbatch/**",
    "packages/quickdraft/**",
    "packages/quickstream/**",
    "packages/quickquant/**",
    "packages/quickweights/**",
    "packages/quickkv/**",
    "packages/quickformats/**",
    "packages/quickdevice/**",
    "packages/fsopen/**",
    "packages/qsyaml/**",
    "packages/qsenv/**",
    "packages/quickpack/src/lookup.zig",
    "packages/quickpack/src/program.zig",
)

LINUX_QPK_GLOBS: tuple[str, ...] = (
    "packages/quickpack/**",
    "packages/quickdevice/**",
    "packages/qsyaml/**",
    "packages/qsenv/**",
    "adapters/**",
    "scripts/*qpk*",
    "scripts/install-qpk.sh",
    "scripts/test-adapters.sh",
    "scripts/test-package-qpk.sh",
    "scripts/test-qsrv-*",
)

LINUX_FSOPEN_GLOBS: tuple[str, ...] = (
    "packages/fsopen/**",
    "packages/quickdevice/**",
    "packages/quicksilver-core/registry*.zig",
    "packages/quicksilver-core/backend/**",
    "scripts/ci/run-test",
)

LINUX_MG1_GLOBS: tuple[str, ...] = (
    "tools/zigcheck/**",
    "scripts/test-mg1-*",
    "scripts/check-package-graph*",
    "packages/quickgroup-*/**/*.unit",
    "**/quickpack.yaml",
    "**/.paths",
)


def _plan_linux_jobs(files: list[str]) -> tuple[bool, bool, bool, bool, str]:
    """Return (run_quickpack, run_fsopen, run_tsan, run_mg1, reason) for a non-docs PR. Fail-closed on unknown paths."""
    if not files:
        return True, True, True, True, "empty diff -> all Linux jobs"
    qpk = False
    fsopen = False
    tsan = False
    mg1 = False
    for p in files:
        if match_any_glob(p, LINUX_CORE_ALL_GLOBS):
            return True, True, True, True, f"core/CI path ({p}) -> all Linux jobs"
        matched = False
        if p.endswith(".sh"):
            fsopen = True
            matched = True
        if match_any_glob(p, LINUX_MG1_GLOBS):
            mg1 = True
            if p.endswith(("quickpack.yaml", ".paths")):
                qpk = True
            matched = True
        if match_any_glob(p, LINUX_FSOPEN_GLOBS):
            fsopen = True
            if p.startswith("packages/fsopen/"):
                qpk = True
            matched = True
        if match_any_glob(p, LINUX_QPK_GLOBS):
            qpk = True
            matched = True
        if match_any_glob(p, LINUX_GPU_OP_ONLY_GLOBS):
            matched = True
        elif match_any_glob(p, LINUX_TSAN_GLOBS):
            tsan = True
            matched = True
        if not matched:
            return True, True, True, True, f"unknown path ({p}) -> all Linux jobs (fail-closed)"
    active = [name for name, on in (("quickpack", qpk), ("fsopen", fsopen), ("tsan", tsan), ("mg1", mg1)) if on]
    return qpk, fsopen, tsan, mg1, f"linux PR jobs: {','.join(active) if active else 'static-only'}"


FULL_LINUX_LABEL = "full-linux"

# A labelled pull request that changes one of these also runs the Quickpack release dry run.
RELEASE_DRY_RUN_GLOBS: tuple[str, ...] = (
    "packages/quickpack/**",
    "packages/quickserve/quickpack.yaml",
    "scripts/*qpk*",
    "scripts/*qsrv*",
    "scripts/*release*",
    ".github/workflows/release-qpk.yml",
)


def linux_set_for(base_ref: str, head_ref: str, draft: str, labels: list[str]) -> str:
    """How much of the Linux set a pull request runs. The label full-linux asks for the merge.

    complete  a merge batch (batch/** into main), into main with the label, or anything unclear: every Linux job
    labeled   into batch/** with the label: by changed paths; the release dry run only for RELEASE_DRY_RUN_GLOBS
    quick     still in review: by changed paths, without the TSan, Quickpack project, release, MG-1 and quicktok jobs
    draft     no job
    """
    into_main = base_ref == "main"
    if not (into_main or base_ref.startswith("batch/")) or draft not in ("true", "false"):
        return "complete"
    if into_main and (not head_ref or head_ref.startswith("batch/")):
        return "complete"
    if draft == "true":
        return "draft"
    if FULL_LINUX_LABEL not in labels:
        return "quick"
    return "complete" if into_main else "labeled"


def draft_and_labels_now(repo_name: str, number: str, api_url: str, token: str) -> tuple[str, list[str]]:
    """The draft flag and the labels that the pull request has now, as `linux_set_for` takes them.

    The event that started the run has them from before. If a push and the label come together, GitHub starts two runs and cancels one of them,
    perhaps the one whose event has the label. Without a clear answer the draft flag is "", and the whole Linux set runs.
    """
    pr = _gh_api_json(api_url, f"repos/{repo_name}/pulls/{number}", token) if REPO_RE.match(repo_name) and number.isdecimal() else None
    draft, labels = (pr.get("draft"), pr.get("labels")) if isinstance(pr, dict) else (None, None)
    if type(draft) is not bool or not isinstance(labels, list) or not all(isinstance(x, dict) and isinstance(x.get("name"), str) for x in labels):
        sys.stderr.write(f"ci-path-router: GitHub gave no draft flag and labels for pull request {number!r}: the whole Linux set runs\n")
        return "", []
    return str(draft).lower(), [x["name"] for x in labels]


def decide(
    repo: pathlib.Path,
    event: str,
    changed_files: list[str],
    trees: list[str],
    *,
    base_sha: str = "",
    head_sha: str = "",
    already_tested: bool = False,
    already_tested_reason: str = "",
    mac_ci: str = "",
    linux_set: str = "complete",
) -> dict[str, object]:
    skip = bool(event in ("schedule", "push") and already_tested)
    run_linux_qpk = run_linux_fsopen = run_linux_tsan = run_linux_mg1 = False
    linux_reason = ""
    if event != "pull_request":
        if skip:
            docs_only = False
            run_builds = False
            reason = f"already tested: {already_tested_reason}"
            parity_scope, parity_exports, parity_rows = "full", [], []
            gpu_test_scope, gpu_test_filters = "full", []
            scope_reason = linux_reason = "skipped: already tested"
        else:
            docs_only, run_builds, reason = False, True, f"event={event} always runs all builds"
            parity_scope, parity_exports, parity_rows = "full", [], []
            gpu_test_scope, gpu_test_filters = "full", []
            scope_reason = f"event={event} always runs full parity and GPU tests"
            run_linux_qpk = run_linux_fsopen = run_linux_tsan = run_linux_mg1 = True
            linux_reason = f"event={event} runs all Linux jobs"
    else:
        files = [_norm(p) for p in changed_files if p.strip()]
        if not files:
            docs_only, run_builds, reason = False, True, "empty diff (fail-closed: run all builds)"
            parity_scope, parity_exports, parity_rows = "full", [], []
            gpu_test_scope, gpu_test_filters = "full", []
            scope_reason = "empty diff (fail-closed: full)"
            run_linux_qpk = run_linux_fsopen = run_linux_tsan = run_linux_mg1 = True
            linux_reason = "empty diff -> all Linux jobs"
        elif all(is_candidate_doc(p) for p in files):
            needles = list(dict.fromkeys(n for p in files for n in needles_for_path(p)))
            exclude = set(files)
            if any(is_referenced_in_tree(repo, t, needles, exclude) for t in trees):
                docs_only, run_builds, reason = False, True, "changed doc is referenced in repo -> run all builds"
                parity_scope, parity_exports, parity_rows, gpu_test_scope, gpu_test_filters, scope_reason = _plan_pr_scopes(
                    repo, files, base_sha, head_sha
                )
                run_linux_qpk = run_linux_fsopen = run_linux_tsan = run_linux_mg1 = True
                linux_reason = "referenced doc -> all Linux jobs"
            else:
                docs_only, run_builds, reason = True, False, f"docs-only ({len(files)} unreferenced doc/image file(s))"
                parity_scope, parity_exports, parity_rows = "scoped", [], []
                gpu_test_scope, gpu_test_filters = "scoped", [SMOKE_GPU_FILTER]
                scope_reason = "docs-only (builds skipped)"
                linux_reason = "docs-only (Linux builds skipped)"
        else:
            docs_only, run_builds, reason = False, True, "non-doc path changed -> run all builds"
            parity_scope, parity_exports, parity_rows, gpu_test_scope, gpu_test_filters, scope_reason = _plan_pr_scopes(
                repo, files, base_sha, head_sha
            )
            run_linux_qpk, run_linux_fsopen, run_linux_tsan, run_linux_mg1, linux_reason = _plan_linux_jobs(files)

    run_linux_projects = run_linux_release = run_linux_qpk
    if event == "pull_request" and run_builds:
        linux_reason += f"; Linux set: {linux_set}"
        if linux_set == "complete":
            run_linux_qpk = run_linux_fsopen = run_linux_tsan = run_linux_mg1 = run_linux_projects = run_linux_release = True
        elif linux_set == "labeled":
            run_linux_release = any(match_any_glob(p, RELEASE_DRY_RUN_GLOBS) for p in files)
        elif linux_set == "quick":
            run_linux_tsan = run_linux_mg1 = run_linux_projects = run_linux_release = False
        elif linux_set == "draft":
            run_builds, reason = False, "draft -> no job"
            run_linux_qpk = run_linux_fsopen = run_linux_tsan = run_linux_mg1 = run_linux_projects = run_linux_release = False
        else:
            raise ValueError(f"unknown Linux set {linux_set!r}")

    # The Mac tests run on our own Macs and report the commit status `quicksilver/mac-tests`. GitHub starts them only while the
    # repository variable MAC_CI is `on`, and never for a pull request.
    run_macos = run_builds and event != "pull_request" and mac_ci == "on"
    outputs = {
        "docs_only": "true" if docs_only else "false",
        "run_builds": "true" if run_builds else "false",
        "run_macos": "true" if run_macos else "false",
        "already_tested": "true" if skip else "false",
        "parity_scope": parity_scope,
        "parity_exports": ",".join(parity_exports),
        "parity_rows": ",".join(parity_rows),
        "gpu_test_scope": gpu_test_scope,
        "gpu_test_filters": ",".join(gpu_test_filters),
        "run_linux_quickpack": "true" if run_linux_qpk else "false",
        "run_linux_fsopen": "true" if run_linux_fsopen else "false",
        "run_linux_tsan": "true" if run_linux_tsan else "false",
        "run_linux_mg1": "true" if run_linux_mg1 else "false",
        "run_linux_projects": "true" if run_linux_projects else "false",
        "run_linux_release": "true" if run_linux_release else "false",
        "linux_set": linux_set,
    }
    return {
        "event": event,
        "docs_only": docs_only,
        "run_builds": run_builds,
        "run_macos": run_macos,
        "already_tested": skip,
        "parity_scope": parity_scope,
        "parity_exports": parity_exports,
        "parity_rows": parity_rows,
        "gpu_test_scope": gpu_test_scope,
        "gpu_test_filters": gpu_test_filters,
        "run_linux_quickpack": run_linux_qpk,
        "run_linux_fsopen": run_linux_fsopen,
        "run_linux_tsan": run_linux_tsan,
        "run_linux_mg1": run_linux_mg1,
        "run_linux_projects": run_linux_projects,
        "run_linux_release": run_linux_release,
        "linux_set": linux_set,
        "reason": reason,
        "scope_reason": scope_reason,
        "linux_reason": linux_reason,
        "outputs": outputs,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Fail-closed CI path & scope planner.")
    ap.add_argument("--event", required=True)
    ap.add_argument("--repo", default=".", type=pathlib.Path)
    ap.add_argument("--base", default="")
    ap.add_argument("--head", default="")
    ap.add_argument("--ref", default="")
    ap.add_argument("--repo-name", default="")
    ap.add_argument("--api-url", default=os.environ.get("GITHUB_API_URL", "https://api.github.com"))
    ap.add_argument("--check-tested", action="store_true",
                    help="Skip a scheduled run if an earlier one passed on this commit, and a push to main if the merged pull request passed on this tree.")
    ap.add_argument("--mac-ci", default="", help="Repository variable MAC_CI. Only `on` lets GitHub start Mac jobs.")
    ap.add_argument("--base-ref", default="", help="Branch that the pull request goes into. Without it the whole Linux set runs.")
    ap.add_argument("--head-ref", default="", help="Branch of the pull request. Without it a pull request into main runs the whole Linux set.")
    ap.add_argument("--pr-number", default="", help="Ask GitHub for the draft flag and the labels of this pull request, and ignore --draft and --labels.")
    ap.add_argument("--draft", default="", help="true or false, for a run without --pr-number.")
    ap.add_argument("--labels", default="[]", help="Names of the pull request's labels as a JSON list, for a run without --pr-number.")
    ap.add_argument("--changed-files-stdin", action="store_true")
    ap.add_argument("--github-output", default="")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)
    try:
        changed, trees = [], ["HEAD"]
        base_sha, head_sha = "", ""
        unchanged, unchanged_reason = False, ""
        if args.event == "pull_request":
            if args.changed_files_stdin:
                changed = [ln.strip() for ln in sys.stdin.read().splitlines() if ln.strip()]
            else:
                changed = git_changed_files(args.repo, args.base, args.head)
                trees = [args.base, args.head]
                base_sha, head_sha = args.base, args.head
        elif args.event == "push" and args.check_tested and args.mac_ci != "on":   # no pull request runs the Mac jobs
            unchanged, unchanged_reason = merge_is_tested(
                args.repo, args.repo_name, args.api_url, os.environ.get("GITHUB_TOKEN", ""), args.ref
            )
            sys.stderr.write(f"ci-path-router: push to main: {unchanged_reason}\n")
        elif args.event == "schedule" and args.check_tested:
            unchanged, unchanged_reason = scheduled_run_is_unchanged(
                args.repo, args.repo_name, args.api_url, os.environ.get("GITHUB_TOKEN", ""), args.ref
            )
        labels = json.loads(args.labels or "null") or []
        if not isinstance(labels, list):
            raise ValueError("--labels is not a JSON list")
        draft = args.draft
        if args.event == "pull_request" and args.pr_number:
            draft, labels = draft_and_labels_now(args.repo_name, args.pr_number, args.api_url, os.environ.get("GITHUB_TOKEN", ""))
        plan = decide(
            args.repo,
            args.event,
            changed,
            trees,
            base_sha=base_sha,
            head_sha=head_sha,
            already_tested=unchanged,
            already_tested_reason=unchanged_reason,
            mac_ci=args.mac_ci,
            linux_set=linux_set_for(args.base_ref, args.head_ref, draft, labels) if args.event == "pull_request" else "complete",
        )
    except (ValueError, RuntimeError) as exc:
        sys.stderr.write(f"ci-path-router: ERROR: {exc}\n")
        return 2
    if args.github_output:
        with pathlib.Path(args.github_output).open("a", encoding="utf-8") as fh:
            for k, v in plan["outputs"].items():  # type: ignore[union-attr]
                fh.write(f"{k}={v}\n")
    print(
        json.dumps(plan, sort_keys=True)
        if args.json
        else f"ci-path-router: {plan['reason']}; {plan['scope_reason']} ({plan['outputs']})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
