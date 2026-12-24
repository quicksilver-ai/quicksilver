"""Bit-exact parity of libquicksilver's mlx_* exports against stock MLX.

scripts/abi/parity-cases.tsv is the one case table. Each row is one compared output. This script
renders the table into cases.inc for parity.c, compiles parity.c once per provider against that
provider's headers, runs each in its own process and compares every row's bytes.
scripts/abi/parity-known-red.tsv lists the rows known red on main, each with its owning issue and
quicksilver's output digest: the run fails if any other row differs, or if a listed row passes or
changes bytes.

  parity.py [--scoped [--smoke-file <tsv>] [--scope-exports <csv>] [--scope-rows <csv>]]
            <mlx-c checkout> <oracle stage> <jit lib>
                                             run both providers (scripts/abi/oracle.sh) and compare;
                                             <jit lib> holds a libquicksilver built with
                                             -Dprecompile-metal=false, for the AOT-off arms
  parity.py --compile <mlx-c checkout>       syntax-check parity.c with the rendered table
  parity.py --check                          check the table and the test map in memory (no GPU)
  parity.py --print                          print the per-symbol test map TSV to stdout
"""
import argparse
import ctypes
import hashlib
import io
import itertools
import math
import os
from pathlib import Path
import platform
import re
import subprocess
import sys
import tempfile

here = Path(__file__).resolve().parent
root = here.parents[1]
native = set(re.findall(r'"(mlx_\w+)"',(root/'src/mlx_compat/exports.zig').read_text()))
TABLE = here/'parity-cases.tsv'
SMOKE = here/'parity-smoke.tsv'
COLUMNS = ['id','exports','form','param','dtype','shape','seeds']
HOST_DEPENDENT = here/'parity-host-dependent.tsv'
HOST_DEPENDENT_COLUMNS = ['kind','id','device','remover']
ALLOWED_HOST_DEPENDENT_KINDS = frozenset({'gpu_test'})
ALLOWED_GPU_TEST_FAMILIES = frozenset({'M1', 'M2', 'M3', 'M4', 'M5'})
# mlx_dtype in enum order (mlx/c/array.h) and the bytes per element of each.
DTYPES = ['bool','uint8','uint16','uint32','uint64','int8','int16','int32','int64',
          'float16','float32','float64','bfloat16','complex64']
ITEM_BYTES = [1, 1, 2, 4, 8, 1, 2, 4, 8, 2, 4, 8, 2, 8]
# Direct-call forms: (inputs, extra arguments, input builder); other forms call f_<form>(row).
GENERIC = {'unary': (1,'','in'), 'binary': (2,'','in'), 'axis': (1,'1,','in'), 'flag': (1,'true,','in'),
           'axis_keepdims': (1,'1,true,','in'),
           'unary_hashed': (1,'','in_hashed'), 'binary_hashed': (2,'','in_hashed'),
           'unary_special': (1,'','in_special'), 'binary_special': (2,'','in_special'),
           'unary_all16': (1,'','in_all16')}
# Exports no row can call on both providers, each with its reason. Every other export must run.
UNCALLABLE = {}
# Input construction and emit() reach these in every row; a row lists everything else it reaches.
SCAFFOLD = {'mlx_array_new','mlx_array_new_data','mlx_array_free','mlx_array_eval','mlx_contiguous',
            'mlx_array_dtype','mlx_array_ndim','mlx_array_dim','mlx_array_nbytes'}


def scaffold(name):
    return name in SCAFFOLD or name.startswith('mlx_array_data_')


# What each form reads from its row: (seeds, (min rank, max rank), param). param is None for '-',
# 'dtype' for a dtype make() builds, 'int' for a decimal int below 2^31, or the tuple of integers
# the form accepts. Rows with dtype '-' have rank 0.
ANY = (1, 6)
# quantize_bits and dequantize_bits: param = bits*10000 + group_size*10 + part (0 packed, 1 scales,
# 2 biases; dequantize_bits takes part 0).
QUANT_BITS = tuple(b*10000 + g*10 + p for b in (2, 3, 4, 5, 6, 8) for g in (32, 64, 128) for p in (0, 1, 2))
FORMS = {
    'unary': (1, ANY, None), 'binary': (2, ANY, None), 'flag': (1, ANY, None),
    'unary_hashed': (1, ANY, None), 'binary_hashed': (2, ANY, None),
    'unary_special': (1, (1, 1), None), 'binary_special': (2, (1, 1), None),
    'unary_all16': (1, (1, 1), None), 'round_all16': (0, (1, 1), (0, 1, 2)),
    'round_decimals': (1, ANY, (0, 1, -1)),
    'unary_strided_1d': (1, (1, 1), (0, 1, 2, 3)), 'unary_strided_2d': (1, (2, 2), (0, 1, 2, 3)),
    'unary_strided_3d': (1, (3, 3), (0, 1, 2, 3)), 'unary_strided_4d': (1, (4, 4), (0, 1, 2, 3)),
    'zeros_like': (1, ANY, None), 'zeros_like_dtype': (1, ANY, 'dtype'),
    'ones_like': (1, ANY, None), 'ones_like_dtype': (1, ANY, 'dtype'),
    'ones_like_edge': (0, (2, 2), (0, 1, 2)),
    'cumsum_flat': (1, ANY, tuple(range(10))),
    'outer_1d': (2, (1, 1), tuple(range(6))),
    'outer_refusals': (1, (2, 2), None),
    'meshgrid_op': (2, (1, 1), tuple(range(13))),
    'repeat_flat': (1, ANY, tuple(range(7))),
    'tril_op': (1, (2, 4), (0, 8, 9, 10, 11, 12, 20)),
    'triu_op': (1, (2, 4), (0, 8, 9, 10, 11, 12, 20)),
    'tri_edge': (0, (2, 2), (0, 1, 2, 3, 4)),
    'eye_op': (0, (2, 2), (0, 8, 9, 10, 11, 12, 20, 30, 31)),
    'eye_refusals': (0, (0, 0), None),
    'roll_op': (1, ANY, tuple(range(14))),
    'roll_refusals': (1, (2, 2), None),
    'argmax_flat': (1, ANY, tuple(range(6))),
    'linspace': (0, (1, 1), (0, 1, 2, 3, 4)), 'thread_local_stream': (1, ANY, None),
    'sum_axes': (1, (3, 3), tuple(range(8))), 'split_sections': (1, (3, 3), tuple(range(8))),
    'split_sections_shapes': (1, (3, 3), tuple(range(8))), 'axes_refusals': (1, (3, 3), None),
    'max_axes': (1, (3, 3), tuple(range(8))), 'min_axes': (1, (3, 3), tuple(range(8))),
    'minmax_special': (0, (2, 2), (0, 1, 2)),
    'all_axis': (1, (2, 3), (0, 1, 2)), 'all_axes': (1, (3, 3), tuple(range(8))),
    'any_all': (1, ANY, (0, 1)), 'any_axis': (1, (2, 3), (0, 1, 2)),
    'any_axes_3d': (1, (3, 3), tuple(range(8))),
    'var_all': (1, ANY, tuple(range(5))), 'std_all': (1, ANY, tuple(range(5))),
    'var_axis': (1, (2, 3), tuple(range(5))), 'std_axis': (1, (2, 3), tuple(range(5))),
    'var_axes': (1, (3, 3), tuple(range(8))), 'std_axes': (1, (3, 3), tuple(range(9))),
    'var_empty': (0, (0, 0), (0, 1, 2, 3)), 'all_any_empty': (0, (0, 0), (0, 1, 2, 3)),
    'prod_all': (1, ANY, (0, 1)), 'prod_axis': (1, (2, 3), (0, 1, 2, 3)),
    'prod_axes': (1, (3, 3), tuple(range(8))), 'prod_empty': (0, (0, 0), 'dtype'),
    'prod_special': (0, (2, 2), (0, 1)), 'stock_red': (1, (2, 4), tuple(range(15))),
    'reduce_new_refusals': (1, (3, 3), None),
    'slice_update_op': (2, (2, 2), tuple(range(24))),
    'slice_update_op_tr': (2, (4, 4), tuple(range(8))),
    'slice_update_unit_bcast': (2, (4, 4), (0, 1, 2, 3, 4)),
    'slice_update_neg': (2, (2, 2), (0, 1)),
    'slice_update_op_special': (0, (2, 2), (0, 1, 2, 3)),
    'slice_update_op_nan_bits': (0, (2, 2), (0, 1, 2, 3)),
    'slice_update_op_refusals': (2, (2, 2), None),
    'slice_update_refusals': (2, (2, 2), None),
    'gdn_sumsq': (1, (4, 4), None), 'gather': (1, (2, 3), tuple(range(17))), 'gather_refusals': (1, (3, 3), None),
    'flatten': (1, (3, 3), tuple(range(5))), 'flatten_refusals': (1, (3, 3), None),
    'unflatten': (1, (3, 3), tuple(range(7))), 'unflatten_refusals': (1, (3, 3), None),
    'random_split_num': (1, (2, 2), (1, 3)), 'clear_streams': (1, ANY, None),
    'median_axes': (1, (3, 3), tuple(range(4))), 'median_special': (1, (1, 1), None), 'median_all': (1, (1, 1), None),
    'logsumexp_axes': (1, (3, 3), tuple(range(7))), 'logsumexp': (1, ANY, (0, 1)),
    'logsumexp_special': (0, (2, 2), (0, 1)), 'logsumexp_refusals': (1, (3, 3), None),
    'logsumexp_raw_axes': (1, (2, 2), None), 'logsumexp_order': (0, (2, 2), None),
    'cumprod_axis': (1, (2, 3), tuple(range(9))), 'cumprod': (1, ANY, tuple(range(5))),
    'cumprod_refusals': (1, (3, 3), None),
    'cumprod_near1': (1, (2, 3), (0, 1, 2)), 'cum_u64': (1, (2, 2), tuple(range(6))),
    'hadamard': (1, ANY, tuple(range(7))), 'fftshift': (1, (2, 2), (0, 1, 2, 3, 10, 11, 12, 13)),
    'fftfreq': (0, (1, 1), (0, 1, 2)), 'fft_hadamard_refusals': (1, (2, 2), None),
    'fft_1369': (0, (1, 3), (0, 1, 2, 3, 4, 5, 6, 7, 10, 11, 12, 13, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33)),
    'conv': (2, (3, 5), 'int'), 'conv_refusals': (1, (4, 4), None),
    'scan': (1, ANY, 'int'), 'scan_special': (1, (1, 1), (0, 1, 2, 3, 4)), 'scan_refusals': (1, (3, 3), None),
    'f64_binary': (2, (2, 2), tuple(range(7))), 'f64_binary_bcast': (2, (2, 2), None),
    'f64_binary_mixed': (2, (2, 2), (0, 1)), 'f64_binary_special': (0, (1, 1), (0, 1, 2)),
    'f64_negative': (1, (2, 2), None), 'f64_linspace': (0, (1, 1), (0, 1, 2)),
    'f64_zeros_like': (1, (2, 2), (0, 1, 2, 3)), 'f64_astype_from': (1, (2, 2), 'dtype'),
    'f64_astype_to': (1, (2, 2), None), 'f64_gpu_to_f64': (1, (2, 2), None),
    'f64_views': (2, (2, 2), tuple(range(28))), 'f64_scalars': (0, (0, 0), None),
    'inf_preds': (1, (2, 2), (0, 1, 2, 3, 4, 5)),
    'nan_to_num_op': (1, (2, 2), (0, 1, 2, 3)),
    'diff_op': (1, (2, 3), tuple(range(8))),
    'flip_op': (1, (1, 3), tuple(range(9))),
    'median_op': (1, (1, 3), tuple(range(7))),
    'matrix_transpose_op': (1, (2, 4), (0, 1)),
    'atleast_op': (1, (1, 3), tuple(range(9))),
    'tri_op': (0, (2, 2), (0, 8, 9, 10, 11, 12, 20, 30, 31)),
    'diag_op': (1, (1, 2), (8, 9, 10, 11, 12, 30, 31, 32, 33)),
    'diagonal_op': (1, (2, 3), tuple(range(7))),
    'trace_op': (1, (2, 3), tuple(range(6))),
    'f64_load': (1, (2, 2), None),
    'f64_gpu_refusals': (1, (2, 2), None), 'f64_device_refusals': (1, (2, 2), None),
    'f64_full_pad': (1, (1, 1), (0, 1, 2)), 'f64_item_raw': (0, (0, 0), None),
    'f64_meta': (1, (2, 2), None),
    'f64_astype_oor': (0, (1, 1), 'dtype'), 'f64_astype_bf16_round': (0, (1, 1), None),
    'f64_maxmin_tail': (0, (1, 1), (0, 1, 2, 3)),
    'f64_power_layout': (2, (2, 3), tuple(range(7))), 'f64_tostring': (0, (0, 0), None),
    'thread_local_two_threads': (1, ANY, None), 'erfinv_grid': (0, (1, 1), None),
    'axis': (1, (2, 6), None), 'axis_keepdims': (1, (2, 6), None),
    'device': (0, (0, 0), None), 'nax': (0, (0, 0), None), 'metal_capture': (0, (0, 0), None), 'limits': (0, (0, 0), None),
    'error_handler': (1, ANY, None), 'compile_closure': (1, ANY, None), 'custom_kernel': (0, (1, 1), None), 'custom_kernel_exp': (1, (1, 1), None),
    'custom_bf16_precise_exp': (0, (1, 1), None), 'custom_bf16_math': (0, (1, 1), None),
    'compile_clear_cache_refusal': (0, (0, 0), None),
    'from_fp8': (1, ANY, None), 'clip': (1, ANY, None), 'array_equal': (2, ANY, None),
    'save_safetensors_suffix': (1, ANY, None),
    'layout_strides': (1, (3, 3), tuple(range(9))), 'layout_sum': (1, (3, 3), tuple(range(9))),
    'layout_value': (1, (3, 3), tuple(range(9))),
    'save_npy': (1, ANY, (0, 1, 2)), 'save_npy_writer': (1, ANY, (0, 1, 2)), 'load_npy_reader': (1, ANY, (0, 1, 2)),
    'safetensors_stream': (1, ANY, (0, 1, 2)), 'runtime_text': (0, (0, 0), None),
    'save_safetensors_empty_path': (1, ANY, None),
    'save_safetensors_header_key_order': (1, ANY, None),
    'save_safetensors_entry_field_order': (1, ANY, None),
    'save_safetensors_empty_metadata': (1, ANY, None),
    'save_safetensors_null_metadata': (1, ANY, None),
    'save_safetensors_float64': (0, (0, 0), None),
    'save_safetensors_data_order': (1, ANY, None),
    'save_safetensors_invalid_utf8': (1, ANY, None),
    'save_safetensors_metadata_tensor_name': (1, ANY, None),
    'save_safetensors_empty_map': (0, (0, 0), None),
    'save_safetensors_error_handler_current': (1, ANY, None),
    'any_axes': (2, (2, 2), None), 'mean_axes': (1, (2, 2), None), 'where': (2, (2, 2), None),
    'where_layout': (1, ANY, tuple(range(13)) + tuple(range(20, 33)) + tuple(range(40, 53))),
    'where_strides': (1, ANY, tuple(range(13)) + tuple(range(20, 33)) + tuple(range(40, 53))),
    'where_sum': (1, (2, 2), (0, 1)),
    'where_edge': (0, (0, 0), (0, 1, 2)),
    'arange_edge': (0, (0, 1), (0, 1, 2, 3)),
    'logsumexp_layout': (1, (3, 3), tuple(range(8)) + tuple(range(10, 18)) + tuple(range(20, 28))),
    'random_bits_key': (1, ANY, tuple(k*10 + w for k in range(3) for w in (1, 2, 4))),
    'random_split_default': (1, ANY, (0, 1)), 'random_uniform_bounds': (1, (2, 2), (0, 1)),
    'random_uniform_refusals': (0, (0, 0), None), 'random_randint_bounds': (1, ANY, tuple(range(5))),
    'random_bernoulli': (1, (2, 2), tuple(range(5))), 'random_truncated_normal': (1, (2, 2), (0, 1)),
    'random_gumbel': (1, ANY, None), 'random_laplace': (1, ANY, (0, 1, 2, 3)),
    'random_permutation': (1, ANY, (0, 1, 2)),
    'random_categorical_case': (2, ANY, tuple(range(6)) + tuple(range(10, 16))),
    'searchsorted': (2, (1, 1), tuple(range(8)) + tuple(range(10, 18))),
    'searchsorted_nan': (0, (1, 1), (0, 1)), 'searchsorted_refusals': (0, (0, 0), None),
    'divmod': (2, ANY, tuple(k*20 + i for k in range(3) for i in range(11))),
    'divmod_edge': (0, (0, 0), (0, 1, 2)), 'cross_entropy': (1, (0, 2), tuple(range(7))),
    'cross_entropy_refusals': (0, (0, 0), None),
    'take': (2, (2, 2), None), 'take_axis': (2, (2, 2), None), 'take_along_axis': (2, (2, 2), None),
    'swapaxes': (1, (2, 2), None), 'transpose_axes': (1, (2, 2), None), 'expand_dims': (1, ANY, None),
    'expand_dims_axes': (1, (2, 3), (0, 1)), 'expand_dims_axes_strides': (1, (2, 3), (0, 1, 2)),
    'squeeze_axes': (1, (4, 4), (0, 1, 2)), 'squeeze_axes_strides': (1, (4, 4), (0, 1)),
    'squeeze_axis': (1, (4, 4), (0, 1)), 'broadcast_arrays': (4, (4, 4), tuple(range(10))),
    'tostring': (1, ANY, (0, 1, 2)), 'tostring_scalar': (1, (0, 0), 'dtype'),
    'tostring_empty': (0, (0, 0), (0, 1, 2)), 'default_stream': (0, (0, 0), None),
    'reshape': (1, (2, 2), None), 'broadcast_to': (0, ANY, None), 'as_strided': (1, (2, 2), None),
    'slice': (1, (2, 2), None), 'slice_update': (2, (2, 2), None), 'repeat_axis': (1, ANY, None),
    'tile': (1, (2, 2), None), 'tile_ext': (1, (2, 5), (0, 1, 2, 3, 4)), 'arange': (0, (1, 1), None), 'arange_step': (0, (1, 1), tuple(range(10))),
    'full': (0, ANY, None),
    'ones': (0, ANY, None), 'zeros': (0, ANY, None), 'cummax_axis': (1, (2, 2), None),
    'cumsum_axis': (1, (2, 2), None), 'softmax_axes': (1, (2, 2), None),
    'transpose_add': (1, (2, 2), None), 'transpose_contiguous': (1, (2, 2), None),
    'astype': (1, ANY, 'dtype'), 'copy_ext1': (1, (2, 4), (0, 1, 6)), 'copy_ext2': (2, (2, 4), (2, 3, 4, 5, 7)), 'layer_norm': (1, ANY, None),
    'layer_norm_affine': (3, (2, 2), None), 'layer_norm_ext': (3, (2, 2), (0, 1, 2, 3, 4, 5)), 'topk': (1, ANY, None),
    'topk_axis': (1, (2, 2), None), 'topk_full': (1, (2, 2), (0, 1)), 'sort_stock': (1, (1, 3), (0, 1, 2, 3, 4, 5, 6, 7)), 'split_concat': (1, ANY, None), 'split_stack': (1, ANY, None),
    'concat_mixed': (2, ANY, 'dtype'),
    **{f'mixed_{op}': (2, ANY, 'dtype') for op in ('add', 'multiply', 'floor_divide', 'remainder', 'power',
                                                  'left_shift', 'right_shift')},
    **{f'edges_{op}': (0, (1, 1), None) for op in ('floor_divide', 'remainder', 'power', 'left_shift',
                                                  'right_shift')},
    'fedges_floor_divide': (0, (1, 1), None), 'fedges_remainder': (0, (1, 1), None),
    'fedges_sin': (0, (1, 1), None), 'fedges_cos': (0, (1, 1), None),
    'edges_sin': (0, (1, 1), None), 'edges_cos': (0, (1, 1), None),
    'order_maximum': (0, (1, 1), None), 'order_minimum': (0, (1, 1), None),
    'order_clip': (0, (1, 1), None),
    'order_reduce_minmax': (0, (2, 2), (0, 1)),
    'order_cummax': (0, (2, 2), (0, 1, 2, 3)),
    'order_argmax': (0, (2, 2), None),
    'argmax_stock': (1, (1, 4), (0, 1, 2, 3, 4, 5)),
    'order_sort_op': (0, (2, 2), (0, 1, 2)),
    'order_categorical_nan': (0, (2, 2), None),
    'order_softmax': (0, (2, 2), (0, 1, 2, 3)),
    'bf16_edge_fill': (0, (1, 1), tuple(range(6))),
    'bf16_edge_cast_i32': (0, (1, 1), None),
    'bf16_edge_binary': (0, (1, 1), (0, 2)),
    'bf16_edge_reduce': (0, (2, 2), (2, 3)),
    'view': (1, ANY, None), 'pad': (1, (2, 2), None), 'pad_edge': (1, (2, 3), (0, 1, 2)), 'argpartition_axis': (1, ANY, None), 'partition_axis': (1, ANY, None),
    'partition_flat': (1, ANY, None), 'argpartition_flat': (1, ANY, None),
    'put_along_axis': (2, (2, 2), None), 'scatter_add_axis': (2, (2, 2), None),
    'slice_update_dynamic': (2, (2, 2), None),
    'slice_dynamic': (1, (1, 4), tuple(range(10))),
    'slice_update_dynamic_ext': (2, (1, 4), tuple(range(10))),
    'slice_dynamic_refusals': (2, (2, 2), None),
    'random_bits_default': (1, ANY, (1, 2, 4)), 'random_split': (1, (1, 1), (0, 1)),
    'random_bits': (1, ANY, (1, 2, 4)), 'random_uniform': (1, ANY, None), 'random_normal': (1, ANY, None),
    'random_normal_affine': (1, ANY, None),
    'random_normal_loc_scale': (1, ANY, (0, 1, 2)), 'random_normal_broadcast': (2, (2, 2), (0, 1, 2, 3, 4)),
    'random_normal_refusals': (1, (2, 2), None),
    'random_randint': (1, ANY, None), 'random_categorical': (2, (2, 2), None),
    'random_categorical_shape': (2, (2, 2), None), 'random_categorical_num_samples': (2, (2, 2), None),
    'random_ext_1369': (2, (1, 2), tuple(range(8))),
    'ops_misc_1369': (2, (1, 3), tuple(range(18))),
    'windows_1369': (0, (0, 1), tuple(range(5))),
    'tensor_ops_1369': (2, (2, 3), tuple(range(11))),
    'unique_1369': (0, (2, 2), tuple(range(6))),
    'linalg_cpu_1369': (0, (0, 2), tuple(range(45))),
    'linalg_gpu_1369': (2, (1, 3), tuple(range(18))),
    'linalg_refuse_1369': (1, (0, 0), (0,)),
    'mvnormal_1369': (1, (0, 0), (0, 1)),
    'stock_edges_1369': (0, (0, 0), tuple(range(16))),
    'omlx_suite_1369': (0, (0, 0), tuple(range(18))),
    'c64_shape_1468': (0, (0, 0), tuple(range(29))),
    'gather_mm': (2, (3, 3), None), 'gather_mm_ext': (2, (4, 4), tuple(range(10))),
    'conv1d': (2, (3, 3), None), 'gated_delta': (4, (4, 4), (0, 1)), 'gated_delta_stock': (4, (4, 4), 'int'),
    'segmented_mm': (2, (2, 2), None), 'segmented_mm_ext': (2, (3, 3), tuple(range(6))),
    'block_masked_mm': (2, (2, 2), 'int'), 'block_masked_mm_ext': (2, (4, 4), tuple(range(10))),
    'qqmm': (2, (2, 2), None),
    'gather_qqmm': (2, (3, 3), None), 'gemv': (2, (2, 2), None),
    'matmul_mlx_nt': (2, (2, 2), (3, 7, 17, 37, 64, 128, 256, 4103)),
    'matmul_wide': (2, (3, 3), (37, 515, 4461, 65540)),
    'matmul_mn': (2, (4, 4), tuple(range(10))),
    'addmm_mn': (3, (2, 4), 'int'),
    'addmm_refusal': (3, (2, 2), 'int'),
    'matmul_mlx_nn': (2, (2, 2), (1, 3, 37, 67, 515, 2048, 2051, 4096)),
    'matmul_1d': (2, (4, 4), tuple(range(9))),
    'addmm': (2, (2, 2), None),
    'addmm_1d': (3, (4, 4), tuple(range(11))),
    'matmul_1d_refusals': (1, (1, 1), None),
    'rms_norm': (2, (4, 4), None), 'rms_norm_mlx_w': (2, (2, 4), (5, 6)),
    'rms_norm_mlx_nw': (1, (2, 4), (5, 6)), 'rms_norm_w32': (2, (2, 4), (5, 6)),
    'rms_norm_ext': (2, (2, 2), (0, 1, 2)),
    'compile_hc_act': (1, (2, 2), None), 'compile_hc_tail': (2, (2, 2), None),
    'compile_gdn_g': (3, (3, 3), (0, 1)), 'compile_gdn_g_beta': (4, (3, 3), (0, 1, 2, 3)),
    'compile_swiglu': (2, ANY, None), 'compile_silu': (1, ANY, None), 'compile_softplus': (1, ANY, None),
    'compile_gelu': (1, ANY, None), 'compile_gelu_approx': (1, ANY, None), 'compile_gelu_fast': (1, ANY, None),
    'compile_geglu': (2, ANY, None),
    'compile_relu': (1, (1, 1), None), 'compile_relu2': (1, ANY, None), 'compile_relu6': (1, ANY, None),
    'compile_log_sigmoid': (1, ANY, None), 'compile_softsign': (1, ANY, None),
    'compile_mish': (1, ANY, None), 'compile_hardswish': (1, ANY, None),
    'compile_hard_tanh': (1, ANY, None), 'compile_celu1': (1, ANY, None), 'compile_swiglu_f32': (2, ANY, None),
    'compile_swiglu_oai': (2, ANY, (0, 1, 2)), 'compile_swiglu_oai_edges': (0, (1, 1), (0, 1)),
    'compile_lazy_1369': (1, (1, 4), (0, 1, 2, 3)),
    'complex64_ops_1369': (0, (0, 0), tuple(range(16))),
    'compile_trace_once': (1, ANY, (0, 1, 2)),
    'rope': (1, (4, 4), None), 'rope_dynamic': (1, (4, 4), 'int'),
    'rope_partial': (1, (4, 4), (0, 1)), 'rope_dynamic_partial': (1, (4, 4), (0, 1, 2, 3)),
    'rope_freqs': (1, (4, 4), (0, 1, 2)), 'rope_dynamic_freqs': (1, (4, 4), (0, 1, 2, 3)),
    'reduce_mlx_bf16': (0, (2, 3), (0, 1, 2, 3)),
    'stock_binary_1362': (2, (0, 4), tuple(range(18))),
    'stock_indexing_1369': (2, (1, 4), tuple(range(16))),
    'stock_indexing_refusals': (1, (2, 3), None),
    'softmax_last': (1, ANY, None), 'softmax_shifted': (1, (2, 4), (0, 1)),
    'softmax_multi': (1, (1, 4), (0, 1, 2, 3, 4, 5)),
    'sdpa': (3, (4, 4), None), 'sdpa_masked_sinks': (4, (4, 4), None),
    'sdpa_causal_sinks': (4, (4, 4), None), 'sdpa_gqa': (3, (4, 4), 'int'),
    'sdpa_prefill': (3, (4, 4), 'int'), 'sdpa_window': (3, (4, 4), 'int'),
    'sdpa_masked_vec': (4, (4, 4), (0, 1, 2, 3, 4)), 'sdpa_window_vec': (3, (4, 4), 'int'),
    'sdpa_sinks_gqa': (4, (4, 4), 'int'), 'sdpa_window_sinks': (4, (4, 4), 'int'),
    'sdpa_prefill_masked': (4, (4, 4), 'int'), 'sdpa_unfused_edge': (4, (4, 4), (0, 1)),
    'quantize': (1, (2, 2), (0, 1, 2)),
    'qmm': (2, (2, 2), None), 'gather_qmm': (2, (2, 2), None), 'dequantize': (1, (2, 2), None),
    'gather_qmm_sorted': (2, (3, 3), tuple(range(16))),
    'gather_qmv': (2, (3, 3), tuple(range(13))),
    'gather_qmm_path': (2, (3, 3), 'int'),
    'qmm_b6': (2, (2, 2), (256064, 512064, 2048064, 2048128, 4096064, 10001064)),
    'qmm_b8': (2, (2, 2), (1064, 1128, 32064, 32128, 256064, 256128, 512064, 512128, 544064, 640064, 1000064, 2048064, 2048128, 3584064, 4096064, 8192064, 10001064, 12352064)),
    'qmm_b8_offset': (2, (2, 2), (256064, 2048064, 12352064)),
    'qmm_bf16_t': (2, (2, 2), 'int'),
    'qmm_bf16_t_offset': (2, (2, 2), 'int'),
    'qmm_bf16_n': (2, (2, 2), 'int'),
    'qmm_f32_t': (2, (2, 2), 'int'),
    'qmm_f32_n': (2, (2, 2), 'int'),
    'qmm_f16_t': (2, (2, 2), 'int'),
    'qmm_f16_t_offset': (2, (2, 2), 'int'),
    'qmm_f16_n': (2, (2, 2), 'int'),
    'quantize_bits': (1, (2, 2), QUANT_BITS),
    'dequantize_bits': (1, (2, 2), tuple(q for q in QUANT_BITS if q % 10 == 0)),
    'mxfp_quantize': (1, (2, 2), tuple(range(10))),
    'mxfp_dequantize': (1, (2, 2), tuple(range(8))),
    'mxfp_qmm': (2, (2, 2), tuple(range(15))),
    'mxfp_gather_qmm': (2, (2, 2), (0, 1, 2, 3)),
    'mxfp8_gather_qmm_sorted': (2, (3, 3), tuple(range(12))),
    'mxfp4_gather_qmm_sorted': (2, (3, 5), tuple(range(14))),
    'mxfp_refusals': (1, (2, 2), None),
    'moveaxis': (1, (3, 3), (0, 1, 2)),
    # param: the fixture tensor (st_tensors in parity.c) or the .npy case (npy_cases).
    'load_safetensors': (0, (0, 0), tuple(range(14))), 'load_safetensors_maps': (0, (0, 0), None),
    'load_npy': (0, (0, 0), tuple(range(19))),
}
# The oMLX path's quantized projections: x (M,K) is the row, param is the weight's N.
QMM_N = (1, 32, 64, 256, 512, 640, 2048, 4096, 8192, 12352, 248320)
FORMS.update({f'qmm_{layout}': (2, (2, 2), QMM_N) for layout in ('b8g64', 'b8g128', 'b6g64', 'b3g128')})
FORMS.update({f'dequantize_{layout}': (1, (2, 2), None) for layout in ('b8g64', 'b4g32', 'b6g64')})
FORMS.update({
    'quantize_b3g128': (1, (2, 2), (0, 1, 2)), 'qmm_b4g64': (2, (2, 2), QMM_N),
    'qlinear_b8g64': (3, (2, 2), (8,)), 'linear_bias': (3, (2, 2), (8,)),
    'gather_qmm_canary': (2, (3, 3), (128,)), 'gather_qmm_routes': (2, (3, 3), (1024, 2048)),
    'sdpa_gqa8_causal': (3, (4, 4), (1, 2, 4, 6, 12, 64, 512)),
    'sdpa_gqa4_causal': (3, (4, 4), (1, 12, 1024, 1025, 2048)),
    'sdpa_gqa1_causal': (3, (4, 4), (1025,)),
    'sdpa_gqa8_nocausal': (3, (4, 4), (4, 6, 12)),
    'sdpa_gqa8_masked': (4, (4, 4), (1, 6, 12)),
    'conv1d_dw_k4': (2, (3, 3), (1, 3)),
    'conv1d_spec': (2, (3, 3), tuple(range(14))),
    'sdpa_gqa8_fused_refusal': (3, (4, 4), (32,)),
    'argpartition_last': (1, ANY, (8, 512)), 'put_along_axis_perm': (1, (1, 1), None),
    'take_along_axis_k8': (2, (2, 2), None), 'take_rows': (2, (2, 2), (1, 4, 8192)),
    'subtract_rows': (2, (2, 2), None), 'tile_reps': (1, ANY, (4,)),
    # param: the op, in parity.c's PLE_* order.
    'ple_i64': (0, (1, 3), tuple(range(11))), 'argsort_ties': (1, (1, 1), None),
})
# make() builds host bits for these dtypes, so a dtype cell or an astype target is one of them.
BUILT = [d for d in DTYPES if d != 'complex64']
DECIMAL = re.compile(r'0|[1-9][0-9]*')  # ASCII only, no leading zero: C would read 023 as octal
MAX_SEED, MAX_ELEMENTS = 2**31 - 1, 2**26


def load_table(path=TABLE):
    text = Path(path).read_bytes().decode()  # not read_text(), which turns \r\n into \n
    fail = lambda msg: sys.exit(f'{Path(path).name}: {msg}')
    if '\r' in text or not text.endswith('\n') or '\n\n' in text:
        fail('lines end in \\n, with no \\r and no blank line')
    lines = text[:-1].split('\n')
    if lines[0].split('\t') != COLUMNS:
        fail('the header must be: ' + '\t'.join(COLUMNS))
    source = (here/'parity.c').read_text()
    defined = set(re.findall(r'^static void f_(\w+)\(const row \*r\)', source, re.M))
    defined |= set(re.findall(r'^(?:X?B?|MIXED|EDGE)_FORM\(f_(\w+),', source, re.M))
    if defined | set(GENERIC) != set(FORMS):
        fail(f'FORMS and the forms of parity.c differ: {sorted(set(FORMS) ^ (defined | set(GENERIC)))}')
    rows = []
    for line in lines[1:]:
        row = dict(zip(COLUMNS, line.split('\t')))
        if len(line.split('\t')) != len(COLUMNS) or not all(row.values()):
            fail(f'expected {len(COLUMNS)} non-empty columns: {line!r}')
        rid, form, param = row['id'], row['form'], row['param']
        exports = row['exports'].split('+')
        seeds = [] if row['seeds'] == '-' else row['seeds'].split(',')
        dims = [] if row['shape'] == '-' else row['shape'].split('x')
        if not re.fullmatch(r'[a-z][a-z0-9_]*(\.[a-z0-9_]+)*', rid) or any(r['id'] == rid for r in rows):
            fail(f'{rid}: ids are unique, lowercase, dot-separated words')
        if not set(exports) <= native or len(set(exports)) != len(exports):
            fail(f'{rid}: exports are distinct native exports')
        if form not in FORMS:
            fail(f'{rid}: no form {form} (generic, or f_{form} in parity.c)')
        if not all(DECIMAL.fullmatch(n) for n in seeds + dims) or any(int(s) > MAX_SEED for s in seeds):
            fail(f'{rid}: seeds and dims are decimal integers, seeds at most {MAX_SEED}')
        built = BUILT + ['complex64'] if form == 'fft_1369' else BUILT  # make_fft_input builds complex64 itself
        if row['dtype'] != '-' and row['dtype'] not in built or (row['dtype'] == '-') != (not dims):
            fail(f'{rid}: dtype is one of {BUILT}, and dtype and shape are both - or both set')
        if 0 in map(int, dims) or math.prod(map(int, dims)) > MAX_ELEMENTS:
            fail(f'{rid}: dims are positive, at most {MAX_ELEMENTS} elements')
        count, (low, high), kind = FORMS[form]
        if len(seeds) != count or not low <= len(dims) <= high:
            fail(f'{rid}: form {form} takes {count} seeds and rank {low} to {high}')
        if not (param == '-' if kind is None else param in BUILT if kind == 'dtype'
                else DECIMAL.fullmatch(param) and int(param) <= MAX_SEED if kind == 'int'
                else DECIMAL.fullmatch(param) and int(param) in kind):
            fail(f'{rid}: form {form} takes param {kind or "-"}')
        if form in GENERIC and len(exports) != 1:
            fail(f'{rid}: a {form} row calls one export')
        rows.append(dict(row, exports=exports, seeds=seeds, dims=dims))
    if not rows:
        fail('no cases')
    return rows


def c_value(token):
    return f'MLX_{token.upper()}' if token in DTYPES else '0' if token == '-' else token


def render(rows):
    out = []
    for r in rows:
        head = (f'BEGIN("{r["id"]}",{c_value(r["dtype"])},{len(r["dims"])},'
                f'{{{",".join(r["dims"]) or "0"}}},{{{",".join(r["seeds"]) or "0"}}},{c_value(r["param"])})')
        if r['form'] in GENERIC:
            count, extra, build = GENERIC[r['form']]
            inputs = [f'a{k}' for k in range(count)]
            body = (f'mlx_array {",".join(f"{a}={build}(r,{k})" for k,a in enumerate(inputs))}; '
                    f'RUN({r["exports"][0]}(&y,{",".join(inputs)},{extra}s)); '
                    + ' '.join(f'release({a});' for a in inputs))
        else:
            body = f'f_{r["form"]}(r);'
        out.append(f'{head} {body} END')
    return '\n'.join(out)+'\n'


def require_coverage(covered, total):
    # Keep both the validated baseline and the ratio as the ABI grows.
    if covered < 244 or covered * 100 < total * 95:
        sys.exit(f'Need at least 244 shared exports and >=95% coverage, got {covered}/{total}')


def inventory(rows):
    shared = (here/'values.h').read_text()
    sources = {'stock comparison': shared+(here/'parity.c').read_text()+'\n'+render(rows),
               'ABI smoke': shared+(here.parent/'mlx-abi-smoke.c').read_text(),
               'Metal checks': (here.parent/'metal-inference.c').read_text()}
    lines = ['symbol\ttest_sources\tparity_cases']
    missing = []
    covered = 0
    for name in sorted(native | {'mlx_slice_update_inplace', 'mlx_empty'}):
        tests = [label for label,text in sources.items() if re.search(r'\b'+name+r'\s*\(',text)]
        for suffix in re.findall(r'^    SCALAR\(\w+,(\w+),',sources['ABI smoke'],re.M):
            if name in ('mlx_array_item_'+suffix,'mlx_array_data_'+suffix):
                tests.extend(['stock comparison','ABI smoke'])
        if not tests:
            missing.append(name)
        covered += name in native and 'stock comparison' in tests
        cases = [r['id'] for r in rows if name in r['exports']]
        lines.append(name+'\t'+', '.join(dict.fromkeys(tests))+'\t'+(','.join(cases) or '-'))
    if missing:
        sys.exit('Missing test calls: '+', '.join(missing))
    require_coverage(covered, len(native))
    return '\n'.join(lines)+'\n'


def load_host_dependent(path=HOST_DEPENDENT):
    """Validate the single-owner host-dependent table (`scripts/abi/parity-host-dependent.tsv`).
    Only `kind=gpu_test` rows are permitted (#919 removed all `kind=parity` allowances). Each row
    requires an explicit Apple Silicon chip family (M1..M5), an issue remover (#N), and an exact
    `test "..."` match in src/gpu_tests/."""
    fail = lambda msg: sys.exit(f'{path.name}: {msg}')
    if path.is_symlink() or not path.is_file():
        fail('must be a regular file, not a symlink or missing')
    text = path.read_bytes().decode()
    if '\r' in text or not text.endswith('\n') or '\n\n' in text:
        fail('lines end in \\n, with no \\r and no blank line')
    lines = [line for line in text[:-1].split('\n') if not line.startswith('#')]
    if not lines or lines[0].split('\t') != HOST_DEPENDENT_COLUMNS:
        fail('the header must be: ' + '\t'.join(HOST_DEPENDENT_COLUMNS))
    gpu_test_ids = set()
    for line in lines[1:]:
        parts = line.split('\t')
        if len(parts) != len(HOST_DEPENDENT_COLUMNS) or not all(parts):
            fail(f'expected {len(HOST_DEPENDENT_COLUMNS)} non-empty columns: {line!r}')
        kind, rid, device, remover = parts
        if kind not in ALLOWED_HOST_DEPENDENT_KINDS:
            fail(f'{rid}: unknown kind {kind!r} (expected one of {sorted(ALLOWED_HOST_DEPENDENT_KINDS)})')
        if device != device.strip() or any(c in device for c in '*?[]'):
            fail(f'{rid}: device must be an exact name without surrounding spaces or wildcards: {device!r}')
        if device not in ALLOWED_GPU_TEST_FAMILIES:
            fail(f'{rid}: gpu_test device must name a chip family in {sorted(ALLOWED_GPU_TEST_FAMILIES)}, got {device!r}')
        if not re.fullmatch(r'#[1-9][0-9]*', remover):
            fail(f'{rid}: gpu_test remover must be an issue #N, got {remover!r}')
        if rid in gpu_test_ids:
            fail(f'{rid}: duplicate gpu_test entry')
        module, sep, test_name = rid.partition('.test.')
        mod_parts = module.split('.')
        if not sep or mod_parts[0] != 'gpu_tests' or len(mod_parts) > 2:
            fail(f'{rid}: gpu_test id must start with gpu_tests[.<area>].test.')
        src_path = root / 'src' / ('/'.join(mod_parts) + '.zig')
        if not src_path.is_file() or f'test "{test_name}"' not in src_path.read_text(encoding='utf-8'):
            fail(f'{rid}: gpu_test id does not match a test in {src_path.relative_to(root)}')
        gpu_test_ids.add(rid)
    return gpu_test_ids


LEDGER = here/'parity-known-red.tsv'
LEDGER_COLUMNS = ['id', 'issue', 'quicksilver_sha256']
STOCK_REF = here/'parity-stock-reference.tsv'
STOCK_REF_COLUMNS = ['id', 'issue', 'ref_sha256', 'host_ref']


def parse_ledger(lines, ids):
    """The rows known red on main: id -> (owning issue, quicksilver's output digest). Exactly one
    digest per row: a row whose quicksilver bytes differ by host is not deterministic, so it stays
    a real failure and cannot be listed. Lines starting with '#' are comments. This is the one
    parser of the ledger; load_ledger() adds the file rules."""
    for line in lines:
        if '\r' in line or not line:
            sys.exit(f'{LEDGER.name}: lines end in \\n, with no \\r and no blank line')
    lines = [line for line in lines if not line.startswith('#')]
    if not lines or lines[0].split('\t') != LEDGER_COLUMNS:
        sys.exit(f'{LEDGER.name}: the header must be: ' + '\t'.join(LEDGER_COLUMNS))
    ledger = {}
    for line in lines[1:]:
        cols = line.split('\t')
        if len(cols) == 3 and ',' in cols[2]:
            sys.exit(f'{LEDGER.name}: one digest per row; a host-dependent row cannot be listed: {line!r}')
        if (len(cols) != 3 or cols[0] in ledger or not re.fullmatch(r'#[1-9][0-9]*', cols[1])
                or not re.fullmatch(r'[0-9a-f]{64}', cols[2])):
            sys.exit(f'{LEDGER.name}: expected a new id, an issue #N and one sha256 digest: {line!r}')
        ledger[cols[0]] = (cols[1], cols[2])
    if set(ledger) - set(ids):
        sys.exit(f'{LEDGER.name}: ids not in the table: {sorted(set(ledger) - set(ids))}')
    return ledger


def load_ledger(ids, path=LEDGER):
    """parse_ledger() on the ledger file: a regular file (not a symlink), every line ending in \\n."""
    if path.is_symlink() or not path.is_file():
        sys.exit(f'{path.name}: must be a regular file, not a symlink or missing')
    text = path.read_bytes().decode()
    if not text.endswith('\n'):
        sys.exit(f'{path.name}: lines end in \\n, with no \\r and no blank line')
    return parse_ledger(text[:-1].split('\n'), ids)


def parse_stock_reference(lines, ids, ledger_ids=()):
    """Host-computed ground-truth sha256 digests for rows where stock MLX itself can be wrong on
    some chips: id -> (issue, ref_sha256, host_ref). No device list and no tolerance: if stock
    equals ref_sha256 the row is compared strictly as usual; if stock differs from ref_sha256,
    stock is broken on this chip and the row is reported as 'stock wrong here' (never as passed).
    Every entry must name a `host:...` computation and cannot overlap parity-known-red.tsv."""
    for line in lines:
        if '\r' in line or not line:
            sys.exit(f'{STOCK_REF.name}: lines end in \\n, with no \\r and no blank line')
    lines = [line for line in lines if not line.startswith('#')]
    if not lines or lines[0].split('\t') != STOCK_REF_COLUMNS:
        sys.exit(f'{STOCK_REF.name}: the header must be: ' + '\t'.join(STOCK_REF_COLUMNS))
    refs = {}
    for line in lines[1:]:
        cols = line.split('\t')
        if len(cols) == 4 and ',' in cols[2]:
            sys.exit(f'{STOCK_REF.name}: one host sha256 per row: {line!r}')
        if (len(cols) != 4 or cols[0] in refs or not re.fullmatch(r'#[1-9][0-9]*', cols[1])
                or not re.fullmatch(r'[0-9a-f]{64}', cols[2])
                or not cols[3].startswith('host:') or len(cols[3]) <= len('host:')):
            sys.exit(f'{STOCK_REF.name}: expected a new id, issue #N, one sha256 and host:<ref>: {line!r}')
        refs[cols[0]] = (cols[1], cols[2], cols[3])
    if set(refs) - set(ids):
        sys.exit(f'{STOCK_REF.name}: ids not in the table: {sorted(set(refs) - set(ids))}')
    overlap = sorted(set(refs) & set(ledger_ids))
    if overlap:
        sys.exit(f'{STOCK_REF.name}: ids overlap {LEDGER.name}: {overlap}')
    return refs


def load_stock_reference(ids, ledger_ids=(), path=STOCK_REF):
    """parse_stock_reference() on the stock-reference file: regular file, LF only, ends in \\n."""
    if path.is_symlink() or not path.is_file():
        sys.exit(f'{path.name}: must be a regular file, not a symlink or missing')
    text = path.read_bytes().decode()
    if not text.endswith('\n'):
        sys.exit(f'{path.name}: lines end in \\n, with no \\r and no blank line')
    return parse_stock_reference(text[:-1].split('\n'), ids, ledger_ids=ledger_ids)


def digest(output):
    """A provider's output for one row, metadata included, as a sha256 hex digest."""
    meta, data = output
    return hashlib.sha256(meta.encode() + b'\0' + data).hexdigest()


def apply_stock_reference(failed, ref, actual, stock_ref):
    """Check listed rows against their host-computed ground-truth sha256.
    - Stock == ref_sha256: keep in strict comparison as today (differs -> problem).
    - Stock != ref_sha256: only when both providers returned matching non-empty metadata and byte
      length without refusal (i.e. a byte comparison, never a refusal or metadata/length mismatch),
      report the row as 'stock wrong here' (never counted as passed/identical) and exclude it from
      strict_failed. Any refusal, wrong shape/dtype, or wrong length stays a hard failure."""
    stock_wrong = []
    stock_wrong_ids = set()
    for name, (issue, want_sha, _host_ref) in stock_ref.items():
        if name not in ref or name not in actual:
            continue
        ref_meta, ref_data = ref[name]
        qs_meta, qs_data = actual[name]
        if 'error' in (ref_meta, qs_meta) or ref_meta != qs_meta or len(ref_data) != len(qs_data) or not ref_data:
            continue
        stock_sha = digest(ref[name])
        if stock_sha != want_sha:
            qs_sha = digest(actual[name])
            stock_wrong.append((name, issue, want_sha, stock_sha, qs_sha))
            stock_wrong_ids.add(name)
    strict_failed = [(name, msg) for name, msg in failed if name not in stock_wrong_ids]
    return stock_wrong, strict_failed


def apply_ledger(failed, actual, ledger):
    """The run's verdict after the ledger: (known red rows, problems). A ledger row must fail with
    its recorded quicksilver digest; it may not pass or change bytes, and no other row may fail.
    The fix that turns a row green deletes its entry in the same PR."""
    known, problems = [], []
    failing = dict(failed)
    for name, message in failed:
        got = digest(actual[name])
        if name not in ledger:
            problems.append((name, f'{message} (quicksilver sha256 {got})'))
        elif got != ledger[name][1]:
            problems.append((name, f'known red ({ledger[name][0]}) but its bytes changed: {message} '
                                   f'(quicksilver sha256 {got})'))
        else:
            known.append((name, ledger[name][0]))
    for name, (issue, _) in ledger.items():
        if name not in failing:
            problems.append((name, f'known red ({issue}) but identical now: delete its ledger entry'))
    return known, problems


def load_smoke(ids, path=SMOKE):
    """Validate and return the fixed PR smoke row IDs (scripts/abi/parity-smoke.tsv)."""
    fail = lambda msg: sys.exit(f'{path.name}: {msg}')
    if path.is_symlink() or not path.is_file():
        fail('must be a regular file, not a symlink or missing')
    text = path.read_bytes().decode()
    if '\r' in text or not text.endswith('\n') or '\n\n' in text:
        fail('lines end in \\n, with no \\r and no blank line')
    lines = [line for line in text[:-1].split('\n') if not line.startswith('#')]
    if not lines or lines[0] != 'id':
        fail('the header must be: id')
    id_set = set(ids)
    smoke = []
    seen = set()
    for line in lines[1:]:
        if '\t' in line or not line or line != line.strip():
            fail(f'expected one bare row id per line: {line!r}')
        if line in seen:
            fail(f'duplicate smoke row id: {line}')
        if line not in id_set:
            fail(f'smoke row id not in parity-cases.tsv: {line}')
        seen.add(line)
        smoke.append(line)
    if not smoke:
        fail('smoke table has no rows')
    return smoke


def select_scoped_rows(all_rows, smoke_ids, scope_exports, scope_row_ids):
    """Filter parity rows to smoke union exports union explicit row IDs (preserving table order)."""
    all_id_set = {r['id'] for r in all_rows}
    bad_rows = sorted(set(scope_row_ids) - all_id_set)
    if bad_rows:
        sys.exit(f'scoped parity: unknown --scope-rows ids: {bad_rows}')
    bad_exports = sorted(set(scope_exports) - native)
    if bad_exports:
        sys.exit(f'scoped parity: unknown --scope-exports symbols: {bad_exports}')
    want_ids = set(smoke_ids) | set(scope_row_ids)
    want_exports = set(scope_exports)
    selected = [r for r in all_rows if r['id'] in want_ids or (want_exports and (set(r['exports']) & want_exports))]
    if not selected:
        sys.exit('scoped parity: selected 0 rows')
    return selected


def run_verdict(failed, actual, ledger, total_cases=None, ref=None, stock_ref=None, chip='unknown'):
    """The run's report lines and exit status. Stock-reference rows where stock differs from the
    host-computed ground truth are reported as 'stock wrong here' (never counted as identical).
    All other rows are judged strictly by compare() and the ledger."""
    stock_wrong, strict_failed = apply_stock_reference(failed, ref or {}, actual, stock_ref or {})
    known, problems = apply_ledger(strict_failed, actual, ledger)
    lines = []
    for name, issue, want_sha, stock_sha, qs_sha in stock_wrong:
        tag = 'stock wrong here' if qs_sha == want_sha else 'stock wrong, ours wrong too'
        lines.append(
            f'{name} {tag} ({issue}, chip={chip}): expected host sha256 {want_sha}, '
            f'stock sha256 {stock_sha}, quicksilver sha256 {qs_sha}'
        )
    lines += [f'{name} known red ({issue}), bytes as recorded' for name, issue in known]
    lines += [f'{name} {message}' for name, message in problems]
    wrong_part = f'{len(stock_wrong)} stock wrong here; ' if stock_wrong else ''
    counts = f'{wrong_part}{len(known)} known red; {len(problems)} problems'
    n_cases = len(ids) if total_cases is None else total_cases
    identical = n_cases - len(stock_wrong) - len(strict_failed)
    return lines + [f'{identical} of {n_cases} identical cases; {counts}'], bool(problems)


rows = load_table()
ids = [r['id'] for r in rows]
ledger = load_ledger(ids)
stock_reference = load_stock_reference(ids, ledger_ids=ledger)
smoke_ids = load_smoke(ids)
load_host_dependent()


def _extract_zig_fn_body(src, start):
    """Extract the brace-balanced body of a Zig `pub fn` starting at `start` (skipping comments/strings)."""
    i, n, depth, in_body = start, len(src), 0, False
    while i < n:
        c = src[i]
        if c == '/' and i + 1 < n and src[i + 1] == '/':
            nl = src.find('\n', i)
            i = n if nl == -1 else nl + 1
            continue
        if c == '\\' and i + 1 < n and src[i + 1] == '\\':
            nl = src.find('\n', i)
            i = n if nl == -1 else nl + 1
            continue
        if c == '"' or c == "'":
            q = c
            i += 1
            while i < n:
                if src[i] == '\\':
                    i += 2
                    continue
                if src[i] == q:
                    i += 1
                    break
                i += 1
            continue
        if c == '{':
            depth += 1
            in_body = True
        elif c == '}':
            depth -= 1
            if in_body and depth == 0:
                return src[start:i + 1]
        i += 1
    return src[start:]


def _mlx_zig_exported_bodies(mlx_zig_path=None):
    src = (Path(mlx_zig_path) if mlx_zig_path is not None else (root/'src/mlx_compat/mlx.zig')).read_text()
    bodies = {}
    for m in re.finditer(r'(?m)^pub fn (mlx_\w+)\(', src):
        bodies[m.group(1)] = _extract_zig_fn_body(src, m.start())
    return bodies


_F64_CREATOR_MARKERS = (
    'allocHostF64Box(', 'allocHostF64BoxWithLayout(',
    'mlx_array_new_double(', 'mlx_linspace_endpoint(',
)


_VIEW_MARKERS = (
    'makeViewBox', 'mlx_transpose_axes(', 'mlx_transpose(', 'mlx_reshape(',
    'mlx_slice(', 'mlx_squeeze_axes(', 'mlx_expand_dims_axes(', 'mlx_broadcast_to(',
    'mlx_as_strided(', 'mlx_flatten(', 'mlx_swapaxes(', 'mlx_moveaxis(', 'mlx_unflatten(',
)
_COMPUTE_MARKERS = (
    'encode', 'ext.ops.', 'allocOutputBox', 'castBox', 'quantAdmit',
    'mlx_sort_', 'mlx_concatenate_', 'mlx_sum_', 'mlx_mean_', 'mlx_logsumexp',
    'mlx_cumprod_', 'mlx_cummin_', 'mlx_logcumsumexp_', 'mlx_softmax_', 'mlx_take_', 'mlx_gather', 'mlx_maximum',
    'mlx_minimum', 'mlx_fast_', 'mlx_random_', 'mlx_matmul', 'mlx_addmm',
    'mlx_topk', 'mlx_clip', 'mlx_median', 'mlx_repeat', 'mlx_tile',
    'mlx_scatter', 'mlx_put_along', 'mlx_where', 'mlx_block_masked',
    'mlx_quantized_matmul', 'mlx_dequantize', 'mlx_quantize', 'mlx_conv1d',
    'mlx_segmented_mm', 'mlx_qqmm', 'mlx_cumsum', 'mlx_cummax', 'runScan(', 'mlx_arg',
    'mlx_multiply(', 'mlx_roll_axes(',
    'mlx_subtract(',
    'LoadMapping', 'loadSafetensorsFrom', 'runStock', 'runArgReduce',
)


def check_host_f64_ops(table_rows, tsv_path=None, mlx_zig_path=None, check_class_completeness=True):
    """Cross-check `src/mlx_compat/host_f64_ops.tsv` against exports, view/meta/io classes, and `f64.*` parity rows."""
    tsv_path = Path(tsv_path) if tsv_path is not None else (root/'src/mlx_compat/host_f64_ops.tsv')
    if tsv_path.is_symlink() or not tsv_path.is_file():
        sys.exit(f'{tsv_path}: must exist as a regular file')
    raw = tsv_path.read_bytes()
    if b'\r' in raw or not raw.endswith(b'\n'):
        sys.exit(f'{tsv_path}: must use LF line endings and end with a newline')
    data_lines = [l for l in raw.decode('utf-8').splitlines() if l and not l.startswith('#')]
    if not data_lines or data_lines[0] != 'op\tcategory\tparity_gate':
        sys.exit(f'{tsv_path}: header must be op\\tcategory\\tparity_gate')
    internal_non_exports = {'mlx_pad_scalar', '_mlx_array_is_available', '_mlx_array_is_row_contiguous', 'mlx_array_data_raw'}
    # Internal logicalBoxFromArr key -> public MLX-C export exercised by f64.* parity rows.
    alias_to_export = {'mlx_pad_scalar': 'mlx_pad'}
    seen = set()
    categories = {}
    f64_stream_ops = set()
    required_f64_exports = set()
    for line in data_lines[1:]:
        cols = line.split('\t')
        if len(cols) != 3 or any(not c for c in cols):
            sys.exit(f'{tsv_path}: malformed row {line!r}')
        op, cat, gate = cols
        if op in seen:
            sys.exit(f'{tsv_path}: duplicate op {op}')
        seen.add(op)
        categories[op] = cat
        if op not in native and op not in internal_non_exports:
            sys.exit(f'{tsv_path}: op {op} is not a native export in src/mlx_compat/exports.zig')
        if gate not in {'host', 'f64', 'f64_stream'}:
            sys.exit(f'{tsv_path}: unknown parity_gate {gate!r} for {op}')
        if gate == 'host':
            if op not in internal_non_exports:
                sys.exit(f'{tsv_path}: exported op {op} cannot use parity_gate=host; require f64 or f64_stream parity row')
            continue
        mapped_op = alias_to_export.get(op, op)
        required_f64_exports.add(mapped_op)
        if gate == 'f64_stream':
            f64_stream_ops.add(mapped_op)
    if check_class_completeness:
        bodies = _mlx_zig_exported_bodies(mlx_zig_path)
        required_views = {
            name for name in native
            if any(k in bodies.get(name, '') for k in _VIEW_MARKERS)
            and not any(k in bodies.get(name, '') for k in _COMPUTE_MARKERS)
        }
        required_meta_and_io = {
            name for name in native
            if name in {'mlx_array_dim', 'mlx_array_dtype', 'mlx_array_ndim', 'mlx_array_size',
                        'mlx_array_itemsize', 'mlx_array_nbytes', 'mlx_array_shape',
                        'mlx_array_strides', 'mlx_array_tostring', 'mlx_array_set_data', 'mlx_load'}
            or name.startswith('mlx_array_item_')
        }
        required_creators = {
            name for name in native
            if any(k in bodies.get(name, '') for k in _F64_CREATOR_MARKERS)
            or ('mlx_array_new_data(' in bodies.get(name, '') and '.float64' in bodies.get(name, ''))
        }
        missing_creators = sorted(required_creators - seen)
        if missing_creators:
            sys.exit(f'{tsv_path}: float64 creator ops missing from host_f64_ops.tsv: {missing_creators}')
        missing_class = sorted((required_views | required_meta_and_io) - seen)
        if missing_class:
            sys.exit(f'{tsv_path}: view/meta/io ops missing from host_f64_ops.tsv: {missing_class}')
        non_stream_views = sorted((required_views | {'mlx_load'}) - f64_stream_ops)
        if non_stream_views:
            sys.exit(f'{tsv_path}: view/io ops must use parity_gate=f64_stream: {non_stream_views}')
        view_using_device_box = sorted(
            name for name in required_views
            if 'deviceBoxFromArr(' in bodies.get(name, '')
        )
        if view_using_device_box:
            sys.exit(f'{tsv_path}: view ops must use logicalBoxFromArr, not deviceBoxFromArr: {view_using_device_box}')
    f64_rows = [r for r in table_rows if r['id'].startswith('f64.')]
    refusal_exports = set()
    cpu_f64_exports = set()
    for r in f64_rows:
        if r['form'] == 'f64_gpu_refusals':
            refusal_exports.update(r['exports'])
        elif r['form'] != 'f64_device_refusals':
            cpu_f64_exports.update(r['exports'])
    missing_refusal = sorted(f64_stream_ops - refusal_exports)
    if missing_refusal:
        sys.exit(f'{tsv_path}: f64_stream ops missing from f64_gpu_refusals: {missing_refusal}')
    covered_f64 = cpu_f64_exports | SCAFFOLD | {'mlx_array_data_float64'}
    missing_cpu = sorted(required_f64_exports - covered_f64)
    if missing_cpu:
        sys.exit(f'{tsv_path}: host_f64_ops entries missing from CPU f64 parity rows: {missing_cpu}')


def records(stream):
    """Each output on a provider's binary stdout as (row id, dtype and shape, bytes): a line
    'id meta count' and then count raw bytes. meta is 'error' for a call the provider refused."""
    while header := stream.readline():
        name, meta, count = header.decode().split()  # a ValueError marks a broken stream
        data = stream.read(int(count))
        if len(data) != int(count):
            raise ValueError(f'{name}: {len(data)} of {count} output bytes')
        yield name, meta, data


def parse(provider, stdout, stderr, active_rows=None):
    """One provider's run: its output per row, the exports it reached and its device. stdout is
    its records(). Exits on a broken run: other than one device, rows missing, extra or out of
    table order, a row that reaches other exports than it lists, or a row whose cells differ from
    what it used."""
    check_rows = rows if active_rows is None else active_rows
    check_ids = [r['id'] for r in check_rows]
    outputs={}
    for name,meta,data in stdout:
        if name in outputs:
            sys.exit(f'{provider}: {name} has two outputs')
        outputs[name]=(meta,data)
    # Each traced export and input belongs to the CASE line before it.
    traced, inputs, devices, current = {}, {}, [], None
    for line in stderr.splitlines():
        if line == 'CASES END':
            current = None
        elif line.startswith('CASE '):
            current = line[5:]
            traced[current], inputs[current] = set(), []
        elif line.startswith('TRACE ') and current:
            traced[current].add(line[6:])
        elif line.startswith('INPUT ') and current:
            inputs[current].append(line[6:])
        elif line.startswith('DEVICE '):
            devices.append(line[7:])
    reached = {line[6:] for line in stderr.splitlines() if line.startswith('TRACE ')}
    if len(devices) != 1:
        sys.exit(f'{provider} reported {len(devices)} devices')
    if list(traced) != check_ids or list(outputs) != check_ids:
        missing = [i for i in check_ids if i not in outputs]
        sys.exit(f'{provider}: rows without output {missing}, outputs not in the table '
                 f'{sorted(set(outputs) - set(check_ids))}, case order {list(traced) == check_ids}')
    for r in check_rows:
        got = traced[r['id']] & native
        listed = set(r['exports'])
        # A refused call ends its row early, so the row may not reach every export it lists.
        refused = outputs[r['id']][0] == 'error'
        if not (listed <= got or refused) or {n for n in got - listed if not scaffold(n)}:
            sys.exit(f'{provider}: {r["id"]} lists {"+".join(r["exports"])} but reaches '
                     f'{"+".join(sorted(n for n in got if not scaffold(n)))}')
        # The dtype and shape cells name the row's first table input, or the output of a form
        # that takes none; '-' means the form uses neither. A refused row has no output to check,
        # so only its INPUT lines are.
        listed = '-' if r['dtype'] == '-' else ','.join([str(DTYPES.index(r['dtype']))] + r['dims'])
        used = inputs[r['id']][0] if inputs[r['id']] else outputs[r['id']][0]
        if refused and not inputs[r['id']]:
            continue
        if listed != '-' and listed != used or listed == '-' and inputs[r['id']]:
            sys.exit(f'{provider}: {r["id"]} lists dtype,shape {listed} but uses {used}')
    return outputs, reached & native, devices[0]


def build(tmp,inc,lib,provider,defines=(),tag=''):
    binary=tmp/(provider+tag+''.join(defines))
    old='window_size' not in (inc/'mlx/c/fast.h').read_text()
    subprocess.run(['clang','-std=c11',*(['-DOLD_SDPA'] if old else []),*defines,'-I'+str(inc),'-I'+str(tmp),
                    str(here/'parity.c'),'-L'+str(lib),'-l'+provider,'-Wl,-rpath,'+str(lib),'-o',str(binary)],check=True)
    return binary


def run(binary, provider, env, active_rows=None):
    # Outputs at served shapes reach 128 MB per row: read them as they arrive. stderr goes to a
    # file so neither pipe blocks the other.
    with tempfile.TemporaryFile('w+') as err:
        with subprocess.Popen([binary],env=env,stdout=subprocess.PIPE,stderr=err) as p:
            try:
                out, broken = list(records(p.stdout)), False
            except ValueError:
                out, broken = None, True
                p.stdout.read()
        err.seek(0)
        stderr = err.read()
    if p.returncode or broken:
        sys.exit(provider+' failed: '+stderr[-700:])
    return parse(provider, out, stderr, active_rows=active_rows)


def host_hw_info():
    """Return (cpu_brand, gpu_family, gpu_arch) for parity logs without hostnames."""
    cpu_brand = platform.processor() or 'unknown'
    gpu_family = 'unknown'
    gpu_arch = 'unknown'
    if sys.platform == 'darwin':
        try:
            out = subprocess.check_output(['sysctl', '-n', 'machdep.cpu.brand_string'], text=True).strip()
            if out:
                cpu_brand = out
        except Exception:
            pass
        try:
            objc = ctypes.cdll.LoadLibrary('/usr/lib/libobjc.A.dylib')
            metal = ctypes.cdll.LoadLibrary('/System/Library/Frameworks/Metal.framework/Metal')
            metal.MTLCreateSystemDefaultDevice.restype = ctypes.c_void_p
            objc.sel_registerName.argtypes = [ctypes.c_char_p]
            objc.sel_registerName.restype = ctypes.c_void_p
            msg_id = ctypes.CFUNCTYPE(ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p)(('objc_msgSend', objc))
            msg_cstr = ctypes.CFUNCTYPE(ctypes.c_char_p, ctypes.c_void_p, ctypes.c_void_p)(('objc_msgSend', objc))
            msg_bool = ctypes.CFUNCTYPE(ctypes.c_bool, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_long)(('objc_msgSend', objc))
            dev = metal.MTLCreateSystemDefaultDevice()
            if dev:
                sel_utf8 = objc.sel_registerName(b'UTF8String')
                sel_name = objc.sel_registerName(b'name')
                sel_arch = objc.sel_registerName(b'architecture')
                sel_supports = objc.sel_registerName(b'supportsFamily:')
                arch_obj = msg_id(dev, sel_arch)
                if arch_obj:
                    raw_arch = msg_cstr(msg_id(arch_obj, sel_name), sel_utf8)
                    if raw_arch:
                        gpu_arch = raw_arch.decode('utf-8', errors='replace')
                for n in range(12, 0, -1):
                    if msg_bool(dev, sel_supports, 1000 + n):
                        gpu_family = f'Apple{n}'
                        break
        except Exception:
            pass
    return cpu_brand, gpu_family, gpu_arch


def first_diff(meta, ref, got):
    """The first differing element: its flat index and both bit patterns (little-endian bytes as
    one hex word), so a reader can decode the two values."""
    size = ITEM_BYTES[int(meta.split(',')[0])]
    i = next(k for k,(a,b) in enumerate(zip(ref,got)) if a!=b) // size
    word = lambda data: data[i*size:(i+1)*size][::-1].hex()
    return f'element {i}: mlx 0x{word(ref)} quicksilver 0x{word(got)}'


def compare(ref, actual, stock_device, native_device, active_ids=None):
    """Rows that differ, as a list of (id, message). Dtype, shape, length and bytes must match."""
    if stock_device != native_device:
        sys.exit('The providers ran on different devices, so their bytes are not comparable')
    check_ids = ids if active_ids is None else active_ids
    failed = []
    for name in check_ids:
        (meta, data), (shape, values) = ref[name], actual[name]
        if 'error' in (meta, shape):
            who = ' and '.join(p for p, m in (('mlx', meta), ('quicksilver', shape)) if m == 'error')
            failed.append((name, f'{who} refused the call'))
        elif meta != shape or len(values) != len(data) or not data:
            failed.append((name, f'metadata mismatch {meta} {shape}, {len(data)} and {len(values)} bytes'))
        elif data != values:
            delta = [i for i, (a, b) in enumerate(zip(data, values)) if a != b]
            detail = f'{len(delta)} of {len(data)} bytes differ, first at {first_diff(meta, data, values)}'
            failed.append((name, detail))
    return failed


def selftest():
    """Every guard of parse(), compare() and load_host_dependent() on fabricated provider output,
    so each one is tested without a GPU: each broken run must fail with that guard's message."""
    def fake(order=rows, device='Fake GPU'):
        out, err = [], [f'DEVICE {device}']
        for r in order:
            meta = ','.join([str(DTYPES.index(r['dtype']))] + r['dims']) if r['dtype'] != '-' else '7,1'
            err += [f'CASE {r["id"]}'] + ([f'INPUT {meta}'] if r['dtype'] != '-' else [])
            err += [f'TRACE {e}' for e in r['exports']]
            out.append(f'{r["id"]} {meta} 00 01')
        return out, err + ['CASES END']
    good = fake()
    def stream(lines):
        """The binary stdout records() reads, from 'id meta hex...' lines."""
        out = b''
        for line in lines:
            name, meta, *data = line.split()
            body = bytes.fromhex(''.join(data))
            out += f'{name} {meta} {len(body)}\n'.encode() + body
        return io.BytesIO(out)
    def verdict(native, base=good):
        try:
            ref, _, ref_device = parse('mlxc', records(stream(base[0])), '\n'.join(base[1]))
            got, _, got_device = parse('quicksilver', records(stream(native[0])), '\n'.join(native[1]))
            failed = compare(ref, got, ref_device, got_device)
            return ' '.join(message for _, message in failed)
        except SystemExit as exit:
            return str(exit)
        except Exception as error:  # a guard that crashes instead of failing with its message
            return f'{type(error).__name__}: {error}'
    if rows[0]['dtype'] == '-':
        sys.exit('selftest: the first table row must take a table input')
    first, line0 = rows[0]['id'], good[0][0]
    meta0 = line0.split()[1]
    swap = lambda lines, old, new: [new if line == old else line for line in lines]
    extra = next(n for n in sorted(native) if not scaffold(n) and n not in rows[0]['exports'])
    # The first row refused before it reached its exports: no TRACE lines before the second row.
    second = good[1].index(f'CASE {rows[1]["id"]}')
    untraced = [line for k, line in enumerate(good[1]) if k >= second or not line.startswith('TRACE ')]
    # ... and before it read a table input, as a form that takes none would.
    bare = [line for k, line in enumerate(good[1]) if k >= second or not line.startswith(('TRACE ', 'INPUT '))]
    for name, native_run, message in [
        ('identical runs', good, ''),
        ('two DEVICE lines', (good[0], good[1] + ['DEVICE Fake GPU']), 'reported 2 devices'),
        ('devices that differ', fake(device='Other GPU'), 'different devices'),
        ('reordered cases', fake([rows[1], rows[0]] + rows[2:]), 'case order False'),
        ('an extra output', (good[0] + ['extra.row 7,1 00'], good[1]), 'outputs not in the table'),
        ('a missing output', (good[0][1:], good[1]), f"rows without output ['{first}']"),
        ('two outputs for a row', (good[0] + [line0], good[1]), 'has two outputs'),
        ('a metadata mismatch with equal bytes', (swap(good[0], line0, f'{first} {meta0},9 00 01'), good[1]),
         'metadata mismatch'),
        ('a length mismatch', (swap(good[0], line0, line0 + ' 02'), good[1]), 'metadata mismatch'),
        ('a byte mismatch', (swap(good[0], line0, f'{first} {meta0} 00 02'), good[1]), '1 of 2 bytes differ'),
        ('an export-list mismatch', (good[0], swap(good[1], f'CASE {first}', f'CASE {first}\nTRACE {extra}')),
         'but reaches'),
        ('a cell mismatch', (good[0], swap(good[1], f'INPUT {meta0}', 'INPUT 10,99')), 'lists dtype,shape'),
        ('a refused call', (swap(good[0], line0, f'{first} error'), untraced), 'quicksilver refused the call'),
        ('a refused call before any input', (swap(good[0], line0, f'{first} error'), bare),
         'quicksilver refused the call'),
    ]:
        result = verdict(native_run)
        if message not in result or not message and result:
            sys.exit(f'selftest {name}: expected {message!r}, got {result!r}')
        print(f'selftest {name}: ' + (f'caught: {result}' if message else 'pass'))

    hw = host_hw_info()
    if len(hw) != 3 or not all(isinstance(x, str) and x for x in hw):
        sys.exit(f'selftest host_hw_info: invalid result {hw!r}')
    print(f'selftest host_hw_info: pass ({hw[0]}, {hw[1]}, {hw[2]})')

    # Parser guards for load_host_dependent(): kind=gpu_test stays validated; kind=parity is refused.
    if not load_host_dependent():
        sys.exit('selftest checked-in host-dependent table has no gpu_test entries')
    with tempfile.TemporaryDirectory() as tmpdir:
        td = Path(tmpdir)
        hdr = '# Host-dependent allowances.\nkind\tid\tdevice\tremover\n'
        valid_gpu_test = 'gpu_tests.sdpa.test.gpu: #667 qs_elem_slice5b layer_norm (qs_ln_f32, qs_ln_f16, qs_ln_bf16, affine + null weight/bias) bit-exact vs Stock MLX 0.33.0'
        empty_p = td/'empty.tsv'
        empty_p.write_bytes(hdr.encode())
        if load_host_dependent(empty_p) != set():
            sys.exit('selftest empty host-dependent table: expected empty set')
        print('selftest empty host-dependent table: pass')

        gpu_only_p = td/'gpu_only.tsv'
        gpu_only_p.write_bytes((hdr + f'gpu_test\t{valid_gpu_test}\tM5\t#667\n').encode())
        if load_host_dependent(gpu_only_p) != {valid_gpu_test}:
            sys.exit('selftest valid gpu_test row did not parse')
        print('selftest valid gpu_test row: pass')

        bad_cases = [
            ('removed parity kind', hdr + 'parity\tmlx_log2\tApple Paravirtual device\t#919\n', "unknown kind 'parity'"),
            ('unknown kind', hdr + f'other\t{valid_gpu_test}\tM5\t#667\n', 'unknown kind'),
            ('wildcard device', hdr + f'gpu_test\t{valid_gpu_test}\tM*\t#667\n', 'wildcards'),
            ('padded device', hdr + f'gpu_test\t{valid_gpu_test}\t M5 \t#667\n', 'surrounding spaces'),
            ('gpu_test non-family device', hdr + f'gpu_test\t{valid_gpu_test}\tnot-paravirtual\t#667\n', 'gpu_test device must name a chip family'),
            ('gpu_test paravirtual device', hdr + f'gpu_test\t{valid_gpu_test}\tApple Paravirtual device\t#667\n', 'gpu_test device must name a chip family'),
            ('gpu_test bad remover', hdr + f'gpu_test\t{valid_gpu_test}\tM5\t667\n', 'gpu_test remover must be an issue #N'),
            ('gpu_test unknown test', hdr + 'gpu_test\tgpu_tests.sdpa.test.does_not_exist\tM5\t#667\n', 'does not match a test'),
            ('gpu_test duplicate', hdr + f'gpu_test\t{valid_gpu_test}\tM5\t#667\ngpu_test\t{valid_gpu_test}\tM5\t#667\n', 'duplicate gpu_test entry'),
            ('crlf', (hdr + f'gpu_test\t{valid_gpu_test}\tM5\t#667\n').replace('\n', '\r\n'), 'no \\r'),
            ('wrong header', 'id\tdevice\tremover\n', 'the header must be'),
            ('wrong column count', hdr + f'gpu_test\t{valid_gpu_test}\tM5\n', 'expected 4 non-empty columns'),
            ('empty column', hdr + f'gpu_test\t{valid_gpu_test}\t\t#667\n', 'expected 4 non-empty columns'),
            ('blank line', hdr + '\n' + f'gpu_test\t{valid_gpu_test}\tM5\t#667\n', 'no blank line'),
        ]
        for label, content, expect in bad_cases:
            p = td/(label.replace(' ', '_') + '.tsv')
            p.write_bytes(content.encode())
            try:
                load_host_dependent(p)
            except SystemExit as exc:
                if expect not in str(exc):
                    sys.exit(f'selftest parser {label}: expected {expect!r}, got {str(exc)!r}')
                print(f'selftest parser {label}: caught: {exc}')
            else:
                sys.exit(f'selftest parser {label}: accepted invalid table')
        for label, target in [('symlink', td/'link.tsv'), ('missing file', td/'missing.tsv')]:
            if label == 'symlink':
                target.symlink_to(empty_p)
            try:
                load_host_dependent(target)
            except SystemExit as exc:
                if 'not a symlink or missing' not in str(exc):
                    sys.exit(f'selftest parser {label}: unexpected {str(exc)!r}')
                print(f'selftest parser {label}: caught: {exc}')
            else:
                sys.exit(f'selftest parser {label}: accepted {label}')

        # Negative checks for host_f64_ops.tsv parity & class-completeness cross-checks.
        real_f64_tsv = (root/'src/mlx_compat/host_f64_ops.tsv').read_text()
        dropped_moveaxis = '\n'.join(l for l in real_f64_tsv.splitlines() if not l.startswith('mlx_moveaxis\t')) + '\n'
        dropped_zeros = '\n'.join(l for l in real_f64_tsv.splitlines() if not l.startswith('mlx_zeros\t')) + '\n'
        for label, body, expect in [
            ('uncovered f64 op', real_f64_tsv + 'mlx_exp\tunary\tf64\n', 'missing from CPU f64 parity rows'),
            ('uncovered data reader', real_f64_tsv + 'mlx_array_data_uint16\tdata\tf64\n', 'missing from CPU f64 parity rows'),
            ('exported op using host gate', real_f64_tsv + 'mlx_exp\tunary\thost\n', 'cannot use parity_gate=host'),
            ('missing view op', dropped_moveaxis, 'view/meta/io ops missing from host_f64_ops.tsv'),
            ('missing creator op', dropped_zeros, 'float64 creator ops missing from host_f64_ops.tsv'),
        ]:
            fp = td/(label.replace(' ', '_') + '.tsv')
            fp.write_bytes(body.encode())
            try:
                check_host_f64_ops(rows, fp)
            except SystemExit as exc:
                if expect not in str(exc):
                    sys.exit(f'selftest host_f64_ops {label}: expected {expect!r}, got {str(exc)!r}')
                print(f'selftest host_f64_ops {label}: caught: {exc}')
            else:
                sys.exit(f'selftest host_f64_ops {label}: accepted invalid table')


def ledger_selftest():
    """Each ledger failure mode on fabricated results, without a GPU."""
    a, b = ids[0], ids[1]
    actual = {a: ('10,2', b'\x01\x02'), b: ('10,2', b'\x03\x04')}
    red, other = digest(actual[a]), digest(('10,2', b'\x09\x09'))
    entry = {a: ('#1', red)}
    for name, failed, book, known, message in [
        ('a known red row as recorded', [(a, 'differs')], entry, 1, ''),
        ('a known red row turned green', [], entry, 0, 'identical now: delete its ledger entry'),
        ('a known red row whose bytes changed', [(a, 'differs')], {a: ('#1', other)}, 0, 'its bytes changed'),
        ('a new red row', [(a, 'differs'), (b, 'differs')], entry, 1, f'quicksilver sha256 {digest(actual[b])}'),
    ]:
        got_known, problems = apply_ledger(failed, actual, book)
        result = ' '.join(message for _, message in problems)
        if len(got_known) != known or message not in result or not message and result:
            sys.exit(f'selftest {name}: expected {message!r} and {known} known, got {result!r} and {len(got_known)}')
        print(f'selftest {name}: ' + (f'caught: {result}' if message else 'pass'))
    header = '\t'.join(LEDGER_COLUMNS)
    try:
        parse_ledger([header, f'{a}\t#1\t{red},{other}'], ids)
        sys.exit('selftest a host-dependent row: two digests were accepted')
    except SystemExit as exit:
        if 'one digest per row' not in str(exit):
            sys.exit(f'selftest a host-dependent row: expected the one-digest refusal, got {exit}')
        print(f'selftest a host-dependent row: caught: {exit}')
    for name, lines in [('a CR in the ledger', [header + '\r']), ('a blank ledger line', [header, ''])]:
        try:
            parse_ledger(lines, ids)
            sys.exit(f'selftest {name}: accepted')
        except SystemExit as exit:
            if 'no \\r and no blank line' not in str(exit):
                sys.exit(f'selftest {name}: expected the line-rule refusal, got {exit}')
            print(f'selftest {name}: caught: {exit}')
    # The file rules of load_ledger(): a symlink and a missing final newline are refused.
    with tempfile.TemporaryDirectory() as tmpdir:
        td = Path(tmpdir)
        good_p, no_nl, link = td/'good.tsv', td/'no_newline.tsv', td/'link.tsv'
        good_p.write_text(header + '\n')
        no_nl.write_text(header)
        link.symlink_to(good_p)
        if load_ledger(ids, good_p) != {}:
            sys.exit('selftest an empty ledger file: expected no rows')
        for name, path, message in [('a ledger symlink', link, 'not a symlink'),
                                    ('a ledger without a final newline', no_nl, 'lines end in \\n')]:
            try:
                load_ledger(ids, path)
                sys.exit(f'selftest {name}: accepted')
            except SystemExit as exit:
                if message not in str(exit):
                    sys.exit(f'selftest {name}: expected {message!r}, got {exit}')
                print(f'selftest {name}: caught: {exit}')


def scoped_selftest():
    """Verify smoke/canary table validation and scoped row selection / ledger isolation without a GPU."""
    # Checked-in smoke/canary table must load, stay concise (~50-80 rows), and cover required canary families.
    loaded = load_smoke(ids, SMOKE)
    if len(loaded) < 40 or len(loaded) > 85:
        sys.exit(f'selftest smoke count out of expected 40..85 range: {len(loaded)}')
    by_id = {r['id']: r for r in rows}
    canary_forms = {by_id[rid]['form'] for rid in loaded}
    for req_form in ('compile_softplus', 'compile_relu', 'compile_swiglu', 'compile_gelu', 'slice', 'sort_stock', 'fft_1369'):
        if req_form not in canary_forms:
            sys.exit(f'selftest smoke/canary table missing required family form {req_form!r}')
    # Selecting one family export yields smoke union all rows for that export, in table order.
    sel = select_scoped_rows(rows, loaded, ['mlx_softmax_axis'], [])
    sel_ids = [r['id'] for r in sel]
    want_sm = {r['id'] for r in rows if 'mlx_softmax_axis' in r['exports']}
    if not (set(loaded) <= set(sel_ids) and want_sm <= set(sel_ids)):
        sys.exit('selftest scoped selection missed smoke or family export rows')
    if len(sel) >= len(rows):
        sys.exit('selftest scoped selection did not narrow the table')
    # Unknown row or unknown export must fail closed.
    for label, exps, rids, expect in [
        ('unknown scope row', [], ['nonexistent.row.id'], 'unknown --scope-rows'),
        ('unknown scope export', ['mlx_not_a_real_export'], [], 'unknown --scope-exports'),
    ]:
        try:
            select_scoped_rows(rows, loaded, exps, rids)
            sys.exit(f'selftest {label}: accepted invalid input')
        except SystemExit as exc:
            if expect not in str(exc):
                sys.exit(f'selftest {label}: expected {expect!r}, got {exc}')
            print(f'selftest {label}: caught: {exc}')
    # Scoped ledger only checks known-red rows that actually ran.
    a, b = ids[0], ids[1]
    actual = {a: ('10,2', b'\x01\x02')}
    full_book = {b: ('#1', digest(('10,2', b'\x03\x04')))}
    active_book = {k: v for k, v in full_book.items() if k in actual}
    lines_out, arm_failed = run_verdict([], actual, active_book, total_cases=1)
    if arm_failed or '1 of 1 identical' not in lines_out[-1]:
        sys.exit(f'selftest scoped ledger: unexpected verdict {lines_out}')
    # Smoke file format guards (missing header, duplicate, unknown id, symlink).
    with tempfile.TemporaryDirectory() as tmpdir:
        td = Path(tmpdir)
        good = td/'good.tsv'
        good.write_text(f'id\n{ids[0]}\n')
        if load_smoke(ids, good) != [ids[0]]:
            sys.exit('selftest load_smoke valid file failed')
        link = td/'link.tsv'
        link.symlink_to(good)
        for label, p, content, expect in [
            ('smoke symlink', link, None, 'not a symlink'),
            ('smoke bad header', td/'hdr.tsv', f'row\n{ids[0]}\n', 'the header must be: id'),
            ('smoke duplicate', td/'dup.tsv', f'id\n{ids[0]}\n{ids[0]}\n', 'duplicate smoke row'),
            ('smoke unknown id', td/'unk.tsv', 'id\nno.such.row\n', 'not in parity-cases.tsv'),
        ]:
            if content is not None:
                p.write_text(content)
            try:
                load_smoke(ids, p)
                sys.exit(f'selftest {label}: accepted invalid smoke table')
            except SystemExit as exc:
                if expect not in str(exc):
                    sys.exit(f'selftest {label}: expected {expect!r}, got {exc}')
                print(f'selftest {label}: caught: {exc}')
    print(f'selftest scoped mode: pass ({len(loaded)} smoke rows, {len(sel)} rows for mlx_softmax_axis)')


def stock_ref_selftest():
    """Verify both directions of parity-stock-reference.tsv and all parser guards without a GPU."""
    # Checked-in file must load and contain the 11 scan 3x133 8-bit rows.
    checked = load_stock_reference(ids, ledger_ids=ledger, path=STOCK_REF)
    if len(checked) < 11:
        sys.exit(f'selftest stock_ref: expected at least 11 rows in {STOCK_REF.name}, got {len(checked)}')
    a, b = ids[0], ids[1]
    right_out = ('1,4,3,133', b'\x01\x02\x03\x04')
    bad_stock_out = ('1,4,3,133', b'\x42\x02\x03\x04')
    bad_qs_out = ('1,4,3,133', b'\x00\x02\x03\x04')
    want_sha = digest(right_out)
    bad_stock_sha = digest(bad_stock_out)
    sref = {a: ('#1471', want_sha, 'host:test')}
    chip = 'Apple M1 Ultra / Apple7 / applegpu_g13d'

    # Direction 1a: stock == right answer AND quicksilver == stock -> identical, 0 problems.
    lines_out, failed_flag = run_verdict(
        [], {a: right_out}, {}, total_cases=1, ref={a: right_out}, stock_ref=sref, chip=chip
    )
    if failed_flag or lines_out != ['1 of 1 identical cases; 0 known red; 0 problems']:
        sys.exit(f'selftest stock_ref dir1a (stock right, qs right): unexpected {lines_out}, failed={failed_flag}')
    print('selftest stock_ref dir1a (stock right, qs right): pass')

    # Direction 1b: stock == right answer AND quicksilver != stock -> MUST FAIL strictly as today.
    lines_out, failed_flag = run_verdict(
        [(a, '1 of 4 bytes differ')], {a: bad_qs_out}, {}, total_cases=1,
        ref={a: right_out}, stock_ref=sref, chip=chip,
    )
    if not failed_flag or '0 of 1 identical cases; 0 known red; 1 problems' not in lines_out[-1]:
        sys.exit(f'selftest stock_ref dir1b (stock right, qs wrong): unexpected {lines_out}, failed={failed_flag}')
    print(f'selftest stock_ref dir1b (stock right, qs wrong): caught: {lines_out[0]}')

    # Direction 2a: stock != right answer AND quicksilver == right answer -> 'stock wrong here', NOT identical, 0 problems.
    lines_out, failed_flag = run_verdict(
        [(a, '1 of 4 bytes differ')], {a: right_out}, {}, total_cases=1,
        ref={a: bad_stock_out}, stock_ref=sref, chip=chip,
    )
    joined = '\n'.join(lines_out)
    if (failed_flag or '0 of 1 identical cases; 1 stock wrong here; 0 known red; 0 problems' not in lines_out[-1]
            or 'stock wrong here (' not in joined or 'ours wrong too' in joined
            or chip not in joined or a not in joined or want_sha not in joined or bad_stock_sha not in joined):
        sys.exit(f'selftest stock_ref dir2a (stock wrong, qs right): unexpected {lines_out}, failed={failed_flag}')
    print(f'selftest stock_ref dir2a (stock wrong, qs right): pass ({lines_out[-1]})')

    # Direction 2b: both wrong (stock != right AND quicksilver != right, whether bytes differ or match) ->
    # 'stock wrong, ours wrong too' with our hash, NOT identical, 0 problems.
    bad_qs_sha = digest(bad_qs_out)
    for label, qs_out, qs_sha, fl in [
        ('both wrong differing bytes', bad_qs_out, bad_qs_sha, [(a, '1 of 4 bytes differ')]),
        ('both wrong same bytes', bad_stock_out, bad_stock_sha, []),
    ]:
        lines_out, failed_flag = run_verdict(
            fl, {a: qs_out}, {}, total_cases=1,
            ref={a: bad_stock_out}, stock_ref=sref, chip=chip,
        )
        joined = '\n'.join(lines_out)
        if (failed_flag or '0 of 1 identical cases; 1 stock wrong here; 0 known red; 0 problems' not in lines_out[-1]
                or 'stock wrong, ours wrong too' not in joined or chip not in joined
                or a not in joined or want_sha not in joined or bad_stock_sha not in joined or qs_sha not in joined):
            sys.exit(f'selftest stock_ref dir2b ({label}): unexpected {lines_out}, failed={failed_flag}')
        print(f'selftest stock_ref dir2b ({label}): pass ({lines_out[0]})')

    # Direction 2c: stock != right answer BUT quicksilver refused, returned wrong shape/dtype, or wrong length -> MUST FAIL.
    for label, qs_broken, fail_msg in [
        ('qs refused', ('error', b''), 'quicksilver refused the call'),
        ('qs wrong shape', ('5,4,3,133', b'\x00\x02\x03\x04'), 'metadata mismatch 1,4,3,133 5,4,3,133, 4 and 4 bytes'),
        ('qs wrong length', ('1,4,3,133', b'\x00\x02'), 'metadata mismatch 1,4,3,133 1,4,3,133, 4 and 2 bytes'),
    ]:
        lines_out, failed_flag = run_verdict(
            [(a, fail_msg)], {a: qs_broken}, {}, total_cases=1,
            ref={a: bad_stock_out}, stock_ref=sref, chip=chip,
        )
        if not failed_flag or '0 of 1 identical cases; 0 known red; 1 problems' not in lines_out[-1]:
            sys.exit(f'selftest stock_ref dir2c ({label}): unexpected {lines_out}, failed={failed_flag}')
        print(f'selftest stock_ref dir2c ({label}): caught: {lines_out[0]}')

    # Strictness: unlisted row b stays strict even when stock_ref has entry a.
    lines_out, failed_flag = run_verdict(
        [(b, '1 of 4 bytes differ')], {a: right_out, b: bad_qs_out}, {}, total_cases=2,
        ref={a: right_out, b: bad_stock_out}, stock_ref=sref, chip=chip,
    )
    if not failed_flag or '1 of 2 identical cases; 0 known red; 1 problems' not in lines_out[-1]:
        sys.exit(f'selftest stock_ref unlisted row: unexpected {lines_out}, failed={failed_flag}')
    print('selftest stock_ref unlisted row stays strict: pass')

    # Parser guards.
    header = '\t'.join(STOCK_REF_COLUMNS)
    with tempfile.TemporaryDirectory() as tmpdir:
        td = Path(tmpdir)
        empty_p = td/'empty.tsv'
        empty_p.write_text(header + '\n')
        if load_stock_reference(ids, path=empty_p) != {}:
            sys.exit('selftest stock_ref empty file failed')
        link = td/'link.tsv'
        link.symlink_to(empty_p)
        bad_files = [
            ('symlink', link, None, 'not a symlink'),
            ('missing', td/'missing.tsv', None, 'not a symlink or missing'),
            ('no trailing newline', td/'nonl.tsv', header, 'lines end in \\n'),
            ('crlf', td/'crlf.tsv', f'{header}\r\n{a}\t#1\t{want_sha}\thost:x\r\n', 'no \\r'),
            ('blank line', td/'blank.tsv', f'{header}\n\n{a}\t#1\t{want_sha}\thost:x\n', 'no blank line'),
            ('bad header', td/'hdr.tsv', 'id\tissue\tsha256\n', 'the header must be'),
            ('comma sha256', td/'comma.tsv', f'{header}\n{a}\t#1\t{want_sha},{bad_stock_sha}\thost:x\n', 'one host sha256'),
            ('bad sha256', td/'sha.tsv', f'{header}\n{a}\t#1\tdeadbeef\thost:x\n', 'one sha256 and host:<ref>'),
            ('bad issue', td/'iss.tsv', f'{header}\n{a}\t1471\t{want_sha}\thost:x\n', 'issue #N'),
            ('non-host ref', td/'gpu.tsv', f'{header}\n{a}\t#1471\t{want_sha}\tm5:stock\n', 'host:<ref>'),
            ('empty host ref', td/'emptyref.tsv', f'{header}\n{a}\t#1471\t{want_sha}\thost:\n', 'host:<ref>'),
            ('unknown id', td/'unk.tsv', f'{header}\nno.such.row\t#1471\t{want_sha}\thost:x\n', 'ids not in the table'),
            ('duplicate id', td/'dup.tsv', f'{header}\n{a}\t#1471\t{want_sha}\thost:x\n{a}\t#1471\t{want_sha}\thost:x\n', 'expected a new id'),
        ]
        for label, p, content, expect in bad_files:
            if content is not None:
                p.write_bytes(content.encode())
            try:
                load_stock_reference(ids, path=p)
            except SystemExit as exc:
                if expect not in str(exc):
                    sys.exit(f'selftest stock_ref {label}: expected {expect!r}, got {exc}')
                print(f'selftest stock_ref {label}: caught: {exc}')
            else:
                sys.exit(f'selftest stock_ref {label}: accepted invalid table')
        overlap_p = td/'overlap.tsv'
        overlap_p.write_text(f'{header}\n{a}\t#1471\t{want_sha}\thost:x\n')
        try:
            load_stock_reference(ids, ledger_ids=[a], path=overlap_p)
        except SystemExit as exc:
            if 'overlap' not in str(exc):
                sys.exit(f'selftest stock_ref overlap: unexpected {exc}')
            print(f'selftest stock_ref overlap: caught: {exc}')
        else:
            sys.exit('selftest stock_ref overlap: accepted overlapping ledger row')


# Float32 NAX-routed rows verified under `MLX_ENABLE_TF32=0` on both Stock MLX and Quicksilver
# (covering matmul, quantized_matmul, SDPA full/masked/split, gather_mm, segmented_mm, gated_delta).
TF32_OFF_ROW_IDS = (
    'matmul_f32.mn_nn_aligned',
    'matmul_f32.mn_nt_unaligned',
    'matmul_f32.mn_splitk_tt_32x32',
    'addmm_f32.fused_large_mn',
    'block_masked_mm.steel_nn_bs32.f32.1x64x64x64',
    'conv2d.plain.winograd.float32',
    'conv3d.transpose.stride_two.float32',
    'qmm_f32.qmm_t_nax_bm64_al_b8_g64',
    'qmm_f32.qmm_t_nax_splitk_b2_g64',
    'qmm_f32.qmm_n_nax_b4_g32',
    'sdpa1345.prefill.f32.d128_causal',
    'sdpa1345.prefill.f32.d256_causal',
    'sdpa1345.prefill_mask.fmask.f32.d128',
    'sdpa1345.split.f32.d128',
    'sdpa.d512.f32.gqa4.prefill_2048',
    'gather_mm.rhs_nt.f32.3x70x70x37',
    'segmented_mm.nn.f32.64x128x64',
    'gated1369.chunk.f32.out',
)
TF32_OFF_ROW_SET = set(TF32_OFF_ROW_IDS)


if __name__ == '__main__':
    test_map_text = inventory(rows)
    if sys.argv[1:] == ['--print']:
        try:
            sys.stdout.write(test_map_text)
            sys.stdout.flush()
        except BrokenPipeError:
            pass
        sys.exit(0)
    if sys.argv[1:] == ['--check']:
        check_host_f64_ops(rows)
        load_smoke(ids, SMOKE)
        missing_tf32 = sorted(TF32_OFF_ROW_SET - set(ids))
        if missing_tf32:
            sys.exit(f'TF32_OFF_ROW_IDS not found in parity-cases.tsv: {missing_tf32}')
        # Exercise boundary conditions even in jobs without a GPU.
        require_coverage(244, 256)
        require_coverage(247, 260)
        for count, total in [(243, 256), (243, 250), (246, 260)]:
            try:
                require_coverage(count, total)
            except SystemExit:
                continue
            sys.exit(f'Coverage gate accepted regression {count}/{total}')
        print(f'{len(rows)} static parity test-map rows checked ({len(smoke_ids)} smoke rows; no device parity run). All native exports have test call sites. Static coverage guard passed.')
        sys.exit(0)
    if sys.argv[1:] == ['--selftest']:
        selftest()
        ledger_selftest()
        stock_ref_selftest()
        scoped_selftest()
        sys.exit(0)
    if len(sys.argv) == 3 and sys.argv[1] == '--compile':
        with tempfile.TemporaryDirectory() as path:
            tmp = Path(path)
            (tmp/'trace.inc').write_text('\n'.join(
                f'#define {name}(...) (fprintf(stderr,"TRACE {name}\\n"), {name}(__VA_ARGS__))'
                for name in sorted(native))+'\n')
            (tmp/'cases.inc').write_text(render(rows))
            for defines in ((), ('-DPARITY_NATIVE_ORDER=0',)):
                subprocess.run(['clang','-std=c11','-Wall','-Werror','-fsyntax-only',*defines,'-I'+sys.argv[2],
                                '-I'+str(tmp),str(here/'parity.c')],check=True)
        sys.exit(0)

    ap = argparse.ArgumentParser(add_help=False)
    ap.add_argument('--scoped', action='store_true')
    ap.add_argument('--all-arms', action='store_true')
    ap.add_argument('--smoke-file', type=Path, default=SMOKE)
    ap.add_argument('--scope-exports', default='')
    ap.add_argument('--scope-rows', default='')
    ap.add_argument('pos', nargs='*')
    cli = ap.parse_args(sys.argv[1:])
    if len(cli.pos) != 3 or (not cli.scoped and (cli.scope_exports or cli.scope_rows)):
        sys.exit(__doc__)

    canary_ids = load_smoke(ids, cli.smoke_file)
    if cli.scoped:
        scope_exps = [s.strip() for s in cli.scope_exports.split(',') if s.strip()]
        scope_rids = [s.strip() for s in cli.scope_rows.split(',') if s.strip()]
        active_rows = select_scoped_rows(rows, canary_ids, scope_exps, scope_rids)
    else:
        active_rows = rows
    active_ids = [r['id'] for r in active_rows]
    active_id_set = set(active_ids)
    active_ledger = {k: v for k, v in ledger.items() if k in active_id_set}
    active_stock_ref = {k: v for k, v in stock_reference.items() if k in active_id_set}
    canary_id_set = set(canary_ids)
    canary_rows = [r for r in active_rows if r['id'] in canary_id_set]
    if len(canary_rows) != len(canary_ids):
        sys.exit(f'Internal error: active_rows missed canary rows ({len(canary_rows)}/{len(canary_ids)})')
    canary_ids = [r['id'] for r in canary_rows]
    canary_ledger = {k: v for k, v in ledger.items() if k in canary_id_set}
    canary_stock_ref = {k: v for k, v in stock_reference.items() if k in canary_id_set}
    use_canary_arms = (not cli.all_arms) and (len(canary_rows) < len(active_rows))
    if cli.scoped:
        print(f'Scoped parity mode: running {len(active_rows)} of {len(rows)} rows '
              f'(smoke={len(canary_ids)}, scope_exports={len(scope_exps)}, scope_rows={len(scope_rids)}, '
              f'all_arms={cli.all_arms})')
    elif not cli.all_arms:
        print(f'Full 2-arm + 6-canary parity mode: {len(active_rows)} rows on unset (AOT on/off), '
              f'{len(canary_rows)} canary rows on the other 6 math-order arms')
    else:
        print(f'Full 8-arm parity mode (--all-arms): {len(active_rows)} rows on all 8 arms')

    with tempfile.TemporaryDirectory() as path:
        tmp=Path(path)
        # Wrap the real calls after including the provider headers. Record even
        # macro-expanded scalar accessors, but never count unexecuted branches.
        trace_inc = '\n'.join(
            f'#define {name}(...) (fprintf(stderr,"TRACE {name}\\n"), {name}(__VA_ARGS__))'
            for name in sorted(native))+'\n'
        (tmp/'trace.inc').write_text(trace_inc)
        (tmp/'cases.inc').write_text(render(active_rows))
        stock=Path(cli.pos[1]).resolve()
        # The stock side is a stage from scripts/abi/oracle.sh; its record names the wheel, the mlx-c
        # profile and commit, and every applied patch.
        if not (stock/'oracle.txt').is_file():
            sys.exit(f'{stock} has no oracle.txt: build it with scripts/abi/oracle.sh')
        print((stock/'oracle.txt').read_text(), end='')
        cpu_brand, gpu_family, gpu_arch = host_hw_info()
        chip = f'{cpu_brand} / {gpu_family} / {gpu_arch}'
        print(f'Host hardware: cpu={cpu_brand}, gpu_family={gpu_family}, gpu_arch={gpu_arch}')
        # The providers run with no tuning variables, so a local run tests what CI tests.
        tuning = sorted(k for k in os.environ if re.match(r'(QUICKSILVER|QS|MLX)_', k))
        print('Stripped from the provider env:', ', '.join(tuning) or 'nothing')
        clean = {k: v for k, v in os.environ.items() if k not in tuning}
        ref,stock_calls,stock_device=run(build(tmp,stock/'include',stock/'lib','mlxc'),'mlxc',clean,active_rows=active_rows)
        print(f'mlxc device: {stock_device}')
        headers = Path(cli.pos[0]).resolve()
        libs = {'on': root/'zig-out/lib', 'off': Path(cli.pos[2]).resolve()}
        dylib = lambda d: (d/'libquicksilver.dylib').read_bytes()
        if dylib(libs['on']) == dylib(libs['off']):
            sys.exit(f'{libs["off"]} holds the same libquicksilver as zig-out/lib; build it with -Dprecompile-metal=false')
        primary_binaries = {aot: build(tmp,headers,lib,'quicksilver',(),f'-aot-{aot}')
                            for aot, lib in libs.items()}
        if use_canary_arms:
            ctmp = tmp/'canary'
            ctmp.mkdir()
            (ctmp/'trace.inc').write_text(trace_inc)
            (ctmp/'cases.inc').write_text(render(canary_rows))
            canary_binaries = {(aot, native_set): build(ctmp,headers,lib,'quicksilver',
                                                        ('-DPARITY_NATIVE_ORDER=0',) if native_set else (),
                                                        f'-canary-aot-{aot}')
                               for aot, lib in libs.items() for native_set in (False, True)}
            ns_binaries = {}
        else:
            canary_binaries = {}
            ns_binaries = {aot: build(tmp,headers,lib,'quicksilver',('-DPARITY_NATIVE_ORDER=0',),f'-aot-{aot}')
                           for aot, lib in libs.items()}
        # The mlx_* ABI always runs MLX's order, whatever the process default (enforced statically by
        # zigcheck MO-1/MO-2). Full rows run on the two arms whose compiled Metal code can differ
        # (unset, AOT on & off); the other 6 math-order defaults run the canary set (or full rows
        # under --all-arms on the daily scheduled main run).
        arms = [('QUICKSILVER_MATH_ORDER=unset', False, {}),
                ('QUICKSILVER_MATH_ORDER=mlx', False, {'QUICKSILVER_MATH_ORDER': 'mlx'}),
                ('QUICKSILVER_MATH_ORDER=fast_lossless', False, {'QUICKSILVER_MATH_ORDER': 'fast_lossless'}),
                ('qs_ext_set_math_order(0)', True, {})]
        any_failed = False
        for (name, native_set, order_env), aot in itertools.product(arms, libs):
            arm_is_canary = use_canary_arms and (name != 'QUICKSILVER_MATH_ORDER=unset')
            if arm_is_canary:
                arm_rows, arm_ids, arm_ledger, arm_stock_ref = canary_rows, canary_ids, canary_ledger, canary_stock_ref
                arm_bin = canary_binaries[aot, native_set]
            else:
                arm_rows, arm_ids, arm_ledger, arm_stock_ref = active_rows, active_ids, active_ledger, active_stock_ref
                arm_bin = ns_binaries[aot] if native_set else primary_binaries[aot]
            actual,native_calls,native_device=run(arm_bin,'quicksilver',dict(clean, **order_env),active_rows=arm_rows)
            label = f'{name}, AOT {aot}' + (f' (canary {len(arm_rows)}/{len(active_rows)} rows)' if arm_is_canary else '')
            print(f'{label}: quicksilver device: {native_device}')
            failed = compare(ref, actual, stock_device, native_device, active_ids=arm_ids)
            both = stock_calls & native_calls
            if cli.scoped or arm_is_canary:
                mode_tag = 'canary' if arm_is_canary else 'scoped'
                print(f'{label}: {mode_tag} executed on both providers: {len(both)}/{len(native)} exports across {len(arm_rows)}/{len(rows)} rows')
                # Refused rows end early; only fail if a non-refused row's export was unreached.
                refused_ids = {rid for rid in arm_ids if ref[rid][0] == 'error' or actual[rid][0] == 'error'}
                required_arm = {e for r in arm_rows if r['id'] not in refused_ids for e in r['exports'] if not scaffold(e)} & native
                missing_req = sorted(required_arm - both)
                if missing_req:
                    sys.exit(f'{mode_tag.capitalize()} parity missed declared exports: {missing_req}')
            else:
                print(f'{label}: executed on both providers: {len(both)}/{len(native)} ({len(both)/len(native):.2%})')
                print(f'{label}: unreached:', ', '.join(f'{n} ({UNCALLABLE[n]})' for n in sorted(native - both)) or 'none')
                if native - both != set(UNCALLABLE):
                    sys.exit(f'Every export runs on both providers except {sorted(UNCALLABLE)}; '
                             f'unreached: {sorted(native - both)}')
                mapped = {line.split('\t')[0] for line in test_map_text.splitlines()[1:]
                          if 'stock comparison' in line.split('\t')[1]} & native
                if mapped != both:
                    sys.exit(f'Execution and coverage map disagree: {sorted(mapped ^ both)}')
            lines_out, arm_failed = run_verdict(
                failed, actual, arm_ledger, total_cases=len(arm_rows),
                ref=ref, stock_ref=arm_stock_ref, chip=chip,
            )
            for line in lines_out:
                print(f'{label}: {line}')
            any_failed |= arm_failed
        # Verify MLX_ENABLE_TF32=0 matches Stock MLX bit-for-bit on NAX-routed float32 rows.
        tf32_rows = [r for r in active_rows if r['id'] in TF32_OFF_ROW_SET]
        if tf32_rows:
            tf32_ids = [r['id'] for r in tf32_rows]
            tf32_ledger = {k: v for k, v in active_ledger.items() if k in set(tf32_ids)}
            tmp_tf32 = tmp / 'tf32'
            tmp_tf32.mkdir()
            (tmp_tf32 / 'trace.inc').write_text((tmp / 'trace.inc').read_text())
            (tmp_tf32 / 'cases.inc').write_text(render(tf32_rows))
            tf32_env = dict(clean, MLX_ENABLE_TF32='0')
            tf32_ref, _, tf32_stock_device = run(
                build(tmp_tf32, stock / 'include', stock / 'lib', 'mlxc', tag='-tf32'),
                'mlxc',
                tf32_env,
                active_rows=tf32_rows,
            )
            for aot, lib in libs.items():
                tf32_bin = build(tmp_tf32, headers, lib, 'quicksilver', tag=f'-tf32-aot-{aot}')
                tf32_actual, _, tf32_native_device = run(
                    tf32_bin,
                    'quicksilver',
                    tf32_env,
                    active_rows=tf32_rows,
                )
                label = f'MLX_ENABLE_TF32=0, AOT {aot}'
                tf32_failed = compare(tf32_ref, tf32_actual, tf32_stock_device, tf32_native_device, active_ids=tf32_ids)
                lines_out, arm_failed = run_verdict(tf32_failed, tf32_actual, tf32_ledger, total_cases=len(tf32_rows))
                for line in lines_out:
                    print(f'{label}: {line}')
                any_failed |= arm_failed
        sys.exit(any_failed)
