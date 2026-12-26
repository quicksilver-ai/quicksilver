#!/usr/bin/env python3
"""Generate layout parity forms and case tables for every array-taking mlx_* export (#1484).

For every array-taking export in packages/quickmlx/src/exports.zig, generates 12 parity rows:
  6 input layouts: sliced (step 2), transposed, reversed (negative stride), offset, empty, broadcast
  x 2 execution modes: direct and compiled (inside mlx_compile / mlx_closure_apply)

Every other export in packages/quickmlx/src/exports.zig must be explicitly classified in
NON_INPUT_EXPORTS so `--check` fails closed whenever a new mlx_* export is added.

Usage:
  python3 scripts/abi/gen_layout_cases.py --write   # regenerate scripts/abi/{forms,cases}/layout_*.{c,tsv}
  python3 scripts/abi/gen_layout_cases.py --check   # verify export coverage and generated files match disk
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
EXPORTS_ZIG = ROOT / 'packages/quickmlx/src/exports.zig'
CASES_DIR = HERE / 'cases'
FORMS_DIR = HERE / 'forms'

LAYOUT_NAMES = ('sliced', 'transposed', 'reversed', 'offset', 'empty', 'broadcast')
MODE_NAMES = ('direct', 'compiled')

# Exports that do not take an array operand to transform (or are lifecycle/infra/creation-only).
# Kept exhaustive against packages/quickmlx/src/exports.zig so adding any new export requires deciding
# whether it belongs in OP_SPECS or here.
NON_INPUT_EXPORTS: dict[str, str] = {
    # Array lifecycle, scalar accessors, metadata, and string formatting.
    'mlx_array_data_bfloat16': 'lifecycle',
    'mlx_array_data_bool': 'lifecycle',
    'mlx_array_data_float16': 'lifecycle',
    'mlx_array_data_float32': 'lifecycle',
    'mlx_array_data_float64': 'lifecycle',
    'mlx_array_data_int16': 'lifecycle',
    'mlx_array_data_int32': 'lifecycle',
    'mlx_array_data_int64': 'lifecycle',
    'mlx_array_data_int8': 'lifecycle',
    'mlx_array_data_uint16': 'lifecycle',
    'mlx_array_data_uint32': 'lifecycle',
    'mlx_array_data_uint64': 'lifecycle',
    'mlx_array_data_uint8': 'lifecycle',
    'mlx_array_dim': 'lifecycle',
    'mlx_array_dtype': 'lifecycle',
    'mlx_array_eval': 'lifecycle',
    'mlx_array_free': 'lifecycle',
    'mlx_array_item_bfloat16': 'lifecycle',
    'mlx_array_item_bool': 'lifecycle',
    'mlx_array_item_float16': 'lifecycle',
    'mlx_array_item_float32': 'lifecycle',
    'mlx_array_item_float64': 'lifecycle',
    'mlx_array_item_int16': 'lifecycle',
    'mlx_array_item_int32': 'lifecycle',
    'mlx_array_item_int64': 'lifecycle',
    'mlx_array_item_int8': 'lifecycle',
    'mlx_array_item_uint16': 'lifecycle',
    'mlx_array_item_uint32': 'lifecycle',
    'mlx_array_item_uint64': 'lifecycle',
    'mlx_array_item_uint8': 'lifecycle',
    'mlx_array_itemsize': 'lifecycle',
    'mlx_array_nbytes': 'lifecycle',
    'mlx_array_ndim': 'lifecycle',
    'mlx_array_new': 'lifecycle',
    'mlx_array_new_bool': 'lifecycle',
    'mlx_array_new_data': 'lifecycle',
    'mlx_array_new_data_managed': 'lifecycle',
    'mlx_array_new_data_managed_payload': 'lifecycle',
    'mlx_array_new_double': 'lifecycle',
    'mlx_array_new_float': 'lifecycle',
    'mlx_array_new_float32': 'lifecycle',
    'mlx_array_new_float64': 'lifecycle',
    'mlx_array_new_int': 'lifecycle',
    'mlx_array_set': 'lifecycle',
    'mlx_array_set_bool': 'lifecycle',
    'mlx_array_set_data': 'lifecycle',
    'mlx_array_set_float': 'lifecycle',
    'mlx_array_set_float32': 'lifecycle',
    'mlx_array_set_int': 'lifecycle',
    'mlx_array_shape': 'lifecycle',
    'mlx_array_size': 'lifecycle',
    'mlx_array_strides': 'lifecycle',
    'mlx_array_tostring': 'lifecycle',
    # Containers and strings.
    'mlx_map_string_to_array_free': 'container',
    'mlx_map_string_to_array_get': 'container',
    'mlx_map_string_to_array_insert': 'container',
    'mlx_map_string_to_array_iterator_free': 'container',
    'mlx_map_string_to_array_iterator_new': 'container',
    'mlx_map_string_to_array_iterator_next': 'container',
    'mlx_map_string_to_array_new': 'container',
    'mlx_map_string_to_string_free': 'container',
    'mlx_map_string_to_string_get': 'container',
    'mlx_map_string_to_string_insert': 'container',
    'mlx_map_string_to_string_iterator_free': 'container',
    'mlx_map_string_to_string_iterator_new': 'container',
    'mlx_map_string_to_string_iterator_next': 'container',
    'mlx_map_string_to_string_new': 'container',
    'mlx_string_data': 'container',
    'mlx_string_free': 'container',
    'mlx_string_new': 'container',
    'mlx_string_new_data': 'container',
    'mlx_string_set': 'container',
    'mlx_vector_array_append_value': 'container',
    'mlx_vector_array_free': 'container',
    'mlx_vector_array_get': 'container',
    'mlx_vector_array_new': 'container',
    'mlx_vector_array_new_data': 'container',
    'mlx_vector_array_new_value': 'container',
    'mlx_vector_array_set': 'container',
    'mlx_vector_array_size': 'container',
    'mlx_vector_string_free': 'container',
    'mlx_vector_string_get': 'container',
    'mlx_vector_string_new': 'container',
    'mlx_vector_string_new_data': 'container',
    'mlx_vector_string_size': 'container',
    # Device, stream, memory, sync, error, version, and compile API.
    'mlx_async_eval': 'runtime',
    'mlx_clear_cache': 'runtime',
    'mlx_clear_streams': 'runtime',
    'mlx_closure_apply': 'compile_api',
    'mlx_closure_free': 'compile_api',
    'mlx_closure_new_func_payload': 'compile_api',
    'mlx_compile': 'compile_api',
    'mlx_cuda_get_arch_list': 'outside_metal',
    'mlx_cuda_is_available': 'outside_metal',
    'mlx_default_cpu_stream_new': 'device_stream',
    'mlx_default_gpu_stream_new': 'device_stream',
    'mlx_detail_compile_clear_cache': 'compile_api',
    'mlx_device_count': 'device_stream',
    'mlx_device_equal': 'device_stream',
    'mlx_device_free': 'device_stream',
    'mlx_device_get_index': 'device_stream',
    'mlx_device_get_type': 'device_stream',
    'mlx_device_info_free': 'device_stream',
    'mlx_device_info_get': 'device_stream',
    'mlx_device_info_get_keys': 'device_stream',
    'mlx_device_info_get_size': 'device_stream',
    'mlx_device_info_get_string': 'device_stream',
    'mlx_device_info_new': 'device_stream',
    'mlx_device_is_available': 'device_stream',
    'mlx_device_new': 'device_stream',
    'mlx_device_new_type': 'device_stream',
    'mlx_device_set': 'device_stream',
    'mlx_device_tostring': 'device_stream',
    'mlx_disable_compile': 'compile_api',
    'mlx_dtype_size': 'runtime',
    'mlx_enable_compile': 'compile_api',
    'mlx_eval': 'runtime',
    'mlx_fast_cuda_kernel_apply': 'outside_metal',
    'mlx_fast_cuda_kernel_config_add_output_arg': 'outside_metal',
    'mlx_fast_cuda_kernel_config_add_template_arg_bool': 'outside_metal',
    'mlx_fast_cuda_kernel_config_add_template_arg_dtype': 'outside_metal',
    'mlx_fast_cuda_kernel_config_add_template_arg_int': 'outside_metal',
    'mlx_fast_cuda_kernel_config_free': 'outside_metal',
    'mlx_fast_cuda_kernel_config_new': 'outside_metal',
    'mlx_fast_cuda_kernel_config_set_grid': 'outside_metal',
    'mlx_fast_cuda_kernel_config_set_init_value': 'outside_metal',
    'mlx_fast_cuda_kernel_config_set_thread_group': 'outside_metal',
    'mlx_fast_cuda_kernel_config_set_verbose': 'outside_metal',
    'mlx_fast_cuda_kernel_free': 'outside_metal',
    'mlx_fast_cuda_kernel_new': 'outside_metal',
    'mlx_fast_metal_kernel_apply': 'custom_kernel',
    'mlx_fast_metal_kernel_config_add_output_arg': 'custom_kernel',
    'mlx_fast_metal_kernel_config_add_template_arg_bool': 'custom_kernel',
    'mlx_fast_metal_kernel_config_add_template_arg_dtype': 'custom_kernel',
    'mlx_fast_metal_kernel_config_add_template_arg_int': 'custom_kernel',
    'mlx_fast_metal_kernel_config_free': 'custom_kernel',
    'mlx_fast_metal_kernel_config_new': 'custom_kernel',
    'mlx_fast_metal_kernel_config_set_grid': 'custom_kernel',
    'mlx_fast_metal_kernel_config_set_init_value': 'custom_kernel',
    'mlx_fast_metal_kernel_config_set_thread_group': 'custom_kernel',
    'mlx_fast_metal_kernel_config_set_verbose': 'custom_kernel',
    'mlx_fast_metal_kernel_free': 'custom_kernel',
    'mlx_fast_metal_kernel_new': 'custom_kernel',
    'mlx_get_active_memory': 'runtime',
    'mlx_get_array_buffer_size': 'runtime',
    'mlx_get_cache_memory': 'runtime',
    'mlx_get_default_device': 'device_stream',
    'mlx_get_default_stream': 'device_stream',
    'mlx_get_memory_limit': 'runtime',
    'mlx_get_peak_memory': 'runtime',
    'mlx_io_gguf_free': 'io',
    'mlx_io_gguf_get_array': 'io',
    'mlx_io_gguf_get_keys': 'io',
    'mlx_io_gguf_get_metadata_array': 'io',
    'mlx_io_gguf_get_metadata_string': 'io',
    'mlx_io_gguf_get_metadata_vector_string': 'io',
    'mlx_io_gguf_has_metadata_array': 'io',
    'mlx_io_gguf_has_metadata_string': 'io',
    'mlx_io_gguf_has_metadata_vector_string': 'io',
    'mlx_io_gguf_new': 'io',
    'mlx_io_gguf_set_array': 'io',
    'mlx_io_gguf_set_metadata_array': 'io',
    'mlx_io_gguf_set_metadata_string': 'io',
    'mlx_io_gguf_set_metadata_vector_string': 'io',
    'mlx_io_reader_free': 'io',
    'mlx_io_reader_new': 'io',
    'mlx_io_writer_free': 'io',
    'mlx_io_writer_new': 'io',
    'mlx_load': 'io',
    'mlx_load_gguf': 'io',
    'mlx_load_reader': 'io',
    'mlx_load_safetensors': 'io',
    'mlx_load_safetensors_reader': 'io',
    'mlx_metal_is_available': 'runtime',
    'mlx_metal_is_nax_available': 'runtime',
    'mlx_metal_set_metallib_path': 'runtime',
    'mlx_metal_start_capture': 'runtime',
    'mlx_metal_stop_capture': 'runtime',
    'mlx_random_key': 'creation_no_input_array',
    'mlx_random_seed': 'runtime',
    'mlx_reset_peak_memory': 'runtime',
    'mlx_save': 'io',
    'mlx_save_safetensors': 'io',
    'mlx_save_safetensors_writer': 'io',
    'mlx_save_writer': 'io',
    'mlx_set_cache_limit': 'runtime',
    'mlx_set_default_device': 'device_stream',
    'mlx_set_default_stream': 'device_stream',
    'mlx_set_error_handler': 'runtime',
    'mlx_set_memory_limit': 'runtime',
    'mlx_set_wired_limit': 'runtime',
    'mlx_stream_equal': 'device_stream',
    'mlx_stream_free': 'device_stream',
    'mlx_stream_from_thread_local': 'device_stream',
    'mlx_stream_get_device': 'device_stream',
    'mlx_stream_get_index': 'device_stream',
    'mlx_stream_new': 'device_stream',
    'mlx_stream_new_device': 'device_stream',
    'mlx_stream_new_thread_unsafe': 'device_stream',
    'mlx_stream_set': 'device_stream',
    'mlx_stream_thread_local_free': 'device_stream',
    'mlx_stream_thread_local_new': 'device_stream',
    'mlx_stream_thread_local_set': 'device_stream',
    'mlx_stream_tostring': 'device_stream',
    'mlx_synchronize': 'runtime',
    'mlx_synchronize_default': 'runtime',
    'mlx_synchronize_thread_local': 'runtime',
    'mlx_version': 'runtime',
    # Input-less creation / window / PRNG-only generators (no data input array).
    'mlx_arange': 'creation_no_input_array',
    'mlx_bartlett': 'creation_no_input_array',
    'mlx_blackman': 'creation_no_input_array',
    'mlx_eye': 'creation_no_input_array',
    'mlx_fft_fftfreq': 'creation_no_input_array',
    'mlx_fft_rfftfreq': 'creation_no_input_array',
    'mlx_hamming': 'creation_no_input_array',
    'mlx_hanning': 'creation_no_input_array',
    'mlx_identity': 'creation_no_input_array',
    'mlx_linspace': 'creation_no_input_array',
    'mlx_linspace_endpoint': 'creation_no_input_array',
    'mlx_ones': 'creation_no_input_array',
    'mlx_random_bits': 'creation_no_input_array',
    'mlx_random_gumbel': 'creation_no_input_array',
    'mlx_random_laplace': 'creation_no_input_array',
    'mlx_random_normal': 'creation_no_input_array',
    'mlx_random_permutation_arange': 'creation_no_input_array',
    'mlx_tri': 'creation_no_input_array',
    'mlx_zeros': 'creation_no_input_array',
}


@dataclass(frozen=True)
class OpSpec:
    export: str                      # e.g. "mlx_abs"
    family: str                      # e.g. "unary"
    body: str                        # C body of lo_<short>(mlx_vector_array *out, const mlx_vector_array in)
    form_call: str                   # C body of f_layout_<short>(const row *r)
    dtype: str = 'float32'
    shape: str = '4x6'
    seeds: str = '11'
    setup_exports: tuple[str, ...] = ()
    # Layout indices (0..5) where Stock MLX itself refuses the call (direct & compiled).
    refusal_layouts: frozenset[int] = frozenset()
    # Layout indices (0..5) omitted because Stock MLX 0.33.0 has UB (e.g. unsigned-stride OOB read).
    skip_layouts: frozenset[int] = frozenset()
    skip_reason: str = ''
    # Layout indices where extra setup exports are NOT needed (or omitted).
    compiled_skip_exports: tuple[str, ...] = ()

    @property
    def short(self) -> str:
        assert self.export.startswith('mlx_')
        return self.export[4:]

    @property
    def form_name(self) -> str:
        return f'glayout_{self.short}'

    @property
    def seed_count(self) -> int:
        return 0 if self.seeds == '-' else len(self.seeds.split(','))

    @property
    def rank(self) -> int:
        return 0 if self.shape == '-' else len(self.shape.split('x'))


def _u1(export: str, family: str, call: str, val_kind: str = 'LO_SIGNED',
        dtype: str = 'float32', shape: str = '4x6', empty_axis: int = 0,
        setup_exports: tuple[str, ...] = (), refusal_layouts: frozenset[int] = frozenset(),
        skip_layouts: frozenset[int] = frozenset(), skip_reason: str = '',
        pre: str = '', post: str = '') -> OpSpec:
    rmask = sum(1 << i for i in refusal_layouts)
    body = (
        f'    mlx_array a0=lo_arg(in,0), r0=mlx_array_new();\n'
        f'{pre}'
        f'    int rc={call};\n'
        f'{post}'
        f'    release(a0);\n'
        f'    return lo_ret1(out,r0,rc);\n'
    )
    form_call = f'lo_run1(r,{val_kind},{empty_axis},{rmask},lo_{export[4:]});'
    return OpSpec(export=export, family=family, body=body, form_call=form_call,
                  dtype=dtype, shape=shape, seeds='11', setup_exports=setup_exports,
                  refusal_layouts=refusal_layouts, skip_layouts=skip_layouts, skip_reason=skip_reason)


def _u1_vec(export: str, family: str, call: str, val_kind: str = 'LO_SIGNED',
            dtype: str = 'float32', shape: str = '4x6', empty_axis: int = 0,
            setup_exports: tuple[str, ...] = (), refusal_layouts: frozenset[int] = frozenset(),
            pre: str = '', post: str = '') -> OpSpec:
    rmask = sum(1 << i for i in refusal_layouts)
    body = (
        f'    mlx_array a0=lo_arg(in,0);\n'
        f'    mlx_vector_array rv=mlx_vector_array_new();\n'
        f'{pre}'
        f'    int rc={call};\n'
        f'{post}'
        f'    release(a0);\n'
        f'    return lo_retv(out,rv,rc);\n'
    )
    form_call = f'lo_run1(r,{val_kind},{empty_axis},{rmask},lo_{export[4:]});'
    return OpSpec(export=export, family=family, body=body, form_call=form_call,
                  dtype=dtype, shape=shape, seeds='11', setup_exports=setup_exports,
                  refusal_layouts=refusal_layouts)


def _u1_pair(export: str, family: str, call: str, val_kind: str = 'LO_SIGNED',
             dtype: str = 'float32', shape: str = '4x6', empty_axis: int = 0,
             setup_exports: tuple[str, ...] = (), refusal_layouts: frozenset[int] = frozenset(),
             skip_layouts: frozenset[int] = frozenset(), skip_reason: str = '') -> OpSpec:
    rmask = sum(1 << i for i in refusal_layouts)
    body = (
        f'    mlx_array a0=lo_arg(in,0), r0=mlx_array_new(), r1=mlx_array_new();\n'
        f'    int rc={call};\n'
        f'    release(a0);\n'
        f'    return lo_ret2(out,r0,r1,rc);\n'
    )
    form_call = f'lo_run1(r,{val_kind},{empty_axis},{rmask},lo_{export[4:]});'
    return OpSpec(export=export, family=family, body=body, form_call=form_call,
                  dtype=dtype, shape=shape, seeds='11', setup_exports=setup_exports,
                  refusal_layouts=refusal_layouts, skip_layouts=skip_layouts, skip_reason=skip_reason)


def _b2(export: str, family: str, call: str, val_kind: str = 'LO_SIGNED',
        val_kind2: str | None = None, dtype: str = 'float32', shape: str = '4x6',
        setup_exports: tuple[str, ...] = (), refusal_layouts: frozenset[int] = frozenset(),
        pre: str = '', post: str = '') -> OpSpec:
    vk2 = val_kind2 or val_kind
    rmask = sum(1 << i for i in refusal_layouts)
    body = (
        f'    mlx_array a0=lo_arg(in,0), a1=lo_arg(in,1), r0=mlx_array_new();\n'
        f'{pre}'
        f'    int rc={call};\n'
        f'{post}'
        f'    release(a0); release(a1);\n'
        f'    return lo_ret1(out,r0,rc);\n'
    )
    form_call = f'lo_run2(r,{val_kind},{vk2},{rmask},lo_{export[4:]});'
    return OpSpec(export=export, family=family, body=body, form_call=form_call,
                  dtype=dtype, shape=shape, seeds='11,23', setup_exports=setup_exports,
                  refusal_layouts=refusal_layouts)


def build_specs() -> list[OpSpec]:
    specs: list[OpSpec] = []

    # =========================================================================
    # 1. UNARY (unary math, predicates, copy, astype, view, fp8, *_like)
    # =========================================================================
    unary_signed = [
        'mlx_abs', 'mlx_arctan', 'mlx_arcsinh', 'mlx_ceil', 'mlx_conjugate',
        'mlx_copy', 'mlx_cos', 'mlx_cosh', 'mlx_degrees', 'mlx_erf', 'mlx_exp',
        'mlx_expm1', 'mlx_floor', 'mlx_imag', 'mlx_isfinite', 'mlx_isinf',
        'mlx_isnan', 'mlx_isneginf', 'mlx_isposinf', 'mlx_negative',
        'mlx_ones_like', 'mlx_positive', 'mlx_radians', 'mlx_real',
        'mlx_sigmoid', 'mlx_sign', 'mlx_sin', 'mlx_sinh', 'mlx_square',
        'mlx_stop_gradient', 'mlx_tan', 'mlx_tanh', 'mlx_to_fp8', 'mlx_trunc',
        'mlx_zeros_like',
    ]
    for exp in unary_signed:
        specs.append(_u1(exp, 'unary', f'{exp}(&r0,a0,s)', 'LO_SIGNED'))

    unary_pos = [
        'mlx_log', 'mlx_log10', 'mlx_log1p', 'mlx_log2',
        'mlx_reciprocal', 'mlx_rsqrt', 'mlx_sqrt',
    ]
    for exp in unary_pos:
        specs.append(_u1(exp, 'unary', f'{exp}(&r0,a0,s)', 'LO_POS'))

    for exp in ['mlx_arccos', 'mlx_arcsin', 'mlx_arctanh', 'mlx_erfinv']:
        specs.append(_u1(exp, 'unary', f'{exp}(&r0,a0,s)', 'LO_UNIT'))

    specs.append(_u1('mlx_arccosh', 'unary', 'mlx_arccosh(&r0,a0,s)', 'LO_GE1'))
    specs.append(_u1('mlx_bitwise_invert', 'unary', 'mlx_bitwise_invert(&r0,a0,s)', 'LO_INT', dtype='int32'))
    specs.append(_u1('mlx_logical_not', 'unary', 'mlx_logical_not(&r0,a0,s)', 'LO_BOOL', dtype='bool'))
    specs.append(_u1('mlx_round', 'unary', 'mlx_round(&r0,a0,1,s)', 'LO_SIGNED'))
    specs.append(_u1('mlx_nan_to_num', 'unary',
                     'mlx_nan_to_num(&r0,a0,0.0f,(mlx_optional_float){0},(mlx_optional_float){0},s)', 'LO_SIGNED'))
    specs.append(_u1('mlx_contiguous', 'unary', 'mlx_contiguous(&r0,a0,false,s)', 'LO_SIGNED'))
    specs.append(_u1('mlx_astype', 'unary', 'mlx_astype(&r0,a0,MLX_BFLOAT16,s)', 'LO_SIGNED'))
    specs.append(_u1('mlx_view', 'unary', 'mlx_view(&r0,a0,MLX_INT32,s)', 'LO_SIGNED'))
    specs.append(_u1('mlx_from_fp8', 'unary', 'mlx_from_fp8(&r0,a0,MLX_FLOAT32,s)', 'LO_FP8', dtype='uint8'))
    specs.append(_u1('mlx_ones_like_dtype', 'unary', 'mlx_ones_like_dtype(&r0,a0,MLX_FLOAT16,s)', 'LO_SIGNED'))
    specs.append(_u1('mlx_zeros_like_dtype', 'unary', 'mlx_zeros_like_dtype(&r0,a0,MLX_FLOAT16,s)', 'LO_SIGNED'))
    specs.append(_u1('mlx_full_like', 'unary', 'mlx_full_like(&r0,a0,fv,MLX_FLOAT32,s)', 'LO_SIGNED',
                     pre='    mlx_array fv=lo_f32(2.5f);\n', post='    release(fv);\n'))

    # =========================================================================
    # 2. BINARY & TERNARY ELEMENTWISE
    # =========================================================================
    binary_signed = [
        'mlx_add', 'mlx_arctan2', 'mlx_equal', 'mlx_greater', 'mlx_greater_equal',
        'mlx_less', 'mlx_less_equal', 'mlx_logaddexp', 'mlx_maximum', 'mlx_minimum',
        'mlx_multiply', 'mlx_not_equal', 'mlx_subtract',
    ]
    for exp in binary_signed:
        specs.append(_b2(exp, 'binary', f'{exp}(&r0,a0,a1,s)', 'LO_SIGNED'))

    for exp in ['mlx_divide', 'mlx_floor_divide', 'mlx_power', 'mlx_remainder']:
        specs.append(_b2(exp, 'binary', f'{exp}(&r0,a0,a1,s)', 'LO_POS'))

    specs.append(OpSpec(
        export='mlx_divmod', family='binary',
        body=(
            '    mlx_array a0=lo_arg(in,0), a1=lo_arg(in,1);\n'
            '    mlx_vector_array rv=mlx_vector_array_new();\n'
            '    int rc=mlx_divmod(&rv,a0,a1,s);\n'
            '    release(a0); release(a1);\n'
            '    return lo_retv(out,rv,rc);\n'
        ),
        form_call='lo_run2(r,LO_POS,LO_POS,0,lo_divmod);',
        dtype='float32', shape='4x6', seeds='11,23',
    ))

    for exp in ['mlx_allclose', 'mlx_isclose']:
        specs.append(_b2(exp, 'binary', f'{exp}(&r0,a0,a1,1e-5,1e-8,false,s)', 'LO_SIGNED'))
    specs.append(_b2('mlx_array_equal', 'binary', 'mlx_array_equal(&r0,a0,a1,false,s)', 'LO_SIGNED'))

    for exp in ['mlx_bitwise_and', 'mlx_bitwise_or', 'mlx_bitwise_xor']:
        specs.append(_b2(exp, 'binary', f'{exp}(&r0,a0,a1,s)', 'LO_INT', dtype='int32'))

    for exp in ['mlx_left_shift', 'mlx_right_shift']:
        specs.append(_b2(exp, 'binary', f'{exp}(&r0,a0,a1,s)', 'LO_INT', 'LO_SHIFT', dtype='uint32'))

    for exp in ['mlx_logical_and', 'mlx_logical_or', 'mlx_logical_xor']:
        specs.append(_b2(exp, 'binary', f'{exp}(&r0,a0,a1,s)', 'LO_BOOL', dtype='bool'))

    specs.append(OpSpec(
        export='mlx_clip', family='binary',
        body=(
            '    mlx_array a0=lo_arg(in,0), lo=lo_f32(-0.5f), hi=lo_f32(0.5f), r0=mlx_array_new();\n'
            '    int rc=mlx_clip(&r0,a0,lo,hi,s);\n'
            '    release(a0); release(lo); release(hi);\n'
            '    return lo_ret1(out,r0,rc);\n'
        ),
        form_call='lo_run1(r,LO_SIGNED,0,0,lo_clip);',
        dtype='float32', shape='4x6', seeds='11',
    ))
    specs.append(OpSpec(
        export='mlx_where', family='binary',
        body=(
            '    mlx_array c=lo_arg(in,0), a=lo_arg(in,1), b=lo_arg(in,2), r0=mlx_array_new();\n'
            '    int rc=mlx_where(&r0,c,a,b,s);\n'
            '    release(c); release(a); release(b);\n'
            '    return lo_ret1(out,r0,rc);\n'
        ),
        form_call='lo_run_where(r,0,lo_where);',
        dtype='float32', shape='4x6', seeds='11,23,37',
    ))
    specs.append(OpSpec(
        export='mlx_masked_scatter', family='binary',
        body=(
            '    mlx_array dst=lo_arg(in,0), m=lo_arg(in,1), src=lo_arg(in,2), r0=mlx_array_new();\n'
            '    int rc=mlx_masked_scatter(&r0,dst,m,src,s);\n'
            '    release(dst); release(m); release(src);\n'
            '    return lo_ret1(out,r0,rc);\n'
        ),
        form_call='lo_run_masked_scatter(r,0,lo_masked_scatter);',
        dtype='float32', shape='4x6', seeds='11,23,37',
    ))

    # =========================================================================
    # 3. REDUCE, SOFTMAX, CROSS_ENTROPY, SCAN, SORT, TOPK, PARTITION, UNIQUE
    # =========================================================================
    empty_ref = frozenset({4})
    for base, dt, vk, ref_all, ref_ax in [
        ('all', 'bool', 'LO_BOOL', frozenset(), frozenset()),
        ('any', 'bool', 'LO_BOOL', frozenset(), frozenset()),
        ('count_nonzero', 'float32', 'LO_SIGNED', frozenset(), frozenset()),
        ('logsumexp', 'float32', 'LO_SIGNED', empty_ref, empty_ref),
        ('max', 'float32', 'LO_SIGNED', empty_ref, frozenset()),
        ('mean', 'float32', 'LO_SIGNED', frozenset(), frozenset()),
        ('median', 'float32', 'LO_SIGNED', empty_ref, frozenset()),
        ('min', 'float32', 'LO_SIGNED', empty_ref, frozenset()),
        ('prod', 'float32', 'LO_POS', frozenset(), frozenset()),
        ('sum', 'float32', 'LO_SIGNED', frozenset(), frozenset()),
    ]:
        specs.append(_u1(f'mlx_{base}', 'reduce', f'mlx_{base}(&r0,a0,false,s)', vk, dtype=dt, refusal_layouts=ref_all))
        specs.append(_u1(f'mlx_{base}_axis', 'reduce', f'mlx_{base}_axis(&r0,a0,1,false,s)', vk, dtype=dt, refusal_layouts=ref_ax))
        specs.append(_u1(f'mlx_{base}_axes', 'reduce', f'mlx_{base}_axes(&r0,a0,(int[]){{1}},1,true,s)', vk, dtype=dt, refusal_layouts=ref_ax))

    for base in ['argmax', 'argmin']:
        specs.append(_u1(f'mlx_{base}', 'reduce', f'mlx_{base}(&r0,a0,false,s)', 'LO_SIGNED', refusal_layouts=empty_ref))
        specs.append(_u1(f'mlx_{base}_axis', 'reduce', f'mlx_{base}_axis(&r0,a0,1,false,s)', 'LO_SIGNED', refusal_layouts=empty_ref))

    for base in ['std', 'var']:
        specs.append(_u1(f'mlx_{base}', 'reduce', f'mlx_{base}(&r0,a0,false,0,s)', 'LO_SIGNED'))
        specs.append(_u1(f'mlx_{base}_axis', 'reduce', f'mlx_{base}_axis(&r0,a0,1,false,0,s)', 'LO_SIGNED'))
        specs.append(_u1(f'mlx_{base}_axes', 'reduce', f'mlx_{base}_axes(&r0,a0,(int[]){{1}},1,true,0,s)', 'LO_SIGNED'))

    specs.append(_u1('mlx_number_of_elements', 'reduce',
                     'mlx_number_of_elements(&r0,a0,(int[]){1},1,false,MLX_INT32,s)', 'LO_SIGNED'))
    specs.append(_u1('mlx_softmax', 'reduce', 'mlx_softmax(&r0,a0,false,s)', 'LO_SIGNED'))
    specs.append(_u1('mlx_softmax_axis', 'reduce', 'mlx_softmax_axis(&r0,a0,1,false,s)', 'LO_SIGNED'))
    specs.append(_u1('mlx_softmax_axes', 'reduce', 'mlx_softmax_axes(&r0,a0,(int[]){1},1,false,s)', 'LO_SIGNED'))
    specs.append(OpSpec(
        export='mlx_fast_cross_entropy', family='reduce',
        body=(
            '    mlx_array logits=lo_arg(in,0), tgt=lo_arg(in,1), r0=mlx_array_new();\n'
            '    int rc=mlx_fast_cross_entropy(&r0,logits,tgt,s);\n'
            '    release(logits); release(tgt);\n'
            '    return lo_ret1(out,r0,rc);\n'
        ),
        form_call='lo_run_cross_entropy(r,16,lo_fast_cross_entropy);',
        dtype='float32', shape='4x6', seeds='11,23',
        refusal_layouts=empty_ref,
    ))

    # Scans
    for base in ['cummax', 'cummin', 'logcumsumexp']:
        specs.append(_u1(f'mlx_{base}', 'reduce', f'mlx_{base}(&r0,a0,false,true,s)', 'LO_SIGNED'))
        specs.append(_u1(f'mlx_{base}_axis', 'reduce', f'mlx_{base}_axis(&r0,a0,1,false,true,s)', 'LO_SIGNED'))
    for base, vk in [('cumprod', 'LO_POS'), ('cumsum', 'LO_SIGNED')]:
        specs.append(_u1(f'mlx_{base}', 'reduce',
                         f'mlx_{base}(&r0,a0,false,true,(mlx_optional_dtype){{0}},s)', vk))
        specs.append(_u1(f'mlx_{base}_axis', 'reduce',
                         f'mlx_{base}_axis(&r0,a0,1,false,true,(mlx_optional_dtype){{0}},s)', vk))

    # Sort / TopK / Partition / Unique
    specs.append(_u1('mlx_sort', 'reduce', 'mlx_sort(&r0,a0,s)', 'LO_SIGNED'))
    specs.append(_u1('mlx_sort_axis', 'reduce', 'mlx_sort_axis(&r0,a0,1,s)', 'LO_SIGNED'))
    specs.append(_u1('mlx_argsort', 'reduce', 'mlx_argsort(&r0,a0,s)', 'LO_SIGNED'))
    specs.append(_u1('mlx_argsort_axis', 'reduce', 'mlx_argsort_axis(&r0,a0,1,s)', 'LO_SIGNED'))
    specs.append(_u1('mlx_partition', 'reduce', 'mlx_partition(&r0,a0,2,s)', 'LO_SIGNED', refusal_layouts=empty_ref))
    specs.append(_u1('mlx_partition_axis', 'reduce', 'mlx_partition_axis(&r0,a0,2,1,s)', 'LO_SIGNED'))
    specs.append(_u1('mlx_argpartition', 'reduce', 'mlx_argpartition(&r0,a0,2,s)', 'LO_SIGNED', refusal_layouts=empty_ref))
    specs.append(_u1('mlx_argpartition_axis', 'reduce', 'mlx_argpartition_axis(&r0,a0,2,1,s)', 'LO_SIGNED'))
    specs.append(_u1('mlx_topk', 'reduce', 'mlx_topk(&r0,a0,2,s)', 'LO_SIGNED', refusal_layouts=empty_ref))
    specs.append(_u1('mlx_topk_axis', 'reduce', 'mlx_topk_axis(&r0,a0,2,1,s)', 'LO_SIGNED'))
    specs.append(_u1_vec('mlx_unique', 'reduce',
                         'mlx_unique(&rv,a0,6,true,true,true,none,s)', 'LO_SMALL_INT', dtype='int32',
                         refusal_layouts=empty_ref))

    # =========================================================================
    # 4. MOVEMENT (shape, view, join, split, pad, roll, flip, diag, tri)
    # =========================================================================
    for exp in ['mlx_atleast_1d', 'mlx_atleast_2d', 'mlx_atleast_3d',
                'mlx_flip', 'mlx_matrix_transpose', 'mlx_trace', 'mlx_transpose']:
        specs.append(_u1(exp, 'movement', f'{exp}(&r0,a0,s)', 'LO_SIGNED'))

    specs.append(_u1('mlx_broadcast_to', 'movement',
                     'mlx_broadcast_to(&r0,a0,(int[]){mlx_array_dim(a0,0),6},2,s)',
                     'LO_SIGNED', shape='4x1'))
    specs.append(OpSpec(
        export='mlx_broadcast_arrays', family='movement',
        body=(
            '    mlx_vector_array rv=mlx_vector_array_new();\n'
            '    int rc=mlx_broadcast_arrays(&rv,in,s);\n'
            '    return lo_retv(out,rv,rc);\n'
        ),
        form_call='lo_run_bcast_arrays(r,0,lo_broadcast_arrays);',
        dtype='float32', shape='4x6', seeds='11,23',
    ))
    for exp, call in [
        ('mlx_concatenate', 'mlx_concatenate(&r0,in,s)'),
        ('mlx_concatenate_axis', 'mlx_concatenate_axis(&r0,in,1,s)'),
        ('mlx_stack', 'mlx_stack(&r0,in,s)'),
        ('mlx_stack_axis', 'mlx_stack_axis(&r0,in,1,s)'),
    ]:
        specs.append(OpSpec(
            export=exp, family='movement',
            body=(
                f'    mlx_array r0=mlx_array_new();\n'
                f'    int rc={call};\n'
                f'    return lo_ret1(out,r0,rc);\n'
            ),
            form_call=f'lo_run2(r,LO_SIGNED,LO_SIGNED,0,lo_{exp[4:]});',
            dtype='float32', shape='4x6', seeds='11,23',
        ))
    specs.append(OpSpec(
        export='mlx_depends', family='movement',
        body=(
            '    mlx_array a0=lo_arg(in,0), a1=lo_arg(in,1);\n'
            '    mlx_vector_array v0=mlx_vector_array_new_data(&a0,1);\n'
            '    mlx_vector_array v1=mlx_vector_array_new_data(&a1,1);\n'
            '    mlx_vector_array rv=mlx_vector_array_new();\n'
            '    int rc=mlx_depends(&rv,v0,v1);\n'
            '    OK(mlx_vector_array_free(v0)); OK(mlx_vector_array_free(v1));\n'
            '    release(a0); release(a1);\n'
            '    return lo_retv(out,rv,rc);\n'
        ),
        form_call='lo_run2(r,LO_SIGNED,LO_SIGNED,0,lo_depends);',
        dtype='float32', shape='4x6', seeds='11,23',
    ))
    specs.append(_u1('mlx_diag', 'movement', 'mlx_diag(&r0,a0,0,s)', 'LO_SIGNED'))
    specs.append(_u1('mlx_diagonal', 'movement', 'mlx_diagonal(&r0,a0,0,0,1,s)', 'LO_SIGNED'))
    specs.append(_u1('mlx_diff', 'movement', 'mlx_diff(&r0,a0,1,1,s)', 'LO_SIGNED'))
    specs.append(_u1('mlx_expand_dims', 'movement', 'mlx_expand_dims(&r0,a0,1,s)', 'LO_SIGNED'))
    specs.append(_u1('mlx_expand_dims_axes', 'movement', 'mlx_expand_dims_axes(&r0,a0,(int[]){0,-1},2,s)', 'LO_SIGNED'))
    specs.append(_u1('mlx_flatten', 'movement', 'mlx_flatten(&r0,a0,0,1,s)', 'LO_SIGNED'))
    specs.append(_u1('mlx_unflatten', 'movement', 'mlx_unflatten(&r0,a0,1,(int[]){2,3},2,s)', 'LO_SIGNED'))
    specs.append(_u1('mlx_flip_axis', 'movement', 'mlx_flip_axis(&r0,a0,1,s)', 'LO_SIGNED'))
    specs.append(_u1('mlx_flip_axes', 'movement', 'mlx_flip_axes(&r0,a0,(int[]){0,1},2,s)', 'LO_SIGNED'))
    specs.append(_u1('mlx_full', 'movement',
                     'mlx_full(&r0,(int[]){mlx_array_dim(a0,0),6},2,a0,MLX_FLOAT32,s)', 'LO_SIGNED'))
    specs.append(OpSpec(
        export='mlx_meshgrid', family='movement',
        body=(
            '    mlx_vector_array rv=mlx_vector_array_new();\n'
            '    int rc=mlx_meshgrid(&rv,in,false,"xy",s);\n'
            '    return lo_retv(out,rv,rc);\n'
        ),
        form_call='lo_run_meshgrid(r,0,lo_meshgrid);',
        dtype='float32', shape='4', seeds='11,23',
    ))
    specs.append(_u1('mlx_moveaxis', 'movement', 'mlx_moveaxis(&r0,a0,0,1,s)', 'LO_SIGNED'))
    specs.append(_u1('mlx_pad', 'movement',
                     'mlx_pad(&r0,a0,(int[]){0,1},2,(int[]){1,1},2,(int[]){1,1},2,pv,"constant",s)',
                     'LO_SIGNED', pre='    mlx_array pv=lo_f32(0.5f);\n', post='    release(pv);\n'))
    specs.append(_u1('mlx_pad_symmetric', 'movement',
                     'mlx_pad_symmetric(&r0,a0,1,pv,"constant",s)',
                     'LO_SIGNED', pre='    mlx_array pv=lo_f32(0.5f);\n', post='    release(pv);\n'))
    specs.append(_u1('mlx_repeat', 'movement', 'mlx_repeat(&r0,a0,2,s)', 'LO_SIGNED'))
    specs.append(_u1('mlx_repeat_axis', 'movement', 'mlx_repeat_axis(&r0,a0,2,1,s)', 'LO_SIGNED'))
    specs.append(_u1('mlx_reshape', 'movement', 'mlx_reshape(&r0,a0,(int[]){-1,3},2,s)', 'LO_SIGNED'))
    specs.append(_u1('mlx_roll', 'movement', 'mlx_roll(&r0,a0,(int[]){1},1,s)', 'LO_SIGNED'))
    specs.append(_u1('mlx_roll_axis', 'movement', 'mlx_roll_axis(&r0,a0,(int[]){1},1,1,s)', 'LO_SIGNED'))
    specs.append(_u1('mlx_roll_axes', 'movement', 'mlx_roll_axes(&r0,a0,(int[]){1,2},2,(int[]){0,1},2,s)', 'LO_SIGNED'))
    specs.append(_u1('mlx_slice', 'movement',
                     'mlx_slice(&r0,a0,(int[]){0,1},2,(int[]){4,5},2,(int[]){1,2},2,s)', 'LO_SIGNED'))
    specs.append(_u1('mlx_slice_dynamic', 'movement',
                     'mlx_slice_dynamic(&r0,a0,st,(int[]){0,1},2,(int[]){2,3},2,s)',
                     'LO_SIGNED', refusal_layouts=empty_ref,
                     pre='    mlx_array st=mlx_array_new_data((int32_t[]){0,1},(int[]){2},1,MLX_INT32);\n',
                     post='    release(st);\n'))
    specs.append(_u1('mlx_as_strided', 'movement',
                     'mlx_as_strided(&r0,a0,(int[]){mlx_array_dim(a0,0)==0?0:2,3},2,(int64_t[]){3,1},2,0,s)',
                     'LO_SIGNED'))
    specs.append(_u1_vec('mlx_split', 'movement', 'mlx_split(&rv,a0,2,1,s)', 'LO_SIGNED'))
    specs.append(_u1_vec('mlx_split_sections', 'movement', 'mlx_split_sections(&rv,a0,(int[]){2,4},2,1,s)', 'LO_SIGNED'))
    specs.append(_u1('mlx_squeeze', 'movement', 'mlx_squeeze(&r0,a0,s)', 'LO_SIGNED', shape='1x4x6', empty_axis=1))
    specs.append(_u1('mlx_squeeze_axis', 'movement', 'mlx_squeeze_axis(&r0,a0,0,s)', 'LO_SIGNED', shape='1x4x6', empty_axis=1))
    specs.append(_u1('mlx_squeeze_axes', 'movement', 'mlx_squeeze_axes(&r0,a0,(int[]){0},1,s)', 'LO_SIGNED', shape='1x4x6', empty_axis=1))
    specs.append(_u1('mlx_swapaxes', 'movement', 'mlx_swapaxes(&r0,a0,0,1,s)', 'LO_SIGNED'))
    specs.append(_u1('mlx_tile', 'movement', 'mlx_tile(&r0,a0,(int[]){2,1},2,s)', 'LO_SIGNED'))
    specs.append(_u1('mlx_trace_axes', 'movement', 'mlx_trace_axes(&r0,a0,0,0,1,MLX_FLOAT32,s)', 'LO_SIGNED'))
    specs.append(_u1('mlx_transpose_axes', 'movement', 'mlx_transpose_axes(&r0,a0,(int[]){1,0},2,s)', 'LO_SIGNED'))
    specs.append(_u1('mlx_tril', 'movement', 'mlx_tril(&r0,a0,0,s)', 'LO_SIGNED'))
    specs.append(_u1('mlx_triu', 'movement', 'mlx_triu(&r0,a0,0,s)', 'LO_SIGNED'))
    specs.append(_u1_vec('mlx_unstack', 'movement', 'mlx_unstack(&rv,a0,s)', 'LO_SIGNED'))
    specs.append(_u1_vec('mlx_unstack_axis', 'movement', 'mlx_unstack_axis(&rv,a0,1,s)', 'LO_SIGNED'))

    # =========================================================================
    # 5. INDEXING (take, gather, scatter, put, slice_update, searchsorted)
    # =========================================================================
    specs.append(_u1('mlx_take', 'indexing', 'mlx_take(&r0,a0,idx,s)', 'LO_SIGNED',
                     refusal_layouts=empty_ref,
                     pre='    mlx_array idx=mlx_array_new_data((int32_t[]){0,2,5,1},(int[]){2,2},2,MLX_INT32);\n',
                     post='    release(idx);\n'))
    specs.append(_u1('mlx_take_axis', 'indexing', 'mlx_take_axis(&r0,a0,idx,1,s)', 'LO_SIGNED',
                     pre='    mlx_array idx=mlx_array_new_data((int32_t[]){0,3,5},(int[]){3},1,MLX_INT32);\n',
                     post='    release(idx);\n'))
    specs.append(OpSpec(
        export='mlx_take_along_axis', family='indexing',
        body=(
            '    mlx_array a0=lo_arg(in,0), idx=lo_arg(in,1), r0=mlx_array_new();\n'
            '    int rc=mlx_take_along_axis(&r0,a0,idx,1,s);\n'
            '    release(a0); release(idx);\n'
            '    return lo_ret1(out,r0,rc);\n'
        ),
        form_call='lo_run_along_axis2(r,0,lo_take_along_axis);',
        dtype='float32', shape='4x6', seeds='11',
    ))
    for exp in ['mlx_put_along_axis', 'mlx_scatter_add_axis']:
        specs.append(OpSpec(
            export=exp, family='indexing',
            body=(
                f'    mlx_array a0=lo_arg(in,0), idx=lo_arg(in,1), val=lo_arg(in,2), r0=mlx_array_new();\n'
                f'    int rc={exp}(&r0,a0,idx,val,1,s);\n'
                f'    release(a0); release(idx); release(val);\n'
                f'    return lo_ret1(out,r0,rc);\n'
            ),
            form_call=f'lo_run_along_axis3(r,0,lo_{exp[4:]});',
            dtype='float32', shape='4x6', seeds='11,23',
        ))
    specs.append(OpSpec(
        export='mlx_gather', family='indexing',
        body=(
            '    mlx_array a0=lo_arg(in,0), idx=lo_arg(in,1), r0=mlx_array_new();\n'
            '    mlx_vector_array iv=mlx_vector_array_new_data(&idx,1);\n'
            '    int sl[2]={mlx_array_dim(a0,0),1};\n'
            '    int rc=mlx_gather(&r0,a0,iv,(int[]){1},1,sl,2,s);\n'
            '    OK(mlx_vector_array_free(iv));\n'
            '    release(a0); release(idx);\n'
            '    return lo_ret1(out,r0,rc);\n'
        ),
        form_call='lo_run_gather(r,0,lo_gather);',
        dtype='float32', shape='4x6', seeds='11',
    ))
    for exp in ['mlx_scatter', 'mlx_scatter_add', 'mlx_scatter_max', 'mlx_scatter_min', 'mlx_scatter_prod']:
        specs.append(OpSpec(
            export=exp, family='indexing',
            body=(
                f'    mlx_array a0=lo_arg(in,0), idx=lo_arg(in,1), upd=lo_arg(in,2), r0=mlx_array_new();\n'
                f'    mlx_vector_array iv=mlx_vector_array_new_data(&idx,1);\n'
                f'    int rc={exp}(&r0,a0,iv,upd,(int[]){{1}},1,s);\n'
                f'    OK(mlx_vector_array_free(iv));\n'
                f'    release(a0); release(idx); release(upd);\n'
                f'    return lo_ret1(out,r0,rc);\n'
            ),
            form_call=f'lo_run_scatter(r,0,lo_{exp[4:]});',
            dtype='float32', shape='4x6', seeds='11,23',
        ))
    for exp in ['mlx_slice_update', 'mlx_slice_update_add', 'mlx_slice_update_max',
                'mlx_slice_update_min', 'mlx_slice_update_prod']:
        specs.append(OpSpec(
            export=exp, family='indexing',
            body=(
                f'    mlx_array a0=lo_arg(in,0), upd=lo_arg(in,1), r0=mlx_array_new();\n'
                f'    int d0=mlx_array_dim(a0,0);\n'
                f'    int rc={exp}(&r0,a0,upd,(int[]){{0,1}},2,(int[]){{d0==0?0:2,4}},2,(int[]){{1,1}},2,s);\n'
                f'    release(a0); release(upd);\n'
                f'    return lo_ret1(out,r0,rc);\n'
            ),
            form_call=f'lo_run_slice_upd(r,0,lo_{exp[4:]});',
            dtype='float32', shape='4x6', seeds='11,23',
        ))
    specs.append(OpSpec(
        export='mlx_slice_update_dynamic', family='indexing',
        body=(
            '    mlx_array a0=lo_arg(in,0), upd=lo_arg(in,1), r0=mlx_array_new();\n'
            '    mlx_array st=mlx_array_new_data((int32_t[]){0,1},(int[]){2},1,MLX_INT32);\n'
            '    int rc=mlx_slice_update_dynamic(&r0,a0,upd,st,(int[]){0,1},2,s);\n'
            '    release(st); release(a0); release(upd);\n'
            '    return lo_ret1(out,r0,rc);\n'
        ),
        form_call='lo_run_slice_upd(r,0,lo_slice_update_dynamic);',
        dtype='float32', shape='4x6', seeds='11,23',
    ))
    specs.append(OpSpec(
        export='mlx_searchsorted', family='indexing',
        body=(
            '    mlx_array seq=lo_arg(in,0), vals=lo_arg(in,1), r0=mlx_array_new();\n'
            '    int rc=mlx_searchsorted(&r0,seq,vals,"left",s);\n'
            '    release(seq); release(vals);\n'
            '    return lo_ret1(out,r0,rc);\n'
        ),
        form_call='lo_run_searchsorted(r,0,lo_searchsorted);',
        dtype='float32', shape='6', seeds='11,23',
    ))

    # =========================================================================
    # 6. MATMUL, CONTRACTIONS, CONV, NORM, ROPE, SDPA, GDN
    # =========================================================================
    specs.append(OpSpec(
        export='mlx_matmul', family='matmul',
        body=(
            '    mlx_array a0=lo_arg(in,0), a1=lo_arg(in,1), r0=mlx_array_new();\n'
            '    int rc=mlx_matmul(&r0,a0,a1,s);\n'
            '    release(a0); release(a1);\n'
            '    return lo_ret1(out,r0,rc);\n'
        ),
        form_call='lo_run_mm(r,0,lo_matmul);',
        dtype='float32', shape='4x6', seeds='11,23',
    ))
    specs.append(OpSpec(
        export='mlx_addmm', family='matmul',
        body=(
            '    mlx_array c=lo_arg(in,0), a=lo_arg(in,1), b=lo_arg(in,2), r0=mlx_array_new();\n'
            '    int rc=mlx_addmm(&r0,c,a,b,1.0f,0.5f,s);\n'
            '    release(c); release(a); release(b);\n'
            '    return lo_ret1(out,r0,rc);\n'
        ),
        form_call='lo_run_addmm(r,0,lo_addmm);',
        dtype='float32', shape='4x6', seeds='11,23,37',
    ))
    specs.append(_b2('mlx_inner', 'matmul', 'mlx_inner(&r0,a0,a1,s)', 'LO_SIGNED'))
    specs.append(_b2('mlx_outer', 'matmul', 'mlx_outer(&r0,a0,a1,s)', 'LO_SIGNED', shape='6'))
    specs.append(_b2('mlx_kron', 'matmul', 'mlx_kron(&r0,a0,a1,s)', 'LO_SIGNED', shape='2x3', refusal_layouts=empty_ref))
    specs.append(_b2('mlx_vecdot', 'matmul', 'mlx_vecdot(&r0,a0,a1,1,s)', 'LO_SIGNED'))
    specs.append(OpSpec(
        export='mlx_tensordot', family='matmul',
        body=(
            '    mlx_array a0=lo_arg(in,0), a1=lo_arg(in,1), r0=mlx_array_new();\n'
            '    int rc=mlx_tensordot(&r0,a0,a1,(int[]){1},1,(int[]){0},1,s);\n'
            '    release(a0); release(a1);\n'
            '    return lo_ret1(out,r0,rc);\n'
        ),
        form_call='lo_run_mm(r,0,lo_tensordot);',
        dtype='float32', shape='4x6', seeds='11,23',
    ))
    specs.append(OpSpec(
        export='mlx_tensordot_axis', family='matmul',
        body=(
            '    mlx_array a0=lo_arg(in,0), a1=lo_arg(in,1), r0=mlx_array_new();\n'
            '    int rc=mlx_tensordot_axis(&r0,a0,a1,1,s);\n'
            '    release(a0); release(a1);\n'
            '    return lo_ret1(out,r0,rc);\n'
        ),
        form_call='lo_run_mm(r,0,lo_tensordot_axis);',
        dtype='float32', shape='4x6', seeds='11,23',
    ))
    specs.append(OpSpec(
        export='mlx_einsum', family='matmul',
        body=(
            '    mlx_array r0=mlx_array_new();\n'
            '    int rc=mlx_einsum(&r0,"ij,jk->ik",in,s);\n'
            '    return lo_ret1(out,r0,rc);\n'
        ),
        form_call='lo_run_mm(r,0,lo_einsum);',
        dtype='float32', shape='4x6', seeds='11,23',
    ))
    specs.append(OpSpec(
        export='mlx_block_masked_mm', family='matmul',
        body=(
            '    mlx_array a0=lo_arg(in,0), a1=lo_arg(in,1), r0=mlx_array_new();\n'
            '    int rc=mlx_block_masked_mm(&r0,a0,a1,32,none,none,none,s);\n'
            '    release(a0); release(a1);\n'
            '    return lo_ret1(out,r0,rc);\n'
        ),
        form_call='lo_run_block_mm(r,0,lo_block_masked_mm);',
        dtype='float32', shape='4x32', seeds='11,23',
    ))
    specs.append(OpSpec(
        export='mlx_segmented_mm', family='matmul',
        body=(
            '    mlx_array a0=lo_arg(in,0), a1=lo_arg(in,1), r0=mlx_array_new();\n'
            '    mlx_array seg=mlx_array_new_data((int32_t[]){0,4,4,8},(int[]){2,2},2,MLX_INT32);\n'
            '    int rc=mlx_segmented_mm(&r0,a0,a1,seg,s);\n'
            '    release(seg); release(a0); release(a1);\n'
            '    return lo_ret1(out,r0,rc);\n'
        ),
        form_call='lo_run_seg_mm(r,0,lo_segmented_mm);',
        dtype='float32', shape='4x8', seeds='11,23',
    ))
    specs.append(OpSpec(
        export='mlx_gather_mm', family='matmul',
        body=(
            '    mlx_array a0=lo_arg(in,0), a1=lo_arg(in,1), r0=mlx_array_new();\n'
            '    mlx_array ridx=mlx_array_new_data((int32_t[]){0,1},(int[]){2},1,MLX_INT32);\n'
            '    int rc=mlx_gather_mm(&r0,a0,a1,none,ridx,false,s);\n'
            '    release(ridx); release(a0); release(a1);\n'
            '    return lo_ret1(out,r0,rc);\n'
        ),
        form_call='lo_run_gather_mm(r,0,lo_gather_mm);',
        dtype='float32', shape='2x1x6', seeds='11,23',
    ))
    specs.append(OpSpec(
        export='mlx_conv1d', family='matmul',
        body=(
            '    mlx_array a0=lo_arg(in,0), w=lo_arg(in,1), r0=mlx_array_new();\n'
            '    int rc=mlx_conv1d(&r0,a0,w,1,0,1,1,s);\n'
            '    release(a0); release(w);\n'
            '    return lo_ret1(out,r0,rc);\n'
        ),
        form_call='lo_run_conv1d(r,0,lo_conv1d);',
        dtype='float32', shape='2x6x4', seeds='11,23',
    ))
    specs.append(OpSpec(
        export='mlx_conv2d', family='matmul',
        body=(
            '    mlx_array a0=lo_arg(in,0), w=lo_arg(in,1), r0=mlx_array_new();\n'
            '    int rc=mlx_conv2d(&r0,a0,w,1,1,0,0,1,1,1,s);\n'
            '    release(a0); release(w);\n'
            '    return lo_ret1(out,r0,rc);\n'
        ),
        form_call='lo_run_conv2d(r,0,lo_conv2d);',
        dtype='float32', shape='2x4x4x2', seeds='11,23',
    ))
    specs.append(OpSpec(
        export='mlx_conv3d', family='matmul',
        body=(
            '    mlx_array a0=lo_arg(in,0), w=lo_arg(in,1), r0=mlx_array_new();\n'
            '    int rc=mlx_conv3d(&r0,a0,w,1,1,1,0,0,0,1,1,1,1,s);\n'
            '    release(a0); release(w);\n'
            '    return lo_ret1(out,r0,rc);\n'
        ),
        form_call='lo_run_conv3d(r,0,lo_conv3d);',
        dtype='float32', shape='2x3x3x3x2', seeds='11,23',
    ))
    specs.append(OpSpec(
        export='mlx_conv_general', family='matmul',
        body=(
            '    mlx_array a0=lo_arg(in,0), w=lo_arg(in,1), r0=mlx_array_new();\n'
            '    int one=1, zero=0;\n'
            '    int rc=mlx_conv_general(&r0,a0,w,&one,1,&zero,1,&zero,1,&one,1,&one,1,1,false,s);\n'
            '    release(a0); release(w);\n'
            '    return lo_ret1(out,r0,rc);\n'
        ),
        form_call='lo_run_conv1d(r,0,lo_conv_general);',
        dtype='float32', shape='2x6x4', seeds='11,23',
    ))
    specs.append(OpSpec(
        export='mlx_conv_transpose1d', family='matmul',
        body=(
            '    mlx_array a0=lo_arg(in,0), w=lo_arg(in,1), r0=mlx_array_new();\n'
            '    int rc=mlx_conv_transpose1d(&r0,a0,w,1,0,1,0,1,s);\n'
            '    release(a0); release(w);\n'
            '    return lo_ret1(out,r0,rc);\n'
        ),
        form_call='lo_run_conv1d(r,0,lo_conv_transpose1d);',
        dtype='float32', shape='2x6x4', seeds='11,23',
    ))
    specs.append(OpSpec(
        export='mlx_conv_transpose2d', family='matmul',
        body=(
            '    mlx_array a0=lo_arg(in,0), w=lo_arg(in,1), r0=mlx_array_new();\n'
            '    int rc=mlx_conv_transpose2d(&r0,a0,w,1,1,0,0,1,1,0,0,1,s);\n'
            '    release(a0); release(w);\n'
            '    return lo_ret1(out,r0,rc);\n'
        ),
        form_call='lo_run_conv2d(r,0,lo_conv_transpose2d);',
        dtype='float32', shape='2x4x4x2', seeds='11,23',
    ))
    specs.append(OpSpec(
        export='mlx_conv_transpose3d', family='matmul',
        body=(
            '    mlx_array a0=lo_arg(in,0), w=lo_arg(in,1), r0=mlx_array_new();\n'
            '    int rc=mlx_conv_transpose3d(&r0,a0,w,1,1,1,0,0,0,1,1,1,0,0,0,1,s);\n'
            '    release(a0); release(w);\n'
            '    return lo_ret1(out,r0,rc);\n'
        ),
        form_call='lo_run_conv3d(r,0,lo_conv_transpose3d);',
        dtype='float32', shape='2x3x3x3x2', seeds='11,23',
    ))
    # Stock MLX 0.33.0 bug: layer_norm.metal:55,70,114, rms_norm.metal:70, and random.metal:83-85
    # take unsigned uint strides, so reversed 1-D inputs (stride -1) read out-of-bounds in stock MLX.
    stock_rev1d_ub = frozenset({2})
    stock_rev1d_reason = 'Stock MLX 0.33.0 unsigned-stride OOB read on reversed 1-D input (layer_norm/rms_norm/random)'
    specs.append(OpSpec(
        export='mlx_fast_rms_norm', family='matmul',
        body=(
            '    mlx_array a0=lo_arg(in,0), w=lo_arg(in,1), r0=mlx_array_new();\n'
            '    int rc=mlx_fast_rms_norm(&r0,a0,w,1e-5f,s);\n'
            '    release(a0); release(w);\n'
            '    return lo_ret1(out,r0,rc);\n'
        ),
        form_call='lo_run_norm(r,false,0,lo_fast_rms_norm);',
        dtype='float32', shape='4x8', seeds='11,23',
        skip_layouts=stock_rev1d_ub, skip_reason=stock_rev1d_reason,
    ))
    specs.append(OpSpec(
        export='mlx_fast_layer_norm', family='matmul',
        body=(
            '    mlx_array a0=lo_arg(in,0), w=lo_arg(in,1), b=lo_arg(in,2), r0=mlx_array_new();\n'
            '    int rc=mlx_fast_layer_norm(&r0,a0,w,b,1e-5f,s);\n'
            '    release(a0); release(w); release(b);\n'
            '    return lo_ret1(out,r0,rc);\n'
        ),
        form_call='lo_run_norm(r,true,0,lo_fast_layer_norm);',
        dtype='float32', shape='4x8', seeds='11,23,37',
        skip_layouts=stock_rev1d_ub, skip_reason=stock_rev1d_reason,
    ))
    specs.append(_u1('mlx_fast_rope', 'matmul',
                     'mlx_fast_rope(&r0,a0,8,false,(mlx_optional_float){10000.0f,true},1.0f,2,none,s)',
                     'LO_SIGNED', shape='2x2x4x8'))
    specs.append(_u1('mlx_fast_rope_dynamic', 'matmul',
                     'mlx_fast_rope_dynamic(&r0,a0,8,false,(mlx_optional_float){10000.0f,true},1.0f,off,none,s)',
                     'LO_SIGNED', shape='2x2x4x8',
                     pre='    mlx_array off=lo_i32(2);\n', post='    release(off);\n'))
    specs.append(OpSpec(
        export='mlx_fast_scaled_dot_product_attention', family='matmul',
        body=(
            '    mlx_array q=lo_arg(in,0), k=lo_arg(in,1), v=lo_arg(in,2), r0=mlx_array_new();\n'
            '#ifdef OLD_SDPA\n'
            '    int rc=mlx_fast_scaled_dot_product_attention(&r0,q,k,v,0.25f,"",none,none,false,s);\n'
            '#else\n'
            '    int rc=mlx_fast_scaled_dot_product_attention(&r0,q,k,v,0.25f,-1,"",none,none,false,s);\n'
            '#endif\n'
            '    release(q); release(k); release(v);\n'
            '    return lo_ret1(out,r0,rc);\n'
        ),
        form_call='lo_run_sdpa(r,0,lo_fast_scaled_dot_product_attention);',
        dtype='float32', shape='2x2x4x16', seeds='11,23,37',
    ))
    specs.append(OpSpec(
        export='mlx_fast_gated_delta_update', family='matmul',
        body=(
            '    mlx_array q=lo_arg(in,0), k=lo_arg(in,1), v=lo_arg(in,2), g=lo_arg(in,3), b=lo_arg(in,4);\n'
            '    mlx_vector_array rv=mlx_vector_array_new();\n'
            '    int rc=mlx_fast_gated_delta_update(&rv,q,k,v,g,b,none,none,s);\n'
            '    release(q); release(k); release(v); release(g); release(b);\n'
            '    return lo_retv(out,rv,rc);\n'
        ),
        form_call='lo_run_gdn(r,0,lo_fast_gated_delta_update);',
        dtype='float32', shape='2x2x2x8', seeds='11,23,37,53',
    ))

    # =========================================================================
    # 7. QUANT (quantize, dequantize, qmm, gather_qmm, qqmm, gather_qqmm)
    # =========================================================================
    specs.append(_u1_vec('mlx_quantize', 'quant',
                         'mlx_quantize(&rv,a0,(mlx_optional_int){32,true},(mlx_optional_int){4,true},"affine",none,s)',
                         'LO_SIGNED', shape='4x64'))
    specs.append(OpSpec(
        export='mlx_dequantize', family='quant',
        body=(
            '    mlx_array w=lo_arg(in,0), sc=lo_arg(in,1), bi=lo_arg(in,2), r0=mlx_array_new();\n'
            '    int rc=mlx_dequantize(&r0,w,sc,bi,(mlx_optional_int){32,true},(mlx_optional_int){4,true},"affine",none,(mlx_optional_dtype){MLX_FLOAT32,true},s);\n'
            '    release(w); release(sc); release(bi);\n'
            '    return lo_ret1(out,r0,rc);\n'
        ),
        form_call='lo_run_dequant(r,0,lo_dequantize);',
        dtype='float32', shape='4x64', seeds='11',
        setup_exports=('mlx_quantize',),
    ))
    specs.append(OpSpec(
        export='mlx_quantized_matmul', family='quant',
        body=(
            '    mlx_array x=lo_arg(in,0), w=lo_arg(in,1), sc=lo_arg(in,2), bi=lo_arg(in,3), r0=mlx_array_new();\n'
            '    int rc=mlx_quantized_matmul(&r0,x,w,sc,bi,true,(mlx_optional_int){32,true},(mlx_optional_int){4,true},"affine",s);\n'
            '    release(x); release(w); release(sc); release(bi);\n'
            '    return lo_ret1(out,r0,rc);\n'
        ),
        form_call='lo_run_qmm(r,0,lo_quantized_matmul);',
        dtype='float32', shape='4x64', seeds='11,23',
        setup_exports=('mlx_quantize',),
    ))
    specs.append(OpSpec(
        export='mlx_gather_qmm', family='quant',
        body=(
            '    mlx_array x=lo_arg(in,0), w=lo_arg(in,1), sc=lo_arg(in,2), bi=lo_arg(in,3), r0=mlx_array_new();\n'
            '    mlx_array ridx=mlx_array_new_data((int32_t[]){0,1},(int[]){2},1,MLX_INT32);\n'
            '    int rc=mlx_gather_qmm(&r0,x,w,sc,bi,none,ridx,true,(mlx_optional_int){32,true},(mlx_optional_int){4,true},"affine",none,false,s);\n'
            '    release(ridx); release(x); release(w); release(sc); release(bi);\n'
            '    return lo_ret1(out,r0,rc);\n'
        ),
        form_call='lo_run_gather_qmm(r,0,lo_gather_qmm);',
        dtype='float32', shape='2x1x64', seeds='11,23',
        setup_exports=('mlx_quantize', 'mlx_reshape'),
    ))
    specs.append(OpSpec(
        export='mlx_qqmm', family='quant',
        body=(
            '    mlx_array x=lo_arg(in,0), w=lo_arg(in,1), r0=mlx_array_new();\n'
            '    mlx_optional_int def={0};\n'
            '    int rc=mlx_qqmm(&r0,x,w,none,def,def,"mxfp4",none,none,s);\n'
            '    release(x); release(w);\n'
            '    return lo_ret1(out,r0,rc);\n'
        ),
        form_call='lo_run_qqmm(r,0,lo_qqmm);',
        dtype='bfloat16', shape='4x32', seeds='11,23',
    ))
    specs.append(OpSpec(
        export='mlx_gather_qqmm', family='quant',
        body=(
            '    mlx_array x=lo_arg(in,0), w=lo_arg(in,1), r0=mlx_array_new();\n'
            '    mlx_array ridx=mlx_array_new_data((int32_t[]){0,1},(int[]){2},1,MLX_INT32);\n'
            '    mlx_optional_int def={0};\n'
            '    int rc=mlx_gather_qqmm(&r0,x,w,none,none,ridx,def,def,"mxfp4",none,none,false,s);\n'
            '    release(ridx); release(x); release(w);\n'
            '    return lo_ret1(out,r0,rc);\n'
        ),
        form_call='lo_run_gather_qqmm(r,0,lo_gather_qqmm);',
        dtype='bfloat16', shape='2x1x32', seeds='11,23',
    ))

    # =========================================================================
    # 8. FFT, HADAMARD, LINALG, RANDOM (array-taking)
    # =========================================================================
    for exp in ['mlx_fft_fftn', 'mlx_fft_ifftn', 'mlx_fft_rfftn', 'mlx_fft_irfftn']:
        specs.append(_u1(exp, 'fft_linalg',
                         f'{exp}(&r0,a0,(int[]){{8}},1,(int[]){{-1}},1,MLX_FFT_NORM_BACKWARD,s)',
                         'LO_SIGNED', shape='4x8'))
    for exp in ['mlx_fft_fftshift', 'mlx_fft_ifftshift']:
        specs.append(_u1(exp, 'fft_linalg', f'{exp}(&r0,a0,(int[]){{-1}},1,s)', 'LO_SIGNED'))
    specs.append(_u1('mlx_hadamard_transform', 'fft_linalg',
                     'mlx_hadamard_transform(&r0,a0,(mlx_optional_float){0},s)', 'LO_SIGNED', shape='4x8',
                     refusal_layouts=empty_ref))

    # Linalg (CPU stream for LAPACK ops, GPU stream for norm/cross)
    # Use 2x3x3 batches so broadcast along batch axis 0 stays valid SPD/triangular and empty 0x3x3 stays square.
    specs.append(_u1('mlx_linalg_cholesky', 'fft_linalg', 'mlx_linalg_cholesky(&r0,a0,false,cpu_s)', 'LO_SPD', shape='2x3x3'))
    specs.append(_u1('mlx_linalg_cholesky_inv', 'fft_linalg', 'mlx_linalg_cholesky_inv(&r0,a0,false,cpu_s)', 'LO_TRI', shape='2x3x3'))
    specs.append(_u1('mlx_linalg_tri_inv', 'fft_linalg', 'mlx_linalg_tri_inv(&r0,a0,false,cpu_s)', 'LO_TRI', shape='2x3x3'))
    specs.append(_u1('mlx_linalg_det', 'fft_linalg', 'mlx_linalg_det(&r0,a0,cpu_s)', 'LO_SPD', shape='2x3x3'))
    specs.append(_u1_pair('mlx_linalg_slogdet', 'fft_linalg', 'mlx_linalg_slogdet(&r0,&r1,a0,cpu_s)', 'LO_SPD', shape='2x3x3'))
    specs.append(_u1('mlx_linalg_inv', 'fft_linalg', 'mlx_linalg_inv(&r0,a0,cpu_s)', 'LO_SPD', shape='2x3x3'))
    specs.append(_u1('mlx_linalg_pinv', 'fft_linalg', 'mlx_linalg_pinv(&r0,a0,cpu_s)', 'LO_SPD', shape='2x3x3'))
    specs.append(_u1_pair('mlx_linalg_qr', 'fft_linalg', 'mlx_linalg_qr(&r0,&r1,a0,cpu_s)', 'LO_SPD', shape='2x3x3'))
    specs.append(_u1_vec('mlx_linalg_lu', 'fft_linalg', 'mlx_linalg_lu(&rv,a0,cpu_s)', 'LO_SPD', shape='2x3x3'))
    specs.append(_u1_pair('mlx_linalg_lu_factor', 'fft_linalg', 'mlx_linalg_lu_factor(&r0,&r1,a0,cpu_s)', 'LO_SPD', shape='2x3x3'))
    specs.append(_u1_vec('mlx_linalg_svd', 'fft_linalg', 'mlx_linalg_svd(&rv,a0,true,cpu_s)', 'LO_SPD', shape='2x3x3'))
    specs.append(_u1_pair('mlx_linalg_eig', 'fft_linalg', 'mlx_linalg_eig(&r0,&r1,a0,cpu_s)', 'LO_SPD', shape='2x3x3'))
    specs.append(_u1('mlx_linalg_eigvals', 'fft_linalg', 'mlx_linalg_eigvals(&r0,a0,cpu_s)', 'LO_SPD', shape='2x3x3'))
    specs.append(_u1_pair('mlx_linalg_eigh', 'fft_linalg', 'mlx_linalg_eigh(&r0,&r1,a0,"L",cpu_s)', 'LO_SPD', shape='2x3x3'))
    specs.append(_u1('mlx_linalg_eigvalsh', 'fft_linalg', 'mlx_linalg_eigvalsh(&r0,a0,"L",cpu_s)', 'LO_SPD', shape='2x3x3'))
    specs.append(OpSpec(
        export='mlx_linalg_solve', family='fft_linalg',
        body=(
            '    mlx_array a0=lo_arg(in,0), b=lo_arg(in,1), r0=mlx_array_new();\n'
            '    int rc=mlx_linalg_solve(&r0,a0,b,cpu_s);\n'
            '    release(a0); release(b);\n'
            '    return lo_ret1(out,r0,rc);\n'
        ),
        form_call='lo_run_la_solve(r,LO_SPD,0,lo_linalg_solve);',
        dtype='float32', shape='2x3x3', seeds='11,23',
    ))
    specs.append(OpSpec(
        export='mlx_linalg_solve_triangular', family='fft_linalg',
        body=(
            '    mlx_array a0=lo_arg(in,0), b=lo_arg(in,1), r0=mlx_array_new();\n'
            '    int rc=mlx_linalg_solve_triangular(&r0,a0,b,false,cpu_s);\n'
            '    release(a0); release(b);\n'
            '    return lo_ret1(out,r0,rc);\n'
        ),
        form_call='lo_run_la_solve(r,LO_TRI,0,lo_linalg_solve_triangular);',
        dtype='float32', shape='2x3x3', seeds='11,23',
    ))
    specs.append(_b2('mlx_linalg_cross', 'fft_linalg', 'mlx_linalg_cross(&r0,a0,a1,1,s)', 'LO_SIGNED', shape='4x3'))
    specs.append(_u1('mlx_linalg_norm', 'fft_linalg', 'mlx_linalg_norm(&r0,a0,2.0,(int[]){1},1,false,s)', 'LO_SIGNED'))
    specs.append(_u1('mlx_linalg_norm_l2', 'fft_linalg', 'mlx_linalg_norm_l2(&r0,a0,(int[]){1},1,false,s)', 'LO_SIGNED'))
    specs.append(_u1('mlx_linalg_norm_matrix', 'fft_linalg',
                     'mlx_linalg_norm_matrix(&r0,a0,"fro",(int[]){0,1},2,false,s)', 'LO_SIGNED'))

    # Random (array-taking)
    specs.append(_u1('mlx_random_bernoulli', 'fft_linalg',
                     'mlx_random_bernoulli(&r0,a0,(int[]){mlx_array_dim(a0,0),6},2,key,s)',
                     'LO_PROB', setup_exports=('mlx_random_key',),
                     pre='    mlx_array key=key_of(7);\n', post='    release(key);\n'))
    specs.append(_u1('mlx_random_categorical', 'fft_linalg',
                     'mlx_random_categorical(&r0,a0,1,key,s)', 'LO_SIGNED',
                     setup_exports=('mlx_random_key',), refusal_layouts=empty_ref,
                     pre='    mlx_array key=key_of(7);\n', post='    release(key);\n'))
    specs.append(_u1('mlx_random_categorical_num_samples', 'fft_linalg',
                     'mlx_random_categorical_num_samples(&r0,a0,1,2,key,s)', 'LO_SIGNED',
                     setup_exports=('mlx_random_key',), refusal_layouts=empty_ref,
                     pre='    mlx_array key=key_of(7);\n', post='    release(key);\n'))
    specs.append(_u1('mlx_random_categorical_shape', 'fft_linalg',
                     'mlx_random_categorical_shape(&r0,a0,1,(int[]){2,mlx_array_dim(a0,0)},2,key,s)', 'LO_SIGNED',
                     setup_exports=('mlx_random_key',), refusal_layouts=empty_ref,
                     pre='    mlx_array key=key_of(7);\n', post='    release(key);\n'))
    specs.append(OpSpec(
        export='mlx_random_multivariate_normal', family='fft_linalg',
        body=(
            '    mlx_array mu=lo_arg(in,0), cov=lo_arg(in,1), key=key_of(7), r0=mlx_array_new();\n'
            '    int rc=mlx_random_multivariate_normal(&r0,mu,cov,(int[]){mlx_array_dim(mu,0)},1,MLX_FLOAT32,key,cpu_s);\n'
            '    release(key); release(mu); release(cov);\n'
            '    return lo_ret1(out,r0,rc);\n'
        ),
        form_call='lo_run_mvn(r,0,lo_random_multivariate_normal);',
        dtype='float32', shape='2x3', seeds='11',
        setup_exports=('mlx_random_key',),
    ))
    specs.append(_b2('mlx_random_normal_broadcast', 'fft_linalg',
                     'mlx_random_normal_broadcast(&r0,(int[]){mlx_array_dim(a0,0),6},2,MLX_FLOAT32,a0,a1,key,s)',
                     'LO_SIGNED', 'LO_POS', setup_exports=('mlx_random_key',),
                     pre='    mlx_array key=key_of(7);\n', post='    release(key);\n'))
    specs.append(_u1('mlx_random_permutation', 'fft_linalg',
                     'mlx_random_permutation(&r0,a0,1,key,s)', 'LO_SIGNED',
                     setup_exports=('mlx_random_key',),
                     pre='    mlx_array key=key_of(7);\n', post='    release(key);\n'))
    specs.append(_b2('mlx_random_randint', 'fft_linalg',
                     'mlx_random_randint(&r0,a0,a1,(int[]){mlx_array_dim(a0,0),6},2,MLX_INT32,key,s)',
                     'LO_LOW_INT', 'LO_HIGH_INT', dtype='int32',
                     setup_exports=('mlx_random_key',),
                     pre='    mlx_array key=key_of(7);\n', post='    release(key);\n'))
    specs.append(_b2('mlx_random_truncated_normal', 'fft_linalg',
                     'mlx_random_truncated_normal(&r0,a0,a1,(int[]){mlx_array_dim(a0,0),6},2,MLX_FLOAT32,key,s)',
                     'LO_NEG_UNIT', 'LO_POS_UNIT',
                     setup_exports=('mlx_random_key',),
                     pre='    mlx_array key=key_of(7);\n', post='    release(key);\n'))
    specs.append(_b2('mlx_random_uniform', 'fft_linalg',
                     'mlx_random_uniform(&r0,a0,a1,(int[]){mlx_array_dim(a0,0),6},2,MLX_FLOAT32,key,s)',
                     'LO_NEG_UNIT', 'LO_POS_UNIT',
                     setup_exports=('mlx_random_key',),
                     pre='    mlx_array key=key_of(7);\n', post='    release(key);\n'))
    specs.append(_u1_pair('mlx_random_split', 'fft_linalg',
                          'mlx_random_split(&r0,&r1,a0,s)', 'LO_INT', dtype='uint32', shape='2',
                          refusal_layouts=empty_ref,
                          skip_layouts=stock_rev1d_ub, skip_reason=stock_rev1d_reason))
    specs.append(_u1('mlx_random_split_num', 'fft_linalg',
                     'mlx_random_split_num(&r0,a0,3,s)', 'LO_INT', dtype='uint32', shape='2',
                     refusal_layouts=empty_ref,
                     skip_layouts=stock_rev1d_ub, skip_reason=stock_rev1d_reason))

    return specs


HELPERS_C = r'''// Generated by scripts/abi/gen_layout_cases.py --write. Do not edit by hand.
// Shared layout builders and direct/compiled harness for generated layout parity cases (#1484).

enum lo_val_kind {
    LO_SIGNED, LO_POS, LO_UNIT, LO_GE1, LO_INT, LO_SHIFT, LO_BOOL, LO_FP8,
    LO_SMALL_INT, LO_SPD, LO_TRI, LO_PROB, LO_LOW_INT, LO_HIGH_INT, LO_NEG_UNIT, LO_POS_UNIT
};

typedef int (*lo_call_fn)(mlx_vector_array *out, const mlx_vector_array in);
typedef struct { lo_call_fn fn; } lo_ctx;

static int lo_trampoline(mlx_vector_array *out, const mlx_vector_array in, void *payload) {
    return ((const lo_ctx *)payload)->fn(out, in);
}

static mlx_array lo_f32(float v) { return mlx_array_new_data(&v, NULL, 0, MLX_FLOAT32); }
static mlx_array lo_i32(int32_t v) { return mlx_array_new_data(&v, NULL, 0, MLX_INT32); }

static mlx_array lo_arg(const mlx_vector_array in, size_t idx) {
    mlx_array a = mlx_array_new();
    OK(mlx_vector_array_get(&a, in, idx));
    return a;
}

static int lo_ret1(mlx_vector_array *out, mlx_array r0, int rc) {
    if (rc != 0) { release(r0); return rc; }
    if (out->ctx) OK(mlx_vector_array_free(*out));
    *out = mlx_vector_array_new_data(&r0, 1);
    release(r0);
    return 0;
}

static int lo_ret2(mlx_vector_array *out, mlx_array r0, mlx_array r1, int rc) {
    if (rc != 0) { release(r0); release(r1); return rc; }
    if (out->ctx) OK(mlx_vector_array_free(*out));
    mlx_array pair[2] = { r0, r1 };
    *out = mlx_vector_array_new_data(pair, 2);
    release(r0); release(r1);
    return 0;
}

static int lo_retv(mlx_vector_array *out, mlx_vector_array rv, int rc) {
    if (rc != 0) { OK(mlx_vector_array_free(rv)); return rc; }
    if (out->ctx) OK(mlx_vector_array_free(*out));
    *out = rv;
    return 0;
}

static float lo_val(size_t i, int seed, enum lo_val_kind kind) {
    uint32_t h = mix32((uint32_t)i ^ mix32((uint32_t)seed));
    switch (kind) {
        case LO_SIGNED: return signed_value(i, seed);
        case LO_POS: return 0.25f + (float)(h % 64u) / 32.0f;
        case LO_UNIT: return -0.85f + 1.70f * ((float)(h % 101u) / 100.0f);
        case LO_GE1: return 1.25f + (float)(h % 64u) / 32.0f;
        case LO_INT: return (float)((int)(h % 29u) + 1);
        case LO_SHIFT: return (float)(h % 6u);
        case LO_BOOL: return (float)((h ^ (h >> 5)) & 1u);
        case LO_FP8: return (float)((h % 112u) + 8u);
        case LO_SMALL_INT: return (float)((int)(h % 5u) - 2);
        case LO_PROB: return 0.15f + 0.70f * ((float)(h % 101u) / 100.0f);
        case LO_LOW_INT: return (float)(h % 4u);
        case LO_HIGH_INT: return (float)(5u + (h % 5u));
        case LO_NEG_UNIT: return -0.9f + 0.6f * ((float)(h % 31u) / 30.0f);
        case LO_POS_UNIT: return 0.2f + 0.7f * ((float)(h % 31u) / 30.0f);
        default: return signed_value(i, seed);
    }
}

static float lo_mat_entry(int m, int r, int c, int b, int seed, enum lo_val_kind kind) {
    if (kind == LO_SPD) {
        int lo = r < c ? r : c, hi = r < c ? c : r;
        float off = 0.2f * (float)((b + lo * 3 + hi + seed) % 5 + 1) / 5.0f;
        return (r == c) ? (4.0f + (float)r + 0.1f * (float)(b % 3)) : off;
    }
    if (r < c) return 0.0f;
    if (r == c) return 2.0f + 0.5f * (float)r;
    return 0.25f * (float)(((r + c + seed) % 3) - 1);
}

static mlx_array lo_make_host(mlx_dtype dt, const int *dims, int rank, int seed, enum lo_val_kind kind) {
    size_t n = 1;
    for (int i = 0; i < rank; i++) n *= (size_t)dims[i];
    if (kind == LO_SPD || kind == LO_TRI) {
        int rows = dims[rank - 2], cols = dims[rank - 1];
        float *buf = malloc((n ? n : 1) * sizeof(float));
        size_t mat = (size_t)rows * (size_t)cols;
        for (size_t i = 0; i < n; i++) {
            size_t b = i / mat, idx = i % mat;
            int r = (int)(idx / (size_t)cols), c = (int)(idx % (size_t)cols);
            buf[i] = lo_mat_entry(rows, r, c, (int)b, seed, kind);
        }
        mlx_array a = mlx_array_new_data(buf, dims, rank, MLX_FLOAT32);
        free(buf);
        return a;
    }
    unsigned char *data = malloc((n ? n : 1) * 8);
    for (size_t i = 0; i < n; i++) {
        float v = lo_val(i, seed, kind);
        switch (dt) {
            case MLX_BOOL: ((bool *)data)[i] = v != 0.0f; break;
            case MLX_UINT8: ((uint8_t *)data)[i] = (uint8_t)v; break;
            case MLX_UINT16: ((uint16_t *)data)[i] = (uint16_t)v; break;
            case MLX_UINT32: ((uint32_t *)data)[i] = (uint32_t)v; break;
            case MLX_UINT64: ((uint64_t *)data)[i] = (uint64_t)v; break;
            case MLX_INT8: ((int8_t *)data)[i] = (int8_t)v; break;
            case MLX_INT16: ((int16_t *)data)[i] = (int16_t)v; break;
            case MLX_INT32: ((int32_t *)data)[i] = (int32_t)v; break;
            case MLX_INT64: ((int64_t *)data)[i] = (int64_t)v; break;
            case MLX_FLOAT16: ((_Float16 *)data)[i] = (_Float16)v; break;
            case MLX_FLOAT32: ((float *)data)[i] = v; break;
            case MLX_BFLOAT16: ((uint16_t *)data)[i] = bf16_bits(v); break;
            default: fprintf(stderr, "lo_make_host: unsupported dtype %d\n", dt); exit(3);
        }
    }
    mlx_array x = mlx_array_new_data(data, dims, rank, dt);
    free(data);
    return x;
}

// Build a genuine view with layout 0..5:
// 0=sliced(step 2), 1=transposed, 2=reversed(stride -1), 3=offset(+1), 4=empty(dim[empty_axis]=0), 5=broadcast(stride 0).
static mlx_array lo_build_view(mlx_dtype dt, const int *dims, int rank, int seed,
                               enum lo_val_kind kind, int layout, int empty_axis, int bcast_axis) {
    int d[6], lo[6] = {0}, hi[6], st[6], last = rank - 1;
    for (int i = 0; i < rank; i++) { d[i] = dims[i]; hi[i] = dims[i]; st[i] = 1; }
    // For structured square matrices (LO_SPD / LO_TRI), embed the exact target matrix into the
    // backing storage so sliced/transposed/reversed/offset views are still valid SPD / triangular
    // matrices while preserving genuine strided / col-major / negative-stride / offset layouts.
    if ((kind == LO_SPD || kind == LO_TRI) && rank >= 2 && layout <= 3) {
        int m = dims[last];
        size_t batches = 1;
        for (int i = 0; i < rank - 2; i++) batches *= (size_t)dims[i];
        mlx_array v = mlx_array_new();
        if (layout == 0) {
            d[last] = 2 * m; hi[last] = d[last]; st[last] = 2;
            size_t total = batches * (size_t)m * (size_t)(2 * m);
            float *buf = calloc(total ? total : 1, sizeof(float));
            for (size_t b = 0; b < batches; b++)
                for (int r = 0; r < m; r++)
                    for (int c = 0; c < m; c++)
                        buf[(b * (size_t)m + (size_t)r) * (size_t)(2 * m) + (size_t)(2 * c)] =
                            lo_mat_entry(m, r, c, (int)b, seed, kind);
            mlx_array base = mlx_array_new_data(buf, d, rank, MLX_FLOAT32);
            free(buf);
            OK(mlx_slice(&v, base, lo, (size_t)rank, hi, (size_t)rank, st, (size_t)rank, s));
            release(base);
            return v;
        }
        if (layout == 1) {
            for (int i = 0; i < rank; i++) d[i] = dims[last - i];
            size_t total = batches * (size_t)m * (size_t)m;
            float *buf = calloc(total ? total : 1, sizeof(float));
            // Fill transposed backing so mlx_transpose yields exact (b, r, c) entries.
            for (size_t b = 0; b < batches; b++)
                for (int r = 0; r < m; r++)
                    for (int c = 0; c < m; c++) {
                        size_t dst_idx = (rank == 2)
                            ? ((size_t)c * (size_t)m + (size_t)r)
                            : (((size_t)c * (size_t)m + (size_t)r) * batches + b);
                        buf[dst_idx] = lo_mat_entry(m, r, c, (int)b, seed, kind);
                    }
            mlx_array base = mlx_array_new_data(buf, d, rank, MLX_FLOAT32);
            free(buf);
            OK(mlx_transpose(&v, base, s));
            release(base);
            return v;
        }
        if (layout == 2) {
            size_t total = batches * (size_t)m * (size_t)m;
            float *buf = calloc(total ? total : 1, sizeof(float));
            for (size_t b = 0; b < batches; b++)
                for (int r = 0; r < m; r++)
                    for (int c = 0; c < m; c++)
                        buf[(b * (size_t)m + (size_t)r) * (size_t)m + (size_t)(m - 1 - c)] =
                            lo_mat_entry(m, r, c, (int)b, seed, kind);
            mlx_array base = mlx_array_new_data(buf, dims, rank, MLX_FLOAT32);
            free(buf);
            OK(reverse_last(&v, base, dims, rank));
            release(base);
            return v;
        }
        // layout == 3 (offset +1 on last axis)
        d[last] = m + 1; lo[last] = 1; hi[last] = d[last];
        size_t total = batches * (size_t)m * (size_t)(m + 1);
        float *buf = calloc(total ? total : 1, sizeof(float));
        for (size_t b = 0; b < batches; b++)
            for (int r = 0; r < m; r++)
                for (int c = 0; c < m; c++)
                    buf[(b * (size_t)m + (size_t)r) * (size_t)(m + 1) + (size_t)(c + 1)] =
                        lo_mat_entry(m, r, c, (int)b, seed, kind);
        mlx_array base = mlx_array_new_data(buf, d, rank, MLX_FLOAT32);
        free(buf);
        OK(mlx_slice(&v, base, lo, (size_t)rank, hi, (size_t)rank, st, (size_t)rank, s));
        release(base);
        return v;
    }
    mlx_array base, v = mlx_array_new();
    switch (layout) {
        case 0: // sliced (step 2 on last axis)
            d[last] = 2 * dims[last];
            hi[last] = d[last];
            st[last] = 2;
            base = lo_make_host(dt, d, rank, seed, kind);
            OK(mlx_slice(&v, base, lo, (size_t)rank, hi, (size_t)rank, st, (size_t)rank, s));
            break;
        case 1: // transposed
            for (int i = 0; i < rank; i++) d[i] = dims[last - i];
            base = lo_make_host(dt, d, rank, seed, kind);
            OK(mlx_transpose(&v, base, s));
            break;
        case 2: // reversed (negative stride -1 on last axis)
            base = lo_make_host(dt, dims, rank, seed, kind);
            OK(reverse_last(&v, base, dims, rank));
            break;
        case 3: // offset (start=1 on last axis)
            d[last] = dims[last] + 1;
            lo[last] = 1;
            hi[last] = d[last];
            base = lo_make_host(dt, d, rank, seed, kind);
            OK(mlx_slice(&v, base, lo, (size_t)rank, hi, (size_t)rank, st, (size_t)rank, s));
            break;
        case 4: // empty (hi[empty_axis] = 0)
            hi[empty_axis] = 0;
            base = lo_make_host(dt, dims, rank, seed, kind);
            OK(mlx_slice(&v, base, lo, (size_t)rank, hi, (size_t)rank, st, (size_t)rank, s));
            break;
        case 5: { // broadcast (size-1 along bcast_axis -> broadcast_to)
            int ax = bcast_axis;
            if (ax < 0 || ax >= rank || dims[ax] == 1) {
                ax = 0;
                for (int i = 0; i < rank; i++) if (dims[i] > 1) { ax = i; break; }
            }
            d[ax] = 1;
            base = lo_make_host(dt, d, rank, seed, kind);
            OK(mlx_broadcast_to(&v, base, dims, (size_t)rank, s));
            break;
        }
        default: exit(3);
    }
    release(base);
    return v;
}

static int lo_eval_vec(mlx_vector_array vec) {
    size_t n = mlx_vector_array_size(vec);
    for (size_t i = 0; i < n; i++) {
        mlx_array o = mlx_array_new(), d = mlx_array_new();
        int rc = mlx_vector_array_get(&o, vec, i);
        if (rc == 0) rc = mlx_array_eval(o);
        if (rc == 0) {
            mlx_dtype odt = mlx_array_dtype(o);
            rc = mlx_contiguous(&d, o, false, (odt == MLX_FLOAT64 || odt == MLX_COMPLEX64) ? cpu_s : s);
        }
        if (rc == 0) rc = mlx_array_eval(d);
        release(d); release(o);
        if (rc != 0) return rc;
    }
    return 0;
}

static void lo_emit_one(const char *id, mlx_array out) {
    if (mlx_array_nbytes(out) == 0) emit_meta(id, out);
    else emit(id, out);
}

static void lo_emit_vec(const char *id, mlx_vector_array vec) {
    size_t n = mlx_vector_array_size(vec);
    if (n == 1) {
        mlx_array o = mlx_array_new();
        OK(mlx_vector_array_get(&o, vec, 0));
        lo_emit_one(id, o);
        release(o);
        return;
    }
    size_t cap = 64, len = 0;
    uint8_t *buf = malloc(cap);
    uint32_t cnt = (uint32_t)n;
    memcpy(buf, &cnt, 4); len = 4;
    for (size_t i = 0; i < n; i++) {
        mlx_array o = mlx_array_new(), d = mlx_array_new();
        OK(mlx_vector_array_get(&o, vec, i));
        mlx_dtype odt = mlx_array_dtype(o);
        OK(mlx_contiguous(&d, o, false, (odt == MLX_FLOAT64 || odt == MLX_COMPLEX64) ? cpu_s : s));
        OK(mlx_array_eval(d));
        int32_t nd = (int32_t)mlx_array_ndim(o);
        size_t nb = mlx_array_nbytes(d);
        size_t need = 8 + (size_t)nd * 4 + 8 + nb;
        if (len + need > cap) {
            while (len + need > cap) cap *= 2;
            buf = realloc(buf, cap);
        }
        int32_t hdr[2] = { (int32_t)odt, nd };
        memcpy(buf + len, hdr, 8); len += 8;
        for (int k = 0; k < nd; k++) {
            int32_t dim = mlx_array_dim(o, k);
            memcpy(buf + len, &dim, 4); len += 4;
        }
        uint64_t nb64 = (uint64_t)nb;
        memcpy(buf + len, &nb64, 8); len += 8;
        if (nb > 0) {
            const unsigned char *raw = NULL;
            switch (odt) {
                case MLX_FLOAT64: raw = (const unsigned char *)mlx_array_data_float64(d); break;
                case MLX_FLOAT32: raw = (const unsigned char *)mlx_array_data_float32(d); break;
                case MLX_FLOAT16: raw = (const unsigned char *)mlx_array_data_float16(d); break;
                case MLX_BFLOAT16: raw = (const unsigned char *)mlx_array_data_bfloat16(d); break;
                case MLX_INT32: raw = (const unsigned char *)mlx_array_data_int32(d); break;
                case MLX_UINT32: raw = (const unsigned char *)mlx_array_data_uint32(d); break;
                case MLX_UINT16: raw = (const unsigned char *)mlx_array_data_uint16(d); break;
                case MLX_UINT8: raw = (const unsigned char *)mlx_array_data_uint8(d); break;
                case MLX_INT64: raw = (const unsigned char *)mlx_array_data_int64(d); break;
                case MLX_UINT64: raw = (const unsigned char *)mlx_array_data_uint64(d); break;
                case MLX_INT16: raw = (const unsigned char *)mlx_array_data_int16(d); break;
                case MLX_INT8: raw = (const unsigned char *)mlx_array_data_int8(d); break;
                case MLX_BOOL: raw = (const unsigned char *)mlx_array_data_bool(d); break;
                case MLX_COMPLEX64: raw = (const unsigned char *)mlx_array_data_uint8(d); break;
                default: exit(3);
            }
            memcpy(buf + len, raw, nb); len += nb;
        }
        release(d); release(o);
    }
    emit_bytes(id, buf, len);
    free(buf);
}

static void lo_exec(const row *r, mlx_array *args, int count, int refuse_mask, lo_call_fn fn) {
    int layout = r->param % 6;
    int compiled = r->param / 6;
    bool expect_refuse = ((refuse_mask >> layout) & 1) != 0;
    mlx_vector_array ins = mlx_vector_array_new_data(args, (size_t)count);
    mlx_vector_array outs = mlx_vector_array_new();
    int rc;
    if (compiled) {
        lo_ctx ctx = { fn };
        mlx_closure eager = mlx_closure_new_func_payload(lo_trampoline, &ctx, NULL), comp = {0};
        OK(mlx_compile(&comp, eager, false));
        OK(mlx_closure_free(eager));
        if (expect_refuse) mlx_set_error_handler(ignore_error, NULL, NULL);
        rc = mlx_closure_apply(&outs, comp, ins);
        if (rc == 0) rc = lo_eval_vec(outs);
        if (expect_refuse) mlx_set_error_handler(report_error, NULL, NULL);
        OK(mlx_closure_free(comp));
    } else {
        if (expect_refuse) mlx_set_error_handler(ignore_error, NULL, NULL);
        rc = fn(&outs, ins);
        if (rc == 0) rc = lo_eval_vec(outs);
        if (expect_refuse) mlx_set_error_handler(report_error, NULL, NULL);
    }
    if (expect_refuse) {
        (void)mlx_vector_array_size(outs);
        emit_ints(r->id, (int32_t[]){rc != 0}, 1);
    } else if (rc != 0) {
        refuse(r->id, r->id);
    } else {
        lo_emit_vec(r->id, outs);
    }
    OK(mlx_vector_array_free(outs));
    OK(mlx_vector_array_free(ins));
    for (int i = 0; i < count; i++) release(args[i]);
}

static void lo_run1(const row *r, enum lo_val_kind kind, int empty_axis, int refuse_mask, lo_call_fn fn) {
    note_input(r, r->dt);
    int layout = r->param % 6;
    mlx_array args[1] = { lo_build_view(r->dt, r->dims, r->rank, r->seeds[0], kind, layout, empty_axis, 0) };
    lo_exec(r, args, 1, refuse_mask, fn);
}

static void lo_run2(const row *r, enum lo_val_kind k0, enum lo_val_kind k1, int refuse_mask, lo_call_fn fn) {
    note_input(r, r->dt);
    int layout = r->param % 6;
    mlx_array args[2] = {
        lo_build_view(r->dt, r->dims, r->rank, r->seeds[0], k0, layout, 0, 0),
        lo_build_view(r->dt, r->dims, r->rank, r->seeds[1], k1, layout, 0, r->rank - 1),
    };
    lo_exec(r, args, 2, refuse_mask, fn);
}

static void lo_run_where(const row *r, int refuse_mask, lo_call_fn fn) {
    note_input(r, r->dt);
    int layout = r->param % 6;
    mlx_array args[3] = {
        lo_build_view(MLX_BOOL, r->dims, r->rank, r->seeds[0], LO_BOOL, layout, 0, 0),
        lo_build_view(r->dt, r->dims, r->rank, r->seeds[1], LO_SIGNED, layout, 0, r->rank - 1),
        lo_build_view(r->dt, r->dims, r->rank, r->seeds[2], LO_SIGNED, layout, 0, 0),
    };
    lo_exec(r, args, 3, refuse_mask, fn);
}

static void lo_run_masked_scatter(const row *r, int refuse_mask, lo_call_fn fn) {
    note_input(r, r->dt);
    int layout = r->param % 6;
    int sdims[1] = { r->dims[0] * r->dims[1] };
    mlx_array args[3] = {
        lo_build_view(r->dt, r->dims, r->rank, r->seeds[0], LO_SIGNED, layout, 0, 0),
        lo_build_view(MLX_BOOL, r->dims, r->rank, r->seeds[1], LO_BOOL, layout, 0, r->rank - 1),
        lo_build_view(r->dt, sdims, 1, r->seeds[2], LO_SIGNED, layout, 0, 0),
    };
    lo_exec(r, args, 3, refuse_mask, fn);
}

static void lo_run_cross_entropy(const row *r, int refuse_mask, lo_call_fn fn) {
    note_input(r, r->dt);
    int layout = r->param % 6;
    int tdims[1] = { r->dims[0] };
    mlx_array args[2] = {
        lo_build_view(r->dt, r->dims, 2, r->seeds[0], LO_SIGNED, layout, 0, 0),
        lo_build_view(MLX_INT32, tdims, 1, r->seeds[1], LO_LOW_INT, layout, 0, 0),
    };
    lo_exec(r, args, 2, refuse_mask, fn);
}

static void lo_run_bcast_arrays(const row *r, int refuse_mask, lo_call_fn fn) {
    note_input(r, r->dt);
    int layout = r->param % 6;
    int d1[2] = { r->dims[0], 1 };
    mlx_array args[2] = {
        lo_build_view(r->dt, r->dims, 2, r->seeds[0], LO_SIGNED, layout, 0, 0),
        lo_build_view(r->dt, d1, 2, r->seeds[1], LO_SIGNED, layout, 0, 0),
    };
    lo_exec(r, args, 2, refuse_mask, fn);
}

static void lo_run_meshgrid(const row *r, int refuse_mask, lo_call_fn fn) {
    note_input(r, r->dt);
    int layout = r->param % 6;
    int d1[1] = { 3 };
    mlx_array args[2] = {
        lo_build_view(r->dt, r->dims, 1, r->seeds[0], LO_SIGNED, layout, 0, 0),
        lo_build_view(r->dt, d1, 1, r->seeds[1], LO_SIGNED, layout, 0, 0),
    };
    lo_exec(r, args, 2, refuse_mask, fn);
}

static void lo_run_along_axis2(const row *r, int refuse_mask, lo_call_fn fn) {
    note_input(r, r->dt);
    int layout = r->param % 6;
    int idims[2] = { r->dims[0], 2 };
    mlx_array args[2] = {
        lo_build_view(r->dt, r->dims, 2, r->seeds[0], LO_SIGNED, layout, 0, 0),
        lo_build_view(MLX_INT32, idims, 2, r->seeds[0] + 7, LO_LOW_INT, layout, 0, 0),
    };
    lo_exec(r, args, 2, refuse_mask, fn);
}

static void lo_run_along_axis3(const row *r, int refuse_mask, lo_call_fn fn) {
    note_input(r, r->dt);
    int layout = r->param % 6;
    int idims[2] = { r->dims[0], 2 };
    int32_t uniq[8] = {0, 2, 1, 3, 2, 4, 0, 5};
    mlx_array ibase = mlx_array_new_data(uniq, idims, 2, MLX_INT32);
    mlx_array idx;
    if (layout == 4) {
        idx = mlx_array_new();
        OK(mlx_slice(&idx, ibase, (int[]){0, 0}, 2, (int[]){0, 2}, 2, (int[]){1, 1}, 2, s));
        release(ibase);
    } else {
        idx = ibase;
    }
    mlx_array args[3] = {
        lo_build_view(r->dt, r->dims, 2, r->seeds[0], LO_SIGNED, layout, 0, 0),
        idx,
        lo_build_view(r->dt, idims, 2, r->seeds[1], LO_SIGNED, layout, 0, 0),
    };
    lo_exec(r, args, 3, refuse_mask, fn);
}

static void lo_run_gather(const row *r, int refuse_mask, lo_call_fn fn) {
    note_input(r, r->dt);
    int layout = r->param % 6;
    mlx_array idx = mlx_array_new_data((int32_t[]){0, 2, 4}, (int[]){3}, 1, MLX_INT32);
    mlx_array args[2] = {
        lo_build_view(r->dt, r->dims, 2, r->seeds[0], LO_SIGNED, layout, 0, 0),
        idx,
    };
    lo_exec(r, args, 2, refuse_mask, fn);
}

static void lo_run_scatter(const row *r, int refuse_mask, lo_call_fn fn) {
    note_input(r, r->dt);
    int layout = r->param % 6;
    mlx_array idx = mlx_array_new_data((int32_t[]){0, 2, 4}, (int[]){3}, 1, MLX_INT32);
    int udims[3] = { 3, r->dims[0], 1 };
    mlx_array args[3] = {
        lo_build_view(r->dt, r->dims, 2, r->seeds[0], LO_SIGNED, layout, 0, 0),
        idx,
        lo_build_view(r->dt, udims, 3, r->seeds[1], LO_SIGNED, layout, 1, 0),
    };
    lo_exec(r, args, 3, refuse_mask, fn);
}

static void lo_run_slice_upd(const row *r, int refuse_mask, lo_call_fn fn) {
    note_input(r, r->dt);
    int layout = r->param % 6;
    int udims[2] = { 2, 3 };
    mlx_array args[2] = {
        lo_build_view(r->dt, r->dims, 2, r->seeds[0], LO_SIGNED, layout, 0, 0),
        lo_build_view(r->dt, udims, 2, r->seeds[1], LO_SIGNED, layout, 0, 0),
    };
    lo_exec(r, args, 2, refuse_mask, fn);
}

static void lo_run_searchsorted(const row *r, int refuse_mask, lo_call_fn fn) {
    note_input(r, r->dt);
    int layout = r->param % 6;
    int n = r->dims[0];
    float sorted_vals[12];
    for (int i = 0; i < 12; i++) sorted_vals[i] = (float)i * 0.5f - 2.0f;
    mlx_array seq = mlx_array_new();
    if (layout == 0) {
        mlx_array b = mlx_array_new_data(sorted_vals, (int[]){2 * n}, 1, MLX_FLOAT32);
        OK(mlx_slice(&seq, b, (int[]){0}, 1, (int[]){2 * n}, 1, (int[]){2}, 1, s));
        release(b);
    } else if (layout == 1) {
        mlx_array b = mlx_array_new_data(sorted_vals, (int[]){n}, 1, MLX_FLOAT32);
        OK(mlx_transpose(&seq, b, s));
        release(b);
    } else if (layout == 2) {
        float rev_vals[6];
        for (int i = 0; i < n; i++) rev_vals[i] = sorted_vals[n - 1 - i];
        mlx_array b = mlx_array_new_data(rev_vals, (int[]){n}, 1, MLX_FLOAT32);
        OK(reverse_last(&seq, b, &n, 1));
        release(b);
    } else if (layout == 3) {
        mlx_array b = mlx_array_new_data(sorted_vals, (int[]){n + 1}, 1, MLX_FLOAT32);
        OK(mlx_slice(&seq, b, (int[]){1}, 1, (int[]){n + 1}, 1, (int[]){1}, 1, s));
        release(b);
    } else if (layout == 4) {
        mlx_array b = mlx_array_new_data(sorted_vals, (int[]){n}, 1, MLX_FLOAT32);
        OK(mlx_slice(&seq, b, (int[]){0}, 1, (int[]){0}, 1, (int[]){1}, 1, s));
        release(b);
    } else {
        mlx_array b = mlx_array_new_data((float[]){1.0f}, (int[]){1}, 1, MLX_FLOAT32);
        OK(mlx_broadcast_to(&seq, b, &n, 1, s));
        release(b);
    }
    int vdims[2] = { 2, 3 };
    mlx_array vals = lo_build_view(r->dt, vdims, 2, r->seeds[1], LO_SIGNED, layout, 0, 0);
    mlx_array args[2] = { seq, vals };
    lo_exec(r, args, 2, refuse_mask, fn);
}

static void lo_run_mm(const row *r, int refuse_mask, lo_call_fn fn) {
    note_input(r, r->dt);
    int layout = r->param % 6;
    int bdims[2] = { r->dims[1], 4 };
    mlx_array args[2] = {
        lo_build_view(r->dt, r->dims, 2, r->seeds[0], LO_SIGNED, layout, 0, 0),
        lo_build_view(r->dt, bdims, 2, r->seeds[1], LO_SIGNED, layout == 4 ? 0 : layout, 0, 0),
    };
    lo_exec(r, args, 2, refuse_mask, fn);
}

static void lo_run_addmm(const row *r, int refuse_mask, lo_call_fn fn) {
    note_input(r, r->dt);
    int layout = r->param % 6;
    int cdims[2] = { r->dims[0], 4 }, bdims[2] = { r->dims[1], 4 };
    mlx_array args[3] = {
        lo_build_view(r->dt, cdims, 2, r->seeds[2], LO_SIGNED, layout, 0, 0),
        lo_build_view(r->dt, r->dims, 2, r->seeds[0], LO_SIGNED, layout, 0, 0),
        lo_build_view(r->dt, bdims, 2, r->seeds[1], LO_SIGNED, layout == 4 ? 0 : layout, 0, 0),
    };
    lo_exec(r, args, 3, refuse_mask, fn);
}

static void lo_run_block_mm(const row *r, int refuse_mask, lo_call_fn fn) {
    note_input(r, r->dt);
    int layout = r->param % 6;
    int bdims[2] = { 32, 32 };
    mlx_array args[2] = {
        lo_build_view(r->dt, r->dims, 2, r->seeds[0], LO_SIGNED, layout, 0, 0),
        lo_build_view(r->dt, bdims, 2, r->seeds[1], LO_SIGNED, layout == 4 ? 0 : layout, 0, 0),
    };
    lo_exec(r, args, 2, refuse_mask, fn);
}

static void lo_run_seg_mm(const row *r, int refuse_mask, lo_call_fn fn) {
    note_input(r, r->dt);
    int layout = r->param % 6;
    int bdims[2] = { 8, 4 };
    mlx_array args[2] = {
        lo_build_view(r->dt, r->dims, 2, r->seeds[0], LO_SIGNED, layout, 0, 0),
        lo_build_view(r->dt, bdims, 2, r->seeds[1], LO_SIGNED, layout == 4 ? 0 : layout, 0, 0),
    };
    lo_exec(r, args, 2, refuse_mask, fn);
}

static void lo_run_gather_mm(const row *r, int refuse_mask, lo_call_fn fn) {
    note_input(r, r->dt);
    int layout = r->param % 6;
    int bdims[3] = { 2, 6, 4 };
    mlx_array args[2] = {
        lo_build_view(r->dt, r->dims, 3, r->seeds[0], LO_SIGNED, layout, 1, 0),
        lo_build_view(r->dt, bdims, 3, r->seeds[1], LO_SIGNED, layout == 4 ? 0 : layout, 0, 0),
    };
    lo_exec(r, args, 2, refuse_mask, fn);
}

static void lo_run_conv1d(const row *r, int refuse_mask, lo_call_fn fn) {
    note_input(r, r->dt);
    int layout = r->param % 6;
    int wdims[3] = { 3, 3, 4 };
    mlx_array args[2] = {
        lo_build_view(r->dt, r->dims, 3, r->seeds[0], LO_SIGNED, layout, 0, 0),
        lo_build_view(r->dt, wdims, 3, r->seeds[1], LO_SIGNED, layout == 4 ? 0 : layout, 0, 0),
    };
    lo_exec(r, args, 2, refuse_mask, fn);
}

static void lo_run_conv2d(const row *r, int refuse_mask, lo_call_fn fn) {
    note_input(r, r->dt);
    int layout = r->param % 6;
    int wdims[4] = { 3, 3, 3, 2 };
    mlx_array args[2] = {
        lo_build_view(r->dt, r->dims, 4, r->seeds[0], LO_SIGNED, layout, 0, 0),
        lo_build_view(r->dt, wdims, 4, r->seeds[1], LO_SIGNED, layout == 4 ? 0 : layout, 0, 0),
    };
    lo_exec(r, args, 2, refuse_mask, fn);
}

static void lo_run_conv3d(const row *r, int refuse_mask, lo_call_fn fn) {
    note_input(r, r->dt);
    int layout = r->param % 6;
    int wdims[5] = { 2, 2, 2, 2, 2 };
    mlx_array args[2] = {
        lo_build_view(r->dt, r->dims, 5, r->seeds[0], LO_SIGNED, layout, 0, 0),
        lo_build_view(r->dt, wdims, 5, r->seeds[1], LO_SIGNED, layout == 4 ? 0 : layout, 0, 0),
    };
    lo_exec(r, args, 2, refuse_mask, fn);
}

static void lo_run_norm(const row *r, bool with_bias, int refuse_mask, lo_call_fn fn) {
    note_input(r, r->dt);
    int layout = r->param % 6;
    int wdims[1] = { r->dims[1] };
    int wlay = layout == 4 ? 0 : layout;
    mlx_array args[3];
    args[0] = lo_build_view(r->dt, r->dims, 2, r->seeds[0], LO_SIGNED, layout, 0, 0);
    args[1] = lo_build_view(r->dt, wdims, 1, r->seeds[1], LO_POS, wlay, 0, 0);
    if (with_bias) {
        args[2] = lo_build_view(r->dt, wdims, 1, r->seeds[2], LO_SIGNED, wlay, 0, 0);
        lo_exec(r, args, 3, refuse_mask, fn);
    } else {
        lo_exec(r, args, 2, refuse_mask, fn);
    }
}

static void lo_run_sdpa(const row *r, int refuse_mask, lo_call_fn fn) {
    note_input(r, r->dt);
    int layout = r->param % 6;
    mlx_array args[3] = {
        lo_build_view(r->dt, r->dims, 4, r->seeds[0], LO_SIGNED, layout, 0, 0),
        lo_build_view(r->dt, r->dims, 4, r->seeds[1], LO_SIGNED, layout, 0, 0),
        lo_build_view(r->dt, r->dims, 4, r->seeds[2], LO_SIGNED, layout, 0, 0),
    };
    lo_exec(r, args, 3, refuse_mask, fn);
}

static void lo_run_gdn(const row *r, int refuse_mask, lo_call_fn fn) {
    note_input(r, r->dt);
    int layout = r->param % 6;
    int gdims[3] = { r->dims[0], r->dims[1], r->dims[2] };
    mlx_array args[5] = {
        lo_build_view(r->dt, r->dims, 4, r->seeds[0], LO_UNIT, layout, 0, 0),
        lo_build_view(r->dt, r->dims, 4, r->seeds[0] + 5, LO_UNIT, layout, 0, 0),
        lo_build_view(r->dt, r->dims, 4, r->seeds[1], LO_UNIT, layout, 0, 0),
        lo_build_view(r->dt, gdims, 3, r->seeds[2], LO_PROB, layout, 0, 0),
        lo_build_view(r->dt, gdims, 3, r->seeds[3], LO_PROB, layout, 0, 0),
    };
    lo_exec(r, args, 5, refuse_mask, fn);
}

static void lo_view_existing(mlx_array *out, mlx_array src, int layout) {
    int rank = (int)mlx_array_ndim(src);
    int dims[6], lo[6] = {0}, hi[6], st[6];
    for (int i = 0; i < rank; i++) { dims[i] = mlx_array_dim(src, i); hi[i] = dims[i]; st[i] = 1; }
    if (layout == 0) {
        st[0] = 2;
        OK(mlx_slice(out, src, lo, (size_t)rank, hi, (size_t)rank, st, (size_t)rank, s));
    } else if (layout == 1) {
        // Materialize transpose then transpose back so shape stays (M, K_packed) with col-major strides!
        mlx_array t0 = mlx_array_new(), c0 = mlx_array_new();
        OK(mlx_transpose(&t0, src, s));
        OK(mlx_contiguous(&c0, t0, false, s));
        OK(mlx_transpose(out, c0, s));
        release(c0); release(t0);
    } else if (layout == 2) {
        OK(reverse_last(out, src, dims, rank));
    } else if (layout == 3) {
        lo[0] = 1;
        OK(mlx_slice(out, src, lo, (size_t)rank, hi, (size_t)rank, st, (size_t)rank, s));
    } else if (layout == 4) {
        hi[0] = 0;
        OK(mlx_slice(out, src, lo, (size_t)rank, hi, (size_t)rank, st, (size_t)rank, s));
    } else {
        hi[0] = 1;
        mlx_array row0 = mlx_array_new();
        OK(mlx_slice(&row0, src, lo, (size_t)rank, hi, (size_t)rank, st, (size_t)rank, s));
        OK(mlx_broadcast_to(out, row0, dims, (size_t)rank, s));
        release(row0);
    }
}

static void lo_run_dequant(const row *r, int refuse_mask, lo_call_fn fn) {
    note_input(r, r->dt);
    int layout = r->param % 6;
    mlx_array wf = lo_make_host(r->dt, r->dims, 2, r->seeds[0], LO_SIGNED);
    mlx_vector_array qv = mlx_vector_array_new();
    OK(mlx_quantize(&qv, wf, (mlx_optional_int){32, true}, (mlx_optional_int){4, true}, "affine", none, s));
    mlx_array w0 = mlx_array_new(), sc0 = mlx_array_new(), bi0 = mlx_array_new();
    OK(mlx_vector_array_get(&w0, qv, 0));
    OK(mlx_vector_array_get(&sc0, qv, 1));
    OK(mlx_vector_array_get(&bi0, qv, 2));
    OK(mlx_vector_array_free(qv));
    release(wf);
    mlx_array args[3] = { mlx_array_new(), mlx_array_new(), mlx_array_new() };
    lo_view_existing(&args[0], w0, layout);
    lo_view_existing(&args[1], sc0, layout);
    lo_view_existing(&args[2], bi0, layout);
    release(w0); release(sc0); release(bi0);
    lo_exec(r, args, 3, refuse_mask, fn);
}

static void lo_run_qmm(const row *r, int refuse_mask, lo_call_fn fn) {
    note_input(r, r->dt);
    int layout = r->param % 6;
    mlx_array wf = lo_make_host(r->dt, r->dims, 2, r->seeds[1], LO_SIGNED);
    mlx_vector_array qv = mlx_vector_array_new();
    OK(mlx_quantize(&qv, wf, (mlx_optional_int){32, true}, (mlx_optional_int){4, true}, "affine", none, s));
    mlx_array w = mlx_array_new(), sc = mlx_array_new(), bi = mlx_array_new();
    OK(mlx_vector_array_get(&w, qv, 0));
    OK(mlx_vector_array_get(&sc, qv, 1));
    OK(mlx_vector_array_get(&bi, qv, 2));
    OK(mlx_vector_array_free(qv));
    release(wf);
    mlx_array x = lo_build_view(r->dt, r->dims, 2, r->seeds[0], LO_SIGNED, layout, 0, 0);
    mlx_array args[4] = { x, w, sc, bi };
    lo_exec(r, args, 4, refuse_mask, fn);
}

static void lo_run_gather_qmm(const row *r, int refuse_mask, lo_call_fn fn) {
    note_input(r, r->dt);
    int layout = r->param % 6;
    int wfdims[2] = { 8, 64 };
    mlx_array wf = lo_make_host(r->dt, wfdims, 2, r->seeds[1], LO_SIGNED);
    mlx_vector_array qv = mlx_vector_array_new();
    OK(mlx_quantize(&qv, wf, (mlx_optional_int){32, true}, (mlx_optional_int){4, true}, "affine", none, s));
    mlx_array w0 = mlx_array_new(), sc0 = mlx_array_new(), bi0 = mlx_array_new();
    OK(mlx_vector_array_get(&w0, qv, 0));
    OK(mlx_vector_array_get(&sc0, qv, 1));
    OK(mlx_vector_array_get(&bi0, qv, 2));
    OK(mlx_vector_array_free(qv));
    release(wf);
    mlx_array w = mlx_array_new(), sc = mlx_array_new(), bi = mlx_array_new();
    OK(mlx_reshape(&w, w0, (int[]){2, 4, 8}, 3, s));
    OK(mlx_reshape(&sc, sc0, (int[]){2, 4, 2}, 3, s));
    OK(mlx_reshape(&bi, bi0, (int[]){2, 4, 2}, 3, s));
    release(w0); release(sc0); release(bi0);
    mlx_array x = lo_build_view(r->dt, r->dims, 3, r->seeds[0], LO_SIGNED, layout, 1, 0);
    mlx_array args[4] = { x, w, sc, bi };
    lo_exec(r, args, 4, refuse_mask, fn);
}

static void lo_run_qqmm(const row *r, int refuse_mask, lo_call_fn fn) {
    note_input(r, r->dt);
    int layout = r->param % 6;
    int wdims[2] = { 4, 32 };
    mlx_array args[2] = {
        lo_build_view(r->dt, r->dims, 2, r->seeds[0], LO_SIGNED, layout, 0, 0),
        lo_build_view(r->dt, wdims, 2, r->seeds[1], LO_SIGNED, layout == 4 ? 0 : layout, 0, 0),
    };
    lo_exec(r, args, 2, refuse_mask, fn);
}

static void lo_run_gather_qqmm(const row *r, int refuse_mask, lo_call_fn fn) {
    note_input(r, r->dt);
    int layout = r->param % 6;
    int wdims[3] = { 2, 4, 32 };
    mlx_array args[2] = {
        lo_build_view(r->dt, r->dims, 3, r->seeds[0], LO_SIGNED, layout, 1, 0),
        lo_build_view(r->dt, wdims, 3, r->seeds[1], LO_SIGNED, layout == 4 ? 0 : layout, 0, 0),
    };
    lo_exec(r, args, 2, refuse_mask, fn);
}

static void lo_run_la_solve(const row *r, enum lo_val_kind kind, int refuse_mask, lo_call_fn fn) {
    note_input(r, r->dt);
    int layout = r->param % 6;
    int bdims[3] = { r->dims[0], r->dims[1], 2 };
    mlx_array args[2] = {
        lo_build_view(r->dt, r->dims, 3, r->seeds[0], kind, layout, 0, 0),
        lo_build_view(r->dt, bdims, 3, r->seeds[1], LO_SIGNED, layout, 0, 0),
    };
    lo_exec(r, args, 2, refuse_mask, fn);
}

static void lo_run_mvn(const row *r, int refuse_mask, lo_call_fn fn) {
    note_input(r, r->dt);
    int layout = r->param % 6;
    int cdims[3] = { r->dims[0], 3, 3 };
    mlx_array args[2] = {
        lo_build_view(r->dt, r->dims, 2, r->seeds[0], LO_SIGNED, layout, 0, 0),
        lo_build_view(r->dt, cdims, 3, r->seeds[0] + 13, LO_SPD, layout, 0, 0),
    };
    lo_exec(r, args, 2, refuse_mask, fn);
}
'''


def _layout_exports(spec: OpSpec, layout: int, compiled: bool) -> list[str]:
    exps: list[str] = []
    # Setup exports that run unconditionally (e.g. mlx_quantize, mlx_random_key)
    for e in spec.setup_exports:
        exps.append(e)
    # Layout view builder export(s)
    if spec.export == 'mlx_dequantize' and layout == 5:
        exps.extend(['mlx_slice', 'mlx_broadcast_to'])
    elif layout in (0, 3, 4):
        exps.append('mlx_slice')
    elif layout == 1:
        exps.append('mlx_transpose')
    elif layout == 2:
        exps.append('mlx_as_strided')
    elif layout == 5:
        exps.append('mlx_broadcast_to')
    # Extra layout-0 slice in helper when second operand uses layout 0 on empty
    if layout == 4 and spec.export in (
        'mlx_matmul', 'mlx_addmm', 'mlx_tensordot', 'mlx_tensordot_axis', 'mlx_einsum',
        'mlx_block_masked_mm', 'mlx_segmented_mm', 'mlx_gather_mm',
        'mlx_conv1d', 'mlx_conv2d', 'mlx_conv3d', 'mlx_conv_general',
        'mlx_conv_transpose1d', 'mlx_conv_transpose2d', 'mlx_conv_transpose3d',
        'mlx_fast_rms_norm', 'mlx_fast_layer_norm', 'mlx_qqmm', 'mlx_gather_qqmm',
    ):
        exps.append('mlx_slice')
    # Vector/closure harness exports
    exps.extend(['mlx_vector_array_new_data', 'mlx_vector_array_new'])
    if compiled:
        exps.extend([
            'mlx_closure_new_func_payload', 'mlx_compile',
            'mlx_closure_free', 'mlx_closure_apply',
        ])
    # Target op + vector arg/size/free
    # Ops that pass `in` directly (no lo_arg inside wrapper): broadcast_arrays, concatenate*, stack*, meshgrid, einsum
    no_lo_arg = spec.export in (
        'mlx_broadcast_arrays', 'mlx_concatenate', 'mlx_concatenate_axis',
        'mlx_stack', 'mlx_stack_axis', 'mlx_meshgrid', 'mlx_einsum',
    )
    expect_refuse = layout in spec.refusal_layouts
    if expect_refuse:
        exps.append('mlx_set_error_handler')
    if not (expect_refuse and no_lo_arg):
        exps.append('mlx_vector_array_get')
    exps.append(spec.export)
    exps.append('mlx_vector_array_size')
    exps.append('mlx_vector_array_free')
    return list(dict.fromkeys(exps))


EXTRA_C = r'''// Generated by scripts/abi/gen_layout_cases.py --write. Do not edit by hand.
// Extra #1484 conditions from skipped MLX tests: SDPA fully masked row and shapeless compiled broadcast.

// FORM: glayout_sdpa_fully_masked seeds=3 rank=4..4 param=-
static void f_glayout_sdpa_fully_masked(const row *r) {
    note_input(r, r->dt);
    const int *d = r->dims;
    int L = d[2], D = d[3];
    mlx_array q = make_with(r->dt, d, 4, r->seeds[0], signed_value);
    mlx_array k = make_with(r->dt, d, 4, r->seeds[1], signed_value);
    mlx_array v = make_with(r->dt, d, 4, r->seeds[2], signed_value);
    bool mdata[16];
    for (int i = 0; i < 16; i++) mdata[i] = (i / 4) != 1;
    mlx_array mask = mlx_array_new_data(mdata, (int[]){1, 1, L, L}, 4, MLX_BOOL);
    float scale = 1.0f / sqrtf((float)D);
#ifdef OLD_SDPA
    RUN(mlx_fast_scaled_dot_product_attention(&y, q, k, v, scale, "array", mask, none, false, s));
#else
    RUN(mlx_fast_scaled_dot_product_attention(&y, q, k, v, scale, -1, "array", mask, none, false, s));
#endif
    release(mask); release(v); release(k); release(q);
}

static int lo_shapeless_bcast_arrays_cb(mlx_vector_array *out, const mlx_vector_array in) {
    mlx_vector_array rv = mlx_vector_array_new();
    int rc = mlx_broadcast_arrays(&rv, in, s);
    return lo_retv(out, rv, rc);
}

static int lo_shapeless_bcast_matmul_cb(mlx_vector_array *out, const mlx_vector_array in) {
    mlx_array a0 = lo_arg(in, 0), a1 = lo_arg(in, 1), r0 = mlx_array_new();
    int rc = mlx_matmul(&r0, a0, a1, s);
    release(a0); release(a1);
    return lo_ret1(out, r0, rc);
}

static void lo_run_shapeless(const row *r, mlx_array *args, int count, lo_call_fn fn) {
    mlx_vector_array ins = mlx_vector_array_new_data(args, (size_t)count);
    mlx_vector_array outs = mlx_vector_array_new();
    lo_ctx ctx = { fn };
    mlx_closure eager = mlx_closure_new_func_payload(lo_trampoline, &ctx, NULL), comp = {0};
    OK(mlx_compile(&comp, eager, true));
    OK(mlx_closure_free(eager));
    int rc = mlx_closure_apply(&outs, comp, ins);
    if (rc == 0) rc = lo_eval_vec(outs);
    OK(mlx_closure_free(comp));
    if (rc != 0) refuse(r->id, r->id);
    else lo_emit_vec(r->id, outs);
    OK(mlx_vector_array_free(outs));
    OK(mlx_vector_array_free(ins));
    for (int i = 0; i < count; i++) release(args[i]);
}

// FORM: glayout_shapeless_bcast_arrays seeds=1 rank=2..2 param=-
static void f_glayout_shapeless_bcast_arrays(const row *r) {
    note_input(r, r->dt);
    mlx_array args[2] = { lo_f32(0.5f), make_with(r->dt, r->dims, 2, r->seeds[0], signed_value) };
    lo_run_shapeless(r, args, 2, lo_shapeless_bcast_arrays_cb);
}

// FORM: glayout_shapeless_bcast_matmul seeds=2 rank=4..4 param=-
static void f_glayout_shapeless_bcast_matmul(const row *r) {
    note_input(r, r->dt);
    mlx_array args[2] = {
        make_with(r->dt, r->dims, 4, r->seeds[0], signed_value),
        make_with(r->dt, (int[]){3, 2, 5}, 3, r->seeds[1], signed_value),
    };
    lo_run_shapeless(r, args, 2, lo_shapeless_bcast_matmul_cb);
}
'''

EXTRA_TSV = (
    'id\texports\tform\tparam\tdtype\tshape\tseeds\n'
    'glayout.extra.sdpa_fully_masked.d4\tmlx_fast_scaled_dot_product_attention\tglayout_sdpa_fully_masked\t-\tfloat32\t1x2x4x4\t11,23,37\n'
    'glayout.extra.sdpa_fully_masked.d64\tmlx_fast_scaled_dot_product_attention\tglayout_sdpa_fully_masked\t-\tfloat32\t1x2x4x64\t11,23,37\n'
    'glayout.extra.shapeless_bcast.arrays\tmlx_vector_array_new_data+mlx_vector_array_new+mlx_closure_new_func_payload+mlx_compile+mlx_closure_free+mlx_closure_apply+mlx_broadcast_arrays+mlx_vector_array_size+mlx_vector_array_get+mlx_vector_array_free\tglayout_shapeless_bcast_arrays\t-\tfloat32\t2x2\t11\n'
    'glayout.extra.shapeless_bcast.matmul\tmlx_vector_array_new_data+mlx_vector_array_new+mlx_closure_new_func_payload+mlx_compile+mlx_closure_free+mlx_closure_apply+mlx_vector_array_get+mlx_matmul+mlx_vector_array_size+mlx_vector_array_free\tglayout_shapeless_bcast_matmul\t-\tfloat32\t2x1x4x2\t11,23\n'
)


def render_all(specs: list[OpSpec]) -> tuple[dict[str, str], dict[str, str]]:
    forms_out: dict[str, str] = {'layout_00_helpers.c': HELPERS_C, 'layout_extra.c': EXTRA_C}
    cases_out: dict[str, str] = {'layout_extra.tsv': EXTRA_TSV}

    families = sorted({s.family for s in specs})
    for fam in families:
        fspecs = sorted((s for s in specs if s.family == fam), key=lambda s: s.export)
        c_lines = [
            f'// Generated by scripts/abi/gen_layout_cases.py --write. Do not edit by hand.',
            f'// Generated layout parity forms for {fam} (6 layouts x direct/compiled, #1484).',
            '',
        ]
        tsv_lines = ['id\texports\tform\tparam\tdtype\tshape\tseeds']
        for sp in fspecs:
            c_lines.append(f'static int lo_{sp.short}(mlx_vector_array *out, const mlx_vector_array in) {{')
            c_lines.append(sp.body.rstrip('\n'))
            c_lines.append('}')
            c_lines.append(
                f'// FORM: {sp.form_name} seeds={sp.seed_count} rank={sp.rank}..{sp.rank} param=0..11'
            )
            c_lines.append(f'static void f_{sp.form_name}(const row *r) {{ {sp.form_call} }}')
            c_lines.append('')
            for mode_idx, mode_name in enumerate(MODE_NAMES):
                compiled = mode_idx == 1
                for lay_idx, lay_name in enumerate(LAYOUT_NAMES):
                    if lay_idx in sp.skip_layouts:
                        assert sp.skip_reason, f'{sp.export}: skip_layouts requires skip_reason'
                        continue
                    param = mode_idx * 6 + lay_idx
                    rid = f'glayout.{sp.short}.{lay_name}.{mode_name}'
                    exps = '+'.join(_layout_exports(sp, lay_idx, compiled))
                    tsv_lines.append(
                        f'{rid}\t{exps}\t{sp.form_name}\t{param}\t{sp.dtype}\t{sp.shape}\t{sp.seeds}'
                    )
        forms_out[f'layout_{fam}.c'] = '\n'.join(c_lines)
        cases_out[f'layout_{fam}.tsv'] = '\n'.join(tsv_lines) + '\n'
    return forms_out, cases_out


def verify_exports_partition(specs: list[OpSpec]) -> None:
    native = set(re.findall(r'"(mlx_\w+)"', EXPORTS_ZIG.read_text(encoding='utf-8')))
    covered = {s.export for s in specs}
    if len(covered) != len(specs):
        seen, dups = set(), []
        for s in specs:
            if s.export in seen:
                dups.append(s.export)
            seen.add(s.export)
        sys.exit(f'gen_layout_cases: duplicate OP_SPECS exports: {sorted(dups)}')
    non_in = set(NON_INPUT_EXPORTS)
    overlap = sorted(covered & non_in)
    if overlap:
        sys.exit(f'gen_layout_cases: exports in both OP_SPECS and NON_INPUT_EXPORTS: {overlap}')
    missing = sorted(native - covered - non_in)
    if missing:
        sys.exit(f'gen_layout_cases: unclassified exports in exports.zig: {missing}')
    extra = sorted((covered | non_in) - native)
    if extra:
        sys.exit(f'gen_layout_cases: classified exports no longer in exports.zig: {extra}')


def main(argv: list[str]) -> int:
    if argv not in (['--write'], ['--check']):
        sys.exit('usage: gen_layout_cases.py --write | --check')
    specs = build_specs()
    verify_exports_partition(specs)
    forms_out, cases_out = render_all(specs)

    if argv == ['--write']:
        for old in FORMS_DIR.glob('layout_*.c'):
            if old.name not in forms_out:
                old.unlink()
        for old in CASES_DIR.glob('layout_*.tsv'):
            if old.name not in cases_out:
                old.unlink()
        for name, content in sorted(forms_out.items()):
            (FORMS_DIR / name).write_text(content, encoding='utf-8')
        for name, content in sorted(cases_out.items()):
            (CASES_DIR / name).write_text(content, encoding='utf-8')
        total_rows = sum(len(v.splitlines()) - 1 for v in cases_out.values())
        print(f'Wrote {len(forms_out)} form files and {len(cases_out)} case files '
              f'({len(specs)} ops, {total_rows} layout rows; {len(NON_INPUT_EXPORTS)} non-input exports classified).')
        return 0

    # --check
    problems = []
    existing_forms = {p.name for p in FORMS_DIR.glob('layout_*.c')}
    existing_cases = {p.name for p in CASES_DIR.glob('layout_*.tsv')}
    if existing_forms != set(forms_out):
        problems.append(f'layout form files mismatch: disk={sorted(existing_forms)} expected={sorted(forms_out)}')
    if existing_cases != set(cases_out):
        problems.append(f'layout case files mismatch: disk={sorted(existing_cases)} expected={sorted(cases_out)}')
    for name, content in sorted(forms_out.items()):
        p = FORMS_DIR / name
        if not p.is_file() or p.read_text(encoding='utf-8') != content:
            problems.append(f'stale form file: scripts/abi/forms/{name}')
    for name, content in sorted(cases_out.items()):
        p = CASES_DIR / name
        if not p.is_file() or p.read_text(encoding='utf-8') != content:
            problems.append(f'stale case file: scripts/abi/cases/{name}')
    if problems:
        for msg in problems:
            print(msg, file=sys.stderr)
        sys.exit('gen_layout_cases --check failed; run `python3 scripts/abi/gen_layout_cases.py --write`')
    total_rows = sum(len(v.splitlines()) - 1 for v in cases_out.values())
    print(f'gen_layout_cases --check: ok ({len(specs)} ops, {total_rows} layout rows, '
          f'{len(NON_INPUT_EXPORTS)} non-input exports classified).')
    return 0


if __name__ == '__main__':
    raise SystemExit(main(sys.argv[1:]))
