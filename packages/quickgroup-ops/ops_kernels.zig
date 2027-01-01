// SPDX-License-Identifier: Apache-2.0
//! Zero-import manifest of generated KGDAG kernels dispatched by `src/ops.zig` and
//! `packages/quicksilver-core/backend/metal.zig`. Imported directly by both `build.zig` (for `--only-file`
//! subset generation) and the runtime dispatchers (`metal_units.findDeclared` /
//! `metal_units.getDeclared`), so asking for an undeclared kernel fails at compile time.

pub const OPS_MATMUL = [_][:0]const u8{
    "qs_fus__ops_bf16_gemm_nt",
    "qs_fus__ops_bf16_gemm_nt_bm8",
    "qs_fus__ops_bf16_gemm_nt_small_n_bm8",
    "qs_fus__ops_bf16_gemm_nn",
    "qs_fus__ops_bf16_gemm_nn_bm8",
    "qs_fus__ops_bf16_gemm_nn_small_n_bm8",
    "qs_fus__ops_bf16_gemv_n1",
    "qs_fus__ops_q4_g64_gemm_bf16",
    "qs_fus__ops_q4_g64_gemm_bm4_bf16",
    "qs_fus__ops_q4_g64_gemm_bm8_bf16",
    "qs_fus__ops_q2_g64_gemm_bm4_bf16",
    "qs_fus__ops_q2_g64_gemm_bm8_bf16",
    "qs_fus__ops_bf16_gemm_nn_tiled",
};

pub const NAX_OPS = [_][:0]const u8{
    "qs_fus__nax_bf16_gemm_nt_nax",
    "qs_fus__nax_bf16_gemm_nn_nax",
    "qs_fus__nax_q4_g64_gemm_nax_bf16",
    "qs_fus__nax_q4_g64_gemm_nax_smallm_bf16",
};

pub const OPS_NORM_REDUCE = [_][:0]const u8{
    "qs_fus__ops_rms_norm_bf16",
    "qs_fus__ops_rms_norm_mlx_bf16",
    "qs_fus__ops_rms_norm_f16",
    "qs_fus__ops_rms_norm_mlx_f16",
    "qs_fus__ops_rms_norm_f32",
    "qs_fus__ops_rms_norm_mlx_f32",
    "qs_fus__ops_rope_bf16",
    "qs_fus__ops_rope_f32",
    "qs_fus__ops_rope_dynamic_bf16",
    "qs_fus__ops_rope_dynamic_f32",
    "qs_fus__ops_rope_mlx_bf16",
    "qs_fus__ops_rope_mlx_f32",
    "qs_fus__ops_rope_dynamic_mlx_bf16",
    "qs_fus__ops_rope_dynamic_mlx_f32",
    "qs_fus__ops_reduce_axis_small_bf16",
    "qs_fus__ops_reduce_axis_small_minmax_bf16",
    "qs_fus__ops_reduce_axis_small_bf16_to_f32",
    "qs_fus__ops_reduce_axis_small_f32",
    "qs_fus__ops_reduce_axis_small_i32",
    "qs_fus__ops_reduce_axis_bf16",
    "qs_fus__ops_reduce_axis_minmax_bf16",
    "qs_fus__ops_reduce_axis_bf16_to_f32",
    "qs_fus__ops_reduce_axis_f32",
    "qs_fus__ops_reduce_axis_i32",
    "qs_fus__ops_softmax_axis_small_bf16",
    "qs_fus__ops_softmax_axis_small_bf16_to_f32",
    "qs_fus__ops_softmax_axis_small_f32",
    "qs_fus__ops_softmax_axis_bf16",
    "qs_fus__ops_softmax_axis_bf16_to_f32",
    "qs_fus__ops_softmax_axis_f32",
};

pub const OPS_GELU = [_][:0]const u8{
    "qs_fus__mlx_u1_gelu_v_bf16",
    "qs_fus__mlx_u1_gelu_vn_bf16",
    "qs_fus__mlx_u1_gelu_v_f16",
    "qs_fus__mlx_u1_gelu_vn_f16",
    "qs_fus__mlx_u1_gelu_v_f32",
    "qs_fus__mlx_u1_gelu_vn_f32",
    "qs_fus__mlx_u1_gelu_approx_v_bf16",
    "qs_fus__mlx_u1_gelu_approx_vn_bf16",
    "qs_fus__mlx_u1_gelu_approx_v_f16",
    "qs_fus__mlx_u1_gelu_approx_vn_f16",
    "qs_fus__mlx_u1_gelu_approx_v_f32",
    "qs_fus__mlx_u1_gelu_approx_vn_f32",
};

pub const USED_KERNELS = OPS_MATMUL ++ NAX_OPS ++ OPS_NORM_REDUCE ++ OPS_GELU;
