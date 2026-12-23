// SPDX-License-Identifier: Apache-2.0
//! `quickgroup-ops` — Single-owner foundation compute kernels migrated from `src/metal/qs_ops.metal`.

const common_header = @import("quickgroup_common_header");

pub const COPY_SOURCE: []const u8 = @embedFile("kernels/qs_ops_copy.qk.hpp");
pub const COPY_MSL: []const u8 = common_header.assembleStaticMsl(common_header.QS_KERNEL_HEADER, COPY_SOURCE);
pub const LAYOUT_SOURCE: []const u8 = @embedFile("kernels/qs_ops_layout.qk.hpp");
pub const LAYOUT_MSL: []const u8 = common_header.assembleStaticMsl(common_header.QS_KERNEL_HEADER, LAYOUT_SOURCE);
pub const NORM_REDUCE_SOURCE: []const u8 = @embedFile("kernels/qs_ops_norm_reduce.qk.hpp");
pub const NORM_REDUCE_MSL: []const u8 = common_header.assembleStaticMsl(common_header.QS_KERNEL_HEADER, NORM_REDUCE_SOURCE);
pub const MATMUL_MLX_SOURCE: []const u8 = @embedFile("kernels/qs_ops_matmul_mlx.qk.hpp");
pub const MATMUL_MLX_MSL: []const u8 = common_header.assembleStaticMsl(common_header.QS_KERNEL_HEADER, MATMUL_MLX_SOURCE);
pub const MATMUL_SOURCE: []const u8 = @embedFile("kernels/qs_ops_matmul.qk.hpp");
pub const MATMUL_MSL: []const u8 = common_header.assembleStaticMsl(common_header.QS_KERNEL_HEADER, MATMUL_SOURCE);
pub const SDPA_SOURCE: []const u8 = @embedFile("kernels/qs_ops_sdpa.qk.hpp");
pub const SDPA_MSL: []const u8 = common_header.assembleStaticMsl(common_header.QS_KERNEL_HEADER, SDPA_SOURCE);
pub const BACKENDS_MANIFEST: []const u8 = @embedFile("backends.tsv");
pub const PACKAGE_MANIFEST: []const u8 = @embedFile("quickpack.yaml");

pub const COPY_ENTRIES = [_][:0]const u8{
    "qs_embed_take_bf16",
    "qs_embed_take_f32",
    "qs_take_axis_vec16_bf16",
    "qs_strided_slice_copy_bf16",
    "qs_concat2_u16",
    "qs_concat2_u32",
    "qs_concat2_u8",
    "qs_concat2_vec16",
    "qs_fill_bf16",
    "qs_fill_u32",
    "qs_fill_f32",
    "qs_fill_bf16_vec8",
    "qs_fill_u32_vec4",
    "qs_fill_u32_vec16",
    "qs_fill_f32_vec4",
    "qs_cast_bf16_to_f32",
    "qs_cast_f32_to_bf16",
    "qs_cast_u32_to_u32",
    "qs_cast_i32_to_f32",
    "qs_cast_f32_to_i32",
    "qs_cast_i32_to_bf16",
    "qs_cast_bf16_to_i32",
    "qs_tile_bf16",
    "qs_copy_strided_u16",
    "qs_copy_strided_u32",
    "qs_copy_strided_u8",
};

pub const LAYOUT_ENTRIES = [_][:0]const u8{
    "qs_elemwise_bf16",
    "qs_elemwise_bf16_v8",
    "qs_sigmoid_bf16",
    "qs_sigmoid_mlx_bf16",
    "qs_ops_sigmoid_f32",
    "qs_sigmoid_mlx_f32",
    "qs_elemwise_bcast_bf16",
    "qs_elemwise_bcast_f32",
    "qs_slice_update_vec16",
    "qs_slice_update_u8",
    "qs_slice_update_u16",
    "qs_slice_update_u32",
    "qs_kv_append_bf16",
    "qs_kv_append_pair_bf16",
    "qs_concat_place_u8",
    "qs_concat_place_u16",
    "qs_concat_place_u32",
    "qs_concat_place_vec16",
    "qs_copy_strided_2d_bf16x4",
    "qs_copy_strided_nd_bf16x4",
    "qs_copy_strided_2d_vec16",
    "qs_copy_strided_nd_vec16",
    "qs_transpose_tiled_u16",
    "qs_copy_strided_2d_u16",
    "qs_copy_strided_3d_u16",
};

pub const NORM_REDUCE_ENTRIES = [_][:0]const u8{
    "qs_rms_norm_bf16",
    "qs_rms_norm_mlx_bf16",
    "qs_rms_norm_f16",
    "qs_rms_norm_mlx_f16",
    "qs_rms_norm_f32",
    "qs_rms_norm_mlx_f32",
    "qs_rope_bf16",
    "qs_rope_f32",
    "qs_rope_dynamic_bf16",
    "qs_rope_dynamic_f32",
    "qs_rope_mlx_bf16",
    "qs_rope_mlx_f32",
    "qs_rope_dynamic_mlx_bf16",
    "qs_rope_dynamic_mlx_f32",
    "qs_reduce_axis_small_bf16",
    "qs_reduce_axis_small_bf16_to_f32",
    "qs_reduce_axis_small_f32",
    "qs_reduce_axis_small_i32",
    "qs_reduce_axis_bf16",
    "qs_reduce_axis_mlx_small_bf16",
    "qs_reduce_axis_mlx_small_f32",
    "qs_reduce_axis_mlx_col_bf16",
    "qs_reduce_axis_mlx_col_f32",
    "qs_reduce_axis_mlx_row_bf16",
    "qs_reduce_axis_mlx_row_f32",
    "qs_reduce_axis_bool_row",
    "qs_reduce_axis_bool_col",
    "qs_argmax_axis_1p_bf16",
    "qs_argmax_axis_1p_f32",
    "qs_argmax_axis_1p_i32",
    "qs_argmax_axis_p1_bf16",
    "qs_argmax_axis_p1_f32",
    "qs_argmax_axis_p1_i32",
    "qs_argmax_axis_p2_f32",
    "qs_argmax_axis_p2_i32",
    "qs_reduce_axis_bf16_to_f32",
    "qs_reduce_axis_f32",
    "qs_reduce_axis_i32",
    "qs_softmax_axis_small_bf16",
    "qs_softmax_axis_small_bf16_to_f32",
    "qs_softmax_axis_small_f32",
    "qs_softmax_axis_bf16",
    "qs_softmax_axis_bf16_to_f32",
    "qs_softmax_axis_f32",
    "qs_softmax_mlx_precise_bf16",
    "qs_softmax_mlx_precise_f32",
    "qs_softmax_mlx_bf16",
    "qs_logsumexp_block_f32",
    "qs_logsumexp_block_bf16",
    "qs_logsumexp_block_f16",
    "qs_logsumexp_looped_f32",
    "qs_logsumexp_looped_bf16",
    "qs_logsumexp_looped_f16",
};

pub const MATMUL_MLX_ENTRIES = [_][:0]const u8{
    "qs_bf16_mlx_gemv_nt_m1_bf16",
    "qs_bf16_mlx_gemv_nn_bf16",
    "qs_bf16_mlx_dot_product_bf16",
    "qs_bf16_mlx_gemv_wide_nv3_kl16_bf16",
    "qs_bf16_mlx_gemv_wide_nv4_kl16_bf16",
    "qs_bf16_mlx_gemv_wide_nv5_kl16_bf16",
    "qs_bf16_mlx_gemv_wide_nv2_kl32_bf16",
    "qs_bf16_mlx_gemv_wide_nv3_kl32_bf16",
    "qs_bf16_mlx_gemv_wide_nv4_kl32_bf16",
    "qs_bf16_mlx_gemv_wide_nv5_kl32_bf16",
    "qs_f32_mlx_gemv_wide_nv3_kl16_f32",
    "qs_f32_mlx_gemv_wide_nv4_kl16_f32",
    "qs_f32_mlx_gemv_wide_nv2_kl32_f32",
    "qs_f32_mlx_gemv_wide_nv3_kl32_f32",
    "qs_f32_mlx_gemv_wide_nv4_kl32_f32",
    "qs_bf16_mlx_gemv_bm1_bn8_sm1_sn32_tm4_tn4",
    "qs_bf16_mlx_gemv_bm1_bn8_sm1_sn32_tm1_tn4",
    "qs_bf16_mlx_gemv_bm1_bn1_sm8_sn4_tm4_tn4",
    "qs_bf16_mlx_gemv_bm1_bn1_sm8_sn4_tm1_tn4",
    "qs_bf16_mlx_gemv_bm4_bn1_sm1_sn32_tm4_tn4",
    "qs_bf16_mlx_gemv_bm8_bn1_sm1_sn32_tm4_tn4",
    "qs_bf16_mlx_gemv_t_bm1_bn2_sm8_sn4_tm4_tn1",
    "qs_bf16_mlx_gemv_t_bm1_bn2_sm8_sn4_tm4_tn4",
    "qs_bf16_mlx_gemv_t_bm1_bn4_sm8_sn4_tm4_tn4",
    "qs_bf16_mlx_gemv_t_bm1_bn8_sm8_sn4_tm4_tn4",
    "qs_bf16_mlx_gemv_t_bm1_bn16_sm8_sn4_tm4_tn4",
    "qs_bf16_mlx_gemv_t_bm1_bn16_sm4_sn8_tm4_tn4",
    "qs_bf16_mlx_gemv_t_bm4_bn2_sm8_sn4_tm4_tn4",
};

pub const MATMUL_ENTRIES = [_][:0]const u8{
    "qs_bf16_gemm_nt",
    "qs_bf16_gemm_nt_bm8",
    "qs_bf16_gemm_nt_small_n_bm8",
    "qs_bf16_gemm_nn",
    "qs_bf16_gemm_nn_bm8",
    "qs_bf16_gemm_nn_small_n_bm8",
    "qs_bf16_gemv_n1",
    "qs_q4_g64_gemm_bf16",
    "qs_q4_g64_gemm_bm4_bf16",
    "qs_q4_g64_gemm_bm8_bf16",
    "qs_q2_g64_gemm_bm4_bf16",
    "qs_q2_g64_gemm_bm8_bf16",
    "qs_bf16_gemm_nn_tiled",
};

pub const SDPA_ENTRIES = [_][:0]const u8{
    "qs_dense_sdpa_mlx_bf16",
    "qs_dense_sdpa_mlx_2pass_1_bf16",
    "qs_dense_sdpa_mlx_2pass_2_bf16",
    "qs_flash_sdpa_prefill_portable_bf16",
};
