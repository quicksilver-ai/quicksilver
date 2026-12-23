// SPDX-License-Identifier: Apache-2.0
//! `quickgroup-elem` — Single-owner Metal elementwise kernel group.

const std = @import("std");
const common_header = @import("quickgroup_common_header");

const ERFINV_HEADER: []const u8 = @embedFile("kernels/qs_erfinv.h");
const ERFINV_INCLUDE_MARKER: []const u8 = "#include \"qs_erfinv.h\"";

fn inlineErfinv(comptime src: []const u8) []const u8 {
    comptime {
        @setEvalBranchQuota(1_000_000);
        if (std.mem.indexOf(u8, src, ERFINV_INCLUDE_MARKER) == null) return src;
        const parts = common_header.splitOnMarker(src, ERFINV_INCLUDE_MARKER);
        return parts.prefix ++ ERFINV_HEADER ++ "\n" ++ parts.suffix;
    }
}

pub const UNARY_BINARY_SOURCE: []const u8 = @embedFile("kernels/qs_elem_unary_binary.qk.hpp");
pub const UNARY_BINARY_MSL: []const u8 = inlineErfinv(common_header.assembleStaticMsl(common_header.QS_KERNEL_HEADER, UNARY_BINARY_SOURCE));
pub const MOVEMENT_SOURCE: []const u8 = @embedFile("kernels/qs_elem_movement.qk.hpp");
pub const MOVEMENT_MSL: []const u8 = common_header.assembleStaticMsl(common_header.QS_KERNEL_HEADER, MOVEMENT_SOURCE);
pub const REDUCE_TILE_SOURCE: []const u8 = @embedFile("kernels/qs_elem_reduce_tile.qk.hpp");
pub const REDUCE_TILE_MSL: []const u8 = common_header.assembleStaticMsl(common_header.QS_KERNEL_HEADER, REDUCE_TILE_SOURCE);
pub const INDEX_SORT_QUANT_SOURCE: []const u8 = @embedFile("kernels/qs_elem_index_sort_quant.qk.hpp");
pub const INDEX_SORT_QUANT_MSL: []const u8 = inlineErfinv(common_header.assembleStaticMsl(common_header.QS_KERNEL_HEADER, INDEX_SORT_QUANT_SOURCE));
pub const NN_SDPA_SOURCE: []const u8 = @embedFile("kernels/qs_elem_nn_sdpa.qk.hpp");
pub const NN_SDPA_MSL: []const u8 = common_header.assembleStaticMsl(common_header.QS_KERNEL_HEADER, NN_SDPA_SOURCE);
pub const BACKENDS_MANIFEST: []const u8 = @embedFile("backends.tsv");
pub const PACKAGE_MANIFEST: []const u8 = @embedFile("quickpack.yaml");

pub const UNARY_BINARY_ENTRIES = [_][:0]const u8{
    "qs_unary_bf16_native",
    "qs_unary_bf16",
    "qs_unary_f32",
    "qs_unary_f16",
    "qs_unary_u8",
    "qs_unary_i8",
    "qs_unary_u16",
    "qs_unary_i16",
    "qs_unary_i32",
    "qs_unary_u32",
    "qs_unary_i64",
    "qs_unary_u64",
    "qs_unary_bool",
    "qs_isfinite_bf16",
    "qs_isfinite_f32",
    "qs_isfinite_f16",
    "qs_bin_bf16_native",
    "qs_bin_bf16",
    "qs_bin_bf16_bcast_v8_native",
    "qs_bin_bf16_bcast_v8",
    "qs_bin_f32",
    "qs_bin_f16",
    "qs_bin_bool",
    "qs_bin_u8",
    "qs_bin_i8",
    "qs_bin_u16",
    "qs_bin_i16",
    "qs_bin_i32",
    "qs_bin_u32",
    "qs_bin_i64",
    "qs_bin_u64",
    "qs_cmp_bf16",
    "qs_cmp_f32",
    "qs_cmp_f16",
    "qs_cmp_i32",
    "qs_cmp_u32",
    "qs_cmp_i64",
    "qs_cmp_u64",
    "qs_cmp_u8",
    "qs_logical_bool",
    "qs_cast_to_bf16_native",
    "qs_cast_any",
    "qs_copy_strided_u64",
};

pub const MOVEMENT_ENTRIES = [_][:0]const u8{
    "qs_where_u8",
    "qs_where_u16",
    "qs_where_u32",
    "qs_where_u64",
    "qs_arange_f32",
    "qs_arange_bf16",
    "qs_arange_f16",
    "qs_arange_i8",
    "qs_arange_i16",
    "qs_arange_i32",
    "qs_arange_i64",
    "qs_arange_u8",
    "qs_arange_u16",
    "qs_arange_u32",
    "qs_arange_u64",
    "qs_fill_u8",
    "qs_fill_u16",
    "qs_fill_u64",
    "qs_fill_u128x4",
    "qs_pad_u8",
    "qs_pad_u16",
    "qs_pad_u32",
    "qs_pad_u64",
    "qs_elem_slice_update_u8",
    "qs_elem_slice_update_u16",
    "qs_elem_slice_update_u32",
    "qs_elem_slice_update_u64",
    "qs_dyn_slice_update_u8",
    "qs_dyn_slice_update_u16",
    "qs_dyn_slice_update_u32",
    "qs_dyn_slice_update_u64",
};

pub const REDUCE_TILE_ENTRIES = [_][:0]const u8{
    "qs_copy_into_slice_u8",
    "qs_copy_into_slice_u16",
    "qs_copy_into_slice_u16x4",
    "qs_copy_into_slice_u32",
    "qs_copy_into_slice_u64",
    "qs_tile_general_u8",
    "qs_tile_general_u16",
    "qs_tile_general_u32",
    "qs_tile_general_u64",
    "qs_tile_vec16",
    "qs_reduce_axis_bool",
    "qs_reduce_axis_u32",
    "qs_reduce_axis_i64",
    "qs_reduce_axis_u64",
    "qs_argmax_axis_f32",
    "qs_argmax_axis_bf16",
    "qs_argmax_axis_i32",
    "qs_cum_axis_f32",
    "qs_cummax_axis_bf16",
    "qs_cum_axis_bf16",
    "qs_cum_axis_f16",
    "qs_cum_axis_i32",
    "qs_cum_axis_u64",
};

pub const INDEX_SORT_QUANT_ENTRIES = [_][:0]const u8{
    "qs_take_axis_u8",
    "qs_take_axis_u16",
    "qs_take_axis_u32",
    "qs_take_axis_u64",
    "qs_take_along_u8",
    "qs_take_along_u16",
    "qs_take_along_bf16",
    "qs_take_along_u32",
    "qs_take_along_u64",
    "qs_gather_u8",
    "qs_gather_u16",
    "qs_gather_u32",
    "qs_gather_u64",
    "qs_put_along_clear",
    "qs_put_along_claim",
    "qs_put_along_u8",
    "qs_put_along_u16",
    "qs_put_along_u32",
    "qs_scatter_add_f32",
    "qs_scatter_add_bf16",
    "qs_scatter_add_i32",
    "qs_argsort_small",
    "qs_bitonic_init",
    "qs_bitonic_step_global",
    "qs_bitonic_local_block",
    "qs_bitonic_extract",
    "qs_argsort_small_64",
    "qs_bitonic_init_64",
    "qs_bitonic_step_global_64",
    "qs_bitonic_local_block_64",
    "qs_quantize_affine_f32",
    "qs_quantize_affine_bf16",
    "qs_quantize_affine_f16",
    "qs_dequantize_affine_bf16",
    "qs_dequantize_affine_f32",
    "qs_dequantize_affine_f16",
    "qs_threefry_gen",
    "qs_random_categorical",
    "qs_gather_mm_bf16",
    "qs_gather_qmm_affine_bf16",
    "qs_qmm_affine_gen_bf16",
};

pub const NN_SDPA_ENTRIES = [_][:0]const u8{
    "qs_elem_rope_bf16",
    "qs_elem_rope_f32",
    "qs_conv1d_bf16",
    "qs_conv1d_f32",
    "qs_matmul_gen_bf16",
    "qs_matmul_gen_f32",
    "qs_matmul_gen_f16",
    "qs_sdpa_masked_bf16",
    "qs_sdpa_masked_f32",
    "qs_sdpa_masked_mlx_bf16",
    "qs_sdpa_masked_mlx_f32",
    "qs_sdpa_masked_mlx_2pass_1_bf16",
    "qs_sdpa_masked_mlx_2pass_2_bf16",
    "qs_encode_fp8",
    "qs_decode_fp8",
    "qs_gated_delta",
    "qs_ln_f32",
    "qs_ln_f16",
    "qs_ln_bf16",
    "qs_interval_mm",
    "qs_mask_mm",
    "qs_qq_groups",
    "qs_qq_dot",
};

/// Returns the single-owner MSL translation unit for an elementwise kernel,
/// or `null` if `fn_name` is not registered in `quickgroup-elem`.
pub fn sourceFor(fn_name: []const u8) ?[]const u8 {
    for (UNARY_BINARY_ENTRIES) |name| {
        if (std.mem.eql(u8, fn_name, name)) return UNARY_BINARY_MSL;
    }
    for (MOVEMENT_ENTRIES) |name| {
        if (std.mem.eql(u8, fn_name, name)) return MOVEMENT_MSL;
    }
    for (REDUCE_TILE_ENTRIES) |name| {
        if (std.mem.eql(u8, fn_name, name)) return REDUCE_TILE_MSL;
    }
    for (INDEX_SORT_QUANT_ENTRIES) |name| {
        if (std.mem.eql(u8, fn_name, name)) return INDEX_SORT_QUANT_MSL;
    }
    for (NN_SDPA_ENTRIES) |name| {
        if (std.mem.eql(u8, fn_name, name)) return NN_SDPA_MSL;
    }
    return null;
}
