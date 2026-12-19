// SPDX-License-Identifier: Apache-2.0
//! `quickgroup-ops` — Single-owner foundation compute kernels migrated from `src/metal/qs_ops.metal`.

pub const COPY_MSL: []const u8 = @embedFile("kernels/qs_ops_copy.qk.hpp");
pub const LAYOUT_MSL: []const u8 = @embedFile("kernels/qs_ops_layout.qk.hpp");
pub const BACKENDS_MANIFEST: []const u8 = @embedFile("backends.tsv");
pub const PACKAGE_MANIFEST: []const u8 = @embedFile("quickpack.yaml");

pub const COPY_ENTRIES = [_][:0]const u8{
    "qs_embed_take_bf16",
    "qs_embed_take_f32",
    "qs_take_axis_vec16_bf16",
    "qs_strided_slice_copy_bf16",
    "qs_concat2_bf16",
    "qs_concat2_f32",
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
    "qs_copy_strided_bf16",
    "qs_copy_strided_f32",
    "qs_copy_strided_u16",
    "qs_copy_strided_u32",
    "qs_copy_strided_u8",
};

pub const LAYOUT_ENTRIES = [_][:0]const u8{
    "qs_elemwise_bf16",
    "qs_elemwise_bf16_v8",
    "qs_sigmoid_bf16",
    "qs_sigmoid_mlx_bf16",
    "qs_sigmoid_f32",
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
