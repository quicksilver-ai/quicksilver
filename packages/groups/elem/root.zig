// SPDX-License-Identifier: Apache-2.0
//! `quickgroup-elem` — Single-owner Metal elementwise kernel group.

const std = @import("std");

pub const UNARY_BINARY_MSL: []const u8 = @embedFile("kernels/qs_elem_unary_binary.qk.hpp");
pub const MOVEMENT_MSL: []const u8 = @embedFile("kernels/qs_elem_movement.qk.hpp");
pub const REDUCE_TILE_MSL: []const u8 = @embedFile("kernels/qs_elem_reduce_tile.qk.hpp");
pub const BACKENDS_MANIFEST: []const u8 = @embedFile("backends.tsv");
pub const PACKAGE_MANIFEST: []const u8 = @embedFile("quickpack.yaml");

pub const UNARY_BINARY_ENTRIES = [_][:0]const u8{
    "qs_unary_bf16",
    "qs_unary_f32",
    "qs_unary_f16",
    "qs_unary_i32",
    "qs_unary_u32",
    "qs_unary_bool",
    "qs_isfinite_bf16",
    "qs_isfinite_f32",
    "qs_isfinite_f16",
    "qs_bin_bf16",
    "qs_bin_bf16_bcast_v8",
    "qs_bin_f32",
    "qs_bin_f16",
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
    "qs_arange_i32",
    "qs_arange_u32",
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
    "qs_elem_reduce_axis_f32",
    "qs_elem_reduce_axis_bf16",
    "qs_elem_reduce_axis_i32",
    "qs_reduce_axis_bool",
    "qs_reduce_axis_u32",
    "qs_reduce_axis_i64",
    "qs_reduce_axis_u64",
    "qs_argmax_axis_f32",
    "qs_argmax_axis_bf16",
    "qs_argmax_axis_i32",
    "qs_elem_softmax_axis_f32",
    "qs_elem_softmax_axis_bf16",
    "qs_cum_axis_f32",
    "qs_cum_axis_bf16",
    "qs_cum_axis_i32",
};

/// Returns the single-owner MSL translation unit for a moved elementwise kernel,
/// or `null` if the kernel still resides in `src/metal/qs_elem_ops.metal`.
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
    return null;
}
