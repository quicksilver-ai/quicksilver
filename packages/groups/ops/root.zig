// SPDX-License-Identifier: Apache-2.0
//! `quickgroup-ops` — Single-owner foundation compute kernels migrated from `src/metal/qs_ops.metal`.

pub const COPY_MSL: []const u8 = @embedFile("kernels/qs_ops_copy.qk.hpp");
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
