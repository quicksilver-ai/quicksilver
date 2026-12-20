// SPDX-License-Identifier: Apache-2.0
//! `quickgroup-elem` — Single-owner Metal elementwise kernel group.

const std = @import("std");

pub const UNARY_BINARY_MSL: []const u8 = @embedFile("kernels/qs_elem_unary_binary.qk.hpp");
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

/// Returns the single-owner MSL translation unit for a moved elementwise kernel,
/// or `null` if the kernel still resides in `src/metal/qs_elem_ops.metal`.
pub fn sourceFor(fn_name: []const u8) ?[]const u8 {
    for (UNARY_BINARY_ENTRIES) |name| {
        if (std.mem.eql(u8, fn_name, name)) return UNARY_BINARY_MSL;
    }
    return null;
}
