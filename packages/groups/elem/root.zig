// SPDX-License-Identifier: Apache-2.0
//! `quickgroup-elem` — Single-owner Metal elementwise kernel group.

const std = @import("std");
const common_header = @import("quickgroup_common_header");
pub const elem_abi = @import("qs_elem_abi.zig");
pub const QsGatherMmParams = elem_abi.QsGatherMmParams;

pub const HeaderInput = common_header.HeaderInput;

pub const ELEM_ABI_HEADER_DISK: []const u8 = @embedFile("kernels/qs_elem_abi.h");
pub const INDEX_SORT_QUANT_SOURCE: []const u8 = @embedFile("kernels/qs_elem_index_sort_quant.qk.hpp");
const INDEX_SORT_QUANT_UNIT = common_header.inlineHeaderStatic(
    common_header.assembleStaticUnit(common_header.QS_KERNEL_HEADER_PATH, common_header.QS_KERNEL_HEADER, INDEX_SORT_QUANT_SOURCE),
    .{ .marker = elem_abi.HEADER_MARKER, .path = elem_abi.HEADER_PATH, .source = elem_abi.PORTABLE_HEADER },
);
pub const INDEX_SORT_QUANT_MSL: []const u8 = INDEX_SORT_QUANT_UNIT.source;
pub const INDEX_SORT_QUANT_HEADERS: []const HeaderInput = INDEX_SORT_QUANT_UNIT.headers;

pub const BACKENDS_MANIFEST: []const u8 = @embedFile("backends.tsv");
pub const PACKAGE_MANIFEST: []const u8 = @embedFile("quickpack.yaml");

pub const INDEX_SORT_QUANT_ENTRIES = [_][:0]const u8{
    "qs_gather_mm_bf16",
    "qs_gather_qmm_affine_bf16",
    "qs_qmm_affine_gen_bf16",
};

/// Returns the single-owner MSL translation unit for an elementwise kernel,
/// or `null` if `fn_name` is not registered in `quickgroup-elem`.
pub fn sourceFor(fn_name: []const u8) ?[]const u8 {
    for (INDEX_SORT_QUANT_ENTRIES) |name| {
        if (std.mem.eql(u8, fn_name, name)) return INDEX_SORT_QUANT_MSL;
    }
    return null;
}
