// SPDX-License-Identifier: Apache-2.0
//! `quickgroup-elem` — Single-owner composable Metal Gather-MM / Affine-QMM KGDAG kernel group.

const std = @import("std");
pub const elem_abi = @import("qs_elem_abi.zig");
pub const QsGatherMmParams = elem_abi.QsGatherMmParams;

pub const PACKAGE_MANIFEST: []const u8 = @embedFile("quickpack.yaml");

/// Generated KGDAG entry symbols owned by `quickgroup-elem` (compiled AOT in `.mlx_safe` + `.mlx_stock`).
pub const GATHER_MM_ENTRIES = [_][:0]const u8{
    "qs_fus__elem_gather_mm_bf16",
    "qs_fus__elem_gather_qmm_affine_bf16",
};

/// Returns true iff `fn_name` is a registered KGDAG entry in `quickgroup-elem`.
pub fn isEntry(fn_name: []const u8) bool {
    for (GATHER_MM_ENTRIES) |name| {
        if (std.mem.eql(u8, fn_name, name)) return true;
    }
    return false;
}
