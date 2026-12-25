// SPDX-License-Identifier: Apache-2.0
//! `quickgroup-attn` — Generic composable KGDAG attention kernel group with mirrored
//! `shared/`, `bf16/`, and `int8/` sub-lanes.
//!
//! Single-owner header and graph package: hosts `packages/groups/attn/kernels/**/*.qkh.hpp`
//! (loaded by `qs-fusion-gen --device-msl` under the `attn/` include prefix), owns all
//! 26 canonical attention KGDAG graphs (`graphs.zig`), retains the 3 standalone `#1590`
//! M5 Ultra speed-exception kernels (`msl.zig`), and provides typed `op_contract`-gated
//! runtime dispatchers (`bf16.zig`, `int8.zig`).

const std = @import("std");
const units = @import("units");

pub const msl = @import("quickgroup_attn_msl");
pub const graphs = @import("graphs.zig");
pub const shared = @import("shared.zig");
pub const bf16 = @import("bf16.zig");
pub const int8 = @import("int8.zig");

pub const KERNEL_UNITS = units.KERNEL_UNITS;

pub const KERNEL_SOURCES: [KERNEL_UNITS.len][]const u8 = blk: {
    var out: [KERNEL_UNITS.len][]const u8 = undefined;
    for (KERNEL_UNITS, 0..) |name, i| {
        out[i] = @embedFile(name);
    }
    break :blk out;
};

pub fn source(comptime name: []const u8) []const u8 {
    inline for (KERNEL_UNITS, 0..) |u, i| {
        if (comptime std.mem.eql(u8, u, name)) return KERNEL_SOURCES[i];
    }
    @compileError("kernel unit not in KERNEL_UNITS: " ++ name);
}

pub const EXPECTED_DEV_GRAPH_COUNT: usize = 26;
pub const EXPECTED_AOT_GRAPH_COUNT: usize = 26;

pub const PACKAGE_MANIFEST: []const u8 = @embedFile("quickpack.yaml");
pub const NOTICE_TEXT: []const u8 = @embedFile("NOTICE");
