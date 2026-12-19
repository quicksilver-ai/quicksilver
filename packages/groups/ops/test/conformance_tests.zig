// SPDX-License-Identifier: Apache-2.0
//! Headless conformance tests for `quickgroup-ops`:
//! - Every declared entry exists in its single-owner `.qk.hpp` unit and is absent from `src/metal/qs_ops.metal`.
//! - `backends.tsv` declares each unit as Metal-only `.precise`.

const std = @import("std");
const qs = @import("quicksilver");
const kg_ops = @import("quickgroup_ops");

test "quickgroup-ops: COPY_ENTRIES and LAYOUT_ENTRIES are unique, present in unit MSL, and removed from legacy OPS_MSL" {
    try std.testing.expect(std.mem.indexOf(u8, kg_ops.PACKAGE_MANIFEST, "name: quickgroup-ops") != null);
    try std.testing.expect(std.mem.indexOf(u8, kg_ops.BACKENDS_MANIFEST, "kernels/qs_ops_copy.qk.hpp\tmetal\tprecise") != null);
    try std.testing.expect(std.mem.indexOf(u8, kg_ops.BACKENDS_MANIFEST, "kernels/qs_ops_layout.qk.hpp\tmetal\tprecise") != null);

    var buf: [128]u8 = undefined;
    for (kg_ops.COPY_ENTRIES, 0..) |entry, i| {
        for (kg_ops.COPY_ENTRIES[i + 1 ..]) |other| {
            try std.testing.expect(!std.mem.eql(u8, entry, other));
        }
        for (kg_ops.LAYOUT_ENTRIES) |other| {
            try std.testing.expect(!std.mem.eql(u8, entry, other));
        }
        const sig = try std.fmt.bufPrint(&buf, "kernel void {s}(", .{entry});
        try std.testing.expect(std.mem.indexOf(u8, kg_ops.COPY_MSL, sig) != null);
        try std.testing.expect(std.mem.indexOf(u8, qs.ops.OPS_MSL, sig) == null);
    }
    for (kg_ops.LAYOUT_ENTRIES, 0..) |entry, i| {
        for (kg_ops.LAYOUT_ENTRIES[i + 1 ..]) |other| {
            try std.testing.expect(!std.mem.eql(u8, entry, other));
        }
        const sig = try std.fmt.bufPrint(&buf, "kernel void {s}(", .{entry});
        try std.testing.expect(std.mem.indexOf(u8, kg_ops.LAYOUT_MSL, sig) != null);
        try std.testing.expect(std.mem.indexOf(u8, qs.ops.OPS_MSL, sig) == null);
    }
}
