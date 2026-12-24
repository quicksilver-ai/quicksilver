// SPDX-License-Identifier: Apache-2.0
//! Headless conformance tests for `quickgroup-elem`:
//! - Exact bijection between `ALL_UNITS` and the generated `BACKENDS_MANIFEST` (derived from
//!   `packages/groups/elem/kernels/*.qk.hpp.unit` — no hand-written entry count, `#1424`).
//! - Every declared entry is unique across all units, matches `kernel void <name>(` in its
//!   own `.qk.hpp` unit, and routes back to that exact unit via `sourceFor`.
//! - Every `.qk.hpp` unit's `kernel void` count matches its entry list length (bijection).

const std = @import("std");
const kg_elem = @import("quickgroup_elem");

const UnitSpec = struct {
    rel_path: []const u8,
    math_mode: []const u8,
    msl: []const u8,
    entries: []const [:0]const u8,
};

const ALL_UNITS = [_]UnitSpec{
    .{
        .rel_path = "kernels/qs_elem_unary_binary.qk.hpp",
        .math_mode = "mlx_safe",
        .msl = kg_elem.UNARY_BINARY_MSL,
        .entries = &kg_elem.UNARY_BINARY_ENTRIES,
    },
    .{
        .rel_path = "kernels/qs_elem_movement.qk.hpp",
        .math_mode = "mlx_safe",
        .msl = kg_elem.MOVEMENT_MSL,
        .entries = &kg_elem.MOVEMENT_ENTRIES,
    },
    .{
        .rel_path = "kernels/qs_elem_reduce_tile.qk.hpp",
        .math_mode = "precise",
        .msl = kg_elem.REDUCE_TILE_MSL,
        .entries = &kg_elem.REDUCE_TILE_ENTRIES,
    },
    .{
        .rel_path = "kernels/qs_elem_index_sort_quant.qk.hpp",
        .math_mode = "mlx_safe",
        .msl = kg_elem.INDEX_SORT_QUANT_MSL,
        .entries = &kg_elem.INDEX_SORT_QUANT_ENTRIES,
    },
    .{
        .rel_path = "kernels/qs_elem_nn_sdpa.qk.hpp",
        .math_mode = "mlx_safe",
        .msl = kg_elem.NN_SDPA_MSL,
        .entries = &kg_elem.NN_SDPA_ENTRIES,
    },
};

fn countKernelDecls(src: []const u8) usize {
    var count: usize = 0;
    var lines = std.mem.splitScalar(u8, src, '\n');
    while (lines.next()) |line| {
        if (std.mem.startsWith(u8, line, "kernel void ") and !std.mem.startsWith(u8, line, "kernel void NAME(")) {
            count += 1;
        }
    }
    return count;
}

fn hasKernelDecl(src: []const u8, entry: []const u8, sig_buf: *[128]u8) !bool {
    const direct = try std.fmt.bufPrint(sig_buf, "kernel void {s}(", .{entry});
    return std.mem.indexOf(u8, src, direct) != null;
}

test "quickgroup-elem: manifests, unit-file set bijection, uniqueness, and sourceFor routing" {
    try std.testing.expect(std.mem.indexOf(u8, kg_elem.PACKAGE_MANIFEST, "name: quickgroup-elem") != null);
    try std.testing.expect(std.mem.indexOf(u8, kg_elem.PACKAGE_MANIFEST, "test: zig build quickgroup-elem-test") != null);

    var row_buf: [160]u8 = undefined;
    var sig_buf: [128]u8 = undefined;

    // Exact set bijection between declared units and generated BACKENDS_MANIFEST (from *.qk.hpp.unit).
    var manifest_unit_count: usize = 0;
    var mlines = std.mem.splitScalar(u8, kg_elem.BACKENDS_MANIFEST, '\n');
    while (mlines.next()) |raw| {
        const line = std.mem.trim(u8, raw, " \t\r");
        if (line.len == 0 or line[0] == '#') continue;
        const tab = std.mem.indexOfScalar(u8, line, '\t') orelse return error.MalformedManifestRow;
        const rel = line[0..tab];
        var found = false;
        for (ALL_UNITS) |u| {
            if (std.mem.eql(u8, u.rel_path, rel)) {
                found = true;
                break;
            }
        }
        try std.testing.expect(found);
        manifest_unit_count += 1;
    }
    try std.testing.expectEqual(ALL_UNITS.len, manifest_unit_count);

    for (ALL_UNITS, 0..) |unit, ui| {
        const row = try std.fmt.bufPrint(&row_buf, "{s}\tmetal\t{s}", .{ unit.rel_path, unit.math_mode });
        try std.testing.expect(std.mem.indexOf(u8, kg_elem.BACKENDS_MANIFEST, row) != null);

        // Exact bijection: number of kernel definitions equals entry list length.
        try std.testing.expectEqual(unit.entries.len, countKernelDecls(unit.msl));

        for (unit.entries, 0..) |entry, ei| {
            // Unique within unit and across all subsequent units.
            for (unit.entries[ei + 1 ..]) |other| {
                try std.testing.expect(!std.mem.eql(u8, entry, other));
            }
            for (ALL_UNITS[ui + 1 ..]) |other_unit| {
                for (other_unit.entries) |other| {
                    try std.testing.expect(!std.mem.eql(u8, entry, other));
                }
            }

            // Defined in its unit MSL and routed back to this exact unit by sourceFor.
            try std.testing.expect(try hasKernelDecl(unit.msl, entry, &sig_buf));
            const routed = kg_elem.sourceFor(entry) orelse return error.MissingSourceForEntry;
            try std.testing.expectEqual(unit.msl.ptr, routed.ptr);
            try std.testing.expectEqual(unit.msl.len, routed.len);
        }
    }

    try std.testing.expect(kg_elem.sourceFor("qs_nonexistent_elem_kernel") == null);

    // Single-owner header tracking (#1364): every static unit records its inlined headers at assembly time.
    try std.testing.expectEqual(@as(usize, 1), kg_elem.UNARY_BINARY_HEADERS.len);
    try std.testing.expectEqualStrings("packages/groups/common/include/qs_kernel.h", kg_elem.UNARY_BINARY_HEADERS[0].path);
    try std.testing.expectEqual(@as(usize, 1), kg_elem.INDEX_SORT_QUANT_HEADERS.len);
    try std.testing.expectEqualStrings("packages/groups/common/include/qs_kernel.h", kg_elem.INDEX_SORT_QUANT_HEADERS[0].path);
}
