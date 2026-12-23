// SPDX-License-Identifier: Apache-2.0
//! Conformance tests for `quickgroup-elem`:
//! - Every declared entry is unique across all `.qk.hpp` units, matches `kernel void <name>(`
//!   in its own `.qk.hpp` unit, and routes back to that exact unit via `sourceFor`.
//! - Every `.qk.hpp` unit's `kernel void` count matches its entry list length (bijection).
//! - The set of units declared in the generated `BACKENDS_MANIFEST` equals the exact set of
//!   standalone kernel files (`.qk.hpp` and `.metal`) under `packages/groups/elem/kernels/` (#1424).
//! - Deleted dead kernels (`qs_elem_softmax_axis_{f32,bf16}`) are absent.

const std = @import("std");
const kg_elem = @import("quickgroup_elem");
const kg_common = @import("quickgroup_common");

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

test "quickgroup-elem: manifests, bijection, unit-set vs disk files, uniqueness, sourceFor routing, and dead-kernel absence" {
    const a = std.testing.allocator;
    const io = std.testing.io;

    try std.testing.expect(std.mem.indexOf(u8, kg_elem.PACKAGE_MANIFEST, "name: quickgroup-elem") != null);
    try std.testing.expect(std.mem.indexOf(u8, kg_elem.PACKAGE_MANIFEST, "test: zig build quickgroup-elem-test") != null);

    var row_buf: [160]u8 = undefined;
    var sig_buf: [128]u8 = undefined;
    var total_entries: usize = 0;

    for (ALL_UNITS, 0..) |unit, ui| {
        const row = try std.fmt.bufPrint(&row_buf, "{s}\tmetal\t{s}", .{ unit.rel_path, unit.math_mode });
        try std.testing.expect(std.mem.indexOf(u8, kg_elem.BACKENDS_MANIFEST, row) != null);

        // Exact bijection: number of kernel definitions (direct + macro-instantiated) equals entry list length.
        try std.testing.expectEqual(unit.entries.len, countKernelDecls(unit.msl));
        total_entries += unit.entries.len;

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

    try std.testing.expect(total_entries > 0);

    // Compare the set of declared units in BACKENDS_MANIFEST against the set of standalone
    // kernel files (`.qk.hpp` and `.metal`) on disk under `packages/groups/elem/kernels/` (#1424).
    const manifest_rows = try kg_common.backends_tsv.parseAllAlloc(a, kg_elem.BACKENDS_MANIFEST);
    defer a.free(manifest_rows);

    var disk_files: std.ArrayList([]u8) = .empty;
    defer {
        for (disk_files.items) |p| a.free(p);
        disk_files.deinit(a);
    }
    var kdir = try std.Io.Dir.cwd().openDir(io, "packages/groups/elem/kernels", .{ .iterate = true });
    defer kdir.close(io);
    var walker = try kdir.walk(a);
    defer walker.deinit();
    while (try walker.next(io)) |ent| {
        if (ent.kind != .file) continue;
        if (std.mem.endsWith(u8, ent.basename, ".qkh.hpp")) continue;
        if (std.mem.endsWith(u8, ent.basename, ".qk.hpp") or std.mem.endsWith(u8, ent.basename, ".metal")) {
            try disk_files.append(a, try std.fmt.allocPrint(a, "kernels/{s}", .{ent.path}));
        }
    }
    try std.testing.expectEqual(disk_files.items.len, manifest_rows.len);
    for (disk_files.items) |rel| {
        var found = false;
        for (manifest_rows) |row| {
            if (std.mem.eql(u8, row.rel_path, rel)) {
                found = true;
                break;
            }
        }
        try std.testing.expect(found);
    }

    try std.testing.expect(kg_elem.sourceFor("qs_ln_f32") == null);
    try std.testing.expect(kg_elem.sourceFor("qs_ln_f16") == null);
    try std.testing.expect(kg_elem.sourceFor("qs_ln_bf16") == null);
    try std.testing.expect(kg_elem.sourceFor("qs_argmax_axis_f32") == null);
    try std.testing.expect(kg_elem.sourceFor("qs_argmax_axis_bf16") == null);
    try std.testing.expect(kg_elem.sourceFor("qs_argmax_axis_i32") == null);
    try std.testing.expect(kg_elem.sourceFor("qs_dequantize_affine_bf16") == null);
    try std.testing.expect(kg_elem.sourceFor("qs_dequantize_affine_f32") == null);
    try std.testing.expect(kg_elem.sourceFor("qs_dequantize_affine_f16") == null);
    try std.testing.expect(kg_elem.sourceFor("qs_elem_rope_bf16") == null);
    try std.testing.expect(kg_elem.sourceFor("qs_elem_rope_f32") == null);
    try std.testing.expect(kg_elem.sourceFor("qs_unary_f16") == null);
    try std.testing.expect(kg_elem.sourceFor("qs_unary_bf16") == null);
    try std.testing.expect(kg_elem.sourceFor("qs_unary_f32") == null);
    try std.testing.expect(kg_elem.sourceFor("qs_bin_bf16") == null);
    try std.testing.expect(kg_elem.sourceFor("qs_bin_bf16_bcast_v8") == null);
    try std.testing.expect(kg_elem.sourceFor("qs_bin_f32") == null);
    try std.testing.expect(kg_elem.sourceFor("qs_bin_f16") == null);
    try std.testing.expect(kg_elem.sourceFor("qs_elem_softmax_axis_f32") == null);
    try std.testing.expect(kg_elem.sourceFor("qs_elem_softmax_axis_bf16") == null);
    try std.testing.expect(kg_elem.sourceFor("qs_elem_reduce_axis_f32") == null);
    try std.testing.expect(kg_elem.sourceFor("qs_elem_reduce_axis_bf16") == null);
    try std.testing.expect(kg_elem.sourceFor("qs_elem_reduce_axis_i32") == null);
    try std.testing.expect(kg_elem.sourceFor("qs_matmul_gen_bf16") == null);
    try std.testing.expect(kg_elem.sourceFor("qs_matmul_gen_f32") == null);
    try std.testing.expect(kg_elem.sourceFor("qs_matmul_gen_f16") == null);
    try std.testing.expect(kg_elem.sourceFor("qs_nonexistent_elem_kernel") == null);
}
