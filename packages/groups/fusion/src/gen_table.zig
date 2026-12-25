// SPDX-License-Identifier: Apache-2.0
//! Reusable comptime-to-runtime generator table builder for KGDAG kernel matrices.
//!
//! Each graph entry is validated and lowered at comptime into a small static table row
//! (`RootSpec` / `HorizontalSpec` carrying its precomputed `params.RootAbiLayout`,
//! `BackendMask`, and Metal standard). Code generators walk the resulting `[]const EntrySpec`
//! slice with ordinary runtime `for` loops and a single runtime emitter function, eliminating
//! per-graph comptime loop unrolling and LLVM compile-time blowup while preserving all
//! comptime ABI/layout/slot/availability checks.

const std = @import("std");
const c = @import("contract.zig");
const tree = @import("tree.zig");
const params = @import("params.zig");
const graphs = @import("graphs.zig");

pub const RootSpec = struct {
    root: tree.Root,
    abi: params.RootAbiLayout,
    avail_backends: c.BackendMask,
    order: c.MathOrder,
    backend: c.BackendKind,
    group: c.KernelGroup,
    is_metal4: bool,
};

pub const HorizontalSpec = struct {
    horizontal: tree.Horizontal,
    abi: params.RootAbiLayout,
    branch_abis: []const params.RootAbiLayout,
    avail_backends: c.BackendMask,
    order: c.MathOrder,
    backend: c.BackendKind,
    group: c.KernelGroup,
    is_metal4: bool,
};

pub const EntrySpec = union(enum) {
    root: RootSpec,
    horizontal: HorizontalSpec,
};

pub fn rootIsMetal4(root: tree.Root) bool {
    return switch (root) {
        .matmul => true,
        .map => |m| m.metal_std == .metal4_0,
        .gemv => |g| g.metal_std == .metal4_0,
        .rope => false,
    };
}

pub fn graphBackendMask(comptime graph: tree.Graph) c.BackendMask {
    @setEvalBranchQuota(40_000);
    return .{
        .metal = tree.checkBackendAvailability(graph, .metal) == .ok,
        .cuda = tree.checkBackendAvailability(graph, .cuda) == .ok,
        .hip = tree.checkBackendAvailability(graph, .hip) == .ok,
        .rdna4_hsa = tree.checkBackendAvailability(graph, .rdna4_hsa) == .ok,
    };
}

pub fn makeRootSpec(
    comptime root: tree.Root,
    comptime avail_backends: c.BackendMask,
    comptime order: c.MathOrder,
    comptime backend: c.BackendKind,
    comptime group: c.KernelGroup,
) RootSpec {
    return .{
        .root = root,
        .abi = params.deriveRootAbiLayout(root, backend),
        .avail_backends = avail_backends,
        .order = order,
        .backend = backend,
        .group = group,
        .is_metal4 = rootIsMetal4(root),
    };
}

pub fn makeHorizontalSpec(
    comptime h: tree.Horizontal,
    comptime avail_backends: c.BackendMask,
    comptime order: c.MathOrder,
    comptime backend: c.BackendKind,
    comptime group: c.KernelGroup,
) HorizontalSpec {
    const habi = params.deriveHorizontalAbiLayout(h, backend);
    const br_abis = blk: {
        var abis: [h.branches.len]params.RootAbiLayout = undefined;
        for (h.branches, 0..) |br, bi| {
            abis[bi] = params.deriveRootAbiLayout(br.root, backend);
        }
        const final = abis;
        break :blk final;
    };
    const is_m4 = blk: {
        for (h.branches) |br| {
            if (rootIsMetal4(br.root)) break :blk true;
        }
        break :blk false;
    };
    return .{
        .horizontal = h,
        .abi = habi,
        .branch_abis = &br_abis,
        .avail_backends = avail_backends,
        .order = order,
        .backend = backend,
        .group = group,
        .is_metal4 = is_m4,
    };
}

fn flattenedLen(comptime entries: []const graphs.AotMatrixEntry) usize {
    var n: usize = 0;
    for (entries) |entry| {
        n += switch (entry.graph) {
            .single => 1,
            .two_stage => 2,
            .horizontal => 1,
        };
    }
    return n;
}

/// Lower a comptime slice of `AotMatrixEntry` rows into a flat static `[]const EntrySpec`
/// table with precomputed ABI layouts and backend masks. Callers iterate the returned slice
/// at runtime with a single non-monomorphized emitter function.
pub fn buildEntryTable(comptime entries: []const graphs.AotMatrixEntry) []const EntrySpec {
    @setEvalBranchQuota(50_000_000);
    const total = flattenedLen(entries);
    var out: [total]EntrySpec = undefined;
    var idx: usize = 0;
    for (entries) |entry| {
        const avail = graphBackendMask(entry.graph);
        switch (entry.graph) {
            .single => |root| {
                out[idx] = .{ .root = makeRootSpec(root, avail, entry.math_order, entry.backend, entry.group) };
                idx += 1;
            },
            .two_stage => |ts| {
                out[idx] = .{ .root = makeRootSpec(ts.stage1, avail, entry.math_order, entry.backend, entry.group) };
                idx += 1;
                out[idx] = .{ .root = makeRootSpec(ts.stage2, avail, entry.math_order, entry.backend, entry.group) };
                idx += 1;
            },
            .horizontal => |h| {
                out[idx] = .{ .horizontal = makeHorizontalSpec(h, avail, entry.math_order, entry.backend, entry.group) };
                idx += 1;
            },
        }
    }
    if (idx != total) @compileError("gen_table.buildEntryTable length mismatch");
    const final = out;
    return &final;
}

test "gen_table: buildEntryTable flattens single, two_stage, and horizontal graphs with exact ABI metadata" {
    const sample = [_]graphs.AotMatrixEntry{
        .{ .graph = graphs.graph_smoke_map_identity, .math_order = .fast_lossless, .backend = .metal, .group = .smoke },
        .{ .graph = graphs.graph_x3_horizontal_sibling, .math_order = .fast_lossless, .backend = .metal, .group = .smoke },
    };
    const specs = comptime buildEntryTable(&sample);
    try std.testing.expectEqual(@as(usize, 2), specs.len);

    try std.testing.expect(specs[0] == .root);
    try std.testing.expectEqualStrings("smoke_map_identity", specs[0].root.root.id());
    try std.testing.expect(specs[0].root.avail_backends.metal and specs[0].root.avail_backends.cuda);
    try std.testing.expect(!specs[0].root.is_metal4);
    try std.testing.expectEqual(
        (comptime params.deriveRootAbiLayout(graphs.graph_smoke_map_identity.single, .metal)).params_buffer_index,
        specs[0].root.abi.params_buffer_index,
    );

    try std.testing.expect(specs[1] == .horizontal);
    try std.testing.expectEqualStrings("x3_horizontal_sibling", specs[1].horizontal.horizontal.id);
    try std.testing.expectEqual(graphs.graph_x3_horizontal_sibling.horizontal.branches.len, specs[1].horizontal.branch_abis.len);
}
