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
    modes: ?[]const c.MathMode = null,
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
    modes: ?[]const c.MathMode = null,
    is_metal4: bool,
};

pub const EntrySpec = union(enum) {
    root: RootSpec,
    horizontal: HorizontalSpec,
};

/// Per-graph matrix metadata standing beside a `pub const graph_<name>: tree.Graph` declaration
/// as `pub const meta_<name>: gen_table.GraphMeta`. Any field left `null` inherits the group's
/// `GroupDefaults`. Orphan `meta_*` declarations without a matching `graph_*` fail at comptime.
pub const GraphMeta = struct {
    math_order: ?c.MathOrder = null,
    aot_backends: ?[]const c.BackendKind = null,
    emit_device: ?bool = null,
    device_backend: ?c.BackendKind = null,
    group: ?c.KernelGroup = null,
    modes: ?[]const c.MathMode = null,
};

/// Default matrix properties for a group's `graphs.zig` module when collecting all `graph_*`
/// declarations automatically via `collectAotMatrix` / `collectDeviceGraphs`.
pub const GroupDefaults = struct {
    math_order: c.MathOrder = .fast_lossless,
    aot_backends: []const c.BackendKind = &.{.metal},
    emit_device: bool = true,
    device_backend: c.BackendKind = .metal,
    group: c.KernelGroup,
    modes: ?[]const c.MathMode = null,
};

fn isCollectedMatrixDecl(comptime name: []const u8) bool {
    return std.mem.eql(u8, name, "PHASE1_AOT_MATRIX") or
        std.mem.eql(u8, name, "DEVICE_SMOKE_GRAPHS") or
        std.mem.eql(u8, name, "PHASE1_AOT_MATRIX_HEAD") or
        std.mem.eql(u8, name, "PHASE1_AOT_MATRIX_TAIL") or
        std.mem.eql(u8, name, "DEVICE_SMOKE_GRAPHS_HEAD") or
        std.mem.eql(u8, name, "DEVICE_SMOKE_GRAPHS_TAIL") or
        std.mem.eql(u8, name, "MATRIX");
}

fn moduleHasDecl(comptime Module: type, comptime name: []const u8) bool {
    return @hasDecl(Module, name);
}

fn moduleGraph(comptime Module: type, comptime name: []const u8) ?tree.Graph {
    const val = @field(Module, name);
    return if (@TypeOf(val) == tree.Graph) val else null;
}

fn moduleMeta(comptime Module: type, comptime name: []const u8) ?GraphMeta {
    if (!@hasDecl(Module, name)) return null;
    const val = @field(Module, name);
    if (@TypeOf(val) != GraphMeta) {
        @compileError("gen_table: '" ++ name ++ "' must have type gen_table.GraphMeta");
    }
    return val;
}

fn validateModuleDecls(comptime Module: type) void {
    const decl_names = @typeInfo(Module).@"struct".decl_names;
    for (decl_names) |decl_name| {
        if (isCollectedMatrixDecl(decl_name)) continue;
        if (std.mem.startsWith(u8, decl_name, "meta_")) {
            const graph_name = "graph_" ++ decl_name["meta_".len..];
            if (!moduleHasDecl(Module, graph_name)) {
                @compileError("gen_table: orphan metadata '" ++ decl_name ++ "' has no matching '" ++ graph_name ++ "'");
            }
            _ = moduleMeta(Module, decl_name);
            continue;
        }
        if (moduleGraph(Module, decl_name) != null and !std.mem.startsWith(u8, decl_name, "graph_")) {
            @compileError("gen_table: public tree.Graph declaration '" ++ decl_name ++ "' must start with 'graph_' so it is auto-collected");
        }
    }
}

fn metaForGraph(comptime Module: type, comptime decl_name: []const u8) GraphMeta {
    return moduleMeta(Module, "meta_" ++ decl_name["graph_".len..]) orelse .{};
}

pub fn aotMatrixLen(comptime Module: type, comptime defaults: GroupDefaults) usize {
    @setEvalBranchQuota(2_000_000);
    validateModuleDecls(Module);
    var total: usize = 0;
    for (@typeInfo(Module).@"struct".decl_names) |decl_name| {
        if (!std.mem.startsWith(u8, decl_name, "graph_")) continue;
        _ = moduleGraph(Module, decl_name) orelse continue;
        const meta = metaForGraph(Module, decl_name);
        const backends = meta.aot_backends orelse defaults.aot_backends;
        total += backends.len;
    }
    return total;
}

pub fn deviceGraphsLen(comptime Module: type, comptime defaults: GroupDefaults) usize {
    @setEvalBranchQuota(2_000_000);
    validateModuleDecls(Module);
    var total: usize = 0;
    for (@typeInfo(Module).@"struct".decl_names) |decl_name| {
        if (!std.mem.startsWith(u8, decl_name, "graph_")) continue;
        _ = moduleGraph(Module, decl_name) orelse continue;
        const meta = metaForGraph(Module, decl_name);
        const emit_dev = meta.emit_device orelse defaults.emit_device;
        if (emit_dev) total += 1;
    }
    return total;
}

/// Auto-collect every `pub const graph_*: tree.Graph` in `Module` into a `PHASE1_AOT_MATRIX`
/// array in declaration order. Duplicate `(graph_id, backend)` pairs fail compilation.
pub fn collectAotMatrix(
    comptime Module: type,
    comptime defaults: GroupDefaults,
) [aotMatrixLen(Module, defaults)]graphs.AotMatrixEntry {
    @setEvalBranchQuota(20_000_000);
    const total = aotMatrixLen(Module, defaults);
    var out: [total]graphs.AotMatrixEntry = undefined;
    var idx: usize = 0;
    for (@typeInfo(Module).@"struct".decl_names) |decl_name| {
        if (!std.mem.startsWith(u8, decl_name, "graph_")) continue;
        const val = moduleGraph(Module, decl_name) orelse continue;
        const meta = metaForGraph(Module, decl_name);
        const backends = meta.aot_backends orelse defaults.aot_backends;
        const order = meta.math_order orelse defaults.math_order;
        const grp = meta.group orelse defaults.group;
        const modes = meta.modes orelse defaults.modes;
        const rid = graphs.graphRootId(val);
        for (backends) |be| {
            for (out[0..idx]) |prev| {
                if (prev.backend == be and std.mem.eql(u8, graphs.graphRootId(prev.graph), rid)) {
                    @compileError("gen_table.collectAotMatrix: duplicate graph/backend entry '" ++ rid ++ "'");
                }
            }
            out[idx] = .{
                .graph = val,
                .math_order = order,
                .backend = be,
                .group = grp,
                .modes = modes,
            };
            idx += 1;
        }
    }
    if (idx != total) @compileError("gen_table.collectAotMatrix length mismatch");
    return out;
}

/// Auto-collect every device-emitted `pub const graph_*: tree.Graph` in `Module` into a
/// `DEVICE_SMOKE_GRAPHS` array in declaration order. Duplicate graph IDs fail compilation.
pub fn collectDeviceGraphs(
    comptime Module: type,
    comptime defaults: GroupDefaults,
) [deviceGraphsLen(Module, defaults)]graphs.AotMatrixEntry {
    @setEvalBranchQuota(20_000_000);
    const total = deviceGraphsLen(Module, defaults);
    var out: [total]graphs.AotMatrixEntry = undefined;
    var idx: usize = 0;
    for (@typeInfo(Module).@"struct".decl_names) |decl_name| {
        if (!std.mem.startsWith(u8, decl_name, "graph_")) continue;
        const val = moduleGraph(Module, decl_name) orelse continue;
        const meta = metaForGraph(Module, decl_name);
        const emit_dev = meta.emit_device orelse defaults.emit_device;
        if (!emit_dev) continue;
        const be = meta.device_backend orelse defaults.device_backend;
        const order = meta.math_order orelse defaults.math_order;
        const grp = meta.group orelse defaults.group;
        const modes = meta.modes orelse defaults.modes;
        const rid = graphs.graphRootId(val);
        for (out[0..idx]) |prev| {
            if (std.mem.eql(u8, graphs.graphRootId(prev.graph), rid)) {
                @compileError("gen_table.collectDeviceGraphs: duplicate graph entry '" ++ rid ++ "'");
            }
        }
        out[idx] = .{
            .graph = val,
            .math_order = order,
            .backend = be,
            .group = grp,
            .modes = modes,
        };
        idx += 1;
    }
    if (idx != total) @compileError("gen_table.collectDeviceGraphs length mismatch");
    return out;
}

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
    comptime modes: ?[]const c.MathMode,
) RootSpec {
    return .{
        .root = root,
        .abi = params.deriveRootAbiLayout(root, backend),
        .avail_backends = avail_backends,
        .order = order,
        .backend = backend,
        .group = group,
        .modes = modes,
        .is_metal4 = rootIsMetal4(root),
    };
}

pub fn makeHorizontalSpec(
    comptime h: tree.Horizontal,
    comptime avail_backends: c.BackendMask,
    comptime order: c.MathOrder,
    comptime backend: c.BackendKind,
    comptime group: c.KernelGroup,
    comptime modes: ?[]const c.MathMode,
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
        .modes = modes,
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
                out[idx] = .{ .root = makeRootSpec(root, avail, entry.math_order, entry.backend, entry.group, entry.modes) };
                idx += 1;
            },
            .two_stage => |ts| {
                out[idx] = .{ .root = makeRootSpec(ts.stage1, avail, entry.math_order, entry.backend, entry.group, entry.modes) };
                idx += 1;
                out[idx] = .{ .root = makeRootSpec(ts.stage2, avail, entry.math_order, entry.backend, entry.group, entry.modes) };
                idx += 1;
            },
            .horizontal => |h| {
                out[idx] = .{ .horizontal = makeHorizontalSpec(h, avail, entry.math_order, entry.backend, entry.group, entry.modes) };
                idx += 1;
            },
        }
    }
    if (idx != total) @compileError("gen_table.buildEntryTable length mismatch");
    const final = out;
    return &final;
}

test "gen_table: buildEntryTable flattens single, two_stage, and horizontal graphs with exact ABI metadata and row order" {
    const sample = [_]graphs.AotMatrixEntry{
        .{ .graph = graphs.graph_smoke_map_identity, .math_order = .fast_lossless, .backend = .metal, .group = .smoke, .modes = null },
        .{ .graph = graphs.graph_x3_horizontal_sibling, .math_order = .fast_lossless, .backend = .metal, .group = .smoke, .modes = null },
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

test "gen_table: collectAotMatrix and collectDeviceGraphs auto-collect decls with per-graph metadata in order" {
    const SampleMod = struct {
        pub const graph_first: tree.Graph = graphs.graph_smoke_map_identity;
        pub const meta_first: GraphMeta = .{
            .aot_backends = &.{ .metal, .cuda },
            .group = .smoke,
        };
        pub const graph_host_only: tree.Graph = graphs.graph_down_proj_hint8_residual;
        pub const meta_host_only: GraphMeta = .{
            .emit_device = false,
            .modes = &.{.precise},
        };
        pub const graph_third: tree.Graph = graphs.graph_smoke_map_scaled;
    };
    const defaults: GroupDefaults = .{ .group = .qwen4 };
    const aot = comptime collectAotMatrix(SampleMod, defaults);
    const dev = comptime collectDeviceGraphs(SampleMod, defaults);

    try std.testing.expectEqual(@as(usize, 4), aot.len);
    try std.testing.expectEqualStrings("smoke_map_identity", graphs.graphRootId(aot[0].graph));
    try std.testing.expectEqual(c.BackendKind.metal, aot[0].backend);
    try std.testing.expectEqual(c.KernelGroup.smoke, aot[0].group);
    try std.testing.expectEqualStrings("smoke_map_identity", graphs.graphRootId(aot[1].graph));
    try std.testing.expectEqual(c.BackendKind.cuda, aot[1].backend);
    try std.testing.expectEqualStrings("down_proj_hint8_residual", graphs.graphRootId(aot[2].graph));
    try std.testing.expect(aot[2].modes != null and aot[2].modes.?.len == 1 and aot[2].modes.?[0] == .precise);
    try std.testing.expectEqualStrings("smoke_map_scaled", graphs.graphRootId(aot[3].graph));
    try std.testing.expectEqual(c.KernelGroup.qwen4, aot[3].group);

    try std.testing.expectEqual(@as(usize, 2), dev.len);
    try std.testing.expectEqualStrings("smoke_map_identity", graphs.graphRootId(dev[0].graph));
    try std.testing.expectEqualStrings("smoke_map_scaled", graphs.graphRootId(dev[1].graph));
}
