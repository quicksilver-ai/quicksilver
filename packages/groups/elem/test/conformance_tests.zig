// SPDX-License-Identifier: Apache-2.0
//! Headless conformance tests for `quickgroup-elem`:
//! - Every declared KGDAG entry exists uniquely in `metal_units` (Metal 3.2, `.mlx_safe` + `.mlx_stock`).
//! - Runtime host param structs and buffer slot layouts match KGDAG `deriveRootAbiLayout` / `HostParamsType`.
//! - `ElemGatherMmCore` fails closed on unconsumed `act_prepass`, `k_fold`, and store-chain slots.

const std = @import("std");
const qs = @import("quicksilver");
const catalog = @import("quickgroup_catalog");
const kg_elem = @import("quickgroup_elem");
const fusion = @import("quickgroup_fusion");
const elem_graphs = @import("elem_graphs");

fn expectParamsMatch(comptime HostT: type, comptime GenT: type) !void {
    try std.testing.expectEqual(@sizeOf(GenT), @sizeOf(HostT));
    try std.testing.expectEqual(@alignOf(GenT), @alignOf(HostT));
    const hs = @typeInfo(HostT).@"struct";
    const gs = @typeInfo(GenT).@"struct";
    try std.testing.expectEqual(gs.layout, hs.layout);
    try std.testing.expectEqual(gs.field_names.len, hs.field_names.len);
    inline for (hs.field_names, gs.field_names, hs.field_types, gs.field_types) |hn, gn, ht, gt| {
        try std.testing.expectEqualStrings(gn, hn);
        try std.testing.expectEqual(gt, ht);
    }
}

test "quickgroup-elem: KGDAG entries, AOT modes, ABI layout, and legacy retirement" {
    try std.testing.expect(!@hasDecl(kg_elem, "INDEX_SORT_QUANT_MSL"));
    try std.testing.expect(std.mem.indexOf(u8, kg_elem.PACKAGE_MANIFEST, "name: quickgroup-elem") != null);
    try std.testing.expect(std.mem.indexOf(u8, kg_elem.PACKAGE_MANIFEST, "test: zig build quickgroup-elem-test") != null);
    try std.testing.expectEqual(@as(usize, 2), kg_elem.GATHER_MM_ENTRIES.len);

    var sig_buf: [160]u8 = undefined;
    for (kg_elem.GATHER_MM_ENTRIES, 0..) |entry, i| {
        for (kg_elem.GATHER_MM_ENTRIES[i + 1 ..]) |other| {
            try std.testing.expect(!std.mem.eql(u8, entry, other));
        }
        try std.testing.expect(kg_elem.isEntry(entry));
        const fu = catalog.metal_units.findFusion(entry) orelse return error.MissingGeneratedFusionUnit;
        try std.testing.expect(fu.is_generated);
        try std.testing.expectEqual(catalog.metal_units.MetalStd.metal3_2, fu.metal_std);
        try std.testing.expectEqual(@as(usize, 2), fu.modes.len);
        try std.testing.expectEqual(qs.MathMode.mlx_safe, fu.modes[0]);
        try std.testing.expectEqual(qs.MathMode.mlx_stock, fu.modes[1]);
        const sig = try std.fmt.bufPrint(&sig_buf, "QS_KERNEL {s}(", .{entry});
        try std.testing.expect(std.mem.indexOf(u8, fu.source, sig) != null);
        const eu = catalog.metal_units.elemUnitFor(entry) orelse return error.MissingElemUnitForEntry;
        try std.testing.expectEqualStrings(fu.source, eu.source);
    }
    try std.testing.expect(!kg_elem.isEntry("qs_nonexistent_elem_kernel"));
    try std.testing.expect(catalog.metal_units.elemUnitFor("qs_nonexistent_elem_kernel") == null);

    // Pin build-generated KGDAG Params structs and buffer slot counts to the graph ABIs.
    try expectParamsMatch(catalog.metal_units.ElemGatherMmParams, elem_graphs.ElemGatherMmParams);
    try expectParamsMatch(catalog.metal_units.ElemGatherQmmAffineParams, elem_graphs.ElemGatherQmmAffineParams);

    const mm_abi = comptime fusion.params.deriveRootAbiLayout(elem_graphs.graph_elem_gather_mm_bf16.single, .metal);
    try std.testing.expectEqual(@as(usize, 5), mm_abi.buffers.len);
    try std.testing.expectEqualStrings("lhs_idx", mm_abi.buffers[0].name);
    try std.testing.expectEqualStrings("rhs_idx", mm_abi.buffers[1].name);
    try std.testing.expectEqualStrings("x_in", mm_abi.buffers[2].name);
    try std.testing.expectEqualStrings("w_in", mm_abi.buffers[3].name);
    try std.testing.expectEqualStrings("y_out", mm_abi.buffers[4].name);
    try std.testing.expectEqual(@as(u8, 5), mm_abi.params_buffer_index);

    const qmm_abi = comptime fusion.params.deriveRootAbiLayout(elem_graphs.graph_elem_gather_qmm_affine_bf16.single, .metal);
    try std.testing.expectEqual(@as(usize, 7), qmm_abi.buffers.len);
    try std.testing.expectEqualStrings("lhs_idx", qmm_abi.buffers[0].name);
    try std.testing.expectEqualStrings("rhs_idx", qmm_abi.buffers[1].name);
    try std.testing.expectEqualStrings("x_in", qmm_abi.buffers[2].name);
    try std.testing.expectEqualStrings("w_q", qmm_abi.buffers[3].name);
    try std.testing.expectEqualStrings("w_scales", qmm_abi.buffers[4].name);
    try std.testing.expectEqualStrings("w_biases", qmm_abi.buffers[5].name);
    try std.testing.expectEqualStrings("y_out", qmm_abi.buffers[6].name);
    try std.testing.expectEqual(@as(u8, 7), qmm_abi.params_buffer_index);
}

test "quickgroup-elem: ElemGatherMmCore fails closed on unconsumed k_fold, act_prepass, and store chains" {
    const c = fusion.contract;
    const tree = fusion.tree;
    const base_g = elem_graphs.graph_elem_gather_mm_bf16.single.gemv;
    const vt_f32: c.ValueType = .{ .dtype = .float32 };
    const noop_ref = base_g.cpu_ref;
    const metal_only: c.BackendImpls = .{
        .metal = .{ .entry_symbol = "noop", .source_file = "elem/elem_gather_mm_core.qkh.hpp" },
        .cuda = null,
        .hip = null,
        .rdna4_hsa = null,
    };

    const k_fold_node: tree.KernelNode = tree.KernelNode.init("neg_elem_k_fold", .{
        .role = .k_fold,
        .in_arity = 1,
        .out_arity = 1,
        .granularity = .block_1d,
        .supported_tiles = base_g.contract.supported_tiles,
        .type_pairs = &.{.{ .in = vt_f32, .out = vt_f32 }},
        .width_ratio = .{ .in_width = 1, .out_width = 1 },
        .output_transform = .none,
        .operands = &.{},
        .needs_context = c.ContextMask.empty,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = 8,
        .cpp_symbol = "NegElemKFoldHook",
        .cpp_header = "elem/elem_gather_mm_core.qkh.hpp",
    }, noop_ref, metal_only, null, null);

    var g_kf = base_g;
    g_kf.slots.k_fold = &k_fold_node;
    switch (tree.validateGraph(.{ .single = .{ .gemv = g_kf } }, .fast_lossless, .metal)) {
        .ok => return error.ExpectedFailure,
        .err => |e| try std.testing.expectEqual(tree.RuleId.rule1_role_and_arity, e.rule),
    }

    const prepass_node: tree.KernelNode = tree.KernelNode.init("neg_elem_act_prepass", .{
        .role = .prepass_reduce,
        .in_arity = 1,
        .out_arity = 1,
        .granularity = .row_segment,
        .supported_tiles = base_g.contract.supported_tiles,
        .type_pairs = &.{.{ .in = vt_f32, .out = vt_f32 }},
        .width_ratio = .{ .in_width = 1, .out_width = 1 },
        .output_transform = .none,
        .operands = &.{},
        .needs_context = c.ContextMask.empty,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = 8,
        .cpp_symbol = "NegElemPrepassHook",
        .cpp_header = "elem/elem_gather_mm_core.qkh.hpp",
    }, noop_ref, metal_only, null, null);

    var g_pre = base_g;
    g_pre.slots.act_prepass = &prepass_node;
    switch (tree.validateGraph(.{ .single = .{ .gemv = g_pre } }, .fast_lossless, .metal)) {
        .ok => return error.ExpectedFailure,
        .err => |e| try std.testing.expectEqual(tree.RuleId.rule1_role_and_arity, e.rule),
    }

    const pro_node: tree.KernelNode = tree.KernelNode.init("neg_elem_store_pro", .{
        .role = .hook_prologue,
        .in_arity = 1,
        .out_arity = 1,
        .granularity = .tile_2d,
        .supported_tiles = base_g.contract.supported_tiles,
        .type_pairs = &.{.{ .in = vt_f32, .out = vt_f32 }},
        .width_ratio = .{ .in_width = 1, .out_width = 1 },
        .output_transform = .none,
        .operands = &.{},
        .needs_context = c.ContextMask.empty,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = 8,
        .cpp_symbol = "NegElemStoreProHook",
        .cpp_header = "elem/elem_gather_mm_core.qkh.hpp",
    }, noop_ref, metal_only, null, null);

    var store_with_pro = base_g.slots.store.*;
    store_with_pro.prologue = &pro_node;
    var g_pro = base_g;
    g_pro.slots.store = &store_with_pro;
    switch (tree.validateGraph(.{ .single = .{ .gemv = g_pro } }, .fast_lossless, .metal)) {
        .ok => return error.ExpectedFailure,
        .err => |e| try std.testing.expectEqual(tree.RuleId.rule1_role_and_arity, e.rule),
    }
}
