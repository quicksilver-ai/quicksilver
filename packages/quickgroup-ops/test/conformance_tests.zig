// SPDX-License-Identifier: Apache-2.0
//! Headless conformance tests for `quickgroup-ops`:
//! - Every declared entry exists in its single-owner `.qk.hpp` unit with zero duplicates.
//! - Legacy `src/metal/qs_ops.metal` has been retired (`OPS_MSL` removed from `ops_host.ops`).
//! - `backends.tsv` declares each standalone unit's Metal-only math mode (`.mlx_safe` for `qs_ops_matmul_mlx` and `qs_ops_sdpa`; `.precise` for `copy` and `layout`); `ops_matmul` and `ops_norm_reduce` are KGDAG-generated.

const std = @import("std");
const qs = @import("quicksilver");
const catalog = @import("quickgroup_catalog");
const kg_ops = @import("quickgroup_ops");
const fusion = @import("quickgroup_fusion");
const ops_graphs = @import("ops_graphs");
const ops_host = @import("quickgroup_ops_host");

test {
    _ = @import("host_tests.zig");
    _ = @import("op_contract_tests.zig");
}

fn hasKernelDef(msl: []const u8, entry: []const u8, buf: []u8) !bool {
    const sig = try std.fmt.bufPrint(buf, "kernel void {s}(", .{entry});
    if (std.mem.indexOf(u8, msl, sig) != null) return true;
    const fus_sig = try std.fmt.bufPrint(buf, "QS_KERNEL {s}(", .{entry});
    if (std.mem.indexOf(u8, msl, fus_sig) != null) return true;
    const inst = try std.fmt.bufPrint(buf, "QS_OPS_INSTANTIATE(\"{s}\",", .{entry});
    return std.mem.indexOf(u8, msl, inst) != null;
}

test "quickgroup-ops: all declared unit entries are unique, present in unit MSL, and legacy OPS_MSL is retired" {
    try std.testing.expect(!@hasDecl(ops_host.ops, "OPS_MSL"));
    try std.testing.expect(!@hasDecl(kg_ops, "MATMUL_MSL"));
    try std.testing.expect(!@hasDecl(kg_ops, "NORM_REDUCE_MSL"));
    try std.testing.expect(std.mem.indexOf(u8, kg_ops.PACKAGE_MANIFEST, "name: quickgroup-ops") != null);
    try std.testing.expect(std.mem.indexOf(u8, kg_ops.BACKENDS_MANIFEST, "kernels/qs_ops_copy.qk.hpp\tmetal\tprecise") != null);
    try std.testing.expect(std.mem.indexOf(u8, kg_ops.BACKENDS_MANIFEST, "kernels/qs_ops_layout.qk.hpp\tmetal\tprecise") != null);
    try std.testing.expect(std.mem.indexOf(u8, kg_ops.BACKENDS_MANIFEST, "kernels/qs_ops_norm_reduce.qk.hpp") == null);
    try std.testing.expect(std.mem.indexOf(u8, kg_ops.BACKENDS_MANIFEST, "kernels/qs_ops_matmul_mlx.qk.hpp\tmetal\tmlx_safe") != null);
    try std.testing.expect(std.mem.indexOf(u8, kg_ops.BACKENDS_MANIFEST, "kernels/qs_ops_matmul.qk.hpp") == null);
    try std.testing.expect(std.mem.indexOf(u8, kg_ops.BACKENDS_MANIFEST, "kernels/qs_ops_sdpa.qk.hpp\tmetal\tmlx_safe") != null);

    const Unit = struct {
        msl: []const u8,
        entries: []const [:0]const u8,
    };
    const units = [_]Unit{
        .{ .msl = kg_ops.COPY_MSL, .entries = &kg_ops.COPY_ENTRIES },
        .{ .msl = kg_ops.LAYOUT_MSL, .entries = &kg_ops.LAYOUT_ENTRIES },
        .{ .msl = kg_ops.MATMUL_MLX_MSL, .entries = &kg_ops.MATMUL_MLX_ENTRIES },
        .{ .msl = kg_ops.SDPA_MSL, .entries = &kg_ops.SDPA_ENTRIES },
    };

    var seen = std.StringHashMap(void).init(std.testing.allocator);
    defer seen.deinit();
    var expected_total: usize = 0;
    var buf: [160]u8 = undefined;
    for (units) |u| {
        expected_total += u.entries.len;
        for (u.entries) |entry| {
            const gop = try seen.getOrPut(entry);
            try std.testing.expect(!gop.found_existing);
            try std.testing.expect(try hasKernelDef(u.msl, entry, &buf));
        }
    }
    // KGDAG-generated ops matmul entries are precompiled in metal_units in both precise & mlx_stock.
    expected_total += kg_ops.MATMUL_ENTRIES.len;
    for (kg_ops.MATMUL_ENTRIES) |entry| {
        const gop = try seen.getOrPut(entry);
        try std.testing.expect(!gop.found_existing);
        const fu = catalog.metal_units.findFusion(entry) orelse return error.MissingGeneratedFusionUnit;
        try std.testing.expect(fu.is_generated);
        try std.testing.expectEqual(catalog.metal_units.MetalStd.metal3_2, fu.metal_std);
        try std.testing.expectEqual(@as(usize, 2), fu.modes.len);
        try std.testing.expectEqual(qs.MathMode.precise, fu.modes[0]);
        try std.testing.expectEqual(qs.MathMode.mlx_stock, fu.modes[1]);
        try std.testing.expect(try hasKernelDef(fu.source, entry, &buf));
    }
    // KGDAG-generated ops norm/rope/reduce/softmax entries are precompiled in metal_units in both mlx_safe & mlx_stock.
    expected_total += kg_ops.NORM_REDUCE_ENTRIES.len;
    for (kg_ops.NORM_REDUCE_ENTRIES) |entry| {
        const gop = try seen.getOrPut(entry);
        try std.testing.expect(!gop.found_existing);
        const fu = catalog.metal_units.findFusion(entry) orelse return error.MissingGeneratedFusionUnit;
        try std.testing.expect(fu.is_generated);
        try std.testing.expectEqual(catalog.metal_units.MetalStd.metal3_2, fu.metal_std);
        try std.testing.expectEqual(@as(usize, 2), fu.modes.len);
        try std.testing.expectEqual(qs.MathMode.mlx_safe, fu.modes[0]);
        try std.testing.expectEqual(qs.MathMode.mlx_stock, fu.modes[1]);
        try std.testing.expect(try hasKernelDef(fu.source, entry, &buf));
    }
    try std.testing.expect(expected_total > 0);
    try std.testing.expectEqual(expected_total, seen.count());

    // Pin runtime OpsMatmulParams and ops_norm_reduce HostParams layouts and buffer slot indices to KGDAG ABIs.
    try std.testing.expectEqual(@sizeOf(ops_graphs.OpsMatmulParams), @sizeOf(ops_host.ops.OpsMatmulParams));
    try std.testing.expectEqual(@alignOf(ops_graphs.OpsMatmulParams), @alignOf(ops_host.ops.OpsMatmulParams));
    try std.testing.expectEqual(@sizeOf(ops_graphs.OpsRmsNormParams), @sizeOf(ops_host.ops.OpsRmsNormParams));
    try std.testing.expectEqual(@sizeOf(ops_graphs.OpsRopeStaticParams), @sizeOf(ops_host.ops.OpsRopeStaticParams));
    try std.testing.expectEqual(@sizeOf(ops_graphs.OpsRopeDynamicParams), @sizeOf(ops_host.ops.OpsRopeDynamicParams));
    try std.testing.expectEqual(@sizeOf(ops_graphs.OpsReduceParams), @sizeOf(ops_host.ops.OpsReduceParams));
    const nt_abi = comptime fusion.params.deriveRootAbiLayout(ops_graphs.graph_ops_bf16_gemm_nt.single, .metal);
    try std.testing.expectEqual(@as(usize, 3), nt_abi.buffers.len);
    try std.testing.expectEqual(@as(u8, 3), nt_abi.params_buffer_index);
    const q4_abi = comptime fusion.params.deriveRootAbiLayout(ops_graphs.graph_ops_q4_g64_gemm_bf16.single, .metal);
    try std.testing.expectEqual(@as(usize, 5), q4_abi.buffers.len);
    try std.testing.expectEqual(@as(u8, 5), q4_abi.params_buffer_index);
    const rms_abi = comptime fusion.params.deriveRootAbiLayout(ops_graphs.graph_ops_rms_norm_bf16.single, .metal);
    try std.testing.expectEqual(@as(usize, 3), rms_abi.buffers.len);
    try std.testing.expectEqualStrings("x_in", rms_abi.buffers[0].name);
    try std.testing.expectEqualStrings("w_in", rms_abi.buffers[1].name);
    try std.testing.expectEqualStrings("y_out", rms_abi.buffers[2].name);
    try std.testing.expectEqual(@as(u8, 3), rms_abi.params_buffer_index);
    const rope_s_abi = comptime fusion.params.deriveRootAbiLayout(ops_graphs.graph_ops_rope_bf16.single, .metal);
    try std.testing.expectEqual(@as(usize, 2), rope_s_abi.buffers.len);
    try std.testing.expectEqualStrings("x_in", rope_s_abi.buffers[0].name);
    try std.testing.expectEqualStrings("y_out", rope_s_abi.buffers[1].name);
    try std.testing.expectEqual(@as(u8, 2), rope_s_abi.params_buffer_index);
    const rope_d_abi = comptime fusion.params.deriveRootAbiLayout(ops_graphs.graph_ops_rope_dynamic_bf16.single, .metal);
    try std.testing.expectEqual(@as(usize, 3), rope_d_abi.buffers.len);
    try std.testing.expectEqualStrings("offsets", rope_d_abi.buffers[0].name);
    try std.testing.expectEqualStrings("x_in", rope_d_abi.buffers[1].name);
    try std.testing.expectEqualStrings("y_out", rope_d_abi.buffers[2].name);
    try std.testing.expectEqual(@as(u8, 3), rope_d_abi.params_buffer_index);
    const red_abi = comptime fusion.params.deriveRootAbiLayout(ops_graphs.graph_ops_reduce_axis_small_bf16.single, .metal);
    try std.testing.expectEqual(@as(usize, 2), red_abi.buffers.len);
    try std.testing.expectEqualStrings("x_in", red_abi.buffers[0].name);
    try std.testing.expectEqualStrings("y_out", red_abi.buffers[1].name);
    try std.testing.expectEqual(@as(u8, 2), red_abi.params_buffer_index);
}

test "quickgroup-ops: qs_ops_abi.h matches Zig leaf byte-for-byte with zero hand structs (#519 D1)" {
    try std.testing.expectEqualStrings(kg_ops.ops_abi.PORTABLE_HEADER, kg_ops.ABI_HEADER_FILE);
    try std.testing.expect(!@hasDecl(kg_ops.ops_abi, "QsRopeParams"));
    try std.testing.expect(!@hasDecl(kg_ops.ops_abi, "QsReduceParams"));
    try std.testing.expect(!@hasDecl(ops_host.ops, "QsRopeParams"));
    try std.testing.expect(!@hasDecl(ops_host.ops, "QsReduceParams"));
    // Pin #519 single-owner QS_OPS_TG_WIDTH & QS_REDUCE_OP_* in generated ops_norm_reduce units.
    for (kg_ops.NORM_REDUCE_ENTRIES) |entry| {
        const fu = catalog.metal_units.findFusion(entry) orelse return error.MissingGeneratedFusionUnit;
        try std.testing.expect(std.mem.indexOf(u8, fu.source, kg_ops.ops_abi.OPS_CONSTS_HEADER) != null);
        try std.testing.expect(std.mem.indexOf(u8, fu.source, "OpsNormReduceConst") == null);
    }
    try std.testing.expect(std.mem.indexOf(u8, kg_ops.COPY_SOURCE, "struct QsEmbedParams") == null);
    try std.testing.expect(std.mem.indexOf(u8, kg_ops.LAYOUT_SOURCE, "struct QsBcastElemParams") == null);
    try std.testing.expect(std.mem.indexOf(u8, kg_ops.MATMUL_MLX_SOURCE, "struct QsGemmParams") == null);
    try std.testing.expect(std.mem.indexOf(u8, kg_ops.SDPA_SOURCE, "struct QsSdpaParams") == null);
    try std.testing.expect(ops_host.ops.QsGemmParams == kg_ops.ops_abi.QsGemmParams);
    try std.testing.expect(ops_host.ops.ReduceOp == kg_ops.ops_abi.ReduceOp);
    try std.testing.expect(ops_host.ops.ElemOp == kg_ops.ops_abi.ElemOp);
}

test "quickgroup-ops: ops_matmul cores fail closed on unconsumed k_fold, index, act_prepass, and store chains" {
    const c = fusion.contract;
    const tree = fusion.tree;
    const base_g = ops_graphs.graph_ops_bf16_gemm_nt.single.gemv;
    const vt_f32: c.ValueType = .{ .dtype = .float32 };
    const vt_u32: c.ValueType = .{ .dtype = .uint32 };
    const vt_i32: c.ValueType = .{ .dtype = .int32 };
    const noop_ref = base_g.cpu_ref;
    const metal_only: c.BackendImpls = .{
        .metal = .{ .entry_symbol = "noop", .source_file = "ops/ops_matmul_core.qkh.hpp" },
        .cuda = null,
        .hip = null,
        .rdna4_hsa = null,
    };

    const k_fold_node: tree.KernelNode = tree.KernelNode.init("neg_k_fold", .{
        .role = .k_fold,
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
        .block_k = 1,
        .cpp_symbol = "NegKFoldHook",
        .cpp_header = "ops/ops_matmul_core.qkh.hpp",
    }, noop_ref, metal_only, null, null);

    var g_kf = base_g;
    g_kf.slots.k_fold = &k_fold_node;
    switch (tree.validateGraph(.{ .single = .{ .gemv = g_kf } }, .fast_lossless, .metal)) {
        .ok => return error.ExpectedFailure,
        .err => |e| {
            try std.testing.expectEqual(tree.RuleId.rule1_role_and_arity, e.rule);
            try std.testing.expect(std.mem.indexOf(u8, e.reason, "core does not consume k_fold") != null);
        },
    }

    const act_pre_node: tree.KernelNode = tree.KernelNode.init("neg_act_prepass", .{
        .role = .hook_prologue,
        .in_arity = 1,
        .out_arity = 1,
        .granularity = .element,
        .supported_tiles = base_g.contract.supported_tiles,
        .type_pairs = &.{.{ .in = vt_f32, .out = vt_f32 }},
        .width_ratio = .{ .in_width = 1, .out_width = 1 },
        .output_transform = .none,
        .operands = &.{},
        .needs_context = c.ContextMask.empty,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = 1,
        .cpp_symbol = "NegActPrepassHook",
        .cpp_header = "ops/ops_matmul_core.qkh.hpp",
    }, noop_ref, metal_only, null, null);

    var g_ap = base_g;
    g_ap.slots.act_prepass = &act_pre_node;
    switch (tree.validateGraph(.{ .single = .{ .gemv = g_ap } }, .fast_lossless, .metal)) {
        .ok => return error.ExpectedFailure,
        .err => |e| {
            try std.testing.expectEqual(tree.RuleId.rule1_role_and_arity, e.rule);
            try std.testing.expect(std.mem.indexOf(u8, e.reason, "core does not consume act_prepass") != null);
        },
    }

    const idx_node: tree.KernelNode = tree.KernelNode.init("neg_lhs_idx", .{
        .role = .index_map,
        .in_arity = 0,
        .out_arity = 1,
        .granularity = .element,
        .supported_tiles = &.{.{ .m = 1, .n = 64, .k = 16 }},
        .type_pairs = &.{.{ .in = vt_u32, .out = vt_i32 }},
        .width_ratio = .{ .in_width = 1, .out_width = 1 },
        .output_transform = .none,
        .operands = &.{},
        .needs_context = c.ContextMask.empty,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = 1,
        .cpp_symbol = "NegLhsIdxHook",
        .cpp_header = "ops/ops_matmul_core.qkh.hpp",
    }, noop_ref, metal_only, null, null);

    var g_idx = base_g;
    g_idx.index_slots.lhs_index = &idx_node;
    switch (tree.validateGraph(.{ .single = .{ .gemv = g_idx } }, .fast_lossless, .metal)) {
        .ok => return error.ExpectedFailure,
        .err => |e| {
            try std.testing.expectEqual(tree.RuleId.rule1_role_and_arity, e.rule);
            try std.testing.expect(std.mem.indexOf(u8, e.reason, "core does not consume lhs_index") != null);
        },
    }

    const epi_node: tree.KernelNode = tree.KernelNode.init("neg_store_pro", .{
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
        .block_k = 1,
        .cpp_symbol = "NegStoreProHook",
        .cpp_header = "ops/ops_matmul_core.qkh.hpp",
    }, noop_ref, metal_only, null, null);

    var chained_store = base_g.slots.store.*;
    chained_store.prologue = &epi_node;
    var g_sc = base_g;
    g_sc.slots.store = &chained_store;
    switch (tree.validateGraph(.{ .single = .{ .gemv = g_sc } }, .fast_lossless, .metal)) {
        .ok => return error.ExpectedFailure,
        .err => |e| {
            try std.testing.expectEqual(tree.RuleId.rule1_role_and_arity, e.rule);
            try std.testing.expect(std.mem.indexOf(u8, e.reason, "core does not consume store prologue/epilogue chain") != null);
        },
    }
}

test "quickgroup-ops: ops_norm_reduce cores fail closed on unconsumed index slots and store chains" {
    const c = fusion.contract;
    const tree = fusion.tree;
    const base_rms = ops_graphs.graph_ops_rms_norm_bf16.single.map;
    const base_rope = ops_graphs.graph_ops_rope_dynamic_bf16.single.map;

    var g_rms_src = base_rms;
    g_rms_src.index_slots.src_index = &ops_graphs.node_ops_rope_static_offset_index;
    switch (tree.validateGraph(.{ .single = .{ .map = g_rms_src } }, .fast_lossless, .metal)) {
        .ok => return error.ExpectedFailure,
        .err => |e| {
            try std.testing.expectEqual(tree.RuleId.rule1_role_and_arity, e.rule);
            try std.testing.expect(std.mem.indexOf(u8, e.reason, "core does not consume src_index") != null);
        },
    }

    var g_rope_dst = base_rope;
    g_rope_dst.index_slots.dst_index = &ops_graphs.node_ops_rope_static_offset_index;
    switch (tree.validateGraph(.{ .single = .{ .map = g_rope_dst } }, .fast_lossless, .metal)) {
        .ok => return error.ExpectedFailure,
        .err => |e| {
            try std.testing.expectEqual(tree.RuleId.rule1_role_and_arity, e.rule);
            try std.testing.expect(std.mem.indexOf(u8, e.reason, "core does not consume dst_index") != null);
        },
    }

    const vt_bf16: c.ValueType = .{ .dtype = .bfloat16 };
    const pro_node: tree.KernelNode = tree.KernelNode.init("neg_nr_store_pro", .{
        .role = .hook_prologue,
        .in_arity = 1,
        .out_arity = 1,
        .granularity = .block_1d,
        .supported_tiles = base_rope.contract.supported_tiles,
        .type_pairs = &.{.{ .in = vt_bf16, .out = vt_bf16 }},
        .width_ratio = .{ .in_width = 1, .out_width = 1 },
        .output_transform = .none,
        .operands = &.{},
        .needs_context = c.ContextMask.empty,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = 1,
        .cpp_symbol = "NegNrStoreProHook",
        .cpp_header = "ops/ops_norm_reduce_core.qkh.hpp",
    }, base_rope.cpu_ref, base_rope.impls, null, null);

    var chained_store = base_rope.slots.store.*;
    chained_store.prologue = &pro_node;
    var g_rope_sc = base_rope;
    g_rope_sc.slots.store = &chained_store;
    switch (tree.validateGraph(.{ .single = .{ .map = g_rope_sc } }, .fast_lossless, .metal)) {
        .ok => return error.ExpectedFailure,
        .err => |e| {
            try std.testing.expectEqual(tree.RuleId.rule1_role_and_arity, e.rule);
            try std.testing.expect(std.mem.indexOf(u8, e.reason, "core does not consume store prologue/epilogue chain") != null);
        },
    }
}
