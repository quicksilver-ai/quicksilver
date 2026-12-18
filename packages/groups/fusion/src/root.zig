// SPDX-License-Identifier: Apache-2.0
//! `quickgroup-fusion` — Comptime KernelGroup binary tree, named core slots,
//! 6-rule comptime validator, single-source host `Params` (`@Struct`), and C++14 header
//! generator (FUS-1, #221 / #223 / #249 rows R02-R03).

const std = @import("std");
const qs = @import("quicksilver");
const qf = @import("quickformats");

pub const contract = @import("contract.zig");
pub const tree = @import("tree.zig");
pub const params = @import("params.zig");
pub const codegen = @import("codegen.zig");
pub const graphs = @import("graphs.zig");

test {
    _ = contract;
    _ = tree;
    _ = params;
    _ = codegen;
    _ = graphs;
}

fn isFusionLocalType(comptime T: type) bool {
    const tn = @typeName(T);
    const prefixes = [_][]const u8{
        "contract.",
        "tree.",
        "params.",
        "codegen.",
        "graphs.",
    };
    inline for (prefixes) |pfx| {
        if (std.mem.startsWith(u8, tn, pfx)) return true;
    }
    return false;
}

fn assertTypeZeroDefaults(comptime T: type, comptime depth: usize) !void {
    if (depth >= 12) return;
    switch (@typeInfo(T)) {
        .@"struct" => |si| {
            inline for (si.field_attrs, 0..) |fa, idx| {
                if (fa.default_value_ptr != null) {
                    std.debug.print("unexpected default value on {s}.{s}\n", .{
                        @typeName(T),
                        si.field_names[idx],
                    });
                    return error.DefaultValueForbidden;
                }
            }
            inline for (si.field_types) |FT| {
                if (comptime isFusionLocalType(FT)) {
                    try assertTypeZeroDefaults(FT, depth + 1);
                }
            }
            inline for (si.decl_names) |decl_name| {
                const decl = @field(T, decl_name);
                if (@TypeOf(decl) == type and comptime isFusionLocalType(decl)) {
                    try assertTypeZeroDefaults(decl, depth + 1);
                }
            }
        },
        .@"union" => |ui| {
            inline for (ui.field_types) |FT| {
                if (comptime isFusionLocalType(FT)) {
                    try assertTypeZeroDefaults(FT, depth + 1);
                }
            }
            inline for (ui.decl_names) |decl_name| {
                const decl = @field(T, decl_name);
                if (@TypeOf(decl) == type and comptime isFusionLocalType(decl)) {
                    try assertTypeZeroDefaults(decl, depth + 1);
                }
            }
        },
        .@"enum" => |ei| {
            inline for (ei.decl_names) |decl_name| {
                const decl = @field(T, decl_name);
                if (@TypeOf(decl) == type and comptime isFusionLocalType(decl)) {
                    try assertTypeZeroDefaults(decl, depth + 1);
                }
            }
        },
        else => {},
    }
}

fn assertModuleZeroDefaults(comptime M: type) !void {
    inline for (@typeInfo(M).@"struct".decl_names) |decl_name| {
        const decl = @field(M, decl_name);
        if (@TypeOf(decl) == type and comptime isFusionLocalType(decl)) {
            try assertTypeZeroDefaults(decl, 0);
        }
    }
}

test "fus1: VL-E1 R02 recursive zero default values across all pub structs, nested types & unions (M1)" {
    try assertModuleZeroDefaults(contract);
    try assertModuleZeroDefaults(tree);
    try assertModuleZeroDefaults(params);
    try assertModuleZeroDefaults(codegen);
    try assertModuleZeroDefaults(graphs);
}

test "fus1: single-owner type identity for MathOrder, BackendKind, DType, TransformKind, QuantFormat (M12)" {
    try std.testing.expect(contract.MathOrder == qs.types.MathOrder);
    try std.testing.expect(contract.BackendKind == qs.BackendKind);
    try std.testing.expect(contract.DType == qs.types.DType);
    try std.testing.expect(contract.TransformKind == qf.manifest.TransformKind);
    try std.testing.expect(contract.QuantFormat == qf.QuantFormat);
    try std.testing.expectEqual(@as(u8, @intCast(qs.types.MAX_METAL_BUFFERS)), contract.MAX_METAL_BUFFERS);
    try std.testing.expectEqual(contract.MAX_METAL_BUFFERS, contract.maxBufferBindings(.metal));
    try std.testing.expectEqual(contract.MAX_METAL_BUFFERS, contract.maxBufferBindings(.cuda));
    try std.testing.expectEqual(contract.MAX_METAL_BUFFERS, contract.maxBufferBindings(.hip));
    try std.testing.expectEqual(contract.MAX_METAL_BUFFERS, contract.maxBufferBindings(.rdna4_hsa));
}

test "fus1: PHASE1_AOT_MATRIX has no .mlx entries and covers all four backends (M5)" {
    var seen_metal = false;
    var seen_cuda = false;
    var seen_hip = false;
    var seen_rdna4 = false;
    for (graphs.PHASE1_AOT_MATRIX) |entry| {
        try std.testing.expect(entry.math_order != .mlx);
        switch (entry.backend) {
            .metal => seen_metal = true,
            .cuda => seen_cuda = true,
            .hip => seen_hip = true,
            .rdna4_hsa => seen_rdna4 = true,
        }
    }
    try std.testing.expect(seen_metal);
    try std.testing.expect(seen_cuda);
    try std.testing.expect(seen_hip);
    try std.testing.expect(seen_rdna4);
}

test "fus1: composition-order trace visits prologue -> node -> core -> epilogue (M14)" {
    const res = tree.validateGraph(graphs.graph_down_proj_hint8_residual, .fast_lossless, .metal);
    switch (res) {
        .err => |f| {
            std.debug.print("unexpected failure: {s} -> {s} ({s})\n", .{ f.parent, f.child, f.reason });
            return error.UnexpectedValidationFailure;
        },
        .ok => |s| {
            try std.testing.expectEqual(@as(usize, 5), s.node_count);
            try std.testing.expectEqual(@as(u8, 1), s.stage_count);
            try std.testing.expect(s.available_backends.metal);
            try std.testing.expect(s.available_backends.cuda);
            try std.testing.expect(s.available_backends.hip);
            try std.testing.expect(s.available_backends.rdna4_hsa);
        },
    }

    var trace: std.ArrayList([]const u8) = .empty;
    defer trace.deinit(std.testing.allocator);
    var vals = [_]f32{ 2.0, 3.0 };
    const weights = [_]f32{ 4.0, 5.0 };
    const residual = [_]f32{ 1.0, -1.0 };
    var ctx: tree.CpuRefContext = .{
        .trace = &trace,
        .allocator = std.testing.allocator,
        .values = &vals,
        .aux = &residual,
        .weights = &weights,
        .rows = 1,
        .cols = 2,
        .math_order = .fast_lossless,
    };
    try tree.runComposedCpuRef(graphs.graph_down_proj_hint8_residual, &ctx);
    try std.testing.expectEqual(@as(usize, 5), trace.items.len);
    try std.testing.expectEqualStrings("hint8_loader_16x16", trace.items[0]);
    try std.testing.expectEqualStrings("fwht_block_16x16", trace.items[1]);
    try std.testing.expectEqualStrings("dequant_f32", trace.items[2]);
    try std.testing.expectEqualStrings("gemv_core", trace.items[3]);
    try std.testing.expectEqualStrings("residual_add", trace.items[4]);
}

test "fus1: single-check refusal tests for every check in rules 1-6 (M3, M4, M13)" {
    const base_gemv = graphs.graph_linear_rms_scale.single.gemv;
    const act_slot = base_gemv.slot_contracts.act;
    const weight_slot = base_gemv.slot_contracts.weight;
    const store_slot = base_gemv.slot_contracts.store;

    // ── Rule 1: role, arity, out_arity & named slot discipline (M13) ──

    // 1a. Epilogue node placed into .act slot.
    {
        const fail = tree.validateEdge("gemv", .act, act_slot, &graphs.node_residual_add, .fast_lossless) orelse
            return error.ExpectedFailure;
        try std.testing.expectEqual(tree.RuleId.rule1_role_and_arity, fail.rule);
    }

    // 1b (M13). Source loader placed into .act slot (slot identity derived from field, not SlotContract).
    {
        const fail = tree.validateEdge("gemv", .act, act_slot, &graphs.node_bf16_weight_loader, .fast_lossless) orelse
            return error.ExpectedFailure;
        try std.testing.expectEqual(tree.RuleId.rule1_role_and_arity, fail.rule);
    }

    // 1c (M13). Hook in .weight slot with no source_loader terminator (prologue == null).
    {
        var dangling_dequant = graphs.node_dequant_f32;
        dangling_dequant.prologue = null;
        var g_bad_weight = graphs.graph_down_proj_hint8_residual;
        g_bad_weight.single.gemv.slots.weight = &dangling_dequant;
        switch (tree.validateGraph(g_bad_weight, .fast_lossless, .metal)) {
            .err => |f| try std.testing.expectEqual(tree.RuleId.rule1_role_and_arity, f.rule),
            .ok => return error.ExpectedFailure,
        }
    }

    // 1d. Source loader (in_arity == 0) cannot have a prologue child.
    {
        var bad_src = graphs.node_bf16_weight_loader;
        bad_src.prologue = &graphs.node_hint8_loader;
        var g_bad_src = graphs.graph_linear_down_residual;
        g_bad_src.single.gemv.slots.weight = &bad_src;
        switch (tree.validateGraph(g_bad_src, .fast_lossless, .metal)) {
            .err => |f| try std.testing.expectEqual(tree.RuleId.rule1_role_and_arity, f.rule),
            .ok => return error.ExpectedFailure,
        }
    }

    // 1e. out_arity != 1 refused in Phase 1.
    {
        var bad = graphs.node_rms_scale_prologue;
        bad.contract.out_arity = 2;
        const fail = tree.validateEdge("gemv", .act, act_slot, &bad, .fast_lossless) orelse return error.ExpectedFailure;
        try std.testing.expectEqual(tree.RuleId.rule1_role_and_arity, fail.rule);
    }

    // ── Rule 2: granularity, tile intersection, loader block divisibility ──

    // 2a. Strict granularity mismatch (tile_2d in .element slot).
    {
        var bad = graphs.node_rms_scale_prologue;
        bad.contract.granularity = .tile_2d;
        const fail = tree.validateEdge("gemv", .act, act_slot, &bad, .fast_lossless) orelse return error.ExpectedFailure;
        try std.testing.expectEqual(tree.RuleId.rule2_granularity_and_tile, fail.rule);
    }

    // 2b. Empty tile intersection (disjoint tile shapes).
    {
        var bad = graphs.node_rms_scale_prologue;
        const disjoint_tiles = [_]contract.TileShape{.{ .m = 8, .n = 8, .k = 8 }};
        bad.contract.supported_tiles = &disjoint_tiles;
        const fail = tree.validateEdge("gemv", .act, act_slot, &bad, .fast_lossless) orelse return error.ExpectedFailure;
        try std.testing.expectEqual(tree.RuleId.rule2_granularity_and_tile, fail.rule);
    }

    // 2c. Loader block_k does not divide matched tile K.
    {
        var bad = graphs.node_bf16_weight_loader;
        bad.contract.block_k = 7;
        const fail = tree.validateEdge("gemv", .weight, weight_slot, &bad, .fast_lossless) orelse return error.ExpectedFailure;
        try std.testing.expectEqual(tree.RuleId.rule2_granularity_and_tile, fail.rule);
    }

    // 2d. Loader block_m does not divide matched tile M.
    {
        var bad = graphs.node_hint8_loader;
        bad.contract.block_m = 5;
        const fail = tree.validateEdge("gemv", .weight, weight_slot, &bad, .fast_lossless) orelse return error.ExpectedFailure;
        try std.testing.expectEqual(tree.RuleId.rule2_granularity_and_tile, fail.rule);
    }

    // ── Rule 3: TypePair, core-to-slot TypePair compatibility, width_ratio, output_transform ──

    // 3a. TypePair mismatch.
    {
        var bad = graphs.node_rms_scale_prologue;
        bad.contract.type_pairs = &.{.{ .in = .{ .dtype = .bfloat16 }, .out = .{ .dtype = .float16 } }};
        const fail = tree.validateEdge("gemv", .act, act_slot, &bad, .fast_lossless) orelse return error.ExpectedFailure;
        try std.testing.expectEqual(tree.RuleId.rule3_type_pair_width_transform, fail.rule);
    }

    // 3b. width_ratio mismatch (2:1 in 1:1 slot).
    {
        var bad = graphs.node_rms_scale_prologue;
        bad.contract.width_ratio = .{ .in_width = 2, .out_width = 1 };
        const fail = tree.validateEdge("gemv", .act, act_slot, &bad, .fast_lossless) orelse return error.ExpectedFailure;
        try std.testing.expectEqual(tree.RuleId.rule3_type_pair_width_transform, fail.rule);
    }

    // 3c. output_transform not accepted by consumer slot (.fwht_256 in .only_none slot).
    {
        var bad = graphs.node_rms_scale_prologue;
        bad.contract.output_transform = .fwht_256;
        const fail = tree.validateEdge("gemv", .act, act_slot, &bad, .fast_lossless) orelse return error.ExpectedFailure;
        try std.testing.expectEqual(tree.RuleId.rule3_type_pair_width_transform, fail.rule);
    }

    // 3d. Prologue output ValueType mismatch with consumer input ValueType.
    {
        var bad_pro = graphs.node_hint8_loader;
        bad_pro.contract.type_pairs = &.{.{ .in = .{ .quant = .hint8_h256 }, .out = .{ .dtype = .float16 } }};
        var bad_fwht = graphs.node_fwht_block;
        bad_fwht.prologue = &bad_pro;
        var bad_dq = graphs.node_dequant_f32;
        bad_dq.prologue = &bad_fwht;
        var g_bad_pro = graphs.graph_down_proj_hint8_residual;
        g_bad_pro.single.gemv.slots.weight = &bad_dq;
        switch (tree.validateGraph(g_bad_pro, .fast_lossless, .metal)) {
            .err => |f| try std.testing.expectEqual(tree.RuleId.rule3_type_pair_width_transform, f.rule),
            .ok => return error.ExpectedFailure,
        }
    }

    // 3e. Core type_pairs checked against attached slots (GEMV bf16 out vs store f32 in refused).
    {
        var g_bad_core_tp = graphs.graph_linear_down_residual;
        g_bad_core_tp.single.gemv.contract.type_pairs = &.{.{
            .in = .{ .dtype = .bfloat16 },
            .out = .{ .dtype = .bfloat16 },
        }};
        switch (tree.validateGraph(g_bad_core_tp, .fast_lossless, .metal)) {
            .err => |f| try std.testing.expectEqual(tree.RuleId.rule3_type_pair_width_transform, f.rule),
            .ok => return error.ExpectedFailure,
        }
    }

    // ── Rule 4: context availability ──

    {
        var bad = graphs.node_rms_scale_prologue;
        bad.contract.needs_context.head_idx = true;
        const fail = tree.validateEdge("gemv", .act, act_slot, &bad, .fast_lossless) orelse return error.ExpectedFailure;
        try std.testing.expectEqual(tree.RuleId.rule4_context_availability, fail.rule);
    }

    // ── Rule 5 (VL-E1 R03): every non-.none buffer operand checked on roots AND children ──

    // 5a. Disallowed value_type on optional operand.
    {
        var bad = graphs.node_rms_scale_prologue;
        bad.contract.operands = &.{
            .{ .name = "sneaky_i64", .spec = .{ .buffer_ro = .{ .value_type = .{ .dtype = .int64 }, .addr_space = .device_global, .index_domain = .row } }, .required = false },
        };
        const fail = tree.validateEdge("gemv", .act, act_slot, &bad, .fast_lossless) orelse return error.ExpectedFailure;
        try std.testing.expectEqual(tree.RuleId.rule5_operands_and_bindings, fail.rule);
    }

    // 5b. Disallowed addr_space on optional operand.
    {
        var bad = graphs.node_rms_scale_prologue;
        bad.contract.operands = &.{
            .{ .name = "sneaky_tg", .spec = .{ .buffer_ro = .{ .value_type = .{ .dtype = .float32 }, .addr_space = .threadgroup, .index_domain = .row } }, .required = false },
        };
        const fail = tree.validateEdge("gemv", .act, act_slot, &bad, .fast_lossless) orelse return error.ExpectedFailure;
        try std.testing.expectEqual(tree.RuleId.rule5_operands_and_bindings, fail.rule);
    }

    // 5c. Disallowed index_domain on optional operand (.tile disallowed on slot).
    {
        var restricted_slot = act_slot;
        restricted_slot.operand_constraints.allowed_index_domains.tile = false;
        var bad = graphs.node_rms_scale_prologue;
        bad.contract.operands = &.{
            .{ .name = "sneaky_tile", .spec = .{ .buffer_ro = .{ .value_type = .{ .dtype = .float32 }, .addr_space = .device_global, .index_domain = .tile } }, .required = false },
        };
        const fail = tree.validateEdge("gemv", .act, restricted_slot, &bad, .fast_lossless) orelse return error.ExpectedFailure;
        try std.testing.expectEqual(tree.RuleId.rule5_operands_and_bindings, fail.rule);
    }

    // 5d. Per-slot max_buffers exceeded by optional operands (5 > act_slot.max_buffers == 4).
    {
        var bad = graphs.node_rms_scale_prologue;
        const five_bufs = [_]contract.OperandDecl{
            .{ .name = "b0", .spec = .{ .buffer_ro = .{ .value_type = .{ .dtype = .float32 }, .addr_space = .device_global, .index_domain = .row } }, .required = false },
            .{ .name = "b1", .spec = .{ .buffer_ro = .{ .value_type = .{ .dtype = .float32 }, .addr_space = .device_global, .index_domain = .row } }, .required = false },
            .{ .name = "b2", .spec = .{ .buffer_ro = .{ .value_type = .{ .dtype = .float32 }, .addr_space = .device_global, .index_domain = .row } }, .required = false },
            .{ .name = "b3", .spec = .{ .buffer_ro = .{ .value_type = .{ .dtype = .float32 }, .addr_space = .device_global, .index_domain = .row } }, .required = false },
            .{ .name = "b4", .spec = .{ .buffer_ro = .{ .value_type = .{ .dtype = .float32 }, .addr_space = .device_global, .index_domain = .row } }, .required = false },
        };
        bad.contract.operands = &five_bufs;
        const fail = tree.validateEdge("gemv", .act, act_slot, &bad, .fast_lossless) orelse return error.ExpectedFailure;
        try std.testing.expectEqual(tree.RuleId.rule5_operands_and_bindings, fail.rule);
    }

    // 5e. buffer_rw in .constant address space refused on BOTH child nodes and root cores.
    {
        var bad_child = graphs.node_rms_scale_prologue;
        bad_child.contract.operands = &.{
            .{ .name = "bad_rw_const", .spec = .{ .buffer_rw = .{ .value_type = .{ .dtype = .float32 }, .addr_space = .constant, .index_domain = .row } }, .required = false },
        };
        const fail = tree.validateEdge("gemv", .act, act_slot, &bad_child, .fast_lossless) orelse return error.ExpectedFailure;
        try std.testing.expectEqual(tree.RuleId.rule5_operands_and_bindings, fail.rule);

        var g_bad_root = graphs.graph_linear_down_residual;
        g_bad_root.single.gemv.contract.operands = &.{
            .{ .name = "out_const_rw", .spec = .{ .buffer_rw = .{ .value_type = .{ .dtype = .bfloat16 }, .addr_space = .constant, .index_domain = .element } }, .required = true },
        };
        switch (tree.validateGraph(g_bad_root, .fast_lossless, .metal)) {
            .err => |f| try std.testing.expectEqual(tree.RuleId.rule5_operands_and_bindings, f.rule),
            .ok => return error.ExpectedFailure,
        }
    }

    // ── Rule 6: load_schedule and structural .mlx refusal (M4) ──

    // 6a. load_before_prologue refused on slot that does not support it.
    {
        var bad = graphs.node_residual_add;
        bad.contract.load_schedule = .load_before_prologue;
        const fail = tree.validateEdge("gemv", .store, store_slot, &bad, .fast_lossless) orelse return error.ExpectedFailure;
        try std.testing.expectEqual(tree.RuleId.rule6_schedule_and_math_order, fail.rule);
    }

    // 6b (M4). Structural .mlx refusal without any node flag: fused edge outputs f32 where
    // unfused RMSNorm outputs bf16, and every .mlx request fails closed until OpContract dtypes exist.
    {
        var f32_edge_node = graphs.node_rms_scale_prologue;
        f32_edge_node.contract.type_pairs = &.{.{ .in = .{ .dtype = .bfloat16 }, .out = .{ .dtype = .float32 } }};
        var f32_slot = act_slot;
        f32_slot.accepted_type_pairs = &.{.{ .in = .{ .dtype = .bfloat16 }, .out = .{ .dtype = .float32 } }};

        // Allowed in .fast_lossless order, structurally refused in .mlx order with zero flags.
        try std.testing.expect(tree.validateEdge("gemv", .act, f32_slot, &f32_edge_node, .fast_lossless) == null);
        const fail = tree.validateEdge("gemv", .act, f32_slot, &f32_edge_node, .mlx) orelse return error.ExpectedFailure;
        try std.testing.expectEqual(tree.RuleId.rule6_schedule_and_math_order, fail.rule);

        // Full graph validation also refuses .mlx structurally.
        switch (tree.validateGraph(graphs.graph_linear_rms_scale, .mlx, .metal)) {
            .err => |f| try std.testing.expectEqual(tree.RuleId.rule6_schedule_and_math_order, f.rule),
            .ok => return error.ExpectedFailure,
        }
    }
}

test "fus1: runtime 31-binding limit across backends (M7) and fail-closed availability + depth overflow (M10)" {
    // M7: 31-buffer binding limit from `types.MAX_METAL_BUFFERS` (30 core + 1 weight + 1 Params = 32 > 31).
    var many_ops: [30]contract.OperandDecl = undefined;
    for (&many_ops, 0..) |*op, idx| {
        const names = [_][]const u8{
            "b00", "b01", "b02", "b03", "b04", "b05", "b06", "b07", "b08", "b09",
            "b10", "b11", "b12", "b13", "b14", "b15", "b16", "b17", "b18", "b19",
            "b20", "b21", "b22", "b23", "b24", "b25", "b26", "b27", "b28", "b29",
        };
        op.* = .{
            .name = names[idx],
            .spec = .{ .buffer_ro = .{
                .value_type = .{ .dtype = .bfloat16 },
                .addr_space = .device_global,
                .index_domain = .element,
            } },
            .required = true,
        };
    }
    var g_32 = graphs.graph_linear_down_residual;
    g_32.single.gemv.contract.operands = &many_ops;
    g_32.single.gemv.slots.store = null;

    // 32 bindings exceeds MAX_METAL_BUFFERS (31) on both Metal and CUDA (runtime HAL slot cap).
    switch (tree.validateGraph(g_32, .fast_lossless, .metal)) {
        .err => |f| try std.testing.expectEqual(tree.RuleId.rule5_operands_and_bindings, f.rule),
        .ok => return error.ExpectedMetalBufferLimitFailure,
    }
    switch (tree.validateGraph(g_32, .fast_lossless, .cuda)) {
        .err => |f| try std.testing.expectEqual(tree.RuleId.rule5_operands_and_bindings, f.rule),
        .ok => return error.ExpectedCudaBufferLimitFailure,
    }

    // 31 bindings (29 core + 1 weight + 1 Params = 31) passes cleanly.
    var g_31 = g_32;
    g_31.single.gemv.contract.operands = many_ops[0..29];
    switch (tree.validateGraph(g_31, .fast_lossless, .metal)) {
        .ok => |s| try std.testing.expectEqual(@as(usize, 31), s.buffer_count),
        .err => return error.ExpectedMetal31BindingPass,
    }
    switch (tree.validateGraph(g_31, .fast_lossless, .cuda)) {
        .ok => |s| try std.testing.expectEqual(@as(usize, 31), s.buffer_count),
        .err => return error.ExpectedCuda31BindingPass,
    }

    // M10a: Backend availability is an intersection (not a union) and names the exact missing node.
    var no_rdna_node = graphs.node_residual_add;
    no_rdna_node.impls.rdna4_hsa = null;
    var g_missing = graphs.graph_linear_down_residual;
    g_missing.single.gemv.slots.store = &no_rdna_node;
    switch (tree.validateGraph(g_missing, .fast_lossless, .metal)) {
        .ok => |s| {
            try std.testing.expect(s.available_backends.metal);
            try std.testing.expect(s.available_backends.cuda);
            try std.testing.expect(s.available_backends.hip);
            try std.testing.expect(!s.available_backends.rdna4_hsa);
        },
        .err => return error.UnexpectedValidationFailure,
    }
    switch (tree.checkBackendAvailability(g_missing, .rdna4_hsa)) {
        .missing => |m| {
            try std.testing.expectEqualStrings("linear_down_residual", m.graph_id);
            try std.testing.expectEqualStrings("residual_add", m.missing_node_id);
            try std.testing.expectEqual(contract.BackendKind.rdna4_hsa, m.backend);
        },
        .ok => return error.ExpectedMissingBackend,
    }

    // M10b: Depth overflow at MAX_CHAIN_DEPTH fails closed in checkBackendAvailability (never returns .ok).
    var chain: [tree.MAX_CHAIN_DEPTH + 1]tree.KernelNode = undefined;
    for (&chain, 0..) |*n, i| {
        n.* = graphs.node_fwht_block;
        n.prologue = if (i == 0) &graphs.node_hint8_loader else &chain[i - 1];
    }
    var g_deep = graphs.graph_down_proj_hint8_residual;
    g_deep.single.gemv.slots.weight = &chain[tree.MAX_CHAIN_DEPTH];
    switch (tree.checkBackendAvailability(g_deep, .metal)) {
        .missing => |m| {
            try std.testing.expectEqualStrings("down_proj_hint8_residual", m.graph_id);
            try std.testing.expectEqual(contract.BackendKind.metal, m.backend);
        },
        .ok => return error.ExpectedDepthOverflowFailure,
    }
}

test "fus1: single-source Zig HostParams layout matches C++ ABI expectations (M6)" {
    // RopeAppendKvParams has u32 head_dim, u32 seq_len, i32 pos_offset, [4B pad], u64 slot_mapping_ptr -> 24 bytes, 8-byte aligned.
    try std.testing.expectEqual(@as(usize, 24), @sizeOf(graphs.RopeAppendKvParams));
    try std.testing.expectEqual(@as(usize, 8), @alignOf(graphs.RopeAppendKvParams));
    try std.testing.expectEqual(@as(usize, 0), @offsetOf(graphs.RopeAppendKvParams, "head_dim"));
    try std.testing.expectEqual(@as(usize, 4), @offsetOf(graphs.RopeAppendKvParams, "seq_len"));
    try std.testing.expectEqual(@as(usize, 8), @offsetOf(graphs.RopeAppendKvParams, "pos_offset"));
    try std.testing.expectEqual(@as(usize, 16), @offsetOf(graphs.RopeAppendKvParams, "slot_mapping_ptr"));
}
