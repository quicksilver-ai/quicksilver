// SPDX-License-Identifier: Apache-2.0
//! `quickgroup-nax-int8` — Composable Apple Metal 4.0 NAX INT8 MatmulCore, activation/weight
//! tile loaders, K-block scale folds, and epilogue stores.

const std = @import("std");
const fusion = @import("quickgroup_fusion");
const units = @import("units");

pub const graphs = @import("graphs.zig");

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

pub const EXPECTED_DEV_GRAPH_COUNT: usize = 7;
pub const EXPECTED_AOT_GRAPH_COUNT: usize = 7;

pub const node_int8_dense_act_loader = graphs.node_int8_dense_act_loader;
pub const node_bf16_dense_act_loader = graphs.node_bf16_dense_act_loader;
pub const node_bf16_gemv_m1_act_loader = graphs.node_bf16_gemv_m1_act_loader;
pub const node_int8_tile_weight_loader = graphs.node_int8_tile_weight_loader;
pub const node_w8a16_int8_weight_loader = graphs.node_w8a16_int8_weight_loader;
pub const node_hint4l_g16_tgp_weight_loader = graphs.node_hint4l_g16_tgp_weight_loader;
pub const node_b256f_scale_fold = graphs.node_b256f_scale_fold;
pub const node_w8a16_b256f_scale_fold = graphs.node_w8a16_b256f_scale_fold;
pub const node_nax_store_bf16 = graphs.node_nax_store_bf16;
pub const node_nax_residual_add_store_bf16 = graphs.node_nax_residual_add_store_bf16;
pub const node_nax_bias_add_store_bf16 = graphs.node_nax_bias_add_store_bf16;
pub const dispatch = @import("dispatch.zig");

pub const NAX_INT8_SINGLE_GRAPHS = [_]fusion.tree.Graph{
    graphs.graph_nax_gemm_i8_b256f_bf16,
    graphs.graph_nax_w8a16_b256f_bf16,
    graphs.graph_nax_int8_gemm_hint4l_g16_bf16,
    graphs.graph_nax_int8_gemm_hint4l_g16_residual_bf16,
    graphs.graph_nax_int8_gemm_b256f_bias_bf16,
    graphs.graph_nax_int8_gemv_hint4l_g16_m1_bf16,
    graphs.graph_nax_int8_gemv_hint4l_g16_m1_residual_bf16,
};

test "quickgroup-nax-int8: kernel headers have SPDX, zero hardcoded operand pointers, and real slot policy traits" {
    for (KERNEL_SOURCES) |src| {
        try std.testing.expect(std.mem.startsWith(u8, src, "// SPDX-License-Identifier: Apache-2.0\n"));
        try std.testing.expect(std.mem.indexOf(u8, src, "#define QS_FP_CONTRACT_ON") == null);
    }

    const matmul_core = source("nax_int8_matmul_core.qkh.hpp");
    const k_fold_hooks = source("nax_int8_k_fold_hooks.qkh.hpp");
    const hint_loaders = source("nax_int8_hint_loaders.qkh.hpp");
    const gemv_core = source("nax_int8_gemv_core.qkh.hpp");
    const epilogues = source("nax_int8_epilogues.qkh.hpp");

    try std.testing.expect(std.mem.indexOf(u8, matmul_core, "b.qs__op_x_q") == null);
    try std.testing.expect(std.mem.indexOf(u8, matmul_core, "b.qs__op_x_rot") == null);
    try std.testing.expect(std.mem.indexOf(u8, matmul_core, "b.qs__op_w_q") == null);
    try std.testing.expect(std.mem.indexOf(u8, matmul_core, "b.qs__op_y_out") == null);

    try std.testing.expect(std.mem.indexOf(u8, matmul_core, "typedef typename Binding::act_t ActLoader;") != null);
    try std.testing.expect(std.mem.indexOf(u8, matmul_core, "typedef typename Binding::weight_t WeightLoader;") != null);
    try std.testing.expect(std.mem.indexOf(u8, matmul_core, "Store::template store_tile<CAP>(") != null);
    try std.testing.expect(std.mem.indexOf(u8, matmul_core, "WeightLoader::k_quantum == T::FG") != null);

    try std.testing.expect(std.mem.indexOf(u8, k_fold_hooks, "struct Int8DenseActLoader") != null);
    try std.testing.expect(std.mem.indexOf(u8, k_fold_hooks, "struct Bf16DenseActLoader") != null);
    try std.testing.expect(std.mem.indexOf(u8, hint_loaders, "struct Hint4lG16TgpWeightLoader") != null);
    try std.testing.expect(std.mem.indexOf(u8, hint_loaders, "qs_hint4_lut_g16") != null);
    try std.testing.expect(std.mem.indexOf(u8, gemv_core, "struct NaxInt8GemvCore") != null);
    try std.testing.expect(std.mem.indexOf(u8, epilogues, "struct NaxResidualAddStoreBf16") != null);
    try std.testing.expect(std.mem.indexOf(u8, epilogues, "struct NaxBiasAddStoreBf16") != null);
}

test "quickgroup-nax-int8: all 7 Step.linear NAX INT8 graphs bind .act source_loader, use nax_int8/ headers, and preserve ABI slots" {
    const a = std.testing.allocator;

    try std.testing.expectEqual(EXPECTED_DEV_GRAPH_COUNT, graphs.DEVICE_SMOKE_GRAPHS.len);
    try std.testing.expectEqual(EXPECTED_AOT_GRAPH_COUNT, graphs.PHASE1_AOT_MATRIX.len);

    try std.testing.expectEqual(@as(usize, 1), node_w8a16_int8_weight_loader.contract.type_pairs.len);
    try std.testing.expectEqual(fusion.contract.DType.int8, node_w8a16_int8_weight_loader.contract.type_pairs[0].in.dtype);
    try std.testing.expectEqual(fusion.contract.DType.int8, node_w8a16_int8_weight_loader.contract.type_pairs[0].out.dtype);
    try std.testing.expectEqual(fusion.contract.Granularity.tile_2d, graphs.NAX_MATMUL_SLOT_CONTRACTS.act.accepted_granularity);

    inline for (NAX_INT8_SINGLE_GRAPHS) |g| {
        switch (fusion.tree.validateGraph(g, .fast_lossless, .metal)) {
            .ok => {},
            .err => return error.UnexpectedValidationFailure,
        }
        try std.testing.expect(g.single.matmul.slots.act != null);
        const abi = comptime fusion.params.deriveRootAbiLayout(g.single, .metal);
        try std.testing.expectEqual(@as(usize, 12), abi.params_size);
        const hdr = try fusion.codegen.emitRootHeaderBody(a, g.single, abi, .fast_lossless, .metal);
        defer a.free(hdr);
        try std.testing.expect(std.mem.indexOf(u8, hdr, "struct Params") != null);
        const dev = try fusion.codegen.emitDeviceKernelBody(a, g.single, abi, .fast_lossless, .metal);
        defer a.free(dev);
        try std.testing.expect(std.mem.indexOf(u8, dev, "QS_KERNEL qs_fus__") != null);
    }
}

test "quickgroup-nax-int8: MatmulCore tile_config validation and NAX HostParams layout" {
    const contract = fusion.contract;
    const tree = fusion.tree;

    // Valid NAX MatmulCore graph passes validation on Metal and refuses unsupported CUDA.
    switch (tree.validateGraph(graphs.graph_nax_gemm_i8_b256f_bf16, .fast_lossless, .metal)) {
        .ok => |s| {
            try std.testing.expectEqual(@as(u8, 1), s.stage_count);
            try std.testing.expect(s.available_backends.metal);
            try std.testing.expect(!s.available_backends.cuda);
        },
        .err => return error.UnexpectedValidationFailure,
    }
    switch (tree.checkBackendAvailability(graphs.graph_nax_gemm_i8_b256f_bf16, .cuda)) {
        .missing => {},
        .ok => return error.ExpectedMetalOnlyAvailabilityFailure,
    }

    // Invalid tile_config checks (every guard in MatmulTileConfig.isValid refused by Rule 2).
    const bad_tiles = [_]contract.MatmulTileConfig{
        .{ .bm = 0, .bn = 128, .fg = 256, .nsg = 8, .sg_b = 8, .mode2_pipe = true, .paired_n = false, .split_k = 1, .swz = 2, .comptime_n = 0, .comptime_k = 0, .bf16_layout = null },
        .{ .bm = 64, .bn = 0, .fg = 256, .nsg = 8, .sg_b = 8, .mode2_pipe = true, .paired_n = false, .split_k = 1, .swz = 2, .comptime_n = 0, .comptime_k = 0, .bf16_layout = null },
        .{ .bm = 64, .bn = 128, .fg = 0, .nsg = 8, .sg_b = 8, .mode2_pipe = true, .paired_n = false, .split_k = 1, .swz = 2, .comptime_n = 0, .comptime_k = 0, .bf16_layout = null },
        .{ .bm = 64, .bn = 128, .fg = 256, .nsg = 0, .sg_b = 8, .mode2_pipe = true, .paired_n = false, .split_k = 1, .swz = 2, .comptime_n = 0, .comptime_k = 0, .bf16_layout = null },
        .{ .bm = 64, .bn = 128, .fg = 256, .nsg = 8, .sg_b = 0, .mode2_pipe = true, .paired_n = false, .split_k = 1, .swz = 2, .comptime_n = 0, .comptime_k = 0, .bf16_layout = null },
        .{ .bm = 64, .bn = 128, .fg = 256, .nsg = 8, .sg_b = 8, .mode2_pipe = true, .paired_n = false, .split_k = 0, .swz = 2, .comptime_n = 0, .comptime_k = 0, .bf16_layout = null },
        .{ .bm = 64, .bn = 128, .fg = 256, .nsg = 8, .sg_b = 8, .mode2_pipe = true, .paired_n = false, .split_k = 1, .swz = 5, .comptime_n = 0, .comptime_k = 0, .bf16_layout = null },
        .{ .bm = 30, .bn = 30, .fg = 256, .nsg = 8, .sg_b = 8, .mode2_pipe = true, .paired_n = false, .split_k = 1, .swz = 0, .comptime_n = 0, .comptime_k = 0, .bf16_layout = null },
        .{ .bm = 256, .bn = 256, .fg = 256, .nsg = 8, .sg_b = 8, .mode2_pipe = true, .paired_n = false, .split_k = 1, .swz = 0, .comptime_n = 0, .comptime_k = 0, .bf16_layout = null },
        .{ .bm = 64, .bn = 128, .fg = 256, .nsg = 8, .sg_b = 8, .mode2_pipe = true, .paired_n = false, .split_k = 1, .swz = 2, .comptime_n = 0, .comptime_k = 128, .bf16_layout = null },
        .{ .bm = 32, .bn = 256, .fg = 256, .nsg = 8, .sg_b = 4, .mode2_pipe = false, .paired_n = true, .split_k = 1, .swz = 0, .comptime_n = 128, .comptime_k = 2048, .bf16_layout = null },
        .{ .bm = 64, .bn = 64, .fg = 32, .nsg = 4, .sg_b = 1, .mode2_pipe = false, .paired_n = false, .split_k = 1, .swz = 0, .comptime_n = 0, .comptime_k = 0, .bf16_layout = .{ .transpose_b = true, .align_m = false, .align_n = false, .align_k = false, .wm = 0, .wn = 4 } },
        .{ .bm = 64, .bn = 64, .fg = 32, .nsg = 4, .sg_b = 1, .mode2_pipe = false, .paired_n = false, .split_k = 1, .swz = 0, .comptime_n = 0, .comptime_k = 0, .bf16_layout = .{ .transpose_b = true, .align_m = false, .align_n = false, .align_k = false, .wm = 4, .wn = 0 } },
        .{ .bm = 64, .bn = 64, .fg = 32, .nsg = 4, .sg_b = 1, .mode2_pipe = false, .paired_n = false, .split_k = 1, .swz = 0, .comptime_n = 0, .comptime_k = 0, .bf16_layout = .{ .transpose_b = true, .align_m = false, .align_n = false, .align_k = false, .wm = 2, .wn = 1 } },
        .{ .bm = 30, .bn = 64, .fg = 32, .nsg = 4, .sg_b = 1, .mode2_pipe = false, .paired_n = false, .split_k = 1, .swz = 0, .comptime_n = 0, .comptime_k = 0, .bf16_layout = .{ .transpose_b = true, .align_m = false, .align_n = false, .align_k = false, .wm = 4, .wn = 1 } },
        .{ .bm = 64, .bn = 30, .fg = 32, .nsg = 4, .sg_b = 1, .mode2_pipe = false, .paired_n = false, .split_k = 1, .swz = 0, .comptime_n = 0, .comptime_k = 0, .bf16_layout = .{ .transpose_b = true, .align_m = false, .align_n = false, .align_k = false, .wm = 1, .wn = 4 } },
    };
    for (bad_tiles) |tc| {
        try std.testing.expect(!tc.isValid());
        var bad_tile = graphs.graph_nax_gemm_i8_b256f_bf16;
        bad_tile.single.matmul.tile_config = tc;
        switch (tree.validateGraph(bad_tile, .fast_lossless, .metal)) {
            .err => |f| try std.testing.expectEqual(tree.RuleId.rule2_granularity_and_tile, f.rule),
            .ok => return error.ExpectedInvalidTileConfigRefusal,
        }
    }

    // Single-owner guarantee: INT8 MatmulCore graphs must emit ZERO BF16-only Tile traits.
    const i8_root = graphs.graph_nax_gemm_i8_b256f_bf16.single;
    const i8_abi = comptime fusion.params.deriveRootAbiLayout(i8_root, .metal);
    const i8_hdr = try fusion.codegen.emitRootHeaderBody(std.testing.allocator, i8_root, i8_abi, .fast_lossless, .metal);
    defer std.testing.allocator.free(i8_hdr);
    try std.testing.expect(std.mem.indexOf(u8, i8_hdr, "TRANSPOSE_B") == null);
    try std.testing.expect(std.mem.indexOf(u8, i8_hdr, "ALIGN_M") == null);
    try std.testing.expect(std.mem.indexOf(u8, i8_hdr, "WM =") == null);
    try std.testing.expect(std.mem.indexOf(u8, i8_hdr, "WN =") == null);
    try std.testing.expect(std.mem.indexOf(u8, i8_hdr, "KS_IN_TG") == null);

    // NAX HostParams layouts match C++ static_assert ABI expectations.
    try std.testing.expectEqual(@as(usize, 12), @sizeOf(graphs.NaxGemmI8B256fBf16Params));
    try std.testing.expectEqual(@as(usize, 12), @sizeOf(graphs.NaxW8a16B256fBf16Params));
    try std.testing.expectEqual(@as(usize, 12), @sizeOf(graphs.NaxInt8GemmHint4lG16Bf16Params));
    try std.testing.expectEqual(@as(usize, 12), @sizeOf(graphs.NaxInt8GemmHint4lG16ResidualBf16Params));
    try std.testing.expectEqual(@as(usize, 12), @sizeOf(graphs.NaxInt8GemmB256fBiasBf16Params));
    try std.testing.expectEqual(@as(usize, 12), @sizeOf(graphs.NaxInt8GemvParams));
}

test "quickgroup-nax-int8: .tile_2d .act source_loader and MatmulCore weight_value_type" {
    const contract = fusion.contract;
    const tree = fusion.tree;

    // 1. .act slot accepts role=.source_loader (in_arity == 0) only on .tile_2d slots,
    //    and refuses source_loader with in_arity != 0.
    const act_loader = tree.KernelNode.init(
        "test_i8_act_loader",
        .{
            .role = .source_loader,
            .in_arity = 0,
            .out_arity = 1,
            .granularity = .tile_2d,
            .supported_tiles = graphs.graph_nax_gemm_i8_b256f_bf16.single.matmul.contract.supported_tiles,
            .type_pairs = &.{.{ .in = .{ .dtype = .int8 }, .out = .{ .dtype = .int8 } }},
            .width_ratio = .{ .in_width = 1, .out_width = 1 },
            .output_transform = .none,
            .operands = &.{},
            .needs_context = contract.ContextMask.empty,
            .load_schedule = .default,
            .block_m = 16,
            .block_k = 32,
            .cpp_symbol = "TestI8ActLoader",
            .cpp_header = "nax_int8/nax_int8_matmul_core.qkh.hpp",
        },
        graphs.graph_nax_gemm_i8_b256f_bf16.single.matmul.cpu_ref,
        graphs.graph_nax_gemm_i8_b256f_bf16.single.matmul.impls,
        null,
        null,
    );
    var act_slot = graphs.graph_nax_gemm_i8_b256f_bf16.single.matmul.slot_contracts.act;
    act_slot.accepted_granularity = .tile_2d;
    act_slot.accepted_tiles = graphs.graph_nax_gemm_i8_b256f_bf16.single.matmul.contract.supported_tiles;
    act_slot.accepted_type_pairs = &.{.{ .in = .{ .dtype = .int8 }, .out = .{ .dtype = .int8 } }};
    try std.testing.expect(tree.validateEdge("nax_act", .act, act_slot, &act_loader, .fast_lossless) == null);

    var bad_act_loader = act_loader;
    bad_act_loader.contract.in_arity = 1;
    try std.testing.expectEqual(
        tree.RuleId.rule1_role_and_arity,
        (tree.validateEdge("nax_act_bad", .act, act_slot, &bad_act_loader, .fast_lossless) orelse return error.ExpectedFailure).rule,
    );

    // 2. MatmulCore weight_value_type governs mixed-precision W8A16 compatibility.
    const i8_vt: contract.ValueType = .{ .dtype = .int8 };
    const bf16_vt: contract.ValueType = .{ .dtype = .bfloat16 };
    const f32_vt: contract.ValueType = .{ .dtype = .float32 };

    try std.testing.expect(graphs.graph_nax_w8a16_b256f_bf16.single.matmul.weight_value_type != null);
    try std.testing.expect(graphs.graph_nax_w8a16_b256f_bf16.single.matmul.weight_value_type.?.eql(i8_vt));
    switch (tree.validateGraph(graphs.graph_nax_w8a16_b256f_bf16, .fast_lossless, .metal)) {
        .ok => {},
        .err => return error.UnexpectedValidationFailure,
    }

    {
        var g = graphs.graph_nax_w8a16_b256f_bf16;
        g.single.matmul.weight_value_type = null;
        switch (tree.validateGraph(g, .fast_lossless, .metal)) {
            .err => |f| {
                try std.testing.expectEqual(tree.RuleId.rule3_type_pair_width_transform, f.rule);
                try std.testing.expectEqual(contract.SlotKind.weight, f.slot);
            },
            .ok => return error.ExpectedFailure,
        }
    }

    {
        var w_bf16 = graphs.node_w8a16_int8_weight_loader;
        w_bf16.contract.type_pairs = &.{.{ .in = bf16_vt, .out = f32_vt }};
        var g = graphs.graph_nax_w8a16_b256f_bf16;
        g.single.matmul.slot_contracts.weight.accepted_type_pairs = &.{.{ .in = bf16_vt, .out = f32_vt }};
        g.single.matmul.slots.weight = &w_bf16;
        switch (tree.validateGraph(g, .fast_lossless, .metal)) {
            .err => |f| {
                try std.testing.expectEqual(tree.RuleId.rule3_type_pair_width_transform, f.rule);
                try std.testing.expectEqual(contract.SlotKind.weight, f.slot);
            },
            .ok => return error.ExpectedFailure,
        }
    }
}

test {
    _ = graphs;
    _ = dispatch;
}
