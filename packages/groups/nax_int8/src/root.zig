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

test {
    _ = graphs;
    _ = dispatch;
}
