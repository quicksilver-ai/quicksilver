// SPDX-License-Identifier: Apache-2.0
//! FUS-2 PR 3a generated DAG fusion candidates & comptime single-owner dispatch table
//! (`LIN-01`, `MOE-06`, `MOE-15`).
//!
//! Every candidate graph resolves to `KernelGroup.qwen4` -> `MathMode.mlx_safe` via the
//! single-owner `contract.pipelineMathMode` table (zero per-kernel pragmas, zero runtime
//! fallback between owners). All 22 PR 3a graphs are comptime served-shape specialized with
//! zero scalar params (`_metal_has_params == false`) and minimal Metal stage-in attributes.

const std = @import("std");
const qs = @import("quicksilver");
const kg_fusion = @import("quickgroup_fusion");
const fusion_gen = @import("qs_fusion_generated");
const ctl = @import("controls.zig");

pub const KernelOwner = enum {
    fused_dag,
    bespoke,
};

pub const Fus2Pr3aOwnershipEntry = struct {
    row: []const u8,
    shape_tag: []const u8,
    owner: KernelOwner,
};

// Comptime single-owner table for all 33 served shapes (66 parity pairs) across LIN-01, MOE-06, MOE-15.
// Any shape whose 3-run A B B A median on Apple Silicon falls below 0.99 moves to `.bespoke`
// with zero runtime fallback.
pub const FUS2_PR3A_OWNERSHIP = [_]Fus2Pr3aOwnershipEntry{
    // LIN-01 Part A: rotateH8X (9 shapes — all 11-12 us, below measurable floor; tracked in #601)
    .{ .row = "LIN-01", .shape_tag = "rotate_M1_K1024", .owner = .bespoke },
    .{ .row = "LIN-01", .shape_tag = "rotate_M8_K1024", .owner = .bespoke },
    .{ .row = "LIN-01", .shape_tag = "rotate_M16_K1024", .owner = .bespoke },
    .{ .row = "LIN-01", .shape_tag = "rotate_M1_K2048", .owner = .bespoke },
    .{ .row = "LIN-01", .shape_tag = "rotate_M8_K2048", .owner = .bespoke },
    .{ .row = "LIN-01", .shape_tag = "rotate_M16_K2048", .owner = .bespoke },
    .{ .row = "LIN-01", .shape_tag = "rotate_M1_K4096", .owner = .bespoke },
    .{ .row = "LIN-01", .shape_tag = "rotate_M8_K4096", .owner = .bespoke },
    .{ .row = "LIN-01", .shape_tag = "rotate_M16_K4096", .owner = .bespoke },
    // LIN-01 Part B: gemvH8PreRotated (16 shapes: 15 .fused_dag at 1.020-1.259x, 1 .bespoke tracked in #601)
    .{ .row = "LIN-01", .shape_tag = "qkvi_b256f_M1", .owner = .fused_dag },
    .{ .row = "LIN-01", .shape_tag = "qkvi_b256f_M8", .owner = .fused_dag },
    .{ .row = "LIN-01", .shape_tag = "qkvi_b256f_M16", .owner = .fused_dag },
    .{ .row = "LIN-01", .shape_tag = "qkvz_b256f_M1", .owner = .fused_dag },
    .{ .row = "LIN-01", .shape_tag = "qkvz_b256f_M8", .owner = .fused_dag },
    .{ .row = "LIN-01", .shape_tag = "qkvz_b256f_M16", .owner = .fused_dag },
    .{ .row = "LIN-01", .shape_tag = "oproj_b256f_M1", .owner = .fused_dag },
    .{ .row = "LIN-01", .shape_tag = "oproj_b256f_M8", .owner = .fused_dag },
    .{ .row = "LIN-01", .shape_tag = "oproj_b256f_M16", .owner = .fused_dag },
    .{ .row = "LIN-01", .shape_tag = "oproj_rf_M1", .owner = .fused_dag },
    .{ .row = "LIN-01", .shape_tag = "oproj_rf_M8", .owner = .fused_dag },
    .{ .row = "LIN-01", .shape_tag = "ple_kv_b256f_M1", .owner = .fused_dag },
    .{ .row = "LIN-01", .shape_tag = "ple_kv_b256f_M8", .owner = .bespoke },
    .{ .row = "LIN-01", .shape_tag = "ple_kv_b256f_M16", .owner = .fused_dag },
    .{ .row = "LIN-01", .shape_tag = "mtp_fc_b256f_M1", .owner = .fused_dag },
    .{ .row = "LIN-01", .shape_tag = "mtp_fc_b256f_M2", .owner = .fused_dag },
    // MOE-06: moeGemvStage1B256 (4 shapes: M1/M8/M32 .fused_dag >= 0.996x; M16 .bespoke per Block D, #601)
    .{ .row = "MOE-06", .shape_tag = "M1", .owner = .fused_dag },
    .{ .row = "MOE-06", .shape_tag = "M8", .owner = .fused_dag },
    .{ .row = "MOE-06", .shape_tag = "M16", .owner = .bespoke },
    .{ .row = "MOE-06", .shape_tag = "M32", .owner = .fused_dag },
    // MOE-15: moeGroupedGemvHint4lB256 (5 shapes: s1 1.11-1.26x .fused_dag; s2 0.87-0.94x .bespoke tracked in #601)
    .{ .row = "MOE-15", .shape_tag = "s1_M4", .owner = .fused_dag },
    .{ .row = "MOE-15", .shape_tag = "s1_M16", .owner = .fused_dag },
    .{ .row = "MOE-15", .shape_tag = "s1_M16_hot", .owner = .fused_dag },
    .{ .row = "MOE-15", .shape_tag = "s2_M4", .owner = .bespoke },
    .{ .row = "MOE-15", .shape_tag = "s2_M16", .owner = .bespoke },
};

pub fn fus2Pr3aOwner(comptime row: []const u8, comptime shape_tag: []const u8) KernelOwner {
    return comptime blk: {
        @setEvalBranchQuota(20_000);
        for (FUS2_PR3A_OWNERSHIP) |e| {
            if (std.mem.eql(u8, e.row, row) and std.mem.eql(u8, e.shape_tag, shape_tag)) {
                break :blk e.owner;
            }
        }
        @compileError("missing FUS-2 PR 3a ownership entry for " ++ row ++ "/" ++ shape_tag);
    };
}

comptime {
    @setEvalBranchQuota(20_000);
    if (FUS2_PR3A_OWNERSHIP.len != 34) @compileError("FUS2_PR3A_OWNERSHIP must cover all 34 shapes");
    for (FUS2_PR3A_OWNERSHIP, 0..) |a, i| {
        for (FUS2_PR3A_OWNERSHIP[i + 1 ..]) |b| {
            if (std.mem.eql(u8, a.row, b.row) and std.mem.eql(u8, a.shape_tag, b.shape_tag)) {
                @compileError("duplicate FUS2_PR3A_OWNERSHIP entry: " ++ a.row ++ "/" ++ a.shape_tag);
            }
        }
    }
}

// Comptime proof (R1): every PR 3a generated candidate MUST resolve to `KernelGroup.qwen4` / `.mlx_safe`
// and elide scalar `Params` (`_metal_has_params == false`).
comptime {
    @setEvalBranchQuota(50_000);
    const ids = [_][]const u8{
        "qwen4_lin01_rotate_k1024",
        "qwen4_lin01_rotate_k2048",
        "qwen4_lin01_rotate_k4096",
        "qwen4_lin01_gemv_qkvi_m1",
        "qwen4_lin01_gemv_qkvi_m8",
        "qwen4_lin01_gemv_qkvi_m16",
        "qwen4_lin01_gemv_qkvz_m1",
        "qwen4_lin01_gemv_qkvz_m8",
        "qwen4_lin01_gemv_qkvz_m16",
        "qwen4_lin01_gemv_oproj_m1",
        "qwen4_lin01_gemv_oproj_m8",
        "qwen4_lin01_gemv_oproj_m16",
        "qwen4_lin01_gemv_oproj_rf_m1",
        "qwen4_lin01_gemv_oproj_rf_m8",
        "qwen4_lin01_gemv_ple_kv_m1",
        "qwen4_lin01_gemv_ple_kv_m8",
        "qwen4_lin01_gemv_ple_kv_m16",
        "qwen4_lin01_gemv_mtp_fc_m1",
        "qwen4_lin01_gemv_mtp_fc_m2",
        "qwen4_moe06_stage1_b256_n1024_k2048_tk8",
        "qwen4_moe15_h4l_s1_n1024_k2048",
        "qwen4_moe15_h4l_s2_n2048_k512_r2",
    };
    for (ids) |rid| {
        if (kg_fusion.graphs.graphGroup(rid) != .qwen4) {
            @compileError("PR 3a candidate graph must have KernelGroup.qwen4: " ++ rid);
        }
    }
    const groups = [_]kg_fusion.contract.KernelGroup{
        fusion_gen.qwen4_lin01_rotate_k1024_metal_group,
        fusion_gen.qwen4_lin01_rotate_k2048_metal_group,
        fusion_gen.qwen4_lin01_rotate_k4096_metal_group,
        fusion_gen.qwen4_lin01_gemv_qkvi_m1_metal_group,
        fusion_gen.qwen4_lin01_gemv_qkvi_m8_metal_group,
        fusion_gen.qwen4_lin01_gemv_qkvi_m16_metal_group,
        fusion_gen.qwen4_lin01_gemv_qkvz_m1_metal_group,
        fusion_gen.qwen4_lin01_gemv_qkvz_m8_metal_group,
        fusion_gen.qwen4_lin01_gemv_qkvz_m16_metal_group,
        fusion_gen.qwen4_lin01_gemv_oproj_m1_metal_group,
        fusion_gen.qwen4_lin01_gemv_oproj_m8_metal_group,
        fusion_gen.qwen4_lin01_gemv_oproj_m16_metal_group,
        fusion_gen.qwen4_lin01_gemv_oproj_rf_m1_metal_group,
        fusion_gen.qwen4_lin01_gemv_oproj_rf_m8_metal_group,
        fusion_gen.qwen4_lin01_gemv_ple_kv_m1_metal_group,
        fusion_gen.qwen4_lin01_gemv_ple_kv_m8_metal_group,
        fusion_gen.qwen4_lin01_gemv_ple_kv_m16_metal_group,
        fusion_gen.qwen4_lin01_gemv_mtp_fc_m1_metal_group,
        fusion_gen.qwen4_lin01_gemv_mtp_fc_m2_metal_group,
        fusion_gen.qwen4_moe06_stage1_b256_n1024_k2048_tk8_metal_group,
        fusion_gen.qwen4_moe15_h4l_s1_n1024_k2048_metal_group,
        fusion_gen.qwen4_moe15_h4l_s2_n2048_k512_r2_metal_group,
    };
    for (groups) |grp| {
        if (grp != .qwen4) @compileError("PR 3a generated candidate must emit KernelGroup.qwen4");
    }
    const modes = [_]qs.MathMode{
        fusion_gen.qwen4_lin01_rotate_k1024_metal_math_mode,
        fusion_gen.qwen4_lin01_rotate_k2048_metal_math_mode,
        fusion_gen.qwen4_lin01_rotate_k4096_metal_math_mode,
        fusion_gen.qwen4_lin01_gemv_qkvi_m1_metal_math_mode,
        fusion_gen.qwen4_lin01_gemv_qkvi_m8_metal_math_mode,
        fusion_gen.qwen4_lin01_gemv_qkvi_m16_metal_math_mode,
        fusion_gen.qwen4_lin01_gemv_qkvz_m1_metal_math_mode,
        fusion_gen.qwen4_lin01_gemv_qkvz_m8_metal_math_mode,
        fusion_gen.qwen4_lin01_gemv_qkvz_m16_metal_math_mode,
        fusion_gen.qwen4_lin01_gemv_oproj_m1_metal_math_mode,
        fusion_gen.qwen4_lin01_gemv_oproj_m8_metal_math_mode,
        fusion_gen.qwen4_lin01_gemv_oproj_m16_metal_math_mode,
        fusion_gen.qwen4_lin01_gemv_oproj_rf_m1_metal_math_mode,
        fusion_gen.qwen4_lin01_gemv_oproj_rf_m8_metal_math_mode,
        fusion_gen.qwen4_lin01_gemv_ple_kv_m1_metal_math_mode,
        fusion_gen.qwen4_lin01_gemv_ple_kv_m8_metal_math_mode,
        fusion_gen.qwen4_lin01_gemv_ple_kv_m16_metal_math_mode,
        fusion_gen.qwen4_lin01_gemv_mtp_fc_m1_metal_math_mode,
        fusion_gen.qwen4_lin01_gemv_mtp_fc_m2_metal_math_mode,
        fusion_gen.qwen4_moe06_stage1_b256_n1024_k2048_tk8_metal_math_mode,
        fusion_gen.qwen4_moe15_h4l_s1_n1024_k2048_metal_math_mode,
        fusion_gen.qwen4_moe15_h4l_s2_n2048_k512_r2_metal_math_mode,
    };
    for (modes) |mm| {
        if (mm != .mlx_safe) @compileError("PR 3a generated candidate must resolve to MathMode.mlx_safe");
    }
    const g = kg_fusion.graphs;
    const params_checks = [_]struct { root: kg_fusion.tree.Root, emitted: bool }{
        .{ .root = g.graph_qwen4_lin01_rotate_k1024.single, .emitted = fusion_gen.qwen4_lin01_rotate_k1024_metal_has_params },
        .{ .root = g.graph_qwen4_lin01_rotate_k2048.single, .emitted = fusion_gen.qwen4_lin01_rotate_k2048_metal_has_params },
        .{ .root = g.graph_qwen4_lin01_rotate_k4096.single, .emitted = fusion_gen.qwen4_lin01_rotate_k4096_metal_has_params },
        .{ .root = g.graph_qwen4_lin01_gemv_qkvi_m1.single, .emitted = fusion_gen.qwen4_lin01_gemv_qkvi_m1_metal_has_params },
        .{ .root = g.graph_qwen4_lin01_gemv_qkvi_m8.single, .emitted = fusion_gen.qwen4_lin01_gemv_qkvi_m8_metal_has_params },
        .{ .root = g.graph_qwen4_lin01_gemv_qkvi_m16.single, .emitted = fusion_gen.qwen4_lin01_gemv_qkvi_m16_metal_has_params },
        .{ .root = g.graph_qwen4_lin01_gemv_qkvz_m1.single, .emitted = fusion_gen.qwen4_lin01_gemv_qkvz_m1_metal_has_params },
        .{ .root = g.graph_qwen4_lin01_gemv_qkvz_m8.single, .emitted = fusion_gen.qwen4_lin01_gemv_qkvz_m8_metal_has_params },
        .{ .root = g.graph_qwen4_lin01_gemv_qkvz_m16.single, .emitted = fusion_gen.qwen4_lin01_gemv_qkvz_m16_metal_has_params },
        .{ .root = g.graph_qwen4_lin01_gemv_oproj_m1.single, .emitted = fusion_gen.qwen4_lin01_gemv_oproj_m1_metal_has_params },
        .{ .root = g.graph_qwen4_lin01_gemv_oproj_m8.single, .emitted = fusion_gen.qwen4_lin01_gemv_oproj_m8_metal_has_params },
        .{ .root = g.graph_qwen4_lin01_gemv_oproj_m16.single, .emitted = fusion_gen.qwen4_lin01_gemv_oproj_m16_metal_has_params },
        .{ .root = g.graph_qwen4_lin01_gemv_oproj_rf_m1.single, .emitted = fusion_gen.qwen4_lin01_gemv_oproj_rf_m1_metal_has_params },
        .{ .root = g.graph_qwen4_lin01_gemv_oproj_rf_m8.single, .emitted = fusion_gen.qwen4_lin01_gemv_oproj_rf_m8_metal_has_params },
        .{ .root = g.graph_qwen4_lin01_gemv_ple_kv_m1.single, .emitted = fusion_gen.qwen4_lin01_gemv_ple_kv_m1_metal_has_params },
        .{ .root = g.graph_qwen4_lin01_gemv_ple_kv_m8.single, .emitted = fusion_gen.qwen4_lin01_gemv_ple_kv_m8_metal_has_params },
        .{ .root = g.graph_qwen4_lin01_gemv_ple_kv_m16.single, .emitted = fusion_gen.qwen4_lin01_gemv_ple_kv_m16_metal_has_params },
        .{ .root = g.graph_qwen4_lin01_gemv_mtp_fc_m1.single, .emitted = fusion_gen.qwen4_lin01_gemv_mtp_fc_m1_metal_has_params },
        .{ .root = g.graph_qwen4_lin01_gemv_mtp_fc_m2.single, .emitted = fusion_gen.qwen4_lin01_gemv_mtp_fc_m2_metal_has_params },
        .{ .root = g.graph_qwen4_moe06_stage1_b256_n1024_k2048_tk8.single, .emitted = fusion_gen.qwen4_moe06_stage1_b256_n1024_k2048_tk8_metal_has_params },
        .{ .root = g.graph_qwen4_moe15_h4l_s1_n1024_k2048.single, .emitted = fusion_gen.qwen4_moe15_h4l_s1_n1024_k2048_metal_has_params },
        .{ .root = g.graph_qwen4_moe15_h4l_s2_n2048_k512_r2.single, .emitted = fusion_gen.qwen4_moe15_h4l_s2_n2048_k512_r2_metal_has_params },
    };
    for (params_checks) |chk| {
        const expected = kg_fusion.params.deriveRootAbiLayout(chk.root, .metal).hasParamsBinding();
        if (chk.emitted != expected) {
            @compileError("PR 3a generated _metal_has_params disagrees with deriveRootAbiLayout().hasParamsBinding()");
        }
        if (chk.emitted) @compileError("PR 3a served-shape candidate must elide Params (zero scalars)");
    }
}

fn fusionBufSlot(comptime root: kg_fusion.tree.Root, comptime name: []const u8) u32 {
    return comptime blk: {
        const abi = kg_fusion.params.deriveRootAbiLayout(root, .metal);
        for (abi.buffers) |b| {
            if (std.mem.eql(u8, b.name, name)) break :blk b.index;
        }
        @compileError("missing fusion buffer binding: " ++ name);
    };
}

fn fusionParamsSlot(comptime root: kg_fusion.tree.Root) u32 {
    const abi = comptime kg_fusion.params.deriveRootAbiLayout(root, .metal);
    return abi.params_buffer_index;
}

fn bindParamsIfRequired(
    comptime root: kg_fusion.tree.Root,
    comptime has_params: bool,
    comptime ParamsT: type,
    enc: *qs.Encoder,
    params_val: ParamsT,
) !void {
    if (comptime has_params) {
        try enc.setValue(ParamsT, &params_val, fusionParamsSlot(root));
    }
}

pub fn launchDagLin01Rotate(
    comptime k_dim: u32,
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    x: qs.Tensor,
    x_rot: qs.Tensor,
    m_rows: u32,
) !void {
    const g = kg_fusion.graphs;
    const spec = comptime switch (k_dim) {
        1024 => .{
            .root = g.graph_qwen4_lin01_rotate_k1024.single,
            .Params = g.Qwen4Lin01RotateK1024Params,
            .fn_name = fusion_gen.qwen4_lin01_rotate_k1024_metal_fn,
            .msl = fusion_gen.qwen4_lin01_rotate_k1024_metal_msl,
            .mode = fusion_gen.qwen4_lin01_rotate_k1024_metal_math_mode,
            .has_params = fusion_gen.qwen4_lin01_rotate_k1024_metal_has_params,
        },
        2048 => .{
            .root = g.graph_qwen4_lin01_rotate_k2048.single,
            .Params = g.Qwen4Lin01RotateK2048Params,
            .fn_name = fusion_gen.qwen4_lin01_rotate_k2048_metal_fn,
            .msl = fusion_gen.qwen4_lin01_rotate_k2048_metal_msl,
            .mode = fusion_gen.qwen4_lin01_rotate_k2048_metal_math_mode,
            .has_params = fusion_gen.qwen4_lin01_rotate_k2048_metal_has_params,
        },
        4096 => .{
            .root = g.graph_qwen4_lin01_rotate_k4096.single,
            .Params = g.Qwen4Lin01RotateK4096Params,
            .fn_name = fusion_gen.qwen4_lin01_rotate_k4096_metal_fn,
            .msl = fusion_gen.qwen4_lin01_rotate_k4096_metal_msl,
            .mode = fusion_gen.qwen4_lin01_rotate_k4096_metal_math_mode,
            .has_params = fusion_gen.qwen4_lin01_rotate_k4096_metal_has_params,
        },
        else => @compileError("unsupported LIN-01 rotate K"),
    };
    const ticket = (try ctl.validateDagKernel(spec.fn_name, &.{x}, &.{x_rot})).ticket();
    const pso = try cache.getOrCompileBundle(dev, .{
        .fn_name_z = spec.fn_name,
        .msl_source = spec.msl,
        .math_mode = spec.mode,
    });
    const tgs_x: u32 = comptime @divExact(k_dim, 1024);
    try enc.bindPipeline(ticket, pso);
    try enc.setTensorReadOnly(x, fusionBufSlot(spec.root, "x"));
    try enc.setTensor(x_rot, fusionBufSlot(spec.root, "x_rot"));
    try bindParamsIfRequired(spec.root, spec.has_params, spec.Params, enc, .{ .qs__empty = 0 });
    try enc.launchThreadgroups(ticket, .{ tgs_x, m_rows, 1 }, .{ 128, 1, 1 });
}

pub fn launchDagLin01Gemv(
    comptime bm: u32,
    comptime n_dim: u32,
    comptime k_dim: u32,
    comptime row_scale: bool,
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    x_rot: qs.Tensor,
    wq: qs.Tensor,
    ws: qs.Tensor,
    y: qs.Tensor,
) !void {
    const g = kg_fusion.graphs;
    const b_blk: u32 = if (row_scale and bm >= 4 and (k_dim % 128 == 0)) 128 else 256;
    const spec = comptime if (!row_scale and n_dim == 9856 and k_dim == 2048 and bm == 1) .{
        .root = g.graph_qwen4_lin01_gemv_qkvi_m1.single,
        .Params = g.Qwen4Lin01GemvQkviM1Params,
        .fn_name = fusion_gen.qwen4_lin01_gemv_qkvi_m1_metal_fn,
        .msl = fusion_gen.qwen4_lin01_gemv_qkvi_m1_metal_msl,
        .mode = fusion_gen.qwen4_lin01_gemv_qkvi_m1_metal_math_mode,
        .has_params = fusion_gen.qwen4_lin01_gemv_qkvi_m1_metal_has_params,
    } else if (!row_scale and n_dim == 9856 and k_dim == 2048 and bm == 8) .{
        .root = g.graph_qwen4_lin01_gemv_qkvi_m8.single,
        .Params = g.Qwen4Lin01GemvQkviM8Params,
        .fn_name = fusion_gen.qwen4_lin01_gemv_qkvi_m8_metal_fn,
        .msl = fusion_gen.qwen4_lin01_gemv_qkvi_m8_metal_msl,
        .mode = fusion_gen.qwen4_lin01_gemv_qkvi_m8_metal_math_mode,
        .has_params = fusion_gen.qwen4_lin01_gemv_qkvi_m8_metal_has_params,
    } else if (!row_scale and n_dim == 9856 and k_dim == 2048 and bm == 16) .{
        .root = g.graph_qwen4_lin01_gemv_qkvi_m16.single,
        .Params = g.Qwen4Lin01GemvQkviM16Params,
        .fn_name = fusion_gen.qwen4_lin01_gemv_qkvi_m16_metal_fn,
        .msl = fusion_gen.qwen4_lin01_gemv_qkvi_m16_metal_msl,
        .mode = fusion_gen.qwen4_lin01_gemv_qkvi_m16_metal_math_mode,
        .has_params = fusion_gen.qwen4_lin01_gemv_qkvi_m16_metal_has_params,
    } else if (!row_scale and n_dim == 12288 and k_dim == 2048 and bm == 1) .{
        .root = g.graph_qwen4_lin01_gemv_qkvz_m1.single,
        .Params = g.Qwen4Lin01GemvQkvzM1Params,
        .fn_name = fusion_gen.qwen4_lin01_gemv_qkvz_m1_metal_fn,
        .msl = fusion_gen.qwen4_lin01_gemv_qkvz_m1_metal_msl,
        .mode = fusion_gen.qwen4_lin01_gemv_qkvz_m1_metal_math_mode,
        .has_params = fusion_gen.qwen4_lin01_gemv_qkvz_m1_metal_has_params,
    } else if (!row_scale and n_dim == 12288 and k_dim == 2048 and bm == 8) .{
        .root = g.graph_qwen4_lin01_gemv_qkvz_m8.single,
        .Params = g.Qwen4Lin01GemvQkvzM8Params,
        .fn_name = fusion_gen.qwen4_lin01_gemv_qkvz_m8_metal_fn,
        .msl = fusion_gen.qwen4_lin01_gemv_qkvz_m8_metal_msl,
        .mode = fusion_gen.qwen4_lin01_gemv_qkvz_m8_metal_math_mode,
        .has_params = fusion_gen.qwen4_lin01_gemv_qkvz_m8_metal_has_params,
    } else if (!row_scale and n_dim == 12288 and k_dim == 2048 and bm == 16) .{
        .root = g.graph_qwen4_lin01_gemv_qkvz_m16.single,
        .Params = g.Qwen4Lin01GemvQkvzM16Params,
        .fn_name = fusion_gen.qwen4_lin01_gemv_qkvz_m16_metal_fn,
        .msl = fusion_gen.qwen4_lin01_gemv_qkvz_m16_metal_msl,
        .mode = fusion_gen.qwen4_lin01_gemv_qkvz_m16_metal_math_mode,
        .has_params = fusion_gen.qwen4_lin01_gemv_qkvz_m16_metal_has_params,
    } else if (!row_scale and n_dim == 2048 and k_dim == 4096 and bm == 1) .{
        .root = g.graph_qwen4_lin01_gemv_oproj_m1.single,
        .Params = g.Qwen4Lin01GemvOprojM1Params,
        .fn_name = fusion_gen.qwen4_lin01_gemv_oproj_m1_metal_fn,
        .msl = fusion_gen.qwen4_lin01_gemv_oproj_m1_metal_msl,
        .mode = fusion_gen.qwen4_lin01_gemv_oproj_m1_metal_math_mode,
        .has_params = fusion_gen.qwen4_lin01_gemv_oproj_m1_metal_has_params,
    } else if (!row_scale and n_dim == 2048 and k_dim == 4096 and bm == 8) .{
        .root = g.graph_qwen4_lin01_gemv_oproj_m8.single,
        .Params = g.Qwen4Lin01GemvOprojM8Params,
        .fn_name = fusion_gen.qwen4_lin01_gemv_oproj_m8_metal_fn,
        .msl = fusion_gen.qwen4_lin01_gemv_oproj_m8_metal_msl,
        .mode = fusion_gen.qwen4_lin01_gemv_oproj_m8_metal_math_mode,
        .has_params = fusion_gen.qwen4_lin01_gemv_oproj_m8_metal_has_params,
    } else if (!row_scale and n_dim == 2048 and k_dim == 4096 and bm == 16) .{
        .root = g.graph_qwen4_lin01_gemv_oproj_m16.single,
        .Params = g.Qwen4Lin01GemvOprojM16Params,
        .fn_name = fusion_gen.qwen4_lin01_gemv_oproj_m16_metal_fn,
        .msl = fusion_gen.qwen4_lin01_gemv_oproj_m16_metal_msl,
        .mode = fusion_gen.qwen4_lin01_gemv_oproj_m16_metal_math_mode,
        .has_params = fusion_gen.qwen4_lin01_gemv_oproj_m16_metal_has_params,
    } else if (row_scale and n_dim == 2048 and k_dim == 4096 and bm == 1) .{
        .root = g.graph_qwen4_lin01_gemv_oproj_rf_m1.single,
        .Params = g.Qwen4Lin01GemvOprojRfM1Params,
        .fn_name = fusion_gen.qwen4_lin01_gemv_oproj_rf_m1_metal_fn,
        .msl = fusion_gen.qwen4_lin01_gemv_oproj_rf_m1_metal_msl,
        .mode = fusion_gen.qwen4_lin01_gemv_oproj_rf_m1_metal_math_mode,
        .has_params = fusion_gen.qwen4_lin01_gemv_oproj_rf_m1_metal_has_params,
    } else if (row_scale and n_dim == 2048 and k_dim == 4096 and bm == 8) .{
        .root = g.graph_qwen4_lin01_gemv_oproj_rf_m8.single,
        .Params = g.Qwen4Lin01GemvOprojRfM8Params,
        .fn_name = fusion_gen.qwen4_lin01_gemv_oproj_rf_m8_metal_fn,
        .msl = fusion_gen.qwen4_lin01_gemv_oproj_rf_m8_metal_msl,
        .mode = fusion_gen.qwen4_lin01_gemv_oproj_rf_m8_metal_math_mode,
        .has_params = fusion_gen.qwen4_lin01_gemv_oproj_rf_m8_metal_has_params,
    } else if (!row_scale and n_dim == 10240 and k_dim == 1024 and bm == 1) .{
        .root = g.graph_qwen4_lin01_gemv_ple_kv_m1.single,
        .Params = g.Qwen4Lin01GemvPleKvM1Params,
        .fn_name = fusion_gen.qwen4_lin01_gemv_ple_kv_m1_metal_fn,
        .msl = fusion_gen.qwen4_lin01_gemv_ple_kv_m1_metal_msl,
        .mode = fusion_gen.qwen4_lin01_gemv_ple_kv_m1_metal_math_mode,
        .has_params = fusion_gen.qwen4_lin01_gemv_ple_kv_m1_metal_has_params,
    } else if (!row_scale and n_dim == 10240 and k_dim == 1024 and bm == 8) .{
        .root = g.graph_qwen4_lin01_gemv_ple_kv_m8.single,
        .Params = g.Qwen4Lin01GemvPleKvM8Params,
        .fn_name = fusion_gen.qwen4_lin01_gemv_ple_kv_m8_metal_fn,
        .msl = fusion_gen.qwen4_lin01_gemv_ple_kv_m8_metal_msl,
        .mode = fusion_gen.qwen4_lin01_gemv_ple_kv_m8_metal_math_mode,
        .has_params = fusion_gen.qwen4_lin01_gemv_ple_kv_m8_metal_has_params,
    } else if (!row_scale and n_dim == 10240 and k_dim == 1024 and bm == 16) .{
        .root = g.graph_qwen4_lin01_gemv_ple_kv_m16.single,
        .Params = g.Qwen4Lin01GemvPleKvM16Params,
        .fn_name = fusion_gen.qwen4_lin01_gemv_ple_kv_m16_metal_fn,
        .msl = fusion_gen.qwen4_lin01_gemv_ple_kv_m16_metal_msl,
        .mode = fusion_gen.qwen4_lin01_gemv_ple_kv_m16_metal_math_mode,
        .has_params = fusion_gen.qwen4_lin01_gemv_ple_kv_m16_metal_has_params,
    } else if (!row_scale and n_dim == 2048 and k_dim == 2048 and bm == 1) .{
        .root = g.graph_qwen4_lin01_gemv_mtp_fc_m1.single,
        .Params = g.Qwen4Lin01GemvMtpFcM1Params,
        .fn_name = fusion_gen.qwen4_lin01_gemv_mtp_fc_m1_metal_fn,
        .msl = fusion_gen.qwen4_lin01_gemv_mtp_fc_m1_metal_msl,
        .mode = fusion_gen.qwen4_lin01_gemv_mtp_fc_m1_metal_math_mode,
        .has_params = fusion_gen.qwen4_lin01_gemv_mtp_fc_m1_metal_has_params,
    } else if (!row_scale and n_dim == 2048 and k_dim == 2048 and bm == 2) .{
        .root = g.graph_qwen4_lin01_gemv_mtp_fc_m2.single,
        .Params = g.Qwen4Lin01GemvMtpFcM2Params,
        .fn_name = fusion_gen.qwen4_lin01_gemv_mtp_fc_m2_metal_fn,
        .msl = fusion_gen.qwen4_lin01_gemv_mtp_fc_m2_metal_msl,
        .mode = fusion_gen.qwen4_lin01_gemv_mtp_fc_m2_metal_math_mode,
        .has_params = fusion_gen.qwen4_lin01_gemv_mtp_fc_m2_metal_has_params,
    } else {
        @compileError("unsupported LIN-01 GEMV served shape");
    };
    const ticket = (try ctl.validateDagKernel(spec.fn_name, &.{ x_rot, wq, ws }, &.{y})).ticket();
    const pso = try cache.getOrCompileBundle(dev, .{
        .fn_name_z = spec.fn_name,
        .msl_source = spec.msl,
        .math_mode = spec.mode,
    });
    const bn: u32 = comptime 4 * @divExact(32, @divExact(b_blk, 16));
    const tgs_x: u32 = comptime (n_dim + bn - 1) / bn;
    try enc.bindPipeline(ticket, pso);
    try enc.setTensorReadOnly(x_rot, fusionBufSlot(spec.root, "x_rot"));
    try enc.setTensorReadOnly(wq, fusionBufSlot(spec.root, "wq"));
    try enc.setTensorReadOnly(ws, fusionBufSlot(spec.root, "ws"));
    try enc.setTensor(y, fusionBufSlot(spec.root, "y"));
    try bindParamsIfRequired(spec.root, spec.has_params, spec.Params, enc, .{ .qs__empty = 0 });
    try enc.launchThreadgroups(ticket, .{ tgs_x, 1, 1 }, .{ 128, 1, 1 });
}

pub fn launchDagMoe06(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    x_rot: qs.Tensor,
    w_gu: qs.Tensor,
    ws_gu: qs.Tensor,
    inds: qs.Tensor,
    y1: qs.Tensor,
    total_pairs: u32,
) !void {
    const g = kg_fusion.graphs;
    const root = g.graph_qwen4_moe06_stage1_b256_n1024_k2048_tk8.single;
    const ticket = (try ctl.validateDagKernel(fusion_gen.qwen4_moe06_stage1_b256_n1024_k2048_tk8_metal_fn, &.{ x_rot, w_gu, ws_gu, inds }, &.{y1})).ticket();
    const pso = try cache.getOrCompileBundle(dev, .{
        .fn_name_z = fusion_gen.qwen4_moe06_stage1_b256_n1024_k2048_tk8_metal_fn,
        .msl_source = fusion_gen.qwen4_moe06_stage1_b256_n1024_k2048_tk8_metal_msl,
        .math_mode = fusion_gen.qwen4_moe06_stage1_b256_n1024_k2048_tk8_metal_math_mode,
    });
    try enc.bindPipeline(ticket, pso);
    try enc.setTensorReadOnly(x_rot, fusionBufSlot(root, "x_rot"));
    try enc.setTensorReadOnly(w_gu, fusionBufSlot(root, "w_gu"));
    try enc.setTensorReadOnly(ws_gu, fusionBufSlot(root, "ws_gu"));
    try enc.setTensorReadOnly(inds, fusionBufSlot(root, "inds"));
    try enc.setTensor(y1, fusionBufSlot(root, "y1"));
    try bindParamsIfRequired(root, fusion_gen.qwen4_moe06_stage1_b256_n1024_k2048_tk8_metal_has_params, g.Qwen4Moe06Stage1B256Params, enc, .{ .qs__empty = 0 });
    try enc.launchThreadgroups(ticket, .{ 128, total_pairs, 1 }, .{ 256, 1, 1 });
}

pub fn launchDagMoe15(
    comptime is_s1: bool,
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    x_rot: qs.Tensor,
    w: qs.Tensor,
    ms: qs.Tensor,
    ws: qs.Tensor,
    active_exp: qs.Tensor,
    exp_off: qs.Tensor,
    num_active: qs.Tensor,
    sorted_pair: qs.Tensor,
    scores: qs.Tensor,
    y: qs.Tensor,
    max_u: u32,
) !void {
    const g = kg_fusion.graphs;
    if (comptime is_s1) {
        const root = g.graph_qwen4_moe15_h4l_s1_n1024_k2048.single;
        const ticket = (try ctl.validateDagKernel(fusion_gen.qwen4_moe15_h4l_s1_n1024_k2048_metal_fn, &.{ x_rot, w, ms, ws, active_exp, exp_off, num_active, sorted_pair }, &.{y})).ticket();
        const pso = try cache.getOrCompileBundle(dev, .{
            .fn_name_z = fusion_gen.qwen4_moe15_h4l_s1_n1024_k2048_metal_fn,
            .msl_source = fusion_gen.qwen4_moe15_h4l_s1_n1024_k2048_metal_msl,
            .math_mode = fusion_gen.qwen4_moe15_h4l_s1_n1024_k2048_metal_math_mode,
        });
        try enc.bindPipeline(ticket, pso);
        try enc.setTensorReadOnly(x_rot, fusionBufSlot(root, "x_rot"));
        try enc.setTensorReadOnly(w, fusionBufSlot(root, "w"));
        try enc.setTensorReadOnly(ms, fusionBufSlot(root, "ms"));
        try enc.setTensorReadOnly(ws, fusionBufSlot(root, "ws"));
        try enc.setTensorReadOnly(active_exp, fusionBufSlot(root, "active_exp"));
        try enc.setTensorReadOnly(exp_off, fusionBufSlot(root, "exp_off"));
        try enc.setTensorReadOnly(num_active, fusionBufSlot(root, "num_active"));
        try enc.setTensorReadOnly(sorted_pair, fusionBufSlot(root, "sorted_pair"));
        try enc.setTensor(y, fusionBufSlot(root, "y"));
        try bindParamsIfRequired(root, fusion_gen.qwen4_moe15_h4l_s1_n1024_k2048_metal_has_params, g.Qwen4Moe15H4lS1Params, enc, .{ .qs__empty = 0 });
        try enc.launchThreadgroups(ticket, .{ 1, 64, max_u }, .{ 32, 8, 1 });
    } else {
        const root = g.graph_qwen4_moe15_h4l_s2_n2048_k512_r2.single;
        const ticket = (try ctl.validateDagKernel(fusion_gen.qwen4_moe15_h4l_s2_n2048_k512_r2_metal_fn, &.{ x_rot, w, ms, ws, active_exp, exp_off, num_active, sorted_pair, scores }, &.{y})).ticket();
        const pso = try cache.getOrCompileBundle(dev, .{
            .fn_name_z = fusion_gen.qwen4_moe15_h4l_s2_n2048_k512_r2_metal_fn,
            .msl_source = fusion_gen.qwen4_moe15_h4l_s2_n2048_k512_r2_metal_msl,
            .math_mode = fusion_gen.qwen4_moe15_h4l_s2_n2048_k512_r2_metal_math_mode,
        });
        try enc.bindPipeline(ticket, pso);
        try enc.setTensorReadOnly(x_rot, fusionBufSlot(root, "x_rot"));
        try enc.setTensorReadOnly(w, fusionBufSlot(root, "w"));
        try enc.setTensorReadOnly(ms, fusionBufSlot(root, "ms"));
        try enc.setTensorReadOnly(ws, fusionBufSlot(root, "ws"));
        try enc.setTensorReadOnly(active_exp, fusionBufSlot(root, "active_exp"));
        try enc.setTensorReadOnly(exp_off, fusionBufSlot(root, "exp_off"));
        try enc.setTensorReadOnly(num_active, fusionBufSlot(root, "num_active"));
        try enc.setTensorReadOnly(sorted_pair, fusionBufSlot(root, "sorted_pair"));
        try enc.setTensorReadOnly(scores, fusionBufSlot(root, "scores"));
        try enc.setTensor(y, fusionBufSlot(root, "y"));
        try bindParamsIfRequired(root, fusion_gen.qwen4_moe15_h4l_s2_n2048_k512_r2_metal_has_params, g.Qwen4Moe15H4lS2Params, enc, .{ .qs__empty = 0 });
        try enc.launchThreadgroups(ticket, .{ 1, 64, max_u }, .{ 32, 8, 1 });
    }
}

test "qwen4_fus_unit: FUS2_PR3A_OWNERSHIP partitions all 34 shapes cleanly" {
    const expected_bespoke = [_]struct { row: []const u8, shape_tag: []const u8 }{
        .{ .row = "LIN-01", .shape_tag = "rotate_M1_K1024" },
        .{ .row = "LIN-01", .shape_tag = "rotate_M8_K1024" },
        .{ .row = "LIN-01", .shape_tag = "rotate_M16_K1024" },
        .{ .row = "LIN-01", .shape_tag = "rotate_M1_K2048" },
        .{ .row = "LIN-01", .shape_tag = "rotate_M8_K2048" },
        .{ .row = "LIN-01", .shape_tag = "rotate_M16_K2048" },
        .{ .row = "LIN-01", .shape_tag = "rotate_M1_K4096" },
        .{ .row = "LIN-01", .shape_tag = "rotate_M8_K4096" },
        .{ .row = "LIN-01", .shape_tag = "rotate_M16_K4096" },
        .{ .row = "LIN-01", .shape_tag = "ple_kv_b256f_M8" },
        .{ .row = "MOE-06", .shape_tag = "M16" },
        .{ .row = "MOE-15", .shape_tag = "s2_M4" },
        .{ .row = "MOE-15", .shape_tag = "s2_M16" },
    };
    var fused: usize = 0;
    var bespoke: usize = 0;
    for (FUS2_PR3A_OWNERSHIP) |e| {
        var in_expected_bespoke = false;
        for (expected_bespoke) |eb| {
            if (std.mem.eql(u8, e.row, eb.row) and std.mem.eql(u8, e.shape_tag, eb.shape_tag)) {
                in_expected_bespoke = true;
                break;
            }
        }
        switch (e.owner) {
            .fused_dag => {
                try std.testing.expect(!in_expected_bespoke);
                fused += 1;
            },
            .bespoke => {
                try std.testing.expect(in_expected_bespoke);
                bespoke += 1;
            },
        }
    }
    try std.testing.expectEqual(@as(usize, 21), fused);
    try std.testing.expectEqual(@as(usize, 13), bespoke);
}
