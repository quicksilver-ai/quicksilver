// SPDX-License-Identifier: Apache-2.0
//! FUS-2 PR 2 generated DAG fusion candidates & comptime single-owner dispatch table
//! (`MOE-19`, `HEAD-04`, `KIT-02`, `SMP-05`, `SMP-06`, `SMP-07`).
//!
//! Every candidate graph resolves to `KernelGroup.qwen4` -> `MathMode.mlx_safe` via the
//! single-owner `contract.pipelineMathMode` table (zero per-kernel pragmas, zero runtime
//! fallback between owners).

const std = @import("std");
const qs = @import("quicksilver");
const kg_fusion = @import("quickgroup_fusion");
const attn_graphs = @import("attn_graphs");
const fusion_gen = @import("qs_fusion_generated");
const ctl = @import("controls.zig");

pub const KernelOwner = enum {
    fused_dag,
    bespoke,
};

pub const Fus2Pr2OwnershipEntry = struct {
    row: []const u8,
    shape_tag: []const u8,
    owner: KernelOwner,
};

// Comptime single-owner table for all 20 shapes (40 parity pairs) across the 6 PR 2 rows.
// Any shape whose 3-run A B B A median on Apple Silicon falls below 0.99 moves to `.bespoke`
// with zero runtime fallback.
pub const FUS2_PR2_OWNERSHIP = [_]Fus2Pr2OwnershipEntry{
    // MOE-19 (3 shapes)
    .{ .row = "MOE-19", .shape_tag = "gate_up", .owner = .fused_dag },
    .{ .row = "MOE-19", .shape_tag = "down", .owner = .fused_dag },
    .{ .row = "MOE-19", .shape_tag = "tail", .owner = .fused_dag },
    // HEAD-04 (2 shapes)
    .{ .row = "HEAD-04", .shape_tag = "q2_g64", .owner = .fused_dag },
    .{ .row = "HEAD-04", .shape_tag = "q4_g64", .owner = .fused_dag },
    // KIT-02 (3 shapes)
    .{ .row = "KIT-02", .shape_tag = "T1", .owner = .fused_dag },
    .{ .row = "KIT-02", .shape_tag = "T8", .owner = .fused_dag },
    .{ .row = "KIT-02", .shape_tag = "T16", .owner = .fused_dag },
    // SMP-05 (5 shapes; bf16_W1_M0 stays bespoke after 3-run A B B A median 0.9883 on wide)
    .{ .row = "SMP-05", .shape_tag = "bf16_W1_M0", .owner = .bespoke },
    .{ .row = "SMP-05", .shape_tag = "bf16_W8_M1", .owner = .fused_dag },
    .{ .row = "SMP-05", .shape_tag = "f32_W1_M0", .owner = .fused_dag },
    .{ .row = "SMP-05", .shape_tag = "f32_W8_M1", .owner = .fused_dag },
    .{ .row = "SMP-05", .shape_tag = "bf16_B2_W8_M1", .owner = .fused_dag },
    // SMP-06 (3 shapes)
    .{ .row = "SMP-06", .shape_tag = "W1_D0", .owner = .fused_dag },
    .{ .row = "SMP-06", .shape_tag = "W8_D1", .owner = .fused_dag },
    .{ .row = "SMP-06", .shape_tag = "B2_W8_D1", .owner = .fused_dag },
    // SMP-07 (4 shapes)
    .{ .row = "SMP-07", .shape_tag = "bf16_W1_M0", .owner = .fused_dag },
    .{ .row = "SMP-07", .shape_tag = "bf16_W8_M1", .owner = .fused_dag },
    .{ .row = "SMP-07", .shape_tag = "f32_W8_M1", .owner = .fused_dag },
    .{ .row = "SMP-07", .shape_tag = "bf16_B2_W8_M1", .owner = .fused_dag },
};

pub fn fus2Pr2Owner(comptime row: []const u8, comptime shape_tag: []const u8) KernelOwner {
    return comptime blk: {
        @setEvalBranchQuota(10_000);
        for (FUS2_PR2_OWNERSHIP) |e| {
            if (std.mem.eql(u8, e.row, row) and std.mem.eql(u8, e.shape_tag, shape_tag)) {
                break :blk e.owner;
            }
        }
        @compileError("missing FUS-2 PR 2 ownership entry for " ++ row ++ "/" ++ shape_tag);
    };
}

comptime {
    if (FUS2_PR2_OWNERSHIP.len != 20) @compileError("FUS2_PR2_OWNERSHIP must cover all 20 shapes");
    for (FUS2_PR2_OWNERSHIP, 0..) |a, i| {
        for (FUS2_PR2_OWNERSHIP[i + 1 ..]) |b| {
            if (std.mem.eql(u8, a.row, b.row) and std.mem.eql(u8, a.shape_tag, b.shape_tag)) {
                @compileError("duplicate FUS2_PR2_OWNERSHIP entry: " ++ a.row ++ "/" ++ a.shape_tag);
            }
        }
    }
}

// Comptime proof (R1): every PR 2 generated candidate MUST resolve to `KernelGroup.qwen4` / `.mlx_safe`.
comptime {
    if (attn_graphs.graphGroup("qwen4_kit02_kv_pair_append_d256") != .qwen4) {
        @compileError("PR 2 candidate graph must have KernelGroup.qwen4: qwen4_kit02_kv_pair_append_d256");
    }
    const ids = [_][]const u8{
        "qwen4_moe19_unpack_hint4l_g16_v4_3",
        "qwen4_head04_hint8_to_q2_g64_k2048",
        "qwen4_head04_hint8_to_q4_g64_k2048",
        "qwen4_smp05_bf16_w1_m0",
        "qwen4_smp05_bf16_w8_m1",
        "qwen4_smp05_f32_w1_m0",
        "qwen4_smp05_f32_w8_m1",
        "qwen4_smp06_w1_d0",
        "qwen4_smp06_w8_d1",
        "qwen4_smp07_bf16_w1_m0",
        "qwen4_smp07_bf16_w8_m1",
        "qwen4_smp07_f32_w8_m1",
    };
    for (ids) |rid| {
        if (kg_fusion.graphs.graphGroup(rid) != .qwen4) {
            @compileError("PR 2 candidate graph must have KernelGroup.qwen4: " ++ rid);
        }
    }
    const groups = [_]kg_fusion.contract.KernelGroup{
        fusion_gen.qwen4_kit02_kv_pair_append_d256_metal_group,
        fusion_gen.qwen4_moe19_unpack_hint4l_g16_v4_3_metal_group,
        fusion_gen.qwen4_head04_hint8_to_q2_g64_k2048_metal_group,
        fusion_gen.qwen4_head04_hint8_to_q4_g64_k2048_metal_group,
        fusion_gen.qwen4_smp05_bf16_w1_m0_metal_group,
        fusion_gen.qwen4_smp05_bf16_w8_m1_metal_group,
        fusion_gen.qwen4_smp05_f32_w1_m0_metal_group,
        fusion_gen.qwen4_smp05_f32_w8_m1_metal_group,
        fusion_gen.qwen4_smp06_w1_d0_metal_group,
        fusion_gen.qwen4_smp06_w8_d1_metal_group,
        fusion_gen.qwen4_smp07_bf16_w1_m0_metal_group,
        fusion_gen.qwen4_smp07_bf16_w8_m1_metal_group,
        fusion_gen.qwen4_smp07_f32_w8_m1_metal_group,
    };
    for (groups) |grp| {
        if (grp != .qwen4) @compileError("PR 2 generated candidate must emit KernelGroup.qwen4");
    }
    const modes = [_]qs.MathMode{
        fusion_gen.qwen4_kit02_kv_pair_append_d256_metal_math_mode,
        fusion_gen.qwen4_moe19_unpack_hint4l_g16_v4_3_metal_math_mode,
        fusion_gen.qwen4_head04_hint8_to_q2_g64_k2048_metal_math_mode,
        fusion_gen.qwen4_head04_hint8_to_q4_g64_k2048_metal_math_mode,
        fusion_gen.qwen4_smp05_bf16_w1_m0_metal_math_mode,
        fusion_gen.qwen4_smp05_bf16_w8_m1_metal_math_mode,
        fusion_gen.qwen4_smp05_f32_w1_m0_metal_math_mode,
        fusion_gen.qwen4_smp05_f32_w8_m1_metal_math_mode,
        fusion_gen.qwen4_smp06_w1_d0_metal_math_mode,
        fusion_gen.qwen4_smp06_w8_d1_metal_math_mode,
        fusion_gen.qwen4_smp07_bf16_w1_m0_metal_math_mode,
        fusion_gen.qwen4_smp07_bf16_w8_m1_metal_math_mode,
        fusion_gen.qwen4_smp07_f32_w8_m1_metal_math_mode,
    };
    for (modes) |mm| {
        if (mm != .mlx_safe) @compileError("PR 2 generated candidate must resolve to MathMode.mlx_safe");
    }
    const g = kg_fusion.graphs;
    const params_checks = [_]struct { root: kg_fusion.tree.Root, emitted: bool }{
        .{ .root = attn_graphs.graph_qwen4_kit02_kv_pair_append_d256.single, .emitted = fusion_gen.qwen4_kit02_kv_pair_append_d256_metal_has_params },
        .{ .root = g.graph_qwen4_moe19_unpack_hint4l_g16_v4_3.single, .emitted = fusion_gen.qwen4_moe19_unpack_hint4l_g16_v4_3_metal_has_params },
        .{ .root = g.graph_qwen4_head04_hint8_to_q2_g64_k2048.single, .emitted = fusion_gen.qwen4_head04_hint8_to_q2_g64_k2048_metal_has_params },
        .{ .root = g.graph_qwen4_head04_hint8_to_q4_g64_k2048.single, .emitted = fusion_gen.qwen4_head04_hint8_to_q4_g64_k2048_metal_has_params },
        .{ .root = g.graph_qwen4_smp05_bf16_w1_m0.single, .emitted = fusion_gen.qwen4_smp05_bf16_w1_m0_metal_has_params },
        .{ .root = g.graph_qwen4_smp05_bf16_w8_m1.single, .emitted = fusion_gen.qwen4_smp05_bf16_w8_m1_metal_has_params },
        .{ .root = g.graph_qwen4_smp05_f32_w1_m0.single, .emitted = fusion_gen.qwen4_smp05_f32_w1_m0_metal_has_params },
        .{ .root = g.graph_qwen4_smp05_f32_w8_m1.single, .emitted = fusion_gen.qwen4_smp05_f32_w8_m1_metal_has_params },
        .{ .root = g.graph_qwen4_smp06_w1_d0.single, .emitted = fusion_gen.qwen4_smp06_w1_d0_metal_has_params },
        .{ .root = g.graph_qwen4_smp06_w8_d1.single, .emitted = fusion_gen.qwen4_smp06_w8_d1_metal_has_params },
        .{ .root = g.graph_qwen4_smp07_bf16_w1_m0.single, .emitted = fusion_gen.qwen4_smp07_bf16_w1_m0_metal_has_params },
        .{ .root = g.graph_qwen4_smp07_bf16_w8_m1.single, .emitted = fusion_gen.qwen4_smp07_bf16_w8_m1_metal_has_params },
        .{ .root = g.graph_qwen4_smp07_f32_w8_m1.single, .emitted = fusion_gen.qwen4_smp07_f32_w8_m1_metal_has_params },
    };
    for (params_checks) |chk| {
        const expected = kg_fusion.params.deriveRootAbiLayout(chk.root, .metal).hasParamsBinding();
        if (chk.emitted != expected) {
            @compileError("PR 2 generated _metal_has_params disagrees with deriveRootAbiLayout().hasParamsBinding()");
        }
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

pub fn launchDagKit02(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    k_new: qs.Tensor,
    v_new: qs.Tensor,
    k_cache: qs.Tensor,
    v_cache: qs.Tensor,
    bh_cnt: u32,
    new_len: u32,
    cap: u32,
    seq_off: u32,
) !void {
    const g = kg_fusion.graphs;
    const root = attn_graphs.graph_qwen4_kit02_kv_pair_append_d256.single;
    const ticket = (try ctl.validateDagKernel(fusion_gen.qwen4_kit02_kv_pair_append_d256_metal_fn, &.{ k_new, v_new }, &.{ k_cache, v_cache })).ticket();
    const pso = try cache.getOrCompileBundle(dev, .{
        .fn_name_z = fusion_gen.qwen4_kit02_kv_pair_append_d256_metal_fn,
        .msl_source = fusion_gen.qwen4_kit02_kv_pair_append_d256_metal_msl,
        .math_mode = fusion_gen.qwen4_kit02_kv_pair_append_d256_metal_math_mode,
    });
    const params: g.Qwen4Kit02KvPairAppendD256Params = .{
        .bh_cnt = bh_cnt,
        .new_len = new_len,
        .cap = cap,
        .seq_off = seq_off,
    };
    const total_v4: u32 = bh_cnt * new_len * 32;
    const ntgs: u32 = (total_v4 + 255) / 256;
    try enc.bindPipeline(ticket, pso);
    try enc.setTensorReadOnly(k_new, fusionBufSlot(root, "k_new"));
    try enc.setTensorReadOnly(v_new, fusionBufSlot(root, "v_new"));
    try enc.setTensor(k_cache, fusionBufSlot(root, "k_cache"));
    try enc.setTensor(v_cache, fusionBufSlot(root, "v_cache"));
    try bindParamsIfRequired(root, fusion_gen.qwen4_kit02_kv_pair_append_d256_metal_has_params, attn_graphs.Qwen4Kit02KvPairAppendD256Params, enc, params);
    try enc.launchThreadgroups(ticket, .{ ntgs, 1, 1 }, .{ 256, 1, 1 });
}

pub fn launchDagMoe19(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    w: qs.Tensor,
    ms: qs.Tensor,
    out_i8: qs.Tensor,
    e: u32,
    n: u32,
    k: u32,
) !void {
    const g = kg_fusion.graphs;
    const root = g.graph_qwen4_moe19_unpack_hint4l_g16_v4_3.single;
    const ticket = (try ctl.validateDagKernel(fusion_gen.qwen4_moe19_unpack_hint4l_g16_v4_3_metal_fn, &.{ w, ms }, &.{out_i8})).ticket();
    const pso = try cache.getOrCompileBundle(dev, .{
        .fn_name_z = fusion_gen.qwen4_moe19_unpack_hint4l_g16_v4_3_metal_fn,
        .msl_source = fusion_gen.qwen4_moe19_unpack_hint4l_g16_v4_3_metal_msl,
        .math_mode = fusion_gen.qwen4_moe19_unpack_hint4l_g16_v4_3_metal_math_mode,
    });
    const total_chunks16: u32 = e * n * (k / 16);
    const chunks_per_tg: u32 = 256 * 32;
    const ntgs: u32 = (total_chunks16 + chunks_per_tg - 1) / chunks_per_tg;
    const params: g.Qwen4Moe19UnpackHint4lG16V43Params = .{ .total_chunks16 = total_chunks16 };
    try enc.bindPipeline(ticket, pso);
    try enc.setTensorReadOnly(w, fusionBufSlot(root, "w_packed"));
    try enc.setTensorReadOnly(ms, fusionBufSlot(root, "mscales"));
    try enc.setTensor(out_i8, fusionBufSlot(root, "q_out"));
    try bindParamsIfRequired(root, fusion_gen.qwen4_moe19_unpack_hint4l_g16_v4_3_metal_has_params, g.Qwen4Moe19UnpackHint4lG16V43Params, enc, params);
    try enc.launchThreadgroups(ticket, .{ ntgs, 1, 1 }, .{ 256, 1, 1 });
}

pub fn launchDagHead04Q2(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    wq: qs.Tensor,
    ws: qs.Tensor,
    wq_q2: qs.Tensor,
    ws_q2: qs.Tensor,
    wb_q2: qs.Tensor,
    n: u32,
    k: u32,
) !void {
    const g = kg_fusion.graphs;
    const root = g.graph_qwen4_head04_hint8_to_q2_g64_k2048.single;
    const ticket = (try ctl.validateDagKernel(fusion_gen.qwen4_head04_hint8_to_q2_g64_k2048_metal_fn, &.{ wq, ws }, &.{ ws_q2, wb_q2, wq_q2 })).ticket();
    const pso = try cache.getOrCompileBundle(dev, .{
        .fn_name_z = fusion_gen.qwen4_head04_hint8_to_q2_g64_k2048_metal_fn,
        .msl_source = fusion_gen.qwen4_head04_hint8_to_q2_g64_k2048_metal_msl,
        .math_mode = fusion_gen.qwen4_head04_hint8_to_q2_g64_k2048_metal_math_mode,
    });
    const total_g: u32 = n * (k / 64);
    const ntgs: u32 = (total_g + 255) / 256;
    const params: g.Qwen4Head04Hint8ToQ2G64K2048Params = .{ .n_dim = n, .k_dim = k };
    try enc.bindPipeline(ticket, pso);
    try enc.setTensorReadOnly(wq, fusionBufSlot(root, "w_q"));
    try enc.setTensorReadOnly(ws, fusionBufSlot(root, "w_s"));
    try enc.setTensor(ws_q2, fusionBufSlot(root, "ws_q2"));
    try enc.setTensor(wb_q2, fusionBufSlot(root, "wb_q2"));
    try enc.setTensor(wq_q2, fusionBufSlot(root, "wq_q2"));
    try bindParamsIfRequired(root, fusion_gen.qwen4_head04_hint8_to_q2_g64_k2048_metal_has_params, g.Qwen4Head04Hint8ToQ2G64K2048Params, enc, params);
    try enc.launchThreadgroups(ticket, .{ ntgs, 1, 1 }, .{ 256, 1, 1 });
}

pub fn launchDagHead04Q4(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    wq: qs.Tensor,
    ws: qs.Tensor,
    wq_q4: qs.Tensor,
    ws_q4: qs.Tensor,
    n: u32,
    k: u32,
) !void {
    const g = kg_fusion.graphs;
    const root = g.graph_qwen4_head04_hint8_to_q4_g64_k2048.single;
    const ticket = (try ctl.validateDagKernel(fusion_gen.qwen4_head04_hint8_to_q4_g64_k2048_metal_fn, &.{ wq, ws }, &.{ ws_q4, wq_q4 })).ticket();
    const pso = try cache.getOrCompileBundle(dev, .{
        .fn_name_z = fusion_gen.qwen4_head04_hint8_to_q4_g64_k2048_metal_fn,
        .msl_source = fusion_gen.qwen4_head04_hint8_to_q4_g64_k2048_metal_msl,
        .math_mode = fusion_gen.qwen4_head04_hint8_to_q4_g64_k2048_metal_math_mode,
    });
    const total_g: u32 = n * (k / 64);
    const ntgs: u32 = (total_g + 255) / 256;
    const params: g.Qwen4Head04Hint8ToQ4G64K2048Params = .{ .n_dim = n, .k_dim = k };
    try enc.bindPipeline(ticket, pso);
    try enc.setTensorReadOnly(wq, fusionBufSlot(root, "w_q"));
    try enc.setTensorReadOnly(ws, fusionBufSlot(root, "w_s"));
    try enc.setTensor(ws_q4, fusionBufSlot(root, "ws_q4"));
    try enc.setTensor(wq_q4, fusionBufSlot(root, "wq_q4"));
    try bindParamsIfRequired(root, fusion_gen.qwen4_head04_hint8_to_q4_g64_k2048_metal_has_params, g.Qwen4Head04Hint8ToQ4G64K2048Params, enc, params);
    try enc.launchThreadgroups(ticket, .{ ntgs, 1, 1 }, .{ 256, 1, 1 });
}

pub fn launchDagSmp05(
    comptime is_bf16: bool,
    comptime use_mask: bool,
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    logits: qs.Tensor,
    suppress: qs.Tensor,
    lparams: qs.Tensor,
    shard_vals: qs.Tensor,
    shard_ids: qs.Tensor,
    rows: u32,
    shards: u32,
) !void {
    const g = kg_fusion.graphs;
    const spec = comptime if (is_bf16 and !use_mask) .{
        .root = g.graph_qwen4_smp05_bf16_w1_m0.single,
        .Params = g.Qwen4Smp05Bf16W1M0Params,
        .fn_name = fusion_gen.qwen4_smp05_bf16_w1_m0_metal_fn,
        .msl = fusion_gen.qwen4_smp05_bf16_w1_m0_metal_msl,
        .mode = fusion_gen.qwen4_smp05_bf16_w1_m0_metal_math_mode,
        .has_params = fusion_gen.qwen4_smp05_bf16_w1_m0_metal_has_params,
    } else if (is_bf16 and use_mask) .{
        .root = g.graph_qwen4_smp05_bf16_w8_m1.single,
        .Params = g.Qwen4Smp05Bf16W8M1Params,
        .fn_name = fusion_gen.qwen4_smp05_bf16_w8_m1_metal_fn,
        .msl = fusion_gen.qwen4_smp05_bf16_w8_m1_metal_msl,
        .mode = fusion_gen.qwen4_smp05_bf16_w8_m1_metal_math_mode,
        .has_params = fusion_gen.qwen4_smp05_bf16_w8_m1_metal_has_params,
    } else if (!is_bf16 and !use_mask) .{
        .root = g.graph_qwen4_smp05_f32_w1_m0.single,
        .Params = g.Qwen4Smp05F32W1M0Params,
        .fn_name = fusion_gen.qwen4_smp05_f32_w1_m0_metal_fn,
        .msl = fusion_gen.qwen4_smp05_f32_w1_m0_metal_msl,
        .mode = fusion_gen.qwen4_smp05_f32_w1_m0_metal_math_mode,
        .has_params = fusion_gen.qwen4_smp05_f32_w1_m0_metal_has_params,
    } else .{
        .root = g.graph_qwen4_smp05_f32_w8_m1.single,
        .Params = g.Qwen4Smp05F32W8M1Params,
        .fn_name = fusion_gen.qwen4_smp05_f32_w8_m1_metal_fn,
        .msl = fusion_gen.qwen4_smp05_f32_w8_m1_metal_msl,
        .mode = fusion_gen.qwen4_smp05_f32_w8_m1_metal_math_mode,
        .has_params = fusion_gen.qwen4_smp05_f32_w8_m1_metal_has_params,
    };
    const ticket = (try ctl.validateDagKernel(spec.fn_name, &.{ logits, suppress, lparams }, &.{ shard_vals, shard_ids })).ticket();
    const pso = try cache.getOrCompileBundle(dev, .{
        .fn_name_z = spec.fn_name,
        .msl_source = spec.msl,
        .math_mode = spec.mode,
    });
    try enc.bindPipeline(ticket, pso);
    try enc.setTensorReadOnly(logits, fusionBufSlot(spec.root, "logits"));
    try enc.setTensorReadOnly(suppress, fusionBufSlot(spec.root, "suppress"));
    try enc.setTensorReadOnly(lparams, fusionBufSlot(spec.root, "lparams"));
    try enc.setTensor(shard_vals, fusionBufSlot(spec.root, "shard_vals"));
    try enc.setTensor(shard_ids, fusionBufSlot(spec.root, "shard_ids"));
    try bindParamsIfRequired(spec.root, spec.has_params, spec.Params, enc, .{ .qs__empty = 0 });
    try enc.launchThreadgroups(ticket, .{ shards, rows, 1 }, .{ 256, 1, 1 });
}

pub fn launchDagSmp06(
    comptime has_draft: bool,
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    shard_vals: qs.Tensor,
    shard_ids: qs.Tensor,
    lparams: qs.Tensor,
    draft_toks: qs.Tensor,
    topk_ids: qs.Tensor,
    topk_probs: qs.Tensor,
    accept_p: qs.Tensor,
    rows: u32,
) !void {
    const g = kg_fusion.graphs;
    const spec = comptime if (!has_draft) .{
        .root = g.graph_qwen4_smp06_w1_d0.single,
        .Params = g.Qwen4Smp06W1D0Params,
        .fn_name = fusion_gen.qwen4_smp06_w1_d0_metal_fn,
        .msl = fusion_gen.qwen4_smp06_w1_d0_metal_msl,
        .mode = fusion_gen.qwen4_smp06_w1_d0_metal_math_mode,
        .has_params = fusion_gen.qwen4_smp06_w1_d0_metal_has_params,
    } else .{
        .root = g.graph_qwen4_smp06_w8_d1.single,
        .Params = g.Qwen4Smp06W8D1Params,
        .fn_name = fusion_gen.qwen4_smp06_w8_d1_metal_fn,
        .msl = fusion_gen.qwen4_smp06_w8_d1_metal_msl,
        .mode = fusion_gen.qwen4_smp06_w8_d1_metal_math_mode,
        .has_params = fusion_gen.qwen4_smp06_w8_d1_metal_has_params,
    };
    const ticket = (try ctl.validateDagKernel(spec.fn_name, &.{ shard_vals, shard_ids, lparams, draft_toks }, &.{ topk_probs, accept_p, topk_ids })).ticket();
    const pso = try cache.getOrCompileBundle(dev, .{
        .fn_name_z = spec.fn_name,
        .msl_source = spec.msl,
        .math_mode = spec.mode,
    });
    try enc.bindPipeline(ticket, pso);
    try enc.setTensorReadOnly(shard_vals, fusionBufSlot(spec.root, "shard_vals"));
    try enc.setTensorReadOnly(shard_ids, fusionBufSlot(spec.root, "shard_ids"));
    try enc.setTensorReadOnly(lparams, fusionBufSlot(spec.root, "lparams"));
    try enc.setTensorReadOnly(draft_toks, fusionBufSlot(spec.root, "draft_toks"));
    try enc.setTensor(topk_probs, fusionBufSlot(spec.root, "topk_probs"));
    try enc.setTensor(accept_p, fusionBufSlot(spec.root, "accept_p"));
    try enc.setTensor(topk_ids, fusionBufSlot(spec.root, "topk_ids"));
    try bindParamsIfRequired(spec.root, spec.has_params, spec.Params, enc, .{ .qs__empty = 0 });
    try enc.launchThreadgroups(ticket, .{ 1, rows, 1 }, .{ 256, 1, 1 });
}

pub fn launchDagSmp07(
    comptime is_bf16: bool,
    comptime use_mask: bool,
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    logits: qs.Tensor,
    suppress: qs.Tensor,
    lparams: qs.Tensor,
    pmass: qs.Tensor,
    rows: u32,
    shards: u32,
) !void {
    const g = kg_fusion.graphs;
    const spec = comptime if (is_bf16 and !use_mask) .{
        .root = g.graph_qwen4_smp07_bf16_w1_m0.single,
        .Params = g.Qwen4Smp07Bf16W1M0Params,
        .fn_name = fusion_gen.qwen4_smp07_bf16_w1_m0_metal_fn,
        .msl = fusion_gen.qwen4_smp07_bf16_w1_m0_metal_msl,
        .mode = fusion_gen.qwen4_smp07_bf16_w1_m0_metal_math_mode,
        .has_params = fusion_gen.qwen4_smp07_bf16_w1_m0_metal_has_params,
    } else if (is_bf16 and use_mask) .{
        .root = g.graph_qwen4_smp07_bf16_w8_m1.single,
        .Params = g.Qwen4Smp07Bf16W8M1Params,
        .fn_name = fusion_gen.qwen4_smp07_bf16_w8_m1_metal_fn,
        .msl = fusion_gen.qwen4_smp07_bf16_w8_m1_metal_msl,
        .mode = fusion_gen.qwen4_smp07_bf16_w8_m1_metal_math_mode,
        .has_params = fusion_gen.qwen4_smp07_bf16_w8_m1_metal_has_params,
    } else .{
        .root = g.graph_qwen4_smp07_f32_w8_m1.single,
        .Params = g.Qwen4Smp07F32W8M1Params,
        .fn_name = fusion_gen.qwen4_smp07_f32_w8_m1_metal_fn,
        .msl = fusion_gen.qwen4_smp07_f32_w8_m1_metal_msl,
        .mode = fusion_gen.qwen4_smp07_f32_w8_m1_metal_math_mode,
        .has_params = fusion_gen.qwen4_smp07_f32_w8_m1_metal_has_params,
    };
    const ticket = (try ctl.validateDagKernel(spec.fn_name, &.{ logits, suppress, lparams }, &.{pmass})).ticket();
    const pso = try cache.getOrCompileBundle(dev, .{
        .fn_name_z = spec.fn_name,
        .msl_source = spec.msl,
        .math_mode = spec.mode,
    });
    try enc.bindPipeline(ticket, pso);
    try enc.setTensorReadOnly(logits, fusionBufSlot(spec.root, "logits"));
    try enc.setTensorReadOnly(suppress, fusionBufSlot(spec.root, "suppress"));
    try enc.setTensorReadOnly(lparams, fusionBufSlot(spec.root, "lparams"));
    try enc.setTensor(pmass, fusionBufSlot(spec.root, "pmass"));
    try bindParamsIfRequired(spec.root, spec.has_params, spec.Params, enc, .{ .qs__empty = 0 });
    try enc.launchThreadgroups(ticket, .{ shards, rows, 1 }, .{ 256, 1, 1 });
}

test "qwen4_fus_unit: FUS2_PR2_OWNERSHIP partitions all 20 shapes cleanly" {
    var fused: usize = 0;
    var bespoke: usize = 0;
    for (FUS2_PR2_OWNERSHIP) |e| {
        switch (e.owner) {
            .fused_dag => fused += 1,
            .bespoke => bespoke += 1,
        }
    }
    try std.testing.expectEqual(@as(usize, 19), fused);
    try std.testing.expectEqual(@as(usize, 1), bespoke);
    try std.testing.expectEqual(KernelOwner.bespoke, fus2Pr2Owner("SMP-05", "bf16_W1_M0"));
}
