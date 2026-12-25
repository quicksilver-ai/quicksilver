// SPDX-License-Identifier: Apache-2.0
//! FUS-2 PR 3b generated DAG fusion candidates & comptime single-owner dispatch table
//! (`MOE-02` router top-K + shared gate, `ATT-17` batched QSA tail commit).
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

pub const Fus2Pr3bOwnershipEntry = struct {
    row: []const u8,
    shape_tag: []const u8,
    owner: KernelOwner,
};

// Comptime single-owner table for all 10 served shapes (20 parity pairs) across MOE-02 and ATT-17.
pub const FUS2_PR3B_OWNERSHIP = [_]Fus2Pr3bOwnershipEntry{
    // MOE-02: moeRouterTopK (8 shapes: 5 .fused_dag [all 4 topk_gate 1.000-1.028x + topk_M16 1.017x];
    // 3 plain topk [M1, M8, M32] .bespoke single-owner, tracked in #603)
    .{ .row = "MOE-02", .shape_tag = "topk_M1", .owner = .bespoke },
    .{ .row = "MOE-02", .shape_tag = "topk_gate_M1", .owner = .fused_dag },
    .{ .row = "MOE-02", .shape_tag = "topk_M8", .owner = .bespoke },
    .{ .row = "MOE-02", .shape_tag = "topk_gate_M8", .owner = .fused_dag },
    .{ .row = "MOE-02", .shape_tag = "topk_M16", .owner = .fused_dag },
    .{ .row = "MOE-02", .shape_tag = "topk_gate_M16", .owner = .fused_dag },
    .{ .row = "MOE-02", .shape_tag = "topk_M32", .owner = .bespoke },
    .{ .row = "MOE-02", .shape_tag = "topk_gate_M32", .owner = .fused_dag },
    // ATT-17: qsaTailCommitBatch (2 shapes: K in {8, 24} — 1.033x / 1.014x at ~9 us, under 15 us noise floor;
    // kept .bespoke single-owner pending multi-dispatch timing harness, tracked in #603)
    .{ .row = "ATT-17", .shape_tag = "K8", .owner = .bespoke },
    .{ .row = "ATT-17", .shape_tag = "K24", .owner = .bespoke },
};

pub fn fus2Pr3bOwner(comptime row: []const u8, comptime shape_tag: []const u8) KernelOwner {
    return comptime blk: {
        @setEvalBranchQuota(10_000);
        for (FUS2_PR3B_OWNERSHIP) |e| {
            if (std.mem.eql(u8, e.row, row) and std.mem.eql(u8, e.shape_tag, shape_tag)) {
                break :blk e.owner;
            }
        }
        @compileError("missing FUS-2 PR 3b ownership entry for " ++ row ++ "/" ++ shape_tag);
    };
}

comptime {
    if (FUS2_PR3B_OWNERSHIP.len != 10) @compileError("FUS2_PR3B_OWNERSHIP must cover all 10 served shapes");
    for (FUS2_PR3B_OWNERSHIP, 0..) |a, i| {
        for (FUS2_PR3B_OWNERSHIP[i + 1 ..]) |b| {
            if (std.mem.eql(u8, a.row, b.row) and std.mem.eql(u8, a.shape_tag, b.shape_tag)) {
                @compileError("duplicate FUS2_PR3B_OWNERSHIP entry: " ++ a.row ++ "/" ++ a.shape_tag);
            }
        }
    }
}

// Comptime proof (R1): every PR 3b generated candidate MUST resolve to `KernelGroup.qwen4` / `.mlx_safe`.
comptime {
    if (attn_graphs.graphGroup("qwen4_att17_qsa_tail_commit_batch_d128_r4") != .qwen4) {
        @compileError("PR 3b candidate graph must have KernelGroup.qwen4: qwen4_att17_qsa_tail_commit_batch_d128_r4");
    }
    const ids = [_][]const u8{
        "qwen4_moe02_router_topk_e256_k8",
        "qwen4_moe02_router_topk_gate_e256_k8_gk2048",
    };
    for (ids) |rid| {
        if (kg_fusion.graphs.graphGroup(rid) != .qwen4) {
            @compileError("PR 3b candidate graph must have KernelGroup.qwen4: " ++ rid);
        }
    }
    const groups = [_]kg_fusion.contract.KernelGroup{
        fusion_gen.qwen4_moe02_router_topk_e256_k8_metal_group,
        fusion_gen.qwen4_moe02_router_topk_gate_e256_k8_gk2048_metal_group,
        fusion_gen.qwen4_att17_qsa_tail_commit_batch_d128_r4_metal_group,
    };
    for (groups) |grp| {
        if (grp != .qwen4) @compileError("PR 3b generated candidate must emit KernelGroup.qwen4");
    }
    const modes = [_]qs.MathMode{
        fusion_gen.qwen4_moe02_router_topk_e256_k8_metal_math_mode,
        fusion_gen.qwen4_moe02_router_topk_gate_e256_k8_gk2048_metal_math_mode,
        fusion_gen.qwen4_att17_qsa_tail_commit_batch_d128_r4_metal_math_mode,
    };
    for (modes) |mm| {
        if (mm != .mlx_safe) @compileError("PR 3b generated candidate must resolve to MathMode.mlx_safe");
    }
    const g = kg_fusion.graphs;
    const params_checks = [_]struct { root: kg_fusion.tree.Root, emitted: bool }{
        .{ .root = g.graph_qwen4_moe02_router_topk_e256_k8.single, .emitted = fusion_gen.qwen4_moe02_router_topk_e256_k8_metal_has_params },
        .{ .root = g.graph_qwen4_moe02_router_topk_gate_e256_k8_gk2048.single, .emitted = fusion_gen.qwen4_moe02_router_topk_gate_e256_k8_gk2048_metal_has_params },
        .{ .root = attn_graphs.graph_qwen4_att17_qsa_tail_commit_batch_d128_r4.single, .emitted = fusion_gen.qwen4_att17_qsa_tail_commit_batch_d128_r4_metal_has_params },
    };
    for (params_checks) |chk| {
        const expected = kg_fusion.params.deriveRootAbiLayout(chk.root, .metal).hasParamsBinding();
        if (chk.emitted != expected) {
            @compileError("PR 3b generated _metal_has_params disagrees with deriveRootAbiLayout().hasParamsBinding()");
        }
        if (chk.emitted) @compileError("PR 3b served-shape candidate must elide Params (zero scalars)");
    }
}

fn fusionBufSlot(comptime root: kg_fusion.tree.Root, comptime name: []const u8) u32 {
    return comptime blk: {
        @setEvalBranchQuota(20_000);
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

pub fn launchDagMoe02(
    comptime with_gate: bool,
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    logits: qs.Tensor,
    gx_opt: ?qs.Tensor,
    gw_opt: ?qs.Tensor,
    inds_out: qs.Tensor,
    scores_out: qs.Tensor,
    gate_out_opt: ?qs.Tensor,
    rows: u32,
) !void {
    const g = kg_fusion.graphs;
    if (comptime with_gate) {
        const root = g.graph_qwen4_moe02_router_topk_gate_e256_k8_gk2048.single;
        const ticket = (try ctl.validateDagKernel(fusion_gen.qwen4_moe02_router_topk_gate_e256_k8_gk2048_metal_fn, &.{ logits, gx_opt.?, gw_opt.? }, &.{ inds_out, scores_out, gate_out_opt.? })).ticket();
        const pso = try cache.getOrCompileBundle(dev, .{
            .fn_name_z = fusion_gen.qwen4_moe02_router_topk_gate_e256_k8_gk2048_metal_fn,
            .msl_source = fusion_gen.qwen4_moe02_router_topk_gate_e256_k8_gk2048_metal_msl,
            .math_mode = fusion_gen.qwen4_moe02_router_topk_gate_e256_k8_gk2048_metal_math_mode,
        });
        try enc.bindPipeline(ticket, pso);
        try enc.setTensorReadOnly(logits, fusionBufSlot(root, "logits"));
        try enc.setTensorReadOnly(gx_opt.?, fusionBufSlot(root, "gx"));
        try enc.setTensorReadOnly(gw_opt.?, fusionBufSlot(root, "gw"));
        try enc.setTensor(inds_out, fusionBufSlot(root, "inds"));
        try enc.setTensor(scores_out, fusionBufSlot(root, "scores"));
        try enc.setTensor(gate_out_opt.?, fusionBufSlot(root, "glogit"));
        try bindParamsIfRequired(root, fusion_gen.qwen4_moe02_router_topk_gate_e256_k8_gk2048_metal_has_params, g.Qwen4Moe02RouterTopKGateParams, enc, .{ .qs__empty = 0 });
        try enc.launchThreadgroups(ticket, .{ 1, rows, 1 }, .{ 256, 1, 1 });
    } else {
        const root = g.graph_qwen4_moe02_router_topk_e256_k8.single;
        const ticket = (try ctl.validateDagKernel(fusion_gen.qwen4_moe02_router_topk_e256_k8_metal_fn, &.{logits}, &.{ inds_out, scores_out })).ticket();
        const pso = try cache.getOrCompileBundle(dev, .{
            .fn_name_z = fusion_gen.qwen4_moe02_router_topk_e256_k8_metal_fn,
            .msl_source = fusion_gen.qwen4_moe02_router_topk_e256_k8_metal_msl,
            .math_mode = fusion_gen.qwen4_moe02_router_topk_e256_k8_metal_math_mode,
        });
        try enc.bindPipeline(ticket, pso);
        try enc.setTensorReadOnly(logits, fusionBufSlot(root, "logits"));
        try enc.setTensor(inds_out, fusionBufSlot(root, "inds"));
        try enc.setTensor(scores_out, fusionBufSlot(root, "scores"));
        try bindParamsIfRequired(root, fusion_gen.qwen4_moe02_router_topk_e256_k8_metal_has_params, g.Qwen4Moe02RouterTopKParams, enc, .{ .qs__empty = 0 });
        try enc.launchThreadgroups(ticket, .{ 1, rows, 1 }, .{ 256, 1, 1 });
    }
}

pub fn launchDagAtt17(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    raw_k_all: qs.Tensor,
    meta: qs.Tensor,
    tails: [ctl.QSA_TAIL_COMMIT_MAX_SLOTS]qs.Tensor,
    full_k_out: qs.Tensor,
    new_tails_out: qs.Tensor,
    max_cat_len: u32,
    k_cnt: u32,
) !void {
    const g = kg_fusion.graphs;
    const root = attn_graphs.graph_qwen4_att17_qsa_tail_commit_batch_d128_r4.single;
    var ro_bufs: [2 + ctl.QSA_TAIL_COMMIT_MAX_SLOTS]qs.Tensor = undefined;
    ro_bufs[0] = raw_k_all;
    ro_bufs[1] = meta;
    const active_tails: usize = @min(@as(usize, k_cnt), ctl.QSA_TAIL_COMMIT_MAX_SLOTS);
    for (0..active_tails) |idx| ro_bufs[2 + idx] = tails[idx];
    const ticket = (try ctl.validateDagKernel(fusion_gen.qwen4_att17_qsa_tail_commit_batch_d128_r4_metal_fn, ro_bufs[0 .. 2 + active_tails], &.{ full_k_out, new_tails_out })).ticket();
    const pso = try cache.getOrCompileBundle(dev, .{
        .fn_name_z = fusion_gen.qwen4_att17_qsa_tail_commit_batch_d128_r4_metal_fn,
        .msl_source = fusion_gen.qwen4_att17_qsa_tail_commit_batch_d128_r4_metal_msl,
        .math_mode = fusion_gen.qwen4_att17_qsa_tail_commit_batch_d128_r4_metal_math_mode,
    });
    const tail_names = [_][]const u8{
        "tail0",  "tail1",  "tail2",  "tail3",  "tail4",  "tail5",
        "tail6",  "tail7",  "tail8",  "tail9",  "tail10", "tail11",
        "tail12", "tail13", "tail14", "tail15", "tail16", "tail17",
        "tail18", "tail19", "tail20", "tail21", "tail22", "tail23",
    };
    try enc.bindPipeline(ticket, pso);
    try enc.setTensorReadOnly(raw_k_all, fusionBufSlot(root, "raw_k_all"));
    try enc.setTensorReadOnly(meta, fusionBufSlot(root, "meta"));
    inline for (tail_names, 0..) |tname, idx| {
        try enc.setTensorReadOnly(tails[idx], fusionBufSlot(root, tname));
    }
    try enc.setTensor(full_k_out, fusionBufSlot(root, "full_k_out"));
    try enc.setTensor(new_tails_out, fusionBufSlot(root, "new_tails_out"));
    try bindParamsIfRequired(root, fusion_gen.qwen4_att17_qsa_tail_commit_batch_d128_r4_metal_has_params, attn_graphs.Qwen4Att17QsaTailCommitBatchParams, enc, .{ .qs__empty = 0 });
    try enc.launchThreadgroups(ticket, .{ 1, max_cat_len, k_cnt }, .{ 128, 1, 1 });
}

test "qwen4_fus_unit: FUS2_PR3B_OWNERSHIP partitions all 10 served shapes cleanly" {
    const expected_bespoke = [_]struct { row: []const u8, shape_tag: []const u8 }{
        .{ .row = "MOE-02", .shape_tag = "topk_M1" },
        .{ .row = "MOE-02", .shape_tag = "topk_M8" },
        .{ .row = "MOE-02", .shape_tag = "topk_M32" },
        .{ .row = "ATT-17", .shape_tag = "K8" },
        .{ .row = "ATT-17", .shape_tag = "K24" },
    };
    var fused: usize = 0;
    var bespoke: usize = 0;
    for (FUS2_PR3B_OWNERSHIP) |e| {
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
    try std.testing.expectEqual(@as(usize, 5), fused);
    try std.testing.expectEqual(@as(usize, 5), bespoke);
}
