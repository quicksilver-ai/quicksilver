// SPDX-License-Identifier: Apache-2.0
//! FUS-2 PR 1b generated KernelGroup DAG candidate launchers for `packages/groups/qwen4/`.
//!
//! Compiles and dispatches the 10 PR 1b `.fast_lossless` kernels (`DRF-04`, `DRF-05`,
//! `DRF-06`, `DRF-07`, `ATT-02`, `ATT-04`, `EPI-01`) directly through Quicksilver's
//! `PipelineCache.getOrCompileBundle` using each row's generated `MathOrder` and
//! comptime-derived buffer/param slot indices.

const std = @import("std");
const qs = @import("quicksilver");
const kg_fusion = @import("quickgroup_fusion");
const g = kg_fusion.graphs;
const fgen = @import("qs_fusion_generated");


// Comptime proof (R1): every PR 1b generated DAG candidate consumed by `packages/groups/qwen4`
// MUST resolve to `KernelGroup.qwen4` and therefore `MathMode.mlx_safe` via `contract.groupMathMode`.
comptime {
    const pr1b_ids = [_][]const u8{
        "epi01_attn_gate_mul_rot",
        "epi01_attn_gate_mul_rot_f16",
        "att02_idx_q_norm_rope",
        "att04_row_quant_i8",
        "drf04_swiglu",
        "drf05_qkv_norm_rope",
        "drf06_kv_norm_rope_split",
        "drf06_kv_norm_rope_unified",
        "drf06_kv_norm_rope_ring",
        "drf07_ring_copy_sync",
        "drf07_pool_import",
        "drf07_ring_export",
        "drf06_ring_write_inplace",
    };
    for (pr1b_ids) |rid| {
        if (kg_fusion.graphs.graphGroup(rid) != .qwen4) {
            @compileError("PR 1b candidate graph must have KernelGroup.qwen4: " ++ rid);
        }
    }
    const gen_groups = [_]kg_fusion.contract.KernelGroup{
        fgen.epi01_attn_gate_mul_rot_metal_group,
        fgen.epi01_attn_gate_mul_rot_f16_metal_group,
        fgen.att02_idx_q_norm_rope_metal_group,
        fgen.att04_row_quant_i8_metal_group,
        fgen.drf04_swiglu_metal_group,
        fgen.drf05_qkv_norm_rope_metal_group,
        fgen.drf06_kv_norm_rope_split_metal_group,
        fgen.drf06_kv_norm_rope_unified_metal_group,
        fgen.drf06_kv_norm_rope_ring_metal_group,
        fgen.drf07_ring_copy_sync_metal_group,
        fgen.drf07_pool_import_metal_group,
        fgen.drf07_ring_export_metal_group,
        fgen.drf06_ring_write_inplace_metal_group,
    };
    for (gen_groups) |grp| {
        if (grp != .qwen4) @compileError("PR 1b emitted group must be KernelGroup.qwen4");
    }
    const gen_modes = [_]kg_fusion.contract.MathMode{
        fgen.epi01_attn_gate_mul_rot_metal_math_mode,
        fgen.epi01_attn_gate_mul_rot_f16_metal_math_mode,
        fgen.att02_idx_q_norm_rope_metal_math_mode,
        fgen.att04_row_quant_i8_metal_math_mode,
        fgen.drf04_swiglu_metal_math_mode,
        fgen.drf05_qkv_norm_rope_metal_math_mode,
        fgen.drf06_kv_norm_rope_split_metal_math_mode,
        fgen.drf06_kv_norm_rope_unified_metal_math_mode,
        fgen.drf06_kv_norm_rope_ring_metal_math_mode,
        fgen.drf07_ring_copy_sync_metal_math_mode,
        fgen.drf07_pool_import_metal_math_mode,
        fgen.drf07_ring_export_metal_math_mode,
        fgen.drf06_ring_write_inplace_metal_math_mode,
    };
    for (gen_modes) |mm| {
        if (mm != .mlx_safe) @compileError("PR 1b emitted math_mode must be MathMode.mlx_safe");
    }
}

fn bufSlot(comptime root: anytype, comptime name: []const u8) u32 {
    return comptime blk: {
        const abi = kg_fusion.params.deriveRootAbiLayout(root, .metal);
        for (abi.buffers) |b| {
            if (std.mem.eql(u8, b.name, name)) break :blk b.index;
        }
        @compileError("unknown fusion buffer operand: " ++ name);
    };
}

fn paramsSlot(comptime root: anytype) u32 {
    return comptime blk: {
        const abi = kg_fusion.params.deriveRootAbiLayout(root, .metal);
        break :blk abi.params_buffer_index;
    };
}

pub const LaunchError = error{InvalidShape};

pub const KernelOwner = enum {
    fused_dag,
    bespoke,
};

pub const OwnershipEntry = struct {
    row: []const u8,
    shape_tag: []const u8,
    owner: KernelOwner,
};

/// Single-owner comptime dispatch table for the 28 FUS-2 PR 1b shapes
/// (19 fused DAG + 9 bespoke = 28 shapes; 38 fused + 18 bespoke = 56 parity rows).
/// Every shape has one comptime-selected owner with zero runtime fallback.
pub const FUS2_PR1B_OWNERSHIP = [_]OwnershipEntry{
    // EPI-01 (5 fused / 0 bespoke)
    .{ .row = "EPI-01", .shape_tag = "M1", .owner = .fused_dag },
    .{ .row = "EPI-01", .shape_tag = "M8", .owner = .fused_dag },
    .{ .row = "EPI-01", .shape_tag = "M16", .owner = .fused_dag },
    .{ .row = "EPI-01", .shape_tag = "M32", .owner = .fused_dag },
    .{ .row = "EPI-01", .shape_tag = "M5_H12_S6400", .owner = .fused_dag },
    // ATT-02 (3 fused / 1 bespoke)
    .{ .row = "ATT-02", .shape_tag = "posarr_Q1", .owner = .bespoke },
    .{ .row = "ATT-02", .shape_tag = "posarr_Q16", .owner = .fused_dag },
    .{ .row = "ATT-02", .shape_tag = "offset_Q64", .owner = .fused_dag },
    .{ .row = "ATT-02", .shape_tag = "offset_Q512", .owner = .fused_dag },
    // ATT-04 (4 fused / 0 bespoke)
    .{ .row = "ATT-04", .shape_tag = "B64", .owner = .fused_dag },
    .{ .row = "ATT-04", .shape_tag = "B512", .owner = .fused_dag },
    .{ .row = "ATT-04", .shape_tag = "B2048", .owner = .fused_dag },
    .{ .row = "ATT-04", .shape_tag = "B67", .owner = .fused_dag },
    // DRF-04 (2 fused / 0 bespoke)
    .{ .row = "DRF-04", .shape_tag = "B1", .owner = .fused_dag },
    .{ .row = "DRF-04", .shape_tag = "B8", .owner = .fused_dag },
    // DRF-05 (0 fused / 2 bespoke)
    .{ .row = "DRF-05", .shape_tag = "solo_B1", .owner = .bespoke },
    .{ .row = "DRF-05", .shape_tag = "batch_B4", .owner = .bespoke },
    // DRF-06 (2 fused / 6 bespoke)
    .{ .row = "DRF-06", .shape_tag = "seq_B1", .owner = .bespoke },
    .{ .row = "DRF-06", .shape_tag = "seq_B8", .owner = .bespoke },
    .{ .row = "DRF-06", .shape_tag = "posarr_B1", .owner = .bespoke },
    .{ .row = "DRF-06", .shape_tag = "posarr_B8", .owner = .bespoke },
    .{ .row = "DRF-06", .shape_tag = "posarr_u_B1", .owner = .fused_dag },
    .{ .row = "DRF-06", .shape_tag = "posarr_u_B8", .owner = .fused_dag },
    .{ .row = "DRF-06", .shape_tag = "ring_write_inplace_B1", .owner = .bespoke },
    .{ .row = "DRF-06", .shape_tag = "ring_write_inplace_B8", .owner = .bespoke },
    // DRF-07 (3 fused / 0 bespoke)
    .{ .row = "DRF-07", .shape_tag = "ring_write_M8", .owner = .fused_dag },
    .{ .row = "DRF-07", .shape_tag = "pool_import_L128", .owner = .fused_dag },
    .{ .row = "DRF-07", .shape_tag = "pool_export_R2048", .owner = .fused_dag },
};

pub fn fus2Pr1bOwner(comptime row: []const u8, comptime shape_tag: []const u8) KernelOwner {
    return comptime blk: {
        @setEvalBranchQuota(10_000);
        for (FUS2_PR1B_OWNERSHIP) |e| {
            if (std.mem.eql(u8, e.row, row) and std.mem.eql(u8, e.shape_tag, shape_tag)) {
                break :blk e.owner;
            }
        }
        @compileError("missing FUS-2 PR 1b ownership entry for " ++ row ++ "/" ++ shape_tag);
    };
}

comptime {
    @setEvalBranchQuota(50_000);
    var fused: usize = 0;
    var bespoke: usize = 0;
    for (FUS2_PR1B_OWNERSHIP, 0..) |e, i| {
        for (FUS2_PR1B_OWNERSHIP[i + 1 ..]) |other| {
            if (std.mem.eql(u8, e.row, other.row) and std.mem.eql(u8, e.shape_tag, other.shape_tag)) {
                @compileError("duplicate FUS2_PR1B_OWNERSHIP entry: " ++ e.row ++ "/" ++ e.shape_tag);
            }
        }
        switch (e.owner) {
            .fused_dag => fused += 1,
            .bespoke => bespoke += 1,
        }
    }
    if (fused != 19 or bespoke != 9) {
        @compileError("FUS2_PR1B_OWNERSHIP must partition 28 shapes (56 parity rows) into 19 fused_dag + 9 bespoke");
    }
}

pub fn validateEpi01Shape(h_count: i32, m_rows: i32, q_stride: i32) LaunchError!void {
    if (h_count <= 0 or m_rows <= 0 or q_stride <= 0) return error.InvalidShape;
}

pub fn validateAtt02Shape(n_q: i32, rope_dims: u32, qk_stride: u32) LaunchError!void {
    if (n_q <= 0 or rope_dims == 0 or rope_dims > 256 or (rope_dims & 1) != 0 or qk_stride == 0) return error.InvalidShape;
}

pub fn validateAtt04Shape(num_blk: i32) LaunchError!void {
    if (num_blk <= 0) return error.InvalidShape;
}

pub fn validateDrf04Shape(b_len: i32, inter: i32) LaunchError!u32 {
    if (b_len <= 0 or inter <= 0) return error.InvalidShape;
    const total, const ov = @mulWithOverflow(@as(u32, @intCast(b_len)), @as(u32, @intCast(inter)));
    if (ov != 0 or total == 0) return error.InvalidShape;
    return total;
}

pub fn validateHeadNormRopeShape(batch: i32, seq_len: i32, hq: i32, hkv: i32, head_dim: i32) LaunchError!void {
    if (batch <= 0 or seq_len <= 0 or (hq != 0 and hq != 16) or hkv != 2 or head_dim != 128) {
        return error.InvalidShape;
    }
}

pub fn validateRingShape(hkv: i32, head_dim: i32, ring_cap: i32, m_limit: i32, mode: u32) LaunchError!void {
    if (hkv != 2 or head_dim != 128 or ring_cap <= 0 or m_limit <= 0 or mode > 3) {
        return error.InvalidShape;
    }
}

// ── 1. EPI-01: attnGateMulRot (`graph_epi01_attn_gate_mul_rot`) ──────────────

pub fn launchEpi01F16(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    attn_out: qs.Tensor,
    q_proj: qs.Tensor,
    x_rot: qs.Tensor,
    h_count: i32,
    m_rows: i32,
    q_stride: i32,
) !void {
    try validateEpi01Shape(h_count, m_rows, q_stride);
    if (x_rot.dtype != .float16) return error.InvalidShape;
    const pso = try cache.getOrCompileBundle(dev, .{
        .fn_name_z = fgen.epi01_attn_gate_mul_rot_f16_metal_fn,
        .msl_source = fgen.epi01_attn_gate_mul_rot_f16_metal_msl,
        .math_mode = fgen.epi01_attn_gate_mul_rot_f16_metal_math_mode,
    });
    const p: g.Epi01AttnGateMulRotF16Params = .{
        .m_rows = @intCast(m_rows),
        .h_count = @intCast(h_count),
        .q_stride = @intCast(q_stride),
    };
    enc.setPipeline(pso);
    try enc.setTensorReadOnly(attn_out, bufSlot(g.graph_epi01_attn_gate_mul_rot_f16.single, "attn_out"));
    try enc.setTensorReadOnly(q_proj, bufSlot(g.graph_epi01_attn_gate_mul_rot_f16.single, "q_proj"));
    try enc.setTensor(x_rot, bufSlot(g.graph_epi01_attn_gate_mul_rot_f16.single, "x_rot"));
    try enc.setValue(g.Epi01AttnGateMulRotF16Params, &p, paramsSlot(g.graph_epi01_attn_gate_mul_rot_f16.single));
    try enc.dispatchThreadgroups(.{ @intCast(h_count), @intCast(m_rows), 1 }, .{ 32, 1, 1 });
}

pub fn launchEpi01(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    attn_out: qs.Tensor,
    q_proj: qs.Tensor,
    x_rot: qs.Tensor,
    h_count: i32,
    m_rows: i32,
    q_stride: i32,
) !void {
    if (x_rot.dtype == .float16) {
        return launchEpi01F16(dev, cache, enc, attn_out, q_proj, x_rot, h_count, m_rows, q_stride);
    }
    if (x_rot.dtype != .bfloat16) return error.InvalidShape;
    try validateEpi01Shape(h_count, m_rows, q_stride);
    const pso = try cache.getOrCompileBundle(dev, .{
        .fn_name_z = fgen.epi01_attn_gate_mul_rot_metal_fn,
        .msl_source = fgen.epi01_attn_gate_mul_rot_metal_msl,
        .math_mode = fgen.epi01_attn_gate_mul_rot_metal_math_mode,
    });
    const p: g.Epi01AttnGateMulRotParams = .{
        .m_rows = @intCast(m_rows),
        .h_count = @intCast(h_count),
        .q_stride = @intCast(q_stride),
    };
    enc.setPipeline(pso);
    try enc.setTensorReadOnly(attn_out, bufSlot(g.graph_epi01_attn_gate_mul_rot.single, "attn_out"));
    try enc.setTensorReadOnly(q_proj, bufSlot(g.graph_epi01_attn_gate_mul_rot.single, "q_proj"));
    try enc.setTensor(x_rot, bufSlot(g.graph_epi01_attn_gate_mul_rot.single, "x_rot"));
    try enc.setValue(g.Epi01AttnGateMulRotParams, &p, paramsSlot(g.graph_epi01_attn_gate_mul_rot.single));
    try enc.dispatchThreadgroups(.{ @intCast(h_count), @intCast(m_rows), 1 }, .{ 32, 1, 1 });
}

// ── 2. ATT-02: qsaPrepIdxQ (`graph_att02_idx_q_norm_rope`) ───────────────────

pub fn launchAtt02(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    qk: qs.Tensor,
    q_norm: qs.Tensor,
    pos: qs.Tensor,
    out: qs.Tensor,
    n_q: i32,
    rope_dims: u32,
    use_offset: bool,
    offset: i32,
    rope_theta: f32,
    eps: f32,
    qk_stride: u32,
) !void {
    try validateAtt02Shape(n_q, rope_dims, qk_stride);
    const pso = try cache.getOrCompileBundle(dev, .{
        .fn_name_z = fgen.att02_idx_q_norm_rope_metal_fn,
        .msl_source = fgen.att02_idx_q_norm_rope_metal_msl,
        .math_mode = fgen.att02_idx_q_norm_rope_metal_math_mode,
    });
    const p: g.Att02IdxQNormRopeParams = .{
        .n_q = @intCast(n_q),
        .rope_dims = rope_dims,
        .use_offset = if (use_offset) 1 else 0,
        .offset = offset,
        .rope_theta = rope_theta,
        .eps = eps,
        .qk_stride = qk_stride,
    };
    enc.setPipeline(pso);
    try enc.setTensorReadOnly(q_norm, bufSlot(g.graph_att02_idx_q_norm_rope.single, "q_norm"));
    try enc.setTensorReadOnly(pos, bufSlot(g.graph_att02_idx_q_norm_rope.single, "pos_arr"));
    try enc.setTensorReadOnly(qk, bufSlot(g.graph_att02_idx_q_norm_rope.single, "qk_in"));
    try enc.setTensor(out, bufSlot(g.graph_att02_idx_q_norm_rope.single, "idx_q_out"));
    try enc.setValue(g.Att02IdxQNormRopeParams, &p, paramsSlot(g.graph_att02_idx_q_norm_rope.single));
    try enc.dispatchThreadgroups(.{ @intCast(n_q), 1, 1 }, .{ 128, 1, 1 });
}

// ── 3. ATT-04: qsaQuantPooledK (`graph_att04_row_quant_i8`) ──────────────────

pub fn launchAtt04(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    pooled_k: qs.Tensor,
    q_out: qs.Tensor,
    scales_out: qs.Tensor,
    num_blk: i32,
    eps: f32,
) !void {
    try validateAtt04Shape(num_blk);
    const pso = try cache.getOrCompileBundle(dev, .{
        .fn_name_z = fgen.att04_row_quant_i8_metal_fn,
        .msl_source = fgen.att04_row_quant_i8_metal_msl,
        .math_mode = fgen.att04_row_quant_i8_metal_math_mode,
    });
    const p: g.Att04RowQuantI8Params = .{
        .num_rows = @intCast(num_blk),
        .use_divide = 1,
        .eps = eps,
    };
    const sg: u32 = 8;
    const tgs: u32 = (@as(u32, @intCast(num_blk)) + sg - 1) / sg;
    enc.setPipeline(pso);
    try enc.setTensor(scales_out, bufSlot(g.graph_att04_row_quant_i8.single, "scales"));
    try enc.setTensorReadOnly(pooled_k, bufSlot(g.graph_att04_row_quant_i8.single, "x_in"));
    try enc.setTensor(q_out, bufSlot(g.graph_att04_row_quant_i8.single, "q_out"));
    try enc.setValue(g.Att04RowQuantI8Params, &p, paramsSlot(g.graph_att04_row_quant_i8.single));
    try enc.dispatchThreadgroups(.{ tgs, 1, 1 }, .{ sg * 32, 1, 1 });
}

// ── 4. DRF-04: q4dflash2Swiglu (`graph_drf04_swiglu`) ────────────────────────

pub fn launchDrf04(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    gu: qs.Tensor,
    act: qs.Tensor,
    b_len: i32,
    inter: i32,
) !void {
    const total: u32 = try validateDrf04Shape(b_len, inter);
    const pso = try cache.getOrCompileBundle(dev, .{
        .fn_name_z = fgen.drf04_swiglu_metal_fn,
        .msl_source = fgen.drf04_swiglu_metal_msl,
        .math_mode = fgen.drf04_swiglu_metal_math_mode,
    });
    const p: g.Drf04SwigluParams = .{
        .total_elems = total,
        .inter = @intCast(inter),
    };
    enc.setPipeline(pso);
    try enc.setTensorReadOnly(gu, bufSlot(g.graph_drf04_swiglu.single, "gu"));
    try enc.setTensor(act, bufSlot(g.graph_drf04_swiglu.single, "act"));
    try enc.setValue(g.Drf04SwigluParams, &p, paramsSlot(g.graph_drf04_swiglu.single));
    try enc.dispatchThreadgroups(.{ (total + 255) / 256, 1, 1 }, .{ 256, 1, 1 });
}

// ── 5. DRF-05: q4dflash2QkvNormRope (`graph_drf05_qkv_norm_rope`) ────────────

pub fn launchDrf05(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    qkv: qs.Tensor,
    q_norm: qs.Tensor,
    k_norm: qs.Tensor,
    pos_arr: qs.Tensor,
    q_out: qs.Tensor,
    k_out: qs.Tensor,
    v_out: qs.Tensor,
    batch: i32,
    q_len: i32,
    hq: i32,
    hkv: i32,
    head_dim: i32,
    eps: f32,
    log_theta: f32,
) !void {
    try validateHeadNormRopeShape(batch, q_len, hq, hkv, head_dim);
    const pso = try cache.getOrCompileBundle(dev, .{
        .fn_name_z = fgen.drf05_qkv_norm_rope_metal_fn,
        .msl_source = fgen.drf05_qkv_norm_rope_metal_msl,
        .math_mode = fgen.drf05_qkv_norm_rope_metal_math_mode,
    });
    const p: g.Drf05QkvNormRopeParams = .{
        .hq = @intCast(hq),
        .hkv = @intCast(hkv),
        .seq_len = @intCast(q_len),
        .head_dim = @intCast(head_dim),
        .pos_is_array = 0,
        .trad = 0,
        .eps = eps,
        .log_theta = log_theta,
    };
    const nh: u32 = @intCast(hq + 2 * hkv);
    enc.setPipeline(pso);
    try enc.setTensorReadOnly(q_norm, bufSlot(g.graph_drf05_qkv_norm_rope.single, "q_norm"));
    try enc.setTensorReadOnly(k_norm, bufSlot(g.graph_drf05_qkv_norm_rope.single, "k_norm"));
    try enc.setTensorReadOnly(pos_arr, bufSlot(g.graph_drf05_qkv_norm_rope.single, "pos_arr"));
    try enc.setTensorReadOnly(qkv, bufSlot(g.graph_drf05_qkv_norm_rope.single, "packed_in"));
    try enc.setTensor(q_out, bufSlot(g.graph_drf05_qkv_norm_rope.single, "q_out"));
    try enc.setTensor(k_out, bufSlot(g.graph_drf05_qkv_norm_rope.single, "k_out"));
    try enc.setTensor(v_out, bufSlot(g.graph_drf05_qkv_norm_rope.single, "v_out"));
    try enc.setValue(g.Drf05QkvNormRopeParams, &p, paramsSlot(g.graph_drf05_qkv_norm_rope.single));
    try enc.dispatchThreadgroups(.{ 1, @intCast(q_len), @as(u32, @intCast(batch)) * nh }, .{ 32, 1, 1 });
}

// ── 6. DRF-06: q4dflash2KvNormRopeRing (split, unified, ring_write_inplace) ──

pub fn launchDrf06Split(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    pos_is_array: bool,
    kv: qs.Tensor,
    k_norm: qs.Tensor,
    pos_arr: qs.Tensor,
    k_out: qs.Tensor,
    v_out: qs.Tensor,
    b_len: i32,
    hkv: i32,
    head_dim: i32,
    eps: f32,
    log_theta: f32,
) !void {
    try validateHeadNormRopeShape(1, b_len, 0, hkv, head_dim);
    const pso = try cache.getOrCompileBundle(dev, .{
        .fn_name_z = fgen.drf06_kv_norm_rope_split_metal_fn,
        .msl_source = fgen.drf06_kv_norm_rope_split_metal_msl,
        .math_mode = fgen.drf06_kv_norm_rope_split_metal_math_mode,
    });
    const p: g.Drf06KvNormRopeSplitParams = .{
        .hq = 0,
        .hkv = @intCast(hkv),
        .seq_len = @intCast(b_len),
        .head_dim = @intCast(head_dim),
        .pos_is_array = if (pos_is_array) 1 else 0,
        .trad = 0,
        .eps = eps,
        .log_theta = log_theta,
    };
    enc.setPipeline(pso);
    try enc.setTensorReadOnly(k_norm, bufSlot(g.graph_drf06_kv_norm_rope_split.single, "q_norm"));
    try enc.setTensorReadOnly(k_norm, bufSlot(g.graph_drf06_kv_norm_rope_split.single, "k_norm"));
    try enc.setTensorReadOnly(pos_arr, bufSlot(g.graph_drf06_kv_norm_rope_split.single, "pos_arr"));
    try enc.setTensorReadOnly(kv, bufSlot(g.graph_drf06_kv_norm_rope_split.single, "packed_in"));
    try enc.setTensor(k_out, bufSlot(g.graph_drf06_kv_norm_rope_split.single, "k_out"));
    try enc.setTensor(v_out, bufSlot(g.graph_drf06_kv_norm_rope_split.single, "v_out"));
    try enc.setValue(g.Drf06KvNormRopeSplitParams, &p, paramsSlot(g.graph_drf06_kv_norm_rope_split.single));
    try enc.dispatchThreadgroups(.{ 1, @intCast(b_len), @intCast(2 * hkv) }, .{ 32, 1, 1 });
}

pub fn launchDrf06Unified(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    kv: qs.Tensor,
    k_norm: qs.Tensor,
    pos_arr: qs.Tensor,
    kv_out: qs.Tensor,
    b_len: i32,
    hkv: i32,
    head_dim: i32,
    eps: f32,
    log_theta: f32,
) !void {
    try validateHeadNormRopeShape(1, b_len, 0, hkv, head_dim);
    const pso = try cache.getOrCompileBundle(dev, .{
        .fn_name_z = fgen.drf06_kv_norm_rope_unified_metal_fn,
        .msl_source = fgen.drf06_kv_norm_rope_unified_metal_msl,
        .math_mode = fgen.drf06_kv_norm_rope_unified_metal_math_mode,
    });
    const p: g.Drf06KvNormRopeUnifiedParams = .{
        .hq = 0,
        .hkv = @intCast(hkv),
        .seq_len = @intCast(b_len),
        .head_dim = @intCast(head_dim),
        .pos_is_array = 1,
        .trad = 0,
        .eps = eps,
        .log_theta = log_theta,
    };
    enc.setPipeline(pso);
    try enc.setTensorReadOnly(k_norm, bufSlot(g.graph_drf06_kv_norm_rope_unified.single, "q_norm"));
    try enc.setTensorReadOnly(k_norm, bufSlot(g.graph_drf06_kv_norm_rope_unified.single, "k_norm"));
    try enc.setTensorReadOnly(pos_arr, bufSlot(g.graph_drf06_kv_norm_rope_unified.single, "pos_arr"));
    try enc.setTensorReadOnly(kv, bufSlot(g.graph_drf06_kv_norm_rope_unified.single, "packed_in"));
    try enc.setTensor(kv_out, bufSlot(g.graph_drf06_kv_norm_rope_unified.single, "kv_out"));
    try enc.setValue(g.Drf06KvNormRopeUnifiedParams, &p, paramsSlot(g.graph_drf06_kv_norm_rope_unified.single));
    try enc.dispatchThreadgroups(.{ 1, @intCast(b_len), @intCast(2 * hkv) }, .{ 32, 1, 1 });
}

pub fn launchDrf06RingWriteInplace(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    kv_in: qs.Tensor,
    ring_kv: qs.Tensor,
    dep_in: qs.Tensor,
    meta: qs.Tensor,
    dep_out: qs.Tensor,
    hkv: i32,
    head_dim: i32,
    b_len: i32,
    ring_cap: i32,
) !void {
    try validateRingShape(hkv, head_dim, ring_cap, b_len, 3);
    const pso = try cache.getOrCompileBundle(dev, .{
        .fn_name_z = fgen.drf06_ring_write_inplace_metal_fn,
        .msl_source = fgen.drf06_ring_write_inplace_metal_msl,
        .math_mode = fgen.drf06_ring_write_inplace_metal_math_mode,
    });
    const p: g.Drf06RingWriteInplaceParams = .{
        .d_dim = @intCast(head_dim),
        .hkv = @intCast(hkv),
        .m_limit = @intCast(b_len),
        .ring_cap = @intCast(ring_cap),
        .mode = 3,
    };
    enc.setPipeline(pso);
    try enc.setTensorReadOnly(meta, bufSlot(g.graph_drf06_ring_write_inplace.single, "ring_meta"));
    try enc.setTensorReadOnly(kv_in, bufSlot(g.graph_drf06_ring_write_inplace.single, "src_kv"));
    try enc.setTensor(ring_kv, bufSlot(g.graph_drf06_ring_write_inplace.single, "dst_kv"));
    try enc.setTensorReadOnly(dep_in, bufSlot(g.graph_drf06_ring_write_inplace.single, "dep"));
    try enc.setTensor(dep_out, bufSlot(g.graph_drf06_ring_write_inplace.single, "sync_out"));
    try enc.setValue(g.Drf06RingWriteInplaceParams, &p, paramsSlot(g.graph_drf06_ring_write_inplace.single));
    try enc.dispatchThreadgroups(.{ 1, @intCast(2 * hkv), @intCast(b_len) }, .{ @intCast(head_dim), 1, 1 });
}

// ── 7. DRF-07: ring_write_batch, pool_import_row, pool_export_row ────────────

pub fn launchDrf07RingCopySync(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    mode: u32,
    src_kv: qs.Tensor,
    dst_pool_kv: qs.Tensor,
    dep: qs.Tensor,
    meta: qs.Tensor,
    sync_out: qs.Tensor,
    hkv: i32,
    head_dim: i32,
    ring_cap: i32,
    m_limit: i32,
) !void {
    try validateRingShape(hkv, head_dim, ring_cap, m_limit, mode);
    if (mode == 1) {
        const pso = try cache.getOrCompileBundle(dev, .{
            .fn_name_z = fgen.drf07_pool_import_metal_fn,
            .msl_source = fgen.drf07_pool_import_metal_msl,
            .math_mode = fgen.drf07_pool_import_metal_math_mode,
        });
        const p: g.Drf07PoolImportParams = .{
            .d_dim = @intCast(head_dim),
            .hkv = @intCast(hkv),
            .m_limit = @intCast(m_limit),
            .ring_cap = @intCast(ring_cap),
            .mode = 1,
        };
        enc.setPipeline(pso);
        try enc.setTensorReadOnly(meta, bufSlot(g.graph_drf07_pool_import.single, "ring_meta"));
        try enc.setTensorReadOnly(src_kv, bufSlot(g.graph_drf07_pool_import.single, "src_kv"));
        try enc.setTensor(dst_pool_kv, bufSlot(g.graph_drf07_pool_import.single, "dst_kv"));
        try enc.setTensorReadOnly(dep, bufSlot(g.graph_drf07_pool_import.single, "dep"));
        try enc.setTensor(sync_out, bufSlot(g.graph_drf07_pool_import.single, "sync_out"));
        try enc.setValue(g.Drf07PoolImportParams, &p, paramsSlot(g.graph_drf07_pool_import.single));
        try enc.dispatchThreadgroups(.{ 1, @intCast(2 * hkv), @intCast(m_limit) }, .{ @intCast(head_dim), 1, 1 });
        return;
    }
    const pso = try cache.getOrCompileBundle(dev, .{
        .fn_name_z = fgen.drf07_ring_copy_sync_metal_fn,
        .msl_source = fgen.drf07_ring_copy_sync_metal_msl,
        .math_mode = fgen.drf07_ring_copy_sync_metal_math_mode,
    });
    const p: g.Drf07RingCopySyncParams = .{
        .d_dim = @intCast(head_dim),
        .hkv = @intCast(hkv),
        .m_limit = @intCast(m_limit),
        .ring_cap = @intCast(ring_cap),
        .mode = mode,
    };
    enc.setPipeline(pso);
    try enc.setTensorReadOnly(meta, bufSlot(g.graph_drf07_ring_copy_sync.single, "ring_meta"));
    try enc.setTensorReadOnly(src_kv, bufSlot(g.graph_drf07_ring_copy_sync.single, "src_kv"));
    try enc.setTensor(dst_pool_kv, bufSlot(g.graph_drf07_ring_copy_sync.single, "dst_kv"));
    try enc.setTensorReadOnly(dep, bufSlot(g.graph_drf07_ring_copy_sync.single, "dep"));
    try enc.setTensor(sync_out, bufSlot(g.graph_drf07_ring_copy_sync.single, "sync_out"));
    try enc.setValue(g.Drf07RingCopySyncParams, &p, paramsSlot(g.graph_drf07_ring_copy_sync.single));
    try enc.dispatchThreadgroups(.{ 1, @intCast(2 * hkv), @intCast(m_limit) }, .{ @intCast(head_dim), 1, 1 });
}

pub fn launchDrf07PoolExportRow(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    pool_kv: qs.Tensor,
    meta: qs.Tensor,
    out_kv: qs.Tensor,
    hkv: i32,
    head_dim: i32,
    ring_cap: i32,
) !void {
    try validateRingShape(hkv, head_dim, ring_cap, ring_cap, 2);
    const pso = try cache.getOrCompileBundle(dev, .{
        .fn_name_z = fgen.drf07_ring_export_metal_fn,
        .msl_source = fgen.drf07_ring_export_metal_msl,
        .math_mode = fgen.drf07_ring_export_metal_math_mode,
    });
    const p: g.Drf07RingExportParams = .{
        .d_dim = @intCast(head_dim),
        .hkv = @intCast(hkv),
        .m_limit = @intCast(ring_cap),
        .ring_cap = @intCast(ring_cap),
        .mode = 2,
    };
    enc.setPipeline(pso);
    try enc.setTensorReadOnly(meta, bufSlot(g.graph_drf07_ring_export.single, "ring_meta"));
    try enc.setTensorReadOnly(pool_kv, bufSlot(g.graph_drf07_ring_export.single, "src_kv"));
    try enc.setTensor(out_kv, bufSlot(g.graph_drf07_ring_export.single, "dst_kv"));
    try enc.setValue(g.Drf07RingExportParams, &p, paramsSlot(g.graph_drf07_ring_export.single));
    try enc.dispatchThreadgroups(.{ 1, @intCast(2 * hkv), @intCast(ring_cap) }, .{ @intCast(head_dim), 1, 1 });
}

test "qwen4_fus_unit: PR 1b launch shape guards fail closed" {
    try validateEpi01Shape(16, 1, 4096);
    try std.testing.expectError(error.InvalidShape, validateEpi01Shape(0, 1, 4096));
    try std.testing.expectError(error.InvalidShape, validateEpi01Shape(16, 0, 4096));
    try std.testing.expectError(error.InvalidShape, validateEpi01Shape(16, 1, 0));

    try validateAtt02Shape(8, 64, 9856);
    try std.testing.expectError(error.InvalidShape, validateAtt02Shape(0, 64, 9856));
    try std.testing.expectError(error.InvalidShape, validateAtt02Shape(8, 0, 9856));
    try std.testing.expectError(error.InvalidShape, validateAtt02Shape(8, 63, 9856));
    try std.testing.expectError(error.InvalidShape, validateAtt02Shape(8, 64, 0));

    try validateAtt04Shape(32);
    try std.testing.expectError(error.InvalidShape, validateAtt04Shape(0));
    try std.testing.expectError(error.InvalidShape, validateAtt04Shape(-1));

    try std.testing.expectEqual(@as(u32, 8 * 6144), try validateDrf04Shape(8, 6144));
    try std.testing.expectEqual(@as(u32, 8 * 256), try validateDrf04Shape(8, 256));
    try std.testing.expectError(error.InvalidShape, validateDrf04Shape(0, 6144));
    try std.testing.expectError(error.InvalidShape, validateDrf04Shape(8, 0));
    try std.testing.expectError(error.InvalidShape, validateDrf04Shape(8, -1));
    try std.testing.expectError(error.InvalidShape, validateDrf04Shape(1 << 20, 6144));

    try validateHeadNormRopeShape(1, 32, 16, 2, 128);
    try validateHeadNormRopeShape(1, 32, 0, 2, 128);
    try std.testing.expectError(error.InvalidShape, validateHeadNormRopeShape(0, 32, 16, 2, 128));
    try std.testing.expectError(error.InvalidShape, validateHeadNormRopeShape(1, 32, 8, 2, 128));
    try std.testing.expectError(error.InvalidShape, validateHeadNormRopeShape(1, 32, 16, 4, 128));
    try std.testing.expectError(error.InvalidShape, validateHeadNormRopeShape(1, 32, 16, 2, 256));

    try validateRingShape(2, 128, 512, 128, 1);
    try std.testing.expectError(error.InvalidShape, validateRingShape(4, 128, 512, 128, 1));
    try std.testing.expectError(error.InvalidShape, validateRingShape(2, 256, 512, 128, 1));
    try std.testing.expectError(error.InvalidShape, validateRingShape(2, 128, 0, 128, 1));
    try std.testing.expectError(error.InvalidShape, validateRingShape(2, 128, 512, 128, 4));
}

test "qwen4_fus_unit: FUS2_PR1B_OWNERSHIP partitions 28 shapes into 19 fused_dag + 9 bespoke" {
    try std.testing.expectEqual(@as(usize, 28), FUS2_PR1B_OWNERSHIP.len);
    try std.testing.expectEqual(KernelOwner.fused_dag, comptime fus2Pr1bOwner("EPI-01", "M1"));
    try std.testing.expectEqual(KernelOwner.bespoke, comptime fus2Pr1bOwner("ATT-02", "posarr_Q1"));
    try std.testing.expectEqual(KernelOwner.fused_dag, comptime fus2Pr1bOwner("ATT-02", "posarr_Q16"));
    try std.testing.expectEqual(KernelOwner.fused_dag, comptime fus2Pr1bOwner("ATT-04", "B64"));
    try std.testing.expectEqual(KernelOwner.fused_dag, comptime fus2Pr1bOwner("DRF-04", "B1"));
    try std.testing.expectEqual(KernelOwner.bespoke, comptime fus2Pr1bOwner("DRF-05", "solo_B1"));
    try std.testing.expectEqual(KernelOwner.bespoke, comptime fus2Pr1bOwner("DRF-05", "batch_B4"));
    try std.testing.expectEqual(KernelOwner.bespoke, comptime fus2Pr1bOwner("DRF-06", "seq_B1"));
    try std.testing.expectEqual(KernelOwner.bespoke, comptime fus2Pr1bOwner("DRF-06", "seq_B8"));
    try std.testing.expectEqual(KernelOwner.bespoke, comptime fus2Pr1bOwner("DRF-06", "posarr_B1"));
    try std.testing.expectEqual(KernelOwner.bespoke, comptime fus2Pr1bOwner("DRF-06", "posarr_B8"));
    try std.testing.expectEqual(KernelOwner.fused_dag, comptime fus2Pr1bOwner("DRF-06", "posarr_u_B1"));
    try std.testing.expectEqual(KernelOwner.fused_dag, comptime fus2Pr1bOwner("DRF-06", "posarr_u_B8"));
    try std.testing.expectEqual(KernelOwner.bespoke, comptime fus2Pr1bOwner("DRF-06", "ring_write_inplace_B1"));
    try std.testing.expectEqual(KernelOwner.bespoke, comptime fus2Pr1bOwner("DRF-06", "ring_write_inplace_B8"));
    try std.testing.expectEqual(KernelOwner.fused_dag, comptime fus2Pr1bOwner("DRF-07", "ring_write_M8"));
    try std.testing.expectEqual(KernelOwner.fused_dag, comptime fus2Pr1bOwner("DRF-07", "pool_import_L128"));
    try std.testing.expectEqual(KernelOwner.fused_dag, comptime fus2Pr1bOwner("DRF-07", "pool_export_R2048"));
}
