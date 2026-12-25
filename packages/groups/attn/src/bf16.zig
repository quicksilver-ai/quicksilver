// SPDX-License-Identifier: Apache-2.0
//! Composable KGDAG BF16 attention dispatchers (`packages/groups/attn/`).
//! Dispatches strictly over `qs_fusion_generated` KGDAG pipelines with comptime ABI slot
//! binding derived from `graphs.zig`, fail-closed `op_contract` validation, and live Metal
//! PSO occupancy/SRAM floor checks (`<= 16 KiB`, `#488`).
//!
//! Families covered:
//!   - Dense Metal 4.0 NAX BF16 SDPA (`AttnDenseNaxBf16Core`: `dk128_dv128_wn{1,2}`, `dk192_dv128_wn1`;
//!     `dk192_dv128_wn2` & `dk256_dv256_wn2` remain standalone in `msl.zig`, tracked in `#1590`)
//!   - Split-KV Lane Attention (standalone partial `#1590` + hoisted KGDAG `AttnLaneTailBf16Core` `#488` + `AttnLaneMergeCore`)
//!   - Packed-Page Affine KV Attention (`AttnQkvPackedBf16Core` + `AttnSplitMergeCore`, `#488`)
//!   - PR-10 Batched Sparse+Dense Block Attention (`AttnSparseBlockBatchBf16Core` `b_cap <= 10` &
//!     `b_cap <= 5` strided + `AttnSplitMergeCore` interleaved `(pacc, pml)` loader)

const std = @import("std");
const qs = @import("quicksilver");
const msl = @import("quickgroup_attn_msl");
const fusion = @import("quickgroup_fusion");
const fusion_gen = @import("qs_fusion_generated");
const op_contract = qs.op_contract;
const graphs = @import("graphs.zig");
const shared = @import("shared.zig");

pub const SIMD_WIDTH: u32 = 32;

pub const DENSE_NAX_ENTRIES = [_][:0]const u8{
    fusion_gen.attn_dense_nax_bf16_dk128_dv128_wn1_metal_fn,
    fusion_gen.attn_dense_nax_bf16_dk128_dv128_wn2_metal_fn,
    fusion_gen.attn_dense_nax_bf16_dk192_dv128_wn1_metal_fn,
    // #1590 M5 Ultra speed exceptions (standalone Metal).
    "qs_attn_dense_nax_bf16_dk192_dv128_wn2",
    "qs_attn_dense_nax_bf16_dk256_dv256_wn2",
};

pub const LANE_ENTRIES = [_][:0]const u8{
    // #1590 M5 Ultra speed exception (standalone Metal).
    "qs_attn_lane_partial_d256_bf16",
    // #488 non-mixed register-hoisted KGDAG tail.
    fusion_gen.attn_lane_tail_d256_bf16_metal_fn,
};

pub const MERGE_ENTRIES = [_][:0]const u8{
    fusion_gen.attn_lane_merge_d256_bf16_metal_fn,
    fusion_gen.attn_split_merge_d128_bf16_metal_fn,
    fusion_gen.attn_split_merge_d256_bf16_metal_fn,
    fusion_gen.attn_pml_split_merge_d256_bf16_metal_fn,
};

pub const QKV_PACKED_ENTRIES = [_][:0]const u8{
    fusion_gen.attn_qkv_packed_d128_b4_g64_bf16_metal_fn,
    fusion_gen.attn_qkv_packed_d128_b8_g64_bf16_metal_fn,
    fusion_gen.attn_qkv_packed_d256_b4_g64_bf16_metal_fn,
    fusion_gen.attn_qkv_packed_d256_b8_g64_bf16_metal_fn,
};

pub const SPARSE_BLOCK_BATCH_ENTRIES = [_][:0]const u8{
    fusion_gen.attn_sparse_block_batch_b10_d256_bf16_metal_fn,
    fusion_gen.attn_sparse_block_batch_b5_strided_d256_bf16_metal_fn,
};

fn bufSlot(comptime root: fusion.tree.Root, comptime name: []const u8) u32 {
    comptime {
        @setEvalBranchQuota(200_000);
        const abi = fusion.params.deriveRootAbiLayout(root, .metal);
        for (abi.buffers) |b| {
            if (std.mem.eql(u8, b.name, name)) return @intCast(b.index);
        }
        @compileError("missing Metal buffer slot '" ++ name ++ "' in graph " ++ root.id());
    }
}

fn paramsSlot(comptime root: fusion.tree.Root) u32 {
    comptime {
        @setEvalBranchQuota(200_000);
        const abi = fusion.params.deriveRootAbiLayout(root, .metal);
        if (!abi.hasParamsBinding()) @compileError("graph has no Params binding: " ++ root.id());
        return @intCast(abi.params_buffer_index);
    }
}

fn checkPsoOccupancy(pso: qs.Pipeline, required_tg_threads: u32) qs.Error!void {
    if (pso.threadExecutionWidth() != SIMD_WIDTH) return qs.Error.UnsupportedOperation;
    if (pso.maxTotalThreadsPerThreadgroup() < required_tg_threads) return qs.Error.UnsupportedOperation;
    if (pso.staticThreadgroupMemoryLength()) |sram| {
        if (sram > shared.TGP_SRAM_LIMIT_BYTES) return qs.Error.UnsupportedOperation;
    }
}

/// Lightweight metadata descriptor extracted from `qs.Tensor` so pure validation helpers can be
/// exhaustively unit-tested headlessly without allocating GPU buffers.
pub const TensorMeta = struct {
    dtype: qs.DType,
    ndim: usize,
    shape: [8]usize = .{ 0, 0, 0, 0, 0, 0, 0, 0 },
    strides: [8]i64 = .{ 0, 0, 0, 0, 0, 0, 0, 0 },

    pub fn fromTensor(t: qs.Tensor) TensorMeta {
        var shape_u: [8]usize = .{ 0, 0, 0, 0, 0, 0, 0, 0 };
        const n: usize = @intCast(t.ndim);
        for (0..@min(n, 8)) |i| {
            if (t.shape[i] < 0) return .{ .dtype = t.dtype, .ndim = 0 };
            shape_u[i] = @intCast(t.shape[i]);
        }
        return .{
            .dtype = t.dtype,
            .ndim = n,
            .shape = shape_u,
            .strides = t.strides,
        };
    }

    pub fn contiguous(dtype: qs.DType, dims: []const usize) TensorMeta {
        var m: TensorMeta = .{ .dtype = dtype, .ndim = dims.len };
        var st: i64 = 1;
        var i: usize = dims.len;
        while (i > 0) {
            i -= 1;
            m.shape[i] = dims[i];
            m.strides[i] = st;
            st *= @intCast(dims[i]);
        }
        return m;
    }

    pub fn elemCount(self: TensorMeta) usize {
        if (self.ndim == 0) return 1;
        var n: usize = 1;
        for (self.shape[0..self.ndim]) |d| n *= d;
        return n;
    }

    pub fn isRowContiguous(self: TensorMeta) bool {
        if (self.ndim == 0) return true;
        var expected: i64 = 1;
        var i: usize = self.ndim;
        while (i > 0) {
            i -= 1;
            if (self.shape[i] > 1 and self.strides[i] != expected) return false;
            expected *= @intCast(self.shape[i]);
        }
        return true;
    }
};

fn layoutAll(comptime Route: type, comptime cap: op_contract.Layout) op_contract.LayoutCap(Route) {
    return comptime op_contract.LayoutCap(Route).initFill(cap);
}

const SingleAttnRoute = enum { nax };

// ============================================================================
// 1. Dense Metal 4.0 NAX BF16 SDPA (`AttnDenseNaxBf16Core`)
// ============================================================================

pub const DenseNaxVariant = enum(u8) {
    dk128_dv128_wn1,
    dk128_dv128_wn2,
    dk192_dv128_wn1,
    dk192_dv128_wn2,
    dk256_dv256_wn2,
};

pub const DenseNaxOpts = struct {
    scale: f32,
    causal: bool = true,
    window: u32 = 0,
    sinks: ?qs.Tensor = null,
    /// Optional explicit head-dim split (`1` or `2`); `null` selects `2` for `DK==256`, else `1`.
    wn_override: ?u32 = null,
    /// Optional explicit key-block range `[kb_begin, kb_end)` for key-range multi-pass handoff.
    kb_begin: u32 = 0,
    kb_end: ?u32 = null,
    first_pass: bool = true,
    last_pass: bool = true,
    state_in: ?qs.Tensor = null,
    state_out: ?qs.Tensor = null,
};

pub const DenseNaxPlan = struct {
    variant: DenseNaxVariant,
    fn_name: [:0]const u8,
    nq: u32,
    h: u32,
    b: u32,
    params: graphs.AttnDenseNaxBf16Params,
};

fn selectDenseNaxVariant(dk: u32, dv: u32, wn: u32) qs.Error!DenseNaxVariant {
    if (dk == 128 and dv == 128) return if (wn == 2) .dk128_dv128_wn2 else .dk128_dv128_wn1;
    if (dk == 192 and dv == 128) return if (wn == 2) .dk192_dv128_wn2 else .dk192_dv128_wn1;
    if (dk == 256 and dv == 256 and wn == 2) return .dk256_dv256_wn2;
    return qs.Error.UnsupportedOperation;
}

fn denseNaxFnName(v: DenseNaxVariant) [:0]const u8 {
    return switch (v) {
        .dk128_dv128_wn1 => fusion_gen.attn_dense_nax_bf16_dk128_dv128_wn1_metal_fn,
        .dk128_dv128_wn2 => fusion_gen.attn_dense_nax_bf16_dk128_dv128_wn2_metal_fn,
        .dk192_dv128_wn1 => fusion_gen.attn_dense_nax_bf16_dk192_dv128_wn1_metal_fn,
        .dk192_dv128_wn2 => "qs_attn_dense_nax_bf16_dk192_dv128_wn2",
        .dk256_dv256_wn2 => "qs_attn_dense_nax_bf16_dk256_dv256_wn2",
    };
}

pub fn validateDenseNaxMeta(
    q: TensorMeta,
    k: TensorMeta,
    v: TensorMeta,
    out: TensorMeta,
    sinks: ?TensorMeta,
    state_in: ?TensorMeta,
    state_out: ?TensorMeta,
    scale: f32,
    causal: bool,
    window: u32,
    wn_override: ?u32,
    kb_begin: u32,
    kb_end_opt: ?u32,
    first_pass: bool,
    last_pass: bool,
) qs.Error!DenseNaxPlan {
    if (q.ndim != 4 or k.ndim != 4 or v.ndim != 4 or out.ndim != 4) return qs.Error.InvalidShape;
    if (q.dtype != .bfloat16 or k.dtype != .bfloat16 or v.dtype != .bfloat16 or out.dtype != .bfloat16) {
        return qs.Error.InvalidDType;
    }
    if (q.strides[3] != 1 or k.strides[3] != 1 or v.strides[3] != 1 or out.strides[3] != 1) {
        return qs.Error.InvalidShape;
    }
    if (q.shape[0] == 0 or q.shape[1] == 0 or k.shape[1] == 0 or q.shape[2] == 0 or k.shape[2] == 0) {
        return qs.Error.InvalidShape;
    }
    if (q.shape[0] > std.math.maxInt(i32) or q.shape[1] > std.math.maxInt(i32) or
        q.shape[2] > std.math.maxInt(i32) or k.shape[2] > std.math.maxInt(i32))
    {
        return qs.Error.InvalidShape;
    }
    const B: u32 = @intCast(q.shape[0]);
    const H: u32 = @intCast(q.shape[1]);
    const qL: u32 = @intCast(q.shape[2]);
    const DK: u32 = @intCast(q.shape[3]);
    const HKV: u32 = @intCast(k.shape[1]);
    const kL: u32 = @intCast(k.shape[2]);
    const DV: u32 = @intCast(v.shape[3]);
    if (H % HKV != 0) return qs.Error.InvalidShape;
    if (k.shape[0] != q.shape[0] or v.shape[0] != q.shape[0] or v.shape[1] != k.shape[1] or v.shape[2] != k.shape[2]) {
        return qs.Error.InvalidShape;
    }
    if (k.shape[3] != q.shape[3]) return qs.Error.InvalidShape;
    if (out.shape[0] != q.shape[0] or out.shape[1] != q.shape[1] or out.shape[2] != q.shape[2] or out.shape[3] != v.shape[3]) {
        return qs.Error.InvalidShape;
    }
    if (causal and kL < qL) return qs.Error.InvalidShape;
    if (window > 0 and !causal) return qs.Error.InvalidShape;
    if (sinks) |sk| {
        if (sk.dtype != .bfloat16) return qs.Error.InvalidDType;
        if (!sk.isRowContiguous() or sk.elemCount() < H) return qs.Error.InvalidShape;
    }

    const wn: u32 = wn_override orelse (if (DK == 256) 2 else 1);
    if (wn != 1 and wn != 2) return qs.Error.InvalidShape;
    const wm: u32 = 4 / wn;
    const bq: u32 = 16 * wm;
    const nq: u32 = shared.ceilDiv(qL, bq);
    const nq_aligned: u32 = qL / bq;
    const nk: u32 = shared.ceilDiv(kL, shared.DENSE_BK);
    const nk_aligned: u32 = kL / shared.DENSE_BK;
    const kb_end: u32 = kb_end_opt orelse nk;
    if (kb_begin > kb_end or kb_end > nk) return qs.Error.InvalidShape;

    const state_needed: usize = @as(usize, B) * H * nq * bq * (DV + 2);
    if (!first_pass) {
        const si = state_in orelse return qs.Error.InvalidShape;
        if (si.dtype != .float32) return qs.Error.InvalidDType;
        if (!si.isRowContiguous() or si.elemCount() < state_needed) return qs.Error.InvalidShape;
    }
    if (!last_pass) {
        const so = state_out orelse return qs.Error.InvalidShape;
        if (so.dtype != .float32) return qs.Error.InvalidDType;
        if (!so.isRowContiguous() or so.elemCount() < state_needed) return qs.Error.InvalidShape;
    }

    const variant = try selectDenseNaxVariant(DK, DV, wn);

    var flags: u32 = 0;
    if (causal) flags |= shared.DenseNaxFlags.CAUSAL;
    if (sinks != null) flags |= shared.DenseNaxFlags.HAS_SINKS;
    if (first_pass) flags |= shared.DenseNaxFlags.FIRST_PASS;
    if (last_pass) flags |= shared.DenseNaxFlags.LAST_PASS;
    if (qL % bq == 0) flags |= shared.DenseNaxFlags.ALIGN_Q;
    if (kL % shared.DENSE_BK == 0) flags |= shared.DenseNaxFlags.ALIGN_K;

    const qL_off: i32 = @as(i32, @intCast(kL)) - @as(i32, @intCast(qL));
    const q0 = shared.splitI64(q.strides[0]);
    const q1 = shared.splitI64(q.strides[1]);
    const q2 = shared.splitI64(q.strides[2]);
    const k0 = shared.splitI64(k.strides[0]);
    const k1 = shared.splitI64(k.strides[1]);
    const k2 = shared.splitI64(k.strides[2]);
    const v0 = shared.splitI64(v.strides[0]);
    const v1 = shared.splitI64(v.strides[1]);
    const v2 = shared.splitI64(v.strides[2]);
    const o0 = shared.splitI64(out.strides[0]);
    const o1 = shared.splitI64(out.strides[1]);
    const o2 = shared.splitI64(out.strides[2]);

    return .{
        .variant = variant,
        .fn_name = denseNaxFnName(variant),
        .nq = nq,
        .h = H,
        .b = B,
        .params = .{
            .B = @intCast(B),
            .H = @intCast(H),
            .DK = @intCast(DK),
            .DV = @intCast(DV),
            .qL = @intCast(qL),
            .kL = @intCast(kL),
            .gqa_factor = @intCast(H / HKV),
            .scale = scale,
            .NQ = @intCast(nq),
            .NK = @intCast(nk),
            .NQ_aligned = @intCast(nq_aligned),
            .NK_aligned = @intCast(nk_aligned),
            .qL_rem = @intCast(qL - nq_aligned * bq),
            .kL_rem = @intCast(kL - nk_aligned * shared.DENSE_BK),
            .qL_off = qL_off,
            .kb_begin = @intCast(kb_begin),
            .kb_end = @intCast(kb_end),
            .window = @intCast(window),
            .flags = flags,
            .q_str0_lo = q0[0],
            .q_str0_hi = q0[1],
            .q_str1_lo = q1[0],
            .q_str1_hi = q1[1],
            .q_str2_lo = q2[0],
            .q_str2_hi = q2[1],
            .k_str0_lo = k0[0],
            .k_str0_hi = k0[1],
            .k_str1_lo = k1[0],
            .k_str1_hi = k1[1],
            .k_str2_lo = k2[0],
            .k_str2_hi = k2[1],
            .v_str0_lo = v0[0],
            .v_str0_hi = v0[1],
            .v_str1_lo = v1[0],
            .v_str1_hi = v1[1],
            .v_str2_lo = v2[0],
            .v_str2_hi = v2[1],
            .o_str0_lo = o0[0],
            .o_str0_hi = o0[1],
            .o_str1_lo = o1[0],
            .o_str1_hi = o1[1],
            .o_str2_lo = o2[0],
            .o_str2_hi = o2[1],
        },
    };
}

const DENSE_NAX_ARG = enum { q, k, v, sinks, state_in, out, state_out };
const DenseNaxScalars = struct {
    h: u32,
    state_needed: u64,
};
const dense_nax_contract = op_contract.OpContract(DENSE_NAX_ARG, SingleAttnRoute, DenseNaxScalars, void){
    .args = .init(.{
        .q = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(4), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = layoutAll(SingleAttnRoute, .inner_unit), .extent = .at_least, .in_place_with = null },
        .k = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(4), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = layoutAll(SingleAttnRoute, .inner_unit), .extent = .at_least, .in_place_with = null },
        .v = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(4), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = layoutAll(SingleAttnRoute, .inner_unit), .extent = .at_least, .in_place_with = null },
        .sinks = .{ .role = .buffer_ro, .required = false, .rank = .at_least_1, .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = layoutAll(SingleAttnRoute, .row_contiguous), .extent = .at_least, .in_place_with = null },
        .state_in = .{ .role = .buffer_ro, .required = false, .rank = .at_least_1, .dtypes = op_contract.DTypeSet.only(.float32), .dtype_as = null, .layout = layoutAll(SingleAttnRoute, .row_contiguous), .extent = .at_least, .in_place_with = null },
        .out = .{ .role = .buffer_wo, .required = true, .rank = op_contract.Rank.exact(4), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = layoutAll(SingleAttnRoute, .inner_unit), .extent = .at_least, .in_place_with = null },
        .state_out = .{ .role = .buffer_rw, .required = false, .rank = .at_least_1, .dtypes = op_contract.DTypeSet.only(.float32), .dtype_as = null, .layout = layoutAll(SingleAttnRoute, .row_contiguous), .extent = .at_least, .in_place_with = @intFromEnum(DENSE_NAX_ARG.state_in) },
    }),
    .kernels = .init(.{
        .nax = &DENSE_NAX_ENTRIES,
    }),
    .dims = struct {
        fn check(facts: *const op_contract.Facts(DENSE_NAX_ARG), s: DenseNaxScalars) op_contract.Error!op_contract.Need(DENSE_NAX_ARG, void) {
            return .{
                .dims = {},
                .elems = .init(.{
                    .q = try op_contract.checkedElemCount(facts.get(.q).?),
                    .k = try op_contract.checkedElemCount(facts.get(.k).?),
                    .v = try op_contract.checkedElemCount(facts.get(.v).?),
                    .sinks = s.h,
                    .state_in = s.state_needed,
                    .out = try op_contract.checkedElemCount(facts.get(.out).?),
                    .state_out = s.state_needed,
                }),
            };
        }
    }.check,
};

fn dispatchDenseNaxGraph(
    comptime g: fusion.tree.Graph,
    comptime fn_z: [:0]const u8,
    comptime msl_src: []const u8,
    comptime mode: qs.MathMode,
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    ticket: anytype,
    q: qs.Tensor,
    k: qs.Tensor,
    v: qs.Tensor,
    out: qs.Tensor,
    opts: DenseNaxOpts,
    plan: DenseNaxPlan,
) qs.Error!void {
    const root = g.single;
    const pso = try cache.getOrCompileBundle(dev, .{ .fn_name_z = fn_z, .msl_source = msl_src, .math_mode = mode });
    try checkPsoOccupancy(pso, shared.DENSE_THREADS);
    try enc.bindPipeline(ticket, pso);
    try enc.setTensorReadOnly(q, comptime bufSlot(root, "q"));
    try enc.setTensorReadOnly(k, comptime bufSlot(root, "k"));
    try enc.setTensorReadOnly(v, comptime bufSlot(root, "v"));
    try enc.setTensorReadOnly(opts.sinks orelse q, comptime bufSlot(root, "sinks"));
    try enc.setTensorReadOnly(opts.state_in orelse out, comptime bufSlot(root, "state_in"));
    try enc.setTensor(out, comptime bufSlot(root, "out"));
    try enc.setTensor(opts.state_out orelse out, comptime bufSlot(root, "state_out"));
    try enc.setValue(graphs.AttnDenseNaxBf16Params, &plan.params, comptime paramsSlot(root));
    try enc.launchThreadgroups(ticket, .{ plan.nq, plan.h, plan.b }, .{ shared.DENSE_THREADS, 1, 1 });
}

fn dispatchDenseNaxStandalone(
    fn_z: [:0]const u8,
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    ticket: anytype,
    q: qs.Tensor,
    k: qs.Tensor,
    v: qs.Tensor,
    out: qs.Tensor,
    opts: DenseNaxOpts,
    plan: DenseNaxPlan,
) qs.Error!void {
    const pso = try cache.getOrCompileBundle(dev, .{
        .fn_name_z = fn_z,
        .msl_source = msl.DENSE_NAX_UNIT_MSL,
        .math_mode = .precise,
    });
    try checkPsoOccupancy(pso, shared.DENSE_THREADS);
    const sp: shared.QsAttnDenseNaxParams = .{
        .B = plan.params.B,
        .H = plan.params.H,
        .DK = plan.params.DK,
        .DV = plan.params.DV,
        .qL = plan.params.qL,
        .kL = plan.params.kL,
        .gqa_factor = plan.params.gqa_factor,
        .scale = plan.params.scale,
        .NQ = plan.params.NQ,
        .NK = plan.params.NK,
        .NQ_aligned = plan.params.NQ_aligned,
        .NK_aligned = plan.params.NK_aligned,
        .qL_rem = plan.params.qL_rem,
        .kL_rem = plan.params.kL_rem,
        .qL_off = plan.params.qL_off,
        .kb_begin = plan.params.kb_begin,
        .kb_end = plan.params.kb_end,
        .window = plan.params.window,
        .flags = plan.params.flags,
        .q_str = .{ q.strides[0], q.strides[1], q.strides[2] },
        .k_str = .{ k.strides[0], k.strides[1], k.strides[2] },
        .v_str = .{ v.strides[0], v.strides[1], v.strides[2] },
        .o_str = .{ out.strides[0], out.strides[1], out.strides[2] },
    };
    try enc.bindPipeline(ticket, pso);
    try enc.setTensorReadOnly(q, 0);
    try enc.setTensorReadOnly(k, 1);
    try enc.setTensorReadOnly(v, 2);
    try enc.setTensorReadOnly(opts.sinks orelse q, 3);
    try enc.setTensorReadOnly(opts.state_in orelse out, 4);
    try enc.setTensor(out, 5);
    try enc.setTensor(opts.state_out orelse out, 6);
    try enc.setValue(shared.QsAttnDenseNaxParams, &sp, 7);
    try enc.launchThreadgroups(ticket, .{ plan.nq, plan.h, plan.b }, .{ shared.DENSE_THREADS, 1, 1 });
}

/// Dispatch one pass of composable Metal 4.0 NAX BF16 Dense SDPA.
pub fn denseNaxSdpaPass(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    q: qs.Tensor,
    k: qs.Tensor,
    v: qs.Tensor,
    out: qs.Tensor,
    opts: DenseNaxOpts,
) qs.Error!void {
    if (!dev.info.supportsNax()) return qs.Error.UnsupportedOperation;
    const plan = try validateDenseNaxMeta(
        TensorMeta.fromTensor(q),
        TensorMeta.fromTensor(k),
        TensorMeta.fromTensor(v),
        TensorMeta.fromTensor(out),
        if (opts.sinks) |t| TensorMeta.fromTensor(t) else null,
        if (opts.state_in) |t| TensorMeta.fromTensor(t) else null,
        if (opts.state_out) |t| TensorMeta.fromTensor(t) else null,
        opts.scale,
        opts.causal,
        opts.window,
        opts.wn_override,
        opts.kb_begin,
        opts.kb_end,
        opts.first_pass,
        opts.last_pass,
    );

    const wn: u32 = opts.wn_override orelse (if (plan.params.DK == 256) 2 else 1);
    const bq: u32 = 16 * (4 / wn);
    const state_needed: u64 = @as(u64, plan.b) * @as(u64, plan.h) * @as(u64, plan.nq) * @as(u64, bq) * @as(u64, @intCast(plan.params.DV + 2));
    const facts: op_contract.Facts(DENSE_NAX_ARG) = .init(.{
        .q = q.facts(),
        .k = k.facts(),
        .v = v.facts(),
        .sinks = if (opts.sinks) |t| t.facts() else null,
        .state_in = if (!opts.first_pass) (if (opts.state_in) |t| t.facts() else null) else null,
        .out = out.facts(),
        .state_out = if (!opts.last_pass) (if (opts.state_out) |t| t.facts() else null) else null,
    });
    const val = try op_contract.validate(&dense_nax_contract, .nax, &facts, .{ .h = plan.h, .state_needed = state_needed });
    const ticket = val.ticket();

    switch (plan.variant) {
        .dk128_dv128_wn1 => try dispatchDenseNaxGraph(
            graphs.graph_attn_dense_nax_bf16_dk128_dv128_wn1,
            fusion_gen.attn_dense_nax_bf16_dk128_dv128_wn1_metal_fn,
            fusion_gen.attn_dense_nax_bf16_dk128_dv128_wn1_metal_msl,
            fusion_gen.attn_dense_nax_bf16_dk128_dv128_wn1_metal_math_mode,
            dev,
            cache,
            enc,
            ticket,
            q,
            k,
            v,
            out,
            opts,
            plan,
        ),
        .dk128_dv128_wn2 => try dispatchDenseNaxGraph(
            graphs.graph_attn_dense_nax_bf16_dk128_dv128_wn2,
            fusion_gen.attn_dense_nax_bf16_dk128_dv128_wn2_metal_fn,
            fusion_gen.attn_dense_nax_bf16_dk128_dv128_wn2_metal_msl,
            fusion_gen.attn_dense_nax_bf16_dk128_dv128_wn2_metal_math_mode,
            dev,
            cache,
            enc,
            ticket,
            q,
            k,
            v,
            out,
            opts,
            plan,
        ),
        .dk192_dv128_wn1 => try dispatchDenseNaxGraph(
            graphs.graph_attn_dense_nax_bf16_dk192_dv128_wn1,
            fusion_gen.attn_dense_nax_bf16_dk192_dv128_wn1_metal_fn,
            fusion_gen.attn_dense_nax_bf16_dk192_dv128_wn1_metal_msl,
            fusion_gen.attn_dense_nax_bf16_dk192_dv128_wn1_metal_math_mode,
            dev,
            cache,
            enc,
            ticket,
            q,
            k,
            v,
            out,
            opts,
            plan,
        ),
        // #1590 M5 Ultra speed exceptions: keep standalone Metal until closed.
        .dk192_dv128_wn2 => try dispatchDenseNaxStandalone(
            "qs_attn_dense_nax_bf16_dk192_dv128_wn2",
            dev,
            cache,
            enc,
            ticket,
            q,
            k,
            v,
            out,
            opts,
            plan,
        ),
        .dk256_dv256_wn2 => try dispatchDenseNaxStandalone(
            "qs_attn_dense_nax_bf16_dk256_dv256_wn2",
            dev,
            cache,
            enc,
            ticket,
            q,
            k,
            v,
            out,
            opts,
            plan,
        ),
    }
}

// ============================================================================
// 2. Split-KV Lane Attention (standalone partial [#1590] + hoisted KGDAG tail [#488] + KGDAG merge)
// ============================================================================

const LANE_PARTIAL_ARG = enum { q, k, v, poa, pma, pla };
const lane_partial_contract = op_contract.OpContract(LANE_PARTIAL_ARG, SingleAttnRoute, void, void){
    .args = .init(.{
        .q = .{ .role = .buffer_ro, .required = true, .rank = .at_least_1, .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = layoutAll(SingleAttnRoute, .row_contiguous), .extent = .at_least, .in_place_with = null },
        .k = .{ .role = .buffer_ro, .required = true, .rank = .at_least_1, .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = layoutAll(SingleAttnRoute, .inner_unit), .extent = .at_least, .in_place_with = null },
        .v = .{ .role = .buffer_ro, .required = true, .rank = .at_least_1, .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = layoutAll(SingleAttnRoute, .inner_unit), .extent = .at_least, .in_place_with = null },
        .poa = .{ .role = .buffer_wo, .required = true, .rank = .at_least_1, .dtypes = op_contract.DTypeSet.only(.float32), .dtype_as = null, .layout = layoutAll(SingleAttnRoute, .row_contiguous), .extent = .at_least, .in_place_with = null },
        .pma = .{ .role = .buffer_wo, .required = true, .rank = .at_least_1, .dtypes = op_contract.DTypeSet.only(.float32), .dtype_as = null, .layout = layoutAll(SingleAttnRoute, .row_contiguous), .extent = .at_least, .in_place_with = null },
        .pla = .{ .role = .buffer_wo, .required = true, .rank = .at_least_1, .dtypes = op_contract.DTypeSet.only(.float32), .dtype_as = null, .layout = layoutAll(SingleAttnRoute, .row_contiguous), .extent = .at_least, .in_place_with = null },
    }),
    .kernels = .init(.{ .nax = &.{"qs_attn_lane_partial_d256_bf16"} }),
    .dims = struct {
        fn check(_: *const op_contract.Facts(LANE_PARTIAL_ARG), _: void) op_contract.Error!op_contract.Need(LANE_PARTIAL_ARG, void) {
            return .{ .dims = {}, .elems = .initFill(1) };
        }
    }.check,
};

const LANE_TAIL_ARG = enum { q, k, v, paths, depths, poa, pma, pla, pob, pmb, plb };
const lane_tail_contract = op_contract.OpContract(LANE_TAIL_ARG, SingleAttnRoute, void, void){
    .args = .init(.{
        .q = .{ .role = .buffer_ro, .required = true, .rank = .at_least_1, .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = layoutAll(SingleAttnRoute, .row_contiguous), .extent = .at_least, .in_place_with = null },
        .k = .{ .role = .buffer_ro, .required = true, .rank = .at_least_1, .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = layoutAll(SingleAttnRoute, .inner_unit), .extent = .at_least, .in_place_with = null },
        .v = .{ .role = .buffer_ro, .required = true, .rank = .at_least_1, .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = layoutAll(SingleAttnRoute, .inner_unit), .extent = .at_least, .in_place_with = null },
        .paths = .{ .role = .buffer_ro, .required = true, .rank = .at_least_1, .dtypes = op_contract.DTypeSet.only(.int32), .dtype_as = null, .layout = layoutAll(SingleAttnRoute, .row_contiguous), .extent = .at_least, .in_place_with = null },
        .depths = .{ .role = .buffer_ro, .required = true, .rank = .at_least_1, .dtypes = op_contract.DTypeSet.only(.int32), .dtype_as = null, .layout = layoutAll(SingleAttnRoute, .row_contiguous), .extent = .at_least, .in_place_with = null },
        .poa = .{ .role = .buffer_ro, .required = true, .rank = .at_least_1, .dtypes = op_contract.DTypeSet.only(.float32), .dtype_as = null, .layout = layoutAll(SingleAttnRoute, .row_contiguous), .extent = .at_least, .in_place_with = null },
        .pma = .{ .role = .buffer_ro, .required = true, .rank = .at_least_1, .dtypes = op_contract.DTypeSet.only(.float32), .dtype_as = null, .layout = layoutAll(SingleAttnRoute, .row_contiguous), .extent = .at_least, .in_place_with = null },
        .pla = .{ .role = .buffer_ro, .required = true, .rank = .at_least_1, .dtypes = op_contract.DTypeSet.only(.float32), .dtype_as = null, .layout = layoutAll(SingleAttnRoute, .row_contiguous), .extent = .at_least, .in_place_with = null },
        .pob = .{ .role = .buffer_wo, .required = true, .rank = .at_least_1, .dtypes = op_contract.DTypeSet.only(.float32), .dtype_as = null, .layout = layoutAll(SingleAttnRoute, .row_contiguous), .extent = .at_least, .in_place_with = null },
        .pmb = .{ .role = .buffer_wo, .required = true, .rank = .at_least_1, .dtypes = op_contract.DTypeSet.only(.float32), .dtype_as = null, .layout = layoutAll(SingleAttnRoute, .row_contiguous), .extent = .at_least, .in_place_with = null },
        .plb = .{ .role = .buffer_wo, .required = true, .rank = .at_least_1, .dtypes = op_contract.DTypeSet.only(.float32), .dtype_as = null, .layout = layoutAll(SingleAttnRoute, .row_contiguous), .extent = .at_least, .in_place_with = null },
    }),
    .kernels = .init(.{ .nax = &.{fusion_gen.attn_lane_tail_d256_bf16_metal_fn} }),
    .dims = struct {
        fn check(_: *const op_contract.Facts(LANE_TAIL_ARG), _: void) op_contract.Error!op_contract.Need(LANE_TAIL_ARG, void) {
            return .{ .dims = {}, .elems = .initFill(1) };
        }
    }.check,
};

const LANE_MERGE_ARG = enum { poa, pma, pla, pob, pmb, plb, out };
const lane_merge_contract = op_contract.OpContract(LANE_MERGE_ARG, SingleAttnRoute, void, void){
    .args = .init(.{
        .poa = .{ .role = .buffer_ro, .required = true, .rank = .at_least_1, .dtypes = op_contract.DTypeSet.only(.float32), .dtype_as = null, .layout = layoutAll(SingleAttnRoute, .row_contiguous), .extent = .at_least, .in_place_with = null },
        .pma = .{ .role = .buffer_ro, .required = true, .rank = .at_least_1, .dtypes = op_contract.DTypeSet.only(.float32), .dtype_as = null, .layout = layoutAll(SingleAttnRoute, .row_contiguous), .extent = .at_least, .in_place_with = null },
        .pla = .{ .role = .buffer_ro, .required = true, .rank = .at_least_1, .dtypes = op_contract.DTypeSet.only(.float32), .dtype_as = null, .layout = layoutAll(SingleAttnRoute, .row_contiguous), .extent = .at_least, .in_place_with = null },
        .pob = .{ .role = .buffer_ro, .required = true, .rank = .at_least_1, .dtypes = op_contract.DTypeSet.only(.float32), .dtype_as = null, .layout = layoutAll(SingleAttnRoute, .row_contiguous), .extent = .at_least, .in_place_with = null },
        .pmb = .{ .role = .buffer_ro, .required = true, .rank = .at_least_1, .dtypes = op_contract.DTypeSet.only(.float32), .dtype_as = null, .layout = layoutAll(SingleAttnRoute, .row_contiguous), .extent = .at_least, .in_place_with = null },
        .plb = .{ .role = .buffer_ro, .required = true, .rank = .at_least_1, .dtypes = op_contract.DTypeSet.only(.float32), .dtype_as = null, .layout = layoutAll(SingleAttnRoute, .row_contiguous), .extent = .at_least, .in_place_with = null },
        .out = .{ .role = .buffer_wo, .required = true, .rank = .at_least_1, .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = layoutAll(SingleAttnRoute, .row_contiguous), .extent = .at_least, .in_place_with = null },
    }),
    .kernels = .init(.{ .nax = &.{fusion_gen.attn_lane_merge_d256_bf16_metal_fn} }),
    .dims = struct {
        fn check(_: *const op_contract.Facts(LANE_MERGE_ARG), _: void) op_contract.Error!op_contract.Need(LANE_MERGE_ARG, void) {
            return .{ .dims = {}, .elems = .initFill(1) };
        }
    }.check,
};

/// Scratch buffers required by `laneAttnSdpaD256`.
pub const LaneScratch = struct {
    poa: qs.Tensor,
    pma: qs.Tensor,
    pla: qs.Tensor,
    pob: qs.Tensor,
    pmb: qs.Tensor,
    plb: qs.Tensor,
};

pub const LaneScratchMeta = struct {
    poa: TensorMeta,
    pma: TensorMeta,
    pla: TensorMeta,
    pob: TensorMeta,
    pmb: TensorMeta,
    plb: TensorMeta,

    pub fn fromScratch(s: LaneScratch) LaneScratchMeta {
        return .{
            .poa = TensorMeta.fromTensor(s.poa),
            .pma = TensorMeta.fromTensor(s.pma),
            .pla = TensorMeta.fromTensor(s.pla),
            .pob = TensorMeta.fromTensor(s.pob),
            .pmb = TensorMeta.fromTensor(s.pmb),
            .plb = TensorMeta.fromTensor(s.plb),
        };
    }
};

pub const LaneGeometry = struct {
    hkv: u32,
    gqa: u32,
    w: u32,
    committed: u32,
    pt: u32,
    ca: u32,
    ncb: u32,
    sga: u32,
    rpa: u32,
    sg: u32,
};

pub fn computeLaneGeometry(h: u32, hkv: u32, w: u32, committed: u32, max_depth: u32) qs.Error!LaneGeometry {
    if (h == 0 or hkv == 0 or h % hkv != 0 or w == 0) return qs.Error.InvalidShape;
    const gqa = h / hkv;
    if (gqa > shared.LANE_MAX_GQA) return qs.Error.InvalidShape;
    const total_u64: u64 = @as(u64, committed) + @as(u64, max_depth);
    if (total_u64 > std.math.maxInt(u32) - 1) return qs.Error.InvalidShape;
    const pt = (committed / shared.LANE_TK) * shared.LANE_TK;
    const ca = shared.ceilDiv(pt, shared.LANE_CK);
    const ncb: u32 = @intCast((total_u64 / shared.LANE_CK) - (pt / shared.LANE_CK) + 1);
    const sga = shared.ceilDiv(gqa * w, 16);
    const rpa = 16 * sga;
    const sg = @min(sga, shared.LANE_TILES_PER_GROUP);
    return .{
        .hkv = hkv,
        .gqa = gqa,
        .w = w,
        .committed = committed,
        .pt = pt,
        .ca = ca,
        .ncb = ncb,
        .sga = sga,
        .rpa = rpa,
        .sg = sg,
    };
}

pub fn validateLaneMeta(
    q: TensorMeta,
    k: TensorMeta,
    v: TensorMeta,
    paths: TensorMeta,
    depths: TensorMeta,
    out: TensorMeta,
    scratch: LaneScratchMeta,
    committed: u32,
    max_depth: u32,
) qs.Error!LaneGeometry {
    if (q.ndim != 4 or k.ndim != 4 or v.ndim != 4 or out.ndim != 4) return qs.Error.InvalidShape;
    if (q.dtype != .bfloat16 or k.dtype != .bfloat16 or v.dtype != .bfloat16 or out.dtype != .bfloat16) {
        return qs.Error.InvalidDType;
    }
    if (paths.dtype != .int32 or depths.dtype != .int32) return qs.Error.InvalidDType;
    if (!q.isRowContiguous() or !out.isRowContiguous()) return qs.Error.InvalidShape;
    if (k.strides[3] != 1 or v.strides[3] != 1) return qs.Error.InvalidShape;
    if (q.shape[0] != 1 or k.shape[0] != 1 or v.shape[0] != 1 or out.shape[0] != 1) return qs.Error.InvalidShape;
    if (q.shape[3] != 256 or k.shape[3] != 256 or v.shape[3] != 256 or out.shape[3] != 256) return qs.Error.InvalidShape;
    if (v.shape[1] != k.shape[1] or v.shape[2] != k.shape[2]) return qs.Error.InvalidShape;
    if (out.shape[1] != q.shape[1] or out.shape[2] != q.shape[2]) return qs.Error.InvalidShape;

    const min_k_len: u64 = @as(u64, committed) + @as(u64, max_depth) + 1;
    if (k.shape[2] < min_k_len) return qs.Error.InvalidShape;

    const H: u32 = @intCast(q.shape[1]);
    const W: u32 = @intCast(q.shape[2]);
    const HKV: u32 = @intCast(k.shape[1]);
    const geo = try computeLaneGeometry(H, HKV, W, committed, max_depth);

    if (paths.ndim != 2 or !paths.isRowContiguous()) return qs.Error.InvalidShape;
    if (paths.shape[0] != W or paths.shape[1] != @as(usize, max_depth) + 1) return qs.Error.InvalidShape;
    if (depths.ndim != 1 or !depths.isRowContiguous() or depths.shape[0] != W) return qs.Error.InvalidShape;

    const scratch_tensors = [_]TensorMeta{
        scratch.poa,
        scratch.pma,
        scratch.pla,
        scratch.pob,
        scratch.pmb,
        scratch.plb,
    };
    for (scratch_tensors) |st| {
        if (st.dtype != .float32) return qs.Error.InvalidDType;
        if (!st.isRowContiguous()) return qs.Error.InvalidShape;
    }

    const ca_alloc: usize = @max(@as(usize, geo.ca), 1);
    const a_rows: usize = @as(usize, geo.hkv) * ca_alloc * @as(usize, geo.rpa);
    const b_rows: usize = @as(usize, geo.hkv) * @as(usize, geo.ncb) * @as(usize, geo.w) * 16;
    if (scratch.poa.elemCount() < a_rows * 256 or
        scratch.pma.elemCount() < a_rows or
        scratch.pla.elemCount() < a_rows or
        scratch.pob.elemCount() < b_rows * 256 or
        scratch.pmb.elemCount() < b_rows or
        scratch.plb.elemCount() < b_rows)
    {
        return qs.Error.InvalidShape;
    }
    return geo;
}

/// Dispatch split-KV Lane Attention (`D=256`, `CK=512`, `TK=64`) over `q [1, H, W, 256]` and
/// strided `k, v [1, HKV, L, 256]`, using caller-provided scratch buffers for partials.
pub fn laneAttnSdpaD256(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    q: qs.Tensor,
    k: qs.Tensor,
    v: qs.Tensor,
    paths: qs.Tensor,
    depths: qs.Tensor,
    out: qs.Tensor,
    scratch: LaneScratch,
    committed: u32,
    max_depth: u32,
    scale: f32,
) qs.Error!void {
    if (!dev.info.supportsNax()) return qs.Error.UnsupportedOperation;
    const geo = try validateLaneMeta(
        TensorMeta.fromTensor(q),
        TensorMeta.fromTensor(k),
        TensorMeta.fromTensor(v),
        TensorMeta.fromTensor(paths),
        TensorMeta.fromTensor(depths),
        TensorMeta.fromTensor(out),
        LaneScratchMeta.fromScratch(scratch),
        committed,
        max_depth,
    );

    const k_sh = shared.splitI64(k.strides[1]);
    const k_ss = shared.splitI64(k.strides[2]);
    const v_sh = shared.splitI64(v.strides[1]);
    const v_ss = shared.splitI64(v.strides[2]);

    if (geo.ca > 0) {
        // #1590 M5 Ultra speed exception: keep standalone `qs_attn_lane_partial_d256_bf16`.
        const pf: op_contract.Facts(LANE_PARTIAL_ARG) = .init(.{
            .q = q.facts(),
            .k = k.facts(),
            .v = v.facts(),
            .poa = scratch.poa.facts(),
            .pma = scratch.pma.facts(),
            .pla = scratch.pla.facts(),
        });
        const vp = try op_contract.validate(&lane_partial_contract, .nax, &pf, {});
        const tp_ticket = vp.ticket();
        const pso_p = try cache.getOrCompileBundle(dev, .{
            .fn_name_z = "qs_attn_lane_partial_d256_bf16",
            .msl_source = msl.LANE_UNIT_MSL,
            .math_mode = .mlx_safe,
        });
        try checkPsoOccupancy(pso_p, geo.sg * SIMD_WIDTH);
        const pp: shared.QsAttnLanePartialParams = .{
            .L = @intCast(geo.pt),
            .nch = @intCast(geo.ca),
            .nq = @intCast(geo.w),
            .sga = @intCast(geo.sga),
            .gqa = @intCast(geo.gqa),
            .sg = @intCast(geo.sg),
            .scale = scale,
            .k_sh = k.strides[1],
            .k_ss = k.strides[2],
            .v_sh = v.strides[1],
            .v_ss = v.strides[2],
        };
        try enc.bindPipeline(tp_ticket, pso_p);
        try enc.setTensorReadOnly(q, 0);
        try enc.setTensorReadOnly(k, 1);
        try enc.setTensorReadOnly(v, 2);
        try enc.setTensor(scratch.poa, 3);
        try enc.setTensor(scratch.pma, 4);
        try enc.setTensor(scratch.pla, 5);
        try enc.setValue(shared.QsAttnLanePartialParams, &pp, 6);
        try enc.launchThreadgroups(tp_ticket, .{ geo.hkv, geo.ca, shared.ceilDiv(geo.sga, geo.sg) }, .{ geo.sg * SIMD_WIDTH, 1, 1 });
        enc.memoryBarrierBuffers();
    }

    {
        const tf: op_contract.Facts(LANE_TAIL_ARG) = .init(.{
            .q = q.facts(),
            .k = k.facts(),
            .v = v.facts(),
            .paths = paths.facts(),
            .depths = depths.facts(),
            .poa = scratch.poa.facts(),
            .pma = scratch.pma.facts(),
            .pla = scratch.pla.facts(),
            .pob = scratch.pob.facts(),
            .pmb = scratch.pmb.facts(),
            .plb = scratch.plb.facts(),
        });
        const vt = try op_contract.validate(&lane_tail_contract, .nax, &tf, {});
        const tt_ticket = vt.ticket();
        const root_t = graphs.graph_attn_lane_tail_d256_bf16.single;
        const pso_t = try cache.getOrCompileBundle(dev, .{
            .fn_name_z = fusion_gen.attn_lane_tail_d256_bf16_metal_fn,
            .msl_source = fusion_gen.attn_lane_tail_d256_bf16_metal_msl,
            .math_mode = fusion_gen.attn_lane_tail_d256_bf16_metal_math_mode,
        });
        try checkPsoOccupancy(pso_t, shared.LANE_TAIL_SG * SIMD_WIDTH);
        const tp: graphs.AttnLaneTailParams = .{
            .P = @intCast(geo.committed),
            .PT = @intCast(geo.pt),
            .W = @intCast(geo.w),
            .ncb = @intCast(geo.ncb),
            .ca = @intCast(geo.ca),
            .rpa = @intCast(geo.rpa),
            .gqa = @intCast(geo.gqa),
            .maxd = @intCast(max_depth + 1),
            .tsg = @intCast(shared.LANE_TAIL_SG),
            .scale = scale,
            .k_sh_lo = k_sh[0],
            .k_sh_hi = k_sh[1],
            .k_ss_lo = k_ss[0],
            .k_ss_hi = k_ss[1],
            .v_sh_lo = v_sh[0],
            .v_sh_hi = v_sh[1],
            .v_ss_lo = v_ss[0],
            .v_ss_hi = v_ss[1],
        };
        try enc.bindPipeline(tt_ticket, pso_t);
        try enc.setTensorReadOnly(q, comptime bufSlot(root_t, "q"));
        try enc.setTensorReadOnly(k, comptime bufSlot(root_t, "k"));
        try enc.setTensorReadOnly(v, comptime bufSlot(root_t, "v"));
        try enc.setTensorReadOnly(paths, comptime bufSlot(root_t, "paths"));
        try enc.setTensorReadOnly(depths, comptime bufSlot(root_t, "depths"));
        try enc.setTensorReadOnly(scratch.poa, comptime bufSlot(root_t, "poa"));
        try enc.setTensorReadOnly(scratch.pma, comptime bufSlot(root_t, "pma"));
        try enc.setTensorReadOnly(scratch.pla, comptime bufSlot(root_t, "pla"));
        try enc.setTensor(scratch.pob, comptime bufSlot(root_t, "po"));
        try enc.setTensor(scratch.pmb, comptime bufSlot(root_t, "pm"));
        try enc.setTensor(scratch.plb, comptime bufSlot(root_t, "pl"));
        try enc.setValue(graphs.AttnLaneTailParams, &tp, comptime paramsSlot(root_t));
        try enc.launchThreadgroups(tt_ticket, .{ geo.hkv, geo.ncb, geo.w }, .{ shared.LANE_TAIL_SG * SIMD_WIDTH, 1, 1 });
        enc.memoryBarrierBuffers();
    }

    {
        const mf: op_contract.Facts(LANE_MERGE_ARG) = .init(.{
            .poa = scratch.poa.facts(),
            .pma = scratch.pma.facts(),
            .pla = scratch.pla.facts(),
            .pob = scratch.pob.facts(),
            .pmb = scratch.pmb.facts(),
            .plb = scratch.plb.facts(),
            .out = out.facts(),
        });
        const vm = try op_contract.validate(&lane_merge_contract, .nax, &mf, {});
        const tm_ticket = vm.ticket();
        const root_m = graphs.graph_attn_lane_merge_d256_bf16.single;
        const pso_m = try cache.getOrCompileBundle(dev, .{
            .fn_name_z = fusion_gen.attn_lane_merge_d256_bf16_metal_fn,
            .msl_source = fusion_gen.attn_lane_merge_d256_bf16_metal_msl,
            .math_mode = fusion_gen.attn_lane_merge_d256_bf16_metal_math_mode,
        });
        try checkPsoOccupancy(pso_m, SIMD_WIDTH);
        const mp: graphs.AttnLaneMergeParams = .{
            .gqa = @intCast(geo.gqa),
            .ck = @intCast(shared.LANE_CK),
            .pt = @intCast(geo.pt),
            .w = @intCast(geo.w),
            .ncb = @intCast(geo.ncb),
            .ca = @intCast(geo.ca),
            .rpa = @intCast(geo.rpa),
            .hkv = @intCast(geo.hkv),
        };
        try enc.bindPipeline(tm_ticket, pso_m);
        try enc.setTensorReadOnly(scratch.poa, comptime bufSlot(root_m, "poa"));
        try enc.setTensorReadOnly(scratch.pma, comptime bufSlot(root_m, "pma"));
        try enc.setTensorReadOnly(scratch.pla, comptime bufSlot(root_m, "pla"));
        try enc.setTensorReadOnly(scratch.pob, comptime bufSlot(root_m, "pob"));
        try enc.setTensorReadOnly(scratch.pmb, comptime bufSlot(root_m, "pmb"));
        try enc.setTensorReadOnly(scratch.plb, comptime bufSlot(root_m, "plb"));
        try enc.setTensor(out, comptime bufSlot(root_m, "out"));
        try enc.setValue(graphs.AttnLaneMergeParams, &mp, comptime paramsSlot(root_m));
        try enc.launchThreadgroups(tm_ticket, .{ geo.hkv, geo.gqa * geo.w, 1 }, .{ SIMD_WIDTH, 1, 1 });
    }
}

// ============================================================================
// 3. Packed-Page Affine KV Attention (`AttnQkvPackedBf16Core` + `AttnSplitMergeCore`)
// ============================================================================

const QkvDkRoute = enum { d128, d256 };
const QKV_PACKED_ARG = enum { q_padded, kq, ksc, kbi, vq, vsc, vbi, po, pm, pl };
const qkv_packed_contract = op_contract.OpContract(QKV_PACKED_ARG, QkvDkRoute, void, void){
    .args = .init(.{
        .q_padded = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(3), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = layoutAll(QkvDkRoute, .row_contiguous), .extent = .at_least, .in_place_with = null },
        .kq = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(3), .dtypes = op_contract.DTypeSet.only(.uint32), .dtype_as = null, .layout = layoutAll(QkvDkRoute, .inner_unit), .extent = .at_least, .in_place_with = null },
        .ksc = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(3), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = layoutAll(QkvDkRoute, .inner_unit), .extent = .at_least, .in_place_with = null },
        .kbi = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(3), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = layoutAll(QkvDkRoute, .inner_unit), .extent = .at_least, .in_place_with = null },
        .vq = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(3), .dtypes = op_contract.DTypeSet.only(.uint32), .dtype_as = null, .layout = layoutAll(QkvDkRoute, .inner_unit), .extent = .at_least, .in_place_with = null },
        .vsc = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(3), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = layoutAll(QkvDkRoute, .inner_unit), .extent = .at_least, .in_place_with = null },
        .vbi = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(3), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = layoutAll(QkvDkRoute, .inner_unit), .extent = .at_least, .in_place_with = null },
        .po = .{ .role = .buffer_wo, .required = true, .rank = .at_least_1, .dtypes = op_contract.DTypeSet.only(.float32), .dtype_as = null, .layout = layoutAll(QkvDkRoute, .row_contiguous), .extent = .at_least, .in_place_with = null },
        .pm = .{ .role = .buffer_wo, .required = true, .rank = .at_least_1, .dtypes = op_contract.DTypeSet.only(.float32), .dtype_as = null, .layout = layoutAll(QkvDkRoute, .row_contiguous), .extent = .at_least, .in_place_with = null },
        .pl = .{ .role = .buffer_wo, .required = true, .rank = .at_least_1, .dtypes = op_contract.DTypeSet.only(.float32), .dtype_as = null, .layout = layoutAll(QkvDkRoute, .row_contiguous), .extent = .at_least, .in_place_with = null },
    }),
    .kernels = .init(.{
        .d128 = &.{ fusion_gen.attn_qkv_packed_d128_b4_g64_bf16_metal_fn, fusion_gen.attn_qkv_packed_d128_b8_g64_bf16_metal_fn },
        .d256 = &.{ fusion_gen.attn_qkv_packed_d256_b4_g64_bf16_metal_fn, fusion_gen.attn_qkv_packed_d256_b8_g64_bf16_metal_fn },
    }),
    .dims = struct {
        fn check(_: *const op_contract.Facts(QKV_PACKED_ARG), _: void) op_contract.Error!op_contract.Need(QKV_PACKED_ARG, void) {
            return .{ .dims = {}, .elems = .initFill(1) };
        }
    }.check,
};

const QKV_MERGE_ARG = enum { po, pm, pl, out };
const qkv_merge_contract = op_contract.OpContract(QKV_MERGE_ARG, QkvDkRoute, void, void){
    .args = .init(.{
        .po = .{ .role = .buffer_ro, .required = true, .rank = .at_least_1, .dtypes = op_contract.DTypeSet.only(.float32), .dtype_as = null, .layout = layoutAll(QkvDkRoute, .row_contiguous), .extent = .at_least, .in_place_with = null },
        .pm = .{ .role = .buffer_ro, .required = true, .rank = .at_least_1, .dtypes = op_contract.DTypeSet.only(.float32), .dtype_as = null, .layout = layoutAll(QkvDkRoute, .row_contiguous), .extent = .at_least, .in_place_with = null },
        .pl = .{ .role = .buffer_ro, .required = true, .rank = .at_least_1, .dtypes = op_contract.DTypeSet.only(.float32), .dtype_as = null, .layout = layoutAll(QkvDkRoute, .row_contiguous), .extent = .at_least, .in_place_with = null },
        .out = .{ .role = .buffer_wo, .required = true, .rank = op_contract.Rank.exact(3), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = layoutAll(QkvDkRoute, .row_contiguous), .extent = .at_least, .in_place_with = null },
    }),
    .kernels = .init(.{
        .d128 = &.{fusion_gen.attn_split_merge_d128_bf16_metal_fn},
        .d256 = &.{fusion_gen.attn_split_merge_d256_bf16_metal_fn},
    }),
    .dims = struct {
        fn check(_: *const op_contract.Facts(QKV_MERGE_ARG), _: void) op_contract.Error!op_contract.Need(QKV_MERGE_ARG, void) {
            return .{ .dims = {}, .elems = .initFill(1) };
        }
    }.check,
};

pub const QkvPackedVariant = enum(u8) {
    d128_b4,
    d128_b8,
    d256_b4,
    d256_b8,
};

pub const QkvPackedPlan = struct {
    variant: QkvPackedVariant,
    fn_packed: [:0]const u8,
    fn_merge: [:0]const u8,
    hkv: u32,
    m_pad: u32,
    dk: u32,
    tk: u32,
};

pub fn validateQkvPackedMeta(
    q_padded: TensorMeta,
    kq: TensorMeta,
    ksc: TensorMeta,
    kbi: TensorMeta,
    vq: TensorMeta,
    vsc: TensorMeta,
    vbi: TensorMeta,
    po: TensorMeta,
    pm: TensorMeta,
    pl: TensorMeta,
    out: TensorMeta,
    gqa: u32,
    tq: u32,
    bits: u32,
    nsplit: u32,
) qs.Error!QkvPackedPlan {
    if (q_padded.ndim != 3 or kq.ndim != 3 or ksc.ndim != 3 or kbi.ndim != 3 or
        vq.ndim != 3 or vsc.ndim != 3 or vbi.ndim != 3 or out.ndim != 3)
    {
        return qs.Error.InvalidShape;
    }
    if (q_padded.dtype != .bfloat16 or kq.dtype != .uint32 or vq.dtype != .uint32 or
        ksc.dtype != .bfloat16 or kbi.dtype != .bfloat16 or vsc.dtype != .bfloat16 or vbi.dtype != .bfloat16 or
        po.dtype != .float32 or pm.dtype != .float32 or pl.dtype != .float32 or out.dtype != .bfloat16)
    {
        return qs.Error.InvalidDType;
    }
    if (!q_padded.isRowContiguous() or !out.isRowContiguous() or
        !po.isRowContiguous() or !pm.isRowContiguous() or !pl.isRowContiguous())
    {
        return qs.Error.InvalidShape;
    }
    if (kq.strides[2] != 1 or vq.strides[2] != 1 or
        ksc.strides[2] != 1 or kbi.strides[2] != 1 or vsc.strides[2] != 1 or vbi.strides[2] != 1)
    {
        return qs.Error.InvalidShape;
    }

    const hkv: u32 = @intCast(q_padded.shape[0]);
    const m_pad: u32 = @intCast(q_padded.shape[1]);
    const dk: u32 = @intCast(q_padded.shape[2]);
    const tk: u32 = @intCast(kq.shape[1]);
    if (hkv == 0 or tk == 0 or tq == 0 or tk < tq or gqa == 0 or nsplit == 0 or m_pad != 16 or gqa * tq > m_pad) {
        return qs.Error.InvalidShape;
    }

    const variant: QkvPackedVariant = if (dk == 128 and bits == 4)
        .d128_b4
    else if (dk == 128 and bits == 8)
        .d128_b8
    else if (dk == 256 and bits == 4)
        .d256_b4
    else if (dk == 256 and bits == 8)
        .d256_b8
    else
        return qs.Error.UnsupportedOperation;

    const fn_packed: [:0]const u8 = switch (variant) {
        .d128_b4 => fusion_gen.attn_qkv_packed_d128_b4_g64_bf16_metal_fn,
        .d128_b8 => fusion_gen.attn_qkv_packed_d128_b8_g64_bf16_metal_fn,
        .d256_b4 => fusion_gen.attn_qkv_packed_d256_b4_g64_bf16_metal_fn,
        .d256_b8 => fusion_gen.attn_qkv_packed_d256_b8_g64_bf16_metal_fn,
    };

    const fn_merge: [:0]const u8 = if (dk == 128)
        fusion_gen.attn_split_merge_d128_bf16_metal_fn
    else
        fusion_gen.attn_split_merge_d256_bf16_metal_fn;

    const packed_words: usize = (@as(usize, dk) * @as(usize, bits)) / 32;
    const scale_groups: usize = @as(usize, dk) / 64;
    if (kq.shape[0] != hkv or kq.shape[1] != tk or kq.shape[2] != packed_words) return qs.Error.InvalidShape;
    if (vq.shape[0] != hkv or vq.shape[1] != tk or vq.shape[2] != packed_words) return qs.Error.InvalidShape;

    const sb_tensors = [_]TensorMeta{ ksc, kbi, vsc, vbi };
    for (sb_tensors) |t| {
        if (t.shape[0] != hkv or t.shape[1] != tk or t.shape[2] != scale_groups) return qs.Error.InvalidShape;
    }
    if (kbi.strides[0] != ksc.strides[0] or kbi.strides[1] != ksc.strides[1]) return qs.Error.InvalidShape;
    if (vbi.strides[0] != vsc.strides[0] or vbi.strides[1] != vsc.strides[1]) return qs.Error.InvalidShape;

    const split_rows: usize = @as(usize, hkv) * @as(usize, nsplit) * @as(usize, m_pad);
    if (po.elemCount() < split_rows * @as(usize, dk) or
        pm.elemCount() < split_rows or
        pl.elemCount() < split_rows)
    {
        return qs.Error.InvalidShape;
    }
    if (out.shape[0] != @as(usize, hkv) * @as(usize, gqa) or out.shape[1] != tq or out.shape[2] != dk) {
        return qs.Error.InvalidShape;
    }

    return .{
        .variant = variant,
        .fn_packed = fn_packed,
        .fn_merge = fn_merge,
        .hkv = hkv,
        .m_pad = m_pad,
        .dk = dk,
        .tk = tk,
    };
}

fn dispatchQkvPackedGraph(
    comptime g: fusion.tree.Graph,
    comptime fn_z: [:0]const u8,
    comptime msl_src: []const u8,
    comptime mode: qs.MathMode,
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    ticket: anytype,
    q_padded: qs.Tensor,
    kq: qs.Tensor,
    ksc: qs.Tensor,
    kbi: qs.Tensor,
    vq: qs.Tensor,
    vsc: qs.Tensor,
    vbi: qs.Tensor,
    po: qs.Tensor,
    pm: qs.Tensor,
    pl: qs.Tensor,
    pp: *const graphs.AttnQkvPackedParams,
    hkv: u32,
    nsplit: u32,
) qs.Error!void {
    const root = g.single;
    const pso = try cache.getOrCompileBundle(dev, .{ .fn_name_z = fn_z, .msl_source = msl_src, .math_mode = mode });
    try checkPsoOccupancy(pso, 256);
    try enc.bindPipeline(ticket, pso);
    try enc.setTensorReadOnly(q_padded, comptime bufSlot(root, "q"));
    try enc.setTensorReadOnly(kq, comptime bufSlot(root, "kq"));
    try enc.setTensorReadOnly(ksc, comptime bufSlot(root, "ksc"));
    try enc.setTensorReadOnly(kbi, comptime bufSlot(root, "kbi"));
    try enc.setTensorReadOnly(vq, comptime bufSlot(root, "vq"));
    try enc.setTensorReadOnly(vsc, comptime bufSlot(root, "vsc"));
    try enc.setTensorReadOnly(vbi, comptime bufSlot(root, "vbi"));
    try enc.setTensor(po, comptime bufSlot(root, "o_out"));
    try enc.setTensor(pm, comptime bufSlot(root, "m_out"));
    try enc.setTensor(pl, comptime bufSlot(root, "l_out"));
    try enc.setValue(graphs.AttnQkvPackedParams, pp, comptime paramsSlot(root));
    try enc.launchThreadgroups(ticket, .{ 1, hkv, nsplit }, .{ 256, 1, 1 });
}

fn dispatchSplitMergeGraph(
    comptime g: fusion.tree.Graph,
    comptime fn_z: [:0]const u8,
    comptime msl_src: []const u8,
    comptime mode: qs.MathMode,
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    ticket: anytype,
    po: qs.Tensor,
    pm: qs.Tensor,
    pl: qs.Tensor,
    out: qs.Tensor,
    mp: *const graphs.AttnSplitMergeParams,
    hkv: u32,
    gqa: u32,
    tq: u32,
) qs.Error!void {
    const root = g.single;
    const pso = try cache.getOrCompileBundle(dev, .{ .fn_name_z = fn_z, .msl_source = msl_src, .math_mode = mode });
    try checkPsoOccupancy(pso, SIMD_WIDTH);
    try enc.bindPipeline(ticket, pso);
    try enc.setTensorReadOnly(po, comptime bufSlot(root, "po"));
    try enc.setTensorReadOnly(pm, comptime bufSlot(root, "pm"));
    try enc.setTensorReadOnly(pl, comptime bufSlot(root, "pl"));
    try enc.setTensor(out, comptime bufSlot(root, "out"));
    try enc.setValue(graphs.AttnSplitMergeParams, mp, comptime paramsSlot(root));
    try enc.launchThreadgroups(ticket, .{ hkv, gqa * tq, 1 }, .{ SIMD_WIDTH, 1, 1 });
}

/// Dispatch packed-page affine quantized KV NAX attention + online-softmax split merge.
pub fn qkvPackedAttn(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    q_padded: qs.Tensor,
    kq: qs.Tensor,
    ksc: qs.Tensor,
    kbi: qs.Tensor,
    vq: qs.Tensor,
    vsc: qs.Tensor,
    vbi: qs.Tensor,
    po: qs.Tensor,
    pm: qs.Tensor,
    pl: qs.Tensor,
    out: qs.Tensor,
    gqa: u32,
    tq: u32,
    bits: u32,
    nsplit: u32,
    scale: f32,
) qs.Error!void {
    if (!dev.info.supportsNax()) return qs.Error.UnsupportedOperation;
    const plan = try validateQkvPackedMeta(
        TensorMeta.fromTensor(q_padded),
        TensorMeta.fromTensor(kq),
        TensorMeta.fromTensor(ksc),
        TensorMeta.fromTensor(kbi),
        TensorMeta.fromTensor(vq),
        TensorMeta.fromTensor(vsc),
        TensorMeta.fromTensor(vbi),
        TensorMeta.fromTensor(po),
        TensorMeta.fromTensor(pm),
        TensorMeta.fromTensor(pl),
        TensorMeta.fromTensor(out),
        gqa,
        tq,
        bits,
        nsplit,
    );

    const dk_route: QkvDkRoute = if (plan.dk == 128) .d128 else .d256;
    const pf: op_contract.Facts(QKV_PACKED_ARG) = .init(.{
        .q_padded = q_padded.facts(),
        .kq = kq.facts(),
        .ksc = ksc.facts(),
        .kbi = kbi.facts(),
        .vq = vq.facts(),
        .vsc = vsc.facts(),
        .vbi = vbi.facts(),
        .po = po.facts(),
        .pm = pm.facts(),
        .pl = pl.facts(),
    });
    const vp = try op_contract.validate(&qkv_packed_contract, dk_route, &pf, {});
    const tp_ticket = vp.ticket();

    const kq_sh = shared.splitI64(kq.strides[0]);
    const kq_ss = shared.splitI64(kq.strides[1]);
    const ks_sh = shared.splitI64(ksc.strides[0]);
    const ks_ss = shared.splitI64(ksc.strides[1]);
    const vq_sh = shared.splitI64(vq.strides[0]);
    const vq_ss = shared.splitI64(vq.strides[1]);
    const vs_sh = shared.splitI64(vsc.strides[0]);
    const vs_ss = shared.splitI64(vsc.strides[1]);

    const pp: graphs.AttnQkvPackedParams = .{
        .hkv = @intCast(plan.hkv),
        .gqa = @intCast(gqa),
        .tq = @intCast(tq),
        .tk = @intCast(plan.tk),
        .nsplit = @intCast(nsplit),
        .scale = scale,
        .kq_sh_lo = kq_sh[0],
        .kq_sh_hi = kq_sh[1],
        .kq_ss_lo = kq_ss[0],
        .kq_ss_hi = kq_ss[1],
        .ks_sh_lo = ks_sh[0],
        .ks_sh_hi = ks_sh[1],
        .ks_ss_lo = ks_ss[0],
        .ks_ss_hi = ks_ss[1],
        .vq_sh_lo = vq_sh[0],
        .vq_sh_hi = vq_sh[1],
        .vq_ss_lo = vq_ss[0],
        .vq_ss_hi = vq_ss[1],
        .vs_sh_lo = vs_sh[0],
        .vs_sh_hi = vs_sh[1],
        .vs_ss_lo = vs_ss[0],
        .vs_ss_hi = vs_ss[1],
    };

    switch (plan.variant) {
        .d128_b4 => try dispatchQkvPackedGraph(
            graphs.graph_attn_qkv_packed_d128_b4_g64_bf16,
            fusion_gen.attn_qkv_packed_d128_b4_g64_bf16_metal_fn,
            fusion_gen.attn_qkv_packed_d128_b4_g64_bf16_metal_msl,
            fusion_gen.attn_qkv_packed_d128_b4_g64_bf16_metal_math_mode,
            dev,
            cache,
            enc,
            tp_ticket,
            q_padded,
            kq,
            ksc,
            kbi,
            vq,
            vsc,
            vbi,
            po,
            pm,
            pl,
            &pp,
            plan.hkv,
            nsplit,
        ),
        .d128_b8 => try dispatchQkvPackedGraph(
            graphs.graph_attn_qkv_packed_d128_b8_g64_bf16,
            fusion_gen.attn_qkv_packed_d128_b8_g64_bf16_metal_fn,
            fusion_gen.attn_qkv_packed_d128_b8_g64_bf16_metal_msl,
            fusion_gen.attn_qkv_packed_d128_b8_g64_bf16_metal_math_mode,
            dev,
            cache,
            enc,
            tp_ticket,
            q_padded,
            kq,
            ksc,
            kbi,
            vq,
            vsc,
            vbi,
            po,
            pm,
            pl,
            &pp,
            plan.hkv,
            nsplit,
        ),
        .d256_b4 => try dispatchQkvPackedGraph(
            graphs.graph_attn_qkv_packed_d256_b4_g64_bf16,
            fusion_gen.attn_qkv_packed_d256_b4_g64_bf16_metal_fn,
            fusion_gen.attn_qkv_packed_d256_b4_g64_bf16_metal_msl,
            fusion_gen.attn_qkv_packed_d256_b4_g64_bf16_metal_math_mode,
            dev,
            cache,
            enc,
            tp_ticket,
            q_padded,
            kq,
            ksc,
            kbi,
            vq,
            vsc,
            vbi,
            po,
            pm,
            pl,
            &pp,
            plan.hkv,
            nsplit,
        ),
        .d256_b8 => try dispatchQkvPackedGraph(
            graphs.graph_attn_qkv_packed_d256_b8_g64_bf16,
            fusion_gen.attn_qkv_packed_d256_b8_g64_bf16_metal_fn,
            fusion_gen.attn_qkv_packed_d256_b8_g64_bf16_metal_msl,
            fusion_gen.attn_qkv_packed_d256_b8_g64_bf16_metal_math_mode,
            dev,
            cache,
            enc,
            tp_ticket,
            q_padded,
            kq,
            ksc,
            kbi,
            vq,
            vsc,
            vbi,
            po,
            pm,
            pl,
            &pp,
            plan.hkv,
            nsplit,
        ),
    }
    enc.memoryBarrierBuffers();

    const mf: op_contract.Facts(QKV_MERGE_ARG) = .init(.{
        .po = po.facts(),
        .pm = pm.facts(),
        .pl = pl.facts(),
        .out = out.facts(),
    });
    const vm = try op_contract.validate(&qkv_merge_contract, dk_route, &mf, {});
    const tm_ticket = vm.ticket();

    const mp: graphs.AttnSplitMergeParams = .{
        .hkv = @intCast(plan.hkv),
        .m_pad = @intCast(plan.m_pad),
        .gqa = @intCast(gqa),
        .tq = @intCast(tq),
        .nsplit = @intCast(nsplit),
        .head_dim = @intCast(plan.dk),
    };
    if (dk_route == .d128) {
        try dispatchSplitMergeGraph(
            graphs.graph_attn_split_merge_d128_bf16,
            fusion_gen.attn_split_merge_d128_bf16_metal_fn,
            fusion_gen.attn_split_merge_d128_bf16_metal_msl,
            fusion_gen.attn_split_merge_d128_bf16_metal_math_mode,
            dev,
            cache,
            enc,
            tm_ticket,
            po,
            pm,
            pl,
            out,
            &mp,
            plan.hkv,
            gqa,
            tq,
        );
    } else {
        try dispatchSplitMergeGraph(
            graphs.graph_attn_split_merge_d256_bf16,
            fusion_gen.attn_split_merge_d256_bf16_metal_fn,
            fusion_gen.attn_split_merge_d256_bf16_metal_msl,
            fusion_gen.attn_split_merge_d256_bf16_metal_math_mode,
            dev,
            cache,
            enc,
            tm_ticket,
            po,
            pm,
            pl,
            out,
            &mp,
            plan.hkv,
            gqa,
            tq,
        );
    }
}

// ============================================================================
// 4. PR-10 Batched BF16 Sparse+Dense Block Attention (`b_cap <= 10`, `D=256`, `GQA=8`)
// ============================================================================

pub const SPARSE_BLOCK_GQA: u32 = 8;
pub const SPARSE_BLOCK_HEAD_DIM: u32 = 256;
pub const SPARSE_BLOCK_B10_CAP: usize = 10;
pub const SPARSE_BLOCK_B5_CAP: usize = 5;

pub const SparseBlockBatchPlan = struct {
    h_total: u32,
    hkv: u32,
    m_chunk: u32,
    ns: u32,
    ch: u32,
    params: graphs.AttnSparseBlockBatchParams,
    merge_params: graphs.AttnPmlSplitMergeParams,
};

pub fn validateSparseBlockBatchMeta(
    qb: TensorMeta,
    nkb: TensorMeta,
    nvb: TensorMeta,
    blkb: TensorMeta,
    ancb: ?TensorMeta,
    metab: TensorMeta,
    pacc: TensorMeta,
    pml: TensorMeta,
    out: TensorMeta,
    b_cap: usize,
    hkv: u32,
    m_chunk: u32,
    ns: u32,
    ch: u32,
) qs.Error!SparseBlockBatchPlan {
    if (b_cap != SPARSE_BLOCK_B10_CAP and b_cap != SPARSE_BLOCK_B5_CAP) return qs.Error.UnsupportedOperation;
    if (hkv == 0 or m_chunk == 0 or ns == 0 or ch == 0) return qs.Error.InvalidShape;
    const h_total = std.math.mul(u32, hkv, SPARSE_BLOCK_GQA) catch return qs.Error.InvalidShape;
    if (h_total > std.math.maxInt(i32) or m_chunk > std.math.maxInt(i32) or ns > std.math.maxInt(i32) or ch > std.math.maxInt(i32)) {
        return qs.Error.InvalidShape;
    }

    if (qb.dtype != .bfloat16 or nkb.dtype != .bfloat16 or nvb.dtype != .bfloat16 or
        blkb.dtype != .int32 or metab.dtype != .int32 or
        pacc.dtype != .float32 or pml.dtype != .float32 or out.dtype != .bfloat16)
    {
        return qs.Error.InvalidDType;
    }
    if (b_cap == SPARSE_BLOCK_B5_CAP) {
        const anc = ancb orelse return qs.Error.InvalidShape;
        if (anc.dtype != .uint32) return qs.Error.InvalidDType;
        if (!anc.isRowContiguous() or anc.elemCount() < m_chunk) return qs.Error.InvalidShape;
    }
    if (!qb.isRowContiguous() or !nkb.isRowContiguous() or !nvb.isRowContiguous() or
        !blkb.isRowContiguous() or !metab.isRowContiguous() or
        !pacc.isRowContiguous() or !pml.isRowContiguous() or !out.isRowContiguous())
    {
        return qs.Error.InvalidShape;
    }

    const meta_stride: usize = if (b_cap == SPARSE_BLOCK_B10_CAP) 20 else 16;
    if (metab.elemCount() < 8 + b_cap * meta_stride) return qs.Error.InvalidShape;
    const partial_slots: usize = @as(usize, h_total) * @as(usize, m_chunk) * @as(usize, ns);
    if (pacc.elemCount() < partial_slots * SPARSE_BLOCK_HEAD_DIM) return qs.Error.InvalidShape;
    if (pml.elemCount() < partial_slots * 2) return qs.Error.InvalidShape;
    if (out.elemCount() < @as(usize, h_total) * @as(usize, m_chunk) * SPARSE_BLOCK_HEAD_DIM) return qs.Error.InvalidShape;
    if (qb.elemCount() < @as(usize, h_total) * @as(usize, m_chunk) * SPARSE_BLOCK_HEAD_DIM) return qs.Error.InvalidShape;
    if (nkb.elemCount() < @as(usize, hkv) * @as(usize, m_chunk) * SPARSE_BLOCK_HEAD_DIM) return qs.Error.InvalidShape;
    if (nvb.elemCount() < @as(usize, hkv) * @as(usize, m_chunk) * SPARSE_BLOCK_HEAD_DIM) return qs.Error.InvalidShape;

    return .{
        .h_total = h_total,
        .hkv = hkv,
        .m_chunk = m_chunk,
        .ns = ns,
        .ch = ch,
        .params = .{ .ns = @intCast(ns), .ch = @intCast(ch) },
        .merge_params = .{
            .h_total = @intCast(h_total),
            .m_chunk = @intCast(m_chunk),
            .nsplit = @intCast(ns),
        },
    };
}

const SPARSE_BATCH_ARG = enum { qb, nkb, nvb, blkb, metab, pacc, pml };
const sparse_batch_contract = op_contract.OpContract(SPARSE_BATCH_ARG, SingleAttnRoute, void, void){
    .args = .init(.{
        .qb = .{ .role = .buffer_ro, .required = true, .rank = .at_least_1, .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = layoutAll(SingleAttnRoute, .row_contiguous), .extent = .at_least, .in_place_with = null },
        .nkb = .{ .role = .buffer_ro, .required = true, .rank = .at_least_1, .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = layoutAll(SingleAttnRoute, .row_contiguous), .extent = .at_least, .in_place_with = null },
        .nvb = .{ .role = .buffer_ro, .required = true, .rank = .at_least_1, .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = layoutAll(SingleAttnRoute, .row_contiguous), .extent = .at_least, .in_place_with = null },
        .blkb = .{ .role = .buffer_ro, .required = true, .rank = .at_least_1, .dtypes = op_contract.DTypeSet.only(.int32), .dtype_as = null, .layout = layoutAll(SingleAttnRoute, .row_contiguous), .extent = .at_least, .in_place_with = null },
        .metab = .{ .role = .buffer_ro, .required = true, .rank = .at_least_1, .dtypes = op_contract.DTypeSet.only(.int32), .dtype_as = null, .layout = layoutAll(SingleAttnRoute, .row_contiguous), .extent = .at_least, .in_place_with = null },
        .pacc = .{ .role = .buffer_wo, .required = true, .rank = .at_least_1, .dtypes = op_contract.DTypeSet.only(.float32), .dtype_as = null, .layout = layoutAll(SingleAttnRoute, .row_contiguous), .extent = .at_least, .in_place_with = null },
        .pml = .{ .role = .buffer_wo, .required = true, .rank = .at_least_1, .dtypes = op_contract.DTypeSet.only(.float32), .dtype_as = null, .layout = layoutAll(SingleAttnRoute, .row_contiguous), .extent = .at_least, .in_place_with = null },
    }),
    .kernels = .init(.{ .nax = &SPARSE_BLOCK_BATCH_ENTRIES }),
    .dims = struct {
        fn check(_: *const op_contract.Facts(SPARSE_BATCH_ARG), _: void) op_contract.Error!op_contract.Need(SPARSE_BATCH_ARG, void) {
            return .{ .dims = {}, .elems = .initFill(1) };
        }
    }.check,
};

const PML_MERGE_ARG = enum { pacc, pml, out };
const PmlMergeScalars = struct {
    pacc_elems: u64,
    pml_elems: u64,
    out_elems: u64,
};
const pml_merge_contract = op_contract.OpContract(PML_MERGE_ARG, SingleAttnRoute, PmlMergeScalars, void){
    .args = .init(.{
        .pacc = .{ .role = .buffer_ro, .required = true, .rank = .at_least_1, .dtypes = op_contract.DTypeSet.only(.float32), .dtype_as = null, .layout = layoutAll(SingleAttnRoute, .row_contiguous), .extent = .at_least, .in_place_with = null },
        .pml = .{ .role = .buffer_ro, .required = true, .rank = .at_least_1, .dtypes = op_contract.DTypeSet.only(.float32), .dtype_as = null, .layout = layoutAll(SingleAttnRoute, .row_contiguous), .extent = .at_least, .in_place_with = null },
        .out = .{ .role = .buffer_wo, .required = true, .rank = .at_least_1, .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = layoutAll(SingleAttnRoute, .row_contiguous), .extent = .at_least, .in_place_with = null },
    }),
    .kernels = .init(.{ .nax = &.{fusion_gen.attn_pml_split_merge_d256_bf16_metal_fn} }),
    .dims = struct {
        fn check(_: *const op_contract.Facts(PML_MERGE_ARG), s: PmlMergeScalars) op_contract.Error!op_contract.Need(PML_MERGE_ARG, void) {
            return .{
                .dims = {},
                .elems = .init(.{
                    .pacc = s.pacc_elems,
                    .pml = s.pml_elems,
                    .out = s.out_elems,
                }),
            };
        }
    }.check,
};

pub fn validatePmlSplitMergeMeta(
    pacc: TensorMeta,
    pml: TensorMeta,
    out: TensorMeta,
    h_total: u32,
    m_chunk: u32,
    nsplit: u32,
) qs.Error!PmlMergeScalars {
    if (h_total == 0 or m_chunk == 0 or nsplit == 0) return qs.Error.InvalidShape;
    if (h_total > std.math.maxInt(i32) or m_chunk > std.math.maxInt(i32) or nsplit > std.math.maxInt(i32)) {
        return qs.Error.InvalidShape;
    }
    if (pacc.dtype != .float32 or pml.dtype != .float32 or out.dtype != .bfloat16) {
        return qs.Error.InvalidDType;
    }
    if (!pacc.isRowContiguous() or !pml.isRowContiguous() or !out.isRowContiguous()) {
        return qs.Error.InvalidShape;
    }
    const hm = std.math.mul(u64, h_total, m_chunk) catch return qs.Error.InvalidShape;
    const slots = std.math.mul(u64, hm, nsplit) catch return qs.Error.InvalidShape;
    const pacc_elems = std.math.mul(u64, slots, SPARSE_BLOCK_HEAD_DIM) catch return qs.Error.InvalidShape;
    const pml_elems = std.math.mul(u64, slots, 2) catch return qs.Error.InvalidShape;
    const out_elems = std.math.mul(u64, hm, SPARSE_BLOCK_HEAD_DIM) catch return qs.Error.InvalidShape;
    if (pacc.elemCount() < pacc_elems or pml.elemCount() < pml_elems or out.elemCount() < out_elems) {
        return qs.Error.InvalidShape;
    }
    return .{
        .pacc_elems = pacc_elems,
        .pml_elems = pml_elems,
        .out_elems = out_elems,
    };
}

/// Dispatch companion interleaved `(pacc, pml)` online-softmax split-KV merge (`D=256`).
pub fn pmlSplitMergeD256(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    pacc: qs.Tensor,
    pml: qs.Tensor,
    out: qs.Tensor,
    h_total: u32,
    m_chunk: u32,
    nsplit: u32,
) qs.Error!void {
    const scalars = try validatePmlSplitMergeMeta(
        TensorMeta.fromTensor(pacc),
        TensorMeta.fromTensor(pml),
        TensorMeta.fromTensor(out),
        h_total,
        m_chunk,
        nsplit,
    );
    const mf: op_contract.Facts(PML_MERGE_ARG) = .init(.{
        .pacc = pacc.facts(),
        .pml = pml.facts(),
        .out = out.facts(),
    });
    const vm = try op_contract.validate(&pml_merge_contract, .nax, &mf, scalars);
    const ticket = vm.ticket();
    const root = graphs.graph_attn_pml_split_merge_d256_bf16.single;
    const pso = try cache.getOrCompileBundle(dev, .{
        .fn_name_z = fusion_gen.attn_pml_split_merge_d256_bf16_metal_fn,
        .msl_source = fusion_gen.attn_pml_split_merge_d256_bf16_metal_msl,
        .math_mode = fusion_gen.attn_pml_split_merge_d256_bf16_metal_math_mode,
    });
    try checkPsoOccupancy(pso, SIMD_WIDTH);
    const mp: graphs.AttnPmlSplitMergeParams = .{
        .h_total = @intCast(h_total),
        .m_chunk = @intCast(m_chunk),
        .nsplit = @intCast(nsplit),
    };
    try enc.bindPipeline(ticket, pso);
    try enc.setTensorReadOnly(pacc, comptime bufSlot(root, "pacc"));
    try enc.setTensorReadOnly(pml, comptime bufSlot(root, "pml"));
    try enc.setTensor(out, comptime bufSlot(root, "out"));
    try enc.setValue(graphs.AttnPmlSplitMergeParams, &mp, comptime paramsSlot(root));
    try enc.launchThreadgroups(ticket, .{ h_total, m_chunk, 1 }, .{ SIMD_WIDTH, 1, 1 });
}

/// Dispatch PR-10 batched BF16 sparse+dense block attention (`b_cap <= 10`, contiguous history KV,
/// 28 Metal buffers) + companion interleaved `(pacc, pml)` split-KV merge into `out [H, M_chunk, 256]`.
pub fn sparseBlockBatchB10Attn(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    qb: qs.Tensor,
    nkb: qs.Tensor,
    nvb: qs.Tensor,
    blkb: qs.Tensor,
    metab: qs.Tensor,
    hist_k: [SPARSE_BLOCK_B10_CAP]qs.Tensor,
    hist_v: [SPARSE_BLOCK_B10_CAP]qs.Tensor,
    pacc: qs.Tensor,
    pml: qs.Tensor,
    out: qs.Tensor,
    hkv: u32,
    m_chunk: u32,
    ns: u32,
    ch: u32,
) qs.Error!void {
    const plan = try validateSparseBlockBatchMeta(
        TensorMeta.fromTensor(qb),
        TensorMeta.fromTensor(nkb),
        TensorMeta.fromTensor(nvb),
        TensorMeta.fromTensor(blkb),
        null,
        TensorMeta.fromTensor(metab),
        TensorMeta.fromTensor(pacc),
        TensorMeta.fromTensor(pml),
        TensorMeta.fromTensor(out),
        SPARSE_BLOCK_B10_CAP,
        hkv,
        m_chunk,
        ns,
        ch,
    );
    for (hist_k) |t| if (t.dtype != .bfloat16) return qs.Error.InvalidDType;
    for (hist_v) |t| if (t.dtype != .bfloat16) return qs.Error.InvalidDType;

    const pf: op_contract.Facts(SPARSE_BATCH_ARG) = .init(.{
        .qb = qb.facts(),
        .nkb = nkb.facts(),
        .nvb = nvb.facts(),
        .blkb = blkb.facts(),
        .metab = metab.facts(),
        .pacc = pacc.facts(),
        .pml = pml.facts(),
    });
    const vp = try op_contract.validate(&sparse_batch_contract, .nax, &pf, {});
    const ticket = vp.ticket();

    const root = graphs.graph_attn_sparse_block_batch_b10_d256_bf16.single;
    const pso = try cache.getOrCompileBundle(dev, .{
        .fn_name_z = fusion_gen.attn_sparse_block_batch_b10_d256_bf16_metal_fn,
        .msl_source = fusion_gen.attn_sparse_block_batch_b10_d256_bf16_metal_msl,
        .math_mode = fusion_gen.attn_sparse_block_batch_b10_d256_bf16_metal_math_mode,
    });
    try checkPsoOccupancy(pso, SPARSE_BLOCK_GQA * SIMD_WIDTH);
    try enc.bindPipeline(ticket, pso);
    try enc.setTensorReadOnly(qb, comptime bufSlot(root, "qb"));
    try enc.setTensorReadOnly(nkb, comptime bufSlot(root, "nkb"));
    try enc.setTensorReadOnly(nvb, comptime bufSlot(root, "nvb"));
    try enc.setTensorReadOnly(blkb, comptime bufSlot(root, "blkb"));
    try enc.setTensorReadOnly(metab, comptime bufSlot(root, "metab"));
    const tk_names = [_][]const u8{ "tk0", "tk1", "tk2", "tk3", "tk4", "tk5", "tk6", "tk7", "tk8", "tk9" };
    const tv_names = [_][]const u8{ "tv0", "tv1", "tv2", "tv3", "tv4", "tv5", "tv6", "tv7", "tv8", "tv9" };
    inline for (tk_names, 0..) |nm, i| try enc.setTensorReadOnly(hist_k[i], comptime bufSlot(root, nm));
    inline for (tv_names, 0..) |nm, i| try enc.setTensorReadOnly(hist_v[i], comptime bufSlot(root, nm));
    try enc.setTensor(pacc, comptime bufSlot(root, "pacc"));
    try enc.setTensor(pml, comptime bufSlot(root, "pml"));
    try enc.setValue(graphs.AttnSparseBlockBatchParams, &plan.params, comptime paramsSlot(root));
    try enc.launchThreadgroups(ticket, .{ plan.ns, plan.hkv, plan.m_chunk }, .{ SPARSE_BLOCK_GQA * SIMD_WIDTH, 1, 1 });
    enc.memoryBarrierBuffers();

    try pmlSplitMergeD256(dev, cache, enc, pacc, pml, out, plan.h_total, plan.m_chunk, plan.ns);
}

/// Dispatch PR-10 batched BF16 sparse+dense block attention (`b_cap <= 5`, strided history KV fallback,
/// 19 Metal buffers) + companion interleaved `(pacc, pml)` split-KV merge into `out [H, M_chunk, 256]`.
pub fn sparseBlockBatchB5StridedAttn(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    qb: qs.Tensor,
    nkb: qs.Tensor,
    nvb: qs.Tensor,
    blkb: qs.Tensor,
    ancb: qs.Tensor,
    metab: qs.Tensor,
    hist_k: [SPARSE_BLOCK_B5_CAP]qs.Tensor,
    hist_v: [SPARSE_BLOCK_B5_CAP]qs.Tensor,
    pacc: qs.Tensor,
    pml: qs.Tensor,
    out: qs.Tensor,
    hkv: u32,
    m_chunk: u32,
    ns: u32,
    ch: u32,
) qs.Error!void {
    const plan = try validateSparseBlockBatchMeta(
        TensorMeta.fromTensor(qb),
        TensorMeta.fromTensor(nkb),
        TensorMeta.fromTensor(nvb),
        TensorMeta.fromTensor(blkb),
        TensorMeta.fromTensor(ancb),
        TensorMeta.fromTensor(metab),
        TensorMeta.fromTensor(pacc),
        TensorMeta.fromTensor(pml),
        TensorMeta.fromTensor(out),
        SPARSE_BLOCK_B5_CAP,
        hkv,
        m_chunk,
        ns,
        ch,
    );
    for (hist_k) |t| if (t.dtype != .bfloat16) return qs.Error.InvalidDType;
    for (hist_v) |t| if (t.dtype != .bfloat16) return qs.Error.InvalidDType;

    const pf: op_contract.Facts(SPARSE_BATCH_ARG) = .init(.{
        .qb = qb.facts(),
        .nkb = nkb.facts(),
        .nvb = nvb.facts(),
        .blkb = blkb.facts(),
        .metab = metab.facts(),
        .pacc = pacc.facts(),
        .pml = pml.facts(),
    });
    const vp = try op_contract.validate(&sparse_batch_contract, .nax, &pf, {});
    const ticket = vp.ticket();

    const root = graphs.graph_attn_sparse_block_batch_b5_strided_d256_bf16.single;
    const pso = try cache.getOrCompileBundle(dev, .{
        .fn_name_z = fusion_gen.attn_sparse_block_batch_b5_strided_d256_bf16_metal_fn,
        .msl_source = fusion_gen.attn_sparse_block_batch_b5_strided_d256_bf16_metal_msl,
        .math_mode = fusion_gen.attn_sparse_block_batch_b5_strided_d256_bf16_metal_math_mode,
    });
    try checkPsoOccupancy(pso, SPARSE_BLOCK_GQA * SIMD_WIDTH);
    try enc.bindPipeline(ticket, pso);
    try enc.setTensorReadOnly(qb, comptime bufSlot(root, "qb"));
    try enc.setTensorReadOnly(nkb, comptime bufSlot(root, "nkb"));
    try enc.setTensorReadOnly(nvb, comptime bufSlot(root, "nvb"));
    try enc.setTensorReadOnly(blkb, comptime bufSlot(root, "blkb"));
    try enc.setTensorReadOnly(ancb, comptime bufSlot(root, "ancb"));
    try enc.setTensorReadOnly(metab, comptime bufSlot(root, "metab"));
    const hk_names = [_][]const u8{ "hk0", "hk1", "hk2", "hk3", "hk4" };
    const hv_names = [_][]const u8{ "hv0", "hv1", "hv2", "hv3", "hv4" };
    inline for (hk_names, 0..) |nm, i| try enc.setTensorReadOnly(hist_k[i], comptime bufSlot(root, nm));
    inline for (hv_names, 0..) |nm, i| try enc.setTensorReadOnly(hist_v[i], comptime bufSlot(root, nm));
    try enc.setTensor(pacc, comptime bufSlot(root, "pacc"));
    try enc.setTensor(pml, comptime bufSlot(root, "pml"));
    try enc.setValue(graphs.AttnSparseBlockBatchParams, &plan.params, comptime paramsSlot(root));
    try enc.launchThreadgroups(ticket, .{ plan.ns, plan.hkv, plan.m_chunk }, .{ SPARSE_BLOCK_GQA * SIMD_WIDTH, 1, 1 });
    enc.memoryBarrierBuffers();

    try pmlSplitMergeD256(dev, cache, enc, pacc, pml, out, plan.h_total, plan.m_chunk, plan.ns);
}

// Comptime ABI lock across all BF16 & merge attention KGDAG graphs.
comptime {
    @setEvalBranchQuota(500_000);
    std.debug.assert(paramsSlot(graphs.graph_attn_dense_nax_bf16_dk128_dv128_wn1.single) == 7);
    std.debug.assert(paramsSlot(graphs.graph_attn_lane_tail_d256_bf16.single) == 11);
    std.debug.assert(paramsSlot(graphs.graph_attn_lane_merge_d256_bf16.single) == 7);
    std.debug.assert(paramsSlot(graphs.graph_attn_qkv_packed_d128_b4_g64_bf16.single) == 10);
    std.debug.assert(paramsSlot(graphs.graph_attn_split_merge_d128_bf16.single) == 4);
    std.debug.assert(paramsSlot(graphs.graph_attn_pml_split_merge_d256_bf16.single) == 3);
    std.debug.assert(paramsSlot(graphs.graph_attn_sparse_block_batch_b10_d256_bf16.single) == 27);
    std.debug.assert(paramsSlot(graphs.graph_attn_sparse_block_batch_b5_strided_d256_bf16.single) == 18);
}
