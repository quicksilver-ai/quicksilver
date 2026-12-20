// SPDX-License-Identifier: Apache-2.0
//! Standard BF16 pure-Quicksilver Metal 4.0 NAX attention dispatchers (`packages/groups/attn/`).
//! Zero MLX dependency: dispatches directly over `qs.Device`, `qs.PipelineCache`, `qs.Encoder`,
//! and `qs.Tensor`.

const std = @import("std");
const qs = @import("quicksilver");
const msl = @import("quickgroup_attn_msl");
const shared = @import("shared.zig");

pub const ATTN_TILES_MSL: []const u8 = msl.ATTN_TILES_MSL;
pub const ATTN_SCORE_HOOKS_MSL: []const u8 = msl.ATTN_SCORE_HOOKS_MSL;
pub const ATTN_MERGE_MSL: []const u8 = msl.ATTN_MERGE_MSL;
pub const ATTN_DENSE_NAX_BF16_MSL: []const u8 = msl.ATTN_DENSE_NAX_BF16_SOURCE;
pub const ATTN_LANE_BF16_MSL: []const u8 = msl.ATTN_LANE_BF16_SOURCE;
pub const ATTN_QKV_PACKED_BF16_MSL: []const u8 = msl.ATTN_QKV_PACKED_BF16_SOURCE;

/// Self-contained Metal translation units composed at comptime (single-owner with `src/metal_units.zig`).
pub const DENSE_NAX_UNIT_MSL: []const u8 = msl.DENSE_NAX_UNIT_MSL;
pub const LANE_UNIT_MSL: []const u8 = msl.LANE_UNIT_MSL;
pub const QKV_PACKED_UNIT_MSL: []const u8 = msl.QKV_PACKED_UNIT_MSL;
pub const MERGE_UNIT_MSL: []const u8 = msl.MERGE_UNIT_MSL;

pub const DENSE_NAX_ENTRIES = [_][:0]const u8{
    "qs_attn_dense_nax_bf16_dk128_dv128_wn1",
    "qs_attn_dense_nax_bf16_dk128_dv128_wn2",
    "qs_attn_dense_nax_bf16_dk192_dv128_wn1",
    "qs_attn_dense_nax_bf16_dk192_dv128_wn2",
    "qs_attn_dense_nax_bf16_dk256_dv256_wn2",
};

pub const LANE_ENTRIES = [_][:0]const u8{
    "qs_attn_lane_partial_d256_bf16",
    "qs_attn_lane_tail_d256_bf16",
};

pub const MERGE_ENTRIES = [_][:0]const u8{
    "qs_attn_lane_merge_d256_bf16",
    "qs_attn_split_merge_d128_bf16",
    "qs_attn_split_merge_d256_bf16",
};

pub const QKV_PACKED_ENTRIES = [_][:0]const u8{
    "qs_attn_qkv_packed_d128_b4_g64_bf16",
    "qs_attn_qkv_packed_d128_b8_g64_bf16",
    "qs_attn_qkv_packed_d256_b4_g64_bf16",
    "qs_attn_qkv_packed_d256_b8_g64_bf16",
};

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

fn getPso(dev: qs.Device, cache: *qs.PipelineCache, src: []const u8, fn_name_z: [:0]const u8) qs.Error!qs.Pipeline {
    return cache.getOrCompileBundle(dev, .{
        .fn_name_z = fn_name_z,
        .msl_source = src,
        .math_mode = .precise,
    });
}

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
    fn_name: [:0]const u8,
    nq: u32,
    h: u32,
    b: u32,
    params: shared.QsAttnDenseNaxParams,
};

fn selectDenseNaxKernel(dk: u32, dv: u32, wn: u32) qs.Error![:0]const u8 {
    if (dk == 128 and dv == 128) return if (wn == 2) "qs_attn_dense_nax_bf16_dk128_dv128_wn2" else "qs_attn_dense_nax_bf16_dk128_dv128_wn1";
    if (dk == 192 and dv == 128) return if (wn == 2) "qs_attn_dense_nax_bf16_dk192_dv128_wn2" else "qs_attn_dense_nax_bf16_dk192_dv128_wn1";
    if (dk == 256 and dv == 256 and wn == 2) return "qs_attn_dense_nax_bf16_dk256_dv256_wn2";
    return qs.Error.UnsupportedOperation;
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

    const fn_name = try selectDenseNaxKernel(DK, DV, wn);

    var flags: u32 = 0;
    if (causal) flags |= shared.DenseNaxFlags.CAUSAL;
    if (sinks != null) flags |= shared.DenseNaxFlags.HAS_SINKS;
    if (first_pass) flags |= shared.DenseNaxFlags.FIRST_PASS;
    if (last_pass) flags |= shared.DenseNaxFlags.LAST_PASS;
    if (qL % bq == 0) flags |= shared.DenseNaxFlags.ALIGN_Q;
    if (kL % shared.DENSE_BK == 0) flags |= shared.DenseNaxFlags.ALIGN_K;

    const qL_off: i32 = @as(i32, @intCast(kL)) - @as(i32, @intCast(qL));

    return .{
        .fn_name = fn_name,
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
            .q_str = .{ q.strides[0], q.strides[1], q.strides[2] },
            .k_str = .{ k.strides[0], k.strides[1], k.strides[2] },
            .v_str = .{ v.strides[0], v.strides[1], v.strides[2] },
            .o_str = .{ out.strides[0], out.strides[1], out.strides[2] },
        },
    };
}

/// Dispatch one pass of composable Metal 4.0 NAX BF16 Dense SDPA.
/// `q`: `[B, H, qL, DK]`, `k`: `[B, HKV, kL, DK]`, `v`: `[B, HKV, kL, DV]`, `out`: `[B, H, qL, DV]` (any strides with last stride == 1).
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

    const pso = try getPso(dev, cache, DENSE_NAX_UNIT_MSL, plan.fn_name);
    enc.setPipeline(pso);
    try enc.setTensorReadOnly(q, 0);
    try enc.setTensorReadOnly(k, 1);
    try enc.setTensorReadOnly(v, 2);
    try enc.setTensorReadOnly(opts.sinks orelse q, 3);
    try enc.setTensorReadOnly(opts.state_in orelse out, 4);
    try enc.setTensor(out, 5);
    try enc.setTensor(opts.state_out orelse out, 6);
    try enc.setValue(shared.QsAttnDenseNaxParams, &plan.params, 7);
    try enc.dispatchThreadgroups(.{ plan.nq, plan.h, plan.b }, .{ shared.DENSE_THREADS, 1, 1 });
}

/// Scratch buffers required by `laneAttnSdpaD256`.
pub const LaneScratch = struct {
    poa: qs.Tensor, // float32, row-contiguous, >= HKV * max(CA, 1) * RPA * 256
    pma: qs.Tensor, // float32, row-contiguous, >= HKV * max(CA, 1) * RPA
    pla: qs.Tensor, // float32, row-contiguous, >= HKV * max(CA, 1) * RPA
    pob: qs.Tensor, // float32, row-contiguous, >= HKV * NCB * W * 16 * 256
    pmb: qs.Tensor, // float32, row-contiguous, >= HKV * NCB * W * 16
    plb: qs.Tensor, // float32, row-contiguous, >= HKV * NCB * W * 16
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

    if (geo.ca > 0) {
        const pso_p = try getPso(dev, cache, LANE_UNIT_MSL, "qs_attn_lane_partial_d256_bf16");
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
        enc.setPipeline(pso_p);
        try enc.setTensorReadOnly(q, 0);
        try enc.setTensorReadOnly(k, 1);
        try enc.setTensorReadOnly(v, 2);
        try enc.setTensor(scratch.poa, 3);
        try enc.setTensor(scratch.pma, 4);
        try enc.setTensor(scratch.pla, 5);
        try enc.setValue(shared.QsAttnLanePartialParams, &pp, 6);
        try enc.dispatchThreadgroups(.{ geo.hkv, geo.ca, shared.ceilDiv(geo.sga, geo.sg) }, .{ geo.sg * 32, 1, 1 });
        enc.memoryBarrierBuffers();
    }

    {
        const pso_t = try getPso(dev, cache, LANE_UNIT_MSL, "qs_attn_lane_tail_d256_bf16");
        const tp: shared.QsAttnLaneTailParams = .{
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
            .k_sh = k.strides[1],
            .k_ss = k.strides[2],
            .v_sh = v.strides[1],
            .v_ss = v.strides[2],
        };
        enc.setPipeline(pso_t);
        try enc.setTensorReadOnly(q, 0);
        try enc.setTensorReadOnly(k, 1);
        try enc.setTensorReadOnly(v, 2);
        try enc.setTensorReadOnly(paths, 3);
        try enc.setTensorReadOnly(depths, 4);
        try enc.setTensorReadOnly(scratch.poa, 5);
        try enc.setTensorReadOnly(scratch.pma, 6);
        try enc.setTensorReadOnly(scratch.pla, 7);
        try enc.setTensor(scratch.pob, 8);
        try enc.setTensor(scratch.pmb, 9);
        try enc.setTensor(scratch.plb, 10);
        try enc.setValue(shared.QsAttnLaneTailParams, &tp, 11);
        try enc.dispatchThreadgroups(.{ geo.hkv, geo.ncb, geo.w }, .{ shared.LANE_TAIL_SG * 32, 1, 1 });
        enc.memoryBarrierBuffers();
    }

    {
        const pso_m = try getPso(dev, cache, MERGE_UNIT_MSL, "qs_attn_lane_merge_d256_bf16");
        const mp: shared.QsAttnLaneMergeParams = .{
            .gqa = @intCast(geo.gqa),
            .ck = @intCast(shared.LANE_CK),
            .pt = @intCast(geo.pt),
            .w = @intCast(geo.w),
            .ncb = @intCast(geo.ncb),
            .ca = @intCast(geo.ca),
            .rpa = @intCast(geo.rpa),
            .hkv = @intCast(geo.hkv),
        };
        enc.setPipeline(pso_m);
        try enc.setTensorReadOnly(scratch.poa, 0);
        try enc.setTensorReadOnly(scratch.pma, 1);
        try enc.setTensorReadOnly(scratch.pla, 2);
        try enc.setTensorReadOnly(scratch.pob, 3);
        try enc.setTensorReadOnly(scratch.pmb, 4);
        try enc.setTensorReadOnly(scratch.plb, 5);
        try enc.setTensor(out, 6);
        try enc.setValue(shared.QsAttnLaneMergeParams, &mp, 7);
        try enc.dispatchThreadgroups(.{ geo.hkv, geo.gqa * geo.w, 1 }, .{ 32, 1, 1 });
    }
}

pub const QkvPackedPlan = struct {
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

    const fn_packed: [:0]const u8 = if (dk == 128 and bits == 4)
        "qs_attn_qkv_packed_d128_b4_g64_bf16"
    else if (dk == 128 and bits == 8)
        "qs_attn_qkv_packed_d128_b8_g64_bf16"
    else if (dk == 256 and bits == 4)
        "qs_attn_qkv_packed_d256_b4_g64_bf16"
    else if (dk == 256 and bits == 8)
        "qs_attn_qkv_packed_d256_b8_g64_bf16"
    else
        return qs.Error.UnsupportedOperation;

    const fn_merge: [:0]const u8 = if (dk == 128)
        "qs_attn_split_merge_d128_bf16"
    else
        "qs_attn_split_merge_d256_bf16";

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
        .fn_packed = fn_packed,
        .fn_merge = fn_merge,
        .hkv = hkv,
        .m_pad = m_pad,
        .dk = dk,
        .tk = tk,
    };
}

/// Dispatch packed-page affine quantized KV NAX attention + online-softmax split merge.
/// `q_padded`: `[HKV, 16, DK]` bf16 (first `GQA * TQ` rows live, rest zeroed).
/// `kq`/`vq`: `[HKV, TK, DK * bits / 32]` uint32; `ksc`/`kbi`/`vsc`/`vbi`: `[HKV, TK, DK / 64]` bf16.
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

    const pso_p = try getPso(dev, cache, QKV_PACKED_UNIT_MSL, plan.fn_packed);
    const pp: shared.QsAttnQkvPackedParams = .{
        .hkv = @intCast(plan.hkv),
        .gqa = @intCast(gqa),
        .tq = @intCast(tq),
        .tk = @intCast(plan.tk),
        .nsplit = @intCast(nsplit),
        .scale = scale,
        .kq_sh = kq.strides[0],
        .kq_ss = kq.strides[1],
        .ks_sh = ksc.strides[0],
        .ks_ss = ksc.strides[1],
        .vq_sh = vq.strides[0],
        .vq_ss = vq.strides[1],
        .vs_sh = vsc.strides[0],
        .vs_ss = vsc.strides[1],
    };
    enc.setPipeline(pso_p);
    try enc.setTensorReadOnly(q_padded, 0);
    try enc.setTensorReadOnly(kq, 1);
    try enc.setTensorReadOnly(ksc, 2);
    try enc.setTensorReadOnly(kbi, 3);
    try enc.setTensorReadOnly(vq, 4);
    try enc.setTensorReadOnly(vsc, 5);
    try enc.setTensorReadOnly(vbi, 6);
    try enc.setTensor(po, 7);
    try enc.setTensor(pm, 8);
    try enc.setTensor(pl, 9);
    try enc.setValue(shared.QsAttnQkvPackedParams, &pp, 10);
    try enc.dispatchThreadgroups(.{ 1, plan.hkv, nsplit }, .{ 256, 1, 1 });
    enc.memoryBarrierBuffers();

    const pso_m = try getPso(dev, cache, MERGE_UNIT_MSL, plan.fn_merge);
    const mp: shared.QsAttnSplitMergeParams = .{
        .hkv = @intCast(plan.hkv),
        .m_pad = @intCast(plan.m_pad),
        .gqa = @intCast(gqa),
        .tq = @intCast(tq),
        .nsplit = @intCast(nsplit),
        .head_dim = @intCast(plan.dk),
    };
    enc.setPipeline(pso_m);
    try enc.setTensorReadOnly(po, 0);
    try enc.setTensorReadOnly(pm, 1);
    try enc.setTensorReadOnly(pl, 2);
    try enc.setTensor(out, 3);
    try enc.setValue(shared.QsAttnSplitMergeParams, &mp, 4);
    try enc.dispatchThreadgroups(.{ plan.hkv, gqa * tq, 1 }, .{ 32, 1, 1 });
}
