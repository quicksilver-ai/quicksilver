// SPDX-License-Identifier: Apache-2.0
//! Shared parameter layouts, `#488` threadgroup SRAM budget calculations, launch geometry,
//! and analytical float64 reference evaluators for `quickgroup-attn`.

const std = @import("std");

/// Apple10 / Metal 4 NAX threadgroup SRAM ceiling (`#488`).
pub const TGP_SRAM_LIMIT_BYTES: usize = 16 * 1024;
/// Metal compute command encoder maximum buffer bindings.
pub const MAX_METAL_BUFFERS: usize = 31;

/// Lane attention arithmetic constants (`CK = 512`, `TK = 64`, `D = 256`).
pub const LANE_CK: u32 = 512;
pub const LANE_TK: u32 = 64;
pub const LANE_TILES_PER_GROUP: u32 = 16;
pub const LANE_TAIL_SG: u32 = 4;
pub const LANE_MAX_GQA: u32 = 16;

/// Dense NAX SDPA pass-splitting constants.
pub const DENSE_BK: u32 = 32;
pub const DENSE_THREADS: u32 = 128;
pub const DENSE_PASS_KEYS: u32 = 8192;
pub const DENSE_PASS_MIN_GROUPS: u32 = 512;
pub const DENSE_MAX_PASSES: usize = 64;

/// Dense NAX SDPA flags bitfield.
pub const DenseNaxFlags = struct {
    pub const CAUSAL: u32 = 1 << 0;
    pub const HAS_SINKS: u32 = 1 << 1;
    pub const FIRST_PASS: u32 = 1 << 2;
    pub const LAST_PASS: u32 = 1 << 3;
    pub const ALIGN_Q: u32 = 1 << 4;
    pub const ALIGN_K: u32 = 1 << 5;
};

pub const QsAttnDenseNaxParams = extern struct {
    B: i32,
    H: i32,
    DK: i32,
    DV: i32,
    qL: i32,
    kL: i32,
    gqa_factor: i32,
    scale: f32,
    NQ: i32,
    NK: i32,
    NQ_aligned: i32,
    NK_aligned: i32,
    qL_rem: i32,
    kL_rem: i32,
    qL_off: i32,
    kb_begin: i32,
    kb_end: i32,
    window: i32,
    flags: u32,
    _pad: i32 = 0,
    q_str: [3]i64,
    k_str: [3]i64,
    v_str: [3]i64,
    o_str: [3]i64,
};

pub const QsAttnLanePartialParams = extern struct {
    L: i32,
    nch: i32,
    nq: i32,
    sga: i32,
    gqa: i32,
    sg: i32,
    scale: f32,
    _pad: i32 = 0,
    k_sh: i64,
    k_ss: i64,
    v_sh: i64,
    v_ss: i64,
};

pub const QsAttnLaneTailParams = extern struct {
    P: i32,
    PT: i32,
    W: i32,
    ncb: i32,
    ca: i32,
    rpa: i32,
    gqa: i32,
    maxd: i32,
    tsg: i32,
    scale: f32,
    k_sh: i64,
    k_ss: i64,
    v_sh: i64,
    v_ss: i64,
};

pub const QsAttnLaneMergeParams = extern struct {
    gqa: i32,
    ck: i32,
    pt: i32,
    w: i32,
    ncb: i32,
    ca: i32,
    rpa: i32,
    hkv: i32,
};

pub const QsAttnQkvPackedParams = extern struct {
    hkv: i32,
    gqa: i32,
    tq: i32,
    tk: i32,
    nsplit: i32,
    scale: f32,
    kq_sh: i64,
    kq_ss: i64,
    ks_sh: i64,
    ks_ss: i64,
    vq_sh: i64,
    vq_ss: i64,
    vs_sh: i64,
    vs_ss: i64,
};

pub const QsAttnSplitMergeParams = extern struct {
    hkv: i32,
    m_pad: i32,
    gqa: i32,
    tq: i32,
    nsplit: i32,
    head_dim: i32,
    _pad0: i32 = 0,
    _pad1: i32 = 0,
};

comptime {
    std.debug.assert(@sizeOf(QsAttnDenseNaxParams) == 176);
    std.debug.assert(@offsetOf(QsAttnDenseNaxParams, "q_str") == 80);
    std.debug.assert(@sizeOf(QsAttnLanePartialParams) == 64);
    std.debug.assert(@offsetOf(QsAttnLanePartialParams, "k_sh") == 32);
    std.debug.assert(@sizeOf(QsAttnLaneTailParams) == 72);
    std.debug.assert(@offsetOf(QsAttnLaneTailParams, "k_sh") == 40);
    std.debug.assert(@sizeOf(QsAttnLaneMergeParams) == 32);
    std.debug.assert(@sizeOf(QsAttnQkvPackedParams) == 88);
    std.debug.assert(@offsetOf(QsAttnQkvPackedParams, "kq_sh") == 24);
    std.debug.assert(@sizeOf(QsAttnSplitMergeParams) == 32);
}

pub fn ceilDiv(a: u32, b: u32) u32 {
    return (a + b - 1) / b;
}

/// Static threadgroup SRAM budget (bytes) for each PR-9a attention kernel family.
pub fn denseNaxTgpBytes(wm: u32, wn: u32) usize {
    return if (wn == 2) @as(usize, wm) * 2 * 16 * 32 * @sizeOf(f32) else @sizeOf(f32);
}

pub fn lanePartialTgpBytes() usize {
    return 0;
}

pub fn laneTailTgpBytes(head_dim: u32) usize {
    // myP[16 * 64] (half = 2B) + KV[16 * D] (bf16 = 2B)
    const my_p: usize = 16 * @as(usize, LANE_TK) * 2;
    const kv: usize = @max(@as(usize, 16) * @as(usize, head_dim), @as(usize, 32) * 128) * 2;
    return my_p + kv;
}

pub fn laneMergeTgpBytes() usize {
    return 0;
}

pub fn qkvPackedTgpBytes(head_dim: u32, page_n: u32, m_pad: u32) usize {
    const tile_b = @as(usize, page_n) * @as(usize, head_dim) * 2;
    const scores_b = @as(usize, m_pad) * @as(usize, page_n) * 4;
    const probs_b = @as(usize, m_pad) * @as(usize, page_n) * 4;
    const stats_b = @as(usize, m_pad) * 3 * 4;
    return tile_b + scores_b + probs_b + stats_b;
}

/// Key-block boundaries for multi-pass dense NAX prefill.
/// Returns a slice into `out` of length `n_pass + 1` with `out[0] == 0` and `out[n_pass] == nk`.
pub fn passEdges(out: *[DENSE_MAX_PASSES + 1]u32, groups: u32, nk: u32, window: u32) []const u32 {
    const n_pass: u32 = if (window > 0 or groups < DENSE_PASS_MIN_GROUPS)
        1
    else
        @max(@as(u32, 1), @min(@min(nk, @as(u32, DENSE_MAX_PASSES)), (nk * DENSE_BK + DENSE_PASS_KEYS / 2) / DENSE_PASS_KEYS));
    for (0..n_pass + 1) |i| {
        out[i] = @intCast((@as(u64, i) * @as(u64, nk)) / @as(u64, n_pass));
    }
    return out[0 .. n_pass + 1];
}

/// Host float64 reference for causal / non-causal / sliding-window / learned-sink SDPA over
/// `[H, qL, DK]` x `[HKV, kL, DK/DV]`.
/// Writes `[H, qL, DV]` float64 outputs and per-element analytical error bounds (matching the NAX kernel rounding model).
pub fn refDenseSdpaF64(
    allocator: std.mem.Allocator,
    q: []const f32,
    k: []const f32,
    v: []const f32,
    sinks: ?[]const f32,
    h: usize,
    hkv: usize,
    ql: usize,
    kl: usize,
    dk: usize,
    dv: usize,
    scale: f64,
    causal: bool,
    window: usize,
    out_ref: []f64,
    out_bound: []f64,
) !void {
    const g = h / hkv;
    const u = std.math.pow(f64, 2.0, -24.0);
    const sc = try allocator.alloc(f64, kl);
    defer allocator.free(sc);
    const ref_row = try allocator.alloc(f64, dv);
    defer allocator.free(ref_row);
    const mag_row = try allocator.alloc(f64, dv);
    defer allocator.free(mag_row);

    for (0..h) |hi| {
        const hk = hi / g;
        for (0..ql) |qi| {
            const lo: usize = if (causal) blk: {
                const p = qi + kl - ql;
                break :blk if (window > 0 and p + 1 > window) (p + 1 - window) else 0;
            } else 0;
            const hi_end: usize = if (causal) (qi + kl - ql + 1) else kl;
            const qr = q[(hi * ql + qi) * dk ..][0..dk];
            var mx: f64 = if (sinks) |sk| @as(f64, sk[hi]) else -std.math.inf(f64);
            var smag: f64 = 0.0;
            for (lo..hi_end) |j| {
                const kr = k[(hk * kl + j) * dk ..][0..dk];
                var acc: f64 = 0.0;
                var m: f64 = 0.0;
                for (qr, kr) |a, b| {
                    acc += @as(f64, a) * @as(f64, b);
                    m += @abs(@as(f64, a) * @as(f64, b));
                }
                sc[j] = acc * scale;
                mx = @max(mx, sc[j]);
                smag = @max(smag, m * scale);
            }
            var z: f64 = if (sinks) |sk| @exp(@as(f64, sk[hi]) - mx) else 0.0;
            @memset(ref_row, 0.0);
            @memset(mag_row, 0.0);
            for (lo..hi_end) |j| {
                const pj = @exp(sc[j] - mx);
                z += pj;
                const vr = v[(hk * kl + j) * dv ..][0..dv];
                for (vr, ref_row, mag_row) |vv, *o, *mg| {
                    o.* += pj * @as(f64, vv);
                    mg.* += pj * @abs(@as(f64, vv));
                }
            }
            const es = 2.0 * @as(f64, @floatFromInt(dk)) * u * smag;
            const rel = std.math.pow(f64, 2.0, -8.0) + 2.0 * es + 2.0 * @as(f64, @floatFromInt(kl)) * u;
            const dst_r = out_ref[(hi * ql + qi) * dv ..][0..dv];
            const dst_b = out_bound[(hi * ql + qi) * dv ..][0..dv];
            for (ref_row, mag_row, dst_r, dst_b) |o, mg, *ro, *bo| {
                const r = o / z;
                ro.* = r;
                bo.* = std.math.pow(f64, 2.0, -8.0) * @abs(r) + rel * (mg / z + @abs(r)) + 1e-5;
            }
        }
    }
}

/// Host float64 reference for one lane-attention row over an explicit list of physical key indices.
pub fn refLaneRowF64(
    allocator: std.mem.Allocator,
    q_row: []const f32,
    k_head: []const f32,
    v_head: []const f32,
    head_dim: usize,
    keys: []const usize,
    scale: f64,
    out_ref: []f64,
    out_bound: []f64,
) !void {
    const sc = try allocator.alloc(f64, keys.len);
    defer allocator.free(sc);
    const mag_v = try allocator.alloc(f64, head_dim);
    defer allocator.free(mag_v);
    @memset(out_ref, 0.0);
    @memset(mag_v, 0.0);

    var mx: f64 = -std.math.inf(f64);
    var smag: f64 = 0.0;
    for (keys, sc) |j, *sj| {
        const kr = k_head[j * head_dim ..][0..head_dim];
        var acc: f64 = 0.0;
        var m: f64 = 0.0;
        for (q_row, kr) |a, b| {
            acc += @as(f64, a) * @as(f64, b);
            m += @abs(@as(f64, a) * @as(f64, b));
        }
        sj.* = acc * scale;
        mx = @max(mx, sj.*);
        smag = @max(smag, m * scale);
    }

    var z: f64 = 0.0;
    for (keys, sc) |j, sj| {
        const pj = @exp(sj - mx);
        z += pj;
        const vr = v_head[j * head_dim ..][0..head_dim];
        for (vr, out_ref, mag_v) |vv, *o, *mg| {
            o.* += pj * @as(f64, vv);
            mg.* += pj * @abs(@as(f64, vv));
        }
    }
    const es = 2.0 * @as(f64, @floatFromInt(head_dim)) * std.math.pow(f64, 2.0, -24.0) * smag;
    const rel = std.math.pow(f64, 2.0, -10.0) + 2.0 * es + 1e-5;
    for (out_ref, out_bound, mag_v) |*o, *b, m| {
        o.* /= z;
        b.* = std.math.pow(f64, 2.0, -8.0) * @abs(o.*) + rel * (m / z + @abs(o.*)) + 1e-4;
    }
}
