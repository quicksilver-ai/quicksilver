// SPDX-License-Identifier: Apache-2.0
//! Shared parameter layouts, `#488` threadgroup SRAM budget calculations, launch geometry,
//! and analytical float64 reference evaluators for `quickgroup-attn`.

const std = @import("std");
const attn_abi = @import("quickgroup_attn_msl").attn_abi;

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

pub const QsAttnDenseNaxParams = attn_abi.QsAttnDenseNaxParams;
pub const QsAttnLanePartialParams = attn_abi.QsAttnLanePartialParams;

pub fn ceilDiv(a: u32, b: u32) u32 {
    return (a + b - 1) / b;
}

/// Split a signed 64-bit stride into `(lo, hi)` `u32` words for KGDAG `Params` ABI
/// (since fusion `OperandSpec` structurally bans `.scalar_u64`).
pub fn splitI64(v: i64) [2]u32 {
    const u: u64 = @bitCast(v);
    return .{ @truncate(u), @truncate(u >> 32) };
}

/// Round to nearest even (IEEE-754 `rint` semantics matching Metal `metal::rint`).
pub fn rintF32(x: f32) f32 {
    const r = @round(x);
    // Zig `@round` is ties-away-from-zero; adjust exact half-integers toward even.
    const diff = x - @trunc(x);
    if (@abs(diff) == 0.5) {
        const ri: i64 = @intFromFloat(r);
        if (@rem(ri, 2) != 0) {
            return if (x > 0.0) r - 1.0 else r + 1.0;
        }
    }
    return r;
}

/// Exact CPU reference for `AttnInt8QuantCore` (matching turbonax `src/dit/int8_attn_quant.metal` bit-for-bit).
/// Input `x_f32` is `[B, H, L, D]` (values already quantized to BF16 as f32), optional `mean_f32` is `[B * H, D]`.
pub fn refInt8Quant(
    x_f32: []const f32,
    mean_f32: ?[]const f32,
    b: usize,
    h: usize,
    l: usize,
    d: usize,
    rows: usize,
    eps: f32,
    divide: bool,
    out_q: []i8,
    out_scales: []f32,
) void {
    const nb = (l + rows - 1) / rows;
    for (0..(b * h)) |bh| {
        const m_row = if (mean_f32) |m| m[bh * d ..][0..d] else null;
        for (0..nb) |blk| {
            const r0 = blk * rows;
            const nr = @min(l - r0, rows);
            var amax: f32 = 0.0;
            for (0..nr) |t| {
                const src = x_f32[((bh * l) + r0 + t) * d ..][0..d];
                for (0..d) |c| {
                    const mv: f32 = if (m_row) |mr| mr[c] else 0.0;
                    const v = src[c] - mv;
                    amax = @max(amax, @abs(v));
                }
            }
            const sc: f32 = @max(amax, eps) / 127.0;
            const inv: f32 = 1.0 / sc;
            out_scales[bh * nb + blk] = sc;
            for (0..nr) |t| {
                const src = x_f32[((bh * l) + r0 + t) * d ..][0..d];
                const dst = out_q[((bh * l) + r0 + t) * d ..][0..d];
                for (0..d) |c| {
                    const mv: f32 = if (m_row) |mr| mr[c] else 0.0;
                    const v = src[c] - mv;
                    const scaled = if (divide) (v / sc) else (v * inv);
                    const qi: i32 = std.math.clamp(@as(i32, @intFromFloat(rintF32(scaled))), -127, 127);
                    dst[c] = @intCast(qi);
                }
            }
        }
    }
}

/// Exact CPU reference for `AttnInt8VprepCore` (matching turbonax `src/dit/int8_attn_vprep.metal` bit-for-bit).
/// `v_f32`: `[KVH, L, D]`, `vm`: `[KVH, D]` -> `out_vi`: `[KVH, L, D]`.
pub fn refInt8Vprep(
    v_f32: []const f32,
    vm: []const f32,
    kvh: usize,
    l: usize,
    d: usize,
    out_vi: []i8,
) void {
    for (0..kvh) |hk| {
        const vm_row = vm[hk * d ..][0..d];
        for (0..l) |t| {
            const src = v_f32[(hk * l + t) * d ..][0..d];
            const dst = out_vi[(hk * l + t) * d ..][0..d];
            for (0..d) |c| {
                const sc: f32 = @max(vm_row[c], 1e-20) / 127.0;
                const qi: i32 = std.math.clamp(@as(i32, @intFromFloat(rintF32(src[c] / sc))), -127, 127);
                dst[c] = @intCast(qi);
            }
        }
    }
}

/// CPU reference for `AttnFlashInt8D128Core` (`q8_qkv`, `D=128`, unmasked).
/// Computes the exact integer-quantized Q@K^T + per-block exp2 + INT8 P@V algorithm in float64
/// and writes token-major `[LQ, H, 128]` f64 reference outputs.
pub fn refFlashInt8D128F64(
    allocator: std.mem.Allocator,
    qi: []const i8,
    ki: []const i8,
    vi: []const i8,
    qs_arr: []const f32,
    ks_arr: []const f32,
    vm: []const f32,
    h: usize,
    kvh: usize,
    lq: usize,
    l: usize,
    scale: f64,
    out_ref: []f64,
) !void {
    const d: usize = 128;
    const bk: usize = 32;
    const nb = (l + bk - 1) / bk;
    const gqa = h / kvh;
    const log2e: f64 = 1.44269504088896340736;
    const log127: f64 = 6.98868468677;
    const scale_log2e = scale * log2e;

    var of_row = try allocator.alloc(f64, d);
    defer allocator.free(of_row);

    for (0..h) |head| {
        const hk = head / gqa;
        const kbs = ks_arr[hk * nb ..][0..nb];
        const vm_row = vm[hk * d ..][0..d];
        for (0..lq) |row| {
            const q_row = qi[(head * lq + row) * d ..][0..d];
            const qsc: f64 = @as(f64, qs_arr[head * lq + row]) * scale_log2e;
            var m: f64 = -std.math.inf(f64);
            var l_acc: f64 = 0.0;
            @memset(of_row, 0.0);

            for (0..nb) |kb| {
                const k0 = kb * bk;
                const k_end = @min(k0 + bk, l);
                var scores: [bk]i32 = @splat(std.math.minInt(i32));
                var imx: i32 = std.math.minInt(i32);
                for (k0..k_end) |ki_idx| {
                    const k_row = ki[(hk * l + ki_idx) * d ..][0..d];
                    var acc: i32 = 0;
                    for (0..d) |c| {
                        acc += @as(i32, q_row[c]) * @as(i32, k_row[c]);
                    }
                    scores[ki_idx - k0] = acc;
                    imx = @max(imx, acc);
                }
                const c_scale = qsc * @as(f64, kbs[kb]);
                const mb = @as(f64, @floatFromInt(imx)) * c_scale;
                const mn = @max(m, mb);
                const fac = if (m == -std.math.inf(f64)) 0.0 else std.math.exp2(m - mn);
                const bs = std.math.exp2(mb - mn);
                m = mn;
                const off = log127 - mb;

                var p_i8: [bk]i8 = @splat(0);
                var rs: i32 = 0;
                for (0..(k_end - k0)) |j| {
                    const pv_f = std.math.exp2(@as(f64, @floatFromInt(scores[j])) * c_scale + off);
                    const pv: i32 = @intFromFloat(rintF32(@floatCast(pv_f)));
                    rs += pv;
                    p_i8[j] = @intCast(std.math.clamp(pv, 0, 127));
                }
                l_acc = l_acc * fac + @as(f64, @floatFromInt(rs)) * bs;
                for (0..d) |c| {
                    var o_i32: i32 = 0;
                    for (0..(k_end - k0)) |j| {
                        o_i32 += @as(i32, p_i8[j]) * @as(i32, vi[(hk * l + k0 + j) * d + c]);
                    }
                    of_row[c] = of_row[c] * fac + @as(f64, @floatFromInt(o_i32)) * bs;
                }
            }

            const dst = out_ref[(row * h + head) * d ..][0..d];
            for (0..d) |c| {
                const vc = @max(@as(f64, vm_row[c]), 1e-20) / (127.0 * l_acc);
                dst[c] = of_row[c] * vc;
            }
        }
    }
}

/// CPU float64 reference for `AttnDenseNax256Q8Core` (`q8_qk_bf16_v`, `DK=DV=256`).
/// Uses exact integer Q@K^T products scaled by `q_s * k_s * scale`, softmax, and BF16 `V`.
pub fn refDense256Q8F64(
    allocator: std.mem.Allocator,
    qi: []const i8,
    ki: []const i8,
    qs_arr: []const f32,
    ks_arr: []const f32,
    v: []const f32,
    sinks: ?[]const f32,
    h: usize,
    hkv: usize,
    ql: usize,
    kl: usize,
    bq: usize,
    scale: f64,
    causal: bool,
    window: usize,
    out_ref: []f64,
) !void {
    const d: usize = 256;
    const bk: usize = 32;
    const nq = (ql + bq - 1) / bq;
    const nk = (kl + bk - 1) / bk;
    const g = h / hkv;
    const sc = try allocator.alloc(f64, kl);
    defer allocator.free(sc);
    const ref_row = try allocator.alloc(f64, d);
    defer allocator.free(ref_row);

    for (0..h) |hi| {
        const hk = hi / g;
        for (0..ql) |q_idx| {
            const lo: usize = if (causal) blk: {
                const pos = q_idx + kl - ql;
                break :blk if (window > 0 and pos + 1 > window) (pos + 1 - window) else 0;
            } else 0;
            const hi_end: usize = if (causal) (q_idx + kl - ql + 1) else kl;
            const qr = qi[(hi * ql + q_idx) * d ..][0..d];
            const q_s: f64 = @as(f64, qs_arr[hi * nq + (q_idx / bq)]);
            var mx: f64 = if (sinks) |sk| @as(f64, sk[hi]) else -std.math.inf(f64);
            for (lo..hi_end) |j| {
                const kr = ki[(hk * kl + j) * d ..][0..d];
                var acc: i32 = 0;
                for (0..d) |c| acc += @as(i32, qr[c]) * @as(i32, kr[c]);
                const k_s: f64 = @as(f64, ks_arr[hk * nk + (j / bk)]);
                sc[j] = @as(f64, @floatFromInt(acc)) * q_s * k_s * scale;
                mx = @max(mx, sc[j]);
            }
            var z: f64 = if (sinks) |sk| @exp(@as(f64, sk[hi]) - mx) else 0.0;
            @memset(ref_row, 0.0);
            for (lo..hi_end) |j| {
                const pj = @exp(sc[j] - mx);
                z += pj;
                const vr = v[(hk * kl + j) * d ..][0..d];
                for (vr, ref_row) |vv, *o| o.* += pj * @as(f64, vv);
            }
            const dst = out_ref[(hi * ql + q_idx) * d ..][0..d];
            for (ref_row, dst) |o, *ro| ro.* = if (z > 0.0) (o / z) else 0.0;
        }
    }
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

pub fn sparseBlockBatchTgpBytes() usize {
    // k_tg[8][32] uint4 (4096B) + v_tg[8][32] uint4 (4096B) + anc_pos[16] (64B) + nsel/n_anc (8B) + tok_ok[8] (8B) = 8272B, padded to 8288B
    return 8288;
}

pub fn denseNax256Q8TgpBytes(wm: u32) usize {
    return @as(usize, wm) * 2 * 16 * 32 * @sizeOf(f32);
}

/// Exact CPU float64 reference for one row of `AttnSparseBlockBatchBf16Core` (`PR-10`, `b_cap <= 10`).
/// Resolves the exact selected block list (`blk_ids` until `0x7fffffff`) plus history tail and
/// active query-chunk ancestors (`tree_mode != 0` via `anc_mask`, or causal `0..=s_loc`), then
/// delegates to `refLaneRowF64` over a virtual concatenated `[hist_k | new_k]` sequence.
pub fn refSparseBlockRowF64(
    allocator: std.mem.Allocator,
    q_row: []const f32,
    hist_k_head: []const f32,
    hist_v_head: []const f32,
    new_k_head: []const f32,
    new_v_head: []const f32,
    blk_ids: []const i32,
    p0: usize,
    q_len: usize,
    nk_len: usize,
    ratio: usize,
    kb: usize,
    nb_blk_limit: usize,
    tree_mode: bool,
    anc_mask: u32,
    s_loc: usize,
    scale: f64,
    out_ref: []f64,
    out_bound: []f64,
) !void {
    const d: usize = 256;
    var nsel: usize = 0;
    while (nsel < kb and nsel < blk_ids.len and blk_ids[nsel] != 0x7fffffff) : (nsel += 1) {}
    const sel_len = nsel * ratio;

    var anc_pos: [16]usize = undefined;
    var n_anc: usize = 0;
    if (tree_mode) {
        const lim = @min(nk_len, 16);
        for (0..lim) |u| {
            if (((anc_mask >> @intCast(u)) & 1) != 0) {
                anc_pos[n_anc] = p0 + u;
                n_anc += 1;
            }
        }
    }

    var positions: std.ArrayListUnmanaged(usize) = .empty;
    defer positions.deinit(allocator);

    if (tree_mode) {
        if (kb == 0) {
            for (0..p0) |j| try positions.append(allocator, j);
            for (0..n_anc) |a| try positions.append(allocator, anc_pos[a]);
        } else {
            const hist_complete = if (p0 > 0) p0 / ratio else 0;
            const tail_start = hist_complete * ratio;
            const n_htail = if (p0 > tail_start) p0 - tail_start else 0;
            const n_extra_node = if (nb_blk_limit > 0) (n_htail + n_anc) / ratio else 0;
            const n_anc_tail_off = if (n_extra_node > 0) (n_extra_node * ratio - n_htail) else 0;
            const n_htail_eff = if (n_extra_node > 0) 0 else n_htail;
            const n_anc_tail = if (n_anc > n_anc_tail_off) (n_anc - n_anc_tail_off) else 0;
            const total = sel_len + n_htail_eff + n_anc_tail;
            for (0..total) |j| {
                if (j < sel_len) {
                    const b_idx = @as(usize, @intCast(blk_ids[j / ratio]));
                    const off = j % ratio;
                    if (b_idx < hist_complete) {
                        try positions.append(allocator, b_idx * ratio + off);
                    } else {
                        const local = (b_idx - hist_complete) * ratio + off;
                        if (local < n_htail) {
                            try positions.append(allocator, tail_start + local);
                        } else {
                            const ai = local - n_htail;
                            if (ai < n_anc) try positions.append(allocator, anc_pos[ai]);
                        }
                    }
                } else {
                    const tail_i = j - sel_len;
                    if (tail_i < n_htail_eff) {
                        try positions.append(allocator, tail_start + tail_i);
                    } else {
                        const ai = n_anc_tail_off + (tail_i - n_htail_eff);
                        if (ai < n_anc) try positions.append(allocator, anc_pos[ai]);
                    }
                }
            }
        }
    } else {
        const pv = p0 + s_loc;
        const complete = (pv + 1) / ratio;
        const tail_start = if (kb == 0) 0 else complete * ratio;
        const tok_end = @min(pv + 1, p0 + q_len);
        const ntail = if (tok_end > tail_start) (tok_end - tail_start) else 0;
        const total = if (tok_end > 0) (sel_len + ntail) else 0;
        for (0..total) |j| {
            if (j < sel_len) {
                const b_idx = @as(usize, @intCast(blk_ids[j / ratio]));
                try positions.append(allocator, b_idx * ratio + (j % ratio));
            } else {
                try positions.append(allocator, tail_start + (j - sel_len));
            }
        }
    }

    if (positions.items.len == 0) {
        @memset(out_ref, 0.0);
        @memset(out_bound, 1e-4);
        return;
    }

    // Build contiguous virtual K/V table for the resolved token positions.
    const n_pos = positions.items.len;
    const vk = try allocator.alloc(f32, n_pos * d);
    defer allocator.free(vk);
    const vv = try allocator.alloc(f32, n_pos * d);
    defer allocator.free(vv);
    const idxs = try allocator.alloc(usize, n_pos);
    defer allocator.free(idxs);

    for (positions.items, 0..) |pos, i| {
        idxs[i] = i;
        if (pos < p0) {
            @memcpy(vk[i * d ..][0..d], hist_k_head[pos * d ..][0..d]);
            @memcpy(vv[i * d ..][0..d], hist_v_head[pos * d ..][0..d]);
        } else {
            const ni = pos - p0;
            @memcpy(vk[i * d ..][0..d], new_k_head[ni * d ..][0..d]);
            @memcpy(vv[i * d ..][0..d], new_v_head[ni * d ..][0..d]);
        }
    }

    try refLaneRowF64(allocator, q_row, vk, vv, d, idxs, scale, out_ref, out_bound);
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
