//! Backend-neutral CPU reference oracle for the native LLM interface (`quickllm.llm`).
//!
//! Pure CPU: no device, no allocator, no Metal or backend assumptions. Every operation mirrors the
//! matching `quickllm.llm` / `ext.llm` / `ops` contract, validates shapes and dtypes the same way, and
//! accumulates in `f32` in a fixed row-major order.
//!
//! BF16 values are raw `u16` bit patterns (`types.bf16ToF32` / `types.f32ToBf16`, round to nearest
//! even, NaN preserved). F32 values are `f32`; indices and positions are `i32`.

const std = @import("std");
const types = @import("types.zig");
const Error = types.Error;

/// Single owner for checked `usize` shape-element products in `llm_ref`.
/// Every slice-length guard and loop bound multiplies dimensions through this helper so
/// overflowing shape products return `Error.InvalidShape` instead of panicking in Debug or
/// wrapping in ReleaseFast (#1140).
fn checkedProduct(dims: []const usize) Error!usize {
    var acc: usize = 1;
    for (dims) |dim| {
        acc = std.math.mul(usize, acc, dim) catch return Error.InvalidShape;
    }
    return acc;
}

inline fn decode(comptime T: type, v: T) f32 {
    if (T == f32) return v;
    if (T == u16) return types.bf16ToF32(v);
    @compileError("llm_ref: unsupported float element type");
}

inline fn encode(comptime T: type, v: f32) T {
    if (T == f32) return v;
    if (T == u16) return types.f32ToBf16(v);
    @compileError("llm_ref: unsupported float element type");
}

/// Single-rounded IEEE-754 `f64 -> bf16` (round-to-nearest-even, quiet NaN preserved).
/// Avoids double rounding via `f32` when `val` lies within 0.5 f32 ULP of a bf16 midpoint.
pub fn f64ToBf16(val: f64) u16 {
    const hi: f32 = @floatCast(val);
    const u: u32 = @bitCast(hi);
    const mag: u32 = u & 0x7fff_ffff;
    if (mag > 0x7f80_0000) return @truncate((u >> 16) | 0x0040);
    if (mag == 0x7f80_0000 or mag == 0) return @truncate(u >> 16);
    const low16: u32 = u & 0xffff;
    const lo: f64 = val - @as(f64, hi);
    if (low16 == 0x8000 and lo != 0.0) {
        const lo_bits: u64 = @bitCast(lo);
        const same_sign = ((u >> 31) == @as(u32, @truncate(lo_bits >> 63)));
        return @truncate((u >> 16) + @as(u32, if (same_sign) 1 else 0));
    }
    const r = u +% 0x7fff +% ((u >> 16) & 1);
    return @truncate(r >> 16);
}

inline fn encodeF64(comptime T: type, v: f64) T {
    if (T == f32) return @floatCast(v);
    if (T == u16) return f64ToBf16(v);
    @compileError("llm_ref: unsupported float element type");
}

inline fn fma(a: f32, b: f32, c: f32) f32 {
    return @mulAdd(f32, a, b, c);
}

inline fn safeSigmoid(x: f32) f32 {
    const tail: f32 = 1.0 / (1.0 + @exp(@abs(x)));
    return if (x < 0.0) tail else 1.0 - tail;
}

inline fn bf16Round(v: f32) f32 {
    return types.bf16ToF32(types.f32ToBf16(v));
}

inline fn mlxSigmoidBf16(x_u16: u16) u16 {
    const x = types.bf16ToF32(x_u16);
    const ax = bf16Round(@abs(x));
    const ex = bf16Round(@exp(ax));
    const den = bf16Round(1.0 + ex);
    const y = bf16Round(1.0 / den);
    return if (x < 0.0) types.f32ToBf16(y) else types.f32ToBf16(1.0 - y);
}

inline fn mlxSiluMulBf16(g_u16: u16, u_u16: u16) u16 {
    const g = types.bf16ToF32(g_u16);
    const u = types.bf16ToF32(u_u16);
    const s = types.bf16ToF32(mlxSigmoidBf16(g_u16));
    const silu = bf16Round(g * s);
    return types.f32ToBf16(silu * u);
}

inline fn mlxGegluBf16(g_u16: u16, u_u16: u16) u16 {
    const x = types.bf16ToF32(g_u16);
    const t_lo: f32 = if (x < -10.0) -10.0 else x;
    const t = bf16Round(if (t_lo > 10.0) 10.0 else t_lo);
    // Exact 24-bit f32 cube rounded once to bf16, matching Stock MLX `Power()(t, 3)`.
    const t3 = bf16Round((t * t) * t);
    const k0 = bf16Round(0.044715);
    const k1 = bf16Round(0.7978845608028654);
    const inner = bf16Round(k1 * bf16Round(t + bf16Round(k0 * t3)));
    const u_act = bf16Round(1.0 + bf16Round(safeTanh(inner)));
    const p1 = bf16Round(bf16Round(0.5 * x) * u_act);
    const p2 = bf16Round(bf16Round(0.5 * t) * bf16Round(u_act - u_act));
    const gelu = bf16Round(p1 + p2);
    return types.f32ToBf16(gelu * types.bf16ToF32(u_u16));
}

fn safeTanh(x: f32) f32 {
    return std.math.tanh(x);
}

fn f32ToI32(v: f32) i32 {
    if (v != v) return 0;
    if (v >= 2147483647.0) return std.math.maxInt(i32);
    if (v <= -2147483648.0) return std.math.minInt(i32);
    return @intFromFloat(v);
}

// ---------------------------------------------------------------------------
// Elementwise
// ---------------------------------------------------------------------------

pub const ElemOp = enum { add, mul, silu_mul, sub, div };

/// Elementwise binary op over equal-length contiguous vectors (`bf16` or `f32`).
pub fn elemwise(comptime T: type, a: []const T, b: []const T, out: []T, op: ElemOp) Error!void {
    if (a.len != b.len or out.len != a.len) return Error.InvalidShape;
    for (a, b, out) |av, bv, *ov| {
        if (T == u16 and op == .silu_mul) {
            ov.* = mlxSiluMulBf16(av, bv);
            continue;
        }
        const fa = decode(T, av);
        const fb = decode(T, bv);
        const r: f32 = switch (op) {
            .add => fa + fb,
            .mul => fa * fb,
            .silu_mul => (fa * safeSigmoid(fa)) * fb,
            .sub => fa - fb,
            .div => fa / fb,
        };
        ov.* = encode(T, r);
    }
}

/// Contiguous BF16 elementwise add.
pub fn add(a: []const u16, b: []const u16, out: []u16) Error!void {
    return elemwise(u16, a, b, out, .add);
}

/// Explicit dtype conversion. Supports `bf16 <-> f32`, `i32 <-> f32`, `i32 <-> bf16` and
/// same-width `i32` copies. Float to integer truncates toward zero and saturates out-of-range
/// values (`NaN` maps to 0).
pub fn cast(comptime Src: type, comptime Dst: type, src: []const Src, dst: []Dst) Error!void {
    if (src.len != dst.len) return Error.InvalidShape;
    for (src, dst) |sv, *dv| {
        dv.* = switch (Dst) {
            f32 => switch (Src) {
                f32 => sv,
                u16 => decode(u16, sv),
                i32 => @floatFromInt(sv),
                else => unreachable,
            },
            u16 => switch (Src) {
                f32 => encode(u16, sv),
                u16 => sv,
                i32 => encode(u16, @floatFromInt(sv)),
                else => unreachable,
            },
            i32 => switch (Src) {
                f32 => f32ToI32(sv),
                u16 => f32ToI32(decode(u16, sv)),
                i32 => sv,
                else => unreachable,
            },
            else => unreachable,
        };
    }
}

// ---------------------------------------------------------------------------
// Normalization and activations
// ---------------------------------------------------------------------------

/// RMSNorm over the last dimension: `rows` rows of width `h`.
pub fn rmsNorm(comptime T: type, x: []const T, weight: ?[]const T, out: []T, rows: usize, h: usize, eps: f32) Error!void {
    if (h == 0 or rows == 0) return Error.InvalidShape;
    const need = try checkedProduct(&.{ rows, h });
    if (x.len < need or out.len < need) return Error.InvalidShape;
    if (!std.math.isFinite(eps) or eps < 0.0) return Error.InvalidShape;
    if (weight) |w| {
        if (w.len < h) return Error.InvalidShape;
    }
    for (0..rows) |m| {
        const row = x[m * h ..][0..h];
        var sum_sq: f32 = 0.0;
        for (row) |v| {
            const fv = decode(T, v);
            sum_sq = fma(fv, fv, sum_sq);
        }
        const inv = @as(f32, 1.0) / @sqrt(sum_sq / @as(f32, @floatFromInt(h)) + eps);
        for (0..h) |d| {
            const fv = decode(T, row[d]);
            const v = if (weight) |w| fv * inv * decode(T, w[d]) else fv * inv;
            out[m * h + d] = encode(T, v);
        }
    }
}

/// Fused residual add + RMSNorm: `x_out = x + residual`, `normed = rms_norm(x_out, weight, eps)`.
pub fn rmsNormResidual(x: []const u16, residual: []const u16, weight: ?[]const u16, x_out: []u16, normed: []u16, rows: usize, h: usize, eps: f32) Error!void {
    if (h == 0 or rows == 0) return Error.InvalidShape;
    const need = try checkedProduct(&.{ rows, h });
    if (x.len < need or residual.len < need or x_out.len < need or normed.len < need) return Error.InvalidShape;
    if (!std.math.isFinite(eps) or eps < 0.0) return Error.InvalidShape;
    if (weight) |w| {
        if (w.len < h) return Error.InvalidShape;
    }
    for (0..rows) |m| {
        const base = m * h;
        var sum_sq: f32 = 0.0;
        for (0..h) |d| {
            const sum_bf = types.f32ToBf16(decode(u16, x[base + d]) + decode(u16, residual[base + d]));
            x_out[base + d] = sum_bf;
            const fv = types.bf16ToF32(sum_bf);
            sum_sq = fma(fv, fv, sum_sq);
        }
        const inv = @as(f32, 1.0) / @sqrt(sum_sq / @as(f32, @floatFromInt(h)) + eps);
        for (0..h) |d| {
            const fv = types.bf16ToF32(x_out[base + d]);
            const v = if (weight) |w| fv * inv * types.bf16ToF32(w[d]) else fv * inv;
            normed[base + d] = types.f32ToBf16(v);
        }
    }
}

pub const GateActivation = enum { silu, geglu };

/// Fused split gate+up activation (`gate_up [rows, 2*i]` -> `out [rows, i]`, BF16).
pub fn gated(pair: []const u16, out: []u16, rows: usize, i: usize, activation: GateActivation) Error!void {
    if (i == 0 or rows == 0) return Error.InvalidShape;
    const out_need = try checkedProduct(&.{ rows, i });
    const pair_need = try checkedProduct(&.{ out_need, 2 });
    if (pair.len < pair_need or out.len < out_need) return Error.InvalidShape;
    for (0..rows) |m| {
        const in_row = m * 2 * i;
        for (0..i) |c| {
            const g_u16 = pair[in_row + c];
            const u_u16 = pair[in_row + i + c];
            out[m * i + c] = switch (activation) {
                .silu => mlxSiluMulBf16(g_u16, u_u16),
                .geglu => mlxGegluBf16(g_u16, u_u16),
            };
        }
    }
}

// ---------------------------------------------------------------------------
// Table access and projections
// ---------------------------------------------------------------------------

fn gatherId(id_in: i32, v: usize) usize {
    var id = id_in;
    const vi: i32 = @intCast(v);
    if (id < 0) id += vi;
    if (id < 0 or id >= vi) return 0;
    return @intCast(id);
}

/// Embedding gather: `table [v, h]` rows selected by `ids`, preserving the ids shape.
pub fn gather(comptime T: type, table: []const T, ids: []const i32, out: []T, v: usize, h: usize) Error!void {
    if (v == 0 or h == 0) return Error.InvalidShape;
    const table_need = try checkedProduct(&.{ v, h });
    const out_need = try checkedProduct(&.{ ids.len, h });
    if (table.len < table_need or out.len < out_need) return Error.InvalidShape;
    for (ids, 0..) |id, m| {
        const row = gatherId(id, v) * h;
        @memcpy(out[m * h ..][0..h], table[row..][0..h]);
    }
}

/// BF16 dense linear with `w [n, k]` (NT layout): `y[m, n] = sum_k x[m, k] * w[n, k]`.
pub fn linearBf16Nt(x: []const u16, w: []const u16, y: []u16, m: usize, n: usize, k: usize) Error!void {
    if (k == 0 or n == 0) return Error.InvalidShape;
    const x_need = try checkedProduct(&.{ m, k });
    const w_need = try checkedProduct(&.{ n, k });
    const y_need = try checkedProduct(&.{ m, n });
    if (x.len < x_need or w.len < w_need or y.len < y_need) return Error.InvalidShape;
    for (0..m) |row| {
        for (0..n) |col| {
            const w_row = w[col * k ..][0..k];
            const x_row = x[row * k ..][0..k];
            var acc: f32 = 0.0;
            for (x_row, w_row) |xv, wv| acc = fma(types.bf16ToF32(xv), types.bf16ToF32(wv), acc);
            y[row * n + col] = types.f32ToBf16(acc);
        }
    }
}

/// BF16 dense linear with `w [k, n]` (NN layout): `y[m, n] = sum_k x[m, k] * w[k, n]`.
pub fn linearBf16Nn(x: []const u16, w: []const u16, y: []u16, m: usize, n: usize, k: usize) Error!void {
    if (k == 0 or n == 0) return Error.InvalidShape;
    const x_need = try checkedProduct(&.{ m, k });
    const w_need = try checkedProduct(&.{ k, n });
    const y_need = try checkedProduct(&.{ m, n });
    if (x.len < x_need or w.len < w_need or y.len < y_need) return Error.InvalidShape;
    for (0..m) |row| {
        for (0..n) |col| {
            var acc: f32 = 0.0;
            for (0..k) |kk| {
                acc = fma(types.bf16ToF32(x[row * k + kk]), types.bf16ToF32(w[kk * n + col]), acc);
            }
            y[row * n + col] = types.f32ToBf16(acc);
        }
    }
}

/// Affine nibble decode for `q4_g64_affine`: unsigned 4-bit codes packed little-endian in `u32`
/// words (8 codes per word), one BF16 scale and bias per 64-element group.
inline fn q4G64Value(codes_row: []const u32, scales_row: []const u16, biases_row: []const u16, kk: usize) f32 {
    const word = codes_row[kk >> 3];
    const q: u32 = (word >> @intCast((kk & 7) * 4)) & 0xF;
    const g = kk >> 6;
    const s = types.bf16ToF32(scales_row[g]);
    const b = types.bf16ToF32(biases_row[g]);
    return @as(f32, @floatFromInt(q)) * s + b;
}

/// Affine Q4-G64 linear (`group_size=64, bits=4, transpose=true`): `y[m, n] = sum_k x[m, k] * deq[n, k]`.
pub fn linearQ4G64(x: []const u16, codes: []const u32, scales: []const u16, biases: []const u16, y: []u16, m: usize, n: usize, k: usize) Error!void {
    if (k == 0 or n == 0 or (k % 64) != 0) return Error.InvalidShape;
    const words = k / 8;
    const groups = k / 64;
    const x_need = try checkedProduct(&.{ m, k });
    const codes_need = try checkedProduct(&.{ n, words });
    const groups_need = try checkedProduct(&.{ n, groups });
    const y_need = try checkedProduct(&.{ m, n });
    if (x.len < x_need or codes.len < codes_need or scales.len < groups_need or biases.len < groups_need or y.len < y_need) return Error.InvalidShape;
    for (0..m) |row| {
        for (0..n) |col| {
            const x_row = x[row * k ..][0..k];
            const codes_row = codes[col * words ..][0..words];
            const scales_row = scales[col * groups ..][0..groups];
            const biases_row = biases[col * groups ..][0..groups];
            var acc: f32 = 0.0;
            for (0..k) |kk| {
                acc = fma(types.bf16ToF32(x_row[kk]), q4G64Value(codes_row, scales_row, biases_row, kk), acc);
            }
            y[row * n + col] = types.f32ToBf16(acc);
        }
    }
}

pub const WeightFormat = enum { bf16_nt, bf16_nn, q4_g64_affine };

pub const WeightRef = struct {
    format: WeightFormat,
    weight: []const u16 = &.{},
    codes: []const u32 = &.{},
    scales: []const u16 = &.{},
    biases: []const u16 = &.{},
};

/// Unified quantized linear reference matching `ext.llm.quantLinear` for `bf16_nt`, `bf16_nn`
/// and `q4_g64_affine` weights (weights are single-expert slices here).
pub fn quantLinear(x: []const u16, w: WeightRef, y: []u16, m: usize, n: usize, k: usize) Error!void {
    return switch (w.format) {
        .bf16_nt => linearBf16Nt(x, w.weight, y, m, n, k),
        .bf16_nn => linearBf16Nn(x, w.weight, y, m, n, k),
        .q4_g64_affine => linearQ4G64(x, w.codes, w.scales, w.biases, y, m, n, k),
    };
}

// ---------------------------------------------------------------------------
// Position, KV cache and attention
// ---------------------------------------------------------------------------

pub const RopeConfig = struct {
    dims: u32,
    offset: i32 = 0,
    traditional: bool = false,
    base: f32 = 10000.0,
    scale: f32 = 1.0,
};

/// Deterministic RoPE on a contiguous `[b, h, s, d]` tensor (`bf16` or `f32`).
/// Computes frequencies, angles, trig, and pair rotations in `f64` and rounds once to `T`
/// (`f64ToBf16` for `bf16`, `@floatCast` for `f32`) so midpoint ties never double-round.
pub fn rope(comptime T: type, x: []const T, out: []T, b: usize, h: usize, s: usize, d: usize, cfg: RopeConfig) Error!void {
    if (d == 0 or d > 256 or cfg.dims > d or (cfg.dims & 1) != 0) return Error.InvalidShape;
    if (cfg.base <= 0.0 or !std.math.isFinite(cfg.base)) return Error.InvalidShape;
    const bhs = try checkedProduct(&.{ b, h, s });
    const need = try checkedProduct(&.{ bhs, d });
    if (x.len < need or out.len < need) return Error.InvalidShape;
    const inv_freq_scale: f64 = if (cfg.dims > 0)
        -2.0 * std.math.log2(@as(f64, cfg.base)) / @as(f64, @floatFromInt(cfg.dims))
    else
        0.0;
    const half = cfg.dims >> 1;
    var src_buf: [256]f64 = undefined;
    for (0..bhs) |row| {
        const src = x[row * d ..][0..d];
        const dst = out[row * d ..][0..d];
        for (0..d) |k| {
            src_buf[k] = @as(f64, decode(T, src[k]));
            dst[k] = src[k];
        }
        const seq: usize = row % s;
        const pos: f64 = @as(f64, @floatFromInt(@as(i64, cfg.offset) + @as(i64, @intCast(seq)))) * @as(f64, cfg.scale);
        for (0..half) |i| {
            const th: f64 = pos * std.math.exp2(@as(f64, @floatFromInt(i)) * inv_freq_scale);
            const c: f64 = @cos(th);
            const sn: f64 = @sin(th);
            const d0 = if (cfg.traditional) 2 * i else i;
            const d1 = if (cfg.traditional) 2 * i + 1 else i + half;
            const x0 = src_buf[d0];
            const x1 = src_buf[d1];
            dst[d0] = encodeF64(T, x0 * c - x1 * sn);
            dst[d1] = encodeF64(T, x0 * sn + x1 * c);
        }
    }
}

/// Copy `[b, hkv, s_new, d]` into `[b, hkv, cap, d]` at sequence offset `step`.
pub fn appendKV(src: []const u16, dst: []u16, b: usize, hkv: usize, s_new: usize, d: usize, cap: usize, step: usize) Error!void {
    if (d == 0 or step > cap or s_new > cap - step) return Error.InvalidShape;
    const bh_total = try checkedProduct(&.{ b, hkv });
    const src_need = try checkedProduct(&.{ bh_total, s_new, d });
    const dst_need = try checkedProduct(&.{ bh_total, cap, d });
    if (src.len < src_need or dst.len < dst_need) return Error.InvalidShape;
    for (0..bh_total) |bh| {
        const src_base = bh * s_new * d;
        const dst_base = bh * cap * d;
        @memcpy(dst[dst_base + step * d ..][0 .. s_new * d], src[src_base..][0 .. s_new * d]);
    }
}

pub const AttentionConfig = struct {
    scale: f32,
    causal: bool = true,
    causal_offset: u32 = 0,
    window_size: u32 = 0,
    softcap: f32 = 0.0,
};

/// Deterministic GQA dense attention over contiguous tensors:
/// `q [b, hq, sq, d]`, `k/v [b, hkv, sk, d]` -> `out [b, hq, sq, d]` (BF16).
pub fn attention(q: []const u16, k: []const u16, v: []const u16, out: []u16, b: usize, hq: usize, hkv: usize, sq: usize, sk: usize, d: usize, cfg: AttentionConfig) Error!void {
    if (d == 0 or hkv == 0 or (hq % hkv) != 0) return Error.InvalidShape;
    const q_need = try checkedProduct(&.{ b, hq, sq, d });
    const kv_need = try checkedProduct(&.{ b, hkv, sk, d });
    if (q.len < q_need or k.len < kv_need or v.len < kv_need or out.len < q_need) return Error.InvalidShape;
    const gqa = hq / hkv;
    if (d > 256) return Error.InvalidShape;
    for (0..b) |bi| {
        for (0..hq) |hi| {
            const kv_h = hi / gqa;
            for (0..sq) |si| {
                const q_off = ((bi * hq + hi) * sq + si) * d;
                const o_off = q_off;
                const max_k: usize = if (cfg.causal) @min(sk, @as(usize, cfg.causal_offset) + si + 1) else sk;
                const min_k: usize = if (cfg.window_size > 0 and max_k > cfg.window_size) max_k - cfg.window_size else 0;
                var out_acc: [256]f32 = undefined;
                @memset(out_acc[0..d], 0.0);
                if (min_k >= max_k) {
                    for (0..d) |dd| out[o_off + dd] = types.f32ToBf16(0.0);
                    continue;
                }
                var m_max: f32 = -std.math.inf(f32);
                for (min_k..max_k) |ki| {
                    const k_off = ((bi * hkv + kv_h) * sk + ki) * d;
                    var dot: f32 = 0.0;
                    for (0..d) |dd| {
                        dot = fma(types.bf16ToF32(q[q_off + dd]), types.bf16ToF32(k[k_off + dd]), dot);
                    }
                    dot *= cfg.scale;
                    if (cfg.softcap > 0.0) {
                        dot = cfg.softcap * safeTanh(std.math.clamp(dot / cfg.softcap, -15.0, 15.0));
                    }
                    m_max = if (ki == min_k) dot else @max(m_max, dot);
                }
                var l_sum: f32 = 0.0;
                for (min_k..max_k) |ki| {
                    const k_off = ((bi * hkv + kv_h) * sk + ki) * d;
                    var dot: f32 = 0.0;
                    for (0..d) |dd| {
                        dot = fma(types.bf16ToF32(q[q_off + dd]), types.bf16ToF32(k[k_off + dd]), dot);
                    }
                    dot *= cfg.scale;
                    if (cfg.softcap > 0.0) {
                        dot = cfg.softcap * safeTanh(std.math.clamp(dot / cfg.softcap, -15.0, 15.0));
                    }
                    const w_k = @exp(dot - m_max);
                    l_sum += w_k;
                    const v_off = ((bi * hkv + kv_h) * sk + ki) * d;
                    for (0..d) |dd| {
                        out_acc[dd] = fma(w_k, types.bf16ToF32(v[v_off + dd]), out_acc[dd]);
                    }
                }
                const inv_l: f32 = if (l_sum > 0.0) 1.0 / l_sum else 0.0;
                for (0..d) |dd| out[o_off + dd] = types.f32ToBf16(out_acc[dd] * inv_l);
            }
        }
    }
}

pub const PagedAttnConfig = struct {
    page_size: u32,
    scale: f32,
    is_causal: bool = true,
    window_size: u32 = 0,
    softcap: f32 = 0.0,
};

/// Deterministic paged GQA attention matching `quickllm.llm.Step.pagedAttention`:
/// `q [b, sq, hq, d]`, `k_cache/v_cache [num_pages, page_size, hkv, d]`,
/// `block_tables [b, max_pages]`, `seq_lens [b]` -> `out [b, sq, hq, d]` (BF16).
pub fn pagedGqaAttention(
    q: []const u16,
    k_cache: []const u16,
    v_cache: []const u16,
    block_tables: []const i32,
    seq_lens: []const i32,
    out: []u16,
    b: usize,
    sq: usize,
    hq: usize,
    hkv: usize,
    d: usize,
    num_pages: usize,
    max_pages: usize,
    cfg: PagedAttnConfig,
) Error!void {
    if (d == 0 or hkv == 0 or (hq % hkv) != 0 or cfg.page_size == 0) return Error.InvalidShape;
    const page_size: usize = cfg.page_size;
    const q_need = try checkedProduct(&.{ b, sq, hq, d });
    const kv_need = try checkedProduct(&.{ num_pages, page_size, hkv, d });
    const bt_need = try checkedProduct(&.{ b, max_pages });
    if (q.len < q_need or out.len < q_need) return Error.InvalidShape;
    if (k_cache.len < kv_need or v_cache.len < kv_need) return Error.InvalidShape;
    if (block_tables.len < bt_need or seq_lens.len < b) return Error.InvalidShape;
    if (d > 256) return Error.InvalidShape;
    const gqa = hq / hkv;
    var q_reg: [256]f32 = undefined;
    var acc: [256]f32 = undefined;
    for (0..b) |bi| {
        const sl: i32 = seq_lens[bi];
        for (0..sq) |si| {
            for (0..hq) |hi| {
                const o_off = ((bi * sq + si) * hq + hi) * d;
                if (sl <= 0) {
                    for (0..d) |dd| out[o_off + dd] = types.f32ToBf16(0.0);
                    continue;
                }
                const seq_len: usize = @intCast(sl);
                const kv_h = hi / gqa;
                const q_pos: usize = if (seq_len >= sq) seq_len - sq + si else si;
                const max_k: usize = if (cfg.is_causal) @min(seq_len, q_pos + 1) else seq_len;
                const min_k: usize = if (cfg.window_size > 0 and max_k > cfg.window_size) max_k - cfg.window_size else 0;
                const q_off = ((bi * sq + si) * hq + hi) * d;
                for (0..d) |dd| {
                    q_reg[dd] = types.bf16ToF32(q[q_off + dd]);
                    acc[dd] = 0.0;
                }
                var m_max: f32 = 0.0;
                var l_sum: f32 = 0.0;
                var first = true;
                for (min_k..max_k) |ki| {
                    const page_idx = ki / page_size;
                    if (page_idx >= max_pages) break;
                    const page_off = ki - page_idx * page_size;
                    const phys_page = block_tables[bi * max_pages + page_idx];
                    if (phys_page < 0 or @as(usize, @intCast(phys_page)) >= num_pages) continue;
                    const kv_slot: usize = @as(usize, @intCast(phys_page)) * page_size + page_off;
                    const kv_off = (kv_slot * hkv + kv_h) * d;
                    var dot: f32 = 0.0;
                    for (0..d) |dd| {
                        dot = fma(q_reg[dd], types.bf16ToF32(k_cache[kv_off + dd]), dot);
                    }
                    dot *= cfg.scale;
                    if (cfg.softcap > 0.0) {
                        dot = cfg.softcap * safeTanh(std.math.clamp(dot / cfg.softcap, -15.0, 15.0));
                    }
                    const m_new = if (first) dot else @max(m_max, dot);
                    const alpha: f32 = if (first) 0.0 else @exp(m_max - m_new);
                    const w_k = @exp(dot - m_new);
                    l_sum = l_sum * alpha + w_k;
                    for (0..d) |dd| {
                        acc[dd] = fma(w_k, types.bf16ToF32(v_cache[kv_off + dd]), acc[dd] * alpha);
                    }
                    m_max = m_new;
                    first = false;
                }
                const inv_l: f32 = if (l_sum > 0.0) 1.0 / l_sum else 0.0;
                for (0..d) |dd| out[o_off + dd] = types.f32ToBf16(acc[dd] * inv_l);
            }
        }
    }
}

pub const RopePagedKvConfig = struct {
    hq: u32,
    hkv: u32,
    head_dim: u32,
    rope_dims: u32,
    rope_theta: f64 = 10000.0,
    pos_scale: f32 = 1.0,
    traditional: bool = false,
    eps: f32 = 1e-6,
};

/// Fused QK-RMSNorm + RoPE + in-place paged KV append matching `quickllm.llm.Step.ropePagedAppend`:
/// `qkv [m, (hq + 2*hkv) * d]` -> `q_out [m, hq, d]`, updates `k_cache`/`v_cache [total_slots, hkv, d]`.
pub fn ropePagedKvAppend(
    qkv: []const u16,
    q_norm_w: ?[]const u16,
    k_norm_w: ?[]const u16,
    positions: []const i32,
    slot_mapping: []const i32,
    q_out: []u16,
    k_cache: []u16,
    v_cache: []u16,
    m: usize,
    total_slots: usize,
    cfg: RopePagedKvConfig,
) Error!void {
    const hq: usize = cfg.hq;
    const hkv: usize = cfg.hkv;
    const d: usize = cfg.head_dim;
    if (hq == 0 or hkv == 0 or d == 0 or d > 256 or cfg.rope_dims > cfg.head_dim or (cfg.rope_dims & 1) != 0 or cfg.rope_theta <= 0.0) return Error.InvalidShape;
    if ((q_norm_w == null) != (k_norm_w == null)) return Error.InvalidShape;
    const has_norm = q_norm_w != null;
    if (has_norm) {
        if (q_norm_w.?.len < d or k_norm_w.?.len < d) return Error.InvalidShape;
    }
    if (positions.len < m or slot_mapping.len < m) return Error.InvalidShape;
    const two_hkv = try checkedProduct(&.{ 2, hkv });
    const qkv_heads = std.math.add(usize, hq, two_hkv) catch return Error.InvalidShape;
    const row_stride = try checkedProduct(&.{ qkv_heads, d });
    const qkv_need = try checkedProduct(&.{ m, row_stride });
    const q_out_need = try checkedProduct(&.{ m, hq, d });
    const kv_need = try checkedProduct(&.{ total_slots, hkv, d });
    if (qkv.len < qkv_need or q_out.len < q_out_need) return Error.InvalidShape;
    if (k_cache.len < kv_need or v_cache.len < kv_need) return Error.InvalidShape;
    const inv_freq_scale: f64 = if (cfg.rope_dims > 0)
        -2.0 * std.math.log2(cfg.rope_theta) / @as(f64, @floatFromInt(cfg.rope_dims))
    else
        0.0;
    const rope_dims: usize = cfg.rope_dims;
    const half_rot = rope_dims >> 1;
    var buf: [256]f32 = undefined;
    for (0..m) |mi| {
        const row = qkv[mi * row_stride ..][0..row_stride];
        const pos: f64 = @as(f64, @floatFromInt(positions[mi])) * @as(f64, cfg.pos_scale);
        const slot = slot_mapping[mi];
        for (0..hq + hkv) |head_idx| {
            const is_q = head_idx < hq;
            const kv_h = if (is_q) 0 else head_idx - hq;
            if (!is_q and (slot < 0 or @as(usize, @intCast(slot)) >= total_slots)) continue;
            const src = if (is_q) row[head_idx * d ..][0..d] else row[(hq + kv_h) * d ..][0..d];
            var sum_sq: f32 = 0.0;
            for (0..d) |dd| {
                const fv = types.bf16ToF32(src[dd]);
                buf[dd] = fv;
                sum_sq = fma(fv, fv, sum_sq);
            }
            if (has_norm) {
                const inv = @as(f32, 1.0) / @sqrt(sum_sq / @as(f32, @floatFromInt(d)) + cfg.eps);
                const nw = if (is_q) q_norm_w.? else k_norm_w.?;
                for (0..d) |dd| buf[dd] = buf[dd] * inv * types.bf16ToF32(nw[dd]);
            }
            var dst: []u16 = undefined;
            if (is_q) {
                dst = q_out[(mi * hq + head_idx) * d ..][0..d];
            } else {
                const slot_usize: usize = @intCast(slot);
                dst = k_cache[(slot_usize * hkv + kv_h) * d ..][0..d];
            }
            for (0..half_rot) |i| {
                const angle: f64 = pos * std.math.exp2(@as(f64, @floatFromInt(i)) * inv_freq_scale);
                const c: f64 = @cos(angle);
                const s: f64 = @sin(angle);
                const d0 = if (cfg.traditional) 2 * i else i;
                const d1 = if (cfg.traditional) 2 * i + 1 else i + half_rot;
                const x0: f64 = buf[d0];
                const x1: f64 = buf[d1];
                dst[d0] = f64ToBf16(x0 * c - x1 * s);
                dst[d1] = f64ToBf16(x0 * s + x1 * c);
            }
            for (rope_dims..d) |dd| dst[dd] = types.f32ToBf16(buf[dd]);
            if (!is_q) {
                const slot_usize: usize = @intCast(slot);
                const v_src = row[(hq + hkv + kv_h) * d ..][0..d];
                const v_dst = v_cache[(slot_usize * hkv + kv_h) * d ..][0..d];
                @memcpy(v_dst, v_src);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Routing, argmax, combine, recurrent
// ---------------------------------------------------------------------------

/// Single-owner CPU twin for `qs_f32_bits_to_order_key` (#922, #1190):
/// maps `-0.0`, `+0.0`, and all f32 subnormals (`(u & 0x7F80_0000) == 0`) to `0x8000_0000`,
/// and preserves exact IEEE-754 ascending order for all normal and infinite values.
pub fn f32BitsToOrderKeyMlx(u: u32) u32 {
    if ((u & 0x7F80_0000) == 0) return 0x8000_0000;
    return if ((u & 0x8000_0000) != 0) ~u else (u ^ 0x8000_0000);
}

/// Greedy argmax over `[b, v]` logits (`bf16` or `f32`), lowest index wins ties.
/// Single-owner CPU twin for `qs_argmax_better_mlx` (#922 K05/K06, PD7, #1190):
/// any NaN beats any non-NaN (lowest index wins among NaNs); among non-NaNs higher
/// order key wins (`-0.0`, `+0.0`, and f32 subnormals share `0x8000_0000`), with lowest
/// index breaking ties.
pub fn argmaxBetterMlx(cand_v: f32, cand_i: usize, best_v: f32, best_i: usize) bool {
    const uc: u32 = @bitCast(cand_v);
    const ub: u32 = @bitCast(best_v);
    const cand_nan = (uc & 0x7FFF_FFFF) > 0x7F80_0000;
    const best_nan = (ub & 0x7FFF_FFFF) > 0x7F80_0000;
    if (cand_nan) return !best_nan or cand_i < best_i;
    if (best_nan) return false;
    const kc = f32BitsToOrderKeyMlx(uc);
    const kb = f32BitsToOrderKeyMlx(ub);
    return kc > kb or (kc == kb and cand_i < best_i);
}

pub fn greedyArgmax(comptime T: type, logits: []const T, ids: []i32, vals: []f32, b: usize, v: usize) Error!void {
    if (v == 0) return Error.InvalidShape;
    const need = try checkedProduct(&.{ b, v });
    if (logits.len < need or ids.len < b or vals.len < b) return Error.InvalidShape;
    for (0..b) |bi| {
        var best_i: usize = 0;
        var best_v = decode(T, logits[bi * v]);
        for (1..v) |vi| {
            const fv = decode(T, logits[bi * v + vi]);
            if (argmaxBetterMlx(fv, vi, best_v, best_i)) {
                best_v = fv;
                best_i = vi;
            }
        }
        ids[bi] = @intCast(best_i);
        vals[bi] = best_v;
    }
}

/// Total order key for an IEEE-754 `f32` bit pattern used by `greedyArgmaxPartials`
/// (single-owner match for `qs_llm_argmax_partials_f32`):
/// - Every `NaN` maps to `0` (loses to every non-NaN, including `-inf` = `0x007fffff`).
/// - `-0.0` and `+0.0` both map to `0x80000000` (tie on value).
/// - All other finite and infinite values preserve exact IEEE-754 numerical order,
///   including subnormals.
pub fn argmaxPartialsOrd(bits: u32) u32 {
    const mag = bits & 0x7fff_ffff;
    if (mag > 0x7f80_0000) return 0;
    if (mag == 0) return 0x8000_0000;
    return if ((bits & 0x8000_0000) != 0) ~bits else (bits ^ 0x8000_0000);
}

/// Strict total order on `(ord, id, raw_bits)` for `greedyArgmaxPartials`:
/// higher `ord` wins; value ties break to lowest `id`; duplicate-`id` ties (`+0.0` vs `-0.0`,
/// or distinct NaN payloads with identical `id`) break to lowest raw `u32` bit pattern
/// (`+0.0` = `0x00000000` beats `-0.0` = `0x80000000`).
pub fn argmaxPartialsBeats(
    ord_a: u32,
    id_a: u32,
    bits_a: u32,
    ord_b: u32,
    id_b: u32,
    bits_b: u32,
) bool {
    if (ord_a != ord_b) return ord_a > ord_b;
    if (id_a != id_b) return id_a < id_b;
    return bits_a < bits_b;
}

/// Deterministic reduction of `[b, n]` `(f32 val, u32 id)` argmax partials into
/// `out_id[b]` and `out_val[b]` matching `qs_llm_argmax_partials_f32`.
/// Total, associative, and commutative across ties, `-0.0/+0.0`, `NaN`, and `±inf`.
pub fn greedyArgmaxPartials(
    pval: []const f32,
    pid: []const u32,
    out_id: []u32,
    out_val: []f32,
    b: usize,
    n: usize,
) Error!void {
    if (n == 0) return Error.InvalidShape;
    const total = std.math.mul(usize, b, n) catch return Error.InvalidShape;
    if (pval.len < total or pid.len < total or out_id.len < b or out_val.len < b) {
        return Error.InvalidShape;
    }
    for (0..b) |bi| {
        const base = bi * n;
        var best_bits: u32 = @bitCast(pval[base]);
        var best_ord: u32 = argmaxPartialsOrd(best_bits);
        var best_id: u32 = pid[base];
        for (1..n) |ni| {
            const bits: u32 = @bitCast(pval[base + ni]);
            const ord: u32 = argmaxPartialsOrd(bits);
            const id: u32 = pid[base + ni];
            if (argmaxPartialsBeats(ord, id, bits, best_ord, best_id, best_bits)) {
                best_ord = ord;
                best_id = id;
                best_bits = bits;
            }
        }
        out_id[bi] = best_id;
        out_val[bi] = @bitCast(best_bits);
    }
}

pub const MoeRouteConfig = struct {
    top_k: u32,
    use_sigmoid: bool = false,
    renorm: bool = true,
    route_scale: f32 = 1.0,
};

fn routeTopKSelect(score: []const f32, ids: []i32, row: usize, e: usize, top_k: usize) void {
    var used: [512]bool = undefined;
    @memset(used[0..e], false);
    for (0..top_k) |ki| {
        var best: f32 = -3.402823466e+38;
        var best_i: usize = e;
        var have = false;
        for (0..e) |ei| {
            if (used[ei]) continue;
            if (!have or score[ei] > best) {
                have = true;
                best = score[ei];
                best_i = ei;
            }
        }
        used[best_i] = true;
        ids[row * top_k + ki] = @intCast(best_i);
    }
}

/// Deterministic MoE top-k router with F32 weights matching `ext.llm.moeRouteTopK`.
/// `logits [m, e]` BF16, optional `bias [e]` F32 -> `ids [m, k]` i32, `weights [m, k]` F32.
pub fn moeRouteTopK(logits: []const u16, bias: ?[]const f32, ids: []i32, weights: []f32, m: usize, e: usize, cfg: MoeRouteConfig) Error!void {
    if (e == 0 or e > 512 or cfg.top_k == 0 or cfg.top_k > 16 or cfg.top_k > e) return Error.InvalidShape;
    const top_k: usize = cfg.top_k;
    const logits_need = try checkedProduct(&.{ m, e });
    const out_need = try checkedProduct(&.{ m, top_k });
    if (logits.len < logits_need or ids.len < out_need or weights.len < out_need) return Error.InvalidShape;
    if (bias) |bt| {
        if (bt.len < e) return Error.InvalidShape;
    }
    var probs: [512]f32 = undefined;
    var score: [512]f32 = undefined;
    for (0..m) |mi| {
        const row = logits[mi * e ..][0..e];
        if (cfg.use_sigmoid) {
            for (0..e) |ei| {
                const pr = safeSigmoid(types.bf16ToF32(row[ei]));
                probs[ei] = pr;
                score[ei] = if (bias) |bt| pr + bt[ei] else pr;
            }
        } else {
            var max_v: f32 = types.bf16ToF32(row[0]);
            for (row) |lv| max_v = @max(max_v, types.bf16ToF32(lv));
            var sum: f32 = 0.0;
            for (0..e) |ei| {
                const ex = @exp(types.bf16ToF32(row[ei]) - max_v);
                probs[ei] = ex;
                sum += ex;
            }
            const inv_sum = 1.0 / sum;
            for (0..e) |ei| {
                const pr = probs[ei] * inv_sum;
                probs[ei] = pr;
                score[ei] = if (bias) |bt| pr + bt[ei] else pr;
            }
        }
        routeTopKSelect(score[0..e], ids, mi, e, top_k);
        var w_sum: f32 = 0.0;
        for (0..top_k) |ki| w_sum += probs[@intCast(ids[mi * top_k + ki])];
        const scale: f32 = if (cfg.renorm and w_sum > 0.0) cfg.route_scale / w_sum else cfg.route_scale;
        for (0..top_k) |ki| {
            const pr = probs[@intCast(ids[mi * top_k + ki])];
            weights[mi * top_k + ki] = pr * scale;
        }
    }
}

/// MoE top-k router with BF16 output weights matching `qs_llm_moe_route_topk_bf16_out_bf16`
/// (softmax only; BF16 probabilities, BF16 running sum, renorm against the BF16 sum).
pub fn moeRouteTopKBf16Weights(logits: []const u16, bias: ?[]const f32, ids: []i32, weights: []u16, m: usize, e: usize, cfg: MoeRouteConfig) Error!void {
    if (cfg.use_sigmoid) return Error.InvalidDType;
    if (e == 0 or e > 512 or cfg.top_k == 0 or cfg.top_k > 16 or cfg.top_k > e) return Error.InvalidShape;
    const top_k: usize = cfg.top_k;
    const logits_need = try checkedProduct(&.{ m, e });
    const out_need = try checkedProduct(&.{ m, top_k });
    if (logits.len < logits_need or ids.len < out_need or weights.len < out_need) return Error.InvalidShape;
    if (bias) |bt| {
        if (bt.len < e) return Error.InvalidShape;
    }
    var score: [512]f32 = undefined;
    for (0..m) |mi| {
        const row = logits[mi * e ..][0..e];
        var max_v: f32 = types.bf16ToF32(row[0]);
        for (row) |lv| max_v = @max(max_v, types.bf16ToF32(lv));
        var sum: f32 = 0.0;
        for (0..e) |ei| {
            const ex = @exp(types.bf16ToF32(row[ei]) - max_v);
            sum += ex;
            score[ei] = if (bias) |bt| types.bf16ToF32(row[ei]) + bt[ei] else types.bf16ToF32(row[ei]);
        }
        const inv_sum = 1.0 / sum;
        routeTopKSelect(score[0..e], ids, mi, e, top_k);
        var tot: f32 = 0.0;
        for (0..top_k) |ki| {
            const id: usize = @intCast(ids[mi * top_k + ki]);
            const p = types.bf16ToF32(types.f32ToBf16(@exp(types.bf16ToF32(row[id]) - max_v) * inv_sum));
            tot = types.bf16ToF32(types.f32ToBf16(p + tot));
        }
        for (0..top_k) |ki| {
            const id: usize = @intCast(ids[mi * top_k + ki]);
            const w = types.bf16ToF32(types.f32ToBf16(@exp(types.bf16ToF32(row[id]) - max_v) * inv_sum));
            const out_w: f32 = if (cfg.renorm and tot > 0.0)
                (w / types.bf16ToF32(types.f32ToBf16(tot))) * cfg.route_scale
            else
                w * cfg.route_scale;
            weights[mi * top_k + ki] = types.f32ToBf16(out_w);
        }
    }
}

/// Combine routed expert rows in route order: `x [m, routes, n]` BF16, `weights [m, routes]` F32 -> `out [m, n]` BF16.
pub fn combine(x: []const u16, weights: []const f32, out: []u16, m: usize, routes: usize, n: usize) Error!void {
    if (m == 0 or routes == 0 or n == 0) return Error.InvalidShape;
    const mr = try checkedProduct(&.{ m, routes });
    const x_need = try checkedProduct(&.{ mr, n });
    const out_need = try checkedProduct(&.{ m, n });
    if (x.len < x_need or weights.len < mr or out.len < out_need) return Error.InvalidShape;
    for (0..m) |mi| {
        for (0..n) |ni| {
            var sum: f32 = 0.0;
            for (0..routes) |ri| {
                sum = fma(types.bf16ToF32(x[(mi * routes + ri) * n + ni]), weights[mi * routes + ri], sum);
            }
            out[mi * n + ni] = types.f32ToBf16(sum);
        }
    }
}

/// Grouped expert projection matching `ext.llm.dispatchGrouped`: `ids [tokens, routes]` i32 select
/// the expert (negative wraps, out-of-range maps to expert 0). `x` is `[tokens, k]` when `x_routes == 0`
/// or `[tokens, routes, k]` when `x_routes == routes`. Bank layouts: `bf16_nt` expert `[n, k]`,
/// `bf16_nn` expert `[k, n]`, `q4_g64_affine` expert codes `[n, k/8]` + scales/biases `[n, k/64]`.
pub fn groupedLinear(
    x: []const u16,
    bank: WeightRef,
    ids: []const i32,
    out: []u16,
    tokens: usize,
    routes: usize,
    k: usize,
    n: usize,
    x_routes: ?usize,
) Error!void {
    if (k == 0 or n == 0 or tokens == 0 or routes == 0) return Error.InvalidShape;
    const total_rows = try checkedProduct(&.{ tokens, routes });
    const out_need = try checkedProduct(&.{ total_rows, n });
    if (ids.len < total_rows or out.len < out_need) return Error.InvalidShape;
    const xr = x_routes orelse 0;
    if (xr != 0 and xr != routes) return Error.InvalidShape;
    const x_rows = if (xr == 0) tokens else total_rows;
    const x_need = try checkedProduct(&.{ x_rows, k });
    if (x.len < x_need) return Error.InvalidShape;
    var experts: usize = 0;
    switch (bank.format) {
        .bf16_nt, .bf16_nn => {
            const per_expert = try checkedProduct(&.{ n, k });
            experts = bank.weight.len / per_expert;
        },
        .q4_g64_affine => {
            if ((k % 64) != 0) return Error.InvalidShape;
            const per_expert_codes = try checkedProduct(&.{ n, k / 8 });
            experts = bank.codes.len / per_expert_codes;
            if (experts == 0) return Error.InvalidShape;
            const per_expert_groups = try checkedProduct(&.{ n, k / 64 });
            const need_groups = try checkedProduct(&.{ experts, per_expert_groups });
            if (bank.scales.len < need_groups or bank.biases.len < need_groups) return Error.InvalidShape;
        },
    }
    if (experts == 0) return Error.InvalidShape;
    for (0..total_rows) |mi| {
        const e_off = gatherId(ids[mi], experts);
        const x_row = if (xr == 0) x[(mi / routes) * k ..][0..k] else x[mi * k ..][0..k];
        const dst = out[mi * n ..][0..n];
        switch (bank.format) {
            .bf16_nt => {
                const w_e = bank.weight[e_off * n * k ..][0 .. n * k];
                for (0..n) |col| {
                    var acc: f32 = 0.0;
                    const w_row = w_e[col * k ..][0..k];
                    for (x_row, w_row) |xv, wv| acc = fma(types.bf16ToF32(xv), types.bf16ToF32(wv), acc);
                    dst[col] = types.f32ToBf16(acc);
                }
            },
            .bf16_nn => {
                const w_e = bank.weight[e_off * k * n ..][0 .. k * n];
                for (0..n) |col| {
                    var acc: f32 = 0.0;
                    for (0..k) |kk| {
                        acc = fma(types.bf16ToF32(x_row[kk]), types.bf16ToF32(w_e[kk * n + col]), acc);
                    }
                    dst[col] = types.f32ToBf16(acc);
                }
            },
            .q4_g64_affine => {
                const words = k / 8;
                const groups = k / 64;
                const c_e = bank.codes[e_off * n * words ..][0 .. n * words];
                const s_e = bank.scales[e_off * n * groups ..][0 .. n * groups];
                const b_e = bank.biases[e_off * n * groups ..][0 .. n * groups];
                for (0..n) |col| {
                    const c_row = c_e[col * words ..][0..words];
                    const s_row = s_e[col * groups ..][0..groups];
                    const b_row = b_e[col * groups ..][0..groups];
                    var acc: f32 = 0.0;
                    for (0..k) |kk| {
                        acc = fma(types.bf16ToF32(x_row[kk]), q4G64Value(c_row, s_row, b_row, kk), acc);
                    }
                    dst[col] = types.f32ToBf16(acc);
                }
            },
        }
    }
}

/// DeltaNet / GDN single-token recurrent state step mutating `state [b, h, dv, dk]` in place and
/// writing `out [b, h, dv]` (BF16), matching `ext.llm.gdnStep`.
pub fn gdnStep(
    q: []const u16,
    k: []const u16,
    v: []const u16,
    decay: []const f32,
    beta: []const f32,
    state: []f32,
    out: []u16,
    b: usize,
    h: usize,
    dk: usize,
    dv: usize,
) Error!void {
    if (b == 0 or h == 0 or dk == 0 or dv == 0) return Error.InvalidShape;
    const bh_total = try checkedProduct(&.{ b, h });
    const qk_need = try checkedProduct(&.{ bh_total, dk });
    const v_need = try checkedProduct(&.{ bh_total, dv });
    const state_need = try checkedProduct(&.{ v_need, dk });
    if (q.len < qk_need or k.len < qk_need or v.len < v_need) return Error.InvalidShape;
    if (decay.len < bh_total or beta.len < bh_total) return Error.InvalidShape;
    if (state.len < state_need or out.len < v_need) return Error.InvalidShape;
    for (0..bh_total) |bh| {
        const q_row = q[bh * dk ..][0..dk];
        const k_row = k[bh * dk ..][0..dk];
        const g_val = decay[bh];
        const b_val = beta[bh];
        for (0..dv) |dvi| {
            const v_val = types.bf16ToF32(v[bh * dv + dvi]);
            const s_row = state[(bh * dv + dvi) * dk ..][0..dk];
            var pred: f32 = 0.0;
            for (0..dk) |i| {
                const s_dec = s_row[i] * g_val;
                s_row[i] = s_dec;
                pred = fma(s_dec, types.bf16ToF32(k_row[i]), pred);
            }
            const delta = b_val * (v_val - pred);
            var out_v: f32 = 0.0;
            for (0..dk) |i| {
                const s_new = fma(types.bf16ToF32(k_row[i]), delta, s_row[i]);
                s_row[i] = s_new;
                out_v = fma(s_new, types.bf16ToF32(q_row[i]), out_v);
            }
            out[bh * dv + dvi] = types.f32ToBf16(out_v);
        }
    }
}
