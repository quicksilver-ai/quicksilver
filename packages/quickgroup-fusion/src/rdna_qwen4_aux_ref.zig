// SPDX-License-Identifier: Apache-2.0
//! Single-owner CPU references and unit tests for the 15 portable C++14 Form A Qwen4 RDNA
//! auxiliary kernels in `packages/quickgroup-fusion/kernels/qs_fusion_rdna_qwen4_aux.qk.hpp` (#207).

const std = @import("std");
const common_header = @import("quickgroup_common_header");
const qf = @import("quickformats");
pub const standalone_msl = @import("quickgroup_fusion_standalone_msl");

pub const Error = error{
    InvalidShape,
    OutputTooSmall,
    UnsupportedRopeTheta,
};

pub const QSA_ROPE_THETA: f32 = 10_000_000.0;

/// Single-owner llama.cpp RoPE frequency table (`theta = 1e7`, `rope_dim = 64`),
/// `powf(powf(1e7, -2/64), i)` for `i = 0..31` (bit-identical to `qsa_qk_rope_kv16.s` `.Ltab`).
pub const QSA_LLAMA_ROPE_FREQ_BITS_D64 = [32]u32{
    0x3f800000, 0x3f1ab32b, 0x3ebaf81a, 0x3e61f835,
    0x3e088d77, 0x3da50956, 0x3d47763e, 0x3cf11175,
    0x3c91ad38, 0x3c301051, 0x3bd4ca13, 0x3b80967d,
    0x3b1b690c, 0x3abbd3eb, 0x3a6301e0, 0x3a092e01,
    0x39a5cb5e, 0x394860bf, 0x38f22ce1, 0x3892587d,
    0x3830df50, 0x37d5c440, 0x37812daa, 0x371c1fc2,
    0x36bcb0bf, 0x36640cc4, 0x3609cf49, 0x35a68e4a,
    0x35494c54, 0x34f34999, 0x3493048c, 0x3431af42,
};

/// Single-owner MLX 0.33.0 RoPE frequency table (`theta = 1e7`, `rope_dim = 128`),
/// exact Apple Silicon `metal::exp2(-(i / 64) * log2(1e7))` bits for `i = 0..63`
/// (matches stock MLX `rope_bfloat16` & Metal `#388`; 25 entries are +1 ULP vs IEEE `exp2f`).
pub const DF_MLX_ROPE_FREQ_BITS_D128 = [64]u32{
    0x3f800000, 0x3f470165, 0x3f1ab32b, 0x3ef0843d,
    0x3ebaf81b, 0x3e9157e2, 0x3e61f836, 0x3e2fa92d,
    0x3e088d78, 0x3dd44d6d, 0x3da50958, 0x3d804b2a,
    0x3d47763f, 0x3d1b0e03, 0x3cf11177, 0x3cbb65e6,
    0x3c91ad3a, 0x3c627ce4, 0x3c301054, 0x3c08dda5,
    0x3bd4ca17, 0x3ba56a40, 0x3b809680, 0x3b47eb64,
    0x3b1b690c, 0x3af19f06, 0x3abbd3f1, 0x3a9202c2,
    0x3a6301e3, 0x3a3077b6, 0x3a092e07, 0x39d54706,
    0x39a5cb62, 0x3980e202, 0x394860c0, 0x391bc44f,
    0x38f22ce7, 0x38bc423c, 0x3892587f, 0x38638730,
    0x3830df56, 0x38097e8e, 0x37d5c443, 0x37a62cbd,
    0x37812db0, 0x3748d66a, 0x371c1fcd, 0x36f2bb1d,
    0x36bcb0c0, 0x3692ae75, 0x36640ccb, 0x3631472b,
    0x3609cf51, 0x35d641ca, 0x35a68e4a, 0x3581798b,
    0x35494c59, 0x351c7b6d, 0x34f349a5, 0x34bd1f8d,
    0x34930497, 0x346492b5, 0x3431af44, 0x340a203d,
};

// ── Single-source ABI parameter structs (`packages/quickgroup-fusion/qs_rdna_qwen4_aux_abi.zig`, #519 D1) ──

pub const rdna_qwen4_aux_abi = standalone_msl.rdna_qwen4_aux_abi;
pub const InitHcParams = rdna_qwen4_aux_abi.InitHcParams;
pub const HcNormQ8Params = rdna_qwen4_aux_abi.HcNormQ8Params;
pub const HcPreMixQ8Params = rdna_qwen4_aux_abi.HcPreMixQ8Params;
pub const ScaleSiluQ8Params = rdna_qwen4_aux_abi.ScaleSiluQ8Params;
pub const Conv4SiluParams = rdna_qwen4_aux_abi.Conv4SiluParams;
pub const PleGateParams = rdna_qwen4_aux_abi.PleGateParams;
pub const QsaQkRopeParams = rdna_qwen4_aux_abi.QsaQkRopeParams;
pub const QsaIprepParams = rdna_qwen4_aux_abi.QsaIprepParams;
pub const QsaPoolF16Params = rdna_qwen4_aux_abi.QsaPoolF16Params;
pub const MoeRouterParams = rdna_qwen4_aux_abi.MoeRouterParams;
pub const SwigluQ8Params = rdna_qwen4_aux_abi.SwigluQ8Params;
pub const RowDotParams = rdna_qwen4_aux_abi.RowDotParams;
pub const GemvBf16Params = rdna_qwen4_aux_abi.GemvBf16Params;
pub const RmsNormQ8Params = rdna_qwen4_aux_abi.RmsNormQ8Params;
pub const DfQkNormRopeParams = rdna_qwen4_aux_abi.DfQkNormRopeParams;
pub const CopyStridedParams = rdna_qwen4_aux_abi.CopyStridedParams;

comptime {
    if (@sizeOf(InitHcParams) != 16 or @offsetOf(InitHcParams, "dim") != 4) @compileError("InitHcParams layout");
    if (@sizeOf(HcNormQ8Params) != 16 or @offsetOf(HcNormQ8Params, "write_q8") != 8 or @offsetOf(HcNormQ8Params, "eps") != 12) @compileError("HcNormQ8Params layout");
    if (@sizeOf(HcPreMixQ8Params) != 16 or @offsetOf(HcPreMixQ8Params, "dim") != 4) @compileError("HcPreMixQ8Params layout");
    if (@sizeOf(ScaleSiluQ8Params) != 16 or @offsetOf(ScaleSiluQ8Params, "in_stride_elems") != 4 or @offsetOf(ScaleSiluQ8Params, "n_elems") != 8) @compileError("ScaleSiluQ8Params layout");
    if (@sizeOf(Conv4SiluParams) != 32 or @offsetOf(Conv4SiluParams, "write_checkpoints") != 8 or @offsetOf(Conv4SiluParams, "in_row_stride") != 12 or @offsetOf(Conv4SiluParams, "out_row_stride") != 16) @compileError("Conv4SiluParams layout");
    if (@sizeOf(PleGateParams) != 16 or @offsetOf(PleGateParams, "dim") != 4) @compileError("PleGateParams layout");
    if (@sizeOf(QsaQkRopeParams) != 16 or @offsetOf(QsaQkRopeParams, "pos0") != 4 or @offsetOf(QsaQkRopeParams, "rope_theta") != 8 or @offsetOf(QsaQkRopeParams, "eps") != 12) @compileError("QsaQkRopeParams layout");
    if (@sizeOf(QsaIprepParams) != 16 or @offsetOf(QsaIprepParams, "pos0") != 4 or @offsetOf(QsaIprepParams, "rope_theta") != 8 or @offsetOf(QsaIprepParams, "eps") != 12) @compileError("QsaIprepParams layout");
    if (@sizeOf(QsaPoolF16Params) != 16 or @offsetOf(QsaPoolF16Params, "n_blocks") != 4 or @offsetOf(QsaPoolF16Params, "rope_theta") != 8 or @offsetOf(QsaPoolF16Params, "eps") != 12) @compileError("QsaPoolF16Params layout");
    if (@sizeOf(MoeRouterParams) != 16 or @offsetOf(MoeRouterParams, "B") != 0) @compileError("MoeRouterParams layout");
    if (@sizeOf(SwigluQ8Params) != 16 or @offsetOf(SwigluQ8Params, "write_q8") != 4) @compileError("SwigluQ8Params layout");
    if (@sizeOf(RowDotParams) != 16 or @offsetOf(RowDotParams, "K") != 4 or @offsetOf(RowDotParams, "out_stride_elems") != 8) @compileError("RowDotParams layout");
    if (@sizeOf(GemvBf16Params) != 32 or @offsetOf(GemvBf16Params, "K") != 8 or @offsetOf(GemvBf16Params, "y_stride_elems") != 12 or @offsetOf(GemvBf16Params, "x_stride_elems") != 16) @compileError("GemvBf16Params layout");
    if (@sizeOf(RmsNormQ8Params) != 16 or @offsetOf(RmsNormQ8Params, "write_q8") != 8 or @offsetOf(RmsNormQ8Params, "eps") != 12) @compileError("RmsNormQ8Params layout");
    if (@sizeOf(DfQkNormRopeParams) != 32 or @offsetOf(DfQkNormRopeParams, "mode") != 8 or @offsetOf(DfQkNormRopeParams, "rope_theta") != 12 or @offsetOf(DfQkNormRopeParams, "eps") != 16) @compileError("DfQkNormRopeParams layout");
}

// ── Exact Freestanding IEEE-754 Helpers (bit-identical to `.qk.hpp`) ────────

fn rintRne(x: f32) f32 {
    const r = @round(x);
    if (@abs(x - @trunc(x)) == 0.5) {
        const ti: i32 = @intFromFloat(r);
        if ((ti & 1) != 0) return if (r > 0) r - 1.0 else r + 1.0;
    }
    return r;
}

pub fn auxExpF32(x: f32) f32 {
    if (std.math.isNan(x)) return x;
    if (x <= -88.72283935546875) return 0.0;
    if (x >= 88.72283935546875) return @bitCast(@as(u32, 0x7F80_0000));
    const kf = rintRne(x * 1.4426950408889634);
    const k: i32 = @intFromFloat(kf);
    const r = (x - kf * 0.693145751953125) - kf * 1.428606765330187045e-6;
    var p: f32 = 1.98412698e-4;
    p = p * r + 1.38888889e-3;
    p = p * r + 8.33333333e-3;
    p = p * r + 4.16666667e-2;
    p = p * r + 1.66666667e-1;
    p = p * r + 0.5;
    p = p * r + 1.0;
    p = p * r + 1.0;
    if (k < -126) {
        const s1: f32 = @bitCast(@as(u32, @intCast(k + 191)) << 23);
        const s2: f32 = @bitCast(@as(u32, 63) << 23);
        return (p * s1) * s2;
    }
    if (k > 127) {
        const s1: f32 = @bitCast(@as(u32, @intCast(k + 63)) << 23);
        const s2: f32 = @bitCast(@as(u32, 191) << 23);
        return (p * s1) * s2;
    }
    return p * @as(f32, @bitCast(@as(u32, @intCast(k + 127)) << 23));
}

fn auxTwoSumF32(a: f32, b: f32) struct { s: f32, e: f32 } {
    const s = a + b;
    const v = s - a;
    return .{ .s = s, .e = (a - (s - v)) + (b - v) };
}

/// Bit-identical mirror of `qs_aux_sincos_df_fma_f32` in `qs_fusion_rdna_qwen4_aux.qk.hpp`.
pub fn auxSinCosDfFmaF32(x: f32) struct { s: f32, c: f32 } {
    const inv_hi: f32 = @bitCast(@as(u32, 0x3f22f983));
    const inv_lo: f32 = @bitCast(@as(u32, 0x32dc9c88));
    const c1: f32 = @bitCast(@as(u32, 0x3fc90fdb));
    const c2: f32 = @bitCast(@as(u32, 0xb33bbd2e));
    const c3: f32 = @bitCast(@as(u32, 0xa6f72ced));

    const q_hi = x * inv_hi;
    const k0 = rintRne(q_hi);
    const q_lo = @mulAdd(f32, x, inv_hi, -q_hi);
    const rem = (q_hi - k0) + @mulAdd(f32, x, inv_lo, q_lo);
    const dk = rintRne(rem);
    const kf = k0 + dk;
    const q: i32 = @intFromFloat(kf);

    const p1_hi = kf * c1;
    const p1_lo = @mulAdd(f32, kf, c1, -p1_hi);
    const ts1 = auxTwoSumF32(x, -p1_hi);
    const ts2 = auxTwoSumF32(ts1.s, -p1_lo);
    var e = ts1.e + ts2.e;

    const p2_hi = kf * c2;
    const p2_lo = @mulAdd(f32, kf, c2, -p2_hi);
    const ts3 = auxTwoSumF32(ts2.s, -p2_hi);
    e = e + (ts3.e - p2_lo);

    const ts4 = auxTwoSumF32(ts3.s, -(kf * c3));
    e = e + ts4.e;

    const tsr = auxTwoSumF32(ts4.s, e);
    const r = tsr.s;
    const dr = tsr.e;
    const r2 = r * r;

    var sp: f32 = @bitCast(@as(u32, 0xb2d7322b));
    sp = @mulAdd(f32, sp, r2, @as(f32, @bitCast(@as(u32, 0x3638ef1d))));
    sp = @mulAdd(f32, sp, r2, @as(f32, @bitCast(@as(u32, 0xb9500d01))));
    sp = @mulAdd(f32, sp, r2, @as(f32, @bitCast(@as(u32, 0x3c088889))));
    sp = @mulAdd(f32, sp, r2, @as(f32, @bitCast(@as(u32, 0xbe2aaaab))));
    const s = @mulAdd(f32, r * r2, sp, r);

    var cp: f32 = @bitCast(@as(u32, 0xb493f27e));
    cp = @mulAdd(f32, cp, r2, @as(f32, @bitCast(@as(u32, 0x37d00d01))));
    cp = @mulAdd(f32, cp, r2, @as(f32, @bitCast(@as(u32, 0xbab60b61))));
    cp = @mulAdd(f32, cp, r2, @as(f32, @bitCast(@as(u32, 0x3d2aaaab))));
    cp = @mulAdd(f32, cp, r2, @as(f32, @bitCast(@as(u32, 0xbf000000))));
    const c = @mulAdd(f32, r2, cp, 1.0);

    const s_out = @mulAdd(f32, dr, c, s);
    const c_out = @mulAdd(f32, -dr, s, c);

    return switch (@as(u32, @bitCast(q)) & 3) {
        0 => .{ .s = s_out, .c = c_out },
        1 => .{ .s = c_out, .c = -s_out },
        2 => .{ .s = -s_out, .c = -c_out },
        else => .{ .s = -c_out, .c = s_out },
    };
}

pub fn auxLlamaRopeFreqF32(comptime rope_dim: u32, pair: usize) f32 {
    comptime {
        if (rope_dim != 64) @compileError("unsupported rope_dim for llama.cpp 1e7 frequency table");
    }
    return @bitCast(QSA_LLAMA_ROPE_FREQ_BITS_D64[pair]);
}

pub fn auxLlamaRopeRotateNeoXF32(comptime rope_dim: u32, pos: u32, d: usize, a: f32, b: f32) f32 {
    const half_dim: usize = rope_dim >> 1;
    const pair = if (d < half_dim) d else d - half_dim;
    const angle = @as(f32, @floatFromInt(pos)) * auxLlamaRopeFreqF32(rope_dim, pair);
    const sc = auxSinCosDfFmaF32(angle);
    return if (d < half_dim)
        @mulAdd(f32, a, sc.c, -(b * sc.s))
    else
        @mulAdd(f32, a, sc.s, b * sc.c);
}

pub fn auxMlxRopeFreqF32(comptime rope_dim: u32, pair: usize) f32 {
    comptime {
        if (rope_dim != 128) @compileError("unsupported rope_dim for MLX 1e7 frequency table");
    }
    return @bitCast(DF_MLX_ROPE_FREQ_BITS_D128[pair]);
}

pub fn auxMlxRopeRotateNeoXF32(comptime rope_dim: u32, pos: u32, d: usize, a: f32, b: f32) f32 {
    const half_dim: usize = rope_dim >> 1;
    const pair = if (d < half_dim) d else d - half_dim;
    const angle = @as(f32, @floatFromInt(pos)) * auxMlxRopeFreqF32(rope_dim, pair);
    const sc = auxSinCosDfFmaF32(angle);
    return if (d < half_dim)
        @mulAdd(f32, a, sc.c, -(b * sc.s))
    else
        @mulAdd(f32, a, sc.s, b * sc.c);
}

pub fn auxSigmoidF32(x: f32) f32 {
    if (x >= 0.0) return 1.0 / (1.0 + auxExpF32(-x));
    const e = auxExpF32(x);
    return e / (1.0 + e);
}

pub fn auxSiluF32(x: f32) f32 {
    return x * auxSigmoidF32(x);
}

pub fn auxF32ToBf16Rne(v: f32) u16 {
    const u: u32 = @bitCast(v);
    if ((u & 0x7FFF_FFFF) > 0x7F80_0000) return @intCast((u >> 16) | 0x0040);
    const lsb: u32 = (u >> 16) & 1;
    return @intCast((u +% 0x7FFF +% lsb) >> 16);
}

pub fn auxBf16ToF32(b: u16) f32 {
    return @bitCast(@as(u32, b) << 16);
}

fn auxRoundBf16F32(v: f32) f32 {
    return auxBf16ToF32(auxF32ToBf16Rne(v));
}

pub fn auxF32ToF16Bits(v: f32) u16 {
    const h: f16 = @floatCast(v);
    return @bitCast(h);
}

fn treeSum(buf: []f32) f32 {
    var stride = buf.len >> 1;
    while (stride > 0) : (stride >>= 1) {
        for (0..stride) |i| buf[i] = buf[i] + buf[i + stride];
    }
    return buf[0];
}

fn storeQ8Row(src: []const f32, dst_q8: []u8) void {
    const nb = src.len / 32;
    for (0..nb) |bi| {
        const blk = qf.quantizeQ8_1F32(src[bi * 32 ..][0..32]);
        @memcpy(dst_q8[bi * 40 ..][0..40], std.mem.asBytes(&blk));
    }
}

// ── CPU References for All 15 Kernels ───────────────────────────────────────

pub fn initHcRef(res_hc: []f32, emb: []const f32, p: InitHcParams) Error!void {
    if (p.B == 0 or p.dim == 0) return Error.InvalidShape;
    const n = @as(usize, p.B) * p.dim;
    if (emb.len < n or res_hc.len < 4 * n) return Error.InvalidShape;
    for (0..p.B) |t| {
        for (0..4) |c| {
            @memcpy(res_hc[(t * 4 + c) * p.dim ..][0..p.dim], emb[t * p.dim ..][0..p.dim]);
        }
    }
}

pub fn hcNormQ8Ref(out_f32: []f32, x_in: []const f32, w_in: []const f32, out_q8: ?[]u8, p: HcNormQ8Params) Error!void {
    if (p.B == 0 or p.dim == 0 or (p.dim & 255) != 0) return Error.InvalidShape;
    const total = @as(usize, p.B) * 4 * p.dim;
    if (x_in.len < total or out_f32.len < total or w_in.len < 4 * p.dim) return Error.InvalidShape;
    if (p.write_q8 != 0 and (out_q8 == null or out_q8.?.len < (@as(usize, p.B) * 4 * (p.dim / 32) * 40))) return Error.OutputTooSmall;

    for (0..@as(usize, p.B) * 4) |tgid| {
        const c = tgid & 3;
        const xb = tgid * p.dim;
        const wb = c * p.dim;
        var s_red: [256]f32 = undefined;
        for (0..256) |tid| {
            var sq: f32 = 0.0;
            var col = tid;
            while (col < p.dim) : (col += 256) {
                const v = x_in[xb + col];
                sq = sq + v * v;
            }
            s_red[tid] = sq;
        }
        const inv_rms = 1.0 / @sqrt(treeSum(&s_red) / @as(f32, @floatFromInt(p.dim)) + p.eps);
        for (0..p.dim) |col| {
            out_f32[xb + col] = (x_in[xb + col] * inv_rms) * w_in[wb + col];
        }
        if (p.write_q8 != 0) {
            const q8_base = tgid * (p.dim / 32) * 40;
            storeQ8Row(out_f32[xb .. xb + p.dim], out_q8.?[q8_base .. q8_base + (p.dim / 32) * 40]);
        }
    }
}

pub fn hcPreMixQ8Ref(cur_out: []f32, xn_in: []const f32, gate_in: []const f32, cur_q8: []u8, p: HcPreMixQ8Params) Error!void {
    if (p.B == 0 or p.dim == 0 or (p.dim & 255) != 0) return Error.InvalidShape;
    if (cur_out.len < @as(usize, p.B) * p.dim or xn_in.len < @as(usize, p.B) * 4 * p.dim or gate_in.len < @as(usize, p.B) * 4 * p.dim) return Error.InvalidShape;
    if (cur_q8.len < @as(usize, p.B) * (p.dim / 32) * 40) return Error.OutputTooSmall;
    for (0..p.B) |tok| {
        for (0..p.dim) |col| {
            const sb = tok * 4 * p.dim + col;
            var acc: f32 = 0.0;
            for (0..4) |c| acc = acc + xn_in[sb + c * p.dim] * auxSigmoidF32(gate_in[sb + c * p.dim]);
            cur_out[tok * p.dim + col] = acc * 0.25;
        }
        storeQ8Row(cur_out[tok * p.dim ..][0..p.dim], cur_q8[tok * (p.dim / 32) * 40 ..][0 .. (p.dim / 32) * 40]);
    }
}

pub fn scaleSiluQ8Ref(out_q8: []u8, in_f32: []const f32, p: ScaleSiluQ8Params) Error!void {
    if (p.B == 0 or p.n_elems == 0 or (p.n_elems & 31) != 0 or p.n_elems > 256) return Error.InvalidShape;
    if (in_f32.len < (@as(usize, p.B) - 1) * p.in_stride_elems + p.n_elems) return Error.InvalidShape;
    if (out_q8.len < @as(usize, p.B) * (p.n_elems / 32) * 40) return Error.OutputTooSmall;
    var tmp: [256]f32 = undefined;
    for (0..p.B) |tok| {
        for (0..p.n_elems) |i| tmp[i] = auxSiluF32(in_f32[tok * p.in_stride_elems + i] * 0.25);
        storeQ8Row(tmp[0..p.n_elems], out_q8[tok * (p.n_elems / 32) * 40 ..][0 .. (p.n_elems / 32) * 40]);
    }
}

pub fn conv4SiluRef(qkv_out: []f32, qkv_in: []const f32, state_in: []const f32, w_f32: []const f32, state_out: []f32, p: Conv4SiluParams) Error!void {
    if (p.B == 0 or p.channels == 0) return Error.InvalidShape;
    const C: usize = p.channels;
    const in_stride: usize = if (p.in_row_stride != 0) p.in_row_stride else C;
    const out_stride: usize = if (p.out_row_stride != 0) p.out_row_stride else C;
    if (in_stride < C or out_stride < C) return Error.InvalidShape;
    if (qkv_in.len < (@as(usize, p.B) - 1) * in_stride + C) return Error.InvalidShape;
    if (qkv_out.len < (@as(usize, p.B) - 1) * out_stride + C) return Error.OutputTooSmall;
    if (state_in.len < 3 * C or w_f32.len < 4 * C) return Error.InvalidShape;
    const need_st = if (p.write_checkpoints != 0) @as(usize, p.B) * 3 * C else 3 * C;
    if (state_out.len < need_st) return Error.OutputTooSmall;
    for (0..C) |ch| {
        const w0 = w_f32[ch * 4 + 0];
        const w1 = w_f32[ch * 4 + 1];
        const w2 = w_f32[ch * 4 + 2];
        const w3 = w_f32[ch * 4 + 3];
        var s0 = state_in[0 * C + ch];
        var s1 = state_in[1 * C + ch];
        var s2 = state_in[2 * C + ch];
        for (0..p.B) |t| {
            const x = qkv_in[t * in_stride + ch];
            qkv_out[t * out_stride + ch] = auxSiluF32(((w0 * s0 + w1 * s1) + w2 * s2) + w3 * x);
            s0 = s1;
            s1 = s2;
            s2 = x;
            if (p.write_checkpoints != 0) {
                state_out[(t * 3 + 0) * C + ch] = s0;
                state_out[(t * 3 + 1) * C + ch] = s1;
                state_out[(t * 3 + 2) * C + ch] = s2;
            }
        }
        if (p.write_checkpoints == 0) {
            state_out[0 * C + ch] = s0;
            state_out[1 * C + ch] = s1;
            state_out[2 * C + ch] = s2;
        }
    }
}

pub fn pleGateRef(gated_out: []f32, key_n: []const f32, query_n: []const f32, value_in: []const f32, p: PleGateParams) Error!void {
    if (p.B == 0 or p.dim == 0 or (p.dim & 255) != 0) return Error.InvalidShape;
    if (gated_out.len < @as(usize, p.B) * 4 * p.dim or key_n.len < @as(usize, p.B) * 4 * p.dim or query_n.len < @as(usize, p.B) * 4 * p.dim or value_in.len < @as(usize, p.B) * p.dim) return Error.InvalidShape;
    const inv_sqrt_dim: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(p.dim)));
    for (0..@as(usize, p.B) * 4) |tgid| {
        const tok = tgid >> 2;
        const sb = tgid * p.dim;
        const vb = tok * p.dim;
        var s_red: [256]f32 = undefined;
        for (0..256) |tid| {
            var dot: f32 = 0.0;
            var col = tid;
            while (col < p.dim) : (col += 256) dot = dot + key_n[sb + col] * query_n[sb + col];
            s_red[tid] = dot;
        }
        const s = treeSum(&s_red) * inv_sqrt_dim;
        const abs_s = @abs(s);
        const clamped: f32 = if (abs_s > 1e-6) abs_s else 1e-6;
        const mag = clamped * (1.0 / @sqrt(clamped));
        const signed_mag: f32 = if (s > 0.0) mag else if (s < 0.0) -mag else 0.0;
        const gate = auxSigmoidF32(signed_mag);
        for (0..p.dim) |col| gated_out[sb + col] = value_in[vb + col] * gate;
    }
}

pub fn qsaQkRopeRef(
    q_out: []f32,
    gate_out: []f32,
    q_full: []const f32,
    k_in: []const f32,
    v_in: []const f32,
    k_cache: []f32,
    v_cache: []f32,
    q_norm: []const f32,
    k_norm: []const f32,
    p: QsaQkRopeParams,
) Error!void {
    if (p.B == 0 or q_norm.len < 256 or k_norm.len < 256) return Error.InvalidShape;
    if (p.rope_theta != QSA_ROPE_THETA) return Error.UnsupportedRopeTheta;
    const end_pos = @as(usize, p.pos0) + p.B;
    if (q_out.len < @as(usize, p.B) * 4096 or gate_out.len < @as(usize, p.B) * 4096 or q_full.len < @as(usize, p.B) * 8192) return Error.InvalidShape;
    if (k_in.len < @as(usize, p.B) * 512 or v_in.len < @as(usize, p.B) * 512) return Error.InvalidShape;
    if (k_cache.len < end_pos * 512 or v_cache.len < end_pos * 512) return Error.OutputTooSmall;

    for (0..p.B) |tok| {
        const pos = p.pos0 + @as(u32, @intCast(tok));
        for (0..18) |wg| {
            var s_red: [256]f32 = undefined;
            var normed: [256]f32 = undefined;
            for (0..256) |d| {
                const x = if (wg < 16) blk: {
                    const qfb = tok * 8192 + wg * 512;
                    gate_out[tok * 4096 + wg * 256 + d] = q_full[qfb + 256 + d];
                    break :blk q_full[qfb + d];
                } else blk: {
                    const kvh = wg - 16;
                    v_cache[(pos * 2 + kvh) * 256 + d] = v_in[tok * 512 + kvh * 256 + d];
                    break :blk k_in[tok * 512 + kvh * 256 + d];
                };
                s_red[d] = x * x;
                normed[d] = x;
            }
            const inv_rms = 1.0 / @sqrt(treeSum(&s_red) * (1.0 / 256.0) + p.eps);
            const nw = if (wg < 16) q_norm else k_norm;
            for (0..256) |d| normed[d] = (normed[d] * inv_rms) * nw[d];

            const dst = if (wg < 16)
                q_out[tok * 4096 + wg * 256 ..][0..256]
            else
                k_cache[(pos * 2 + (wg - 16)) * 256 ..][0..256];
            for (0..256) |d| {
                if (d < 64) {
                    const pair = if (d < 32) d else d - 32;
                    dst[d] = auxLlamaRopeRotateNeoXF32(64, pos, d, normed[pair], normed[pair + 32]);
                } else {
                    dst[d] = normed[d];
                }
            }
        }
    }
}

pub fn qsaIprepRef(
    iqk_in: []const f32,
    iq_out: []f32,
    ik_cache: []f32,
    q_norm: []const f32,
    p: QsaIprepParams,
) Error!void {
    if (p.B == 0 or q_norm.len < 128) return Error.InvalidShape;
    if (p.rope_theta != QSA_ROPE_THETA) return Error.UnsupportedRopeTheta;
    const end_pos = @as(usize, p.pos0) + p.B;
    if (iqk_in.len < @as(usize, p.B) * 640 or iq_out.len < @as(usize, p.B) * 512 or ik_cache.len < end_pos * 128) return Error.InvalidShape;
    for (0..p.B) |tok| {
        const pos = p.pos0 + @as(u32, @intCast(tok));
        for (0..4) |h| {
            var s_red: [128]f32 = undefined;
            var normed: [128]f32 = undefined;
            for (0..128) |d| {
                const x = iqk_in[(tok * 5 + h) * 128 + d];
                s_red[d] = x * x;
                normed[d] = x;
            }
            const inv_rms = 1.0 / @sqrt(treeSum(&s_red) * (1.0 / 128.0) + p.eps);
            for (0..128) |d| normed[d] = (normed[d] * inv_rms) * q_norm[d];
            const dst = iq_out[(tok * 4 + h) * 128 ..][0..128];
            for (0..128) |d| {
                if (d < 64) {
                    const pair = if (d < 32) d else d - 32;
                    dst[d] = auxLlamaRopeRotateNeoXF32(64, pos, d, normed[pair], normed[pair + 32]);
                } else {
                    dst[d] = normed[d];
                }
            }
        }
        // Head 4 is the raw (pre-norm, pre-RoPE) indexer key; norm and RoPE run once
        // per 4-token block inside `qsaPoolF16Ref` after averaging.
        @memcpy(ik_cache[pos * 128 ..][0..128], iqk_in[(tok * 5 + 4) * 128 ..][0..128]);
    }
}

pub fn qsaPoolF16Ref(ip_f16: []u16, ik_cache: []const f32, k_norm: []const f32, p: QsaPoolF16Params) Error!void {
    if (k_norm.len < 128) return Error.InvalidShape;
    if (p.rope_theta != QSA_ROPE_THETA) return Error.UnsupportedRopeTheta;
    const end_blk = @as(usize, p.first_block) + p.n_blocks;
    if (ip_f16.len < end_blk * 128 or ik_cache.len < end_blk * 4 * 128) return Error.InvalidShape;
    for (0..p.n_blocks) |bi| {
        const blk = @as(usize, p.first_block) + bi;
        const t0 = blk * 4;
        var s_red: [128]f32 = undefined;
        var mean: [128]f32 = undefined;
        for (0..128) |d| {
            const sum = (ik_cache[(t0 + 0) * 128 + d] + ik_cache[(t0 + 1) * 128 + d]) +
                (ik_cache[(t0 + 2) * 128 + d] + ik_cache[(t0 + 3) * 128 + d]);
            const m = sum * 0.25;
            mean[d] = m;
            s_red[d] = m * m;
        }
        const inv_rms = 1.0 / @sqrt(treeSum(&s_red) * (1.0 / 128.0) + p.eps);
        var normed: [128]f32 = undefined;
        for (0..128) |d| normed[d] = (mean[d] * inv_rms) * k_norm[d];
        for (0..128) |d| {
            const out_v: f32 = if (d < 64) blk_rope: {
                const pair = if (d < 32) d else d - 32;
                break :blk_rope auxLlamaRopeRotateNeoXF32(64, @intCast(t0), d, normed[pair], normed[pair + 32]);
            } else normed[d];
            ip_f16[blk * 128 + d] = auxF32ToF16Bits(out_v);
        }
    }
}

pub fn moeRouterRef(topk_ids: []u32, topk_w: []f32, logits: []const f32, p: MoeRouterParams) Error!void {
    if (p.B == 0 or topk_ids.len < @as(usize, p.B) * 8 or topk_w.len < @as(usize, p.B) * 8 or logits.len < @as(usize, p.B) * 256) return Error.InvalidShape;
    for (0..p.B) |tok| {
        const row = logits[tok * 256 ..][0..256];
        var max_v = row[0];
        for (row[1..]) |v| if (v > max_v) {
            max_v = v;
        };
        var prob: [256]f32 = undefined;
        var sum_buf: [256]f32 = undefined;
        for (0..256) |i| {
            const e = auxExpF32(row[i] - max_v);
            prob[i] = e;
            sum_buf[i] = e;
        }
        const inv_sum = 1.0 / treeSum(&sum_buf);
        for (&prob) |*v| v.* = v.* * inv_sum;

        var w_sum: f32 = 0.0;
        for (0..8) |k| {
            var best_i: usize = 0;
            var best_v: f32 = prob[0];
            for (1..256) |i| {
                if (prob[i] > best_v) {
                    best_v = prob[i];
                    best_i = i;
                }
            }
            topk_ids[tok * 8 + k] = @intCast(best_i);
            topk_w[tok * 8 + k] = best_v;
            w_sum = w_sum + best_v;
            prob[best_i] = -1.0;
        }
        if (w_sum > 0.0) {
            const inv_w = 1.0 / w_sum;
            for (0..8) |k| topk_w[tok * 8 + k] = topk_w[tok * 8 + k] * inv_w;
        }
    }
}

pub fn swigluQ8Ref(out_f32: ?[]f32, gate_in: []const f32, up_in: []const f32, out_q8: ?[]u8, p: SwigluQ8Params) Error!void {
    if (p.n_elems == 0 or gate_in.len < p.n_elems or up_in.len < p.n_elems) return Error.InvalidShape;
    if (p.write_q8 == 0) {
        if (out_f32 == null or out_f32.?.len < p.n_elems) return Error.OutputTooSmall;
        for (0..p.n_elems) |i| out_f32.?[i] = auxSiluF32(gate_in[i]) * up_in[i];
    } else {
        const nb = (p.n_elems + 31) / 32;
        if (out_q8 == null or out_q8.?.len < nb * 40) return Error.OutputTooSmall;
        var blk_v: [32]f32 = undefined;
        for (0..nb) |bi| {
            for (0..32) |l| {
                const idx = bi * 32 + l;
                blk_v[l] = if (idx < p.n_elems) auxSiluF32(gate_in[idx]) * up_in[idx] else 0.0;
            }
            const q = qf.quantizeQ8_1F32(&blk_v);
            @memcpy(out_q8.?[bi * 40 ..][0..40], std.mem.asBytes(&q));
        }
    }
}

pub fn rowDotRef(out_scalar: []f32, x_in: []const f32, w_in: []const f32, p: RowDotParams) Error!void {
    if (p.B == 0 or p.K == 0 or x_in.len < @as(usize, p.B) * p.K or w_in.len < p.K) return Error.InvalidShape;
    if (out_scalar.len < (@as(usize, p.B) - 1) * p.out_stride_elems + 1) return Error.OutputTooSmall;
    for (0..p.B) |tok| {
        var s_red: [256]f32 = undefined;
        for (0..256) |tid| {
            var acc: f32 = 0.0;
            var k = tid;
            while (k < p.K) : (k += 256) acc = acc + x_in[tok * p.K + k] * w_in[k];
            s_red[tid] = acc;
        }
        out_scalar[tok * p.out_stride_elems] = treeSum(&s_red);
    }
}

pub fn gemvBf16Ref(y_out: []f32, w_bf16: []const u16, x_in: []const f32, p: GemvBf16Params) Error!void {
    if (p.B == 0 or p.B > 8 or p.M == 0 or p.K == 0) return Error.InvalidShape;
    if (w_bf16.len < @as(usize, p.M) * p.K) return Error.InvalidShape;
    if (x_in.len < (@as(usize, p.B) - 1) * p.x_stride_elems + p.K) return Error.InvalidShape;
    if (y_out.len < (@as(usize, p.B) - 1) * p.y_stride_elems + p.M) return Error.OutputTooSmall;
    for (0..p.M) |row| {
        for (0..p.B) |b| {
            var s_acc: [32]f32 = undefined;
            for (0..32) |lane| {
                var acc: f32 = 0.0;
                var k = lane;
                while (k < p.K) : (k += 32) {
                    const wf: f32 = @bitCast(@as(u32, w_bf16[row * p.K + k]) << 16);
                    acc = acc + wf * x_in[b * p.x_stride_elems + k];
                }
                s_acc[lane] = acc;
            }
            y_out[b * p.y_stride_elems + row] = treeSum(&s_acc);
        }
    }
}

pub fn gemvF32Ref(y_out: []f32, w_f32: []const f32, x_in: []const f32, p: GemvBf16Params) Error!void {
    if (p.B == 0 or p.M == 0 or p.K == 0) return Error.InvalidShape;
    if (w_f32.len < @as(usize, p.M) * p.K) return Error.InvalidShape;
    if (x_in.len < (@as(usize, p.B) - 1) * p.x_stride_elems + p.K) return Error.InvalidShape;
    if (y_out.len < (@as(usize, p.B) - 1) * p.y_stride_elems + p.M) return Error.OutputTooSmall;
    for (0..p.M) |row| {
        for (0..p.B) |b| {
            var s_acc: [32]f32 = undefined;
            for (0..32) |lane| {
                var acc: f32 = 0.0;
                var k = lane;
                while (k < p.K) : (k += 32) {
                    acc = acc + w_f32[row * p.K + k] * x_in[b * p.x_stride_elems + k];
                }
                s_acc[lane] = acc;
            }
            y_out[b * p.y_stride_elems + row] = treeSum(&s_acc);
        }
    }
}

pub fn rmsNormQ8Ref(out_f32: []f32, x_in: []const f32, w_in: []const f32, out_q8: ?[]u8, p: RmsNormQ8Params) Error!void {
    if (p.B == 0 or p.dim == 0 or (p.dim & 255) != 0) return Error.InvalidShape;
    if (x_in.len < @as(usize, p.B) * p.dim or out_f32.len < @as(usize, p.B) * p.dim or w_in.len < p.dim) return Error.InvalidShape;
    if (p.write_q8 != 0 and (out_q8 == null or out_q8.?.len < @as(usize, p.B) * (p.dim / 32) * 40)) return Error.OutputTooSmall;
    for (0..p.B) |tok| {
        const xb = tok * p.dim;
        var s_red: [256]f32 = undefined;
        for (0..256) |tid| {
            var sq: f32 = 0.0;
            var col = tid;
            while (col < p.dim) : (col += 256) {
                const v = x_in[xb + col];
                sq = sq + v * v;
            }
            s_red[tid] = sq;
        }
        const inv_rms = 1.0 / @sqrt(treeSum(&s_red) / @as(f32, @floatFromInt(p.dim)) + p.eps);
        for (0..p.dim) |col| out_f32[xb + col] = (x_in[xb + col] * inv_rms) * w_in[col];
        if (p.write_q8 != 0) storeQ8Row(out_f32[xb .. xb + p.dim], out_q8.?[tok * (p.dim / 32) * 40 ..][0 .. (p.dim / 32) * 40]);
    }
}

pub fn dfQkNormRopeRef(
    q_io: []f32,
    k_io: []f32,
    v_in: []const f32,
    k_ring: []f32,
    v_ring: []f32,
    q_norm: []const f32,
    k_norm: []const f32,
    p: DfQkNormRopeParams,
) Error!void {
    if (p.B == 0 or q_norm.len < 128 or k_norm.len < 128) return Error.InvalidShape;
    if (p.rope_theta != QSA_ROPE_THETA) return Error.UnsupportedRopeTheta;
    const n_h: usize = if (p.mode == 0) 18 else 2;
    for (0..p.B) |tok| {
        const pos = p.pos0 + @as(u32, @intCast(tok));
        for (0..n_h) |h| {
            const is_q = (p.mode == 0 and h < 16);
            const kvh = if (is_q) 0 else if (p.mode == 0) h - 16 else h;
            var raw: [128]f32 = undefined;
            var normed: [128]f32 = undefined;
            for (0..128) |d| {
                const x = if (is_q) q_io[(tok * 16 + h) * 128 + d] else k_io[(tok * 2 + kvh) * 128 + d];
                if (!is_q and p.mode != 0) {
                    const slot = pos & 2047;
                    v_ring[(slot * 2 + kvh) * 128 + d] = v_in[(tok * 2 + kvh) * 128 + d];
                }
                raw[d] = x;
            }
            var s32: [32]f32 = undefined;
            for (0..32) |lane| {
                const base = lane * 4;
                var acc: f32 = 0.0;
                acc = @mulAdd(f32, raw[base + 0], raw[base + 0], acc);
                acc = @mulAdd(f32, raw[base + 1], raw[base + 1], acc);
                acc = @mulAdd(f32, raw[base + 2], raw[base + 2], acc);
                acc = @mulAdd(f32, raw[base + 3], raw[base + 3], acc);
                s32[lane] = acc;
            }
            var s16: [16]f32 = undefined;
            for (0..16) |i| s16[i] = s32[2 * i] + s32[2 * i + 1];
            var s8: [8]f32 = undefined;
            for (0..8) |i| s8[i] = s16[2 * i] + s16[2 * i + 1];
            var s4: [4]f32 = undefined;
            for (0..4) |i| s4[i] = s8[2 * i] + s8[2 * i + 1];
            const sum_sq = (s4[0] + s4[1]) + (s4[2] + s4[3]);
            const inv_rms = 1.0 / @sqrt(sum_sq * (1.0 / 128.0) + p.eps);
            const nw = if (is_q) q_norm else k_norm;
            for (0..128) |d| {
                const x_scaled_bf = auxRoundBf16F32(raw[d] * inv_rms);
                const w_bf = auxRoundBf16F32(nw[d]);
                normed[d] = auxRoundBf16F32(w_bf * x_scaled_bf);
            }

            for (0..128) |d| {
                const pair = if (d < 64) d else d - 64;
                const a = normed[pair];
                const b = normed[pair + 64];
                const out_v = auxRoundBf16F32(auxMlxRopeRotateNeoXF32(128, pos, d, a, b));
                if (is_q) {
                    q_io[(tok * 16 + h) * 128 + d] = out_v;
                } else if (p.mode == 0) {
                    k_io[(tok * 2 + kvh) * 128 + d] = out_v;
                } else {
                    const slot = pos & 2047;
                    k_ring[(slot * 2 + kvh) * 128 + d] = out_v;
                }
            }
        }
    }
}

pub fn copyStridedF32Ref(
    dst: []f32,
    src: []const f32,
    p: CopyStridedParams,
) Error!void {
    if (p.B == 0 or p.cols == 0) return;
    if (p.src_stride < p.cols or p.dst_stride < p.cols) return Error.InvalidShape;
    const src_need = @as(usize, p.B - 1) * @as(usize, p.src_stride) + @as(usize, p.cols);
    const dst_need = @as(usize, p.B - 1) * @as(usize, p.dst_stride) + @as(usize, p.cols);
    if (src.len < src_need or dst.len < dst_need) return Error.OutputTooSmall;
    for (0..p.B) |r| {
        const s0 = r * @as(usize, p.src_stride);
        const d0 = r * @as(usize, p.dst_stride);
        @memcpy(dst[d0..][0..p.cols], src[s0..][0..p.cols]);
    }
}

// ── Unit Tests ──────────────────────────────────────────────────────────────

test "rdna_qwen4_aux: portable source embeds cleanly, matches manifest, and exports all 17 entries" {
    const a = std.testing.allocator;
    const extra_hdrs = [_]common_header.InlineHeader{.{
        .marker = rdna_qwen4_aux_abi.HEADER_MARKER,
        .path = rdna_qwen4_aux_abi.HEADER_PATH,
        .source = rdna_qwen4_aux_abi.PORTABLE_HEADER,
    }};
    const m = try common_header.assemblePortableMslWithHeaders(a, common_header.QS_KERNEL_HEADER, standalone_msl.RDNA_QWEN4_AUX_SOURCE, &extra_hdrs);
    defer a.free(m);
    try std.testing.expectEqualStrings(m, standalone_msl.RDNA_QWEN4_AUX_MSL);
    try std.testing.expectEqualStrings(rdna_qwen4_aux_abi.PORTABLE_HEADER, standalone_msl.RDNA_QWEN4_AUX_ABI_HEADER_DISK);
    try std.testing.expect(std.mem.indexOf(u8, standalone_msl.RDNA_QWEN4_AUX_MSL, rdna_qwen4_aux_abi.PORTABLE_HEADER) != null);
    try std.testing.expect(std.mem.indexOf(u8, standalone_msl.RDNA_QWEN4_AUX_SOURCE, "metal::") == null);
    try std.testing.expect(std.mem.indexOf(u8, standalone_msl.RDNA_QWEN4_AUX_SOURCE, "define QS_FP_CONTRACT_ON") == null);
    try std.testing.expectEqual(@as(usize, 17), standalone_msl.RDNA_QWEN4_AUX_ENTRIES.len);
    for (standalone_msl.RDNA_QWEN4_AUX_ENTRIES) |entry| {
        try std.testing.expect(std.mem.indexOf(u8, standalone_msl.RDNA_QWEN4_AUX_SOURCE, entry) != null);
        try std.testing.expect(std.mem.indexOf(u8, standalone_msl.RDNA_QWEN4_AUX_MSL, entry) != null);
    }
    try std.testing.expectEqual(
        common_header.backends_tsv.UnitMathMode.precise,
        try common_header.backends_tsv.lookupMathMode(standalone_msl.BACKENDS_MANIFEST, "kernels/qs_fusion_rdna_qwen4_aux.qk.hpp"),
    );
}

test "rdna_qwen4_aux: freestanding exp matches f64 std math within 2e-6" {
    const exp_xs = [_]f32{ -10.0, -1.5, -0.1, 0.0, 0.5, 3.25, 10.0 };
    for (exp_xs) |x| {
        const got = auxExpF32(x);
        const want = @exp(@as(f64, x));
        try std.testing.expect(@abs(@as(f64, got) - want) / @max(want, 1.0) < 2e-6);
    }
}

test "rdna_qwen4_aux: end-to-end CPU references for HC, conv4, PLE gate, QSA prep/pool, router, SwiGLU, GEMV BF16, and DFlash2 RoPE" {
    const a = std.testing.allocator;
    var prng = std.Random.DefaultPrng.init(0x5153_4155_585f_5245);
    const rng = prng.random();

    // 1. initHc -> hcNormQ8 -> hcPreMixQ8 -> scaleSiluQ8
    const B: usize = 2;
    const D: usize = 256;
    const emb = try a.alloc(f32, B * D);
    defer a.free(emb);
    const res_hc = try a.alloc(f32, B * 4 * D);
    defer a.free(res_hc);
    const xn = try a.alloc(f32, B * 4 * D);
    defer a.free(xn);
    const xn_q8 = try a.alloc(u8, B * 4 * (D / 32) * 40);
    defer a.free(xn_q8);
    const w_hc = try a.alloc(f32, 4 * D);
    defer a.free(w_hc);
    const gate = try a.alloc(f32, B * 4 * D);
    defer a.free(gate);
    const cur = try a.alloc(f32, B * D);
    defer a.free(cur);
    const cur_q8 = try a.alloc(u8, B * (D / 32) * 40);
    defer a.free(cur_q8);

    for (emb) |*v| v.* = (rng.float(f32) - 0.5) * 2.0;
    for (w_hc) |*v| v.* = 0.5 + rng.float(f32);
    for (gate) |*v| v.* = (rng.float(f32) - 0.5) * 3.0;

    try initHcRef(res_hc, emb, .{ .B = B, .dim = D });
    try std.testing.expectEqualSlices(f32, emb[0..D], res_hc[3 * D .. 4 * D]);
    try hcNormQ8Ref(xn, res_hc, w_hc, xn_q8, .{ .B = B, .dim = D, .write_q8 = 1, .eps = 1e-6 });
    try hcPreMixQ8Ref(cur, xn, gate, cur_q8, .{ .B = B, .dim = D });
    const lo_q8 = try a.alloc(u8, B * (D / 32) * 40);
    defer a.free(lo_q8);
    try scaleSiluQ8Ref(lo_q8, cur, .{ .B = B, .in_stride_elems = D, .n_elems = D });

    // 2. conv4Silu B=4 checkpoints vs 4 x B=1 sequential (bit-exact!)
    const C: usize = 32;
    const qin = try a.alloc(f32, 4 * C);
    defer a.free(qin);
    const qout_b4 = try a.alloc(f32, 4 * C);
    defer a.free(qout_b4);
    const qout_seq = try a.alloc(f32, 4 * C);
    defer a.free(qout_seq);
    const st0 = try a.alloc(f32, 3 * C);
    defer a.free(st0);
    const cw = try a.alloc(f32, 4 * C);
    defer a.free(cw);
    const ckpts = try a.alloc(f32, 4 * 3 * C);
    defer a.free(ckpts);
    for (qin) |*v| v.* = (rng.float(f32) - 0.5) * 2.0;
    for (st0) |*v| v.* = (rng.float(f32) - 0.5) * 2.0;
    for (cw) |*v| v.* = (rng.float(f32) - 0.5) * 1.5;

    try conv4SiluRef(qout_b4, qin, st0, cw, ckpts, .{ .B = 4, .channels = C, .write_checkpoints = 1 });
    const st_cur = try a.dupe(f32, st0);
    defer a.free(st_cur);
    const st_nxt = try a.alloc(f32, 3 * C);
    defer a.free(st_nxt);
    for (0..4) |t| {
        try conv4SiluRef(qout_seq[t * C ..][0..C], qin[t * C ..][0..C], st_cur, cw, st_nxt, .{ .B = 1, .channels = C, .write_checkpoints = 0 });
        try std.testing.expectEqualSlices(f32, st_nxt, ckpts[t * 3 * C ..][0 .. 3 * C]);
        @memcpy(st_cur, st_nxt);
    }
    try std.testing.expectEqualSlices(f32, qout_seq, qout_b4);

    // 3. moeRouter: top-8 weights sum to 1.0 and are strictly sorted descending
    var logits: [256]f32 = undefined;
    for (&logits, 0..) |*v, i| v.* = (rng.float(f32) - 0.5) * 6.0 + @as(f32, @floatFromInt(i & 7)) * 0.1;
    var tids: [8]u32 = undefined;
    var tw: [8]f32 = undefined;
    try moeRouterRef(&tids, &tw, &logits, .{ .B = 1 });
    var sum_w: f32 = 0.0;
    for (0..8) |k| {
        sum_w += tw[k];
        if (k > 0) try std.testing.expect(tw[k - 1] >= tw[k]);
    }
    try std.testing.expect(@abs(sum_w - 1.0) < 1e-5);

    // 4. gemvBf16 B=4 matches direct f64 dot product
    var w_bf: [16 * 64]u16 = undefined;
    var x_bf: [4 * 64]f32 = undefined;
    var y_bf: [4 * 16]f32 = undefined;
    for (&w_bf) |*w| {
        const f: f32 = (rng.float(f32) - 0.5) * 2.0;
        const bits: u32 = @bitCast(f);
        w.* = @intCast(bits >> 16);
    }
    for (&x_bf) |*v| v.* = (rng.float(f32) - 0.5) * 2.0;
    try gemvBf16Ref(&y_bf, &w_bf, &x_bf, .{ .B = 4, .M = 16, .K = 64, .y_stride_elems = 16, .x_stride_elems = 64 });
    for (0..4) |b| {
        for (0..16) |r| {
            var acc: f64 = 0.0;
            for (0..64) |k| {
                const wf: f32 = @bitCast(@as(u32, w_bf[r * 64 + k]) << 16);
                acc += @as(f64, wf) * @as(f64, x_bf[b * 64 + k]);
            }
            try std.testing.expect(@abs(@as(f64, y_bf[b * 16 + r]) - acc) < 1e-4);
        }
    }

    // 5. pleGate, qsaIprep, qsaPoolF16, swigluQ8, rowDot, rmsNormQ8, dfQkNormRope smoke
    const pg_out = try a.alloc(f32, B * 4 * D);
    defer a.free(pg_out);
    try pleGateRef(pg_out, xn, gate, emb, .{ .B = B, .dim = D });

    const iqk = try a.alloc(f32, 4 * 640);
    defer a.free(iqk);
    const iq_o = try a.alloc(f32, 4 * 512);
    defer a.free(iq_o);
    const ik_c = try a.alloc(f32, 4 * 128);
    defer a.free(ik_c);
    var norm128: [128]f32 = @splat(1.0);
    for (iqk) |*v| v.* = (rng.float(f32) - 0.5) * 2.0;
    try qsaIprepRef(iqk, iq_o, ik_c, &norm128, .{ .B = 4, .pos0 = 0, .rope_theta = 1e7, .eps = 1e-6 });
    var ip_blk: [128]u16 = undefined;
    try qsaPoolF16Ref(&ip_blk, ik_c, &norm128, .{ .first_block = 0, .n_blocks = 1, .rope_theta = 1e7, .eps = 1e-6 });

    const sw_q8 = try a.alloc(u8, (D / 32) * 40);
    defer a.free(sw_q8);
    try swigluQ8Ref(null, emb[0..D], cur[0..D], sw_q8, .{ .n_elems = D, .write_q8 = 1 });

    var rd_out: [B]f32 = undefined;
    try rowDotRef(&rd_out, emb, cur[0..D], .{ .B = B, .K = D, .out_stride_elems = 1 });

    const rn_out = try a.alloc(f32, B * D);
    defer a.free(rn_out);
    try rmsNormQ8Ref(rn_out, emb, w_hc[0..D], lo_q8, .{ .B = B, .dim = D, .write_q8 = 1, .eps = 1e-6 });

    const df_q = try a.alloc(f32, 16 * 128);
    defer a.free(df_q);
    const df_k = try a.alloc(f32, 2 * 128);
    defer a.free(df_k);
    const df_v = try a.alloc(f32, 2 * 128);
    defer a.free(df_v);
    const df_kr = try a.alloc(f32, 2048 * 2 * 128);
    defer a.free(df_kr);
    const df_vr = try a.alloc(f32, 2048 * 2 * 128);
    defer a.free(df_vr);
    @memset(df_q, 0.5);
    @memset(df_k, 0.25);
    @memset(df_v, 0.75);
    try dfQkNormRopeRef(df_q, df_k, df_v, df_kr, df_vr, &norm128, &norm128, .{ .B = 1, .pos0 = 5, .mode = 1, .rope_theta = 1e7, .eps = 1e-6 });
    try std.testing.expectEqual(@as(f32, 0.75), df_vr[5 * 2 * 128]);

    // 6. A3 regression: dfQkNormRopeRef mode=0 must not underflow usize for h < 16 and updates Q & K in place.
    @memset(df_q, 0.5);
    @memset(df_k, 0.25);
    try dfQkNormRopeRef(df_q, df_k, df_v, df_kr, df_vr, &norm128, &norm128, .{ .B = 1, .pos0 = 7, .mode = 0, .rope_theta = 1e7, .eps = 1e-6 });
    try std.testing.expect(std.math.isFinite(df_q[0]) and std.math.isFinite(df_k[0]));

    // 7. A2 regression: conv4SiluRef with strided QKVZ input (in_row_stride > channels) matches packed channels.
    const SC: usize = 320;
    const S_IN: usize = 384;
    const s_in = try a.alloc(f32, 3 * S_IN);
    defer a.free(s_in);
    const s_packed = try a.alloc(f32, 3 * SC);
    defer a.free(s_packed);
    for (0..3) |t| {
        for (0..S_IN) |c_i| {
            const v = (rng.float(f32) - 0.5) * 2.0;
            s_in[t * S_IN + c_i] = v;
            if (c_i < SC) s_packed[t * SC + c_i] = v;
        }
    }
    const s_st0 = try a.alloc(f32, 3 * SC);
    defer a.free(s_st0);
    const s_cw = try a.alloc(f32, 4 * SC);
    defer a.free(s_cw);
    for (s_st0) |*v| v.* = (rng.float(f32) - 0.5);
    for (s_cw) |*v| v.* = (rng.float(f32) - 0.5);
    const s_out_a = try a.alloc(f32, 3 * SC);
    defer a.free(s_out_a);
    const s_out_b = try a.alloc(f32, 3 * SC);
    defer a.free(s_out_b);
    const s_st_a = try a.alloc(f32, 3 * SC);
    defer a.free(s_st_a);
    const s_st_b = try a.alloc(f32, 3 * SC);
    defer a.free(s_st_b);
    try conv4SiluRef(s_out_a, s_in, s_st0, s_cw, s_st_a, .{ .B = 3, .channels = SC, .write_checkpoints = 0, .in_row_stride = S_IN, .out_row_stride = SC });
    try conv4SiluRef(s_out_b, s_packed, s_st0, s_cw, s_st_b, .{ .B = 3, .channels = SC, .write_checkpoints = 0 });
    try std.testing.expectEqualSlices(f32, s_out_b, s_out_a);
    try std.testing.expectEqualSlices(f32, s_st_b, s_st_a);

    // 8. A5 & scale_silu non-256-multiple shapes (n_elems = 300 for swiglu Q8, n_elems = 96 for scale_silu).
    const sw_g = try a.alloc(f32, 300);
    defer a.free(sw_g);
    const sw_u = try a.alloc(f32, 300);
    defer a.free(sw_u);
    for (sw_g) |*v| v.* = (rng.float(f32) - 0.5) * 2.0;
    for (sw_u) |*v| v.* = (rng.float(f32) - 0.5) * 2.0;
    const sw_q8_300 = try a.alloc(u8, 10 * 40);
    defer a.free(sw_q8_300);
    try swigluQ8Ref(null, sw_g, sw_u, sw_q8_300, .{ .n_elems = 300, .write_q8 = 1 });

    const ss_q8_96 = try a.alloc(u8, B * 3 * 40);
    defer a.free(ss_q8_96);
    try scaleSiluQ8Ref(ss_q8_96, cur, .{ .B = B, .in_stride_elems = D, .n_elems = 96 });

    // 9. gemvF32Ref multi-chunk (B = 11 > 8) with strided X and Y.
    const w_f32 = try a.alloc(f32, 16 * 64);
    defer a.free(w_f32);
    const x_f32 = try a.alloc(f32, 11 * 72);
    defer a.free(x_f32);
    const y_f32 = try a.alloc(f32, 11 * 20);
    defer a.free(y_f32);
    for (w_f32) |*v| v.* = (rng.float(f32) - 0.5) * 2.0;
    for (x_f32) |*v| v.* = (rng.float(f32) - 0.5) * 2.0;
    @memset(y_f32, 0.0);
    try gemvF32Ref(y_f32, w_f32, x_f32, .{ .B = 11, .M = 16, .K = 64, .x_stride_elems = 72, .y_stride_elems = 20 });
    for (0..11) |b| {
        for (0..16) |r| {
            var acc: f64 = 0.0;
            for (0..64) |k| acc += @as(f64, w_f32[r * 64 + k]) * @as(f64, x_f32[b * 72 + k]);
            try std.testing.expect(@abs(@as(f64, y_f32[b * 20 + r]) - acc) < 1e-4);
        }
    }

    // 10. copyStridedF32Ref (DFlash-2 tap scatter: [3, 64] -> [3, 320] at tap_col=2).
    const tap_src = try a.alloc(f32, 3 * 64);
    defer a.free(tap_src);
    const tap_dst = try a.alloc(f32, 3 * 320);
    defer a.free(tap_dst);
    for (tap_src, 0..) |*v, idx| v.* = @as(f32, @floatFromInt(idx)) * 0.25 - 10.0;
    @memset(tap_dst, -999.0);
    try copyStridedF32Ref(tap_dst[2 * 64 ..], tap_src, .{ .B = 3, .cols = 64, .src_stride = 64, .dst_stride = 320 });
    for (0..3) |r| {
        for (0..64) |c| {
            try std.testing.expectEqual(tap_src[r * 64 + c], tap_dst[r * 320 + 2 * 64 + c]);
        }
        try std.testing.expectEqual(@as(f32, -999.0), tap_dst[r * 320]);
    }
}

fn hfQsaPoolBlockF64(raw_keys: []const f32, blk: usize, k_norm: []const f32, rope_theta: f64, eps: f64) [128]f64 {
    // Exact f64 transcription of HF transformers f49b28ca modeling_qwen4_exp.py:989-992
    // and llama.cpp@3a4d30417d94 src/models/qwen4exp.cpp:856-866:
    //   1. mean of 4 raw keys in block `blk` (positions 4*blk .. 4*blk+3)
    //   2. RMSNorm once with `k_norm` and `eps`
    //   3. partial NeoX RoPE(64) once at block's first member position `4*blk`
    var mean: [128]f64 = undefined;
    var sq_sum: f64 = 0.0;
    const t0 = blk * 4;
    for (0..128) |d| {
        const m = (@as(f64, raw_keys[(t0 + 0) * 128 + d]) +
            @as(f64, raw_keys[(t0 + 1) * 128 + d]) +
            @as(f64, raw_keys[(t0 + 2) * 128 + d]) +
            @as(f64, raw_keys[(t0 + 3) * 128 + d])) * 0.25;
        mean[d] = m;
        sq_sum += m * m;
    }
    const inv_rms = 1.0 / @sqrt(sq_sum / 128.0 + eps);
    var normed: [128]f64 = undefined;
    for (0..128) |d| normed[d] = mean[d] * inv_rms * @as(f64, k_norm[d]);
    var out: [128]f64 = normed;
    const log_theta = @log(rope_theta);
    const pos_f: f64 = @floatFromInt(t0);
    for (0..32) |pair| {
        const freq = @exp(-(@as(f64, @floatFromInt(pair)) * (2.0 / 64.0)) * log_theta);
        const angle = pos_f * freq;
        const sv = @sin(angle);
        const cv = @cos(angle);
        const a = normed[pair];
        const b = normed[pair + 32];
        out[pair] = a * cv - b * sv;
        out[pair + 32] = a * sv + b * cv;
    }
    return out;
}

fn hfQsaQueryF64(raw_q_4h: []const f32, pos: usize, q_norm: []const f32, rope_theta: f64, eps: f64) [4][128]f64 {
    // HF modeling_qwen4_exp.py:975-976: per-token RMSNorm + partial NeoX RoPE(64) at `pos`.
    var out: [4][128]f64 = undefined;
    const log_theta = @log(rope_theta);
    const pos_f: f64 = @floatFromInt(pos);
    for (0..4) |h| {
        var sq_sum: f64 = 0.0;
        for (0..128) |d| {
            const x = @as(f64, raw_q_4h[h * 128 + d]);
            sq_sum += x * x;
        }
        const inv_rms = 1.0 / @sqrt(sq_sum / 128.0 + eps);
        var normed: [128]f64 = undefined;
        for (0..128) |d| normed[d] = @as(f64, raw_q_4h[h * 128 + d]) * inv_rms * @as(f64, q_norm[d]);
        out[h] = normed;
        for (0..32) |pair| {
            const freq = @exp(-(@as(f64, @floatFromInt(pair)) * (2.0 / 64.0)) * log_theta);
            const angle = pos_f * freq;
            const sv = @sin(angle);
            const cv = @cos(angle);
            const a = normed[pair];
            const b = normed[pair + 32];
            out[h][pair] = a * cv - b * sv;
            out[h][pair + 32] = a * sv + b * cv;
        }
    }
    return out;
}

fn f16BitsToF64(bits: u16) f64 {
    const h: f16 = @bitCast(bits);
    return @floatCast(h);
}

const QsaScoreIdx = struct { score: f64, idx: u32 };

fn pickTopKBlocks(scores: []const f64, items_buf: []QsaScoreIdx, out_buf: []u32) void {
    const items = items_buf[0..scores.len];
    for (scores, 0..) |s, i| items[i] = .{ .score = s, .idx = @intCast(i) };
    std.mem.sort(QsaScoreIdx, items, {}, struct {
        fn lessThan(_: void, a: QsaScoreIdx, b: QsaScoreIdx) bool {
            if (a.score != b.score) return a.score > b.score;
            return a.idx < b.idx;
        }
    }.lessThan);
    for (0..out_buf.len) |i| out_buf[i] = items[i].idx;
    std.mem.sort(u32, out_buf, {}, std.sort.asc(u32));
}

test "rdna_qwen4_aux (#186): QSA pooled keys and top-512 picked blocks match f64 HF reference at 2049, 2052, 4096, 8190 tokens (prefill and decode)" {
    const a = std.testing.allocator;
    const max_len: usize = 8190;
    const max_blocks: usize = max_len / 4; // 2047
    const rope_theta: f32 = 10_000_000.0;
    const eps: f32 = 1.0e-6;
    const inv_sqrt128: f64 = 1.0 / @sqrt(128.0);

    var prng = std.Random.DefaultPrng.init(0x5153_4131_3836_0001);
    const rng = prng.random();

    const iqk_all = try a.alloc(f32, max_len * 640);
    defer a.free(iqk_all);
    const raw_k_all = try a.alloc(f32, max_len * 128);
    defer a.free(raw_k_all);
    var q_norm: [128]f32 = undefined;
    var k_norm: [128]f32 = undefined;
    for (&q_norm) |*v| v.* = 0.6 + rng.float(f32) * 0.8;
    for (&k_norm) |*v| v.* = 0.6 + rng.float(f32) * 0.8;

    // Synthesize non-degenerate raw indexer Q/K streams with varying per-token magnitudes and
    // strong energy in the rotary dimensions [0..63] so post-RoPE vs pre-RoPE pooling diverges
    // sharply and top-512 scores are cleanly separated across all 2047 blocks.
    for (0..max_len) |t| {
        const blk = t / 4;
        const mag: f32 = 0.25 + @as(f32, @floatFromInt((t % 4) + 1)) * 0.75; // distinct per-token RMS scale inside each block
        const blk_bias: f32 = @sin(@as(f32, @floatFromInt(blk)) * 0.13) * 1.5;
        for (0..4) |h| {
            for (0..128) |d| {
                const base = (rng.float(f32) - 0.5) * 1.2 + (if (d < 64) blk_bias * 0.4 else 0.0);
                iqk_all[(t * 5 + h) * 128 + d] = base;
            }
        }
        for (0..128) |d| {
            const v = ((rng.float(f32) - 0.5) * 1.5 + (if (d < 64) blk_bias else 0.0)) * mag;
            iqk_all[(t * 5 + 4) * 128 + d] = v;
            raw_k_all[t * 128 + d] = v;
        }
    }

    // Build f64 HF reference pooled keys for all 2047 blocks.
    const ref_pooled = try a.alloc([128]f64, max_blocks);
    defer a.free(ref_pooled);
    for (0..max_blocks) |b| {
        ref_pooled[b] = hfQsaPoolBlockF64(raw_k_all, b, &k_norm, rope_theta, eps);
    }

    const lengths = [_]usize{ 2049, 2052, 4096, 8190 };
    const ik_pf = try a.alloc(f32, max_len * 128);
    defer a.free(ik_pf);
    const iq_pf = try a.alloc(f32, max_len * 512);
    defer a.free(iq_pf);
    const ip_pf = try a.alloc(u16, max_blocks * 128);
    defer a.free(ip_pf);

    const ik_dec = try a.alloc(f32, max_len * 128);
    defer a.free(ik_dec);
    const iq_dec = try a.alloc(f32, max_len * 512);
    defer a.free(iq_dec);
    const ip_dec = try a.alloc(u16, max_blocks * 128);
    defer a.free(ip_dec);

    const ref_scores = try a.alloc(f64, max_blocks);
    defer a.free(ref_scores);
    const pf_scores = try a.alloc(f64, max_blocks);
    defer a.free(pf_scores);
    const sort_items = try a.alloc(QsaScoreIdx, max_blocks);
    defer a.free(sort_items);
    var top_ref_buf: [512]u32 = undefined;
    var top_got_buf: [512]u32 = undefined;

    for (lengths) |prompt_len| {
        const nv = prompt_len / 4;
        @memset(ik_pf[0 .. prompt_len * 128], 0.0);
        @memset(ip_pf[0 .. nv * 128], 0);
        @memset(ik_dec[0 .. prompt_len * 128], 0.0);
        @memset(ip_dec[0 .. nv * 128], 0);

        // 1. Chunked prefill (chunk = 512, matching RdnaExecutor MAX_PREFILL_CHUNK).
        var off: usize = 0;
        while (off < prompt_len) {
            const c = @min(@as(usize, 512), prompt_len - off);
            try qsaIprepRef(
                iqk_all[off * 640 .. (off + c) * 640],
                iq_pf[off * 512 .. (off + c) * 512],
                ik_pf[0 .. (off + c) * 128],
                &q_norm,
                .{ .B = @intCast(c), .pos0 = @intCast(off), .rope_theta = rope_theta, .eps = eps },
            );
            const blk_start = off / 4;
            const blk_end = (off + c) / 4;
            if (blk_end > blk_start) {
                try qsaPoolF16Ref(ip_pf[0 .. blk_end * 128], ik_pf[0 .. blk_end * 4 * 128], &k_norm, .{
                    .first_block = @intCast(blk_start),
                    .n_blocks = @intCast(blk_end - blk_start),
                    .rope_theta = rope_theta,
                    .eps = eps,
                });
            }
            off += c;
        }

        // 2. Token-by-token decode (B = 1 per token).
        for (0..prompt_len) |t| {
            try qsaIprepRef(
                iqk_all[t * 640 .. (t + 1) * 640],
                iq_dec[t * 512 .. (t + 1) * 512],
                ik_dec[0 .. (t + 1) * 128],
                &q_norm,
                .{ .B = 1, .pos0 = @intCast(t), .rope_theta = rope_theta, .eps = eps },
            );
            if ((t + 1) % 4 == 0) {
                const blk = t / 4;
                try qsaPoolF16Ref(ip_dec[0 .. (blk + 1) * 128], ik_dec[0 .. (blk + 1) * 4 * 128], &k_norm, .{
                    .first_block = @intCast(blk),
                    .n_blocks = 1,
                    .rope_theta = rope_theta,
                    .eps = eps,
                });
            }
        }

        // Prefill and token-by-token decode MUST be bit-identical.
        try std.testing.expectEqualSlices(f32, iq_pf[0 .. prompt_len * 512], iq_dec[0 .. prompt_len * 512]);
        try std.testing.expectEqualSlices(u16, ip_pf[0 .. nv * 128], ip_dec[0 .. nv * 128]);

        // Pooled keys MUST match f64 HF reference within F16 rounding tolerance (<= 3e-3).
        var max_err: f64 = 0.0;
        for (0..nv) |b| {
            for (0..128) |d| {
                const got = f16BitsToF64(ip_pf[b * 128 + d]);
                const err = @abs(got - ref_pooled[b][d]);
                if (err > max_err) max_err = err;
            }
        }
        try std.testing.expect(max_err <= 3.0e-3);

        // Top-512 picked blocks for the final token `pos = prompt_len - 1` MUST match f64 HF reference.
        const pos = prompt_len - 1;
        const ref_q = hfQsaQueryF64(iqk_all[pos * 640 .. pos * 640 + 512], pos, &q_norm, rope_theta, eps);
        for (0..nv) |b| {
            var s_ref: f64 = 0.0;
            var s_got: f64 = 0.0;
            for (0..4) |h| {
                var dot_ref: f64 = 0.0;
                var dot_got: f64 = 0.0;
                for (0..128) |d| {
                    dot_ref += ref_q[h][d] * ref_pooled[b][d];
                    dot_got += @as(f64, iq_pf[(pos * 4 + h) * 128 + d]) * f16BitsToF64(ip_pf[b * 128 + d]);
                }
                if (dot_ref > 0.0) s_ref += dot_ref * inv_sqrt128;
                if (dot_got > 0.0) s_got += dot_got * inv_sqrt128;
            }
            ref_scores[b] = s_ref;
            pf_scores[b] = s_got;
        }
        const keep = @min(@as(usize, 512), nv);
        pickTopKBlocks(ref_scores[0..nv], sort_items, top_ref_buf[0..keep]);
        pickTopKBlocks(pf_scores[0..nv], sort_items, top_got_buf[0..keep]);
        try std.testing.expectEqualSlices(u32, top_ref_buf[0..keep], top_got_buf[0..keep]);
    }

    // 3. Rewind across a 4-token block boundary (2050 -> verify 4 tokens 2050..2053 with
    //    poisoned speculative keys -> rewind to 2051 -> decode true tokens 2051..2055):
    //    pooled blocks 512 and 513 MUST be bit-identical to straight prefill/decode.
    {
        const n_rew: usize = 2056;
        const nv_rew: usize = n_rew / 4; // 514 blocks
        const ik_rew = try a.alloc(f32, n_rew * 128);
        defer a.free(ik_rew);
        const iq_rew = try a.alloc(f32, n_rew * 512);
        defer a.free(iq_rew);
        const ip_rew = try a.alloc(u16, nv_rew * 128);
        defer a.free(ip_rew);
        @memset(ik_rew, 0.0);
        @memset(ip_rew, 0);

        // Prefill 0..2050 (block 512 has 2 real raw keys at 2048, 2049; not yet pooled).
        try qsaIprepRef(iqk_all[0 .. 2050 * 640], iq_rew[0 .. 2050 * 512], ik_rew[0 .. 2050 * 128], &q_norm, .{
            .B = 2050,
            .pos0 = 0,
            .rope_theta = rope_theta,
            .eps = eps,
        });
        try qsaPoolF16Ref(ip_rew[0 .. 512 * 128], ik_rew[0 .. 512 * 4 * 128], &k_norm, .{
            .first_block = 0,
            .n_blocks = 512,
            .rope_theta = rope_theta,
            .eps = eps,
        });

        // Speculative verify of 4 tokens at pos0 = 2050..2053: token 2050 is true, 2051..2053
        // are poisoned wrong drafts that cross block 512 boundary and overwrite ip_rew[512].
        const spec_iqk = try a.alloc(f32, 4 * 640);
        defer a.free(spec_iqk);
        @memcpy(spec_iqk[0..640], iqk_all[2050 * 640 .. 2051 * 640]);
        @memset(spec_iqk[640 .. 4 * 640], 123.456);
        try qsaIprepRef(spec_iqk, iq_rew[2050 * 512 .. 2054 * 512], ik_rew[0 .. 2054 * 128], &q_norm, .{
            .B = 4,
            .pos0 = 2050,
            .rope_theta = rope_theta,
            .eps = eps,
        });
        try qsaPoolF16Ref(ip_rew[0 .. 513 * 128], ik_rew[0 .. 513 * 4 * 128], &k_norm, .{
            .first_block = 512,
            .n_blocks = 1,
            .rope_theta = rope_theta,
            .eps = eps,
        });

        // Rewind to pos = 2051 (accepted 2050, rejected 2051..2053), then decode true 2051..2055.
        for (2051..n_rew) |t| {
            try qsaIprepRef(iqk_all[t * 640 .. (t + 1) * 640], iq_rew[t * 512 .. (t + 1) * 512], ik_rew[0 .. (t + 1) * 128], &q_norm, .{
                .B = 1,
                .pos0 = @intCast(t),
                .rope_theta = rope_theta,
                .eps = eps,
            });
            if ((t + 1) % 4 == 0) {
                const blk = t / 4;
                try qsaPoolF16Ref(ip_rew[0 .. (blk + 1) * 128], ik_rew[0 .. (blk + 1) * 4 * 128], &k_norm, .{
                    .first_block = @intCast(blk),
                    .n_blocks = 1,
                    .rope_theta = rope_theta,
                    .eps = eps,
                });
            }
        }

        // Compare against straight chunked prefill of 0..2056 (already in ip_pf[0..514*128] from 8190).
        try std.testing.expectEqualSlices(f32, iq_pf[0 .. n_rew * 512], iq_rew);
        try std.testing.expectEqualSlices(u16, ip_pf[0 .. nv_rew * 128], ip_rew);
    }
}

test "rdna_qwen4_aux (#389): QSA rotary kernels match recorded llama.cpp rotated outputs at small and large positions" {
    const a = std.testing.allocator;
    const RecordedPair = struct { pair: usize, y0: u32, y1: u32, y0_f16: u16, y1_f16: u16 };
    const RecordedPos = struct { pos: u32, pairs: [4]RecordedPair };

    // Recorded from llama.cpp ggml-cuda/rope.cu (1.0f / sqrtf RMSNorm + theta_scale =
    // powf(1e7, -2/64) = 0x3f1ab32b, freq[i] = powf(theta_scale, i), cosf/sinf, FMA rotation)
    // on inputs x[0..32]=1.25, x[32..64]=-0.75, x[64..D]=0.5, norm_w=1.0, eps=1e-6.
    const d128_recorded = [_]RecordedPos{
        .{ .pos = 16, .pairs = .{
            .{ .pair = 0, .y0 = 0xbfdf4373, .y1 = 0x3ee27f0f, .y0_f16 = 0xbefa, .y1_f16 = 0x3714 },
            .{ .pair = 3, .y0 = 0xbfe3b3f1, .y1 = 0x3e8acf20, .y0_f16 = 0xbf1e, .y1_f16 = 0x3456 },
            .{ .pair = 30, .y0 = 0x3fc58236, .y1 = 0xbf6d020e, .y0_f16 = 0x3e2c, .y1_f16 = 0xbb68 },
            .{ .pair = 31, .y0 = 0x3fc58229, .y1 = 0xbf6d023a, .y0_f16 = 0x3e2c, .y1_f16 = 0xbb68 },
        } },
        .{ .pos = 17, .pairs = .{
            .{ .pair = 0, .y0 = 0xbfa846fc, .y1 = 0xbf9d468e, .y0_f16 = 0xbd42, .y1_f16 = 0xbcea },
            .{ .pair = 3, .y0 = 0xbfe5c6ec, .y1 = 0xbdffaf99, .y0_f16 = 0xbf2e, .y1_f16 = 0xaffd },
            .{ .pair = 30, .y0 = 0x3fc58238, .y1 = 0xbf6d0206, .y0_f16 = 0x3e2c, .y1_f16 = 0xbb68 },
            .{ .pair = 31, .y0 = 0x3fc5822a, .y1 = 0xbf6d0236, .y0_f16 = 0x3e2c, .y1_f16 = 0xbb68 },
        } },
        .{ .pos = 2048, .pairs = .{
            .{ .pair = 0, .y0 = 0x3f967b41, .y1 = 0xbfae6124, .y0_f16 = 0x3cb4, .y1_f16 = 0xbd73 },
            .{ .pair = 3, .y0 = 0x3f7c837b, .y1 = 0xbfc0a51d, .y0_f16 = 0x3be4, .y1_f16 = 0xbe05 },
            .{ .pair = 30, .y0 = 0x3fc59315, .y1 = 0xbf6cc9c5, .y0_f16 = 0x3e2d, .y1_f16 = 0xbb66 },
            .{ .pair = 31, .y0 = 0x3fc58c5b, .y1 = 0xbf6ce038, .y0_f16 = 0x3e2c, .y1_f16 = 0xbb67 },
        } },
        .{ .pos = 16384, .pairs = .{
            .{ .pair = 0, .y0 = 0xbfe5ff67, .y1 = 0xbdc6834e, .y0_f16 = 0xbf30, .y1_f16 = 0xae34 },
            .{ .pair = 3, .y0 = 0xbf78a7e4, .y1 = 0x3fc1e53a, .y0_f16 = 0xbbc5, .y1_f16 = 0x3e0f },
            .{ .pair = 30, .y0 = 0x3fc609ae, .y1 = 0xbf6b3c2f, .y0_f16 = 0x3e30, .y1_f16 = 0xbb5a },
            .{ .pair = 31, .y0 = 0x3fc5d425, .y1 = 0xbf6bf01a, .y0_f16 = 0x3e2f, .y1_f16 = 0xbb60 },
        } },
    };
    const d256_recorded = [_]RecordedPos{
        .{ .pos = 17, .pairs = .{
            .{ .pair = 0, .y0 = 0xbfca831a, .y1 = 0xbfbd45b1, .y0_f16 = 0xbe54, .y1_f16 = 0xbdea },
            .{ .pair = 3, .y0 = 0xc00a4304, .y1 = 0xbe19da09, .y0_f16 = 0xc052, .y1_f16 = 0xb0cf },
            .{ .pair = 30, .y0 = 0x3fedb0c0, .y1 = 0xbf8e9cdd, .y0_f16 = 0x3f6e, .y1_f16 = 0xbc75 },
            .{ .pair = 31, .y0 = 0x3fedb0ae, .y1 = 0xbf8e9cfa, .y0_f16 = 0x3f6e, .y1_f16 = 0xbc75 },
        } },
        .{ .pos = 16384, .pairs = .{
            .{ .pair = 0, .y0 = 0xc00a6501, .y1 = 0xbdeee620, .y0_f16 = 0xc053, .y1_f16 = 0xaf77 },
            .{ .pair = 3, .y0 = 0xbf959f1e, .y1 = 0x3fe95792, .y0_f16 = 0xbcad, .y1_f16 = 0x3f4b },
            .{ .pair = 30, .y0 = 0x3fee53c4, .y1 = 0xbf8d8bc7, .y0_f16 = 0x3f73, .y1_f16 = 0xbc6c },
            .{ .pair = 31, .y0 = 0x3fee1357, .y1 = 0xbf8df809, .y0_f16 = 0x3f71, .y1_f16 = 0xbc70 },
        } },
    };

    const norm128: [128]f32 = @splat(1.0);
    const norm256: [256]f32 = @splat(1.0);

    // 1. qsaIprepRef & qsaPoolF16Ref at pos = 16, 17, 2048, 16384
    const max_pos: usize = 16384;
    const iqk_one = try a.alloc(f32, 640);
    defer a.free(iqk_one);
    for (0..5) |h| {
        for (0..32) |i| {
            iqk_one[h * 128 + i] = 1.25;
            iqk_one[h * 128 + 32 + i] = -0.75;
        }
        for (64..128) |i| iqk_one[h * 128 + i] = 0.5;
    }
    const iq_one = try a.alloc(f32, 512);
    defer a.free(iq_one);
    const ik_cache = try a.alloc(f32, (max_pos + 4) * 128);
    defer a.free(ik_cache);
    @memset(ik_cache, 0.0);
    const ip_f16 = try a.alloc(u16, (max_pos / 4 + 1) * 128);
    defer a.free(ip_f16);
    @memset(ip_f16, 0);

    for (d128_recorded) |rec| {
        try qsaIprepRef(iqk_one, iq_one, ik_cache, &norm128, .{
            .B = 1,
            .pos0 = rec.pos,
            .rope_theta = 10_000_000.0,
            .eps = 1.0e-6,
        });
        for (rec.pairs) |rp| {
            const want0: f32 = @bitCast(rp.y0);
            const want1: f32 = @bitCast(rp.y1);
            try std.testing.expectApproxEqAbs(want0, iq_one[rp.pair], 2.0e-7);
            try std.testing.expectApproxEqAbs(want1, iq_one[rp.pair + 32], 2.0e-7);
        }
        if ((rec.pos & 3) == 0) {
            const blk: u32 = rec.pos / 4;
            for (0..4) |m| @memcpy(ik_cache[(rec.pos + m) * 128 ..][0..128], iqk_one[0..128]);
            try qsaPoolF16Ref(ip_f16, ik_cache, &norm128, .{
                .first_block = blk,
                .n_blocks = 1,
                .rope_theta = 10_000_000.0,
                .eps = 1.0e-6,
            });
            // Single-owner invariant: pooled key F16 matches iprep F32 rounded to F16 bit-for-bit,
            // and matches recorded llama.cpp F16 bits.
            for (0..128) |d| {
                try std.testing.expectEqual(auxF32ToF16Bits(iq_one[d]), ip_f16[@as(usize, blk) * 128 + d]);
            }
            for (rec.pairs) |rp| {
                try std.testing.expectEqual(rp.y0_f16, ip_f16[@as(usize, blk) * 128 + rp.pair]);
                try std.testing.expectEqual(rp.y1_f16, ip_f16[@as(usize, blk) * 128 + rp.pair + 32]);
            }
        }
    }

    // 2. qsaQkRopeRef at pos = 17, 16384
    const q_full = try a.alloc(f32, 8192);
    defer a.free(q_full);
    @memset(q_full, 0.0);
    const k_in = try a.alloc(f32, 512);
    defer a.free(k_in);
    const v_in = try a.alloc(f32, 512);
    defer a.free(v_in);
    @memset(v_in, 0.0);
    for (0..16) |h| {
        for (0..32) |i| {
            q_full[h * 512 + i] = 1.25;
            q_full[h * 512 + 32 + i] = -0.75;
        }
        for (64..256) |i| q_full[h * 512 + i] = 0.5;
    }
    for (0..2) |h| {
        for (0..32) |i| {
            k_in[h * 256 + i] = 1.25;
            k_in[h * 256 + 32 + i] = -0.75;
        }
        for (64..256) |i| k_in[h * 256 + i] = 0.5;
    }
    const q_out = try a.alloc(f32, 4096);
    defer a.free(q_out);
    const gate_out = try a.alloc(f32, 4096);
    defer a.free(gate_out);
    const k_cache = try a.alloc(f32, (max_pos + 1) * 512);
    defer a.free(k_cache);
    const v_cache = try a.alloc(f32, (max_pos + 1) * 512);
    defer a.free(v_cache);
    @memset(k_cache, 0.0);
    @memset(v_cache, 0.0);

    for (d256_recorded) |rec| {
        try qsaQkRopeRef(q_out, gate_out, q_full, k_in, v_in, k_cache, v_cache, &norm256, &norm256, .{
            .B = 1,
            .pos0 = rec.pos,
            .rope_theta = 10_000_000.0,
            .eps = 1.0e-6,
        });
        for (rec.pairs) |rp| {
            const want0: f32 = @bitCast(rp.y0);
            const want1: f32 = @bitCast(rp.y1);
            try std.testing.expectApproxEqAbs(want0, q_out[rp.pair], 2.0e-7);
            try std.testing.expectApproxEqAbs(want1, q_out[rp.pair + 32], 2.0e-7);
            try std.testing.expectEqual(q_out[rp.pair], k_cache[@as(usize, rec.pos) * 512 + rp.pair]);
            try std.testing.expectEqual(q_out[rp.pair + 32], k_cache[@as(usize, rec.pos) * 512 + rp.pair + 32]);
        }
    }
}

test "rdna_qwen4_aux (#389): QSA rotary kernels refuse rope_theta other than 1e7 by name" {
    const a = std.testing.allocator;
    const norm128: [128]f32 = @splat(1.0);
    const norm256: [256]f32 = @splat(1.0);
    const q_full = try a.alloc(f32, 8192);
    defer a.free(q_full);
    const q_out = try a.alloc(f32, 4096);
    defer a.free(q_out);
    const gate_out = try a.alloc(f32, 4096);
    defer a.free(gate_out);
    const k_in = try a.alloc(f32, 512);
    defer a.free(k_in);
    const v_in = try a.alloc(f32, 512);
    defer a.free(v_in);
    const k_cache = try a.alloc(f32, 512);
    defer a.free(k_cache);
    const v_cache = try a.alloc(f32, 512);
    defer a.free(v_cache);
    const iqk = try a.alloc(f32, 640);
    defer a.free(iqk);
    const iq_out = try a.alloc(f32, 512);
    defer a.free(iq_out);
    const ik_cache = try a.alloc(f32, 512);
    defer a.free(ik_cache);
    var ip_f16: [128]u16 = undefined;
    @memset(q_full, 0.0);
    @memset(k_in, 0.0);
    @memset(v_in, 0.0);
    @memset(iqk, 0.0);
    @memset(ik_cache, 0.0);

    const bad_thetas = [_]f32{
        1_000_000.0,
        9_999_999.0,
        10_000_001.0,
        0.0,
        -10_000_000.0,
        std.math.nan(f32),
        std.math.inf(f32),
    };
    for (bad_thetas) |theta| {
        try std.testing.expectError(Error.UnsupportedRopeTheta, qsaQkRopeRef(
            q_out,
            gate_out,
            q_full,
            k_in,
            v_in,
            k_cache,
            v_cache,
            &norm256,
            &norm256,
            .{ .B = 1, .pos0 = 0, .rope_theta = theta, .eps = 1.0e-6 },
        ));
        try std.testing.expectError(Error.UnsupportedRopeTheta, qsaIprepRef(
            iqk,
            iq_out,
            ik_cache,
            &norm128,
            .{ .B = 1, .pos0 = 0, .rope_theta = theta, .eps = 1.0e-6 },
        ));
        try std.testing.expectError(Error.UnsupportedRopeTheta, qsaPoolF16Ref(
            &ip_f16,
            ik_cache,
            &norm128,
            .{ .first_block = 0, .n_blocks = 1, .rope_theta = theta, .eps = 1.0e-6 },
        ));
    }
}

test "rdna_qwen4_aux (#389): double-float FMA sincos <= 1 ULP up to 16M, 1M rotation matches llama.cpp, and all 4 AMD rotary kernels share table helpers" {
    const ulpDiff = struct {
        fn call(a: f32, b: f32) u32 {
            const ba: u32 = @bitCast(a);
            const bb: u32 = @bitCast(b);
            if ((ba & 0x7FFF_FFFF) == 0 and (bb & 0x7FFF_FFFF) == 0) return 0;
            const oa: i64 = if ((ba & 0x8000_0000) == 0) @as(i64, ba) else @as(i64, 0x8000_0000) - @as(i64, ba);
            const ob: i64 = if ((bb & 0x8000_0000) == 0) @as(i64, bb) else @as(i64, 0x8000_0000) - @as(i64, bb);
            return @intCast(@abs(oa - ob));
        }
    }.call;

    const angles = [_]f32{
        -1000.0,   -3.1415927, -1.5707964, 0.0,        1.0,        16.0,       17.0,       355.0,
        2048.0,    16384.0,    103993.0,   131072.0,   312689.0,   833719.0,   1048576.0,  1146408.0,
        4193000.0, 4194304.0,  8388608.0,  12000000.0, 15999999.0, 16000000.0, 16777215.0,
    };
    for (angles) |x| {
        const sc = auxSinCosDfFmaF32(x);
        const s_ref: f32 = @floatCast(@sin(@as(f64, x)));
        const c_ref: f32 = @floatCast(@cos(@as(f64, x)));
        try std.testing.expect(ulpDiff(sc.s, s_ref) <= 1);
        try std.testing.expect(ulpDiff(sc.c, c_ref) <= 1);
    }

    // 1M context (pos = 1_048_576) recorded llama.cpp rotated outputs (D=128 unit-norm vector, f32 sqrtf).
    const mean_128: f32 = (32.0 * 1.5625 + 32.0 * 0.5625 + 64.0 * 0.25) * (1.0 / 128.0) + 1.0e-6;
    const inv_rms_128: f32 = 1.0 / @sqrt(mean_128);
    const a128 = 1.25 * inv_rms_128;
    const b128 = -0.75 * inv_rms_128;
    const rec_1m = [_]struct { pair: usize, y0: u32, y1: u32, y0_f16: u16, y1_f16: u16 }{
        .{ .pair = 0, .y0 = 0x3fe1932a, .y1 = 0xbeba4883, .y0_f16 = 0x3f0d, .y1_f16 = 0xb5d2 },
        .{ .pair = 3, .y0 = 0x3e8838ea, .y1 = 0x3fe3ccef, .y0_f16 = 0x3442, .y1_f16 = 0x3f1e },
        .{ .pair = 30, .y0 = 0x3fdefbd7, .y1 = 0xbee6dcec, .y0_f16 = 0x3ef8, .y1_f16 = 0xb737 },
        .{ .pair = 31, .y0 = 0x3fd7008a, .y1 = 0xbf254034, .y0_f16 = 0x3eb8, .y1_f16 = 0xb92a },
    };
    for (rec_1m) |rp| {
        const y0 = auxLlamaRopeRotateNeoXF32(64, 1_048_576, rp.pair, a128, b128);
        const y1 = auxLlamaRopeRotateNeoXF32(64, 1_048_576, rp.pair + 32, a128, b128);
        try std.testing.expectEqual(rp.y0, @as(u32, @bitCast(y0)));
        try std.testing.expectEqual(rp.y1, @as(u32, @bitCast(y1)));
        try std.testing.expectEqual(rp.y0_f16, auxF32ToF16Bits(y0));
        try std.testing.expectEqual(rp.y1_f16, auxF32ToF16Bits(y1));
    }

    // Source-ownership check: all 3 QSA rotary kernels and the DFlash2 rotary kernel call the
    // table-backed helpers, and legacy inline log/sincos helpers are removed completely.
    const src = standalone_msl.RDNA_QWEN4_AUX_SOURCE;
    try std.testing.expect(std.mem.indexOf(u8, src, "qs_aux_log_f32") == null);
    try std.testing.expect(std.mem.indexOf(u8, src, "qs_aux_sincos_f32(") == null);
    for (QSA_LLAMA_ROPE_FREQ_BITS_D64) |bits| {
        var hex_buf: [12]u8 = undefined;
        const tok = std.fmt.bufPrint(&hex_buf, "0x{x:0>8}u", .{bits}) catch unreachable;
        try std.testing.expect(std.mem.indexOf(u8, src, tok) != null);
    }
    for (DF_MLX_ROPE_FREQ_BITS_D128) |bits| {
        var hex_buf: [12]u8 = undefined;
        const tok = std.fmt.bufPrint(&hex_buf, "0x{x:0>8}u", .{bits}) catch unreachable;
        try std.testing.expect(std.mem.indexOf(u8, src, tok) != null);
    }
    const qsa_kernels = [_][]const u8{
        "QS_KERNEL qs_fusion_qsa_qk_rope_f32(",
        "QS_KERNEL qs_fusion_qsa_iprep_f32(",
        "QS_KERNEL qs_fusion_qsa_pool_f16(",
    };
    for (qsa_kernels) |hdr| {
        const start = std.mem.indexOf(u8, src, hdr) orelse return error.TestUnexpectedResult;
        const next = std.mem.indexOfPos(u8, src, start + hdr.len, "QS_KERNEL ") orelse src.len;
        const body = src[start..next];
        try std.testing.expect(std.mem.indexOf(u8, body, "qs_aux_llama_rope_rotate_neox_f32<64u>(") != null);
        try std.testing.expect(std.mem.indexOf(u8, body, "qs_exp_freestanding_f32") == null);
    }
    {
        const hdr = "QS_KERNEL qs_fusion_df_qk_norm_rope_f32(";
        const start = std.mem.indexOf(u8, src, hdr) orelse return error.TestUnexpectedResult;
        const next = std.mem.indexOfPos(u8, src, start + hdr.len, "QS_KERNEL ") orelse src.len;
        const body = src[start..next];
        try std.testing.expect(std.mem.indexOf(u8, body, "qs_aux_mlx_rope_rotate_neox_f32<128u>(") != null);
        try std.testing.expect(std.mem.indexOf(u8, body, "qs_exp_freestanding_f32") == null);
    }
}

test "rdna_qwen4_aux (#389): DFlash2 rotary kernel matches recorded MLX 0.33.0 reference outputs and refuses rope_theta != 1e7" {
    const a = std.testing.allocator;

    // 1. Verify all 64 frequency table entries match Apple Silicon `exp2(-(i/64) * log2(1e7))`
    // (identical to stock MLX `rope_bfloat16`; the 25 bits in `APPLE_EXP2_PLUS1_MASK` are +1 ULP vs IEEE `exp2f`).
    const log2_theta: f32 = @log2(QSA_ROPE_THETA);
    try std.testing.expectEqual(@as(u32, 0x41ba0729), @as(u32, @bitCast(log2_theta)));
    const APPLE_EXP2_PLUS1_MASK: u64 = 0x13ea_a84f_4ae4_0108;
    for (0..64) |pair| {
        const d: f32 = @as(f32, @floatFromInt(pair)) / 64.0;
        const x: f32 = -d * log2_theta;
        const ieee_bits: u32 = @bitCast(@as(f32, @floatCast(@exp2(@as(f64, x)))));
        const plus1: u32 = @intCast((APPLE_EXP2_PLUS1_MASK >> @intCast(pair)) & 1);
        const got = auxMlxRopeFreqF32(128, pair);
        try std.testing.expectEqual(ieee_bits + plus1, @as(u32, @bitCast(got)));
    }

    // 2. Recorded MLX 0.33.0 `rmsbfloat16` + `rope_bfloat16` outputs (4-contiguous sum, BF16 norm
    // round `w * bfloat(x * inv_rms)`, `exp2(-(i/64)*log2(1e7))`, NeoX `a*c-b*s` & `a*s+b*c`)
    // on x[0..64]=1.25, x[64..128]=-0.75, norm_w=1.0, eps=1e-6 at pos = 0..1,048,576.
    const RecordedPair = struct { pair: usize, y0_bf16: u16, y1_bf16: u16 };
    const RecordedPos = struct { pos: u32, pairs: [4]RecordedPair };
    const df_recorded = [_]RecordedPos{
        .{ .pos = 0, .pairs = .{
            .{ .pair = 0, .y0_bf16 = 0x3f9b, .y1_bf16 = 0xbf3a },
            .{ .pair = 3, .y0_bf16 = 0x3f9b, .y1_bf16 = 0xbf3a },
            .{ .pair = 31, .y0_bf16 = 0x3f9b, .y1_bf16 = 0xbf3a },
            .{ .pair = 63, .y0_bf16 = 0x3f9b, .y1_bf16 = 0xbf3a },
        } },
        .{ .pos = 17, .pairs = .{
            .{ .pair = 0, .y0_bf16 = 0xbf84, .y1_bf16 = 0xbf77 },
            .{ .pair = 3, .y0_bf16 = 0x3f10, .y1_bf16 = 0x3fa6 },
            .{ .pair = 31, .y0_bf16 = 0x3f9c, .y1_bf16 = 0xbf38 },
            .{ .pair = 63, .y0_bf16 = 0x3f9b, .y1_bf16 = 0xbf3a },
        } },
        .{ .pos = 1023, .pairs = .{
            .{ .pair = 0, .y0_bf16 = 0xbe3a, .y1_bf16 = 0xbfb3 },
            .{ .pair = 3, .y0_bf16 = 0xbf91, .y1_bf16 = 0x3f58 },
            .{ .pair = 31, .y0_bf16 = 0x3fb3, .y1_bf16 = 0xbe33 },
            .{ .pair = 63, .y0_bf16 = 0x3f9b, .y1_bf16 = 0xbf3a },
        } },
        .{ .pos = 17720, .pairs = .{
            .{ .pair = 0, .y0_bf16 = 0x3f67, .y1_bf16 = 0x3f8b },
            .{ .pair = 3, .y0_bf16 = 0xbdb4, .y1_bf16 = 0xbfb4 },
            .{ .pair = 31, .y0_bf16 = 0x3fa8, .y1_bf16 = 0x3f08 },
            .{ .pair = 63, .y0_bf16 = 0x3f9b, .y1_bf16 = 0xbf39 },
        } },
        .{ .pos = 131072, .pairs = .{
            .{ .pair = 0, .y0_bf16 = 0xbf2d, .y1_bf16 = 0xbf9f },
            .{ .pair = 3, .y0_bf16 = 0xbfa8, .y1_bf16 = 0x3f05 },
            .{ .pair = 31, .y0_bf16 = 0xbf92, .y1_bf16 = 0x3f54 },
            .{ .pair = 63, .y0_bf16 = 0x3f9d, .y1_bf16 = 0xbf35 },
        } },
        .{ .pos = 262000, .pairs = .{
            .{ .pair = 0, .y0_bf16 = 0xbfb4, .y1_bf16 = 0xbda5 },
            .{ .pair = 3, .y0_bf16 = 0x3ee1, .y1_bf16 = 0x3fac },
            .{ .pair = 31, .y0_bf16 = 0x3f81, .y1_bf16 = 0xbf7d },
            .{ .pair = 63, .y0_bf16 = 0x3f9e, .y1_bf16 = 0xbf2f },
        } },
        .{ .pos = 1048576, .pairs = .{
            .{ .pair = 0, .y0_bf16 = 0x3fb1, .y1_bf16 = 0xbe92 },
            .{ .pair = 3, .y0_bf16 = 0x3f82, .y1_bf16 = 0x3f7c },
            .{ .pair = 31, .y0_bf16 = 0x3ee9, .y1_bf16 = 0xbfab },
            .{ .pair = 63, .y0_bf16 = 0x3fa6, .y1_bf16 = 0xbf0f },
        } },
    };

    const norm128: [128]f32 = @splat(1.0);
    const df_q = try a.alloc(f32, 16 * 128);
    defer a.free(df_q);
    const df_k = try a.alloc(f32, 2 * 128);
    defer a.free(df_k);
    const df_v = try a.alloc(f32, 2 * 128);
    defer a.free(df_v);
    @memset(df_v, 0.25);
    const df_kr = try a.alloc(f32, 2048 * 2 * 128);
    defer a.free(df_kr);
    const df_vr = try a.alloc(f32, 2048 * 2 * 128);
    defer a.free(df_vr);
    @memset(df_kr, 0.0);
    @memset(df_vr, 0.0);

    for (df_recorded) |rec| {
        for (0..16) |h| {
            for (0..64) |i| {
                df_q[h * 128 + i] = 1.25;
                df_q[h * 128 + 64 + i] = -0.75;
            }
        }
        for (0..2) |h| {
            for (0..64) |i| {
                df_k[h * 128 + i] = 1.25;
                df_k[h * 128 + 64 + i] = -0.75;
            }
        }
        // mode=1 (context K -> ring) leaves k_io unmodified, so run it before mode=0.
        try dfQkNormRopeRef(df_q, df_k, df_v, df_kr, df_vr, &norm128, &norm128, .{
            .B = 1,
            .pos0 = rec.pos,
            .mode = 1,
            .rope_theta = QSA_ROPE_THETA,
            .eps = 1.0e-6,
        });
        try dfQkNormRopeRef(df_q, df_k, df_v, df_kr, df_vr, &norm128, &norm128, .{
            .B = 1,
            .pos0 = rec.pos,
            .mode = 0,
            .rope_theta = QSA_ROPE_THETA,
            .eps = 1.0e-6,
        });
        const slot: usize = @as(usize, rec.pos) & 2047;
        for (0..128) |d| {
            try std.testing.expectEqual(df_q[d], df_k[d]);
            try std.testing.expectEqual(df_q[d], df_kr[(slot * 2) * 128 + d]);
        }
        for (rec.pairs) |rp| {
            try std.testing.expectEqual(@as(u32, rp.y0_bf16) << 16, @as(u32, @bitCast(df_q[rp.pair])));
            try std.testing.expectEqual(@as(u32, rp.y1_bf16) << 16, @as(u32, @bitCast(df_q[rp.pair + 64])));
        }
    }

    // 3. Refuse any rope_theta != 1e7 by name.
    const bad_thetas = [_]f32{
        1_000_000.0,
        9_999_999.0,
        10_000_001.0,
        0.0,
        -10_000_000.0,
        std.math.nan(f32),
        std.math.inf(f32),
    };
    for (bad_thetas) |theta| {
        for ([_]u32{ 0, 1 }) |mode| {
            try std.testing.expectError(Error.UnsupportedRopeTheta, dfQkNormRopeRef(
                df_q,
                df_k,
                df_v,
                df_kr,
                df_vr,
                &norm128,
                &norm128,
                .{ .B = 1, .pos0 = 0, .mode = mode, .rope_theta = theta, .eps = 1.0e-6 },
            ));
        }
    }
}
