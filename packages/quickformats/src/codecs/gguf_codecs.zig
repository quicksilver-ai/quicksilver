//! GGUF / llama.cpp legacy, K-quant, and IQ4_XS CPU reference codecs (`Q8_0`, `Q4_0`, `Q4_K`, `Q5_K`, `Q6_K`, `Q3_K`, `Q2_K`, `IQ4_XS`).

const std = @import("std");
const registry = @import("../registry.zig");
const common = @import("common.zig");

pub const SYMMETRIC_32_LAYOUT: common.CodecLayout = .{
    .group_size = 32,
    .scale_dtype = .f16,
    .zero_point = .symmetric,
    .transform = .none,
};
pub const SYMMETRIC_32_F32_LAYOUT: common.CodecLayout = .{
    .group_size = 32,
    .scale_dtype = .f32,
    .zero_point = .symmetric,
    .transform = .none,
};
pub const SYMMETRIC_256_LAYOUT: common.CodecLayout = .{
    .group_size = 256,
    .scale_dtype = .f16,
    .zero_point = .symmetric,
    .transform = .none,
};
pub const AFFINE_256_LAYOUT: common.CodecLayout = .{
    .group_size = 256,
    .scale_dtype = .f16,
    .zero_point = .affine,
    .transform = .none,
};

/// Single-owner interleaved layout metadata for GGUF / llama.cpp block formats.
pub fn layout(fmt: registry.QuantFormat) ?common.CodecLayout {
    return switch (fmt) {
        .gguf_q8_0, .gguf_q4_0 => SYMMETRIC_32_LAYOUT,
        .q8_1_f32 => SYMMETRIC_32_F32_LAYOUT,
        .gguf_q6_k, .gguf_q3_k, .gguf_iq4_xs => SYMMETRIC_256_LAYOUT,
        .gguf_q5_k, .gguf_q4_k, .gguf_q2_k => AFFINE_256_LAYOUT,
        else => null,
    };
}

/// 40-byte F32-scale Q8_1 activation block used by RDNA quantized GEMM/GEMV kernels
/// (32 elements per block: `f32 d`, `f32 s = d * sum(qs)`, `i8 qs[32]`).
///
/// Layout difference from llama.cpp / GGUF `Q8_1`:
/// - llama.cpp / GGUF `Q8_1` (`GgmlType.q8_1`) is 36 bytes: `{ f16 d, f16 s, i8 qs[32] }`.
/// - `Q8_1F32Block` (`QuantFormat.q8_1_f32`) is 40 bytes (8-byte aligned): `{ f32 d, f32 s, i8 qs[32] }`.
pub const Q8_1F32Block = extern struct {
    d: f32,
    s: f32,
    qs: [32]i8,
};

comptime {
    if (@sizeOf(Q8_1F32Block) != 40) @compileError("Q8_1F32Block must be 40 bytes");
    if (@offsetOf(Q8_1F32Block, "d") != 0) @compileError("Q8_1F32Block.d offset mismatch");
    if (@offsetOf(Q8_1F32Block, "s") != 4) @compileError("Q8_1F32Block.s offset mismatch");
    if (@offsetOf(Q8_1F32Block, "qs") != 8) @compileError("Q8_1F32Block.qs offset mismatch");
}

/// Single-owner Q8_1 F32 activation quantization thresholds (CPU twin of `qs_kernel.h` #1120/#922).
///
/// Agreed normal input range (0-ULP identical to `ROCm/plasm pf_quant_q8_1` when `amax` is in
/// `[Q8_1_F32_MIN_NORMAL_AMAX, Q8_1_F32_MAX_FINITE_SUM_AMAX]` and no lane is subnormal or non-finite):
///   `[0x1.fc0002p-120f (~1.4928779e-36), 0x1.fffffep+122f (~1.0633823e+37)]`.
///   (`0x03FE_0001` is the smallest `f32` whose unrounded product `amax * Q8_1_F32_INV_127 >= 2^-126`,
///   avoiding before-rounding FTZ to `0` at `0x03FE_0000` on Apple GPU FP32 ALUs.)
///
/// Deterministic outside-range policy (bit-identical across Metal FTZ/DAZ, CUDA, AMD HIP, and CPU):
/// - Non-finite (`NaN`/`±Inf`) and FP32 subnormal lanes (`|x| < 2^-126`) sanitize to `+0.0`
///   (a documented deviation from IEEE `pf_quant_q8_1`, like `NaN`/`Inf`, required for Metal DAZ parity).
/// - Lower underflow (`amax < Q8_1_F32_MIN_NORMAL_AMAX`): canonical zero block `{ d = 0, s = 0, qs = 0 }`.
/// - Upper subnormal-reciprocal range (`Q8_1_F32_INV_SCALE_THRESH < amax <= FLT_MAX`): exact power-of-two
///   rescaling `inv = (1 / (amax * 2^-8)) * (127 * 2^-8)` keeps divisor, reciprocal, and `inv` normal.
/// - Block sum `s = clamp(d * sum(qs), -FLT_MAX, FLT_MAX)` (identity for `amax <= Q8_1_F32_MAX_FINITE_SUM_AMAX`).
pub const Q8_1_F32_INV_127_BITS: u32 = 0x3C01_0204; // 0x1.020408p-7f = 1.0f / 127.0f
pub const Q8_1_F32_MIN_NORMAL_AMAX_BITS: u32 = 0x03FE_0001; // 0x1.fc0002p-120f: min amax with unrounded d >= 2^-126
pub const Q8_1_F32_MAX_FINITE_SUM_AMAX_BITS: u32 = 0x7CFF_FFFF; // 0x1.fffffep+122f: max amax with d*4064 <= FLT_MAX
pub const Q8_1_F32_INV_SCALE_THRESH_BITS: u32 = 0x7E80_0000; // 0x1.0p+126f = 2^126: max amax with normal 1/amax

pub const Q8_1_F32_INV_127: f32 = @bitCast(Q8_1_F32_INV_127_BITS);
pub const Q8_1_F32_MIN_NORMAL_AMAX: f32 = @bitCast(Q8_1_F32_MIN_NORMAL_AMAX_BITS);
pub const Q8_1_F32_MAX_FINITE_SUM_AMAX: f32 = @bitCast(Q8_1_F32_MAX_FINITE_SUM_AMAX_BITS);
pub const Q8_1_F32_INV_SCALE_THRESH: f32 = @bitCast(Q8_1_F32_INV_SCALE_THRESH_BITS);

pub const Q8_1F32Scale = struct {
    d: f32,
    inv: f32,
};

/// Sanitize a single Q8_1 F32 input lane: non-finite and FP32 subnormal values (`|x| < 2^-126`)
/// flush to `+0.0` via one integer bit check (kept separate from `common.ftzF32` + `isFinite`
/// so the bit-range predicate mirrors `qs_q8_1_f32_sanitize_lane` in `qs_kernel.h` 1:1 and
/// also canonicalizes `-0.0` to `+0.0`).
pub fn q8_1F32SanitizeLane(x: f32) f32 {
    const abs_bits: u32 = @as(u32, @bitCast(x)) & 0x7FFF_FFFF;
    if (abs_bits < 0x0080_0000 or abs_bits >= 0x7F80_0000) return 0.0;
    return x;
}

/// Compute `{ d, inv }` for a Q8_1 F32 block from its sanitized `amax`, matching
/// `qs_q8_1_f32_compute_scale` in `qs_kernel.h`.
pub fn q8_1F32ComputeScale(amax: f32) Q8_1F32Scale {
    const amax_bits: u32 = @bitCast(amax);
    if ((amax_bits & 0x8000_0000) != 0 or
        amax_bits < Q8_1_F32_MIN_NORMAL_AMAX_BITS or
        amax_bits >= 0x7F80_0000)
    {
        return .{ .d = 0.0, .inv = 0.0 };
    }
    const d: f32 = amax * Q8_1_F32_INV_127;
    const inv: f32 = if (amax_bits <= Q8_1_F32_INV_SCALE_THRESH_BITS)
        (1.0 / amax) * 127.0
    else blk: {
        const pow2_m8: f32 = @bitCast(@as(u32, 0x3B80_0000)); // 2^-8
        const c127_m8: f32 = @bitCast(@as(u32, 0x3EFE_0000)); // 127 * 2^-8
        break :blk (1.0 / (amax * pow2_m8)) * c127_m8;
    };
    return .{ .d = d, .inv = inv };
}

/// Compute the Q8_1 F32 block sum `s = clamp(d * sum_q, -FLT_MAX, FLT_MAX)`, matching
/// `qs_q8_1_f32_compute_sum` in `qs_kernel.h`.
pub fn q8_1F32ComputeSum(d: f32, sum_q: f32) f32 {
    const flt_max = std.math.floatMax(f32);
    return std.math.clamp(d * sum_q, -flt_max, flt_max);
}

/// Quantize 32 `f32` activations into one 40-byte `Q8_1F32Block`.
/// Uses the single-owner Q8_1 F32 boundary policy (`q8_1F32SanitizeLane`, `q8_1F32ComputeScale`,
/// `q8_1F32ComputeSum`), bit-exact with `qs_fmt_quant_q8_1_f32` across all FP32 inputs on Metal,
/// CUDA, AMD HIP, and CPU.
pub fn quantizeQ8_1F32(src: *const [32]f32) Q8_1F32Block {
    var amax: f32 = 0.0;
    for (src) |raw_x| {
        const ax = @abs(q8_1F32SanitizeLane(raw_x));
        if (ax > amax) amax = ax;
    }
    const sc = q8_1F32ComputeScale(amax);

    var qs: [32]i8 = @splat(0);
    var sum_q: f32 = 0.0;
    for (0..32) |i| {
        const x = q8_1F32SanitizeLane(src[i]);
        const q_f = std.math.clamp(common.rintEvenF32(x * sc.inv), -127.0, 127.0);
        const q_i: i8 = @intFromFloat(q_f);
        qs[i] = q_i;
        sum_q += @as(f32, @floatFromInt(q_i));
    }
    return .{ .d = sc.d, .s = q8_1F32ComputeSum(sc.d, sum_q), .qs = qs };
}

/// Dequantize one 40-byte `Q8_1F32Block` to 32 `f32` values (`d * qs[i]`).
pub fn dequantizeQ8_1F32(blk: Q8_1F32Block, dst: *[32]f32) void {
    for (0..32) |i| dst[i] = @as(f32, @floatFromInt(blk.qs[i])) * blk.d;
}

pub const GgufQ8_0Block = struct {
    d_f16: u16,
    qs: [32]i8,
};

pub fn quantizeGgufQ8_0(src: *const [32]f32) GgufQ8_0Block {
    const amax = common.finiteAmax(src);
    const d_bits = common.f16ScaleToBits(amax / 127.0);
    const d = common.bitsToF16(d_bits);
    var q: [32]i8 = @splat(0);
    for (0..32) |i| q[i] = @intFromFloat(common.safeDivRoundClamp(src[i], d, -127.0, 127.0));
    return .{ .d_f16 = d_bits, .qs = q };
}

pub fn dequantizeGgufQ8_0(q: *const [32]i8, scale_f16: f16, dst: *[32]f32) void {
    const s: f32 = @floatCast(scale_f16);
    for (0..32) |i| dst[i] = @as(f32, @floatFromInt(q[i])) * s;
}

pub const GgufQ4_0Block = struct {
    d_f16: u16,
    qs: [16]u8,
};

pub fn quantizeGgufQ4_0(src: *const [32]f32) GgufQ4_0Block {
    const amax = common.finiteAmax(src);
    const d_bits = common.f16ScaleToBits(amax / 7.0);
    const d = common.bitsToF16(d_bits);
    var qs_b: [16]u8 = @splat(0);
    for (0..16) |i| {
        const q0: i32 = @intFromFloat(common.safeDivRoundClamp(src[i], d, -8.0, 7.0));
        const q1: i32 = @intFromFloat(common.safeDivRoundClamp(src[i + 16], d, -8.0, 7.0));
        qs_b[i] = @as(u8, @intCast(q0 + 8)) | (@as(u8, @intCast(q1 + 8)) << 4);
    }
    return .{ .d_f16 = d_bits, .qs = qs_b };
}

pub fn dequantizeGgufQ4_0(blk: GgufQ4_0Block, dst: *[32]f32) void {
    const d = common.bitsToF16(blk.d_f16);
    for (0..16) |i| {
        const b = blk.qs[i];
        dst[i] = @as(f32, @floatFromInt(@as(i32, b & 0xF) - 8)) * d;
        dst[i + 16] = @as(f32, @floatFromInt(@as(i32, (b >> 4) & 0xF) - 8)) * d;
    }
}

fn packKQuantScales8(sc: [8]u8, mn: [8]u8) [12]u8 {
    var out: [12]u8 = @splat(0);
    for (0..4) |j| {
        out[j] = sc[j] & 63;
        out[j + 4] = mn[j] & 63;
    }
    for (4..8) |j| {
        out[j + 4] = (sc[j] & 0xF) | ((mn[j] & 0xF) << 4);
        out[j - 4] |= ((sc[j] >> 4) & 0x3) << 6;
        out[j] |= ((mn[j] >> 4) & 0x3) << 6;
    }
    return out;
}

fn unpackKQuantScaleMin8(scales: *const [12]u8, j: usize) struct { sc: u8, mn: u8 } {
    if (j < 4) {
        return .{ .sc = scales[j] & 63, .mn = scales[j + 4] & 63 };
    }
    return .{
        .sc = (scales[j + 4] & 0xF) | ((scales[j - 4] >> 6) << 4),
        .mn = (scales[j + 4] >> 4) | ((scales[j] >> 6) << 4),
    };
}

/// GGUF `Q4_K` super-block (256 weights = 8 sub-blocks of 32, 144 bytes, 4.5 bpw).
pub const GgufQ4KBlock = struct {
    d_f16: u16,
    dmin_f16: u16,
    scales: [12]u8,
    qs: [128]u8,
};

pub fn quantizeGgufQ4K(src: *const [256]f32) GgufQ4KBlock {
    var sub_sc: [8]f32 = @splat(0.0);
    var sub_mn: [8]f32 = @splat(0.0);
    var max_sc: f32 = 0.0;
    var max_mn: f32 = 0.0;
    for (0..8) |j| {
        const mm = common.finiteMinMax(src[j * 32 .. (j + 1) * 32]);
        const neg_min = @max(-mm.lo, 0.0);
        const span = mm.hi + neg_min;
        sub_sc[j] = if (span > 0.0) span / 15.0 else 0.0;
        sub_mn[j] = neg_min;
        max_sc = @max(max_sc, sub_sc[j]);
        max_mn = @max(max_mn, sub_mn[j]);
    }
    const d_bits = common.f16ScaleToBits(max_sc / 63.0);
    const dm_bits = common.f16ScaleToBits(max_mn / 63.0);
    const d = common.bitsToF16(d_bits);
    const dmin = common.bitsToF16(dm_bits);

    var q_sc: [8]u8 = @splat(0);
    var q_mn: [8]u8 = @splat(0);
    for (0..8) |j| {
        q_sc[j] = @intFromFloat(common.safeDivRoundClamp(sub_sc[j], d, 0.0, 63.0));
        q_mn[j] = @intFromFloat(common.safeDivRoundClamp(sub_mn[j], dmin, 0.0, 63.0));
    }

    var qs_b: [128]u8 = @splat(0);
    for (0..4) |pair| {
        const j0 = pair * 2;
        const j1 = j0 + 1;
        const s0 = d * @as(f32, @floatFromInt(q_sc[j0]));
        const m0 = dmin * @as(f32, @floatFromInt(q_mn[j0]));
        const s1 = d * @as(f32, @floatFromInt(q_sc[j1]));
        const m1 = dmin * @as(f32, @floatFromInt(q_mn[j1]));
        for (0..32) |l| {
            const x0 = if (std.math.isFinite(src[j0 * 32 + l])) src[j0 * 32 + l] else 0.0;
            const x1 = if (std.math.isFinite(src[j1 * 32 + l])) src[j1 * 32 + l] else 0.0;
            const v0: u8 = @intFromFloat(common.safeDivRoundClamp(x0 + m0, s0, 0.0, 15.0));
            const v1: u8 = @intFromFloat(common.safeDivRoundClamp(x1 + m1, s1, 0.0, 15.0));
            qs_b[pair * 32 + l] = (v0 & 0xF) | ((v1 & 0xF) << 4);
        }
    }
    return .{
        .d_f16 = d_bits,
        .dmin_f16 = dm_bits,
        .scales = packKQuantScales8(q_sc, q_mn),
        .qs = qs_b,
    };
}

pub fn dequantizeGgufQ4K(blk: GgufQ4KBlock, dst: *[256]f32) void {
    const d = common.bitsToF16(blk.d_f16);
    const dmin = common.bitsToF16(blk.dmin_f16);
    for (0..4) |pair| {
        const sm0 = unpackKQuantScaleMin8(&blk.scales, pair * 2);
        const sm1 = unpackKQuantScaleMin8(&blk.scales, pair * 2 + 1);
        const s0 = d * @as(f32, @floatFromInt(sm0.sc));
        const m0 = dmin * @as(f32, @floatFromInt(sm0.mn));
        const s1 = d * @as(f32, @floatFromInt(sm1.sc));
        const m1 = dmin * @as(f32, @floatFromInt(sm1.mn));
        for (0..32) |l| {
            const b = blk.qs[pair * 32 + l];
            dst[(pair * 2) * 32 + l] = s0 * @as(f32, @floatFromInt(b & 0xF)) - m0;
            dst[(pair * 2 + 1) * 32 + l] = s1 * @as(f32, @floatFromInt((b >> 4) & 0xF)) - m1;
        }
    }
}

/// GGUF `Q5_K` super-block (256 weights = 8 sub-blocks of 32, 5-bit unsigned, 176 bytes, 5.5 bpw).
pub const GgufQ5KBlock = struct {
    d_f16: u16,
    dmin_f16: u16,
    scales: [12]u8,
    qh: [32]u8,
    qs: [128]u8,
};

pub fn quantizeGgufQ5K(src: *const [256]f32) GgufQ5KBlock {
    var sub_sc: [8]f32 = @splat(0.0);
    var sub_mn: [8]f32 = @splat(0.0);
    var max_sc: f32 = 0.0;
    var max_mn: f32 = 0.0;
    for (0..8) |j| {
        const mm = common.finiteMinMax(src[j * 32 .. (j + 1) * 32]);
        const neg_min = @max(-mm.lo, 0.0);
        sub_sc[j] = if (mm.hi + neg_min > 0.0) (mm.hi + neg_min) / 31.0 else 0.0;
        sub_mn[j] = neg_min;
        max_sc = @max(max_sc, sub_sc[j]);
        max_mn = @max(max_mn, sub_mn[j]);
    }
    const d_bits = common.f16ScaleToBits(max_sc / 63.0);
    const dm_bits = common.f16ScaleToBits(max_mn / 63.0);
    const d = common.bitsToF16(d_bits);
    const dmin = common.bitsToF16(dm_bits);

    var q_sc: [8]u8 = @splat(0);
    var q_mn: [8]u8 = @splat(0);
    for (0..8) |j| {
        q_sc[j] = @intFromFloat(common.safeDivRoundClamp(sub_sc[j], d, 0.0, 63.0));
        q_mn[j] = @intFromFloat(common.safeDivRoundClamp(sub_mn[j], dmin, 0.0, 63.0));
    }

    var qs_b: [128]u8 = @splat(0);
    var qh_b: [32]u8 = @splat(0);
    for (0..4) |pair| {
        const j0 = pair * 2;
        const j1 = j0 + 1;
        const s0 = d * @as(f32, @floatFromInt(q_sc[j0]));
        const m0 = dmin * @as(f32, @floatFromInt(q_mn[j0]));
        const s1 = d * @as(f32, @floatFromInt(q_sc[j1]));
        const m1 = dmin * @as(f32, @floatFromInt(q_mn[j1]));
        for (0..32) |l| {
            const x0 = if (std.math.isFinite(src[j0 * 32 + l])) src[j0 * 32 + l] else 0.0;
            const x1 = if (std.math.isFinite(src[j1 * 32 + l])) src[j1 * 32 + l] else 0.0;
            const v0: u8 = @intFromFloat(common.safeDivRoundClamp(x0 + m0, s0, 0.0, 31.0));
            const v1: u8 = @intFromFloat(common.safeDivRoundClamp(x1 + m1, s1, 0.0, 31.0));
            qs_b[pair * 32 + l] = (v0 & 0xF) | ((v1 & 0xF) << 4);
            if ((v0 & 16) != 0) qh_b[l] |= (@as(u8, 1) << @intCast(j0));
            if ((v1 & 16) != 0) qh_b[l] |= (@as(u8, 1) << @intCast(j1));
        }
    }
    return .{
        .d_f16 = d_bits,
        .dmin_f16 = dm_bits,
        .scales = packKQuantScales8(q_sc, q_mn),
        .qh = qh_b,
        .qs = qs_b,
    };
}

pub fn dequantizeGgufQ5K(blk: GgufQ5KBlock, dst: *[256]f32) void {
    const d = common.bitsToF16(blk.d_f16);
    const dmin = common.bitsToF16(blk.dmin_f16);
    for (0..4) |pair| {
        const j0 = pair * 2;
        const j1 = j0 + 1;
        const sm0 = unpackKQuantScaleMin8(&blk.scales, j0);
        const sm1 = unpackKQuantScaleMin8(&blk.scales, j1);
        const s0 = d * @as(f32, @floatFromInt(sm0.sc));
        const m0 = dmin * @as(f32, @floatFromInt(sm0.mn));
        const s1 = d * @as(f32, @floatFromInt(sm1.sc));
        const m1 = dmin * @as(f32, @floatFromInt(sm1.mn));
        for (0..32) |l| {
            const b = blk.qs[pair * 32 + l];
            const h0: u8 = if ((blk.qh[l] & (@as(u8, 1) << @intCast(j0))) != 0) 16 else 0;
            const h1: u8 = if ((blk.qh[l] & (@as(u8, 1) << @intCast(j1))) != 0) 16 else 0;
            dst[j0 * 32 + l] = s0 * @as(f32, @floatFromInt((b & 0xF) | h0)) - m0;
            dst[j1 * 32 + l] = s1 * @as(f32, @floatFromInt(((b >> 4) & 0xF) | h1)) - m1;
        }
    }
}

/// GGUF `Q6_K` super-block (exact llama.cpp `block_q6_K` layout: two 128-element halves, 210 bytes, 6.5625 bpw).
pub const GgufQ6KBlock = struct {
    ql: [128]u8,
    qh: [64]u8,
    scales: [16]i8,
    d_f16: u16,
};

pub fn quantizeGgufQ6K(src: *const [256]f32) GgufQ6KBlock {
    var sub_sc: [16]f32 = @splat(0.0);
    var max_sc: f32 = 0.0;
    for (0..16) |g| {
        const am = common.finiteAmax(src[g * 16 .. (g + 1) * 16]);
        sub_sc[g] = am / 31.0;
        max_sc = @max(max_sc, sub_sc[g]);
    }
    const d_bits = common.f16ScaleToBits(max_sc / 127.0);
    const d = common.bitsToF16(d_bits);

    var out: GgufQ6KBlock = .{ .ql = @splat(0), .qh = @splat(0), .scales = @splat(0), .d_f16 = d_bits };
    var uq: [256]u8 = @splat(32);
    for (0..16) |g| {
        const sc_i: i8 = @intFromFloat(common.safeDivRoundClamp(sub_sc[g], d, -127.0, 127.0));
        out.scales[g] = sc_i;
        const eff_s = d * @as(f32, @floatFromInt(sc_i));
        for (0..16) |k| {
            const idx = g * 16 + k;
            const q_i: i32 = @intFromFloat(common.safeDivRoundClamp(src[idx], eff_s, -32.0, 31.0));
            uq[idx] = @intCast(q_i + 32);
        }
    }
    for (0..2) |h| {
        const n = h * 128;
        const ql_off = h * 64;
        const qh_off = h * 32;
        for (0..32) |l| {
            const q1 = uq[n + l + 0];
            const q2 = uq[n + l + 32];
            const q3 = uq[n + l + 64];
            const q4 = uq[n + l + 96];
            out.ql[ql_off + l] = (q1 & 0xF) | ((q3 & 0xF) << 4);
            out.ql[ql_off + l + 32] = (q2 & 0xF) | ((q4 & 0xF) << 4);
            out.qh[qh_off + l] = ((q1 >> 4) & 3) |
                (((q2 >> 4) & 3) << 2) |
                (((q3 >> 4) & 3) << 4) |
                (((q4 >> 4) & 3) << 6);
        }
    }
    return out;
}

pub fn dequantizeGgufQ6K(blk: GgufQ6KBlock, dst: *[256]f32) void {
    const d = common.bitsToF16(blk.d_f16);
    for (0..2) |h| {
        const n = h * 128;
        const ql_off = h * 64;
        const qh_off = h * 32;
        const sc_off = h * 8;
        for (0..32) |l| {
            const is = l / 16;
            const ql0 = blk.ql[ql_off + l];
            const ql1 = blk.ql[ql_off + l + 32];
            const qhv = blk.qh[qh_off + l];
            const q1: i32 = @as(i32, (ql0 & 0xF) | (((qhv >> 0) & 3) << 4)) - 32;
            const q2: i32 = @as(i32, (ql1 & 0xF) | (((qhv >> 2) & 3) << 4)) - 32;
            const q3: i32 = @as(i32, ((ql0 >> 4) & 0xF) | (((qhv >> 4) & 3) << 4)) - 32;
            const q4: i32 = @as(i32, ((ql1 >> 4) & 0xF) | (((qhv >> 6) & 3) << 4)) - 32;
            dst[n + l + 0] = d * @as(f32, @floatFromInt(blk.scales[sc_off + is + 0])) * @as(f32, @floatFromInt(q1));
            dst[n + l + 32] = d * @as(f32, @floatFromInt(blk.scales[sc_off + is + 2])) * @as(f32, @floatFromInt(q2));
            dst[n + l + 64] = d * @as(f32, @floatFromInt(blk.scales[sc_off + is + 4])) * @as(f32, @floatFromInt(q3));
            dst[n + l + 96] = d * @as(f32, @floatFromInt(blk.scales[sc_off + is + 6])) * @as(f32, @floatFromInt(q4));
        }
    }
}

/// GGUF `Q3_K` super-block (exact llama.cpp `block_q3_K` layout: 110 bytes, 3.4375 bpw).
pub const GgufQ3KBlock = struct {
    hmask: [32]u8,
    qs: [64]u8,
    scales: [12]u8,
    d_f16: u16,
};

pub fn quantizeGgufQ3K(src: *const [256]f32) GgufQ3KBlock {
    var sub_sc: [16]f32 = @splat(0.0);
    var max_sc: f32 = 0.0;
    for (0..16) |g| {
        const mm = common.finiteMinMax(src[g * 16 .. (g + 1) * 16]);
        const need_neg: f32 = if (mm.lo < 0.0) (-mm.lo) / 4.0 else 0.0;
        const need_pos: f32 = if (mm.hi > 0.0) mm.hi / 3.0 else 0.0;
        sub_sc[g] = @max(need_neg, need_pos);
        max_sc = @max(max_sc, sub_sc[g]);
    }
    const d_bits = common.f16ScaleToBits(max_sc / 31.0);
    const d = common.bitsToF16(d_bits);

    var out: GgufQ3KBlock = .{ .hmask = @splat(0), .qs = @splat(0), .scales = @splat(0), .d_f16 = d_bits };
    var sc_u6: [16]u8 = @splat(32);
    var qi_all: [256]i32 = @splat(0);
    for (0..16) |g| {
        const si: i32 = @intFromFloat(common.safeDivRoundClamp(sub_sc[g], d, -32.0, 31.0));
        sc_u6[g] = @intCast(si + 32);
        const eff_s = d * @as(f32, @floatFromInt(si));
        for (0..16) |k| {
            const idx = g * 16 + k;
            qi_all[idx] = @intFromFloat(common.safeDivRoundClamp(src[idx], eff_s, -4.0, 3.0));
        }
    }
    for (0..8) |i| {
        out.scales[i] = (sc_u6[i] & 0xF) | ((sc_u6[i + 8] & 0xF) << 4);
    }
    for (0..4) |i| {
        out.scales[8 + i] = ((sc_u6[i] >> 4) & 3) |
            (((sc_u6[i + 4] >> 4) & 3) << 2) |
            (((sc_u6[i + 8] >> 4) & 3) << 4) |
            (((sc_u6[i + 12] >> 4) & 3) << 6);
    }
    for (0..2) |h| {
        const n = h * 128;
        const qs_off = h * 32;
        const m_base = h * 4;
        for (0..4) |j| {
            const shift: u3 = @intCast(j * 2);
            const m_bit: u8 = @as(u8, 1) << @intCast(m_base + j);
            for (0..32) |l| {
                const q = qi_all[n + j * 32 + l];
                const uq: u8 = @intCast(q + 4);
                out.qs[qs_off + l] |= (uq & 3) << shift;
                if (q >= 0) out.hmask[l] |= m_bit;
            }
        }
    }
    return out;
}

pub fn dequantizeGgufQ3K(blk: GgufQ3KBlock, dst: *[256]f32) void {
    const d = common.bitsToF16(blk.d_f16);
    var sc_i: [16]i32 = @splat(0);
    for (0..4) |i| {
        sc_i[i + 0] = @as(i32, (blk.scales[i] & 0xF) | (((blk.scales[8 + i] >> 0) & 3) << 4)) - 32;
        sc_i[i + 4] = @as(i32, (blk.scales[i + 4] & 0xF) | (((blk.scales[8 + i] >> 2) & 3) << 4)) - 32;
        sc_i[i + 8] = @as(i32, ((blk.scales[i] >> 4) & 0xF) | (((blk.scales[8 + i] >> 4) & 3) << 4)) - 32;
        sc_i[i + 12] = @as(i32, ((blk.scales[i + 4] >> 4) & 0xF) | (((blk.scales[8 + i] >> 6) & 3) << 4)) - 32;
    }
    for (0..2) |h| {
        const n = h * 128;
        const qs_off = h * 32;
        const m_base = h * 4;
        for (0..4) |j| {
            const shift: u3 = @intCast(j * 2);
            const m_bit: u8 = @as(u8, 1) << @intCast(m_base + j);
            for (0..32) |l| {
                const idx = n + j * 32 + l;
                const lo: i32 = @intCast((blk.qs[qs_off + l] >> shift) & 3);
                const q: i32 = if ((blk.hmask[l] & m_bit) != 0) lo else (lo - 4);
                dst[idx] = d * @as(f32, @floatFromInt(sc_i[idx / 16])) * @as(f32, @floatFromInt(q));
            }
        }
    }
}

/// GGUF `Q2_K` super-block (exact llama.cpp `block_q2_K` layout: two 128-element halves, 84 bytes, 2.625 bpw).
pub const GgufQ2KBlock = struct {
    scales: [16]u8,
    qs: [64]u8,
    d_f16: u16,
    dmin_f16: u16,
};

pub fn quantizeGgufQ2K(src: *const [256]f32) GgufQ2KBlock {
    var sub_sc: [16]f32 = @splat(0.0);
    var sub_mn: [16]f32 = @splat(0.0);
    var max_sc: f32 = 0.0;
    var max_mn: f32 = 0.0;
    for (0..16) |g| {
        const mm = common.finiteMinMax(src[g * 16 .. (g + 1) * 16]);
        const neg_min = @max(-mm.lo, 0.0);
        sub_sc[g] = if (mm.hi + neg_min > 0.0) (mm.hi + neg_min) / 3.0 else 0.0;
        sub_mn[g] = neg_min;
        max_sc = @max(max_sc, sub_sc[g]);
        max_mn = @max(max_mn, sub_mn[g]);
    }
    const d_bits = common.f16ScaleToBits(max_sc / 15.0);
    const dm_bits = common.f16ScaleToBits(max_mn / 15.0);
    const d = common.bitsToF16(d_bits);
    const dmin = common.bitsToF16(dm_bits);

    var out: GgufQ2KBlock = .{ .scales = @splat(0), .qs = @splat(0), .d_f16 = d_bits, .dmin_f16 = dm_bits };
    var q_all: [256]u8 = @splat(0);
    for (0..16) |g| {
        const qsc: u8 = @intFromFloat(common.safeDivRoundClamp(sub_sc[g], d, 0.0, 15.0));
        const qmn: u8 = @intFromFloat(common.safeDivRoundClamp(sub_mn[g], dmin, 0.0, 15.0));
        out.scales[g] = (qsc & 0xF) | ((qmn & 0xF) << 4);
        const eff_s = d * @as(f32, @floatFromInt(qsc));
        const eff_m = dmin * @as(f32, @floatFromInt(qmn));
        for (0..16) |k| {
            const idx = g * 16 + k;
            const v = if (std.math.isFinite(src[idx])) src[idx] else 0.0;
            q_all[idx] = @intFromFloat(common.safeDivRoundClamp(v + eff_m, eff_s, 0.0, 3.0));
        }
    }
    for (0..2) |h| {
        const n = h * 128;
        const qs_off = h * 32;
        for (0..4) |j| {
            const shift: u3 = @intCast(j * 2);
            for (0..32) |l| {
                out.qs[qs_off + l] |= (q_all[n + j * 32 + l] & 3) << shift;
            }
        }
    }
    return out;
}

pub fn dequantizeGgufQ2K(blk: GgufQ2KBlock, dst: *[256]f32) void {
    const d = common.bitsToF16(blk.d_f16);
    const dmin = common.bitsToF16(blk.dmin_f16);
    for (0..2) |h| {
        const n = h * 128;
        const qs_off = h * 32;
        for (0..4) |j| {
            const shift: u3 = @intCast(j * 2);
            for (0..32) |l| {
                const idx = n + j * 32 + l;
                const g = idx / 16;
                const eff_s = d * @as(f32, @floatFromInt(blk.scales[g] & 0xF));
                const eff_m = dmin * @as(f32, @floatFromInt((blk.scales[g] >> 4) & 0xF));
                const q: u8 = (blk.qs[qs_off + l] >> shift) & 3;
                dst[idx] = eff_s * @as(f32, @floatFromInt(q)) - eff_m;
            }
        }
    }
}

/// Exact llama.cpp `kvalues_iq4nl[16]` non-linear 4-bit codebook for `IQ4_NL` / `IQ4_XS`.
pub const KVALUES_IQ4NL = [16]i8{
    -127, -104, -83, -65, -49, -35, -22, -10,
    1,    13,   25,  38,  53,  69,  89,  113,
};

/// Nearest codebook index in `KVALUES_IQ4NL` for a pre-scaled value (`x / dl`).
pub fn encodeIq4Nl(scaled_v: f32) u4 {
    if (!std.math.isFinite(scaled_v)) return 8;
    var best_i: u4 = 0;
    var best_err: f32 = std.math.inf(f32);
    for (KVALUES_IQ4NL, 0..) |lvl, i| {
        const e = @abs(scaled_v - @as(f32, @floatFromInt(lvl)));
        if (e < best_err) {
            best_err = e;
            best_i = @intCast(i);
        }
    }
    return best_i;
}

/// GGUF `IQ4_XS` super-block (exact llama.cpp `block_iq4_xs` layout: 256 weights = 8 sub-blocks
/// of 32, 6-bit offset-binary sub-block scales `(ls - 32)` split across `scales_l[4]` + `scales_h`,
/// 136 bytes, 4.25 bpw).
pub const GgufIq4XsBlock = struct {
    d_f16: u16,
    scales_h: u16,
    scales_l: [4]u8,
    qs: [128]u8,
};

pub fn quantizeGgufIq4Xs(src: *const [256]f32) GgufIq4XsBlock {
    var sub_sc: [8]f32 = @splat(0.0);
    var max_sc: f32 = 0.0;
    for (0..8) |ib| {
        const mm = common.finiteMinMax(src[ib * 32 .. (ib + 1) * 32]);
        const need_neg: f32 = if (mm.lo < 0.0) (-mm.lo) / 127.0 else 0.0;
        const need_pos: f32 = if (mm.hi > 0.0) mm.hi / 113.0 else 0.0;
        sub_sc[ib] = @max(need_neg, need_pos);
        max_sc = @max(max_sc, sub_sc[ib]);
    }
    const d_bits = common.f16ScaleToBits(max_sc / 31.0);
    const d = common.bitsToF16(d_bits);

    var out: GgufIq4XsBlock = .{
        .d_f16 = d_bits,
        .scales_h = 0,
        .scales_l = @splat(0),
        .qs = @splat(0),
    };
    for (0..8) |ib| {
        const q_sc: i32 = @intFromFloat(common.safeDivRoundClamp(sub_sc[ib], d, 0.0, 31.0));
        const ls: u8 = @intCast(q_sc + 32);
        const shift_l: u3 = @intCast(4 * (ib % 2));
        out.scales_l[ib / 2] |= (ls & 0xF) << shift_l;
        const shift_h: u4 = @intCast(2 * ib);
        out.scales_h |= @as(u16, (ls >> 4) & 0x3) << shift_h;

        const dl = d * @as(f32, @floatFromInt(q_sc));
        const inv_dl = common.safeInvScale(dl);
        const sub = src[ib * 32 ..][0..32];
        const qs_sub = out.qs[ib * 16 ..][0..16];
        for (0..16) |j| {
            const v0 = if (std.math.isFinite(sub[j])) sub[j] * inv_dl else 0.0;
            const v1 = if (std.math.isFinite(sub[j + 16])) sub[j + 16] * inv_dl else 0.0;
            const q0: u8 = encodeIq4Nl(v0);
            const q1: u8 = encodeIq4Nl(v1);
            qs_sub[j] = q0 | (q1 << 4);
        }
    }
    return out;
}

pub fn dequantizeGgufIq4Xs(blk: GgufIq4XsBlock, dst: *[256]f32) void {
    const d = common.bitsToF16(blk.d_f16);
    for (0..8) |ib| {
        const shift_l: u3 = @intCast(4 * (ib % 2));
        const shift_h: u4 = @intCast(2 * ib);
        const ls_lo: u8 = (blk.scales_l[ib / 2] >> shift_l) & 0xF;
        const ls_hi: u8 = @intCast((blk.scales_h >> shift_h) & 0x3);
        const ls: i32 = @as(i32, ls_lo | (ls_hi << 4));
        const dl = d * @as(f32, @floatFromInt(ls - 32));
        const qs_sub = blk.qs[ib * 16 ..][0..16];
        const out_sub = dst[ib * 32 ..][0..32];
        for (0..16) |j| {
            const b = qs_sub[j];
            out_sub[j] = dl * @as(f32, @floatFromInt(KVALUES_IQ4NL[b & 0xF]));
            out_sub[j + 16] = dl * @as(f32, @floatFromInt(KVALUES_IQ4NL[(b >> 4) & 0xF]));
        }
    }
}
