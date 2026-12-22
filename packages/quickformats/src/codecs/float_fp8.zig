//! Float, BF16, OCP FP8 (`E4M3FN`, `E5M2`), and OCP FP6 (`E3M2`) scalar and block-128 codecs.

const std = @import("std");
const registry = @import("../registry.zig");
const safetensors_meta = @import("../containers/safetensors_meta.zig");
const manifest = @import("../containers/manifest.zig");
const common = @import("common.zig");

pub const f32ToF16Bits = common.f32ToF16Bits;
pub const bitsToF16 = common.bitsToF16;
pub const f32ToBf16 = common.f32ToBf16;
pub const bf16ToF32 = common.bf16ToF32;

pub const FP32_LAYOUT: common.CodecLayout = .{
    .group_size = 1,
    .scale_dtype = .none,
    .zero_point = .none,
    .transform = .none,
    .is_dense_float = true,
};
pub const FP16_LAYOUT: common.CodecLayout = .{
    .group_size = 1,
    .scale_dtype = .none,
    .zero_point = .none,
    .transform = .none,
    .is_dense_float = true,
};
pub const BF16_LAYOUT: common.CodecLayout = .{
    .group_size = 1,
    .scale_dtype = .none,
    .zero_point = .none,
    .transform = .none,
    .is_dense_float = true,
};
pub const FP8_LAYOUT: common.CodecLayout = .{
    .group_size = 128,
    .scale_dtype = .f32,
    .zero_point = .none,
    .transform = .none,
};

pub const SPLIT_RULE: common.SplitLayoutSpec = .{
    .group_size = .{ .declared_confirmed = .{ .min = 0, .default = 0 } },
    .block_m = .{ .declared_confirmed = .{ .min = 1, .default = 1 } },
    .scale_layout = .derived,
    .scale_dtype = .{ .observed = &.{ .f32, .bf16, .f16, .e8m0 } },
    .zero_point = .none,
    .transform = .none,
};

/// Single-owner FP8 Safetensors `DTypeTag -> QuantFormat` mapping.
pub fn fp8QuantFormatFromDType(tag: safetensors_meta.DTypeTag) ?registry.QuantFormat {
    return switch (tag) {
        .f8_e4m3 => .fp8_e4m3,
        .f8_e5m2 => .fp8_e5m2,
        else => null,
    };
}

/// Single-owner FP8 `QuantFormat -> DTypeTag` mapping.
pub fn fp8DTypeForQuantFormat(qf: registry.QuantFormat) ?safetensors_meta.DTypeTag {
    return switch (qf) {
        .fp8_e4m3 => .f8_e4m3,
        .fp8_e5m2 => .f8_e5m2,
        else => null,
    };
}

pub const FloatDType = enum {
    float32,
    float16,
    bfloat16,
};

/// Decode a little-endian raw float byte slice (`float32`, `float16`, `bfloat16`) into `f32`.
pub fn decodeFloatBytesToF32(dtype: FloatDType, raw: []const u8, dst: []f32) !void {
    const elems = dst.len;
    switch (dtype) {
        .bfloat16 => {
            const need = std.math.mul(usize, elems, 2) catch return error.InvalidShape;
            if (raw.len < need) return error.InvalidShape;
            for (0..elems) |i| {
                const bits = std.mem.readInt(u16, raw[i * 2 ..][0..2], .little);
                dst[i] = bf16ToF32(bits);
            }
        },
        .float16 => {
            const need = std.math.mul(usize, elems, 2) catch return error.InvalidShape;
            if (raw.len < need) return error.InvalidShape;
            for (0..elems) |i| {
                const bits = std.mem.readInt(u16, raw[i * 2 ..][0..2], .little);
                const h: f16 = @bitCast(bits);
                dst[i] = @floatCast(h);
            }
        },
        .float32 => {
            const need = std.math.mul(usize, elems, 4) catch return error.InvalidShape;
            if (raw.len < need) return error.InvalidShape;
            for (0..elems) |i| {
                const bits = std.mem.readInt(u32, raw[i * 4 ..][0..4], .little);
                dst[i] = @bitCast(bits);
            }
        },
    }
}

/// Decode OCP FP8 E4M3FN (`1 sign, 4 exp bias=7, 3 mant, no Inf, 0x7F/0xFF=NaN`).
pub fn decodeFp8E4M3(bits: u8) f32 {
    const sign: f32 = if ((bits & 0x80) != 0) -1.0 else 1.0;
    const exp: u8 = (bits >> 3) & 0xF;
    const mant: u8 = bits & 0x7;
    if (exp == 0xF and mant == 0x7) return std.math.nan(f32);
    if (exp == 0) {
        return sign * (@as(f32, @floatFromInt(mant)) * std.math.ldexp(@as(f32, 1.0), -9));
    }
    const val = (1.0 + @as(f32, @floatFromInt(mant)) / 8.0) * std.math.ldexp(@as(f32, 1.0), @as(i32, exp) - 7);
    return sign * val;
}

/// Round a non-negative finite `f32` to the nearest integer with ties to even.
fn roundNearestEvenU32(x: f32) u32 {
    const fl = @floor(x);
    const q: u32 = @intFromFloat(fl);
    const frac = x - fl;
    if (frac > 0.5 or (frac == 0.5 and (q & 1) != 0)) return q + 1;
    return q;
}

/// Encode f32 to OCP FP8 E4M3FN (saturating at +-448.0, round-to-nearest-even, NaN sign kept).
/// Matches MLX `fp8.h:5-29` and single-owner device `qs_fmt_f32_to_fp8_e4m3`.
pub fn encodeFp8E4M3(val: f32) u8 {
    const sign: u8 = if (std.math.signbit(val)) 0x80 else 0x00;
    if (std.math.isNan(val)) return sign | 0x7F;
    const a = @min(@abs(val), 448.0);
    if (a == 0.0) return sign;

    const min_normal: f32 = 0.015625;
    if (a < min_normal) {
        const scaled = a * 512.0;
        const q = roundNearestEvenU32(scaled);
        if (q >= 8) return sign | (1 << 3);
        return sign | @as(u8, @intCast(q));
    }

    const fb: u32 = @bitCast(a);
    const f_exp: i32 = @as(i32, @intCast((fb >> 23) & 0xFF)) - 127;
    const f_mant: u32 = fb & 0x7FFFFF;
    var e4: i32 = f_exp + 7;
    var m3: u32 = f_mant >> 20;
    const rem: u32 = f_mant & 0xFFFFF;
    if (rem > 0x80000 or (rem == 0x80000 and (m3 & 1) != 0)) {
        m3 += 1;
        if (m3 == 8) {
            m3 = 0;
            e4 += 1;
        }
    }
    if (e4 > 15 or (e4 == 15 and m3 >= 7)) {
        return sign | (15 << 3) | 6;
    }
    if (e4 < 1) return sign;
    return sign | (@as(u8, @intCast(e4)) << 3) | @as(u8, @intCast(m3));
}

/// Decode OCP FP8 E5M2 (`1 sign, 5 exp bias=15, 2 mant`).
pub fn decodeFp8E5M2(bits: u8) f32 {
    const sign: f32 = if ((bits & 0x80) != 0) -1.0 else 1.0;
    const exp: u8 = (bits >> 2) & 0x1F;
    const mant: u8 = bits & 0x3;
    if (exp == 0x1F) {
        return if (mant == 0) sign * std.math.inf(f32) else std.math.nan(f32);
    }
    if (exp == 0) {
        return sign * (@as(f32, @floatFromInt(mant)) * std.math.ldexp(@as(f32, 1.0), -16));
    }
    const val = (1.0 + @as(f32, @floatFromInt(mant)) / 4.0) * std.math.ldexp(@as(f32, 1.0), @as(i32, exp) - 15);
    return sign * val;
}

/// Encode f32 to OCP FP8 E5M2 (saturating at +-57344.0, round-to-nearest-even).
pub fn encodeFp8E5M2(val: f32) u8 {
    if (std.math.isNan(val)) return 0x7F;
    const sign: u8 = if (std.math.signbit(val)) 0x80 else 0x00;
    const a = @min(@abs(val), 57344.0);
    if (a == 0.0) return sign;
    const min_normal = std.math.ldexp(@as(f32, 1.0), -14);
    if (a < min_normal) {
        const q = roundNearestEvenU32(a * 65536.0);
        if (q >= 4) return sign | (1 << 2);
        return sign | @as(u8, @intCast(q));
    }
    const fb: u32 = @bitCast(a);
    const f_exp: i32 = @as(i32, @intCast((fb >> 23) & 0xFF)) - 127;
    const f_mant: u32 = fb & 0x7FFFFF;
    var e5: i32 = f_exp + 15;
    var m2: u32 = f_mant >> 21;
    const rem: u32 = f_mant & 0x1FFFFF;
    if (rem > 0x100000 or (rem == 0x100000 and (m2 & 1) != 0)) {
        m2 += 1;
        if (m2 == 4) {
            m2 = 0;
            e5 += 1;
        }
    }
    if (e5 >= 31) return sign | (30 << 2) | 3;
    if (e5 < 1) return sign;
    return sign | (@as(u8, @intCast(e5)) << 2) | @as(u8, @intCast(m2));
}

/// Decode OCP FP6 E3M2 (`1 sign, 3 exp bias=3, 2 mant`, max=28.0).
pub fn decodeFp6E3M2(code: u6) f32 {
    const sign: f32 = if ((code & 0x20) != 0) -1.0 else 1.0;
    const exp: u8 = @intCast((code >> 2) & 0x7);
    const mant: u8 = @intCast(code & 0x3);
    if (exp == 0) {
        return sign * (@as(f32, @floatFromInt(mant)) * 0.0625);
    }
    const val = (1.0 + @as(f32, @floatFromInt(mant)) / 4.0) * std.math.ldexp(@as(f32, 1.0), @as(i32, exp) - 3);
    return sign * val;
}

/// Encode f32 to OCP FP6 E3M2 (nearest representable value in [-28, 28], ties to even).
pub fn encodeFp6E3M2(val: f32) u6 {
    if (std.math.isNan(val)) return 0;
    const sign: u6 = if (val < 0.0) 0x20 else 0;
    const a = @min(@abs(val), 28.0);
    var best_code: u6 = 0;
    var best_err: f32 = std.math.inf(f32);
    for (0..32) |c_usize| {
        const c: u6 = @intCast(c_usize);
        const v = decodeFp6E3M2(c);
        const e = @abs(a - v);
        if (e < best_err or (e == best_err and (best_code & 1) != 0 and (c & 1) == 0)) {
            best_err = e;
            best_code = c;
        }
    }
    return sign | best_code;
}

pub const Fp8Block128 = struct {
    q: [128]u8,
    scale: f32,
};

pub fn quantizeFp8E4M3Block(src: *const [128]f32) Fp8Block128 {
    const amax = common.finiteAmax(src);
    const raw_scale: f32 = if (amax > 0.0) amax / 448.0 else 0.0;
    const inv = common.safeInvScale(raw_scale);
    const scale: f32 = if (inv > 0.0) raw_scale else 0.0;
    var q: [128]u8 = undefined;
    for (0..128) |i| {
        const v = if (std.math.isFinite(src[i])) src[i] * inv else 0.0;
        q[i] = encodeFp8E4M3(v);
    }
    return .{ .q = q, .scale = scale };
}

pub fn dequantizeFp8E4M3Block(blk: Fp8Block128, dst: *[128]f32) void {
    for (0..128) |i| dst[i] = decodeFp8E4M3(blk.q[i]) * blk.scale;
}

pub fn quantizeFp8E5M2Block(src: *const [128]f32) Fp8Block128 {
    const amax = common.finiteAmax(src);
    const raw_scale: f32 = if (amax > 0.0) amax / 57344.0 else 0.0;
    const inv = common.safeInvScale(raw_scale);
    const scale: f32 = if (inv > 0.0) raw_scale else 0.0;
    var q: [128]u8 = undefined;
    for (0..128) |i| {
        const v = if (std.math.isFinite(src[i])) src[i] * inv else 0.0;
        q[i] = encodeFp8E5M2(v);
    }
    return .{ .q = q, .scale = scale };
}

pub fn dequantizeFp8E5M2Block(blk: Fp8Block128, dst: *[128]f32) void {
    for (0..128) |i| dst[i] = decodeFp8E5M2(blk.q[i]) * blk.scale;
}
