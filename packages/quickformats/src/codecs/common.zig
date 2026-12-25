//! Shared numeric and bit-packing helpers for `quickformats` CPU reference codecs.

const std = @import("std");
const manifest = @import("../containers/manifest.zig");

/// Single-owner interleaved layout metadata exported by each codec module.
pub const CodecLayout = struct {
    group_size: u32,
    scale_dtype: manifest.ScaleDType,
    zero_point: manifest.ZeroPointKind,
    transform: manifest.TransformKind,
    is_dense_float: bool = false,
};

pub const SplitScaleLayoutKind = enum {
    per_group,
    derived,
};

pub const SplitU32Rule = union(enum) {
    fixed: u32,
    /// Value comes from the format's codec group size (e.g. `mlx_affine.affineSpec(qf).group_size`).
    format_block_size,
    declared_confirmed: struct {
        min: u32,
        default: ?u32,
    },
};

pub const SplitScaleDTypeRule = union(enum) {
    fixed: manifest.ScaleDType,
    observed: []const manifest.ScaleDType,
};

/// Single-owner split-tensor layout specification exported by codecs that support
/// `StorageLayout.split_tensors` (`ocp_mx`, `float_fp8`, `mlx_affine`).
pub const SplitLayoutSpec = struct {
    orientation: manifest.Orientation = .row_major_nt,
    pack_order: manifest.PackOrder = .default,
    group_size: SplitU32Rule,
    block_m: SplitU32Rule,
    scale_layout: SplitScaleLayoutKind,
    scale_dtype: SplitScaleDTypeRule,
    zero_point: manifest.ZeroPointKind,
    transform: manifest.TransformKind = .none,
};

/// Exact IEEE-754 RNE float32 -> bfloat16 (uint16 bit representation).
pub inline fn f32ToBf16(x: f32) u16 {
    const bits: u32 = @bitCast(x);
    if ((bits & 0x7fffffff) > 0x7f800000) {
        return @intCast((bits >> 16) | 0x0040);
    }
    const rounding_bias: u32 = 0x7fff + ((bits >> 16) & 1);
    return @intCast((bits +% rounding_bias) >> 16);
}

/// Exact IEEE-754 RNE int32 -> bfloat16 (uint16 bit representation), single-rounded.
/// Matches Metal `bfloat(int)` (`@air.convert.f.bf16.s.i32`) and `qs_i32_to_nbf16`.
pub inline fn i32ToBf16Rne(v: i32) u16 {
    if (v == 0) return 0;
    const sign: u32 = if (v < 0) 0x8000 else 0;
    const mag: u32 = if (v < 0) (0 -% @as(u32, @bitCast(v))) else @as(u32, @bitCast(v));
    const msb: u5 = @intCast(31 - @clz(mag));
    var exp: u32 = 127 + @as(u32, msb);
    const mant: u32 = if (msb <= 7)
        (mag << @intCast(7 - msb)) & 0x7F
    else blk: {
        const shift: u5 = msb - 7;
        const q: u32 = mag >> shift;
        const rem: u32 = mag & ((@as(u32, 1) << shift) - 1);
        const half_way: u32 = @as(u32, 1) << (shift - 1);
        var rounded: u32 = q + @as(u32, if (rem > half_way or (rem == half_way and (q & 1) != 0)) 1 else 0);
        if (rounded == 0x100) {
            rounded >>= 1;
            exp += 1;
        }
        break :blk rounded & 0x7F;
    };
    return @intCast(sign | (exp << 7) | mant);
}

/// Exact bitwise IEEE-754 binary16 -> binary32 (preserves NaN sign and payload).
/// CPU twin of `qs_f16_bits_to_f32_sw` / `qs_f16_to_f32` (#922 C04).
pub inline fn f16BitsToF32Sw(bits: u16) u32 {
    const sign: u32 = @as(u32, bits & 0x8000) << 16;
    var exp: u32 = (bits >> 10) & 0x1F;
    var mant: u32 = bits & 0x03FF;
    if (exp == 0) {
        if (mant == 0) return sign;
        exp = 113;
        while ((mant & 0x0400) == 0) {
            mant <<= 1;
            exp -= 1;
        }
        mant &= 0x03FF;
        return sign | (exp << 23) | (mant << 13);
    }
    if (exp == 31) {
        return sign | 0x7F80_0000 | (mant << 13);
    }
    return sign | ((exp + 112) << 23) | (mant << 13);
}

/// Hardware IEEE-754 binary16 -> binary32 (canonicalizes NaN to +qNaN `0x7FC0_0000`;
/// bit-identical to `f16BitsToF32Sw` on all 63,488 finite/subnormal/Inf values).
/// CPU twin of `qs_f16_bits_to_f32_hw` / `qs_fmt_f16_bits_to_f32` (#922 C04).
pub inline fn f16BitsToF32Hw(bits: u16) u32 {
    if ((bits & 0x7FFF) > 0x7C00) return 0x7FC0_0000;
    return f16BitsToF32Sw(bits);
}

/// Symmetric INT8 RNE quantizer (`[-127, 127]`, `NaN -> 0`).
/// CPU twin of `qs_round_rne_clamp_i8` (#922 C05 / RC5).
pub fn roundRneClampI8(v: f32) i8 {
    if (std.math.isNan(v)) return 0;
    const r = rintEvenF32(v);
    if (r > 127.0) return 127;
    if (r < -127.0) return -127;
    return @intFromFloat(r);
}

/// TurboNAX / MOE-11 symmetric INT8 RNE quantizer (`[-127, 127]`, `NaN -> -127`).
/// CPU twin of `qs_round_rne_clamp_i8_turbonax` (#922 C05 / RC5).
pub fn roundRneClampI8Turbonax(v: f32) i8 {
    if (std.math.isNan(v)) return -127;
    return roundRneClampI8(v);
}

/// Unsigned 2-bit RNE quantizer (`[0, 3]`, `NaN -> 0`).
/// CPU twin of `qs_quant_rne_u2` (#922 C06).
pub fn quantRneU2(v: f32) u32 {
    if (std.math.isNan(v)) return 0;
    const r = rintEvenF32(v);
    if (r >= 3.0) return 3;
    if (r <= 0.0) return 0;
    return @intFromFloat(r);
}

/// Symmetric signed 4-bit RNE quantizer biased by +8 (`[-7, 7] + 8` -> `[1, 15]`, `NaN -> 8`).
/// CPU twin of `qs_quant_rne_s4_bias8` (#922 C06).
pub fn quantRneS4Bias8(v: f32) u32 {
    if (std.math.isNan(v)) return 8;
    const r = rintEvenF32(v);
    if (r >= 7.0) return 15;
    if (r <= -7.0) return 1;
    const qi: i32 = @intFromFloat(r);
    return @intCast(qi + 8);
}

/// Exact bfloat16 (uint16) -> float32.
pub inline fn bf16ToF32(bits: u16) f32 {
    return @bitCast(@as(u32, bits) << 16);
}

/// Safe finite-only inverse scale: returns `0.0` if `scale <= 0`, non-finite, or `1/scale` overflows.
pub inline fn safeInvScale(scale: f32) f32 {
    if (!(scale > 0.0) or !std.math.isFinite(scale)) return 0.0;
    const inv = 1.0 / scale;
    return if (std.math.isFinite(inv)) inv else 0.0;
}

/// Exact IEEE-754 round-to-nearest-even for `f32` (matches `rintf`, `metal::rint`, `v_rndne_f32`, `qs_rint_rne`).
pub fn rintEvenF32(x: f32) f32 {
    if (!std.math.isFinite(x)) return x;
    const ax = @abs(x);
    if (ax >= 8388608.0) return x;
    const fl = @floor(ax);
    const frac = ax - fl;
    const r = if (frac < 0.5)
        fl
    else if (frac > 0.5)
        fl + 1.0
    else if (frac == 0.5) blk: {
        const fl_int: u32 = @intFromFloat(fl);
        break :blk if ((fl_int & 1) == 0) fl else fl + 1.0;
    } else x;
    return std.math.copysign(r, x);
}

/// Safe finite-only quantization helper: sanitizes NaN/Inf to `0.0` before rounding and clamping.
pub inline fn safeRoundClamp(val: f32, lo: f32, hi: f32) f32 {
    if (!std.math.isFinite(val)) return std.math.clamp(@as(f32, 0.0), lo, hi);
    return std.math.clamp(@round(val), lo, hi);
}

pub inline fn safeDivRoundClamp(num: f32, denom: f32, lo: f32, hi: f32) f32 {
    if (!std.math.isFinite(num) or !(denom > 0.0) or !std.math.isFinite(denom)) {
        return std.math.clamp(@as(f32, 0.0), lo, hi);
    }
    const q = num / denom;
    if (!std.math.isFinite(q)) {
        return if (q > 0.0) hi else if (q < 0.0) lo else std.math.clamp(@as(f32, 0.0), lo, hi);
    }
    return std.math.clamp(@round(q), lo, hi);
}

pub inline fn finiteAmax(src: []const f32) f32 {
    var am: f32 = 0.0;
    for (src) |v| {
        if (!std.math.isFinite(v)) continue;
        am = @max(am, @abs(v));
    }
    return am;
}

pub inline fn finiteMinMax(src: []const f32) struct { lo: f32, hi: f32 } {
    var lo: f32 = 0.0;
    var hi: f32 = 0.0;
    var any = false;
    for (src) |v| {
        if (!std.math.isFinite(v)) continue;
        if (!any) {
            lo = v;
            hi = v;
            any = true;
        } else {
            if (v < lo) lo = v;
            if (v > hi) hi = v;
        }
    }
    return .{ .lo = lo, .hi = hi };
}

/// Exact bit-level UE8M0 scale selection (`ceil(log2(amax / max_code_val)) + 127`,
/// clamped to `[0..254]`, `<= 0` -> `0`, non-finite -> `0xFF`).
/// Matches stock MLX 0.33.0 `fp8.h` (`mx_scale_round_up`) and single-owner `qs_fmt_choose_e8m0`.
pub fn chooseE8M0(amax: f32, max_code_val: f32) u8 {
    if (!std.math.isFinite(amax) or !std.math.isFinite(max_code_val) or max_code_val <= 0.0) return 0xFF;
    const raw = amax / max_code_val;
    const bits: u32 = @bitCast(raw);
    const mag = bits & 0x7FFF_FFFF;
    if (mag >= 0x7F80_0000) return 0xFF;
    if ((bits & 0x8000_0000) != 0 or mag == 0) return 0;
    if (mag >= 0x7F00_0000) return 254;
    if (mag < 0x0080_0000) {
        return if (mag <= 0x0040_0000) 0 else 1;
    }
    const e: u32 = mag >> 23;
    const m: u32 = mag & 0x007F_FFFF;
    if (m == 0) return @intCast(e);
    return @intCast(@min(e + 1, 254));
}

pub inline fn decodeE8M0(e8m0: u8) f32 {
    if (e8m0 == 255) return std.math.nan(f32);
    return std.math.ldexp(@as(f32, 1.0), @as(i32, e8m0) - 127);
}

/// Sign-preserving IEEE-754 FP32 flush-to-zero / denormals-are-zero (Metal GPU FP32 arithmetic).
/// Flushes subnormals (`0 < |x| < 2^-126`) to `copysign(0.0, x)`; leaves `+-0`, normals, `+-inf`,
/// and NaN bit-identical.
pub inline fn ftzF32(v: f32) f32 {
    const bits: u32 = @bitCast(v);
    if ((bits & 0x7FFF_FFFF) < 0x0080_0000) {
        return @bitCast(bits & 0x8000_0000);
    }
    return v;
}

/// FP32 multiply with DAZ on inputs and FTZ on the product (matches Apple GPU Metal FP32 mul).
pub inline fn ftzMulF32(a: f32, b: f32) f32 {
    return ftzF32(ftzF32(a) * ftzF32(b));
}

pub inline fn e8m0Scale(amax: f32, max_code_val: f32) f32 {
    return decodeE8M0(chooseE8M0(amax, max_code_val));
}

/// IEEE-754 binary32 -> binary16 conversion: preserves NaN, +-inf, -0.0, subnormals,
/// and overflows |v| > 65504 to +-inf. Single owner for dense F16 weight/tensor storage.
pub inline fn f32ToF16Bits(v: f32) u16 {
    const h: f16 = @floatCast(v);
    return @bitCast(h);
}

pub fn bitsToF16(bits: u16) f32 {
    const h: f16 = @bitCast(bits);
    return @floatCast(h);
}

/// Finite-only f16 block-scale encoder (GGUF / AWQ / NF4 scale factors):
/// maps non-finite inputs (NaN, +-inf) to 0.0 (0x0000) and clamps finite |v| > 65504 to +-65504.
pub fn f16ScaleToBits(v: f32) u16 {
    if (!std.math.isFinite(v)) return 0;
    const h: f16 = @floatCast(std.math.clamp(v, -65504.0, 65504.0));
    return @bitCast(h);
}

/// Finite-only f16 block-scale rounding helper (`roundScaleToF16(v) == bitsToF16(f16ScaleToBits(v))`).
pub inline fn roundScaleToF16(v: f32) f32 {
    return bitsToF16(f16ScaleToBits(v));
}

pub inline fn roundToBf16(v: f32) f32 {
    if (!std.math.isFinite(v)) return 0.0;
    return bf16ToF32(f32ToBf16(v));
}

pub fn writeU16LE(dst: []u8, v: u16) void {
    std.mem.writeInt(u16, dst[0..2], v, .little);
}

pub fn readU16LE(src: []const u8) u16 {
    return std.mem.readInt(u16, src[0..2], .little);
}

pub fn writeF32LE(dst: []u8, v: f32) void {
    std.mem.writeInt(u32, dst[0..4], @bitCast(v), .little);
}

pub fn readF32LE(src: []const u8) f32 {
    return @bitCast(std.mem.readInt(u32, src[0..4], .little));
}

pub fn pack6BitArray(vals: []const u8, out_bytes: []u8) void {
    std.debug.assert(vals.len % 4 == 0 and out_bytes.len >= (vals.len / 4) * 3);
    var i: usize = 0;
    var o: usize = 0;
    while (i + 4 <= vals.len) : ({
        i += 4;
        o += 3;
    }) {
        const w: u32 = (@as(u32, vals[i] & 0x3F)) |
            (@as(u32, vals[i + 1] & 0x3F) << 6) |
            (@as(u32, vals[i + 2] & 0x3F) << 12) |
            (@as(u32, vals[i + 3] & 0x3F) << 18);
        out_bytes[o + 0] = @intCast(w & 0xFF);
        out_bytes[o + 1] = @intCast((w >> 8) & 0xFF);
        out_bytes[o + 2] = @intCast((w >> 16) & 0xFF);
    }
}

pub fn unpack6BitArray(in_bytes: []const u8, vals: []u8) void {
    std.debug.assert(vals.len % 4 == 0 and in_bytes.len >= (vals.len / 4) * 3);
    var i: usize = 0;
    var o: usize = 0;
    while (i + 4 <= vals.len) : ({
        i += 4;
        o += 3;
    }) {
        const w: u32 = @as(u32, in_bytes[o + 0]) |
            (@as(u32, in_bytes[o + 1]) << 8) |
            (@as(u32, in_bytes[o + 2]) << 16);
        vals[i + 0] = @intCast(w & 0x3F);
        vals[i + 1] = @intCast((w >> 6) & 0x3F);
        vals[i + 2] = @intCast((w >> 12) & 0x3F);
        vals[i + 3] = @intCast((w >> 18) & 0x3F);
    }
}
