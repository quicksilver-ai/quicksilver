//! AWQ / GPTQ asymmetric integer block CPU reference codecs (`awq_int4_g128`).

const std = @import("std");
const common = @import("common.zig");

pub const LAYOUT: common.CodecLayout = .{
    .group_size = 128,
    .scale_dtype = .f16,
    .zero_point = .affine,
    .transform = .none,
};

pub const AwqInt4G128Block = struct {
    packed_bytes: [64]u8,
    scale_f16: u16,
    zero_point: u8,
};

pub fn quantizeAwqInt4G128(src: *const [128]f32) AwqInt4G128Block {
    const mm = common.finiteMinMax(src);
    const adj_lo = @min(mm.lo, 0.0);
    const adj_hi = @max(mm.hi, 0.0);
    const span = adj_hi - adj_lo;
    const s_bits = common.f16ScaleToBits(if (span > 0.0) span / 15.0 else 0.0);
    const eff_s = common.bitsToF16(s_bits);
    const zp: u8 = @intFromFloat(common.safeDivRoundClamp(-adj_lo, eff_s, 0.0, 15.0));
    const zp_f: f32 = @floatFromInt(zp);

    var out: AwqInt4G128Block = .{ .packed_bytes = @splat(0), .scale_f16 = s_bits, .zero_point = zp };
    for (0..64) |i| {
        const v0 = if (std.math.isFinite(src[i * 2])) src[i * 2] else 0.0;
        const v1 = if (std.math.isFinite(src[i * 2 + 1])) src[i * 2 + 1] else 0.0;
        const r0 = if (eff_s > 0.0) v0 / eff_s + zp_f else zp_f;
        const r1 = if (eff_s > 0.0) v1 / eff_s + zp_f else zp_f;
        const q0: u8 = @intFromFloat(common.safeRoundClamp(r0, 0.0, 15.0));
        const q1: u8 = @intFromFloat(common.safeRoundClamp(r1, 0.0, 15.0));
        out.packed_bytes[i] = (q0 & 0xF) | ((q1 & 0xF) << 4);
    }
    return out;
}

pub fn dequantizeAwqInt4G128(blk: AwqInt4G128Block, dst: *[128]f32) void {
    const s = common.bitsToF16(blk.scale_f16);
    const zp: i32 = blk.zero_point & 0xF;
    for (0..64) |i| {
        const b = blk.packed_bytes[i];
        dst[i * 2] = @as(f32, @floatFromInt(@as(i32, b & 0xF) - zp)) * s;
        dst[i * 2 + 1] = @as(f32, @floatFromInt(@as(i32, (b >> 4) & 0xF) - zp)) * s;
    }
}
