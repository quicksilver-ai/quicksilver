//! BitNet b1.58 ternary (`bitnet_i2_s`) CPU reference codec.

const std = @import("std");
const common = @import("common.zig");

pub const LAYOUT: common.CodecLayout = .{
    .group_size = 256,
    .scale_dtype = .f32,
    .zero_point = .symmetric,
    .transform = .none,
};

/// BitNet b1.58 ternary (`{-1, 0, +1}` encoded as `{0, 1, 2}` in 2-bit slots + F32 absmean `gamma`).
pub const BitNetI2SBlock = struct {
    packed_bytes: [64]u8,
    gamma: f32,
};

pub fn quantizeBitNetI2S(src: *const [256]f32) BitNetI2SBlock {
    var sum_abs: f64 = 0.0;
    for (src) |v| {
        if (std.math.isFinite(v)) sum_abs += @abs(v);
    }
    const gamma: f32 = @floatCast(sum_abs / 256.0);
    var out: BitNetI2SBlock = .{ .packed_bytes = @splat(0), .gamma = gamma };
    for (0..256) |i| {
        const t: i32 = @intFromFloat(common.safeDivRoundClamp(src[i], gamma, -1.0, 1.0));
        const code: u8 = @intCast(t + 1);
        out.packed_bytes[i >> 2] |= (code & 0x3) << @intCast((i & 3) * 2);
    }
    return out;
}

pub fn dequantizeBitNetI2S(blk: BitNetI2SBlock, dst: *[256]f32) void {
    for (0..256) |i| {
        const code: u8 = (blk.packed_bytes[i >> 2] >> @intCast((i & 3) * 2)) & 0x3;
        const t: i32 = if (code <= 2) @as(i32, code) - 1 else 0;
        dst[i] = @as(f32, @floatFromInt(t)) * blk.gamma;
    }
}
