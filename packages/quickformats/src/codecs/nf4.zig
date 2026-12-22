//! QLoRA / bitsandbytes NormalFloat4 (`nf4_g64`) CPU reference codec.

const std = @import("std");
const common = @import("common.zig");

pub const LAYOUT: common.CodecLayout = .{
    .group_size = 64,
    .scale_dtype = .f16,
    .zero_point = .symmetric,
    .transform = .none,
};

/// Exact bitsandbytes / QLoRA 16-level NormalFloat4 (NF4) codebook.
pub const NF4_LUT = [16]f32{
    -1.0,
    -0.6961928009986877,
    -0.5250730514526367,
    -0.39491748809814453,
    -0.28444138169288635,
    -0.18477343022823334,
    -0.09105003625154495,
    0.0,
    0.07958029955625534,
    0.16093020141124725,
    0.24611230194568634,
    0.33791524171829224,
    0.44070982933044434,
    0.5626170039176941,
    0.7229568362236023,
    1.0,
};

pub fn encodeNf4(norm_v: f32) u4 {
    if (!std.math.isFinite(norm_v)) return 7;
    var best_i: u4 = 0;
    var best_err: f32 = std.math.inf(f32);
    for (NF4_LUT, 0..) |lvl, i| {
        const e = @abs(norm_v - lvl);
        if (e < best_err) {
            best_err = e;
            best_i = @intCast(i);
        }
    }
    return best_i;
}

pub const Nf4Block = struct {
    packed_bytes: [32]u8,
    absmax_f16: u16,
};

pub fn quantizeNf4G64(src: *const [64]f32) Nf4Block {
    const amax = common.finiteAmax(src);
    const am_bits = common.f16ScaleToBits(amax);
    const eff_am = common.bitsToF16(am_bits);
    const inv = common.safeInvScale(eff_am);
    var out: Nf4Block = .{ .packed_bytes = @splat(0), .absmax_f16 = am_bits };
    for (0..32) |i| {
        const v0 = if (std.math.isFinite(src[i * 2])) src[i * 2] * inv else 0.0;
        const v1 = if (std.math.isFinite(src[i * 2 + 1])) src[i * 2 + 1] * inv else 0.0;
        const q0: u8 = encodeNf4(v0);
        const q1: u8 = encodeNf4(v1);
        out.packed_bytes[i] = q0 | (q1 << 4);
    }
    return out;
}

pub fn dequantizeNf4G64(blk: Nf4Block, dst: *[64]f32) void {
    const am = common.bitsToF16(blk.absmax_f16);
    for (0..32) |i| {
        const b = blk.packed_bytes[i];
        dst[i * 2] = NF4_LUT[b & 0xF] * am;
        dst[i * 2 + 1] = NF4_LUT[(b >> 4) & 0xF] * am;
    }
}
