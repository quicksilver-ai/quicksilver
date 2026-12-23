//! OCP Microscaling (`mxfp8_e4m3`, `mxfp6_e3m2`, `mxfp4`) and Blackwell `nvfp4` CPU reference codecs.

const std = @import("std");
const registry = @import("../registry.zig");
const common = @import("common.zig");
const float_fp8 = @import("float_fp8.zig");

pub const E2M1_LUT = [16]f32{
    0.0,  0.5,  1.0,  1.5,  2.0,  3.0,  4.0,  6.0,
    -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
};

pub fn encodeE2M1(val: f32) u4 {
    if (std.math.isNan(val)) return 0x7;
    const sign: u4 = if (std.math.signbit(val)) 8 else 0;
    const a = @abs(val);
    // Round-to-nearest-even at midpoints (matches MLX `fp4.h:7-34` and `qs_fmt_f32_to_e2m1`):
    // even codes (0, 2, 4, 6) absorb exact ties; odd codes (1, 3, 5) yield to even.
    const mag: u4 = if (a <= 0.25)
        0
    else if (a < 0.75)
        1
    else if (a <= 1.25)
        2
    else if (a < 1.75)
        3
    else if (a <= 2.5)
        4
    else if (a < 3.5)
        5
    else if (a <= 5.0)
        6
    else
        7;
    return sign | mag;
}

pub const Mxfp8Block = struct {
    q: [32]u8,
    e8m0: u8,
};

pub fn quantizeMxfp8(src: *const [32]f32) Mxfp8Block {
    const amax = common.finiteAmax(src);
    const e8m0 = common.chooseE8M0(amax, 448.0);
    const inv_scale = std.math.ldexp(@as(f32, 1.0), -(@as(i32, e8m0) - 127));
    var q: [32]u8 = undefined;
    for (0..32) |i| {
        const v = if (std.math.isFinite(src[i])) src[i] * inv_scale else 0.0;
        q[i] = float_fp8.encodeFp8E4M3(v);
    }
    return .{ .q = q, .e8m0 = e8m0 };
}

pub fn dequantizeMxfp8(blk: Mxfp8Block, dst: *[32]f32) void {
    const scale = common.decodeE8M0(blk.e8m0);
    for (0..32) |i| dst[i] = float_fp8.decodeFp8E4M3(blk.q[i]) * scale;
}

pub const Mxfp6Block = struct {
    /// 32 x 6-bit E3M2 codes packed into 24 bytes (4 codes per 3 bytes).
    packed_bytes: [24]u8,
    e8m0: u8,
};

pub fn quantizeMxfp6(src: *const [32]f32) Mxfp6Block {
    const amax = common.finiteAmax(src);
    const e8m0 = common.chooseE8M0(amax, 28.0);
    const inv_scale = std.math.ldexp(@as(f32, 1.0), -(@as(i32, e8m0) - 127));
    var out: Mxfp6Block = .{ .packed_bytes = @splat(0), .e8m0 = e8m0 };
    for (0..8) |g| {
        const c0: u32 = float_fp8.encodeFp6E3M2(if (std.math.isFinite(src[g * 4 + 0])) src[g * 4 + 0] * inv_scale else 0.0);
        const c1: u32 = float_fp8.encodeFp6E3M2(if (std.math.isFinite(src[g * 4 + 1])) src[g * 4 + 1] * inv_scale else 0.0);
        const c2: u32 = float_fp8.encodeFp6E3M2(if (std.math.isFinite(src[g * 4 + 2])) src[g * 4 + 2] * inv_scale else 0.0);
        const c3: u32 = float_fp8.encodeFp6E3M2(if (std.math.isFinite(src[g * 4 + 3])) src[g * 4 + 3] * inv_scale else 0.0);
        const w: u32 = c0 | (c1 << 6) | (c2 << 12) | (c3 << 18);
        out.packed_bytes[g * 3 + 0] = @intCast(w & 0xFF);
        out.packed_bytes[g * 3 + 1] = @intCast((w >> 8) & 0xFF);
        out.packed_bytes[g * 3 + 2] = @intCast((w >> 16) & 0xFF);
    }
    return out;
}

pub fn dequantizeMxfp6(blk: Mxfp6Block, dst: *[32]f32) void {
    const scale = common.decodeE8M0(blk.e8m0);
    for (0..8) |g| {
        const w: u32 = @as(u32, blk.packed_bytes[g * 3 + 0]) |
            (@as(u32, blk.packed_bytes[g * 3 + 1]) << 8) |
            (@as(u32, blk.packed_bytes[g * 3 + 2]) << 16);
        dst[g * 4 + 0] = float_fp8.decodeFp6E3M2(@intCast(w & 0x3F)) * scale;
        dst[g * 4 + 1] = float_fp8.decodeFp6E3M2(@intCast((w >> 6) & 0x3F)) * scale;
        dst[g * 4 + 2] = float_fp8.decodeFp6E3M2(@intCast((w >> 12) & 0x3F)) * scale;
        dst[g * 4 + 3] = float_fp8.decodeFp6E3M2(@intCast((w >> 18) & 0x3F)) * scale;
    }
}

pub const Mxfp4Block = struct {
    packed_bytes: [16]u8,
    e8m0: u8,
};

pub const MXFP_LAYOUT: common.CodecLayout = .{
    .group_size = 32,
    .scale_dtype = .e8m0,
    .zero_point = .none,
    .transform = .none,
};

pub const SPLIT_RULE: common.SplitLayoutSpec = .{
    .group_size = .{ .fixed = MXFP_LAYOUT.group_size },
    .block_m = .{ .fixed = 1 },
    .scale_layout = .per_group,
    .scale_dtype = .{ .fixed = MXFP_LAYOUT.scale_dtype },
    .zero_point = MXFP_LAYOUT.zero_point,
    .transform = MXFP_LAYOUT.transform,
};

pub const NVFP4_LAYOUT: common.CodecLayout = .{
    .group_size = 256,
    .scale_dtype = .fp8_e4m3,
    .zero_point = .none,
    .transform = .none,
};

/// Packed data-payload bytes per 32-element OCP MXFP block (excluding the 1-byte E8M0 scale).
/// Returns `null` for non-OCP-MXFP formats.
pub fn mxfpDataBytesPerBlock(fmt: registry.QuantFormat) ?usize {
    return switch (fmt) {
        .mxfp8_e4m3 => @sizeOf(@FieldType(Mxfp8Block, "q")),
        .mxfp6_e3m2 => @sizeOf(@FieldType(Mxfp6Block, "packed_bytes")),
        .mxfp4 => @sizeOf(@FieldType(Mxfp4Block, "packed_bytes")),
        else => null,
    };
}

pub fn quantizeMxfp4(src: *const [32]f32) Mxfp4Block {
    const amax = common.finiteAmax(src);
    const exp_biased = common.chooseE8M0(amax, 6.0);
    const inv_scale = std.math.ldexp(@as(f32, 1.0), -(@as(i32, exp_biased) - 127));
    var out: Mxfp4Block = .{ .packed_bytes = @splat(0), .e8m0 = exp_biased };
    for (0..16) |i| {
        const c0: u8 = encodeE2M1(if (std.math.isFinite(src[i * 2])) src[i * 2] * inv_scale else 0.0);
        const c1: u8 = encodeE2M1(if (std.math.isFinite(src[i * 2 + 1])) src[i * 2 + 1] * inv_scale else 0.0);
        out.packed_bytes[i] = c0 | (c1 << 4);
    }
    return out;
}

pub fn dequantizeMxfp4(blk: Mxfp4Block, dst: *[32]f32) void {
    const scale = common.decodeE8M0(blk.e8m0);
    for (0..16) |i| {
        const b = blk.packed_bytes[i];
        dst[i * 2] = E2M1_LUT[b & 0xF] * scale;
        dst[i * 2 + 1] = E2M1_LUT[(b >> 4) & 0xF] * scale;
    }
}

/// NVIDIA Blackwell NVFP4 super-block (256 weights = 16 micro-blocks of 16x E2M1 + FP8 E4M3 micro-scales + F32 global scale).
pub const Nvfp4Block = struct {
    packed_bytes: [128]u8,
    mscales_e4m3: [16]u8,
    super_scale: f32,
};

pub fn quantizeNvfp4(src: *const [256]f32) Nvfp4Block {
    var g_amax: [16]f32 = @splat(0.0);
    var max_g: f32 = 0.0;
    for (0..16) |g| {
        const am = common.finiteAmax(src[g * 16 .. (g + 1) * 16]);
        g_amax[g] = am;
        max_g = @max(max_g, am);
    }
    const raw_super: f32 = if (max_g > 0.0) max_g / (6.0 * 448.0) else 0.0;
    const inv_super = common.safeInvScale(raw_super);
    const super_scale: f32 = if (inv_super > 0.0) raw_super else 0.0;

    var out: Nvfp4Block = .{
        .packed_bytes = @splat(0),
        .mscales_e4m3 = @splat(0),
        .super_scale = super_scale,
    };
    if (super_scale == 0.0) return out;
    for (0..16) |g| {
        const ideal_ms = (g_amax[g] / 6.0) * inv_super;
        const ms_bits = float_fp8.encodeFp8E4M3(if (std.math.isFinite(ideal_ms)) ideal_ms else 0.0);
        out.mscales_e4m3[g] = ms_bits;
        const eff_s = float_fp8.decodeFp8E4M3(ms_bits) * super_scale;
        const inv_s = common.safeInvScale(eff_s);
        for (0..8) |p| {
            const v0 = src[g * 16 + p * 2];
            const v1 = src[g * 16 + p * 2 + 1];
            const c0: u8 = encodeE2M1(if (std.math.isFinite(v0)) v0 * inv_s else 0.0);
            const c1: u8 = encodeE2M1(if (std.math.isFinite(v1)) v1 * inv_s else 0.0);
            out.packed_bytes[g * 8 + p] = c0 | (c1 << 4);
        }
    }
    return out;
}

pub fn dequantizeNvfp4(blk: Nvfp4Block, dst: *[256]f32) void {
    for (0..16) |g| {
        const eff_s = float_fp8.decodeFp8E4M3(blk.mscales_e4m3[g]) * blk.super_scale;
        for (0..8) |p| {
            const b = blk.packed_bytes[g * 8 + p];
            dst[g * 16 + p * 2] = E2M1_LUT[b & 0xF] * eff_s;
            dst[g * 16 + p * 2 + 1] = E2M1_LUT[(b >> 4) & 0xF] * eff_s;
        }
    }
}
