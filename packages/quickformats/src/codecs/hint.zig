//! HINT Hadamard-rotated block codecs (`hint8_h256`, `hint4l_g16_h256`, `hint4m_g32_h256`).

const std = @import("std");
const common = @import("common.zig");
const hadamard = @import("../transforms/hadamard.zig");

pub const HINT_LAYOUT: common.CodecLayout = .{
    .group_size = 256,
    .scale_dtype = .f32,
    .zero_point = .symmetric,
    .transform = .fwht_256,
};

pub const Hint8Block = struct {
    q: [256]i8,
    scale: f32,
};

pub fn quantizeHint8H256(src: *const [256]f32) Hint8Block {
    var rot: [256]f32 = undefined;
    for (0..256) |i| rot[i] = if (std.math.isFinite(src[i])) src[i] else 0.0;
    hadamard.fwht256(&rot);
    const amax = common.finiteAmax(&rot);
    const scale: f32 = if (amax > 0.0) amax / 127.0 else 0.0;
    var q: [256]i8 = @splat(0);
    if (scale > 0.0) {
        for (0..256) |i| {
            q[i] = @intFromFloat(common.safeDivRoundClamp(rot[i], scale, -127.0, 127.0));
        }
    }
    return .{ .q = q, .scale = scale };
}

pub fn dequantizeHint8H256(blk: Hint8Block, dst: *[256]f32) void {
    for (0..256) |i| dst[i] = @as(f32, @floatFromInt(blk.q[i])) * blk.scale;
    hadamard.fwht256(dst);
}

pub const Hint4lBlock = struct {
    q_bytes: [128]u8,
    mscales: [16]u8,
    super_scale: f32,
};

pub fn quantizeHint4lG16H256(src: *const [256]f32) Hint4lBlock {
    var rot: [256]f32 = undefined;
    for (0..256) |i| rot[i] = if (std.math.isFinite(src[i])) src[i] else 0.0;
    hadamard.fwht256(&rot);
    var g_amax: [16]f32 = @splat(0.0);
    var max_g: f32 = 0.0;
    for (0..16) |g| {
        const am = common.finiteAmax(rot[g * 16 .. (g + 1) * 16]);
        g_amax[g] = am;
        max_g = @max(max_g, am);
    }
    const super_scale: f32 = if (max_g > 0.0) max_g / 7.0 else 0.0;
    var out: Hint4lBlock = .{ .q_bytes = @splat(0x88), .mscales = @splat(0), .super_scale = super_scale };
    if (!(super_scale > 0.0)) return out;
    for (0..16) |g| {
        const ms: u8 = @intFromFloat(common.safeDivRoundClamp((g_amax[g] / 7.0) * 63.0, super_scale, 0.0, 63.0));
        out.mscales[g] = ms;
        const eff_s = super_scale * (@as(f32, @floatFromInt(ms)) / 63.0);
        for (0..8) |pair| {
            const q0: i32 = @intFromFloat(common.safeDivRoundClamp(rot[g * 16 + pair * 2], eff_s, -7.0, 7.0));
            const q1: i32 = @intFromFloat(common.safeDivRoundClamp(rot[g * 16 + pair * 2 + 1], eff_s, -7.0, 7.0));
            const n0: u8 = @intCast(q0 + 8);
            const n1: u8 = @intCast(q1 + 8);
            out.q_bytes[g * 8 + pair] = (n0 & 0xF) | ((n1 & 0xF) << 4);
        }
    }
    return out;
}

pub fn dequantizeHint4lG16H256(blk: Hint4lBlock, dst: *[256]f32) void {
    for (0..16) |g| {
        const eff_s = blk.super_scale * (@as(f32, @floatFromInt(blk.mscales[g])) / 63.0);
        for (0..8) |pair| {
            const b = blk.q_bytes[g * 8 + pair];
            const q0: i32 = @as(i32, b & 0xF) - 8;
            const q1: i32 = @as(i32, (b >> 4) & 0xF) - 8;
            dst[g * 16 + pair * 2] = @as(f32, @floatFromInt(q0)) * eff_s;
            dst[g * 16 + pair * 2 + 1] = @as(f32, @floatFromInt(q1)) * eff_s;
        }
    }
    hadamard.fwht256(dst);
}

pub const Hint4mBlock = struct {
    q_bytes: [128]u8,
    mscales: [8]u8,
    super_scale: f32,
};

pub fn quantizeHint4mG32H256(src: *const [256]f32) Hint4mBlock {
    var rot: [256]f32 = undefined;
    for (0..256) |i| rot[i] = if (std.math.isFinite(src[i])) src[i] else 0.0;
    hadamard.fwht256(&rot);
    var g_amax: [8]f32 = @splat(0.0);
    var max_g: f32 = 0.0;
    for (0..8) |g| {
        const am = common.finiteAmax(rot[g * 32 .. (g + 1) * 32]);
        g_amax[g] = am;
        max_g = @max(max_g, am);
    }
    const super_scale: f32 = if (max_g > 0.0) max_g / 7.0 else 0.0;
    var out: Hint4mBlock = .{ .q_bytes = @splat(0x88), .mscales = @splat(0), .super_scale = super_scale };
    if (!(super_scale > 0.0)) return out;
    for (0..8) |g| {
        const ms: u8 = @intFromFloat(common.safeDivRoundClamp((g_amax[g] / 7.0) * 63.0, super_scale, 0.0, 63.0));
        out.mscales[g] = ms;
        const eff_s = super_scale * (@as(f32, @floatFromInt(ms)) / 63.0);
        for (0..16) |pair| {
            const q0: i32 = @intFromFloat(common.safeDivRoundClamp(rot[g * 32 + pair * 2], eff_s, -7.0, 7.0));
            const q1: i32 = @intFromFloat(common.safeDivRoundClamp(rot[g * 32 + pair * 2 + 1], eff_s, -7.0, 7.0));
            const n0: u8 = @intCast(q0 + 8);
            const n1: u8 = @intCast(q1 + 8);
            out.q_bytes[g * 16 + pair] = (n0 & 0xF) | ((n1 & 0xF) << 4);
        }
    }
    return out;
}

pub fn dequantizeHint4mG32H256(blk: Hint4mBlock, dst: *[256]f32) void {
    for (0..8) |g| {
        const eff_s = blk.super_scale * (@as(f32, @floatFromInt(blk.mscales[g])) / 63.0);
        for (0..16) |pair| {
            const b = blk.q_bytes[g * 16 + pair];
            const q0: i32 = @as(i32, b & 0xF) - 8;
            const q1: i32 = @as(i32, (b >> 4) & 0xF) - 8;
            dst[g * 32 + pair * 2] = @as(f32, @floatFromInt(q0)) * eff_s;
            dst[g * 32 + pair * 2 + 1] = @as(f32, @floatFromInt(q1)) * eff_s;
        }
    }
    hadamard.fwht256(dst);
}
