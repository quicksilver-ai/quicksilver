//! HINT Hadamard-rotated block codecs (`hint8_h256`, `hint4l_g16_h256`, `hint4m_g32_h256`),
//! aligned byte-for-byte with served TurboNAX (`SplitMix64` sign-flip + orthonormal `FWHT-256`
//! + non-uniform `HINT4_LUT_G16` / `HINT4_LUT_G32` 16x16 tables and 4-bit per-group moduli).

const std = @import("std");
const common = @import("common.zig");
const hadamard = @import("../transforms/hadamard.zig");

pub const HINT_LAYOUT: common.CodecLayout = .{
    .group_size = 256,
    .scale_dtype = .f32,
    .zero_point = .symmetric,
    .transform = .fwht_256,
};

/// Exact SplitMix64 sign bit (`0 => +1.0`, `1 => -1.0`) matching served TurboNAX `TNX_SPLITMIX_SIGN`.
pub inline fn splitmixSign(k: u64) f32 {
    var z: u64 = k +% 0x9E3779B97F4A7C15;
    z = (z ^ (z >> 30)) *% 0xBF58476D1CE4E5B9;
    z = (z ^ (z >> 27)) *% 0x94D049BB133111EB;
    z = z ^ (z >> 31);
    return if ((z & 1) == 0) 1.0 else -1.0;
}

/// Exact served TurboNAX `HINT4_LUT_G16` table (`16` moduli x `16` 4-bit levels in `[-127, 127]`).
pub const HINT4_LUT_G16 = [16][16]i8{
    .{ -36, -27, -21, -16, -12, -9, -5, -2, 2, 5, 9, 12, 16, 21, 27, 36 },
    .{ -42, -32, -25, -19, -14, -10, -6, -2, 2, 6, 10, 14, 19, 25, 32, 42 },
    .{ -48, -36, -28, -22, -16, -11, -7, -2, 2, 7, 11, 16, 22, 28, 36, 48 },
    .{ -54, -41, -32, -25, -19, -13, -8, -3, 3, 8, 13, 19, 25, 32, 41, 54 },
    .{ -60, -45, -35, -28, -21, -14, -9, -3, 3, 9, 14, 21, 28, 35, 45, 60 },
    .{ -66, -50, -39, -30, -23, -16, -9, -3, 3, 9, 16, 23, 30, 39, 50, 66 },
    .{ -72, -55, -43, -33, -25, -17, -10, -3, 3, 10, 17, 25, 33, 43, 55, 72 },
    .{ -78, -59, -46, -36, -27, -19, -11, -4, 4, 11, 19, 27, 36, 46, 59, 78 },
    .{ -83, -64, -50, -39, -29, -20, -12, -4, 4, 12, 20, 29, 39, 50, 64, 83 },
    .{ -90, -68, -54, -42, -31, -22, -13, -4, 4, 13, 22, 31, 42, 54, 68, 90 },
    .{ -100, -71, -57, -44, -33, -23, -14, -5, 5, 14, 23, 33, 44, 57, 71, 100 },
    .{ -94, -78, -61, -47, -35, -25, -15, -5, 5, 15, 25, 35, 47, 61, 78, 94 },
    .{ -110, -76, -64, -50, -37, -26, -15, -5, 5, 15, 26, 37, 50, 64, 76, 110 },
    .{ -104, -84, -68, -53, -40, -28, -16, -5, 5, 16, 28, 40, 53, 68, 84, 104 },
    .{ -117, -88, -73, -56, -42, -29, -17, -6, 6, 17, 29, 42, 56, 73, 88, 117 },
    .{ -127, -91, -75, -58, -44, -31, -18, -6, 6, 18, 31, 44, 58, 75, 91, 127 },
};

/// Exact served TurboNAX `HINT4_LUT_G32` table (`16` moduli x `16` 4-bit levels in `[-127, 127]`).
pub const HINT4_LUT_G32 = [16][16]i8{
    .{ -56, -42, -33, -26, -19, -13, -8, -3, 3, 8, 13, 19, 26, 33, 42, 56 },
    .{ -61, -46, -36, -28, -21, -15, -9, -3, 3, 9, 15, 21, 28, 36, 46, 61 },
    .{ -65, -49, -39, -30, -23, -16, -9, -3, 3, 9, 16, 23, 30, 39, 49, 65 },
    .{ -70, -53, -42, -32, -24, -17, -10, -3, 3, 10, 17, 24, 32, 42, 53, 70 },
    .{ -74, -57, -44, -34, -26, -18, -11, -4, 4, 11, 18, 26, 34, 44, 57, 74 },
    .{ -80, -60, -47, -37, -27, -19, -11, -4, 4, 11, 19, 27, 37, 47, 60, 80 },
    .{ -82, -64, -50, -39, -29, -20, -12, -4, 4, 12, 20, 29, 39, 50, 64, 82 },
    .{ -89, -67, -53, -41, -31, -21, -13, -4, 4, 13, 21, 31, 41, 53, 67, 89 },
    .{ -92, -71, -56, -43, -32, -23, -13, -4, 4, 13, 23, 32, 43, 56, 71, 92 },
    .{ -98, -75, -58, -45, -34, -24, -14, -5, 5, 14, 24, 34, 45, 58, 75, 98 },
    .{ -103, -78, -61, -47, -36, -25, -15, -5, 5, 15, 25, 36, 47, 61, 78, 103 },
    .{ -108, -82, -64, -50, -37, -26, -15, -5, 5, 15, 26, 37, 50, 64, 82, 108 },
    .{ -111, -88, -67, -52, -39, -27, -16, -5, 5, 16, 27, 39, 52, 67, 88, 111 },
    .{ -127, -83, -68, -54, -41, -28, -17, -6, 6, 17, 28, 41, 54, 68, 83, 127 },
    .{ -116, -92, -72, -56, -42, -29, -17, -6, 6, 17, 29, 42, 56, 72, 92, 116 },
    .{ -127, -97, -73, -58, -44, -31, -18, -6, 6, 18, 31, 44, 58, 73, 97, 127 },
};

pub fn encodeLut16(table: *const [16]i8, scaled: f32) u4 {
    var best_idx: u4 = 0;
    var best_err: f32 = std.math.inf(f32);
    for (table.*, 0..) |lvl, idx| {
        const d = scaled - @as(f32, @floatFromInt(lvl));
        const err = d * d;
        if (err < best_err) {
            best_err = err;
            best_idx = @intCast(idx);
        }
    }
    return best_idx;
}

pub fn selectBestModulus(comptime lut: [16][16]i8, group: []const f32, inv_scale: f32) u4 {
    var best_m: u4 = 0;
    var best_err: f64 = std.math.inf(f64);
    for (0..16) |m| {
        var total_err: f64 = 0.0;
        for (group) |val| {
            const scaled = val * inv_scale;
            const nib = encodeLut16(&lut[m], scaled);
            const diff: f64 = @as(f64, scaled) - @as(f64, @floatFromInt(lut[m][nib]));
            total_err += diff * diff;
        }
        if (total_err < best_err) {
            best_err = total_err;
            best_m = @intCast(m);
        }
    }
    return best_m;
}

pub const Hint8Block = struct {
    q: [256]i8,
    scale: f32,
};

/// Signs and rotates one block. `k_base` is the column of its first value.
fn rotateBlock(src: *const [256]f32, k_base: u64) [256]f32 {
    var rot: [256]f32 = undefined;
    for (0..256) |i| {
        const v = if (std.math.isFinite(src[i])) src[i] else 0.0;
        rot[i] = v * splitmixSign(k_base + @as(u64, @intCast(i)));
    }
    hadamard.fwht256(&rot);
    return rot;
}

fn blockScale(rot: *const [256]f32) f32 {
    const amax = common.finiteAmax(rot);
    return if (amax > 0.0) amax / 127.0 else 0.0;
}

/// Packs rotated values with a given scale.
pub fn packHint8(rot: *const [256]f32, scale: f32) Hint8Block {
    var q: [256]i8 = @splat(0);
    if (scale > 0.0) {
        for (0..256) |i| {
            q[i] = @intFromFloat(common.safeDivRoundClamp(rot[i], scale, -127.0, 127.0));
        }
    }
    return .{ .q = q, .scale = scale };
}

pub fn quantizeHint8H256WithOffset(src: *const [256]f32, k_base: u64) Hint8Block {
    const rot = rotateBlock(src, k_base);
    return packHint8(&rot, blockScale(&rot));
}

pub fn quantizeHint8H256(src: *const [256]f32) Hint8Block {
    return quantizeHint8H256WithOffset(src, 0);
}

pub fn dequantizeHint8H256WithOffset(blk: Hint8Block, k_base: u64, dst: *[256]f32) void {
    for (0..256) |i| dst[i] = @as(f32, @floatFromInt(blk.q[i])) * blk.scale;
    hadamard.fwht256(dst);
    for (0..256) |i| dst[i] *= splitmixSign(k_base + @as(u64, @intCast(i)));
}

pub fn dequantizeHint8H256(blk: Hint8Block, dst: *[256]f32) void {
    dequantizeHint8H256WithOffset(blk, 0, dst);
}

pub const Hint4lBlock = struct {
    q_bytes: [128]u8,
    mscales: [16]u8, // 4-bit modulus indices (0..15) indexing HINT4_LUT_G16
    super_scale: f32,
};

/// Packs rotated values with a given scale and table row of each group.
pub fn packHint4l(rot: *const [256]f32, super_scale: f32, lut_rows: *const [16]u4) Hint4lBlock {
    var out: Hint4lBlock = .{ .q_bytes = @splat(0x77), .mscales = @splat(0), .super_scale = super_scale };
    const inv_scale = common.safeInvScale(super_scale);
    if (!(inv_scale > 0.0)) return out;
    for (0..16) |g| {
        const grp = rot[g * 16 .. (g + 1) * 16];
        const m = lut_rows[g];
        out.mscales[g] = m;
        for (0..8) |pair| {
            const n0: u8 = encodeLut16(&HINT4_LUT_G16[m], grp[pair * 2] * inv_scale);
            const n1: u8 = encodeLut16(&HINT4_LUT_G16[m], grp[pair * 2 + 1] * inv_scale);
            out.q_bytes[g * 8 + pair] = (n0 & 0xF) | ((n1 & 0xF) << 4);
        }
    }
    return out;
}

pub fn quantizeHint4lG16H256WithOffset(src: *const [256]f32, k_base: u64) Hint4lBlock {
    const rot = rotateBlock(src, k_base);
    const scale = blockScale(&rot);
    const inv_scale = common.safeInvScale(scale);
    var rows: [16]u4 = @splat(0);
    if (inv_scale > 0.0) {
        for (&rows, 0..) |*row, g| row.* = selectBestModulus(HINT4_LUT_G16, rot[g * 16 .. (g + 1) * 16], inv_scale);
    }
    return packHint4l(&rot, scale, &rows);
}

pub fn quantizeHint4lG16H256(src: *const [256]f32) Hint4lBlock {
    return quantizeHint4lG16H256WithOffset(src, 0);
}

pub fn dequantizeHint4lG16H256WithOffset(blk: Hint4lBlock, k_base: u64, dst: *[256]f32) void {
    for (0..16) |g| {
        const m: usize = blk.mscales[g] & 0xF;
        for (0..8) |pair| {
            const b = blk.q_bytes[g * 8 + pair];
            const q0 = HINT4_LUT_G16[m][b & 0xF];
            const q1 = HINT4_LUT_G16[m][(b >> 4) & 0xF];
            dst[g * 16 + pair * 2] = @as(f32, @floatFromInt(q0)) * blk.super_scale;
            dst[g * 16 + pair * 2 + 1] = @as(f32, @floatFromInt(q1)) * blk.super_scale;
        }
    }
    hadamard.fwht256(dst);
    for (0..256) |i| dst[i] *= splitmixSign(k_base + @as(u64, @intCast(i)));
}

pub fn dequantizeHint4lG16H256(blk: Hint4lBlock, dst: *[256]f32) void {
    dequantizeHint4lG16H256WithOffset(blk, 0, dst);
}

pub const Hint4mBlock = struct {
    q_bytes: [128]u8,
    mscales: [8]u8, // 4-bit modulus indices (0..15) indexing HINT4_LUT_G32
    super_scale: f32,
};

/// Packs rotated values with a given scale and table row of each group.
pub fn packHint4m(rot: *const [256]f32, super_scale: f32, lut_rows: *const [8]u4) Hint4mBlock {
    var out: Hint4mBlock = .{ .q_bytes = @splat(0x77), .mscales = @splat(0), .super_scale = super_scale };
    const inv_scale = common.safeInvScale(super_scale);
    if (!(inv_scale > 0.0)) return out;
    for (0..8) |g| {
        const grp = rot[g * 32 .. (g + 1) * 32];
        const m = lut_rows[g];
        out.mscales[g] = m;
        for (0..16) |pair| {
            const n0: u8 = encodeLut16(&HINT4_LUT_G32[m], grp[pair * 2] * inv_scale);
            const n1: u8 = encodeLut16(&HINT4_LUT_G32[m], grp[pair * 2 + 1] * inv_scale);
            out.q_bytes[g * 16 + pair] = (n0 & 0xF) | ((n1 & 0xF) << 4);
        }
    }
    return out;
}

pub fn quantizeHint4mG32H256WithOffset(src: *const [256]f32, k_base: u64) Hint4mBlock {
    const rot = rotateBlock(src, k_base);
    const scale = blockScale(&rot);
    const inv_scale = common.safeInvScale(scale);
    var rows: [8]u4 = @splat(0);
    if (inv_scale > 0.0) {
        for (&rows, 0..) |*row, g| row.* = selectBestModulus(HINT4_LUT_G32, rot[g * 32 .. (g + 1) * 32], inv_scale);
    }
    return packHint4m(&rot, scale, &rows);
}

pub fn quantizeHint4mG32H256(src: *const [256]f32) Hint4mBlock {
    return quantizeHint4mG32H256WithOffset(src, 0);
}

pub fn dequantizeHint4mG32H256WithOffset(blk: Hint4mBlock, k_base: u64, dst: *[256]f32) void {
    for (0..8) |g| {
        const m: usize = blk.mscales[g] & 0xF;
        for (0..16) |pair| {
            const b = blk.q_bytes[g * 16 + pair];
            const q0 = HINT4_LUT_G32[m][b & 0xF];
            const q1 = HINT4_LUT_G32[m][(b >> 4) & 0xF];
            dst[g * 32 + pair * 2] = @as(f32, @floatFromInt(q0)) * blk.super_scale;
            dst[g * 32 + pair * 2 + 1] = @as(f32, @floatFromInt(q1)) * blk.super_scale;
        }
    }
    hadamard.fwht256(dst);
    for (0..256) |i| dst[i] *= splitmixSign(k_base + @as(u64, @intCast(i)));
}

pub fn dequantizeHint4mG32H256(blk: Hint4mBlock, dst: *[256]f32) void {
    dequantizeHint4mG32H256WithOffset(blk, 0, dst);
}
