//! MLX Affine family CPU reference codecs (`mlx_q8_g64`, `q6_g64`, `q4_g64`, `q4_g32`, `q3_g64`, `q2_g64`).

const std = @import("std");
const registry = @import("../registry.zig");
const common = @import("common.zig");

const Allocator = std.mem.Allocator;

pub const MlxAffineSpec = struct {
    bits: u8,
    group_size: u32,
};

/// Single-owner MLX affine `(bits, group_size)` parameters for every MLX `QuantFormat`.
pub fn affineSpec(fmt: registry.QuantFormat) ?MlxAffineSpec {
    return switch (fmt) {
        .mlx_q8_g64 => .{ .bits = 8, .group_size = 64 },
        .mlx_q6_g64 => .{ .bits = 6, .group_size = 64 },
        .mlx_q4_g64 => .{ .bits = 4, .group_size = 64 },
        .mlx_q4_g32 => .{ .bits = 4, .group_size = 32 },
        .mlx_q3_g64 => .{ .bits = 3, .group_size = 64 },
        .mlx_q2_g64 => .{ .bits = 2, .group_size = 64 },
        else => null,
    };
}

/// Resolve an MLX affine `QuantFormat` from `(bits, group_size)` using `affineSpec`.
pub fn formatFromParams(bits: u32, group_size: u32) ?registry.QuantFormat {
    for (registry.QuantFormat.ALL) |qf| {
        if (affineSpec(qf)) |sp| {
            if (sp.bits == bits and sp.group_size == group_size) return qf;
        }
    }
    return null;
}

/// Interleaved layout metadata for MLX affine formats (reads `group_size` from `affineSpec`).
pub fn layout(fmt: registry.QuantFormat) ?common.CodecLayout {
    const sp = affineSpec(fmt) orelse return null;
    return .{
        .group_size = sp.group_size,
        .scale_dtype = .bf16,
        .zero_point = .affine,
        .transform = .none,
    };
}

pub const SPLIT_RULE: common.SplitLayoutSpec = .{
    .group_size = .format_block_size,
    .block_m = .{ .fixed = 1 },
    .scale_layout = .per_group,
    .scale_dtype = .{ .observed = &.{ .f32, .bf16, .f16 } },
    .zero_point = .affine,
    .transform = .none,
};

/// Quantize one MLX affine block for `fmt` using its `affineSpec`.
pub fn quantizeFormatBlock(comptime fmt: registry.QuantFormat, src: []const f32, out_bytes: []u8) void {
    const sp = comptime affineSpec(fmt) orelse @compileError("non-MLX QuantFormat");
    if (fmt == .mlx_q4_g64) {
        const blk = quantizeAffineQ4G64(src[0..64]);
        for (0..8) |w| std.mem.writeInt(u32, out_bytes[w * 4 .. (w + 1) * 4][0..4], blk.packed_u32[w], .little);
        common.writeU16LE(out_bytes[32..34], blk.scale_bf16);
        common.writeU16LE(out_bytes[34..36], blk.bias_bf16);
    } else {
        quantizeAffineBits(sp.bits, sp.group_size, src[0..sp.group_size], out_bytes);
    }
}

/// Dequantize one MLX affine block for `fmt` using its `affineSpec`.
pub fn dequantizeFormatBlock(comptime fmt: registry.QuantFormat, in_bytes: []const u8, dst: []f32) void {
    const sp = comptime affineSpec(fmt) orelse @compileError("non-MLX QuantFormat");
    if (fmt == .mlx_q4_g64) {
        var blk: AffineQ4Block = .{
            .packed_u32 = undefined,
            .scale_bf16 = common.readU16LE(in_bytes[32..34]),
            .bias_bf16 = common.readU16LE(in_bytes[34..36]),
        };
        for (0..8) |w| blk.packed_u32[w] = std.mem.readInt(u32, in_bytes[w * 4 .. (w + 1) * 4][0..4], .little);
        dequantizeAffineQ4G64(blk, dst[0..64]);
    } else {
        dequantizeAffineBits(sp.bits, sp.group_size, in_bytes, dst[0..sp.group_size]);
    }
}

pub const AffineQ4Block = struct {
    packed_u32: [8]u32,
    scale_bf16: u16,
    bias_bf16: u16,
};

fn computeAffineScaleBias(src: []const f32, max_q: f32) struct { s_bf16: u16, b_bf16: u16, eff_s: f32, eff_b: f32 } {
    const mm = common.finiteMinMax(src);
    const span_f64: f64 = @as(f64, mm.hi) - @as(f64, mm.lo);
    const raw_scale: f32 = if (span_f64 > 0.0) @floatCast(span_f64 / @as(f64, max_q)) else 0.0;
    const s_bf16 = common.f32ToBf16(if (std.math.isFinite(raw_scale)) raw_scale else 0.0);
    const b_bf16 = common.f32ToBf16(mm.lo);
    const eff_s = common.bf16ToF32(s_bf16);
    const eff_b = common.bf16ToF32(b_bf16);
    return .{ .s_bf16 = s_bf16, .b_bf16 = b_bf16, .eff_s = eff_s, .eff_b = eff_b };
}

pub fn quantizeAffineQ4G64(src: *const [64]f32) AffineQ4Block {
    const sb = computeAffineScaleBias(src, 15.0);
    var words: [8]u32 = @splat(0);
    for (0..8) |w| {
        var acc: u32 = 0;
        for (0..8) |k| {
            const v = src[w * 8 + k];
            const diff: f32 = if (std.math.isFinite(v)) @floatCast(@as(f64, v) - @as(f64, sb.eff_b)) else 0.0;
            const q: u32 = @intFromFloat(common.safeDivRoundClamp(diff, sb.eff_s, 0.0, 15.0));
            acc |= (q << @intCast(k * 4));
        }
        words[w] = acc;
    }
    return .{ .packed_u32 = words, .scale_bf16 = sb.s_bf16, .bias_bf16 = sb.b_bf16 };
}

pub fn dequantizeAffineQ4G64(blk: AffineQ4Block, dst: *[64]f32) void {
    const s = common.bf16ToF32(blk.scale_bf16);
    const b = common.bf16ToF32(blk.bias_bf16);
    for (0..8) |w| {
        const word = blk.packed_u32[w];
        for (0..8) |k| {
            const q: u32 = (word >> @intCast(k * 4)) & 0xF;
            dst[w * 8 + k] = @as(f32, @floatFromInt(q)) * s + b;
        }
    }
}

pub fn quantizeAffineBits(comptime bits: u8, comptime G: usize, src: *const [G]f32, out_bytes: []u8) void {
    const max_q_u: u32 = (@as(u32, 1) << @intCast(bits)) - 1;
    const max_q_f: f32 = @floatFromInt(max_q_u);
    const sb = computeAffineScaleBias(src, max_q_f);
    const payload_bytes = (G * @as(usize, bits)) / 8;
    @memset(out_bytes[0..payload_bytes], 0);
    var bit_pos: usize = 0;
    for (0..G) |i| {
        const v = src[i];
        const diff: f32 = if (std.math.isFinite(v)) @floatCast(@as(f64, v) - @as(f64, sb.eff_b)) else 0.0;
        const q: u32 = @intFromFloat(common.safeDivRoundClamp(diff, sb.eff_s, 0.0, max_q_f));
        for (0..bits) |bi| {
            if (((q >> @intCast(bi)) & 1) != 0) {
                out_bytes[bit_pos >> 3] |= (@as(u8, 1) << @intCast(bit_pos & 7));
            }
            bit_pos += 1;
        }
    }
    common.writeU16LE(out_bytes[payload_bytes .. payload_bytes + 2], sb.s_bf16);
    common.writeU16LE(out_bytes[payload_bytes + 2 .. payload_bytes + 4], sb.b_bf16);
}

pub fn dequantizeAffineBits(comptime bits: u8, comptime G: usize, in_bytes: []const u8, dst: *[G]f32) void {
    const payload_bytes = (G * @as(usize, bits)) / 8;
    const s = common.bf16ToF32(common.readU16LE(in_bytes[payload_bytes .. payload_bytes + 2]));
    const b = common.bf16ToF32(common.readU16LE(in_bytes[payload_bytes + 2 .. payload_bytes + 4]));
    var bit_pos: usize = 0;
    for (0..G) |i| {
        var q: u32 = 0;
        for (0..bits) |bi| {
            const bit_v: u32 = (in_bytes[bit_pos >> 3] >> @intCast(bit_pos & 7)) & 1;
            q |= (bit_v << @intCast(bi));
            bit_pos += 1;
        }
        dst[i] = @as(f32, @floatFromInt(q)) * s + b;
    }
}

/// Separate-buffer MLX Affine Q4-G64 layout (`weights [N, K/8] u32`, `scales [N, K/64] bf16`, `biases [N, K/64] bf16`).
pub const PackedQ4G64Matrix = struct {
    weights_u32: []u32,
    scales_bf16: []u16,
    biases_bf16: []u16,

    pub fn deinit(self: *PackedQ4G64Matrix, a: Allocator) void {
        a.free(self.weights_u32);
        a.free(self.scales_bf16);
        a.free(self.biases_bf16);
    }
};

/// Pack a BF16 `[n_rows, k_cols]` matrix (`k_cols % 64 == 0`) into separate MLX affine Q4-G64 buffers.
pub fn packBf16MatrixQ4G64(
    allocator: Allocator,
    src_bf16: []const u16,
    n_rows: usize,
    k_cols: usize,
) !PackedQ4G64Matrix {
    if (n_rows == 0 or k_cols == 0 or (k_cols % 64) != 0) return error.InvalidShape;
    const total_elems = std.math.mul(usize, n_rows, k_cols) catch return error.InvalidShape;
    if (src_bf16.len < total_elems) return error.InvalidShape;

    const groups_per_row = k_cols / 64;
    const total_groups = std.math.mul(usize, n_rows, groups_per_row) catch return error.InvalidShape;
    const w_words = std.math.mul(usize, total_groups, 8) catch return error.InvalidShape;
    const w_out = try allocator.alloc(u32, w_words);
    errdefer allocator.free(w_out);
    const s_out = try allocator.alloc(u16, total_groups);
    errdefer allocator.free(s_out);
    const b_out = try allocator.alloc(u16, total_groups);
    errdefer allocator.free(b_out);

    for (0..total_groups) |g| {
        var blk_f32: [64]f32 = undefined;
        for (0..64) |k| blk_f32[k] = common.bf16ToF32(src_bf16[g * 64 + k]);
        const q = quantizeAffineQ4G64(&blk_f32);
        @memcpy(w_out[g * 8 .. (g + 1) * 8], &q.packed_u32);
        s_out[g] = q.scale_bf16;
        b_out[g] = q.bias_bf16;
    }
    return .{
        .weights_u32 = w_out,
        .scales_bf16 = s_out,
        .biases_bf16 = b_out,
    };
}
