// SPDX-License-Identifier: Apache-2.0
//! MLX-specific GGUF helpers layered on top of `quickformats.GgufFile`.
//!
//! Container reading (magic, header, metadata types, tensor table, bounds checks) is owned by
//! `packages/quickformats/src/containers/gguf.zig`. This module keeps only MLX-specific logic:
//! - Reversing GGML innermost-first dimensions to MLX row-major `c_int` shapes.
//! - Repacking `Q4_0`, `Q4_1`, and `Q8_0` blocks into MLX `(weight: uint32, scales: float16, biases: float16)`.
//! - Converting `BF16` and supported K-quants (`Q2_K`, `Q4_K`, `Q6_K`) to `float16`.
//! - Narrowing `float64` metadata arrays to `float32` (matching `mlx/io/gguf.cpp`).

const std = @import("std");
const quickformats = @import("quickformats");

const Allocator = std.mem.Allocator;

pub const MAX_DIMS: usize = quickformats.MAX_GGUF_BUFFER_DIMS;

pub const MLX_PARSE_OPTIONS: quickformats.ParseOptions = .{
    .duplicate_keys = .last_wins,
    .allow_scalar_tensors = true,
    .max_dims = MAX_DIMS,
    .max_array_depth = 1,
    .strict_bool = false,
    .reject_nul_in_names = true,
};

pub const TensorKind = enum {
    direct,
    quant_q4_0,
    quant_q4_1,
    quant_q8_0,
    to_f16,
};

pub fn classifyTensor(ggml_type: quickformats.GgmlType) TensorKind {
    return switch (ggml_type) {
        .q4_0 => .quant_q4_0,
        .q4_1 => .quant_q4_1,
        .q8_0 => .quant_q8_0,
        .f32, .f16, .i8, .i16, .i32 => .direct,
        else => .to_f16,
    };
}

/// Reverse GGML innermost-first dimensions into MLX row-major `c_int` shape.
pub fn reverseShape(info: quickformats.TensorInfo) error{InvalidTensorShape}![MAX_DIMS]c_int {
    var shape: [MAX_DIMS]c_int = @splat(0);
    const ndim: usize = @intCast(info.n_dims);
    for (0..ndim) |i| {
        const d_u64 = info.dims[ndim - 1 - i];
        shape[i] = std.math.cast(c_int, d_u64) orelse return error.InvalidTensorShape;
    }
    return shape;
}

/// Narrow little-endian `float64` metadata array bytes into `float32` bytes (matching `mlx/io/gguf.cpp`).
pub fn narrowF64ToF32Bytes(allocator: Allocator, raw_f64: []const u8, count: usize) error{ Overflow, OutOfMemory }![]u8 {
    const dst_bytes = std.math.mul(usize, count, 4) catch return error.Overflow;
    const out = allocator.alloc(u8, dst_bytes) catch return error.OutOfMemory;
    for (0..count) |i| {
        const v_f64: f64 = @bitCast(std.mem.readInt(u64, raw_f64[i * 8 ..][0..8], .little));
        const v_f32: f32 = @floatCast(v_f64);
        std.mem.writeInt(u32, out[i * 4 ..][0..4], @bitCast(v_f32), .little);
    }
    return out;
}

/// Unpack 32 4-bit GGML nibbles (16 bytes) into MLX affine 4-bit packed order (16 bytes = 4 u32).
/// Matches `mlx/io/gguf_quants.cpp:unpack_32_4` bit-for-bit.
pub fn unpack32x4(src: *const [16]u8, dst: *[16]u8) void {
    @memset(dst, 0);
    for (0..16) |j| {
        var x: u8 = src[j] & 0x0F;
        if ((j & 1) != 0) x <<= 4;
        dst[j / 2] += x;
    }
    for (0..16) |j| {
        var x: u8 = src[j] >> 4;
        if ((j & 1) != 0) x <<= 4;
        dst[8 + j / 2] += x;
    }
}

/// Repack GGML `Q4_0` blocks (18 B/block) into MLX `(weights_bytes, scales_f16, biases_f16)`.
pub fn unpackQ4_0(src: []const u8, weights_bytes: []u8, scales_f16: []u16, biases_f16: []u16) void {
    const n_blocks = scales_f16.len;
    for (0..n_blocks) |i| {
        const blk = src[i * 18 ..][0..18];
        const d_bits = std.mem.readInt(u16, blk[0..2], .little);
        const d_f16: f16 = @bitCast(d_bits);
        const b_f16: f16 = @floatCast(-8.0 * @as(f32, @floatCast(d_f16)));
        scales_f16[i] = d_bits;
        biases_f16[i] = @bitCast(b_f16);
        unpack32x4(blk[2..18], weights_bytes[i * 16 ..][0..16]);
    }
}

/// Repack GGML `Q4_1` blocks (20 B/block) into MLX `(weights_bytes, scales_f16, biases_f16)`.
pub fn unpackQ4_1(src: []const u8, weights_bytes: []u8, scales_f16: []u16, biases_f16: []u16) void {
    const n_blocks = scales_f16.len;
    for (0..n_blocks) |i| {
        const blk = src[i * 20 ..][0..20];
        scales_f16[i] = std.mem.readInt(u16, blk[0..2], .little);
        biases_f16[i] = std.mem.readInt(u16, blk[2..4], .little);
        unpack32x4(blk[4..20], weights_bytes[i * 16 ..][0..16]);
    }
}

/// Repack GGML `Q8_0` blocks (34 B/block) into MLX `(weights_bytes, scales_f16, biases_f16)`.
pub fn unpackQ8_0(src: []const u8, weights_bytes: []u8, scales_f16: []u16, biases_f16: []u16) void {
    const n_blocks = scales_f16.len;
    for (0..n_blocks) |i| {
        const blk = src[i * 34 ..][0..34];
        const d_bits = std.mem.readInt(u16, blk[0..2], .little);
        const d_f16: f16 = @bitCast(d_bits);
        const b_f16: f16 = @floatCast(-128.0 * @as(f32, @floatCast(d_f16)));
        scales_f16[i] = d_bits;
        biases_f16[i] = @bitCast(b_f16);
        const dst = weights_bytes[i * 32 ..][0..32];
        for (0..32) |j| dst[j] = blk[2 + j] ^ 0x80;
    }
}

/// Convert non-direct GGML types (`BF16`, `Q2_K`, `Q4_K`, `Q6_K`) into `float16` (`u16` bits),
/// matching `mlx/io/gguf.cpp:extract_tensor_data` (`gguf_tensor_to_f16`).
pub fn dequantToF16(
    allocator: Allocator,
    ggml_type: quickformats.GgmlType,
    src: []const u8,
    rows: usize,
    cols: usize,
    dst_f16: []u16,
) error{ UnsupportedGgmlType, InvalidTensorShape, OutOfMemory }!void {
    if (ggml_type == .bf16) {
        for (0..dst_f16.len) |i| {
            const bf = std.mem.readInt(u16, src[i * 2 ..][0..2], .little);
            const f32_val: f32 = @bitCast(@as(u32, bf) << 16);
            const f16_val: f16 = @floatCast(f32_val);
            dst_f16[i] = @bitCast(f16_val);
        }
        return;
    }
    const fmt: quickformats.QuantFormat = switch (ggml_type) {
        .q2_k => .gguf_q2_k,
        .q4_k => .gguf_q4_k,
        .q6_k => .gguf_q6_k,
        else => return error.UnsupportedGgmlType,
    };
    if (dst_f16.len == 0) return;
    const row_bytes = quickformats.codecs.row_codec.serializedBytes(fmt, cols) catch return error.InvalidTensorShape;
    const scratch = allocator.alloc(f32, cols) catch return error.OutOfMemory;
    defer allocator.free(scratch);
    for (0..rows) |r| {
        const row_src = src[r * row_bytes ..][0..row_bytes];
        quickformats.codecs.row_codec.dequantizeRow(fmt, row_src, scratch) catch return error.UnsupportedGgmlType;
        const row_dst = dst_f16[r * cols ..][0..cols];
        for (scratch, row_dst) |v, *out| {
            const h: f16 = @floatCast(v);
            out.* = @bitCast(h);
        }
    }
}
