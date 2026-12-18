//! Universal byte-level row serializer, quantizer, dequantizer, and repacker across all registry formats.

const std = @import("std");
const registry = @import("../registry.zig");
const manifest = @import("../containers/manifest.zig");
const common = @import("common.zig");
const float_fp8 = @import("float_fp8.zig");
const ocp_mx = @import("ocp_mx.zig");
const hint = @import("hint.zig");
const mlx_affine = @import("mlx_affine.zig");
const gguf_codecs = @import("gguf_codecs.zig");
const awq_gptq = @import("awq_gptq.zig");
const nf4 = @import("nf4.zig");
const bitnet = @import("bitnet.zig");

pub const QuantFormat = registry.QuantFormat;

/// Canonical interleaved-block contract implemented by `dequantizeRow` for each `QuantFormat`.
pub const InterleavedSpec = struct {
    group_size: u32,
    scale_dtype: manifest.ScaleDType,
    zero_point: manifest.ZeroPointKind,
    transform: manifest.TransformKind,
    is_dense_float: bool,
};

/// Single-owner interleaved layout metadata for every `QuantFormat` supported by `dequantizeRow`.
/// Exhaustive over `QuantFormat` (no `else` branch).
pub fn interleavedSpec(fmt: QuantFormat) InterleavedSpec {
    const bs: u32 = @intCast(fmt.blockSize());
    return switch (fmt) {
        .fp16, .bf16 => .{
            .group_size = bs,
            .scale_dtype = .none,
            .zero_point = .none,
            .transform = .none,
            .is_dense_float = true,
        },
        .fp8_e4m3, .fp8_e5m2 => .{
            .group_size = bs,
            .scale_dtype = .f32,
            .zero_point = .none,
            .transform = .none,
            .is_dense_float = false,
        },
        .mxfp8_e4m3, .mxfp6_e3m2, .mxfp4 => .{
            .group_size = bs,
            .scale_dtype = .e8m0,
            .zero_point = .none,
            .transform = .none,
            .is_dense_float = false,
        },
        .nvfp4 => .{
            .group_size = bs,
            .scale_dtype = .fp8_e4m3,
            .zero_point = .none,
            .transform = .none,
            .is_dense_float = false,
        },
        .hint8_h256, .hint4l_g16_h256, .hint4m_g32_h256 => .{
            .group_size = bs,
            .scale_dtype = .f32,
            .zero_point = .symmetric,
            .transform = .fwht_256,
            .is_dense_float = false,
        },
        .mlx_q8_g64, .mlx_q6_g64, .mlx_q4_g64, .mlx_q4_g32, .mlx_q3_g64, .mlx_q2_g64 => .{
            .group_size = bs,
            .scale_dtype = .bf16,
            .zero_point = .affine,
            .transform = .none,
            .is_dense_float = false,
        },
        .gguf_q8_0, .gguf_q6_k, .gguf_q4_0, .gguf_q3_k => .{
            .group_size = bs,
            .scale_dtype = .f16,
            .zero_point = .symmetric,
            .transform = .none,
            .is_dense_float = false,
        },
        .gguf_q5_k, .gguf_q4_k, .gguf_q2_k => .{
            .group_size = bs,
            .scale_dtype = .f16,
            .zero_point = .affine,
            .transform = .none,
            .is_dense_float = false,
        },
        .awq_int4_g128 => .{
            .group_size = bs,
            .scale_dtype = .f16,
            .zero_point = .affine,
            .transform = .none,
            .is_dense_float = false,
        },
        .nf4_g64 => .{
            .group_size = bs,
            .scale_dtype = .f16,
            .zero_point = .symmetric,
            .transform = .none,
            .is_dense_float = false,
        },
        .bitnet_i2_s => .{
            .group_size = bs,
            .scale_dtype = .f32,
            .zero_point = .symmetric,
            .transform = .none,
            .is_dense_float = false,
        },
    };
}

/// Required output byte length for quantizing `num_elems` floats into `fmt`.
/// Returns `error.InvalidShape` if `num_elems` is not a multiple of `fmt.blockSize()`.
pub fn serializedBytes(fmt: QuantFormat, num_elems: usize) !usize {
    const bs = fmt.blockSize();
    if (num_elems % bs != 0) return error.InvalidShape;
    return std.math.mul(usize, num_elems / bs, fmt.blockBytes()) catch return error.InvalidShape;
}

/// Quantize a contiguous slice of `f32` weights into `fmt`'s packed binary block stream.
pub fn quantizeRow(fmt: QuantFormat, src: []const f32, dst_bytes: []u8) !usize {
    const need = try serializedBytes(fmt, src.len);
    if (dst_bytes.len < need) return error.BufferTooSmall;
    const bs = fmt.blockSize();
    const bb = fmt.blockBytes();
    const n_blocks = src.len / bs;

    for (0..n_blocks) |bi| {
        const s = src[bi * bs .. (bi + 1) * bs];
        const o = dst_bytes[bi * bb .. (bi + 1) * bb];
        switch (fmt) {
            .fp16 => common.writeU16LE(o, common.f16ToBits(s[0])),
            .bf16 => common.writeU16LE(o, common.f32ToBf16(s[0])),
            .fp8_e4m3 => {
                const blk = float_fp8.quantizeFp8E4M3Block(s[0..128]);
                @memcpy(o[0..128], &blk.q);
                common.writeF32LE(o[128..132], blk.scale);
            },
            .fp8_e5m2 => {
                const blk = float_fp8.quantizeFp8E5M2Block(s[0..128]);
                @memcpy(o[0..128], &blk.q);
                common.writeF32LE(o[128..132], blk.scale);
            },
            .mxfp8_e4m3 => {
                const blk = ocp_mx.quantizeMxfp8(s[0..32]);
                @memcpy(o[0..32], &blk.q);
                o[32] = blk.e8m0;
            },
            .mxfp6_e3m2 => {
                const blk = ocp_mx.quantizeMxfp6(s[0..32]);
                @memcpy(o[0..24], &blk.packed_bytes);
                o[24] = blk.e8m0;
            },
            .mxfp4 => {
                const blk = ocp_mx.quantizeMxfp4(s[0..32]);
                @memcpy(o[0..16], &blk.packed_bytes);
                o[16] = blk.e8m0;
            },
            .nvfp4 => {
                const blk = ocp_mx.quantizeNvfp4(s[0..256]);
                @memcpy(o[0..128], &blk.packed_bytes);
                @memcpy(o[128..144], &blk.mscales_e4m3);
                common.writeF32LE(o[144..148], blk.super_scale);
            },
            .hint8_h256 => {
                const blk = hint.quantizeHint8H256(s[0..256]);
                @memcpy(o[0..256], std.mem.sliceAsBytes(&blk.q));
                common.writeF32LE(o[256..260], blk.scale);
            },
            .hint4l_g16_h256 => {
                const blk = hint.quantizeHint4lG16H256(s[0..256]);
                @memcpy(o[0..128], &blk.q_bytes);
                common.pack6BitArray(&blk.mscales, o[128..140]);
                common.writeF32LE(o[140..144], blk.super_scale);
            },
            .hint4m_g32_h256 => {
                const blk = hint.quantizeHint4mG32H256(s[0..256]);
                @memcpy(o[0..128], &blk.q_bytes);
                common.pack6BitArray(&blk.mscales, o[128..134]);
                common.writeF32LE(o[134..138], blk.super_scale);
            },
            .mlx_q8_g64 => mlx_affine.quantizeAffineBits(8, 64, s[0..64], o),
            .mlx_q6_g64 => mlx_affine.quantizeAffineBits(6, 64, s[0..64], o),
            .mlx_q4_g64 => {
                const blk = mlx_affine.quantizeAffineQ4G64(s[0..64]);
                for (0..8) |w| std.mem.writeInt(u32, o[w * 4 .. (w + 1) * 4][0..4], blk.packed_u32[w], .little);
                common.writeU16LE(o[32..34], blk.scale_bf16);
                common.writeU16LE(o[34..36], blk.bias_bf16);
            },
            .mlx_q4_g32 => mlx_affine.quantizeAffineBits(4, 32, s[0..32], o),
            .mlx_q3_g64 => mlx_affine.quantizeAffineBits(3, 64, s[0..64], o),
            .mlx_q2_g64 => mlx_affine.quantizeAffineBits(2, 64, s[0..64], o),
            .gguf_q8_0 => {
                const blk = gguf_codecs.quantizeGgufQ8_0(s[0..32]);
                common.writeU16LE(o[0..2], blk.d_f16);
                @memcpy(o[2..34], std.mem.sliceAsBytes(&blk.qs));
            },
            .gguf_q6_k => {
                const blk = gguf_codecs.quantizeGgufQ6K(s[0..256]);
                @memcpy(o[0..128], &blk.ql);
                @memcpy(o[128..192], &blk.qh);
                @memcpy(o[192..208], std.mem.sliceAsBytes(&blk.scales));
                common.writeU16LE(o[208..210], blk.d_f16);
            },
            .gguf_q5_k => {
                const blk = gguf_codecs.quantizeGgufQ5K(s[0..256]);
                common.writeU16LE(o[0..2], blk.d_f16);
                common.writeU16LE(o[2..4], blk.dmin_f16);
                @memcpy(o[4..16], &blk.scales);
                @memcpy(o[16..48], &blk.qh);
                @memcpy(o[48..176], &blk.qs);
            },
            .gguf_q4_k => {
                const blk = gguf_codecs.quantizeGgufQ4K(s[0..256]);
                common.writeU16LE(o[0..2], blk.d_f16);
                common.writeU16LE(o[2..4], blk.dmin_f16);
                @memcpy(o[4..16], &blk.scales);
                @memcpy(o[16..144], &blk.qs);
            },
            .gguf_q4_0 => {
                const blk = gguf_codecs.quantizeGgufQ4_0(s[0..32]);
                common.writeU16LE(o[0..2], blk.d_f16);
                @memcpy(o[2..18], &blk.qs);
            },
            .gguf_q3_k => {
                const blk = gguf_codecs.quantizeGgufQ3K(s[0..256]);
                @memcpy(o[0..32], &blk.hmask);
                @memcpy(o[32..96], &blk.qs);
                @memcpy(o[96..108], &blk.scales);
                common.writeU16LE(o[108..110], blk.d_f16);
            },
            .gguf_q2_k => {
                const blk = gguf_codecs.quantizeGgufQ2K(s[0..256]);
                @memcpy(o[0..16], &blk.scales);
                @memcpy(o[16..80], &blk.qs);
                common.writeU16LE(o[80..82], blk.d_f16);
                common.writeU16LE(o[82..84], blk.dmin_f16);
            },
            .awq_int4_g128 => {
                const blk = awq_gptq.quantizeAwqInt4G128(s[0..128]);
                @memcpy(o[0..64], &blk.packed_bytes);
                common.writeU16LE(o[64..66], blk.scale_f16);
                o[66] = blk.zero_point;
            },
            .nf4_g64 => {
                const blk = nf4.quantizeNf4G64(s[0..64]);
                @memcpy(o[0..32], &blk.packed_bytes);
                common.writeU16LE(o[32..34], blk.absmax_f16);
            },
            .bitnet_i2_s => {
                const blk = bitnet.quantizeBitNetI2S(s[0..256]);
                @memcpy(o[0..64], &blk.packed_bytes);
                common.writeF32LE(o[64..68], blk.gamma);
            },
        }
    }
    return need;
}

/// Dequantize a packed binary block stream of `fmt` back into contiguous `f32`.
pub fn dequantizeRow(fmt: QuantFormat, src_bytes: []const u8, dst: []f32) !void {
    const need = try serializedBytes(fmt, dst.len);
    if (src_bytes.len < need) return error.BufferTooSmall;
    const bs = fmt.blockSize();
    const bb = fmt.blockBytes();
    const n_blocks = dst.len / bs;

    for (0..n_blocks) |bi| {
        const i = src_bytes[bi * bb .. (bi + 1) * bb];
        const d = dst[bi * bs .. (bi + 1) * bs];
        switch (fmt) {
            .fp16 => d[0] = common.bitsToF16(common.readU16LE(i)),
            .bf16 => d[0] = common.bf16ToF32(common.readU16LE(i)),
            .fp8_e4m3 => {
                var blk: float_fp8.Fp8Block128 = .{ .q = undefined, .scale = common.readF32LE(i[128..132]) };
                @memcpy(&blk.q, i[0..128]);
                float_fp8.dequantizeFp8E4M3Block(blk, d[0..128]);
            },
            .fp8_e5m2 => {
                var blk: float_fp8.Fp8Block128 = .{ .q = undefined, .scale = common.readF32LE(i[128..132]) };
                @memcpy(&blk.q, i[0..128]);
                float_fp8.dequantizeFp8E5M2Block(blk, d[0..128]);
            },
            .mxfp8_e4m3 => {
                var blk: ocp_mx.Mxfp8Block = .{ .q = undefined, .e8m0 = i[32] };
                @memcpy(&blk.q, i[0..32]);
                ocp_mx.dequantizeMxfp8(blk, d[0..32]);
            },
            .mxfp6_e3m2 => {
                var blk: ocp_mx.Mxfp6Block = .{ .packed_bytes = undefined, .e8m0 = i[24] };
                @memcpy(&blk.packed_bytes, i[0..24]);
                ocp_mx.dequantizeMxfp6(blk, d[0..32]);
            },
            .mxfp4 => {
                var blk: ocp_mx.Mxfp4Block = .{ .packed_bytes = undefined, .e8m0 = i[16] };
                @memcpy(&blk.packed_bytes, i[0..16]);
                ocp_mx.dequantizeMxfp4(blk, d[0..32]);
            },
            .nvfp4 => {
                var blk: ocp_mx.Nvfp4Block = .{
                    .packed_bytes = undefined,
                    .mscales_e4m3 = undefined,
                    .super_scale = common.readF32LE(i[144..148]),
                };
                @memcpy(&blk.packed_bytes, i[0..128]);
                @memcpy(&blk.mscales_e4m3, i[128..144]);
                ocp_mx.dequantizeNvfp4(blk, d[0..256]);
            },
            .hint8_h256 => {
                var blk: hint.Hint8Block = .{ .q = undefined, .scale = common.readF32LE(i[256..260]) };
                @memcpy(std.mem.sliceAsBytes(&blk.q), i[0..256]);
                hint.dequantizeHint8H256(blk, d[0..256]);
            },
            .hint4l_g16_h256 => {
                var blk: hint.Hint4lBlock = .{ .q_bytes = undefined, .mscales = @splat(0), .super_scale = common.readF32LE(i[140..144]) };
                @memcpy(&blk.q_bytes, i[0..128]);
                common.unpack6BitArray(i[128..140], &blk.mscales);
                hint.dequantizeHint4lG16H256(blk, d[0..256]);
            },
            .hint4m_g32_h256 => {
                var blk: hint.Hint4mBlock = .{ .q_bytes = undefined, .mscales = @splat(0), .super_scale = common.readF32LE(i[134..138]) };
                @memcpy(&blk.q_bytes, i[0..128]);
                common.unpack6BitArray(i[128..134], &blk.mscales);
                hint.dequantizeHint4mG32H256(blk, d[0..256]);
            },
            .mlx_q8_g64 => mlx_affine.dequantizeAffineBits(8, 64, i, d[0..64]),
            .mlx_q6_g64 => mlx_affine.dequantizeAffineBits(6, 64, i, d[0..64]),
            .mlx_q4_g64 => {
                var blk: mlx_affine.AffineQ4Block = .{
                    .packed_u32 = undefined,
                    .scale_bf16 = common.readU16LE(i[32..34]),
                    .bias_bf16 = common.readU16LE(i[34..36]),
                };
                for (0..8) |w| blk.packed_u32[w] = std.mem.readInt(u32, i[w * 4 .. (w + 1) * 4][0..4], .little);
                mlx_affine.dequantizeAffineQ4G64(blk, d[0..64]);
            },
            .mlx_q4_g32 => mlx_affine.dequantizeAffineBits(4, 32, i, d[0..32]),
            .mlx_q3_g64 => mlx_affine.dequantizeAffineBits(3, 64, i, d[0..64]),
            .mlx_q2_g64 => mlx_affine.dequantizeAffineBits(2, 64, i, d[0..64]),
            .gguf_q8_0 => {
                const scale_h: f16 = @bitCast(common.readU16LE(i[0..2]));
                var q_i8: [32]i8 = undefined;
                @memcpy(std.mem.sliceAsBytes(&q_i8), i[2..34]);
                gguf_codecs.dequantizeGgufQ8_0(&q_i8, scale_h, d[0..32]);
            },
            .gguf_q6_k => {
                var blk: gguf_codecs.GgufQ6KBlock = .{
                    .ql = undefined,
                    .qh = undefined,
                    .scales = undefined,
                    .d_f16 = common.readU16LE(i[208..210]),
                };
                @memcpy(&blk.ql, i[0..128]);
                @memcpy(&blk.qh, i[128..192]);
                @memcpy(std.mem.sliceAsBytes(&blk.scales), i[192..208]);
                gguf_codecs.dequantizeGgufQ6K(blk, d[0..256]);
            },
            .gguf_q5_k => {
                var blk: gguf_codecs.GgufQ5KBlock = .{
                    .d_f16 = common.readU16LE(i[0..2]),
                    .dmin_f16 = common.readU16LE(i[2..4]),
                    .scales = undefined,
                    .qh = undefined,
                    .qs = undefined,
                };
                @memcpy(&blk.scales, i[4..16]);
                @memcpy(&blk.qh, i[16..48]);
                @memcpy(&blk.qs, i[48..176]);
                gguf_codecs.dequantizeGgufQ5K(blk, d[0..256]);
            },
            .gguf_q4_k => {
                var blk: gguf_codecs.GgufQ4KBlock = .{
                    .d_f16 = common.readU16LE(i[0..2]),
                    .dmin_f16 = common.readU16LE(i[2..4]),
                    .scales = undefined,
                    .qs = undefined,
                };
                @memcpy(&blk.scales, i[4..16]);
                @memcpy(&blk.qs, i[16..144]);
                gguf_codecs.dequantizeGgufQ4K(blk, d[0..256]);
            },
            .gguf_q4_0 => {
                var blk: gguf_codecs.GgufQ4_0Block = .{ .d_f16 = common.readU16LE(i[0..2]), .qs = undefined };
                @memcpy(&blk.qs, i[2..18]);
                gguf_codecs.dequantizeGgufQ4_0(blk, d[0..32]);
            },
            .gguf_q3_k => {
                var blk: gguf_codecs.GgufQ3KBlock = .{
                    .hmask = undefined,
                    .qs = undefined,
                    .scales = undefined,
                    .d_f16 = common.readU16LE(i[108..110]),
                };
                @memcpy(&blk.hmask, i[0..32]);
                @memcpy(&blk.qs, i[32..96]);
                @memcpy(&blk.scales, i[96..108]);
                gguf_codecs.dequantizeGgufQ3K(blk, d[0..256]);
            },
            .gguf_q2_k => {
                var blk: gguf_codecs.GgufQ2KBlock = .{
                    .scales = undefined,
                    .qs = undefined,
                    .d_f16 = common.readU16LE(i[80..82]),
                    .dmin_f16 = common.readU16LE(i[82..84]),
                };
                @memcpy(&blk.scales, i[0..16]);
                @memcpy(&blk.qs, i[16..80]);
                gguf_codecs.dequantizeGgufQ2K(blk, d[0..256]);
            },
            .awq_int4_g128 => {
                var blk: awq_gptq.AwqInt4G128Block = .{
                    .packed_bytes = undefined,
                    .scale_f16 = common.readU16LE(i[64..66]),
                    .zero_point = i[66],
                };
                @memcpy(&blk.packed_bytes, i[0..64]);
                awq_gptq.dequantizeAwqInt4G128(blk, d[0..128]);
            },
            .nf4_g64 => {
                var blk: nf4.Nf4Block = .{ .packed_bytes = undefined, .absmax_f16 = common.readU16LE(i[32..34]) };
                @memcpy(&blk.packed_bytes, i[0..32]);
                nf4.dequantizeNf4G64(blk, d[0..64]);
            },
            .bitnet_i2_s => {
                var blk: bitnet.BitNetI2SBlock = .{ .packed_bytes = undefined, .gamma = common.readF32LE(i[64..68]) };
                @memcpy(&blk.packed_bytes, i[0..64]);
                bitnet.dequantizeBitNetI2S(blk, d[0..256]);
            },
        }
    }
}

/// Pure format-to-format row repack using caller-supplied `scratch` (`scratch.len >= num_elems`).
pub fn repackRowWithScratch(
    src_fmt: QuantFormat,
    src_bytes: []const u8,
    dst_fmt: QuantFormat,
    dst_bytes: []u8,
    scratch: []f32,
) !usize {
    try dequantizeRow(src_fmt, src_bytes, scratch);
    return try quantizeRow(dst_fmt, scratch, dst_bytes);
}
