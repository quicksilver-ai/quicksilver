//! Headless unit tests for `quickformats`:
//! - FWHT-256 involution & 256-point orthonormal scaling
//! - GGUF v3 binary writer and v2/v3 reader round-trip, bounds validation, and metadata error paths

const std = @import("std");
const qf = @import("quickformats");

test "quickformats.registry: all 27 formats round-trip names, parse aliases, and report block geometry" {
    try std.testing.expectEqual(@as(usize, 27), qf.QuantFormat.ALL.len);
    for (qf.QuantFormat.ALL) |fmt| {
        try std.testing.expectEqual(fmt, qf.QuantFormat.fromString(fmt.name()).?);
        try std.testing.expect(fmt.blockSize() > 0 and fmt.blockBytes() > 0);
        try std.testing.expect(fmt.bitsPerWeight() > 0.0);
        _ = fmt.family().label();
    }
    try std.testing.expectEqual(qf.QuantFormat.gguf_q4_k, qf.QuantFormat.fromString("Q4_K_M").?);
    try std.testing.expectEqual(qf.QuantFormat.bitnet_i2_s, qf.QuantFormat.fromString("ternary").?);
    try std.testing.expectEqual(qf.QuantFamily.gguf_kquant, qf.QuantFormat.gguf_q4_k.family());
    try std.testing.expect(qf.QuantFormat.fromString("not-a-format") == null);
}

test "quickformats.hadamard: fwht256 is exact orthonormal involution" {
    var orig: [256]f32 = undefined;
    var work: [256]f32 = undefined;
    for (0..256) |i| {
        const v: f32 = @sin(@as(f32, @floatFromInt(i)) * 0.13) * 3.0;
        orig[i] = v;
        work[i] = v;
    }
    qf.fwht256(&work);
    qf.fwht256(&work);
    for (0..256) |i| {
        try std.testing.expectApproxEqAbs(orig[i], work[i], 1e-5);
    }
}

test "quickformats.hadamard: fwht preserves energy on power-of-two lengths" {
    var buf: [64]f32 = undefined;
    var energy_in: f64 = 0;
    for (&buf, 0..) |*v, i| {
        v.* = @cos(@as(f32, @floatFromInt(i)) * 0.37) + 0.25;
        energy_in += @as(f64, v.*) * @as(f64, v.*);
    }
    qf.fwht(&buf);
    var energy_out: f64 = 0;
    for (buf) |v| energy_out += @as(f64, v) * @as(f64, v);
    try std.testing.expectApproxEqAbs(energy_in, energy_out, 1e-3);
}

test "quickformats.gguf: GGUF v3 writer/reader round-trip" {
    var gw = qf.GgufWriter.init(std.testing.allocator);
    defer gw.deinit();
    try gw.addMetadataString("general.architecture", "qwen4");
    try gw.addMetadataU32("qwen4.block_count", 40);

    var payload: [144]u8 = undefined;
    for (&payload, 0..) |*b, i| b.* = @truncate(i * 7 + 3);
    const dims = [_]u64{ 256, 1 };
    try gw.addTensor(.{ .name = "blk.0.attn_q.weight", .dims = &dims, .ggml_type = .q4_k, .data = &payload });

    const raw = try gw.toBytes(std.testing.allocator);
    defer std.testing.allocator.free(raw);

    var gf = try qf.GgufFile.parseBuffer(std.testing.allocator, raw);
    defer gf.deinit();
    try std.testing.expectEqual(@as(u32, 3), gf.version);
    try std.testing.expectEqual(@as(usize, 1), gf.tensorCount());
    try std.testing.expectEqual(@as(usize, 2), gf.metadataCount());
    try std.testing.expectEqualStrings("qwen4", gf.getMetadataString("general.architecture").?);
    try std.testing.expectEqual(@as(u32, 40), gf.getMetadataU32("qwen4.block_count").?);
    try std.testing.expectEqualSlices(u8, &payload, gf.tensorBytes("blk.0.attn_q.weight").?);
    const info = gf.getTensor("blk.0.attn_q.weight").?;
    try std.testing.expectEqual(qf.GgmlType.q4_k, info.ggml_type);
    try std.testing.expectEqual(@as(u64, 256 * 1), info.elementCount().?);
}

test "quickformats.gguf: invalid inputs and tensor sizing are rejected fail-closed" {
    const zeros: [32]u8 = @splat(0);
    try std.testing.expectError(error.InvalidMagic, qf.GgufFile.parseBuffer(std.testing.allocator, zeros[0..32]));
    try std.testing.expectError(error.InvalidHeader, qf.GgufFile.parseBuffer(std.testing.allocator, zeros[0..8]));
    try std.testing.expectError(error.InvalidTensorShape, qf.tensorByteLen(.q4_k, &.{ 100, 1 }));
    try std.testing.expectEqual(@as(usize, 144), try qf.tensorByteLen(.q4_k, &.{ 256, 1 }));
    try std.testing.expectError(error.InvalidTensorDims, qf.tensorByteLen(.f32, &.{}));
    try std.testing.expectEqual(@as(usize, 34), qf.GgmlType.q8_0.blockBytes());
    try std.testing.expectEqual(@as(usize, 32), qf.GgmlType.q8_0.blockSize());
    try std.testing.expectEqual(qf.QuantFormat.gguf_q4_k, qf.GgmlType.q4_k.toQuantFormat().?);
    try std.testing.expectEqual(qf.GgmlType.q8_0, qf.GgmlType.fromQuantFormat(.gguf_q8_0).?);
    try std.testing.expect(qf.GgmlType.q4_1.toQuantFormat() == null);
    try std.testing.expect(qf.GgmlType.fromQuantFormat(.nvfp4) == null);
}
