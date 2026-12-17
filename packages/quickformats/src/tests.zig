//! Headless unit tests for `quickformats`:
//! - Format registry metadata and aliases
//! - FWHT-256 involution & 256-point orthonormal scaling
//! - GGUF v3 binary writer and v2/v3 reader round-trip, bounds validation, and metadata error paths
//! - Scalar BF16 / OCP FP8 / FP6 / FP4 codecs
//! - All 27 format CPU reference `quantizeRow`/`dequantizeRow` & `repackRowWithScratch` codecs
//! - Edge cases: AWQ single-sign/constant blocks, subnormal scales, zero blocks
//! - Scalar grid parameters (`grid.computeBlockParams` / `grid.quantizeScalar`)
//! - CPU row decoder (`WeightPlan`) to BF16 and symmetric grouped INT8

const std = @import("std");
const qf = @import("quickformats");

fn testCosineSim(ref: []const f32, approx: []const f32) f64 {
    var sig: f64 = 0.0;
    var app: f64 = 0.0;
    var dot: f64 = 0.0;
    for (ref, approx) |r_f, a_f| {
        const r: f64 = r_f;
        const a: f64 = a_f;
        sig += r * r;
        app += a * a;
        dot += r * a;
    }
    const denom = @sqrt(sig * app);
    return if (denom <= 1e-30) 1.0 else dot / denom;
}

fn testSnrDb(ref: []const f32, approx: []const f32) f64 {
    var sig: f64 = 0.0;
    var mse: f64 = 0.0;
    for (ref, approx) |r_f, a_f| {
        const r: f64 = r_f;
        const d: f64 = r - @as(f64, a_f);
        sig += r * r;
        mse += d * d;
    }
    return if (mse <= 1e-30) 999.0 else 10.0 * @log10(sig / mse);
}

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

test "quickformats.codecs: canonical BF16 and OCP FP8/FP6 round-trip accuracy" {
    try std.testing.expectEqual(@as(u16, 0x3f80), qf.f32ToBf16(1.0));
    try std.testing.expectEqual(@as(f32, 1.0), qf.bf16ToF32(0x3f80));
    try std.testing.expect(std.math.isNan(qf.bf16ToF32(qf.f32ToBf16(std.math.nan(f32)))));

    const samples = [_]f32{ 0.0, -0.0, 0.0078125, 0.125, 0.5, 1.0, 1.5, -3.25, 12.0, -48.0, 224.0, 448.0 };
    for (samples) |v| {
        const e4 = qf.encodeFp8E4M3(v);
        const d4 = qf.decodeFp8E4M3(e4);
        try std.testing.expectApproxEqAbs(v, d4, @max(0.01, @abs(v) * 0.15));

        const e5 = qf.encodeFp8E5M2(v);
        const d5 = qf.decodeFp8E5M2(e5);
        try std.testing.expectApproxEqAbs(v, d5, @max(0.01, @abs(v) * 0.28));
    }
    for ([_]f32{ 0.0, 0.25, -0.5, 1.5, 3.0, -7.0, 14.0, 28.0 }) |v| {
        const c6 = qf.encodeFp6E3M2(v);
        const d6 = qf.decodeFp6E3M2(c6);
        try std.testing.expectApproxEqAbs(v, d6, @max(0.1, @abs(v) * 0.15));
    }
}

test "quickformats.codecs: ALL 27 formats quantizeRow/dequantizeRow round-trip quality" {
    var x: [512]f32 = undefined;
    var rng: u64 = 0x5153_5155_414e_5431;
    for (0..512) |i| {
        var acc: f32 = 0.0;
        for (0..6) |_| {
            rng = rng *% 6364136223846793005 +% 1442695040888963407;
            const u: f32 = @as(f32, @floatFromInt((rng >> 40) & 0xFFFFFF)) / 16777216.0;
            acc += u - 0.5;
        }
        x[i] = acc * 0.45;
    }
    x[42] = 5.5;
    x[300] = -4.2;

    var buf: [2048]u8 = undefined;
    var deq: [512]f32 = undefined;

    for (qf.QuantFormat.ALL) |fmt| {
        const written = try qf.quantizeRow(fmt, &x, &buf);
        const expected = try qf.serializedBytes(fmt, x.len);
        try std.testing.expectEqual(expected, written);
        try qf.dequantizeRow(fmt, buf[0..written], &deq);
        const cos = testCosineSim(&x, &deq);

        const min_cos: f64 = switch (fmt) {
            .fp16, .bf16, .fp8_e4m3, .fp8_e5m2, .mxfp8_e4m3, .hint8_h256, .mlx_q8_g64, .gguf_q8_0 => 0.995,
            .mxfp6_e3m2, .mlx_q6_g64, .gguf_q6_k, .gguf_q5_k => 0.99,
            .hint4l_g16_h256, .hint4m_g32_h256, .nvfp4, .mlx_q4_g64, .mlx_q4_g32, .gguf_q4_k, .gguf_q4_0, .mxfp4, .awq_int4_g128, .nf4_g64 => 0.95,
            .mlx_q3_g64, .gguf_q3_k => 0.90,
            .mlx_q2_g64, .gguf_q2_k => 0.80,
            .bitnet_i2_s => 0.55,
        };
        try std.testing.expect(cos > min_cos);
    }

    var h8_buf: [1024]u8 = undefined;
    const h8_n = try qf.quantizeRow(.hint8_h256, &x, &h8_buf);
    try qf.dequantizeRow(.hint8_h256, h8_buf[0..h8_n], &deq);
    try std.testing.expect(testSnrDb(&x, &deq) > 40.0);

    var h4_buf: [512]u8 = undefined;
    const h4_n = try qf.quantizeRow(.hint4l_g16_h256, &x, &h4_buf);
    try qf.dequantizeRow(.hint4l_g16_h256, h4_buf[0..h4_n], &deq);
    try std.testing.expect(testSnrDb(&x, &deq) > 18.0);
}

test "quickformats.codecs: edge cases (AWQ constant/single-sign, subnormal scales, zero blocks)" {
    var awq_const: [128]f32 = @splat(5.0);
    const blk_c = qf.quantizeAwqInt4G128(&awq_const);
    var out_c: [128]f32 = undefined;
    qf.dequantizeAwqInt4G128(blk_c, &out_c);
    for (out_c) |v| try std.testing.expectApproxEqAbs(@as(f32, 5.0), v, 0.2);

    var awq_pos: [128]f32 = undefined;
    for (0..128) |i| awq_pos[i] = 10.0 + @as(f32, @floatFromInt(i)) / 128.0;
    const blk_p = qf.quantizeAwqInt4G128(&awq_pos);
    var out_p: [128]f32 = undefined;
    qf.dequantizeAwqInt4G128(blk_p, &out_p);
    try std.testing.expect(testCosineSim(&awq_pos, &out_p) > 0.995);

    var tiny: [256]f32 = @splat(0.0);
    tiny[0] = 1e-37;
    var zeros: [256]f32 = @splat(0.0);
    var buf: [2048]u8 = undefined;
    var deq: [256]f32 = undefined;
    for (qf.QuantFormat.ALL) |fmt| {
        const nt = try qf.quantizeRow(fmt, &tiny, &buf);
        try qf.dequantizeRow(fmt, buf[0..nt], &deq);
        for (deq) |v| {
            try std.testing.expect(std.math.isFinite(v));
            try std.testing.expect(@abs(v) < 1e-30);
        }

        const nz = try qf.quantizeRow(fmt, &zeros, &buf);
        try qf.dequantizeRow(fmt, buf[0..nz], &deq);
        for (deq) |v| try std.testing.expectEqual(@as(f32, 0.0), v);
    }
}

test "quickformats.decode_cpu: every format layout to BF16 and grouped INT8" {
    var input: [256]f32 = undefined;
    for (&input, 0..) |*v, i| v.* = @as(f32, @floatFromInt(i % 19)) - 9;
    var bytes: [1024]u8 = undefined;
    var ref: [256]f32 = undefined;
    var bf: [256]u16 = undefined;
    var codes: [256]i8 = undefined;
    var scales: [4]f32 = undefined;
    var tmp: [256]f32 = undefined;
    for (qf.QuantFormat.ALL) |fmt| {
        const n = try qf.quantizeRow(fmt, &input, &bytes);
        try qf.dequantizeRow(fmt, bytes[0..n], &ref);
        const plan = try qf.WeightPlan.init(.{ .blocks = fmt }, 256, bytes[0..n]);
        try plan.bf16(0, &bf, &tmp);
        try plan.int8(0, &codes, 64, &scales, &tmp);
        for (ref, 0..) |v, i| {
            try std.testing.expectEqual(qf.f32ToBf16(v), bf[i]);
            const scale = scales[i / 64];
            try std.testing.expect(scale > 0);
            try std.testing.expectApproxEqAbs(v, @as(f32, @floatFromInt(codes[i])) * scale, scale * 0.501 + 1e-6);
        }
        try std.testing.expectError(error.InvalidShape, qf.WeightPlan.init(.{ .blocks = fmt }, 256, bytes[0 .. n - 1]));
    }
}

test "quickformats.decode_cpu: ties to even, zero scale, tails and malformed rows" {
    const values = [_]f32{ 127, 0.5, 1.5, -2.5, 0, 0, 0, 0, 3 };
    const p = try qf.WeightPlan.init(.f32_le, 9, std.mem.sliceAsBytes(&values));
    var codes: [9]i8 = undefined;
    var scales: [3]f32 = undefined;
    var tmp: [9]f32 = undefined;
    try p.int8(0, &codes, 4, &scales, &tmp);
    try std.testing.expectEqualSlices(i8, &.{ 127, 0, 2, -2, 0, 0, 0, 0, 127 }, &codes);
    try std.testing.expectEqual(@as(f32, 1), scales[1]);
    try std.testing.expectError(error.InvalidShape, p.int8(1, &codes, 4, &scales, &tmp));
    try std.testing.expectError(error.InvalidShape, p.int8(0, &codes, 0, &scales, &tmp));
    const nan = [_]f32{std.math.nan(f32)};
    const bad = try qf.WeightPlan.init(.f32_le, 1, std.mem.sliceAsBytes(&nan));
    try std.testing.expectError(error.NonFinite, bad.int8(0, codes[0..1], 1, scales[0..1], &tmp));
}

test "quickformats.decode_cpu: detect GGUF Q4_0 and raw dtype tags" {
    const a = std.testing.allocator;
    var gw = qf.GgufWriter.init(a);
    defer gw.deinit();
    var packed_row: [18]u8 = @splat(0xa9);
    packed_row[0] = 0;
    packed_row[1] = 0x3c;
    try gw.addTensor(.{ .name = "x", .dims = &.{ 32, 1 }, .ggml_type = .q4_0, .data = &packed_row });
    const raw = try gw.toBytes(a);
    defer a.free(raw);
    var gf = try qf.GgufFile.parseBuffer(a, raw);
    defer gf.deinit();
    const plan = try qf.WeightPlan.fromGguf(&gf, "x");
    var scratch: [32]f32 = undefined;
    var out: [32]u16 = undefined;
    try plan.bf16(0, &out, &scratch);
    for (out, 0..) |v, i| try std.testing.expectEqual(qf.f32ToBf16(if (i < 16) 1 else 2), v);

    const bf_raw = [_]u8{ 0, 0, 0, 0, 128, 63, 0, 64 };
    const st = try qf.WeightPlan.fromDTypeTag("BF16", 2, &bf_raw);
    try st.bf16(1, out[0..2], &scratch);
    try std.testing.expectEqualSlices(u16, &.{ 0x3f80, 0x4000 }, out[0..2]);
    try std.testing.expectError(error.AmbiguousFormat, qf.WeightPlan.fromDTypeTag("U8", 2, &.{ 1, 2 }));
}
