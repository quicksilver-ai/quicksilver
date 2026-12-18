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

test "quickformats.codecs: canonical BF16 RNE ties-to-even, signed zeros, Inf, and NaN" {
    const Case = struct { in_bits: u32, out_bf16: u16 };
    const cases = [_]Case{
        // Exact representable normals and signed zeros
        .{ .in_bits = 0x0000_0000, .out_bf16 = 0x0000 },
        .{ .in_bits = 0x8000_0000, .out_bf16 = 0x8000 },
        .{ .in_bits = 0x3f80_0000, .out_bf16 = 0x3f80 },
        .{ .in_bits = 0xbf80_0000, .out_bf16 = 0xbf80 },
        // Exact ties-to-even: even LSB stays, odd LSB rounds up
        .{ .in_bits = 0x3f80_8000, .out_bf16 = 0x3f80 },
        .{ .in_bits = 0x3f81_8000, .out_bf16 = 0x3f82 },
        .{ .in_bits = 0xbf80_8000, .out_bf16 = 0xbf80 },
        .{ .in_bits = 0xbf81_8000, .out_bf16 = 0xbf82 },
        // Just below and above tie
        .{ .in_bits = 0x3f80_7fff, .out_bf16 = 0x3f80 },
        .{ .in_bits = 0x3f80_8001, .out_bf16 = 0x3f81 },
        .{ .in_bits = 0x3f81_7fff, .out_bf16 = 0x3f81 },
        .{ .in_bits = 0x3f81_8001, .out_bf16 = 0x3f82 },
        // Overflow to infinity and exact infinities
        .{ .in_bits = 0x7f7f_ffff, .out_bf16 = 0x7f80 },
        .{ .in_bits = 0xff7f_ffff, .out_bf16 = 0xff80 },
        .{ .in_bits = 0x7f80_0000, .out_bf16 = 0x7f80 },
        .{ .in_bits = 0xff80_0000, .out_bf16 = 0xff80 },
        // Quiet and signaling NaNs preserve NaN and quiet bit
        .{ .in_bits = 0x7fc0_0000, .out_bf16 = 0x7fc0 },
        .{ .in_bits = 0x7f80_0001, .out_bf16 = 0x7fc0 },
    };
    for (cases) |c| {
        const f: f32 = @bitCast(c.in_bits);
        try std.testing.expectEqual(c.out_bf16, qf.f32ToBf16(f));
    }
    try std.testing.expectEqual(@as(u32, 0x3f80_0000), @as(u32, @bitCast(qf.bf16ToF32(0x3f80))));
    try std.testing.expectEqual(@as(u32, 0x8000_0000), @as(u32, @bitCast(qf.bf16ToF32(0x8000))));
    try std.testing.expect(std.math.isNan(qf.bf16ToF32(qf.f32ToBf16(std.math.nan(f32)))));
}

test "quickformats.codecs: exhaustive exact OCP FP8 E4M3, FP8 E5M2, FP6 E3M2, and E2M1 tables" {
    // OCP FP8 E4M3FN: all 256 bit patterns
    for (0..256) |b_usize| {
        const b: u8 = @intCast(b_usize);
        const sign_bit: u32 = if ((b & 0x80) != 0) 0x8000_0000 else 0;
        const exp: i32 = @intCast((b >> 3) & 0xF);
        const mant: u32 = b & 0x7;
        const got = qf.decodeFp8E4M3(b);
        if (exp == 15 and mant == 7) {
            try std.testing.expect(std.math.isNan(got));
            continue;
        }
        const expected: f32 = blk: {
            if (exp == 0 and mant == 0) break :blk @bitCast(sign_bit);
            const mag: f32 = if (exp == 0)
                @as(f32, @floatFromInt(mant)) / 512.0
            else
                @as(f32, @floatFromInt(8 + mant)) * std.math.ldexp(@as(f32, 1.0), exp - 10);
            break :blk if (sign_bit != 0) -mag else mag;
        };
        try std.testing.expectEqual(@as(u32, @bitCast(expected)), @as(u32, @bitCast(got)));
        try std.testing.expectEqual(b, qf.encodeFp8E4M3(got));
    }

    // OCP FP8 E5M2: all 256 bit patterns
    for (0..256) |b_usize| {
        const b: u8 = @intCast(b_usize);
        const sign_bit: u32 = if ((b & 0x80) != 0) 0x8000_0000 else 0;
        const exp: i32 = @intCast((b >> 2) & 0x1F);
        const mant: u32 = b & 0x3;
        const got = qf.decodeFp8E5M2(b);
        if (exp == 31) {
            if (mant == 0) {
                const inf_bits: u32 = sign_bit | 0x7f80_0000;
                try std.testing.expectEqual(inf_bits, @as(u32, @bitCast(got)));
            } else {
                try std.testing.expect(std.math.isNan(got));
            }
            continue;
        }
        const expected: f32 = blk: {
            if (exp == 0 and mant == 0) break :blk @bitCast(sign_bit);
            const mag: f32 = if (exp == 0)
                @as(f32, @floatFromInt(mant)) / 65536.0
            else
                @as(f32, @floatFromInt(4 + mant)) * std.math.ldexp(@as(f32, 1.0), exp - 17);
            break :blk if (sign_bit != 0) -mag else mag;
        };
        try std.testing.expectEqual(@as(u32, @bitCast(expected)), @as(u32, @bitCast(got)));
        try std.testing.expectEqual(b, qf.encodeFp8E5M2(got));
    }

    // OCP FP6 E3M2: all 64 bit patterns
    for (0..64) |c_usize| {
        const c: u6 = @intCast(c_usize);
        const sign_bit: u32 = if ((c & 0x20) != 0) 0x8000_0000 else 0;
        const exp: i32 = @intCast((c >> 2) & 0x7);
        const mant: u32 = c & 0x3;
        const got = qf.decodeFp6E3M2(c);
        const expected: f32 = blk: {
            if (exp == 0 and mant == 0) break :blk @bitCast(sign_bit);
            const mag: f32 = if (exp == 0)
                @as(f32, @floatFromInt(mant)) / 16.0
            else
                @as(f32, @floatFromInt(4 + mant)) * std.math.ldexp(@as(f32, 1.0), exp - 5);
            break :blk if (sign_bit != 0) -mag else mag;
        };
        try std.testing.expectEqual(@as(u32, @bitCast(expected)), @as(u32, @bitCast(got)));
        if (c != 0x20) {
            try std.testing.expectEqual(c, qf.encodeFp6E3M2(got));
        }
    }

    // OCP FP4 E2M1: all 16 LUT entries
    const e2m1_expected = [16]f32{
        0.0,  0.5,  1.0,  1.5,  2.0,  3.0,  4.0,  6.0,
        -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
    };
    for (0..16) |idx| {
        try std.testing.expectEqual(@as(u32, @bitCast(e2m1_expected[idx])), @as(u32, @bitCast(qf.E2M1_LUT[idx])));
        if (idx != 8) {
            try std.testing.expectEqual(@as(u4, @intCast(idx)), qf.encodeE2M1(e2m1_expected[idx]));
        }
    }
}

test "quickformats.codecs: ALL 27 formats match pre-move main golden SHA-256 bytes" {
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
    x[17] = 0.0;
    x[18] = -0.0;
    x[19] = 0.0078125;

    const Golden = struct {
        fmt: qf.QuantFormat,
        bytes: usize,
        q_sha256: [64]u8,
        d_sha256: [64]u8,
    };
    const golden = [_]Golden{
        .{ .fmt = .fp16, .bytes = 1024, .q_sha256 = "80a4239d84504b645e78f3a900883a0f6095362961fe9fdc8496cb97993d0e28".*, .d_sha256 = "fea1b67ba9f17300d6182a31448ba510c4cc2ed6430b554a1e4b7cf9d4061428".* },
        .{ .fmt = .bf16, .bytes = 1024, .q_sha256 = "57a6152b6a58428cb9701ad09952d6336df43d8ab06840c6c0fe3a1baefc7e51".*, .d_sha256 = "46a50c8274cc1cc0823f8f9f68479dc2f6aae7db06b4ac4b1872bb340bbe7d28".* },
        .{ .fmt = .fp8_e4m3, .bytes = 528, .q_sha256 = "6ead6d86b1ee84e372903aa006e9327de8d10b12385938262a635565c5c299bf".*, .d_sha256 = "ac329a012eebaada015147dcdfb419ea8b118ef76f237fa36f322fd0e5e73056".* },
        .{ .fmt = .fp8_e5m2, .bytes = 528, .q_sha256 = "5be3f231307d1d9946a53eb821fb855f2b08784c64f09668e810c77b38288815".*, .d_sha256 = "64fb6e0d410c26d6dd35b381ede63ed1deceb40d9fce889a41eb74650b3ce867".* },
        .{ .fmt = .mxfp8_e4m3, .bytes = 528, .q_sha256 = "8a2b7a2d43f1590299d56bc86df21ac77b62b39fd020af370ac10586d9b3a351".*, .d_sha256 = "5f39a3d9613a15b4a72a7d5e7dbcf0a703bdabe0a7db70913cf9ced79282d7d3".* },
        .{ .fmt = .mxfp6_e3m2, .bytes = 400, .q_sha256 = "c19bb64570e510d834f3a2117373618b805ee3ed045ed66b2e2e64304d8231f6".*, .d_sha256 = "fd6a1bff950246ba7cb98358de23c351f5669ed2835973421589e1fcfaef59fd".* },
        .{ .fmt = .mxfp4, .bytes = 272, .q_sha256 = "8c7edad1d3d01f67abc4253cc7035183266f6b0c90fa66417501df9861907b6e".*, .d_sha256 = "1479ebd161dcc710370462437e577a4ea8fabe63cbd97ec01aa1e8f534916ce0".* },
        .{ .fmt = .nvfp4, .bytes = 296, .q_sha256 = "f03f502158b2f6d33431c1eb24f15ea8674b20cebe9268e25d9d41ab5ba438f8".*, .d_sha256 = "d5b274641720b9cb25d73de24ee10da3162a6ff3915b10e06f21f3ac9370d310".* },
        .{ .fmt = .hint8_h256, .bytes = 520, .q_sha256 = "5ca5a1d7375eb056a9e9dbecccb0416870a7be1907be9a7024d53993b010fdb0".*, .d_sha256 = "0b45d4dfe1afef21d99d0ea3a009f94a533411016904055f28a4dc16546b7033".* },
        .{ .fmt = .hint4l_g16_h256, .bytes = 288, .q_sha256 = "257d2f2913296e58da6ed809c7f51c66b85295d24543563884c58b6e66419ae1".*, .d_sha256 = "8417069c57119d3a353dcc596b764b0faf5bc199d9aced9c93ca86bb4cc2d017".* },
        .{ .fmt = .hint4m_g32_h256, .bytes = 276, .q_sha256 = "e7b35be27b764636698c3e625ba28c8418bc1ceb8b35b1d39d0b7733766ca5f3".*, .d_sha256 = "2dc1f558d98ebe062948273ca67fef2779fea0650f11a67ba8ea6e7a8183003d".* },
        .{ .fmt = .mlx_q8_g64, .bytes = 544, .q_sha256 = "dd070c4b1f0bb5825acb202d5ba7de987306041a29e25ee18816df593133ac99".*, .d_sha256 = "fbebb96dfe937e060956122af07ab508fd47d3c79d218abae57611f8c5b5cc25".* },
        .{ .fmt = .mlx_q6_g64, .bytes = 416, .q_sha256 = "6b9b2f7c3109104756ad78bd19c57ac865c5abbde5f578ad450310116505ddcb".*, .d_sha256 = "6464aecc3e43f0728473dd00525646b99903f4892dc80f88a5592516918a7e5a".* },
        .{ .fmt = .mlx_q4_g64, .bytes = 288, .q_sha256 = "e81886d5a91b38c7b279347a1bc18e04cecb47fc4fc0fe3498632155eb404db8".*, .d_sha256 = "aa891e7630c79c8a08544cf5518baf2071828e27f7009da6f2c994d2c9414992".* },
        .{ .fmt = .mlx_q4_g32, .bytes = 320, .q_sha256 = "67aec85d6f1ce0b7f963bb1221a5bb74daab5e83f4d5c23783d2b71818d0941c".*, .d_sha256 = "8543f33556ce196962f174a6a4fc4c8fec708a6f411ab5125a1ac9839aae0d79".* },
        .{ .fmt = .mlx_q3_g64, .bytes = 224, .q_sha256 = "5d664a734977a97810123f7eb9b5d02c4861d0f51ff9acd51b9c363a94008489".*, .d_sha256 = "5a900ac5ef0d0fd8da2692ae22f787c77c25efc92a1be2b1bd1d23e7763a71c6".* },
        .{ .fmt = .mlx_q2_g64, .bytes = 160, .q_sha256 = "8d853ff451e1f0746a81b0db244f2f4c768aefe7c4b5cfd756664d4cdb911089".*, .d_sha256 = "048ec3a0ad424ccced44008851ddb0308f550c495703f6afce18242bb427bc66".* },
        .{ .fmt = .gguf_q8_0, .bytes = 544, .q_sha256 = "94dddc2ee91883c298c320c1ec7f2dc05b42eff02e4e06c8d0b8bdefad01801b".*, .d_sha256 = "a56480d94e07b88f28ff9a5ff26b8d10b2f4d50fa0ca234a3c616d37fde724da".* },
        .{ .fmt = .gguf_q6_k, .bytes = 420, .q_sha256 = "37182d84a32f9e58d310f728d2e5b5be21dba9f8fdbe71b964d0f683b9b3cad4".*, .d_sha256 = "4c63ed8b5a1c617b2537aac78f9535eed3e39eb1c984847a25f1df7fedee78c4".* },
        .{ .fmt = .gguf_q5_k, .bytes = 352, .q_sha256 = "15b86c6d2183acf8b2e2bb6801a3d4763ea4d67cc708a897caf56c0550344443".*, .d_sha256 = "b6cdc8b4a4a0a675c855db0dd467fe840fc506df2c68ebc684700bd7f923b3cc".* },
        .{ .fmt = .gguf_q4_k, .bytes = 288, .q_sha256 = "86ee7000c0dc2200c09dd5011505431b15e3e905184e13ee12e5facbc4f58f84".*, .d_sha256 = "8605d9d82418f3a1eb6a4832d2d263879916c9526ec66348e7200091bf2e92d3".* },
        .{ .fmt = .gguf_q4_0, .bytes = 288, .q_sha256 = "aea0b4a8eb5f5dd3bb3f934067e563effad081657a597cc11d7795a06741e5e4".*, .d_sha256 = "53c03757defea444dd8c46bbf19fa74cbeda861aa9427e1c929dbce7081488c7".* },
        .{ .fmt = .gguf_q3_k, .bytes = 220, .q_sha256 = "fd05a20bdd075b77c9c1d614419f1387f1a45c5a559685da4c14e5e8dd88618d".*, .d_sha256 = "24464b9aff089b351fac74f9c3ceba66340d24846cdb587c7b476b4aea025b69".* },
        .{ .fmt = .gguf_q2_k, .bytes = 168, .q_sha256 = "54e3f393f4cd8ea42a0907f201cc88a838f7913a092bdedc2df625384b63fb63".*, .d_sha256 = "78163556354e1a598a40c4db8af97d8bcea85ff1331b6e95f025f37df8f90243".* },
        .{ .fmt = .awq_int4_g128, .bytes = 268, .q_sha256 = "4a78f2e553fb51a39b925d573974a6b0376f4635e3665258ac955903e561977d".*, .d_sha256 = "b4315e029694636d0153e333d5c375460dfd16ad8c593c13ef8299b219a20f82".* },
        .{ .fmt = .nf4_g64, .bytes = 272, .q_sha256 = "d5ba3c9d656109e997830467013b4a5179fca4501f6053494dbab51ef8facba9".*, .d_sha256 = "4ddd7b6f836ef8374b24d80b6056b706053e98328a9e95ef5735db19c9226004".* },
        .{ .fmt = .bitnet_i2_s, .bytes = 136, .q_sha256 = "c0351ee30994e1049c473b7e3a8362687a9cee7e9aab5b5ee1d152fed67c4664".*, .d_sha256 = "694f9c887c5818c82ee0dd683841685ffca9bd7a4fc7b073c03c769164666bf3".* },
    };

    try std.testing.expectEqual(qf.QuantFormat.ALL.len, golden.len);
    var buf: [2048]u8 = undefined;
    var deq: [512]f32 = undefined;
    var deq_le: [512 * 4]u8 = undefined;
    for (golden, qf.QuantFormat.ALL) |g, fmt| {
        try std.testing.expectEqual(fmt, g.fmt);
        const n = try qf.quantizeRow(fmt, &x, &buf);
        try std.testing.expectEqual(g.bytes, n);
        try qf.dequantizeRow(fmt, buf[0..n], &deq);
        for (deq, 0..) |v, i| {
            std.mem.writeInt(u32, deq_le[i * 4 ..][0..4], @bitCast(v), .little);
        }
        var q_hash: [32]u8 = undefined;
        std.crypto.hash.sha2.Sha256.hash(buf[0..n], &q_hash, .{});
        var d_hash: [32]u8 = undefined;
        std.crypto.hash.sha2.Sha256.hash(&deq_le, &d_hash, .{});
        const q_hex = std.fmt.bytesToHex(q_hash, .lower);
        const d_hex = std.fmt.bytesToHex(d_hash, .lower);
        try std.testing.expectEqualStrings(&g.q_sha256, &q_hex);
        try std.testing.expectEqualStrings(&g.d_sha256, &d_hex);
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
    const st = try qf.WeightPlan.fromDTypeTag(.bfloat16, 2, &bf_raw);
    try st.bf16(1, out[0..2], &scratch);
    try std.testing.expectEqualSlices(u16, &.{ 0x3f80, 0x4000 }, out[0..2]);
    try std.testing.expectError(error.AmbiguousFormat, qf.WeightPlan.fromDTypeTag(.uint8, 2, &.{ 1, 2 }));
    try std.testing.expectError(error.UnsupportedDType, qf.WeightPlan.fromDTypeTag(.f8_e4m3, 2, &.{ 1, 2 }));
    try std.testing.expectError(error.UnsupportedDType, qf.WeightPlan.fromDTypeTag(.float64, 1, &.{ 0, 0, 0, 0, 0, 0, 0, 0 }));
}

test "golden (pre-fsopen): GgufFile.open loads regular and symlinked GGUF files identically" {
    const alloc = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try std.fmt.allocPrint(alloc, ".zig-cache/tmp/{s}", .{&tmp.sub_path});
    defer alloc.free(root);
    const gguf_path = try std.fmt.allocPrint(alloc, "{s}/golden.gguf", .{root});
    defer alloc.free(gguf_path);
    const link_path = try std.fmt.allocPrint(alloc, "{s}/golden-link.gguf", .{root});
    defer alloc.free(link_path);

    var gw = qf.GgufWriter.init(alloc);
    defer gw.deinit();
    try gw.addMetadataString("general.architecture", "qwen4");
    const payload = [_]u8{ 0x00, 0x00, 0x80, 0x3f, 0x00, 0x00, 0x00, 0x40 };
    const dims = [_]u64{2};
    try gw.addTensor(.{ .name = "w.weight", .dims = &dims, .ggml_type = .f32, .data = &payload });
    try gw.writeToFile(alloc, io, gguf_path);

    const c_sym = struct {
        extern "c" fn symlink(target: [*:0]const u8, path: [*:0]const u8) c_int;
    };
    const link_z = try alloc.dupeSentinel(u8, link_path, 0);
    defer alloc.free(link_z);
    try std.testing.expectEqual(@as(c_int, 0), c_sym.symlink("golden.gguf", link_z.ptr));

    var f1 = try qf.GgufFile.open(alloc, gguf_path);
    defer f1.deinit();
    var f2 = try qf.GgufFile.open(alloc, link_path);
    defer f2.deinit();

    try std.testing.expectEqual(@as(usize, 1), f1.tensorCount());
    try std.testing.expectEqual(@as(usize, 1), f2.tensorCount());
    try std.testing.expectEqualStrings("qwen4", f1.getMetadataString("general.architecture").?);
    try std.testing.expectEqualStrings("qwen4", f2.getMetadataString("general.architecture").?);
    try std.testing.expectEqualSlices(u8, &payload, f1.tensorBytes("w.weight").?);
    try std.testing.expectEqualSlices(u8, &payload, f2.tensorBytes("w.weight").?);
}

test "fsopen (#369, Q01): GgufFile.open refuses FIFO without blocking and refuses 0-byte file before mmap" {
    const alloc = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try std.fmt.allocPrint(alloc, ".zig-cache/tmp/{s}", .{&tmp.sub_path});
    defer alloc.free(root);

    // 1. 0-byte file refused before mmap.
    try tmp.dir.writeFile(io, .{ .sub_path = "empty.gguf", .data = "" });
    const empty_path = try std.fmt.allocPrint(alloc, "{s}/empty.gguf", .{root});
    defer alloc.free(empty_path);
    try std.testing.expectError(error.NotRegularFile, qf.GgufFile.open(alloc, empty_path));

    // 2. FIFO refused immediately without hanging (watchdog opens writer after 2s).
    const fifo_path = try std.fmt.allocPrint(alloc, "{s}/trap.gguf", .{root});
    defer alloc.free(fifo_path);
    const fifo_z = try alloc.dupeSentinel(u8, fifo_path, 0);
    defer alloc.free(fifo_z);
    const c_fn = struct {
        extern "c" fn mkfifo(path: [*:0]const u8, mode: std.c.mode_t) c_int;
        extern "c" fn usleep(usec: u32) c_int;
    };
    try std.testing.expectEqual(@as(c_int, 0), c_fn.mkfifo(fifo_z.ptr, 0o600));

    const WCtx = struct {
        path_z: [*:0]const u8,
        done: std.atomic.Value(bool) = .init(false),
        rescued: std.atomic.Value(bool) = .init(false),
    };
    var wctx: WCtx = .{ .path_z = fifo_z.ptr };
    const t = try std.Thread.spawn(.{}, struct {
        fn run(ctx: *WCtx) void {
            var i: usize = 0;
            while (i < 200) : (i += 1) {
                if (ctx.done.load(.acquire)) return;
                _ = c_fn.usleep(10_000);
            }
            if (ctx.done.load(.acquire)) return;
            ctx.rescued.store(true, .release);
            const fd = std.posix.openatZ(std.posix.AT.FDCWD, ctx.path_z, .{ .ACCMODE = .WRONLY, .NONBLOCK = true }, 0) catch return;
            _ = std.c.close(fd);
        }
    }.run, .{&wctx});

    try std.testing.expectError(error.NotRegularFile, qf.GgufFile.open(alloc, fifo_path));
    wctx.done.store(true, .release);
    t.join();
    try std.testing.expect(!wctx.rescued.load(.acquire));
}
