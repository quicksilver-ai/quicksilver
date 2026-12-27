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

/// The HINT rule of the served kernels, written without the codecs under test (#1895). The tables and the width of the
/// group selectors come from the kernel sources.
const ServedHint = struct {
    const KERNEL_H = @embedFile("served_qs_kernel_h");
    const LOADERS = @embedFile("served_hint_loaders");

    /// 8 for HINT8, else 4.
    bits: u32,
    group: usize = 256,
    selector_bytes: usize = 0,
    lut: [256]i8 = @splat(0),

    fn init(fmt: qf.QuantFormat) !ServedHint {
        const name: []const u8, const loader: []const u8, const group: usize = switch (fmt) {
            .hint4l_g16_h256 => .{ "qs_hint4_lut_g16", "struct Hint4lG16TgpWeightLoader", 16 },
            .hint4m_g32_h256 => .{ "qs_hint4_lut_g32", "struct Hint4mG32TgpWeightLoader", 32 },
            else => return .{ .bits = 8 },
        };
        var self: ServedHint = .{ .bits = 4, .group = group };
        const body = LOADERS[std.mem.indexOf(u8, LOADERS, loader).?..];
        const decl = body[0..std.mem.indexOf(u8, body, "* ms_ptr = b.qs__op_mscales;").?];
        self.selector_bytes = if (std.mem.endsWith(u8, decl, "qs_u64")) 8 else if (std.mem.endsWith(u8, decl, "qs_u32")) 4 else return error.UnknownSelector;
        var buf: [64]u8 = undefined;
        const at = std.mem.lastIndexOf(u8, KERNEL_H, try std.fmt.bufPrint(&buf, "{s}[256] = {{", .{name})).?;
        const table = KERNEL_H[std.mem.indexOfScalarPos(u8, KERNEL_H, at, '\n').?..];
        var it = std.mem.tokenizeAny(u8, table[0..std.mem.indexOfScalar(u8, table, '}').?], ", \n#endif");
        for (&self.lut) |*v| v.* = try std.fmt.parseInt(i8, it.next().?, 10);
        try std.testing.expectEqual(null, it.next());
        return self;
    }

    fn blockBytes(self: ServedHint) usize {
        return 256 * self.bits / 8 + self.selector_bytes + 4;
    }

    /// `qs_fwht::splitmix64_sign`.
    fn sign(k: usize) f64 {
        var z = @as(u64, k) +% 0x9E3779B97F4A7C15;
        z = (z ^ (z >> 30)) *% 0xBF58476D1CE4E5B9;
        z = (z ^ (z >> 27)) *% 0x94D049BB133111EB;
        return if ((z ^ (z >> 31)) & 1 == 0) 1.0 else -1.0;
    }

    fn decode(self: ServedHint, bytes: []const u8, dst: []f32) void {
        for (0..dst.len / 256) |b| {
            const blk = bytes[b * self.blockBytes() ..][0..self.blockBytes()];
            const scale: f32 = @bitCast(std.mem.readInt(u32, blk[blk.len - 4 ..][0..4], .little));
            var rot: [256]f64 = undefined;
            for (&rot, 0..) |*r, i| {
                const q: i8 = if (self.bits == 8) @bitCast(blk[i]) else blk4: {
                    const nibble = if (i & 1 == 0) blk[i / 2] & 0xF else blk[i / 2] >> 4;
                    const g = i / self.group;
                    const pair = blk[128 + g / 2];
                    const selector = if (g & 1 == 0) pair & 0xF else pair >> 4;
                    break :blk4 self.lut[@as(usize, selector) * 16 + nibble];
                };
                r.* = @as(f64, @floatFromInt(q)) * scale;
            }
            for (dst[b * 256 ..][0..256], 0..) |*d, k| {
                var sum: f64 = 0;
                for (rot, 0..) |r, j| sum += if (@popCount(k & j) & 1 == 0) r else -r;
                d.* = @floatCast(sum / 16.0 * sign(b * 256 + k));
            }
        }
    }
};

test "quickformats (#1895): HINT rows have the block size and the values that the served kernels read" {
    // The constants of the served sign rule.
    for ([_][]const u8{ "0x9E3779B97F4A7C15ull", "0xBF58476D1CE4E5B9ull", "0x94D049BB133111EBull" }) |c| {
        try std.testing.expect(std.mem.indexOf(u8, ServedHint.KERNEL_H, c) != null);
    }
    var ones: [768]f32 = @splat(1.0);
    var wave: [768]f32 = undefined;
    for (&wave, 0..) |*v, i| v.* = @sin(@as(f32, @floatFromInt(i)) * 0.17) * 1.8 + @cos(@as(f32, @floatFromInt(i)) * 0.05) * 0.4;
    var wrong = false;
    for ([_]struct { fmt: qf.QuantFormat, limit: f64 }{
        .{ .fmt = .hint8_h256, .limit = 0.01 },
        .{ .fmt = .hint4l_g16_h256, .limit = 0.12 },
        .{ .fmt = .hint4m_g32_h256, .limit = 0.12 },
    }) |c| {
        const served = try ServedHint.init(c.fmt);
        if (served.blockBytes() != c.fmt.blockBytes()) {
            std.debug.print("{s}: a block has {d} bytes, the served kernels read {d}\n", .{ c.fmt.name(), c.fmt.blockBytes(), served.blockBytes() });
            wrong = true;
        }
        for ([_][]const f32{ &ones, &wave }, [_][]const u8{ "ones", "wave" }) |row, name| {
            var bytes: [3 * 264]u8 = undefined;
            const n = try qf.quantizeRow(c.fmt, row, &bytes);
            var got: [768]f32 = undefined;
            served.decode(&bytes, &got);
            var own: [768]f32 = undefined;
            try qf.dequantizeRow(c.fmt, bytes[0..n], &own);
            var err: f64 = 0;
            var apart: f64 = 0;
            for (row, got, own) |w, g, o| {
                err += (w - g) * (w - g);
                apart = @max(apart, @abs(g - o));
            }
            err = @sqrt(err / 768);
            if (!(err < c.limit) or !(apart < 1e-5)) {
                std.debug.print("{s} {s}: the served values are {d:.3} (rms) from the source and up to {d:.6} from our own decoder\n", .{ c.fmt.name(), name, err, apart });
                wrong = true;
            }
        }
    }
    try std.testing.expect(!wrong);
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

test "quickformats.registry: all 30 formats round-trip names, parse aliases, and report block geometry" {
    try std.testing.expectEqual(@as(usize, 30), qf.QuantFormat.ALL.len);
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
    try std.testing.expectEqual(qf.QuantFormat.fp32, qf.GgmlType.f32.toQuantFormat().?);
    try std.testing.expectEqual(qf.GgmlType.f32, qf.GgmlType.fromQuantFormat(.fp32).?);
    try std.testing.expectEqual(qf.QuantFormat.gguf_q4_k, qf.GgmlType.q4_k.toQuantFormat().?);
    try std.testing.expectEqual(qf.GgmlType.q8_0, qf.GgmlType.fromQuantFormat(.gguf_q8_0).?);
    try std.testing.expectEqual(@as(usize, 36), qf.GgmlType.q8_1.blockBytes());
    try std.testing.expectEqual(@as(usize, 40), qf.QuantFormat.q8_1_f32.blockBytes());
    try std.testing.expect(qf.GgmlType.q8_1.toQuantFormat() == null);
    try std.testing.expect(qf.GgmlType.fromQuantFormat(.q8_1_f32) == null);
    try std.testing.expect(qf.GgmlType.q4_1.toQuantFormat() == null);
    try std.testing.expect(qf.GgmlType.fromQuantFormat(.nvfp4) == null);
    // IQ4_NL (ggml-org/llama.cpp@3a4d30417d94 ggml/include/ggml.h:239, ggml-common.h:447-452).
    try std.testing.expectEqual(@as(u32, 20), @intFromEnum(qf.GgmlType.iq4_nl));
    try std.testing.expectEqual(@as(usize, 32), qf.GgmlType.iq4_nl.blockSize());
    try std.testing.expectEqual(@as(usize, 18), qf.GgmlType.iq4_nl.blockBytes());
    try std.testing.expect(qf.GgmlType.iq4_nl.toQuantFormat() == null);
    try std.testing.expectEqual(@as(usize, 36), try qf.tensorByteLen(.iq4_nl, &.{ 32, 2 }));
    try std.testing.expectError(error.InvalidTensorShape, qf.tensorByteLen(.iq4_nl, &.{ 30, 1 }));

    // Exhaustive cross-check across all GgmlType and QuantFormat tags.
    var mapped_count: usize = 0;
    for (std.meta.tags(qf.GgmlType)) |gt| {
        try std.testing.expect(gt.blockSize() > 0 and gt.blockBytes() > 0);
        if (gt.toQuantFormat()) |fmt| {
            mapped_count += 1;
            try std.testing.expectEqual(gt, qf.GgmlType.fromQuantFormat(fmt).?);
            try std.testing.expectEqual(fmt.blockSize(), gt.blockSize());
            try std.testing.expectEqual(fmt.blockBytes(), gt.blockBytes());
        }
    }
    var reverse_count: usize = 0;
    for (std.meta.tags(qf.QuantFormat)) |fmt| {
        if (qf.GgmlType.fromQuantFormat(fmt)) |gt| {
            reverse_count += 1;
            try std.testing.expectEqual(fmt, gt.toQuantFormat().?);
            try std.testing.expectEqual(fmt.blockSize(), gt.blockSize());
            try std.testing.expectEqual(fmt.blockBytes(), gt.blockBytes());
        }
    }
    try std.testing.expectEqual(mapped_count, reverse_count);
    try std.testing.expectEqual(@as(usize, 11), mapped_count);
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
        .{ .fmt = .fp32, .bytes = 2048, .q_sha256 = "25c098e833c20f6730f9b5c978c07a538588dadadaae551b59451be5acf12a21".*, .d_sha256 = "25c098e833c20f6730f9b5c978c07a538588dadadaae551b59451be5acf12a21".* },
        .{ .fmt = .fp16, .bytes = 1024, .q_sha256 = "80a4239d84504b645e78f3a900883a0f6095362961fe9fdc8496cb97993d0e28".*, .d_sha256 = "fea1b67ba9f17300d6182a31448ba510c4cc2ed6430b554a1e4b7cf9d4061428".* },
        .{ .fmt = .bf16, .bytes = 1024, .q_sha256 = "57a6152b6a58428cb9701ad09952d6336df43d8ab06840c6c0fe3a1baefc7e51".*, .d_sha256 = "46a50c8274cc1cc0823f8f9f68479dc2f6aae7db06b4ac4b1872bb340bbe7d28".* },
        .{ .fmt = .fp8_e4m3, .bytes = 528, .q_sha256 = "6ead6d86b1ee84e372903aa006e9327de8d10b12385938262a635565c5c299bf".*, .d_sha256 = "ac329a012eebaada015147dcdfb419ea8b118ef76f237fa36f322fd0e5e73056".* },
        .{ .fmt = .fp8_e5m2, .bytes = 528, .q_sha256 = "5be3f231307d1d9946a53eb821fb855f2b08784c64f09668e810c77b38288815".*, .d_sha256 = "64fb6e0d410c26d6dd35b381ede63ed1deceb40d9fce889a41eb74650b3ce867".* },
        .{ .fmt = .mxfp8_e4m3, .bytes = 528, .q_sha256 = "8a2b7a2d43f1590299d56bc86df21ac77b62b39fd020af370ac10586d9b3a351".*, .d_sha256 = "5f39a3d9613a15b4a72a7d5e7dbcf0a703bdabe0a7db70913cf9ced79282d7d3".* },
        // #401 RNE ties-to-even: x[42] = 5.5 scales to 22.0 (exact midpoint of FP6 E3M2 codes 29=20.0 and 30=24.0), rounding to even code 30.
        .{ .fmt = .mxfp6_e3m2, .bytes = 400, .q_sha256 = "3bfafd0cc1c2bd6401ba26c1ed5100cc2571cc560976992693d67049aaa26b8b".*, .d_sha256 = "b250a37340e92f2dff6a7eee88ffdb8df815c04e111b7af29ea0a82197406401".* },
        // #922 PD6: encodeE2M1 preserves -0.0 sign bit (`0x8`, matching MLX fp4.h), updating x[18] = -0.0 nibble 0x0 -> 0x8.
        .{ .fmt = .mxfp4, .bytes = 272, .q_sha256 = "adfc453a4218717632718229467bc68630af17bbf18a049e2f9e55645dc91867".*, .d_sha256 = "c175d6dce7ac79f771c644b71030c86806a52bc579485dcbf09398381930d806".* },
        .{ .fmt = .nvfp4, .bytes = 296, .q_sha256 = "4ad4eefdf2e7e81b9eaf053513961e32c430e586f423fbfda3726161e87aceff".*, .d_sha256 = "b8c0ed524593f33e6568e8e55eba422c49a8afd52ca122b32cc5e79bfbbe49c4".* },
        .{ .fmt = .hint8_h256, .bytes = 520, .q_sha256 = "52318d0f07fe2d7522cbfed479d7154a65893e6c161d94b53a6aa82ff7a65732".*, .d_sha256 = "954906692080d78c2a74bcd53302ec2e5d0d8c7c63d2f88f779a097749c6092b".* },
        .{ .fmt = .hint4l_g16_h256, .bytes = 280, .q_sha256 = "1ffc5016810765984c088b0ae9d08c6b6cad5ccc82b6d7aff09aad0417b44b65".*, .d_sha256 = "bdf9e990e8d4c92ea4adee02313242583094fe2db7cb60984e625943639fb3fe".* },
        .{ .fmt = .hint4m_g32_h256, .bytes = 272, .q_sha256 = "4b39b7ffbd53d8da71ba4f03c88092ef6ce7550916f2502d4c733f0e6e52f8a5".*, .d_sha256 = "77dbe7f58d38e6aeb6c4e599cdaf47d934555709e81a6ec332e7823c3accb4a6".* },
        .{ .fmt = .mlx_q8_g64, .bytes = 544, .q_sha256 = "dd070c4b1f0bb5825acb202d5ba7de987306041a29e25ee18816df593133ac99".*, .d_sha256 = "fbebb96dfe937e060956122af07ab508fd47d3c79d218abae57611f8c5b5cc25".* },
        .{ .fmt = .mlx_q6_g64, .bytes = 416, .q_sha256 = "6b9b2f7c3109104756ad78bd19c57ac865c5abbde5f578ad450310116505ddcb".*, .d_sha256 = "6464aecc3e43f0728473dd00525646b99903f4892dc80f88a5592516918a7e5a".* },
        .{ .fmt = .mlx_q4_g64, .bytes = 288, .q_sha256 = "e81886d5a91b38c7b279347a1bc18e04cecb47fc4fc0fe3498632155eb404db8".*, .d_sha256 = "aa891e7630c79c8a08544cf5518baf2071828e27f7009da6f2c994d2c9414992".* },
        .{ .fmt = .mlx_q4_g32, .bytes = 320, .q_sha256 = "67aec85d6f1ce0b7f963bb1221a5bb74daab5e83f4d5c23783d2b71818d0941c".*, .d_sha256 = "8543f33556ce196962f174a6a4fc4c8fec708a6f411ab5125a1ac9839aae0d79".* },
        .{ .fmt = .mlx_q3_g64, .bytes = 224, .q_sha256 = "5d664a734977a97810123f7eb9b5d02c4861d0f51ff9acd51b9c363a94008489".*, .d_sha256 = "5a900ac5ef0d0fd8da2692ae22f787c77c25efc92a1be2b1bd1d23e7763a71c6".* },
        .{ .fmt = .mlx_q2_g64, .bytes = 160, .q_sha256 = "8d853ff451e1f0746a81b0db244f2f4c768aefe7c4b5cfd756664d4cdb911089".*, .d_sha256 = "048ec3a0ad424ccced44008851ddb0308f550c495703f6afce18242bb427bc66".* },
        .{ .fmt = .gguf_q8_0, .bytes = 544, .q_sha256 = "94dddc2ee91883c298c320c1ec7f2dc05b42eff02e4e06c8d0b8bdefad01801b".*, .d_sha256 = "a56480d94e07b88f28ff9a5ff26b8d10b2f4d50fa0ca234a3c616d37fde724da".* },
        .{ .fmt = .q8_1_f32, .bytes = 640, .q_sha256 = "aa8584ecb571c3d4c417676554011111f3729be708bb632fb089a1e2ab914b2f".*, .d_sha256 = "1111401fadcae1947ff76d3948afaf08ecec84626c8e85c88d58b6a0912054db".* },
        .{ .fmt = .gguf_q6_k, .bytes = 420, .q_sha256 = "37182d84a32f9e58d310f728d2e5b5be21dba9f8fdbe71b964d0f683b9b3cad4".*, .d_sha256 = "4c63ed8b5a1c617b2537aac78f9535eed3e39eb1c984847a25f1df7fedee78c4".* },
        .{ .fmt = .gguf_q5_k, .bytes = 352, .q_sha256 = "15b86c6d2183acf8b2e2bb6801a3d4763ea4d67cc708a897caf56c0550344443".*, .d_sha256 = "b6cdc8b4a4a0a675c855db0dd467fe840fc506df2c68ebc684700bd7f923b3cc".* },
        .{ .fmt = .gguf_q4_k, .bytes = 288, .q_sha256 = "86ee7000c0dc2200c09dd5011505431b15e3e905184e13ee12e5facbc4f58f84".*, .d_sha256 = "8605d9d82418f3a1eb6a4832d2d263879916c9526ec66348e7200091bf2e92d3".* },
        .{ .fmt = .gguf_q4_0, .bytes = 288, .q_sha256 = "aea0b4a8eb5f5dd3bb3f934067e563effad081657a597cc11d7795a06741e5e4".*, .d_sha256 = "53c03757defea444dd8c46bbf19fa74cbeda861aa9427e1c929dbce7081488c7".* },
        .{ .fmt = .gguf_q3_k, .bytes = 220, .q_sha256 = "fd05a20bdd075b77c9c1d614419f1387f1a45c5a559685da4c14e5e8dd88618d".*, .d_sha256 = "24464b9aff089b351fac74f9c3ceba66340d24846cdb587c7b476b4aea025b69".* },
        .{ .fmt = .gguf_q2_k, .bytes = 168, .q_sha256 = "54e3f393f4cd8ea42a0907f201cc88a838f7913a092bdedc2df625384b63fb63".*, .d_sha256 = "78163556354e1a598a40c4db8af97d8bcea85ff1331b6e95f025f37df8f90243".* },
        .{ .fmt = .gguf_iq4_xs, .bytes = 272, .q_sha256 = "04ff8ff973d9ed4075e6fe08d199b6ca21ad8e81bd44fd0894b60cac78d469db".*, .d_sha256 = "eee3d1a033fe0fdf95bf0273e50cba9d0cda4dca31a8632072782cc4d340fc5d".* },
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

test "quickformats.codecs: Q4_K gives each of the 8 sub-blocks its own scale and min (hand-worked)" {
    // Worked by hand from llama.cpp's definition (ggml-quants.c, get_scale_min_k4 and dequantize_row_q4_K), not from our decoder.
    // gguflib, which stock MLX uses, decodes sub-blocks 1, 3, 5 and 7 with the scale and min of the sub-block before them.
    var blk: [144]u8 = undefined;
    std.mem.writeInt(u16, blk[0..2], 0x34CD, .little); // scale of scales = 1229/4096
    std.mem.writeInt(u16, blk[2..4], 0x319A, .little); // scale of mins = 717/4096
    blk[4..16].* = .{ 17, 46, 75, 104, 133, 162, 191, 220, 249, 22, 51, 80 };
    for (blk[16..], 0..) |*b, i| b.* = @truncate(i * 19 + 7);
    const scales = [8]i32{ 17, 46, 11, 40, 9, 6, 19, 16 };
    const mins = [8]i32{ 5, 34, 63, 28, 47, 33, 35, 53 };

    var got: [256]f32 = undefined;
    try qf.dequantizeRow(.gguf_q4_k, &blk, &got);
    for (got, 0..) |v, i| {
        const j = i / 32;
        const b: i32 = blk[16 + (j / 2) * 32 + i % 32];
        const q = if (j % 2 == 0) b & 15 else b >> 4;
        const want: f32 = @floatFromInt(1229 * scales[j] * q - 717 * mins[j]);
        try std.testing.expectEqual(want / 4096.0, v);
    }
    // The first weight of each sub-block, times 4096.
    const first = [8]f32{ 142666, -24378, 49462, 274884, 43728, 64827, 138362, 1327 };
    for (first, 0..) |want, j| try std.testing.expectEqual(want / 4096.0, got[j * 32]);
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
            .fp32, .fp16, .bf16, .fp8_e4m3, .fp8_e5m2, .mxfp8_e4m3, .hint8_h256, .mlx_q8_g64, .gguf_q8_0, .q8_1_f32 => 0.995,
            .mxfp6_e3m2, .mlx_q6_g64, .gguf_q6_k, .gguf_q5_k => 0.99,
            .hint4l_g16_h256, .hint4m_g32_h256, .nvfp4, .mlx_q4_g64, .mlx_q4_g32, .gguf_q4_k, .gguf_q4_0, .gguf_iq4_xs, .mxfp4, .awq_int4_g128, .nf4_g64 => 0.95,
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

// ── #181: WeightDescriptor, mixed-format detection, and expert collections ──

fn hasDiag(
    diags: []const qf.Diagnostic,
    tensor_name: []const u8,
    field: []const u8,
) bool {
    for (diags) |d| {
        if (std.mem.eql(u8, d.tensor_name, tensor_name) and std.mem.eql(u8, d.field, field)) {
            return true;
        }
    }
    return false;
}

fn makeTestWeight(
    name: []const u8,
    shape: []const u64,
    enc: qf.Encoding,
    byte_len: u64,
) qf.WeightDescriptor {
    var logical: [qf.descriptor.MAX_DIMS]u64 = .{ 0, 0, 0, 0, 0, 0, 0, 0 };
    for (shape, 0..) |d, i| logical[i] = d;
    return .{
        .name = name,
        .logical_shape = logical,
        .logical_ndim = @intCast(shape.len),
        .encoding = enc,
        .storage = .{
            .data = .{
                .name = name,
                .shard_idx = 0,
                .byte_offset = 0,
                .byte_len = byte_len,
                .storage_dtype = .{ .safetensors = .bfloat16 },
                .storage_shape = logical,
                .ndim = @intCast(shape.len),
            },
        },
        .total_bytes = byte_len,
    };
}

test "quickformats.detect: raw U8, I8, and U32 tensors without metadata are refused" {
    const a = std.testing.allocator;
    const json =
        \\{
        \\  "raw_u8":  {"dtype": "U8",  "shape": [4, 16], "data_offsets": [0, 64]},
        \\  "raw_i8":  {"dtype": "I8",  "shape": [4, 16], "data_offsets": [64, 128]},
        \\  "raw_u32": {"dtype": "U32", "shape": [4, 4],  "data_offsets": [128, 192]},
        \\  "norm_bf": {"dtype": "BF16","shape": [16],    "data_offsets": [192, 224]}
        \\}
    ;
    var hdr = try qf.parseHeaderJson(a, json, 224);
    defer hdr.deinit();

    var res = try qf.detectSafetensorsSingle(a, &hdr, null, null);
    defer res.deinit();

    try std.testing.expect(!res.isOk());
    try std.testing.expect(hasDiag(res.diagnostics, "raw_u8", "encoding"));
    try std.testing.expect(hasDiag(res.diagnostics, "raw_i8", "encoding"));
    try std.testing.expect(hasDiag(res.diagnostics, "raw_u32", "encoding"));

    const norm = res.findWeight("norm_bf") orelse return error.MissingWeight;
    try std.testing.expect(norm.encoding.format.eql(.{ .dense = .bfloat16 }));
    try std.testing.expect(norm.encoding.precision_sensitive);
    try std.testing.expect(norm.encoding.canDecodeCpu());
}

test "quickformats.detect: unknown quant_method, conflicting configs, and unsupported families refused" {
    const a = std.testing.allocator;
    const st_json =
        \\{"w.weight": {"dtype": "BF16", "shape": [4, 8], "data_offsets": [0, 64]}}
    ;
    var hdr = try qf.parseHeaderJson(a, st_json, 64);
    defer hdr.deinit();

    // Unknown quant_method ("hqq") refused at checkpoint level.
    {
        var cfg = try qf.config_json.Config.parse(a, "{\"quantization_config\": {\"quant_method\": \"hqq\"}}");
        defer cfg.deinit();
        var res = try qf.detectSafetensorsSingle(a, &hdr, &cfg, null);
        defer res.deinit();
        try std.testing.expect(!res.isOk());
        try std.testing.expect(hasDiag(res.diagnostics, "", "quant_method"));
    }

    // Conflicting config blocks (MLX + HINT) refused.
    {
        var cfg = try qf.config_json.Config.parse(
            a,
            "{\"quantization\": {\"bits\": 4, \"group_size\": 64}, \"hint8_quant\": {\"format\": \"hint8\"}}",
        );
        defer cfg.deinit();
        var res = try qf.detectSafetensorsSingle(a, &hdr, &cfg, null);
        defer res.deinit();
        try std.testing.expect(!res.isOk());
        try std.testing.expect(hasDiag(res.diagnostics, "", "config"));
    }

    // GPTQ, AWQ, bitsandbytes, and HINT are refused by name.
    const refused_configs = [_]struct { json: []const u8, field: []const u8 }{
        .{ .json = "{\"quantization_config\": {\"quant_method\": \"gptq\", \"bits\": 4, \"group_size\": 128}}", .field = "quant_method" },
        .{ .json = "{\"quantization_config\": {\"quant_method\": \"awq\", \"bits\": 4, \"group_size\": 128}}", .field = "quant_method" },
        .{ .json = "{\"quantization_config\": {\"quant_method\": \"bitsandbytes\", \"load_in_4bit\": true}}", .field = "quant_method" },
        .{ .json = "{\"hint8_quant\": {\"format\": \"hint8\"}}", .field = "hint" },
    };
    for (refused_configs) |rc| {
        var cfg = try qf.config_json.Config.parse(a, rc.json);
        defer cfg.deinit();
        var res = try qf.detectSafetensorsSingle(a, &hdr, &cfg, null);
        defer res.deinit();
        try std.testing.expect(!res.isOk());
        try std.testing.expect(hasDiag(res.diagnostics, "", rc.field));
    }
}

test "quickformats.detect: manifest exact format names, int8_sym checks, mxfp4 byte checks, and conflicts" {
    const a = std.testing.allocator;

    // Exact manifest format parser refuses aliases ("gptq", "fp4", "q4", "f16").
    try std.testing.expect(qf.FormatSpec.parseExactManifest("gptq") == null);
    try std.testing.expect(qf.FormatSpec.parseExactManifest("fp4") == null);
    try std.testing.expect(qf.FormatSpec.parseExactManifest("q4") == null);
    try std.testing.expect(qf.FormatSpec.parseExactManifest("f16") == null);
    try std.testing.expect(qf.FormatSpec.parseExactManifest("int8_sym").?.eql(.int8_sym));
    try std.testing.expect(qf.FormatSpec.parseExactManifest("mxfp4").?.eql(.{ .quant = .mxfp4 }));

    // Manifest "gptq" and "fp4" refused through detectSafetensors.
    {
        const st_json =
            \\{
            \\  "a.weight": {"dtype": "U8", "shape": [4, 67], "data_offsets": [0, 268]},
            \\  "b.weight": {"dtype": "U8", "shape": [4, 17], "data_offsets": [268, 336]}
            \\}
        ;
        var hdr = try qf.parseHeaderJson(a, st_json, 336);
        defer hdr.deinit();
        var ov = try qf.manifest.parseOverrides(
            a,
            \\{
            \\  "a.weight": {"format": "gptq", "storage": "interleaved_blocks"},
            \\  "b.weight": {"format": "fp4", "storage": "interleaved_blocks"}
            \\}
        );
        defer ov.deinit();
        var res = try qf.detectSafetensorsSingle(a, &hdr, null, &ov);
        defer res.deinit();
        try std.testing.expect(!res.isOk());
        try std.testing.expect(hasDiag(res.diagnostics, "a.weight", "format"));
        try std.testing.expect(hasDiag(res.diagnostics, "b.weight", "format"));
    }

    // Manifest int8_sym on F16 tensor refused (field = "dtype").
    {
        const st_json =
            \\{
            \\  "w.weight": {"dtype": "F16", "shape": [4, 64], "data_offsets": [0, 512]},
            \\  "w.scales": {"dtype": "F32", "shape": [4, 2],  "data_offsets": [512, 544]}
            \\}
        ;
        var hdr = try qf.parseHeaderJson(a, st_json, 544);
        defer hdr.deinit();
        var ov = try qf.manifest.parseOverrides(
            a,
            \\{"w.weight": {"format": "int8_sym", "storage": "split_tensors", "group_size": 32, "scale_dtype": "f32", "zero_point": "symmetric", "transform": "none", "pack_order": "default"}}
        );
        defer ov.deinit();
        var res = try qf.detectSafetensorsSingle(a, &hdr, null, &ov);
        defer res.deinit();
        try std.testing.expect(!res.isOk());
        try std.testing.expect(hasDiag(res.diagnostics, "w.weight", "dtype"));
    }

    // Manifest int8_sym scale count must use ceil(K/G): K=65, G=32 requires 3 scales/row; 2 (floor) refused.
    {
        const st_bad =
            \\{
            \\  "w.weight": {"dtype": "I8",  "shape": [4, 65], "data_offsets": [0, 260]},
            \\  "w.scales": {"dtype": "F32", "shape": [4, 2],  "data_offsets": [260, 292]}
            \\}
        ;
        var hdr_bad = try qf.parseHeaderJson(a, st_bad, 292);
        defer hdr_bad.deinit();
        var ov = try qf.manifest.parseOverrides(
            a,
            \\{"w.weight": {"format": "int8_sym", "storage": "split_tensors", "group_size": 32, "scale_dtype": "f32", "zero_point": "symmetric", "transform": "none", "pack_order": "default"}}
        );
        defer ov.deinit();
        var res_bad = try qf.detectSafetensorsSingle(a, &hdr_bad, null, &ov);
        defer res_bad.deinit();
        try std.testing.expect(!res_bad.isOk());
        try std.testing.expect(hasDiag(res_bad.diagnostics, "w.weight", "scales.shape"));

        const st_ok =
            \\{
            \\  "w.weight": {"dtype": "I8",  "shape": [4, 65], "data_offsets": [0, 260]},
            \\  "w.scales": {"dtype": "F32", "shape": [4, 3],  "data_offsets": [260, 308]}
            \\}
        ;
        var hdr_ok = try qf.parseHeaderJson(a, st_ok, 308);
        defer hdr_ok.deinit();
        var res_ok = try qf.detectSafetensorsSingle(a, &hdr_ok, null, &ov);
        defer res_ok.deinit();
        try std.testing.expect(res_ok.isOk());
        const wd = res_ok.findWeight("w.weight") orelse return error.MissingWeight;
        try std.testing.expect(wd.encoding.format.eql(.int8_sym));
        try std.testing.expectEqual(@as(u32, 32), wd.encoding.group_size);
        try std.testing.expect(!wd.encoding.canDecodeCpu());
    }

    // Manifest scale_dtype "bf16" with F32 companion refused (field = "scale_dtype").
    {
        const st_json =
            \\{
            \\  "w.weight": {"dtype": "I8",  "shape": [4, 64], "data_offsets": [0, 256]},
            \\  "w.scales": {"dtype": "F32", "shape": [4, 2],  "data_offsets": [256, 288]}
            \\}
        ;
        var hdr = try qf.parseHeaderJson(a, st_json, 288);
        defer hdr.deinit();
        var ov = try qf.manifest.parseOverrides(
            a,
            \\{"w.weight": {"format": "int8_sym", "storage": "split_tensors", "group_size": 32, "scale_dtype": "bf16", "zero_point": "symmetric", "transform": "none", "pack_order": "default"}}
        );
        defer ov.deinit();
        var res = try qf.detectSafetensorsSingle(a, &hdr, null, &ov);
        defer res.deinit();
        try std.testing.expect(!res.isOk());
        try std.testing.expect(hasDiag(res.diagnostics, "w.weight", "scale_dtype"));
    }

    // Manifest mxfp4 split_tensors: wrong byte width (17 != multiple of 16) refused; exact width passes.
    {
        const st_bad =
            \\{
            \\  "w.weight": {"dtype": "U8", "shape": [4, 17], "data_offsets": [0, 68]},
            \\  "w.scales": {"dtype": "U8", "shape": [4, 1],  "data_offsets": [68, 72]}
            \\}
        ;
        var hdr_bad = try qf.parseHeaderJson(a, st_bad, 72);
        defer hdr_bad.deinit();
        var ov = try qf.manifest.parseOverrides(
            a,
            \\{"w.weight": {"format": "mxfp4", "storage": "split_tensors", "group_size": 32, "scale_dtype": "e8m0", "zero_point": "none", "transform": "none", "pack_order": "default"}}
        );
        defer ov.deinit();
        var res_bad = try qf.detectSafetensorsSingle(a, &hdr_bad, null, &ov);
        defer res_bad.deinit();
        try std.testing.expect(!res_bad.isOk());
        try std.testing.expect(hasDiag(res_bad.diagnostics, "w.weight", "byte_len"));

        const st_ok =
            \\{
            \\  "w.weight": {"dtype": "U8", "shape": [4, 32], "data_offsets": [0, 128]},
            \\  "w.scales": {"dtype": "U8", "shape": [4, 2],  "data_offsets": [128, 136]}
            \\}
        ;
        var hdr_ok = try qf.parseHeaderJson(a, st_ok, 136);
        defer hdr_ok.deinit();
        var res_ok = try qf.detectSafetensorsSingle(a, &hdr_ok, null, &ov);
        defer res_ok.deinit();
        try std.testing.expect(res_ok.isOk());
        const wd = res_ok.findWeight("w.weight") orelse return error.MissingWeight;
        try std.testing.expectEqualSlices(u64, &.{ 4, 64 }, wd.shapeSlice());
        try std.testing.expect(!wd.encoding.canDecodeCpu());
    }

    // Missing storage, missing split group_size, and manifest-vs-config conflict are refused.
    {
        const st_json =
            \\{
            \\  "w.weight": {"dtype": "U8", "shape": [4, 32], "data_offsets": [0, 128]},
            \\  "w.scales": {"dtype": "U8", "shape": [4, 2],  "data_offsets": [128, 136]}
            \\}
        ;
        var hdr = try qf.parseHeaderJson(a, st_json, 136);
        defer hdr.deinit();

        var ov_no_storage = try qf.manifest.parseOverrides(
            a,
            \\{"w.weight": {"format": "mxfp4", "group_size": 32, "scale_dtype": "e8m0", "zero_point": "none", "transform": "none", "pack_order": "default"}}
        );
        defer ov_no_storage.deinit();
        var r1 = try qf.detectSafetensorsSingle(a, &hdr, null, &ov_no_storage);
        defer r1.deinit();
        try std.testing.expect(hasDiag(r1.diagnostics, "w.weight", "storage"));

        var ov_no_gs = try qf.manifest.parseOverrides(
            a,
            \\{"w.weight": {"format": "mxfp4", "storage": "split_tensors", "scale_dtype": "e8m0", "zero_point": "none", "transform": "none", "pack_order": "default"}}
        );
        defer ov_no_gs.deinit();
        var r2 = try qf.detectSafetensorsSingle(a, &hdr, null, &ov_no_gs);
        defer r2.deinit();
        try std.testing.expect(hasDiag(r2.diagnostics, "w.weight", "group_size"));

        var ov_ok = try qf.manifest.parseOverrides(
            a,
            \\{"w.weight": {"format": "mxfp4", "storage": "split_tensors", "group_size": 32, "scale_dtype": "e8m0", "zero_point": "none", "transform": "none", "pack_order": "default"}}
        );
        defer ov_ok.deinit();
        var cfg = try qf.config_json.Config.parse(a, "{\"quantization\": {\"bits\": 4, \"group_size\": 64}}");
        defer cfg.deinit();
        var r3 = try qf.detectSafetensorsSingle(a, &hdr, &cfg, &ov_ok);
        defer r3.deinit();
        try std.testing.expect(hasDiag(r3.diagnostics, "w.weight", "manifest"));
    }

    // Interleaved manifest checks serializedBytes (bad width refused, exact passes), fails closed on
    // precision_sensitive, and refuses CPU decode when pack_order != default.
    {
        const st_bad =
            \\{"w.weight": {"dtype": "U8", "shape": [2, 35], "data_offsets": [0, 70]}}
        ;
        var hdr_bad = try qf.parseHeaderJson(a, st_bad, 70);
        defer hdr_bad.deinit();
        var ov_bad = try qf.manifest.parseOverrides(
            a,
            \\{"w.weight": {"format": "mxfp4", "storage": "interleaved_blocks", "scale_dtype": "e8m0", "zero_point": "none", "transform": "none", "pack_order": "default"}}
        );
        defer ov_bad.deinit();
        var r_bad = try qf.detectSafetensorsSingle(a, &hdr_bad, null, &ov_bad);
        defer r_bad.deinit();
        try std.testing.expect(!r_bad.isOk());
        try std.testing.expect(hasDiag(r_bad.diagnostics, "w.weight", "byte_len"));

        const st_ok =
            \\{"w.weight": {"dtype": "U8", "shape": [2, 34], "data_offsets": [0, 68]}}
        ;
        var hdr_ok = try qf.parseHeaderJson(a, st_ok, 68);
        defer hdr_ok.deinit();

        var ov_default = try qf.manifest.parseOverrides(
            a,
            \\{"w.weight": {"format": "mxfp4", "storage": "interleaved_blocks", "scale_dtype": "e8m0", "zero_point": "none", "transform": "none", "pack_order": "default"}}
        );
        defer ov_default.deinit();
        var res_def = try qf.detectSafetensorsSingle(a, &hdr_ok, null, &ov_default);
        defer res_def.deinit();
        try std.testing.expect(res_def.isOk());
        const wd_def = res_def.findWeight("w.weight") orelse return error.MissingWeight;
        try std.testing.expectEqualSlices(u64, &.{ 2, 64 }, wd_def.shapeSlice());
        try std.testing.expect(wd_def.encoding.precision_sensitive);
        try std.testing.expect(wd_def.encoding.canDecodeCpu());

        var ov_gemv = try qf.manifest.parseOverrides(
            a,
            \\{"w.weight": {"format": "mxfp4", "storage": "interleaved_blocks", "scale_dtype": "e8m0", "zero_point": "none", "transform": "none", "pack_order": "gemv"}}
        );
        defer ov_gemv.deinit();
        var res_gemv = try qf.detectSafetensorsSingle(a, &hdr_ok, null, &ov_gemv);
        defer res_gemv.deinit();
        try std.testing.expect(!res_gemv.isOk());
        try std.testing.expect(hasDiag(res_gemv.diagnostics, "w.weight", "pack_order"));
    }
}

test "quickformats.detect: MLX cross-shard companions, biases mismatch, U32 width mismatch, and layer overrides" {
    const a = std.testing.allocator;

    // Cross-shard companions (weight in shard 0, scales & biases in shard 1) + layer overrides (q8 & false).
    {
        const shard0_json =
            \\{
            \\  "layers.0.q_proj.weight":   {"dtype": "U32",  "shape": [4, 16], "data_offsets": [0, 256]},
            \\  "layers.0.k_proj.weight":   {"dtype": "U32",  "shape": [4, 32], "data_offsets": [256, 768]},
            \\  "layers.0.lm_head.weight":  {"dtype": "BF16", "shape": [4, 128],"data_offsets": [768, 1792]}
            \\}
        ;
        const shard1_json =
            \\{
            \\  "layers.0.q_proj.scales": {"dtype": "BF16", "shape": [4, 2], "data_offsets": [0, 16]},
            \\  "layers.0.q_proj.biases": {"dtype": "BF16", "shape": [4, 2], "data_offsets": [16, 32]},
            \\  "layers.0.k_proj.scales": {"dtype": "BF16", "shape": [4, 2], "data_offsets": [32, 48]},
            \\  "layers.0.k_proj.biases": {"dtype": "BF16", "shape": [4, 2], "data_offsets": [48, 64]}
            \\}
        ;
        var h0 = try qf.parseHeaderJson(a, shard0_json, 1792);
        defer h0.deinit();
        var h1 = try qf.parseHeaderJson(a, shard1_json, 64);
        defer h1.deinit();

        const cfg_json =
            \\{
            \\  "quantization": {
            \\    "bits": 4,
            \\    "group_size": 64,
            \\    "layers.0.k_proj": {"bits": 8, "group_size": 64},
            \\    "layers.0.lm_head": false
            \\  }
            \\}
        ;
        var cfg = try qf.config_json.Config.parse(a, cfg_json);
        defer cfg.deinit();

        const shards = [_]*const qf.SafetensorsHeader{ &h0, &h1 };
        var res = try qf.detectSafetensors(a, &shards, &cfg, null);
        defer res.deinit();
        try std.testing.expect(res.isOk());

        const q_proj = res.findWeight("layers.0.q_proj.weight") orelse return error.MissingWeight;
        try std.testing.expect(q_proj.encoding.format.eql(.{ .quant = .mlx_q4_g64 }));
        try std.testing.expectEqualSlices(u64, &.{ 4, 128 }, q_proj.shapeSlice());
        try std.testing.expectEqual(@as(u32, 0), q_proj.storage.data.shard_idx);
        try std.testing.expectEqual(@as(u32, 1), q_proj.storage.scales.?.shard_idx);
        try std.testing.expectEqual(@as(u32, 1), q_proj.storage.biases_or_zeros.?.shard_idx);
        // Split MLX decode is refused until per-format split decoders land.
        try std.testing.expect(!q_proj.encoding.canDecodeCpu());
        var dummy_buf: [2048]u8 = @splat(0);
        try std.testing.expectError(error.UnsupportedDecodeLayout, q_proj.toCpuWeightPlan(&.{ &dummy_buf, &dummy_buf }));

        const k_proj = res.findWeight("layers.0.k_proj.weight") orelse return error.MissingWeight;
        try std.testing.expect(k_proj.encoding.format.eql(.{ .quant = .mlx_q8_g64 }));
        try std.testing.expectEqualSlices(u64, &.{ 4, 128 }, k_proj.shapeSlice());

        const lm_head = res.findWeight("layers.0.lm_head.weight") orelse return error.MissingWeight;
        try std.testing.expect(lm_head.encoding.format.eql(.{ .dense = .bfloat16 }));
        try std.testing.expectEqual(qf.manifest.StorageLayout.raw_dense, lm_head.encoding.storage);
    }

    // MLX .biases dtype mismatch AND shape mismatch vs .scales both refused.
    {
        const st_dt =
            \\{
            \\  "p.weight": {"dtype": "U32",  "shape": [4, 16], "data_offsets": [0, 256]},
            \\  "p.scales": {"dtype": "BF16", "shape": [4, 2],  "data_offsets": [256, 272]},
            \\  "p.biases": {"dtype": "F16",  "shape": [4, 2],  "data_offsets": [272, 288]}
            \\}
        ;
        var hdr_dt = try qf.parseHeaderJson(a, st_dt, 288);
        defer hdr_dt.deinit();
        var cfg = try qf.config_json.Config.parse(a, "{\"quantization\": {\"bits\": 4, \"group_size\": 64}}");
        defer cfg.deinit();
        var r_dt = try qf.detectSafetensorsSingle(a, &hdr_dt, &cfg, null);
        defer r_dt.deinit();
        try std.testing.expect(!r_dt.isOk());
        try std.testing.expect(hasDiag(r_dt.diagnostics, "p.weight", "biases"));

        const st_sh =
            \\{
            \\  "p.weight": {"dtype": "U32",  "shape": [4, 16], "data_offsets": [0, 256]},
            \\  "p.scales": {"dtype": "BF16", "shape": [4, 2],  "data_offsets": [256, 272]},
            \\  "p.biases": {"dtype": "BF16", "shape": [4, 1],  "data_offsets": [272, 280]}
            \\}
        ;
        var hdr_sh = try qf.parseHeaderJson(a, st_sh, 280);
        defer hdr_sh.deinit();
        var r_sh = try qf.detectSafetensorsSingle(a, &hdr_sh, &cfg, null);
        defer r_sh.deinit();
        try std.testing.expect(!r_sh.isOk());
        try std.testing.expect(hasDiag(r_sh.diagnostics, "p.weight", "biases"));
    }

    // MLX packed U32 width mismatch refused (expected 16 u32s for 128 4-bit elements, given 15).
    {
        const st_json =
            \\{
            \\  "p.weight": {"dtype": "U32",  "shape": [4, 15], "data_offsets": [0, 240]},
            \\  "p.scales": {"dtype": "BF16", "shape": [4, 2],  "data_offsets": [240, 256]},
            \\  "p.biases": {"dtype": "BF16", "shape": [4, 2],  "data_offsets": [256, 272]}
            \\}
        ;
        var hdr = try qf.parseHeaderJson(a, st_json, 272);
        defer hdr.deinit();
        var cfg = try qf.config_json.Config.parse(a, "{\"quantization\": {\"bits\": 4, \"group_size\": 64}}");
        defer cfg.deinit();
        var res = try qf.detectSafetensorsSingle(a, &hdr, &cfg, null);
        defer res.deinit();
        try std.testing.expect(!res.isOk());
        try std.testing.expect(hasDiag(res.diagnostics, "p.weight", "shape"));
    }
}

test "quickformats.detect: FP8 block grids, missing block_size shape checks, ambiguous scales, orphans, and shard duplicates" {
    const a = std.testing.allocator;

    // FP8 [64, 128] with 32x32 blocks: [2, 4] accepted, [4, 2] refused; missing scale_fmt refused.
    {
        var cfg = try qf.config_json.Config.parse(
            a,
            "{\"quantization_config\": {\"quant_method\": \"fp8\", \"weight_block_size\": [32, 32], \"scale_fmt\": \"f32\"}}",
        );
        defer cfg.deinit();

        const ok_json =
            \\{
            \\  "proj.weight":           {"dtype": "F8_E4M3", "shape": [64, 128], "data_offsets": [0, 8192]},
            \\  "proj.weight_scale_inv": {"dtype": "F32",     "shape": [2, 4],    "data_offsets": [8192, 8224]}
            \\}
        ;
        var h_ok = try qf.parseHeaderJson(a, ok_json, 8224);
        defer h_ok.deinit();
        var r_ok = try qf.detectSafetensorsSingle(a, &h_ok, &cfg, null);
        defer r_ok.deinit();
        try std.testing.expect(r_ok.isOk());
        const wd = r_ok.findWeight("proj.weight") orelse return error.MissingWeight;
        try std.testing.expectEqual(qf.ScaleLayout.block_2d, wd.encoding.scale_layout);
        try std.testing.expectEqual(@as(u32, 32), wd.encoding.block_m);
        try std.testing.expectEqual(@as(u32, 32), wd.encoding.group_size);
        try std.testing.expect(!wd.encoding.canDecodeCpu());

        // Absent scale_fmt (DeepSeek-V3/R1 and Qwen3 FP8 checkpoints): scale dtype is taken from
        // the companion tensor's safetensors header (F32 -> .f32), and unsupported companion dtypes fail closed.
        var cfg_no_sfmt = try qf.config_json.Config.parse(
            a,
            "{\"quantization_config\": {\"quant_method\": \"fp8\", \"weight_block_size\": [32, 32]}}",
        );
        defer cfg_no_sfmt.deinit();
        try std.testing.expect(!cfg_no_sfmt.fp8.?.scale_fmt_set);
        var r_no_sfmt = try qf.detectSafetensorsSingle(a, &h_ok, &cfg_no_sfmt, null);
        defer r_no_sfmt.deinit();
        try std.testing.expect(r_no_sfmt.isOk());
        try std.testing.expectEqual(qf.manifest.ScaleDType.f32, r_no_sfmt.findWeight("proj.weight").?.encoding.scale_dtype);

        const bad_scale_dtype_json =
            \\{
            \\  "proj.weight":           {"dtype": "F8_E4M3", "shape": [64, 128], "data_offsets": [0, 8192]},
            \\  "proj.weight_scale_inv": {"dtype": "I32",     "shape": [2, 4],    "data_offsets": [8192, 8224]}
            \\}
        ;
        var h_bad_sdt = try qf.parseHeaderJson(a, bad_scale_dtype_json, 8224);
        defer h_bad_sdt.deinit();
        var r_bad_sdt = try qf.detectSafetensorsSingle(a, &h_bad_sdt, &cfg_no_sfmt, null);
        defer r_bad_sdt.deinit();
        try std.testing.expect(!r_bad_sdt.isOk());
        try std.testing.expect(hasDiag(r_bad_sdt.diagnostics, "proj.weight", "scales.dtype"));

        const swapped_json =
            \\{
            \\  "proj.weight":           {"dtype": "F8_E4M3", "shape": [64, 128], "data_offsets": [0, 8192]},
            \\  "proj.weight_scale_inv": {"dtype": "F32",     "shape": [4, 2],    "data_offsets": [8192, 8224]}
            \\}
        ;
        var h_bad = try qf.parseHeaderJson(a, swapped_json, 8224);
        defer h_bad.deinit();
        var r_bad = try qf.detectSafetensorsSingle(a, &h_bad, &cfg, null);
        defer r_bad.deinit();
        try std.testing.expect(!r_bad.isOk());
        try std.testing.expect(hasDiag(r_bad.diagnostics, "proj.weight", "scales.shape"));
    }

    // FP8 with no weight_block_size: scalar [1] and per-row [64] accepted; shape [3] on N=64 refused.
    {
        var cfg = try qf.config_json.Config.parse(
            a,
            "{\"quantization_config\": {\"quant_method\": \"fp8\", \"scale_fmt\": \"f32\"}}",
        );
        defer cfg.deinit();
        const scalar_json =
            \\{
            \\  "proj.weight":           {"dtype": "F8_E4M3", "shape": [64, 128], "data_offsets": [0, 8192]},
            \\  "proj.weight_scale_inv": {"dtype": "F32",     "shape": [1],       "data_offsets": [8192, 8196]}
            \\}
        ;
        var h_sc = try qf.parseHeaderJson(a, scalar_json, 8196);
        defer h_sc.deinit();
        var r_sc = try qf.detectSafetensorsSingle(a, &h_sc, &cfg, null);
        defer r_sc.deinit();
        try std.testing.expect(r_sc.isOk());
        try std.testing.expectEqual(qf.ScaleLayout.per_tensor, r_sc.findWeight("proj.weight").?.encoding.scale_layout);

        const row_json =
            \\{
            \\  "proj.weight":           {"dtype": "F8_E4M3", "shape": [64, 128], "data_offsets": [0, 8192]},
            \\  "proj.weight_scale_inv": {"dtype": "F32",     "shape": [64],      "data_offsets": [8192, 8448]}
            \\}
        ;
        var h_rw = try qf.parseHeaderJson(a, row_json, 8448);
        defer h_rw.deinit();
        var r_rw = try qf.detectSafetensorsSingle(a, &h_rw, &cfg, null);
        defer r_rw.deinit();
        try std.testing.expect(r_rw.isOk());
        try std.testing.expectEqual(qf.ScaleLayout.per_row, r_rw.findWeight("proj.weight").?.encoding.scale_layout);

        const bad_json =
            \\{
            \\  "proj.weight":           {"dtype": "F8_E4M3", "shape": [64, 128], "data_offsets": [0, 8192]},
            \\  "proj.weight_scale_inv": {"dtype": "F32",     "shape": [3],       "data_offsets": [8192, 8204]}
            \\}
        ;
        var hdr = try qf.parseHeaderJson(a, bad_json, 8204);
        defer hdr.deinit();
        var res = try qf.detectSafetensorsSingle(a, &hdr, &cfg, null);
        defer res.deinit();
        try std.testing.expect(!res.isOk());
        try std.testing.expect(hasDiag(res.diagnostics, "proj.weight", "scales.shape"));
    }

    // Both .weight_scale_inv and .weight_scale present -> refused.
    {
        var cfg = try qf.config_json.Config.parse(
            a,
            "{\"quantization_config\": {\"quant_method\": \"fp8\", \"weight_block_size\": [32, 32], \"scale_fmt\": \"f32\"}}",
        );
        defer cfg.deinit();
        const ambig_json =
            \\{
            \\  "proj.weight":           {"dtype": "F8_E4M3", "shape": [64, 128], "data_offsets": [0, 8192]},
            \\  "proj.weight_scale_inv": {"dtype": "F32",     "shape": [2, 4],    "data_offsets": [8192, 8224]},
            \\  "proj.weight_scale":     {"dtype": "F32",     "shape": [2, 4],    "data_offsets": [8224, 8256]}
            \\}
        ;
        var hdr = try qf.parseHeaderJson(a, ambig_json, 8256);
        defer hdr.deinit();
        var res = try qf.detectSafetensorsSingle(a, &hdr, &cfg, null);
        defer res.deinit();
        try std.testing.expect(!res.isOk());
        try std.testing.expect(hasDiag(res.diagnostics, "proj.weight", "scales"));
    }

    // Orphan .g_idx and orphan .scales (even when parent dense tensor exists) emit diagnostics.
    {
        const orphan_json =
            \\{
            \\  "proj.weight": {"dtype": "BF16", "shape": [4, 8], "data_offsets": [0, 64]},
            \\  "proj.g_idx":  {"dtype": "I32",  "shape": [8],    "data_offsets": [64, 96]},
            \\  "ghost.scales":{"dtype": "F32",  "shape": [4],    "data_offsets": [96, 112]}
            \\}
        ;
        var hdr = try qf.parseHeaderJson(a, orphan_json, 112);
        defer hdr.deinit();
        var res = try qf.detectSafetensorsSingle(a, &hdr, null, null);
        defer res.deinit();
        try std.testing.expect(!res.isOk());
        try std.testing.expect(hasDiag(res.diagnostics, "proj.g_idx", "companion"));
        try std.testing.expect(hasDiag(res.diagnostics, "ghost.scales", "companion"));
    }

    // Duplicate tensor across shards produces a diagnostic naming the duplicate tensor.
    {
        const s0_json =
            \\{"dup.weight": {"dtype": "BF16", "shape": [4, 8], "data_offsets": [0, 64]}}
        ;
        const s1_json =
            \\{"dup.weight": {"dtype": "BF16", "shape": [4, 8], "data_offsets": [0, 64]}}
        ;
        var h0 = try qf.parseHeaderJson(a, s0_json, 64);
        defer h0.deinit();
        var h1 = try qf.parseHeaderJson(a, s1_json, 64);
        defer h1.deinit();
        const shards = [_]*const qf.SafetensorsHeader{ &h0, &h1 };
        var res = try qf.detectSafetensors(a, &shards, null, null);
        defer res.deinit();
        try std.testing.expect(!res.isOk());
        try std.testing.expect(hasDiag(res.diagnostics, "dup.weight", "shard"));
    }

    // Compressed-tensors multi-group without target resolution refused; single-group INT8 scale count checked.
    {
        const ct_multi_json =
            \\{
            \\  "quantization_config": {
            \\    "quant_method": "compressed-tensors",
            \\    "config_groups": {
            \\      "g0": {"weights": {"type": "int", "num_bits": 8, "symmetric": true, "strategy": "channel"}},
            \\      "g1": {"weights": {"type": "int", "num_bits": 8, "symmetric": true, "strategy": "group", "group_size": 32}}
            \\    }
            \\  }
            \\}
        ;
        var cfg_multi = try qf.config_json.Config.parse(a, ct_multi_json);
        defer cfg_multi.deinit();
        const st_json =
            \\{
            \\  "w.weight":       {"dtype": "I8",  "shape": [4, 64], "data_offsets": [0, 256]},
            \\  "w.weight_scale": {"dtype": "F32", "shape": [4],     "data_offsets": [256, 272]}
            \\}
        ;
        var hdr = try qf.parseHeaderJson(a, st_json, 272);
        defer hdr.deinit();
        var r_multi = try qf.detectSafetensorsSingle(a, &hdr, &cfg_multi, null);
        defer r_multi.deinit();
        try std.testing.expect(!r_multi.isOk());
        try std.testing.expect(hasDiag(r_multi.diagnostics, "w.weight", "config_groups"));

        const ct_one_json =
            \\{
            \\  "quantization_config": {
            \\    "quant_method": "compressed-tensors",
            \\    "config_groups": {
            \\      "g0": {"weights": {"type": "int", "num_bits": 8, "symmetric": true, "strategy": "channel"}}
            \\    }
            \\  }
            \\}
        ;
        var cfg_one = try qf.config_json.Config.parse(a, ct_one_json);
        defer cfg_one.deinit();
        var r_ok = try qf.detectSafetensorsSingle(a, &hdr, &cfg_one, null);
        defer r_ok.deinit();
        try std.testing.expect(r_ok.isOk());
        try std.testing.expect(r_ok.findWeight("w.weight").?.encoding.format.eql(.int8_sym));

        const st_bad_scale =
            \\{
            \\  "w.weight":       {"dtype": "I8",  "shape": [4, 64], "data_offsets": [0, 256]},
            \\  "w.weight_scale": {"dtype": "F32", "shape": [3],     "data_offsets": [256, 268]}
            \\}
        ;
        var hdr_bad_sc = try qf.parseHeaderJson(a, st_bad_scale, 268);
        defer hdr_bad_sc.deinit();
        var r_bad_sc = try qf.detectSafetensorsSingle(a, &hdr_bad_sc, &cfg_one, null);
        defer r_bad_sc.deinit();
        try std.testing.expect(!r_bad_sc.isOk());
        try std.testing.expect(hasDiag(r_bad_sc.diagnostics, "w.weight", "scales.shape"));
    }
}

test "quickformats.detect: GGUF reverses dims, preserves GgmlType, and refuses unsupported Q4_1" {
    const a = std.testing.allocator;
    var gw = qf.GgufWriter.init(a);
    defer gw.deinit();

    // dims = {256, 4} in GGUF -> logical [4, 256] (8 Q4_0 blocks/row * 4 rows = 32 blocks * 18B = 576B).
    var q4_0_data: [32 * 18]u8 = @splat(0);
    // Q4_1: 32 elems/block, 20B/block -> 1 block = 20B.
    var q4_1_data: [20]u8 = @splat(0);
    // IQ4_NL: 32 elems/block, 18B/block -> 1 block = 18B (recognized GgmlType, no QuantFormat yet).
    var iq4_nl_data: [18]u8 = @splat(0);
    try gw.addTensor(.{ .name = "blk.0.ffn_down.weight", .dims = &.{ 256, 4 }, .ggml_type = .q4_0, .data = &q4_0_data });
    try gw.addTensor(.{ .name = "blk.0.legacy.weight", .dims = &.{ 32, 1 }, .ggml_type = .q4_1, .data = &q4_1_data });
    try gw.addTensor(.{ .name = "blk.0.iq4nl.weight", .dims = &.{ 32, 1 }, .ggml_type = .iq4_nl, .data = &iq4_nl_data });

    const raw = try gw.toBytes(a);
    defer a.free(raw);
    var gf = try qf.GgufFile.parseBuffer(a, raw);
    defer gf.deinit();

    var res = try qf.detectGguf(a, &gf);
    defer res.deinit();

    try std.testing.expect(!res.isOk());
    try std.testing.expect(hasDiag(res.diagnostics, "blk.0.legacy.weight", "ggml_type"));
    try std.testing.expect(hasDiag(res.diagnostics, "blk.0.iq4nl.weight", "ggml_type"));

    const wd = res.findWeight("blk.0.ffn_down.weight") orelse return error.MissingWeight;
    try std.testing.expectEqualSlices(u64, &.{ 4, 256 }, wd.shapeSlice());
    try std.testing.expect(wd.encoding.format.eql(.{ .quant = .gguf_q4_0 }));
    try std.testing.expect(wd.storage.data.storage_dtype.eql(.{ .ggml = .q4_0 }));
    try std.testing.expect(wd.encoding.canDecodeCpu());
    const plan = try wd.toCpuWeightPlan(&.{raw});
    try std.testing.expectEqual(@as(usize, 4), plan.rows);
    try std.testing.expectEqual(@as(usize, 256), plan.width);
}

test "quickformats.collections: uniformity checks every Encoding field, duplicates/gaps name tensor, shared/3D rules" {
    const a = std.testing.allocator;
    const base_enc: qf.Encoding = .{
        .format = .{ .quant = .mxfp4 },
        .storage = .split_tensors,
        .orientation = .row_major_nt,
        .group_size = 32,
        .block_m = 1,
        .scale_layout = .per_group,
        .scale_dtype = .e8m0,
        .zero_point = .none,
        .transform = .none,
        .pack_order = .default,
        .precision_sensitive = true,
    };

    // Every single Encoding field mutated on expert 1 must report expert 1's tensor and exact field name.
    const MutCase = struct { field: []const u8, enc: qf.Encoding };
    const mut_cases = [_]MutCase{
        .{ .field = "format", .enc = blk: { var e = base_enc; e.format = .{ .quant = .mxfp8_e4m3 }; break :blk e; } },
        .{ .field = "storage", .enc = blk: { var e = base_enc; e.storage = .interleaved_blocks; break :blk e; } },
        .{ .field = "orientation", .enc = blk: { var e = base_enc; e.orientation = .col_major_nn; break :blk e; } },
        .{ .field = "group_size", .enc = blk: { var e = base_enc; e.group_size = 64; break :blk e; } },
        .{ .field = "block_m", .enc = blk: { var e = base_enc; e.block_m = 32; break :blk e; } },
        .{ .field = "scale_layout", .enc = blk: { var e = base_enc; e.scale_layout = .per_row; break :blk e; } },
        .{ .field = "scale_dtype", .enc = blk: { var e = base_enc; e.scale_dtype = .f32; break :blk e; } },
        .{ .field = "zero_point", .enc = blk: { var e = base_enc; e.zero_point = .symmetric; break :blk e; } },
        .{ .field = "transform", .enc = blk: { var e = base_enc; e.transform = .fwht_256; break :blk e; } },
        .{ .field = "pack_order", .enc = blk: { var e = base_enc; e.pack_order = .gemv; break :blk e; } },
        .{ .field = "precision_sensitive", .enc = blk: { var e = base_enc; e.precision_sensitive = false; break :blk e; } },
    };
    comptime {
        if (mut_cases.len != @typeInfo(qf.Encoding).@"struct".field_names.len) {
            @compileError("mut_cases must cover every field of Encoding");
        }
    }

    for (mut_cases) |mc| {
        const weights = [_]qf.WeightDescriptor{
            makeTestWeight("l0.e0.w", &.{ 8, 64 }, base_enc, 256),
            makeTestWeight("l0.e1.w", &.{ 8, 64 }, mc.enc, 256),
        };
        const members = [_]qf.PerExpertMember{
            .{ .expert_idx = 0, .tensor_name = "l0.e0.w" },
            .{ .expert_idx = 1, .tensor_name = "l0.e1.w" },
        };
        const specs = [_]qf.CollectionSpec{.{ .per_expert = .{
            .collection_name = "l0.gate",
            .num_experts = 2,
            .members = &members,
        } }};
        var res = try qf.groupExpertCollections(a, &weights, &specs);
        defer res.deinit();
        try std.testing.expect(!res.isOk());
        try std.testing.expect(hasDiag(res.diagnostics, "l0.e1.w", mc.field));
    }

    // Duplicate index and gap both name the offending tensor (not expert 0).
    {
        const weights = [_]qf.WeightDescriptor{
            makeTestWeight("l0.e0.w", &.{ 8, 64 }, base_enc, 256),
            makeTestWeight("l0.e1_dup.w", &.{ 8, 64 }, base_enc, 256),
            makeTestWeight("l0.e2_after_gap.w", &.{ 8, 64 }, base_enc, 256),
        };
        const dup_members = [_]qf.PerExpertMember{
            .{ .expert_idx = 0, .tensor_name = "l0.e0.w" },
            .{ .expert_idx = 0, .tensor_name = "l0.e1_dup.w" },
            .{ .expert_idx = 2, .tensor_name = "l0.e2_after_gap.w" },
        };
        const specs = [_]qf.CollectionSpec{.{ .per_expert = .{
            .collection_name = "l0.gate",
            .num_experts = 3,
            .members = &dup_members,
        } }};
        var res = try qf.groupExpertCollections(a, &weights, &specs);
        defer res.deinit();
        try std.testing.expect(!res.isOk());
        try std.testing.expect(hasDiag(res.diagnostics, "l0.e1_dup.w", "expert_idx"));
        try std.testing.expect(hasDiag(res.diagnostics, "l0.e2_after_gap.w", "expert_idx"));
    }

    // Shared expert stays standalone; stacked 3D routed succeeds; unclassified 3D tensor is refused.
    {
        const weights = [_]qf.WeightDescriptor{
            makeTestWeight("l0.shared.w", &.{ 8, 64 }, base_enc, 256),
            makeTestWeight("l0.stacked.w", &.{ 4, 8, 64 }, base_enc, 1024),
            makeTestWeight("l0.mystery_3d.w", &.{ 4, 8, 64 }, base_enc, 1024),
        };
        const specs = [_]qf.CollectionSpec{
            .{ .standalone = "l0.shared.w" },
            .{ .stacked = .{ .collection_name = "l0.routed", .tensor_name = "l0.stacked.w", .num_experts = 4 } },
        };
        var res = try qf.groupExpertCollections(a, &weights, &specs);
        defer res.deinit();
        try std.testing.expect(!res.isOk());
        try std.testing.expectEqual(@as(usize, 1), res.collections.len);
        try std.testing.expectEqualStrings("l0.routed", res.collections[0].collection_name);
        try std.testing.expectEqual(@as(usize, 1), res.standalone_weights.len);
        try std.testing.expectEqualStrings("l0.shared.w", res.standalone_weights[0].name);
        try std.testing.expect(hasDiag(res.diagnostics, "l0.mystery_3d.w", "collection"));
    }

    // Shape uniformity: expert 1 differing in N or K from expert 0 is refused naming expert 1.
    {
        for ([_][2]u64{ .{ 16, 64 }, .{ 8, 128 } }) |bad_shape| {
            const weights = [_]qf.WeightDescriptor{
                makeTestWeight("l0.e0.w", &.{ 8, 64 }, base_enc, 256),
                makeTestWeight("l0.e1.w", &bad_shape, base_enc, 512),
            };
            const members = [_]qf.PerExpertMember{
                .{ .expert_idx = 0, .tensor_name = "l0.e0.w" },
                .{ .expert_idx = 1, .tensor_name = "l0.e1.w" },
            };
            const specs = [_]qf.CollectionSpec{.{ .per_expert = .{
                .collection_name = "l0.gate",
                .num_experts = 2,
                .members = &members,
            } }};
            var res = try qf.groupExpertCollections(a, &weights, &specs);
            defer res.deinit();
            try std.testing.expect(!res.isOk());
            try std.testing.expect(hasDiag(res.diagnostics, "l0.e1.w", "logical_shape"));
        }
    }
}

test "quickformats.descriptor: canDecodeCpu and toCpuWeightPlan refuse every non-canonical layout field" {
    const base_interleaved: qf.Encoding = .{
        .format = .{ .quant = .mxfp4 },
        .storage = .interleaved_blocks,
        .orientation = .row_major_nt,
        .group_size = 32,
        .block_m = 1,
        .scale_layout = .inline_block,
        .scale_dtype = .e8m0,
        .zero_point = .none,
        .transform = .none,
        .pack_order = .default,
        .precision_sensitive = true,
    };
    var dummy: [256]u8 = @splat(0);
    const valid_wd = makeTestWeight("w", &.{ 2, 64 }, base_interleaved, 68);
    try std.testing.expect(valid_wd.encoding.canDecodeCpu());
    const ok_plan = try valid_wd.toCpuWeightPlan(&.{&dummy});
    try std.testing.expectEqual(@as(usize, 2), ok_plan.rows);

    const bad_encodings = [_]qf.Encoding{
        blk: { var e = base_interleaved; e.orientation = .col_major_nn; break :blk e; },
        blk: { var e = base_interleaved; e.pack_order = .gemv; break :blk e; },
        blk: { var e = base_interleaved; e.pack_order = .gemm; break :blk e; },
        blk: { var e = base_interleaved; e.transform = .fwht_256; break :blk e; },
        blk: { var e = base_interleaved; e.zero_point = .symmetric; break :blk e; },
        blk: { var e = base_interleaved; e.scale_dtype = .f32; break :blk e; },
        blk: { var e = base_interleaved; e.group_size = 64; break :blk e; },
        blk: { var e = base_interleaved; e.block_m = 32; break :blk e; },
        blk: { var e = base_interleaved; e.scale_layout = .per_group; break :blk e; },
        // hint8_h256 requires transform = .fwht_256 in row_codec; .none must be refused.
        .{
            .format = .{ .quant = .hint8_h256 },
            .storage = .interleaved_blocks,
            .orientation = .row_major_nt,
            .group_size = 256,
            .block_m = 1,
            .scale_layout = .inline_block,
            .scale_dtype = .f32,
            .zero_point = .symmetric,
            .transform = .none,
            .pack_order = .default,
            .precision_sensitive = true,
        },
        // Dense with non-canonical orientation, transform, pack_order, or scale_dtype refused.
        .{
            .format = .{ .dense = .bfloat16 },
            .storage = .raw_dense,
            .orientation = .col_major_nn,
            .group_size = 0,
            .block_m = 1,
            .scale_layout = .none,
            .scale_dtype = .none,
            .zero_point = .none,
            .transform = .none,
            .pack_order = .default,
            .precision_sensitive = true,
        },
        .{
            .format = .{ .dense = .bfloat16 },
            .storage = .raw_dense,
            .orientation = .row_major_nt,
            .group_size = 0,
            .block_m = 1,
            .scale_layout = .none,
            .scale_dtype = .none,
            .zero_point = .none,
            .transform = .fwht_256,
            .pack_order = .default,
            .precision_sensitive = true,
        },
        .{
            .format = .{ .dense = .bfloat16 },
            .storage = .raw_dense,
            .orientation = .row_major_nt,
            .group_size = 0,
            .block_m = 1,
            .scale_layout = .none,
            .scale_dtype = .none,
            .zero_point = .none,
            .transform = .none,
            .pack_order = .gemv,
            .precision_sensitive = true,
        },
        // Dense format with non-raw_dense storage refused.
        .{
            .format = .{ .dense = .bfloat16 },
            .storage = .split_tensors,
            .orientation = .row_major_nt,
            .group_size = 0,
            .block_m = 1,
            .scale_layout = .none,
            .scale_dtype = .none,
            .zero_point = .none,
            .transform = .none,
            .pack_order = .default,
            .precision_sensitive = true,
        },
        // Quant format with non-interleaved storage (and no external companions) refused.
        blk: { var e = base_interleaved; e.storage = .raw_dense; break :blk e; },
    };
    for (bad_encodings) |enc| {
        try std.testing.expect(!enc.canDecodeCpu());
        const wd = makeTestWeight("w", &.{ 2, 64 }, enc, 68);
        try std.testing.expectError(error.UnsupportedDecodeLayout, wd.toCpuWeightPlan(&.{&dummy}));
    }

    // Interleaved descriptor carrying an external companion slot is refused by toCpuWeightPlan.
    var with_comp = valid_wd;
    with_comp.storage.scales = valid_wd.storage.data;
    try std.testing.expectError(error.UnsupportedDecodeLayout, with_comp.toCpuWeightPlan(&.{&dummy}));
}

test "quickformats.detect: mlx-lm matching dual quantization blocks pass; disagreeing pairs are diagnosed" {
    const a = std.testing.allocator;
    const st_json =
        \\{
        \\  "p.weight": {"dtype": "U32",  "shape": [4, 16], "data_offsets": [0, 256]},
        \\  "p.scales": {"dtype": "BF16", "shape": [4, 2],  "data_offsets": [256, 272]},
        \\  "p.biases": {"dtype": "BF16", "shape": [4, 2],  "data_offsets": [272, 288]}
        \\}
    ;
    var hdr = try qf.parseHeaderJson(a, st_json, 288);
    defer hdr.deinit();

    // Real mlx-lm-style config.json: writes identical `quantization` and `quantization_config` blocks.
    {
        const mlx_lm_cfg =
            \\{
            \\  "model_type": "qwen2",
            \\  "hidden_size": 128,
            \\  "quantization": {"group_size": 64, "bits": 4, "mode": "affine"},
            \\  "quantization_config": {"group_size": 64, "bits": 4, "mode": "affine"}
            \\}
        ;
        var cfg = try qf.config_json.Config.parse(a, mlx_lm_cfg);
        defer cfg.deinit();
        try std.testing.expect(cfg.has_quantization_block);
        try std.testing.expect(cfg.has_quantization_config_block);
        var res = try qf.detectSafetensorsSingle(a, &hdr, &cfg, null);
        defer res.deinit();
        try std.testing.expect(res.isOk());
        try std.testing.expect(res.findWeight("p.weight").?.encoding.format.eql(.{ .quant = .mlx_q4_g64 }));
    }

    // Disagreeing method, bits, group_size, or mode must be diagnosed.
    const conflicting_cfgs = [_][]const u8{
        \\{"quantization": {"bits": 4, "group_size": 32}, "quantization_config": {"quant_method": "gptq", "bits": 4, "group_size": 128}}
        ,
        \\{"quantization": {"bits": 4, "group_size": 64}, "quantization_config": {"quant_method": "fp8", "weight_block_size": [128, 128], "scale_fmt": "f32"}}
        ,
        \\{"quantization": {"bits": 4, "group_size": 64}, "quantization_config": {"bits": 8, "group_size": 64}}
        ,
        \\{"quantization": {"bits": 4, "group_size": 64}, "quantization_config": {"bits": 4, "group_size": 32}}
        ,
        \\{"quantization": {"bits": 4, "group_size": 64, "mode": "affine"}, "quantization_config": {"bits": 4, "group_size": 64, "mode": "mxfp4"}}
        ,
    };
    for (conflicting_cfgs) |cfg_text| {
        var cfg = try qf.config_json.Config.parse(a, cfg_text);
        defer cfg.deinit();
        try std.testing.expect(cfg.has_quantization_block);
        try std.testing.expect(cfg.has_quantization_config_block);
        var res = try qf.detectSafetensorsSingle(a, &hdr, &cfg, null);
        defer res.deinit();
        try std.testing.expect(!res.isOk());
        try std.testing.expect(hasDiag(res.diagnostics, "", "config"));
    }
}

test "quickformats.detect: manifest missing defaults, wrong interleaved scale_dtype, and disallowed companions refused" {
    const a = std.testing.allocator;

    // 1. Interleaved manifest missing scale_dtype, zero_point, transform, pack_order, or wrong scale_dtype/zero_point.
    {
        const st_json =
            \\{
            \\  "w.weight": {"dtype": "U8",  "shape": [2, 34], "data_offsets": [0, 68]},
            \\  "w.extra":  {"dtype": "F32", "shape": [2],     "data_offsets": [68, 76]}
            \\}
        ;
        var hdr = try qf.parseHeaderJson(a, st_json, 76);
        defer hdr.deinit();

        const Case = struct { json: []const u8, field: []const u8 };
        const cases = [_]Case{
            .{ .json = "{\"w.weight\":{\"format\":\"mxfp4\",\"storage\":\"interleaved_blocks\",\"zero_point\":\"none\",\"transform\":\"none\",\"pack_order\":\"default\"}}", .field = "scale_dtype" },
            .{ .json = "{\"w.weight\":{\"format\":\"mxfp4\",\"storage\":\"interleaved_blocks\",\"scale_dtype\":\"f32\",\"zero_point\":\"none\",\"transform\":\"none\",\"pack_order\":\"default\"}}", .field = "scale_dtype" },
            .{ .json = "{\"w.weight\":{\"format\":\"mxfp4\",\"storage\":\"interleaved_blocks\",\"scale_dtype\":\"e8m0\",\"transform\":\"none\",\"pack_order\":\"default\"}}", .field = "zero_point" },
            .{ .json = "{\"w.weight\":{\"format\":\"mxfp4\",\"storage\":\"interleaved_blocks\",\"scale_dtype\":\"e8m0\",\"zero_point\":\"symmetric\",\"transform\":\"none\",\"pack_order\":\"default\"}}", .field = "zero_point" },
            .{ .json = "{\"w.weight\":{\"format\":\"mxfp4\",\"storage\":\"interleaved_blocks\",\"scale_dtype\":\"e8m0\",\"zero_point\":\"none\",\"pack_order\":\"default\"}}", .field = "transform" },
            .{ .json = "{\"w.weight\":{\"format\":\"mxfp4\",\"storage\":\"interleaved_blocks\",\"scale_dtype\":\"e8m0\",\"zero_point\":\"none\",\"transform\":\"none\"}}", .field = "pack_order" },
            .{ .json = "{\"w.weight\":{\"format\":\"mxfp4\",\"storage\":\"interleaved_blocks\",\"scale_dtype\":\"e8m0\",\"zero_point\":\"none\",\"transform\":\"none\",\"pack_order\":\"default\",\"biases_or_zeros\":\"w.extra\"}}", .field = "biases_or_zeros" },
            .{ .json = "{\"w.weight\":{\"format\":\"mxfp4\",\"storage\":\"interleaved_blocks\",\"scale_dtype\":\"e8m0\",\"zero_point\":\"none\",\"transform\":\"none\",\"pack_order\":\"default\",\"scales\":\"w.extra\"}}", .field = "scales" },
        };
        for (cases) |c| {
            var ov = try qf.manifest.parseOverrides(a, c.json);
            defer ov.deinit();
            var res = try qf.detectSafetensorsSingle(a, &hdr, null, &ov);
            defer res.deinit();
            try std.testing.expect(!res.isOk());
            try std.testing.expect(hasDiag(res.diagnostics, "w.weight", c.field));
        }
    }

    // 2. Dense manifest naming any companion (biases_or_zeros, scales, super_scales) or quant fields is refused.
    {
        const st_json =
            \\{
            \\  "d.weight": {"dtype": "BF16", "shape": [4, 8], "data_offsets": [0, 64]},
            \\  "d.extra":  {"dtype": "F32",  "shape": [4],    "data_offsets": [64, 80]}
            \\}
        ;
        var hdr = try qf.parseHeaderJson(a, st_json, 80);
        defer hdr.deinit();
        const Case = struct { json: []const u8, field: []const u8 };
        const cases = [_]Case{
            .{ .json = "{\"d.weight\":{\"format\":\"bf16\",\"storage\":\"raw_dense\",\"biases_or_zeros\":\"d.extra\"}}", .field = "biases_or_zeros" },
            .{ .json = "{\"d.weight\":{\"format\":\"bf16\",\"storage\":\"raw_dense\",\"scales\":\"d.extra\"}}", .field = "scales" },
            .{ .json = "{\"d.weight\":{\"format\":\"bf16\",\"storage\":\"raw_dense\",\"super_scales\":\"d.extra\"}}", .field = "super_scales" },
            .{ .json = "{\"d.weight\":{\"format\":\"bf16\",\"storage\":\"raw_dense\",\"transform\":\"fwht_256\"}}", .field = "transform" },
            .{ .json = "{\"d.weight\":{\"format\":\"bf16\",\"storage\":\"raw_dense\",\"pack_order\":\"gemv\"}}", .field = "pack_order" },
        };
        for (cases) |c| {
            var ov = try qf.manifest.parseOverrides(a, c.json);
            defer ov.deinit();
            var res = try qf.detectSafetensorsSingle(a, &hdr, null, &ov);
            defer res.deinit();
            try std.testing.expect(!res.isOk());
            try std.testing.expect(hasDiag(res.diagnostics, "d.weight", c.field));
        }
    }

    // 3. Split manifest missing transform/pack_order/zero_point or attaching disallowed companions refused.
    {
        const st_json =
            \\{
            \\  "w.weight": {"dtype": "U8",  "shape": [4, 32], "data_offsets": [0, 128]},
            \\  "w.scales": {"dtype": "U8",  "shape": [4, 2],  "data_offsets": [128, 136]},
            \\  "w.aux":    {"dtype": "F32", "shape": [4],     "data_offsets": [136, 152]}
            \\}
        ;
        var hdr = try qf.parseHeaderJson(a, st_json, 152);
        defer hdr.deinit();
        const Case = struct { json: []const u8, field: []const u8 };
        const cases = [_]Case{
            .{ .json = "{\"w.weight\":{\"format\":\"mxfp4\",\"storage\":\"split_tensors\",\"group_size\":32,\"scale_dtype\":\"e8m0\",\"zero_point\":\"none\",\"pack_order\":\"default\"}}", .field = "transform" },
            .{ .json = "{\"w.weight\":{\"format\":\"mxfp4\",\"storage\":\"split_tensors\",\"group_size\":32,\"scale_dtype\":\"e8m0\",\"zero_point\":\"none\",\"transform\":\"none\"}}", .field = "pack_order" },
            .{ .json = "{\"w.weight\":{\"format\":\"mxfp4\",\"storage\":\"split_tensors\",\"group_size\":32,\"scale_dtype\":\"e8m0\",\"transform\":\"none\",\"pack_order\":\"default\"}}", .field = "zero_point" },
            .{ .json = "{\"w.weight\":{\"format\":\"mxfp4\",\"storage\":\"split_tensors\",\"group_size\":32,\"scale_dtype\":\"e8m0\",\"zero_point\":\"none\",\"transform\":\"none\",\"pack_order\":\"default\",\"biases_or_zeros\":\"w.aux\"}}", .field = "biases_or_zeros" },
            .{ .json = "{\"w.weight\":{\"format\":\"mxfp4\",\"storage\":\"split_tensors\",\"group_size\":32,\"scale_dtype\":\"e8m0\",\"zero_point\":\"none\",\"transform\":\"none\",\"pack_order\":\"default\",\"super_scales\":\"w.aux\"}}", .field = "super_scales" },
        };
        for (cases) |c| {
            var ov = try qf.manifest.parseOverrides(a, c.json);
            defer ov.deinit();
            var res = try qf.detectSafetensorsSingle(a, &hdr, null, &ov);
            defer res.deinit();
            try std.testing.expect(!res.isOk());
            try std.testing.expect(hasDiag(res.diagnostics, "w.weight", c.field));
        }
    }
}

test "quickformats.detect: manifest FP8/MLX/MXFP split paths and compressed-tensors FP8 refusals" {
    const a = std.testing.allocator;

    // 1. MXFP split scales-shape refusal AND scale_dtype cross-check refusal.
    {
        const st_bad_shape =
            \\{
            \\  "w.weight": {"dtype": "U8", "shape": [4, 32], "data_offsets": [0, 128]},
            \\  "w.scales": {"dtype": "U8", "shape": [4, 3],  "data_offsets": [128, 140]}
            \\}
        ;
        var hdr_sh = try qf.parseHeaderJson(a, st_bad_shape, 140);
        defer hdr_sh.deinit();
        var ov = try qf.manifest.parseOverrides(
            a,
            \\{"w.weight": {"format": "mxfp4", "storage": "split_tensors", "group_size": 32, "scale_dtype": "e8m0", "zero_point": "none", "transform": "none", "pack_order": "default"}}
        );
        defer ov.deinit();
        var r_sh = try qf.detectSafetensorsSingle(a, &hdr_sh, null, &ov);
        defer r_sh.deinit();
        try std.testing.expect(!r_sh.isOk());
        try std.testing.expect(hasDiag(r_sh.diagnostics, "w.weight", "scales.shape"));

        const st_bad_dt =
            \\{
            \\  "w.weight": {"dtype": "U8",  "shape": [4, 32], "data_offsets": [0, 128]},
            \\  "w.scales": {"dtype": "F32", "shape": [4, 2],  "data_offsets": [128, 160]}
            \\}
        ;
        var hdr_dt = try qf.parseHeaderJson(a, st_bad_dt, 160);
        defer hdr_dt.deinit();
        var r_dt = try qf.detectSafetensorsSingle(a, &hdr_dt, null, &ov);
        defer r_dt.deinit();
        try std.testing.expect(!r_dt.isOk());
        try std.testing.expect(hasDiag(r_dt.diagnostics, "w.weight", "scale_dtype"));
    }

    // 2. Manifest FP8 split: valid 2D block; refusals on dtype mismatch, scale_dtype mismatch, and 2D/group scale shape mismatch.
    {
        const st_ok =
            \\{
            \\  "w.weight":           {"dtype": "F8_E4M3", "shape": [64, 128], "data_offsets": [0, 8192]},
            \\  "w.weight_scale_inv": {"dtype": "F32",     "shape": [2, 4],    "data_offsets": [8192, 8224]}
            \\}
        ;
        var hdr_ok = try qf.parseHeaderJson(a, st_ok, 8224);
        defer hdr_ok.deinit();
        var ov_ok = try qf.manifest.parseOverrides(
            a,
            \\{"w.weight": {"format": "fp8_e4m3", "storage": "split_tensors", "block_size": 32, "group_size": 32, "scale_dtype": "f32", "zero_point": "none", "transform": "none", "pack_order": "default"}}
        );
        defer ov_ok.deinit();
        var r_ok = try qf.detectSafetensorsSingle(a, &hdr_ok, null, &ov_ok);
        defer r_ok.deinit();
        try std.testing.expect(r_ok.isOk());
        try std.testing.expectEqual(qf.ScaleLayout.block_2d, r_ok.findWeight("w.weight").?.encoding.scale_layout);

        // Wrong FP8 variant (fp8_e5m2 vs F8_E4M3 tensor).
        var ov_wrong_dt = try qf.manifest.parseOverrides(
            a,
            \\{"w.weight": {"format": "fp8_e5m2", "storage": "split_tensors", "block_size": 32, "group_size": 32, "scale_dtype": "f32", "zero_point": "none", "transform": "none", "pack_order": "default"}}
        );
        defer ov_wrong_dt.deinit();
        var r_wdt = try qf.detectSafetensorsSingle(a, &hdr_ok, null, &ov_wrong_dt);
        defer r_wdt.deinit();
        try std.testing.expect(!r_wdt.isOk());
        try std.testing.expect(hasDiag(r_wdt.diagnostics, "w.weight", "dtype"));

        // Wrong 2D block scale shape (block_size=64 expects [1,4], given [2,4]).
        var ov_bad_blk = try qf.manifest.parseOverrides(
            a,
            \\{"w.weight": {"format": "fp8_e4m3", "storage": "split_tensors", "block_size": 64, "group_size": 32, "scale_dtype": "f32", "zero_point": "none", "transform": "none", "pack_order": "default"}}
        );
        defer ov_bad_blk.deinit();
        var r_blk = try qf.detectSafetensorsSingle(a, &hdr_ok, null, &ov_bad_blk);
        defer r_blk.deinit();
        try std.testing.expect(!r_blk.isOk());
        try std.testing.expect(hasDiag(r_blk.diagnostics, "w.weight", "scales.shape"));

        // Wrong group scale shape (block_size=1, group_size=32 expects [64,4], given [2,4]).
        var ov_bad_grp = try qf.manifest.parseOverrides(
            a,
            \\{"w.weight": {"format": "fp8_e4m3", "storage": "split_tensors", "group_size": 32, "scale_dtype": "f32", "zero_point": "none", "transform": "none", "pack_order": "default"}}
        );
        defer ov_bad_grp.deinit();
        var r_grp = try qf.detectSafetensorsSingle(a, &hdr_ok, null, &ov_bad_grp);
        defer r_grp.deinit();
        try std.testing.expect(!r_grp.isOk());
        try std.testing.expect(hasDiag(r_grp.diagnostics, "w.weight", "scales.shape"));
    }

    // 3. Manifest MLX split: valid mlx_q4_g64; refusals on group_size, dtype, missing biases, biases mismatch, U32 width, and aux companion.
    {
        const st_ok =
            \\{
            \\  "w.weight": {"dtype": "U32",  "shape": [4, 16], "data_offsets": [0, 256]},
            \\  "w.scales": {"dtype": "BF16", "shape": [4, 2],  "data_offsets": [256, 272]},
            \\  "w.biases": {"dtype": "BF16", "shape": [4, 2],  "data_offsets": [272, 288]}
            \\}
        ;
        var hdr_ok = try qf.parseHeaderJson(a, st_ok, 288);
        defer hdr_ok.deinit();
        var ov_ok = try qf.manifest.parseOverrides(
            a,
            \\{"w.weight": {"format": "mlx_q4_g64", "storage": "split_tensors", "group_size": 64, "scale_dtype": "bf16", "zero_point": "affine", "transform": "none", "pack_order": "default", "scales": "w.scales", "biases_or_zeros": "w.biases"}}
        );
        defer ov_ok.deinit();
        var r_ok = try qf.detectSafetensorsSingle(a, &hdr_ok, null, &ov_ok);
        defer r_ok.deinit();
        try std.testing.expect(r_ok.isOk());
        try std.testing.expectEqualSlices(u64, &.{ 4, 128 }, r_ok.findWeight("w.weight").?.shapeSlice());

        // Wrong group_size (32 != 64).
        var ov_gs = try qf.manifest.parseOverrides(
            a,
            \\{"w.weight": {"format": "mlx_q4_g64", "storage": "split_tensors", "group_size": 32, "scale_dtype": "bf16", "zero_point": "affine", "transform": "none", "pack_order": "default", "scales": "w.scales", "biases_or_zeros": "w.biases"}}
        );
        defer ov_gs.deinit();
        var r_gs = try qf.detectSafetensorsSingle(a, &hdr_ok, null, &ov_gs);
        defer r_gs.deinit();
        try std.testing.expect(!r_gs.isOk());
        try std.testing.expect(hasDiag(r_gs.diagnostics, "w.weight", "group_size"));

        // Missing biases_or_zeros.
        var ov_nb = try qf.manifest.parseOverrides(
            a,
            \\{"w.weight": {"format": "mlx_q4_g64", "storage": "split_tensors", "group_size": 64, "scale_dtype": "bf16", "zero_point": "affine", "transform": "none", "pack_order": "default", "scales": "w.scales"}}
        );
        defer ov_nb.deinit();
        var r_nb = try qf.detectSafetensorsSingle(a, &hdr_ok, null, &ov_nb);
        defer r_nb.deinit();
        try std.testing.expect(!r_nb.isOk());
        try std.testing.expect(hasDiag(r_nb.diagnostics, "w.weight", "biases_or_zeros"));

        // Wrong U32 width (15 instead of 16).
        const st_bad_u32 =
            \\{
            \\  "w.weight": {"dtype": "U32",  "shape": [4, 15], "data_offsets": [0, 240]},
            \\  "w.scales": {"dtype": "BF16", "shape": [4, 2],  "data_offsets": [240, 256]},
            \\  "w.biases": {"dtype": "BF16", "shape": [4, 2],  "data_offsets": [256, 272]}
            \\}
        ;
        var hdr_u32 = try qf.parseHeaderJson(a, st_bad_u32, 272);
        defer hdr_u32.deinit();
        var r_u32 = try qf.detectSafetensorsSingle(a, &hdr_u32, null, &ov_ok);
        defer r_u32.deinit();
        try std.testing.expect(!r_u32.isOk());
        try std.testing.expect(hasDiag(r_u32.diagnostics, "w.weight", "shape"));

        // Biases dtype mismatch vs scales (F16 vs BF16).
        const st_bad_bdt =
            \\{
            \\  "w.weight": {"dtype": "U32",  "shape": [4, 16], "data_offsets": [0, 256]},
            \\  "w.scales": {"dtype": "BF16", "shape": [4, 2],  "data_offsets": [256, 272]},
            \\  "w.biases": {"dtype": "F16",  "shape": [4, 2],  "data_offsets": [272, 288]}
            \\}
        ;
        var hdr_bdt = try qf.parseHeaderJson(a, st_bad_bdt, 288);
        defer hdr_bdt.deinit();
        var r_bdt = try qf.detectSafetensorsSingle(a, &hdr_bdt, null, &ov_ok);
        defer r_bdt.deinit();
        try std.testing.expect(!r_bdt.isOk());
        try std.testing.expect(hasDiag(r_bdt.diagnostics, "w.weight", "biases"));
    }

    // 4. Compressed-tensors FP8 path: valid block/channel/tensor; refusals on non-FP8 dtype, missing block_structure, bad scale shapes, and bad strategy.
    {
        const st_blk_ok =
            \\{
            \\  "w.weight":       {"dtype": "F8_E4M3", "shape": [64, 128], "data_offsets": [0, 8192]},
            \\  "w.weight_scale": {"dtype": "F32",     "shape": [2, 4],    "data_offsets": [8192, 8224]}
            \\}
        ;
        var hdr_blk = try qf.parseHeaderJson(a, st_blk_ok, 8224);
        defer hdr_blk.deinit();

        var cfg_blk = try qf.config_json.Config.parse(a,
            \\{"quantization_config":{"quant_method":"compressed-tensors","config_groups":{"g0":{"weights":{"type":"float","num_bits":8,"strategy":"block","block_structure":[32,32]}}}}}
        );
        defer cfg_blk.deinit();
        var r_ok = try qf.detectSafetensorsSingle(a, &hdr_blk, &cfg_blk, null);
        defer r_ok.deinit();
        try std.testing.expect(r_ok.isOk());
        try std.testing.expectEqual(qf.ScaleLayout.block_2d, r_ok.findWeight("w.weight").?.encoding.scale_layout);

        // Missing block_structure refused.
        var cfg_nobs = try qf.config_json.Config.parse(a,
            \\{"quantization_config":{"quant_method":"compressed-tensors","config_groups":{"g0":{"weights":{"type":"float","num_bits":8,"strategy":"block"}}}}}
        );
        defer cfg_nobs.deinit();
        var r_nobs = try qf.detectSafetensorsSingle(a, &hdr_blk, &cfg_nobs, null);
        defer r_nobs.deinit();
        try std.testing.expect(!r_nobs.isOk());
        try std.testing.expect(hasDiag(r_nobs.diagnostics, "w.weight", "block_structure"));

        // Non-FP8 tensor (I8) under float 8-bit group refused.
        const st_i8 =
            \\{
            \\  "w.weight":       {"dtype": "I8",  "shape": [64, 128], "data_offsets": [0, 8192]},
            \\  "w.weight_scale": {"dtype": "F32", "shape": [2, 4],    "data_offsets": [8192, 8224]}
            \\}
        ;
        var hdr_i8 = try qf.parseHeaderJson(a, st_i8, 8224);
        defer hdr_i8.deinit();
        var r_i8 = try qf.detectSafetensorsSingle(a, &hdr_i8, &cfg_blk, null);
        defer r_i8.deinit();
        try std.testing.expect(!r_i8.isOk());
        try std.testing.expect(hasDiag(r_i8.diagnostics, "w.weight", "dtype"));

        // Wrong 2D block scale shape ([4, 2] instead of [2, 4]) refused.
        const st_blk_bad =
            \\{
            \\  "w.weight":       {"dtype": "F8_E4M3", "shape": [64, 128], "data_offsets": [0, 8192]},
            \\  "w.weight_scale": {"dtype": "F32",     "shape": [4, 2],    "data_offsets": [8192, 8224]}
            \\}
        ;
        var hdr_blk_bad = try qf.parseHeaderJson(a, st_blk_bad, 8224);
        defer hdr_blk_bad.deinit();
        var r_blk_bad = try qf.detectSafetensorsSingle(a, &hdr_blk_bad, &cfg_blk, null);
        defer r_blk_bad.deinit();
        try std.testing.expect(!r_blk_bad.isOk());
        try std.testing.expect(hasDiag(r_blk_bad.diagnostics, "w.weight", "scales.shape"));

        // Unsupported FP8 strategy refused.
        var cfg_bad_strat = try qf.config_json.Config.parse(a,
            \\{"quantization_config":{"quant_method":"compressed-tensors","config_groups":{"g0":{"weights":{"type":"float","num_bits":8,"strategy":"group","group_size":32}}}}}
        );
        defer cfg_bad_strat.deinit();
        var r_strat = try qf.detectSafetensorsSingle(a, &hdr_blk, &cfg_bad_strat, null);
        defer r_strat.deinit();
        try std.testing.expect(!r_strat.isOk());
        try std.testing.expect(hasDiag(r_strat.diagnostics, "w.weight", "weights.strategy"));
    }
}

test "quickformats.detect: double-claimed companion, dense/interleaved/MXFP manifest guards, MLX mode, FP8 scale_fmt mismatch" {
    const a = std.testing.allocator;

    // 1. Two weights claiming the same scales companion -> claimEntry double-claim diagnostic.
    {
        const st_json =
            \\{
            \\  "a.weight":      {"dtype": "I8",  "shape": [4, 64], "data_offsets": [0, 256]},
            \\  "b.weight":      {"dtype": "I8",  "shape": [4, 64], "data_offsets": [256, 512]},
            \\  "shared.scales": {"dtype": "F32", "shape": [4, 2],  "data_offsets": [512, 544]}
            \\}
        ;
        var hdr = try qf.parseHeaderJson(a, st_json, 544);
        defer hdr.deinit();
        var ov = try qf.manifest.parseOverrides(
            a,
            \\{
            \\  "a.weight": {"format": "int8_sym", "storage": "split_tensors", "group_size": 32, "scale_dtype": "f32", "zero_point": "symmetric", "transform": "none", "pack_order": "default", "scales": "shared.scales"},
            \\  "b.weight": {"format": "int8_sym", "storage": "split_tensors", "group_size": 32, "scale_dtype": "f32", "zero_point": "symmetric", "transform": "none", "pack_order": "default", "scales": "shared.scales"}
            \\}
        );
        defer ov.deinit();
        var res = try qf.detectSafetensorsSingle(a, &hdr, null, &ov);
        defer res.deinit();
        try std.testing.expect(!res.isOk());
        try std.testing.expect(hasDiag(res.diagnostics, "shared.scales", "companion"));
    }

    // 2. Dense manifest with non-raw_dense storage refused.
    {
        const st_json =
            \\{"d.weight": {"dtype": "BF16", "shape": [4, 8], "data_offsets": [0, 64]}}
        ;
        var hdr = try qf.parseHeaderJson(a, st_json, 64);
        defer hdr.deinit();
        var ov = try qf.manifest.parseOverrides(
            a,
            \\{"d.weight": {"format": "bf16", "storage": "interleaved_blocks"}}
        );
        defer ov.deinit();
        var res = try qf.detectSafetensorsSingle(a, &hdr, null, &ov);
        defer res.deinit();
        try std.testing.expect(!res.isOk());
        try std.testing.expect(hasDiag(res.diagnostics, "d.weight", "storage"));
    }

    // 3. Interleaved manifest with mismatched non-zero group_size (64 != mxfp4 blockSize 32) refused.
    {
        const st_json =
            \\{"w.weight": {"dtype": "U8", "shape": [2, 34], "data_offsets": [0, 68]}}
        ;
        var hdr = try qf.parseHeaderJson(a, st_json, 68);
        defer hdr.deinit();
        var ov = try qf.manifest.parseOverrides(
            a,
            \\{"w.weight": {"format": "mxfp4", "storage": "interleaved_blocks", "group_size": 64, "scale_dtype": "e8m0", "zero_point": "none", "transform": "none", "pack_order": "default"}}
        );
        defer ov.deinit();
        var res = try qf.detectSafetensorsSingle(a, &hdr, null, &ov);
        defer res.deinit();
        try std.testing.expect(!res.isOk());
        try std.testing.expect(hasDiag(res.diagnostics, "w.weight", "group_size"));
    }

    // 4. MXFP split manifest: group_size != 32 refused; scale_dtype != e8m0 (with matching F32 companion) refused.
    {
        const st_u8 =
            \\{
            \\  "w.weight": {"dtype": "U8", "shape": [4, 32], "data_offsets": [0, 128]},
            \\  "w.scales": {"dtype": "U8", "shape": [4, 2],  "data_offsets": [128, 136]}
            \\}
        ;
        var hdr_u8 = try qf.parseHeaderJson(a, st_u8, 136);
        defer hdr_u8.deinit();
        var ov_bad_gs = try qf.manifest.parseOverrides(
            a,
            \\{"w.weight": {"format": "mxfp4", "storage": "split_tensors", "group_size": 64, "scale_dtype": "e8m0", "zero_point": "none", "transform": "none", "pack_order": "default"}}
        );
        defer ov_bad_gs.deinit();
        var r_gs = try qf.detectSafetensorsSingle(a, &hdr_u8, null, &ov_bad_gs);
        defer r_gs.deinit();
        try std.testing.expect(!r_gs.isOk());
        try std.testing.expect(hasDiag(r_gs.diagnostics, "w.weight", "group_size"));

        const st_f32_sc =
            \\{
            \\  "w.weight": {"dtype": "U8",  "shape": [4, 32], "data_offsets": [0, 128]},
            \\  "w.scales": {"dtype": "F32", "shape": [4, 2],  "data_offsets": [128, 160]}
            \\}
        ;
        var hdr_f32 = try qf.parseHeaderJson(a, st_f32_sc, 160);
        defer hdr_f32.deinit();
        var ov_bad_sdt = try qf.manifest.parseOverrides(
            a,
            \\{"w.weight": {"format": "mxfp4", "storage": "split_tensors", "group_size": 32, "scale_dtype": "f32", "zero_point": "none", "transform": "none", "pack_order": "default"}}
        );
        defer ov_bad_sdt.deinit();
        var r_sdt = try qf.detectSafetensorsSingle(a, &hdr_f32, null, &ov_bad_sdt);
        defer r_sdt.deinit();
        try std.testing.expect(!r_sdt.isOk());
        try std.testing.expect(hasDiag(r_sdt.diagnostics, "w.weight", "scale_dtype"));
    }

    // 5. MLX config with non-affine mode refused.
    {
        const st_json =
            \\{
            \\  "p.weight": {"dtype": "U32",  "shape": [4, 16], "data_offsets": [0, 256]},
            \\  "p.scales": {"dtype": "BF16", "shape": [4, 2],  "data_offsets": [256, 272]},
            \\  "p.biases": {"dtype": "BF16", "shape": [4, 2],  "data_offsets": [272, 288]}
            \\}
        ;
        var hdr = try qf.parseHeaderJson(a, st_json, 288);
        defer hdr.deinit();
        var cfg = try qf.config_json.Config.parse(
            a,
            "{\"quantization\": {\"bits\": 4, \"group_size\": 64, \"mode\": \"mxfp4\"}}",
        );
        defer cfg.deinit();
        var res = try qf.detectSafetensorsSingle(a, &hdr, &cfg, null);
        defer res.deinit();
        try std.testing.expect(!res.isOk());
        try std.testing.expect(hasDiag(res.diagnostics, "p.weight", "mode"));
    }

    // 6. FP8 config scale_fmt "ue8m0" with F32 scale companion refused (field = "scale_dtype").
    {
        const st_json =
            \\{
            \\  "proj.weight":           {"dtype": "F8_E4M3", "shape": [64, 128], "data_offsets": [0, 8192]},
            \\  "proj.weight_scale_inv": {"dtype": "F32",     "shape": [2, 4],    "data_offsets": [8192, 8224]}
            \\}
        ;
        var hdr = try qf.parseHeaderJson(a, st_json, 8224);
        defer hdr.deinit();
        var cfg = try qf.config_json.Config.parse(
            a,
            "{\"quantization_config\": {\"quant_method\": \"fp8\", \"weight_block_size\": [32, 32], \"scale_fmt\": \"ue8m0\"}}",
        );
        defer cfg.deinit();
        var res = try qf.detectSafetensorsSingle(a, &hdr, &cfg, null);
        defer res.deinit();
        try std.testing.expect(!res.isOk());
        try std.testing.expect(hasDiag(res.diagnostics, "proj.weight", "scale_dtype"));
    }
}

test "quickformats.collections: standalone 3D claim, stacked num_experts=0, duplicate names, and out-of-range expert_idx" {
    const a = std.testing.allocator;
    const enc: qf.Encoding = .{
        .format = .{ .quant = .mxfp4 },
        .storage = .split_tensors,
        .orientation = .row_major_nt,
        .group_size = 32,
        .block_m = 1,
        .scale_layout = .per_group,
        .scale_dtype = .e8m0,
        .zero_point = .none,
        .transform = .none,
        .pack_order = .default,
        .precision_sensitive = true,
    };

    // 1. Explicit .standalone spec on a 3D tensor claims it cleanly (if .standalone were a no-op,
    //    the 3D tensor would be rejected as an unclassified 3D tensor).
    {
        const weights = [_]qf.WeightDescriptor{
            makeTestWeight("l0.shared_3d.w", &.{ 4, 8, 64 }, enc, 1024),
        };
        const specs = [_]qf.CollectionSpec{
            .{ .standalone = "l0.shared_3d.w" },
        };
        var res = try qf.groupExpertCollections(a, &weights, &specs);
        defer res.deinit();
        try std.testing.expect(res.isOk());
        try std.testing.expectEqual(@as(usize, 1), res.standalone_weights.len);
        try std.testing.expectEqualStrings("l0.shared_3d.w", res.standalone_weights[0].name);
    }

    // 2. Stacked collection with num_experts == 0 refused even when tensor dim 0 is also 0.
    {
        const weights = [_]qf.WeightDescriptor{
            makeTestWeight("l0.stacked_empty.w", &.{ 0, 8, 64 }, enc, 0),
        };
        const specs = [_]qf.CollectionSpec{
            .{ .stacked = .{ .collection_name = "l0.routed", .tensor_name = "l0.stacked_empty.w", .num_experts = 0 } },
        };
        var res = try qf.groupExpertCollections(a, &weights, &specs);
        defer res.deinit();
        try std.testing.expect(!res.isOk());
        try std.testing.expect(hasDiag(res.diagnostics, "l0.stacked_empty.w", "num_experts"));
    }

    // 3. Duplicate weight descriptor name refused.
    {
        const weights = [_]qf.WeightDescriptor{
            makeTestWeight("dup.w", &.{ 8, 64 }, enc, 256),
            makeTestWeight("dup.w", &.{ 8, 64 }, enc, 256),
        };
        var res = try qf.groupExpertCollections(a, &weights, &.{});
        defer res.deinit();
        try std.testing.expect(!res.isOk());
        try std.testing.expect(hasDiag(res.diagnostics, "dup.w", "name"));
    }

    // 4. Per-expert out-of-range expert_idx >= num_experts refused naming the offending tensor.
    {
        const weights = [_]qf.WeightDescriptor{
            makeTestWeight("l0.e0.w", &.{ 8, 64 }, enc, 256),
            makeTestWeight("l0.e_oob.w", &.{ 8, 64 }, enc, 256),
        };
        const members = [_]qf.PerExpertMember{
            .{ .expert_idx = 0, .tensor_name = "l0.e0.w" },
            .{ .expert_idx = 2, .tensor_name = "l0.e_oob.w" },
        };
        const specs = [_]qf.CollectionSpec{.{ .per_expert = .{
            .collection_name = "l0.gate",
            .num_experts = 2,
            .members = &members,
        } }};
        var res = try qf.groupExpertCollections(a, &weights, &specs);
        defer res.deinit();
        try std.testing.expect(!res.isOk());
        try std.testing.expect(hasDiag(res.diagnostics, "l0.e_oob.w", "expert_idx"));
    }
}

test "quickformats.codecs: decoded block zero-point behaviour matches codec-exported interleavedSpec across all families" {
    const a = std.testing.allocator;

    // Test every quantized format through row_codec.quantizeRow/dequantizeRow and verify
    // that the codec's exported `interleavedSpec(fmt).zero_point` matches actual decode behavior.
    for (qf.QuantFormat.ALL) |fmt| {
        const spec = qf.codecs.row_codec.interleavedSpec(fmt);
        try std.testing.expectEqual(@as(u32, @intCast(fmt.blockSize())), spec.group_size);
        if (spec.is_dense_float) {
            try std.testing.expectEqual(qf.manifest.ZeroPointKind.none, spec.zero_point);
            continue;
        }

        const bs = fmt.blockSize();
        const bb = fmt.blockBytes();
        const buf = try a.alloc(u8, bb);
        defer a.free(buf);
        const src = try a.alloc(f32, bs);
        defer a.free(src);
        const neg_src = try a.alloc(f32, bs);
        defer a.free(neg_src);
        const out = try a.alloc(f32, bs);
        defer a.free(out);
        const neg_out = try a.alloc(f32, bs);
        defer a.free(neg_out);

        // Asymmetric strictly positive block [1.0 .. 15.0] vs negated [-1.0 .. -15.0].
        for (0..bs) |i| {
            const v: f32 = 1.0 + @as(f32, @floatFromInt(i % 15));
            src[i] = v;
            neg_src[i] = -v;
        }
        _ = try qf.codecs.row_codec.quantizeRow(fmt, src, buf);
        try qf.codecs.row_codec.dequantizeRow(fmt, buf, out);
        _ = try qf.codecs.row_codec.quantizeRow(fmt, neg_src, buf);
        try qf.codecs.row_codec.dequantizeRow(fmt, buf, neg_out);

        var max_sign_asym: f32 = 0.0;
        for (out, neg_out) |p, n| max_sign_asym = @max(max_sign_asym, @abs(p + n));

        // 1. Wide dynamic range block [1/64, 4.0] (256:1) + E2M1 non-uniform grid:
        //    floating-point codecs (zero_point == .none) preserve small values alongside large ones
        //    or are exact on the non-uniform E2M1 grid; uniform/centered integer codecs cannot.
        const fp_grid = [_]f32{ -6.0, -4.0, -3.0, -2.0, -1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0 };
        for (0..bs) |i| src[i] = fp_grid[i % fp_grid.len];
        _ = try qf.codecs.row_codec.quantizeRow(fmt, src, buf);
        try qf.codecs.row_codec.dequantizeRow(fmt, buf, out);
        var max_fp_err: f32 = 0.0;
        for (src, out) |s, o| max_fp_err = @max(max_fp_err, @abs(s - o));

        @memset(src, 1.5);
        src[0] = -1.5;
        src[1] = 0.00390625;
        _ = try qf.codecs.row_codec.quantizeRow(fmt, src, buf);
        try qf.codecs.row_codec.dequantizeRow(fmt, buf, out);
        const small_rel_err = @abs(out[1] - 0.00390625) / 0.00390625;

        // 2. High-offset narrow band [100.0 .. 100.15] (and negative [-100.15 .. -100.0]):
        //    bias/dmin affine codecs resolve the 0.05 steps cleanly (err < 0.2), whereas symmetric
        //    codecs quantize relative to 0 (step >= 0.78 even at 8-bit).
        const shifted_pos = try a.alloc(f32, bs);
        defer a.free(shifted_pos);
        const shifted_neg = try a.alloc(f32, bs);
        defer a.free(shifted_neg);
        for (0..bs) |i| {
            const off: f32 = @as(f32, @floatFromInt(i % 7)) * 0.15;
            shifted_pos[i] = 128.0 + off;
            shifted_neg[i] = -(128.0 + off);
        }
        _ = try qf.codecs.row_codec.quantizeRow(fmt, shifted_pos, buf);
        try qf.codecs.row_codec.dequantizeRow(fmt, buf, out);
        var err_pos: f32 = 0.0;
        for (shifted_pos, out) |s, o| err_pos = @max(err_pos, @abs(s - o));

        _ = try qf.codecs.row_codec.quantizeRow(fmt, shifted_neg, buf);
        try qf.codecs.row_codec.dequantizeRow(fmt, buf, neg_out);
        var err_neg: f32 = 0.0;
        for (shifted_neg, neg_out) |s, o| err_neg = @max(err_neg, @abs(s - o));

        // 3. Asymmetric unsigned ramp [0..15] (16 distinct non-negative levels):
        //    AWQ unsigned-zp 4-bit reconstructs with 0 error; symmetric signed 4-bit cannot.
        for (0..bs) |i| src[i] = @floatFromInt(i % 16);
        _ = try qf.codecs.row_codec.quantizeRow(fmt, src, buf);
        try qf.codecs.row_codec.dequantizeRow(fmt, buf, out);
        var ramp_err: f32 = 0.0;
        for (src, out) |s, o| ramp_err = @max(ramp_err, @abs(s - o));

        const has_fp_dynamic_range = (small_rel_err < 0.35) or (max_fp_err < 0.25 and fmt.bitsPerWeight() < 5.0);
        const has_affine_offset = (err_pos < 0.25) or (err_neg < 0.25) or (ramp_err == 0.0 and fmt.bitsPerWeight() < 5.0);

        switch (spec.zero_point) {
            .none => {
                // Floating-point formats (FP8 / MXFP / NVFP4) have non-uniform FP dynamic range
                // and odd sign symmetry under negation.
                try std.testing.expect(has_fp_dynamic_range);
                try std.testing.expect(max_sign_asym < 1e-4);

                // For block-128 FP8 interleaved codecs, verify scale_dtype behaviorally:
                // blockBytes - blockSize must equal the declared scale byte width, and a
                // tiny block value (1e-5 => scale 1e-5/448 = 2.23e-8, below F16 min subnormal)
                // only survives round-trip when the codec stores an F32 scale.
                if (fmt == .fp8_e4m3 or fmt == .fp8_e5m2) {
                    const scale_bytes: usize = switch (spec.scale_dtype) {
                        .f32 => 4,
                        .bf16, .f16 => 2,
                        .e8m0, .fp8_e4m3, .u8_lut_sel, .u4_lut_sel => 1,
                        .none => 0,
                    };
                    try std.testing.expectEqual(bb - bs, scale_bytes);
                    @memset(src, 1e-5);
                    _ = try qf.codecs.row_codec.quantizeRow(fmt, src, buf);
                    try qf.codecs.row_codec.dequantizeRow(fmt, buf, out);
                    const sub_f16_ok = @abs(out[0] - 1e-5) / 1e-5 < 0.05;
                    try std.testing.expectEqual(spec.scale_dtype == .f32, sub_f16_ok);
                }
            },
            .symmetric => {
                // Symmetric codecs have neither floating-point dynamic range nor a per-block affine offset.
                try std.testing.expect(!has_fp_dynamic_range);
                try std.testing.expect(!has_affine_offset);
            },
            .affine => {
                // Affine codecs carry an explicit bias / dmin / zero-point offset and are not floating-point.
                try std.testing.expect(!has_fp_dynamic_range);
                try std.testing.expect(has_affine_offset);
            },
        }
    }
}

test "quickformats.detect: mlx_q4_g32, manifest block_size guards, split zero_point/scale_dtype, int8_sym required fields, MLX dtype/aux" {
    const a = std.testing.allocator;

    // 1. mlx_q4_g32 end-to-end via config.json and via manifest (verifies group_size = 32, not 64).
    {
        // Logical [4, 128] with 4-bit g32 -> U32 [4, 16], scales/biases [4, 4].
        const st_g32 =
            \\{
            \\  "w.weight": {"dtype": "U32",  "shape": [4, 16], "data_offsets": [0, 256]},
            \\  "w.scales": {"dtype": "BF16", "shape": [4, 4],  "data_offsets": [256, 288]},
            \\  "w.biases": {"dtype": "BF16", "shape": [4, 4],  "data_offsets": [288, 320]}
            \\}
        ;
        var hdr = try qf.parseHeaderJson(a, st_g32, 320);
        defer hdr.deinit();

        var cfg = try qf.config_json.Config.parse(a, "{\"quantization\": {\"bits\": 4, \"group_size\": 32}}");
        defer cfg.deinit();
        var r_cfg = try qf.detectSafetensorsSingle(a, &hdr, &cfg, null);
        defer r_cfg.deinit();
        try std.testing.expect(r_cfg.isOk());
        const wd = r_cfg.findWeight("w.weight") orelse return error.MissingWeight;
        try std.testing.expect(wd.encoding.format.eql(.{ .quant = .mlx_q4_g32 }));
        try std.testing.expectEqual(@as(u32, 32), wd.encoding.group_size);
        try std.testing.expectEqualSlices(u64, &.{ 4, 128 }, wd.shapeSlice());

        var ov_g32 = try qf.manifest.parseOverrides(
            a,
            \\{"w.weight": {"format": "mlx_q4_g32", "storage": "split_tensors", "group_size": 32, "scale_dtype": "bf16", "zero_point": "affine", "transform": "none", "pack_order": "default", "scales": "w.scales", "biases_or_zeros": "w.biases"}}
        );
        defer ov_g32.deinit();
        var r_ov = try qf.detectSafetensorsSingle(a, &hdr, null, &ov_g32);
        defer r_ov.deinit();
        try std.testing.expect(r_ov.isOk());
        try std.testing.expect(r_ov.findWeight("w.weight").?.encoding.format.eql(.{ .quant = .mlx_q4_g32 }));
    }

    // 2. Manifest block_size != format block refused outside FP8 split (interleaved, int8_sym, MXFP split, MLX split).
    {
        const st_interleaved =
            \\{"w.weight": {"dtype": "U8", "shape": [2, 34], "data_offsets": [0, 68]}}
        ;
        var h_int = try qf.parseHeaderJson(a, st_interleaved, 68);
        defer h_int.deinit();
        var ov_int = try qf.manifest.parseOverrides(
            a,
            \\{"w.weight": {"format": "mxfp4", "storage": "interleaved_blocks", "block_size": 8, "scale_dtype": "e8m0", "zero_point": "none", "transform": "none", "pack_order": "default"}}
        );
        defer ov_int.deinit();
        var r_int = try qf.detectSafetensorsSingle(a, &h_int, null, &ov_int);
        defer r_int.deinit();
        try std.testing.expect(!r_int.isOk());
        try std.testing.expect(hasDiag(r_int.diagnostics, "w.weight", "block_size"));

        const st_i8 =
            \\{
            \\  "w.weight": {"dtype": "I8",  "shape": [4, 64], "data_offsets": [0, 256]},
            \\  "w.scales": {"dtype": "F32", "shape": [4, 2],  "data_offsets": [256, 288]}
            \\}
        ;
        var h_i8 = try qf.parseHeaderJson(a, st_i8, 288);
        defer h_i8.deinit();
        var ov_i8_bs = try qf.manifest.parseOverrides(
            a,
            \\{"w.weight": {"format": "int8_sym", "storage": "split_tensors", "block_size": 8, "group_size": 32, "scale_dtype": "f32", "zero_point": "symmetric", "transform": "none", "pack_order": "default"}}
        );
        defer ov_i8_bs.deinit();
        var r_i8_bs = try qf.detectSafetensorsSingle(a, &h_i8, null, &ov_i8_bs);
        defer r_i8_bs.deinit();
        try std.testing.expect(!r_i8_bs.isOk());
        try std.testing.expect(hasDiag(r_i8_bs.diagnostics, "w.weight", "block_size"));

        // int8_sym manifest missing transform and missing pack_order both refused.
        var ov_i8_notr = try qf.manifest.parseOverrides(
            a,
            \\{"w.weight": {"format": "int8_sym", "storage": "split_tensors", "group_size": 32, "scale_dtype": "f32", "zero_point": "symmetric", "pack_order": "default"}}
        );
        defer ov_i8_notr.deinit();
        var r_i8_notr = try qf.detectSafetensorsSingle(a, &h_i8, null, &ov_i8_notr);
        defer r_i8_notr.deinit();
        try std.testing.expect(!r_i8_notr.isOk());
        try std.testing.expect(hasDiag(r_i8_notr.diagnostics, "w.weight", "transform"));

        var ov_i8_nopo = try qf.manifest.parseOverrides(
            a,
            \\{"w.weight": {"format": "int8_sym", "storage": "split_tensors", "group_size": 32, "scale_dtype": "f32", "zero_point": "symmetric", "transform": "none"}}
        );
        defer ov_i8_nopo.deinit();
        var r_i8_nopo = try qf.detectSafetensorsSingle(a, &h_i8, null, &ov_i8_nopo);
        defer r_i8_nopo.deinit();
        try std.testing.expect(!r_i8_nopo.isOk());
        try std.testing.expect(hasDiag(r_i8_nopo.diagnostics, "w.weight", "pack_order"));
    }

    // 3. MXFP split zero_point != none and block_size != 1 refused.
    {
        const st_mx =
            \\{
            \\  "w.weight": {"dtype": "U8", "shape": [4, 32], "data_offsets": [0, 128]},
            \\  "w.scales": {"dtype": "U8", "shape": [4, 2],  "data_offsets": [128, 136]}
            \\}
        ;
        var h_mx = try qf.parseHeaderJson(a, st_mx, 136);
        defer h_mx.deinit();

        var ov_zp = try qf.manifest.parseOverrides(
            a,
            \\{"w.weight": {"format": "mxfp4", "storage": "split_tensors", "group_size": 32, "scale_dtype": "e8m0", "zero_point": "symmetric", "transform": "none", "pack_order": "default"}}
        );
        defer ov_zp.deinit();
        var r_zp = try qf.detectSafetensorsSingle(a, &h_mx, null, &ov_zp);
        defer r_zp.deinit();
        try std.testing.expect(!r_zp.isOk());
        try std.testing.expect(hasDiag(r_zp.diagnostics, "w.weight", "zero_point"));

        var ov_bs = try qf.manifest.parseOverrides(
            a,
            \\{"w.weight": {"format": "mxfp4", "storage": "split_tensors", "block_size": 8, "group_size": 32, "scale_dtype": "e8m0", "zero_point": "none", "transform": "none", "pack_order": "default"}}
        );
        defer ov_bs.deinit();
        var r_bs = try qf.detectSafetensorsSingle(a, &h_mx, null, &ov_bs);
        defer r_bs.deinit();
        try std.testing.expect(!r_bs.isOk());
        try std.testing.expect(hasDiag(r_bs.diagnostics, "w.weight", "block_size"));
    }

    // 4. FP8 manifest isValidFp8ScaleDType (u8_lut_sel with U8 companion) and zero_point != none refused.
    {
        const st_fp8_u8 =
            \\{
            \\  "w.weight":           {"dtype": "F8_E4M3", "shape": [64, 128], "data_offsets": [0, 8192]},
            \\  "w.weight_scale_inv": {"dtype": "U8",      "shape": [2, 4],    "data_offsets": [8192, 8200]}
            \\}
        ;
        var h_u8 = try qf.parseHeaderJson(a, st_fp8_u8, 8200);
        defer h_u8.deinit();
        var ov_lut = try qf.manifest.parseOverrides(
            a,
            \\{"w.weight": {"format": "fp8_e4m3", "storage": "split_tensors", "block_size": 32, "group_size": 32, "scale_dtype": "u8_lut_sel", "zero_point": "none", "transform": "none", "pack_order": "default"}}
        );
        defer ov_lut.deinit();
        var r_lut = try qf.detectSafetensorsSingle(a, &h_u8, null, &ov_lut);
        defer r_lut.deinit();
        try std.testing.expect(!r_lut.isOk());
        try std.testing.expect(hasDiag(r_lut.diagnostics, "w.weight", "scale_dtype"));

        var ov_zp = try qf.manifest.parseOverrides(
            a,
            \\{"w.weight": {"format": "fp8_e4m3", "storage": "split_tensors", "block_size": 32, "group_size": 32, "scale_dtype": "e8m0", "zero_point": "symmetric", "transform": "none", "pack_order": "default"}}
        );
        defer ov_zp.deinit();
        var r_zp = try qf.detectSafetensorsSingle(a, &h_u8, null, &ov_zp);
        defer r_zp.deinit();
        try std.testing.expect(!r_zp.isOk());
        try std.testing.expect(hasDiag(r_zp.diagnostics, "w.weight", "zero_point"));
    }

    // 5. MLX split manifest: non-U32 dtype, non-float scale_dtype (e8m0+U8), zero_point != affine,
    //    block_size != 1, and disallowed g_idx / quant_map companions all refused.
    {
        const st_mlx_u8sc =
            \\{
            \\  "w.weight": {"dtype": "U32",  "shape": [4, 16], "data_offsets": [0, 256]},
            \\  "w.scales": {"dtype": "U8",   "shape": [4, 2],  "data_offsets": [256, 264]},
            \\  "w.biases": {"dtype": "U8",   "shape": [4, 2],  "data_offsets": [264, 272]}
            \\}
        ;
        var h_u8sc = try qf.parseHeaderJson(a, st_mlx_u8sc, 272);
        defer h_u8sc.deinit();
        var ov_e8m0 = try qf.manifest.parseOverrides(
            a,
            \\{"w.weight": {"format": "mlx_q4_g64", "storage": "split_tensors", "group_size": 64, "scale_dtype": "e8m0", "zero_point": "affine", "transform": "none", "pack_order": "default", "scales": "w.scales", "biases_or_zeros": "w.biases"}}
        );
        defer ov_e8m0.deinit();
        var r_e8m0 = try qf.detectSafetensorsSingle(a, &h_u8sc, null, &ov_e8m0);
        defer r_e8m0.deinit();
        try std.testing.expect(!r_e8m0.isOk());
        try std.testing.expect(hasDiag(r_e8m0.diagnostics, "w.weight", "scale_dtype"));

        const st_mlx_baddt =
            \\{
            \\  "w.weight": {"dtype": "BF16", "shape": [4, 32], "data_offsets": [0, 256]},
            \\  "w.scales": {"dtype": "BF16", "shape": [4, 2],  "data_offsets": [256, 272]},
            \\  "w.biases": {"dtype": "BF16", "shape": [4, 2],  "data_offsets": [272, 288]}
            \\}
        ;
        var h_baddt = try qf.parseHeaderJson(a, st_mlx_baddt, 288);
        defer h_baddt.deinit();
        var ov_base = try qf.manifest.parseOverrides(
            a,
            \\{"w.weight": {"format": "mlx_q4_g64", "storage": "split_tensors", "group_size": 64, "scale_dtype": "bf16", "zero_point": "affine", "transform": "none", "pack_order": "default", "scales": "w.scales", "biases_or_zeros": "w.biases"}}
        );
        defer ov_base.deinit();
        var r_baddt = try qf.detectSafetensorsSingle(a, &h_baddt, null, &ov_base);
        defer r_baddt.deinit();
        try std.testing.expect(!r_baddt.isOk());
        try std.testing.expect(hasDiag(r_baddt.diagnostics, "w.weight", "dtype"));

        const st_mlx_aux =
            \\{
            \\  "w.weight":    {"dtype": "U32",  "shape": [4, 16], "data_offsets": [0, 256]},
            \\  "w.scales":    {"dtype": "BF16", "shape": [4, 2],  "data_offsets": [256, 272]},
            \\  "w.biases":    {"dtype": "BF16", "shape": [4, 2],  "data_offsets": [272, 288]},
            \\  "w.g_idx":     {"dtype": "I32",  "shape": [128],   "data_offsets": [288, 800]},
            \\  "w.quant_map": {"dtype": "F32",  "shape": [16],    "data_offsets": [800, 864]}
            \\}
        ;
        var h_aux = try qf.parseHeaderJson(a, st_mlx_aux, 864);
        defer h_aux.deinit();

        const Case = struct { json: []const u8, field: []const u8 };
        const aux_cases = [_]Case{
            .{ .json = "{\"w.weight\":{\"format\":\"mlx_q4_g64\",\"storage\":\"split_tensors\",\"group_size\":64,\"scale_dtype\":\"bf16\",\"zero_point\":\"symmetric\",\"transform\":\"none\",\"pack_order\":\"default\",\"scales\":\"w.scales\",\"biases_or_zeros\":\"w.biases\"}}", .field = "zero_point" },
            .{ .json = "{\"w.weight\":{\"format\":\"mlx_q4_g64\",\"storage\":\"split_tensors\",\"block_size\":8,\"group_size\":64,\"scale_dtype\":\"bf16\",\"zero_point\":\"affine\",\"transform\":\"none\",\"pack_order\":\"default\",\"scales\":\"w.scales\",\"biases_or_zeros\":\"w.biases\"}}", .field = "block_size" },
            .{ .json = "{\"w.weight\":{\"format\":\"mlx_q4_g64\",\"storage\":\"split_tensors\",\"group_size\":64,\"scale_dtype\":\"bf16\",\"zero_point\":\"affine\",\"transform\":\"none\",\"pack_order\":\"default\",\"scales\":\"w.scales\",\"biases_or_zeros\":\"w.biases\",\"g_idx\":\"w.g_idx\"}}", .field = "g_idx" },
            .{ .json = "{\"w.weight\":{\"format\":\"mlx_q4_g64\",\"storage\":\"split_tensors\",\"group_size\":64,\"scale_dtype\":\"bf16\",\"zero_point\":\"affine\",\"transform\":\"none\",\"pack_order\":\"default\",\"scales\":\"w.scales\",\"biases_or_zeros\":\"w.biases\",\"quant_map\":\"w.quant_map\"}}", .field = "quant_map" },
        };
        for (aux_cases) |c| {
            var ov = try qf.manifest.parseOverrides(a, c.json);
            defer ov.deinit();
            var res = try qf.detectSafetensorsSingle(a, &h_aux, null, &ov);
            defer res.deinit();
            try std.testing.expect(!res.isOk());
            try std.testing.expect(hasDiag(res.diagnostics, "w.weight", c.field));
        }
    }
}

test "quickformats.detect: FP8 E5M2 path, U8/F16 scale companions, and invalid scale_fmt refusal" {
    const a = std.testing.allocator;

    // 1. F8_E5M2 tensor resolved through resolveFp8Tensor (kills dropping e5m2 in fp8QuantFormatFromDType).
    {
        var cfg = try qf.config_json.Config.parse(
            a,
            "{\"quantization_config\": {\"quant_method\": \"fp8\", \"weight_block_size\": [32, 32]}}",
        );
        defer cfg.deinit();
        const st_e5m2 =
            \\{
            \\  "proj_e5m2.weight":           {"dtype": "F8_E5M2", "shape": [64, 128], "data_offsets": [0, 8192]},
            \\  "proj_e5m2.weight_scale_inv": {"dtype": "F32",     "shape": [2, 4],    "data_offsets": [8192, 8224]}
            \\}
        ;
        var hdr = try qf.parseHeaderJson(a, st_e5m2, 8224);
        defer hdr.deinit();
        var res = try qf.detectSafetensorsSingle(a, &hdr, &cfg, null);
        defer res.deinit();
        try std.testing.expect(res.isOk());
        const wd = res.findWeight("proj_e5m2.weight") orelse return error.MissingWeight;
        try std.testing.expect(wd.encoding.format.eql(.{ .quant = .fp8_e5m2 }));
        try std.testing.expectEqual(qf.manifest.ScaleDType.f32, wd.encoding.scale_dtype);
        try std.testing.expectEqual(qf.ScaleLayout.block_2d, wd.encoding.scale_layout);
    }

    // 2. FP8 U8 (ue8m0) scale companion and F16 scale companion (kills fp8ScaleDTypeFromTag U8/F16 mutants).
    {
        var cfg_absent = try qf.config_json.Config.parse(
            a,
            "{\"quantization_config\": {\"quant_method\": \"fp8\", \"weight_block_size\": [32, 32]}}",
        );
        defer cfg_absent.deinit();
        var cfg_ue8m0 = try qf.config_json.Config.parse(
            a,
            "{\"quantization_config\": {\"quant_method\": \"fp8\", \"weight_block_size\": [32, 32], \"scale_fmt\": \"ue8m0\"}}",
        );
        defer cfg_ue8m0.deinit();
        var cfg_f16 = try qf.config_json.Config.parse(
            a,
            "{\"quantization_config\": {\"quant_method\": \"fp8\", \"weight_block_size\": [32, 32], \"scale_fmt\": \"f16\"}}",
        );
        defer cfg_f16.deinit();
        var cfg_bf16 = try qf.config_json.Config.parse(
            a,
            "{\"quantization_config\": {\"quant_method\": \"fp8\", \"weight_block_size\": [32, 32], \"scale_fmt\": \"bf16\"}}",
        );
        defer cfg_bf16.deinit();

        const st_u8 =
            \\{
            \\  "proj.weight":           {"dtype": "F8_E4M3", "shape": [64, 128], "data_offsets": [0, 8192]},
            \\  "proj.weight_scale_inv": {"dtype": "U8",      "shape": [2, 4],    "data_offsets": [8192, 8200]}
            \\}
        ;
        var h_u8 = try qf.parseHeaderJson(a, st_u8, 8200);
        defer h_u8.deinit();
        for ([_]*const qf.config_json.Config{ &cfg_absent, &cfg_ue8m0 }) |cfg| {
            var res = try qf.detectSafetensorsSingle(a, &h_u8, cfg, null);
            defer res.deinit();
            try std.testing.expect(res.isOk());
            const wd = res.findWeight("proj.weight") orelse return error.MissingWeight;
            try std.testing.expectEqual(qf.manifest.ScaleDType.e8m0, wd.encoding.scale_dtype);
        }

        const st_f16 =
            \\{
            \\  "proj.weight":           {"dtype": "F8_E4M3", "shape": [64, 128], "data_offsets": [0, 8192]},
            \\  "proj.weight_scale_inv": {"dtype": "F16",     "shape": [2, 4],    "data_offsets": [8192, 8208]}
            \\}
        ;
        var h_f16 = try qf.parseHeaderJson(a, st_f16, 8208);
        defer h_f16.deinit();
        for ([_]*const qf.config_json.Config{ &cfg_absent, &cfg_f16 }) |cfg| {
            var res = try qf.detectSafetensorsSingle(a, &h_f16, cfg, null);
            defer res.deinit();
            try std.testing.expect(res.isOk());
            const wd = res.findWeight("proj.weight") orelse return error.MissingWeight;
            try std.testing.expectEqual(qf.manifest.ScaleDType.f16, wd.encoding.scale_dtype);
        }

        const st_bf16 =
            \\{
            \\  "proj.weight":           {"dtype": "F8_E4M3", "shape": [64, 128], "data_offsets": [0, 8192]},
            \\  "proj.weight_scale_inv": {"dtype": "BF16",    "shape": [2, 4],    "data_offsets": [8192, 8208]}
            \\}
        ;
        var h_bf16 = try qf.parseHeaderJson(a, st_bf16, 8208);
        defer h_bf16.deinit();
        for ([_]*const qf.config_json.Config{ &cfg_absent, &cfg_bf16 }) |cfg| {
            var res = try qf.detectSafetensorsSingle(a, &h_bf16, cfg, null);
            defer res.deinit();
            try std.testing.expect(res.isOk());
            const wd = res.findWeight("proj.weight") orelse return error.MissingWeight;
            try std.testing.expectEqual(qf.manifest.ScaleDType.bf16, wd.encoding.scale_dtype);
        }
    }

    // 3. scale_fmt values that parse as ScaleDType but are invalid for FP8 ("u8_lut_sel", "none")
    //    must be refused by isValidFp8ScaleDType (field = "scale_fmt"), even with a U8 companion.
    {
        const st_u8 =
            \\{
            \\  "proj.weight":           {"dtype": "F8_E4M3", "shape": [64, 128], "data_offsets": [0, 8192]},
            \\  "proj.weight_scale_inv": {"dtype": "U8",      "shape": [2, 4],    "data_offsets": [8192, 8200]}
            \\}
        ;
        var h_u8 = try qf.parseHeaderJson(a, st_u8, 8200);
        defer h_u8.deinit();

        for ([_][]const u8{ "u8_lut_sel", "none" }) |bad_sfmt| {
            const cfg_json = try std.fmt.allocPrint(
                a,
                "{{\"quantization_config\": {{\"quant_method\": \"fp8\", \"weight_block_size\": [32, 32], \"scale_fmt\": \"{s}\"}}}}",
                .{bad_sfmt},
            );
            defer a.free(cfg_json);
            var cfg = try qf.config_json.Config.parse(a, cfg_json);
            defer cfg.deinit();
            var res = try qf.detectSafetensorsSingle(a, &h_u8, &cfg, null);
            defer res.deinit();
            try std.testing.expect(!res.isOk());
            try std.testing.expect(hasDiag(res.diagnostics, "proj.weight", "scale_fmt"));
        }
    }
}

test "quickformats.detect: zero-K and zero block/group dimensions fail closed via public detect" {
    const a = std.testing.allocator;

    // 1. FP8 2D block scale with bm=0 (weight_block_size [0, 32]) is refused cleanly without panic.
    {
        const st =
            \\{
            \\  "proj.weight":           {"dtype": "F8_E4M3", "shape": [64, 128], "data_offsets": [0, 8192]},
            \\  "proj.weight_scale_inv": {"dtype": "F32",     "shape": [2, 4],    "data_offsets": [8192, 8224]}
            \\}
        ;
        var hdr = try qf.parseHeaderJson(a, st, 8224);
        defer hdr.deinit();
        var cfg = try qf.config_json.Config.parse(
            a,
            "{\"quantization_config\": {\"quant_method\": \"fp8\", \"weight_block_size\": [0, 32]}}",
        );
        defer cfg.deinit();
        var res = try qf.detectSafetensorsSingle(a, &hdr, &cfg, null);
        defer res.deinit();
        try std.testing.expect(!res.isOk());
    }

    // 2. Zero inner dimension (k=0) with group scale fails closed without division error or panic.
    {
        const st =
            \\{
            \\  "proj.weight":           {"dtype": "F8_E4M3", "shape": [64, 0], "data_offsets": [0, 0]},
            \\  "proj.weight_scale_inv": {"dtype": "F32",     "shape": [2, 1],  "data_offsets": [0, 8]}
            \\}
        ;
        var hdr = try qf.parseHeaderJson(a, st, 8);
        defer hdr.deinit();
        var cfg = try qf.config_json.Config.parse(
            a,
            "{\"quantization_config\": {\"quant_method\": \"fp8\", \"weight_block_size\": [32, 32]}}",
        );
        defer cfg.deinit();
        var res = try qf.detectSafetensorsSingle(a, &hdr, &cfg, null);
        defer res.deinit();
        try std.testing.expect(!res.isOk());
    }

    // 3. AWQ/GPTQ group_size=0 is refused cleanly without division by zero.
    {
        const st =
            \\{
            \\  "proj.qweight": {"dtype": "I32", "shape": [64, 16], "data_offsets": [0, 4096]},
            \\  "proj.scales":  {"dtype": "F16", "shape": [2, 128], "data_offsets": [4096, 4608]},
            \\  "proj.qzeros":  {"dtype": "I32", "shape": [2, 16],  "data_offsets": [4608, 4736]}
            \\}
        ;
        var hdr = try qf.parseHeaderJson(a, st, 4736);
        defer hdr.deinit();
        var cfg = try qf.config_json.Config.parse(
            a,
            "{\"quantization_config\": {\"quant_method\": \"awq\", \"bits\": 4, \"group_size\": 0}}",
        );
        defer cfg.deinit();
        var res = try qf.detectSafetensorsSingle(a, &hdr, &cfg, null);
        defer res.deinit();
        try std.testing.expect(!res.isOk());
    }
}

// ── qflm: red-first repros for the layout-mismatch class (issue #710). Each asserts
// refusal AND the exact diagnostic field name. ──

fn qflmExpectRefused(
    st_json: []const u8,
    data_len: u64,
    ov_json: []const u8,
    tensor: []const u8,
    expected_field: []const u8,
) !void {
    const a = std.testing.allocator;
    var hdr = try qf.parseHeaderJson(a, st_json, data_len);
    defer hdr.deinit();
    var ov = try qf.manifest.parseOverrides(a, ov_json);
    defer ov.deinit();
    var res = try qf.detectSafetensorsSingle(a, &hdr, null, &ov);
    defer res.deinit();
    if (res.isOk()) {
        const wd = res.findWeight(tensor).?;
        std.debug.print("ACCEPTED {s}: transform={s} pack_order={s} orientation={s} scale_dtype={s} canDecodeCpu={}\n", .{
            tensor,                            @tagName(wd.encoding.transform),   @tagName(wd.encoding.pack_order),
            @tagName(wd.encoding.orientation), @tagName(wd.encoding.scale_dtype), wd.encoding.canDecodeCpu(),
        });
    }
    try std.testing.expect(!res.isOk());
    try std.testing.expect(hasDiag(res.diagnostics, tensor, expected_field));
}

const QFLM_HINT8 = \\{"w.weight": {"dtype": "U8", "shape": [2, 260], "data_offsets": [0, 520]}}
;
const QFLM_MXFP4_IL = \\{"w.weight": {"dtype": "U8", "shape": [2, 34], "data_offsets": [0, 68]}}
;
const QFLM_MXFP4_SPLIT = \\{"w.weight": {"dtype": "U8", "shape": [4, 32], "data_offsets": [0, 128]}, "w.scales": {"dtype": "U8", "shape": [4, 2], "data_offsets": [128, 136]}}
;
const QFLM_FP8_SPLIT = \\{"w.weight": {"dtype": "F8_E4M3", "shape": [4, 64], "data_offsets": [0, 256]}, "w.scales": {"dtype": "F32", "shape": [4, 1], "data_offsets": [256, 272]}}
;
const QFLM_I8 = \\{"w.weight": {"dtype": "I8", "shape": [4, 64], "data_offsets": [0, 256]}, "w.scales": {"dtype": "F32", "shape": [4, 2], "data_offsets": [256, 288]}}
;
const QFLM_I8_U8S = \\{"w.weight": {"dtype": "I8", "shape": [4, 64], "data_offsets": [0, 256]}, "w.scales": {"dtype": "U8", "shape": [4, 2], "data_offsets": [256, 264]}}
;
const QFLM_BF16 = \\{"w.weight": {"dtype": "BF16", "shape": [4, 8], "data_offsets": [0, 64]}}
;

test "qflm F01 interleaved hint8_h256 transform=none (codec fwht_256)" {
    try qflmExpectRefused(QFLM_HINT8, 520,
        \\{"w.weight": {"format": "hint8_h256", "storage": "interleaved_blocks", "scale_dtype": "f32", "zero_point": "symmetric", "transform": "none", "pack_order": "default"}}
    , "w.weight", "transform");
}
test "qflm F02 interleaved mxfp4 transform=fwht_256 (codec none)" {
    try qflmExpectRefused(QFLM_MXFP4_IL, 68,
        \\{"w.weight": {"format": "mxfp4", "storage": "interleaved_blocks", "scale_dtype": "e8m0", "zero_point": "none", "transform": "fwht_256", "pack_order": "default"}}
    , "w.weight", "transform");
}
test "qflm F03 interleaved mxfp4 pack_order=gemv (codec default)" {
    try qflmExpectRefused(QFLM_MXFP4_IL, 68,
        \\{"w.weight": {"format": "mxfp4", "storage": "interleaved_blocks", "scale_dtype": "e8m0", "zero_point": "none", "transform": "none", "pack_order": "gemv"}}
    , "w.weight", "pack_order");
}
test "qflm F04 interleaved mxfp4 orientation=col_major_nn (codec rows)" {
    try qflmExpectRefused(QFLM_MXFP4_IL, 68,
        \\{"w.weight": {"format": "mxfp4", "storage": "interleaved_blocks", "orientation": "col_major_nn", "scale_dtype": "e8m0", "zero_point": "none", "transform": "none", "pack_order": "default"}}
    , "w.weight", "orientation");
}
test "qflm F05 interleaved mxfp4 rate_x8=99 (codec 34) refused" {
    try qflmExpectRefused(QFLM_MXFP4_IL, 68,
        \\{"w.weight": {"format": "mxfp4", "storage": "interleaved_blocks", "rate_x8": 99, "scale_dtype": "e8m0", "zero_point": "none", "transform": "none", "pack_order": "default"}}
    , "w.weight", "rate_x8");
}
test "qflm F06 split mxfp4 transform=fwht_256 (codec none)" {
    try qflmExpectRefused(QFLM_MXFP4_SPLIT, 136,
        \\{"w.weight": {"format": "mxfp4", "storage": "split_tensors", "group_size": 32, "scale_dtype": "e8m0", "zero_point": "none", "transform": "fwht_256", "pack_order": "default"}}
    , "w.weight", "transform");
}
test "qflm F07 split fp8_e4m3 transform=g_idx_perm (codec none)" {
    try qflmExpectRefused(QFLM_FP8_SPLIT, 272,
        \\{"w.weight": {"format": "fp8_e4m3", "storage": "split_tensors", "group_size": 64, "scale_dtype": "f32", "zero_point": "none", "transform": "g_idx_perm", "pack_order": "default"}}
    , "w.weight", "transform");
}
test "qflm F08 split mxfp4 pack_order=interleaved8 (codec default)" {
    try qflmExpectRefused(QFLM_MXFP4_SPLIT, 136,
        \\{"w.weight": {"format": "mxfp4", "storage": "split_tensors", "group_size": 32, "scale_dtype": "e8m0", "zero_point": "none", "transform": "none", "pack_order": "interleaved8"}}
    , "w.weight", "pack_order");
}
test "qflm F09 split mxfp4 orientation=col_major_nn" {
    try qflmExpectRefused(QFLM_MXFP4_SPLIT, 136,
        \\{"w.weight": {"format": "mxfp4", "storage": "split_tensors", "orientation": "col_major_nn", "group_size": 32, "scale_dtype": "e8m0", "zero_point": "none", "transform": "none", "pack_order": "default"}}
    , "w.weight", "orientation");
}
test "qflm F10 int8_sym transform=fwht_256 (int8_sym is unrotated)" {
    try qflmExpectRefused(QFLM_I8, 288,
        \\{"w.weight": {"format": "int8_sym", "storage": "split_tensors", "group_size": 32, "scale_dtype": "f32", "zero_point": "symmetric", "transform": "fwht_256", "pack_order": "default"}}
    , "w.weight", "transform");
}
test "qflm F11 int8_sym pack_order=gemm" {
    try qflmExpectRefused(QFLM_I8, 288,
        \\{"w.weight": {"format": "int8_sym", "storage": "split_tensors", "group_size": 32, "scale_dtype": "f32", "zero_point": "symmetric", "transform": "none", "pack_order": "gemm"}}
    , "w.weight", "pack_order");
}
test "qflm F12 int8_sym orientation=col_major_nn" {
    try qflmExpectRefused(QFLM_I8, 288,
        \\{"w.weight": {"format": "int8_sym", "storage": "split_tensors", "orientation": "col_major_nn", "group_size": 32, "scale_dtype": "f32", "zero_point": "symmetric", "transform": "none", "pack_order": "default"}}
    , "w.weight", "orientation");
}
test "qflm F13 int8_sym scale_dtype=u8_lut_sel (not a float scale)" {
    try qflmExpectRefused(QFLM_I8_U8S, 264,
        \\{"w.weight": {"format": "int8_sym", "storage": "split_tensors", "group_size": 32, "scale_dtype": "u8_lut_sel", "zero_point": "symmetric", "transform": "none", "pack_order": "default"}}
    , "w.weight", "scale_dtype");
}
test "qflm F14 dense bf16 orientation=col_major_nn" {
    try qflmExpectRefused(QFLM_BF16, 64,
        \\{"w.weight": {"format": "bf16", "storage": "raw_dense", "orientation": "col_major_nn"}}
    , "w.weight", "orientation");
}
test "qflm F15 split mxfp4 rate_x8=99 (codec 34) refused" {
    try qflmExpectRefused(QFLM_MXFP4_SPLIT, 136,
        \\{"w.weight": {"format": "mxfp4", "storage": "split_tensors", "rate_x8": 99, "group_size": 32, "scale_dtype": "e8m0", "zero_point": "none", "transform": "none", "pack_order": "default"}}
    , "w.weight", "rate_x8");
}
test "qflm F16 split mlx_q4_g64 transform=fwht_256 (codec none)" {
    try qflmExpectRefused(
        \\{"w.weight": {"dtype": "U32", "shape": [4, 8], "data_offsets": [0, 128]}, "w.scales": {"dtype": "BF16", "shape": [4, 1], "data_offsets": [128, 136]}, "w.biases": {"dtype": "BF16", "shape": [4, 1], "data_offsets": [136, 144]}}
    , 144,
        \\{"w.weight": {"format": "mlx_q4_g64", "storage": "split_tensors", "group_size": 64, "scale_dtype": "bf16", "zero_point": "affine", "transform": "fwht_256", "pack_order": "default", "scales": "w.scales", "biases_or_zeros": "w.biases"}}
    , "w.weight", "transform");
}

// ── qflm witnesses (D9/D10) ──

fn qflmExpectAccepted(st_json: []const u8, data_len: u64, ov_json: []const u8) !void {
    const a = std.testing.allocator;
    var hdr = try qf.parseHeaderJson(a, st_json, data_len);
    defer hdr.deinit();
    var ov = try qf.manifest.parseOverrides(a, ov_json);
    defer ov.deinit();
    var res = try qf.detectSafetensorsSingle(a, &hdr, null, &ov);
    defer res.deinit();
    try std.testing.expect(res.isOk());
}

test "qflm W01 interleaved explicit group_size 0 refused under D10" {
    try qflmExpectRefused(QFLM_MXFP4_IL, 68,
        \\{"w.weight": {"format": "mxfp4", "storage": "interleaved_blocks", "group_size": 0, "scale_dtype": "e8m0", "zero_point": "none", "transform": "none", "pack_order": "default"}}
    , "w.weight", "group_size");
}
test "qflm W02 int8_sym with no group_size loads as per-row" {
    const a = std.testing.allocator;
    const st =
        \\{"w.weight": {"dtype": "I8", "shape": [4, 64], "data_offsets": [0, 256]}, "w.scales": {"dtype": "F32", "shape": [4, 1], "data_offsets": [256, 272]}}
    ;
    var hdr = try qf.parseHeaderJson(a, st, 272);
    defer hdr.deinit();
    var ov = try qf.manifest.parseOverrides(a,
        \\{"w.weight": {"format": "int8_sym", "storage": "split_tensors", "scale_dtype": "f32", "zero_point": "symmetric", "transform": "none", "pack_order": "default"}}
    );
    defer ov.deinit();
    var res = try qf.detectSafetensorsSingle(a, &hdr, null, &ov);
    defer res.deinit();
    try std.testing.expect(res.isOk());
    const wd = res.findWeight("w.weight").?;
    try std.testing.expectEqual(@as(u32, 0), wd.encoding.group_size);
    try std.testing.expectEqual(qf.ScaleLayout.per_row, wd.encoding.scale_layout);
}
test "qflm W03 top-level format ignored as non-layout metadata under D9" {
    try qflmExpectAccepted(QFLM_MXFP4_IL, 68,
        \\{"version": 1, "format": "hint8_h256", "pack_name": "x", "tensors": {"w.weight": {"format": "mxfp4", "storage": "interleaved_blocks", "scale_dtype": "e8m0", "zero_point": "none", "transform": "none", "pack_order": "default"}}}
    );
}
test "qflm W04 per-tensor version and source_version ignored as non-layout metadata under D9" {
    try qflmExpectAccepted(QFLM_MXFP4_IL, 68,
        \\{"w.weight": {"format": "mxfp4", "storage": "interleaved_blocks", "version": 999, "source_version": 7, "scale_dtype": "e8m0", "zero_point": "none", "transform": "none", "pack_order": "default"}}
    );
}
test "qflm W05 int8_sym group_size 48 and 32 both match a K=64 two-column scale (divCeil)" {
    const st =
        \\{"w.weight": {"dtype": "I8", "shape": [4, 64], "data_offsets": [0, 256]}, "w.scales": {"dtype": "F32", "shape": [4, 2], "data_offsets": [256, 288]}}
    ;
    try qflmExpectAccepted(st, 288,
        \\{"w.weight": {"format": "int8_sym", "storage": "split_tensors", "group_size": 48, "scale_dtype": "f32", "zero_point": "symmetric", "transform": "none", "pack_order": "default"}}
    );
    try qflmExpectAccepted(st, 288,
        \\{"w.weight": {"format": "int8_sym", "storage": "split_tensors", "group_size": 32, "scale_dtype": "f32", "zero_point": "symmetric", "transform": "none", "pack_order": "default"}}
    );
}

// ── Comptime CPU pair coverage + A5 interleaved fp16/bf16 parity ──

test "quickformats.layout: comptime CPU pair rules and canDecodeCpu parity" {
    comptime {
        @setEvalBranchQuota(20_000);
        const dense_tags = [_]qf.DTypeTag{ .float32, .float16, .bfloat16 };
        for (dense_tags) |tag| {
            const fmt: qf.FormatSpec = .{ .dense = tag };
            const r = qf.layout.rule(fmt, .raw_dense) orelse @compileError("dense CPU pair missing rule");
            const enc = switch (qf.layout.admit(r, .{}, .{})) {
                .ok => |e| e,
                .mismatch => @compileError("dense owner rule rejected empty declaration"),
            };
            if (!enc.canDecodeCpu()) @compileError("dense owner encoding must satisfy canDecodeCpu");
        }
        for (qf.QuantFormat.ALL) |qfmt| {
            const fmt: qf.FormatSpec = .{ .quant = qfmt };
            const r = qf.layout.rule(fmt, .interleaved_blocks) orelse @compileError("interleaved CPU pair missing rule");
            const enc = switch (qf.layout.admit(r, .{}, .{})) {
                .ok => |e| e,
                .mismatch => @compileError("interleaved owner rule rejected empty declaration"),
            };
            if (!enc.canDecodeCpu()) @compileError("interleaved owner encoding must satisfy canDecodeCpu");
        }
    }

    // A5: interleaved fp32/fp16/bf16 have owner rules with canDecodeCpu == true; mutating any fixed field fails.
    for ([_]qf.QuantFormat{ .fp32, .fp16, .bf16 }) |qfmt| {
        const r = qf.layout.rule(.{ .quant = qfmt }, .interleaved_blocks).?;
        var enc = switch (qf.layout.admit(r, .{}, .{})) {
            .ok => |e| e,
            .mismatch => return error.TestUnexpectedResult,
        };
        try std.testing.expectEqual(qf.ScaleLayout.none, enc.scale_layout);
        try std.testing.expect(enc.canDecodeCpu());
        enc.scale_layout = .inline_block;
        try std.testing.expect(!enc.canDecodeCpu());
    }
}

// ── Manifest JSON property test walking manifest.TENSOR_KEYS + block_size translation test (A6, D7) ──

const PropCase = struct {
    fmt: qf.FormatSpec,
    fmt_name: []const u8,
    storage: qf.manifest.StorageLayout,
    st_json: []const u8,
    data_len: u64,
    // Base valid manifest fields for this case.
    base_group_size: ?u32,
    base_block_size: ?u32,
    base_scale_dtype: ?qf.manifest.ScaleDType,
    base_zero_point: ?qf.manifest.ZeroPointKind,
    base_transform: ?qf.manifest.TransformKind,
    base_pack_order: ?qf.manifest.PackOrder,
    scales_name: ?[]const u8 = null,
    biases_name: ?[]const u8 = null,
    // Artifact-rejected values for `declared_confirmed` fields.
    bad_group_size: u32 = 999,
    bad_block_size: u32 = 999,
};

fn buildManifestJson(
    a: std.mem.Allocator,
    c: PropCase,
    override_key: ?[]const u8,
    override_val_json: ?[]const u8,
) ![]u8 {
    var buf: std.ArrayListUnmanaged(u8) = .empty;
    errdefer buf.deinit(a);

    try buf.appendSlice(a, "{\"w.weight\": {\"format\": \"");
    try buf.appendSlice(a, c.fmt_name);
    try buf.appendSlice(a, "\", \"storage\": \"");
    try buf.appendSlice(a, @tagName(c.storage));
    try buf.appendSlice(a, "\"");

    const emitOptStr = struct {
        fn call(alloc: std.mem.Allocator, out: *std.ArrayListUnmanaged(u8), key: []const u8, val: ?[]const u8, ov_k: ?[]const u8) !void {
            if (ov_k) |k| if (std.mem.eql(u8, k, key)) return;
            if (val) |v| {
                try out.appendSlice(alloc, ", \"");
                try out.appendSlice(alloc, key);
                try out.appendSlice(alloc, "\": \"");
                try out.appendSlice(alloc, v);
                try out.appendSlice(alloc, "\"");
            }
        }
    }.call;

    const emitOptU32 = struct {
        fn call(alloc: std.mem.Allocator, out: *std.ArrayListUnmanaged(u8), key: []const u8, val: ?u32, ov_k: ?[]const u8) !void {
            if (ov_k) |k| if (std.mem.eql(u8, k, key)) return;
            if (val) |v| {
                const s = try std.fmt.allocPrint(alloc, ", \"{s}\": {d}", .{ key, v });
                defer alloc.free(s);
                try out.appendSlice(alloc, s);
            }
        }
    }.call;

    try emitOptU32(a, &buf, "group_size", c.base_group_size, override_key);
    try emitOptU32(a, &buf, "block_size", c.base_block_size, override_key);
    try emitOptStr(a, &buf, "scale_dtype", if (c.base_scale_dtype) |v| @tagName(v) else null, override_key);
    try emitOptStr(a, &buf, "zero_point", if (c.base_zero_point) |v| @tagName(v) else null, override_key);
    try emitOptStr(a, &buf, "transform", if (c.base_transform) |v| @tagName(v) else null, override_key);
    try emitOptStr(a, &buf, "pack_order", if (c.base_pack_order) |v| @tagName(v) else null, override_key);
    try emitOptStr(a, &buf, "scales", c.scales_name, override_key);
    try emitOptStr(a, &buf, "biases_or_zeros", c.biases_name, override_key);

    if (override_key) |k| {
        try buf.appendSlice(a, ", \"");
        try buf.appendSlice(a, k);
        try buf.appendSlice(a, "\": ");
        try buf.appendSlice(a, override_val_json.?);
    }

    try buf.appendSlice(a, "}}");
    return buf.toOwnedSlice(a);
}

fn checkPropCase(a: std.mem.Allocator, c: PropCase) !void {
    const r = qf.layout.rule(c.fmt, c.storage) orelse return error.MissingLayoutRule;

    // 1. Baseline JSON must load cleanly.
    {
        const base_json = try buildManifestJson(a, c, null, null);
        defer a.free(base_json);
        try qflmExpectAccepted(c.st_json, c.data_len, base_json);
    }

    // 2. Walk manifest.TENSOR_KEYS and mutate every layout / refused key through manifest JSON.
    for (qf.manifest.TENSOR_KEYS) |entry| {
        switch (entry.class) {
            .identity, .rule_key, .companion, .policy, .ignored_metadata => continue,
            .refused_nonzero => {
                // D5(b): rate_x8 == 0 accepted, non-zero refused with "rate_x8".
                const ok_json = try buildManifestJson(a, c, entry.key, "0");
                defer a.free(ok_json);
                try qflmExpectAccepted(c.st_json, c.data_len, ok_json);

                const bad_json = try buildManifestJson(a, c, entry.key, "35");
                defer a.free(bad_json);
                try qflmExpectRefused(c.st_json, c.data_len, bad_json, "w.weight", entry.key);
            },
            .declared => |target| {
                if (std.mem.eql(u8, target, "orientation")) {
                    const want = r.orientation.fixed;
                    for (std.meta.tags(qf.manifest.Orientation)) |v| {
                        if (v == want) continue;
                        const val_json = try std.fmt.allocPrint(a, "\"{s}\"", .{@tagName(v)});
                        defer a.free(val_json);
                        const bad_json = try buildManifestJson(a, c, entry.key, val_json);
                        defer a.free(bad_json);
                        try qflmExpectRefused(c.st_json, c.data_len, bad_json, "w.weight", entry.key);
                    }
                } else if (std.mem.eql(u8, target, "pack_order")) {
                    const want = r.pack_order.fixed;
                    for (std.meta.tags(qf.manifest.PackOrder)) |v| {
                        if (v == want) continue;
                        const val_json = try std.fmt.allocPrint(a, "\"{s}\"", .{@tagName(v)});
                        defer a.free(val_json);
                        const bad_json = try buildManifestJson(a, c, entry.key, val_json);
                        defer a.free(bad_json);
                        try qflmExpectRefused(c.st_json, c.data_len, bad_json, "w.weight", entry.key);
                    }
                } else if (std.mem.eql(u8, target, "transform")) {
                    const want = r.transform.fixed;
                    for (std.meta.tags(qf.manifest.TransformKind)) |v| {
                        if (v == want) continue;
                        const val_json = try std.fmt.allocPrint(a, "\"{s}\"", .{@tagName(v)});
                        defer a.free(val_json);
                        const bad_json = try buildManifestJson(a, c, entry.key, val_json);
                        defer a.free(bad_json);
                        try qflmExpectRefused(c.st_json, c.data_len, bad_json, "w.weight", entry.key);
                    }
                } else if (std.mem.eql(u8, target, "zero_point")) {
                    const want = r.zero_point.fixed;
                    for (std.meta.tags(qf.manifest.ZeroPointKind)) |v| {
                        if (v == want) continue;
                        const val_json = try std.fmt.allocPrint(a, "\"{s}\"", .{@tagName(v)});
                        defer a.free(val_json);
                        const bad_json = try buildManifestJson(a, c, entry.key, val_json);
                        defer a.free(bad_json);
                        try qflmExpectRefused(c.st_json, c.data_len, bad_json, "w.weight", entry.key);
                    }
                } else if (std.mem.eql(u8, target, "scale_dtype")) {
                    const want: qf.manifest.ScaleDType = switch (r.scale_dtype) {
                        .fixed => |v| v,
                        .observed => c.base_scale_dtype.?,
                        else => return error.UnexpectedFieldRule,
                    };
                    for (std.meta.tags(qf.manifest.ScaleDType)) |v| {
                        if (v == want) continue;
                        const val_json = try std.fmt.allocPrint(a, "\"{s}\"", .{@tagName(v)});
                        defer a.free(val_json);
                        const bad_json = try buildManifestJson(a, c, entry.key, val_json);
                        defer a.free(bad_json);
                        try qflmExpectRefused(c.st_json, c.data_len, bad_json, "w.weight", entry.key);
                    }
                } else if (std.mem.eql(u8, target, "group_size")) {
                    switch (r.group_size) {
                        .fixed => |want| {
                            const bad_gs: u32 = if (want == 0) 32 else want + 1;
                            const val_json = try std.fmt.allocPrint(a, "{d}", .{bad_gs});
                            defer a.free(val_json);
                            const bad_json = try buildManifestJson(a, c, entry.key, val_json);
                            defer a.free(bad_json);
                            try qflmExpectRefused(c.st_json, c.data_len, bad_json, "w.weight", entry.key);
                        },
                        .declared_confirmed => {
                            const val_json = try std.fmt.allocPrint(a, "{d}", .{c.bad_group_size});
                            defer a.free(val_json);
                            const bad_json = try buildManifestJson(a, c, entry.key, val_json);
                            defer a.free(bad_json);
                            try qflmExpectRefused(c.st_json, c.data_len, bad_json, "w.weight", "scales.shape");
                        },
                        else => return error.UnexpectedFieldRule,
                    }
                } else if (std.mem.eql(u8, target, "block_m")) {
                    switch (r.block_m) {
                        .fixed => |want| {
                            const bad_bm: u32 = want + 7;
                            const val_json = try std.fmt.allocPrint(a, "{d}", .{bad_bm});
                            defer a.free(val_json);
                            const bad_json = try buildManifestJson(a, c, entry.key, val_json);
                            defer a.free(bad_json);
                            try qflmExpectRefused(c.st_json, c.data_len, bad_json, "w.weight", entry.key);
                        },
                        .declared_confirmed => {
                            const val_json = try std.fmt.allocPrint(a, "{d}", .{c.bad_block_size});
                            defer a.free(val_json);
                            const bad_json = try buildManifestJson(a, c, entry.key, val_json);
                            defer a.free(bad_json);
                            try qflmExpectRefused(c.st_json, c.data_len, bad_json, "w.weight", "scales.shape");
                        },
                        else => return error.UnexpectedFieldRule,
                    }
                } else {
                    return error.UnhandledDeclaredKey;
                }
            },
        }
    }
}

test "quickformats.layout: manifest JSON property test across all reachable rules and TENSOR_KEYS" {
    const a = std.testing.allocator;

    // 1. Dense rules: f32, fp16, bf16.
    try checkPropCase(a, .{
        .fmt = .{ .dense = .float32 },
        .fmt_name = "f32",
        .storage = .raw_dense,
        .st_json = \\{"w.weight": {"dtype": "F32", "shape": [2, 4], "data_offsets": [0, 32]}}
        ,
        .data_len = 32,
        .base_group_size = null,
        .base_block_size = null,
        .base_scale_dtype = null,
        .base_zero_point = null,
        .base_transform = null,
        .base_pack_order = null,
    });
    try checkPropCase(a, .{
        .fmt = .{ .dense = .float16 },
        .fmt_name = "fp16",
        .storage = .raw_dense,
        .st_json = \\{"w.weight": {"dtype": "F16", "shape": [2, 4], "data_offsets": [0, 16]}}
        ,
        .data_len = 16,
        .base_group_size = null,
        .base_block_size = null,
        .base_scale_dtype = null,
        .base_zero_point = null,
        .base_transform = null,
        .base_pack_order = null,
    });
    try checkPropCase(a, .{
        .fmt = .{ .dense = .bfloat16 },
        .fmt_name = "bf16",
        .storage = .raw_dense,
        .st_json = QFLM_BF16,
        .data_len = 64,
        .base_group_size = null,
        .base_block_size = null,
        .base_scale_dtype = null,
        .base_zero_point = null,
        .base_transform = null,
        .base_pack_order = null,
    });

    // 2. int8_sym (split).
    try checkPropCase(a, .{
        .fmt = .int8_sym,
        .fmt_name = "int8_sym",
        .storage = .split_tensors,
        .st_json = QFLM_I8,
        .data_len = 288,
        .base_group_size = 32,
        .base_block_size = null,
        .base_scale_dtype = .f32,
        .base_zero_point = .symmetric,
        .base_transform = .none,
        .base_pack_order = .default,
        .bad_group_size = 16,
    });

    // 3. Interleaved rules for EVERY non-dense-float QuantFormat.
    for (qf.QuantFormat.ALL) |qfmt| {
        const spec = qf.codecs.row_codec.interleavedSpec(qfmt);
        if (spec.is_dense_float) continue;
        const bb = qfmt.blockBytes();
        const total_len: u64 = 2 * @as(u64, @intCast(bb));
        const st_json = try std.fmt.allocPrint(
            a,
            "{{\"w.weight\": {{\"dtype\": \"U8\", \"shape\": [2, {d}], \"data_offsets\": [0, {d}]}}}}",
            .{ bb, total_len },
        );
        defer a.free(st_json);
        try checkPropCase(a, .{
            .fmt = .{ .quant = qfmt },
            .fmt_name = @tagName(qfmt),
            .storage = .interleaved_blocks,
            .st_json = st_json,
            .data_len = total_len,
            .base_group_size = null,
            .base_block_size = null,
            .base_scale_dtype = spec.scale_dtype,
            .base_zero_point = spec.zero_point,
            .base_transform = spec.transform,
            .base_pack_order = .default,
        });
    }

    // 4. Split MXFP rules (mxfp8_e4m3, mxfp6_e3m2, mxfp4).
    for ([_]qf.QuantFormat{ .mxfp8_e4m3, .mxfp6_e3m2, .mxfp4 }) |qfmt| {
        const db = qf.codecs.ocp_mx.mxfpDataBytesPerBlock(qfmt).?;
        const cols: u64 = 2 * @as(u64, @intCast(db));
        const w_bytes: u64 = 4 * cols;
        const total_len: u64 = w_bytes + 8;
        const st_json = try std.fmt.allocPrint(
            a,
            "{{\"w.weight\": {{\"dtype\": \"U8\", \"shape\": [4, {d}], \"data_offsets\": [0, {d}]}}, \"w.scales\": {{\"dtype\": \"U8\", \"shape\": [4, 2], \"data_offsets\": [{d}, {d}]}}}}",
            .{ cols, w_bytes, w_bytes, total_len },
        );
        defer a.free(st_json);
        try checkPropCase(a, .{
            .fmt = .{ .quant = qfmt },
            .fmt_name = @tagName(qfmt),
            .storage = .split_tensors,
            .st_json = st_json,
            .data_len = total_len,
            .base_group_size = 32,
            .base_block_size = null,
            .base_scale_dtype = .e8m0,
            .base_zero_point = .none,
            .base_transform = .none,
            .base_pack_order = .default,
        });
    }

    // 5. Split FP8 rules (fp8_e4m3, fp8_e5m2).
    for ([_]struct { qf: qf.QuantFormat, dtype: []const u8 }{
        .{ .qf = .fp8_e4m3, .dtype = "F8_E4M3" },
        .{ .qf = .fp8_e5m2, .dtype = "F8_E5M2" },
    }) |entry| {
        const st_json = try std.fmt.allocPrint(
            a,
            "{{\"w.weight\": {{\"dtype\": \"{s}\", \"shape\": [64, 128], \"data_offsets\": [0, 8192]}}, \"w.scales\": {{\"dtype\": \"F32\", \"shape\": [2, 4], \"data_offsets\": [8192, 8224]}}}}",
            .{entry.dtype},
        );
        defer a.free(st_json);
        try checkPropCase(a, .{
            .fmt = .{ .quant = entry.qf },
            .fmt_name = @tagName(entry.qf),
            .storage = .split_tensors,
            .st_json = st_json,
            .data_len = 8224,
            .base_group_size = 32,
            .base_block_size = 32,
            .base_scale_dtype = .f32,
            .base_zero_point = .none,
            .base_transform = .none,
            .base_pack_order = .default,
            .bad_group_size = 16,
            .bad_block_size = 16,
        });
    }

    // 6. Split MLX rules (all 6 mlx_* formats).
    for (qf.QuantFormat.ALL) |qfmt| {
        const sp = qf.codecs.mlx_affine.affineSpec(qfmt) orelse continue;
        // Choose n_groups = 4 so logical_k * bits is always divisible by 32 (even for 3-bit and 6-bit).
        const n_groups: u64 = 4;
        const logical_k: u64 = n_groups * @as(u64, sp.group_size);
        const u32_cols: u64 = (logical_k * @as(u64, sp.bits)) / 32;
        const w_bytes: u64 = 4 * u32_cols * 4;
        const s_bytes: u64 = 4 * n_groups * 2;
        const b_end: u64 = w_bytes + s_bytes + s_bytes;
        const st_json = try std.fmt.allocPrint(
            a,
            "{{\"w.weight\": {{\"dtype\": \"U32\", \"shape\": [4, {d}], \"data_offsets\": [0, {d}]}}, \"w.scales\": {{\"dtype\": \"BF16\", \"shape\": [4, {d}], \"data_offsets\": [{d}, {d}]}}, \"w.biases\": {{\"dtype\": \"BF16\", \"shape\": [4, {d}], \"data_offsets\": [{d}, {d}]}}}}",
            .{ u32_cols, w_bytes, n_groups, w_bytes, w_bytes + s_bytes, n_groups, w_bytes + s_bytes, b_end },
        );
        defer a.free(st_json);
        try checkPropCase(a, .{
            .fmt = .{ .quant = qfmt },
            .fmt_name = @tagName(qfmt),
            .storage = .split_tensors,
            .st_json = st_json,
            .data_len = b_end,
            .base_group_size = sp.group_size,
            .base_block_size = null,
            .base_scale_dtype = .bf16,
            .base_zero_point = .affine,
            .base_transform = .none,
            .base_pack_order = .default,
            .scales_name = "w.scales",
            .biases_name = "w.biases",
        });
    }
}

test "quickformats.layout: block_size translates to block_m (D7)" {
    const a = std.testing.allocator;

    // Interleaved: "block_size": <blockSize> (previously accepted and dropped) is refused with field "block_size".
    try qflmExpectRefused(QFLM_MXFP4_IL, 68,
        \\{"w.weight": {"format": "mxfp4", "storage": "interleaved_blocks", "block_size": 32, "scale_dtype": "e8m0", "zero_point": "none", "transform": "none", "pack_order": "default"}}
    , "w.weight", "block_size");

    // FP8 split: "block_size": 128 with matching 2D scale is accepted with block_m == 128 and scale_layout == .block_2d.
    const st_fp8_128 =
        \\{
        \\  "w.weight": {"dtype": "F8_E4M3", "shape": [256, 256], "data_offsets": [0, 65536]},
        \\  "w.scales": {"dtype": "F32",     "shape": [2, 2],     "data_offsets": [65536, 65552]}
        \\}
    ;
    var hdr = try qf.parseHeaderJson(a, st_fp8_128, 65552);
    defer hdr.deinit();
    var ov = try qf.manifest.parseOverrides(a,
        \\{"w.weight": {"format": "fp8_e4m3", "storage": "split_tensors", "block_size": 128, "group_size": 128, "scale_dtype": "f32", "zero_point": "none", "transform": "none", "pack_order": "default"}}
    );
    defer ov.deinit();
    var res = try qf.detectSafetensorsSingle(a, &hdr, null, &ov);
    defer res.deinit();
    try std.testing.expect(res.isOk());
    const wd = res.findWeight("w.weight").?;
    try std.testing.expectEqual(@as(u32, 128), wd.encoding.block_m);
    try std.testing.expectEqual(@as(u32, 128), wd.encoding.group_size);
    try std.testing.expectEqual(qf.ScaleLayout.block_2d, wd.encoding.scale_layout);
}

test "quickformats.layout: admit enforces observed allowed set, declared_confirmed min, and derived non-declarability" {
    // 1. Observed allowed set: int8_sym refuses .e8m0 and .u8_lut_sel even when declared matches observed.
    const r_i8 = qf.layout.rule(.int8_sym, .split_tensors).?;
    try std.testing.expectEqualStrings(
        "scale_dtype",
        qf.layout.admit(r_i8, .{ .scale_dtype = .e8m0 }, .{ .scale_dtype = .e8m0, .scale_shape_class = .per_row_or_group }).mismatch,
    );
    try std.testing.expectEqualStrings(
        "scale_dtype",
        qf.layout.admit(r_i8, .{ .scale_dtype = .u8_lut_sel }, .{ .scale_dtype = .u8_lut_sel, .scale_shape_class = .per_row_or_group }).mismatch,
    );

    // 2. declared_confirmed min: split FP8 requires block_m >= 1.
    const r_fp8 = qf.layout.rule(.{ .quant = .fp8_e4m3 }, .split_tensors).?;
    try std.testing.expectEqualStrings(
        "block_m",
        qf.layout.admit(r_fp8, .{ .block_m = 0 }, .{ .scale_dtype = .f32, .scale_shape_class = .per_row_or_group }).mismatch,
    );

    // 3. derived: scale_layout is not declarable.
    try std.testing.expectEqualStrings(
        "scale_layout",
        qf.layout.admit(r_i8, .{ .scale_layout = .per_row }, .{ .scale_dtype = .f32, .scale_shape_class = .per_row_or_group }).mismatch,
    );
}

test "quickformats.layout: Phase 2 config.json arms emit exact expected Encoding across all strategies" {
    const a = std.testing.allocator;
    const ConfigCase = struct {
        label: []const u8,
        st_json: []const u8,
        data_len: u64,
        cfg_json: []const u8,
        expected: qf.Encoding,
    };

    const cases = [_]ConfigCase{
        // 1. compressed-tensors INT8 channel
        .{
            .label = "ct-int8-channel",
            .st_json =
                \\{"w.weight": {"dtype": "I8", "shape": [4, 64], "data_offsets": [0, 256]}, "w.weight_scale": {"dtype": "F32", "shape": [4, 1], "data_offsets": [256, 272]}}
            ,
            .data_len = 272,
            .cfg_json =
                \\{"quantization_config": {"quant_method": "compressed-tensors", "config_groups": {"g0": {"weights": {"type": "int", "num_bits": 8, "symmetric": true, "strategy": "channel"}}}}}
            ,
            .expected = .{
                .format = .int8_sym,
                .storage = .split_tensors,
                .orientation = .row_major_nt,
                .group_size = 0,
                .block_m = 1,
                .scale_layout = .per_row,
                .scale_dtype = .f32,
                .zero_point = .symmetric,
                .transform = .none,
                .pack_order = .default,
                .precision_sensitive = true,
            },
        },
        // 2. compressed-tensors INT8 group (kills Md: dropping decl.group_size = gs)
        .{
            .label = "ct-int8-group",
            .st_json =
                \\{"w.weight": {"dtype": "I8", "shape": [4, 64], "data_offsets": [0, 256]}, "w.weight_scale": {"dtype": "F32", "shape": [4, 2], "data_offsets": [256, 288]}}
            ,
            .data_len = 288,
            .cfg_json =
                \\{"quantization_config": {"quant_method": "compressed-tensors", "config_groups": {"g0": {"weights": {"type": "int", "num_bits": 8, "symmetric": true, "strategy": "group", "group_size": 32}}}}}
            ,
            .expected = .{
                .format = .int8_sym,
                .storage = .split_tensors,
                .orientation = .row_major_nt,
                .group_size = 32,
                .block_m = 1,
                .scale_layout = .per_group,
                .scale_dtype = .f32,
                .zero_point = .symmetric,
                .transform = .none,
                .pack_order = .default,
                .precision_sensitive = true,
            },
        },
        // 3. compressed-tensors INT8 tensor
        .{
            .label = "ct-int8-tensor",
            .st_json =
                \\{"w.weight": {"dtype": "I8", "shape": [4, 64], "data_offsets": [0, 256]}, "w.weight_scale": {"dtype": "F32", "shape": [1], "data_offsets": [256, 260]}}
            ,
            .data_len = 260,
            .cfg_json =
                \\{"quantization_config": {"quant_method": "compressed-tensors", "config_groups": {"g0": {"weights": {"type": "int", "num_bits": 8, "symmetric": true, "strategy": "tensor"}}}}}
            ,
            .expected = .{
                .format = .int8_sym,
                .storage = .split_tensors,
                .orientation = .row_major_nt,
                .group_size = 0,
                .block_m = 1,
                .scale_layout = .per_tensor,
                .scale_dtype = .f32,
                .zero_point = .symmetric,
                .transform = .none,
                .pack_order = .default,
                .precision_sensitive = true,
            },
        },
        // 4. compressed-tensors FP8 block (kills Mf: setting decl.block_m = 1 instead of bs[0])
        .{
            .label = "ct-fp8-block",
            .st_json =
                \\{"w.weight": {"dtype": "F8_E4M3", "shape": [64, 128], "data_offsets": [0, 8192]}, "w.weight_scale": {"dtype": "F32", "shape": [2, 2], "data_offsets": [8192, 8208]}}
            ,
            .data_len = 8208,
            .cfg_json =
                \\{"quantization_config": {"quant_method": "compressed-tensors", "config_groups": {"g0": {"weights": {"type": "float", "num_bits": 8, "strategy": "block", "block_structure": [32, 64]}}}}}
            ,
            .expected = .{
                .format = .{ .quant = .fp8_e4m3 },
                .storage = .split_tensors,
                .orientation = .row_major_nt,
                .group_size = 64,
                .block_m = 32,
                .scale_layout = .block_2d,
                .scale_dtype = .f32,
                .zero_point = .none,
                .transform = .none,
                .pack_order = .default,
                .precision_sensitive = true,
            },
        },
        // 5. compressed-tensors FP8 channel
        .{
            .label = "ct-fp8-channel",
            .st_json =
                \\{"w.weight": {"dtype": "F8_E4M3", "shape": [4, 64], "data_offsets": [0, 256]}, "w.weight_scale": {"dtype": "BF16", "shape": [4, 1], "data_offsets": [256, 264]}}
            ,
            .data_len = 264,
            .cfg_json =
                \\{"quantization_config": {"quant_method": "compressed-tensors", "config_groups": {"g0": {"weights": {"type": "float", "num_bits": 8, "strategy": "channel"}}}}}
            ,
            .expected = .{
                .format = .{ .quant = .fp8_e4m3 },
                .storage = .split_tensors,
                .orientation = .row_major_nt,
                .group_size = 0,
                .block_m = 1,
                .scale_layout = .per_row,
                .scale_dtype = .bf16,
                .zero_point = .none,
                .transform = .none,
                .pack_order = .default,
                .precision_sensitive = true,
            },
        },
        // 6. compressed-tensors FP8 tensor
        .{
            .label = "ct-fp8-tensor",
            .st_json =
                \\{"w.weight": {"dtype": "F8_E5M2", "shape": [4, 64], "data_offsets": [0, 256]}, "w.weight_scale": {"dtype": "F16", "shape": [1], "data_offsets": [256, 258]}}
            ,
            .data_len = 258,
            .cfg_json =
                \\{"quantization_config": {"quant_method": "compressed-tensors", "config_groups": {"g0": {"weights": {"type": "float", "num_bits": 8, "strategy": "tensor"}}}}}
            ,
            .expected = .{
                .format = .{ .quant = .fp8_e5m2 },
                .storage = .split_tensors,
                .orientation = .row_major_nt,
                .group_size = 0,
                .block_m = 1,
                .scale_layout = .per_tensor,
                .scale_dtype = .f16,
                .zero_point = .none,
                .transform = .none,
                .pack_order = .default,
                .precision_sensitive = true,
            },
        },
        // 7. MLX config.json
        .{
            .label = "mlx-q4-g64",
            .st_json =
                \\{"w.weight": {"dtype": "U32", "shape": [4, 16], "data_offsets": [0, 256]}, "w.scales": {"dtype": "BF16", "shape": [4, 2], "data_offsets": [256, 272]}, "w.biases": {"dtype": "BF16", "shape": [4, 2], "data_offsets": [272, 288]}}
            ,
            .data_len = 288,
            .cfg_json =
                \\{"quantization": {"bits": 4, "group_size": 64}}
            ,
            .expected = .{
                .format = .{ .quant = .mlx_q4_g64 },
                .storage = .split_tensors,
                .orientation = .row_major_nt,
                .group_size = 64,
                .block_m = 1,
                .scale_layout = .per_group,
                .scale_dtype = .bf16,
                .zero_point = .affine,
                .transform = .none,
                .pack_order = .default,
                .precision_sensitive = true,
            },
        },
        // 8. FP8 config.json block_2d
        .{
            .label = "fp8-block-2d",
            .st_json =
                \\{"w.weight": {"dtype": "F8_E4M3", "shape": [64, 128], "data_offsets": [0, 8192]}, "w.weight_scale_inv": {"dtype": "U8", "shape": [2, 2], "data_offsets": [8192, 8196]}}
            ,
            .data_len = 8196,
            .cfg_json =
                \\{"quantization_config": {"quant_method": "fp8", "weight_block_size": [32, 64], "scale_fmt": "ue8m0"}}
            ,
            .expected = .{
                .format = .{ .quant = .fp8_e4m3 },
                .storage = .split_tensors,
                .orientation = .row_major_nt,
                .group_size = 64,
                .block_m = 32,
                .scale_layout = .block_2d,
                .scale_dtype = .e8m0,
                .zero_point = .none,
                .transform = .none,
                .pack_order = .default,
                .precision_sensitive = true,
            },
        },
        // 9. FP8 config.json per_row
        .{
            .label = "fp8-per-row",
            .st_json =
                \\{"w.weight": {"dtype": "F8_E4M3", "shape": [4, 64], "data_offsets": [0, 256]}, "w.weight_scale_inv": {"dtype": "F32", "shape": [4, 1], "data_offsets": [256, 272]}}
            ,
            .data_len = 272,
            .cfg_json =
                \\{"quantization_config": {"quant_method": "fp8"}}
            ,
            .expected = .{
                .format = .{ .quant = .fp8_e4m3 },
                .storage = .split_tensors,
                .orientation = .row_major_nt,
                .group_size = 0,
                .block_m = 1,
                .scale_layout = .per_row,
                .scale_dtype = .f32,
                .zero_point = .none,
                .transform = .none,
                .pack_order = .default,
                .precision_sensitive = true,
            },
        },
        // 10. FP8 config.json per_tensor
        .{
            .label = "fp8-per-tensor",
            .st_json =
                \\{"w.weight": {"dtype": "F8_E4M3", "shape": [4, 64], "data_offsets": [0, 256]}, "w.weight_scale_inv": {"dtype": "F32", "shape": [1], "data_offsets": [256, 260]}}
            ,
            .data_len = 260,
            .cfg_json =
                \\{"quantization_config": {"quant_method": "fp8"}}
            ,
            .expected = .{
                .format = .{ .quant = .fp8_e4m3 },
                .storage = .split_tensors,
                .orientation = .row_major_nt,
                .group_size = 0,
                .block_m = 1,
                .scale_layout = .per_tensor,
                .scale_dtype = .f32,
                .zero_point = .none,
                .transform = .none,
                .pack_order = .default,
                .precision_sensitive = true,
            },
        },
    };

    for (cases) |c| {
        var hdr = try qf.parseHeaderJson(a, c.st_json, c.data_len);
        defer hdr.deinit();
        var cfg = try qf.config_json.Config.parse(a, c.cfg_json);
        defer cfg.deinit();
        var res = try qf.detectSafetensorsSingle(a, &hdr, &cfg, null);
        defer res.deinit();
        try std.testing.expect(res.isOk());
        const wd = res.findWeight("w.weight") orelse return error.MissingWeight;
        try std.testing.expectEqual(c.expected, wd.encoding);
        try std.testing.expect(std.meta.eql(c.expected, wd.encoding));
        _ = c.label;
    }

    // 11. GGUF dense F32 / F16 / BF16 whole-Encoding parity (kills GGUF f32->f16 and dense block_m mutants).
    {
        var gw = qf.GgufWriter.init(a);
        defer gw.deinit();
        var f32_bytes: [4 * 4]u8 = @splat(0);
        var f16_bytes: [4 * 2]u8 = @splat(0);
        var bf16_bytes: [4 * 2]u8 = @splat(0);
        try gw.addTensor(.{ .name = "t.f32", .dims = &.{4}, .ggml_type = .f32, .data = &f32_bytes });
        try gw.addTensor(.{ .name = "t.f16", .dims = &.{4}, .ggml_type = .f16, .data = &f16_bytes });
        try gw.addTensor(.{ .name = "t.bf16", .dims = &.{4}, .ggml_type = .bf16, .data = &bf16_bytes });

        const raw = try gw.toBytes(a);
        defer a.free(raw);
        var gf = try qf.GgufFile.parseBuffer(a, raw);
        defer gf.deinit();
        var res = try qf.detectGguf(a, &gf);
        defer res.deinit();
        try std.testing.expect(res.isOk());

        for ([_]struct { name: []const u8, tag: qf.DTypeTag }{
            .{ .name = "t.f32", .tag = .float32 },
            .{ .name = "t.f16", .tag = .float16 },
            .{ .name = "t.bf16", .tag = .bfloat16 },
        }) |dc| {
            const want: qf.Encoding = .{
                .format = .{ .dense = dc.tag },
                .storage = .raw_dense,
                .orientation = .row_major_nt,
                .group_size = 0,
                .block_m = 1,
                .scale_layout = .none,
                .scale_dtype = .none,
                .zero_point = .none,
                .transform = .none,
                .pack_order = .default,
                .precision_sensitive = true,
            };
            const wd = res.findWeight(dc.name) orelse return error.MissingWeight;
            try std.testing.expectEqual(want, wd.encoding);
            try std.testing.expect(std.meta.eql(want, wd.encoding));
        }
    }

    // 12. Safetensors dense F32 / F16 / BF16 whole-Encoding parity (no config/manifest).
    {
        const st_dense =
            \\{
            \\  "d.f32":  {"dtype": "F32",  "shape": [2, 4], "data_offsets": [0, 32]},
            \\  "d.f16":  {"dtype": "F16",  "shape": [2, 4], "data_offsets": [32, 48]},
            \\  "d.bf16": {"dtype": "BF16", "shape": [2, 4], "data_offsets": [48, 64]}
            \\}
        ;
        var hdr = try qf.parseHeaderJson(a, st_dense, 64);
        defer hdr.deinit();
        var res = try qf.detectSafetensorsSingle(a, &hdr, null, null);
        defer res.deinit();
        try std.testing.expect(res.isOk());

        for ([_]struct { name: []const u8, tag: qf.DTypeTag }{
            .{ .name = "d.f32", .tag = .float32 },
            .{ .name = "d.f16", .tag = .float16 },
            .{ .name = "d.bf16", .tag = .bfloat16 },
        }) |dc| {
            const want: qf.Encoding = .{
                .format = .{ .dense = dc.tag },
                .storage = .raw_dense,
                .orientation = .row_major_nt,
                .group_size = 0,
                .block_m = 1,
                .scale_layout = .none,
                .scale_dtype = .none,
                .zero_point = .none,
                .transform = .none,
                .pack_order = .default,
                .precision_sensitive = true,
            };
            const wd = res.findWeight(dc.name) orelse return error.MissingWeight;
            try std.testing.expectEqual(want, wd.encoding);
            try std.testing.expect(std.meta.eql(want, wd.encoding));
        }
    }

    // 13. Policy field precision_sensitive: explicit false, explicit true, and omitted default (true).
    {
        const policy_cases = [_]struct { ov_json: []const u8, want: bool }{
            .{
                .ov_json =
                    \\{"w.weight": {"format": "bf16", "storage": "raw_dense", "precision_sensitive": false}}
                ,
                .want = false,
            },
            .{
                .ov_json =
                    \\{"w.weight": {"format": "bf16", "storage": "raw_dense", "precision_sensitive": true}}
                ,
                .want = true,
            },
            .{
                .ov_json =
                    \\{"w.weight": {"format": "bf16", "storage": "raw_dense"}}
                ,
                .want = true,
            },
        };
        var hdr = try qf.parseHeaderJson(a, QFLM_BF16, 64);
        defer hdr.deinit();
        for (policy_cases) |pc| {
            var ov = try qf.manifest.parseOverrides(a, pc.ov_json);
            defer ov.deinit();
            var res = try qf.detectSafetensorsSingle(a, &hdr, null, &ov);
            defer res.deinit();
            try std.testing.expect(res.isOk());
            const wd = res.findWeight("w.weight") orelse return error.MissingWeight;
            try std.testing.expectEqual(pc.want, wd.encoding.precision_sensitive);
            try std.testing.expectEqual(@as(u32, 1), wd.encoding.block_m);
        }
    }
}

test "quickformats.q8_1_f32: 40-byte f32 block layout (vs 36-byte GGUF f16 Q8_1), RNE ties, grid parity, and edges" {
    // 1. Exact ABI size, field offsets, and family (distinct from GGUF's 36-byte f16 Q8_1).
    try std.testing.expectEqual(@as(usize, 40), @sizeOf(qf.Q8_1F32Block));
    try std.testing.expectEqual(@as(usize, 0), @offsetOf(qf.Q8_1F32Block, "d"));
    try std.testing.expectEqual(@as(usize, 4), @offsetOf(qf.Q8_1F32Block, "s"));
    try std.testing.expectEqual(@as(usize, 8), @offsetOf(qf.Q8_1F32Block, "qs"));
    try std.testing.expectEqual(@as(usize, 40), qf.QuantFormat.q8_1_f32.blockBytes());
    try std.testing.expectEqual(@as(usize, 32), qf.QuantFormat.q8_1_f32.blockSize());
    try std.testing.expectEqual(qf.QuantFamily.activation, qf.QuantFormat.q8_1_f32.family());
    try std.testing.expectEqualStrings("Activation", qf.QuantFormat.q8_1_f32.family().label());
    try std.testing.expectEqual(@as(usize, 36), qf.GgmlType.q8_1.blockBytes());
    try std.testing.expect(qf.GgmlType.fromQuantFormat(.q8_1_f32) == null);
    try std.testing.expectEqual(qf.QuantFormat.q8_1_f32, qf.QuantFormat.fromString("q8_1_f32").?);
    try std.testing.expect(qf.QuantFormat.fromString("q8_1") == null);
    try std.testing.expect(qf.QuantFormat.fromString("Q8_1") == null);

    // 2. Exact IEEE-754 RNE half-integer tie-to-even rounding (`amax = 127.0 -> inv = 1.0`)
    //    and bit-exact agreement between `codecs.grid` (GPTQ scalar grid) and `quantizeQ8_1F32`.
    {
        var src: [32]f32 = @splat(0.0);
        src[0] = 127.0;
        src[1] = 0.5;
        src[2] = 1.5;
        src[3] = 2.5;
        src[4] = 3.5;
        src[5] = -0.5;
        src[6] = -1.5;
        src[7] = -2.5;
        src[8] = -3.5;
        src[9] = 126.5;
        src[10] = -126.5;

        const blk = qf.quantizeQ8_1F32(&src);
        try std.testing.expectEqual(@as(i8, 127), blk.qs[0]);
        try std.testing.expectEqual(@as(i8, 0), blk.qs[1]); // 0.5 -> 0 (even)
        try std.testing.expectEqual(@as(i8, 2), blk.qs[2]); // 1.5 -> 2 (even)
        try std.testing.expectEqual(@as(i8, 2), blk.qs[3]); // 2.5 -> 2 (even)
        try std.testing.expectEqual(@as(i8, 4), blk.qs[4]); // 3.5 -> 4 (even)
        try std.testing.expectEqual(@as(i8, 0), blk.qs[5]); // -0.5 -> 0 (even)
        try std.testing.expectEqual(@as(i8, -2), blk.qs[6]); // -1.5 -> -2 (even)
        try std.testing.expectEqual(@as(i8, -2), blk.qs[7]); // -2.5 -> -2 (even)
        try std.testing.expectEqual(@as(i8, -4), blk.qs[8]); // -3.5 -> -4 (even)
        try std.testing.expectEqual(@as(i8, 126), blk.qs[9]); // 126.5 -> 126 (even)
        try std.testing.expectEqual(@as(i8, -126), blk.qs[10]); // -126.5 -> -126 (even)
        var sum_q: i32 = 0;
        for (blk.qs) |q| sum_q += q;
        try std.testing.expectEqual(blk.d * @as(f32, @floatFromInt(sum_q)), blk.s);

        // Grid parity probe (fails if grid uses round-half-away instead of RNE `x * inv`).
        var deq: [32]f32 = undefined;
        qf.dequantizeQ8_1F32(blk, &deq);
        var gp: [1]qf.codecs.grid.GroupParam = undefined;
        qf.codecs.grid.computeBlockParams(.q8_1_f32, &src, &gp);
        for (0..32) |i| {
            try std.testing.expectEqual(deq[i], qf.codecs.grid.quantizeScalar(src[i], gp[0]));
        }
    }

    // 3. Quantitative invariants: |deq[i] - x[i]| <= d/2 + eps, max|qs| == 127, s == d * sum(qs).
    {
        var src: [32]f32 = undefined;
        for (0..32) |i| src[i] = (@as(f32, @floatFromInt(i)) - 15.3) * 0.37;
        const blk = qf.quantizeQ8_1F32(&src);
        var deq: [32]f32 = undefined;
        qf.dequantizeQ8_1F32(blk, &deq);
        var gp: [1]qf.codecs.grid.GroupParam = undefined;
        qf.codecs.grid.computeBlockParams(.q8_1_f32, &src, &gp);
        var max_q: i32 = 0;
        var sum_q: i32 = 0;
        for (0..32) |i| {
            const aq: i32 = @intCast(@abs(blk.qs[i]));
            if (aq > max_q) max_q = aq;
            sum_q += blk.qs[i];
            try std.testing.expect(@abs(deq[i] - src[i]) <= blk.d * 0.5 + 1e-6);
            try std.testing.expectEqual(deq[i], qf.codecs.grid.quantizeScalar(src[i], gp[0]));
        }
        try std.testing.expectEqual(@as(i32, 127), max_q);
        try std.testing.expectEqual(blk.d * @as(f32, @floatFromInt(sum_q)), blk.s);

        // Row serialization matches extern struct byte layout exactly.
        var raw: [40]u8 = undefined;
        const written = try qf.quantizeRow(.q8_1_f32, &src, &raw);
        try std.testing.expectEqual(@as(usize, 40), written);
        try std.testing.expectEqualSlices(u8, std.mem.asBytes(&blk), &raw);
    }

    // 4. Edge blocks: all-zero, NaN/Inf sanitization, and #1120 exact FP32 subnormal / amax limits.
    {
        const gc = qf.codecs.gguf_codecs;
        // Pin the single-owner IEEE-754 threshold bit patterns literally so the Linux host gate
        // catches any accidental constant drift without relying solely on the macOS GPU test.
        try std.testing.expectEqual(@as(u32, 0x3C01_0204), gc.Q8_1_F32_INV_127_BITS);
        try std.testing.expectEqual(@as(u32, 0x03FE_0001), gc.Q8_1_F32_MIN_NORMAL_AMAX_BITS);
        try std.testing.expectEqual(@as(u32, 0x7CFF_FFFF), gc.Q8_1_F32_MAX_FINITE_SUM_AMAX_BITS);
        try std.testing.expectEqual(@as(u32, 0x7E80_0000), gc.Q8_1_F32_INV_SCALE_THRESH_BITS);

        const zeros: [32]f32 = @splat(0.0);
        const zb = qf.quantizeQ8_1F32(&zeros);
        try std.testing.expectEqual(@as(f32, 0.0), zb.d);
        try std.testing.expectEqual(@as(f32, 0.0), zb.s);
        for (zb.qs) |q| try std.testing.expectEqual(@as(i8, 0), q);

        // Lower subnormal limit: 1e-37, 4e-37, 0x03FD_FFFF, and exact 1-ULP below
        // Q8_1_F32_MIN_NORMAL_AMAX (0x03FE_0000, which flushes to 0 before rounding on Apple GPU)
        // all underflow cleanly to the canonical zero block { d = 0, s = 0, qs = 0 }.
        const sub_threshold_cases = [_]f32{
            1e-37,
            4e-37,
            @bitCast(gc.Q8_1_F32_MIN_NORMAL_AMAX_BITS - 2),
            @bitCast(gc.Q8_1_F32_MIN_NORMAL_AMAX_BITS - 1),
        };
        for (sub_threshold_cases) |val| {
            var tiny: [32]f32 = @splat(0.0);
            tiny[0] = val;
            tiny[1] = -val;
            const tb = qf.quantizeQ8_1F32(&tiny);
            try std.testing.expectEqual(@as(u32, 0), @as(u32, @bitCast(tb.d)));
            try std.testing.expectEqual(@as(u32, 0), @as(u32, @bitCast(tb.s)));
            for (tb.qs) |q| try std.testing.expectEqual(@as(i8, 0), q);
            var tiny_gp: [1]qf.codecs.grid.GroupParam = undefined;
            qf.codecs.grid.computeBlockParams(.q8_1_f32, &tiny, &tiny_gp);
            var tiny_deq: [32]f32 = undefined;
            qf.dequantizeQ8_1F32(tb, &tiny_deq);
            for (0..32) |i| {
                try std.testing.expectEqual(tiny_deq[i], qf.codecs.grid.quantizeScalar(tiny[i], tiny_gp[0]));
            }
        }

        // Exact lower normal boundary (0x03FE_0001) mixed with FP32 subnormal lanes:
        // d == FLT_MIN (normal before rounding), max lanes == +-127, subnormal lanes flush to 0 (DAZ parity).
        {
            var lo: [32]f32 = @splat(0.0);
            lo[0] = gc.Q8_1_F32_MIN_NORMAL_AMAX;
            lo[1] = -gc.Q8_1_F32_MIN_NORMAL_AMAX;
            lo[2] = @bitCast(@as(u32, 0x007F_FFFF)); // max FP32 subnormal (~1.175e-38)
            lo[3] = -@as(f32, @bitCast(@as(u32, 0x007F_FFFF)));
            lo[4] = @bitCast(@as(u32, 0x0000_0001)); // min FP32 subnormal
            const lb = qf.quantizeQ8_1F32(&lo);
            try std.testing.expectEqual(@as(u32, 0x0080_0000), @as(u32, @bitCast(lb.d)));
            try std.testing.expectEqual(@as(f32, 0.0), lb.s);
            try std.testing.expectEqual(@as(i8, 127), lb.qs[0]);
            try std.testing.expectEqual(@as(i8, -127), lb.qs[1]);
            try std.testing.expectEqual(@as(i8, 0), lb.qs[2]);
            try std.testing.expectEqual(@as(i8, 0), lb.qs[3]);
            try std.testing.expectEqual(@as(i8, 0), lb.qs[4]);
            var lo_gp: [1]qf.codecs.grid.GroupParam = undefined;
            qf.codecs.grid.computeBlockParams(.q8_1_f32, &lo, &lo_gp);
            var lo_deq: [32]f32 = undefined;
            qf.dequantizeQ8_1F32(lb, &lo_deq);
            for (0..32) |i| {
                try std.testing.expectEqual(
                    @as(u32, @bitCast(lo_deq[i])),
                    @as(u32, @bitCast(qf.codecs.grid.quantizeScalar(lo[i], lo_gp[0]))),
                );
            }
        }

        // Upper reciprocal-subnormal boundary: 2^126, 2^126 + 1 ULP, and FLT_MAX all keep
        // exact non-zero qs = +-127 and finite d/s with grid parity.
        const upper_cases = [_]f32{
            gc.Q8_1_F32_INV_SCALE_THRESH,
            @bitCast(gc.Q8_1_F32_INV_SCALE_THRESH_BITS + 1),
            std.math.floatMax(f32),
        };
        for (upper_cases) |hi_val| {
            var hi: [32]f32 = @splat(0.0);
            hi[0] = hi_val;
            hi[1] = -hi_val;
            hi[2] = hi_val * 0.5;
            hi[3] = -1.0;
            const hb = qf.quantizeQ8_1F32(&hi);
            try std.testing.expect(std.math.isFinite(hb.d) and hb.d > 0.0);
            try std.testing.expect(std.math.isFinite(hb.s));
            try std.testing.expectEqual(@as(i8, 127), hb.qs[0]);
            try std.testing.expectEqual(@as(i8, -127), hb.qs[1]);
            try std.testing.expectEqual(@as(i8, 64), hb.qs[2]);
            try std.testing.expectEqual(@as(i8, 0), hb.qs[3]);
            var hi_gp: [1]qf.codecs.grid.GroupParam = undefined;
            qf.codecs.grid.computeBlockParams(.q8_1_f32, &hi, &hi_gp);
            var hi_deq: [32]f32 = undefined;
            qf.dequantizeQ8_1F32(hb, &hi_deq);
            for (0..32) |i| {
                try std.testing.expectEqual(
                    @as(u32, @bitCast(hi_deq[i])),
                    @as(u32, @bitCast(qf.codecs.grid.quantizeScalar(hi[i], hi_gp[0]))),
                );
            }
        }

        // Same-sign huge blocks clamp s to +-FLT_MAX (finite, never +-Inf) while amax <= MAX_FINITE_SUM_AMAX
        // stays exact without clamping.
        {
            const all_neg_max: [32]f32 = @splat(-std.math.floatMax(f32));
            const nb = qf.quantizeQ8_1F32(&all_neg_max);
            try std.testing.expectEqual(-std.math.floatMax(f32), nb.s);
            for (nb.qs) |q| try std.testing.expectEqual(@as(i8, -127), q);

            const all_pos_max: [32]f32 = @splat(std.math.floatMax(f32));
            const pb = qf.quantizeQ8_1F32(&all_pos_max);
            try std.testing.expectEqual(std.math.floatMax(f32), pb.s);
            for (pb.qs) |q| try std.testing.expectEqual(@as(i8, 127), q);

            const max_finite_sum: [32]f32 = @splat(gc.Q8_1_F32_MAX_FINITE_SUM_AMAX);
            const fb = qf.quantizeQ8_1F32(&max_finite_sum);
            try std.testing.expect(std.math.isFinite(fb.s));
            try std.testing.expectEqual(fb.d * 4064.0, fb.s);
            try std.testing.expect(fb.s < std.math.floatMax(f32));
        }

        var bad: [32]f32 = @splat(1.0);
        bad[0] = std.math.nan(f32);
        bad[1] = std.math.inf(f32);
        bad[2] = -std.math.inf(f32);
        const bb = qf.quantizeQ8_1F32(&bad);
        try std.testing.expectEqual(@as(i8, 0), bb.qs[0]);
        try std.testing.expectEqual(@as(i8, 0), bb.qs[1]);
        try std.testing.expectEqual(@as(i8, 0), bb.qs[2]);
        try std.testing.expectEqual(@as(i8, 127), bb.qs[3]);
    }
}

comptime {
    _ = @import("codec_edge_red_tests.zig");
}

test "quickformats.codecs (#401): RNE ties-to-even for FP8 E4M3/E5M2 subnormals, E2M1, and FP6 E3M2" {
    // 1. FP8 E4M3 subnormal exact ties (k + 0.5) / 512 for k = 0..7 (positive and negative).
    const e4m3_ties = [_]struct { val: f32, want: u8 }{
        .{ .val = 0.5 / 512.0, .want = 0x00 },
        .{ .val = 1.5 / 512.0, .want = 0x02 },
        .{ .val = 2.5 / 512.0, .want = 0x02 },
        .{ .val = 3.5 / 512.0, .want = 0x04 },
        .{ .val = 4.5 / 512.0, .want = 0x04 },
        .{ .val = 5.5 / 512.0, .want = 0x06 },
        .{ .val = 6.5 / 512.0, .want = 0x06 },
        .{ .val = 7.5 / 512.0, .want = 0x08 },
    };
    for (e4m3_ties) |c| {
        try std.testing.expectEqual(c.want, qf.encodeFp8E4M3(c.val));
        try std.testing.expectEqual(c.want | 0x80, qf.encodeFp8E4M3(-c.val));
    }

    // 2. FP8 E5M2 subnormal exact ties (k + 0.5) / 65536 for k = 0..3 (positive and negative).
    const e5m2_ties = [_]struct { val: f32, want: u8 }{
        .{ .val = 0.5 / 65536.0, .want = 0x00 },
        .{ .val = 1.5 / 65536.0, .want = 0x02 },
        .{ .val = 2.5 / 65536.0, .want = 0x02 },
        .{ .val = 3.5 / 65536.0, .want = 0x04 },
    };
    for (e5m2_ties) |c| {
        try std.testing.expectEqual(c.want, qf.encodeFp8E5M2(c.val));
        try std.testing.expectEqual(c.want | 0x80, qf.encodeFp8E5M2(-c.val));
    }

    // 3. E2M1 all 7 exact midpoints (matching Metal qs_round4 ties-to-even).
    const e2m1_ties = [_]struct { val: f32, want: u4 }{
        .{ .val = 0.25, .want = 0x0 },
        .{ .val = 0.75, .want = 0x2 },
        .{ .val = 1.25, .want = 0x2 },
        .{ .val = 1.75, .want = 0x4 },
        .{ .val = 2.5, .want = 0x4 },
        .{ .val = 3.5, .want = 0x6 },
        .{ .val = 5.0, .want = 0x6 },
    };
    for (e2m1_ties) |c| {
        try std.testing.expectEqual(c.want, qf.encodeE2M1(c.val));
        try std.testing.expectEqual(c.want | 0x8, qf.encodeE2M1(-c.val));
    }

    // 4. FP6 E3M2 all 31 exact midpoints between consecutive positive codes c and c+1.
    for (0..31) |c_usize| {
        const c: u6 = @intCast(c_usize);
        const lo = qf.decodeFp6E3M2(c);
        const hi = qf.decodeFp6E3M2(c + 1);
        const mid = (lo + hi) * 0.5;
        const want: u6 = if ((c & 1) == 0) c else c + 1;
        try std.testing.expectEqual(want, qf.encodeFp6E3M2(mid));
        try std.testing.expectEqual(want | 0x20, qf.encodeFp6E3M2(-mid));
    }
}

test "quickformats.codecs (#1149): IEEE f32ToF16Bits owner, unified finite-only block-scale owner, and fp32 bitwise identity" {
    const common = qf.codecs.common;
    const pos_qnan: f32 = @bitCast(@as(u32, 0x7FC0_0000));
    const payload_nan: f32 = @bitCast(@as(u32, 0x7FC0_1234));
    const neg_zero: f32 = @bitCast(@as(u32, 0x8000_0000));
    const f16_min_sub: f32 = std.math.ldexp(@as(f32, 1.0), -24);
    const f16_min_norm: f32 = std.math.ldexp(@as(f32, 1.0), -14);
    const f32_sub: f32 = @bitCast(@as(u32, 0x0000_0001));

    // 1. Single IEEE f32->f16 owner and quantizeRow(.fp16) agree bit-for-bit on specials, overflow, subnormals.
    const f16_inputs = [_]f32{
        pos_qnan,
        std.math.inf(f32),
        -std.math.inf(f32),
        1.0e5,
        -1.0e5,
        65504.0,
        -65504.0,
        65520.0,
        65519.0,
        neg_zero,
        0.0,
        f16_min_sub,
        -f16_min_sub,
        f16_min_norm,
        1.5,
        -3.25,
    };
    const f16_want = [_]u16{
        0x7e00, 0x7c00, 0xfc00, 0x7c00, 0xfc00, 0x7bff, 0xfbff, 0x7c00,
        0x7bff, 0x8000, 0x0000, 0x0001, 0x8001, 0x0400, 0x3e00, 0xc280,
    };
    var f16_bytes: [f16_inputs.len * 2]u8 = undefined;
    try std.testing.expectEqual(f16_bytes.len, try qf.quantizeRow(.fp16, &f16_inputs, &f16_bytes));
    for (f16_inputs, f16_want, 0..) |v, want, i| {
        const direct = qf.f32ToF16Bits(v);
        const row_b = std.mem.readInt(u16, f16_bytes[i * 2 ..][0..2], .little);
        try std.testing.expectEqual(direct, row_b);
        if (i == 0) {
            try std.testing.expect((direct & 0x7fff) > 0x7c00);
        } else {
            try std.testing.expectEqual(want, direct);
        }
    }

    // 2. Unified finite-only block-scale owner: !isFinite -> 0x0000, finite |v| > 65504 -> +-0x7bff,
    //    and roundScaleToF16(v) == bitsToF16(f16ScaleToBits(v)) for every input.
    const scale_cases = [_]struct { v: f32, want_bits: u16 }{
        .{ .v = pos_qnan, .want_bits = 0x0000 },
        .{ .v = payload_nan, .want_bits = 0x0000 },
        .{ .v = std.math.inf(f32), .want_bits = 0x0000 },
        .{ .v = -std.math.inf(f32), .want_bits = 0x0000 },
        .{ .v = 1.0e5, .want_bits = 0x7bff },
        .{ .v = -1.0e5, .want_bits = 0xfbff },
        .{ .v = 65520.0, .want_bits = 0x7bff },
        .{ .v = 65504.0, .want_bits = 0x7bff },
        .{ .v = -65504.0, .want_bits = 0xfbff },
        .{ .v = 0.0, .want_bits = 0x0000 },
        .{ .v = neg_zero, .want_bits = 0x8000 },
        .{ .v = f16_min_sub, .want_bits = 0x0001 },
        .{ .v = f16_min_norm, .want_bits = 0x0400 },
        .{ .v = 0.125, .want_bits = 0x3000 },
    };
    for (scale_cases) |tc| {
        const b = common.f16ScaleToBits(tc.v);
        try std.testing.expectEqual(tc.want_bits, b);
        const r = common.roundScaleToF16(tc.v);
        try std.testing.expectEqual(@as(u32, @bitCast(common.bitsToF16(b))), @as(u32, @bitCast(r)));
    }

    // 3. QuantFormat.fp32 bitwise round-trip preserves NaN payload, +-inf, subnormals, -0.0, and large normals.
    const f32_inputs = [_]f32{ pos_qnan, payload_nan, std.math.inf(f32), -std.math.inf(f32), 1.0e30, -1.0e30, f32_sub, neg_zero, 0.0, 3.1415927 };
    var f32_bytes: [f32_inputs.len * 4]u8 = undefined;
    var f32_deq: [f32_inputs.len]f32 = undefined;
    try std.testing.expectEqual(f32_bytes.len, try qf.quantizeRow(.fp32, &f32_inputs, &f32_bytes));
    try qf.dequantizeRow(.fp32, &f32_bytes, &f32_deq);
    for (f32_inputs, f32_deq) |want, got| {
        try std.testing.expectEqual(@as(u32, @bitCast(want)), @as(u32, @bitCast(got)));
    }
}

test "quickformats.gguf_iq4_xs: exact llama.cpp/plasm block_iq4_xs decode, GGUF type 23 detect, and grid parity" {
    // 1. Registry + GgmlType exact geometry (type ID 23, 256 elems, 136 bytes = 4.25 bpw).
    try std.testing.expectEqual(@as(u32, 23), @intFromEnum(qf.GgmlType.iq4_xs));
    try std.testing.expectEqual(qf.QuantFormat.gguf_iq4_xs, qf.GgmlType.iq4_xs.toQuantFormat().?);
    try std.testing.expectEqual(qf.GgmlType.iq4_xs, qf.GgmlType.fromQuantFormat(.gguf_iq4_xs).?);
    try std.testing.expectEqual(@as(usize, 256), qf.QuantFormat.gguf_iq4_xs.blockSize());
    try std.testing.expectEqual(@as(usize, 136), qf.QuantFormat.gguf_iq4_xs.blockBytes());
    try std.testing.expectEqual(qf.QuantFormat.gguf_iq4_xs, qf.QuantFormat.fromString("IQ4_XS").?);
    try std.testing.expectEqual(qf.QuantFormat.gguf_iq4_xs, qf.QuantFormat.fromString("iq4_xs").?);
    try std.testing.expectEqual(qf.QuantFormat.gguf_iq4_xs, qf.QuantFormat.fromString("gguf_iq4_xs").?);

    // 2. Hand-built raw 136-byte block exercising BOTH negative and positive 6-bit offset-binary
    //    sub-block scales `(ls - 32)` across every bit of `scales_l[0..4]` and `scales_h`, plus
    //    every codebook entry `KVALUES_IQ4NL[0..15]` in both low and high nibbles.
    const ls_vals = [8]u8{ 0, 15, 31, 32, 33, 47, 52, 63 }; // ls - 32 = -32, -17, -1, 0, +1, +15, +20, +31
    var raw_blk: [136]u8 = @splat(0);
    // d = 0.25 (f16 bits = 0x3400)
    std.mem.writeInt(u16, raw_blk[0..2], 0x3400, .little);
    var scales_h: u16 = 0;
    var scales_l: [4]u8 = @splat(0);
    for (ls_vals, 0..) |ls, ib| {
        scales_l[ib / 2] |= (ls & 0xF) << @intCast(4 * (ib % 2));
        scales_h |= @as(u16, (ls >> 4) & 3) << @intCast(2 * ib);
    }
    std.mem.writeInt(u16, raw_blk[2..4], scales_h, .little);
    @memcpy(raw_blk[4..8], &scales_l);
    for (0..8) |ib| {
        for (0..16) |j| {
            const lo_idx: u8 = @intCast((j + ib) & 0xF);
            const hi_idx: u8 = @intCast((15 - j + ib) & 0xF);
            raw_blk[8 + ib * 16 + j] = lo_idx | (hi_idx << 4);
        }
    }

    var deq_manual: [256]f32 = undefined;
    try qf.dequantizeRow(.gguf_iq4_xs, &raw_blk, &deq_manual);
    for (0..8) |ib| {
        const dl: f32 = 0.25 * @as(f32, @floatFromInt(@as(i32, ls_vals[ib]) - 32));
        for (0..16) |j| {
            const lo_idx = (j + ib) & 0xF;
            const hi_idx = (15 - j + ib) & 0xF;
            try std.testing.expectEqual(dl * @as(f32, @floatFromInt(qf.KVALUES_IQ4NL[lo_idx])), deq_manual[ib * 32 + j]);
            try std.testing.expectEqual(dl * @as(f32, @floatFromInt(qf.KVALUES_IQ4NL[hi_idx])), deq_manual[ib * 32 + j + 16]);
        }
    }

    // 3. Bit-exact parity between `quantizeRow`/`dequantizeRow` and `grid.computeBlockParams`/`quantizeScalar`.
    var src: [256]f32 = undefined;
    for (0..256) |i| {
        const sub = i / 32;
        if (sub == 3) {
            src[i] = 0.0; // all-zero sub-block edge case
        } else {
            const amp: f32 = @as(f32, @floatFromInt(sub + 1)) * 0.35;
            src[i] = @sin(@as(f32, @floatFromInt(i)) * 0.41) * amp;
        }
    }
    var packed_row: [136]u8 = undefined;
    var deq_row: [256]f32 = undefined;
    try std.testing.expectEqual(@as(usize, 136), try qf.quantizeRow(.gguf_iq4_xs, &src, &packed_row));
    try qf.dequantizeRow(.gguf_iq4_xs, &packed_row, &deq_row);

    var gp: [8]qf.codecs.grid.GroupParam = undefined;
    qf.codecs.grid.computeBlockParams(.gguf_iq4_xs, &src, &gp);
    for (0..256) |i| {
        const got = qf.codecs.grid.quantizeScalar(src[i], gp[i / 32]);
        try std.testing.expectEqual(@as(u32, @bitCast(deq_row[i])), @as(u32, @bitCast(got)));
    }

    // 4. GGUF v3 write -> parse -> detectGguf -> toCpuWeightPlan round-trip.
    const a = std.testing.allocator;
    var gw = qf.GgufWriter.init(a);
    defer gw.deinit();
    var two_rows: [2 * 136]u8 = undefined;
    @memcpy(two_rows[0..136], &raw_blk);
    @memcpy(two_rows[136..272], &packed_row);
    try gw.addTensor(.{ .name = "blk.0.ffn_gate_exps.weight", .dims = &.{ 256, 2 }, .ggml_type = .iq4_xs, .data = &two_rows });
    const raw_gguf = try gw.toBytes(a);
    defer a.free(raw_gguf);

    var gf = try qf.GgufFile.parseBuffer(a, raw_gguf);
    defer gf.deinit();
    var det = try qf.detectGguf(a, &gf);
    defer det.deinit();
    try std.testing.expect(det.isOk());
    const wd = det.findWeight("blk.0.ffn_gate_exps.weight") orelse return error.MissingWeight;
    try std.testing.expectEqualSlices(u64, &.{ 2, 256 }, wd.shapeSlice());
    try std.testing.expect(wd.encoding.format.eql(.{ .quant = .gguf_iq4_xs }));
    try std.testing.expect(wd.storage.data.storage_dtype.eql(.{ .ggml = .iq4_xs }));
    try std.testing.expect(wd.encoding.canDecodeCpu());
    const plan = try wd.toCpuWeightPlan(&.{raw_gguf});
    try std.testing.expectEqual(@as(usize, 2), plan.rows);
    try std.testing.expectEqual(@as(usize, 256), plan.width);
}

test "quickformats (#1816): GgufFile.openMetadata reports headerTensorCount for unknown tensor types" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}", .{&tmp.sub_path});
    defer a.free(root);

    var gw = qf.GgufWriter.init(a);
    defer gw.deinit();
    try gw.addMetadataString("general.name", "demo");
    const payload = [_]u8{ 0x00, 0x00, 0x80, 0x3f };
    try gw.addTensor(.{ .name = "w", .dims = &.{1}, .ggml_type = .f32, .data = &payload });
    const base_bytes = try gw.toBytes(a);
    defer a.free(base_bytes);

    const desc_sig = "\x01\x00\x00\x00\x00\x00\x00\x00w\x01\x00\x00\x00\x01\x00\x00\x00\x00\x00\x00\x00";
    const desc_off = std.mem.indexOf(u8, base_bytes, desc_sig).?;

    // Control (0 = F32) plus unenumerated GGUF tensor types from #1816: 16 (IQ2_XXS), 27 (I64), 28 (F64).
    for ([_]u32{ 0, 16, 27, 28 }) |raw_type| {
        var bytes = try a.dupe(u8, base_bytes);
        defer a.free(bytes);
        std.mem.writeInt(u32, bytes[desc_off + 21 ..][0..4], raw_type, .little);

        const fname = try std.fmt.allocPrint(a, "t{d}.gguf", .{raw_type});
        defer a.free(fname);
        try tmp.dir.writeFile(io, .{ .sub_path = fname, .data = bytes });
        const fpath = try std.fmt.allocPrint(a, "{s}/{s}", .{ root, fname });
        defer a.free(fpath);

        if (raw_type == 0) {
            var full = try qf.GgufFile.open(a, fpath);
            defer full.deinit();
            try std.testing.expectEqual(@as(usize, 1), full.tensorCount());
            try std.testing.expectEqual(@as(u64, 1), full.headerTensorCount());
        } else {
            try std.testing.expectError(error.InvalidTensorType, qf.GgufFile.open(a, fpath));
        }

        var meta = try qf.GgufFile.openMetadata(a, fpath, .{});
        defer meta.deinit();
        try std.testing.expectEqual(@as(usize, 0), meta.tensorCount());
        try std.testing.expectEqual(@as(u64, 1), meta.headerTensorCount());
        try std.testing.expectEqualStrings("demo", meta.getMetadataString("general.name").?);
    }
}

test "quickformats (#1815): GgufWriter.writeToFile atomically replaces and refuses symlink/dir targets" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}", .{&tmp.sub_path});
    defer a.free(root);

    const out_path = try std.fmt.allocPrint(a, "{s}/model.gguf", .{root});
    defer a.free(out_path);
    const link_path = try std.fmt.allocPrint(a, "{s}/link.gguf", .{root});
    defer a.free(link_path);
    const dir_path = try std.fmt.allocPrint(a, "{s}/as_dir.gguf", .{root});
    defer a.free(dir_path);

    var gw1 = qf.GgufWriter.init(a);
    defer gw1.deinit();
    try gw1.addMetadataString("general.name", "v1");
    const p1 = [_]u8{ 0, 0, 0x80, 0x3f };
    try gw1.addTensor(.{ .name = "w", .dims = &.{1}, .ggml_type = .f32, .data = &p1 });
    try gw1.writeToFile(a, io, out_path);

    // Atomic replacement of an existing regular file.
    var gw2 = qf.GgufWriter.init(a);
    defer gw2.deinit();
    try gw2.addMetadataString("general.name", "v2");
    try gw2.addTensor(.{ .name = "w", .dims = &.{1}, .ggml_type = .f32, .data = &p1 });
    try gw2.writeToFile(a, io, out_path);
    {
        var gf = try qf.GgufFile.open(a, out_path);
        defer gf.deinit();
        try std.testing.expectEqualStrings("v2", gf.getMetadataString("general.name").?);
    }

    // Refuses symlink leaf (.source = .output) without touching symlink target.
    const c_sym = struct {
        extern "c" fn symlink(target: [*:0]const u8, path: [*:0]const u8) c_int;
    };
    const link_z = try a.dupeSentinel(u8, link_path, 0);
    defer a.free(link_z);
    try std.testing.expectEqual(@as(c_int, 0), c_sym.symlink("model.gguf", link_z.ptr));
    try std.testing.expectError(error.IsSymlink, gw1.writeToFile(a, io, link_path));
    {
        var gf = try qf.GgufFile.open(a, out_path);
        defer gf.deinit();
        try std.testing.expectEqualStrings("v2", gf.getMetadataString("general.name").?);
    }

    // Refuses directory target.
    try tmp.dir.createDirPath(io, "as_dir.gguf");
    try std.testing.expectError(error.NotRegular, gw1.writeToFile(a, io, dir_path));

    // No stale fsopen temp files remain in the output directory.
    var it = tmp.dir.iterate();
    while (try it.next(io)) |ent| {
        try std.testing.expect(std.mem.indexOf(u8, ent.name, ".fsopen-") == null);
    }
}
