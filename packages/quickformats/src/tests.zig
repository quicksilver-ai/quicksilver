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

    // Per-row symmetric INT8 (`group_size == 0`, 1 scale).
    const row_vals = [_]f32{ 127.0, -63.5, 0.0, 0.5 };
    const row_plan = try qf.WeightPlan.init(.f32_le, 4, std.mem.sliceAsBytes(&row_vals));
    var r_codes: [4]i8 = undefined;
    var r_scales: [1]f32 = undefined;
    try row_plan.int8(0, &r_codes, 0, &r_scales, scratch[0..4]);
    try std.testing.expectEqual(@as(f32, 1.0), r_scales[0]);
    try std.testing.expectEqualSlices(i8, &.{ 127, -64, 0, 0 }, &r_codes);
}

test "quickformats.contract: ExecutionPlan, rotated INT8 guard, zero-copy INT8, and precision-sensitive guard" {
    const base_ref: qf.TensorSliceRef = .{
        .name = "w",
        .byte_offset = 0,
        .byte_len = 64 * 128,
        .storage_dtype = .int8,
        .storage_shape = .{ 64, 128, 0, 0, 0, 0, 0, 0 },
        .storage_ndim = 2,
    };
    const scale_ref: qf.TensorSliceRef = .{
        .name = "w.scales",
        .byte_offset = 64 * 128,
        .byte_len = 64 * 4,
        .storage_dtype = .float32,
        .storage_shape = .{ 64, 0, 0, 0, 0, 0, 0, 0 },
        .storage_ndim = 1,
    };
    const refs: qf.StorageRefs = .{ .data = base_ref, .scales = scale_ref };

    // 1. Exact unrotated symmetric INT8 matches zero-copy passthrough.
    const sym_int8: qf.WeightDescriptor = .{
        .name = "layer.0.proj.weight",
        .encoding = .{
            .format = .int8_sym,
            .storage_layout = .split_companion,
            .orientation = .row_major_nk,
            .group_axis = 1,
            .group_size = 0,
            .scale_contract = .{ .layout = .per_row, .dtype = .f32, .symmetric = true, .axis = 1, .group_size = 0 },
            .transform = .none,
        },
        .logical_shape = .{ 64, 128, 0, 0, 0, 0, 0, 0 },
        .logical_ndim = 2,
        .storage_refs = refs,
        .total_bytes = refs.totalBytes(),
    };
    try std.testing.expect(sym_int8.validate() == null);
    try std.testing.expect(sym_int8.isExactInt8Match(.{ .group_size = 0 }));
    try std.testing.expect(!sym_int8.isExactInt8Match(.{ .group_size = 64 }));
    try std.testing.expectEqual(@as(?u64, 64), sym_int8.outputWidth());
    try std.testing.expectEqual(@as(?u64, 128), sym_int8.inFeatures());

    var metal_caps = qf.CapabilitySet.forBackend(.metal);
    metal_caps.supports_scaled_int8_sym = true;
    const plan_direct = qf.resolveExecutionPlan(sym_int8, .metal, .linear, .{
        .output_policy = .require_int8_sym,
        .int8_policy = .{ .group_size = 0 },
    }, metal_caps);
    try std.testing.expectEqual(qf.ExecutionPlan{ .direct_packed = .scaled_int8_sym }, plan_direct);

    // Without direct INT8 kernel, exact INT8 match still marks zero_copy_passthrough = true.
    const plan_zc = qf.resolveExecutionPlan(sym_int8, .metal, .linear, .{
        .output_policy = .require_int8_sym,
        .int8_policy = .{ .group_size = 0 },
    }, qf.CapabilitySet.forBackend(.metal));
    try std.testing.expect(plan_zc == .decoded_int8 and plan_zc.decoded_int8.zero_copy_passthrough);

    // 2. Rotated HINT8 MUST NEVER route to direct generic scaled_int8_sym!
    const hint8: qf.WeightDescriptor = .{
        .name = "layer.0.hint.weight",
        .encoding = .{
            .format = .hint8_h256,
            .storage_layout = .split_companion,
            .orientation = .row_major_nk,
            .group_axis = 1,
            .group_size = 256,
            .scale_contract = .{ .layout = .per_group, .dtype = .f32, .symmetric = true, .axis = 1, .group_size = 256 },
            .transform = .wht256,
        },
        .logical_shape = .{ 64, 256, 0, 0, 0, 0, 0, 0 },
        .logical_ndim = 2,
        .storage_refs = refs,
        .total_bytes = refs.totalBytes(),
    };
    const plan_hint = qf.resolveExecutionPlan(hint8, .metal, .linear, .{ .output_policy = .prefer_direct_packed }, metal_caps);
    try std.testing.expect(plan_hint == .decoded_bf16);

    // 3. Precision-sensitive tensor refuses silent INT8 requantization.
    var router_bf16 = sym_int8;
    router_bf16.name = "model.layers.0.mlp.gate.weight";
    router_bf16.encoding = .{ .format = .bf16, .storage_layout = .dense, .precision_sensitive = true };
    router_bf16.storage_refs = .{ .data = .{
        .name = "model.layers.0.mlp.gate.weight",
        .byte_offset = 0,
        .byte_len = 64 * 128 * 2,
        .storage_dtype = .bfloat16,
        .storage_shape = .{ 64, 128, 0, 0, 0, 0, 0, 0 },
        .storage_ndim = 2,
    } };
    router_bf16.total_bytes = router_bf16.storage_refs.totalBytes();
    const plan_sens = qf.resolveExecutionPlan(router_bf16, .metal, .linear, .{
        .output_policy = .require_int8_sym,
        .int8_policy = .{ .group_size = 64, .allow_precision_sensitive = false },
    }, metal_caps);
    try std.testing.expect(plan_sens == .unsupported);
    try std.testing.expectEqualStrings("encoding.precision_sensitive", plan_sens.unsupported.field);

    // 4. Unsupported math_order fails loudly with diagnostic.
    const plan_rdna = qf.resolveExecutionPlan(router_bf16, .rdna4_hsa, .linear, .{
        .math_order = .mlx,
    }, qf.CapabilitySet.forBackend(.rdna4_hsa));
    try std.testing.expect(plan_rdna == .unsupported);
    try std.testing.expectEqualStrings("math_policy.math_order", plan_rdna.unsupported.field);
}

test "quickformats.detect: GGUF mixed formats, logical [N, K] shape, and unsupported type diagnostic" {
    const a = std.testing.allocator;
    var gw = qf.GgufWriter.init(a);
    defer gw.deinit();

    var norm_bytes: [128]u8 = @splat(0);
    var q4k_bytes: [4 * 144]u8 = @splat(0);
    var q41_bytes: [20]u8 = @splat(0);
    try gw.addTensor(.{ .name = "blk.0.attn_norm.weight", .dims = &.{32}, .ggml_type = .f32, .data = &norm_bytes });
    try gw.addTensor(.{ .name = "blk.0.attn_q.weight", .dims = &.{ 256, 4 }, .ggml_type = .q4_k, .data = &q4k_bytes });
    try gw.addTensor(.{ .name = "blk.0.legacy.weight", .dims = &.{ 32, 1 }, .ggml_type = .q4_1, .data = &q41_bytes });

    const raw = try gw.toBytes(a);
    defer a.free(raw);
    var gf = try qf.GgufFile.parseBuffer(a, raw);
    defer gf.deinit();

    var res = try qf.detectGguf(a, &gf);
    defer res.deinit();
    try std.testing.expectEqual(@as(usize, 2), res.weights.len);
    try std.testing.expectEqual(@as(usize, 1), res.diagnostics.len);
    try std.testing.expectEqualStrings("blk.0.legacy.weight", res.diagnostics[0].tensor_name);
    try std.testing.expectEqualStrings("ggml_type", res.diagnostics[0].field);

    // Check logical [N, K] conversion for blk.0.attn_q.weight (GGUF dims {256, 4} -> logical [4, 256]).
    var found_q = false;
    for (res.weights) |w| {
        if (std.mem.eql(u8, w.name, "blk.0.attn_q.weight")) {
            found_q = true;
            try std.testing.expectEqual(qf.FormatId.gguf_q4_k, w.encoding.format);
            try std.testing.expectEqual([2]u64{ 4, 256 }, w.logicalShape2D().?);
            try std.testing.expect(!w.encoding.precision_sensitive);
        } else if (std.mem.eql(u8, w.name, "blk.0.attn_norm.weight")) {
            try std.testing.expectEqual(qf.FormatId.f32, w.encoding.format);
            try std.testing.expect(w.encoding.precision_sensitive);
        }
    }
    try std.testing.expect(found_q);
}

test "quickformats.detect: sharded Safetensors mixed MLX overrides, cross-shard companions, no-guessing, and manifest anti-contradiction" {
    const a = std.testing.allocator;

    // Shard 0: primary weights (mixed MLX Q4, MLX Q8 override, dense BF16 unquantized override, raw ambiguous U8).
    const hdr0_json =
        \\{
        \\  "model.layers.0.attn.q_proj.weight": {"dtype":"U32","shape":[4,16],"data_offsets":[0,256]},
        \\  "model.layers.0.mlp.down_proj.weight": {"dtype":"U32","shape":[4,32],"data_offsets":[256,768]},
        \\  "model.layers.0.mlp.gate.weight": {"dtype":"BF16","shape":[8,128],"data_offsets":[768,2816]},
        \\  "model.layers.0.input_layernorm.weight": {"dtype":"BF16","shape":[128],"data_offsets":[2816,3072]}
        \\}
    ;
    // Shard 1: cross-shard .scales and .biases companions.
    const hdr1_json =
        \\{
        \\  "model.layers.0.attn.q_proj.scales": {"dtype":"BF16","shape":[4,2],"data_offsets":[0,16]},
        \\  "model.layers.0.attn.q_proj.biases": {"dtype":"BF16","shape":[4,2],"data_offsets":[16,32]},
        \\  "model.layers.0.mlp.down_proj.scales": {"dtype":"BF16","shape":[4,2],"data_offsets":[32,48]},
        \\  "model.layers.0.mlp.down_proj.biases": {"dtype":"BF16","shape":[4,2],"data_offsets":[48,64]}
        \\}
    ;
    var h0 = try qf.parseHeaderJson(a, hdr0_json, 4096);
    defer h0.deinit();
    var h1 = try qf.parseHeaderJson(a, hdr1_json, 4096);
    defer h1.deinit();

    const cfg_json =
        \\{
        \\  "quantization": {
        \\    "bits": 4,
        \\    "group_size": 64,
        \\    "mode": "affine",
        \\    "model.layers.0.mlp.down_proj": {"bits": 8, "group_size": 64},
        \\    "model.layers.0.mlp.gate": false
        \\  }
        \\}
    ;
    var cfg = try qf.config_json.Config.parse(a, cfg_json);
    defer cfg.deinit();

    const shards = [_]qf.ShardView{
        .{ .shard_idx = 0, .header = &h0 },
        .{ .shard_idx = 1, .header = &h1 },
    };
    var res = try qf.detectSafetensors(a, &shards, &cfg, null);
    defer res.deinit();
    try std.testing.expect(res.isOk());
    try std.testing.expectEqual(@as(usize, 4), res.weights.len);

    for (res.weights) |w| {
        if (std.mem.eql(u8, w.name, "model.layers.0.attn.q_proj.weight")) {
            try std.testing.expectEqual(qf.FormatId.mlx_q4_g64, w.encoding.format);
            try std.testing.expectEqual([2]u64{ 4, 128 }, w.logicalShape2D().?);
            try std.testing.expectEqual(@as(u32, 1), w.storage_refs.scales.?.shard_idx);
            try std.testing.expectEqual(@as(u32, 1), w.storage_refs.biases_or_zeros.?.shard_idx);
            try std.testing.expectEqual(@as(u64, 256 + 16 + 16), w.total_bytes);
        } else if (std.mem.eql(u8, w.name, "model.layers.0.mlp.down_proj.weight")) {
            try std.testing.expectEqual(qf.FormatId.mlx_q8_g64, w.encoding.format);
            try std.testing.expectEqual([2]u64{ 4, 128 }, w.logicalShape2D().?);
        } else if (std.mem.eql(u8, w.name, "model.layers.0.mlp.gate.weight")) {
            try std.testing.expectEqual(qf.FormatId.bf16, w.encoding.format);
            try std.testing.expect(w.encoding.precision_sensitive);
        }
    }

    // Strict no-guessing: raw U8 / I8 without config or manifest MUST fail closed.
    const amb_json =
        \\{
        \\  "mystery.weight": {"dtype":"U8","shape":[4,64],"data_offsets":[0,256]},
        \\  "i8_no_meta.weight": {"dtype":"I8","shape":[4,64],"data_offsets":[256,512]},
        \\  "i8_no_meta.scales": {"dtype":"F32","shape":[4],"data_offsets":[512,528]}
        \\}
    ;
    var h_amb = try qf.parseHeaderJson(a, amb_json, 1024);
    defer h_amb.deinit();
    var res_amb = try qf.detectSafetensors(a, &.{.{ .shard_idx = 0, .header = &h_amb }}, null, null);
    defer res_amb.deinit();
    try std.testing.expect(!res_amb.isOk());
    try std.testing.expectEqual(@as(usize, 2), res_amb.diagnostics.len);

    // Valid manifest resolves exact symmetric INT8 (zero-copy eligible) + contradictory manifest fails!
    const ok_manifest_json =
        \\{
        \\  "version": 1,
        \\  "tensors": {
        \\    "i8_no_meta.weight": {"format":"int8_sym","group_size":0,"scales":"i8_no_meta.scales"}
        \\  }
        \\}
    ;
    var om_ok = try qf.manifest.parseOverrides(a, ok_manifest_json);
    defer om_ok.deinit();
    var res_ok = try qf.detectSafetensors(a, &.{.{ .shard_idx = 0, .header = &h_amb }}, null, &om_ok);
    defer res_ok.deinit();
    try std.testing.expectEqual(@as(usize, 1), res_ok.weights.len);
    try std.testing.expect(res_ok.weights[0].isExactInt8Match(.{ .group_size = 0 }));

    // Contradictory manifest: claims bf16 on I8 tensor AND wrong scale count -> must fail with diagnostics.
    const bad_manifest_json =
        \\{
        \\  "version": 1,
        \\  "tensors": {
        \\    "mystery.weight": {"format":"bf16","storage":"raw_dense"},
        \\    "i8_no_meta.weight": {"format":"int8_sym","group_size":32,"scales":"i8_no_meta.scales"}
        \\  }
        \\}
    ;
    var om_bad = try qf.manifest.parseOverrides(a, bad_manifest_json);
    defer om_bad.deinit();
    var res_bad = try qf.detectSafetensors(a, &.{.{ .shard_idx = 0, .header = &h_amb }}, null, &om_bad);
    defer res_bad.deinit();
    try std.testing.expect(!res_bad.isOk());
    try std.testing.expectEqual(@as(usize, 2), res_bad.diagnostics.len);
}

test "quickformats.collections: stacked & per-expert grouping, shared-expert separation, cross-collection mixing, and mismatch diagnostics" {
    const a = std.testing.allocator;

    const makeWeight = struct {
        fn build(name: []const u8, fmt: qf.FormatId, shape: []const u64, group_size: u32) qf.WeightDescriptor {
            var s: [qf.descriptor.MAX_DIMS]u64 = @splat(0);
            var elems: u64 = 1;
            for (shape, 0..) |d, i| {
                s[i] = d;
                elems *= d;
            }
            const ref: qf.TensorSliceRef = .{
                .name = name,
                .byte_offset = 0,
                .byte_len = elems * 2,
                .storage_dtype = .bfloat16,
                .storage_shape = s,
                .storage_ndim = @intCast(shape.len),
            };
            const refs: qf.StorageRefs = .{ .data = ref };
            return .{
                .name = name,
                .encoding = .{
                    .format = fmt,
                    .storage_layout = if (fmt.isDenseFloat()) .dense else .block_interleaved,
                    .group_size = group_size,
                },
                .logical_shape = s,
                .logical_ndim = @intCast(shape.len),
                .storage_refs = refs,
                .total_bytes = refs.totalBytes(),
            };
        }
    }.build;

    // Valid mixed-collection MoE layer:
    // - Stacked 3D experts (layer 12 gate_up_proj, E=4)
    // - Per-expert 2D experts (layer 13 gate_proj in mlx_q4_g64; layer 13 down_proj in mlx_q8_g64)
    // - Shared expert stays in standalone_weights!
    const valid_weights = [_]qf.WeightDescriptor{
        makeWeight("model.layers.12.mlp.experts.gate_up_proj.weight", .bf16, &.{ 4, 64, 128 }, 0),
        makeWeight("model.layers.13.mlp.experts.0.gate_proj.weight", .mlx_q4_g64, &.{ 64, 128 }, 64),
        makeWeight("model.layers.13.mlp.experts.1.gate_proj.weight", .mlx_q4_g64, &.{ 64, 128 }, 64),
        makeWeight("model.layers.13.mlp.experts.0.down_proj.weight", .mlx_q8_g64, &.{ 128, 64 }, 64),
        makeWeight("model.layers.13.mlp.experts.1.down_proj.weight", .mlx_q8_g64, &.{ 128, 64 }, 64),
        makeWeight("model.layers.13.mlp.shared_expert.gate_proj.weight", .bf16, &.{ 64, 128 }, 0),
    };
    var gres = try qf.groupExpertCollections(a, &valid_weights);
    defer gres.deinit();
    try std.testing.expect(gres.isOk());
    try std.testing.expectEqual(@as(usize, 3), gres.collections.len);
    try std.testing.expectEqual(@as(usize, 1), gres.standalone_weights.len);
    try std.testing.expectEqualStrings("model.layers.13.mlp.shared_expert.gate_proj.weight", gres.standalone_weights[0].name);

    // Mismatched format inside one collection MUST fail naming the offending expert tensor!
    const bad_fmt = [_]qf.WeightDescriptor{
        makeWeight("model.layers.13.mlp.experts.0.gate_proj.weight", .mlx_q4_g64, &.{ 64, 128 }, 64),
        makeWeight("model.layers.13.mlp.experts.1.gate_proj.weight", .mlx_q8_g64, &.{ 64, 128 }, 64),
    };
    var b_fmt = try qf.groupExpertCollections(a, &bad_fmt);
    defer b_fmt.deinit();
    try std.testing.expect(!b_fmt.isOk());
    try std.testing.expectEqualStrings("model.layers.13.mlp.experts.1.gate_proj.weight", b_fmt.diagnostics[0].tensor_name);
    try std.testing.expectEqualStrings("encoding.format", b_fmt.diagnostics[0].field);

    // Mismatched shape inside one collection MUST fail naming the offending expert tensor!
    const bad_shape = [_]qf.WeightDescriptor{
        makeWeight("model.layers.13.mlp.experts.0.gate_proj.weight", .mlx_q4_g64, &.{ 64, 128 }, 64),
        makeWeight("model.layers.13.mlp.experts.1.gate_proj.weight", .mlx_q4_g64, &.{ 32, 128 }, 64),
    };
    var b_shape = try qf.groupExpertCollections(a, &bad_shape);
    defer b_shape.deinit();
    try std.testing.expect(!b_shape.isOk());
    try std.testing.expectEqualStrings("model.layers.13.mlp.experts.1.gate_proj.weight", b_shape.diagnostics[0].tensor_name);
    try std.testing.expectEqualStrings("logical_shape", b_shape.diagnostics[0].field);

    // Missing expert index gap (0, 2) MUST fail naming the tensor after the gap!
    const bad_gap = [_]qf.WeightDescriptor{
        makeWeight("model.layers.13.mlp.experts.0.gate_proj.weight", .mlx_q4_g64, &.{ 64, 128 }, 64),
        makeWeight("model.layers.13.mlp.experts.2.gate_proj.weight", .mlx_q4_g64, &.{ 64, 128 }, 64),
    };
    var b_gap = try qf.groupExpertCollections(a, &bad_gap);
    defer b_gap.deinit();
    try std.testing.expect(!b_gap.isOk());
    try std.testing.expectEqualStrings("model.layers.13.mlp.experts.2.gate_proj.weight", b_gap.diagnostics[0].tensor_name);
    try std.testing.expectEqualStrings("expert_index", b_gap.diagnostics[0].field);
}

test "quickformats.detect: FP8 2D blocks, compressed-tensors INT8, HINT8 WHT, and legacy HINT refusal" {
    const a = std.testing.allocator;

    // 1. FP8 32x32 ue8m0 block detection + missing/wrong scale rejection.
    const fp8_hdr_json =
        \\{
        \\  "layer.0.proj.weight": {"dtype":"F8_E4M3","shape":[64,64],"data_offsets":[0,4096]},
        \\  "layer.0.proj.weight_scale_inv": {"dtype":"U8","shape":[2,2],"data_offsets":[4096,4100]}
        \\}
    ;
    var fp8_hdr = try qf.parseHeaderJson(a, fp8_hdr_json, 4200);
    defer fp8_hdr.deinit();
    var fp8_cfg = try qf.config_json.Config.parse(a,
        \\{"quantization_config":{"quant_method":"fp8","weight_block_size":[32,32],"scale_fmt":"ue8m0"}}
    );
    defer fp8_cfg.deinit();
    var fp8_res = try qf.detectSafetensors(a, &.{.{ .shard_idx = 0, .header = &fp8_hdr }}, &fp8_cfg, null);
    defer fp8_res.deinit();
    try std.testing.expect(fp8_res.isOk());
    try std.testing.expectEqual(@as(usize, 1), fp8_res.weights.len);
    try std.testing.expectEqual(qf.FormatId.fp8_e4m3, fp8_res.weights[0].encoding.format);
    try std.testing.expectEqual(@as(u32, 32), fp8_res.weights[0].encoding.block_m);
    try std.testing.expectEqual(@as(u32, 32), fp8_res.weights[0].encoding.group_size);
    try std.testing.expectEqual(qf.ScalarDType.e8m0, fp8_res.weights[0].encoding.scale_contract.dtype);

    // Wrong scale_fmt (expects F32, header has U8) -> fails cleanly.
    var fp8_f32_cfg = try qf.config_json.Config.parse(a,
        \\{"quantization_config":{"quant_method":"fp8","weight_block_size":[32,32],"scale_fmt":"f32"}}
    );
    defer fp8_f32_cfg.deinit();
    var fp8_bad = try qf.detectSafetensors(a, &.{.{ .shard_idx = 0, .header = &fp8_hdr }}, &fp8_f32_cfg, null);
    defer fp8_bad.deinit();
    try std.testing.expect(!fp8_bad.isOk());
    try std.testing.expectEqualStrings("scales.dtype", fp8_bad.diagnostics[0].field);

    // 2. Compressed-tensors symmetric INT8 -> exact zero-copy INT8 match.
    const ct_hdr_json =
        \\{
        \\  "layer.0.lin.weight": {"dtype":"I8","shape":[8,64],"data_offsets":[0,512]},
        \\  "layer.0.lin.weight_scale": {"dtype":"F32","shape":[8],"data_offsets":[512,544]}
        \\}
    ;
    var ct_hdr = try qf.parseHeaderJson(a, ct_hdr_json, 1024);
    defer ct_hdr.deinit();
    var ct_cfg = try qf.config_json.Config.parse(a,
        \\{"quantization_config":{"quant_method":"compressed-tensors","config_groups":{"g0":{"weights":{"type":"int","num_bits":8,"symmetric":true,"strategy":"channel"}}}}}
    );
    defer ct_cfg.deinit();
    var ct_res = try qf.detectSafetensors(a, &.{.{ .shard_idx = 0, .header = &ct_hdr }}, &ct_cfg, null);
    defer ct_res.deinit();
    try std.testing.expect(ct_res.isOk());
    try std.testing.expect(ct_res.weights[0].isExactInt8Match(.{ .group_size = 0 }));

    // 3. HINT8 sets transform = .wht256 (never int8_sym) and legacy L4G16B is explicitly refused.
    const hint_hdr_json =
        \\{
        \\  "layer.0.proj.weight": {"dtype":"I8","shape":[4,256],"data_offsets":[0,1024]},
        \\  "layer.0.proj.scales": {"dtype":"F32","shape":[4,1],"data_offsets":[1024,1040]}
        \\}
    ;
    var hint_hdr = try qf.parseHeaderJson(a, hint_hdr_json, 2048);
    defer hint_hdr.deinit();
    var hint_cfg = try qf.config_json.Config.parse(a,
        \\{"hint8_quant":{"format":"I8-H256-B256F","block_size":256,"hadamard":256}}
    );
    defer hint_cfg.deinit();
    var hint_res = try qf.detectSafetensors(a, &.{.{ .shard_idx = 0, .header = &hint_hdr }}, &hint_cfg, null);
    defer hint_res.deinit();
    try std.testing.expect(hint_res.isOk());
    try std.testing.expectEqual(qf.FormatId.hint8_h256, hint_res.weights[0].encoding.format);
    try std.testing.expectEqual(qf.TransformKind.wht256, hint_res.weights[0].encoding.transform);
    try std.testing.expect(!hint_res.weights[0].isExactInt8Match(.{ .group_size = 256 }));

    var bad_hint_cfg = try qf.config_json.Config.parse(a,
        \\{"hint4l_quant":{"expert_format":"L4G16B","block_size":256}}
    );
    defer bad_hint_cfg.deinit();
    var bad_hint_res = try qf.detectSafetensors(a, &.{.{ .shard_idx = 0, .header = &hint_hdr }}, &bad_hint_cfg, null);
    defer bad_hint_res.deinit();
    try std.testing.expect(!bad_hint_res.isOk());
    try std.testing.expectEqualStrings("config.hint4l_quant.expert_format", bad_hint_res.diagnostics[0].field);
}
