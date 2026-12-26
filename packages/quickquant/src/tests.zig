//! Headless unit tests for format-independent `quickquant` tooling:
//! - Cross-format `repackRow` with reconstruction `ErrorMetrics`
//! - Safetensors v1 streaming writer round-trip & conversion to GGUF / Safetensors
//! - `WeightPlan.fromSafetensors` integration with `quickweights.SafetensorsFile`
//! - `ActivationStats`, `HessianAccumulator`, Cholesky inverse, GPTQ vs RTN, AWQ & SmoothQuant
//! - Logit KLD/JSD/top-1/top-5 & Perplexity evaluators
//! - All 9 built-in production quantization plans, glob matching, JSON plan export & end-to-end converters
//! - Sensitivity-driven mixed-precision bit-budget allocation
//!
//! Format-specific codec, transform, container, and row-decoder tests live in `packages/quickformats/src/tests.zig`.

const std = @import("std");
const qs = @import("quicksilver");
const qq = @import("quickquant");
const quickweights = @import("quickweights");

test "quickquant.repack: cross-format conversion with ErrorMetrics (GGUF Q4_K -> HINT4L, FP8 -> NVFP4, AWQ -> MLX Q4)" {
    var x: [256]f32 = undefined;
    for (0..256) |i| x[i] = @sin(@as(f32, @floatFromInt(i)) * 0.19) * 1.2;

    var src_buf: [1024]u8 = undefined;
    var dst_buf: [1024]u8 = undefined;

    const n1 = try qq.quantizeRow(.gguf_q4_k, &x, &src_buf);
    const r1 = try qq.repackRow(std.testing.allocator, .gguf_q4_k, src_buf[0..n1], .hint4l_g16_h256, &dst_buf, 256);
    try std.testing.expectEqual(@as(usize, 144), r1.bytes_written);
    try std.testing.expect(r1.metrics.cosine_sim > 0.99);

    const n2 = try qq.quantizeRow(.fp8_e4m3, &x, &src_buf);
    const r2 = try qq.repackRow(std.testing.allocator, .fp8_e4m3, src_buf[0..n2], .nvfp4, &dst_buf, 256);
    try std.testing.expectEqual(@as(usize, 148), r2.bytes_written);
    try std.testing.expect(r2.metrics.cosine_sim > 0.985);

    const n3 = try qq.quantizeRow(.awq_int4_g128, &x, &src_buf);
    const r3 = try qq.repackRow(std.testing.allocator, .awq_int4_g128, src_buf[0..n3], .mlx_q4_g64, &dst_buf, 256);
    try std.testing.expectEqual(@as(usize, 144), r3.bytes_written);
    try std.testing.expect(r3.metrics.cosine_sim > 0.99);
}

test "quickquant.io: Safetensors v1 writer round-trip + end-to-end GGUF and Safetensors conversion" {
    var sw = qq.SafetensorsWriter.init(std.testing.allocator);
    defer sw.deinit();
    try sw.addMetadata("format", "pt");
    var bf16_w: [2 * 256]u16 = undefined;
    for (0..2 * 256) |i| bf16_w[i] = qs.f32ToBf16(@cos(@as(f32, @floatFromInt(i)) * 0.09) * 0.7);
    const w_shape = [_]usize{ 2, 256 };
    try sw.addTensor("model.layers.0.mlp.experts.0.gate_proj.weight", "BF16", &w_shape, std.mem.sliceAsBytes(&bf16_w));
    var norm_w: [256]u16 = @splat(qs.f32ToBf16(1.0));
    const n_shape = [_]usize{256};
    try sw.addTensor("model.layers.0.input_layernorm.weight", "BF16", &n_shape, std.mem.sliceAsBytes(&norm_w));

    const st_bytes = try sw.toBytes(std.testing.allocator);
    defer std.testing.allocator.free(st_bytes);

    const aligned = try std.testing.allocator.alignedAlloc(u8, .fromByteUnits(std.heap.page_size_min), st_bytes.len);
    defer std.testing.allocator.free(aligned);
    @memcpy(aligned, st_bytes);
    var sf = try quickweights.SafetensorsFile.parseBuffer(std.testing.allocator, aligned, false);
    defer sf.deinit();
    try std.testing.expectEqual(@as(usize, 2), sf.tensorCount());

    const g_conv = try qq.converter.convertSafetensorsToGgufBytes(std.testing.allocator, &sf, .gguf_q4_k, "demo");
    defer std.testing.allocator.free(g_conv.bytes);
    try std.testing.expectEqual(@as(usize, 1), g_conv.report.tensors_converted);
    try std.testing.expectEqual(@as(usize, 1), g_conv.report.tensors_copied);
    var gf2 = try qq.GgufFile.parseBuffer(std.testing.allocator, g_conv.bytes);
    defer gf2.deinit();
    try std.testing.expectEqual(@as(usize, 2), gf2.tensorCount());

    const p_hint4l = qq.builtinPlan("hint4l-rp").?;
    const s_conv = try qq.converter.convertSafetensorsBytes(std.testing.allocator, &sf, p_hint4l, null);
    defer std.testing.allocator.free(s_conv.bytes);
    try std.testing.expectEqual(@as(usize, 1), s_conv.report.tensors_converted);
    try std.testing.expectEqual(@as(usize, 1), s_conv.report.tensors_copied);
}

test "quickquant.gptq_awq: Hessian Cholesky GPTQ and AWQ scale search improve output MSE" {
    const rows: usize = 8;
    const cols: usize = 64;
    const tokens: usize = 32;

    var x: [tokens * cols]f32 = undefined;
    var rng: u64 = 0xdead_beef_cafe_1234;
    for (0..tokens) |t| {
        rng = rng *% 6364136223846793005 +% 1442695040888963407;
        const shared: f32 = (@as(f32, @floatFromInt((rng >> 40) & 0xFFFF)) / 32768.0 - 1.0);
        for (0..cols) |c| {
            rng = rng *% 6364136223846793005 +% 1442695040888963407;
            const noise: f32 = (@as(f32, @floatFromInt((rng >> 40) & 0xFFFF)) / 32768.0 - 1.0) * 0.25;
            const gain: f32 = if (c < 2) 8.0 else 0.5;
            x[t * cols + c] = (shared * 0.7 + noise) * gain;
        }
    }

    var w: [rows * cols]f32 = undefined;
    for (0..rows * cols) |i| {
        rng = rng *% 6364136223846793005 +% 1442695040888963407;
        w[i] = (@as(f32, @floatFromInt((rng >> 40) & 0xFFFF)) / 32768.0 - 1.0) * 0.6;
    }

    var stats = try qq.ActivationStats.init(std.testing.allocator, cols);
    defer stats.deinit(std.testing.allocator);
    try stats.observe(&x, tokens);
    try std.testing.expect(stats.absmax[0] > stats.absmax[10]);

    var hacc = try qq.HessianAccumulator.init(std.testing.allocator, cols);
    defer hacc.deinit(std.testing.allocator);
    try hacc.addBatch(&x, tokens);
    hacc.finalize(0.01);

    var gres = try qq.quantizeMatrixGptq(std.testing.allocator, &w, rows, cols, hacc.matrix(), .{
        .block_size = 32,
        .damp_percent = 0.01,
        .act_order = true,
        .format = .mlx_q4_g64,
    });
    defer gres.deinit(std.testing.allocator);
    try std.testing.expect(std.math.isFinite(gres.weighted_mse));
    try std.testing.expect(gres.metrics.cosine_sim > 0.95);

    var awq_res = try qq.searchAwqScales(std.testing.allocator, &w, rows, cols, stats.mean_abs, &x, tokens, .{
        .n_grid = 10,
        .format = .mlx_q4_g64,
    });
    defer awq_res.deinit(std.testing.allocator);
    try std.testing.expect(awq_res.scaled_output_mse <= awq_res.base_output_mse + 1e-9);

    const sq_s = try qq.computeSmoothQuantScales(std.testing.allocator, &w, rows, cols, stats.absmax, 0.5);
    defer std.testing.allocator.free(sq_s);
    for (sq_s) |sv| try std.testing.expect(std.math.isFinite(sv) and sv > 0.0);
}

test "quickquant.metrics_plans: KLD/JSD/Perplexity evaluators and all 9 plans" {
    const ref = [_]f32{ 1.0, 4.0, 2.0, -1.0, 0.5, 3.0, 0.1, -2.0, 5.0, 1.5, 0.0, -0.5 };
    const identical = try qq.evalLogitKld(std.testing.allocator, &ref, &ref, 6);
    try std.testing.expectEqual(@as(usize, 2), identical.num_tokens);
    try std.testing.expectApproxEqAbs(@as(f64, 0.0), identical.mean_kld, 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 0.0), identical.mean_jsd, 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 1.0), identical.top1_agree, 1e-12);

    var pert = ref;
    pert[0] += 0.3;
    pert[7] -= 0.4;
    const diff = try qq.evalLogitKld(std.testing.allocator, &ref, &pert, 6);
    try std.testing.expect(diff.mean_kld > 0.0 and diff.mean_kld < 0.1);
    try std.testing.expectApproxEqAbs(@as(f64, 1.0), diff.top1_agree, 1e-12);

    const targets = [_]u32{ 1, 2 };
    const ppl = try qq.evalPerplexity(&ref, &targets, 6);
    try std.testing.expectEqual(@as(usize, 2), ppl.num_tokens);
    try std.testing.expect(ppl.perplexity >= 1.0 and ppl.perplexity < 4.0);

    for (qq.plans.ALL_PLANS) |p| {
        try std.testing.expect(qq.builtinPlan(p.name) != null);
        const norm_d = qq.resolveTensorFormat(p, "model.layers.0.input_layernorm.weight", 1, 2048);
        try std.testing.expectEqual(qq.QuantFormat.bf16, norm_d.format);
    }
    const p_h4 = qq.builtinPlan("hint4l-rp").?;
    const exp_d = qq.resolveTensorFormat(p_h4, "model.layers.5.mlp.experts.12.gate_proj.weight", 2, 2048);
    try std.testing.expectEqual(qq.QuantFormat.hint4l_g16_h256, exp_d.format);
    try std.testing.expect(exp_d.use_gptq);

    const entries = [_]qq.PlanEntry{.{
        .name = "model.layers.0.mlp.experts.0.up_proj.weight",
        .ndim = 2,
        .num_params = 4096,
        .src_bytes = 8192,
        .dst_bytes = 2304,
        .format = .hint4l_g16_h256,
        .use_gptq = true,
    }};
    const json = try qq.serializePlanJson(std.testing.allocator, "hint4l-rp", &entries);
    defer std.testing.allocator.free(json);
    try std.testing.expect(std.mem.indexOf(u8, json, "\"plan\": \"hint4l-rp\"") != null);
    try std.testing.expect(std.mem.indexOf(u8, json, "\"hint4l_g16_h256\"") != null);
}

test "quickquant.bit_alloc: upgrades highest marginal loss/byte layer within budget" {
    const opts_low = [_]qq.bit_alloc.BitOption{
        .{ .bits_per_weight = 4.0, .loss = 0.010 },
        .{ .bits_per_weight = 8.0, .loss = 0.008 },
    };
    const opts_high = [_]qq.bit_alloc.BitOption{
        .{ .bits_per_weight = 4.0, .loss = 0.100 },
        .{ .bits_per_weight = 8.0, .loss = 0.010 },
    };
    const layers = [_]qq.LayerSensitivity{
        .{ .layer_id = 0, .num_params = 1000, .options = &opts_low },
        .{ .layer_id = 1, .num_params = 1000, .options = &opts_high },
    };
    const choices = try qq.allocateBitBudget(std.testing.allocator, &layers, 1500);
    defer std.testing.allocator.free(choices);
    try std.testing.expectEqual(@as(usize, 0), choices[0].option_idx);
    try std.testing.expectEqual(@as(usize, 1), choices[1].option_idx);
}

test "quickquant.decode_integration: WeightPlan.fromSafetensors via quickweights SafetensorsFile" {
    const a = std.testing.allocator;
    var sw = qq.SafetensorsWriter.init(a);
    defer sw.deinit();
    try sw.addTensor("x", "BF16", &.{ 2, 2 }, &.{ 0, 0, 0, 0, 128, 63, 0, 64 });
    try sw.addTensor("codes", "U8", &.{2}, &.{ 1, 2 });
    const bytes = try sw.toBytes(a);
    defer a.free(bytes);
    const aligned = try a.alignedAlloc(u8, .fromByteUnits(std.heap.page_size_min), bytes.len);
    defer a.free(aligned);
    @memcpy(aligned, bytes);
    var sf = try quickweights.SafetensorsFile.parseBuffer(a, aligned, false);
    defer sf.deinit();
    const st = try qq.WeightPlan.fromSafetensors(&sf, "x");
    var scratch: [2]f32 = undefined;
    var out: [2]u16 = undefined;
    try st.bf16(1, &out, &scratch);
    try std.testing.expectEqualSlices(u16, &.{ 0x3f80, 0x4000 }, &out);
    try std.testing.expectError(error.AmbiguousFormat, qq.WeightPlan.fromSafetensors(&sf, "codes"));
}

test "quickquant.converter: FP8 and F64 Safetensors tensors are rejected, never treated as integers" {
    const a = std.testing.allocator;
    var sw = qq.SafetensorsWriter.init(a);
    defer sw.deinit();
    try sw.addTensor("fp8.weight", "F8_E4M3", &.{ 2, 2 }, &.{ 0x38, 0x40, 0x3c, 0x44 });
    try sw.addTensor("f64.weight", "F64", &.{1}, &.{ 0, 0, 0, 0, 0, 0, 0xf0, 0x3f });
    const bytes = try sw.toBytes(a);
    defer a.free(bytes);
    const aligned = try a.alignedAlloc(u8, .fromByteUnits(std.heap.page_size_min), bytes.len);
    defer a.free(aligned);
    @memcpy(aligned, bytes);
    var sf = try quickweights.SafetensorsFile.parseBuffer(a, aligned, false);
    defer sf.deinit();
    try std.testing.expect(sf.getMeta("fp8.weight").?.dtype == null);
    try std.testing.expect(sf.getMeta("f64.weight").?.dtype == null);

    try std.testing.expectError(error.UnsupportedDType, qq.WeightPlan.fromSafetensors(&sf, "fp8.weight"));
    try std.testing.expectError(error.UnsupportedDType, qq.WeightPlan.fromSafetensors(&sf, "f64.weight"));
    try std.testing.expectError(error.UnsupportedDType, qq.converter.convertSafetensorsToGgufBytes(a, &sf, .gguf_q4_k, "demo"));
    try std.testing.expectError(error.UnsupportedDType, qq.converter.convertSafetensorsBytes(a, &sf, null, null));
    try std.testing.expectError(error.UnsupportedDType, qq.converter.buildQuantPlan(a, &sf, qq.builtinPlan("hint4l-rp").?));
}

fn convertSingleTensorToGguf(
    a: std.mem.Allocator,
    name: []const u8,
    dtype: []const u8,
    shape: []const usize,
    data: []const u8,
) !void {
    var sw = qq.SafetensorsWriter.init(a);
    defer sw.deinit();
    try sw.addTensor(name, dtype, shape, data);
    const bytes = try sw.toBytes(a);
    defer a.free(bytes);
    const page = try a.alignedAlloc(u8, .fromByteUnits(std.heap.page_size_min), bytes.len);
    defer a.free(page);
    @memcpy(page, bytes);
    var sf = try quickweights.SafetensorsFile.parseBuffer(a, page, false);
    defer sf.deinit();
    const conv = try qq.converter.convertSafetensorsToGgufBytes(a, &sf, .gguf_q4_k, "demo");
    defer a.free(conv.bytes);
}

test "quickquant.converter: GGUF conversion fails closed on 0-D, >4-D, and non-float tensors" {
    const a = std.testing.allocator;

    // Valid float control: a 2-D BF16 tensor with an unaligned column count is copied intact.
    try convertSingleTensorToGguf(a, "ok.weight", "BF16", &.{ 2, 2 }, &[_]u8{ 0, 0, 0, 0, 0, 0, 0, 0 });

    // A 0-D scalar tensor was silently dropped before; it must fail closed.
    try std.testing.expectError(
        error.InvalidShape,
        convertSingleTensorToGguf(a, "scalar", "BF16", &.{}, &[_]u8{ 0x00, 0x3f }),
    );

    // A 5-D tensor exceeds GGUF's 4-dimension limit and must fail closed.
    try std.testing.expectError(
        error.InvalidShape,
        convertSingleTensorToGguf(a, "rank5", "BF16", &.{ 1, 1, 1, 1, 4 }, &[_]u8{ 0, 0, 0, 0, 0, 0, 0, 0 }),
    );

    // Non-float tensors have no GGUF representation here and must fail closed.
    try std.testing.expectError(
        error.UnsupportedDType,
        convertSingleTensorToGguf(a, "idx", "I32", &.{2}, &[_]u8{ 0, 0, 0, 0, 0, 0, 0, 0 }),
    );
    try std.testing.expectError(
        error.UnsupportedDType,
        convertSingleTensorToGguf(a, "flags", "U8", &.{4}, &[_]u8{ 0, 0, 0, 0 }),
    );
    try std.testing.expectError(
        error.UnsupportedDType,
        convertSingleTensorToGguf(a, "cond", "BOOL", &.{4}, &[_]u8{ 0, 0, 0, 0 }),
    );
}

test "quickquant.json: std.json.Stringify.encodeJsonString matches legacy escaper byte-for-byte across all 256 bytes" {
    const a = std.testing.allocator;

    for (0..256) |byte_val| {
        const b: u8 = @intCast(byte_val);
        const input = [_]u8{b};

        var std_aw: std.Io.Writer.Allocating = .init(a);
        defer std_aw.deinit();
        try std.json.Stringify.encodeJsonString(&input, .{}, &std_aw.writer);

        var exp_aw: std.Io.Writer.Allocating = .init(a);
        defer exp_aw.deinit();
        const ew = &exp_aw.writer;
        try ew.writeByte('"');
        switch (b) {
            '"' => try ew.writeAll("\\\""),
            '\\' => try ew.writeAll("\\\\"),
            0x08 => try ew.writeAll("\\b"),
            0x0c => try ew.writeAll("\\f"),
            '\n' => try ew.writeAll("\\n"),
            '\r' => try ew.writeAll("\\r"),
            '\t' => try ew.writeAll("\\t"),
            0x00...0x07, 0x0b, 0x0e...0x1f => try ew.print("\\u00{x:0>2}", .{b}),
            else => try ew.writeByte(b),
        }
        try ew.writeByte('"');

        try std.testing.expectEqualSlices(u8, exp_aw.written(), std_aw.written());
    }

    var mixed_aw: std.Io.Writer.Allocating = .init(a);
    defer mixed_aw.deinit();
    try std.json.Stringify.encodeJsonString("a\"b\\c", .{}, &mixed_aw.writer);
    try std.testing.expectEqualStrings("\"a\\\"b\\\\c\"", mixed_aw.written());
}

test "quickquant.converter: InspectSummary.estimateBytes delegates to plans.estimateTensorBytes" {
    const samples = [_]struct { kept: u64, q2d: u64 }{
        .{ .kept = 0, .q2d = 0 },
        .{ .kept = 1024, .q2d = 1 },
        .{ .kept = 4096, .q2d = 257 },
        .{ .kept = 128, .q2d = 4096 * 4096 },
        .{ .kept = std.math.maxInt(u64) - 8, .q2d = 4096 },
    };
    for (samples) |s| {
        const sum: qq.converter.InspectSummary = .{
            .kept_non2d_bytes = s.kept,
            .quantizable_2d_params = s.q2d,
        };
        for (std.meta.tags(qq.formats.QuantFormat)) |fmt| {
            const expected = s.kept +| qq.plans.estimateTensorBytes(fmt, s.q2d);
            try std.testing.expectEqual(expected, sum.estimateBytes(fmt));
        }
    }
}

test "quickquant.converter (#400): fp16/bf16 format override and plan decisions convert F32 tensors and match buildQuantPlan" {
    const a = std.testing.allocator;

    var sw = qq.SafetensorsWriter.init(a);
    defer sw.deinit();
    var w_f32: [2 * 256]f32 = undefined;
    for (0..w_f32.len) |i| w_f32[i] = @sin(@as(f32, @floatFromInt(i)) * 0.11) * 1.5;
    var norm_f32: [256]f32 = undefined;
    for (0..norm_f32.len) |i| norm_f32[i] = 0.5 + @as(f32, @floatFromInt(i)) * 0.01;
    const idx_i32 = [_]i32{ 1, 2, 3, 4 };

    try sw.addTensor("model.layers.0.mlp.experts.0.gate_proj.weight", "F32", &.{ 2, 256 }, std.mem.sliceAsBytes(&w_f32));
    try sw.addTensor("model.layers.0.input_layernorm.weight", "F32", &.{256}, std.mem.sliceAsBytes(&norm_f32));
    try sw.addTensor("model.layers.0.routing.indices", "I32", &.{4}, std.mem.sliceAsBytes(&idx_i32));

    const st_bytes = try sw.toBytes(a);
    defer a.free(st_bytes);
    const aligned = try a.alignedAlloc(u8, .fromByteUnits(std.heap.page_size_min), st_bytes.len);
    defer a.free(aligned);
    @memcpy(aligned, st_bytes);
    var sf = try quickweights.SafetensorsFile.parseBuffer(a, aligned, false);
    defer sf.deinit();

    // 1. --format fp16 converts F32 tensors to F16 while copying non-float I32 unchanged.
    {
        const res = try qq.converter.convertSafetensorsBytes(a, &sf, null, .fp16);
        defer a.free(res.bytes);
        try std.testing.expectEqual(@as(usize, 2), res.report.tensors_converted);
        try std.testing.expectEqual(@as(usize, 1), res.report.tensors_copied);
        try std.testing.expectEqual(@as(u64, 2 * 256 * 2 + 256 * 2 + 4 * 4), res.report.dst_bytes);

        const out_page = try a.alignedAlloc(u8, .fromByteUnits(std.heap.page_size_min), res.bytes.len);
        defer a.free(out_page);
        @memcpy(out_page, res.bytes);
        var out_sf = try quickweights.SafetensorsFile.parseBuffer(a, out_page, false);
        defer out_sf.deinit();

        const wm = out_sf.getMeta("model.layers.0.mlp.experts.0.gate_proj.weight").?;
        try std.testing.expectEqual(qs.DType.float16, wm.dtype.?);
        try std.testing.expectEqual(@as(usize, 2), wm.ndim);
        try std.testing.expectEqual(@as(i64, 2), wm.shape[0]);
        try std.testing.expectEqual(@as(i64, 256), wm.shape[1]);
        const w_out = out_sf.getBytes("model.layers.0.mlp.experts.0.gate_proj.weight").?;
        try std.testing.expectEqual(@as(usize, 2 * 256 * 2), w_out.len);
        for (0..8) |i| {
            const bits = std.mem.readInt(u16, w_out[i * 2 ..][0..2], .little);
            const expected_bits: u16 = @bitCast(@as(f16, @floatCast(w_f32[i])));
            try std.testing.expectEqual(expected_bits, bits);
        }

        const nm = out_sf.getMeta("model.layers.0.input_layernorm.weight").?;
        try std.testing.expectEqual(qs.DType.float16, nm.dtype.?);
        try std.testing.expectEqual(@as(usize, 1), nm.ndim);
        try std.testing.expectEqual(@as(i64, 256), nm.shape[0]);
        try std.testing.expectEqual(@as(usize, 256 * 2), out_sf.getBytes("model.layers.0.input_layernorm.weight").?.len);

        const im = out_sf.getMeta("model.layers.0.routing.indices").?;
        try std.testing.expectEqual(qs.DType.int32, im.dtype.?);
        try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(&idx_i32), out_sf.getBytes("model.layers.0.routing.indices").?);
    }

    // 2. --format bf16 converts F32 tensors to BF16.
    {
        const res = try qq.converter.convertSafetensorsBytes(a, &sf, null, .bf16);
        defer a.free(res.bytes);
        try std.testing.expectEqual(@as(usize, 2), res.report.tensors_converted);
        try std.testing.expectEqual(@as(usize, 1), res.report.tensors_copied);
        try std.testing.expectEqual(@as(u64, 2 * 256 * 2 + 256 * 2 + 4 * 4), res.report.dst_bytes);

        const out_page = try a.alignedAlloc(u8, .fromByteUnits(std.heap.page_size_min), res.bytes.len);
        defer a.free(out_page);
        @memcpy(out_page, res.bytes);
        var out_sf = try quickweights.SafetensorsFile.parseBuffer(a, out_page, false);
        defer out_sf.deinit();

        const nm = out_sf.getMeta("model.layers.0.input_layernorm.weight").?;
        try std.testing.expectEqual(qs.DType.bfloat16, nm.dtype.?);
        const n_out = out_sf.getBytes("model.layers.0.input_layernorm.weight").?;
        try std.testing.expectEqual(@as(usize, 256 * 2), n_out.len);
        for (0..8) |i| {
            const bits = std.mem.readInt(u16, n_out[i * 2 ..][0..2], .little);
            try std.testing.expectEqual(qq.formats.f32ToBf16(norm_f32[i]), bits);
        }
    }

    // 3. Plan decision (.bf16 on layernorm) converts F32 -> BF16 and matches buildQuantPlan dst_bytes.
    {
        const plan = qq.builtinPlan("hint4l-rp").?;
        const entries = try qq.converter.buildQuantPlan(a, &sf, plan);
        defer a.free(entries);

        const res = try qq.converter.convertSafetensorsBytes(a, &sf, plan, null);
        defer a.free(res.bytes);
        try std.testing.expectEqual(@as(usize, 2), res.report.tensors_converted);
        try std.testing.expectEqual(@as(usize, 1), res.report.tensors_copied);

        const out_page = try a.alignedAlloc(u8, .fromByteUnits(std.heap.page_size_min), res.bytes.len);
        defer a.free(out_page);
        @memcpy(out_page, res.bytes);
        var out_sf = try quickweights.SafetensorsFile.parseBuffer(a, out_page, false);
        defer out_sf.deinit();

        for (entries) |e| {
            const got_bytes = out_sf.getBytes(e.name).?;
            try std.testing.expectEqual(@as(usize, @intCast(e.dst_bytes)), got_bytes.len);
        }
        try std.testing.expectEqual(qs.DType.bfloat16, out_sf.getMeta("model.layers.0.input_layernorm.weight").?.dtype.?);
    }

    // 4. Same-dtype 16-bit tensors copy verbatim; cross-16-bit (F16 <-> BF16) converts.
    {
        var sw16 = qq.SafetensorsWriter.init(a);
        defer sw16.deinit();
        var f16_vals: [16]u16 = undefined;
        for (0..16) |i| f16_vals[i] = @bitCast(@as(f16, @floatCast(@as(f32, @floatFromInt(i)) * 0.25)));
        try sw16.addTensor("w.f16", "F16", &.{16}, std.mem.sliceAsBytes(&f16_vals));
        const st16 = try sw16.toBytes(a);
        defer a.free(st16);
        const page16 = try a.alignedAlloc(u8, .fromByteUnits(std.heap.page_size_min), st16.len);
        defer a.free(page16);
        @memcpy(page16, st16);
        var sf16 = try quickweights.SafetensorsFile.parseBuffer(a, page16, false);
        defer sf16.deinit();

        const same = try qq.converter.convertSafetensorsBytes(a, &sf16, null, .fp16);
        defer a.free(same.bytes);
        try std.testing.expectEqual(@as(usize, 0), same.report.tensors_converted);
        try std.testing.expectEqual(@as(usize, 1), same.report.tensors_copied);

        const cross = try qq.converter.convertSafetensorsBytes(a, &sf16, null, .bf16);
        defer a.free(cross.bytes);
        try std.testing.expectEqual(@as(usize, 1), cross.report.tensors_converted);
        try std.testing.expectEqual(@as(usize, 0), cross.report.tensors_copied);
        const cross_page = try a.alignedAlloc(u8, .fromByteUnits(std.heap.page_size_min), cross.bytes.len);
        defer a.free(cross_page);
        @memcpy(cross_page, cross.bytes);
        var cross_sf = try quickweights.SafetensorsFile.parseBuffer(a, cross_page, false);
        defer cross_sf.deinit();
        try std.testing.expectEqual(qs.DType.bfloat16, cross_sf.getMeta("w.f16").?.dtype.?);
    }

    // 5. #400 IEEE F16 conversion: NaN, +-inf, overflow (1e5 / -1e5), and -0.0 match plain IEEE f16 cast.
    {
        const pos_qnan: f32 = @bitCast(@as(u32, 0x7FC0_0000));
        const neg_zero: f32 = @bitCast(@as(u32, 0x8000_0000));
        const specials = [_]f32{
            pos_qnan,
            std.math.inf(f32),
            -std.math.inf(f32),
            1.0e5,
            -1.0e5,
            1.0,
            neg_zero,
            -65504.0,
        };
        var sw_sp = qq.SafetensorsWriter.init(a);
        defer sw_sp.deinit();
        try sw_sp.addTensor("sp.f32", "F32", &.{specials.len}, std.mem.sliceAsBytes(&specials));
        // Also verify BF16 -> F16 overflow (> 65504) produces +inf, not clamped 65504.
        const bf16_overflow = [_]u16{ qq.formats.f32ToBf16(1.0e5), qq.formats.f32ToBf16(-1.0e5) };
        try sw_sp.addTensor("sp.bf16", "BF16", &.{bf16_overflow.len}, std.mem.sliceAsBytes(&bf16_overflow));

        const st_sp = try sw_sp.toBytes(a);
        defer a.free(st_sp);
        const page_sp = try a.alignedAlloc(u8, .fromByteUnits(std.heap.page_size_min), st_sp.len);
        defer a.free(page_sp);
        @memcpy(page_sp, st_sp);
        var sf_sp = try quickweights.SafetensorsFile.parseBuffer(a, page_sp, false);
        defer sf_sp.deinit();

        const conv = try qq.converter.convertSafetensorsBytes(a, &sf_sp, null, .fp16);
        defer a.free(conv.bytes);
        try std.testing.expectEqual(@as(usize, 2), conv.report.tensors_converted);
        try std.testing.expectEqual(@as(usize, 0), conv.report.tensors_copied);

        const out_page = try a.alignedAlloc(u8, .fromByteUnits(std.heap.page_size_min), conv.bytes.len);
        defer a.free(out_page);
        @memcpy(out_page, conv.bytes);
        var out_sf = try quickweights.SafetensorsFile.parseBuffer(a, out_page, false);
        defer out_sf.deinit();

        const got_f32 = out_sf.getBytes("sp.f32").?;
        try std.testing.expectEqual(@as(usize, specials.len * 2), got_f32.len);
        for (specials, 0..) |v, i| {
            const got_bits = std.mem.readInt(u16, got_f32[i * 2 ..][0..2], .little);
            const want_bits: u16 = @bitCast(@as(f16, @floatCast(v)));
            try std.testing.expectEqual(want_bits, got_bits);
        }

        const got_bf16 = out_sf.getBytes("sp.bf16").?;
        try std.testing.expectEqual(@as(u16, @bitCast(@as(f16, @floatCast(qq.formats.bf16ToF32(bf16_overflow[0]))))), std.mem.readInt(u16, got_bf16[0..2], .little));
        try std.testing.expectEqual(@as(u16, @bitCast(@as(f16, @floatCast(qq.formats.bf16ToF32(bf16_overflow[1]))))), std.mem.readInt(u16, got_bf16[2..4], .little));
    }
}

test "quickquant.converter (#370): validateConvertOptions refuses --plan for .gguf output" {
    const plan = qq.builtinPlan("gguf-q4-k-m").?;
    try std.testing.expectError(
        error.PlanUnsupportedForGguf,
        qq.converter.validateConvertOptions("out.gguf", plan),
    );
    try std.testing.expectError(
        error.PlanUnsupportedForGguf,
        qq.converter.validateConvertOptions("/tmp/model.gguf", qq.builtinPlan("hint4l-rp").?),
    );
    try qq.converter.validateConvertOptions("out.gguf", null);
    try qq.converter.validateConvertOptions("out.safetensors", plan);
    try qq.converter.validateConvertOptions("out.safetensors", null);
}

test "quickquant.converter (#1149): GGUF --format fp16 uses IEEE f32->f16 and keeps non-2D source dtype" {
    const a = std.testing.allocator;
    const pos_qnan: f32 = @bitCast(@as(u32, 0x7FC0_0000));
    const neg_zero: f32 = @bitCast(@as(u32, 0x8000_0000));
    const f16_min_sub: f32 = std.math.ldexp(@as(f32, 1.0), -24);
    const f16_min_norm: f32 = std.math.ldexp(@as(f32, 1.0), -14);
    const specials = [_]f32{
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
    const bf16_2d = [_]u16{
        qq.formats.f32ToBf16(pos_qnan),
        qq.formats.f32ToBf16(std.math.inf(f32)),
        qq.formats.f32ToBf16(-std.math.inf(f32)),
        qq.formats.f32ToBf16(1.0e5),
        qq.formats.f32ToBf16(-1.0e5),
        qq.formats.f32ToBf16(neg_zero),
        qq.formats.f32ToBf16(1.0),
        qq.formats.f32ToBf16(-2.5),
    };
    const norm_1d = [_]f32{ 1.0, 1.0e5, std.math.inf(f32), neg_zero };
    const bias_1d = [_]u16{ qq.formats.f32ToBf16(0.5), qq.formats.f32ToBf16(-0.25), qq.formats.f32ToBf16(1.0e5), 0x8000 };

    var sw = qq.SafetensorsWriter.init(a);
    defer sw.deinit();
    try sw.addTensor("w.f32", "F32", &.{ 1, specials.len }, std.mem.sliceAsBytes(&specials));
    try sw.addTensor("w.bf16", "BF16", &.{ 1, bf16_2d.len }, std.mem.sliceAsBytes(&bf16_2d));
    try sw.addTensor("norm.f32", "F32", &.{norm_1d.len}, std.mem.sliceAsBytes(&norm_1d));
    try sw.addTensor("bias.bf16", "BF16", &.{bias_1d.len}, std.mem.sliceAsBytes(&bias_1d));

    const st_bytes = try sw.toBytes(a);
    defer a.free(st_bytes);
    const page = try a.alignedAlloc(u8, .fromByteUnits(std.heap.page_size_min), st_bytes.len);
    defer a.free(page);
    @memcpy(page, st_bytes);
    var sf = try quickweights.SafetensorsFile.parseBuffer(a, page, false);
    defer sf.deinit();

    const gguf_res = try qq.converter.convertSafetensorsToGgufBytes(a, &sf, .fp16, "in.safetensors");
    defer a.free(gguf_res.bytes);
    try std.testing.expectEqual(@as(usize, 2), gguf_res.report.tensors_converted);
    try std.testing.expectEqual(@as(usize, 2), gguf_res.report.tensors_copied);

    var gf = try qq.GgufFile.parseBuffer(a, gguf_res.bytes);
    defer gf.deinit();

    // llama.cpp-readable header types: 2D -> GGML_TYPE_F16 (1); non-2D keep source dtype (F32=0, BF16=30).
    try std.testing.expectEqual(@as(u32, 1), @intFromEnum(gf.getTensor("w.f32").?.ggml_type));
    try std.testing.expectEqual(@as(u32, 1), @intFromEnum(gf.getTensor("w.bf16").?.ggml_type));
    try std.testing.expectEqual(@as(u32, 0), @intFromEnum(gf.getTensor("norm.f32").?.ggml_type));
    try std.testing.expectEqual(@as(u32, 30), @intFromEnum(gf.getTensor("bias.bf16").?.ggml_type));
    try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(&norm_1d), gf.tensorBytes("norm.f32").?);
    try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(&bias_1d), gf.tensorBytes("bias.bf16").?);

    // Every 2D element matches plain IEEE f32->f16 bits AND matches Safetensors --format fp16 bit-for-bit.
    const st_res = try qq.converter.convertSafetensorsBytes(a, &sf, null, .fp16);
    defer a.free(st_res.bytes);
    const st_out_page = try a.alignedAlloc(u8, .fromByteUnits(std.heap.page_size_min), st_res.bytes.len);
    defer a.free(st_out_page);
    @memcpy(st_out_page, st_res.bytes);
    var st_out = try quickweights.SafetensorsFile.parseBuffer(a, st_out_page, false);
    defer st_out.deinit();

    const got_f32 = gf.tensorBytes("w.f32").?;
    try std.testing.expectEqualSlices(u8, st_out.getBytes("w.f32").?, got_f32);
    const expected_bits = [_]u16{
        0x7e00, // +qNaN
        0x7c00, // +inf
        0xfc00, // -inf
        0x7c00, // 1e5 overflow -> +inf
        0xfc00, // -1e5 overflow -> -inf
        0x7bff, // 65504 max normal
        0xfbff, // -65504
        0x7c00, // 65520 overflow threshold -> +inf
        0x7bff, // 65519 rounds to 65504
        0x8000, // -0.0
        0x0000, // +0.0
        0x0001, // 2^-24 smallest f16 subnormal
        0x8001, // -2^-24
        0x0400, // 2^-14 smallest f16 normal
        0x3e00, // 1.5
        0xc280, // -3.25
    };
    for (expected_bits, 0..) |want, i| {
        const got = std.mem.readInt(u16, got_f32[i * 2 ..][0..2], .little);
        if (i == 0) {
            try std.testing.expect((got & 0x7fff) > 0x7c00);
        } else {
            try std.testing.expectEqual(want, got);
        }
    }
    try std.testing.expectEqualSlices(u8, st_out.getBytes("w.bf16").?, gf.tensorBytes("w.bf16").?);

    // Round-trip through GGUF WeightPlan + dequantizeRow.
    var deq: [specials.len]f32 = undefined;
    try qq.dequantizeRow(.fp16, got_f32, &deq);
    try std.testing.expect(std.math.isNan(deq[0]));
    try std.testing.expect(std.math.isPositiveInf(deq[1]));
    try std.testing.expect(std.math.isNegativeInf(deq[2]));
    try std.testing.expect(std.math.isPositiveInf(deq[3]));
    try std.testing.expect(std.math.isNegativeInf(deq[4]));
    try std.testing.expectEqual(@as(f32, 65504.0), deq[5]);
    try std.testing.expectEqual(@as(u32, 0x8000_0000), @as(u32, @bitCast(deq[9])));
    try std.testing.expectEqual(f16_min_sub, deq[11]);
    try std.testing.expectEqual(f16_min_norm, deq[13]);
    try std.testing.expectEqual(@as(f32, 1.5), deq[14]);
}

test "quickquant.converter (#1149): GGUF --format fp32 full-precision recipe, round-trip, and non-2D source preservation" {
    const a = std.testing.allocator;
    try std.testing.expectEqual(qq.QuantFormat.fp32, qq.QuantFormat.fromString("fp32").?);
    try std.testing.expectEqual(qq.QuantFormat.fp32, qq.QuantFormat.fromString("f32").?);

    const pos_qnan: f32 = @bitCast(@as(u32, 0x7FC0_0000));
    const payload_nan: f32 = @bitCast(@as(u32, 0x7FC0_1234));
    const neg_zero: f32 = @bitCast(@as(u32, 0x8000_0000));
    const f32_sub: f32 = @bitCast(@as(u32, 0x0000_0001));
    const f16_min_sub: f32 = std.math.ldexp(@as(f32, 1.0), -24);
    const bf16_min_sub: u16 = 0x0001;

    const w_f32 = [_]f32{
        pos_qnan,
        payload_nan,
        std.math.inf(f32),
        -std.math.inf(f32),
        1.0e30,
        -1.0e30,
        f32_sub,
        neg_zero,
        0.0,
        3.1415927,
        65520.0,
        -1.0e5,
    };
    const w_bf16 = [_]u16{
        qq.formats.f32ToBf16(pos_qnan),
        qq.formats.f32ToBf16(std.math.inf(f32)),
        qq.formats.f32ToBf16(-std.math.inf(f32)),
        qq.formats.f32ToBf16(1.0e5),
        qq.formats.f32ToBf16(-1.0e5),
        0x8000, // -0.0
        bf16_min_sub,
        qq.formats.f32ToBf16(1.5),
    };
    const w_f16 = [_]u16{
        0x7e00, // +qNaN
        0x7c00, // +inf
        0xfc00, // -inf
        0x7bff, // 65504
        0x0001, // 2^-24 subnormal
        0x8000, // -0.0
        0x3c00, // 1.0
        0xc000, // -2.0
    };
    const norm_1d_f16 = [_]u16{ 0x3c00, 0x4000, 0x7bff, 0x8000 };

    var sw = qq.SafetensorsWriter.init(a);
    defer sw.deinit();
    try sw.addTensor("w.f32", "F32", &.{ 1, w_f32.len }, std.mem.sliceAsBytes(&w_f32));
    try sw.addTensor("w.bf16", "BF16", &.{ 1, w_bf16.len }, std.mem.sliceAsBytes(&w_bf16));
    try sw.addTensor("w.f16", "F16", &.{ 1, w_f16.len }, std.mem.sliceAsBytes(&w_f16));
    try sw.addTensor("norm.f16", "F16", &.{norm_1d_f16.len}, std.mem.sliceAsBytes(&norm_1d_f16));

    const st_bytes = try sw.toBytes(a);
    defer a.free(st_bytes);
    const page = try a.alignedAlloc(u8, .fromByteUnits(std.heap.page_size_min), st_bytes.len);
    defer a.free(page);
    @memcpy(page, st_bytes);
    var sf = try quickweights.SafetensorsFile.parseBuffer(a, page, false);
    defer sf.deinit();

    const gguf_res = try qq.converter.convertSafetensorsToGgufBytes(a, &sf, .fp32, "in.safetensors");
    defer a.free(gguf_res.bytes);
    // w.bf16 and w.f16 converted; w.f32 (same dtype) and norm.f16 (non-2D) copied verbatim.
    try std.testing.expectEqual(@as(usize, 2), gguf_res.report.tensors_converted);
    try std.testing.expectEqual(@as(usize, 2), gguf_res.report.tensors_copied);

    var gf = try qq.GgufFile.parseBuffer(a, gguf_res.bytes);
    defer gf.deinit();
    try std.testing.expectEqualStrings("fp32", gf.getMetadataString("quickquant.format").?);

    // llama.cpp-readable header types: 2D tensors -> GGML_TYPE_F32 (0); 1D norm keeps GGML_TYPE_F16 (1).
    try std.testing.expectEqual(@as(u32, 0), @intFromEnum(gf.getTensor("w.f32").?.ggml_type));
    try std.testing.expectEqual(@as(u32, 0), @intFromEnum(gf.getTensor("w.bf16").?.ggml_type));
    try std.testing.expectEqual(@as(u32, 0), @intFromEnum(gf.getTensor("w.f16").?.ggml_type));
    try std.testing.expectEqual(@as(u32, 1), @intFromEnum(gf.getTensor("norm.f16").?.ggml_type));
    try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(&norm_1d_f16), gf.tensorBytes("norm.f16").?);

    // 1. 2D F32 -> GGUF F32 is bitwise-identical (preserves NaN payload, +-inf, +-1e30, f32 subnormal, -0.0).
    try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(&w_f32), gf.tensorBytes("w.f32").?);

    // 2. 2D BF16 -> GGUF F32 matches exact bf16ToF32 widening for every element.
    const got_bf16 = gf.tensorBytes("w.bf16").?;
    try std.testing.expectEqual(@as(usize, w_bf16.len * 4), got_bf16.len);
    for (w_bf16, 0..) |b16, i| {
        const got_u32 = std.mem.readInt(u32, got_bf16[i * 4 ..][0..4], .little);
        const want_u32: u32 = @bitCast(qq.formats.bf16ToF32(b16));
        if (i == 0) {
            try std.testing.expect(std.math.isNan(@as(f32, @bitCast(got_u32))));
        } else {
            try std.testing.expectEqual(want_u32, got_u32);
        }
    }

    // 3. 2D F16 -> GGUF F32 matches exact bitsToF16 widening (incl. NaN, +-inf, 65504, 2^-24 subnormal, -0.0).
    const got_f16 = gf.tensorBytes("w.f16").?;
    try std.testing.expectEqual(@as(usize, w_f16.len * 4), got_f16.len);
    var deq_f16: [w_f16.len]f32 = undefined;
    try qq.dequantizeRow(.fp32, got_f16, &deq_f16);
    try std.testing.expect(std.math.isNan(deq_f16[0]));
    try std.testing.expect(std.math.isPositiveInf(deq_f16[1]));
    try std.testing.expect(std.math.isNegativeInf(deq_f16[2]));
    try std.testing.expectEqual(@as(f32, 65504.0), deq_f16[3]);
    try std.testing.expectEqual(f16_min_sub, deq_f16[4]);
    try std.testing.expectEqual(@as(u32, 0x8000_0000), @as(u32, @bitCast(deq_f16[5])));
    try std.testing.expectEqual(@as(f32, 1.0), deq_f16[6]);
    try std.testing.expectEqual(@as(f32, -2.0), deq_f16[7]);

    // 4. Round-trip through WeightPlan.fromGguf + Safetensors --format fp32 parity on 2D tensors.
    const plan_f32 = try qq.formats.decode_cpu.WeightPlan.fromGguf(&gf, "w.f16");
    try std.testing.expectEqual(@as(usize, 1), plan_f32.rows);
    try std.testing.expectEqual(@as(usize, w_f16.len), plan_f32.width);
    const st_res = try qq.converter.convertSafetensorsBytes(a, &sf, null, .fp32);
    defer a.free(st_res.bytes);
    const st_out_page = try a.alignedAlloc(u8, .fromByteUnits(std.heap.page_size_min), st_res.bytes.len);
    defer a.free(st_out_page);
    @memcpy(st_out_page, st_res.bytes);
    var st_out = try quickweights.SafetensorsFile.parseBuffer(a, st_out_page, false);
    defer st_out.deinit();
    try std.testing.expectEqual(qs.DType.float32, st_out.getMeta("w.f16").?.dtype.?);
    try std.testing.expectEqualSlices(u8, st_out.getBytes("w.f16").?, got_f16);
    try std.testing.expectEqualSlices(u8, st_out.getBytes("w.bf16").?, got_bf16);
}

test "quickquant.awq (#1149): searchAwqScales(.fp16) rejects overflowing scale candidates via IEEE inf" {
    const a = std.testing.allocator;
    // 1. Channel 0 weight 65536.0 overflows IEEE f16 at alpha=0 (scale=1.0 -> +inf -> non-finite base_mse),
    //    whereas alpha > 0 scales channel 0 down into <= 65504 and yields finite best_mse.
    //    Under old clamped f16ToBits, alpha=0 would silently clamp 65536 -> 65504 with finite base_mse.
    {
        const weights = [_]f32{ 65536.0, 1.0, 1.0, 1.0 };
        const calib_x = [_]f32{
            1.0, 16.0, 16.0, 16.0,
            1.0, 16.0, 16.0, 16.0,
        };
        const act_mean = [_]f32{ 1.0, 16.0, 16.0, 16.0 };

        var res = try qq.awq.searchAwqScales(a, &weights, 1, 4, &act_mean, &calib_x, 2, .{
            .format = .fp16,
            .n_grid = 20,
        });
        defer res.deinit(a);

        try std.testing.expect(!std.math.isFinite(res.base_output_mse));
        try std.testing.expect(std.math.isFinite(res.scaled_output_mse));
        try std.testing.expect(res.best_alpha > 0.0);
        try std.testing.expect(weights[0] * res.scales[0] <= 65504.0);
    }

    // 2. Uniform overflowing row (every candidate overflows IEEE f16) produces non-finite scaled_output_mse
    //    rather than silently clamping to +-65504.
    {
        const weights = [_]f32{ 1.0e5, 1.0e5, 1.0e5, 1.0e5 };
        const calib_x = [_]f32{ 1.0, 1.0, 1.0, 1.0 };
        const act_mean = [_]f32{ 1.0, 1.0, 1.0, 1.0 };

        var res = try qq.awq.searchAwqScales(a, &weights, 1, 4, &act_mean, &calib_x, 1, .{
            .format = .fp16,
            .n_grid = 4,
        });
        defer res.deinit(a);

        try std.testing.expect(!std.math.isFinite(res.base_output_mse));
        try std.testing.expect(!std.math.isFinite(res.scaled_output_mse));
    }
}

test "quickquant (#395): safetensors constants and dtype facts match quickformats single owner" {
    const meta = qq.formats.safetensors_meta;

    try std.testing.expectEqual(meta.MAX_HEADER_BYTES, qq.safetensors_writer.MAX_HEADER_BYTES);
    try std.testing.expectEqual(meta.MAX_DIMS, qq.safetensors_writer.MAX_SHAPE_DIMS);
    try std.testing.expectEqual(meta.MAX_HEADER_BYTES, quickweights.weights.MAX_HEADER_BYTES);
    try std.testing.expectEqual(meta.MAX_INDEX_BYTES, quickweights.weights.MAX_INDEX_BYTES);
    try std.testing.expectEqualStrings(meta.INDEX_FILENAME, quickweights.weights.INDEX_FILENAME);
    try std.testing.expectEqualStrings(meta.SINGLE_MODEL_FILENAME, quickweights.weights.SINGLE_MODEL_FILENAME);
    try std.testing.expectEqual(meta.MAX_DIMS, qs.types.MAX_DIMS);

    // Every quickformats DTypeTag resolves through SafetensorsWriter.dtypeByteSize with the same size.
    for (std.enums.values(meta.DTypeTag)) |tag| {
        try std.testing.expectEqual(@as(?usize, tag.byteSize()), qq.safetensors_writer.dtypeByteSize(tag.name()));
    }

    // Every core DType maps to the exact literal Safetensors dtype string from main's old
    // `safetensorsDTypeName` switch and identical byte size in quickformats.DTypeTag.
    // Note: `qs.DType` has no member without a Safetensors name (both old and new mappings
    // are exhaustive switches over all 12 `qs.DType` variants; no fallback exists).
    const expected_dtype_names = [_]struct { dt: qs.DType, name: []const u8 }{
        .{ .dt = .bool_, .name = "BOOL" },
        .{ .dt = .uint8, .name = "U8" },
        .{ .dt = .uint16, .name = "U16" },
        .{ .dt = .uint32, .name = "U32" },
        .{ .dt = .uint64, .name = "U64" },
        .{ .dt = .int8, .name = "I8" },
        .{ .dt = .int16, .name = "I16" },
        .{ .dt = .int32, .name = "I32" },
        .{ .dt = .int64, .name = "I64" },
        .{ .dt = .float16, .name = "F16" },
        .{ .dt = .float32, .name = "F32" },
        .{ .dt = .bfloat16, .name = "BF16" },
    };
    try std.testing.expectEqual(std.enums.values(qs.DType).len, expected_dtype_names.len);
    for (std.enums.values(qs.DType)) |dt| {
        const tag = qs.types.dtypeToTag(dt);
        var matched = false;
        for (expected_dtype_names) |row| {
            if (row.dt == dt) {
                try std.testing.expectEqualStrings(row.name, tag.name());
                matched = true;
                break;
            }
        }
        try std.testing.expect(matched);
        try std.testing.expectEqual(dt.byteSize(), tag.byteSize());
        try std.testing.expectEqual(@as(?qs.DType, dt), quickweights.weights.dtypeTagToDType(tag));
    }

    // Rank > MAX_DIMS is rejected using the shared single-owner bound.
    var sw = qq.SafetensorsWriter.init(std.testing.allocator);
    defer sw.deinit();
    var too_many_dims: [meta.MAX_DIMS + 1]usize = @splat(1);
    const one_byte = [_]u8{0};
    try std.testing.expectError(
        error.InvalidShape,
        sw.addTensor("rank_overflow", "U8", &too_many_dims, &one_byte),
    );
}

test "quickquant converter: refuses 5-D safetensors tensor for GGUF output" {
    const a = std.testing.allocator;
    var sw = qq.SafetensorsWriter.init(a);
    defer sw.deinit();
    const val = [_]f32{1.0};
    try sw.addTensor("w5d", "F32", &.{ 1, 1, 1, 1, 1 }, std.mem.sliceAsBytes(&val));
    const st_bytes = try sw.toBytes(a);
    defer a.free(st_bytes);
    const page = try a.alignedAlloc(u8, .fromByteUnits(std.heap.page_size_min), st_bytes.len);
    defer a.free(page);
    @memcpy(page, st_bytes);
    var sf = try quickweights.SafetensorsFile.parseBuffer(a, page, false);
    defer sf.deinit();
    try std.testing.expectError(
        error.InvalidShape,
        qq.converter.convertSafetensorsToGgufBytes(a, &sf, .fp32, "in5d.safetensors"),
    );
}
