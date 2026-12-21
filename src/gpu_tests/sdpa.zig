//! Scaled dot-product attention parity and determinism (denseSdpaBf16, split-K, ops.sdpa fast_lossless).
//! New tests go in the matching src/gpu_tests/<area>.zig file.

const std = @import("std");
const qs = @import("quicksilver");
const test_operands = @import("qs_test_operands");
const common = @import("common.zig");
const checkOptionalNaxSection = common.checkOptionalNaxSection;

const SdpaRef = struct {
    want: []u16,
    floors: []f32,

    fn deinit(self: SdpaRef, allocator: std.mem.Allocator) void {
        allocator.free(self.want);
        allocator.free(self.floors);
    }
};

/// Independent f64 host reference + analytical per-element BF16 error floors (`denseAttentionFloor`)
/// for 4D GQA SDPA `[B, HQ, SQ, D] x [B, HKV, SK, D] -> [B, HQ, SQ, D]`.
fn computeSdpaRefBf16(
    allocator: std.mem.Allocator,
    q_s: []const u16,
    k_s: []const u16,
    v_s: []const u16,
    B: usize,
    HQ: usize,
    HKV: usize,
    SQ: usize,
    SK: usize,
    D: usize,
    scale: f32,
    is_causal: bool,
    causal_off: u32,
    bf16_weights: bool,
) !SdpaRef {
    const total = B * HQ * SQ * D;
    const out = try allocator.alloc(u16, total);
    errdefer allocator.free(out);
    const floors = try allocator.alloc(f32, total);
    errdefer allocator.free(floors);
    const scores = try allocator.alloc(f64, SK);
    defer allocator.free(scores);
    const gqa = HQ / HKV;
    const scale_f64: f64 = scale;

    for (0..B) |b| {
        for (0..HQ) |hq| {
            const hkv = hq / gqa;
            for (0..SQ) |sq| {
                const max_k = if (is_causal) @min(SK, @as(usize, causal_off) + sq + 1) else SK;
                var m_max: f64 = -std.math.inf(f64);
                var dot_sum_max: f64 = 0.0;
                for (0..max_k) |sk| {
                    var dot: f64 = 0.0;
                    var dot_abs: f64 = 0.0;
                    const q_base = ((b * HQ + hq) * SQ + sq) * D;
                    const k_base = ((b * HKV + hkv) * SK + sk) * D;
                    for (0..D) |di| {
                        const qv: f64 = qs.bf16ToF32(q_s[q_base + di]);
                        const kv: f64 = qs.bf16ToF32(k_s[k_base + di]);
                        dot += qv * kv;
                        dot_abs += @abs(qv * kv);
                    }
                    if (dot_abs > dot_sum_max) dot_sum_max = dot_abs;
                    scores[sk] = dot * scale_f64;
                    if (scores[sk] > m_max) m_max = scores[sk];
                }
                var l_sum: f64 = 0.0;
                for (0..max_k) |sk| {
                    scores[sk] = @exp(scores[sk] - m_max);
                    l_sum += scores[sk];
                }
                const o_base = ((b * HQ + hq) * SQ + sq) * D;
                for (0..D) |di| {
                    var acc: f64 = 0.0;
                    var sum_abs_v: f64 = 0.0;
                    var max_abs_v: f64 = 0.0;
                    for (0..max_k) |sk| {
                        const v_base = ((b * HKV + hkv) * SK + sk) * D;
                        const vv: f64 = qs.bf16ToF32(v_s[v_base + di]);
                        acc += (scores[sk] / l_sum) * vv;
                        const av = @abs(vv);
                        sum_abs_v += av;
                        if (av > max_abs_v) max_abs_v = av;
                    }
                    out[o_base + di] = qs.f32ToBf16(@floatCast(acc));
                    floors[o_base + di] = test_operands.attentionWeightsFloor(
                        max_k,
                        D,
                        scale,
                        dot_sum_max,
                        sum_abs_v,
                        0.0,
                        max_abs_v,
                        bf16_weights,
                    );
                }
            }
        }
    }
    return .{ .want = out, .floors = floors };
}

test "gpu: denseSdpaBf16 (GQA HQ=16, HKV=2, D=256 causal) parity" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();

    var case = try test_operands.Case.init(&ctx, std.testing.allocator, .{ .seed = 0x5d9a_0101 });
    defer case.deinit();

    const d = try case.dims(.{ .B = 3, .HQ = 16, .HKV = 2, .SQ = 5, .SK = 37, .D = 256 });
    const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(d.D)));
    const causal_off: u32 = @intCast(try case.offset("causal_off", 5, d.SK - d.SQ + 1));

    const q = try case.input("q", .bfloat16, &.{ d.B, d.HQ, d.SQ, d.D }, .{
        .layout = test_operands.LayoutSpec.fromContract(qs.ops.dense_sdpa_bf16_contract, .q, .metal),
    });
    const k = try case.input("k", .bfloat16, &.{ d.B, d.HKV, d.SK, d.D }, .{
        .layout = test_operands.LayoutSpec.fromContract(qs.ops.dense_sdpa_bf16_contract, .k, .metal),
    });
    const v = try case.input("v", .bfloat16, &.{ d.B, d.HKV, d.SK, d.D }, .{
        .layout = test_operands.LayoutSpec.fromContract(qs.ops.dense_sdpa_bf16_contract, .v, .metal),
    });
    const o = try case.output("o", .bfloat16, &.{ d.B, d.HQ, d.SQ, d.D }, .{
        .layout = test_operands.LayoutSpec.fromContract(qs.ops.dense_sdpa_bf16_contract, .out, .metal),
    });

    var cb = try ctx.beginCommandBuffer(true);
    var enc = try cb.beginCompute();
    try qs.ops.denseSdpaBf16(ctx.dev, &ctx.pipelines, &enc, q.tensor, k.tensor, v.tensor, o.tensor, scale, true, causal_off);
    enc.end();
    _ = try cb.commitAndWait();

    const ref = try computeSdpaRefBf16(
        std.testing.allocator,
        try q.logical(u16),
        try k.logical(u16),
        try v.logical(u16),
        @intCast(d.B),
        @intCast(d.HQ),
        @intCast(d.HKV),
        @intCast(d.SQ),
        @intCast(d.SK),
        @intCast(d.D),
        scale,
        true,
        causal_off,
        false,
    );
    defer ref.deinit(std.testing.allocator);

    try o.expectBf16Floors(ref.want, ref.floors, test_operands.BF16_1ULP_REL);
    try case.finish();
}

test "gpu: denseSdpaSplitKBf16 parity vs denseSdpaBf16 + strided KV + 0-ULP repeat determinism" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();

    for ([_]struct { causal: bool, seed: u64 }{
        .{ .causal = true, .seed = 0x5d9a_0201 },
        .{ .causal = false, .seed = 0x5d9a_0202 },
    }) |cfg| {
        var case = try test_operands.Case.init(&ctx, std.testing.allocator, .{ .seed = cfg.seed });
        defer case.deinit();

        const d = try case.dims(.{ .B = 3, .HQ = 16, .HKV = 2, .SQ = 5, .SK = 257, .D = 256, .S = 8 });
        const n_splits: u32 = @intCast(d.S);
        const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(d.D)));
        const causal_off: u32 = if (cfg.causal)
            @intCast(try case.offset("causal_off", 17, d.SK - d.SQ + 1))
        else
            0;

        const q = try case.input("q", .bfloat16, &.{ d.B, d.HQ, d.SQ, d.D }, .{
            .layout = test_operands.LayoutSpec.fromContract(qs.ops.dense_sdpa_splitk_bf16_contract, .q, .metal),
        });
        // `denseSdpaSplitKBf16` at D=256 requires 4-element-aligned outer strides (`bfloat4`),
        // so `stride_align = 4` keeps k_ss > D, k_sh > SK*k_ss, and k_sb > HKV*k_sh while honoring alignment.
        const k = try case.input("k", .bfloat16, &.{ d.B, d.HKV, d.SK, d.D }, .{
            .layout = test_operands.LayoutSpec.fromContract(qs.ops.dense_sdpa_splitk_bf16_contract, .k, .metal),
            .stride_align = 4,
        });
        const v = try case.input("v", .bfloat16, &.{ d.B, d.HKV, d.SK, d.D }, .{
            .layout = test_operands.LayoutSpec.fromContract(qs.ops.dense_sdpa_splitk_bf16_contract, .v, .metal),
            .stride_align = 4,
        });
        const pm = try case.scratch("pm", .float32, &.{ d.B, d.HQ, d.SQ, d.S }, .{
            .layout = test_operands.LayoutSpec.fromContract(qs.ops.dense_sdpa_splitk_bf16_contract, .partial_m, .metal),
        });
        const pl = try case.scratch("pl", .float32, &.{ d.B, d.HQ, d.SQ, d.S }, .{
            .layout = test_operands.LayoutSpec.fromContract(qs.ops.dense_sdpa_splitk_bf16_contract, .partial_l, .metal),
        });
        const po = try case.scratch("po", .float32, &.{ d.B, d.HQ, d.SQ, d.S, d.D }, .{
            .layout = test_operands.LayoutSpec.fromContract(qs.ops.dense_sdpa_splitk_bf16_contract, .partial_o, .metal),
        });
        const out_ref = try case.output("out_ref", .bfloat16, &.{ d.B, d.HQ, d.SQ, d.D }, .{
            .layout = test_operands.LayoutSpec.fromContract(qs.ops.dense_sdpa_bf16_contract, .out, .metal),
        });
        const out_sk1 = try case.output("out_sk1", .bfloat16, &.{ d.B, d.HQ, d.SQ, d.D }, .{
            .layout = test_operands.LayoutSpec.fromContract(qs.ops.dense_sdpa_splitk_bf16_contract, .out, .metal),
        });
        const out_sk2 = try case.output("out_sk2", .bfloat16, &.{ d.B, d.HQ, d.SQ, d.D }, .{
            .layout = test_operands.LayoutSpec.fromContract(qs.ops.dense_sdpa_splitk_bf16_contract, .out, .metal),
        });

        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try qs.ops.denseSdpaBf16(ctx.dev, &ctx.pipelines, &enc, q.tensor, k.tensor, v.tensor, out_ref.tensor, scale, cfg.causal, causal_off);
        try qs.ops.denseSdpaSplitKBf16(ctx.dev, &ctx.pipelines, &enc, q.tensor, k.tensor, v.tensor, pm.tensor, pl.tensor, po.tensor, out_sk1.tensor, scale, cfg.causal, causal_off, n_splits);
        try qs.ops.denseSdpaSplitKBf16(ctx.dev, &ctx.pipelines, &enc, q.tensor, k.tensor, v.tensor, pm.tensor, pl.tensor, po.tensor, out_sk2.tensor, scale, cfg.causal, causal_off, n_splits);
        enc.end();
        _ = try cb.commitAndWait();

        // 1. Strict 0-ULP bit-for-bit repeat determinism between split-K runs.
        try out_sk1.expectSameAs(u16, out_sk2);

        // 2. Direct parity against single-stage GPU reference (`denseSdpaBf16`, <= 0.015).
        const ref_s = try out_ref.logical(u16);
        const sk1_s = try out_sk1.logical(u16);
        var max_diff: f32 = 0.0;
        for (ref_s, sk1_s) |rv, sv| {
            const rf = qs.bf16ToF32(rv);
            const sf = qs.bf16ToF32(sv);
            try std.testing.expect(std.math.isFinite(sf));
            max_diff = @max(max_diff, @abs(rf - sf));
        }
        try std.testing.expect(max_diff <= 0.015);

        // 3. Tight per-element analytical floor check against independent CPU f64 reference.
        const ref = try computeSdpaRefBf16(
            std.testing.allocator,
            try q.logical(u16),
            try k.logical(u16),
            try v.logical(u16),
            @intCast(d.B),
            @intCast(d.HQ),
            @intCast(d.HKV),
            @intCast(d.SQ),
            @intCast(d.SK),
            @intCast(d.D),
            scale,
            cfg.causal,
            causal_off,
            false,
        );
        defer ref.deinit(std.testing.allocator);

        try out_ref.expectBf16Floors(ref.want, ref.floors, test_operands.BF16_1ULP_REL);
        try out_sk1.expectBf16Floors(ref.want, ref.floors, test_operands.BF16_1ULP_REL);
        try out_sk2.expectBf16Floors(ref.want, ref.floors, test_operands.BF16_1ULP_REL);
        try case.finish();
    }
}

test "gpu: denseSdpaSplitKBf16 contract rejects single-clause k/v/out mismatches" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();

    var case = try test_operands.Case.init(&ctx, std.testing.allocator, .{ .seed = 0x5d9a_0301 });
    defer case.deinit();

    const d = try case.dims(.{ .B = 3, .HQ = 8, .HKV = 2, .SQ = 5, .SK = 67, .D = 64, .S = 4 });
    const n_splits: u32 = @intCast(d.S);
    const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(d.D)));

    const q = try case.input("q", .bfloat16, &.{ d.B, d.HQ, d.SQ, d.D }, .{
        .layout = test_operands.LayoutSpec.fromContract(qs.ops.dense_sdpa_splitk_bf16_contract, .q, .metal),
    });
    const k = try case.input("k", .bfloat16, &.{ d.B, d.HKV, d.SK, d.D }, .{
        .layout = test_operands.LayoutSpec.fromContract(qs.ops.dense_sdpa_splitk_bf16_contract, .k, .metal),
    });
    const v = try case.input("v", .bfloat16, &.{ d.B, d.HKV, d.SK, d.D }, .{
        .layout = test_operands.LayoutSpec.fromContract(qs.ops.dense_sdpa_splitk_bf16_contract, .v, .metal),
    });
    const out = try case.output("out", .bfloat16, &.{ d.B, d.HQ, d.SQ, d.D }, .{
        .layout = test_operands.LayoutSpec.fromContract(qs.ops.dense_sdpa_splitk_bf16_contract, .out, .metal),
    });
    const pm = try case.scratch("pm", .float32, &.{ d.B, d.HQ, d.SQ, d.S }, .{
        .layout = test_operands.LayoutSpec.fromContract(qs.ops.dense_sdpa_splitk_bf16_contract, .partial_m, .metal),
    });
    const pl = try case.scratch("pl", .float32, &.{ d.B, d.HQ, d.SQ, d.S }, .{
        .layout = test_operands.LayoutSpec.fromContract(qs.ops.dense_sdpa_splitk_bf16_contract, .partial_l, .metal),
    });
    const po = try case.scratch("po", .float32, &.{ d.B, d.HQ, d.SQ, d.S, d.D }, .{
        .layout = test_operands.LayoutSpec.fromContract(qs.ops.dense_sdpa_splitk_bf16_contract, .partial_o, .metal),
    });
    const po_bf16 = try case.scratch("po_bf16", .bfloat16, &.{ d.B, d.HQ, d.SQ, d.S, d.D }, .{
        .layout = test_operands.LayoutSpec.fromContract(qs.ops.dense_sdpa_mlx_2pass_bf16_contract, .partial_o, .metal),
    });

    // Ten single-clause k/v/out shape mismatches on denseSdpaSplitKBf16.
    const k_bad_b = try case.input("k_bad_b", .bfloat16, &.{ d.B + 1, d.HKV, d.SK, d.D }, .{
        .layout = test_operands.LayoutSpec.fromContract(qs.ops.dense_sdpa_splitk_bf16_contract, .k, .metal),
    });
    const k_bad_d = try case.input("k_bad_d", .bfloat16, &.{ d.B, d.HKV, d.SK, @divExact(d.D, 2) }, .{
        .layout = test_operands.LayoutSpec.fromContract(qs.ops.dense_sdpa_splitk_bf16_contract, .k, .metal),
    });
    const v_bad_b = try case.input("v_bad_b", .bfloat16, &.{ d.B + 1, d.HKV, d.SK, d.D }, .{
        .layout = test_operands.LayoutSpec.fromContract(qs.ops.dense_sdpa_splitk_bf16_contract, .v, .metal),
    });
    const v_bad_hkv = try case.input("v_bad_hkv", .bfloat16, &.{ d.B, d.HKV + 2, d.SK, d.D }, .{
        .layout = test_operands.LayoutSpec.fromContract(qs.ops.dense_sdpa_splitk_bf16_contract, .v, .metal),
    });
    const v_bad_sk = try case.input("v_bad_sk", .bfloat16, &.{ d.B, d.HKV, d.SK - 3, d.D }, .{
        .layout = test_operands.LayoutSpec.fromContract(qs.ops.dense_sdpa_splitk_bf16_contract, .v, .metal),
    });
    const v_bad_d = try case.input("v_bad_d", .bfloat16, &.{ d.B, d.HKV, d.SK, @divExact(d.D, 2) }, .{
        .layout = test_operands.LayoutSpec.fromContract(qs.ops.dense_sdpa_splitk_bf16_contract, .v, .metal),
    });
    const o_bad_b = try case.scratch("o_bad_b", .bfloat16, &.{ d.B + 1, d.HQ, d.SQ, d.D }, .{
        .layout = test_operands.LayoutSpec.fromContract(qs.ops.dense_sdpa_splitk_bf16_contract, .out, .metal),
    });
    const o_bad_hq = try case.scratch("o_bad_hq", .bfloat16, &.{ d.B, @divExact(d.HQ, 2), d.SQ, d.D }, .{
        .layout = test_operands.LayoutSpec.fromContract(qs.ops.dense_sdpa_splitk_bf16_contract, .out, .metal),
    });
    const o_bad_sq = try case.scratch("o_bad_sq", .bfloat16, &.{ d.B, d.HQ, d.SQ + 2, d.D }, .{
        .layout = test_operands.LayoutSpec.fromContract(qs.ops.dense_sdpa_splitk_bf16_contract, .out, .metal),
    });
    const o_bad_d = try case.scratch("o_bad_d", .bfloat16, &.{ d.B, d.HQ, d.SQ, @divExact(d.D, 2) }, .{
        .layout = test_operands.LayoutSpec.fromContract(qs.ops.dense_sdpa_splitk_bf16_contract, .out, .metal),
    });

    const shape_cases = [_]struct { kt: qs.Tensor, vt: qs.Tensor, ot: qs.Tensor }{
        .{ .kt = k_bad_b.tensor, .vt = v.tensor, .ot = out.tensor },
        .{ .kt = k_bad_d.tensor, .vt = v.tensor, .ot = out.tensor },
        .{ .kt = k.tensor, .vt = v_bad_b.tensor, .ot = out.tensor },
        .{ .kt = k.tensor, .vt = v_bad_hkv.tensor, .ot = out.tensor },
        .{ .kt = k.tensor, .vt = v_bad_sk.tensor, .ot = out.tensor },
        .{ .kt = k.tensor, .vt = v_bad_d.tensor, .ot = out.tensor },
        .{ .kt = k.tensor, .vt = v.tensor, .ot = o_bad_b.tensor },
        .{ .kt = k.tensor, .vt = v.tensor, .ot = o_bad_hq.tensor },
        .{ .kt = k.tensor, .vt = v.tensor, .ot = o_bad_sq.tensor },
        .{ .kt = k.tensor, .vt = v.tensor, .ot = o_bad_d.tensor },
    };

    for (shape_cases) |sc| {
        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        const res = qs.ops.denseSdpaSplitKBf16(ctx.dev, &ctx.pipelines, &enc, q.tensor, sc.kt, sc.vt, pm.tensor, pl.tensor, po.tensor, sc.ot, scale, false, 0, n_splits);
        enc.end();
        _ = try cb.commitAndWait();
        try std.testing.expectError(qs.Error.InvalidShape, res);
    }

    // Sibling SDPA entry points must refuse single-clause k/v/out mismatches as well.
    {
        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        const r_dense = qs.ops.denseSdpaBf16(ctx.dev, &ctx.pipelines, &enc, q.tensor, k.tensor, v_bad_sk.tensor, out.tensor, scale, false, 0);
        const r_2pass = qs.ops.denseSdpaMlx2PassBf16(ctx.dev, &ctx.pipelines, &enc, q.tensor, k.tensor, v.tensor, po_bf16.tensor, pm.tensor, pl.tensor, o_bad_sq.tensor, scale, false, 0, n_splits);
        const r_prefill = qs.ops.flashSdpaPrefillBf16(ctx.dev, &ctx.pipelines, &enc, q.tensor, k_bad_d.tensor, v.tensor, out.tensor, scale, false, 0);
        enc.end();
        _ = try cb.commitAndWait();
        try std.testing.expectError(qs.Error.InvalidShape, r_dense);
        try std.testing.expectError(qs.Error.InvalidShape, r_2pass);
        try std.testing.expectError(qs.Error.InvalidShape, r_prefill);
    }

    // Single-clause dtype and layout mismatches on k/v/out.
    const k_f32 = try case.input("k_f32", .float32, &.{ d.B, d.HKV, d.SK, d.D }, .{});
    const v_f32 = try case.input("v_f32", .float32, &.{ d.B, d.HKV, d.SK, d.D }, .{});
    const o_f32 = try case.scratch("o_f32", .float32, &.{ d.B, d.HQ, d.SQ, d.D }, .{});
    var k_bad_stride = k.tensor;
    k_bad_stride.strides[3] = 2;
    const o_strided = try case.scratch("o_strided", .bfloat16, &.{ d.B, d.HQ, d.SQ, d.D }, .{
        .layout = .default_inner_unit,
    });
    {
        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        const r_kd = qs.ops.denseSdpaSplitKBf16(ctx.dev, &ctx.pipelines, &enc, q.tensor, k_f32.tensor, v.tensor, pm.tensor, pl.tensor, po.tensor, out.tensor, scale, false, 0, n_splits);
        const r_vd = qs.ops.denseSdpaSplitKBf16(ctx.dev, &ctx.pipelines, &enc, q.tensor, k.tensor, v_f32.tensor, pm.tensor, pl.tensor, po.tensor, out.tensor, scale, false, 0, n_splits);
        const r_od = qs.ops.denseSdpaSplitKBf16(ctx.dev, &ctx.pipelines, &enc, q.tensor, k.tensor, v.tensor, pm.tensor, pl.tensor, po.tensor, o_f32.tensor, scale, false, 0, n_splits);
        const r_ks = qs.ops.denseSdpaSplitKBf16(ctx.dev, &ctx.pipelines, &enc, q.tensor, k_bad_stride, v.tensor, pm.tensor, pl.tensor, po.tensor, out.tensor, scale, false, 0, n_splits);
        const r_os = qs.ops.denseSdpaSplitKBf16(ctx.dev, &ctx.pipelines, &enc, q.tensor, k.tensor, v.tensor, pm.tensor, pl.tensor, po.tensor, o_strided.tensor, scale, false, 0, n_splits);
        enc.end();
        _ = try cb.commitAndWait();
        try std.testing.expectError(qs.Error.InvalidDType, r_kd);
        try std.testing.expectError(qs.Error.InvalidDType, r_vd);
        try std.testing.expectError(qs.Error.InvalidDType, r_od);
        try std.testing.expectError(qs.Error.InvalidShape, r_ks);
        try std.testing.expectError(qs.Error.InvalidShape, r_os);
    }

    // Valid control succeeds cleanly and matches CPU f64 reference within analytical BF16 floor.
    {
        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try qs.ops.denseSdpaSplitKBf16(ctx.dev, &ctx.pipelines, &enc, q.tensor, k.tensor, v.tensor, pm.tensor, pl.tensor, po.tensor, out.tensor, scale, false, 0, n_splits);
        enc.end();
        _ = try cb.commitAndWait();
    }
    const ref = try computeSdpaRefBf16(
        std.testing.allocator,
        try q.logical(u16),
        try k.logical(u16),
        try v.logical(u16),
        @intCast(d.B),
        @intCast(d.HQ),
        @intCast(d.HKV),
        @intCast(d.SQ),
        @intCast(d.SK),
        @intCast(d.D),
        scale,
        false,
        0,
        false,
    );
    defer ref.deinit(std.testing.allocator);
    try out.expectBf16Floors(ref.want, ref.floors, test_operands.BF16_1ULP_REL);
    try case.finish();
}

test "gpu: denseSdpaSplitKBf16 contract rejects undersized/wrong-dtype/strided partials without sentinel overwrite" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();

    var case = try test_operands.Case.init(&ctx, std.testing.allocator, .{ .seed = 0x5d9a_0401 });
    defer case.deinit();

    const d = try case.dims(.{ .B = 3, .HQ = 6, .HKV = 2, .SQ = 5, .SK = 67, .D = 64, .S = 4 });
    const n_splits: u32 = @intCast(d.S);
    const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(d.D)));
    const PAD = test_operands.OUTPUT_PAD_BYTE;

    const q = try case.input("q", .bfloat16, &.{ d.B, d.HQ, d.SQ, d.D }, .{
        .layout = test_operands.LayoutSpec.fromContract(qs.ops.dense_sdpa_splitk_bf16_contract, .q, .metal),
    });
    const k = try case.input("k", .bfloat16, &.{ d.B, d.HKV, d.SK, d.D }, .{
        .layout = test_operands.LayoutSpec.fromContract(qs.ops.dense_sdpa_splitk_bf16_contract, .k, .metal),
    });
    const v = try case.input("v", .bfloat16, &.{ d.B, d.HKV, d.SK, d.D }, .{
        .layout = test_operands.LayoutSpec.fromContract(qs.ops.dense_sdpa_splitk_bf16_contract, .v, .metal),
    });
    const out = try case.output("out", .bfloat16, &.{ d.B, d.HQ, d.SQ, d.D }, .{
        .layout = test_operands.LayoutSpec.fromContract(qs.ops.dense_sdpa_splitk_bf16_contract, .out, .metal),
    });

    const ml_full_elems: usize = @intCast(d.B * d.HQ * d.SQ * d.S);
    const pm_valid = try case.scratch("pm", .float32, &.{ d.B, d.HQ, d.SQ, d.S }, .{
        .layout = test_operands.LayoutSpec.fromContract(qs.ops.dense_sdpa_splitk_bf16_contract, .partial_m, .metal),
    });
    const pl_valid = try case.scratch("pl", .float32, &.{ d.B, d.HQ, d.SQ, d.S }, .{
        .layout = test_operands.LayoutSpec.fromContract(qs.ops.dense_sdpa_splitk_bf16_contract, .partial_l, .metal),
    });
    const po_valid = try case.scratch("po", .float32, &.{ d.B, d.HQ, d.SQ, d.S, d.D }, .{
        .layout = test_operands.LayoutSpec.fromContract(qs.ops.dense_sdpa_splitk_bf16_contract, .partial_o, .metal),
    });

    // 1. partial_o one split short: must be refused and leave every sentinel byte untouched.
    {
        var po_short = po_valid.tensor;
        const short_s: i64 = @intCast(d.S - 1);
        po_short.shape[3] = d.S - 1;
        po_short.strides[4] = 1;
        po_short.strides[3] = d.D;
        po_short.strides[2] = short_s * d.D;
        po_short.strides[1] = @as(i64, d.SQ) * po_short.strides[2];
        po_short.strides[0] = @as(i64, d.HQ) * po_short.strides[1];

        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        const res = qs.ops.denseSdpaSplitKBf16(ctx.dev, &ctx.pipelines, &enc, q.tensor, k.tensor, v.tensor, pm_valid.tensor, pl_valid.tensor, po_short, out.tensor, scale, false, 0, n_splits);
        enc.end();
        _ = try cb.commitAndWait();
        try std.testing.expectError(qs.Error.InvalidShape, res);
        for (po_valid.rawBytes()) |b| try std.testing.expectEqual(PAD, b);
    }

    // 2. partial_m and partial_l undersized by one element: refused, sentinel bytes untouched.
    {
        var ml_short = pm_valid.tensor;
        ml_short.ndim = 1;
        ml_short.shape = @splat(0);
        ml_short.strides = @splat(0);
        ml_short.shape[0] = @intCast(ml_full_elems - 1);
        ml_short.strides[0] = 1;

        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        const r_pm = qs.ops.denseSdpaSplitKBf16(ctx.dev, &ctx.pipelines, &enc, q.tensor, k.tensor, v.tensor, ml_short, pl_valid.tensor, po_valid.tensor, out.tensor, scale, false, 0, n_splits);
        const r_pl = qs.ops.denseSdpaSplitKBf16(ctx.dev, &ctx.pipelines, &enc, q.tensor, k.tensor, v.tensor, pm_valid.tensor, ml_short, po_valid.tensor, out.tensor, scale, false, 0, n_splits);
        enc.end();
        _ = try cb.commitAndWait();
        try std.testing.expectError(qs.Error.InvalidShape, r_pm);
        try std.testing.expectError(qs.Error.InvalidShape, r_pl);
        for (pm_valid.rawBytes()) |b| try std.testing.expectEqual(PAD, b);
        for (pl_valid.rawBytes()) |b| try std.testing.expectEqual(PAD, b);
        for (po_valid.rawBytes()) |b| try std.testing.expectEqual(PAD, b);
    }

    // 3. Wrong dtype on partial_o / partial_m / partial_l -> InvalidDType, sentinel untouched.
    const po_bf16 = try case.scratch("po_bf16", .bfloat16, &.{ d.B, d.HQ, d.SQ, d.S, d.D }, .{
        .layout = test_operands.LayoutSpec.fromContract(qs.ops.dense_sdpa_splitk_bf16_contract, .partial_o, .metal),
    });
    const pm_bf16 = try case.scratch("pm_bf16", .bfloat16, &.{ d.B, d.HQ, d.SQ, d.S }, .{
        .layout = test_operands.LayoutSpec.fromContract(qs.ops.dense_sdpa_splitk_bf16_contract, .partial_m, .metal),
    });
    const pl_bf16 = try case.scratch("pl_bf16", .bfloat16, &.{ d.B, d.HQ, d.SQ, d.S }, .{
        .layout = test_operands.LayoutSpec.fromContract(qs.ops.dense_sdpa_splitk_bf16_contract, .partial_l, .metal),
    });
    {
        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        const r_po = qs.ops.denseSdpaSplitKBf16(ctx.dev, &ctx.pipelines, &enc, q.tensor, k.tensor, v.tensor, pm_valid.tensor, pl_valid.tensor, po_bf16.tensor, out.tensor, scale, false, 0, n_splits);
        const r_pm = qs.ops.denseSdpaSplitKBf16(ctx.dev, &ctx.pipelines, &enc, q.tensor, k.tensor, v.tensor, pm_bf16.tensor, pl_valid.tensor, po_valid.tensor, out.tensor, scale, false, 0, n_splits);
        const r_pl = qs.ops.denseSdpaSplitKBf16(ctx.dev, &ctx.pipelines, &enc, q.tensor, k.tensor, v.tensor, pm_valid.tensor, pl_bf16.tensor, po_valid.tensor, out.tensor, scale, false, 0, n_splits);
        enc.end();
        _ = try cb.commitAndWait();
        try std.testing.expectError(qs.Error.InvalidDType, r_po);
        try std.testing.expectError(qs.Error.InvalidDType, r_pm);
        try std.testing.expectError(qs.Error.InvalidDType, r_pl);
        for (po_valid.rawBytes()) |b| try std.testing.expectEqual(PAD, b);
    }

    // 4. Non-contiguous partial_o / partial_m / partial_l -> InvalidShape, sentinel untouched.
    var po_strided = po_valid.tensor;
    po_strided.strides[3] = d.D * 2;
    var pm_strided = pm_valid.tensor;
    pm_strided.strides[3] = 2;
    var pl_strided = pl_valid.tensor;
    pl_strided.strides[3] = 2;
    {
        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        const r_po = qs.ops.denseSdpaSplitKBf16(ctx.dev, &ctx.pipelines, &enc, q.tensor, k.tensor, v.tensor, pm_valid.tensor, pl_valid.tensor, po_strided, out.tensor, scale, false, 0, n_splits);
        const r_pm = qs.ops.denseSdpaSplitKBf16(ctx.dev, &ctx.pipelines, &enc, q.tensor, k.tensor, v.tensor, pm_strided, pl_valid.tensor, po_valid.tensor, out.tensor, scale, false, 0, n_splits);
        const r_pl = qs.ops.denseSdpaSplitKBf16(ctx.dev, &ctx.pipelines, &enc, q.tensor, k.tensor, v.tensor, pm_valid.tensor, pl_strided, po_valid.tensor, out.tensor, scale, false, 0, n_splits);
        enc.end();
        _ = try cb.commitAndWait();
        try std.testing.expectError(qs.Error.InvalidShape, r_po);
        try std.testing.expectError(qs.Error.InvalidShape, r_pm);
        try std.testing.expectError(qs.Error.InvalidShape, r_pl);
        for (po_valid.rawBytes()) |b| try std.testing.expectEqual(PAD, b);
    }

    // 5. Valid control: full-sized partials leave leading/trailing sentinel pads intact (checked by `case.finish()`)
    //    and `out` matches the independent f64 CPU reference over padded non-uniform GQA Q/K/V.
    {
        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try qs.ops.denseSdpaSplitKBf16(ctx.dev, &ctx.pipelines, &enc, q.tensor, k.tensor, v.tensor, pm_valid.tensor, pl_valid.tensor, po_valid.tensor, out.tensor, scale, false, 0, n_splits);
        enc.end();
        _ = try cb.commitAndWait();
    }
    const ref = try computeSdpaRefBf16(
        std.testing.allocator,
        try q.logical(u16),
        try k.logical(u16),
        try v.logical(u16),
        @intCast(d.B),
        @intCast(d.HQ),
        @intCast(d.HKV),
        @intCast(d.SQ),
        @intCast(d.SK),
        @intCast(d.D),
        scale,
        false,
        0,
        false,
    );
    defer ref.deinit(std.testing.allocator);
    try out.expectBf16Floors(ref.want, ref.floors, test_operands.BF16_1ULP_REL);
    try case.finish();
}

test "gpu: Wave 5 denseSdpaBf16 (B=1, HQ=16, HKV=2, SQ=15, SK=15, D=256 causal) MathOrder fast_lossless & mlx parity + 0-ULP determinism" {
    defer qs.types.setMathOrder(null);

    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();

    var case = try test_operands.Case.init(&ctx, std.testing.allocator, .{ .seed = 0x5d9a_0501 });
    defer case.deinit();

    const d = try case.dims(.{ .B = 3, .HQ = 16, .HKV = 2, .SQ = 15, .SK = 29, .D = 256 });
    const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(d.D)));
    const causal_off: u32 = @intCast(try case.offset("causal_off", 3, d.SK - d.SQ + 1));

    const q = try case.input("q", .bfloat16, &.{ d.B, d.HQ, d.SQ, d.D }, .{
        .layout = test_operands.LayoutSpec.fromContract(qs.ops.dense_sdpa_bf16_contract, .q, .metal),
    });
    const k = try case.input("k", .bfloat16, &.{ d.B, d.HKV, d.SK, d.D }, .{
        .layout = test_operands.LayoutSpec.fromContract(qs.ops.dense_sdpa_bf16_contract, .k, .metal),
    });
    const v = try case.input("v", .bfloat16, &.{ d.B, d.HKV, d.SK, d.D }, .{
        .layout = test_operands.LayoutSpec.fromContract(qs.ops.dense_sdpa_bf16_contract, .v, .metal),
    });
    const o1 = try case.output("o1", .bfloat16, &.{ d.B, d.HQ, d.SQ, d.D }, .{
        .layout = test_operands.LayoutSpec.fromContract(qs.ops.dense_sdpa_bf16_contract, .out, .metal),
    });
    const o2 = try case.output("o2", .bfloat16, &.{ d.B, d.HQ, d.SQ, d.D }, .{
        .layout = test_operands.LayoutSpec.fromContract(qs.ops.dense_sdpa_bf16_contract, .out, .metal),
    });

    const ref = try computeSdpaRefBf16(
        std.testing.allocator,
        try q.logical(u16),
        try k.logical(u16),
        try v.logical(u16),
        @intCast(d.B),
        @intCast(d.HQ),
        @intCast(d.HKV),
        @intCast(d.SQ),
        @intCast(d.SK),
        @intCast(d.D),
        scale,
        true,
        causal_off,
        false,
    );
    defer ref.deinit(std.testing.allocator);

    for ([_]qs.types.MathOrder{ .fast_lossless, .mlx }) |ord| {
        qs.types.setMathOrder(ord);
        try std.testing.expectEqual(ord, try qs.types.getMathOrder());

        inline for (.{ o1, o2 }) |dst| {
            var cb = try ctx.beginCommandBuffer(true);
            var enc = try cb.beginCompute();
            try qs.ops.denseSdpaBf16(ctx.dev, &ctx.pipelines, &enc, q.tensor, k.tensor, v.tensor, dst.tensor, scale, true, causal_off);
            enc.end();
            _ = try cb.commitAndWait();
        }

        try o1.expectSameAs(u16, o2);
        try o1.expectBf16Floors(ref.want, ref.floors, test_operands.BF16_1ULP_REL);
        try o2.expectBf16Floors(ref.want, ref.floors, test_operands.BF16_1ULP_REL);
    }
    try case.finish();
}

test "gpu: #568 ops.sdpa fast_lossless decode & prefill bit-exact vs MathOrder.mlx" {
    defer qs.types.setMathOrder(null);

    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();

    // 1. Decode (SQ=1, B=3, HQ=16, HKV=2, SK in {67, 512}, D=256): non-causal and causal with non-trivial offset,
    //    covering both short-SK and long-SK (SK=512) decode branches against the independent CPU f64 reference.
    for ([_]struct { sk: i32, seed: u64 }{
        .{ .sk = 67, .seed = 0x0568_0101 },
        .{ .sk = 512, .seed = 0x0568_0102 },
    }) |dc| {
        var case = try test_operands.Case.init(&ctx, std.testing.allocator, .{ .seed = dc.seed });
        defer case.deinit();

        const d = try case.dimsAllow(.{ .B = 3, .HQ = 16, .HKV = 2, .SQ = 1, .SK = dc.sk, .D = 256 }, .{ .one = &.{.SQ} });
        const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(d.D)));
        const causal_off: u32 = @intCast(try case.offset("causal_off", 11, d.SK - 10));

        const q = try case.input("q", .bfloat16, &.{ d.B, d.HQ, d.SQ, d.D }, .{
            .layout = test_operands.LayoutSpec.fromContract(qs.ops.dense_sdpa_bf16_contract, .q, .metal),
        });
        const k = try case.input("k", .bfloat16, &.{ d.B, d.HKV, d.SK, d.D }, .{
            .layout = test_operands.LayoutSpec.fromContract(qs.ops.dense_sdpa_bf16_contract, .k, .metal),
        });
        const v = try case.input("v", .bfloat16, &.{ d.B, d.HKV, d.SK, d.D }, .{
            .layout = test_operands.LayoutSpec.fromContract(qs.ops.dense_sdpa_bf16_contract, .v, .metal),
        });
        const o_fast = try case.output("o_fast", .bfloat16, &.{ d.B, d.HQ, d.SQ, d.D }, .{
            .layout = test_operands.LayoutSpec.fromContract(qs.ops.dense_sdpa_bf16_contract, .out, .metal),
        });
        const o_mlx = try case.output("o_mlx", .bfloat16, &.{ d.B, d.HQ, d.SQ, d.D }, .{
            .layout = test_operands.LayoutSpec.fromContract(qs.ops.dense_sdpa_bf16_contract, .out, .metal),
        });

        for ([_]struct { causal: bool, off: u32 }{
            .{ .causal = false, .off = 0 },
            .{ .causal = true, .off = causal_off },
        }) |cs| {
            qs.types.setMathOrder(.fast_lossless);
            {
                var cb = try ctx.beginCommandBuffer(true);
                var enc = try cb.beginCompute();
                try qs.ops.sdpa(ctx.dev, &ctx.pipelines, &enc, q.tensor, k.tensor, v.tensor, o_fast.tensor, scale, cs.causal, cs.off);
                enc.end();
                _ = try cb.commitAndWait();
            }
            qs.types.setMathOrder(.mlx);
            {
                var cb = try ctx.beginCommandBuffer(true);
                var enc = try cb.beginCompute();
                try qs.ops.sdpa(ctx.dev, &ctx.pipelines, &enc, q.tensor, k.tensor, v.tensor, o_mlx.tensor, scale, cs.causal, cs.off);
                enc.end();
                _ = try cb.commitAndWait();
            }
            try o_fast.expectSameAs(u16, o_mlx);
            const ref = try computeSdpaRefBf16(
                std.testing.allocator,
                try q.logical(u16),
                try k.logical(u16),
                try v.logical(u16),
                @intCast(d.B),
                @intCast(d.HQ),
                @intCast(d.HKV),
                @intCast(d.SQ),
                @intCast(d.SK),
                @intCast(d.D),
                scale,
                cs.causal,
                cs.off,
                false,
            );
            defer ref.deinit(std.testing.allocator);
            try o_fast.expectBf16Floors(ref.want, ref.floors, test_operands.BF16_1ULP_REL);
            try o_mlx.expectBf16Floors(ref.want, ref.floors, test_operands.BF16_1ULP_REL);
        }
        try case.finish();
    }

    // 2. NAX prefill (D in {64, 128, 256}, aligned and unaligned SQ/SK, plus long multi-Q-tile
    //    SQ=260 / SK=268 with GQA ratio 8 HQ=16 / HKV=2 for the D=256 dsplit schedule):
    //    native `ops.sdpa` / `ops.flashSdpaPrefillBf16` matches `mlx_nax_sdpa.fullSdpaMlxNax`
    //    bit-for-bit under the same `MathOrder`, AND matches the independent CPU f64 reference.
    if (try checkOptionalNaxSection(ctx.dev.info, "#568 ops.sdpa NAX prefill")) {
        for ([_]struct { b: i32, hkv: i32, sq: i32, sk: i32, d: i32, seed: u64 }{
            .{ .b = 2, .hkv = 4, .sq = 67, .sk = 131, .d = 256, .seed = 0x0568_0201 },
            .{ .b = 2, .hkv = 4, .sq = 37, .sk = 53, .d = 256, .seed = 0x0568_0202 },
            .{ .b = 2, .hkv = 4, .sq = 32, .sk = 67, .d = 128, .seed = 0x0568_0203 },
            .{ .b = 2, .hkv = 4, .sq = 32, .sk = 67, .d = 64, .seed = 0x0568_0204 },
            .{ .b = 3, .hkv = 2, .sq = 260, .sk = 268, .d = 256, .seed = 0x0568_0205 },
        }) |cs| {
            var case = try test_operands.Case.init(&ctx, std.testing.allocator, .{ .seed = cs.seed });
            defer case.deinit();

            const d = try case.dims(.{ .B = cs.b, .HQ = 16, .HKV = cs.hkv, .SQ = cs.sq, .SK = cs.sk, .D = cs.d });
            const off: u32 = @intCast(d.SK - d.SQ);
            const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(d.D)));

            const q = try case.input("q", .bfloat16, &.{ d.B, d.HQ, d.SQ, d.D }, .{
                .layout = test_operands.LayoutSpec.fromContract(qs.ops.flash_sdpa_prefill_bf16_contract, .q, .metal_nax),
            });
            const k = try case.input("k", .bfloat16, &.{ d.B, d.HKV, d.SK, d.D }, .{
                .layout = test_operands.LayoutSpec.fromContract(qs.ops.flash_sdpa_prefill_bf16_contract, .k, .metal_nax),
            });
            const v = try case.input("v", .bfloat16, &.{ d.B, d.HKV, d.SK, d.D }, .{
                .layout = test_operands.LayoutSpec.fromContract(qs.ops.flash_sdpa_prefill_bf16_contract, .v, .metal_nax),
            });
            const o_native = try case.output("o_native", .bfloat16, &.{ d.B, d.HQ, d.SQ, d.D }, .{
                .layout = test_operands.LayoutSpec.fromContract(qs.ops.flash_sdpa_prefill_bf16_contract, .out, .metal_nax),
            });
            const o_ref = try case.output("o_ref", .bfloat16, &.{ d.B, d.HQ, d.SQ, d.D }, .{
                .layout = test_operands.LayoutSpec.fromContract(qs.ops.flash_sdpa_prefill_bf16_contract, .out, .metal_nax),
            });

            const ref = try computeSdpaRefBf16(
                std.testing.allocator,
                try q.logical(u16),
                try k.logical(u16),
                try v.logical(u16),
                @intCast(d.B),
                @intCast(d.HQ),
                @intCast(d.HKV),
                @intCast(d.SQ),
                @intCast(d.SK),
                @intCast(d.D),
                scale,
                true,
                off,
                true,
            );
            defer ref.deinit(std.testing.allocator);

            for ([_]qs.types.MathOrder{ .fast_lossless, .mlx }) |ord| {
                qs.types.setMathOrder(ord);
                {
                    var cb = try ctx.beginCommandBuffer(true);
                    var enc = try cb.beginCompute();
                    try qs.ops.flashSdpaPrefillBf16(ctx.dev, &ctx.pipelines, &enc, q.tensor, k.tensor, v.tensor, o_native.tensor, scale, true, off);
                    enc.end();
                    _ = try cb.commitAndWait();
                }
                {
                    var cb = try ctx.beginCommandBuffer(true);
                    var enc = try cb.beginCompute();
                    try qs.mlx_nax_sdpa.fullSdpaMlxNax(ctx.dev, &ctx.pipelines, &enc, q.tensor, k.tensor, v.tensor, o_ref.tensor, scale, true);
                    enc.end();
                    _ = try cb.commitAndWait();
                }
                try o_native.expectSameAs(u16, o_ref);
                try o_native.expectBf16Floors(ref.want, ref.floors, test_operands.BF16_2ULP_REL);
                try o_ref.expectBf16Floors(ref.want, ref.floors, test_operands.BF16_2ULP_REL);
            }

            // Also verify `ops.sdpa` routes `SQ >= 16` under `.fast_lossless` identically to `fullSdpaMlxNax`.
            qs.types.setMathOrder(.fast_lossless);
            {
                var cb = try ctx.beginCommandBuffer(true);
                var enc = try cb.beginCompute();
                try qs.ops.sdpa(ctx.dev, &ctx.pipelines, &enc, q.tensor, k.tensor, v.tensor, o_native.tensor, scale, true, off);
                enc.end();
                _ = try cb.commitAndWait();
            }
            {
                var cb = try ctx.beginCommandBuffer(true);
                var enc = try cb.beginCompute();
                try qs.mlx_nax_sdpa.fullSdpaMlxNax(ctx.dev, &ctx.pipelines, &enc, q.tensor, k.tensor, v.tensor, o_ref.tensor, scale, true);
                enc.end();
                _ = try cb.commitAndWait();
            }
            try o_native.expectSameAs(u16, o_ref);
            try o_native.expectBf16Floors(ref.want, ref.floors, test_operands.BF16_2ULP_REL);
            try case.finish();
        }

        // 2b. Explicit non-(SK - SQ) causal_offset proof:
        //     SK=136, SQ=32, causal_offset=40 (!= SK - SQ = 104) across D in {64, 128, 256}.
        //     Keys past offset + SQ = 72 are fully masked, so `flashSdpaPrefillBf16` on SK=136
        //     with offset=40 must match `fullSdpaMlxNax` on K/V sliced to the first 72 keys bit for bit.
        for ([_]struct { dim: i32, seed: u64 }{
            .{ .dim = 64, .seed = 0x0568_0301 },
            .{ .dim = 128, .seed = 0x0568_0302 },
            .{ .dim = 256, .seed = 0x0568_0303 },
        }) |cs| {
            var case = try test_operands.Case.init(&ctx, std.testing.allocator, .{ .seed = cs.seed });
            defer case.deinit();

            const d = try case.dims(.{ .B = 2, .HQ = 16, .HKV = 4, .SQ = 32, .SK = 136, .D = cs.dim });
            const off: u32 = 40;
            const sk_slice: i32 = @as(i32, @intCast(off)) + d.SQ; // 72
            const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(d.D)));

            const q = try case.input("q", .bfloat16, &.{ d.B, d.HQ, d.SQ, d.D }, .{
                .layout = test_operands.LayoutSpec.fromContract(qs.ops.flash_sdpa_prefill_bf16_contract, .q, .metal_nax),
            });
            const k_full = try case.input("k_full", .bfloat16, &.{ d.B, d.HKV, d.SK, d.D }, .{
                .layout = test_operands.LayoutSpec.fromContract(qs.ops.flash_sdpa_prefill_bf16_contract, .k, .metal_nax),
            });
            const v_full = try case.input("v_full", .bfloat16, &.{ d.B, d.HKV, d.SK, d.D }, .{
                .layout = test_operands.LayoutSpec.fromContract(qs.ops.flash_sdpa_prefill_bf16_contract, .v, .metal_nax),
            });

            // Build padded 72-key prefix operands from `k_full` / `v_full` logical slices.
            const b_u: usize = @intCast(d.B);
            const hkv_u: usize = @intCast(d.HKV);
            const sk_full_u: usize = @intCast(d.SK);
            const sk_slice_u: usize = @intCast(sk_slice);
            const d_u: usize = @intCast(d.D);
            const kf_s = try k_full.logical(u16);
            const vf_s = try v_full.logical(u16);
            const k72_host = try std.testing.allocator.alloc(u16, b_u * hkv_u * sk_slice_u * d_u);
            defer std.testing.allocator.free(k72_host);
            const v72_host = try std.testing.allocator.alloc(u16, b_u * hkv_u * sk_slice_u * d_u);
            defer std.testing.allocator.free(v72_host);
            for (0..b_u * hkv_u) |bh| {
                const src_off = bh * sk_full_u * d_u;
                const dst_off = bh * sk_slice_u * d_u;
                const len = sk_slice_u * d_u;
                @memcpy(k72_host[dst_off .. dst_off + len], kf_s[src_off .. src_off + len]);
                @memcpy(v72_host[dst_off .. dst_off + len], vf_s[src_off .. src_off + len]);
            }
            const k_72 = try case.input("k_72", .bfloat16, &.{ d.B, d.HKV, sk_slice, d.D }, .{
                .layout = test_operands.LayoutSpec.fromContract(qs.ops.flash_sdpa_prefill_bf16_contract, .k, .metal_nax),
                .set = .{ .literal_u16 = k72_host },
            });
            const v_72 = try case.input("v_72", .bfloat16, &.{ d.B, d.HKV, sk_slice, d.D }, .{
                .layout = test_operands.LayoutSpec.fromContract(qs.ops.flash_sdpa_prefill_bf16_contract, .v, .metal_nax),
                .set = .{ .literal_u16 = v72_host },
            });

            const o_off40 = try case.output("o_off40", .bfloat16, &.{ d.B, d.HQ, d.SQ, d.D }, .{
                .layout = test_operands.LayoutSpec.fromContract(qs.ops.flash_sdpa_prefill_bf16_contract, .out, .metal_nax),
            });
            const o_ref72 = try case.output("o_ref72", .bfloat16, &.{ d.B, d.HQ, d.SQ, d.D }, .{
                .layout = test_operands.LayoutSpec.fromContract(qs.ops.flash_sdpa_prefill_bf16_contract, .out, .metal_nax),
            });
            const o_off104 = try case.output("o_off104", .bfloat16, &.{ d.B, d.HQ, d.SQ, d.D }, .{
                .layout = test_operands.LayoutSpec.fromContract(qs.ops.flash_sdpa_prefill_bf16_contract, .out, .metal_nax),
            });

            const ref40 = try computeSdpaRefBf16(
                std.testing.allocator,
                try q.logical(u16),
                kf_s,
                vf_s,
                b_u,
                @intCast(d.HQ),
                hkv_u,
                @intCast(d.SQ),
                sk_full_u,
                d_u,
                scale,
                true,
                off,
                true,
            );
            defer ref40.deinit(std.testing.allocator);

            for ([_]qs.types.MathOrder{ .fast_lossless, .mlx }) |ord| {
                qs.types.setMathOrder(ord);
                {
                    var cb = try ctx.beginCommandBuffer(true);
                    var enc = try cb.beginCompute();
                    try qs.ops.flashSdpaPrefillBf16(ctx.dev, &ctx.pipelines, &enc, q.tensor, k_full.tensor, v_full.tensor, o_off40.tensor, scale, true, off);
                    enc.end();
                    _ = try cb.commitAndWait();
                }
                {
                    var cb = try ctx.beginCommandBuffer(true);
                    var enc = try cb.beginCompute();
                    try qs.mlx_nax_sdpa.fullSdpaMlxNax(ctx.dev, &ctx.pipelines, &enc, q.tensor, k_72.tensor, v_72.tensor, o_ref72.tensor, scale, true);
                    enc.end();
                    _ = try cb.commitAndWait();
                }
                try o_off40.expectSameAs(u16, o_ref72);
                try o_off40.expectBf16Floors(ref40.want, ref40.floors, test_operands.BF16_2ULP_REL);
                try o_ref72.expectBf16Floors(ref40.want, ref40.floors, test_operands.BF16_2ULP_REL);
            }

            // Negative sensitivity check: using SK - SQ = 104 must differ from offset = 40 and match its own CPU ref.
            const right_off: u32 = @intCast(d.SK - d.SQ);
            qs.types.setMathOrder(.fast_lossless);
            {
                var cb = try ctx.beginCommandBuffer(true);
                var enc = try cb.beginCompute();
                try qs.ops.flashSdpaPrefillBf16(ctx.dev, &ctx.pipelines, &enc, q.tensor, k_full.tensor, v_full.tensor, o_off104.tensor, scale, true, right_off);
                enc.end();
                _ = try cb.commitAndWait();
            }
            const ref104 = try computeSdpaRefBf16(
                std.testing.allocator,
                try q.logical(u16),
                kf_s,
                vf_s,
                b_u,
                @intCast(d.HQ),
                hkv_u,
                @intCast(d.SQ),
                sk_full_u,
                d_u,
                scale,
                true,
                right_off,
                true,
            );
            defer ref104.deinit(std.testing.allocator);
            try o_off104.expectBf16Floors(ref104.want, ref104.floors, test_operands.BF16_2ULP_REL);
            try std.testing.expect(!std.mem.eql(u16, try o_off40.logical(u16), try o_off104.logical(u16)));
            try case.finish();
        }
    }

    // 3. Portable fallback for non-{64,128,256} D=96 prefill (B=3, HQ=6, HKV=2, SQ=19, SK=31 causal).
    {
        var case = try test_operands.Case.init(&ctx, std.testing.allocator, .{ .seed = 0x0568_0401 });
        defer case.deinit();

        const d = try case.dims(.{ .B = 3, .HQ = 6, .HKV = 2, .SQ = 19, .SK = 31, .D = 96 });
        const causal_off: u32 = @intCast(try case.offset("causal_off", 3, d.SK - d.SQ + 1));
        const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(d.D)));

        const q = try case.input("q", .bfloat16, &.{ d.B, d.HQ, d.SQ, d.D }, .{
            .layout = test_operands.LayoutSpec.fromContract(qs.ops.flash_sdpa_prefill_bf16_contract, .q, .metal_portable),
        });
        const k = try case.input("k", .bfloat16, &.{ d.B, d.HKV, d.SK, d.D }, .{
            .layout = test_operands.LayoutSpec.fromContract(qs.ops.flash_sdpa_prefill_bf16_contract, .k, .metal_portable),
        });
        const v = try case.input("v", .bfloat16, &.{ d.B, d.HKV, d.SK, d.D }, .{
            .layout = test_operands.LayoutSpec.fromContract(qs.ops.flash_sdpa_prefill_bf16_contract, .v, .metal_portable),
        });
        const o = try case.output("o", .bfloat16, &.{ d.B, d.HQ, d.SQ, d.D }, .{
            .layout = test_operands.LayoutSpec.fromContract(qs.ops.flash_sdpa_prefill_bf16_contract, .out, .metal_portable),
        });

        qs.types.setMathOrder(.fast_lossless);
        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try qs.ops.sdpa(ctx.dev, &ctx.pipelines, &enc, q.tensor, k.tensor, v.tensor, o.tensor, scale, true, causal_off);
        enc.end();
        _ = try cb.commitAndWait();

        const ref = try computeSdpaRefBf16(
            std.testing.allocator,
            try q.logical(u16),
            try k.logical(u16),
            try v.logical(u16),
            @intCast(d.B),
            @intCast(d.HQ),
            @intCast(d.HKV),
            @intCast(d.SQ),
            @intCast(d.SK),
            @intCast(d.D),
            scale,
            true,
            causal_off,
            true,
        );
        defer ref.deinit(std.testing.allocator);
        try o.expectBf16Floors(ref.want, ref.floors, test_operands.BF16_2ULP_REL);
        try case.finish();
    }
}
