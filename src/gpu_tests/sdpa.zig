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

        // 2. Tight per-element analytical floor check against independent CPU f64 reference.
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

// ============================================================================
// #667 quickgroup-elem Slice 5b: all 12 remaining kernels in qs_elem_nn_sdpa.qk.hpp
// (qs_conv1d_{bf16,f32}, qs_encode_fp8, qs_gated_delta, qs_ln_{f32,f16,bf16},
//  qs_sdpa_masked_{bf16,mlx_bf16,mlx_f32,mlx_2pass_1_bf16,mlx_2pass_2_bf16})
// ============================================================================

fn elemSlice5bReadF32(arr: qs.mlx.mlx_array, n: usize) ![]const f32 {
    const m = qs.mlx;
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(arr));
    try std.testing.expectEqual(n, m.mlx_array_size(arr));
    return (m.mlx_array_data_float32(arr) orelse return error.TestUnexpectedResult)[0..n];
}

fn elemSlice5bReadBf16(arr: qs.mlx.mlx_array, n: usize) ![]const u16 {
    const m = qs.mlx;
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(arr));
    try std.testing.expectEqual(n, m.mlx_array_size(arr));
    return (m.mlx_array_data_bfloat16(arr) orelse return error.TestUnexpectedResult)[0..n];
}

fn elemSlice5bReadF16(arr: qs.mlx.mlx_array, n: usize) ![]const f16 {
    const m = qs.mlx;
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(arr));
    try std.testing.expectEqual(n, m.mlx_array_size(arr));
    return (m.mlx_array_data_float16(arr) orelse return error.TestUnexpectedResult)[0..n];
}

fn elemSlice5bReadU8(arr: qs.mlx.mlx_array, n: usize) ![]const u8 {
    const m = qs.mlx;
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(arr));
    try std.testing.expectEqual(n, m.mlx_array_size(arr));
    return (m.mlx_array_data_uint8(arr) orelse return error.TestUnexpectedResult)[0..n];
}

test "gpu: #667 qs_elem_slice5b conv1d (bf16 + f32, stride/pad/dilation/groups) exact vs CPU" {
    const m = qs.mlx;
    const s = m.mlx_default_gpu_stream_new();
    defer _ = m.mlx_stream_free(s);

    // N=2, L_in=7, C_in=6, C_out=4, K_w=3, stride=2, padding=1, dilation=2, groups=2
    // L_out = (7 + 2*1 - 2*(3 - 1) - 1) / 2 + 1 = (9 - 4 - 1) / 2 + 1 = 3.
    const N: usize = 2;
    const L_IN: usize = 7;
    const C_IN: usize = 6;
    const C_OUT: usize = 4;
    const K_W: usize = 3;
    const STRIDE: usize = 2;
    const PAD: i32 = 1;
    const DIL: usize = 2;
    const GROUPS: usize = 2;
    const CIN_G: usize = C_IN / GROUPS;
    const COUT_G: usize = C_OUT / GROUPS;
    const L_OUT: usize = 3;

    const x_sh = [_]c_int{ N, L_IN, C_IN };
    const w_sh = [_]c_int{ C_OUT, K_W, CIN_G };

    // 1. qs_conv1d_f32
    {
        var x_h: [N * L_IN * C_IN]f32 = undefined;
        for (&x_h, 0..) |*v, i| v.* = @as(f32, @floatFromInt(@as(i32, @intCast((i * 7 + 3) % 17)) - 8)) * 0.25;
        var w_h: [C_OUT * K_W * CIN_G]f32 = undefined;
        for (&w_h, 0..) |*v, i| v.* = @as(f32, @floatFromInt(@as(i32, @intCast((i * 11 + 5) % 13)) - 6)) * 0.5;

        const x_arr = m.mlx_array_new_data(@ptrCast(&x_h), &x_sh, 3, .float32);
        const w_arr = m.mlx_array_new_data(@ptrCast(&w_h), &w_sh, 3, .float32);
        defer {
            _ = m.mlx_array_free(x_arr);
            _ = m.mlx_array_free(w_arr);
        }
        var out = m.mlx_array_new();
        defer _ = m.mlx_array_free(out);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_conv1d(&out, x_arr, w_arr, @intCast(STRIDE), PAD, @intCast(DIL), @intCast(GROUPS), s));
        const got = try elemSlice5bReadF32(out, N * L_OUT * C_OUT);

        for (0..N) |n| for (0..L_OUT) |lo| for (0..C_OUT) |co| {
            const g = co / COUT_G;
            const ci_start = g * CIN_G;
            var acc: f32 = 0.0;
            for (0..K_W) |kw| {
                const li: i32 = @as(i32, @intCast(lo * STRIDE)) - PAD + @as(i32, @intCast(kw * DIL));
                if (li < 0 or li >= @as(i32, @intCast(L_IN))) continue;
                const x_base = (n * L_IN + @as(usize, @intCast(li))) * C_IN + ci_start;
                const w_base = (co * K_W + kw) * CIN_G;
                for (0..CIN_G) |ci| acc = @mulAdd(f32, x_h[x_base + ci], w_h[w_base + ci], acc);
            }
            const got_v = got[(n * L_OUT + lo) * C_OUT + co];
            try std.testing.expectApproxEqAbs(acc, got_v, 1e-5);
        };
    }

    // 2. qs_conv1d_bf16
    {
        var x_h: [N * L_IN * C_IN]u16 = undefined;
        for (&x_h, 0..) |*v, i| v.* = qs.f32ToBf16(@as(f32, @floatFromInt(@as(i32, @intCast((i * 5 + 1) % 15)) - 7)) * 0.25);
        var w_h: [C_OUT * K_W * CIN_G]u16 = undefined;
        for (&w_h, 0..) |*v, i| v.* = qs.f32ToBf16(@as(f32, @floatFromInt(@as(i32, @intCast((i * 13 + 2) % 11)) - 5)) * 0.5);

        const x_arr = m.mlx_array_new_data(@ptrCast(&x_h), &x_sh, 3, .bfloat16);
        const w_arr = m.mlx_array_new_data(@ptrCast(&w_h), &w_sh, 3, .bfloat16);
        defer {
            _ = m.mlx_array_free(x_arr);
            _ = m.mlx_array_free(w_arr);
        }
        var out = m.mlx_array_new();
        defer _ = m.mlx_array_free(out);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_conv1d(&out, x_arr, w_arr, @intCast(STRIDE), PAD, @intCast(DIL), @intCast(GROUPS), s));
        const got = try elemSlice5bReadBf16(out, N * L_OUT * C_OUT);

        for (0..N) |n| for (0..L_OUT) |lo| for (0..C_OUT) |co| {
            const g = co / COUT_G;
            const ci_start = g * CIN_G;
            var acc: f32 = 0.0;
            for (0..K_W) |kw| {
                const li: i32 = @as(i32, @intCast(lo * STRIDE)) - PAD + @as(i32, @intCast(kw * DIL));
                if (li < 0 or li >= @as(i32, @intCast(L_IN))) continue;
                const x_base = (n * L_IN + @as(usize, @intCast(li))) * C_IN + ci_start;
                const w_base = (co * K_W + kw) * CIN_G;
                for (0..CIN_G) |ci| {
                    acc = @mulAdd(f32, qs.bf16ToF32(x_h[x_base + ci]), qs.bf16ToF32(w_h[w_base + ci]), acc);
                }
            }
            const want_bf = qs.f32ToBf16(acc);
            try std.testing.expectEqual(want_bf, got[(n * L_OUT + lo) * C_OUT + co]);
        };
    }
}

test "gpu: #667 qs_elem_slice5b encode_fp8 (E4M3FN ±0, subnormals, RNE ties, max, overflow, ±inf, NaN) exact" {
    const m = qs.mlx;
    const s = m.mlx_default_gpu_stream_new();
    defer _ = m.mlx_stream_free(s);

    const inputs = [_]f32{
        0.0,
        -0.0,
        1.0 / 512.0, // smallest subnormal = 0x01
        -1.0 / 512.0, // 0x81
        1.5 / 512.0, // subnormal tie-to-even -> 2 (0x02)
        2.5 / 512.0, // subnormal tie-to-even -> 2 (0x02)
        3.5 / 512.0, // subnormal tie-to-even -> 4 (0x04)
        7.0 / 512.0, // largest subnormal = 0x07
        1.0 / 64.0, // smallest normal = 0x08
        -1.0 / 64.0, // 0x88
        1.0, // 0x38
        -1.0, // 0xb8
        1.0625, // normal tie-to-even between 1.0 (0x38, even) and 1.125 (0x39, odd) -> 0x38
        1.1875, // normal tie-to-even between 1.125 (0x39, odd) and 1.25 (0x3a, even) -> 0x3a
        448.0, // max finite E4M3FN = 0x7e
        -448.0, // 0xfe
        449.0, // overflow saturates to 0x7e
        -1000.0, // saturates to 0xfe
        std.math.inf(f32), // saturates to 0x7e
        -std.math.inf(f32), // saturates to 0xfe
        std.math.nan(f32), // +NaN -> 0x7f
        -std.math.nan(f32), // -NaN -> 0xff
    };
    const expected = [_]u8{
        0x00, 0x80,
        0x01, 0x81,
        0x02, 0x02,
        0x04, 0x07,
        0x08, 0x88,
        0x38, 0xb8,
        0x38, 0x3a,
        0x7e, 0xfe,
        0x7e, 0xfe,
        0x7e, 0xfe,
        0x7f, 0xff,
    };
    comptime std.debug.assert(inputs.len == expected.len);
    const sh = [_]c_int{inputs.len};
    const in_arr = m.mlx_array_new_data(@ptrCast(&inputs), &sh, 1, .float32);
    defer _ = m.mlx_array_free(in_arr);
    var out = m.mlx_array_new();
    defer _ = m.mlx_array_free(out);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_to_fp8(&out, in_arr, s));
    const got = try elemSlice5bReadU8(out, inputs.len);
    try std.testing.expectEqualSlices(u8, &expected, got);
}

test "gpu: #667 qs_elem_slice5b gated_delta (3D/4D gates, initial state, mask skip, GQA hv>hk) exact vs CPU" {
    const m = qs.mlx;
    const s = m.mlx_default_gpu_stream_new();
    defer _ = m.mlx_stream_free(s);

    // B=2, T=4, HK=2, HV=4 (GQA factor 2), DK=8, DV=6
    const B: usize = 2;
    const T: usize = 4;
    const HK: usize = 2;
    const HV: usize = 4;
    const DK: usize = 8;
    const DV: usize = 6;
    const q_sh = [_]c_int{ B, T, HK, DK };
    const v_sh = [_]c_int{ B, T, HV, DV };
    const g3_sh = [_]c_int{ B, T, HV };
    const g4_sh = [_]c_int{ B, T, HV, DK };
    const init_sh = [_]c_int{ B, HV, DV, DK };
    const mask_sh = [_]c_int{ B, T };

    var q_h: [B * T * HK * DK]f32 = undefined;
    var k_h: [B * T * HK * DK]f32 = undefined;
    var v_h: [B * T * HV * DV]f32 = undefined;
    var g3_h: [B * T * HV]f32 = undefined;
    var g4_h: [B * T * HV * DK]f32 = undefined;
    var beta_h: [B * T * HV]f32 = undefined;
    var init_h: [B * HV * DV * DK]f32 = undefined;
    for (&q_h, 0..) |*x, i| x.* = @as(f32, @floatFromInt(@as(i32, @intCast((i * 7 + 1) % 13)) - 6)) * 0.125;
    for (&k_h, 0..) |*x, i| x.* = @as(f32, @floatFromInt(@as(i32, @intCast((i * 5 + 3) % 11)) - 5)) * 0.125;
    for (&v_h, 0..) |*x, i| x.* = @as(f32, @floatFromInt(@as(i32, @intCast((i * 11 + 2) % 15)) - 7)) * 0.125;
    for (&g3_h, 0..) |*x, i| x.* = 0.5 + @as(f32, @floatFromInt(i % 5)) * 0.1;
    for (&g4_h, 0..) |*x, i| x.* = 0.4 + @as(f32, @floatFromInt(i % 7)) * 0.08;
    for (&beta_h, 0..) |*x, i| x.* = 0.25 + @as(f32, @floatFromInt(i % 4)) * 0.125;
    for (&init_h, 0..) |*x, i| x.* = @as(f32, @floatFromInt(@as(i32, @intCast((i * 3 + 5) % 9)) - 4)) * 0.25;
    // Mask skips (b=0,t=1), (b=1,t=0), (b=1,t=3) -> output y=0, state preserved unchanged across masked step.
    const mask_h = [_]bool{ true, false, true, true, false, true, true, false };

    const q_arr = m.mlx_array_new_data(@ptrCast(&q_h), &q_sh, 4, .float32);
    const k_arr = m.mlx_array_new_data(@ptrCast(&k_h), &q_sh, 4, .float32);
    const v_arr = m.mlx_array_new_data(@ptrCast(&v_h), &v_sh, 4, .float32);
    const g3_arr = m.mlx_array_new_data(@ptrCast(&g3_h), &g3_sh, 3, .float32);
    const g4_arr = m.mlx_array_new_data(@ptrCast(&g4_h), &g4_sh, 4, .float32);
    const beta_arr = m.mlx_array_new_data(@ptrCast(&beta_h), &g3_sh, 3, .float32);
    const init_arr = m.mlx_array_new_data(@ptrCast(&init_h), &init_sh, 4, .float32);
    const mask_arr = m.mlx_array_new_data(@ptrCast(&mask_h), &mask_sh, 2, .bool_);
    const null_arr = m.mlx_array_new();
    defer {
        _ = m.mlx_array_free(q_arr);
        _ = m.mlx_array_free(k_arr);
        _ = m.mlx_array_free(v_arr);
        _ = m.mlx_array_free(g3_arr);
        _ = m.mlx_array_free(g4_arr);
        _ = m.mlx_array_free(beta_arr);
        _ = m.mlx_array_free(init_arr);
        _ = m.mlx_array_free(mask_arr);
        _ = m.mlx_array_free(null_arr);
    }

    const Ref = struct {
        fn runAndCheck(
            q_s: []const f32,
            k_s: []const f32,
            v_s: []const f32,
            g_s: []const f32,
            g_is_4d: bool,
            beta_s: []const f32,
            init_opt: ?[]const f32,
            mask_opt: ?[]const bool,
            got_y: []const f32,
            got_st: []const f32,
        ) !void {
            var ref_y: [B * T * HV * DV]f32 = @splat(0.0);
            var ref_st: [B * HV * DV * DK]f32 = @splat(0.0);
            for (0..B * HV * DV) |row| {
                const batch = row / DV / HV;
                const head = (row / DV) % HV;
                const col = row % DV;
                const h = ref_st[row * DK ..][0..DK];
                if (init_opt) |ini| {
                    @memcpy(h, ini[row * DK ..][0..DK]);
                } else {
                    @memset(h, 0.0);
                }
                for (0..T) |t| {
                    const bt = batch * T + t;
                    const bi = bt * HV + head;
                    const vi = bi * DV + col;
                    if (mask_opt) |mk| {
                        if (!mk[bt]) {
                            ref_y[vi] = 0.0;
                            continue;
                        }
                    }
                    const qi = (bt * HK + head / (HV / HK)) * DK;
                    var kv: f32 = 0.0;
                    for (0..DK) |j| {
                        const gv = if (g_is_4d) g_s[bi * DK + j] else g_s[bi];
                        h[j] = h[j] * gv;
                        kv = kv + (h[j] * k_s[qi + j]);
                    }
                    const delta: f32 = (v_s[vi] - kv) * beta_s[bi];
                    var result: f32 = 0.0;
                    for (0..DK) |j| {
                        h[j] = h[j] + (k_s[qi + j] * delta);
                        result = result + (h[j] * q_s[qi + j]);
                    }
                    ref_y[vi] = result;
                }
            }
            for (ref_y, got_y) |w, g_v| try std.testing.expectApproxEqAbs(w, g_v, 1e-5);
            for (ref_st, got_st) |w, g_v| try std.testing.expectApproxEqAbs(w, g_v, 1e-5);
        }
    };

    // Case A: 3D gates, null initial state, null mask (p[5]=0, p[6]=0, p[7]=0)
    {
        var out_v = m.mlx_vector_array_new();
        defer _ = m.mlx_vector_array_free(out_v);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_fast_gated_delta_update(&out_v, q_arr, k_arr, v_arr, g3_arr, beta_arr, null_arr, null_arr, s));
        var y_a = m.mlx_array_new();
        var st_a = m.mlx_array_new();
        defer {
            _ = m.mlx_array_free(y_a);
            _ = m.mlx_array_free(st_a);
        }
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_vector_array_get(&y_a, out_v, 0));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_vector_array_get(&st_a, out_v, 1));
        try Ref.runAndCheck(&q_h, &k_h, &v_h, &g3_h, false, &beta_h, null, null, try elemSlice5bReadF32(y_a, B * T * HV * DV), try elemSlice5bReadF32(st_a, B * HV * DV * DK));
    }

    // Case B: 4D per-key-dim gates, explicit initial state, boolean mask (p[5]=1, p[6]=1, p[7]=1)
    {
        var out_v = m.mlx_vector_array_new();
        defer _ = m.mlx_vector_array_free(out_v);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_fast_gated_delta_update(&out_v, q_arr, k_arr, v_arr, g4_arr, beta_arr, init_arr, mask_arr, s));
        var y_a = m.mlx_array_new();
        var st_a = m.mlx_array_new();
        defer {
            _ = m.mlx_array_free(y_a);
            _ = m.mlx_array_free(st_a);
        }
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_vector_array_get(&y_a, out_v, 0));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_vector_array_get(&st_a, out_v, 1));
        try Ref.runAndCheck(&q_h, &k_h, &v_h, &g4_h, true, &beta_h, &init_h, &mask_h, try elemSlice5bReadF32(y_a, B * T * HV * DV), try elemSlice5bReadF32(st_a, B * HV * DV * DK));
    }
}

test "gpu: #667 qs_elem_slice5b layer_norm (qs_ln_f32, qs_ln_f16, qs_ln_bf16, affine + null weight/bias) vs CPU" {
    const m = qs.mlx;
    const s = m.mlx_default_gpu_stream_new();
    defer _ = m.mlx_stream_free(s);

    // Rows=3, width=37 (non-multiple-of-32 exercises inactive simd lanes; row 2 is constant to test eps floor).
    const ROWS: usize = 3;
    const W: usize = 37;
    const x_sh = [_]c_int{ ROWS, W };
    const w_sh = [_]c_int{W};
    const eps: f32 = 1e-5;
    const null_arr = m.mlx_array_new();
    defer _ = m.mlx_array_free(null_arr);

    var x_f32: [ROWS * W]f32 = undefined;
    var wt_f32: [W]f32 = undefined;
    var bi_f32: [W]f32 = undefined;
    for (0..ROWS) |r| for (0..W) |j| {
        x_f32[r * W + j] = if (r == 2) 3.5 else @as(f32, @floatFromInt(@as(i32, @intCast(((j * 11 + r * 7) % 23))) - 11)) * 0.35;
    };
    for (0..W) |j| {
        wt_f32[j] = 0.5 + @as(f32, @floatFromInt(j % 9)) * 0.2;
        bi_f32[j] = -0.4 + @as(f32, @floatFromInt(j % 7)) * 0.15;
    }

    const Check = struct {
        fn checkRow(x_row: []const f32, w_opt: ?[]const f32, b_opt: ?[]const f32, got_row: []const f32, tol: f32) !void {
            var sum: f64 = 0.0;
            for (x_row) |v| sum += v;
            const mean: f64 = sum / @as(f64, @floatFromInt(x_row.len));
            var ss: f64 = 0.0;
            for (x_row) |v| {
                const d = @as(f64, v) - mean;
                ss += d * d;
            }
            const inv: f64 = 1.0 / @sqrt(ss / @as(f64, @floatFromInt(x_row.len)) + @as(f64, eps));
            for (0..x_row.len) |j| {
                const norm = (@as(f64, x_row[j]) - mean) * inv;
                const sc: f64 = if (w_opt) |ww| ww[j] else 1.0;
                const bi: f64 = if (b_opt) |bb| bb[j] else 0.0;
                const want: f32 = @floatCast(sc * norm + bi);
                try std.testing.expectApproxEqAbs(want, got_row[j], tol);
            }
        }
    };

    // 1. qs_ln_f32 (with weight+bias AND without weight/bias)
    {
        const xa = m.mlx_array_new_data(@ptrCast(&x_f32), &x_sh, 2, .float32);
        const wa = m.mlx_array_new_data(@ptrCast(&wt_f32), &w_sh, 1, .float32);
        const ba = m.mlx_array_new_data(@ptrCast(&bi_f32), &w_sh, 1, .float32);
        defer {
            _ = m.mlx_array_free(xa);
            _ = m.mlx_array_free(wa);
            _ = m.mlx_array_free(ba);
        }
        var o1 = m.mlx_array_new();
        var o2 = m.mlx_array_new();
        defer {
            _ = m.mlx_array_free(o1);
            _ = m.mlx_array_free(o2);
        }
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_fast_layer_norm(&o1, xa, wa, ba, eps, s));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_fast_layer_norm(&o2, xa, null_arr, null_arr, eps, s));
        const g1 = try elemSlice5bReadF32(o1, ROWS * W);
        const g2 = try elemSlice5bReadF32(o2, ROWS * W);
        for (0..ROWS) |r| {
            try Check.checkRow(x_f32[r * W ..][0..W], &wt_f32, &bi_f32, g1[r * W ..][0..W], 1e-5);
            try Check.checkRow(x_f32[r * W ..][0..W], null, null, g2[r * W ..][0..W], 1e-5);
        }
    }

    // 2. qs_ln_f16 (with weight+bias AND without weight/bias)
    {
        var x_h: [ROWS * W]f16 = undefined;
        var w_h: [W]f16 = undefined;
        var b_h: [W]f16 = undefined;
        var x_q: [ROWS * W]f32 = undefined;
        var w_q: [W]f32 = undefined;
        var b_q: [W]f32 = undefined;
        for (0..ROWS * W) |i| {
            x_h[i] = @floatCast(x_f32[i]);
            x_q[i] = @floatCast(x_h[i]);
        }
        for (0..W) |j| {
            w_h[j] = @floatCast(wt_f32[j]);
            b_h[j] = @floatCast(bi_f32[j]);
            w_q[j] = @floatCast(w_h[j]);
            b_q[j] = @floatCast(b_h[j]);
        }
        const xa = m.mlx_array_new_data(@ptrCast(&x_h), &x_sh, 2, .float16);
        const wa = m.mlx_array_new_data(@ptrCast(&w_h), &w_sh, 1, .float16);
        const ba = m.mlx_array_new_data(@ptrCast(&b_h), &w_sh, 1, .float16);
        defer {
            _ = m.mlx_array_free(xa);
            _ = m.mlx_array_free(wa);
            _ = m.mlx_array_free(ba);
        }
        var o1 = m.mlx_array_new();
        var o2 = m.mlx_array_new();
        defer {
            _ = m.mlx_array_free(o1);
            _ = m.mlx_array_free(o2);
        }
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_fast_layer_norm(&o1, xa, wa, ba, eps, s));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_fast_layer_norm(&o2, xa, null_arr, null_arr, eps, s));
        const g1 = try elemSlice5bReadF16(o1, ROWS * W);
        const g2 = try elemSlice5bReadF16(o2, ROWS * W);
        var g1_f: [W]f32 = undefined;
        var g2_f: [W]f32 = undefined;
        for (0..ROWS) |r| {
            for (0..W) |j| {
                g1_f[j] = @floatCast(g1[r * W + j]);
                g2_f[j] = @floatCast(g2[r * W + j]);
            }
            try Check.checkRow(x_q[r * W ..][0..W], &w_q, &b_q, &g1_f, 5e-3);
            try Check.checkRow(x_q[r * W ..][0..W], null, null, &g2_f, 5e-3);
        }
    }

    // 3. qs_ln_bf16 (with weight+bias AND without weight/bias)
    {
        var x_bf: [ROWS * W]u16 = undefined;
        var w_bf: [W]u16 = undefined;
        var b_bf: [W]u16 = undefined;
        var x_q: [ROWS * W]f32 = undefined;
        var w_q: [W]f32 = undefined;
        var b_q: [W]f32 = undefined;
        for (0..ROWS * W) |i| {
            x_bf[i] = qs.f32ToBf16(x_f32[i]);
            x_q[i] = qs.bf16ToF32(x_bf[i]);
        }
        for (0..W) |j| {
            w_bf[j] = qs.f32ToBf16(wt_f32[j]);
            b_bf[j] = qs.f32ToBf16(bi_f32[j]);
            w_q[j] = qs.bf16ToF32(w_bf[j]);
            b_q[j] = qs.bf16ToF32(b_bf[j]);
        }
        const xa = m.mlx_array_new_data(@ptrCast(&x_bf), &x_sh, 2, .bfloat16);
        const wa = m.mlx_array_new_data(@ptrCast(&w_bf), &w_sh, 1, .bfloat16);
        const ba = m.mlx_array_new_data(@ptrCast(&b_bf), &w_sh, 1, .bfloat16);
        defer {
            _ = m.mlx_array_free(xa);
            _ = m.mlx_array_free(wa);
            _ = m.mlx_array_free(ba);
        }
        var o1 = m.mlx_array_new();
        var o2 = m.mlx_array_new();
        defer {
            _ = m.mlx_array_free(o1);
            _ = m.mlx_array_free(o2);
        }
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_fast_layer_norm(&o1, xa, wa, ba, eps, s));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_fast_layer_norm(&o2, xa, null_arr, null_arr, eps, s));
        const g1 = try elemSlice5bReadBf16(o1, ROWS * W);
        const g2 = try elemSlice5bReadBf16(o2, ROWS * W);
        var g1_f: [W]f32 = undefined;
        var g2_f: [W]f32 = undefined;
        for (0..ROWS) |r| {
            for (0..W) |j| {
                g1_f[j] = qs.bf16ToF32(g1[r * W + j]);
                g2_f[j] = qs.bf16ToF32(g2[r * W + j]);
            }
            try Check.checkRow(x_q[r * W ..][0..W], &w_q, &b_q, &g1_f, 3e-2);
            try Check.checkRow(x_q[r * W ..][0..W], null, null, &g2_f, 3e-2);
        }
    }
}

test "gpu: #667 qs_elem_slice5b masked SDPA (bf16, mlx_bf16, mlx_f32, mlx_2pass_{1,2}_bf16) vs f64 CPU ref" {
    const m = qs.mlx;
    defer {
        m.shutdown();
        qs.types.setMathOrder(null);
    }

    const Ref = struct {
        fn maskedSdpaF64(
            allocator: std.mem.Allocator,
            q_s: []const f32,
            k_s: []const f32,
            v_s: []const f32,
            mask_opt: ?[]const f32,
            sinks_s: []const f32,
            B: usize,
            HQ: usize,
            HKV: usize,
            SQ: usize,
            SK: usize,
            D: usize,
            scale: f32,
            is_causal: bool,
        ) ![]f32 {
            const out = try allocator.alloc(f32, B * HQ * SQ * D);
            errdefer allocator.free(out);
            const gqa = HQ / HKV;
            const causal_off: usize = if (is_causal and SK >= SQ) SK - SQ else 0;
            for (0..B) |b| for (0..HQ) |hq| {
                const hkv = hq / gqa;
                for (0..SQ) |sq| {
                    const q_row = q_s[((b * HQ + hq) * SQ + sq) * D ..][0..D];
                    const sk_lim: usize = if (is_causal) @min(SK, causal_off + sq + 1) else SK;
                    var m_max: f64 = sinks_s[hq];
                    for (0..sk_lim) |sk| {
                        const bias: f64 = if (mask_opt) |mk| mk[((b * HQ + hq) * SQ + sq) * SK + sk] else 0.0;
                        if (std.math.isNegativeInf(bias)) continue;
                        const k_row = k_s[((b * HKV + hkv) * SK + sk) * D ..][0..D];
                        var dot: f64 = 0.0;
                        for (0..D) |d| dot += @as(f64, q_row[d]) * @as(f64, k_row[d]);
                        const score = dot * @as(f64, scale) + bias;
                        if (score > m_max) m_max = score;
                    }
                    var denom: f64 = @exp(@as(f64, sinks_s[hq]) - m_max);
                    const dst = out[((b * HQ + hq) * SQ + sq) * D ..][0..D];
                    var acc_buf: [64]f64 = @splat(0.0);
                    for (0..sk_lim) |sk| {
                        const bias: f64 = if (mask_opt) |mk| mk[((b * HQ + hq) * SQ + sq) * SK + sk] else 0.0;
                        if (std.math.isNegativeInf(bias)) continue;
                        const k_row = k_s[((b * HKV + hkv) * SK + sk) * D ..][0..D];
                        const v_row = v_s[((b * HKV + hkv) * SK + sk) * D ..][0..D];
                        var dot: f64 = 0.0;
                        for (0..D) |d| dot += @as(f64, q_row[d]) * @as(f64, k_row[d]);
                        const w = @exp(dot * @as(f64, scale) + bias - m_max);
                        denom += w;
                        for (0..D) |d| acc_buf[d] += w * @as(f64, v_row[d]);
                    }
                    const inv = if (denom > 0.0) 1.0 / denom else 0.0;
                    for (0..D) |d| dst[d] = @floatCast(acc_buf[d] * inv);
                }
            };
            return out;
        }
    };

    // Part 1: SK = 16, B=1, HQ=4, HKV=2, SQ=3, D=64 with explicit additive array mask + sinks.
    // Dispatches qs_sdpa_masked_bf16 (fast_lossless), qs_sdpa_masked_mlx_bf16 (mlx), and qs_sdpa_masked_mlx_f32 (mlx).
    {
        const B: usize = 1;
        const HQ: usize = 4;
        const HKV: usize = 2;
        const SQ: usize = 3;
        const SK: usize = 16;
        const D: usize = 64;
        const scale: f32 = 1.0 / @sqrt(@as(f32, D));
        const q_sh = [_]c_int{ B, HQ, SQ, D };
        const kv_sh = [_]c_int{ B, HKV, SK, D };
        const m_sh = [_]c_int{ B, HQ, SQ, SK };
        const sk_sh = [_]c_int{HQ};

        var q_f: [B * HQ * SQ * D]f32 = undefined;
        var k_f: [B * HKV * SK * D]f32 = undefined;
        var v_f: [B * HKV * SK * D]f32 = undefined;
        var q_bf: [B * HQ * SQ * D]u16 = undefined;
        var k_bf: [B * HKV * SK * D]u16 = undefined;
        var v_bf: [B * HKV * SK * D]u16 = undefined;
        var q_bf_f: [B * HQ * SQ * D]f32 = undefined;
        var k_bf_f: [B * HKV * SK * D]f32 = undefined;
        var v_bf_f: [B * HKV * SK * D]f32 = undefined;
        var mask_f: [B * HQ * SQ * SK]f32 = undefined;
        const sinks_f = [_]f32{ -0.5, 0.25, -1.25, 0.75 };

        for (0..q_f.len) |i| {
            q_f[i] = @as(f32, @floatFromInt(@as(i32, @intCast((i * 13 + 3) % 19)) - 9)) * 0.1;
            q_bf[i] = qs.f32ToBf16(q_f[i]);
            q_bf_f[i] = qs.bf16ToF32(q_bf[i]);
        }
        for (0..k_f.len) |i| {
            k_f[i] = @as(f32, @floatFromInt(@as(i32, @intCast((i * 7 + 5) % 17)) - 8)) * 0.1;
            k_bf[i] = qs.f32ToBf16(k_f[i]);
            k_bf_f[i] = qs.bf16ToF32(k_bf[i]);
            v_f[i] = @as(f32, @floatFromInt(@as(i32, @intCast((i * 11 + 1) % 15)) - 7)) * 0.15;
            v_bf[i] = qs.f32ToBf16(v_f[i]);
            v_bf_f[i] = qs.bf16ToF32(v_bf[i]);
        }
        for (0..HQ) |hq| for (0..SQ) |sq| for (0..SK) |sk| {
            const idx = (hq * SQ + sq) * SK + sk;
            // Mix of -inf masked slots and finite non-zero biases.
            mask_f[idx] = if (sk > 10 + sq) -std.math.inf(f32) else @as(f32, @floatFromInt(@as(i32, @intCast((idx * 3) % 7)) - 3)) * 0.2;
        };

        const ref_bf = try Ref.maskedSdpaF64(std.testing.allocator, &q_bf_f, &k_bf_f, &v_bf_f, &mask_f, &sinks_f, B, HQ, HKV, SQ, SK, D, scale, false);
        defer std.testing.allocator.free(ref_bf);
        const ref_f32 = try Ref.maskedSdpaF64(std.testing.allocator, &q_f, &k_f, &v_f, &mask_f, &sinks_f, B, HQ, HKV, SQ, SK, D, scale, false);
        defer std.testing.allocator.free(ref_f32);

        // 1a. fast_lossless order -> qs_sdpa_masked_bf16
        {
            m.shutdown();
            qs.types.setMathOrder(.fast_lossless);
            const s = m.mlx_default_gpu_stream_new();
            defer _ = m.mlx_stream_free(s);
            const qa = m.mlx_array_new_data(@ptrCast(&q_bf), &q_sh, 4, .bfloat16);
            const ka = m.mlx_array_new_data(@ptrCast(&k_bf), &kv_sh, 4, .bfloat16);
            const va = m.mlx_array_new_data(@ptrCast(&v_bf), &kv_sh, 4, .bfloat16);
            const ma = m.mlx_array_new_data(@ptrCast(&mask_f), &m_sh, 4, .float32);
            const sa = m.mlx_array_new_data(@ptrCast(&sinks_f), &sk_sh, 1, .float32);
            defer {
                _ = m.mlx_array_free(qa);
                _ = m.mlx_array_free(ka);
                _ = m.mlx_array_free(va);
                _ = m.mlx_array_free(ma);
                _ = m.mlx_array_free(sa);
            }
            var out = m.mlx_array_new();
            defer _ = m.mlx_array_free(out);
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_fast_scaled_dot_product_attention(&out, qa, ka, va, scale, "array", ma, sa, false, s));
            const got = try elemSlice5bReadBf16(out, ref_bf.len);
            for (ref_bf, got) |w, g_v| try std.testing.expectApproxEqAbs(w, qs.bf16ToF32(g_v), 1e-2);
        }

        // 1b. mlx order -> qs_sdpa_masked_mlx_bf16 and qs_sdpa_masked_mlx_f32
        {
            m.shutdown();
            qs.types.setMathOrder(.mlx);
            const s = m.mlx_default_gpu_stream_new();
            defer _ = m.mlx_stream_free(s);
            const ma = m.mlx_array_new_data(@ptrCast(&mask_f), &m_sh, 4, .float32);
            const sa = m.mlx_array_new_data(@ptrCast(&sinks_f), &sk_sh, 1, .float32);
            defer {
                _ = m.mlx_array_free(ma);
                _ = m.mlx_array_free(sa);
            }

            // qs_sdpa_masked_mlx_bf16
            {
                const qa = m.mlx_array_new_data(@ptrCast(&q_bf), &q_sh, 4, .bfloat16);
                const ka = m.mlx_array_new_data(@ptrCast(&k_bf), &kv_sh, 4, .bfloat16);
                const va = m.mlx_array_new_data(@ptrCast(&v_bf), &kv_sh, 4, .bfloat16);
                defer {
                    _ = m.mlx_array_free(qa);
                    _ = m.mlx_array_free(ka);
                    _ = m.mlx_array_free(va);
                }
                var out = m.mlx_array_new();
                defer _ = m.mlx_array_free(out);
                try std.testing.expectEqual(@as(c_int, 0), m.mlx_fast_scaled_dot_product_attention(&out, qa, ka, va, scale, "array", ma, sa, false, s));
                const got = try elemSlice5bReadBf16(out, ref_bf.len);
                for (ref_bf, got) |w, g_v| try std.testing.expectApproxEqAbs(w, qs.bf16ToF32(g_v), 1e-2);
            }

            // qs_sdpa_masked_mlx_f32
            {
                const qa = m.mlx_array_new_data(@ptrCast(&q_f), &q_sh, 4, .float32);
                const ka = m.mlx_array_new_data(@ptrCast(&k_f), &kv_sh, 4, .float32);
                const va = m.mlx_array_new_data(@ptrCast(&v_f), &kv_sh, 4, .float32);
                defer {
                    _ = m.mlx_array_free(qa);
                    _ = m.mlx_array_free(ka);
                    _ = m.mlx_array_free(va);
                }
                var out = m.mlx_array_new();
                defer _ = m.mlx_array_free(out);
                try std.testing.expectEqual(@as(c_int, 0), m.mlx_fast_scaled_dot_product_attention(&out, qa, ka, va, scale, "array", ma, sa, false, s));
                const got = try elemSlice5bReadF32(out, ref_f32.len);
                for (ref_f32, got) |w, g_v| try std.testing.expectApproxEqAbs(w, g_v, 1e-4);
            }
        }
    }

    // Part 2: SK = 4096, HQ = 4, HKV = 2, SQ = 2, D = 64 in mlx order with causal + sinks:
    // guaranteed to trigger shouldUseMlxSdpa2Pass on every Apple Silicon SKU (hkv < hq && sk >= 4096),
    // exercising both qs_sdpa_masked_mlx_2pass_1_bf16 and qs_sdpa_masked_mlx_2pass_2_bf16.
    {
        const B: usize = 1;
        const HQ: usize = 4;
        const HKV: usize = 2;
        const SQ: usize = 2;
        const SK: usize = 4096;
        const D: usize = 64;
        const scale: f32 = 1.0 / @sqrt(@as(f32, D));
        const q_sh = [_]c_int{ B, HQ, SQ, D };
        const kv_sh = [_]c_int{ B, HKV, SK, D };
        const sk_sh = [_]c_int{HQ};
        const sinks_f = [_]f32{ 0.1, -0.4, 0.6, -0.2 };

        const q_bf = try std.testing.allocator.alloc(u16, B * HQ * SQ * D);
        defer std.testing.allocator.free(q_bf);
        const k_bf = try std.testing.allocator.alloc(u16, B * HKV * SK * D);
        defer std.testing.allocator.free(k_bf);
        const v_bf = try std.testing.allocator.alloc(u16, B * HKV * SK * D);
        defer std.testing.allocator.free(v_bf);
        const q_f = try std.testing.allocator.alloc(f32, q_bf.len);
        defer std.testing.allocator.free(q_f);
        const k_f = try std.testing.allocator.alloc(f32, k_bf.len);
        defer std.testing.allocator.free(k_f);
        const v_f = try std.testing.allocator.alloc(f32, v_bf.len);
        defer std.testing.allocator.free(v_f);

        for (q_bf, q_f, 0..) |*qb, *qf, i| {
            qb.* = qs.f32ToBf16(@as(f32, @floatFromInt(@as(i32, @intCast((i * 17 + 3) % 19)) - 9)) * 0.08);
            qf.* = qs.bf16ToF32(qb.*);
        }
        for (k_bf, k_f, 0..) |*kb, *kf, i| {
            kb.* = qs.f32ToBf16(@as(f32, @floatFromInt(@as(i32, @intCast((i * 11 + 7) % 17)) - 8)) * 0.08);
            kf.* = qs.bf16ToF32(kb.*);
        }
        for (v_bf, v_f, 0..) |*vb, *vf, i| {
            vb.* = qs.f32ToBf16(@as(f32, @floatFromInt(@as(i32, @intCast((i * 13 + 1) % 15)) - 7)) * 0.1);
            vf.* = qs.bf16ToF32(vb.*);
        }

        const ref_2p = try Ref.maskedSdpaF64(std.testing.allocator, q_f, k_f, v_f, null, &sinks_f, B, HQ, HKV, SQ, SK, D, scale, true);
        defer std.testing.allocator.free(ref_2p);

        m.shutdown();
        qs.types.setMathOrder(.mlx);
        const s = m.mlx_default_gpu_stream_new();
        defer _ = m.mlx_stream_free(s);
        const qa = m.mlx_array_new_data(@ptrCast(q_bf.ptr), &q_sh, 4, .bfloat16);
        const ka = m.mlx_array_new_data(@ptrCast(k_bf.ptr), &kv_sh, 4, .bfloat16);
        const va = m.mlx_array_new_data(@ptrCast(v_bf.ptr), &kv_sh, 4, .bfloat16);
        const sa = m.mlx_array_new_data(@ptrCast(&sinks_f), &sk_sh, 1, .float32);
        const null_arr = m.mlx_array_new();
        defer {
            _ = m.mlx_array_free(qa);
            _ = m.mlx_array_free(ka);
            _ = m.mlx_array_free(va);
            _ = m.mlx_array_free(sa);
            _ = m.mlx_array_free(null_arr);
        }
        var out = m.mlx_array_new();
        defer _ = m.mlx_array_free(out);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_fast_scaled_dot_product_attention(&out, qa, ka, va, scale, "causal", null_arr, sa, false, s));
        const got = try elemSlice5bReadBf16(out, ref_2p.len);
        for (ref_2p, got) |w, g_v| try std.testing.expectApproxEqAbs(w, qs.bf16ToF32(g_v), 1e-2);
    }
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
