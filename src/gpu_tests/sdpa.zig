//! Scaled dot-product attention parity and determinism (denseSdpaBf16, split-K, ops.sdpa fast_lossless).
//! New tests go in the matching src/gpu_tests/<area>.zig file.

const std = @import("std");
const qs = @import("quicksilver");
const common = @import("common.zig");
const checkOptionalNaxSection = common.checkOptionalNaxSection;
const randUniform = common.randUniform;

test "gpu: denseSdpaBf16 (GQA HQ=16, HKV=2, D=256 causal) parity" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    var arena = try ctx.createArena(16 * 1024 * 1024);
    defer arena.deinit();

    const B: i32 = 1;
    const HQ: i32 = 16;
    const HKV: i32 = 2;
    const SQ: i32 = 4;
    const SK: i32 = 32;
    const D: i32 = 256;
    const scale: f32 = 1.0 / @sqrt(@as(f32, D));
    const causal_off: u32 = 28; // last 4 tokens of 32-token context

    const q = try arena.allocTensor(&.{ B, HQ, SQ, D }, .bfloat16);
    const k = try arena.allocTensor(&.{ B, HKV, SK, D }, .bfloat16);
    const v = try arena.allocTensor(&.{ B, HKV, SK, D }, .bfloat16);
    const o = try arena.allocTensor(&.{ B, HQ, SQ, D }, .bfloat16);

    var rng: u64 = 0x1234_5678_9abc_def0;
    for (q.hostSlice(u16).?) |*x| x.* = qs.f32ToBf16(randUniform(&rng, -0.5, 0.5));
    for (k.hostSlice(u16).?) |*x| x.* = qs.f32ToBf16(randUniform(&rng, -0.5, 0.5));
    for (v.hostSlice(u16).?) |*x| x.* = qs.f32ToBf16(randUniform(&rng, -0.5, 0.5));

    var cb = try ctx.beginCommandBuffer(true);
    var enc = try cb.beginCompute();
    try qs.ops.denseSdpaBf16(ctx.dev, &ctx.pipelines, &enc, q, k, v, o, scale, true, causal_off);
    enc.end();
    _ = try cb.commitAndWait();

    const qs_s = q.hostSlice(u16).?;
    const ks_s = k.hostSlice(u16).?;
    const vs_s = v.hostSlice(u16).?;
    const os_s = o.hostSlice(u16).?;

    var max_err: f32 = 0.0;
    for (0..@intCast(HQ)) |hq| {
        const hkv = hq / 8;
        for (0..@intCast(SQ)) |sq| {
            const max_k = @min(@as(usize, @intCast(SK)), causal_off + sq + 1);
            var scores: [32]f64 = undefined;
            var m_max: f64 = -std.math.inf(f64);
            for (0..max_k) |sk| {
                var dot: f64 = 0.0;
                for (0..@intCast(D)) |d| {
                    const qv: f64 = qs.bf16ToF32(qs_s[(hq * @as(usize, @intCast(SQ)) + sq) * 256 + d]);
                    const kv: f64 = qs.bf16ToF32(ks_s[(hkv * @as(usize, @intCast(SK)) + sk) * 256 + d]);
                    dot += qv * kv;
                }
                scores[sk] = dot * scale;
                if (scores[sk] > m_max) m_max = scores[sk];
            }
            var l_sum: f64 = 0.0;
            for (0..max_k) |sk| {
                scores[sk] = @exp(scores[sk] - m_max);
                l_sum += scores[sk];
            }
            for (0..@intCast(D)) |d| {
                var acc: f64 = 0.0;
                for (0..max_k) |sk| {
                    const vv: f64 = qs.bf16ToF32(vs_s[(hkv * @as(usize, @intCast(SK)) + sk) * 256 + d]);
                    acc += (scores[sk] / l_sum) * vv;
                }
                const got = qs.bf16ToF32(os_s[(hq * @as(usize, @intCast(SQ)) + sq) * 256 + d]);
                max_err = @max(max_err, @abs(@as(f32, @floatCast(acc)) - got));
            }
        }
    }
    try std.testing.expect(max_err <= 0.02);
}

test "gpu: denseSdpaSplitKBf16 parity vs denseSdpaBf16 + strided KV + 0-ULP repeat determinism" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    var arena = try qs.Arena.init(ctx.dev, 64 * 1024 * 1024);
    defer arena.deinit();

    const B: i32 = 1;
    const HQ: i32 = 16;
    const HKV: i32 = 2;
    const SQ: i32 = 8;
    const SK: i32 = 512;
    const SK_CAP: i32 = 1024;
    const D: i32 = 256;
    const n_splits: u32 = 16;
    const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(D)));

    const q = try arena.allocTensor(&.{ B, HQ, SQ, D }, .bfloat16);
    const k_backing = try arena.allocTensor(&.{ B, HKV, SK_CAP, D }, .bfloat16);
    const v_backing = try arena.allocTensor(&.{ B, HKV, SK_CAP, D }, .bfloat16);
    const out_ref = try arena.allocTensor(&.{ B, HQ, SQ, D }, .bfloat16);
    const out_sk1 = try arena.allocTensor(&.{ B, HQ, SQ, D }, .bfloat16);
    const out_sk2 = try arena.allocTensor(&.{ B, HQ, SQ, D }, .bfloat16);
    const pm = try arena.allocTensor(&.{ B, HQ, SQ, @intCast(n_splits) }, .float32);
    const pl = try arena.allocTensor(&.{ B, HQ, SQ, @intCast(n_splits) }, .float32);
    const po = try arena.allocTensor(&.{ B, HQ, SQ, @intCast(n_splits), D }, .float32);

    // Deterministic synthetic Q/K/V data (non-trivial values across all heads and KV positions).
    for (q.hostSlice(u16).?, 0..) |*x, i| {
        const v: f32 = @sin(@as(f32, @floatFromInt(i % 257)) * 0.07) * 0.8;
        x.* = qs.f32ToBf16(v);
    }
    for (k_backing.hostSlice(u16).?, 0..) |*x, i| {
        const v: f32 = @cos(@as(f32, @floatFromInt(i % 311)) * 0.05) * 0.8;
        x.* = qs.f32ToBf16(v);
    }
    for (v_backing.hostSlice(u16).?, 0..) |*x, i| {
        const v: f32 = @sin(@as(f32, @floatFromInt(i % 197)) * 0.09) * 0.5;
        x.* = qs.f32ToBf16(v);
    }

    // Strided K/V views slicing first SK=512 positions out of SK_CAP=1024 KV cache buffer!
    var k_view = k_backing;
    k_view.shape[2] = SK;
    var v_view = v_backing;
    v_view.shape[2] = SK;

    for ([_]bool{ true, false }) |is_causal| {
        const causal_off: u32 = if (is_causal) @intCast(SK - SQ) else 0;
        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try qs.ops.denseSdpaBf16(ctx.dev, &ctx.pipelines, &enc, q, k_view, v_view, out_ref, scale, is_causal, causal_off);
        try qs.ops.denseSdpaSplitKBf16(ctx.dev, &ctx.pipelines, &enc, q, k_view, v_view, pm, pl, po, out_sk1, scale, is_causal, causal_off, n_splits);
        try qs.ops.denseSdpaSplitKBf16(ctx.dev, &ctx.pipelines, &enc, q, k_view, v_view, pm, pl, po, out_sk2, scale, is_causal, causal_off, n_splits);
        enc.end();
        _ = try cb.commitAndWait();

        const ref_s = out_ref.hostSlice(u16).?;
        const sk1_s = out_sk1.hostSlice(u16).?;
        const sk2_s = out_sk2.hostSlice(u16).?;

        // 1. Strict 0-ULP bit-for-bit repeat determinism between split-K runs!
        try std.testing.expectEqualSlices(u16, sk1_s, sk2_s);

        // 2. Parity against single-stage reference (`denseSdpaBf16`) within bf16 rounding tolerance.
        var max_diff: f32 = 0.0;
        for (ref_s, sk1_s) |rv, sv| {
            const rf = qs.bf16ToF32(rv);
            const sf = qs.bf16ToF32(sv);
            try std.testing.expect(std.math.isFinite(sf));
            const d = @abs(rf - sf);
            if (d > max_diff) max_diff = d;
        }
        try std.testing.expect(max_diff <= 0.015);
    }
}

test "gpu: denseSdpaSplitKBf16 contract rejects single-clause k/v/out mismatches" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    var arena = try qs.Arena.init(ctx.dev, 16 * 1024 * 1024);
    defer arena.deinit();

    const B: i32 = 1;
    const HQ: i32 = 4;
    const HKV: i32 = 2;
    const SQ: i32 = 2;
    const SK: i32 = 64;
    const D: i32 = 64;
    const n_splits: u32 = 4;
    const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(D)));

    const q = try arena.allocTensor(&.{ B, HQ, SQ, D }, .bfloat16);
    const k = try arena.allocTensor(&.{ B, HKV, SK, D }, .bfloat16);
    const v = try arena.allocTensor(&.{ B, HKV, SK, D }, .bfloat16);
    const out = try arena.allocTensor(&.{ B, HQ, SQ, D }, .bfloat16);
    const pm = try arena.allocTensor(&.{ B, HQ, SQ, @intCast(n_splits) }, .float32);
    const pl = try arena.allocTensor(&.{ B, HQ, SQ, @intCast(n_splits) }, .float32);
    const po = try arena.allocTensor(&.{ B, HQ, SQ, @intCast(n_splits), D }, .float32);
    const po_bf16 = try arena.allocTensor(&.{ B, HQ, SQ, @intCast(n_splits), D }, .bfloat16);

    // Ten single-clause k/v/out shape mismatches on denseSdpaSplitKBf16.
    const k_bad_b = try arena.allocTensor(&.{ B + 1, HKV, SK, D }, .bfloat16);
    const k_bad_d = try arena.allocTensor(&.{ B, HKV, SK, D / 2 }, .bfloat16);
    const v_bad_b = try arena.allocTensor(&.{ B + 1, HKV, SK, D }, .bfloat16);
    const v_bad_hkv = try arena.allocTensor(&.{ B, HKV + 2, SK, D }, .bfloat16);
    const v_bad_sk = try arena.allocTensor(&.{ B, HKV, SK / 2, D }, .bfloat16);
    const v_bad_d = try arena.allocTensor(&.{ B, HKV, SK, D / 2 }, .bfloat16);
    const o_bad_b = try arena.allocTensor(&.{ B + 1, HQ, SQ, D }, .bfloat16);
    const o_bad_hq = try arena.allocTensor(&.{ B, HQ / 2, SQ, D }, .bfloat16);
    const o_bad_sq = try arena.allocTensor(&.{ B, HQ, SQ + 2, D }, .bfloat16);
    const o_bad_d = try arena.allocTensor(&.{ B, HQ, SQ, D / 2 }, .bfloat16);

    const shape_cases = [_]struct { kt: qs.Tensor, vt: qs.Tensor, ot: qs.Tensor }{
        .{ .kt = k_bad_b, .vt = v, .ot = out },
        .{ .kt = k_bad_d, .vt = v, .ot = out },
        .{ .kt = k, .vt = v_bad_b, .ot = out },
        .{ .kt = k, .vt = v_bad_hkv, .ot = out },
        .{ .kt = k, .vt = v_bad_sk, .ot = out },
        .{ .kt = k, .vt = v_bad_d, .ot = out },
        .{ .kt = k, .vt = v, .ot = o_bad_b },
        .{ .kt = k, .vt = v, .ot = o_bad_hq },
        .{ .kt = k, .vt = v, .ot = o_bad_sq },
        .{ .kt = k, .vt = v, .ot = o_bad_d },
    };

    for (shape_cases) |sc| {
        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        const res = qs.ops.denseSdpaSplitKBf16(ctx.dev, &ctx.pipelines, &enc, q, sc.kt, sc.vt, pm, pl, po, sc.ot, scale, false, 0, n_splits);
        enc.end();
        _ = try cb.commitAndWait();
        try std.testing.expectError(qs.Error.InvalidShape, res);
    }

    // Sibling SDPA entry points must refuse single-clause k/v/out mismatches as well.
    {
        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        const r_dense = qs.ops.denseSdpaBf16(ctx.dev, &ctx.pipelines, &enc, q, k, v_bad_sk, out, scale, false, 0);
        const r_2pass = qs.ops.denseSdpaMlx2PassBf16(ctx.dev, &ctx.pipelines, &enc, q, k, v, po_bf16, pm, pl, o_bad_sq, scale, false, 0, n_splits);
        const r_prefill = qs.ops.flashSdpaPrefillBf16(ctx.dev, &ctx.pipelines, &enc, q, k_bad_d, v, out, scale, false, 0);
        enc.end();
        _ = try cb.commitAndWait();
        try std.testing.expectError(qs.Error.InvalidShape, r_dense);
        try std.testing.expectError(qs.Error.InvalidShape, r_2pass);
        try std.testing.expectError(qs.Error.InvalidShape, r_prefill);
    }

    // Single-clause dtype and layout mismatches on k/v/out.
    const k_f32 = try arena.allocTensor(&.{ B, HKV, SK, D }, .float32);
    const v_f32 = try arena.allocTensor(&.{ B, HKV, SK, D }, .float32);
    const o_f32 = try arena.allocTensor(&.{ B, HQ, SQ, D }, .float32);
    var k_bad_stride = try arena.allocTensor(&.{ B, HKV, SK, D * 2 }, .bfloat16);
    k_bad_stride.shape[3] = D;
    k_bad_stride.strides[3] = 2;
    var o_strided = try arena.allocTensor(&.{ B, HQ, SQ * 2, D }, .bfloat16);
    o_strided.shape[2] = SQ;
    o_strided.strides[2] = D * 2;
    {
        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        const r_kd = qs.ops.denseSdpaSplitKBf16(ctx.dev, &ctx.pipelines, &enc, q, k_f32, v, pm, pl, po, out, scale, false, 0, n_splits);
        const r_vd = qs.ops.denseSdpaSplitKBf16(ctx.dev, &ctx.pipelines, &enc, q, k, v_f32, pm, pl, po, out, scale, false, 0, n_splits);
        const r_od = qs.ops.denseSdpaSplitKBf16(ctx.dev, &ctx.pipelines, &enc, q, k, v, pm, pl, po, o_f32, scale, false, 0, n_splits);
        const r_ks = qs.ops.denseSdpaSplitKBf16(ctx.dev, &ctx.pipelines, &enc, q, k_bad_stride, v, pm, pl, po, out, scale, false, 0, n_splits);
        const r_os = qs.ops.denseSdpaSplitKBf16(ctx.dev, &ctx.pipelines, &enc, q, k, v, pm, pl, po, o_strided, scale, false, 0, n_splits);
        enc.end();
        _ = try cb.commitAndWait();
        try std.testing.expectError(qs.Error.InvalidDType, r_kd);
        try std.testing.expectError(qs.Error.InvalidDType, r_vd);
        try std.testing.expectError(qs.Error.InvalidDType, r_od);
        try std.testing.expectError(qs.Error.InvalidShape, r_ks);
        try std.testing.expectError(qs.Error.InvalidShape, r_os);
    }

    // Valid control succeeds cleanly.
    {
        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try qs.ops.denseSdpaSplitKBf16(ctx.dev, &ctx.pipelines, &enc, q, k, v, pm, pl, po, out, scale, false, 0, n_splits);
        enc.end();
        _ = try cb.commitAndWait();
    }
}

test "gpu: denseSdpaSplitKBf16 contract rejects undersized/wrong-dtype/strided partials without sentinel overwrite" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    var arena = try qs.Arena.init(ctx.dev, 16 * 1024 * 1024);
    defer arena.deinit();

    const B: i32 = 1;
    const HQ: i32 = 4;
    const HKV: i32 = 2;
    const SQ: i32 = 2;
    const SK: i32 = 64;
    const D: i32 = 64;
    const n_splits: u32 = 4;
    const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(D)));
    const SENTINEL: u32 = 0xDEADBEEF;

    const q = try arena.allocTensor(&.{ B, HQ, SQ, D }, .bfloat16);
    const k = try arena.allocTensor(&.{ B, HKV, SK, D }, .bfloat16);
    const v = try arena.allocTensor(&.{ B, HKV, SK, D }, .bfloat16);
    const out = try arena.allocTensor(&.{ B, HQ, SQ, D }, .bfloat16);
    for (q.hostSlice(u16).?) |*x| x.* = qs.f32ToBf16(0.5);
    for (k.hostSlice(u16).?) |*x| x.* = qs.f32ToBf16(0.5);
    for (v.hostSlice(u16).?) |*x| x.* = qs.f32ToBf16(0.25);

    const ml_full_elems: usize = @intCast(B * HQ * SQ * @as(i32, @intCast(n_splits)));
    const po_full_elems: usize = ml_full_elems * @as(usize, @intCast(D));
    const po_short_elems: usize = @intCast(B * HQ * SQ * @as(i32, @intCast(n_splits - 1)) * D);
    const guard_elems: usize = @intCast(B * HQ * SQ * D);

    const pm_valid = try arena.allocTensor(&.{ B, HQ, SQ, @intCast(n_splits) }, .float32);
    const pl_valid = try arena.allocTensor(&.{ B, HQ, SQ, @intCast(n_splits) }, .float32);
    const po_backing = try arena.allocTensor(&.{@intCast(po_full_elems + guard_elems)}, .float32);
    const po_words = po_backing.hostSlice(u32).?;
    @memset(po_words, SENTINEL);

    // 1. partial_o one split short: must be refused and leave the trailing sentinel guard untouched.
    {
        const po_short = try qs.Tensor.initContiguous(
            po_backing.mtl_buf,
            po_backing.byte_offset,
            po_backing.host_ptr,
            &.{ B, HQ, SQ, @intCast(n_splits - 1), D },
            .float32,
        );
        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        const res = qs.ops.denseSdpaSplitKBf16(ctx.dev, &ctx.pipelines, &enc, q, k, v, pm_valid, pl_valid, po_short, out, scale, false, 0, n_splits);
        enc.end();
        _ = try cb.commitAndWait();
        try std.testing.expectError(qs.Error.InvalidShape, res);
        for (po_words[po_short_elems .. po_short_elems + guard_elems]) |w| {
            try std.testing.expectEqual(SENTINEL, w);
        }
    }

    // 2. partial_m and partial_l undersized by one element: refused, trailing sentinel untouched.
    const ml_backing = try arena.allocTensor(&.{@intCast(ml_full_elems + 64)}, .float32);
    const ml_words = ml_backing.hostSlice(u32).?;
    @memset(ml_words, SENTINEL);
    const ml_short = try qs.Tensor.initContiguous(
        ml_backing.mtl_buf,
        ml_backing.byte_offset,
        ml_backing.host_ptr,
        &.{@intCast(ml_full_elems - 1)},
        .float32,
    );
    const po_valid = try qs.Tensor.initContiguous(
        po_backing.mtl_buf,
        po_backing.byte_offset,
        po_backing.host_ptr,
        &.{ B, HQ, SQ, @intCast(n_splits), D },
        .float32,
    );
    {
        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        const r_pm = qs.ops.denseSdpaSplitKBf16(ctx.dev, &ctx.pipelines, &enc, q, k, v, ml_short, pl_valid, po_valid, out, scale, false, 0, n_splits);
        const r_pl = qs.ops.denseSdpaSplitKBf16(ctx.dev, &ctx.pipelines, &enc, q, k, v, pm_valid, ml_short, po_valid, out, scale, false, 0, n_splits);
        enc.end();
        _ = try cb.commitAndWait();
        try std.testing.expectError(qs.Error.InvalidShape, r_pm);
        try std.testing.expectError(qs.Error.InvalidShape, r_pl);
        for (ml_words[ml_full_elems - 1 .. ml_full_elems + 64]) |w| {
            try std.testing.expectEqual(SENTINEL, w);
        }
        for (po_words) |w| {
            try std.testing.expectEqual(SENTINEL, w);
        }
    }

    // 3. Wrong dtype on partial_o / partial_m / partial_l -> InvalidDType, sentinel untouched.
    const po_bf16 = try arena.allocTensor(&.{ B, HQ, SQ, @intCast(n_splits), D }, .bfloat16);
    const pm_bf16 = try arena.allocTensor(&.{ B, HQ, SQ, @intCast(n_splits) }, .bfloat16);
    const pl_bf16 = try arena.allocTensor(&.{ B, HQ, SQ, @intCast(n_splits) }, .bfloat16);
    {
        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        const r_po = qs.ops.denseSdpaSplitKBf16(ctx.dev, &ctx.pipelines, &enc, q, k, v, pm_valid, pl_valid, po_bf16, out, scale, false, 0, n_splits);
        const r_pm = qs.ops.denseSdpaSplitKBf16(ctx.dev, &ctx.pipelines, &enc, q, k, v, pm_bf16, pl_valid, po_valid, out, scale, false, 0, n_splits);
        const r_pl = qs.ops.denseSdpaSplitKBf16(ctx.dev, &ctx.pipelines, &enc, q, k, v, pm_valid, pl_bf16, po_valid, out, scale, false, 0, n_splits);
        enc.end();
        _ = try cb.commitAndWait();
        try std.testing.expectError(qs.Error.InvalidDType, r_po);
        try std.testing.expectError(qs.Error.InvalidDType, r_pm);
        try std.testing.expectError(qs.Error.InvalidDType, r_pl);
        for (po_words) |w| {
            try std.testing.expectEqual(SENTINEL, w);
        }
    }

    // 4. Non-contiguous partial_o / partial_m / partial_l -> InvalidShape, sentinel untouched.
    var po_strided = po_valid;
    po_strided.strides[3] = D * 2;
    var pm_strided = pm_valid;
    pm_strided.strides[3] = 2;
    var pl_strided = pl_valid;
    pl_strided.strides[3] = 2;
    {
        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        const r_po = qs.ops.denseSdpaSplitKBf16(ctx.dev, &ctx.pipelines, &enc, q, k, v, pm_valid, pl_valid, po_strided, out, scale, false, 0, n_splits);
        const r_pm = qs.ops.denseSdpaSplitKBf16(ctx.dev, &ctx.pipelines, &enc, q, k, v, pm_strided, pl_valid, po_valid, out, scale, false, 0, n_splits);
        const r_pl = qs.ops.denseSdpaSplitKBf16(ctx.dev, &ctx.pipelines, &enc, q, k, v, pm_valid, pl_strided, po_valid, out, scale, false, 0, n_splits);
        enc.end();
        _ = try cb.commitAndWait();
        try std.testing.expectError(qs.Error.InvalidShape, r_po);
        try std.testing.expectError(qs.Error.InvalidShape, r_pm);
        try std.testing.expectError(qs.Error.InvalidShape, r_pl);
        for (po_words) |w| {
            try std.testing.expectEqual(SENTINEL, w);
        }
    }

    // 5. Valid control: full-sized partial_o writes only within [0, po_full_elems) and leaves trailing sentinel intact.
    {
        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try qs.ops.denseSdpaSplitKBf16(ctx.dev, &ctx.pipelines, &enc, q, k, v, pm_valid, pl_valid, po_valid, out, scale, false, 0, n_splits);
        enc.end();
        _ = try cb.commitAndWait();
        for (po_words[po_full_elems .. po_full_elems + guard_elems]) |w| {
            try std.testing.expectEqual(SENTINEL, w);
        }
    }
}

test "gpu: Wave 5 denseSdpaBf16 (B=1, HQ=16, HKV=2, SQ=15, SK=15, D=256 causal) MathOrder fast_lossless & mlx parity + 0-ULP determinism" {
    defer qs.types.setMathOrder(null);

    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    var arena = try ctx.createArena(16 * 1024 * 1024);
    defer arena.deinit();

    const B: i32 = 1;
    const HQ: i32 = 16;
    const HKV: i32 = 2;
    const SQ: i32 = 15;
    const SK: i32 = 15;
    const D: i32 = 256;
    const hq_u: usize = @intCast(HQ);
    const sq_u: usize = @intCast(SQ);
    const sk_u: usize = @intCast(SK);
    const d_u: usize = @intCast(D);
    const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(D)));
    const causal_off: u32 = 0;

    const q = try arena.allocTensor(&.{ B, HQ, SQ, D }, .bfloat16);
    const k = try arena.allocTensor(&.{ B, HKV, SK, D }, .bfloat16);
    const v = try arena.allocTensor(&.{ B, HKV, SK, D }, .bfloat16);
    const o1 = try arena.allocTensor(&.{ B, HQ, SQ, D }, .bfloat16);
    const o2 = try arena.allocTensor(&.{ B, HQ, SQ, D }, .bfloat16);

    var rng: u64 = 0xfeed_5566_7788_99aa;
    const qs_s = q.hostSlice(u16).?;
    const ks_s = k.hostSlice(u16).?;
    const vs_s = v.hostSlice(u16).?;
    for (qs_s) |*x| x.* = qs.f32ToBf16(randUniform(&rng, -0.5, 0.5));
    for (ks_s) |*x| x.* = qs.f32ToBf16(randUniform(&rng, -0.5, 0.5));
    for (vs_s) |*x| x.* = qs.f32ToBf16(randUniform(&rng, -0.5, 0.5));

    // Compute CPU FP32 reference once.
    const ref_o = try std.testing.allocator.alloc(f32, hq_u * sq_u * d_u);
    defer std.testing.allocator.free(ref_o);
    for (0..hq_u) |hq| {
        const hkv = hq / (hq_u / @as(usize, @intCast(HKV)));
        for (0..sq_u) |sq| {
            const max_k = @min(sk_u, causal_off + sq + 1);
            var scores: [15]f32 = undefined;
            var m_max: f32 = -std.math.inf(f32);
            for (0..max_k) |sk| {
                var dot: f32 = 0.0;
                for (0..d_u) |d_idx| {
                    const qv = qs.bf16ToF32(qs_s[(hq * sq_u + sq) * d_u + d_idx]);
                    const kv = qs.bf16ToF32(ks_s[(hkv * sk_u + sk) * d_u + d_idx]);
                    dot += qv * kv;
                }
                scores[sk] = dot * scale;
                if (scores[sk] > m_max) m_max = scores[sk];
            }
            var l_sum: f32 = 0.0;
            for (0..max_k) |sk| {
                scores[sk] = @exp(scores[sk] - m_max);
                l_sum += scores[sk];
            }
            for (0..d_u) |d_idx| {
                var acc: f32 = 0.0;
                for (0..max_k) |sk| {
                    const vv = qs.bf16ToF32(vs_s[(hkv * sk_u + sk) * d_u + d_idx]);
                    acc += (scores[sk] / l_sum) * vv;
                }
                ref_o[(hq * sq_u + sq) * d_u + d_idx] = acc;
            }
        }
    }

    const orders = [_]qs.types.MathOrder{ .fast_lossless, .mlx };
    for (orders) |ord| {
        qs.types.setMathOrder(ord);
        try std.testing.expectEqual(ord, try qs.types.getMathOrder());

        inline for (.{ o1, o2 }) |dst| {
            var cb = try ctx.beginCommandBuffer(true);
            var enc = try cb.beginCompute();
            try qs.ops.denseSdpaBf16(ctx.dev, &ctx.pipelines, &enc, q, k, v, dst, scale, true, causal_off);
            enc.end();
            _ = try cb.commitAndWait();
        }

        const o1s = o1.hostSlice(u16).?;
        const o2s = o2.hostSlice(u16).?;
        try std.testing.expectEqualSlices(u16, o1s, o2s);

        var max_err: f32 = 0.0;
        for (0..hq_u * sq_u * d_u) |idx| {
            const got = qs.bf16ToF32(o1s[idx]);
            try std.testing.expect(std.math.isFinite(got));
            max_err = @max(max_err, @abs(ref_o[idx] - got));
        }
        try std.testing.expect(max_err < 0.01);
    }
}

test "gpu: #568 ops.sdpa fast_lossless decode & prefill bit-exact vs MathOrder.mlx" {
    defer qs.types.setMathOrder(null);

    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    var arena = try ctx.createArena(64 * 1024 * 1024);
    defer arena.deinit();

    var rng: u64 = 0x0568_5D9A_1234_ABCD;

    // 1. Decode (SQ=1, SK=512, HQ=16, HKV=2, D=256): non-causal and causal (offset=511).
    {
        const scale: f32 = 1.0 / @sqrt(@as(f32, 256.0));
        const q = try arena.allocTensor(&.{ 1, 16, 1, 256 }, .bfloat16);
        const k = try arena.allocTensor(&.{ 1, 2, 512, 256 }, .bfloat16);
        const v = try arena.allocTensor(&.{ 1, 2, 512, 256 }, .bfloat16);
        const o_fast = try arena.allocTensor(&.{ 1, 16, 1, 256 }, .bfloat16);
        const o_mlx = try arena.allocTensor(&.{ 1, 16, 1, 256 }, .bfloat16);
        for (q.hostSlice(u16).?) |*x| x.* = qs.f32ToBf16(randUniform(&rng, -0.5, 0.5));
        for (k.hostSlice(u16).?) |*x| x.* = qs.f32ToBf16(randUniform(&rng, -0.5, 0.5));
        for (v.hostSlice(u16).?) |*x| x.* = qs.f32ToBf16(randUniform(&rng, -0.5, 0.5));

        for ([_]struct { causal: bool, off: u32 }{
            .{ .causal = false, .off = 0 },
            .{ .causal = true, .off = 511 },
        }) |cs| {
            qs.types.setMathOrder(.fast_lossless);
            {
                var cb = try ctx.beginCommandBuffer(true);
                var enc = try cb.beginCompute();
                try qs.ops.sdpa(ctx.dev, &ctx.pipelines, &enc, q, k, v, o_fast, scale, cs.causal, cs.off);
                enc.end();
                _ = try cb.commitAndWait();
            }
            qs.types.setMathOrder(.mlx);
            {
                var cb = try ctx.beginCommandBuffer(true);
                var enc = try cb.beginCompute();
                try qs.ops.sdpa(ctx.dev, &ctx.pipelines, &enc, q, k, v, o_mlx, scale, cs.causal, cs.off);
                enc.end();
                _ = try cb.commitAndWait();
            }
            try std.testing.expectEqualSlices(u16, o_mlx.hostSlice(u16).?, o_fast.hostSlice(u16).?);
        }
    }

    // 2. Prefill (D=256 SQ=512 SK=512 causal; D=128/64 SQ=32 SK=64 causal offset=32):
    //    native `ops.sdpa` routes through `mlx_nax_sdpa.fullSdpaMlxNaxWithOffset` with the
    //    caller's `MathOrder` math mode and matches `mlx_nax_sdpa.fullSdpaMlxNax` bit-for-bit
    //    under the same `MathOrder` (`.fast_lossless` -> `.fast`; `.mlx` -> `.precise`).
    if (try checkOptionalNaxSection(ctx.dev.info, "#568 ops.sdpa NAX prefill")) {
        for ([_]struct { sq: i32, sk: i32, d: i32, off: u32 }{
            .{ .sq = 512, .sk = 512, .d = 256, .off = 0 },
            .{ .sq = 64, .sk = 128, .d = 256, .off = 64 },
            .{ .sq = 32, .sk = 64, .d = 128, .off = 32 },
            .{ .sq = 32, .sk = 64, .d = 64, .off = 32 },
        }) |cs| {
            try arena.reset();
            const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(cs.d)));
            const q = try arena.allocTensor(&.{ 1, 16, cs.sq, cs.d }, .bfloat16);
            const k = try arena.allocTensor(&.{ 1, 2, cs.sk, cs.d }, .bfloat16);
            const v = try arena.allocTensor(&.{ 1, 2, cs.sk, cs.d }, .bfloat16);
            const o_native = try arena.allocTensor(&.{ 1, 16, cs.sq, cs.d }, .bfloat16);
            const o_ref = try arena.allocTensor(&.{ 1, 16, cs.sq, cs.d }, .bfloat16);
            for (q.hostSlice(u16).?) |*x| x.* = qs.f32ToBf16(randUniform(&rng, -0.5, 0.5));
            for (k.hostSlice(u16).?) |*x| x.* = qs.f32ToBf16(randUniform(&rng, -0.5, 0.5));
            for (v.hostSlice(u16).?) |*x| x.* = qs.f32ToBf16(randUniform(&rng, -0.5, 0.5));

            for ([_]qs.types.MathOrder{ .fast_lossless, .mlx }) |ord| {
                qs.types.setMathOrder(ord);
                {
                    var cb = try ctx.beginCommandBuffer(true);
                    var enc = try cb.beginCompute();
                    try qs.ops.flashSdpaPrefillBf16(ctx.dev, &ctx.pipelines, &enc, q, k, v, o_native, scale, true, cs.off);
                    enc.end();
                    _ = try cb.commitAndWait();
                }
                {
                    var cb = try ctx.beginCommandBuffer(true);
                    var enc = try cb.beginCompute();
                    try qs.mlx_nax_sdpa.fullSdpaMlxNax(ctx.dev, &ctx.pipelines, &enc, q, k, v, o_ref, scale, true);
                    enc.end();
                    _ = try cb.commitAndWait();
                }
                try std.testing.expectEqualSlices(u16, o_ref.hostSlice(u16).?, o_native.hostSlice(u16).?);
            }

            // Also verify `ops.sdpa` routes `SQ >= 16` under `.fast_lossless` identically to `fullSdpaMlxNax`.
            qs.types.setMathOrder(.fast_lossless);
            {
                var cb = try ctx.beginCommandBuffer(true);
                var enc = try cb.beginCompute();
                try qs.ops.sdpa(ctx.dev, &ctx.pipelines, &enc, q, k, v, o_native, scale, true, cs.off);
                enc.end();
                _ = try cb.commitAndWait();
            }
            {
                var cb = try ctx.beginCommandBuffer(true);
                var enc = try cb.beginCompute();
                try qs.mlx_nax_sdpa.fullSdpaMlxNax(ctx.dev, &ctx.pipelines, &enc, q, k, v, o_ref, scale, true);
                enc.end();
                _ = try cb.commitAndWait();
            }
            try std.testing.expectEqualSlices(u16, o_ref.hostSlice(u16).?, o_native.hostSlice(u16).?);
        }

        // 2b. Explicit non-(SK - SQ) causal_offset proof (R1):
        //     SK=128, SQ=32, causal_offset=40 (!= SK - SQ = 96) across D in {64, 128, 256}.
        //     Keys past offset + SQ = 72 are fully masked, so `flashSdpaPrefillBf16` on SK=128
        //     with offset=40 must match `fullSdpaMlxNax` on K/V sliced to the first 72 keys bit for bit.
        for ([_]i32{ 64, 128, 256 }) |d| {
            try arena.reset();
            const sq: i32 = 32;
            const sk_full: i32 = 128;
            const off: u32 = 40;
            const sk_slice: i32 = @as(i32, @intCast(off)) + sq; // 72
            const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(d)));

            const q = try arena.allocTensor(&.{ 1, 16, sq, d }, .bfloat16);
            const k_full = try arena.allocTensor(&.{ 1, 2, sk_full, d }, .bfloat16);
            const v_full = try arena.allocTensor(&.{ 1, 2, sk_full, d }, .bfloat16);
            const k_72 = try arena.allocTensor(&.{ 1, 2, sk_slice, d }, .bfloat16);
            const v_72 = try arena.allocTensor(&.{ 1, 2, sk_slice, d }, .bfloat16);
            const o_off40 = try arena.allocTensor(&.{ 1, 16, sq, d }, .bfloat16);
            const o_ref72 = try arena.allocTensor(&.{ 1, 16, sq, d }, .bfloat16);
            const o_off96 = try arena.allocTensor(&.{ 1, 16, sq, d }, .bfloat16);

            for (q.hostSlice(u16).?) |*x| x.* = qs.f32ToBf16(randUniform(&rng, -0.5, 0.5));
            for (k_full.hostSlice(u16).?) |*x| x.* = qs.f32ToBf16(randUniform(&rng, -0.5, 0.5));
            for (v_full.hostSlice(u16).?) |*x| x.* = qs.f32ToBf16(randUniform(&rng, -0.5, 0.5));

            const d_u: usize = @intCast(d);
            const kf_s = k_full.hostSlice(u16).?;
            const vf_s = v_full.hostSlice(u16).?;
            const k72_s = k_72.hostSlice(u16).?;
            const v72_s = v_72.hostSlice(u16).?;
            for (0..2) |h| {
                const src_off = h * @as(usize, @intCast(sk_full)) * d_u;
                const dst_off = h * @as(usize, @intCast(sk_slice)) * d_u;
                const len = @as(usize, @intCast(sk_slice)) * d_u;
                @memcpy(k72_s[dst_off .. dst_off + len], kf_s[src_off .. src_off + len]);
                @memcpy(v72_s[dst_off .. dst_off + len], vf_s[src_off .. src_off + len]);
            }

            for ([_]qs.types.MathOrder{ .fast_lossless, .mlx }) |ord| {
                qs.types.setMathOrder(ord);
                {
                    var cb = try ctx.beginCommandBuffer(true);
                    var enc = try cb.beginCompute();
                    try qs.ops.flashSdpaPrefillBf16(ctx.dev, &ctx.pipelines, &enc, q, k_full, v_full, o_off40, scale, true, off);
                    enc.end();
                    _ = try cb.commitAndWait();
                }
                {
                    var cb = try ctx.beginCommandBuffer(true);
                    var enc = try cb.beginCompute();
                    try qs.mlx_nax_sdpa.fullSdpaMlxNax(ctx.dev, &ctx.pipelines, &enc, q, k_72, v_72, o_ref72, scale, true);
                    enc.end();
                    _ = try cb.commitAndWait();
                }
                try std.testing.expectEqualSlices(u16, o_ref72.hostSlice(u16).?, o_off40.hostSlice(u16).?);
            }

            // Negative sensitivity check: using SK - SQ = 96 must differ from offset = 40.
            qs.types.setMathOrder(.fast_lossless);
            {
                var cb = try ctx.beginCommandBuffer(true);
                var enc = try cb.beginCompute();
                try qs.ops.flashSdpaPrefillBf16(ctx.dev, &ctx.pipelines, &enc, q, k_full, v_full, o_off96, scale, true, @intCast(sk_full - sq));
                enc.end();
                _ = try cb.commitAndWait();
            }
            try std.testing.expect(!std.mem.eql(u16, o_off40.hostSlice(u16).?, o_off96.hostSlice(u16).?));
        }
    }

    // 3. Portable fallback for non-{64,128,256} D=96 prefill (SQ=32, SK=32 causal).
    {
        try arena.reset();
        const scale: f32 = 1.0 / @sqrt(@as(f32, 96.0));
        const q = try arena.allocTensor(&.{ 1, 4, 32, 96 }, .bfloat16);
        const k = try arena.allocTensor(&.{ 1, 2, 32, 96 }, .bfloat16);
        const v = try arena.allocTensor(&.{ 1, 2, 32, 96 }, .bfloat16);
        const o = try arena.allocTensor(&.{ 1, 4, 32, 96 }, .bfloat16);
        for (q.hostSlice(u16).?) |*x| x.* = qs.f32ToBf16(randUniform(&rng, -0.5, 0.5));
        for (k.hostSlice(u16).?) |*x| x.* = qs.f32ToBf16(randUniform(&rng, -0.5, 0.5));
        for (v.hostSlice(u16).?) |*x| x.* = qs.f32ToBf16(randUniform(&rng, -0.5, 0.5));
        qs.types.setMathOrder(.fast_lossless);
        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try qs.ops.sdpa(ctx.dev, &ctx.pipelines, &enc, q, k, v, o, scale, true, 0);
        enc.end();
        _ = try cb.commitAndWait();
        for (o.hostSlice(u16).?) |bits| {
            try std.testing.expect(std.math.isFinite(qs.bf16ToF32(bits)));
        }
    }
}
