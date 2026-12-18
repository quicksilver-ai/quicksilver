// SPDX-License-Identifier: Apache-2.0
//! `#520` Decision D5 kernel microbench A/B: `.fast` (Arm A, control) vs `.precise` (Arm B, candidate)
//! under `MathOrder.fast_lossless` across all 7 production compile sites at Qwen4 served shapes.
//!
//! Uses `microbench_core` (`timePairSubmit`, interleaved A B B A, GPU timestamps) with fail-closed
//! engagement checks (`PipelineCache.assertAllMathMode(.fast)` vs `.precise` on separate caches).
//! Run with `-Dprecompile-metal=false` so both arms JIT-compile cleanly through `qs_metal.m`.

const std = @import("std");
const qs = @import("quicksilver");
const mb = @import("microbench_core");
const h = @import("harness.zig");
const ctl = @import("controls.zig");
const sign_lut = @import("../reference/turbonax/sign_lut.zig");

const D5Bench = struct {
    fn submitOnCache(
        qctx: *qs.Context,
        cache: *qs.PipelineCache,
        ctx: anytype,
        comptime encode_fn: fn (@TypeOf(ctx), *qs.PipelineCache, *qs.Encoder) anyerror!void,
    ) !void {
        var cb = try qctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try encode_fn(ctx, cache, &enc);
        enc.end();
        _ = try cb.commitAndWait();
    }

    fn racePair(
        key: []const u8,
        dtype: []const u8,
        qctx: *qs.Context,
        ctx: anytype,
        comptime encode_a: fn (@TypeOf(ctx), *qs.PipelineCache, *qs.Encoder) anyerror!void,
        comptime encode_b: fn (@TypeOf(ctx), *qs.PipelineCache, *qs.Encoder) anyerror!void,
        comptime check_fn: fn (@TypeOf(ctx)) h.BitCmp,
    ) !void {
        var cache_fast = qs.PipelineCache.init(std.testing.allocator);
        defer cache_fast.deinit();
        var cache_precise = qs.PipelineCache.init(std.testing.allocator);
        defer cache_precise.deinit();

        const Wrap = struct {
            qctx: *qs.Context,
            cache_fast: *qs.PipelineCache,
            cache_precise: *qs.PipelineCache,
            inner: @TypeOf(ctx),
            cmp: h.BitCmp = .{ .same = false },

            fn runFast(w: *@This()) anyerror!void {
                qs.types.setMathOrder(.fast_lossless);
                qs.types.d5_force_precise_fast_lossless = false;
                try submitOnCache(w.qctx, w.cache_fast, w.inner, encode_a);
            }
            fn runPrecise(w: *@This()) anyerror!void {
                qs.types.setMathOrder(.fast_lossless);
                qs.types.d5_force_precise_fast_lossless = true;
                try submitOnCache(w.qctx, w.cache_precise, w.inner, encode_b);
            }
            fn last(w: *@This()) void {
                w.cmp = check_fn(w.inner);
            }
        };

        var wrap: Wrap = .{
            .qctx = qctx,
            .cache_fast = &cache_fast,
            .cache_precise = &cache_precise,
            .inner = ctx,
        };

        // Fail-closed engagement proof: compile & run each arm once and assert every PSO in
        // `cache_fast` compiled `.fast` while every PSO in `cache_precise` compiled `.precise`.
        try wrap.runFast();
        try cache_fast.assertAllMathMode(.fast);
        try wrap.runPrecise();
        try cache_precise.assertAllMathMode(.precise);
        wrap.last();
        if (std.c.getenv("QS_D3D5_SMOKE_ONLY") != null) {
            qs.types.d5_force_precise_fast_lossless = false;
            qs.types.setMathOrder(null);
            std.debug.print("D5_SMOKE key={s} bits={s}\n", .{ key, if (wrap.cmp.same) "same" else "differ" });
            return;
        }

        const t = try mb.timePairSubmit(.{ .reference, .candidate }, &wrap, Wrap.runFast, Wrap.runPrecise, Wrap.last);
        qs.types.d5_force_precise_fast_lossless = false;
        qs.types.setMathOrder(null);

        mb.row(.{
            .shape = key,
            .arm = "fast",
            .format = dtype,
            .status = .timed,
            .t = t[0],
            .control_ns = t[0].med,
            .bits = .same,
        });
        mb.row(.{
            .shape = key,
            .arm = "precise",
            .format = dtype,
            .status = .timed,
            .t = t[1],
            .control_ns = t[0].med,
            .bits = if (wrap.cmp.same) .same else .differ,
        });
    }
};

fn makeQ4Weights(dev: qs.Device, n: i32, k: i32, seed: u64) !struct {
    wq: h.OwnedTensor,
    scales: h.OwnedTensor,
    biases: h.OwnedTensor,
} {
    const wq = try h.makeU32(dev, &.{ n, @divExact(k, 8) }, seed);
    errdefer {
        var tmp = wq;
        tmp.deinit();
    }
    const scales = try h.makeBf16(dev, &.{ n, @divExact(k, 64) }, seed +% 17, .normal);
    errdefer {
        var tmp = scales;
        tmp.deinit();
    }
    const biases = try h.makeBf16(dev, &.{ n, @divExact(k, 64) }, seed +% 31, .normal);
    return .{ .wq = wq, .scales = scales, .biases = biases };
}

fn makeQ2Weights(dev: qs.Device, n: i32, k: i32, seed: u64) !struct {
    wq: h.OwnedTensor,
    scales: h.OwnedTensor,
    biases: h.OwnedTensor,
} {
    const wq = try h.makeU32(dev, &.{ n, @divExact(k, 16) }, seed);
    errdefer {
        var tmp = wq;
        tmp.deinit();
    }
    const scales = try h.makeBf16(dev, &.{ n, @divExact(k, 64) }, seed +% 17, .normal);
    errdefer {
        var tmp = scales;
        tmp.deinit();
    }
    const biases = try h.makeBf16(dev, &.{ n, @divExact(k, 64) }, seed +% 31, .normal);
    return .{ .wq = wq, .scales = scales, .biases = biases };
}

test "D5 (#520): all 7 fast_lossless sites (.fast vs .precise) at Qwen4 served shapes" {
    const smoke_only = std.c.getenv("QS_D3D5_SMOKE_ONLY") != null;
    if (!smoke_only and !mb.init()) return error.SkipZigTest;
    defer {
        qs.types.d5_force_precise_fast_lossless = false;
        qs.types.setMathOrder(null);
    }
    std.debug.print("D5_BENCH start ({s})\n", .{mb.method});

    var qctx = try qs.Context.init(std.testing.allocator);
    defer qctx.deinit();
    const dev = qctx.dev;

    // ── Site 1: src/ops.zig:278 (getFastOpPso) ───────────────────────────────
    // 1a. bf16GemmNt small-N router M=8, N=256, K=2048
    {
        var x = try h.makeBf16(dev, &.{ 8, 2048 }, 0xD501_0001, .normal);
        defer x.deinit();
        var w = try h.makeBf16(dev, &.{ 256, 2048 }, 0xD501_0002, .normal);
        defer w.deinit();
        var oa = try h.allocZeroOut(dev, &.{ 8, 256 }, .bfloat16);
        defer oa.deinit();
        var ob = try h.allocZeroOut(dev, &.{ 8, 256 }, .bfloat16);
        defer ob.deinit();
        const C = struct {
            dev: qs.Device,
            x: qs.Tensor,
            w: qs.Tensor,
            oa: h.OwnedTensor,
            ob: h.OwnedTensor,
            fn encA(p: *@This(), c: *qs.PipelineCache, e: *qs.Encoder) anyerror!void {
                try qs.ops.bf16GemmNt(p.dev, c, e, p.x, p.w, p.oa.tensor);
            }
            fn encB(p: *@This(), c: *qs.PipelineCache, e: *qs.Encoder) anyerror!void {
                try qs.ops.bf16GemmNt(p.dev, c, e, p.x, p.w, p.ob.tensor);
            }
            fn check(p: *@This()) h.BitCmp {
                return h.compareTensorsBitExact(p.oa, p.ob);
            }
        };
        var ctx: C = .{ .dev = dev, .x = x.tensor, .w = w.tensor, .oa = oa, .ob = ob };
        try D5Bench.racePair("D5/site1_ops_bf16_gemm_nt_M8_N256_K2048", "bf16", &qctx, &ctx, C.encA, C.encB, C.check);
    }

    // 1b. bf16GemmNn small-N M=8, N=64, K=2048 (GDN in_proj_ab)
    {
        var x = try h.makeBf16(dev, &.{ 8, 2048 }, 0xD501_0011, .normal);
        defer x.deinit();
        var w = try h.makeBf16(dev, &.{ 2048, 64 }, 0xD501_0012, .normal);
        defer w.deinit();
        var oa = try h.allocZeroOut(dev, &.{ 8, 64 }, .bfloat16);
        defer oa.deinit();
        var ob = try h.allocZeroOut(dev, &.{ 8, 64 }, .bfloat16);
        defer ob.deinit();
        const C = struct {
            dev: qs.Device,
            x: qs.Tensor,
            w: qs.Tensor,
            oa: h.OwnedTensor,
            ob: h.OwnedTensor,
            fn encA(p: *@This(), c: *qs.PipelineCache, e: *qs.Encoder) anyerror!void {
                try qs.ops.bf16GemmNn(p.dev, c, e, p.x, p.w, p.oa.tensor);
            }
            fn encB(p: *@This(), c: *qs.PipelineCache, e: *qs.Encoder) anyerror!void {
                try qs.ops.bf16GemmNn(p.dev, c, e, p.x, p.w, p.ob.tensor);
            }
            fn check(p: *@This()) h.BitCmp {
                return h.compareTensorsBitExact(p.oa, p.ob);
            }
        };
        var ctx: C = .{ .dev = dev, .x = x.tensor, .w = w.tensor, .oa = oa, .ob = ob };
        try D5Bench.racePair("D5/site1_ops_bf16_gemm_nn_M8_N64_K2048", "bf16", &qctx, &ctx, C.encA, C.encB, C.check);
    }

    // 1c. q4G64Gemm decode M=1 and M=8, N=2560, K=2048
    for ([_]i32{ 1, 8 }) |m_dim| {
        var x = try h.makeBf16(dev, &.{ m_dim, 2048 }, 0xD501_0020 +% @as(u64, @intCast(m_dim)), .normal);
        defer x.deinit();
        var q4 = try makeQ4Weights(dev, 2560, 2048, 0xD501_0030);
        defer {
            q4.wq.deinit();
            q4.scales.deinit();
            q4.biases.deinit();
        }
        var oa = try h.allocZeroOut(dev, &.{ m_dim, 2560 }, .bfloat16);
        defer oa.deinit();
        var ob = try h.allocZeroOut(dev, &.{ m_dim, 2560 }, .bfloat16);
        defer ob.deinit();
        const C = struct {
            dev: qs.Device,
            x: qs.Tensor,
            wq: qs.Tensor,
            sc: qs.Tensor,
            bi: qs.Tensor,
            oa: h.OwnedTensor,
            ob: h.OwnedTensor,
            fn encA(p: *@This(), c: *qs.PipelineCache, e: *qs.Encoder) anyerror!void {
                try qs.ops.q4G64Gemm(p.dev, c, e, p.x, p.wq, p.sc, p.bi, p.oa.tensor);
            }
            fn encB(p: *@This(), c: *qs.PipelineCache, e: *qs.Encoder) anyerror!void {
                try qs.ops.q4G64Gemm(p.dev, c, e, p.x, p.wq, p.sc, p.bi, p.ob.tensor);
            }
            fn check(p: *@This()) h.BitCmp {
                return h.compareTensorsBitExact(p.oa, p.ob);
            }
        };
        var ctx: C = .{ .dev = dev, .x = x.tensor, .wq = q4.wq.tensor, .sc = q4.scales.tensor, .bi = q4.biases.tensor, .oa = oa, .ob = ob };
        var kbuf: [96]u8 = undefined;
        const key = try std.fmt.bufPrint(&kbuf, "D5/site1_ops_q4_g64_M{d}_N2560_K2048", .{m_dim});
        try D5Bench.racePair(key, "q4_g64", &qctx, &ctx, C.encA, C.encB, C.check);
    }

    // 1d. q2G64Gemm LM head decode M=1, N=248320, K=2048
    {
        var x = try h.makeBf16(dev, &.{ 1, 2048 }, 0xD501_0041, .normal);
        defer x.deinit();
        var q2 = try makeQ2Weights(dev, 248320, 2048, 0xD501_0042);
        defer {
            q2.wq.deinit();
            q2.scales.deinit();
            q2.biases.deinit();
        }
        var oa = try h.allocZeroOut(dev, &.{ 1, 248320 }, .bfloat16);
        defer oa.deinit();
        var ob = try h.allocZeroOut(dev, &.{ 1, 248320 }, .bfloat16);
        defer ob.deinit();
        const C = struct {
            dev: qs.Device,
            x: qs.Tensor,
            wq: qs.Tensor,
            sc: qs.Tensor,
            bi: qs.Tensor,
            oa: h.OwnedTensor,
            ob: h.OwnedTensor,
            fn encA(p: *@This(), c: *qs.PipelineCache, e: *qs.Encoder) anyerror!void {
                try qs.ops.q2G64GemmWithScratch(p.dev, c, e, p.x, p.wq, p.sc, p.bi, p.oa.tensor, null);
            }
            fn encB(p: *@This(), c: *qs.PipelineCache, e: *qs.Encoder) anyerror!void {
                try qs.ops.q2G64GemmWithScratch(p.dev, c, e, p.x, p.wq, p.sc, p.bi, p.ob.tensor, null);
            }
            fn check(p: *@This()) h.BitCmp {
                return h.compareTensorsBitExact(p.oa, p.ob);
            }
        };
        var ctx: C = .{ .dev = dev, .x = x.tensor, .wq = q2.wq.tensor, .sc = q2.scales.tensor, .bi = q2.biases.tensor, .oa = oa, .ob = ob };
        try D5Bench.racePair("D5/site1_ops_q2_g64_lm_M1_N248320_K2048", "q2_g64", &qctx, &ctx, C.encA, C.encB, C.check);
    }

    // ── Site 2: src/ops.zig:287 (getNaxOpPso) ────────────────────────────────
    // 2a. bf16GemmNt NAX prefill M=512, N=9856, K=2048
    {
        var x = try h.makeBf16(dev, &.{ 512, 2048 }, 0xD502_0001, .normal);
        defer x.deinit();
        var w = try h.makeBf16(dev, &.{ 9856, 2048 }, 0xD502_0002, .normal);
        defer w.deinit();
        var oa = try h.allocZeroOut(dev, &.{ 512, 9856 }, .bfloat16);
        defer oa.deinit();
        var ob = try h.allocZeroOut(dev, &.{ 512, 9856 }, .bfloat16);
        defer ob.deinit();
        const C = struct {
            dev: qs.Device,
            x: qs.Tensor,
            w: qs.Tensor,
            oa: h.OwnedTensor,
            ob: h.OwnedTensor,
            fn encA(p: *@This(), c: *qs.PipelineCache, e: *qs.Encoder) anyerror!void {
                try qs.ops.bf16GemmNt(p.dev, c, e, p.x, p.w, p.oa.tensor);
            }
            fn encB(p: *@This(), c: *qs.PipelineCache, e: *qs.Encoder) anyerror!void {
                try qs.ops.bf16GemmNt(p.dev, c, e, p.x, p.w, p.ob.tensor);
            }
            fn check(p: *@This()) h.BitCmp {
                return h.compareTensorsBitExact(p.oa, p.ob);
            }
        };
        var ctx: C = .{ .dev = dev, .x = x.tensor, .w = w.tensor, .oa = oa, .ob = ob };
        try D5Bench.racePair("D5/site2_ops_nax_bf16_nt_M512_N9856_K2048", "bf16", &qctx, &ctx, C.encA, C.encB, C.check);
    }

    // 2b. q4G64Gemm NAX smallm M=8, N=12288, K=2048 & NAX prefill M=512, N=2560, K=2048
    {
        var x = try h.makeBf16(dev, &.{ 8, 2048 }, 0xD502_0011, .normal);
        defer x.deinit();
        var q4 = try makeQ4Weights(dev, 12288, 2048, 0xD502_0012);
        defer {
            q4.wq.deinit();
            q4.scales.deinit();
            q4.biases.deinit();
        }
        var oa = try h.allocZeroOut(dev, &.{ 8, 12288 }, .bfloat16);
        defer oa.deinit();
        var ob = try h.allocZeroOut(dev, &.{ 8, 12288 }, .bfloat16);
        defer ob.deinit();
        const C = struct {
            dev: qs.Device,
            x: qs.Tensor,
            wq: qs.Tensor,
            sc: qs.Tensor,
            bi: qs.Tensor,
            oa: h.OwnedTensor,
            ob: h.OwnedTensor,
            fn encA(p: *@This(), c: *qs.PipelineCache, e: *qs.Encoder) anyerror!void {
                try qs.ops.q4G64Gemm(p.dev, c, e, p.x, p.wq, p.sc, p.bi, p.oa.tensor);
            }
            fn encB(p: *@This(), c: *qs.PipelineCache, e: *qs.Encoder) anyerror!void {
                try qs.ops.q4G64Gemm(p.dev, c, e, p.x, p.wq, p.sc, p.bi, p.ob.tensor);
            }
            fn check(p: *@This()) h.BitCmp {
                return h.compareTensorsBitExact(p.oa, p.ob);
            }
        };
        var ctx: C = .{ .dev = dev, .x = x.tensor, .wq = q4.wq.tensor, .sc = q4.scales.tensor, .bi = q4.biases.tensor, .oa = oa, .ob = ob };
        try D5Bench.racePair("D5/site2_ops_nax_q4_smallm_M8_N12288_K2048", "q4_g64", &qctx, &ctx, C.encA, C.encB, C.check);
    }
    {
        var x = try h.makeBf16(dev, &.{ 512, 2048 }, 0xD502_0021, .normal);
        defer x.deinit();
        var q4 = try makeQ4Weights(dev, 2560, 2048, 0xD502_0022);
        defer {
            q4.wq.deinit();
            q4.scales.deinit();
            q4.biases.deinit();
        }
        var oa = try h.allocZeroOut(dev, &.{ 512, 2560 }, .bfloat16);
        defer oa.deinit();
        var ob = try h.allocZeroOut(dev, &.{ 512, 2560 }, .bfloat16);
        defer ob.deinit();
        const C = struct {
            dev: qs.Device,
            x: qs.Tensor,
            wq: qs.Tensor,
            sc: qs.Tensor,
            bi: qs.Tensor,
            oa: h.OwnedTensor,
            ob: h.OwnedTensor,
            fn encA(p: *@This(), c: *qs.PipelineCache, e: *qs.Encoder) anyerror!void {
                try qs.ops.q4G64Gemm(p.dev, c, e, p.x, p.wq, p.sc, p.bi, p.oa.tensor);
            }
            fn encB(p: *@This(), c: *qs.PipelineCache, e: *qs.Encoder) anyerror!void {
                try qs.ops.q4G64Gemm(p.dev, c, e, p.x, p.wq, p.sc, p.bi, p.ob.tensor);
            }
            fn check(p: *@This()) h.BitCmp {
                return h.compareTensorsBitExact(p.oa, p.ob);
            }
        };
        var ctx: C = .{ .dev = dev, .x = x.tensor, .wq = q4.wq.tensor, .sc = q4.scales.tensor, .bi = q4.biases.tensor, .oa = oa, .ob = ob };
        try D5Bench.racePair("D5/site2_ops_nax_q4_prefill_M512_N2560_K2048", "q4_g64", &qctx, &ctx, C.encA, C.encB, C.check);
    }

    // ── Site 3: src/mlx_nax_gemm.zig:414 (getPsoFrom) ────────────────────────
    {
        var x = try h.makeBf16(dev, &.{ 512, 2048 }, 0xD503_0001, .normal);
        defer x.deinit();
        var w = try h.makeBf16(dev, &.{ 9856, 2048 }, 0xD503_0002, .normal);
        defer w.deinit();
        var oa = try h.allocZeroOut(dev, &.{ 512, 9856 }, .bfloat16);
        defer oa.deinit();
        var ob = try h.allocZeroOut(dev, &.{ 512, 9856 }, .bfloat16);
        defer ob.deinit();
        const C = struct {
            dev: qs.Device,
            x: qs.Tensor,
            w: qs.Tensor,
            oa: h.OwnedTensor,
            ob: h.OwnedTensor,
            fn encA(p: *@This(), c: *qs.PipelineCache, e: *qs.Encoder) anyerror!void {
                try qs.mlx_nax_gemm.bf16GemmMlxNax(p.dev, c, e, p.x, p.w, p.oa.tensor, null, true);
            }
            fn encB(p: *@This(), c: *qs.PipelineCache, e: *qs.Encoder) anyerror!void {
                try qs.mlx_nax_gemm.bf16GemmMlxNax(p.dev, c, e, p.x, p.w, p.ob.tensor, null, true);
            }
            fn check(p: *@This()) h.BitCmp {
                return h.compareTensorsBitExact(p.oa, p.ob);
            }
        };
        var ctx: C = .{ .dev = dev, .x = x.tensor, .w = w.tensor, .oa = oa, .ob = ob };
        try D5Bench.racePair("D5/site3_mlx_nax_gemm_M512_N9856_K2048", "bf16", &qctx, &ctx, C.encA, C.encB, C.check);
    }

    // ── Site 4: src/mlx_nax_sdpa.zig:79 (getPso) ─────────────────────────────
    {
        var q = try h.makeBf16(dev, &.{ 1, 16, 512, 256 }, 0xD504_0001, .normal);
        defer q.deinit();
        var k = try h.makeBf16(dev, &.{ 1, 2, 512, 256 }, 0xD504_0002, .normal);
        defer k.deinit();
        var v = try h.makeBf16(dev, &.{ 1, 2, 512, 256 }, 0xD504_0003, .normal);
        defer v.deinit();
        var oa = try h.allocZeroOut(dev, &.{ 1, 16, 512, 256 }, .bfloat16);
        defer oa.deinit();
        var ob = try h.allocZeroOut(dev, &.{ 1, 16, 512, 256 }, .bfloat16);
        defer ob.deinit();
        const scale: f32 = 1.0 / @sqrt(256.0);
        const C = struct {
            dev: qs.Device,
            q: qs.Tensor,
            k: qs.Tensor,
            v: qs.Tensor,
            oa: h.OwnedTensor,
            ob: h.OwnedTensor,
            scale: f32,
            fn encA(p: *@This(), c: *qs.PipelineCache, e: *qs.Encoder) anyerror!void {
                try qs.mlx_nax_sdpa.fullSdpaMlxNax(p.dev, c, e, p.q, p.k, p.v, p.oa.tensor, p.scale, true);
            }
            fn encB(p: *@This(), c: *qs.PipelineCache, e: *qs.Encoder) anyerror!void {
                try qs.mlx_nax_sdpa.fullSdpaMlxNax(p.dev, c, e, p.q, p.k, p.v, p.ob.tensor, p.scale, true);
            }
            fn check(p: *@This()) h.BitCmp {
                return h.compareTensorsBitExact(p.oa, p.ob);
            }
        };
        var ctx: C = .{ .dev = dev, .q = q.tensor, .k = k.tensor, .v = v.tensor, .oa = oa, .ob = ob, .scale = scale };
        try D5Bench.racePair("D5/site4_mlx_nax_sdpa_SQ512_SK512_H16_D256", "bf16", &qctx, &ctx, C.encA, C.encB, C.check);
    }

    // ── Site 5 & Site 6: src/mlx_nax_qmm.zig:457 (getPso) & :466 (getNaxOpsPso) ─
    for ([_]struct { tag: []const u8, m: i32 }{
        .{ .tag = "D5/site5_mlx_nax_qmm_prefill_M512_N2560_K2048", .m = 512 },
        .{ .tag = "D5/site6_mlx_nax_qmm_smallm_M8_N2560_K2048", .m = 8 },
    }) |sh| {
        var x = try h.makeBf16(dev, &.{ sh.m, 2048 }, 0xD505_0001 +% @as(u64, @intCast(sh.m)), .normal);
        defer x.deinit();
        var q4 = try makeQ4Weights(dev, 2560, 2048, 0xD505_0002);
        defer {
            q4.wq.deinit();
            q4.scales.deinit();
            q4.biases.deinit();
        }
        var oa = try h.allocZeroOut(dev, &.{ sh.m, 2560 }, .bfloat16);
        defer oa.deinit();
        var ob = try h.allocZeroOut(dev, &.{ sh.m, 2560 }, .bfloat16);
        defer ob.deinit();
        var scratch = try h.allocZeroOut(dev, &.{ 16 * 1024 * 1024 }, .uint8);
        defer scratch.deinit();
        const C = struct {
            dev: qs.Device,
            x: qs.Tensor,
            wq: qs.Tensor,
            sc: qs.Tensor,
            bi: qs.Tensor,
            scratch: qs.Tensor,
            oa: h.OwnedTensor,
            ob: h.OwnedTensor,
            m: u32,
            fn encA(p: *@This(), c: *qs.PipelineCache, e: *qs.Encoder) anyerror!void {
                try qs.mlx_nax_qmm.q4G64Mlx(p.dev, c, e, p.x, p.wq, p.sc, p.bi, p.oa.tensor, p.m, 2560, 2048, p.scratch);
            }
            fn encB(p: *@This(), c: *qs.PipelineCache, e: *qs.Encoder) anyerror!void {
                try qs.mlx_nax_qmm.q4G64Mlx(p.dev, c, e, p.x, p.wq, p.sc, p.bi, p.ob.tensor, p.m, 2560, 2048, p.scratch);
            }
            fn check(p: *@This()) h.BitCmp {
                return h.compareTensorsBitExact(p.oa, p.ob);
            }
        };
        var ctx: C = .{ .dev = dev, .x = x.tensor, .wq = q4.wq.tensor, .sc = q4.scales.tensor, .bi = q4.biases.tensor, .scratch = scratch.tensor, .oa = oa, .ob = ob, .m = @intCast(sh.m) };
        try D5Bench.racePair(sh.tag, "q4_g64", &qctx, &ctx, C.encA, C.encB, C.check);
    }

    // ── Site 7: src/mlx_compat/mlx.zig:11677 (custom_kernel fast vs precise) ─
    // Representative Qwen4 bespoke Metal kernels: EPI-01 attnGateMulRot & LIN-01 gemvH8PreRotated
    {
        var attn_out = try h.makeBf16(dev, &.{ 1, 16, 8, 256 }, 0xD507_0001, .normal);
        defer attn_out.deinit();
        var q_proj = try h.makeBf16(dev, &.{ 1, 8, 9856 }, 0xD507_0002, .normal);
        defer q_proj.deinit();
        var oa = try h.allocZeroOut(dev, &.{ 8, 4096 }, .bfloat16);
        defer oa.deinit();
        var ob = try h.allocZeroOut(dev, &.{ 8, 4096 }, .bfloat16);
        defer ob.deinit();
        const C = struct {
            alloc: std.mem.Allocator,
            dev: qs.Device,
            attn: qs.Tensor,
            qp: qs.Tensor,
            oa: h.OwnedTensor,
            ob: h.OwnedTensor,
            fn runWithMode(p: *@This(), c: *qs.PipelineCache, e: *qs.Encoder, out: qs.Tensor) anyerror!void {
                const desc: qs.custom_kernel.KernelDesc = .{
                    .name = "tnx_attn_gate_mul_rot_d5",
                    .input_names = &.{ "attn_out", "q_proj" },
                    .output_names = &.{"out"},
                    .source = ctl.SRC_TNX_EPILOGUE,
                    .header = sign_lut.SIGN_LUT_HEADER,
                    .math_mode = qs.types.d5FastLosslessMathMode(),
                };
                const targs = [_]qs.custom_kernel.TemplateBinding{
                    .{ .name = "T", .value = .{ .dtype = out.dtype } },
                    .{ .name = "M", .value = .{ .int = 8 } },
                    .{ .name = "H", .value = .{ .int = 16 } },
                    .{ .name = "Q_STRIDE", .value = .{ .int = 9856 } },
                };
                try qs.custom_kernel.dispatch(p.alloc, p.dev, c, e, desc, &.{ p.attn, p.qp }, &.{out}, &targs, .{ 8 * 16 * 256, 1, 1 }, .{ 256, 1, 1 });
            }
            fn encA(p: *@This(), c: *qs.PipelineCache, e: *qs.Encoder) anyerror!void {
                try p.runWithMode(c, e, p.oa.tensor);
            }
            fn encB(p: *@This(), c: *qs.PipelineCache, e: *qs.Encoder) anyerror!void {
                try p.runWithMode(c, e, p.ob.tensor);
            }
            fn check(p: *@This()) h.BitCmp {
                return h.compareTensorsBitExact(p.oa, p.ob);
            }
        };
        var ctx: C = .{ .alloc = std.testing.allocator, .dev = dev, .attn = attn_out.tensor, .qp = q_proj.tensor, .oa = oa, .ob = ob };
        try D5Bench.racePair("D5/site7_custom_kernel_EPI01_M8_H16", "bf16", &qctx, &ctx, C.encA, C.encB, C.check);
    }

    if (!smoke_only) try mb.done();
}
