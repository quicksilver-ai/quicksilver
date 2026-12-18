// SPDX-License-Identifier: Apache-2.0
//! `#562` Decision D3 kernel microbench A/B: `MathOrder.fast_lossless` (Arm A, control) vs
//! `MathOrder.mlx` (Arm B, candidate) across every order-dependent kernel path (GEMM/QMM/NAX/SDPA
//! + the 6 `fast_lossless`-vs-`mlx` ops from `#562`/`#559`) at Qwen4 served shapes.
//!
//! Uses `microbench_core` (`timePairSubmit`, interleaved A B B A, GPU timestamps) with two separate
//! `PipelineCache`s so zero pipelines are shared across arms.

const std = @import("std");
const qs = @import("quicksilver");
const mb = @import("microbench_core");
const h = @import("harness.zig");

const D3Bench = struct {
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
        var cache_fl = qs.PipelineCache.init(std.testing.allocator);
        defer cache_fl.deinit();
        var cache_mlx = qs.PipelineCache.init(std.testing.allocator);
        defer cache_mlx.deinit();

        const Wrap = struct {
            qctx: *qs.Context,
            cache_fl: *qs.PipelineCache,
            cache_mlx: *qs.PipelineCache,
            inner: @TypeOf(ctx),
            cmp: h.BitCmp = .{ .same = false },

            fn runFastLossless(w: *@This()) anyerror!void {
                qs.types.d5_force_precise_fast_lossless = false;
                qs.types.setMathOrder(.fast_lossless);
                try submitOnCache(w.qctx, w.cache_fl, w.inner, encode_a);
            }
            fn runMlx(w: *@This()) anyerror!void {
                qs.types.d5_force_precise_fast_lossless = false;
                qs.types.setMathOrder(.mlx);
                try submitOnCache(w.qctx, w.cache_mlx, w.inner, encode_b);
            }
            fn last(w: *@This()) void {
                w.cmp = check_fn(w.inner);
            }
        };

        var wrap: Wrap = .{
            .qctx = qctx,
            .cache_fl = &cache_fl,
            .cache_mlx = &cache_mlx,
            .inner = ctx,
        };

        // Warmup once per arm and verify both caches compiled at least one PSO.
        try wrap.runFastLossless();
        if (cache_fl.count() == 0) return error.NoFastLosslessPipelines;
        try wrap.runMlx();
        if (cache_mlx.count() == 0) return error.NoMlxPipelines;
        wrap.last();
        if (std.c.getenv("QS_D3D5_SMOKE_ONLY") != null) {
            qs.types.setMathOrder(null);
            std.debug.print("D3_SMOKE key={s} bits={s}\n", .{ key, if (wrap.cmp.same) "same" else "differ" });
            return;
        }

        const t = try mb.timePairSubmit(.{ .reference, .candidate }, &wrap, Wrap.runFastLossless, Wrap.runMlx, Wrap.last);
        qs.types.setMathOrder(null);

        mb.row(.{
            .shape = key,
            .arm = "fast_lossless",
            .format = dtype,
            .status = .timed,
            .t = t[0],
            .control_ns = t[0].med,
            .bits = .same,
        });
        mb.row(.{
            .shape = key,
            .arm = "mlx",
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

test "D3 (#562): fast_lossless vs mlx order across all order-dependent kernels at Qwen4 served shapes" {
    const smoke_only = std.c.getenv("QS_D3D5_SMOKE_ONLY") != null;
    if (!smoke_only and !mb.init()) return error.SkipZigTest;
    defer {
        qs.types.d5_force_precise_fast_lossless = false;
        qs.types.setMathOrder(null);
    }
    std.debug.print("D3_BENCH start ({s})\n", .{mb.method});

    var qctx = try qs.Context.init(std.testing.allocator);
    defer qctx.deinit();
    const dev = qctx.dev;

    // 1. BF16 GEMM NT (router M=1, M=8; prefill M=512)
    for ([_]struct { tag: []const u8, m: i32, n: i32, k: i32 }{
        .{ .tag = "D3/bf16_gemm_nt_router_M1_N256_K2048", .m = 1, .n = 256, .k = 2048 },
        .{ .tag = "D3/bf16_gemm_nt_router_M8_N256_K2048", .m = 8, .n = 256, .k = 2048 },
        .{ .tag = "D3/bf16_gemm_nt_prefill_M512_N9856_K2048", .m = 512, .n = 9856, .k = 2048 },
    }) |sh| {
        var x = try h.makeBf16(dev, &.{ sh.m, sh.k }, 0xD301_0001 +% @as(u64, @intCast(sh.m)), .normal);
        defer x.deinit();
        var w = try h.makeBf16(dev, &.{ sh.n, sh.k }, 0xD301_0002, .normal);
        defer w.deinit();
        var oa = try h.allocZeroOut(dev, &.{ sh.m, sh.n }, .bfloat16);
        defer oa.deinit();
        var ob = try h.allocZeroOut(dev, &.{ sh.m, sh.n }, .bfloat16);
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
        try D3Bench.racePair(sh.tag, "bf16", &qctx, &ctx, C.encA, C.encB, C.check);
    }

    // 2. BF16 GEMM NN (GDN in_proj_ab M=8 & M=512)
    for ([_]struct { tag: []const u8, m: i32, n: i32, k: i32 }{
        .{ .tag = "D3/bf16_gemm_nn_M8_N64_K2048", .m = 8, .n = 64, .k = 2048 },
        .{ .tag = "D3/bf16_gemm_nn_M512_N64_K2048", .m = 512, .n = 64, .k = 2048 },
    }) |sh| {
        var x = try h.makeBf16(dev, &.{ sh.m, sh.k }, 0xD302_0001 +% @as(u64, @intCast(sh.m)), .normal);
        defer x.deinit();
        var w = try h.makeBf16(dev, &.{ sh.k, sh.n }, 0xD302_0002, .normal);
        defer w.deinit();
        var oa = try h.allocZeroOut(dev, &.{ sh.m, sh.n }, .bfloat16);
        defer oa.deinit();
        var ob = try h.allocZeroOut(dev, &.{ sh.m, sh.n }, .bfloat16);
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
        try D3Bench.racePair(sh.tag, "bf16", &qctx, &ctx, C.encA, C.encB, C.check);
    }

    // 3. Q4-G64 QMM (decode M=1, small-M M=8 N=12288, prefill M=512 N=2560)
    for ([_]struct { tag: []const u8, m: i32, n: i32, k: i32 }{
        .{ .tag = "D3/q4_g64_M1_N2560_K2048", .m = 1, .n = 2560, .k = 2048 },
        .{ .tag = "D3/q4_g64_M8_N12288_K2048", .m = 8, .n = 12288, .k = 2048 },
        .{ .tag = "D3/q4_g64_M512_N2560_K2048", .m = 512, .n = 2560, .k = 2048 },
    }) |sh| {
        var x = try h.makeBf16(dev, &.{ sh.m, sh.k }, 0xD303_0001 +% @as(u64, @intCast(sh.m)), .normal);
        defer x.deinit();
        var q4 = try makeQ4Weights(dev, sh.n, sh.k, 0xD303_0002);
        defer {
            q4.wq.deinit();
            q4.scales.deinit();
            q4.biases.deinit();
        }
        var oa = try h.allocZeroOut(dev, &.{ sh.m, sh.n }, .bfloat16);
        defer oa.deinit();
        var ob = try h.allocZeroOut(dev, &.{ sh.m, sh.n }, .bfloat16);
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
            fn encA(p: *@This(), c: *qs.PipelineCache, e: *qs.Encoder) anyerror!void {
                try qs.ops.q4G64GemmWithScratch(p.dev, c, e, p.x, p.wq, p.sc, p.bi, p.oa.tensor, p.scratch);
            }
            fn encB(p: *@This(), c: *qs.PipelineCache, e: *qs.Encoder) anyerror!void {
                try qs.ops.q4G64GemmWithScratch(p.dev, c, e, p.x, p.wq, p.sc, p.bi, p.ob.tensor, p.scratch);
            }
            fn check(p: *@This()) h.BitCmp {
                return h.compareTensorsBitExact(p.oa, p.ob);
            }
        };
        var ctx: C = .{ .dev = dev, .x = x.tensor, .wq = q4.wq.tensor, .sc = q4.scales.tensor, .bi = q4.biases.tensor, .scratch = scratch.tensor, .oa = oa, .ob = ob };
        try D3Bench.racePair(sh.tag, "q4_g64", &qctx, &ctx, C.encA, C.encB, C.check);
    }

    // 4. Q2-G64 LM head (decode M=1, N=248320, K=2048)
    {
        var x = try h.makeBf16(dev, &.{ 1, 2048 }, 0xD304_0001, .normal);
        defer x.deinit();
        var q2 = try makeQ2Weights(dev, 248320, 2048, 0xD304_0002);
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
        try D3Bench.racePair("D3/q2_g64_lm_M1_N248320_K2048", "q2_g64", &qctx, &ctx, C.encA, C.encB, C.check);
    }

    // 5. GQA SDPA (decode SQ=1 SK=512; prefill SQ=512 SK=512, H=16 KV=2 D=256)
    for ([_]struct { tag: []const u8, sq: i32, sk: i32 }{
        .{ .tag = "D3/sdpa_decode_SQ1_SK512_H16_D256", .sq = 1, .sk = 512 },
        .{ .tag = "D3/sdpa_prefill_SQ512_SK512_H16_D256", .sq = 512, .sk = 512 },
    }) |sh| {
        var q = try h.makeBf16(dev, &.{ 1, 16, sh.sq, 256 }, 0xD305_0001 +% @as(u64, @intCast(sh.sq)), .normal);
        defer q.deinit();
        var k = try h.makeBf16(dev, &.{ 1, 2, sh.sk, 256 }, 0xD305_0002, .normal);
        defer k.deinit();
        var v = try h.makeBf16(dev, &.{ 1, 2, sh.sk, 256 }, 0xD305_0003, .normal);
        defer v.deinit();
        var oa = try h.allocZeroOut(dev, &.{ 1, 16, sh.sq, 256 }, .bfloat16);
        defer oa.deinit();
        var ob = try h.allocZeroOut(dev, &.{ 1, 16, sh.sq, 256 }, .bfloat16);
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
            causal: bool,
            fn encA(p: *@This(), c: *qs.PipelineCache, e: *qs.Encoder) anyerror!void {
                try qs.ops.sdpa(p.dev, c, e, p.q, p.k, p.v, p.oa.tensor, p.scale, p.causal, 0);
            }
            fn encB(p: *@This(), c: *qs.PipelineCache, e: *qs.Encoder) anyerror!void {
                if (p.causal) {
                    try qs.mlx_nax_sdpa.fullSdpaMlxNax(p.dev, c, e, p.q, p.k, p.v, p.ob.tensor, p.scale, true);
                } else {
                    try qs.ops.sdpa(p.dev, c, e, p.q, p.k, p.v, p.ob.tensor, p.scale, false, 0);
                }
            }
            fn check(p: *@This()) h.BitCmp {
                return h.compareTensorsBitExact(p.oa, p.ob);
            }
        };
        var ctx: C = .{ .dev = dev, .q = q.tensor, .k = k.tensor, .v = v.tensor, .oa = oa, .ob = ob, .scale = scale, .causal = sh.sq > 1 };
        try D3Bench.racePair(sh.tag, "bf16", &qctx, &ctx, C.encA, C.encB, C.check);
    }

    // 6. RMSNorm (M=8 & M=512, D=2048)
    for ([_]i32{ 8, 512 }) |m_dim| {
        var x = try h.makeBf16(dev, &.{ m_dim, 2048 }, 0xD306_0001 +% @as(u64, @intCast(m_dim)), .normal);
        defer x.deinit();
        var w = try h.makeBf16(dev, &.{2048}, 0xD306_0002, .normal);
        defer w.deinit();
        var oa = try h.allocZeroOut(dev, &.{ m_dim, 2048 }, .bfloat16);
        defer oa.deinit();
        var ob = try h.allocZeroOut(dev, &.{ m_dim, 2048 }, .bfloat16);
        defer ob.deinit();
        const C = struct {
            dev: qs.Device,
            x: qs.Tensor,
            w: qs.Tensor,
            oa: h.OwnedTensor,
            ob: h.OwnedTensor,
            fn encA(p: *@This(), c: *qs.PipelineCache, e: *qs.Encoder) anyerror!void {
                try qs.ops.rmsNorm(p.dev, c, e, p.x, p.w, p.oa.tensor, 1e-6);
            }
            fn encB(p: *@This(), c: *qs.PipelineCache, e: *qs.Encoder) anyerror!void {
                try qs.ops.rmsNorm(p.dev, c, e, p.x, p.w, p.ob.tensor, 1e-6);
            }
            fn check(p: *@This()) h.BitCmp {
                return h.compareTensorsBitExact(p.oa, p.ob);
            }
        };
        var ctx: C = .{ .dev = dev, .x = x.tensor, .w = w.tensor, .oa = oa, .ob = ob };
        var kbuf: [64]u8 = undefined;
        const key = try std.fmt.bufPrint(&kbuf, "D3/rmsnorm_M{d}_D2048", .{m_dim});
        try D3Bench.racePair(key, "bf16", &qctx, &ctx, C.encA, C.encB, C.check);
    }

    // 7. RoPE dynamic (M=8, H=16, D=256)
    {
        var x = try h.makeBf16(dev, &.{ 1, 16, 8, 256 }, 0xD307_0001, .normal);
        defer x.deinit();
        var offs = try h.makeI32Seq(dev, 1, 128, 1);
        defer offs.deinit();
        var oa = try h.allocZeroOut(dev, &.{ 1, 16, 8, 256 }, .bfloat16);
        defer oa.deinit();
        var ob = try h.allocZeroOut(dev, &.{ 1, 16, 8, 256 }, .bfloat16);
        defer ob.deinit();
        const C = struct {
            dev: qs.Device,
            x: qs.Tensor,
            offs: qs.Tensor,
            oa: h.OwnedTensor,
            ob: h.OwnedTensor,
            fn encA(p: *@This(), c: *qs.PipelineCache, e: *qs.Encoder) anyerror!void {
                try qs.ops.ropeDynamic(p.dev, c, e, p.x, p.offs, p.oa.tensor, 64, false, 10000000.0, 1.0);
            }
            fn encB(p: *@This(), c: *qs.PipelineCache, e: *qs.Encoder) anyerror!void {
                try qs.ops.ropeDynamic(p.dev, c, e, p.x, p.offs, p.ob.tensor, 64, false, 10000000.0, 1.0);
            }
            fn check(p: *@This()) h.BitCmp {
                return h.compareTensorsBitExact(p.oa, p.ob);
            }
        };
        var ctx: C = .{ .dev = dev, .x = x.tensor, .offs = offs.tensor, .oa = oa, .ob = ob };
        try D3Bench.racePair("D3/rope_dynamic_M8_H16_D256", "bf16", &qctx, &ctx, C.encA, C.encB, C.check);
    }

    // 8. Sigmoid (N=512*2048)
    {
        var x = try h.makeBf16(dev, &.{ 512, 2048 }, 0xD308_0001, .normal);
        defer x.deinit();
        var oa = try h.allocZeroOut(dev, &.{ 512, 2048 }, .bfloat16);
        defer oa.deinit();
        var ob = try h.allocZeroOut(dev, &.{ 512, 2048 }, .bfloat16);
        defer ob.deinit();
        const C = struct {
            dev: qs.Device,
            x: qs.Tensor,
            oa: h.OwnedTensor,
            ob: h.OwnedTensor,
            fn encA(p: *@This(), c: *qs.PipelineCache, e: *qs.Encoder) anyerror!void {
                try qs.ops.sigmoid(p.dev, c, e, p.x, p.oa.tensor);
            }
            fn encB(p: *@This(), c: *qs.PipelineCache, e: *qs.Encoder) anyerror!void {
                try qs.ops.sigmoid(p.dev, c, e, p.x, p.ob.tensor);
            }
            fn check(p: *@This()) h.BitCmp {
                return h.compareTensorsBitExact(p.oa, p.ob);
            }
        };
        var ctx: C = .{ .dev = dev, .x = x.tensor, .oa = oa, .ob = ob };
        try D3Bench.racePair("D3/sigmoid_M512_D2048", "bf16", &qctx, &ctx, C.encA, C.encB, C.check);
    }

    // 9. Softmax axis (M=8, R=256: precise=false & precise=true)
    for ([_]bool{ false, true }) |prec| {
        var x = try h.makeBf16(dev, &.{ 8, 256 }, 0xD309_0001, .normal);
        defer x.deinit();
        var oa = try h.allocZeroOut(dev, &.{ 8, 256 }, .bfloat16);
        defer oa.deinit();
        var ob = try h.allocZeroOut(dev, &.{ 8, 256 }, .bfloat16);
        defer ob.deinit();
        const C = struct {
            dev: qs.Device,
            x: qs.Tensor,
            oa: h.OwnedTensor,
            ob: h.OwnedTensor,
            prec: bool,
            fn encA(p: *@This(), c: *qs.PipelineCache, e: *qs.Encoder) anyerror!void {
                try qs.ops.softmaxAxisPrecise(p.dev, c, e, p.x, p.oa.tensor, 1, p.prec);
            }
            fn encB(p: *@This(), c: *qs.PipelineCache, e: *qs.Encoder) anyerror!void {
                try qs.ops.softmaxAxisPrecise(p.dev, c, e, p.x, p.ob.tensor, 1, p.prec);
            }
            fn check(p: *@This()) h.BitCmp {
                return h.compareTensorsBitExact(p.oa, p.ob);
            }
        };
        var ctx: C = .{ .dev = dev, .x = x.tensor, .oa = oa, .ob = ob, .prec = prec };
        const key = if (prec) "D3/softmax_axis_precise_M8_R256" else "D3/softmax_axis_bf16_M8_R256";
        try D3Bench.racePair(key, "bf16", &qctx, &ctx, C.encA, C.encB, C.check);
    }

    // 10. ReduceAxis sum & mean (BF16, M=8, R=2048)
    for ([_]qs.ops.ReduceOp{ .sum, .mean }) |rop| {
        var x = try h.makeBf16(dev, &.{ 8, 2048 }, 0xD30A_0001, .normal);
        defer x.deinit();
        var oa = try h.allocZeroOut(dev, &.{8}, .bfloat16);
        defer oa.deinit();
        var ob = try h.allocZeroOut(dev, &.{8}, .bfloat16);
        defer ob.deinit();
        const C = struct {
            dev: qs.Device,
            x: qs.Tensor,
            oa: h.OwnedTensor,
            ob: h.OwnedTensor,
            rop: qs.ops.ReduceOp,
            fn encA(p: *@This(), c: *qs.PipelineCache, e: *qs.Encoder) anyerror!void {
                try qs.ops.reduceAxis(p.dev, c, e, p.x, p.oa.tensor, 1, p.rop);
            }
            fn encB(p: *@This(), c: *qs.PipelineCache, e: *qs.Encoder) anyerror!void {
                try qs.ops.reduceAxis(p.dev, c, e, p.x, p.ob.tensor, 1, p.rop);
            }
            fn check(p: *@This()) h.BitCmp {
                return h.compareTensorsBitExact(p.oa, p.ob);
            }
        };
        var ctx: C = .{ .dev = dev, .x = x.tensor, .oa = oa, .ob = ob, .rop = rop };
        const key = if (rop == .sum) "D3/reduce_sum_M8_R2048" else "D3/reduce_mean_M8_R2048";
        try D3Bench.racePair(key, "bf16", &qctx, &ctx, C.encA, C.encB, C.check);
    }

    if (!smoke_only) try mb.done();
}
