// SPDX-License-Identifier: Apache-2.0
//! `#592` Option D costing race for Quicksilver trunk ops (measurement only, zero edits to `src/`):
//! times the current per-M dispatch plan (`arm=current`) against the Option D batch-invariant range
//! plan forced at every `M in {1, 2, 4, 8, 9, 12, 13, 16}` (`arm=range_plan`) at served shapes using
//! `microbench_core.timePairSubmit` (interleaved A B B A GPU timestamps, two separate `PipelineCache`s).
//!
//! Corrected Quicksilver trunk site list (LM-head q2 and BI23 dropped — off served path):
//! 1. `BI14/bf16_nt_N256_K2048` (`fast_lossless`, router): `ops.bf16GemmNt` vs forced `qs_bf16_gemm_nt_small_n_bm8` (`.fast`)
//! 2. `BI14/bf16_nt_N2048_K2048` (`fast_lossless`, proj): `ops.bf16GemmNt` vs forced `qs_bf16_gemm_nt_bm8` (`.fast`)
//! 3. `BI11/bf16_nt_N2048_K2048` (`mlx`, proj): `ops.bf16GemmNt` (`.mlx`) vs forced `qs_bf16_gemm_nt_bm8` (`.precise`)
//! 4. `BI18_20/sdpa_fast_SK2048_split128` (`fast_lossless`): served per-M SDPA vs forced fixed-split-128 (`denseSdpaSplitKBf16`, `n_splits=16`)
//! 5. `BI18_20/sdpa_fast_SK2048_fullnax` (`fast_lossless`): served per-M SDPA vs forced `mlx_nax_sdpa.fullSdpaMlxNax`
//! 6. `BI17_21/sdpa_mlx_SK2048_2pass64` (`mlx`): served per-M `.mlx` SDPA (2-pass `mlxSdpa2PassBlocks` / `splitSdpaMlxNax` / `fullSdpaMlxNax`) vs forced fixed-block 2-pass (`denseSdpaMlx2PassBf16`, `blocks=64`)
//! 7. `BI24/sdpa_treemask_mlx_SK2048` (`mlx`, bf16 tree mask): served per-M masked SDPA (`M<=8` masked 2-pass `mlxSdpa2PassBlocks`, `M>8` single-pass `qs_sdpa_masked_mlx_bf16`) vs forced masked 2-pass (`blocks=64`)
//! 8. `BI50/sdpa_dense_SK2048plusM` (`fast_lossless`, `SK = 2048 + M`): `denseSdpaSplitKBf16` (`n_splits=17`) vs single-pass `denseSdpaBf16`

const std = @import("std");
const qs = @import("quicksilver");
const mb = @import("microbench_core");
const h = @import("harness.zig");

const QsGemmParams = extern struct {
    M: u32,
    N: u32,
    K: u32,
    swizzle_log: u32 = 0,
};

const QsMaskedSdpaParams = extern struct {
    B: u32,
    HQ: u32,
    HKV: u32,
    SQ: u32,
    SK: u32,
    D: u32,
    mask_kind: u32,
    has_sinks: u32,
    scale: f32,
    causal_offset: u32,
    n_splits: u32 = 0,
    window_size: u32 = 0,
    k_sb: i64,
    k_sh: i64,
    k_ss: i64,
    v_sb: i64,
    v_sh: i64,
    v_ss: i64,
    m_sb: i64,
    m_sh: i64,
    m_sq: i64,
    m_sk: i64,
};

fn ceilDiv(a: u32, b: u32) u32 {
    return (a + b - 1) / b;
}

/// Mirror of `src/mlx_compat/mlx.zig:11343-11372` (`BI21` 2-pass block selector).
fn mlxSdpa2PassBlocks(dev_nm: []const u8, gqa_factor: u32, sq: u32, sk: u32) u32 {
    const n_simds: u32 = gqa_factor * sq;
    if (std.mem.indexOf(u8, dev_nm, "Ultra") != null) {
        var b_cnt: u32 = 128;
        if (n_simds <= 2 and sk > 8192) {
            b_cnt = 256;
        } else if (n_simds >= 6) {
            if (sk >= 16384 and sk < 65536) {
                b_cnt = 512;
            } else if (sk >= 65536) {
                b_cnt = 1024;
            }
        }
        return b_cnt;
    } else if (std.mem.indexOf(u8, dev_nm, "Max") != null) {
        var b_cnt: u32 = 64;
        if (sk > 1024 and n_simds > 4) {
            if (sk <= 8192) {
                b_cnt = 128;
            } else if (sk <= 32768) {
                b_cnt = 256;
            } else if (sk <= 65536) {
                b_cnt = 512;
            } else {
                b_cnt = 1024;
            }
        }
        return b_cnt;
    }
    return if (n_simds >= 4) 64 else 32;
}

fn dispatchBf16SmallNBm8(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    x: qs.Tensor,
    w_nk: qs.Tensor,
    y: qs.Tensor,
    M: u32,
    N: u32,
    K: u32,
    mode: qs.types.MathMode,
) !void {
    const pso = try cache.getOrCompileStatic(dev, .msl, qs.ops.OPS_MSL, "qs_bf16_gemm_nt_small_n_bm8", mode);
    const params: QsGemmParams = .{ .M = M, .N = N, .K = K };
    enc.setPipeline(pso);
    try enc.setTensorReadOnly(x, 0);
    try enc.setTensorReadOnly(w_nk, 1);
    try enc.setTensor(y, 2);
    try enc.setValue(QsGemmParams, &params, 3);
    try enc.dispatchThreadgroups(.{ ceilDiv(M, 8), N, 1 }, .{ 32, 1, 1 });
}

fn dispatchBf16Bm8(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    x: qs.Tensor,
    w_nk: qs.Tensor,
    y: qs.Tensor,
    M: u32,
    N: u32,
    K: u32,
    mode: qs.types.MathMode,
) !void {
    const pso = try cache.getOrCompileStatic(dev, .msl, qs.ops.OPS_MSL, "qs_bf16_gemm_nt_bm8", mode);
    const params: QsGemmParams = .{ .M = M, .N = N, .K = K };
    enc.setPipeline(pso);
    try enc.setTensorReadOnly(x, 0);
    try enc.setTensorReadOnly(w_nk, 1);
    try enc.setTensor(y, 2);
    try enc.setValue(QsGemmParams, &params, 3);
    try enc.dispatchThreadgroups(.{ ceilDiv(M, 8), ceilDiv(N, 8), 1 }, .{ 128, 1, 1 });
}

fn dispatchMasked2Pass(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    q: qs.Tensor,
    k: qs.Tensor,
    v: qs.Tensor,
    mask: qs.Tensor,
    po: qs.Tensor,
    pm: qs.Tensor,
    pl: qs.Tensor,
    o: qs.Tensor,
    params: QsMaskedSdpaParams,
) !void {
    const pso1 = try cache.getOrCompileStatic(dev, .msl, qs.mlx.ELEM_OPS_MSL, "qs_sdpa_masked_mlx_2pass_1_bf16", .precise);
    enc.setPipeline(pso1);
    try enc.setTensorReadOnly(q, 0);
    try enc.setTensorReadOnly(k, 1);
    try enc.setTensorReadOnly(v, 2);
    try enc.setTensorReadOnly(mask, 3);
    try enc.setTensorReadOnly(q, 4);
    try enc.setTensor(po, 5);
    try enc.setTensor(pm, 6);
    try enc.setTensor(pl, 7);
    try enc.setValue(QsMaskedSdpaParams, &params, 8);
    const gqa_u = params.HQ / params.HKV;
    const tg_y: u32 = @min(gqa_u, 8);
    const gx = ceilDiv(params.HQ, tg_y);
    try enc.dispatchThreadgroups(.{ gx, params.B * params.SQ, params.n_splits }, .{ 32, tg_y, 1 });
    enc.memoryBarrierBuffers();

    const pso2 = try cache.getOrCompileStatic(dev, .msl, qs.mlx.ELEM_OPS_MSL, "qs_sdpa_masked_mlx_2pass_2_bf16", .precise);
    enc.setPipeline(pso2);
    try enc.setTensorReadOnly(po, 0);
    try enc.setTensorReadOnly(pm, 1);
    try enc.setTensorReadOnly(pl, 2);
    try enc.setTensor(o, 3);
    try enc.setValue(QsMaskedSdpaParams, &params, 4);
    try enc.dispatchThreadgroups(.{ params.SQ, params.HQ, params.B }, .{ 1024, 1, 1 });
}

fn dispatchMaskedSinglePass(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    q: qs.Tensor,
    k: qs.Tensor,
    v: qs.Tensor,
    mask: qs.Tensor,
    o: qs.Tensor,
    params: QsMaskedSdpaParams,
) !void {
    const pso = try cache.getOrCompileStatic(dev, .msl, qs.mlx.ELEM_OPS_MSL, "qs_sdpa_masked_mlx_bf16", .precise);
    enc.setPipeline(pso);
    try enc.setTensorReadOnly(q, 0);
    try enc.setTensorReadOnly(k, 1);
    try enc.setTensorReadOnly(v, 2);
    try enc.setTensorReadOnly(mask, 3);
    try enc.setTensorReadOnly(q, 4);
    try enc.setTensor(o, 5);
    try enc.setValue(QsMaskedSdpaParams, &params, 6);
    try enc.dispatchThreadgroups(.{ params.SQ, params.HQ, params.B }, .{ 1024, 1, 1 });
}

const CostBench = struct {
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
        order: qs.types.MathOrder,
        qctx: *qs.Context,
        ctx: anytype,
        comptime encode_cur: fn (@TypeOf(ctx), *qs.PipelineCache, *qs.Encoder) anyerror!void,
        comptime encode_rng: fn (@TypeOf(ctx), *qs.PipelineCache, *qs.Encoder) anyerror!void,
        comptime check_fn: fn (@TypeOf(ctx)) h.BitCmp,
    ) !void {
        var cache_cur = qs.PipelineCache.init(std.testing.allocator);
        defer cache_cur.deinit();
        var cache_rng = qs.PipelineCache.init(std.testing.allocator);
        defer cache_rng.deinit();

        const Wrap = struct {
            qctx: *qs.Context,
            cache_cur: *qs.PipelineCache,
            cache_rng: *qs.PipelineCache,
            order: qs.types.MathOrder,
            inner: @TypeOf(ctx),
            cmp: h.BitCmp = .{ .same = false },

            fn runCur(w: *@This()) anyerror!void {
                qs.types.setMathOrder(w.order);
                try submitOnCache(w.qctx, w.cache_cur, w.inner, encode_cur);
            }
            fn runRng(w: *@This()) anyerror!void {
                qs.types.setMathOrder(w.order);
                try submitOnCache(w.qctx, w.cache_rng, w.inner, encode_rng);
            }
            fn last(w: *@This()) void {
                w.cmp = check_fn(w.inner);
            }
        };

        var wrap: Wrap = .{
            .qctx = qctx,
            .cache_cur = &cache_cur,
            .cache_rng = &cache_rng,
            .order = order,
            .inner = ctx,
        };

        try wrap.runCur();
        if (cache_cur.map.count() == 0) return error.NoCurrentPipelines;
        try wrap.runRng();
        if (cache_rng.map.count() == 0) return error.NoRangePlanPipelines;
        wrap.last();

        const t = try mb.timePairSubmit(.{ .reference, .candidate }, &wrap, Wrap.runCur, Wrap.runRng, Wrap.last);
        qs.types.setMathOrder(null);

        mb.row(.{
            .shape = key,
            .arm = "current",
            .format = dtype,
            .status = .timed,
            .t = t[0],
            .control_ns = t[0].med,
            .bits = .same,
        });
        mb.row(.{
            .shape = key,
            .arm = "range_plan",
            .format = dtype,
            .status = .timed,
            .t = t[1],
            .control_ns = t[0].med,
            .bits = if (wrap.cmp.same) .same else .differ,
        });
    }
};

test "#592 Option D costing race: BI11/BI14/BI17-BI21/BI24/BI50 across M={1,2,4,8,9,12,13,16}" {
    if (!mb.init()) return error.SkipZigTest;
    defer qs.types.setMathOrder(null);

    var qctx = try qs.Context.init(std.testing.allocator);
    defer qctx.deinit();
    const dev = qctx.dev;
    const ms = [_]i32{ 1, 2, 4, 8, 9, 12, 13, 16 };
    var key_buf: [128]u8 = undefined;

    std.debug.print(
        "COSTING_592_START dev={s} nax={} cores={d} method={s}\n",
        .{ dev.info.name(), dev.info.supportsNax(), qs.mlx_nax_qmm.gpuCoreCount(dev), mb.method },
    );

    // ── Family 1: BI14 bf16GemmNt fast_lossless N=256 K=2048 (router) ────────
    {
        var w = try h.makeBf16(dev, &.{ 256, 2048 }, 0x5921_0002, .normal);
        defer w.deinit();
        for (ms) |m| {
            var x = try h.makeBf16(dev, &.{ m, 2048 }, 0x5921_0001 +% @as(u64, @intCast(m)), .normal);
            defer x.deinit();
            var oa = try h.allocZeroOut(dev, &.{ m, 256 }, .bfloat16);
            defer oa.deinit();
            var ob = try h.allocZeroOut(dev, &.{ m, 256 }, .bfloat16);
            defer ob.deinit();
            const C = struct {
                dev: qs.Device,
                x: qs.Tensor,
                w: qs.Tensor,
                oa: h.OwnedTensor,
                ob: h.OwnedTensor,
                m: u32,
                fn encCur(p: *@This(), c: *qs.PipelineCache, e: *qs.Encoder) anyerror!void {
                    try qs.ops.bf16GemmNt(p.dev, c, e, p.x, p.w, p.oa.tensor);
                }
                fn encRng(p: *@This(), c: *qs.PipelineCache, e: *qs.Encoder) anyerror!void {
                    try dispatchBf16SmallNBm8(p.dev, c, e, p.x, p.w, p.ob.tensor, p.m, 256, 2048, .fast);
                }
                fn check(p: *@This()) h.BitCmp {
                    return h.compareTensorsBitExact(p.oa, p.ob);
                }
            };
            var ctx: C = .{ .dev = dev, .x = x.tensor, .w = w.tensor, .oa = oa, .ob = ob, .m = @intCast(m) };
            const key = try std.fmt.bufPrint(&key_buf, "BI14/bf16_nt_N256_K2048_M{d}", .{m});
            try CostBench.racePair(key, "bf16", .fast_lossless, &qctx, &ctx, C.encCur, C.encRng, C.check);
        }
    }

    // ── Family 2 & 3: BI14 (fast_lossless) & BI11 (mlx) bf16GemmNt N=2048 K=2048 ──
    {
        var w = try h.makeBf16(dev, &.{ 2048, 2048 }, 0x5922_0002, .normal);
        defer w.deinit();
        for ([_]struct { prefix: []const u8, ord: qs.types.MathOrder, mode: qs.types.MathMode }{
            .{ .prefix = "BI14/bf16_nt_N2048_K2048", .ord = .fast_lossless, .mode = .fast },
            .{ .prefix = "BI11/bf16_nt_N2048_K2048", .ord = .mlx, .mode = .precise },
        }) |fam| {
            for (ms) |m| {
                var x = try h.makeBf16(dev, &.{ m, 2048 }, 0x5922_0001 +% @as(u64, @intCast(m)), .normal);
                defer x.deinit();
                var oa = try h.allocZeroOut(dev, &.{ m, 2048 }, .bfloat16);
                defer oa.deinit();
                var ob = try h.allocZeroOut(dev, &.{ m, 2048 }, .bfloat16);
                defer ob.deinit();
                const C = struct {
                    dev: qs.Device,
                    x: qs.Tensor,
                    w: qs.Tensor,
                    oa: h.OwnedTensor,
                    ob: h.OwnedTensor,
                    m: u32,
                    mode: qs.types.MathMode,
                    fn encCur(p: *@This(), c: *qs.PipelineCache, e: *qs.Encoder) anyerror!void {
                        try qs.ops.bf16GemmNt(p.dev, c, e, p.x, p.w, p.oa.tensor);
                    }
                    fn encRng(p: *@This(), c: *qs.PipelineCache, e: *qs.Encoder) anyerror!void {
                        try dispatchBf16Bm8(p.dev, c, e, p.x, p.w, p.ob.tensor, p.m, 2048, 2048, p.mode);
                    }
                    fn check(p: *@This()) h.BitCmp {
                        return h.compareTensorsBitExact(p.oa, p.ob);
                    }
                };
                var ctx: C = .{ .dev = dev, .x = x.tensor, .w = w.tensor, .oa = oa, .ob = ob, .m = @intCast(m), .mode = fam.mode };
                const key = try std.fmt.bufPrint(&key_buf, "{s}_M{d}", .{ fam.prefix, m });
                try CostBench.racePair(key, "bf16", fam.ord, &qctx, &ctx, C.encCur, C.encRng, C.check);
            }
        }
    }

    // ── Shared K/V for SDPA families (HQ=16, HKV=2, D=256, SK=2048) ──────────
    const sk_base: i32 = 2048;
    const hq: i32 = 16;
    const hkv: i32 = 2;
    const d: i32 = 256;
    const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(d)));

    var k_2048 = try h.makeBf16(dev, &.{ 1, hkv, sk_base, d }, 0x5924_0002, .normal);
    defer k_2048.deinit();
    var v_2048 = try h.makeBf16(dev, &.{ 1, hkv, sk_base, d }, 0x5924_0003, .normal);
    defer v_2048.deinit();

    // ── Family 4 & 5: BI18-BI20 SDPA fast_lossless (split-128 & full-NAX) ────
    {
        const n_splits_fixed: u32 = 16; // fixed split size S = 128 at SK = 2048
        for ([_]bool{ false, true }) |range_is_full_nax| {
            for (ms) |sq| {
                var q = try h.makeBf16(dev, &.{ 1, hq, sq, d }, 0x5924_0001 +% @as(u64, @intCast(sq)), .normal);
                defer q.deinit();
                var oa = try h.allocZeroOut(dev, &.{ 1, hq, sq, d }, .bfloat16);
                defer oa.deinit();
                var ob = try h.allocZeroOut(dev, &.{ 1, hq, sq, d }, .bfloat16);
                defer ob.deinit();

                var pm_sk = try h.allocZeroOut(dev, &.{ hq, sq, @intCast(n_splits_fixed) }, .float32);
                defer pm_sk.deinit();
                var pl_sk = try h.allocZeroOut(dev, &.{ hq, sq, @intCast(n_splits_fixed) }, .float32);
                defer pl_sk.deinit();
                var po_sk = try h.allocZeroOut(dev, &.{ hq, sq, @intCast(n_splits_fixed), d }, .float32);
                defer po_sk.deinit();

                const sb = qs.mlx_nax_sdpa.splitNaxBlocks(dev, 1, @intCast(hq), @intCast(hkv), @intCast(sq), @intCast(sk_base));
                var p_nax = try h.allocZeroOut(dev, &.{ 1, hq, sq, @intCast(sb.blocks), d }, .float32);
                defer p_nax.deinit();
                var s_nax = try h.allocZeroOut(dev, &.{ 1, hq, sq, @intCast(sb.blocks) }, .float32);
                defer s_nax.deinit();
                var m_nax = try h.allocZeroOut(dev, &.{ 1, hq, sq, @intCast(sb.blocks) }, .float32);
                defer m_nax.deinit();

                const C = struct {
                    dev: qs.Device,
                    q: qs.Tensor,
                    k: qs.Tensor,
                    v: qs.Tensor,
                    oa: h.OwnedTensor,
                    ob: h.OwnedTensor,
                    pm_sk: qs.Tensor,
                    pl_sk: qs.Tensor,
                    po_sk: qs.Tensor,
                    p_nax: qs.Tensor,
                    s_nax: qs.Tensor,
                    m_nax: qs.Tensor,
                    scale: f32,
                    sq: u32,
                    causal_off: u32,
                    use_split_nax: bool,
                    range_full_nax: bool,

                    fn encCur(p: *@This(), c: *qs.PipelineCache, e: *qs.Encoder) anyerror!void {
                        if (p.use_split_nax) {
                            try qs.mlx_nax_sdpa.splitSdpaMlxNax(p.dev, c, e, p.q, p.k, p.v, p.p_nax, p.s_nax, p.m_nax, p.oa.tensor, p.scale, true);
                        } else if (p.sq > 8 and p.dev.info.supportsNax()) {
                            try qs.mlx_nax_sdpa.fullSdpaMlxNax(p.dev, c, e, p.q, p.k, p.v, p.oa.tensor, p.scale, true);
                        } else {
                            try qs.ops.denseSdpaSplitKBf16(p.dev, c, e, p.q, p.k, p.v, p.pm_sk, p.pl_sk, p.po_sk, p.oa.tensor, p.scale, true, p.causal_off, n_splits_fixed);
                        }
                    }

                    fn encRng(p: *@This(), c: *qs.PipelineCache, e: *qs.Encoder) anyerror!void {
                        if (p.range_full_nax) {
                            try qs.mlx_nax_sdpa.fullSdpaMlxNax(p.dev, c, e, p.q, p.k, p.v, p.ob.tensor, p.scale, true);
                        } else {
                            try qs.ops.denseSdpaSplitKBf16(p.dev, c, e, p.q, p.k, p.v, p.pm_sk, p.pl_sk, p.po_sk, p.ob.tensor, p.scale, true, p.causal_off, n_splits_fixed);
                        }
                    }

                    fn check(p: *@This()) h.BitCmp {
                        return h.compareTensorsBitExact(p.oa, p.ob);
                    }
                };
                const use_split_nax = qs.mlx_nax_sdpa.shouldUseSplitNax(dev, @intCast(hq), @intCast(hkv), @intCast(sq), @intCast(sk_base), @intCast(d));
                var ctx: C = .{
                    .dev = dev,
                    .q = q.tensor,
                    .k = k_2048.tensor,
                    .v = v_2048.tensor,
                    .oa = oa,
                    .ob = ob,
                    .pm_sk = pm_sk.tensor,
                    .pl_sk = pl_sk.tensor,
                    .po_sk = po_sk.tensor,
                    .p_nax = p_nax.tensor,
                    .s_nax = s_nax.tensor,
                    .m_nax = m_nax.tensor,
                    .scale = scale,
                    .sq = @intCast(sq),
                    .causal_off = @intCast(sk_base - sq),
                    .use_split_nax = use_split_nax,
                    .range_full_nax = range_is_full_nax,
                };
                const tag = if (range_is_full_nax) "BI18_20/sdpa_fast_SK2048_fullnax" else "BI18_20/sdpa_fast_SK2048_split128";
                const key = try std.fmt.bufPrint(&key_buf, "{s}_M{d}", .{ tag, sq });
                try CostBench.racePair(key, "bf16", .fast_lossless, &qctx, &ctx, C.encCur, C.encRng, C.check);
            }
        }
    }

    // ── Family 6: BI17 & BI21 SDPA mlx order (2-pass / split-NAX / full-NAX vs fixed 2-pass blocks=64) ─
    {
        const fixed_blocks: u32 = 64; // fixed key-0-anchored S = 32 at SK = 2048
        for (ms) |sq| {
            var q = try h.makeBf16(dev, &.{ 1, hq, sq, d }, 0x5926_0001 +% @as(u64, @intCast(sq)), .normal);
            defer q.deinit();
            var oa = try h.allocZeroOut(dev, &.{ 1, hq, sq, d }, .bfloat16);
            defer oa.deinit();
            var ob = try h.allocZeroOut(dev, &.{ 1, hq, sq, d }, .bfloat16);
            defer ob.deinit();

            const cur_blocks = mlxSdpa2PassBlocks(dev.info.name(), @intCast(@divExact(hq, hkv)), @intCast(sq), @intCast(sk_base));
            const max_blk: i32 = @intCast(@max(cur_blocks, fixed_blocks));
            var po_2p = try h.allocZeroOut(dev, &.{ hq, sq, max_blk, d }, .bfloat16);
            defer po_2p.deinit();
            var pm_2p = try h.allocZeroOut(dev, &.{ hq, sq, max_blk }, .float32);
            defer pm_2p.deinit();
            var pl_2p = try h.allocZeroOut(dev, &.{ hq, sq, max_blk }, .float32);
            defer pl_2p.deinit();

            const sb = qs.mlx_nax_sdpa.splitNaxBlocks(dev, 1, @intCast(hq), @intCast(hkv), @intCast(sq), @intCast(sk_base));
            var p_nax = try h.allocZeroOut(dev, &.{ 1, hq, sq, @intCast(sb.blocks), d }, .float32);
            defer p_nax.deinit();
            var s_nax = try h.allocZeroOut(dev, &.{ 1, hq, sq, @intCast(sb.blocks) }, .float32);
            defer s_nax.deinit();
            var m_nax = try h.allocZeroOut(dev, &.{ 1, hq, sq, @intCast(sb.blocks) }, .float32);
            defer m_nax.deinit();

            const C = struct {
                dev: qs.Device,
                q: qs.Tensor,
                k: qs.Tensor,
                v: qs.Tensor,
                oa: h.OwnedTensor,
                ob: h.OwnedTensor,
                po_2p: qs.Tensor,
                pm_2p: qs.Tensor,
                pl_2p: qs.Tensor,
                p_nax: qs.Tensor,
                s_nax: qs.Tensor,
                m_nax: qs.Tensor,
                scale: f32,
                sq: u32,
                causal_off: u32,
                cur_blocks: u32,
                use_split_nax: bool,

                fn encCur(p: *@This(), c: *qs.PipelineCache, e: *qs.Encoder) anyerror!void {
                    if (p.use_split_nax) {
                        try qs.mlx_nax_sdpa.splitSdpaMlxNax(p.dev, c, e, p.q, p.k, p.v, p.p_nax, p.s_nax, p.m_nax, p.oa.tensor, p.scale, true);
                    } else if (p.sq > 8 and p.dev.info.supportsNax()) {
                        try qs.mlx_nax_sdpa.fullSdpaMlxNax(p.dev, c, e, p.q, p.k, p.v, p.oa.tensor, p.scale, true);
                    } else {
                        try qs.ops.denseSdpaMlx2PassBf16(p.dev, c, e, p.q, p.k, p.v, p.po_2p, p.pm_2p, p.pl_2p, p.oa.tensor, p.scale, true, p.causal_off, p.cur_blocks);
                    }
                }

                fn encRng(p: *@This(), c: *qs.PipelineCache, e: *qs.Encoder) anyerror!void {
                    try qs.ops.denseSdpaMlx2PassBf16(p.dev, c, e, p.q, p.k, p.v, p.po_2p, p.pm_2p, p.pl_2p, p.ob.tensor, p.scale, true, p.causal_off, fixed_blocks);
                }

                fn check(p: *@This()) h.BitCmp {
                    return h.compareTensorsBitExact(p.oa, p.ob);
                }
            };
            const use_split_nax = qs.mlx_nax_sdpa.shouldUseSplitNax(dev, @intCast(hq), @intCast(hkv), @intCast(sq), @intCast(sk_base), @intCast(d));
            var ctx: C = .{
                .dev = dev,
                .q = q.tensor,
                .k = k_2048.tensor,
                .v = v_2048.tensor,
                .oa = oa,
                .ob = ob,
                .po_2p = po_2p.tensor,
                .pm_2p = pm_2p.tensor,
                .pl_2p = pl_2p.tensor,
                .p_nax = p_nax.tensor,
                .s_nax = s_nax.tensor,
                .m_nax = m_nax.tensor,
                .scale = scale,
                .sq = @intCast(sq),
                .causal_off = @intCast(sk_base - sq),
                .cur_blocks = cur_blocks,
                .use_split_nax = use_split_nax,
            };
            const key = try std.fmt.bufPrint(&key_buf, "BI17_21/sdpa_mlx_SK2048_2pass64_M{d}", .{sq});
            try CostBench.racePair(key, "bf16", .mlx, &qctx, &ctx, C.encCur, C.encRng, C.check);
        }
    }

    // ── Family 7: BI24 SDPA tree mask ("array", bf16 additive mask, mlx order) ─
    {
        const fixed_blocks: u32 = 64;
        for (ms) |sq| {
            var q = try h.makeBf16(dev, &.{ 1, hq, sq, d }, 0x5927_0001 +% @as(u64, @intCast(sq)), .normal);
            defer q.deinit();
            var mask = try h.allocZeroOut(dev, &.{ 1, 1, sq, sk_base }, .bfloat16);
            defer mask.deinit();
            // Fill realistic causal tree mask (0.0 allowed, -inf masked for upper triangle).
            const ms_slice = mask.tensor.hostSlice(u16).?;
            const hist_len: usize = @intCast(sk_base - sq);
            for (0..@intCast(sq)) |r| {
                for (0..@intCast(sk_base)) |c_idx| {
                    const allowed = c_idx <= hist_len + r;
                    ms_slice[r * @as(usize, @intCast(sk_base)) + c_idx] = if (allowed) 0x0000 else 0xFF80;
                }
            }
            var oa = try h.allocZeroOut(dev, &.{ 1, hq, sq, d }, .bfloat16);
            defer oa.deinit();
            var ob = try h.allocZeroOut(dev, &.{ 1, hq, sq, d }, .bfloat16);
            defer ob.deinit();

            const cur_blocks = mlxSdpa2PassBlocks(dev.info.name(), @intCast(@divExact(hq, hkv)), @intCast(sq), @intCast(sk_base));
            const max_blk: i32 = @intCast(@max(cur_blocks, fixed_blocks));
            var po_2p = try h.allocZeroOut(dev, &.{ hq, sq, max_blk, d }, .bfloat16);
            defer po_2p.deinit();
            var pm_2p = try h.allocZeroOut(dev, &.{ hq, sq, max_blk }, .float32);
            defer pm_2p.deinit();
            var pl_2p = try h.allocZeroOut(dev, &.{ hq, sq, max_blk }, .float32);
            defer pl_2p.deinit();

            const base_params: QsMaskedSdpaParams = .{
                .B = 1,
                .HQ = @intCast(hq),
                .HKV = @intCast(hkv),
                .SQ = @intCast(sq),
                .SK = @intCast(sk_base),
                .D = @intCast(d),
                .mask_kind = 4, // bf16 additive mask
                .has_sinks = 0,
                .scale = scale,
                .causal_offset = 0,
                .n_splits = 0,
                .window_size = 0,
                .k_sb = k_2048.tensor.strides[0],
                .k_sh = k_2048.tensor.strides[1],
                .k_ss = k_2048.tensor.strides[2],
                .v_sb = v_2048.tensor.strides[0],
                .v_sh = v_2048.tensor.strides[1],
                .v_ss = v_2048.tensor.strides[2],
                .m_sb = 0,
                .m_sh = 0,
                .m_sq = mask.tensor.strides[2],
                .m_sk = mask.tensor.strides[3],
            };
            var cur_2p_params = base_params;
            cur_2p_params.n_splits = cur_blocks;
            var rng_2p_params = base_params;
            rng_2p_params.n_splits = fixed_blocks;

            const C = struct {
                dev: qs.Device,
                q: qs.Tensor,
                k: qs.Tensor,
                v: qs.Tensor,
                mask: qs.Tensor,
                po: qs.Tensor,
                pm: qs.Tensor,
                pl: qs.Tensor,
                oa: h.OwnedTensor,
                ob: h.OwnedTensor,
                sq: u32,
                base_params: QsMaskedSdpaParams,
                cur_2p_params: QsMaskedSdpaParams,
                rng_2p_params: QsMaskedSdpaParams,

                // Served mlx.zig:11648: SQ<=8 masked 2-pass (blocks=BI21), SQ>8 single-pass TG 1024
                fn encCur(p: *@This(), c: *qs.PipelineCache, e: *qs.Encoder) anyerror!void {
                    if (p.sq <= 8) {
                        try dispatchMasked2Pass(p.dev, c, e, p.q, p.k, p.v, p.mask, p.po, p.pm, p.pl, p.oa.tensor, p.cur_2p_params);
                    } else {
                        try dispatchMaskedSinglePass(p.dev, c, e, p.q, p.k, p.v, p.mask, p.oa.tensor, p.base_params);
                    }
                }

                // Option D range plan: fixed-block 2-pass (blocks=64) across M=1..16
                fn encRng(p: *@This(), c: *qs.PipelineCache, e: *qs.Encoder) anyerror!void {
                    try dispatchMasked2Pass(p.dev, c, e, p.q, p.k, p.v, p.mask, p.po, p.pm, p.pl, p.ob.tensor, p.rng_2p_params);
                }

                fn check(p: *@This()) h.BitCmp {
                    return h.compareTensorsBitExact(p.oa, p.ob);
                }
            };
            var ctx: C = .{
                .dev = dev,
                .q = q.tensor,
                .k = k_2048.tensor,
                .v = v_2048.tensor,
                .mask = mask.tensor,
                .po = po_2p.tensor,
                .pm = pm_2p.tensor,
                .pl = pl_2p.tensor,
                .oa = oa,
                .ob = ob,
                .sq = @intCast(sq),
                .base_params = base_params,
                .cur_2p_params = cur_2p_params,
                .rng_2p_params = rng_2p_params,
            };
            const key = try std.fmt.bufPrint(&key_buf, "BI24/sdpa_treemask_mlx_SK2048_M{d}", .{sq});
            try CostBench.racePair(key, "bf16", .mlx, &qctx, &ctx, C.encCur, C.encRng, C.check);
        }
    }

    // ── Family 8: BI50 dense SDPA where SK = hist + M carries M (hist=2048) ──
    {
        for (ms) |sq| {
            const sk_m: i32 = sk_base + sq;
            const n_splits_m: u32 = @min(@as(u32, 32), ceilDiv(@intCast(sk_m), 128)); // 17 for 2048+1..16
            var q = try h.makeBf16(dev, &.{ 1, hq, sq, d }, 0x5928_0001 +% @as(u64, @intCast(sq)), .normal);
            defer q.deinit();
            var km = try h.makeBf16(dev, &.{ 1, hkv, sk_m, d }, 0x5928_0002, .normal);
            defer km.deinit();
            var vm = try h.makeBf16(dev, &.{ 1, hkv, sk_m, d }, 0x5928_0003, .normal);
            defer vm.deinit();
            var oa = try h.allocZeroOut(dev, &.{ 1, hq, sq, d }, .bfloat16);
            defer oa.deinit();
            var ob = try h.allocZeroOut(dev, &.{ 1, hq, sq, d }, .bfloat16);
            defer ob.deinit();

            var pm_sk = try h.allocZeroOut(dev, &.{ hq, sq, @intCast(n_splits_m) }, .float32);
            defer pm_sk.deinit();
            var pl_sk = try h.allocZeroOut(dev, &.{ hq, sq, @intCast(n_splits_m) }, .float32);
            defer pl_sk.deinit();
            var po_sk = try h.allocZeroOut(dev, &.{ hq, sq, @intCast(n_splits_m), d }, .float32);
            defer po_sk.deinit();

            const C = struct {
                dev: qs.Device,
                q: qs.Tensor,
                k: qs.Tensor,
                v: qs.Tensor,
                pm: qs.Tensor,
                pl: qs.Tensor,
                po: qs.Tensor,
                oa: h.OwnedTensor,
                ob: h.OwnedTensor,
                scale: f32,
                causal_off: u32,
                n_splits: u32,

                // Current dense split-K at SK = hist + M
                fn encCur(p: *@This(), c: *qs.PipelineCache, e: *qs.Encoder) anyerror!void {
                    try qs.ops.denseSdpaSplitKBf16(p.dev, c, e, p.q, p.k, p.v, p.pm, p.pl, p.po, p.oa.tensor, p.scale, true, p.causal_off, p.n_splits);
                }

                // Single-pass dense SDPA (no split-K SK-chunk drift) at SK = hist + M
                fn encRng(p: *@This(), c: *qs.PipelineCache, e: *qs.Encoder) anyerror!void {
                    try qs.ops.denseSdpaBf16(p.dev, c, e, p.q, p.k, p.v, p.ob.tensor, p.scale, true, p.causal_off);
                }

                fn check(p: *@This()) h.BitCmp {
                    return h.compareTensorsBitExact(p.oa, p.ob);
                }
            };
            var ctx: C = .{
                .dev = dev,
                .q = q.tensor,
                .k = km.tensor,
                .v = vm.tensor,
                .pm = pm_sk.tensor,
                .pl = pl_sk.tensor,
                .po = po_sk.tensor,
                .oa = oa,
                .ob = ob,
                .scale = scale,
                .causal_off = @intCast(sk_base),
                .n_splits = n_splits_m,
            };
            const key = try std.fmt.bufPrint(&key_buf, "BI50/sdpa_dense_SK2048plusM_M{d}", .{sq});
            try CostBench.racePair(key, "bf16", .fast_lossless, &qctx, &ctx, C.encCur, C.encRng, C.check);
        }
    }

    try mb.done();
}
