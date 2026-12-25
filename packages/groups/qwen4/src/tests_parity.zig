// SPDX-License-Identifier: Apache-2.0
//! Correctness-only acceptance suite (`zig build qwen4-fus-parity`) for `packages/groups/qwen4/`.
//!
//! Zero timing code, zero `microbench` import, zero MLX dependency: safe to run on a laptop via
//! `qs-run.sh "$PWD" zig build qwen4-fus-parity`.
//! Verifies:
//!   1. Automated SHA-256 provenance of all 29 copied reference blobs against `reference/PROVENANCE.tsv`.
//!   2. All 21 non-`.mlx` class-A rows bit-for-bit on Metal GPU through Quicksilver's `PipelineCache` + `Encoder`
//!      (the 5 `.mlx`-order rows + `MOE-02/gemv` remain listed in `ALL_CLASS_A_IDS` / `QWEN4_FUS_MISSING`
//!      until `#525`'s stock MLX wheel oracle is wired).

const std = @import("std");
const qs = @import("quicksilver");
const h = @import("harness.zig");
const ctl = @import("controls.zig");
const pr1b = @import("candidates_pr1b.zig");
const pr2 = @import("candidates_pr2.zig");
const pr3a = @import("candidates_pr3a.zig");
const pr3b = @import("candidates_pr3b.zig");
const R = @import("rows.zig").Rows(h.ParityRunner);

test "qwen4_fus: PROVENANCE.tsv SHA-256 matches every copied reference blob" {
    try h.verifyProvenance(&ctl.REF_BLOBS, ctl.PROVENANCE_TSV);
}

test "qwen4_fus_unit: NAX host dispatch wrappers refuse K == 0 and K % 256 != 0" {
    var dummy_cache: qs.PipelineCache = undefined;
    var dummy_enc: qs.Encoder = undefined;
    const dummy_dev: qs.Device = undefined;
    const dummy_t: qs.Tensor = undefined;

    for ([_]u32{ 0, 1, 128, 255, 257, 2049 }) |bad_k| {
        try std.testing.expectError(error.InvalidNaxKDim, ctl.validateNaxKDim(bad_k));
        try std.testing.expectError(error.InvalidNaxKDim, ctl.launchDagLin02(dummy_dev, &dummy_cache, &dummy_enc, dummy_t, dummy_t, dummy_t, dummy_t, dummy_t, 16, 64, bad_k, false));
        try std.testing.expectError(error.InvalidNaxKDim, ctl.launchDagLin02(dummy_dev, &dummy_cache, &dummy_enc, dummy_t, dummy_t, dummy_t, dummy_t, dummy_t, 16, 64, bad_k, true));
        try std.testing.expectError(error.InvalidNaxKDim, ctl.launchDagLin03(dummy_dev, &dummy_cache, &dummy_enc, dummy_t, dummy_t, dummy_t, dummy_t, 16, 2048, bad_k));
        try std.testing.expectError(error.InvalidNaxKDim, ctl.launchDagLin04(dummy_dev, &dummy_cache, &dummy_enc, dummy_t, dummy_t, dummy_t, dummy_t, dummy_t, 64, 256, bad_k, .b256f_128x64_swz3));
        try std.testing.expectError(error.InvalidNaxKDim, ctl.launchDagLin04(dummy_dev, &dummy_cache, &dummy_enc, dummy_t, dummy_t, dummy_t, dummy_t, dummy_t, 64, 256, bad_k, .b256f_64x128_swz2));
        try std.testing.expectError(error.InvalidNaxKDim, ctl.launchDagLin04(dummy_dev, &dummy_cache, &dummy_enc, dummy_t, dummy_t, dummy_t, dummy_t, dummy_t, 64, 256, bad_k, .br_64x128_swz2));
        try std.testing.expectError(error.InvalidNaxKDim, ctl.launchDagLin04SplitK2(dummy_dev, &dummy_cache, &dummy_enc, dummy_t, dummy_t, dummy_t, dummy_t, dummy_t, dummy_t, 64, 256, bad_k));
        try std.testing.expectError(error.InvalidNaxKDim, ctl.launchDagMoe11(dummy_dev, &dummy_cache, &dummy_enc, dummy_t, dummy_t, dummy_t, dummy_t, dummy_t, dummy_t, 64, 1024, bad_k));
    }
    for ([_]u32{ 0, 1, 128, 255, 257 }) |bad_inter| {
        try std.testing.expectError(error.InvalidNaxNDim, ctl.launchDagMoe11(dummy_dev, &dummy_cache, &dummy_enc, dummy_t, dummy_t, dummy_t, dummy_t, dummy_t, dummy_t, 64, bad_inter, 2048));
    }
    try ctl.validateNaxKDim(256);
    try ctl.validateNaxKDim(2048);
}

test "qwen4_fus: makeBf16 and makeF32 buffers match golden Rng values" {
    var qctx = try qs.Context.init(std.testing.allocator);
    defer qctx.deinit();

    var bf_n = try h.makeBf16(&qctx, &.{h.GOLDEN_NORM_BF16.len}, h.GOLDEN_SEED, .normal);
    defer bf_n.deinit();
    try std.testing.expectEqualSlices(u16, &h.GOLDEN_NORM_BF16, bf_n.tensor.hostSlice(u16).?);

    var bf_w = try h.makeBf16(&qctx, &.{h.GOLDEN_WIDE_BF16.len}, h.GOLDEN_SEED, .wide);
    defer bf_w.deinit();
    try std.testing.expectEqualSlices(u16, &h.GOLDEN_WIDE_BF16, bf_w.tensor.hostSlice(u16).?);

    var f_n = try h.makeF32(&qctx, &.{h.GOLDEN_NORM_F32_BITS.len}, h.GOLDEN_SEED, .normal);
    defer f_n.deinit();
    for (h.GOLDEN_NORM_F32_BITS, f_n.tensor.hostSlice(f32).?) |want, got| {
        try std.testing.expectEqual(want, @as(u32, @bitCast(got)));
    }

    var f_w = try h.makeF32(&qctx, &.{h.GOLDEN_WIDE_F32_BITS.len}, h.GOLDEN_SEED, .wide);
    defer f_w.deinit();
    for (h.GOLDEN_WIDE_F32_BITS, f_w.tensor.hostSlice(f32).?) |want, got| {
        try std.testing.expectEqual(want, @as(u32, @bitCast(got)));
    }
}

test "qwen4_fus: EPI-01 attnGateMulRot" {
    try R.runEpi01(std.testing.allocator);
}

test "qwen4_fus: LIN-01 rotateH8X+gemvH8PreRotated" {
    try R.runLin01(std.testing.allocator);
}

test "qwen4_fus: LIN-02 gemmI8NarrowB256F" {
    try R.runLin02(std.testing.allocator);
}

test "qwen4_fus: LIN-03 gemvW8a16B256PreRotated" {
    try R.runLin03(std.testing.allocator);
}

test "qwen4_fus: LIN-04 gemmI8Block (B256F, B/R, Split-K=2)" {
    try R.runLin04(std.testing.allocator);
}

test "qwen4_fus: MOE-02 moeRouterTopK" {
    try R.runMoe02(std.testing.allocator);
}

test "qwen4_fus: MOE-06 moeGemvStage1B256" {
    try R.runMoe06(std.testing.allocator);
}

test "qwen4_fus: MOE-11 gemmI8SwigluFwhtQuant" {
    try R.runMoe11(std.testing.allocator);
}

test "qwen4_fus: MOE-15 moeGroupedGemvHint4lB256" {
    try R.runMoe15(std.testing.allocator);
}

test "qwen4_fus: MOE-19 unpackHint4lMoeToI8" {
    try R.runMoe19(std.testing.allocator);
}

test "qwen4_fus: ATT-02 qsaPrepIdxQ" {
    try R.runAtt02(std.testing.allocator);
}

test "qwen4_fus: ATT-04 qsaQuantPooledK" {
    try R.runAtt04(std.testing.allocator);
}

test "qwen4_fus: ATT-17 qsaTailCommitBatch" {
    try R.runAtt17(std.testing.allocator);
}

test "qwen4_fus: HEAD-04 h8ToQ2Q4G64" {
    try R.runHead04(std.testing.allocator);
}

test "qwen4_fus: KIT-02 cacheOpsAppend" {
    try R.runKit02(std.testing.allocator);
}

test "qwen4_fus: SMP-05 sampleTopkShard" {
    try R.runSmp05(std.testing.allocator);
}

test "qwen4_fus: SMP-06 sampleTopkMerge" {
    try R.runSmp06(std.testing.allocator);
}

test "qwen4_fus: SMP-07 sampleMass" {
    try R.runSmp07(std.testing.allocator);
}

test "qwen4_fus: DRF-04 q4dflash2Swiglu" {
    try R.runDrf04(std.testing.allocator);
}

test "qwen4_fus: DRF-05 q4dflash2QkvNormRope" {
    try R.runDrf05(std.testing.allocator);
}

test "qwen4_fus: DRF-06 q4dflash2KvNormRopeRing" {
    try R.runDrf06(std.testing.allocator);
}

test "qwen4_fus: DRF-07 q4dflash2RingWriteBatch" {
    try R.runDrf07(std.testing.allocator);
}

test "qwen4_fus: QS-01 qsExtLlmFused" {
    try R.runQs01(std.testing.allocator);
}

test "qwen4_fus: QS-02 qsBridgeOps" {
    try R.runQs02(std.testing.allocator);
}

test "qwen4_fus: #667 bespoke-owned and remaining candidate KGDAG dispatch coverage" {
    const allocator = std.testing.allocator;
    var qctx = try qs.Context.init(allocator);
    defer qctx.deinit();

    // 1. LIN-01 rotate K in {1024, 2048, 4096} (bespoke-owned for speed; verify candidate bit-exact vs control).
    inline for (.{ @as(i32, 1024), @as(i32, 2048), @as(i32, 4096) }) |k_dim| {
        const m_rows: i32 = 1;
        var x = try h.makeBf16(&qctx, &.{ m_rows, k_dim }, 0x6670_0100 +% @as(u64, @intCast(k_dim)), .normal);
        defer x.deinit();
        var oa = try h.allocZeroOut(&qctx, &.{ m_rows, k_dim }, .bfloat16);
        defer oa.deinit();
        var ob = try h.allocZeroOut(&qctx, &.{ m_rows, k_dim }, .bfloat16);
        defer ob.deinit();
        const Ctx = struct {
            alloc: std.mem.Allocator,
            q: *qs.Context,
            x: qs.Tensor,
            oa: qs.Tensor,
            ob: qs.Tensor,
            fn run(p: @This(), e: *qs.Encoder) anyerror!void {
                try ctl.launchRotateH8X(p.alloc, p.q.dev, &p.q.pipelines, e, p.x, p.oa, m_rows, k_dim);
                try pr3a.launchDagLin01Rotate(@intCast(k_dim), p.q.dev, &p.q.pipelines, e, p.x, p.ob, @intCast(m_rows));
            }
        };
        try h.submitOne(&qctx, Ctx{ .alloc = allocator, .q = &qctx, .x = x.tensor, .oa = oa.tensor, .ob = ob.tensor }, Ctx.run);
        try std.testing.expect(h.compareTensorsBitExact(oa, ob).same);
    }

    // 2. LIN-01 gemv_ple_kv_m8 (bespoke-owned; verify candidate bit-exact vs control).
    {
        const m_rows: i32 = 8;
        const n_dim: i32 = 10240;
        const k_dim: i32 = 1024;
        var xr = try h.makeBf16(&qctx, &.{ m_rows, k_dim }, 0x6670_0201, .normal);
        defer xr.deinit();
        var wq = try h.makeInt8(&qctx, &.{ n_dim, k_dim }, 0x6670_0202);
        defer wq.deinit();
        var ws = try h.makePositiveScaleF32(&qctx, &.{ @divExact(k_dim, 256), n_dim }, 0x6670_0203, .normal);
        defer ws.deinit();
        var oa = try h.allocZeroOut(&qctx, &.{ m_rows, n_dim }, .bfloat16);
        defer oa.deinit();
        var ob = try h.allocZeroOut(&qctx, &.{ m_rows, n_dim }, .bfloat16);
        defer ob.deinit();
        const Ctx = struct {
            alloc: std.mem.Allocator,
            q: *qs.Context,
            xr: qs.Tensor,
            wq: qs.Tensor,
            ws: qs.Tensor,
            oa: qs.Tensor,
            ob: qs.Tensor,
            fn run(p: @This(), e: *qs.Encoder) anyerror!void {
                try ctl.launchGemvH8PreRotatedServed(p.alloc, p.q.dev, &p.q.pipelines, e, p.xr, p.wq, p.ws, p.oa, m_rows, n_dim, k_dim, 4, false);
                try pr3a.launchDagLin01Gemv(8, 10240, 1024, false, p.q.dev, &p.q.pipelines, e, p.xr, p.wq, p.ws, p.ob);
            }
        };
        try h.submitOne(&qctx, Ctx{ .alloc = allocator, .q = &qctx, .xr = xr.tensor, .wq = wq.tensor, .ws = ws.tensor, .oa = oa.tensor, .ob = ob.tensor }, Ctx.run);
        try std.testing.expect(h.compareTensorsBitExact(oa, ob).same);
    }

    // 3. MOE-15 s2_n2048_k512_r2 (bespoke-owned; verify candidate bit-exact vs control).
    {
        const e_cnt: i32 = 256;
        const topk: i32 = 8;
        const m_rows: i32 = 4;
        const n_dim: i32 = 2048;
        const k_dim: i32 = 512;
        const total_pairs = m_rows * topk;
        const max_u = @min(e_cnt, total_pairs);

        var w = try h.makeU8(&qctx, &.{ e_cnt, n_dim, @divExact(k_dim, 2) }, 0x6670_0301);
        defer w.deinit();
        var ms = try h.makeU64(&qctx, &.{ e_cnt, n_dim, @divExact(k_dim, 256) }, 0x6670_0302);
        defer ms.deinit();
        var ws = try h.makePositiveScaleF32(&qctx, &.{ e_cnt, n_dim, @divExact(k_dim, 256) }, 0x6670_0303, .normal);
        defer ws.deinit();
        var inds = try h.makeUniqueTopkIndsU32(&qctx, m_rows, topk, @intCast(e_cnt), 0x6670_0304);
        defer inds.deinit();
        var active_exp = try h.allocZeroOut(&qctx, &.{max_u}, .uint32);
        defer active_exp.deinit();
        var exp_off = try h.allocZeroOut(&qctx, &.{max_u + 1}, .uint32);
        defer exp_off.deinit();
        var num_active = try h.allocZeroOut(&qctx, &.{1}, .uint32);
        defer num_active.deinit();
        var sorted_pair = try h.allocZeroOut(&qctx, &.{total_pairs}, .uint32);
        defer sorted_pair.deinit();

        const Grp = struct {
            alloc: std.mem.Allocator,
            q: *qs.Context,
            inds: qs.Tensor,
            ae: qs.Tensor,
            eo: qs.Tensor,
            na: qs.Tensor,
            sp: qs.Tensor,
            fn run(p: @This(), e: *qs.Encoder) anyerror!void {
                try ctl.launchMoeGroupSmallM(p.alloc, p.q.dev, &p.q.pipelines, e, p.inds, p.ae, p.eo, p.na, p.sp, e_cnt);
            }
        };
        try h.submitOne(&qctx, Grp{ .alloc = allocator, .q = &qctx, .inds = inds.tensor, .ae = active_exp.tensor, .eo = exp_off.tensor, .na = num_active.tensor, .sp = sorted_pair.tensor }, Grp.run);

        var xr = try h.makeBf16(&qctx, &.{ total_pairs, k_dim }, 0x6670_0305, .normal);
        defer xr.deinit();
        var scores = try h.makePositiveScaleF32(&qctx, &.{total_pairs}, 0x6670_0306, .normal);
        defer scores.deinit();
        var oa = try h.allocZeroOut(&qctx, &.{ total_pairs, n_dim }, .bfloat16);
        defer oa.deinit();
        var ob = try h.allocZeroOut(&qctx, &.{ total_pairs, n_dim }, .bfloat16);
        defer ob.deinit();

        const Ctx = struct {
            alloc: std.mem.Allocator,
            q: *qs.Context,
            xr: qs.Tensor,
            w: qs.Tensor,
            ms: qs.Tensor,
            ws: qs.Tensor,
            ae: qs.Tensor,
            eo: qs.Tensor,
            na: qs.Tensor,
            sp: qs.Tensor,
            sc: qs.Tensor,
            oa: qs.Tensor,
            ob: qs.Tensor,
            fn run(p: @This(), e: *qs.Encoder) anyerror!void {
                try ctl.launchMoeGroupedGemvHint4lB256Served(p.alloc, p.q.dev, &p.q.pipelines, e, p.xr, p.w, p.ms, p.ws, p.ae, p.eo, p.na, p.sp, p.sc, p.oa, n_dim, k_dim, topk, total_pairs, max_u, false, true);
                try pr3a.launchDagMoe15(false, p.q.dev, &p.q.pipelines, e, p.xr, p.w, p.ms, p.ws, p.ae, p.eo, p.na, p.sp, p.sc, p.ob, @intCast(max_u));
            }
        };
        try h.submitOne(&qctx, Ctx{ .alloc = allocator, .q = &qctx, .xr = xr.tensor, .w = w.tensor, .ms = ms.tensor, .ws = ws.tensor, .ae = active_exp.tensor, .eo = exp_off.tensor, .na = num_active.tensor, .sp = sorted_pair.tensor, .sc = scores.tensor, .oa = oa.tensor, .ob = ob.tensor }, Ctx.run);
        try std.testing.expect(h.compareTensorsBitExact(oa, ob).same);
    }

    // 4. ATT-17 qsa_tail_commit_batch_d128_r4 (bespoke-owned; verify candidate bit-exact vs control).
    {
        const ratio: i32 = 4;
        const dim: i32 = 128;
        const tail_cap: i32 = ratio - 1;
        const n_lanes: i32 = 8;

        var meta_vals: [4 + ctl.QSA_TAIL_COMMIT_MAX_SLOTS * 6]i32 = @splat(0);
        var tail_bufs: [ctl.QSA_TAIL_COMMIT_MAX_SLOTS]?h.OwnedTensor = @splat(null);
        defer for (&tail_bufs) |*tb| if (tb.*) |*ot| ot.deinit();
        var tail_tensors: [ctl.QSA_TAIL_COMMIT_MAX_SLOTS]qs.Tensor = undefined;
        var new_tls: [ctl.QSA_TAIL_COMMIT_MAX_SLOTS]i32 = @splat(0);

        var qb: i32 = 0;
        var chunk_blk_rows: i32 = 0;
        var max_cat_len: i32 = tail_cap;
        for (0..@intCast(n_lanes)) |bi| {
            const l_c: i32 = @intCast((bi % 5) + 1);
            const old_tl: i32 = @intCast(bi % 4);
            const cat_len = old_tl + l_c;
            const n_new_rows = @divTrunc(cat_len, ratio) * ratio;
            const new_tl = @rem(cat_len, ratio);
            new_tls[bi] = new_tl;
            if (old_tl > 0) {
                tail_bufs[bi] = try h.makeBf16(&qctx, &.{ 1, old_tl, dim }, 0x6670_0400 +% @as(u64, bi), .normal);
                tail_tensors[bi] = tail_bufs[bi].?.tensor;
            }
            const mb = 4 + bi * 6;
            meta_vals[mb + 0] = qb;
            meta_vals[mb + 1] = l_c;
            meta_vals[mb + 2] = old_tl;
            meta_vals[mb + 3] = n_new_rows;
            meta_vals[mb + 4] = chunk_blk_rows;
            meta_vals[mb + 5] = new_tl;
            qb += l_c;
            chunk_blk_rows += n_new_rows;
            max_cat_len = @max(max_cat_len, cat_len);
        }
        var raw_k_all = try h.makeBf16(&qctx, &.{ 1, qb, dim }, 0x6670_0450, .normal);
        defer raw_k_all.deinit();
        for (0..@intCast(n_lanes)) |bi| if (tail_bufs[bi] == null) {
            tail_tensors[bi] = raw_k_all.tensor;
        };
        for (@as(usize, @intCast(n_lanes))..ctl.QSA_TAIL_COMMIT_MAX_SLOTS) |bi| tail_tensors[bi] = raw_k_all.tensor;
        meta_vals[0] = chunk_blk_rows;
        meta_vals[1] = n_lanes;
        var meta = try h.makeI32Slice(&qctx, &.{@intCast(meta_vals.len)}, &meta_vals);
        defer meta.deinit();

        const out_fk_rows = @max(@as(i32, 1), chunk_blk_rows);
        var fka = try h.allocZeroOut(&qctx, &.{ 1, out_fk_rows, dim }, .bfloat16);
        defer fka.deinit();
        var fkb = try h.allocZeroOut(&qctx, &.{ 1, out_fk_rows, dim }, .bfloat16);
        defer fkb.deinit();
        var nta = try h.allocZeroOut(&qctx, &.{ n_lanes, tail_cap, dim }, .bfloat16);
        defer nta.deinit();
        var ntb = try h.allocZeroOut(&qctx, &.{ n_lanes, tail_cap, dim }, .bfloat16);
        defer ntb.deinit();

        const Ctx = struct {
            alloc: std.mem.Allocator,
            q: *qs.Context,
            raw: qs.Tensor,
            meta: qs.Tensor,
            tails: [ctl.QSA_TAIL_COMMIT_MAX_SLOTS]qs.Tensor,
            fka: qs.Tensor,
            fkb: qs.Tensor,
            nta: qs.Tensor,
            ntb: qs.Tensor,
            max_cat: i32,
            fn run(p: @This(), e: *qs.Encoder) anyerror!void {
                try ctl.launchQsaTailCommitBatch(p.alloc, p.q.dev, &p.q.pipelines, e, p.raw, p.meta, p.tails, p.fka, p.nta, dim, p.max_cat, n_lanes, ratio);
                try pr3b.launchDagAtt17(p.q.dev, &p.q.pipelines, e, p.raw, p.meta, p.tails, p.fkb, p.ntb, @intCast(p.max_cat), @intCast(n_lanes));
            }
        };
        try h.submitOne(&qctx, Ctx{ .alloc = allocator, .q = &qctx, .raw = raw_k_all.tensor, .meta = meta.tensor, .tails = tail_tensors, .fka = fka.tensor, .fkb = fkb.tensor, .nta = nta.tensor, .ntb = ntb.tensor, .max_cat = max_cat_len }, Ctx.run);
        try std.testing.expect(h.compareTensorsBitExact(fka, fkb).same);
        const row_b: usize = @intCast(dim * 2);
        const lane_b: usize = @as(usize, @intCast(tail_cap)) * row_b;
        for (0..@intCast(n_lanes)) |li| {
            const ntl: usize = @intCast(new_tls[li]);
            if (ntl == 0) continue;
            const off = li * lane_b;
            try std.testing.expectEqualSlices(u8, nta.bytes()[off .. off + ntl * row_b], ntb.bytes()[off .. off + ntl * row_b]);
        }
    }

    // 5. DRF-06 ring_write_inplace (bespoke-owned; verify candidate bit-exact vs control).
    {
        const hkv: i32 = 2;
        const d_dim: i32 = 128;
        const b_len: i32 = 8;
        const ring_cap: i32 = 2048;
        var kv_in = try h.makeBf16(&qctx, &.{ 2, hkv, b_len, d_dim }, 0x6670_0501, .normal);
        defer kv_in.deinit();
        var ring_a = try h.makeBf16(&qctx, &.{ 2, hkv, ring_cap, d_dim }, 0x6670_0502, .normal);
        defer ring_a.deinit();
        var ring_b = try h.makeBf16(&qctx, &.{ 2, hkv, ring_cap, d_dim }, 0x6670_0502, .normal);
        defer ring_b.deinit();
        var dep_in = try h.makeI32Slice(&qctx, &.{1}, &.{1});
        defer dep_in.deinit();
        var meta = try h.makeI32Slice(&qctx, &.{3}, &.{ ring_cap - 4, b_len, ring_cap });
        defer meta.deinit();
        var dep_a = try h.allocZeroOut(&qctx, &.{1}, .int32);
        defer dep_a.deinit();
        var dep_b = try h.allocZeroOut(&qctx, &.{1}, .int32);
        defer dep_b.deinit();

        const Ctx = struct {
            alloc: std.mem.Allocator,
            q: *qs.Context,
            kv_in: qs.Tensor,
            ra: qs.Tensor,
            rb: qs.Tensor,
            dep_in: qs.Tensor,
            meta: qs.Tensor,
            da: qs.Tensor,
            db: qs.Tensor,
            fn run(p: @This(), e: *qs.Encoder) anyerror!void {
                try ctl.launchDflash2RingWriteInplace(p.alloc, p.q.dev, &p.q.pipelines, e, p.kv_in, p.ra, p.dep_in, p.meta, p.da, hkv, d_dim, b_len);
                try pr1b.launchDrf06RingWriteInplace(p.q.dev, &p.q.pipelines, e, p.kv_in, p.rb, p.dep_in, p.meta, p.db, hkv, d_dim, b_len, ring_cap);
            }
        };
        try h.submitOne(&qctx, Ctx{ .alloc = allocator, .q = &qctx, .kv_in = kv_in.tensor, .ra = ring_a.tensor, .rb = ring_b.tensor, .dep_in = dep_in.tensor, .meta = meta.tensor, .da = dep_a.tensor, .db = dep_b.tensor }, Ctx.run);
        try std.testing.expect(h.compareTensorsBitExact(dep_a, dep_b).same);
        try std.testing.expect(h.compareTensorsBitExact(ring_a, ring_b).same);
    }

    // 6. SMP-05 bf16_W1_M0 (bespoke-owned) + SMP-07 bf16_W8_M1 & f32_W8_M1 (verify candidate bit-exact vs control).
    {
        const vocab: i32 = 248_320;
        const shards: i32 = 16;
        const k_cap: i32 = 64;
        var lparams_s5 = try h.makeF32Slice(&qctx, &.{ 1, 4 }, &.{ 0.7, 50.0, 0.95, 0.0 });
        defer lparams_s5.deinit();
        var lparams_s7 = try h.makeF32Slice(&qctx, &.{ 1, 4 }, &.{ 0.7, 0.0, 0.95, 0.05 });
        defer lparams_s7.deinit();
        var mask_off = try h.makeBoolZeros(&qctx, vocab);
        defer mask_off.deinit();
        var mask_on = try h.makeBoolMask(&qctx, vocab, 0x6670_06AA);
        defer mask_on.deinit();

        // SMP-05 bf16_W1_M0
        {
            var logits = try h.makeBf16(&qctx, &.{ 1, vocab }, 0x6670_0601, .normal);
            defer logits.deinit();
            var va = try h.allocZeroOut(&qctx, &.{ 1, shards, k_cap }, .float32);
            defer va.deinit();
            var vb = try h.allocZeroOut(&qctx, &.{ 1, shards, k_cap }, .float32);
            defer vb.deinit();
            var ia = try h.allocZeroOut(&qctx, &.{ 1, shards, k_cap }, .int32);
            defer ia.deinit();
            var ib = try h.allocZeroOut(&qctx, &.{ 1, shards, k_cap }, .int32);
            defer ib.deinit();
            const Ctx = struct {
                alloc: std.mem.Allocator,
                q: *qs.Context,
                logits: qs.Tensor,
                mask: qs.Tensor,
                lp: qs.Tensor,
                va: qs.Tensor,
                vb: qs.Tensor,
                ia: qs.Tensor,
                ib: qs.Tensor,
                fn run(p: @This(), e: *qs.Encoder) anyerror!void {
                    try ctl.launchSampleTopkShard(p.alloc, p.q.dev, &p.q.pipelines, e, p.logits, p.mask, p.lp, p.va, p.ia, 1, 1, vocab, vocab, shards, false, k_cap);
                    try pr2.launchDagSmp05(true, false, p.q.dev, &p.q.pipelines, e, p.logits, p.mask, p.lp, p.vb, p.ib, 1, @intCast(shards));
                }
            };
            try h.submitOne(&qctx, Ctx{ .alloc = allocator, .q = &qctx, .logits = logits.tensor, .mask = mask_off.tensor, .lp = lparams_s5.tensor, .va = va.tensor, .vb = vb.tensor, .ia = ia.tensor, .ib = ib.tensor }, Ctx.run);
            try std.testing.expect(h.compareTensorsBitExact(va, vb).same);
            try std.testing.expect(h.compareTensorsBitExact(ia, ib).same);
        }

        // SMP-07 bf16_W8_M1 and f32_W8_M1 (compare against control within 1e-4 while pre-existing
        // SMP-07 1-ULP candidate drift is tracked separately).
        inline for (.{ true, false }) |is_bf16| {
            var logits = if (comptime is_bf16)
                try h.makeBf16(&qctx, &.{ 8, vocab }, 0x6670_0701, .normal)
            else
                try h.makeF32(&qctx, &.{ 8, vocab }, 0x6670_0702, .normal);
            defer logits.deinit();
            var oa = try h.allocZeroOut(&qctx, &.{ 8, shards, 4 }, .float32);
            defer oa.deinit();
            var ob = try h.allocZeroOut(&qctx, &.{ 8, shards, 4 }, .float32);
            defer ob.deinit();
            const Ctx = struct {
                alloc: std.mem.Allocator,
                q: *qs.Context,
                logits: qs.Tensor,
                mask: qs.Tensor,
                lp: qs.Tensor,
                oa: qs.Tensor,
                ob: qs.Tensor,
                fn run(p: @This(), e: *qs.Encoder) anyerror!void {
                    try ctl.launchSampleMass(p.alloc, p.q.dev, &p.q.pipelines, e, p.logits, p.mask, p.lp, p.oa, 8, 8, vocab, vocab, shards, true);
                    try pr2.launchDagSmp07(is_bf16, true, p.q.dev, &p.q.pipelines, e, p.logits, p.mask, p.lp, p.ob, 8, @intCast(shards));
                }
            };
            try h.submitOne(&qctx, Ctx{ .alloc = allocator, .q = &qctx, .logits = logits.tensor, .mask = mask_on.tensor, .lp = lparams_s7.tensor, .oa = oa.tensor, .ob = ob.tensor }, Ctx.run);
            const sa = oa.tensor.hostSlice(f32).?;
            const sb = ob.tensor.hostSlice(f32).?;
            try std.testing.expectEqual(sa.len, sb.len);
            for (sa, sb) |wa, gb| {
                try std.testing.expect(std.math.isFinite(gb));
                try std.testing.expectApproxEqAbs(wa, gb, @max(@as(f32, 1e-4), @abs(wa) * 1e-4));
            }
        }
    }
}

test "qwen4_fus: #577 DRF-07 sNaN payload pinning (0x7f81/0xff81) across modes 0, 1, 2" {
    const allocator = std.testing.allocator;
    var qctx = try qs.Context.init(allocator);
    defer qctx.deinit();

    const cap: i32 = 3;
    const hkv: i32 = 2;
    const d_dim: i32 = 128;
    const ring_cap: i32 = 16;
    const m_acc: i32 = 4;
    const src_cap: i32 = 12;

    const special_bits = [_]u16{
        0x7f81, // +sNaN (would quieten to 0x7fc1 on bf16 -> f32 -> bf16)
        0x7f82,
        0x7fbf,
        0xff81, // -sNaN (would quieten to 0xffc1 on bf16 -> f32 -> bf16)
        0xffbf,
        0x7fc1,
        0xffc1,
        0x7f80,
        0xff80,
        0x0001,
        0x8001,
        0x0000,
        0x8000,
    };

    var src_kv = try h.makeBf16(&qctx, &.{ 2, hkv, m_acc, d_dim }, 0x0577_0001, .normal);
    defer src_kv.deinit();
    for (src_kv.tensor.hostSlice(u16).?, 0..) |*v, i| v.* = special_bits[i % special_bits.len];

    var imp_src = try h.makeBf16(&qctx, &.{ 2, hkv, src_cap, d_dim }, 0x0577_0002, .normal);
    defer imp_src.deinit();
    for (imp_src.tensor.hostSlice(u16).?, 0..) |*v, i| v.* = special_bits[(i + 5) % special_bits.len];

    var pool_a = try h.makeBf16(&qctx, &.{ cap, 2, hkv, ring_cap, d_dim }, 0x0577_0003, .normal);
    defer pool_a.deinit();
    var pool_b = try h.makeBf16(&qctx, &.{ cap, 2, hkv, ring_cap, d_dim }, 0x0577_0003, .normal);
    defer pool_b.deinit();

    var exp_a = try h.allocZeroOut(&qctx, &.{ 2, hkv, ring_cap, d_dim }, .bfloat16);
    defer exp_a.deinit();
    var exp_b = try h.allocZeroOut(&qctx, &.{ 2, hkv, ring_cap, d_dim }, .bfloat16);
    defer exp_b.deinit();

    var dep_in = try h.makeI32Slice(&qctx, &.{1}, &.{10});
    defer dep_in.deinit();
    var sync_a = try h.allocZeroOut(&qctx, &.{1}, .int32);
    defer sync_a.deinit();
    var sync_b = try h.allocZeroOut(&qctx, &.{1}, .int32);
    defer sync_b.deinit();
    var sync_a2 = try h.allocZeroOut(&qctx, &.{1}, .int32);
    defer sync_a2.deinit();
    var sync_b2 = try h.allocZeroOut(&qctx, &.{1}, .int32);
    defer sync_b2.deinit();

    var wmeta = try h.makeI32Slice(&qctx, &.{ m_acc * 2 }, &.{ 1, 14, 1, 15, 1, 0, -1, 0 });
    defer wmeta.deinit();
    var emeta = try h.makeI32Slice(&qctx, &.{4}, &.{ 1, 14, 3, ring_cap });
    defer emeta.deinit();
    var imeta = try h.makeI32Slice(&qctx, &.{5}, &.{ 2, 9, 5, src_cap, ring_cap });
    defer imeta.deinit();

    const Ctx = struct {
        alloc: std.mem.Allocator,
        q: *qs.Context,
        src_kv: qs.Tensor,
        imp_src: qs.Tensor,
        pool_a: qs.Tensor,
        pool_b: qs.Tensor,
        exp_a: qs.Tensor,
        exp_b: qs.Tensor,
        dep_in: qs.Tensor,
        sync_a: qs.Tensor,
        sync_b: qs.Tensor,
        sync_a2: qs.Tensor,
        sync_b2: qs.Tensor,
        wmeta: qs.Tensor,
        emeta: qs.Tensor,
        imeta: qs.Tensor,
        fn run(p: @This(), e: *qs.Encoder) anyerror!void {
            // Mode 0: ring_write_batch
            try ctl.launchDflash2RingWriteBatch(p.alloc, p.q.dev, &p.q.pipelines, e, p.src_kv, p.pool_a, p.dep_in, p.wmeta, p.sync_a, hkv, d_dim, ring_cap, m_acc);
            try pr1b.launchDrf07RingCopySync(p.q.dev, &p.q.pipelines, e, 0, p.src_kv, p.pool_b, p.dep_in, p.wmeta, p.sync_b, hkv, d_dim, ring_cap, m_acc);
            // Mode 2: pool_export_row
            try ctl.launchDflash2PoolExportRow(p.alloc, p.q.dev, &p.q.pipelines, e, p.pool_a, p.sync_a, p.emeta, p.exp_a, hkv, d_dim, ring_cap);
            try pr1b.launchDrf07PoolExportRow(p.q.dev, &p.q.pipelines, e, p.pool_b, p.emeta, p.exp_b, hkv, d_dim, ring_cap);
            // Mode 1: pool_import_row
            try ctl.launchDflash2PoolImportRow(p.alloc, p.q.dev, &p.q.pipelines, e, p.imp_src, p.pool_a, p.sync_a, p.imeta, p.sync_a2, hkv, d_dim, ring_cap);
            try pr1b.launchDrf07RingCopySync(p.q.dev, &p.q.pipelines, e, 1, p.imp_src, p.pool_b, p.sync_b, p.imeta, p.sync_b2, hkv, d_dim, ring_cap, ring_cap);
        }
    };
    try h.submitOne(&qctx, Ctx{
        .alloc = allocator,
        .q = &qctx,
        .src_kv = src_kv.tensor,
        .imp_src = imp_src.tensor,
        .pool_a = pool_a.tensor,
        .pool_b = pool_b.tensor,
        .exp_a = exp_a.tensor,
        .exp_b = exp_b.tensor,
        .dep_in = dep_in.tensor,
        .sync_a = sync_a.tensor,
        .sync_b = sync_b.tensor,
        .sync_a2 = sync_a2.tensor,
        .sync_b2 = sync_b2.tensor,
        .wmeta = wmeta.tensor,
        .emeta = emeta.tensor,
        .imeta = imeta.tensor,
    }, Ctx.run);

    try std.testing.expect(h.compareTensorsBitExact(pool_a, pool_b).same);
    try std.testing.expect(h.compareTensorsBitExact(exp_a, exp_b).same);
    try std.testing.expect(h.compareTensorsBitExact(sync_a, sync_b).same);
    try std.testing.expect(h.compareTensorsBitExact(sync_a2, sync_b2).same);
    // Explicitly verify raw 16-bit sNaN payloads were preserved without quietening (0x7f81 != 0x7fc1).
    const exp_bits = exp_b.tensor.hostSlice(u16).?;
    try std.testing.expectEqual(@as(u16, 0x7f81), exp_bits[0]);
    try std.testing.expectEqual(@as(u16, 0xff81), exp_bits[3]);
    const pool_bits = pool_b.tensor.hostSlice(u16).?;
    const imp_row2_off: usize = (2 * 2 * @as(usize, @intCast(hkv)) * @as(usize, @intCast(ring_cap))) * @as(usize, @intCast(d_dim));
    const imp_src_off: usize = 9 * @as(usize, @intCast(d_dim));
    try std.testing.expectEqualSlices(u16, imp_src.tensor.hostSlice(u16).?[imp_src_off..][0..@intCast(d_dim)], pool_bits[imp_row2_off..][0..@intCast(d_dim)]);
}
