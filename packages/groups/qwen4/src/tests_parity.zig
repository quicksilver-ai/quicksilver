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
const pr2 = @import("candidates_pr2.zig");
const pr3a = @import("candidates_pr3a.zig");
const pr3b = @import("candidates_pr3b.zig");
const R = @import("rows.zig").Rows(h.ParityRunner);

comptime {
    std.testing.refAllDecls(pr2);
    std.testing.refAllDecls(pr3a);
    std.testing.refAllDecls(pr3b);
}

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

    var bf_n = try h.makeBf16(qctx.dev, &.{h.GOLDEN_NORM_BF16.len}, h.GOLDEN_SEED, .normal);
    defer bf_n.deinit();
    try std.testing.expectEqualSlices(u16, &h.GOLDEN_NORM_BF16, bf_n.tensor.hostSlice(u16).?);

    var bf_w = try h.makeBf16(qctx.dev, &.{h.GOLDEN_WIDE_BF16.len}, h.GOLDEN_SEED, .wide);
    defer bf_w.deinit();
    try std.testing.expectEqualSlices(u16, &h.GOLDEN_WIDE_BF16, bf_w.tensor.hostSlice(u16).?);

    var f_n = try h.makeF32(qctx.dev, &.{h.GOLDEN_NORM_F32_BITS.len}, h.GOLDEN_SEED, .normal);
    defer f_n.deinit();
    for (h.GOLDEN_NORM_F32_BITS, f_n.tensor.hostSlice(f32).?) |want, got| {
        try std.testing.expectEqual(want, @as(u32, @bitCast(got)));
    }

    var f_w = try h.makeF32(qctx.dev, &.{h.GOLDEN_WIDE_F32_BITS.len}, h.GOLDEN_SEED, .wide);
    defer f_w.deinit();
    for (h.GOLDEN_WIDE_F32_BITS, f_w.tensor.hostSlice(f32).?) |want, got| {
        try std.testing.expectEqual(want, @as(u32, @bitCast(got)));
    }
}

test "qwen4_fus: EPI-01 attnGateMulRot" {
    try R.runEpi01(std.testing.allocator);
}

test "qwen4_s2_1: EPI-01 f16 output 0-ULP parity" {
    const cand1b = @import("candidates_pr1b.zig");
    var qctx = try qs.Context.init(std.testing.allocator);
    defer qctx.deinit();

    const Shape = struct { m_rows: i32, h_count: i32, q_stride: i32 };
    const shapes = [_]Shape{
        .{ .m_rows = 1, .h_count = 8, .q_stride = 4096 },
        .{ .m_rows = 5, .h_count = 12, .q_stride = 6400 },
        .{ .m_rows = 8, .h_count = 16, .q_stride = 8192 },
        .{ .m_rows = 16, .h_count = 8, .q_stride = 4352 },
    };

    var seed_idx: u64 = 0;
    for (shapes) |sh| {
        for ([_]h.Dist{ .normal, .wide }) |dist| {
            seed_idx += 1;
            var attn_out = try h.makeBf16(qctx.dev, &.{ 1, sh.h_count, sh.m_rows, 256 }, 0xE01F_0000 +% seed_idx * 17, dist);
            defer attn_out.deinit();
            var q_proj = try h.makeBf16(qctx.dev, &.{ 1, sh.m_rows, sh.q_stride }, 0xE01F_9000 +% seed_idx * 31, dist);
            defer q_proj.deinit();
            var out_a = try h.allocZeroOut(qctx.dev, &.{ sh.m_rows, sh.h_count * 256 }, .float16);
            defer out_a.deinit();
            var out_b = try h.allocZeroOut(qctx.dev, &.{ sh.m_rows, sh.h_count * 256 }, .float16);
            defer out_b.deinit();

            const Ctx = struct {
                alloc: std.mem.Allocator,
                q: *qs.Context,
                attn: qs.Tensor,
                qp: qs.Tensor,
                oa: qs.Tensor,
                ob: qs.Tensor,
                h_c: i32,
                m: i32,
                qs_s: i32,
                fn encA(p: *@This(), e: *qs.Encoder) anyerror!void {
                    try ctl.launchAttnGateMulRot(p.alloc, p.q.dev, &p.q.pipelines, e, p.attn, p.qp, p.oa, p.h_c, p.m, p.qs_s);
                }
                fn encB(p: *@This(), e: *qs.Encoder) anyerror!void {
                    try cand1b.launchEpi01(p.q.dev, &p.q.pipelines, e, p.attn, p.qp, p.ob, p.h_c, p.m, p.qs_s);
                }
            };
            var c: Ctx = .{
                .alloc = std.testing.allocator,
                .q = &qctx,
                .attn = attn_out.tensor,
                .qp = q_proj.tensor,
                .oa = out_a.tensor,
                .ob = out_b.tensor,
                .h_c = sh.h_count,
                .m = sh.m_rows,
                .qs_s = sh.q_stride,
            };
            try h.submitOne(&qctx, &c, Ctx.encA);
            try h.submitOne(&qctx, &c, Ctx.encB);
            const cmp = h.compareTensorsBitExact(out_a, out_b);
            try std.testing.expect(cmp.same);
            try std.testing.expectEqual(@as(?usize, null), cmp.first_mismatch_byte);
        }
    }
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

test "qwen4_s2_1: MOE-19 SPLIT2 chunk16_offset 0-ULP parity" {
    var qctx = try qs.Context.init(std.testing.allocator);
    defer qctx.deinit();

    const Case = struct {
        e: i32,
        n: i32,
        k: i32,
        row_off: i32,
        slice_rows: i32,
    };
    const cases = [_]Case{
        // Production SPLIT2 gate_up halves (exercises fast_full path with chunk16_offset > 0)
        .{ .e = 8, .n = 1024, .k = 2048, .row_off = 0, .slice_rows = 4096 },
        .{ .e = 8, .n = 1024, .k = 2048, .row_off = 4096, .slice_rows = 4096 },
        // Production SPLIT2 down halves (K=512, fast_full + tail)
        .{ .e = 8, .n = 2048, .k = 512, .row_off = 8192, .slice_rows = 8192 },
        // Odd/non-multiple row_off + tail slice (exercises scalar tail path with offset)
        .{ .e = 5, .n = 131, .k = 256, .row_off = 37, .slice_rows = 213 },
        .{ .e = 5, .n = 131, .k = 256, .row_off = 250, .slice_rows = 405 },
    };

    var seed_idx: u64 = 0;
    for (cases) |tc| {
        seed_idx += 1;
        var w = try h.makeU8(qctx.dev, &.{ tc.e, tc.n, @divExact(tc.k, 2) }, 0x5219_0000 +% seed_idx * 17);
        defer w.deinit();
        var ms = try h.makeU64(qctx.dev, &.{ tc.e, tc.n, @divExact(tc.k, 256) }, 0x5219_5000 +% seed_idx * 29);
        defer ms.deinit();
        var oa = try h.allocZeroOut(qctx.dev, &.{ tc.slice_rows, tc.k }, .int8);
        defer oa.deinit();
        var ob = try h.allocZeroOut(qctx.dev, &.{ tc.slice_rows, tc.k }, .int8);
        defer ob.deinit();

        const Ctx = struct {
            alloc: std.mem.Allocator,
            q: *qs.Context,
            w: qs.Tensor,
            ms: qs.Tensor,
            oa: qs.Tensor,
            ob: qs.Tensor,
            row_off: i32,
            slice_rows: i32,
            k: i32,
            fn encA(p: *@This(), e: *qs.Encoder) anyerror!void {
                try ctl.launchUnpackHint4lMoeToI8ServedOffset(p.alloc, p.q.dev, &p.q.pipelines, e, p.w, p.ms, p.oa, p.row_off, p.slice_rows, p.k);
            }
            fn encB(p: *@This(), e: *qs.Encoder) anyerror!void {
                try pr2.launchDagMoe19Offset(p.q.dev, &p.q.pipelines, e, p.w, p.ms, p.ob, @intCast(p.row_off), @intCast(p.slice_rows), @intCast(p.k));
            }
        };
        var c: Ctx = .{
            .alloc = std.testing.allocator,
            .q = &qctx,
            .w = w.tensor,
            .ms = ms.tensor,
            .oa = oa.tensor,
            .ob = ob.tensor,
            .row_off = tc.row_off,
            .slice_rows = tc.slice_rows,
            .k = tc.k,
        };
        try h.submitOne(&qctx, &c, Ctx.encA);
        try h.submitOne(&qctx, &c, Ctx.encB);
        const cmp = h.compareTensorsBitExact(oa, ob);
        try std.testing.expect(cmp.same);
        try std.testing.expectEqual(@as(?usize, null), cmp.first_mismatch_byte);
    }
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

test "qwen4_s2_1: DRF-04 runtime inter 0-ULP parity" {
    const cand1b = @import("candidates_pr1b.zig");
    var qctx = try qs.Context.init(std.testing.allocator);
    defer qctx.deinit();

    var seed_idx: u64 = 0;
    for ([_]i32{ 512, 3072, 6144, 8192 }) |inter| {
        for ([_]i32{ 1, 5, 8 }) |b_len| {
            for ([_]h.Dist{ .normal, .wide }) |dist| {
                seed_idx += 1;
                var gu = try h.makeBf16(qctx.dev, &.{ 1, b_len, 2 * inter }, 0xD41_0000 +% seed_idx * 17, dist);
                defer gu.deinit();
                var oa = try h.allocZeroOut(qctx.dev, &.{ 1, b_len, inter }, .bfloat16);
                defer oa.deinit();
                var ob = try h.allocZeroOut(qctx.dev, &.{ 1, b_len, inter }, .bfloat16);
                defer ob.deinit();

                const Ctx = struct {
                    alloc: std.mem.Allocator,
                    q: *qs.Context,
                    gu: qs.Tensor,
                    oa: qs.Tensor,
                    ob: qs.Tensor,
                    b_len: i32,
                    inter: i32,
                    fn encA(p: *@This(), e: *qs.Encoder) anyerror!void {
                        try ctl.launchDflash2Swiglu(p.alloc, p.q.dev, &p.q.pipelines, e, p.gu, p.oa, p.b_len, p.inter);
                    }
                    fn encB(p: *@This(), e: *qs.Encoder) anyerror!void {
                        try cand1b.launchDrf04(p.q.dev, &p.q.pipelines, e, p.gu, p.ob, p.b_len, p.inter);
                    }
                };
                var c: Ctx = .{
                    .alloc = std.testing.allocator,
                    .q = &qctx,
                    .gu = gu.tensor,
                    .oa = oa.tensor,
                    .ob = ob.tensor,
                    .b_len = b_len,
                    .inter = inter,
                };
                try h.submitOne(&qctx, &c, Ctx.encA);
                try h.submitOne(&qctx, &c, Ctx.encB);
                const cmp = h.compareTensorsBitExact(oa, ob);
                try std.testing.expect(cmp.same);
                try std.testing.expectEqual(@as(?usize, null), cmp.first_mismatch_byte);
            }
        }
    }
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
