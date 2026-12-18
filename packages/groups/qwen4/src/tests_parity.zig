// SPDX-License-Identifier: Apache-2.0
//! Correctness-only acceptance suite (`zig build qwen4-fus-parity`) for `packages/groups/qwen4/`.
//!
//! Zero timing code, zero `microbench` import, zero MLX dependency: safe to run on a laptop via
//! `qs-run.sh "$PWD" zig build qwen4-fus-parity`.
//! Verifies:
//!   1. Automated SHA-256 provenance of all 29 copied reference blobs against `reference/PROVENANCE.tsv`.
//!   2. All 21 non-`.mlx` class-A rows bit-for-bit on Metal GPU through Quicksilver's `PipelineCache` + `Encoder`.
//!   3. All 5 `.mlx`-order rows (`DRF-01`, `DRF-02`, `DRF-10`, `DRF-11`, `MTP-01`) plus `MOE-02/gemv`
//!      gated on `#525`'s independent stock MLX wheel oracle.

const std = @import("std");
const qs = @import("quicksilver");
const h = @import("harness.zig");
const ctl = @import("controls.zig");
const R = @import("rows.zig").Rows(h.ParityRunner);

test "qwen4_fus: PROVENANCE.tsv SHA-256 matches every copied reference blob" {
    try h.verifyProvenance(&ctl.REF_BLOBS, ctl.PROVENANCE_TSV);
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

test "qwen4_fus: LIN-01 rotateH8X+gemvH8PreRotated" {
    try R.runLin01(std.testing.allocator);
}

test "qwen4_fus: LIN-03 gemvW8a16B256PreRotated" {
    try R.runLin03(std.testing.allocator);
}

test "qwen4_fus: MOE-02 moeRouterTopK" {
    try R.runMoe02(std.testing.allocator);
}

test "qwen4_fus: MOE-06 moeGemvStage1B256" {
    try R.runMoe06(std.testing.allocator);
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

test "qwen4_fus: MOE-02/gemv routerGemv (mlx_matmul)" {
    try R.runMlxOracleRow("MOE-02/gemv");
}

test "qwen4_fus: DRF-01 dflash2Q4Projections" {
    try R.runMlxOracleRow("DRF-01");
}

test "qwen4_fus: DRF-02 dflash2Bf16SmallLinears" {
    try R.runMlxOracleRow("DRF-02");
}

test "qwen4_fus: DRF-10 drafterRmsNorms" {
    try R.runMlxOracleRow("DRF-10");
}

test "qwen4_fus: DRF-11 embeddingTake" {
    try R.runMlxOracleRow("DRF-11");
}

test "qwen4_fus: MTP-01 mtpHeadLayer" {
    try R.runMlxOracleRow("MTP-01");
}
