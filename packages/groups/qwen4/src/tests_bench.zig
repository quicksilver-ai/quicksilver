// SPDX-License-Identifier: Apache-2.0
//! Interleaved A B B A timing + PIPEINFO + bit-exact suite (`zig build qwen4-fus-bench`)
//! for `packages/groups/qwen4/`.
//!
//! Imports pinned MLX-free `microbench_core` (`davidtai/llm-test-infra` `microbench/core.zig`)
//! via `-Dmicrobench=<path>`. Intended for measured GPU runs only; never adds timing code inside
//! Quicksilver itself.

const std = @import("std");
const mb = @import("microbench_core");
const h = @import("harness.zig");
const ctl = @import("controls.zig");

const BenchRunner = struct {
    pub const is_bench = true;

    pub fn beginRow(id: []const u8) !void {
        try ctl.ensureProvenanceVerifiedOnce();
        ctl.clearDispatchCache();
        h.installRanAtexit();
        if (!mb.init()) return error.SkipZigTest;
        h.printPinsOnce("bench");
        h.beginRowKeys(id);
        std.debug.print("qwen4_fus_bench {s}: start ({s})\n", .{ id, mb.method });
    }

    pub fn endRow(id: []const u8) !void {
        ctl.clearDispatchCache();
        try h.endBenchRowKeys(id);
        try mb.done();
    }

    pub fn beginRowSlice(label: []const u8, row_id: []const u8, key_prefix: []const u8) !void {
        try ctl.ensureProvenanceVerifiedOnce();
        ctl.clearDispatchCache();
        if (!mb.init()) return error.SkipZigTest;
        h.printPinsOnce("bench");
        h.beginRowSliceKeys(row_id, key_prefix);
        std.debug.print("qwen4_fus_bench {s}: start ({s})\n", .{ label, mb.method });
    }

    pub fn endRowSlice(row_id: []const u8, key_prefix: []const u8) !void {
        ctl.clearDispatchCache();
        _ = try h.endBenchRowSliceKeys(row_id, key_prefix);
        try mb.done();
    }

    pub fn runPair(
        key: []const u8,
        dtype: []const u8,
        ctx: anytype,
        comptime run_ctrl: fn (@TypeOf(ctx)) anyerror!void,
        comptime run_cand: fn (@TypeOf(ctx)) anyerror!void,
        comptime check_last: fn (@TypeOf(ctx)) h.BitCmp,
    ) !void {
        return runPairArm(key, dtype, "candidate_stub", false, ctx, run_ctrl, run_cand, check_last);
    }

    pub fn runCandidatePair(
        key: []const u8,
        dtype: []const u8,
        ctx: anytype,
        comptime run_ctrl: fn (@TypeOf(ctx)) anyerror!void,
        comptime run_cand: fn (@TypeOf(ctx)) anyerror!void,
        comptime check_last: fn (@TypeOf(ctx)) h.BitCmp,
    ) !void {
        return runPairArm(key, dtype, "candidate", true, ctx, run_ctrl, run_cand, check_last);
    }

    fn runPairArm(
        key: []const u8,
        dtype: []const u8,
        arm_label: []const u8,
        capture_cand_pipes: bool,
        ctx: anytype,
        comptime run_ctrl: fn (@TypeOf(ctx)) anyerror!void,
        comptime run_cand: fn (@TypeOf(ctx)) anyerror!void,
        comptime check_last: fn (@TypeOf(ctx)) h.BitCmp,
    ) !void {
        try h.recordRowKey(key);
        var pipes_buf: [mb.pipeinfo.max_pipes]mb.pipeinfo.Pipe = undefined;
        const pipes = try mb.pipeinfo.captureSubmit(ctx, run_ctrl, &pipes_buf);
        for (pipes, 0..) |p, pi| {
            std.debug.print(
                "PIPEINFO key={s} arm=control idx={d} max_threads={d} simd_width={d} tg_mem={d}\n",
                .{ key, pi, p.max_threads, p.simd_width, p.tg_mem },
            );
        }
        if (capture_cand_pipes) {
            var cand_pipes_buf: [mb.pipeinfo.max_pipes]mb.pipeinfo.Pipe = undefined;
            const cand_pipes = try mb.pipeinfo.captureSubmit(ctx, run_cand, &cand_pipes_buf);
            for (cand_pipes, 0..) |p, pi| {
                std.debug.print(
                    "PIPEINFO key={s} arm=candidate idx={d} max_threads={d} simd_width={d} tg_mem={d}\n",
                    .{ key, pi, p.max_threads, p.simd_width, p.tg_mem },
                );
            }
        }

        const Wrapper = struct {
            inner: @TypeOf(ctx),
            cmp: h.BitCmp = .{ .same = false },

            fn runA(w: *@This()) anyerror!void {
                try run_ctrl(w.inner);
            }
            fn runB(w: *@This()) anyerror!void {
                try run_cand(w.inner);
            }
            fn last(w: *@This()) void {
                w.cmp = check_last(w.inner);
            }
        };
        var wrap: Wrapper = .{ .inner = ctx };
        const t = try mb.timePairSubmit(.{ .reference, .candidate }, &wrap, Wrapper.runA, Wrapper.runB, Wrapper.last);

        mb.row(.{
            .shape = key,
            .arm = "control",
            .format = dtype,
            .status = .timed,
            .t = t[0],
            .control_ns = t[0].med,
            .bits = .same,
        });
        mb.row(.{
            .shape = key,
            .arm = arm_label,
            .format = dtype,
            .status = .timed,
            .t = t[1],
            .control_ns = t[0].med,
            .bits = if (wrap.cmp.same) .same else .differ,
        });
        try h.verifyBitExactOrFail("BENCH_PARITY_FAIL", key, wrap.cmp, true);
    }
};

const R = @import("rows.zig").Rows(BenchRunner);

test "qwen4_fus: PROVENANCE.tsv SHA-256 matches every copied reference blob" {
    try h.verifyProvenance(&ctl.REF_BLOBS, ctl.PROVENANCE_TSV);
}

test "qwen4_fus: EPI-01 attnGateMulRot" {
    try R.runEpi01(std.testing.allocator);
}

test "qwen4_fus: LIN-01 rotateH8X+gemvH8PreRotated" {
    try R.runLin01(std.testing.allocator);
}

test "qwen4_fus: LIN-01-rot rotateH8X" {
    try R.runLin01Part(std.testing.allocator, .rotate);
}

test "qwen4_fus: LIN-01-gemv gemvH8PreRotated" {
    try R.runLin01Part(std.testing.allocator, .gemv);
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
