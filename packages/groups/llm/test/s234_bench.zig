// SPDX-License-Identifier: Apache-2.0
//! Interleaved A B B A timing + PIPEINFO + 0-ULP bit-exact suite (`zig build qs-llm-bench`)
//! for `packages/groups/llm/` Slices 2, 3, and 4 via pinned MLX-free `microbench_core`.

const std = @import("std");
const mb = @import("microbench_core");
const cases = @import("s234_cases.zig");

const BenchRunner = struct {
    pub fn runPair(
        key: []const u8,
        dtype: []const u8,
        ctx: anytype,
        comptime run_ctrl: fn (@TypeOf(ctx)) anyerror!void,
        comptime run_cand: fn (@TypeOf(ctx)) anyerror!void,
        comptime check_last: fn (@TypeOf(ctx)) cases.BitCmp,
    ) !void {
        var ctrl_pipes_buf: [mb.pipeinfo.max_pipes]mb.pipeinfo.Pipe = undefined;
        const ctrl_pipes = try mb.pipeinfo.captureSubmit(ctx, run_ctrl, &ctrl_pipes_buf);
        for (ctrl_pipes, 0..) |p, pi| {
            std.debug.print(
                "PIPEINFO key={s} arm=control idx={d} max_threads={d} simd_width={d} tg_mem={d}\n",
                .{ key, pi, p.max_threads, p.simd_width, p.tg_mem },
            );
        }
        var cand_pipes_buf: [mb.pipeinfo.max_pipes]mb.pipeinfo.Pipe = undefined;
        const cand_pipes = try mb.pipeinfo.captureSubmit(ctx, run_cand, &cand_pipes_buf);
        for (cand_pipes, 0..) |p, pi| {
            std.debug.print(
                "PIPEINFO key={s} arm=candidate idx={d} max_threads={d} simd_width={d} tg_mem={d}\n",
                .{ key, pi, p.max_threads, p.simd_width, p.tg_mem },
            );
        }

        const Wrapper = struct {
            inner: @TypeOf(ctx),
            cmp: cases.BitCmp = .{ .same = false, .diff_count = 0 },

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
        const res = try mb.timePairSubmitWithNull(.{ .reference, .candidate }, &wrap, Wrapper.runA, Wrapper.runB, Wrapper.last);

        mb.row(.{
            .shape = key,
            .arm = "control",
            .format = dtype,
            .status = .timed,
            .t = res.t[0],
            .control_ns = res.t[0].med,
            .bits = .same,
        });
        mb.row(.{
            .shape = key,
            .arm = "candidate",
            .format = dtype,
            .status = .timed,
            .t = res.t[1],
            .control_ns = res.t[0].med,
            .bits = if (wrap.cmp.same) .same else .differ,
            .self_race = res.null_race,
        });
        try std.testing.expect(wrap.cmp.same);
    }
};

test "qs_llm_bench BLOCK1_RMS: Slice 2 rmsnorm_residual only (vec8 H=4096/2048 + scalar H=300 + selfrace)" {
    if (!mb.init()) return error.SkipZigTest;
    std.debug.print("qs_llm_bench slice2_rms: start ({s})\n", .{mb.method});
    try cases.runSlice2RmsOnly(BenchRunner, std.testing.allocator);
    try mb.done();
}

test "qs_llm_bench BLOCK1_S2: Slice 2 (rmsnorm_residual, fused_gate_up, moe_route_topk)" {
    if (!mb.init()) return error.SkipZigTest;
    std.debug.print("qs_llm_bench slice2: start ({s})\n", .{mb.method});
    try cases.runSlice2(BenchRunner, std.testing.allocator);
    try mb.done();
}

test "qs_llm_bench BLOCK2_S34: Slice 3 (rope_paged_kv, rope_positions)" {
    if (!mb.init()) return error.SkipZigTest;
    std.debug.print("qs_llm_bench slice3: start ({s})\n", .{mb.method});
    try cases.runSlice3(BenchRunner, std.testing.allocator);
    try mb.done();
}

test "qs_llm_bench BLOCK2_S34: Slice 4 (paged_gqa_attn, dense_gqa_attn)" {
    if (!mb.init()) return error.SkipZigTest;
    std.debug.print("qs_llm_bench slice4: start ({s})\n", .{mb.method});
    try cases.runSlice4(BenchRunner, std.testing.allocator);
    try mb.done();
}
