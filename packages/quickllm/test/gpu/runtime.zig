//! Command buffers and graphs (ReplayGraph, barriers, #481/#392 checks).

const std = @import("std");
const qs = @import("quicksilver");
const raw_enc = @import("raw_encoder_vtable");
const kernel_abi = @import("quickgroup_common_header").kernel_abi;
const quickllm = @import("quickllm");
const test_operands = @import("qs_test_support").test_operands;
const common = @import("qs_test_support").gpu_common;
const requireResidencySets = common.requireResidencySets;
const RawEncVt = raw_enc.Table(qs.Error, qs.backend.ReplayCmd, qs.backend.ReplayBind, qs.backend.ReplayPatchTensor);

test "gpu: Wave 19 baked ReplayGraph cached-IMP batch replay 0-ULP parity (scheduled/none/every_cmd + inline_bytes + patch_offset)" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    var case = try test_operands.Case.init(&ctx, std.testing.allocator, .{ .seed = 0x1900_0001 });
    defer case.deinit();

    // Two disjoint 128-element slices inside a single patch buffer to exercise non-zero patch_rel_offset.
    const n_elems: usize = 128;
    const slice_bytes: usize = n_elems * @sizeOf(u16);
    var in_vals: [n_elems * 2]u16 = undefined;
    for (0..n_elems * 2) |i| {
        in_vals[i] = qs.f32ToBf16(@as(f32, @floatFromInt(@as(i32, @intCast(i)) - 64)) * 0.125);
    }
    const in_op = try case.input("in", .bfloat16, &.{@intCast(n_elems * 2)}, .{ .layout = .packed_no_contract, .set = .{ .literal_u16 = &in_vals } });
    const ref_op = try case.output("ref", .bfloat16, &.{@intCast(n_elems * 2)}, .{ .layout = .packed_no_contract });
    const baked_op = try case.output("baked", .bfloat16, &.{@intCast(n_elems * 2)}, .{ .layout = .packed_no_contract });
    const mid_op = try case.scratch("mid", .bfloat16, &.{@intCast(n_elems)}, .{ .layout = .packed_no_contract });
    const in_t = in_op.tensor;
    const ref_t = ref_op.tensor;
    const baked_t = baked_op.tensor;
    const mid_t = mid_op.tensor;

    const Params = extern struct {
        pub const qs_kernel_abi: qs.op_contract.ParamsTag = .generated;
        count: u32,
        scale: f32,
        bias: f32,
    };
    const src = comptime "#include <metal_stdlib>\nusing namespace metal;\n" ++
        kernel_abi.mslStructNamed(Params, "ScaleParams") ++
        \\kernel void qs_test_scale_bias(
        \\    const device bfloat* x [[buffer(0)]],
        \\    device bfloat* y       [[buffer(1)]],
        \\    constant ScaleParams& p [[buffer(2)]],
        \\    uint tid [[thread_position_in_grid]]) {
        \\    if (tid >= p.count) return;
        \\    y[tid] = bfloat(float(x[tid]) * p.scale + p.bias);
        \\}
    ;
    const pso = try ctx.pipelines.getOrCompile(ctx.dev, src, "qs_test_scale_bias", .fast);
    const p0: Params = .{ .count = @intCast(n_elems), .scale = 1.5, .bias = 0.25 };
    const p1: Params = .{ .count = @intCast(n_elems), .scale = -0.75, .bias = 1.0 };

    // Record a 2-dispatch graph:
    //   cmd 0: patch[0] (+slice_bytes rel_offset) -> mid_t (with inline_bytes p0)
    //   cmd 1: mid_t -> patch[1] (+slice_bytes rel_offset) (with inline_bytes p1, barrier_before=true)
    var graph = qs.ReplayGraph.init(std.testing.allocator);
    defer graph.deinit();
    {
        const tt = qs.op_contract.mintTestTicket();
        var b0 = graph.beginCmd();
        try b0.bindPatchSlotOffset(0, 0, slice_bytes);
        try b0.bindTensor(1, mid_t);
        try b0.bindBytes(2, std.mem.asBytes(&p0));
        try b0.finish(tt, pso, .{ @intCast(n_elems), 1, 1 }, .{ 64, 1, 1 }, false, false);

        var b1 = graph.beginCmd();
        try b1.bindTensor(0, mid_t);
        try b1.bindPatchSlotOffset(1, 1, slice_bytes);
        try b1.bindBytes(2, std.mem.asBytes(&p1));
        try b1.finish(tt, pso, .{ @intCast(n_elems), 1, 1 }, .{ 64, 1, 1 }, false, true);
    }

    const modes = [_]qs.ReplayGraph.BarrierMode{ .scheduled, .every_cmd, .none };
    const ref_u16: [*]u16 = @ptrCast(@alignCast(ref_t.hostPtr().?));
    const got_u16: [*]u16 = @ptrCast(@alignCast(baked_t.hostPtr().?));
    for (modes) |mode| {
        // Poison both output halves before every mode so stale outputs can never mask a missing dispatch,
        // and untouched prefix [0..n_elems] proves patch_rel_offset == slice_bytes was respected.
        @memset(ref_u16[0 .. n_elems * 2], 0xA5A5);
        @memset(got_u16[0 .. n_elems * 2], 0x5A5A);

        // 1) Unbaked reference path
        graph.invalidateBaked();
        {
            var cb = try ctx.beginCommandBuffer(false);
            defer cb.release();
            if (in_t.owner) |own| try cb.addGraphHold(own);
            if (mid_t.owner) |own| try cb.addGraphHold(own);
            if (ref_t.owner) |own| try cb.addGraphHold(own);
            var enc = if (mode == .none) try cb.beginCompute() else try cb.beginComputeConcurrent();
            try graph.replayWithMode(&enc, &.{ in_t, ref_t }, mode);
            try std.testing.expectEqual(@as(u32, 2), enc.dispatch_count);
            enc.end();
            _ = try cb.commitAndWait();
        }
        // 2) Baked cached-IMP batch replay path
        try graph.bakeReplayBatch();
        try std.testing.expect(graph.isBaked());
        {
            var cb = try ctx.beginCommandBuffer(false);
            defer cb.release();
            if (in_t.owner) |own| try cb.addGraphHold(own);
            if (mid_t.owner) |own| try cb.addGraphHold(own);
            if (baked_t.owner) |own| try cb.addGraphHold(own);
            var enc = if (mode == .none) try cb.beginCompute() else try cb.beginComputeConcurrent();
            try graph.replayWithMode(&enc, &.{ in_t, baked_t }, mode);
            try std.testing.expectEqual(@as(u32, 2), enc.dispatch_count);
            enc.end();
            _ = try cb.commitAndWait();
        }

        // Prefix [0..n_elems] must remain untouched poison; suffix [n_elems..n_elems*2] must be 0-ULP identical and non-poison.
        for (0..n_elems) |i| {
            try std.testing.expectEqual(@as(u16, 0xA5A5), ref_u16[i]);
            try std.testing.expectEqual(@as(u16, 0x5A5A), got_u16[i]);
        }
        try std.testing.expect(got_u16[n_elems] != 0x5A5A);
        try std.testing.expectEqualSlices(u16, ref_u16[n_elems .. n_elems * 2], got_u16[n_elems .. n_elems * 2]);
    }

    var want_ref: [n_elems * 2]u16 = @splat(0xA5A5);
    var want_baked: [n_elems * 2]u16 = @splat(0x5A5A);
    for (0..n_elems) |i| {
        const xv = qs.bf16ToF32(in_vals[n_elems + i]);
        const mv = qs.bf16ToF32(qs.f32ToBf16(@mulAdd(f32, xv, p0.scale, p0.bias)));
        const yv = qs.f32ToBf16(@mulAdd(f32, mv, p1.scale, p1.bias));
        want_ref[n_elems + i] = yv;
        want_baked[n_elems + i] = yv;
    }
    try ref_op.expectEqual(u16, &want_ref);
    try baked_op.expectEqual(u16, &want_baked);
    try case.finish();
}

test "gpu: Area 4 Slice B (#392 K01-K05) Metal CommandBuffer illegal moves return typed errors" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();

    // K02: second commit returns CommandBufferCommitFailed instead of Metal assertion abort.
    {
        var cb = try ctx.beginCommandBuffer(false);
        defer cb.release();
        try cb.commitAsync();
        try std.testing.expectError(error.CommandBufferCommitFailed, cb.commitAsync());
        _ = try cb.wait();
    }

    // K03: second encoder while one is open returns EncoderBeginFailed instead of Metal abort.
    {
        var cb = try ctx.beginCommandBuffer(false);
        defer cb.release();
        var enc = try cb.beginCompute();
        defer enc.end();
        try std.testing.expectError(error.EncoderBeginFailed, cb.beginCompute());
        try std.testing.expectError(error.EncoderBeginFailed, cb.beginComputeConcurrent());
    }

    // K04: commit with an open encoder returns CommandBufferCommitFailed instead of Metal abort.
    {
        var cb = try ctx.beginCommandBuffer(false);
        defer cb.release();
        var enc = try cb.beginCompute();
        defer enc.end();
        try std.testing.expectError(error.CommandBufferCommitFailed, cb.commitAsync());
        try std.testing.expectError(error.CommandBufferCommitFailed, cb.commitAndWait());
    }

    // K05: dispatch with no pipeline set returns FunctionNotFound instead of Metal SIGSEGV.
    {
        const tt = qs.op_contract.mintTestTicket();
        var cb = try ctx.beginCommandBuffer(false);
        defer cb.release();
        var enc = try cb.beginCompute();
        defer enc.end();
        try std.testing.expectError(error.FunctionNotFound, enc.launchThreads(tt, .{ 1, 1, 1 }, .{ 1, 1, 1 }));
        try std.testing.expectError(error.FunctionNotFound, enc.launchThreadgroups(tt, .{ 1, 1, 1 }, .{ 1, 1, 1 }));
    }

    // K01 (placed last so a regression hang cannot block K02-K05): wait before commit returns
    // CommandBufferExecutionFailed instead of hanging forever.
    {
        var cb = try ctx.beginCommandBuffer(false);
        defer cb.release();
        try std.testing.expectError(error.CommandBufferExecutionFailed, cb.wait());
    }
}

test "gpu: T-P0-TGMEM (#481) sticky setThreadgroupMemoryLength resets across dispatches and encoders" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();

    // Kernel A uses dynamic threadgroup memory at index 0 (24 KiB).
    // Kernel B uses 20 KiB STATIC threadgroup memory and 0 dynamic threadgroup memory.
    // On PSO switch, Encoder resets stale dynamic slot 0 to 0 while preserving same-PSO loops.
    const msl =
        \\#include <metal_stdlib>
        \\using namespace metal;
        \\kernel void dyn_tg_k(
        \\    device uint* out [[buffer(0)]],
        \\    threadgroup uint* smem [[threadgroup(0)]],
        \\    uint tid [[thread_index_in_threadgroup]]) {
        \\    smem[tid] = tid + 10u;
        \\    threadgroup_barrier(mem_flags::mem_threadgroup);
        \\    if (tid == 0u) out[0] = smem[31];
        \\}
        \\kernel void static_tg_k(
        \\    device uint* out [[buffer(0)]],
        \\    uint tid [[thread_index_in_threadgroup]]) {
        \\    threadgroup uint big_static[5120]; // 20 KiB static SMEM
        \\    big_static[tid] = tid + 100u;
        \\    threadgroup_barrier(mem_flags::mem_threadgroup);
        \\    if (tid == 0u) out[1] = big_static[31];
        \\}
    ;

    const pso_dyn = try ctx.pipelines.getOrCompile(ctx.dev, msl, "dyn_tg_k", .precise);
    const pso_static = try ctx.pipelines.getOrCompile(ctx.dev, msl, "static_tg_k", .precise);
    var out_buf = try ctx.allocBuffer(256);
    defer out_buf.deinit();
    const out_u32 = out_buf.sliceAs(u32, 4).?;
    @memset(out_u32[0..4], 0);

    const tt = qs.op_contract.mintTestTicket();
    // 1. Same encoder: 24 KiB dynamic tgmem -> repeated same-PSO dispatch -> switch to 20 KiB static.
    {
        var cb = try ctx.beginCommandBuffer(false);
        defer cb.release();
        var enc = try cb.beginCompute();
        try enc.bindPipeline(tt, pso_dyn);
        try enc.setBufferHeld(out_buf.raw, out_buf.ownerHold().?, 0, 0);
        try enc.setThreadgroupMemory(24 * 1024, 0);
        try enc.launchThreadgroups(tt, .{ 1, 1, 1 }, .{ 32, 1, 1 });
        // Second dispatch on same PSO preserves slot 0 (no MTL_DEBUG_LAYER missing-binding abort).
        try enc.launchThreadgroups(tt, .{ 1, 1, 1 }, .{ 32, 1, 1 });

        try enc.bindPipeline(tt, pso_static);
        try enc.setBufferHeld(out_buf.raw, out_buf.ownerHold().?, 0, 0);
        try enc.launchThreadgroups(tt, .{ 1, 1, 1 }, .{ 32, 1, 1 });
        enc.end();
        _ = try cb.commitAndWait();
    }
    try std.testing.expectEqual(@as(u32, 41), out_u32[0]);
    try std.testing.expectEqual(@as(u32, 131), out_u32[1]);

    // 2. Two consecutive encoders on one CB with the SAME PSO and different tgmem.
    @memset(out_u32[0..4], 0);
    {
        var cb = try ctx.beginCommandBuffer(false);
        defer cb.release();
        {
            var enc1 = try cb.beginCompute();
            try enc1.bindPipeline(tt, pso_dyn);
            try enc1.setBufferHeld(out_buf.raw, out_buf.ownerHold().?, 0, 0);
            try enc1.setThreadgroupMemory(24 * 1024, 0);
            try enc1.launchThreadgroups(tt, .{ 1, 1, 1 }, .{ 32, 1, 1 });
            enc1.end();
        }
        {
            var enc2 = try cb.beginCompute();
            try enc2.bindPipeline(tt, pso_dyn); // must NOT be skipped across encoders!
            try enc2.setBufferHeld(out_buf.raw, out_buf.ownerHold().?, 0, 0);
            try enc2.setThreadgroupMemory(4 * 1024, 0);
            try enc2.launchThreadgroups(tt, .{ 1, 1, 1 }, .{ 32, 1, 1 });
            enc2.end();
        }
        _ = try cb.commitAndWait();
    }
    try std.testing.expectEqual(@as(u32, 41), out_u32[0]);

    // 3. ReplayGraph boundary: 24 KiB dynamic tgmem -> 20 KiB static tgmem inside ReplayGraph,
    //    followed by eager static_tg_k on the same encoder.
    @memset(out_u32[0..4], 0);
    {
        var graph = qs.ReplayGraph.init(std.testing.allocator);
        defer graph.deinit();
        const out_t = try qs.Tensor.initContiguous(out_buf.raw, 0, out_buf.ptr, &.{4}, .uint32);
        {
            var c0 = graph.beginCmd();
            try c0.bindTensor(0, out_t);
            c0.setSharedMem(24 * 1024, 0);
            try c0.finish(tt, pso_dyn, .{ 1, 1, 1 }, .{ 32, 1, 1 }, true, false);
        }
        {
            var c1 = graph.beginCmd();
            try c1.bindTensor(0, out_t);
            try c1.finish(tt, pso_static, .{ 1, 1, 1 }, .{ 32, 1, 1 }, true, true);
        }
        var cb = try ctx.beginCommandBuffer(false);
        defer cb.release();
        var enc = try cb.beginCompute();
        try enc.addHoldForBuf(out_buf.ownerHold().?, out_buf.raw);
        try graph.replay(&enc, &.{});
        try enc.bindPipeline(tt, pso_static);
        try enc.setBufferHeld(out_buf.raw, out_buf.ownerHold().?, 0, 0);
        try enc.launchThreadgroups(tt, .{ 1, 1, 1 }, .{ 32, 1, 1 });
        enc.end();
        _ = try cb.commitAndWait();
    }
    try std.testing.expectEqual(@as(u32, 41), out_u32[0]);
    try std.testing.expectEqual(@as(u32, 131), out_u32[1]);
}

test "gpu: T-P0-RSET-LOCK (#481 / #392 R01) residency refcount survives queue release and concurrent commits" {
    try requireResidencySets("T-P0-RSET-LOCK");

    var dev = try qs.Device.initBackend(.metal);
    defer dev.deinit();

    var q_primary = try dev.createStream();
    var q_primary_released = false;
    defer if (!q_primary_released) q_primary.deinit();

    // On devices supporting MTLResidencySet (macOS 15+ Metal 3), a missing residency set is a hard test failure, never a skip.
    const st_before_workers = qs.backend.metal.residencyStatsForTest(q_primary.raw) orelse return error.MissingResidencySet;
    try std.testing.expectEqual(@as(u32, 1), st_before_workers.refs);

    const hc_primary = try qs.HoldContext.createForQueue(q_primary.raw, q_primary.vt.residencyAdd, q_primary.vt.residencyRemove, q_primary.vt.residencyCommit, try dev.ledger());
    defer hc_primary.destroy();
    var b1 = try qs.Buffer.allocWithHoldContext(dev, 4096, hc_primary);
    defer b1.deinit();
    var b2 = try qs.Buffer.allocWithHoldContext(dev, 4096, hc_primary);
    defer b2.deinit();

    // Concurrent make/evict/commit on one queue's QsResidencyState.
    const WorkerCtx = struct {
        q: qs.Stream,
        buf: *qs.Buffer,
    };
    const worker_fn = struct {
        fn run(wctx: WorkerCtx) void {
            for (0..64) |_| {
                _ = wctx.buf.wire();
                wctx.q.commitResidency();
                _ = wctx.buf.evict();
                wctx.q.commitResidency();
            }
        }
    }.run;

    const t1 = try std.Thread.spawn(.{}, worker_fn, .{WorkerCtx{ .q = q_primary, .buf = &b1 }});
    const t2 = try std.Thread.spawn(.{}, worker_fn, .{WorkerCtx{ .q = q_primary, .buf = &b2 }});
    t1.join();
    t2.join();

    const st_init = qs.backend.metal.residencyStatsForTest(q_primary.raw) orelse return error.MissingResidencySet;
    try std.testing.expectEqual(@as(u32, 1), st_init.refs);

    // Commit-path dirty residency flush + Context-owned residency lifetime:
    // Mark `b2` resident WITHOUT calling `commitResidency` manually, verify `refs` stays 1
    // (no per-CB residency ref; residency lives with queues/Context and is never detached),
    // commit async (asserting `commits` bumps by +1 and `dirty` clears to false on CB commit),
    // then wait and verify output.
    const msl =
        \\#include <metal_stdlib>
        \\using namespace metal;
        \\kernel void rset_write_k(device uint* out [[buffer(0)]], uint tid [[thread_position_in_grid]]) {
        \\    if (tid == 0u) out[0] = 0xCAFEBABEu;
        \\}
    ;
    var pipes = qs.PipelineCache.init(std.testing.allocator);
    defer pipes.deinit();
    const pso = try pipes.getOrCompile(dev, msl, "rset_write_k", .precise);
    const out_u32 = b2.sliceAs(u32, 4).?;
    out_u32[0] = 0;

    try std.testing.expect(b2.wire());
    const st_dirty = qs.backend.metal.residencyStatsForTest(q_primary.raw).?;
    try std.testing.expect(st_dirty.dirty);
    const commits_before = st_dirty.commits;

    var cb = try qs.CommandBuffer.begin(q_primary, false);
    const st_cb = qs.backend.metal.residencyStatsForTest(q_primary.raw).?;
    try std.testing.expectEqual(@as(u32, 1), st_cb.refs);
    const tt = qs.op_contract.mintTestTicket();
    var enc = try cb.beginCompute();
    try enc.bindPipeline(tt, pso);
    try enc.setBufferHeld(b2.raw, b2.ownerHold().?, 0, 0);
    try enc.launchThreadgroups(tt, .{ 1, 1, 1 }, .{ 1, 1, 1 });
    enc.end();
    try cb.commitAsync();

    // Kills "CB commit skips dirty check": commitAsync synchronously flushed residency.
    const st_after_commit = qs.backend.metal.residencyStatsForTest(q_primary.raw).?;
    try std.testing.expectEqual(commits_before + 1, st_after_commit.commits);
    try std.testing.expect(!st_after_commit.dirty);

    // Wait for GPU completion, close the queue-bound HoldContext gate before releasing the queue
    // (S1/T01 teardown order so `defer b2.deinit()` releases its wired accounting without calling
    // into a freed queue), then release the queue (which never detaches the residency set).
    _ = try cb.wait();
    try std.testing.expectEqual(@as(u32, 0xCAFEBABE), out_u32[0]);
    hc_primary.closeOwner();
    q_primary_released = true;
    q_primary.deinit();

    // Context teardown waits on `HoldContext.inflight_handlers == 0` while `cb_a.release()` is
    // non-blocking: CB A waits on a shared event signaled after ~20 ms; releasing `cb_a` returns
    // immediately, and `ctx_two.deinit()` waits until CB A's completed handler finishes BEFORE
    // releasing the queue, residency set, and device!
    {
        const DelaySignaler = struct {
            extern "c" fn usleep(usec: c_uint) c_int;
            ev: qs.Event,
            flag: *std.atomic.Value(bool),
            fn run(self: @This()) void {
                _ = usleep(20_000);
                self.flag.store(true, .release);
                self.ev.signalCpu(1);
            }
        };

        var ctx_two = try qs.Context.initBackend(std.testing.allocator, .metal);
        var out_buf = try ctx_two.allocBuffer(4096);
        const out2_u32 = out_buf.sliceAs(u32, 4).?;
        out2_u32[0] = 0;
        try std.testing.expect(out_buf.wire());

        const pso_two = try ctx_two.pipelines.getOrCompile(ctx_two.dev, msl, "rset_write_k", .precise);
        var gate_ev = try ctx_two.dev.createSharedEvent();
        defer gate_ev.deinit();

        var cb_a = try ctx_two.beginCommandBuffer(false);
        try cb_a.waitSharedEvent(gate_ev, 1);
        var enc_a = try cb_a.beginCompute();
        try enc_a.bindPipeline(tt, pso_two);
        try enc_a.setBufferHeld(out_buf.raw, out_buf.ownerHold().?, 0, 0);
        try enc_a.launchThreadgroups(tt, .{ 1, 1, 1 }, .{ 1, 1, 1 });
        enc_a.end();
        try cb_a.commitAsync();

        var cb_b = try ctx_two.beginCommandBuffer(false);
        var enc_b = try cb_b.beginCompute();
        enc_b.end();
        try cb_b.commitAsync();

        const st_two = qs.backend.metal.residencyStatsForTest(ctx_two.queue.raw).?;
        try std.testing.expectEqual(@as(u32, 1), st_two.refs);
        try std.testing.expect(ctx_two.hold_ctx.inflightHandlers() >= 1);

        var signaled_flag: std.atomic.Value(bool) = .init(false);
        const sig_t = try std.Thread.spawn(.{}, DelaySignaler.run, .{DelaySignaler{
            .ev = gate_ev,
            .flag = &signaled_flag,
        }});
        defer sig_t.join();

        // Release both CB handles AND drop CPU ref on `out_buf` while CB A is still gated:
        // neither call blocks!
        cb_a.release();
        cb_b.release();
        // Keep a snapshot pointer? No — keep `out_buf` alive until after `ctx_two.deinit()` to verify output,
        // OR check `signaled_flag` right after `ctx_two.deinit()`!
        // `ctx_two.deinit()` MUST wait until CB A's completion handler finishes!
        ctx_two.deinit();
        try std.testing.expect(signaled_flag.load(.acquire));
        try std.testing.expectEqual(@as(u32, 0xCAFEBABE), out2_u32[0]);
        out_buf.deinit();
    }
}

test "gpu: T-P0-DEBUG-IMP (#481) primary stream uses lock-free encoder and cached IMP dispatch" {
    const msl =
        \\#include <metal_stdlib>
        \\using namespace metal;
        \\kernel void imp_gate_k(
        \\    device uint* out [[buffer(0)]],
        \\    constant uint& addend [[buffer(1)]],
        \\    uint tid [[thread_position_in_grid]]) {
        \\    if (tid == 0u) out[0] = 0x100u + addend;
        \\}
    ;

    var ctx = try qs.Context.initBackend(std.testing.allocator, .metal);
    defer ctx.deinit();

    const pso = try ctx.pipelines.getOrCompile(ctx.dev, msl, "imp_gate_k", .precise);
    var out_buf = try ctx.allocBuffer(64);
    defer out_buf.deinit();
    const out_u32 = out_buf.sliceAs(u32, 4).?;

    out_u32[0] = 0;
    const addend: u32 = 42;

    qs.backend.metal.resetEagerImpHitsForTest();

    const tt = qs.op_contract.mintTestTicket();
    var cb = try qs.CommandBuffer.begin(ctx.queue, false);
    defer cb.release();
    var enc = try cb.beginCompute();
    try enc.bindPipeline(tt, pso);
    try enc.bindPipeline(tt, pso); // consecutive identical PSO bind is deduplicated
    try enc.setBufferHeld(out_buf.raw, out_buf.ownerHold().?, 0, 0);
    try enc.setBytes(&addend, @sizeOf(u32), 1);
    enc.memoryBarrierBuffers();
    try enc.launchThreadgroups(tt, .{ 1, 1, 1 }, .{ 1, 1, 1 });
    enc.end();
    _ = try cb.commitAndWait();

    try std.testing.expectEqual(@as(u32, 0x100) + addend, out_u32[0]);

    // Metal C eager IMP cache proof (enabled on all test artifacts regardless of optimize mode).
    const hits = qs.backend.metal.eagerImpHitsForTest() orelse return error.SkipZigTest;
    // setPipeline (1, 2nd deduped) + setBuffer + setBytes + barrier + dispatch = 5 eager IMP hits.
    try std.testing.expectEqual(@as(u64, 5), hits);
}

test "gpu: Readback(f32) over landed Hold with CommandBuffer producer and late GPU drop (Rev 2.8 §3.3)" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    var case = try test_operands.Case.init(&ctx, std.testing.allocator, .{ .seed = 0x5d9a_5801 });
    defer case.deinit();
    const LS = test_operands.LayoutSpec;

    // Non-multiple-of-4 count (19 = 4*4 + 3) exercises the scalar tail in `qs_fill_f32_vec4`
    // (`min(4ul, cnt - base)` at qs_ops_copy.qk.hpp:331); `fill_tail`'s output guard catches tail overrun.
    const d = try case.dims(.{ .N = 19 });
    const N: usize = @intCast(d.N);
    const fill_tail = try case.output("fill_tail", .float32, &.{d.N}, .{
        .layout = LS.fromContract(@import("quickgroup_ops_host").ops.fill_f32_contract, .out, .vec4),
    });

    // 1. Healthy CommandBuffer producer: GPU fills Readback(f32) + guarded output, commitAsync, read() awaits + returns 0-ULP slice.
    var rb = try qs.Readback(f32, quickllm.llm.Step).init(&ctx, N);
    defer rb.deinit();
    const rb_t = try rb.tensor();

    var cb = try ctx.beginCommandBuffer(true);
    errdefer cb.release();
    var enc = try cb.beginCompute();
    try @import("quickgroup_ops_host").ops.fillAny(ctx.dev, &ctx.pipelines, &enc, rb_t, 3.25);
    try @import("quickgroup_ops_host").ops.fillAny(ctx.dev, &ctx.pipelines, &enc, fill_tail.tensor, 3.25);
    rb.attachProducer(.{ .command_buffer = &cb });
    enc.end();
    try cb.commitAsync();

    const vals = try rb.read();
    try std.testing.expectEqual(N, vals.len);
    const want: [19]f32 = @splat(3.25);
    try std.testing.expectEqualSlices(f32, &want, vals);
    try fill_tail.expectEqual(f32, &want);
    try case.finish();

    // 2. Dropping Readback while CB is in flight keeps GPU buffer alive until completion handler finishes.
    var rb2 = try qs.Readback(f32, quickllm.llm.Step).init(&ctx, N);
    const rb2_t = try rb2.tensor();
    var cb2 = try ctx.beginCommandBuffer(true);
    errdefer cb2.release();
    var enc2 = try cb2.beginCompute();
    try @import("quickgroup_ops_host").ops.fillAny(ctx.dev, &ctx.pipelines, &enc2, rb2_t, 7.5);
    enc2.end();
    try cb2.commitAsync();
    rb2.deinit(); // Drop CPU ref while cb2 is in flight!
    _ = try cb2.wait();
    ctx.waitForInflightHandlers();
}

test "gpu: #1022 WrapCache overlapping unequal spans (whole<->slice, reverse convergence, raw dual-handle refusal)" {
    if (comptime @import("builtin").os.tag != .macos) return error.SkipZigTest;
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();

    const TOTAL_BYTES: usize = 64 * 1024;
    const SLICE_OFF: usize = 16 * 1024;
    const SLICE_BYTES: usize = 16 * 1024;
    const N_WHOLE: usize = TOTAL_BYTES / @sizeOf(f32);
    const N_SLICE: usize = SLICE_BYTES / @sizeOf(f32);
    const SLICE_ELEM_OFF: usize = SLICE_OFF / @sizeOf(f32);

    const backing = try std.testing.allocator.alignedAlloc(u8, .fromByteUnits(16384), TOTAL_BYTES);
    defer std.testing.allocator.free(backing);
    defer ctx.wraps.invalidateRange(backing.ptr, TOTAL_BYTES);
    const backing_f32: [*]f32 = @ptrCast(@alignCast(backing.ptr));

    // (a) Wrap whole [0, 64 KiB) then inner slice [16 KiB, 32 KiB) through `WrapCache`.
    // Single-owner `WrapCache` reuses the enclosing `MTLBuffer` with `byte_offset == SLICE_OFF`,
    // avoiding Metal's GPU-VA-tagged L2 incoherency across two `newBufferWithBytesNoCopy` handles.
    const v_whole = try ctx.wraps.wrapExternal(ctx.dev, backing.ptr, TOTAL_BYTES);
    const v_slice = try ctx.wraps.wrapExternal(ctx.dev, backing.ptr + SLICE_OFF, SLICE_BYTES);
    try std.testing.expectEqual(v_whole.mtl_buf, v_slice.mtl_buf);
    try std.testing.expectEqual(SLICE_OFF, v_slice.byte_offset);

    var t_whole = try qs.Tensor.initContiguous(v_whole.mtl_buf, v_whole.byte_offset, backing.ptr, &.{@intCast(N_WHOLE)}, .float32);
    t_whole.owner = v_whole.owner;
    var t_slice = try qs.Tensor.initContiguous(v_slice.mtl_buf, v_slice.byte_offset, backing.ptr + SLICE_OFF, &.{@intCast(N_SLICE)}, .float32);
    t_slice.owner = v_slice.owner;

    const msl =
        \\#include <metal_stdlib>
        \\using namespace metal;
        \\kernel void qs_k1022_fill(
        \\    device float* dst [[buffer(0)]],
        \\    constant float& val [[buffer(1)]],
        \\    uint tid [[thread_position_in_grid]]) {
        \\    dst[tid] = val;
        \\}
        \\kernel void qs_k1022_copy(
        \\    const device float* src [[buffer(0)]],
        \\    device float* out [[buffer(1)]],
        \\    uint tid [[thread_position_in_grid]]) {
        \\    out[tid] = src[tid];
        \\}
    ;
    const pso_fill = try ctx.pipelines.getOrCompile(ctx.dev, msl, "qs_k1022_fill", .fast);
    const pso_copy = try ctx.pipelines.getOrCompile(ctx.dev, msl, "qs_k1022_copy", .fast);

    var cap_arena = try ctx.createArena(2 * 1024 * 1024);
    defer cap_arena.deinit();
    var exec_arena = try ctx.createArena(2 * 1024 * 1024);
    defer exec_arena.deinit();

    const ticket = qs.op_contract.mintTestTicket();

    // Case (a1): write WHOLE (42.5) -> read SLICE in one concurrent ReplayGraph.
    {
        @memset(backing_f32[0..N_WHOLE], -1.0);
        try cap_arena.reset();
        const out_t = try cap_arena.allocTensor(&.{@intCast(N_SLICE)}, .float32);
        var allocs = [_]qs.ext.replay.ArenaAlloc{
            .{ .old_off = out_t.byteOffset(), .size = qs.types.alignUp(@max(out_t.nbytes(), 16), qs.arena.ARENA_ALIGN) },
        };
        var out_specs = [_]qs.Tensor{out_t};

        var graph = qs.ReplayGraph.init(std.testing.allocator);
        defer graph.deinit();
        var enc: qs.Encoder = .{ .vt = ctx.dev.vt, .raw = null };
        try enc.attachRecorder(&graph);

        const fill_val: f32 = 42.5;
        try enc.bindPipeline(qs.op_contract.mintTestTicket(), pso_fill);
        try enc.setTensor(t_whole, 0);
        try enc.setValue(f32, &fill_val, 1);
        try enc.launchThreads(ticket, .{ @intCast(N_WHOLE), 1, 1 }, .{ 256, 1, 1 });

        try enc.bindPipeline(qs.op_contract.mintTestTicket(), pso_copy);
        try enc.setTensorReadOnly(t_slice, 0);
        try enc.setTensor(out_t, 1);
        try enc.launchThreads(ticket, .{ @intCast(N_SLICE), 1, 1 }, .{ 256, 1, 1 });

        var sched = try graph.scheduleConcurrentGraph(&allocs, cap_arena.buf.raw, 0, true);
        defer sched.deinit(std.testing.allocator);
        try std.testing.expectEqual(@as(u32, 2), sched.n_waves);
        try std.testing.expect(graph.cmdSummary(1).?.barrier_before);

        _ = try graph.compactGraphArena(&out_specs, &allocs, sched.cmd_waves, cap_arena.buf.raw, &exec_arena);

        var cb = try ctx.beginCommandBuffer(true);
        errdefer cb.release();
        var live_enc = try cb.beginComputeConcurrent();
        try live_enc.addHoldForBuf(v_whole.owner.?, v_whole.mtl_buf);
        try live_enc.addHoldForBuf(exec_arena.buf.ownerHold().?, exec_arena.buf.raw);
        try graph.replay(&live_enc, &.{});
        live_enc.end();
        _ = try cb.commitAndWait();

        const got: [*]const f32 = @ptrCast(@alignCast(out_specs[0].hostPtr().?));
        for (0..N_SLICE) |i| try std.testing.expectEqual(fill_val, got[i]);
    }

    // Case (a2) (reverse + WAW): write WHOLE (11.0) -> write SLICE (99.25) -> read WHOLE in one concurrent ReplayGraph.
    {
        @memset(backing_f32[0..N_WHOLE], -1.0);
        try cap_arena.reset();
        const out_t = try cap_arena.allocTensor(&.{@intCast(N_WHOLE)}, .float32);
        var allocs = [_]qs.ext.replay.ArenaAlloc{
            .{ .old_off = out_t.byteOffset(), .size = qs.types.alignUp(@max(out_t.nbytes(), 16), qs.arena.ARENA_ALIGN) },
        };
        var out_specs = [_]qs.Tensor{out_t};

        var graph = qs.ReplayGraph.init(std.testing.allocator);
        defer graph.deinit();
        var enc: qs.Encoder = .{ .vt = ctx.dev.vt, .raw = null };
        try enc.attachRecorder(&graph);

        const v1: f32 = 11.0;
        const v2: f32 = 99.25;
        try enc.bindPipeline(qs.op_contract.mintTestTicket(), pso_fill);
        try enc.setTensor(t_whole, 0);
        try enc.setValue(f32, &v1, 1);
        try enc.launchThreads(ticket, .{ @intCast(N_WHOLE), 1, 1 }, .{ 256, 1, 1 });

        try enc.bindPipeline(qs.op_contract.mintTestTicket(), pso_fill);
        try enc.setTensor(t_slice, 0);
        try enc.setValue(f32, &v2, 1);
        try enc.launchThreads(ticket, .{ @intCast(N_SLICE), 1, 1 }, .{ 256, 1, 1 });

        try enc.bindPipeline(qs.op_contract.mintTestTicket(), pso_copy);
        try enc.setTensorReadOnly(t_whole, 0);
        try enc.setTensor(out_t, 1);
        try enc.launchThreads(ticket, .{ @intCast(N_WHOLE), 1, 1 }, .{ 256, 1, 1 });

        var sched = try graph.scheduleConcurrentGraph(&allocs, cap_arena.buf.raw, 0, true);
        defer sched.deinit(std.testing.allocator);
        try std.testing.expectEqual(@as(u32, 3), sched.n_waves);
        try std.testing.expect(graph.cmdSummary(1).?.barrier_before);
        try std.testing.expect(graph.cmdSummary(2).?.barrier_before);

        _ = try graph.compactGraphArena(&out_specs, &allocs, sched.cmd_waves, cap_arena.buf.raw, &exec_arena);

        var cb = try ctx.beginCommandBuffer(true);
        errdefer cb.release();
        var live_enc = try cb.beginComputeConcurrent();
        try live_enc.addHoldForBuf(v_whole.owner.?, v_whole.mtl_buf);
        try live_enc.addHoldForBuf(exec_arena.buf.ownerHold().?, exec_arena.buf.raw);
        try graph.replay(&live_enc, &.{});
        live_enc.end();
        _ = try cb.commitAndWait();

        const got: [*]const f32 = @ptrCast(@alignCast(out_specs[0].hostPtr().?));
        for (0..N_WHOLE) |i| {
            const want: f32 = if (i >= SLICE_ELEM_OFF and i < SLICE_ELEM_OFF + N_SLICE) v2 else v1;
            try std.testing.expectEqual(want, got[i]);
        }
    }

    // (b) Reverse wrap order: slice wrapped BEFORE whole through `WrapCache` converges to one
    // handle, and executing write-slice -> read-whole on the converged pair produces exact bits.
    {
        const backing_b = try std.testing.allocator.alignedAlloc(u8, .fromByteUnits(16384), TOTAL_BYTES);
        defer std.testing.allocator.free(backing_b);
        defer ctx.wraps.invalidateRange(backing_b.ptr, TOTAL_BYTES);
        const b_f32: [*]f32 = @ptrCast(@alignCast(backing_b.ptr));
        @memset(b_f32[0..N_WHOLE], -2.0);

        const vb_slice_old = try ctx.wraps.wrapExternal(ctx.dev, backing_b.ptr + SLICE_OFF, SLICE_BYTES);
        const vb_whole = try ctx.wraps.wrapExternal(ctx.dev, backing_b.ptr, TOTAL_BYTES);
        try std.testing.expect(vb_whole.mtl_buf != vb_slice_old.mtl_buf);

        const vb_slice = try ctx.wraps.wrapExternal(ctx.dev, backing_b.ptr + SLICE_OFF, SLICE_BYTES);
        try std.testing.expectEqual(vb_whole.mtl_buf, vb_slice.mtl_buf);
        try std.testing.expectEqual(SLICE_OFF, vb_slice.byte_offset);
        const hit_b = ctx.wraps.lookupExternal(backing_b.ptr + SLICE_OFF, SLICE_BYTES) orelse return error.TestUnexpectedResult;
        try std.testing.expectEqual(vb_whole.mtl_buf, hit_b.mtl_buf);
        try std.testing.expectEqual(SLICE_OFF, hit_b.byte_offset);

        var tb_whole = try qs.Tensor.initContiguous(vb_whole.mtl_buf, vb_whole.byte_offset, backing_b.ptr, &.{@intCast(N_WHOLE)}, .float32);
        tb_whole.owner = vb_whole.owner;
        var tb_slice = try qs.Tensor.initContiguous(vb_slice.mtl_buf, vb_slice.byte_offset, backing_b.ptr + SLICE_OFF, &.{@intCast(N_SLICE)}, .float32);
        tb_slice.owner = vb_slice.owner;

        try cap_arena.reset();
        const out_t = try cap_arena.allocTensor(&.{@intCast(N_WHOLE)}, .float32);
        var allocs = [_]qs.ext.replay.ArenaAlloc{
            .{ .old_off = out_t.byteOffset(), .size = qs.types.alignUp(@max(out_t.nbytes(), 16), qs.arena.ARENA_ALIGN) },
        };
        var out_specs = [_]qs.Tensor{out_t};

        var graph = qs.ReplayGraph.init(std.testing.allocator);
        defer graph.deinit();
        var enc: qs.Encoder = .{ .vt = ctx.dev.vt, .raw = null };
        try enc.attachRecorder(&graph);

        const slice_val: f32 = 73.75;
        try enc.bindPipeline(qs.op_contract.mintTestTicket(), pso_fill);
        try enc.setTensor(tb_slice, 0);
        try enc.setValue(f32, &slice_val, 1);
        try enc.launchThreads(ticket, .{ @intCast(N_SLICE), 1, 1 }, .{ 256, 1, 1 });

        try enc.bindPipeline(qs.op_contract.mintTestTicket(), pso_copy);
        try enc.setTensorReadOnly(tb_whole, 0);
        try enc.setTensor(out_t, 1);
        try enc.launchThreads(ticket, .{ @intCast(N_WHOLE), 1, 1 }, .{ 256, 1, 1 });

        var sched = try graph.scheduleConcurrentGraph(&allocs, cap_arena.buf.raw, 0, true);
        defer sched.deinit(std.testing.allocator);
        try std.testing.expectEqual(@as(u32, 2), sched.n_waves);
        try std.testing.expect(graph.cmdSummary(1).?.barrier_before);

        _ = try graph.compactGraphArena(&out_specs, &allocs, sched.cmd_waves, cap_arena.buf.raw, &exec_arena);

        var cb = try ctx.beginCommandBuffer(true);
        errdefer cb.release();
        var live_enc = try cb.beginComputeConcurrent();
        try live_enc.addHoldForBuf(vb_whole.owner.?, vb_whole.mtl_buf);
        try live_enc.addHoldForBuf(exec_arena.buf.ownerHold().?, exec_arena.buf.raw);
        try graph.replay(&live_enc, &.{});
        live_enc.end();
        _ = try cb.commitAndWait();

        const got: [*]const f32 = @ptrCast(@alignCast(out_specs[0].hostPtr().?));
        for (0..N_WHOLE) |i| {
            const want: f32 = if (i >= SLICE_ELEM_OFF and i < SLICE_ELEM_OFF + N_SLICE) slice_val else -2.0;
            try std.testing.expectEqual(want, got[i]);
        }
    }

    // (c) Two raw handles bypassing `WrapCache` (`Buffer.wrapExternalNoCopy`) MUST be refused
    // by `ReplayGraph` with `Error.UnsupportedOperation` (naming both bindings) rather than
    // silently reading stale data across incoherent Apple Silicon GPU-VA L2 lines.
    {
        const raw_whole = try qs.Buffer.wrapExternalNoCopy(ctx.dev, backing.ptr, TOTAL_BYTES);
        defer qs.Buffer.releaseRaw(ctx.dev.vt, raw_whole.mtl_buf);
        const raw_slice = try qs.Buffer.wrapExternalNoCopy(ctx.dev, backing.ptr + SLICE_OFF, SLICE_BYTES);
        defer qs.Buffer.releaseRaw(ctx.dev.vt, raw_slice.mtl_buf);
        try std.testing.expect(raw_whole.mtl_buf != raw_slice.mtl_buf);

        const tr_whole = try qs.Tensor.initContiguous(raw_whole.mtl_buf, raw_whole.byte_offset, backing.ptr, &.{@intCast(N_WHOLE)}, .float32);
        const tr_slice = try qs.Tensor.initContiguous(raw_slice.mtl_buf, raw_slice.byte_offset, backing.ptr + SLICE_OFF, &.{@intCast(N_SLICE)}, .float32);

        try cap_arena.reset();
        const out_t = try cap_arena.allocTensor(&.{@intCast(N_SLICE)}, .float32);
        var allocs = [_]qs.ext.replay.ArenaAlloc{
            .{ .old_off = out_t.byteOffset(), .size = qs.types.alignUp(@max(out_t.nbytes(), 16), qs.arena.ARENA_ALIGN) },
        };

        var graph = qs.ReplayGraph.init(std.testing.allocator);
        defer graph.deinit();
        var enc: qs.Encoder = .{ .vt = ctx.dev.vt, .raw = null };
        try enc.attachRecorder(&graph);

        const fill_val: f32 = 42.5;
        try enc.bindPipeline(qs.op_contract.mintTestTicket(), pso_fill);
        try enc.setTensor(tr_whole, 0);
        try enc.setValue(f32, &fill_val, 1);
        try enc.launchThreads(ticket, .{ @intCast(N_WHOLE), 1, 1 }, .{ 256, 1, 1 });

        try enc.bindPipeline(qs.op_contract.mintTestTicket(), pso_copy);
        try enc.setTensorReadOnly(tr_slice, 0);
        try enc.setTensor(out_t, 1);
        try enc.launchThreads(ticket, .{ @intCast(N_SLICE), 1, 1 }, .{ 256, 1, 1 });

        try std.testing.expectError(qs.Error.UnsupportedOperation, graph.scheduleConcurrentGraph(&allocs, cap_arena.buf.raw, 0, true));
        const conflict = graph.last_alias_conflict orelse return error.TestUnexpectedResult;
        try std.testing.expectEqual(@as(u32, 0), conflict.a.cmd_index);
        try std.testing.expectEqual(@as(u8, 0), conflict.a.slot);
        try std.testing.expectEqual(@as(?*anyopaque, raw_whole.mtl_buf), conflict.a.mtl_buf);
        try std.testing.expectEqual(@as(u32, 1), conflict.b.cmd_index);
        try std.testing.expectEqual(@as(u8, 0), conflict.b.slot);
        try std.testing.expectEqual(@as(?*anyopaque, raw_slice.mtl_buf), conflict.b.mtl_buf);

        try std.testing.expectError(qs.Error.UnsupportedOperation, graph.scheduleConcurrentGraph(&allocs, cap_arena.buf.raw, 0, false));
    }
}

test "gpu: #875 MPP tensor<device const half> compile probe" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    // Positive control on NAX hardware: non-const `tensor<device half, ...>` compiles, proving
    // MPP headers and `matmul2d` syntax are valid so the `const` probe below fails specifically
    // on `const`-qualified element types. On non-NAX runners (e.g. paravirtual Metal 4.1), the
    // `const` probe still runs and fails closed with `PipelineCompileFailed` (no SkipZigTest).
    if (ctx.dev.info.supportsNax()) {
        const msl_ok =
            \\#include <metal_stdlib>
            \\#include <metal_tensor>
            \\#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
            \\using namespace metal;
            \\using namespace mpp::tensor_ops;
            \\kernel void qs_probe_875_mpp_nonconst(
            \\    device half* A [[buffer(0)]],
            \\    device half* B [[buffer(1)]],
            \\    device float* C [[buffer(2)]]) {
            \\    auto tA = tensor<device half, dextents<int, 2>, tensor_inline>(A, dextents<int, 2>(32, 32));
            \\    auto tB = tensor<device half, dextents<int, 2>, tensor_inline>(B, dextents<int, 2>(32, 32));
            \\    auto tC = tensor<device float, dextents<int, 2>, tensor_inline>(C, dextents<int, 2>(32, 32));
            \\    constexpr auto desc = matmul2d_descriptor(32, 32, 32, false, false, false, matmul2d_descriptor::mode::multiply);
            \\    matmul2d<desc, execution_simdgroups<4>> op;
            \\    auto c = op.get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();
            \\    op.run(tA, tB, c);
            \\    c.store(tC);
            \\}
        ;
        _ = try ctx.pipelines.getOrCompile(ctx.dev, msl_ok, "qs_probe_875_mpp_nonconst", .fast);
    }
    const msl =
        \\#include <metal_stdlib>
        \\#include <metal_tensor>
        \\#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
        \\using namespace metal;
        \\using namespace mpp::tensor_ops;
        \\kernel void qs_probe_875_mpp_const(
        \\    const device half* A [[buffer(0)]],
        \\    const device half* B [[buffer(1)]],
        \\    device float* C [[buffer(2)]]) {
        \\    auto tA = tensor<device const half, dextents<int, 2>, tensor_inline>(A, dextents<int, 2>(32, 32));
        \\    auto tB = tensor<device const half, dextents<int, 2>, tensor_inline>(B, dextents<int, 2>(32, 32));
        \\    auto tC = tensor<device float, dextents<int, 2>, tensor_inline>(C, dextents<int, 2>(32, 32));
        \\    constexpr auto desc = matmul2d_descriptor(32, 32, 32, false, false, false, matmul2d_descriptor::mode::multiply);
        \\    matmul2d<desc, execution_simdgroups<4>> op;
        \\    auto c = op.get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();
        \\    op.run(tA, tB, c);
        \\    c.store(tC);
        \\}
    ;
    // Metal 4.0 MPP rejects `const`-qualified element types in `matmul2d` (`static_assert` in
    // `MPPTensorOpsMatMul2dImpl.h`), so read-only `tensor_inline` views rely on
    // `-Dverify-readonly-inputs=true` rather than MSL `const`. If a future SDK accepts `const`
    // here, this probe turns red so the cast workarounds can be retired.
    try std.testing.expectError(
        qs.Error.PipelineCompileFailed,
        ctx.pipelines.getOrCompile(ctx.dev, msl, "qs_probe_875_mpp_const", .fast),
    );
}

test "gpu: #1155 encReplayBatch mutant-killing non-zero patch+rel offset readback and SIZE_MAX overflow parity" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();

    const msl =
        \\#include <metal_stdlib>
        \\using namespace metal;
        \\kernel void qs_1155_copy4_u32(
        \\    device const uint* src [[buffer(0)]],
        \\    device uint* dst [[buffer(1)]],
        \\    uint gid [[thread_position_in_grid]]) {
        \\    if (gid < 4u) dst[gid] = src[gid];
        \\}
    ;
    const pso_orig = try ctx.pipelines.getOrCompile(ctx.dev, msl, "qs_1155_copy4_u32", .fast);
    const orig_replay_batch = RawEncVt.unwrap(ctx.dev.vt._raw_enc_vt).encReplayBatch orelse return;

    const Wrap = struct {
        var orig_fn: @TypeOf(orig_replay_batch) = undefined;
        var batch_calls: usize = 0;
        var vt: qs.backend.VTable = undefined;
        var enc_vt: RawEncVt = undefined;

        fn encReplayBatch(
            enc: *anyopaque,
            cmds: [*]const qs.backend.ReplayCmd,
            n_cmds: u32,
            binds: [*]const qs.backend.ReplayBind,
            n_binds: u32,
            bytes_pool: ?[*]const u8,
            bytes_pool_len: usize,
            patches: ?[*]const qs.backend.ReplayPatchTensor,
            n_patches: u32,
            barrier_mode: u8,
        ) qs.Error!void {
            batch_calls += 1;
            return orig_fn(enc, cmds, n_cmds, binds, n_binds, bytes_pool, bytes_pool_len, patches, n_patches, barrier_mode);
        }
    };
    Wrap.orig_fn = orig_replay_batch;
    Wrap.batch_calls = 0;
    Wrap.vt = ctx.dev.vt.*;
    Wrap.enc_vt = RawEncVt.unwrap(ctx.dev.vt._raw_enc_vt).*;
    Wrap.enc_vt.encReplayBatch = Wrap.encReplayBatch;
    Wrap.vt._raw_enc_vt = Wrap.enc_vt.erase();

    var pso = pso_orig;
    pso.vt = &Wrap.vt;

    var in_buf = try ctx.allocBuffer(64); // 16 x u32
    defer in_buf.deinit();
    var out_buf = try ctx.allocBuffer(16); // 4 x u32
    defer out_buf.deinit();

    const in_words = in_buf.sliceAs(u32, 16).?;
    for (0..4) |i| {
        in_words[i] = 0x1111_0000 + @as(u32, @intCast(i)); // off 0
        in_words[4 + i] = 0x2222_0000 + @as(u32, @intCast(i)); // off 16 (rel only)
        in_words[8 + i] = 0x3333_0000 + @as(u32, @intCast(i)); // off 32 (patch only)
        in_words[12 + i] = 0x4444_0000 + @as(u32, @intCast(i)); // off 48 (patch 32 + rel 16)
    }
    const out_words = out_buf.sliceAs(u32, 4).?;
    @memset(out_words, 0);

    // Record graph with non-zero b.offset_or_len == 16 on patch slot 0.
    var graph = qs.ReplayGraph.init(std.testing.allocator);
    defer graph.deinit();
    var rec_enc: qs.Encoder = .{ .vt = &Wrap.vt, .raw = null };
    try rec_enc.attachRecorder(&graph);
    const ticket = qs.op_contract.mintTestTicket();
    const cap_in = try (try (try in_buf.asTensor(&.{4}, .uint32)).withPatch(0)).advanceBytes(16);
    const out_t = try out_buf.asTensor(&.{4}, .uint32);
    try rec_enc.bindPipeline(qs.op_contract.mintTestTicket(), pso);
    try rec_enc.setTensorReadOnly(cap_in, 0);
    try rec_enc.setTensor(out_t, 1);
    try rec_enc.launchThreads(ticket, .{ 4, 1, 1 }, .{ 4, 1, 1 });
    try graph.bakeReplayBatch();
    try std.testing.expect(graph.isBaked());
    try std.testing.expectEqual(@as(usize, 16), graph.bindingAt(0).?.offset_or_len);

    // 1. Live replay with non-zero pt.byteOffset() == 32 -> combined offset 48 -> must read 0x4444_0000..3.
    const live_pt = try (try in_buf.asTensor(&.{16}, .uint32)).advanceBytes(32);
    {
        var cb = try ctx.beginCommandBuffer(false);
        defer cb.release();
        var enc = try cb.beginCompute();
        const saved_vt = enc.vt;
        enc.vt = &Wrap.vt;
        defer enc.vt = saved_vt;
        try enc.addHoldForBuf(out_buf.ownerHold().?, out_buf.raw);
        try graph.replayWithMode(&enc, &.{live_pt}, .scheduled);
        enc.vt = saved_vt;
        enc.end();
        _ = try cb.commitAndWait();
    }
    if (comptime !qs.verify_readonly.VERIFY_READONLY_INPUTS) {
        try std.testing.expectEqual(@as(usize, 1), Wrap.batch_calls);
    }
    try std.testing.expectEqualSlices(u32, &.{ 0x4444_0000, 0x4444_0001, 0x4444_0002, 0x4444_0003 }, out_words);

    // 2. SIZE_MAX overflow (`pt.byteOffset() + b.offset_or_len` wraps size_t) -> Error.InvalidShape (`QS_METAL_RC_BAD_SHAPE`).
    const overflow_pt = try live_pt.rebindBuffer(in_buf.raw, null, std.math.maxInt(usize) - 8, in_buf.ownerHold());
    {
        var cb = try ctx.beginCommandBuffer(false);
        defer cb.release();
        var enc = try cb.beginCompute();
        const saved_vt = enc.vt;
        enc.vt = &Wrap.vt;
        defer enc.vt = saved_vt;
        try std.testing.expectError(qs.Error.InvalidShape, graph.replayWithMode(&enc, &.{overflow_pt}, .scheduled));
        enc.vt = saved_vt;
        enc.end();
    }
}

test "gpu: #1244 a wait polls for its bound, then blocks" {
    const Gate = struct {
        const SignalWhen = enum { blocked, spin_poll };
        fn signalWhenObserved(ev: qs.Event, when: SignalWhen) void {
            // Bounded wait (hang guard only, never a timing assertion): release the shared event
            // once `qs_cmdbuf_wait` has deterministically entered the target wait path.
            const step_ts: std.c.timespec = .{ .sec = 0, .nsec = std.time.ns_per_ms };
            var i: usize = 0;
            while (i < 2000) : (i += 1) {
                if (qs.backend.metal.waitStatsForTest()) |st| {
                    const ready = switch (when) {
                        .blocked => st.blocked > 0,
                        .spin_poll => st.spin_polls > 0,
                    };
                    if (ready) break;
                }
                _ = std.c.nanosleep(&step_ts, null);
            }
            ev.signalCpu(1);
        }
        fn runWait(ctx: *qs.Context, spin_ns: u64, when: SignalWhen) !qs.backend.metal.WaitStats {
            qs.backend.metal.resetWaitStatsForTest();
            var ev = try ctx.dev.createSharedEvent();
            defer ev.deinit();
            var cb = try ctx.beginCommandBuffer(false);
            cb.wait_spin_ns = spin_ns;
            try cb.waitSharedEvent(ev, 1);
            try cb.commitAsync();
            const opener = try std.Thread.spawn(.{}, signalWhenObserved, .{ ev, when });
            defer opener.join();
            _ = try cb.wait();
            return qs.backend.metal.waitStatsForTest() orelse error.SkipZigTest;
        }
    };
    var ctx = try qs.Context.initBackend(std.testing.allocator, .metal);
    defer ctx.deinit();
    if (qs.backend.metal.waitStatsForTest() == null) return error.SkipZigTest;

    // 1. spin_ns == 0: skips the polling loop completely and blocks in waitUntilCompleted.
    const no_spin = try Gate.runWait(&ctx, 0, .blocked);
    try std.testing.expectEqual(@as(u64, 0), no_spin.spin_polls);
    try std.testing.expectEqual(@as(u64, 0), no_spin.spin_bounded_exits);
    try std.testing.expectEqual(@as(u64, 1), no_spin.blocked);

    // 2. Bounded spin exceeded while GPU is held back: polls > 0 times, exits the spin loop
    //    because the bound expired, and then falls through to waitUntilCompleted.
    const bounded = try Gate.runWait(&ctx, 50 * std.time.ns_per_ms, .blocked);
    try std.testing.expect(bounded.spin_polls > 0);
    try std.testing.expectEqual(@as(u64, 1), bounded.spin_bounded_exits);
    try std.testing.expectEqual(@as(u64, 1), bounded.blocked);

    // 3. Fast completion inside the spin bound: polls > 0 times and finishes without blocking.
    const fast = try Gate.runWait(&ctx, 2 * std.time.ns_per_s, .spin_poll);
    try std.testing.expect(fast.spin_polls > 0);
    try std.testing.expectEqual(@as(u64, 0), fast.spin_bounded_exits);
    try std.testing.expectEqual(@as(u64, 0), fast.blocked);
}

test "gpu: qs_encoder_replay_batch applies every patch rule of the backend header" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    const msl =
        \\#include <metal_stdlib>
        \\using namespace metal;
        \\kernel void qs_patch_probe(constant uint& value [[buffer(0)]], device uint* out [[buffer(1)]])
        \\{
        \\    out[0] = value;
        \\}
    ;
    const pso = try ctx.pipelines.getOrCompile(ctx.dev, msl, "qs_patch_probe", .precise);
    const table = qs.backend.replay_patch_cases;
    var case_op = try test_operands.Case.init(&ctx, std.testing.allocator, .{ .seed = 0x2315_0001 });
    defer case_op.deinit();
    _ = try case_op.dimsAllow(.{ .ONE = 1 }, .{ .one = &.{.ONE} });
    var words: [64]u32 = undefined;
    @memcpy(std.mem.asBytes(&words), table.source[0..@sizeOf(@TypeOf(words))]);
    const patch_op = try case_op.input("patch", .uint32, &.{words.len}, .{ .layout = .packed_no_contract, .set = .{ .literal_u32 = &words } });
    const out_op = try case_op.output("out", .uint32, &.{1}, .{ .layout = .packed_no_contract });
    const patch_buf = patch_op.tensor.mtlBuf().?;
    const patch_base = patch_op.tensor.byteOffset();
    const out: *u32 = @ptrCast(@alignCast(out_op.tensor.hostPtr().?));
    const replay_batch = RawEncVt.unwrap(ctx.dev.vt._raw_enc_vt).encReplayBatch.?;
    const cmds = [_]qs.backend.ReplayCmd{.{
        .pso = pso.raw,
        .binding_start = 0,
        .binding_count = 2,
        .barrier_before = 0,
        .use_threadgroups = 1,
        .grid = .{ 1, 1, 1 },
        .tg = .{ 1, 1, 1 },
        .tgmem_len = 0,
        .tgmem_idx = 0,
    }};
    for (table.cases) |case| {
        errdefer std.debug.print("case: {s}\n", .{case.name});
        const binds = [_]qs.backend.ReplayBind{
            .{ .mtl_buf = null, .offset_or_len = case.offset, .bytes_pool_off = case.len, .patch_id = case.patch_id, .slot = 0, .kind = 2 },
            .{ .mtl_buf = out_op.tensor.mtlBuf(), .offset_or_len = out_op.tensor.byteOffset(), .bytes_pool_off = 0, .patch_id = 0, .slot = 1, .kind = 0 },
        };
        var patches = [_]qs.backend.ReplayPatchTensor{case.patch(patch_buf)};
        if (case.want != null and case.buffer_offset != null) patches[0].byte_offset += patch_base;
        out.* = 0;
        var cb = try ctx.beginCommandBuffer(false);
        defer cb.release();
        var enc = try cb.beginCompute();
        const got = replay_batch(enc.raw.?, &cmds, 1, &binds, 2, null, 0, &patches, 1, 0);
        enc.end();
        const want = case.want orelse {
            try std.testing.expectError(qs.Error.InvalidShape, got);
            continue;
        };
        try got;
        _ = try cb.commitAndWait();
        try out_op.expectEqual(u32, &.{std.mem.readInt(u32, table.source[want..][0..4], .little)});
    }
    try case_op.finish();
}

test "gpu: #484 qs_encoder_replay_batch inline-scalar patching and divisible dispatchThreads promotion" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();

    const msl =
        \\#include <metal_stdlib>
        \\using namespace metal;
        \\kernel void qs_484_scale_add(
        \\    device const float* x [[buffer(0)]],
        \\    constant float& alpha [[buffer(1)]],
        \\    device float* y [[buffer(2)]],
        \\    constant uint& n [[buffer(3)]],
        \\    uint gid [[thread_position_in_grid]])
        \\{
        \\    if (gid < n) y[gid] = x[gid] * alpha + 1.0f;
        \\}
    ;
    const pso = try ctx.pipelines.getOrCompile(ctx.dev, msl, "qs_484_scale_add", .precise);

    const Wrap = struct {
        var vt: qs.backend.VTable = undefined;
        var enc_vt: RawEncVt = undefined;
        var orig_batch: @TypeOf(RawEncVt.unwrap(qs.backend.metal.vtable._raw_enc_vt).encReplayBatch.?) = undefined;
        var batch_calls: usize = 0;

        fn replayBatch(
            enc_raw: *anyopaque,
            cmds: [*]const qs.backend.ReplayCmd,
            n_cmds: u32,
            binds: [*]const qs.backend.ReplayBind,
            n_binds: u32,
            bytes_pool: ?[*]const u8,
            bytes_pool_len: usize,
            patches: ?[*]const qs.backend.ReplayPatchTensor,
            n_patches: u32,
            barrier_mode: u8,
        ) qs.Error!void {
            batch_calls += 1;
            return orig_batch(enc_raw, cmds, n_cmds, binds, n_binds, bytes_pool, bytes_pool_len, patches, n_patches, barrier_mode);
        }
    };
    Wrap.vt = ctx.dev.vt.*;
    Wrap.enc_vt = RawEncVt.unwrap(ctx.dev.vt._raw_enc_vt).*;
    Wrap.orig_batch = Wrap.enc_vt.encReplayBatch.?;
    Wrap.enc_vt.encReplayBatch = Wrap.replayBatch;
    Wrap.vt._raw_enc_vt = Wrap.enc_vt.erase();
    Wrap.batch_calls = 0;

    const n: u32 = 64;
    var case = try test_operands.Case.init(&ctx, std.testing.allocator, .{ .seed = 0x4840_0001 });
    defer case.deinit();

    var x_vals: [n]f32 = undefined;
    for (0..n) |i| x_vals[i] = @as(f32, @floatFromInt(i)) * 0.5 - 4.0;
    const x_op = try case.input("x", .float32, &.{@intCast(n)}, .{ .layout = .packed_no_contract, .set = .{ .literal_f32 = &x_vals } });
    const y_ref_op = try case.output("y_ref", .float32, &.{@intCast(n)}, .{ .layout = .packed_no_contract });
    const y_baked_op = try case.output("y_baked", .float32, &.{@intCast(n)}, .{ .layout = .packed_no_contract });

    const x_t = x_op.tensor;
    const y_ref_t = y_ref_op.tensor;
    const y_baked_t = y_baked_op.tensor;
    const y_ref_s: [*]f32 = @ptrCast(@alignCast(y_ref_t.hostPtr().?));
    const y_baked_s: [*]f32 = @ptrCast(@alignCast(y_baked_t.hostPtr().?));

    // Record graph using a dynamic inline scalar at patch slot 1 (with non-zero offset 4 into an
    // 8-byte inline pair to also exercise span_len + delta bounds inside qs_encoder_replay_batch)
    // and divisible dispatchThreads (64, 1, 1) / tg (32, 1, 1) -> promoted to threadgroups (2, 1, 1).
    var graph = qs.ReplayGraph.init(std.testing.allocator);
    defer graph.deinit();
    var rec_enc: qs.Encoder = .{ .vt = &Wrap.vt, .raw = null };
    try rec_enc.attachRecorder(&graph);
    const ticket = qs.op_contract.mintTestTicket();
    var pso_wrapped = pso;
    pso_wrapped.vt = &Wrap.vt;

    const cap_pair = [2]f32{ 0.0, 1.0 };
    const cap_alpha = try (try (try qs.Tensor.initInline(&cap_pair, &.{2}, .float32)).withPatch(1)).advanceBytes(4);
    // Narrow capture tensor shape to 1 float (4 bytes) so recorded span_len == 4.
    var cap_alpha_1 = cap_alpha;
    cap_alpha_1.shape[0] = 1;
    const cap_x = try x_t.withPatch(0);
    const cap_y = try y_ref_t.withPatch(2);

    try rec_enc.bindPipeline(qs.op_contract.mintTestTicket(), pso_wrapped);
    try rec_enc.setTensorReadOnly(cap_x, 0);
    try rec_enc.setTensorReadOnly(cap_alpha_1, 1);
    try rec_enc.setTensor(cap_y, 2);
    try rec_enc.setBytes(std.mem.asBytes(&n).ptr, @sizeOf(u32), 3);
    try rec_enc.launchThreads(ticket, .{ n, 1, 1 }, .{ 32, 1, 1 });

    // Confirm bakeReplayBatch promoted (64,1,1)/(32,1,1) -> threadgroups (2,1,1)/(32,1,1).
    try graph.bakeReplayBatch();
    try std.testing.expect(graph.isBaked());
    try std.testing.expectEqual(@as(u8, 1), graph.bakedCmdAt(0).?.use_threadgroups);
    try std.testing.expectEqual([3]u32{ 2, 1, 1 }, graph.bakedCmdAt(0).?.grid);

    // Replay twice with different inline scalar values; verify 0-ULP match against unbaked path
    // and verify every baked replay executes via qs_encoder_replay_batch (zero fallback).
    for ([_]f32{ 3.5, -2.25 }, 0..) |alpha_val, step| {
        @memset(y_ref_s[0..n], -999.0);
        @memset(y_baked_s[0..n], -888.0);
        const live_pair = [2]f32{ 123.0, alpha_val };
        const alpha_t = try qs.Tensor.initInline(&live_pair, &.{2}, .float32);

        // 1) Unbaked reference path
        graph.invalidateBaked();
        {
            var cb = try ctx.beginCommandBuffer(false);
            defer cb.release();
            var enc = try cb.beginCompute();
            const saved_vt = enc.vt;
            enc.vt = &Wrap.vt;
            defer enc.vt = saved_vt;
            try graph.replayWithMode(&enc, &.{ x_t, alpha_t, y_ref_t }, .scheduled);
            enc.vt = saved_vt;
            enc.end();
            _ = try cb.commitAndWait();
        }
        // 2) Baked qs_encoder_replay_batch path
        try graph.bakeReplayBatch();
        {
            var cb = try ctx.beginCommandBuffer(false);
            defer cb.release();
            var enc = try cb.beginCompute();
            const saved_vt = enc.vt;
            enc.vt = &Wrap.vt;
            defer enc.vt = saved_vt;
            try graph.replayWithMode(&enc, &.{ x_t, alpha_t, y_baked_t }, .scheduled);
            enc.vt = saved_vt;
            enc.end();
            _ = try cb.commitAndWait();
        }
        if (comptime !qs.verify_readonly.VERIFY_READONLY_INPUTS) {
            try std.testing.expectEqual(step + 1, Wrap.batch_calls);
        }
        try std.testing.expectEqualSlices(f32, y_ref_s[0..n], y_baked_s[0..n]);
        for (0..n) |i| {
            const want = x_vals[i] * alpha_val + 1.0;
            try std.testing.expectEqual(@as(u32, @bitCast(want)), @as(u32, @bitCast(y_baked_s[i])));
        }
    }

    // 3) Negative bounds inside qs_encoder_replay_batch:
    //    - Inline patch shorter than delta + span_len (only 4 bytes when delta=4, span_len=4) -> Error.InvalidShape.
    //    - Dual mtl_buf + inline_ptr on QsMetalPatchTensor -> Error.InvalidShape.
    {
        const short_bytes = std.mem.toBytes(@as(f32, 1.0));
        const short_t = try qs.Tensor.initInline(&short_bytes, &.{1}, .float32);
        var cb = try ctx.beginCommandBuffer(false);
        defer cb.release();
        var enc = try cb.beginCompute();
        const saved_vt = enc.vt;
        enc.vt = &Wrap.vt;
        defer enc.vt = saved_vt;
        try std.testing.expectError(qs.Error.InvalidShape, graph.replayWithMode(&enc, &.{ x_t, short_t, y_baked_t }, .scheduled));

        const dual_patch = [_]qs.backend.ReplayPatchTensor{
            .{ .mtl_buf = x_t.mtlBuf(), .byte_offset = 0, .inline_ptr = &short_bytes, .inline_len = 4 },
        };
        const replay_batch = RawEncVt.unwrap(qs.backend.metal.vtable._raw_enc_vt).encReplayBatch.?;
        const baked_cmds_slice = graph.bakedCmdsForTest();
        const baked_binds_slice = graph.bakedBindsForTest();
        const pool_slice = graph.bytesPoolSlice();
        try std.testing.expectError(qs.Error.InvalidShape, replay_batch(
            enc.raw.?,
            baked_cmds_slice.ptr,
            @intCast(baked_cmds_slice.len),
            baked_binds_slice.ptr,
            @intCast(baked_binds_slice.len),
            if (pool_slice.len > 0) pool_slice.ptr else null,
            pool_slice.len,
            &dual_patch,
            1,
            0,
        ));
        enc.vt = saved_vt;
        enc.end();
    }

    var want_last: [n]f32 = undefined;
    for (0..n) |i| want_last[i] = x_vals[i] * (-2.25) + 1.0;
    try y_ref_op.expectEqual(f32, &want_last);
    try y_baked_op.expectEqual(f32, &want_last);
    try case.finish();
}
