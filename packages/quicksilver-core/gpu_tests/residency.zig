//! Buffer pools and Metal residency (#528, rev3.0).
//! New tests go in the matching packages/quicksilver-core/gpu_tests/<area>.zig file.

const std = @import("std");
const qs = @import("quicksilver");
const expectResidencyContains = @import("qs_test_support").gpu_common.expectResidencyContains;

fn verifyWarmedClasses(pool: *qs.MemPool, classes: []const usize) !void {
    var held: [16]qs.PooledBuf = undefined;
    std.debug.assert(classes.len <= held.len);
    var held_n: usize = 0;
    defer {
        for (held[0..held_n]) |pb| pool.release(pb);
    }

    for (classes, 0..) |sz, i| {
        const pb = if ((i & 1) == 0) try pool.acquire(sz) else try pool.acquireForGpu(sz);
        held[held_n] = pb;
        held_n += 1;
        try std.testing.expect(pb.from_pool);
        try std.testing.expectEqual(sz, pb.capacity);
        if (pb.buf.ptr) |p| {
            // Pages were pre-faulted and zero-initialized on unified memory.
            try std.testing.expectEqual(@as(u8, 0), p[0]);
            try std.testing.expectEqual(@as(u8, 0), p[pb.buf.len - 1]);
        }
    }
}

test "gpu: MemPool warmBufferPool (16 MiB), budget=0 no-op, and immediate from_pool hits" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    var pool = try qs.MemPool.initWithHoldContext(std.testing.allocator, ctx.dev, ctx.queue, ctx.holdContext());
    defer pool.deinit();

    // budget == 0 is a strict no-op.
    try std.testing.expectEqual(@as(usize, 0), pool.warmBufferPool(0));
    try std.testing.expectEqual(@as(usize, 0), pool.pooledBytes());

    const budget: usize = 16 * 1024 * 1024;
    const warmed = pool.warmBufferPool(budget);
    try std.testing.expect(warmed > 0);
    try std.testing.expect(warmed <= budget);
    try std.testing.expectEqual(warmed, pool.pooledBytes());

    // Every warmed class in the 16 MiB ladder (64 KiB .. 4 MiB) must hit `from_pool == true` immediately.
    const warmed_classes = [_]usize{
        64 * 1024,
        128 * 1024,
        256 * 1024,
        512 * 1024,
        1 * 1024 * 1024,
        2 * 1024 * 1024,
        4 * 1024 * 1024,
    };
    try verifyWarmedClasses(&pool, &warmed_classes);
    try std.testing.expectEqual(warmed, pool.pooledBytes());

    pool.clearCache();
    try std.testing.expectEqual(@as(usize, 0), pool.pooledBytes());
}

test "gpu: #962 MemPool warmBufferPool helper releases acquired buffer on assertion error" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    var pool = try qs.MemPool.initWithHoldContext(std.testing.allocator, ctx.dev, ctx.queue, ctx.holdContext());
    defer pool.deinit();

    const budget: usize = 16 * 1024 * 1024;
    const warmed = pool.warmBufferPool(budget);
    try std.testing.expectEqual(warmed, pool.pooledBytes());

    // Dirty one 64 KiB warmed buffer so `verifyWarmedClasses` fails its zero-page assertion
    // on the second iteration (after already holding the 128 KiB buffer).
    const poisoned = try pool.acquire(64 * 1024);
    try std.testing.expect(poisoned.from_pool);
    poisoned.buf.ptr.?[0] = 0xAA;
    pool.release(poisoned);
    try std.testing.expectEqual(warmed, pool.pooledBytes());

    const failing_classes = [_]usize{ 128 * 1024, 64 * 1024 };
    try std.testing.expectError(error.TestExpectedEqual, verifyWarmedClasses(&pool, &failing_classes));
    // Both the already-held 128 KiB buffer AND the in-flight 64 KiB buffer must be released back.
    try std.testing.expectEqual(warmed, pool.pooledBytes());

    pool.clearCache();
    try std.testing.expectEqual(@as(usize, 0), pool.pooledBytes());
}

test "gpu: MemPool custom warmSpecs respects counts, budget, and cache limit" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    var pool = try qs.MemPool.initWithHoldContext(std.testing.allocator, ctx.dev, ctx.queue, ctx.holdContext());
    defer pool.deinit();

    const specs = [_]qs.MemPool.WarmSpec{
        .{ .bytes = 256 * 1024, .count = 3 },
        .{ .bytes = 2 * 1024 * 1024, .count = 2 },
        .{ .bytes = 0, .count = 2 }, // ignored
        .{ .bytes = 512 * 1024, .count = 0 }, // ignored
    };
    try std.testing.expectEqual(@as(usize, 0), pool.warmSpecs(&specs, 0));
    try std.testing.expectEqual(@as(usize, 0), pool.warmSpecs(&.{}, 8 * 1024 * 1024));

    const expected = 3 * (256 * 1024) + 2 * (2 * 1024 * 1024);
    const warmed = pool.warmSpecs(&specs, 16 * 1024 * 1024);
    try std.testing.expectEqual(expected, warmed);
    try std.testing.expectEqual(expected, pool.pooledBytes());

    // 3x 256 KiB slabs hit the pool; a 4th simultaneous acquire misses (`from_pool == false`).
    const a0 = try pool.acquire(256 * 1024);
    defer pool.release(a0);
    const a1 = try pool.acquire(256 * 1024);
    defer pool.release(a1);
    const a2 = try pool.acquire(256 * 1024);
    defer pool.release(a2);
    const a3 = try pool.acquire(256 * 1024);
    defer pool.release(a3);
    try std.testing.expect(a0.from_pool);
    try std.testing.expect(a1.from_pool);
    try std.testing.expect(a2.from_pool);
    try std.testing.expect(!a3.from_pool);

    // 2x 2 MiB slabs hit the pool immediately.
    const b0 = try pool.acquireForGpu(2 * 1024 * 1024);
    defer pool.release(b0);
    const b1 = try pool.acquireForGpu(2 * 1024 * 1024);
    defer pool.release(b1);
    try std.testing.expect(b0.from_pool);
    try std.testing.expect(b1.from_pool);

    // Verify `max_pool_bytes` cap is strictly respected even when `budget_bytes` is larger.
    var capped = try qs.MemPool.initWithHoldContext(std.testing.allocator, ctx.dev, ctx.queue, ctx.holdContext());
    defer capped.deinit();
    _ = capped.setCacheLimit(3 * 1024 * 1024);
    const cap_specs = [_]qs.MemPool.WarmSpec{
        .{ .bytes = 1 * 1024 * 1024, .count = 5 },
    };
    const cap_warmed = capped.warmSpecs(&cap_specs, 8 * 1024 * 1024);
    try std.testing.expectEqual(@as(usize, 3 * 1024 * 1024), cap_warmed);
    try std.testing.expectEqual(@as(usize, 3 * 1024 * 1024), capped.pooledBytes());
}

test "gpu: residency #528 Metal handler runs on queue-released CB with residency eviction and verify_graph catches unheld setBuffer" {
    const builtin = @import("builtin");
    var dev = try qs.Device.initBackend(.metal);
    defer dev.deinit();

    const msl =
        \\#include <metal_stdlib>
        \\using namespace metal;
        \\kernel void probe_write_k(device uint* out [[buffer(0)]], uint tid [[thread_position_in_grid]]) {
        \\    if (tid == 0u) out[0] = 0x5280BEEFu;
        \\}
    ;
    var pipes = qs.PipelineCache.init(std.testing.allocator);
    defer pipes.deinit();
    const pso = try pipes.getOrCompile(dev, msl, "probe_write_k", .precise);

    const tt = qs.op_contract.mintTestTicket();
    // 1. Debug verify_graph: raw unheld setBuffer is refused at commit on Metal.
    if (comptime builtin.mode == .debug) {
        var q_v = try dev.createStream();
        defer q_v.deinit();
        var tmp = try qs.Buffer.allocWithHoldContext(dev, 4096, qs.lifecycle.hold.fallbackContext());
        defer tmp.deinit();
        var cb_v = try qs.CommandBuffer.begin(q_v, false);
        defer cb_v.release();
        var enc_v = try cb_v.beginCompute();
        try enc_v.bindPipeline(tt, pso);
        try enc_v.setBuffer(tmp.raw, 0, 0);
        try enc_v.launchThreadgroups(tt, .{ 1, 1, 1 }, .{ 1, 1, 1 });
        enc_v.end();
        try std.testing.expectError(qs.Error.UnsupportedOperation, cb_v.commitAsync());
    }

    // 2. Box probe: queue released while CB is in flight still delivers Metal completed handler,
    //    which safely evicts residency and releases the MTLBuffer inside Metal's handler thread.
    const ProbeHold = struct {
        hold: qs.Hold,
        buf: qs.Buffer,
        q_res: qs.Stream,
        ran: *std.atomic.Value(bool),

        fn onDrop(h: *qs.Hold) void {
            const self: *@This() = @fieldParentPtr("hold", h);
            _ = self.buf.evict();
            self.q_res.commitResidency();
            self.buf.deinit();
            self.ran.store(true, .release);
            std.heap.c_allocator.destroy(self);
        }
    };

    // Primary queue holds the residency set alive until after handler drain; CB queue
    // is released BEFORE the CB finishes.
    var q_primary = try dev.createStream();
    defer q_primary.deinit();
    const hc_primary = try qs.HoldContext.createForQueue(q_primary.raw, q_primary.vt.residencyAdd, q_primary.vt.residencyRemove, q_primary.vt.residencyCommit, try dev.ledger());
    defer hc_primary.destroy();
    var q_cb = try dev.createStream();

    const hc = try qs.HoldContext.createForQueue(q_cb.raw, q_cb.vt.residencyAdd, q_cb.vt.residencyRemove, q_cb.vt.residencyCommit, try dev.ledger());
    defer hc.destroy();

    var buf = try qs.Buffer.allocWithHoldContext(dev, 4096, hc_primary);
    _ = buf.wire();

    var handler_ran: std.atomic.Value(bool) = .init(false);
    const ph = try std.heap.c_allocator.create(ProbeHold);
    ph.* = .{
        .hold = qs.Hold.init(ProbeHold.onDrop, hc),
        .buf = buf,
        .q_res = q_primary,
        .ran = &handler_ran,
    };

    var cb = try qs.CommandBuffer.beginWithHoldContext(q_cb, false, hc);
    var enc = try cb.beginCompute();
    try enc.bindPipeline(tt, pso);
    try enc.setBufferHeld(buf.raw, &ph.hold, 0, 0);
    try enc.launchThreadgroups(tt, .{ 1, 1, 1 }, .{ 1, 1, 1 });
    enc.end();
    try cb.commitAsync();

    // Drop CPU ref on `ph`, release CB handle, close `hc`'s owner gate (S1/T01 order), AND release
    // `q_cb` while CB is in flight!
    ph.hold.release();
    cb.release();
    hc.closeOwner();
    q_cb.deinit();

    // `hc.waitForInflightHandlers()` waits until Metal delivers the completed handler and drops `ph`.
    hc.waitForInflightHandlers();
    try std.testing.expect(handler_ran.load(.acquire));
}

// ══════════════════════════════════════════════════════════════════════════════
// Residency rev 3.0 (Option v) live Metal GPU tests: T0, T1b, T2/Rule 2, T5, T13, T1
// ══════════════════════════════════════════════════════════════════════════════

test "gpu: residency rev3.0 T0 (V10): MemPool Metal slabs are hazard-tracked and not heap-allocated" {
    const builtin = @import("builtin");
    if (comptime !builtin.os.tag.isDarwin()) return error.SkipZigTest;

    var ctx = try qs.Context.initBackend(std.testing.allocator, .metal);
    defer ctx.deinit();

    var pool = try qs.pool.MemPool.initWithHoldContext(std.testing.allocator, ctx.dev, ctx.queue, ctx.holdContext());
    defer pool.deinit();

    const pb = try pool.acquireForGpu(16 * 1024);
    defer pool.release(pb);

    const info = qs.backend.metal.bufferTrackingInfoForTest(pb.buf.raw) orelse return error.MissingTrackingProbe;
    try std.testing.expect(!info.is_untracked);
    try std.testing.expect(!info.has_heap);
}

test "gpu: qs_buffer_contents drains ARC autorelease on non-Cocoa worker threads (zero retain leak)" {
    if (comptime @import("builtin").os.tag != .macos) return error.SkipZigTest;
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    if (ctx.dev.info.backend != .metal) return error.SkipZigTest;

    const Worker = struct {
        ctx: *qs.Context,
        after_alloc: usize = 0,
        after_copies: usize = 0,
        has_probe: bool = false,
        err: ?anyerror = null,

        fn run(self: *@This()) void {
            // allocBuffer invokes qs_buffer_contents once; each copyFromHost/copyToHost invokes
            // qs_buffer_contents again. On a bare std.Thread (no enclosing NSAutoreleasePool),
            // missing @autoreleasepool around NS_RETURNS_INNER_POINTER `[b contents]` accumulates
            // one leaked ARC retain per call until thread exit.
            var buf = self.ctx.allocBuffer(4096) catch |e| {
                self.err = e;
                return;
            };
            defer buf.deinit();
            const info0 = qs.backend.metal.bufferTrackingInfoForTest(buf.raw) orelse return;
            self.has_probe = true;
            self.after_alloc = info0.retain_count;
            var payload: [64]u8 = @splat(0x5A);
            var i: usize = 0;
            while (i < 8) : (i += 1) {
                buf.copyFromHost(self.ctx.queue, 0, &payload) catch |e| {
                    self.err = e;
                    return;
                };
                buf.copyToHost(self.ctx.queue, &payload, 0) catch |e| {
                    self.err = e;
                    return;
                };
            }
            const info1 = qs.backend.metal.bufferTrackingInfoForTest(buf.raw) orelse return;
            self.after_copies = info1.retain_count;
        }
    };

    var w: Worker = .{ .ctx = &ctx };
    const th = try std.Thread.spawn(.{}, Worker.run, .{&w});
    th.join();
    if (w.err) |e| return e;
    if (!w.has_probe) return error.SkipZigTest;
    // Sole owner retain count must stay at 1 after allocBuffer and 16 copyH2D/copyD2H calls.
    try std.testing.expectEqual(@as(usize, 1), w.after_alloc);
    try std.testing.expectEqual(@as(usize, 1), w.after_copies);
}

test "gpu: MemPool registers > 768 MiB buffer in MTLResidencySet" {
    if (comptime @import("builtin").os.tag != .macos) return error.SkipZigTest;
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    var pool = try qs.MemPool.initWithHoldContext(std.testing.allocator, ctx.dev, ctx.queue, ctx.holdContext());
    defer pool.deinit();

    // Fails on main if the old 768 MiB `RESIDENCY_MAX_BYTES` cap is restored: a 1 GiB pool slab
    // must be registered in the queue's MTLResidencySet immediately on acquire. On paravirtual
    // CI VMs without residency-set support or with max_buffer_bytes < 1 GiB, the > 768 MiB cap
    // itself is not exercised; fall back to a small slab so Lane A runs with zero skips.
    const one_gib: usize = 1024 * 1024 * 1024;
    if (ctx.queue.supportsResidency() and ctx.dev.info.max_buffer_bytes >= one_gib) {
        const pb = try pool.acquire(one_gib);
        defer pool.release(pb);
        ctx.queue.commitResidency();
        try std.testing.expect(pb.buf.isWired());
        try expectResidencyContains(ctx.dev.raw, ctx.queue.raw, pb.buf.raw, true);
    } else {
        const pb = try pool.acquire(64 * 1024);
        defer pool.release(pb);
        try std.testing.expectEqual(ctx.queue.supportsResidency(), pb.buf.isWired());
    }
}
