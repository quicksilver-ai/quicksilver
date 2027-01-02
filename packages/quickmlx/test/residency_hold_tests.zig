//! Headless + TSan unit tests of the residency hold lists, the reuse gate and the teardown that drive the `mlx_*` runtime (#528, #777).
//! The core half is packages/quicksilver-core/residency_hold_tests.zig; the test numbers in the section comments run through both files.

const std = @import("std");
const builtin = @import("builtin");
const qs = @import("quicksilver");
const raw_enc = @import("raw_encoder_vtable");
const quickmlx = @import("quickmlx");
const Hold = qs.Hold;
const HoldContext = qs.HoldContext;
const hal = qs.backend;
const Error = qs.Error;
const RawEncVt = raw_enc.Table(Error, hal.ReplayCmd, hal.ReplayBind, hal.ReplayPatchTensor);

extern "c" fn usleep(usec: c_uint) c_int;
extern "c" fn pthread_create(
    thread: *std.c.pthread_t,
    attr: ?*const anyopaque,
    start_routine: *const fn (?*anyopaque) callconv(.c) ?*anyopaque,
    arg: ?*anyopaque,
) c_int;
extern "c" fn pthread_join(thread: std.c.pthread_t, retval: ?*?*anyopaque) c_int;

const fake_backend = @import("fake_backend");
const FakeCb = fake_backend.FakeCb;
const FakeQueue = fake_backend.FakeQueue;
const FakeBackend = fake_backend.FakeBackend;
const createFakeHc = fake_backend.createFakeHc;
const createQueueHc = fake_backend.createQueueHc;
const sharedFakeFacts = fake_backend.sharedFakeFacts;

// ── Test 15: endHandler delay hook racing Context.deinit and Runtime.deinitInPlace (TSan) ──

test "residency #528: endHandler delay between decrement and unlock races Context.deinit and Runtime.deinitInPlace cleanly under TSan" {
    const delayHook = struct {
        fn run() void {
            _ = usleep(20_000);
        }
    }.run;

    qs.lifecycle.hold.setTestEndHandlerHook(delayHook);
    defer qs.lifecycle.hold.setTestEndHandlerHook(null);

    // 1. Race Context.deinit against endHandler sleeping 20 ms between decrement+broadcast and unlock.
    {
        FakeBackend.reset();
        const hc = try createFakeHc();
        var ctx: qs.Context = .{
            .allocator = std.testing.allocator,
            .dev = .{ .vt = &FakeBackend.vt_with_handler, .raw = @ptrFromInt(0x1000), .info = .{ .backend = .metal }, .env = try qs.config.snapshot(), .facts = try sharedFakeFacts() },
            .queue = .{ .vt = &FakeBackend.vt_with_handler, .raw = @ptrFromInt(0x2000) },
            .pipelines = qs.PipelineCache.init(std.testing.allocator),
            .wraps = qs.WrapCache.initWithVTableAndHoldContext(std.testing.allocator, &FakeBackend.vt_with_handler, hc),
            .hold_ctx = hc,
        };

        var arena = try ctx.createArena(4096);
        const t = try arena.allocTensor(&.{8}, .float32);
        var cb = try ctx.beginCommandBuffer(true);
        const raw_cb = FakeBackend.g_last_cb.load(.acquire).?;
        defer std.heap.c_allocator.destroy(raw_cb);
        var enc = try cb.beginCompute();
        try enc.setTensor(t, 0);
        enc.end();
        try cb.commitAsync();
        cb.release();
        arena.deinit();

        const th = try std.Thread.spawn(.{}, struct {
            fn run(fcb: *FakeCb) void {
                FakeBackend.fireCb(fcb, 0);
            }
        }.run, .{raw_cb});
        // Wait briefly so handler is right inside the 20 ms window between dec+broadcast and unlock!
        _ = usleep(5_000);
        ctx.deinit();
        th.join();
    }

    // 2. Race Runtime.deinitInPlace against an in-flight ActiveStream CB handler that fires a
    //    FAILED status (-1) and pauses after `handler_mu` unlocks before `signalEventCpuOwner`,
    //    plus inside `endHandler` between decrement+broadcast and unlock.
    {
        FakeBackend.reset();
        const sa = quickmlx.mlx.slice_a_test;
        sa.setAfterHandlerUnlockHook(delayHook);
        defer sa.setAfterHandlerUnlockHook(null);

        const hc = try createFakeHc();
        const ctx_val: qs.Context = .{
            .allocator = std.testing.allocator,
            .dev = .{ .vt = &FakeBackend.vt_with_handler, .raw = @ptrFromInt(0x1000), .info = .{ .backend = .cuda }, .env = try qs.config.snapshot() },
            .queue = .{ .vt = &FakeBackend.vt_with_handler, .raw = @ptrFromInt(0x2000) },
            .pipelines = qs.PipelineCache.init(std.testing.allocator),
            .wraps = qs.WrapCache.initWithVTableAndHoldContext(std.testing.allocator, &FakeBackend.vt_with_handler, hc),
            .hold_ctx = hc,
        };
        const rt = try std.heap.c_allocator.create(sa.TestRuntime);
        defer std.heap.c_allocator.destroy(rt);
        try sa.initRuntimeWithContext(rt, ctx_val);

        const ep = try sa.runtimeOpenAndFlushStream0(rt);
        try std.testing.expectEqual(@as(u64, 1), ep);
        const raw_cb = FakeBackend.g_last_cb.load(.acquire).?;
        defer std.heap.c_allocator.destroy(raw_cb);

        // Signal GPU event so syncAllStreamsTerminal returns immediately, leaving the handler
        // thread racing Runtime.deinitInPlace inside completeEpoch (status = -1 -> signalEventCpuOwner)
        // and endHandler!
        FakeBackend.eventSignalCpu(@ptrFromInt(0x4000), ep);
        const th = try std.Thread.spawn(.{}, struct {
            fn run(fcb: *FakeCb) void {
                _ = usleep(10_000);
                FakeBackend.fireCb(fcb, -1);
            }
        }.run, .{raw_cb});

        sa.deinitRuntime(rt);
        th.join();
    }
}

// ── Test 20: Single-stream flush past MAX_INFLIGHT_CBS capacity drains without deadlock ──

test "residency #528: stream 0 flushing past MAX_INFLIGHT_CBS in flight drains without deadlock" {
    const EventCb = struct {
        wait_ev: ?*anyopaque = null,
        wait_val: u64 = 0,
        sig_ev: ?*anyopaque = null,
        sig_val: u64 = 0,
        handler_fn: ?hal.CmdCompletedFn = null,
        handler_ctx: ?*anyopaque = null,
    };
    const EventWorker = struct {
        var mu: std.c.pthread_mutex_t = std.c.PTHREAD_MUTEX_INITIALIZER;
        var cv: std.c.pthread_cond_t = std.c.PTHREAD_COND_INITIALIZER;
        var stop_flag: bool = false;
        var queue: [64]*EventCb = undefined;
        var head: usize = 0;
        var tail: usize = 0;
        var next_ev_id: std.atomic.Value(usize) = .init(0x7000);
        var ev_vals: [8]std.atomic.Value(u64) = @splat(.init(0));
        var last_stream0_sig_committed: std.atomic.Value(u64) = .init(0);

        fn reset() void {
            mu = std.c.PTHREAD_MUTEX_INITIALIZER;
            cv = std.c.PTHREAD_COND_INITIALIZER;
            stop_flag = false;
            head = 0;
            tail = 0;
            next_ev_id.store(0x7000, .release);
            for (&ev_vals) |*v| v.store(0, .release);
            last_stream0_sig_committed.store(0, .release);
        }

        fn evIndex(raw: *anyopaque) usize {
            const addr = @intFromPtr(raw);
            return ((addr - 0x7000) / 0x10) % ev_vals.len;
        }

        fn workerMain() void {
            while (true) {
                var item: ?*EventCb = null;
                {
                    _ = std.c.pthread_mutex_lock(&mu);
                    defer _ = std.c.pthread_mutex_unlock(&mu);
                    while (head == tail and !stop_flag) {
                        _ = std.c.pthread_cond_wait(&cv, &mu);
                    }
                    if (head != tail) {
                        item = queue[head % queue.len];
                        head += 1;
                    } else if (stop_flag) {
                        return;
                    }
                }
                if (item) |cb| {
                    _ = usleep(2_000);
                    if (cb.wait_ev) |wev| {
                        // Producer MUST already have been signaled in FIFO order before consumer!
                        const cur = ev_vals[evIndex(wev)].load(.acquire);
                        std.debug.assert(cur >= cb.wait_val);
                    }
                    if (cb.sig_ev) |sev| {
                        _ = ev_vals[evIndex(sev)].fetchMax(cb.sig_val, .acq_rel);
                    }
                    if (cb.handler_fn) |f| {
                        f(cb.handler_ctx, 0);
                    }
                    std.heap.c_allocator.destroy(cb);
                }
            }
        }

        fn streamCreate(_: *anyopaque) Error!*anyopaque {
            return @ptrFromInt(0x2010);
        }
        fn streamRelease(_: *anyopaque) void {}
        fn eventCreate(_: *anyopaque) Error!*anyopaque {
            const id = next_ev_id.fetchAdd(0x10, .acq_rel);
            return @ptrFromInt(id);
        }
        fn eventRelease(_: *anyopaque) void {}
        fn eventValue(raw: *anyopaque) u64 {
            return ev_vals[evIndex(raw)].load(.acquire);
        }
        fn eventSignalCpu(raw: *anyopaque, val: u64) void {
            _ = ev_vals[evIndex(raw)].fetchMax(val, .acq_rel);
        }
        fn cmdBegin(_: *anyopaque, _: bool) Error!*anyopaque {
            const cb = std.heap.c_allocator.create(EventCb) catch return Error.OutOfMemory;
            cb.* = .{};
            return @ptrCast(cb);
        }
        fn cmdWaitEvent(raw: *anyopaque, ev: *anyopaque, val: u64) Error!void {
            const cb: *EventCb = @ptrCast(@alignCast(raw));
            cb.wait_ev = ev;
            cb.wait_val = val;
        }
        fn cmdSignalEvent(raw: *anyopaque, ev: *anyopaque, val: u64) Error!void {
            const cb: *EventCb = @ptrCast(@alignCast(raw));
            cb.sig_ev = ev;
            cb.sig_val = val;
        }
        fn cmdBeginCompute(_: *anyopaque) Error!*anyopaque {
            return @ptrFromInt(0x8000);
        }
        fn encEnd(_: *anyopaque) void {}
        fn cmdAddCompletedHandler(raw: *anyopaque, cb_fn: hal.CmdCompletedFn, ctx: ?*anyopaque) Error!void {
            const cb: *EventCb = @ptrCast(@alignCast(raw));
            cb.handler_fn = cb_fn;
            cb.handler_ctx = ctx;
        }
        fn cmdCommitAsync(raw: *anyopaque) Error!void {
            const cb: *EventCb = @ptrCast(@alignCast(raw));
            if (cb.sig_ev) |sev| {
                if (evIndex(sev) == 0) {
                    _ = last_stream0_sig_committed.fetchMax(cb.sig_val, .acq_rel);
                }
            }
            _ = std.c.pthread_mutex_lock(&mu);
            queue[tail % queue.len] = cb;
            tail += 1;
            _ = std.c.pthread_cond_signal(&cv);
            _ = std.c.pthread_mutex_unlock(&mu);
        }
        fn cmdWait(_: *anyopaque, _: u64) Error!hal.Timing {
            return .{};
        }
        fn cmdRelease(_: *anyopaque) void {}
    };

    var vt: hal.VTable = FakeBackend.vt_with_handler;
    vt.streamCreate = EventWorker.streamCreate;
    vt.streamRelease = EventWorker.streamRelease;
    vt.eventCreate = EventWorker.eventCreate;
    vt.eventRelease = EventWorker.eventRelease;
    vt.eventValue = EventWorker.eventValue;
    vt.eventSignalCpu = EventWorker.eventSignalCpu;
    vt.cmdBegin = EventWorker.cmdBegin;
    vt.cmdWaitEvent = EventWorker.cmdWaitEvent;
    vt.cmdSignalEvent = EventWorker.cmdSignalEvent;
    vt.cmdBeginCompute = EventWorker.cmdBeginCompute;
    var enc_vt = RawEncVt.unwrap(vt._raw_enc_vt).*;
    enc_vt.encEnd = EventWorker.encEnd;
    vt._raw_enc_vt = enc_vt.erase();
    vt.cmdAddCompletedHandler = EventWorker.cmdAddCompletedHandler;
    vt.cmdCommitAsync = EventWorker.cmdCommitAsync;
    vt.cmdWait = EventWorker.cmdWait;
    vt.cmdRelease = EventWorker.cmdRelease;

    EventWorker.reset();
    const th = try std.Thread.spawn(.{}, EventWorker.workerMain, .{});
    defer {
        _ = std.c.pthread_mutex_lock(&EventWorker.mu);
        EventWorker.stop_flag = true;
        _ = std.c.pthread_cond_broadcast(&EventWorker.cv);
        _ = std.c.pthread_mutex_unlock(&EventWorker.mu);
        th.join();
    }

    const sa = quickmlx.mlx.slice_a_test;
    const hc = try createFakeHc();
    const ctx_val: qs.Context = .{
        .allocator = std.testing.allocator,
        .dev = .{ .vt = &vt, .raw = @ptrFromInt(0x1000), .info = .{ .backend = .cuda }, .env = try qs.config.snapshot() },
        .queue = .{ .vt = &vt, .raw = @ptrFromInt(0x2000) },
        .pipelines = qs.PipelineCache.init(std.testing.allocator),
        .wraps = qs.WrapCache.initWithVTableAndHoldContext(std.testing.allocator, &vt, hc),
        .hold_ctx = hc,
    };
    const rt = try std.heap.c_allocator.create(sa.TestRuntime);
    defer std.heap.c_allocator.destroy(rt);
    try sa.initRuntimeWithContext(rt, ctx_val);
    defer sa.deinitRuntime(rt);

    // Fill MAX_INFLIGHT_CBS (10) CBs in flight on stream 0.
    for (0..HoldContext.MAX_INFLIGHT_CBS) |_| {
        _ = try sa.runtimeOpenAndFlushStream0(rt);
    }

    // Open stream 0's epoch 11 while MAX_INFLIGHT_CBS (10) CBs are in flight, then flush it
    // past the in-flight capacity cap — waits for an in-flight slot and completes cleanly.
    const prod_ep = try sa.runtimeOpenStream0Unflushed(rt);
    try std.testing.expectEqual(@as(u64, HoldContext.MAX_INFLIGHT_CBS + 1), prod_ep);
    try sa.runtimeFlushStream0(rt);

    try sa.runtimeSyncAll(rt);
    try std.testing.expectEqual(prod_ep, EventWorker.last_stream0_sig_committed.load(.acquire));
}

// ── Test 40 (Rule 2 / V2 headless, kills mutant v5 in CI): wrapPooledBox binds BufferHold, not box.hold ──

test "residency rev3.0 Rule 2 (V2 headless): wrapPooledBox binds slab BufferHold so CPU release returns slab for FIFO reuse while CB holds buffer" {
    FakeBackend.reset();
    FakeBackend.g_virtual_alloc.store(true, .release);
    defer FakeBackend.g_virtual_alloc.store(false, .release);

    const hc = try createFakeHc();
    const dev: qs.Device = .{ .vt = &FakeBackend.vt_with_handler, .raw = @ptrFromInt(0x1000), .info = .{ .backend = .metal }, .env = try qs.config.snapshot(), .facts = try sharedFakeFacts() };
    const stream: qs.Stream = .{ .vt = &FakeBackend.vt_with_handler, .raw = @ptrFromInt(0x2000) };

    const ctx_val: qs.Context = .{
        .allocator = std.testing.allocator,
        .dev = dev,
        .queue = stream,
        .pipelines = qs.PipelineCache.init(std.testing.allocator),
        .wraps = qs.WrapCache.initWithVTableAndHoldContext(std.testing.allocator, &FakeBackend.vt_with_handler, hc),
        .hold_ctx = hc,
    };
    const rt = try quickmlx.mlx.slice_a_test.createHeadlessRuntimeForTest(ctx_val);
    defer quickmlx.mlx.slice_a_test.destroyHeadlessRuntimeForTest(rt);

    const pool = quickmlx.mlx.slice_a_test.runtimePoolForTest(rt);
    pool.clearCache();
    _ = pool.setCacheLimit(64 * 1024 * 1024);

    const pb = try pool.acquireForGpuTimeline(4096);
    const slab_raw = pb.buf.raw;
    const slab_cap = pb.capacity;
    const slab_hold = pb.buf.ownerHold().?;

    var cb = try qs.CommandBuffer.beginTimelineWithHoldContext(stream, false, hc);
    const raw_cb = FakeBackend.g_last_cb.load(.acquire).?;
    defer std.heap.c_allocator.destroy(raw_cb);
    var box: *quickmlx.mlx.ArrayBox = undefined;
    {
        var enc = try cb.beginCompute();
        box = try quickmlx.mlx.slice_a_test.wrapPooledBoxAndBindForTest(rt, pb, &enc);
        enc.end();
    }
    try cb.commitAsync();
    defer {
        FakeBackend.fireCb(raw_cb, 0);
        cb.release();
    }

    // CPU refcount drops to 0 while `cb` is still in flight.
    // Under Rule 2 (`tensor.owner = pb.buf.ownerHold()`): `ArrayBox.dropHold` fires immediately,
    // returning `pb` to MemPool while `cb` still holds `slab_hold` (`gpuCount == 1`).
    // Under mutant v5 (`tensor.owner = &box.hold`): `cb` pins `box.hold`, so `dropHold` does NOT
    // run, `slab_hold.gpuCount() == 0`, `pool.pooledBytes() == 0`, and FIFO reuse misses!
    quickmlx.mlx.slice_a_test.releaseArrayBoxForTest(box);
    try std.testing.expectEqual(@as(u32, 1), slab_hold.gpuCount());
    try std.testing.expectEqual(slab_cap, pool.pooledBytes());

    const pb_reused = try pool.acquireForGpuTimeline(4096);
    defer pool.release(pb_reused);
    try std.testing.expectEqual(slab_raw, pb_reused.buf.raw);

    FakeBackend.fireCb(raw_cb, 0);
    try std.testing.expectEqual(@as(u32, 0), slab_hold.gpuCount());
}

// ── Test 44 (H2 / T01): plugin deinit_fn runs strictly after Runtime's last CB completes ──

test "teardown r3 H2 (T01): shutdownWithGlobalRegistry runs plugin deinit_fn strictly after last Runtime CB completes" {
    FakeBackend.reset();
    const sa = quickmlx.mlx.slice_a_test;

    const Probe = struct {
        var cb_completed: std.atomic.Value(bool) = .init(false);
        var deinit_calls: std.atomic.Value(u32) = .init(0);
        var cb_done_at_deinit: std.atomic.Value(bool) = .init(false);

        fn noopInvoke(_: *qs.ext.QsOpContext, _: ?*anyopaque) callconv(.c) c_int {
            return 0;
        }
        fn onPluginDeinit(_: ?*anyopaque) callconv(.c) void {
            cb_done_at_deinit.store(cb_completed.load(.acquire), .release);
            _ = deinit_calls.fetchAdd(1, .acq_rel);
        }
        fn onHoldDrop(h: *Hold) void {
            _ = h;
            cb_completed.store(true, .release);
        }
    };
    Probe.cb_completed.store(false, .release);
    Probe.deinit_calls.store(0, .release);
    Probe.cb_done_at_deinit.store(false, .release);

    const hc = try createFakeHc();
    const ctx_val: qs.Context = .{
        .allocator = std.testing.allocator,
        .dev = .{ .vt = &FakeBackend.vt_with_handler, .raw = @ptrFromInt(0x1000), .info = .{ .backend = .cuda }, .env = try qs.config.snapshot() },
        .queue = .{ .vt = &FakeBackend.vt_with_handler, .raw = @ptrFromInt(0x2000) },
        .pipelines = qs.PipelineCache.init(std.testing.allocator),
        .wraps = qs.WrapCache.initWithVTableAndHoldContext(std.testing.allocator, &FakeBackend.vt_with_handler, hc),
        .hold_ctx = hc,
    };
    const rt = try sa.installGlobalHeadlessRuntimeForTest(ctx_val);

    // Register a probe plugin op in the global registry and freeze it.
    var dummy_ud: u8 = 0x42;
    const reg = qs.ext.globalRegistry();
    try reg.registerOp(.{
        .abi_version = qs.ext.QS_PLUGIN_ABI_VERSION,
        .backends_mask = qs.ext.QS_BACKEND_MASK_ALL,
        .name = qs.ext.QsOpDesc.encodeName("teardown_h2_t01_probe"),
        .flags = 0,
        .invoke = Probe.noopInvoke,
        .deinit = Probe.onPluginDeinit,
        .userdata = @ptrCast(&dummy_ud),
    });
    try reg.freeze();
    defer qs.ext.resetGlobalRegistryForTest();

    // Open and flush a CB on stream 0 holding a completion-order probe hold.
    var probe_hold = Hold.init(Probe.onHoldDrop, hc);
    const ep = try sa.runtimeOpenStream0Unflushed(rt);
    try std.testing.expectEqual(@as(u64, 1), ep);
    try sa.addHoldInOpenEager(&rt.streams[0], &probe_hold);
    probe_hold.release(); // CB holds the last ref, so `onHoldDrop` runs when CB completes!
    try sa.runtimeFlushStream0(rt);
    const raw_cb = FakeBackend.g_last_cb.load(.acquire).?;
    defer std.heap.c_allocator.destroy(raw_cb);

    const ShutCtx = struct {
        err: ?Error = null,
        fn run(self: *@This()) void {
            quickmlx.mlx.shutdownWithGlobalRegistry() catch |e| {
                self.err = e;
            };
        }
    };
    var sctx: ShutCtx = .{};
    const sth = try std.Thread.spawn(.{}, ShutCtx.run, .{&sctx});

    // Give shutdown time to reach Runtime quiesce; `deinit_fn` MUST NOT run while CB is in flight!
    _ = usleep(20_000);
    const deinit_before_cb = Probe.deinit_calls.load(.acquire);
    const completed_before_cb = Probe.cb_completed.load(.acquire);

    // Complete the CB (fires `onHoldDrop` -> `cb_completed = true`, advances event & handler).
    FakeBackend.g_event_val.store(1, .release);
    FakeBackend.fireCb(raw_cb, 0);

    sth.join();
    try std.testing.expectEqual(@as(u32, 0), deinit_before_cb);
    try std.testing.expect(!completed_before_cb);
    try std.testing.expect(sctx.err == null);
    try std.testing.expectEqual(@as(u32, 1), Probe.deinit_calls.load(.acquire));
    try std.testing.expect(Probe.cb_done_at_deinit.load(.acquire));
}

// ── Test 46 (H4 / gate, T7b on real Runtime.deinitInPlace): pause inside withOwner blocks closeOwner ──

test "teardown r3 H4 (gate / T7b): active withOwner blocks Runtime.deinitInPlace closeOwner and post-close drop skips dead queue" {
    FakeBackend.reset();
    const sa = quickmlx.mlx.slice_a_test;

    const GateHook = struct {
        var armed: std.atomic.Value(bool) = .init(false);
        var entered: std.atomic.Value(bool) = .init(false);
        var allow_exit: std.atomic.Value(bool) = .init(false);

        fn onEnter() void {
            if (armed.swap(false, .acq_rel)) {
                entered.store(true, .release);
                while (!allow_exit.load(.acquire)) {
                    _ = usleep(1_000);
                }
            }
        }
    };
    GateHook.armed.store(false, .release);
    GateHook.entered.store(false, .release);
    GateHook.allow_exit.store(false, .release);
    qs.lifecycle.hold.setTestWithOwnerHookForTest(GateHook.onEnter);
    defer qs.lifecycle.hold.setTestWithOwnerHookForTest(null);

    const fq = try std.heap.c_allocator.create(FakeQueue);
    fq.* = .{};
    defer std.heap.c_allocator.destroy(fq);
    FakeBackend.g_tracked_queue.store(fq, .release);

    const dev: qs.Device = .{ .vt = &FakeBackend.vt_with_handler, .raw = @ptrFromInt(0x1000), .info = .{ .backend = .metal }, .env = try qs.config.snapshot(), .facts = try sharedFakeFacts() };
    const stream_a: qs.Stream = .{ .vt = &FakeBackend.vt_with_handler, .raw = @ptrCast(fq) };
    const stream_b: qs.Stream = .{ .vt = &FakeBackend.vt_with_handler, .raw = @ptrFromInt(0x2008) };

    const hc_a = try createQueueHc(stream_a);
    const ctx_val: qs.Context = .{
        .allocator = std.testing.allocator,
        .dev = dev,
        .queue = stream_a,
        .pipelines = qs.PipelineCache.init(std.testing.allocator),
        .wraps = qs.WrapCache.initWithVTableAndHoldContext(std.testing.allocator, &FakeBackend.vt_with_handler, hc_a),
        .hold_ctx = hc_a,
    };
    const rt = try sa.createHeadlessRuntimeForTest(ctx_val);
    const pool_a = sa.runtimePoolForTest(rt);

    const hc_b = try createQueueHc(stream_b);
    defer hc_b.destroy();

    // Slab 1: will pause inside `withOwner` during `Runtime.deinitInPlace`.
    const pb1 = try pool_a.acquireForGpu(4096);
    var cb_b1 = try qs.CommandBuffer.beginWithHoldContext(stream_b, false, hc_b);
    const raw_cb1 = FakeBackend.g_last_cb.load(.acquire).?;
    defer std.heap.c_allocator.destroy(raw_cb1);
    {
        var enc = try cb_b1.beginCompute();
        try enc.setTensor(try pb1.buf.asTensor(&.{16}, .float32), 0);
        enc.end();
    }
    try cb_b1.commitAsync();

    // Slab 2: will complete AFTER `Runtime.deinitInPlace` has already closed `hc_a` and freed `fq`.
    const pb2 = try pool_a.acquireForGpu(4096);
    var cb_b2 = try qs.CommandBuffer.beginWithHoldContext(stream_b, false, hc_b);
    const raw_cb2 = FakeBackend.g_last_cb.load(.acquire).?;
    defer {
        FakeBackend.fireCb(raw_cb2, 0);
        cb_b2.release();
        std.heap.c_allocator.destroy(raw_cb2);
    }
    {
        var enc = try cb_b2.beginCompute();
        try enc.setTensor(try pb2.buf.asTensor(&.{16}, .float32), 0);
        enc.end();
    }
    try cb_b2.commitAsync();

    // Drop MemPool's references on both slabs so `cb_b1` and `cb_b2` hold the final refs.
    _ = pool_a.setCacheLimit(0);
    pool_a.release(pb1);
    pool_a.release(pb2);

    // Arm pause hook and fire `cb_b1` on a helper thread -> pauses inside `hc_a.withOwner`!
    GateHook.armed.store(true, .release);
    const FireCtx = struct {
        cb: *FakeCb,
        fn run(self: @This()) void {
            FakeBackend.fireCb(self.cb, 0);
        }
    };
    const fire_th = try std.Thread.spawn(.{}, FireCtx.run, .{FireCtx{ .cb = raw_cb1 }});
    var wait_enter_ms: usize = 0;
    while (!GateHook.entered.load(.acquire) and wait_enter_ms < 250) : (wait_enter_ms += 1) {
        _ = usleep(1_000);
    }
    if (!GateHook.entered.load(.acquire)) {
        // `evictResident` bypassed `withOwner`! Clean up and fail fast.
        GateHook.allow_exit.store(true, .release);
        fire_th.join();
        sa.destroyHeadlessRuntimeForTest(rt);
        FakeBackend.fireCb(raw_cb2, 0);
        cb_b1.release();
        cb_b2.release();
        return error.TestUnexpectedResult;
    }

    // Start real `Runtime.deinitInPlace` on a second thread -> MUST block in `closeOwner()`!
    const DeinitCtx = struct {
        rt_ptr: *sa.TestRuntime,
        done: std.atomic.Value(bool) = .init(false),
        fn run(self: *@This()) void {
            sa.destroyHeadlessRuntimeForTest(self.rt_ptr);
            self.done.store(true, .release);
        }
    };
    var dctx: DeinitCtx = .{ .rt_ptr = rt };
    const deinit_th = try std.Thread.spawn(.{}, DeinitCtx.run, .{&dctx});

    // Wait 20 ms: `closeOwner()` MUST still be holding `fq` alive (kills `closeOwner` no-wait mutant).
    _ = usleep(20_000);
    const alive_while_paused = fq.alive.load(.acquire);
    const done_while_paused = dctx.done.load(.acquire);

    // Release the paused `withOwner` section FIRST so both threads always join cleanly even on failure.
    GateHook.allow_exit.store(true, .release);
    fire_th.join();
    deinit_th.join();
    cb_b1.release();
    try std.testing.expect(alive_while_paused);
    try std.testing.expect(!done_while_paused);
    try std.testing.expect(!fq.alive.load(.acquire));
    try std.testing.expectEqual(@as(u32, 0), FakeBackend.g_residency_dead_touches.load(.acquire));

    // Part B: Now fire `cb_b2` AFTER teardown -> `evictResident` sees `OWNER_CLOSED` and skips `fq`!
    const rel_before = FakeBackend.g_buf_releases.load(.acquire);
    FakeBackend.fireCb(raw_cb2, 0);
    cb_b2.release();
    try std.testing.expectEqual(rel_before + 1, FakeBackend.g_buf_releases.load(.acquire));
    try std.testing.expectEqual(@as(u32, 0), FakeBackend.g_residency_dead_touches.load(.acquire));
}

// ── Test 49 (H7 / cores): pool core and ring core late release after close frees/poisons core ──

test "teardown r3 H7 (cores): MemPool core and ConstRingCore stay alive until last late release, then free and poison" {
    // Part A: Heap MemPool core.
    {
        FakeBackend.reset();
        const dev: qs.Device = .{ .vt = &FakeBackend.vt_with_handler, .raw = @ptrFromInt(0x1000), .info = .{ .backend = .metal }, .env = try qs.config.snapshot(), .facts = try sharedFakeFacts() };
        const stream: qs.Stream = .{ .vt = &FakeBackend.vt_with_handler, .raw = @ptrFromInt(0x2000) };
        const hc = try createQueueHc(stream);
        defer hc.destroy();

        const pool = try qs.pool.MemPool.createHeapForTest(std.testing.allocator, dev, stream, hc);
        const pb1 = try pool.acquireForGpu(4096);
        const pb2 = try pool.acquireForGpu(4096);

        // Close pool while 2 slabs are still checked out: core MUST remain alive (unpoisoned).
        pool.deinit();
        try std.testing.expect(!pool.isPoisonedForTest());

        // First late release frees `pb1` immediately (not re-pooled); core stays alive for `pb2`.
        const rel1 = FakeBackend.g_buf_releases.load(.acquire);
        pool.release(pb1);
        try std.testing.expectEqual(rel1 + 1, FakeBackend.g_buf_releases.load(.acquire));
        try std.testing.expect(!pool.isPoisonedForTest());

        // Last late release frees `pb2` and destroys + poisons the heap core!
        const rel2 = FakeBackend.g_buf_releases.load(.acquire);
        pool.release(pb2);
        try std.testing.expectEqual(rel2 + 1, FakeBackend.g_buf_releases.load(.acquire));
        try std.testing.expect(pool.isPoisonedForTest());
    }

    // Part B: Heap ConstRingCore.
    {
        FakeBackend.reset();
        const sa = quickmlx.mlx.slice_a_test;
        const dev: qs.Device = .{ .vt = &FakeBackend.vt_with_handler, .raw = @ptrFromInt(0x1000), .info = .{ .backend = .metal, .has_unified_memory = true }, .env = try qs.config.snapshot() };
        const stream: qs.Stream = .{ .vt = &FakeBackend.vt_with_handler, .raw = @ptrFromInt(0x2000) };
        const hc = try createQueueHc(stream);
        var ctx: qs.Context = .{
            .allocator = std.testing.allocator,
            .dev = dev,
            .queue = stream,
            .pipelines = qs.PipelineCache.init(std.testing.allocator),
            .wraps = qs.WrapCache.initWithVTableAndHoldContext(std.testing.allocator, &FakeBackend.vt_with_handler, hc),
            .hold_ctx = hc,
        };
        defer ctx.deinit();

        const core = sa.createConstRingCoreForTest(&ctx, 256, 8) orelse return error.TestUnexpectedResult;
        const s1 = sa.allocConstRingSlotForTest(core) orelse return error.TestUnexpectedResult;
        const s2 = sa.allocConstRingSlotForTest(core) orelse return error.TestUnexpectedResult;

        // Owner teardown evicts residency and marks `closed`, but MUST NOT free the ring buffer
        // or destroy the core while slots s1/s2 remain live!
        const rel_before_close = FakeBackend.g_buf_releases.load(.acquire);
        const rem_before_close = FakeBackend.g_residency_removes.load(.acquire);
        sa.closeConstRingCoreForTest(core, &ctx);
        try std.testing.expectEqual(rem_before_close + 1, FakeBackend.g_residency_removes.load(.acquire));
        try std.testing.expectEqual(rel_before_close, FakeBackend.g_buf_releases.load(.acquire));
        try std.testing.expect(!core.isPoisonedForTest());

        // First slot release: ring buffer and core still alive for s2.
        sa.releaseConstRingSlotForTest(core, s1);
        try std.testing.expectEqual(rel_before_close, FakeBackend.g_buf_releases.load(.acquire));
        try std.testing.expect(!core.isPoisonedForTest());

        // Last slot release: frees ring buffer AND destroys + poisons core!
        sa.releaseConstRingSlotForTest(core, s2);
        try std.testing.expectEqual(rel_before_close + 1, FakeBackend.g_buf_releases.load(.acquire));
        try std.testing.expect(core.isPoisonedForTest());
    }
}

test "runtime lifetime #777 (D1/T1): RuntimeOwner concurrent readers vs shutdown, B1 dtor deadlock-free & re-entrancy" {
    FakeBackend.reset();
    // Ensure no stale global runtime exists at entry.
    quickmlx.mlx.shutdown();
    defer quickmlx.mlx.shutdown();

    const makeHeadlessCtx = struct {
        fn build() !qs.Context {
            var dev_vt = FakeBackend.vt_with_handler;
            const DevMock = struct {
                fn devInit(_: hal.BackendConfig, out_info: *hal.DeviceInfo) Error!*anyopaque {
                    out_info.* = .{
                        .max_buffer_bytes = 64 * 1024 * 1024,
                        .recommended_working_set_bytes = 64 * 1024 * 1024,
                        .has_unified_memory = true,
                    };
                    return @ptrFromInt(0x3000);
                }
                fn devRelease(_: *anyopaque) void {}
                fn streamCreate(_: *anyopaque) Error!*anyopaque {
                    return @ptrFromInt(0x3100);
                }
                fn streamRelease(_: *anyopaque) void {}
            };
            dev_vt.deviceInitDefault = DevMock.devInit;
            dev_vt.deviceRelease = DevMock.devRelease;
            dev_vt.streamCreate = DevMock.streamCreate;
            dev_vt.streamRelease = DevMock.streamRelease;
            // Leak-free static vtable copy so Context.dev.vt stays valid across the Runtime's life.
            const S = struct {
                var vt: hal.VTable = undefined;
                var inited: bool = false;
            };
            if (!S.inited) {
                S.vt = dev_vt;
                S.inited = true;
            }
            const facts = try sharedFakeFacts();
            return qs.Context.initForTest(std.heap.c_allocator, &S.vt, facts);
        }
    }.build;

    // 1. Self-reentrancy guard: initBackend & shutdownWithGlobalRegistry refuse Busy while holding a RuntimeLease.
    {
        const rt = try quickmlx.mlx.slice_a_test.installGlobalHeadlessRuntimeForTest(try makeHeadlessCtx());
        try std.testing.expect(rt.ctx.id != 0);
        {
            const lease = quickmlx.mlx.acquireRuntimeLeaseNoWaitForTest() orelse return error.TestUnexpectedResult;
            defer lease.release();
            // Nested re-entrant lease succeeds with 0 atomics and returns same Runtime.
            const nested = quickmlx.mlx.acquireRuntimeLeaseExistingForTest() orelse return error.TestUnexpectedResult;
            defer nested.release();
            try std.testing.expectEqual(lease.rt, nested.rt);
            try std.testing.expectError(Error.Busy, quickmlx.mlx.initBackend(.metal));
            try std.testing.expectError(Error.Busy, quickmlx.mlx.shutdownWithGlobalRegistry());
        }
        quickmlx.mlx.shutdown();
        try std.testing.expect(quickmlx.mlx.acquireRuntimeLeaseNoWaitForTest() == null);
    }

    // 2. B1 deadlock proof: user `.managed_payload` dtor calling mlx_clear_cache, mlx_get_cache_memory,
    //    and mlx_synchronize during teardown completes cleanly with zero deadlock.
    {
        _ = try quickmlx.mlx.slice_a_test.installGlobalHeadlessRuntimeForTest(try makeHeadlessCtx());
        var backing: [16]f32 = @splat(1.0);
        const DtorState = struct {
            called: std.atomic.Value(u32) = .init(0),
            fn run(raw: ?*anyopaque) callconv(.c) void {
                const st: *@This() = @ptrCast(@alignCast(raw.?));
                _ = quickmlx.mlx.mlx_clear_cache();
                var cache_b: usize = 0;
                _ = quickmlx.mlx.mlx_get_cache_memory(&cache_b);
                _ = quickmlx.mlx.mlx_synchronize(.{});
                _ = st.called.fetchAdd(1, .acq_rel);
            }
        };
        var ds: DtorState = .{};
        const shape = [_]c_int{16};
        const arr = quickmlx.mlx.qsArrayFromHostMmap(&backing, &shape, 1, .float32, @ptrCast(&ds), DtorState.run);
        try std.testing.expect(arr.ctx != null);
        // Drop array: runs invokeManagedDtor inside enterNoBlockSection(); must not deadlock.
        _ = quickmlx.mlx.mlx_array_free(arr);
        try std.testing.expectEqual(@as(u32, 1), ds.called.load(.acquire));
        quickmlx.mlx.shutdown();
    }

    // 3. T1 concurrent stress: 4 reader threads hammer RuntimeOwner APIs while main cycles install/shutdown 30x.
    //    Destroyed Runtimes are poisoned with 0xDD in test builds, so any UAF traps immediately.
    {
        var stop: std.atomic.Value(bool) = .init(false);
        var reads: std.atomic.Value(u64) = .init(0);
        const Worker = struct {
            fn run(stop_f: *std.atomic.Value(bool), count: *std.atomic.Value(u64)) void {
                while (!stop_f.load(.acquire)) {
                    _ = quickmlx.mlx.mlx_clear_cache();
                    var cb: usize = 0;
                    _ = quickmlx.mlx.mlx_get_cache_memory(&cb);
                    _ = quickmlx.mlx.mlx_synchronize(.{});
                    if (quickmlx.mlx.acquireRuntimeLeaseNoWaitForTest()) |l| {
                        _ = l.rt.ctx.id;
                        l.release();
                    }
                    if (quickmlx.mlx.acquireRuntimeLeaseExistingForTest()) |l| {
                        _ = l.rt.ctx.id;
                        l.release();
                    }
                    _ = count.fetchAdd(1, .monotonic);
                }
            }
        };
        var threads: [4]std.Thread = undefined;
        for (&threads) |*th| {
            th.* = try std.Thread.spawn(.{}, Worker.run, .{ &stop, &reads });
        }
        for (0..30) |_| {
            _ = try quickmlx.mlx.slice_a_test.installGlobalHeadlessRuntimeForTest(try makeHeadlessCtx());
            std.Thread.yield() catch {};
            quickmlx.mlx.shutdown();
        }
        stop.store(true, .release);
        for (&threads) |*th| th.join();
        try std.testing.expect(reads.load(.monotonic) > 0);
    }

    // 3b. #1484: two threads work on one stream at once while both create streams. float64 runs on the host,
    //     so the values are real here and ThreadSanitizer sees the whole path.
    {
        _ = try quickmlx.mlx.slice_a_test.installGlobalHeadlessRuntimeForTest(try makeHeadlessCtx());
        defer quickmlx.mlx.shutdown();
        const m = quickmlx.mlx;
        const Worker = struct {
            fn run(s: m.mlx_stream, tls: m.mlx_stream_thread_local, seed: f64, right: *usize) void {
                for (0..100) |i| {
                    const v = seed + @as(f64, @floatFromInt(i));
                    const x = m.mlx_array_new_float64(v);
                    defer _ = m.mlx_array_free(x);
                    var y = m.mlx_array_new();
                    defer _ = m.mlx_array_free(y);
                    var z = m.mlx_array_new();
                    defer _ = m.mlx_array_free(z);
                    var own: m.mlx_stream = .{};
                    var got: f64 = 0;
                    if (m.mlx_stream_from_thread_local(&own, tls) != 0 or m.mlx_stream_new_device(m.mlx_device_new_type(.cpu, 0)).ctx == null) return;
                    if (m.mlx_add(&y, x, x, s) != 0 or m.mlx_multiply(&z, y, x, own) != 0 or m.mlx_array_item_float64(&got, z) != 0) return;
                    if (got != 2 * v * v) return;
                    right.* += 1;
                }
            }
        };
        const cpu = m.mlx_device_new_type(.cpu, 0);
        const s = m.mlx_stream_new_device(cpu);
        const tls = m.mlx_stream_thread_local_new(cpu);
        var right: [2]usize = @splat(0);
        const a = try std.Thread.spawn(.{}, Worker.run, .{ s, tls, 1, &right[0] });
        const b = std.Thread.spawn(.{}, Worker.run, .{ s, tls, 1000, &right[1] }) catch |e| {
            a.join();
            return e;
        };
        a.join();
        b.join();
        try std.testing.expectEqual([2]usize{ 100, 100 }, right);
    }
}

fn makeHeadlessCtx777() !qs.Context {
    var dev_vt = FakeBackend.vt_with_handler;
    const DevMock = struct {
        fn devInit(_: hal.BackendConfig, out_info: *hal.DeviceInfo) Error!*anyopaque {
            out_info.* = .{
                .max_buffer_bytes = 64 * 1024 * 1024,
                .has_unified_memory = true,
            };
            return @ptrFromInt(0x3000);
        }
        fn devRelease(_: *anyopaque) void {}
        fn streamCreate(_: *anyopaque) Error!*anyopaque {
            return @ptrFromInt(0x3100);
        }
        fn streamRelease(_: *anyopaque) void {}
    };
    dev_vt.deviceInitDefault = DevMock.devInit;
    dev_vt.deviceRelease = DevMock.devRelease;
    dev_vt.streamCreate = DevMock.streamCreate;
    dev_vt.streamRelease = DevMock.streamRelease;
    const S = struct {
        var vt: hal.VTable = undefined;
        var inited: bool = false;
    };
    if (!S.inited) {
        S.vt = dev_vt;
        S.inited = true;
    }
    const facts = try sharedFakeFacts();
    return qs.Context.initForTest(std.heap.c_allocator, &S.vt, facts);
}

test "runtime lifetime #777 (D2/T3+T4): NativeDirectSession & NativeGraph survive shutdown with open_cv wake and zero UAF" {
    FakeBackend.reset();
    quickmlx.mlx.shutdown();
    defer quickmlx.mlx.shutdown();

    // 1. T4a: Same-thread NativeDirectSession open across shutdown -> commitAsync fails closed
    //    with UnsupportedOperation, tls_session is unwound, and deinit() is safe with zero UAF.
    {
        _ = try quickmlx.mlx.slice_a_test.installGlobalHeadlessRuntimeForTest(try makeHeadlessCtx777());
        var ds = quickmlx.mlx.NativeDirectSession.init();
        defer ds.deinit();
        try ds.begin(null);
        try std.testing.expect(quickmlx.mlx.currentSession() != null);

        quickmlx.mlx.shutdown();

        // While stale session is still on TLS, queries return safe defaults and ops fail closed.
        try std.testing.expect(!ds.isConcurrent());
        const vals = [_]f32{ 1.0, 2.0 };
        const shape = [_]c_int{2};
        const stale_arr = quickmlx.mlx.mlx_array_new_data(&vals, &shape, 1, .float32);
        try std.testing.expect(stale_arr.ctx == null);
        try std.testing.expectError(Error.UnsupportedOperation, ds.commitAsync());
        try std.testing.expect(quickmlx.mlx.currentSession() == null);
    }

    // 2. T4b: Cross-thread open_cv wake during shutdown (B3 deadlock proof):
    //    Main opens NativeDirectSession; Thread B blocks in NativeDirectSession.begin() on open_cv;
    //    Main calls shutdown() -> Thread B wakes with UnsupportedOperation, shutdown completes cleanly!
    {
        _ = try quickmlx.mlx.slice_a_test.installGlobalHeadlessRuntimeForTest(try makeHeadlessCtx777());
        var ds = quickmlx.mlx.NativeDirectSession.init();
        defer ds.deinit();
        try ds.begin(null);

        const Waiter = struct {
            entered: std.atomic.Value(bool) = .init(false),
            err_got: ?Error = null,
            fn run(self: *@This()) void {
                self.entered.store(true, .release);
                var ds2 = quickmlx.mlx.NativeDirectSession.init();
                defer ds2.deinit();
                ds2.begin(null) catch |e| {
                    self.err_got = e;
                    return;
                };
                _ = ds2.commitAsync() catch {};
            }
        };
        var w: Waiter = .{};
        var th = try std.Thread.spawn(.{}, Waiter.run, .{&w});
        while (!w.entered.load(.acquire)) std.Thread.yield() catch {};
        // Give Thread B a brief moment to enter `openExternalLocked` -> `open_cv`.
        var k: usize = 0;
        while (k < 200) : (k += 1) std.Thread.yield() catch {};

        quickmlx.mlx.shutdown();
        th.join();
        // Either Thread B observed `shutting_down` inside `open_cv` (UnsupportedOperation) or
        // raced `acquireOrInit` after teardown (which legitimately re-initializes the global
        // runtime on Metal hosts). Tear down any recreated global runtime before Part 3.
        if (w.err_got) |e| {
            try std.testing.expect(e == Error.UnsupportedOperation or e == Error.BackendUnavailable or e == Error.NoMetalDevice);
        }
        ds.deinit();
        quickmlx.mlx.shutdown();
        try std.testing.expect(quickmlx.mlx.currentSession() == null);
        try std.testing.expect(quickmlx.mlx.runtimeDeviceForTest() == null);
    }

    // 2b. Deterministic losing-order regression: main completes shutdown() before Thread B
    //     calls NativeDirectSession.begin(), so on Metal hosts Thread B lazily creates a fresh
    //     global runtime via acquireOrInit(). Post-join shutdown() must leave g_rt_owner.rt == null
    //     so Part 3's installGlobalHeadlessRuntimeForTest never hits the non-null assert.
    {
        _ = try quickmlx.mlx.slice_a_test.installGlobalHeadlessRuntimeForTest(try makeHeadlessCtx777());
        var ds = quickmlx.mlx.NativeDirectSession.init();
        defer ds.deinit();
        try ds.begin(null);

        const LosingWaiter = struct {
            ready: std.atomic.Value(bool) = .init(false),
            go: std.atomic.Value(bool) = .init(false),
            err_got: ?Error = null,
            fn run(self: *@This()) void {
                self.ready.store(true, .release);
                while (!self.go.load(.acquire)) std.Thread.yield() catch {};
                var ds2 = quickmlx.mlx.NativeDirectSession.init();
                defer ds2.deinit();
                ds2.begin(null) catch |e| {
                    self.err_got = e;
                    return;
                };
                _ = ds2.commitAsync() catch {};
            }
        };
        var lw: LosingWaiter = .{};
        var th = try std.Thread.spawn(.{}, LosingWaiter.run, .{&lw});
        while (!lw.ready.load(.acquire)) std.Thread.yield() catch {};

        quickmlx.mlx.shutdown();
        lw.go.store(true, .release);
        th.join();
        if (lw.err_got) |e| {
            try std.testing.expect(e == Error.BackendUnavailable or e == Error.NoMetalDevice);
        }
        ds.deinit();
        quickmlx.mlx.shutdown();
        try std.testing.expect(quickmlx.mlx.currentSession() == null);
        try std.testing.expect(quickmlx.mlx.runtimeDeviceForTest() == null);
    }

    // 3. T3: NativeGraph open capture across shutdown -> finalizeCapture pops tls_session,
    //    cleans up CaptureState with zero leak, and returns UnsupportedOperation cleanly.
    {
        _ = try quickmlx.mlx.slice_a_test.installGlobalHeadlessRuntimeForTest(try makeHeadlessCtx777());
        var ng = quickmlx.mlx.NativeGraph.init(std.testing.allocator);
        defer ng.deinit();
        try ng.beginCapture(64 * 1024, 16 * 1024);
        try std.testing.expect(quickmlx.mlx.currentSession() != null);

        quickmlx.mlx.shutdown();

        try std.testing.expectError(Error.UnsupportedOperation, ng.finalizeCapture(&.{}));
        try std.testing.expect(quickmlx.mlx.currentSession() == null);
    }
}

test "residency #777 D3: wrapBorrowedTensor, fromArenaTensor, and const_arena retain owner holds and enforce immutability" {
    quickmlx.mlx.shutdown();
    defer quickmlx.mlx.shutdown();
    FakeBackend.reset();
    const th = try FakeBackend.startWorker();
    defer FakeBackend.stopWorker(th);

    var ctx = try makeHeadlessCtx777();
    defer ctx.deinit();

    // 1. wrapBorrowedTensor fails closed when t.owner == null.
    {
        const raw_t = try qs.Tensor.initContiguous(@ptrFromInt(0x9000), 0, null, &.{4}, .float32);
        try std.testing.expectError(Error.UnsupportedOperation, quickmlx.mlx.wrapBorrowedTensor(raw_t));
    }

    // 2. wrapBorrowedTensor retains owner hold across source Arena.deinit() and refuses custom writes.
    {
        var arena = try ctx.createArena(4096);
        const t = try arena.allocTensor(&.{8}, .float32);
        const owner = t.owner.?;
        const base_refs = owner.refCount();
        const arr = try quickmlx.mlx.wrapBorrowedTensor(t);
        try std.testing.expectEqual(base_refs + 1, owner.refCount());

        // Read-only borrowed tensor must be refused for custom writes (`ImmutableBuffer`).
        try std.testing.expectError(Error.ImmutableBuffer, quickmlx.mlx.validateCustomWriteInputsForTest(&.{arr}, 0b0001, false));

        // Dropping the source Arena while `arr` lives must keep `ArenaCore` alive until `mlx_array_free`.
        const rel_before = FakeBackend.g_buf_releases.load(.acquire);
        arena.deinit();
        try std.testing.expectEqual(rel_before, FakeBackend.g_buf_releases.load(.acquire));
        try std.testing.expectEqual(@as(u32, 1), owner.refCount());

        _ = quickmlx.mlx.mlx_array_free(arr);
        try std.testing.expectEqual(rel_before + 1, FakeBackend.g_buf_releases.load(.acquire));
    }

    // 3. fromArenaTensor retains owner hold across Arena.deinit() and permits custom writes (read_only = false).
    {
        var arena = try ctx.createArena(4096);
        const t = try arena.allocTensor(&.{8}, .float32);
        const owner = t.owner.?;
        const arr = try quickmlx.mlx.fromArenaTensor(t);
        try std.testing.expectEqual(@as(u32, 2), owner.refCount());

        // Mutable borrowed arena tensor is allowed for custom writes.
        try quickmlx.mlx.validateCustomWriteInputsForTest(&.{arr}, 0b0001, false);

        const rel_before = FakeBackend.g_buf_releases.load(.acquire);
        arena.deinit();
        try std.testing.expectEqual(rel_before, FakeBackend.g_buf_releases.load(.acquire));
        try std.testing.expectEqual(@as(u32, 1), owner.refCount());

        _ = quickmlx.mlx.mlx_array_free(arr);
        try std.testing.expectEqual(rel_before + 1, FakeBackend.g_buf_releases.load(.acquire));
    }

    // 4. Capture `const_arena` constant retains `const_arena.ownerHold()` across `abortCapture()`.
    {
        _ = try quickmlx.mlx.slice_a_test.installGlobalHeadlessRuntimeForTest(try makeHeadlessCtx777());
        var ng = quickmlx.mlx.NativeGraph.init(std.testing.allocator);
        defer ng.deinit();
        try ng.beginCapture(64 * 1024, 16 * 1024);

        const vals = [_]f32{ 1.5, 2.5, 3.5, 4.5 };
        const shape = [_]c_int{4};
        const c_arr = quickmlx.mlx.mlx_array_new_data(&vals, &shape, 1, .float32);
        try std.testing.expect(c_arr.ctx != null);
        const ct = quickmlx.mlx.arrayTensorForTest(c_arr).?;
        const c_owner = ct.owner.?;
        try std.testing.expectEqual(@as(u32, 2), c_owner.refCount());
        // `const_arena` constants are immutable (`read_only = true`).
        try std.testing.expectError(Error.ImmutableBuffer, quickmlx.mlx.validateCustomWriteInputsForTest(&.{c_arr}, 0b0001, false));

        const rel_before = FakeBackend.g_buf_releases.load(.acquire);
        ng.abortCapture();
        // `cap_arena` (1 buf) released by `abortCapture`, while `const_arena` stays alive for `c_arr`!
        try std.testing.expectEqual(rel_before + 1, FakeBackend.g_buf_releases.load(.acquire));
        try std.testing.expectEqual(@as(u32, 1), c_owner.refCount());

        _ = quickmlx.mlx.mlx_array_free(c_arr);
        try std.testing.expectEqual(rel_before + 2, FakeBackend.g_buf_releases.load(.acquire));
    }
}

test "residency #777 D4/T6: custom ActiveSession isolation without RuntimeOwner init and 0-byte managed_payload safety" {
    quickmlx.mlx.shutdown();
    defer quickmlx.mlx.shutdown();
    FakeBackend.reset();
    const th = try FakeBackend.startWorker();
    defer FakeBackend.stopWorker(th);

    // Ensure global RuntimeOwner is strictly uninitialized before entering the custom session.
    try std.testing.expect(quickmlx.mlx.runtimeDeviceForTest() == null);

    var ctx = try makeHeadlessCtx777();
    defer ctx.deinit();
    var dummy_enc: qs.Encoder = .{ .vt = ctx.dev.vt, .raw = null };
    var sess: quickmlx.mlx.ActiveSession = .{
        .ctx = &ctx,
        .arena = null,
        .enc = &dummy_enc,
        .record_only = false,
        .owner_rt_id = 0,
    };
    const prev = quickmlx.mlx.beginSession(&sess);
    defer quickmlx.mlx.endSession(prev);

    // 1. Custom ActiveSession (sess.arena == null) allocates standalone buffers across all 3 size
    //    tiers (<= 256B, <= 4KiB, >= 64KiB) WITHOUT ever initializing RuntimeOwner!
    {
        const tiny_vals = [_]f32{ 1.0, 2.0, 3.0, 4.0 };
        const tiny_sh = [_]c_int{4};
        const a_tiny = quickmlx.mlx.mlx_array_new_data(&tiny_vals, &tiny_sh, 1, .float32);
        try std.testing.expect(a_tiny.ctx != null);
        defer _ = quickmlx.mlx.mlx_array_free(a_tiny);

        const med_vals = try std.testing.allocator.alloc(f32, 256);
        defer std.testing.allocator.free(med_vals);
        @memset(med_vals, 2.0);
        const med_sh = [_]c_int{256};
        const a_med = quickmlx.mlx.mlx_array_new_data(med_vals.ptr, &med_sh, 1, .float32);
        try std.testing.expect(a_med.ctx != null);
        defer _ = quickmlx.mlx.mlx_array_free(a_med);

        const big_vals = try std.testing.allocator.alloc(f32, 20000);
        defer std.testing.allocator.free(big_vals);
        @memset(big_vals, 3.0);
        const big_sh = [_]c_int{20000};
        const a_big = quickmlx.mlx.mlx_array_new_data(big_vals.ptr, &big_sh, 1, .float32);
        try std.testing.expect(a_big.ctx != null);
        defer _ = quickmlx.mlx.mlx_array_free(a_big);

        // Device queries and array_eval stay isolated on `sess.ctx`.
        try std.testing.expectEqual(@as(usize, 64 * 1024 * 1024), quickmlx.mlx.maxBufferLength());
        try std.testing.expectEqual(@as(c_int, 0), quickmlx.mlx.mlx_array_eval(a_tiny));
        try std.testing.expect(quickmlx.mlx.runtimeDeviceForTest() == null);
    }

    // 2. 0-byte mlx_array_new_data_managed_payload: succeeds with data == null and non-null sentinel,
    //    skips wrapHostRange (mtlBuf == null, 0 buffer releases), calls dtor(payload) once on free,
    //    and rejects negative shape dims.
    {
        const Dtor = struct {
            var calls: std.atomic.Value(u32) = .init(0);
            fn run(p: ?*anyopaque) callconv(.c) void {
                if (p != null) _ = calls.fetchAdd(1, .acq_rel);
            }
        };
        Dtor.calls.store(0, .release);
        var sentinel_payload: u8 = 0x5A;

        // Negative dim must be refused.
        const bad_sh = [_]c_int{ -1, 4 };
        const bad_arr = quickmlx.mlx.mlx_array_new_data_managed_payload(null, &bad_sh, 2, .float32, &sentinel_payload, Dtor.run);
        try std.testing.expect(bad_arr.ctx == null);

        // 0-byte with data == null, plus 0-element views (reshape / broadcast_to).
        const zero_sh = [_]c_int{ 0, 4 };
        const rel_before = FakeBackend.g_buf_releases.load(.acquire);
        const z_null = quickmlx.mlx.mlx_array_new_data_managed_payload(null, &zero_sh, 2, .float32, &sentinel_payload, Dtor.run);
        try std.testing.expect(z_null.ctx != null);
        try std.testing.expectEqual(@as(usize, 0), quickmlx.mlx.mlx_array_nbytes(z_null));
        try std.testing.expect(quickmlx.mlx.arrayTensorForTest(z_null).?.mtlBuf() == null);
        {
            const cpu_s = quickmlx.mlx.mlx_default_cpu_stream_new();
            defer _ = quickmlx.mlx.mlx_stream_free(cpu_s);
            var z_view = quickmlx.mlx.mlx_array_new();
            defer _ = quickmlx.mlx.mlx_array_free(z_view);
            try std.testing.expectEqual(@as(c_int, 0), quickmlx.mlx.mlx_reshape(&z_view, z_null, &[_]c_int{0}, 1, cpu_s));
            try std.testing.expectEqual(@as(usize, 0), quickmlx.mlx.mlx_array_size(z_view));
            var z_bc = quickmlx.mlx.mlx_array_new();
            defer _ = quickmlx.mlx.mlx_array_free(z_bc);
            try std.testing.expectEqual(@as(c_int, 0), quickmlx.mlx.mlx_broadcast_to(&z_bc, z_null, &[_]c_int{ 2, 0, 4 }, 3, cpu_s));
            try std.testing.expectEqual(@as(usize, 0), quickmlx.mlx.mlx_array_size(z_bc));
        }
        _ = quickmlx.mlx.mlx_array_free(z_null);
        try std.testing.expectEqual(@as(u32, 1), Dtor.calls.load(.acquire));
        try std.testing.expectEqual(rel_before, FakeBackend.g_buf_releases.load(.acquire));

        // 0-byte with non-null sentinel pointer (must NOT call wrapHostRange on unmapped address!).
        const z_sent = quickmlx.mlx.mlx_array_new_data_managed_payload(@ptrFromInt(0x100), &zero_sh, 2, .float32, &sentinel_payload, Dtor.run);
        try std.testing.expect(z_sent.ctx != null);
        try std.testing.expect(quickmlx.mlx.arrayTensorForTest(z_sent).?.mtlBuf() == null);
        _ = quickmlx.mlx.mlx_array_free(z_sent);
        try std.testing.expectEqual(@as(u32, 2), Dtor.calls.load(.acquire));
        try std.testing.expectEqual(rel_before, FakeBackend.g_buf_releases.load(.acquire));

        // 0-byte qsArrayFromHostMmap with data == null also succeeds and runs dtor.
        const z_mmap = quickmlx.mlx.qsArrayFromHostMmap(null, &zero_sh, 2, .float32, &sentinel_payload, Dtor.run);
        try std.testing.expect(z_mmap.ctx != null);
        _ = quickmlx.mlx.mlx_array_free(z_mmap);
        try std.testing.expectEqual(@as(u32, 3), Dtor.calls.load(.acquire));
    }

    // Confirm global RuntimeOwner was NEVER touched during the entire custom session!
    try std.testing.expect(quickmlx.mlx.runtimeDeviceForTest() == null);
}

/// Limit of the hang detectors below. It only turns a deadlock into a failure, so it is far above
/// the slowest run (ThreadSanitizer on a shared CI machine) and says nothing about speed.
const HANG_LIMIT_S = 30;

fn runBounded(comptime func: anytype, args: anytype) !void {
    const State = struct {
        done: std.atomic.Value(bool) = .init(false),
        ok: bool = false,
        args: @TypeOf(args),
        fn entry(raw: ?*anyopaque) callconv(.c) ?*anyopaque {
            const self: *@This() = @ptrCast(@alignCast(raw.?));
            self.ok = @call(.auto, func, self.args);
            self.done.store(true, .release);
            return null;
        }
    };
    var st: State = .{ .args = args };
    var th: std.c.pthread_t = undefined;
    if (pthread_create(&th, null, State.entry, &st) != 0) return error.OutOfMemory;
    var i: usize = 0;
    while (i < HANG_LIMIT_S * 100 and !st.done.load(.acquire)) : (i += 1) {
        _ = usleep(10_000);
    }
    if (!st.done.load(.acquire)) {
        // Unblock any thread stalled in ActiveStream.open_cv so it joins cleanly without leaking.
        quickmlx.mlx.shutdown();
        _ = pthread_join(th, null);
        return error.TestTimedOut;
    }
    _ = pthread_join(th, null);
    if (!st.ok) return error.TestUnexpectedResult;
}

test "residency #1317 D1: runtime-1 array write epochs return at once in eval/host-read on runtime 2 (time-limited)" {
    FakeBackend.reset();
    quickmlx.mlx.shutdown();
    const th = try FakeBackend.startWorker();
    defer FakeBackend.stopWorker(th);
    defer quickmlx.mlx.shutdown();

    const sa = quickmlx.mlx.slice_a_test;
    const rt1 = try sa.installGlobalHeadlessRuntimeForTest(try makeHeadlessCtx777());
    const vals = [_]f32{ 1.0, 2.0, 3.0, 4.0 };
    const shape = [_]c_int{4};
    const arr = quickmlx.mlx.mlx_array_new_data(&vals, &shape, 1, .float32);
    try std.testing.expect(arr.ctx != null);
    defer _ = quickmlx.mlx.mlx_array_free(arr);

    // Run 3 epochs on runtime 1, mark arr written at epoch 3, and drain.
    for (0..3) |_| {
        _ = try sa.runtimeOpenStream0Unflushed(rt1);
        try sa.runtimeMarkWrittenOpenStream0(rt1, arr);
        try sa.runtimeFlushStream0(rt1);
    }
    try sa.runtimeSyncAll(rt1);

    // Control on runtime 1: eval and host read return immediately.
    try std.testing.expectEqual(@as(c_int, 0), quickmlx.mlx.mlx_array_eval(arr));
    try std.testing.expect(quickmlx.mlx.mlx_array_data_float32(arr) != null);

    // Shutdown runtime 1 and install runtime 2 (starts at epoch 0).
    quickmlx.mlx.shutdown();
    const rt2 = try sa.installGlobalHeadlessRuntimeForTest(try makeHeadlessCtx777());

    const Ops = struct {
        fn evalOne(a: quickmlx.mlx.mlx_array) bool {
            return quickmlx.mlx.mlx_array_eval(a) == 0;
        }
        fn evalVec(a: quickmlx.mlx.mlx_array) bool {
            const v = quickmlx.mlx.mlx_vector_array_new_value(a);
            defer _ = quickmlx.mlx.mlx_vector_array_free(v);
            return quickmlx.mlx.mlx_eval(v) == 0;
        }
        fn hostRead(a: quickmlx.mlx.mlx_array) bool {
            const p = quickmlx.mlx.mlx_array_data_float32(a) orelse return false;
            return p[0] == 1.0 and p[3] == 4.0;
        }
        fn evalMixedVec(a1: quickmlx.mlx.mlx_array, a2: quickmlx.mlx.mlx_array) bool {
            const arrs = [_]quickmlx.mlx.mlx_array{ a1, a2 };
            const v = quickmlx.mlx.mlx_vector_array_new_data(&arrs, 2);
            defer _ = quickmlx.mlx.mlx_vector_array_free(v);
            return quickmlx.mlx.mlx_eval(v) == 0;
        }
    };

    try runBounded(Ops.evalOne, .{arr});
    try runBounded(Ops.evalVec, .{arr});
    try runBounded(Ops.hostRead, .{arr});

    // Mixed vector: runtime-1 array (epoch 3) + runtime-2 array (open epoch 1) must flush & wait for rt2 epoch 1.
    const arr2 = quickmlx.mlx.mlx_array_new_data(&vals, &shape, 1, .float32);
    try std.testing.expect(arr2.ctx != null);
    defer _ = quickmlx.mlx.mlx_array_free(arr2);
    _ = try sa.runtimeOpenStream0Unflushed(rt2);
    try sa.runtimeMarkWrittenOpenStream0(rt2, arr2);
    try std.testing.expectEqual(@as(u64, 0), quickmlx.mlx.streamSubmittedEpochForTest());
    try runBounded(Ops.evalMixedVec, .{ arr, arr2 });
    try std.testing.expectEqual(@as(u64, 1), quickmlx.mlx.streamSubmittedEpochForTest());

    // Advance runtime 2 to epoch 2, then abort epoch 3 (same seq=3 as runtime 1's healthy `arr`):
    // runtime 2's faulted epoch 3 must NOT fail eval/read of runtime 1's healthy `(rt1, 3)` array.
    _ = try sa.runtimeOpenAndFlushStream0(rt2);
    try sa.runtimeSyncAll(rt2);
    {
        var ds_abort = quickmlx.mlx.NativeDirectSession.init();
        defer ds_abort.deinit();
        try ds_abort.begin(null);
        // Scope exits without commit -> aborts runtime 2 epoch 3 (marked failed on rt2).
    }
    try runBounded(Ops.evalOne, .{arr});
    try runBounded(Ops.hostRead, .{arr});
}

test "residency #1317 D2: mlx_async_eval on runtime-1 array does not spuriously flush runtime-2 open CB (time-limited)" {
    FakeBackend.reset();
    quickmlx.mlx.shutdown();
    const th = try FakeBackend.startWorker();
    defer FakeBackend.stopWorker(th);
    defer quickmlx.mlx.shutdown();

    const sa = quickmlx.mlx.slice_a_test;
    const rt1 = try sa.installGlobalHeadlessRuntimeForTest(try makeHeadlessCtx777());
    const vals = [_]f32{ 5.0, 6.0 };
    const shape = [_]c_int{2};
    const arr = quickmlx.mlx.mlx_array_new_data(&vals, &shape, 1, .float32);
    try std.testing.expect(arr.ctx != null);
    defer _ = quickmlx.mlx.mlx_array_free(arr);

    for (0..3) |_| {
        _ = try sa.runtimeOpenStream0Unflushed(rt1);
        try sa.runtimeMarkWrittenOpenStream0(rt1, arr);
        try sa.runtimeFlushStream0(rt1);
    }
    try sa.runtimeSyncAll(rt1);

    quickmlx.mlx.shutdown();
    const rt2 = try sa.installGlobalHeadlessRuntimeForTest(try makeHeadlessCtx777());
    // Open an eager CB on runtime 2 (epoch 1) without flushing it.
    _ = try sa.runtimeOpenStream0Unflushed(rt2);
    try std.testing.expectEqual(@as(u64, 0), quickmlx.mlx.streamSubmittedEpochForTest());

    const Op = struct {
        fn run(a: quickmlx.mlx.mlx_array) bool {
            const v = quickmlx.mlx.mlx_vector_array_new_value(a);
            defer _ = quickmlx.mlx.mlx_vector_array_free(v);
            return quickmlx.mlx.mlx_async_eval(v) == 0;
        }
    };
    try runBounded(Op.run, .{arr});
    // Dead runtime-1 epoch 3 must NOT flush runtime 2's open epoch 1!
    try std.testing.expectEqual(@as(u64, 0), quickmlx.mlx.streamSubmittedEpochForTest());
}

test "residency #1317 D3: runtime-1 array is available after shutdown and on runtime 2 (time-limited)" {
    FakeBackend.reset();
    quickmlx.mlx.shutdown();
    const th = try FakeBackend.startWorker();
    defer FakeBackend.stopWorker(th);
    defer quickmlx.mlx.shutdown();

    const sa = quickmlx.mlx.slice_a_test;
    const rt1 = try sa.installGlobalHeadlessRuntimeForTest(try makeHeadlessCtx777());
    const vals = [_]f32{ 7.0, 8.0 };
    const shape = [_]c_int{2};
    const arr = quickmlx.mlx.mlx_array_new_data(&vals, &shape, 1, .float32);
    try std.testing.expect(arr.ctx != null);
    defer _ = quickmlx.mlx.mlx_array_free(arr);

    for (0..3) |_| {
        _ = try sa.runtimeOpenStream0Unflushed(rt1);
        try sa.runtimeMarkWrittenOpenStream0(rt1, arr);
        try sa.runtimeFlushStream0(rt1);
    }
    try sa.runtimeSyncAll(rt1);
    try std.testing.expect(quickmlx.mlx.arrayIsAvailable(arr));
    try std.testing.expect(quickmlx.mlx.arrayWritesTerminalForTest(arr));

    // After shutdown (no runtime): shutdown drained runtime 1, so array is already available.
    quickmlx.mlx.shutdown();
    try std.testing.expect(quickmlx.mlx.arrayIsAvailable(arr));

    // On runtime 2 (at epoch 0): dead runtime-1 epoch counts as finished.
    _ = try sa.installGlobalHeadlessRuntimeForTest(try makeHeadlessCtx777());
    try std.testing.expect(quickmlx.mlx.arrayIsAvailable(arr));
    try std.testing.expect(quickmlx.mlx.arrayWritesTerminalForTest(arr));
}

test "residency #1317 D4: drained runtime-1 array does not poison record_only capture on runtime 2 (time-limited)" {
    FakeBackend.reset();
    quickmlx.mlx.shutdown();
    const th = try FakeBackend.startWorker();
    defer FakeBackend.stopWorker(th);
    defer quickmlx.mlx.shutdown();

    const sa = quickmlx.mlx.slice_a_test;
    const rt1 = try sa.installGlobalHeadlessRuntimeForTest(try makeHeadlessCtx777());
    const vals = [_]f32{ 9.0, 10.0 };
    const shape = [_]c_int{2};
    const arr = quickmlx.mlx.mlx_array_new_data(&vals, &shape, 1, .float32);
    try std.testing.expect(arr.ctx != null);
    defer _ = quickmlx.mlx.mlx_array_free(arr);

    for (0..3) |_| {
        _ = try sa.runtimeOpenStream0Unflushed(rt1);
        try sa.runtimeMarkWrittenOpenStream0(rt1, arr);
        try sa.runtimeFlushStream0(rt1);
    }
    try sa.runtimeSyncAll(rt1);

    quickmlx.mlx.shutdown();
    const rt2 = try sa.installGlobalHeadlessRuntimeForTest(try makeHeadlessCtx777());
    // Prepare a second array with an unflushed pending write in the LIVE runtime 2 BEFORE
    // entering the record_only session (so allocation itself does not flip `non_recordable`).
    const arr2 = quickmlx.mlx.mlx_array_new_data(&vals, &shape, 1, .float32);
    try std.testing.expect(arr2.ctx != null);
    defer _ = quickmlx.mlx.mlx_array_free(arr2);
    _ = try sa.runtimeOpenStream0Unflushed(rt2);
    try sa.runtimeMarkWrittenOpenStream0(rt2, arr2);

    const ctx2 = try quickmlx.mlx.getContext();
    var rec_graph = qs.ReplayGraph.init(std.testing.allocator);
    defer rec_graph.deinit();
    var rec_enc: qs.Encoder = .{ .vt = ctx2.dev.vt, .raw = null };
    try rec_enc.attachRecorder(&rec_graph);
    var sess: quickmlx.mlx.ActiveSession = .{
        .ctx = ctx2,
        .enc = &rec_enc,
        .record_only = true,
        .owner_rt_id = sa.runtimeContextId(rt2),
    };
    const prev = quickmlx.mlx.beginSession(&sess);
    defer quickmlx.mlx.endSession(prev);

    // Host read of a drained runtime-1 array during capture on runtime 2 must stay recordable.
    const p = quickmlx.mlx.mlx_array_data_float32(arr);
    try std.testing.expect(p != null);
    try std.testing.expect(!sess.non_recordable);

    // Conservative direction (#1332 review): a pending write in the LIVE runtime 2 MUST mark
    // the record_only capture non_recordable so capture never bakes an unwritten GPU buffer.
    const p2 = quickmlx.mlx.mlx_array_data_float32(arr2);
    try std.testing.expect(p2 != null);
    try std.testing.expect(sess.non_recordable);
}

test "residency #1317 D5: in-place write on runtime 2 epoch 1 overrides runtime 1 epoch 5 (time-limited)" {
    FakeBackend.reset();
    quickmlx.mlx.shutdown();
    const th = try FakeBackend.startWorker();
    defer FakeBackend.stopWorker(th);
    defer quickmlx.mlx.shutdown();

    const sa = quickmlx.mlx.slice_a_test;
    const rt1 = try sa.installGlobalHeadlessRuntimeForTest(try makeHeadlessCtx777());
    const vals = [_]f32{ 11.0, 12.0 };
    const shape = [_]c_int{2};
    const arr = quickmlx.mlx.mlx_array_new_data(&vals, &shape, 1, .float32);
    try std.testing.expect(arr.ctx != null);
    defer _ = quickmlx.mlx.mlx_array_free(arr);

    for (0..5) |_| {
        _ = try sa.runtimeOpenStream0Unflushed(rt1);
        try sa.runtimeMarkWrittenOpenStream0(rt1, arr);
        try sa.runtimeFlushStream0(rt1);
    }
    try sa.runtimeSyncAll(rt1);

    quickmlx.mlx.shutdown();
    const rt2 = try sa.installGlobalHeadlessRuntimeForTest(try makeHeadlessCtx777());
    // Runtime 2 opens epoch 1 and writes to the surviving runtime-1 array.
    _ = try sa.runtimeOpenStream0Unflushed(rt2);
    try sa.runtimeMarkWrittenOpenStream0(rt2, arr);
    try std.testing.expectEqual(@as(u64, 0), quickmlx.mlx.streamSubmittedEpochForTest());

    const Op = struct {
        fn evalOne(a: quickmlx.mlx.mlx_array) bool {
            return quickmlx.mlx.mlx_array_eval(a) == 0;
        }
    };
    // Must flush & wait for runtime 2's epoch 1 (NOT hang waiting for epoch 5, and NOT skip epoch 1!).
    try runBounded(Op.evalOne, .{arr});
    try std.testing.expectEqual(@as(u64, 1), quickmlx.mlx.streamSubmittedEpochForTest());
}

test "residency #1317 D6: noteBindLocked counts runtime-1 array at matching epoch number on runtime 2 (time-limited)" {
    FakeBackend.reset();
    quickmlx.mlx.shutdown();
    const th = try FakeBackend.startWorker();
    defer FakeBackend.stopWorker(th);
    defer quickmlx.mlx.shutdown();

    const sa = quickmlx.mlx.slice_a_test;
    const rt1 = try sa.installGlobalHeadlessRuntimeForTest(try makeHeadlessCtx777());
    sa.runtimeSetMlxFlushRuleForTest(rt1);
    const vals: [16]f32 = @splat(1.0);
    const shape = [_]c_int{16};
    const arr = quickmlx.mlx.mlx_array_new_data(&vals, &shape, 1, .float32);
    try std.testing.expect(arr.ctx != null);
    defer _ = quickmlx.mlx.mlx_array_free(arr);

    // Runtime 1 epoch 1 binds arr -> stamps use_epochs[0] = (rt1, 1).
    _ = try sa.runtimeOpenStream0Unflushed(rt1);
    const elems1 = try sa.runtimeNoteBindAndMarkUsedOpenStream0(rt1, arr);
    try std.testing.expectEqual(@as(u64, 16), elems1);
    try sa.runtimeFlushStream0(rt1);
    try sa.runtimeSyncAll(rt1);

    quickmlx.mlx.shutdown();
    const rt2 = try sa.installGlobalHeadlessRuntimeForTest(try makeHeadlessCtx777());
    sa.runtimeSetMlxFlushRuleForTest(rt2);
    // Runtime 2 epoch 1 binds the same arr -> must NOT collide with runtime 1's epoch 1!
    _ = try sa.runtimeOpenStream0Unflushed(rt2);
    const elems2 = try sa.runtimeNoteBindAndMarkUsedOpenStream0(rt2, arr);
    try std.testing.expectEqual(@as(u64, 16), elems2);
    // Binding a second time in the SAME runtime 2 epoch 1 deduplicates (stays 16).
    const elems2_dup = try sa.runtimeNoteBindAndMarkUsedOpenStream0(rt2, arr);
    try std.testing.expectEqual(@as(u64, 16), elems2_dup);
}

test "residency #1667: the commit rule counts an array's data_size, as stock's set_input_array does (time-limited)" {
    FakeBackend.reset();
    quickmlx.mlx.shutdown();
    const th = try FakeBackend.startWorker();
    defer FakeBackend.stopWorker(th);
    defer quickmlx.mlx.shutdown();

    const m = quickmlx.mlx;
    const sa = m.slice_a_test;
    const rt = try sa.installGlobalHeadlessRuntimeForTest(try makeHeadlessCtx777());
    sa.runtimeSetMlxFlushRuleForTest(rt);
    const s = m.mlx_default_gpu_stream_new();
    const vals: [32]f32 = @splat(1.0);

    // A KV cache of 4 heads with room for 8 rows, 5 in use: rows 0..5 of each head reach from element 0 to 3 * 8 + 4.
    const kv = m.mlx_array_new_data(&vals, &[_]c_int{ 4, 8 }, 2, .float32);
    defer _ = m.mlx_array_free(kv);
    var used = m.mlx_array_new();
    defer _ = m.mlx_array_free(used);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_slice(&used, kv, &[_]c_int{ 0, 0 }, 2, &[_]c_int{ 4, 5 }, 2, &[_]c_int{ 1, 1 }, 2, s));
    try std.testing.expectEqual(@as(usize, 20), m.mlx_array_size(used));

    // One element broadcast to 64.
    const one = m.mlx_array_new_data(&vals, &[_]c_int{1}, 1, .float32);
    defer _ = m.mlx_array_free(one);
    var wide = m.mlx_array_new();
    defer _ = m.mlx_array_free(wide);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_broadcast_to(&wide, one, &[_]c_int{ 4, 16 }, 2, s));
    try std.testing.expectEqual(@as(usize, 64), m.mlx_array_size(wide));

    _ = try sa.runtimeOpenStream0Unflushed(rt);
    try std.testing.expectEqual(@as(u64, 29), try sa.runtimeNoteBindAndMarkUsedOpenStream0(rt, used));
    // The whole cache is the same buffer: the first array bound counts for it.
    try std.testing.expectEqual(@as(u64, 29), try sa.runtimeNoteBindAndMarkUsedOpenStream0(rt, kv));
    try std.testing.expectEqual(@as(u64, 30), try sa.runtimeNoteBindAndMarkUsedOpenStream0(rt, wide));
}

test "residency #2343: a writable host view waits for the GPU work that uses the array and never refuses (time-limited)" {
    FakeBackend.reset();
    quickmlx.mlx.shutdown();
    const th = try FakeBackend.startWorker();
    defer FakeBackend.stopWorker(th);
    defer quickmlx.mlx.shutdown();
    defer FakeBackend.g_handler_status.store(0, .release);

    const m = quickmlx.mlx;
    const sa = m.slice_a_test;
    const rt = try sa.installGlobalHeadlessRuntimeForTest(try makeHeadlessCtx777());
    const vals = [_]f32{ 3.0, 4.0 };
    const arr = m.mlx_array_new_data(&vals, &[_]c_int{2}, 1, .float32);
    try std.testing.expect(arr.ctx != null);
    defer _ = m.mlx_array_free(arr);

    const View = struct {
        arr: m.mlx_array,
        done: std.atomic.Value(bool) = .init(false),
        ok: bool = false,
        fn read(a: m.mlx_array) bool {
            const p: [*]const f32 = @ptrCast(@alignCast(m.mlx_array_data_raw(a) orelse return false));
            return p[0] == 3.0 and p[1] == 4.0;
        }
        fn run(self: *@This()) void {
            self.ok = read(self.arr);
            self.done.store(true, .release);
        }
    };
    const endsWithin = struct {
        fn f(done: *const std.atomic.Value(bool), ms: usize) bool {
            var i: usize = 0;
            while (i < ms and !done.load(.acquire)) : (i += 1) _ = usleep(1_000);
            return done.load(.acquire);
        }
    }.f;
    // A view that must wait cannot end in this time, however slow the machine is. One that does not wait has time to end.
    const NO_WAIT_MS = 50;

    // 1. The view waits for epoch 1. Meanwhile another thread encodes epoch 2, which reads the array too and stays open.
    {
        const Encode = struct {
            rt: *sa.TestRuntime,
            arr: m.mlx_array,
            done: std.atomic.Value(bool) = .init(false),
            epoch: Error!u64 = 0,
            fn encode(self: *@This()) Error!u64 {
                const ep = try sa.runtimeOpenStream0Unflushed(self.rt);
                try sa.runtimeUseOpenStream0(self.rt, self.arr);
                return ep;
            }
            fn run(self: *@This()) void {
                self.epoch = self.encode();
                self.done.store(true, .release);
            }
        };
        FakeBackend.pauseWorker();
        defer FakeBackend.resumeWorker();
        _ = try sa.runtimeOpenStream0Unflushed(rt);
        try sa.runtimeUseOpenStream0(rt, arr);
        var view: View = .{ .arr = arr };
        var encode: Encode = .{ .rt = rt, .arr = arr };
        const t = try std.Thread.spawn(.{}, View.run, .{&view});
        var i: usize = 0;
        while (i < HANG_LIMIT_S * 1000 and m.streamSubmittedEpochForTest() == 0) : (i += 1) _ = usleep(1_000);
        const e = std.Thread.spawn(.{}, Encode.run, .{&encode}) catch |err| {
            FakeBackend.resumeWorker();
            t.join();
            return err;
        };
        const encoded = endsWithin(&encode.done, HANG_LIMIT_S * 1000);
        const waited = !endsWithin(&view.done, NO_WAIT_MS);
        FakeBackend.resumeWorker();
        e.join();
        t.join();
        try std.testing.expect(encoded);
        try std.testing.expectEqual(@as(u64, 2), try encode.epoch);
        try std.testing.expect(waited);
        try std.testing.expect(view.ok);
        try std.testing.expect(sa.handledThrough(&rt.streams[0]) >= 1);
        try std.testing.expectEqual(@as(u64, 1), m.streamSubmittedEpochForTest());
    }
    try sa.runtimeFlushStream0(rt);
    try sa.runtimeSyncAll(rt);

    // 2. Another thread's native session uses the array: the view waits until the session has ended.
    {
        var ds = m.NativeDirectSession.init();
        defer ds.deinit();
        try ds.begin(null);
        try sa.runtimeUseOpenStream0(rt, arr);
        // The caller's own session cannot end while it waits.
        try std.testing.expect(m.mlx_array_data_raw(arr) == null);
        var view: View = .{ .arr = arr };
        const t = try std.Thread.spawn(.{}, View.run, .{&view});
        _ = usleep(20_000);
        const waited = !view.done.load(.acquire);
        const committed = ds.commitAsync();
        t.join();
        _ = try committed;
        try std.testing.expect(waited);
        try std.testing.expect(view.ok);
    }

    // 3. A command buffer outside the stream has a hold on the array, but no epoch.
    {
        const hold = sa.arrayOwnerHold(arr).?;
        const ctx = try m.getContext();
        FakeBackend.pauseWorker();
        defer FakeBackend.resumeWorker();
        var cb = try ctx.beginCommandBuffer(true);
        defer cb.release();
        try cb.addHold(hold);
        try cb.commitAsync();
        try std.testing.expectEqual(@as(u32, 1), hold.gpuCount());
        var view: View = .{ .arr = arr };
        const t = try std.Thread.spawn(.{}, View.run, .{&view});
        const waited = !endsWithin(&view.done, NO_WAIT_MS);
        FakeBackend.resumeWorker();
        t.join();
        try std.testing.expect(waited);
        try std.testing.expect(view.ok);
        try std.testing.expectEqual(@as(u32, 0), hold.gpuCount());
    }

    // 3b. The same while another thread keeps the array in use on the stream: only the outside command buffer counts.
    {
        const Busy = struct {
            fn run(r: *sa.TestRuntime, a: m.mlx_array, stop: *std.atomic.Value(bool), ok: *bool) void {
                while (!stop.load(.acquire)) {
                    _ = sa.runtimeOpenStream0Unflushed(r) catch return;
                    sa.runtimeUseOpenStream0(r, a) catch return;
                    sa.runtimeFlushStream0(r) catch return;
                }
                ok.* = true;
            }
        };
        // The hold of a committed outside command buffer that ends only when this test says so.
        const hold = sa.arrayOwnerHold(arr).?;
        hold.acquireOpen();
        hold.promoteOpenToGpu();
        FakeBackend.g_wait_delay_us.store(5_000, .release);
        defer FakeBackend.g_wait_delay_us.store(0, .release);
        var stop: std.atomic.Value(bool) = .init(false);
        var busy_ok = false;
        var view: View = .{ .arr = arr };
        const busy = try std.Thread.spawn(.{}, Busy.run, .{ rt, arr, &stop, &busy_ok });
        const t = std.Thread.spawn(.{}, View.run, .{&view}) catch |e| {
            stop.store(true, .release);
            busy.join();
            return e;
        };
        // Long enough for the view to get past the stream's work that it waits for.
        _ = usleep(300_000);
        const waited = !view.done.load(.acquire);
        _ = hold.releaseGpu();
        hold.ctx.notifyDrops();
        const ended = endsWithin(&view.done, HANG_LIMIT_S * 1000);
        stop.store(true, .release);
        busy.join();
        t.join();
        try std.testing.expect(waited);
        try std.testing.expect(ended);
        try std.testing.expect(view.ok);
        try std.testing.expect(busy_ok);
        try sa.runtimeSyncAll(rt);
    }

    // 3c. Nothing waits for an outside command buffer that is not committed.
    {
        const hold = sa.arrayOwnerHold(arr).?;
        const ctx = try m.getContext();
        var view: View = .{ .arr = arr };
        var cb = try ctx.beginCommandBuffer(true);
        errdefer cb.release();
        try cb.addHold(hold);
        const opened = hold.openCount();
        const t = try std.Thread.spawn(.{}, View.run, .{&view});
        const ended = endsWithin(&view.done, HANG_LIMIT_S * 1000);
        // Ends a view that did wait for this command buffer, so that the test fails and does not hang.
        cb.release();
        hold.ctx.notifyDrops();
        t.join();
        try std.testing.expectEqual(@as(u32, 1), opened);
        try std.testing.expect(ended);
        try std.testing.expect(view.ok);
    }

    // 4. A failed reader did not change the array, so the view still works.
    FakeBackend.g_handler_status.store(-1, .release);
    _ = try sa.runtimeOpenStream0Unflushed(rt);
    try sa.runtimeUseOpenStream0(rt, arr);
    try runBounded(View.read, .{arr});
    try std.testing.expect(sa.isFailed(&rt.streams[0], m.streamSubmittedEpochForTest()));
}

test "residency #1317 D7: waitForEpoch on saved runtime-1 tokens returns at once on runtime 2 (time-limited)" {
    FakeBackend.reset();
    quickmlx.mlx.shutdown();
    const th = try FakeBackend.startWorker();
    defer FakeBackend.stopWorker(th);
    defer quickmlx.mlx.shutdown();

    const sa = quickmlx.mlx.slice_a_test;
    const rt1 = try sa.installGlobalHeadlessRuntimeForTest(try makeHeadlessCtx777());
    const vals = [_]f32{ 13.0, 14.0 };
    const shape = [_]c_int{2};
    const arr = quickmlx.mlx.mlx_array_new_data(&vals, &shape, 1, .float32);
    try std.testing.expect(arr.ctx != null);
    defer _ = quickmlx.mlx.mlx_array_free(arr);

    for (0..3) |_| {
        _ = try sa.runtimeOpenStream0Unflushed(rt1);
        try sa.runtimeMarkWrittenOpenStream0(rt1, arr);
        try sa.runtimeFlushStream0(rt1);
    }
    try sa.runtimeSyncAll(rt1);
    const ep_arr = quickmlx.mlx.arrayWriteEpoch(arr);

    // Also capture an epoch token from NativeDirectSession.commitAsync (epoch 4).
    var ds = quickmlx.mlx.NativeDirectSession.init();
    defer ds.deinit();
    try ds.begin(null);
    const ep_ds = try ds.commitAsync();
    try sa.runtimeSyncAll(rt1);

    // Control on runtime 1: both return immediately.
    try quickmlx.mlx.waitForEpoch(ep_arr);
    try quickmlx.mlx.waitForEpoch(ep_ds);

    quickmlx.mlx.shutdown();
    _ = try sa.installGlobalHeadlessRuntimeForTest(try makeHeadlessCtx777());

    const Op = struct {
        fn waitOne(ep: @TypeOf(ep_arr)) bool {
            quickmlx.mlx.waitForEpoch(ep) catch return false;
            return true;
        }
    };
    try runBounded(Op.waitOne, .{ep_arr});
    try runBounded(Op.waitOne, .{ep_ds});
}

fn runTimedCond(comptime func: anytype, args: anytype) !void {
    const State = struct {
        mu: std.c.pthread_mutex_t = std.c.PTHREAD_MUTEX_INITIALIZER,
        cv: std.c.pthread_cond_t = std.c.PTHREAD_COND_INITIALIZER,
        done: bool = false,
        ok: bool = false,
        args: @TypeOf(args),
        fn entry(raw: ?*anyopaque) callconv(.c) ?*anyopaque {
            const self: *@This() = @ptrCast(@alignCast(raw.?));
            const res = @call(.auto, func, self.args);
            _ = std.c.pthread_mutex_lock(&self.mu);
            self.ok = res;
            self.done = true;
            _ = std.c.pthread_cond_signal(&self.cv);
            _ = std.c.pthread_mutex_unlock(&self.mu);
            return null;
        }
    };
    var st: State = .{ .args = args };
    var th: std.c.pthread_t = undefined;
    if (pthread_create(&th, null, State.entry, &st) != 0) return error.OutOfMemory;

    var deadline: std.c.timespec = undefined;
    if (std.c.clock_gettime(.REALTIME, &deadline) != 0) return error.TestUnexpectedResult;
    deadline.sec += HANG_LIMIT_S;

    _ = std.c.pthread_mutex_lock(&st.mu);
    while (!st.done) {
        const rc = std.c.pthread_cond_timedwait(&st.cv, &st.mu, &deadline);
        if (rc == .TIMEDOUT) break;
    }
    const finished = st.done;
    const ok = st.ok;
    _ = std.c.pthread_mutex_unlock(&st.mu);

    if (!finished) {
        quickmlx.mlx.shutdown();
        _ = pthread_join(th, null);
        return error.TestTimedOut;
    }
    _ = pthread_join(th, null);
    if (!ok) return error.TestUnexpectedResult;
}

test "runtime lifetime #777: NativeGraph.bindDynamic fails closed after shutdown and runtime swap (time-limited)" {
    FakeBackend.reset();
    quickmlx.mlx.shutdown();
    const th = try FakeBackend.startWorker();
    defer FakeBackend.stopWorker(th);
    defer quickmlx.mlx.shutdown();

    const Op = struct {
        fn run() bool {
            const sa = quickmlx.mlx.slice_a_test;
            const vals = [_]f32{ 1.0, 2.0, 3.0, 4.0 };
            const shape = [_]c_int{4};

            // (a) Open capture across shutdown() -> bindDynamic fails closed with UnsupportedOperation.
            {
                _ = sa.installGlobalHeadlessRuntimeForTest(makeHeadlessCtx777() catch return false) catch return false;
                const tmpl = quickmlx.mlx.mlx_array_new_data(&vals, &shape, 1, .float32);
                if (tmpl.ctx == null) return false;
                defer _ = quickmlx.mlx.mlx_array_free(tmpl);

                var ng = quickmlx.mlx.NativeGraph.init(std.testing.allocator);
                defer ng.deinit();
                ng.beginCapture(64 * 1024, 16 * 1024) catch return false;

                quickmlx.mlx.shutdown();

                const r = ng.bindDynamic(tmpl);
                if (r) |proxy| {
                    _ = quickmlx.mlx.mlx_array_free(proxy);
                    return false;
                } else |err| {
                    if (err != Error.UnsupportedOperation) return false;
                }
                if (ng.in_count != 0) return false;
                ng.abortCapture();
                if (quickmlx.mlx.currentSession() != null) return false;
            }

            // (b) Open capture across shutdown() + new Runtime install (initBackend swap) ->
            //     bindDynamic fails closed on rt_id mismatch with UnsupportedOperation.
            {
                const rt1 = sa.installGlobalHeadlessRuntimeForTest(makeHeadlessCtx777() catch return false) catch return false;
                const rt1_id = rt1.ctx.id;

                var ng = quickmlx.mlx.NativeGraph.init(std.testing.allocator);
                defer ng.deinit();
                ng.beginCapture(64 * 1024, 16 * 1024) catch return false;

                quickmlx.mlx.shutdown();
                const rt2 = sa.installGlobalHeadlessRuntimeForTest(makeHeadlessCtx777() catch return false) catch return false;
                if (rt2.ctx.id == rt1_id) return false;

                var a2 = rt2.ctx.createArena(4096) catch return false;
                defer a2.deinit();
                const t2 = a2.allocTensor(&.{4}, .float32) catch return false;
                const tmpl2 = quickmlx.mlx.wrapBorrowedTensor(t2) catch return false;
                defer _ = quickmlx.mlx.mlx_array_free(tmpl2);

                const r = ng.bindDynamic(tmpl2);
                if (r) |proxy| {
                    _ = quickmlx.mlx.mlx_array_free(proxy);
                    return false;
                } else |err| {
                    if (err != Error.UnsupportedOperation) return false;
                }
                if (ng.in_count != 0) return false;
                ng.abortCapture();
                if (quickmlx.mlx.currentSession() != null) return false;
                quickmlx.mlx.shutdown();
            }
            return true;
        }
    };
    try runTimedCond(Op.run, .{});
}

test "runtime lifetime #777: RuntimeOwner.shutdown from managed_payload dtor returns cleanly without Debug assert (time-limited)" {
    FakeBackend.reset();
    quickmlx.mlx.shutdown();
    const th = try FakeBackend.startWorker();
    defer FakeBackend.stopWorker(th);
    defer quickmlx.mlx.shutdown();

    const Op = struct {
        fn run() bool {
            const sa = quickmlx.mlx.slice_a_test;
            _ = sa.installGlobalHeadlessRuntimeForTest(makeHeadlessCtx777() catch return false) catch return false;

            // (a) managed_payload dtor invokes quickmlx.mlx.shutdown() inside invokeManagedDtor (tls_no_runtime_block > 0):
            //     must return cleanly with zero Debug assert and zero deadlock, leaving Runtime alive for outer teardown.
            var backing: [16]f32 = @splat(2.0);
            const DtorState = struct {
                called: std.atomic.Value(u32) = .init(0),
                fn runDtor(raw: ?*anyopaque) callconv(.c) void {
                    const st: *@This() = @ptrCast(@alignCast(raw.?));
                    quickmlx.mlx.shutdown();
                    _ = quickmlx.mlx.mlx_clear_cache();
                    _ = st.called.fetchAdd(1, .acq_rel);
                }
            };
            var ds: DtorState = .{};
            const shape = [_]c_int{16};
            const arr = quickmlx.mlx.qsArrayFromHostMmap(&backing, &shape, 1, .float32, @ptrCast(&ds), DtorState.runDtor);
            if (arr.ctx == null) return false;

            _ = quickmlx.mlx.mlx_array_free(arr);
            if (ds.called.load(.acquire) != 1) return false;
            // Re-entrant shutdown from dtor was a clean no-op, so Runtime is still live until outer shutdown.
            if (quickmlx.mlx.acquireRuntimeLeaseNoWaitForTest()) |l| {
                l.release();
            } else return false;

            // (b) Same-thread quickmlx.mlx.shutdown() while holding an active RuntimeLease (tls_rt_lease_depth > 0):
            //     must also return cleanly without Debug assert or deadlock.
            {
                const lease = quickmlx.mlx.acquireRuntimeLeaseNoWaitForTest() orelse return false;
                defer lease.release();
                quickmlx.mlx.shutdown();
            }
            // Still live until outer shutdown outside any lease/no-block section.
            if (quickmlx.mlx.acquireRuntimeLeaseNoWaitForTest()) |l| {
                l.release();
            } else return false;

            quickmlx.mlx.shutdown();
            return quickmlx.mlx.acquireRuntimeLeaseNoWaitForTest() == null;
        }
    };
    try runTimedCond(Op.run, .{});
}

test "#962: NativeGraph.beginCapture releases both arenas on attachRecorder error and CaptureState OOM" {
    quickmlx.mlx.shutdown();
    defer quickmlx.mlx.shutdown();
    FakeBackend.reset();
    const th = try FakeBackend.startWorker();
    defer FakeBackend.stopWorker(th);

    _ = try quickmlx.mlx.slice_a_test.installGlobalHeadlessRuntimeForTest(try makeHeadlessCtx777());

    // 1. Failing attachRecorder (non-null raw encoder) must release BOTH const_arena and cap_arena.
    {
        var ng = quickmlx.mlx.NativeGraph.init(std.testing.allocator);
        defer ng.deinit();
        const rel_before = FakeBackend.g_buf_releases.load(.acquire);
        try std.testing.expectError(
            Error.UnsupportedOperation,
            quickmlx.mlx.slice_a_test.beginCaptureWithRawEncoderForTest(&ng, 64 * 1024, 16 * 1024, @ptrFromInt(0x1)),
        );
        try std.testing.expectEqual(rel_before + 2, FakeBackend.g_buf_releases.load(.acquire));
        try std.testing.expect(quickmlx.mlx.currentSession() == null);
    }

    // 2. OOM allocating CaptureState must release BOTH const_arena and cap_arena with zero leak.
    {
        var fa = std.testing.FailingAllocator.init(std.testing.allocator, .{ .fail_index = 0 });
        var ng = quickmlx.mlx.NativeGraph.init(fa.allocator());
        defer ng.deinit();
        const rel_before = FakeBackend.g_buf_releases.load(.acquire);
        try std.testing.expectError(Error.OutOfMemory, ng.beginCapture(64 * 1024, 16 * 1024));
        try std.testing.expectEqual(rel_before + 2, FakeBackend.g_buf_releases.load(.acquire));
        try std.testing.expect(quickmlx.mlx.currentSession() == null);
    }
}

test "#1452: HoldContext.waitForCapacity bounded spin wakes cleanly, falls back to condvar, and defaults off outside mlx_compat" {
    // 1. Default HoldContext (used by qsrv / quickbatch / direct Context) has spin disabled (0 ns).
    const hc = try HoldContext.create();
    defer hc.unref();
    try std.testing.expectEqual(@as(u64, 0), hc.capacitySpinNs());
    try std.testing.expectEqual(@as(u32, 0), hc.inflight_handlers_hint.load(.acquire));

    // Helper: fill MAX_INFLIGHT_CBS + 1 handlers, spawn a releaser after `delay_ns`, call waitForCapacity.
    const Releaser = struct {
        ctx: *HoldContext,
        delay_ns: u64,
        fn run(self: *@This()) void {
            var ts: std.c.timespec = .{
                .sec = @intCast(self.delay_ns / 1_000_000_000),
                .nsec = @intCast(self.delay_ns % 1_000_000_000),
            };
            _ = std.c.nanosleep(&ts, null);
            self.ctx.endHandler();
        }
    };

    const cases = [_]struct { spin_ns: u64, delay_ns: u64 }{
        .{ .spin_ns = 0, .delay_ns = 1_000_000 }, // 0 = pure condvar wait
        .{ .spin_ns = 5_000_000, .delay_ns = 300_000 }, // wakes inside spin window
        .{ .spin_ns = 100_000, .delay_ns = 4_000_000 }, // exceeds 0.1 ms spin bound -> condvar fallback
    };
    for (cases) |c| {
        hc.setCapacitySpinNs(c.spin_ns);
        try std.testing.expectEqual(c.spin_ns, hc.capacitySpinNs());
        var i: u32 = 0;
        while (i <= HoldContext.MAX_INFLIGHT_CBS) : (i += 1) {
            _ = hc.beginHandler() orelse return error.TestUnexpectedResult;
        }
        try std.testing.expectEqual(HoldContext.MAX_INFLIGHT_CBS + 1, hc.inflight_handlers_hint.load(.acquire));

        var rel: Releaser = .{ .ctx = hc, .delay_ns = c.delay_ns };
        const th = try std.Thread.spawn(.{}, Releaser.run, .{&rel});
        hc.waitForCapacity();
        th.join();

        try std.testing.expectEqual(HoldContext.MAX_INFLIGHT_CBS, hc.inflightHandlers());
        try std.testing.expectEqual(HoldContext.MAX_INFLIGHT_CBS, hc.inflight_handlers_hint.load(.acquire));

        var j: u32 = 0;
        while (j < HoldContext.MAX_INFLIGHT_CBS) : (j += 1) {
            hc.endHandler();
        }
        try std.testing.expectEqual(@as(u32, 0), hc.inflight_handlers_hint.load(.acquire));
    }

    // 2. mlx_compat Runtime.initInPlace wires QUICKSILVER_CAPACITY_SPIN_US onto HoldContext on macOS.
    quickmlx.mlx.shutdown();
    defer quickmlx.mlx.shutdown();
    defer qs.config.resetForTest();
    FakeBackend.reset();
    const th = try FakeBackend.startWorker();
    defer FakeBackend.stopWorker(th);

    {
        qs.config.resetForTest();
        try qs.config.setForTest(qs.EnvConfig{});
        const rt_ctx = try makeHeadlessCtx777();
        const rt_hc = rt_ctx.holdContext();
        _ = try quickmlx.mlx.slice_a_test.installGlobalHeadlessRuntimeForTest(rt_ctx);
        const expected: u64 = if (comptime @import("builtin").os.tag == .macos) 2_000_000 else 0;
        try std.testing.expectEqual(expected, rt_hc.capacitySpinNs());
        quickmlx.mlx.shutdown();
    }
    {
        qs.config.resetForTest();
        try qs.config.setForTest((qs.EnvConfig{}).withOverride(.capacity_spin_us, 0));
        const rt_ctx = try makeHeadlessCtx777();
        const rt_hc = rt_ctx.holdContext();
        _ = try quickmlx.mlx.slice_a_test.installGlobalHeadlessRuntimeForTest(rt_ctx);
        try std.testing.expectEqual(@as(u64, 0), rt_hc.capacitySpinNs());
        quickmlx.mlx.shutdown();
    }
}
