//! Headless + TSan unit tests for the resource hold-list lifecycle, reuse gate,
//! mandatory completion-hook trampoline, debug `verify_graph`, D4 permanent context-lost,
//! D5 in-flight command-buffer cap, and Residency rev 3.0 Option (v) MemPool timeline reuse (#528).

const std = @import("std");
const builtin = @import("builtin");
const qs = @import("quicksilver");
const quickllm = @import("quickllm");
const quickweights = @import("quickweights");
const Hold = qs.Hold;
const HoldContext = qs.HoldContext;
const hal = qs.backend;
const Error = qs.Error;

extern "c" fn usleep(usec: c_uint) c_int;

const fake_backend = @import("fake_backend");
const FakeCb = fake_backend.FakeCb;
const FakeQueue = fake_backend.FakeQueue;
const FakeBackend = fake_backend.FakeBackend;
const createFakeHc = fake_backend.createFakeHc;
const createQueueHc = fake_backend.createQueueHc;
const sharedFakeFacts = fake_backend.sharedFakeFacts;

// ── Test 1: Hold transitions & waitForReuse gate ─────────────────────────────

test "residency #528: Hold open/gpu transitions, Busy refusal on open_holds, and blocking waitForReuse" {
    const hc = try createFakeHc();
    defer hc.destroy();

    const Box = struct {
        hold: Hold,
        dropped: std.atomic.Value(bool) = .init(false),

        fn onDrop(h: *Hold) void {
            const self: *@This() = @fieldParentPtr("hold", h);
            self.dropped.store(true, .release);
        }
    };

    var box = Box{ .hold = Hold.init(Box.onDrop, hc) };
    try std.testing.expectEqual(@as(u32, 1), box.hold.refCount());
    try std.testing.expectEqual(@as(u32, 0), box.hold.openCount());
    try std.testing.expectEqual(@as(u32, 0), box.hold.gpuCount());

    // Open hold refuses waitForReuse with Busy (prevents self-deadlock).
    box.hold.acquireOpen();
    try std.testing.expectEqual(@as(u32, 2), box.hold.refCount());
    try std.testing.expectEqual(@as(u32, 1), box.hold.openCount());
    try std.testing.expectError(Error.Busy, box.hold.waitForReuse());

    // Promote open -> gpu.
    box.hold.promoteOpenToGpu();
    try std.testing.expectEqual(@as(u32, 0), box.hold.openCount());
    try std.testing.expectEqual(@as(u32, 1), box.hold.gpuCount());
    try std.testing.expectEqual(@as(u32, 2), box.hold.refCount());

    // Background thread releases the GPU hold after 15 ms; waitForReuse MUST block until done.
    var released_flag: std.atomic.Value(bool) = .init(false);
    const Worker = struct {
        h: *Hold,
        hc: *HoldContext,
        flag: *std.atomic.Value(bool),
        fn run(self: @This()) void {
            _ = usleep(15_000);
            self.flag.store(true, .release);
            _ = self.h.releaseGpu();
            self.hc.notifyDrops();
        }
    };
    const t = try std.Thread.spawn(.{}, Worker.run, .{Worker{
        .h = &box.hold,
        .hc = hc,
        .flag = &released_flag,
    }});
    try box.hold.waitForReuse();
    // Assert BEFORE join to kill any mutant that makes waitForReuse return early.
    try std.testing.expect(released_flag.load(.acquire));
    try std.testing.expectEqual(@as(u32, 0), box.hold.gpuCount());
    try std.testing.expect(!box.dropped.load(.acquire));
    t.join();

    // Final CPU release invokes drop_fn exactly once.
    box.hold.release();
    try std.testing.expect(box.dropped.load(.acquire));
}

// ── Test 2: Bind-time auto-hold, dedup, and pre-commit release ───────────────

test "residency #528: setTensor auto-holds at bind, deduplicates, and drops on pre-commit release" {
    FakeBackend.reset();
    const hc = try createFakeHc();
    defer hc.destroy();

    const Res = struct {
        hold: Hold,
        drops: std.atomic.Value(u32) = .init(0),
        fn onDrop(h: *Hold) void {
            const self: *@This() = @fieldParentPtr("hold", h);
            _ = self.drops.fetchAdd(1, .acq_rel);
        }
    };
    var res = Res{ .hold = Hold.init(Res.onDrop, hc) };
    const buf_ptr: *anyopaque = @ptrFromInt(0x9000);
    var t = try qs.Tensor.initContiguous(buf_ptr, 0, null, &.{16}, .float32);
    t.owner = &res.hold;

    const stream: qs.Stream = .{ .vt = &FakeBackend.vt_with_handler, .raw = @ptrFromInt(0x2000) };
    var cb = try qs.CommandBuffer.beginWithHoldContext(stream, false, hc);
    const raw_cb = FakeBackend.g_last_cb.load(.acquire).?;
    defer std.heap.c_allocator.destroy(raw_cb);

    var enc = try cb.beginCompute();
    try enc.setTensor(t, 0);
    try enc.setTensorReadOnly(t, 1); // duplicate hold on same CB must deduplicate
    try std.testing.expectEqual(@as(u32, 1), res.hold.openCount());
    try std.testing.expectEqual(@as(u32, 2), res.hold.refCount());
    enc.end();

    // Drop CPU ref while CB is still open: resource must stay alive.
    res.hold.release();
    try std.testing.expectEqual(@as(u32, 0), res.drops.load(.acquire));
    try std.testing.expectEqual(@as(u32, 1), res.hold.openCount());

    // Release CB without committing: open hold drops and triggers Res.onDrop.
    cb.release();
    try std.testing.expectEqual(@as(u32, 1), res.drops.load(.acquire));
    try std.testing.expectEqual(@as(u32, 0), hc.inflightHandlers());
}

// ── Test 3: Single trampoline order + Context teardown drain (TSan-checked) ──

test "residency #528: handler drops holds before user callback and Context waits on inflight_handlers" {
    FakeBackend.reset();
    const hc = try createFakeHc();
    defer hc.destroy();

    const State = struct {
        seq: std.atomic.Value(u32) = .init(0),
        drop_seq: std.atomic.Value(u32) = .init(0),
        user_seq: std.atomic.Value(u32) = .init(0),
        handler_done: std.atomic.Value(bool) = .init(false),
    };
    var st = State{};

    const Res = struct {
        hold: Hold,
        st: *State,
        fn onDrop(h: *Hold) void {
            const self: *@This() = @fieldParentPtr("hold", h);
            const s = self.st.seq.fetchAdd(1, .acq_rel) + 1;
            self.st.drop_seq.store(s, .release);
        }
    };
    var res = Res{ .hold = Hold.init(Res.onDrop, hc), .st = &st };

    const onUser = struct {
        fn cb(raw_ctx: ?*anyopaque, status: c_int) callconv(.c) void {
            _ = status;
            const s_ptr: *State = @ptrCast(@alignCast(raw_ctx.?));
            const s = s_ptr.seq.fetchAdd(1, .acq_rel) + 1;
            s_ptr.user_seq.store(s, .release);
            // Delay slightly after user callback so teardown wait proves it waits for endHandler().
            _ = usleep(10_000);
            s_ptr.handler_done.store(true, .release);
        }
    }.cb;

    const stream: qs.Stream = .{ .vt = &FakeBackend.vt_with_handler, .raw = @ptrFromInt(0x2000) };
    var cb = try qs.CommandBuffer.beginWithHoldContext(stream, false, hc);
    const raw_cb = FakeBackend.g_last_cb.load(.acquire).?;
    defer std.heap.c_allocator.destroy(raw_cb);

    const buf_ptr: *anyopaque = @ptrFromInt(0x9100);
    var t = try qs.Tensor.initContiguous(buf_ptr, 0, null, &.{8}, .float32);
    t.owner = &res.hold;

    var enc = try cb.beginCompute();
    try enc.setTensor(t, 0);
    enc.end();

    try cb.addCompletedHandler(onUser, &st);
    try cb.commitAsync();

    try std.testing.expectEqual(@as(u32, 1), hc.inflightHandlers());
    try std.testing.expectEqual(@as(u32, 0), res.hold.openCount());
    try std.testing.expectEqual(@as(u32, 1), res.hold.gpuCount());

    // CPU drops its ref while CB is in flight; handler owns the last ref.
    res.hold.release();
    try std.testing.expectEqual(@as(u32, 0), st.drop_seq.load(.acquire));

    // Fire Metal completion handler on a background thread.
    const Fire = struct {
        fcb: *FakeCb,
        fn run(self: @This()) void {
            _ = usleep(15_000);
            FakeBackend.fireCb(self.fcb, 0);
        }
    };
    const th = try std.Thread.spawn(.{}, Fire.run, .{Fire{ .fcb = raw_cb }});

    // Context teardown waits on inflight_handlers == 0: MUST observe handler_done BEFORE th.join()!
    hc.waitForInflightHandlers();
    try std.testing.expect(st.handler_done.load(.acquire));
    try std.testing.expectEqual(@as(u32, 1), st.drop_seq.load(.acquire));
    try std.testing.expectEqual(@as(u32, 2), st.user_seq.load(.acquire));
    try std.testing.expectEqual(@as(u32, 0), hc.inflightHandlers());

    th.join();
    cb.release();
}

// ── Test 4: Commit / hook-install failure rollback ───────────────────────────

test "residency #528: hook-install and commitAsync failures drop holds cleanly and decrement inflight_handlers" {
    const hc = try createFakeHc();
    defer hc.destroy();

    const Res = struct {
        hold: Hold,
        dropped: std.atomic.Value(bool) = .init(false),
        fn onDrop(h: *Hold) void {
            const self: *@This() = @fieldParentPtr("hold", h);
            self.dropped.store(true, .release);
        }
    };

    const onUser = struct {
        fn cb(raw_ctx: ?*anyopaque, _: c_int) callconv(.c) void {
            const calls: *std.atomic.Value(u32) = @ptrCast(@alignCast(raw_ctx.?));
            _ = calls.fetchAdd(1, .acq_rel);
        }
    }.cb;

    inline for (.{ true, false }) |fail_hook| {
        FakeBackend.reset();
        if (fail_hook) {
            FakeBackend.g_fail_hook.store(true, .release);
        } else {
            FakeBackend.g_fail_commit.store(true, .release);
        }
        var res = Res{ .hold = Hold.init(Res.onDrop, hc) };
        var t = try qs.Tensor.initContiguous(@ptrFromInt(0x9200), 0, null, &.{4}, .float32);
        t.owner = &res.hold;
        var user_cb_calls: std.atomic.Value(u32) = .init(0);

        const stream: qs.Stream = .{ .vt = &FakeBackend.vt_with_handler, .raw = @ptrFromInt(0x2000) };
        var cb = try qs.CommandBuffer.beginWithHoldContext(stream, false, hc);
        const raw_cb = FakeBackend.g_last_cb.load(.acquire).?;
        defer std.heap.c_allocator.destroy(raw_cb);

        var enc = try cb.beginCompute();
        try enc.setTensor(t, 0);
        enc.end();

        try cb.addCompletedHandler(onUser, &user_cb_calls);

        const want_err: Error = if (fail_hook) Error.UnsupportedOperation else Error.CommandBufferCommitFailed;
        try std.testing.expectError(want_err, cb.commitAsync());
        try std.testing.expectEqual(@as(u32, 0), user_cb_calls.load(.acquire));
        try std.testing.expectEqual(@as(u32, 0), hc.inflightHandlers());
        try std.testing.expectEqual(@as(u32, 0), res.hold.gpuCount());
        try std.testing.expectEqual(@as(u32, 0), res.hold.openCount());
        try std.testing.expectEqual(@as(u32, 1), res.hold.refCount());

        cb.release();
        try std.testing.expectEqual(@as(u32, 0), user_cb_calls.load(.acquire));
        try std.testing.expectEqual(@as(u32, 0), FakeBackend.g_cmd_waits.load(.acquire));
        try std.testing.expect(!res.dropped.load(.acquire));
        res.hold.release();
        try std.testing.expect(res.dropped.load(.acquire));
    }
}

// ── Test 5 (Residency rev 2.7 D3 Test 4): commitAndWait = commitAsync + wait ─

test "residency #528 (D3 Test 4): commitAndWait routes through completion hook, drops holds, and matches hook status" {
    const hc = try createFakeHc();
    defer hc.destroy();

    const Res = struct {
        hold: Hold,
        dropped: std.atomic.Value(bool) = .init(false),
        fn onDrop(h: *Hold) void {
            const self: *@This() = @fieldParentPtr("hold", h);
            self.dropped.store(true, .release);
        }
    };

    const dev: qs.Device = .{ .vt = &FakeBackend.vt_with_handler, .raw = @ptrFromInt(0x1000), .info = .{ .backend = .metal }, .env = try qs.config.snapshot(), .facts = try sharedFakeFacts() };
    const stream: qs.Stream = .{ .vt = &FakeBackend.vt_with_handler, .raw = @ptrFromInt(0x2000) };

    // Case A: success status (0) — commitAndWait returns backend timing, holds drop via the hook,
    // reuse gate (`arena.reset()`) succeeds, inflight_handlers returns to 0, cmdWait called once.
    {
        FakeBackend.reset();
        const th = try FakeBackend.startWorker();
        defer FakeBackend.stopWorker(th);

        var arena = try qs.Arena.initWithHoldContext(dev, 4096, hc);
        defer arena.deinit();
        const ta = try arena.allocTensor(&.{8}, .float32);

        var res = Res{ .hold = Hold.init(Res.onDrop, hc) };
        var t = try qs.Tensor.initContiguous(@ptrFromInt(0x9300), 0, null, &.{4}, .float32);
        t.owner = &res.hold;

        var cb = try qs.CommandBuffer.beginWithHoldContext(stream, false, hc);
        const raw_cb = FakeBackend.g_last_cb.load(.acquire).?;
        defer std.heap.c_allocator.destroy(raw_cb);

        var enc = try cb.beginCompute();
        try enc.setTensor(t, 0);
        try enc.setTensor(ta, 1);
        enc.end();

        const timing = try cb.commitAndWait();
        try std.testing.expectApproxEqAbs(@as(f64, 1.25), timing.elapsedMs(), 1e-6);
        try std.testing.expectEqual(@as(u32, 1), FakeBackend.g_hook_calls.load(.acquire));
        try std.testing.expectEqual(@as(u32, 1), FakeBackend.g_cmd_waits.load(.acquire));

        // Reuse gate succeeds after hook drops holds (waits briefly if hook is still finishing endHandler).
        try arena.reset();
        try std.testing.expectEqual(@as(usize, 0), arena.used());
        try res.hold.waitForReuse();
        res.hold.release();
        try std.testing.expect(res.dropped.load(.acquire));
        hc.waitForInflightHandlers();
        try std.testing.expectEqual(@as(u32, 0), hc.inflightHandlers());
    }

    // Case B: terminal GPU fault (-1) — commitAndWait returns CommandBufferExecutionFailed,
    // holds still drop via the hook, context stays healthy, and reuse gate succeeds.
    {
        FakeBackend.reset();
        FakeBackend.g_handler_status.store(-1, .release);
        const th = try FakeBackend.startWorker();
        defer FakeBackend.stopWorker(th);

        var arena = try qs.Arena.initWithHoldContext(dev, 4096, hc);
        defer arena.deinit();
        const ta = try arena.allocTensor(&.{8}, .float32);

        var cb = try qs.CommandBuffer.beginWithHoldContext(stream, false, hc);
        const raw_cb = FakeBackend.g_last_cb.load(.acquire).?;
        defer std.heap.c_allocator.destroy(raw_cb);

        var enc = try cb.beginCompute();
        try enc.setTensor(ta, 0);
        enc.end();

        try std.testing.expectError(Error.CommandBufferExecutionFailed, cb.commitAndWait());
        hc.waitForInflightHandlers();
        try std.testing.expect(!hc.isFaulted());
        try arena.reset();
        try std.testing.expectEqual(@as(usize, 0), arena.used());
    }
}

// ── Test 6: Debug verify_graph catches unheld buffers at commit ──────────────

test "residency #528: Debug verify_graph refuses unheld buffer at commit and accepts held/graph-held buffers" {
    if (comptime builtin.mode != .debug) return error.SkipZigTest;

    FakeBackend.reset();
    const th = try FakeBackend.startWorker();
    defer FakeBackend.stopWorker(th);
    const hc = try createFakeHc();
    defer {
        hc.waitForInflightHandlers();
        hc.destroy();
    }

    const stream: qs.Stream = .{ .vt = &FakeBackend.vt_with_handler, .raw = @ptrFromInt(0x2000) };

    // 1. Unheld raw setBuffer -> commitAsync AND commitAndWait refuse with UnsupportedOperation.
    {
        var cb = try qs.CommandBuffer.beginWithHoldContext(stream, false, hc);
        const raw_cb = FakeBackend.g_last_cb.load(.acquire).?;
        defer std.heap.c_allocator.destroy(raw_cb);
        var enc = try cb.beginCompute();
        try enc.setBuffer(@ptrFromInt(0x9500), 0, 0);
        enc.end();
        try std.testing.expectError(Error.UnsupportedOperation, cb.commitAsync());
        try std.testing.expectError(Error.UnsupportedOperation, cb.commitAndWait());
        cb.release();
    }

    // 2. Unheld Tensor (owner == null) -> refused at commit.
    {
        var cb = try qs.CommandBuffer.beginWithHoldContext(stream, false, hc);
        const raw_cb = FakeBackend.g_last_cb.load(.acquire).?;
        defer std.heap.c_allocator.destroy(raw_cb);
        const unowned = try qs.Tensor.initContiguous(@ptrFromInt(0x9510), 0, null, &.{4}, .float32);
        var enc = try cb.beginCompute();
        try enc.setTensor(unowned, 0);
        enc.end();
        try std.testing.expectError(Error.UnsupportedOperation, cb.commitAsync());
        cb.release();
    }

    // 3. Raw eager setBuffer MUST STILL be refused even when addGraphHold is present on the CB!
    {
        const Noop = struct {
            hold: Hold,
            fn onDrop(_: *Hold) void {}
        };
        var g = Noop{ .hold = Hold.init(Noop.onDrop, hc) };
        var cb = try qs.CommandBuffer.beginWithHoldContext(stream, false, hc);
        const raw_cb = FakeBackend.g_last_cb.load(.acquire).?;
        defer std.heap.c_allocator.destroy(raw_cb);
        var enc = try cb.beginCompute();
        try enc.addGraphHold(&g.hold);
        try enc.setBuffer(@ptrFromInt(0x9520), 0, 0);
        enc.end();
        try std.testing.expectError(Error.UnsupportedOperation, cb.commitAsync());
        cb.release();
        g.hold.release();
    }

    // 4. Graph hold covers ONLY ReplayGraph's static .buffer bindings:
    //    - replay with addGraphHold + held patch succeeds;
    //    - adding an unheld eager setBuffer on the SAME CB is refused;
    //    - replay with an unheld patch is refused even with addGraphHold;
    //    - replay with static .buffer and NO addGraphHold is refused.
    {
        const Noop = struct {
            hold: Hold,
            fn onDrop(_: *Hold) void {}
        };
        var graph = qs.ReplayGraph.init(std.testing.allocator);
        defer graph.deinit();
        const pso: qs.Pipeline = .{
            .vt = &FakeBackend.vt_with_handler,
            .raw = @ptrFromInt(0x7777),
            .max_tg_threads = 256,
            .simd_width = 32,
            .static_tg_memory_bytes = null,
            .math_mode = .fast,
        };
        var cmd = graph.beginCmd();
        const static_t = try qs.Tensor.initContiguous(@ptrFromInt(0x9600), 0, null, &.{4}, .float32);
        try cmd.bindTensor(0, static_t); // static graph buffer
        try cmd.bindPatchSlot(1, 0); // dynamic patch slot 0
        try cmd.finish(qs.op_contract.mintTestTicket(), pso, .{ 1, 1, 1 }, .{ 32, 1, 1 }, true, false);

        var g = Noop{ .hold = Hold.init(Noop.onDrop, hc) };
        defer g.hold.release();
        var patch_hold = Noop{ .hold = Hold.init(Noop.onDrop, hc) };
        defer patch_hold.hold.release();

        var held_patch = try qs.Tensor.initContiguous(@ptrFromInt(0x9610), 0, null, &.{4}, .float32);
        held_patch.owner = &patch_hold.hold;
        const unheld_patch = try qs.Tensor.initContiguous(@ptrFromInt(0x9620), 0, null, &.{4}, .float32);

        // 4a: graph hold + held patch -> accepted.
        {
            var cb = try qs.CommandBuffer.beginWithHoldContext(stream, false, hc);
            const raw_cb = FakeBackend.g_last_cb.load(.acquire).?;
            defer std.heap.c_allocator.destroy(raw_cb);
            var enc = try cb.beginCompute();
            try enc.addGraphHold(&g.hold);
            try graph.replayWithMode(&enc, &.{held_patch}, .none);
            enc.end();
            try cb.commitAsync();
            cb.release();
            hc.waitForInflightHandlers();
        }
        // 4b: graph hold + replay + unheld eager bind on same CB -> refused.
        {
            var cb = try qs.CommandBuffer.beginWithHoldContext(stream, false, hc);
            const raw_cb = FakeBackend.g_last_cb.load(.acquire).?;
            defer std.heap.c_allocator.destroy(raw_cb);
            var enc = try cb.beginCompute();
            try enc.addGraphHold(&g.hold);
            try graph.replayWithMode(&enc, &.{held_patch}, .none);
            try enc.setBuffer(@ptrFromInt(0x9630), 0, 2);
            enc.end();
            try std.testing.expectError(Error.UnsupportedOperation, cb.commitAsync());
            cb.release();
        }
        // 4c: graph hold + replay with unheld patch -> refused.
        {
            var cb = try qs.CommandBuffer.beginWithHoldContext(stream, false, hc);
            const raw_cb = FakeBackend.g_last_cb.load(.acquire).?;
            defer std.heap.c_allocator.destroy(raw_cb);
            var enc = try cb.beginCompute();
            try enc.addGraphHold(&g.hold);
            try graph.replayWithMode(&enc, &.{unheld_patch}, .none);
            enc.end();
            try std.testing.expectError(Error.UnsupportedOperation, cb.commitAsync());
            cb.release();
        }
        // 4d: replay with static buffer and NO graph hold -> refused.
        {
            var cb = try qs.CommandBuffer.beginWithHoldContext(stream, false, hc);
            const raw_cb = FakeBackend.g_last_cb.load(.acquire).?;
            defer std.heap.c_allocator.destroy(raw_cb);
            var enc = try cb.beginCompute();
            try graph.replayWithMode(&enc, &.{held_patch}, .none);
            enc.end();
            try std.testing.expectError(Error.UnsupportedOperation, cb.commitAsync());
            cb.release();
        }
    }
}

// ── Test 7: Arena reuse gate & non-blocking deinit under handler ─────────────

test "residency #528: Arena reset/restore refuse Busy while open, wait while in-flight, and defer bufferRelease on deinit" {
    FakeBackend.reset();
    const hc = try createFakeHc();
    defer hc.destroy();

    const dev: qs.Device = .{ .vt = &FakeBackend.vt_with_handler, .raw = @ptrFromInt(0x1000), .info = .{ .backend = .metal }, .env = try qs.config.snapshot(), .facts = try sharedFakeFacts() };
    const stream: qs.Stream = .{ .vt = &FakeBackend.vt_with_handler, .raw = @ptrFromInt(0x2000) };

    var arena = try qs.Arena.initWithHoldContext(dev, 4096, hc);
    const t = try arena.allocTensor(&.{16}, .float32);
    try std.testing.expect(t.owner != null);
    const used_before = arena.used();
    const mark0 = arena.mark();

    var cb = try qs.CommandBuffer.beginWithHoldContext(stream, false, hc);
    const raw_cb = FakeBackend.g_last_cb.load(.acquire).?;
    defer std.heap.c_allocator.destroy(raw_cb);

    var enc = try cb.beginCompute();
    try enc.setTensor(t, 0);
    enc.end();

    // While open: reset and restore MUST refuse Busy and preserve offset.
    try std.testing.expectError(Error.Busy, arena.reset());
    try std.testing.expectError(Error.Busy, arena.restore(mark0));
    try std.testing.expectEqual(used_before, arena.used());

    try cb.commitAsync();

    // Background thread fires completion handler after 15 ms; reset waits until done.
    var fired: std.atomic.Value(bool) = .init(false);
    const Fire = struct {
        fcb: *FakeCb,
        flag: *std.atomic.Value(bool),
        fn run(self: @This()) void {
            _ = usleep(15_000);
            self.flag.store(true, .release);
            FakeBackend.fireCb(self.fcb, 0);
        }
    };
    const th = try std.Thread.spawn(.{}, Fire.run, .{Fire{ .fcb = raw_cb, .flag = &fired }});
    try arena.reset();
    try std.testing.expect(fired.load(.acquire));
    try std.testing.expectEqual(@as(usize, 0), arena.used());
    th.join();
    cb.release();

    // Non-blocking deinit while committed CB still holds the arena: bufferRelease runs ONLY in handler.
    const t2 = try arena.allocTensor(&.{8}, .float32);
    var cb2 = try qs.CommandBuffer.beginWithHoldContext(stream, false, hc);
    const raw_cb2 = FakeBackend.g_last_cb.load(.acquire).?;
    defer std.heap.c_allocator.destroy(raw_cb2);
    var enc2 = try cb2.beginCompute();
    try enc2.setTensor(t2, 0);
    enc2.end();
    try cb2.commitAsync();

    const rel_before = FakeBackend.g_buf_releases.load(.acquire);
    arena.deinit();
    try std.testing.expectEqual(rel_before, FakeBackend.g_buf_releases.load(.acquire));

    FakeBackend.fireCb(raw_cb2, 0);
    try std.testing.expectEqual(rel_before + 1, FakeBackend.g_buf_releases.load(.acquire));
    cb2.release();
}

// ── Test 8: WrapCache hold survives invalidateRange & deinit until handler ───

test "residency #528: WrapCache wrapped tensor stays live across invalidateRange and deinit until handler" {
    FakeBackend.reset();
    const hc = try createFakeHc();
    defer hc.destroy();

    const dev: qs.Device = .{ .vt = &FakeBackend.vt_with_handler, .raw = @ptrFromInt(0x1000), .info = .{ .backend = .metal }, .env = try qs.config.snapshot(), .facts = try sharedFakeFacts() };
    const stream: qs.Stream = .{ .vt = &FakeBackend.vt_with_handler, .raw = @ptrFromInt(0x2000) };

    var wraps = qs.WrapCache.initWithVTableAndHoldContext(std.testing.allocator, &FakeBackend.vt_with_handler, hc);
    var host_mem: [64]f32 align(16) = @splat(1.0);
    const t = try wraps.wrapTensor(dev, @ptrCast(&host_mem), &.{64}, .float32);
    try std.testing.expect(t.owner != null);

    var cb = try qs.CommandBuffer.beginWithHoldContext(stream, false, hc);
    const raw_cb = FakeBackend.g_last_cb.load(.acquire).?;
    defer std.heap.c_allocator.destroy(raw_cb);
    var enc = try cb.beginCompute();
    try enc.setTensor(t, 0);
    enc.end();
    try cb.commitAsync();

    const rel_before = FakeBackend.g_buf_releases.load(.acquire);
    wraps.invalidateRange(&host_mem, @sizeOf(@TypeOf(host_mem)));
    wraps.deinit();
    // Still held by in-flight CB: bufferRelease has NOT run yet!
    try std.testing.expectEqual(rel_before, FakeBackend.g_buf_releases.load(.acquire));

    FakeBackend.fireCb(raw_cb, 0);
    try std.testing.expectEqual(rel_before + 1, FakeBackend.g_buf_releases.load(.acquire));
    cb.release();
}

// ── Test 9: Cross-context Arena reuse wake (one decider: Hold.ctx, no cap) ───

test "residency #528: cross-context Arena.reset wakes cleanly across distinct HoldContexts (and >8 contexts)" {
    FakeBackend.reset();
    const hc_arena = try createFakeHc();
    defer hc_arena.destroy();
    const hc_cb = try createFakeHc();
    defer hc_cb.destroy();

    const dev: qs.Device = .{ .vt = &FakeBackend.vt_with_handler, .raw = @ptrFromInt(0x1000), .info = .{ .backend = .metal }, .env = try qs.config.snapshot(), .facts = try sharedFakeFacts() };
    const stream: qs.Stream = .{ .vt = &FakeBackend.vt_with_handler, .raw = @ptrFromInt(0x2000) };

    // 1. Arena owned by Context A (`hc_arena`), bound on CB owned by Context B (`hc_cb`).
    var arena_a = try qs.Arena.initWithHoldContext(dev, 4096, hc_arena);
    defer arena_a.deinit();
    // 2. Standalone Arena.init (fallback HoldContext, like DoubleBufferedScheduler) bound on `hc_cb`.
    var arena_fb = try qs.Arena.initWithHoldContext(dev, 4096, qs.lifecycle.hold.fallbackContext());
    defer arena_fb.deinit();

    // 3. Also bind 10 additional Arenas from 10 distinct HoldContexts in the SAME CB to prove
    //    no fixed context-count cap silently drops notifications.
    var extra_hcs: [10]*HoldContext = undefined;
    var extra_arenas: [10]qs.Arena = undefined;
    for (0..10) |i| {
        extra_hcs[i] = try createFakeHc();
        extra_arenas[i] = try qs.Arena.initWithHoldContext(dev, 4096, extra_hcs[i]);
    }
    defer {
        for (0..10) |i| {
            extra_arenas[i].deinit();
            extra_hcs[i].destroy();
        }
    }

    const t_a = try arena_a.allocTensor(&.{8}, .float32);
    const t_fb = try arena_fb.allocTensor(&.{8}, .float32);

    var cb = try qs.CommandBuffer.beginWithHoldContext(stream, false, hc_cb);
    const raw_cb = FakeBackend.g_last_cb.load(.acquire).?;
    defer std.heap.c_allocator.destroy(raw_cb);
    var enc = try cb.beginCompute();
    try enc.setTensor(t_a, 0);
    try enc.setTensor(t_fb, 1);
    for (0..10) |i| {
        const te = try extra_arenas[i].allocTensor(&.{4}, .float32);
        try enc.setTensor(te, @intCast(2 + i));
    }
    enc.end();
    try cb.commitAsync();

    var fired: std.atomic.Value(bool) = .init(false);
    const Waiter = struct {
        ar: *qs.Arena,
        done: *std.atomic.Value(bool),
        fn run(self: @This()) void {
            self.ar.reset() catch unreachable;
            self.done.store(true, .release);
        }
    };
    var done_a: std.atomic.Value(bool) = .init(false);
    var done_fb: std.atomic.Value(bool) = .init(false);
    var done_last: std.atomic.Value(bool) = .init(false);

    const t1 = try std.Thread.spawn(.{}, Waiter.run, .{Waiter{ .ar = &arena_a, .done = &done_a }});
    const t2 = try std.Thread.spawn(.{}, Waiter.run, .{Waiter{ .ar = &arena_fb, .done = &done_fb }});
    const t3 = try std.Thread.spawn(.{}, Waiter.run, .{Waiter{ .ar = &extra_arenas[9], .done = &done_last }});

    _ = usleep(15_000);
    try std.testing.expect(!done_a.load(.acquire));
    try std.testing.expect(!done_fb.load(.acquire));
    try std.testing.expect(!done_last.load(.acquire));

    fired.store(true, .release);
    FakeBackend.fireCb(raw_cb, 0);

    t1.join();
    t2.join();
    t3.join();
    try std.testing.expect(fired.load(.acquire));
    try std.testing.expect(done_a.load(.acquire));
    try std.testing.expect(done_fb.load(.acquire));
    try std.testing.expect(done_last.load(.acquire));
    cb.release();
}

// ── Test 10: Context.deinit drains pending handler BEFORE any wrap/pipeline/queue/dev free ──

test "residency #528: Context.deinit waits for pending handler before freeing wraps, pipelines, queue, or device" {
    const OrderFake = struct {
        var handler_done: std.atomic.Value(bool) = .init(false);
        var freed_before_handler: std.atomic.Value(bool) = .init(false);
        var buf_freed: std.atomic.Value(u32) = .init(0);
        var kernel_freed: std.atomic.Value(u32) = .init(0);
        var stream_freed: std.atomic.Value(u32) = .init(0);
        var dev_freed: std.atomic.Value(u32) = .init(0);
        var captured_cb: std.atomic.Value(?*FakeCb) = .init(null);

        fn reset() void {
            handler_done.store(false, .release);
            freed_before_handler.store(false, .release);
            buf_freed.store(0, .release);
            kernel_freed.store(0, .release);
            stream_freed.store(0, .release);
            dev_freed.store(0, .release);
            captured_cb.store(null, .release);
        }

        fn noteFree(counter: *std.atomic.Value(u32)) void {
            if (!handler_done.load(.acquire)) {
                freed_before_handler.store(true, .release);
            }
            _ = counter.fetchAdd(1, .acq_rel);
        }

        fn deviceRelease(_: *anyopaque) void {
            noteFree(&dev_freed);
        }
        fn streamRelease(_: *anyopaque) void {
            noteFree(&stream_freed);
        }
        fn bufferRelease(_: *anyopaque) void {
            noteFree(&buf_freed);
        }
        fn kernelRelease(_: *anyopaque) void {
            noteFree(&kernel_freed);
        }
        fn kernelCompile(_: *anyopaque, _: hal.KernelLanguage, _: []const u8, _: [:0]const u8, _: qs.types.MathMode) Error!hal.CompiledKernel {
            return .{ .raw = @ptrFromInt(0x7001), .max_threads_per_block = 256, .warp_size = 32, .static_tg_memory_bytes = null };
        }
        fn cmdBegin(_: *anyopaque, _: bool) Error!*anyopaque {
            const fcb = std.heap.c_allocator.create(FakeCb) catch return Error.OutOfMemory;
            fcb.* = .{};
            captured_cb.store(fcb, .release);
            return @ptrCast(fcb);
        }
        fn cmdAddCompletedHandler(raw: *anyopaque, cb_fn: hal.CmdCompletedFn, ctx: ?*anyopaque) Error!void {
            const fcb: *FakeCb = @ptrCast(@alignCast(raw));
            fcb.handler_fn = cb_fn;
            fcb.handler_ctx = ctx;
        }
        fn cmdCommitAsync(raw: *anyopaque) Error!void {
            const fcb: *FakeCb = @ptrCast(@alignCast(raw));
            fcb.committed.store(true, .release);
        }
        fn onUserCb(raw: ?*anyopaque, _: c_int) callconv(.c) void {
            _ = raw;
            handler_done.store(true, .release);
        }

        const vt: hal.VTable = blk: {
            var v = FakeBackend.vt_with_handler;
            v.deviceRelease = deviceRelease;
            v.streamRelease = streamRelease;
            v.bufferRelease = bufferRelease;
            v.kernelCompile = kernelCompile;
            v.kernelRelease = kernelRelease;
            v.cmdBegin = cmdBegin;
            v.cmdAddCompletedHandler = cmdAddCompletedHandler;
            v.cmdCommitAsync = cmdCommitAsync;
            break :blk v;
        };
    };

    OrderFake.reset();
    const hc = try createFakeHc();
    var ctx: qs.Context = .{
        .allocator = std.testing.allocator,
        .dev = .{ .vt = &OrderFake.vt, .raw = @ptrFromInt(0x1000), .info = .{ .backend = .metal }, .env = try qs.config.snapshot(), .facts = try sharedFakeFacts() },
        .queue = .{ .vt = &OrderFake.vt, .raw = @ptrFromInt(0x2000) },
        .pipelines = qs.PipelineCache.init(std.testing.allocator),
        .wraps = qs.WrapCache.initWithVTableAndHoldContext(std.testing.allocator, &OrderFake.vt, hc),
        .hold_ctx = hc,
    };

    // Populate wraps AND pipelines so Context.deinit must free all four: wraps, pipelines, queue, dev.
    var host_mem: [16]f32 align(16) = @splat(1.0);
    const wrapped_t = try ctx.wraps.wrapTensor(ctx.dev, @ptrCast(&host_mem), &.{16}, .float32);
    _ = try ctx.pipelines.getOrCompile(ctx.dev, "kernel void k() {}", "k", .precise);

    var cb = try ctx.beginCommandBuffer(true);
    const raw_cb = OrderFake.captured_cb.load(.acquire).?;
    defer std.heap.c_allocator.destroy(raw_cb);
    try cb.addCompletedHandler(OrderFake.onUserCb, null);
    var enc = try cb.beginCompute();
    try enc.setTensor(wrapped_t, 0);
    enc.end();
    try cb.commitAsync();
    cb.release();

    // Background thread sleeps 15 ms before running the completion handler.
    const th = try std.Thread.spawn(.{}, struct {
        fn run(fcb: *FakeCb) void {
            _ = usleep(15_000);
            if (fcb.handler_fn) |f| f(fcb.handler_ctx, 0);
        }
    }.run, .{raw_cb});

    // Context.deinit MUST block until handler_done is true BEFORE releasing wraps/pipelines/queue/dev!
    ctx.deinit();

    // Assert BEFORE th.join() so removing waitForInflightHandlers in Context.deinit is always caught.
    try std.testing.expect(OrderFake.handler_done.load(.acquire));
    try std.testing.expect(!OrderFake.freed_before_handler.load(.acquire));
    try std.testing.expectEqual(@as(u32, 1), OrderFake.buf_freed.load(.acquire));
    try std.testing.expectEqual(@as(u32, 1), OrderFake.kernel_freed.load(.acquire));
    try std.testing.expectEqual(@as(u32, 1), OrderFake.stream_freed.load(.acquire));
    try std.testing.expectEqual(@as(u32, 1), OrderFake.dev_freed.load(.acquire));
    th.join();
}

// ── Test 11: Completion-thread hook wakes blocked waitForReuse across commitAndWait and commitAsync ──

test "residency #528: commitAndWait and commitAsync wake blocked waitForReuse via completion hook" {
    const dev: qs.Device = .{ .vt = &FakeBackend.vt_with_handler, .raw = @ptrFromInt(0x1000), .info = .{ .backend = .metal }, .env = try qs.config.snapshot(), .facts = try sharedFakeFacts() };
    const stream: qs.Stream = .{ .vt = &FakeBackend.vt_with_handler, .raw = @ptrFromInt(0x2000) };

    inline for (.{ true, false }) |use_commit_and_wait| {
        FakeBackend.reset();
        FakeBackend.g_wait_delay_us.store(30_000, .release);
        const th = try FakeBackend.startWorker();
        defer FakeBackend.stopWorker(th);

        const hc = try createFakeHc();
        defer hc.destroy();

        var arena = try qs.Arena.initWithHoldContext(dev, 4096, hc);
        defer arena.deinit();
        const t = try arena.allocTensor(&.{8}, .float32);

        var cb = try qs.CommandBuffer.beginWithHoldContext(stream, false, hc);
        const raw_cb = FakeBackend.g_last_cb.load(.acquire).?;
        defer std.heap.c_allocator.destroy(raw_cb);
        var enc = try cb.beginCompute();
        try enc.setTensor(t, 0);
        enc.end();

        // Thread A runs commitAndWait / commitAsync while completion worker sleeps 30 ms;
        // Thread B blocks in arena.reset() and MUST be woken when the hook drops holds.
        const Committer = struct {
            cb_ptr: *qs.CommandBuffer,
            fn run(self: @This()) void {
                if (use_commit_and_wait) {
                    _ = self.cb_ptr.commitAndWait() catch unreachable;
                } else {
                    self.cb_ptr.commitAsync() catch unreachable;
                }
            }
        };
        const t_commit = try std.Thread.spawn(.{}, Committer.run, .{Committer{ .cb_ptr = &cb }});
        while (arena.ownerHold().?.gpuCount() == 0 and !raw_cb.done.load(.acquire)) {
            std.Thread.yield() catch {};
        }
        try arena.reset();
        t_commit.join();
        if (!use_commit_and_wait) cb.release();
        hc.waitForInflightHandlers();
        try std.testing.expectEqual(@as(usize, 0), arena.used());
    }
}

// ── Test 12: NOT_TERMINAL completion leaves holds held, faults every touched HoldContext, and wakes sleepers ──

test "residency #528: NOT_TERMINAL completion leaks holds safely, marks all touched HoldContexts faulted, and wakes sleeping waiters" {
    const dev: qs.Device = .{ .vt = &FakeBackend.vt_with_handler, .raw = @ptrFromInt(0x1000), .info = .{ .backend = .metal }, .env = try qs.config.snapshot(), .facts = try sharedFakeFacts() };
    const stream: qs.Stream = .{ .vt = &FakeBackend.vt_with_handler, .raw = @ptrFromInt(0x2000) };

    inline for (.{ true, false }) |use_commit_and_wait| {
        FakeBackend.reset();
        FakeBackend.g_handler_status.store(hal.CMD_STATUS_NOT_TERMINAL, .release);
        FakeBackend.g_wait_delay_us.store(30_000, .release);
        const th = try FakeBackend.startWorker();
        defer FakeBackend.stopWorker(th);

        const hc_arena = try createFakeHc();
        defer hc_arena.destroy();
        const hc_cb = try createFakeHc();
        defer hc_cb.destroy();

        var arena = try qs.Arena.initWithHoldContext(dev, 4096, hc_arena);
        const hold = arena.ownerHold().?;
        const t = try arena.allocTensor(&.{8}, .float32);

        var cb = try qs.CommandBuffer.beginWithHoldContext(stream, false, hc_cb);
        const raw_cb = FakeBackend.g_last_cb.load(.acquire).?;
        defer std.heap.c_allocator.destroy(raw_cb);
        var enc = try cb.beginCompute();
        try enc.setTensor(t, 0);
        enc.end();

        // Start committer on Thread A while completion worker delays 30 ms then fires NOT_TERMINAL.
        var commit_err: ?Error = null;
        const Committer = struct {
            cb_ptr: *qs.CommandBuffer,
            err_out: *?Error,
            fn run(self: @This()) void {
                if (use_commit_and_wait) {
                    _ = self.cb_ptr.commitAndWait() catch |e| {
                        self.err_out.* = e;
                    };
                } else {
                    self.cb_ptr.commitAsync() catch |e| {
                        self.err_out.* = e;
                    };
                }
            }
        };
        const t_commit = try std.Thread.spawn(.{}, Committer.run, .{Committer{
            .cb_ptr = &cb,
            .err_out = &commit_err,
        }});

        // Wait until holds are promoted to GPU (open_holds == 0, gpu_holds == 1) so arena.reset()
        // enters `waitGpuHoldsZero` and sleeps BEFORE NOT_TERMINAL fires!
        while (hold.openCount() > 0 or hold.gpuCount() == 0) {
            std.Thread.yield() catch {};
        }

        // Main thread sleeps in arena.reset() on hc_arena; NOT_TERMINAL MUST mark hc_arena faulted
        // and broadcast hc_arena.cv so this wakes up with CommandBufferExecutionFailed!
        try std.testing.expectError(Error.CommandBufferExecutionFailed, arena.reset());
        t_commit.join();
        hc_cb.waitForInflightHandlers();

        try std.testing.expect(hc_cb.isFaulted());
        try std.testing.expect(hc_arena.isFaulted());
        // Holds were NOT dropped (safe leak when GPU completion is unproven).
        try std.testing.expectEqual(@as(u32, 1), hold.gpuCount());
        try std.testing.expectEqual(@as(u32, 0), FakeBackend.g_buf_releases.load(.acquire));

        if (use_commit_and_wait) {
            try std.testing.expectEqual(@as(?Error, Error.CommandBufferExecutionFailed), commit_err);
        } else {
            try std.testing.expectEqual(@as(?Error, null), commit_err);
            try std.testing.expectError(Error.CommandBufferExecutionFailed, cb.wait());
            try std.testing.expectEqual(@as(u32, 1), FakeBackend.g_cmd_waits.load(.acquire));
        }

        // Subsequent reuse attempts also immediately return CommandBufferExecutionFailed (no hang).
        try std.testing.expectError(Error.CommandBufferExecutionFailed, arena.reset());

        // Drop CPU ref on arena: buffer still stays alive (held by faulted CB, zero UAF).
        arena.deinit();
        try std.testing.expectEqual(@as(u32, 0), FakeBackend.g_buf_releases.load(.acquire));
    }
}

// ── Test 13: Hold keeps its HoldContext alive past Context.deinit (TSan-clean) ──

test "residency #528: cross-context Hold keeps owner HoldContext alive past owner Context.deinit" {
    FakeBackend.reset();
    const hc_a = try createFakeHc();
    const hc_b = try createFakeHc();
    defer hc_b.destroy();

    const dev: qs.Device = .{ .vt = &FakeBackend.vt_with_handler, .raw = @ptrFromInt(0x1000), .info = .{ .backend = .metal }, .env = try qs.config.snapshot(), .facts = try sharedFakeFacts() };
    const stream: qs.Stream = .{ .vt = &FakeBackend.vt_with_handler, .raw = @ptrFromInt(0x2000) };

    var ctx_a: qs.Context = .{
        .allocator = std.testing.allocator,
        .dev = dev,
        .queue = stream,
        .pipelines = qs.PipelineCache.init(std.testing.allocator),
        .wraps = qs.WrapCache.initWithVTableAndHoldContext(std.testing.allocator, &FakeBackend.vt_with_handler, hc_a),
        .hold_ctx = hc_a,
    };

    var arena_a = try ctx_a.createArena(4096);
    const t_a = try arena_a.allocTensor(&.{8}, .float32);

    // Bind ctx_a's arena into a CB owned by ctx_b (`hc_b`).
    var cb_b = try qs.CommandBuffer.beginWithHoldContext(stream, false, hc_b);
    const raw_cb_b = FakeBackend.g_last_cb.load(.acquire).?;
    defer std.heap.c_allocator.destroy(raw_cb_b);
    var enc_b = try cb_b.beginCompute();
    try enc_b.setTensor(t_a, 0);
    enc_b.end();
    try cb_b.commitAsync();

    // Drop BOTH `arena_a` and its owning `ctx_a` FIRST while `cb_b` is still in flight!
    // `ctx_a.deinit()` waits only on `hc_a` (0 handlers) and unrefs `hc_a`.
    // Because `arena_a`'s Hold retained `hc_a`, `hc_a` stays alive until `cb_b`'s handler finishes waking it.
    arena_a.deinit();
    ctx_a.deinit();
    try std.testing.expectEqual(@as(u32, 0), FakeBackend.g_buf_releases.load(.acquire));

    // Now fire `cb_b`'s completion handler: drops `arena_a`, wakes `hc_a`, and frees `hc_a` last (zero UAF).
    FakeBackend.fireCb(raw_cb_b, 0);
    try std.testing.expectEqual(@as(u32, 1), FakeBackend.g_buf_releases.load(.acquire));
    cb_b.release();
}

// ── Test 14: Single completion sequence & duplicate addCompletedHandler refusal ──

test "residency #528: duplicate addCompletedHandler is refused and commitAndWait/commitAsync run completion sequence via hook" {
    const dev: qs.Device = .{ .vt = &FakeBackend.vt_with_handler, .raw = @ptrFromInt(0x1000), .info = .{ .backend = .metal }, .env = try qs.config.snapshot(), .facts = try sharedFakeFacts() };
    const stream: qs.Stream = .{ .vt = &FakeBackend.vt_with_handler, .raw = @ptrFromInt(0x2000) };

    const SeqState = struct {
        hold_dropped: std.atomic.Value(bool) = .init(false),
        cb_calls: std.atomic.Value(u32) = .init(0),
        cb_ran: std.atomic.Value(bool) = .init(false),
        cb_saw_drop: std.atomic.Value(bool) = .init(false),
    };
    const Res = struct {
        hold: Hold,
        st: *SeqState,
        fn onDrop(h: *Hold) void {
            const self: *@This() = @fieldParentPtr("hold", h);
            self.st.hold_dropped.store(true, .release);
        }
    };
    const onCb = struct {
        fn call(raw: ?*anyopaque, status: c_int) callconv(.c) void {
            const st: *SeqState = @ptrCast(@alignCast(raw.?));
            _ = st.cb_calls.fetchAdd(1, .acq_rel);
            st.cb_saw_drop.store(st.hold_dropped.load(.acquire), .release);
            st.cb_ran.store(true, .release);
            std.debug.assert(status == 0);
        }
    }.call;

    // 1. Duplicate addCompletedHandler on the same CB is refused with UnsupportedOperation,
    //    and releasing an uncommitted CB never invokes the registered user callback.
    {
        FakeBackend.reset();
        const hc = try createFakeHc();
        defer hc.destroy();
        var cb = try qs.CommandBuffer.beginWithHoldContext(stream, false, hc);
        const raw_cb = FakeBackend.g_last_cb.load(.acquire).?;
        defer std.heap.c_allocator.destroy(raw_cb);
        var st: SeqState = .{};
        try cb.addCompletedHandler(onCb, &st);
        try std.testing.expectError(Error.UnsupportedOperation, cb.addCompletedHandler(onCb, &st));
        cb.release();
        try std.testing.expectEqual(@as(u32, 0), st.cb_calls.load(.acquire));
        try std.testing.expect(!st.cb_ran.load(.acquire));
        try std.testing.expectEqual(@as(u32, 0), FakeBackend.g_hook_calls.load(.acquire));
    }

    // 2. Both commitAndWait and commitAsync run the single completion sequence via the hook:
    //    holds drop strictly BEFORE the registered user callback runs!
    inline for (.{ true, false }) |use_commit_and_wait| {
        FakeBackend.reset();
        const th = try FakeBackend.startWorker();
        defer FakeBackend.stopWorker(th);
        const hc = try createFakeHc();
        defer hc.destroy();
        _ = dev;

        var st: SeqState = .{};
        var res = Res{ .hold = Hold.init(Res.onDrop, hc), .st = &st };
        var t = try qs.Tensor.initContiguous(@ptrFromInt(0x9700), 0, null, &.{4}, .float32);
        t.owner = &res.hold;

        var cb = try qs.CommandBuffer.beginWithHoldContext(stream, false, hc);
        const raw_cb = FakeBackend.g_last_cb.load(.acquire).?;
        defer std.heap.c_allocator.destroy(raw_cb);

        try cb.addCompletedHandler(onCb, &st);
        var enc = try cb.beginCompute();
        try enc.setTensor(t, 0);
        enc.end();
        // Drop CPU ref before commit so `releaseAllGpu` triggers `Res.onDrop` (last ref).
        res.hold.release();

        if (use_commit_and_wait) {
            _ = try cb.commitAndWait();
        } else {
            try cb.commitAsync();
            cb.release();
        }
        hc.waitForInflightHandlers();
        try std.testing.expect(st.hold_dropped.load(.acquire));
        try std.testing.expect(st.cb_ran.load(.acquire));
        try std.testing.expect(st.cb_saw_drop.load(.acquire));
    }
}

// ── Test 16: llm.Step checked Busy refusal (no silent mark leak) ─────────────

test "residency #528: llm.Step.begin and Step.finish refuse Busy without leaking arena mark" {
    FakeBackend.reset();
    const hc = try createFakeHc();
    defer hc.destroy();
    var ctx: qs.Context = .{
        .allocator = std.testing.allocator,
        .dev = .{ .vt = &FakeBackend.vt_with_handler, .raw = @ptrFromInt(0x1000), .info = .{ .backend = .metal }, .env = try qs.config.snapshot(), .facts = try sharedFakeFacts() },
        .queue = .{ .vt = &FakeBackend.vt_with_handler, .raw = @ptrFromInt(0x2000) },
        .pipelines = qs.PipelineCache.init(std.testing.allocator),
        .wraps = qs.WrapCache.initWithVTableAndHoldContext(std.testing.allocator, &FakeBackend.vt_with_handler, hc),
        .hold_ctx = hc,
    };
    defer {
        ctx.wraps.deinit();
        ctx.pipelines.deinit();
    }

    var scratch = try ctx.createArena(4096);
    defer scratch.deinit();
    const base_t = try scratch.allocTensor(&.{8}, .float32);
    const base_used = scratch.used();

    // 1. Another open CB holding `scratch` causes Step.begin to fail with Error.Busy.
    {
        var other_cb = try ctx.beginCommandBuffer(false);
        const raw_other = FakeBackend.g_last_cb.load(.acquire).?;
        defer std.heap.c_allocator.destroy(raw_other);
        var other_enc = try other_cb.beginCompute();
        try other_enc.setTensor(base_t, 0);
        other_enc.end();
        try std.testing.expectError(Error.Busy, quickllm.llm.Step.begin(&ctx, &scratch));
        other_cb.release();
    }

    // 2. Step.finish refuses Error.Busy (preserving scratch.used() and step.mark) if a second
    //    uncommitted CB grabs `scratch`, and succeeds once that second CB is released.
    {
        var step = try quickllm.llm.Step.begin(&ctx, &scratch);
        const extra_t = try scratch.allocTensor(&.{8}, .float32);
        try std.testing.expect(scratch.used() > base_used);

        var other_cb = try ctx.beginCommandBuffer(false);
        const raw_other = FakeBackend.g_last_cb.load(.acquire).?;
        defer std.heap.c_allocator.destroy(raw_other);
        var other_enc = try other_cb.beginCompute();
        try other_enc.setTensor(extra_t, 0);
        other_enc.end();

        try std.testing.expectError(Error.Busy, step.finish());
        try std.testing.expect(step.mark != null);
        try std.testing.expect(scratch.used() > base_used);

        other_cb.release();
        try step.finish();
        try std.testing.expect(step.mark == null);
        try std.testing.expectEqual(base_used, scratch.used());
    }
}

// ── Test 17: WrapCache.wrapExternal OOM ref balance & faulted error reporting ─

test "residency #528: WrapCache.wrapExternal releases HoldContext ref on map.put OOM and faulted reset reports execution failure" {
    // 1. WrapCache.wrapExternal OOM on map.put must release BOTH the wrapped buffer AND the
    //    HoldContext ref taken by Hold.init (zero HoldContext ref leak).
    {
        FakeBackend.reset();
        const hc = try createFakeHc();
        defer hc.destroy();
        try std.testing.expectEqual(@as(u32, 1), hc.refs.load(.acquire));

        var failing = std.testing.FailingAllocator.init(std.testing.allocator, .{ .fail_index = 0 });
        var wraps = qs.WrapCache.initWithVTableAndHoldContext(failing.allocator(), &FakeBackend.vt_with_handler, hc);
        defer wraps.deinit();

        const dev: qs.Device = .{ .vt = &FakeBackend.vt_with_handler, .raw = @ptrFromInt(0x1000), .info = .{ .backend = .metal }, .env = try qs.config.snapshot(), .facts = try sharedFakeFacts() };
        var data: [16]f32 align(64) = @splat(1.0);
        try std.testing.expectError(Error.OutOfMemory, wraps.wrapExternal(dev, &data, @sizeOf(@TypeOf(data))));
        try std.testing.expectEqual(@as(u32, 1), FakeBackend.g_buf_releases.load(.acquire));
        try std.testing.expectEqual(@as(u32, 1), hc.refs.load(.acquire));
    }

    // 2. After a NOT_TERMINAL completion leaves `arena` held with `hc` faulted (`gpu_holds > 0`, `hc.isFaulted`),
    //    `llm.Step.finish()` returns `Error.CommandBufferExecutionFailed` (preserving `step.mark`).
    {
        FakeBackend.reset();
        FakeBackend.g_handler_status.store(hal.CMD_STATUS_NOT_TERMINAL, .release);
        const th = try FakeBackend.startWorker();
        defer FakeBackend.stopWorker(th);

        const hc = try createFakeHc();
        defer hc.destroy();
        var ctx: qs.Context = .{
            .allocator = std.testing.allocator,
            .dev = .{ .vt = &FakeBackend.vt_with_handler, .raw = @ptrFromInt(0x1000), .info = .{ .backend = .metal }, .env = try qs.config.snapshot(), .facts = try sharedFakeFacts() },
            .queue = .{ .vt = &FakeBackend.vt_with_handler, .raw = @ptrFromInt(0x2000) },
            .pipelines = qs.PipelineCache.init(std.testing.allocator),
            .wraps = qs.WrapCache.initWithVTableAndHoldContext(std.testing.allocator, &FakeBackend.vt_with_handler, hc),
            .hold_ctx = hc,
        };
        defer {
            ctx.wraps.deinit();
            ctx.pipelines.deinit();
        }

        var arena = try ctx.createArena(4096);
        defer arena.deinit();
        var step = try quickllm.llm.Step.begin(&ctx, &arena);
        const t = try arena.allocTensor(&.{8}, .float32);

        // Bind `arena` into a CB whose completion reports NOT_TERMINAL: hold stays at gpu_holds=1 and hc faults.
        var bad_cb = try ctx.beginCommandBuffer(false);
        const raw_bad = FakeBackend.g_last_cb.load(.acquire).?;
        defer std.heap.c_allocator.destroy(raw_bad);
        var enc = try bad_cb.beginCompute();
        try enc.setTensor(t, 0);
        enc.end();
        try std.testing.expectError(Error.CommandBufferExecutionFailed, bad_cb.commitAndWait());
        hc.waitForInflightHandlers();

        try std.testing.expectError(Error.CommandBufferExecutionFailed, step.finish());
        try std.testing.expect(step.mark != null);
        // Best-effort teardown on a lost context: `Step.deinit()` must swallow
        // `CommandBufferExecutionFailed` without panicking even in safety builds.
        step.deinit();
    }
}

// ── Test 18: In-flight command-buffer capacity bound keeps pool allocations bounded ──

test "residency #528: commitAsync waitForCapacity bounds in-flight CBs to MAX_INFLIGHT_CBS+1 and bounds MemPool fresh allocations" {
    const SlowCb = struct {
        handler_fn: ?hal.CmdCompletedFn = null,
        handler_ctx: ?*anyopaque = null,
    };
    const SlowWorker = struct {
        var mu: std.c.pthread_mutex_t = std.c.PTHREAD_MUTEX_INITIALIZER;
        var cv: std.c.pthread_cond_t = std.c.PTHREAD_COND_INITIALIZER;
        var stop_flag: bool = false;
        var queue: [256]*SlowCb = undefined;
        var head: usize = 0;
        var tail: usize = 0;
        var hc_ptr: ?*HoldContext = null;
        var fresh_allocs: std.atomic.Value(u32) = .init(0);
        var max_inflight: std.atomic.Value(u32) = .init(0);
        var next_buf_id: std.atomic.Value(usize) = .init(0x50000);

        fn reset(hc: *HoldContext) void {
            mu = std.c.PTHREAD_MUTEX_INITIALIZER;
            cv = std.c.PTHREAD_COND_INITIALIZER;
            stop_flag = false;
            head = 0;
            tail = 0;
            hc_ptr = hc;
            fresh_allocs.store(0, .release);
            max_inflight.store(0, .release);
        }

        fn workerMain() void {
            while (true) {
                var item: ?*SlowCb = null;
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
                    // Simulate GPU work slower than CPU encoding (1.5 ms per CB).
                    _ = usleep(1_500);
                    if (cb.handler_fn) |f| {
                        f(cb.handler_ctx, 0);
                    }
                    std.heap.c_allocator.destroy(cb);
                }
            }
        }

        fn bufferAlloc(_: *anyopaque, len: usize, domain: qs.MemoryDomain) Error!hal.RawBuffer {
            _ = fresh_allocs.fetchAdd(1, .acq_rel);
            const id = next_buf_id.fetchAdd(0x1000, .monotonic);
            return .{ .raw = @ptrFromInt(id), .host_ptr = null, .len = len, .domain = domain };
        }
        fn bufferRelease(_: *anyopaque) void {}
        fn eventCreate(_: *anyopaque) Error!*anyopaque {
            return @ptrFromInt(0x7000);
        }
        fn eventRelease(_: *anyopaque) void {}
        fn eventValue(_: *anyopaque) u64 {
            return 0;
        }
        fn cmdBegin(_: *anyopaque, _: bool) Error!*anyopaque {
            const cb = std.heap.c_allocator.create(SlowCb) catch return Error.OutOfMemory;
            cb.* = .{};
            return @ptrCast(cb);
        }
        fn cmdBeginCompute(_: *anyopaque) Error!*anyopaque {
            return @ptrFromInt(0x8000);
        }
        fn encSetBuffer(_: *anyopaque, _: *anyopaque, _: usize, _: u32) void {}
        fn encEnd(_: *anyopaque) void {}
        fn cmdAddCompletedHandler(raw: *anyopaque, cb_fn: hal.CmdCompletedFn, ctx: ?*anyopaque) Error!void {
            const cb: *SlowCb = @ptrCast(@alignCast(raw));
            cb.handler_fn = cb_fn;
            cb.handler_ctx = ctx;
        }
        fn cmdCommitAsync(raw: *anyopaque) Error!void {
            const cb: *SlowCb = @ptrCast(@alignCast(raw));
            if (hc_ptr) |hc| {
                const cur = hc.inflightHandlers();
                _ = max_inflight.fetchMax(cur, .acq_rel);
            }
            _ = std.c.pthread_mutex_lock(&mu);
            queue[tail % queue.len] = cb;
            tail += 1;
            _ = std.c.pthread_cond_signal(&cv);
            _ = std.c.pthread_mutex_unlock(&mu);
        }
        fn cmdRelease(_: *anyopaque) void {}
    };

    var vt: hal.VTable = FakeBackend.vt_with_handler;
    vt.bufferAlloc = SlowWorker.bufferAlloc;
    vt.bufferRelease = SlowWorker.bufferRelease;
    vt.eventCreate = SlowWorker.eventCreate;
    vt.eventRelease = SlowWorker.eventRelease;
    vt.eventValue = SlowWorker.eventValue;
    vt.cmdBegin = SlowWorker.cmdBegin;
    vt.cmdBeginCompute = SlowWorker.cmdBeginCompute;
    vt.encSetBuffer = SlowWorker.encSetBuffer;
    vt.encEnd = SlowWorker.encEnd;
    vt.cmdAddCompletedHandler = SlowWorker.cmdAddCompletedHandler;
    vt.cmdCommitAsync = SlowWorker.cmdCommitAsync;
    vt.cmdRelease = SlowWorker.cmdRelease;

    const hc = try createFakeHc();
    defer hc.destroy();
    SlowWorker.reset(hc);

    const dev: qs.Device = .{ .vt = &vt, .raw = @ptrFromInt(0x1000), .info = .{ .backend = .cuda }, .env = try qs.config.snapshot() };
    const stream: qs.Stream = .{ .vt = &vt, .raw = @ptrFromInt(0x2000) };
    var pool = try qs.pool.MemPool.initWithHoldContext(std.testing.allocator, dev, stream, hc);
    defer pool.deinit();

    const PoolBox = struct {
        hold: Hold,
        pool_ptr: *qs.pool.MemPool,
        pb: qs.pool.PooledBuf,
        fn onDrop(h: *Hold) void {
            const self: *@This() = @fieldParentPtr("hold", h);
            self.pool_ptr.release(self.pb);
            std.heap.c_allocator.destroy(self);
        }
    };

    const th = try std.Thread.spawn(.{}, SlowWorker.workerMain, .{});
    defer {
        _ = std.c.pthread_mutex_lock(&SlowWorker.mu);
        SlowWorker.stop_flag = true;
        _ = std.c.pthread_cond_broadcast(&SlowWorker.cv);
        _ = std.c.pthread_mutex_unlock(&SlowWorker.mu);
        th.join();
    }

    const total_commits: usize = 100;
    for (0..total_commits) |_| {
        const pb = try pool.acquireForGpu(65536);
        const box = try std.heap.c_allocator.create(PoolBox);
        box.* = .{
            .hold = Hold.init(PoolBox.onDrop, hc),
            .pool_ptr = &pool,
            .pb = pb,
        };
        var t = try qs.Tensor.initContiguous(pb.buf.raw, 0, null, &.{16384}, .float32);
        t.owner = &box.hold;

        var cb = try qs.CommandBuffer.beginWithHoldContext(stream, false, hc);
        var enc = try cb.beginCompute();
        try enc.setTensor(t, 0);
        enc.end();
        try cb.commitAsync();
        cb.release();
        // Drop CPU ref immediately so `pb` returns to `MemPool` strictly via the GPU completion handler.
        box.hold.release();
    }

    hc.waitForInflightHandlers();

    const max_inf = SlowWorker.max_inflight.load(.acquire);
    const allocs = SlowWorker.fresh_allocs.load(.acquire);
    // In-flight handlers must never exceed MAX_INFLIGHT_CBS + 1 (the cap plus the commit that waits).
    try std.testing.expect(max_inf <= HoldContext.MAX_INFLIGHT_CBS + 1);
    try std.testing.expect(max_inf >= HoldContext.MAX_INFLIGHT_CBS);
    // 100 sequential commits with slow GPU completion must reuse slabs rather than allocating 100.
    try std.testing.expect(allocs <= 20);
}

// ── Test 19: Terminal fault drops holds (context healthy); NOT_TERMINAL loses context ──

test "residency #528: terminal GPU fault drops holds and keeps context healthy; NOT_TERMINAL leaks holds, loses context, and runs callback" {
    const stream: qs.Stream = .{ .vt = &FakeBackend.vt_with_handler, .raw = @ptrFromInt(0x2000) };
    const Res = struct {
        hold: Hold,
        dropped: std.atomic.Value(bool) = .init(false),
        fn onDrop(h: *Hold) void {
            const self: *@This() = @fieldParentPtr("hold", h);
            self.dropped.store(true, .release);
        }
    };
    const CbRec = struct {
        calls: std.atomic.Value(u32) = .init(0),
        last_status: std.atomic.Value(c_int) = .init(99),
        fn onDone(raw: ?*anyopaque, status: c_int) callconv(.c) void {
            const self: *@This() = @ptrCast(@alignCast(raw.?));
            self.last_status.store(status, .release);
            _ = self.calls.fetchAdd(1, .acq_rel);
        }
    };

    // Case A: terminal GPU fault (status = -1, e.g. Metal MTLCommandBufferStatusError).
    // Holds drop normally, context stays healthy, callback runs with -1, reuse gate succeeds.
    {
        FakeBackend.reset();
        const hc = try createFakeHc();
        defer hc.destroy();

        var res = Res{ .hold = Hold.init(Res.onDrop, hc) };
        var t = try qs.Tensor.initContiguous(@ptrFromInt(0x9800), 0, null, &.{4}, .float32);
        t.owner = &res.hold;

        var rec: CbRec = .{};
        var cb = try qs.CommandBuffer.beginWithHoldContext(stream, false, hc);
        const raw_cb = FakeBackend.g_last_cb.load(.acquire).?;
        defer std.heap.c_allocator.destroy(raw_cb);
        try cb.addCompletedHandler(CbRec.onDone, &rec);
        var enc = try cb.beginCompute();
        try enc.setTensor(t, 0);
        enc.end();
        try cb.commitAsync();

        FakeBackend.fireCb(raw_cb, -1);

        try std.testing.expectEqual(@as(u32, 1), rec.calls.load(.acquire));
        try std.testing.expectEqual(@as(c_int, -1), rec.last_status.load(.acquire));
        try std.testing.expectEqual(@as(u32, 0), res.hold.gpuCount());
        try std.testing.expect(!hc.isFaulted());
        try res.hold.waitForReuse();
        res.hold.release();
        try std.testing.expect(res.dropped.load(.acquire));
        cb.release();
    }

    // Case B: CMD_STATUS_NOT_TERMINAL (-2).
    // Holds stay elevated, every touched context becomes permanently lost, callback still runs
    // once with -2, held resource reuse fails with CommandBufferExecutionFailed, while an unheld
    // resource (gpu_holds == 0) on the same lost context still reuses normally.
    {
        FakeBackend.reset();
        const hc_cb = try createFakeHc();
        defer hc_cb.destroy();
        const hc_res = try createFakeHc();
        defer hc_res.destroy();

        var held = Res{ .hold = Hold.init(Res.onDrop, hc_res) };
        var idle = Res{ .hold = Hold.init(Res.onDrop, hc_res) };
        var t = try qs.Tensor.initContiguous(@ptrFromInt(0x9810), 0, null, &.{4}, .float32);
        t.owner = &held.hold;

        var rec: CbRec = .{};
        var cb = try qs.CommandBuffer.beginWithHoldContext(stream, false, hc_cb);
        const raw_cb = FakeBackend.g_last_cb.load(.acquire).?;
        defer std.heap.c_allocator.destroy(raw_cb);
        try cb.addCompletedHandler(CbRec.onDone, &rec);
        var enc = try cb.beginCompute();
        try enc.setTensor(t, 0);
        enc.end();
        try cb.commitAsync();

        FakeBackend.fireCb(raw_cb, hal.CMD_STATUS_NOT_TERMINAL);

        try std.testing.expectEqual(@as(u32, 1), rec.calls.load(.acquire));
        try std.testing.expectEqual(hal.CMD_STATUS_NOT_TERMINAL, rec.last_status.load(.acquire));
        try std.testing.expectEqual(@as(u32, 1), held.hold.gpuCount());
        try std.testing.expect(hc_cb.isFaulted());
        try std.testing.expect(hc_res.isFaulted());
        try std.testing.expectError(Error.CommandBufferExecutionFailed, held.hold.waitForReuse());
        // Unheld resource (gpu_holds == 0) on the same lost context reuses normally.
        try idle.hold.waitForReuse();

        idle.hold.release();
        try std.testing.expect(idle.dropped.load(.acquire));
        // Dropping CPU ref on `held` leaves it alive (safe leak; GPU hold still held).
        held.hold.release();
        try std.testing.expect(!held.dropped.load(.acquire));
        cb.release();
    }
}

// ── Test 21 (Residency rev 2.7 D3 Test 2 & Mutant 4): built-in CUDA/HIP/rdna4 hook refusal + zero-hold CB hook ──

test "residency #528 (D3): built-in CUDA/HIP/rdna4 hooks refuse commits cleanly and zero-hold CBs still install the hook" {
    const DummyCb = struct {
        fn onDone(_: ?*anyopaque, _: c_int) callconv(.c) void {}
    };

    // Part A: built-in CUDA and HIP `cmdAddCompletedHandler` return UnsupportedOperation
    // (CUDA records "no completion hook (#295)" in lastError), and committing via CommandBuffer
    // leaves 0 open holds, 0 GPU holds, 0 inflight_handlers, and 0 leaked CmdState slots.
    // (`rdna4_hsa` implements live completion hooks as of #310, verified in `src/backend/rdna4_hsa.zig`.)
    try std.testing.expectError(Error.UnsupportedOperation, hal.cuda.vtable.cmdAddCompletedHandler(@ptrFromInt(0x1), DummyCb.onDone, null));
    try std.testing.expect(std.mem.indexOf(u8, hal.cuda.vtable.lastError(), "no completion hook (#295)") != null);
    try std.testing.expectError(Error.UnsupportedOperation, hal.hip.vtable.cmdAddCompletedHandler(@ptrFromInt(0x1), DummyCb.onDone, null));

    {
        FakeBackend.reset();
        const hc = try createFakeHc();
        defer hc.destroy();
        const slots_before = qs.encoder.cmdStatesLiveCountForTest();

        var cuda_like_vt = FakeBackend.vt_with_handler;
        cuda_like_vt.kind = .cuda;
        cuda_like_vt.cmdAddCompletedHandler = hal.cuda.vtable.cmdAddCompletedHandler;
        const stream: qs.Stream = .{ .vt = &cuda_like_vt, .raw = @ptrFromInt(0x2000) };

        const Res = struct {
            hold: Hold,
            dropped: std.atomic.Value(bool) = .init(false),
            fn onDrop(h: *Hold) void {
                const self: *@This() = @fieldParentPtr("hold", h);
                self.dropped.store(true, .release);
            }
        };
        var res = Res{ .hold = Hold.init(Res.onDrop, hc) };
        var t = try qs.Tensor.initContiguous(@ptrFromInt(0x9900), 0, null, &.{4}, .float32);
        t.owner = &res.hold;

        // 1. commitAsync refuses with UnsupportedOperation; defer release cleans slot.
        {
            var cb = try qs.CommandBuffer.beginWithHoldContext(stream, false, hc);
            const raw_cb = FakeBackend.g_last_cb.load(.acquire).?;
            defer std.heap.c_allocator.destroy(raw_cb);
            defer cb.release();

            var enc = try cb.beginCompute();
            try enc.setTensor(t, 0);
            enc.end();
            try std.testing.expectError(Error.UnsupportedOperation, cb.commitAsync());
            try std.testing.expectEqual(@as(u32, 0), res.hold.openCount());
            try std.testing.expectEqual(@as(u32, 0), res.hold.gpuCount());
            try std.testing.expectEqual(@as(u32, 0), hc.inflightHandlers());
        }
        try std.testing.expectEqual(slots_before, qs.encoder.cmdStatesLiveCountForTest());

        // 2. commitAndWait refuses with UnsupportedOperation and retires slot even without defer release.
        {
            var cb = try qs.CommandBuffer.beginWithHoldContext(stream, false, hc);
            const raw_cb = FakeBackend.g_last_cb.load(.acquire).?;
            defer std.heap.c_allocator.destroy(raw_cb);

            var enc = try cb.beginCompute();
            try enc.setTensor(t, 0);
            enc.end();
            try std.testing.expectError(Error.UnsupportedOperation, cb.commitAndWait());
            try std.testing.expectEqual(@as(u32, 0), res.hold.openCount());
            try std.testing.expectEqual(@as(u32, 0), res.hold.gpuCount());
            try std.testing.expectEqual(@as(u32, 0), hc.inflightHandlers());
        }
        try std.testing.expectEqual(slots_before, qs.encoder.cmdStatesLiveCountForTest());
        res.hold.release();
        try std.testing.expect(res.dropped.load(.acquire));
    }

    // Part B (kills rev 2.7 Mutant 4): a CB with ZERO holds and ZERO user callback still installs
    // the mandatory completion hook and increments `inflight_handlers`.
    {
        FakeBackend.reset();
        const hc = try createFakeHc();
        defer hc.destroy();
        const stream: qs.Stream = .{ .vt = &FakeBackend.vt_with_handler, .raw = @ptrFromInt(0x2000) };

        var cb = try qs.CommandBuffer.beginWithHoldContext(stream, false, hc);
        const raw_cb = FakeBackend.g_last_cb.load(.acquire).?;
        defer std.heap.c_allocator.destroy(raw_cb);

        try cb.commitAsync();
        try std.testing.expectEqual(@as(u32, 1), FakeBackend.g_hook_calls.load(.acquire));
        try std.testing.expectEqual(@as(u32, 1), hc.inflightHandlers());

        FakeBackend.fireCb(raw_cb, hal.CMD_STATUS_NOT_TERMINAL);
        try std.testing.expectEqual(@as(u32, 0), hc.inflightHandlers());
        // Even a zero-hold CB reporting NOT_TERMINAL marks its HoldContext permanently lost.
        try std.testing.expect(hc.isFaulted());
        cb.release();
    }
}

// ── Test 22 (D4 one-way invariant, kills M8b): status-0 CB never clears faulted ──

test "residency #528 (D4): faulted is permanently one-way and is not cleared by a later status-0 CB" {
    FakeBackend.reset();
    const hc = try createFakeHc();
    defer hc.destroy();

    const Res = struct {
        hold: Hold,
        dropped: std.atomic.Value(bool) = .init(false),
        fn onDrop(h: *Hold) void {
            const self: *@This() = @fieldParentPtr("hold", h);
            self.dropped.store(true, .release);
        }
    };

    const stream: qs.Stream = .{ .vt = &FakeBackend.vt_with_handler, .raw = @ptrFromInt(0x2000) };
    var res1 = Res{ .hold = Hold.init(Res.onDrop, hc) };
    var res2 = Res{ .hold = Hold.init(Res.onDrop, hc) };
    var t1 = try qs.Tensor.initContiguous(@ptrFromInt(0x9A00), 0, null, &.{4}, .float32);
    t1.owner = &res1.hold;
    var t2 = try qs.Tensor.initContiguous(@ptrFromInt(0x9A10), 0, null, &.{4}, .float32);
    t2.owner = &res2.hold;

    // 1. Fault `hc` with CMD_STATUS_NOT_TERMINAL on CB 1 holding `res1`.
    var cb1 = try qs.CommandBuffer.beginWithHoldContext(stream, false, hc);
    const raw_cb1 = FakeBackend.g_last_cb.load(.acquire).?;
    defer std.heap.c_allocator.destroy(raw_cb1);
    {
        var enc1 = try cb1.beginCompute();
        try enc1.setTensor(t1, 0);
        enc1.end();
    }
    try cb1.commitAsync();
    FakeBackend.fireCb(raw_cb1, hal.CMD_STATUS_NOT_TERMINAL);
    try std.testing.expect(hc.isFaulted());
    try std.testing.expectEqual(@as(u32, 1), res1.hold.gpuCount());
    try std.testing.expectError(Error.CommandBufferExecutionFailed, res1.hold.waitForReuse());

    // 2. Commit and complete a status-0 CB 2 holding `res2` on the SAME `hc` (triggers `notifyDrops`).
    var cb2 = try qs.CommandBuffer.beginWithHoldContext(stream, false, hc);
    const raw_cb2 = FakeBackend.g_last_cb.load(.acquire).?;
    defer std.heap.c_allocator.destroy(raw_cb2);
    {
        var enc2 = try cb2.beginCompute();
        try enc2.setTensor(t2, 0);
        enc2.end();
    }
    try cb2.commitAsync();
    FakeBackend.fireCb(raw_cb2, 0);
    try std.testing.expectEqual(@as(u32, 0), res2.hold.gpuCount());
    try res2.hold.waitForReuse();

    // `hc.isFaulted()` MUST remain permanently true, and `res1.hold.waitForReuse()` MUST still fail!
    try std.testing.expect(hc.isFaulted());
    try std.testing.expectError(Error.CommandBufferExecutionFailed, res1.hold.waitForReuse());

    res2.hold.release();
    try std.testing.expect(res2.dropped.load(.acquire));
    res1.hold.release();
    try std.testing.expect(!res1.dropped.load(.acquire));
    cb2.release();
    cb1.release();
}

// ── Test 23 (D4 Context recovery): NOT_TERMINAL on Context A leaves fresh Context B healthy ──

test "residency #528 (D4): Context.allocBuffer binds to Context hold_ctx so recreating Context recovers cleanly" {
    FakeBackend.reset();
    const fallback = qs.lifecycle.hold.fallbackContext();
    try std.testing.expect(!fallback.isFaulted());

    const dev: qs.Device = .{ .vt = &FakeBackend.vt_with_handler, .raw = @ptrFromInt(0x1000), .info = .{ .backend = .metal }, .env = try qs.config.snapshot(), .facts = try sharedFakeFacts() };
    const stream: qs.Stream = .{ .vt = &FakeBackend.vt_with_handler, .raw = @ptrFromInt(0x2000) };

    // 1. Context A allocates a buffer via `ctx_a.allocBuffer`, binds it into a CB, and suffers NOT_TERMINAL.
    const hc_a = try createFakeHc();
    var ctx_a: qs.Context = .{
        .allocator = std.testing.allocator,
        .dev = dev,
        .queue = stream,
        .pipelines = qs.PipelineCache.init(std.testing.allocator),
        .wraps = qs.WrapCache.initWithVTableAndHoldContext(std.testing.allocator, &FakeBackend.vt_with_handler, hc_a),
        .hold_ctx = hc_a,
    };
    var buf_a = try ctx_a.allocBuffer(4096);
    const t_a = try buf_a.asTensor(&.{16}, .float32);

    var cb_a = try ctx_a.beginCommandBuffer(false);
    const raw_cb_a = FakeBackend.g_last_cb.load(.acquire).?;
    defer std.heap.c_allocator.destroy(raw_cb_a);
    {
        var enc_a = try cb_a.beginCompute();
        try enc_a.setTensor(t_a, 0);
        enc_a.end();
    }
    try cb_a.commitAsync();
    FakeBackend.fireCb(raw_cb_a, hal.CMD_STATUS_NOT_TERMINAL);

    try std.testing.expect(hc_a.isFaulted());
    try std.testing.expectError(Error.CommandBufferExecutionFailed, buf_a.ownerHold().?.waitForReuse());
    // Critical: `Context.allocBuffer` did NOT attach to the static process-wide fallback context!
    try std.testing.expect(!fallback.isFaulted());

    // Teardown of lost Context A is best-effort (`buf_a`'s leaked GPU hold keeps `hc_a` alive safely).
    cb_a.release();
    buf_a.deinit();
    ctx_a.deinit();

    // 2. Recreate a fresh Context B: its buffers are completely healthy and reuse/free normally.
    const hc_b = try createFakeHc();
    var ctx_b: qs.Context = .{
        .allocator = std.testing.allocator,
        .dev = dev,
        .queue = stream,
        .pipelines = qs.PipelineCache.init(std.testing.allocator),
        .wraps = qs.WrapCache.initWithVTableAndHoldContext(std.testing.allocator, &FakeBackend.vt_with_handler, hc_b),
        .hold_ctx = hc_b,
    };
    defer ctx_b.deinit();

    var buf_b = try ctx_b.allocBuffer(4096);
    const t_b = try buf_b.asTensor(&.{16}, .float32);
    try std.testing.expect(!hc_b.isFaulted());
    try std.testing.expect(!buf_b.ownerHold().?.ctx.isFaulted());

    var cb_b = try ctx_b.beginCommandBuffer(false);
    const raw_cb_b = FakeBackend.g_last_cb.load(.acquire).?;
    defer std.heap.c_allocator.destroy(raw_cb_b);
    {
        var enc_b = try cb_b.beginCompute();
        try enc_b.setTensor(t_b, 0);
        enc_b.end();
    }
    try cb_b.commitAsync();
    FakeBackend.fireCb(raw_cb_b, 0);
    cb_b.release();

    try std.testing.expect(!hc_b.isFaulted());
    try buf_b.ownerHold().?.waitForReuse();
    const rel_before = FakeBackend.g_buf_releases.load(.acquire);
    buf_b.deinit();
    try std.testing.expectEqual(rel_before + 1, FakeBackend.g_buf_releases.load(.acquire));
}

// ── Test 24 (D4 markAllFaulted >8 contexts overflow): every distinct HoldContext is marked lost ──

test "residency #528 (D4): NOT_TERMINAL marks every distinct HoldContext faulted even past the 8-context stack table" {
    FakeBackend.reset();
    const hc_cb = try createFakeHc();
    defer hc_cb.destroy();

    const Res = struct {
        hold: Hold,
        dropped: std.atomic.Value(bool) = .init(false),
        fn onDrop(h: *Hold) void {
            const self: *@This() = @fieldParentPtr("hold", h);
            self.dropped.store(true, .release);
        }
    };

    // 1 CB HoldContext + 10 distinct resource HoldContexts = 11 total (> 8 `seen` stack slots,
    // and > 8 `inline_items` hold slots so both inline and overflow hold loops hit the `else` path).
    const N = 10;
    var res_hcs: [N]*HoldContext = undefined;
    var resources: [N]Res = undefined;
    for (0..N) |i| {
        res_hcs[i] = try createFakeHc();
        resources[i] = .{ .hold = Hold.init(Res.onDrop, res_hcs[i]) };
    }
    defer {
        for (0..N) |i| {
            res_hcs[i].destroy();
        }
    }

    const stream: qs.Stream = .{ .vt = &FakeBackend.vt_with_handler, .raw = @ptrFromInt(0x2000) };
    var cb = try qs.CommandBuffer.beginWithHoldContext(stream, false, hc_cb);
    const raw_cb = FakeBackend.g_last_cb.load(.acquire).?;
    defer std.heap.c_allocator.destroy(raw_cb);

    {
        var enc = try cb.beginCompute();
        for (0..N) |i| {
            var t = try qs.Tensor.initContiguous(@ptrFromInt(0x9B00 + i * 0x10), 0, null, &.{4}, .float32);
            t.owner = &resources[i].hold;
            try enc.setTensor(t, @intCast(i));
        }
        enc.end();
    }

    try cb.commitAsync();
    FakeBackend.fireCb(raw_cb, hal.CMD_STATUS_NOT_TERMINAL);

    try std.testing.expect(hc_cb.isFaulted());
    for (0..N) |i| {
        try std.testing.expect(res_hcs[i].isFaulted());
        try std.testing.expectEqual(@as(u32, 1), resources[i].hold.gpuCount());
        try std.testing.expectError(Error.CommandBufferExecutionFailed, resources[i].hold.waitForReuse());
        resources[i].hold.release();
        try std.testing.expect(!resources[i].dropped.load(.acquire));
    }
    cb.release();
}

// ══════════════════════════════════════════════════════════════════════════════
// Residency rev 3.0 (Option v — MemPool same-stream FIFO reuse + lifetime holds)
// Tests in review order: T0, T1b, T2 (3 variants), T7, T7b, T3, T4, T5, T6, T8, T9, T10, T11, T12.
// (Live Metal GPU T0 lives in src/gpu_tests/residency.zig; T1, T1b, T2/Rule 2, T5, and T13 in packages/quickmlx/test/gpu/residency.zig.)
// ══════════════════════════════════════════════════════════════════════════════

// ── Test 25 (T0 / V10): Metal buffer allocation stays hazard-tracked, no MTLHeap ──

test "residency rev3.0 T0 (V10): qs_buffer_alloc stays hazard-tracked with no Untracked option or MTLHeap" {
    const src = @embedFile("c/qs_metal.m");
    const fn_start = std.mem.indexOf(u8, src, "QS_HIDDEN void* qs_buffer_alloc(") orelse return error.MissingBufferAlloc;
    const tail = src[fn_start..];
    // Locate the end of `qs_buffer_alloc` (next `QS_HIDDEN ` function definition).
    const fn_end = std.mem.indexOfPos(u8, tail, 1, "\nQS_HIDDEN ") orelse return error.MissingNextFunction;
    const body = tail[0..fn_end];
    try std.testing.expect(body.len < 1200);

    try std.testing.expect(std.mem.indexOf(u8, body, "MTLResourceStorageModeShared") != null);
    try std.testing.expect(std.mem.indexOf(u8, body, "HazardTrackingModeUntracked") == null);
    try std.testing.expect(std.mem.indexOf(u8, body, "MTLResourceHazardTrackingModeUntracked") == null);
    try std.testing.expect(std.mem.indexOf(u8, body, "MTLHeap") == null);
    try std.testing.expect(std.mem.indexOf(u8, body, "newHeap") == null);
}

// ── Test 26 (T1b / B1): non-timeline (.idle) acquire never returns a timeline-bound slab ──

test "residency rev3.0 T1b (B1): non-timeline acquire (.idle) skips timeline-bound slab while timeline acquire reuses it" {
    FakeBackend.reset();
    const hc = try createFakeHc();
    defer hc.destroy();
    const dev: qs.Device = .{ .vt = &FakeBackend.vt_with_handler, .raw = @ptrFromInt(0x1000), .info = .{ .backend = .metal }, .env = try qs.config.snapshot(), .facts = try sharedFakeFacts() };
    const stream: qs.Stream = .{ .vt = &FakeBackend.vt_with_handler, .raw = @ptrFromInt(0x2000) };

    var pool = try qs.pool.MemPool.initWithHoldContext(std.testing.allocator, dev, stream, hc);
    defer pool.deinit();

    // 1. Acquire slab X, bind into a timeline CB `e`, and commit `e` (in-flight on timeline).
    const pb_x = try pool.acquireForGpuTimeline(4096);
    const x_raw = pb_x.buf.raw;
    const t_x = try pb_x.buf.asTensor(&.{16}, .float32);

    var cb_e = try qs.CommandBuffer.beginTimelineWithHoldContext(stream, false, hc);
    const raw_cb_e = FakeBackend.g_last_cb.load(.acquire).?;
    defer std.heap.c_allocator.destroy(raw_cb_e);
    {
        var enc = try cb_e.beginCompute();
        try enc.setTensorReadOnly(t_x, 0);
        enc.end();
    }
    try cb_e.commitAsync();
    defer {
        FakeBackend.fireCb(raw_cb_e, 0);
        cb_e.release();
    }
    pool.release(pb_x);
    try std.testing.expectEqual(@as(u32, 1), pb_x.buf.ownerHold().?.gpuCount());
    try std.testing.expectEqual(@as(u32, 0), pb_x.buf.ownerHold().?.foreignCount());

    // 2. Non-timeline `.idle` acquire (used by `mlx_empty` / `allocOutputBox`) MUST return a DIFFERENT slab!
    const pb_idle = try pool.acquireForGpu(4096);
    try std.testing.expect(pb_idle.buf.raw != x_raw);

    // A foreign CB binding `pb_idle` and committing first never touches X.
    var cb_foreign = try qs.CommandBuffer.beginWithHoldContext(stream, false, hc);
    const raw_cb_f = FakeBackend.g_last_cb.load(.acquire).?;
    defer std.heap.c_allocator.destroy(raw_cb_f);
    {
        var enc_f = try cb_foreign.beginCompute();
        try enc_f.setTensor(try pb_idle.buf.asTensor(&.{16}, .float32), 0);
        enc_f.end();
    }
    try cb_foreign.commitAsync();
    FakeBackend.fireCb(raw_cb_f, 0);
    cb_foreign.release();
    pool.release(pb_idle);

    // 3. Meanwhile a timeline acquire CAN reuse X FIFO while `cb_e` is in flight!
    const pb_tl = try pool.acquireForGpuTimeline(4096);
    try std.testing.expectEqual(x_raw, pb_tl.buf.raw);
    pool.release(pb_tl);
}

// ── Test 27 (T2 / G015, V-P05): foreign CBs (session, llm.Step, foreign Context) block timeline reuse ──

test "residency rev3.0 T2 (G015, V-P05): foreign session CB, llm.Step, and foreign Context CB block timeline reuse" {
    FakeBackend.reset();
    const dev: qs.Device = .{ .vt = &FakeBackend.vt_with_handler, .raw = @ptrFromInt(0x1000), .info = .{ .backend = .metal }, .env = try qs.config.snapshot(), .facts = try sharedFakeFacts() };
    const stream_a: qs.Stream = .{ .vt = &FakeBackend.vt_with_handler, .raw = @ptrFromInt(0x2000) };

    const hc_a = try createFakeHc();
    defer hc_a.destroy();
    var pool = try qs.pool.MemPool.initWithHoldContext(std.testing.allocator, dev, stream_a, hc_a);
    defer pool.deinit();

    // Variant (a): foreign session CB binds X and stays open; CPU returns X -> timeline acquire MUST NOT return X.
    {
        const pb_x = try pool.acquireForGpuTimeline(4096);
        const x_raw = pb_x.buf.raw;
        const t_x = try pb_x.buf.asTensor(&.{16}, .float32);

        var cb_sess = try qs.CommandBuffer.beginWithHoldContext(stream_a, false, hc_a);
        const raw_sess = FakeBackend.g_last_cb.load(.acquire).?;
        defer std.heap.c_allocator.destroy(raw_sess);
        var enc = try cb_sess.beginCompute();
        try enc.setTensor(t_x, 0);
        pool.release(pb_x);

        try std.testing.expectEqual(@as(u32, 1), pb_x.buf.ownerHold().?.foreignCount());
        const pb_other = try pool.acquireForGpuTimeline(4096);
        try std.testing.expect(pb_other.buf.raw != x_raw);
        pool.release(pb_other);

        // Commit & complete session CB -> foreign_holds drops to 0 and X becomes reusable again.
        enc.end();
        try cb_sess.commitAsync();
        defer {
            FakeBackend.fireCb(raw_sess, 0);
            cb_sess.release();
        }
        const pb_still_inflight = try pool.acquireForGpuTimeline(4096);
        try std.testing.expect(pb_still_inflight.buf.raw != x_raw);
        pool.release(pb_still_inflight);

        FakeBackend.fireCb(raw_sess, 0);
        try std.testing.expectEqual(@as(u32, 0), pb_x.buf.ownerHold().?.foreignCount());

        // Drain newer slab `pb_other` out or clear cache? Simply acquire twice: one of the 2 is X!
        const a1 = try pool.acquireForGpuTimeline(4096);
        const a2 = try pool.acquireForGpuTimeline(4096);
        try std.testing.expect(a1.buf.raw == x_raw or a2.buf.raw == x_raw);
        pool.release(a1);
        pool.release(a2);
    }

    // Variant (b): `llm.Step` binds X (begin, bind, submit later) -> timeline acquire MUST NOT return X until finish.
    {
        var ctx_step: qs.Context = .{
            .allocator = std.testing.allocator,
            .dev = dev,
            .queue = stream_a,
            .pipelines = qs.PipelineCache.init(std.testing.allocator),
            .wraps = qs.WrapCache.initWithVTableAndHoldContext(std.testing.allocator, &FakeBackend.vt_with_handler, hc_a),
            .hold_ctx = hc_a,
        };
        defer {
            // `hc_a`, `dev`, and `stream_a` are owned by the enclosing test; only free local caches.
            ctx_step.wraps.deinit();
            ctx_step.pipelines.deinit();
        }
        var step_arena = try ctx_step.createArena(4096);
        defer step_arena.deinit();

        pool.clearCache();
        const pb_x = try pool.acquireForGpuTimeline(4096);
        const x_raw = pb_x.buf.raw;
        const t_x = try pb_x.buf.asTensor(&.{16}, .float32);

        var step = try quickllm.llm.Step.begin(&ctx_step, &step_arena);
        const raw_step_cb = FakeBackend.g_last_cb.load(.acquire).?;
        defer std.heap.c_allocator.destroy(raw_step_cb);
        try step.enc.setTensor(t_x, 0);
        pool.release(pb_x);

        try std.testing.expectEqual(@as(u32, 1), pb_x.buf.ownerHold().?.foreignCount());
        const pb_other = try pool.acquireForGpuTimeline(4096);
        try std.testing.expect(pb_other.buf.raw != x_raw);
        pool.release(pb_other);

        // Start completion worker so `step.finish()` waits and fires handler.
        const worker = try FakeBackend.startWorker();
        defer FakeBackend.stopWorker(worker);
        try step.finish();
        try std.testing.expectEqual(@as(u32, 0), pb_x.buf.ownerHold().?.foreignCount());
    }

    // Variant (c) (V-P05): foreign Context B on a second queue binds Context A's MemPool slab X.
    {
        pool.clearCache();
        const stream_b: qs.Stream = .{ .vt = &FakeBackend.vt_with_handler, .raw = @ptrFromInt(0x2008) };
        const hc_b = try createQueueHc(stream_b);
        defer hc_b.destroy();

        const pb_x = try pool.acquireForGpuTimeline(4096);
        const x_raw = pb_x.buf.raw;
        const t_x = try pb_x.buf.asTensor(&.{16}, .float32);

        var cb_b = try qs.CommandBuffer.beginWithHoldContext(stream_b, false, hc_b);
        const raw_cb_b = FakeBackend.g_last_cb.load(.acquire).?;
        defer std.heap.c_allocator.destroy(raw_cb_b);
        {
            var enc_b = try cb_b.beginCompute();
            try enc_b.setTensor(t_x, 0);
            enc_b.end();
        }
        try cb_b.commitAsync();
        defer {
            FakeBackend.fireCb(raw_cb_b, 0);
            cb_b.release();
        }
        pool.release(pb_x);

        try std.testing.expectEqual(@as(u32, 1), pb_x.buf.ownerHold().?.foreignCount());
        const pb_other = try pool.acquireForGpuTimeline(4096);
        defer pool.release(pb_other);
        try std.testing.expect(pb_other.buf.raw != x_raw);

        FakeBackend.fireCb(raw_cb_b, 0);
        try std.testing.expectEqual(@as(u32, 0), pb_x.buf.ownerHold().?.foreignCount());
    }
}

// ── Test 28 (T7 / G036, V-P14, V-P20): evict, clearCache, setCacheLimit, and >1 GiB unpooled defer free ──

test "residency rev3.0 T7 (G036, V-P14, V-P20): evict, clearCache, setCacheLimit, and >1 GiB unpooled release defer free and never purge busy slabs" {
    FakeBackend.reset();
    const hc = try createFakeHc();
    defer hc.destroy();
    const dev: qs.Device = .{ .vt = &FakeBackend.vt_with_handler, .raw = @ptrFromInt(0x1000), .info = .{ .backend = .metal }, .env = try qs.config.snapshot(), .facts = try sharedFakeFacts() };
    const stream: qs.Stream = .{ .vt = &FakeBackend.vt_with_handler, .raw = @ptrFromInt(0x2000) };

    var pool = try qs.pool.MemPool.initWithHoldContext(std.testing.allocator, dev, stream, hc);
    defer pool.deinit();

    // 1. Pooled slab evicted via `setCacheLimit(0)` while bound by an in-flight CB.
    {
        const pb = try pool.acquireForGpuTimeline(4096);
        const cap = pb.capacity;
        var cb = try qs.CommandBuffer.beginTimelineWithHoldContext(stream, false, hc);
        const raw_cb = FakeBackend.g_last_cb.load(.acquire).?;
        defer std.heap.c_allocator.destroy(raw_cb);
        {
            var enc = try cb.beginCompute();
            try enc.setTensor(try pb.buf.asTensor(&.{16}, .float32), 0);
            enc.end();
        }
        try cb.commitAsync();
        defer {
            FakeBackend.fireCb(raw_cb, 0);
            cb.release();
        }

        const rel_before = FakeBackend.g_buf_releases.load(.acquire);
        pool.release(pb);
        try std.testing.expectEqual(rel_before, FakeBackend.g_buf_releases.load(.acquire));

        _ = pool.setCacheLimit(0);
        try std.testing.expectEqual(rel_before, FakeBackend.g_buf_releases.load(.acquire));
        try std.testing.expectEqual(cap, hc.inflightDeadBytes());
        try std.testing.expectEqual(cap, pool.inflightDeadBytes());

        FakeBackend.fireCb(raw_cb, 0);
        try std.testing.expectEqual(rel_before + 1, FakeBackend.g_buf_releases.load(.acquire));
        try std.testing.expectEqual(@as(usize, 0), hc.inflightDeadBytes());
    }

    // 2. Pooled slab cleared via `clearCache()` while bound by an in-flight CB.
    {
        _ = pool.setCacheLimit(64 * 1024 * 1024);
        const pb = try pool.acquireForGpuTimeline(8192);
        const cap = pb.capacity;
        var cb = try qs.CommandBuffer.beginTimelineWithHoldContext(stream, false, hc);
        const raw_cb = FakeBackend.g_last_cb.load(.acquire).?;
        defer std.heap.c_allocator.destroy(raw_cb);
        {
            var enc = try cb.beginCompute();
            try enc.setTensor(try pb.buf.asTensor(&.{16}, .float32), 0);
            enc.end();
        }
        try cb.commitAsync();
        defer {
            FakeBackend.fireCb(raw_cb, 0);
            cb.release();
        }

        const rel_before = FakeBackend.g_buf_releases.load(.acquire);
        pool.release(pb);
        try std.testing.expectEqual(rel_before, FakeBackend.g_buf_releases.load(.acquire));

        pool.clearCache();
        try std.testing.expectEqual(rel_before, FakeBackend.g_buf_releases.load(.acquire));
        try std.testing.expectEqual(cap, hc.inflightDeadBytes());

        FakeBackend.fireCb(raw_cb, 0);
        try std.testing.expectEqual(rel_before + 1, FakeBackend.g_buf_releases.load(.acquire));
        try std.testing.expectEqual(@as(usize, 0), hc.inflightDeadBytes());
    }

    // 3. Unpooled >1 GiB release (V-P20) while bound by an in-flight CB.
    {
        FakeBackend.g_virtual_alloc.store(true, .release);
        defer FakeBackend.g_virtual_alloc.store(false, .release);

        const big_len: usize = (1024 * 1024 * 1024) + 4096;
        const pb_big = try pool.acquireForGpuTimeline(big_len);
        try std.testing.expectEqual(@as(u8, 255), pb_big.class_idx);
        var cb = try qs.CommandBuffer.beginTimelineWithHoldContext(stream, false, hc);
        const raw_cb = FakeBackend.g_last_cb.load(.acquire).?;
        defer std.heap.c_allocator.destroy(raw_cb);
        {
            var enc = try cb.beginCompute();
            try enc.setTensor(try pb_big.buf.asTensor(&.{16}, .float32), 0);
            enc.end();
        }
        try cb.commitAsync();
        defer {
            FakeBackend.fireCb(raw_cb, 0);
            cb.release();
        }

        const rel_before = FakeBackend.g_buf_releases.load(.acquire);
        pool.release(pb_big);
        try std.testing.expectEqual(rel_before, FakeBackend.g_buf_releases.load(.acquire));
        try std.testing.expectEqual(big_len, hc.inflightDeadBytes());

        FakeBackend.fireCb(raw_cb, 0);
        try std.testing.expectEqual(rel_before + 1, FakeBackend.g_buf_releases.load(.acquire));
        try std.testing.expectEqual(@as(usize, 0), hc.inflightDeadBytes());
    }
}

// ── Test 29 (T7b / S2, TSan): foreign Context CB drops Runtime slab across Runtime shutdown ──

test "residency rev3.0 T7b (S2, TSan): foreign Context CB drops Runtime MemPool slab across shutdown without touching freed residency state" {
    const ITERS: usize = 64;
    for (0..ITERS) |_| {
        FakeBackend.reset();
        const worker = try FakeBackend.startWorker();
        defer FakeBackend.stopWorker(worker);

        const fq = try std.heap.c_allocator.create(FakeQueue);
        fq.* = .{};
        defer std.heap.c_allocator.destroy(fq);
        FakeBackend.g_tracked_queue.store(fq, .release);

        const dev: qs.Device = .{ .vt = &FakeBackend.vt_with_handler, .raw = @ptrFromInt(0x1000), .info = .{ .backend = .metal }, .env = try qs.config.snapshot(), .facts = try sharedFakeFacts() };
        const stream_a: qs.Stream = .{ .vt = &FakeBackend.vt_with_handler, .raw = @ptrCast(fq) };
        const stream_b: qs.Stream = .{ .vt = &FakeBackend.vt_with_handler, .raw = @ptrFromInt(0x2008) };

        const hc_a = try createQueueHc(stream_a);
        var ctx_a: qs.Context = .{
            .allocator = std.testing.allocator,
            .dev = dev,
            .queue = stream_a,
            .pipelines = qs.PipelineCache.init(std.testing.allocator),
            .wraps = qs.WrapCache.initWithVTableAndHoldContext(std.testing.allocator, &FakeBackend.vt_with_handler, hc_a),
            .hold_ctx = hc_a,
        };
        var pool_a = try qs.pool.MemPool.initWithHoldContext(std.testing.allocator, dev, stream_a, hc_a);

        const hc_b = try createQueueHc(stream_b);
        defer hc_b.destroy();

        const pb = try pool_a.acquireForGpuTimeline(4096);
        const t = try pb.buf.asTensor(&.{16}, .float32);

        // Foreign Context B binds `pool_a`'s slab and commits on worker thread (races against Context A teardown).
        FakeBackend.g_wait_delay_us.store(50, .release);
        var cb_b = try qs.CommandBuffer.beginWithHoldContext(stream_b, false, hc_b);
        const raw_cb_b = FakeBackend.g_last_cb.load(.acquire).?;
        defer std.heap.c_allocator.destroy(raw_cb_b);
        {
            var enc_b = try cb_b.beginCompute();
            try enc_b.setTensor(t, 0);
            enc_b.end();
        }
        try cb_b.commitAsync();

        // Return slab to `pool_a` and immediately tear down `pool_a` + `ctx_a` (`closeResidency` + `queue.deinit`)
        // while `cb_b`'s completion handler is racing to drop the last `BufferHold` on another thread!
        pool_a.release(pb);
        pool_a.deinit();
        ctx_a.deinit();

        hc_b.waitForInflightHandlers();
        cb_b.release();

        // Zero post-shutdown touches on freed residency state!
        try std.testing.expectEqual(@as(u32, 0), FakeBackend.g_residency_dead_touches.load(.acquire));
    }
}

// ── Test 30 (T3 / V5): foreign CB promoted-not-yet-committed still blocks timeline reuse ──

test "residency rev3.0 T3 (V5): foreign CB between promotion and cmdCommitAsync still holds foreign_holds and blocks timeline reuse" {
    FakeBackend.reset();
    const hc = try createFakeHc();
    defer hc.destroy();
    const dev: qs.Device = .{ .vt = &FakeBackend.vt_with_handler, .raw = @ptrFromInt(0x1000), .info = .{ .backend = .metal }, .env = try qs.config.snapshot(), .facts = try sharedFakeFacts() };
    const stream: qs.Stream = .{ .vt = &FakeBackend.vt_with_handler, .raw = @ptrFromInt(0x2000) };

    var pool = try qs.pool.MemPool.initWithHoldContext(std.testing.allocator, dev, stream, hc);
    defer pool.deinit();

    const pb_x = try pool.acquireForGpuTimeline(4096);
    const x_raw = pb_x.buf.raw;
    const x_hold = pb_x.buf.ownerHold().?;
    const t_x = try pb_x.buf.asTensor(&.{16}, .float32);

    const HookState = struct {
        var g_pool: ?*qs.pool.MemPool = null;
        var g_x_raw: ?*anyopaque = null;
        var g_x_hold: ?*Hold = null;
        var g_hook_ran: bool = false;
        var g_foreign_was_1: bool = false;
        var g_reused_x: bool = false;

        fn onAfterPromote() void {
            g_hook_ran = true;
            g_foreign_was_1 = (g_x_hold.?.foreignCount() == 1);
            const p = g_pool.?;
            const pb_probe = p.acquireForGpuTimeline(4096) catch return;
            g_reused_x = (pb_probe.buf.raw == g_x_raw.?);
            p.release(pb_probe);
        }
    };
    HookState.g_pool = &pool;
    HookState.g_x_raw = x_raw;
    HookState.g_x_hold = x_hold;
    HookState.g_hook_ran = false;
    HookState.g_foreign_was_1 = false;
    HookState.g_reused_x = false;

    qs.encoder.setTestAfterPromoteHookForTest(HookState.onAfterPromote);
    defer qs.encoder.setTestAfterPromoteHookForTest(null);

    var cb_f = try qs.CommandBuffer.beginWithHoldContext(stream, false, hc);
    const raw_cb_f = FakeBackend.g_last_cb.load(.acquire).?;
    defer std.heap.c_allocator.destroy(raw_cb_f);
    {
        var enc = try cb_f.beginCompute();
        try enc.setTensor(t_x, 0);
        enc.end();
    }
    pool.release(pb_x);
    try cb_f.commitAsync();
    defer {
        FakeBackend.fireCb(raw_cb_f, 0);
        cb_f.release();
    }

    try std.testing.expect(HookState.g_hook_ran);
    try std.testing.expect(HookState.g_foreign_was_1);
    try std.testing.expect(!HookState.g_reused_x);
}

// ── Test 31 (T4 / G016): open timeline CB binds X; user session (.idle) gets another slab ──

test "residency rev3.0 T4 (G016): user session (.idle) acquiring X's class while timeline open CB binds X gets a different slab" {
    FakeBackend.reset();
    const hc = try createFakeHc();
    defer hc.destroy();
    const dev: qs.Device = .{ .vt = &FakeBackend.vt_with_handler, .raw = @ptrFromInt(0x1000), .info = .{ .backend = .metal }, .env = try qs.config.snapshot(), .facts = try sharedFakeFacts() };
    const stream: qs.Stream = .{ .vt = &FakeBackend.vt_with_handler, .raw = @ptrFromInt(0x2000) };

    var pool = try qs.pool.MemPool.initWithHoldContext(std.testing.allocator, dev, stream, hc);
    defer pool.deinit();

    const pb_x = try pool.acquireForGpuTimeline(4096);
    const x_raw = pb_x.buf.raw;
    const t_x = try pb_x.buf.asTensor(&.{16}, .float32);

    // Open (uncommitted) timeline CB binds X (`open_holds == 1, foreign_holds == 0`).
    var cb_tl = try qs.CommandBuffer.beginTimelineWithHoldContext(stream, false, hc);
    const raw_cb_tl = FakeBackend.g_last_cb.load(.acquire).?;
    defer std.heap.c_allocator.destroy(raw_cb_tl);
    var enc = try cb_tl.beginCompute();
    try enc.setTensor(t_x, 0);
    pool.release(pb_x);

    try std.testing.expectEqual(@as(u32, 1), pb_x.buf.ownerHold().?.openCount());
    try std.testing.expectEqual(@as(u32, 0), pb_x.buf.ownerHold().?.foreignCount());

    // User session uses condition (b) (`.idle`: `acquireForGpu`).
    const pb_sess = try pool.acquireForGpu(4096);
    try std.testing.expect(pb_sess.buf.raw != x_raw);
    pool.release(pb_sess);

    enc.end();
    cb_tl.release();
}

// ── Test 32 (T5 / G020, G021, G023): non-pooled storage (managed_payload, const-ring) stays pinned until CB completion ──

test "residency rev3.0 T5 (G020, G021, G023): non-pooled holds stay pinned at CPU 0 until timeline CB completes" {
    FakeBackend.reset();
    const hc = try createFakeHc();
    defer hc.destroy();
    const stream: qs.Stream = .{ .vt = &FakeBackend.vt_with_handler, .raw = @ptrFromInt(0x2000) };

    const NonPooledRes = struct {
        hold: Hold,
        dropped: std.atomic.Value(bool) = .init(false),
        fn onDrop(h: *Hold) void {
            const self: *@This() = @fieldParentPtr("hold", h);
            self.dropped.store(true, .release);
        }
    };

    var managed = NonPooledRes{ .hold = Hold.init(NonPooledRes.onDrop, hc) };
    var const_slot = NonPooledRes{ .hold = Hold.init(NonPooledRes.onDrop, hc) };

    var cb = try qs.CommandBuffer.beginTimelineWithHoldContext(stream, false, hc);
    const raw_cb = FakeBackend.g_last_cb.load(.acquire).?;
    defer std.heap.c_allocator.destroy(raw_cb);
    {
        var enc = try cb.beginCompute();
        var t_m = try qs.Tensor.initContiguous(@ptrFromInt(0xA100), 0, null, &.{4}, .float32);
        t_m.owner = &managed.hold;
        try enc.setTensorReadOnly(t_m, 0);

        var t_c = try qs.Tensor.initContiguous(@ptrFromInt(0xA200), 0, null, &.{4}, .float32);
        t_c.owner = &const_slot.hold;
        try enc.setTensorReadOnly(t_c, 1);
        enc.end();
    }
    try cb.commitAsync();
    defer {
        FakeBackend.fireCb(raw_cb, 0);
        cb.release();
    }

    // CPU drops its last references while timeline CB is in flight: NEITHER destructor may run yet!
    managed.hold.release();
    const_slot.hold.release();
    try std.testing.expect(!managed.dropped.load(.acquire));
    try std.testing.expect(!const_slot.dropped.load(.acquire));

    FakeBackend.fireCb(raw_cb, 0);
    try std.testing.expect(managed.dropped.load(.acquire));
    try std.testing.expect(const_slot.dropped.load(.acquire));
}

// ── Test 33 (T6 / V6): CPU acquire never returns a slab with in-flight binds ──

test "residency rev3.0 T6 (V6): CPU acquire never returns a slab with in-flight timeline binds" {
    FakeBackend.reset();
    const hc = try createFakeHc();
    defer hc.destroy();
    const dev: qs.Device = .{ .vt = &FakeBackend.vt_with_handler, .raw = @ptrFromInt(0x1000), .info = .{ .backend = .metal }, .env = try qs.config.snapshot(), .facts = try sharedFakeFacts() };
    const stream: qs.Stream = .{ .vt = &FakeBackend.vt_with_handler, .raw = @ptrFromInt(0x2000) };

    var pool = try qs.pool.MemPool.initWithHoldContext(std.testing.allocator, dev, stream, hc);
    defer pool.deinit();

    const pb_x = try pool.acquireForGpuTimeline(4096);
    const x_raw = pb_x.buf.raw;
    var cb = try qs.CommandBuffer.beginTimelineWithHoldContext(stream, false, hc);
    const raw_cb = FakeBackend.g_last_cb.load(.acquire).?;
    defer std.heap.c_allocator.destroy(raw_cb);
    {
        var enc = try cb.beginCompute();
        try enc.setTensor(try pb_x.buf.asTensor(&.{16}, .float32), 0);
        enc.end();
    }
    try cb.commitAsync();
    defer {
        FakeBackend.fireCb(raw_cb, 0);
        cb.release();
    }
    pool.release(pb_x);

    // CPU acquire (`acquire`, condition (b)) MUST NOT return X while `cb` is in flight!
    const pb_cpu = try pool.acquire(4096);
    defer pool.release(pb_cpu);
    try std.testing.expect(pb_cpu.buf.raw != x_raw);

    // After `cb` completes, X is GPU-idle and CPU `acquire` can reuse it.
    FakeBackend.fireCb(raw_cb, 0);
    const a1 = try pool.acquire(4096);
    defer pool.release(a1);
    const a2 = try pool.acquire(4096);
    defer pool.release(a2);
    try std.testing.expect(a1.buf.raw == x_raw or a2.buf.raw == x_raw);
}

// ── Test 34 (T8 / G037): host OOM on bucket append with busy slab defers free until CB completes ──

test "residency rev3.0 T8 (G037): host OOM on bucket append with busy slab defers free until CB completes" {
    FakeBackend.reset();
    const hc = try createFakeHc();
    defer hc.destroy();
    const dev: qs.Device = .{ .vt = &FakeBackend.vt_with_handler, .raw = @ptrFromInt(0x1000), .info = .{ .backend = .metal }, .env = try qs.config.snapshot(), .facts = try sharedFakeFacts() };
    const stream: qs.Stream = .{ .vt = &FakeBackend.vt_with_handler, .raw = @ptrFromInt(0x2000) };

    // Fail the very first allocator request (the bucket ArrayList growth inside `pool.release`).
    var fail_alloc = std.testing.FailingAllocator.init(std.testing.allocator, .{ .fail_index = 0 });
    var pool = try qs.pool.MemPool.initWithHoldContext(fail_alloc.allocator(), dev, stream, hc);
    defer pool.deinit();

    const pb = try pool.acquireForGpuTimeline(4096);
    const cap = pb.capacity;
    var cb = try qs.CommandBuffer.beginTimelineWithHoldContext(stream, false, hc);
    const raw_cb = FakeBackend.g_last_cb.load(.acquire).?;
    defer std.heap.c_allocator.destroy(raw_cb);
    {
        var enc = try cb.beginCompute();
        try enc.setTensor(try pb.buf.asTensor(&.{16}, .float32), 0);
        enc.end();
    }
    try cb.commitAsync();
    defer {
        FakeBackend.fireCb(raw_cb, 0);
        cb.release();
    }

    const rel_before = FakeBackend.g_buf_releases.load(.acquire);
    // Bucket append OOMs -> MUST defer free to `cb` completion and count dead bytes!
    pool.release(pb);
    try std.testing.expectEqual(rel_before, FakeBackend.g_buf_releases.load(.acquire));
    try std.testing.expectEqual(cap, hc.inflightDeadBytes());

    FakeBackend.fireCb(raw_cb, 0);
    try std.testing.expectEqual(rel_before + 1, FakeBackend.g_buf_releases.load(.acquire));
    try std.testing.expectEqual(@as(usize, 0), hc.inflightDeadBytes());
}

// ── Test 35 (T9 / G038): NOT_TERMINAL refuses timeline reuse and deinit leaks busy slabs without purging ──

test "residency rev3.0 T9 (G038): faulted context refuses timeline reuse and deinit leaks busy slabs with zero purges" {
    FakeBackend.reset();
    const hc = try createFakeHc();
    defer hc.destroy();
    const dev: qs.Device = .{ .vt = &FakeBackend.vt_with_handler, .raw = @ptrFromInt(0x1000), .info = .{ .backend = .metal }, .env = try qs.config.snapshot(), .facts = try sharedFakeFacts() };
    const stream: qs.Stream = .{ .vt = &FakeBackend.vt_with_handler, .raw = @ptrFromInt(0x2000) };

    var pool = try qs.pool.MemPool.initWithHoldContext(std.testing.allocator, dev, stream, hc);

    const pb_x = try pool.acquireForGpuTimeline(4096);
    const x_raw = pb_x.buf.raw;
    var cb = try qs.CommandBuffer.beginTimelineWithHoldContext(stream, false, hc);
    const raw_cb = FakeBackend.g_last_cb.load(.acquire).?;
    defer std.heap.c_allocator.destroy(raw_cb);
    {
        var enc = try cb.beginCompute();
        try enc.setTensor(try pb_x.buf.asTensor(&.{16}, .float32), 0);
        enc.end();
    }
    try cb.commitAsync();
    pool.release(pb_x);

    // Fire NOT_TERMINAL -> `hc.isFaulted() == true`, X has `gpu_holds == 1, foreign_holds == 0`.
    FakeBackend.fireCb(raw_cb, hal.CMD_STATUS_NOT_TERMINAL);
    try std.testing.expect(hc.isFaulted());
    try std.testing.expectEqual(@as(u32, 0), pb_x.buf.ownerHold().?.foreignCount());
    try std.testing.expectEqual(@as(u32, 1), pb_x.buf.ownerHold().?.gpuCount());

    // Lost context MUST fall back to condition (b) (`.idle`) even on `.timeline` acquire!
    const pb_fresh = try pool.acquireForGpuTimeline(4096);
    try std.testing.expect(pb_fresh.buf.raw != x_raw);
    // Drop `pb_fresh` cleanly via `setCacheLimit(0)` so ONLY busy `pb_x` remains for `deinit()`.
    _ = pool.setCacheLimit(4096); // keep `pb_x` (4096) in bucket
    const rel_before_fresh = FakeBackend.g_buf_releases.load(.acquire);
    const dead_before_deinit = hc.inflightDeadBytes();
    try std.testing.expectEqual(@as(usize, 0), dead_before_deinit);
    // Releasing `pb_fresh` evicts `pb_x` (busy -> 0 releases, +4096 dead bytes) and pools `pb_fresh`.
    pool.release(pb_fresh);
    try std.testing.expectEqual(rel_before_fresh, FakeBackend.g_buf_releases.load(.acquire));
    try std.testing.expectEqual(@as(usize, 4096), hc.inflightDeadBytes());

    // Now verify `pool.deinit()` frees the idle slab (`pb_fresh`) and leaves busy `pb_x` unreleased.
    const rel_before_deinit = FakeBackend.g_buf_releases.load(.acquire);
    pool.deinit();
    // `pb_fresh` was idle (+1 release); busy `pb_x` was NEVER released.
    try std.testing.expectEqual(rel_before_deinit + 1, FakeBackend.g_buf_releases.load(.acquire));
    cb.release();
}

// ── Test 36 (T10 / G039, V9): backpressure never waits on open uncommitted binds ──

test "residency rev3.0 T10 (G039, V9): backpressure enters loop at >=16 MiB, waits only on committed CBs, never hangs on open CB" {
    FakeBackend.reset();
    FakeBackend.g_virtual_alloc.store(true, .release);
    defer FakeBackend.g_virtual_alloc.store(false, .release);

    const hc = try createFakeHc();
    defer hc.destroy();
    const dev: qs.Device = .{ .vt = &FakeBackend.vt_with_handler, .raw = @ptrFromInt(0x1000), .info = .{ .backend = .metal }, .env = try qs.config.snapshot(), .facts = try sharedFakeFacts() };
    const stream: qs.Stream = .{ .vt = &FakeBackend.vt_with_handler, .raw = @ptrFromInt(0x2000) };

    var pool = try qs.pool.MemPool.initWithHoldContext(std.testing.allocator, dev, stream, hc);
    defer pool.deinit();

    const FlushProbe = struct {
        var calls: std.atomic.Value(u32) = .init(0);
        fn flush(_: *anyopaque) void {
            _ = calls.fetchAdd(1, .acq_rel);
        }
    };
    FlushProbe.calls.store(0, .release);

    const BIG: usize = 16 * 1024 * 1024; // >= BACKPRESSURE_MIN_ALLOC_BYTES (16 MiB)
    var active_bytes = std.atomic.Value(usize).init(64 * 1024 * 1024);
    var mem_limit = std.atomic.Value(usize).init(16 * 1024 * 1024); // Strictly over pressure!
    var dummy_ctx: u8 = 0;
    pool.setBackpressure(&active_bytes, &mem_limit, @ptrCast(&dummy_ctx), FlushProbe.flush);

    // 10a. ONLY an open (uncommitted) CB holds a 16 MiB slab (`open_holds == 1, inflight_handlers == 0`).
    //      A 16 MiB miss enters the backpressure loop, calls `flush_fn` once, sees `inflight_handlers == 0`,
    //      and exits cleanly without waiting or hanging.
    const pb_open = try pool.acquireForGpuTimeline(BIG);
    var cb_open = try qs.CommandBuffer.beginTimelineWithHoldContext(stream, false, hc);
    const raw_cb_open = FakeBackend.g_last_cb.load(.acquire).?;
    defer std.heap.c_allocator.destroy(raw_cb_open);
    var enc_open = try cb_open.beginCompute();
    try enc_open.setTensor(try pb_open.buf.asTensor(&.{16}, .float32), 0);
    pool.release(pb_open);

    FlushProbe.calls.store(0, .release);
    const pb_a = try pool.acquireForGpu(BIG);
    pool.release(pb_a);
    try std.testing.expectEqual(@as(u32, 1), FlushProbe.calls.load(.acquire));
    try std.testing.expectEqual(@as(u64, 0), pool.backpressureWaitCount());

    // 10b. With BOTH `cb_open` still open (`open_holds == 1`) AND a committed in-flight CB (`inflight_handlers == 1`),
    //      a 16 MiB miss waits ONLY for the committed CB's drop and does NOT hang on `cb_open`!
    pool.clearCache();
    const worker = try FakeBackend.startWorker();
    defer FakeBackend.stopWorker(worker);
    FakeBackend.g_wait_delay_us.store(10_000, .release);

    const pb_inflight = try pool.acquireForGpuTimeline(BIG);
    var cb_in = try qs.CommandBuffer.beginTimelineWithHoldContext(stream, false, hc);
    const raw_cb_in = FakeBackend.g_last_cb.load(.acquire).?;
    defer std.heap.c_allocator.destroy(raw_cb_in);
    {
        var enc_in = try cb_in.beginCompute();
        try enc_in.setTensor(try pb_inflight.buf.asTensor(&.{16}, .float32), 0);
        enc_in.end();
    }
    try cb_in.commitAsync();
    pool.release(pb_inflight);
    pool.clearCache(); // drop into inflight_dead_bytes so acquireForGpu must miss & wait

    const pb_b = try pool.acquireForGpu(BIG);
    pool.release(pb_b);
    try std.testing.expect(pool.backpressureWaitCount() >= 1);
    try std.testing.expectEqual(@as(u32, 0), hc.inflightHandlers());
    try std.testing.expectEqual(@as(u32, 1), pb_open.buf.ownerHold().?.openCount());

    cb_in.release();
    enc_open.end();
    cb_open.release();
}

// ── Test 37 (T11 / V3): NOT_TERMINAL on Context A leaves Context B MemPool slabs healthy ──

test "residency rev3.0 T11 (V3): NOT_TERMINAL on Context A MemPool leaves Context B MemPool healthy" {
    FakeBackend.reset();
    const fallback = qs.lifecycle.hold.fallbackContext();
    try std.testing.expect(!fallback.isFaulted());

    const dev: qs.Device = .{ .vt = &FakeBackend.vt_with_handler, .raw = @ptrFromInt(0x1000), .info = .{ .backend = .metal }, .env = try qs.config.snapshot(), .facts = try sharedFakeFacts() };
    const stream: qs.Stream = .{ .vt = &FakeBackend.vt_with_handler, .raw = @ptrFromInt(0x2000) };

    const hc_a = try createFakeHc();
    defer hc_a.destroy();
    var pool_a = try qs.pool.MemPool.initWithHoldContext(std.testing.allocator, dev, stream, hc_a);

    const pb_a = try pool_a.acquireForGpuTimeline(4096);
    var cb_a = try qs.CommandBuffer.beginTimelineWithHoldContext(stream, false, hc_a);
    const raw_cb_a = FakeBackend.g_last_cb.load(.acquire).?;
    defer std.heap.c_allocator.destroy(raw_cb_a);
    {
        var enc = try cb_a.beginCompute();
        try enc.setTensor(try pb_a.buf.asTensor(&.{16}, .float32), 0);
        enc.end();
    }
    try cb_a.commitAsync();
    FakeBackend.fireCb(raw_cb_a, hal.CMD_STATUS_NOT_TERMINAL);

    try std.testing.expect(hc_a.isFaulted());
    // Critical (Rule 6 / V3): MemPool allocated slabs on `hc_a`, NOT the static process-wide fallback!
    try std.testing.expect(!fallback.isFaulted());
    pool_a.release(pb_a);
    pool_a.deinit();
    cb_a.release();

    // Context B's MemPool is completely healthy and reuses slabs normally.
    const hc_b = try createFakeHc();
    defer hc_b.destroy();
    var pool_b = try qs.pool.MemPool.initWithHoldContext(std.testing.allocator, dev, stream, hc_b);
    defer pool_b.deinit();

    const pb_b = try pool_b.acquireForGpuTimeline(4096);
    const b_raw = pb_b.buf.raw;
    try std.testing.expect(!pb_b.buf.ownerHold().?.ctx.isFaulted());
    var cb_b = try qs.CommandBuffer.beginTimelineWithHoldContext(stream, false, hc_b);
    const raw_cb_b = FakeBackend.g_last_cb.load(.acquire).?;
    defer std.heap.c_allocator.destroy(raw_cb_b);
    {
        var enc = try cb_b.beginCompute();
        try enc.setTensor(try pb_b.buf.asTensor(&.{16}, .float32), 0);
        enc.end();
    }
    try cb_b.commitAsync();
    defer {
        FakeBackend.fireCb(raw_cb_b, 0);
        cb_b.release();
    }
    pool_b.release(pb_b);

    // Timeline reuse works on healthy Context B!
    const pb_b2 = try pool_b.acquireForGpuTimeline(4096);
    defer pool_b.release(pb_b2);
    try std.testing.expectEqual(b_raw, pb_b2.buf.raw);
}

// ── Test 38 (T12 / V12): comptime assertion MAX_STREAMS == 1 ──

test "residency rev3.0 T12 (V12): MemPool pins MAX_STREAMS == 1 at comptime" {
    comptime {
        std.debug.assert(qs.pool.MAX_STREAMS == 1);
    }
    try std.testing.expectEqual(@as(usize, 1), qs.pool.MAX_STREAMS);
}

// ── Test 39 (Rule 5a / kills mutants v6 & v6b): inflight_dead_bytes enforces both pressure check and pool budget ──

test "residency rev3.0 Rule 5a: inflight_dead_bytes triggers backpressure wait on both memory_limit (v6) and pool budget (v6b)" {
    const MiB: usize = 1024 * 1024;

    // Subcase A (kills v6): `active_bytes + miss <= memory_limit`, pool budget is huge, ONLY
    // `inflight_dead_bytes` pushes `active + dead + miss > memory_limit`. Backpressure MUST wait.
    {
        FakeBackend.reset();
        FakeBackend.g_virtual_alloc.store(true, .release);
        defer FakeBackend.g_virtual_alloc.store(false, .release);

        const worker = try FakeBackend.startWorker();
        defer FakeBackend.stopWorker(worker);
        FakeBackend.g_wait_delay_us.store(10_000, .release);

        const hc = try createFakeHc();
        defer hc.destroy();
        const dev: qs.Device = .{ .vt = &FakeBackend.vt_with_handler, .raw = @ptrFromInt(0x1000), .info = .{ .backend = .metal }, .env = try qs.config.snapshot(), .facts = try sharedFakeFacts() };
        const stream: qs.Stream = .{ .vt = &FakeBackend.vt_with_handler, .raw = @ptrFromInt(0x2000) };

        var pool = try qs.pool.MemPool.initWithHoldContext(std.testing.allocator, dev, stream, hc);
        defer pool.deinit();
        _ = pool.setCacheLimit(512 * MiB); // Large budget so `live_pooled + dead <= target` is always false

        var active_bytes = std.atomic.Value(usize).init(0);
        var mem_limit = std.atomic.Value(usize).init(40 * MiB);
        pool.setBackpressure(&active_bytes, &mem_limit, null, null);

        // Pin a 32 MiB slab in an in-flight CB, then drop it from MemPool -> 32 MiB dead bytes, 0 pooled.
        const pb_dead = try pool.acquireForGpuTimeline(32 * MiB);
        var cb = try qs.CommandBuffer.beginTimelineWithHoldContext(stream, false, hc);
        const raw_cb = FakeBackend.g_last_cb.load(.acquire).?;
        defer std.heap.c_allocator.destroy(raw_cb);
        {
            var enc = try cb.beginCompute();
            try enc.setTensor(try pb_dead.buf.asTensor(&.{16}, .float32), 0);
            enc.end();
        }
        try cb.commitAsync();
        defer {
            hc.waitForInflightHandlers();
            cb.release();
        }
        pool.release(pb_dead);
        pool.clearCache();
        try std.testing.expectEqual(@as(usize, 0), pool.pooledBytes());
        try std.testing.expectEqual(@as(usize, 32 * MiB), hc.inflightDeadBytes());

        // 16 MiB miss: `0 + 16 MiB <= 40 MiB`, but `0 + 32 MiB + 16 MiB = 48 MiB > 40 MiB` -> MUST wait!
        const pb_new = try pool.acquireForGpu(16 * MiB);
        pool.release(pb_new);
        try std.testing.expect(pool.backpressureWaitCount() >= 1);
        try std.testing.expectEqual(@as(usize, 0), hc.inflightDeadBytes());
    }

    // Subcase B (kills v6b): `memory_limit == 0` (pressure check disabled), `live_pooled == 0 <= target`,
    // ONLY `inflight_dead_bytes` pushes `live_pooled + dead > target`. Backpressure MUST wait.
    {
        FakeBackend.reset();
        FakeBackend.g_virtual_alloc.store(true, .release);
        defer FakeBackend.g_virtual_alloc.store(false, .release);

        const worker = try FakeBackend.startWorker();
        defer FakeBackend.stopWorker(worker);
        FakeBackend.g_wait_delay_us.store(10_000, .release);

        const hc = try createFakeHc();
        defer hc.destroy();
        const dev: qs.Device = .{ .vt = &FakeBackend.vt_with_handler, .raw = @ptrFromInt(0x1000), .info = .{ .backend = .metal }, .env = try qs.config.snapshot(), .facts = try sharedFakeFacts() };
        const stream: qs.Stream = .{ .vt = &FakeBackend.vt_with_handler, .raw = @ptrFromInt(0x2000) };

        var pool = try qs.pool.MemPool.initWithHoldContext(std.testing.allocator, dev, stream, hc);
        defer pool.deinit();
        _ = pool.setCacheLimit(40 * MiB); // For a 16 MiB miss, target = 24 MiB

        var active_bytes = std.atomic.Value(usize).init(0);
        var mem_limit = std.atomic.Value(usize).init(0); // Pressure check disabled; isolates pool budget!
        pool.setBackpressure(&active_bytes, &mem_limit, null, null);

        const pb_dead = try pool.acquireForGpuTimeline(32 * MiB);
        var cb = try qs.CommandBuffer.beginTimelineWithHoldContext(stream, false, hc);
        const raw_cb = FakeBackend.g_last_cb.load(.acquire).?;
        defer std.heap.c_allocator.destroy(raw_cb);
        {
            var enc = try cb.beginCompute();
            try enc.setTensor(try pb_dead.buf.asTensor(&.{16}, .float32), 0);
            enc.end();
        }
        try cb.commitAsync();
        defer {
            hc.waitForInflightHandlers();
            cb.release();
        }
        pool.release(pb_dead);
        pool.clearCache();
        try std.testing.expectEqual(@as(usize, 0), pool.pooledBytes());
        try std.testing.expectEqual(@as(usize, 32 * MiB), hc.inflightDeadBytes());

        // 16 MiB miss: `live_pooled (0) <= target (24 MiB)`, but `0 + 32 MiB > 24 MiB` -> MUST wait!
        const pb_new = try pool.acquireForGpu(16 * MiB);
        pool.release(pb_new);
        try std.testing.expect(pool.backpressureWaitCount() >= 1);
        try std.testing.expectEqual(@as(usize, 0), hc.inflightDeadBytes());
    }
}

// ── Test 41 (B1 TSan/ASan stress): foreign CB completion racing evictToLimitLocked on the same slab ──

test "residency rev3.0 B1 stress (TSan): foreign CB single-RMW release races MemPool eviction without UAF" {
    FakeBackend.reset();
    const worker = try FakeBackend.startWorker();
    defer FakeBackend.stopWorker(worker);

    const hc = try createFakeHc();
    defer hc.destroy();
    const dev: qs.Device = .{ .vt = &FakeBackend.vt_with_handler, .raw = @ptrFromInt(0x1000), .info = .{ .backend = .metal }, .env = try qs.config.snapshot(), .facts = try sharedFakeFacts() };
    const stream: qs.Stream = .{ .vt = &FakeBackend.vt_with_handler, .raw = @ptrFromInt(0x2000) };

    var pool = try qs.pool.MemPool.initWithHoldContext(std.testing.allocator, dev, stream, hc);
    defer pool.deinit();

    const ITERS: usize = 128;
    for (0..ITERS) |_| {
        _ = pool.setCacheLimit(64 * 1024 * 1024);
        const pb = try pool.acquireForGpu(4096);
        const rel_before = FakeBackend.g_buf_releases.load(.acquire);

        // Foreign (non-timeline) CB binds `pb` (`foreign_holds == 1`, `refs == 2`).
        var cb = try qs.CommandBuffer.beginWithHoldContext(stream, false, hc);
        const raw_cb = FakeBackend.g_last_cb.load(.acquire).?;
        defer std.heap.c_allocator.destroy(raw_cb);
        {
            var enc = try cb.beginCompute();
            try enc.setTensor(try pb.buf.asTensor(&.{16}, .float32), 0);
            enc.end();
        }
        try cb.commitAsync();
        defer {
            hc.waitForInflightHandlers();
            cb.release();
        }

        // Return `pb` to MemPool and immediately race `setCacheLimit(0)` (`evictToLimitLocked ->
        // isBufSoleIdleForFree -> deinitSoleIdlePurge -> c_allocator.destroy`) against the
        // worker thread's `releaseGpuWithKind(false)`. Single-RMW packed `Hold.state` guarantees
        // zero touches on `Hold` after releasing the ref.
        pool.release(pb);
        _ = pool.setCacheLimit(0);
        hc.waitForInflightHandlers();

        try std.testing.expectEqual(rel_before + 1, FakeBackend.g_buf_releases.load(.acquire));
        try std.testing.expectEqual(@as(usize, 0), hc.inflightDeadBytes());
    }
}

// ── Test 42 (Fast-path & mutant regression suite: kills mutants 1..6 under Debug and ReleaseSafe) ──

test "residency rev3.0 fast paths: foreign raise, deferred drop_epoch, depth cap, seen_holds collision, bloom dedup, foreign notify" {
    // 1. Kills mutant 1 (foreign CB bind skipping foreign_holds raise on fast path).
    {
        FakeBackend.reset();
        const hc = try createFakeHc();
        defer hc.destroy();
        const dev: qs.Device = .{ .vt = &FakeBackend.vt_with_handler, .raw = @ptrFromInt(0x1000), .info = .{ .backend = .metal }, .env = try qs.config.snapshot(), .facts = try sharedFakeFacts() };
        const stream: qs.Stream = .{ .vt = &FakeBackend.vt_with_handler, .raw = @ptrFromInt(0x2000) };

        var buf = try qs.Buffer.allocWithHoldContext(dev, 4096, hc);
        defer buf.deinit();
        var cb = try qs.CommandBuffer.beginWithHoldContext(stream, false, hc);
        const raw_cb = FakeBackend.g_last_cb.load(.acquire).?;
        defer std.heap.c_allocator.destroy(raw_cb);
        var enc = try cb.beginCompute();
        try enc.setTensor(try buf.asTensor(&.{16}, .float32), 0);
        try std.testing.expectEqual(@as(u32, 1), buf.ownerHold().?.foreignCount());
        enc.end();
        cb.release();
        try std.testing.expectEqual(@as(u32, 0), buf.ownerHold().?.foreignCount());
    }

    // 2. Kills mutant 2 (deleting `drop_epoch += 1` in `endHandler` when owner notify is deferred).
    {
        FakeBackend.reset();
        const hc = try createFakeHc();
        defer hc.destroy();
        const stream: qs.Stream = .{ .vt = &FakeBackend.vt_with_handler, .raw = @ptrFromInt(0x2000) };

        var cb1 = try qs.CommandBuffer.beginTimelineWithHoldContext(stream, false, hc);
        const raw1 = FakeBackend.g_last_cb.load(.acquire).?;
        defer std.heap.c_allocator.destroy(raw1);
        try cb1.commitAsync();

        var cb2 = try qs.CommandBuffer.beginTimelineWithHoldContext(stream, false, hc);
        const raw2 = FakeBackend.g_last_cb.load(.acquire).?;
        defer std.heap.c_allocator.destroy(raw2);
        try cb2.commitAsync();

        const seen = hc.dropEpoch();
        // Complete cb1 while cb2 stays in flight (`inflight_handlers == 1`).
        FakeBackend.fireCb(raw1, 0);

        // Fallback thread fires cb2 after 20 ms so a mutant that drops `drop_epoch += 1` exits
        // `waitForDropAfter` cleanly with `false` instead of hanging.
        const FireCtx = struct {
            cb: *FakeCb,
            fn run(ctx: *@This()) void {
                _ = usleep(20_000);
                FakeBackend.fireCb(ctx.cb, 0);
            }
        };
        var fctx: FireCtx = .{ .cb = raw2 };
        const th = try std.Thread.spawn(.{}, FireCtx.run, .{&fctx});
        const dropped = hc.waitForDropAfter(seen);
        th.join();
        cb1.release();
        cb2.release();
        try std.testing.expect(dropped);
    }

    // 3. Kills mutant 3 (`depth > MAX_INFLIGHT_CBS + 1` off-by-one skip of `waitForCapacity`).
    {
        FakeBackend.reset();
        const worker = try FakeBackend.startWorker();
        defer FakeBackend.stopWorker(worker);
        FakeBackend.g_wait_delay_us.store(2_000, .release);

        const hc = try createFakeHc();
        defer hc.destroy();
        const stream: qs.Stream = .{ .vt = &FakeBackend.vt_with_handler, .raw = @ptrFromInt(0x2000) };

        var raw_cbs: [14]*FakeCb = undefined;
        var cbs: [14]qs.CommandBuffer = undefined;
        var n_made: usize = 0;
        defer {
            hc.waitForInflightHandlers();
            for (0..n_made) |k| {
                cbs[k].release();
                std.heap.c_allocator.destroy(raw_cbs[k]);
            }
        }
        for (0..14) |k| {
            cbs[k] = try qs.CommandBuffer.beginTimelineWithHoldContext(stream, false, hc);
            raw_cbs[k] = FakeBackend.g_last_cb.load(.acquire).?;
            n_made = k + 1;
            try cbs[k].commitAsync();
            try std.testing.expect(hc.inflightHandlers() <= HoldContext.MAX_INFLIGHT_CBS);
        }
    }

    // 4. Kills mutant 4 (`seen_holds[slot] != null` false hit on hash collision; exercised in ReleaseSafe).
    {
        FakeBackend.reset();
        const hc = try createFakeHc();
        defer hc.destroy();
        const dev: qs.Device = .{ .vt = &FakeBackend.vt_with_handler, .raw = @ptrFromInt(0x1000), .info = .{ .backend = .metal }, .env = try qs.config.snapshot(), .facts = try sharedFakeFacts() };
        const stream: qs.Stream = .{ .vt = &FakeBackend.vt_with_handler, .raw = @ptrFromInt(0x2000) };

        var bufs: [32]qs.Buffer = undefined;
        for (0..32) |i| {
            bufs[i] = try qs.Buffer.allocWithHoldContext(dev, 4096, hc);
        }
        defer for (&bufs) |*b| b.deinit();

        const slotOf = struct {
            fn f(h: *const Hold) usize {
                const x = @intFromPtr(h);
                return @intCast(((x >> 5) ^ (x >> 11)) & 15);
            }
        }.f;

        var idx_a: usize = 0;
        var idx_b: usize = 0;
        var found_pair = false;
        outer: for (0..32) |i| {
            const sa = slotOf(bufs[i].ownerHold().?);
            for (i + 1..32) |j| {
                if (slotOf(bufs[j].ownerHold().?) == sa) {
                    idx_a = i;
                    idx_b = j;
                    found_pair = true;
                    break :outer;
                }
            }
        }
        try std.testing.expect(found_pair);

        var cb = try qs.CommandBuffer.beginTimelineWithHoldContext(stream, false, hc);
        const raw_cb = FakeBackend.g_last_cb.load(.acquire).?;
        defer std.heap.c_allocator.destroy(raw_cb);
        var enc = try cb.beginCompute();
        try enc.setTensor(try bufs[idx_a].asTensor(&.{16}, .float32), 0);
        try enc.setTensor(try bufs[idx_b].asTensor(&.{16}, .float32), 1);
        try std.testing.expectEqual(@as(u32, 1), bufs[idx_a].ownerHold().?.openCount());
        try std.testing.expectEqual(@as(u32, 1), bufs[idx_b].ownerHold().?.openCount());
        enc.end();
        cb.release();
    }

    // 5. Kills mutant 5 (deleting `self.bloom |= mask` in `HoldList.appendOpen`).
    {
        FakeBackend.reset();
        const hc = try createFakeHc();
        defer hc.destroy();
        const dev: qs.Device = .{ .vt = &FakeBackend.vt_with_handler, .raw = @ptrFromInt(0x1000), .info = .{ .backend = .metal }, .env = try qs.config.snapshot(), .facts = try sharedFakeFacts() };
        const stream: qs.Stream = .{ .vt = &FakeBackend.vt_with_handler, .raw = @ptrFromInt(0x2000) };

        var buf = try qs.Buffer.allocWithHoldContext(dev, 4096, hc);
        defer buf.deinit();
        const h = buf.ownerHold().?;

        var cb = try qs.CommandBuffer.beginTimelineWithHoldContext(stream, false, hc);
        const raw_cb = FakeBackend.g_last_cb.load(.acquire).?;
        defer std.heap.c_allocator.destroy(raw_cb);
        try cb.addHold(h);
        try cb.addHold(h);
        try std.testing.expectEqual(@as(u32, 1), h.openCount());
        try std.testing.expectEqual(@as(u32, 2), h.refCount());
        cb.release();
        try std.testing.expectEqual(@as(u32, 0), h.openCount());
        try std.testing.expectEqual(@as(u32, 1), h.refCount());
    }

    // 6. Kills mutant 6 (skipping foreign `HoldContext` retain & notify in `releaseAllGpuImpl`).
    {
        FakeBackend.reset();
        const hc_a = try createFakeHc();
        defer hc_a.destroy();
        const hc_b = try createFakeHc();
        defer hc_b.destroy();
        const dev: qs.Device = .{ .vt = &FakeBackend.vt_with_handler, .raw = @ptrFromInt(0x1000), .info = .{ .backend = .metal }, .env = try qs.config.snapshot(), .facts = try sharedFakeFacts() };
        const stream_a: qs.Stream = .{ .vt = &FakeBackend.vt_with_handler, .raw = @ptrFromInt(0x2000) };

        var buf_b = try qs.Buffer.allocWithHoldContext(dev, 4096, hc_b);
        defer buf_b.deinit();
        const h_b = buf_b.ownerHold().?;

        var cb_a = try qs.CommandBuffer.beginWithHoldContext(stream_a, false, hc_a);
        const raw_a = FakeBackend.g_last_cb.load(.acquire).?;
        defer std.heap.c_allocator.destroy(raw_a);
        {
            var enc = try cb_a.beginCompute();
            try enc.setTensor(try buf_b.asTensor(&.{16}, .float32), 0);
            enc.end();
        }
        try cb_a.commitAsync();
        defer cb_a.release();

        const WaitCtx = struct {
            h: *const Hold,
            done: std.atomic.Value(bool) = .init(false),
            err: ?Error = null,
            fn run(ctx: *@This()) void {
                ctx.h.waitForReuse() catch |e| {
                    ctx.err = e;
                };
                ctx.done.store(true, .release);
            }
        };
        var wctx: WaitCtx = .{ .h = h_b };
        const wth = try std.Thread.spawn(.{}, WaitCtx.run, .{&wctx});

        // Give waiter time to enter `hc_b.waitGpuHoldsZero`, then fire CB on `hc_a`.
        _ = usleep(10_000);
        FakeBackend.fireCb(raw_a, 0);

        // Watchdog: if `hc_b.notifyDrops()` was skipped (mutant 6), fail fast instead of hanging!
        var waited_ms: usize = 0;
        while (!wctx.done.load(.acquire) and waited_ms < 200) : (waited_ms += 5) {
            _ = usleep(5_000);
        }
        const woke_cleanly = wctx.done.load(.acquire);
        if (!woke_cleanly) {
            hc_b.markFaulted(); // Unstick waiter thread so test fails cleanly
        }
        wth.join();
        try std.testing.expect(woke_cleanly);
        try std.testing.expect(wctx.err == null);
    }
}

// ══════════════════════════════════════════════════════════════════════════════
// Teardown Design r3 (One Owner Gate + Refcounted Cores + T01): H1 through H7
// ══════════════════════════════════════════════════════════════════════════════

// ── Test 43 (H1 / P05): WrapEntry across foreign CB + invalidate + Context A teardown ──

test "teardown r3 H1 (P05): WrapEntry evicts+commits while owner alive and skips dead queue after Context A deinit" {
    // Part A: Context A stays alive across foreign CB B -> evictResident removes AND commits.
    {
        FakeBackend.reset();
        const fq = try std.heap.c_allocator.create(FakeQueue);
        fq.* = .{};
        defer std.heap.c_allocator.destroy(fq);
        FakeBackend.g_tracked_queue.store(fq, .release);

        const dev: qs.Device = .{ .vt = &FakeBackend.vt_with_handler, .raw = @ptrFromInt(0x1000), .info = .{ .backend = .metal }, .env = try qs.config.snapshot(), .facts = try sharedFakeFacts() };
        const stream_a: qs.Stream = .{ .vt = &FakeBackend.vt_with_handler, .raw = @ptrCast(fq) };
        const stream_b: qs.Stream = .{ .vt = &FakeBackend.vt_with_handler, .raw = @ptrFromInt(0x2008) };

        const hc_a = try createQueueHc(stream_a);
        var ctx_a: qs.Context = .{
            .allocator = std.testing.allocator,
            .dev = dev,
            .queue = stream_a,
            .pipelines = qs.PipelineCache.init(std.testing.allocator),
            .wraps = qs.WrapCache.initWithVTableAndHoldContext(std.testing.allocator, &FakeBackend.vt_with_handler, hc_a),
            .hold_ctx = hc_a,
        };
        defer ctx_a.deinit();

        const hc_b = try createQueueHc(stream_b);
        defer hc_b.destroy();

        var host_mem: [64]f32 align(16) = @splat(1.0);
        const wres = try ctx_a.wraps.wrapAndWire(dev, @ptrCast(&host_mem), @sizeOf(@TypeOf(host_mem)), null);
        try std.testing.expect(wres.wired);
        const t = try ctx_a.wraps.wrapTensor(dev, @ptrCast(&host_mem), &.{64}, .float32);

        var cb_b = try qs.CommandBuffer.beginWithHoldContext(stream_b, false, hc_b);
        const raw_cb_b = FakeBackend.g_last_cb.load(.acquire).?;
        defer std.heap.c_allocator.destroy(raw_cb_b);
        {
            var enc = try cb_b.beginCompute();
            try enc.setTensor(t, 0);
            enc.end();
        }
        try cb_b.commitAsync();

        // Invalidate on Context A while foreign CB B still holds the WrapEntry.
        ctx_a.invalidateExternalRange(&host_mem, @sizeOf(@TypeOf(host_mem)));
        try std.testing.expectEqual(@as(u32, 0), FakeBackend.g_residency_removes.load(.acquire));
        try std.testing.expectEqual(@as(u32, 0), FakeBackend.g_residency_commits.load(.acquire));

        // Context B completes while Context A is alive -> WrapEntry.drop evicts AND commits!
        FakeBackend.fireCb(raw_cb_b, 0);
        cb_b.release();
        try std.testing.expectEqual(@as(u32, 1), FakeBackend.g_residency_removes.load(.acquire));
        try std.testing.expectEqual(@as(u32, 1), FakeBackend.g_residency_commits.load(.acquire));
        try std.testing.expectEqual(@as(u32, 0), FakeBackend.g_residency_dead_touches.load(.acquire));
    }

    // Part B: Context A invalidates and deinits BEFORE foreign CB B completes -> zero dead-queue touch!
    {
        FakeBackend.reset();
        const fq = try std.heap.c_allocator.create(FakeQueue);
        fq.* = .{};
        defer std.heap.c_allocator.destroy(fq);
        FakeBackend.g_tracked_queue.store(fq, .release);

        const dev: qs.Device = .{ .vt = &FakeBackend.vt_with_handler, .raw = @ptrFromInt(0x1000), .info = .{ .backend = .metal }, .env = try qs.config.snapshot(), .facts = try sharedFakeFacts() };
        const stream_a: qs.Stream = .{ .vt = &FakeBackend.vt_with_handler, .raw = @ptrCast(fq) };
        const stream_b: qs.Stream = .{ .vt = &FakeBackend.vt_with_handler, .raw = @ptrFromInt(0x2008) };

        const hc_a = try createQueueHc(stream_a);
        var ctx_a: qs.Context = .{
            .allocator = std.testing.allocator,
            .dev = dev,
            .queue = stream_a,
            .pipelines = qs.PipelineCache.init(std.testing.allocator),
            .wraps = qs.WrapCache.initWithVTableAndHoldContext(std.testing.allocator, &FakeBackend.vt_with_handler, hc_a),
            .hold_ctx = hc_a,
        };

        const hc_b = try createQueueHc(stream_b);
        defer hc_b.destroy();

        var host_mem: [64]f32 align(16) = @splat(2.0);
        const wres = try ctx_a.wraps.wrapAndWire(dev, @ptrCast(&host_mem), @sizeOf(@TypeOf(host_mem)), null);
        try std.testing.expect(wres.wired);
        const t = try ctx_a.wraps.wrapTensor(dev, @ptrCast(&host_mem), &.{64}, .float32);

        var cb_b = try qs.CommandBuffer.beginWithHoldContext(stream_b, false, hc_b);
        const raw_cb_b = FakeBackend.g_last_cb.load(.acquire).?;
        defer std.heap.c_allocator.destroy(raw_cb_b);
        {
            var enc = try cb_b.beginCompute();
            try enc.setTensor(t, 0);
            enc.end();
        }
        try cb_b.commitAsync();

        // Context A invalidates and tears down completely (owner gate closed, `fq.alive = false`).
        ctx_a.invalidateExternalRange(&host_mem, @sizeOf(@TypeOf(host_mem)));
        ctx_a.deinit();
        try std.testing.expect(!fq.alive.load(.acquire));

        const rel_before = FakeBackend.g_buf_releases.load(.acquire);
        // Foreign CB B completes late -> WrapEntry.drop skips dead queue, frees buffer cleanly!
        FakeBackend.fireCb(raw_cb_b, 0);
        cb_b.release();

        try std.testing.expectEqual(rel_before + 1, FakeBackend.g_buf_releases.load(.acquire));
        try std.testing.expectEqual(@as(u32, 0), FakeBackend.g_residency_removes.load(.acquire));
        try std.testing.expectEqual(@as(u32, 0), FakeBackend.g_residency_dead_touches.load(.acquire));
    }
}

// ── Test 45 (H3 / P16, C01): commit after Context.deinit is refused cleanly ──

test "teardown r3 H3 (P16, C01): commitAsync after Context.deinit returns CommandBufferCommitFailed, stays recording, touches zero dead queue" {
    FakeBackend.reset();
    const fq = try std.heap.c_allocator.create(FakeQueue);
    fq.* = .{};
    defer std.heap.c_allocator.destroy(fq);
    FakeBackend.g_tracked_queue.store(fq, .release);

    const dev: qs.Device = .{ .vt = &FakeBackend.vt_with_handler, .raw = @ptrFromInt(0x1000), .info = .{ .backend = .metal }, .env = try qs.config.snapshot(), .facts = try sharedFakeFacts() };
    const stream: qs.Stream = .{ .vt = &FakeBackend.vt_with_handler, .raw = @ptrCast(fq) };
    const hc = try createQueueHc(stream);
    var ctx: qs.Context = .{
        .allocator = std.testing.allocator,
        .dev = dev,
        .queue = stream,
        .pipelines = qs.PipelineCache.init(std.testing.allocator),
        .wraps = qs.WrapCache.initWithVTableAndHoldContext(std.testing.allocator, &FakeBackend.vt_with_handler, hc),
        .hold_ctx = hc,
    };

    const Res = struct {
        hold: Hold,
        dropped: std.atomic.Value(bool) = .init(false),
        fn onDrop(h: *Hold) void {
            const self: *@This() = @fieldParentPtr("hold", h);
            self.dropped.store(true, .release);
        }
    };
    var res = Res{ .hold = Hold.init(Res.onDrop, hc) };

    var cb = try ctx.beginCommandBuffer(false);
    const raw_cb = FakeBackend.g_last_cb.load(.acquire).?;
    defer std.heap.c_allocator.destroy(raw_cb);
    {
        var enc = try cb.beginCompute();
        try enc.addHold(&res.hold);
        enc.end();
    }
    res.hold.release(); // CB holds the last open ref.

    // Destroy Context while CB is still `.recording` (`CmdState` retains `hc`, `fq.alive = false`).
    ctx.deinit();
    try std.testing.expect(!fq.alive.load(.acquire));

    // Commit MUST be refused before touching C/backend commit, keeping CB `.recording`.
    try std.testing.expectError(Error.CommandBufferCommitFailed, cb.commitAsync());
    try std.testing.expectEqual(qs.encoder.Phase.recording, cb.phase().?);
    try std.testing.expectEqual(@as(u32, 0), FakeBackend.g_cmd_commits.load(.acquire));
    try std.testing.expectEqual(@as(u32, 0), FakeBackend.g_residency_dead_touches.load(.acquire));
    try std.testing.expectEqual(@as(u32, 1), res.hold.openCount());
    try std.testing.expectEqual(@as(u32, 0), res.hold.gpuCount());
    try std.testing.expect(!res.dropped.load(.acquire));

    // Caller's `release()` drops the open hold cleanly and unrefs `CmdState`'s `hc` ref.
    cb.release();
    try std.testing.expect(res.dropped.load(.acquire));
}

// ── Test 47 (H5 / T07, Clause 1c): mismatched queue/HoldContext refused at begin & pool init ──

test "teardown r3 H5 (T07, 1c): beginWithHoldContext and MemPool refuse mismatched queue and HoldContext" {
    FakeBackend.reset();
    const dev: qs.Device = .{ .vt = &FakeBackend.vt_with_handler, .raw = @ptrFromInt(0x1000), .info = .{ .backend = .metal }, .env = try qs.config.snapshot(), .facts = try sharedFakeFacts() };
    const stream_a: qs.Stream = .{ .vt = &FakeBackend.vt_with_handler, .raw = @ptrFromInt(0x2000) };
    const stream_b: qs.Stream = .{ .vt = &FakeBackend.vt_with_handler, .raw = @ptrFromInt(0x2008) };

    const hc_a = try createQueueHc(stream_a);
    defer hc_a.destroy();
    const hc_b = try createQueueHc(stream_b);
    defer hc_b.destroy();

    // Mismatched stream_a + hc_b is deterministically refused on all entry points!
    try std.testing.expectError(Error.UnsupportedOperation, qs.CommandBuffer.beginWithHoldContext(stream_a, false, hc_b));
    try std.testing.expectError(Error.UnsupportedOperation, qs.CommandBuffer.beginTimelineWithHoldContext(stream_a, false, hc_b));
    try std.testing.expectError(Error.UnsupportedOperation, qs.pool.MemPool.initWithHoldContext(std.testing.allocator, dev, stream_a, hc_b));
    try std.testing.expectError(Error.UnsupportedOperation, qs.pool.MemPool.createHeapForTest(std.testing.allocator, dev, stream_a, hc_b));

    // Matching stream_a + hc_a succeeds.
    var cb = try qs.CommandBuffer.beginWithHoldContext(stream_a, false, hc_a);
    const raw_cb = FakeBackend.g_last_cb.load(.acquire).?;
    cb.release();
    std.heap.c_allocator.destroy(raw_cb);
}

// ── Test 48 (H6 / order): commit paused before beginHandler during Context.deinit is refused ──

test "teardown r3 H6 (order): commit paused before beginHandler while Context.deinit closes owner gate is refused" {
    FakeBackend.reset();
    const PauseHook = struct {
        var armed: std.atomic.Value(bool) = .init(false);
        var paused: std.atomic.Value(bool) = .init(false);
        var release_commit: std.atomic.Value(bool) = .init(false);

        fn onBeforeBeginHandler() void {
            if (armed.swap(false, .acq_rel)) {
                paused.store(true, .release);
                while (!release_commit.load(.acquire)) {
                    _ = usleep(1_000);
                }
            }
        }
    };
    PauseHook.armed.store(false, .release);
    PauseHook.paused.store(false, .release);
    PauseHook.release_commit.store(false, .release);
    qs.encoder.setTestBeforeBeginHandlerHookForTest(PauseHook.onBeforeBeginHandler);
    defer qs.encoder.setTestBeforeBeginHandlerHookForTest(null);

    const fq = try std.heap.c_allocator.create(FakeQueue);
    fq.* = .{};
    defer std.heap.c_allocator.destroy(fq);
    FakeBackend.g_tracked_queue.store(fq, .release);

    const dev: qs.Device = .{ .vt = &FakeBackend.vt_with_handler, .raw = @ptrFromInt(0x1000), .info = .{ .backend = .metal }, .env = try qs.config.snapshot(), .facts = try sharedFakeFacts() };
    const stream: qs.Stream = .{ .vt = &FakeBackend.vt_with_handler, .raw = @ptrCast(fq) };
    const hc = try createQueueHc(stream);
    var ctx: qs.Context = .{
        .allocator = std.testing.allocator,
        .dev = dev,
        .queue = stream,
        .pipelines = qs.PipelineCache.init(std.testing.allocator),
        .wraps = qs.WrapCache.initWithVTableAndHoldContext(std.testing.allocator, &FakeBackend.vt_with_handler, hc),
        .hold_ctx = hc,
    };

    // CB 1 is already committed and in flight so `Context.deinit`'s `waitForInflightHandlers()` blocks.
    // This guarantees we kill the mutant that puts `waitForInflightHandlers()` BEFORE `closeOwner()`!
    var cb1 = try ctx.beginCommandBuffer(false);
    const raw_cb1 = FakeBackend.g_last_cb.load(.acquire).?;
    defer std.heap.c_allocator.destroy(raw_cb1);
    try cb1.commitAsync();

    // CB 2 is ready to commit and will pause right BEFORE `hc.beginHandler()`.
    var cb2 = try ctx.beginCommandBuffer(false);
    const raw_cb2 = FakeBackend.g_last_cb.load(.acquire).?;
    defer std.heap.c_allocator.destroy(raw_cb2);

    const CommitCtx = struct {
        cb: *qs.CommandBuffer,
        err: ?Error = null,
        fn run(self: *@This()) void {
            self.cb.commitAsync() catch |e| {
                self.err = e;
            };
        }
    };
    PauseHook.armed.store(true, .release);
    var cctx: CommitCtx = .{ .cb = &cb2 };
    const cth = try std.Thread.spawn(.{}, CommitCtx.run, .{&cctx});
    var wait_pause_ms: usize = 0;
    while (!PauseHook.paused.load(.acquire) and wait_pause_ms < 250) : (wait_pause_ms += 1) {
        _ = usleep(1_000);
    }
    if (!PauseHook.paused.load(.acquire)) {
        PauseHook.release_commit.store(true, .release);
        cth.join();
        FakeBackend.fireCb(raw_cb1, 0);
        ctx.deinit();
        cb1.release();
        cb2.release();
        return error.TestUnexpectedResult;
    }

    // Start `ctx.deinit()` on a thread: with correct order (`closeOwner()` BEFORE `waitForInflightHandlers()`),
    // `OWNER_CLOSED` is set IMMEDIATELY while `deinit` waits on CB 1!
    const DeinitCtx = struct {
        ctx_ptr: *qs.Context,
        fn run(self: *@This()) void {
            self.ctx_ptr.deinit();
        }
    };
    var dctx: DeinitCtx = .{ .ctx_ptr = &ctx };
    const dth = try std.Thread.spawn(.{}, DeinitCtx.run, .{&dctx});

    // Give `ctx.deinit()` time to close the owner gate and enter `waitForInflightHandlers()`.
    _ = usleep(20_000);
    // Release CB 2 WHILE CB 1 is still in flight -> CB 2 MUST be refused with `CommandBufferCommitFailed`!
    PauseHook.release_commit.store(true, .release);
    cth.join();

    // Complete CB 1 (and CB 2 if a mutant let CB 2 commit!) so `ctx.deinit()` ALWAYS finishes cleanly.
    FakeBackend.fireCb(raw_cb1, 0);
    FakeBackend.fireCb(raw_cb2, 0);
    dth.join();

    cb1.release();
    cb2.release();
    try std.testing.expectEqual(Error.CommandBufferCommitFailed, cctx.err orelse return error.TestUnexpectedResult);
    try std.testing.expectEqual(@as(u32, 1), FakeBackend.g_cmd_commits.load(.acquire)); // Only CB 1!
    try std.testing.expectEqual(@as(u32, 0), FakeBackend.g_residency_dead_touches.load(.acquire));
}

// ── Test 50 (Erratum r3.1): 32/10/12/10 packed Hold.state lane widths, >65536 refs, and refs boundary ──

test "teardown r3.1: Hold.state 32/10/12/10 lanes support 70,000+ refs, lane isolation, and 2^31-1 boundary" {
    FakeBackend.reset();
    const hc = try createFakeHc();
    defer hc.destroy();

    const Box = struct {
        hold: Hold,
        dropped: std.atomic.Value(bool) = .init(false),
        fn onDrop(h: *Hold) void {
            const self: *@This() = @fieldParentPtr("hold", h);
            self.dropped.store(true, .release);
        }
    };
    var box = Box{ .hold = Hold.init(Box.onDrop, hc) };

    // 1. 70,000 retains (crosses both old 16-bit 0x7FFF and 0xFFFF boundaries without panicking or carrying).
    const n_views: u32 = 70_000;
    for (0..n_views) |_| box.hold.retain();
    try std.testing.expectEqual(@as(u32, 1 + n_views), box.hold.refCount());
    try std.testing.expectEqual(@as(u32, 0), box.hold.openCount());
    try std.testing.expectEqual(@as(u32, 0), box.hold.gpuCount());
    try std.testing.expectEqual(@as(u32, 0), box.hold.foreignCount());
    try std.testing.expect(box.hold.isIdle());
    try std.testing.expect(!box.hold.isSoleIdle());

    // 2. While `refs > 65536`, verify open/gpu/foreign lane offsets and `waitForReuse` / `isIdle`!
    box.hold.acquireOpen();
    try std.testing.expectEqual(@as(u32, 2 + n_views), box.hold.refCount());
    try std.testing.expectEqual(@as(u32, 1), box.hold.openCount());
    try std.testing.expectEqual(@as(u32, 0), box.hold.gpuCount());
    try std.testing.expectEqual(@as(u32, 1), box.hold.foreignCount());
    try std.testing.expect(!box.hold.isIdle());
    try std.testing.expectError(Error.Busy, box.hold.waitForReuse());

    box.hold.promoteOpenToGpu();
    try std.testing.expectEqual(@as(u32, 2 + n_views), box.hold.refCount());
    try std.testing.expectEqual(@as(u32, 0), box.hold.openCount());
    try std.testing.expectEqual(@as(u32, 1), box.hold.gpuCount());
    try std.testing.expectEqual(@as(u32, 1), box.hold.foreignCount());
    try std.testing.expect(!box.hold.isIdle());

    try std.testing.expect(box.hold.releaseGpu());
    try std.testing.expectEqual(@as(u32, 1 + n_views), box.hold.refCount());
    try std.testing.expectEqual(@as(u32, 0), box.hold.openCount());
    try std.testing.expectEqual(@as(u32, 0), box.hold.gpuCount());
    try std.testing.expectEqual(@as(u32, 0), box.hold.foreignCount());
    try std.testing.expect(box.hold.isIdle());
    try box.hold.waitForReuse();

    for (0..n_views) |_| box.hold.release();
    try std.testing.expect(box.hold.isSoleIdle());

    // 3. Exact 32-bit half-range boundary (`MAX_REFS = 2^31 - 1`): increment `2^31 - 2 -> 2^31 - 1`
    //    succeeds with zero carry into `open_holds`, and `release` decrements cleanly back.
    try std.testing.expectEqual(@as(u32, 0x7FFF_FFFF), Hold.MAX_REFS);
    try std.testing.expectEqual(@as(u32, 511), Hold.MAX_OPEN);
    try std.testing.expectEqual(@as(u32, 2047), Hold.MAX_GPU);
    try std.testing.expectEqual(@as(u32, 511), Hold.MAX_FOREIGN);
    box.hold.setRefsForTest(Hold.MAX_REFS - 1);
    box.hold.retain();
    try std.testing.expectEqual(Hold.MAX_REFS, box.hold.refCount());
    try std.testing.expectEqual(@as(u32, 0), box.hold.openCount());
    try std.testing.expectEqual(@as(u32, 0), box.hold.gpuCount());
    try std.testing.expectEqual(@as(u32, 0), box.hold.foreignCount());
    box.hold.release();
    try std.testing.expectEqual(Hold.MAX_REFS - 1, box.hold.refCount());

    // Restore to 1 and drop cleanly.
    box.hold.setRefsForTest(1);
    try std.testing.expect(box.hold.isSoleIdle());
    box.hold.release();
    try std.testing.expect(box.dropped.load(.acquire));
}

// ── Test 51 (Kills a4, a5, a6 + Item 5 skip-purge-on-closed-gate) ──

test "teardown r3 review: failed alloc balances checked_out (a4), teardown evicts+commits before purge (a5), CmdState unrefs hc (a6), and closed gate skips purge" {
    // 1. Kills mutant a4 (`MemPool.acquireImpl` errdefer leaks `checked_out` on failed fresh alloc).
    {
        FakeBackend.reset();
        const dev: qs.Device = .{ .vt = &FakeBackend.vt_with_handler, .raw = @ptrFromInt(0x1000), .info = .{ .backend = .metal }, .env = try qs.config.snapshot(), .facts = try sharedFakeFacts() };
        const stream: qs.Stream = .{ .vt = &FakeBackend.vt_with_handler, .raw = @ptrFromInt(0x2000) };
        const hc = try createQueueHc(stream);
        defer hc.destroy();

        const pool = try qs.pool.MemPool.createHeapForTest(std.testing.allocator, dev, stream, hc);
        FakeBackend.g_fail_alloc.store(true, .release);
        try std.testing.expectError(Error.OutOfMemory, pool.acquireForGpu(4096));
        FakeBackend.g_fail_alloc.store(false, .release);

        // `checked_out` MUST have rolled back to 0, so `deinit()` immediately destroys & poisons core!
        pool.deinit();
        try std.testing.expect(pool.isPoisonedForTest());
    }

    // 2. Kills mutant a5 (`MemPool.deinit` / `deinitBucketBufLocked` skips evict+commit before purge).
    {
        FakeBackend.reset();
        const dev: qs.Device = .{ .vt = &FakeBackend.vt_with_handler, .raw = @ptrFromInt(0x1000), .info = .{ .backend = .metal }, .env = try qs.config.snapshot(), .facts = try sharedFakeFacts() };
        const stream: qs.Stream = .{ .vt = &FakeBackend.vt_with_handler, .raw = @ptrFromInt(0x2000) };
        const hc = try createQueueHc(stream);
        defer hc.destroy();

        const pool = try qs.pool.MemPool.createHeapForTest(std.testing.allocator, dev, stream, hc);
        const pb = try pool.acquireForGpu(4096);
        try std.testing.expect(pb.buf.isWired());
        pool.release(pb); // sits resident and sole-idle in bucket

        // Close owner gate first (exact Runtime.deinitInPlace order) and reset order counters.
        hc.closeOwner();
        FakeBackend.g_residency_removes.store(0, .release);
        FakeBackend.g_residency_commits.store(0, .release);
        FakeBackend.g_buf_releases.store(0, .release);
        FakeBackend.g_residency_order_seq.store(0, .release);
        FakeBackend.g_last_evict_seq.store(0, .release);
        FakeBackend.g_last_commit_seq.store(0, .release);
        FakeBackend.g_last_release_seq.store(0, .release);

        pool.deinit();
        try std.testing.expect(pool.isPoisonedForTest());
        try std.testing.expectEqual(@as(u32, 1), FakeBackend.g_residency_removes.load(.acquire));
        try std.testing.expectEqual(@as(u32, 1), FakeBackend.g_residency_commits.load(.acquire));
        try std.testing.expectEqual(@as(u32, 1), FakeBackend.g_buf_releases.load(.acquire));
        const ev_seq = FakeBackend.g_last_evict_seq.load(.acquire);
        const cm_seq = FakeBackend.g_last_commit_seq.load(.acquire);
        const rel_seq = FakeBackend.g_last_release_seq.load(.acquire);
        try std.testing.expect(ev_seq > 0 and cm_seq > ev_seq and rel_seq > cm_seq);
    }

    // 3. Kills mutant a6 (`CmdState` release/wait drops its `hc.unref()`).
    {
        FakeBackend.reset();
        const stream: qs.Stream = .{ .vt = &FakeBackend.vt_with_handler, .raw = @ptrFromInt(0x2000) };
        const hc = try createQueueHc(stream);
        defer hc.destroy();

        const base_refs = hc.refCountForTest();
        // (a) Uncommitted `release()` returns `hc.refs` to baseline.
        {
            var cb = try qs.CommandBuffer.beginWithHoldContext(stream, false, hc);
            const raw_cb = FakeBackend.g_last_cb.load(.acquire).?;
            defer std.heap.c_allocator.destroy(raw_cb);
            try std.testing.expectEqual(base_refs + 1, hc.refCountForTest());
            cb.release();
            try std.testing.expectEqual(base_refs, hc.refCountForTest());
        }
        // (b) Committed `commitAsync()` + completion + `wait()` returns `hc.refs` to baseline.
        {
            var cb = try qs.CommandBuffer.beginWithHoldContext(stream, false, hc);
            const raw_cb = FakeBackend.g_last_cb.load(.acquire).?;
            defer std.heap.c_allocator.destroy(raw_cb);
            try std.testing.expectEqual(base_refs + 1, hc.refCountForTest());
            try cb.commitAsync();
            try std.testing.expectEqual(base_refs + 2, hc.refCountForTest()); // CmdState + beginHandler
            FakeBackend.fireCb(raw_cb, 0);
            try std.testing.expectEqual(base_refs + 1, hc.refCountForTest()); // CmdState only
            _ = try cb.wait();
            try std.testing.expectEqual(base_refs, hc.refCountForTest());
        }
    }

    // 4. Item 5: when `closeOwner()` has already refused eviction (`evictResident() == false`),
    //    `Buffer.deinit()` still releases the buffer cleanly without touching the dead queue.
    {
        FakeBackend.reset();
        const dev: qs.Device = .{ .vt = &FakeBackend.vt_with_handler, .raw = @ptrFromInt(0x1000), .info = .{ .backend = .metal }, .env = try qs.config.snapshot(), .facts = try sharedFakeFacts() };
        const stream: qs.Stream = .{ .vt = &FakeBackend.vt_with_handler, .raw = @ptrFromInt(0x2000) };
        const hc = try createQueueHc(stream);
        defer hc.destroy();

        var buf = try qs.Buffer.allocWithHoldContext(dev, 4096, hc);
        try std.testing.expect(buf.wire());
        hc.closeOwner();

        const rel_before = FakeBackend.g_buf_releases.load(.acquire);
        buf.deinit();
        try std.testing.expectEqual(rel_before + 1, FakeBackend.g_buf_releases.load(.acquire));
    }
}

// ── Test 52 (B18): completion trampoline double-fire panics in ALL build modes (incl. ReleaseFast) ──

test "B18: completion trampoline fired twice panics in every build mode (including ReleaseFast)" {
    if (builtin.sanitize_thread) return; // fork() is unsupported under ThreadSanitizer.
    if (builtin.os.tag != .macos and builtin.os.tag != .linux) return;

    const posix = struct {
        extern "c" fn fork() std.c.pid_t;
        extern "c" fn pipe(fds: *[2]std.c.fd_t) c_int;
        extern "c" fn dup2(oldfd: std.c.fd_t, newfd: std.c.fd_t) c_int;
        extern "c" fn _exit(status: c_int) noreturn;
    };

    var fds: [2]std.c.fd_t = .{ -1, -1 };
    try std.testing.expectEqual(@as(c_int, 0), posix.pipe(&fds));

    const pid = posix.fork();
    try std.testing.expect(pid >= 0);
    if (pid == 0) {
        _ = std.c.close(fds[0]);
        _ = posix.dup2(fds[1], 2);
        _ = std.c.close(fds[1]);

        FakeBackend.reset();
        const stream: qs.Stream = .{ .vt = &FakeBackend.vt_with_handler, .raw = @ptrFromInt(0x2000) };
        const hc = createQueueHc(stream) catch posix._exit(2);
        var cb = qs.CommandBuffer.beginWithHoldContext(stream, false, hc) catch posix._exit(3);
        const raw_cb = FakeBackend.g_last_cb.load(.acquire) orelse posix._exit(4);
        cb.commitAsync() catch posix._exit(5);

        const hfn = raw_cb.handler_fn orelse posix._exit(6);
        const hctx = raw_cb.handler_ctx;
        // 1st fire: valid completion. Write marker after it returns so parent distinguishes
        // an early first-fire panic from the required second-fire panic (#918).
        hfn(hctx, 0);
        const marker = "B18_FIRST_FIRE_OK\n";
        _ = std.c.write(2, marker.ptr, marker.len);
        // 2nd fire: MUST hard-panic in every build mode (including ReleaseFast).
        hfn(hctx, 0);
        posix._exit(0);
    }

    _ = std.c.close(fds[1]);
    var err_buf: [2048]u8 = undefined;
    var total: usize = 0;
    while (total < err_buf.len) {
        const n = std.c.read(fds[0], err_buf[total..].ptr, err_buf.len - total);
        if (n <= 0) break;
        total += @intCast(n);
    }
    _ = std.c.close(fds[0]);

    var status: c_int = 0;
    _ = std.c.waitpid(pid, &status, 0);
    const ustatus: u32 = @bitCast(status);
    const exited_zero = std.c.W.IFEXITED(ustatus) and std.c.W.EXITSTATUS(ustatus) == 0;
    try std.testing.expect(!exited_zero);
    const stderr_text = err_buf[0..total];
    const marker_pos = std.mem.indexOf(u8, stderr_text, "B18_FIRST_FIRE_OK") orelse return error.TestUnexpectedResult;
    const panic_pos = std.mem.indexOf(u8, stderr_text, "completion trampoline") orelse return error.TestUnexpectedResult;
    try std.testing.expect(marker_pos < panic_pos);
}

test "B18: completion trampoline refuses forged/unmapped ctx_raw via host ID table (never derefs plugin pointer) in ReleaseFast" {
    const posix = struct {
        extern "c" fn fork() std.c.pid_t;
        extern "c" fn pipe(fds: *[2]std.c.fd_t) c_int;
        extern "c" fn dup2(oldfd: std.c.fd_t, newfd: std.c.fd_t) c_int;
        extern "c" fn _exit(status: c_int) noreturn;
    };

    var fds: [2]std.c.fd_t = .{ -1, -1 };
    try std.testing.expectEqual(@as(c_int, 0), posix.pipe(&fds));

    const pid = posix.fork();
    try std.testing.expect(pid >= 0);
    if (pid == 0) {
        _ = std.c.close(fds[0]);
        _ = posix.dup2(fds[1], 2);
        _ = std.c.close(fds[1]);

        FakeBackend.reset();
        const stream: qs.Stream = .{ .vt = &FakeBackend.vt_with_handler, .raw = @ptrFromInt(0x2000) };
        const hc = createQueueHc(stream) catch posix._exit(2);
        var cb = qs.CommandBuffer.beginWithHoldContext(stream, false, hc) catch posix._exit(3);
        const raw_cb = FakeBackend.g_last_cb.load(.acquire) orelse posix._exit(4);
        cb.commitAsync() catch posix._exit(5);

        const hfn = raw_cb.handler_fn orelse posix._exit(6);
        const marker = "B18_BEFORE_FORGED\n";
        _ = std.c.write(2, marker.ptr, marker.len);
        // Forged unmapped pointer: old code dereferenced it and SIGSEGV'd; new ID-table lookup
        // rejects it cleanly with a deterministic panic naming "completion trampoline".
        hfn(@ptrFromInt(0xdeadbeef0000), 0);
        posix._exit(0);
    }

    _ = std.c.close(fds[1]);
    var err_buf: [2048]u8 = undefined;
    var total: usize = 0;
    while (total < err_buf.len) {
        const n = std.c.read(fds[0], err_buf[total..].ptr, err_buf.len - total);
        if (n <= 0) break;
        total += @intCast(n);
    }
    _ = std.c.close(fds[0]);

    var status: c_int = 0;
    _ = std.c.waitpid(pid, &status, 0);
    const ustatus: u32 = @bitCast(status);
    const exited_zero = std.c.W.IFEXITED(ustatus) and std.c.W.EXITSTATUS(ustatus) == 0;
    try std.testing.expect(!exited_zero);
    const stderr_text = err_buf[0..total];
    try std.testing.expect(std.mem.indexOf(u8, stderr_text, "B18_BEFORE_FORGED") != null);
    try std.testing.expect(std.mem.indexOf(u8, stderr_text, "completion trampoline") != null);
}

test "B18: completion-ID table exhaustion at 2048 in-flight CBs returns OutOfMemory cleanly and recovers on completion" {
    const posix = struct {
        extern "c" fn fork() std.c.pid_t;
        extern "c" fn _exit(status: c_int) noreturn;
    };

    const pid = posix.fork();
    try std.testing.expect(pid >= 0);
    if (pid == 0) {
        const Run = struct {
            fn go() !void {
                FakeBackend.reset();
                const stream: qs.Stream = .{ .vt = &FakeBackend.vt_with_handler, .raw = @ptrFromInt(0x2000) };
                // Create enough HoldContexts (each supports up to MAX_INFLIGHT_CBS=10) to fill
                // all 2048 slots in the process-wide PayloadPool completion-ID table.
                const NUM_CTXS = 256;
                var hcs: [NUM_CTXS]*qs.HoldContext = undefined;
                for (0..NUM_CTXS) |i| {
                    hcs[i] = try createQueueHc(stream);
                }

                var first_cb: ?*FakeCb = null;
                var count: usize = 0;
                while (count < 2048) : (count += 1) {
                    const hc = hcs[count / 8];
                    var cb = try qs.CommandBuffer.beginWithHoldContext(stream, false, hc);
                    const raw_cb = FakeBackend.g_last_cb.load(.acquire) orelse return error.MissingRawCb;
                    if (first_cb == null) first_cb = raw_cb;
                    try cb.commitAsync();
                }

                // 2049th in-flight CB must fail cleanly with Error.OutOfMemory (never panic or overflow).
                var cb_over = try qs.CommandBuffer.beginWithHoldContext(stream, false, hcs[NUM_CTXS - 1]);
                if (cb_over.commitAsync()) |_| {
                    return error.ExpectedTableFullOom;
                } else |err| {
                    if (err != qs.Error.OutOfMemory) return error.WrongTableFullErr;
                }
                cb_over.release();

                // Completing one CB frees its slot so the next commitAsync succeeds.
                const fcb = first_cb.?;
                fcb.handler_fn.?(fcb.handler_ctx, 0);
                var cb_after = try qs.CommandBuffer.beginWithHoldContext(stream, false, hcs[NUM_CTXS - 1]);
                try cb_after.commitAsync();
            }
        };
        Run.go() catch |err| {
            std.debug.print("B18 table exhaustion child failed: {s}\n", .{@errorName(err)});
            posix._exit(2);
        };
        posix._exit(0);
    }

    var status: c_int = 0;
    _ = std.c.waitpid(pid, &status, 0);
    const ustatus: u32 = @bitCast(status);
    try std.testing.expect(std.c.W.IFEXITED(ustatus) and std.c.W.EXITSTATUS(ustatus) == 0);
}

test "#744: HoldList.appendOpen returns Error.Busy at MAX_OPEN / MAX_FOREIGN instead of panicking" {
    const HoldList = qs.lifecycle.hold.HoldList;
    const alloc = std.testing.allocator;

    const NoopDrop = struct {
        fn drop(_: *Hold) void {}
    };

    var led = qs.MemoryLedger.init(std.math.maxInt(u64));
    defer led.deinit();
    var dummy_q: u8 = 0;
    const hc = try qs.HoldContext.createForQueue(@ptrCast(&dummy_q), null, null, null, &led);
    defer hc.destroy();

    // 1. Foreign HoldList cap: 511 distinct uncommitted CBs succeed, 512th returns Error.Busy
    //    leaving both the Hold counters and the 512th HoldList unchanged; releasing one allows reuse.
    {
        var h = Hold.init(NoopDrop.drop, hc);
        defer h.release();

        const lists = try alloc.alloc(HoldList, Hold.MAX_OPEN);
        defer {
            for (lists) |*l| l.releaseAllOpen();
            alloc.free(lists);
        }
        for (lists) |*l| {
            l.* = .{};
            try l.appendOpen(&h);
        }
        try std.testing.expectEqual(Hold.MAX_OPEN, h.openCount());
        try std.testing.expectEqual(Hold.MAX_FOREIGN, h.foreignCount());
        try std.testing.expectEqual(@as(u32, Hold.MAX_OPEN + 1), h.refCount());

        // Deduplicated re-bind into an already-holding list still succeeds at cap.
        try lists[0].appendOpen(&h);
        try std.testing.expectEqual(Hold.MAX_OPEN, h.openCount());

        // 512th distinct uncommitted CB must return Error.Busy without modifying h or extra_list.
        var extra_list: HoldList = .{};
        defer extra_list.releaseAllOpen();
        try std.testing.expectError(qs.Error.Busy, extra_list.appendOpen(&h));
        try std.testing.expectEqual(@as(usize, 0), extra_list.count());
        try std.testing.expect(!extra_list.contains(&h));
        try std.testing.expectEqual(Hold.MAX_OPEN, h.openCount());
        try std.testing.expectEqual(Hold.MAX_FOREIGN, h.foreignCount());
        try std.testing.expectEqual(@as(u32, Hold.MAX_OPEN + 1), h.refCount());

        // Overflow-storage HoldList branch must also fail atomically without mutating overflow.
        var dummy_holds: [HoldList.INLINE_CAP + 1]Hold = undefined;
        for (&dummy_holds) |*dh| dh.* = Hold.init(NoopDrop.drop, hc);
        defer for (&dummy_holds) |*dh| dh.release();
        var overflow_list: HoldList = .{};
        defer overflow_list.releaseAllOpen();
        for (&dummy_holds) |*dh| try overflow_list.appendOpen(dh);
        try std.testing.expectEqual(@as(usize, 1), overflow_list.overflow.items.len);
        const before_overflow = overflow_list.count();
        const before_overflow_items = overflow_list.overflow.items.len;
        try std.testing.expectError(qs.Error.Busy, overflow_list.appendOpen(&h));
        try std.testing.expectEqual(before_overflow_items, overflow_list.overflow.items.len);
        try std.testing.expectEqual(before_overflow, overflow_list.count());
        try std.testing.expect(!overflow_list.contains(&h));

        // Releasing one open hold drops open_holds to 510, allowing extra_list to bind cleanly.
        lists[0].releaseAllOpen();
        try std.testing.expectEqual(@as(u32, Hold.MAX_OPEN - 1), h.openCount());
        try extra_list.appendOpen(&h);
        try std.testing.expectEqual(Hold.MAX_OPEN, h.openCount());
        try std.testing.expect(extra_list.contains(&h));
    }

    // 2. Timeline HoldList cap: 511 distinct timeline CBs succeed (foreign == 0), 512th returns Error.Busy.
    {
        var h = Hold.init(NoopDrop.drop, hc);
        defer h.release();

        const lists = try alloc.alloc(HoldList, Hold.MAX_OPEN);
        defer {
            for (lists) |*l| l.releaseAllOpen();
            alloc.free(lists);
        }
        for (lists) |*l| {
            l.* = .{ .is_timeline = true };
            try l.appendOpen(&h);
        }
        try std.testing.expectEqual(Hold.MAX_OPEN, h.openCount());
        try std.testing.expectEqual(@as(u32, 0), h.foreignCount());

        var extra_tl: HoldList = .{ .is_timeline = true };
        defer extra_tl.releaseAllOpen();
        try std.testing.expectError(qs.Error.Busy, extra_tl.appendOpen(&h));
        try std.testing.expectEqual(@as(usize, 0), extra_tl.count());
        try std.testing.expectEqual(Hold.MAX_OPEN, h.openCount());
    }

    // 3. Independent MAX_FOREIGN cap: 100 in-flight committed foreign CBs + 411 open foreign CBs
    //    saturates foreign_holds (511) while open_holds is only 411; 412th open foreign CB returns
    //    Error.Busy, while a timeline CB (which does not increment foreign_holds) still succeeds.
    {
        var h = Hold.init(NoopDrop.drop, hc);
        defer h.release();

        const committed_n: usize = 100;
        const committed = try alloc.alloc(HoldList, committed_n);
        defer {
            for (committed) |*l| l.releaseAllGpu(hc);
            alloc.free(committed);
        }
        for (committed) |*l| {
            l.* = .{};
            try l.appendOpen(&h);
            l.promoteAllOpenToGpu();
        }
        try std.testing.expectEqual(@as(u32, 0), h.openCount());
        try std.testing.expectEqual(@as(u32, committed_n), h.gpuCount());
        try std.testing.expectEqual(@as(u32, committed_n), h.foreignCount());

        const rem_foreign: usize = Hold.MAX_FOREIGN - committed_n;
        const open_foreign = try alloc.alloc(HoldList, rem_foreign);
        defer {
            for (open_foreign) |*l| l.releaseAllOpen();
            alloc.free(open_foreign);
        }
        for (open_foreign) |*l| {
            l.* = .{};
            try l.appendOpen(&h);
        }
        try std.testing.expectEqual(@as(u32, rem_foreign), h.openCount());
        try std.testing.expectEqual(Hold.MAX_FOREIGN, h.foreignCount());

        var extra_foreign: HoldList = .{};
        defer extra_foreign.releaseAllOpen();
        try std.testing.expectError(qs.Error.Busy, extra_foreign.appendOpen(&h));
        try std.testing.expectEqual(@as(usize, 0), extra_foreign.count());

        var tl_ok: HoldList = .{ .is_timeline = true };
        defer tl_ok.releaseAllOpen();
        try tl_ok.appendOpen(&h);
        try std.testing.expectEqual(@as(u32, rem_foreign + 1), h.openCount());
        try std.testing.expectEqual(Hold.MAX_FOREIGN, h.foreignCount());
    }
}

// ── Test 48 (#635): per-Context recovery for AlignedWeightArena, Arena, and DoubleBufferedScheduler ──

test "residency #635: NOT_TERMINAL on Context A AlignedWeightArena, Arena, and DoubleBufferedScheduler leaves fallback and Context B healthy" {
    FakeBackend.reset();
    const fallback = qs.lifecycle.hold.fallbackContext();
    try std.testing.expect(!fallback.isFaulted());

    const dev: qs.Device = .{
        .vt = &FakeBackend.vt_with_handler,
        .raw = @ptrFromInt(0x1000),
        .info = .{ .backend = .metal, .has_unified_memory = true },
        .env = try qs.config.snapshot(),
        .facts = try sharedFakeFacts(),
    };
    const stream: qs.Stream = .{ .vt = &FakeBackend.vt_with_handler, .raw = @ptrFromInt(0x2000) };

    // 1. Context A allocates via Context-scoped constructors, binds all into a CB, and suffers NOT_TERMINAL.
    const hc_a = try createFakeHc();
    var ctx_a: qs.Context = .{
        .allocator = std.testing.allocator,
        .dev = dev,
        .queue = stream,
        .pipelines = qs.PipelineCache.init(std.testing.allocator),
        .wraps = qs.WrapCache.initWithVTableAndHoldContext(std.testing.allocator, &FakeBackend.vt_with_handler, hc_a),
        .hold_ctx = hc_a,
    };

    var aligned_a = quickweights.AlignedWeightArena.initWithContext(std.testing.allocator, &ctx_a);
    var src_bytes: [64]u8 = @splat(0x3C);
    const t_aligned_a = try aligned_a.copyAligned(&src_bytes, &.{16}, .float32);

    var arena_a = try ctx_a.createArena(16384);
    const t_arena_a = try arena_a.allocTensor(&.{16}, .float32);

    var sched_a = try qs.ext.DoubleBufferedScheduler(quickllm.llm.Step).initWithContext(&ctx_a, 16384);
    const t_sched_a0 = try sched_a.arenas[0].allocTensor(&.{16}, .float32);
    const t_sched_a1 = try sched_a.arenas[1].allocTensor(&.{16}, .float32);

    try std.testing.expectEqual(hc_a, t_aligned_a.owner.?.ctx);
    try std.testing.expectEqual(hc_a, arena_a.ownerHold().?.ctx);
    try std.testing.expectEqual(hc_a, sched_a.arenas[0].ownerHold().?.ctx);
    try std.testing.expectEqual(hc_a, sched_a.arenas[1].ownerHold().?.ctx);

    var cb_a = try ctx_a.beginCommandBuffer(false);
    const raw_cb_a = FakeBackend.g_last_cb.load(.acquire).?;
    defer std.heap.c_allocator.destroy(raw_cb_a);
    {
        var enc_a = try cb_a.beginCompute();
        try enc_a.setTensor(t_aligned_a, 0);
        try enc_a.setTensor(t_arena_a, 1);
        try enc_a.setTensor(t_sched_a0, 2);
        try enc_a.setTensor(t_sched_a1, 3);
        enc_a.end();
    }
    try cb_a.commitAsync();
    FakeBackend.fireCb(raw_cb_a, hal.CMD_STATUS_NOT_TERMINAL);

    // Context A is faulted, while the process-wide fallback context stays completely clean.
    try std.testing.expect(hc_a.isFaulted());
    try std.testing.expect(!fallback.isFaulted());
    try std.testing.expectError(Error.CommandBufferExecutionFailed, t_aligned_a.owner.?.waitForReuse());
    try std.testing.expectError(Error.CommandBufferExecutionFailed, arena_a.reset());
    try std.testing.expectError(Error.CommandBufferExecutionFailed, sched_a.arenas[0].reset());
    try std.testing.expectError(Error.CommandBufferExecutionFailed, sched_a.arenas[1].reset());

    cb_a.release();
    sched_a.deinit();
    arena_a.deinit();
    aligned_a.deinit();
    ctx_a.deinit();

    // 2. Recreated Context B is healthy across all three owners.
    const hc_b = try createFakeHc();
    var ctx_b: qs.Context = .{
        .allocator = std.testing.allocator,
        .dev = dev,
        .queue = stream,
        .pipelines = qs.PipelineCache.init(std.testing.allocator),
        .wraps = qs.WrapCache.initWithVTableAndHoldContext(std.testing.allocator, &FakeBackend.vt_with_handler, hc_b),
        .hold_ctx = hc_b,
    };
    defer ctx_b.deinit();

    var aligned_b = quickweights.AlignedWeightArena.initWithContext(std.testing.allocator, &ctx_b);
    defer aligned_b.deinit();
    const t_aligned_b = try aligned_b.copyAligned(&src_bytes, &.{16}, .float32);

    var arena_b = try ctx_b.createArena(16384);
    defer arena_b.deinit();
    const t_arena_b = try arena_b.allocTensor(&.{16}, .float32);

    var sched_b = try qs.ext.DoubleBufferedScheduler(quickllm.llm.Step).initWithContext(&ctx_b, 16384);
    defer sched_b.deinit();
    const t_sched_b0 = try sched_b.arenas[0].allocTensor(&.{16}, .float32);
    const t_sched_b1 = try sched_b.arenas[1].allocTensor(&.{16}, .float32);

    try std.testing.expect(!hc_b.isFaulted());
    try std.testing.expect(!fallback.isFaulted());

    var cb_b = try ctx_b.beginCommandBuffer(false);
    const raw_cb_b = FakeBackend.g_last_cb.load(.acquire).?;
    defer std.heap.c_allocator.destroy(raw_cb_b);
    {
        var enc_b = try cb_b.beginCompute();
        try enc_b.setTensor(t_aligned_b, 0);
        try enc_b.setTensor(t_arena_b, 1);
        try enc_b.setTensor(t_sched_b0, 2);
        try enc_b.setTensor(t_sched_b1, 3);
        enc_b.end();
    }
    try cb_b.commitAsync();
    FakeBackend.fireCb(raw_cb_b, 0);
    cb_b.release();

    try std.testing.expect(!hc_b.isFaulted());
    try std.testing.expect(!fallback.isFaulted());
    try t_aligned_b.owner.?.waitForReuse();
    try arena_b.reset();
    try sched_b.arenas[0].reset();
    try sched_b.arenas[1].reset();
    try sched_b.drainAll();
}

test "#1130: setBufferHeld and setTensorAccess keep bound_inline_mask and custom-write guard intact when hold fails" {
    const alloc = std.testing.allocator;
    const HoldList = qs.lifecycle.hold.HoldList;
    const hc = try createFakeHc();
    defer hc.unref();

    const Counter = struct {
        var set_buf_calls: usize = 0;
        fn encSetBuffer(_: *anyopaque, _: *anyopaque, _: usize, _: u32) void {
            set_buf_calls += 1;
        }
    };
    Counter.set_buf_calls = 0;

    var vt = FakeBackend.vt_with_handler;
    vt.encSetBuffer = Counter.encSetBuffer;

    var stream_raw: u8 = 0;
    var buf_raw: u8 = 0;
    var pso_raw_0: u8 = 0;
    var pso_raw_1: u8 = 0;
    const stream: qs.Stream = .{ .vt = &vt, .raw = @ptrCast(&stream_raw) };

    const NoopDrop = struct {
        fn drop(_: *Hold) void {}
    };
    var h = Hold.init(NoopDrop.drop, hc);
    defer h.release();

    // Saturate h at Hold.MAX_OPEN (511) so the next live Encoder bind fails with Error.Busy.
    const lists = try alloc.alloc(HoldList, Hold.MAX_OPEN);
    defer {
        for (lists) |*l| l.releaseAllOpen();
        alloc.free(lists);
    }
    for (lists) |*l| {
        l.* = .{};
        try l.appendOpen(&h);
    }

    var cb = try qs.CommandBuffer.begin(stream, false);
    defer cb.release();
    var enc = try cb.beginCompute();
    defer enc.end();

    // Bind inline bytes on slots 0 and 1.
    const inline_val: u32 = 42;
    try enc.setBytes(&inline_val, @sizeOf(u32), 0);
    try enc.setBytes(&inline_val, @sizeOf(u32), 1);
    try std.testing.expectEqual(@as(u32, 0b11), enc.bound_inline_mask);

    const custom_kid = qs.op_contract.kernelId(qs.op_contract.CUSTOM_KERNEL_FAMILY_NAME);
    const tt = qs.op_contract.mintTestTicket();

    // 1. setBufferHeld failing with Error.Busy must NOT clear slot 0's inline bit.
    try std.testing.expectError(qs.Error.Busy, enc.setBufferHeld(@ptrCast(&buf_raw), &h, 0, 0));
    try std.testing.expectEqual(@as(u32, 0b11), enc.bound_inline_mask);
    try std.testing.expectEqual(@as(usize, 0), Counter.set_buf_calls);

    // The #875 custom-kernel write guard must still refuse a write to slot 0.
    const pso_write_0: qs.Pipeline = .{
        .vt = &vt,
        .raw = @ptrCast(&pso_raw_0),
        .max_tg_threads = 256,
        .simd_width = 32,
        .static_tg_memory_bytes = null,
        .math_mode = .precise,
        .kernel_id = custom_kid,
        .written_slots = 0b01,
    };
    try enc.bindPipeline(tt, pso_write_0);
    try std.testing.expectError(qs.Error.UnsupportedOperation, enc.launchThreadgroups(tt, .{ 1, 1, 1 }, .{ 1, 1, 1 }));

    // 2. setTensor (setTensorAccess .mtl_buf path) failing with Error.Busy must NOT clear slot 1's inline bit.
    var tensor_h = try qs.Tensor.initContiguous(@ptrCast(&buf_raw), 0, null, &.{4}, .float32);
    tensor_h.owner = &h;
    try std.testing.expectError(qs.Error.Busy, enc.setTensor(tensor_h, 1));
    try std.testing.expectEqual(@as(u32, 0b11), enc.bound_inline_mask);
    try std.testing.expectEqual(@as(usize, 0), Counter.set_buf_calls);

    // The #875 custom-kernel write guard must still refuse a write to slot 1.
    const pso_write_1: qs.Pipeline = .{
        .vt = &vt,
        .raw = @ptrCast(&pso_raw_1),
        .max_tg_threads = 256,
        .simd_width = 32,
        .static_tg_memory_bytes = null,
        .math_mode = .precise,
        .kernel_id = custom_kid,
        .written_slots = 0b10,
    };
    try enc.bindPipeline(tt, pso_write_1);
    try std.testing.expectError(qs.Error.UnsupportedOperation, enc.launchThreadgroups(tt, .{ 1, 1, 1 }, .{ 1, 1, 1 }));

    // 3. After freeing one open hold, both binds succeed and clear their inline bits.
    //    Under normal mode, dispatch succeeds; under `-Dverify-readonly-inputs=true`, live-encoder
    //    custom-kernel dispatch is still refused by `checkCustomKernelDispatchAllowed`.
    lists[0].releaseAllOpen();
    try enc.setBufferHeld(@ptrCast(&buf_raw), &h, 0, 0);
    try std.testing.expectEqual(@as(u32, 0b10), enc.bound_inline_mask);
    try enc.setTensor(tensor_h, 1);
    try std.testing.expectEqual(@as(u32, 0b00), enc.bound_inline_mask);
    try std.testing.expectEqual(@as(usize, 2), Counter.set_buf_calls);
    if (comptime qs.verify_readonly.VERIFY_READONLY_INPUTS) {
        try std.testing.expectError(qs.Error.UnsupportedOperation, enc.launchThreadgroups(tt, .{ 1, 1, 1 }, .{ 1, 1, 1 }));
    } else {
        try enc.launchThreadgroups(tt, .{ 1, 1, 1 }, .{ 1, 1, 1 });
    }
}

test "encoder: commitAsync post-promotion failure retires CmdState so phase is not committed and Step.finish never waits" {
    const hc = try createFakeHc();
    defer hc.destroy();

    const stream: qs.Stream = .{ .vt = &FakeBackend.vt_with_handler, .raw = @ptrFromInt(0x2000) };

    const FailSite = enum { register_id, add_handler, commit_async };
    inline for (.{ FailSite.register_id, FailSite.add_handler, FailSite.commit_async }) |site| {
        FakeBackend.reset();
        qs.encoder.setTestFailRegisterIdForTest(site == .register_id);
        defer qs.encoder.setTestFailRegisterIdForTest(false);
        if (site == .add_handler) {
            FakeBackend.g_fail_hook.store(true, .release);
        } else if (site == .commit_async) {
            FakeBackend.g_fail_commit.store(true, .release);
        }
        const slots_before = qs.encoder.cmdStatesLiveCountForTest();
        var cb = try qs.CommandBuffer.beginWithHoldContext(stream, false, hc);
        const raw_cb = FakeBackend.g_last_cb.load(.acquire).?;
        defer std.heap.c_allocator.destroy(raw_cb);
        defer cb.release();

        const want_err: Error = switch (site) {
            .register_id => Error.OutOfMemory,
            .add_handler => Error.UnsupportedOperation,
            .commit_async => Error.CommandBufferCommitFailed,
        };
        try std.testing.expectError(want_err, cb.commitAsync());
        // Post-promotion failure must retire CmdState immediately: never stays .committed,
        // wait() fails without calling backend cmdWait, and slot count returns to baseline.
        try std.testing.expectEqual(@as(?qs.encoder.Phase, null), cb.phase());
        try std.testing.expectEqual(slots_before, qs.encoder.cmdStatesLiveCountForTest());
        try std.testing.expectError(Error.UnsupportedOperation, cb.wait());
        try std.testing.expectEqual(@as(u32, 0), FakeBackend.g_cmd_waits.load(.acquire));
        try std.testing.expectEqual(@as(u32, 0), hc.inflightHandlers());
    }

    // Step.submit() failing in cmdCommitAsync must NOT cause Step.finish() to call cmd.wait().
    {
        FakeBackend.reset();
        FakeBackend.g_fail_commit.store(true, .release);
        var dev_vt = FakeBackend.vt_with_handler;
        const DevMock = struct {
            var fake_buf_mem: [16384]u8 align(16) = @splat(0);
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
            fn bufAlloc(_: *anyopaque, len: usize, domain: hal.MemoryDomain) Error!hal.RawBuffer {
                if (len > fake_buf_mem.len) return Error.OutOfMemory;
                return .{ .raw = @ptrCast(&fake_buf_mem[0]), .host_ptr = &fake_buf_mem, .len = len, .domain = domain };
            }
            fn bufRelease(_: *anyopaque) void {}
        };
        dev_vt.deviceInitDefault = DevMock.devInit;
        dev_vt.deviceRelease = DevMock.devRelease;
        dev_vt.streamCreate = DevMock.streamCreate;
        dev_vt.streamRelease = DevMock.streamRelease;
        dev_vt.bufferAlloc = DevMock.bufAlloc;
        dev_vt.bufferRelease = DevMock.bufRelease;

        var prof: qs.quickdevice.DeviceProfile = .{};
        defer prof.deinit(std.testing.allocator);
        try prof.setField(std.testing.allocator, .os, .macos, .host);
        try prof.setField(std.testing.allocator, .unified_memory, true, .host);
        try prof.setField(std.testing.allocator, .page_size, 16384, .host);
        try prof.setField(std.testing.allocator, .max_buffer_bytes, 64 * 1024 * 1024, .host);
        try prof.setField(std.testing.allocator, .total_memory_bytes, 64 * 1024 * 1024, .host);
        try prof.setField(std.testing.allocator, .recommended_working_set_bytes, 64 * 1024 * 1024, .host);
        const facts = try qs.device_facts.initForTest(&prof);
        defer qs.device_facts.deinitForTest(facts);
        var ctx = try qs.Context.initForTest(std.testing.allocator, &dev_vt, facts);
        defer ctx.deinit();
        var arena = try ctx.createArena(16384);
        defer arena.deinit();

        var step = try quickllm.llm.Step.begin(&ctx, &arena);
        const raw_cb = FakeBackend.g_last_cb.load(.acquire).?;
        defer std.heap.c_allocator.destroy(raw_cb);

        try std.testing.expectError(Error.CommandBufferCommitFailed, step.submit());
        try std.testing.expectEqual(@as(?qs.encoder.Phase, null), step.phase());
        try step.finish();
        try std.testing.expectEqual(@as(u32, 0), FakeBackend.g_cmd_waits.load(.acquire));
    }
}

// ============================================================================
// `#225` Phase 2 Part 3: `Context.queueId()` + `Step` KV lease ownership tests
// ============================================================================

const StepKvTestEnv = struct {
    facts: *qs.DeviceFacts,
    ctx: qs.Context,
    vt: hal.VTable,

    fn initInPlace(self: *StepKvTestEnv, allocator: std.mem.Allocator) !void {
        const facts = try sharedFakeFacts();
        self.* = .{
            .facts = facts,
            .ctx = undefined,
            .vt = FakeBackend.vt_with_handler,
        };
        self.ctx = try qs.Context.initForTest(allocator, &self.vt, self.facts);
    }

    fn deinit(self: *StepKvTestEnv, _: std.mem.Allocator) void {
        self.ctx.deinit();
    }
};

test "#225 Part 3: Context.queueId() is strictly distinct and non-zero sequentially and across threads" {
    const alloc = std.testing.allocator;
    FakeBackend.reset();

    // Sequential same-address Contexts must receive strictly distinct non-zero IDs.
    var env: StepKvTestEnv = undefined;
    try env.initInPlace(alloc);
    const id1 = env.ctx.queueId();
    env.deinit(alloc);

    try env.initInPlace(alloc);
    const id2 = env.ctx.queueId();
    env.deinit(alloc);

    try std.testing.expect(id1 != 0);
    try std.testing.expect(id2 != 0);
    try std.testing.expect(id2 > id1);

    // Concurrent creation across 8 threads must produce pairwise distinct non-zero IDs.
    const N_THREADS = 8;
    const PER_THREAD = 16;
    var ids: [N_THREADS][PER_THREAD]u64 = @splat(@splat(0));
    const Worker = struct {
        fn run(slot: *[PER_THREAD]u64) void {
            const a = std.heap.c_allocator;
            for (slot) |*dst| {
                var e: StepKvTestEnv = undefined;
                e.initInPlace(a) catch unreachable;
                dst.* = e.ctx.queueId();
                e.deinit(a);
            }
        }
    };
    var threads: [N_THREADS]std.Thread = undefined;
    for (0..N_THREADS) |t| {
        threads[t] = try std.Thread.spawn(.{}, Worker.run, .{&ids[t]});
    }
    for (&threads) |*th| th.join();

    var flat: [N_THREADS * PER_THREAD]u64 = undefined;
    var k: usize = 0;
    for (ids) |row| {
        for (row) |v| {
            try std.testing.expect(v != 0);
            flat[k] = v;
            k += 1;
        }
    }
    std.mem.sort(u64, &flat, {}, std.sort.asc(u64));
    for (1..flat.len) |i| {
        try std.testing.expect(flat[i] > flat[i - 1]);
    }
}

test "#225 Part 3: Step KV lease normal submit+wait, finish-without-wait, duplicate bind, and queue mismatch" {
    const alloc = std.testing.allocator;
    FakeBackend.reset();

    var env1: StepKvTestEnv = undefined;
    try env1.initInPlace(alloc);
    defer env1.deinit(alloc);
    var arena1 = try env1.ctx.createArena(16384);
    defer arena1.deinit();

    var env2: StepKvTestEnv = undefined;
    try env2.initInPlace(alloc);
    defer env2.deinit(alloc);
    var arena2 = try env2.ctx.createArena(16384);
    defer arena2.deinit();

    var ledger = try qs.kv.Ledger.init(alloc, .{
        .max_slots = 4,
        .num_pages = 8,
        .page_size = 4,
        .bytes_per_page = 1024,
        .state_kinds = .attention_only,
        .enforce_owner_thread = true,
    });
    defer ledger.deinit();

    var pool = try quickllm.kv_pool.KvPool.init(alloc, &env1.ctx, &ledger, .{
        .num_layers = 2,
        .num_kv_heads = 2,
        .head_dim = 16,
    });
    defer pool.deinit();

    // A second KvPool on a different Context/queue MUST fail closed at init with WrongQueue.
    try std.testing.expectError(qs.kv.Error.WrongQueue, quickllm.kv_pool.KvPool.init(alloc, &env2.ctx, &ledger, .{
        .num_layers = 2,
        .num_kv_heads = 2,
        .head_dim = 16,
    }));

    const seq = try pool.open();
    const toks_a = [_]i32{ 10, 11, 12 };
    const toks_b = [_]i32{ 13, 14 };

    // Row 1: normal bindKv -> submit -> wait completes .ok, advances len, clears kv_lease.
    {
        var step = try quickllm.llm.Step.begin(&env1.ctx, &arena1);
        const raw_cb = FakeBackend.g_last_cb.load(.acquire).?;
        defer std.heap.c_allocator.destroy(raw_cb);
        defer step.deinit();

        const lease = try step.bindKv(&pool, &.{.{ .seq = seq, .append = 3, .tokens = &toks_a }}, .{});
        try std.testing.expect(step.hasKvLease());
        try std.testing.expect(step.kvLeaseView() != null);
        try std.testing.expectEqual(@as(i32, 3), lease.view.seq_lens[0]);
        try std.testing.expectEqual(@as(u32, 1), ledger.stats().active_leases);
        try std.testing.expectEqual(@as(u32, 1), ledger.stats().pinned_pages);

        // Duplicate bind on same Step refuses with ActiveLease.
        try std.testing.expectError(qs.kv.Error.ActiveLease, step.bindKv(&pool, &.{.{ .seq = seq, .append = 1 }}, .{}));

        // Second Context with a distinct queueId refuses with WrongQueue.
        {
            var other_step = try quickllm.llm.Step.begin(&env2.ctx, &arena2);
            const raw_cb2 = FakeBackend.g_last_cb.load(.acquire).?;
            defer std.heap.c_allocator.destroy(raw_cb2);
            defer other_step.deinit();
            try std.testing.expectError(qs.kv.Error.WrongQueue, other_step.bindKv(&pool, &.{.{ .seq = seq, .append = 1 }}, .{}));
        }

        try step.submit();
        FakeBackend.fireCb(raw_cb, 0);
        _ = try step.wait();

        try std.testing.expect(!step.hasKvLease());
        try std.testing.expectEqual(@as(?qs.kv.LeaseView, null), step.kvLeaseView());
        try std.testing.expectEqual(@as(u32, 0), ledger.stats().active_leases);
        try std.testing.expectEqual(@as(u32, 0), ledger.stats().pinned_pages);
        try std.testing.expectEqual(@as(u32, 3), try ledger.seqLen(seq));

        // Subsequent finish() is a clean no-op.
        try step.finish();
        try std.testing.expectEqual(@as(u32, 3), try ledger.seqLen(seq));
    }

    // Row 2 (Ok via finish without wait): submit -> finish waits and completes .ok.
    {
        var step = try quickllm.llm.Step.begin(&env1.ctx, &arena1);
        const raw_cb = FakeBackend.g_last_cb.load(.acquire).?;
        defer std.heap.c_allocator.destroy(raw_cb);

        _ = try step.bindKv(&pool, &.{.{ .seq = seq, .append = 2, .tokens = &toks_b }}, .{});
        try step.submit();
        FakeBackend.fireCb(raw_cb, 0);
        try step.finish();

        try std.testing.expect(!step.hasKvLease());
        try std.testing.expectEqual(@as(u32, 0), ledger.stats().active_leases);
        try std.testing.expectEqual(@as(u32, 0), ledger.stats().pinned_pages);
        try std.testing.expectEqual(@as(u32, 5), try ledger.seqLen(seq));
    }

    _ = try pool.end(seq, 0, null);
    try pool.close();
    try ledger.close();
}

test "#225 Part 3: Step KV lease cancel on unsubmitted finish, failed submit (B1), abortRecording, and stray wait" {
    const alloc = std.testing.allocator;
    FakeBackend.reset();

    var env: StepKvTestEnv = undefined;
    try env.initInPlace(alloc);
    defer env.deinit(alloc);
    var arena = try env.ctx.createArena(16384);
    defer arena.deinit();

    var ledger = try qs.kv.Ledger.init(alloc, .{
        .max_slots = 4,
        .num_pages = 8,
        .page_size = 4,
        .bytes_per_page = 1024,
        .state_kinds = .attention_only,
        .enforce_owner_thread = true,
    });
    defer ledger.deinit();

    var pool = try quickllm.kv_pool.KvPool.init(alloc, &env.ctx, &ledger, .{
        .num_layers = 2,
        .num_kv_heads = 2,
        .head_dim = 16,
    });
    defer pool.deinit();

    // Seed a shared partial prefix page via radix donation + attachPrefix + rewind so COW is exercised on cancel.
    const seq_a = try pool.open();
    const pfx = [_]i32{ 1, 2, 3, 4 };
    const t4 = [_]i32{ 21, 22, 23, 24 };
    const t3 = [_]i32{ 31, 32, 33 };
    const t2 = [_]i32{ 41, 42 };
    const t1 = [_]i32{51};
    {
        var s0 = try quickllm.llm.Step.begin(&env.ctx, &arena);
        const raw_cb0 = FakeBackend.g_last_cb.load(.acquire).?;
        defer std.heap.c_allocator.destroy(raw_cb0);
        defer s0.deinit();
        _ = try s0.bindKv(&pool, &.{.{ .seq = seq_a, .append = 4, .tokens = &pfx }}, .{});
        try s0.submit();
        FakeBackend.fireCb(raw_cb0, 0);
        _ = try s0.wait();
    }
    var donated: [1]u32 = undefined;
    const end_a = try pool.end(seq_a, 4, &donated);
    try std.testing.expectEqual(@as(u32, 1), end_a.donated_pages);
    const pfx_pid = donated[0];

    const seq_b = try pool.open();
    try std.testing.expectEqual(@as(u32, 4), try pool.attachPrefix(seq_b, &.{pfx_pid}, &pfx));
    _ = try pool.rewind(seq_b, 2);
    const free_before = ledger.stats().free_pages;

    // Row 3a: Unsubmitted finish rolls back COW + tail pages and keeps seq_b live at len=2.
    {
        var step = try quickllm.llm.Step.begin(&env.ctx, &arena);
        const raw_cb = FakeBackend.g_last_cb.load(.acquire).?;
        defer std.heap.c_allocator.destroy(raw_cb);

        const lease = try step.bindKv(&pool, &.{.{ .seq = seq_b, .append = 4, .tokens = &t4 }}, .{});
        try std.testing.expectEqual(@as(usize, 1), lease.view.cow_copies.len);
        try std.testing.expect(ledger.stats().free_pages < free_before);

        try step.finish();
        try std.testing.expect(!step.hasKvLease());
        try std.testing.expectEqual(@as(u32, 0), ledger.stats().active_leases);
        try std.testing.expectEqual(free_before, ledger.stats().free_pages);
        try std.testing.expectEqual(qs.kv.SeqState.live, try ledger.seqState(seq_b));
        try std.testing.expectEqual(@as(u32, 2), try ledger.seqLen(seq_b));
    }

    // Row 4: Failed submit (cmd_commit_async failure; B1 guarantees phase != .committed) -> finish cancels cleanly.
    {
        FakeBackend.g_fail_commit.store(true, .release);
        defer FakeBackend.g_fail_commit.store(false, .release);

        var step = try quickllm.llm.Step.begin(&env.ctx, &arena);
        const raw_cb = FakeBackend.g_last_cb.load(.acquire).?;
        defer std.heap.c_allocator.destroy(raw_cb);

        _ = try step.bindKv(&pool, &.{.{ .seq = seq_b, .append = 4, .tokens = &t4 }}, .{});
        try std.testing.expectError(Error.CommandBufferCommitFailed, step.submit());
        try std.testing.expectEqual(@as(?qs.encoder.Phase, null), step.phase());

        try step.finish();
        try std.testing.expect(!step.hasKvLease());
        try std.testing.expectEqual(free_before, ledger.stats().free_pages);
        try std.testing.expectEqual(qs.kv.SeqState.live, try ledger.seqState(seq_b));
        try std.testing.expectEqual(@as(u32, 2), try ledger.seqLen(seq_b));
    }

    // Row 3b: abortRecording mid-step cancels lease immediately BEFORE deinit so a new Step can bind right away.
    {
        var step1 = try quickllm.llm.Step.begin(&env.ctx, &arena);
        const raw_cb1 = FakeBackend.g_last_cb.load(.acquire).?;
        defer std.heap.c_allocator.destroy(raw_cb1);
        defer step1.deinit();

        _ = try step1.bindKv(&pool, &.{.{ .seq = seq_b, .append = 3, .tokens = &t3 }}, .{});
        try std.testing.expect(step1.hasKvLease());

        // Trigger an op failure inside Step AFTER validation so `errdefer self.abortRecording()` runs:
        // temporarily fail `kernelCompile` during `step1.rmsNorm`.
        const FailCompile = struct {
            fn compile(_: *anyopaque, _: hal.KernelLanguage, _: []const u8, _: [:0]const u8, _: qs.MathMode) Error!hal.CompiledKernel {
                return Error.PipelineCompileFailed;
            }
        };
        const saved_compile = env.vt.kernelCompile;
        env.vt.kernelCompile = FailCompile.compile;
        defer env.vt.kernelCompile = saved_compile;

        const x = try arena.allocTensor(&.{ 1, 4 }, .bfloat16);
        const w = try arena.allocTensor(&.{4}, .bfloat16);
        try std.testing.expectError(Error.PipelineCompileFailed, step1.rmsNorm(x, w, 1e-5));

        // Lease MUST already be cancelled before step1.deinit() runs!
        try std.testing.expect(!step1.hasKvLease());
        try std.testing.expectEqual(@as(u32, 0), ledger.stats().active_leases);
        try std.testing.expectEqual(free_before, ledger.stats().free_pages);
        try std.testing.expectEqual(qs.kv.SeqState.live, try ledger.seqState(seq_b));

        // A second Step binding seq_b BEFORE step1.deinit() runs sees clean len=2 and commits cleanly.
        var step2 = try quickllm.llm.Step.begin(&env.ctx, &arena);
        const raw_cb2 = FakeBackend.g_last_cb.load(.acquire).?;
        defer std.heap.c_allocator.destroy(raw_cb2);
        defer step2.deinit();

        const lease2 = try step2.bindKv(&pool, &.{.{ .seq = seq_b, .append = 1, .tokens = &t1 }}, .{});
        try std.testing.expectEqual(@as(u32, 2), lease2.view.entries[0].start_pos);
        try step2.submit();
        FakeBackend.fireCb(raw_cb2, 0);
        _ = try step2.wait();
        try std.testing.expectEqual(@as(u32, 3), try ledger.seqLen(seq_b));
    }

    // Row 5: Stray pre-submit wait() while .encoding returns CommandBufferExecutionFailed and preserves kv_lease.
    {
        var step = try quickllm.llm.Step.begin(&env.ctx, &arena);
        const raw_cb = FakeBackend.g_last_cb.load(.acquire).?;
        defer std.heap.c_allocator.destroy(raw_cb);
        defer step.deinit();

        _ = try step.bindKv(&pool, &.{.{ .seq = seq_b, .append = 2, .tokens = &t2 }}, .{});
        try std.testing.expectError(Error.CommandBufferExecutionFailed, step.wait());
        try std.testing.expect(step.hasKvLease());
        try std.testing.expectEqual(@as(u32, 1), ledger.stats().active_leases);
        try std.testing.expect(ledger.stats().pinned_pages > 0);

        // Subsequent submit -> wait still succeeds and advances len from 3 to 5.
        try step.submit();
        FakeBackend.fireCb(raw_cb, 0);
        _ = try step.wait();
        try std.testing.expect(!step.hasKvLease());
        try std.testing.expectEqual(@as(u32, 5), try ledger.seqLen(seq_b));
    }

    _ = try pool.end(seq_b, 0, null);
    try ledger.releaseRadixPage(pfx_pid);
    try pool.close();
    try ledger.close();
}

test "#225 Part 3: Step KV lease terminal GPU error (!isFaulted) vs Case B delayed -2 fault (waitForInflightHandlers)" {
    const alloc = std.testing.allocator;

    // Row 6: Terminal GPU error (!isFaulted) -> complete(.failed), sequence fails, pages unpin, ledger stays healthy.
    {
        FakeBackend.reset();
        var env: StepKvTestEnv = undefined;
        try env.initInPlace(alloc);
        defer env.deinit(alloc);
        var arena = try env.ctx.createArena(16384);
        defer arena.deinit();

        var ledger = try qs.kv.Ledger.init(alloc, .{
            .max_slots = 4,
            .num_pages = 8,
            .page_size = 4,
            .bytes_per_page = 1024,
            .state_kinds = .attention_only,
            .enforce_owner_thread = true,
        });
        defer ledger.deinit();

        var pool = try quickllm.kv_pool.KvPool.init(alloc, &env.ctx, &ledger, .{
            .num_layers = 2,
            .num_kv_heads = 2,
            .head_dim = 16,
        });
        defer pool.deinit();

        const seq = try pool.open();
        var step = try quickllm.llm.Step.begin(&env.ctx, &arena);
        const raw_cb = FakeBackend.g_last_cb.load(.acquire).?;
        defer std.heap.c_allocator.destroy(raw_cb);
        defer step.deinit();

        const t3 = [_]i32{ 1, 2, 3 };
        _ = try step.bindKv(&pool, &.{.{ .seq = seq, .append = 3, .tokens = &t3 }}, .{});
        try step.submit();
        FakeBackend.g_fail_wait.store(true, .release);
        FakeBackend.fireCb(raw_cb, 1); // Terminal GPU error (status != -2), HoldContext is NOT faulted.

        try std.testing.expectError(Error.CommandBufferExecutionFailed, step.wait());
        try std.testing.expect(!step.hasKvLease());
        try std.testing.expect(!env.ctx.holdContext().isFaulted());
        try std.testing.expect(!ledger.isFaulted());
        try std.testing.expectEqual(@as(u32, 0), ledger.stats().active_leases);
        try std.testing.expectEqual(@as(u32, 0), ledger.stats().pinned_pages);
        try std.testing.expectEqual(qs.kv.SeqState.failed, try ledger.seqState(seq));

        _ = try pool.end(seq, 0, null);
        try std.testing.expectEqual(@as(u32, 8), ledger.stats().free_pages);
        try pool.close();
        try ledger.close();
    }

    // Row 7: Case B (-2 CMD_STATUS_NOT_TERMINAL) with delayed handler race:
    // cmd.wait() returns error BEFORE background thread fires handler(-2); Step.wait() MUST drain
    // via waitForInflightHandlers(), observe isFaulted()==true, and call ledger.abandonFaulted().
    {
        FakeBackend.reset();
        var env: StepKvTestEnv = undefined;
        try env.initInPlace(alloc);
        defer env.deinit(alloc);
        var arena1 = try env.ctx.createArena(16384);
        defer arena1.deinit();
        var arena2 = try env.ctx.createArena(16384);
        defer arena2.deinit();

        var ledger = try qs.kv.Ledger.init(alloc, .{
            .max_slots = 4,
            .num_pages = 8,
            .page_size = 4,
            .bytes_per_page = 1024,
            .state_kinds = .attention_only,
            .enforce_owner_thread = true,
        });
        defer ledger.deinit();

        var pool = try quickllm.kv_pool.KvPool.init(alloc, &env.ctx, &ledger, .{
            .num_layers = 2,
            .num_kv_heads = 2,
            .head_dim = 16,
        });
        defer pool.deinit();

        const seq1 = try pool.open();
        const seq2 = try pool.open();

        const t4a = [_]i32{ 1, 2, 3, 4 };
        const t4b = [_]i32{ 5, 6, 7, 8 };
        var step1 = try quickllm.llm.Step.begin(&env.ctx, &arena1);
        const cb1 = FakeBackend.g_last_cb.load(.acquire).?;
        defer std.heap.c_allocator.destroy(cb1);
        defer step1.deinit();
        _ = try step1.bindKv(&pool, &.{.{ .seq = seq1, .append = 4, .tokens = &t4a }}, .{});
        try step1.submit();

        var step2 = try quickllm.llm.Step.begin(&env.ctx, &arena2);
        const cb2 = FakeBackend.g_last_cb.load(.acquire).?;
        defer std.heap.c_allocator.destroy(cb2);
        defer step2.deinit();
        _ = try step2.bindKv(&pool, &.{.{ .seq = seq2, .append = 4, .tokens = &t4b }}, .{});
        try step2.submit();

        const free_while_pinned = ledger.stats().free_pages;
        try std.testing.expectEqual(@as(u32, 6), free_while_pinned);
        try std.testing.expectEqual(@as(u32, 2), ledger.stats().active_leases);

        // Background thread sleeps 20 ms then fires cb1 with -2 (CMD_STATUS_NOT_TERMINAL) and cb2 with 0.
        const DelayedFault = struct {
            fn run(c1: *FakeCb, c2: *FakeCb) void {
                _ = usleep(20_000);
                FakeBackend.fireCb(c1, -2);
                FakeBackend.fireCb(c2, 0);
            }
        };
        FakeBackend.g_fail_wait.store(true, .release);
        var bg = try std.Thread.spawn(.{}, DelayedFault.run, .{ cb1, cb2 });
        defer bg.join();

        // step1.wait() fails cmdWait immediately, MUST wait for inflight handlers, see fault, and abandonFaulted().
        try std.testing.expectError(Error.CommandBufferExecutionFailed, step1.wait());
        try std.testing.expect(!step1.hasKvLease());
        try std.testing.expect(env.ctx.holdContext().isFaulted());
        try std.testing.expect(ledger.isFaulted());
        try std.testing.expectEqual(@as(u32, 0), ledger.stats().active_leases);
        try std.testing.expectEqual(free_while_pinned, ledger.stats().free_pages); // Pinned pages quarantined!
        try std.testing.expectEqual(qs.kv.SeqState.failed, try ledger.seqState(seq1));
        try std.testing.expectEqual(qs.kv.SeqState.failed, try ledger.seqState(seq2));

        // step2's cmd.wait() returning Ok on the already-faulted ledger must clear kv_lease cleanly (idempotent no-op).
        FakeBackend.g_fail_wait.store(false, .release);
        _ = try step2.wait();
        try std.testing.expect(!step2.hasKvLease());

        // Close & deinit succeed cleanly without tripping active_leases assertion.
        try pool.close();
        try ledger.close();
    }

    // Row 2 fault path: Step dropped via finish() without wait() after Case B -2 fault calls abandonFaulted().
    {
        FakeBackend.reset();
        var env: StepKvTestEnv = undefined;
        try env.initInPlace(alloc);
        defer env.deinit(alloc);
        var arena = try env.ctx.createArena(16384);
        defer arena.deinit();

        var ledger = try qs.kv.Ledger.init(alloc, .{
            .max_slots = 4,
            .num_pages = 8,
            .page_size = 4,
            .bytes_per_page = 1024,
            .state_kinds = .attention_only,
            .enforce_owner_thread = true,
        });
        defer ledger.deinit();

        var pool = try quickllm.kv_pool.KvPool.init(alloc, &env.ctx, &ledger, .{
            .num_layers = 2,
            .num_kv_heads = 2,
            .head_dim = 16,
        });
        defer pool.deinit();

        const seq = try pool.open();
        var step = try quickllm.llm.Step.begin(&env.ctx, &arena);
        const cb = FakeBackend.g_last_cb.load(.acquire).?;
        defer std.heap.c_allocator.destroy(cb);

        const t4 = [_]i32{ 1, 2, 3, 4 };
        _ = try step.bindKv(&pool, &.{.{ .seq = seq, .append = 4, .tokens = &t4 }}, .{});
        try step.submit();
        FakeBackend.g_fail_wait.store(true, .release);
        FakeBackend.fireCb(cb, -2);

        try step.finish();
        try std.testing.expect(!step.hasKvLease());
        try std.testing.expect(ledger.isFaulted());
        try std.testing.expectEqual(@as(u32, 0), ledger.stats().active_leases);
        try std.testing.expectEqual(@as(u32, 7), ledger.stats().free_pages); // Quarantined!
        try pool.close();
        try ledger.close();
    }
}

test "#225 Part 3: off-owner-thread Step.wait() and Step.finish() return Busy and preserve kv_lease" {
    const alloc = std.testing.allocator;
    FakeBackend.reset();

    var env: StepKvTestEnv = undefined;
    try env.initInPlace(alloc);
    defer env.deinit(alloc);
    var arena = try env.ctx.createArena(16384);
    defer arena.deinit();

    var ledger = try qs.kv.Ledger.init(alloc, .{
        .max_slots = 4,
        .num_pages = 8,
        .page_size = 4,
        .bytes_per_page = 1024,
        .state_kinds = .attention_only,
        .enforce_owner_thread = true,
    });
    defer ledger.deinit();

    var pool = try quickllm.kv_pool.KvPool.init(alloc, &env.ctx, &ledger, .{
        .num_layers = 2,
        .num_kv_heads = 2,
        .head_dim = 16,
    });
    defer pool.deinit();

    const seq = try pool.open();
    var step = try quickllm.llm.Step.begin(&env.ctx, &arena);
    const cb = FakeBackend.g_last_cb.load(.acquire).?;
    defer std.heap.c_allocator.destroy(cb);
    defer step.deinit();

    const t2 = [_]i32{ 1, 2 };
    _ = try step.bindKv(&pool, &.{.{ .seq = seq, .append = 2, .tokens = &t2 }}, .{});
    try step.submit();

    const WrongThreadState = struct {
        step: *quickllm.llm.Step,
        wait_was_busy: bool = false,
        finish_was_busy: bool = false,

        fn run(st: *@This()) void {
            if (st.step.wait()) |_| {} else |err| {
                st.wait_was_busy = (err == Error.Busy);
            }
            if (st.step.finish()) |_| {} else |err| {
                st.finish_was_busy = (err == Error.Busy);
            }
        }
    };
    var wt: WrongThreadState = .{ .step = &step };
    var th = try std.Thread.spawn(.{}, WrongThreadState.run, .{&wt});
    th.join();

    try std.testing.expect(wt.wait_was_busy);
    try std.testing.expect(wt.finish_was_busy);
    // Neither call cleared kv_lease or retired the command buffer!
    try std.testing.expect(step.hasKvLease());
    try std.testing.expectEqual(@as(?qs.encoder.Phase, .committed), step.phase());
    try std.testing.expectEqual(@as(u32, 1), ledger.stats().active_leases);

    // Owner thread completes cleanly afterward.
    FakeBackend.fireCb(cb, 0);
    _ = try step.wait();
    try std.testing.expect(!step.hasKvLease());
    try std.testing.expectEqual(@as(u32, 2), try ledger.seqLen(seq));
    try step.finish();

    _ = try pool.end(seq, 0, null);
    try pool.close();
    try ledger.close();
}

test "#225 Lane A: KvPool close (P08), Phase 1 table-alloc rollback, Phase 2 CoW failure abort, and lease validation" {
    const alloc = std.testing.allocator;
    FakeBackend.reset();

    var env: StepKvTestEnv = undefined;
    try env.initInPlace(alloc);
    defer env.deinit(alloc);
    var arena = try env.ctx.createArena(65536);
    defer arena.deinit();

    var ledger = try qs.kv.Ledger.init(alloc, .{
        .max_slots = 4,
        .num_pages = 8,
        .page_size = 4,
        .bytes_per_page = try quickllm.kv_pool.KvPool.bytesPerPage(.{
            .num_layers = 2,
            .num_kv_heads = 2,
            .head_dim = 16,
        }, 4),
        .state_kinds = .attention_only,
        .enforce_owner_thread = true,
    });
    defer ledger.deinit();

    var pool = try quickllm.kv_pool.KvPool.init(alloc, &env.ctx, &ledger, .{
        .num_layers = 2,
        .num_kv_heads = 2,
        .head_dim = 16,
    });
    defer pool.deinit();

    // Seed shared page for CoW testing.
    const seq_a = try pool.open();
    const pfx = [_]i32{ 10, 20, 30, 40 };
    {
        var s0 = try quickllm.llm.Step.begin(&env.ctx, &arena);
        const cb0 = FakeBackend.g_last_cb.load(.acquire).?;
        defer std.heap.c_allocator.destroy(cb0);
        defer s0.deinit();
        const l0 = try s0.bindKv(&pool, &.{.{ .seq = seq_a, .append = 4, .tokens = &pfx }}, .{});
        // P08: pool.close() MUST refuse while a lease is active.
        try std.testing.expectError(qs.kv.Error.ActiveLease, pool.close());
        // Out-of-range layer, mismatched lease id, and mismatched pool pointer MUST fail closed.
        const k_in = try arena.allocTensor(&.{ 4, 2, 16 }, .bfloat16);
        const v_in = try arena.allocTensor(&.{ 4, 2, 16 }, .bfloat16);
        try std.testing.expectError(Error.InvalidShape, s0.pagedAppend(l0, 2, k_in, v_in));
        var bad_lease = l0;
        bad_lease.id = l0.id + 99;
        try std.testing.expectError(Error.InvalidShape, s0.pagedAppend(bad_lease, 0, k_in, v_in));
        {
            var other_ledger = try qs.kv.Ledger.init(alloc, .{
                .max_slots = 2,
                .num_pages = 4,
                .page_size = 4,
                .bytes_per_page = 1024,
                .state_kinds = .attention_only,
                .enforce_owner_thread = true,
            });
            defer other_ledger.deinit();
            var other_pool = try quickllm.kv_pool.KvPool.init(alloc, &env.ctx, &other_ledger, .{
                .num_layers = 2,
                .num_kv_heads = 2,
                .head_dim = 16,
            });
            defer other_pool.deinit();
            var wrong_pool_lease = l0;
            wrong_pool_lease.pool = &other_pool;
            try std.testing.expectError(Error.InvalidShape, s0.pagedAppend(wrong_pool_lease, 0, k_in, v_in));
            try other_pool.close();
            try other_ledger.close();
        }
        // Valid layer append + attention encode cleanly through KvPool.
        try s0.pagedAppend(l0, 0, k_in, v_in);
        const q_in = try arena.allocTensor(&.{ 1, 1, 4, 16 }, .bfloat16);
        _ = try s0.pagedAttention(l0, 0, q_in, .{ .scale = 0.25 });
        try s0.submit();
        FakeBackend.fireCb(cb0, 0);
        _ = try s0.wait();
    }
    var donated: [1]u32 = undefined;
    _ = try pool.end(seq_a, 4, &donated);
    const pfx_pid = donated[0];

    const seq_b = try pool.open();
    try std.testing.expectEqual(@as(u32, 4), try pool.attachPrefix(seq_b, &.{pfx_pid}, &pfx));
    _ = try pool.rewind(seq_b, 2);
    const free_before = ledger.stats().free_pages;

    // Phase 1 rollback: table buffer allocation failure rolls back ledger lease cleanly & leaves Step .encoding.
    {
        var step = try quickllm.llm.Step.begin(&env.ctx, &arena);
        const cb = FakeBackend.g_last_cb.load(.acquire).?;
        defer std.heap.c_allocator.destroy(cb);
        defer step.deinit();

        FakeBackend.g_fail_alloc.store(true, .release);
        defer FakeBackend.g_fail_alloc.store(false, .release);

        const t2 = [_]i32{ 50, 60 };
        try std.testing.expectError(Error.OutOfMemory, step.bindKv(&pool, &.{.{ .seq = seq_b, .append = 2, .tokens = &t2 }}, .{}));
        try std.testing.expect(!step.hasKvLease());
        try std.testing.expectEqual(@as(?qs.encoder.Phase, .encoding), step.phase());
        try std.testing.expectEqual(@as(u32, 0), ledger.stats().active_leases);
        try std.testing.expectEqual(free_before, ledger.stats().free_pages);
    }

    // Phase 2 failure: CoW kernel compile failure aborts Step (phase == null) & rolls back COW + tail pages.
    {
        const FailCompile = struct {
            fn compile(_: *anyopaque, _: hal.KernelLanguage, _: []const u8, _: [:0]const u8, _: qs.MathMode) Error!hal.CompiledKernel {
                return Error.PipelineCompileFailed;
            }
        };
        const saved_compile = env.vt.kernelCompile;
        env.vt.kernelCompile = FailCompile.compile;
        defer env.vt.kernelCompile = saved_compile;

        var step = try quickllm.llm.Step.begin(&env.ctx, &arena);
        const cb = FakeBackend.g_last_cb.load(.acquire).?;
        defer std.heap.c_allocator.destroy(cb);
        defer step.deinit();

        const t3 = [_]i32{ 70, 80, 90 };
        try std.testing.expectError(Error.PipelineCompileFailed, step.bindKv(&pool, &.{.{ .seq = seq_b, .append = 3, .tokens = &t3 }}, .{}));
        try std.testing.expect(!step.hasKvLease());
        try std.testing.expectEqual(@as(?qs.encoder.Phase, null), step.phase());
        try std.testing.expectEqual(@as(u32, 0), ledger.stats().active_leases);
        try std.testing.expectEqual(free_before, ledger.stats().free_pages);
        try std.testing.expectEqual(qs.kv.SeqState.live, try ledger.seqState(seq_b));
        try std.testing.expectEqual(@as(u32, 2), try ledger.seqLen(seq_b));
    }

    // Read-only lease refuses pagedAppend with M > 0.
    {
        var step = try quickllm.llm.Step.begin(&env.ctx, &arena);
        const cb = FakeBackend.g_last_cb.load(.acquire).?;
        defer std.heap.c_allocator.destroy(cb);
        defer step.deinit();

        const ro_lease = try step.bindKv(&pool, &.{.{ .seq = seq_b, .append = 0 }}, .{});
        const k_one = try arena.allocTensor(&.{ 1, 2, 16 }, .bfloat16);
        const v_one = try arena.allocTensor(&.{ 1, 2, 16 }, .bfloat16);
        try std.testing.expectError(Error.InvalidShape, step.pagedAppend(ro_lease, 0, k_one, v_one));
        try step.finish();
    }

    // Closed KvPool refuses open() and bindKv().
    _ = try pool.end(seq_b, 0, null);
    try ledger.releaseRadixPage(pfx_pid);
    try pool.close();
    try std.testing.expectError(qs.kv.Error.InvalidState, pool.open());
    {
        var step = try quickllm.llm.Step.begin(&env.ctx, &arena);
        const cb = FakeBackend.g_last_cb.load(.acquire).?;
        defer std.heap.c_allocator.destroy(cb);
        defer step.deinit();
        try std.testing.expectError(qs.kv.Error.InvalidState, step.bindKv(&pool, &.{}, .{}));
    }
    try ledger.close();
}

test "#225 Lane A (D01): DoubleBufferedScheduler.submitAsync(*Step) completes KV leases on waitSlot (ok, failed, off-thread Busy)" {
    const alloc = std.testing.allocator;
    FakeBackend.reset();

    var env: StepKvTestEnv = undefined;
    try env.initInPlace(alloc);
    defer env.deinit(alloc);

    var sched = try qs.ext.DoubleBufferedScheduler(quickllm.llm.Step).initWithContext(&env.ctx, 32768);
    defer sched.deinit();

    var ledger = try qs.kv.Ledger.init(alloc, .{
        .max_slots = 4,
        .num_pages = 8,
        .page_size = 4,
        .bytes_per_page = 1024,
        .state_kinds = .attention_only,
        .enforce_owner_thread = true,
    });
    defer ledger.deinit();

    var pool = try quickllm.kv_pool.KvPool.init(alloc, &env.ctx, &ledger, .{
        .num_layers = 1,
        .num_kv_heads = 2,
        .head_dim = 16,
    });
    defer pool.deinit();

    const seq0 = try pool.open();
    const seq1 = try pool.open();

    // 1. Overlapped ping-pong submitAsync(*Step) on two sequences; caller defer step.deinit() is a no-op;
    //    waitSlot completes each Step's KV lease cleanly.
    const t0 = try sched.beginRound();
    var step0 = try quickllm.llm.Step.begin(&env.ctx, t0.arena);
    const cb0 = FakeBackend.g_last_cb.load(.acquire).?;
    defer std.heap.c_allocator.destroy(cb0);
    defer step0.deinit();
    const toks0 = [_]i32{ 1, 2, 3 };
    _ = try step0.bindKv(&pool, &.{.{ .seq = seq0, .append = 3, .tokens = &toks0 }}, .{});
    try sched.submitAsync(t0, &step0);
    try std.testing.expect(!step0.hasKvLease());
    try std.testing.expectEqual(@as(?qs.encoder.Phase, null), step0.phase());
    try std.testing.expectEqual(@as(u32, 1), ledger.stats().active_leases);

    const t1 = try sched.beginRound();
    var step1 = try quickllm.llm.Step.beginWithWait(&env.ctx, t1.arena, t1.event, t1.wait_value);
    const cb1 = FakeBackend.g_last_cb.load(.acquire).?;
    defer std.heap.c_allocator.destroy(cb1);
    defer step1.deinit();
    const toks1 = [_]i32{ 10, 11 };
    _ = try step1.bindKv(&pool, &.{.{ .seq = seq1, .append = 2, .tokens = &toks1 }}, .{});
    try sched.submitAsync(t1, &step1);
    try std.testing.expectEqual(@as(u32, 2), ledger.stats().active_leases);

    // Off-owner-thread waitSlot(0) AND finish() MUST return Busy without popping inflight[0]
    // or freeing arenas/event under a live command buffer.
    const OffThread = struct {
        sched: *qs.ext.DoubleBufferedScheduler(quickllm.llm.Step),
        wait_busy: bool = false,
        finish_busy: bool = false,
        fn run(st: *@This()) void {
            if (st.sched.waitSlot(0)) |_| {} else |err| {
                st.wait_busy = (err == Error.Busy);
            }
            if (st.sched.finish()) |_| {} else |err| {
                st.finish_busy = (err == Error.Busy);
            }
        }
    };
    var ot: OffThread = .{ .sched = &sched };
    var th = try std.Thread.spawn(.{}, OffThread.run, .{&ot});
    th.join();
    try std.testing.expect(ot.wait_busy);
    try std.testing.expect(ot.finish_busy);
    try std.testing.expect(!sched.deinited);
    try std.testing.expect(sched.inflight[0] != null);
    try std.testing.expect(sched.inflight[1] != null);
    try std.testing.expectEqual(@as(u32, 2), ledger.stats().active_leases);

    // Owner thread completes slot 0 (.ok) and slot 1 (.failed), then finish() drains & frees cleanly.
    FakeBackend.fireCb(cb0, 0);
    _ = try sched.waitSlot(0);
    try std.testing.expectEqual(@as(u32, 3), try ledger.seqLen(seq0));
    try std.testing.expectEqual(@as(u32, 1), ledger.stats().active_leases);

    FakeBackend.g_fail_wait.store(true, .release);
    defer FakeBackend.g_fail_wait.store(false, .release);
    FakeBackend.fireCb(cb1, 1);
    try std.testing.expectError(Error.CommandBufferExecutionFailed, sched.waitSlot(1));
    try std.testing.expect(sched.poisoned);
    try std.testing.expectEqual(@as(u32, 0), ledger.stats().active_leases);
    try std.testing.expectEqual(qs.kv.SeqState.failed, try ledger.seqState(seq1));
    try sched.finish();
    try std.testing.expect(sched.deinited);

    _ = try pool.end(seq0, 0, null);
    _ = try pool.end(seq1, 0, null);

    // KvPool.readLayerKv: refuses ActiveLease while a Step holds a lease, WrongThread off-owner,
    // InvalidShape on bad layer/size, succeeds when idle, and refuses InvalidState after close.
    {
        const layer_bytes: usize = 8 * 4 * 2 * 16 * @sizeOf(u16);
        const kd = try alloc.alloc(u8, layer_bytes);
        defer alloc.free(kd);
        const vd = try alloc.alloc(u8, layer_bytes);
        defer alloc.free(vd);

        try pool.readLayerKv(0, kd, vd);
        try std.testing.expectError(Error.InvalidShape, pool.readLayerKv(1, kd, vd));
        try std.testing.expectError(Error.InvalidShape, pool.readLayerKv(0, kd[0 .. layer_bytes - 1], vd));

        var rb_arena = try env.ctx.createArena(4096);
        defer rb_arena.deinit();
        const s_rb = try pool.open();
        var st_rb = try quickllm.llm.Step.begin(&env.ctx, &rb_arena);
        defer st_rb.deinit();
        _ = try st_rb.bindKv(&pool, &.{.{ .seq = s_rb, .append = 1, .tokens = &.{9} }}, .{});
        try std.testing.expectError(qs.kv.Error.ActiveLease, pool.readLayerKv(0, kd, vd));
        try st_rb.finish();

        const OffRead = struct {
            p: *const quickllm.kv_pool.KvPool,
            kd: []u8,
            vd: []u8,
            wrong_thread: bool = false,
            fn run(self: *@This()) void {
                if (self.p.readLayerKv(0, self.kd, self.vd)) |_| {} else |err| {
                    self.wrong_thread = (err == qs.kv.Error.WrongThread);
                }
            }
        };
        var or_st: OffRead = .{ .p = &pool, .kd = kd, .vd = vd };
        var or_th = try std.Thread.spawn(.{}, OffRead.run, .{&or_st});
        or_th.join();
        try std.testing.expect(or_st.wrong_thread);

        _ = try pool.end(s_rb, 0, null);
        try pool.close();
        try std.testing.expectError(qs.kv.Error.InvalidState, pool.readLayerKv(0, kd, vd));
    }
    try ledger.close();
}

test "#225 Lane B (R01/R02/R04): Step.beginCapture, KvPool.replay padding/CoW/refusals, and compactGraphArena patch preservation" {
    const alloc = std.testing.allocator;
    FakeBackend.reset();

    var env: StepKvTestEnv = undefined;
    try env.initInPlace(alloc);
    defer env.deinit(alloc);

    var ledger = try qs.kv.Ledger.init(alloc, .{
        .max_slots = 4,
        .num_pages = 8,
        .page_size = 4,
        .bytes_per_page = 1024,
        .state_kinds = .attention_only,
        .enforce_owner_thread = true,
    });
    defer ledger.deinit();

    var pool = try quickllm.kv_pool.KvPool.init(alloc, &env.ctx, &ledger, .{
        .num_layers = 1,
        .num_kv_heads = 2,
        .head_dim = 16,
    });
    defer pool.deinit();

    var ledger_other = try qs.kv.Ledger.init(alloc, .{
        .max_slots = 2,
        .num_pages = 4,
        .page_size = 4,
        .bytes_per_page = 1024,
        .state_kinds = .attention_only,
        .enforce_owner_thread = true,
    });
    defer ledger_other.deinit();

    var pool_other = try quickllm.kv_pool.KvPool.init(alloc, &env.ctx, &ledger_other, .{
        .num_layers = 1,
        .num_kv_heads = 2,
        .head_dim = 16,
    });
    defer pool_other.deinit();

    const HQ: u32 = 4;
    const HKV: u32 = 2;
    const D: u32 = 16;
    const CAP_B: u32 = 2;
    const CAP_S: u32 = 2;
    const CAP_MAX_PAGES: u32 = 2;
    const rcfg: quickllm.kv_pool.RopeAppendConfig = .{ .hq = HQ, .rope_dims = 8 };
    const acfg: quickllm.kv_pool.PagedAttentionConfig = .{ .scale = 0.25, .is_causal = true };

    var cap_arena = try env.ctx.createArena(65536);
    defer cap_arena.deinit();
    var exec_arena = try env.ctx.createArena(65536);
    defer exec_arena.deinit();
    var live_arena = try env.ctx.createArena(65536);
    defer live_arena.deinit();

    // Allocate caller patch inputs in cap_arena so we also prove compactGraphArena skips patch tensors.
    const qkv_cap_raw = try cap_arena.allocTensor(&.{ CAP_S, (HQ + 2 * HKV) * D }, .bfloat16);
    const pos_cap_raw = try cap_arena.allocTensor(&.{CAP_S}, .int32);
    const qkv_patch = try qkv_cap_raw.withPatch(0);
    const pos_patch = try pos_cap_raw.withPatch(1);

    var graph = qs.ReplayGraph.init(alloc);
    defer graph.deinit();

    var o_cap: qs.Tensor = undefined;
    var q_rot_off: usize = 0;
    var q_rot_size: usize = 0;
    var o_cap_off: usize = 0;
    var o_cap_size: usize = 0;
    {
        var cap_step = try quickllm.llm.Step.beginCapture(&env.ctx, &cap_arena, &graph);
        defer cap_step.deinit();
        try std.testing.expect(cap_step.isCapture());
        try std.testing.expectEqual(@as(?qs.encoder.Phase, .encoding), cap_step.phase());
        try std.testing.expectError(Error.UnsupportedOperation, cap_step.submit());
        try std.testing.expectError(Error.UnsupportedOperation, cap_step.wait());
        try std.testing.expectError(Error.UnsupportedOperation, cap_step.bindKv(&pool, &.{}, .{}));

        const cap_lease = try cap_step.bindKvForCapture(&pool, .{
            .batch_size = CAP_B,
            .slot_mapping_len = CAP_S,
            .max_pages = CAP_MAX_PAGES,
            .reserved_patch_base = 2,
        });
        try std.testing.expect(!cap_step.hasKvLease());
        try std.testing.expectEqual(@as(?qs.kv.LeaseView, null), cap_step.kvLeaseView());
        try std.testing.expectEqual(@as(u32, 0), ledger.stats().active_leases);

        const q_rot = try cap_step.ropePagedAppend(cap_lease, 0, qkv_patch, null, null, pos_patch, rcfg);
        q_rot_off = q_rot.byteOffset();
        q_rot_size = cap_arena.used() - q_rot_off;

        const q_4d = try cap_step.view(q_rot, &.{ CAP_B, 1, HQ, D });
        o_cap = try cap_step.pagedAttention(cap_lease, 0, q_4d, acfg);
        o_cap_off = o_cap.byteOffset();
        o_cap_size = cap_arena.used() - o_cap_off;

        try cap_step.finish();
        try std.testing.expectEqual(@as(?qs.encoder.Phase, null), cap_step.phase());
    }

    // Capture recorded exact KvCaptureMeta and did NOT mutate the ledger.
    try std.testing.expect(graph.isKvGraph());
    try std.testing.expectEqual(@as(usize, 2), graph.cmdCount());
    const meta = graph.kvCaptureMeta() orelse return error.TestUnexpectedResult;
    try std.testing.expectEqual(pool.id, meta.pool_id);
    try std.testing.expectEqual(CAP_B, meta.batch_size);
    try std.testing.expectEqual(CAP_S, meta.slot_mapping_len);
    try std.testing.expectEqual(CAP_MAX_PAGES, meta.max_pages);
    try std.testing.expectEqual(@as(u16, 2), meta.block_tables_patch_id);
    try std.testing.expectEqual(@as(u16, 3), meta.slot_mapping_patch_id);
    try std.testing.expectEqual(@as(u16, 4), meta.seq_lens_patch_id);
    try std.testing.expectEqual(@as(u32, 0), ledger.stats().active_leases);

    // R04: compactGraphArena MUST NOT move or allocate target_arena space for patch tensors
    // in `out_specs` (fails on main when a `.buffer_patch` tensor backed by `cap_arena` is passed).
    {
        var allocs = [_]qs.replay.ArenaAlloc{
            .{ .old_off = qkv_cap_raw.byteOffset(), .size = pos_cap_raw.byteOffset() - qkv_cap_raw.byteOffset() },
            .{ .old_off = pos_cap_raw.byteOffset(), .size = q_rot_off - pos_cap_raw.byteOffset() },
            .{ .old_off = q_rot_off, .size = q_rot_size },
            .{ .old_off = o_cap_off, .size = o_cap_size },
        };
        const waves = [_]u32{ 0, 1 };
        var out_specs = [_]qs.Tensor{ qkv_patch, o_cap };
        const hw = try graph.compactGraphArena(&out_specs, &allocs, &waves, cap_arena.buf.raw, &exec_arena);
        // Patch tensor `out_specs[0]` MUST stay untouched (still patch_id=0 on cap_arena, NOT marked used).
        try std.testing.expect(!allocs[0].used);
        try std.testing.expect(!allocs[1].used);
        try std.testing.expectEqual(@as(?u16, 0), out_specs[0].patchId());
        try std.testing.expectEqual(cap_arena.buf.raw, out_specs[0].mtlBuf().?);
        // Real output `out_specs[1]` was relocated into `exec_arena` and compacted_hw covers only real intermediates.
        try std.testing.expect(allocs[2].used);
        try std.testing.expect(allocs[3].used);
        try std.testing.expectEqual(exec_arena.buf.raw, out_specs[1].mtlBuf().?);
        try std.testing.expect(hw <= q_rot_size + o_cap_size);
    }

    // Live inputs for replay calls.
    var live_qkv_buf = try env.ctx.allocBuffer(CAP_S * (HQ + 2 * HKV) * D * 2);
    defer live_qkv_buf.deinit();
    var live_pos_buf = try env.ctx.allocBuffer(CAP_S * 4);
    defer live_pos_buf.deinit();
    const live_qkv = try live_qkv_buf.asTensor(&.{ CAP_S, (HQ + 2 * HKV) * D }, .bfloat16);
    const live_pos = try live_pos_buf.asTensor(&.{CAP_S}, .int32);
    const live_patches = [_]qs.Tensor{ live_qkv, live_pos };

    const seq0 = try pool.open();
    const seq1 = try pool.open();
    const seq2 = try pool.open();
    const seq_other = try pool_other.open();

    // Direct ReplayGraph.replay MUST still refuse the captured KV graph.
    {
        var cb = try env.ctx.beginCommandBuffer(true);
        const cb_rec = FakeBackend.g_last_cb.load(.acquire).?;
        defer std.heap.c_allocator.destroy(cb_rec);
        defer cb.release();
        var enc = try cb.beginCompute();
        defer enc.end();
        try std.testing.expectError(Error.UnsupportedOperation, graph.replay(&enc, &live_patches));
    }

    // Refusal matrix on KvPool.replay (zero leaked leases on every refusal).
    {
        var empty_graph = qs.ReplayGraph.init(alloc);
        defer empty_graph.deinit();

        var st = try quickllm.llm.Step.begin(&env.ctx, &live_arena);
        const cb_rec = FakeBackend.g_last_cb.load(.acquire).?;
        defer std.heap.c_allocator.destroy(cb_rec);
        defer st.deinit();

        // Uncaptured graph refused.
        try std.testing.expectError(
            Error.UnsupportedOperation,
            pool.replay(&st, &empty_graph, &.{.{ .seq = seq0, .append = 1, .tokens = &.{1} }}, &live_patches),
        );
        // Wrong pool refused (pool_other cannot replay pool's captured graph).
        try std.testing.expectError(
            Error.UnsupportedOperation,
            pool_other.replay(&st, &graph, &.{.{ .seq = seq_other, .append = 1, .tokens = &.{1} }}, &live_patches),
        );
        // Wrong caller patch count refused.
        try std.testing.expectError(
            Error.InvalidShape,
            pool.replay(&st, &graph, &.{.{ .seq = seq0, .append = 1, .tokens = &.{1} }}, live_patches[0..1]),
        );
        // Batch overflow (`items.len > CAP_B`) refused.
        try std.testing.expectError(
            Error.InvalidShape,
            pool.replay(&st, &graph, &.{
                .{ .seq = seq0, .append = 0 },
                .{ .seq = seq1, .append = 0 },
                .{ .seq = seq2, .append = 0 },
            }, &live_patches),
        );
        // Total appends overflow (`total_appends > CAP_S`) refused.
        try std.testing.expectError(
            Error.InvalidShape,
            pool.replay(&st, &graph, &.{.{ .seq = seq0, .append = 3, .tokens = &.{ 1, 2, 3 } }}, &live_patches),
        );
        try std.testing.expectEqual(@as(u32, 0), ledger.stats().active_leases);
        try std.testing.expect(!st.hasKvLease());
        try st.finish();
    }

    // Sequence exceeding captured `max_pages` (2 pages * 4 = 8 tokens -> 9th token refused with SequenceTooLong).
    {
        // Pre-populate seq0 with 8 tokens (2 pages) via normal eager bindKv.
        var st_fill = try quickllm.llm.Step.begin(&env.ctx, &live_arena);
        const cb_fill = FakeBackend.g_last_cb.load(.acquire).?;
        defer std.heap.c_allocator.destroy(cb_fill);
        defer st_fill.deinit();
        const toks8 = [_]i32{ 10, 11, 12, 13, 14, 15, 16, 17 };
        _ = try st_fill.bindKv(&pool, &.{.{ .seq = seq0, .append = 8, .tokens = &toks8 }}, .{});
        try st_fill.submit();
        FakeBackend.fireCb(cb_fill, 0);
        _ = try st_fill.wait();
        try std.testing.expectEqual(@as(u32, 8), try ledger.seqLen(seq0));

        var st_ovf = try quickllm.llm.Step.begin(&env.ctx, &live_arena);
        const cb_ovf = FakeBackend.g_last_cb.load(.acquire).?;
        defer std.heap.c_allocator.destroy(cb_ovf);
        defer st_ovf.deinit();
        try std.testing.expectError(
            qs.kv.Error.SequenceTooLong,
            pool.replay(&st_ovf, &graph, &.{.{ .seq = seq0, .append = 1, .tokens = &.{18} }}, &live_patches),
        );
        try std.testing.expectEqual(@as(u32, 0), ledger.stats().active_leases);
        try st_ovf.finish();
    }

    // Underfilled batch (`actual_B = 1 < CAP_B = 2`, `actual_S = 1 < CAP_S = 2`) succeeds via KvPool.replay,
    // binds a fresh lease, and completes cleanly on `step.wait()`.
    {
        var st = try quickllm.llm.Step.begin(&env.ctx, &live_arena);
        const cb_rec = FakeBackend.g_last_cb.load(.acquire).?;
        defer std.heap.c_allocator.destroy(cb_rec);
        defer st.deinit();
        if (exec_arena.ownerHold()) |own| try st.addGraphHold(own);
        try pool.replay(&st, &graph, &.{.{ .seq = seq1, .append = 1, .tokens = &.{42} }}, &live_patches);
        try std.testing.expect(st.hasKvLease());
        try std.testing.expectEqual(@as(u32, 1), ledger.stats().active_leases);
        try st.submit();
        FakeBackend.fireCb(cb_rec, 0);
        _ = try st.wait();
        try std.testing.expectEqual(@as(u32, 1), try ledger.seqLen(seq1));
        try std.testing.expectEqual(@as(u32, 0), ledger.stats().active_leases);
        try st.finish();
    }

    // Live CoW during KvPool.replay: donate seq0's page 0 (`keep_len = 4` -> radix ref),
    // attach onto seq2 (`refs == 2`), rewind seq2 to 2 (mid-page boundary), and replay an append -> CoW copy!
    {
        var donated: [2]u32 = undefined;
        const er = try pool.end(seq0, 4, &donated);
        try std.testing.expectEqual(@as(u32, 1), er.donated_pages);
        const p0 = donated[0];
        defer ledger.releaseRadixPage(p0) catch {};

        const pref = [_]i32{ 10, 11, 12, 13 };
        const attached = try pool.attachPrefix(seq2, &.{p0}, &pref);
        try std.testing.expectEqual(@as(u32, 4), attached);
        _ = try pool.rewind(seq2, 2);
        try std.testing.expectEqual(@as(u32, 2), (try ledger.pageRefs(p0)));

        var st_cow = try quickllm.llm.Step.begin(&env.ctx, &live_arena);
        const cb_cow = FakeBackend.g_last_cb.load(.acquire).?;
        defer std.heap.c_allocator.destroy(cb_cow);
        defer st_cow.deinit();
        if (exec_arena.ownerHold()) |own| try st_cow.addGraphHold(own);
        try pool.replay(&st_cow, &graph, &.{.{ .seq = seq2, .append = 1, .tokens = &.{99} }}, &live_patches);
        const lv = st_cow.kvLeaseView().?;
        try std.testing.expectEqual(@as(usize, 1), lv.cow_copies.len);
        try std.testing.expectEqual(p0, lv.cow_copies[0].src_page);
        try std.testing.expectEqual(@as(u32, 2), lv.cow_copies[0].copy_tokens);
        try st_cow.submit();
        FakeBackend.fireCb(cb_cow, 0);
        _ = try st_cow.wait();
        try std.testing.expectEqual(@as(u32, 3), try ledger.seqLen(seq2));
        try std.testing.expect((try ledger.seqPages(seq2))[0] != p0);
        try st_cow.finish();
    }

    // Reserved KV patch-ID collision enforcement (blocking review finding on #1388):
    // 1. Capture with `reserved_patch_base = 1` while caller `pos_patch` uses ID 1 MUST fail,
    //    wipe `kv_capture` so the graph cannot be replayed, and leave 0 active leases.
    {
        var bad_graph = qs.ReplayGraph.init(alloc);
        defer bad_graph.deinit();
        var cap_bad = try quickllm.llm.Step.beginCapture(&env.ctx, &cap_arena, &bad_graph);
        defer cap_bad.deinit();
        const cap_lease = try cap_bad.bindKvForCapture(&pool, .{
            .batch_size = CAP_B,
            .slot_mapping_len = CAP_S,
            .max_pages = CAP_MAX_PAGES,
            .reserved_patch_base = 1,
        });
        const q_rot = try cap_bad.ropePagedAppend(cap_lease, 0, qkv_patch, null, null, pos_patch, rcfg);
        const q_4d = try cap_bad.view(q_rot, &.{ CAP_B, 1, HQ, D });
        _ = try cap_bad.pagedAttention(cap_lease, 0, q_4d, acfg);
        try std.testing.expectError(Error.InvalidShape, cap_bad.finish());
        try std.testing.expectEqual(@as(?qs.replay.KvCaptureMeta, null), bad_graph.kvCaptureMeta());
        try std.testing.expectEqual(@as(usize, 0), bad_graph.cmdCount());
        try std.testing.expectEqual(@as(u32, 0), ledger.stats().active_leases);

        var st_bad = try quickllm.llm.Step.begin(&env.ctx, &live_arena);
        const cb_bad = FakeBackend.g_last_cb.load(.acquire).?;
        defer std.heap.c_allocator.destroy(cb_bad);
        defer st_bad.deinit();
        try std.testing.expectError(
            Error.UnsupportedOperation,
            pool.replay(&st_bad, &bad_graph, &.{.{ .seq = seq1, .append = 1, .tokens = &.{7} }}, live_patches[0..1]),
        );
        try std.testing.expectEqual(@as(u32, 0), ledger.stats().active_leases);
        try st_bad.finish();
    }

    // 2. Pre-bind collision: a caller op using patch ID 1 recorded BEFORE `bindKvForCapture`
    //    with `reserved_patch_base = 1` is refused immediately at `bindKvForCapture`.
    {
        var pre_graph = qs.ReplayGraph.init(alloc);
        defer pre_graph.deinit();
        var cap_pre = try quickllm.llm.Step.beginCapture(&env.ctx, &cap_arena, &pre_graph);
        defer cap_pre.deinit();
        const a_patch = try (try cap_arena.allocTensor(&.{4}, .bfloat16)).withPatch(1);
        const b_raw = try cap_arena.allocTensor(&.{4}, .bfloat16);
        _ = try cap_pre.add(a_patch, b_raw);
        try std.testing.expectError(Error.InvalidShape, cap_pre.bindKvForCapture(&pool, .{
            .batch_size = CAP_B,
            .slot_mapping_len = CAP_S,
            .max_pages = CAP_MAX_PAGES,
            .reserved_patch_base = 1,
        }));
        try std.testing.expectEqual(@as(?qs.replay.KvCaptureMeta, null), pre_graph.kvCaptureMeta());
        try std.testing.expectEqual(@as(u32, 0), ledger.stats().active_leases);
    }

    // 3. Post-capture collision (e.g. converting an output/caller slot via `toPatch` into a
    //    reserved patch ID `[base, base+3)` or `>= base+3`): `KvPool.replay` refuses BEFORE
    //    binding any lease (0 active leases).
    {
        var post_graph = qs.ReplayGraph.init(alloc);
        defer post_graph.deinit();
        var cap_post = try quickllm.llm.Step.beginCapture(&env.ctx, &cap_arena, &post_graph);
        defer cap_post.deinit();
        const cap_lease = try cap_post.bindKvForCapture(&pool, .{
            .batch_size = CAP_B,
            .slot_mapping_len = CAP_S,
            .max_pages = CAP_MAX_PAGES,
            .reserved_patch_base = 2,
        });
        const q_rot = try cap_post.ropePagedAppend(cap_lease, 0, qkv_patch, null, null, pos_patch, rcfg);
        const q_4d = try cap_post.view(q_rot, &.{ CAP_B, 1, HQ, D });
        _ = try cap_post.pagedAttention(cap_lease, 0, q_4d, acfg);
        try cap_post.finish();

        // Find the caller `positions` patch binding (ID 1) and retarget it into reserved ID 2,
        // then above-reserved ID 5; both MUST be refused by `KvPool.replay` with 0 active leases.
        var pos_bind: ?*qs.replay.SlotBinding = null;
        for (post_graph.bindings.items) |*b| {
            if (b.kind == .patch_tensor and b.patch_id == 1) {
                pos_bind = b;
                break;
            }
        }
        const pb = pos_bind orelse return error.TestUnexpectedResult;

        var st_post = try quickllm.llm.Step.begin(&env.ctx, &live_arena);
        const cb_post = FakeBackend.g_last_cb.load(.acquire).?;
        defer std.heap.c_allocator.destroy(cb_post);
        defer st_post.deinit();

        pb.patch_id = 2; // collides with reserved block_tables slot
        try std.testing.expectError(
            Error.InvalidShape,
            pool.replay(&st_post, &post_graph, &.{.{ .seq = seq1, .append = 1, .tokens = &.{8} }}, &live_patches),
        );
        try std.testing.expectEqual(@as(u32, 0), ledger.stats().active_leases);

        pb.patch_id = 5; // sits above reserved [2, 5)
        try std.testing.expectError(
            Error.InvalidShape,
            pool.replay(&st_post, &post_graph, &.{.{ .seq = seq1, .append = 1, .tokens = &.{8} }}, &live_patches),
        );
        try std.testing.expectEqual(@as(u32, 0), ledger.stats().active_leases);
        try st_post.finish();
    }

    // 4. Aborted capture (`abortRecording` on failed dispatch) clears `kv_capture` and commands
    //    so a partially recorded graph can never be replayed.
    {
        var abort_graph = qs.ReplayGraph.init(alloc);
        defer abort_graph.deinit();
        var cap_ab = try quickllm.llm.Step.beginCapture(&env.ctx, &cap_arena, &abort_graph);
        defer cap_ab.deinit();
        const cap_lease = try cap_ab.bindKvForCapture(&pool, .{
            .batch_size = CAP_B,
            .slot_mapping_len = CAP_S,
            .max_pages = CAP_MAX_PAGES,
            .reserved_patch_base = 2,
        });
        const q_rot = try cap_ab.ropePagedAppend(cap_lease, 0, qkv_patch, null, null, pos_patch, rcfg);
        const q_4d = try cap_ab.view(q_rot, &.{ CAP_B, 1, HQ, D });
        // Invalid negative softcap fails inside `encodePagedAttention` and triggers `abortRecording`.
        try std.testing.expectError(Error.InvalidShape, cap_ab.pagedAttention(cap_lease, 0, q_4d, .{
            .scale = 0.25,
            .is_causal = true,
            .softcap = -1.0,
        }));
        try std.testing.expectEqual(@as(?qs.replay.KvCaptureMeta, null), abort_graph.kvCaptureMeta());
        try std.testing.expectEqual(@as(usize, 0), abort_graph.cmdCount());
        try std.testing.expectEqual(@as(u32, 0), ledger.stats().active_leases);
    }

    _ = try pool.end(seq1, 0, null);
    _ = try pool.end(seq2, 0, null);
    _ = try pool_other.end(seq_other, 0, null);
    try pool.close();
    try pool_other.close();
    try ledger.close();
    try ledger_other.close();
}

test "runtime lifetime #777 (D2): Context.id is strictly monotonic and non-zero" {
    const id1 = qs.Context.nextId();
    const id2 = qs.Context.nextId();
    const id3 = qs.Context.nextId();
    try std.testing.expect(id1 != 0);
    try std.testing.expect(id2 > id1);
    try std.testing.expect(id3 > id2);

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

    const facts = try sharedFakeFacts();
    var c1 = try qs.Context.initForTest(std.testing.allocator, &dev_vt, facts);
    defer c1.deinit();
    var c2 = try qs.Context.initForTest(std.testing.allocator, &dev_vt, facts);
    defer c2.deinit();
    try std.testing.expect(c1.id > id3);
    try std.testing.expect(c2.id > c1.id);
}

test "runtime lifetime #777 (D2/T4): MemPool.acquireImpl pins heap core and HoldContext across flush unlock" {
    FakeBackend.reset();
    const dev: qs.Device = .{
        .vt = &FakeBackend.vt_with_handler,
        .raw = @ptrFromInt(0x1000),
        .info = .{ .backend = .metal },
        .env = try qs.config.snapshot(),
        .facts = try sharedFakeFacts(),
    };
    const stream: qs.Stream = .{ .vt = &FakeBackend.vt_with_handler, .raw = @ptrFromInt(0x2000) };
    const hc = try createQueueHc(stream);
    defer hc.destroy();

    const pool = try qs.pool.MemPool.createHeapForTest(std.testing.allocator, dev, stream, hc);

    var active_bytes: std.atomic.Value(usize) = .init(32 * 1024 * 1024);
    var mem_limit: std.atomic.Value(usize) = .init(16 * 1024 * 1024);
    const FlushCtx = struct {
        pool: *qs.pool.MemPool,
        flush_called: bool = false,
        poisoned_in_flush: bool = true,
        fn onFlush(raw: *anyopaque) void {
            const self: *@This() = @ptrCast(@alignCast(raw));
            self.flush_called = true;
            // Trigger teardown while acquireImpl has unlocked `self.mu`.
            // With #777 D2 (`checked_out += 1` held across unlock), deinit marks `closed`
            // without freeing/poisoning `pool`; without it, `pool` is destroyed mid-call!
            self.pool.deinit();
            self.poisoned_in_flush = self.pool.isPoisonedForTest();
        }
    };
    var fctx: FlushCtx = .{ .pool = pool };
    pool.setBackpressure(&active_bytes, &mem_limit, @ptrCast(&fctx), FlushCtx.onFlush);

    // 16 MiB miss triggers backpressure -> flush_fn -> pool.deinit() while unlocked.
    try std.testing.expectError(Error.OutOfMemory, pool.acquireForGpu(16 * 1024 * 1024));
    try std.testing.expect(fctx.flush_called);
    try std.testing.expect(!fctx.poisoned_in_flush);
    // After acquireImpl unwinds, decrements checked_out to 0, unlocks, and destroys core:
    try std.testing.expect(pool.isPoisonedForTest());
}
