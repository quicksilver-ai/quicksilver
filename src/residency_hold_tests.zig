//! Headless + TSan unit tests for the resource hold-list lifecycle, reuse gate,
//! mandatory completion-hook trampoline, debug `verify_graph`, D4 permanent context-lost,
//! D5 in-flight command-buffer cap, and Residency rev 3.0 Option (v) MemPool timeline reuse (#528).

const std = @import("std");
const builtin = @import("builtin");
const qs = @import("quicksilver");
const quickllm = @import("quickllm");
const quickmlx = @import("quickmlx");
const quickweights = @import("quickweights");
const Hold = qs.Hold;
const HoldContext = qs.HoldContext;
const hal = qs.backend;
const Error = qs.Error;

extern "c" fn usleep(usec: c_uint) c_int;
extern "c" fn pthread_create(
    thread: *std.c.pthread_t,
    attr: ?*const anyopaque,
    start_routine: *const fn (?*anyopaque) callconv(.c) ?*anyopaque,
    arg: ?*anyopaque,
) c_int;
extern "c" fn pthread_join(thread: std.c.pthread_t, retval: ?*?*anyopaque) c_int;

// ── Fake Backend Harness (mandatory hook; supports manual or completion-thread firing) ───

const FakeCb = struct {
    queue_raw: ?*anyopaque = null,
    committed: std.atomic.Value(bool) = .init(false),
    done: std.atomic.Value(bool) = .init(false),
    waited: std.atomic.Value(bool) = .init(false),
    released: std.atomic.Value(bool) = .init(false),
    handler_fn: ?hal.CmdCompletedFn = null,
    handler_ctx: ?*anyopaque = null,
    handler_status: c_int = 0,
};

const FakeQueue = struct {
    alive: std.atomic.Value(bool) = .init(true),
    evictions: std.atomic.Value(u32) = .init(0),
};

const FakeBackend = struct {
    var g_fail_hook: std.atomic.Value(bool) = .init(false);
    var g_fail_commit: std.atomic.Value(bool) = .init(false);
    var g_fail_wait: std.atomic.Value(bool) = .init(false);
    var g_fail_alloc: std.atomic.Value(bool) = .init(false);
    var g_virtual_alloc: std.atomic.Value(bool) = .init(false);
    var g_residency_order_seq: std.atomic.Value(u32) = .init(0);
    var g_last_evict_seq: std.atomic.Value(u32) = .init(0);
    var g_last_commit_seq: std.atomic.Value(u32) = .init(0);
    var g_last_release_seq: std.atomic.Value(u32) = .init(0);
    var g_wait_delay_us: std.atomic.Value(u32) = .init(0);
    var g_handler_status: std.atomic.Value(c_int) = .init(0);
    var g_hook_calls: std.atomic.Value(u32) = .init(0);
    var g_buf_releases: std.atomic.Value(u32) = .init(0);
    var g_residency_adds: std.atomic.Value(u32) = .init(0);
    var g_residency_removes: std.atomic.Value(u32) = .init(0);
    var g_residency_commits: std.atomic.Value(u32) = .init(0);
    var g_residency_dead_touches: std.atomic.Value(u32) = .init(0);
    var g_tracked_queue: std.atomic.Value(?*FakeQueue) = .init(null);
    var g_cmd_commits: std.atomic.Value(u32) = .init(0);
    var g_cmd_waits: std.atomic.Value(u32) = .init(0);
    var g_cmd_releases: std.atomic.Value(u32) = .init(0);
    var g_last_cb: std.atomic.Value(?*FakeCb) = .init(null);
    var g_event_val: std.atomic.Value(u64) = .init(0);
    var g_worker_active: std.atomic.Value(bool) = .init(false);

    var w_mu: std.c.pthread_mutex_t = std.c.PTHREAD_MUTEX_INITIALIZER;
    var w_cv: std.c.pthread_cond_t = std.c.PTHREAD_COND_INITIALIZER;
    var w_stop: bool = false;
    var w_queue: [256]*FakeCb = undefined;
    var w_head: usize = 0;
    var w_tail: usize = 0;

    fn reset() void {
        g_fail_hook.store(false, .release);
        g_fail_commit.store(false, .release);
        g_fail_wait.store(false, .release);
        g_fail_alloc.store(false, .release);
        g_virtual_alloc.store(false, .release);
        g_residency_order_seq.store(0, .release);
        g_last_evict_seq.store(0, .release);
        g_last_commit_seq.store(0, .release);
        g_last_release_seq.store(0, .release);
        g_wait_delay_us.store(0, .release);
        g_handler_status.store(0, .release);
        g_hook_calls.store(0, .release);
        g_buf_releases.store(0, .release);
        g_residency_adds.store(0, .release);
        g_residency_removes.store(0, .release);
        g_residency_commits.store(0, .release);
        g_residency_dead_touches.store(0, .release);
        g_tracked_queue.store(null, .release);
        g_cmd_commits.store(0, .release);
        g_cmd_waits.store(0, .release);
        g_cmd_releases.store(0, .release);
        g_last_cb.store(null, .release);
        g_event_val.store(0, .release);
        g_worker_active.store(false, .release);
        w_mu = std.c.PTHREAD_MUTEX_INITIALIZER;
        w_cv = std.c.PTHREAD_COND_INITIALIZER;
        w_stop = false;
        w_head = 0;
        w_tail = 0;
    }

    fn workerEntry(_: ?*anyopaque) callconv(.c) ?*anyopaque {
        workerMain();
        return null;
    }

    fn workerMain() void {
        while (true) {
            var cb_opt: ?*FakeCb = null;
            {
                _ = std.c.pthread_mutex_lock(&w_mu);
                defer _ = std.c.pthread_mutex_unlock(&w_mu);
                while (w_head == w_tail and !w_stop) {
                    _ = std.c.pthread_cond_wait(&w_cv, &w_mu);
                }
                if (w_head < w_tail) {
                    cb_opt = w_queue[w_head % w_queue.len];
                    w_head += 1;
                } else if (w_stop) {
                    return;
                }
            }
            if (cb_opt) |cb| {
                const delay = g_wait_delay_us.load(.acquire);
                if (delay > 0) _ = usleep(delay);
                const st = g_handler_status.load(.acquire);
                var hfn: ?hal.CmdCompletedFn = null;
                var hctx: ?*anyopaque = null;
                {
                    _ = std.c.pthread_mutex_lock(&w_mu);
                    defer _ = std.c.pthread_mutex_unlock(&w_mu);
                    hfn = cb.handler_fn;
                    hctx = cb.handler_ctx;
                    cb.handler_fn = null;
                    cb.done.store(true, .release);
                    _ = std.c.pthread_cond_broadcast(&w_cv);
                }
                // Never touch `cb` after invoking `hfn`: once `hfn` finishes `endHandler()`,
                // the test may immediately destroy `cb`.
                if (hfn) |f| {
                    f(hctx, st);
                }
            }
        }
    }

    fn startWorker() !std.c.pthread_t {
        g_worker_active.store(true, .release);
        var th: std.c.pthread_t = undefined;
        if (pthread_create(&th, null, workerEntry, null) != 0) {
            g_worker_active.store(false, .release);
            return Error.OutOfMemory;
        }
        return th;
    }

    fn stopWorker(th: std.c.pthread_t) void {
        _ = std.c.pthread_mutex_lock(&w_mu);
        w_stop = true;
        _ = std.c.pthread_cond_broadcast(&w_cv);
        _ = std.c.pthread_mutex_unlock(&w_mu);
        _ = pthread_join(th, null);
        g_worker_active.store(false, .release);
    }

    fn fireCb(cb: *FakeCb, status: c_int) void {
        if (cb.handler_fn) |hf| {
            cb.handler_fn = null;
            hf(cb.handler_ctx, status);
        }
    }

    fn deviceInitDefault(_: hal.BackendConfig, _: *hal.DeviceInfo) Error!*anyopaque {
        return @ptrFromInt(0x1000);
    }
    fn deviceRelease(_: *anyopaque) void {}
    fn streamCreate(_: *anyopaque) Error!*anyopaque {
        return @ptrFromInt(0x2000);
    }
    fn streamRelease(raw: *anyopaque) void {
        if (g_tracked_queue.load(.acquire)) |fq| {
            if (@as(*anyopaque, @ptrCast(fq)) == raw) {
                fq.alive.store(false, .release);
            }
        }
    }
    fn residencyAdd(stream_raw: *anyopaque, _: *anyopaque) void {
        if (g_tracked_queue.load(.acquire)) |fq| {
            if (@as(*anyopaque, @ptrCast(fq)) == stream_raw) {
                if (!fq.alive.load(.acquire)) {
                    _ = g_residency_dead_touches.fetchAdd(1, .acq_rel);
                }
            }
        }
        _ = g_residency_adds.fetchAdd(1, .acq_rel);
    }
    fn residencyRemove(stream_raw: *anyopaque, _: *anyopaque) void {
        if (g_tracked_queue.load(.acquire)) |fq| {
            if (@as(*anyopaque, @ptrCast(fq)) == stream_raw) {
                if (!fq.alive.load(.acquire)) {
                    _ = g_residency_dead_touches.fetchAdd(1, .acq_rel);
                }
                _ = fq.evictions.fetchAdd(1, .acq_rel);
            }
        }
        _ = g_residency_removes.fetchAdd(1, .acq_rel);
        g_last_evict_seq.store(g_residency_order_seq.fetchAdd(1, .acq_rel) + 1, .release);
    }
    fn residencyCommit(stream_raw: *anyopaque) void {
        if (g_tracked_queue.load(.acquire)) |fq| {
            if (@as(*anyopaque, @ptrCast(fq)) == stream_raw) {
                if (!fq.alive.load(.acquire)) {
                    _ = g_residency_dead_touches.fetchAdd(1, .acq_rel);
                }
            }
        }
        _ = g_residency_commits.fetchAdd(1, .acq_rel);
        g_last_commit_seq.store(g_residency_order_seq.fetchAdd(1, .acq_rel) + 1, .release);
    }
    fn bufferAlloc(_: *anyopaque, len: usize, domain: hal.MemoryDomain) Error!hal.RawBuffer {
        if (g_fail_alloc.load(.acquire)) return Error.OutOfMemory;
        const is_virt = g_virtual_alloc.load(.acquire);
        const alloc_len: usize = if (is_virt) 64 else @max(len, 16);
        const mem = std.heap.c_allocator.alloc(u8, alloc_len) catch return Error.OutOfMemory;
        return .{ .raw = @ptrCast(mem.ptr), .host_ptr = if (is_virt) null else mem.ptr, .len = @max(len, 16), .domain = domain };
    }
    fn bufferWrap(_: *anyopaque, ptr: *anyopaque, _: usize) Error!*anyopaque {
        return ptr;
    }
    fn bufferRetain(raw: *anyopaque) ?*anyopaque {
        return raw;
    }
    fn bufferRelease(raw: *anyopaque) void {
        _ = g_buf_releases.fetchAdd(1, .acq_rel);
        g_last_release_seq.store(g_residency_order_seq.fetchAdd(1, .acq_rel) + 1, .release);
        _ = raw;
    }
    fn copyH2D(_: *anyopaque, _: *anyopaque, _: ?[*]u8, _: usize, _: usize, _: []const u8) Error!void {}
    fn copyD2H(_: *anyopaque, _: []u8, _: *anyopaque, _: ?[*]const u8, _: usize, _: usize) Error!void {}
    fn kernelCompile(_: *anyopaque, _: hal.KernelLanguage, _: []const u8, _: [:0]const u8, _: qs.MathMode) Error!hal.CompiledKernel {
        return .{ .raw = @ptrFromInt(0x3000), .max_threads_per_block = 256, .warp_size = 32, .static_tg_memory_bytes = null };
    }
    fn kernelRelease(_: *anyopaque) void {}
    fn eventCreate(_: *anyopaque) Error!*anyopaque {
        return @ptrFromInt(0x4000);
    }
    fn eventRelease(_: *anyopaque) void {}
    fn eventValue(_: *anyopaque) u64 {
        return g_event_val.load(.acquire);
    }
    fn eventSignalCpu(_: *anyopaque, v: u64) void {
        _ = g_event_val.fetchMax(v, .acq_rel);
    }
    fn cmdBegin(stream_raw: *anyopaque, _: bool) Error!*anyopaque {
        const cb = std.heap.c_allocator.create(FakeCb) catch return Error.OutOfMemory;
        cb.* = .{ .queue_raw = stream_raw };
        g_last_cb.store(cb, .release);
        return @ptrCast(cb);
    }
    fn cmdWaitEvent(_: *anyopaque, _: *anyopaque, _: u64) Error!void {}
    fn cmdSignalEvent(_: *anyopaque, _: *anyopaque, _: u64) Error!void {}
    fn cmdBeginCompute(_: *anyopaque) Error!*anyopaque {
        return @ptrFromInt(0x5000);
    }
    fn encSetKernel(_: *anyopaque, _: *anyopaque) void {}
    fn encSetBuffer(_: *anyopaque, _: *anyopaque, _: usize, _: u32) void {}
    fn encSetBytes(_: *anyopaque, _: *const anyopaque, _: usize, _: u32) void {}
    fn encSetSharedMem(_: *anyopaque, _: usize, _: u32) void {}
    fn encBarrier(_: *anyopaque) void {}
    fn encLaunchBlocks(_: *anyopaque, _: [3]u32, _: [3]u32) void {}
    fn encLaunchThreads(_: *anyopaque, _: [3]u32, _: [3]u32) void {}
    fn encEnd(_: *anyopaque) void {}
    fn cmdCommitAsync(raw: *anyopaque) Error!void {
        if (g_fail_commit.load(.acquire)) return Error.CommandBufferCommitFailed;
        const cb: *FakeCb = @ptrCast(@alignCast(raw));
        if (g_tracked_queue.load(.acquire)) |fq| {
            if (cb.queue_raw) |qr| {
                if (@as(*anyopaque, @ptrCast(fq)) == qr and !fq.alive.load(.acquire)) {
                    _ = g_residency_dead_touches.fetchAdd(1, .acq_rel);
                }
            }
        }
        _ = g_cmd_commits.fetchAdd(1, .acq_rel);
        cb.committed.store(true, .release);
        if (g_worker_active.load(.acquire)) {
            _ = std.c.pthread_mutex_lock(&w_mu);
            w_queue[w_tail % w_queue.len] = cb;
            w_tail += 1;
            _ = std.c.pthread_cond_signal(&w_cv);
            _ = std.c.pthread_mutex_unlock(&w_mu);
        }
    }
    fn cmdWait(raw: *anyopaque, _: u64) Error!hal.Timing {
        const cb: *FakeCb = @ptrCast(@alignCast(raw));
        if (g_worker_active.load(.acquire)) {
            _ = std.c.pthread_mutex_lock(&w_mu);
            while (!cb.done.load(.acquire)) {
                _ = std.c.pthread_cond_wait(&w_cv, &w_mu);
            }
            _ = std.c.pthread_mutex_unlock(&w_mu);
        } else {
            const delay = g_wait_delay_us.load(.acquire);
            if (delay > 0) _ = usleep(delay);
        }
        cb.waited.store(true, .release);
        _ = g_cmd_waits.fetchAdd(1, .acq_rel);
        if (g_fail_wait.load(.acquire) or g_handler_status.load(.acquire) != 0) {
            return Error.CommandBufferExecutionFailed;
        }
        return .{ .start_s = 1.0, .end_s = 1.00125 };
    }
    fn cmdCommitAndWait(raw: *anyopaque, spin_ns: u64) Error!hal.Timing {
        try cmdCommitAsync(raw);
        return cmdWait(raw, spin_ns);
    }
    fn cmdRelease(raw: *anyopaque) void {
        const cb: *FakeCb = @ptrCast(@alignCast(raw));
        cb.released.store(true, .release);
        _ = g_cmd_releases.fetchAdd(1, .acq_rel);
    }
    fn cmdAddCompletedHandler(raw: *anyopaque, cb_fn: hal.CmdCompletedFn, ctx: ?*anyopaque) Error!void {
        _ = g_hook_calls.fetchAdd(1, .acq_rel);
        if (g_fail_hook.load(.acquire)) return Error.UnsupportedOperation;
        const cb: *FakeCb = @ptrCast(@alignCast(raw));
        cb.handler_fn = cb_fn;
        cb.handler_ctx = ctx;
    }
    fn lastError() []const u8 {
        return "";
    }

    const vt_with_handler: hal.VTable = .{
        .kind = .metal,
        .deviceInitDefault = deviceInitDefault,
        .deviceRelease = deviceRelease,
        .deviceArchName = null,
        .captureStart = null,
        .captureStop = null,
        .streamCreate = streamCreate,
        .streamRelease = streamRelease,
        .residencyAdd = residencyAdd,
        .residencyRemove = residencyRemove,
        .residencyCommit = residencyCommit,
        .bufferAlloc = bufferAlloc,
        .bufferWrapHostNoCopy = bufferWrap,
        .bufferRetain = bufferRetain,
        .bufferRelease = bufferRelease,
        .copyH2D = copyH2D,
        .copyD2H = copyD2H,
        .kernelCompile = kernelCompile,
        .kernelCompileFc = null,
        .kernelRegisterPrecompiled = null,
        .kernelRuntimeCompileEntry = null,
        .kernelRelease = kernelRelease,
        .eventCreate = eventCreate,
        .eventRelease = eventRelease,
        .eventValue = eventValue,
        .eventSignalCpu = eventSignalCpu,
        .cmdBegin = cmdBegin,
        .cmdWaitEvent = cmdWaitEvent,
        .cmdSignalEvent = cmdSignalEvent,
        .cmdBeginCompute = cmdBeginCompute,
        .cmdBeginComputeConcurrent = null,
        .encSetKernel = encSetKernel,
        .encSetBuffer = encSetBuffer,
        .encSetBuffers = null,
        .encReplayBatch = null,
        .encSetBytes = encSetBytes,
        .encSetSharedMem = encSetSharedMem,
        .encBarrier = encBarrier,
        .encLaunchBlocks = encLaunchBlocks,
        .encLaunchThreads = encLaunchThreads,
        .encEnd = encEnd,
        .cmdAddCompletedHandler = cmdAddCompletedHandler,
        .cmdCommitAsync = cmdCommitAsync,
        .cmdWait = cmdWait,
        .cmdCommitAndWait = cmdCommitAndWait,
        .cmdRelease = cmdRelease,
        .lastError = lastError,
    };
};

var g_fake_res_ledger = qs.MemoryLedger.init(std.math.maxInt(u64));

fn createFakeHc() !*HoldContext {
    return HoldContext.createForQueue(
        @ptrFromInt(0x2000),
        FakeBackend.vt_with_handler.residencyAdd,
        FakeBackend.vt_with_handler.residencyRemove,
        FakeBackend.vt_with_handler.residencyCommit,
        &g_fake_res_ledger,
    );
}

fn createQueueHc(stream: qs.Stream) !*HoldContext {
    return HoldContext.createForQueue(
        stream.raw,
        stream.vt.residencyAdd,
        stream.vt.residencyRemove,
        stream.vt.residencyCommit,
        &g_fake_res_ledger,
    );
}

var g_fake_facts_mu: std.c.pthread_mutex_t = std.c.PTHREAD_MUTEX_INITIALIZER;
var g_fake_facts: ?*qs.DeviceFacts = null;

fn sharedFakeFacts() !*qs.DeviceFacts {
    _ = std.c.pthread_mutex_lock(&g_fake_facts_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_fake_facts_mu);
    if (g_fake_facts) |f| return f;
    var prof: qs.quickdevice.DeviceProfile = .{};
    defer prof.deinit(std.heap.c_allocator);
    try prof.setField(std.heap.c_allocator, .page_size, 16384, .host);
    try prof.setField(std.heap.c_allocator, .max_buffer_bytes, 64 * 1024 * 1024, .host);
    try prof.setField(std.heap.c_allocator, .recommended_working_set_bytes, 128 * 1024 * 1024, .host);
    const f = try qs.device_facts.initForTest(&prof);
    g_fake_facts = f;
    return f;
}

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
        try cmd.finish(pso, .{ 1, 1, 1 }, .{ 32, 1, 1 }, true, false);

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
    vt.encEnd = EventWorker.encEnd;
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
