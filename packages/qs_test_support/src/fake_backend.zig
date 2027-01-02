//! Fake backend of the residency tests: it records command buffers, residency calls and buffer releases, and can fail or delay
//! each step. The residency_hold_tests.zig files of src, packages/quickllm/src and packages/quickmlx/test use it.
//! It is its own build module, because the core tests must not import quickmlx through `root.zig`.

const std = @import("std");
const qs = @import("quicksilver");
const raw_enc = @import("raw_encoder_vtable");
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

// ── Fake Backend Harness (mandatory hook; supports manual or completion-thread firing) ───

pub const FakeCb = struct {
    queue_raw: ?*anyopaque = null,
    committed: std.atomic.Value(bool) = .init(false),
    done: std.atomic.Value(bool) = .init(false),
    waited: std.atomic.Value(bool) = .init(false),
    released: std.atomic.Value(bool) = .init(false),
    handler_fn: ?hal.CmdCompletedFn = null,
    handler_ctx: ?*anyopaque = null,
    handler_status: c_int = 0,
};

pub const FakeQueue = struct {
    alive: std.atomic.Value(bool) = .init(true),
    evictions: std.atomic.Value(u32) = .init(0),
};

pub const FakeBackend = struct {
    pub var g_fail_hook: std.atomic.Value(bool) = .init(false);
    pub var g_fail_commit: std.atomic.Value(bool) = .init(false);
    pub var g_fail_wait: std.atomic.Value(bool) = .init(false);
    pub var g_fail_alloc: std.atomic.Value(bool) = .init(false);
    pub var g_virtual_alloc: std.atomic.Value(bool) = .init(false);
    pub var g_residency_order_seq: std.atomic.Value(u32) = .init(0);
    pub var g_last_evict_seq: std.atomic.Value(u32) = .init(0);
    pub var g_last_commit_seq: std.atomic.Value(u32) = .init(0);
    pub var g_last_release_seq: std.atomic.Value(u32) = .init(0);
    pub var g_wait_delay_us: std.atomic.Value(u32) = .init(0);
    pub var g_handler_status: std.atomic.Value(c_int) = .init(0);
    pub var g_hook_calls: std.atomic.Value(u32) = .init(0);
    pub var g_buf_releases: std.atomic.Value(u32) = .init(0);
    var g_residency_adds: std.atomic.Value(u32) = .init(0);
    pub var g_residency_removes: std.atomic.Value(u32) = .init(0);
    pub var g_residency_commits: std.atomic.Value(u32) = .init(0);
    pub var g_residency_dead_touches: std.atomic.Value(u32) = .init(0);
    pub var g_tracked_queue: std.atomic.Value(?*FakeQueue) = .init(null);
    pub var g_cmd_commits: std.atomic.Value(u32) = .init(0);
    pub var g_cmd_waits: std.atomic.Value(u32) = .init(0);
    var g_cmd_releases: std.atomic.Value(u32) = .init(0);
    pub var g_last_cb: std.atomic.Value(?*FakeCb) = .init(null);
    pub var g_event_val: std.atomic.Value(u64) = .init(0);
    var g_worker_active: std.atomic.Value(bool) = .init(false);

    var w_mu: std.c.pthread_mutex_t = std.c.PTHREAD_MUTEX_INITIALIZER;
    var w_cv: std.c.pthread_cond_t = std.c.PTHREAD_COND_INITIALIZER;
    var w_stop: bool = false;
    var w_paused: bool = false;
    var w_queue: [256]*FakeCb = undefined;
    var w_head: usize = 0;
    var w_tail: usize = 0;

    pub fn reset() void {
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
        w_paused = false;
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
                while ((w_head == w_tail or w_paused) and !w_stop) {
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

    pub fn startWorker() !std.c.pthread_t {
        g_worker_active.store(true, .release);
        var th: std.c.pthread_t = undefined;
        if (pthread_create(&th, null, workerEntry, null) != 0) {
            g_worker_active.store(false, .release);
            return Error.OutOfMemory;
        }
        return th;
    }

    /// Command buffers committed from now on stay in flight until `resumeWorker` or `stopWorker`.
    pub fn pauseWorker() void {
        setPaused(true);
    }

    pub fn resumeWorker() void {
        setPaused(false);
    }

    fn setPaused(paused: bool) void {
        _ = std.c.pthread_mutex_lock(&w_mu);
        defer _ = std.c.pthread_mutex_unlock(&w_mu);
        w_paused = paused;
        _ = std.c.pthread_cond_broadcast(&w_cv);
    }

    pub fn stopWorker(th: std.c.pthread_t) void {
        _ = std.c.pthread_mutex_lock(&w_mu);
        w_stop = true;
        _ = std.c.pthread_cond_broadcast(&w_cv);
        _ = std.c.pthread_mutex_unlock(&w_mu);
        _ = pthread_join(th, null);
        g_worker_active.store(false, .release);
    }

    pub fn fireCb(cb: *FakeCb, status: c_int) void {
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
    pub fn eventSignalCpu(_: *anyopaque, v: u64) void {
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

    pub const vt_with_handler: hal.VTable = .{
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
        ._raw_enc_vt = (&RawEncVt{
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
        }).erase(),
        .cmdAddCompletedHandler = cmdAddCompletedHandler,
        .cmdCommitAsync = cmdCommitAsync,
        .cmdWait = cmdWait,
        .cmdCommitAndWait = cmdCommitAndWait,
        .cmdRelease = cmdRelease,
        .lastError = lastError,
    };
};

var g_fake_res_ledger = qs.MemoryLedger.init(std.math.maxInt(u64));

pub fn createFakeHc() !*HoldContext {
    return HoldContext.createForQueue(
        @ptrFromInt(0x2000),
        FakeBackend.vt_with_handler.residencyAdd,
        FakeBackend.vt_with_handler.residencyRemove,
        FakeBackend.vt_with_handler.residencyCommit,
        &g_fake_res_ledger,
    );
}

pub fn createQueueHc(stream: qs.Stream) !*HoldContext {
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

pub fn sharedFakeFacts() !*qs.DeviceFacts {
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

pub const StepKvTestEnv = struct {
    facts: *qs.DeviceFacts,
    ctx: qs.Context,
    vt: hal.VTable,

    pub fn initInPlace(self: *StepKvTestEnv, allocator: std.mem.Allocator) !void {
        const facts = try sharedFakeFacts();
        self.* = .{
            .facts = facts,
            .ctx = undefined,
            .vt = FakeBackend.vt_with_handler,
        };
        self.ctx = try qs.Context.initForTest(allocator, &self.vt, self.facts);
    }

    pub fn deinit(self: *StepKvTestEnv, _: std.mem.Allocator) void {
        self.ctx.deinit();
    }
};
