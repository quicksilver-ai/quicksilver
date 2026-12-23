// SPDX-License-Identifier: Apache-2.0
//! Headless and ThreadSanitizer tests for Area 4 Slice A (`ActiveStream` open-slot state machine,
//! wait table, completed-handler ordering, R2-1/R2-2/R2-3 invariants, S01/S05, and injected wait
//! failures).

const std = @import("std");
const qs = @import("quicksilver");
const hal = qs.backend;
const ext = qs.ext;
const sa = qs.mlx.slice_a_test;

const c_time = struct {
    extern "c" fn usleep(usec: u32) c_int;
    extern "c" fn pthread_create(
        thread: *std.c.pthread_t,
        attr: ?*const anyopaque,
        start_routine: *const fn (?*anyopaque) callconv(.c) ?*anyopaque,
        arg: ?*anyopaque,
    ) c_int;
    extern "c" fn pthread_join(thread: std.c.pthread_t, retval: ?*?*anyopaque) c_int;
};

fn sleepMs(ms: u32) void {
    _ = c_time.usleep(ms * 1000);
}

const FakeCmdBuf = struct {
    backend: *FakeGpuBackend = undefined,
    in_use: bool = false,
    commit_epoch: u64 = 0,
    signal_epoch: u64 = 0,
    handler_fn: ?hal.CmdCompletedFn = null,
    handler_ctx: ?*anyopaque = null,
    committed: bool = false,
    done: bool = false,
    faulted: bool = false,
    not_terminal: bool = false,
    released: bool = false,
    inject_wait_fail: bool = false,
};

const FakeGpuBackend = struct {
    mu: std.c.pthread_mutex_t = std.c.PTHREAD_MUTEX_INITIALIZER,
    cv: std.c.pthread_cond_t = std.c.PTHREAD_COND_INITIALIZER,
    event_value: std.atomic.Value(u64) = .init(0),
    auto_complete: bool = true,
    fail_next_cmd_begin: bool = false,
    fault_epoch: u64 = 0,
    not_terminal_epoch: u64 = 0,
    inject_wait_fail_epoch: u64 = 0,
    delay_signal_cpu_ms: u32 = 0,
    signal_cpu_entered: std.atomic.Value(bool) = .init(false),
    signal_cpu_done: std.atomic.Value(bool) = .init(false),

    committed_epochs: [512]u64 = @splat(0),
    committed_len: usize = 0,
    next_commit_epoch: u64 = 0,
    gpu_signal_calls: u32 = 0,
    cpu_signals: [64]u64 = @splat(0),
    cpu_signals_len: usize = 0,
    wait_calls: u32 = 0,
    last_wait_spin_ns: ?u64 = null,
    begin_calls: u32 = 0,
    residency_commit_calls: u32 = 0,
    last_residency_commit_stream: ?*anyopaque = null,
    commit_events: [32]CommitEvent = undefined,
    commit_events_len: usize = 0,

    pool: [512]FakeCmdBuf = @splat(.{}),
    next_pool: usize = 0,

    // Completion worker thread for `auto_complete` mode (Residency rev 2.7 D3 rule 5):
    // completions never run inline on the committing thread under `ActiveStream.mu`.
    worker_thread: ?std.c.pthread_t = null,
    worker_stop: bool = false,
    worker_queue: [256]*FakeCmdBuf = undefined,
    worker_head: usize = 0,
    worker_tail: usize = 0,

    const CommitEvent = enum { residency_commit, cmd_commit_async };

    fn workerEntry(arg: ?*anyopaque) callconv(.c) ?*anyopaque {
        const self: *FakeGpuBackend = @ptrCast(@alignCast(arg.?));
        self.workerMain();
        return null;
    }

    fn workerMain(self: *FakeGpuBackend) void {
        while (true) {
            var hfn: ?hal.CmdCompletedFn = null;
            var hctx: ?*anyopaque = null;
            var status: c_int = 0;
            {
                _ = std.c.pthread_mutex_lock(&self.mu);
                defer _ = std.c.pthread_mutex_unlock(&self.mu);
                while (self.worker_head == self.worker_tail and !self.worker_stop) {
                    _ = std.c.pthread_cond_wait(&self.cv, &self.mu);
                }
                if (self.worker_head < self.worker_tail) {
                    const cb = self.worker_queue[self.worker_head % self.worker_queue.len];
                    self.worker_head += 1;
                    cb.done = true;
                    status = if (cb.not_terminal)
                        hal.CMD_STATUS_NOT_TERMINAL
                    else if (cb.faulted)
                        -1
                    else
                        0;
                    if (status == 0 and cb.signal_epoch > 0) {
                        _ = self.event_value.fetchMax(cb.signal_epoch, .acq_rel);
                    }
                    hfn = cb.handler_fn;
                    hctx = cb.handler_ctx;
                    cb.handler_fn = null;
                    _ = std.c.pthread_cond_broadcast(&self.cv);
                } else if (self.worker_stop) {
                    return;
                }
            }
            if (hfn) |f| {
                f(hctx, status);
            }
        }
    }

    fn deinit(self: *FakeGpuBackend) void {
        var th: ?std.c.pthread_t = null;
        {
            _ = std.c.pthread_mutex_lock(&self.mu);
            self.worker_stop = true;
            th = self.worker_thread;
            self.worker_thread = null;
            _ = std.c.pthread_cond_broadcast(&self.cv);
            _ = std.c.pthread_mutex_unlock(&self.mu);
        }
        if (th) |t| _ = c_time.pthread_join(t, null);
        _ = std.c.pthread_cond_destroy(&self.cv);
        _ = std.c.pthread_mutex_destroy(&self.mu);
    }

    fn vtable(self: *const FakeGpuBackend) *const hal.VTable {
        _ = self;
        return &VTABLE_WITH_HANDLER;
    }

    fn stream(self: *FakeGpuBackend) ext.Stream {
        return .{ .vt = self.vtable(), .raw = @ptrCast(self) };
    }

    fn event(self: *FakeGpuBackend) ext.Event {
        return .{ .vt = self.vtable(), .raw = @ptrCast(self), .owned = false };
    }

    fn committedSlice(self: *FakeGpuBackend) []const u64 {
        _ = std.c.pthread_mutex_lock(&self.mu);
        defer _ = std.c.pthread_mutex_unlock(&self.mu);
        return self.committed_epochs[0..self.committed_len];
    }

    fn cpuSignalCount(self: *FakeGpuBackend) usize {
        _ = std.c.pthread_mutex_lock(&self.mu);
        defer _ = std.c.pthread_mutex_unlock(&self.mu);
        return self.cpu_signals_len;
    }

    fn cpuSignalAt(self: *FakeGpuBackend, idx: usize) u64 {
        _ = std.c.pthread_mutex_lock(&self.mu);
        defer _ = std.c.pthread_mutex_unlock(&self.mu);
        return self.cpu_signals[idx];
    }

    fn findBufByEpochLocked(self: *FakeGpuBackend, ep: u64) ?*FakeCmdBuf {
        var i: usize = self.next_pool;
        while (i > 0) {
            i -= 1;
            const slot = &self.pool[i % self.pool.len];
            if (slot.in_use and slot.committed and slot.commit_epoch == ep) return slot;
        }
        return null;
    }

    /// Simulates the GPU event signal for `ep` without running its completion handler yet.
    fn signalGpuEvent(self: *FakeGpuBackend, ep: u64) void {
        _ = self.event_value.fetchMax(ep, .acq_rel);
    }

    /// Runs the installed completion handler for `ep` (outside `self.mu`, matching Metal's callback queue).
    fn runHandler(self: *FakeGpuBackend, ep: u64, ok: bool) void {
        var hfn: ?hal.CmdCompletedFn = null;
        var hctx: ?*anyopaque = null;
        {
            _ = std.c.pthread_mutex_lock(&self.mu);
            defer _ = std.c.pthread_mutex_unlock(&self.mu);
            if (self.findBufByEpochLocked(ep)) |cb| {
                cb.done = true;
                cb.faulted = !ok;
                hfn = cb.handler_fn;
                hctx = cb.handler_ctx;
                cb.handler_fn = null;
                _ = std.c.pthread_cond_broadcast(&self.cv);
            }
        }
        if (hfn) |f| {
            f(hctx, if (ok) 0 else -1);
        }
    }

    /// Completes epoch `ep` end-to-end: signals GPU event iff `ok`, wakes any `cmdWait` waiter,
    /// and invokes the installed completion handler (if any).
    fn finishEpoch(self: *FakeGpuBackend, ep: u64, ok: bool) void {
        var hfn: ?hal.CmdCompletedFn = null;
        var hctx: ?*anyopaque = null;
        {
            _ = std.c.pthread_mutex_lock(&self.mu);
            defer _ = std.c.pthread_mutex_unlock(&self.mu);
            if (self.findBufByEpochLocked(ep)) |cb| {
                cb.done = true;
                cb.faulted = !ok;
                if (ok) {
                    _ = self.event_value.fetchMax(ep, .acq_rel);
                }
                hfn = cb.handler_fn;
                hctx = cb.handler_ctx;
                cb.handler_fn = null;
                _ = std.c.pthread_cond_broadcast(&self.cv);
            }
        }
        if (hfn) |f| {
            f(hctx, if (ok) 0 else -1);
        }
    }

    /// Completes any still-pending manual-mode command buffers so `ActiveStream.deinit()` never
    /// blocks during error unwinding (e.g. if an assertion fails mid-test or under mutation testing).
    fn finishAllPending(self: *FakeGpuBackend) void {
        while (true) {
            var hfn: ?hal.CmdCompletedFn = null;
            var hctx: ?*anyopaque = null;
            var ok: bool = true;
            var found = false;
            {
                _ = std.c.pthread_mutex_lock(&self.mu);
                defer _ = std.c.pthread_mutex_unlock(&self.mu);
                const limit = @min(self.next_pool, self.pool.len);
                for (self.pool[0..limit]) |*cb| {
                    if (cb.in_use and cb.committed and (!cb.done or cb.handler_fn != null)) {
                        cb.done = true;
                        ok = !cb.faulted;
                        if (ok and cb.signal_epoch > 0) {
                            _ = self.event_value.fetchMax(cb.signal_epoch, .acq_rel);
                        }
                        hfn = cb.handler_fn;
                        hctx = cb.handler_ctx;
                        cb.handler_fn = null;
                        found = true;
                        _ = std.c.pthread_cond_broadcast(&self.cv);
                        break;
                    }
                }
            }
            if (hfn) |f| {
                f(hctx, if (ok) 0 else -1);
            }
            if (!found) break;
        }
    }

    fn deviceInitDefault(_: hal.BackendConfig, _: *hal.DeviceInfo) ext.Error!*anyopaque {
        return ext.Error.UnsupportedOperation;
    }
    fn deviceRelease(_: *anyopaque) void {}
    fn streamCreate(_: *anyopaque) ext.Error!*anyopaque {
        return ext.Error.UnsupportedOperation;
    }
    fn streamRelease(_: *anyopaque) void {}
    fn bufferAlloc(_: *anyopaque, _: usize, _: hal.MemoryDomain) ext.Error!hal.RawBuffer {
        return ext.Error.UnsupportedOperation;
    }
    fn bufferWrapHostNoCopy(_: *anyopaque, _: *anyopaque, _: usize) ext.Error!*anyopaque {
        return ext.Error.UnsupportedOperation;
    }
    fn bufferRetain(buf: *anyopaque) ?*anyopaque {
        return buf;
    }
    fn bufferRelease(_: *anyopaque) void {}
    fn copyH2D(_: *anyopaque, _: *anyopaque, _: ?[*]u8, _: usize, _: usize, _: []const u8) ext.Error!void {
        return ext.Error.UnsupportedOperation;
    }
    fn copyD2H(_: *anyopaque, _: []u8, _: *anyopaque, _: ?[*]const u8, _: usize, _: usize) ext.Error!void {
        return ext.Error.UnsupportedOperation;
    }
    fn kernelCompile(_: *anyopaque, _: hal.KernelLanguage, _: []const u8, _: [:0]const u8, _: ext.types.MathMode) ext.Error!hal.CompiledKernel {
        return ext.Error.UnsupportedOperation;
    }
    fn kernelRelease(_: *anyopaque) void {}
    fn eventCreate(dev: *anyopaque) ext.Error!*anyopaque {
        return dev;
    }
    fn eventRelease(_: *anyopaque) void {}

    fn eventValue(ev: *anyopaque) u64 {
        const self: *FakeGpuBackend = @ptrCast(@alignCast(ev));
        return self.event_value.load(.acquire);
    }

    fn eventSignalCpu(ev: *anyopaque, value: u64) void {
        const self: *FakeGpuBackend = @ptrCast(@alignCast(ev));
        _ = self.event_value.fetchMax(value, .acq_rel);
        {
            _ = std.c.pthread_mutex_lock(&self.mu);
            defer _ = std.c.pthread_mutex_unlock(&self.mu);
            if (self.cpu_signals_len < self.cpu_signals.len) {
                self.cpu_signals[self.cpu_signals_len] = value;
                self.cpu_signals_len += 1;
            }
        }
        if (self.delay_signal_cpu_ms > 0) {
            self.signal_cpu_entered.store(true, .release);
            sleepMs(self.delay_signal_cpu_ms);
            self.signal_cpu_done.store(true, .release);
        }
    }

    fn cmdBegin(stream_raw: *anyopaque, _: bool) ext.Error!*anyopaque {
        const self: *FakeGpuBackend = @ptrCast(@alignCast(stream_raw));
        _ = std.c.pthread_mutex_lock(&self.mu);
        defer _ = std.c.pthread_mutex_unlock(&self.mu);
        self.begin_calls += 1;
        if (self.fail_next_cmd_begin) {
            self.fail_next_cmd_begin = false;
            return ext.Error.CommandBufferBeginFailed;
        }
        const idx = self.next_pool % self.pool.len;
        self.next_pool += 1;
        const slot = &self.pool[idx];
        slot.* = .{
            .backend = self,
            .in_use = true,
        };
        return @ptrCast(slot);
    }

    fn cmdWaitEvent(_: *anyopaque, _: *anyopaque, _: u64) ext.Error!void {}

    fn cmdSignalEvent(cmd: *anyopaque, _: *anyopaque, value: u64) ext.Error!void {
        const cb: *FakeCmdBuf = @ptrCast(@alignCast(cmd));
        const self = cb.backend;
        _ = std.c.pthread_mutex_lock(&self.mu);
        defer _ = std.c.pthread_mutex_unlock(&self.mu);
        self.gpu_signal_calls += 1;
        cb.signal_epoch = value;
    }

    fn cmdBeginCompute(cmd: *anyopaque) ext.Error!*anyopaque {
        return cmd;
    }
    fn cmdBeginComputeConcurrent(cmd: *anyopaque) ext.Error!*anyopaque {
        return cmd;
    }
    fn encSetKernel(_: *anyopaque, _: *anyopaque) void {}
    fn encSetBuffer(_: *anyopaque, _: *anyopaque, _: usize, _: u32) void {}
    fn encSetBytes(_: *anyopaque, _: *const anyopaque, _: usize, _: u32) void {}
    fn encSetSharedMem(_: *anyopaque, _: usize, _: u32) void {}
    fn encBarrier(_: *anyopaque) void {}
    fn encLaunchBlocks(_: *anyopaque, _: [3]u32, _: [3]u32) void {}
    fn encLaunchThreads(_: *anyopaque, _: [3]u32, _: [3]u32) void {}
    fn encEnd(_: *anyopaque) void {}

    fn cmdAddCompletedHandler(cmd: *anyopaque, fn_ptr: hal.CmdCompletedFn, ctx: ?*anyopaque) ext.Error!void {
        const cb: *FakeCmdBuf = @ptrCast(@alignCast(cmd));
        const self = cb.backend;
        _ = std.c.pthread_mutex_lock(&self.mu);
        defer _ = std.c.pthread_mutex_unlock(&self.mu);
        cb.handler_fn = fn_ptr;
        cb.handler_ctx = ctx;
    }

    fn cmdCommitAsync(cmd: *anyopaque) ext.Error!void {
        const cb: *FakeCmdBuf = @ptrCast(@alignCast(cmd));
        const self = cb.backend;
        _ = std.c.pthread_mutex_lock(&self.mu);
        defer _ = std.c.pthread_mutex_unlock(&self.mu);
        cb.committed = true;
        self.next_commit_epoch += 1;
        const ep = if (cb.signal_epoch != 0) cb.signal_epoch else self.next_commit_epoch;
        cb.commit_epoch = ep;
        cb.faulted = (self.fault_epoch != 0 and self.fault_epoch == ep);
        cb.not_terminal = (self.not_terminal_epoch != 0 and self.not_terminal_epoch == ep);
        cb.inject_wait_fail = (self.inject_wait_fail_epoch != 0 and self.inject_wait_fail_epoch == ep);
        if (self.committed_len < self.committed_epochs.len) {
            self.committed_epochs[self.committed_len] = ep;
            self.committed_len += 1;
        }
        if (self.commit_events_len < self.commit_events.len) {
            self.commit_events[self.commit_events_len] = .cmd_commit_async;
            self.commit_events_len += 1;
        }
        if (self.auto_complete) {
            if (self.worker_thread == null) {
                self.worker_stop = false;
                var th: std.c.pthread_t = undefined;
                if (c_time.pthread_create(&th, null, workerEntry, @ptrCast(self)) != 0) {
                    return ext.Error.CommandBufferCommitFailed;
                }
                self.worker_thread = th;
            }
            while (self.worker_tail - self.worker_head >= self.worker_queue.len) {
                _ = std.c.pthread_cond_wait(&self.cv, &self.mu);
            }
            self.worker_queue[self.worker_tail % self.worker_queue.len] = cb;
            self.worker_tail += 1;
            _ = std.c.pthread_cond_broadcast(&self.cv);
        }
    }

    fn cmdWait(cmd: *anyopaque, spin_ns: u64) ext.Error!hal.Timing {
        const cb: *FakeCmdBuf = @ptrCast(@alignCast(cmd));
        const self = cb.backend;
        _ = std.c.pthread_mutex_lock(&self.mu);
        defer _ = std.c.pthread_mutex_unlock(&self.mu);
        self.wait_calls += 1;
        self.last_wait_spin_ns = spin_ns;
        if (cb.inject_wait_fail) {
            // Simulate a backend wait error while the GPU CB is STILL running (handler pending).
            return ext.Error.CommandBufferExecutionFailed;
        }
        while (!cb.done) {
            _ = std.c.pthread_cond_wait(&self.cv, &self.mu);
        }
        if (cb.faulted or cb.not_terminal) return ext.Error.CommandBufferExecutionFailed;
        return .{};
    }

    fn cmdCommitAndWait(cmd: *anyopaque, spin_ns: u64) ext.Error!hal.Timing {
        try cmdCommitAsync(cmd);
        return cmdWait(cmd, spin_ns);
    }

    fn cmdRelease(cmd: *anyopaque) void {
        const cb: *FakeCmdBuf = @ptrCast(@alignCast(cmd));
        const self = cb.backend;
        _ = std.c.pthread_mutex_lock(&self.mu);
        defer _ = std.c.pthread_mutex_unlock(&self.mu);
        cb.released = true;
    }

    fn lastError() []const u8 {
        return "fake gpu error";
    }

    fn resAdd(_: *anyopaque, _: *anyopaque) void {}
    fn resRemove(_: *anyopaque, _: *anyopaque) void {}
    fn resCommit(stream_raw: *anyopaque) void {
        const self: *FakeGpuBackend = @ptrCast(@alignCast(stream_raw));
        _ = std.c.pthread_mutex_lock(&self.mu);
        defer _ = std.c.pthread_mutex_unlock(&self.mu);
        self.residency_commit_calls += 1;
        self.last_residency_commit_stream = stream_raw;
        if (self.commit_events_len < self.commit_events.len) {
            self.commit_events[self.commit_events_len] = .residency_commit;
            self.commit_events_len += 1;
        }
    }

    const VTABLE_WITH_HANDLER: hal.VTable = .{
        .kind = .metal,
        .deviceInitDefault = deviceInitDefault,
        .deviceRelease = deviceRelease,
        .deviceArchName = null,
        .streamCreate = streamCreate,
        .streamRelease = streamRelease,
        .residencyAdd = null,
        .residencyRemove = null,
        .residencyCommit = null,
        .bufferAlloc = bufferAlloc,
        .bufferWrapHostNoCopy = bufferWrapHostNoCopy,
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
        .cmdBeginComputeConcurrent = cmdBeginComputeConcurrent,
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
    const VTABLE_RESIDENCY_CUDA: hal.VTable = blk: {
        var vt = VTABLE_WITH_HANDLER;
        vt.kind = .cuda;
        vt.residencyAdd = resAdd;
        vt.residencyRemove = resRemove;
        vt.residencyCommit = resCommit;
        break :blk vt;
    };

    const VTABLE_RESIDENCY_METAL: hal.VTable = blk: {
        var vt = VTABLE_RESIDENCY_CUDA;
        vt.kind = .metal;
        break :blk vt;
    };

    const VTABLE_PARTIAL_RESIDENCY: hal.VTable = blk: {
        var vt = VTABLE_RESIDENCY_CUDA;
        vt.residencyRemove = null;
        break :blk vt;
    };
};

// ── Test 1: Pure open-slot state table + F05 / F07 / F13 ────────────────────

test "slice A: open-slot state table covers every (state, event) transition and F05/F07/F13" {
    // F05, F07, F13 single-owner facts.
    try std.testing.expectEqual(@as(u32, 1024), ext.types.DEFAULT_MAX_THREADGROUP_THREADS);
    try std.testing.expectEqual(@as(u64, 0), sa.EPOCH_NONE_VAL);
    try std.testing.expectEqual(std.math.maxInt(u64), sa.EPOCH_UNBOUNDED_VAL);
    try std.testing.expect(sa.barrierTracking(true));
    try std.testing.expect(!sa.barrierTracking(false));

    var fake: FakeGpuBackend = .{ .auto_complete = true };
    defer fake.deinit();
    var st: sa.EpochStream = undefined;
    try sa.initInPlace(&st, fake.stream(), fake.event());
    defer sa.deinit(&st);
    defer fake.finishAllPending();

    // State: .none
    try std.testing.expectEqual(.none, sa.openTag(&st));
    try std.testing.expectEqual(@as(u64, 0), sa.currentOpenEpoch(&st));
    // flushAsync on .none -> no-op.
    try sa.flushAsync(&st);
    try std.testing.expectEqual(@as(usize, 0), fake.committedSlice().len);
    // commitExternal / abortExternal / flushInSession on .none -> refused.
    try std.testing.expectError(ext.Error.UnsupportedOperation, sa.commitExternal(&st, 1, false));
    try std.testing.expectError(ext.Error.UnsupportedOperation, sa.abortExternal(&st, 1));
    try std.testing.expectError(ext.Error.UnsupportedOperation, sa.flushInSession(&st, 1));

    // .none + openEager -> .eager(1).
    const e1 = try sa.openEager(&st);
    try std.testing.expectEqual(@as(u64, 1), e1);
    try std.testing.expectEqual(.eager, sa.openTag(&st));
    // .eager(1) + openEager -> stays .eager(1).
    try std.testing.expectEqual(@as(u64, 1), try sa.openEager(&st));
    // .eager(1) + commitExternal / abortExternal / flushInSession -> refused.
    try std.testing.expectError(ext.Error.UnsupportedOperation, sa.commitExternal(&st, 1, false));
    try std.testing.expectError(ext.Error.UnsupportedOperation, sa.abortExternal(&st, 1));
    try std.testing.expectError(ext.Error.UnsupportedOperation, sa.flushInSession(&st, 1));
    // .eager(1) + flushAsync -> commits 1, transitions to .none.
    try sa.flushAsync(&st);
    try std.testing.expectEqual(.none, sa.openTag(&st));
    try std.testing.expectEqual(@as(u64, 1), sa.submittedEpoch(&st));

    // .eager(2) + openExternal(.session) -> flushes 2, opens .external(3).
    try std.testing.expectEqual(@as(u64, 2), try sa.openEager(&st));
    const ext3 = try sa.openExternal(&st, .session, 2);
    try std.testing.expectEqual(@as(u64, 3), ext3.epoch);
    try std.testing.expectEqual(.external, sa.openTag(&st));
    try std.testing.expectEqual(@as(u64, 2), sa.submittedEpoch(&st));

    // .external(3, me) + openEager -> stays .external(3) (same thread encodes into session).
    try std.testing.expectEqual(@as(u64, 3), try sa.openEager(&st));
    // .external(3, me) + openExternal(.session or .replay) -> S02 refused UnsupportedOperation.
    try std.testing.expectError(ext.Error.UnsupportedOperation, sa.openExternal(&st, .session, 0));
    try std.testing.expectError(ext.Error.UnsupportedOperation, sa.openExternal(&st, .replay, 0));
    // .external(3, me) + flushAsync -> no-op (external slot stays open).
    try sa.flushAsync(&st);
    try std.testing.expectEqual(.external, sa.openTag(&st));
    try std.testing.expectEqual(@as(u64, 3), sa.currentOpenEpoch(&st));
    // Wrong token refused on commitExternal / abortExternal / flushInSession.
    try std.testing.expectError(ext.Error.UnsupportedOperation, sa.commitExternal(&st, ext3.token + 99, false));
    try std.testing.expectError(ext.Error.UnsupportedOperation, sa.abortExternal(&st, ext3.token + 99));
    try std.testing.expectError(ext.Error.UnsupportedOperation, sa.flushInSession(&st, ext3.token + 99));

    // earlyKick on .external(3, me): below threshold -> no-op; at threshold -> commits 3, opens 4 under SAME token.
    sa.recordSessionDispatch(&st, 1);
    try sa.maybeEarlyKick(&st, ext3.token);
    try std.testing.expectEqual(@as(u64, 3), sa.currentOpenEpoch(&st));
    sa.recordSessionDispatch(&st, 1);
    try sa.maybeEarlyKick(&st, ext3.token);
    try std.testing.expectEqual(@as(u64, 4), sa.currentOpenEpoch(&st));
    try std.testing.expectEqual(@as(u64, 3), sa.submittedEpoch(&st));

    // flushInSession on .external(4, me) -> commits 4, waits, opens 5 under SAME token.
    try sa.flushInSession(&st, ext3.token);
    try std.testing.expectEqual(@as(u64, 5), sa.currentOpenEpoch(&st));
    try std.testing.expect(sa.isSucceeded(&st, 4));

    // commitExternal on .external(5, me) -> commits 5, transitions to .none.
    const committed_ep = try sa.commitExternal(&st, ext3.token, true);
    try std.testing.expectEqual(@as(u64, 5), committed_ep);
    try std.testing.expectEqual(.none, sa.openTag(&st));
    try std.testing.expect(sa.isSucceeded(&st, 5));

    // .none + openExternal(.replay) -> .external(6), then abortExternal -> failed(6), .none.
    const rep6 = try sa.openExternal(&st, .replay, 0);
    try std.testing.expectEqual(@as(u64, 6), rep6.epoch);
    try sa.abortExternal(&st, rep6.token);
    sa.waitForEpochTerminal(&st, 6);
    try std.testing.expectEqual(.none, sa.openTag(&st));
    try std.testing.expect(sa.isFailed(&st, 6));
    try std.testing.expect(sa.isTerminal(&st, 6));
    try std.testing.expect(!sa.isSucceeded(&st, 6));

    // Strict ascending commit order [1, 2, 3, 4, 5, 6].
    try std.testing.expectEqualSlices(u64, &.{ 1, 2, 3, 4, 5, 6 }, fake.committedSlice());
}

// ── Test 2: Pure wait table over every (target state, caller) row ───────────

test "slice A: wait table covers every (target state, caller) row" {
    var fake: FakeGpuBackend = .{ .auto_complete = false };
    defer fake.deinit();
    var st: sa.EpochStream = undefined;
    try sa.initInPlace(&st, fake.stream(), fake.event());
    defer sa.deinit(&st);
    defer fake.finishAllPending();

    // Row 1: already terminal (epoch 0 and completed epoch 1).
    try std.testing.expect(sa.isTerminal(&st, 0));
    try sa.waitForEpoch(&st, 0);
    sa.waitForEpochTerminal(&st, 0);
    sa.waitForCommittedEpoch(&st, 0);

    // Row 2: committed, not terminal -> non-blocking says false; blocking waits until GPU completes.
    const e1 = try sa.openEager(&st);
    try std.testing.expectEqual(@as(u64, 1), e1);
    try sa.flushAsync(&st);
    try std.testing.expect(!sa.isTerminal(&st, 1));
    try std.testing.expect(!sa.isSucceeded(&st, 1));

    var committed_waiter_done = std.atomic.Value(bool).init(false);
    const WaitCommittedCtx = struct {
        st: *sa.EpochStream,
        done: *std.atomic.Value(bool),
        fn run(ctx: @This()) void {
            sa.waitForCommittedEpoch(ctx.st, 1);
            ctx.done.store(true, .release);
        }
    };
    const t_commit = try std.Thread.spawn(.{}, WaitCommittedCtx.run, .{WaitCommittedCtx{ .st = &st, .done = &committed_waiter_done }});
    sleepMs(15);
    try std.testing.expect(!committed_waiter_done.load(.acquire));
    fake.finishEpoch(1, true);
    t_commit.join();
    try std.testing.expect(committed_waiter_done.load(.acquire));
    try std.testing.expect(sa.isTerminal(&st, 1));
    try std.testing.expect(sa.isSucceeded(&st, 1));

    // Row 3: open eager(2) -> waitForCommittedEpoch does NOT flush; waitForEpochTerminal DOES flush & wait.
    const e2 = try sa.openEager(&st);
    try std.testing.expectEqual(@as(u64, 2), e2);
    sa.waitForCommittedEpoch(&st, 2);
    try std.testing.expectEqual(.eager, sa.openTag(&st));
    try std.testing.expectEqual(@as(u64, 1), sa.submittedEpoch(&st));

    const AutoFinisher = struct {
        fake: *FakeGpuBackend,
        ep: u64,
        fn run(ctx: @This()) void {
            sleepMs(15);
            ctx.fake.finishEpoch(ctx.ep, true);
        }
    };
    const t_fin2 = try std.Thread.spawn(.{}, AutoFinisher.run, .{AutoFinisher{ .fake = &fake, .ep = 2 }});
    try sa.waitForEpoch(&st, 2);
    t_fin2.join();
    try std.testing.expectEqual(.none, sa.openTag(&st));
    try std.testing.expect(sa.isSucceeded(&st, 2));
    // An MLX operation's command buffer blocks at once (#1244).
    try std.testing.expectEqual(@as(?u64, 0), fake.last_wait_spin_ns);

    // Row 4: open external(3, me) by same thread -> waitForEpoch(3) triggers flushInSession (opens 4).
    const ext3 = try sa.openExternal(&st, .session, 0);
    try std.testing.expectEqual(@as(u64, 3), ext3.epoch);
    const t_fin3 = try std.Thread.spawn(.{}, AutoFinisher.run, .{AutoFinisher{ .fake = &fake, .ep = 3 }});
    try sa.waitForEpoch(&st, 3);
    t_fin3.join();
    try std.testing.expect(sa.isSucceeded(&st, 3));
    // A native session on the same stream keeps the bounded spin.
    try std.testing.expectEqual(@as(?u64, ext.CommandBuffer.DEFAULT_WAIT_SPIN_NS), fake.last_wait_spin_ns);
    try std.testing.expectEqual(.external, sa.openTag(&st));
    try std.testing.expectEqual(@as(u64, 4), sa.currentOpenEpoch(&st));

    // Row 5: open external(4, me) waited on by ANOTHER thread -> blocks on open_cv until commit + completion.
    var other_done = std.atomic.Value(bool).init(false);
    const OtherWaitCtx = struct {
        st: *sa.EpochStream,
        done: *std.atomic.Value(bool),
        fn run(ctx: @This()) void {
            sa.waitForEpochTerminal(ctx.st, 4);
            ctx.done.store(true, .release);
        }
    };
    const t_other = try std.Thread.spawn(.{}, OtherWaitCtx.run, .{OtherWaitCtx{ .st = &st, .done = &other_done }});
    sleepMs(15);
    try std.testing.expect(!other_done.load(.acquire));
    _ = try sa.commitExternal(&st, ext3.token, false);
    sleepMs(15);
    try std.testing.expect(!other_done.load(.acquire));
    fake.finishEpoch(4, true);
    t_other.join();
    try std.testing.expect(other_done.load(.acquire));
}

// ── Test 3: Async fault via completed handler (sticky D2) ───────────────────

test "slice A: async fault via completed handler keeps failed epoch sticky while later epoch succeeds" {
    var fake: FakeGpuBackend = .{ .auto_complete = false };
    defer fake.deinit();
    var st: sa.EpochStream = undefined;
    try sa.initInPlace(&st, fake.stream(), fake.event());
    defer sa.deinit(&st);
    defer fake.finishAllPending();

    // Commit ep 1 (ok), ep 2 (fault), ep 3 (ok).
    _ = try sa.openEager(&st);
    try sa.flushAsync(&st);
    _ = try sa.openEager(&st);
    try sa.flushAsync(&st);
    _ = try sa.openEager(&st);
    try sa.flushAsync(&st);

    fake.finishEpoch(1, true);
    fake.finishEpoch(2, false);
    fake.finishEpoch(3, true);

    try std.testing.expect(sa.isTerminal(&st, 1));
    try std.testing.expect(sa.isTerminal(&st, 2));
    try std.testing.expect(sa.isTerminal(&st, 3));
    try std.testing.expect(sa.isSucceeded(&st, 1));
    try std.testing.expect(!sa.isSucceeded(&st, 2));
    try std.testing.expect(sa.isFailed(&st, 2));
    try std.testing.expect(sa.isSucceeded(&st, 3));

    // Host read of ep 2 fails every time (D2 sticky); ep 1 and ep 3 succeed.
    try sa.waitForEpoch(&st, 1);
    try std.testing.expectError(ext.Error.CommandBufferExecutionFailed, sa.waitForEpoch(&st, 2));
    try std.testing.expectError(ext.Error.CommandBufferExecutionFailed, sa.waitForEpoch(&st, 2));
    try sa.waitForEpoch(&st, 3);

    // First sync covering ep 2 returns error; next healthy sync after ep 4 succeeds.
    try std.testing.expectError(ext.Error.CommandBufferExecutionFailed, sa.sync(&st));
    fake.auto_complete = true;
    _ = try sa.openEager(&st);
    try sa.sync(&st);
    // Ep 2 remains permanently failed for any array still referencing ep 2.
    try std.testing.expectError(ext.Error.CommandBufferExecutionFailed, sa.waitForEpoch(&st, 2));
}

// ── Test 4: S05 busy 128-slot ring does not drop new CB on old fault ────────

test "slice A: S05 busy 128-slot ring records faulted old epoch without dropping new command buffer" {
    var fake: FakeGpuBackend = .{ .auto_complete = false, .fault_epoch = 1 };
    defer fake.deinit();
    var st: sa.EpochStream = undefined;
    try sa.initInPlace(&st, fake.stream(), fake.event());
    defer sa.deinit(&st);
    defer fake.finishAllPending();

    // Fill all 128 ring slots (epochs 1..128) while keeping epoch 1 uncompleted so slot 1
    // (`1 & 127`) stays busy when epoch 129 wraps around. Complete epochs 2..128 as they are
    // submitted so `inflight_handlers` stays <= 2 (within `HoldContext.MAX_INFLIGHT_CBS = 10`)
    // while `handled_through` remains pinned at 0 behind uncompleted epoch 1.
    var ep: u64 = 1;
    while (ep <= sa.RING_LEN) : (ep += 1) {
        const opened = try sa.openEager(&st);
        try std.testing.expectEqual(ep, opened);
        try sa.flushAsync(&st);
        if (ep >= 2) {
            fake.finishEpoch(ep, true);
        }
    }

    // Complete ep 1 with FAULT right before ep 129 reuses slot 1 (129 & 127 == 1).
    const Finish1 = struct {
        fake: *FakeGpuBackend,
        fn run(ctx: @This()) void {
            sleepMs(10);
            ctx.fake.finishEpoch(1, false);
        }
    };
    const t1 = try std.Thread.spawn(.{}, Finish1.run, .{Finish1{ .fake = &fake }});

    // Open & flush ep 129: drains busy slot 1 (faulted ep 1) and MUST commit ep 129.
    const e129 = try sa.openEager(&st);
    try std.testing.expectEqual(@as(u64, sa.RING_LEN + 1), e129);
    try sa.flushAsync(&st);
    t1.join();

    try std.testing.expect(sa.isFailed(&st, 1));
    try std.testing.expectEqual(@as(u64, sa.RING_LEN + 1), sa.submittedEpoch(&st));

    // Complete ep 129 cleanly and verify ep 1 remains permanently failed.
    fake.finishEpoch(sa.RING_LEN + 1, true);
    try sa.waitForEpoch(&st, sa.RING_LEN + 1);
    try std.testing.expectError(ext.Error.CommandBufferExecutionFailed, sa.waitForEpoch(&st, 1));
}

// ── Test 5 (Residency rev 2.7 D3 Test 3a): 10,000 eager CBs through ring, 0 leaked slots ──

test "slice A (D3 3a): 10,000 eager CBs through ring via completion thread leak zero state slots" {
    const slots_before = qs.encoder.cmdStatesLiveCountForTest();

    var fake: FakeGpuBackend = .{ .auto_complete = true };
    defer fake.deinit();
    const s = fake.stream();
    var test_led = qs.MemoryLedger.init(std.math.maxInt(u64));
    defer test_led.deinit();
    const hc = try qs.HoldContext.createForQueue(s.raw, s.vt.residencyAdd, s.vt.residencyRemove, s.vt.residencyCommit, &test_led);
    defer hc.destroy();
    var st: sa.EpochStream = undefined;
    try sa.initInPlaceWithHoldContext(&st, s, fake.event(), hc);
    defer sa.deinit(&st);

    const n_cbs: u64 = 10_000;
    for (0..n_cbs) |_| {
        _ = try sa.openEager(&st);
        try sa.flushAsync(&st);
    }
    try sa.sync(&st);
    hc.waitForInflightHandlers();

    try std.testing.expectEqual(n_cbs, sa.submittedEpoch(&st));
    try std.testing.expectEqual(n_cbs, sa.handledThrough(&st));
    try std.testing.expectEqual(@as(u32, 0), hc.inflightHandlers());
    try std.testing.expectEqual(slots_before, qs.encoder.cmdStatesLiveCountForTest());
}

// ── Test 6: Cross-thread release holds memory until holder commits & completes

test "slice A: cross-thread release waits until external holder commits and epoch is terminal" {
    var fake: FakeGpuBackend = .{ .auto_complete = false };
    defer fake.deinit();
    var st: sa.EpochStream = undefined;
    try sa.initInPlace(&st, fake.stream(), fake.event());
    defer sa.deinit(&st);
    defer fake.finishAllPending();

    const ext1 = try sa.openExternal(&st, .session, 0);
    try std.testing.expectEqual(@as(u64, 1), ext1.epoch);

    // Simulate Thread B releasing an array read by Thread A's open session (epoch 1).
    var slot_reused = std.atomic.Value(bool).init(false);
    const ReleaseCtx = struct {
        st: *sa.EpochStream,
        ep: u64,
        reused: *std.atomic.Value(bool),
        fn run(ctx: @This()) void {
            sa.waitForEpochTerminal(ctx.st, ctx.ep);
            ctx.reused.store(true, .release);
        }
    };
    const t_rel = try std.Thread.spawn(.{}, ReleaseCtx.run, .{ReleaseCtx{ .st = &st, .ep = 1, .reused = &slot_reused }});

    // While Thread A still holds the external session, memory MUST NOT be reused.
    sleepMs(20);
    try std.testing.expect(!slot_reused.load(.acquire));

    // Thread A commits async (GPU still executing ep 1): memory MUST STILL NOT be reused.
    _ = try sa.commitExternal(&st, ext1.token, false);
    sleepMs(20);
    try std.testing.expect(!slot_reused.load(.acquire));

    // GPU finishes ep 1 -> Thread B unblocks and can safely reuse memory.
    fake.finishEpoch(1, true);
    t_rel.join();
    try std.testing.expect(slot_reused.load(.acquire));
}

// ── Test 7: S01 with test-only pause hook between flush and external open ───

const S01HookState = struct {
    var entered = std.atomic.Value(bool).init(false);
    fn hook(_: u8) void {
        entered.store(true, .release);
        // Hold across the former flush-to-open window so any unlocked thread would race in.
        sleepMs(25);
    }
};

test "slice A: S01 flush-to-open atomicity with test-only pause hook preserves strict epoch order and D1" {
    var fake: FakeGpuBackend = .{ .auto_complete = true };
    defer fake.deinit();
    var st: sa.EpochStream = undefined;
    try sa.initInPlace(&st, fake.stream(), fake.event());
    defer sa.deinit(&st);
    defer fake.finishAllPending();

    S01HookState.entered.store(false, .release);
    sa.setAfterFlushHook(S01HookState.hook);
    defer sa.setAfterFlushHook(null);

    // Open eager ep 1.
    try std.testing.expectEqual(@as(u64, 1), try sa.openEager(&st));

    // Thread B waits for the pause hook to fire right after ep 1 flushes, then tries to openEager.
    var b_epoch = std.atomic.Value(u64).init(0);
    var b_done = std.atomic.Value(bool).init(false);
    const RacerCtx = struct {
        st: *sa.EpochStream,
        out_ep: *std.atomic.Value(u64),
        done: *std.atomic.Value(bool),
        fn run(ctx: @This()) void {
            while (!S01HookState.entered.load(.acquire)) {
                sleepMs(1);
            }
            const ep = sa.openEager(ctx.st) catch 0;
            ctx.out_ep.store(ep, .release);
            ctx.done.store(true, .release);
        }
    };
    const t_b = try std.Thread.spawn(.{}, RacerCtx.run, .{RacerCtx{ .st = &st, .out_ep = &b_epoch, .done = &b_done }});

    // Thread A calls openExternal: flushes ep 1, pauses in hook, and MUST claim ep 2 atomically.
    const ext2 = try sa.openExternal(&st, .session, 0);
    try std.testing.expect(S01HookState.entered.load(.acquire));
    try std.testing.expectEqual(@as(u64, 2), ext2.epoch);

    // D1: while Thread A holds external ep 2, Thread B MUST still be blocked.
    sleepMs(15);
    try std.testing.expect(!b_done.load(.acquire));

    // Thread A commits ep 2 -> Thread B unblocks and gets ep 3.
    _ = try sa.commitExternal(&st, ext2.token, true);
    t_b.join();
    try std.testing.expect(b_done.load(.acquire));
    try std.testing.expectEqual(@as(u64, 3), b_epoch.load(.acquire));

    try sa.flushAsync(&st);
    try std.testing.expectEqualSlices(u64, &.{ 1, 2, 3 }, fake.committedSlice());
}

// ── Test 8: 5a abort while e-1 runs (signal-only CB and fallback) ───────────

test "slice A: 5a abort while e-1 runs never makes e-1 look terminal early (R2-1)" {
    // Part A: normal signal-only CB abort while e-1 is running on GPU.
    {
        var fake: FakeGpuBackend = .{ .auto_complete = false };
        defer fake.deinit();
        var st: sa.EpochStream = undefined;
        try sa.initInPlace(&st, fake.stream(), fake.event());
        defer sa.deinit(&st);

        // Start long-running ep 1.
        _ = try sa.openEager(&st);
        try sa.flushAsync(&st);
        try std.testing.expect(!sa.isTerminal(&st, 1));

        // Open external ep 2 and abort while ep 1 is still running.
        const ext2 = try sa.openExternal(&st, .session, 0);
        try std.testing.expectEqual(@as(u64, 2), ext2.epoch);
        try sa.abortExternal(&st, ext2.token);

        // R2-1: abort committed a queue-ordered signal-only CB for ep 2; ep 1 MUST NOT be terminal yet.
        try std.testing.expect(sa.isFailed(&st, 2));
        try std.testing.expect(!sa.isTerminal(&st, 1));
        try std.testing.expect(!sa.isTerminal(&st, 2));
        try std.testing.expectEqual(@as(usize, 0), fake.cpuSignalCount());

        // Complete ep 1, then ep 2's signal-only CB.
        fake.finishEpoch(1, true);
        try std.testing.expect(sa.isTerminal(&st, 1));
        try std.testing.expect(sa.isSucceeded(&st, 1));
        try std.testing.expect(!sa.isTerminal(&st, 2));

        fake.finishEpoch(2, true);
        try std.testing.expect(sa.isTerminal(&st, 2));
        try std.testing.expect(sa.isFailed(&st, 2));
        try std.testing.expect(!sa.isSucceeded(&st, 2));
    }

    // Part B: cmdBegin fails for signal-only CB -> fallback MUST wait for ep 1 before CPU-signalling ep 2.
    {
        var fake: FakeGpuBackend = .{ .auto_complete = false };
        defer fake.deinit();
        var st: sa.EpochStream = undefined;
        try sa.initInPlace(&st, fake.stream(), fake.event());
        defer sa.deinit(&st);

        _ = try sa.openEager(&st);
        try sa.flushAsync(&st);

        var ext2_opened = std.atomic.Value(bool).init(false);
        var ext2_ep = std.atomic.Value(u64).init(0);
        var abort_done = std.atomic.Value(bool).init(false);
        var abort_err = std.atomic.Value(bool).init(false);
        const AbortCtx = struct {
            fake: *FakeGpuBackend,
            st: *sa.EpochStream,
            opened: *std.atomic.Value(bool),
            ep_out: *std.atomic.Value(u64),
            done: *std.atomic.Value(bool),
            err_flag: *std.atomic.Value(bool),
            fn run(ctx: @This()) void {
                const ext2 = sa.openExternal(ctx.st, .session, 0) catch {
                    ctx.err_flag.store(true, .release);
                    ctx.done.store(true, .release);
                    return;
                };
                ctx.ep_out.store(ext2.epoch, .release);
                {
                    _ = std.c.pthread_mutex_lock(&ctx.fake.mu);
                    ctx.fake.fail_next_cmd_begin = true;
                    _ = std.c.pthread_mutex_unlock(&ctx.fake.mu);
                }
                ctx.opened.store(true, .release);
                sa.abortExternal(ctx.st, ext2.token) catch {
                    ctx.err_flag.store(true, .release);
                };
                ctx.done.store(true, .release);
            }
        };
        const t_abort = try std.Thread.spawn(.{}, AbortCtx.run, .{AbortCtx{
            .fake = &fake,
            .st = &st,
            .opened = &ext2_opened,
            .ep_out = &ext2_ep,
            .done = &abort_done,
            .err_flag = &abort_err,
        }});
        while (!ext2_opened.load(.acquire)) {
            sleepMs(1);
        }

        // While ep 1 runs, fallback abort MUST block and NEVER CPU-signal ep 2.
        sleepMs(25);
        try std.testing.expectEqual(@as(u64, 2), ext2_ep.load(.acquire));
        try std.testing.expect(!abort_done.load(.acquire));
        try std.testing.expect(!sa.isTerminal(&st, 1));
        try std.testing.expectEqual(@as(usize, 0), fake.cpuSignalCount());

        // Once ep 1 completes, abort unblocks and CPU-signals ep 2.
        fake.finishEpoch(1, true);
        t_abort.join();
        try std.testing.expect(!abort_err.load(.acquire));
        try std.testing.expect(abort_done.load(.acquire));
        try std.testing.expectEqual(@as(usize, 1), fake.cpuSignalCount());
        try std.testing.expectEqual(@as(u64, 2), fake.cpuSignalAt(0));
        try std.testing.expect(sa.isTerminal(&st, 2));
        try std.testing.expect(sa.isFailed(&st, 2));
    }
}

// ── Test 9: 5a faulted e handler while e-1 runs (R2-1 / G015) ───────────────

test "slice A: 5a faulted e handler while e-1 runs delays CPU-signal until e-1 completes (R2-1, G015)" {
    var fake: FakeGpuBackend = .{ .auto_complete = false };
    defer fake.deinit();
    var st: sa.EpochStream = undefined;
    try sa.initInPlace(&st, fake.stream(), fake.event());
    defer sa.deinit(&st);
    defer fake.finishAllPending();

    _ = try sa.openEager(&st);
    try sa.flushAsync(&st);
    _ = try sa.openEager(&st);
    try sa.flushAsync(&st);

    // Ep 2's handler fires with FAULT while ep 1 is still running on GPU!
    fake.runHandler(2, false);

    // G015 / R2-1: ep 1 MUST NOT be marked terminal, CPU-signal MUST NOT fire yet, handled_through stays 0.
    try std.testing.expect(sa.isFailed(&st, 2));
    try std.testing.expectEqual(@as(u64, 0), sa.handledThrough(&st));
    try std.testing.expectEqual(@as(usize, 0), fake.cpuSignalCount());
    try std.testing.expect(!sa.isTerminal(&st, 1));
    try std.testing.expect(!sa.isTerminal(&st, 2));

    // Now ep 1 completes cleanly: ep 1's handler advances handled_through 0 -> 2 and CPU-signals ep 2!
    fake.finishEpoch(1, true);
    try std.testing.expectEqual(@as(u64, 2), sa.handledThrough(&st));
    try std.testing.expectEqual(@as(usize, 1), fake.cpuSignalCount());
    try std.testing.expectEqual(@as(u64, 2), fake.cpuSignalAt(0));
    try std.testing.expect(sa.isTerminal(&st, 1));
    try std.testing.expect(sa.isTerminal(&st, 2));
    try std.testing.expect(sa.isSucceeded(&st, 1));
    try std.testing.expect(!sa.isSucceeded(&st, 2));
}

// ── Test 10: 5b out-of-order handlers (R2-2) ────────────────────────────────

test "slice A: 5b out-of-order handlers advance handled_through only over contiguous prefix (R2-2)" {
    var fake: FakeGpuBackend = .{ .auto_complete = false };
    defer fake.deinit();
    var st: sa.EpochStream = undefined;
    try sa.initInPlace(&st, fake.stream(), fake.event());
    defer sa.deinit(&st);
    defer fake.finishAllPending();

    _ = try sa.openEager(&st);
    try sa.flushAsync(&st);
    _ = try sa.openEager(&st);
    try sa.flushAsync(&st);
    _ = try sa.openEager(&st);
    try sa.flushAsync(&st);

    // Handlers fire 3 -> 2 -> 1 while earlier epochs are still running. Neither
    // `completed_epoch` (`isTerminal`) nor `handled_through` (`isSucceeded`) may advance
    // past an incomplete earlier epoch.
    fake.runHandler(3, true);
    try std.testing.expectEqual(@as(u64, 0), sa.handledThrough(&st));
    try std.testing.expectEqual(@as(u64, 0), sa.completedEpoch(&st));
    try std.testing.expect(!sa.isTerminal(&st, 3));
    try std.testing.expect(!sa.isSucceeded(&st, 3));

    fake.runHandler(2, true);
    try std.testing.expectEqual(@as(u64, 0), sa.handledThrough(&st));
    try std.testing.expectEqual(@as(u64, 0), sa.completedEpoch(&st));
    try std.testing.expect(!sa.isTerminal(&st, 2));
    try std.testing.expect(!sa.isSucceeded(&st, 2));

    fake.runHandler(1, true);
    try std.testing.expectEqual(@as(u64, 3), sa.handledThrough(&st));
    try std.testing.expectEqual(@as(u64, 3), sa.completedEpoch(&st));
    try std.testing.expect(sa.isTerminal(&st, 1));
    try std.testing.expect(sa.isTerminal(&st, 2));
    try std.testing.expect(sa.isTerminal(&st, 3));
    try std.testing.expect(sa.isSucceeded(&st, 1));
    try std.testing.expect(sa.isSucceeded(&st, 2));
    try std.testing.expect(sa.isSucceeded(&st, 3));
}

// ── Test 11: 5c teardown under pending handler (R2-3, TSan/ASan) ────────────

test "slice A: 5c teardown under pending handler waits until drained before freeing stream (R2-3)" {
    // Part A: delayed handler completion (both ok=true and ok=false) — deinit must drain
    // `HoldContext.inflightHandlers()` to 0 and `handled_through` to 1 BEFORE returning and freeing `st`.
    for ([_]bool{ true, false }) |handler_ok| {
        var fake: FakeGpuBackend = .{ .auto_complete = false };
        defer fake.deinit();

        const s = fake.stream();
        var test_led = qs.MemoryLedger.init(std.math.maxInt(u64));
        defer test_led.deinit();
        const hc = try ext.HoldContext.createForQueue(s.raw, s.vt.residencyAdd, s.vt.residencyRemove, s.vt.residencyCommit, &test_led);
        defer hc.destroy();

        const st = try std.heap.c_allocator.create(sa.EpochStream);
        try sa.initInPlaceWithHoldContext(st, s, fake.event(), hc);

        _ = try sa.openEager(st);
        try sa.flushAsync(st);
        try std.testing.expectEqual(@as(u32, 1), hc.inflightHandlers());

        const DelayedHandlerCtx = struct {
            fake: *FakeGpuBackend,
            ok: bool,
            fn run(ctx: @This()) void {
                // Signal GPU completion first (like Metal's waitUntilCompleted returning before
                // the completed handler callback runs), then sleep before firing the handler!
                if (ctx.ok) ctx.fake.signalGpuEvent(1);
                sleepMs(25);
                ctx.fake.finishEpoch(1, ctx.ok);
            }
        };
        const t_h = try std.Thread.spawn(.{}, DelayedHandlerCtx.run, .{DelayedHandlerCtx{
            .fake = &fake,
            .ok = handler_ok,
        }});
        var joined = false;
        errdefer if (!joined) t_h.join();

        // Immediately tear down heap-allocated ActiveStream while handler is still pending.
        sa.deinit(st);

        // Assert BEFORE destroy and BEFORE t_h.join(): deinit MUST have waited until the
        // handler completed its last stream/event action and decremented `inflight_handlers`.
        const pending_after_deinit = hc.inflightHandlers();
        const handled_after_deinit = sa.handledThrough(st);
        std.heap.c_allocator.destroy(st);
        try std.testing.expectEqual(@as(u32, 0), pending_after_deinit);
        try std.testing.expectEqual(@as(u64, 1), handled_after_deinit);

        t_h.join();
        joined = true;
    }

    // Part B: handler has ALREADY advanced `handled_through == 1` and `event_value == 1`, so
    // `syncTerminalLocked()` returns on the fast path while `inflight_handlers == 1` and
    // `signalEventCpuOwner` is still executing. Only `hc.waitForInflightHandlers()` blocks
    // `deinit()` until the handler finishes and decrements `inflight_handlers` to 0.
    {
        var fake: FakeGpuBackend = .{
            .auto_complete = false,
            .delay_signal_cpu_ms = 40,
        };
        defer fake.deinit();

        const s = fake.stream();
        var test_led = qs.MemoryLedger.init(std.math.maxInt(u64));
        defer test_led.deinit();
        const hc = try ext.HoldContext.createForQueue(s.raw, s.vt.residencyAdd, s.vt.residencyRemove, s.vt.residencyCommit, &test_led);
        defer hc.destroy();

        const st = try std.heap.c_allocator.create(sa.EpochStream);
        try sa.initInPlaceWithHoldContext(st, s, fake.event(), hc);

        _ = try sa.openEager(st);
        try sa.flushAsync(st);
        try std.testing.expectEqual(@as(u32, 1), hc.inflightHandlers());

        const SlowSignalCtx = struct {
            fake: *FakeGpuBackend,
            fn run(ctx: @This()) void {
                ctx.fake.finishEpoch(1, false);
            }
        };
        const t_h = try std.Thread.spawn(.{}, SlowSignalCtx.run, .{SlowSignalCtx{ .fake = &fake }});
        var joined = false;
        errdefer if (!joined) t_h.join();

        // Wait until `completeEpoch` has set `handled_through = 1` and `event_value = 1`
        // and entered `eventSignalCpu` (where it sleeps 40ms before `inflight_handlers` hits 0).
        while (!fake.signal_cpu_entered.load(.acquire)) {
            sleepMs(1);
        }
        try std.testing.expectEqual(@as(u64, 1), sa.handledThrough(st));
        try std.testing.expect(sa.isTerminal(st, 1));
        try std.testing.expectEqual(@as(u32, 1), hc.inflightHandlers());

        sa.deinit(st);

        // Assert immediately after `sa.deinit(st)` returns, BEFORE destroy and BEFORE join!
        const pending_after_deinit = hc.inflightHandlers();
        const signal_done_after_deinit = fake.signal_cpu_done.load(.acquire);
        std.heap.c_allocator.destroy(st);
        try std.testing.expectEqual(@as(u32, 0), pending_after_deinit);
        try std.testing.expect(signal_done_after_deinit);

        t_h.join();
        joined = true;
    }
}

// ── Test 12: Injected cmdWait failures never return before terminal ─────────

test "slice A: injected cmdWait failures never return waitForEpochTerminal before handler completes" {
    for ([_]bool{ false, true }) |handler_ok| {
        var fake: FakeGpuBackend = .{
            .auto_complete = false,
            .inject_wait_fail_epoch = 1,
        };
        defer fake.deinit();
        var st: sa.EpochStream = undefined;
        try sa.initInPlace(&st, fake.stream(), fake.event());
        defer sa.deinit(&st);

        _ = try sa.openEager(&st);
        try sa.flushAsync(&st);

        var waiter_done = std.atomic.Value(bool).init(false);
        const WaitCtx = struct {
            st: *sa.EpochStream,
            done: *std.atomic.Value(bool),
            fn run(ctx: @This()) void {
                sa.waitForEpochTerminal(ctx.st, 1);
                ctx.done.store(true, .release);
            }
        };
        const t_w = try std.Thread.spawn(.{}, WaitCtx.run, .{WaitCtx{ .st = &st, .done = &waiter_done }});

        // cmdWait returns CommandBufferExecutionFailed immediately, yet handler has NOT run ->
        // waitForEpochTerminal MUST remain blocked so caller never frees buffers early.
        sleepMs(25);
        try std.testing.expect(!waiter_done.load(.acquire));
        try std.testing.expect(!sa.isTerminal(&st, 1));

        // Now handler fires -> waiter unblocks and epoch is genuinely terminal.
        fake.finishEpoch(1, handler_ok);
        t_w.join();
        try std.testing.expect(waiter_done.load(.acquire));
        try std.testing.expect(sa.isTerminal(&st, 1));
        try std.testing.expectEqual(handler_ok, sa.isSucceeded(&st, 1));
        try std.testing.expectEqual(!handler_ok, sa.isFailed(&st, 1));
    }
}

// ── Test 13 (Residency rev 2.7 D3 Tests 3b & 3c): NOT_TERMINAL vs fault on completion thread ─

test "slice A (D3 3b/3c): NOT_TERMINAL leaks holds & loses context without hanging; terminal fault drops holds & keeps context healthy" {
    const Res = struct {
        hold: qs.Hold,
        dropped: std.atomic.Value(bool) = .init(false),
        fn onDrop(h: *qs.Hold) void {
            const self: *@This() = @fieldParentPtr("hold", h);
            self.dropped.store(true, .release);
        }
    };

    // Part A (3b): NOT_TERMINAL completion via completion thread:
    // holds stay elevated, every touched HoldContext is permanently lost, the stream marks
    // epoch 2 handled and failed, and `sync` returns CommandBufferExecutionFailed without hanging.
    {
        var fake: FakeGpuBackend = .{
            .auto_complete = true,
            .not_terminal_epoch = 2,
        };
        defer fake.deinit();
        const s = fake.stream();
        var test_led = qs.MemoryLedger.init(std.math.maxInt(u64));
        defer test_led.deinit();
        const hc_stream = try qs.HoldContext.createForQueue(s.raw, s.vt.residencyAdd, s.vt.residencyRemove, s.vt.residencyCommit, &test_led);
        defer hc_stream.destroy();
        const hc_res = try qs.HoldContext.create();
        defer hc_res.destroy();

        var res = Res{ .hold = qs.Hold.init(Res.onDrop, hc_res) };

        var st: sa.EpochStream = undefined;
        try sa.initInPlaceWithHoldContext(&st, s, fake.event(), hc_stream);
        defer sa.deinit(&st);

        const ep1 = try sa.openEager(&st);
        try std.testing.expectEqual(@as(u64, 1), ep1);
        try sa.flushAsync(&st);

        const ep2 = try sa.openEager(&st);
        try std.testing.expectEqual(@as(u64, 2), ep2);
        try sa.addHoldInOpenEager(&st, &res.hold);
        try sa.flushAsync(&st);

        try std.testing.expectError(ext.Error.CommandBufferExecutionFailed, sa.sync(&st));
        hc_stream.waitForInflightHandlers();

        try std.testing.expectEqual(@as(u64, 2), sa.handledThrough(&st));
        try std.testing.expect(sa.isTerminal(&st, 1));
        try std.testing.expect(sa.isSucceeded(&st, 1));
        try std.testing.expect(sa.isTerminal(&st, 2));
        try std.testing.expect(!sa.isSucceeded(&st, 2));
        try std.testing.expect(sa.isFailed(&st, 2));
        try std.testing.expectEqual(@as(u64, 2), fake.event_value.load(.acquire));

        // Holds stayed elevated and both touched contexts are permanently lost.
        try std.testing.expectEqual(@as(u32, 1), res.hold.gpuCount());
        try std.testing.expect(hc_stream.isFaulted());
        try std.testing.expect(hc_res.isFaulted());
        try std.testing.expectError(ext.Error.CommandBufferExecutionFailed, res.hold.waitForReuse());
        res.hold.release();
        try std.testing.expect(!res.dropped.load(.acquire));
    }

    // Part B (3c): Terminal GPU fault (-1) via completion thread:
    // holds drop normally, contexts stay healthy, and the stream records the fault.
    {
        var fake: FakeGpuBackend = .{
            .auto_complete = true,
            .fault_epoch = 2,
        };
        defer fake.deinit();
        const s = fake.stream();
        var test_led = qs.MemoryLedger.init(std.math.maxInt(u64));
        defer test_led.deinit();
        const hc_stream = try qs.HoldContext.createForQueue(s.raw, s.vt.residencyAdd, s.vt.residencyRemove, s.vt.residencyCommit, &test_led);
        defer hc_stream.destroy();
        const hc_res = try qs.HoldContext.create();
        defer hc_res.destroy();

        var res = Res{ .hold = qs.Hold.init(Res.onDrop, hc_res) };

        var st: sa.EpochStream = undefined;
        try sa.initInPlaceWithHoldContext(&st, s, fake.event(), hc_stream);
        defer sa.deinit(&st);

        _ = try sa.openEager(&st);
        try sa.flushAsync(&st);

        _ = try sa.openEager(&st);
        try sa.addHoldInOpenEager(&st, &res.hold);
        try sa.flushAsync(&st);

        try std.testing.expectError(ext.Error.CommandBufferExecutionFailed, sa.sync(&st));
        hc_stream.waitForInflightHandlers();

        try std.testing.expectEqual(@as(u64, 2), sa.handledThrough(&st));
        try std.testing.expect(sa.isSucceeded(&st, 1));
        try std.testing.expect(sa.isFailed(&st, 2));
        try std.testing.expectEqual(@as(u32, 0), res.hold.gpuCount());
        try std.testing.expect(!hc_stream.isFaulted());
        try std.testing.expect(!hc_res.isFaulted());
        try res.hold.waitForReuse();
        res.hold.release();
        try std.testing.expect(res.dropped.load(.acquire));
    }

    // Part C: abortExternal with signal-only CB creation failure (CPU-signal fallback).
    {
        var fake: FakeGpuBackend = .{ .auto_complete = true };
        defer fake.deinit();
        var st: sa.EpochStream = undefined;
        try sa.initInPlace(&st, fake.stream(), fake.event());
        defer sa.deinit(&st);

        _ = try sa.openEager(&st);
        try sa.flushAsync(&st);

        const ext2 = try sa.openExternal(&st, .session, 0);
        try std.testing.expectEqual(@as(u64, 2), ext2.epoch);

        // Inject cmdBegin failure so abortExternal takes the CPU-signal fallback path.
        fake.fail_next_cmd_begin = true;
        try sa.abortExternal(&st, ext2.token);
        fake.fail_next_cmd_begin = false;

        try std.testing.expectEqual(@as(u64, 2), sa.handledThrough(&st));
        try std.testing.expect(sa.isSucceeded(&st, 1));
        try std.testing.expect(sa.isTerminal(&st, 2));
        try std.testing.expect(sa.isFailed(&st, 2));
        try std.testing.expectEqual(@as(u64, 2), fake.event_value.load(.acquire));
    }
}

// ── Test 14: Wrapping vtable reports positive Metal error status through handler ─

test "slice A: wrapping vtable handler reporting positive error status records sticky fault" {
    const WrapErrVTable = struct {
        var inner_fn: ?hal.CmdCompletedFn = null;
        var inner_ctx: ?*anyopaque = null;
        var wrapped_vt: hal.VTable = undefined;

        fn interceptHandler(cmd: *anyopaque, fn_ptr: hal.CmdCompletedFn, ctx: ?*anyopaque) ext.Error!void {
            inner_fn = fn_ptr;
            inner_ctx = ctx;
            return FakeGpuBackend.cmdAddCompletedHandler(cmd, trampoline, null);
        }

        fn trampoline(_: ?*anyopaque, _: c_int) callconv(.c) void {
            // Simulate MTLCommandBufferStatusError (= 5) delivered through the handler path.
            if (inner_fn) |f| {
                f(inner_ctx, 5);
            }
        }
    };

    var fake: FakeGpuBackend = .{ .auto_complete = true };
    defer fake.deinit();

    WrapErrVTable.inner_fn = null;
    WrapErrVTable.inner_ctx = null;
    WrapErrVTable.wrapped_vt = FakeGpuBackend.VTABLE_WITH_HANDLER;
    WrapErrVTable.wrapped_vt.cmdAddCompletedHandler = WrapErrVTable.interceptHandler;

    const wrapped_stream: ext.Stream = .{ .raw = @ptrCast(&fake), .vt = &WrapErrVTable.wrapped_vt };
    const wrapped_event: ext.Event = .{ .raw = @ptrCast(&fake), .vt = &WrapErrVTable.wrapped_vt, .owned = false };

    var st: sa.EpochStream = undefined;
    try sa.initInPlace(&st, wrapped_stream, wrapped_event);
    defer sa.deinit(&st);

    const ep1 = try sa.openEager(&st);
    try std.testing.expectEqual(@as(u64, 1), ep1);
    try sa.flushAsync(&st);

    try std.testing.expectError(ext.Error.CommandBufferExecutionFailed, sa.waitForEpoch(&st, 1));
    try std.testing.expectEqual(@as(u64, 1), sa.handledThrough(&st));
    try std.testing.expect(sa.isTerminal(&st, 1));
    try std.testing.expect(sa.isFailed(&st, 1));
    try std.testing.expect(!sa.isSucceeded(&st, 1));
    try std.testing.expectError(ext.Error.CommandBufferExecutionFailed, sa.sync(&st));
}

test "PG-V2b (#531): ActiveStream.commitAndTrackLocked routes commitResidency through residency_stream vtable" {
    // 1. `.cuda` backend with residency slots populated: proves commitResidency follows
    //    `residency_stream.supportsResidency()` / `vt.residencyCommit` rather than `.metal` kind.
    //    (Fails red before PG-V2b: 0 calls recorded.)
    for ([_]*const hal.VTable{ &FakeGpuBackend.VTABLE_RESIDENCY_CUDA, &FakeGpuBackend.VTABLE_RESIDENCY_METAL }) |vt| {
        var fake: FakeGpuBackend = .{ .auto_complete = true };
        defer fake.deinit();

        const stream: ext.Stream = .{ .raw = @ptrCast(&fake), .vt = vt };
        const event: ext.Event = .{ .raw = @ptrCast(&fake), .vt = vt, .owned = false };

        var st: sa.EpochStream = undefined;
        try sa.initInPlaceWithResidency(&st, stream, stream, event);
        defer sa.deinit(&st);

        const ep1 = try sa.openEager(&st);
        try std.testing.expectEqual(@as(u64, 1), ep1);
        try sa.flushAsync(&st);
        try sa.sync(&st);

        try std.testing.expectEqual(@as(u32, 1), fake.residency_commit_calls);
        try std.testing.expectEqual(@as(*anyopaque, @ptrCast(&fake)), fake.last_residency_commit_stream.?);
        try std.testing.expectEqualSlices(
            FakeGpuBackend.CommitEvent,
            &.{ .residency_commit, .cmd_commit_async },
            fake.commit_events[0..fake.commit_events_len],
        );
    }

    // 2. Partial residency vtable or null residency slots: zero residencyCommit calls, zero crash.
    for ([_]*const hal.VTable{ &FakeGpuBackend.VTABLE_WITH_HANDLER, &FakeGpuBackend.VTABLE_PARTIAL_RESIDENCY }) |vt| {
        var fake: FakeGpuBackend = .{ .auto_complete = true };
        defer fake.deinit();

        const stream: ext.Stream = .{ .raw = @ptrCast(&fake), .vt = vt };
        const event: ext.Event = .{ .raw = @ptrCast(&fake), .vt = vt, .owned = false };

        var st: sa.EpochStream = undefined;
        try sa.initInPlaceWithResidency(&st, stream, stream, event);
        defer sa.deinit(&st);

        _ = try sa.openEager(&st);
        try sa.flushAsync(&st);
        try sa.sync(&st);

        try std.testing.expectEqual(@as(u32, 0), fake.residency_commit_calls);
    }
}

test "slice A (#1309): async completion handler alone captures backend cause without cmdWait and isolates epochs" {
    var fake: FakeGpuBackend = .{ .auto_complete = false };
    defer fake.deinit();

    const vt = &FakeGpuBackend.VTABLE_WITH_HANDLER;
    const stream: ext.Stream = .{ .raw = @ptrCast(&fake), .vt = vt };
    const event: ext.Event = .{ .raw = @ptrCast(&fake), .vt = vt, .owned = false };

    var st: sa.EpochStream = undefined;
    try sa.initInPlace(&st, stream, event);
    defer sa.deinit(&st);

    // 1. Async-only fault: complete epoch 1 via handler BEFORE syncing; sync reaps the already-
    //    terminal inflight CB without ever calling cmdWait (fake.wait_calls == 0), so
    //    onCmdBufCompleted is the ONLY path that can capture the backend diagnostic.
    qs.mlx.dropLatchedErrorUnless(false);
    const ep1 = try sa.openEager(&st);
    try std.testing.expectEqual(@as(u64, 1), ep1);
    try sa.flushAsync(&st);
    fake.finishEpoch(1, false);

    try std.testing.expectError(error.CommandBufferExecutionFailed, sa.sync(&st));
    try std.testing.expectEqual(@as(u32, 0), fake.wait_calls);
    var err_buf: [1024]u8 = undefined;
    const msg1 = qs.mlx.takeError(&err_buf) orelse return error.TestExpectedEqual;
    try std.testing.expect(std.mem.indexOf(u8, msg1, "CommandBufferExecutionFailed") != null);
    try std.testing.expect(std.mem.indexOf(u8, msg1, "fake gpu error") != null);

    // Subsequent waitForEpoch on the already-reaped failed epoch also sees the exact handler cause
    // with zero cmdWait calls.
    qs.mlx.dropLatchedErrorUnless(false);
    try std.testing.expectError(error.CommandBufferExecutionFailed, sa.waitForEpoch(&st, 1));
    try std.testing.expectEqual(@as(u32, 0), fake.wait_calls);
    const msg1b = qs.mlx.takeError(&err_buf) orelse return error.TestExpectedEqual;
    try std.testing.expect(std.mem.indexOf(u8, msg1b, "fake gpu error") != null);

    // 2. Subsequent aborted epoch with no backend error MUST NOT inherit epoch 1's cause.
    qs.mlx.dropLatchedErrorUnless(false);
    const ext_open = try sa.openExternal(&st, .session, 0);
    try sa.abortExternal(&st, ext_open.token);
    fake.finishEpoch(ext_open.epoch, true);
    try std.testing.expectError(error.CommandBufferExecutionFailed, sa.waitForEpoch(&st, ext_open.epoch));
    const msg2 = qs.mlx.takeError(&err_buf) orelse return error.TestExpectedEqual;
    try std.testing.expectEqualStrings("CommandBufferExecutionFailed", msg2);
}

test "slice A: out-of-order command buffer completion never makes later epoch look complete" {
    // Part A: normal commits emit zero per-CB GPU shared-event signals, and when CB 2
    // finishes on GPU before CB 1 (which really happens with two CBs executing concurrently),
    // neither `isTerminal(2)` nor a blocked waiter on epoch 2 may observe completion until CB 1 finishes.
    {
        var fake: FakeGpuBackend = .{ .auto_complete = false };
        defer fake.deinit();
        var st: sa.EpochStream = undefined;
        try sa.initInPlace(&st, fake.stream(), fake.event());
        defer sa.deinit(&st);
        defer fake.finishAllPending();

        try std.testing.expectEqual(@as(u64, 1), try sa.openEager(&st));
        try sa.flushAsync(&st);
        try std.testing.expectEqual(@as(u64, 2), try sa.openEager(&st));
        try sa.flushAsync(&st);
        try std.testing.expectEqual(@as(u64, 3), try sa.openEager(&st));
        try sa.flushAsync(&st);

        // No per-CB GPU encodeSignalEvent calls on normal single-stream commits.
        try std.testing.expectEqual(@as(u32, 0), fake.gpu_signal_calls);

        // CB 2 and CB 3 complete before CB 1: epochs 1, 2, 3 must all remain non-terminal.
        fake.finishEpoch(2, true);
        fake.finishEpoch(3, true);
        try std.testing.expectEqual(@as(u64, 0), sa.completedEpoch(&st));
        try std.testing.expectEqual(@as(u64, 0), sa.handledThrough(&st));
        try std.testing.expect(!sa.isTerminal(&st, 1));
        try std.testing.expect(!sa.isTerminal(&st, 2));
        try std.testing.expect(!sa.isTerminal(&st, 3));
        try std.testing.expect(!sa.isSucceeded(&st, 2));

        // A waiter on epoch 2 must stay blocked while CB 1 is still running, and upon waking
        // must immediately observe `completed_epoch >= 2` (`isTerminal(2) == true`).
        var waiter_done = std.atomic.Value(bool).init(false);
        var saw_terminal_on_wake = std.atomic.Value(bool).init(false);
        const WaitCtx = struct {
            st: *sa.EpochStream,
            done: *std.atomic.Value(bool),
            saw_term: *std.atomic.Value(bool),
            fn run(ctx: @This()) void {
                sa.waitForEpochTerminal(ctx.st, 2);
                ctx.saw_term.store(sa.isTerminal(ctx.st, 2) and sa.completedEpoch(ctx.st) >= 2, .release);
                ctx.done.store(true, .release);
            }
        };
        const t_w = try std.Thread.spawn(.{}, WaitCtx.run, .{WaitCtx{
            .st = &st,
            .done = &waiter_done,
            .saw_term = &saw_terminal_on_wake,
        }});
        sleepMs(20);
        try std.testing.expect(!waiter_done.load(.acquire));

        // Once CB 1 finishes, contiguous prefix advances 0 -> 3 and unblocks the waiter.
        fake.finishEpoch(1, true);
        t_w.join();
        try std.testing.expect(waiter_done.load(.acquire));
        try std.testing.expect(saw_terminal_on_wake.load(.acquire));
        try std.testing.expectEqual(@as(u64, 3), sa.completedEpoch(&st));
        try std.testing.expectEqual(@as(u64, 3), sa.handledThrough(&st));
        try std.testing.expect(sa.isSucceeded(&st, 1));
        try std.testing.expect(sa.isSucceeded(&st, 2));
        try std.testing.expect(sa.isSucceeded(&st, 3));
    }

    // Part B: out-of-order fault on CB 2 before CB 1 finishes must record failure BEFORE
    // publishing `completed_epoch` / `handled_through` once CB 1 completes.
    {
        var fake: FakeGpuBackend = .{ .auto_complete = false };
        defer fake.deinit();
        var st: sa.EpochStream = undefined;
        try sa.initInPlace(&st, fake.stream(), fake.event());
        defer sa.deinit(&st);
        defer fake.finishAllPending();

        _ = try sa.openEager(&st);
        try sa.flushAsync(&st);
        _ = try sa.openEager(&st);
        try sa.flushAsync(&st);

        fake.finishEpoch(2, false);
        try std.testing.expect(sa.isFailed(&st, 2));
        try std.testing.expectEqual(@as(u64, 0), sa.completedEpoch(&st));
        try std.testing.expect(!sa.isTerminal(&st, 1));
        try std.testing.expect(!sa.isTerminal(&st, 2));

        var waiter_failed = std.atomic.Value(bool).init(false);
        var waiter_saw_term = std.atomic.Value(bool).init(false);
        const FailWaitCtx = struct {
            st: *sa.EpochStream,
            failed: *std.atomic.Value(bool),
            saw_term: *std.atomic.Value(bool),
            fn run(ctx: @This()) void {
                const res = sa.waitForEpoch(ctx.st, 2);
                ctx.saw_term.store(sa.isTerminal(ctx.st, 2), .release);
                ctx.failed.store(res == error.CommandBufferExecutionFailed, .release);
            }
        };
        const t_f = try std.Thread.spawn(.{}, FailWaitCtx.run, .{FailWaitCtx{
            .st = &st,
            .failed = &waiter_failed,
            .saw_term = &waiter_saw_term,
        }});
        sleepMs(20);
        try std.testing.expect(!waiter_failed.load(.acquire));

        fake.finishEpoch(1, true);
        t_f.join();
        try std.testing.expect(waiter_saw_term.load(.acquire));
        try std.testing.expect(waiter_failed.load(.acquire));
        try std.testing.expectEqual(@as(u64, 2), sa.completedEpoch(&st));
        try std.testing.expect(sa.isSucceeded(&st, 1));
        try std.testing.expect(!sa.isSucceeded(&st, 2));
    }
}
