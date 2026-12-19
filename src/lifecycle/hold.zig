//! Single-owner GPU resource lifetime (`Hold`) and in-place reuse gate (`HoldContext`).
//!
//! Lifetime model:
//! - Every GPU-bound resource (`ArrayBox`, `Arena`, `WrapCache` entry, `Buffer`, `NativeGraph`
//!   resources, `Readback`, `KvPool` page) embeds a `Hold` with:
//!   - `refs`: atomic total reference count (CPU owners + open CB binds + in-flight GPU CBs).
//!     When `refs` drops from 1 to 0, `drop_fn(hold)` frees or returns the resource under leaf
//!     locks only (never `ActiveStream.mu`, never waiting on the GPU or a gate), then releases
//!     the `Hold`'s reference on `ctx`.
//!   - `open_holds`: atomic count of currently-recording/encoding `CommandBuffer`s holding this
//!     resource. In-place reuse (`Arena.reset`, host writes into live arrays, etc.) is refused
//!     with `Error.Busy` while `open_holds > 0`, preventing self-deadlock.
//!   - `gpu_holds`: atomic count of committed, not-yet-completed GPU `CommandBuffer`s holding
//!     this resource. In-place reuse waits on `self.ctx.cv` until `gpu_holds == 0` (or fails
//!     immediately with `Error.CommandBufferExecutionFailed` if `self.ctx` is faulted).
//!   - `ctx`: non-optional `*HoldContext` (the sole decider for waking reuse waiters). `Hold.init`
//!     retains a reference on `ctx` so `ctx` can never be freed while any hold referencing it
//!     remains alive or is being woken.
//! - `HoldContext` (one refcounted, pointer-stable owner per `Context`):
//!   - `inflight_handlers`: plain `u32` read and written EXCLUSIVELY under `mu` (zero lock-free
//!     fast paths anywhere). `beginHandler` retains `HoldContext` and increments under `mu`;
//!     `endHandler` decrements, broadcasts, unlocks `mu`, and drops its ref as its very last
//!     statement — making mutex destroy-while-held impossible by construction.
//!   - `faulted`: permanent, one-way "context lost" state set ONLY when a completion reports
//!     `CMD_STATUS_NOT_TERMINAL` (`-2`), meaning the backend could not prove the GPU stopped.
//!     Terminal GPU faults (including Metal `MTLCommandBufferStatusError`) drop holds normally
//!     and never set `faulted`. While lost, reuse waits on holds with `gpu_holds > 0` return
//!     `Error.CommandBufferExecutionFailed` (`gpu_holds == 0` reuses normally), pool
//!     backpressure stops waiting, and recovery requires destroying and recreating the `Context`.
//!   - `waitForCapacity()`: bounds in-flight command buffers to `MAX_INFLIGHT_CBS` (10) using
//!     the same locked `inflight_handlers` counter and `cv`.
//!   - `Context.deinit` and `Runtime.deinitInPlace` call `waitForInflightHandlers()` before
//!     destroying streams, rings, pool, wraps, pipelines, queue, or device, then `unref()`.

const std = @import("std");
const builtin = @import("builtin");
const types = @import("../types.zig");
const mem_diag = @import("../mem_diag.zig");
const Error = types.Error;

pub const DropFn = *const fn (*Hold) void;
pub const TestEndHandlerHook = *const fn () void;

// Test-only hook invoked inside `HoldContext.endHandler` strictly between decrement+broadcast
// and `pthread_mutex_unlock`, to verify teardown waits never race a still-locked mutex under TSan.
var g_test_end_handler_hook: if (builtin.is_test) std.atomic.Value(?TestEndHandlerHook) else void =
    if (builtin.is_test) .init(null) else {};

pub fn setTestEndHandlerHook(hook: ?TestEndHandlerHook) void {
    comptime {
        if (!builtin.is_test) @compileError("setTestEndHandlerHook is test-only");
    }
    g_test_end_handler_hook.store(hook, .release);
}

/// Intrusive atomic reference count and GPU in-use gate embedded in every GPU-visible resource.
pub const Hold = struct {
    refs: std.atomic.Value(u32) = .init(1),
    open_holds: std.atomic.Value(u32) = .init(0),
    gpu_holds: std.atomic.Value(u32) = .init(0),
    drop_fn: DropFn,
    /// Owning `HoldContext` (the sole decider for waking reuse waiters when `gpu_holds` reaches 0).
    /// Retained by `Hold.init` and released as the last touch on drop.
    ctx: *HoldContext,

    pub fn init(drop_fn: DropFn, ctx: *HoldContext) Hold {
        ctx.retain();
        return .{
            .refs = .init(1),
            .open_holds = .init(0),
            .gpu_holds = .init(0),
            .drop_fn = drop_fn,
            .ctx = ctx,
        };
    }

    /// Comptime-usable initializer bound to the static fallback `HoldContext` (which is never freed).
    pub fn initFallback(drop_fn: DropFn) Hold {
        return .{
            .refs = .init(1),
            .open_holds = .init(0),
            .gpu_holds = .init(0),
            .drop_fn = drop_fn,
            .ctx = &g_fallback_hold_ctx,
        };
    }

    /// Increment total reference count (CPU or command-buffer ownership).
    pub fn retain(self: *Hold) void {
        const prev = self.refs.fetchAdd(1, .monotonic);
        std.debug.assert(prev > 0);
    }

    /// Decrement total reference count; invokes `drop_fn(self)` on the 1 -> 0 transition and
    /// releases this hold's reference on `self.ctx` strictly afterwards.
    pub fn release(self: *Hold) void {
        const prev = self.refs.fetchSub(1, .acq_rel);
        std.debug.assert(prev > 0);
        if (prev == 1) {
            const hc = self.ctx;
            self.drop_fn(self);
            hc.unref();
        }
    }

    pub fn refCount(self: *const Hold) u32 {
        return self.refs.load(.acquire);
    }

    pub fn openCount(self: *const Hold) u32 {
        return self.open_holds.load(.acquire);
    }

    pub fn gpuCount(self: *const Hold) u32 {
        return self.gpu_holds.load(.acquire);
    }

    /// Called by `CommandBuffer` when a resource is first added to a recording/encoding CB.
    pub fn acquireOpen(self: *Hold) void {
        self.retain();
        _ = self.open_holds.fetchAdd(1, .acq_rel);
    }

    /// Called by `CommandBuffer.release` when an uncommitted CB is discarded.
    pub fn releaseOpen(self: *Hold) void {
        const prev = self.open_holds.fetchSub(1, .acq_rel);
        std.debug.assert(prev > 0);
        self.release();
    }

    /// Called by `CommandBuffer.commitAsync` to transfer an open hold into an
    /// in-flight GPU hold (keeps `refs` unchanged).
    pub fn promoteOpenToGpu(self: *Hold) void {
        _ = self.gpu_holds.fetchAdd(1, .acq_rel);
        const prev = self.open_holds.fetchSub(1, .acq_rel);
        std.debug.assert(prev > 0);
    }

    /// Called by the completion trampoline after a terminal GPU completion (`status != CMD_STATUS_NOT_TERMINAL`).
    /// Returns `true` if `gpu_holds` reached 0 (caller wakes `self.ctx`).
    /// Note: `self` may be freed by `self.release()` if this was the last reference, so callers
    /// must capture and retain `self.ctx` BEFORE calling `releaseGpu()`.
    pub fn releaseGpu(self: *Hold) bool {
        const prev_gpu = self.gpu_holds.fetchSub(1, .acq_rel);
        std.debug.assert(prev_gpu > 0);
        const hit_zero = (prev_gpu == 1);
        self.release();
        return hit_zero;
    }

    /// Core in-place reuse gate:
    /// - Refuses with `Error.Busy` if any open (uncommitted) CB holds this resource (`open_holds > 0`),
    ///   preventing a thread from deadlocking waiting on its own uncommitted encoder.
    /// - Otherwise waits on `self.ctx` until all committed GPU CBs holding this resource finish
    ///   (`gpu_holds == 0`), or returns `Error.CommandBufferExecutionFailed` if `self.ctx` is faulted.
    pub fn waitForReuse(self: *const Hold) Error!void {
        if (self.open_holds.load(.acquire) > 0) return Error.Busy;
        if (self.gpu_holds.load(.acquire) == 0) return;
        try self.ctx.waitGpuHoldsZero(self);
        if (self.open_holds.load(.acquire) > 0) return Error.Busy;
    }
};

/// Refcounted, pointer-stable per-`Context` synchronization hub for completed handlers,
/// in-place reuse gates, pool backpressure waiters, and teardown handler drain.
///
/// `HoldContext` is the single owner of "handlers in flight": `inflight_handlers` is a plain
/// `u32` accessed exclusively under `mu` with zero lock-free fast paths.
pub const HoldContext = struct {
    mu: std.c.pthread_mutex_t = std.c.PTHREAD_MUTEX_INITIALIZER,
    cv: std.c.pthread_cond_t = std.c.PTHREAD_COND_INITIALIZER,
    refs: std.atomic.Value(u32) = .init(1),
    is_static: bool = false,
    inflight_handlers: u32 = 0,
    drop_epoch: u64 = 0,
    faulted: bool = false,

    pub fn create() Error!*HoldContext {
        const hc = std.heap.c_allocator.create(HoldContext) catch return Error.OutOfMemory;
        hc.* = .{};
        return hc;
    }

    pub fn retain(self: *HoldContext) void {
        if (self.is_static) return;
        const prev = self.refs.fetchAdd(1, .monotonic);
        std.debug.assert(prev > 0);
    }

    pub fn unref(self: *HoldContext) void {
        if (self.is_static) return;
        const prev = self.refs.fetchSub(1, .acq_rel);
        std.debug.assert(prev > 0);
        if (prev == 1) {
            _ = std.c.pthread_cond_destroy(&self.cv);
            _ = std.c.pthread_mutex_destroy(&self.mu);
            std.heap.c_allocator.destroy(self);
        }
    }

    pub fn destroy(self: *HoldContext) void {
        self.waitForInflightHandlers();
        self.unref();
    }

    pub const MAX_INFLIGHT_CBS: u32 = 10;

    pub fn inflightHandlers(self: *HoldContext) u32 {
        _ = std.c.pthread_mutex_lock(&self.mu);
        defer _ = std.c.pthread_mutex_unlock(&self.mu);
        return self.inflight_handlers;
    }

    /// Block while more than `MAX_INFLIGHT_CBS` command-buffer completion handlers are in flight.
    /// Called from `CommandBuffer.commitAsync` after a successful backend commit so fast CPU
    /// encoders cannot pile up unbounded intermediate buffers ahead of a slower GPU.
    /// In test builds (`builtin.is_test`), uses a 30 s timed wait so a missing completion
    /// handler panics loudly instead of hanging indefinitely.
    pub fn waitForCapacity(self: *HoldContext) void {
        _ = std.c.pthread_mutex_lock(&self.mu);
        defer _ = std.c.pthread_mutex_unlock(&self.mu);
        if (comptime builtin.is_test) {
            if (self.inflight_handlers <= MAX_INFLIGHT_CBS) return;
            var ts: std.c.timespec = undefined;
            _ = std.c.clock_gettime(std.c.CLOCK.REALTIME, &ts);
            ts.sec += 30;
            while (self.inflight_handlers > MAX_INFLIGHT_CBS) {
                const rc = std.c.pthread_cond_timedwait(&self.cv, &self.mu, &ts);
                if (rc == .TIMEDOUT and self.inflight_handlers > MAX_INFLIGHT_CBS) {
                    const count = self.inflight_handlers;
                    _ = std.c.pthread_mutex_unlock(&self.mu);
                    std.debug.panic(
                        "HoldContext.waitForCapacity timed out after 30s: inflight_handlers={d} > cap={d} (ctx=0x{x})",
                        .{ count, MAX_INFLIGHT_CBS, @intFromPtr(self) },
                    );
                }
            }
        } else {
            while (self.inflight_handlers > MAX_INFLIGHT_CBS) {
                mem_diag.noteWaitForCapacityBlock();
                _ = std.c.pthread_cond_wait(&self.cv, &self.mu);
            }
        }
    }

    pub fn dropEpoch(self: *HoldContext) u64 {
        _ = std.c.pthread_mutex_lock(&self.mu);
        defer _ = std.c.pthread_mutex_unlock(&self.mu);
        return self.drop_epoch;
    }

    pub fn isFaulted(self: *HoldContext) bool {
        _ = std.c.pthread_mutex_lock(&self.mu);
        defer _ = std.c.pthread_mutex_unlock(&self.mu);
        return self.faulted;
    }

    pub fn beginHandler(self: *HoldContext) void {
        self.retain();
        _ = std.c.pthread_mutex_lock(&self.mu);
        self.inflight_handlers += 1;
        mem_diag.noteCbCommitted(self.inflight_handlers);
        _ = std.c.pthread_mutex_unlock(&self.mu);
    }

    /// Notify reuse/backpressure waiters after a batch of holds has been dropped.
    pub fn notifyDrops(self: *HoldContext) void {
        _ = std.c.pthread_mutex_lock(&self.mu);
        self.drop_epoch += 1;
        _ = std.c.pthread_cond_broadcast(&self.cv);
        _ = std.c.pthread_mutex_unlock(&self.mu);
    }

    /// Marks this context faulted under `mu` and broadcasts `cv` so any current or future
    /// waiter in `waitGpuHoldsZero` / `waitForDropAfter` wakes immediately instead of hanging.
    pub fn markFaulted(self: *HoldContext) void {
        _ = std.c.pthread_mutex_lock(&self.mu);
        self.faulted = true;
        self.drop_epoch += 1;
        _ = std.c.pthread_cond_broadcast(&self.cv);
        _ = std.c.pthread_mutex_unlock(&self.mu);
    }

    /// Very last action of every completed handler: decrements `inflight_handlers` under `mu`,
    /// broadcasts waiters, unlocks `mu`, and releases `beginHandler`'s ref strictly AFTER unlock.
    pub fn endHandler(self: *HoldContext) void {
        _ = std.c.pthread_mutex_lock(&self.mu);
        std.debug.assert(self.inflight_handlers > 0);
        self.inflight_handlers -= 1;
        self.drop_epoch += 1;
        _ = std.c.pthread_cond_broadcast(&self.cv);
        if (comptime builtin.is_test) {
            if (g_test_end_handler_hook.load(.acquire)) |hook| hook();
        }
        _ = std.c.pthread_mutex_unlock(&self.mu);
        self.unref();
    }

    /// Blocks until `hold.gpu_holds == 0` (used by `Hold.waitForReuse`).
    /// Re-checks `self.faulted` before sleeping and on every wakeup so a waiter already asleep
    /// when a wait fails wakes up and returns `Error.CommandBufferExecutionFailed`.
    pub fn waitGpuHoldsZero(self: *HoldContext, hold: *const Hold) Error!void {
        _ = std.c.pthread_mutex_lock(&self.mu);
        defer _ = std.c.pthread_mutex_unlock(&self.mu);
        while (hold.gpu_holds.load(.acquire) > 0) {
            if (self.faulted) return Error.CommandBufferExecutionFailed;
            _ = std.c.pthread_cond_wait(&self.cv, &self.mu);
        }
    }

    /// Blocks until at least one drop advances `drop_epoch` past `seen_epoch`, OR no handlers
    /// remain in flight / context is faulted (used by `SlabPool` backpressure).
    pub fn waitForDropAfter(self: *HoldContext, seen_epoch: u64) bool {
        _ = std.c.pthread_mutex_lock(&self.mu);
        defer _ = std.c.pthread_mutex_unlock(&self.mu);
        while (self.drop_epoch == seen_epoch and self.inflight_handlers > 0 and !self.faulted) {
            _ = std.c.pthread_cond_wait(&self.cv, &self.mu);
        }
        return self.drop_epoch != seen_epoch;
    }

    /// Blocks under `mu` until every in-flight completion handler on this `Context` has finished
    /// its locked decrement and broadcast (`inflight_handlers == 0`). Zero lock-free fast path.
    pub fn waitForInflightHandlers(self: *HoldContext) void {
        _ = std.c.pthread_mutex_lock(&self.mu);
        defer _ = std.c.pthread_mutex_unlock(&self.mu);
        while (self.inflight_handlers > 0) {
            _ = std.c.pthread_cond_wait(&self.cv, &self.mu);
        }
    }
};

/// Permanently valid static fallback `HoldContext` for callers without a `Context`
/// (never destroyed or freed).
var g_fallback_hold_ctx: HoldContext = .{ .is_static = true };

pub fn fallbackContext() *HoldContext {
    return &g_fallback_hold_ctx;
}

/// Inline-fast, heap-spilling deduplicated list of `*Hold` owned by a `CommandBuffer`.
/// Typical command buffers hold <= 32 unique resources with zero heap allocation; larger CBs
/// spill cleanly to `c_allocator`.
pub const HoldList = struct {
    pub const INLINE_CAP: usize = 32;

    inline_items: [INLINE_CAP]*Hold = undefined,
    len: usize = 0,
    overflow: std.ArrayListUnmanaged(*Hold) = .empty,

    pub fn count(self: *const HoldList) usize {
        return self.len + self.overflow.items.len;
    }

    pub fn contains(self: *const HoldList, h: *Hold) bool {
        for (self.inline_items[0..self.len]) |it| {
            if (it == h) return true;
        }
        for (self.overflow.items) |it| {
            if (it == h) return true;
        }
        return false;
    }

    /// Deduplicated append; calls `h.acquireOpen()` only on the first insertion into this CB.
    pub fn appendOpen(self: *HoldList, h: *Hold) Error!void {
        if (self.contains(h)) return;
        if (self.len < INLINE_CAP) {
            self.inline_items[self.len] = h;
            self.len += 1;
        } else {
            self.overflow.append(std.heap.c_allocator, h) catch return Error.OutOfMemory;
        }
        h.acquireOpen();
    }

    pub fn promoteAllOpenToGpu(self: *HoldList) void {
        for (self.inline_items[0..self.len]) |h| h.promoteOpenToGpu();
        for (self.overflow.items) |h| h.promoteOpenToGpu();
    }

    /// Drop all open (uncommitted) holds and free any overflow storage.
    pub fn releaseAllOpen(self: *HoldList) void {
        for (self.inline_items[0..self.len]) |h| h.releaseOpen();
        for (self.overflow.items) |h| h.releaseOpen();
        self.len = 0;
        self.overflow.deinit(std.heap.c_allocator);
        self.overflow = .empty;
    }

    /// Drop all committed GPU holds and free any overflow storage.
    /// Retains each touched `HoldContext` before releasing its hold so `notifyDrops()` always
    /// runs on a live `HoldContext`, and releases that ref strictly AFTER the wake (no cap).
    pub fn releaseAllGpu(self: *HoldList, hc: *HoldContext) void {
        const had_any = (self.len > 0 or self.overflow.items.len > 0);
        var seen: [8]*HoldContext = undefined;
        var n_seen: usize = 0;

        if (had_any) {
            hc.retain();
            seen[0] = hc;
            n_seen = 1;
        }

        for (self.inline_items[0..self.len]) |h| {
            const hctx = h.ctx;
            hctx.retain();
            if (h.releaseGpu()) {
                recordOrNotifyAndUnref(&seen, &n_seen, hctx);
            } else {
                hctx.unref();
            }
        }
        for (self.overflow.items) |h| {
            const hctx = h.ctx;
            hctx.retain();
            if (h.releaseGpu()) {
                recordOrNotifyAndUnref(&seen, &n_seen, hctx);
            } else {
                hctx.unref();
            }
        }
        self.len = 0;
        self.overflow.deinit(std.heap.c_allocator);
        self.overflow = .empty;

        for (seen[0..n_seen]) |ctx| {
            ctx.notifyDrops();
            ctx.unref();
        }
    }

    /// Called ONLY from the completion trampoline on `CMD_STATUS_NOT_TERMINAL` (`-2`): leaves
    /// every hold's `refs` and `gpu_holds` untouched (deliberate safe leak because GPU completion
    /// is unproven), marks `faulted = true` and broadcasts `cv` on `hc` and every distinct
    /// `h.ctx` in the hold list (unbounded, no cap), then frees only the overflow list buffer.
    pub fn markAllFaulted(self: *HoldList, hc: *HoldContext) void {
        if (self.len == 0 and self.overflow.items.len == 0) {
            hc.markFaulted();
            return;
        }
        var seen: [8]*HoldContext = undefined;
        var n_seen: usize = 1;
        seen[0] = hc;

        for (self.inline_items[0..self.len]) |h| {
            recordOrMarkFaulted(&seen, &n_seen, h.ctx);
        }
        for (self.overflow.items) |h| {
            recordOrMarkFaulted(&seen, &n_seen, h.ctx);
        }

        // Discard only our pointer list without dropping the holds themselves.
        self.len = 0;
        self.overflow.deinit(std.heap.c_allocator);
        self.overflow = .empty;

        for (seen[0..n_seen]) |ctx| {
            ctx.markFaulted();
        }
    }

    /// Transfers one retained ref on `ctx` into `buf`, drops it if duplicate, or immediately
    /// notifies and unrefs on overflow so no context is ever skipped.
    fn recordOrNotifyAndUnref(buf: *[8]*HoldContext, len: *usize, ctx: *HoldContext) void {
        for (buf[0..len.*]) |existing| {
            if (existing == ctx) {
                ctx.unref();
                return;
            }
        }
        if (len.* < buf.len) {
            buf[len.*] = ctx;
            len.* += 1;
        } else {
            ctx.notifyDrops();
            ctx.unref();
        }
    }

    fn recordOrMarkFaulted(buf: *[8]*HoldContext, len: *usize, ctx: *HoldContext) void {
        for (buf[0..len.*]) |existing| {
            if (existing == ctx) return;
        }
        if (len.* < buf.len) {
            buf[len.*] = ctx;
            len.* += 1;
        } else {
            ctx.markFaulted();
        }
    }
};
