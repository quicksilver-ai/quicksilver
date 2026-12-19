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
    const REF_ONE: u64 = 1;
    const OPEN_ONE: u64 = @as(u64, 1) << 16;
    const GPU_ONE: u64 = @as(u64, 1) << 32;
    const FOREIGN_ONE: u64 = @as(u64, 1) << 48;
    /// Half-range guard (`32,767`) per 16-bit lane so even concurrent racing increments trigger a
    /// hard `@panic` across all build modes (including `ReleaseFast`) long before any lane can
    /// carry into an adjacent lane or wrap to 0.
    const MAX_LANE: u16 = 0x7FFF;

    /// Packs ALL FOUR counters into one 64-bit atomic:
    /// - bits  0..15: `refs: u16`
    /// - bits 16..31: `open_holds: u16`
    /// - bits 32..47: `gpu_holds: u16`
    /// - bits 48..63: `foreign_holds: u16`
    ///
    /// Structural lifetime invariant (fixes post-release UAF by construction): every Hold release
    /// (`release`, `releaseOpenWithKind`, `releaseGpuWithKind`) executes ONE single atomic RMW
    /// over every counter it changes, and NOTHING reads or writes `self` after that RMW except
    /// the sole drop owner (`prev_refs == 1`).
    state: std.atomic.Value(u64) = .init(REF_ONE),
    /// Set by MemPool before dropping its pool reference on a busy slab; `BufferHold.drop`
    /// subtracts `len` from `ctx.inflight_dead_bytes` iff this flag is set.
    counted: std.atomic.Value(bool) = .init(false),
    drop_fn: DropFn,
    /// Owning `HoldContext` (the sole decider for waking reuse waiters when `gpu_holds` reaches 0).
    /// Retained by `Hold.init` and released as the last touch on drop.
    ctx: *HoldContext,

    pub fn init(drop_fn: DropFn, ctx: *HoldContext) Hold {
        ctx.retain();
        return .{
            .state = .init(REF_ONE),
            .counted = .init(false),
            .drop_fn = drop_fn,
            .ctx = ctx,
        };
    }

    /// Comptime-usable initializer bound to the static fallback `HoldContext` (which is never freed).
    pub fn initFallback(drop_fn: DropFn) Hold {
        return .{
            .state = .init(REF_ONE),
            .counted = .init(false),
            .drop_fn = drop_fn,
            .ctx = &g_fallback_hold_ctx,
        };
    }

    /// Increment total reference count (CPU or command-buffer ownership).
    pub fn retain(self: *Hold) void {
        const prev = self.state.fetchAdd(REF_ONE, .monotonic);
        const prev_refs: u16 = @truncate(prev);
        if (prev_refs == 0 or prev_refs >= MAX_LANE) {
            @branchHint(.unlikely);
            @panic("Hold.retain: refcount zero or overflow");
        }
    }

    /// Decrement total reference count; invokes `drop_fn(self)` on the 1 -> 0 transition and
    /// releases this hold's reference on `self.ctx` strictly afterwards.
    pub fn release(self: *Hold) void {
        const prev = self.state.fetchSub(REF_ONE, .acq_rel);
        const prev_refs: u16 = @truncate(prev);
        if (prev_refs == 0) {
            @branchHint(.unlikely);
            @panic("Hold.release: refcount underflow");
        }
        if (prev_refs == 1) {
            const hc = self.ctx;
            self.drop_fn(self);
            hc.unref();
        }
    }

    pub fn refCount(self: *const Hold) u32 {
        return @as(u16, @truncate(self.state.load(.acquire)));
    }

    pub fn openCount(self: *const Hold) u32 {
        return @as(u16, @truncate(self.state.load(.acquire) >> 16));
    }

    pub fn gpuCount(self: *const Hold) u32 {
        return @as(u16, @truncate(self.state.load(.acquire) >> 32));
    }

    pub fn foreignCount(self: *const Hold) u32 {
        return @as(u16, @truncate(self.state.load(.acquire) >> 48));
    }

    pub fn isIdle(self: *const Hold) bool {
        return @as(u32, @truncate(self.state.load(.acquire) >> 16)) == 0;
    }

    /// Single-load consistent snapshot: `refs == 1 and open == 0 and gpu == 0 and foreign == 0`.
    pub fn isSoleIdle(self: *const Hold) bool {
        return self.state.load(.acquire) == REF_ONE;
    }

    /// Called by `HoldList` when a resource is first added to a recording/encoding CB.
    /// Foreign (non-timeline) CBs also raise `foreign_holds` in the same atomic RMW.
    /// Private so external callers cannot pass a literal `true` to bypass `MP-2`.
    fn acquireOpenWithKind(self: *Hold, is_timeline: bool) void {
        const prev = if (is_timeline)
            self.state.fetchAdd(REF_ONE + OPEN_ONE, .monotonic)
        else
            self.state.fetchAdd(REF_ONE + OPEN_ONE + FOREIGN_ONE, .release);
        const prev_refs: u16 = @truncate(prev);
        const prev_open: u16 = @truncate(prev >> 16);
        const prev_foreign: u16 = @truncate(prev >> 48);
        if (prev_refs == 0 or prev_refs >= MAX_LANE or prev_open >= MAX_LANE or (!is_timeline and prev_foreign >= MAX_LANE)) {
            @branchHint(.unlikely);
            @panic("Hold.acquireOpenWithKind: counter zero or overflow");
        }
    }

    pub fn acquireOpen(self: *Hold) void {
        self.acquireOpenWithKind(false);
    }

    /// Called by `HoldList.releaseAllOpen` when an uncommitted CB is discarded.
    /// Single RMW over `(refs, open_holds, foreign_holds)`; never touches `self` afterwards
    /// unless `prev_refs == 1`.
    fn releaseOpenWithKind(self: *Hold, is_timeline: bool) void {
        const delta: u64 = if (is_timeline) (REF_ONE + OPEN_ONE) else (REF_ONE + OPEN_ONE + FOREIGN_ONE);
        const prev = self.state.fetchSub(delta, .acq_rel);
        const prev_refs: u16 = @truncate(prev);
        const prev_open: u16 = @truncate(prev >> 16);
        const prev_foreign: u16 = @truncate(prev >> 48);
        if (prev_refs == 0 or prev_open == 0 or (!is_timeline and prev_foreign == 0)) {
            @branchHint(.unlikely);
            @panic("Hold.releaseOpenWithKind: counter underflow");
        }
        if (prev_refs == 1) {
            const hc = self.ctx;
            self.drop_fn(self);
            hc.unref();
        }
    }

    pub fn releaseOpen(self: *Hold) void {
        self.releaseOpenWithKind(false);
    }

    /// Called by `CommandBuffer.commitAsync` to transfer an open hold into an
    /// in-flight GPU hold in one atomic RMW (keeps `refs` and `foreign_holds` unchanged).
    pub fn promoteOpenToGpu(self: *Hold) void {
        const prev = self.state.fetchAdd(GPU_ONE - OPEN_ONE, .release);
        const prev_open: u16 = @truncate(prev >> 16);
        const prev_gpu: u16 = @truncate(prev >> 32);
        if (prev_open == 0 or prev_gpu >= MAX_LANE) {
            @branchHint(.unlikely);
            @panic("Hold.promoteOpenToGpu: open underflow or gpu overflow");
        }
    }

    /// Called by the completion trampoline after a terminal GPU completion (`status != CMD_STATUS_NOT_TERMINAL`).
    /// Single RMW over `(refs, gpu_holds, foreign_holds)`; returns `true` if `gpu_holds` reached 0.
    /// Nothing reads or writes `self` after the RMW unless `prev_refs == 1` (sole drop owner).
    fn releaseGpuWithKind(self: *Hold, is_timeline: bool) bool {
        const delta: u64 = if (is_timeline) (REF_ONE + GPU_ONE) else (REF_ONE + GPU_ONE + FOREIGN_ONE);
        const prev = self.state.fetchSub(delta, .acq_rel);
        const prev_refs: u16 = @truncate(prev);
        const prev_gpu: u16 = @truncate(prev >> 32);
        const prev_foreign: u16 = @truncate(prev >> 48);
        if (prev_refs == 0 or prev_gpu == 0 or (!is_timeline and prev_foreign == 0)) {
            @branchHint(.unlikely);
            @panic("Hold.releaseGpuWithKind: counter underflow");
        }
        const hit_zero = (prev_gpu == 1);
        if (prev_refs == 1) {
            const hc = self.ctx;
            self.drop_fn(self);
            hc.unref();
        }
        return hit_zero;
    }

    pub fn releaseGpu(self: *Hold) bool {
        return self.releaseGpuWithKind(false);
    }

    /// Core in-place reuse gate:
    /// - Refuses with `Error.Busy` if any open (uncommitted) CB holds this resource (`open_holds > 0`),
    ///   preventing a thread from deadlocking waiting on its own uncommitted encoder.
    /// - Otherwise waits on `self.ctx` until all committed GPU CBs holding this resource finish
    ///   (`gpu_holds == 0`), or returns `Error.CommandBufferExecutionFailed` if `self.ctx` is faulted.
    pub fn waitForReuse(self: *const Hold) Error!void {
        const s = self.state.load(.acquire);
        if (@as(u16, @truncate(s >> 16)) > 0) return Error.Busy;
        if (@as(u16, @truncate(s >> 32)) == 0) return;
        try self.ctx.waitGpuHoldsZero(self);
        if (self.openCount() > 0) return Error.Busy;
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
    /// Dedicated lock solely for the shutdown (`closeResidency`) / deferred-drop
    /// (`evictResidencyIfOpen`) pair, ordered `residency_mu -> rs->mu`, so `hc.mu` stays a leaf.
    residency_mu: std.c.pthread_mutex_t = std.c.PTHREAD_MUTEX_INITIALIZER,
    residency_open: bool = true,
    refs: std.atomic.Value(u32) = .init(1),
    is_static: bool = false,
    inflight_handlers: u32 = 0,
    drop_epoch: u64 = 0,
    /// One-way monotonic flag: written ONLY under `mu` in `markFaulted()` (`.release`), read
    /// lock-free via `isFaulted()` (`.acquire`) so MemPool's hot acquire path never locks `hc.mu`.
    faulted: std.atomic.Value(bool) = .init(false),
    /// Bytes of MemPool-evicted/unpooled slabs still kept alive by in-flight CB holds
    /// (added before pool drop when `Hold.counted` is set, subtracted in `BufferHold.drop`).
    inflight_dead_bytes: std.atomic.Value(usize) = .init(0),

    pub fn create() Error!*HoldContext {
        registerDiagAtexit();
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
            _ = std.c.pthread_mutex_destroy(&self.residency_mu);
            std.heap.c_allocator.destroy(self);
        }
    }

    pub fn addInflightDeadBytes(self: *HoldContext, bytes: usize) void {
        const cur = self.inflight_dead_bytes.fetchAdd(bytes, .acq_rel) + bytes;
        _ = g_diag_dead_bytes_hwm.fetchMax(cur, .monotonic);
    }

    pub fn subInflightDeadBytes(self: *HoldContext, bytes: usize) void {
        const prev = self.inflight_dead_bytes.fetchSub(bytes, .acq_rel);
        std.debug.assert(prev >= bytes);
    }

    pub fn inflightDeadBytes(self: *const HoldContext) usize {
        return self.inflight_dead_bytes.load(.acquire);
    }

    /// Called during `Context.deinit` strictly before releasing the queue/residency set so any
    /// later foreign-CB `BufferHold.drop` skips residency eviction and never touches freed state.
    pub fn closeResidency(self: *HoldContext) void {
        _ = std.c.pthread_mutex_lock(&self.residency_mu);
        self.residency_open = false;
        _ = std.c.pthread_mutex_unlock(&self.residency_mu);
    }

    /// Evict and commit a slab's residency entry iff the owning queue's residency state is still
    /// open (ordered `residency_mu -> rs->mu`; never acquires `hc.mu`).
    pub fn evictResidencyIfOpen(
        self: *HoldContext,
        queue_raw: *anyopaque,
        buf_raw: *anyopaque,
        remove_fn: *const fn (*anyopaque, *anyopaque) void,
        commit_fn: *const fn (*anyopaque) void,
    ) void {
        _ = std.c.pthread_mutex_lock(&self.residency_mu);
        if (self.residency_open) {
            remove_fn(queue_raw, buf_raw);
            commit_fn(queue_raw);
        }
        _ = std.c.pthread_mutex_unlock(&self.residency_mu);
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
            if (self.inflight_handlers > MAX_INFLIGHT_CBS) {
                _ = g_diag_wait_cap_blocks.fetchAdd(1, .monotonic);
                while (self.inflight_handlers > MAX_INFLIGHT_CBS) {
                    _ = std.c.pthread_cond_wait(&self.cv, &self.mu);
                }
            }
        }
    }

    pub fn dropEpoch(self: *HoldContext) u64 {
        _ = std.c.pthread_mutex_lock(&self.mu);
        defer _ = std.c.pthread_mutex_unlock(&self.mu);
        return self.drop_epoch;
    }

    pub fn isFaulted(self: *const HoldContext) bool {
        return self.faulted.load(.acquire);
    }

    pub fn beginHandler(self: *HoldContext) u32 {
        self.retain();
        _ = std.c.pthread_mutex_lock(&self.mu);
        self.inflight_handlers += 1;
        const depth = self.inflight_handlers;
        _ = std.c.pthread_mutex_unlock(&self.mu);
        _ = g_diag_committed_cbs.fetchAdd(1, .monotonic);
        _ = g_diag_inflight_hwm.fetchMax(depth, .monotonic);
        return depth;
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
        self.faulted.store(true, .release);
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
        while (hold.gpuCount() > 0) {
            if (self.faulted.load(.acquire)) return Error.CommandBufferExecutionFailed;
            _ = std.c.pthread_cond_wait(&self.cv, &self.mu);
        }
    }

    /// Blocks until at least one drop advances `drop_epoch` past `seen_epoch`, OR no handlers
    /// remain in flight / context is faulted (used by `SlabPool` backpressure).
    pub fn waitForDropAfter(self: *HoldContext, seen_epoch: u64) bool {
        _ = std.c.pthread_mutex_lock(&self.mu);
        defer _ = std.c.pthread_mutex_unlock(&self.mu);
        while (self.drop_epoch == seen_epoch and self.inflight_handlers > 0 and !self.faulted.load(.acquire)) {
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
/// Typical decode command buffers hold <= 64 unique resources with zero heap allocation; larger CBs
/// spill cleanly to `c_allocator`. A 64-bit 2-bit bloom filter skips linear scans on distinct adds.
pub const HoldList = struct {
    pub const INLINE_CAP: usize = 64;

    inline_items: [INLINE_CAP]*Hold = undefined,
    len: usize = 0,
    bloom: u64 = 0,
    overflow: std.ArrayListUnmanaged(*Hold) = .empty,
    /// True iff this CB was begun on `ActiveStream`'s timeline (`beginTimelineWithHoldContext`).
    /// Foreign CBs (`false`) raise/lower `Hold.foreign_holds` from first bind to completion/abort.
    is_timeline: bool = false,

    inline fn bloomMask(h: *const Hold) u64 {
        const x = @intFromPtr(h);
        const b1: u6 = @truncate((x >> 5) ^ (x >> 13));
        const b2: u6 = @truncate((x >> 9) ^ (x >> 19));
        return (@as(u64, 1) << b1) | (@as(u64, 1) << b2);
    }

    pub fn count(self: *const HoldList) usize {
        return self.len + self.overflow.items.len;
    }

    pub fn contains(self: *const HoldList, h: *Hold) bool {
        const mask = bloomMask(h);
        if ((self.bloom & mask) != mask) return false;
        for (self.inline_items[0..self.len]) |it| {
            if (it == h) return true;
        }
        for (self.overflow.items) |it| {
            if (it == h) return true;
        }
        return false;
    }

    /// Deduplicated append; calls `h.acquireOpenWithKind(self.is_timeline)` only on first insertion.
    pub fn appendOpen(self: *HoldList, h: *Hold) Error!void {
        const mask = bloomMask(h);
        if ((self.bloom & mask) == mask) {
            for (self.inline_items[0..self.len]) |it| {
                if (it == h) return;
            }
            for (self.overflow.items) |it| {
                if (it == h) return;
            }
        }
        if (self.len < INLINE_CAP) {
            self.inline_items[self.len] = h;
            self.len += 1;
        } else {
            self.overflow.append(std.heap.c_allocator, h) catch return Error.OutOfMemory;
        }
        self.bloom |= mask;
        h.acquireOpenWithKind(self.is_timeline);
    }

    /// Move populated entries (`0..len`) into `dst` without copying unused inline slots.
    pub fn moveInto(self: *HoldList, dst: *HoldList) void {
        if (self.len > 0) {
            @memcpy(dst.inline_items[0..self.len], self.inline_items[0..self.len]);
        }
        dst.len = self.len;
        dst.bloom = self.bloom;
        dst.overflow = self.overflow;
        dst.is_timeline = self.is_timeline;
        self.len = 0;
        self.bloom = 0;
        self.overflow = .empty;
        self.is_timeline = false;
    }

    pub fn promoteAllOpenToGpu(self: *HoldList) void {
        for (self.inline_items[0..self.len]) |h| h.promoteOpenToGpu();
        for (self.overflow.items) |h| h.promoteOpenToGpu();
    }

    /// Drop all open (uncommitted) holds and free any overflow storage.
    pub fn releaseAllOpen(self: *HoldList) void {
        for (self.inline_items[0..self.len]) |h| h.releaseOpenWithKind(self.is_timeline);
        for (self.overflow.items) |h| h.releaseOpenWithKind(self.is_timeline);
        self.len = 0;
        self.bloom = 0;
        self.overflow.deinit(std.heap.c_allocator);
        self.overflow = .empty;
    }

    /// Drop all committed GPU holds and free any overflow storage, notifying `hc` and every
    /// foreign touched `HoldContext`.
    pub fn releaseAllGpu(self: *HoldList, hc: *HoldContext) void {
        self.releaseAllGpuImpl(hc, true);
    }

    /// Completion-trampoline variant: drops all committed GPU holds and notifies any *foreign*
    /// `HoldContext` (`hctx != hc`), while deferring `hc`'s own wake to `hc.endHandler()` (which
    /// runs immediately after and wakes waiters ONCE with `inflight_handlers` already decremented,
    /// avoiding a guaranteed spurious wakeup on `waitForCapacity()`).
    pub fn releaseAllGpuDeferOwnerNotify(self: *HoldList, hc: *HoldContext) void {
        self.releaseAllGpuImpl(hc, false);
    }

    fn releaseAllGpuImpl(self: *HoldList, hc: *HoldContext, notify_owner: bool) void {
        const had_any = (self.len > 0 or self.overflow.items.len > 0);
        const is_tl = self.is_timeline;
        var seen: [8]*HoldContext = undefined;
        var n_seen: usize = 0;

        if (had_any and notify_owner) {
            hc.retain();
            seen[0] = hc;
            n_seen = 1;
        }

        for (self.inline_items[0..self.len]) |h| {
            const hctx = h.ctx;
            if (hctx == hc) {
                // `hc` is already retained by caller (`beginHandler` or `commitAsync`); skip
                // redundant retain/unref atomics on the dominant same-context decode path.
                _ = h.releaseGpuWithKind(is_tl);
            } else {
                hctx.retain();
                if (h.releaseGpuWithKind(is_tl)) {
                    recordOrNotifyAndUnref(&seen, &n_seen, hctx);
                } else {
                    hctx.unref();
                }
            }
        }
        for (self.overflow.items) |h| {
            const hctx = h.ctx;
            if (hctx == hc) {
                _ = h.releaseGpuWithKind(is_tl);
            } else {
                hctx.retain();
                if (h.releaseGpuWithKind(is_tl)) {
                    recordOrNotifyAndUnref(&seen, &n_seen, hctx);
                } else {
                    hctx.unref();
                }
            }
        }
        self.len = 0;
        self.bloom = 0;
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
        self.bloom = 0;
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

// ── Lightweight process-wide `[qs-mem-diag]` high-water counters (zero new types, non-test only) ──

extern "c" fn atexit(func: *const fn () callconv(.c) void) c_int;

var g_diag_atexit_registered: std.atomic.Value(bool) = .init(false);
var g_diag_dumped: std.atomic.Value(bool) = .init(false);
var g_diag_dead_bytes_hwm: std.atomic.Value(usize) = .init(0);
var g_diag_inflight_hwm: std.atomic.Value(u32) = .init(0);
var g_diag_committed_cbs: std.atomic.Value(u64) = .init(0);
var g_diag_wait_cap_blocks: std.atomic.Value(u64) = .init(0);

fn registerDiagAtexit() void {
    if (comptime builtin.is_test) return;
    if (!g_diag_atexit_registered.swap(true, .acq_rel)) {
        _ = atexit(&dumpDiagOnceC);
    }
}

fn dumpDiagOnceC() callconv(.c) void {
    dumpMemDiagOnce();
}

/// Print MemPool dead-bytes high-water and in-flight CB depth counters once at runtime teardown or
/// process exit in non-test builds.
pub fn dumpMemDiagOnce() void {
    if (comptime builtin.is_test) return;
    const cbs = g_diag_committed_cbs.load(.monotonic);
    const dead_hwm = g_diag_dead_bytes_hwm.load(.monotonic);
    if (cbs == 0 and dead_hwm == 0) return;
    if (g_diag_dumped.swap(true, .acq_rel)) return;
    const dead_mib = @as(f64, @floatFromInt(dead_hwm)) / (1024.0 * 1024.0);
    std.debug.print(
        "[qs-mem-diag] MemPool: dead_pinned_hwm={d:.1} MiB ({d} B) | CBs: committed={d} inflight_hwm={d} wait_cap_blocks={d}\n",
        .{
            dead_mib,
            dead_hwm,
            cbs,
            g_diag_inflight_hwm.load(.monotonic),
            g_diag_wait_cap_blocks.load(.monotonic),
        },
    );
}
