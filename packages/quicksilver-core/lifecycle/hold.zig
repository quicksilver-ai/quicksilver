//! Single-owner GPU resource lifetime (`Hold`) and in-place reuse gate (`HoldContext`).
//!
//! Lifetime model:
//! - Every GPU-bound resource (`ArrayBox`, `Arena`, `WrapCache` entry, `Buffer`, `NativeGraph`
//!   resources, `Readback`) embeds a `Hold` with:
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
const device_facts = @import("../device_facts.zig");
const Error = types.Error;
const MemoryLedger = device_facts.MemoryLedger;

pub const DropFn = *const fn (*Hold) void;
pub const TestEndHandlerHook = *const fn () void;
pub const TestWithOwnerHook = *const fn () void;
pub const ResidencyMutFn = *const fn (*anyopaque, *anyopaque) void;
pub const ResidencyCommitFn = *const fn (*anyopaque) void;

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

// Test-only hook invoked inside `HoldContext.withOwner` strictly after acquiring the reader
// count and before calling `f(ctx)` (for H4 deterministic pause during `closeOwner`).
var g_test_with_owner_hook: if (builtin.is_test) std.atomic.Value(?TestWithOwnerHook) else void =
    if (builtin.is_test) .init(null) else {};

pub fn setTestWithOwnerHookForTest(hook: ?TestWithOwnerHook) void {
    comptime {
        if (!builtin.is_test) @compileError("setTestWithOwnerHookForTest is test-only");
    }
    g_test_with_owner_hook.store(hook, .release);
}

threadlocal var tls_in_owner_section: u32 = 0;

/// Intrusive atomic reference count and GPU in-use gate embedded in every GPU-visible resource.
pub const Hold = struct {
    // Erratum r3.1 lane layout (32 + 10 + 12 + 10 = 64 bits):
    // - bits  0..31: `refs`          (32-bit, half-range panic at 2^31 -> MAX_REFS = 2^31 - 1)
    // - bits 32..41: `open_holds`    (10-bit, half-range panic at 512  -> MAX_OPEN = 511)
    // - bits 42..53: `gpu_holds`     (12-bit, half-range panic at 2048 -> MAX_GPU = 2047; extra bits cover D4 leaks)
    // - bits 54..63: `foreign_holds` (10-bit, half-range panic at 512  -> MAX_FOREIGN = 511)
    const OPEN_SHIFT: u6 = 32;
    const GPU_SHIFT: u6 = 42;
    const FOREIGN_SHIFT: u6 = 54;

    const OPEN_MASK: u32 = 0x3FF; // 10 bits
    const GPU_MASK: u32 = 0xFFF; // 12 bits
    const FOREIGN_MASK: u32 = 0x3FF; // 10 bits

    const REF_ONE: u64 = 1;
    const OPEN_ONE: u64 = @as(u64, 1) << OPEN_SHIFT;
    const GPU_ONE: u64 = @as(u64, 1) << GPU_SHIFT;
    const FOREIGN_ONE: u64 = @as(u64, 1) << FOREIGN_SHIFT;
    /// Bitmask covering `open_holds` (bits 32..41) and `gpu_holds` (bits 42..53), excluding `foreign_holds`.
    const ACTIVE_MASK: u64 = (@as(u64, OPEN_MASK) << OPEN_SHIFT) | (@as(u64, GPU_MASK) << GPU_SHIFT);

    /// Hard half-range guards across all build modes (including `ReleaseFast`) so no lane can
    /// carry into an adjacent lane or wrap to 0. `HoldList.appendOpen` returns `Error.Busy`
    /// before exceeding `MAX_OPEN` / `MAX_FOREIGN` (511 concurrent uncommitted CBs per resource).
    pub const MAX_REFS: u32 = 0x7FFF_FFFF; // panics at 2^31
    pub const MAX_OPEN: u32 = 0x1FF; // 511; appendOpen returns Error.Busy at 512
    pub const MAX_GPU: u32 = 0x7FF; // 2047; panics at 2048
    pub const MAX_FOREIGN: u32 = 0x1FF; // 511; appendOpen returns Error.Busy at 512

    comptime {
        std.debug.assert(OPEN_SHIFT == 32);
        std.debug.assert(GPU_SHIFT == OPEN_SHIFT + 10);
        std.debug.assert(FOREIGN_SHIFT == GPU_SHIFT + 12);
        std.debug.assert(@as(u32, FOREIGN_SHIFT) + 10 == 64);
    }

    /// Packs ALL FOUR counters into one 64-bit atomic (32/10/12/10).
    ///
    /// Structural lifetime invariant (Clause 3 / zigcheck `OG-4`): every Hold release (`release`,
    /// `releaseOpenWithKind`, `releaseGpuWithKind`) executes ONE single atomic RMW over every
    /// counter it changes, and NOTHING reads or writes `self` after that RMW except the sole
    /// drop owner (`prev_refs == 1`).
    state: std.atomic.Value(u64) = .init(REF_ONE),
    /// Set by MemPool before dropping its pool reference on a busy slab; `BufferHold.drop`
    /// subtracts `len` from `ctx.inflight_dead_bytes` iff this flag is set.
    counted: std.atomic.Value(bool) = .init(false),
    /// Set by the first `abandon`.
    abandoned: std.atomic.Value(bool) = .init(false),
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

    /// Test-only comptime-usable initializer bound to the static fallback `HoldContext`
    /// (`#1121` P3: production callers MUST bind a real per-Context `HoldContext` via `Hold.init`).
    pub fn initFallback(drop_fn: DropFn) Hold {
        comptime {
            if (!builtin.is_test) @compileError("Hold.initFallback is test-only; bind a real per-Context HoldContext (#1121)");
        }
        return .{
            .state = .init(REF_ONE),
            .counted = .init(false),
            .drop_fn = drop_fn,
            .ctx = &g_fallback_hold_ctx,
        };
    }

    /// Test-only helper to position the 32-bit `refs` lane near `MAX_REFS` without 2^31 iterations.
    pub fn setRefsForTest(self: *Hold, new_refs: u32) void {
        comptime {
            if (!builtin.is_test) @compileError("setRefsForTest is test-only");
        }
        const upper = self.state.load(.acquire) & ~@as(u64, 0xFFFF_FFFF);
        self.state.store(upper | @as(u64, new_refs), .release);
    }

    /// Increment total reference count (CPU or command-buffer ownership).
    pub fn retain(self: *Hold) void {
        const prev = self.state.fetchAdd(REF_ONE, .monotonic);
        const prev_refs: u32 = @truncate(prev);
        if (prev_refs == 0 or prev_refs >= MAX_REFS) {
            @branchHint(.unlikely);
            @panic("Hold.retain: refcount zero or overflow");
        }
    }

    /// Decrement total reference count; invokes `drop_fn(self)` on the 1 -> 0 transition and
    /// releases this hold's reference on `self.ctx` strictly afterwards.
    pub fn release(self: *Hold) void {
        const prev = self.state.fetchSub(REF_ONE, .acq_rel);
        const prev_refs: u32 = @truncate(prev);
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
        return @as(u32, @truncate(self.state.load(.acquire)));
    }

    pub fn openCount(self: *const Hold) u32 {
        return @as(u32, @truncate(self.state.load(.acquire) >> OPEN_SHIFT)) & OPEN_MASK;
    }

    pub fn gpuCount(self: *const Hold) u32 {
        return @as(u32, @truncate(self.state.load(.acquire) >> GPU_SHIFT)) & GPU_MASK;
    }

    pub fn foreignCount(self: *const Hold) u32 {
        return @as(u32, @truncate(self.state.load(.acquire) >> FOREIGN_SHIFT)) & FOREIGN_MASK;
    }

    /// Single-load consistent snapshot of CPU-owned references (`refs - open_holds - gpu_holds`),
    /// immune to torn reads against concurrent GPU command-buffer completion handlers.
    pub fn cpuRefCount(self: *const Hold) u32 {
        const s = self.state.load(.acquire);
        const refs: u32 = @truncate(s);
        const open: u32 = @as(u32, @truncate(s >> OPEN_SHIFT)) & OPEN_MASK;
        const gpu: u32 = @as(u32, @truncate(s >> GPU_SHIFT)) & GPU_MASK;
        return refs -| open -| gpu;
    }

    pub fn isIdle(self: *const Hold) bool {
        return (self.state.load(.acquire) & ACTIVE_MASK) == 0;
    }

    /// Single-load consistent snapshot: `refs == 1 and open == 0 and gpu == 0 and foreign == 0`.
    pub fn isSoleIdle(self: *const Hold) bool {
        return self.state.load(.acquire) == REF_ONE;
    }

    /// Called by `HoldList.appendOpen` when a resource is first added to a recording/encoding CB.
    /// Foreign (non-timeline) CBs also raise `foreign_holds` in the same atomic RMW.
    /// Returns `Error.Busy` without modifying counters if `open_holds`, `foreign_holds` (for
    /// non-timeline CBs), or `refs` is already at its half-range cap (`MAX_OPEN` / `MAX_FOREIGN` = 511).
    /// Private so external callers cannot pass a literal `true` to bypass `MP-2`.
    fn tryAcquireOpenWithKind(self: *Hold, is_timeline: bool) Error!void {
        const delta: u64 = if (is_timeline) (REF_ONE + OPEN_ONE) else (REF_ONE + OPEN_ONE + FOREIGN_ONE);
        var cur = self.state.load(.monotonic);
        while (true) {
            const cur_refs: u32 = @truncate(cur);
            const cur_open: u32 = @as(u32, @truncate(cur >> OPEN_SHIFT)) & OPEN_MASK;
            const cur_foreign: u32 = @as(u32, @truncate(cur >> FOREIGN_SHIFT)) & FOREIGN_MASK;
            if (cur_refs == 0) {
                @branchHint(.unlikely);
                @panic("Hold.tryAcquireOpenWithKind: refcount zero");
            }
            if (cur_refs >= MAX_REFS or cur_open >= MAX_OPEN or (!is_timeline and cur_foreign >= MAX_FOREIGN)) {
                @branchHint(.unlikely);
                return Error.Busy;
            }
            const cas = if (is_timeline)
                self.state.cmpxchgWeak(cur, cur + delta, .monotonic, .monotonic)
            else
                self.state.cmpxchgWeak(cur, cur + delta, .release, .monotonic);
            if (cas) |actual| {
                cur = actual;
            } else {
                return;
            }
        }
    }

    pub fn acquireOpen(self: *Hold) void {
        self.tryAcquireOpenWithKind(false) catch @panic("Hold.acquireOpen: open or foreign hold cap exceeded");
    }

    /// Called by `HoldList.releaseAllOpen` when an uncommitted CB is discarded.
    /// Single RMW over `(refs, open_holds, foreign_holds)`; never touches `self` afterwards
    /// unless `prev_refs == 1`.
    fn releaseOpenWithKind(self: *Hold, is_timeline: bool) void {
        const delta: u64 = if (is_timeline) (REF_ONE + OPEN_ONE) else (REF_ONE + OPEN_ONE + FOREIGN_ONE);
        const prev = self.state.fetchSub(delta, .acq_rel);
        const prev_refs: u32 = @truncate(prev);
        const prev_open: u32 = @as(u32, @truncate(prev >> OPEN_SHIFT)) & OPEN_MASK;
        const prev_foreign: u32 = @as(u32, @truncate(prev >> FOREIGN_SHIFT)) & FOREIGN_MASK;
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
        const prev_open: u32 = @as(u32, @truncate(prev >> OPEN_SHIFT)) & OPEN_MASK;
        const prev_gpu: u32 = @as(u32, @truncate(prev >> GPU_SHIFT)) & GPU_MASK;
        if (prev_open == 0 or prev_gpu >= MAX_GPU) {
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
        const prev_refs: u32 = @truncate(prev);
        const prev_gpu: u32 = @as(u32, @truncate(prev >> GPU_SHIFT)) & GPU_MASK;
        const prev_foreign: u32 = @as(u32, @truncate(prev >> FOREIGN_SHIFT)) & FOREIGN_MASK;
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

    /// For work outside a command buffer that the GPU may still run, without a way to prove its end. The resource stays
    /// held for ever, and its context is lost. A second call changes nothing.
    pub fn abandon(self: *Hold) void {
        if (self.abandoned.swap(true, .acq_rel)) return;
        self.acquireOpen();
        self.promoteOpenToGpu();
        self.ctx.markFaulted();
    }

    /// Core in-place reuse gate:
    /// - Refuses with `Error.Busy` if any open (uncommitted) CB holds this resource (`open_holds > 0`),
    ///   preventing a thread from deadlocking waiting on its own uncommitted encoder.
    /// - Otherwise waits on `self.ctx` until all committed GPU CBs holding this resource finish
    ///   (`gpu_holds == 0`), or returns `Error.CommandBufferExecutionFailed` if `self.ctx` is faulted.
    pub fn waitForReuse(self: *const Hold) Error!void {
        const s = self.state.load(.acquire);
        if ((@as(u32, @truncate(s >> OPEN_SHIFT)) & OPEN_MASK) > 0) return Error.Busy;
        if ((@as(u32, @truncate(s >> GPU_SHIFT)) & GPU_MASK) == 0) return;
        try self.ctx.waitGpuHoldsZero(self);
        if (self.openCount() > 0) return Error.Busy;
    }
};

/// Static wiring policy for a GPU-visible resource (`#1121` G2).
pub const ResidencyPolicy = enum {
    allow,
    /// Never wires into any backend residency set (e.g. KV-cache buffers per `#1056` AC2).
    never,
};

/// Live residency membership state of a `ResidencySlot` (`#1121` G2).
pub const ResidencyState = enum(u8) {
    unwired,
    wired,
    /// Tracked in `HoldContext.residency_slots` for FIFO auto-rewire on `syncWiredToLedger()`.
    /// Entered both on budget-denied wire (when `WireOptions.on_deny == .track`) and when
    /// `syncWiredToLedger()` LIFO-unwires a previously `.wired` slot.
    denied_tracked,
};

/// Structural backing-accounting class derived from `GpuHold` (`#1121` P3, replacing raw caller bools).
pub const ResidencyAccounting = enum(u8) {
    /// Ephemeral/pooled/unreserved allocation: counted against both `wired_unreserved` and `wired_limit`.
    unreserved,
    /// Backing bytes already accounted in `MemoryLedger.reserved` (e.g., admitted safetensors windows):
    /// counted against `wired_limit` without double-counting against `reserved`.
    reserved_backed,

    pub inline fn isReservedBacked(self: ResidencyAccounting) bool {
        return self == .reserved_backed;
    }
};

/// Behavior when `HoldContext.wireSlot` is denied by `MemoryLedger` budget/limit.
pub const WireDenyPolicy = enum(u8) {
    /// Untrack the slot on deny (slabs, arenas, explicit wraps).
    untrack,
    /// Keep the slot tracked (`.denied_tracked`) so raising `wired_limit` auto-wires it
    /// (`.managed_payload` weights).
    track,
};

/// Options passed to `HoldContext.wireSlot` (`#1121` P3).
pub const WireOptions = struct {
    on_deny: WireDenyPolicy = .untrack,
    accounting: ResidencyAccounting = .unreserved,
};

/// Structured outcome of a residency eviction (`#1121` M06).
pub const EvictResult = struct {
    /// True iff the slot transitioned out of `.wired`.
    was_wired: bool,
    /// True iff it is safe to call `vt.bufferPurge` (either not wired, or removal + commit
    /// succeeded while the owner gate was open). False ONLY if `.wired` and `OWNER_CLOSED`.
    safe_to_purge: bool,
};

/// Embedded residency membership record owned by `GpuHold` and registered with its
/// `HoldContext`'s residency table (`#554`, `#1056`, `#1121`).
/// Enables dynamic `syncWiredToLedger` shrinking (unwiring live allocations down to `wired_limit`)
/// and growing (re-wiring tracked allocations when capacity returns) without heap allocations per
/// entry and with O(1) swap-remove on resource drop.
pub const ResidencySlot = struct {
    raw: ?*anyopaque = null,
    bytes: usize = 0,
    state: std.atomic.Value(ResidencyState) = .init(.unwired),
    tracked_atomic: std.atomic.Value(bool) = .init(false),
    tracked: bool = false,
    /// Structural backing-accounting class set by `HoldContext.wireSlot` from `GpuHold`.
    accounting: ResidencyAccounting = .unreserved,
    index: usize = 0,
    last_failed_epoch: std.atomic.Value(u64) = .init(0),

    pub inline fn isWired(self: *const ResidencySlot) bool {
        return self.state.load(.acquire) == .wired;
    }

    inline fn setStateLocked(self: *ResidencySlot, next: ResidencyState) void {
        self.state.store(next, .release);
    }
};

const UnwireMode = enum {
    /// Live drop / explicit eviction: untrack, call `evictResident(raw)` inside `withOwner`,
    /// transition state to `.unwired`, and release `ledger.wired`.
    evict_live,
    /// Dynamic shrink (`syncWiredToLedger`): keep tracked for future re-wiring, call
    /// `removeResidentNoCommit(raw)` (if refused, leave `.wired` intact and return false),
    /// transition state to `.denied_tracked`, and release `ledger.wired`.
    remove_no_commit,
};

/// Refcounted, pointer-stable per-`Context` synchronization hub for completed handlers,
/// in-place reuse gates, pool backpressure waiters, and teardown handler drain.
///
/// `HoldContext` is strictly a per-queue mechanism (`#1056` D1): all device memory and wired
/// residency budgets live exclusively on the non-optional `*MemoryLedger` passed to
/// `createForQueue` (`DeviceFacts.ledger`).
pub const HoldContext = struct {
    const OWNER_CLOSED: u32 = @as(u32, 1) << 31;
    const OWNER_COUNT_MASK: u32 = ~OWNER_CLOSED;

    /// Killable-reader owner gate (own cache line): MSB `OWNER_CLOSED` + 31-bit active reader count.
    /// `withOwner` increments via CAS while CLOSED is clear; `closeOwner` sets CLOSED and waits
    /// under `mu` until readers hit 0. Replaces `residency_mu` / `residency_open`.
    owner_users: std.atomic.Value(u32) align(64) = .init(0),
    mu: std.c.pthread_mutex_t = std.c.PTHREAD_MUTEX_INITIALIZER,
    cv: std.c.pthread_cond_t = std.c.PTHREAD_COND_INITIALIZER,
    refs: std.atomic.Value(u32) = .init(1),
    is_static: bool = false,
    inflight_handlers: u32 = 0,
    /// Lock-free mirror of `inflight_handlers` updated exclusively under `mu` in
    /// `beginHandler` / `endHandler`. Polled by `waitForCapacity`'s bounded spin on macOS
    /// without contending on `mu` (#1452).
    inflight_handlers_hint: std.atomic.Value(u32) = .init(0),
    /// Per-context bounded spin duration (ns) before `waitForCapacity` falls back to
    /// `pthread_cond_wait` on macOS (`0` = pure condvar wait, default for callers other than quickmlx).
    capacity_spin_ns: std.atomic.Value(u64) = .init(0),
    drop_epoch: u64 = 0,
    /// One-way monotonic flag: written ONLY under `mu` in `markFaulted()` (`.release`), read
    /// lock-free via `isFaulted()` (`.acquire`) so MemPool's hot acquire path never locks `hc.mu`.
    faulted: std.atomic.Value(bool) = .init(false),
    /// Bytes of MemPool-evicted/unpooled slabs still kept alive by in-flight CB holds
    /// (added before pool drop when `Hold.counted` is set, subtracted in `BufferHold.drop`).
    inflight_dead_bytes: std.atomic.Value(usize) = .init(0),
    /// Single per-device budget owner (`DeviceFacts.ledger`, `#1056`). Non-null for every
    /// `createForQueue` context; `null` only on the static `fallbackContext()` (which never wires).
    ledger: ?*MemoryLedger = null,
    /// Optional test-only ledger owned by `HoldContext.create()` (destroyed in `unref`).
    /// Tracked with a separate bool instead of `?MemoryLedger` so null checks never copy
    /// a mutex/atomic-bearing struct by value.
    has_owned_test_ledger: bool = false,
    owned_test_ledger: MemoryLedger = undefined,
    /// Mutex protecting `residency_slots` and queue residency transitions
    /// (lock order: `MemPool.mu -> HoldContext.residency_mu -> MemoryLedger.mu` (leaf) and
    /// `HoldContext.residency_mu -> HoldContext.mu` via `withOwner` wake path only).
    residency_mu: std.c.pthread_mutex_t = std.c.PTHREAD_MUTEX_INITIALIZER,
    /// Live tracked `ResidencySlot`s (both currently wired and unwired-awaiting-growth).
    /// Every slot MUST be removed via `evictSlot` / `clearSlotAfterOwnerTeardown` before its
    /// owning resource releases `raw` or frees itself.
    residency_slots: std.ArrayListUnmanaged(*ResidencySlot) = .empty,
    /// Owner queue handle & residency callbacks recorded once at `createForQueue` (Teardown Clause 1a).
    /// Static fallback has `owner_queue_raw == null`.
    owner_queue_raw: ?*anyopaque = null,
    owner_residency_add: ?ResidencyMutFn = null,
    owner_residency_remove: ?ResidencyMutFn = null,
    owner_residency_commit: ?ResidencyCommitFn = null,

    /// Production constructor binding this `HoldContext` to its single owning queue, residency
    /// callbacks, and non-optional per-device `MemoryLedger` (Teardown Clause 1a/1c, `#1056` D1).
    pub fn createForQueue(
        queue_raw: *anyopaque,
        add_fn: ?ResidencyMutFn,
        remove_fn: ?ResidencyMutFn,
        commit_fn: ?ResidencyCommitFn,
        ledger: *MemoryLedger,
    ) Error!*HoldContext {
        const hc = std.heap.c_allocator.create(HoldContext) catch return Error.OutOfMemory;
        hc.* = .{
            .ledger = ledger,
            .owner_queue_raw = queue_raw,
            .owner_residency_add = add_fn,
            .owner_residency_remove = remove_fn,
            .owner_residency_commit = commit_fn,
        };
        return hc;
    }

    /// Test-only constructor without an owner queue (unit tests that do not begin CBs or bind
    /// queue residency). Production code MUST use `createForQueue`.
    pub fn create() Error!*HoldContext {
        comptime {
            if (!builtin.is_test) @compileError("HoldContext.create() without a queue is test-only; use createForQueue");
        }
        const hc = std.heap.c_allocator.create(HoldContext) catch return Error.OutOfMemory;
        hc.* = .{
            .has_owned_test_ledger = true,
            .owned_test_ledger = MemoryLedger.init(std.math.maxInt(u64)),
        };
        hc.ledger = &hc.owned_test_ledger;
        return hc;
    }

    pub fn matchesQueue(self: *const HoldContext, queue_raw: *anyopaque) bool {
        return self.owner_queue_raw != null and self.owner_queue_raw.? == queue_raw;
    }

    pub fn hasOwnerResidency(self: *const HoldContext) bool {
        return self.ledger != null and
            self.owner_queue_raw != null and
            self.owner_residency_add != null and
            self.owner_residency_remove != null and
            self.owner_residency_commit != null;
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
            self.residency_slots.deinit(std.heap.c_allocator);
            if (self.has_owned_test_ledger) {
                self.owned_test_ledger.deinit();
            }
            _ = std.c.pthread_mutex_destroy(&self.residency_mu);
            _ = std.c.pthread_cond_destroy(&self.cv);
            _ = std.c.pthread_mutex_destroy(&self.mu);
            std.heap.c_allocator.destroy(self);
        }
    }

    pub fn addInflightDeadBytes(self: *HoldContext, bytes: usize) void {
        _ = self.inflight_dead_bytes.fetchAdd(bytes, .acq_rel);
    }

    pub fn subInflightDeadBytes(self: *HoldContext, bytes: usize) void {
        const prev = self.inflight_dead_bytes.fetchSub(bytes, .acq_rel);
        std.debug.assert(prev >= bytes);
    }

    pub fn inflightDeadBytes(self: *const HoldContext) usize {
        return self.inflight_dead_bytes.load(.acquire);
    }

    /// Synchronize this `HoldContext`'s tracked `ResidencySlot`s with its `MemoryLedger`'s current
    /// `wired_limit` and `budget` (`#554` / `#1056` resize semantics):
    /// - When over `wired_limit` (`ledger.wiredBytes() > limit`): unwires tracked live slots in
    ///   LIFO order via `unwireSlotLocked(.remove_no_commit)` until `wired <= limit`, keeping them
    ///   tracked for re-wiring.
    /// - When headroom is available: re-wires tracked unwired slots in FIFO order via
    ///   `ledger.tryReserveWired(slot.bytes, slot.accounting.isReservedBacked())`.
    /// Batches all add/remove mutations into a single `commitResident()` call.
    pub fn syncWiredToLedger(self: *HoldContext) void {
        const led = self.ledger orelse return;
        if (!self.hasOwnerResidency()) return;
        _ = std.c.pthread_mutex_lock(&self.residency_mu);
        defer _ = std.c.pthread_mutex_unlock(&self.residency_mu);

        const limit = led.wiredLimit();
        var dirty = false;
        var unwired_any = false;

        if (led.wiredBytes() > limit) {
            var i: usize = self.residency_slots.items.len;
            while (i > 0 and led.wiredBytes() > limit) {
                i -= 1;
                const slot = self.residency_slots.items[i];
                if (slot.state.load(.monotonic) != .wired) continue;
                const res = self.unwireSlotLocked(slot, .remove_no_commit);
                if (!res.safe_to_purge) break;
                dirty = true;
                unwired_any = true;
            }
        }

        for (self.residency_slots.items) |slot| {
            if (slot.state.load(.monotonic) == .wired or slot.bytes == 0) continue;
            const raw = slot.raw orelse continue;
            const res_backed = slot.accounting.isReservedBacked();
            if (!led.tryReserveWired(slot.bytes, res_backed)) continue;
            if (!self.addResident(raw)) {
                led.releaseWired(slot.bytes, res_backed);
                break;
            }
            slot.setStateLocked(.wired);
            slot.last_failed_epoch.store(0, .release);
            dirty = true;
        }

        if (dirty) self.commitResident();
        if (unwired_any) {
            const ep = led.currentEpoch();
            for (self.residency_slots.items) |slot| {
                if (slot.state.load(.monotonic) != .wired) {
                    slot.last_failed_epoch.store(ep, .release);
                }
            }
        }
    }

    pub fn wiredHeadroom(self: *const HoldContext) u64 {
        const led = self.ledger orelse return 0;
        return led.wiredHeadroom();
    }

    pub fn wiredLimitHeadroom(self: *const HoldContext) u64 {
        const led = self.ledger orelse return 0;
        return led.wiredLimitHeadroom();
    }

    pub fn allocCeilingBytes(self: *const HoldContext) u64 {
        const led = self.ledger orelse return 0;
        return led.allocCeilingBytes();
    }

    pub fn effectiveAllocLimitBytes(self: *const HoldContext) u64 {
        const led = self.ledger orelse return 0;
        return led.effectiveAllocLimitBytes();
    }

    pub fn allocHeadroom(self: *const HoldContext) u64 {
        const led = self.ledger orelse return 0;
        return led.allocHeadroom();
    }

    pub fn wiredUnreservedCap(self: *const HoldContext) u64 {
        const led = self.ledger orelse return 0;
        return led.wiredUnreservedCap();
    }

    pub fn wiredBytes(self: *const HoldContext) u64 {
        const led = self.ledger orelse return 0;
        return led.wiredBytes();
    }

    pub fn wiredLimit(self: *const HoldContext) u64 {
        const led = self.ledger orelse return 0;
        return led.wiredLimit();
    }

    pub fn budgetBytes(self: *const HoldContext) u64 {
        const led = self.ledger orelse return 0;
        return led.budgetBytes();
    }

    pub fn reservedBytes(self: *const HoldContext) u64 {
        const led = self.ledger orelse return 0;
        return led.reservedBytes();
    }

    pub fn ledgerEpoch(self: *const HoldContext) u64 {
        const led = self.ledger orelse return 1;
        return led.currentEpoch();
    }

    fn trackSlotLocked(self: *HoldContext, slot: *ResidencySlot) bool {
        if (slot.tracked) return true;
        const idx = self.residency_slots.items.len;
        self.residency_slots.append(std.heap.c_allocator, slot) catch return false;
        slot.index = idx;
        slot.tracked = true;
        slot.tracked_atomic.store(true, .release);
        return true;
    }

    fn untrackSlotLocked(self: *HoldContext, slot: *ResidencySlot) void {
        if (!slot.tracked) return;
        const idx = slot.index;
        const last_idx = self.residency_slots.items.len - 1;
        if (idx != last_idx) {
            const moved = self.residency_slots.items[last_idx];
            self.residency_slots.items[idx] = moved;
            moved.index = idx;
        }
        self.residency_slots.items.len = last_idx;
        slot.tracked = false;
        slot.index = 0;
        slot.tracked_atomic.store(false, .release);
    }

    /// Single owner of residency unwire + `MemoryLedger.releaseWired` decrement (`#1056` §2.7, `#1121` M06).
    /// Caller MUST hold `self.residency_mu`.
    fn unwireSlotLocked(self: *HoldContext, slot: *ResidencySlot, mode: UnwireMode) EvictResult {
        if (mode != .remove_no_commit) {
            self.untrackSlotLocked(slot);
        }
        if (slot.state.load(.monotonic) != .wired) {
            if (mode != .remove_no_commit) {
                slot.setStateLocked(.unwired);
            }
            return .{ .was_wired = false, .safe_to_purge = true };
        }
        const bytes = slot.bytes;
        const res_backed = slot.accounting.isReservedBacked();
        const ok: bool = switch (mode) {
            .evict_live => blk: {
                const raw = slot.raw orelse break :blk true;
                break :blk self.evictResident(raw);
            },
            .remove_no_commit => blk: {
                const raw = slot.raw orelse break :blk false;
                if (!self.removeResidentNoCommit(raw)) return .{ .was_wired = false, .safe_to_purge = false };
                break :blk true;
            },
        };
        slot.setStateLocked(if (mode == .remove_no_commit) .denied_tracked else .unwired);
        if (self.ledger) |led| {
            if (bytes > 0) led.releaseWired(bytes, res_backed);
        }
        return .{ .was_wired = true, .safe_to_purge = ok };
    }

    /// Wire `slot` (`raw`, `bytes`) into the owning queue's residency set under `self.ledger`
    /// (`#1056`/`#1121` single owner) and track it in `residency_slots` so `syncWiredToLedger`
    /// can unwire/rewire it dynamically.
    pub fn wireSlot(
        self: *HoldContext,
        slot: *ResidencySlot,
        raw: *anyopaque,
        bytes: usize,
        opts: WireOptions,
    ) bool {
        if (bytes == 0 or !self.hasOwnerResidency()) return false;
        const led = self.ledger orelse return false;
        _ = std.c.pthread_mutex_lock(&self.residency_mu);
        defer _ = std.c.pthread_mutex_unlock(&self.residency_mu);

        if (slot.state.load(.monotonic) == .wired) return true;
        const res_backed = opts.accounting.isReservedBacked();

        if (led.tryReserveWired(bytes, res_backed)) {
            if (!self.trackSlotLocked(slot)) {
                led.releaseWired(bytes, res_backed);
                return false;
            }
            if (!self.addResident(raw)) {
                led.releaseWired(bytes, res_backed);
                if (opts.on_deny == .untrack) self.untrackSlotLocked(slot);
                return false;
            }
            slot.raw = raw;
            slot.bytes = bytes;
            slot.accounting = opts.accounting;
            slot.setStateLocked(.wired);
            slot.last_failed_epoch.store(0, .release);
            return true;
        }

        if (opts.on_deny == .track) {
            slot.raw = raw;
            slot.bytes = bytes;
            slot.accounting = opts.accounting;
            if (self.trackSlotLocked(slot)) {
                slot.setStateLocked(.denied_tracked);
            }
        }
        slot.last_failed_epoch.store(led.currentEpoch(), .release);
        return false;
    }

    /// Idempotently untrack and evict `slot` from the owning queue's residency set (`#554`, `#1056`, `#1121`).
    /// MUST be called before releasing `slot.raw` or freeing the struct embedding `slot`.
    pub fn evictSlotDetailed(self: *HoldContext, slot: *ResidencySlot) EvictResult {
        if (!slot.tracked_atomic.load(.acquire) and slot.state.load(.acquire) == .unwired) {
            return .{ .was_wired = false, .safe_to_purge = true };
        }
        _ = std.c.pthread_mutex_lock(&self.residency_mu);
        defer _ = std.c.pthread_mutex_unlock(&self.residency_mu);
        return self.unwireSlotLocked(slot, .evict_live);
    }

    /// Owner-teardown residency eviction without commit (`#1121` G3 / M18):
    /// MUST be called ONLY by the owning `Context` / `Runtime` strictly AFTER `closeOwner()` and
    /// `waitForInflightHandlers()` have returned (asserted in debug/safe builds) and BEFORE
    /// `queue.deinit()` or `bufferRelease`. Removes `slot.raw` directly from `owner_queue_raw`
    /// when `.wired`, untracks `slot`, transitions state to `.unwired`, and releases `ledger.wired`.
    /// Returns `true` iff a residency removal was queued and caller must follow up with
    /// `commitResidencyAtOwnerTeardown()` before releasing backend buffers.
    pub fn evictSlotAtOwnerTeardownNoCommit(self: *HoldContext, slot: *ResidencySlot) bool {
        std.debug.assert((self.owner_users.load(.acquire) & OWNER_CLOSED) != 0);
        std.debug.assert(self.inflightHandlers() == 0);
        if (!slot.tracked_atomic.load(.acquire) and slot.state.load(.acquire) == .unwired) return false;
        _ = std.c.pthread_mutex_lock(&self.residency_mu);
        defer _ = std.c.pthread_mutex_unlock(&self.residency_mu);
        self.untrackSlotLocked(slot);
        if (slot.state.load(.monotonic) != .wired) {
            slot.setStateLocked(.unwired);
            return false;
        }
        var removed = false;
        if (self.hasOwnerResidency()) {
            if (slot.raw) |raw| {
                self.owner_residency_remove.?(self.owner_queue_raw.?, raw);
                removed = true;
            }
        }
        const bytes = slot.bytes;
        const res_backed = slot.accounting.isReservedBacked();
        slot.setStateLocked(.unwired);
        if (self.ledger) |led| {
            if (bytes > 0) led.releaseWired(bytes, res_backed);
        }
        return removed;
    }

    /// Commits batched owner-teardown residency removals directly on `owner_queue_raw` after
    /// `closeOwner()` and `waitForInflightHandlers()` and before `bufferRelease` / `queue.deinit()`.
    pub fn commitResidencyAtOwnerTeardown(self: *HoldContext) void {
        std.debug.assert((self.owner_users.load(.acquire) & OWNER_CLOSED) != 0);
        std.debug.assert(self.inflightHandlers() == 0);
        if (!self.hasOwnerResidency()) return;
        self.owner_residency_commit.?(self.owner_queue_raw.?);
    }

    /// Single owner-teardown eviction + commit helper (`#1121` P3 / TD-3):
    /// - If the owner gate is still open (e.g., standalone `MemPool.deinit()` before `Context.deinit()`),
    ///   routes through live `evictSlotDetailed` (`withOwner`).
    /// - If `closeOwner()` has already run (`Runtime.finishDestroyAfterQuiesce`), asserts
    ///   `inflightHandlers() == 0` and evicts + commits directly on `owner_queue_raw` before
    ///   purge/release/queue teardown.
    pub fn evictSlotAtOwnerTeardown(self: *HoldContext, slot: *ResidencySlot) void {
        if ((self.owner_users.load(.acquire) & OWNER_CLOSED) == 0) {
            _ = self.evictSlotDetailed(slot);
            return;
        }
        if (self.evictSlotAtOwnerTeardownNoCommit(slot)) {
            self.commitResidencyAtOwnerTeardown();
        }
    }

    /// Sole entry gate for late paths touching owner state (Teardown Clause 1b, OG-1).
    /// Increments `owner_users` via CAS while `OWNER_CLOSED` is clear, runs `f(ctx)`, and
    /// decrements (waking `closeOwner` if closing and count hits 0). Returns `false` if closed.
    /// Owner sections MUST NOT block on GPU, take `g_mu`, or invoke host callbacks (`dtor`/`deinit_fn`).
    pub fn withOwner(self: *HoldContext, ctx: anytype, comptime f: fn (@TypeOf(ctx)) void) bool {
        var cur = self.owner_users.load(.acquire);
        while (true) {
            if ((cur & OWNER_CLOSED) != 0) return false;
            std.debug.assert((cur & OWNER_COUNT_MASK) < OWNER_COUNT_MASK);
            if (self.owner_users.cmpxchgWeak(cur, cur + 1, .acquire, .acquire)) |observed| {
                cur = observed;
                continue;
            }
            break;
        }
        if (comptime builtin.mode == .debug) {
            tls_in_owner_section += 1;
        }
        defer {
            if (comptime builtin.mode == .debug) {
                tls_in_owner_section -= 1;
            }
            const prev = self.owner_users.fetchSub(1, .acq_rel);
            if ((prev & OWNER_CLOSED) != 0 and (prev & OWNER_COUNT_MASK) == 1) {
                _ = std.c.pthread_mutex_lock(&self.mu);
                _ = std.c.pthread_cond_broadcast(&self.cv);
                _ = std.c.pthread_mutex_unlock(&self.mu);
            }
        }
        if (comptime builtin.is_test) {
            if (g_test_with_owner_hook.load(.acquire)) |hook| hook();
        }
        f(ctx);
        return true;
    }

    /// Idempotently closes the owner gate and blocks under `hc.mu` until all active `withOwner`
    /// readers exit. Must NOT be called from inside a `withOwner` section (OG-1).
    pub fn closeOwner(self: *HoldContext) void {
        if (comptime builtin.mode == .debug) {
            std.debug.assert(tls_in_owner_section == 0);
        }
        _ = std.c.pthread_mutex_lock(&self.mu);
        defer _ = std.c.pthread_mutex_unlock(&self.mu);
        _ = self.owner_users.fetchOr(OWNER_CLOSED, .acq_rel);
        while ((self.owner_users.load(.acquire) & OWNER_COUNT_MASK) > 0) {
            _ = std.c.pthread_cond_wait(&self.cv, &self.mu);
        }
    }

    pub fn isOwnerClosed(self: *const HoldContext) bool {
        comptime {
            if (!builtin.is_test) @compileError("isOwnerClosed is test-only");
        }
        return (self.owner_users.load(.acquire) & OWNER_CLOSED) != 0;
    }

    /// Test-only helper exposing the HoldContext's own reference count (kills mutant a6).
    pub fn refCountForTest(self: *const HoldContext) u32 {
        comptime {
            if (!builtin.is_test) @compileError("refCountForTest is test-only");
        }
        return self.refs.load(.acquire);
    }

    /// Late residency add gated by `withOwner` (Teardown Clause 1a/1b).
    /// Returns `true` iff the owner gate was open and the queue supports residency.
    /// Does not commit residency (caller batches via `commitResident()` or the next CB commit).
    pub fn addResident(self: *HoldContext, buf_raw: *anyopaque) bool {
        if (!self.hasOwnerResidency()) return false;
        const AddArgs = struct { hc: *HoldContext, buf: *anyopaque };
        return self.withOwner(AddArgs{ .hc = self, .buf = buf_raw }, struct {
            fn run(a: AddArgs) void {
                const q = a.hc.owner_queue_raw.?;
                a.hc.owner_residency_add.?(q, a.buf);
            }
        }.run);
    }

    /// Late residency commit gated by `withOwner` (Teardown Clause 1a/1b).
    pub fn commitResident(self: *HoldContext) void {
        if (!self.hasOwnerResidency()) return;
        const CommitArgs = struct { hc: *HoldContext };
        _ = self.withOwner(CommitArgs{ .hc = self }, struct {
            fn run(a: CommitArgs) void {
                const q = a.hc.owner_queue_raw.?;
                a.hc.owner_residency_commit.?(q);
            }
        }.run);
    }

    /// Late residency remove without commit (used by `setResidencyBudget` to batch removals).
    fn removeResidentNoCommit(self: *HoldContext, buf_raw: *anyopaque) bool {
        if (!self.hasOwnerResidency()) return true;
        const RmArgs = struct { hc: *HoldContext, buf: *anyopaque };
        return self.withOwner(RmArgs{ .hc = self, .buf = buf_raw }, struct {
            fn run(a: RmArgs) void {
                const q = a.hc.owner_queue_raw.?;
                a.hc.owner_residency_remove.?(q, a.buf);
            }
        }.run);
    }

    /// Late residency remove + commit gated by `withOwner` (Teardown Clause 1a/1b).
    /// Returns `true` if no residency eviction was needed or eviction ran while the owner gate was
    /// open; returns `false` if the owner gate was already `OWNER_CLOSED` (so callers like
    /// `Buffer.deinitSoleIdlePurge` skip `bufferPurge` rather than purging a still-resident buffer).
    pub fn evictResident(self: *HoldContext, buf_raw: *anyopaque) bool {
        if (!self.hasOwnerResidency()) return true;
        const EvictArgs = struct { hc: *HoldContext, buf: *anyopaque };
        return self.withOwner(EvictArgs{ .hc = self, .buf = buf_raw }, struct {
            fn run(a: EvictArgs) void {
                const q = a.hc.owner_queue_raw.?;
                a.hc.owner_residency_remove.?(q, a.buf);
                a.hc.owner_residency_commit.?(q);
            }
        }.run);
    }

    pub fn destroy(self: *HoldContext) void {
        self.closeOwner();
        self.waitForInflightHandlers();
        self.unref();
    }

    pub const MAX_INFLIGHT_CBS: u32 = 10;

    /// Configure the per-context bounded spin window (ns) used by `waitForCapacity` on macOS.
    /// `0` disables spinning completely (default).
    pub fn setCapacitySpinNs(self: *HoldContext, ns: u64) void {
        self.capacity_spin_ns.store(ns, .release);
    }

    pub fn capacitySpinNs(self: *const HoldContext) u64 {
        return self.capacity_spin_ns.load(.acquire);
    }

    pub fn inflightHandlers(self: *HoldContext) u32 {
        _ = std.c.pthread_mutex_lock(&self.mu);
        defer _ = std.c.pthread_mutex_unlock(&self.mu);
        return self.inflight_handlers;
    }

    /// Block while more than `MAX_INFLIGHT_CBS` command-buffer completion handlers are in flight.
    /// Called from `CommandBuffer.commitAsync` after a successful backend commit so fast CPU
    /// encoders cannot pile up unbounded intermediate buffers ahead of a slower GPU.
    /// On macOS, when `capacity_spin_ns > 0`, polls `inflight_handlers_hint` without holding `mu`
    /// for at most `capacity_spin_ns` before falling back to `pthread_cond_wait`, keeping the
    /// submitting CPU active across short decode CBs so CLPC does not downclock the GPU (#1452).
    /// In test builds (`builtin.is_test`), uses a 30 s timed wait so a missing completion
    /// handler panics loudly instead of hanging indefinitely.
    pub fn waitForCapacity(self: *HoldContext) void {
        if (comptime builtin.os.tag == .macos) {
            const spin_ns = self.capacity_spin_ns.load(.acquire);
            if (spin_ns > 0 and self.inflight_handlers_hint.load(.acquire) > MAX_INFLIGHT_CBS) {
                var ts0: std.c.timespec = undefined;
                _ = std.c.clock_gettime(std.c.CLOCK.MONOTONIC, &ts0);
                const t0: u64 = @as(u64, @intCast(ts0.sec)) * 1_000_000_000 + @as(u64, @intCast(ts0.nsec));
                while (self.inflight_handlers_hint.load(.acquire) > MAX_INFLIGHT_CBS) {
                    var ts1: std.c.timespec = undefined;
                    _ = std.c.clock_gettime(std.c.CLOCK.MONOTONIC, &ts1);
                    const t1: u64 = @as(u64, @intCast(ts1.sec)) * 1_000_000_000 + @as(u64, @intCast(ts1.nsec));
                    if (t1 -% t0 >= spin_ns) break;
                    std.atomic.spinLoopHint();
                }
            }
        }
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
                _ = std.c.pthread_cond_wait(&self.cv, &self.mu);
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

    /// Admit a new in-flight completion handler under `hc.mu`.
    /// Returns `null` if the owner gate is already `OWNER_CLOSED` (refusing late commits after
    /// teardown begins, Teardown Clause 1b/1c — zero extra lock or atomic on the hot path).
    pub fn beginHandler(self: *HoldContext) ?u32 {
        _ = std.c.pthread_mutex_lock(&self.mu);
        if ((self.owner_users.load(.acquire) & OWNER_CLOSED) != 0) {
            _ = std.c.pthread_mutex_unlock(&self.mu);
            return null;
        }
        self.retain();
        self.inflight_handlers += 1;
        const depth = self.inflight_handlers;
        self.inflight_handlers_hint.store(depth, .release);
        _ = std.c.pthread_mutex_unlock(&self.mu);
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
        self.inflight_handlers_hint.store(self.inflight_handlers, .release);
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

    /// `waitGpuHoldsZero` for a caller that waits for timeline command buffers by epoch: it ends when
    /// no foreign command buffer holds `hold`, also while timeline ones keep it in use.
    /// `foreign_holds` does not tell open from committed, so while a foreign command buffer stays
    /// open this ends only when no GPU hold of any kind is left.
    pub fn waitForeignGpuHoldsZero(self: *HoldContext, hold: *const Hold) Error!void {
        _ = std.c.pthread_mutex_lock(&self.mu);
        defer _ = std.c.pthread_mutex_unlock(&self.mu);
        while (hold.foreignCount() > 0 and hold.gpuCount() > 0) {
            if (self.faulted.load(.acquire)) return Error.CommandBufferExecutionFailed;
            _ = std.c.pthread_cond_wait(&self.cv, &self.mu);
        }
    }

    /// Blocks until at least one drop advances `drop_epoch` past `seen_epoch`, OR no handlers
    /// remain in flight / context is faulted (used by `MemPool` backpressure).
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

/// Test-only static fallback `HoldContext` (compile error outside `builtin.is_test`, `#1121` P2).
var g_fallback_hold_ctx: HoldContext = .{ .is_static = true };

pub fn fallbackContext() *HoldContext {
    comptime {
        if (!builtin.is_test) {
            @compileError("HoldContext.fallbackContext() may only be called in test builds");
        }
    }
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

    /// Deduplicated append; calls `h.tryAcquireOpenWithKind(self.is_timeline)` only on first
    /// insertion and leaves both `h` and `self` unchanged if `Error.Busy` or `Error.OutOfMemory` occurs.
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
            try h.tryAcquireOpenWithKind(self.is_timeline);
            self.inline_items[self.len] = h;
            self.len += 1;
        } else {
            self.overflow.ensureUnusedCapacity(std.heap.c_allocator, 1) catch return Error.OutOfMemory;
            try h.tryAcquireOpenWithKind(self.is_timeline);
            self.overflow.appendAssumeCapacity(h);
        }
        self.bloom |= mask;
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

    /// Called ONLY when a command buffer ends with `CMD_STATUS_NOT_TERMINAL` (`-2`), in the completion
    /// trampoline or in the release of a command buffer that was never committed: leaves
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

/// GPU holds that outlive their command buffer, for work that is launched again without one. They count like the
/// holds of a committed foreign command buffer, so a wait for reuse of such a resource lasts until `release`.
pub const PinnedHolds = struct {
    ctx: *HoldContext,
    list: HoldList,

    /// Holds everything that `src` holds. After an error every count is back where it was.
    pub fn init(ctx: *HoldContext, src: *const HoldList) Error!PinnedHolds {
        var list: HoldList = .{};
        errdefer list.releaseAllOpen();
        for (src.inline_items[0..src.len]) |h| try list.appendOpen(h);
        for (src.overflow.items) |h| try list.appendOpen(h);
        list.promoteAllOpenToGpu();
        ctx.retain();
        return .{ .ctx = ctx, .list = list };
    }

    /// Only if the GPU is proven done.
    pub fn release(self: *PinnedHolds) void {
        self.list.releaseAllGpu(self.ctx);
        self.ctx.unref();
    }

    /// Without that proof the resources stay held for ever, and the context is lost, so that nobody waits for them.
    pub fn abandon(self: *PinnedHolds) void {
        self.list.markAllFaulted(self.ctx);
        self.ctx.unref();
    }
};
