//! Backend-Agnostic CommandBuffer & Compute Encoder wrapper over `backend.VTable`.
//!
//! `CommandBuffer` is the single lifecycle owner for every backend (Metal, CUDA, HIP,
//! RDNA4, plugins): every illegal state move returns a typed error before any backend
//! vtable call. Per-buffer state (`CmdState`) and per-encoder identity (`EncState`) both
//! live in `lifecycle.SlotTable` (`packages/qslifecycle/src/handle.zig`) whose slots are never freed
//! and whose generations are checked and bumped atomically, so stale copies of
//! `CommandBuffer` or `Encoder` are deterministically refused.
//!
//! Threading contract: `CommandBuffer` and `Encoder` are single-thread objects (as in
//! Metal/CUDA command recording). Lifecycle state transitions (`begin`, `beginCompute`,
//! `end`, `commitAsync`, `wait`, `release`) go through `SlotTable` locked operations
//! (`withLocked`/`retireTake`/`retireIf`). Hot bind/dispatch checks use lock-free
//! `g_enc_states.resolve()` under the strict invariant: **only the caller thread retires
//! `g_enc_states`** (never background completion handlers or timers).
//!
//! Enforces the `live XOR recording` invariant: an `Encoder` is EITHER a live GPU compute
//! encoder (`raw != null`, `recorder == null`) OR a record-only `ReplayGraph` capture encoder
//! (`raw == null`, `recorder != null`), never both simultaneously. Calling `attachRecorder` on
//! a live encoder returns `Error.UnsupportedOperation`.

const std = @import("std");
const builtin = @import("builtin");
const qs_image_opts = @import("qs_image_opts");
const op_contract = @import("op_contract");
const types = @import("types.zig");
const device = @import("device.zig");
const hal = @import("backend/backend.zig");
const raw_enc = @import("raw_encoder_vtable");
const RawEncVt = raw_enc.Table(Error, hal.ReplayCmd, hal.ReplayBind, hal.ReplayPatchTensor);
const replay_mod = @import("replay.zig");
const handle_mod = @import("lifecycle_handle");
const hold_mod = @import("lifecycle/hold.zig");
const Error = types.Error;
const Tensor = types.Tensor;
const Pipeline = device.Pipeline;
const Event = device.Event;
const ReplayGraph = replay_mod.ReplayGraph;

const VERIFY_READONLY_INPUTS: bool = qs_image_opts.verify_readonly_inputs;
const CUSTOM_KERNEL_ID: u64 = op_contract.kernelId(op_contract.CUSTOM_KERNEL_FAMILY_NAME);

inline fn isCustomKernelId(kid: u64) bool {
    return kid == CUSTOM_KERNEL_ID;
}
const Handle = handle_mod.Handle;
const SlotTable = handle_mod.SlotTable;
const Hold = hold_mod.Hold;
const HoldContext = hold_mod.HoldContext;
const HoldList = hold_mod.HoldList;

pub const GpuTiming = hal.Timing;

/// Debug-only `verify_graph`: tracks every GPU buffer bound to a command buffer and verifies
/// at commit that every bound buffer is covered by a `Hold` (or graph-level hold).
const DEBUG_VERIFY_HOLDS = (builtin.mode == .debug);

pub const Phase = enum(u8) {
    recording,
    encoding,
    committed,
};

const HandlerPayload = struct {
    hold_ctx: *HoldContext,
    vt: ?*const hal.VTable = null,
    user_fn: ?hal.CmdCompletedFn,
    user_ctx: ?*anyopaque,
    holds: HoldList,
    /// Release-acquire handoff fence for uninstrumented OS completion threads (e.g. Metal's
    /// `MTLDispatchListApply` under TSan) when `PayloadPool` reuses payload nodes.
    ready: std.atomic.Value(u32) = .init(0),
    next: ?*HandlerPayload = null,
};

/// Bounded lock-protected freelist + host-owned generational completion-ID table (B18).
/// Plugins never receive a raw `*HandlerPayload` host pointer; they receive an opaque host-owned
/// generational integer ID (`(gen << IDX_BITS) | idx`) cast through `void* ctx`. Any forged,
/// stale, unready, or duplicate `ctx` value is rejected by table lookup without dereferencing
/// `ctx` as a pointer, and fails closed in all build modes (including ReleaseFast).
///
/// Process-wide capacity is `TABLE_CAP = 2048` simultaneous in-flight command buffers (matching
/// Metal's `maxCommandBufferCount:2048`, while each `HoldContext` limits itself to at most
/// `MAX_INFLIGHT_CBS` pending handlers). Past 2048 concurrent in-flight CBs process-wide,
/// `commitAsync` fails cleanly with `Error.OutOfMemory` instead of overflowing the table.
const PayloadPool = struct {
    const MAX_CACHED: usize = 64;
    const TABLE_CAP: usize = 2048;
    const IDX_BITS: u6 = 11;
    const IDX_MASK: usize = TABLE_CAP - 1;
    const NONE_IDX: u16 = 0xFFFF;

    const Slot = struct {
        active_id: std.atomic.Value(usize) = .init(0),
        gen: usize = 0,
        payload: ?*HandlerPayload = null,
        next_free: u16 = NONE_IDX,
    };

    locked: std.atomic.Value(u32) = .init(0),
    head: ?*HandlerPayload = null,
    count: usize = 0,
    slots: [TABLE_CAP]Slot = @splat(.{}),
    next_fresh: u16 = 0,
    free_slot_head: u16 = NONE_IDX,

    inline fn lock(self: *PayloadPool) void {
        while (self.locked.cmpxchgWeak(0, 1, .acquire, .monotonic) != null) {
            std.atomic.spinLoopHint();
        }
    }

    inline fn unlock(self: *PayloadPool) void {
        self.locked.store(0, .release);
    }

    fn acquire(self: *PayloadPool) Error!*HandlerPayload {
        self.lock();
        if (self.head) |node| {
            self.head = node.next;
            self.count -= 1;
            self.unlock();
            node.next = null;
            return node;
        }
        self.unlock();
        const created = std.heap.c_allocator.create(HandlerPayload) catch return Error.OutOfMemory;
        created.next = null;
        return created;
    }

    fn release(self: *PayloadPool, node: *HandlerPayload) void {
        self.lock();
        if (self.count < MAX_CACHED) {
            node.next = self.head;
            self.head = node;
            self.count += 1;
            self.unlock();
            return;
        }
        self.unlock();
        std.heap.c_allocator.destroy(node);
    }

    /// Registers `payload` in the host-owned completion table and returns a non-zero opaque ID.
    /// `payload.ready` MUST already be stored with `.release` before calling.
    fn registerId(self: *PayloadPool, payload: *HandlerPayload) Error!usize {
        if (comptime builtin.is_test) {
            if (g_test_fail_register_id.load(.acquire)) return Error.OutOfMemory;
        }
        self.lock();
        const idx: u16 = if (self.free_slot_head != NONE_IDX) blk: {
            const popped = self.free_slot_head;
            self.free_slot_head = self.slots[popped].next_free;
            self.slots[popped].next_free = NONE_IDX;
            break :blk popped;
        } else if (self.next_fresh < TABLE_CAP) blk: {
            const fresh = self.next_fresh;
            self.next_fresh += 1;
            break :blk fresh;
        } else {
            self.unlock();
            return Error.OutOfMemory;
        };
        var next_gen = self.slots[idx].gen +% 1;
        if (next_gen == 0) next_gen = 1;
        self.slots[idx].gen = next_gen;
        const id: usize = (next_gen << IDX_BITS) | @as(usize, idx);
        self.slots[idx].payload = payload;
        self.slots[idx].active_id.store(id, .release);
        self.unlock();
        return id;
    }

    /// Atomically claims and removes `id` from the host-owned table. Returns `null` if `id`
    /// is zero, out-of-range, forged, cancelled, or already claimed.
    fn takeById(self: *PayloadPool, id: usize) ?*HandlerPayload {
        if (id == 0) return null;
        if ((id >> IDX_BITS) == 0) return null;
        const idx: usize = id & IDX_MASK;
        if (self.slots[idx].active_id.cmpxchgStrong(id, 0, .acq_rel, .acquire) != null) {
            return null;
        }
        const payload = self.slots[idx].payload;
        self.lock();
        self.slots[idx].payload = null;
        self.slots[idx].next_free = self.free_slot_head;
        self.free_slot_head = @intCast(idx);
        self.unlock();
        return payload;
    }
};

var g_payload_pool: PayloadPool = .{};

// Test-only hook invoked inside `CommandBuffer.commitAsync` strictly before `hc.beginHandler()`
// so H6 can deterministically race `Context.deinit` (`closeOwner`) against an in-flight commit.
pub const TestBeforeBeginHandlerHook = *const fn () void;
var g_test_before_begin_handler_hook: if (builtin.is_test) std.atomic.Value(?TestBeforeBeginHandlerHook) else void =
    if (builtin.is_test) .init(null) else {};

pub fn setTestBeforeBeginHandlerHookForTest(hook: ?TestBeforeBeginHandlerHook) void {
    comptime {
        if (!builtin.is_test) @compileError("setTestBeforeBeginHandlerHookForTest is test-only");
    }
    g_test_before_begin_handler_hook.store(hook, .release);
}

// Test-only hook invoked inside `CommandBuffer.commitAsync` strictly after `prepareCommitAsyncLocked`
// promotes open holds to GPU holds and before `vt.cmdCommitAsync` executes (V5 / T3).
pub const TestAfterPromoteHook = *const fn () void;
var g_test_after_promote_hook: if (builtin.is_test) std.atomic.Value(?TestAfterPromoteHook) else void =
    if (builtin.is_test) .init(null) else {};

pub fn setTestAfterPromoteHookForTest(hook: ?TestAfterPromoteHook) void {
    comptime {
        if (!builtin.is_test) @compileError("setTestAfterPromoteHookForTest is test-only");
    }
    g_test_after_promote_hook.store(hook, .release);
}

var g_test_fail_register_id: if (builtin.is_test) std.atomic.Value(bool) else void =
    if (builtin.is_test) .init(false) else {};

pub fn setTestFailRegisterIdForTest(fail: bool) void {
    comptime {
        if (!builtin.is_test) @compileError("setTestFailRegisterIdForTest is test-only");
    }
    g_test_fail_register_id.store(fail, .release);
}

/// Test-only lock-free open-addressed set recording every `Pipeline.kernel_id`
/// actually dispatched on a live GPU encoder (`#667` MU-2 dispatch gate).
/// Compiles to `void` (0 bytes, 0 instructions) in all non-test builds.
const TestDispatchSet = struct {
    const CAP: usize = 16384;
    const MASK: usize = CAP - 1;
    slots: [CAP]std.atomic.Value(u64) = @splat(.init(0)),
    len: std.atomic.Value(usize) = .init(0),

    fn record(self: *TestDispatchSet, kernel_id: u64) void {
        if (kernel_id == 0) return;
        var idx: usize = @intCast(kernel_id & MASK);
        var probes: usize = 0;
        while (probes < CAP) : (probes += 1) {
            const cur = self.slots[idx].load(.acquire);
            if (cur == kernel_id) return;
            if (cur == 0) {
                if (self.slots[idx].cmpxchgStrong(0, kernel_id, .acq_rel, .acquire) == null) {
                    _ = self.len.fetchAdd(1, .monotonic);
                    return;
                }
                if (self.slots[idx].load(.acquire) == kernel_id) return;
            }
            idx = (idx + 1) & MASK;
        }
    }

    fn contains(self: *const TestDispatchSet, kernel_id: u64) bool {
        if (kernel_id == 0) return false;
        var idx: usize = @intCast(kernel_id & MASK);
        var probes: usize = 0;
        while (probes < CAP) : (probes += 1) {
            const cur = self.slots[idx].load(.acquire);
            if (cur == kernel_id) return true;
            if (cur == 0) return false;
            idx = (idx + 1) & MASK;
        }
        return false;
    }

    fn clear(self: *TestDispatchSet) void {
        for (&self.slots) |*s| s.store(0, .release);
        self.len.store(0, .release);
    }
};

var g_test_dispatched_kernels: if (builtin.is_test) TestDispatchSet else void =
    if (builtin.is_test) .{} else {};

/// Internal hook invoked on every live GPU dispatch (`launchThreadgroups`, `launchThreads`)
/// and baked `ReplayGraph.replayWithMode`). Compiles to nothing outside `builtin.is_test`.
pub inline fn recordLiveDispatchKernelId(kernel_id: u64) void {
    if (comptime builtin.is_test) {
        g_test_dispatched_kernels.record(kernel_id);
    }
}

pub fn wasKernelDispatchedForTest(name: []const u8) bool {
    comptime {
        if (!builtin.is_test) @compileError("wasKernelDispatchedForTest is test-only");
    }
    return g_test_dispatched_kernels.contains(op_contract.pipelineKernelId(name));
}

pub fn dispatchedKernelCountForTest() usize {
    comptime {
        if (!builtin.is_test) @compileError("dispatchedKernelCountForTest is test-only");
    }
    return g_test_dispatched_kernels.len.load(.acquire);
}

pub fn resetDispatchedKernelsForTest() void {
    comptime {
        if (!builtin.is_test) @compileError("resetDispatchedKernelsForTest is test-only");
    }
    g_test_dispatched_kernels.clear();
}

/// Single owner of the post-completion sequence, invoked EXCLUSIVELY from the mandatory backend
/// completion trampoline (`onCmdBufCompletedTrampoline`).
///
/// On `CMD_STATUS_NOT_TERMINAL` (`-2`), the backend could not prove the GPU stopped: holds stay
/// elevated (safe leak), every distinct touched `HoldContext` becomes permanently lost, and
/// `user_fn` still runs with `status` so stream epochs never hang. On `0` or any terminal GPU
/// fault status:
/// 1. All GPU holds drop BEFORE `user_fn` runs (and foreign `HoldContext` waiters are notified).
/// 2. `user_fn` runs (e.g. `ActiveStream.onCmdBufCompleted`).
/// 3. The owning `hc`'s own wake (`drop_epoch += 1` + `cv` broadcast) is deferred to
///    `hc.endHandler()` strictly AFTER `user_fn` (avoiding a spurious wakeup on `waitForCapacity`).
///    Locking invariant: any waiter sleeping on `hc.cv` MUST NEVER hold a lock that `user_fn`
///    acquires (today `ActiveStream.completeEpoch` takes only the leaf `handler_mu`).
fn runCompletionSequence(
    holds: *HoldList,
    hc: *HoldContext,
    user_fn: ?hal.CmdCompletedFn,
    user_ctx: ?*anyopaque,
    status: c_int,
    payload_to_release: *HandlerPayload,
) void {
    if (status == hal.CMD_STATUS_NOT_TERMINAL) {
        holds.markAllFaulted(hc);
    } else {
        // 1. Drop all GPU holds FIRST (leaf locks: pool.mu, ring mu, WrapCache.mu, hc.mu; plus
        //    owner-gated `withOwner -> rs->mu` for deferred residency eviction; never `ActiveStream.mu`).
        //    Foreign HoldContexts are notified here; `hc` itself is notified ONCE in `hc.endHandler()`
        //    after `user_fn` with `inflight_handlers` already decremented.
        holds.releaseAllGpuDeferOwnerNotify(hc);
    }
    g_payload_pool.release(payload_to_release);

    // 2. Run optional registered completion callback (e.g. `ActiveStream.onCmdBufCompleted`).
    if (user_fn) |uf| {
        uf(user_ctx, status);
    }
}

fn onCmdBufCompletedTrampoline(ctx_raw: ?*anyopaque, status: c_int) callconv(.c) void {
    // B18: recover host-owned generational ID without dereferencing plugin-returned `ctx_raw`.
    // Enforced in ALL build modes (including ReleaseFast): forged, unready, or duplicate calls panic.
    const id: usize = if (ctx_raw) |p| @intFromPtr(p) else 0;
    const payload = g_payload_pool.takeById(id) orelse
        @panic("quicksilver: completion trampoline fired before payload ready, with invalid host id, or twice");
    const r = payload.ready.swap(0, .acq_rel);
    if (r != 1) @panic("quicksilver: completion trampoline fired before payload ready or twice");
    const hc = payload.hold_ctx;
    const vt = payload.vt;
    const user_fn = payload.user_fn;
    const user_ctx = payload.user_ctx;
    if (status != 0) {
        if (vt) |v| {
            const detail = v.lastError();
            if (detail.len > 0) {
                std.log.warn("quicksilver: command buffer completion failed (status={d}): {s}", .{ status, detail });
            } else {
                std.log.warn("quicksilver: command buffer completion failed (status={d})", .{status});
            }
        }
    }

    runCompletionSequence(&payload.holds, hc, user_fn, user_ctx, status, payload);

    // 3. Decrement `inflight_handlers` under `mu`, broadcast, unlock, and unref `hc` as the VERY
    //    LAST statement so teardown never frees `hc` or any Context-owned resource while running.
    hc.endHandler();
}

/// Set by `onUncommittedNotTerminal`, which a backend calls on the thread that is in `cmdRelease`.
threadlocal var t_release_not_terminal: bool = false;

fn onUncommittedNotTerminal(_: ?*anyopaque, status: c_int) callconv(.c) void {
    if (status == hal.CMD_STATUS_NOT_TERMINAL) t_release_not_terminal = true;
}

/// Releases a backend command buffer whose `cmdCommitAsync` was never called. Its holds may be dropped
/// only after this returns true: then the GPU is done with every launch that was already in the queue.
fn releaseUncommitted(vt: *const hal.VTable, raw: *anyopaque, unretained: bool) bool {
    if (!unretained) {
        vt.cmdRelease(raw);
        return true;
    }
    const outer = t_release_not_terminal;
    defer t_release_not_terminal = outer;
    t_release_not_terminal = false;
    vt.cmdAddCompletedHandler(raw, onUncommittedNotTerminal, null) catch {
        vt.cmdRelease(raw);
        return false;
    };
    vt.cmdRelease(raw);
    return !t_release_not_terminal;
}

const CmdState = struct {
    phase: Phase = .recording,
    active_enc: Handle = Handle.invalid,
    hold_ctx: *HoldContext = undefined,
    holds: HoldList = .{},
    user_completed_fn: ?hal.CmdCompletedFn = null,
    user_completed_ctx: ?*anyopaque = null,
    debug_unbound_bufs: if (DEBUG_VERIFY_HOLDS) std.ArrayListUnmanaged(*anyopaque) else void =
        if (DEBUG_VERIFY_HOLDS) .empty else {},
    debug_held_bufs: if (DEBUG_VERIFY_HOLDS) std.ArrayListUnmanaged(*anyopaque) else void =
        if (DEBUG_VERIFY_HOLDS) .empty else {},
    debug_has_graph_hold: bool = false,
    verify_queue_raw: if (VERIFY_READONLY_INPUTS) ?*anyopaque else void =
        if (VERIFY_READONLY_INPUTS) null else {},
    verify_cb_raw: if (VERIFY_READONLY_INPUTS) ?*anyopaque else void =
        if (VERIFY_READONLY_INPUTS) null else {},
    /// Only these may have launches in the GPU queue before they are committed.
    unretained: bool = false,
    verify_concurrent: if (VERIFY_READONLY_INPUTS) bool else void =
        if (VERIFY_READONLY_INPUTS) false else {},
    verify_isolated: if (VERIFY_READONLY_INPUTS) bool else void =
        if (VERIFY_READONLY_INPUTS) false else {},

    fn deinitDebug(self: *CmdState) void {
        if (comptime DEBUG_VERIFY_HOLDS) {
            self.debug_unbound_bufs.deinit(std.heap.c_allocator);
            self.debug_unbound_bufs = .empty;
            self.debug_held_bufs.deinit(std.heap.c_allocator);
            self.debug_held_bufs = .empty;
        }
    }

    fn verifyHoldsCovered(self: *const CmdState) bool {
        if (comptime !DEBUG_VERIFY_HOLDS) return true;
        if (self.debug_unbound_bufs.items.len == 0) return true;
        for (self.debug_unbound_bufs.items) |ub| {
            var found = false;
            for (self.debug_held_bufs.items) |hb| {
                if (hb == ub) {
                    found = true;
                    break;
                }
            }
            if (!found) return false;
        }
        return true;
    }
};

const EncState = struct {
    cb: Handle,
    raw: *anyopaque,
    pipeline_set: std.atomic.Value(bool) = .init(false),
    verify_isolated_custom_ok: if (VERIFY_READONLY_INPUTS) bool else void =
        if (VERIFY_READONLY_INPUTS) false else {},
};

var g_cmd_states: SlotTable(CmdState) = .{};
var g_enc_states: SlotTable(EncState) = .{};

pub fn cmdStatesLiveCountForTest() usize {
    comptime {
        if (!builtin.is_test) @compileError("cmdStatesLiveCountForTest is test-only");
    }
    return g_cmd_states.liveCountForTest();
}

pub const CommandBuffer = struct {
    vt: *const hal.VTable,
    raw: ?*anyopaque,
    handle: Handle = Handle.invalid,
    /// How long `wait()` may poll before it blocks. Whoever opens the command buffer sets it.
    wait_spin_ns: u64 = DEFAULT_WAIT_SPIN_NS,

    /// Covers a decode round (about 13 ms on Qwen4), where one late wake-up per round costs about 0.5% of
    /// decode. A long prefill blocks after it instead of holding a core.
    pub const DEFAULT_WAIT_SPIN_NS: u64 = 20 * std.time.ns_per_ms;

    /// Test-only helper for unit/GPU tests that own a bare `device.Stream` without a `Context`.
    /// Production callers must use `Context.beginCommandBuffer` or `beginWithHoldContext` with the
    /// stream's owning `HoldContext` (enforced by Clause 1c).
    pub fn begin(stream: device.Stream, unretained: bool) Error!CommandBuffer {
        comptime {
            if (!builtin.is_test) {
                @compileError("CommandBuffer.begin is test-only; use Context.beginCommandBuffer or beginWithHoldContext");
            }
        }
        const S = struct {
            var test_ledger = @import("device_facts.zig").MemoryLedger.init(std.math.maxInt(u64));
        };
        const hc = try HoldContext.createForQueue(
            stream.raw,
            stream.vt.residencyAdd,
            stream.vt.residencyRemove,
            stream.vt.residencyCommit,
            &S.test_ledger,
        );
        defer hc.unref();
        return beginWithHoldContextImpl(stream, unretained, hc, false);
    }

    pub fn beginWithHoldContext(stream: device.Stream, unretained: bool, hold_ctx: *HoldContext) Error!CommandBuffer {
        return beginWithHoldContextImpl(stream, unretained, hold_ctx, false);
    }

    /// Begin a timeline command buffer owned exclusively by `ActiveStream` (enforced by zigcheck
    /// row `MP-2`). Binds on timeline CBs do not raise `Hold.foreign_holds`, enabling same-stream
    /// FIFO MemPool reuse once the CPU drops its `ArrayBox` reference.
    pub fn beginTimelineWithHoldContext(stream: device.Stream, unretained: bool, hold_ctx: *HoldContext) Error!CommandBuffer {
        return beginWithHoldContextImpl(stream, unretained, hold_ctx, true);
    }

    fn beginWithHoldContextImpl(
        stream: device.Stream,
        unretained: bool,
        hold_ctx: *HoldContext,
        is_timeline: bool,
    ) Error!CommandBuffer {
        // Clause 1c: every CB on a queue MUST carry that queue's owning `HoldContext` so
        // `HoldContext.closeOwner()` + `waitForInflightHandlers()` covers every CB on the queue.
        if (!hold_ctx.matchesQueue(stream.raw)) return Error.UnsupportedOperation;
        const raw = try stream.vt.cmdBegin(stream.raw, unretained);
        errdefer stream.vt.cmdRelease(raw);
        // `CmdState` retains `hold_ctx` across the CB's lifetime (released in `wait()`/`release()`),
        // keeping `hold_ctx` alive even if `Context.deinit` finishes before `commitAsync`/`release` (P16).
        hold_ctx.retain();
        errdefer hold_ctx.unref();
        const handle = g_cmd_states.acquire(std.heap.page_allocator, .{
            .phase = .recording,
            .hold_ctx = hold_ctx,
            .holds = .{ .is_timeline = is_timeline },
            .verify_queue_raw = if (VERIFY_READONLY_INPUTS) stream.raw else {},
            .verify_cb_raw = if (VERIFY_READONLY_INPUTS) raw else {},
            .unretained = unretained,
        }) catch return Error.OutOfMemory;
        return .{ .vt = stream.vt, .raw = raw, .handle = handle };
    }

    /// `-Dverify-readonly-inputs` only: wrap an already-encoded raw command buffer handle for
    /// synchronous commit+wait through `CommandBuffer.commitAndWait` (honoring `OG-3` and the
    /// mandatory completion handler). The caller's outer `CommandBuffer` retains all holds across
    /// the synchronous wait.
    fn adoptRawForVerify(vt: *const hal.VTable, queue_raw: *anyopaque, raw: *anyopaque, hold_ctx: *HoldContext, isolated: bool) Error!CommandBuffer {
        if (comptime !VERIFY_READONLY_INPUTS) return Error.UnsupportedOperation;
        hold_ctx.retain();
        errdefer hold_ctx.unref();
        const handle = g_cmd_states.acquire(std.heap.page_allocator, .{
            .phase = .recording,
            .hold_ctx = hold_ctx,
            .debug_has_graph_hold = true,
            .verify_queue_raw = if (VERIFY_READONLY_INPUTS) queue_raw else {},
            .verify_cb_raw = if (VERIFY_READONLY_INPUTS) raw else {},
            .verify_isolated = if (VERIFY_READONLY_INPUTS) isolated else {},
        }) catch return Error.OutOfMemory;
        return .{ .vt = vt, .raw = raw, .handle = handle };
    }

    /// `-Dverify-readonly-inputs` only: begin an isolated command buffer on `(vt, queue_raw)`
    /// using the outer CB's `HoldContext` (all buffer holds remain pinned on the outer CB).
    pub fn beginIsolatedForVerify(vt: *const hal.VTable, queue_raw: *anyopaque, hold_ctx: *HoldContext) Error!CommandBuffer {
        if (comptime !VERIFY_READONLY_INPUTS) return Error.UnsupportedOperation;
        const raw = try vt.cmdBegin(queue_raw, false);
        errdefer vt.cmdRelease(raw);
        return adoptRawForVerify(vt, queue_raw, raw, hold_ctx, true);
    }

    fn readVerifyCbRawLocked(st: *CmdState, _: void) ?*anyopaque {
        if (comptime !VERIFY_READONLY_INPUTS) return null;
        return st.verify_cb_raw;
    }

    inline fn currentRaw(self: CommandBuffer) ?*anyopaque {
        if (comptime !VERIFY_READONLY_INPUTS) return self.raw;
        if (self.raw == null) return null;
        return (g_cmd_states.withLocked(self.handle, {}, readVerifyCbRawLocked) orelse return self.raw) orelse self.raw;
    }

    /// Attach a resource `Hold` directly to this recording/encoding command buffer.
    pub fn addHold(self: CommandBuffer, h: *Hold) Error!void {
        if (self.raw == null) return Error.CommandBufferBeginFailed;
        const AddCtx = struct { h: *Hold, buf: ?*anyopaque, graph: bool };
        const res = g_cmd_states.withLocked(self.handle, AddCtx{ .h = h, .buf = null, .graph = false }, addHoldLocked) orelse
            return Error.UnsupportedOperation;
        return res;
    }

    /// Attach a graph-level `Hold` covering all buffers encoded by a replay batch.
    pub fn addGraphHold(self: CommandBuffer, h: *Hold) Error!void {
        if (self.raw == null) return Error.CommandBufferBeginFailed;
        const AddCtx = struct { h: *Hold, buf: ?*anyopaque, graph: bool };
        const res = g_cmd_states.withLocked(self.handle, AddCtx{ .h = h, .buf = null, .graph = true }, addHoldLocked) orelse
            return Error.UnsupportedOperation;
        return res;
    }

    fn addHoldLocked(st: *CmdState, ctx: anytype) Error!void {
        if (st.phase == .committed) return Error.CommandBufferCommitFailed;
        try st.holds.appendOpen(ctx.h);
        if (comptime DEBUG_VERIFY_HOLDS) {
            if (ctx.graph) {
                st.debug_has_graph_hold = true;
            } else if (ctx.buf) |b| {
                st.debug_held_bufs.append(std.heap.c_allocator, b) catch {};
            }
        }
    }

    fn recordUnboundBufLocked(st: *CmdState, buf: *anyopaque) void {
        if (comptime DEBUG_VERIFY_HOLDS) {
            st.debug_unbound_bufs.append(std.heap.c_allocator, buf) catch {};
        }
    }

    fn hasGraphHoldLocked(st: *CmdState, _: void) bool {
        return st.debug_has_graph_hold;
    }

    fn hasHoldLocked(st: *CmdState, h: *Hold) bool {
        return st.holds.contains(h);
    }

    /// Returns `true` iff `h` is currently recorded in this command buffer's `HoldList`.
    pub fn hasHold(self: CommandBuffer, h: *Hold) bool {
        if (self.raw == null) return false;
        return g_cmd_states.withLocked(self.handle, h, hasHoldLocked) orelse false;
    }

    /// Move ownership of this `CommandBuffer` to the caller, clearing both `raw` and
    /// `handle` on `self` so a subsequent `errdefer self.release()` is a safe no-op.
    pub fn take(self: *CommandBuffer) CommandBuffer {
        const moved = self.*;
        self.raw = null;
        self.handle = Handle.invalid;
        return moved;
    }

    fn readPhase(st: *CmdState, _: void) Phase {
        return st.phase;
    }

    /// Returns the live lifecycle phase of this command buffer, or `null` if moved-from,
    /// released, completed (`done`), or stale.
    pub fn phase(self: CommandBuffer) ?Phase {
        if (self.raw == null) return null;
        return g_cmd_states.withLocked(self.handle, {}, readPhase);
    }

    /// Encode a GPU-side wait for `ev >= value` before subsequent encoders on this command buffer.
    ///
    /// Caller contract: because `commitAsync` enforces `HoldContext.MAX_INFLIGHT_CBS`, any event
    /// waited on by a committed command buffer must already be committed/scheduled for signaling
    /// before this command buffer commits (or signaled independently of the committing thread).
    /// Encoding a wait on an event that only a later commit on the same thread would signal can
    /// deadlock once `MAX_INFLIGHT_CBS` command buffers are in flight.
    pub fn waitSharedEvent(self: CommandBuffer, ev: Event, value: u64) Error!void {
        const raw = self.currentRaw() orelse return Error.CommandBufferBeginFailed;
        if (ev.vt != self.vt) return Error.UnsupportedOperation;
        const p = g_cmd_states.withLocked(self.handle, {}, readPhase) orelse return Error.UnsupportedOperation;
        return switch (p) {
            .recording => self.vt.cmdWaitEvent(raw, ev.raw, value),
            .encoding => Error.EncoderBeginFailed,
            .committed => Error.CommandBufferCommitFailed,
        };
    }

    pub fn signalSharedEvent(self: CommandBuffer, ev: Event, value: u64) Error!void {
        const raw = self.currentRaw() orelse return Error.CommandBufferBeginFailed;
        if (ev.vt != self.vt) return Error.UnsupportedOperation;
        const p = g_cmd_states.withLocked(self.handle, {}, readPhase) orelse return Error.UnsupportedOperation;
        return switch (p) {
            .recording => self.vt.cmdSignalEvent(raw, ev.raw, value),
            .encoding => Error.EncoderBeginFailed,
            .committed => Error.CommandBufferCommitFailed,
        };
    }

    fn isRecording(st: CmdState) bool {
        return st.phase == .recording;
    }

    fn isCommitted(st: CmdState) bool {
        return st.phase == .committed;
    }

    const ClaimEncodingResult = enum { busy, normal, isolated_verify };

    fn claimEncoding(st: *CmdState, concurrent: bool) ClaimEncodingResult {
        if (st.phase != .recording) return .busy;
        st.phase = .encoding;
        st.active_enc = Handle.invalid;
        if (comptime VERIFY_READONLY_INPUTS) {
            st.verify_concurrent = concurrent;
            if (st.verify_isolated) return .isolated_verify;
        }
        return .normal;
    }

    fn finishBeginEncoding(st: *CmdState, eh: Handle) *HoldList {
        st.active_enc = eh;
        return &st.holds;
    }

    fn rollbackBeginEncoding(st: *CmdState, _: void) void {
        st.phase = .recording;
        st.active_enc = Handle.invalid;
    }

    fn beginComputeImpl(self: CommandBuffer, concurrent: bool) Error!Encoder {
        const raw = self.currentRaw() orelse return Error.CommandBufferBeginFailed;
        const claim = g_cmd_states.withLocked(self.handle, concurrent, claimEncoding) orelse return Error.UnsupportedOperation;
        if (claim == .busy) return Error.EncoderBeginFailed;
        const enc = (if (concurrent) blk: {
            if (self.vt.cmdBeginComputeConcurrent) |f| break :blk f(raw);
            break :blk self.vt.cmdBeginCompute(raw);
        } else self.vt.cmdBeginCompute(raw)) catch |err| {
            _ = g_cmd_states.withLocked(self.handle, {}, rollbackBeginEncoding);
            return err;
        };
        const eh = g_enc_states.acquire(std.heap.page_allocator, .{
            .cb = self.handle,
            .raw = enc,
            .verify_isolated_custom_ok = if (VERIFY_READONLY_INPUTS) (claim == .isolated_verify and !concurrent) else {},
        }) catch {
            RawEncVt.unwrap(self.vt._raw_enc_vt).encEnd(enc);
            _ = g_cmd_states.withLocked(self.handle, {}, rollbackBeginEncoding);
            return Error.OutOfMemory;
        };
        const holds_ptr = g_cmd_states.withLocked(self.handle, eh, finishBeginEncoding) orelse {
            _ = g_enc_states.retire(eh);
            RawEncVt.unwrap(self.vt._raw_enc_vt).encEnd(enc);
            return Error.UnsupportedOperation;
        };
        return .{
            .vt = self.vt,
            .raw = enc,
            .handle = self.handle,
            .enc_handle = eh,
            .cmd_holds = if (!DEBUG_VERIFY_HOLDS) holds_ptr else null,
        };
    }

    pub fn beginCompute(self: CommandBuffer) Error!Encoder {
        return self.beginComputeImpl(false);
    }

    /// Begin a concurrent compute encoder (`MTLDispatchTypeConcurrent` on Metal), where independent
    /// dispatches overlap across GPU cores and RAW/WAW/WAR ordering is enforced via explicit
    /// `memoryBarrierBuffers()` barriers. Falls back to `beginCompute()` if unsupported.
    pub fn beginComputeConcurrent(self: CommandBuffer) Error!Encoder {
        return self.beginComputeImpl(true);
    }

    const UserHandlerCtx = struct {
        cb_fn: hal.CmdCompletedFn,
        ctx: ?*anyopaque,
    };

    const RegisterHandlerRes = enum { ok, encoding, committed, already_registered };

    fn registerUserHandlerLocked(st: *CmdState, c: UserHandlerCtx) RegisterHandlerRes {
        switch (st.phase) {
            .recording => {
                if (st.user_completed_fn != null) return .already_registered;
                st.user_completed_fn = c.cb_fn;
                st.user_completed_ctx = c.ctx;
                return .ok;
            },
            .encoding => return .encoding,
            .committed => return .committed,
        }
    }

    /// Registers a caller completion callback (e.g. `ActiveStream.onCmdBufCompleted`)
    /// on a `.recording` command buffer. A second registration on the same command buffer is
    /// refused with `Error.UnsupportedOperation`. `commitAsync` always installs the mandatory
    /// backend completion hook, which runs the single completion sequence and this callback.
    pub fn addCompletedHandler(self: CommandBuffer, cb_fn: hal.CmdCompletedFn, ctx: ?*anyopaque) Error!void {
        const raw = self.raw orelse return Error.CommandBufferBeginFailed;
        _ = raw;
        const res = g_cmd_states.withLocked(self.handle, UserHandlerCtx{ .cb_fn = cb_fn, .ctx = ctx }, registerUserHandlerLocked) orelse
            return Error.UnsupportedOperation;
        return switch (res) {
            .ok => {},
            .encoding => Error.EncoderBeginFailed,
            .committed => Error.CommandBufferCommitFailed,
            .already_registered => Error.UnsupportedOperation,
        };
    }

    const CommitPrepResult = union(enum) {
        wrong_phase,
        unheld_buffer,
        owner_closed,
        ok: struct {
            hc: *HoldContext,
            depth: u32,
        },
    };

    fn prepareCommitAsyncLocked(st: *CmdState, dst: *HandlerPayload) CommitPrepResult {
        if (st.phase != .recording) return .wrong_phase;
        if (comptime DEBUG_VERIFY_HOLDS) {
            if (!st.verifyHoldsCovered()) {
                return .unheld_buffer;
            }
        }
        // Admit the in-flight handler BEFORE flipping `.committed` (single `g_cmd_states` lock
        // per commit; `hc.mu` is a strict leaf lock so `SlotTable.lock -> hc.mu` is acyclic).
        // On `OWNER_CLOSED`, refuse cleanly while leaving the CB `.recording` and holds open (H3/H6).
        const depth = st.hold_ctx.beginHandler() orelse return .owner_closed;

        st.phase = .committed;
        st.deinitDebug();

        const user_fn = st.user_completed_fn;
        const user_ctx = st.user_completed_ctx;
        st.user_completed_fn = null;
        st.user_completed_ctx = null;

        // Every committed command buffer installs the mandatory completion hook, even with
        // no holds and no user callback, so `inflight_handlers` and stream reaps observe every CB.
        st.holds.promoteAllOpenToGpu();
        dst.hold_ctx = st.hold_ctx;
        dst.user_fn = user_fn;
        dst.user_ctx = user_ctx;
        st.holds.moveInto(&dst.holds);
        return .{ .ok = .{ .hc = st.hold_ctx, .depth = depth } };
    }

    /// Retires `CmdState` and releases the uncommitted backend handle once on any post-promotion
    /// failure exit of `commitAsync`, so `phase()` never reports `.committed` for a buffer that
    /// never ran and subsequent `wait()` / `release()` fail closed / no-op cleanly.
    /// `refused_by` tells whether the backend saw the commit. After its error nothing can run.
    fn abortFailedCommit(
        self: CommandBuffer,
        raw: *anyopaque,
        payload: *HandlerPayload,
        hc: *HoldContext,
        host_id: ?usize,
        refused_by: enum { core, backend },
    ) void {
        if (host_id) |id| _ = g_payload_pool.takeById(id);
        var gpu_done = true;
        if (g_cmd_states.retireTake(self.handle)) |st_val| {
            var st = st_val;
            defer st.hold_ctx.unref();
            st.deinitDebug();
            switch (refused_by) {
                .core => gpu_done = releaseUncommitted(self.vt, raw, st.unretained),
                .backend => self.vt.cmdRelease(raw),
            }
        }
        if (gpu_done) payload.holds.releaseAllGpu(hc) else payload.holds.markAllFaulted(hc);
        payload.ready.store(0, .monotonic);
        g_payload_pool.release(payload);
    }

    pub fn commitAsync(self: CommandBuffer) Error!void {
        const raw = self.currentRaw() orelse return Error.CommandBufferCommitFailed;

        if (comptime builtin.is_test) {
            if (g_test_before_begin_handler_hook.load(.acquire)) |hook| hook();
        }

        const payload = try g_payload_pool.acquire();
        const prep = g_cmd_states.withLocked(self.handle, payload, prepareCommitAsyncLocked) orelse {
            g_payload_pool.release(payload);
            return Error.UnsupportedOperation;
        };

        const admitted = switch (prep) {
            .wrong_phase, .owner_closed => {
                g_payload_pool.release(payload);
                return Error.CommandBufferCommitFailed;
            },
            .unheld_buffer => {
                g_payload_pool.release(payload);
                return Error.UnsupportedOperation;
            },
            .ok => |a| a,
        };

        const hc = admitted.hc;
        const depth = admitted.depth;
        var handler_handed_off = false;
        errdefer if (!handler_handed_off) hc.endHandler();

        const need_cap_wait = (depth > HoldContext.MAX_INFLIGHT_CBS);
        // Only take an extra `hc` ref if we will call `waitForCapacity()` after `cmdCommitAsync`
        // (otherwise `beginHandler`'s ref keeps `hc` alive until `endHandler()` runs).
        if (need_cap_wait) hc.retain();
        defer if (need_cap_wait) hc.unref();

        payload.vt = self.vt;
        payload.ready.store(1, .release);
        const host_id = g_payload_pool.registerId(payload) catch |e| {
            self.abortFailedCommit(raw, payload, hc, null, .core);
            return e;
        };
        const host_cookie: ?*anyopaque = @ptrFromInt(host_id);

        self.vt.cmdAddCompletedHandler(raw, onCmdBufCompletedTrampoline, host_cookie) catch |e| {
            self.abortFailedCommit(raw, payload, hc, host_id, .core);
            return e;
        };

        if (comptime builtin.is_test) {
            if (g_test_after_promote_hook.load(.acquire)) |hook| hook();
        }

        self.vt.cmdCommitAsync(raw) catch |e| {
            // Backend refused commit; handler will never execute. Unregister host ID first so
            // any illegal late callback fails closed without touching released payload memory.
            self.abortFailedCommit(raw, payload, hc, host_id, .backend);
            return e;
        };

        handler_handed_off = true;

        // Bound in-flight command buffers to `HoldContext.MAX_INFLIGHT_CBS` (10) so fast
        // CPU encoders cannot accumulate unbounded intermediate buffers ahead of the GPU.
        if (need_cap_wait) {
            hc.waitForCapacity();
        }
    }

    pub fn wait(self: *CommandBuffer) Error!GpuTiming {
        const orig_raw = self.raw orelse return Error.CommandBufferExecutionFailed;
        const h = self.handle;
        switch (g_cmd_states.retireTakeIf(h, isCommitted)) {
            .stale => return Error.UnsupportedOperation,
            .rejected => return Error.CommandBufferExecutionFailed,
            .retired => |st_val| {
                var st = st_val;
                defer st.hold_ctx.unref();
                self.raw = null;
                self.handle = Handle.invalid;
                st.deinitDebug();
                const raw = if (comptime VERIFY_READONLY_INPUTS) (st.verify_cb_raw orelse orig_raw) else orig_raw;
                return self.vt.cmdWait(raw, self.wait_spin_ns);
            },
        }
    }

    pub fn commitAndWait(self: *CommandBuffer) Error!GpuTiming {
        try self.commitAsync();
        return self.wait();
    }

    pub fn release(self: *CommandBuffer) void {
        const orig_raw = self.raw orelse {
            self.handle = Handle.invalid;
            return;
        };
        const h = self.handle;
        self.raw = null;
        self.handle = Handle.invalid;
        var st = g_cmd_states.retireTake(h) orelse return;
        defer st.hold_ctx.unref();
        st.deinitDebug();
        if (st.phase == .encoding and st.active_enc.isValid()) {
            if (g_enc_states.retireTake(st.active_enc)) |es| {
                RawEncVt.unwrap(self.vt._raw_enc_vt).encEnd(es.raw);
            }
        }
        const raw_opt: ?*anyopaque = if (comptime VERIFY_READONLY_INPUTS) st.verify_cb_raw else orig_raw;
        if (st.phase == .committed) {
            if (raw_opt) |raw| self.vt.cmdRelease(raw);
            return;
        }
        const gpu_done = if (raw_opt) |raw| releaseUncommitted(self.vt, raw, st.unretained) else true;
        if (gpu_done) {
            st.holds.releaseAllOpen();
        } else {
            st.holds.promoteAllOpenToGpu();
            st.holds.markAllFaulted(st.hold_ctx);
        }
    }
};

const StagedSlot = struct {
    active: bool = false,
    binding: replay_mod.SlotBinding = .{},
};

/// `dispatch_threadgroups_in_slices` (mlx/backend/metal/utils.h:33-52) over rows: Metal truncates a
/// grid past UINT32_MAX threads, so stock launches at most this many threadgroups at a time and
/// moves the buffer offsets. A recorded launch takes the bindings with it, so set all of them per slice.
pub const RowSlices = struct {
    n_rows: u64,
    group_size: u32,
    start: u64 = 0,

    pub const Slice = struct { start: u64, rows: u32 };

    pub fn next(self: *RowSlices) ?Slice {
        if (self.start >= self.n_rows) return null;
        const max_groups: u64 = (std.math.maxInt(u32) / self.group_size) & ~@as(u32, 15);
        const n = @min(max_groups, self.n_rows - self.start);
        defer self.start += n;
        return .{ .start = self.start, .rows = @intCast(n) };
    }
};

/// Compute command encoder wrapper.
///
/// Ownership contract: `Encoder` carries per-encoder caches (`last_pso_raw`, `bound_tgmem_mask`,
/// `dispatch_tgmem_mask`) and MUST be passed by pointer (`*Encoder`) — never copied by value
/// while encoding, or per-encoder cache state can diverge from the underlying backend encoder.
pub const Encoder = struct {
    vt: *const hal.VTable,
    raw: ?*anyopaque,
    handle: Handle = Handle.invalid,
    enc_handle: Handle = Handle.invalid,
    current_max_tg: u32 = 0,
    dispatch_count: u32 = 0,
    // Per-encoder caches (always fresh on `beginCompute*`; never carried across encoders).
    last_pso_raw: ?*anyopaque = null,
    bound_kernel_id: u64 = 0,
    bound_written_slots: ?u32 = null,
    bound_inline_mask: u32 = 0,
    bound_tgmem_mask: u32 = 0,
    dispatch_tgmem_mask: u32 = 0,
    /// Direct-mapped repeat-bind cache + cached `CmdState.holds` pointer (populated when
    /// `!DEBUG_VERIFY_HOLDS`, cleared on `end()`; `SlotTable` slabs never move).
    cmd_holds: ?*HoldList = null,
    seen_holds: [16]?*Hold = @splat(null),

    // Optional automatic ReplayGraph recorder (zero overhead when null).
    recorder: ?*ReplayGraph = null,
    staged_pso: ?Pipeline = null,
    staged_barrier: bool = false,
    staged_tgmem_len: usize = 0,
    staged_tgmem_idx: u32 = 0,
    staged_slots: [types.MAX_METAL_BUFFERS]StagedSlot = @splat(.{}),

    fn cmdStatePresentLocked(_: *CmdState, _: void) bool {
        return true;
    }

    fn verifyLive(self: *const Encoder, require_pipeline: bool) Error!void {
        // Enforce `live XOR recording`: an encoder may never carry both a live backend handle
        // and an attached ReplayGraph recorder.
        if (self.raw != null and self.recorder != null) {
            return Error.UnsupportedOperation;
        }
        // Recorder-only encoders (`raw == null`, `recorder != null`) carry no CmdState.
        if (self.raw == null) {
            if (self.recorder != null) return;
            return Error.EncoderBeginFailed;
        }
        // Lock-free validation: `EncState` is acquired only in `beginComputeImpl` and retired ONLY
        // on the caller thread (`Encoder.end` / `CommandBuffer.release`), with release/acquire
        // publication on `SlotTable.meta`. Zero spinlock acquisitions on live binds.
        if (g_enc_states.resolve(self.enc_handle)) |es| {
            if (require_pipeline and !es.pipeline_set.load(.acquire)) return Error.FunctionNotFound;
            return;
        }
        if (g_cmd_states.withLocked(self.handle, {}, cmdStatePresentLocked) == null) {
            return Error.UnsupportedOperation;
        }
        return Error.EncoderBeginFailed;
    }

    inline fn rawEncVt(self: *const Encoder) *const RawEncVt {
        return RawEncVt.unwrap(self.vt._raw_enc_vt);
    }

    fn resetStaleTgmem(self: *Encoder, raw: *anyopaque) void {
        var stale = self.bound_tgmem_mask & ~self.dispatch_tgmem_mask;
        while (stale != 0) {
            const idx: u32 = @ctz(stale);
            self.rawEncVt().encSetSharedMem(raw, 0, idx);
            const bit = @as(u32, 1) << @intCast(idx);
            self.bound_tgmem_mask &= ~bit;
            stale &= ~bit;
        }
    }

    /// Public lifecycle gate for callers that encode directly onto `enc.raw` (e.g. `ReplayGraph`).
    pub fn checkLive(self: *const Encoder) Error!void {
        return self.verifyLive(false);
    }

    /// Flush any pending sticky threadgroup-memory resets before raw backend encoding (e.g. `encReplayBatch`)
    /// and invalidate per-encoder PSO/tgmem caches since raw encoding mutates backend encoder state directly.
    pub fn prepareDirectRawEncode(self: *Encoder) void {
        if (self.raw) |raw| {
            self.dispatch_tgmem_mask = 0;
            self.resetStaleTgmem(raw);
        }
        self.last_pso_raw = null;
        self.bound_kernel_id = 0;
        self.bound_written_slots = null;
        self.bound_inline_mask = 0;
    }

    pub fn invalidateCachedState(self: *Encoder) void {
        self.last_pso_raw = null;
        self.current_max_tg = 0;
        self.bound_kernel_id = 0;
        self.bound_written_slots = null;
        self.bound_inline_mask = 0;
        self.bound_tgmem_mask = 0;
        self.dispatch_tgmem_mask = 0;
    }

    /// Attach (or detach with `null`) a `ReplayGraph` recorder to a recorder-only `Encoder`
    /// (`raw == null`). Refuses live encoders (`raw != null`) with `Error.UnsupportedOperation`
    /// to preserve the `live XOR recording` invariant.
    pub fn attachRecorder(self: *Encoder, graph: ?*ReplayGraph) Error!void {
        if (graph != null and self.raw != null) {
            return Error.UnsupportedOperation;
        }
        if (graph) |g| g.invalidateBaked();
        self.recorder = graph;
        self.staged_barrier = false;
        self.staged_tgmem_len = 0;
        self.staged_slots = @splat(.{});
    }

    /// Bind an unspecialized compute pipeline after verifying its comptime-hashed `kernel_id`
    /// against `ticket`. Refuses pipelines compiled with Metal function constants
    /// (`Error.UnvalidatedDispatch`) so dispatchers cannot accidentally bypass constant-vs-`Params`
    /// verification; specialized pipelines must bind via `quickgroup_fusion.params.bindSpecialized`
    /// or `Encoder.bindSpecializedPipeline`.
    pub fn bindPipeline(self: *Encoder, ticket: op_contract.DispatchTicket, pso: Pipeline) Error!void {
        if (pso.has_fn_consts or pso.fn_consts != null) return Error.UnvalidatedDispatch;
        return self.bindPipelineInner(ticket, pso);
    }

    /// Bind a pipeline whose Metal function constants match `expected_fc`.
    /// Enforces exact constant-set equality against `pso` in all build modes (including
    /// `ReleaseFast`) and returns `Error.FnConstParamMismatch` on any discrepancy.
    /// Note: this checks `expected_fc` against `pso`, NOT KGDAG host `Params` structs directly;
    /// KGDAG callers must bind via `quickgroup_fusion.params.bindSpecialized` /
    /// `requireAndBindSpecialized` so every constant is verified against `Params`.
    pub fn bindSpecializedPipeline(
        self: *Encoder,
        ticket: op_contract.DispatchTicket,
        pso: Pipeline,
        expected_fc: *const device.FnConstants,
    ) Error!void {
        if (pso.fn_consts) |actual| {
            if (!std.mem.eql(u8, std.mem.sliceAsBytes(actual.slice()), std.mem.sliceAsBytes(expected_fc.slice()))) {
                return Error.FnConstParamMismatch;
            }
        } else if (pso.has_fn_consts) {
            if (expected_fc.len == 0 or pso.fn_consts_hash != device.PipelineCache.hashFnConstants(expected_fc)) {
                return Error.FnConstParamMismatch;
            }
        } else if (expected_fc.len != 0) {
            return Error.FnConstParamMismatch;
        }
        return self.bindPipelineInner(ticket, pso);
    }

    fn bindPipelineInner(self: *Encoder, ticket: op_contract.DispatchTicket, pso: Pipeline) Error!void {
        op_contract.checkBind(ticket, pso.kernel_id) catch return Error.UnvalidatedDispatch;
        if (self.raw) |raw| {
            const switched = self.last_pso_raw != pso.raw;
            const es = g_enc_states.resolve(self.enc_handle) orelse return;
            if (switched) {
                // Always-on crash fix: clear stale dynamic tgmem slots on PSO switch.
                self.resetStaleTgmem(raw);
                self.rawEncVt().encSetKernel(raw, pso.raw);
                self.last_pso_raw = pso.raw;
            }
            es.pipeline_set.store(true, .release);
        } else if (self.recorder == null) {
            return;
        }
        self.current_max_tg = pso.max_tg_threads;
        self.bound_kernel_id = pso.kernel_id;
        self.bound_written_slots = pso.written_slots;
        if (self.recorder != null) {
            self.staged_pso = pso;
        }
    }

    /// Check that an inline bind (`setBytes` / `inline_ptr`) does not target a reflected written
    /// slot on a `qs_ck_*` custom-kernel pipeline (and refuse `qs_ck_*` pipelines without
    /// reflection metadata).
    inline fn checkInlineSlotAllowed(self: *const Encoder, index: u32) Error!void {
        if (isCustomKernelId(self.bound_kernel_id)) {
            const ws = self.bound_written_slots orelse return Error.UnsupportedOperation;
            if ((ws & (@as(u32, 1) << @as(u5, @intCast(index)))) != 0) {
                return Error.UnsupportedOperation;
            }
        }
    }

    fn readVerifyIsolatedEncLocked(es: *EncState, _: void) bool {
        if (comptime !VERIFY_READONLY_INPUTS) return true;
        return es.verify_isolated_custom_ok;
    }

    /// Returns true when a live `Encoder` was created from `CommandBuffer.beginIsolatedForVerify`
    /// (non-concurrent) and is therefore authorized to dispatch `qs_ck_*` custom kernels under
    /// `-Dverify-readonly-inputs`. State lives in module-private `g_enc_states` so callers
    /// cannot forge authorization by mutating `Encoder` fields.
    pub inline fn isVerifyIsolatedCustomAllowed(self: *const Encoder) bool {
        if (comptime !VERIFY_READONLY_INPUTS) return true;
        return g_enc_states.withLocked(self.enc_handle, {}, readVerifyIsolatedEncLocked) orelse false;
    }

    /// Check at dispatch time that any bound `qs_ck_*` pipeline has reflection metadata, no
    /// reflected written slot is currently bound via inline bytes, and under
    /// `-Dverify-readonly-inputs` live encoders must be isolated verify encoders.
    inline fn checkCustomKernelDispatchAllowed(self: *const Encoder) Error!void {
        if (isCustomKernelId(self.bound_kernel_id)) {
            const ws = self.bound_written_slots orelse return Error.UnsupportedOperation;
            if ((ws & self.bound_inline_mask) != 0) {
                return Error.UnsupportedOperation;
            }
            if (comptime VERIFY_READONLY_INPUTS) {
                if (self.raw != null and !self.isVerifyIsolatedCustomAllowed()) {
                    return Error.UnsupportedOperation;
                }
            }
        }
    }

    inline fn seenHoldSlot(h: *const Hold) usize {
        const x = @intFromPtr(h);
        return @intCast(((x >> 5) ^ (x >> 11)) & 15);
    }

    fn addHoldFast(self: *Encoder, h: *Hold, buf_raw: ?*anyopaque) Error!void {
        if (self.raw == null) return;
        const slot = seenHoldSlot(h);
        if (comptime !DEBUG_VERIFY_HOLDS) {
            if (self.seen_holds[slot] == h) return;
            if (self.cmd_holds) |hl| {
                try hl.appendOpen(h);
                self.seen_holds[slot] = h;
                return;
            }
        }
        try self.addHoldForBuf(h, buf_raw);
        self.seen_holds[slot] = h;
    }

    /// Attach a resource `Hold` to the command buffer owning this encoder (e.g. `invokeTensors`).
    pub fn addHold(self: *const Encoder, h: *Hold) Error!void {
        if (self.raw == null) return;
        const AddCtx = struct { h: *Hold, buf: ?*anyopaque, graph: bool };
        const st = g_cmd_states.resolve(self.handle) orelse return Error.UnsupportedOperation;
        return CommandBuffer.addHoldLocked(st, AddCtx{ .h = h, .buf = null, .graph = false });
    }

    /// Attach a resource `Hold` associated with a specific backend buffer handle (for `verify_graph`).
    pub fn addHoldForBuf(self: *const Encoder, h: *Hold, buf_raw: ?*anyopaque) Error!void {
        if (self.raw == null) return;
        const AddCtx = struct { h: *Hold, buf: ?*anyopaque, graph: bool };
        const st = g_cmd_states.resolve(self.handle) orelse return Error.UnsupportedOperation;
        return CommandBuffer.addHoldLocked(st, AddCtx{ .h = h, .buf = buf_raw, .graph = false });
    }

    /// Attach a graph-level `Hold` covering static `.buffer` bindings encoded by `ReplayGraph.replay*`.
    /// Does NOT waive Debug `verify_graph` checks on eager `setBuffer`/`setTensor` binds or replay
    /// `.patch_tensor` inputs sharing the same command buffer.
    pub fn addGraphHold(self: *const Encoder, h: *Hold) Error!void {
        if (self.raw == null) return;
        const AddCtx = struct { h: *Hold, buf: ?*anyopaque, graph: bool };
        const res = g_cmd_states.withLocked(self.handle, AddCtx{ .h = h, .buf = null, .graph = true }, CommandBuffer.addHoldLocked) orelse
            return Error.UnsupportedOperation;
        return res;
    }

    fn pinHoldsLocked(st: *CmdState, _: void) Error!hold_mod.PinnedHolds {
        // A commit moves the holds out of the command buffer.
        if (st.phase == .committed) return Error.UnsupportedOperation;
        return hold_mod.PinnedHolds.init(st.hold_ctx, &st.holds);
    }

    /// Takes a second set of the holds that a commit of this command buffer would keep until the GPU is done.
    pub fn pinHolds(self: *const Encoder) Error!hold_mod.PinnedHolds {
        const res = g_cmd_states.withLocked(self.handle, {}, pinHoldsLocked) orelse return Error.UnsupportedOperation;
        return res;
    }

    /// Debug-only: true iff `addGraphHold` was attached to the command buffer owning this encoder.
    pub fn hasGraphHoldForDebug(self: *const Encoder) bool {
        if (comptime !DEBUG_VERIFY_HOLDS) return true;
        if (self.raw == null) return true;
        return g_cmd_states.withLocked(self.handle, {}, CommandBuffer.hasGraphHoldLocked) orelse false;
    }

    /// Debug-only: record a buffer handle bound without a covering hold so `commitAsync`/
    /// `commitAndWait` verifies it against `debug_held_bufs`.
    pub fn recordUnboundBufForDebug(self: *const Encoder, buf_handle: *anyopaque) void {
        if (comptime !DEBUG_VERIFY_HOLDS) return;
        if (self.raw == null) return;
        _ = g_cmd_states.withLocked(self.handle, buf_handle, CommandBuffer.recordUnboundBufLocked);
    }

    /// Replay-internal raw buffer bind used ONLY by `ReplayGraph.replayWithMode` for static
    /// `.buffer` bindings on live encoders. Refused while recording (use `setTensor` or
    /// `stageSlotBindingFromReplay`).
    pub fn setBufferFromReplay(self: *Encoder, buf_handle: *anyopaque, offset: usize, index: u32) Error!void {
        try self.verifyLive(false);
        if (self.recorder != null) return Error.UnsupportedOperation;
        if (index >= types.MAX_METAL_BUFFERS) return Error.BufferSlotOverflow;
        self.bound_inline_mask &= ~(@as(u32, 1) << @as(u5, @intCast(index)));
        if (self.raw) |raw| {
            if (comptime DEBUG_VERIFY_HOLDS) {
                if (!self.hasGraphHoldForDebug()) {
                    _ = g_cmd_states.withLocked(self.handle, buf_handle, CommandBuffer.recordUnboundBufLocked);
                }
            }
            self.rawEncVt().encSetBuffer(raw, buf_handle, offset, index);
        }
    }

    /// Replay-internal staging helper used ONLY by `ReplayGraph.replayWithMode` when replaying a
    /// recorded graph into another recording `Encoder`, preserving all location metadata intact
    /// while clearing source-graph `bytes_pool` verify-name offsets. When `is_inline` is true
    /// (inline-backed outer patch), validates `checkInlineSlotAllowed` and sets `bound_inline_mask`.
    pub fn stageSlotBindingFromReplay(self: *Encoder, binding: replay_mod.SlotBinding, is_inline: bool) Error!void {
        try self.verifyLive(false);
        if (self.recorder == null) return Error.UnsupportedOperation;
        if (binding.slot >= types.MAX_METAL_BUFFERS) return Error.BufferSlotOverflow;
        const bit = @as(u32, 1) << @as(u5, @intCast(binding.slot));
        if (is_inline) {
            try self.checkInlineSlotAllowed(binding.slot);
            self.bound_inline_mask |= bit;
        } else {
            self.bound_inline_mask &= ~bit;
        }
        var clean = binding;
        clean.verify_name_off = 0;
        clean.verify_name_len = 0;
        self.staged_slots[binding.slot] = .{
            .active = true,
            .binding = clean,
        };
    }

    pub fn setBufferHeld(self: *Encoder, buf_handle: *anyopaque, owner_hold: *Hold, offset: usize, index: u32) Error!void {
        try self.verifyLive(false);
        if (self.recorder != null) return Error.UnsupportedOperation;
        if (index >= types.MAX_METAL_BUFFERS) return Error.BufferSlotOverflow;
        if (self.raw) |raw| {
            try self.addHoldFast(owner_hold, buf_handle);
            self.rawEncVt().encSetBuffer(raw, buf_handle, offset, index);
        }
        self.bound_inline_mask &= ~(@as(u32, 1) << @as(u5, @intCast(index)));
    }

    pub fn setBuffer(self: *Encoder, buf_handle: *anyopaque, offset: usize, index: u32) Error!void {
        try self.verifyLive(false);
        if (self.recorder != null) return Error.UnsupportedOperation;
        if (index >= types.MAX_METAL_BUFFERS) return Error.BufferSlotOverflow;
        self.bound_inline_mask &= ~(@as(u32, 1) << @as(u5, @intCast(index)));
        if (self.raw) |raw| {
            if (comptime DEBUG_VERIFY_HOLDS) {
                _ = g_cmd_states.withLocked(self.handle, buf_handle, CommandBuffer.recordUnboundBufLocked);
            }
            self.rawEncVt().encSetBuffer(raw, buf_handle, offset, index);
        }
    }

    pub fn setBytes(self: *Encoder, ptr: *const anyopaque, len: usize, index: u32) Error!void {
        try self.verifyLive(false);
        if (index >= types.MAX_METAL_BUFFERS) return Error.BufferSlotOverflow;
        if (len == 0 or len > types.MAX_INLINE_BYTES) return Error.InvalidShape;
        try self.checkInlineSlotAllowed(index);
        self.bound_inline_mask |= (@as(u32, 1) << @as(u5, @intCast(index)));
        if (self.raw) |raw| self.rawEncVt().encSetBytes(raw, ptr, len, index);
        if (self.recorder) |graph| {
            const bytes: [*]const u8 = @ptrCast(ptr);
            const pool_off = try graph.appendRecordedBytes(bytes[0..len]);
            const sb = try replay_mod.SlotBinding.fromInlineBytes(@intCast(index), pool_off, len);
            self.staged_slots[index] = .{
                .active = true,
                .binding = sb,
            };
        }
    }

    pub fn setValue(self: *Encoder, comptime T: type, val: *const T, index: u32) Error!void {
        comptime {
            if (!op_contract.isAllowedSetValueType(T)) {
                @compileError("Encoder.setValue refuses hand-written struct '" ++ @typeName(T) ++
                    "': generate its header via kernel_abi (pub const qs_kernel_abi: op_contract.ParamsTag = .generated / .stock_mlx) or use a KGDAG HostParamsType");
            }
        }
        return self.setBytes(@ptrCast(val), @sizeOf(T), index);
    }

    pub fn setTensor(self: *Encoder, tensor: Tensor, index: u32) Error!void {
        return self.setTensorAccess(tensor, index, true, "");
    }

    pub fn setTensorReadOnly(self: *Encoder, tensor: Tensor, index: u32) Error!void {
        return self.setTensorAccess(tensor, index, false, "");
    }

    pub fn setTensorReadOnlyNamed(self: *Encoder, tensor: Tensor, index: u32, name: []const u8) Error!void {
        return self.setTensorAccess(tensor, index, false, name);
    }

    fn setTensorAccess(self: *Encoder, tensor: Tensor, index: u32, is_write: bool, verify_name: []const u8) Error!void {
        try self.verifyLive(false);
        if (index >= types.MAX_METAL_BUFFERS) return Error.BufferSlotOverflow;
        if (tensor.mtlBuf()) |b| {
            if (self.raw) |raw| {
                if (tensor.owner) |own| {
                    try self.addHoldFast(own, b);
                } else if (comptime DEBUG_VERIFY_HOLDS) {
                    _ = g_cmd_states.withLocked(self.handle, b, CommandBuffer.recordUnboundBufLocked);
                }
                self.rawEncVt().encSetBuffer(raw, b, tensor.byteOffset(), index);
            }
            if (self.recorder) |graph| {
                var sb = try replay_mod.SlotBinding.fromTensor(@intCast(index), is_write, tensor);
                if (comptime VERIFY_READONLY_INPUTS) {
                    if (verify_name.len > 0) {
                        const clen = @min(verify_name.len, std.math.maxInt(u16));
                        sb.verify_name_off = try graph.appendRecordedBytes(verify_name[0..clen]);
                        sb.verify_name_len = @intCast(clen);
                    }
                }
                self.staged_slots[index] = .{
                    .active = true,
                    .binding = sb,
                };
            }
            self.bound_inline_mask &= ~(@as(u32, 1) << @as(u5, @intCast(index)));
        } else if (tensor.inlineBytes()) |ib| {
            const nb = tensor.nbytes();
            if (nb == 0 or nb > types.MAX_INLINE_BYTES or nb > ib.len) return Error.InvalidShape;
            try self.checkInlineSlotAllowed(index);
            self.bound_inline_mask |= (@as(u32, 1) << @as(u5, @intCast(index)));
            if (self.raw) |raw| self.rawEncVt().encSetBytes(raw, ib.ptr, nb, index);
            if (self.recorder) |graph| {
                if (tensor.patchId() != null) {
                    const sb = try replay_mod.SlotBinding.fromTensor(@intCast(index), is_write, tensor);
                    self.staged_slots[index] = .{
                        .active = true,
                        .binding = sb,
                    };
                } else {
                    const pool_off = try graph.appendRecordedBytes(ib[0..nb]);
                    const sb = try replay_mod.SlotBinding.fromInlineBytes(@intCast(index), pool_off, nb);
                    self.staged_slots[index] = .{
                        .active = true,
                        .binding = sb,
                    };
                }
            }
        } else {
            return Error.InvalidShape;
        }
    }

    pub fn setThreadgroupMemory(self: *Encoder, len: usize, index: u32) Error!void {
        try self.verifyLive(false);
        if (index >= types.MAX_METAL_BUFFERS) return Error.BufferSlotOverflow;
        if (self.raw) |raw| {
            self.rawEncVt().encSetSharedMem(raw, len, index);
            const bit = @as(u32, 1) << @intCast(index);
            if (len > 0) {
                self.bound_tgmem_mask |= bit;
                self.dispatch_tgmem_mask |= bit;
            } else {
                self.bound_tgmem_mask &= ~bit;
                self.dispatch_tgmem_mask &= ~bit;
            }
        }
        if (self.recorder != null) {
            self.staged_tgmem_len = len;
            self.staged_tgmem_idx = index;
        }
    }

    pub fn memoryBarrierBuffers(self: *Encoder) void {
        self.verifyLive(false) catch return;
        if (self.raw) |raw| {
            self.rawEncVt().encBarrier(raw);
        }
        if (self.recorder != null) {
            self.staged_barrier = true;
        }
    }

    fn flushRecordedCmd(self: *Encoder, ticket: op_contract.DispatchTicket, grid: [3]u32, tg: [3]u32, use_threadgroups: bool) Error!void {
        const graph = self.recorder orelse return;
        const pso = self.staged_pso orelse return Error.EncoderBeginFailed;
        op_contract.checkBind(ticket, pso.kernel_id) catch return Error.UnvalidatedDispatch;
        const custom_ws: ?u32 = if (isCustomKernelId(pso.kernel_id))
            (pso.written_slots orelse return Error.UnsupportedOperation)
        else
            null;
        if (custom_ws) |ws| {
            for (self.staged_slots, 0..) |s, idx| {
                if (!s.active) continue;
                const reflected_write = (ws & (@as(u32, 1) << @as(u5, @intCast(idx)))) != 0;
                if (s.binding.kind == .inline_bytes and reflected_write) return Error.UnsupportedOperation;
            }
        }
        var staged_binds: [types.MAX_METAL_BUFFERS]replay_mod.SlotBinding = undefined;
        var binding_count: usize = 0;
        for (self.staged_slots, 0..) |s, idx| {
            if (!s.active) continue;
            const reflected_write = if (custom_ws) |ws|
                ((ws & (@as(u32, 1) << @as(u5, @intCast(idx)))) != 0)
            else
                false;
            var b = s.binding;
            b.is_write = b.is_write or reflected_write;
            staged_binds[binding_count] = b;
            binding_count += 1;
        }
        try graph.appendRecordedCmd(
            ticket,
            pso,
            staged_binds[0..binding_count],
            grid,
            tg,
            self.staged_tgmem_len,
            self.staged_tgmem_idx,
            self.staged_barrier,
            use_threadgroups,
        );

        self.staged_barrier = false;
        self.staged_tgmem_len = 0;
        self.staged_slots = @splat(.{});
    }

    pub const VerifyQueueCtx = struct {
        queue_raw: *anyopaque,
        hold_ctx: *HoldContext,
    };

    const VerifyFlushInfo = struct {
        queue_raw: *anyopaque,
        cb_raw: *anyopaque,
        hold_ctx: *HoldContext,
    };

    fn takeVerifyCbLocked(st: *CmdState, _: void) ?VerifyFlushInfo {
        if (comptime !VERIFY_READONLY_INPUTS) return null;
        const q = st.verify_queue_raw orelse return null;
        const cb = st.verify_cb_raw orelse return null;
        st.verify_cb_raw = null;
        return .{ .queue_raw = q, .cb_raw = cb, .hold_ctx = st.hold_ctx };
    }

    const VerifyReopenInfo = struct {
        unretained: bool,
        concurrent: bool,
    };

    fn readVerifyReopenLocked(st: *CmdState, _: void) VerifyReopenInfo {
        if (comptime !VERIFY_READONLY_INPUTS) return .{ .unretained = false, .concurrent = false };
        return .{ .unretained = st.unretained, .concurrent = st.verify_concurrent };
    }

    fn installVerifyCbLocked(st: *CmdState, next_cb: *anyopaque) void {
        if (comptime !VERIFY_READONLY_INPUTS) return;
        st.verify_cb_raw = next_cb;
    }

    fn installVerifyEncLocked(es: *EncState, next_enc: *anyopaque) void {
        es.raw = next_enc;
        es.pipeline_set.store(false, .release);
    }

    /// `-Dverify-readonly-inputs` only: ends the active compute encoder, commits and waits on the
    /// current command buffer through `CommandBuffer.commitAndWait` so all prior GPU writes on
    /// the queue are visible to CPU hashing, and returns the owning queue + `HoldContext`.
    /// Caller MUST pair with `verifyReopenAfterCustom`.
    pub fn verifyFlushQueueForCustom(self: *Encoder) Error!VerifyQueueCtx {
        if (comptime !VERIFY_READONLY_INPUTS) return Error.UnsupportedOperation;
        try self.verifyLive(false);
        const old_enc = self.raw orelse return Error.EncoderBeginFailed;
        const info = (g_cmd_states.withLocked(self.handle, {}, takeVerifyCbLocked) orelse
            return Error.UnsupportedOperation) orelse return Error.UnsupportedOperation;
        self.rawEncVt().encEnd(old_enc);
        self.raw = null;
        self.invalidateCachedState();
        var tmp_cb = CommandBuffer.adoptRawForVerify(self.vt, info.queue_raw, info.cb_raw, info.hold_ctx, false) catch |e| {
            self.vt.cmdRelease(info.cb_raw);
            return e;
        };
        defer tmp_cb.release();
        _ = try tmp_cb.commitAndWait();
        return .{ .queue_raw = info.queue_raw, .hold_ctx = info.hold_ctx };
    }

    /// `-Dverify-readonly-inputs` only: opens a fresh command buffer and compute encoder on
    /// `queue_raw` so subsequent commands and the caller's `enc.end()` / `cb.commit*()` proceed
    /// seamlessly after an isolated verified custom-kernel dispatch.
    pub fn verifyReopenAfterCustom(self: *Encoder, queue_raw: *anyopaque) Error!void {
        if (comptime !VERIFY_READONLY_INPUTS) return Error.UnsupportedOperation;
        const cfg = g_cmd_states.withLocked(self.handle, {}, readVerifyReopenLocked) orelse
            return Error.UnsupportedOperation;
        const next_cb = try self.vt.cmdBegin(queue_raw, cfg.unretained);
        errdefer self.vt.cmdRelease(next_cb);
        const next_enc = if (cfg.concurrent) blk: {
            if (self.vt.cmdBeginComputeConcurrent) |f| break :blk try f(next_cb);
            break :blk try self.vt.cmdBeginCompute(next_cb);
        } else try self.vt.cmdBeginCompute(next_cb);
        _ = g_cmd_states.withLocked(self.handle, next_cb, installVerifyCbLocked);
        _ = g_enc_states.withLocked(self.enc_handle, next_enc, installVerifyEncLocked);
        self.raw = next_enc;
        self.invalidateCachedState();
    }

    /// Dispatches threadgroups authorized by `ticket`, verifying the currently bound kernel ID
    /// before any backend vtable call.
    pub fn launchThreadgroups(
        self: *Encoder,
        ticket: op_contract.DispatchTicket,
        grid_tg: [3]u32,
        tg_threads: [3]u32,
    ) Error!void {
        op_contract.checkBind(ticket, self.bound_kernel_id) catch return Error.UnvalidatedDispatch;
        try self.verifyLive(true);
        try self.checkCustomKernelDispatchAllowed();
        if (grid_tg[0] == 0 or grid_tg[1] == 0 or grid_tg[2] == 0) return Error.InvalidShape;
        const tg_total: u64 = @as(u64, tg_threads[0]) *| @as(u64, tg_threads[1]) *| @as(u64, tg_threads[2]);
        if (tg_total == 0 or tg_total > self.current_max_tg) return Error.ThreadgroupSizeExceeded;
        // Metal keeps the threads of an axis in 32 bits and drops the rest without an error (#1666).
        // `RowSlices` splits such a launch.
        for (grid_tg, tg_threads) |groups, threads| {
            if (@as(u64, groups) * threads > std.math.maxInt(u32)) return Error.DispatchGridExceeded;
        }
        if (self.raw) |raw| {
            recordLiveDispatchKernelId(self.bound_kernel_id);
            self.rawEncVt().encLaunchBlocks(raw, grid_tg, tg_threads);
            self.dispatch_tgmem_mask = 0;
        }
        try self.flushRecordedCmd(ticket, grid_tg, tg_threads, true);
        self.bound_inline_mask = 0;
        self.dispatch_count += 1;
    }

    /// Dispatches threads authorized by `ticket`, verifying the currently bound kernel ID
    /// before any backend vtable call.
    pub fn launchThreads(
        self: *Encoder,
        ticket: op_contract.DispatchTicket,
        grid_threads: [3]u32,
        tg_threads: [3]u32,
    ) Error!void {
        op_contract.checkBind(ticket, self.bound_kernel_id) catch return Error.UnvalidatedDispatch;
        try self.verifyLive(true);
        try self.checkCustomKernelDispatchAllowed();
        if (grid_threads[0] == 0 or grid_threads[1] == 0 or grid_threads[2] == 0) return Error.InvalidShape;
        const req_tg_total: u64 = @as(u64, tg_threads[0]) *| @as(u64, tg_threads[1]) *| @as(u64, tg_threads[2]);
        if (req_tg_total == 0 or req_tg_total > self.current_max_tg) return Error.ThreadgroupSizeExceeded;
        const cx = @min(tg_threads[0], grid_threads[0]);
        const cy = @min(tg_threads[1], grid_threads[1]);
        const cz = @min(tg_threads[2], grid_threads[2]);
        const tg_total: u64 = @as(u64, cx) *| @as(u64, cy) *| @as(u64, cz);
        if (tg_total == 0 or tg_total > self.current_max_tg) return Error.ThreadgroupSizeExceeded;
        const clamped_tg = [3]u32{ cx, cy, cz };
        if (self.raw) |raw| {
            recordLiveDispatchKernelId(self.bound_kernel_id);
            self.rawEncVt().encLaunchThreads(raw, grid_threads, clamped_tg);
            self.dispatch_tgmem_mask = 0;
        }
        try self.flushRecordedCmd(ticket, grid_threads, clamped_tg, false);
        self.bound_inline_mask = 0;
        self.dispatch_count += 1;
    }

    fn transitionEndEncoding(st: *CmdState, eh: Handle) bool {
        if (st.phase != .encoding or !st.active_enc.eql(eh)) return false;
        st.phase = .recording;
        st.active_enc = Handle.invalid;
        return true;
    }

    pub fn end(self: *Encoder) void {
        self.current_max_tg = 0;
        self.bound_kernel_id = 0;
        self.bound_written_slots = null;
        self.bound_inline_mask = 0;
        self.cmd_holds = null;
        const raw = self.raw orelse {
            self.handle = Handle.invalid;
            self.enc_handle = Handle.invalid;
            return;
        };
        const h = self.handle;
        const eh = self.enc_handle;
        self.raw = null;
        self.handle = Handle.invalid;
        self.enc_handle = Handle.invalid;
        const ok = g_cmd_states.withLocked(h, eh, transitionEndEncoding) orelse {
            if (std.debug.runtime_safety and !builtin.is_test) @panic("Encoder.end on a stale or ended encoder");
            return;
        };
        if (!ok) {
            if (std.debug.runtime_safety and !builtin.is_test) @panic("Encoder.end on a stale or ended encoder");
            return;
        }
        _ = g_enc_states.retire(eh);
        self.rawEncVt().encEnd(raw);
    }
};
