//! Backend-Agnostic CommandBuffer & Compute Encoder wrapper over `backend.VTable`.
//!
//! `CommandBuffer` is the single lifecycle owner for every backend (Metal, CUDA, HIP,
//! RDNA4, plugins): every illegal state move returns a typed error before any backend
//! vtable call. Per-buffer state (`CmdState`) and per-encoder identity (`EncState`) both
//! live in `lifecycle.SlotTable` (`src/lifecycle/handle.zig`) whose slots are never freed
//! and whose generations are checked and bumped atomically, so stale copies of
//! `CommandBuffer` or `Encoder` are deterministically refused.
//!
//! Threading contract: `CommandBuffer` and `Encoder` are single-thread objects (as in
//! Metal/CUDA command recording). Lifecycle state transitions (`begin`, `beginCompute`,
//! `end`, `commitAsync`, `wait`, `release`) go through `SlotTable` locked operations
//! (`withLocked`/`retireTake`/`retireIf`). Hot bind/dispatch checks use lock-free
//! `g_enc_states.resolve()` under the strict invariant: **only the caller thread retires
//! `g_enc_states`** (never background completion handlers, `event_notify`, or timers).
//!
//! Supports optional zero-boilerplate `ReplayGraph` capture (`attachRecorder`) so any
//! sequence of `ops.*` and `custom_kernel.dispatch` calls both executes AND records into
//! a replayable graph. Recorder-only encoders (`raw == null`, `recorder != null`) carry
//! no `CmdState`/`EncState` handle and keep direct recording behavior.

const std = @import("std");
const builtin = @import("builtin");
const op_contract = @import("op_contract");
const types = @import("types.zig");
const device = @import("device.zig");
const hal = @import("backend/backend.zig");
const replay_mod = @import("replay.zig");
const handle_mod = @import("lifecycle/handle.zig");
const Error = types.Error;
const Tensor = types.Tensor;
const Pipeline = device.Pipeline;
const Event = device.Event;
const ReplayGraph = replay_mod.ReplayGraph;
const Handle = handle_mod.Handle;
const SlotTable = handle_mod.SlotTable;

pub const GpuTiming = hal.Timing;

pub const Phase = enum(u8) {
    recording,
    encoding,
    committed,
};

const CmdState = struct {
    phase: Phase = .recording,
    active_enc: Handle = Handle.invalid,
    pipeline_set: bool = false,
};

const EncState = struct {
    cb: Handle,
    raw: *anyopaque,
    pipeline_set: std.atomic.Value(bool) = .init(false),
};

var g_cmd_states: SlotTable(CmdState) = .{};
var g_enc_states: SlotTable(EncState) = .{};

pub const VerifyLiveStats = struct {
    fast_hits: u64 = 0,
    locked_hits: u64 = 0,
};

const TestVerifyStats = struct {
    fast_hits: std.atomic.Value(u64) = .init(0),
    locked_hits: std.atomic.Value(u64) = .init(0),
};

// Compiled ONLY in test binaries (`builtin.is_test`); zero bytes/symbols in library/CLI builds.
var g_test_verify_stats: if (builtin.is_test) TestVerifyStats else void = if (builtin.is_test) .{} else {};

pub fn resetVerifyLiveStatsForTest() void {
    comptime {
        if (!builtin.is_test) @compileError("resetVerifyLiveStatsForTest is test-only");
    }
    g_test_verify_stats.fast_hits.store(0, .release);
    g_test_verify_stats.locked_hits.store(0, .release);
}

pub fn verifyLiveStatsForTest() VerifyLiveStats {
    comptime {
        if (!builtin.is_test) @compileError("verifyLiveStatsForTest is test-only");
    }
    return .{
        .fast_hits = g_test_verify_stats.fast_hits.load(.acquire),
        .locked_hits = g_test_verify_stats.locked_hits.load(.acquire),
    };
}

pub const CommandBuffer = struct {
    vt: *const hal.VTable,
    raw: ?*anyopaque,
    handle: Handle = Handle.invalid,

    pub fn begin(stream: device.Stream, unretained: bool) Error!CommandBuffer {
        const raw = try stream.vt.cmdBegin(stream.raw, unretained);
        errdefer stream.vt.cmdRelease(raw);
        const handle = g_cmd_states.acquire(std.heap.page_allocator, .{
            .phase = .recording,
        }) catch return Error.OutOfMemory;
        return .{ .vt = stream.vt, .raw = raw, .handle = handle };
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

    pub fn waitSharedEvent(self: CommandBuffer, ev: Event, value: u64) Error!void {
        const raw = self.raw orelse return Error.CommandBufferBeginFailed;
        if (ev.vt != self.vt) return Error.UnsupportedOperation;
        const p = g_cmd_states.withLocked(self.handle, {}, readPhase) orelse return Error.UnsupportedOperation;
        return switch (p) {
            .recording => self.vt.cmdWaitEvent(raw, ev.raw, value),
            .encoding => Error.EncoderBeginFailed,
            .committed => Error.CommandBufferCommitFailed,
        };
    }

    pub fn signalSharedEvent(self: CommandBuffer, ev: Event, value: u64) Error!void {
        const raw = self.raw orelse return Error.CommandBufferBeginFailed;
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

    fn transitionToCommitted(st: *CmdState, _: void) bool {
        if (st.phase != .recording) return false;
        st.phase = .committed;
        return true;
    }

    fn claimEncoding(st: *CmdState, _: void) bool {
        if (st.phase != .recording) return false;
        st.phase = .encoding;
        st.active_enc = Handle.invalid;
        st.pipeline_set = false;
        return true;
    }

    fn finishBeginEncoding(st: *CmdState, eh: Handle) void {
        st.active_enc = eh;
    }

    fn rollbackBeginEncoding(st: *CmdState, _: void) void {
        st.phase = .recording;
        st.active_enc = Handle.invalid;
        st.pipeline_set = false;
    }

    fn beginComputeImpl(self: CommandBuffer, concurrent: bool) Error!Encoder {
        const raw = self.raw orelse return Error.CommandBufferBeginFailed;
        const claimed = g_cmd_states.withLocked(self.handle, {}, claimEncoding) orelse return Error.UnsupportedOperation;
        if (!claimed) return Error.EncoderBeginFailed;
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
        }) catch {
            self.vt.encEnd(enc);
            _ = g_cmd_states.withLocked(self.handle, {}, rollbackBeginEncoding);
            return Error.OutOfMemory;
        };
        if (g_cmd_states.withLocked(self.handle, eh, finishBeginEncoding) == null) {
            _ = g_enc_states.retire(eh);
            self.vt.encEnd(enc);
            return Error.UnsupportedOperation;
        }
        return .{
            .vt = self.vt,
            .raw = enc,
            .handle = self.handle,
            .enc_handle = eh,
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

    /// Installs a GPU completion callback on a `.recording` command buffer if supported by the
    /// backend vtable. Returns `true` if installed, or `false` when the backend has no handler hook
    /// (caller falls back to learning the outcome from `wait`).
    pub fn addCompletedHandler(self: CommandBuffer, cb_fn: hal.CmdCompletedFn, ctx: ?*anyopaque) Error!bool {
        const raw = self.raw orelse return Error.CommandBufferBeginFailed;
        const p = g_cmd_states.withLocked(self.handle, {}, readPhase) orelse return Error.UnsupportedOperation;
        switch (p) {
            .recording => {
                const hook = self.vt.cmdAddCompletedHandler orelse return false;
                try hook(raw, cb_fn, ctx);
                return true;
            },
            .encoding => return Error.EncoderBeginFailed,
            .committed => return Error.CommandBufferCommitFailed,
        }
    }

    pub fn commitAsync(self: CommandBuffer) Error!void {
        const raw = self.raw orelse return Error.CommandBufferCommitFailed;
        // Transition `.recording -> .committed` and keep `.committed` on backend error so a later
        // `release()` drains on backends that mark submitted before launch failure (e.g. CUDA).
        const ok = g_cmd_states.withLocked(self.handle, {}, transitionToCommitted) orelse return Error.UnsupportedOperation;
        if (!ok) return Error.CommandBufferCommitFailed;
        return self.vt.cmdCommitAsync(raw);
    }

    pub fn wait(self: *CommandBuffer) Error!GpuTiming {
        const raw = self.raw orelse return Error.CommandBufferExecutionFailed;
        const h = self.handle;
        switch (g_cmd_states.retireIf(h, isCommitted)) {
            .stale => return Error.UnsupportedOperation,
            .rejected => return Error.CommandBufferExecutionFailed,
            .retired => {
                self.raw = null;
                self.handle = Handle.invalid;
                return self.vt.cmdWait(raw);
            },
        }
    }

    pub fn commitAndWait(self: *CommandBuffer) Error!GpuTiming {
        const raw = self.raw orelse return Error.CommandBufferCommitFailed;
        const h = self.handle;
        switch (g_cmd_states.retireIf(h, isRecording)) {
            .stale => return Error.UnsupportedOperation,
            .rejected => return Error.CommandBufferCommitFailed,
            .retired => {
                self.raw = null;
                self.handle = Handle.invalid;
                return self.vt.cmdCommitAndWait(raw);
            },
        }
    }

    pub fn release(self: *CommandBuffer) void {
        const raw = self.raw orelse {
            self.handle = Handle.invalid;
            return;
        };
        const h = self.handle;
        self.raw = null;
        self.handle = Handle.invalid;
        const st = g_cmd_states.retireTake(h) orelse return;
        if (st.phase == .encoding and st.active_enc.isValid()) {
            if (g_enc_states.retireTake(st.active_enc)) |es| {
                self.vt.encEnd(es.raw);
            }
        }
        self.vt.cmdRelease(raw);
    }
};

const StagedSlot = struct {
    active: bool = false,
    kind: replay_mod.BindingKind = .buffer,
    is_write: bool = true,
    mtl_buf: ?*anyopaque = null,
    offset_or_len: usize = 0,
    patch_id: u16 = 0,
    bytes_pool_off: u32 = 0,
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
    current_max_tg: u32 = types.DEFAULT_MAX_THREADGROUP_THREADS,
    dispatch_count: u32 = 0,
    // Per-encoder caches (always fresh on `beginCompute*`; never carried across encoders).
    last_pso_raw: ?*anyopaque = null,
    bound_kernel_id: u64 = 0,
    bound_tgmem_mask: u32 = 0,
    dispatch_tgmem_mask: u32 = 0,

    // Optional automatic ReplayGraph recorder (zero overhead when null).
    recorder: ?*ReplayGraph = null,
    staged_pso: ?Pipeline = null,
    staged_barrier: bool = false,
    staged_tgmem_len: usize = 0,
    staged_tgmem_idx: u32 = 0,
    staged_slots: [types.MAX_METAL_BUFFERS]StagedSlot = @splat(.{}),

    const LiveCheck = enum {
        active_with_pipe,
        active_no_pipe,
        wrong_state,
    };

    fn checkActiveLocked(st: *CmdState, eh: Handle) LiveCheck {
        if (st.phase != .encoding or !st.active_enc.eql(eh)) return .wrong_state;
        return if (st.pipeline_set) .active_with_pipe else .active_no_pipe;
    }

    fn markPipelineLocked(st: *CmdState, eh: Handle) bool {
        if (st.phase != .encoding or !st.active_enc.eql(eh)) return false;
        st.pipeline_set = true;
        return true;
    }

    fn verifyLive(self: *const Encoder, require_pipeline: bool) Error!void {
        // Recorder-only encoders (`raw == null`, `recorder != null`) carry no CmdState.
        if (self.raw == null) {
            if (self.recorder != null) return;
            return Error.EncoderBeginFailed;
        }
        if (device.isEagerV2Enabled()) {
            // Lock-free fast path (QS_EAGER_V2=1): `EncState` is acquired only in `beginComputeImpl`
            // and retired ONLY on the caller thread (`Encoder.end` / `CommandBuffer.release`), with
            // release/acquire publication on `SlotTable.meta`. Zero spinlock acquisitions on live binds.
            if (comptime builtin.is_test) {
                _ = g_test_verify_stats.fast_hits.fetchAdd(1, .monotonic);
            }
            if (g_enc_states.resolve(self.enc_handle)) |es| {
                if (require_pipeline and !es.pipeline_set.load(.acquire)) return Error.FunctionNotFound;
                return;
            }
            const res = g_cmd_states.withLocked(self.handle, self.enc_handle, checkActiveLocked) orelse return Error.UnsupportedOperation;
            return switch (res) {
                .wrong_state, .active_no_pipe, .active_with_pipe => Error.EncoderBeginFailed,
            };
        }
        // Baseline path (QS_EAGER_V2=0): locked SlotTable validation identical to `origin/main`
        // (zero `g_enc_states.resolve`, zero atomics).
        if (comptime builtin.is_test) {
            _ = g_test_verify_stats.locked_hits.fetchAdd(1, .monotonic);
        }
        const res = g_cmd_states.withLocked(self.handle, self.enc_handle, checkActiveLocked) orelse return Error.UnsupportedOperation;
        switch (res) {
            .wrong_state => return Error.EncoderBeginFailed,
            .active_no_pipe => if (require_pipeline) return Error.FunctionNotFound,
            .active_with_pipe => {},
        }
    }

    fn resetStaleTgmem(self: *Encoder, raw: *anyopaque) void {
        var stale = self.bound_tgmem_mask & ~self.dispatch_tgmem_mask;
        while (stale != 0) {
            const idx: u32 = @ctz(stale);
            self.vt.encSetSharedMem(raw, 0, idx);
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
    }

    pub fn invalidateCachedState(self: *Encoder) void {
        self.last_pso_raw = null;
        self.bound_kernel_id = 0;
        self.bound_tgmem_mask = 0;
        self.dispatch_tgmem_mask = 0;
    }

    pub fn attachRecorder(self: *Encoder, graph: ?*ReplayGraph) void {
        if (graph) |g| g.baked_valid = false;
        self.recorder = graph;
        self.staged_barrier = false;
        self.staged_tgmem_len = 0;
        self.staged_slots = @splat(.{});
    }

    /// Binds `pso` after verifying its comptime-hashed `kernel_id` against `ticket`.
    /// Fails closed with `Error.UnvalidatedDispatch` before touching the backend vtable.
    pub fn bindPipeline(self: *Encoder, ticket: op_contract.DispatchTicket, pso: Pipeline) Error!void {
        op_contract.checkBind(ticket, pso.kernel_id) catch return Error.UnvalidatedDispatch;
        self.setPipeline(pso);
    }

    pub fn setPipeline(self: *Encoder, pso: Pipeline) void {
        if (self.raw) |raw| {
            const switched = self.last_pso_raw != pso.raw;
            if (device.isEagerV2Enabled()) {
                const es = g_enc_states.resolve(self.enc_handle) orelse return;
                if (switched) {
                    // Always-on crash fix: clear stale dynamic tgmem slots on PSO switch.
                    self.resetStaleTgmem(raw);
                    self.vt.encSetKernel(raw, pso.raw);
                    self.last_pso_raw = pso.raw;
                }
                es.pipeline_set.store(true, .release);
            } else {
                const ok = g_cmd_states.withLocked(self.handle, self.enc_handle, markPipelineLocked) orelse return;
                if (!ok) return;
                if (switched) {
                    // Always-on crash fix: clear stale dynamic tgmem slots on PSO switch.
                    self.resetStaleTgmem(raw);
                }
                self.vt.encSetKernel(raw, pso.raw);
                self.last_pso_raw = pso.raw;
            }
        } else if (self.recorder == null) {
            return;
        }
        self.current_max_tg = pso.max_tg_threads;
        self.bound_kernel_id = pso.kernel_id;
        if (self.recorder != null) {
            self.staged_pso = pso;
        }
    }

    pub fn setBuffer(self: *Encoder, buf_handle: *anyopaque, offset: usize, index: u32) Error!void {
        try self.verifyLive(false);
        if (index >= types.MAX_METAL_BUFFERS) return Error.BufferSlotOverflow;
        if (self.raw) |raw| self.vt.encSetBuffer(raw, buf_handle, offset, index);
        if (self.recorder != null) {
            self.staged_slots[index] = .{
                .active = true,
                .kind = .buffer,
                .mtl_buf = buf_handle,
                .offset_or_len = offset,
            };
        }
    }

    pub fn setBytes(self: *Encoder, ptr: *const anyopaque, len: usize, index: u32) Error!void {
        try self.verifyLive(false);
        if (index >= types.MAX_METAL_BUFFERS) return Error.BufferSlotOverflow;
        if (len == 0 or len > types.MAX_INLINE_BYTES) return Error.InvalidShape;
        if (self.raw) |raw| self.vt.encSetBytes(raw, ptr, len, index);
        if (self.recorder) |graph| {
            const bytes: [*]const u8 = @ptrCast(ptr);
            const pool_off: u32 = @intCast(graph.bytes_pool.items.len);
            graph.bytes_pool.appendSlice(graph.allocator, bytes[0..len]) catch return Error.OutOfMemory;
            self.staged_slots[index] = .{
                .active = true,
                .kind = .inline_bytes,
                .offset_or_len = len,
                .bytes_pool_off = pool_off,
            };
        }
    }

    pub fn setValue(self: *Encoder, comptime T: type, val: *const T, index: u32) Error!void {
        return self.setBytes(@ptrCast(val), @sizeOf(T), index);
    }

    pub fn setTensor(self: *Encoder, tensor: Tensor, index: u32) Error!void {
        return self.setTensorAccess(tensor, index, true);
    }

    pub fn setTensorReadOnly(self: *Encoder, tensor: Tensor, index: u32) Error!void {
        return self.setTensorAccess(tensor, index, false);
    }

    fn setTensorAccess(self: *Encoder, tensor: Tensor, index: u32, is_write: bool) Error!void {
        try self.verifyLive(false);
        if (index >= types.MAX_METAL_BUFFERS) return Error.BufferSlotOverflow;
        if (tensor.mtl_buf) |b| {
            if (self.raw) |raw| self.vt.encSetBuffer(raw, b, tensor.byte_offset, index);
            if (self.recorder != null) {
                if (tensor.patch_id) |pid| {
                    self.staged_slots[index] = .{
                        .active = true,
                        .kind = .patch_tensor,
                        .is_write = is_write,
                        .patch_id = pid,
                        .offset_or_len = tensor.patch_rel_offset,
                    };
                } else {
                    self.staged_slots[index] = .{
                        .active = true,
                        .kind = .buffer,
                        .is_write = is_write,
                        .mtl_buf = b,
                        .offset_or_len = tensor.byte_offset,
                    };
                }
            }
        } else if (tensor.inline_ptr) |p| {
            const nb = tensor.nbytes();
            if (nb == 0 or nb > types.MAX_INLINE_BYTES) return Error.InvalidShape;
            if (self.raw) |raw| self.vt.encSetBytes(raw, p, nb, index);
            if (self.recorder) |graph| {
                if (tensor.patch_id) |pid| {
                    self.staged_slots[index] = .{
                        .active = true,
                        .kind = .patch_tensor,
                        .is_write = is_write,
                        .patch_id = pid,
                        .offset_or_len = tensor.patch_rel_offset,
                    };
                } else {
                    const bytes: [*]const u8 = @ptrCast(p);
                    const pool_off: u32 = @intCast(graph.bytes_pool.items.len);
                    graph.bytes_pool.appendSlice(graph.allocator, bytes[0..nb]) catch return Error.OutOfMemory;
                    self.staged_slots[index] = .{
                        .active = true,
                        .kind = .inline_bytes,
                        .is_write = false,
                        .offset_or_len = nb,
                        .bytes_pool_off = pool_off,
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
            self.vt.encSetSharedMem(raw, len, index);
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
            self.vt.encBarrier(raw);
        }
        if (self.recorder != null) {
            self.staged_barrier = true;
        }
    }

    fn flushRecordedCmd(self: *Encoder, grid: [3]u32, tg: [3]u32, use_threadgroups: bool) Error!void {
        const graph = self.recorder orelse return;
        const pso = self.staged_pso orelse return Error.EncoderBeginFailed;
        const binding_start: u32 = @intCast(graph.bindings.items.len);
        graph.baked_valid = false;
        var binding_count: u8 = 0;
        for (self.staged_slots, 0..) |s, idx| {
            if (!s.active) continue;
            graph.bindings.append(graph.allocator, .{
                .slot = @intCast(idx),
                .kind = s.kind,
                .is_write = s.is_write,
                .mtl_buf = s.mtl_buf,
                .offset_or_len = s.offset_or_len,
                .bytes_pool_off = s.bytes_pool_off,
                .patch_id = s.patch_id,
            }) catch return Error.OutOfMemory;
            binding_count += 1;
        }
        graph.cmds.append(graph.allocator, .{
            .pso = pso,
            .binding_start = binding_start,
            .binding_count = binding_count,
            .barrier_before = self.staged_barrier,
            .use_threadgroups = use_threadgroups,
            .grid = grid,
            .tg = tg,
            .tgmem_len = self.staged_tgmem_len,
            .tgmem_idx = self.staged_tgmem_idx,
        }) catch return Error.OutOfMemory;

        self.staged_barrier = false;
        self.staged_tgmem_len = 0;
        self.staged_slots = @splat(.{});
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
        return self.dispatchThreadgroups(grid_tg, tg_threads);
    }

    pub fn dispatchThreadgroups(
        self: *Encoder,
        grid_tg: [3]u32,
        tg_threads: [3]u32,
    ) Error!void {
        try self.verifyLive(true);
        if (grid_tg[0] == 0 or grid_tg[1] == 0 or grid_tg[2] == 0) return Error.InvalidShape;
        const tg_total: u64 = @as(u64, tg_threads[0]) *| @as(u64, tg_threads[1]) *| @as(u64, tg_threads[2]);
        if (tg_total == 0 or tg_total > self.current_max_tg) return Error.ThreadgroupSizeExceeded;
        if (self.raw) |raw| {
            self.vt.encLaunchBlocks(raw, grid_tg, tg_threads);
            self.dispatch_tgmem_mask = 0;
        }
        try self.flushRecordedCmd(grid_tg, tg_threads, true);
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
        return self.dispatchThreads(grid_threads, tg_threads);
    }

    pub fn dispatchThreads(
        self: *Encoder,
        grid_threads: [3]u32,
        tg_threads: [3]u32,
    ) Error!void {
        try self.verifyLive(true);
        if (grid_threads[0] == 0 or grid_threads[1] == 0 or grid_threads[2] == 0) return Error.InvalidShape;
        const cx = @min(tg_threads[0], grid_threads[0]);
        const cy = @min(tg_threads[1], grid_threads[1]);
        const cz = @min(tg_threads[2], grid_threads[2]);
        const tg_total: u64 = @as(u64, cx) *| @as(u64, cy) *| @as(u64, cz);
        if (tg_total == 0 or tg_total > self.current_max_tg) return Error.ThreadgroupSizeExceeded;
        const clamped_tg = [3]u32{ cx, cy, cz };
        if (self.raw) |raw| {
            self.vt.encLaunchThreads(raw, grid_threads, clamped_tg);
            self.dispatch_tgmem_mask = 0;
        }
        try self.flushRecordedCmd(grid_threads, clamped_tg, false);
        self.dispatch_count += 1;
    }

    fn transitionEndEncoding(st: *CmdState, eh: Handle) bool {
        if (st.phase != .encoding or !st.active_enc.eql(eh)) return false;
        st.phase = .recording;
        st.active_enc = Handle.invalid;
        st.pipeline_set = false;
        return true;
    }

    pub fn end(self: *Encoder) void {
        self.bound_kernel_id = 0;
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
        self.vt.encEnd(raw);
    }
};
