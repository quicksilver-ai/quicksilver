//! Backend-Agnostic CommandBuffer & Compute Encoder wrapper over `backend.VTable`.
//! Supports optional zero-boilerplate `ReplayGraph` capture (`attachRecorder`) so any sequence
//! of `ops.*` and `custom_kernel.dispatch` calls both executes AND records into a replayable graph!

const std = @import("std");
const types = @import("types.zig");
const device = @import("device.zig");
const hal = @import("backend/backend.zig");
const replay_mod = @import("replay.zig");
const Error = types.Error;
const Tensor = types.Tensor;
const Pipeline = device.Pipeline;
const Event = device.Event;
const ReplayGraph = replay_mod.ReplayGraph;

pub const GpuTiming = hal.Timing;

/// Lifecycle state of one command buffer. This module is the single owner of the command
/// buffer and compute encoder rules for every backend (owners audit area 4, #392, slice B):
/// every `CommandBuffer` / `Encoder` call checks this state before any backend call.
pub const Lifecycle = enum(u8) { recording, encoding, committed, done };

/// One command buffer's lifecycle state. Slots come from a free list whose storage is never
/// returned to the allocator, so a stale `(ptr, gen)` copy always points at a live `CmdState`.
/// `gen` is atomic and is bumped when the slot transitions to `done`, before it is reused.
pub const CmdState = struct {
    gen: std.atomic.Value(u32) = .init(0),
    state: Lifecycle = .done,
    pipeline_set: bool = false,
    enc_raw: ?*anyopaque = null,
    next_free: ?*CmdState = null,
};

const CmdChunk = struct {
    items: [64]CmdState = @splat(.{}),
};

var slots_mu: std.c.pthread_mutex_t = std.c.PTHREAD_MUTEX_INITIALIZER;
var free_slots: ?*CmdState = null;

fn acquireSlot() Error!*CmdState {
    _ = std.c.pthread_mutex_lock(&slots_mu);
    defer _ = std.c.pthread_mutex_unlock(&slots_mu);
    if (free_slots) |s| {
        free_slots = s.next_free;
        s.next_free = null;
        s.state = .recording;
        s.pipeline_set = false;
        s.enc_raw = null;
        return s;
    }
    const chunk = std.heap.page_allocator.create(CmdChunk) catch return Error.OutOfMemory;
    chunk.* = .{};
    var i: usize = chunk.items.len;
    while (i > 1) {
        i -= 1;
        chunk.items[i].next_free = free_slots;
        free_slots = &chunk.items[i];
    }
    chunk.items[0].state = .recording;
    chunk.items[0].pipeline_set = false;
    chunk.items[0].enc_raw = null;
    chunk.items[0].next_free = null;
    return &chunk.items[0];
}

fn bumpGen(slot: *CmdState) void {
    // Generation 0 is reserved for "no handle"; skip it on wrap-around.
    if (slot.gen.fetchAdd(1, .acq_rel) +% 1 == 0) _ = slot.gen.fetchAdd(1, .acq_rel);
}

fn markDone(slot: *CmdState) void {
    slot.state = .done;
    slot.pipeline_set = false;
    slot.enc_raw = null;
    bumpGen(slot);
}

fn pushFree(slot: *CmdState) void {
    _ = std.c.pthread_mutex_lock(&slots_mu);
    slot.next_free = free_slots;
    free_slots = slot;
    _ = std.c.pthread_mutex_unlock(&slots_mu);
}

fn finishSlot(slot: *CmdState) void {
    markDone(slot);
    pushFree(slot);
}

const HandleCheck = union(enum) {
    /// `raw == null`: the value is not a handle (for example a moved-from copy).
    not_handle,
    /// The generation no longer matches: the copy predates a `done` transition and its slot
    /// may already belong to another command buffer.
    stale,
    live: *CmdState,
};

fn checkHandle(raw: ?*anyopaque, state: ?*CmdState, gen: u32) HandleCheck {
    if (raw == null) return .not_handle;
    const slot = state orelse return .stale;
    if (slot.gen.load(.acquire) != gen) return .stale;
    return .{ .live = slot };
}

pub const CommandBuffer = struct {
    vt: *const hal.VTable,
    raw: ?*anyopaque,
    state: ?*CmdState = null,
    gen: u32 = 0,

    pub fn begin(stream: device.Stream, unretained: bool) Error!CommandBuffer {
        const slot = try acquireSlot();
        const raw = stream.vt.cmdBegin(stream.raw, unretained) catch |e| {
            finishSlot(slot);
            return e;
        };
        return .{ .vt = stream.vt, .raw = raw, .state = slot, .gen = slot.gen.load(.monotonic) };
    }

    /// Test-only: build a live handle over a fake backend pointer without calling the backend.
    pub fn makeForTest(vt: *const hal.VTable, raw: ?*anyopaque) CommandBuffer {
        if (!@import("builtin").is_test) @compileError("makeForTest is only available in tests");
        const slot = acquireSlot() catch @panic("command buffer test slot allocation failed");
        return .{ .vt = vt, .raw = raw, .state = slot, .gen = slot.gen.load(.monotonic) };
    }

    /// Move this handle to the returned value and clear `(raw, state, gen)` on the source, so a
    /// caller's `errdefer cb.release()` on the moved-from copy is a no-op.
    pub fn move(self: *CommandBuffer) CommandBuffer {
        const out = self.*;
        self.raw = null;
        self.state = null;
        self.gen = 0;
        return out;
    }

    /// Owner state for callers that hold only the handle (`llm.Step`, tests).
    /// `null` when the copy is not a handle (moved-from) or is stale.
    pub fn lifecycle(self: CommandBuffer) ?Lifecycle {
        return switch (checkHandle(self.raw, self.state, self.gen)) {
            .live => |slot| slot.state,
            else => null,
        };
    }

    pub fn waitSharedEvent(self: CommandBuffer, ev: Event, value: u64) Error!void {
        const slot = switch (checkHandle(self.raw, self.state, self.gen)) {
            .not_handle => return Error.CommandBufferBeginFailed,
            .stale => return Error.UnsupportedOperation,
            .live => |s| s,
        };
        if (ev.vt != self.vt) return Error.UnsupportedOperation;
        switch (slot.state) {
            .recording => return self.vt.cmdWaitEvent(self.raw.?, ev.raw, value),
            .encoding => return Error.EncoderBeginFailed,
            .committed => return Error.CommandBufferCommitFailed,
            .done => return Error.CommandBufferExecutionFailed,
        }
    }

    pub fn signalSharedEvent(self: CommandBuffer, ev: Event, value: u64) Error!void {
        const slot = switch (checkHandle(self.raw, self.state, self.gen)) {
            .not_handle => return Error.CommandBufferBeginFailed,
            .stale => return Error.UnsupportedOperation,
            .live => |s| s,
        };
        if (ev.vt != self.vt) return Error.UnsupportedOperation;
        switch (slot.state) {
            .recording => return self.vt.cmdSignalEvent(self.raw.?, ev.raw, value),
            .encoding => return Error.EncoderBeginFailed,
            .committed => return Error.CommandBufferCommitFailed,
            .done => return Error.CommandBufferExecutionFailed,
        }
    }

    pub fn beginCompute(self: CommandBuffer) Error!Encoder {
        const slot = switch (checkHandle(self.raw, self.state, self.gen)) {
            .not_handle => return Error.CommandBufferBeginFailed,
            .stale => return Error.UnsupportedOperation,
            .live => |s| s,
        };
        switch (slot.state) {
            .recording => {},
            .encoding, .committed, .done => return Error.EncoderBeginFailed,
        }
        const enc = try self.vt.cmdBeginCompute(self.raw.?);
        slot.state = .encoding;
        slot.pipeline_set = false;
        slot.enc_raw = enc;
        return .{ .vt = self.vt, .raw = enc, .state = slot, .gen = self.gen };
    }

    /// Begin a concurrent compute encoder (`MTLDispatchTypeConcurrent` on Metal), where independent
    /// dispatches overlap across GPU cores and RAW/WAW/WAR ordering is enforced via explicit
    /// `memoryBarrierBuffers()` barriers. Falls back to `beginCompute()` if unsupported.
    pub fn beginComputeConcurrent(self: CommandBuffer) Error!Encoder {
        const slot = switch (checkHandle(self.raw, self.state, self.gen)) {
            .not_handle => return Error.CommandBufferBeginFailed,
            .stale => return Error.UnsupportedOperation,
            .live => |s| s,
        };
        switch (slot.state) {
            .recording => {},
            .encoding, .committed, .done => return Error.EncoderBeginFailed,
        }
        const enc = if (self.vt.cmdBeginComputeConcurrent) |f|
            try f(self.raw.?)
        else
            try self.vt.cmdBeginCompute(self.raw.?);
        slot.state = .encoding;
        slot.pipeline_set = false;
        slot.enc_raw = enc;
        return .{ .vt = self.vt, .raw = enc, .state = slot, .gen = self.gen };
    }

    pub fn commitAsync(self: CommandBuffer) Error!void {
        const slot = switch (checkHandle(self.raw, self.state, self.gen)) {
            .not_handle => return Error.CommandBufferCommitFailed,
            .stale => return Error.UnsupportedOperation,
            .live => |s| s,
        };
        switch (slot.state) {
            .recording => {},
            .encoding, .committed, .done => return Error.CommandBufferCommitFailed,
        }
        // A backend failure leaves the state `committed`, so a later `release` drains on CUDA.
        slot.state = .committed;
        return self.vt.cmdCommitAsync(self.raw.?);
    }

    pub fn wait(self: *CommandBuffer) Error!GpuTiming {
        const slot = switch (checkHandle(self.raw, self.state, self.gen)) {
            .not_handle => return Error.CommandBufferExecutionFailed,
            .stale => return Error.UnsupportedOperation,
            .live => |s| s,
        };
        if (slot.state != .committed) return Error.CommandBufferExecutionFailed;
        const raw = self.raw.?;
        self.raw = null;
        markDone(slot);
        defer pushFree(slot);
        return self.vt.cmdWait(raw);
    }

    pub fn commitAndWait(self: *CommandBuffer) Error!GpuTiming {
        const slot = switch (checkHandle(self.raw, self.state, self.gen)) {
            .not_handle => return Error.CommandBufferCommitFailed,
            .stale => return Error.UnsupportedOperation,
            .live => |s| s,
        };
        switch (slot.state) {
            .recording => {},
            .encoding, .committed, .done => return Error.CommandBufferCommitFailed,
        }
        const raw = self.raw.?;
        self.raw = null;
        markDone(slot);
        defer pushFree(slot);
        return self.vt.cmdCommitAndWait(raw);
    }

    /// Drops the handle without waiting. In `encoding`, ends the open encoder first. `raw == null`
    /// (a moved-from copy) and a stale generation are no-ops and never touch another buffer.
    pub fn release(self: *CommandBuffer) void {
        const raw = self.raw orelse return;
        const slot = switch (checkHandle(self.raw, self.state, self.gen)) {
            .not_handle => unreachable,
            .stale => return,
            .live => |s| s,
        };
        if (slot.state == .done) return;
        const enc_raw = slot.enc_raw;
        markDone(slot);
        self.raw = null;
        if (enc_raw) |e| self.vt.encEnd(e);
        self.vt.cmdRelease(raw);
        pushFree(slot);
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

pub const Encoder = struct {
    vt: *const hal.VTable,
    raw: ?*anyopaque,
    /// Backing command buffer slot. `null` for recorder-only encoders (`ReplayGraph` capture),
    /// which have no `CmdState` and keep the recorder behavior below.
    state: ?*CmdState = null,
    gen: u32 = 0,
    current_max_tg: u32 = 1024,
    dispatch_count: u32 = 0,

    // Optional automatic ReplayGraph recorder (zero overhead when null).
    recorder: ?*ReplayGraph = null,
    staged_pso: ?Pipeline = null,
    staged_barrier: bool = false,
    staged_tgmem_len: usize = 0,
    staged_tgmem_idx: u32 = 0,
    staged_slots: [types.MAX_METAL_BUFFERS]StagedSlot = @splat(.{}),

    const EncCheck = union(enum) { recorder_only, live: *CmdState, stale, inactive };

    fn check(self: *const Encoder) EncCheck {
        if (self.state == null) return if (self.raw == null and self.recorder != null) .recorder_only else .inactive;
        const slot = self.state.?;
        if (slot.gen.load(.acquire) != self.gen) return .stale;
        return .{ .live = slot };
    }

    /// Own state of this encoder: `.encoding` while it is its command buffer's open encoder,
    /// `null` for a recorder-only encoder, an ended encoder, a moved-from copy or a stale copy.
    pub fn lifecycle(self: *const Encoder) ?Lifecycle {
        switch (self.check()) {
            .live => |slot| {
                if (self.raw != null and slot.enc_raw == self.raw) return .encoding;
                return null;
            },
            .recorder_only, .stale, .inactive => return null,
        }
    }

    fn isRecording(self: *const Encoder) bool {
        return switch (self.check()) {
            .recorder_only => true,
            .live => |slot| slot.state == .encoding and slot.enc_raw == self.raw and self.raw != null,
            .stale, .inactive => false,
        };
    }

    /// True only while this encoder is its command buffer's open encoder (or a recorder-only
    /// encoder). `replay.ReplayGraph` checks this before its direct `enc.raw` fast paths.
    pub fn isEncoding(self: *const Encoder) bool {
        return self.isRecording();
    }

    /// Error returned when this encoder cannot encode right now: a stale copy is refused with
    /// `UnsupportedOperation`; a non-encoding encoder (ended, committed or done) with
    /// `EncoderBeginFailed`; an encoding encoder with no pipeline bound with `FunctionNotFound`.
    fn refusal(self: *const Encoder) Error {
        return switch (self.check()) {
            .stale => Error.UnsupportedOperation,
            .live => |slot| if (slot.state == .encoding and slot.enc_raw == self.raw and self.raw != null and !slot.pipeline_set)
                Error.FunctionNotFound
            else
                Error.EncoderBeginFailed,
            .recorder_only, .inactive => Error.EncoderBeginFailed,
        };
    }

    pub fn attachRecorder(self: *Encoder, graph: ?*ReplayGraph) void {
        if (graph) |g| g.baked_valid = false;
        self.recorder = graph;
        self.staged_barrier = false;
        self.staged_tgmem_len = 0;
        self.staged_slots = @splat(.{});
    }

    pub fn setPipeline(self: *Encoder, pso: Pipeline) void {
        if (!self.isRecording()) {
            std.debug.assert(false);
            return;
        }
        if (self.raw) |raw| {
            self.vt.encSetKernel(raw, pso.raw);
            if (self.state) |slot| slot.pipeline_set = true;
        }
        if (self.raw != null or self.recorder != null) {
            self.current_max_tg = pso.max_tg_threads;
            if (self.recorder != null) {
                self.staged_pso = pso;
            }
        }
    }

    pub fn setBuffer(self: *Encoder, buf_handle: *anyopaque, offset: usize, index: u32) Error!void {
        if (!self.isRecording()) return self.refusal();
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
        if (!self.isRecording()) return self.refusal();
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
        if (!self.isRecording()) return self.refusal();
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

    pub fn setThreadgroupMemory(self: *Encoder, len: usize, index: u32) void {
        if (!self.isRecording()) {
            std.debug.assert(false);
            return;
        }
        if (self.raw) |raw| {
            self.vt.encSetSharedMem(raw, len, index);
        }
        if (self.recorder != null) {
            self.staged_tgmem_len = len;
            self.staged_tgmem_idx = index;
        }
    }

    pub fn memoryBarrierBuffers(self: *Encoder) void {
        if (!self.isRecording()) {
            std.debug.assert(false);
            return;
        }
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

    /// A live encoder must be encoding and have a pipeline bound: dispatching without one is
    /// refused with `FunctionNotFound` before any backend call (K05).
    fn dispatchReady(self: *Encoder) bool {
        if (!self.isRecording()) return false;
        if (self.state) |slot| {
            if (self.raw != null and !slot.pipeline_set) return false;
        }
        return true;
    }

    pub fn dispatchThreadgroups(
        self: *Encoder,
        grid_tg: [3]u32,
        tg_threads: [3]u32,
    ) Error!void {
        if (!self.dispatchReady()) return self.refusal();
        if (grid_tg[0] == 0 or grid_tg[1] == 0 or grid_tg[2] == 0) return Error.InvalidShape;
        const tg_total: u64 = @as(u64, tg_threads[0]) *| @as(u64, tg_threads[1]) *| @as(u64, tg_threads[2]);
        if (tg_total == 0 or tg_total > self.current_max_tg) return Error.ThreadgroupSizeExceeded;
        if (self.raw) |raw| self.vt.encLaunchBlocks(raw, grid_tg, tg_threads);
        try self.flushRecordedCmd(grid_tg, tg_threads, true);
        self.dispatch_count += 1;
    }

    pub fn dispatchThreads(
        self: *Encoder,
        grid_threads: [3]u32,
        tg_threads: [3]u32,
    ) Error!void {
        if (!self.dispatchReady()) return self.refusal();
        if (grid_threads[0] == 0 or grid_threads[1] == 0 or grid_threads[2] == 0) return Error.InvalidShape;
        const cx = @min(tg_threads[0], grid_threads[0]);
        const cy = @min(tg_threads[1], grid_threads[1]);
        const cz = @min(tg_threads[2], grid_threads[2]);
        const tg_total: u64 = @as(u64, cx) *| @as(u64, cy) *| @as(u64, cz);
        if (tg_total == 0 or tg_total > self.current_max_tg) return Error.ThreadgroupSizeExceeded;
        const clamped_tg = [3]u32{ cx, cy, cz };
        if (self.raw) |raw| self.vt.encLaunchThreads(raw, grid_threads, clamped_tg);
        try self.flushRecordedCmd(grid_threads, clamped_tg, false);
        self.dispatch_count += 1;
    }

    /// Ends this encoder. Refused (no-op plus a debug assert) unless it is the buffer's open
    /// encoder; a second `end()` or an `end()` after commit never reaches the backend.
    pub fn end(self: *Encoder) void {
        if (!self.isRecording()) {
            std.debug.assert(self.raw == null);
            return;
        }
        if (self.raw) |raw| {
            self.vt.encEnd(raw);
            self.raw = null;
            if (self.state) |slot| {
                slot.state = .recording;
                slot.enc_raw = null;
                slot.pipeline_set = false;
            }
        }
    }
};
