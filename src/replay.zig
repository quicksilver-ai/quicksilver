//! Quicksilver `ReplayGraph`: zero-allocation GPU dispatch replay with patchable dynamic I/O slots.
//!
//! Captures a sequence of kernel dispatches (kernel handle + buffer/inline-bytes bindings + grid/block
//! + shared memory + barriers) once per `(B, Q, seq_bucket)` and replays an entire multi-layer pass
//! directly onto an active `Encoder` with zero heap allocations.

const std = @import("std");
const qs_image_opts = @import("qs_image_opts");
const op_contract = @import("op_contract");
const types = @import("types.zig");
const hal = @import("backend/backend.zig");
const raw_enc = @import("raw_encoder_vtable");
const RawEncVt = raw_enc.Table(Error, hal.ReplayCmd, hal.ReplayBind, hal.ReplayPatchTensor);
const device = @import("device.zig");
const encoder = @import("encoder.zig");
const verify_readonly = @import("verify_readonly.zig");
const arena_mod = @import("arena.zig");
const Error = types.Error;
const Pipeline = device.Pipeline;
const Tensor = types.Tensor;
const Encoder = encoder.Encoder;
const Arena = arena_mod.Arena;

const VERIFY_READONLY_INPUTS: bool = qs_image_opts.verify_readonly_inputs;
const CUSTOM_KERNEL_ID: u64 = op_contract.kernelId(op_contract.CUSTOM_KERNEL_FAMILY_NAME);

pub const ArenaAlloc = struct {
    old_off: usize,
    size: usize,
    first_cmd: u32 = std.math.maxInt(u32),
    last_cmd: u32 = 0,
    new_off: usize = 0,
    used: bool = false,
};

pub const ScheduleResult = struct {
    cmd_waves: []u32,
    n_waves: u32,

    pub fn deinit(self: *ScheduleResult, allocator: std.mem.Allocator) void {
        allocator.free(self.cmd_waves);
        self.cmd_waves = &.{};
        self.n_waves = 0;
    }
};

/// Binary search sorted non-overlapping `allocs` for the allocation covering `off`.
pub fn findArenaAlloc(allocs: []const ArenaAlloc, off: usize) ?usize {
    var lo: usize = 0;
    var hi: usize = allocs.len;
    while (lo < hi) {
        const mid = lo + (hi - lo) / 2;
        const al = allocs[mid];
        if (off < al.old_off) {
            hi = mid;
        } else if (off >= al.old_off + al.size) {
            lo = mid + 1;
        } else {
            return mid;
        }
    }
    return null;
}

pub const BindingKind = enum(u8) {
    buffer = 0,
    inline_bytes = 1,
    patch_tensor = 2,
};

pub const SlotBinding = struct {
    slot: u8 = 0,
    kind: BindingKind = .buffer,
    is_write: bool = true,
    bind_buf: ?*anyopaque = null,
    offset_or_len: usize = 0,
    bytes_pool_off: u32 = 0,
    patch_id: u16 = 0,
    /// Optional half-open host virtual byte span `[host_lo, host_hi)` (`host_lo < host_hi`)
    /// for `.buffer` bindings only. Always `0, 0` for `.patch_tensor` and `.inline_bytes`.
    host_lo: usize = 0,
    host_hi: usize = 0,
    /// Relative view span around the bound offset (`view_ptr - span.lo` and `span.hi - span.lo`).
    /// Preserved across `.buffer` and `.patch_tensor` moves so core reconstructs exact absolute
    /// host ranges at schedule, live check, rebind, and read-only verification (`#1022`).
    span_back: usize = 0,
    span_len: usize = 0,
    verify_name_off: u32 = 0,
    verify_name_len: u16 = 0,

    pub const Base = struct {
        raw: ?*anyopaque = null,
        host_ptr: ?*const anyopaque = null,
        off: usize = 0,
    };

    /// Single-owner constructor from a `Tensor` for both `.buffer` and `.patch_tensor` bindings.
    /// Sets handle, offset, host range, and relative span atomically from one `Tensor`.
    pub fn fromTensor(slot: u8, is_write: bool, t: Tensor) Error!SlotBinding {
        if (slot >= types.MAX_METAL_BUFFERS) return Error.BufferSlotOverflow;
        const rel_span = t.relativeByteSpan();
        const span_back: usize = if (rel_span) |rs| rs.back else 0;
        const span_len: usize = if (rel_span) |rs| rs.len else t.nbytes();
        if (t.patchId()) |pid| {
            if (t.mtlBuf() == null and t.inlineBytes() == null) return Error.InvalidShape;
            return .{
                .slot = slot,
                .kind = .patch_tensor,
                .is_write = is_write,
                .bind_buf = null,
                .offset_or_len = t.patchRelOffset(),
                .patch_id = pid,
                .host_lo = 0,
                .host_hi = 0,
                .span_back = span_back,
                .span_len = span_len,
            };
        }
        const mb = t.mtlBuf() orelse return Error.InvalidShape;
        const hrange = t.hostByteSpan();
        return .{
            .slot = slot,
            .kind = .buffer,
            .is_write = is_write,
            .bind_buf = mb,
            .offset_or_len = t.byteOffset(),
            .host_lo = if (hrange) |hr| hr.lo else 0,
            .host_hi = if (hrange) |hr| hr.hi else 0,
            .span_back = span_back,
            .span_len = span_len,
        };
    }

    /// Single-owner constructor for `.inline_bytes` bindings recorded into `bytes_pool`.
    pub fn fromInlineBytes(slot: u8, pool_off: u32, len: usize) Error!SlotBinding {
        if (slot >= types.MAX_METAL_BUFFERS) return Error.BufferSlotOverflow;
        if (len == 0 or len > types.MAX_INLINE_BYTES) return Error.InvalidShape;
        return .{
            .slot = slot,
            .kind = .inline_bytes,
            .is_write = false,
            .bind_buf = null,
            .offset_or_len = len,
            .bytes_pool_off = pool_off,
        };
    }

    /// Computes the absolute host byte range for a `.patch_tensor` binding given its `live`
    /// patch `Tensor`, using `Tensor.advanceBytes` for checked offset/pointer arithmetic.
    /// Returns `null` when `live` has no `host_ptr` (`.none`, `.patch_only`, `.inline_*`, or
    /// discrete buffer) to preserve the scheduler's whole-patch fallback.
    pub fn patchHostRange(self: SlotBinding, live: Tensor) Error!?types.HostByteRange {
        if (live.hostPtr() == null) return null;
        const advanced = try live.advanceBytes(self.offset_or_len);
        if (self.span_len > 0) {
            const hp = advanced.hostPtr() orelse return null;
            const view_ptr = @intFromPtr(hp);
            const lo = view_ptr -| self.span_back;
            const hi = view_ptr +| (self.span_len -| self.span_back);
            return if (hi > lo) .{ .lo = lo, .hi = hi } else null;
        }
        return advanced.hostByteSpan();
    }

    /// Turns a `.patch_tensor` binding into a `.buffer` binding via `Tensor.advanceBytes`.
    pub fn resolvePatch(self: *SlotBinding, live: Tensor) Error!void {
        std.debug.assert(self.kind == .patch_tensor);
        const advanced = try live.advanceBytes(self.offset_or_len);
        const mb = advanced.mtlBuf() orelse return Error.InvalidShape;
        const hrange = try self.patchHostRange(live);
        if (self.span_len == 0) {
            if (live.relativeByteSpan()) |rs| {
                self.span_back = rs.back;
                self.span_len = rs.len;
            }
        }
        self.kind = .buffer;
        self.bind_buf = mb;
        self.offset_or_len = advanced.byteOffset();
        self.patch_id = 0;
        self.host_lo = if (hrange) |hr| hr.lo else 0;
        self.host_hi = if (hrange) |hr| hr.hi else 0;
    }

    /// Re-anchors an inner `.patch_tensor` binding onto an outer patched `Tensor` during nested
    /// replay recording (`#1155`): advances `outer` via `advanceForReplay`, records the outer
    /// `patch_id` and combined `patchRelOffset()`, and preserves `inner.span_back`/`inner.span_len`.
    pub fn reanchorNestedPatch(inner: SlotBinding, outer: Tensor) Error!SlotBinding {
        std.debug.assert(inner.kind == .patch_tensor);
        const advanced = try outer.advanceForReplay(inner.offset_or_len, inner.span_len);
        const outer_pid = advanced.patchId() orelse return Error.InvalidShape;
        if (advanced.mtlBuf() == null and advanced.inlineBytes() == null) return Error.InvalidShape;
        return .{
            .slot = inner.slot,
            .kind = .patch_tensor,
            .is_write = inner.is_write,
            .bind_buf = null,
            .offset_or_len = advanced.patchRelOffset(),
            .patch_id = outer_pid,
            .host_lo = 0,
            .host_hi = 0,
            .span_back = inner.span_back,
            .span_len = inner.span_len,
        };
    }

    /// Moves a `.buffer` binding from `from` to `to`, shifting offset and host range together.
    /// Clears `host_lo`/`host_hi` when `to.host_ptr == null`, while preserving `span_back`/
    /// `span_len` so a subsequent `relocate` onto a host-mapped buffer recovers the exact range.
    pub fn relocate(self: *SlotBinding, from: Base, to: Base) void {
        std.debug.assert(self.kind == .buffer);
        std.debug.assert(self.offset_or_len >= from.off);
        const delta_off = self.offset_or_len - from.off;
        self.bind_buf = to.raw;
        self.offset_or_len = to.off + delta_off;
        if (to.host_ptr) |to_hp| {
            if (self.span_len > 0) {
                const view_ptr = @intFromPtr(to_hp) +| delta_off;
                const lo = view_ptr -| self.span_back;
                const hi = view_ptr +| (self.span_len -| self.span_back);
                if (hi > lo) {
                    self.host_lo = lo;
                    self.host_hi = hi;
                } else {
                    self.host_lo = 0;
                    self.host_hi = 0;
                }
            } else if (from.host_ptr != null and self.host_lo < self.host_hi) {
                const from_base: i128 = @intCast(@intFromPtr(from.host_ptr.?));
                const to_base: i128 = @intCast(@intFromPtr(to_hp));
                const shift: i128 = to_base - from_base;
                const new_lo_i: i128 = @as(i128, @intCast(self.host_lo)) + shift;
                const new_hi_i: i128 = @as(i128, @intCast(self.host_hi)) + shift;
                if (new_lo_i >= 0 and new_hi_i > new_lo_i and new_hi_i <= std.math.maxInt(usize)) {
                    self.host_lo = @intCast(new_lo_i);
                    self.host_hi = @intCast(new_hi_i);
                } else {
                    self.host_lo = 0;
                    self.host_hi = 0;
                }
            } else {
                self.host_lo = 0;
                self.host_hi = 0;
            }
        } else {
            self.host_lo = 0;
            self.host_hi = 0;
        }
    }

    /// Converts a `.buffer` binding anchored at `from` into a `.patch_tensor` binding with
    /// relative offset `offset_or_len - from.off` and relative view span (`span_back`, `span_len`).
    pub fn toPatch(self: *SlotBinding, pid: u16, from: Base) void {
        std.debug.assert(self.kind == .buffer);
        std.debug.assert(self.offset_or_len >= from.off);
        const rel_off = self.offset_or_len - from.off;
        if (self.span_len == 0 and from.host_ptr != null and self.host_lo < self.host_hi) {
            const view_ptr = @intFromPtr(from.host_ptr.?) +| rel_off;
            self.span_back = view_ptr -| self.host_lo;
            self.span_len = self.host_hi - self.host_lo;
        }
        self.kind = .patch_tensor;
        self.patch_id = pid;
        self.bind_buf = null;
        self.offset_or_len = rel_off;
        self.host_lo = 0;
        self.host_hi = 0;
    }
};

/// Single-owner ranged external binding record saved by `scheduleConcurrentGraph*` (sorted by
/// `(host_lo, host_hi)` with parallel `sched_ext_prefix_max_hi`) so `checkLive` queries
/// overlapping external host spans in O(log N + K) (`#1022`).
const ScheduledExtEntry = struct {
    bind_buf: *anyopaque,
    host_lo: usize = 0,
    host_hi: usize = 0,
    class_id: usize,
    is_written: bool,
};

/// Single-owner external buffer-handle record saved by `scheduleConcurrentGraph*` (deduplicated
/// per unique `bind_buf` and sorted by `@intFromPtr(bind_buf)`) for O(log N) handle lookup.
const ScheduledExtBuf = struct {
    bind_buf: *anyopaque,
    class_id: usize,
    is_written: bool,
};

/// Single-owner overlap predicate between two external buffer/patch accesses (`#1022`):
/// two accesses overlap iff they share a non-null GPU buffer handle OR both carry valid
/// intersecting half-open host virtual byte ranges `[lo, hi)`.
inline fn externalAccessOverlaps(
    buf_a: ?*anyopaque,
    range_a: ?types.HostByteRange,
    buf_b: ?*anyopaque,
    range_b: ?types.HostByteRange,
) bool {
    if (buf_a != null and buf_a == buf_b) return true;
    if (range_a) |ra| {
        if (range_b) |rb| {
            return ra.overlaps(rb);
        }
    }
    return false;
}

pub const AliasBindingInfo = struct {
    cmd_index: u32,
    slot: u8,
    is_patch: bool,
    patch_id: u16,
    mtl_buf: ?*anyopaque,
    host_lo: usize,
    host_hi: usize,
    is_write: bool,
};

pub const AliasConflict = struct {
    a: AliasBindingInfo,
    b: AliasBindingInfo,
};

const DispatchCmd = struct {
    ticket: op_contract.DispatchTicket,
    pso: Pipeline,
    binding_start: u32,
    binding_count: u8,
    barrier_before: bool = false,
    use_threadgroups: bool = true,
    grid: [3]u32,
    tg: [3]u32,
    tgmem_len: usize = 0,
    tgmem_idx: u32 = 0,
};

/// Read-only inspection view of a recorded dispatch command (never exposes `DispatchTicket`).
pub const CmdSummary = struct {
    pso_raw: *anyopaque,
    kernel_id: u64,
    binding_start: u32,
    binding_count: u8,
    barrier_before: bool,
    use_threadgroups: bool,
    grid: [3]u32,
    tg: [3]u32,
    tgmem_len: usize,
    tgmem_idx: u32,
};

/// Private sealed backing state for `ReplayGraph` (`#1747` PR 2).
/// Stored behind an opaque pointer (`ReplayGraph._state`) so external callers cannot read back
/// `DispatchTicket`s from recorded commands or mutate any recorded/baked command or binding field.
const SealedState = struct {
    cmds: std.ArrayListUnmanaged(DispatchCmd) = .empty,
    bindings: std.ArrayListUnmanaged(SlotBinding) = .empty,
    bytes_pool: std.ArrayListUnmanaged(u8) = .empty,
    baked_cmds: std.ArrayListUnmanaged(hal.ReplayCmd) = .empty,
    baked_binds: std.ArrayListUnmanaged(hal.ReplayBind) = .empty,
    baked_vt: ?*const hal.VTable = null,
    baked_valid: bool = false,
    /// Single-owner alias contract recorded by `scheduleConcurrentGraph*` so `checkLive` /
    /// `replayWithMode` fails closed if live `patch_tensors` (including post-schedule direct or
    /// pooled output slots) introduce unmodeled handle/host-range aliasing or Metal dual-handle
    /// mutable host-range aliasing (`#1022`).
    sched_alias_active: bool = false,
    sched_any_patch_written: bool = false,
    sched_any_ext_written: bool = false,
    sched_patch_class: std.ArrayListUnmanaged(usize) = .empty,
    sched_patch_written: std.ArrayListUnmanaged(bool) = .empty,
    sched_ext_ranged: std.ArrayListUnmanaged(ScheduledExtEntry) = .empty,
    sched_ext_prefix_max_hi: std.ArrayListUnmanaged(usize) = .empty,
    sched_ext_by_buf: std.ArrayListUnmanaged(ScheduledExtBuf) = .empty,

    fn deinit(self: *SealedState, allocator: std.mem.Allocator) void {
        self.cmds.deinit(allocator);
        self.bindings.deinit(allocator);
        self.bytes_pool.deinit(allocator);
        self.baked_cmds.deinit(allocator);
        self.baked_binds.deinit(allocator);
        self.sched_patch_class.deinit(allocator);
        self.sched_patch_written.deinit(allocator);
        self.sched_ext_ranged.deinit(allocator);
        self.sched_ext_prefix_max_hi.deinit(allocator);
        self.sched_ext_by_buf.deinit(allocator);
    }

    fn clear(self: *SealedState) void {
        self.cmds.clearRetainingCapacity();
        self.bindings.clearRetainingCapacity();
        self.bytes_pool.clearRetainingCapacity();
        self.baked_cmds.clearRetainingCapacity();
        self.baked_binds.clearRetainingCapacity();
        self.baked_vt = null;
        self.baked_valid = false;
        self.sched_alias_active = false;
        self.sched_any_patch_written = false;
        self.sched_any_ext_written = false;
        self.sched_patch_class.clearRetainingCapacity();
        self.sched_patch_written.clearRetainingCapacity();
        self.sched_ext_ranged.clearRetainingCapacity();
        self.sched_ext_prefix_max_hi.clearRetainingCapacity();
        self.sched_ext_by_buf.clearRetainingCapacity();
    }
};

/// Single-owner derivation of a baked `hal.ReplayCmd` from a recorded `DispatchCmd` (including
/// `#484` divisible `dispatchThreads` -> `dispatchThreadgroups` promotion). Shared by
/// `bakeReplayBatch` and `replayWithModeForKvPool` so every baked command field (`pso`, `grid`,
/// `tg`, `tgmem_len`, `tgmem_idx`, `binding_start`, `binding_count`, `barrier_before`,
/// `use_threadgroups`) is verified against the recorded command before `encReplayBatch`.
fn deriveBakedCmd(cmd: DispatchCmd, total_bindings: usize) ?hal.ReplayCmd {
    if (@as(u64, cmd.binding_start) + @as(u64, cmd.binding_count) > total_bindings) return null;
    if (cmd.grid[0] == 0 or cmd.grid[1] == 0 or cmd.grid[2] == 0) return null;
    const tg: [3]u32 = if (cmd.use_threadgroups)
        cmd.tg
    else
        .{ @min(cmd.tg[0], cmd.grid[0]), @min(cmd.tg[1], cmd.grid[1]), @min(cmd.tg[2], cmd.grid[2]) };
    const tg_total: u64 = @as(u64, tg[0]) *| @as(u64, tg[1]) *| @as(u64, tg[2]);
    if (tg_total == 0 or tg_total > cmd.pso.max_tg_threads) return null;
    const promote_to_tg = !cmd.use_threadgroups and
        (cmd.grid[0] % tg[0] == 0) and
        (cmd.grid[1] % tg[1] == 0) and
        (cmd.grid[2] % tg[2] == 0);
    const baked_grid: [3]u32 = if (promote_to_tg)
        .{ cmd.grid[0] / tg[0], cmd.grid[1] / tg[1], cmd.grid[2] / tg[2] }
    else
        cmd.grid;
    return .{
        .pso = cmd.pso.raw,
        .binding_start = cmd.binding_start,
        .binding_count = cmd.binding_count,
        .barrier_before = if (cmd.barrier_before) 1 else 0,
        .use_threadgroups = if (cmd.use_threadgroups or promote_to_tg) 1 else 0,
        .grid = baked_grid,
        .tg = tg,
        .tgmem_len = cmd.tgmem_len,
        .tgmem_idx = cmd.tgmem_idx,
    };
}

fn bakedCmdMatches(a: hal.ReplayCmd, b: hal.ReplayCmd) bool {
    return a.pso == b.pso and
        a.binding_start == b.binding_start and
        a.binding_count == b.binding_count and
        a.barrier_before == b.barrier_before and
        a.use_threadgroups == b.use_threadgroups and
        a.grid[0] == b.grid[0] and a.grid[1] == b.grid[1] and a.grid[2] == b.grid[2] and
        a.tg[0] == b.tg[0] and a.tg[1] == b.tg[1] and a.tg[2] == b.tg[2] and
        a.tgmem_len == b.tgmem_len and
        a.tgmem_idx == b.tgmem_idx;
}

pub const KvCaptureMeta = struct {
    /// Unique `KvPool` identity that owns the captured per-layer K/V buffers.
    pool_id: u64,
    /// Captured batch size `B` (rows in `block_tables` and `seq_lens`).
    batch_size: u32,
    /// Captured `slot_mapping` length `S` (tokens appended per step).
    slot_mapping_len: u32,
    /// Captured `max_pages` column width of `block_tables` (`[B, max_pages]`).
    max_pages: u32,
    /// Reserved patch slot IDs filled by `KvPool.replay` (`[base, base + 3)`).
    block_tables_patch_id: u16,
    slot_mapping_patch_id: u16,
    seq_lens_patch_id: u16,
};

/// Zero-allocation recorded dispatch graph.
///
/// Lifetime contract (#265): `ReplayGraph` stores raw non-retaining `hal.Pipeline` and buffer
/// handles; callers must keep every recorded pipeline, buffer, arena, and plugin op alive until
/// `clear()` or `deinit()`. Any standalone `ReplayGraph` that recorded a plugin op (via
/// `Registry.invokeTensors`, `ctx.replay_graph_raw`, or an attached `Encoder` recorder) must be
/// cleared or destroyed before `Registry.shutdown()` / `qs_ext_shutdown()`. (`NativeGraph` under
/// `quickmlx` enforces shutdown refusal via `RuntimeOwner`.)
pub const ReplayGraph = struct {
    pub const OpaqueState = opaque {};

    allocator: std.mem.Allocator,
    /// Opaque handle to private `SealedState` (`#1747` PR 2): seals `cmds`, `bindings`,
    /// `bytes_pool`, `baked_cmds`, `baked_binds`, `baked_vt`, `baked_valid`, and scheduler state.
    _state: ?*OpaqueState = null,
    /// Captured KV shape and reserved patch IDs set by `Step.bindKvForCapture` (`#225` Lane B).
    kv_capture: ?KvCaptureMeta = null,
    /// Populated when `scheduleConcurrentGraph*` refuses a Metal dual-handle mutable
    /// host-range alias (`Error.UnsupportedOperation`), naming both conflicting bindings.
    last_alias_conflict: ?AliasConflict = null,

    inline fn stateConst(self: *const ReplayGraph) ?*const SealedState {
        const ptr = self._state orelse return null;
        return @ptrCast(@alignCast(ptr));
    }

    inline fn stateMut(self: *ReplayGraph) ?*SealedState {
        const ptr = self._state orelse return null;
        return @ptrCast(@alignCast(ptr));
    }

    fn ensureState(self: *ReplayGraph) Error!*SealedState {
        if (self.stateMut()) |st| return st;
        const st = self.allocator.create(SealedState) catch return Error.OutOfMemory;
        st.* = .{};
        self._state = @ptrCast(st);
        return st;
    }

    pub fn init(allocator: std.mem.Allocator) ReplayGraph {
        return .{ .allocator = allocator };
    }

    pub fn deinit(self: *ReplayGraph) void {
        if (self.stateMut()) |st| {
            st.deinit(self.allocator);
            self.allocator.destroy(st);
            self._state = null;
        }
    }

    pub fn clear(self: *ReplayGraph) void {
        if (self.stateMut()) |st| {
            st.clear();
        }
        self.kv_capture = null;
        self.last_alias_conflict = null;
    }

    /// Pre-bake flat C-ABI command & binding tables for single-call `VTable.encReplayBatch`
    /// replay (zero per-dispatch FFI crossings and cached Objective-C IMP calls on Metal).
    pub fn bakeReplayBatch(self: *ReplayGraph) Error!void {
        const st = self.stateMut() orelse return;
        st.baked_valid = false;
        st.baked_cmds.clearRetainingCapacity();
        st.baked_binds.clearRetainingCapacity();
        st.baked_vt = null;
        if (st.cmds.items.len == 0) return;
        if (st.cmds.items.len > std.math.maxInt(u32) or st.bindings.items.len > std.math.maxInt(u32)) return;

        const vt = st.cmds.items[0].pso.vt;
        if (RawEncVt.unwrap(vt._raw_enc_vt).encReplayBatch == null) return;

        st.baked_cmds.ensureTotalCapacity(self.allocator, st.cmds.items.len) catch return Error.OutOfMemory;
        st.baked_binds.ensureTotalCapacity(self.allocator, st.bindings.items.len) catch return Error.OutOfMemory;

        for (st.cmds.items) |cmd| {
            op_contract.checkBind(cmd.ticket, cmd.pso.kernel_id) catch return Error.UnvalidatedDispatch;
            if (cmd.pso.vt != vt) return;
            const baked = deriveBakedCmd(cmd, st.bindings.items.len) orelse return;
            st.baked_cmds.appendAssumeCapacity(baked);
        }
        for (st.bindings.items) |b| {
            if (b.slot >= types.MAX_METAL_BUFFERS) return;
            if (b.kind == .buffer and b.bind_buf == null) return;
            if (b.kind == .inline_bytes) {
                if (b.offset_or_len == 0 or b.offset_or_len > types.MAX_INLINE_BYTES) return;
                if (@as(usize, b.bytes_pool_off) > st.bytes_pool.items.len or
                    b.offset_or_len > st.bytes_pool.items.len - @as(usize, b.bytes_pool_off)) return;
            }
            const pool_off_or_span: u32 = switch (b.kind) {
                .inline_bytes => b.bytes_pool_off,
                .patch_tensor => @intCast(@min(b.span_len, std.math.maxInt(u32))),
                .buffer => 0,
            };
            st.baked_binds.appendAssumeCapacity(.{
                .mtl_buf = b.bind_buf,
                .offset_or_len = b.offset_or_len,
                .bytes_pool_off = pool_off_or_span,
                .patch_id = b.patch_id,
                .slot = b.slot,
                .kind = @intFromEnum(b.kind),
            });
        }
        st.baked_vt = vt;
        st.baked_valid = true;
    }

    pub fn cmdCount(self: ReplayGraph) usize {
        const st = self.stateConst() orelse return 0;
        return st.cmds.items.len;
    }

    pub fn barrierCount(self: ReplayGraph) u32 {
        const st = self.stateConst() orelse return 0;
        var count: u32 = 0;
        for (st.cmds.items) |cmd| {
            if (cmd.barrier_before) count += 1;
        }
        return count;
    }

    pub fn isBaked(self: ReplayGraph) bool {
        const st = self.stateConst() orelse return false;
        return st.baked_valid;
    }

    pub fn invalidateBaked(self: *ReplayGraph) void {
        if (self.stateMut()) |st| {
            st.baked_valid = false;
        }
    }

    pub fn bindingCount(self: ReplayGraph) usize {
        const st = self.stateConst() orelse return 0;
        return st.bindings.items.len;
    }

    pub fn cmdSummary(self: ReplayGraph, idx: usize) ?CmdSummary {
        const st = self.stateConst() orelse return null;
        if (idx >= st.cmds.items.len) return null;
        const c = st.cmds.items[idx];
        return .{
            .pso_raw = c.pso.raw,
            .kernel_id = c.pso.kernel_id,
            .binding_start = c.binding_start,
            .binding_count = c.binding_count,
            .barrier_before = c.barrier_before,
            .use_threadgroups = c.use_threadgroups,
            .grid = c.grid,
            .tg = c.tg,
            .tgmem_len = c.tgmem_len,
            .tgmem_idx = c.tgmem_idx,
        };
    }

    pub fn bindingAt(self: ReplayGraph, idx: usize) ?SlotBinding {
        const st = self.stateConst() orelse return null;
        if (idx >= st.bindings.items.len) return null;
        return st.bindings.items[idx];
    }

    pub fn bakedCmdCount(self: ReplayGraph) usize {
        const st = self.stateConst() orelse return 0;
        return st.baked_cmds.items.len;
    }

    pub fn bakedCmdAt(self: ReplayGraph, idx: usize) ?hal.ReplayCmd {
        const st = self.stateConst() orelse return null;
        if (idx >= st.baked_cmds.items.len) return null;
        return st.baked_cmds.items[idx];
    }

    pub fn bakedBindAt(self: ReplayGraph, idx: usize) ?hal.ReplayBind {
        const st = self.stateConst() orelse return null;
        if (idx >= st.baked_binds.items.len) return null;
        return st.baked_binds.items[idx];
    }

    pub fn bytesPoolLen(self: ReplayGraph) usize {
        const st = self.stateConst() orelse return 0;
        return st.bytes_pool.items.len;
    }

    pub fn bytesPoolSlice(self: ReplayGraph) []const u8 {
        const st = self.stateConst() orelse return &.{};
        return st.bytes_pool.items;
    }

    /// Test-only read-only slices for C-ABI negative-bounds unit/GPU probes.
    pub fn bakedCmdsForTest(self: *const ReplayGraph) []const hal.ReplayCmd {
        comptime {
            if (!@import("builtin").is_test) {
                @compileError("ReplayGraph.bakedCmdsForTest is test-only");
            }
        }
        const st = self.stateConst() orelse return &.{};
        return st.baked_cmds.items;
    }

    pub fn bakedCmdsMutForTest(self: *ReplayGraph) []hal.ReplayCmd {
        comptime {
            if (!@import("builtin").is_test) {
                @compileError("ReplayGraph.bakedCmdsMutForTest is test-only");
            }
        }
        const st = self.stateMut() orelse return &.{};
        return st.baked_cmds.items;
    }

    pub fn bakedBindsForTest(self: *const ReplayGraph) []const hal.ReplayBind {
        comptime {
            if (!@import("builtin").is_test) {
                @compileError("ReplayGraph.bakedBindsForTest is test-only");
            }
        }
        const st = self.stateConst() orelse return &.{};
        return st.baked_binds.items;
    }

    pub fn bindingsMutForTest(self: *ReplayGraph) []SlotBinding {
        comptime {
            if (!@import("builtin").is_test) {
                @compileError("ReplayGraph.bindingsMutForTest is test-only");
            }
        }
        const st = self.stateMut() orelse return &.{};
        return st.bindings.items;
    }

    /// Controlled inline-bytes pool append for `Encoder` capture recording.
    pub fn appendRecordedBytes(self: *ReplayGraph, bytes: []const u8) Error!u32 {
        const st = try self.ensureState();
        const pool_off: u32 = @intCast(st.bytes_pool.items.len);
        st.bytes_pool.appendSlice(self.allocator, bytes) catch return Error.OutOfMemory;
        return pool_off;
    }

    /// Controlled dispatch command append for `Encoder` capture recording (`#1747` PR 2).
    /// Verifies `op_contract.checkBind(ticket, pso.kernel_id)` before recording and invalidates
    /// any previously baked batch.
    pub fn appendRecordedCmd(
        self: *ReplayGraph,
        ticket: op_contract.DispatchTicket,
        pso: Pipeline,
        staged_bindings: []const SlotBinding,
        grid: [3]u32,
        tg: [3]u32,
        tgmem_len: usize,
        tgmem_idx: u32,
        barrier_before: bool,
        use_threadgroups: bool,
    ) Error!void {
        op_contract.checkBind(ticket, pso.kernel_id) catch return Error.UnvalidatedDispatch;
        if (staged_bindings.len > std.math.maxInt(u8)) return Error.BufferSlotOverflow;
        const st = try self.ensureState();
        st.baked_valid = false;
        const binding_start: u32 = @intCast(st.bindings.items.len);
        st.bindings.appendSlice(self.allocator, staged_bindings) catch return Error.OutOfMemory;
        errdefer st.bindings.items.len = binding_start;
        st.cmds.append(self.allocator, .{
            .ticket = ticket,
            .pso = pso,
            .binding_start = binding_start,
            .binding_count = @intCast(staged_bindings.len),
            .barrier_before = barrier_before,
            .use_threadgroups = use_threadgroups,
            .grid = grid,
            .tg = tg,
            .tgmem_len = tgmem_len,
            .tgmem_idx = tgmem_idx,
        }) catch return Error.OutOfMemory;
    }

    /// Returns `true` if any recorded `.buffer` binding on `cap_raw` writes inside `allocs[alloc_idx]`.
    pub fn hasWriteBindingInAlloc(
        self: *const ReplayGraph,
        cap_raw: *anyopaque,
        allocs: []const ArenaAlloc,
        alloc_idx: usize,
    ) bool {
        const st = self.stateConst() orelse return false;
        for (st.bindings.items) |b| {
            if (b.kind == .buffer and b.bind_buf == cap_raw and b.is_write) {
                if (findArenaAlloc(allocs, b.offset_or_len) == alloc_idx) return true;
            }
        }
        return false;
    }

    /// Converts every recorded `.buffer` binding inside `allocs[alloc_idx]` on `cap_raw` into a
    /// `.patch_tensor` slot (`patch_id`) and invalidates any baked batch.
    pub fn convertAllocBindingsToPatch(
        self: *ReplayGraph,
        cap_raw: *anyopaque,
        allocs: []const ArenaAlloc,
        alloc_idx: usize,
        patch_id: u16,
        cap_base: SlotBinding.Base,
    ) void {
        const st = self.stateMut() orelse return;
        st.baked_valid = false;
        for (st.bindings.items) |*b| {
            if (b.kind == .buffer and b.bind_buf == cap_raw) {
                if (findArenaAlloc(allocs, b.offset_or_len) == alloc_idx) {
                    b.toPatch(patch_id, cap_base);
                }
            }
        }
    }

    /// Relocates every recorded `.buffer` binding anchored at `from.raw` onto `to` and invalidates
    /// any baked batch.
    pub fn relocateBufferBindings(self: *ReplayGraph, from: SlotBinding.Base, to: SlotBinding.Base) void {
        const st = self.stateMut() orelse return;
        st.baked_valid = false;
        for (st.bindings.items) |*b| {
            if (b.kind == .buffer and b.bind_buf == from.raw) {
                b.relocate(from, to);
            }
        }
    }

    /// Sets `out_written[patch_id] = true` for every recorded written `.patch_tensor` binding
    /// whose `patch_id < out_written.len`.
    pub fn markWrittenInputPatches(self: *const ReplayGraph, out_written: []bool) void {
        const st = self.stateConst() orelse return;
        for (st.bindings.items) |b| {
            if (b.kind == .patch_tensor and b.is_write and b.patch_id < out_written.len) {
                out_written[b.patch_id] = true;
            }
        }
    }

    /// Appends unique written external `.buffer` handles (excluding `exclude_raw`) to `out`.
    pub fn collectExternalWriteBuffers(
        self: *const ReplayGraph,
        allocator: std.mem.Allocator,
        exclude_raw: ?*anyopaque,
        out: *std.ArrayListUnmanaged(*anyopaque),
    ) Error!void {
        const st = self.stateConst() orelse return;
        for (st.bindings.items) |b| {
            if (b.kind == .buffer and b.is_write) {
                if (b.bind_buf) |mb| {
                    if (exclude_raw == null or mb != exclude_raw.?) {
                        var seen = false;
                        for (out.items) |ex| {
                            if (ex == mb) {
                                seen = true;
                                break;
                            }
                        }
                        if (!seen) {
                            out.append(allocator, mb) catch return Error.OutOfMemory;
                        }
                    }
                }
            }
        }
    }

    /// Read-only view of captured KV replay metadata (`kv_capture` itself is confined to
    /// `src/replay.zig` and `packages/quickllm/src/llm.zig` by `zigcheck` `KV-3`).
    pub fn kvCaptureMeta(self: *const ReplayGraph) ?KvCaptureMeta {
        return self.kv_capture;
    }

    /// Records the captured KV shape and reserved patch IDs. Called only by `Step.bindKvForCapture`
    /// (`packages/quickllm/src/llm.zig`, `zigcheck` `KV-3`).
    pub fn setReservedPatchMeta(self: *ReplayGraph, meta: KvCaptureMeta) void {
        self.kv_capture = meta;
    }

    /// Returns `true` if any recorded `.patch_tensor` binding already uses a patch ID `>= min_patch_id`.
    pub fn hasPatchIdAtOrAbove(self: *const ReplayGraph, min_patch_id: u16) bool {
        const st = self.stateConst() orelse return false;
        for (st.bindings.items) |b| {
            if (b.kind == .patch_tensor and b.patch_id >= min_patch_id) return true;
        }
        return false;
    }

    /// Validates that every reserved KV table patch ID (`>= meta.block_tables_patch_id`) appears
    /// exclusively at the exact matching table slot of a KV kernel (with offset 0), and that every
    /// KV kernel table slot uses its matching reserved patch ID (`#225` Lane B).
    /// Prevents caller input patches or post-capture output patches from silently aliasing live KV
    /// tables at `KvPool.replay`.
    pub fn checkKvReservedPatches(self: *const ReplayGraph) Error!void {
        const meta = self.kv_capture orelse return Error.UnsupportedOperation;
        if (meta.slot_mapping_patch_id != meta.block_tables_patch_id + 1 or
            meta.seq_lens_patch_id != meta.block_tables_patch_id + 2 or
            @as(usize, meta.seq_lens_patch_id) >= 512)
        {
            return Error.InvalidShape;
        }
        const st = self.stateConst() orelse return;
        for (st.cmds.items) |cmd| {
            const start: usize = cmd.binding_start;
            const end: usize = start + cmd.binding_count;
            if (end > st.bindings.items.len) return Error.InvalidShape;
            for (st.bindings.items[start..end]) |b| {
                if (op_contract.ledgerTableRole(cmd.pso.kernel_id, b.slot)) |role| {
                    const expected_id: u16 = switch (role) {
                        .block_tables => meta.block_tables_patch_id,
                        .slot_mapping => meta.slot_mapping_patch_id,
                        .seq_lens => meta.seq_lens_patch_id,
                    };
                    if (b.kind != .patch_tensor or b.patch_id != expected_id or b.offset_or_len != 0) {
                        return Error.InvalidShape;
                    }
                } else if (b.kind == .patch_tensor and b.patch_id >= meta.block_tables_patch_id) {
                    return Error.InvalidShape;
                }
            }
        }
    }

    /// Returns `true` when this graph contains any ledger-governed KV kernel dispatch
    /// (`op_contract.LEDGER_GOVERNED_KERNELS`). KV graphs are refused by `ReplayGraph.replay` and `replayWithMode`
    /// so callers cannot replay stale KV tables without a fresh ledger lease (`#225` Lane B).
    pub fn isKvGraph(self: *const ReplayGraph) bool {
        if (self.kv_capture != null) return true;
        const st = self.stateConst() orelse return false;
        for (st.cmds.items) |cmd| {
            if (op_contract.ledgerGovernedKernel(cmd.pso.kernel_id) != null) return true;
        }
        return false;
    }

    pub const CmdBuilder = struct {
        graph: *ReplayGraph,
        binding_start: u32,
        binding_count: u8 = 0,
        tgmem_len: usize = 0,
        tgmem_idx: u32 = 0,

        pub fn bindBytes(self: *CmdBuilder, slot: u8, data: []const u8) Error!void {
            if (self.binding_count == std.math.maxInt(u8)) return Error.BufferSlotOverflow;
            if (data.len == 0 or data.len > types.MAX_INLINE_BYTES) return Error.InvalidShape;
            const st = try self.graph.ensureState();
            const pool_off: u32 = @intCast(st.bytes_pool.items.len);
            const sb = try SlotBinding.fromInlineBytes(slot, pool_off, data.len);
            st.bytes_pool.appendSlice(self.graph.allocator, data) catch return Error.OutOfMemory;
            st.bindings.append(self.graph.allocator, sb) catch return Error.OutOfMemory;
            self.binding_count += 1;
        }

        pub fn bindTensor(self: *CmdBuilder, slot: u8, t: Tensor) Error!void {
            return self.bindTensorAccess(slot, t, true);
        }

        pub fn bindTensorReadOnly(self: *CmdBuilder, slot: u8, t: Tensor) Error!void {
            return self.bindTensorAccess(slot, t, false);
        }

        fn bindTensorAccess(self: *CmdBuilder, slot: u8, t: Tensor, is_write: bool) Error!void {
            if (self.binding_count == std.math.maxInt(u8)) return Error.BufferSlotOverflow;
            if (t.patchId() != null or t.mtlBuf() != null) {
                const sb = try SlotBinding.fromTensor(slot, is_write, t);
                const st = try self.graph.ensureState();
                st.bindings.append(self.graph.allocator, sb) catch return Error.OutOfMemory;
                self.binding_count += 1;
                return;
            }
            if (t.inlineBytes()) |ib| {
                const nb = t.nbytes();
                if (nb == 0 or nb > types.MAX_INLINE_BYTES or nb > ib.len) return Error.InvalidShape;
                return self.bindBytes(slot, ib[0..nb]);
            }
            return Error.InvalidShape;
        }

        pub fn bindPatchSlotOffset(self: *CmdBuilder, slot: u8, patch_id: u16, rel_offset: usize) Error!void {
            if (slot >= types.MAX_METAL_BUFFERS) return Error.BufferSlotOverflow;
            if (self.binding_count == std.math.maxInt(u8)) return Error.BufferSlotOverflow;
            const st = try self.graph.ensureState();
            st.bindings.append(self.graph.allocator, .{
                .slot = slot,
                .kind = .patch_tensor,
                .patch_id = patch_id,
                .offset_or_len = rel_offset,
            }) catch return Error.OutOfMemory;
            self.binding_count += 1;
        }

        pub fn bindPatchSlot(self: *CmdBuilder, slot: u8, patch_id: u16) Error!void {
            return self.bindPatchSlotOffset(slot, patch_id, 0);
        }

        pub fn setSharedMem(self: *CmdBuilder, len: usize, idx: u32) void {
            self.tgmem_len = len;
            self.tgmem_idx = idx;
        }

        pub fn finish(
            self: *CmdBuilder,
            ticket: op_contract.DispatchTicket,
            pso: Pipeline,
            grid: [3]u32,
            tg: [3]u32,
            use_threadgroups: bool,
            barrier_before: bool,
        ) Error!void {
            op_contract.checkBind(ticket, pso.kernel_id) catch return Error.UnvalidatedDispatch;
            const st = try self.graph.ensureState();
            st.baked_valid = false;
            st.cmds.append(self.graph.allocator, .{
                .ticket = ticket,
                .pso = pso,
                .binding_start = self.binding_start,
                .binding_count = self.binding_count,
                .barrier_before = barrier_before,
                .use_threadgroups = use_threadgroups,
                .grid = grid,
                .tg = tg,
                .tgmem_len = self.tgmem_len,
                .tgmem_idx = self.tgmem_idx,
            }) catch return Error.OutOfMemory;
        }
    };

    pub fn beginCmd(self: *ReplayGraph) CmdBuilder {
        self.invalidateBaked();
        return .{
            .graph = self,
            .binding_start = @intCast(self.bindingCount()),
        };
    }

    pub const BarrierMode = enum(u8) {
        /// Emit `memoryBarrierBuffers()` only on scheduled wave transitions (`cmd.barrier_before`).
        scheduled = @intCast(hal.registry.QS_BACKEND_BARRIER_SCHEDULED),
        /// Emit zero barriers (caller owns a serial compute encoder).
        none = @intCast(hal.registry.QS_BACKEND_BARRIER_NONE),
        /// Emit a barrier before every dispatch `ci > 0` (conservative fallback for unmodeled aliasing).
        every_cmd = @intCast(hal.registry.QS_BACKEND_BARRIER_ALL),
    };

    /// Replay every recorded dispatch onto `enc` with zero allocations.
    pub fn replay(self: *const ReplayGraph, enc: *Encoder, patch_tensors: []const Tensor) Error!void {
        return self.replayWithMode(enc, patch_tensors, .scheduled);
    }

    /// Binary search `sched_ext_by_buf` (sorted by `@intFromPtr(bind_buf)`) for `buf`.
    fn findScheduledExtBuf(st: *const SealedState, buf: *anyopaque) ?ScheduledExtBuf {
        const items = st.sched_ext_by_buf.items;
        const target = @intFromPtr(buf);
        var lo: usize = 0;
        var hi: usize = items.len;
        while (lo < hi) {
            const mid = lo + (hi - lo) / 2;
            const cur = @intFromPtr(items[mid].bind_buf);
            if (cur < target) {
                lo = mid + 1;
            } else if (cur > target) {
                hi = mid;
            } else {
                return items[mid];
            }
        }
        return null;
    }

    /// Upper-bound index in `sched_ext_ranged` (sorted by `host_lo`): returns the smallest index
    /// `idx` with `sched_ext_ranged[idx].host_lo >= q_hi` (so every overlapping entry has index `< idx`).
    fn upperBoundExtHostLo(st: *const SealedState, q_hi: usize) usize {
        const items = st.sched_ext_ranged.items;
        var lo: usize = 0;
        var hi: usize = items.len;
        while (lo < hi) {
            const mid = lo + (hi - lo) / 2;
            if (items[mid].host_lo < q_hi) {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        return lo;
    }

    /// Single-owner live replay check (`#1022`): validates EVERY live `patch_tensors` slot
    /// (including post-schedule direct/pooled output slots at `pid >= sched_patch_class.items.len`,
    /// which count as written and disjoint from every scheduled class) against every other live
    /// patch slot and against all recorded external `.buffer` bindings.
    /// Emits `std.log.warn` on Metal dual-handle mutable overlap refusal.
    pub fn checkLive(
        self: *const ReplayGraph,
        patch_tensors: []const Tensor,
        barrier_mode: BarrierMode,
        vt_kind: hal.BackendKind,
    ) Error!void {
        return self.checkLiveImpl(patch_tensors, barrier_mode, vt_kind, true);
    }

    /// Quiet probe variant of `checkLive` for speculative checks (e.g. ring-slot selection):
    /// identical refusal predicate, emits no `std.log.warn`.
    pub fn checkLiveQuiet(
        self: *const ReplayGraph,
        patch_tensors: []const Tensor,
        barrier_mode: BarrierMode,
        vt_kind: hal.BackendKind,
    ) Error!void {
        return self.checkLiveImpl(patch_tensors, barrier_mode, vt_kind, false);
    }

    fn checkLiveImpl(
        self: *const ReplayGraph,
        patch_tensors: []const Tensor,
        barrier_mode: BarrierMode,
        vt_kind: hal.BackendKind,
        comptime log_warn: bool,
    ) Error!void {
        const st = self.stateConst() orelse return;
        if (!st.sched_alias_active) return;
        const n_live = patch_tensors.len;
        if (n_live == 0) return;

        const n_sched = st.sched_patch_class.items.len;
        const any_live_written = st.sched_any_patch_written or (n_live > n_sched);
        if (!any_live_written and !st.sched_any_ext_written) return;

        const check_metal = (vt_kind == .metal);
        const check_scheduled = (barrier_mode == .scheduled);
        if (!check_metal and !check_scheduled) return;

        var cached_spans: [512]?types.HostByteRange = undefined;
        const n_cached = @min(n_live, cached_spans.len);
        for (0..n_cached) |k| cached_spans[k] = patch_tensors[k].hostByteSpan();

        const ext_ranged = st.sched_ext_ranged.items;
        const prefix_max_hi = st.sched_ext_prefix_max_hi.items;

        for (0..n_live) |i| {
            const bi = patch_tensors[i].mtlBuf();
            const ri = if (i < n_cached) cached_spans[i] else patch_tensors[i].hostByteSpan();
            if (bi == null and ri == null) continue;

            const ci: ?usize = if (i < n_sched) st.sched_patch_class.items[i] else null;
            const wi: bool = if (i < n_sched) st.sched_patch_written.items[i] else true;

            // 1. Live patch vs live patch (`j > i`).
            for (i + 1..n_live) |j| {
                const wj: bool = if (j < n_sched) st.sched_patch_written.items[j] else true;
                if (!wi and !wj) continue;
                const bj = patch_tensors[j].mtlBuf();
                const rj = if (j < n_cached) cached_spans[j] else patch_tensors[j].hostByteSpan();

                if (check_metal and bi != null and bj != null and bi.? != bj.?) {
                    if (ri) |ra| {
                        if (rj) |rb| {
                            if (ra.overlaps(rb)) {
                                if (log_warn) {
                                    std.log.warn(
                                        "quicksilver: ReplayGraph refused Metal dual-handle mutable patch alias: patch[{d}] buf={*} [{x}..{x}) write={} vs patch[{d}] buf={*} [{x}..{x}) write={}",
                                        .{ i, bi.?, ra.lo, ra.hi, wi, j, bj.?, rb.lo, rb.hi, wj },
                                    );
                                }
                                return Error.UnsupportedOperation;
                            }
                        }
                    }
                }
                if (check_scheduled) {
                    const cj: ?usize = if (j < n_sched) st.sched_patch_class.items[j] else null;
                    if (ci != null and cj != null and ci.? == cj.?) continue;
                    if (externalAccessOverlaps(bi, ri, bj, rj)) {
                        return Error.UnsupportedOperation;
                    }
                }
            }

            // 2. Live patch vs recorded external `.buffer` handles (O(log N) binary search).
            if (check_scheduled) {
                if (bi) |b_ptr| {
                    if (findScheduledExtBuf(st, b_ptr)) |ext_b| {
                        if ((ci == null or ext_b.class_id != ci.?) and (wi or ext_b.is_written)) {
                            return Error.UnsupportedOperation;
                        }
                    }
                }
            }

            // 3. Live patch vs recorded external ranged `.buffer` entries (O(log N + K) interval search).
            if (ri) |ra| {
                if (ext_ranged.len > 0) {
                    var k = upperBoundExtHostLo(st, ra.hi);
                    while (k > 0) {
                        if (prefix_max_hi[k - 1] <= ra.lo) break;
                        k -= 1;
                        const ext = ext_ranged[k];
                        if (ext.host_hi <= ra.lo) continue;
                        if (!wi and !ext.is_written) continue;

                        if (check_metal and bi != null and bi.? != ext.bind_buf) {
                            if (log_warn) {
                                std.log.warn(
                                    "quicksilver: ReplayGraph refused Metal dual-handle mutable patch/external alias: patch[{d}] buf={*} [{x}..{x}) write={} vs ext buf={*} [{x}..{x}) write={}",
                                    .{ i, bi.?, ra.lo, ra.hi, wi, ext.bind_buf, ext.host_lo, ext.host_hi, ext.is_written },
                                );
                            }
                            return Error.UnsupportedOperation;
                        }
                        if (check_scheduled and (ci == null or ext.class_id != ci.?)) {
                            return Error.UnsupportedOperation;
                        }
                    }
                }
            }
        }
    }

    /// Replay every recorded dispatch onto `enc` using the requested barrier emission policy.
    /// Refuses KV graphs (`Error.UnsupportedOperation`, zero dispatches) because KV dispatches
    /// must bind a fresh ledger lease via `KvPool.replay` rather than replaying stale page tables (`#225` Lane B).
    pub fn replayWithMode(
        self: *const ReplayGraph,
        enc: *Encoder,
        patch_tensors: []const Tensor,
        barrier_mode: BarrierMode,
    ) Error!void {
        if (self.isKvGraph()) return Error.UnsupportedOperation;
        return self.replayWithModeForKvPool(enc, patch_tensors, barrier_mode);
    }

    /// Internal replay path invoked by `replayWithMode` (non-KV graphs) and `KvPool.replay`
    /// (after binding a fresh KV lease and filling reserved KV table patch slots).
    /// Confined to `src/replay.zig` and `packages/quickllm/src/llm.zig` by `zigcheck` `KV-3`.
    pub fn replayWithModeForKvPool(
        self: *const ReplayGraph,
        enc: *Encoder,
        patch_tensors: []const Tensor,
        barrier_mode: BarrierMode,
    ) Error!void {
        try enc.checkLive();
        try self.checkLive(patch_tensors, barrier_mode, enc.vt.kind);
        const st = self.stateConst() orelse return;
        const verify_baked = st.baked_valid and st.baked_cmds.items.len == st.cmds.items.len;
        for (st.cmds.items, 0..) |cmd, ci| {
            op_contract.checkBind(cmd.ticket, cmd.pso.kernel_id) catch return Error.UnvalidatedDispatch;
            if (verify_baked) {
                const expected = deriveBakedCmd(cmd, st.bindings.items.len) orelse return Error.UnvalidatedDispatch;
                if (!bakedCmdMatches(st.baked_cmds.items[ci], expected)) {
                    return Error.UnvalidatedDispatch;
                }
            }
        }
        if (enc.raw != null) {
            for (patch_tensors) |pt| {
                if (pt.owner) |own| {
                    try enc.addHoldForBuf(own, pt.mtlBuf());
                } else if (pt.mtlBuf()) |mb| {
                    enc.recordUnboundBufForDebug(mb);
                }
            }
            if (!enc.hasGraphHoldForDebug()) {
                for (st.bindings.items) |b| {
                    if (b.kind == .buffer) {
                        if (b.bind_buf) |mb| enc.recordUnboundBufForDebug(mb);
                    }
                }
            }
        }
        if (comptime !VERIFY_READONLY_INPUTS) {
            const enc_raw_vt = RawEncVt.unwrap(enc.vt._raw_enc_vt);
            if (st.baked_valid and
                enc.raw != null and
                enc.recorder == null and
                enc_raw_vt.encReplayBatch != null and
                st.baked_vt == enc.vt and
                st.baked_cmds.items.len == st.cmds.items.len and
                st.baked_binds.items.len == st.bindings.items.len and
                patch_tensors.len <= 512)
            {
                var c_patches: [512]hal.ReplayPatchTensor = undefined;
                var all_supported_patches = true;
                for (patch_tensors, 0..) |pt, i| {
                    if (pt.mtlBuf()) |mb| {
                        c_patches[i] = .{
                            .mtl_buf = mb,
                            .byte_offset = pt.byteOffset(),
                            .inline_ptr = null,
                            .inline_len = 0,
                        };
                    } else if (pt.inlineBytes()) |ib| {
                        c_patches[i] = .{
                            .mtl_buf = null,
                            .byte_offset = 0,
                            .inline_ptr = ib.ptr,
                            .inline_len = ib.len,
                        };
                    } else {
                        all_supported_patches = false;
                        break;
                    }
                }
                if (all_supported_patches) {
                    enc.prepareDirectRawEncode();
                    defer enc.invalidateCachedState();
                    const replay_batch_fn = enc_raw_vt.encReplayBatch.?;
                    const mode_u8: u8 = switch (barrier_mode) {
                        .scheduled => 0,
                        .none => 1,
                        .every_cmd => 2,
                    };
                    try replay_batch_fn(
                        enc.raw.?,
                        st.baked_cmds.items.ptr,
                        @intCast(st.baked_cmds.items.len),
                        st.baked_binds.items.ptr,
                        @intCast(st.baked_binds.items.len),
                        if (st.bytes_pool.items.len > 0) st.bytes_pool.items.ptr else null,
                        st.bytes_pool.items.len,
                        if (patch_tensors.len > 0) &c_patches else null,
                        @intCast(patch_tensors.len),
                        mode_u8,
                    );
                    enc.dispatch_count += @intCast(st.baked_cmds.items.len);
                    for (st.cmds.items) |cmd| {
                        encoder.recordLiveDispatchKernelId(cmd.pso.kernel_id);
                    }
                    return;
                }
            }
        }

        var last_pso_raw: ?*anyopaque = null;
        var last_kernel_id: u64 = 0;
        for (st.cmds.items, 0..) |cmd, ci| {
            if (cmd.pso.vt != enc.vt) return Error.UnsupportedOperation;
            if (comptime VERIFY_READONLY_INPUTS) {
                if (enc.raw != null and enc.recorder == null and cmd.pso.kernel_id == CUSTOM_KERNEL_ID) {
                    try self.replayVerifiedCustomCmd(st, enc, cmd, patch_tensors);
                    last_pso_raw = null;
                    last_kernel_id = 0;
                    continue;
                }
            }
            const do_barrier = switch (barrier_mode) {
                .scheduled => cmd.barrier_before,
                .none => false,
                .every_cmd => ci > 0,
            };
            if (do_barrier) enc.memoryBarrierBuffers();
            if (last_pso_raw != cmd.pso.raw or last_kernel_id != cmd.pso.kernel_id) {
                try enc.bindPipeline(cmd.ticket, cmd.pso);
                last_pso_raw = cmd.pso.raw;
                last_kernel_id = cmd.pso.kernel_id;
            }
            if (cmd.tgmem_len > 0) {
                try enc.setThreadgroupMemory(cmd.tgmem_len, cmd.tgmem_idx);
            }
            const start = cmd.binding_start;
            const end = start + cmd.binding_count;
            const enc_raw_vt_slow = RawEncVt.unwrap(enc.vt._raw_enc_vt);
            if (enc.raw != null and enc.recorder == null and enc_raw_vt_slow.encSetBuffers != null) {
                const raw_enc_handle = enc.raw.?;
                const set_bufs_fn = enc_raw_vt_slow.encSetBuffers.?;
                var run_bufs: [types.MAX_METAL_BUFFERS]*anyopaque = undefined;
                var run_offs: [types.MAX_METAL_BUFFERS]usize = undefined;
                var run_start: u32 = 0;
                var run_len: u32 = 0;

                for (st.bindings.items[start..end]) |b| {
                    var resolved_buf: ?*anyopaque = null;
                    var resolved_off: usize = 0;
                    switch (b.kind) {
                        .buffer => {
                            resolved_buf = b.bind_buf.?;
                            resolved_off = b.offset_or_len;
                        },
                        .inline_bytes => {
                            if (run_len > 0) {
                                try set_bufs_fn(raw_enc_handle, &run_bufs, &run_offs, run_start, run_len);
                                run_len = 0;
                            }
                            if (b.slot >= types.MAX_METAL_BUFFERS) return Error.BufferSlotOverflow;
                            const slice = st.bytes_pool.items[b.bytes_pool_off .. b.bytes_pool_off + b.offset_or_len];
                            if (slice.len == 0 or slice.len > types.MAX_INLINE_BYTES) return Error.InvalidShape;
                            enc_raw_vt_slow.encSetBytes(raw_enc_handle, slice.ptr, slice.len, b.slot);
                            continue;
                        },
                        .patch_tensor => {
                            if (b.patch_id >= patch_tensors.len) return Error.InvalidShape;
                            const pt = try patch_tensors[b.patch_id].advanceForReplay(b.offset_or_len, b.span_len);
                            if (pt.mtlBuf()) |mb| {
                                resolved_buf = mb;
                                resolved_off = pt.byteOffset();
                            } else if (pt.inlineBytes()) |ib| {
                                if (run_len > 0) {
                                    try set_bufs_fn(raw_enc_handle, &run_bufs, &run_offs, run_start, run_len);
                                    run_len = 0;
                                }
                                try enc.setBytes(ib.ptr, ib.len, b.slot);
                                continue;
                            } else {
                                return Error.InvalidShape;
                            }
                        },
                    }
                    if (b.slot >= types.MAX_METAL_BUFFERS) return Error.BufferSlotOverflow;
                    if (run_len > 0 and b.slot == run_start + run_len and run_len < types.MAX_METAL_BUFFERS) {
                        run_bufs[run_len] = resolved_buf.?;
                        run_offs[run_len] = resolved_off;
                        run_len += 1;
                    } else {
                        if (run_len > 0) {
                            try set_bufs_fn(raw_enc_handle, &run_bufs, &run_offs, run_start, run_len);
                        }
                        run_start = b.slot;
                        run_bufs[0] = resolved_buf.?;
                        run_offs[0] = resolved_off;
                        run_len = 1;
                    }
                }
                if (run_len > 0) {
                    try set_bufs_fn(raw_enc_handle, &run_bufs, &run_offs, run_start, run_len);
                }
            } else if (enc.recorder != null) {
                for (st.bindings.items[start..end]) |b| {
                    switch (b.kind) {
                        .buffer => try enc.stageSlotBindingFromReplay(b, false),
                        .inline_bytes => {
                            const slice = st.bytes_pool.items[b.bytes_pool_off .. b.bytes_pool_off + b.offset_or_len];
                            try enc.setBytes(slice.ptr, slice.len, b.slot);
                        },
                        .patch_tensor => {
                            if (b.patch_id >= patch_tensors.len) return Error.InvalidShape;
                            const pt = patch_tensors[b.patch_id];
                            if (pt.patchId() != null) {
                                const reanchored = try SlotBinding.reanchorNestedPatch(b, pt);
                                try enc.stageSlotBindingFromReplay(reanchored, pt.inlineBytes() != null);
                            } else if (pt.mtlBuf() != null) {
                                var resolved = b;
                                try resolved.resolvePatch(pt);
                                try enc.stageSlotBindingFromReplay(resolved, false);
                            } else if (pt.inlineBytes() != null) {
                                const advanced = try pt.advanceForReplay(b.offset_or_len, b.span_len);
                                const ib = advanced.inlineBytes().?;
                                try enc.setBytes(ib.ptr, ib.len, b.slot);
                            } else {
                                return Error.InvalidShape;
                            }
                        },
                    }
                }
            } else {
                for (st.bindings.items[start..end]) |b| {
                    switch (b.kind) {
                        .buffer => try enc.setBufferFromReplay(b.bind_buf.?, b.offset_or_len, b.slot),
                        .inline_bytes => {
                            const slice = st.bytes_pool.items[b.bytes_pool_off .. b.bytes_pool_off + b.offset_or_len];
                            try enc.setBytes(slice.ptr, slice.len, b.slot);
                        },
                        .patch_tensor => {
                            if (b.patch_id >= patch_tensors.len) return Error.InvalidShape;
                            const pt = try patch_tensors[b.patch_id].advanceForReplay(b.offset_or_len, b.span_len);
                            if (pt.mtlBuf()) |mb| {
                                try enc.setBufferFromReplay(mb, pt.byteOffset(), b.slot);
                            } else if (pt.inlineBytes()) |ib| {
                                try enc.setBytes(ib.ptr, ib.len, b.slot);
                            } else {
                                return Error.InvalidShape;
                            }
                        },
                    }
                }
            }
            if (cmd.use_threadgroups) {
                try enc.launchThreadgroups(cmd.ticket, cmd.grid, cmd.tg);
            } else {
                try enc.launchThreads(cmd.ticket, cmd.grid, cmd.tg);
            }
        }
    }

    /// Single-owner alias-class builder for all external (non-`cap_raw`) `.buffer` bindings and
    /// `.patch_tensor` slots (`#1022`). Unifies accesses transitively across:
    /// 1. Same non-null base `mtl_buf` handle, AND
    /// 2. Overlapping half-open host virtual byte ranges `[host_lo, host_hi)` (O(N log N) sweep-line).
    /// No other code in the scheduler compares `mtl_buf` handles or host spans.
    ///
    /// Metal hardware coherency refusal (`refuse_distinct_metal_handles`):
    /// Empirical 9-probe testing on Apple Silicon Metal GPUs (probes A-I: concurrent/serial encoders
    /// with `MTLBarrierScopeBuffers`, 2 encoders in 1 CB, 2 async CBs, reverse slice->whole, and
    /// `page_allocator` mmap pages) proved that two distinct `newBufferWithBytesNoCopy` `MTLBuffer`
    /// handles over overlapping physical pages get distinct GPU VAs whose GPU L2 caches do NOT snoop
    /// each other (`0/4096` floats updated; only 1 shared `MTLBuffer` with `byte_offset` [probe D] or
    /// a full CPU `commitAndWait()` between CBs [probe G] is coherent). `WrapCache` is the sole owner
    /// of unifying overlapping host spans onto one `MTLBuffer`; if a caller bypasses `WrapCache` (or
    /// retains a superseded handle) and passes two distinct `MTLBuffer` handles over overlapping host
    /// ranges with a write on `.metal`, this detector refuses with `Error.UnsupportedOperation` and
    /// records both conflicting bindings in `out_conflict`.
    const ExternalAliasMap = struct {
        /// Active hazard resource ID (`0..n_active_classes-1`) per binding index in
        /// `graph.bindings`, or `null` for read-only external components with zero writers/patches.
        binding_res: []?usize,
        n_active_classes: usize,
        patch_class: []usize,
        patch_written: []bool,
        ext_ranged: std.ArrayListUnmanaged(ScheduledExtEntry) = .empty,
        ext_prefix_max_hi: std.ArrayListUnmanaged(usize) = .empty,
        ext_by_buf: std.ArrayListUnmanaged(ScheduledExtBuf) = .empty,
        any_patch_written: bool = false,
        any_ext_written: bool = false,

        const Node = struct {
            bind_buf: ?*anyopaque = null,
            host_lo: usize = 0,
            host_hi: usize = 0,
            is_written: bool = false,
            is_patch: bool = false,
            cmd_index: u32 = 0,
            slot: u8 = 0,
            patch_id: u16 = 0,
        };

        fn ufFind(parent: []usize, start: usize) usize {
            var x = start;
            while (parent[x] != x) {
                parent[x] = parent[parent[x]];
                x = parent[x];
            }
            return x;
        }

        fn ufUnion(parent: []usize, a: usize, b: usize) void {
            const ra = ufFind(parent, a);
            const rb = ufFind(parent, b);
            if (ra != rb) parent[rb] = ra;
        }

        fn deinit(self: *ExternalAliasMap, a_mem: std.mem.Allocator) void {
            a_mem.free(self.binding_res);
            a_mem.free(self.patch_class);
            a_mem.free(self.patch_written);
            self.ext_ranged.deinit(a_mem);
            self.ext_prefix_max_hi.deinit(a_mem);
            self.ext_by_buf.deinit(a_mem);
        }

        fn nodeToInfo(nd: Node) AliasBindingInfo {
            return .{
                .cmd_index = nd.cmd_index,
                .slot = nd.slot,
                .is_patch = nd.is_patch,
                .patch_id = nd.patch_id,
                .mtl_buf = nd.bind_buf,
                .host_lo = nd.host_lo,
                .host_hi = nd.host_hi,
                .is_write = nd.is_written,
            };
        }

        fn build(
            a_mem: std.mem.Allocator,
            cmds: []const DispatchCmd,
            bindings: []const SlotBinding,
            cap_raw: *anyopaque,
            in_count: usize,
            patches: []const Tensor,
            refuse_distinct_metal_handles: bool,
            out_conflict: *?AliasConflict,
        ) Error!ExternalAliasMap {
            var nodes: std.ArrayListUnmanaged(Node) = .empty;
            defer nodes.deinit(a_mem);

            const bind_cmd = a_mem.alloc(u32, bindings.len) catch return Error.OutOfMemory;
            defer a_mem.free(bind_cmd);
            @memset(bind_cmd, 0);
            for (cmds, 0..) |cmd, ci| {
                const start: usize = cmd.binding_start;
                const end: usize = @min(start + cmd.binding_count, bindings.len);
                for (start..end) |bi| bind_cmd[bi] = @intCast(ci);
            }

            // Nodes `0..in_count-1`: one canonical node per `.patch_tensor` slot.
            nodes.ensureTotalCapacity(a_mem, in_count + bindings.len) catch return Error.OutOfMemory;
            for (0..in_count) |pi| {
                const pb: ?*anyopaque = if (pi < patches.len) blk: {
                    const raw = patches[pi].mtlBuf();
                    break :blk if (raw != null and raw.? != cap_raw) raw else null;
                } else null;
                nodes.appendAssumeCapacity(.{
                    .bind_buf = pb,
                    .is_patch = true,
                    .patch_id = @intCast(pi),
                });
            }

            const bind_node = a_mem.alloc(?usize, bindings.len) catch return Error.OutOfMemory;
            defer a_mem.free(bind_node);
            @memset(bind_node, null);

            const patch_written = a_mem.alloc(bool, in_count) catch return Error.OutOfMemory;
            errdefer a_mem.free(patch_written);
            @memset(patch_written, false);

            var buf_written: std.AutoHashMapUnmanaged(usize, void) = .empty;
            defer buf_written.deinit(a_mem);

            for (bindings, 0..) |b, bi| {
                switch (b.kind) {
                    .patch_tensor => {
                        if (b.patch_id >= in_count) return Error.InvalidShape;
                        if (b.is_write) {
                            patch_written[b.patch_id] = true;
                            nodes.items[b.patch_id].is_written = true;
                            if (nodes.items[b.patch_id].bind_buf) |mb| {
                                buf_written.put(a_mem, @intFromPtr(mb), {}) catch return Error.OutOfMemory;
                            }
                        }
                        const hrange: ?types.HostByteRange = if (b.patch_id < patches.len)
                            try b.patchHostRange(patches[b.patch_id])
                        else
                            null;
                        if (hrange) |hr| {
                            const ni = nodes.items.len;
                            nodes.appendAssumeCapacity(.{
                                .bind_buf = nodes.items[b.patch_id].bind_buf,
                                .host_lo = hr.lo,
                                .host_hi = hr.hi,
                                .is_written = b.is_write,
                                .is_patch = true,
                                .cmd_index = bind_cmd[bi],
                                .slot = b.slot,
                                .patch_id = b.patch_id,
                            });
                            bind_node[bi] = ni;
                        } else {
                            bind_node[bi] = b.patch_id;
                        }
                    },
                    .buffer => {
                        const mb = b.bind_buf orelse continue;
                        if (mb == cap_raw) continue;
                        if (b.is_write) {
                            buf_written.put(a_mem, @intFromPtr(mb), {}) catch return Error.OutOfMemory;
                        }
                        const ni = nodes.items.len;
                        nodes.appendAssumeCapacity(.{
                            .bind_buf = mb,
                            .host_lo = b.host_lo,
                            .host_hi = b.host_hi,
                            .is_written = b.is_write,
                            .is_patch = false,
                            .cmd_index = bind_cmd[bi],
                            .slot = b.slot,
                        });
                        bind_node[bi] = ni;
                    },
                    .inline_bytes => {},
                }
            }

            const n_nodes = nodes.items.len;
            const parent = a_mem.alloc(usize, n_nodes) catch return Error.OutOfMemory;
            defer a_mem.free(parent);
            for (0..n_nodes) |i| parent[i] = i;

            // Union any per-binding patch range nodes back into their canonical patch slot node.
            for (bindings, 0..) |b, bi| {
                if (b.kind == .patch_tensor) {
                    if (bind_node[bi]) |ni| {
                        if (ni != b.patch_id) ufUnion(parent, b.patch_id, ni);
                    }
                }
            }

            // Edge Rule 1 (sole base-handle comparison in the scheduler): same non-null `bind_buf`.
            var buf_rep: std.AutoHashMapUnmanaged(usize, usize) = .empty;
            defer buf_rep.deinit(a_mem);
            for (nodes.items, 0..) |nd, ni| {
                const mb = nd.bind_buf orelse continue;
                const key = @intFromPtr(mb);
                const gop = buf_rep.getOrPut(a_mem, key) catch return Error.OutOfMemory;
                if (gop.found_existing) {
                    ufUnion(parent, gop.value_ptr.*, ni);
                } else {
                    gop.value_ptr.* = ni;
                }
            }

            // Edge Rule 2: overlapping half-open host virtual byte ranges `[host_lo, host_hi)`.
            // Exact O(N log N) sweep-line connected components over sorted intervals, plus
            // Metal dual-handle mutable overlap refusal when `refuse_distinct_metal_handles` is true.
            var ranged: std.ArrayListUnmanaged(usize) = .empty;
            defer ranged.deinit(a_mem);
            for (nodes.items, 0..) |nd, ni| {
                if (nd.host_lo < nd.host_hi) {
                    ranged.append(a_mem, ni) catch return Error.OutOfMemory;
                }
            }
            if (ranged.items.len > 1) {
                const RangeSort = struct {
                    items: []const Node,
                    pub fn lessThan(ctx: @This(), lhs: usize, rhs: usize) bool {
                        const a = ctx.items[lhs];
                        const b = ctx.items[rhs];
                        if (a.host_lo != b.host_lo) return a.host_lo < b.host_lo;
                        return a.host_hi < b.host_hi;
                    }
                };
                std.mem.sort(usize, ranged.items, RangeSort{ .items = nodes.items }, RangeSort.lessThan);

                var active_rep: usize = ranged.items[0];
                var active_max_hi: usize = nodes.items[active_rep].host_hi;
                var active_list: std.ArrayListUnmanaged(usize) = .empty;
                defer active_list.deinit(a_mem);
                if (refuse_distinct_metal_handles) {
                    active_list.append(a_mem, ranged.items[0]) catch return Error.OutOfMemory;
                }

                for (ranged.items[1..]) |ni| {
                    const nd = nodes.items[ni];
                    if (refuse_distinct_metal_handles) {
                        var keep: usize = 0;
                        for (active_list.items) |prev_ni| {
                            const prev = nodes.items[prev_ni];
                            if (prev.host_hi <= nd.host_lo) continue;
                            active_list.items[keep] = prev_ni;
                            keep += 1;
                            if (prev.bind_buf != null and nd.bind_buf != null and prev.bind_buf.? != nd.bind_buf.?) {
                                const either_written = prev.is_written or nd.is_written or
                                    buf_written.contains(@intFromPtr(prev.bind_buf.?)) or
                                    buf_written.contains(@intFromPtr(nd.bind_buf.?));
                                if (either_written) {
                                    out_conflict.* = .{
                                        .a = nodeToInfo(prev),
                                        .b = nodeToInfo(nd),
                                    };
                                    std.log.warn(
                                        "quicksilver: ReplayGraph refused Metal dual-handle mutable host-range alias: cmd={d} slot={d} buf={*} [{x}..{x}) write={} vs cmd={d} slot={d} buf={*} [{x}..{x}) write={}",
                                        .{
                                            prev.cmd_index, prev.slot, prev.bind_buf.?, prev.host_lo, prev.host_hi, prev.is_written,
                                            nd.cmd_index,   nd.slot,   nd.bind_buf.?,   nd.host_lo,   nd.host_hi,   nd.is_written,
                                        },
                                    );
                                    return Error.UnsupportedOperation;
                                }
                            }
                        }
                        active_list.items.len = keep;
                        active_list.append(a_mem, ni) catch return Error.OutOfMemory;
                    }
                    if (nd.host_lo < active_max_hi) {
                        ufUnion(parent, active_rep, ni);
                        if (nd.host_hi > active_max_hi) {
                            active_max_hi = nd.host_hi;
                            active_rep = ni;
                        }
                    } else {
                        active_rep = ni;
                        active_max_hi = nd.host_hi;
                    }
                }
            }

            // Propagate component activity (`has_write_or_patch`) so pure read-only external weights
            // keep zero barriers while every mutable or patch-connected component gets a resource ID.
            const comp_active = a_mem.alloc(bool, n_nodes) catch return Error.OutOfMemory;
            defer a_mem.free(comp_active);
            @memset(comp_active, false);
            for (nodes.items, 0..) |nd, ni| {
                if (nd.is_written or nd.is_patch) {
                    comp_active[ufFind(parent, ni)] = true;
                }
            }

            const comp_to_res = a_mem.alloc(?usize, n_nodes) catch return Error.OutOfMemory;
            defer a_mem.free(comp_to_res);
            @memset(comp_to_res, null);
            var n_active_classes: usize = 0;
            for (0..n_nodes) |i| {
                if (comp_active[i] and ufFind(parent, i) == i) {
                    comp_to_res[i] = n_active_classes;
                    n_active_classes += 1;
                }
            }

            const binding_res = a_mem.alloc(?usize, bindings.len) catch return Error.OutOfMemory;
            errdefer a_mem.free(binding_res);
            for (0..bindings.len) |bi| {
                if (bind_node[bi]) |ni| {
                    binding_res[bi] = comp_to_res[ufFind(parent, ni)];
                } else {
                    binding_res[bi] = null;
                }
            }

            const patch_class = a_mem.alloc(usize, in_count) catch return Error.OutOfMemory;
            errdefer a_mem.free(patch_class);
            for (0..in_count) |pi| {
                patch_class[pi] = ufFind(parent, pi);
            }

            // Record ALL deduplicated external `.buffer` entries ALWAYS (even when `in_count == 0`
            // and including read-only weights) because post-schedule output patch slots count as
            // written and arrive after scheduling. Indexed for O(log N) lookup in `checkLive`.
            var any_patch_written = false;
            for (patch_written) |pw| {
                if (pw) {
                    any_patch_written = true;
                    break;
                }
            }
            var ext_ranged: std.ArrayListUnmanaged(ScheduledExtEntry) = .empty;
            errdefer ext_ranged.deinit(a_mem);
            var ext_prefix_max_hi: std.ArrayListUnmanaged(usize) = .empty;
            errdefer ext_prefix_max_hi.deinit(a_mem);
            var ext_by_buf: std.ArrayListUnmanaged(ScheduledExtBuf) = .empty;
            errdefer ext_by_buf.deinit(a_mem);
            var any_ext_written = false;
            {
                const ExtRangeKey = struct { buf: usize, lo: usize, hi: usize };
                var ranged_seen: std.AutoHashMapUnmanaged(ExtRangeKey, usize) = .empty;
                defer ranged_seen.deinit(a_mem);
                var buf_seen: std.AutoHashMapUnmanaged(usize, usize) = .empty;
                defer buf_seen.deinit(a_mem);

                for (bindings, 0..) |b, bi| {
                    if (b.kind != .buffer) continue;
                    const mb = b.bind_buf orelse continue;
                    if (mb == cap_raw) continue;
                    const ni = bind_node[bi] orelse continue;
                    const cls = ufFind(parent, ni);
                    if (b.is_write) any_ext_written = true;

                    const buf_addr = @intFromPtr(mb);
                    const bgop = buf_seen.getOrPut(a_mem, buf_addr) catch return Error.OutOfMemory;
                    if (bgop.found_existing) {
                        if (b.is_write) ext_by_buf.items[bgop.value_ptr.*].is_written = true;
                    } else {
                        bgop.value_ptr.* = ext_by_buf.items.len;
                        ext_by_buf.append(a_mem, .{
                            .bind_buf = mb,
                            .class_id = cls,
                            .is_written = b.is_write,
                        }) catch return Error.OutOfMemory;
                    }

                    if (b.host_lo < b.host_hi) {
                        const rkey: ExtRangeKey = .{ .buf = buf_addr, .lo = b.host_lo, .hi = b.host_hi };
                        const rgop = ranged_seen.getOrPut(a_mem, rkey) catch return Error.OutOfMemory;
                        if (rgop.found_existing) {
                            if (b.is_write) ext_ranged.items[rgop.value_ptr.*].is_written = true;
                        } else {
                            rgop.value_ptr.* = ext_ranged.items.len;
                            ext_ranged.append(a_mem, .{
                                .bind_buf = mb,
                                .host_lo = b.host_lo,
                                .host_hi = b.host_hi,
                                .class_id = cls,
                                .is_written = b.is_write,
                            }) catch return Error.OutOfMemory;
                        }
                    }
                }

                const BufSort = struct {
                    pub fn lessThan(_: void, lhs: ScheduledExtBuf, rhs: ScheduledExtBuf) bool {
                        return @intFromPtr(lhs.bind_buf) < @intFromPtr(rhs.bind_buf);
                    }
                };
                std.mem.sort(ScheduledExtBuf, ext_by_buf.items, {}, BufSort.lessThan);

                const ExtRangeSort = struct {
                    pub fn lessThan(_: void, lhs: ScheduledExtEntry, rhs: ScheduledExtEntry) bool {
                        if (lhs.host_lo != rhs.host_lo) return lhs.host_lo < rhs.host_lo;
                        return lhs.host_hi < rhs.host_hi;
                    }
                };
                std.mem.sort(ScheduledExtEntry, ext_ranged.items, {}, ExtRangeSort.lessThan);

                ext_prefix_max_hi.ensureTotalCapacity(a_mem, ext_ranged.items.len) catch return Error.OutOfMemory;
                var run_max: usize = 0;
                for (ext_ranged.items) |e| {
                    if (e.host_hi > run_max) run_max = e.host_hi;
                    ext_prefix_max_hi.appendAssumeCapacity(run_max);
                }
            }

            return .{
                .binding_res = binding_res,
                .n_active_classes = n_active_classes,
                .patch_class = patch_class,
                .patch_written = patch_written,
                .ext_ranged = ext_ranged,
                .ext_prefix_max_hi = ext_prefix_max_hi,
                .ext_by_buf = ext_by_buf,
                .any_patch_written = any_patch_written,
                .any_ext_written = any_ext_written,
            };
        }
    };

    fn replayVerifiedCustomCmd(
        _: *const ReplayGraph,
        st: *const SealedState,
        enc: *Encoder,
        cmd: DispatchCmd,
        patch_tensors: []const Tensor,
    ) Error!void {
        const ws = cmd.pso.written_slots orelse return Error.UnsupportedOperation;
        const start = cmd.binding_start;
        const end = start + cmd.binding_count;

        var vbinds: [types.MAX_METAL_BUFFERS]verify_readonly.VerifyBinding = undefined;
        var n_vbinds: usize = 0;

        for (st.bindings.items[start..end]) |b| {
            if (b.slot >= types.MAX_METAL_BUFFERS) return Error.BufferSlotOverflow;
            const reflected_write = (ws & (@as(u32, 1) << @as(u5, @intCast(b.slot)))) != 0;
            const eff_write = b.is_write or reflected_write;
            const nm: []const u8 = if (b.verify_name_len > 0)
                st.bytes_pool.items[b.verify_name_off .. b.verify_name_off + b.verify_name_len]
            else
                "";

            switch (b.kind) {
                .inline_bytes => {
                    if (reflected_write) return Error.UnsupportedOperation;
                },
                .buffer => {
                    const mb = b.bind_buf.?;
                    const span_len: usize = if (b.span_len > 0)
                        b.span_len
                    else if (eff_write)
                        verify_readonly.metalBufferLenForVerify(mb) -| b.offset_or_len
                    else
                        0;
                    vbinds[n_vbinds] = .{
                        .mtl_buf = mb,
                        .span_start = b.offset_or_len -| b.span_back,
                        .span_end = b.offset_or_len +| (span_len -| b.span_back),
                        .is_write = eff_write,
                        .slot = b.slot,
                        .name = nm,
                    };
                    n_vbinds += 1;
                },
                .patch_tensor => {
                    if (b.patch_id >= patch_tensors.len) return Error.InvalidShape;
                    const base_pt = patch_tensors[b.patch_id];
                    const pt = try base_pt.advanceForReplay(b.offset_or_len, b.span_len);
                    if (pt.mtlBuf()) |mb| {
                        const off = pt.byteOffset();
                        const span_back: usize = if (b.span_len > 0)
                            b.span_back
                        else if (base_pt.relativeByteSpan()) |rs|
                            rs.back
                        else
                            0;
                        const span_len: usize = if (b.span_len > 0)
                            b.span_len
                        else if (base_pt.relativeByteSpan()) |rs|
                            rs.len
                        else
                            base_pt.nbytes();
                        vbinds[n_vbinds] = .{
                            .mtl_buf = mb,
                            .span_start = off -| span_back,
                            .span_end = off +| (span_len -| span_back),
                            .is_write = eff_write,
                            .slot = b.slot,
                            .name = nm,
                        };
                        n_vbinds += 1;
                    } else if (reflected_write) {
                        return Error.UnsupportedOperation;
                    }
                },
            }
        }

        const vctx = try enc.verifyFlushQueueForCustom();
        var reopened = false;
        errdefer if (!reopened) enc.verifyReopenAfterCustom(vctx.queue_raw) catch {};

        var before_hashes: [types.MAX_METAL_BUFFERS]u64 = undefined;
        try verify_readonly.snapshotReadOnlyHashes(vctx.queue_raw, vbinds[0..n_vbinds], &before_hashes);

        device.Stream.flushResidencyForVerify(enc.vt, vctx.queue_raw);
        var iso_cb = try encoder.CommandBuffer.beginIsolatedForVerify(enc.vt, vctx.queue_raw, vctx.hold_ctx);
        defer iso_cb.release();
        var iso_enc = try iso_cb.beginCompute();
        try iso_enc.bindPipeline(cmd.ticket, cmd.pso);
        if (cmd.tgmem_len > 0) {
            try iso_enc.setThreadgroupMemory(cmd.tgmem_len, cmd.tgmem_idx);
        }
        for (st.bindings.items[start..end]) |b| {
            switch (b.kind) {
                .buffer => try iso_enc.setBufferFromReplay(b.bind_buf.?, b.offset_or_len, b.slot),
                .inline_bytes => {
                    const slice = st.bytes_pool.items[b.bytes_pool_off .. b.bytes_pool_off + b.offset_or_len];
                    try iso_enc.setBytes(slice.ptr, slice.len, b.slot);
                },
                .patch_tensor => {
                    const pt = try patch_tensors[b.patch_id].advanceForReplay(b.offset_or_len, b.span_len);
                    if (pt.mtlBuf()) |mb| {
                        try iso_enc.setBufferFromReplay(mb, pt.byteOffset(), b.slot);
                    } else if (pt.inlineBytes()) |ib| {
                        try iso_enc.setBytes(ib.ptr, ib.len, b.slot);
                    } else {
                        return Error.InvalidShape;
                    }
                },
            }
        }
        if (cmd.use_threadgroups) {
            try iso_enc.launchThreadgroups(cmd.ticket, cmd.grid, cmd.tg);
        } else {
            try iso_enc.launchThreads(cmd.ticket, cmd.grid, cmd.tg);
        }
        iso_enc.end();
        _ = try iso_cb.commitAndWait();
        enc.dispatch_count += 1;

        try verify_readonly.checkReadOnlyHashes(vctx.queue_raw, cmd.pso.verify_name, vbinds[0..n_vbinds], &before_hashes);
        try enc.verifyReopenAfterCustom(vctx.queue_raw);
        reopened = true;
    }

    /// Optimal deterministic BFS level-order concurrent scheduler with exact RAW/WAW/WAR barriers.
    /// - `cap_raw` arena allocations use recorded read (`!b.is_write`) vs write (`b.is_write`) edges.
    /// - External `.buffer` bindings and dynamic `.patch_tensor` slots (`0..in_count-1`) are unified
    ///   through one single owner (`ExternalAliasMap`) on both base `mtl_buf` handle AND overlapping
    ///   half-open host virtual byte ranges `[host_lo, host_hi)` (`#1022`).
    /// - Static model weights / `const_arena` / `inline_bytes` with no overlapping writer stay
    ///   immutable read-only (zero barriers).
    /// Stably reorders `self.cmds` by wave level, sets `barrier_before` ONLY on wave transitions,
    /// and returns `cmd_waves` (allocated with `self.allocator`) + `n_waves` for arena compaction.
    pub fn scheduleConcurrentGraph(
        self: *ReplayGraph,
        allocs: []const ArenaAlloc,
        cap_raw: *anyopaque,
        in_count: usize,
        enable_concurrent: bool,
    ) Error!ScheduleResult {
        return self.scheduleConcurrentGraphImpl(allocs, cap_raw, in_count, &.{}, enable_concurrent);
    }

    pub fn scheduleConcurrentGraphWithPatches(
        self: *ReplayGraph,
        allocs: []const ArenaAlloc,
        cap_raw: *anyopaque,
        patches: []const Tensor,
        enable_concurrent: bool,
    ) Error!ScheduleResult {
        return self.scheduleConcurrentGraphImpl(allocs, cap_raw, patches.len, patches, enable_concurrent);
    }

    fn saveAliasContract(st: *SealedState, a_mem: std.mem.Allocator, alias_map: *const ExternalAliasMap) Error!void {
        st.sched_patch_class.appendSlice(a_mem, alias_map.patch_class) catch return Error.OutOfMemory;
        st.sched_patch_written.appendSlice(a_mem, alias_map.patch_written) catch return Error.OutOfMemory;
        st.sched_ext_ranged.appendSlice(a_mem, alias_map.ext_ranged.items) catch return Error.OutOfMemory;
        st.sched_ext_prefix_max_hi.appendSlice(a_mem, alias_map.ext_prefix_max_hi.items) catch return Error.OutOfMemory;
        st.sched_ext_by_buf.appendSlice(a_mem, alias_map.ext_by_buf.items) catch return Error.OutOfMemory;
        st.sched_any_patch_written = alias_map.any_patch_written;
        st.sched_any_ext_written = alias_map.any_ext_written;
        st.sched_alias_active = true;
    }

    fn scheduleConcurrentGraphImpl(
        self: *ReplayGraph,
        allocs: []const ArenaAlloc,
        cap_raw: *anyopaque,
        in_count: usize,
        patches: []const Tensor,
        enable_concurrent: bool,
    ) Error!ScheduleResult {
        const a_mem = self.allocator;
        self.last_alias_conflict = null;
        const st = self.stateMut() orelse {
            const empty_waves = a_mem.alloc(u32, 0) catch return Error.OutOfMemory;
            return .{ .cmd_waves = empty_waves, .n_waves = 0 };
        };
        st.baked_valid = false;
        st.sched_alias_active = false;
        st.sched_any_patch_written = false;
        st.sched_any_ext_written = false;
        st.sched_patch_class.clearRetainingCapacity();
        st.sched_patch_written.clearRetainingCapacity();
        st.sched_ext_ranged.clearRetainingCapacity();
        st.sched_ext_prefix_max_hi.clearRetainingCapacity();
        st.sched_ext_by_buf.clearRetainingCapacity();

        const n_cmds = st.cmds.items.len;
        const cmd_waves = a_mem.alloc(u32, n_cmds) catch return Error.OutOfMemory;
        errdefer a_mem.free(cmd_waves);
        if (n_cmds == 0) return .{ .cmd_waves = cmd_waves, .n_waves = 0 };

        const is_metal = blk: {
            for (st.cmds.items) |cmd| {
                if (cmd.pso.vt.kind == .metal) break :blk true;
            }
            break :blk false;
        };

        // Run single-owner `ExternalAliasMap` before the `!enable_concurrent` branch too so Metal
        // dual-handle mutable host-range aliasing is refused even for serial/every-cmd schedules
        // (probe B proved `MTLDispatchTypeSerial` + barriers still reads stale data across 2 handles).
        var alias_map = try ExternalAliasMap.build(
            a_mem,
            st.cmds.items,
            st.bindings.items,
            cap_raw,
            in_count,
            patches,
            is_metal,
            &self.last_alias_conflict,
        );
        defer alias_map.deinit(a_mem);

        if (!enable_concurrent) {
            try saveAliasContract(st, a_mem, &alias_map);
            for (0..n_cmds) |ci| {
                cmd_waves[ci] = @intCast(ci);
                st.cmds.items[ci].barrier_before = (ci > 0);
            }
            return .{ .cmd_waves = cmd_waves, .n_waves = @intCast(n_cmds) };
        }

        const n_res = allocs.len + alias_map.n_active_classes;
        const last_write_lvl = a_mem.alloc(i32, n_res) catch return Error.OutOfMemory;
        defer a_mem.free(last_write_lvl);
        @memset(last_write_lvl, -1);

        const max_read_lvl = a_mem.alloc(i32, n_res) catch return Error.OutOfMemory;
        defer a_mem.free(max_read_lvl);
        @memset(max_read_lvl, -1);

        const orig_lvl = a_mem.alloc(i32, n_cmds) catch return Error.OutOfMemory;
        defer a_mem.free(orig_lvl);

        var max_lvl_so_far: i32 = -1;
        for (st.cmds.items, 0..) |cmd, ci| {
            var lvl: i32 = 0;
            if (cmd.barrier_before and max_lvl_so_far >= 0) {
                lvl = @max(lvl, max_lvl_so_far + 1);
            }
            const start = cmd.binding_start;
            const end = start + cmd.binding_count;
            for (st.bindings.items[start..end], start..) |b, bi| {
                const res_id: usize = if (b.kind == .buffer and b.bind_buf == cap_raw)
                    findArenaAlloc(allocs, b.offset_or_len) orelse return Error.InvalidShape
                else if (alias_map.binding_res[bi]) |ext_cls|
                    allocs.len + ext_cls
                else
                    continue;
                if (b.is_write) {
                    if (last_write_lvl[res_id] >= 0) lvl = @max(lvl, last_write_lvl[res_id] + 1);
                    if (max_read_lvl[res_id] >= 0) lvl = @max(lvl, max_read_lvl[res_id] + 1);
                } else {
                    if (last_write_lvl[res_id] >= 0) lvl = @max(lvl, last_write_lvl[res_id] + 1);
                }
            }
            orig_lvl[ci] = lvl;
            if (lvl > max_lvl_so_far) max_lvl_so_far = lvl;
            for (st.bindings.items[start..end], start..) |b, bi| {
                const res_id: usize = if (b.kind == .buffer and b.bind_buf == cap_raw)
                    findArenaAlloc(allocs, b.offset_or_len) orelse return Error.InvalidShape
                else if (alias_map.binding_res[bi]) |ext_cls|
                    allocs.len + ext_cls
                else
                    continue;
                if (b.is_write) {
                    if (lvl > last_write_lvl[res_id]) last_write_lvl[res_id] = lvl;
                } else {
                    if (lvl > max_read_lvl[res_id]) max_read_lvl[res_id] = lvl;
                }
            }
        }

        // Persist the scheduled alias contract ALWAYS (even for `in_count == 0`) so `checkLive` /
        // `replayWithMode` validates post-schedule output patch slots against all external bindings.
        try saveAliasContract(st, a_mem, &alias_map);

        // Stably sort commands by `(orig_lvl[idx], idx)` (BFS level order, 100% deterministic).
        const perm = a_mem.alloc(usize, n_cmds) catch return Error.OutOfMemory;
        defer a_mem.free(perm);
        for (0..n_cmds) |i| perm[i] = i;
        const PermSort = struct {
            lvls: []const i32,
            pub fn lessThan(ctx: @This(), lhs: usize, rhs: usize) bool {
                if (ctx.lvls[lhs] != ctx.lvls[rhs]) return ctx.lvls[lhs] < ctx.lvls[rhs];
                return lhs < rhs;
            }
        };
        std.mem.sort(usize, perm, PermSort{ .lvls = orig_lvl }, PermSort.lessThan);

        const sorted_cmds = a_mem.alloc(DispatchCmd, n_cmds) catch return Error.OutOfMemory;
        defer a_mem.free(sorted_cmds);
        var max_wave: u32 = 0;
        for (perm, 0..) |orig_i, k| {
            var c = st.cmds.items[orig_i];
            const w: u32 = @intCast(orig_lvl[orig_i]);
            c.barrier_before = (k > 0 and orig_lvl[orig_i] > orig_lvl[perm[k - 1]]);
            sorted_cmds[k] = c;
            cmd_waves[k] = w;
            if (w > max_wave) max_wave = w;
        }
        @memcpy(st.cmds.items, sorted_cmds);
        return .{ .cmd_waves = cmd_waves, .n_waves = max_wave + 1 };
    }

    /// Wave-aware first-fit buffer compaction onto a tight resident `target_arena`.
    /// Computes exact `[first_wave, last_wave]` liveness intervals for every `cap_raw` allocation,
    /// packs non-overlapping intervals onto 256-byte-aligned offsets in `target_arena`, and remaps
    /// every matching `ReplayGraph` binding and `out_specs` entry. Returns compacted high-water bytes.
    pub fn compactGraphArena(
        self: *ReplayGraph,
        out_specs: []Tensor,
        allocs: []ArenaAlloc,
        cmd_waves: []const u32,
        cap_raw: *anyopaque,
        target_arena: *Arena,
    ) Error!usize {
        const st_opt = self.stateMut();
        const cmds_items: []const DispatchCmd = if (st_opt) |st| st.cmds.items else &.{};
        const binds_items: []SlotBinding = if (st_opt) |st| st.bindings.items else &.{};
        if (cmd_waves.len < cmds_items.len) return Error.InvalidShape;
        const a_mem = self.allocator;
        // 1. Compute exact [first_wave, last_wave] liveness interval for every allocation in `cap_raw`.
        for (cmds_items, 0..) |cmd, ci| {
            const w_u32: u32 = cmd_waves[ci];
            const start = cmd.binding_start;
            const end = start + cmd.binding_count;
            for (binds_items[start..end]) |b| {
                if (b.kind == .buffer and b.bind_buf == cap_raw) {
                    const ai = findArenaAlloc(allocs, b.offset_or_len) orelse return Error.InvalidShape;
                    allocs[ai].used = true;
                    if (w_u32 < allocs[ai].first_cmd) allocs[ai].first_cmd = w_u32;
                    if (w_u32 > allocs[ai].last_cmd) allocs[ai].last_cmd = w_u32;
                }
            }
        }
        for (out_specs) |os| {
            if (os.patchId() == null and os.mtlBuf() == cap_raw) {
                const ai = findArenaAlloc(allocs, os.byteOffset()) orelse return Error.InvalidShape;
                allocs[ai].used = true;
                if (allocs[ai].first_cmd == std.math.maxInt(u32)) allocs[ai].first_cmd = 0;
                allocs[ai].last_cmd = std.math.maxInt(u32);
            }
        }

        // 2. Sort used allocation indices by (first_cmd, old_off) for greedy first-fit interval packing.
        var order: std.ArrayListUnmanaged(usize) = .empty;
        defer order.deinit(a_mem);
        for (allocs, 0..) |al, i| {
            if (al.used) order.append(a_mem, i) catch return Error.OutOfMemory;
        }
        const SortCtx = struct {
            items: []const ArenaAlloc,
            pub fn lessThan(ctx: @This(), lhs: usize, rhs: usize) bool {
                const la = ctx.items[lhs];
                const rb = ctx.items[rhs];
                if (la.first_cmd != rb.first_cmd) return la.first_cmd < rb.first_cmd;
                return la.old_off < rb.old_off;
            }
        };
        std.mem.sort(usize, order.items, SortCtx{ .items = allocs }, SortCtx.lessThan);

        const LiveBlock = struct {
            start: usize,
            end: usize,
            last_cmd: u32,
        };
        var active: std.ArrayListUnmanaged(LiveBlock) = .empty;
        defer active.deinit(a_mem);

        const target_cap = target_arena.capacity();
        var compacted_hw: usize = 0;
        for (order.items) |ai| {
            const cur = &allocs[ai];
            // Expire any block strictly dead BEFORE `cur.first_cmd` (strict `<` prevents aliasing
            // an input and output of the same wave/dispatch).
            var w_idx: usize = 0;
            for (active.items) |blk| {
                if (blk.last_cmd >= cur.first_cmd) {
                    active.items[w_idx] = blk;
                    w_idx += 1;
                }
            }
            active.items.len = w_idx;

            // Find lowest 256-byte-aligned gap `[cand, cand + cur.size)` (active is kept sorted by `start`).
            var cand: usize = 0;
            var insert_pos: usize = active.items.len;
            for (active.items, 0..) |blk, bi| {
                const check_end = std.math.add(usize, cand, cur.size) catch return Error.ArenaOutOfMemory;
                if (check_end <= blk.start) {
                    insert_pos = bi;
                    break;
                }
                if (blk.end > cand) {
                    cand = types.alignUp(blk.end, arena_mod.ARENA_ALIGN);
                }
            }
            const cand_end = std.math.add(usize, cand, cur.size) catch return Error.ArenaOutOfMemory;
            if (cand_end > target_cap) return Error.ArenaOutOfMemory;
            cur.new_off = cand;
            if (cand_end > compacted_hw) compacted_hw = cand_end;
            active.insert(a_mem, insert_pos, .{
                .start = cand,
                .end = cand_end,
                .last_cmd = cur.last_cmd,
            }) catch return Error.OutOfMemory;
        }

        // 3. Remap every ReplayGraph binding + out_spec from `cap_raw` -> `target_arena.buf.raw`.
        if (st_opt) |st| st.baked_valid = false;
        const dst_raw = target_arena.buf.raw;
        const dst_ptr = target_arena.buf.ptr;
        for (binds_items) |*b| {
            if (b.kind == .buffer and b.bind_buf == cap_raw) {
                const ai = findArenaAlloc(allocs, b.offset_or_len) orelse return Error.InvalidShape;
                const al = allocs[ai];
                b.relocate(
                    .{ .raw = cap_raw, .host_ptr = null, .off = al.old_off },
                    .{ .raw = dst_raw, .host_ptr = if (dst_ptr) |p| p + al.new_off else null, .off = al.new_off },
                );
            }
        }
        for (out_specs) |*os| {
            if (os.patchId() == null and os.mtlBuf() == cap_raw) {
                const ai = findArenaAlloc(allocs, os.byteOffset()) orelse return Error.InvalidShape;
                const delta = os.byteOffset() - allocs[ai].old_off;
                const new_off = std.math.add(usize, allocs[ai].new_off, delta) catch return Error.InvalidShape;
                os.* = try os.rebindBuffer(dst_raw, dst_ptr, new_off, os.owner);
            }
        }
        return compacted_hw;
    }
};
