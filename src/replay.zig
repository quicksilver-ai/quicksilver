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
const device = @import("device.zig");
const encoder = @import("encoder.zig");
const custom_kernel = @import("custom_kernel.zig");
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
    mtl_buf: ?*anyopaque = null,
    offset_or_len: usize = 0,
    bytes_pool_off: u32 = 0,
    patch_id: u16 = 0,
    /// Optional half-open host virtual byte span `[host_lo, host_hi)` (`host_lo < host_hi`)
    /// recorded from `Tensor.hostByteSpan()`. Enables single-owner overlap scheduling across
    /// distinct GPU buffer handles (e.g. `WrapCache` page-span keys or one-shot host wraps)
    /// that alias overlapping slices of the same host allocation (`#1022`).
    host_lo: usize = 0,
    host_hi: usize = 0,
    verify_span_bytes: usize = 0,
    verify_name_off: u32 = 0,
    verify_name_len: u16 = 0,
};

/// Single-owner alias record saved by `scheduleConcurrentGraphWithPatchBufs` so
/// `hasUnmodeledPatchAlias` / `replayWithMode` can refuse live `patch_tensors` whose runtime
/// handle or host-range aliasing violates the capture-time schedule (`#1022`).
const ScheduledExtEntry = struct {
    mtl_buf: *anyopaque,
    host_lo: usize = 0,
    host_hi: usize = 0,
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

pub const DispatchCmd = struct {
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

pub const ReplayGraph = struct {
    allocator: std.mem.Allocator,
    cmds: std.ArrayListUnmanaged(DispatchCmd) = .empty,
    bindings: std.ArrayListUnmanaged(SlotBinding) = .empty,
    bytes_pool: std.ArrayListUnmanaged(u8) = .empty,
    baked_cmds: std.ArrayListUnmanaged(hal.ReplayCmd) = .empty,
    baked_binds: std.ArrayListUnmanaged(hal.ReplayBind) = .empty,
    baked_vt: ?*const hal.VTable = null,
    baked_last_max_tg: u32 = 1024,
    baked_valid: bool = false,
    /// Single-owner alias contract recorded by `scheduleConcurrentGraphWithPatchBufs` so
    /// `replayWithMode` fails closed if live `patch_tensors` introduce unmodeled handle/host-range
    /// aliasing or Metal dual-handle mutable host-range aliasing (`#1022`).
    sched_alias_active: bool = false,
    sched_any_patch_written: bool = false,
    sched_any_ext_written: bool = false,
    sched_patch_class: std.ArrayListUnmanaged(usize) = .empty,
    sched_patch_written: std.ArrayListUnmanaged(bool) = .empty,
    sched_ext_entries: std.ArrayListUnmanaged(ScheduledExtEntry) = .empty,
    /// Populated when `scheduleConcurrentGraphWithPatchBufs` refuses a Metal dual-handle mutable
    /// host-range alias (`Error.UnsupportedOperation`), naming both conflicting bindings.
    last_alias_conflict: ?AliasConflict = null,

    pub fn init(allocator: std.mem.Allocator) ReplayGraph {
        return .{ .allocator = allocator };
    }

    pub fn deinit(self: *ReplayGraph) void {
        self.cmds.deinit(self.allocator);
        self.bindings.deinit(self.allocator);
        self.bytes_pool.deinit(self.allocator);
        self.baked_cmds.deinit(self.allocator);
        self.baked_binds.deinit(self.allocator);
        self.sched_patch_class.deinit(self.allocator);
        self.sched_patch_written.deinit(self.allocator);
        self.sched_ext_entries.deinit(self.allocator);
    }

    pub fn clear(self: *ReplayGraph) void {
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
        self.sched_ext_entries.clearRetainingCapacity();
        self.last_alias_conflict = null;
    }

    /// Pre-bake flat C-ABI command & binding tables for single-call `VTable.encReplayBatch`
    /// replay (zero per-dispatch FFI crossings and cached Objective-C IMP calls on Metal).
    pub fn bakeReplayBatch(self: *ReplayGraph) Error!void {
        self.baked_valid = false;
        self.baked_cmds.clearRetainingCapacity();
        self.baked_binds.clearRetainingCapacity();
        self.baked_vt = null;
        if (self.cmds.items.len == 0) return;
        if (self.cmds.items.len > std.math.maxInt(u32) or self.bindings.items.len > std.math.maxInt(u32)) return;

        const vt = self.cmds.items[0].pso.vt;
        if (vt.encReplayBatch == null) return;

        self.baked_cmds.ensureTotalCapacity(self.allocator, self.cmds.items.len) catch return Error.OutOfMemory;
        self.baked_binds.ensureTotalCapacity(self.allocator, self.bindings.items.len) catch return Error.OutOfMemory;

        for (self.cmds.items) |cmd| {
            if (cmd.pso.vt != vt) return;
            if (@as(u64, cmd.binding_start) + @as(u64, cmd.binding_count) > self.bindings.items.len) return;
            if (cmd.grid[0] == 0 or cmd.grid[1] == 0 or cmd.grid[2] == 0) return;
            const tg: [3]u32 = if (cmd.use_threadgroups)
                cmd.tg
            else
                .{ @min(cmd.tg[0], cmd.grid[0]), @min(cmd.tg[1], cmd.grid[1]), @min(cmd.tg[2], cmd.grid[2]) };
            const tg_total: u64 = @as(u64, tg[0]) *| @as(u64, tg[1]) *| @as(u64, tg[2]);
            if (tg_total == 0 or tg_total > cmd.pso.max_tg_threads) return;
            self.baked_cmds.appendAssumeCapacity(.{
                .pso = cmd.pso.raw,
                .binding_start = cmd.binding_start,
                .binding_count = cmd.binding_count,
                .barrier_before = if (cmd.barrier_before) 1 else 0,
                .use_threadgroups = if (cmd.use_threadgroups) 1 else 0,
                .grid = cmd.grid,
                .tg = tg,
                .tgmem_len = cmd.tgmem_len,
                .tgmem_idx = cmd.tgmem_idx,
            });
        }
        for (self.bindings.items) |b| {
            if (b.slot >= types.MAX_METAL_BUFFERS) return;
            if (b.kind == .buffer and b.mtl_buf == null) return;
            if (b.kind == .inline_bytes) {
                if (b.offset_or_len == 0 or b.offset_or_len > types.MAX_INLINE_BYTES) return;
                if (@as(usize, b.bytes_pool_off) > self.bytes_pool.items.len or
                    b.offset_or_len > self.bytes_pool.items.len - @as(usize, b.bytes_pool_off)) return;
            }
            self.baked_binds.appendAssumeCapacity(.{
                .mtl_buf = b.mtl_buf,
                .offset_or_len = b.offset_or_len,
                .bytes_pool_off = b.bytes_pool_off,
                .patch_id = b.patch_id,
                .slot = b.slot,
                .kind = @intFromEnum(b.kind),
            });
        }
        self.baked_vt = vt;
        self.baked_last_max_tg = self.cmds.items[self.cmds.items.len - 1].pso.max_tg_threads;
        self.baked_valid = true;
    }

    pub fn cmdCount(self: ReplayGraph) usize {
        return self.cmds.items.len;
    }

    pub const CmdBuilder = struct {
        graph: *ReplayGraph,
        binding_start: u32,
        binding_count: u8 = 0,
        tgmem_len: usize = 0,
        tgmem_idx: u32 = 0,

        pub fn bindBuffer(self: *CmdBuilder, slot: u8, buf_handle: *anyopaque, offset: usize) Error!void {
            return self.bindBufferWithHostRange(slot, buf_handle, offset, 0, 0);
        }

        pub fn bindBufferWithHostRange(
            self: *CmdBuilder,
            slot: u8,
            buf_handle: *anyopaque,
            offset: usize,
            host_lo: usize,
            host_hi: usize,
        ) Error!void {
            if (slot >= types.MAX_METAL_BUFFERS) return Error.BufferSlotOverflow;
            if (self.binding_count == std.math.maxInt(u8)) return Error.BufferSlotOverflow;
            self.graph.bindings.append(self.graph.allocator, .{
                .slot = slot,
                .kind = .buffer,
                .mtl_buf = buf_handle,
                .offset_or_len = offset,
                .host_lo = host_lo,
                .host_hi = host_hi,
            }) catch return Error.OutOfMemory;
            self.binding_count += 1;
        }

        pub fn bindBytes(self: *CmdBuilder, slot: u8, data: []const u8) Error!void {
            if (slot >= types.MAX_METAL_BUFFERS) return Error.BufferSlotOverflow;
            if (self.binding_count == std.math.maxInt(u8)) return Error.BufferSlotOverflow;
            if (data.len == 0 or data.len > types.MAX_INLINE_BYTES) return Error.InvalidShape;
            const pool_off: u32 = @intCast(self.graph.bytes_pool.items.len);
            self.graph.bytes_pool.appendSlice(self.graph.allocator, data) catch return Error.OutOfMemory;
            self.graph.bindings.append(self.graph.allocator, .{
                .slot = slot,
                .kind = .inline_bytes,
                .offset_or_len = data.len,
                .bytes_pool_off = pool_off,
            }) catch return Error.OutOfMemory;
            self.binding_count += 1;
        }

        pub fn bindTensor(self: *CmdBuilder, slot: u8, t: Tensor) Error!void {
            if (t.mtl_buf) |b| {
                const hrange = t.hostByteSpan();
                return self.bindBufferWithHostRange(
                    slot,
                    b,
                    t.byte_offset,
                    if (hrange) |hr| hr.lo else 0,
                    if (hrange) |hr| hr.hi else 0,
                );
            } else if (t.inline_ptr) |p| {
                const nb = t.nbytes();
                if (nb == 0 or nb > types.MAX_INLINE_BYTES) return Error.InvalidShape;
                const bytes: [*]const u8 = @ptrCast(p);
                return self.bindBytes(slot, bytes[0..nb]);
            }
            return Error.InvalidShape;
        }

        pub fn bindPatchSlotOffset(self: *CmdBuilder, slot: u8, patch_id: u16, rel_offset: usize) Error!void {
            if (slot >= types.MAX_METAL_BUFFERS) return Error.BufferSlotOverflow;
            if (self.binding_count == std.math.maxInt(u8)) return Error.BufferSlotOverflow;
            self.graph.bindings.append(self.graph.allocator, .{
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
            pso: Pipeline,
            grid: [3]u32,
            tg: [3]u32,
            use_threadgroups: bool,
            barrier_before: bool,
        ) Error!void {
            self.graph.cmds.append(self.graph.allocator, .{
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
        self.baked_valid = false;
        return .{
            .graph = self,
            .binding_start = @intCast(self.bindings.items.len),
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

    /// Single-owner live replay check (`#1022`): returns `true` iff any live `patch_tensors`
    /// input aliases another `patch_tensors` input or a recorded external `.buffer` binding
    /// (by handle equality OR overlapping host virtual address range) across distinct capture-time
    /// alias classes where at least one side writes. Checks `min(n_in, patch_tensors.len)` slots
    /// so short patch slices omitting unused trailing slots cannot bypass validation.
    pub fn hasUnmodeledPatchAlias(self: *const ReplayGraph, patch_tensors: []const Tensor) bool {
        if (!self.sched_alias_active) return false;
        if (!self.sched_any_patch_written and !self.sched_any_ext_written) return false;
        const check_n = @min(self.sched_patch_class.items.len, patch_tensors.len);
        if (check_n == 0) return false;

        var cached_spans: [512]?types.HostByteRange = undefined;
        const n_cached = @min(check_n, cached_spans.len);
        for (0..n_cached) |k| cached_spans[k] = patch_tensors[k].hostByteSpan();

        for (0..check_n) |i| {
            const bi = patch_tensors[i].mtl_buf;
            const ri = if (i < n_cached) cached_spans[i] else patch_tensors[i].hostByteSpan();
            if (bi == null and ri == null) continue;
            const ci = self.sched_patch_class.items[i];
            const wi = self.sched_patch_written.items[i];

            for (i + 1..check_n) |j| {
                if (ci == self.sched_patch_class.items[j]) continue;
                if (!wi and !self.sched_patch_written.items[j]) continue;
                const rj = if (j < n_cached) cached_spans[j] else patch_tensors[j].hostByteSpan();
                if (externalAccessOverlaps(bi, ri, patch_tensors[j].mtl_buf, rj)) {
                    return true;
                }
            }
            for (self.sched_ext_entries.items) |ext| {
                if (ext.class_id == ci) continue;
                if (!wi and !ext.is_written) continue;
                const re: ?types.HostByteRange = if (ext.host_lo < ext.host_hi)
                    .{ .lo = ext.host_lo, .hi = ext.host_hi }
                else
                    null;
                if (externalAccessOverlaps(bi, ri, ext.mtl_buf, re)) {
                    return true;
                }
            }
        }
        return false;
    }

    /// Returns `true` iff any live `patch_tensors` pair or `(patch_tensor, recorded_ext)` pair
    /// uses two distinct non-null `mtl_buf` handles whose host virtual byte ranges overlap AND
    /// at least one side writes (`#1022` Metal dual-handle GPU-L2 incoherency guard).
    /// Checks `min(n_in, patch_tensors.len)` slots so short patch slices cannot bypass validation.
    fn hasMetalDistinctHandlePatchAlias(self: *const ReplayGraph, patch_tensors: []const Tensor) bool {
        if (!self.sched_alias_active) return false;
        if (!self.sched_any_patch_written and !self.sched_any_ext_written) return false;
        const check_n = @min(self.sched_patch_class.items.len, patch_tensors.len);
        if (check_n == 0) return false;

        var cached_spans: [512]?types.HostByteRange = undefined;
        const n_cached = @min(check_n, cached_spans.len);
        for (0..n_cached) |k| cached_spans[k] = patch_tensors[k].hostByteSpan();

        for (0..check_n) |i| {
            const bi = patch_tensors[i].mtl_buf orelse continue;
            const ri = (if (i < n_cached) cached_spans[i] else patch_tensors[i].hostByteSpan()) orelse continue;
            const wi = self.sched_patch_written.items[i];

            for (i + 1..check_n) |j| {
                if (!wi and !self.sched_patch_written.items[j]) continue;
                const bj = patch_tensors[j].mtl_buf orelse continue;
                if (bi == bj) continue;
                const rj = (if (j < n_cached) cached_spans[j] else patch_tensors[j].hostByteSpan()) orelse continue;
                if (ri.overlaps(rj)) {
                    std.log.warn(
                        "quicksilver: ReplayGraph refused Metal dual-handle mutable patch alias: patch[{d}] buf={*} [{x}..{x}) write={} vs patch[{d}] buf={*} [{x}..{x}) write={}",
                        .{ i, bi, ri.lo, ri.hi, wi, j, bj, rj.lo, rj.hi, self.sched_patch_written.items[j] },
                    );
                    return true;
                }
            }
            for (self.sched_ext_entries.items) |ext| {
                if (!wi and !ext.is_written) continue;
                if (bi == ext.mtl_buf) continue;
                if (ext.host_lo >= ext.host_hi) continue;
                const re: types.HostByteRange = .{ .lo = ext.host_lo, .hi = ext.host_hi };
                if (ri.overlaps(re)) {
                    std.log.warn(
                        "quicksilver: ReplayGraph refused Metal dual-handle mutable patch/external alias: patch[{d}] buf={*} [{x}..{x}) write={} vs ext buf={*} [{x}..{x}) write={}",
                        .{ i, bi, ri.lo, ri.hi, wi, ext.mtl_buf, re.lo, re.hi, ext.is_written },
                    );
                    return true;
                }
            }
        }
        return false;
    }

    /// Replay every recorded dispatch onto `enc` using the requested barrier emission policy.
    pub fn replayWithMode(
        self: *const ReplayGraph,
        enc: *Encoder,
        patch_tensors: []const Tensor,
        barrier_mode: BarrierMode,
    ) Error!void {
        try enc.checkLive();
        if (enc.vt.kind == .metal and self.hasMetalDistinctHandlePatchAlias(patch_tensors)) {
            return Error.UnsupportedOperation;
        }
        if (barrier_mode == .scheduled and self.hasUnmodeledPatchAlias(patch_tensors)) {
            return Error.UnsupportedOperation;
        }
        if (enc.raw != null) {
            for (patch_tensors) |pt| {
                if (pt.owner) |own| {
                    try enc.addHoldForBuf(own, pt.mtl_buf);
                } else if (pt.mtl_buf) |mb| {
                    enc.recordUnboundBufForDebug(mb);
                }
            }
            if (!enc.hasGraphHoldForDebug()) {
                for (self.bindings.items) |b| {
                    if (b.kind == .buffer) {
                        if (b.mtl_buf) |mb| enc.recordUnboundBufForDebug(mb);
                    }
                }
            }
        }
        if (comptime !VERIFY_READONLY_INPUTS) {
            if (self.baked_valid and
                enc.raw != null and
                enc.recorder == null and
                enc.vt.encReplayBatch != null and
                self.baked_vt == enc.vt and
                self.baked_cmds.items.len == self.cmds.items.len and
                self.baked_binds.items.len == self.bindings.items.len and
                patch_tensors.len <= 512)
            {
                var c_patches: [512]hal.ReplayPatchTensor = undefined;
                var all_buf_patches = true;
                for (patch_tensors, 0..) |pt, i| {
                    if (pt.mtl_buf == null) {
                        all_buf_patches = false;
                        break;
                    }
                    c_patches[i] = .{ .mtl_buf = pt.mtl_buf, .byte_offset = pt.byte_offset };
                }
                if (all_buf_patches) {
                    enc.prepareDirectRawEncode();
                    defer enc.invalidateCachedState();
                    const replay_batch_fn = enc.vt.encReplayBatch.?;
                    const mode_u8: u8 = switch (barrier_mode) {
                        .scheduled => 0,
                        .none => 1,
                        .every_cmd => 2,
                    };
                    try replay_batch_fn(
                        enc.raw.?,
                        self.baked_cmds.items.ptr,
                        @intCast(self.baked_cmds.items.len),
                        self.baked_binds.items.ptr,
                        @intCast(self.baked_binds.items.len),
                        if (self.bytes_pool.items.len > 0) self.bytes_pool.items.ptr else null,
                        self.bytes_pool.items.len,
                        if (patch_tensors.len > 0) &c_patches else null,
                        @intCast(patch_tensors.len),
                        mode_u8,
                    );
                    enc.current_max_tg = self.baked_last_max_tg;
                    enc.dispatch_count += @intCast(self.baked_cmds.items.len);
                    return;
                }
            }
        }

        const replay_ticket = op_contract.mintReplayTicket();
        var last_pso_raw: ?*anyopaque = null;
        for (self.cmds.items, 0..) |cmd, ci| {
            if (cmd.pso.vt != enc.vt) return Error.UnsupportedOperation;
            if (comptime VERIFY_READONLY_INPUTS) {
                if (enc.raw != null and enc.recorder == null and cmd.pso.kernel_id == CUSTOM_KERNEL_ID) {
                    try self.replayVerifiedCustomCmd(enc, cmd, patch_tensors);
                    last_pso_raw = null;
                    continue;
                }
            }
            const do_barrier = switch (barrier_mode) {
                .scheduled => cmd.barrier_before,
                .none => false,
                .every_cmd => ci > 0,
            };
            if (do_barrier) enc.memoryBarrierBuffers();
            if (last_pso_raw != cmd.pso.raw) {
                try enc.bindPipeline(replay_ticket, cmd.pso);
                last_pso_raw = cmd.pso.raw;
            }
            if (cmd.tgmem_len > 0) {
                try enc.setThreadgroupMemory(cmd.tgmem_len, cmd.tgmem_idx);
            }
            const start = cmd.binding_start;
            const end = start + cmd.binding_count;
            if (enc.raw != null and enc.recorder == null and enc.vt.encSetBuffers != null) {
                const raw_enc = enc.raw.?;
                const set_bufs_fn = enc.vt.encSetBuffers.?;
                var run_bufs: [types.MAX_METAL_BUFFERS]*anyopaque = undefined;
                var run_offs: [types.MAX_METAL_BUFFERS]usize = undefined;
                var run_start: u32 = 0;
                var run_len: u32 = 0;

                for (self.bindings.items[start..end]) |b| {
                    var resolved_buf: ?*anyopaque = null;
                    var resolved_off: usize = 0;
                    switch (b.kind) {
                        .buffer => {
                            resolved_buf = b.mtl_buf.?;
                            resolved_off = b.offset_or_len;
                        },
                        .inline_bytes => {
                            if (run_len > 0) {
                                try set_bufs_fn(raw_enc, &run_bufs, &run_offs, run_start, run_len);
                                run_len = 0;
                            }
                            if (b.slot >= types.MAX_METAL_BUFFERS) return Error.BufferSlotOverflow;
                            const slice = self.bytes_pool.items[b.bytes_pool_off .. b.bytes_pool_off + b.offset_or_len];
                            if (slice.len == 0 or slice.len > types.MAX_INLINE_BYTES) return Error.InvalidShape;
                            enc.vt.encSetBytes(raw_enc, slice.ptr, slice.len, b.slot);
                            continue;
                        },
                        .patch_tensor => {
                            if (b.patch_id >= patch_tensors.len) return Error.InvalidShape;
                            var pt = patch_tensors[b.patch_id];
                            if (b.offset_or_len > 0) {
                                if (pt.mtl_buf != null) {
                                    pt.byte_offset += b.offset_or_len;
                                } else if (pt.inline_ptr) |ip| {
                                    const p: [*]const u8 = @ptrCast(ip);
                                    pt.inline_ptr = @ptrCast(p + b.offset_or_len);
                                }
                            }
                            if (pt.mtl_buf) |mb| {
                                resolved_buf = mb;
                                resolved_off = pt.byte_offset;
                            } else {
                                if (run_len > 0) {
                                    try set_bufs_fn(raw_enc, &run_bufs, &run_offs, run_start, run_len);
                                    run_len = 0;
                                }
                                try enc.setTensor(pt, b.slot);
                                continue;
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
                            try set_bufs_fn(raw_enc, &run_bufs, &run_offs, run_start, run_len);
                        }
                        run_start = b.slot;
                        run_bufs[0] = resolved_buf.?;
                        run_offs[0] = resolved_off;
                        run_len = 1;
                    }
                }
                if (run_len > 0) {
                    try set_bufs_fn(raw_enc, &run_bufs, &run_offs, run_start, run_len);
                }
            } else {
                for (self.bindings.items[start..end]) |b| {
                    switch (b.kind) {
                        .buffer => try enc.setBufferFromReplay(b.mtl_buf.?, b.offset_or_len, b.slot),
                        .inline_bytes => {
                            const slice = self.bytes_pool.items[b.bytes_pool_off .. b.bytes_pool_off + b.offset_or_len];
                            try enc.setBytes(slice.ptr, slice.len, b.slot);
                        },
                        .patch_tensor => {
                            if (b.patch_id >= patch_tensors.len) return Error.InvalidShape;
                            var pt = patch_tensors[b.patch_id];
                            if (b.offset_or_len > 0) {
                                if (pt.mtl_buf != null) {
                                    pt.byte_offset += b.offset_or_len;
                                } else if (pt.inline_ptr) |ip| {
                                    const p: [*]const u8 = @ptrCast(ip);
                                    pt.inline_ptr = @ptrCast(p + b.offset_or_len);
                                }
                            }
                            try enc.setTensor(pt, b.slot);
                        },
                    }
                }
            }
            if (cmd.use_threadgroups) {
                try enc.launchThreadgroups(replay_ticket, cmd.grid, cmd.tg);
            } else {
                try enc.launchThreads(replay_ticket, cmd.grid, cmd.tg);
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
        ext_entries: std.ArrayListUnmanaged(ScheduledExtEntry) = .empty,
        any_patch_written: bool = false,
        any_ext_written: bool = false,

        const Node = struct {
            mtl_buf: ?*anyopaque = null,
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
            self.ext_entries.deinit(a_mem);
        }

        fn nodeToInfo(nd: Node) AliasBindingInfo {
            return .{
                .cmd_index = nd.cmd_index,
                .slot = nd.slot,
                .is_patch = nd.is_patch,
                .patch_id = nd.patch_id,
                .mtl_buf = nd.mtl_buf,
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
            patch_bufs: []const ?*anyopaque,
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
                const pb: ?*anyopaque = if (pi < patch_bufs.len) blk: {
                    const raw = patch_bufs[pi];
                    break :blk if (raw != null and raw.? != cap_raw) raw else null;
                } else null;
                nodes.appendAssumeCapacity(.{
                    .mtl_buf = pb,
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
                            if (nodes.items[b.patch_id].mtl_buf) |mb| {
                                buf_written.put(a_mem, @intFromPtr(mb), {}) catch return Error.OutOfMemory;
                            }
                        }
                        if (b.host_lo < b.host_hi) {
                            const ni = nodes.items.len;
                            nodes.appendAssumeCapacity(.{
                                .mtl_buf = nodes.items[b.patch_id].mtl_buf,
                                .host_lo = b.host_lo,
                                .host_hi = b.host_hi,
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
                        const mb = b.mtl_buf orelse continue;
                        if (mb == cap_raw) continue;
                        if (b.is_write) {
                            buf_written.put(a_mem, @intFromPtr(mb), {}) catch return Error.OutOfMemory;
                        }
                        const ni = nodes.items.len;
                        nodes.appendAssumeCapacity(.{
                            .mtl_buf = mb,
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

            // Edge Rule 1 (sole base-handle comparison in the scheduler): same non-null `mtl_buf`.
            var buf_rep: std.AutoHashMapUnmanaged(usize, usize) = .empty;
            defer buf_rep.deinit(a_mem);
            for (nodes.items, 0..) |nd, ni| {
                const mb = nd.mtl_buf orelse continue;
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
                            if (prev.mtl_buf != null and nd.mtl_buf != null and prev.mtl_buf.? != nd.mtl_buf.?) {
                                const either_written = prev.is_written or nd.is_written or
                                    buf_written.contains(@intFromPtr(prev.mtl_buf.?)) or
                                    buf_written.contains(@intFromPtr(nd.mtl_buf.?));
                                if (either_written) {
                                    out_conflict.* = .{
                                        .a = nodeToInfo(prev),
                                        .b = nodeToInfo(nd),
                                    };
                                    std.log.warn(
                                        "quicksilver: ReplayGraph refused Metal dual-handle mutable host-range alias: cmd={d} slot={d} buf={*} [{x}..{x}) write={} vs cmd={d} slot={d} buf={*} [{x}..{x}) write={}",
                                        .{
                                            prev.cmd_index, prev.slot, prev.mtl_buf.?, prev.host_lo, prev.host_hi, prev.is_written,
                                            nd.cmd_index,   nd.slot,   nd.mtl_buf.?,   nd.host_lo,   nd.host_hi,   nd.is_written,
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

            // Record deduplicated external `.buffer` entries (with canonical Union-Find root as
            // `class_id`) for live replay validation when `in_count > 0`. When no patch slot is
            // written, omit pure read-only weights so hot-path replay skips scanning them.
            var any_patch_written = false;
            for (patch_written) |pw| {
                if (pw) {
                    any_patch_written = true;
                    break;
                }
            }
            var ext_entries: std.ArrayListUnmanaged(ScheduledExtEntry) = .empty;
            errdefer ext_entries.deinit(a_mem);
            var any_ext_written = false;
            if (in_count > 0) {
                const ExtKey = struct { buf: usize, lo: usize, hi: usize };
                var ext_seen: std.AutoHashMapUnmanaged(ExtKey, usize) = .empty;
                defer ext_seen.deinit(a_mem);
                for (bindings, 0..) |b, bi| {
                    if (b.kind != .buffer) continue;
                    const mb = b.mtl_buf orelse continue;
                    if (mb == cap_raw) continue;
                    const ni = bind_node[bi] orelse continue;
                    const cls = ufFind(parent, ni);
                    const key: ExtKey = .{ .buf = @intFromPtr(mb), .lo = b.host_lo, .hi = b.host_hi };
                    const gop = ext_seen.getOrPut(a_mem, key) catch return Error.OutOfMemory;
                    if (gop.found_existing) {
                        if (b.is_write) ext_entries.items[gop.value_ptr.*].is_written = true;
                    } else {
                        gop.value_ptr.* = ext_entries.items.len;
                        ext_entries.append(a_mem, .{
                            .mtl_buf = mb,
                            .host_lo = b.host_lo,
                            .host_hi = b.host_hi,
                            .class_id = cls,
                            .is_written = b.is_write,
                        }) catch return Error.OutOfMemory;
                    }
                }
                var w_idx: usize = 0;
                for (ext_entries.items) |e| {
                    if (e.is_written) any_ext_written = true;
                    if (any_patch_written or e.is_written) {
                        ext_entries.items[w_idx] = e;
                        w_idx += 1;
                    }
                }
                ext_entries.items.len = w_idx;
            }

            return .{
                .binding_res = binding_res,
                .n_active_classes = n_active_classes,
                .patch_class = patch_class,
                .patch_written = patch_written,
                .ext_entries = ext_entries,
                .any_patch_written = any_patch_written,
                .any_ext_written = any_ext_written,
            };
        }
    };

    fn replayVerifiedCustomCmd(
        self: *const ReplayGraph,
        enc: *Encoder,
        cmd: DispatchCmd,
        patch_tensors: []const Tensor,
    ) Error!void {
        const ws = cmd.pso.written_slots orelse return Error.UnsupportedOperation;
        const start = cmd.binding_start;
        const end = start + cmd.binding_count;

        var vbinds: [types.MAX_METAL_BUFFERS]custom_kernel.VerifyBinding = undefined;
        var n_vbinds: usize = 0;

        for (self.bindings.items[start..end]) |b| {
            if (b.slot >= types.MAX_METAL_BUFFERS) return Error.BufferSlotOverflow;
            const reflected_write = (ws & (@as(u32, 1) << @as(u5, @intCast(b.slot)))) != 0;
            const eff_write = b.is_write or reflected_write;
            const nm: []const u8 = if (b.verify_name_len > 0)
                self.bytes_pool.items[b.verify_name_off .. b.verify_name_off + b.verify_name_len]
            else
                "";

            switch (b.kind) {
                .inline_bytes => {
                    if (reflected_write) return Error.UnsupportedOperation;
                },
                .buffer => {
                    const mb = b.mtl_buf.?;
                    const span_len: usize = if (b.verify_span_bytes > 0)
                        b.verify_span_bytes
                    else if (eff_write)
                        custom_kernel.metalBufferLenForVerify(mb) -| b.offset_or_len
                    else
                        0;
                    vbinds[n_vbinds] = .{
                        .mtl_buf = mb,
                        .span_start = b.offset_or_len,
                        .span_end = b.offset_or_len +| span_len,
                        .is_write = eff_write,
                        .slot = b.slot,
                        .name = nm,
                    };
                    n_vbinds += 1;
                },
                .patch_tensor => {
                    if (b.patch_id >= patch_tensors.len) return Error.InvalidShape;
                    const pt = patch_tensors[b.patch_id];
                    if (pt.mtl_buf) |mb| {
                        const off = pt.byte_offset + b.offset_or_len;
                        const span_len = if (b.verify_span_bytes > 0) b.verify_span_bytes else pt.nbytes();
                        vbinds[n_vbinds] = .{
                            .mtl_buf = mb,
                            .span_start = off,
                            .span_end = off +| span_len,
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
        try custom_kernel.snapshotReadOnlyHashes(vctx.queue_raw, vbinds[0..n_vbinds], &before_hashes);

        device.Stream.flushResidencyForVerify(enc.vt, vctx.queue_raw);
        var iso_cb = try encoder.CommandBuffer.beginIsolatedForVerify(enc.vt, vctx.queue_raw, vctx.hold_ctx);
        defer iso_cb.release();
        var iso_enc = try iso_cb.beginCompute();
        const replay_ticket = op_contract.mintReplayTicket();
        try iso_enc.bindPipeline(replay_ticket, cmd.pso);
        if (cmd.tgmem_len > 0) {
            try iso_enc.setThreadgroupMemory(cmd.tgmem_len, cmd.tgmem_idx);
        }
        for (self.bindings.items[start..end]) |b| {
            switch (b.kind) {
                .buffer => try iso_enc.setBufferFromReplay(b.mtl_buf.?, b.offset_or_len, b.slot),
                .inline_bytes => {
                    const slice = self.bytes_pool.items[b.bytes_pool_off .. b.bytes_pool_off + b.offset_or_len];
                    try iso_enc.setBytes(slice.ptr, slice.len, b.slot);
                },
                .patch_tensor => {
                    var pt = patch_tensors[b.patch_id];
                    if (b.offset_or_len > 0) {
                        if (pt.mtl_buf != null) {
                            pt.byte_offset += b.offset_or_len;
                        } else if (pt.inline_ptr) |ip| {
                            const p: [*]const u8 = @ptrCast(ip);
                            pt.inline_ptr = @ptrCast(p + b.offset_or_len);
                        }
                    }
                    if (pt.mtl_buf) |mb| {
                        try iso_enc.setBufferFromReplay(mb, pt.byte_offset, b.slot);
                    } else if (pt.inline_ptr) |ip| {
                        try iso_enc.setBytes(ip, pt.nbytes(), b.slot);
                    } else {
                        return Error.InvalidShape;
                    }
                },
            }
        }
        if (cmd.use_threadgroups) {
            try iso_enc.launchThreadgroups(replay_ticket, cmd.grid, cmd.tg);
        } else {
            try iso_enc.launchThreads(replay_ticket, cmd.grid, cmd.tg);
        }
        iso_enc.end();
        _ = try iso_cb.commitAndWait();
        enc.dispatch_count += 1;

        try custom_kernel.checkReadOnlyHashes(vctx.queue_raw, cmd.pso.verify_name, vbinds[0..n_vbinds], &before_hashes);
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
        return self.scheduleConcurrentGraphWithPatchBufs(allocs, cap_raw, in_count, &.{}, enable_concurrent);
    }

    pub fn scheduleConcurrentGraphWithPatchBufs(
        self: *ReplayGraph,
        allocs: []const ArenaAlloc,
        cap_raw: *anyopaque,
        in_count: usize,
        patch_bufs: []const ?*anyopaque,
        enable_concurrent: bool,
    ) Error!ScheduleResult {
        const a_mem = self.allocator;
        self.baked_valid = false;
        self.sched_alias_active = false;
        self.sched_any_patch_written = false;
        self.sched_any_ext_written = false;
        self.sched_patch_class.clearRetainingCapacity();
        self.sched_patch_written.clearRetainingCapacity();
        self.sched_ext_entries.clearRetainingCapacity();
        self.last_alias_conflict = null;

        const n_cmds = self.cmds.items.len;
        const cmd_waves = a_mem.alloc(u32, n_cmds) catch return Error.OutOfMemory;
        errdefer a_mem.free(cmd_waves);
        if (n_cmds == 0) return .{ .cmd_waves = cmd_waves, .n_waves = 0 };

        const is_metal = blk: {
            for (self.cmds.items) |cmd| {
                if (cmd.pso.vt.kind == .metal) break :blk true;
            }
            break :blk false;
        };

        // Run single-owner `ExternalAliasMap` before the `!enable_concurrent` branch too so Metal
        // dual-handle mutable host-range aliasing is refused even for serial/every-cmd schedules
        // (probe B proved `MTLDispatchTypeSerial` + barriers still reads stale data across 2 handles).
        var alias_map = try ExternalAliasMap.build(
            a_mem,
            self.cmds.items,
            self.bindings.items,
            cap_raw,
            in_count,
            patch_bufs,
            is_metal,
            &self.last_alias_conflict,
        );
        defer alias_map.deinit(a_mem);

        if (!enable_concurrent) {
            if (in_count > 0) {
                self.sched_patch_class.appendSlice(a_mem, alias_map.patch_class) catch return Error.OutOfMemory;
                self.sched_patch_written.appendSlice(a_mem, alias_map.patch_written) catch return Error.OutOfMemory;
                self.sched_ext_entries.appendSlice(a_mem, alias_map.ext_entries.items) catch return Error.OutOfMemory;
                self.sched_any_patch_written = alias_map.any_patch_written;
                self.sched_any_ext_written = alias_map.any_ext_written;
                self.sched_alias_active = true;
            }
            for (0..n_cmds) |ci| {
                cmd_waves[ci] = @intCast(ci);
                self.cmds.items[ci].barrier_before = (ci > 0);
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
        for (self.cmds.items, 0..) |cmd, ci| {
            var lvl: i32 = 0;
            if (cmd.barrier_before and max_lvl_so_far >= 0) {
                lvl = @max(lvl, max_lvl_so_far + 1);
            }
            const start = cmd.binding_start;
            const end = start + cmd.binding_count;
            for (self.bindings.items[start..end], start..) |b, bi| {
                const res_id: usize = if (b.kind == .buffer and b.mtl_buf == cap_raw)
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
            for (self.bindings.items[start..end], start..) |b, bi| {
                const res_id: usize = if (b.kind == .buffer and b.mtl_buf == cap_raw)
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

        // Persist the scheduled alias contract onto `self` so `replayWithMode(..., .scheduled)`
        // fails closed if live `patch_tensors` violate capture-time aliasing (`#1022`).
        if (in_count > 0) {
            self.sched_patch_class.appendSlice(a_mem, alias_map.patch_class) catch return Error.OutOfMemory;
            self.sched_patch_written.appendSlice(a_mem, alias_map.patch_written) catch return Error.OutOfMemory;
            self.sched_ext_entries.appendSlice(a_mem, alias_map.ext_entries.items) catch return Error.OutOfMemory;
            self.sched_any_patch_written = alias_map.any_patch_written;
            self.sched_any_ext_written = alias_map.any_ext_written;
            self.sched_alias_active = true;
        }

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
            var c = self.cmds.items[orig_i];
            const w: u32 = @intCast(orig_lvl[orig_i]);
            c.barrier_before = (k > 0 and orig_lvl[orig_i] > orig_lvl[perm[k - 1]]);
            sorted_cmds[k] = c;
            cmd_waves[k] = w;
            if (w > max_wave) max_wave = w;
        }
        @memcpy(self.cmds.items, sorted_cmds);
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
        if (cmd_waves.len < self.cmds.items.len) return Error.InvalidShape;
        const a_mem = self.allocator;
        // 1. Compute exact [first_wave, last_wave] liveness interval for every allocation in `cap_raw`.
        for (self.cmds.items, 0..) |cmd, ci| {
            const w_u32: u32 = cmd_waves[ci];
            const start = cmd.binding_start;
            const end = start + cmd.binding_count;
            for (self.bindings.items[start..end]) |b| {
                if (b.kind == .buffer and b.mtl_buf == cap_raw) {
                    const ai = findArenaAlloc(allocs, b.offset_or_len) orelse return Error.InvalidShape;
                    allocs[ai].used = true;
                    if (w_u32 < allocs[ai].first_cmd) allocs[ai].first_cmd = w_u32;
                    if (w_u32 > allocs[ai].last_cmd) allocs[ai].last_cmd = w_u32;
                }
            }
        }
        for (out_specs) |os| {
            if (os.mtl_buf == cap_raw) {
                const ai = findArenaAlloc(allocs, os.byte_offset) orelse return Error.InvalidShape;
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
        self.baked_valid = false;
        const dst_raw = target_arena.buf.raw;
        const dst_ptr = target_arena.buf.ptr;
        for (self.bindings.items) |*b| {
            if (b.kind == .buffer and b.mtl_buf == cap_raw) {
                const ai = findArenaAlloc(allocs, b.offset_or_len) orelse return Error.InvalidShape;
                const delta = b.offset_or_len - allocs[ai].old_off;
                b.mtl_buf = dst_raw;
                b.offset_or_len = allocs[ai].new_off + delta;
            }
        }
        for (out_specs) |*os| {
            if (os.mtl_buf == cap_raw) {
                const ai = findArenaAlloc(allocs, os.byte_offset) orelse return Error.InvalidShape;
                const delta = os.byte_offset - allocs[ai].old_off;
                os.mtl_buf = dst_raw;
                os.byte_offset = allocs[ai].new_off + delta;
                os.host_ptr = if (dst_ptr) |p| p + os.byte_offset else null;
            }
        }
        return compacted_hw;
    }
};
