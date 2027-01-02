//! Static bump-pointer scratch Arena backed by one pre-allocated backend GPU Buffer.
//! Works identically across Apple Metal unified memory, NVIDIA CUDA VRAM, and AMD ROCm VRAM.

const std = @import("std");
const quickplan = @import("quickplan");
const types = @import("types.zig");
const device = @import("device.zig");
const buffer = @import("buffer.zig");
const hold_mod = @import("lifecycle/hold.zig");
const Error = types.Error;
const Tensor = types.Tensor;
const DType = types.DType;
const Hold = hold_mod.Hold;
const HoldContext = hold_mod.HoldContext;

/// The rounding of an arena and the place of its slots belong to quickplan, so a memory plan and the arena have the same size.
pub const ARENA_ALIGN: usize = quickplan.ARENA_ALIGN;

comptime {
    if (quickplan.MIN_SLOT_BYTES != types.MIN_METAL_BUFFER_LEN) @compileError("an arena slot must be as long as the smallest Metal buffer");
}

pub const ArenaMark = struct {
    offset: usize,
};

/// Refcounted heap core backing an `Arena` so GPU command buffers can hold the arena's
/// underlying `Buffer` alive past `Arena.deinit()`, and in-place reuse (`reset`/`restore`)
/// goes through the single `Hold.waitForReuse` gate (refuses `open_holds > 0`, waits for
/// `gpu_holds == 0`).
pub const ArenaCore = struct {
    hold: Hold,
    buf: buffer.Buffer,

    fn drop(h: *Hold) void {
        const self: *ArenaCore = @fieldParentPtr("hold", h);
        self.buf.deinit();
        std.heap.c_allocator.destroy(self);
    }
};

pub const Arena = struct {
    buf: buffer.Buffer,
    core: ?*ArenaCore = null,
    offset: usize = 0,
    high_water: usize = 0,

    pub fn initWithHoldContext(dev: device.Device, capacity_bytes: usize, hold_ctx: *HoldContext) Error!Arena {
        const page = try dev.pageSize();
        const cap = quickplan.arenaBytes(capacity_bytes, page) orelse return Error.InvalidShape;
        var buf = try buffer.Buffer.allocWithHoldContext(dev, @intCast(cap), hold_ctx);
        errdefer buf.deinit();
        const core = std.heap.c_allocator.create(ArenaCore) catch return Error.OutOfMemory;
        core.* = .{
            .hold = Hold.init(ArenaCore.drop, hold_ctx),
            .buf = buf,
        };
        return .{ .buf = buf, .core = core };
    }

    pub fn ownerHold(self: *const Arena) ?*Hold {
        const c = self.core orelse return null;
        return &c.hold;
    }

    /// Wire this arena's backing GPU buffer into its owning `HoldContext`'s residency set
    /// under the single device `MemoryLedger` wired limit (`Buffer.wire`).
    /// Idempotent; returns `false` if residency is unsupported, over budget, or closed.
    pub fn wire(self: *Arena) bool {
        return self.buf.wire();
    }

    pub fn isWired(self: *const Arena) bool {
        return self.buf.isWired();
    }

    pub fn deinit(self: *Arena) void {
        // Drop the CPU reference; if GPU CBs still hold this arena, `ArenaCore.drop` runs in
        // the last completed handler without blocking the caller.
        if (self.core) |c| {
            self.core = null;
            c.hold.release();
        }
        self.buf.len = 0;
        self.buf.ptr = null;
        self.offset = 0;
    }

    pub fn capacity(self: Arena) usize {
        return self.buf.len;
    }

    pub fn used(self: Arena) usize {
        return self.offset;
    }

    pub fn mark(self: Arena) ArenaMark {
        return .{ .offset = self.offset };
    }

    /// Checked reuse gate: refuses with `Error.Busy` if an uncommitted command buffer holds this
    /// arena (`open_holds > 0`), otherwise waits until all committed GPU work finishes (`gpu_holds == 0`).
    /// Returns `Error.CommandBufferExecutionFailed` if the owning `HoldContext` was permanently
    /// lost while `gpu_holds > 0`; recreate the `Context` to recover.
    pub fn restore(self: *Arena, m: ArenaMark) Error!void {
        try self.waitForReuse();
        std.debug.assert(m.offset <= self.offset);
        self.offset = m.offset;
    }

    /// Checked reuse gate for full arena reset.
    /// Returns `Error.CommandBufferExecutionFailed` if the owning `HoldContext` was permanently
    /// lost while `gpu_holds > 0`; recreate the `Context` to recover.
    pub fn reset(self: *Arena) Error!void {
        try self.waitForReuse();
        self.offset = 0;
    }

    /// Command buffers hold the arena. Work that takes only `buf`, like `Buffer.copyFromHost`, holds the buffer (#2488).
    fn waitForReuse(self: *const Arena) Error!void {
        const c = self.core orelse return;
        try c.hold.waitForReuse();
        if (c.buf.ownerHold()) |h| try h.waitForReuse();
    }

    pub fn allocBytes(self: *Arena, nbytes: usize) Error!struct { byte_offset: usize, host_ptr: ?[*]u8 } {
        var layout: quickplan.Layout = .{ .end = self.offset };
        const start: usize = @intCast(layout.place(nbytes) orelse return Error.ArenaOutOfMemory);
        if (layout.end > self.buf.len) return Error.ArenaOutOfMemory;
        const end: usize = @intCast(layout.end);
        self.offset = end;
        if (end > self.high_water) self.high_water = end;
        return .{
            .byte_offset = start,
            .host_ptr = if (self.buf.ptr) |p| p + start else null,
        };
    }

    pub fn allocTensor(self: *Arena, dims: []const i32, dtype: DType) Error!Tensor {
        const t = try Tensor.initContiguous(null, 0, null, dims, dtype);
        const slice = try self.allocBytes(t.nbytes());
        return t.rebindBuffer(self.buf.raw, self.buf.ptr, slice.byte_offset, self.ownerHold());
    }
};
