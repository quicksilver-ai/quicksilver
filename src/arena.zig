//! Static bump-pointer scratch Arena backed by one pre-allocated backend GPU Buffer.
//! Works identically across Apple Metal unified memory, NVIDIA CUDA VRAM, and AMD ROCm VRAM.

const std = @import("std");
const types = @import("types.zig");
const device = @import("device.zig");
const buffer = @import("buffer.zig");
const hold_mod = @import("lifecycle/hold.zig");
const Error = types.Error;
const Tensor = types.Tensor;
const DType = types.DType;
const Hold = hold_mod.Hold;
const HoldContext = hold_mod.HoldContext;

/// 256-byte sub-allocation alignment satisfies Metal, CUDA, and HIP buffer alignment,
/// cacheline boundaries, and 16-byte SIMD vector load requirements simultaneously.
pub const ARENA_ALIGN: usize = 256;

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

    /// Context-free convenience constructor: attaches the arena backing buffer and `ArenaCore` hold
    /// to the process-wide fallback `HoldContext`, whose fault state after `CMD_STATUS_NOT_TERMINAL`
    /// requires a process restart to clear. Prefer `Context.createArena` or `initWithHoldContext`
    /// whenever a `Context` is in scope.
    pub fn init(dev: device.Device, capacity_bytes: usize) Error!Arena {
        return initWithHoldContext(dev, capacity_bytes, hold_mod.fallbackContext());
    }

    pub fn initWithHoldContext(dev: device.Device, capacity_bytes: usize, hold_ctx: *HoldContext) Error!Arena {
        const page = try dev.pageSize();
        const cap = types.alignUpChecked(@max(capacity_bytes, page), page) orelse return Error.InvalidShape;
        var buf = try buffer.Buffer.allocWithHoldContext(dev, cap, hold_ctx);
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
        if (self.core) |c| try c.hold.waitForReuse();
        std.debug.assert(m.offset <= self.offset);
        self.offset = m.offset;
    }

    /// Checked reuse gate for full arena reset.
    /// Returns `Error.CommandBufferExecutionFailed` if the owning `HoldContext` was permanently
    /// lost while `gpu_holds > 0`; recreate the `Context` to recover.
    pub fn reset(self: *Arena) Error!void {
        if (self.core) |c| try c.hold.waitForReuse();
        self.offset = 0;
    }

    pub fn allocBytes(self: *Arena, nbytes: usize) Error!struct { byte_offset: usize, host_ptr: ?[*]u8 } {
        const start = types.alignUpChecked(self.offset, ARENA_ALIGN) orelse return Error.ArenaOutOfMemory;
        const size = @max(nbytes, types.MIN_METAL_BUFFER_LEN);
        const end = std.math.add(usize, start, size) catch return Error.ArenaOutOfMemory;
        if (end > self.buf.len) return Error.ArenaOutOfMemory;
        self.offset = end;
        if (end > self.high_water) self.high_water = end;
        return .{
            .byte_offset = start,
            .host_ptr = if (self.buf.ptr) |p| p + start else null,
        };
    }

    pub fn allocTensor(self: *Arena, dims: []const i32, dtype: DType) Error!Tensor {
        var t = try Tensor.initContiguous(self.buf.raw, 0, null, dims, dtype);
        const slice = try self.allocBytes(t.nbytes());
        t.byte_offset = slice.byte_offset;
        t.host_ptr = slice.host_ptr;
        t.owner = self.ownerHold();
        return t;
    }
};
