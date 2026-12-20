//! Static bump-pointer scratch Arena backed by one pre-allocated backend GPU Buffer.
//! Works identically across Apple Metal unified memory, NVIDIA CUDA VRAM, and AMD ROCm VRAM.

const std = @import("std");
const types = @import("types.zig");
const device = @import("device.zig");
const buffer = @import("buffer.zig");
const Error = types.Error;
const Tensor = types.Tensor;
const DType = types.DType;

/// 256-byte sub-allocation alignment satisfies Metal, CUDA, and HIP buffer alignment,
/// cacheline boundaries, and 16-byte SIMD vector load requirements simultaneously.
pub const ARENA_ALIGN: usize = 256;

pub const ArenaMark = struct {
    offset: usize,
    reset_gen: u64 = 0,
};

pub const Arena = struct {
    buf: buffer.Buffer,
    offset: usize = 0,
    high_water: usize = 0,
    reset_gen: u64 = 0,
    released: bool = false,

    pub fn init(dev: device.Device, capacity_bytes: usize) Error!Arena {
        const cap = types.alignUpChecked(@max(capacity_bytes, types.APPLE_PAGE_SIZE), types.APPLE_PAGE_SIZE) orelse
            return Error.BufferAllocFailed;
        const buf = try buffer.Buffer.alloc(dev, cap);
        return .{ .buf = buf };
    }

    pub fn deinit(self: *Arena) void {
        if (self.released) return;
        self.released = true;
        self.buf.deinit();
        self.offset = 0;
        self.reset_gen +%= 1;
    }

    pub fn capacity(self: Arena) usize {
        return self.buf.len;
    }

    pub fn used(self: Arena) usize {
        return self.offset;
    }

    pub fn mark(self: Arena) ArenaMark {
        return .{ .offset = self.offset, .reset_gen = self.reset_gen };
    }

    pub fn restore(self: *Arena, m: ArenaMark) void {
        if (m.reset_gen != self.reset_gen or m.offset > self.offset) return;
        self.offset = m.offset;
    }

    pub fn reset(self: *Arena) void {
        self.offset = 0;
        self.reset_gen +%= 1;
    }

    pub fn allocBytes(self: *Arena, nbytes: usize) Error!struct { byte_offset: usize, host_ptr: ?[*]u8 } {
        const start = types.alignUpChecked(self.offset, ARENA_ALIGN) orelse return Error.ArenaOutOfMemory;
        const size = @max(nbytes, 16);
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
        return t;
    }
};
