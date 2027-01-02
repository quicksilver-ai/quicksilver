//! Test-only table of `.patch_tensor` rules from `packages/quicksilver-core/include/quicksilver_backend.h`
//! (`enc_replay_batch`), run against `resolveReplayPatch` and the Metal, CUDA and AMD backends.
const std = @import("std");
const types = @import("../types.zig");
const hal = @import("backend.zig");

/// Bytes that every accepted case binds: a `u32`, or the first `u32` behind a bound address.
pub const VALUE_BYTES = 4;

/// Content of the live patch, inline or in the buffer. No two aligned `u32` values are equal.
pub const source: [types.MAX_INLINE_BYTES + 8]u8 = blk: {
    @setEvalBranchQuota(types.MAX_INLINE_BYTES * 4);
    var bytes: [types.MAX_INLINE_BYTES + 8]u8 = undefined;
    for (0..bytes.len / 4) |i| std.mem.writeInt(u32, bytes[i * 4 ..][0..4], 0xA5C3_0000 + i, .little);
    break :blk bytes;
};

pub const Case = struct {
    name: []const u8,
    offset: usize = 0,
    len: u32 = 0,
    patch_id: u16 = 0,
    buffer_offset: ?usize = null,
    inline_len: ?usize = null,
    /// Start of the bound value in `source`; null when the bind must be refused.
    want: ?usize,

    pub fn patch(case: Case, buf: *anyopaque) hal.ReplayPatchTensor {
        return .{
            .mtl_buf = if (case.buffer_offset != null) buf else null,
            .byte_offset = case.buffer_offset orelse 0,
            .inline_ptr = if (case.inline_len != null) &source else null,
            .inline_len = case.inline_len orelse 0,
        };
    }
};

pub const cases = [_]Case{
    .{ .name = "inline: length 0 takes the whole value", .inline_len = 4, .want = 0 },
    .{ .name = "inline: the first part", .len = 4, .inline_len = 8, .want = 0 },
    .{ .name = "inline: offset and length", .offset = 4, .len = 4, .inline_len = 8, .want = 4 },
    .{ .name = "inline: a middle part", .offset = 4, .len = 4, .inline_len = 12, .want = 4 },
    .{ .name = "buffer: both offsets add up", .offset = 16, .buffer_offset = 64, .want = 80 },
    .{ .name = "buffer: the recorded length is not checked", .offset = 16, .len = 4096, .buffer_offset = 64, .want = 80 },
    .{ .name = "inline: length 0 with an offset", .offset = 4, .inline_len = 8, .want = null },
    .{ .name = "inline: offset at the end", .offset = 8, .len = 4, .inline_len = 8, .want = null },
    .{ .name = "inline: offset past the end", .offset = 12, .len = 4, .inline_len = 8, .want = null },
    .{ .name = "inline: length past the end", .offset = 4, .len = 8, .inline_len = 8, .want = null },
    .{ .name = "inline: empty value", .inline_len = 0, .want = null },
    .{ .name = "inline: over the size limit", .inline_len = types.MAX_INLINE_BYTES + 1, .want = null },
    .{ .name = "buffer and inline together", .buffer_offset = 0, .inline_len = 4, .want = null },
    .{ .name = "neither buffer nor inline", .want = null },
    .{ .name = "patch id out of range", .patch_id = 1, .inline_len = 4, .want = null },
    .{ .name = "buffer: the offsets overflow", .offset = 32, .buffer_offset = std.math.maxInt(usize) - 15, .want = null },
};
