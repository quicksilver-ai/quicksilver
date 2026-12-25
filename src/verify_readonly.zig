//! Read-only input verification for custom Metal kernels (`-Dverify-readonly-inputs`, #875).

const std = @import("std");
const qs_image_opts = @import("qs_image_opts");
const types = @import("types.zig");
const hal = @import("backend/backend.zig");
const Error = types.Error;

/// Build-time toggle (`-Dverify-readonly-inputs`) enabling isolated GPU before/after buffer
/// hash verification for read-only custom-kernel inputs (#875).
pub const VERIFY_READONLY_INPUTS: bool = qs_image_opts.verify_readonly_inputs;

/// Half-open byte span `[start, end)` within a backing GPU buffer.
pub const ByteSpan = struct {
    start: usize,
    end: usize,
};

/// Hash `bytes[0..bytes.len]` while skipping all byte offsets covered by `excluded`.
/// Handles unsorted, overlapping, empty, and out-of-bounds spans deterministically.
/// Refuses more than 64 excluded spans (`Error.BufferSlotOverflow`) rather than falling back
/// to a heap allocation (Metal has at most `MAX_METAL_BUFFERS` = 31 buffer slots).
pub fn hashBytesExcludingSpans(bytes: []const u8, excluded: []const ByteSpan) Error!u64 {
    var h = std.hash.Wyhash.init(0x5153_5652_4f49_0001);
    var total_hashed: u64 = 0;
    if (excluded.len == 0) {
        h.update(bytes);
        total_hashed = bytes.len;
        h.update(std.mem.asBytes(&total_hashed));
        return h.final();
    }

    var stack_spans: [64]ByteSpan = undefined;
    if (excluded.len > stack_spans.len) return Error.BufferSlotOverflow;
    const spans: []ByteSpan = stack_spans[0..excluded.len];

    var n: usize = 0;
    for (excluded) |sp| {
        const s = @min(sp.start, bytes.len);
        const e = @min(sp.end, bytes.len);
        if (e > s) {
            spans[n] = .{ .start = s, .end = e };
            n += 1;
        }
    }

    // Insertion sort by `start ASC` (n <= 31 on Metal).
    var i: usize = 1;
    while (i < n) : (i += 1) {
        const key = spans[i];
        var j: usize = i;
        while (j > 0 and spans[j - 1].start > key.start) : (j -= 1) {
            spans[j] = spans[j - 1];
        }
        spans[j] = key;
    }

    var cursor: usize = 0;
    for (spans[0..n]) |sp| {
        if (sp.start > cursor) {
            const chunk = bytes[cursor..sp.start];
            h.update(chunk);
            total_hashed += chunk.len;
        }
        if (sp.end > cursor) cursor = sp.end;
    }
    if (cursor < bytes.len) {
        const tail = bytes[cursor..];
        h.update(tail);
        total_hashed += tail.len;
    }
    h.update(std.mem.asBytes(&total_hashed));
    return h.final();
}

/// Hash the full backing `MTLBuffer` while skipping `excluded` byte spans.
/// Uses direct host memory for `MTLStorageModeShared` buffers; fails closed on
/// `MTLStorageModePrivate` buffers (`[src contents] == NULL`) because `qs_buffer_copy_to_host`
/// does not allocate an untracked staging buffer (#1028).
pub fn hashMetalBufferExcluding(
    queue_raw: *anyopaque,
    mtl_buf: *anyopaque,
    excluded: []const ByteSpan,
) Error!u64 {
    if (comptime !VERIFY_READONLY_INPUTS) return Error.UnsupportedOperation;
    const view = hal.metal.c.bufferViewForVerify(mtl_buf);
    if (view.len == 0) return hashBytesExcludingSpans(&.{}, excluded);
    if (view.ptr) |p| {
        return hashBytesExcludingSpans(p[0..view.len], excluded);
    }
    const tmp = std.heap.c_allocator.alloc(u8, view.len) catch return Error.OutOfMemory;
    defer std.heap.c_allocator.free(tmp);
    try hal.metal.c.copyBufferToHostForVerify(queue_raw, mtl_buf, tmp);
    return hashBytesExcludingSpans(tmp, excluded);
}

/// Return the total backing byte length of a Metal buffer in `-Dverify-readonly-inputs` mode.
pub fn metalBufferLenForVerify(mtl_buf: *anyopaque) usize {
    if (comptime !VERIFY_READONLY_INPUTS) return 0;
    return hal.metal.c.bufferViewForVerify(mtl_buf).len;
}

pub const VerifyBinding = struct {
    mtl_buf: *anyopaque,
    span_start: usize,
    span_end: usize,
    is_write: bool,
    slot: u32,
    name: []const u8,
};

fn collectExcludedSpans(
    bindings: []const VerifyBinding,
    target_buf: *anyopaque,
    out: *[types.MAX_METAL_BUFFERS]ByteSpan,
) []const ByteSpan {
    var n: usize = 0;
    for (bindings) |ob| {
        if (!ob.is_write or ob.mtl_buf != target_buf) continue;
        if (n < out.len) {
            out[n] = .{ .start = ob.span_start, .end = ob.span_end };
            n += 1;
        }
    }
    return out[0..n];
}

/// Snapshot before-kernel hashes for every read-only binding (`!is_write`) in `bindings`.
pub fn snapshotReadOnlyHashes(
    queue_raw: *anyopaque,
    bindings: []const VerifyBinding,
    out_hashes: []u64,
) Error!void {
    std.debug.assert(out_hashes.len >= bindings.len);
    for (bindings, 0..) |b, i| {
        if (b.is_write) {
            out_hashes[i] = 0;
            continue;
        }
        var excl: [types.MAX_METAL_BUFFERS]ByteSpan = undefined;
        const excl_slice = collectExcludedSpans(bindings, b.mtl_buf, &excl);
        out_hashes[i] = try hashMetalBufferExcluding(queue_raw, b.mtl_buf, excl_slice);
    }
}

/// Re-hash every read-only binding (`!is_write`) in `bindings` after an isolated custom-kernel
/// dispatch and fail with `Error.ImmutableBuffer` (logging kernel name + input name + slot) if
/// any byte outside declared-written/output spans changed.
pub fn checkReadOnlyHashes(
    queue_raw: *anyopaque,
    kernel_name: []const u8,
    bindings: []const VerifyBinding,
    before_hashes: []const u64,
) Error!void {
    std.debug.assert(before_hashes.len >= bindings.len);
    const kname = if (kernel_name.len > 0) kernel_name else "<custom_kernel>";
    for (bindings, 0..) |b, i| {
        if (b.is_write) continue;
        var excl: [types.MAX_METAL_BUFFERS]ByteSpan = undefined;
        const excl_slice = collectExcludedSpans(bindings, b.mtl_buf, &excl);
        const after = try hashMetalBufferExcluding(queue_raw, b.mtl_buf, excl_slice);
        if (after != before_hashes[i]) {
            const iname = if (b.name.len > 0) b.name else "<unnamed>";
            std.log.warn(
                "quicksilver: verify-readonly-inputs FAILED: kernel='{s}' input='{s}' slot={d} buf={*} before=0x{x:0>16} after=0x{x:0>16}",
                .{ kname, iname, b.slot, b.mtl_buf, before_hashes[i], after },
            );
            return Error.ImmutableBuffer;
        }
    }
}
