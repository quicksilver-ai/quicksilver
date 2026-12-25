// SPDX-License-Identifier: Apache-2.0
//! Single-owner KLD prompt-logits dump writer (`MSLGT001` format) for `quickengine` and
//! engine plugins (`qwen4`, etc.).
//!
//! File format (compatible with `kld_llamacpp.py` / `kld_pair.py` / mlx-serve 485a2113e):
//! - Appends one record per prefill chunk:
//!   - `magic[8]`: `"MSLGT001"`
//!   - `rows`: little-endian `u32` (number of prompt positions in this record)
//!   - `vocab`: little-endian `u32` (vocabulary size)
//!   - `logits`: `rows * vocab` little-endian `f32` values (row `r` is the next-token
//!     distribution after feeding prompt position `chunk_start + r`).
//! - For a prompt of `N` tokens, the chunks together write exactly `N - 1` rows covering
//!   positions `0 .. N - 2` (omitting only the final prompt token's decode-step-0 row).
//! - All file opens go through `fsopen` with mode `0600` and `O_NOFOLLOW`:
//!   - Startup (`validatePath`) refuses symlinks, non-regular files, non-empty existing files,
//!     and existing files with permissions wider than `0600`.
//!   - Write errors roll back partial records inside `fsopen.appendChunks` and propagate to fail
//!     the request; callers truncate back to the pre-request file size on error or cancellation.
//!   - Engines that return only the last prefill row are refused clearly on the first echoed
//!     request naming the engine.

const std = @import("std");
const builtin = @import("builtin");
const fsopen = @import("fsopen");

const Allocator = std.mem.Allocator;

pub const MAGIC: *const [8]u8 = "MSLGT001";
pub const HEADER_BYTES: usize = 16;
pub const FILE_MODE: u32 = 0o600;

pub const Error = fsopen.Error || error{
    InvalidPath,
    InvalidShape,
    InvalidFormat,
    FileNotEmpty,
    ModeTooWide,
};

/// Validates and creates (if absent) the prompt-logits dump file with mode `0600` via `fsopen`,
/// refusing symlinks, directories, existing non-empty files, and existing files with permissions
/// wider than `0600` fail-closed at engine `open()`.
pub fn validatePath(allocator: Allocator, path: []const u8) Error!void {
    if (path.len == 0) return error.InvalidPath;
    const st = try fsopen.openOutputEmptyOrCreate(allocator, fsopen.CWD, path, FILE_MODE, .{
        .source = .output,
        .max_bytes = 0,
    });
    if (st.size > 0) return error.FileNotEmpty;
    if ((st.mode & 0o177) != 0) return error.ModeTooWide;
}

/// Returns the current byte size of the regular prompt-logits dump file (refusing symlinks
/// and non-regular targets) so callers can record the pre-request rollback watermark.
pub fn currentSize(allocator: Allocator, path: []const u8) Error!u64 {
    if (path.len == 0) return error.InvalidPath;
    const st = try fsopen.statOutput(allocator, fsopen.CWD, path, .{
        .source = .output,
        .max_bytes = 0,
    });
    return st.size;
}

/// Truncates the regular prompt-logits dump file back to `size` bytes (used on request error
/// or cancellation so partial or multi-chunk writes from an aborted request never corrupt the
/// dump stream). Refuses symlinks and non-regular targets.
pub fn truncateTo(allocator: Allocator, path: []const u8, size: u64) Error!void {
    if (path.len == 0) return error.InvalidPath;
    try fsopen.truncateRegular(allocator, fsopen.CWD, path, size, .{
        .source = .output,
        .max_bytes = 0,
    });
}

/// Appends one `MSLGT001` record of `rows` x `vocab` little-endian `f32` logits to `path`.
/// If `rows == 0`, performs no I/O and succeeds.
pub fn appendRows(
    allocator: Allocator,
    path: []const u8,
    rows: u32,
    vocab: u32,
    logits: []const f32,
) Error!void {
    if (path.len == 0) return error.InvalidPath;
    if (vocab == 0) return error.InvalidShape;
    const expected_elems = std.math.mul(usize, @as(usize, rows), @as(usize, vocab)) catch return error.InvalidShape;
    if (logits.len != expected_elems) return error.InvalidShape;
    if (rows == 0) return;

    var header: [HEADER_BYTES]u8 = undefined;
    @memcpy(header[0..8], MAGIC);
    std.mem.writeInt(u32, header[8..12], rows, .little);
    std.mem.writeInt(u32, header[12..16], vocab, .little);

    var swapped_buf: ?[]u8 = null;
    defer if (swapped_buf) |b| allocator.free(b);

    const payload: []const u8 = if (comptime builtin.cpu.arch.endian() == .little)
        std.mem.sliceAsBytes(logits)
    else blk: {
        const payload_bytes = std.math.mul(usize, expected_elems, @sizeOf(f32)) catch return error.InvalidShape;
        const buf = try allocator.alloc(u8, payload_bytes);
        swapped_buf = buf;
        for (logits, 0..) |v, i| {
            std.mem.writeInt(u32, buf[i * 4 ..][0..4], @bitCast(v), .little);
        }
        break :blk buf;
    };
    try fsopen.appendChunks(allocator, fsopen.CWD, path, &.{ &header, payload }, FILE_MODE, .{
        .source = .output,
        .max_bytes = 0,
    });
}

/// Computes the exact number of rows from prefill chunk `[chunk_start .. chunk_start + chunk_len)`
/// that fall in `0 .. prompt_len - 2` (omitting only the final prompt token `prompt_len - 1`).
pub fn chunkDumpRowCount(prompt_len: u32, chunk_start: u32, chunk_len: u32) u32 {
    if (prompt_len <= 1 or chunk_len == 0) return 0;
    const limit = prompt_len - 1;
    if (chunk_start >= limit) return 0;
    const chunk_end = chunk_start +| chunk_len;
    const dump_end = @min(chunk_end, limit);
    return dump_end - chunk_start;
}

/// Single-owner prefill chunk writer: given all `chunk_len * vocab` f32 logits produced for
/// prompt positions `[chunk_start .. chunk_start + chunk_len)` of a prompt of length
/// `prompt_len`, appends the subset belonging to `0 .. prompt_len - 2` as one `MSLGT001` record
/// and returns the number of rows written.
pub fn appendPrefillChunk(
    allocator: Allocator,
    path: []const u8,
    prompt_len: u32,
    chunk_start: u32,
    chunk_len: u32,
    vocab: u32,
    chunk_logits: []const f32,
) Error!u32 {
    if (vocab == 0) return error.InvalidShape;
    const expected_chunk_elems = std.math.mul(usize, @as(usize, chunk_len), @as(usize, vocab)) catch return error.InvalidShape;
    if (chunk_logits.len < expected_chunk_elems) return error.InvalidShape;

    const rows = chunkDumpRowCount(prompt_len, chunk_start, chunk_len);
    if (rows == 0) return 0;

    const dump_elems = std.math.mul(usize, @as(usize, rows), @as(usize, vocab)) catch return error.InvalidShape;
    try appendRows(allocator, path, rows, vocab, chunk_logits[0..dump_elems]);
    return rows;
}

pub const LoadedDump = struct {
    rows: u32,
    vocab: u32,
    logits: []f32,

    pub fn deinit(self: *LoadedDump, allocator: Allocator) void {
        allocator.free(self.logits);
        self.* = undefined;
    }
};

/// Reads and concatenates all `MSLGT001` records from a dump file (used for parity & contract tests).
pub fn readAllAlloc(allocator: Allocator, path: []const u8, max_bytes: usize) Error!LoadedDump {
    const raw = try fsopen.readAlloc(allocator, fsopen.CWD, path, .{
        .source = .output,
        .max_bytes = max_bytes,
    });
    defer allocator.free(raw);

    var off: usize = 0;
    var vocab: u32 = 0;
    var total_rows: u32 = 0;
    var out: std.ArrayList(f32) = .empty;
    errdefer out.deinit(allocator);

    while (off < raw.len) {
        if (raw.len - off < HEADER_BYTES) return error.InvalidFormat;
        if (!std.mem.eql(u8, raw[off .. off + 8], MAGIC)) return error.InvalidFormat;
        const n = std.mem.readInt(u32, raw[off + 8 ..][0..4], .little);
        const v = std.mem.readInt(u32, raw[off + 12 ..][0..4], .little);
        off += HEADER_BYTES;
        if (v == 0) return error.InvalidFormat;
        if (vocab == 0) {
            vocab = v;
        } else if (vocab != v) {
            return error.InvalidFormat;
        }
        const elems = std.math.mul(usize, @as(usize, n), @as(usize, v)) catch return error.InvalidFormat;
        const payload_bytes = std.math.mul(usize, elems, @sizeOf(f32)) catch return error.InvalidFormat;
        if (raw.len - off < payload_bytes) return error.InvalidFormat;
        try out.ensureUnusedCapacity(allocator, elems);
        for (0..elems) |i| {
            const bits = std.mem.readInt(u32, raw[off + i * 4 ..][0..4], .little);
            out.appendAssumeCapacity(@bitCast(bits));
        }
        off += payload_bytes;
        total_rows = std.math.add(u32, total_rows, n) catch return error.InvalidFormat;
    }

    return .{
        .rows = total_rows,
        .vocab = vocab,
        .logits = try out.toOwnedSlice(allocator),
    };
}
