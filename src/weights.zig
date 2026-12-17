//! Zero-copy `mmap` Safetensors weight loader for Quicksilver (`Phase 4` + Sharded Models).
//!
//! Maps `.safetensors` files directly via `mmap(PROT_READ, MAP_PRIVATE)` (16 KB page-aligned
//! on Apple Silicon) and exposes every tensor straight to `WrapCache` with ZERO host copies
//! and ZERO intermediate allocations — cutting cold model load latency to OS page-table setup.
//!
//! Supports:
//! - Single `.safetensors` files (`SafetensorsFile` and `ShardedSafetensors.openSingleFile`)
//! - Multi-shard HuggingFace directories with `model.safetensors.index.json` (`ShardedSafetensors.openDir`)
//! - Single-file model directories (`model.safetensors` or single `*.safetensors` fallback)
//! - Whole-shard residency registration (`ShardedSafetensors.makeAllShardsResident`) so every
//!   tensor view sub-slices the same page-aligned shard `MTLBuffer` in `WrapCache`.

const std = @import("std");
const qf = @import("quickformats");
const types = @import("types.zig");
const device = @import("device.zig");
const buffer = @import("buffer.zig");

const Allocator = std.mem.Allocator;
const Error = types.Error;
const DType = types.DType;
const Tensor = types.Tensor;

pub const MAX_HEADER_BYTES: usize = qf.safetensors_meta.MAX_HEADER_BYTES;
pub const MAX_INDEX_BYTES: usize = 64 * 1024 * 1024;
pub const INDEX_FILENAME: []const u8 = "model.safetensors.index.json";
pub const SINGLE_MODEL_FILENAME: []const u8 = "model.safetensors";

/// Safetensors dtype tag owned by `quickformats` (including FP8 E4M3/E5M2 and F64,
/// which have no exact `qs.DType`). `dtype` on `TensorMeta` is `null` for those tags
/// so consumers never mistake FP8 bytes for `uint8` integers; callers that need the
/// exact tag read `raw_dtype` or call `dtypeTagToDType(tag)`.
pub const DTypeTag = qf.DTypeTag;

/// Exact `qs.DType` view of a Safetensors dtype tag, or `null` for FP8/F64.
pub fn dtypeTagToDType(tag: DTypeTag) ?DType {
    return switch (tag) {
        .bool_ => .bool_,
        .uint8 => .uint8,
        .uint16 => .uint16,
        .uint32 => .uint32,
        .uint64 => .uint64,
        .int8 => .int8,
        .int16 => .int16,
        .int32 => .int32,
        .int64 => .int64,
        .float16 => .float16,
        .float32 => .float32,
        .bfloat16 => .bfloat16,
        .f8_e4m3, .f8_e5m2, .float64 => null,
    };
}

pub const TensorMeta = struct {
    name: []u8,
    /// Quicksilver tensor dtype when the Safetensors tag has an exact `qs.DType`
    /// equivalent. `null` for FP8 (`F8_E4M3`/`F8_E5M2`) and `F64`, where only
    /// `raw_dtype` describes the stored bytes.
    dtype: ?DType = null,
    raw_dtype: DTypeTag,
    shape: [types.MAX_DIMS]i32 = @splat(0),
    ndim: u8 = 0,
    data_start: usize = 0,
    data_end: usize = 0,
};

fn headerError(err: qf.safetensors_meta.Error) Error {
    return switch (err) {
        error.InvalidDType => Error.InvalidDType,
        error.InvalidHeader, error.InvalidShape => Error.InvalidShape,
        error.OutOfMemory => Error.OutOfMemory,
    };
}

/// Validates that a shard filename from `model.safetensors.index.json` is a bare filename
/// with no path traversal (`..`), path separators (`/` or `\`), or embedded NUL bytes.
pub fn isSafeShardFilename(name: []const u8) bool {
    if (name.len == 0) return false;
    if (std.mem.eql(u8, name, ".") or std.mem.eql(u8, name, "..")) return false;
    if (std.mem.indexOf(u8, name, "..") != null) return false;
    for (name) |ch| {
        if (ch == '/' or ch == '\\' or ch == 0) return false;
    }
    return true;
}

/// Explicit memory budget for open-time admission. A zero `limit_bytes` (an unknown or
/// unset device budget) fails closed; a caller that truly wants no limit must say so with
/// `.explicit_unlimited`.
pub const MemoryBudget = union(enum) {
    limit_bytes: u64,
    explicit_unlimited: void,
};

/// Structured memory-budget admission diagnostic: exact checkpoint bytes required against
/// the device budget. `explicit_unlimited` marks the opt-out path; otherwise a zero
/// `budget_bytes` is a refused unknown budget.
pub const MemoryAdmission = struct {
    required_bytes: u64 = 0,
    budget_bytes: u64 = 0,
    explicit_unlimited: bool = false,
    /// True when the shard-size sum overflowed `u64` (always refused, `required_bytes = maxInt(u64)`).
    overflowed: bool = false,

    pub fn fits(self: MemoryAdmission) bool {
        if (self.overflowed) return false;
        return self.explicit_unlimited or (self.budget_bytes > 0 and self.required_bytes <= self.budget_bytes);
    }

    pub fn deficitBytes(self: MemoryAdmission) u64 {
        if (self.required_bytes > self.budget_bytes) {
            return self.required_bytes - self.budget_bytes;
        }
        return 0;
    }

    pub fn formatDiagnostic(self: MemoryAdmission, buf: []u8) []const u8 {
        if (self.fits()) {
            return std.fmt.bufPrint(
                buf,
                "memory budget ok: required_bytes={d} budget_bytes={d}",
                .{
                    self.required_bytes,
                    if (self.explicit_unlimited) std.math.maxInt(u64) else self.budget_bytes,
                },
            ) catch "memory budget ok";
        }
        return std.fmt.bufPrint(
            buf,
            "memory budget exceeded: required_bytes={d} budget_bytes={d} deficit_bytes={d}",
            .{ self.required_bytes, self.budget_bytes, self.deficitBytes() },
        ) catch "memory budget exceeded";
    }
};

/// Validates `required_bytes` against `budget`. `.limit_bytes = 0` refuses (fail-closed:
/// an unknown budget is never treated as unlimited); `.explicit_unlimited` admits. Populates
/// `out_diag` (when non-null) on both pass and fail; returns `Error.MemoryBudgetExceeded` on refusal.
pub fn checkMemoryBudget(
    required_bytes: u64,
    budget: MemoryBudget,
    out_diag: ?*MemoryAdmission,
) Error!void {
    switch (budget) {
        .explicit_unlimited => {
            if (out_diag) |diag| diag.* = .{ .required_bytes = required_bytes, .explicit_unlimited = true };
        },
        .limit_bytes => |limit| {
            const admission: MemoryAdmission = .{
                .required_bytes = required_bytes,
                .budget_bytes = limit,
            };
            if (out_diag) |diag| diag.* = admission;
            if (limit == 0 or required_bytes > limit) return Error.MemoryBudgetExceeded;
        },
    }
}

/// Fails closed for a shard-size sum that overflowed `u64`: `MemoryBudgetExceeded` with
/// `required_bytes = maxInt(u64)` and the budget that was exceeded.
fn checkOverflowedMemoryBudget(budget: MemoryBudget, out_diag: ?*MemoryAdmission) Error {
    const limit: u64 = switch (budget) {
        .limit_bytes => |l| l,
        .explicit_unlimited => 0,
    };
    if (out_diag) |diag| diag.* = .{ .required_bytes = std.math.maxInt(u64), .budget_bytes = limit, .overflowed = true };
    return Error.MemoryBudgetExceeded;
}

/// Computes the largest `wrap_page_size`-aligned chunk size `<= max_buffer_bytes` for wrapping a
/// mapped shard into one (or more) backend buffers without exceeding device buffer length limits.
/// `host_page_size` is the actual host VM page granularity: when it is smaller than
/// `wrap_page_size`, one wrap page of alignment slack is reserved so page-rounded wrap bounds
/// never exceed `max_buffer_bytes`. Both page sizes are data (from the device profile) validated
/// fail-closed (`Error.InvalidShape`).
pub fn shardChunkLimitFor(
    max_buffer_bytes: u64,
    wrap_page_size: usize,
    host_page_size: usize,
) Error!usize {
    const wrap_ps = try types.validatePageSize(wrap_page_size, types.MIN_PAGE_SIZE);
    const host_ps = try types.validatePageSize(host_page_size, types.MIN_PAGE_SIZE);
    if (max_buffer_bytes == 0) return std.math.maxInt(usize);
    const casted = std.math.cast(usize, max_buffer_bytes) orelse std.math.maxInt(usize);
    var aligned = types.alignDown(casted, wrap_ps);
    if (host_ps < wrap_ps and aligned >= 2 * wrap_ps) {
        aligned -= wrap_ps;
    }
    return if (aligned == 0) wrap_ps else aligned;
}

/// Chunk limit for wrapping tensors through `wraps`: aligned to the wrap page size with the
/// host page size from the same profile taken as data.
fn shardChunkLimit(dev: device.Device, wraps: *const buffer.WrapCache) Error!usize {
    return shardChunkLimitFor(dev.info.max_buffer_bytes, wraps.page_size, wraps.host_page_size);
}

fn joinDirFile(allocator: Allocator, dir_path: []const u8, file_name: []const u8) Error![]u8 {
    if (dir_path.len > 0 and dir_path[dir_path.len - 1] == '/') {
        return std.fmt.allocPrint(allocator, "{s}{s}", .{ dir_path, file_name }) catch return Error.OutOfMemory;
    }
    return std.fmt.allocPrint(allocator, "{s}/{s}", .{ dir_path, file_name }) catch return Error.OutOfMemory;
}

fn strLessThan(_: void, a: []const u8, b: []const u8) bool {
    return std.mem.lessThan(u8, a, b);
}

/// Reads a regular file into an allocated buffer bounded by `max_bytes`.
/// Returns `null` ONLY if the path does not exist (`FileNotFound`).
fn readRegularFileIfExists(allocator: Allocator, path: []const u8, max_bytes: usize) Error!?[]u8 {
    if (path.len == 0 or std.mem.indexOfScalar(u8, path, 0) != null) return Error.InvalidShape;
    const path_z = allocator.dupeSentinel(u8, path, 0) catch return Error.OutOfMemory;
    defer allocator.free(path_z);

    const fd = std.posix.openatZ(
        std.posix.AT.FDCWD,
        path_z,
        .{ .ACCMODE = .RDONLY, .CLOEXEC = true, .NONBLOCK = true },
        0,
    ) catch |err| switch (err) {
        error.FileNotFound => return null,
        else => return Error.BufferWrapFailed,
    };
    defer _ = std.c.close(fd);

    var st: std.c.Stat = undefined;
    if (std.c.fstat(fd, &st) != 0) return Error.BufferWrapFailed;
    if ((st.mode & std.c.S.IFMT) != std.c.S.IFREG) return Error.InvalidShape;
    if (st.size < 0) return Error.InvalidShape;
    const hint_len: usize = std.math.cast(usize, st.size) orelse return Error.InvalidShape;
    if (hint_len > max_bytes) return Error.InvalidShape;

    var out: std.ArrayListUnmanaged(u8) = .empty;
    errdefer out.deinit(allocator);
    if (hint_len > 0) {
        out.ensureTotalCapacity(allocator, hint_len) catch return Error.OutOfMemory;
    }

    var chunk: [16384]u8 = undefined;
    while (true) {
        const n = std.posix.read(fd, &chunk) catch return Error.BufferWrapFailed;
        if (n == 0) break;
        if (n > max_bytes - out.items.len) return Error.InvalidShape;
        out.appendSlice(allocator, chunk[0..n]) catch return Error.OutOfMemory;
    }
    const owned = out.toOwnedSlice(allocator) catch return Error.OutOfMemory;
    return owned;
}

/// Memory-mapped `.safetensors` file (or in-memory buffer for unit tests).
pub const SafetensorsFile = struct {
    allocator: Allocator,
    data: []align(std.heap.page_size_min) const u8,
    is_mmap: bool,
    data_base_offset: usize,
    entries: std.StringHashMapUnmanaged(TensorMeta) = .empty,
    /// String key/value pairs from the Safetensors header `"__metadata__"` object.
    metadata: std.StringHashMapUnmanaged([]u8) = .empty,

    /// Parse safetensors header directly from an already-mapped or in-memory byte slice.
    /// Header JSON, dtype tags, and `__metadata__` validation are owned by
    /// `quickformats.containers.safetensors_meta`; this function only copies the parsed
    /// header into the transport/mmap form used by `SafetensorsFile`.
    pub fn parseBuffer(
        allocator: Allocator,
        buf: []align(std.heap.page_size_min) const u8,
        is_mmap: bool,
    ) Error!SafetensorsFile {
        var header = qf.safetensors_meta.parseHeader(allocator, buf) catch |err| return headerError(err);
        defer header.deinit();

        const data_base = std.math.cast(usize, header.data_base_offset) orelse return Error.InvalidShape;
        var self: SafetensorsFile = .{
            .allocator = allocator,
            .data = buf,
            .is_mmap = is_mmap,
            .data_base_offset = data_base,
        };
        errdefer self.deinitEntriesOnly();

        var mit = header.metadata.iterator();
        while (mit.next()) |kv| {
            const mkey = allocator.dupe(u8, kv.key_ptr.*) catch return Error.OutOfMemory;
            errdefer allocator.free(mkey);
            const mval = allocator.dupe(u8, kv.value_ptr.*) catch return Error.OutOfMemory;
            errdefer allocator.free(mval);
            self.metadata.put(allocator, mkey, mval) catch return Error.OutOfMemory;
        }

        for (header.tensors) |t| {
            if (t.shape.len > types.MAX_DIMS) return Error.InvalidShape;
            var meta: TensorMeta = .{
                .name = undefined,
                .dtype = dtypeTagToDType(t.dtype),
                .raw_dtype = t.dtype,
                .ndim = @intCast(t.shape.len),
            };
            for (t.shape, 0..) |dim, i| {
                meta.shape[i] = std.math.cast(i32, dim) orelse return Error.InvalidShape;
            }
            meta.data_start = std.math.cast(usize, t.data_start) orelse return Error.InvalidShape;
            meta.data_end = std.math.cast(usize, t.data_end) orelse return Error.InvalidShape;
            meta.name = allocator.dupe(u8, t.name) catch return Error.OutOfMemory;
            errdefer allocator.free(meta.name);
            if (self.entries.contains(meta.name)) return Error.InvalidShape;
            self.entries.put(allocator, meta.name, meta) catch return Error.OutOfMemory;
        }
        return self;
    }

    const OpenedFile = struct {
        fd: std.posix.fd_t,
        size: u64,
    };

    /// Opens a regular file read-only and returns its exact size from `fstat`.
    /// Returns `null` ONLY when the path does not exist (`FileNotFound`).
    fn openRegularFileFd(allocator: Allocator, path: []const u8) Error!?OpenedFile {
        if (path.len == 0 or std.mem.indexOfScalar(u8, path, 0) != null) return Error.InvalidShape;
        const path_z = allocator.dupeSentinel(u8, path, 0) catch return Error.OutOfMemory;
        defer allocator.free(path_z);

        const fd = std.posix.openatZ(
            std.posix.AT.FDCWD,
            path_z,
            .{ .ACCMODE = .RDONLY, .CLOEXEC = true, .NONBLOCK = true },
            0,
        ) catch |err| switch (err) {
            error.FileNotFound => return null,
            else => return Error.BufferWrapFailed,
        };
        errdefer _ = std.c.close(fd);

        var st: std.c.Stat = undefined;
        if (std.c.fstat(fd, &st) != 0) return Error.BufferWrapFailed;
        // Verify regular file before calling mmap (directories/pipes return EINVAL -> panic).
        if ((st.mode & std.c.S.IFMT) != std.c.S.IFREG) return Error.InvalidShape;
        if (st.size < 8) return Error.InvalidShape;
        const size: u64 = std.math.cast(u64, st.size) orelse return Error.InvalidShape;
        return .{ .fd = fd, .size = size };
    }

    /// Maps an already-open, already-admitted regular file `fd` of `file_len` bytes and parses
    /// its header. The caller closes `fd` afterwards; the mapping holds its own reference.
    fn mmapAndParseOpenedFd(
        allocator: Allocator,
        fd: std.posix.fd_t,
        file_len: u64,
    ) Error!SafetensorsFile {
        const len: usize = std.math.cast(usize, file_len) orelse return Error.InvalidShape;
        const mapped = std.posix.mmap(
            null,
            len,
            .{ .READ = true },
            .{ .TYPE = .PRIVATE },
            fd,
            0,
        ) catch return Error.BufferWrapFailed;
        errdefer std.posix.munmap(mapped);

        if (resolveMmapWillneedEnabled()) {
            std.posix.madvise(mapped.ptr, len, std.posix.MADV.WILLNEED) catch {};
        }

        return try parseBuffer(allocator, mapped, true);
    }

    fn openIfExistsWithBudget(
        allocator: Allocator,
        path: []const u8,
        budget: MemoryBudget,
        out_diag: ?*MemoryAdmission,
    ) Error!?SafetensorsFile {
        const opened = (try openRegularFileFd(allocator, path)) orelse return null;
        defer _ = std.c.close(opened.fd);

        try checkMemoryBudget(opened.size, budget, out_diag);
        return try mmapAndParseOpenedFd(allocator, opened.fd, opened.size);
    }

    /// Open and `mmap(PROT_READ, MAP_PRIVATE)` a `.safetensors` file on disk with zero copy
    /// (legacy unlimited path until production callers switch to a device budget).
    pub fn open(allocator: Allocator, path: []const u8) Error!SafetensorsFile {
        return (try openIfExistsWithBudget(allocator, path, .explicit_unlimited, null)) orelse Error.BufferWrapFailed;
    }

    /// Open and map a `.safetensors` file only when its exact `fstat` size fits `budget`.
    /// The budget check runs on the already-open fd before `mmap`, so a refused file returns
    /// `Error.MemoryBudgetExceeded` with a populated `out_diag` and zero mappings.
    pub fn openWithBudget(
        allocator: Allocator,
        path: []const u8,
        budget: MemoryBudget,
        out_diag: ?*MemoryAdmission,
    ) Error!SafetensorsFile {
        return (try openIfExistsWithBudget(allocator, path, budget, out_diag)) orelse Error.BufferWrapFailed;
    }

    /// Open a `.safetensors` file against the device's `recommended_working_set_bytes` budget.
    /// A device reporting 0 (unknown budget) fails closed with `Error.MemoryBudgetExceeded`.
    pub fn openForDevice(
        allocator: Allocator,
        path: []const u8,
        dev: device.Device,
        out_diag: ?*MemoryAdmission,
    ) Error!SafetensorsFile {
        return openWithBudget(allocator, path, .{ .limit_bytes = dev.info.recommended_working_set_bytes }, out_diag);
    }

    fn deinitEntriesOnly(self: *SafetensorsFile) void {
        var it = self.entries.valueIterator();
        while (it.next()) |m| self.allocator.free(m.name);
        self.entries.deinit(self.allocator);
        self.entries = .empty;
        var mit = self.metadata.iterator();
        while (mit.next()) |kv| {
            self.allocator.free(kv.key_ptr.*);
            self.allocator.free(kv.value_ptr.*);
        }
        self.metadata.deinit(self.allocator);
        self.metadata = .empty;
    }

    /// Evict any `WrapCache` entries referencing this mapping (when `wraps != null`) and `munmap`.
    pub fn deinit(self: *SafetensorsFile, wraps: ?*buffer.WrapCache) void {
        if (wraps) |w| {
            if (self.data.len > 0) {
                w.invalidateRange(@ptrCast(self.data.ptr), self.data.len);
            }
        }
        self.deinitEntriesOnly();
        if (self.is_mmap and self.data.len > 0) {
            std.posix.munmap(self.data);
        }
        self.data = &.{};
        self.is_mmap = false;
    }

    pub fn tensorCount(self: *const SafetensorsFile) usize {
        return self.entries.count();
    }

    pub fn hasTensor(self: *const SafetensorsFile, name: []const u8) bool {
        return self.entries.contains(name);
    }

    pub fn getMeta(self: *const SafetensorsFile, name: []const u8) ?TensorMeta {
        return self.entries.get(name);
    }

    pub fn getMetadata(self: *const SafetensorsFile, key: []const u8) ?[]const u8 {
        return self.metadata.get(key);
    }

    pub fn getBytes(self: *const SafetensorsFile, name: []const u8) ?[]const u8 {
        const m = self.entries.get(name) orelse return null;
        const s = self.data_base_offset + m.data_start;
        const e = self.data_base_offset + m.data_end;
        return self.data[s..e];
    }

    /// Wrap tensor directly into a zero-copy GPU `Tensor` via `WrapCache` (0 host bytes copied!).
    /// Sub-slices the page-aligned shard chunk buffer in `WrapCache` so every tensor in the same
    /// shard shares the exact `MTLBuffer` registered by `makeResident` / `makeAllShardsResident`.
    pub fn wrapTensor(
        self: *const SafetensorsFile,
        dev: device.Device,
        wraps: *buffer.WrapCache,
        name: []const u8,
    ) Error!Tensor {
        const m = self.entries.get(name) orelse return Error.FunctionNotFound;
        const dt = m.dtype orelse return Error.UnsupportedDType;
        const abs_start = self.data_base_offset + m.data_start;
        const abs_end = self.data_base_offset + m.data_end;
        const raw_bytes = self.data[abs_start..abs_end];
        if (raw_bytes.len == 0) {
            return Tensor.initContiguous(null, 0, null, m.shape[0..m.ndim], dt);
        }

        const chunk_limit = try shardChunkLimit(dev, wraps);
        const chunk_idx = abs_start / chunk_limit;
        const chunk_start = chunk_idx * chunk_limit;
        const chunk_end = @min(self.data.len, chunk_start + chunk_limit);
        if (abs_end <= chunk_end) {
            const chunk_ptr: *const anyopaque = @ptrCast(self.data.ptr + chunk_start);
            const view = try wraps.wrapExternal(dev, chunk_ptr, chunk_end - chunk_start);
            return Tensor.initContiguous(
                view.mtl_buf,
                view.byte_offset + (abs_start - chunk_start),
                @ptrCast(@constCast(raw_bytes.ptr)),
                m.shape[0..m.ndim],
                dt,
            );
        }

        // Fallback for a tensor straddling a `max_buffer_bytes` chunk boundary.
        return wraps.wrapTensor(dev, @ptrCast(raw_bytes.ptr), m.shape[0..m.ndim], dt);
    }

    /// Alias for `wrapTensor` (preserved for existing callers).
    pub fn getGpuTensor(
        self: *const SafetensorsFile,
        dev: device.Device,
        wraps: *buffer.WrapCache,
        name: []const u8,
    ) Error!Tensor {
        return self.wrapTensor(dev, wraps, name);
    }

    /// Wraps this shard's entire mapped region into `WrapCache` (in `<= max_buffer_bytes`
    /// page-aligned chunks) and registers each wrapped buffer with `make_resident_fn`.
    /// Returns the number of wrapped buffer allocations registered.
    pub fn makeResident(
        self: *const SafetensorsFile,
        dev: device.Device,
        wraps: *buffer.WrapCache,
        queue_raw: ?*anyopaque,
        make_resident_fn: ?*const fn (?*anyopaque, *anyopaque) void,
    ) Error!usize {
        if (self.data.len == 0) return 0;
        const chunk_limit = try shardChunkLimit(dev, wraps);
        var wrapped_count: usize = 0;

        var off: usize = 0;
        while (off < self.data.len) {
            const chunk_len = @min(chunk_limit, self.data.len - off);
            const chunk_ptr: *const anyopaque = @ptrCast(self.data.ptr + off);
            const view = try wraps.wrapExternal(dev, chunk_ptr, chunk_len);
            if (make_resident_fn) |fn_ptr| {
                fn_ptr(queue_raw, view.mtl_buf);
            }
            wrapped_count += 1;
            off += chunk_len;
        }

        // If the shard had to be split into multiple chunks, also wrap and register any
        // non-empty tensor that straddles a chunk boundary.
        if (self.data.len > chunk_limit) {
            var it = self.entries.valueIterator();
            while (it.next()) |m| {
                if (m.data_end == m.data_start) continue;
                const abs_start = self.data_base_offset + m.data_start;
                const abs_end = self.data_base_offset + m.data_end;
                if ((abs_start / chunk_limit) != ((abs_end - 1) / chunk_limit)) {
                    const ptr: *const anyopaque = @ptrCast(self.data.ptr + abs_start);
                    const view = try wraps.wrapExternal(dev, ptr, abs_end - abs_start);
                    if (make_resident_fn) |fn_ptr| {
                        fn_ptr(queue_raw, view.mtl_buf);
                    }
                    wrapped_count += 1;
                }
            }
        }

        return wrapped_count;
    }
};

/// Multi-shard (or single-file) zero-copy `mmap` Safetensors model loader.
///
/// Supports:
/// - Sharded HuggingFace directories containing `model.safetensors.index.json`
/// - Single-file model directories (`model.safetensors`, or a sole `*.safetensors` file)
/// - Direct single `.safetensors` file paths via `openSingleFile`
pub const ShardedSafetensors = struct {
    pub const Entry = struct {
        shard_idx: usize,
        meta: TensorMeta,
    };

    pub const Iterator = std.StringHashMapUnmanaged(Entry).Iterator;

    allocator: Allocator,
    shards: []SafetensorsFile = &.{},
    index: std.StringHashMapUnmanaged(Entry) = .empty,

    /// Open a model directory:
    /// 1. If `<dir_path>/model.safetensors.index.json` exists, parses `"weight_map"`, validates
    ///    all shard filenames (rejecting path traversal `..` or `/` / `\`), mmaps each unique
    ///    shard in deterministic sorted order, and indexes every tensor -> `(shard_idx, meta)`.
    /// 2. Otherwise falls back to `<dir_path>/model.safetensors`.
    /// 3. Otherwise scans `<dir_path>` for a single `*.safetensors` file (rejecting ambiguous
    ///    multi-file directories missing an index file with `Error.InvalidShape`).
    /// Legacy unlimited path until production callers switch to the device budget.
    pub fn openDir(allocator: Allocator, dir_path: []const u8) Error!ShardedSafetensors {
        return openDirWithBudget(allocator, dir_path, .explicit_unlimited, null);
    }

    /// Open a model directory against the device's `recommended_working_set_bytes` budget.
    /// A device reporting 0 (unknown budget) fails closed with `Error.MemoryBudgetExceeded`.
    pub fn openDirForDevice(
        allocator: Allocator,
        dir_path: []const u8,
        dev: device.Device,
        out_diag: ?*MemoryAdmission,
    ) Error!ShardedSafetensors {
        return openDirWithBudget(allocator, dir_path, .{ .limit_bytes = dev.info.recommended_working_set_bytes }, out_diag);
    }

    /// Open a model directory only when the total exact byte size of every shard fits `budget`.
    /// Shards are opened once, their `fstat` sizes summed before any `mmap`, and the same open
    /// descriptors are mapped (no reopen by path). An over-budget or zero-budget (`.limit_bytes = 0`)
    /// checkpoint fails closed with `Error.MemoryBudgetExceeded` and a populated `out_diag`
    /// (required bytes, budget bytes, deficit) with zero mappings.
    pub fn openDirWithBudget(
        allocator: Allocator,
        dir_path: []const u8,
        budget: MemoryBudget,
        out_diag: ?*MemoryAdmission,
    ) Error!ShardedSafetensors {
        if (dir_path.len == 0 or std.mem.indexOfScalar(u8, dir_path, 0) != null) {
            return Error.InvalidShape;
        }

        // 1. Check `<dir_path>/model.safetensors.index.json` first.
        const index_path = try joinDirFile(allocator, dir_path, INDEX_FILENAME);
        defer allocator.free(index_path);
        if (try readRegularFileIfExists(allocator, index_path, MAX_INDEX_BYTES)) |index_bytes| {
            defer allocator.free(index_bytes);
            return openFromIndexJsonWithBudget(allocator, dir_path, index_bytes, budget, out_diag);
        }

        // 2. Fall back to `<dir_path>/model.safetensors`.
        const model_path = try joinDirFile(allocator, dir_path, SINGLE_MODEL_FILENAME);
        defer allocator.free(model_path);
        if (try SafetensorsFile.openIfExistsWithBudget(allocator, model_path, budget, out_diag)) |single_sf| {
            var owned_sf = single_sf;
            errdefer owned_sf.deinit(null);
            return fromSingleShard(allocator, owned_sf);
        }

        // 3. Fall back to a sole `*.safetensors` file in `dir_path`.
        const dir_z = allocator.dupeSentinel(u8, dir_path, 0) catch return Error.OutOfMemory;
        defer allocator.free(dir_z);

        const dir = std.c.opendir(dir_z.ptr) orelse return Error.BufferWrapFailed;
        defer _ = std.c.closedir(dir);

        var found_name: ?[]u8 = null;
        defer if (found_name) |f| allocator.free(f);

        while (std.c.readdir(dir)) |ent| {
            if (ent.type == std.c.DT.DIR) continue;
            const entry_name = std.mem.sliceTo(&ent.name, 0);
            if (std.mem.eql(u8, entry_name, ".") or std.mem.eql(u8, entry_name, "..")) continue;
            if (!std.mem.endsWith(u8, entry_name, ".safetensors")) continue;
            if (found_name != null) {
                // Ambiguous multi-shard directory without `model.safetensors.index.json`.
                return Error.InvalidShape;
            }
            found_name = allocator.dupe(u8, entry_name) catch return Error.OutOfMemory;
        }

        const single_name = found_name orelse return Error.BufferWrapFailed;
        const single_path = try joinDirFile(allocator, dir_path, single_name);
        defer allocator.free(single_path);
        return openSingleFileWithBudget(allocator, single_path, budget, out_diag);
    }

    /// Open a single `.safetensors` file directly (e.g. DFlash2 or single-shard models).
    /// Legacy unlimited path until production callers switch to the device budget.
    pub fn openSingleFile(allocator: Allocator, file_path: []const u8) Error!ShardedSafetensors {
        return openSingleFileWithBudget(allocator, file_path, .explicit_unlimited, null);
    }

    /// Open a single `.safetensors` file against the device's `recommended_working_set_bytes`
    /// budget. A device reporting 0 (unknown budget) fails closed.
    pub fn openSingleFileForDevice(
        allocator: Allocator,
        file_path: []const u8,
        dev: device.Device,
        out_diag: ?*MemoryAdmission,
    ) Error!ShardedSafetensors {
        return openSingleFileWithBudget(allocator, file_path, .{ .limit_bytes = dev.info.recommended_working_set_bytes }, out_diag);
    }

    /// Single-file open with an open-time memory budget check on the already-open fd before mapping.
    pub fn openSingleFileWithBudget(
        allocator: Allocator,
        file_path: []const u8,
        budget: MemoryBudget,
        out_diag: ?*MemoryAdmission,
    ) Error!ShardedSafetensors {
        var sf = try SafetensorsFile.openWithBudget(allocator, file_path, budget, out_diag);
        errdefer sf.deinit(null);
        return fromSingleShard(allocator, sf);
    }

    /// Build a `ShardedSafetensors` from in-memory page-aligned shard buffers (useful for
    /// unit tests and synthetic fixtures). Rejects duplicate tensor names across shards.
    pub fn parseFromBuffers(
        allocator: Allocator,
        bufs: []const []align(std.heap.page_size_min) const u8,
    ) Error!ShardedSafetensors {
        if (bufs.len == 0) return Error.InvalidShape;

        var shards_list: std.ArrayListUnmanaged(SafetensorsFile) = .empty;
        errdefer {
            for (shards_list.items) |*s| s.deinit(null);
            shards_list.deinit(allocator);
        }
        shards_list.ensureTotalCapacity(allocator, bufs.len) catch return Error.OutOfMemory;

        var total_tensors: usize = 0;
        for (bufs) |b| {
            const sf = try SafetensorsFile.parseBuffer(allocator, b, false);
            total_tensors += sf.tensorCount();
            shards_list.appendAssumeCapacity(sf);
        }

        var idx: std.StringHashMapUnmanaged(Entry) = .empty;
        errdefer idx.deinit(allocator);
        if (total_tensors > 0) {
            const cap = std.math.cast(u32, total_tensors) orelse return Error.OutOfMemory;
            idx.ensureTotalCapacity(allocator, cap) catch return Error.OutOfMemory;
        }

        for (shards_list.items, 0..) |*sf, shard_idx| {
            var it = sf.entries.valueIterator();
            while (it.next()) |m| {
                const gop = idx.getOrPut(allocator, m.name) catch return Error.OutOfMemory;
                if (gop.found_existing) return Error.InvalidShape;
                gop.value_ptr.* = .{ .shard_idx = shard_idx, .meta = m.* };
            }
        }

        const owned_shards = shards_list.toOwnedSlice(allocator) catch return Error.OutOfMemory;
        return .{
            .allocator = allocator,
            .shards = owned_shards,
            .index = idx,
        };
    }

    /// Source of shard `SafetensorsFile`s for a `weight_map`: opens/parses every unique shard
    /// name, admits the summed exact byte size against `budget` before any mapping, and returns
    /// a caller-owned slice in `names` order. Exposed as a seam so tests can count mappings and
    /// drive overflow sizes.
    pub const ShardSource = struct {
        ctx: *anyopaque,
        /// Must return `Error.MemoryBudgetExceeded` on refusal with `out_diag` populated and
        /// zero shards mapped.
        openShardsFn: *const fn (
            ctx: *anyopaque,
            allocator: Allocator,
            names: []const []const u8,
            budget: MemoryBudget,
            out_diag: ?*MemoryAdmission,
        ) Error![]SafetensorsFile,
    };

    /// Parse a `model.safetensors.index.json` payload against in-memory named shard buffers.
    /// Exercises the exact same `weight_map` parser, path-traversal validator, and tensor
    /// consistency checks as `openDir`.
    pub fn parseFromIndexAndBuffers(
        allocator: Allocator,
        index_json: []const u8,
        shard_names: []const []const u8,
        shard_bufs: []const []align(std.heap.page_size_min) const u8,
    ) Error!ShardedSafetensors {
        if (shard_names.len != shard_bufs.len) return Error.InvalidShape;
        const InMemory = struct {
            names: []const []const u8,
            bufs: []const []align(std.heap.page_size_min) const u8,

            fn openShards(
                ctx: *anyopaque,
                alloc: Allocator,
                names_to_open: []const []const u8,
                incoming_budget: MemoryBudget,
                incoming_diag: ?*MemoryAdmission,
            ) Error![]SafetensorsFile {
                _ = incoming_budget;
                _ = incoming_diag;
                const self_src: *@This() = @ptrCast(@alignCast(ctx));
                var list: std.ArrayListUnmanaged(SafetensorsFile) = .empty;
                errdefer {
                    for (list.items) |*s| s.deinit(null);
                    list.deinit(alloc);
                }
                list.ensureTotalCapacity(alloc, names_to_open.len) catch return Error.OutOfMemory;
                for (names_to_open) |shard_name| {
                    var found: ?SafetensorsFile = null;
                    for (self_src.names, 0..) |n, i| {
                        if (std.mem.eql(u8, n, shard_name)) {
                            found = try SafetensorsFile.parseBuffer(alloc, self_src.bufs[i], false);
                            break;
                        }
                    }
                    const sf = found orelse return Error.BufferWrapFailed;
                    list.appendAssumeCapacity(sf);
                }
                return list.toOwnedSlice(alloc) catch return Error.OutOfMemory;
            }
        };
        var src: InMemory = .{ .names = shard_names, .bufs = shard_bufs };
        return loadFromIndexJsonWithSource(
            allocator,
            index_json,
            .{ .ctx = @ptrCast(&src), .openShardsFn = InMemory.openShards },
            .explicit_unlimited,
            null,
        );
    }

    /// Parse `index_json` and load its unique shards through `source` with memory-budget
    /// admission. Public seam used by the fd-based disk loader and by headless tests.
    pub fn loadFromIndexJsonWithSource(
        allocator: Allocator,
        index_json: []const u8,
        source: ShardSource,
        budget: MemoryBudget,
        out_diag: ?*MemoryAdmission,
    ) Error!ShardedSafetensors {
        if (index_json.len == 0 or index_json.len > MAX_INDEX_BYTES) return Error.InvalidShape;

        var parsed = std.json.parseFromSlice(std.json.Value, allocator, index_json, .{}) catch |err| switch (err) {
            error.OutOfMemory => return Error.OutOfMemory,
            else => return Error.InvalidShape,
        };
        defer parsed.deinit();

        if (parsed.value != .object) return Error.InvalidShape;
        const wm_val = parsed.value.object.get("weight_map") orelse return Error.InvalidShape;
        if (wm_val != .object) return Error.InvalidShape;
        const weight_map = wm_val.object;
        if (weight_map.count() == 0) return Error.InvalidShape;

        // First pass: validate every shard filename and collect unique shard filenames.
        var unique_names: std.ArrayListUnmanaged([]const u8) = .empty;
        defer unique_names.deinit(allocator);
        var shard_name_to_idx: std.StringHashMapUnmanaged(usize) = .empty;
        defer shard_name_to_idx.deinit(allocator);

        var wm_it1 = weight_map.iterator();
        while (wm_it1.next()) |kv| {
            if (kv.key_ptr.*.len == 0) return Error.InvalidShape;
            if (kv.value_ptr.* != .string) return Error.InvalidShape;
            const shard_name = kv.value_ptr.string;
            if (!isSafeShardFilename(shard_name)) return Error.InvalidShape;

            const gop = shard_name_to_idx.getOrPut(allocator, shard_name) catch return Error.OutOfMemory;
            if (!gop.found_existing) {
                gop.value_ptr.* = unique_names.items.len;
                unique_names.append(allocator, shard_name) catch return Error.OutOfMemory;
            }
        }

        // Sort unique shard filenames lexicographically for deterministic shard_idx order.
        std.mem.sort([]const u8, unique_names.items, {}, strLessThan);
        for (unique_names.items, 0..) |name, i| {
            shard_name_to_idx.getPtr(name).?.* = i;
        }

        // Admission and mapping happen in one pass over the same handles (no reopen-by-path).
        const owned_shards = try source.openShardsFn(source.ctx, allocator, unique_names.items, budget, out_diag);
        errdefer {
            for (owned_shards) |*s| s.deinit(null);
            allocator.free(owned_shards);
        }

        // Second pass: index every tensor in `weight_map`, borrowing key slices from owned shards.
        var idx: std.StringHashMapUnmanaged(Entry) = .empty;
        errdefer idx.deinit(allocator);
        const cap = std.math.cast(u32, weight_map.count()) orelse return Error.OutOfMemory;
        idx.ensureTotalCapacity(allocator, cap) catch return Error.OutOfMemory;

        var wm_it2 = weight_map.iterator();
        while (wm_it2.next()) |kv| {
            const tensor_name = kv.key_ptr.*;
            const shard_name = kv.value_ptr.string;
            const shard_idx = shard_name_to_idx.get(shard_name) orelse return Error.InvalidShape;
            const meta = owned_shards[shard_idx].getMeta(tensor_name) orelse return Error.InvalidShape;

            const gop = idx.getOrPut(allocator, meta.name) catch return Error.OutOfMemory;
            if (gop.found_existing) return Error.InvalidShape;
            gop.value_ptr.* = .{ .shard_idx = shard_idx, .meta = meta };
        }

        return .{
            .allocator = allocator,
            .shards = owned_shards,
            .index = idx,
        };
    }

    fn openFromIndexJsonWithBudget(
        allocator: Allocator,
        dir_path: []const u8,
        index_json: []const u8,
        budget: MemoryBudget,
        out_diag: ?*MemoryAdmission,
    ) Error!ShardedSafetensors {
        const DiskSource = struct {
            dir: []const u8,

            /// Opens every unique shard fd once, `fstat`s and sums the exact sizes on those open
            /// fds, admits against `budget`, then maps the same fds. Any refusal leaves zero
            /// mappings and closes every fd.
            fn openShards(
                ctx: *anyopaque,
                alloc: Allocator,
                names_to_open: []const []const u8,
                mem_budget: MemoryBudget,
                diag_out: ?*MemoryAdmission,
            ) Error![]SafetensorsFile {
                const self_src: *@This() = @ptrCast(@alignCast(ctx));
                const opened = alloc.alloc(SafetensorsFile.OpenedFile, names_to_open.len) catch return Error.OutOfMemory;
                defer alloc.free(opened);

                var n_open: usize = 0;
                defer {
                    for (opened[0..n_open]) |o| _ = std.c.close(o.fd);
                }
                for (names_to_open, 0..) |shard_name, i| {
                    const shard_path = try joinDirFile(alloc, self_src.dir, shard_name);
                    defer alloc.free(shard_path);
                    opened[i] = (try SafetensorsFile.openRegularFileFd(alloc, shard_path)) orelse return Error.BufferWrapFailed;
                    n_open += 1;
                }

                // Exact size sum on the already-open fds; overflow fails closed.
                var total: u64 = 0;
                for (opened) |o| {
                    total = std.math.add(u64, total, o.size) catch return checkOverflowedMemoryBudget(mem_budget, diag_out);
                }
                try checkMemoryBudget(total, mem_budget, diag_out);

                // Map the exact admitted fds (never reopened by path).
                var shards_list: std.ArrayListUnmanaged(SafetensorsFile) = .empty;
                errdefer {
                    for (shards_list.items) |*s| s.deinit(null);
                    shards_list.deinit(alloc);
                }
                shards_list.ensureTotalCapacity(alloc, names_to_open.len) catch return Error.OutOfMemory;
                for (opened) |o| {
                    const sf = try SafetensorsFile.mmapAndParseOpenedFd(alloc, o.fd, o.size);
                    shards_list.appendAssumeCapacity(sf);
                }
                return shards_list.toOwnedSlice(alloc) catch return Error.OutOfMemory;
            }
        };
        var src: DiskSource = .{ .dir = dir_path };
        return loadFromIndexJsonWithSource(
            allocator,
            index_json,
            .{ .ctx = @ptrCast(&src), .openShardsFn = DiskSource.openShards },
            budget,
            out_diag,
        );
    }

    fn fromSingleShard(allocator: Allocator, single_sf: SafetensorsFile) Error!ShardedSafetensors {
        const shards = allocator.alloc(SafetensorsFile, 1) catch return Error.OutOfMemory;
        errdefer allocator.free(shards);
        shards[0] = single_sf;

        var idx: std.StringHashMapUnmanaged(Entry) = .empty;
        errdefer idx.deinit(allocator);
        const n = shards[0].tensorCount();
        if (n > 0) {
            const cap = std.math.cast(u32, n) orelse return Error.OutOfMemory;
            idx.ensureTotalCapacity(allocator, cap) catch return Error.OutOfMemory;
        }

        var it = shards[0].entries.valueIterator();
        while (it.next()) |m| {
            idx.putAssumeCapacity(m.name, .{ .shard_idx = 0, .meta = m.* });
        }

        return .{
            .allocator = allocator,
            .shards = shards,
            .index = idx,
        };
    }

    /// Unmap all shards and free all owned index structures cleanly (idempotent).
    pub fn deinit(self: *ShardedSafetensors) void {
        self.deinitWithWraps(null);
    }

    /// Evict cached `WrapCache` entries referencing any shard mapping (when `wraps != null`),
    /// then unmap all shards and free all owned memory (idempotent).
    pub fn deinitWithWraps(self: *ShardedSafetensors, wraps: ?*buffer.WrapCache) void {
        self.index.deinit(self.allocator);
        self.index = .empty;
        for (self.shards) |*s| {
            s.deinit(wraps);
        }
        if (self.shards.len > 0) {
            self.allocator.free(self.shards);
        }
        self.shards = &.{};
    }

    pub fn count(self: *const ShardedSafetensors) usize {
        return self.index.count();
    }

    pub fn shardCount(self: *const ShardedSafetensors) usize {
        return self.shards.len;
    }

    pub fn hasTensor(self: *const ShardedSafetensors, name: []const u8) bool {
        return self.index.contains(name);
    }

    pub fn getMeta(self: *const ShardedSafetensors, name: []const u8) ?TensorMeta {
        const e = self.index.get(name) orelse return null;
        return e.meta;
    }

    /// Returns metadata from a specific shard (shards are kept in sorted shard-name order).
    pub fn shardMetadata(self: *const ShardedSafetensors, shard_idx: usize, key: []const u8) ?[]const u8 {
        if (shard_idx >= self.shards.len) return null;
        return self.shards[shard_idx].getMetadata(key);
    }

    /// Returns the first shard metadata value matching `key`.
    pub fn getMetadata(self: *const ShardedSafetensors, key: []const u8) ?[]const u8 {
        for (self.shards) |*sf| {
            if (sf.getMetadata(key)) |value| return value;
        }
        return null;
    }

    /// Returns the raw byte slice for `name` directly inside its page-aligned `mmap` shard.
    pub fn getBytes(self: *const ShardedSafetensors, name: []const u8) ?[]const u8 {
        const e = self.index.get(name) orelse return null;
        const sf = &self.shards[e.shard_idx];
        const s = sf.data_base_offset + e.meta.data_start;
        const end_off = sf.data_base_offset + e.meta.data_end;
        return sf.data[s..end_off];
    }

    /// Wrap tensor `name` directly into a zero-copy GPU `Tensor` via `WrapCache`
    /// (delegates to the owning shard's `wrapTensor`, 0 host bytes copied).
    pub fn wrapTensor(
        self: *const ShardedSafetensors,
        dev: device.Device,
        wraps: *buffer.WrapCache,
        name: []const u8,
    ) Error!Tensor {
        const e = self.index.get(name) orelse return Error.FunctionNotFound;
        return self.shards[e.shard_idx].wrapTensor(dev, wraps, name);
    }

    /// Wraps each shard's entire `mmap` region once (splitting into `<= dev.info.max_buffer_bytes`
    /// page-aligned chunks if needed) and registers every wrapped buffer with `make_resident_fn`.
    /// Returns total wrapped buffer chunks registered across all shards.
    pub fn makeAllShardsResident(
        self: *const ShardedSafetensors,
        dev: device.Device,
        wraps: *buffer.WrapCache,
        queue_raw: ?*anyopaque,
        make_resident_fn: ?*const fn (?*anyopaque, *anyopaque) void,
    ) Error!usize {
        var total_wrapped: usize = 0;
        for (self.shards) |*sf| {
            total_wrapped += try sf.makeResident(dev, wraps, queue_raw, make_resident_fn);
        }
        return total_wrapped;
    }

    /// Iterate over all `(tensor_name -> Entry{ shard_idx, meta })` pairs in the model.
    pub fn iterator(self: *const ShardedSafetensors) Iterator {
        return self.index.iterator();
    }

    /// Returns a lexicographically sorted slice of all tensor names in the model.
    /// Caller owns the returned slice (`allocator.free(names)`); each string slice borrows
    /// from `self` and remains valid until `self.deinit()`.
    pub fn tensorNames(self: *const ShardedSafetensors, allocator: Allocator) Error![][]const u8 {
        const n = self.index.count();
        const names = allocator.alloc([]const u8, n) catch return Error.OutOfMemory;
        var i: usize = 0;
        var it = self.index.keyIterator();
        while (it.next()) |k| {
            names[i] = k.*;
            i += 1;
        }
        std.mem.sort([]const u8, names, {}, strLessThan);
        return names;
    }
};

fn resolveMmapWillneedEnabled() bool {
    const raw = std.c.getenv("QUICKSILVER_MMAP_WILLNEED") orelse return false;
    const s = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
    return std.mem.eql(u8, s, "1");
}

/// Packed GPU buffer arena for promoting sub-64B/128B-aligned `.safetensors` weights onto
/// 128-byte-aligned addresses. Apple Silicon NAX (`mpp::tensor_ops::matmul2d`) incurs a
/// ~100 us/dispatch cache-line split penalty whenever a weight tensor's base address is not
/// 64-byte aligned (and 128-byte alignment satisfies both NAX and the L1/L2 cache line).
///
/// Only small/dense projections (`<= max_tensor_bytes`, default 8 MiB) with unaligned shard
/// offsets are copied here; giant routed expert tables (`> 8 MiB`) stay 100% zero-copy `mmap`.
pub const AlignedWeightArena = struct {
    pub const DEFAULT_ALIGNMENT: usize = 128;
    pub const INITIAL_SLAB_BYTES: usize = 1 * 1024 * 1024;
    pub const MAX_SLAB_BYTES: usize = 64 * 1024 * 1024;
    pub const DEFAULT_MAX_TENSOR_BYTES: usize = 8 * 1024 * 1024;
    pub const MAX_CONFIGURABLE_MB: usize = 4096;

    pub const Slab = struct {
        buf: buffer.Buffer,
        used: usize = 0,
    };

    allocator: Allocator,
    alignment: usize = DEFAULT_ALIGNMENT,
    /// Page size (from the device profile) used to round new slab lengths.
    page_size: usize = types.APPLE_PAGE_SIZE,
    next_slab_bytes: usize = INITIAL_SLAB_BYTES,
    max_slab_bytes: usize = MAX_SLAB_BYTES,
    slabs: std.ArrayListUnmanaged(Slab) = .empty,
    total_copied_bytes: usize = 0,
    copied_tensor_count: usize = 0,
    residency_dirty: bool = false,

    /// Legacy constructor: keeps `types.APPLE_PAGE_SIZE` until the device profile page size is wired.
    pub fn init(allocator: Allocator) AlignedWeightArena {
        return .{ .allocator = allocator, .page_size = types.APPLE_PAGE_SIZE };
    }

    /// Explicit page size validated fail-closed against `min_page_size` (`Error.InvalidShape`).
    pub fn initWithPageSize(allocator: Allocator, page_size: usize, min_page_size: usize) Error!AlignedWeightArena {
        return .{ .allocator = allocator, .page_size = try types.validatePageSize(page_size, min_page_size) };
    }

    /// Parses `QUICKSILVER_ALIGN_WEIGHTS_MAX_MB` (default 8 MiB; `"0"` disables aligned promotion).
    pub fn resolveMaxAlignCopyBytes() usize {
        const raw = std.c.getenv("QUICKSILVER_ALIGN_WEIGHTS_MAX_MB") orelse return DEFAULT_MAX_TENSOR_BYTES;
        return parseMaxAlignCopyBytes(std.mem.span(raw));
    }

    pub fn parseMaxAlignCopyBytes(raw: []const u8) usize {
        const s = std.mem.trim(u8, raw, " \t\r\n");
        if (s.len == 0) return DEFAULT_MAX_TENSOR_BYTES;
        var mb: usize = 0;
        for (s) |ch| {
            if (ch < '0' or ch > '9') return DEFAULT_MAX_TENSOR_BYTES;
            const digit: usize = @intCast(ch - '0');
            if (mb <= MAX_CONFIGURABLE_MB) {
                mb = mb * 10 + digit;
            }
        }
        if (mb > MAX_CONFIGURABLE_MB) mb = MAX_CONFIGURABLE_MB;
        return mb << 20;
    }

    pub fn needsAlignment(byte_offset: usize, nbytes: usize, max_bytes: usize) bool {
        if (max_bytes == 0 or nbytes == 0 or nbytes > max_bytes) return false;
        return (byte_offset & (DEFAULT_ALIGNMENT - 1)) != 0;
    }

    /// Copies `src` into a `self.alignment`-aligned offset inside a resident unified-memory slab
    /// and returns a borrowed `Tensor` pointing to that aligned address.
    pub fn copyAligned(
        self: *AlignedWeightArena,
        dev: device.Device,
        src: []const u8,
        shape: []const i32,
        dtype: DType,
        queue_raw: ?*anyopaque,
        make_resident_fn: ?*const fn (?*anyopaque, *anyopaque) void,
    ) Error!Tensor {
        var out = try Tensor.initContiguous(null, 0, null, shape, dtype);
        if (out.nbytes() != src.len) return Error.InvalidShape;
        if (src.len == 0) return out;
        if (!dev.info.has_unified_memory) return Error.UnsupportedOperation;
        const align_v = if (self.alignment == 0 or !std.math.isPowerOfTwo(self.alignment))
            DEFAULT_ALIGNMENT
        else
            self.alignment;

        var target_slab_idx: ?usize = null;
        var target_off: usize = 0;
        if (self.slabs.items.len > 0) {
            const last_idx = self.slabs.items.len - 1;
            const last_slab = &self.slabs.items[last_idx];
            const off = types.alignUp(last_slab.used, align_v);
            if (off <= last_slab.buf.len and src.len <= last_slab.buf.len - off) {
                target_slab_idx = last_idx;
                target_off = off;
            }
        }

        if (target_slab_idx == null) {
            const ps = try types.validatePageSize(self.page_size, types.MIN_PAGE_SIZE);
            const needed = types.alignUp(src.len, ps);
            const slab_len = @max(self.next_slab_bytes, needed);
            var buf = try buffer.Buffer.alloc(dev, slab_len);
            errdefer buf.deinit();
            if (buf.ptr == null) return Error.UnsupportedOperation;
            self.slabs.append(self.allocator, .{ .buf = buf, .used = 0 }) catch return Error.OutOfMemory;
            if (make_resident_fn) |fn_ptr| {
                fn_ptr(queue_raw, buf.raw);
                self.residency_dirty = true;
            }
            if (self.next_slab_bytes < self.max_slab_bytes) {
                self.next_slab_bytes = @min(self.max_slab_bytes, self.next_slab_bytes * 2);
            }
            target_slab_idx = self.slabs.items.len - 1;
            target_off = 0;
        }

        const slab = &self.slabs.items[target_slab_idx.?];
        const dst_ptr = slab.buf.ptr.? + target_off;
        @memcpy(dst_ptr[0..src.len], src);
        slab.used = target_off + src.len;
        self.total_copied_bytes += src.len;
        self.copied_tensor_count += 1;

        out.mtl_buf = slab.buf.raw;
        out.byte_offset = target_off;
        out.host_ptr = @ptrCast(dst_ptr);
        return out;
    }

    pub fn takeResidencyDirty(self: *AlignedWeightArena) bool {
        const was = self.residency_dirty;
        self.residency_dirty = false;
        return was;
    }

    /// Evicts every slab buffer from Metal's `MTLResidencySet`. Callers MUST commit residency
    /// after this and BEFORE calling `deinit()`.
    pub fn evictFromResidency(
        self: *AlignedWeightArena,
        queue_raw: ?*anyopaque,
        evict_resident_fn: ?*const fn (?*anyopaque, *anyopaque) void,
    ) bool {
        if (self.slabs.items.len == 0) return false;
        if (evict_resident_fn) |fn_ptr| {
            for (self.slabs.items) |*slab| {
                fn_ptr(queue_raw, slab.buf.raw);
            }
            return true;
        }
        return false;
    }

    pub fn deinit(self: *AlignedWeightArena) void {
        for (self.slabs.items) |*slab| {
            slab.buf.deinit();
        }
        self.slabs.deinit(self.allocator);
        self.slabs = .empty;
        self.total_copied_bytes = 0;
        self.copied_tensor_count = 0;
        self.residency_dirty = false;
    }
};

// ── Pure-Zig Headless Unit Tests ────────────────────────────────────────────

fn buildTestSafetensorsBuf(
    allocator: Allocator,
    header_json: []const u8,
    payload: []const u8,
) ![]align(std.heap.page_size_min) u8 {
    const total = 8 + header_json.len + payload.len;
    const buf = try allocator.alignedAlloc(u8, .fromByteUnits(std.heap.page_size_min), total);
    std.mem.writeInt(u64, buf[0..8], header_json.len, .little);
    @memcpy(buf[8 .. 8 + header_json.len], header_json);
    @memcpy(buf[8 + header_json.len .. total], payload);
    return buf;
}

test "weights: isSafeShardFilename rejects path traversal, separators, and NUL" {
    try std.testing.expect(isSafeShardFilename("model.safetensors"));
    try std.testing.expect(isSafeShardFilename("model-00001-of-00004.safetensors"));
    try std.testing.expect(isSafeShardFilename("weights_v2.safetensors"));

    try std.testing.expect(!isSafeShardFilename(""));
    try std.testing.expect(!isSafeShardFilename("."));
    try std.testing.expect(!isSafeShardFilename(".."));
    try std.testing.expect(!isSafeShardFilename("../model.safetensors"));
    try std.testing.expect(!isSafeShardFilename("subdir/model.safetensors"));
    try std.testing.expect(!isSafeShardFilename("/etc/passwd"));
    try std.testing.expect(!isSafeShardFilename("subdir\\model.safetensors"));
    try std.testing.expect(!isSafeShardFilename("model..safetensors"));
    try std.testing.expect(!isSafeShardFilename("bad\x00name.safetensors"));
}

test "weights: ShardedSafetensors in-memory index, 0-element & 0-D scalar tensors, and error guards" {
    const alloc = std.testing.allocator;

    const hdr0 =
        \\{"__metadata__":{"format":"pt"},"a.weight":{"dtype":"BF16","shape":[2,2],"data_offsets":[0,8]},"empty.bias":{"dtype":"F32","shape":[0,4],"data_offsets":[8,8]}}
    ;
    const pay0 = [_]u8{ 0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x88 };
    const buf0 = try buildTestSafetensorsBuf(alloc, hdr0, &pay0);
    defer alloc.free(buf0);

    const hdr1 =
        \\{"b.weight":{"dtype":"F32","shape":[2],"data_offsets":[0,8]},"scalar.eps":{"dtype":"F32","shape":[],"data_offsets":[8,12]}}
    ;
    const pay1 = [_]u8{ 0xAA, 0xBB, 0xCC, 0xDD, 0x01, 0x02, 0x03, 0x04, 0x00, 0x00, 0x80, 0x3F };
    const buf1 = try buildTestSafetensorsBuf(alloc, hdr1, &pay1);
    defer alloc.free(buf1);

    const index_json =
        \\{
        \\  "metadata": {"total_size": 20},
        \\  "weight_map": {
        \\    "b.weight": "model-00002-of-00002.safetensors",
        \\    "a.weight": "model-00001-of-00002.safetensors",
        \\    "empty.bias": "model-00001-of-00002.safetensors",
        \\    "scalar.eps": "model-00002-of-00002.safetensors"
        \\  }
        \\}
    ;

    const shard_names = [_][]const u8{
        "model-00001-of-00002.safetensors",
        "model-00002-of-00002.safetensors",
    };
    const shard_bufs = [_][]align(std.heap.page_size_min) const u8{ buf0, buf1 };

    var sharded = try ShardedSafetensors.parseFromIndexAndBuffers(
        alloc,
        index_json,
        &shard_names,
        &shard_bufs,
    );
    defer sharded.deinit();

    try std.testing.expectEqual(@as(usize, 2), sharded.shardCount());
    try std.testing.expectEqual(@as(usize, 4), sharded.count());
    try std.testing.expect(sharded.hasTensor("a.weight"));
    try std.testing.expect(sharded.hasTensor("b.weight"));
    try std.testing.expect(sharded.hasTensor("empty.bias"));
    try std.testing.expect(sharded.hasTensor("scalar.eps"));
    try std.testing.expect(!sharded.hasTensor("missing.weight"));

    // Verify raw zero-copy byte slices point directly into each shard's buffer.
    const a_bytes = sharded.getBytes("a.weight").?;
    try std.testing.expectEqualSlices(u8, &pay0, a_bytes);
    const b_bytes = sharded.getBytes("b.weight").?;
    try std.testing.expectEqualSlices(u8, pay1[0..8], b_bytes);
    const empty_bytes = sharded.getBytes("empty.bias").?;
    try std.testing.expectEqual(@as(usize, 0), empty_bytes.len);
    const scalar_meta = sharded.getMeta("scalar.eps").?;
    try std.testing.expectEqual(@as(u8, 0), scalar_meta.ndim);
    try std.testing.expectEqualSlices(u8, pay1[8..12], sharded.getBytes("scalar.eps").?);

    // Verify sorted tensorNames() and iterator().
    const names = try sharded.tensorNames(alloc);
    defer alloc.free(names);
    try std.testing.expectEqual(@as(usize, 4), names.len);
    try std.testing.expectEqualStrings("a.weight", names[0]);
    try std.testing.expectEqualStrings("b.weight", names[1]);
    try std.testing.expectEqualStrings("empty.bias", names[2]);
    try std.testing.expectEqualStrings("scalar.eps", names[3]);

    var seen: usize = 0;
    var it = sharded.iterator();
    while (it.next()) |_| seen += 1;
    try std.testing.expectEqual(@as(usize, 4), seen);

    // Path traversal in weight_map must be rejected.
    const bad_traversal =
        \\{"weight_map":{"a.weight":"../escape.safetensors"}}
    ;
    try std.testing.expectError(
        Error.InvalidShape,
        ShardedSafetensors.parseFromIndexAndBuffers(alloc, bad_traversal, &shard_names, &shard_bufs),
    );

    // Missing tensor in referenced shard must be rejected cleanly with zero leaks.
    const bad_missing_tensor =
        \\{"weight_map":{"a.weight":"model-00001-of-00002.safetensors","ghost":"model-00002-of-00002.safetensors"}}
    ;
    try std.testing.expectError(
        Error.InvalidShape,
        ShardedSafetensors.parseFromIndexAndBuffers(alloc, bad_missing_tensor, &shard_names, &shard_bufs),
    );

    // Duplicate tensor across shards in parseFromBuffers must be rejected with zero leaks.
    const dup_bufs = [_][]align(std.heap.page_size_min) const u8{ buf0, buf0 };
    try std.testing.expectError(
        Error.InvalidShape,
        ShardedSafetensors.parseFromBuffers(alloc, &dup_bufs),
    );
}

test "weights: ShardedSafetensors wrapTensor & makeAllShardsResident with mock HAL and chunking" {
    const alloc = std.testing.allocator;
    const hal = @import("backend/backend.zig");

    const MockState = struct {
        wrap_calls: usize = 0,
        resident_calls: usize = 0,
        last_queue: ?*anyopaque = null,

        fn wrapNoCopy(dev_raw: *anyopaque, aligned_ptr: *anyopaque, aligned_len: usize) Error!*anyopaque {
            _ = aligned_len;
            const st: *@This() = @ptrCast(@alignCast(dev_raw));
            st.wrap_calls += 1;
            return aligned_ptr;
        }

        fn releaseBuf(_: *anyopaque) void {}

        fn makeRes(queue_raw: ?*anyopaque, buf_raw: *anyopaque) void {
            _ = buf_raw;
            const st: *@This() = @ptrCast(@alignCast(queue_raw.?));
            st.resident_calls += 1;
            st.last_queue = queue_raw;
        }
    };

    var st: MockState = .{};
    var mock_vt = hal.cuda.vtable;
    mock_vt.kind = .metal;
    mock_vt.bufferWrapHostNoCopy = MockState.wrapNoCopy;
    mock_vt.bufferRelease = MockState.releaseBuf;

    const dev: device.Device = .{
        .vt = &mock_vt,
        .raw = @ptrCast(&st),
        .info = .{
            .backend = .metal,
            .max_buffer_bytes = 256 * 1024 * 1024 * 1024,
            .has_unified_memory = true,
        },
    };

    const hdr0 =
        \\{"w0":{"dtype":"BF16","shape":[4],"data_offsets":[0,8]},"w1":{"dtype":"F32","shape":[2],"data_offsets":[8,16]},"z":{"dtype":"F32","shape":[0],"data_offsets":[16,16]}}
    ;
    const pay0: [16]u8 = @splat(0x5A);
    const buf0 = try buildTestSafetensorsBuf(alloc, hdr0, &pay0);
    defer alloc.free(buf0);

    const hdr1 =
        \\{"w2":{"dtype":"U8","shape":[8],"data_offsets":[0,8]}}
    ;
    const pay1: [8]u8 = @splat(0xA5);
    const buf1 = try buildTestSafetensorsBuf(alloc, hdr1, &pay1);
    defer alloc.free(buf1);

    const bufs = [_][]align(std.heap.page_size_min) const u8{ buf0, buf1 };
    var sharded = try ShardedSafetensors.parseFromBuffers(alloc, &bufs);
    defer sharded.deinit();

    var wraps = buffer.WrapCache.initWithVTable(alloc, &mock_vt);
    defer wraps.deinit();

    // Register all shards resident first (1 chunk per shard => 2 wraps, 2 resident calls).
    const n_res = try sharded.makeAllShardsResident(dev, &wraps, @ptrCast(&st), MockState.makeRes);
    try std.testing.expectEqual(@as(usize, 2), n_res);
    try std.testing.expectEqual(@as(usize, 2), st.wrap_calls);
    try std.testing.expectEqual(@as(usize, 2), st.resident_calls);

    // Wrapping tensors in shard 0 & shard 1 must reuse the exact same shard MTLBuffers (0 new wraps!).
    const t0 = try sharded.wrapTensor(dev, &wraps, "w0");
    const t1 = try sharded.wrapTensor(dev, &wraps, "w1");
    const t2 = try sharded.wrapTensor(dev, &wraps, "w2");
    try std.testing.expectEqual(@as(usize, 2), st.wrap_calls);
    try std.testing.expectEqual(t0.mtl_buf, t1.mtl_buf);
    try std.testing.expect(t0.mtl_buf != t2.mtl_buf);
    try std.testing.expectEqual(t0.byte_offset + 8, t1.byte_offset);
    try std.testing.expectEqual(@intFromPtr(sharded.getBytes("w1").?.ptr), @intFromPtr(t1.host_ptr.?));

    // Empty 0-element tensor must return null mtl_buf without calling bufferWrapHostNoCopy.
    const tz = try sharded.wrapTensor(dev, &wraps, "z");
    try std.testing.expectEqual(@as(?*anyopaque, null), tz.mtl_buf);
    try std.testing.expectEqual(@as(usize, 0), tz.elemCount());
    try std.testing.expectEqual(@as(usize, 2), st.wrap_calls);

    // Unknown tensor returns FunctionNotFound.
    try std.testing.expectError(Error.FunctionNotFound, sharded.wrapTensor(dev, &wraps, "no_such_tensor"));

    // Evicting via deinitWithWraps must clear WrapCache entries cleanly.
    sharded.deinitWithWraps(&wraps);
    try std.testing.expectEqual(@as(usize, 0), wraps.count());

    // Multi-chunk shard test when shard.len > dev.info.max_buffer_bytes (including a straddling tensor).
    const big_payload_len: usize = 40960;
    const big_payload = try alloc.alloc(u8, big_payload_len);
    defer alloc.free(big_payload);
    @memset(big_payload, 0x3C);
    // Header places t_lo in chunk 0, t_straddle crossing the 32768-byte chunk boundary, and t_hi in chunk 1.
    const big_hdr =
        \\{"t_lo":{"dtype":"U8","shape":[64],"data_offsets":[0,64]},"t_straddle":{"dtype":"U8","shape":[2048],"data_offsets":[31744,33792]},"t_hi":{"dtype":"U8","shape":[64],"data_offsets":[36864,36928]}}
    ;
    const big_buf = try buildTestSafetensorsBuf(alloc, big_hdr, big_payload);
    defer alloc.free(big_buf);

    var small_st: MockState = .{};
    const small_dev: device.Device = .{
        .vt = &mock_vt,
        .raw = @ptrCast(&small_st),
        .info = .{
            .backend = .metal,
            .max_buffer_bytes = 32768,
            .has_unified_memory = true,
        },
    };

    const big_bufs = [_][]align(std.heap.page_size_min) const u8{big_buf};
    var big_sharded = try ShardedSafetensors.parseFromBuffers(alloc, &big_bufs);
    defer big_sharded.deinitWithWraps(&wraps);

    const big_res = try big_sharded.makeAllShardsResident(small_dev, &wraps, @ptrCast(&small_st), MockState.makeRes);
    // 2 base chunks (or 3 on 4KB-page hosts) + 1 straddling tensor wrap.
    try std.testing.expect(big_res >= 3);
    const wraps_after_res = small_st.wrap_calls;
    const t_lo = try big_sharded.wrapTensor(small_dev, &wraps, "t_lo");
    const t_straddle = try big_sharded.wrapTensor(small_dev, &wraps, "t_straddle");
    const t_hi = try big_sharded.wrapTensor(small_dev, &wraps, "t_hi");
    try std.testing.expectEqual(@as(usize, 64), t_lo.nbytes());
    try std.testing.expectEqual(@as(usize, 2048), t_straddle.nbytes());
    try std.testing.expectEqual(@as(usize, 64), t_hi.nbytes());
    try std.testing.expectEqual(wraps_after_res, small_st.wrap_calls);
}

test "weights: ShardedSafetensors.openDir (indexed, model.safetensors, single *.safetensors, ambiguous) & openSingleFile" {
    const alloc = std.testing.allocator;

    const hdr_a =
        \\{"layer0.w":{"dtype":"F32","shape":[2],"data_offsets":[0,8]}}
    ;
    const pay_a = [_]u8{ 1, 2, 3, 4, 5, 6, 7, 8 };
    const buf_a = try buildTestSafetensorsBuf(alloc, hdr_a, &pay_a);
    defer alloc.free(buf_a);

    const hdr_b =
        \\{"layer1.w":{"dtype":"BF16","shape":[4],"data_offsets":[0,8]}}
    ;
    const pay_b = [_]u8{ 9, 10, 11, 12, 13, 14, 15, 16 };
    const buf_b = try buildTestSafetensorsBuf(alloc, hdr_b, &pay_b);
    defer alloc.free(buf_b);

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try std.fmt.allocPrint(alloc, ".zig-cache/tmp/{s}", .{&tmp.sub_path});
    defer alloc.free(root);

    // 1. Indexed sharded directory.
    try tmp.dir.createDirPath(std.testing.io, "sharded");
    try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "sharded/model-00001-of-00002.safetensors", .data = buf_a });
    try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "sharded/model-00002-of-00002.safetensors", .data = buf_b });
    try tmp.dir.writeFile(std.testing.io, .{
        .sub_path = "sharded/model.safetensors.index.json",
        .data =
        \\{"weight_map":{"layer0.w":"model-00001-of-00002.safetensors","layer1.w":"model-00002-of-00002.safetensors"}}
        ,
    });
    const sharded_dir = try std.fmt.allocPrint(alloc, "{s}/sharded", .{root});
    defer alloc.free(sharded_dir);
    var m1 = try ShardedSafetensors.openDir(alloc, sharded_dir);
    defer m1.deinit();
    try std.testing.expectEqual(@as(usize, 2), m1.shardCount());
    try std.testing.expectEqual(@as(usize, 2), m1.count());
    try std.testing.expectEqualSlices(u8, &pay_a, m1.getBytes("layer0.w").?);
    try std.testing.expectEqualSlices(u8, &pay_b, m1.getBytes("layer1.w").?);

    // 2. Fallback to `model.safetensors`.
    try tmp.dir.createDirPath(std.testing.io, "single_default");
    try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "single_default/model.safetensors", .data = buf_a });
    const default_dir = try std.fmt.allocPrint(alloc, "{s}/single_default", .{root});
    defer alloc.free(default_dir);
    var m2 = try ShardedSafetensors.openDir(alloc, default_dir);
    defer m2.deinit();
    try std.testing.expectEqual(@as(usize, 1), m2.shardCount());
    try std.testing.expectEqualSlices(u8, &pay_a, m2.getBytes("layer0.w").?);

    // 3. Fallback to sole `*.safetensors` file when `model.safetensors` is absent.
    try tmp.dir.createDirPath(std.testing.io, "single_custom");
    try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "single_custom/dflash2.safetensors", .data = buf_b });
    const custom_dir = try std.fmt.allocPrint(alloc, "{s}/single_custom", .{root});
    defer alloc.free(custom_dir);
    var m3 = try ShardedSafetensors.openDir(alloc, custom_dir);
    defer m3.deinit();
    try std.testing.expectEqual(@as(usize, 1), m3.shardCount());
    try std.testing.expectEqualSlices(u8, &pay_b, m3.getBytes("layer1.w").?);

    // 4. Direct openSingleFile.
    const single_file = try std.fmt.allocPrint(alloc, "{s}/single_custom/dflash2.safetensors", .{root});
    defer alloc.free(single_file);
    var m4 = try ShardedSafetensors.openSingleFile(alloc, single_file);
    defer m4.deinit();
    try std.testing.expectEqual(@as(usize, 1), m4.count());
    try std.testing.expectEqualSlices(u8, &pay_b, m4.getBytes("layer1.w").?);

    // 5. Ambiguous multi-file directory without index.json must fail with InvalidShape.
    try tmp.dir.createDirPath(std.testing.io, "ambiguous");
    try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "ambiguous/a.safetensors", .data = buf_a });
    try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "ambiguous/b.safetensors", .data = buf_b });
    const ambig_dir = try std.fmt.allocPrint(alloc, "{s}/ambiguous", .{root});
    defer alloc.free(ambig_dir);
    try std.testing.expectError(Error.InvalidShape, ShardedSafetensors.openDir(alloc, ambig_dir));

    // 6. Empty directory must fail cleanly.
    try tmp.dir.createDirPath(std.testing.io, "empty_dir");
    const empty_dir = try std.fmt.allocPrint(alloc, "{s}/empty_dir", .{root});
    defer alloc.free(empty_dir);
    try std.testing.expectError(Error.BufferWrapFailed, ShardedSafetensors.openDir(alloc, empty_dir));
}

test "weights: AlignedWeightArena env parsing, alignment predicate, and mock slab rollover" {
    const alloc = std.testing.allocator;

    // 1. Env parser & predicate checks.
    try std.testing.expectEqual(@as(usize, 0), AlignedWeightArena.parseMaxAlignCopyBytes("0"));
    try std.testing.expectEqual(@as(usize, 2 * 1024 * 1024), AlignedWeightArena.parseMaxAlignCopyBytes("2"));
    try std.testing.expectEqual(@as(usize, 4 * 1024 * 1024), AlignedWeightArena.parseMaxAlignCopyBytes("4"));
    try std.testing.expectEqual(@as(usize, 8 * 1024 * 1024), AlignedWeightArena.parseMaxAlignCopyBytes("8"));
    try std.testing.expectEqual(@as(usize, 16 * 1024 * 1024), AlignedWeightArena.parseMaxAlignCopyBytes(" 16 \n"));
    try std.testing.expectEqual(AlignedWeightArena.DEFAULT_MAX_TENSOR_BYTES, AlignedWeightArena.parseMaxAlignCopyBytes(""));
    try std.testing.expectEqual(AlignedWeightArena.DEFAULT_MAX_TENSOR_BYTES, AlignedWeightArena.parseMaxAlignCopyBytes("not_a_number"));
    try std.testing.expectEqual(@as(usize, AlignedWeightArena.MAX_CONFIGURABLE_MB * 1024 * 1024), AlignedWeightArena.parseMaxAlignCopyBytes("999999"));

    try std.testing.expect(!AlignedWeightArena.needsAlignment(0, 1024, 16 * 1024 * 1024));
    try std.testing.expect(!AlignedWeightArena.needsAlignment(128, 1024, 16 * 1024 * 1024));
    try std.testing.expect(AlignedWeightArena.needsAlignment(8, 1024, 16 * 1024 * 1024));
    try std.testing.expect(AlignedWeightArena.needsAlignment(64, 1024, 16 * 1024 * 1024));
    try std.testing.expect(!AlignedWeightArena.needsAlignment(8, 1024, 0));
    try std.testing.expect(!AlignedWeightArena.needsAlignment(8, 0, 16 * 1024 * 1024));
    try std.testing.expect(!AlignedWeightArena.needsAlignment(8, 32 * 1024 * 1024, 16 * 1024 * 1024));

    // 2. Slab bump allocation, 128-byte offset alignment, and rollover using a mock unified backend.
    const hal = @import("backend/backend.zig");
    const MockBuf = struct {
        bytes: []align(128) u8,
    };
    const Mock = struct {
        var res_adds: usize = 0;
        var res_evicts: usize = 0;

        fn bufferAlloc(_: *anyopaque, length: usize, domain: hal.MemoryDomain) Error!hal.RawBuffer {
            const b = std.testing.allocator.create(MockBuf) catch return Error.OutOfMemory;
            errdefer std.testing.allocator.destroy(b);
            b.bytes = std.testing.allocator.alignedAlloc(u8, .fromByteUnits(128), length) catch return Error.OutOfMemory;
            @memset(b.bytes, 0);
            return .{
                .raw = @ptrCast(b),
                .host_ptr = b.bytes.ptr,
                .len = length,
                .domain = domain,
            };
        }
        fn bufferRelease(raw: *anyopaque) void {
            const b: *MockBuf = @ptrCast(@alignCast(raw));
            std.testing.allocator.free(b.bytes);
            std.testing.allocator.destroy(b);
        }
        fn addRes(_: ?*anyopaque, _: *anyopaque) void {
            res_adds += 1;
        }
        fn evictRes(_: ?*anyopaque, _: *anyopaque) void {
            res_evicts += 1;
        }
    };
    Mock.res_adds = 0;
    Mock.res_evicts = 0;

    var mock_vt: hal.VTable = undefined;
    mock_vt.bufferAlloc = Mock.bufferAlloc;
    mock_vt.bufferRelease = Mock.bufferRelease;
    var dummy_dev_obj: u8 = 0;
    const mock_dev: device.Device = .{
        .vt = &mock_vt,
        .raw = @ptrCast(&dummy_dev_obj),
        .info = .{
            .backend = .metal,
            .has_unified_memory = true,
        },
    };

    var arena = AlignedWeightArena.init(alloc);
    arena.next_slab_bytes = types.APPLE_PAGE_SIZE;
    arena.max_slab_bytes = types.APPLE_PAGE_SIZE;
    defer arena.deinit();

    const p1 = [_]u8{ 1, 2, 3, 4, 5, 6, 7, 8 };
    const t1 = try arena.copyAligned(mock_dev, &p1, &.{4}, .bfloat16, null, Mock.addRes);
    try std.testing.expectEqual(@as(usize, 0), t1.byte_offset);
    try std.testing.expect(arena.takeResidencyDirty());
    try std.testing.expect(!arena.takeResidencyDirty());

    const p2 = [_]u8{ 0xAA, 0xBB, 0xCC, 0xDD };
    const t2 = try arena.copyAligned(mock_dev, &p2, &.{1}, .float32, null, Mock.addRes);
    try std.testing.expectEqual(@as(usize, 128), t2.byte_offset);
    try std.testing.expectEqual(t1.mtl_buf, t2.mtl_buf);
    try std.testing.expectEqualSlices(u8, &p2, @as([*]const u8, @ptrCast(t2.host_ptr.?))[0..p2.len]);

    // Mismatched shape/src.len must fail cleanly without mutating arena counters.
    try std.testing.expectError(Error.InvalidShape, arena.copyAligned(mock_dev, &p2, &.{2}, .float32, null, Mock.addRes));
    try std.testing.expectEqual(@as(usize, 2), arena.copied_tensor_count);

    // Rollover onto a second slab when remaining capacity < payload size.
    const p3 = try alloc.alloc(u8, types.APPLE_PAGE_SIZE);
    defer alloc.free(p3);
    for (p3, 0..) |*b, idx| b.* = @truncate(idx);
    const t3 = try arena.copyAligned(mock_dev, p3, &.{@intCast(types.APPLE_PAGE_SIZE)}, .int8, null, Mock.addRes);
    try std.testing.expectEqual(@as(usize, 0), t3.byte_offset);
    try std.testing.expect(t3.mtl_buf != t1.mtl_buf);
    try std.testing.expectEqual(@as(usize, 2), arena.slabs.items.len);
    try std.testing.expectEqual(@as(usize, 2), Mock.res_adds);
    try std.testing.expectEqual(@as(usize, 3), arena.copied_tensor_count);
    try std.testing.expectEqual(@as(usize, p1.len + p2.len + p3.len), arena.total_copied_bytes);
    try std.testing.expectEqualSlices(u8, p3, @as([*]const u8, @ptrCast(t3.host_ptr.?))[0..p3.len]);

    try std.testing.expect(arena.evictFromResidency(null, Mock.evictRes));
    try std.testing.expectEqual(@as(usize, 2), Mock.res_evicts);
}
