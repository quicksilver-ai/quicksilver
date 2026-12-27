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
//! - Whole-shard residency registration (`ShardedSafetensors.wireAll`) so every
//!   tensor view sub-slices the same page-aligned shard `MTLBuffer` in `WrapCache`.

const std = @import("std");
const qsyaml = @import("qsyaml");
const builtin = @import("builtin");
const fsopen = @import("fsopen");
const qf = @import("quickformats");
const root = @import("quicksilver");
const types = root.types;
const device = root.device;
const device_facts = root.device_facts;
const buffer = root.buffer;
const hold_mod = root.lifecycle.hold;
const HoldContext = hold_mod.HoldContext;

const Allocator = std.mem.Allocator;
const Error = types.Error;
const DType = types.DType;
const Tensor = types.Tensor;

pub const MAX_HEADER_BYTES: usize = qf.safetensors_meta.MAX_HEADER_BYTES;
pub const MAX_INDEX_BYTES: usize = qf.safetensors_meta.MAX_INDEX_BYTES;
pub const INDEX_FILENAME: []const u8 = qf.safetensors_meta.INDEX_FILENAME;
pub const SINGLE_MODEL_FILENAME: []const u8 = qf.safetensors_meta.SINGLE_MODEL_FILENAME;

/// Safetensors dtype tag owned by `quickformats` (including FP8 E4M3/E5M2 and F64,
/// which have no exact `qs.DType`). `dtype` on `TensorMeta` is `null` for those tags
/// so consumers never mistake FP8 bytes for `uint8` integers; callers that need the
/// exact tag read `raw_dtype` or call `dtypeTagToDType(tag)`.
pub const DTypeTag = qf.DTypeTag;

/// Exact `qs.DType` view of a Safetensors dtype tag, or `null` for FP8/E8M0/F64.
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
        .f8_e4m3, .f8_e5m2, .f8_e8m0, .float64, .complex64 => null,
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
/// Delegated to the single owner `fsopen.isSafePathComponent`.
pub const isSafeShardFilename = fsopen.isSafePathComponent;

threadlocal var tl_weight_diag_buf: [256]u8 = @splat(0);
threadlocal var tl_weight_diag_len: usize = 0;

pub fn lastWeightError() []const u8 {
    return tl_weight_diag_buf[0..tl_weight_diag_len];
}

fn setWeightDiag(comptime fmt: []const u8, args: anytype) void {
    var w = std.Io.Writer.fixed(&tl_weight_diag_buf);
    w.print(fmt, args) catch {};
    tl_weight_diag_len = w.end;
}

fn clearWeightDiag() void {
    tl_weight_diag_len = 0;
}

/// Test-only seams for mutant verification (R05 map counter, R06 size overflow, N02 file swap
/// between admit and map). Compiled out completely outside `builtin.is_test`.
pub const TestHooks = struct {
    pub const MapFn = *const fn (file: *const fsopen.File, len: usize) fsopen.Error!fsopen.MappedFile;
    pub const AfterAdmitFn = *const fn (ctx: ?*anyopaque) void;
    pub const SizeOverrideFn = *const fn (ctx: ?*anyopaque, idx: usize, actual_size: u64) u64;

    map_fn: ?MapFn = null,
    after_admit_fn: ?AfterAdmitFn = null,
    after_admit_ctx: ?*anyopaque = null,
    size_override_fn: ?SizeOverrideFn = null,
    size_override_ctx: ?*anyopaque = null,
};

var g_test_hooks: if (builtin.is_test) TestHooks else struct {} = .{};

pub fn setTestHooks(hooks: TestHooks) void {
    comptime {
        if (!builtin.is_test) @compileError("weights.setTestHooks is test-only");
    }
    g_test_hooks = hooks;
}

pub fn resetTestHooks() void {
    comptime {
        if (!builtin.is_test) @compileError("weights.resetTestHooks is test-only");
    }
    g_test_hooks = .{};
}

/// Computes the exact host page size and page-aligned window length `alignDown(max_buffer_bytes, page)`
/// from the joined device profile (I-2). Refuses unknown facts or `max_buffer_bytes < page` (D5).
fn shardWindowParams(dev: device.Device) Error!struct { page: usize, window_len: usize, max_buf: u64 } {
    const page = try dev.pageSize();
    const max_buf = try dev.maxBufferBytes();
    const max_buf_usize = std.math.cast(usize, max_buf) orelse std.math.maxInt(usize);
    const window_len = types.alignDown(max_buf_usize, page);
    if (window_len < page) return Error.BufferWrapFailed;
    return .{ .page = page, .window_len = window_len, .max_buf = max_buf };
}

/// Checked sum of shard byte sizes before ledger admission (R06).
pub fn sumShardSizesChecked(sizes: []const u64) Error!u64 {
    var total: u64 = 0;
    for (sizes) |s| {
        total = std.math.add(u64, total, s) catch return Error.MemoryBudgetExceeded;
    }
    return total;
}

fn openShardFileIfExists(allocator: Allocator, path: []const u8) Error!?fsopen.File {
    return fsopen.openFile(allocator, fsopen.CWD, path, .{
        .source = .typed,
        .max_bytes = std.math.maxInt(usize),
    }) catch |err| switch (err) {
        fsopen.Error.NotFound => return null,
        fsopen.Error.OutOfMemory => return Error.OutOfMemory,
        fsopen.Error.PathEscape, fsopen.Error.NotRegular, fsopen.Error.TooLarge => return Error.InvalidShape,
        else => return Error.BufferWrapFailed,
    };
}

fn mapOpenedShardFile(file: *const fsopen.File, len: usize) Error!fsopen.MappedFile {
    const mapped = if (comptime builtin.is_test)
        if (g_test_hooks.map_fn) |mf| mf(file, len) else fsopen.mapFileReadOnly(file, len)
    else
        fsopen.mapFileReadOnly(file, len);
    return mapped catch |err| switch (err) {
        fsopen.Error.OutOfMemory => Error.OutOfMemory,
        fsopen.Error.NotRegular, fsopen.Error.TooLarge => Error.InvalidShape,
        else => Error.BufferWrapFailed,
    };
}

fn runAfterAdmitHook() void {
    if (comptime builtin.is_test) {
        if (g_test_hooks.after_admit_fn) |f| f(g_test_hooks.after_admit_ctx);
    }
}

fn effectiveShardSize(idx: usize, actual_size: u64) u64 {
    if (comptime builtin.is_test) {
        if (g_test_hooks.size_override_fn) |f| return f(g_test_hooks.size_override_ctx, idx, actual_size);
    }
    return actual_size;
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
/// Returns `null` ONLY if the path does not exist (`NotFound`).
fn readRegularFileIfExists(allocator: Allocator, path: []const u8, max_bytes: usize) Error!?[]u8 {
    return fsopen.readAlloc(allocator, fsopen.CWD, path, .{ .source = .typed, .max_bytes = max_bytes }) catch |err| switch (err) {
        fsopen.Error.NotFound => return null,
        fsopen.Error.OutOfMemory => return Error.OutOfMemory,
        fsopen.Error.PathEscape, fsopen.Error.NotRegular, fsopen.Error.TooLarge => return Error.InvalidShape,
        else => return Error.BufferWrapFailed,
    };
}

/// Admission state of a `SafetensorsFile` (D6).
pub const AdmissionKind = enum {
    /// Opened against a `Device` ledger with a live reservation (single file or parent sharded loader).
    admitted,
    /// Caller-owned in-memory buffer (`parseBuffer` / `parseFromBuffers`); wrappable.
    buffer_backed,
    /// Opened from a path for CPU-only host inspection (`openHostReadOnly`); `wrapTensor` /
    /// `wire` return `Error.NotAdmitted`.
    path_unadmitted,
};

/// Memory-mapped `.safetensors` file (or in-memory buffer for unit tests).
pub const SafetensorsFile = struct {
    allocator: Allocator,
    data: []align(std.heap.page_size_min) const u8,
    is_mmap: bool,
    data_base_offset: usize,
    entries: std.StringHashMapUnmanaged(TensorMeta) = .empty,
    /// String key/value pairs from the Safetensors header `"__metadata__"` object.
    metadata: std.StringHashMapUnmanaged([]u8) = .empty,
    admission: AdmissionKind = .buffer_backed,
    /// Shared refcounted owner of mmap slice(s) + ledger `Lease` (`#1121` G2/M33); `null` for
    /// caller-owned in-memory buffers (`parseBuffer`) and CPU-only `openHostReadOnly` loads.
    backing: ?*buffer.MappedBacking = null,
    /// Single owning `Context` for GPU wraps and residency teardown (#395); `null` for CPU-only loads.
    ctx: ?*root.Context = null,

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

    /// Verifies that every non-empty tensor's page-rounded wrap span fits within
    /// `dev.maxBufferBytes()` (P17, P19). Refuses by tensor name (recorded in `lastWeightError()`).
    pub fn validateTensorSpans(self: *const SafetensorsFile, dev: device.Device) Error!void {
        clearWeightDiag();
        const params = try shardWindowParams(dev);
        const data_start_addr = @intFromPtr(self.data.ptr);
        var it = self.entries.valueIterator();
        while (it.next()) |m| {
            if (m.data_end == m.data_start) continue;
            const t_start_addr = data_start_addr + self.data_base_offset + m.data_start;
            const t_end_addr = data_start_addr + self.data_base_offset + m.data_end;
            const span_lo = types.alignDown(t_start_addr, params.page);
            const span_hi = types.alignUpChecked(t_end_addr, params.page) orelse {
                setWeightDiag("tensor '{s}' span overflows address space", .{m.name});
                return Error.BufferWrapFailed;
            };
            const span_len: u64 = @intCast(span_hi - span_lo);
            if (span_len > params.max_buf) {
                setWeightDiag(
                    "tensor '{s}' page-rounded span ({d} B) exceeds max_buffer_bytes ({d} B)",
                    .{ m.name, span_len, params.max_buf },
                );
                return Error.BufferWrapFailed;
            }
        }
    }

    /// Parse safetensors header from an in-memory buffer, bind `ctx` as its single GPU teardown
    /// owner (#395), and run the device span check at parse time.
    pub fn parseBufferForContext(
        allocator: Allocator,
        ctx: *root.Context,
        buf: []align(std.heap.page_size_min) const u8,
        is_mmap: bool,
    ) Error!SafetensorsFile {
        var sf = try parseBuffer(allocator, buf, is_mmap);
        sf.ctx = ctx;
        errdefer sf.deinit();
        try sf.validateTensorSpans(ctx.dev);
        return sf;
    }

    fn openIfExists(allocator: Allocator, ctx: *root.Context, path: []const u8) Error!?SafetensorsFile {
        var file = (try openShardFileIfExists(allocator, path)) orelse return null;
        defer file.close();
        if (file.size < 8) return Error.InvalidShape;

        const host_page = try ctx.dev.pageSize();
        const raw_bytes = effectiveShardSize(0, @as(u64, file.size));
        const admit_bytes = types.alignUpChecked(raw_bytes, host_page) orelse return Error.MemoryBudgetExceeded;
        const led = try ctx.dev.ledger();
        var lease = try led.lease(admit_bytes, .host_mapped);
        errdefer lease.release();

        runAfterAdmitHook();

        var mapped = try mapOpenedShardFile(&file, file.size);
        errdefer mapped.close();

        var sf = try parseBuffer(allocator, mapped.data, true);
        errdefer sf.deinitEntriesOnly();
        const backing = try buffer.MappedBacking.createSingle(mapped.data, true, lease);
        // Transfer mapping & lease ownership to `backing`; `sf.deinit()` evicts wraps and drops its ref.
        mapped.data = &.{};
        lease = .{};
        sf.admission = .admitted;
        sf.backing = backing;
        sf.ctx = ctx;
        errdefer sf.deinit();

        try sf.validateTensorSpans(ctx.dev);
        return sf;
    }

    /// Open, admit against `ctx.dev.ledger()`, `mmap(PROT_READ, MAP_PRIVATE)` the exact opened fd,
    /// bind `ctx` as the single wrap/residency teardown owner (#395), and span-check a `.safetensors`
    /// file on disk (I-2, I-3, R05, N02, N09, N10).
    pub fn open(allocator: Allocator, ctx: *root.Context, path: []const u8) Error!SafetensorsFile {
        return (try openIfExists(allocator, ctx, path)) orelse Error.BufferWrapFailed;
    }

    /// CPU-only host read-only open (for offline inspection/quantization tools with no GPU `Device`).
    /// Marked `.path_unadmitted`: `getBytes` works normally, while `wrapTensor` and `wire`
    /// refuse with `Error.NotAdmitted` (D6).
    pub fn openHostReadOnly(allocator: Allocator, path: []const u8) Error!SafetensorsFile {
        var file = (try openShardFileIfExists(allocator, path)) orelse return Error.BufferWrapFailed;
        defer file.close();
        if (file.size < 8) return Error.InvalidShape;
        var mapped = try mapOpenedShardFile(&file, file.size);
        errdefer mapped.close();
        var sf = try parseBuffer(allocator, mapped.data, true);
        mapped.data = &.{};
        sf.admission = .path_unadmitted;
        return sf;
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

    fn evictWraps(self: *const SafetensorsFile) void {
        const ctx = self.ctx orelse return;
        if (self.data.len > 0) {
            ctx.wraps.invalidateRange(@ptrCast(self.data.ptr), self.data.len);
        }
    }

    /// Single-owner teardown (#395, #1121 D4/M33): evicts every cached `WrapCache` entry
    /// referencing this mapping on its bound `Context` (each `GpuHold.drop` evicts residency and
    /// commits strictly before releasing backend handles), frees header metadata, and releases
    /// this file's `MappedBacking` reference (synchronously `munmap`ping and releasing the ledger
    /// `Lease` when idle, or deferring to the last in-flight GPU completion if closed while a CB
    /// still reads a wrapped window). Idempotent.
    pub fn deinit(self: *SafetensorsFile) void {
        self.evictWraps();
        self.deinitEntriesOnly();
        if (self.backing) |mb| {
            self.backing = null;
            mb.release();
        } else if (self.is_mmap and self.data.len > 0) {
            std.posix.munmap(self.data);
        }
        self.data = &.{};
        self.is_mmap = false;
        self.ctx = null;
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

    /// Wrap tensor directly into a zero-copy GPU `Tensor` via the bound `Context`'s `WrapCache`
    /// (0 host bytes copied!). Sub-slices the page-window shard buffer in `ctx.wraps` so every
    /// tensor in the same window shares the exact buffer registered by `wire` /
    /// `wireAll`.
    pub fn wrapTensor(
        self: *const SafetensorsFile,
        name: []const u8,
    ) Error!Tensor {
        if (self.admission == .path_unadmitted) return Error.NotAdmitted;
        const ctx = self.ctx orelse return Error.NotAdmitted;
        const m = self.entries.get(name) orelse return Error.FunctionNotFound;
        const dt = m.dtype orelse return Error.UnsupportedDType;
        const abs_start = self.data_base_offset + m.data_start;
        const abs_end = self.data_base_offset + m.data_end;
        const raw_bytes = self.data[abs_start..abs_end];
        if (raw_bytes.len == 0) {
            return Tensor.initContiguous(null, 0, null, m.shape[0..m.ndim], dt);
        }

        const params = try shardWindowParams(ctx.dev);
        const data_start_addr = @intFromPtr(self.data.ptr);
        const data_end_addr = data_start_addr + self.data.len;
        const base_addr = types.alignDown(data_start_addr, params.page);

        const t_start_addr = data_start_addr + abs_start;
        const t_end_addr = data_start_addr + abs_end;
        const win_idx = (t_start_addr - base_addr) / params.window_len;
        const win_lo = base_addr + win_idx * params.window_len;
        const win_hi = win_lo + params.window_len;
        if (t_end_addr <= win_hi) {
            const slice_lo = @max(data_start_addr, win_lo);
            const slice_hi = @min(data_end_addr, win_hi);
            const res = try ctx.wraps.wrapWithBacking(ctx.dev, @ptrFromInt(slice_lo), slice_hi - slice_lo, self.backing, false);
            const off = res.view.byte_offset + (t_start_addr - slice_lo);
            const page_base: [*]u8 = @ptrFromInt(@intFromPtr(raw_bytes.ptr) - off);
            const t = try Tensor.initContiguous(null, 0, null, m.shape[0..m.ndim], dt);
            return t.rebindBuffer(res.view.mtl_buf, page_base, off, res.view.owner);
        }

        // Tensor straddles a page-window boundary: wrap it alone with retained `MappedBacking`.
        const t = try Tensor.initContiguous(null, 0, null, m.shape[0..m.ndim], dt);
        const nb = t.nbytes();
        const res = try ctx.wraps.wrapWithBacking(ctx.dev, @ptrCast(raw_bytes.ptr), nb, self.backing, false);
        const page_base: [*]u8 = @ptrFromInt(@intFromPtr(raw_bytes.ptr) - res.view.byte_offset);
        return t.rebindBuffer(res.view.mtl_buf, page_base, res.view.byte_offset, res.view.owner);
    }

    /// Alias for `wrapTensor` (preserved for existing callers).
    pub fn getGpuTensor(
        self: *const SafetensorsFile,
        name: []const u8,
    ) Error!Tensor {
        return self.wrapTensor(name);
    }

    /// Wraps this shard's entire mapped region into the bound `Context`'s `WrapCache` as page
    /// windows from `alignDown(data.ptr, page)` of length `alignDown(max_buffer_bytes, page)`
    /// and attempts budgeted residency registration through `ctx.wraps.hold_ctx`. Windows of
    /// `.admitted` shards retain `self.backing` and derive reserved status structurally from its
    /// `Lease`, counting against `wired_limit` without double-counting against `reserved`.
    /// Note: when a multi-window shard contains a tensor that straddles a window boundary, the
    /// straddling wrap wires pages that also belong to the adjacent base windows, so `wired`
    /// overcounts those overlapping straddle pages (same as `#1056`; no longer causes refusal
    /// since `#1121` enforces only `wired <= wired_limit` with no per-lease wired cap).
    /// On any partial failure (#395 W06), rolls back via `evictWraps()`, which evicts every
    /// `WrapCache` span overlapping this shard (including any wraps created before the failing
    /// call, matching `deinit()`). Returns the number of wrapped buffer allocations created/reused.
    pub fn wire(
        self: *const SafetensorsFile,
    ) Error!usize {
        if (self.admission == .path_unadmitted) return Error.NotAdmitted;
        const ctx = self.ctx orelse return Error.NotAdmitted;
        if (self.data.len == 0) return 0;
        const params = try shardWindowParams(ctx.dev);
        const data_start_addr = @intFromPtr(self.data.ptr);
        const data_end_addr = data_start_addr + self.data.len;
        const base_addr = types.alignDown(data_start_addr, params.page);

        errdefer self.evictWraps();

        var wrapped_count: usize = 0;
        var any_wired = false;
        var win_lo = base_addr;
        while (win_lo < data_end_addr) {
            const win_hi = win_lo + params.window_len;
            const slice_lo = @max(data_start_addr, win_lo);
            const slice_hi = @min(data_end_addr, win_hi);
            const res = try ctx.wraps.wrapWithBacking(ctx.dev, @ptrFromInt(slice_lo), slice_hi - slice_lo, self.backing, true);
            if (res.wired) any_wired = true;
            wrapped_count += 1;
            if (win_hi <= win_lo) break;
            win_lo = win_hi;
        }

        // If the shard spanned multiple windows, also wrap and register any non-empty tensor
        // that straddles a window boundary.
        if (wrapped_count > 1) {
            var it = self.entries.valueIterator();
            while (it.next()) |m| {
                if (m.data_end == m.data_start) continue;
                const t_start_addr = data_start_addr + self.data_base_offset + m.data_start;
                const t_end_addr = data_start_addr + self.data_base_offset + m.data_end;
                if (((t_start_addr - base_addr) / params.window_len) != ((t_end_addr - 1 - base_addr) / params.window_len)) {
                    const ptr: *const anyopaque = @ptrFromInt(t_start_addr);
                    const res = try ctx.wraps.wrapWithBacking(ctx.dev, ptr, t_end_addr - t_start_addr, self.backing, true);
                    if (res.wired) any_wired = true;
                    wrapped_count += 1;
                }
            }
        }

        if (any_wired) {
            ctx.wraps.hold_ctx.commitResident();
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

    /// Open a model directory against `ctx.dev.ledger()` (I-3) and bind `ctx` as the single
    /// wrap/residency teardown owner (#395):
    /// 1. If `<dir_path>/model.safetensors.index.json` exists, parses `"weight_map"`, validates
    ///    all shard filenames, opens every unique shard fd once (`fstat` rejects non-regular files
    ///    such as FIFOs), sums sizes with checked adds, admits the total ONCE before any `mmap`,
    ///    maps the exact open fds, and runs tensor span checks.
    /// 2. Otherwise falls back to `<dir_path>/model.safetensors`.
    /// 3. Otherwise scans `<dir_path>` for a single `*.safetensors` file (rejecting ambiguous
    ///    multi-file directories missing an index file with `Error.InvalidShape`).
    ///
    /// A missing or damaged weight file is named in `lastWeightError()`.
    pub fn openDir(allocator: Allocator, ctx: *root.Context, dir_path: []const u8) Error!ShardedSafetensors {
        clearWeightDiag();
        if (dir_path.len == 0 or std.mem.indexOfScalar(u8, dir_path, 0) != null) {
            return Error.InvalidShape;
        }

        // 1. Check `<dir_path>/model.safetensors.index.json` first.
        const index_path = try joinDirFile(allocator, dir_path, INDEX_FILENAME);
        defer allocator.free(index_path);
        if (try readRegularFileIfExists(allocator, index_path, MAX_INDEX_BYTES)) |index_bytes| {
            defer allocator.free(index_bytes);
            return openFromIndexJson(allocator, ctx, dir_path, index_bytes);
        }

        // 2. Fall back to `<dir_path>/model.safetensors`.
        const model_path = try joinDirFile(allocator, dir_path, SINGLE_MODEL_FILENAME);
        defer allocator.free(model_path);
        if (try SafetensorsFile.openIfExists(allocator, ctx, model_path)) |single_sf| {
            var owned_sf = single_sf;
            errdefer owned_sf.deinit();
            return fromSingleShard(allocator, owned_sf);
        }

        // 3. Fall back to a sole `*.safetensors` file in `dir_path`.
        var dir = fsopen.openDir(allocator, fsopen.CWD, dir_path, .{ .source = .typed, .max_bytes = 0 }) catch |err| switch (err) {
            fsopen.Error.OutOfMemory => return Error.OutOfMemory,
            else => return Error.BufferWrapFailed,
        };
        defer dir.close();

        var it = fsopen.iterate(allocator, dir.fd) catch |err| switch (err) {
            fsopen.Error.OutOfMemory => return Error.OutOfMemory,
            else => return Error.BufferWrapFailed,
        };
        defer it.deinit();

        var found_name: ?[]u8 = null;
        defer if (found_name) |f| allocator.free(f);

        while (it.next() catch |err| switch (err) {
            fsopen.Error.OutOfMemory => return Error.OutOfMemory,
            else => return Error.BufferWrapFailed,
        }) |ent| {
            if (ent.kind == .directory) continue;
            if (!std.mem.endsWith(u8, ent.name, ".safetensors")) continue;
            if (found_name != null) {
                // Ambiguous multi-shard directory without `model.safetensors.index.json`.
                return Error.InvalidShape;
            }
            found_name = allocator.dupe(u8, ent.name) catch return Error.OutOfMemory;
        }

        const single_name = found_name orelse return Error.BufferWrapFailed;
        const single_path = try joinDirFile(allocator, dir_path, single_name);
        defer allocator.free(single_path);
        return openSingleFile(allocator, ctx, single_path);
    }

    /// Open a single `.safetensors` file directly against `ctx.dev.ledger()`, bound to `ctx`.
    pub fn openSingleFile(allocator: Allocator, ctx: *root.Context, file_path: []const u8) Error!ShardedSafetensors {
        var sf = try SafetensorsFile.open(allocator, ctx, file_path);
        errdefer sf.deinit();
        return fromSingleShard(allocator, sf);
    }

    /// Validate every tensor's page-rounded wrap span across all shards against `dev.maxBufferBytes()`.
    pub fn validateTensorSpans(self: *const ShardedSafetensors, dev: device.Device) Error!void {
        for (self.shards) |*sf| {
            try sf.validateTensorSpans(dev);
        }
    }

    /// Build a `ShardedSafetensors` from in-memory buffers, bind `ctx` as its single teardown
    /// owner (#395), and validate every tensor span for `ctx.dev`.
    pub fn parseFromBuffersForContext(
        allocator: Allocator,
        ctx: *root.Context,
        bufs: []const []align(std.heap.page_size_min) const u8,
    ) Error!ShardedSafetensors {
        var sharded = try parseFromBuffers(allocator, bufs);
        for (sharded.shards) |*sf| sf.ctx = ctx;
        errdefer sharded.deinit();
        try sharded.validateTensorSpans(ctx.dev);
        return sharded;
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
            for (shards_list.items) |*s| s.deinit();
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
        const Loader = struct {
            names: []const []const u8,
            bufs: []const []align(std.heap.page_size_min) const u8,

            fn openShard(self_loader: @This(), alloc: Allocator, shard_filename: []const u8) Error!SafetensorsFile {
                for (self_loader.names, 0..) |n, i| {
                    if (std.mem.eql(u8, n, shard_filename)) {
                        return SafetensorsFile.parseBuffer(alloc, self_loader.bufs[i], false);
                    }
                }
                return Error.BufferWrapFailed;
            }
        };
        return loadFromIndexJsonWithLoader(
            allocator,
            index_json,
            Loader{ .names = shard_names, .bufs = shard_bufs },
        );
    }

    fn openFromIndexJson(
        allocator: Allocator,
        ctx: *root.Context,
        dir_path: []const u8,
        index_json: []const u8,
    ) Error!ShardedSafetensors {
        if (index_json.len == 0 or index_json.len > MAX_INDEX_BYTES) return Error.InvalidShape;

        var parsed = qsyaml.json.parseFromSlice(std.json.Value, allocator, index_json, .{}) catch |err| switch (err) {
            error.OutOfMemory => return Error.OutOfMemory,
            else => return Error.InvalidShape,
        };
        defer parsed.deinit();

        if (parsed.value != .object) return Error.InvalidShape;
        const wm_val = parsed.value.object.get("weight_map") orelse return Error.InvalidShape;
        if (wm_val != .object) return Error.InvalidShape;
        const weight_map = wm_val.object;
        if (weight_map.count() == 0) return Error.InvalidShape;

        // First pass: validate every shard filename and collect unique sorted shard filenames.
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

        std.mem.sort([]const u8, unique_names.items, {}, strLessThan);
        for (unique_names.items, 0..) |name, i| {
            shard_name_to_idx.getPtr(name).?.* = i;
        }

        // Step 1: open every unique shard fd once (`fstat` rejects non-regular files such as FIFOs, N09)
        // and ensure every opened fd closes on both refusal and success (N10).
        var open_files: std.ArrayListUnmanaged(fsopen.File) = .empty;
        defer {
            for (open_files.items) |*f| f.close();
            open_files.deinit(allocator);
        }
        open_files.ensureTotalCapacity(allocator, unique_names.items.len) catch return Error.OutOfMemory;

        var sizes: std.ArrayListUnmanaged(u64) = .empty;
        defer sizes.deinit(allocator);
        sizes.ensureTotalCapacity(allocator, unique_names.items.len) catch return Error.OutOfMemory;

        const host_page = try ctx.dev.pageSize();

        for (unique_names.items, 0..) |shard_name, i| {
            const shard_path = try joinDirFile(allocator, dir_path, shard_name);
            defer allocator.free(shard_path);
            const f = (try openShardFileIfExists(allocator, shard_path)) orelse {
                setWeightDiag("weight file '{s}' is missing", .{shard_name});
                return Error.BufferWrapFailed;
            };
            open_files.appendAssumeCapacity(f);
            if (f.size < 8) {
                setWeightDiag("weight file '{s}' is not complete", .{shard_name});
                return Error.InvalidShape;
            }
            const raw_sz = effectiveShardSize(i, @as(u64, f.size));
            const rounded_sz = types.alignUpChecked(raw_sz, host_page) orelse return Error.MemoryBudgetExceeded;
            sizes.appendAssumeCapacity(rounded_sz);
        }

        // Step 2: checked sum of page-rounded shard sizes (R06, #1121 N1) and single cumulative
        // admission BEFORE any mmap (R05).
        const total_bytes = try sumShardSizesChecked(sizes.items);
        const led = try ctx.dev.ledger();
        var lease = try led.lease(total_bytes, .host_mapped);
        errdefer lease.release();

        runAfterAdmitHook();

        // Step 3: map the exact already-opened fds at their admitted fstat lengths (N02), parse, and span-check.
        var shards_list: std.ArrayListUnmanaged(SafetensorsFile) = .empty;
        errdefer {
            for (shards_list.items) |*s| s.deinit();
            shards_list.deinit(allocator);
        }
        shards_list.ensureTotalCapacity(allocator, open_files.items.len) catch return Error.OutOfMemory;

        var mapped_slices: std.ArrayListUnmanaged([]align(std.heap.page_size_min) const u8) = .empty;
        defer mapped_slices.deinit(allocator);
        mapped_slices.ensureTotalCapacity(allocator, open_files.items.len) catch return Error.OutOfMemory;

        for (open_files.items, unique_names.items) |*f, shard_name| {
            var mapped = try mapOpenedShardFile(f, f.size);
            errdefer mapped.close();
            var sf = SafetensorsFile.parseBuffer(allocator, mapped.data, true) catch |err| {
                if (err != Error.OutOfMemory) setWeightDiag("weight file '{s}' is not complete or not valid", .{shard_name});
                return err;
            };
            mapped.data = &.{};
            sf.admission = .admitted;
            sf.ctx = ctx;
            errdefer sf.deinit();
            try sf.validateTensorSpans(ctx.dev);
            mapped_slices.appendAssumeCapacity(sf.data);
            shards_list.appendAssumeCapacity(sf);
        }

        // Step 4: index every tensor in `weight_map`, borrowing key slices from owned shards.
        var idx: std.StringHashMapUnmanaged(Entry) = .empty;
        errdefer idx.deinit(allocator);
        const cap = std.math.cast(u32, weight_map.count()) orelse return Error.OutOfMemory;
        idx.ensureTotalCapacity(allocator, cap) catch return Error.OutOfMemory;

        var wm_it2 = weight_map.iterator();
        while (wm_it2.next()) |kv| {
            const tensor_name = kv.key_ptr.*;
            const shard_name = kv.value_ptr.string;
            const shard_idx = shard_name_to_idx.get(shard_name) orelse return Error.InvalidShape;
            const meta = shards_list.items[shard_idx].getMeta(tensor_name) orelse {
                setWeightDiag("weight file '{s}' has no tensor '{s}'", .{ shard_name, tensor_name });
                return Error.InvalidShape;
            };

            const gop = idx.getOrPut(allocator, meta.name) catch return Error.OutOfMemory;
            if (gop.found_existing) return Error.InvalidShape;
            gop.value_ptr.* = .{ .shard_idx = shard_idx, .meta = meta };
        }

        // Transfer all mapped slices and the cumulative lease into one shared `MappedBacking`
        // (allocated from `c_allocator` for completion-thread safety, #1121 M33). Each shard holds
        // one ref; wrapped windows retain additional refs.
        const owned_shards = shards_list.toOwnedSlice(allocator) catch return Error.OutOfMemory;
        errdefer {
            for (owned_shards) |*s| s.deinit();
            allocator.free(owned_shards);
        }
        const shared_backing = try buffer.MappedBacking.createMulti(mapped_slices.items, true, lease);
        lease = .{};
        for (owned_shards, 0..) |*s, si| {
            if (si > 0) shared_backing.retain();
            s.backing = shared_backing;
        }
        return .{
            .allocator = allocator,
            .shards = owned_shards,
            .index = idx,
        };
    }

    fn loadFromIndexJsonWithLoader(
        allocator: Allocator,
        index_json: []const u8,
        loader: anytype,
    ) Error!ShardedSafetensors {
        if (index_json.len == 0 or index_json.len > MAX_INDEX_BYTES) return Error.InvalidShape;

        var parsed = qsyaml.json.parseFromSlice(std.json.Value, allocator, index_json, .{}) catch |err| switch (err) {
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

        // Open every unique shard once; errdefer unmaps all opened shards on any failure.
        var shards_list: std.ArrayListUnmanaged(SafetensorsFile) = .empty;
        errdefer {
            for (shards_list.items) |*s| s.deinit();
            shards_list.deinit(allocator);
        }
        shards_list.ensureTotalCapacity(allocator, unique_names.items.len) catch return Error.OutOfMemory;

        for (unique_names.items) |shard_name| {
            const sf = try loader.openShard(allocator, shard_name);
            shards_list.appendAssumeCapacity(sf);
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
            const meta = shards_list.items[shard_idx].getMeta(tensor_name) orelse return Error.InvalidShape;

            const gop = idx.getOrPut(allocator, meta.name) catch return Error.OutOfMemory;
            if (gop.found_existing) return Error.InvalidShape;
            gop.value_ptr.* = .{ .shard_idx = shard_idx, .meta = meta };
        }

        const owned_shards = shards_list.toOwnedSlice(allocator) catch return Error.OutOfMemory;
        return .{
            .allocator = allocator,
            .shards = owned_shards,
            .index = idx,
        };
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

    /// Single-owner teardown (#395, #1121 D4/M33): tears down every shard (evicting cached wraps
    /// and committing residency removal on the bound `Context` before dropping its `MappedBacking`
    /// reference), freeing owned index/shard allocations. When idle, all shard mappings `munmap`
    /// and the cumulative `Lease` releases before `deinit()` returns; if a GPU CB still holds a
    /// wrapped window, `munmap` and `Lease.release()` defer safely until completion. Idempotent.
    pub fn deinit(self: *ShardedSafetensors) void {
        self.index.deinit(self.allocator);
        self.index = .empty;
        for (self.shards) |*s| {
            s.deinit();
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

    /// Wrap tensor `name` directly into a zero-copy GPU `Tensor` via the bound `Context`'s
    /// `WrapCache` (delegates to the owning shard's `wrapTensor`, 0 host bytes copied).
    pub fn wrapTensor(
        self: *const ShardedSafetensors,
        name: []const u8,
    ) Error!Tensor {
        const e = self.index.get(name) orelse return Error.FunctionNotFound;
        return self.shards[e.shard_idx].wrapTensor(name);
    }

    /// Wraps each shard's entire `mmap` region once (splitting into `<= dev.info.max_buffer_bytes`
    /// page-aligned chunks if needed) and attempts budgeted residency registration through
    /// the bound `Context`. On any partial failure (#395 W06), rolls back via `evictWraps()` across
    /// the failing shard and all previously completed shards (evicting every `WrapCache` span
    /// overlapping those shards, including wraps created before the failing call, matching
    /// `deinit()`). Returns total wrapped buffer chunks.
    pub fn wireAll(
        self: *const ShardedSafetensors,
    ) Error!usize {
        var total_wrapped: usize = 0;
        var done_shards: usize = 0;
        errdefer {
            for (self.shards[0..done_shards]) |*sf| {
                sf.evictWraps();
            }
        }
        for (self.shards) |*sf| {
            total_wrapped += try sf.wire();
            done_shards += 1;
        }
        return total_wrapped;
    }

    /// Iterate over all `(tensor_name -> Entry{ shard_idx, meta })` pairs in the model.
    pub fn iterator(self: *const ShardedSafetensors) Iterator {
        return self.index.iterator();
    }

    /// Returns a lexicographically sorted slice of all tensor names in the model.
    /// Caller owns the returned slice (`allocator.free(names)`); each string slice borrows
    /// from `self` and remains valid until `self.close()`.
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

    pub const Slab = struct {
        buf: buffer.Buffer,
        used: usize = 0,
    };

    allocator: Allocator,
    ctx: *root.Context,
    alignment: usize = DEFAULT_ALIGNMENT,
    next_slab_bytes: usize = INITIAL_SLAB_BYTES,
    max_slab_bytes: usize = MAX_SLAB_BYTES,
    slabs: std.ArrayListUnmanaged(Slab) = .empty,
    total_copied_bytes: usize = 0,
    copied_tensor_count: usize = 0,

    /// Bind an `AlignedWeightArena` to `ctx` (`#1121` P2). Slabs allocate from `ctx.dev`,
    /// attach to `ctx.holdContext()`, wire on creation, and commit residency automatically.
    pub fn initWithContext(allocator: Allocator, ctx: *root.Context) AlignedWeightArena {
        return .{ .allocator = allocator, .ctx = ctx };
    }

    pub fn needsAlignment(byte_offset: usize, nbytes: usize, max_bytes: usize) bool {
        if (max_bytes == 0 or nbytes == 0 or nbytes > max_bytes) return false;
        return (byte_offset & (DEFAULT_ALIGNMENT - 1)) != 0;
    }

    /// Copies `src` into a `self.alignment`-aligned offset inside a GPU slab owned by `self.ctx`
    /// (direct memcpy on unified memory; DMA upload via `copyFromHost` on discrete VRAM),
    /// wiring and committing newly created slabs automatically.
    pub fn copyAligned(
        self: *AlignedWeightArena,
        src: []const u8,
        shape: []const i32,
        dtype: DType,
    ) Error!Tensor {
        var out = try Tensor.initContiguous(null, 0, null, shape, dtype);
        if (out.nbytes() != src.len) return Error.InvalidShape;
        if (src.len == 0) return out;
        const dev = self.ctx.dev;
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
            const page = try dev.pageSize();
            const needed = types.alignUpChecked(src.len, page) orelse return Error.InvalidShape;
            const slab_len = @max(self.next_slab_bytes, needed);
            var buf = try self.ctx.allocBuffer(slab_len);
            errdefer buf.deinit();
            if (dev.info.has_unified_memory and buf.ptr == null) return Error.UnsupportedOperation;
            self.slabs.append(self.allocator, .{ .buf = buf, .used = 0 }) catch return Error.OutOfMemory;
            const new_idx = self.slabs.items.len - 1;
            if (self.slabs.items[new_idx].buf.wire()) {
                self.ctx.hold_ctx.commitResident();
            }
            if (self.next_slab_bytes < self.max_slab_bytes) {
                self.next_slab_bytes = @min(self.max_slab_bytes, self.next_slab_bytes * 2);
            }
            target_slab_idx = new_idx;
            target_off = 0;
        }

        const slab = &self.slabs.items[target_slab_idx.?];
        const host_base: ?[*]u8 = if (dev.info.has_unified_memory) blk: {
            const dst_ptr = slab.buf.ptr.? + target_off;
            @memcpy(dst_ptr[0..src.len], src);
            break :blk slab.buf.ptr;
        } else blk: {
            try slab.buf.copyFromHost(self.ctx.queue, target_off, src);
            break :blk null;
        };
        slab.used = target_off + src.len;
        self.total_copied_bytes += src.len;
        self.copied_tensor_count += 1;

        return out.rebindBuffer(slab.buf.raw, host_base, target_off, slab.buf.ownerHold());
    }

    /// Drops every slab's arena reference (#395 W08). Each slab's `GpuHold.drop`
    /// automatically evicts residency and commits via its bound `HoldContext` strictly before
    /// `bufferRelease` (safely deferred if an in-flight GPU command buffer still holds a ref).
    pub fn deinit(self: *AlignedWeightArena) void {
        for (self.slabs.items) |*slab| {
            slab.buf.deinit();
        }
        self.slabs.deinit(self.allocator);
        self.slabs = .empty;
        self.total_copied_bytes = 0;
        self.copied_tensor_count = 0;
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

test "weights: ShardedSafetensors wrapTensor & wireAll with mock HAL and chunking" {
    const alloc = std.testing.allocator;
    const hal = root.backend;

    const MockState = struct {
        wrap_calls: usize = 0,
        resident_calls: usize = 0,
        remove_calls: usize = 0,
        commit_calls: usize = 0,
        last_queue: ?*anyopaque = null,

        fn wrapNoCopy(dev_raw: *anyopaque, aligned_ptr: *anyopaque, aligned_len: usize) Error!*anyopaque {
            _ = aligned_len;
            const st: *@This() = @ptrCast(@alignCast(dev_raw));
            st.wrap_calls += 1;
            return aligned_ptr;
        }

        fn releaseBuf(_: *anyopaque) void {}

        fn makeRes(queue_raw: *anyopaque, buf_raw: *anyopaque) void {
            _ = buf_raw;
            const st: *@This() = @ptrCast(@alignCast(queue_raw));
            st.resident_calls += 1;
            st.last_queue = queue_raw;
        }

        fn remRes(queue_raw: *anyopaque, buf_raw: *anyopaque) void {
            _ = buf_raw;
            const st: *@This() = @ptrCast(@alignCast(queue_raw));
            st.remove_calls += 1;
        }

        fn commitRes(queue_raw: *anyopaque) void {
            const st: *@This() = @ptrCast(@alignCast(queue_raw));
            st.commit_calls += 1;
        }
    };

    const qd = root.quickdevice;
    var prof_big: qd.DeviceProfile = .{};
    defer prof_big.deinit(alloc);
    try prof_big.setField(alloc, .page_size, 16384, .host);
    try prof_big.setField(alloc, .max_buffer_bytes, 256 * 1024 * 1024 * 1024, .host);
    try prof_big.setField(alloc, .recommended_working_set_bytes, 256 * 1024 * 1024 * 1024, .host);
    const facts_big = try device_facts.initForTest(&prof_big);
    defer device_facts.deinitForTest(facts_big);

    var st: MockState = .{};
    var mock_vt = hal.stubVTable(.metal);
    mock_vt.bufferWrapHostNoCopy = MockState.wrapNoCopy;
    mock_vt.bufferRelease = MockState.releaseBuf;
    mock_vt.residencyAdd = MockState.makeRes;
    mock_vt.residencyRemove = MockState.remRes;
    mock_vt.residencyCommit = MockState.commitRes;

    const dev: device.Device = .{
        .vt = &mock_vt,
        .raw = @ptrCast(&st),
        .info = .{
            .backend = .metal,
            .max_buffer_bytes = 256 * 1024 * 1024 * 1024,
            .has_unified_memory = true,
        },
        .env = try root.config.snapshot(),
        .facts = facts_big,
    };
    const stream: device.Stream = .{ .vt = &mock_vt, .raw = @ptrCast(&st) };
    var ctx_big = try root.Context.initFromDeviceAndStream(alloc, dev, stream);
    defer ctx_big.deinit();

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
    var sharded = try ShardedSafetensors.parseFromBuffersForContext(alloc, &ctx_big, &bufs);
    defer sharded.deinit();

    // Register all shards resident first (1 chunk per shard => 2 wraps, 2 resident calls).
    const n_res = try sharded.wireAll();
    try std.testing.expectEqual(@as(usize, 2), n_res);
    try std.testing.expectEqual(@as(usize, 2), st.wrap_calls);
    try std.testing.expectEqual(@as(usize, 2), st.resident_calls);
    try std.testing.expectEqual(@as(usize, 2), st.commit_calls);

    // Wrapping tensors in shard 0 & shard 1 must reuse the exact same shard MTLBuffers (0 new wraps!).
    const t0 = try sharded.wrapTensor("w0");
    const t1 = try sharded.wrapTensor("w1");
    const t2 = try sharded.wrapTensor("w2");
    try std.testing.expectEqual(@as(usize, 2), st.wrap_calls);
    try std.testing.expectEqual(t0.mtlBuf(), t1.mtlBuf());
    try std.testing.expect(t0.mtlBuf() != t2.mtlBuf());
    try std.testing.expectEqual(t0.byteOffset() + 8, t1.byteOffset());
    try std.testing.expectEqual(@intFromPtr(sharded.getBytes("w1").?.ptr), @intFromPtr(t1.hostPtr().?));

    // Empty 0-element tensor must return null mtl_buf without calling bufferWrapHostNoCopy.
    const tz = try sharded.wrapTensor("z");
    try std.testing.expectEqual(@as(?*anyopaque, null), tz.mtlBuf());
    try std.testing.expectEqual(@as(usize, 0), tz.elemCount());
    try std.testing.expectEqual(@as(usize, 2), st.wrap_calls);

    // Unknown tensor returns FunctionNotFound.
    try std.testing.expectError(Error.FunctionNotFound, sharded.wrapTensor("no_such_tensor"));

    // Tearing down via deinit() must evict WrapCache entries and residency cleanly without passing a cache.
    sharded.deinit();
    try std.testing.expectEqual(@as(usize, 0), ctx_big.wraps.count());
    try std.testing.expectEqual(@as(usize, 2), st.remove_calls);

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

    var prof_small: qd.DeviceProfile = .{};
    defer prof_small.deinit(alloc);
    try prof_small.setField(alloc, .page_size, 16384, .host);
    try prof_small.setField(alloc, .max_buffer_bytes, 32768, .host);
    try prof_small.setField(alloc, .recommended_working_set_bytes, 64 * 1024 * 1024, .host);
    const facts_small = try device_facts.initForTest(&prof_small);
    defer device_facts.deinitForTest(facts_small);

    var small_st: MockState = .{};
    const small_dev: device.Device = .{
        .vt = &mock_vt,
        .raw = @ptrCast(&small_st),
        .info = .{
            .backend = .metal,
            .max_buffer_bytes = 32768,
            .has_unified_memory = true,
        },
        .env = try root.config.snapshot(),
        .facts = facts_small,
    };
    const small_stream: device.Stream = .{ .vt = &mock_vt, .raw = @ptrCast(&small_st) };
    var ctx_small = try root.Context.initFromDeviceAndStream(alloc, small_dev, small_stream);
    defer ctx_small.deinit();

    const big_bufs = [_][]align(std.heap.page_size_min) const u8{big_buf};
    var big_sharded = try ShardedSafetensors.parseFromBuffersForContext(alloc, &ctx_small, &big_bufs);
    defer big_sharded.deinit();

    const big_res = try big_sharded.wireAll();
    // 2 base chunks (or 3 on 4KB-page hosts) + 1 straddling tensor wrap.
    try std.testing.expect(big_res >= 3);
    const wraps_after_res = small_st.wrap_calls;
    const t_lo = try big_sharded.wrapTensor("t_lo");
    const t_straddle = try big_sharded.wrapTensor("t_straddle");
    const t_hi = try big_sharded.wrapTensor("t_hi");
    try std.testing.expectEqual(@as(usize, 64), t_lo.nbytes());
    try std.testing.expectEqual(@as(usize, 2048), t_straddle.nbytes());
    try std.testing.expectEqual(@as(usize, 64), t_hi.nbytes());
    try std.testing.expectEqual(wraps_after_res, small_st.wrap_calls);
}

test "weights: ShardedSafetensors.openDir (indexed, model.safetensors, single *.safetensors, ambiguous) & openSingleFile" {
    const alloc = std.testing.allocator;
    const hal = root.backend;
    const qd = root.quickdevice;

    var prof: qd.DeviceProfile = .{};
    defer prof.deinit(alloc);
    try prof.setField(alloc, .page_size, 16384, .host);
    try prof.setField(alloc, .max_buffer_bytes, 64 * 1024 * 1024, .host);
    try prof.setField(alloc, .recommended_working_set_bytes, 64 * 1024 * 1024, .host);
    const facts = try device_facts.initForTest(&prof);
    defer device_facts.deinitForTest(facts);

    const stub_vt = hal.stubVTable(.metal);
    var mock_ctx = try root.Context.initForTest(alloc, &stub_vt, facts);
    defer mock_ctx.deinit();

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
    const root_dir = try std.fmt.allocPrint(alloc, ".zig-cache/tmp/{s}", .{&tmp.sub_path});
    defer alloc.free(root_dir);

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
    const sharded_dir = try std.fmt.allocPrint(alloc, "{s}/sharded", .{root_dir});
    defer alloc.free(sharded_dir);
    var m1 = try ShardedSafetensors.openDir(alloc, &mock_ctx, sharded_dir);
    defer m1.deinit();
    try std.testing.expectEqual(@as(usize, 2), m1.shardCount());
    try std.testing.expectEqual(@as(usize, 2), m1.count());
    try std.testing.expectEqualSlices(u8, &pay_a, m1.getBytes("layer0.w").?);
    try std.testing.expectEqualSlices(u8, &pay_b, m1.getBytes("layer1.w").?);

    // 2. Fallback to `model.safetensors`.
    try tmp.dir.createDirPath(std.testing.io, "single_default");
    try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "single_default/model.safetensors", .data = buf_a });
    const default_dir = try std.fmt.allocPrint(alloc, "{s}/single_default", .{root_dir});
    defer alloc.free(default_dir);
    var m2 = try ShardedSafetensors.openDir(alloc, &mock_ctx, default_dir);
    defer m2.deinit();
    try std.testing.expectEqual(@as(usize, 1), m2.shardCount());
    try std.testing.expectEqualSlices(u8, &pay_a, m2.getBytes("layer0.w").?);

    // 3. Fallback to sole `*.safetensors` file when `model.safetensors` is absent.
    try tmp.dir.createDirPath(std.testing.io, "single_custom");
    try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "single_custom/dflash2.safetensors", .data = buf_b });
    const custom_dir = try std.fmt.allocPrint(alloc, "{s}/single_custom", .{root_dir});
    defer alloc.free(custom_dir);
    var m3 = try ShardedSafetensors.openDir(alloc, &mock_ctx, custom_dir);
    defer m3.deinit();
    try std.testing.expectEqual(@as(usize, 1), m3.shardCount());
    try std.testing.expectEqualSlices(u8, &pay_b, m3.getBytes("layer1.w").?);

    // 4. Direct openSingleFile.
    const single_file = try std.fmt.allocPrint(alloc, "{s}/single_custom/dflash2.safetensors", .{root_dir});
    defer alloc.free(single_file);
    var m4 = try ShardedSafetensors.openSingleFile(alloc, &mock_ctx, single_file);
    defer m4.deinit();
    try std.testing.expectEqual(@as(usize, 1), m4.count());
    try std.testing.expectEqualSlices(u8, &pay_b, m4.getBytes("layer1.w").?);

    // 5. Ambiguous multi-file directory without index.json must fail with InvalidShape.
    try tmp.dir.createDirPath(std.testing.io, "ambiguous");
    try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "ambiguous/a.safetensors", .data = buf_a });
    try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "ambiguous/b.safetensors", .data = buf_b });
    const ambig_dir = try std.fmt.allocPrint(alloc, "{s}/ambiguous", .{root_dir});
    defer alloc.free(ambig_dir);
    try std.testing.expectError(Error.InvalidShape, ShardedSafetensors.openDir(alloc, &mock_ctx, ambig_dir));

    // 6. Empty directory must fail cleanly.
    try tmp.dir.createDirPath(std.testing.io, "empty_dir");
    const empty_dir = try std.fmt.allocPrint(alloc, "{s}/empty_dir", .{root_dir});
    defer alloc.free(empty_dir);
    try std.testing.expectError(Error.BufferWrapFailed, ShardedSafetensors.openDir(alloc, &mock_ctx, empty_dir));

    // 7. #1800: the error names the weight file that is wrong, and the next open forgets it.
    const shard_2 = "sharded/model-00002-of-00002.safetensors";
    for ([_]struct { data: ?[]const u8, err: Error, text: []const u8 }{
        .{ .data = null, .err = Error.BufferWrapFailed, .text = "weight file 'model-00002-of-00002.safetensors' is missing" },
        .{ .data = buf_b[0..4], .err = Error.InvalidShape, .text = "weight file 'model-00002-of-00002.safetensors' is not complete" },
        .{ .data = buf_b[0 .. buf_b.len - 1], .err = Error.InvalidShape, .text = "weight file 'model-00002-of-00002.safetensors' is not complete or not valid" },
        .{ .data = buf_a, .err = Error.InvalidShape, .text = "weight file 'model-00002-of-00002.safetensors' has no tensor 'layer1.w'" },
    }) |c| {
        try tmp.dir.deleteFile(std.testing.io, shard_2);
        if (c.data) |d| try tmp.dir.writeFile(std.testing.io, .{ .sub_path = shard_2, .data = d });
        try std.testing.expectError(c.err, ShardedSafetensors.openDir(alloc, &mock_ctx, sharded_dir));
        try std.testing.expectEqualStrings(c.text, lastWeightError());
        if (c.data == null) try tmp.dir.writeFile(std.testing.io, .{ .sub_path = shard_2, .data = buf_b });
    }
    try std.testing.expectError(Error.BufferWrapFailed, ShardedSafetensors.openDir(alloc, &mock_ctx, empty_dir));
    try std.testing.expectEqualStrings("", lastWeightError());
}

test "weights: AlignedWeightArena alignment predicate and mock slab rollover" {
    const alloc = std.testing.allocator;

    // 1. Alignment predicate checks.
    try std.testing.expect(!AlignedWeightArena.needsAlignment(0, 1024, 16 * 1024 * 1024));
    try std.testing.expect(!AlignedWeightArena.needsAlignment(128, 1024, 16 * 1024 * 1024));
    try std.testing.expect(AlignedWeightArena.needsAlignment(8, 1024, 16 * 1024 * 1024));
    try std.testing.expect(AlignedWeightArena.needsAlignment(64, 1024, 16 * 1024 * 1024));
    try std.testing.expect(!AlignedWeightArena.needsAlignment(8, 1024, 0));
    try std.testing.expect(!AlignedWeightArena.needsAlignment(8, 0, 16 * 1024 * 1024));
    try std.testing.expect(!AlignedWeightArena.needsAlignment(8, 32 * 1024 * 1024, 16 * 1024 * 1024));

    // 2. Slab bump allocation, 128-byte offset alignment, and rollover using a mock unified backend.
    const hal = root.backend;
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
        var res_commits: usize = 0;
        fn addRes(_: *anyopaque, _: *anyopaque) void {
            res_adds += 1;
        }
        fn evictRes(_: *anyopaque, _: *anyopaque) void {
            res_evicts += 1;
        }
        fn commitRes(_: *anyopaque) void {
            res_commits += 1;
        }
    };
    Mock.res_adds = 0;
    Mock.res_evicts = 0;
    Mock.res_commits = 0;

    const qd = root.quickdevice;
    var prof_a: qd.DeviceProfile = .{};
    defer prof_a.deinit(alloc);
    try prof_a.setField(alloc, .page_size, 16384, .host);
    try prof_a.setField(alloc, .max_buffer_bytes, 64 * 1024 * 1024, .host);
    try prof_a.setField(alloc, .recommended_working_set_bytes, 64 * 1024 * 1024, .host);
    const facts_a = try device_facts.initForTest(&prof_a);
    defer device_facts.deinitForTest(facts_a);

    var mock_vt = hal.stubVTable(.metal);
    mock_vt.bufferAlloc = Mock.bufferAlloc;
    mock_vt.bufferRelease = Mock.bufferRelease;
    mock_vt.residencyAdd = Mock.addRes;
    mock_vt.residencyRemove = Mock.evictRes;
    mock_vt.residencyCommit = Mock.commitRes;

    var ctx = try root.Context.initForTest(alloc, &mock_vt, facts_a);
    defer ctx.deinit();

    var arena = AlignedWeightArena.initWithContext(alloc, &ctx);
    arena.next_slab_bytes = 16384;
    arena.max_slab_bytes = 16384;
    {
        defer arena.deinit();

        const p1 = [_]u8{ 1, 2, 3, 4, 5, 6, 7, 8 };
        const t1 = try arena.copyAligned(&p1, &.{4}, .bfloat16);
        try std.testing.expectEqual(@as(usize, 0), t1.byteOffset());
        try std.testing.expectEqual(@as(usize, 1), Mock.res_adds);
        try std.testing.expectEqual(@as(usize, 1), Mock.res_commits);

        const p2 = [_]u8{ 0xAA, 0xBB, 0xCC, 0xDD };
        const t2 = try arena.copyAligned(&p2, &.{1}, .float32);
        try std.testing.expectEqual(@as(usize, 128), t2.byteOffset());
        try std.testing.expectEqual(t1.mtlBuf(), t2.mtlBuf());
        try std.testing.expectEqual(@as(usize, 1), Mock.res_commits);
        try std.testing.expectEqualSlices(u8, &p2, @as([*]const u8, @ptrCast(t2.hostPtr().?))[0..p2.len]);

        // Mismatched shape/src.len must fail cleanly without mutating arena counters.
        try std.testing.expectError(Error.InvalidShape, arena.copyAligned(&p2, &.{2}, .float32));
        try std.testing.expectEqual(@as(usize, 2), arena.copied_tensor_count);

        // Rollover onto a second slab when remaining capacity < payload size.
        const p3 = try alloc.alloc(u8, 16384);
        defer alloc.free(p3);
        for (p3, 0..) |*b, idx| b.* = @truncate(idx);
        const t3 = try arena.copyAligned(p3, &.{16384}, .int8);
        try std.testing.expectEqual(@as(usize, 0), t3.byteOffset());
        try std.testing.expect(t3.mtlBuf() != t1.mtlBuf());
        try std.testing.expectEqual(@as(usize, 2), arena.slabs.items.len);
        try std.testing.expectEqual(@as(usize, 2), Mock.res_adds);
        try std.testing.expectEqual(@as(usize, 2), Mock.res_commits);
        try std.testing.expectEqual(@as(usize, 3), arena.copied_tensor_count);
        try std.testing.expectEqual(@as(usize, p1.len + p2.len + p3.len), arena.total_copied_bytes);
        try std.testing.expectEqualSlices(u8, p3, @as([*]const u8, @ptrCast(t3.hostPtr().?))[0..p3.len]);
    }
    try std.testing.expectEqual(@as(usize, 2), Mock.res_evicts);
}

test "weights (#1860): setWeightDiag truncates overflow cleanly with no NUL or stale tail" {
    const alloc = std.testing.allocator;
    // Start with a short message (leaving NUL bytes in the tail of tl_weight_diag_buf).
    @memset(&tl_weight_diag_buf, 0);
    setWeightDiag("short", .{});
    try std.testing.expectEqualStrings("short", lastWeightError());

    // Case 1: string overflow (>256 bytes) — must contain no NUL and be a prefix of the full message.
    const long_name: [300]u8 = @splat('A');
    setWeightDiag("prefix:{s}:tail", .{&long_name});
    const full1 = try std.fmt.allocPrint(alloc, "prefix:{s}:tail", .{&long_name});
    defer alloc.free(full1);
    const got1 = lastWeightError();
    try std.testing.expect(got1.len > 0 and got1.len <= tl_weight_diag_buf.len);
    try std.testing.expect(std.mem.indexOfScalar(u8, got1, 0) == null);
    try std.testing.expect(std.mem.startsWith(u8, full1, got1));

    // Case 2: integer format overflowing the remaining tail after a 250-byte prefix with a zeroed
    // buffer (catches bufPrint returning the full 256-byte slice with trailing NUL bytes).
    @memset(&tl_weight_diag_buf, 0);
    setWeightDiag("short", .{});
    const p250: [250]u8 = @splat('B');
    setWeightDiag("{s}:{d}", .{ &p250, @as(u64, 123456789012345) });
    const full2 = try std.fmt.allocPrint(alloc, "{s}:{d}", .{ &p250, @as(u64, 123456789012345) });
    defer alloc.free(full2);
    const got2 = lastWeightError();
    try std.testing.expect(got2.len > 0 and got2.len <= tl_weight_diag_buf.len);
    try std.testing.expect(std.mem.indexOfScalar(u8, got2, 0) == null);
    try std.testing.expect(std.mem.startsWith(u8, full2, got2));

    // Case 3: same integer overflow after a prior 256-byte message (catches stale tail bytes).
    const stale256: [256]u8 = @splat('Z');
    setWeightDiag("{s}", .{&stale256});
    setWeightDiag("short", .{});
    setWeightDiag("{s}:{d}", .{ &p250, @as(u64, 123456789012345) });
    const got3 = lastWeightError();
    try std.testing.expect(got3.len > 0 and got3.len <= tl_weight_diag_buf.len);
    try std.testing.expect(std.mem.indexOfScalar(u8, got3, 'Z') == null);
    try std.testing.expect(std.mem.startsWith(u8, full2, got3));
}
