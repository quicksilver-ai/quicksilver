//! Quicksilver Backend-Agnostic GPU Buffer management + 16 KB page-aligned zero-copy WrapCache.
//!
//! Supports both:
//! - Unified memory (`.unified_shared` on Apple Silicon / Grace Hopper / AMD Strix Halo APU):
//!   `ptr` is directly host-accessible and `copyFromHost`/`copyToHost` perform direct `memcpy`.
//! - Discrete VRAM (`.device_local` on NVIDIA CUDA / AMD CDNA): `ptr` is null and explicit
//!   `copyFromHost`/`copyToHost` invoke backend DMA transfers over `Stream`.

const std = @import("std");
const types = @import("types.zig");
const device = @import("device.zig");
const hal = @import("backend/backend.zig");
const Error = types.Error;
const Tensor = types.Tensor;
const DType = types.DType;
const MemoryDomain = hal.MemoryDomain;

pub const Buffer = struct {
    vt: *const hal.VTable,
    raw: *anyopaque,
    ptr: ?[*]u8,
    len: usize,
    domain: MemoryDomain,

    pub fn alloc(dev: device.Device, length: usize) Error!Buffer {
        const default_domain: MemoryDomain = if (dev.info.has_unified_memory) .unified_shared else .device_local;
        return allocDomain(dev, length, default_domain);
    }

    pub fn allocDomain(dev: device.Device, length: usize, domain: MemoryDomain) Error!Buffer {
        const rb = try dev.vt.bufferAlloc(dev.raw, length, domain);
        return .{
            .vt = dev.vt,
            .raw = rb.raw,
            .ptr = rb.host_ptr,
            .len = rb.len,
            .domain = rb.domain,
        };
    }

    pub fn deinit(self: *Buffer) void {
        self.vt.bufferRelease(self.raw);
        self.len = 0;
        self.ptr = null;
    }

    pub fn retainRaw(self: Buffer) ?*anyopaque {
        return self.vt.bufferRetain(self.raw);
    }

    pub fn releaseRaw(vt: *const hal.VTable, raw: ?*anyopaque) void {
        if (raw) |r| vt.bufferRelease(r);
    }

    pub fn bytes(self: Buffer) ?[]u8 {
        const p = self.ptr orelse return null;
        return p[0..self.len];
    }

    pub fn sliceAs(self: Buffer, comptime T: type, count: usize) ?[]T {
        const p = self.ptr orelse return null;
        std.debug.assert(count * @sizeOf(T) <= self.len);
        const aligned: [*]T = @ptrCast(@alignCast(p));
        return aligned[0..count];
    }

    /// Portable host-to-device copy (direct memcpy on unified memory; DMA copy on CUDA/HIP discrete VRAM).
    pub fn copyFromHost(self: Buffer, stream: device.Stream, dst_offset: usize, src: []const u8) Error!void {
        if (stream.vt != self.vt) return Error.UnsupportedOperation;
        return self.vt.copyH2D(stream.raw, self.raw, dst_offset, src);
    }

    /// Portable device-to-host copy (direct memcpy on unified memory; DMA copy on CUDA/HIP discrete VRAM).
    pub fn copyToHost(self: Buffer, stream: device.Stream, dst: []u8, src_offset: usize) Error!void {
        if (stream.vt != self.vt) return Error.UnsupportedOperation;
        return self.vt.copyD2H(stream.raw, dst, self.raw, src_offset);
    }

    pub fn asTensor(self: Buffer, dims: []const i32, dtype: DType) Error!Tensor {
        const t = try Tensor.initContiguous(self.raw, 0, self.ptr, dims, dtype);
        if (t.nbytes() > self.len) return Error.InvalidShape;
        return t;
    }

    /// Create a one-shot (non-cached) 16 KB page-aligned zero-copy wrapper over an external host pointer.
    /// Lifetime contract: both `view.mtl_buf` (released via `Buffer.releaseRaw(dev.vt, view.mtl_buf)`)
    /// AND the underlying host pages `data_ptr[0..nbytes]` MUST remain alive until GPU completion
    /// (`cb.wait()` / `cb.commitAndWait()`) — especially for `unretained = true` command buffers which
    /// do not retain bound `MTLBuffer`s.
    /// Use this for ephemeral per-step inputs so they never pollute `WrapCache` or risk stale page mappings.
    pub fn wrapExternalNoCopy(
        dev: device.Device,
        data_ptr: *const anyopaque,
        nbytes: usize,
    ) Error!WrappedView {
        const bounds = try WrapCache.computePageBoundsChecked(@intFromPtr(data_ptr), nbytes);
        const wrapped = try dev.vt.bufferWrapHostNoCopy(
            dev.raw,
            @ptrFromInt(bounds.base),
            bounds.len,
        );
        return .{ .mtl_buf = wrapped, .byte_offset = bounds.off };
    }
};

pub const WrapKey = struct {
    page_base: usize,
    page_len: usize,
};

pub const WrappedView = struct {
    mtl_buf: *anyopaque,
    byte_offset: usize,
};

/// Thread-safe zero-copy cache wrapping external unified-memory allocations (e.g., MLX weight tensors,
/// KV pools, mmap safetensors tables) into 16 KB page-aligned backend buffers.
pub const WrapCache = struct {
    const WrapEntry = struct {
        mtl_buf: *anyopaque,
        resident: bool = false,
    };

    allocator: std.mem.Allocator,
    vt: *const hal.VTable,
    mu: std.c.pthread_mutex_t = std.c.PTHREAD_MUTEX_INITIALIZER,
    map: std.AutoHashMapUnmanaged(WrapKey, WrapEntry) = .{},
    res_evict_ctx: ?*anyopaque = null,
    res_evict_fn: ?*const fn (*anyopaque, *anyopaque) void = null,
    res_commit_fn: ?*const fn (*anyopaque) void = null,

    pub fn init(allocator: std.mem.Allocator) WrapCache {
        return initWithVTable(allocator, hal.defaultVTable());
    }

    pub fn initWithVTable(allocator: std.mem.Allocator, vt: *const hal.VTable) WrapCache {
        return .{ .allocator = allocator, .vt = vt };
    }

    /// Construct a `WrapCache` with residency eviction hooks already configured, without touching
    /// `self.mu` (leaving `PTHREAD_MUTEX_INITIALIZER` uninitialized/movable until in place).
    pub fn initWithVTableAndResidency(
        allocator: std.mem.Allocator,
        vt: *const hal.VTable,
        evict_ctx: ?*anyopaque,
        evict_fn: ?*const fn (*anyopaque, *anyopaque) void,
        commit_fn: ?*const fn (*anyopaque) void,
    ) WrapCache {
        return .{
            .allocator = allocator,
            .vt = vt,
            .res_evict_ctx = evict_ctx,
            .res_evict_fn = evict_fn,
            .res_commit_fn = commit_fn,
        };
    }

    /// Configure default residency eviction hooks so `deinit()` and `invalidateRange*()`
    /// automatically evict any `resident == true` entries before `bufferRelease`.
    pub fn setResidencyEvictHooks(
        self: *WrapCache,
        evict_ctx: ?*anyopaque,
        evict_fn: ?*const fn (*anyopaque, *anyopaque) void,
        commit_fn: ?*const fn (*anyopaque) void,
    ) void {
        _ = std.c.pthread_mutex_lock(&self.mu);
        defer _ = std.c.pthread_mutex_unlock(&self.mu);
        self.res_evict_ctx = evict_ctx;
        self.res_evict_fn = evict_fn;
        self.res_commit_fn = commit_fn;
    }

    pub fn deinit(self: *WrapCache) void {
        _ = std.c.pthread_mutex_lock(&self.mu);
        var any_evicted = false;
        const ec = self.res_evict_ctx;
        const ef = self.res_evict_fn;
        const cf = self.res_commit_fn;
        var it = self.map.valueIterator();
        while (it.next()) |ent| {
            if (ent.resident) {
                if (ef) |f| {
                    if (ec) |c| {
                        f(c, ent.mtl_buf);
                        any_evicted = true;
                    }
                }
            }
        }
        if (any_evicted) {
            if (cf) |f| {
                if (ec) |c| f(c);
            }
        }
        var it2 = self.map.valueIterator();
        while (it2.next()) |ent| {
            self.vt.bufferRelease(ent.mtl_buf);
        }
        self.map.deinit(self.allocator);
        _ = std.c.pthread_mutex_unlock(&self.mu);
        _ = std.c.pthread_mutex_destroy(&self.mu);
    }

    pub const PageBounds = struct { base: usize, off: usize, len: usize };

    pub fn computePageBoundsChecked(ptr_addr: usize, nbytes: usize) Error!PageBounds {
        const base = types.alignDown(ptr_addr, types.APPLE_PAGE_SIZE);
        const off = ptr_addr - base;
        const end_raw = std.math.add(usize, ptr_addr, @max(nbytes, 1)) catch return Error.InvalidShape;
        const end = types.alignUpChecked(end_raw, types.APPLE_PAGE_SIZE) orelse return Error.InvalidShape;
        return .{ .base = base, .off = off, .len = end - base };
    }

    pub fn computePageBounds(ptr_addr: usize, nbytes: usize) PageBounds {
        return computePageBoundsChecked(ptr_addr, nbytes) catch .{
            .base = types.alignDown(ptr_addr, types.APPLE_PAGE_SIZE),
            .off = ptr_addr - types.alignDown(ptr_addr, types.APPLE_PAGE_SIZE),
            .len = types.APPLE_PAGE_SIZE,
        };
    }

    pub fn lookupExternal(
        self: *WrapCache,
        data_ptr: *const anyopaque,
        nbytes: usize,
    ) ?WrappedView {
        const bounds = computePageBoundsChecked(@intFromPtr(data_ptr), nbytes) catch return null;
        const key: WrapKey = .{ .page_base = bounds.base, .page_len = bounds.len };
        _ = std.c.pthread_mutex_lock(&self.mu);
        defer _ = std.c.pthread_mutex_unlock(&self.mu);
        if (self.map.get(key)) |existing| {
            return .{ .mtl_buf = existing.mtl_buf, .byte_offset = bounds.off };
        }
        return null;
    }

    pub const WrappedViewEx = struct {
        mtl_buf: *anyopaque,
        byte_offset: usize,
        was_inserted: bool,
        became_resident: bool = false,
    };

    /// Wraps a page-exclusive external mapping into `WrapCache` and optionally registers residency
    /// atomically under `self.mu` (preventing UAF or add/evict reordering against concurrent
    /// `invalidateRangeWithResidency`). Lock order is strictly `WrapCache.mu -> queue.mu` (acyclic).
    pub fn wrapExternalResident(
        self: *WrapCache,
        dev: device.Device,
        data_ptr: *const anyopaque,
        nbytes: usize,
        res_ctx: ?*anyopaque,
        add_fn: ?*const fn (?*anyopaque, *anyopaque) void,
    ) Error!WrappedViewEx {
        if (dev.vt != self.vt) return Error.UnsupportedOperation;
        const bounds = try computePageBoundsChecked(@intFromPtr(data_ptr), nbytes);
        const key: WrapKey = .{ .page_base = bounds.base, .page_len = bounds.len };

        _ = std.c.pthread_mutex_lock(&self.mu);
        defer _ = std.c.pthread_mutex_unlock(&self.mu);

        if (self.map.getPtr(key)) |existing| {
            var became_res = false;
            if (!existing.resident) {
                if (add_fn) |af| {
                    af(res_ctx, existing.mtl_buf);
                    existing.resident = true;
                    became_res = true;
                }
            }
            return .{
                .mtl_buf = existing.mtl_buf,
                .byte_offset = bounds.off,
                .was_inserted = false,
                .became_resident = became_res,
            };
        }
        const wrapped = try dev.vt.bufferWrapHostNoCopy(
            dev.raw,
            @ptrFromInt(bounds.base),
            bounds.len,
        );
        const entry: WrapEntry = .{ .mtl_buf = wrapped, .resident = false };
        self.map.put(self.allocator, key, entry) catch {
            dev.vt.bufferRelease(wrapped);
            return Error.OutOfMemory;
        };
        var became_res = false;
        if (add_fn) |af| {
            af(res_ctx, wrapped);
            if (self.map.getPtr(key)) |inserted| {
                inserted.resident = true;
            }
            became_res = true;
        }
        return .{
            .mtl_buf = wrapped,
            .byte_offset = bounds.off,
            .was_inserted = true,
            .became_resident = became_res,
        };
    }

    /// Wraps a page-exclusive external mapping into `WrapCache` (idempotent by page span).
    /// Callers MUST ensure two independently-freed allocations do not share a 16 KiB page in
    /// `WrapCache` (use `mmap`/page-aligned mappings, or one-shot `Buffer.wrapExternalNoCopy`).
    pub fn wrapExternalEx(
        self: *WrapCache,
        dev: device.Device,
        data_ptr: *const anyopaque,
        nbytes: usize,
    ) Error!WrappedViewEx {
        return self.wrapExternalResident(dev, data_ptr, nbytes, null, null);
    }

    pub fn wrapExternal(
        self: *WrapCache,
        dev: device.Device,
        data_ptr: *const anyopaque,
        nbytes: usize,
    ) Error!WrappedView {
        const res = try self.wrapExternalEx(dev, data_ptr, nbytes);
        return .{ .mtl_buf = res.mtl_buf, .byte_offset = res.byte_offset };
    }

    /// Wrap an external contiguous tensor as a real backend `MTLBuffer` (safe for both GPU reads AND GPU writes).
    /// For small CPU-immutable read-only metadata (`1..4096 B`), use `wrapReadOnlyInline` instead.
    pub fn wrapTensor(
        self: *WrapCache,
        dev: device.Device,
        data_ptr: *const anyopaque,
        dims: []const i32,
        dtype: DType,
    ) Error!Tensor {
        var t = try Tensor.initContiguous(null, 0, null, dims, dtype);
        const nb = t.nbytes();
        const view = try self.wrapExternal(dev, data_ptr, nb);
        t.mtl_buf = view.mtl_buf;
        t.byte_offset = view.byte_offset;
        t.host_ptr = @ptrCast(@constCast(data_ptr));
        return t;
    }

    /// Wrap a small CPU-immutable read-only metadata tensor (`1..4096 B`) using inline `setBytes`
    /// to avoid page-wrapping small heap allocations near guard pages; falls back to `wrapTensor` above 4096 B.
    pub fn wrapReadOnlyInline(
        self: *WrapCache,
        dev: device.Device,
        data_ptr: *const anyopaque,
        dims: []const i32,
        dtype: DType,
    ) Error!Tensor {
        var t = try Tensor.initContiguous(null, 0, null, dims, dtype);
        const nb = t.nbytes();
        if (nb > 0 and nb <= types.MAX_INLINE_BYTES) {
            t.inline_ptr = data_ptr;
            return t;
        }
        const view = try self.wrapExternal(dev, data_ptr, nb);
        t.mtl_buf = view.mtl_buf;
        t.byte_offset = view.byte_offset;
        t.host_ptr = @ptrCast(@constCast(data_ptr));
        return t;
    }

    /// Evict and release EVERY cached wrapper whose page span overlaps `[ptr, ptr + nbytes)`.
    /// Evicts resident entries under `self.mu` (serializing strictly with `wrapExternalResident`
    /// via acyclic `WrapCache.mu -> queue.mu` ordering), unlocks `self.mu`, commits residency, and
    /// releases detached `MTLBuffer`s strictly AFTER eviction (preventing residency UAF/leaks).
    pub fn invalidateRangeWithResidency(
        self: *WrapCache,
        ptr: *const anyopaque,
        nbytes: usize,
        evict_ctx: ?*anyopaque,
        evict_fn: ?*const fn (*anyopaque, *anyopaque) void,
        commit_fn: ?*const fn (*anyopaque) void,
    ) void {
        const range_start = @intFromPtr(ptr);
        const range_end = range_start +| @max(nbytes, 1);
        while (true) {
            var detached: [64]*anyopaque = undefined;
            var n_det: usize = 0;
            var any_evicted = false;
            var done = false;
            var eff_ctx: ?*anyopaque = evict_ctx;
            var eff_commit: ?*const fn (*anyopaque) void = commit_fn;
            {
                _ = std.c.pthread_mutex_lock(&self.mu);
                defer _ = std.c.pthread_mutex_unlock(&self.mu);
                const eff_evict = evict_fn orelse self.res_evict_fn;
                if (evict_fn == null) {
                    eff_ctx = self.res_evict_ctx;
                    eff_commit = commit_fn orelse self.res_commit_fn;
                } else {
                    eff_ctx = evict_ctx orelse self.res_evict_ctx;
                }
                var to_remove: [64]WrapKey = undefined;
                var n_rem: usize = 0;
                var it = self.map.iterator();
                while (it.next()) |ent| {
                    const k = ent.key_ptr.*;
                    const k_end = k.page_base +| k.page_len;
                    if (k.page_base < range_end and k_end > range_start) {
                        to_remove[n_rem] = k;
                        n_rem += 1;
                        if (n_rem == to_remove.len) break;
                    }
                }
                done = (n_rem < to_remove.len);
                for (to_remove[0..n_rem]) |k| {
                    if (self.map.fetchRemove(k)) |kv| {
                        if (kv.value.resident) {
                            if (eff_evict) |ef| {
                                if (eff_ctx) |ec| {
                                    ef(ec, kv.value.mtl_buf);
                                    any_evicted = true;
                                }
                            }
                        }
                        detached[n_det] = kv.value.mtl_buf;
                        n_det += 1;
                    }
                }
            }
            if (n_det == 0) break;
            if (any_evicted) {
                if (eff_commit) |cf| {
                    if (eff_ctx) |ec| cf(ec);
                }
            }
            for (detached[0..n_det]) |buf_raw| {
                self.vt.bufferRelease(buf_raw);
            }
            if (done) break;
        }
    }

    pub fn invalidateRangeWithCallback(
        self: *WrapCache,
        ptr: *const anyopaque,
        nbytes: usize,
        evict_ctx: ?*anyopaque,
        evict_fn: ?*const fn (*anyopaque, *anyopaque) void,
    ) void {
        self.invalidateRangeWithResidency(ptr, nbytes, evict_ctx, evict_fn, null);
    }

    pub fn invalidateRange(self: *WrapCache, ptr: *const anyopaque, nbytes: usize) void {
        self.invalidateRangeWithCallback(ptr, nbytes, null, null);
    }

    pub fn invalidatePtr(self: *WrapCache, ptr: *const anyopaque) void {
        self.invalidateRange(ptr, 1);
    }

    pub fn count(self: *WrapCache) usize {
        _ = std.c.pthread_mutex_lock(&self.mu);
        defer _ = std.c.pthread_mutex_unlock(&self.mu);
        return self.map.count();
    }
};
