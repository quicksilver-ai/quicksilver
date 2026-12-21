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
const hold_mod = @import("lifecycle/hold.zig");
const Error = types.Error;
const Tensor = types.Tensor;
const DType = types.DType;
const MemoryDomain = hal.MemoryDomain;
const Hold = hold_mod.Hold;
const HoldContext = hold_mod.HoldContext;

/// Heap-allocated refcounted owner for a `Buffer`'s backend handle so GPU completed handlers
/// can retain the buffer past `Buffer.deinit()` and defer residency eviction + buffer release
/// to the last hold drop (gated by `HoldContext.evictResident` / `withOwner`, never holding `hc.mu`).
pub const BufferHold = struct {
    hold: Hold,
    vt: *const hal.VTable,
    raw: *anyopaque,
    len: usize = 0,
    resident: bool = false,

    /// Single owner of late buffer residency eviction (routed through `HoldContext.evictResident`
    /// inside `withOwner`). Idempotent: clears `resident` so a buffer is evicted at most once.
    /// Returns `true` iff no eviction was needed or eviction ran while the owner gate was open.
    fn evictResidencyOnce(self: *BufferHold) bool {
        if (self.resident) {
            self.resident = false;
            return self.hold.ctx.evictResident(self.raw);
        }
        return true;
    }

    fn drop(h: *Hold) void {
        const self: *BufferHold = @fieldParentPtr("hold", h);
        if (self.hold.counted.load(.acquire)) {
            self.hold.ctx.subInflightDeadBytes(self.len);
        }
        _ = self.evictResidencyOnce();
        self.vt.bufferRelease(self.raw);
        std.heap.c_allocator.destroy(self);
    }

    pub fn create(vt: *const hal.VTable, raw: *anyopaque, len: usize, hold_ctx: *HoldContext) Error!*BufferHold {
        const bh = std.heap.c_allocator.create(BufferHold) catch return Error.OutOfMemory;
        bh.* = .{
            .hold = Hold.init(drop, hold_ctx),
            .vt = vt,
            .raw = raw,
            .len = len,
        };
        return bh;
    }
};

pub const Buffer = struct {
    vt: *const hal.VTable,
    raw: *anyopaque,
    ptr: ?[*]u8,
    len: usize,
    domain: MemoryDomain,
    hold: ?*BufferHold = null,

    /// Allocate a standalone `Buffer` attached to the process-wide fallback `HoldContext`.
    /// Because a bare `Buffer.alloc` has no owning `Context`, a `CMD_STATUS_NOT_TERMINAL`
    /// completion on a command buffer binding it faults the process-wide fallback context,
    /// which only a process restart recovers. Prefer `Context.allocBuffer` (or
    /// `allocWithHoldContext`) so D4 recovery works by destroying and recreating the `Context`.
    pub fn alloc(dev: device.Device, length: usize) Error!Buffer {
        return allocWithHoldContext(dev, length, hold_mod.fallbackContext());
    }

    /// Allocate a `Buffer` in `dev`'s default memory domain attached to `hold_ctx` so D4
    /// context-lost faults stay scoped to `hold_ctx` and recreating the `Context` recovers cleanly.
    pub fn allocWithHoldContext(dev: device.Device, length: usize, hold_ctx: *HoldContext) Error!Buffer {
        const default_domain: MemoryDomain = if (dev.info.has_unified_memory) .unified_shared else .device_local;
        return allocDomainWithHoldContext(dev, length, default_domain, hold_ctx);
    }

    /// Allocate a standalone `Buffer` in `domain` attached to the process-wide fallback `HoldContext`.
    /// See `alloc` for D4 recovery semantics; prefer `allocDomainWithHoldContext` for per-`Context` recovery.
    pub fn allocDomain(dev: device.Device, length: usize, domain: MemoryDomain) Error!Buffer {
        return allocDomainWithHoldContext(dev, length, domain, hold_mod.fallbackContext());
    }

    /// Allocate a `Buffer` in `domain` attached to `hold_ctx`.
    pub fn allocDomainWithHoldContext(dev: device.Device, length: usize, domain: MemoryDomain, hold_ctx: *HoldContext) Error!Buffer {
        const rb = try dev.vt.bufferAlloc(dev.raw, length, domain);
        errdefer dev.vt.bufferRelease(rb.raw);
        const bh = try BufferHold.create(dev.vt, rb.raw, rb.len, hold_ctx);
        return .{
            .vt = dev.vt,
            .raw = rb.raw,
            .ptr = rb.host_ptr,
            .len = rb.len,
            .domain = rb.domain,
            .hold = bh,
        };
    }

    pub fn ownerHold(self: *const Buffer) ?*Hold {
        return if (self.hold) |h| &h.hold else null;
    }

    /// Mark this buffer as registered in its owning `HoldContext`'s residency set so late drop
    /// or sole-idle free evicts it through `HoldContext.evictResident`.
    pub fn markResident(self: *Buffer) void {
        if (self.hold) |bh| {
            bh.resident = true;
        }
    }

    /// Clear the resident flag after owner-teardown eviction (used by `SlabPool.closeAndRelease`
    /// after `closeOwner()` when evicting directly through its own queue).
    pub fn clearResident(self: *Buffer) void {
        if (self.hold) |bh| {
            bh.resident = false;
        }
    }

    pub fn isResident(self: *const Buffer) bool {
        return if (self.hold) |bh| bh.resident else false;
    }

    pub fn deinit(self: *Buffer) void {
        if (self.hold) |bh| {
            self.hold = null;
            bh.hold.release();
        } else {
            self.vt.bufferRelease(self.raw);
        }
        self.len = 0;
        self.ptr = null;
    }

    /// Synchronously evict residency (via the single `BufferHold.evictResidencyOnce` owner),
    /// purge backing pages if supported (strictly after residency commit; skipped if `evictResident`
    /// was refused by a closed owner gate so a buffer still in a live residency set is never purged),
    /// and drop the sole ref.
    /// Caller MUST have verified sole-idle ownership (`refCount() == 1 and isIdle()`).
    pub fn deinitSoleIdlePurge(self: *Buffer) void {
        var can_purge = true;
        if (self.hold) |bh| {
            std.debug.assert(bh.hold.refCount() == 1 and bh.hold.isIdle());
            can_purge = bh.evictResidencyOnce();
        }
        if (can_purge) {
            if (self.vt.bufferPurge) |purge| {
                purge(self.raw);
            }
        }
        self.deinit();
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
        return self.vt.copyH2D(stream.raw, self.raw, self.ptr, self.len, dst_offset, src);
    }

    /// Portable device-to-host copy (direct memcpy on unified memory; DMA copy on CUDA/HIP discrete VRAM).
    pub fn copyToHost(self: Buffer, stream: device.Stream, dst: []u8, src_offset: usize) Error!void {
        if (stream.vt != self.vt) return Error.UnsupportedOperation;
        return self.vt.copyD2H(stream.raw, dst, self.raw, self.ptr, self.len, src_offset);
    }

    pub fn asTensor(self: Buffer, dims: []const i32, dtype: DType) Error!Tensor {
        var t = try Tensor.initContiguous(self.raw, 0, self.ptr, dims, dtype);
        if (t.nbytes() > self.len) return Error.InvalidShape;
        t.owner = if (self.hold) |bh| &bh.hold else null;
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
        const bounds = WrapCache.computePageBounds(@intFromPtr(data_ptr), nbytes);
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
    owner: ?*Hold = null,
};

/// Refcounted entry in `WrapCache` so invalidation/teardown drops only the cache's CPU ref
/// while in-flight GPU command buffers retain the wrapped `MTLBuffer` until completion.
pub const WrapEntry = struct {
    hold: Hold,
    vt: *const hal.VTable,
    raw: *anyopaque,
    resident: bool = false,

    fn drop(h: *Hold) void {
        const self: *WrapEntry = @fieldParentPtr("hold", h);
        if (self.resident) {
            _ = self.hold.ctx.evictResident(self.raw);
        }
        self.vt.bufferRelease(self.raw);
        std.heap.c_allocator.destroy(self);
    }
};

/// Thread-safe zero-copy cache wrapping external unified-memory allocations (e.g., MLX weight tensors,
/// KV pools, mmap safetensors tables) into 16 KB page-aligned backend buffers.
///
/// Single owner of the "one host range = one Metal buffer" invariant (`#1022`):
/// On Apple Silicon Metal GPUs, each `newBufferWithBytesNoCopy` call creates a distinct GPU virtual
/// address (`gpuAddress`). Empirical 9-probe testing (probes A-I: concurrent/serial encoders with
/// `MTLBarrierScopeBuffers`, 2 separate compute encoders in one CB, 2 async CBs, reverse slice->whole,
/// and `page_allocator` mmap pages) proved that Apple Silicon's GPU L2 cache does NOT snoop aliased
/// GPU VAs across two distinct `MTLBuffer` handles (0/4096 floats coherent; only 1 shared `MTLBuffer`
/// with `byte_offset` [probe D] or a full CPU `commitAndWait()` between CBs [probe G] is coherent).
///
/// Therefore `WrapCache` maintains pairwise-disjoint sorted page spans (`spans`):
/// - `lookupExternal` and `wrapExternal` reuse any cached enclosing span
///   (`span.page_base <= req_base && span.page_end >= req_end`) and return `byte_offset = ptr - span.page_base`.
/// - When `wrapExternal` wraps a larger or overlapping span, all superseded entries are evicted from
///   the cache map and released outside `mu` while their `Hold` refs keep them alive for in-flight CBs,
///   so subsequent wraps/lookups converge onto a single canonical `MTLBuffer`.
pub const WrapCache = struct {
    const WrapSpan = struct {
        page_base: usize,
        page_end: usize,
        entry: *WrapEntry,
    };

    allocator: std.mem.Allocator,
    vt: *const hal.VTable,
    hold_ctx: *HoldContext = hold_mod.fallbackContext(),
    mu: std.c.pthread_mutex_t = std.c.PTHREAD_MUTEX_INITIALIZER,
    map: std.AutoHashMapUnmanaged(WrapKey, *WrapEntry) = .{},
    spans: std.ArrayListUnmanaged(WrapSpan) = .empty,

    pub fn init(allocator: std.mem.Allocator) Error!WrapCache {
        return initWithVTable(allocator, try hal.defaultVTableChecked());
    }

    pub fn initWithVTable(allocator: std.mem.Allocator, vt: *const hal.VTable) WrapCache {
        return initWithVTableAndHoldContext(allocator, vt, hold_mod.fallbackContext());
    }

    pub fn initWithVTableAndHoldContext(
        allocator: std.mem.Allocator,
        vt: *const hal.VTable,
        hold_ctx: *HoldContext,
    ) WrapCache {
        return .{ .allocator = allocator, .vt = vt, .hold_ctx = hold_ctx };
    }

    pub fn deinit(self: *WrapCache) void {
        _ = std.c.pthread_mutex_lock(&self.mu);
        var it = self.map.valueIterator();
        while (it.next()) |ent_ptr| {
            ent_ptr.*.hold.release();
        }
        self.map.deinit(self.allocator);
        self.spans.deinit(self.allocator);
        _ = std.c.pthread_mutex_unlock(&self.mu);
        _ = std.c.pthread_mutex_destroy(&self.mu);
    }

    pub fn computePageBounds(ptr_addr: usize, nbytes: usize) struct { base: usize, off: usize, len: usize } {
        const base = types.alignDown(ptr_addr, types.APPLE_PAGE_SIZE);
        const off = ptr_addr - base;
        const end = types.alignUp(ptr_addr + @max(nbytes, 1), types.APPLE_PAGE_SIZE);
        return .{ .base = base, .off = off, .len = end - base };
    }

    fn findEnclosingLocked(self: *const WrapCache, req_base: usize, req_end: usize) ?WrapSpan {
        const items = self.spans.items;
        if (items.len == 0) return null;
        var lo: usize = 0;
        var hi: usize = items.len;
        while (lo < hi) {
            const mid = lo + (hi - lo) / 2;
            if (items[mid].page_base <= req_base) {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        if (lo == 0) return null;
        const cand = items[lo - 1];
        if (cand.page_end >= req_end) return cand;
        return null;
    }

    fn findOverlapRangeLocked(self: *const WrapCache, req_base: usize, req_end: usize) struct { lo: usize, hi: usize } {
        const items = self.spans.items;
        var lo: usize = 0;
        var hi: usize = items.len;
        while (lo < hi) {
            const mid = lo + (hi - lo) / 2;
            if (items[mid].page_end <= req_base) {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        const ov_lo = lo;
        var ov_hi = ov_lo;
        while (ov_hi < items.len and items[ov_hi].page_base < req_end) : (ov_hi += 1) {}
        return .{ .lo = ov_lo, .hi = ov_hi };
    }

    pub fn lookupExternal(
        self: *WrapCache,
        data_ptr: *const anyopaque,
        nbytes: usize,
    ) ?WrappedView {
        const ptr_addr = @intFromPtr(data_ptr);
        const bounds = computePageBounds(ptr_addr, nbytes);
        const req_end = bounds.base +| bounds.len;
        const key: WrapKey = .{ .page_base = bounds.base, .page_len = bounds.len };
        _ = std.c.pthread_mutex_lock(&self.mu);
        defer _ = std.c.pthread_mutex_unlock(&self.mu);
        if (self.map.get(key)) |existing| {
            return .{ .mtl_buf = existing.raw, .byte_offset = bounds.off, .owner = &existing.hold };
        }
        if (self.findEnclosingLocked(bounds.base, req_end)) |span| {
            return .{ .mtl_buf = span.entry.raw, .byte_offset = ptr_addr - span.page_base, .owner = &span.entry.hold };
        }
        return null;
    }

    pub fn wrapExternal(
        self: *WrapCache,
        dev: device.Device,
        data_ptr: *const anyopaque,
        nbytes: usize,
    ) Error!WrappedView {
        if (dev.vt != self.vt) return Error.UnsupportedOperation;
        const ptr_addr = @intFromPtr(data_ptr);
        const bounds = computePageBounds(ptr_addr, nbytes);
        const req_end = bounds.base +| bounds.len;
        const key: WrapKey = .{ .page_base = bounds.base, .page_len = bounds.len };

        var evicted_stack: [64]*WrapEntry = undefined;
        var evicted_heap: ?[]*WrapEntry = null;
        defer if (evicted_heap) |h| self.allocator.free(h);
        var evicted_len: usize = 0;

        var result: WrappedView = undefined;
        {
            _ = std.c.pthread_mutex_lock(&self.mu);
            defer _ = std.c.pthread_mutex_unlock(&self.mu);

            if (self.map.get(key)) |existing| {
                return .{ .mtl_buf = existing.raw, .byte_offset = bounds.off, .owner = &existing.hold };
            }
            if (self.findEnclosingLocked(bounds.base, req_end)) |span| {
                return .{ .mtl_buf = span.entry.raw, .byte_offset = ptr_addr - span.page_base, .owner = &span.entry.hold };
            }

            const ov = self.findOverlapRangeLocked(bounds.base, req_end);
            const n_ov = ov.hi - ov.lo;
            if (n_ov > evicted_stack.len) {
                evicted_heap = self.allocator.alloc(*WrapEntry, n_ov) catch return Error.OutOfMemory;
            }

            const wrapped = try dev.vt.bufferWrapHostNoCopy(
                dev.raw,
                @ptrFromInt(bounds.base),
                bounds.len,
            );
            errdefer dev.vt.bufferRelease(wrapped);
            const ent = std.heap.c_allocator.create(WrapEntry) catch return Error.OutOfMemory;
            ent.* = .{
                .hold = Hold.init(WrapEntry.drop, self.hold_ctx),
                .vt = dev.vt,
                .raw = wrapped,
            };
            errdefer {
                ent.hold.ctx.unref();
                std.heap.c_allocator.destroy(ent);
            }

            self.map.ensureUnusedCapacity(self.allocator, 1) catch return Error.OutOfMemory;
            if (n_ov == 0) {
                self.spans.ensureUnusedCapacity(self.allocator, 1) catch return Error.OutOfMemory;
            }

            // Atomically evict any superseded overlapping spans and insert the new canonical span.
            const ev_buf: []*WrapEntry = if (evicted_heap) |h| h else evicted_stack[0..];
            for (self.spans.items[ov.lo..ov.hi], 0..) |sp, i| {
                _ = self.map.remove(.{ .page_base = sp.page_base, .page_len = sp.page_end - sp.page_base });
                sp.entry.resident = true;
                ev_buf[i] = sp.entry;
            }
            evicted_len = n_ov;

            const new_span: WrapSpan = .{ .page_base = bounds.base, .page_end = req_end, .entry = ent };
            if (n_ov == 0) {
                const old_len = self.spans.items.len;
                self.spans.items.len = old_len + 1;
                if (ov.lo < old_len) {
                    std.mem.copyBackwards(WrapSpan, self.spans.items[ov.lo + 1 .. old_len + 1], self.spans.items[ov.lo..old_len]);
                }
                self.spans.items[ov.lo] = new_span;
            } else {
                self.spans.items[ov.lo] = new_span;
                if (n_ov > 1) {
                    const tail = self.spans.items[ov.hi..];
                    std.mem.copyForwards(WrapSpan, self.spans.items[ov.lo + 1 .. ov.lo + 1 + tail.len], tail);
                    self.spans.items.len -= (n_ov - 1);
                }
            }
            self.map.putAssumeCapacity(key, ent);
            result = .{ .mtl_buf = ent.raw, .byte_offset = bounds.off, .owner = &ent.hold };
        }

        // Release evicted cache refs outside `self.mu` so `WrapEntry.drop` -> `evictResident`
        // never nests under `WrapCache.mu`; in-flight CBs keep old buffers alive via their GPU holds.
        if (evicted_len > 0) {
            const ev_buf: []*WrapEntry = if (evicted_heap) |h| h else evicted_stack[0..];
            for (ev_buf[0..evicted_len]) |old_ent| {
                old_ent.hold.release();
            }
        }
        return result;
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
        t.owner = view.owner;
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
        t.owner = view.owner;
        return t;
    }

    /// Evict and release EVERY cached wrapper whose page span overlaps `[ptr, ptr + nbytes)`.
    /// Drains completely (no 64-entry cap) so multi-page dynamic KV pools never leave stale wrappers.
    /// Entries still held by in-flight GPU CBs stay alive until the completed handler drops the last ref;
    /// when `evict` is true, `WrapEntry.drop` evicts and commits through `self.hold_ctx.evictResident`.
    pub fn invalidateRange(
        self: *WrapCache,
        ptr: *const anyopaque,
        nbytes: usize,
        evict: bool,
    ) void {
        const range_start = @intFromPtr(ptr);
        const range_end = range_start +| @max(nbytes, 1);
        while (true) {
            var removed: [64]*WrapEntry = undefined;
            var n_rem: usize = 0;
            {
                _ = std.c.pthread_mutex_lock(&self.mu);
                defer _ = std.c.pthread_mutex_unlock(&self.mu);
                const ov = self.findOverlapRangeLocked(range_start, range_end);
                const take = @min(ov.hi - ov.lo, removed.len);
                if (take > 0) {
                    for (self.spans.items[ov.lo .. ov.lo + take]) |sp| {
                        _ = self.map.remove(.{ .page_base = sp.page_base, .page_len = sp.page_end - sp.page_base });
                        sp.entry.resident = evict;
                        removed[n_rem] = sp.entry;
                        n_rem += 1;
                    }
                    const tail = self.spans.items[ov.lo + take ..];
                    std.mem.copyForwards(WrapSpan, self.spans.items[ov.lo .. ov.lo + tail.len], tail);
                    self.spans.items.len -= take;
                }
            }
            if (n_rem == 0) break;
            for (removed[0..n_rem]) |ent| {
                ent.hold.release();
            }
        }
    }

    pub fn invalidatePtr(self: *WrapCache, ptr: *const anyopaque) void {
        self.invalidateRange(ptr, 1, false);
    }

    pub fn count(self: *WrapCache) usize {
        _ = std.c.pthread_mutex_lock(&self.mu);
        defer _ = std.c.pthread_mutex_unlock(&self.mu);
        return self.map.count();
    }
};
