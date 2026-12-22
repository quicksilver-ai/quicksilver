//! Quicksilver Backend-Agnostic GPU Buffer management + host page-aligned zero-copy WrapCache.
//!
//! Supports both:
//! - Unified memory (`.unified_shared` on Apple Silicon / Grace Hopper / AMD Strix Halo APU):
//!   `ptr` is directly host-accessible and `copyFromHost`/`copyToHost` perform direct `memcpy`.
//! - Discrete VRAM (`.device_local` on NVIDIA CUDA / AMD CDNA): `ptr` is null and explicit
//!   `copyFromHost`/`copyToHost` invoke backend DMA transfers over `Stream`.

const std = @import("std");
const types = @import("types.zig");
const device = @import("device.zig");
const device_facts = @import("device_facts.zig");
const hal = @import("backend/backend.zig");
const hold_mod = @import("lifecycle/hold.zig");
const Error = types.Error;
const Tensor = types.Tensor;
const DType = types.DType;
const MemoryDomain = hal.MemoryDomain;
const Hold = hold_mod.Hold;
const HoldContext = hold_mod.HoldContext;

pub const WrapMode = enum {
    round_out,
    exact,
};

pub const PageBounds = struct {
    base: usize,
    off: usize,
    len: usize,
};

pub fn computePageBoundsWithPage(
    ptr_addr: usize,
    nbytes: usize,
    page: usize,
) ?PageBounds {
    if (page == 0 or !std.math.isPowerOfTwo(page)) return null;
    const base = types.alignDown(ptr_addr, page);
    const off = ptr_addr - base;
    const eff_end = std.math.add(usize, ptr_addr, @max(nbytes, 1)) catch return null;
    const end = types.alignUpChecked(eff_end, page) orelse return null;
    return .{ .base = base, .off = off, .len = end - base };
}

/// Single-owner host-range zero-copy wrapper (I-2).
/// Rounds to the joined device's exact host page size in `.round_out` mode, refuses unknown
/// `page_size` (in `.round_out`) or `max_buffer_bytes` (in both modes, D5), and refuses spans
/// exceeding `max_buffer_bytes` before calling `dev.vt.bufferWrapHostNoCopy`.
pub fn wrapHostRange(
    dev: device.Device,
    data_ptr: *const anyopaque,
    nbytes: usize,
    mode: WrapMode,
) Error!WrappedView {
    const max_buf = try dev.maxBufferBytes();
    const ptr_addr = @intFromPtr(data_ptr);
    const eff_len = @max(nbytes, 1);
    const bounds: PageBounds = switch (mode) {
        .round_out => blk: {
            const page = try dev.pageSize();
            break :blk computePageBoundsWithPage(ptr_addr, eff_len, page) orelse return Error.InvalidShape;
        },
        .exact => .{ .base = ptr_addr, .off = 0, .len = eff_len },
    };
    if (bounds.len > max_buf) return Error.BufferWrapFailed;
    const wrapped = try dev.vt.bufferWrapHostNoCopy(
        dev.raw,
        @ptrFromInt(bounds.base),
        bounds.len,
    );
    return .{ .mtl_buf = wrapped, .byte_offset = bounds.off };
}

/// Heap-allocated (`std.heap.c_allocator`, including `slices`), atomically refcounted owner
/// of `mmap` shard slices and their cumulative `Lease` (`#1121` G2 / M33).
/// Created once by `SafetensorsFile.open` or `ShardedSafetensors.openDir` (`refs = 1`),
/// retained by every wrapped window `GpuHold(.wrapped)`, and freed on `refs: 1 -> 0`
/// (which `munmap`s all slices and releases `lease` — synchronously during `deinit()` when idle,
/// or deferred onto the CB completion thread if closed while a GPU CB is still reading a window).
pub const MappedBacking = struct {
    refs: std.atomic.Value(u32) = .init(1),
    slices: [][]align(std.heap.page_size_min) const u8,
    is_mmap: bool,
    lease: device_facts.Lease,

    pub fn createSingle(
        slice: []align(std.heap.page_size_min) const u8,
        is_mmap: bool,
        lease: device_facts.Lease,
    ) Error!*MappedBacking {
        const arr = [_][]align(std.heap.page_size_min) const u8{slice};
        return createMulti(&arr, is_mmap, lease);
    }

    pub fn createMulti(
        slices_in: []const []align(std.heap.page_size_min) const u8,
        is_mmap: bool,
        lease: device_facts.Lease,
    ) Error!*MappedBacking {
        const owned_slices = std.heap.c_allocator.dupe(
            []align(std.heap.page_size_min) const u8,
            slices_in,
        ) catch return Error.OutOfMemory;
        errdefer std.heap.c_allocator.free(owned_slices);
        const mb = std.heap.c_allocator.create(MappedBacking) catch return Error.OutOfMemory;
        mb.* = .{
            .refs = .init(1),
            .slices = owned_slices,
            .is_mmap = is_mmap,
            .lease = lease,
        };
        return mb;
    }

    pub fn retain(self: *MappedBacking) void {
        const prev = self.refs.fetchAdd(1, .monotonic);
        std.debug.assert(prev > 0);
    }

    pub fn release(self: *MappedBacking) void {
        const prev = self.refs.fetchSub(1, .acq_rel);
        std.debug.assert(prev > 0);
        if (prev != 1) return;
        if (self.is_mmap) {
            for (self.slices) |s| {
                if (s.len > 0) std.posix.munmap(s);
            }
        }
        self.lease.release();
        std.heap.c_allocator.free(self.slices);
        std.heap.c_allocator.destroy(self);
    }
};

/// Unified heap-allocated refcounted owner for GPU buffer handles (both backend-allocated
/// `Buffer`s and zero-copy `WrapCache` entries, `#1121` G2/G3).
/// Implements the single drop order across the runtime:
/// `evict -> commit -> (purge?) -> bufferRelease -> backing -> lease -> destroy -> hc.unref()`.
pub const GpuHold = struct {
    pub const Backing = union(enum) {
        owned,
        wrapped: ?*MappedBacking,
    };

    hold: Hold,
    vt: *const hal.VTable,
    raw: *anyopaque,
    len: usize = 0,
    policy: hold_mod.ResidencyPolicy = .allow,
    residency_slot: hold_mod.ResidencySlot = .{},
    owned_lease: device_facts.Lease = .{},
    backing: Backing = .owned,

    /// Single owner of late buffer residency eviction (routed through `HoldContext.evictSlotDetailed`
    /// inside `withOwner`). Idempotent: untracks and clears state so a buffer is evicted at most
    /// once and removed from `residency_slots` strictly before `bufferRelease`/`destroy`.
    pub fn evictOnce(self: *GpuHold) hold_mod.EvictResult {
        return self.hold.ctx.evictSlotDetailed(&self.residency_slot);
    }

    /// Owner-teardown residency eviction (`remove` + `commit`) strictly after `closeOwner()` and
    /// `waitForInflightHandlers()` and strictly before `bufferRelease` (`#1121` G3 / M18).
    pub fn evictAtOwnerTeardown(self: *GpuHold) void {
        self.hold.ctx.evictSlotAtOwnerTeardown(&self.residency_slot);
    }

    /// True iff this hold's backing bytes are already counted in `MemoryLedger.reserved`.
    pub fn hasReservedBacking(self: *const GpuHold) bool {
        if (self.owned_lease.reserved > 0) return true;
        return switch (self.backing) {
            .owned => false,
            .wrapped => |mb_opt| if (mb_opt) |mb| mb.lease.reserved > 0 else false,
        };
    }

    fn drop(h: *Hold) void {
        const self: *GpuHold = @fieldParentPtr("hold", h);
        if (self.hold.counted.load(.acquire)) {
            self.hold.ctx.subInflightDeadBytes(self.len);
        }
        _ = self.evictOnce();
        self.vt.bufferRelease(self.raw);
        switch (self.backing) {
            .owned => {},
            .wrapped => |mb_opt| if (mb_opt) |mb| mb.release(),
        }
        self.owned_lease.release();
        std.heap.c_allocator.destroy(self);
    }

    pub fn create(vt: *const hal.VTable, raw: *anyopaque, len: usize, hold_ctx: *HoldContext) Error!*GpuHold {
        const gh = std.heap.c_allocator.create(GpuHold) catch return Error.OutOfMemory;
        gh.* = .{
            .hold = Hold.init(drop, hold_ctx),
            .vt = vt,
            .raw = raw,
            .len = len,
            .backing = .owned,
        };
        return gh;
    }

    pub fn createWrapped(
        vt: *const hal.VTable,
        raw: *anyopaque,
        len: usize,
        hold_ctx: *HoldContext,
        backing: ?*MappedBacking,
    ) Error!*GpuHold {
        const gh = std.heap.c_allocator.create(GpuHold) catch return Error.OutOfMemory;
        if (backing) |mb| mb.retain();
        gh.* = .{
            .hold = Hold.init(drop, hold_ctx),
            .vt = vt,
            .raw = raw,
            .len = len,
            .backing = .{ .wrapped = backing },
        };
        return gh;
    }
};

pub const Buffer = struct {
    vt: *const hal.VTable,
    raw: *anyopaque,
    ptr: ?[*]u8,
    len: usize,
    domain: MemoryDomain,
    hold: ?*GpuHold = null,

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
        const gh = try GpuHold.create(dev.vt, rb.raw, rb.len, hold_ctx);
        return .{
            .vt = dev.vt,
            .raw = rb.raw,
            .ptr = rb.host_ptr,
            .len = rb.len,
            .domain = rb.domain,
            .hold = gh,
        };
    }

    /// Allocate a `Buffer` covered by an admitted `Lease` (`KvPool.init`, Appendix D, `#1121` P1).
    /// Marks `ResidencyPolicy.never` (preventing double-charging between `reserved` and `wired`
    /// by construction) and draws `alignUp(length, page)` from `lease`; any backend length rounding
    /// above that is charged to the ledger in every build mode (P1-4, R6) and never refused post-alloc.
    pub fn allocCovered(
        dev: device.Device,
        length: usize,
        lease: *device_facts.Lease,
    ) Error!Buffer {
        const page = try dev.pageSize();
        const covered_usize = types.alignUpChecked(length, page) orelse return Error.InvalidShape;
        const covered_u64: u64 = @intCast(covered_usize);
        if (lease.ledger == null) return Error.NotAdmitted;
        if (covered_u64 > lease.reserved) return Error.MemoryBudgetExceeded;

        const default_domain: MemoryDomain = if (dev.info.has_unified_memory) .unified_shared else .device_local;
        const rb = try dev.vt.bufferAlloc(dev.raw, length, default_domain);
        errdefer dev.vt.bufferRelease(rb.raw);
        const gh = try GpuHold.create(dev.vt, rb.raw, rb.len, hold_mod.fallbackContext());
        errdefer {
            gh.hold.ctx.unref();
            std.heap.c_allocator.destroy(gh);
        }
        gh.policy = .never;
        gh.owned_lease = try lease.draw(covered_u64, rb.len);
        return .{
            .vt = dev.vt,
            .raw = rb.raw,
            .ptr = rb.host_ptr,
            .len = rb.len,
            .domain = rb.domain,
            .hold = gh,
        };
    }

    pub fn ownerHold(self: *const Buffer) ?*Hold {
        return if (self.hold) |h| &h.hold else null;
    }

    /// Register this buffer in its owning `HoldContext`'s residency set under the `#1056` single
    /// device `MemoryLedger` budget. Idempotent: returns `true` if already resident or newly
    /// admitted; returns `false` if policy is `.never`, residency is unsupported, `len == 0`,
    /// over budget, or closed.
    pub fn tryMakeResident(self: *Buffer) bool {
        const gh = self.hold orelse return false;
        if (gh.policy == .never) return false;
        if (gh.residency_slot.isWired()) return true;
        if (gh.len == 0) return false;
        return gh.hold.ctx.admitSlot(&gh.residency_slot, gh.raw, gh.len, false, false);
    }

    /// Idempotently evict this buffer from its owning `HoldContext`'s residency set (`#1121` M06).
    /// Returns both `was_wired` (whether the slot transitioned out of `.wired`) and `safe_to_purge`.
    pub fn evict(self: *Buffer) hold_mod.EvictResult {
        const gh = self.hold orelse return .{ .was_wired = false, .safe_to_purge = true };
        return gh.evictOnce();
    }

    /// Compatibility wrapper returning `self.evict().safe_to_purge` (`#1121` P1–P2).
    pub fn evictResidency(self: *Buffer) bool {
        return self.evict().safe_to_purge;
    }

    /// Clear and untrack the residency slot after owner-teardown eviction (used by
    /// `SlabPool.closeAndRelease` and `ConstRingCore.closeAndRelease` after `closeOwner()`).
    pub fn clearResident(self: *Buffer) void {
        if (self.hold) |gh| {
            gh.hold.ctx.clearSlotAfterOwnerTeardown(&gh.residency_slot);
        }
    }

    pub fn isResident(self: *const Buffer) bool {
        return if (self.hold) |gh| gh.residency_slot.isWired() else false;
    }

    pub fn deinit(self: *Buffer) void {
        if (self.hold) |gh| {
            self.hold = null;
            gh.hold.release();
        } else {
            self.vt.bufferRelease(self.raw);
        }
        self.len = 0;
        self.ptr = null;
    }

    /// Synchronously evict residency (via the single `GpuHold.evictOnce` owner),
    /// purge backing pages if supported (strictly after residency commit; skipped if `evictResident`
    /// was refused by a closed owner gate so a buffer still in a live residency set is never purged),
    /// and drop the sole ref.
    /// Caller MUST have verified sole-idle ownership (`refCount() == 1 and isIdle()`).
    pub fn deinitSoleIdlePurge(self: *Buffer) void {
        var can_purge = true;
        if (self.hold) |gh| {
            std.debug.assert(gh.hold.refCount() == 1 and gh.hold.isIdle());
            can_purge = gh.evictOnce().safe_to_purge;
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

    /// Create a one-shot (non-cached) host-page-aligned zero-copy wrapper over an external host pointer.
    /// Routes through `wrapHostRange(..., .round_out)` using the joined device's exact page size
    /// and `max_buffer_bytes` ceiling.
    /// Lifetime contract: both `view.mtl_buf` (released via `Buffer.releaseRaw(dev.vt, view.mtl_buf)`)
    /// AND the underlying host pages `data_ptr[0..nbytes]` MUST remain alive until GPU completion
    /// (`cb.wait()` / `cb.commitAndWait()`).
    pub fn wrapExternalNoCopy(
        dev: device.Device,
        data_ptr: *const anyopaque,
        nbytes: usize,
    ) Error!WrappedView {
        return wrapHostRange(dev, data_ptr, nbytes, .round_out);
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

/// Thread-safe zero-copy cache wrapping external unified-memory allocations (e.g., MLX weight tensors,
/// KV pools, mmap safetensors tables) into page-aligned backend buffers (`GpuHold(.wrapped)`).
///
/// Single owner of the "one host range = one Metal buffer" invariant (`#1022`):
/// On Apple Silicon Metal GPUs, each `newBufferWithBytesNoCopy` call creates a distinct GPU virtual
/// address (`gpuAddress`). Empirical 9-probe testing (probes A-I: concurrent/serial encoders with
/// `MTLBarrierScopeBuffers`, 2 separate compute encoders in one CB, 2 async CBs, reverse slice->whole,
/// and `page_allocator` mmap pages) proved that Apple Silicon's GPU L2 cache does NOT snoop aliased
/// GPU VAs across two distinct `MTLBuffer` handles (0/4096 floats coherent; only 1 shared `MTLBuffer`
/// with `byte_offset` [probe D] or a full CPU `commitAndWait()` between CBs [probe G] is coherent).
///
/// Therefore `WrapCache` maintains active page spans (`spans`, sorted by `(page_base ASC,
/// page_end DESC)` with monotonic `prefix_max_end`) alongside the exact-key map (`map`) and a
/// lifetime-retaining `retired` list:
/// - `lookupExternal` and `wrapExternal` reuse any cached enclosing span
///   (`span.page_base <= req_base && span.page_end >= req_end`) and return `byte_offset = ptr - span.page_base`.
/// - When `wrapExternal` wraps a larger span that strictly encloses existing cached sub-spans
///   (`sp.page_base >= req_base && sp.page_end <= req_end`), those superseded sub-spans are moved
///   out of `map`/`spans` into `retired` so future lookups/wraps converge onto the enclosing
///   `MTLBuffer` — while keeping every handed-out `GpuHold` alive (never releasing during
///   `wrapExternal`) until `invalidateRange` or `deinit`.
/// - Partial overlaps (such as `SafetensorsFile.makeResident` chunk-boundary straddle tensors or
///   distinct allocations sharing a 16 KiB page) are neither retired nor released; both spans stay
///   live and directly searchable in `map` and `spans`.
pub const WrapCache = struct {
    const WrapSpan = struct {
        page_base: usize,
        page_end: usize,
        prefix_max_end: usize,
        entry: *GpuHold,
    };

    allocator: std.mem.Allocator,
    vt: *const hal.VTable,
    hold_ctx: *HoldContext = hold_mod.fallbackContext(),
    mu: std.c.pthread_mutex_t = std.c.PTHREAD_MUTEX_INITIALIZER,
    map: std.AutoHashMapUnmanaged(WrapKey, *GpuHold) = .{},
    spans: std.ArrayListUnmanaged(WrapSpan) = .empty,
    /// Strictly-enclosed superseded entries retained for lifetime safety until `invalidateRange`/`deinit`.
    retired: std.ArrayListUnmanaged(WrapSpan) = .empty,

    /// Context-free convenience constructor binding the process-wide fallback `HoldContext`
    /// (recovery after `CMD_STATUS_NOT_TERMINAL` requires a process restart). Prefer `Context.wraps`
    /// or `initWithVTableAndHoldContext` whenever a `Context` is in scope.
    pub fn init(allocator: std.mem.Allocator) Error!WrapCache {
        return initWithVTable(allocator, try hal.defaultVTableChecked());
    }

    /// Context-free convenience constructor binding the process-wide fallback `HoldContext`.
    /// See `init` for D4 recovery semantics; prefer `initWithVTableAndHoldContext` for per-`Context` recovery.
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

    fn drainBatchLocked(self: *WrapCache, out: *[64]*GpuHold) usize {
        var n: usize = 0;
        while (n < out.len and self.spans.items.len > 0) {
            const sp = self.spans.items[self.spans.items.len - 1];
            self.spans.items.len -= 1;
            _ = self.map.remove(.{ .page_base = sp.page_base, .page_len = sp.page_end - sp.page_base });
            out[n] = sp.entry;
            n += 1;
        }
        while (n < out.len and self.retired.items.len > 0) {
            const sp = self.retired.items[self.retired.items.len - 1];
            self.retired.items.len -= 1;
            out[n] = sp.entry;
            n += 1;
        }
        return n;
    }

    /// Drains all cached wraps in batches under `self.mu` and drops every `GpuHold` strictly
    /// OUTSIDE `self.mu` (`#1121` M08).
    pub fn deinit(self: *WrapCache) void {
        while (true) {
            var batch: [64]*GpuHold = undefined;
            const n = blk: {
                _ = std.c.pthread_mutex_lock(&self.mu);
                defer _ = std.c.pthread_mutex_unlock(&self.mu);
                break :blk self.drainBatchLocked(&batch);
            };
            if (n == 0) break;
            for (batch[0..n]) |ent| {
                ent.hold.release();
            }
        }
        _ = std.c.pthread_mutex_lock(&self.mu);
        self.map.deinit(self.allocator);
        self.spans.deinit(self.allocator);
        self.retired.deinit(self.allocator);
        _ = std.c.pthread_mutex_unlock(&self.mu);
        _ = std.c.pthread_mutex_destroy(&self.mu);
    }

    /// Owner-teardown variant called by `Context.deinit()` strictly AFTER `hc.closeOwner()` and
    /// `hc.waitForInflightHandlers()` and strictly BEFORE `queue.deinit()` (`#1121` M18).
    /// Evicts and commits every cached resident `GpuHold` directly on the idle owner queue
    /// strictly before dropping any hold (zero `bufferRelease` while resident, zero lock held
    /// during eviction/release).
    pub fn deinitAtOwnerTeardown(self: *WrapCache) void {
        while (true) {
            var batch: [64]*GpuHold = undefined;
            const n = blk: {
                _ = std.c.pthread_mutex_lock(&self.mu);
                defer _ = std.c.pthread_mutex_unlock(&self.mu);
                break :blk self.drainBatchLocked(&batch);
            };
            if (n == 0) break;
            var need_commit = false;
            for (batch[0..n]) |ent| {
                std.debug.assert(ent.hold.ctx == self.hold_ctx);
                if (self.hold_ctx.evictSlotAtOwnerTeardownNoCommit(&ent.residency_slot)) {
                    need_commit = true;
                }
            }
            if (need_commit) {
                self.hold_ctx.commitResidencyAtOwnerTeardown();
            }
            for (batch[0..n]) |ent| {
                ent.hold.release();
            }
        }
        _ = std.c.pthread_mutex_lock(&self.mu);
        self.map.deinit(self.allocator);
        self.spans.deinit(self.allocator);
        self.retired.deinit(self.allocator);
        _ = std.c.pthread_mutex_unlock(&self.mu);
        _ = std.c.pthread_mutex_destroy(&self.mu);
    }

    fn rebuildPrefixMaxLocked(self: *WrapCache, from: usize) void {
        const items = self.spans.items;
        if (from >= items.len) return;
        var cur_max: usize = if (from > 0) items[from - 1].prefix_max_end else 0;
        for (items[from..]) |*sp| {
            if (sp.page_end > cur_max) cur_max = sp.page_end;
            sp.prefix_max_end = cur_max;
        }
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
        var idx = lo;
        while (idx > 0) {
            idx -= 1;
            const sp = items[idx];
            if (sp.prefix_max_end < req_end) return null;
            if (sp.page_end >= req_end) return sp;
        }
        return null;
    }

    pub fn lookupExternal(
        self: *WrapCache,
        data_ptr: *const anyopaque,
        nbytes: usize,
    ) ?WrappedView {
        const ptr_addr = @intFromPtr(data_ptr);
        const req_end = std.math.add(usize, ptr_addr, @max(nbytes, 1)) catch return null;
        _ = std.c.pthread_mutex_lock(&self.mu);
        defer _ = std.c.pthread_mutex_unlock(&self.mu);
        if (self.findEnclosingLocked(ptr_addr, req_end)) |span| {
            return .{ .mtl_buf = span.entry.raw, .byte_offset = ptr_addr - span.page_base, .owner = &span.entry.hold };
        }
        return null;
    }

    const WrapEntryResult = struct {
        entry: *GpuHold,
        byte_offset: usize,
        has_reserved_backing: bool,
    };

    fn attachBackingIfMissingLocked(entry: *GpuHold, backing: ?*MappedBacking) void {
        const mb = backing orelse return;
        switch (entry.backing) {
            .wrapped => |cur| {
                if (cur == null) {
                    mb.retain();
                    entry.backing = .{ .wrapped = mb };
                }
            },
            .owned => {},
        }
    }

    /// Finds or creates the cached `GpuHold(.wrapped)` covering `[data_ptr, data_ptr + nbytes)` and
    /// retains a temporary hold on `entry` when `retain_ref == true` so callers can safely
    /// wire `entry.residency_slot` outside `self.mu`. When `backing` is non-null, attaches a
    /// retained reference on `backing` to the cached entry (including hits whose existing entry
    /// had `backing == null`) so the underlying mapping and `Lease` stay alive until the last
    /// in-flight GPU hold drops (`#1121` M33).
    fn wrapExternalEntry(
        self: *WrapCache,
        dev: device.Device,
        data_ptr: *const anyopaque,
        nbytes: usize,
        backing: ?*MappedBacking,
        retain_ref: bool,
    ) Error!WrapEntryResult {
        if (dev.vt != self.vt) return Error.UnsupportedOperation;
        const page = try dev.pageSize();
        const max_buf = try dev.maxBufferBytes();
        const ptr_addr = @intFromPtr(data_ptr);
        const bounds = computePageBoundsWithPage(ptr_addr, nbytes, page) orelse return Error.InvalidShape;
        if (bounds.len > max_buf) return Error.BufferWrapFailed;
        const req_end = bounds.base +| bounds.len;
        const key: WrapKey = .{ .page_base = bounds.base, .page_len = bounds.len };

        _ = std.c.pthread_mutex_lock(&self.mu);
        defer _ = std.c.pthread_mutex_unlock(&self.mu);

        if (self.map.get(key)) |existing| {
            attachBackingIfMissingLocked(existing, backing);
            const has_res = existing.hasReservedBacking();
            if (retain_ref) existing.hold.retain();
            return .{ .entry = existing, .byte_offset = bounds.off, .has_reserved_backing = has_res };
        }
        if (self.findEnclosingLocked(bounds.base, req_end)) |span| {
            attachBackingIfMissingLocked(span.entry, backing);
            const has_res = span.entry.hasReservedBacking();
            if (retain_ref) span.entry.hold.retain();
            return .{ .entry = span.entry, .byte_offset = ptr_addr - span.page_base, .has_reserved_backing = has_res };
        }

        // Count strictly-enclosed active sub-spans to retire (partial overlaps stay active and untouched).
        var n_enclosed: usize = 0;
        for (self.spans.items) |sp| {
            if (sp.page_base >= bounds.base and sp.page_end <= req_end) {
                n_enclosed += 1;
            }
        }

        const wrapped_view = try wrapHostRange(dev, @ptrFromInt(bounds.base), bounds.len, .exact);
        const wrapped = wrapped_view.mtl_buf;
        errdefer dev.vt.bufferRelease(wrapped);
        const ent = try GpuHold.createWrapped(dev.vt, wrapped, bounds.len, self.hold_ctx, backing);
        errdefer {
            switch (ent.backing) {
                .wrapped => |mb_opt| if (mb_opt) |mb| mb.release(),
                .owned => {},
            }
            ent.hold.ctx.unref();
            std.heap.c_allocator.destroy(ent);
        }

        self.map.ensureUnusedCapacity(self.allocator, 1) catch return Error.OutOfMemory;
        if (n_enclosed == 0) {
            self.spans.ensureUnusedCapacity(self.allocator, 1) catch return Error.OutOfMemory;
        }
        if (n_enclosed > 0) {
            self.retired.ensureUnusedCapacity(self.allocator, n_enclosed) catch return Error.OutOfMemory;
        }

        // Atomically retire strictly-enclosed sub-spans (never releasing them here; they stay alive
        // in `self.retired` until `invalidateRange` or `deinit`), then insert the enclosing span.
        var rebuild_from: usize = self.spans.items.len;
        if (n_enclosed > 0) {
            var write_idx: usize = 0;
            for (self.spans.items, 0..) |sp, read_idx| {
                if (sp.page_base >= bounds.base and sp.page_end <= req_end) {
                    if (read_idx < rebuild_from) rebuild_from = read_idx;
                    _ = self.map.remove(.{ .page_base = sp.page_base, .page_len = sp.page_end - sp.page_base });
                    self.retired.appendAssumeCapacity(sp);
                } else {
                    self.spans.items[write_idx] = sp;
                    write_idx += 1;
                }
            }
            self.spans.items.len = write_idx;
        }

        // Insert into `self.spans` ordered by `(page_base ASC, page_end DESC)`.
        var ins_idx: usize = 0;
        while (ins_idx < self.spans.items.len) : (ins_idx += 1) {
            const sp = self.spans.items[ins_idx];
            if (sp.page_base > bounds.base) break;
            if (sp.page_base == bounds.base and sp.page_end < req_end) break;
        }
        const old_len = self.spans.items.len;
        self.spans.items.len = old_len + 1;
        if (ins_idx < old_len) {
            std.mem.copyBackwards(WrapSpan, self.spans.items[ins_idx + 1 .. old_len + 1], self.spans.items[ins_idx..old_len]);
        }
        self.spans.items[ins_idx] = .{
            .page_base = bounds.base,
            .page_end = req_end,
            .prefix_max_end = req_end,
            .entry = ent,
        };
        self.rebuildPrefixMaxLocked(@min(rebuild_from, ins_idx));
        self.map.putAssumeCapacity(key, ent);
        const has_res = ent.hasReservedBacking();
        if (retain_ref) ent.hold.retain();
        return .{ .entry = ent, .byte_offset = bounds.off, .has_reserved_backing = has_res };
    }

    pub fn wrapExternal(
        self: *WrapCache,
        dev: device.Device,
        data_ptr: *const anyopaque,
        nbytes: usize,
    ) Error!WrappedView {
        const res = try self.wrapExternalEntry(dev, data_ptr, nbytes, null, false);
        return .{ .mtl_buf = res.entry.raw, .byte_offset = res.byte_offset, .owner = &res.entry.hold };
    }

    pub const WrappedResidentView = struct {
        view: WrappedView,
        wired: bool,
    };

    /// Wraps `[data_ptr, data_ptr + nbytes)` with an optional retained `MappedBacking` and
    /// optionally attempts residency wiring through `self.hold_ctx` (`#1121` G2 / M33).
    /// When `wire == true`, reserved backing status is derived structurally from `entry.hasReservedBacking()`
    /// while `self.mu` is held (zero caller-supplied `charged` drift, zero TSan race).
    /// Caller commits residency once via `hold_ctx.commitResident()`.
    pub fn wrapWithBacking(
        self: *WrapCache,
        dev: device.Device,
        data_ptr: *const anyopaque,
        nbytes: usize,
        backing: ?*MappedBacking,
        wire: bool,
    ) Error!WrappedResidentView {
        const res = try self.wrapExternalEntry(dev, data_ptr, nbytes, backing, wire);
        defer if (wire) res.entry.hold.release();
        const wired = if (wire) self.hold_ctx.admitSlot(
            &res.entry.residency_slot,
            res.entry.raw,
            res.entry.len,
            false,
            res.has_reserved_backing,
        ) else false;
        return .{
            .view = .{ .mtl_buf = res.entry.raw, .byte_offset = res.byte_offset, .owner = &res.entry.hold },
            .wired = wired,
        };
    }

    /// Wraps `[data_ptr, data_ptr + nbytes)` and attempts to wire the underlying `GpuHold` into
    /// `self.hold_ctx`'s residency set under `DeviceFacts.ledger` (`#1056` N1).
    /// Caller commits residency once via `hold_ctx.commitResident()`.
    pub fn wrapExternalResident(
        self: *WrapCache,
        dev: device.Device,
        data_ptr: *const anyopaque,
        nbytes: usize,
        charged: bool,
    ) Error!WrappedResidentView {
        const res = try self.wrapExternalEntry(dev, data_ptr, nbytes, null, true);
        defer res.entry.hold.release();
        const wired = self.hold_ctx.admitSlot(
            &res.entry.residency_slot,
            res.entry.raw,
            res.entry.len,
            false,
            charged or res.has_reserved_backing,
        );
        return .{
            .view = .{ .mtl_buf = res.entry.raw, .byte_offset = res.byte_offset, .owner = &res.entry.hold },
            .wired = wired,
        };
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

    /// Evict and release EVERY cached wrapper (active or retired) whose page span overlaps
    /// `[ptr, ptr + nbytes)`. Drains completely (no 64-entry cap) so multi-page dynamic KV pools
    /// never leave stale wrappers. Entries still held by in-flight GPU CBs stay alive until the
    /// completed handler drops the last ref; `GpuHold.drop` unconditionally evicts any wired
    /// `ResidencySlot` via `self.hold_ctx.evictSlotDetailed`.
    pub fn invalidateRange(
        self: *WrapCache,
        ptr: *const anyopaque,
        nbytes: usize,
    ) void {
        const range_start = @intFromPtr(ptr);
        const range_end = range_start +| @max(nbytes, 1);
        while (true) {
            var removed: [64]*GpuHold = undefined;
            var n_rem: usize = 0;
            {
                _ = std.c.pthread_mutex_lock(&self.mu);
                defer _ = std.c.pthread_mutex_unlock(&self.mu);

                // Drain overlapping active spans (keeping `self.map` and `self.spans` in sync).
                var write_idx: usize = 0;
                var first_removed: usize = self.spans.items.len;
                for (self.spans.items, 0..) |sp, read_idx| {
                    if (n_rem < removed.len and sp.page_base < range_end and sp.page_end > range_start) {
                        if (read_idx < first_removed) first_removed = read_idx;
                        _ = self.map.remove(.{ .page_base = sp.page_base, .page_len = sp.page_end - sp.page_base });
                        removed[n_rem] = sp.entry;
                        n_rem += 1;
                    } else {
                        self.spans.items[write_idx] = sp;
                        write_idx += 1;
                    }
                }
                if (write_idx != self.spans.items.len) {
                    self.spans.items.len = write_idx;
                    self.rebuildPrefixMaxLocked(first_removed);
                }

                // Drain overlapping retired spans too.
                if (n_rem < removed.len and self.retired.items.len > 0) {
                    var r_write: usize = 0;
                    for (self.retired.items) |sp| {
                        if (n_rem < removed.len and sp.page_base < range_end and sp.page_end > range_start) {
                            removed[n_rem] = sp.entry;
                            n_rem += 1;
                        } else {
                            self.retired.items[r_write] = sp;
                            r_write += 1;
                        }
                    }
                    self.retired.items.len = r_write;
                }
            }
            if (n_rem == 0) break;
            for (removed[0..n_rem]) |ent| {
                ent.hold.release();
            }
        }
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
