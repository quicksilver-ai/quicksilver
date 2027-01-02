//! Quicksilver Backend-Agnostic GPU Buffer management + host page-aligned zero-copy WrapCache.
//!
//! Supports both:
//! - Unified memory (`.unified_shared` on Apple Silicon / Grace Hopper / AMD Strix Halo APU):
//!   `ptr` is directly host-accessible and `copyFromHost`/`copyToHost` perform direct `memcpy`.
//! - Discrete VRAM (`.device_local` on NVIDIA CUDA / AMD CDNA): `ptr` is null and explicit
//!   `copyFromHost`/`copyToHost` invoke backend DMA transfers over `Stream`.

const std = @import("std");
const builtin = @import("builtin");
const fsopen = @import("fsopen");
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
    /// Like `.round_out`, skipping duplicate headroom check when caller already holds a `Lease`.
    round_out_preleased,
    /// Like `.exact`, skipping duplicate headroom check when caller already holds a `Lease`.
    exact_preleased,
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

/// Single-owner host-range zero-copy wrapper (I-2, `#1028`, `PS-4`).
/// Rounds to the joined device's exact host page size in `.round_out*` modes, refuses unknown
/// `page_size` (in `.round_out*`) or `max_buffer_bytes` (in all modes, D5), refuses spans
/// exceeding `max_buffer_bytes`, and enforces `MemoryLedger` allocation headroom on unbacked
/// wraps (`.round_out`, `.exact`) BEFORE calling `dev.vt.bufferWrapHostNoCopy`.
pub fn wrapHostRange(
    dev: device.Device,
    data_ptr: *const anyopaque,
    nbytes: usize,
    mode: WrapMode,
) Error!WrappedView {
    const max_buf = try dev.maxBufferBytes();
    const ptr_addr = @intFromPtr(data_ptr);
    const eff_len = @max(nbytes, 1);
    const check_alloc_headroom = switch (mode) {
        .round_out, .exact => true,
        .round_out_preleased, .exact_preleased => false,
    };
    const bounds: PageBounds = switch (mode) {
        .round_out, .round_out_preleased => blk: {
            const page = try dev.pageSize();
            break :blk computePageBoundsWithPage(ptr_addr, eff_len, page) orelse return Error.InvalidShape;
        },
        .exact, .exact_preleased => .{ .base = ptr_addr, .off = 0, .len = eff_len },
    };
    if (bounds.len > max_buf) return Error.BufferWrapFailed;
    if (check_alloc_headroom) {
        if (dev.facts) |f| {
            if (f.ledger.allocHeadroom() < @as(u64, @intCast(bounds.len))) {
                return Error.OutOfMemory;
            }
        }
    }
    const wrapped = try dev.vt.bufferWrapHostNoCopy(
        dev.raw,
        @ptrFromInt(bounds.base),
        bounds.len,
    );
    return .{ .mtl_buf = wrapped, .byte_offset = bounds.off, .wrapped_len = bounds.len };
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

/// Unified refcounted owner for GPU buffer handles across the entire runtime:
/// backend-allocated `Buffer`s (`.owned`), zero-copy `WrapCache` entries (`.wrapped`), and
/// inline-embedded `.managed_payload` external arrays (`.external`, `#1121` G2/G3/P3).
/// Implements the single drop order across the runtime:
/// `evict -> commit -> (purge?) -> bufferRelease -> backing -> lease -> destroy -> hc.unref()`.
pub const GpuHold = struct {
    pub const Backing = union(enum) {
        owned,
        wrapped: ?*MappedBacking,
        vm_anon: []align(std.heap.page_size_min) u8,
        external: struct {
            payload: ?*anyopaque = null,
            dtor: ?*const fn (?*anyopaque) callconv(.c) void = null,
            /// For inline-embedded `GpuHold`s (e.g. `ArrayBox` `.managed_payload`), invoked as the
            /// final teardown step after `evict -> commit -> bufferRelease -> dtor(payload)`
            /// instead of `c_allocator.destroy(self)`.
            owner_drop: ?*const fn (?*anyopaque) void = null,
            owner_ctx: ?*anyopaque = null,
        },
    };

    hold: Hold,
    vt: *const hal.VTable,
    raw: ?*anyopaque,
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

    /// Single owner-teardown eviction + commit helper (`#1121` P3 / TD-3).
    pub fn evictAtOwnerTeardown(self: *GpuHold) void {
        self.hold.ctx.evictSlotAtOwnerTeardown(&self.residency_slot);
    }

    pub inline fn isWired(self: *const GpuHold) bool {
        return self.residency_slot.isWired();
    }

    /// True iff this hold's backing bytes are already counted in `MemoryLedger.reserved`.
    pub fn hasReservedBacking(self: *const GpuHold) bool {
        if (self.owned_lease.reserved > 0) return true;
        return switch (self.backing) {
            .owned, .external, .vm_anon => false,
            .wrapped => |mb_opt| if (mb_opt) |mb| mb.lease.reserved > 0 else false,
        };
    }

    fn wireWithDenyPolicy(self: *GpuHold, on_deny: hold_mod.WireDenyPolicy) bool {
        if (self.policy == .never) return false;
        if (self.residency_slot.isWired()) return true;
        const raw = self.raw orelse return false;
        if (self.len == 0) return false;
        return self.hold.ctx.wireSlot(&self.residency_slot, raw, self.len, .{
            .on_deny = on_deny,
            .accounting = if (self.hasReservedBacking()) .reserved_backed else .unreserved,
        });
    }

    /// Wire this hold into its owning `HoldContext` residency set (untracked on budget deny).
    pub fn wire(self: *GpuHold) bool {
        return self.wireWithDenyPolicy(.untrack);
    }

    /// Wire this hold into its owning `HoldContext` residency set, keeping the slot tracked
    /// (`.denied_tracked`) on budget deny so raising `wired_limit` auto-wires it (`.managed_payload`).
    pub fn wireTracked(self: *GpuHold) bool {
        return self.wireWithDenyPolicy(.track);
    }

    fn drop(h: *Hold) void {
        const self: *GpuHold = @fieldParentPtr("hold", h);
        if (self.hold.counted.load(.acquire)) {
            self.hold.ctx.subInflightDeadBytes(self.len);
        }
        _ = self.evictOnce();
        if (self.raw) |raw| {
            self.vt.bufferRelease(raw);
        }
        switch (self.backing) {
            .owned => {},
            .wrapped => |mb_opt| if (mb_opt) |mb| mb.release(),
            .vm_anon => |vm| fsopen.unmapAnonymous(vm),
            .external => |ext| {
                if (ext.dtor) |d| d(ext.payload);
                if (ext.owner_drop) |od| {
                    self.owned_lease.release();
                    od(ext.owner_ctx);
                    return;
                }
            },
        }
        self.owned_lease.release();
        std.heap.c_allocator.destroy(self);
    }

    /// Initialize an inline-embedded `GpuHold` backed by an external payload + destructor
    /// (zero extra heap allocations, `#1121` P3).
    pub fn initExternalInline(
        vt: *const hal.VTable,
        raw: ?*anyopaque,
        len: usize,
        hold_ctx: *HoldContext,
        policy: hold_mod.ResidencyPolicy,
        payload: ?*anyopaque,
        dtor: ?*const fn (?*anyopaque) callconv(.c) void,
        owner_drop: *const fn (?*anyopaque) void,
        owner_ctx: ?*anyopaque,
    ) GpuHold {
        return .{
            .hold = Hold.init(drop, hold_ctx),
            .vt = vt,
            .raw = raw,
            .len = len,
            .policy = policy,
            .backing = .{ .external = .{
                .payload = payload,
                .dtor = dtor,
                .owner_drop = owner_drop,
                .owner_ctx = owner_ctx,
            } },
        };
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

    /// Allocate a `Buffer` in `dev`'s default memory domain attached to `hold_ctx` so D4
    /// context-lost faults stay scoped to `hold_ctx` and recreating the `Context` recovers cleanly.
    pub fn allocWithHoldContext(dev: device.Device, length: usize, hold_ctx: *HoldContext) Error!Buffer {
        const default_domain: MemoryDomain = if (dev.info.has_unified_memory) .unified_shared else .device_local;
        return allocDomainWithHoldContext(dev, length, default_domain, hold_ctx);
    }

    threadlocal var tls_preleased_alloc: bool = false;

    /// Allocate a `Buffer` in `domain` attached to `hold_ctx`, enforcing `MemoryLedger`
    /// allocation admission (`#1028`, `PS-5`) BEFORE `dev.vt.bufferAlloc` unless the caller
    /// (`Buffer.allocWithPolicy` with a non-null `Lease`) already holds a covering lease.
    pub fn allocDomainWithHoldContext(dev: device.Device, length: usize, domain: MemoryDomain, hold_ctx: *HoldContext) Error!Buffer {
        var owned_lease: device_facts.Lease = .{};
        if (!tls_preleased_alloc and length > 0) {
            if (hold_ctx.ledger) |led| {
                const charge_usize = if (dev.pageSize()) |page|
                    types.alignUpChecked(length, page) orelse return Error.InvalidShape
                else |_|
                    length;
                owned_lease = led.lease(@intCast(charge_usize), .device) catch return Error.OutOfMemory;
            }
        }
        errdefer owned_lease.release();

        const rb = try dev.vt.bufferAlloc(dev.raw, length, domain);
        errdefer dev.vt.bufferRelease(rb.raw);
        const gh = try GpuHold.create(dev.vt, rb.raw, rb.len, hold_ctx);
        if (owned_lease.ledger != null) {
            owned_lease.reconcileActual(@intCast(rb.len));
            gh.owned_lease = owned_lease;
            owned_lease = .{};
        }
        return .{
            .vt = dev.vt,
            .raw = rb.raw,
            .ptr = rb.host_ptr,
            .len = rb.len,
            .domain = rb.domain,
            .hold = gh,
        };
    }

    /// Allocate a `Buffer` in `domain` attached to `hold_ctx` with an explicit `ResidencyPolicy`
    /// and optional admitted `Lease` (`#1121` P2). When `lease != null`, validates and draws
    /// `alignUp(length, page)` from `lease` (adding any backend length rounding above that in
    /// every build mode, P1-4 / R6, never refusing post-alloc).
    pub fn allocWithPolicy(
        dev: device.Device,
        length: usize,
        domain: MemoryDomain,
        hold_ctx: *HoldContext,
        policy: hold_mod.ResidencyPolicy,
        lease_opt: ?*device_facts.Lease,
    ) Error!Buffer {
        var covered_u64: u64 = 0;
        if (lease_opt) |lease| {
            const page = try dev.pageSize();
            const covered_usize = types.alignUpChecked(length, page) orelse return Error.InvalidShape;
            covered_u64 = @intCast(covered_usize);
            if (lease.ledger == null) return Error.NotAdmitted;
            if (covered_u64 > lease.reserved) return Error.MemoryBudgetExceeded;
        }
        const prev_preleased = tls_preleased_alloc;
        if (lease_opt != null) tls_preleased_alloc = true;
        defer tls_preleased_alloc = prev_preleased;
        var buf = try allocDomainWithHoldContext(dev, length, domain, hold_ctx);
        errdefer buf.deinit();
        const gh = buf.hold.?;
        gh.policy = policy;
        if (lease_opt) |lease| {
            gh.owned_lease = try lease.draw(covered_u64, buf.len);
        }
        return buf;
    }

    /// Allocates an exact-sized, writable Metal buffer backed by anonymous Mach VM pages wrapped
    /// with `newBufferWithBytesNoCopy` (via single owner `wrapHostRange`) for loaded model weights
    /// (`#1422`). On macOS 15+/26, `newBufferWithLength:` buffers committed to an `MTLResidencySet`
    /// keep their physical pages resident in IOGPU after eviction and dealloc; VM-backed NoCopy
    /// buffers return 100% of physical pages immediately on `GpuHold.drop` (strictly after the last
    /// in-flight `CommandBuffer` completes, `evictOnce()`, and `bufferRelease()`).
    ///
    /// - `logical_len` is preserved as `Buffer.len` (exact requested bytes, even when not a multiple
    ///   of the VM page size), while `GpuHold.len` and `pre_lease` track the page-aligned physical size.
    /// - The backing anonymous VM mapping is marked `VM_INHERIT_NONE` by `fsopen.mapAnonymous` so
    ///   a host `fork()` does not walk multi-GiB wired weight pages (a non-`exec` child must not touch it).
    /// - Caller must pre-admit `alignUp(logical_len, page)` into `pre_lease` (`MemoryLedger` admission);
    ///   ownership of `pre_lease.*` transfers into `GpuHold.owned_lease` on success.
    /// - Returns `Error.UnsupportedOperation` on non-macOS, non-Metal, mock VTables without NoCopy, or
    ///   sizes exceeding `maxBufferBytes`, leaving `pre_lease` untouched for caller fallback.
    pub fn allocVmExactWithHoldContext(
        dev: device.Device,
        logical_len: usize,
        hold_ctx: *HoldContext,
        pre_lease: *device_facts.Lease,
    ) Error!Buffer {
        if (comptime builtin.os.tag != .macos) return Error.UnsupportedOperation;
        if (dev.info.backend != .metal or logical_len == 0) return Error.UnsupportedOperation;
        const page = try dev.pageSize();
        const aligned = types.alignUpChecked(logical_len, page) orelse return Error.InvalidShape;
        const max_buf = try dev.maxBufferBytes();
        if (aligned > max_buf) return Error.UnsupportedOperation;

        const vm_slice = fsopen.mapAnonymous(aligned) catch return Error.OutOfMemory;
        errdefer fsopen.unmapAnonymous(vm_slice);

        const view = try wrapHostRange(dev, @ptrCast(vm_slice.ptr), aligned, .round_out_preleased);
        errdefer dev.vt.bufferRelease(view.mtl_buf);
        if (view.byte_offset != 0 or view.wrapped_len < aligned) return Error.BufferWrapFailed;

        const gh = std.heap.c_allocator.create(GpuHold) catch return Error.OutOfMemory;
        gh.* = .{
            .hold = Hold.init(GpuHold.drop, hold_ctx),
            .vt = dev.vt,
            .raw = view.mtl_buf,
            .len = aligned,
            .owned_lease = pre_lease.*,
            .backing = .{ .vm_anon = vm_slice },
        };
        pre_lease.* = .{};
        return .{
            .vt = dev.vt,
            .raw = view.mtl_buf,
            .ptr = vm_slice.ptr,
            .len = logical_len,
            .domain = .unified_shared,
            .hold = gh,
        };
    }

    pub fn ownerHold(self: *const Buffer) ?*Hold {
        return if (self.hold) |h| &h.hold else null;
    }

    /// Wire this buffer into its owning `HoldContext`'s residency set under the `#1056`/`#1121`
    /// single device `MemoryLedger` budget. Idempotent: returns `true` if already wired or newly
    /// wired; returns `false` if policy is `.never`, residency is unsupported (zero-charge no-op),
    /// `len == 0`, over budget, or closed.
    pub fn wire(self: *Buffer) bool {
        const gh = self.hold orelse return false;
        return gh.wire();
    }

    /// Idempotently evict this buffer from its owning `HoldContext`'s residency set (`#1121` M06).
    /// Returns both `was_wired` (whether the slot transitioned out of `.wired`) and `safe_to_purge`.
    pub fn evict(self: *Buffer) hold_mod.EvictResult {
        const gh = self.hold orelse return .{ .was_wired = false, .safe_to_purge = true };
        return gh.evictOnce();
    }

    /// Owner-teardown residency eviction + commit (`#1121` P3 / TD-3 single owner, used by
    /// `MemPool.deinit` and `ConstRingCore.deinit`).
    pub fn evictAtOwnerTeardown(self: *Buffer) void {
        if (self.hold) |gh| gh.evictAtOwnerTeardown();
    }

    pub fn isWired(self: *const Buffer) bool {
        return if (self.hold) |gh| gh.isWired() else false;
    }

    pub fn hasReservedBacking(self: *const Buffer) bool {
        return if (self.hold) |gh| gh.hasReservedBacking() else false;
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
    /// Wait for the commands that use the buffer first: only CUDA runs the copy after commands committed before it.
    pub fn copyFromHost(self: Buffer, stream: device.Stream, dst_offset: usize, src: []const u8) Error!void {
        if (stream.vt != self.vt) return Error.UnsupportedOperation;
        self.vt.copyH2D(stream.raw, self.raw, self.ptr, self.len, dst_offset, src) catch |err| return self.copyFailed(err);
    }

    /// Portable device-to-host copy (direct memcpy on unified memory; DMA copy on CUDA/HIP discrete VRAM).
    /// Wait for the commands that write the buffer first, as for `copyFromHost`.
    pub fn copyToHost(self: Buffer, stream: device.Stream, dst: []u8, src_offset: usize) Error!void {
        if (stream.vt != self.vt) return Error.UnsupportedOperation;
        self.vt.copyD2H(stream.raw, dst, self.raw, self.ptr, self.len, src_offset) catch |err| return self.copyFailed(err);
    }

    /// The copy may still run if the backend could not wait for its end, so nobody may use the buffer again (#2488).
    fn copyFailed(self: Buffer, err: Error) Error {
        if (err == Error.CommandBufferExecutionFailed) {
            if (self.ownerHold()) |h| h.abandon();
        }
        return err;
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
    wrapped_len: usize = 0,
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
/// - Partial overlaps (such as `SafetensorsFile.wire` chunk-boundary straddle tensors or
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
    hold_ctx: *HoldContext,
    mu: std.c.pthread_mutex_t = std.c.PTHREAD_MUTEX_INITIALIZER,
    map: std.AutoHashMapUnmanaged(WrapKey, *GpuHold) = .{},
    spans: std.ArrayListUnmanaged(WrapSpan) = .empty,
    /// Strictly-enclosed superseded entries retained for lifetime safety until `invalidateRange`/`deinit`.
    retired: std.ArrayListUnmanaged(WrapSpan) = .empty,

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
            return .{ .mtl_buf = span.entry.raw.?, .byte_offset = ptr_addr - span.page_base, .wrapped_len = span.entry.len, .owner = &span.entry.hold };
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
                    if (mb.lease.reserved > 0) {
                        entry.owned_lease.release();
                    }
                }
            },
            .owned, .external, .vm_anon => {},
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
        var enclosed_lease_bytes: u64 = 0;
        for (self.spans.items) |sp| {
            if (sp.page_base >= bounds.base and sp.page_end <= req_end) {
                n_enclosed += 1;
                enclosed_lease_bytes +|= sp.entry.owned_lease.reserved;
            }
        }

        // Unbacked wraps (not covered by a `MappedBacking.lease`) must admit against `MemoryLedger`
        // BEFORE calling `bufferWrapHostNoCopy` (`#1028`). When retiring strictly-enclosed sub-spans,
        // lease only the net delta above their existing leases and keep each retired sub-span's own
        // lease attached to its live `GpuHold` so partial `invalidateRange` never drops a live wrap's
        // accounting to 0 and enclosing spans never double-count near the ceiling.
        var wrap_lease: device_facts.Lease = .{};
        if (backing == null) {
            if (self.hold_ctx.ledger) |led| {
                const need_delta = @as(u64, @intCast(bounds.len)) -| enclosed_lease_bytes;
                if (need_delta > 0) {
                    wrap_lease = led.lease(need_delta, .device) catch return Error.OutOfMemory;
                }
            }
        }
        errdefer wrap_lease.release();

        const wrapped_view = try wrapHostRange(dev, @ptrFromInt(bounds.base), bounds.len, .exact_preleased);
        const wrapped = wrapped_view.mtl_buf;
        errdefer dev.vt.bufferRelease(wrapped);
        const ent = try GpuHold.createWrapped(dev.vt, wrapped, bounds.len, self.hold_ctx, backing);
        errdefer {
            switch (ent.backing) {
                .wrapped => |mb_opt| if (mb_opt) |mb| mb.release(),
                .owned, .external, .vm_anon => {},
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

        // Atomically retire strictly-enclosed sub-spans (never releasing their MTLBuffers or leases
        // here; both stay alive in `self.retired` until `invalidateRange` or `deinit`).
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

        // Transfer lease ownership only past the final fallible host allocation so `errdefer
        // wrap_lease.release()` always reclaims it on host-allocator failure.
        ent.owned_lease = wrap_lease;
        wrap_lease = .{};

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
        return .{ .mtl_buf = res.entry.raw.?, .byte_offset = res.byte_offset, .wrapped_len = res.entry.len, .owner = &res.entry.hold };
    }

    pub const WrappedResidentView = struct {
        view: WrappedView,
        wired: bool,
    };

    /// Wraps `[data_ptr, data_ptr + nbytes)` with an optional retained `MappedBacking` and
    /// optionally attempts residency wiring through `self.hold_ctx` (`#1121` G2 / M33).
    /// When `wire == true`, reserved backing status is derived structurally from `entry.hasReservedBacking()`
    /// while `self.mu` is held (zero caller-supplied bool drift, zero TSan race).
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
        const wired = if (wire) self.hold_ctx.wireSlot(
            &res.entry.residency_slot,
            res.entry.raw.?,
            res.entry.len,
            .{
                .on_deny = .untrack,
                .accounting = if (res.has_reserved_backing) .reserved_backed else .unreserved,
            },
        ) else false;
        return .{
            .view = .{ .mtl_buf = res.entry.raw.?, .byte_offset = res.byte_offset, .wrapped_len = res.entry.len, .owner = &res.entry.hold },
            .wired = wired,
        };
    }

    /// Canonical wrap + wire helper (`#1121` P2): wraps `[data_ptr, data_ptr + nbytes)` with an
    /// optional retained `MappedBacking` and attempts budgeted residency wiring through `self.hold_ctx`.
    /// Reserved backing status is derived structurally from the entry's `MappedBacking.lease`.
    /// Caller commits residency once via `hold_ctx.commitResident()`.
    pub fn wrapAndWire(
        self: *WrapCache,
        dev: device.Device,
        data_ptr: *const anyopaque,
        nbytes: usize,
        backing: ?*MappedBacking,
    ) Error!WrappedResidentView {
        return self.wrapWithBacking(dev, data_ptr, nbytes, backing, true);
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
        const t = try Tensor.initContiguous(null, 0, null, dims, dtype);
        const nb = t.nbytes();
        const view = try self.wrapExternal(dev, data_ptr, nb);
        const page_base: [*]u8 = @ptrFromInt(@intFromPtr(data_ptr) - view.byte_offset);
        return t.rebindBuffer(view.mtl_buf, page_base, view.byte_offset, view.owner);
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
        const t = try Tensor.initContiguous(null, 0, null, dims, dtype);
        const nb = t.nbytes();
        if (nb > 0 and nb <= types.MAX_INLINE_BYTES) {
            const p: [*]const u8 = @ptrCast(data_ptr);
            return t.withInline(p[0..nb]);
        }
        const view = try self.wrapExternal(dev, data_ptr, nb);
        const page_base: [*]u8 = @ptrFromInt(@intFromPtr(data_ptr) - view.byte_offset);
        return t.rebindBuffer(view.mtl_buf, page_base, view.byte_offset, view.owner);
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
