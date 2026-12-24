//! Hold-Gated Size-Class `MTLBuffer` Memory Pool (`SlabPool` / MemPool, Residency rev 3.0).
//!
//! Thread-safe GPU buffer pool backed directly by Quicksilver `Buffer` (each owning a `BufferHold`).
//!
//! - Size classes: power-of-2 + half-step (`1.0x`, `1.5x`) from 4 KiB up to 1 GiB (37 classes).
//! - Buffers `> 1 GiB` bypass pooling and defer release to their `BufferHold`.
//! - Memory lifetime is owned by each slab's `BufferHold`. Reuse is owned by `SlabPool.acquire*`
//!   through a single predicate (`isSlabReusable(buf, mode, is_faulted)`):
//!   - `.timeline`: queue-order FIFO reuse for timeline GPU ops encoding into `ActiveStream`'s
//!     open CB in the same call, allowed iff `foreign_holds == 0` and context is not faulted.
//!   - `.idle`: every other acquirer (CPU host writes, `mlx_empty`, sessions, `NativeGraph.replay`,
//!     `llm.Step`, scheduler, or faulted context), requiring `open_holds == 0 and gpu_holds == 0`.
//! - Every eviction, trim, `clearCache`, `deinit`, OOM, and `> 1 GiB` unpooled release
//!   drops MemPool's reference without purging busy slabs; `GpuHold.drop` frees the backend
//!   buffer and evicts residency through `HoldContext.evictResident` (owner-gated via `withOwner`)
//!   on the final hold drop.
//! - The heap MemPool core (`createForContext`) is reference-counted by `checked_out` under
//!   `pool.mu` (zero new atomics): after `deinit()`, late `release()` calls free their
//!   slabs immediately without re-pooling, and the last release destroys the core (Teardown Clause 2).
//! - Newly allocated positive-size Metal buffers are registered with the queue's `MTLResidencySet`
//!   under `HoldContext`'s single-owner residency budget (`#554`) and evicted prior to release
//!   (via `GpuHold.drop`) so zero-overhead residency tracking never
//!   leaks allocations or exceeds `wired_limit` / `recommended_working_set_bytes`.
//! - Timeline GPU acquires (`acquireForGpuTimeline`) use open-hold-aware FIFO selection (preferring
//!   slabs with `open_holds == 0` so reuse avoids unnecessary barriers on the open concurrent
//!   encoder). Without one, small classes (`TIMELINE_FRESH_MAX_BYTES`) allocate, larger ones reuse the oldest FIFO slab and
//!   `WaveEngine` inserts exact barriers.

const std = @import("std");
const builtin = @import("builtin");
const types = @import("types.zig");
const device = @import("device.zig");
const buffer = @import("buffer.zig");
const hold = @import("lifecycle/hold.zig");
const root = @import("root.zig");

pub const MIN_CLASS_SHIFT: u6 = 12; // 4 KiB
pub const MAX_CLASS_SHIFT: u6 = 30; // 1 GiB (covers S=18K..1M QSA/prefill slabs; >1 GiB exact unpooled)
pub const MIN_CLASS_BYTES: usize = @as(usize, 1) << MIN_CLASS_SHIFT;
pub const MAX_POOLED_BYTES: usize = @as(usize, 1) << MAX_CLASS_SHIFT;
pub const DEFAULT_MAX_POOL_BYTES: usize = 16 * 1024 * 1024 * 1024; // 16 GiB (preserves 512K/1M prefill/decode slab reuse; evicted slabs purge immediately)
pub const UNPOOLED_TRIM_FLOOR_BYTES: usize = 4 * 1024 * 1024 * 1024; // 4 GiB hot transient floor preserved when trimming for >1 GiB allocs
pub const BACKPRESSURE_MIN_ALLOC_BYTES: usize = 16 * 1024 * 1024; // Only apply GPU backpressure on >=16 MiB misses
pub const MAX_BACKPRESSURE_WAITS: usize = 8; // Upper bound on backpressure waits per miss
pub const WARM_PAGE_STRIDE: usize = 16 * 1024; // 16 KiB Apple Silicon VM page stride
pub const UNPOOLED_CLASS: u8 = 0xFF;

pub const BackpressureFlushFn = *const fn (ctx: *anyopaque) void;

const WarmSpecImpl = struct {
    bytes: usize,
    count: usize,
};
pub const WarmSpec = WarmSpecImpl;

/// Balanced default warmbuffer ladder covering 64 KiB .. 64 MiB (strictly ascending).
/// Achieves >98% utilization at 16 MiB (15.75 MiB), 64 MiB (63.75 MiB), 128 MiB (127.75 MiB),
/// and 256 MiB (255.75 MiB) budgets.
const DEFAULT_WARM_SPECS = [_]WarmSpecImpl{
    .{ .bytes = 64 * 1024, .count = 4 },
    .{ .bytes = 128 * 1024, .count = 4 },
    .{ .bytes = 256 * 1024, .count = 4 },
    .{ .bytes = 512 * 1024, .count = 4 },
    .{ .bytes = 1 * 1024 * 1024, .count = 4 },
    .{ .bytes = 2 * 1024 * 1024, .count = 2 },
    .{ .bytes = 4 * 1024 * 1024, .count = 2 },
    .{ .bytes = 8 * 1024 * 1024, .count = 2 },
    .{ .bytes = 12 * 1024 * 1024, .count = 1 },
    .{ .bytes = 16 * 1024 * 1024, .count = 1 },
    .{ .bytes = 32 * 1024 * 1024, .count = 2 },
    .{ .bytes = 64 * 1024 * 1024, .count = 2 },
};
/// Smallest slab class in `DEFAULT_WARM_SPECS` (64 KiB); single owner for warm-pool minimum budget checks.
pub const MIN_DEFAULT_WARM_BYTES: usize = DEFAULT_WARM_SPECS[0].bytes;
pub const MAX_STREAMS: usize = 1;
comptime {
    // Residency rev 3.0 Rule 9 (V12 / T12): same-stream FIFO reuse relies on a single GPU stream.
    // If multi-stream support returns, cross-stream acquires must use `.idle` or an event wait on
    // a committed producer (never an open one).
    std.debug.assert(MAX_STREAMS == 1);
}
pub const EpochVec = [MAX_STREAMS]u64;
pub const ZERO_EPOCHS: EpochVec = @splat(0);

/// Single acquire-side reuse classifier (Residency rev 3.0 §3):
/// - `.timeline`: caller encodes the returned box into `ActiveStream`'s open CB in the same call
///   (enforced by zigcheck row `MP-1`); allows FIFO reuse iff `foreign_holds == 0` and healthy.
/// - `.idle`: every other acquirer (CPU writes, `mlx_empty`, sessions, `NativeGraph.replay`,
///   `llm.Step`, scheduler, or faulted context); requires `open_holds == 0 and gpu_holds == 0`.
pub const AcquireMode = enum {
    timeline,
    idle,
};

/// 19 powers of two (4 KiB .. 1 GiB) + 18 half-steps (6 KiB .. 768 MiB) = 37 classes.
/// Low-fragmentation half-step ladder maximizes FIFO GPU-timeline reuse across async prefill chunks.
pub const NUM_CLASSES: usize = (@as(usize, MAX_CLASS_SHIFT - MIN_CLASS_SHIFT) * 2) + 1;

/// Largest class for which a timeline acquire takes a new slab instead of one the open command buffer already uses. Gemma 3
/// decode: 9% of all barriers came only from that reuse.
pub const TIMELINE_FRESH_MAX_BYTES: usize = 64 * 1024;

pub const CLASS_SIZES: [NUM_CLASSES]usize = blk: {
    var table: [NUM_CLASSES]usize = undefined;
    var idx: usize = 0;
    var shift: u6 = MIN_CLASS_SHIFT;
    while (shift < MAX_CLASS_SHIFT) : (shift += 1) {
        const base: usize = @as(usize, 1) << shift;
        table[idx] = base;
        idx += 1;
        table[idx] = base + (base >> 1);
        idx += 1;
    }
    table[idx] = @as(usize, 1) << MAX_CLASS_SHIFT;
    break :blk table;
};

/// Map a requested byte count to its smallest fitting slab class index (`0..NUM_CLASSES-1`),
/// or `null` if `min_bytes > MAX_POOLED_BYTES` (bypasses pooling with exact allocation).
pub fn sizeClassFor(min_bytes: usize) ?u8 {
    if (min_bytes > MAX_POOLED_BYTES) return null;
    if (min_bytes <= MIN_CLASS_BYTES) return 0;
    const n = min_bytes - 1;
    const msb: usize = (@bitSizeOf(usize) - 1) - @as(usize, @clz(n));
    const base: usize = @as(usize, 1) << @intCast(msb);
    const half: usize = base + (base >> 1);
    const even_idx: usize = (msb - @as(usize, MIN_CLASS_SHIFT)) * 2;
    if (min_bytes <= half) {
        return @intCast(even_idx + 1);
    }
    return @intCast(even_idx + 2);
}

/// Return the byte capacity of a slab size class, or `null` if out of range.
pub fn classSize(class_idx: u8) ?usize {
    if (class_idx >= NUM_CLASSES) return null;
    return CLASS_SIZES[class_idx];
}

pub const PooledBuf = struct {
    buf: buffer.Buffer,
    class_idx: u8,
    capacity: usize,
    from_pool: bool,
    /// Non-zero when acquired from the dedicated wide-buffer reserve (`wideReserveSet`).
    wide_gen: u64 = 0,
    /// True iff acquired via `acquireExact` (page-exact long-lived path, #1514).
    /// Distinguishes exact KV/explicit allocations from weights (`acquireExactIdle`) and >1 GiB slabs.
    exact: bool = false,
    /// Bytes requested by the caller (when tracked); `capacity -| requested` measures class padding waste.
    requested: usize = 0,

    /// Buffers watched by `KvUsage` for large-class padding diagnostics: pooled slabs >= `KV_WATCH_BYTES`.
    fn isLargeClass(self: PooledBuf) bool {
        return !self.exact and self.wide_gen == 0 and self.class_idx != UNPOOLED_CLASS and self.requested != 0 and self.capacity >= KV_WATCH_BYTES;
    }
};

pub const KV_WATCH_BYTES: usize = 1024 * 1024;

/// Live buffer accounting for the `#1514` page-exact KV path and large pooled classes.
pub const KvUsage = struct {
    kv_bytes: std.atomic.Value(usize) = .init(0),
    kv_buffers: std.atomic.Value(usize) = .init(0),
    /// Non-exact pooled slabs >= `KV_WATCH_BYTES`, and their class-rounding overhead (`capacity -| requested`).
    large_bytes: std.atomic.Value(usize) = .init(0),
    large_waste: std.atomic.Value(usize) = .init(0),

    fn add(self: *KvUsage, pb: PooledBuf) void {
        if (pb.exact) {
            _ = self.kv_bytes.fetchAdd(pb.capacity, .monotonic);
            _ = self.kv_buffers.fetchAdd(1, .monotonic);
        } else if (pb.isLargeClass()) {
            _ = self.large_bytes.fetchAdd(pb.capacity, .monotonic);
            _ = self.large_waste.fetchAdd(pb.capacity -| pb.requested, .monotonic);
        }
    }

    fn sub(self: *KvUsage, pb: PooledBuf) void {
        if (pb.exact) {
            _ = self.kv_bytes.fetchSub(pb.capacity, .monotonic);
            _ = self.kv_buffers.fetchSub(1, .monotonic);
        } else if (pb.isLargeClass()) {
            _ = self.large_bytes.fetchSub(pb.capacity, .monotonic);
            _ = self.large_waste.fetchSub(pb.capacity -| pb.requested, .monotonic);
        }
    }
};

pub const WideReserveStats = struct {
    floor: usize = 0,
    buffers: usize = 0,
    bytes: usize = 0,
    idle: usize = 0,
    hits: usize = 0,
    misses: usize = 0,
    missed_bytes: usize = 0,
};

pub const WideReserveArmResult = struct {
    rc: c_int = 0,
    freed_bytes: usize = 0,
    armed_bytes: usize = 0,
};

const BucketEntry = struct {
    buf: buffer.Buffer,
    capacity: usize,
    lru_seq: u64,
};

const ExactBucketEntry = struct {
    buf: buffer.Buffer,
    capacity: usize,
    lru_seq: u64,
    /// `SlabPool.exact_seq` when this buffer was parked in `exact_idle`.
    parked_seq: u64,
};

const EXACT_HISTORY_SLOTS: usize = 32;

const ExactSizeTrack = struct {
    size: usize = 0,
    last_free_seq: u64 = 0,
    last_alloc_seq: u64 = 0,
    has_free: bool = false,
    reused: bool = false,
};

/// Fault every host VM page of a host-visible unified-memory buffer so request #1 hits zero
/// OS zero-fill page faults.
fn touchBufferPages(buf: buffer.Buffer, page_size: usize) void {
    const ptr = buf.ptr orelse return;
    if (buf.len == 0) return;
    const stride = if (page_size > 0) page_size else WARM_PAGE_STRIDE;
    var off: usize = 0;
    while (off < buf.len) : (off += stride) {
        const vp: *volatile u8 = @ptrCast(ptr + off);
        vp.* = 0;
    }
    const last: *volatile u8 = @ptrCast(ptr + (buf.len - 1));
    last.* = 0;
}

pub const SlabPool = struct {
    pub const WarmSpec = WarmSpecImpl;

    allocator: std.mem.Allocator,
    dev: device.Device,
    queue: device.Stream,
    /// Owning `HoldContext` for all slabs allocated by this MemPool (Rule 6 / Clause 1a: bound
    /// at init to the same `Context` as `dev` and `queue`, never defaulted to the static fallback).
    alloc_hold_ctx: *hold.HoldContext,
    backpressure_enabled: bool = false,
    active_bytes_ptr: ?*const std.atomic.Value(usize) = null,
    memory_limit_ptr: ?*const std.atomic.Value(usize) = null,
    flush_ctx: ?*anyopaque = null,
    flush_fn: ?BackpressureFlushFn = null,
    mu: std.c.pthread_mutex_t = std.c.PTHREAD_MUTEX_INITIALIZER,
    /// Number of checked-out `PooledBuf`s currently outstanding (guarded by `mu`; zero atomics).
    /// Keeps a heap core (`is_heap_core == true`) alive past `deinit()` until the last
    /// late `release()` finishes (Teardown Clause 2 / P08 / P11).
    checked_out: usize = 0,
    closed: bool = false,
    is_heap_core: bool = false,
    max_pool_bytes: usize = DEFAULT_MAX_POOL_BYTES,
    /// Optional static chip SLC exclusive budget (bytes; 0 = unset). Configured by callers via
    /// `setSlcBudget(bytes)` (core `SlabPool` never imports `quickdevice` or reads `QUICKSILVER_SLC_*`).
    slc_exclusive_bytes: usize = 0,
    live_pooled_bytes: usize = 0,
    kv_usage: KvUsage = .{},
    backpressure_wait_count: u64 = 0,
    lru_counter: u64 = 0,
    buckets: [NUM_CLASSES]std.ArrayListUnmanaged(BucketEntry) = @splat(.empty),
    /// Second KV page-exact path (`#1514`): demand-bounded same-size reuse list and
    /// release-then-acquire history. Counted in `live_pooled_bytes`, drained by `clearCache`,
    /// evicted ahead of `buckets` under pressure; never touches `buckets` or `wide_idle`.
    exact_seq: u64 = 0,
    exact_live: usize = 0,
    exact_cur_high: usize = 0,
    exact_prev_high: usize = 0,
    exact_epoch_start_seq: u64 = 0,
    exact_idle: std.ArrayListUnmanaged(ExactBucketEntry) = .empty,
    exact_history: [EXACT_HISTORY_SLOTS]ExactSizeTrack = @splat(.{}),
    wide_floor: usize = 0,
    wide_total_buffers: usize = 0,
    wide_total_bytes: usize = 0,
    wide_idle_bytes: usize = 0,
    wide_hits: usize = 0,
    wide_misses: usize = 0,
    wide_missed_bytes: usize = 0,
    wide_generation: u64 = 0,
    wide_idle: std.ArrayListUnmanaged(BucketEntry) = .empty,

    /// Production constructor (Teardown Clause 1a & Clause 2): creates a refcounted heap MemPool
    /// core bound to a single `*Context` (`dev`, `queue`, and `holdContext()` cannot diverge).
    /// Standalone pools created directly from a `Context` must call `deinit()` before
    /// `Context.deinit()`.
    pub fn createForContext(
        allocator: std.mem.Allocator,
        ctx: *root.Context,
    ) types.Error!*SlabPool {
        return createHeapCore(allocator, ctx.dev, ctx.queue, ctx.holdContext());
    }

    fn createHeapCore(
        allocator: std.mem.Allocator,
        dev: device.Device,
        queue: device.Stream,
        alloc_hc: *hold.HoldContext,
    ) types.Error!*SlabPool {
        if (!alloc_hc.matchesQueue(queue.raw)) return types.Error.UnsupportedOperation;
        const core = std.heap.c_allocator.create(SlabPool) catch return types.Error.OutOfMemory;
        core.* = .{
            .allocator = allocator,
            .dev = dev,
            .queue = queue,
            .alloc_hold_ctx = alloc_hc,
            .is_heap_core = true,
            .max_pool_bytes = DEFAULT_MAX_POOL_BYTES,
            .slc_exclusive_bytes = std.math.lossyCast(usize, dev.info.slc_exclusive_bytes),
        };
        return core;
    }

    /// Test-only stack initializer for headless unit tests that construct a bare fake
    /// `(dev, queue, hc)` without a full `Context`. Still enforces `hc.matchesQueue(queue.raw)` (T07).
    pub fn initWithHoldContext(
        allocator: std.mem.Allocator,
        dev: device.Device,
        queue: device.Stream,
        alloc_hc: *hold.HoldContext,
    ) types.Error!SlabPool {
        comptime {
            if (!builtin.is_test) {
                @compileError("SlabPool.initWithHoldContext is test-only; use Context.createPool or SlabPool.createForContext");
            }
        }
        if (!alloc_hc.matchesQueue(queue.raw)) return types.Error.UnsupportedOperation;
        return .{
            .allocator = allocator,
            .dev = dev,
            .queue = queue,
            .alloc_hold_ctx = alloc_hc,
            .max_pool_bytes = DEFAULT_MAX_POOL_BYTES,
            .slc_exclusive_bytes = std.math.lossyCast(usize, dev.info.slc_exclusive_bytes),
        };
    }

    /// Set the static chip SLC exclusive budget (bytes; `0` = unset).
    /// Core budget seam for #483 (callers pass the `quickdevice` `slc_exclusive_bytes` field in
    /// the subsequent memory-budgeting milestone; `SlabPool` never imports `quickdevice`).
    pub fn setSlcBudget(self: *SlabPool, bytes: usize) void {
        _ = std.c.pthread_mutex_lock(&self.mu);
        defer _ = std.c.pthread_mutex_unlock(&self.mu);
        self.slc_exclusive_bytes = bytes;
    }

    /// Read the active static chip SLC exclusive budget (bytes; `0` = unset).
    pub fn slcBudget(self: *SlabPool) usize {
        _ = std.c.pthread_mutex_lock(&self.mu);
        defer _ = std.c.pthread_mutex_unlock(&self.mu);
        return self.slc_exclusive_bytes;
    }

    /// Test-only heap constructor for headless core-lifetime tests (H7).
    pub fn createHeapForTest(
        allocator: std.mem.Allocator,
        dev: device.Device,
        queue: device.Stream,
        alloc_hc: *hold.HoldContext,
    ) types.Error!*SlabPool {
        comptime {
            if (!builtin.is_test) @compileError("createHeapForTest is test-only");
        }
        return createHeapCore(allocator, dev, queue, alloc_hc);
    }

    /// Test-only helper: returns true iff a heap `SlabPool` core has been destroyed and poisoned.
    pub fn isPoisonedForTest(self: *const SlabPool) bool {
        comptime {
            if (!builtin.is_test) @compileError("isPoisonedForTest is test-only");
        }
        const bytes: [*]const u8 = @ptrCast(self);
        for (bytes[0..@min(16, @sizeOf(SlabPool))]) |b| {
            if (b != 0xDD) return false;
        }
        return true;
    }

    /// Configure hold-based GPU memory backpressure for large cache misses using this pool's
    /// owning `alloc_hold_ctx` (Clause 1a: no separate `hold_ctx` parameter).
    /// Pass all `null`s to disable backpressure.
    pub fn setBackpressure(
        self: *SlabPool,
        active_bytes_ptr: ?*const std.atomic.Value(usize),
        memory_limit_ptr: ?*const std.atomic.Value(usize),
        flush_ctx: ?*anyopaque,
        flush_fn: ?BackpressureFlushFn,
    ) void {
        _ = std.c.pthread_mutex_lock(&self.mu);
        defer _ = std.c.pthread_mutex_unlock(&self.mu);
        self.active_bytes_ptr = active_bytes_ptr;
        self.memory_limit_ptr = memory_limit_ptr;
        self.flush_ctx = flush_ctx;
        self.flush_fn = flush_fn;
        self.backpressure_enabled = (active_bytes_ptr != null or memory_limit_ptr != null or flush_fn != null);
    }

    pub fn inflightDeadBytes(self: *const SlabPool) usize {
        return self.alloc_hold_ctx.inflightDeadBytes();
    }

    fn destroyCore(self: *SlabPool) void {
        _ = std.c.pthread_mutex_destroy(&self.mu);
        if (comptime builtin.is_test) {
            // Poison and quarantine destroyed heap cores in test builds so any UAF traps
            // deterministically instead of silently reading reused heap memory.
            const bytes: [*]u8 = @ptrCast(self);
            @memset(bytes[0..@sizeOf(SlabPool)], 0xDD);
            return;
        }
        std.heap.c_allocator.destroy(self);
    }

    /// Owner teardown (Clause 2 / OG-2) returning the idle wide-reserve bytes evicted and freed
    /// during teardown (preserving Metal commit-before-purge via `deinitBucketSlabLocked`).
    /// For heap-owned cores (`is_heap_core == true`), drops the owner's reference and destroys
    /// the core immediately if `checked_out == 0` (otherwise the last late `release()` destroys it).
    pub fn deinitReportingWideFreed(self: *SlabPool) usize {
        std.debug.assert(self.alloc_hold_ctx.inflightHandlers() == 0);
        var destroy_now = false;
        var freed_wide_idle: usize = 0;
        {
            _ = std.c.pthread_mutex_lock(&self.mu);
            defer _ = std.c.pthread_mutex_unlock(&self.mu);
            for (&self.buckets) |*bucket| {
                for (bucket.items) |*ent| {
                    self.deinitBucketSlabLocked(&ent.buf);
                }
                bucket.deinit(self.allocator);
            }
            for (self.exact_idle.items) |*ent| {
                self.deinitBucketSlabLocked(&ent.buf);
            }
            self.exact_idle.deinit(self.allocator);
            self.exact_history = @splat(.{});
            self.exact_cur_high = 0;
            self.exact_prev_high = 0;
            self.exact_epoch_start_seq = self.exact_seq;
            freed_wide_idle = self.wide_idle_bytes;
            self.wide_generation +%= 1;
            if (self.wide_generation == 0) self.wide_generation = 1;
            for (self.wide_idle.items) |*ent| {
                self.deinitBucketSlabLocked(&ent.buf);
            }
            self.wide_idle.deinit(self.allocator);
            self.wide_floor = 0;
            self.wide_total_buffers = 0;
            self.wide_total_bytes = 0;
            self.wide_idle_bytes = 0;
            self.live_pooled_bytes = 0;
            self.backpressure_enabled = false;
            self.active_bytes_ptr = null;
            self.memory_limit_ptr = null;
            self.flush_ctx = null;
            self.flush_fn = null;
            self.closed = true;
            destroy_now = self.is_heap_core and (self.checked_out == 0);
        }
        if (destroy_now) {
            self.destroyCore();
        }
        return freed_wide_idle;
    }

    /// Idempotent owner teardown (`#1121` D4). Drains all idle slabs (evicting + committing
    /// residency before purge via `Buffer.evictAtOwnerTeardown()`), marks the pool closed, and
    /// destroys the core once all checked-out slabs are returned.
    pub fn deinit(self: *SlabPool) void {
        if (self.is_heap_core) {
            _ = self.deinitReportingWideFreed();
            return;
        }
        std.debug.assert(self.alloc_hold_ctx.inflightHandlers() == 0);
        _ = std.c.pthread_mutex_lock(&self.mu);
        for (&self.buckets) |*bucket| {
            for (bucket.items) |*ent| {
                self.deinitBucketSlabLocked(&ent.buf);
            }
            bucket.deinit(self.allocator);
        }
        for (self.exact_idle.items) |*ent| {
            self.deinitBucketSlabLocked(&ent.buf);
        }
        self.exact_idle.deinit(self.allocator);
        self.exact_history = @splat(.{});
        self.exact_cur_high = 0;
        self.exact_prev_high = 0;
        self.exact_epoch_start_seq = self.exact_seq;
        for (self.wide_idle.items) |*ent| {
            self.deinitBucketSlabLocked(&ent.buf);
        }
        self.wide_idle.deinit(self.allocator);
        self.wide_floor = 0;
        self.wide_total_buffers = 0;
        self.wide_total_bytes = 0;
        self.wide_idle_bytes = 0;
        self.live_pooled_bytes = 0;
        self.closed = true;
        _ = std.c.pthread_mutex_unlock(&self.mu);
        _ = std.c.pthread_mutex_destroy(&self.mu);
    }

    fn pageAlignedCharge(dev: device.Device, bytes: usize) u64 {
        const page = dev.pageSize() catch 16384;
        const aligned = types.alignUpChecked(bytes, page) orelse bytes;
        return @intCast(aligned);
    }

    fn allocBufferRaw(self: *SlabPool, size: usize, alloc_hc: *hold.HoldContext) types.Error!buffer.Buffer {
        return if (self.dev.info.backend == .cuda)
            buffer.Buffer.allocDomainWithHoldContext(self.dev, size, .unified_shared, alloc_hc)
        else
            buffer.Buffer.allocWithHoldContext(self.dev, size, alloc_hc);
    }

    /// Allocate a fresh backend buffer, reclaiming idle pooled slabs and waiting on in-flight
    /// GPU completions once (bounded by `MAX_BACKPRESSURE_WAITS`) on `#1028` ledger `OutOfMemory`
    /// before failing. Deadlock-free: only waits while `alloc_hc.inflightHandlers() > 0`.
    fn allocBufferWithOomRetry(
        self: *SlabPool,
        alloc_size: usize,
        alloc_hc: *hold.HoldContext,
    ) types.Error!buffer.Buffer {
        return self.allocBufferRaw(alloc_size, alloc_hc) catch |err| blk: {
            if (err != types.Error.OutOfMemory) return err;
            const charge_bytes = pageAlignedCharge(self.dev, alloc_size);
            {
                _ = std.c.pthread_mutex_lock(&self.mu);
                defer _ = std.c.pthread_mutex_unlock(&self.mu);
                if (self.closed) return types.Error.OutOfMemory;
                self.evictAllIdleLocked();

                var flushed_once = false;
                var waits: usize = 0;
                while (waits < MAX_BACKPRESSURE_WAITS and
                    !self.closed and
                    alloc_hc.ledger != null and
                    alloc_hc.allocHeadroom() < charge_bytes)
                {
                    if (alloc_hc.inflightHandlers() == 0) {
                        if (!flushed_once) {
                            if (self.flush_fn) |ffn| {
                                if (self.flush_ctx) |fctx| {
                                    flushed_once = true;
                                    _ = std.c.pthread_mutex_unlock(&self.mu);
                                    ffn(fctx);
                                    _ = std.c.pthread_mutex_lock(&self.mu);
                                    if (self.closed) return types.Error.OutOfMemory;
                                    self.evictAllIdleLocked();
                                    continue;
                                }
                            }
                        }
                        break;
                    }
                    const seen = alloc_hc.dropEpoch();
                    _ = std.c.pthread_mutex_unlock(&self.mu);
                    const dropped = alloc_hc.waitForDropAfter(seen);
                    _ = std.c.pthread_mutex_lock(&self.mu);
                    if (self.closed) return types.Error.OutOfMemory;
                    waits += 1;
                    if (dropped) self.backpressure_wait_count += 1;
                    self.evictAllIdleLocked();
                    if (!dropped) break;
                }
            }
            break :blk try self.allocBufferRaw(alloc_size, alloc_hc);
        };
    }

    /// Acquire a GPU-idle exact-sized unpooled buffer (for static weight loads and fusions so
    /// large weight banks do not waste memory on power-of-two/1.5x size-class rounding).
    /// Intentionally skips the pooled-cache backpressure loop: these allocations are long-lived
    /// static weights that bypass `SlabPool` buckets and are never recycled into `live_pooled_bytes`.
    pub fn acquireExactIdle(self: *SlabPool, exact_bytes: usize) types.Error!PooledBuf {
        const alloc_sz = @max(exact_bytes, 16);
        const charge_bytes = pageAlignedCharge(self.dev, alloc_sz);
        var alloc_hc: *hold.HoldContext = undefined;
        {
            _ = std.c.pthread_mutex_lock(&self.mu);
            defer _ = std.c.pthread_mutex_unlock(&self.mu);
            if (self.closed) return types.Error.OutOfMemory;
            alloc_hc = self.alloc_hold_ctx;
            alloc_hc.retain();
            self.checked_out += 1;
            if (alloc_hc.ledger != null and alloc_hc.allocHeadroom() < charge_bytes) {
                self.evictForAllocHeadroomLocked(charge_bytes);
            }
        }
        defer alloc_hc.unref();
        errdefer {
            var destroy_core = false;
            {
                _ = std.c.pthread_mutex_lock(&self.mu);
                defer _ = std.c.pthread_mutex_unlock(&self.mu);
                self.checked_out -= 1;
                destroy_core = self.is_heap_core and self.closed and (self.checked_out == 0);
            }
            if (destroy_core) self.destroyCore();
        }
        var buf = try self.allocBufferWithOomRetry(alloc_sz, alloc_hc);
        _ = self.tryRegisterSlabResidency(&buf);
        return .{
            .buf = buf,
            .class_idx = UNPOOLED_CLASS,
            .capacity = buf.len,
            .from_pool = false,
        };
    }

    /// Acquire a page-exact GPU buffer (`UNPOOLED_CLASS`, `exact = true`) with demand-bounded
    /// same-size reuse (`#1514`), full `MemoryLedger` admission, headroom eviction, memory-limit
    /// backpressure and wait, OOM retry, and `MTLResidencySet` registration.
    /// Bypasses both the 37 size-class buckets and the wide-buffer reserve; rounds up to the device
    /// page size (16 KiB on Apple Silicon, `WARM_PAGE_STRIDE` fallback) with overflow protection.
    /// A size earns reuse only when requested again AFTER a buffer of that size was freed within
    /// the live-step window, so monotonically growing caches hold 0 parked bytes.
    pub fn acquireExact(self: *SlabPool, min_bytes: usize, mode: AcquireMode) types.Error!PooledBuf {
        const clamped = @max(min_bytes, types.MIN_METAL_BUFFER_LEN);
        const page = self.dev.pageSize() catch WARM_PAGE_STRIDE;
        const rounded = types.alignUpChecked(clamped, page) orelse return types.Error.OutOfMemory;
        return self.acquireCounted(rounded, min_bytes, mode, true);
    }

    inline fn exactWindowLocked(self: *const SlabPool) u64 {
        const basis: u64 = @intCast(@max(self.exact_live, @max(self.exact_cur_high, self.exact_prev_high)));
        return @max(basis *| 2, 4);
    }

    fn findExactTrackLocked(self: *SlabPool, size: usize) ?*ExactSizeTrack {
        for (&self.exact_history) |*slot| {
            if (slot.size == size) return slot;
        }
        return null;
    }

    fn findOrAllocExactTrackLocked(self: *SlabPool, size: usize) *ExactSizeTrack {
        if (self.findExactTrackLocked(size)) |slot| return slot;
        var victim: *ExactSizeTrack = &self.exact_history[0];
        var oldest_seq: u64 = std.math.maxInt(u64);
        for (&self.exact_history) |*slot| {
            if (slot.size == 0) {
                slot.* = .{ .size = size };
                return slot;
            }
            const touch = @max(slot.last_alloc_seq, slot.last_free_seq);
            if (touch < oldest_seq) {
                oldest_seq = touch;
                victim = slot;
            }
        }
        victim.* = .{ .size = size };
        return victim;
    }

    fn sweepExpiredExactLocked(self: *SlabPool, window: u64) void {
        for (&self.exact_history) |*slot| {
            if (slot.size == 0) continue;
            const touch = @max(slot.last_alloc_seq, slot.last_free_seq);
            if (self.exact_seq -| touch > window) {
                slot.reused = false;
                slot.has_free = false;
            }
        }
        var i: usize = self.exact_idle.items.len;
        while (i > 0) {
            i -= 1;
            const ent = self.exact_idle.items[i];
            if (self.exact_seq -| ent.parked_seq > window) {
                var expired = self.exact_idle.swapRemove(i);
                self.live_pooled_bytes -= expired.capacity;
                self.releaseSlabLocked(&expired.buf);
            }
        }
    }

    fn recordExactAcquireLocked(self: *SlabPool, size: usize, window: u64) void {
        const slot = self.findOrAllocExactTrackLocked(size);
        if (slot.has_free and (self.exact_seq -| slot.last_free_seq) <= window) {
            slot.reused = true;
        }
        slot.last_alloc_seq = self.exact_seq;
    }

    fn tryPopExactLocked(
        self: *SlabPool,
        exact_bytes: usize,
        mode: AcquireMode,
        is_faulted: bool,
    ) ?PooledBuf {
        const items = self.exact_idle.items;
        if (items.len == 0) return null;

        if (mode == .idle) {
            // LIFO scan: keeps the hot working set minimal so excess parked buffers age out
            // cleanly when concurrency drops.
            var i: usize = items.len;
            while (i > 0) {
                i -= 1;
                if (items[i].capacity != exact_bytes) continue;
                if (isSlabReusable(&items[i].buf, .idle, is_faulted)) {
                    var ent = self.exact_idle.swapRemove(i);
                    self.live_pooled_bytes -= ent.capacity;
                    if (!ent.buf.isWired()) _ = ent.buf.wire();
                    return .{
                        .buf = ent.buf,
                        .class_idx = UNPOOLED_CLASS,
                        .capacity = ent.capacity,
                        .from_pool = true,
                        .exact = true,
                    };
                }
            }
            return null;
        }

        // Timeline mode: FIFO scan preferring `open_holds == 0` to avoid false open-CB barriers.
        var first_reusable_idx: ?usize = null;
        for (items, 0..) |ent, idx| {
            if (ent.capacity != exact_bytes) continue;
            if (!isSlabReusable(&ent.buf, mode, is_faulted)) continue;
            if (first_reusable_idx == null) first_reusable_idx = idx;
            if (hasZeroOpenHolds(&ent.buf)) {
                var picked = self.exact_idle.orderedRemove(idx);
                self.live_pooled_bytes -= picked.capacity;
                if (!picked.buf.isWired()) _ = picked.buf.wire();
                return .{
                    .buf = picked.buf,
                    .class_idx = UNPOOLED_CLASS,
                    .capacity = picked.capacity,
                    .from_pool = true,
                    .exact = true,
                };
            }
        }
        const fallback_idx = first_reusable_idx orelse return null;
        var fallback = self.exact_idle.orderedRemove(fallback_idx);
        self.live_pooled_bytes -= fallback.capacity;
        if (!fallback.buf.isWired()) _ = fallback.buf.wire();
        return .{
            .buf = fallback.buf,
            .class_idx = UNPOOLED_CLASS,
            .capacity = fallback.capacity,
            .from_pool = true,
            .exact = true,
        };
    }

    fn drainExactIdleLocked(self: *SlabPool) void {
        while (self.exact_idle.pop()) |ent_val| {
            var ent = ent_val;
            self.live_pooled_bytes -= ent.capacity;
            self.releaseSlabLocked(&ent.buf);
        }
        self.exact_history = @splat(.{});
        self.exact_prev_high = 0;
        self.exact_cur_high = self.exact_live;
        self.exact_epoch_start_seq = self.exact_seq;
    }

    fn evictOneExactSlabLocked(self: *SlabPool) bool {
        if (self.exact_idle.items.len == 0) return false;
        var best_idx: usize = 0;
        var best_lru: u64 = self.exact_idle.items[0].lru_seq;
        for (self.exact_idle.items[1..], 1..) |ent, idx| {
            if (ent.lru_seq < best_lru) {
                best_lru = ent.lru_seq;
                best_idx = idx;
            }
        }
        var ent = self.exact_idle.swapRemove(best_idx);
        self.live_pooled_bytes -= ent.capacity;
        self.releaseSlabLocked(&ent.buf);
        return true;
    }

    /// Acquire a GPU-idle buffer for CPU host writes (LIFO idle scan, condition (b)).
    pub fn acquire(self: *SlabPool, min_bytes: usize) types.Error!PooledBuf {
        return self.acquireCounted(min_bytes, min_bytes, .idle, false);
    }

    /// Acquire a GPU-idle buffer for non-timeline callers (sessions, `mlx_empty`, `NativeGraph.replay`,
    /// `llm.Step`, scheduler — condition (b): `open_holds == 0 and gpu_holds == 0`).
    pub fn acquireForGpu(self: *SlabPool, min_bytes: usize) types.Error!PooledBuf {
        return self.acquireCounted(min_bytes, min_bytes, .idle, false);
    }

    /// Queue-order FIFO GPU acquire for timeline ops encoding into `ActiveStream`'s open CB in the
    /// same call (condition (a), enforced by zigcheck row `MP-1`). Prefers slabs not bound in the
    /// currently open CB (`open_holds == 0`) to avoid false barriers; without one, small classes allocate and
    /// larger ones fall back to oldest FIFO.
    pub fn acquireForGpuTimeline(self: *SlabPool, min_bytes: usize) types.Error!PooledBuf {
        return self.acquireCounted(min_bytes, min_bytes, .timeline, false);
    }

    fn acquireCounted(
        self: *SlabPool,
        alloc_min_bytes: usize,
        requested_bytes: usize,
        mode: AcquireMode,
        is_exact: bool,
    ) types.Error!PooledBuf {
        var pb = try self.acquireImpl(alloc_min_bytes, mode, is_exact);
        pb.exact = is_exact;
        pb.requested = requested_bytes;
        self.kv_usage.add(pb);
        return pb;
    }

    /// Single owner predicate deciding whether a bucketed slab may be handed out now
    /// (Residency rev 3.0 §3):
    /// - Condition (a): `.timeline` and context healthy -> `foreign_holds == 0`.
    /// - Condition (b): `.idle` or lost context -> `open_holds == 0 and gpu_holds == 0`.
    inline fn isSlabReusable(buf: *const buffer.Buffer, mode: AcquireMode, is_faulted: bool) bool {
        const h = buf.ownerHold() orelse return true;
        if (mode == .timeline and !is_faulted) {
            return h.foreignCount() == 0;
        }
        return h.isIdle();
    }

    /// Single owner predicate deciding whether MemPool may synchronously evict, purge, and free
    /// a slab now (Residency rev 3.0 Rule 5): sole reference (`refCount() == 1`) and GPU-idle
    /// (single atomic snapshot via `Hold.isSoleIdle`).
    inline fn isSlabSoleIdleForFree(buf: *const buffer.Buffer) bool {
        const h = buf.ownerHold() orelse return true;
        return h.isSoleIdle();
    }

    inline fn hasZeroOpenHolds(buf: *const buffer.Buffer) bool {
        const h = buf.ownerHold() orelse return true;
        return h.openCount() == 0;
    }

    fn tryPopFromBucketLocked(
        self: *SlabPool,
        cidx: u8,
        mode: AcquireMode,
        is_faulted: bool,
    ) ?PooledBuf {
        const bucket = &self.buckets[cidx];
        if (bucket.items.len == 0) return null;

        if (mode == .idle) {
            // Condition (b): LIFO scan for an idle slab (`open_holds == 0 and gpu_holds == 0`).
            var i: usize = bucket.items.len;
            while (i > 0) {
                i -= 1;
                if (isSlabReusable(&bucket.items[i].buf, .idle, is_faulted)) {
                    var ent = bucket.swapRemove(i);
                    self.live_pooled_bytes -= ent.capacity;
                    if (!ent.buf.isWired()) _ = ent.buf.wire();
                    return .{
                        .buf = ent.buf,
                        .class_idx = cidx,
                        .capacity = ent.capacity,
                        .from_pool = true,
                    };
                }
            }
            return null;
        }

        // Condition (a): timeline FIFO reuse (`isSlabReusable` enforces `foreign_holds == 0` when
        // healthy and falls back to `isIdle()` when `is_faulted`). Prefer oldest entry not bound
        // in the currently open CB (`open_holds == 0`) to avoid false barriers, falling back to
        // oldest FIFO reusable entry where `WaveEngine` emits the exact barrier.
        var first_reusable_idx: ?usize = null;
        for (bucket.items, 0..) |ent, idx| {
            if (!isSlabReusable(&ent.buf, mode, is_faulted)) continue;
            if (first_reusable_idx == null) first_reusable_idx = idx;
            if (hasZeroOpenHolds(&ent.buf)) {
                var picked = bucket.orderedRemove(idx);
                self.live_pooled_bytes -= picked.capacity;
                if (!picked.buf.isWired()) _ = picked.buf.wire();
                return .{
                    .buf = picked.buf,
                    .class_idx = cidx,
                    .capacity = picked.capacity,
                    .from_pool = true,
                };
            }
        }

        const fallback_idx = first_reusable_idx orelse return null;
        // Every slab is used by the open command buffer. Reusing one makes the next write wait for work it does not need,
        // so a small class takes a new slab. The next command buffer can reuse it, so the count stays bounded by the small
        // outputs of one command buffer.
        if (CLASS_SIZES[cidx] <= TIMELINE_FRESH_MAX_BYTES) return null;
        var fallback = bucket.orderedRemove(fallback_idx);
        self.live_pooled_bytes -= fallback.capacity;
        if (!fallback.buf.isWired()) _ = fallback.buf.wire();
        return .{
            .buf = fallback.buf,
            .class_idx = cidx,
            .capacity = fallback.capacity,
            .from_pool = true,
        };
    }

    inline fn overMemoryPressureLocked(self: *const SlabPool, miss_bytes: usize) bool {
        const ab = self.active_bytes_ptr orelse return false;
        const ml = self.memory_limit_ptr orelse return false;
        const limit = ml.load(.acquire);
        if (limit == 0) return false;
        const dead = self.alloc_hold_ctx.inflightDeadBytes();
        return (ab.load(.monotonic) +| dead +| miss_bytes) > limit;
    }

    fn computeMissEvictTargetLocked(self: *const SlabPool, class_opt: ?u8, miss_bytes: usize, is_exact: bool) usize {
        var target: usize = if (class_opt) |cidx|
            self.max_pool_bytes -| CLASS_SIZES[cidx]
        else if (is_exact)
            if (miss_bytes <= MAX_POOLED_BYTES)
                self.max_pool_bytes -| miss_bytes
            else
                self.max_pool_bytes // > 1 GiB exact buffers never enter `exact_idle`.
        else
            @min(self.max_pool_bytes, UNPOOLED_TRIM_FLOOR_BYTES);
        if (self.memory_limit_ptr) |ml| {
            const limit = ml.load(.acquire);
            if (limit > 0) {
                const active = if (self.active_bytes_ptr) |ab| ab.load(.monotonic) else 0;
                const mem_target = limit -| (active +| miss_bytes);
                target = @min(target, mem_target);
            }
        }
        return target;
    }

    fn acquireImpl(
        self: *SlabPool,
        min_bytes: usize,
        mode: AcquireMode,
        is_exact: bool,
    ) types.Error!PooledBuf {
        const class_opt: ?u8 = if (is_exact) null else sizeClassFor(min_bytes);
        var alloc_hc: ?*hold.HoldContext = null;
        defer if (alloc_hc) |hc| hc.unref();

        var destroy_core_on_exit = false;
        defer if (destroy_core_on_exit) self.destroyCore();

        {
            _ = std.c.pthread_mutex_lock(&self.mu);
            defer _ = std.c.pthread_mutex_unlock(&self.mu);

            if (self.closed) return types.Error.OutOfMemory;
            const hc = self.alloc_hold_ctx;
            hc.retain();
            alloc_hc = hc;
            // Pin `self` against concurrent `closeAndRelease()` (`#777` D2) across any unlock
            // window (`ffn`, `waitForDropAfter`, and backend `Buffer.alloc*`).
            self.checked_out += 1;
            const is_faulted = hc.isFaulted();

            if (is_exact) {
                self.exact_seq += 1;
                self.exact_live += 1;
                if (self.exact_live > self.exact_cur_high) {
                    self.exact_cur_high = self.exact_live;
                }
                const epoch_w = self.exactWindowLocked();
                if (self.exact_seq -| self.exact_epoch_start_seq >= epoch_w) {
                    self.exact_prev_high = self.exact_cur_high;
                    self.exact_cur_high = self.exact_live;
                    self.exact_epoch_start_seq = self.exact_seq;
                }
                const exact_w = self.exactWindowLocked();
                self.sweepExpiredExactLocked(exact_w);
                self.recordExactAcquireLocked(min_bytes, exact_w);
                if (min_bytes <= MAX_POOLED_BYTES) {
                    if (self.tryPopExactLocked(min_bytes, mode, is_faulted)) |hit| {
                        return hit;
                    }
                }
            } else if (class_opt) |cidx| {
                if (self.tryPopFromBucketLocked(cidx, mode, is_faulted)) |hit| {
                    return hit;
                }
            }

            // Check the dedicated wide-buffer reserve (`qsWideReserve`) BEFORE eviction or fresh alloc.
            // Exact allocations (`is_exact`) bypass the wide reserve so they stay page-exact and unpooled.
            const is_wide_req = !is_exact and (self.wide_floor > 0 and min_bytes >= self.wide_floor);
            if (is_wide_req) {
                if (self.tryAcquireWideLocked(min_bytes, mode, is_faulted)) |hit| {
                    return hit;
                }
            }

            // Cache miss: trim pooled entries if adding this class (+ in-flight dead bytes) would
            // exceed `max_pool_bytes` or `memory_limit`, or for huge unpooled (>1 GiB) allocations
            // trim above 4 GiB. Also evict idle slabs if `MemoryLedger.allocHeadroom()` is below
            // this miss's page-aligned charge (`#1028`).
            const miss_bytes = if (class_opt) |cidx| CLASS_SIZES[cidx] else min_bytes;
            const miss_charge = pageAlignedCharge(self.dev, miss_bytes);
            var target = self.computeMissEvictTargetLocked(class_opt, miss_bytes, is_exact);

            const evict_target0 = target -| hc.inflightDeadBytes();
            if (self.live_pooled_bytes > evict_target0) {
                self.evictToLimitLocked(evict_target0);
            }
            if (hc.ledger != null and hc.allocHeadroom() < miss_charge) {
                self.evictForAllocHeadroomLocked(miss_charge);
            }

            // Deadlock-free GPU backpressure for large (>=16 MiB) misses when active + dead GPU
            // bytes exceed `memory_limit` OR `live_pooled + inflight_dead` exceeds `target`:
            // wait ONLY while handlers are in flight (never on open uncommitted binds — V9 / T10).
            if (miss_bytes >= BACKPRESSURE_MIN_ALLOC_BYTES and self.backpressure_enabled) {
                var flushed_once = false;
                var waits: usize = 0;
                while (waits < MAX_BACKPRESSURE_WAITS and
                    self.backpressure_enabled and
                    !self.closed and
                    (self.overMemoryPressureLocked(miss_bytes) or
                        (self.live_pooled_bytes +| hc.inflightDeadBytes()) > target))
                {
                    if (hc.inflightHandlers() == 0) {
                        if (!flushed_once) {
                            if (self.flush_fn) |ffn| {
                                if (self.flush_ctx) |fctx| {
                                    flushed_once = true;
                                    _ = std.c.pthread_mutex_unlock(&self.mu);
                                    ffn(fctx);
                                    _ = std.c.pthread_mutex_lock(&self.mu);
                                    if (self.closed) {
                                        self.checked_out -= 1;
                                        if (is_exact) {
                                            std.debug.assert(self.exact_live > 0);
                                            self.exact_live -= 1;
                                        }
                                        destroy_core_on_exit = self.is_heap_core and (self.checked_out == 0);
                                        return types.Error.OutOfMemory;
                                    }
                                    if (is_exact and min_bytes <= MAX_POOLED_BYTES) {
                                        if (self.tryPopExactLocked(min_bytes, mode, hc.isFaulted())) |hit| {
                                            return hit;
                                        }
                                    } else if (class_opt) |cidx| {
                                        if (self.tryPopFromBucketLocked(cidx, mode, hc.isFaulted())) |hit| {
                                            return hit;
                                        }
                                    }
                                    if (is_wide_req and self.wide_floor > 0 and min_bytes >= self.wide_floor) {
                                        if (self.tryAcquireWideLocked(min_bytes, mode, hc.isFaulted())) |hit| {
                                            return hit;
                                        }
                                    }
                                    continue;
                                }
                            }
                        }
                        break;
                    }

                    const seen = hc.dropEpoch();
                    _ = std.c.pthread_mutex_unlock(&self.mu);
                    const dropped = hc.waitForDropAfter(seen);
                    _ = std.c.pthread_mutex_lock(&self.mu);
                    if (self.closed) {
                        self.checked_out -= 1;
                        if (is_exact) {
                            std.debug.assert(self.exact_live > 0);
                            self.exact_live -= 1;
                        }
                        destroy_core_on_exit = self.is_heap_core and (self.checked_out == 0);
                        return types.Error.OutOfMemory;
                    }

                    waits += 1;
                    if (dropped) {
                        self.backpressure_wait_count += 1;
                    }

                    target = self.computeMissEvictTargetLocked(class_opt, miss_bytes, is_exact);

                    if (is_exact and min_bytes <= MAX_POOLED_BYTES) {
                        if (self.tryPopExactLocked(min_bytes, mode, hc.isFaulted())) |hit| {
                            return hit;
                        }
                    } else if (class_opt) |cidx| {
                        if (self.tryPopFromBucketLocked(cidx, mode, hc.isFaulted())) |hit| {
                            return hit;
                        }
                    }
                    if (is_wide_req and self.wide_floor > 0 and min_bytes >= self.wide_floor) {
                        if (self.tryAcquireWideLocked(min_bytes, mode, hc.isFaulted())) |hit| {
                            return hit;
                        }
                    }
                    const et = target -| hc.inflightDeadBytes();
                    if (self.live_pooled_bytes > et) {
                        self.evictToLimitLocked(et);
                    }
                    if (!dropped) break;
                }
            }

            // Account for wide-reserve miss telemetry while still holding `mu`.
            if (is_wide_req and self.wide_floor > 0 and min_bytes >= self.wide_floor) {
                self.wide_misses += 1;
                self.wide_missed_bytes += min_bytes;
            }
        }
        errdefer {
            var destroy_core = false;
            {
                _ = std.c.pthread_mutex_lock(&self.mu);
                defer _ = std.c.pthread_mutex_unlock(&self.mu);
                std.debug.assert(self.checked_out > 0);
                self.checked_out -= 1;
                if (is_exact) {
                    std.debug.assert(self.exact_live > 0);
                    self.exact_live -= 1;
                }
                destroy_core = self.is_heap_core and self.closed and (self.checked_out == 0);
            }
            if (destroy_core) self.destroyCore();
        }

        const alloc_size = if (class_opt) |cidx| CLASS_SIZES[cidx] else min_bytes;
        // MLX array_data exposes a stable pointer after synchronization.
        // Keep ordinary discrete buffers device-local outside MemPool.
        // Rule 6 (V3): slabs belong to the Runtime/Context's `HoldContext`, never the fallback.
        // On `#1028` ledger `OutOfMemory`, drain idle slabs + wait on in-flight GPU drops once and retry.
        var buf = try self.allocBufferWithOomRetry(alloc_size, alloc_hc.?);
        // Mark residency dirty only — qs_cmdbuf_commit commits the MTLResidencySet
        // once per command buffer instead of issuing an IOGPU ioctl per alloc.
        _ = self.tryRegisterSlabResidency(&buf);
        return .{
            .buf = buf,
            .class_idx = class_opt orelse UNPOOLED_CLASS,
            .capacity = buf.len,
            .from_pool = false,
            .exact = is_exact,
        };
    }

    /// Return a buffer to MemPool at CPU refcount 0 (or drop MemPool's reference if closed /
    /// unpoolable / over budget / OOM, deferring backend buffer free + residency eviction to
    /// `BufferHold.drop` while any CB still holds the slab). If the pool is already closed and
    /// this was the last checked-out slab, destroys the heap core after unlocking `mu` (Clause 2).
    pub fn release(self: *SlabPool, pb: PooledBuf) void {
        _ = self.releaseReportingWideFreed(pb);
    }

    /// Like `release`, and returns the byte capacity freed iff `pb` belonged to the wide reserve
    /// (`wide_gen != 0`) and was actually freed rather than returned to `wide_idle` (so callers
    /// track `g_active_bytes` without double-counting or underflow).
    pub fn releaseReportingWideFreed(self: *SlabPool, pb: PooledBuf) usize {
        var local_pb = pb;
        var destroy_core = false;
        var freed_wide_bytes: usize = 0;
        self.kv_usage.sub(pb);
        {
            _ = std.c.pthread_mutex_lock(&self.mu);
            defer _ = std.c.pthread_mutex_unlock(&self.mu);

            std.debug.assert(self.checked_out > 0);
            self.checked_out -= 1;
            if (local_pb.exact) {
                std.debug.assert(self.exact_live > 0);
                self.exact_live -= 1;
                if (self.exact_live == 0) {
                    self.exact_prev_high = self.exact_cur_high;
                    self.exact_cur_high = 0;
                    self.exact_epoch_start_seq = self.exact_seq;
                }
            }

            if (self.closed) {
                if (local_pb.wide_gen != 0) freed_wide_bytes = local_pb.capacity;
                self.releaseSlabLocked(&local_pb.buf);
                destroy_core = self.is_heap_core and (self.checked_out == 0);
            } else if (local_pb.exact) {
                const exact_w = self.exactWindowLocked();
                const slot = self.findOrAllocExactTrackLocked(local_pb.capacity);
                slot.has_free = true;
                slot.last_free_seq = self.exact_seq;

                const can_park = local_pb.capacity <= MAX_POOLED_BYTES and
                    local_pb.capacity <= self.max_pool_bytes and
                    slot.reused and
                    (self.exact_seq -| slot.last_alloc_seq) <= exact_w;

                if (!can_park) {
                    self.releaseSlabLocked(&local_pb.buf);
                    return 0;
                }

                const target = self.max_pool_bytes - local_pb.capacity;
                if (self.live_pooled_bytes > target) {
                    self.evictToLimitLocked(target);
                }
                if (self.live_pooled_bytes > target) {
                    self.releaseSlabLocked(&local_pb.buf);
                    return 0;
                }

                self.lru_counter += 1;
                self.exact_idle.append(self.allocator, .{
                    .buf = local_pb.buf,
                    .capacity = local_pb.capacity,
                    .lru_seq = self.lru_counter,
                    .parked_seq = self.exact_seq,
                }) catch {
                    self.releaseSlabLocked(&local_pb.buf);
                    return 0;
                };
                self.live_pooled_bytes += local_pb.capacity;
                return 0;
            } else if (local_pb.wide_gen != 0) {
                if (local_pb.wide_gen == self.wide_generation) {
                    self.lru_counter += 1;
                    self.insertWideIdleSortedLocked(.{
                        .buf = local_pb.buf,
                        .capacity = local_pb.capacity,
                        .lru_seq = self.lru_counter,
                    }) catch {
                        if (self.wide_total_buffers > 0) self.wide_total_buffers -= 1;
                        self.wide_total_bytes -|= local_pb.capacity;
                        freed_wide_bytes = local_pb.capacity;
                        self.releaseSlabLocked(&local_pb.buf);
                        return freed_wide_bytes;
                    };
                    self.wide_idle_bytes += local_pb.capacity;
                } else {
                    freed_wide_bytes = local_pb.capacity;
                    self.releaseSlabLocked(&local_pb.buf);
                }
                return freed_wide_bytes;
            } else {
                const is_poolable = local_pb.class_idx < NUM_CLASSES and
                    local_pb.capacity <= MAX_POOLED_BYTES and
                    local_pb.capacity <= self.max_pool_bytes;

                if (!is_poolable) {
                    self.releaseSlabLocked(&local_pb.buf);
                    return 0;
                }

                const target = self.max_pool_bytes - local_pb.capacity;
                if (self.live_pooled_bytes > target) {
                    self.evictToLimitLocked(target);
                }

                if (self.live_pooled_bytes > target) {
                    self.releaseSlabLocked(&local_pb.buf);
                    return 0;
                }

                self.lru_counter += 1;
                const entry: BucketEntry = .{
                    .buf = local_pb.buf,
                    .capacity = local_pb.capacity,
                    .lru_seq = self.lru_counter,
                };
                self.buckets[local_pb.class_idx].append(self.allocator, entry) catch {
                    self.releaseSlabLocked(&local_pb.buf);
                    return 0;
                };
                self.live_pooled_bytes += local_pb.capacity;
            }
        }
        if (destroy_core) {
            self.destroyCore();
        }
        return freed_wide_bytes;
    }

    /// Evict all pooled buffers across every size-class bucket and exact-reuse list
    /// (busy slabs defer backend free and residency eviction to their last `BufferHold` drop
    /// and are never purged while held).
    pub fn clearCache(self: *SlabPool) void {
        _ = std.c.pthread_mutex_lock(&self.mu);
        defer _ = std.c.pthread_mutex_unlock(&self.mu);

        self.drainExactIdleLocked();
        for (&self.buckets) |*bucket| {
            while (bucket.pop()) |ent_val| {
                var ent = ent_val;
                self.live_pooled_bytes -= ent.capacity;
                self.releaseSlabLocked(&ent.buf);
            }
        }
    }

    /// Update the maximum pooled byte budget and return the previous limit.
    /// Immediately evicts oldest entries if `live_pooled_bytes > limit_bytes`.
    pub fn setCacheLimit(self: *SlabPool, limit_bytes: usize) usize {
        _ = std.c.pthread_mutex_lock(&self.mu);
        defer _ = std.c.pthread_mutex_unlock(&self.mu);

        const prev = self.max_pool_bytes;
        self.max_pool_bytes = limit_bytes;
        if (self.live_pooled_bytes > limit_bytes) {
            self.evictToLimitLocked(limit_bytes);
        }
        return prev;
    }

    /// Evict cached pooled slabs to bring `active + inflight_dead + live_pooled <= limit_bytes`
    /// without altering `max_pool_bytes` (`#554` `mlx_set_memory_limit` enforcement).
    /// `limit_bytes == 0` means no limit (consistent with `overMemoryPressureLocked` and
    /// `computeMissEvictTargetLocked`).
    pub fn trimForMemoryLimit(self: *SlabPool, limit_bytes: usize) void {
        if (limit_bytes == 0) return;
        _ = std.c.pthread_mutex_lock(&self.mu);
        defer _ = std.c.pthread_mutex_unlock(&self.mu);
        if (self.closed) return;
        const active = if (self.active_bytes_ptr) |ab| ab.load(.monotonic) else 0;
        const dead = self.alloc_hold_ctx.inflightDeadBytes();
        const target = limit_bytes -| (active +| dead);
        if (self.live_pooled_bytes > target) {
            self.evictToLimitLocked(target);
        }
    }

    /// Evict residency (without freeing warm slabs) from idle pooled slabs (`buckets` and
    /// `wide_idle`) until `alloc_hold_ctx.wiredBytes() <= alloc_hold_ctx.wiredLimit()` (`#554`, `#1056`).
    pub fn trimResidencyToBudget(self: *SlabPool) void {
        _ = std.c.pthread_mutex_lock(&self.mu);
        defer _ = std.c.pthread_mutex_unlock(&self.mu);
        if (self.closed) return;
        self.trimIdleResidencyToTargetLocked(std.math.lossyCast(usize, self.alloc_hold_ctx.wiredLimit()));
    }

    /// Evict residency from idle pooled slabs (`buckets` and `wide_idle`) down to `target_bytes`
    /// BEFORE lowering `MemoryLedger.setWiredLimit(target_bytes)` + `syncWiredToLedger()` so idle
    /// cached slabs are always unwired before live weights or arenas (`#554`, `#1056`).
    pub fn trimResidencyToLimit(self: *SlabPool, target_bytes: usize) void {
        _ = std.c.pthread_mutex_lock(&self.mu);
        defer _ = std.c.pthread_mutex_unlock(&self.mu);
        if (self.closed) return;
        self.trimIdleResidencyToTargetLocked(target_bytes);
    }

    /// Evict residency from idle pooled slabs to free headroom for an upcoming `extra_bytes`
    /// residency registration (`#554`, e.g., weight registration under `wired_limit`).
    pub fn trimResidencyFor(self: *SlabPool, extra_bytes: usize) void {
        _ = std.c.pthread_mutex_lock(&self.mu);
        defer _ = std.c.pthread_mutex_unlock(&self.mu);
        if (self.closed) return;
        self.trimIdleResidencyForLocked(extra_bytes);
    }

    pub fn pooledBytes(self: *SlabPool) usize {
        _ = std.c.pthread_mutex_lock(&self.mu);
        defer _ = std.c.pthread_mutex_unlock(&self.mu);
        return self.live_pooled_bytes;
    }

    pub fn backpressureWaitCount(self: *SlabPool) u64 {
        _ = std.c.pthread_mutex_lock(&self.mu);
        defer _ = std.c.pthread_mutex_unlock(&self.mu);
        return self.backpressure_wait_count;
    }

    pub fn cacheLimit(self: *SlabPool) usize {
        _ = std.c.pthread_mutex_lock(&self.mu);
        defer _ = std.c.pthread_mutex_unlock(&self.mu);
        return self.max_pool_bytes;
    }

    pub const WarmStats = struct {
        bytes: usize = 0,
        slabs: usize = 0,
    };

    /// Pre-allocate, page-fault (1 byte per `Device.pageSize()` page, falling back to
    /// `WARM_PAGE_STRIDE`), and register residency for `specs` up to `budget_bytes` (also bounded
    /// by `self.max_pool_bytes`). Returns total bytes added.
    /// Commits Metal residency at most once before returning (including on partial-success exits).
    pub fn warmSpecs(self: *SlabPool, specs: []const WarmSpecImpl, budget_bytes: usize) usize {
        return self.warmSpecsImpl(specs, budget_bytes, false).bytes;
    }

    /// Top up each size class in `specs` ONLY by the deficit above slabs already cached in
    /// `self.buckets[cidx]` (avoiding duplicate allocations when earlier boot prewarms already
    /// populated large slabs). Returns `{ bytes, slabs }` actually added.
    pub fn topUpSpecs(self: *SlabPool, specs: []const WarmSpecImpl, budget_bytes: usize) WarmStats {
        return self.warmSpecsImpl(specs, budget_bytes, true);
    }

    fn warmSpecsImpl(self: *SlabPool, specs: []const WarmSpecImpl, budget_bytes: usize, deficit_only: bool) WarmStats {
        if (budget_bytes == 0 or specs.len == 0) return .{};

        _ = std.c.pthread_mutex_lock(&self.mu);
        defer _ = std.c.pthread_mutex_unlock(&self.mu);

        const cap = @min(budget_bytes, self.max_pool_bytes);
        if (cap == 0 or self.live_pooled_bytes >= self.max_pool_bytes) return .{};

        var warmed: usize = 0;
        var warmed_slabs: usize = 0;
        var residency_dirty = false;
        defer if (residency_dirty) {
            self.alloc_hold_ctx.commitResident();
        };

        var existing_avail: [NUM_CLASSES]usize = @splat(0);
        if (deficit_only) {
            for (0..NUM_CLASSES) |ci| {
                existing_avail[ci] = self.buckets[ci].items.len;
            }
        }

        outer: for (specs) |spec| {
            if (spec.bytes == 0 or spec.count == 0) continue;
            const cidx = sizeClassFor(spec.bytes) orelse continue;
            const slab_bytes = CLASS_SIZES[cidx];
            const covered = if (deficit_only) @min(spec.count, existing_avail[cidx]) else 0;
            if (deficit_only) existing_avail[cidx] -= covered;
            const need_count = spec.count - covered;
            if (need_count == 0) continue;

            var i: usize = 0;
            while (i < need_count) : (i += 1) {
                if (slab_bytes > cap - warmed) break;
                if (self.live_pooled_bytes > self.max_pool_bytes or
                    slab_bytes > self.max_pool_bytes - self.live_pooled_bytes)
                {
                    break;
                }

                self.buckets[cidx].ensureUnusedCapacity(self.allocator, 1) catch break :outer;

                var buf = if (self.dev.info.backend == .cuda)
                    buffer.Buffer.allocDomainWithHoldContext(self.dev, slab_bytes, .unified_shared, self.alloc_hold_ctx) catch break :outer
                else
                    buffer.Buffer.allocWithHoldContext(self.dev, slab_bytes, self.alloc_hold_ctx) catch break :outer;
                const actual_bytes = buf.len;
                if (actual_bytes > cap - warmed or
                    actual_bytes > self.max_pool_bytes - self.live_pooled_bytes)
                {
                    buf.deinit();
                    break;
                }

                touchBufferPages(buf, self.dev.pageSize() catch WARM_PAGE_STRIDE);

                if (self.tryRegisterSlabResidencyLocked(&buf)) {
                    residency_dirty = true;
                }

                self.lru_counter += 1;
                self.buckets[cidx].appendAssumeCapacity(.{
                    .buf = buf,
                    .capacity = actual_bytes,
                    .lru_seq = self.lru_counter,
                });

                self.live_pooled_bytes += actual_bytes;
                warmed += actual_bytes;
                warmed_slabs += 1;
            }
        }

        return .{ .bytes = warmed, .slabs = warmed_slabs };
    }

    /// Pre-warm the pool with the balanced default slab ladder (`64 KiB .. 64 MiB`) up to
    /// `budget_bytes`. Returns total bytes added to the pool.
    pub fn warmBufferPool(self: *SlabPool, budget_bytes: usize) usize {
        return self.warmSpecs(&DEFAULT_WARM_SPECS, budget_bytes);
    }

    fn insertWideIdleSortedLocked(self: *SlabPool, ent: BucketEntry) !void {
        var idx: usize = 0;
        while (idx < self.wide_idle.items.len and self.wide_idle.items[idx].capacity < ent.capacity) : (idx += 1) {}
        try self.wide_idle.insert(self.allocator, idx, ent);
    }

    fn wideReserveDisarmLocked(self: *SlabPool) usize {
        const prev_idle_bytes = self.wide_idle_bytes;
        self.wide_generation +%= 1;
        if (self.wide_generation == 0) self.wide_generation = 1;
        for (self.wide_idle.items) |*ent| {
            self.releaseSlabLocked(&ent.buf);
        }
        self.wide_idle.clearRetainingCapacity();
        self.wide_floor = 0;
        self.wide_total_buffers = 0;
        self.wide_total_bytes = 0;
        self.wide_idle_bytes = 0;
        self.wide_hits = 0;
        self.wide_misses = 0;
        self.wide_missed_bytes = 0;
        return prev_idle_bytes;
    }

    /// Arm or disarm the dedicated wide-buffer reserve (`qsWideReserve`).
    /// Disarms any existing reserve first; when `min_bytes == 0` or `sizes.len == 0`, leaves disarmed.
    /// Pre-faults every `Device.pageSize()` VM page (`WARM_PAGE_STRIDE` fallback) and registers
    /// residency with a single commit.
    pub fn wideReserveSet(self: *SlabPool, min_bytes: usize, sizes: []const usize) WideReserveArmResult {
        _ = std.c.pthread_mutex_lock(&self.mu);
        defer _ = std.c.pthread_mutex_unlock(&self.mu);

        if (self.closed) return .{ .rc = -1, .freed_bytes = 0, .armed_bytes = 0 };
        const freed_bytes = self.wideReserveDisarmLocked();
        if (min_bytes == 0 or sizes.len == 0) {
            return .{ .rc = 0, .freed_bytes = freed_bytes, .armed_bytes = 0 };
        }

        self.wide_idle.ensureTotalCapacity(self.allocator, sizes.len) catch {
            return .{ .rc = -1, .freed_bytes = freed_bytes, .armed_bytes = 0 };
        };

        self.wide_floor = min_bytes;
        var rc: c_int = 0;
        var residency_dirty = false;
        defer if (residency_dirty) {
            self.alloc_hold_ctx.commitResident();
        };

        for (sizes) |sz| {
            if (sz == 0) continue;
            var buf = if (self.dev.info.backend == .cuda)
                buffer.Buffer.allocDomainWithHoldContext(self.dev, sz, .unified_shared, self.alloc_hold_ctx) catch {
                    rc = -1;
                    continue;
                }
            else
                buffer.Buffer.allocWithHoldContext(self.dev, sz, self.alloc_hold_ctx) catch {
                    rc = -1;
                    continue;
                };
            touchBufferPages(buf, self.dev.pageSize() catch WARM_PAGE_STRIDE);
            if (self.tryRegisterSlabResidencyLocked(&buf)) {
                residency_dirty = true;
            }
            self.lru_counter += 1;
            self.insertWideIdleSortedLocked(.{
                .buf = buf,
                .capacity = buf.len,
                .lru_seq = self.lru_counter,
            }) catch {
                self.releaseSlabLocked(&buf);
                rc = -1;
                continue;
            };
            self.wide_total_buffers += 1;
            self.wide_total_bytes += buf.len;
            self.wide_idle_bytes += buf.len;
        }

        if (self.wide_total_buffers == 0) {
            self.wide_floor = 0;
        }
        return .{ .rc = rc, .freed_bytes = freed_bytes, .armed_bytes = self.wide_total_bytes };
    }

    pub fn wideReserveStats(self: *SlabPool) WideReserveStats {
        _ = std.c.pthread_mutex_lock(&self.mu);
        defer _ = std.c.pthread_mutex_unlock(&self.mu);
        return .{
            .floor = self.wide_floor,
            .buffers = self.wide_total_buffers,
            .bytes = self.wide_total_bytes,
            .idle = self.wide_idle_bytes,
            .hits = self.wide_hits,
            .misses = self.wide_misses,
            .missed_bytes = self.wide_missed_bytes,
        };
    }

    fn tryAcquireWideLocked(
        self: *SlabPool,
        min_bytes: usize,
        mode: AcquireMode,
        is_faulted: bool,
    ) ?PooledBuf {
        const items = self.wide_idle.items;
        if (items.len == 0) return null;

        // First pass: smallest fitting reusable buffer that is NOT bound in an open CB.
        var fallback_idx: ?usize = null;
        for (items, 0..) |ent, idx| {
            if (ent.capacity < min_bytes) continue;
            if (!isSlabReusable(&ent.buf, mode, is_faulted)) continue;
            if (fallback_idx == null) fallback_idx = idx;
            if (mode == .idle or hasZeroOpenHolds(&ent.buf)) {
                var picked = self.wide_idle.orderedRemove(idx);
                self.wide_idle_bytes -|= picked.capacity;
                self.wide_hits += 1;
                if (!picked.buf.isWired()) _ = picked.buf.wire();
                return .{
                    .buf = picked.buf,
                    .class_idx = UNPOOLED_CLASS,
                    .capacity = picked.capacity,
                    .from_pool = true,
                    .wide_gen = self.wide_generation,
                };
            }
        }
        if (fallback_idx) |idx| {
            var picked = self.wide_idle.orderedRemove(idx);
            self.wide_idle_bytes -|= picked.capacity;
            self.wide_hits += 1;
            if (!picked.buf.isWired()) _ = picked.buf.wire();
            return .{
                .buf = picked.buf,
                .class_idx = UNPOOLED_CLASS,
                .capacity = picked.capacity,
                .from_pool = true,
                .wide_gen = self.wide_generation,
            };
        }
        return null;
    }

    inline fn hugeEvictThresholdLocked(self: *const SlabPool) usize {
        const DEFAULT_HUGE_EVICT_MIN_BYTES: usize = 64 * 1024 * 1024;
        return if (self.slc_exclusive_bytes > 0) self.slc_exclusive_bytes else DEFAULT_HUGE_EVICT_MIN_BYTES;
    }

    fn canEverFitUnreservedWired(hc: *const hold.HoldContext, extra_bytes: usize) bool {
        return @as(u64, @intCast(extra_bytes)) <= hc.wiredUnreservedCap();
    }

    fn idleWiredBytesLocked(self: *const SlabPool) u64 {
        var total: u64 = 0;
        for (self.wide_idle.items) |ent| {
            if (ent.buf.isWired() and isSlabSoleIdleForFree(&ent.buf)) {
                total +|= @intCast(ent.buf.len);
            }
        }
        for (self.exact_idle.items) |ent| {
            if (ent.buf.isWired() and isSlabSoleIdleForFree(&ent.buf)) {
                total +|= @intCast(ent.buf.len);
            }
        }
        for (&self.buckets) |*bucket| {
            for (bucket.items) |ent| {
                if (ent.buf.isWired() and isSlabSoleIdleForFree(&ent.buf)) {
                    total +|= @intCast(ent.buf.len);
                }
            }
        }
        return total;
    }

    fn canFitResidencyAfterIdleTrimLocked(self: *const SlabPool, extra_bytes: usize, reserved_backed: bool) bool {
        const hc = self.alloc_hold_ctx;
        const extra_u64: u64 = @intCast(extra_bytes);
        if (!reserved_backed and !canEverFitUnreservedWired(hc, extra_bytes)) return false;
        const base_headroom = if (reserved_backed) hc.wiredLimitHeadroom() else hc.wiredHeadroom();
        return extra_u64 <= (base_headroom +| self.idleWiredBytesLocked());
    }

    fn tryRegisterSlabResidency(self: *SlabPool, buf: *buffer.Buffer) bool {
        if (buf.wire()) return true;
        if (!self.queue.supportsResidency() or buf.len == 0) return false;
        const reserved_backed = buf.hasReservedBacking();
        if (!reserved_backed and !canEverFitUnreservedWired(self.alloc_hold_ctx, buf.len)) return false;
        _ = std.c.pthread_mutex_lock(&self.mu);
        defer _ = std.c.pthread_mutex_unlock(&self.mu);
        if (self.closed) return false;
        if (!self.canFitResidencyAfterIdleTrimLocked(buf.len, reserved_backed)) return false;
        self.trimIdleResidencyForBufLocked(buf.len, reserved_backed);
        return buf.wire();
    }

    fn tryRegisterSlabResidencyLocked(self: *SlabPool, buf: *buffer.Buffer) bool {
        if (buf.wire()) return true;
        if (!self.queue.supportsResidency() or buf.len == 0) return false;
        const reserved_backed = buf.hasReservedBacking();
        if (!self.canFitResidencyAfterIdleTrimLocked(buf.len, reserved_backed)) return false;
        self.trimIdleResidencyForBufLocked(buf.len, reserved_backed);
        return buf.wire();
    }

    /// Evict one idle pooled slab's residency (never freeing the buffer or touching busy slabs)
    /// in exact-first, then huge-first (`wide_idle` and `>= slc_exclusive_bytes` buckets),
    /// oldest-LRU order.
    fn evictOneIdleResidencyLocked(self: *SlabPool, huge_evict_min: usize) bool {
        var best_exact_idx: ?usize = null;
        var best_exact_lru: u64 = std.math.maxInt(u64);
        for (self.exact_idle.items, 0..) |ent, idx| {
            if (!ent.buf.isWired()) continue;
            if (!isSlabSoleIdleForFree(&ent.buf)) continue;
            if (ent.lru_seq < best_exact_lru) {
                best_exact_lru = ent.lru_seq;
                best_exact_idx = idx;
            }
        }
        if (best_exact_idx) |idx| {
            return self.exact_idle.items[idx].buf.evict().was_wired;
        }

        var best_huge_is_wide = false;
        var best_huge_class: ?usize = null;
        var best_huge_idx: usize = 0;
        var best_huge_lru: u64 = std.math.maxInt(u64);

        var best_any_class: ?usize = null;
        var best_any_idx: usize = 0;
        var best_any_lru: u64 = std.math.maxInt(u64);

        // Scan `wide_idle` first (all wide-reserve slabs are huge) alongside huge buckets.
        for (self.wide_idle.items, 0..) |ent, idx| {
            if (!ent.buf.isWired()) continue;
            if (!isSlabSoleIdleForFree(&ent.buf)) continue;
            if (ent.lru_seq < best_huge_lru) {
                best_huge_lru = ent.lru_seq;
                best_huge_is_wide = true;
                best_huge_class = 0;
                best_huge_idx = idx;
            }
        }

        for (&self.buckets, 0..) |*bucket, cidx| {
            const is_huge = CLASS_SIZES[cidx] >= huge_evict_min;
            for (bucket.items, 0..) |ent, idx| {
                if (!ent.buf.isWired()) continue;
                if (!isSlabSoleIdleForFree(&ent.buf)) continue;
                if (is_huge) {
                    if (ent.lru_seq < best_huge_lru) {
                        best_huge_lru = ent.lru_seq;
                        best_huge_is_wide = false;
                        best_huge_class = cidx;
                        best_huge_idx = idx;
                    }
                } else if (best_huge_class == null) {
                    if (ent.lru_seq < best_any_lru) {
                        best_any_lru = ent.lru_seq;
                        best_any_class = cidx;
                        best_any_idx = idx;
                    }
                }
            }
        }

        if (best_huge_is_wide) {
            return self.wide_idle.items[best_huge_idx].buf.evict().was_wired;
        }
        const cidx = best_huge_class orelse (best_any_class orelse return false);
        const victim_idx = if (best_huge_class != null) best_huge_idx else best_any_idx;
        return self.buckets[cidx].items[victim_idx].buf.evict().was_wired;
    }

    /// Evict residency (never freeing buffers or touching busy slabs) from idle pooled slabs in
    /// huge-first (`wide_idle` and `>= slc_exclusive_bytes` buckets), oldest-LRU order until
    /// headroom reaches `extra_bytes` (or no idle resident slabs remain).
    fn trimIdleResidencyForLocked(self: *SlabPool, extra_bytes: usize) void {
        if (!self.canFitResidencyAfterIdleTrimLocked(extra_bytes, true)) return;
        self.trimIdleResidencyForBufLocked(extra_bytes, true);
    }

    fn trimIdleResidencyForBufLocked(self: *SlabPool, extra_bytes: usize, reserved_backed: bool) void {
        const hc = self.alloc_hold_ctx;
        if (!hc.hasOwnerResidency()) return;
        const extra_u64: u64 = @intCast(extra_bytes);
        const huge_evict_min = self.hugeEvictThresholdLocked();
        while ((if (reserved_backed) hc.wiredLimitHeadroom() else hc.wiredHeadroom()) < extra_u64) {
            if (!self.evictOneIdleResidencyLocked(huge_evict_min)) break;
        }
    }

    fn trimIdleResidencyToTargetLocked(self: *SlabPool, target: usize) void {
        const hc = self.alloc_hold_ctx;
        if (!hc.hasOwnerResidency()) return;
        const target_u64: u64 = @intCast(target);
        const huge_evict_min = self.hugeEvictThresholdLocked();
        while (hc.wiredBytes() > target_u64) {
            if (!self.evictOneIdleResidencyLocked(huge_evict_min)) break;
        }
    }

    /// Owner-teardown slab drain (OG-2 / `#1121` P3): evicts + commits residency via the single
    /// `Buffer.evictAtOwnerTeardown()` helper strictly BEFORE `buf.deinit()` (preserving
    /// Metal's commit-before-release invariant both before and after `HoldContext.closeOwner()`).
    /// Busy slabs defer cleanup to `GpuHold.drop` (Rule 5).
    fn deinitBucketSlabLocked(_: *SlabPool, buf: *buffer.Buffer) void {
        if (isSlabSoleIdleForFree(buf)) {
            buf.evictAtOwnerTeardown();
            buf.deinit();
        } else {
            if (buf.ownerHold()) |h| {
                h.counted.store(true, .release);
                h.ctx.addInflightDeadBytes(buf.len);
            }
            buf.deinit();
        }
    }

    /// Single owner of MemPool slab release/eviction (Residency rev 3.0 Rule 5/5a):
    /// sole-idle slabs drop their sole ref via `buf.deinit()` (`GpuHold.drop` evicts residency
    /// inside `withOwner` and releases the buffer); busy slabs mark `Hold.counted` + add
    /// `inflight_dead_bytes` before `buf.deinit()`, deferring residency eviction + release to
    /// `GpuHold.drop`.
    fn releaseSlabLocked(_: *SlabPool, buf: *buffer.Buffer) void {
        if (isSlabSoleIdleForFree(buf)) {
            buf.deinit();
        } else {
            if (buf.ownerHold()) |h| {
                h.counted.store(true, .release);
                h.ctx.addInflightDeadBytes(buf.len);
            }
            buf.deinit();
        }
    }

    /// Evict one pooled slab from `self.buckets` in huge-first, oldest-LRU order.
    fn evictOneBucketSlabLocked(self: *SlabPool, huge_evict_min: usize) bool {
        var best_huge_class: ?usize = null;
        var best_huge_idx: usize = 0;
        var best_huge_lru: u64 = std.math.maxInt(u64);

        var best_any_class: ?usize = null;
        var best_any_idx: usize = 0;
        var best_any_lru: u64 = std.math.maxInt(u64);

        for (&self.buckets, 0..) |*bucket, cidx| {
            const is_huge = CLASS_SIZES[cidx] >= huge_evict_min;
            for (bucket.items, 0..) |ent, idx| {
                if (is_huge) {
                    if (ent.lru_seq < best_huge_lru) {
                        best_huge_lru = ent.lru_seq;
                        best_huge_class = cidx;
                        best_huge_idx = idx;
                    }
                } else if (best_huge_class == null) {
                    if (ent.lru_seq < best_any_lru) {
                        best_any_lru = ent.lru_seq;
                        best_any_class = cidx;
                        best_any_idx = idx;
                    }
                }
            }
        }

        const cidx = best_huge_class orelse (best_any_class orelse return false);
        const victim_idx = if (best_huge_class != null) best_huge_idx else best_any_idx;
        var ent = self.buckets[cidx].swapRemove(victim_idx);
        self.live_pooled_bytes -= ent.capacity;
        self.releaseSlabLocked(&ent.buf);
        return true;
    }

    /// Evict pooled slabs (exact-reuse list first, then huge-first oldest-LRU size-class buckets)
    /// until `allocHeadroom() >= need_bytes` or no pooled slabs remain (`#1028`, `#1514`).
    fn evictForAllocHeadroomLocked(self: *SlabPool, need_bytes: u64) void {
        const hc = self.alloc_hold_ctx;
        const huge_evict_min = self.hugeEvictThresholdLocked();
        while (hc.allocHeadroom() < need_bytes) {
            if (self.evictOneExactSlabLocked()) continue;
            if (!self.evictOneBucketSlabLocked(huge_evict_min)) break;
        }
    }

    /// Drain all pooled slabs across the exact-reuse list and every size-class bucket
    /// (used on `#1028` OOM retry).
    fn evictAllIdleLocked(self: *SlabPool) void {
        self.drainExactIdleLocked();
        for (&self.buckets) |*bucket| {
            while (bucket.pop()) |ent_val| {
                var ent = ent_val;
                self.live_pooled_bytes -= ent.capacity;
                self.releaseSlabLocked(&ent.buf);
            }
        }
    }

    /// Evict slabs until `live_pooled_bytes <= target_bytes`.
    /// Evicts parked exact-reuse buffers first (oldest-LRU), then huge size-class slabs
    /// (`>= 64 MiB`), then smaller size-class slabs so boot-prewarmed / hot decode slabs
    /// are never displaced while parked exact buffers or dead huge slabs occupy the budget.
    fn evictToLimitLocked(self: *SlabPool, target_bytes: usize) void {
        const huge_evict_min = self.hugeEvictThresholdLocked();
        while (self.live_pooled_bytes > target_bytes) {
            if (self.evictOneExactSlabLocked()) continue;
            if (!self.evictOneBucketSlabLocked(huge_evict_min)) break;
        }
    }
};
