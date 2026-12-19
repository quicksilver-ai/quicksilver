//! Hold-Gated Size-Class `MTLBuffer` Slab Pool (`SlabPool`).
//!
//! Thread-safe slab allocator backed directly by Quicksilver `Buffer`.
//!
//! - Size classes: power-of-2 + half-step (`1.0x`, `1.5x`) from 4 KiB up to 1 GiB (37 classes).
//! - Buffers `> 1 GiB` bypass pooling and are freed directly once dropped.
//! - Every slab returned via `release` has already had all GPU command-buffer holds dropped
//!   by the completion handler (or after synchronous wait on backends without completion hooks),
//!   so every pooled slab is guaranteed GPU-idle across all streams.
//! - Newly allocated Metal buffers `<= 768 MiB` are registered with the queue's `MTLResidencySet`
//!   and evicted prior to release so zero-overhead residency tracking never leaks allocations.
//! - GPU acquires use barrier-aware FIFO selection (`acquireForGpuAvoiding`) to avoid handing
//!   out slabs still referenced in an open `MTLDispatchTypeConcurrent` encoder's `dirty_writes`
//!   or `recent_reads` sets.

const std = @import("std");
const types = @import("types.zig");
const device = @import("device.zig");
const buffer = @import("buffer.zig");
const hold = @import("lifecycle/hold.zig");
const mem_diag = @import("mem_diag.zig");

pub const MIN_CLASS_SHIFT: u6 = 12; // 4 KiB
pub const MAX_CLASS_SHIFT: u6 = 30; // 1 GiB (covers S=18K..1M QSA/prefill slabs; >1 GiB exact unpooled)
pub const MIN_CLASS_BYTES: usize = @as(usize, 1) << MIN_CLASS_SHIFT;
pub const MAX_POOLED_BYTES: usize = @as(usize, 1) << MAX_CLASS_SHIFT;
pub const RESIDENCY_MAX_BYTES: usize = 768 * 1024 * 1024; // 768 MiB (keeps 18K prefill slabs resident)
pub const HAZARD_FRESH_MAX_BYTES: usize = 16 * 1024 * 1024; // 16 MiB cap for barrier-avoidance fresh alloc
pub const HAZARD_FRESH_MAX_BUCKET_LEN: usize = 8; // max pooled slabs/class before oldest-FIFO fallback
pub const DEFAULT_MAX_POOL_BYTES: usize = 16 * 1024 * 1024 * 1024; // 16 GiB (preserves 512K/1M prefill/decode slab reuse; evicted slabs purge immediately)
pub const UNPOOLED_TRIM_FLOOR_BYTES: usize = 4 * 1024 * 1024 * 1024; // 4 GiB hot transient floor preserved when trimming for >1 GiB allocs
pub const BACKPRESSURE_MIN_ALLOC_BYTES: usize = 16 * 1024 * 1024; // Only apply GPU backpressure on >=16 MiB misses
pub const MAX_BACKPRESSURE_WAITS: usize = 8; // Upper bound on backpressure waits per miss
pub const DEFAULT_WARM_POOL_BYTES: usize = 64 * 1024 * 1024; // 64 MiB default startup warmbuffer budget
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
pub const MAX_STREAMS: usize = 1;
pub const EpochVec = [MAX_STREAMS]u64;
pub const ZERO_EPOCHS: EpochVec = @splat(0);

/// 19 powers of two (4 KiB .. 1 GiB) + 18 half-steps (6 KiB .. 768 MiB) = 37 classes.
/// Low-fragmentation half-step ladder maximizes FIFO GPU-timeline reuse across async prefill chunks.
pub const NUM_CLASSES: usize = (@as(usize, MAX_CLASS_SHIFT - MIN_CLASS_SHIFT) * 2) + 1;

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
};

const BucketEntry = struct {
    buf: buffer.Buffer,
    capacity: usize,
    lru_seq: u64,
};

/// The pool cap from `QUICKSILVER_POOL_MAX_MB`, if set and valid.
pub fn maxPoolBytesOverride() ?usize {
    const env_p = std.c.getenv("QUICKSILVER_POOL_MAX_MB") orelse return null;
    const span = std.mem.trim(u8, std.mem.span(env_p), " \t\r\n");
    const mb = std.fmt.parseInt(usize, span, 10) catch return null;
    return std.math.mul(usize, mb, 1024 * 1024) catch std.math.maxInt(usize);
}

fn resolveDefaultMaxPoolBytes() usize {
    return maxPoolBytesOverride() orelse DEFAULT_MAX_POOL_BYTES;
}

/// Pure testable parser for `QUICKSILVER_WARM_POOL_MB`.
/// - `null`, empty, or invalid string -> `DEFAULT_WARM_POOL_BYTES` (64 MiB).
/// - `"0"` -> `0` (disables automatic startup warmbuffer).
/// - Valid non-negative integer MiB -> saturating `mb * 1 MiB`.
pub fn parseWarmPoolEnv(raw_opt: ?[]const u8) usize {
    const raw = raw_opt orelse return DEFAULT_WARM_POOL_BYTES;
    const span = std.mem.trim(u8, raw, " \t\r\n");
    if (span.len == 0) return DEFAULT_WARM_POOL_BYTES;
    const mb = std.fmt.parseInt(usize, span, 10) catch |err| switch (err) {
        error.Overflow => {
            for (span) |c| {
                if (c < '0' or c > '9') return DEFAULT_WARM_POOL_BYTES;
            }
            return std.math.maxInt(usize);
        },
        else => return DEFAULT_WARM_POOL_BYTES,
    };
    return std.math.mul(usize, mb, 1024 * 1024) catch std.math.maxInt(usize);
}

/// Read `QUICKSILVER_WARM_POOL_MB` from the environment and return the warmbuffer byte budget.
pub fn resolveDefaultWarmPoolBytes() usize {
    const env_p = std.c.getenv("QUICKSILVER_WARM_POOL_MB") orelse return DEFAULT_WARM_POOL_BYTES;
    return parseWarmPoolEnv(std.mem.span(env_p));
}

/// Fault every 16 KiB VM page of a host-visible unified-memory buffer so request #1 hits zero
/// macOS zero-fill page faults.
fn touchBufferPages(buf: buffer.Buffer) void {
    const ptr = buf.ptr orelse return;
    if (buf.len == 0) return;
    var off: usize = 0;
    while (off < buf.len) : (off += WARM_PAGE_STRIDE) {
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
    event: device.Event,
    hold_ctx: ?*hold.HoldContext = null,
    active_bytes_ptr: ?*const std.atomic.Value(usize) = null,
    memory_limit_ptr: ?*const std.atomic.Value(usize) = null,
    flush_ctx: ?*anyopaque = null,
    flush_fn: ?BackpressureFlushFn = null,
    mu: std.c.pthread_mutex_t = std.c.PTHREAD_MUTEX_INITIALIZER,
    max_pool_bytes: usize = DEFAULT_MAX_POOL_BYTES,
    live_pooled_bytes: usize = 0,
    backpressure_wait_count: u64 = 0,
    lru_counter: u64 = 0,
    buckets: [NUM_CLASSES]std.ArrayListUnmanaged(BucketEntry) = @splat(.empty),

    pub fn init(allocator: std.mem.Allocator, dev: device.Device, queue: device.Stream) types.Error!SlabPool {
        mem_diag.registerExitDump();
        const ev = try dev.createEvent();
        return .{
            .allocator = allocator,
            .dev = dev,
            .queue = queue,
            .event = ev,
            .max_pool_bytes = resolveDefaultMaxPoolBytes(),
        };
    }

    /// Configure hold-based GPU memory backpressure for large cache misses.
    /// When `active_bytes + miss_bytes > memory_limit` and command buffers are in flight (or
    /// flushed via `flush_fn`), `acquire*` waits on `hold_ctx.waitForDropAfter` for a completion
    /// handler to drop its holds and return slabs to the pool before allocating fresh memory.
    pub fn setBackpressure(
        self: *SlabPool,
        hold_ctx: ?*hold.HoldContext,
        active_bytes_ptr: ?*const std.atomic.Value(usize),
        memory_limit_ptr: ?*const std.atomic.Value(usize),
        flush_ctx: ?*anyopaque,
        flush_fn: ?BackpressureFlushFn,
    ) void {
        _ = std.c.pthread_mutex_lock(&self.mu);
        defer _ = std.c.pthread_mutex_unlock(&self.mu);
        self.hold_ctx = hold_ctx;
        self.active_bytes_ptr = active_bytes_ptr;
        self.memory_limit_ptr = memory_limit_ptr;
        self.flush_ctx = flush_ctx;
        self.flush_fn = flush_fn;
    }

    pub fn deinit(self: *SlabPool) void {
        if (self.hold_ctx) |hc| {
            std.debug.assert(hc.inflightHandlers() == 0);
        }
        _ = std.c.pthread_mutex_lock(&self.mu);
        var batch: [64]buffer.Buffer = undefined;
        var purge_ok: [64]bool = undefined;
        var batch_len: usize = 0;
        var evicted_residency = false;

        for (&self.buckets) |*bucket| {
            for (bucket.items) |*ent| {
                if (self.shouldRegisterResidency(ent.buf.len)) {
                    self.queue.evictBufferResident(ent.buf.raw);
                    evicted_residency = true;
                }
                batch[batch_len] = ent.buf;
                purge_ok[batch_len] = self.dev.supportsBufferPurge();
                batch_len += 1;
                if (batch_len == batch.len) {
                    self.flushReleaseBatchLocked(batch[0..batch_len], purge_ok[0..batch_len], &evicted_residency);
                    batch_len = 0;
                }
            }
            bucket.deinit(self.allocator);
        }
        if (batch_len > 0 or evicted_residency) {
            self.flushReleaseBatchLocked(batch[0..batch_len], purge_ok[0..batch_len], &evicted_residency);
        }
        self.live_pooled_bytes = 0;
        self.event.deinit();
        _ = std.c.pthread_mutex_unlock(&self.mu);
        _ = std.c.pthread_mutex_destroy(&self.mu);
    }

    /// Acquire a GPU-idle buffer for CPU host writes (LIFO reuse).
    pub fn acquire(self: *SlabPool, min_bytes: usize) types.Error!PooledBuf {
        return self.acquireImpl(min_bytes, false, &.{}, &.{});
    }

    /// Acquire a GPU-idle buffer for GPU-written dispatches (FIFO reuse).
    pub fn acquireForGpu(self: *SlabPool, min_bytes: usize) types.Error!PooledBuf {
        return self.acquireImpl(min_bytes, true, &.{}, &.{});
    }

    /// Barrier-aware FIFO GPU acquire for `MTLDispatchTypeConcurrent` encoders.
    pub fn acquireForGpuAvoiding(
        self: *SlabPool,
        min_bytes: usize,
        avoid_a: []const *anyopaque,
        avoid_b: []const *anyopaque,
    ) types.Error!PooledBuf {
        return self.acquireImpl(min_bytes, true, avoid_a, avoid_b);
    }

    inline fn isAvoided(raw: *anyopaque, avoid_a: []const *anyopaque, avoid_b: []const *anyopaque) bool {
        for (avoid_a) |p| {
            if (p == raw) return true;
        }
        for (avoid_b) |p| {
            if (p == raw) return true;
        }
        return false;
    }

    fn tryPopFromBucketLocked(
        self: *SlabPool,
        cidx: u8,
        same_serial_gpu_only: bool,
        avoid_a: []const *anyopaque,
        avoid_b: []const *anyopaque,
    ) ?PooledBuf {
        const bucket = &self.buckets[cidx];
        if (bucket.items.len == 0) return null;

        if (!same_serial_gpu_only) {
            const ent = bucket.pop().?;
            self.live_pooled_bytes -= ent.capacity;
            return .{
                .buf = ent.buf,
                .class_idx = cidx,
                .capacity = ent.capacity,
                .from_pool = true,
            };
        }

        const has_avoid = (avoid_a.len > 0 or avoid_b.len > 0);
        if (!has_avoid) {
            const ent = bucket.orderedRemove(0);
            self.live_pooled_bytes -= ent.capacity;
            return .{
                .buf = ent.buf,
                .class_idx = cidx,
                .capacity = ent.capacity,
                .from_pool = true,
            };
        }

        for (bucket.items, 0..) |ent, idx| {
            if (!isAvoided(ent.buf.raw, avoid_a, avoid_b)) {
                const picked = bucket.orderedRemove(idx);
                self.live_pooled_bytes -= picked.capacity;
                return .{
                    .buf = picked.buf,
                    .class_idx = cidx,
                    .capacity = picked.capacity,
                    .from_pool = true,
                };
            }
        }

        const class_bytes = CLASS_SIZES[cidx];
        const has_headroom = self.live_pooled_bytes <= self.max_pool_bytes and
            (self.max_pool_bytes - self.live_pooled_bytes) >= class_bytes;
        const alloc_fresh = class_bytes <= HAZARD_FRESH_MAX_BYTES and
            bucket.items.len < HAZARD_FRESH_MAX_BUCKET_LEN and
            has_headroom;
        if (!alloc_fresh) {
            const fallback = bucket.orderedRemove(0);
            self.live_pooled_bytes -= fallback.capacity;
            return .{
                .buf = fallback.buf,
                .class_idx = cidx,
                .capacity = fallback.capacity,
                .from_pool = true,
            };
        }
        return null;
    }

    inline fn overMemoryPressureLocked(self: *const SlabPool, miss_bytes: usize) bool {
        const ab = self.active_bytes_ptr orelse return false;
        const ml = self.memory_limit_ptr orelse return false;
        const limit = ml.load(.acquire);
        if (limit == 0) return false;
        return (ab.load(.monotonic) +| miss_bytes) > limit;
    }

    fn acquireImpl(
        self: *SlabPool,
        min_bytes: usize,
        same_serial_gpu_only: bool,
        avoid_a: []const *anyopaque,
        avoid_b: []const *anyopaque,
    ) types.Error!PooledBuf {
        const class_opt = sizeClassFor(min_bytes);

        {
            _ = std.c.pthread_mutex_lock(&self.mu);
            defer _ = std.c.pthread_mutex_unlock(&self.mu);

            if (class_opt) |cidx| {
                if (self.tryPopFromBucketLocked(cidx, same_serial_gpu_only, avoid_a, avoid_b)) |hit| {
                    mem_diag.notePoolHit(hit.class_idx, hit.capacity, same_serial_gpu_only, self.live_pooled_bytes);
                    return hit;
                }
            }

            // Cache miss: trim idle entries if adding this class would exceed max_pool_bytes,
            // or for huge unpooled (>1 GiB) allocations trim idle slabs above the 4 GiB hot floor.
            var target: usize = if (class_opt) |cidx|
                self.max_pool_bytes -| CLASS_SIZES[cidx]
            else
                @min(self.max_pool_bytes, UNPOOLED_TRIM_FLOOR_BYTES);

            if (self.live_pooled_bytes > target) {
                self.evictToLimitLocked(target);
            }

            // Deadlock-free GPU backpressure for large (>=16 MiB) misses when active GPU bytes
            // exceed the memory limit: flush any open eager CB once if nothing is in flight yet,
            // then wait for a completion handler to drop holds and return slabs to the pool.
            const miss_bytes = if (class_opt) |cidx| CLASS_SIZES[cidx] else min_bytes;
            if (miss_bytes >= BACKPRESSURE_MIN_ALLOC_BYTES and self.hold_ctx != null) {
                var flushed_once = false;
                var waits: usize = 0;
                while (waits < MAX_BACKPRESSURE_WAITS and self.overMemoryPressureLocked(miss_bytes)) {
                    const hc = self.hold_ctx orelse break;
                    if (hc.inflightHandlers() == 0) {
                        if (!flushed_once) {
                            if (self.flush_fn) |ffn| {
                                if (self.flush_ctx) |fctx| {
                                    flushed_once = true;
                                    _ = std.c.pthread_mutex_unlock(&self.mu);
                                    ffn(fctx);
                                    _ = std.c.pthread_mutex_lock(&self.mu);
                                    if (class_opt) |cidx| {
                                        if (self.tryPopFromBucketLocked(cidx, same_serial_gpu_only, avoid_a, avoid_b)) |hit| {
                                            mem_diag.notePoolHit(hit.class_idx, hit.capacity, same_serial_gpu_only, self.live_pooled_bytes);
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

                    waits += 1;
                    if (dropped) {
                        self.backpressure_wait_count += 1;
                        mem_diag.notePoolBackpressureWait();
                    }

                    target = if (class_opt) |cidx|
                        self.max_pool_bytes -| CLASS_SIZES[cidx]
                    else
                        @min(self.max_pool_bytes, UNPOOLED_TRIM_FLOOR_BYTES);

                    if (class_opt) |cidx| {
                        if (self.tryPopFromBucketLocked(cidx, same_serial_gpu_only, avoid_a, avoid_b)) |hit| {
                            mem_diag.notePoolHit(hit.class_idx, hit.capacity, same_serial_gpu_only, self.live_pooled_bytes);
                            return hit;
                        }
                    }
                    if (self.live_pooled_bytes > target) {
                        self.evictToLimitLocked(target);
                    }
                    if (!dropped) break;
                }
            }
        }

        const alloc_size = if (class_opt) |cidx| CLASS_SIZES[cidx] else min_bytes;
        // MLX array_data exposes a stable pointer after synchronization.
        // Keep ordinary discrete buffers device-local outside the slab pool.
        const buf = if (self.dev.info.backend == .cuda)
            try buffer.Buffer.allocDomain(self.dev, alloc_size, .unified_shared)
        else
            try buffer.Buffer.alloc(self.dev, alloc_size);
        if (self.shouldRegisterResidency(buf.len)) {
            // Mark residency dirty only — qs_cmdbuf_commit commits the MTLResidencySet
            // once per command buffer instead of issuing an IOGPU ioctl per alloc.
            self.queue.makeBufferResident(buf.raw);
        }
        const out_class = class_opt orelse UNPOOLED_CLASS;
        mem_diag.notePoolMiss(out_class, buf.len, same_serial_gpu_only);
        return .{
            .buf = buf,
            .class_idx = out_class,
            .capacity = buf.len,
            .from_pool = false,
        };
    }

    /// Return a GPU-idle buffer to the pool (or free immediately if unpoolable / over budget).
    /// Callers must only invoke `release` after all GPU command buffers referencing `pb`
    /// have dropped their holds.
    pub fn release(self: *SlabPool, pb: PooledBuf) void {
        var local_pb = pb;

        _ = std.c.pthread_mutex_lock(&self.mu);
        defer _ = std.c.pthread_mutex_unlock(&self.mu);

        const is_poolable = local_pb.class_idx < NUM_CLASSES and
            local_pb.capacity <= MAX_POOLED_BYTES and
            local_pb.capacity <= self.max_pool_bytes;

        if (!is_poolable) {
            mem_diag.notePoolReleaseFreed(local_pb.class_idx, local_pb.capacity);
            self.freeImmediateLocked(&local_pb.buf);
            return;
        }

        const target = self.max_pool_bytes - local_pb.capacity;
        if (self.live_pooled_bytes > target) {
            self.evictToLimitLocked(target);
        }

        if (self.live_pooled_bytes > target) {
            mem_diag.notePoolReleaseFreed(local_pb.class_idx, local_pb.capacity);
            self.freeImmediateLocked(&local_pb.buf);
            return;
        }

        self.lru_counter += 1;
        const entry: BucketEntry = .{
            .buf = local_pb.buf,
            .capacity = local_pb.capacity,
            .lru_seq = self.lru_counter,
        };
        self.buckets[local_pb.class_idx].append(self.allocator, entry) catch {
            mem_diag.notePoolReleaseFreed(local_pb.class_idx, local_pb.capacity);
            self.freeImmediateLocked(&local_pb.buf);
            return;
        };
        self.live_pooled_bytes += local_pb.capacity;
        mem_diag.notePoolReturnToBucket(local_pb.class_idx, local_pb.capacity, self.live_pooled_bytes);
    }

    /// Evict and free all idle buffers across every size-class bucket.
    pub fn clearCache(self: *SlabPool) void {
        _ = std.c.pthread_mutex_lock(&self.mu);
        defer _ = std.c.pthread_mutex_unlock(&self.mu);

        var batch: [64]buffer.Buffer = undefined;
        var purge_ok: [64]bool = undefined;
        var batch_len: usize = 0;
        var evicted_residency = false;
        for (&self.buckets, 0..) |*bucket, cidx| {
            while (bucket.pop()) |ent| {
                self.live_pooled_bytes -= ent.capacity;
                mem_diag.notePoolEvicted(@intCast(cidx), ent.capacity, self.live_pooled_bytes, false);
                if (self.shouldRegisterResidency(ent.buf.len)) {
                    self.queue.evictBufferResident(ent.buf.raw);
                    evicted_residency = true;
                }
                batch[batch_len] = ent.buf;
                purge_ok[batch_len] = self.dev.supportsBufferPurge();
                batch_len += 1;
                if (batch_len == batch.len) {
                    self.flushReleaseBatchLocked(batch[0..batch_len], purge_ok[0..batch_len], &evicted_residency);
                    batch_len = 0;
                }
            }
        }
        if (batch_len > 0 or evicted_residency) {
            self.flushReleaseBatchLocked(batch[0..batch_len], purge_ok[0..batch_len], &evicted_residency);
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

    /// Pre-allocate, page-fault (1 byte per 16 KiB page), and register residency for `specs`
    /// up to `budget_bytes` (also bounded by `self.max_pool_bytes`). Returns total bytes added.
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
            self.queue.commitResidency();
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

                var buf = buffer.Buffer.alloc(self.dev, slab_bytes) catch break :outer;
                const actual_bytes = buf.len;
                if (actual_bytes > cap - warmed or
                    actual_bytes > self.max_pool_bytes - self.live_pooled_bytes)
                {
                    buf.deinit();
                    break;
                }

                touchBufferPages(buf);

                if (self.shouldRegisterResidency(buf.len)) {
                    self.queue.makeBufferResident(buf.raw);
                    residency_dirty = true;
                }

                self.lru_counter += 1;
                self.buckets[cidx].appendAssumeCapacity(.{
                    .buf = buf,
                    .capacity = actual_bytes,
                    .lru_seq = self.lru_counter,
                });

                self.live_pooled_bytes += actual_bytes;
                mem_diag.notePoolWarm(@intCast(cidx), actual_bytes, self.live_pooled_bytes);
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

    inline fn shouldRegisterResidency(self: *const SlabPool, byte_len: usize) bool {
        return self.queue.supportsResidency() and byte_len <= RESIDENCY_MAX_BYTES;
    }

    fn freeImmediateLocked(self: *SlabPool, buf: *buffer.Buffer) void {
        if (self.shouldRegisterResidency(buf.len)) {
            self.queue.evictBufferResident(buf.raw);
            self.queue.commitResidency();
        }
        self.dev.purgeBuffer(buf.raw);
        buf.deinit();
    }

    /// Commit any staged residency removals STRICTLY BEFORE calling `dev.purgeBuffer`
    /// (`MTLPurgeableStateEmpty`) and `buf.deinit()`, so a buffer is never purged while still
    /// committed in an active queue's residency set.
    fn flushReleaseBatchLocked(
        self: *SlabPool,
        batch: []buffer.Buffer,
        purge_ok: []const bool,
        evicted_residency: *bool,
    ) void {
        if (evicted_residency.*) {
            self.queue.commitResidency();
            evicted_residency.* = false;
        }
        for (batch, 0..) |*buf, idx| {
            if (purge_ok[idx]) {
                self.dev.purgeBuffer(buf.raw);
            }
            buf.deinit();
        }
    }

    /// Evict slabs until `live_pooled_bytes <= target_bytes`.
    /// Two-pass policy: evict huge slabs (`>= 64 MiB`, e.g. transient prefill or KV-cache
    /// growth slabs) in oldest-LRU order FIRST so boot-prewarmed / hot small decode slabs
    /// (`4 KiB .. 16 MiB`) are never purged while dead huge slabs occupy the pool budget.
    fn evictToLimitLocked(self: *SlabPool, target_bytes: usize) void {
        const HUGE_EVICT_MIN_BYTES: usize = 64 * 1024 * 1024;
        var batch: [64]buffer.Buffer = undefined;
        var purge_ok: [64]bool = undefined;
        var batch_len: usize = 0;
        var evicted_residency = false;
        while (self.live_pooled_bytes > target_bytes) {
            var best_huge_class: ?usize = null;
            var best_huge_idx: usize = 0;
            var best_huge_lru: u64 = std.math.maxInt(u64);

            var best_any_class: ?usize = null;
            var best_any_idx: usize = 0;
            var best_any_lru: u64 = std.math.maxInt(u64);

            for (&self.buckets, 0..) |*bucket, cidx| {
                const is_huge = CLASS_SIZES[cidx] >= HUGE_EVICT_MIN_BYTES;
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

            const cidx = best_huge_class orelse (best_any_class orelse break);
            const victim_idx = if (best_huge_class != null) best_huge_idx else best_any_idx;
            const ent = self.buckets[cidx].swapRemove(victim_idx);
            self.live_pooled_bytes -= ent.capacity;
            mem_diag.notePoolEvicted(@intCast(cidx), ent.capacity, self.live_pooled_bytes, false);
            if (self.shouldRegisterResidency(ent.buf.len)) {
                self.queue.evictBufferResident(ent.buf.raw);
                evicted_residency = true;
            }
            batch[batch_len] = ent.buf;
            purge_ok[batch_len] = self.dev.supportsBufferPurge();
            batch_len += 1;
            if (batch_len == batch.len) {
                self.flushReleaseBatchLocked(batch[0..batch_len], purge_ok[0..batch_len], &evicted_residency);
                batch_len = 0;
            }
        }
        if (batch_len > 0 or evicted_residency) {
            self.flushReleaseBatchLocked(batch[0..batch_len], purge_ok[0..batch_len], &evicted_residency);
        }
    }
};
