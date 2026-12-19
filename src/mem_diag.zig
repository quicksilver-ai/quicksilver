// Copyright 2025-2026 Layr Labs Inc.
// SPDX-License-Identifier: Apache-2.0

//! Diagnostic memory high-water counters for A/B peak-memory root-causing.
//! Zero behavior change, zero env knobs, lock-free atomic counters printed once
//! on process exit (or runtime teardown) in non-test builds.

const std = @import("std");
const builtin = @import("builtin");

pub const NUM_POOL_CLASSES: usize = 37;
pub const UNPOOLED_BUCKET: usize = NUM_POOL_CLASSES;
pub const TOTAL_BUCKETS: usize = NUM_POOL_CLASSES + 1;

const CLASS_SIZES: [NUM_POOL_CLASSES]usize = blk: {
    var table: [NUM_POOL_CLASSES]usize = undefined;
    var idx: usize = 0;
    var shift: u6 = 12;
    while (shift < 30) : (shift += 1) {
        const base: usize = @as(usize, 1) << shift;
        table[idx] = base;
        idx += 1;
        table[idx] = base + (base >> 1);
        idx += 1;
    }
    table[idx] = @as(usize, 1) << 30;
    break :blk table;
};

extern "c" fn atexit(func: *const fn () callconv(.c) void) c_int;

var g_atexit_registered: std.atomic.Value(bool) = .init(false);
var g_dumped: std.atomic.Value(bool) = .init(false);

// SlabPool totals & high-water marks
var g_pool_live: std.atomic.Value(usize) = .init(0);
var g_pool_live_hwm: std.atomic.Value(usize) = .init(0);
var g_pool_checked_out: std.atomic.Value(usize) = .init(0);
var g_pool_checked_out_hwm: std.atomic.Value(usize) = .init(0);
var g_pool_total_hwm: std.atomic.Value(usize) = .init(0);
var g_pool_pending_free: std.atomic.Value(usize) = .init(0);
var g_pool_pending_free_hwm: std.atomic.Value(usize) = .init(0);

// SlabPool acquire hits/misses split by CPU (`acquire`) vs GPU (`acquireForGpu*`)
var g_acq_cpu_hits: std.atomic.Value(u64) = .init(0);
var g_acq_cpu_misses: std.atomic.Value(u64) = .init(0);
var g_acq_cpu_miss_bytes: std.atomic.Value(u64) = .init(0);
var g_acq_gpu_hits: std.atomic.Value(u64) = .init(0);
var g_acq_gpu_misses: std.atomic.Value(u64) = .init(0);
var g_acq_gpu_miss_bytes: std.atomic.Value(u64) = .init(0);

// SlabPool warm / evict / backpressure
var g_pool_warm_slabs: std.atomic.Value(u64) = .init(0);
var g_pool_warm_bytes: std.atomic.Value(u64) = .init(0);
var g_pool_evicted_slabs: std.atomic.Value(u64) = .init(0);
var g_pool_evicted_bytes: std.atomic.Value(u64) = .init(0);
var g_pool_bp_waits: std.atomic.Value(u64) = .init(0);

// Per-size-class SlabPool breakdown (index 0..36 = CLASS_SIZES, 37 = unpooled > 1 GiB)
var g_class_warm: [TOTAL_BUCKETS]std.atomic.Value(u64) = @splat(.init(0));
var g_class_miss: [TOTAL_BUCKETS]std.atomic.Value(u64) = @splat(.init(0));
var g_class_miss_bytes: [TOTAL_BUCKETS]std.atomic.Value(u64) = @splat(.init(0));
var g_class_checked_cur: [TOTAL_BUCKETS]std.atomic.Value(usize) = @splat(.init(0));
var g_class_checked_hwm: [TOTAL_BUCKETS]std.atomic.Value(usize) = @splat(.init(0));
var g_class_total_cur: [TOTAL_BUCKETS]std.atomic.Value(usize) = @splat(.init(0));
var g_class_total_hwm: [TOTAL_BUCKETS]std.atomic.Value(usize) = @splat(.init(0));

// In-flight CBs & waitForCapacity
var g_cbs_committed: std.atomic.Value(u64) = .init(0);
var g_inflight_cbs_hwm: std.atomic.Value(u64) = .init(0);
var g_wait_cap_blocks: std.atomic.Value(u64) = .init(0);
var g_cb_pending_bytes_hwm: std.atomic.Value(usize) = .init(0);
var g_cb_flush_bytes: std.atomic.Value(u64) = .init(0);
var g_cb_flush_dispatches: std.atomic.Value(u64) = .init(0);
var g_cb_flush_other: std.atomic.Value(u64) = .init(0);

// Arena
var g_arena_live: std.atomic.Value(usize) = .init(0);
var g_arena_hwm: std.atomic.Value(usize) = .init(0);
var g_arena_inits: std.atomic.Value(u64) = .init(0);
var g_arena_resets: std.atomic.Value(u64) = .init(0);
var g_arena_reuse_waits: std.atomic.Value(u64) = .init(0);

// ConstRing
var g_ring_tiny_cur: std.atomic.Value(usize) = .init(0);
var g_ring_tiny_hwm: std.atomic.Value(usize) = .init(0);
var g_ring_tiny_fallbacks: std.atomic.Value(u64) = .init(0);
var g_ring_med_cur: std.atomic.Value(usize) = .init(0);
var g_ring_med_hwm: std.atomic.Value(usize) = .init(0);
var g_ring_med_fallbacks: std.atomic.Value(u64) = .init(0);

// WrapCache
var g_wrap_live: std.atomic.Value(usize) = .init(0);
var g_wrap_hwm: std.atomic.Value(usize) = .init(0);
var g_wrap_entries_cur: std.atomic.Value(usize) = .init(0);
var g_wrap_entries_hwm: std.atomic.Value(usize) = .init(0);
var g_wrap_misses: std.atomic.Value(u64) = .init(0);

// Standalone Buffer allocations (includes SlabPool + Arena + ConstRing + weights + KV)
var g_buf_live: std.atomic.Value(usize) = .init(0);
var g_buf_hwm: std.atomic.Value(usize) = .init(0);
var g_buf_allocs: std.atomic.Value(u64) = .init(0);

// Dead-but-pinned pooled-slab bytes (CPU refs == 0, still held by open/in-flight GPU CBs)
var g_dead_pinned_cur: std.atomic.Value(usize) = .init(0);
var g_dead_pinned_hwm: std.atomic.Value(usize) = .init(0);
var g_mlx_peak_bytes: std.atomic.Value(usize) = .init(0);

inline fn bucketIdx(class_idx: u8) usize {
    return if (class_idx < NUM_POOL_CLASSES) @as(usize, class_idx) else UNPOOLED_BUCKET;
}

inline fn updateMaxUsize(target: *std.atomic.Value(usize), val: usize) void {
    _ = target.fetchMax(val, .monotonic);
}

inline fn updateMaxU64(target: *std.atomic.Value(u64), val: u64) void {
    _ = target.fetchMax(val, .monotonic);
}

inline fn updatePoolTotalHwm() void {
    const tot = g_pool_live.load(.monotonic) +| g_pool_checked_out.load(.monotonic) +| g_pool_pending_free.load(.monotonic);
    updateMaxUsize(&g_pool_total_hwm, tot);
}

pub fn registerExitDump() void {
    if (comptime builtin.is_test) return;
    if (!g_atexit_registered.swap(true, .acq_rel)) {
        _ = atexit(&onProcessExit);
    }
}

fn onProcessExit() callconv(.c) void {
    dumpOnce();
}

pub fn notePoolHit(class_idx: u8, capacity: usize, is_gpu: bool, live_pooled_after: usize) void {
    if (is_gpu) {
        _ = g_acq_gpu_hits.fetchAdd(1, .monotonic);
    } else {
        _ = g_acq_cpu_hits.fetchAdd(1, .monotonic);
    }
    g_pool_live.store(live_pooled_after, .monotonic);
    updateMaxUsize(&g_pool_live_hwm, live_pooled_after);
    const co = g_pool_checked_out.fetchAdd(capacity, .monotonic) + capacity;
    updateMaxUsize(&g_pool_checked_out_hwm, co);
    const b = bucketIdx(class_idx);
    const cc = g_class_checked_cur[b].fetchAdd(1, .monotonic) + 1;
    updateMaxUsize(&g_class_checked_hwm[b], cc);
    updatePoolTotalHwm();
}

pub fn notePoolMiss(class_idx: u8, capacity: usize, is_gpu: bool) void {
    if (is_gpu) {
        _ = g_acq_gpu_misses.fetchAdd(1, .monotonic);
        _ = g_acq_gpu_miss_bytes.fetchAdd(capacity, .monotonic);
    } else {
        _ = g_acq_cpu_misses.fetchAdd(1, .monotonic);
        _ = g_acq_cpu_miss_bytes.fetchAdd(capacity, .monotonic);
    }
    const co = g_pool_checked_out.fetchAdd(capacity, .monotonic) + capacity;
    updateMaxUsize(&g_pool_checked_out_hwm, co);
    const b = bucketIdx(class_idx);
    _ = g_class_miss[b].fetchAdd(1, .monotonic);
    _ = g_class_miss_bytes[b].fetchAdd(capacity, .monotonic);
    const cc = g_class_checked_cur[b].fetchAdd(1, .monotonic) + 1;
    updateMaxUsize(&g_class_checked_hwm[b], cc);
    const tc = g_class_total_cur[b].fetchAdd(1, .monotonic) + 1;
    updateMaxUsize(&g_class_total_hwm[b], tc);
    updatePoolTotalHwm();
}

pub fn notePoolWarm(class_idx: u8, capacity: usize, live_pooled_after: usize) void {
    _ = g_pool_warm_slabs.fetchAdd(1, .monotonic);
    _ = g_pool_warm_bytes.fetchAdd(capacity, .monotonic);
    g_pool_live.store(live_pooled_after, .monotonic);
    updateMaxUsize(&g_pool_live_hwm, live_pooled_after);
    const b = bucketIdx(class_idx);
    _ = g_class_warm[b].fetchAdd(1, .monotonic);
    const tc = g_class_total_cur[b].fetchAdd(1, .monotonic) + 1;
    updateMaxUsize(&g_class_total_hwm[b], tc);
    updatePoolTotalHwm();
}

pub fn notePoolReturnToBucket(class_idx: u8, capacity: usize, live_pooled_after: usize) void {
    _ = g_pool_checked_out.fetchSub(capacity, .monotonic);
    g_pool_live.store(live_pooled_after, .monotonic);
    updateMaxUsize(&g_pool_live_hwm, live_pooled_after);
    const b = bucketIdx(class_idx);
    _ = g_class_checked_cur[b].fetchSub(1, .monotonic);
    updatePoolTotalHwm();
}

pub fn notePoolReleaseFreed(class_idx: u8, capacity: usize) void {
    _ = g_pool_checked_out.fetchSub(capacity, .monotonic);
    const b = bucketIdx(class_idx);
    _ = g_class_checked_cur[b].fetchSub(1, .monotonic);
    _ = g_class_total_cur[b].fetchSub(1, .monotonic);
}

pub fn notePoolReleaseDeferred(class_idx: u8, capacity: usize, pending_free_after: usize) void {
    _ = g_pool_checked_out.fetchSub(capacity, .monotonic);
    g_pool_pending_free.store(pending_free_after, .monotonic);
    updateMaxUsize(&g_pool_pending_free_hwm, pending_free_after);
    const b = bucketIdx(class_idx);
    _ = g_class_checked_cur[b].fetchSub(1, .monotonic);
    updatePoolTotalHwm();
}

pub fn notePoolPendingFreeReaped(class_idx: u8, pending_free_after: usize) void {
    g_pool_pending_free.store(pending_free_after, .monotonic);
    const b = bucketIdx(class_idx);
    _ = g_class_total_cur[b].fetchSub(1, .monotonic);
}

pub fn notePoolEvicted(class_idx: u8, capacity: usize, live_pooled_after: usize, deferred: bool) void {
    _ = g_pool_evicted_slabs.fetchAdd(1, .monotonic);
    _ = g_pool_evicted_bytes.fetchAdd(capacity, .monotonic);
    g_pool_live.store(live_pooled_after, .monotonic);
    if (!deferred) {
        const b = bucketIdx(class_idx);
        _ = g_class_total_cur[b].fetchSub(1, .monotonic);
    }
}

pub fn notePoolPendingFreeBytes(pending_free_after: usize) void {
    g_pool_pending_free.store(pending_free_after, .monotonic);
    updateMaxUsize(&g_pool_pending_free_hwm, pending_free_after);
    updatePoolTotalHwm();
}

pub fn notePoolBackpressureWait() void {
    _ = g_pool_bp_waits.fetchAdd(1, .monotonic);
}

pub fn noteCbCommitted(inflight_now: u64) void {
    _ = g_cbs_committed.fetchAdd(1, .monotonic);
    updateMaxU64(&g_inflight_cbs_hwm, inflight_now);
}

pub fn noteInflightCbs(inflight_now: u64) void {
    updateMaxU64(&g_inflight_cbs_hwm, inflight_now);
}

pub fn noteWaitForCapacityBlock() void {
    _ = g_wait_cap_blocks.fetchAdd(1, .monotonic);
}

pub fn noteCbFlush(pending_bytes: usize, reason: enum { bytes, dispatches, other }) void {
    updateMaxUsize(&g_cb_pending_bytes_hwm, pending_bytes);
    switch (reason) {
        .bytes => _ = g_cb_flush_bytes.fetchAdd(1, .monotonic),
        .dispatches => _ = g_cb_flush_dispatches.fetchAdd(1, .monotonic),
        .other => _ = g_cb_flush_other.fetchAdd(1, .monotonic),
    }
}

pub fn noteArenaInit(bytes: usize) void {
    _ = g_arena_inits.fetchAdd(1, .monotonic);
    const cur = g_arena_live.fetchAdd(bytes, .monotonic) + bytes;
    updateMaxUsize(&g_arena_hwm, cur);
}

pub fn noteArenaFree(bytes: usize) void {
    _ = g_arena_live.fetchSub(bytes, .monotonic);
}

pub fn noteArenaReset(waited: bool) void {
    _ = g_arena_resets.fetchAdd(1, .monotonic);
    if (waited) _ = g_arena_reuse_waits.fetchAdd(1, .monotonic);
}

pub fn noteConstRingAlloc(comptime is_med: bool) void {
    if (is_med) {
        const cur = g_ring_med_cur.fetchAdd(1, .monotonic) + 1;
        updateMaxUsize(&g_ring_med_hwm, cur);
    } else {
        const cur = g_ring_tiny_cur.fetchAdd(1, .monotonic) + 1;
        updateMaxUsize(&g_ring_tiny_hwm, cur);
    }
}

pub fn noteConstRingFree(comptime is_med: bool) void {
    if (is_med) {
        _ = g_ring_med_cur.fetchSub(1, .monotonic);
    } else {
        _ = g_ring_tiny_cur.fetchSub(1, .monotonic);
    }
}

pub fn noteConstRingFallback(comptime is_med: bool) void {
    if (is_med) {
        _ = g_ring_med_fallbacks.fetchAdd(1, .monotonic);
    } else {
        _ = g_ring_tiny_fallbacks.fetchAdd(1, .monotonic);
    }
}

pub fn noteWrapInsert(bytes: usize) void {
    _ = g_wrap_misses.fetchAdd(1, .monotonic);
    const cur = g_wrap_live.fetchAdd(bytes, .monotonic) + bytes;
    updateMaxUsize(&g_wrap_hwm, cur);
    const ec = g_wrap_entries_cur.fetchAdd(1, .monotonic) + 1;
    updateMaxUsize(&g_wrap_entries_hwm, ec);
}

pub fn noteWrapRemove(bytes: usize) void {
    _ = g_wrap_live.fetchSub(bytes, .monotonic);
    _ = g_wrap_entries_cur.fetchSub(1, .monotonic);
}

pub fn noteBufferAlloc(bytes: usize) void {
    _ = g_buf_allocs.fetchAdd(1, .monotonic);
    const cur = g_buf_live.fetchAdd(bytes, .monotonic) + bytes;
    updateMaxUsize(&g_buf_hwm, cur);
}

pub fn noteBufferFree(bytes: usize) void {
    _ = g_buf_live.fetchSub(bytes, .monotonic);
}

pub fn noteDeadPinnedAdd(bytes: usize) void {
    const cur = g_dead_pinned_cur.fetchAdd(bytes, .monotonic) + bytes;
    updateMaxUsize(&g_dead_pinned_hwm, cur);
}

pub fn noteDeadPinnedSub(bytes: usize) void {
    _ = g_dead_pinned_cur.fetchSub(bytes, .monotonic);
}

pub fn noteMlxPeakBytes(cur_active: usize) void {
    updateMaxUsize(&g_mlx_peak_bytes, cur_active);
}

fn toMiB(bytes: u64) f64 {
    return @as(f64, @floatFromInt(bytes)) / (1024.0 * 1024.0);
}

pub fn dumpOnce() void {
    if (comptime builtin.is_test) return;
    if (g_dumped.swap(true, .acq_rel)) return;

    std.debug.print(
        "[qs-mem-diag] SlabPool: total_hwm={d:.1} MiB live_pooled_hwm={d:.1} MiB checked_out_hwm={d:.1} MiB pending_free_hwm={d:.1} MiB dead_pinned_hwm={d:.1} MiB mlx_peak={d:.1} MiB (at_exit: pooled={d:.1} checked_out={d:.1} pending_free={d:.1} dead_pinned={d:.1} MiB)\n",
        .{
            toMiB(g_pool_total_hwm.load(.monotonic)),
            toMiB(g_pool_live_hwm.load(.monotonic)),
            toMiB(g_pool_checked_out_hwm.load(.monotonic)),
            toMiB(g_pool_pending_free_hwm.load(.monotonic)),
            toMiB(g_dead_pinned_hwm.load(.monotonic)),
            toMiB(g_mlx_peak_bytes.load(.monotonic)),
            toMiB(g_pool_live.load(.monotonic)),
            toMiB(g_pool_checked_out.load(.monotonic)),
            toMiB(g_pool_pending_free.load(.monotonic)),
            toMiB(g_dead_pinned_cur.load(.monotonic)),
        },
    );
    std.debug.print(
        "[qs-mem-diag] SlabPool ops: acq_cpu(hit={d} miss={d} {d:.1} MiB) acq_gpu(hit={d} miss={d} {d:.1} MiB) warm({d} slabs {d:.1} MiB) evict({d} slabs {d:.1} MiB) bp_waits={d}\n",
        .{
            g_acq_cpu_hits.load(.monotonic),
            g_acq_cpu_misses.load(.monotonic),
            toMiB(g_acq_cpu_miss_bytes.load(.monotonic)),
            g_acq_gpu_hits.load(.monotonic),
            g_acq_gpu_misses.load(.monotonic),
            toMiB(g_acq_gpu_miss_bytes.load(.monotonic)),
            g_pool_warm_slabs.load(.monotonic),
            toMiB(g_pool_warm_bytes.load(.monotonic)),
            g_pool_evicted_slabs.load(.monotonic),
            toMiB(g_pool_evicted_bytes.load(.monotonic)),
            g_pool_bp_waits.load(.monotonic),
        },
    );
    std.debug.print(
        "[qs-mem-diag] CBs: committed={d} inflight_hwm={d} wait_cap_blocks={d} cb_pending_bytes_hwm={d:.1} MiB flush(bytes={d} disp={d} other={d})\n",
        .{
            g_cbs_committed.load(.monotonic),
            g_inflight_cbs_hwm.load(.monotonic),
            g_wait_cap_blocks.load(.monotonic),
            toMiB(g_cb_pending_bytes_hwm.load(.monotonic)),
            g_cb_flush_bytes.load(.monotonic),
            g_cb_flush_dispatches.load(.monotonic),
            g_cb_flush_other.load(.monotonic),
        },
    );
    std.debug.print(
        "[qs-mem-diag] Arena: hwm={d:.1} MiB live={d:.1} MiB inits={d} resets={d} reuse_waits={d}\n",
        .{
            toMiB(g_arena_hwm.load(.monotonic)),
            toMiB(g_arena_live.load(.monotonic)),
            g_arena_inits.load(.monotonic),
            g_arena_resets.load(.monotonic),
            g_arena_reuse_waits.load(.monotonic),
        },
    );
    std.debug.print(
        "[qs-mem-diag] ConstRing: tiny_hwm={d} (fb={d}) med_hwm={d} (fb={d}) | WrapCache: hwm={d:.1} MiB live={d:.1} MiB entries_hwm={d} wraps={d} | Buffer: hwm={d:.1} MiB live={d:.1} MiB allocs={d}\n",
        .{
            g_ring_tiny_hwm.load(.monotonic),
            g_ring_tiny_fallbacks.load(.monotonic),
            g_ring_med_hwm.load(.monotonic),
            g_ring_med_fallbacks.load(.monotonic),
            toMiB(g_wrap_hwm.load(.monotonic)),
            toMiB(g_wrap_live.load(.monotonic)),
            g_wrap_entries_hwm.load(.monotonic),
            g_wrap_misses.load(.monotonic),
            toMiB(g_buf_hwm.load(.monotonic)),
            toMiB(g_buf_live.load(.monotonic)),
            g_buf_allocs.load(.monotonic),
        },
    );

    // Print per-class breakdown for >= 16 MiB classes (plus any unpooled > 1 GiB) and sum of < 16 MiB classes.
    var small_miss_cnt: u64 = 0;
    var small_miss_bytes: u64 = 0;
    var small_total_hwm_bytes: u64 = 0;
    for (0..NUM_POOL_CLASSES) |ci| {
        const sz = CLASS_SIZES[ci];
        const w = g_class_warm[ci].load(.monotonic);
        const m = g_class_miss[ci].load(.monotonic);
        const mb = g_class_miss_bytes[ci].load(.monotonic);
        const thwm = g_class_total_hwm[ci].load(.monotonic);
        const chwm = g_class_checked_hwm[ci].load(.monotonic);
        if (sz < 16 * 1024 * 1024) {
            small_miss_cnt += m;
            small_miss_bytes += mb;
            small_total_hwm_bytes += @as(u64, thwm) * @as(u64, sz);
            continue;
        }
        if (w == 0 and m == 0 and thwm == 0) continue;
        std.debug.print(
            "[qs-mem-diag]   class {d:.1} MiB: warm={d} miss={d} ({d:.1} MiB) total_hwm={d} ({d:.1} MiB) checked_out_hwm={d} ({d:.1} MiB)\n",
            .{
                toMiB(sz),
                w,
                m,
                toMiB(mb),
                thwm,
                toMiB(@as(u64, thwm) * @as(u64, sz)),
                chwm,
                toMiB(@as(u64, chwm) * @as(u64, sz)),
            },
        );
    }
    const unp_m = g_class_miss[UNPOOLED_BUCKET].load(.monotonic);
    const unp_mb = g_class_miss_bytes[UNPOOLED_BUCKET].load(.monotonic);
    const unp_thwm = g_class_total_hwm[UNPOOLED_BUCKET].load(.monotonic);
    if (unp_m > 0 or unp_thwm > 0) {
        std.debug.print(
            "[qs-mem-diag]   class >1GiB unpooled: miss={d} ({d:.1} MiB) total_hwm={d}\n",
            .{ unp_m, toMiB(unp_mb), unp_thwm },
        );
    }
    std.debug.print(
        "[qs-mem-diag]   classes <16 MiB sum: miss={d} ({d:.1} MiB) sum_of_class_hwms={d:.1} MiB\n",
        .{ small_miss_cnt, toMiB(small_miss_bytes), toMiB(small_total_hwm_bytes) },
    );
}
