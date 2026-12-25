// SPDX-License-Identifier: Apache-2.0

//! `KillableRef` — Lock-free reader-counting teardown gate (pure std-only Zig, zero libc).
//!
//! Matches the packed `{ CLOSING | readers }` gate protocol used by runtime owners:
//! - Readers enter lock-free via `tryAcquire()` (single CAS while `CLOSING` is clear).
//! - Readers exit via `release(io)`; the final reader leaving after `CLOSING` is set wakes
//!   the closer waiting in `waitDrained(io)`.
//! - `beginClose()` atomically sets `CLOSING` and returns `true` for the sole winning closer
//!   (subsequent / concurrent callers get `false`, making double-close idempotent).
//! - `waitDrained(io)` blocks until all in-flight readers have exited; combined with `SlotTable`
//!   generational retirement, no reader can ever access a freed target or closed inner handle.

const std = @import("std");

const DrainBucket = struct {
    mu: std.Io.Mutex = .init,
    cond: std.Io.Condition = .init,
};

const NUM_DRAIN_BUCKETS: usize = 64;
var g_drain_buckets: [NUM_DRAIN_BUCKETS]DrainBucket = @splat(.{});

fn bucketFor(self: *const KillableRef) *DrainBucket {
    const addr: usize = @intFromPtr(self);
    const mixed = (addr >> 3) ^ (addr >> 9) ^ (addr >> 15);
    return &g_drain_buckets[mixed & (NUM_DRAIN_BUCKETS - 1)];
}

pub const KillableRef = struct {
    const CLOSING: u64 = @as(u64, 1) << 63;
    const READER_MASK: u64 = 0xFFFF_FFFF;

    state: std.atomic.Value(u64) = .init(0),

    /// Lock-free reader entry. Returns `true` iff this ref was still open and the caller now
    /// holds a live reader count that MUST be balanced by `release(io)`.
    pub fn tryAcquire(self: *KillableRef) bool {
        var cur = self.state.load(.acquire);
        while ((cur & CLOSING) == 0) {
            if ((cur & READER_MASK) == READER_MASK) return false;
            if (self.state.cmpxchgWeak(cur, cur + 1, .acquire, .acquire)) |actual| {
                cur = actual;
                continue;
            }
            return true;
        }
        return false;
    }

    /// Release one live reader count. If `CLOSING` is set and this was the final reader,
    /// wakes any thread waiting in `waitDrained(io)` via a process-lifetime striped bucket
    /// so `self` is NEVER touched again after `fetchSub(1)` (even if the closer destroys
    /// and unmaps `self` immediately upon observing count 0).
    pub fn release(self: *KillableRef, io: std.Io) void {
        const bucket = bucketFor(self);
        const prev = self.state.fetchSub(1, .acq_rel);
        std.debug.assert((prev & READER_MASK) > 0);
        if ((prev & CLOSING) != 0 and (prev & READER_MASK) == 1) {
            bucket.mu.lockUncancelable(io);
            bucket.cond.broadcast(io);
            bucket.mu.unlock(io);
        }
    }

    /// Atomically transition to closing. Returns `true` for the sole caller that won the
    /// `open -> closing` transition; returns `false` if already closing.
    pub fn beginClose(self: *KillableRef) bool {
        const prev = self.state.fetchOr(CLOSING, .acq_rel);
        return (prev & CLOSING) == 0;
    }

    /// Block until all readers that entered before `beginClose()` have called `release(io)`.
    pub fn waitDrained(self: *KillableRef, io: std.Io) void {
        if ((self.state.load(.acquire) & READER_MASK) == 0) return;

        const bucket = bucketFor(self);
        bucket.mu.lockUncancelable(io);
        while ((self.state.load(.acquire) & READER_MASK) != 0) {
            bucket.cond.waitUncancelable(io, &bucket.mu);
        }
        bucket.mu.unlock(io);
    }

    pub fn isClosing(self: *const KillableRef) bool {
        return (self.state.load(.acquire) & CLOSING) != 0;
    }

    pub fn readerCount(self: *const KillableRef) u32 {
        return @truncate(self.state.load(.acquire));
    }
};

test "KillableRef: acquire, release, idempotent beginClose, and waitDrained wake" {
    const io = std.testing.io;
    var ref: KillableRef = .{};
    try std.testing.expect(!ref.isClosing());
    try std.testing.expectEqual(@as(u32, 0), ref.readerCount());

    try std.testing.expect(ref.tryAcquire());
    try std.testing.expect(ref.tryAcquire());
    try std.testing.expectEqual(@as(u32, 2), ref.readerCount());

    // First beginClose wins; second is idempotent false.
    try std.testing.expect(ref.beginClose());
    try std.testing.expect(!ref.beginClose());
    try std.testing.expect(ref.isClosing());

    // New readers are refused once closing.
    try std.testing.expect(!ref.tryAcquire());
    try std.testing.expectEqual(@as(u32, 2), ref.readerCount());

    // Release remaining readers from a helper thread while closer waits in waitDrained.
    const Releaser = struct {
        fn run(r: *KillableRef, test_io: std.Io) void {
            r.release(test_io);
            r.release(test_io);
        }
    };
    const th = try std.Thread.spawn(.{}, Releaser.run, .{ &ref, io });
    ref.waitDrained(io);
    th.join();

    try std.testing.expectEqual(@as(u32, 0), ref.readerCount());
    try std.testing.expect(!ref.tryAcquire());
}

test "KillableRef: immediate page unmap after waitDrained never UAFs releasing reader" {
    const io = std.testing.io;
    const Shared = struct {
        target: std.atomic.Value(?*KillableRef) = .init(null),
        stop: std.atomic.Value(bool) = .init(false),
        released: std.atomic.Value(usize) = .init(0),
    };
    var shared: Shared = .{};
    const worker = try std.Thread.spawn(.{}, struct {
        fn run(s: *Shared, test_io: std.Io) void {
            while (true) {
                if (s.target.swap(null, .acq_rel)) |r| {
                    r.release(test_io);
                    _ = s.released.fetchAdd(1, .release);
                    continue;
                }
                if (s.stop.load(.acquire)) return;
                std.atomic.spinLoopHint();
            }
        }
    }.run, .{ &shared, io });
    defer {
        shared.stop.store(true, .release);
        worker.join();
    }

    const iters: usize = 4000;
    for (0..iters) |i| {
        const ref = try std.heap.page_allocator.create(KillableRef);
        ref.* = .{};
        try std.testing.expect(ref.tryAcquire());
        try std.testing.expect(ref.beginClose());
        shared.target.store(ref, .release);
        // Exercise both interleavings: even iterations let closer enter waitDrained() before
        // release() finishes; odd iterations enter waitDrained() right after release()'s
        // fetchSub(1) drops readerCount to 0 and immediately unmap `ref`'s page.
        if ((i & 1) == 1) {
            while (ref.readerCount() != 0) std.atomic.spinLoopHint();
        }
        ref.waitDrained(io);
        std.heap.page_allocator.destroy(ref);
        while (shared.released.load(.acquire) <= i) {
            std.atomic.spinLoopHint();
        }
    }
}
