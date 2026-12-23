// SPDX-License-Identifier: Apache-2.0

//! Shared generational handle & slab-backed `SlotTable(T)` owner (pure std-only Zig, zero libc).
//!
//! Layout and generation rules match `quickcache.SeqHandle` (`packages/quickcache/src/ledger.zig`):
//! - `Handle = packed struct(u64) { slot: u32, generation: u32 }`.
//! - `generation == 0` is always invalid (`Handle.invalid = .{ .slot = maxInt(u32), .generation = 0 }`).
//! - New slots start at `generation == 1`.
//! - `generation == maxInt(u32)` is a LIVE generation. When a slot at `maxInt(u32)` is retired,
//!   it transitions permanently to `.retired` (never reused, never wraps); the table grows by
//!   appending new slots up to `MAX_SLABS * SLAB_LEN` (262,144 total slots, returning
//!   `error.OutOfMemory` if exhausted).
//! - Slabs are never reallocated while the table lives so pointers and stale generation checks
//!   stay valid. Process-global tables (such as command-buffer state tables) never free slabs;
//!   heap-owned tables with an exclusive teardown owner call `deinit(allocator)` once no caller
//!   may resolve handles against the table.
//!
//! Threading contract:
//! - `acquire`, `retire`, `retireTake`, `retireIf`, `withLocked`, and `deinit` serialize table
//!   mutations under the table's internal lock (slab allocation happens outside the lock).
//! - `resolve(handle)` performs a point-in-time atomic generation check and returns `?*T` without
//!   holding the lock; if another thread concurrently retires and reacquires that slot, the
//!   returned pointer may refer to a later generation immediately after `resolve` returns.
//!   Callers that read or mutate `T` under concurrent retirement MUST use `withLocked`,
//!   `retireTake`, or `retireIf` rather than dereferencing a raw `resolve` pointer across races.

const std = @import("std");
const builtin = @import("builtin");

pub const Handle = packed struct(u64) {
    slot: u32,
    generation: u32,

    pub const invalid: Handle = .{
        .slot = std.math.maxInt(u32),
        .generation = 0,
    };

    pub fn toU64(self: Handle) u64 {
        return @bitCast(self);
    }

    pub fn fromU64(raw: u64) Handle {
        return @bitCast(raw);
    }

    pub fn eql(a: Handle, b: Handle) bool {
        return a.toU64() == b.toU64();
    }

    pub fn isValid(self: Handle) bool {
        return self.generation != 0;
    }
};

pub const LookupState = enum {
    live,
    invalid,
    out_of_range,
    stale,
    retired,
};

pub const RetireIfResult = enum {
    retired,
    rejected,
    stale,
};

const AtomicLock = struct {
    locked: std.atomic.Value(u8) = .init(0),

    fn lock(self: *AtomicLock) void {
        while (self.locked.cmpxchgWeak(0, 1, .acquire, .monotonic) != null) {
            std.atomic.spinLoopHint();
        }
    }

    fn unlock(self: *AtomicLock) void {
        self.locked.store(0, .release);
    }
};

/// Slab-backed, generation-checked handle table (capacity up to `MAX_SLABS * SLAB_LEN` = 262,144 slots).
///
/// - Zero-initializable (`var table: SlotTable(T) = .{};`).
/// - `resolve(handle)` is lock-free and checks `(state == .live, generation == handle.generation)`
///   with a single atomic load (point-in-time; see module threading contract).
/// - `retire` / `retireTake` / `retireIf` all route through one `retireLocked` implementation that
///   bumps the generation atomically before returning the slot to the intrusive free list, or
///   permanently retires the slot when `handle.generation == maxInt(u32)`.
/// - Heap-owned tables call `deinit(allocator)` at exclusive owner teardown; process-global tables
///   never call `deinit`.
pub fn SlotTable(comptime T: type) type {
    return struct {
        const Self = @This();

        pub const SLAB_SHIFT: u5 = 6;
        pub const SLAB_LEN: usize = @as(usize, 1) << SLAB_SHIFT; // 64 slots per slab
        pub const MAX_SLABS: usize = 4096; // 262,144 slots total
        pub const MAX_SLOTS: usize = MAX_SLABS * SLAB_LEN;
        const NONE: u32 = std.math.maxInt(u32);

        const SlotState = enum(u32) {
            free = 0,
            live = 1,
            retired = 2,
        };

        const Slot = struct {
            // Packs low 32 bits = generation, high 32 bits = SlotState.
            meta: std.atomic.Value(u64) = .init(0),
            next_free: u32 = NONE,
            value: T = undefined,
        };

        const Slab = struct {
            slots: [SLAB_LEN]Slot,
        };

        pub const LiveEntry = struct {
            handle: Handle,
            value: *T,
        };

        pub const LiveIterator = struct {
            table: *const Self,
            idx: u32 = 0,
            limit: u32,

            pub fn next(it: *LiveIterator) ?LiveEntry {
                while (it.idx < it.limit) {
                    const cur = it.idx;
                    it.idx += 1;
                    const slot = it.table.slotPtr(cur) orelse continue;
                    const meta = slot.meta.load(.acquire);
                    if (unpackState(meta) == .live) {
                        return .{
                            .handle = .{ .slot = cur, .generation = unpackGen(meta) },
                            .value = &slot.value,
                        };
                    }
                }
                return null;
            }
        };

        slabs: [MAX_SLABS]std.atomic.Value(?*Slab) = @splat(.init(null)),
        slab_count: std.atomic.Value(u32) = .init(0),
        next_fresh: u32 = 0,
        free_head: u32 = NONE,
        live_count: usize = 0,
        retired_count: usize = 0,
        mu: AtomicLock = .{},

        inline fn packMeta(generation: u32, state: SlotState) u64 {
            return @as(u64, generation) | (@as(u64, @backingInt(state)) << 32);
        }

        inline fn unpackGen(meta: u64) u32 {
            return @truncate(meta);
        }

        inline fn unpackState(meta: u64) SlotState {
            const raw: u32 = @truncate(meta >> 32);
            return switch (raw) {
                0 => .free,
                1 => .live,
                else => .retired,
            };
        }

        fn slotPtr(self: *const Self, idx: u32) ?*Slot {
            const slab_idx: usize = @intCast(idx >> SLAB_SHIFT);
            if (slab_idx >= MAX_SLABS) return null;
            const slab = self.slabs[slab_idx].load(.acquire) orelse return null;
            const off: usize = @intCast(idx & (SLAB_LEN - 1));
            return &slab.slots[off];
        }

        fn lookupLiveLocked(self: *const Self, handle: Handle) ?*Slot {
            if (!handle.isValid() or handle.slot >= self.next_fresh) return null;
            const slot = self.slotPtr(handle.slot) orelse return null;
            if (slot.meta.load(.acquire) != packMeta(handle.generation, .live)) return null;
            return slot;
        }

        /// Single owner for slot retirement transitions (caller holds `self.mu` and verified live).
        fn retireLocked(self: *Self, slot: *Slot, handle: Handle) void {
            self.live_count -= 1;
            if (handle.generation == std.math.maxInt(u32)) {
                slot.meta.store(packMeta(std.math.maxInt(u32), .retired), .release);
                self.retired_count += 1;
            } else {
                slot.meta.store(packMeta(handle.generation + 1, .free), .release);
                slot.next_free = self.free_head;
                self.free_head = handle.slot;
            }
        }

        /// Acquire a slot initialized with `initial` and return its live `Handle`.
        /// Reuses a free slot if available; otherwise appends a new slot, growing by slabs.
        /// New slab allocation runs outside `self.mu` so the spin lock never wraps a syscall.
        pub fn acquire(self: *Self, allocator: std.mem.Allocator, initial: T) error{OutOfMemory}!Handle {
            var spare_slab: ?*Slab = null;
            defer if (spare_slab) |s| allocator.destroy(s);

            while (true) {
                self.mu.lock();

                if (self.free_head != NONE) {
                    const idx = self.free_head;
                    const slot = self.slotPtr(idx).?;
                    self.free_head = slot.next_free;
                    slot.next_free = NONE;
                    const gen = unpackGen(slot.meta.load(.monotonic));
                    std.debug.assert(gen >= 1);
                    slot.value = initial;
                    slot.meta.store(packMeta(gen, .live), .release);
                    self.live_count += 1;
                    self.mu.unlock();
                    return .{ .slot = idx, .generation = gen };
                }

                const idx = self.next_fresh;
                const slab_idx: usize = @intCast(idx >> SLAB_SHIFT);
                if (slab_idx >= MAX_SLABS) {
                    self.mu.unlock();
                    return error.OutOfMemory;
                }

                var slab = self.slabs[slab_idx].load(.monotonic);
                if (slab == null) {
                    if (spare_slab) |created| {
                        spare_slab = null;
                        self.slabs[slab_idx].store(created, .release);
                        self.slab_count.store(@intCast(slab_idx + 1), .release);
                        slab = created;
                    } else {
                        self.mu.unlock();
                        const created = try allocator.create(Slab);
                        for (&created.slots) |*s| {
                            s.* = .{};
                        }
                        spare_slab = created;
                        continue;
                    }
                }

                const off: usize = @intCast(idx & (SLAB_LEN - 1));
                const slot = &slab.?.slots[off];
                self.next_fresh = idx + 1;
                slot.next_free = NONE;
                slot.value = initial;
                slot.meta.store(packMeta(1, .live), .release);
                self.live_count += 1;
                self.mu.unlock();
                return .{ .slot = idx, .generation = 1 };
            }
        }

        /// Lock-free atomic point-in-time lookup: returns `?*T` iff `handle` is valid and matches
        /// the slot's live generation at the moment of the load. See module threading contract.
        pub fn resolve(self: *const Self, handle: Handle) ?*T {
            if (!handle.isValid()) return null;
            const slot = self.slotPtr(handle.slot) orelse return null;
            if (slot.meta.load(.acquire) != packMeta(handle.generation, .live)) return null;
            return &slot.value;
        }

        /// Deterministic ascending-slot iterator over live entries (caller-serialized).
        pub fn liveIterator(self: *const Self) LiveIterator {
            return .{
                .table = self,
                .idx = 0,
                .limit = self.next_fresh,
            };
        }

        /// Classify a handle lookup outcome without mutating table state.
        pub fn lookupState(self: *const Self, handle: Handle) LookupState {
            if (!handle.isValid()) return .invalid;
            const slot = self.slotPtr(handle.slot) orelse return .out_of_range;
            const meta = slot.meta.load(.acquire);
            const gen = unpackGen(meta);
            if (gen == 0) return .out_of_range;
            return switch (unpackState(meta)) {
                .live => if (gen == handle.generation) .live else .stale,
                .free => .stale,
                .retired => .retired,
            };
        }

        /// End the live generation of `handle`.
        /// Returns `true` iff `handle` was live and retired by this call.
        pub fn retire(self: *Self, handle: Handle) bool {
            if (!handle.isValid()) return false;
            self.mu.lock();
            defer self.mu.unlock();
            const slot = self.lookupLiveLocked(handle) orelse return false;
            self.retireLocked(slot, handle);
            return true;
        }

        /// Atomically retire `handle` and return a copy of its value `T` iff `handle` was live.
        /// Exactly one caller wins a concurrent race to retire the same handle.
        pub fn retireTake(self: *Self, handle: Handle) ?T {
            if (!handle.isValid()) return null;
            self.mu.lock();
            defer self.mu.unlock();
            const slot = self.lookupLiveLocked(handle) orelse return null;
            const snapshot = slot.value;
            self.retireLocked(slot, handle);
            return snapshot;
        }

        /// Atomically inspect `T` under the table lock and retire `handle` iff `pred(value)` holds.
        /// Returns `.stale` if `handle` is not live, `.rejected` (leaving slot live) if `pred` is
        /// false, or `.retired` if retired by this call.
        pub fn retireIf(self: *Self, handle: Handle, comptime pred: fn (T) bool) RetireIfResult {
            if (!handle.isValid()) return .stale;
            self.mu.lock();
            defer self.mu.unlock();
            const slot = self.lookupLiveLocked(handle) orelse return .stale;
            if (!pred(slot.value)) return .rejected;
            self.retireLocked(slot, handle);
            return .retired;
        }

        pub const RetireTakeIfResult = union(enum) {
            stale,
            rejected,
            retired: T,
        };

        /// Atomically inspect `T` under the table lock, snapshot it, and retire `handle` iff `pred(value)` holds.
        pub fn retireTakeIf(self: *Self, handle: Handle, comptime pred: fn (T) bool) RetireTakeIfResult {
            if (!handle.isValid()) return .stale;
            self.mu.lock();
            defer self.mu.unlock();
            const slot = self.lookupLiveLocked(handle) orelse return .stale;
            if (!pred(slot.value)) return .rejected;
            const snapshot = slot.value;
            self.retireLocked(slot, handle);
            return .{ .retired = snapshot };
        }

        /// Execute `func(&slot.value, ctx)` atomically under the table lock iff `handle` is live.
        /// Returns `null` if `handle` is invalid/stale/retired; otherwise returns `func`'s result.
        pub fn withLocked(
            self: *Self,
            handle: Handle,
            ctx: anytype,
            comptime func: anytype,
        ) ?@typeInfo(@TypeOf(func)).@"fn".return_type.? {
            if (!handle.isValid()) return null;
            self.mu.lock();
            defer self.mu.unlock();
            const slot = self.lookupLiveLocked(handle) orelse return null;
            return func(&slot.value, ctx);
        }

        /// Release all slabs allocated against `allocator`.
        /// Must only be called by the exclusive teardown owner once no handle lookups can race.
        /// Process-global tables (e.g. command-buffer tables) never call `deinit`.
        pub fn deinit(self: *Self, allocator: std.mem.Allocator) void {
            self.mu.lock();
            const count = self.slab_count.load(.acquire);
            for (0..count) |i| {
                if (self.slabs[i].swap(null, .acq_rel)) |slab| {
                    allocator.destroy(slab);
                }
            }
            self.slab_count.store(0, .release);
            self.next_fresh = 0;
            self.free_head = NONE;
            self.live_count = 0;
            self.retired_count = 0;
            self.mu.unlock();
        }

        /// Test-only helper to advance a live slot's generation (e.g. to `maxInt(u32)`) without
        /// iterating 4 billion times.
        pub fn setGenerationForTest(self: *Self, handle: Handle, new_gen: u32) Handle {
            comptime {
                if (!builtin.is_test) @compileError("setGenerationForTest is test-only");
            }
            std.debug.assert(new_gen != 0);
            self.mu.lock();
            defer self.mu.unlock();
            const slot = self.lookupLiveLocked(handle).?;
            slot.meta.store(packMeta(new_gen, .live), .release);
            return .{ .slot = handle.slot, .generation = new_gen };
        }

        /// Test-only snapshot of live slots in this table.
        pub fn liveCountForTest(self: *Self) usize {
            comptime {
                if (!builtin.is_test) @compileError("liveCountForTest is test-only");
            }
            self.mu.lock();
            defer self.mu.unlock();
            return self.live_count;
        }

        /// Test-only alias for `deinit` (kept for existing callers in core tests).
        pub fn deinitForTest(self: *Self, allocator: std.mem.Allocator) void {
            comptime {
                if (!builtin.is_test) @compileError("deinitForTest is test-only");
            }
            self.deinit(allocator);
        }
    };
}

// ── Unit Tests ───────────────────────────────────────────────────────────────

test "Handle: packed u64 layout matches kv.SeqHandle" {
    try std.testing.expectEqual(@as(usize, 8), @sizeOf(Handle));
    try std.testing.expectEqual(@as(usize, 64), @bitSizeOf(Handle));
    try std.testing.expect(!Handle.invalid.isValid());
    try std.testing.expectEqual(std.math.maxInt(u32), Handle.invalid.slot);
    try std.testing.expectEqual(@as(u32, 0), Handle.invalid.generation);

    const h: Handle = .{ .slot = 0x1234_5678, .generation = 0x9abc_def0 };
    try std.testing.expect(h.isValid());
    try std.testing.expect(Handle.eql(h, Handle.fromU64(h.toU64())));
    try std.testing.expectEqual(@as(u64, 0x9abc_def0_1234_5678), h.toU64());
    try std.testing.expect(!(Handle{ .slot = 0, .generation = 0 }).isValid());
}

test "SlotTable: acquire, resolve, retire, liveIterator, deinit, and stale handle refusal after reuse" {
    const a = std.testing.allocator;
    var tbl: SlotTable(u32) = .{};
    defer tbl.deinit(a);

    try std.testing.expectEqual(@as(?*u32, null), tbl.resolve(Handle.invalid));
    try std.testing.expect(!tbl.retire(Handle.invalid));
    try std.testing.expectEqual(LookupState.invalid, tbl.lookupState(Handle.invalid));
    try std.testing.expectEqual(LookupState.out_of_range, tbl.lookupState(.{ .slot = 0, .generation = 1 }));

    const h1 = try tbl.acquire(a, 42);
    try std.testing.expectEqual(@as(u32, 0), h1.slot);
    try std.testing.expectEqual(@as(u32, 1), h1.generation);
    try std.testing.expectEqual(@as(u32, 42), tbl.resolve(h1).?.*);
    try std.testing.expectEqual(LookupState.live, tbl.lookupState(h1));

    const h_extra = try tbl.acquire(a, 77);
    var it = tbl.liveIterator();
    const e0 = it.next().?;
    const e1 = it.next().?;
    try std.testing.expect(Handle.eql(h1, e0.handle));
    try std.testing.expectEqual(@as(u32, 42), e0.value.*);
    try std.testing.expect(Handle.eql(h_extra, e1.handle));
    try std.testing.expectEqual(@as(u32, 77), e1.value.*);
    try std.testing.expect(it.next() == null);

    // Retire bumps generation and pushes slot 0 onto free list.
    try std.testing.expect(tbl.retire(h1));
    try std.testing.expect(!tbl.retire(h1)); // double retire is false
    try std.testing.expectEqual(@as(?*u32, null), tbl.resolve(h1));
    try std.testing.expectEqual(LookupState.stale, tbl.lookupState(h1));

    // liveIterator skips free slots.
    var it2 = tbl.liveIterator();
    const only = it2.next().?;
    try std.testing.expect(Handle.eql(h_extra, only.handle));
    try std.testing.expect(it2.next() == null);

    // Reacquire reuses slot 0 with generation 2; stale h1 still fails.
    const h2 = try tbl.acquire(a, 99);
    try std.testing.expectEqual(@as(u32, 0), h2.slot);
    try std.testing.expectEqual(@as(u32, 2), h2.generation);
    try std.testing.expectEqual(@as(?*u32, null), tbl.resolve(h1));
    try std.testing.expect(!tbl.retire(h1));
    try std.testing.expectEqual(@as(u32, 99), tbl.resolve(h2).?.*);
    try std.testing.expect(tbl.retire(h2));
    try std.testing.expect(tbl.retire(h_extra));
}

test "SlotTable: maxInt(u32) is a live generation and retires permanently without wrap" {
    const a = std.testing.allocator;
    var tbl: SlotTable(u32) = .{};
    defer tbl.deinit(a);

    const h0 = try tbl.acquire(a, 7);
    const h_max = tbl.setGenerationForTest(h0, std.math.maxInt(u32));

    // maxInt(u32) MUST be live and resolvable.
    try std.testing.expect(h_max.isValid());
    try std.testing.expectEqual(@as(u32, 7), tbl.resolve(h_max).?.*);
    try std.testing.expectEqual(LookupState.live, tbl.lookupState(h_max));

    // Retiring at maxInt(u32) permanently retires slot 0 (no wrap, no reuse).
    try std.testing.expect(tbl.retire(h_max));
    try std.testing.expect(!tbl.retire(h_max));
    try std.testing.expectEqual(@as(usize, 1), tbl.retired_count);
    try std.testing.expectEqual(@as(?*u32, null), tbl.resolve(h_max));
    try std.testing.expectEqual(LookupState.retired, tbl.lookupState(h_max));
    try std.testing.expectEqual(@as(?*u32, null), tbl.resolve(.{ .slot = h_max.slot, .generation = 0 }));
    try std.testing.expectEqual(@as(?*u32, null), tbl.resolve(.{ .slot = h_max.slot, .generation = 1 }));

    // Next acquire MUST grow to a fresh slot (slot 1, gen 1), never reusing retired slot 0.
    const h_next = try tbl.acquire(a, 123);
    try std.testing.expectEqual(@as(u32, 1), h_next.slot);
    try std.testing.expectEqual(@as(u32, 1), h_next.generation);
    try std.testing.expectEqual(@as(u32, 123), tbl.resolve(h_next).?.*);
    try std.testing.expect(tbl.retire(h_next));
}

test "SlotTable: growth across slab boundaries preserves pointers" {
    const a = std.testing.allocator;
    const Table = SlotTable(u64);
    var tbl: Table = .{};
    defer tbl.deinit(a);

    const total = Table.SLAB_LEN * 3 + 5;
    var handles: [total]Handle = undefined;
    var first_ptr: *u64 = undefined;

    for (0..total) |i| {
        handles[i] = try tbl.acquire(a, @intCast(i * 10 + 1));
        if (i == 0) {
            first_ptr = tbl.resolve(handles[0]).?;
        }
    }

    // Pointer obtained in slab 0 must still match after slabs 1, 2, 3 were allocated.
    try std.testing.expectEqual(first_ptr, tbl.resolve(handles[0]).?);
    try std.testing.expectEqual(@as(u64, 1), first_ptr.*);
    try std.testing.expectEqual(@as(u32, 4), tbl.slab_count.load(.acquire));

    for (handles, 0..) |h, i| {
        try std.testing.expectEqual(@as(u64, @intCast(i * 10 + 1)), tbl.resolve(h).?.*);
        try std.testing.expect(tbl.retire(h));
    }
    try std.testing.expectEqual(@as(usize, 0), tbl.live_count);
}

test "SlotTable: concurrent retireTake race has exactly one winner" {
    const a = std.testing.allocator;
    var tbl: SlotTable(u32) = .{};
    defer tbl.deinit(a);

    const Shared = struct {
        tbl: *SlotTable(u32),
        handle: std.atomic.Value(u64) = .init(Handle.invalid.toU64()),
        round: std.atomic.Value(u32) = .init(0),
        done: std.atomic.Value(bool) = .init(false),
        wins: std.atomic.Value(u32) = .init(0),
        ready: std.atomic.Value(u32) = .init(0),
    };

    const Worker = struct {
        fn run(s: *Shared) void {
            var seen: u32 = 0;
            while (!s.done.load(.acquire)) {
                const cur = s.round.load(.acquire);
                if (cur == seen) {
                    std.atomic.spinLoopHint();
                    continue;
                }
                seen = cur;
                const h = Handle.fromU64(s.handle.load(.acquire));
                if (s.tbl.retireTake(h) != null) {
                    _ = s.wins.fetchAdd(1, .acq_rel);
                }
                _ = s.ready.fetchAdd(1, .release);
            }
        }
    };

    var shared: Shared = .{ .tbl = &tbl };
    var threads: [4]std.Thread = undefined;
    for (&threads) |*t| {
        t.* = try std.Thread.spawn(.{}, Worker.run, .{&shared});
    }
    defer {
        shared.done.store(true, .release);
        for (threads) |t| t.join();
    }

    for (1..201) |r| {
        const h = try tbl.acquire(a, @intCast(r));
        shared.wins.store(0, .release);
        shared.ready.store(0, .release);
        shared.handle.store(h.toU64(), .release);
        shared.round.store(@intCast(r), .release);
        while (shared.ready.load(.acquire) < threads.len) {
            std.atomic.spinLoopHint();
        }
        try std.testing.expectEqual(@as(u32, 1), shared.wins.load(.acquire));
    }
    try std.testing.expectEqual(@as(usize, 0), tbl.live_count);
}
