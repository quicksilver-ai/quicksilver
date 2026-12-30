//! GPU VRAM Slab Pool (`VramSlabPool`).
//!
//! Manages a fixed-slab GPU VRAM arena for MoE expert weights (NVFP4, HINT2–8, GGUF) or paged
//! INT8 KV blocks with:
//! - Host mirror of the device residency directory (`residency[]` and `slot_offsets[]`) so GPU
//!   kernels / CUDA Graphs / AQL ReplayGraphs resolve VRAM slab addresses with zero graph recapture
//! - Deterministic frequency-aware second-chance LRU eviction with ref-counted pinning
//! - Rollback (`abortPromote`) when an asynchronous slab fill fails
//! - O(1) per-group full-residency tracking (`isGroupFullyResident`) so 100%-resident layers skip
//!   host syncs entirely
//! - Zero heap allocations on every hot-path operation (`lookup`, `pin`, `acquireOrEvict`, `abortPromote`)
//!
//! VRAM budget sizing belongs solely to `quickplan` (`effectiveBudget`, `fitSlabs`, `MemoryPlan`).

const std = @import("std");

const Allocator = std.mem.Allocator;

pub const VramPoolError = error{
    InvalidConfig,
    InvalidSlabId,
    InvalidGroupId,
    AllSlotsPinned,
    CannotEvictPinned,
    OutOfMemory,
};

/// Result of `VramSlabPool.acquireOrEvict`.
pub const AcquireOutcome = union(enum) {
    /// Logical slab was already resident in VRAM at physical `slot`.
    hit: u32,
    /// Logical slab missed VRAM and has been assigned physical `slot` (caller must H2D DMA its
    /// payload into `slotDeviceAddr(slot)` and update `d_res_buf`, or call `abortPromote(slot)`
    /// if the transfer fails). If `evicted_logical_id` is non-null, that logical slab was evicted
    /// from `slot` (its `d_res_buf` entry is now `-1`).
    miss_promote: struct {
        slot: u32,
        evicted_logical_id: ?u32,
    },
};

/// Live cache counters for `qsrv` telemetry / `/metrics`.
pub const VramPoolTelemetry = struct {
    hits: u64 = 0,
    misses: u64 = 0,
    promotions: u64 = 0,
    evictions: u64 = 0,

    pub fn hitRate(self: *const VramPoolTelemetry) f64 {
        const total = self.hits + self.misses;
        if (total == 0) return 1.0;
        return @as(f64, @floatFromInt(self.hits)) / @as(f64, @floatFromInt(total));
    }
};

/// Deterministic, zero-hot-path-allocation GPU VRAM slab pool.
///
/// Tracks mapping between `total_logical_slabs` (e.g. `40 * 256 = 10,240` MoE experts) and
/// `capacity_slabs` physical VRAM slots starting at `vram_base_addr`.
pub const VramSlabPool = struct {
    allocator: Allocator,
    vram_base_addr: u64,
    slab_bytes: u64,
    total_logical_slabs: u32,
    capacity_slabs: u32,
    active_slabs: u32,
    sticky_slabs: u32 = 0,
    num_groups: u32,
    slabs_per_group: u32,

    /// Host mirror of device `d_res_buf[logical_id]`: `-1` if evicted, else physical slot `0..active_slabs-1`.
    residency: []i32,
    /// Host mirror of device `slot_off_buf[slot]`: byte offset `slot * slab_bytes`.
    slot_offsets: []u64,
    /// Reverse map: `slot_owner[slot]` = owning `logical_id`, or `-1` if slot is free.
    slot_owner: []i32,
    /// Pin ref-count per physical slot (`> 0` prevents eviction).
    slot_pin: []u32,
    /// Monotonic LRU timestamp per physical slot.
    slot_last_touch: []u64,
    /// 2-bit saturating frequency counter (`0..3`) per physical slot for frequency-aware
    /// second-chance eviction (protects Zipfian hot experts from one-off cold-miss sweeps).
    slot_freq: []u8,
    /// O(1) intrusive doubly-linked LRU list over evictable occupied slots `[sticky_slabs .. active_slabs)`.
    /// `lru_head` is most-recently-used; `lru_tail` is least-recently-used (eviction candidate).
    lru_prev: []i32,
    lru_next: []i32,
    in_lru: []bool,
    lru_head: i32 = -1,
    lru_tail: i32 = -1,
    /// O(1) stack of currently free physical slots inside `[sticky_slabs .. active_slabs)`.
    free_stack: []u32,
    free_top: u32 = 0,
    /// O(1) resident slab count per logical group (e.g. per transformer layer `0..39`).
    group_resident_count: []u32,

    tick: u64 = 0,
    resident_count: u32 = 0,
    telemetry: VramPoolTelemetry = .{},

    pub fn init(
        allocator: Allocator,
        vram_base_addr: u64,
        slab_bytes: u64,
        num_groups: u32,
        slabs_per_group: u32,
        capacity_slabs: u32,
    ) VramPoolError!VramSlabPool {
        if (slab_bytes == 0 or num_groups == 0 or slabs_per_group == 0) return error.InvalidConfig;
        const total_logical = std.math.mul(u32, num_groups, slabs_per_group) catch return error.InvalidConfig;
        const max_i32_u32: u32 = @intCast(std.math.maxInt(i32));
        if (total_logical > max_i32_u32) return error.InvalidConfig;
        if (capacity_slabs == 0 or capacity_slabs > total_logical or capacity_slabs > max_i32_u32) return error.InvalidConfig;

        const residency = try allocator.alloc(i32, total_logical);
        errdefer allocator.free(residency);
        @memset(residency, -1);

        const slot_offsets = try allocator.alloc(u64, capacity_slabs);
        errdefer allocator.free(slot_offsets);
        for (slot_offsets, 0..) |*off, s| {
            off.* = @as(u64, @intCast(s)) * slab_bytes;
        }

        const slot_owner = try allocator.alloc(i32, capacity_slabs);
        errdefer allocator.free(slot_owner);
        @memset(slot_owner, -1);

        const slot_pin = try allocator.alloc(u32, capacity_slabs);
        errdefer allocator.free(slot_pin);
        @memset(slot_pin, 0);

        const slot_last_touch = try allocator.alloc(u64, capacity_slabs);
        errdefer allocator.free(slot_last_touch);
        @memset(slot_last_touch, 0);

        const slot_freq = try allocator.alloc(u8, capacity_slabs);
        errdefer allocator.free(slot_freq);
        @memset(slot_freq, 0);

        const lru_prev = try allocator.alloc(i32, capacity_slabs);
        errdefer allocator.free(lru_prev);
        @memset(lru_prev, -1);

        const lru_next = try allocator.alloc(i32, capacity_slabs);
        errdefer allocator.free(lru_next);
        @memset(lru_next, -1);

        const in_lru = try allocator.alloc(bool, capacity_slabs);
        errdefer allocator.free(in_lru);
        @memset(in_lru, false);

        const free_stack = try allocator.alloc(u32, capacity_slabs);
        errdefer allocator.free(free_stack);

        const group_resident_count = try allocator.alloc(u32, num_groups);
        errdefer allocator.free(group_resident_count);
        @memset(group_resident_count, 0);

        var self: VramSlabPool = .{
            .allocator = allocator,
            .vram_base_addr = vram_base_addr,
            .slab_bytes = slab_bytes,
            .total_logical_slabs = total_logical,
            .capacity_slabs = capacity_slabs,
            .active_slabs = capacity_slabs,
            .num_groups = num_groups,
            .slabs_per_group = slabs_per_group,
            .residency = residency,
            .slot_offsets = slot_offsets,
            .slot_owner = slot_owner,
            .slot_pin = slot_pin,
            .slot_last_touch = slot_last_touch,
            .slot_freq = slot_freq,
            .lru_prev = lru_prev,
            .lru_next = lru_next,
            .in_lru = in_lru,
            .free_stack = free_stack,
            .group_resident_count = group_resident_count,
        };
        self.rebuildEvictableState();
        return self;
    }

    pub fn deinit(self: *VramSlabPool) void {
        self.allocator.free(self.residency);
        self.allocator.free(self.slot_offsets);
        self.allocator.free(self.slot_owner);
        self.allocator.free(self.slot_pin);
        self.allocator.free(self.slot_last_touch);
        self.allocator.free(self.slot_freq);
        self.allocator.free(self.lru_prev);
        self.allocator.free(self.lru_next);
        self.allocator.free(self.in_lru);
        self.allocator.free(self.free_stack);
        self.allocator.free(self.group_resident_count);
        self.residency = &.{};
        self.slot_offsets = &.{};
        self.slot_owner = &.{};
        self.slot_pin = &.{};
        self.slot_last_touch = &.{};
        self.slot_freq = &.{};
        self.lru_prev = &.{};
        self.lru_next = &.{};
        self.in_lru = &.{};
        self.free_stack = &.{};
        self.group_resident_count = &.{};
        self.lru_head = -1;
        self.lru_tail = -1;
        self.free_top = 0;
        self.resident_count = 0;
    }

    inline fn lruRemove(self: *VramSlabPool, slot: u32) void {
        if (!self.in_lru[slot]) return;
        const p = self.lru_prev[slot];
        const n = self.lru_next[slot];
        if (p >= 0) {
            self.lru_next[@intCast(p)] = n;
        } else {
            self.lru_head = n;
        }
        if (n >= 0) {
            self.lru_prev[@intCast(n)] = p;
        } else {
            self.lru_tail = p;
        }
        self.lru_prev[slot] = -1;
        self.lru_next[slot] = -1;
        self.in_lru[slot] = false;
    }

    inline fn lruPushFront(self: *VramSlabPool, slot: u32) void {
        std.debug.assert(!self.in_lru[slot]);
        const s_i32: i32 = @intCast(slot);
        self.lru_prev[slot] = -1;
        self.lru_next[slot] = self.lru_head;
        if (self.lru_head >= 0) {
            self.lru_prev[@intCast(self.lru_head)] = s_i32;
        } else {
            self.lru_tail = s_i32;
        }
        self.lru_head = s_i32;
        self.in_lru[slot] = true;
    }

    inline fn lruMoveToFront(self: *VramSlabPool, slot: u32) void {
        if (!self.in_lru[slot]) return;
        if (self.lru_head == @as(i32, @intCast(slot))) return;
        self.lruRemove(slot);
        self.lruPushFront(slot);
    }

    /// Rebuild `free_stack` and the intrusive LRU list for the evictable window
    /// `[sticky_slabs .. active_slabs)` ordered by `slot_last_touch` (oldest at `lru_tail`,
    /// lowest slot index tie-break). Runs on state transitions (`init`, `populateInitial`,
    /// `setStickyPrefix`, `restoreSlot1to1` into a free evictable slot, and `assignContiguousGroup`)
    /// and sorts the evictable window (`O(W log W)`).
    fn rebuildEvictableState(self: *VramSlabPool) void {
        @memset(self.lru_prev, -1);
        @memset(self.lru_next, -1);
        @memset(self.in_lru, false);
        self.lru_head = -1;
        self.lru_tail = -1;
        self.free_top = 0;

        // Push free slots in descending order so lowest free slot index pops first.
        var rev: usize = self.active_slabs;
        while (rev > self.sticky_slabs) {
            rev -= 1;
            const s: u32 = @intCast(rev);
            if (self.slot_owner[s] < 0) {
                self.free_stack[self.free_top] = s;
                self.free_top += 1;
            }
        }

        // Collect occupied slots in `[sticky_slabs .. active_slabs)` into temporary tail of
        // `free_stack` (disjoint from `0..free_top`) and sort by `(slot_last_touch, slot)` ascending
        // so pushing in ascending order puts oldest at `lru_tail` and newest at `lru_head`.
        const occ_start: usize = self.free_top;
        var occ_len: usize = 0;
        for (self.sticky_slabs..self.active_slabs) |s_usize| {
            const s: u32 = @intCast(s_usize);
            if (self.slot_owner[s] >= 0) {
                self.free_stack[occ_start + occ_len] = s;
                occ_len += 1;
            }
        }
        const occ = self.free_stack[occ_start .. occ_start + occ_len];
        const Ctx = struct {
            touch: []const u64,
            pub fn lessThan(ctx: @This(), a: u32, b: u32) bool {
                const ta = ctx.touch[a];
                const tb = ctx.touch[b];
                if (ta != tb) return ta < tb;
                return a < b;
            }
        };
        std.mem.sortUnstable(u32, occ, Ctx{ .touch = self.slot_last_touch }, Ctx.lessThan);
        for (occ) |s| {
            self.lruPushFront(s);
        }
    }

    /// Populate the first `count` logical slabs (`0..count-1`) 1:1 into physical slots `0..count-1`.
    /// Must be called on a fresh/empty pool at load time after bulk-uploading the initial prefix.
    pub fn populateInitial(self: *VramSlabPool, count: u32) VramPoolError!void {
        if (count > self.active_slabs) return error.InvalidConfig;
        @memset(self.residency, -1);
        @memset(self.slot_owner, -1);
        @memset(self.slot_pin, 0);
        @memset(self.slot_last_touch, 0);
        @memset(self.slot_freq, 0);
        @memset(self.group_resident_count, 0);
        self.resident_count = 0;
        self.tick = 0;

        for (0..count) |i| {
            const id: u32 = @intCast(i);
            self.tick += 1;
            self.residency[id] = @intCast(id);
            self.slot_owner[id] = @intCast(id);
            self.slot_last_touch[id] = self.tick;
            self.group_resident_count[id / self.slabs_per_group] += 1;
            self.resident_count += 1;
        }
        self.rebuildEvictableState();
    }

    /// Protect physical slots `[0 .. sticky_slabs)` as permanently resident (never evicted by
    /// `acquireOrEvict`), preventing Belady sequential-scan thrashing across multi-chunk prefill
    /// while leaving `[sticky_slabs .. active_slabs)` as the dynamic LRU window for spilled groups.
    /// Fails closed if `sticky_slabs >= active_slabs`.
    pub fn setStickyPrefix(self: *VramSlabPool, sticky_slabs: u32) VramPoolError!void {
        if (sticky_slabs >= self.active_slabs) return error.InvalidConfig;
        if (self.sticky_slabs == sticky_slabs) return;
        self.sticky_slabs = sticky_slabs;
        self.rebuildEvictableState();
    }

    /// Self-healing 1:1 prefix restore: ensures physical `slot` (`< active_slabs`) maps logical
    /// slab `slot`. Returns `false` if already mapped 1:1 (zero DMA needed), or `true` after
    /// updating residency/LRU metadata (caller must H2D-stream logical slab `slot` into
    /// `slotDeviceAddr(slot)`). Fails closed if `slot` or `slot`'s prior resident location is pinned.
    pub fn restoreSlot1to1(self: *VramSlabPool, slot: u32) VramPoolError!bool {
        if (slot >= self.active_slabs) return error.InvalidSlabId;
        const target_id: u32 = slot;
        if (self.slot_owner[slot] == @as(i32, @intCast(target_id))) return false;
        if (self.slot_pin[slot] > 0) return error.CannotEvictPinned;

        // If `target_id` is currently residing in some other physical slot, vacate that slot first
        // so residency stays strictly 1-to-1 with no duplicate owners.
        const prev_loc = self.residency[target_id];
        if (prev_loc >= 0) {
            const other: u32 = @intCast(prev_loc);
            if (self.slot_pin[other] > 0) return error.CannotEvictPinned;
            self.lruRemove(other);
            self.slot_owner[other] = -1;
            self.slot_last_touch[other] = 0;
            self.slot_freq[other] = 0;
            self.residency[target_id] = -1;
            self.group_resident_count[target_id / self.slabs_per_group] -= 1;
            self.resident_count -= 1;
            if (other >= self.sticky_slabs and other < self.active_slabs) {
                self.free_stack[self.free_top] = other;
                self.free_top += 1;
            }
        }

        // Evict any foreign logical slab currently occupying `slot`.
        const was_free = (self.slot_owner[slot] < 0);
        if (!was_free) {
            const old_id: u32 = @intCast(self.slot_owner[slot]);
            self.lruRemove(slot);
            self.residency[old_id] = -1;
            self.group_resident_count[old_id / self.slabs_per_group] -= 1;
            self.resident_count -= 1;
            self.telemetry.evictions += 1;
        }

        self.tick += 1;
        self.slot_owner[slot] = @intCast(target_id);
        self.slot_last_touch[slot] = self.tick;
        self.slot_freq[slot] = 0;
        self.residency[target_id] = @intCast(slot);
        self.group_resident_count[target_id / self.slabs_per_group] += 1;
        self.resident_count += 1;
        self.telemetry.misses += 1;
        self.telemetry.promotions += 1;
        if (was_free and slot >= self.sticky_slabs) {
            self.rebuildEvictableState();
        } else if (slot >= self.sticky_slabs and slot < self.active_slabs) {
            self.lruPushFront(slot);
        }
        return true;
    }

    /// Bulk-map all `slabs_per_group` slabs of `group_id` into the contiguous physical window
    /// `[start_slot .. start_slot + slabs_per_group)` for double-buffered contiguous prefill DMA.
    /// Keeps `residency`, `slot_owner`, `group_resident_count`, and the intrusive LRU list 100%
    /// coherent so decode can immediately resume global LRU without rebuilding.
    pub fn assignContiguousGroup(self: *VramSlabPool, group_id: u32, start_slot: u32) VramPoolError!void {
        if (group_id >= self.num_groups) return error.InvalidGroupId;
        if (start_slot < self.sticky_slabs) return error.InvalidConfig;
        const end_slot = std.math.add(u32, start_slot, self.slabs_per_group) catch return error.InvalidConfig;
        if (end_slot > self.active_slabs) return error.InvalidConfig;

        const base_id = group_id * self.slabs_per_group;
        // Pre-validate pins across both target slots and any current resident slots of `group_id`.
        for (start_slot..end_slot) |s| {
            if (self.slot_pin[s] > 0) return error.CannotEvictPinned;
        }
        for (0..self.slabs_per_group) |i| {
            const loc = self.residency[base_id + @as(u32, @intCast(i))];
            if (loc >= 0 and self.slot_pin[@intCast(loc)] > 0) return error.CannotEvictPinned;
        }

        // First vacate any slots where slabs of `group_id` currently sit (prevents self-aliasing).
        for (0..self.slabs_per_group) |i| {
            const lid = base_id + @as(u32, @intCast(i));
            const loc = self.residency[lid];
            if (loc >= 0) {
                const old_s: u32 = @intCast(loc);
                self.lruRemove(old_s);
                self.slot_owner[old_s] = -1;
                self.slot_last_touch[old_s] = 0;
                self.slot_freq[old_s] = 0;
                self.residency[lid] = -1;
                self.group_resident_count[group_id] -= 1;
                self.resident_count -= 1;
            }
        }

        // Evict any remaining foreign owners in `[start_slot .. end_slot)` and install `group_id`.
        for (0..self.slabs_per_group) |i| {
            const s: u32 = start_slot + @as(u32, @intCast(i));
            const lid: u32 = base_id + @as(u32, @intCast(i));
            if (self.slot_owner[s] >= 0) {
                const old_id: u32 = @intCast(self.slot_owner[s]);
                self.lruRemove(s);
                self.residency[old_id] = -1;
                self.group_resident_count[old_id / self.slabs_per_group] -= 1;
                self.resident_count -= 1;
                self.telemetry.evictions += 1;
            }
            self.tick += 1;
            self.slot_owner[s] = @intCast(lid);
            self.slot_last_touch[s] = self.tick;
            self.slot_freq[s] = 0;
            self.residency[lid] = @intCast(s);
            self.group_resident_count[group_id] += 1;
            self.resident_count += 1;
            self.telemetry.misses += 1;
            self.telemetry.promotions += 1;
        }
        self.rebuildEvictableState();
    }

    /// O(1) lookup returning the physical VRAM slot for `logical_id`, or `null` if evicted.
    pub fn lookup(self: *const VramSlabPool, logical_id: u32) ?u32 {
        if (logical_id >= self.total_logical_slabs) return null;
        const slot = self.residency[logical_id];
        if (slot < 0) return null;
        return @intCast(slot);
    }

    /// Compute the 64-bit GPU device address for physical `slot`.
    pub fn slotDeviceAddr(self: *const VramSlabPool, slot: u32) u64 {
        return self.vram_base_addr + self.slot_offsets[slot];
    }

    /// O(1) check returning `true` iff every slab in `group_id` (e.g. all 256 experts of a layer)
    /// is currently resident in VRAM — allowing the executor to skip host syncs for that layer.
    pub fn isGroupFullyResident(self: *const VramSlabPool, group_id: u32) bool {
        if (group_id >= self.num_groups) return false;
        return self.group_resident_count[group_id] == self.slabs_per_group;
    }

    /// Increment pin count on a resident logical slab so it cannot be evicted.
    pub fn pin(self: *VramSlabPool, logical_id: u32) bool {
        const slot = self.lookup(logical_id) orelse return false;
        self.slot_pin[slot] +|= 1;
        return true;
    }

    /// Clear all pins across all physical slots.
    pub fn unpinAll(self: *VramSlabPool) void {
        @memset(self.slot_pin, 0);
    }

    /// Roll back a failed slab fill after `acquireOrEvict` returned `.miss_promote = .{ .slot = slot }`.
    /// Marks the logical slab absent (`residency[lid] = -1`), clears `slot_owner[slot] = -1`,
    /// removes `slot` from the LRU list, and returns `slot` to `free_stack` if it belongs to the
    /// evictable window. Fails closed if `slot` is out of range, already empty, or pinned.
    pub fn abortPromote(self: *VramSlabPool, slot: u32) VramPoolError!void {
        if (slot >= self.active_slabs) return error.InvalidSlabId;
        const owner = self.slot_owner[slot];
        if (owner < 0) return error.InvalidConfig;
        if (self.slot_pin[slot] > 0) return error.CannotEvictPinned;

        const lid: u32 = @intCast(owner);
        self.lruRemove(slot);
        self.residency[lid] = -1;
        self.slot_owner[slot] = -1;
        self.slot_last_touch[slot] = 0;
        self.slot_freq[slot] = 0;
        self.group_resident_count[lid / self.slabs_per_group] -= 1;
        self.resident_count -= 1;
        if (slot >= self.sticky_slabs and slot < self.active_slabs) {
            self.free_stack[self.free_top] = slot;
            self.free_top += 1;
        }
    }

    /// Access `logical_id`:
    /// - If resident: refreshes LRU tick, increments `hits`, and returns `.{ .hit = slot }`.
    /// - If absent: increments `misses` & `promotions`, assigns a free slot or evicts an unpinned
    ///   slot from `[sticky_slabs .. active_slabs)` using frequency-aware second-chance LRU,
    ///   updates host residency & group counts, and returns `.{ .miss_promote = .{ .slot, .evicted_logical_id } }`.
    ///   If the caller's H2D copy fails, it must call `abortPromote(slot)` so subsequent lookups do
    ///   not observe stale bytes.
    /// - Fails closed with `error.AllSlotsPinned` if every active evictable slot is pinned.
    pub fn acquireOrEvict(self: *VramSlabPool, logical_id: u32) VramPoolError!AcquireOutcome {
        if (logical_id >= self.total_logical_slabs) return error.InvalidSlabId;

        self.tick += 1;
        const now = self.tick;

        const existing = self.residency[logical_id];
        if (existing >= 0) {
            const slot: u32 = @intCast(existing);
            self.slot_last_touch[slot] = now;
            if (self.slot_freq[slot] < 3) self.slot_freq[slot] += 1;
            self.lruMoveToFront(slot);
            self.telemetry.hits += 1;
            return .{ .hit = slot };
        }

        self.telemetry.misses += 1;

        // O(1) free-slot pop, else scan from `lru_tail` past pinned slots with up to 8 second-chance
        // rotations for unpinned hot slots (`slot_freq > 0`) so one-off cold experts (`slot_freq == 0`)
        // are evicted first.
        const slot: u32 = if (self.free_top > 0) blk_free: {
            self.free_top -= 1;
            break :blk_free self.free_stack[self.free_top];
        } else blk_lru: {
            var second_chances: u32 = 0;
            const orig_head = self.lru_head;
            var cur = self.lru_tail;
            while (cur >= 0) {
                const s: u32 = @intCast(cur);
                const prev_node = self.lru_prev[s];
                const reached_orig_head = (cur == orig_head);
                if (self.slot_pin[s] == 0) {
                    if (self.slot_freq[s] == 0) break :blk_lru s;
                    if (second_chances < 8) {
                        self.slot_freq[s] -= 1;
                        self.slot_last_touch[s] = now;
                        self.lruMoveToFront(s);
                        second_chances += 1;
                    } else {
                        break :blk_lru s;
                    }
                }
                if (reached_orig_head) break;
                cur = prev_node;
            }
            // All scanned unpinned candidates received a second chance; pick current unpinned tail.
            var cur2 = self.lru_tail;
            while (cur2 >= 0) {
                const s: u32 = @intCast(cur2);
                if (self.slot_pin[s] == 0) break :blk_lru s;
                cur2 = self.lru_prev[s];
            }
            return error.AllSlotsPinned;
        };

        var evicted_id: ?u32 = null;
        if (self.slot_owner[slot] >= 0) {
            const old_id: u32 = @intCast(self.slot_owner[slot]);
            self.lruRemove(slot);
            self.residency[old_id] = -1;
            self.group_resident_count[old_id / self.slabs_per_group] -= 1;
            self.resident_count -= 1;
            self.telemetry.evictions += 1;
            evicted_id = old_id;
        }

        self.slot_owner[slot] = @intCast(logical_id);
        self.slot_last_touch[slot] = now;
        self.slot_freq[slot] = 0;
        self.residency[logical_id] = @intCast(slot);
        self.group_resident_count[logical_id / self.slabs_per_group] += 1;
        self.resident_count += 1;
        self.lruPushFront(slot);
        self.telemetry.promotions += 1;

        return .{
            .miss_promote = .{
                .slot = slot,
                .evicted_logical_id = evicted_id,
            },
        };
    }
};
