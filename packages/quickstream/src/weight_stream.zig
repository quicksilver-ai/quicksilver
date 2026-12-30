//! Weight Streaming Primitives for `quickstream`:
//! - `LayerPrefetchPlan`: per-layer byte-range table + page-aligned `fsopen` `madvise` hints.
//! - `WindowStreamer`: deterministic sliding-window prefetch/eviction state machine bounded by `max_resident_bytes`.

const std = @import("std");
const fsopen = @import("fsopen");

const Allocator = std.mem.Allocator;

pub const MadviseError = fsopen.MadviseError;

pub const PlanError = error{
    DuplicateLayer,
    OutOfMemory,
};

pub const WindowError = error{
    InvalidLayer,
    OutOfMemory,
};

/// Contiguous byte range inside a weight mapping belonging to a single transformer layer.
pub const LayerRange = struct {
    layer_id: u32,
    offset: usize,
    len: usize,
};

pub const AlignedRange = fsopen.AlignedRange;
pub const computeMadviseRange = fsopen.computeMadviseRange;

/// Per-layer byte-range plan and OS page-cache advisory helper for mmap-backed weight files.
pub const LayerPrefetchPlan = struct {
    allocator: Allocator,
    ranges: std.ArrayListUnmanaged(LayerRange) = .empty,

    pub fn init(allocator: Allocator) LayerPrefetchPlan {
        return .{ .allocator = allocator };
    }

    pub fn deinit(self: *LayerPrefetchPlan) void {
        self.ranges.deinit(self.allocator);
    }

    /// Append a layer byte range to the prefetch plan.
    /// Rejects duplicate `layer_id` entries with `error.DuplicateLayer`.
    pub fn addLayer(self: *LayerPrefetchPlan, layer_id: u32, offset: usize, len: usize) PlanError!void {
        if (self.rangeForLayer(layer_id) != null) return error.DuplicateLayer;
        try self.ranges.append(self.allocator, .{
            .layer_id = layer_id,
            .offset = offset,
            .len = len,
        });
    }

    /// Look up the byte range registered for `layer_id`.
    pub fn rangeForLayer(self: *const LayerPrefetchPlan, layer_id: u32) ?LayerRange {
        for (self.ranges.items) |r| {
            if (r.layer_id == layer_id) return r;
        }
        return null;
    }

    pub fn layerCount(self: *const LayerPrefetchPlan) usize {
        return self.ranges.items.len;
    }

    pub fn totalBytes(self: *const LayerPrefetchPlan) usize {
        var acc: usize = 0;
        for (self.ranges.items) |r| {
            acc +|= r.len;
        }
        return acc;
    }

    /// Issue a page-aligned `MADV_WILLNEED` hint for `[base_ptr + offset, base_ptr + offset + len)`.
    /// Safe no-op when `len == 0`.
    pub fn adviseWillNeed(base_ptr: [*]const u8, offset: usize, len: usize) MadviseError!void {
        return fsopen.adviseWillNeed(base_ptr, offset, len);
    }

    /// Issue a page-aligned `MADV_DONTNEED` hint for `[base_ptr + offset, base_ptr + offset + len)`.
    /// Safe no-op when `len == 0`.
    pub fn adviseDontNeed(base_ptr: [*]const u8, offset: usize, len: usize) MadviseError!void {
        return fsopen.adviseDontNeed(base_ptr, offset, len);
    }

    /// Issue `MADV_WILLNEED` for a registered `layer_id` (no-op if unregistered or zero-length).
    pub fn adviseLayerWillNeed(self: *const LayerPrefetchPlan, base_ptr: [*]const u8, layer_id: u32) MadviseError!void {
        const r = self.rangeForLayer(layer_id) orelse return;
        return fsopen.adviseWillNeed(base_ptr, r.offset, r.len);
    }

    /// Issue `MADV_DONTNEED` for a registered `layer_id` (no-op if unregistered or zero-length).
    pub fn adviseLayerDontNeed(self: *const LayerPrefetchPlan, base_ptr: [*]const u8, layer_id: u32) MadviseError!void {
        const r = self.rangeForLayer(layer_id) orelse return;
        return fsopen.adviseDontNeed(base_ptr, r.offset, r.len);
    }
};

/// Result of `WindowStreamer.advanceToLayer`: lists of layer IDs to evict and prefetch.
pub const WindowStep = struct {
    allocator: Allocator,
    /// Layer IDs to prefetch (in ascending window order starting at the active layer).
    prefetch: []u32,
    /// Layer IDs evicted to stay within `max_resident_bytes` (in deterministic LRU order).
    evict: []u32,

    pub fn deinit(self: *WindowStep) void {
        self.allocator.free(self.prefetch);
        self.allocator.free(self.evict);
        self.prefetch = &.{};
        self.evict = &.{};
    }
};

const WindowLayerState = struct {
    layer_id: u32,
    byte_len: usize,
    resident: bool = false,
    last_touch: u64 = 0,
};

/// Deterministic sliding-window layer streamer that decides which layers to prefetch
/// and which resident layers to evict as inference advances through layers `0..L-1`.
pub const WindowStreamer = struct {
    allocator: Allocator,
    layers: []WindowLayerState,
    active_layer: u32 = 0,
    lookahead: usize,
    resident_bytes: usize = 0,
    max_resident_bytes: usize,
    tick: u64 = 0,

    pub fn init(
        allocator: Allocator,
        plan: *const LayerPrefetchPlan,
        lookahead: usize,
        max_resident_bytes: usize,
    ) Allocator.Error!WindowStreamer {
        const layers = try allocator.alloc(WindowLayerState, plan.ranges.items.len);
        for (plan.ranges.items, 0..) |r, idx| {
            layers[idx] = .{
                .layer_id = r.layer_id,
                .byte_len = r.len,
                .resident = false,
                .last_touch = 0,
            };
        }
        return .{
            .allocator = allocator,
            .layers = layers,
            .active_layer = if (layers.len > 0) layers[0].layer_id else 0,
            .lookahead = lookahead,
            .resident_bytes = 0,
            .max_resident_bytes = max_resident_bytes,
            .tick = 0,
        };
    }

    pub fn deinit(self: *WindowStreamer) void {
        self.allocator.free(self.layers);
        self.layers = &.{};
        self.resident_bytes = 0;
    }

    fn findLayerIndex(self: *const WindowStreamer, layer_id: u32) ?usize {
        for (self.layers, 0..) |st, idx| {
            if (st.layer_id == layer_id) return idx;
        }
        return null;
    }

    /// Advance the streamer to `layer`, returning which layers must be evicted to respect
    /// `max_resident_bytes` and which layers in `[layer, layer + lookahead]` should be prefetched.
    ///
    /// Invariants:
    /// - `self.resident_bytes <= self.max_resident_bytes` always holds on return.
    /// - `step.evict` and `step.prefetch` are strictly disjoint.
    /// - Strong exception safety: on OOM, `self.layers` and `self.resident_bytes` remain unchanged.
    pub fn advanceToLayer(self: *WindowStreamer, layer: u32) WindowError!WindowStep {
        const active_idx = self.findLayerIndex(layer) orelse return error.InvalidLayer;
        const win_end = @min(self.layers.len, active_idx +| self.lookahead +| 1);

        const SimLayer = struct {
            layer_id: u32,
            byte_len: usize,
            resident: bool,
            last_touch: u64,
            evicted_this_step: bool = false,
        };

        const sim = try self.allocator.alloc(SimLayer, self.layers.len);
        defer self.allocator.free(sim);
        var init_resident_count: usize = 0;
        for (self.layers, 0..) |st, idx| {
            sim[idx] = .{
                .layer_id = st.layer_id,
                .byte_len = st.byte_len,
                .resident = st.resident,
                .last_touch = st.last_touch,
            };
            if (st.resident) init_resident_count += 1;
        }

        // Reserve output capacities upfront so no allocations happen mid-transition.
        var prefetch_list: std.ArrayListUnmanaged(u32) = .empty;
        errdefer prefetch_list.deinit(self.allocator);
        try prefetch_list.ensureTotalCapacity(self.allocator, win_end - active_idx);

        var evict_list: std.ArrayListUnmanaged(u32) = .empty;
        errdefer evict_list.deinit(self.allocator);
        try evict_list.ensureTotalCapacity(self.allocator, init_resident_count);

        var next_resident_bytes = self.resident_bytes;
        var next_tick = self.tick;

        // Refresh timestamps for layers already resident inside the active lookahead window.
        for (active_idx..win_end) |idx| {
            if (sim[idx].resident) {
                next_tick += 1;
                sim[idx].last_touch = next_tick;
            }
        }

        // Bring each missing layer in the target window `[active_idx .. win_end)` into residency
        // in priority order (active layer first, then ascending lookahead order).
        for (active_idx..win_end) |target_idx| {
            if (sim[target_idx].resident or sim[target_idx].evicted_this_step) continue;
            const need = sim[target_idx].byte_len;
            if (need > self.max_resident_bytes) continue;

            // Pre-check whether higher-priority protected layers in `[active_idx .. target_idx)`
            // already prevent `target_idx` from fitting, so we never evict non-window layers for
            // a layer that cannot fit anyway.
            var protected_bytes: usize = 0;
            for (active_idx..target_idx) |p_idx| {
                if (sim[p_idx].resident) {
                    protected_bytes += sim[p_idx].byte_len;
                }
            }
            if (need > self.max_resident_bytes - protected_bytes) continue;

            // Evict resident layers outside `[active_idx .. target_idx]` until `need` fits.
            // Prefer evicting non-window layers in strict LRU order (oldest `last_touch`,
            // lowest index tie-break); if still short for a higher-priority layer, evict
            // farthest lookahead layers (`idx > target_idx`) furthest-first.
            while (need > self.max_resident_bytes - next_resident_bytes) {
                var victim: ?usize = null;
                var best_tick: u64 = std.math.maxInt(u64);

                for (sim, 0..) |st, idx| {
                    if (!st.resident) continue;
                    if (idx >= active_idx and idx < win_end) continue;
                    if (victim == null or st.last_touch < best_tick) {
                        best_tick = st.last_touch;
                        victim = idx;
                    }
                }

                if (victim == null) {
                    // Only layers inside `[active_idx .. win_end)` remain; evict farthest lookahead
                    // strictly beyond `target_idx` so the active / nearer layer always wins.
                    var rev_idx: usize = win_end;
                    while (rev_idx > target_idx + 1) {
                        rev_idx -= 1;
                        if (sim[rev_idx].resident) {
                            victim = rev_idx;
                            break;
                        }
                    }
                }

                const vic_idx = victim orelse break;
                sim[vic_idx].resident = false;
                sim[vic_idx].evicted_this_step = true;
                next_resident_bytes -= sim[vic_idx].byte_len;
                evict_list.appendAssumeCapacity(sim[vic_idx].layer_id);
            }

            if (need <= self.max_resident_bytes - next_resident_bytes) {
                next_tick += 1;
                sim[target_idx].resident = true;
                sim[target_idx].last_touch = next_tick;
                next_resident_bytes += need;
                prefetch_list.appendAssumeCapacity(sim[target_idx].layer_id);
            }
        }

        const prefetch_owned = try prefetch_list.toOwnedSlice(self.allocator);
        errdefer self.allocator.free(prefetch_owned);
        const evict_owned = try evict_list.toOwnedSlice(self.allocator);

        // Commit state only after all allocations succeed.
        for (sim, 0..) |st, idx| {
            self.layers[idx].resident = st.resident;
            self.layers[idx].last_touch = st.last_touch;
        }
        self.active_layer = layer;
        self.resident_bytes = next_resident_bytes;
        self.tick = next_tick;

        return .{
            .allocator = self.allocator,
            .prefetch = prefetch_owned,
            .evict = evict_owned,
        };
    }

    /// Issue OS `madvise` hints corresponding to a `WindowStep` (evictions first, then prefetches).
    pub fn applyStep(
        plan: *const LayerPrefetchPlan,
        base_ptr: [*]const u8,
        step: *const WindowStep,
    ) MadviseError!void {
        for (step.evict) |lid| {
            try plan.adviseLayerDontNeed(base_ptr, lid);
        }
        for (step.prefetch) |lid| {
            try plan.adviseLayerWillNeed(base_ptr, lid);
        }
    }

    pub fn isResident(self: *const WindowStreamer, layer_id: u32) bool {
        const idx = self.findLayerIndex(layer_id) orelse return false;
        return self.layers[idx].resident;
    }

    pub fn residentLayerCount(self: *const WindowStreamer) usize {
        var count: usize = 0;
        for (self.layers) |st| {
            if (st.resident) count += 1;
        }
        return count;
    }
};
