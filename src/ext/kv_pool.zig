//! `quicksilver.ext.KvPool` — High-Level Paged KV Cache Pool Manager.
//!
//! Pre-allocates paged K/V GPU buffers `[num_pages, page_size, hkv, head_dim]` per attention layer,
//! and owns page validity (`PageTable`: allocation state, owning slot ID, monotonic generation,
//! and in-flight GPU pin counts) so every paged KV entry point verifies leases against the pool.

const std = @import("std");
const types = @import("../types.zig");
const device = @import("../device.zig");
const buffer = @import("../buffer.zig");
const Error = types.Error;
const DType = types.DType;
const Tensor = types.Tensor;
const Buffer = buffer.Buffer;

/// Sentinel owner tag for a free (unallocated) physical page.
pub const unowned_page: u32 = std.math.maxInt(u32);
/// Sentinel owner tag for legacy `allocPage()` calls; never matches any valid `PagedSequence.slot_id`.
pub const anonymous_slot: u32 = std.math.maxInt(u32) - 1;

pub fn isValidSlotId(slot_id: u32) bool {
    return slot_id != unowned_page and slot_id != anonymous_slot;
}

/// Lease token returned by `allocPageForSlot`: binds a physical page to its pool-owned generation.
pub const PageLease = struct {
    page_id: u32,
    generation: u64,
};

/// Single owner of physical page validity: allocation state, slot owner, generation, and pin count.
/// Usable standalone in headless tests and embedded inside `KvPool`.
pub const PageTable = struct {
    allocator: std.mem.Allocator,
    num_pages: u32,
    free_stack: []u32,
    in_use: []bool,
    page_owners: []u32,
    page_generations: []u64,
    pin_counts: []u32,
    free_top: usize,

    pub fn init(allocator: std.mem.Allocator, num_pages: u32) Error!PageTable {
        if (num_pages == 0 or num_pages > std.math.maxInt(i32)) return Error.InvalidShape;

        const free_stack = allocator.alloc(u32, num_pages) catch return Error.OutOfMemory;
        errdefer allocator.free(free_stack);
        const in_use = allocator.alloc(bool, num_pages) catch return Error.OutOfMemory;
        errdefer allocator.free(in_use);
        const page_owners = allocator.alloc(u32, num_pages) catch return Error.OutOfMemory;
        errdefer allocator.free(page_owners);
        const page_generations = allocator.alloc(u64, num_pages) catch return Error.OutOfMemory;
        errdefer allocator.free(page_generations);
        const pin_counts = allocator.alloc(u32, num_pages) catch return Error.OutOfMemory;

        @memset(in_use, false);
        @memset(page_owners, unowned_page);
        @memset(page_generations, 1);
        @memset(pin_counts, 0);
        // Push pages in reverse so pop() hands out 0, 1, 2, ... sequentially.
        for (0..num_pages) |i| {
            free_stack[i] = @intCast(num_pages - 1 - i);
        }

        return .{
            .allocator = allocator,
            .num_pages = num_pages,
            .free_stack = free_stack,
            .in_use = in_use,
            .page_owners = page_owners,
            .page_generations = page_generations,
            .pin_counts = pin_counts,
            .free_top = num_pages,
        };
    }

    pub fn deinit(self: *PageTable) void {
        self.allocator.free(self.free_stack);
        self.allocator.free(self.in_use);
        self.allocator.free(self.page_owners);
        self.allocator.free(self.page_generations);
        self.allocator.free(self.pin_counts);
    }

    pub fn freePageCount(self: PageTable) usize {
        return self.free_top;
    }

    pub fn isPageAllocated(self: PageTable, page_id: u32) bool {
        if (page_id >= self.num_pages) return false;
        return self.in_use[page_id];
    }

    pub fn pageOwner(self: PageTable, page_id: u32) u32 {
        if (page_id >= self.num_pages) return unowned_page;
        return self.page_owners[page_id];
    }

    pub fn pageGeneration(self: PageTable, page_id: u32) u64 {
        if (page_id >= self.num_pages) return 0;
        return self.page_generations[page_id];
    }

    pub fn isPagePinned(self: PageTable, page_id: u32) bool {
        if (page_id >= self.num_pages) return false;
        return self.pin_counts[page_id] > 0;
    }

    /// Allocate a physical page owned by `slot_id` and return its generation-stamped lease.
    pub fn allocPageForSlot(self: *PageTable, slot_id: u32) Error!PageLease {
        if (!isValidSlotId(slot_id)) return Error.InvalidShape;
        if (self.free_top == 0) return Error.ArenaOutOfMemory;
        const id = self.free_stack[self.free_top - 1];
        if (self.pin_counts[id] != 0 or self.in_use[id]) return Error.UnsupportedOperation;
        self.free_top -= 1;
        self.in_use[id] = true;
        self.page_owners[id] = slot_id;
        return .{ .page_id = id, .generation = self.page_generations[id] };
    }

    /// Free a slot-owned page. Requires matching `slot_id`, matching pool `generation`, and zero active pins.
    /// Bumps the page's generation so any stale lease fails validation even after reallocation.
    pub fn freePageForSlot(self: *PageTable, lease: PageLease, slot_id: u32) Error!void {
        try self.validateLease(lease, slot_id);
        const id = lease.page_id;
        if (self.pin_counts[id] != 0) return Error.UnsupportedOperation;
        if (self.free_top >= self.num_pages) return Error.UnsupportedOperation;
        self.in_use[id] = false;
        self.page_owners[id] = unowned_page;
        self.page_generations[id] += 1;
        self.free_stack[self.free_top] = id;
        self.free_top += 1;
    }

    /// Legacy untagged allocation (uses `anonymous_slot`, which never matches any `PagedSequence.slot_id`).
    pub fn allocAnonymous(self: *PageTable) Error!u32 {
        if (self.free_top == 0) return Error.ArenaOutOfMemory;
        const id = self.free_stack[self.free_top - 1];
        if (self.pin_counts[id] != 0 or self.in_use[id]) return Error.UnsupportedOperation;
        self.free_top -= 1;
        self.in_use[id] = true;
        self.page_owners[id] = anonymous_slot;
        return id;
    }

    /// Legacy release for pages allocated via `allocAnonymous()`. Rejects slot-owned, free, or pinned pages.
    pub fn freeAnonymous(self: *PageTable, page_id: u32) Error!void {
        if (page_id >= self.num_pages) return Error.InvalidShape;
        if (!self.in_use[page_id] or self.page_owners[page_id] != anonymous_slot) return Error.UnsupportedOperation;
        if (self.pin_counts[page_id] != 0) return Error.UnsupportedOperation;
        if (self.free_top >= self.num_pages) return Error.UnsupportedOperation;
        self.in_use[page_id] = false;
        self.page_owners[page_id] = unowned_page;
        self.page_generations[page_id] += 1;
        self.free_stack[self.free_top] = page_id;
        self.free_top += 1;
    }

    /// Verify that `lease` is currently allocated, owned by `slot_id`, and matches the pool's generation.
    pub fn validateLease(self: *const PageTable, lease: PageLease, slot_id: u32) Error!void {
        if (!isValidSlotId(slot_id)) return Error.InvalidShape;
        if (lease.page_id >= self.num_pages) return Error.InvalidShape;
        if (!self.in_use[lease.page_id]) return Error.InvalidShape;
        if (self.page_owners[lease.page_id] != slot_id) return Error.InvalidShape;
        if (self.page_generations[lease.page_id] != lease.generation) return Error.InvalidShape;
    }

    /// Pin a validated lease for the lifetime of an active GPU step (blocks `freePageForSlot` until unpinned).
    pub fn pin(self: *PageTable, lease: PageLease, slot_id: u32) Error!void {
        try self.validateLease(lease, slot_id);
        self.pin_counts[lease.page_id] = std.math.add(u32, self.pin_counts[lease.page_id], 1) catch return Error.InvalidShape;
    }

    /// Release one pin on `page_id` after GPU work drains or an unsubmitted step cancels.
    pub fn unpin(self: *PageTable, page_id: u32) void {
        if (page_id < self.num_pages and self.pin_counts[page_id] > 0) {
            self.pin_counts[page_id] -= 1;
        }
    }
};

pub const KvPoolConfig = struct {
    num_layers: u32,
    num_pages: u32,
    page_size: u32 = 16,
    num_kv_heads: u32,
    head_dim: u32,
    dtype: DType = .bfloat16,
};

pub const KvPool = struct {
    allocator: std.mem.Allocator,
    cfg: KvPoolConfig,
    k_bufs: []Buffer,
    v_bufs: []Buffer,
    pages: PageTable,

    pub fn init(allocator: std.mem.Allocator, dev: device.Device, cfg: KvPoolConfig) Error!KvPool {
        if (cfg.num_layers == 0 or cfg.num_pages == 0 or cfg.page_size == 0 or cfg.num_kv_heads == 0 or cfg.head_dim == 0) {
            return Error.InvalidShape;
        }
        // Validate i32 tensor dimensions upfront so `kTensor`/`kFlatTensor` and i32 slot indices never overflow.
        const total_slots_u64 = std.math.mul(u64, cfg.num_pages, cfg.page_size) catch return Error.InvalidShape;
        if (total_slots_u64 > std.math.maxInt(i32) or
            cfg.num_pages > std.math.maxInt(i32) or
            cfg.page_size > std.math.maxInt(i32) or
            cfg.num_kv_heads > std.math.maxInt(i32) or
            cfg.head_dim > std.math.maxInt(i32))
        {
            return Error.InvalidShape;
        }
        const elems_per_layer = std.math.mul(usize, @intCast(total_slots_u64), std.math.mul(usize, cfg.num_kv_heads, cfg.head_dim) catch return Error.InvalidShape) catch return Error.InvalidShape;
        const bytes_per_layer = std.math.mul(usize, elems_per_layer, cfg.dtype.byteSize()) catch return Error.InvalidShape;

        const k_bufs = allocator.alloc(Buffer, cfg.num_layers) catch return Error.OutOfMemory;
        errdefer allocator.free(k_bufs);
        const v_bufs = allocator.alloc(Buffer, cfg.num_layers) catch return Error.OutOfMemory;
        errdefer allocator.free(v_bufs);

        var allocated: usize = 0;
        errdefer for (0..allocated) |i| {
            k_bufs[i].deinit();
            v_bufs[i].deinit();
        };
        for (0..cfg.num_layers) |i| {
            k_bufs[i] = try Buffer.alloc(dev, bytes_per_layer);
            v_bufs[i] = Buffer.alloc(dev, bytes_per_layer) catch |err| {
                k_bufs[i].deinit();
                return err;
            };
            allocated = i + 1;
        }

        const pages = try PageTable.init(allocator, cfg.num_pages);
        return .{
            .allocator = allocator,
            .cfg = cfg,
            .k_bufs = k_bufs,
            .v_bufs = v_bufs,
            .pages = pages,
        };
    }

    pub fn deinit(self: *KvPool) void {
        for (self.k_bufs) |*b| b.deinit();
        for (self.v_bufs) |*b| b.deinit();
        self.allocator.free(self.k_bufs);
        self.allocator.free(self.v_bufs);
        self.pages.deinit();
    }

    pub fn freePageCount(self: KvPool) usize {
        return self.pages.freePageCount();
    }

    pub fn isPageAllocated(self: KvPool, page_id: u32) bool {
        return self.pages.isPageAllocated(page_id);
    }

    pub fn isPagePinned(self: KvPool, page_id: u32) bool {
        return self.pages.isPagePinned(page_id);
    }

    pub fn pageOwner(self: KvPool, page_id: u32) u32 {
        return self.pages.pageOwner(page_id);
    }

    pub fn pageGeneration(self: KvPool, page_id: u32) u64 {
        return self.pages.pageGeneration(page_id);
    }

    pub fn allocPageForSlot(self: *KvPool, slot_id: u32) Error!PageLease {
        return self.pages.allocPageForSlot(slot_id);
    }

    pub fn freePageForSlot(self: *KvPool, lease: PageLease, slot_id: u32) Error!void {
        return self.pages.freePageForSlot(lease, slot_id);
    }

    /// Legacy untagged allocation (`anonymous_slot`; never matches any `PagedSequence.slot_id`).
    pub fn allocPage(self: *KvPool) Error!u32 {
        return self.pages.allocAnonymous();
    }

    /// Legacy release for pages allocated via `allocPage()`. Rejects slot-owned, free, or pinned pages.
    pub fn freePage(self: *KvPool, page_id: u32) Error!void {
        return self.pages.freeAnonymous(page_id);
    }

    pub fn kTensor(self: KvPool, layer_idx: usize) Error!Tensor {
        if (layer_idx >= self.k_bufs.len) return Error.InvalidShape;
        return self.k_bufs[layer_idx].asTensor(&.{
            @intCast(self.cfg.num_pages),
            @intCast(self.cfg.page_size),
            @intCast(self.cfg.num_kv_heads),
            @intCast(self.cfg.head_dim),
        }, self.cfg.dtype);
    }

    pub fn vTensor(self: KvPool, layer_idx: usize) Error!Tensor {
        if (layer_idx >= self.v_bufs.len) return Error.InvalidShape;
        return self.v_bufs[layer_idx].asTensor(&.{
            @intCast(self.cfg.num_pages),
            @intCast(self.cfg.page_size),
            @intCast(self.cfg.num_kv_heads),
            @intCast(self.cfg.head_dim),
        }, self.cfg.dtype);
    }

    /// Flat `[total_slots, hkv, head_dim]` view for `ext.llm.ropePagedKvAppend`.
    pub fn kFlatTensor(self: KvPool, layer_idx: usize) Error!Tensor {
        if (layer_idx >= self.k_bufs.len) return Error.InvalidShape;
        return self.k_bufs[layer_idx].asTensor(&.{
            @intCast(@as(u64, self.cfg.num_pages) * @as(u64, self.cfg.page_size)),
            @intCast(self.cfg.num_kv_heads),
            @intCast(self.cfg.head_dim),
        }, self.cfg.dtype);
    }

    pub fn vFlatTensor(self: KvPool, layer_idx: usize) Error!Tensor {
        if (layer_idx >= self.v_bufs.len) return Error.InvalidShape;
        return self.v_bufs[layer_idx].asTensor(&.{
            @intCast(@as(u64, self.cfg.num_pages) * @as(u64, self.cfg.page_size)),
            @intCast(self.cfg.num_kv_heads),
            @intCast(self.cfg.head_dim),
        }, self.cfg.dtype);
    }
};
