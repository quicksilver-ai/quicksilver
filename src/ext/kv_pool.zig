//! `quicksilver.ext.KvPool` — High-Level Paged KV Cache Pool Manager.
//!
//! Pre-allocates paged K/V GPU buffers `[num_pages, page_size, hkv, head_dim]` per attention layer,
//! tracks free physical pages with runtime double-free protection, and produces flat views for
//! `ext.llm.ropePagedKvAppend` and `ext.llm.pagedGqaAttention` with zero runtime mallocs.

const std = @import("std");
const types = @import("../types.zig");
const device = @import("../device.zig");
const buffer = @import("../buffer.zig");
const Error = types.Error;
const DType = types.DType;
const Tensor = types.Tensor;
const Buffer = buffer.Buffer;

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
    free_stack: []u32,
    in_use: []bool,
    free_top: usize,
    mu: std.c.pthread_mutex_t = std.c.PTHREAD_MUTEX_INITIALIZER,
    released: bool = false,

    pub fn init(allocator: std.mem.Allocator, dev: device.Device, cfg: KvPoolConfig) Error!KvPool {
        if (cfg.num_layers == 0 or cfg.num_pages == 0 or cfg.page_size == 0 or cfg.num_kv_heads == 0 or cfg.head_dim == 0) {
            return Error.InvalidShape;
        }
        // Validate i32 tensor dimensions upfront so `kTensor`/`kFlatTensor` can never overflow.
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
        if (elems_per_layer > std.math.maxInt(i64)) return Error.InvalidShape;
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

        const free_stack = allocator.alloc(u32, cfg.num_pages) catch return Error.OutOfMemory;
        errdefer allocator.free(free_stack);
        const in_use = allocator.alloc(bool, cfg.num_pages) catch return Error.OutOfMemory;
        @memset(in_use, false);
        // Push pages in reverse so pop() hands out 0, 1, 2, ... sequentially.
        for (0..cfg.num_pages) |i| {
            free_stack[i] = @intCast(cfg.num_pages - 1 - i);
        }

        return .{
            .allocator = allocator,
            .cfg = cfg,
            .k_bufs = k_bufs,
            .v_bufs = v_bufs,
            .free_stack = free_stack,
            .in_use = in_use,
            .free_top = cfg.num_pages,
        };
    }

    pub fn makeResident(
        self: *const KvPool,
        queue_raw: ?*anyopaque,
        make_resident_fn: ?*const fn (?*anyopaque, *anyopaque) void,
    ) void {
        const fn_ptr = make_resident_fn orelse return;
        for (self.k_bufs) |b| fn_ptr(queue_raw, b.raw);
        for (self.v_bufs) |b| fn_ptr(queue_raw, b.raw);
    }

    pub fn evictFromResidency(
        self: *const KvPool,
        queue_raw: ?*anyopaque,
        evict_resident_fn: ?*const fn (?*anyopaque, *anyopaque) void,
    ) void {
        const fn_ptr = evict_resident_fn orelse return;
        for (self.k_bufs) |b| fn_ptr(queue_raw, b.raw);
        for (self.v_bufs) |b| fn_ptr(queue_raw, b.raw);
    }

    pub fn deinit(self: *KvPool) void {
        if (self.released) return;
        self.released = true;
        for (self.k_bufs) |*b| b.deinit();
        for (self.v_bufs) |*b| b.deinit();
        if (self.k_bufs.len > 0) self.allocator.free(self.k_bufs);
        if (self.v_bufs.len > 0) self.allocator.free(self.v_bufs);
        if (self.free_stack.len > 0) self.allocator.free(self.free_stack);
        if (self.in_use.len > 0) self.allocator.free(self.in_use);
        self.k_bufs = &.{};
        self.v_bufs = &.{};
        self.free_stack = &.{};
        self.in_use = &.{};
        self.free_top = 0;
        _ = std.c.pthread_mutex_destroy(&self.mu);
    }

    pub fn freePageCount(self: *KvPool) usize {
        _ = std.c.pthread_mutex_lock(&self.mu);
        defer _ = std.c.pthread_mutex_unlock(&self.mu);
        return self.free_top;
    }

    pub fn isPageAllocated(self: *KvPool, page_id: u32) bool {
        _ = std.c.pthread_mutex_lock(&self.mu);
        defer _ = std.c.pthread_mutex_unlock(&self.mu);
        if (page_id >= self.in_use.len) return false;
        return self.in_use[page_id];
    }

    pub fn allocPage(self: *KvPool) Error!u32 {
        _ = std.c.pthread_mutex_lock(&self.mu);
        defer _ = std.c.pthread_mutex_unlock(&self.mu);
        if (self.free_top == 0) return Error.ArenaOutOfMemory;
        self.free_top -= 1;
        const id = self.free_stack[self.free_top];
        self.in_use[id] = true;
        return id;
    }

    /// Runtime-checked thread-safe page release: rejects out-of-range IDs and double-frees cleanly
    /// instead of corrupting `free_stack`.
    pub fn freePage(self: *KvPool, page_id: u32) Error!void {
        _ = std.c.pthread_mutex_lock(&self.mu);
        defer _ = std.c.pthread_mutex_unlock(&self.mu);
        if (page_id >= self.in_use.len) return Error.InvalidShape;
        if (!self.in_use[page_id]) return Error.UnsupportedOperation;
        if (self.free_top >= self.free_stack.len) return Error.UnsupportedOperation;
        self.in_use[page_id] = false;
        self.free_stack[self.free_top] = page_id;
        self.free_top += 1;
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
