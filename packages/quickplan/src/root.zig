// SPDX-License-Identifier: Apache-2.0
//! `quickplan` owns the memory plan of a loaded model (#1869).
//!
//! An engine declares its parts and the size of each allocation. quickplan rounds and adds them, and gives every number that
//! leaves the engine: the `load_bytes` answer, the budget check, `memory_stats` and the check after loading.
//!
//! It allocates nothing, needs only the standard library, and holds the same rules for every backend.

const std = @import("std");

// ── Rounding: the one rule for arenas and plans ──────────────────────────────

/// Alignment of a slot in an arena. It satisfies the buffer alignment of Metal, CUDA and HIP, cache lines and 16-byte vector loads.
pub const ARENA_ALIGN: u64 = 256;
/// The smallest slot in an arena.
pub const MIN_SLOT_BYTES: u64 = 16;

fn isPageSize(n: u64) bool {
    return n != 0 and std.math.isPowerOfTwo(n);
}

/// Null if `alignment` is not a power of two, or if the result does not fit.
fn alignUp(value: u64, alignment: u64) ?u64 {
    if (!isPageSize(alignment)) return null;
    const bumped = std.math.add(u64, value, alignment - 1) catch return null;
    return bumped & ~(alignment - 1);
}

/// The bytes that an arena or a buffer of `bytes` reserves: at least one page, in whole pages. `page` is the page size of the device.
/// Null if `page` is not a power of two, or if the result does not fit.
pub fn arenaBytes(bytes: u64, page: u64) ?u64 {
    return alignUp(@max(bytes, page), page);
}

/// The slots of one arena, in the order of their allocation. `quicksilver.Arena` places its slots with this function, so a layout
/// that was added up before loading ends at the same byte as the arena.
pub const Layout = struct {
    end: u64 = 0,

    /// The offset of the next slot. Null, and no change, if it does not fit in 64 bits.
    pub fn place(self: *Layout, bytes: u64) ?u64 {
        const start = alignUp(self.end, ARENA_ALIGN) orelse return null;
        self.end = std.math.add(u64, start, @max(bytes, MIN_SLOT_BYTES)) catch return null;
        return start;
    }
};

// ── Budget ───────────────────────────────────────────────────────────────────

/// Turns `Open.memory_budget` into a budget. In that field of the engine interface, 0 means "no budget". Everywhere else in
/// quickplan, null means "no budget" and 0 means "nothing left".
pub fn budgetFromOpen(memory_budget: u64) ?u64 {
    return if (memory_budget == 0) null else memory_budget;
}

/// What a budget leaves for the KV cache after the weights and the scratch memory. Null if there is no budget.
pub fn budgetAfter(budget: ?u64, weight_bytes: u64, scratch_bytes: u64) ?u64 {
    return (budget orelse return null) -| (weight_bytes +| scratch_bytes);
}

/// Combines an optional user budget (`budgetFromOpen`), an optional device allocation ceiling
/// (`quickdevice`'s `effectiveAllocCeiling`, the single owner of device working-set headroom),
/// and an optional live device-free byte count (`device_free`, queried ONCE at the start of `open`
/// before any allocation, where `0` means nothing left and `null` means unknown).
/// Returns the tightest non-null limit, or `null` when all three are `null`.
pub fn effectiveBudget(user_budget: ?u64, device_ceiling: ?u64, device_free: ?u64) ?u64 {
    var limit: ?u64 = user_budget;
    for ([_]?u64{ device_ceiling, device_free }) |cand_opt| {
        if (cand_opt) |cand| {
            limit = if (limit) |cur| @min(cur, cand) else cand;
        }
    }
    return limit;
}

/// Result of `fitSlabs` sizing an elastic fixed-slab GPU pool inside a budget.
pub const SlabFit = struct {
    resident_slabs: u64,
    spilled_slabs: u64,
    /// Exact raw bytes for the resident slabs (`resident_slabs * slab_bytes`).
    raw_bytes: u64,
    /// Page-rounded GPU bytes reserved by the slab pool (`arenaBytes(raw_bytes, page)`).
    /// Add `pool_bytes` (or `raw_bytes`, which `MemoryPlan.add` rounds identically) to the
    /// same `MemoryPlan` and allocate that exact size so `plan.verify(&reserved)` matches.
    pool_bytes: u64,
    streaming: bool,
};

pub const SlabFitError = error{
    InvalidSlabSpec,
    SizeOverflow,
    BelowMinSlabs,
};

/// Sizes an elastic fixed-slab GPU pool on top of `fixed`, a `MemoryPlan` that already declares
/// every non-streamable part (dense weights, KV/slot state, scratch, drafter, and — on unified
/// memory — `.host_budget` parts).
///
/// - Query `device_free` ONCE at the start of `open` before allocating any fixed parts, so fixed
///   allocations are never subtracted twice (once from live free VRAM and again in `fixed.loadBytes()`).
/// - When `budget` is `null`, or the full pool fits inside `budget`, returns all `total_slabs`
///   with `streaming = false` (resident fast path).
/// - Otherwise returns the largest `resident_slabs` in `[min_slabs, total_slabs]` whose
///   page-rounded pool fits alongside `fixed.loadBytes()` within `budget`.
/// - Returns `error.BelowMinSlabs` if fewer than `min_slabs` fit; callers format the refusal with
///   `overBudget` against the minimum-streamable plan rather than shrinking silently below `min_slabs`.
pub fn fitSlabs(
    fixed: *const MemoryPlan,
    budget: ?u64,
    slab_bytes: u64,
    total_slabs: u64,
    min_slabs: u64,
) SlabFitError!SlabFit {
    if (slab_bytes == 0 or total_slabs == 0 or min_slabs == 0 or min_slabs > total_slabs) {
        return error.InvalidSlabSpec;
    }
    const full_raw = std.math.mul(u64, total_slabs, slab_bytes) catch return error.SizeOverflow;
    const full_pool = arenaBytes(full_raw, fixed.page) orelse return error.SizeOverflow;
    const base_bytes = fixed.loadBytes();
    const full_total = std.math.add(u64, base_bytes, full_pool) catch return error.SizeOverflow;

    if (fits(full_total, budget)) {
        return .{
            .resident_slabs = total_slabs,
            .spilled_slabs = 0,
            .raw_bytes = full_raw,
            .pool_bytes = full_pool,
            .streaming = false,
        };
    }

    const limit = budget.?;
    const min_raw = std.math.mul(u64, min_slabs, slab_bytes) catch return error.SizeOverflow;
    const min_pool = arenaBytes(min_raw, fixed.page) orelse return error.SizeOverflow;
    const min_total = std.math.add(u64, base_bytes, min_pool) catch return error.SizeOverflow;
    if (limit < min_total) return error.BelowMinSlabs;

    const rem = limit - base_bytes;
    const aligned_rem = rem & ~(fixed.page - 1);
    var n = @min(total_slabs, aligned_rem / slab_bytes);
    while (n >= min_slabs) {
        const raw = std.math.mul(u64, n, slab_bytes) catch return error.SizeOverflow;
        const pool = arenaBytes(raw, fixed.page) orelse return error.SizeOverflow;
        const total = std.math.add(u64, base_bytes, pool) catch return error.SizeOverflow;
        if (total <= limit) {
            return .{
                .resident_slabs = n,
                .spilled_slabs = total_slabs - n,
                .raw_bytes = raw,
                .pool_bytes = pool,
                .streaming = n < total_slabs,
            };
        }
        n -= 1;
    }
    return error.BelowMinSlabs;
}

/// Long enough for every message of this package.
pub const MAX_MESSAGE_BYTES = 256;
pub const MessageBuffer = [MAX_MESSAGE_BYTES]u8;

pub const BudgetCheck = enum {
    /// `bytes` is the answer of `load_bytes`.
    before_open,
    /// `bytes` is `Stats.reserved()`.
    after_open,
};

/// The one comparison of a model's memory with a budget. An engine can also ask it with several plans and take the first that fits.
pub fn fits(bytes: u64, budget: ?u64) bool {
    return bytes <= (budget orelse return true);
}

/// `fits` with a message: returns null if the model fits, or the reason for the refusal. The size is rounded up and the limit down, so
/// the two numbers differ even if the model needs only one byte too much.
pub fn overBudget(check: BudgetCheck, bytes: u64, budget: ?u64, buffer: *MessageBuffer) ?[]const u8 {
    if (fits(bytes, budget)) return null;
    const what = switch (check) {
        .before_open => "the model needs",
        .after_open => "the loaded model holds",
    };
    const gib = 1 << 30;
    const size: u64 = @intCast((@as(u128, bytes) * 100 + gib - 1) / gib);
    const limit: u64 = @intCast(@as(u128, budget.?) * 100 / gib);
    return format(buffer, "{s} {d}.{d:0>2} GiB of memory, but the limit is {d}.{d:0>2} GiB", .{ what, size / 100, size % 100, limit / 100, limit % 100 });
}

fn format(buffer: *MessageBuffer, comptime fmt: []const u8, args: anytype) []const u8 {
    return std.fmt.bufPrint(buffer, fmt, args) catch |err| switch (err) {
        // Two numbers of at most 20 digits and a name of at most `MAX_NAME_BYTES`.
        error.NoSpaceLeft => unreachable,
    };
}

// ── Context length ───────────────────────────────────────────────────────────

/// The context length of a request that names none.
pub const DEFAULT_CONTEXT: u32 = 32768;

/// The one context length of an engine: the requested one, or `DEFAULT_CONTEXT` if `requested` is 0, but never more than `model_max`
/// (0: the model names no maximum). `probe`, `load_bytes`, `context_for` and `open` must all use the result, and so must every size
/// that depends on the context, such as the prefill chunk.
pub fn contextLength(requested: u32, model_max: u32) u32 {
    const wanted = if (requested > 0) requested else DEFAULT_CONTEXT;
    return if (model_max > 0) @min(wanted, model_max) else wanted;
}

// ── The plan ─────────────────────────────────────────────────────────────────

pub const MAX_PARTS = 16;
pub const MAX_NAME_BYTES = 64;

pub const Kind = enum {
    /// GPU memory that stays until close.
    gpu,
    /// GPU memory that `trim` can free, such as a kept turn.
    gpu_cache,
    /// Host memory that competes with the model's GPU memory, such as a row cache. It counts against the budget only if the GPU
    /// uses the memory of the host.
    host_budget,
    /// Other host memory that stays until close. The plan reports it and never compares it.
    host,

    fn isGpu(self: Kind) bool {
        return self == .gpu or self == .gpu_cache;
    }
};

/// The number of a part in its plan.
pub const PartId = struct { index: u8 };

pub const Part = struct {
    name: []const u8,
    kind: Kind,
    /// The sum of the allocations. GPU allocations are in whole pages.
    bytes: u64 = 0,
};

pub const Error = error{
    /// The page size is not a power of two.
    InvalidPageSize,
    TooManyParts,
    /// The name is empty, longer than `MAX_NAME_BYTES`, or used twice.
    InvalidPartName,
    UnknownPart,
    /// The sum does not fit in 64 bits.
    SizeOverflow,
};

/// The numbers of `memory_stats`.
pub const Stats = struct {
    /// Memory that stays until close.
    active: u64,
    /// Memory that `trim` can free, as long as it is allocated.
    cache: u64,
    /// The total of the plan. It never changes, so `active + cache` is below it after a `trim`.
    peak: u64,

    /// What the model holds now.
    pub fn reserved(self: Stats) u64 {
        return self.active +| self.cache;
    }
};

pub const Mismatch = struct {
    part: []const u8,
    planned: u64,
    reserved: u64,

    pub fn message(self: Mismatch, buffer: *MessageBuffer) []const u8 {
        return format(buffer, "{s}: reserved {d} bytes, but the memory plan has {d} bytes", .{ self.part, self.reserved, self.planned });
    }
};

pub const MemoryPlan = struct {
    page: u64,
    shared_memory: bool,
    parts: [MAX_PARTS]Part = undefined,
    len: u8 = 0,
    /// The sum over all parts, which keeps every other sum in range.
    sum: u64 = 0,

    /// `page` is the page size of the device. `shared_memory` says whether the GPU uses the memory of the host
    /// (`unified_memory` of the quickdevice profile).
    pub fn init(page: u64, shared_memory: bool) Error!MemoryPlan {
        if (!isPageSize(page)) return error.InvalidPageSize;
        return .{ .page = page, .shared_memory = shared_memory };
    }

    /// Declares a part. `name` must live as long as the plan.
    pub fn addPart(self: *MemoryPlan, name: []const u8, kind: Kind) Error!PartId {
        if (name.len == 0 or name.len > MAX_NAME_BYTES) return error.InvalidPartName;
        for (self.slice()) |p| if (std.mem.eql(u8, p.name, name)) return error.InvalidPartName;
        if (self.len == MAX_PARTS) return error.TooManyParts;
        self.parts[self.len] = .{ .name = name, .kind = kind };
        self.len += 1;
        return .{ .index = self.len - 1 };
    }

    /// Adds one allocation to a part. Call it once for each arena, buffer or mapping, because each one is rounded on its own.
    pub fn add(self: *MemoryPlan, id: PartId, bytes: u64) Error!void {
        const p = try self.at(id);
        const size = if (p.kind.isGpu()) arenaBytes(bytes, self.page) orelse return error.SizeOverflow else bytes;
        self.sum = std.math.add(u64, self.sum, size) catch return error.SizeOverflow;
        self.parts[id.index].bytes += size;
    }

    pub fn slice(self: *const MemoryPlan) []const Part {
        return self.parts[0..self.len];
    }

    fn at(self: *const MemoryPlan, id: PartId) Error!Part {
        return if (id.index < self.len) self.parts[id.index] else error.UnknownPart;
    }

    fn inBudget(self: *const MemoryPlan, kind: Kind) bool {
        return switch (kind) {
            .gpu, .gpu_cache => true,
            .host_budget => self.shared_memory,
            .host => false,
        };
    }

    /// The memory that counts against the budget. This is the answer of `load_bytes`.
    pub fn loadBytes(self: *const MemoryPlan) u64 {
        var total: u64 = 0;
        for (self.slice()) |p| if (self.inBudget(p.kind)) {
            total += p.bytes;
        };
        return total;
    }

    /// The host memory that does not count against the budget, for the log.
    pub fn hostBytes(self: *const MemoryPlan) u64 {
        return self.sum - self.loadBytes();
    }

    /// The numbers of `memory_stats`. `cache_held` is false after a `trim`, until the engine allocates the `gpu_cache` parts again.
    pub fn stats(self: *const MemoryPlan, cache_held: bool) Stats {
        var cache: u64 = 0;
        for (self.slice()) |p| if (p.kind == .gpu_cache) {
            cache += p.bytes;
        };
        const peak = self.loadBytes();
        return .{ .active = peak - cache, .cache = if (cache_held) cache else 0, .peak = peak };
    }

    /// Checks the budget before anything is loaded. Returns null if the plan fits, or the reason for the refusal.
    pub fn overBudgetBeforeOpen(self: *const MemoryPlan, budget: ?u64, buffer: *MessageBuffer) ?[]const u8 {
        return overBudget(.before_open, self.loadBytes(), budget, buffer);
    }

    /// An empty count of what the engine really reserves. Fill it while loading and give it to `verify`.
    pub fn count(self: *const MemoryPlan) Reserved {
        return .{ .page = self.page };
    }

    /// The check after loading: the reserved GPU bytes of every part must equal the plan. Returns the first part that differs, and the
    /// engine then refuses to open. Host parts are not compared; a counting allocator can check them in tests.
    pub fn verify(self: *const MemoryPlan, reserved: *const Reserved) ?Mismatch {
        for (self.slice(), reserved.bytes[0..self.len]) |p, got| {
            if (p.kind.isGpu() and p.bytes != got) return .{ .part = p.name, .planned = p.bytes, .reserved = got };
        }
        return null;
    }
};

/// The bytes that an engine really reserved, for each part of its plan.
pub const Reserved = struct {
    page: u64,
    bytes: [MAX_PARTS]u64 = @splat(0),

    /// Adds one allocation, with the size that the arena or the buffer reports. It is rounded as in the plan, so a size that is
    /// already in whole pages stays the same.
    pub fn add(self: *Reserved, id: PartId, bytes: u64) Error!void {
        if (id.index >= MAX_PARTS) return error.UnknownPart;
        const size = arenaBytes(bytes, self.page) orelse return error.SizeOverflow;
        self.bytes[id.index] = std.math.add(u64, self.bytes[id.index], size) catch return error.SizeOverflow;
    }
};
