// SPDX-License-Identifier: Apache-2.0
//! Single-owner request-memory accounting for `quickserve` (`qsrv`).
//!
//! Tracks host memory used while receiving, parsing, rendering, tokenizing, and decoding media
//! for incoming HTTP requests under one process-wide `RequestMemoryBudget`:
//! - Per-request limit (`per_request_limit`): enforced before each allocation; exceeding it
//!   returns HTTP `413 Payload Too Large` because the request can never fit.
//! - Process-wide total limit (`total_limit`): enforced atomically across all concurrent
//!   requests; exceeding it returns HTTP `429 Too Many Requests` (`server_busy`).
//! - Body-read share (`body_limit = total_limit / 2`): caps aggregate bytes held by requests
//!   currently reading their HTTP bodies so slow senders can only delay other slow senders,
//!   leaving the remaining share available for complete requests.
//!
//! Already-submitted/running requests free their prepare-phase allocations immediately after
//! `Engine.submit()` and never fail when the incoming request budget is full.

const std = @import("std");

const Allocator = std.mem.Allocator;

pub const MIB: usize = 1024 * 1024;
pub const DEFAULT_PER_REQUEST_LIMIT_MB: u64 = 512;
pub const DEFAULT_TOTAL_LIMIT_MB: u64 = 1024;
pub const DEFAULT_BODY_MULTIPLIER: usize = 128;
pub const DEFAULT_PER_REQUEST_LIMIT_BYTES: usize = DEFAULT_PER_REQUEST_LIMIT_MB * MIB;
pub const DEFAULT_TOTAL_LIMIT_BYTES: usize = DEFAULT_TOTAL_LIMIT_MB * MIB;

pub const Limits = struct {
    per_request_bytes: usize,
    total_bytes: usize,
    body_bytes: usize,

    pub fn perRequestMb(self: Limits) u64 {
        return @intCast(self.per_request_bytes / MIB);
    }

    pub fn totalMb(self: Limits) u64 {
        return @intCast(self.total_bytes / MIB);
    }

    pub fn bodyMb(self: Limits) u64 {
        return @intCast(self.body_bytes / MIB);
    }
};

/// Single owner for resolving effective per-request, total, and body-phase limits from CLI/config
/// overrides and `max_body_bytes`.
pub fn resolveLimits(per_request_mb: ?u64, total_mb: ?u64, max_body_bytes: usize) Limits {
    const scaled_per: usize = @max(
        DEFAULT_PER_REQUEST_LIMIT_BYTES,
        std.math.mul(usize, max_body_bytes, DEFAULT_BODY_MULTIPLIER) catch std.math.maxInt(usize),
    );
    const total_explicit: ?usize = if (total_mb) |mb|
        @max(@as(usize, 1), std.math.mul(usize, @intCast(@min(mb, std.math.maxInt(usize) / MIB)), MIB) catch std.math.maxInt(usize))
    else
        null;

    const per_req: usize = if (per_request_mb) |mb|
        @max(@as(usize, 1), std.math.mul(usize, @intCast(@min(mb, std.math.maxInt(usize) / MIB)), MIB) catch std.math.maxInt(usize))
    else if (total_explicit) |te|
        @min(scaled_per, te)
    else
        scaled_per;

    const scaled_total: usize = @max(
        DEFAULT_TOTAL_LIMIT_BYTES,
        std.math.mul(usize, per_req, 2) catch std.math.maxInt(usize),
    );
    const total: usize = if (total_explicit) |te|
        @max(per_req, te)
    else
        scaled_total;

    const half: usize = total / 2;
    const body: usize = if (half == 0) total else half;
    return .{
        .per_request_bytes = per_req,
        .total_bytes = total,
        .body_bytes = body,
    };
}

pub const LimitHit = enum {
    /// Exceeded `per_request_limit`: this request can never fit (HTTP 413).
    per_request,
    /// Exceeded `total_limit` or `body_limit`: may succeed once other requests finish (HTTP 429).
    total,
};

/// Process-wide request memory budget owned by `HttpServer` (lock-free, thread-safe).
pub const RequestMemoryBudget = struct {
    per_request_limit: usize,
    total_limit: usize,
    body_limit: usize,
    total_used: std.atomic.Value(usize) = .init(0),
    body_used: std.atomic.Value(usize) = .init(0),

    pub fn init(limits: Limits) RequestMemoryBudget {
        return .{
            .per_request_limit = limits.per_request_bytes,
            .total_limit = limits.total_bytes,
            .body_limit = limits.body_bytes,
        };
    }

    pub fn initBytes(per_request_limit: usize, total_limit: usize, body_limit: usize) RequestMemoryBudget {
        return .{
            .per_request_limit = per_request_limit,
            .total_limit = total_limit,
            .body_limit = @min(body_limit, total_limit),
        };
    }

    pub fn currentTotalUsed(self: *const RequestMemoryBudget) usize {
        return self.total_used.load(.acquire);
    }

    pub fn currentBodyUsed(self: *const RequestMemoryBudget) usize {
        return self.body_used.load(.acquire);
    }

    fn tryReserveAtomic(counter: *std.atomic.Value(usize), limit: usize, delta: usize) bool {
        if (delta == 0) return true;
        var cur = counter.load(.acquire);
        while (true) {
            const next = std.math.add(usize, cur, delta) catch return false;
            if (next > limit) return false;
            if (counter.cmpxchgWeak(cur, next, .acq_rel, .acquire)) |actual| {
                cur = actual;
            } else {
                return true;
            }
        }
    }

    fn releaseAtomic(counter: *std.atomic.Value(usize), delta: usize) void {
        if (delta == 0) return;
        _ = counter.fetchSub(delta, .release);
    }
};

/// Per-request counting allocator wrapping a real freeing backing allocator (`gpa`) and charging
/// every live allocation against `RequestMemoryBudget` before the backing allocator runs.
///
/// Always used by one connection thread at a time. Call `beginBodyPhase()` before reading the
/// request body and `endBodyPhase()` once the full body has arrived to release the body-phase
/// share while keeping the bytes accounted under `total_used` until freed after `Engine.submit()`.
pub const RequestAllocator = struct {
    backing: Allocator,
    budget: *RequestMemoryBudget,
    used: usize = 0,
    peak_used: usize = 0,
    body_phase_bytes: usize = 0,
    in_body_phase: bool = false,
    hit: ?LimitHit = null,

    pub fn init(backing: Allocator, budget: *RequestMemoryBudget) RequestAllocator {
        return .{
            .backing = backing,
            .budget = budget,
        };
    }

    pub fn allocator(self: *RequestAllocator) Allocator {
        return .{
            .ptr = self,
            .vtable = &vtable,
        };
    }

    pub fn beginBodyPhase(self: *RequestAllocator) void {
        self.in_body_phase = true;
    }

    /// Promotes an active body read into the body-read share when the connection is about to wait
    /// for more bytes from the client. Charges all bytes currently held by this allocator against
    /// `budget.body_limit`; returns `false` (recording `.total` -> HTTP 429) when the body share
    /// is full so slow senders fail fast while complete requests continue to succeed.
    pub fn enterBodyPhase(self: *RequestAllocator) bool {
        if (self.in_body_phase) return true;
        if (self.used > 0) {
            if (!RequestMemoryBudget.tryReserveAtomic(&self.budget.body_used, self.budget.body_limit, self.used)) {
                if (self.hit == null) self.hit = .total;
                return false;
            }
            self.body_phase_bytes = self.used;
        }
        self.in_body_phase = true;
        return true;
    }

    /// Releases this request's body-phase reservation back to `budget.body_used` once the body
    /// is complete (or aborted), while keeping live bytes accounted in `budget.total_used`.
    pub fn endBodyPhase(self: *RequestAllocator) void {
        self.in_body_phase = false;
        if (self.body_phase_bytes > 0) {
            RequestMemoryBudget.releaseAtomic(&self.budget.body_used, self.body_phase_bytes);
            self.body_phase_bytes = 0;
        }
    }

    pub fn limitHit(self: *const RequestAllocator) ?LimitHit {
        return self.hit;
    }

    pub fn clearHit(self: *RequestAllocator) void {
        self.hit = null;
    }

    fn reserve(self: *RequestAllocator, delta: usize) bool {
        if (delta == 0) return true;
        const next_req = std.math.add(usize, self.used, delta) catch {
            if (self.hit == null) self.hit = .per_request;
            return false;
        };
        if (next_req > self.budget.per_request_limit) {
            if (self.hit == null) self.hit = .per_request;
            return false;
        }
        if (self.in_body_phase) {
            if (!RequestMemoryBudget.tryReserveAtomic(&self.budget.body_used, self.budget.body_limit, delta)) {
                if (self.hit == null) self.hit = .total;
                return false;
            }
        }
        if (!RequestMemoryBudget.tryReserveAtomic(&self.budget.total_used, self.budget.total_limit, delta)) {
            if (self.in_body_phase) {
                RequestMemoryBudget.releaseAtomic(&self.budget.body_used, delta);
            }
            if (self.hit == null) self.hit = .total;
            return false;
        }
        self.used = next_req;
        if (next_req > self.peak_used) self.peak_used = next_req;
        if (self.in_body_phase) {
            self.body_phase_bytes += delta;
        }
        return true;
    }

    fn release(self: *RequestAllocator, delta: usize) void {
        if (delta == 0) return;
        std.debug.assert(self.used >= delta);
        self.used -= delta;
        RequestMemoryBudget.releaseAtomic(&self.budget.total_used, delta);
        if (self.body_phase_bytes > 0) {
            const sub_body = @min(self.body_phase_bytes, delta);
            self.body_phase_bytes -= sub_body;
            RequestMemoryBudget.releaseAtomic(&self.budget.body_used, sub_body);
        }
    }

    fn allocFn(ctx: *anyopaque, len: usize, alignment: std.mem.Alignment, ret_addr: usize) ?[*]u8 {
        const self: *RequestAllocator = @ptrCast(@alignCast(ctx));
        if (!self.reserve(len)) return null;
        const ptr = self.backing.rawAlloc(len, alignment, ret_addr) orelse {
            self.release(len);
            return null;
        };
        return ptr;
    }

    fn resizeFn(ctx: *anyopaque, memory: []u8, alignment: std.mem.Alignment, new_len: usize, ret_addr: usize) bool {
        const self: *RequestAllocator = @ptrCast(@alignCast(ctx));
        if (new_len > memory.len) {
            const delta = new_len - memory.len;
            if (!self.reserve(delta)) return false;
            if (!self.backing.rawResize(memory, alignment, new_len, ret_addr)) {
                self.release(delta);
                return false;
            }
            return true;
        }
        if (!self.backing.rawResize(memory, alignment, new_len, ret_addr)) return false;
        self.release(memory.len - new_len);
        return true;
    }

    fn remapFn(ctx: *anyopaque, memory: []u8, alignment: std.mem.Alignment, new_len: usize, ret_addr: usize) ?[*]u8 {
        const self: *RequestAllocator = @ptrCast(@alignCast(ctx));
        if (new_len > memory.len) {
            const delta = new_len - memory.len;
            if (!self.reserve(delta)) return null;
            const ptr = self.backing.rawRemap(memory, alignment, new_len, ret_addr) orelse {
                self.release(delta);
                return null;
            };
            return ptr;
        }
        const ptr = self.backing.rawRemap(memory, alignment, new_len, ret_addr) orelse return null;
        self.release(memory.len - new_len);
        return ptr;
    }

    fn freeFn(ctx: *anyopaque, memory: []u8, alignment: std.mem.Alignment, ret_addr: usize) void {
        const self: *RequestAllocator = @ptrCast(@alignCast(ctx));
        self.backing.rawFree(memory, alignment, ret_addr);
        self.release(memory.len);
    }

    const vtable: Allocator.VTable = .{
        .alloc = allocFn,
        .resize = resizeFn,
        .remap = remapFn,
        .free = freeFn,
    };
};

test "request_memory: per-request (413), total (429), body-phase isolation, and zero-leak release" {
    const gpa = std.testing.allocator;
    var budget = RequestMemoryBudget.initBytes(1024, 2048, 1024);

    // Per-request limit sets `.per_request` before allocating.
    {
        var ra = RequestAllocator.init(gpa, &budget);
        defer std.debug.assert(ra.used == 0 and ra.body_phase_bytes == 0);
        const a = ra.allocator();
        const b1 = try a.alloc(u8, 600);
        defer a.free(b1);
        try std.testing.expectEqual(@as(usize, 600), budget.currentTotalUsed());
        try std.testing.expectError(error.OutOfMemory, a.alloc(u8, 500));
        try std.testing.expectEqual(@as(?LimitHit, .per_request), ra.limitHit());
        try std.testing.expectEqual(@as(usize, 600), budget.currentTotalUsed());
    }
    try std.testing.expectEqual(@as(usize, 0), budget.currentTotalUsed());

    // Body phase is capped at body_limit (1024) while complete requests still use total_limit (2048).
    {
        var slow = RequestAllocator.init(gpa, &budget);
        slow.beginBodyPhase();
        defer slow.endBodyPhase();
        const sa = slow.allocator();
        const sb = try sa.alloc(u8, 1000);
        defer sa.free(sb);
        try std.testing.expectEqual(@as(usize, 1000), budget.currentBodyUsed());
        try std.testing.expectEqual(@as(usize, 1000), budget.currentTotalUsed());

        // Another slow sender cannot exceed body_limit.
        var slow2 = RequestAllocator.init(gpa, &budget);
        slow2.beginBodyPhase();
        defer slow2.endBodyPhase();
        try std.testing.expectError(error.OutOfMemory, slow2.allocator().alloc(u8, 100));
        try std.testing.expectEqual(@as(?LimitHit, .total), slow2.limitHit());

        // A complete request (not in body phase) still succeeds using the reserved half.
        var complete = RequestAllocator.init(gpa, &budget);
        const cb = try complete.allocator().alloc(u8, 900);
        defer complete.allocator().free(cb);
        try std.testing.expectEqual(@as(usize, 1900), budget.currentTotalUsed());

        // Once slow finishes reading its body, body_used drops to 0 while total_used keeps sb.
        slow.endBodyPhase();
        try std.testing.expectEqual(@as(usize, 0), budget.currentBodyUsed());
        try std.testing.expectEqual(@as(usize, 1900), budget.currentTotalUsed());
    }
    try std.testing.expectEqual(@as(usize, 0), budget.currentTotalUsed());
    try std.testing.expectEqual(@as(usize, 0), budget.currentBodyUsed());
}
