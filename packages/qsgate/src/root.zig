// SPDX-License-Identifier: Apache-2.0
//! Single owner of runtime error-path leak and double-free verification (EP-1).
//!
//! `run` drives a test function over every allocation index `i = 0, 1, 2, ...` with a
//! `FailOnce` allocator layered on top of `std.testing.allocator`:
//! - Exactly one allocation (attempt `i`) fails per run; later allocations succeed so
//!   retry-on-OOM loops terminate and recovery paths are exercised.
//! - Every `resize` and `remap` fails so container growth routes through `alloc` and gets
//!   an indexed failure point.
//! - On runs with an induced allocation failure (`fail_once.induced`), `error.OutOfMemory`
//!   and errors mapped from it are accepted, while `std.testing` assertion errors
//!   (`TestExpected*`, `TestUnexpected*`, `MemoryLeakDetected`, `NondeterministicMemoryUsage`,
//!   `SwallowedOutOfMemoryError`) fail the test immediately.
//!   Usage note for EP-1 authors: a body that asserts `try std.testing.expectError(error.X, f(a))`
//!   fails on induced-OOM runs if `f` returns `error.OutOfMemory` (because `expectError` returns
//!   `error.TestExpectedError`); propagate `error.OutOfMemory` before asserting the expected error.
//! - On the clean run (`!fail_once.induced`), `test_fn` must succeed; any error returned on
//!   the clean run fails the test.
//! - Leaks fail with `error.MemoryLeakDetected`, zero allocations through the gate's
//!   allocator on a succeeding clean run fail with `error.GateNoAllocation`, double frees
//!   abort via `std.testing.allocator`, and unbounded allocation loops panic at
//!   `max_allocations_per_run`.

const std = @import("std");

pub const max_allocations_per_run: usize = 100_000;

const num_stack_frames = if (std.debug.sys_can_stack_trace) 16 else 0;

pub const FailOnce = struct {
    parent: std.mem.Allocator,
    fail_at: usize,
    attempts: usize = 0,
    induced: bool = false,
    allocated_bytes: usize = 0,
    freed_bytes: usize = 0,
    stack_addresses: [num_stack_frames]usize = undefined,

    pub fn init(parent: std.mem.Allocator, fail_at: usize) FailOnce {
        return .{
            .parent = parent,
            .fail_at = fail_at,
        };
    }

    pub fn allocator(self: *FailOnce) std.mem.Allocator {
        return .{
            .ptr = self,
            .vtable = &.{
                .alloc = alloc,
                .resize = resize,
                .remap = remap,
                .free = free,
            },
        };
    }

    pub fn getStackTrace(self: *FailOnce) std.debug.StackTrace {
        std.debug.assert(self.induced);
        var len: usize = 0;
        while (len < self.stack_addresses.len and self.stack_addresses[len] != 0) {
            len += 1;
        }
        return .{
            .return_addresses = self.stack_addresses[0..len],
            .skipped = if (len == self.stack_addresses.len) .unknown else .none,
        };
    }

    fn alloc(
        ctx: *anyopaque,
        len: usize,
        alignment: std.mem.Alignment,
        return_address: usize,
    ) ?[*]u8 {
        const self: *FailOnce = @ptrCast(@alignCast(ctx));
        const idx = self.attempts;
        self.attempts += 1;
        if (self.attempts > max_allocations_per_run) {
            std.debug.panic(
                "qsgate: run {d} made more than {d} allocations",
                .{ self.fail_at, max_allocations_per_run },
            );
        }
        if (idx == self.fail_at) {
            if (num_stack_frames > 0) {
                const st = std.debug.captureCurrentStackTrace(
                    .{ .first_address = return_address },
                    &self.stack_addresses,
                );
                @memset(self.stack_addresses[@min(st.return_addresses.len, self.stack_addresses.len)..], 0);
            }
            self.induced = true;
            return null;
        }
        const ptr = self.parent.rawAlloc(len, alignment, return_address) orelse return null;
        self.allocated_bytes += len;
        return ptr;
    }

    fn resize(
        ctx: *anyopaque,
        memory: []u8,
        alignment: std.mem.Alignment,
        new_len: usize,
        ra: usize,
    ) bool {
        _ = ctx;
        _ = memory;
        _ = alignment;
        _ = new_len;
        _ = ra;
        return false;
    }

    fn remap(
        ctx: *anyopaque,
        memory: []u8,
        alignment: std.mem.Alignment,
        new_len: usize,
        ra: usize,
    ) ?[*]u8 {
        _ = ctx;
        _ = memory;
        _ = alignment;
        _ = new_len;
        _ = ra;
        return null;
    }

    fn free(
        ctx: *anyopaque,
        old_mem: []u8,
        alignment: std.mem.Alignment,
        ra: usize,
    ) void {
        const self: *FailOnce = @ptrCast(@alignCast(ctx));
        self.parent.rawFree(old_mem, alignment, ra);
        self.freed_bytes += old_mem.len;
    }
};

pub const RunError = error{
    MemoryLeakDetected,
    GateNoAllocation,
};

fn RunReturnError(comptime test_fn: anytype) type {
    const fn_info = @typeInfo(@TypeOf(test_fn)).@"fn";
    const ret_ty = fn_info.return_type.?;
    return switch (@typeInfo(ret_ty)) {
        .error_union => |eu| RunError || eu.error_set,
        else => RunError,
    };
}

fn isTestAssertionError(err: anyerror) bool {
    return switch (err) {
        error.TestExpectedApproxEqAbs,
        error.TestExpectedApproxEqRel,
        error.TestExpectedEndsWith,
        error.TestExpectedEqual,
        error.TestExpectedError,
        error.TestExpectedStartsWith,
        error.TestUnexpectedError,
        error.TestUnexpectedResult,
        error.MemoryLeakDetected,
        error.NondeterministicMemoryUsage,
        error.SwallowedOutOfMemoryError,
        => true,
        else => std.mem.startsWith(u8, @errorName(err), "Test"),
    };
}

/// Drives `test_fn` across every single-failure allocation index `i = 0, 1, ...` on top of
/// `std.testing.allocator`. Returns the total number of runs (`N + 1` for `N >= 1` allocations
/// on the reference run).
///
/// The clean run (`!fail_once.induced`) must succeed: any error it returns is propagated.
/// On induced-failure runs (`fail_once.induced`), `error.OutOfMemory` and errors mapped from
/// it are accepted, while `std.testing` assertion errors are always propagated.
pub fn run(comptime test_fn: anytype, extra_args: anytype) RunReturnError(test_fn)!usize {
    const fn_info = @typeInfo(@TypeOf(test_fn)).@"fn";
    const ret_info = @typeInfo(fn_info.return_type.?);
    const has_error_union = ret_info == .error_union;
    const BodyErr = if (has_error_union) ret_info.error_union.error_set else error{};

    var i: usize = 0;
    while (true) : (i += 1) {
        var fail_once = FailOnce.init(std.testing.allocator, i);
        var body_err: ?BodyErr = null;
        if (comptime has_error_union) {
            _ = @call(.auto, test_fn, .{fail_once.allocator()} ++ extra_args) catch |err| {
                body_err = err;
            };
        } else {
            _ = @call(.auto, test_fn, .{fail_once.allocator()} ++ extra_args);
        }
        if (fail_once.allocated_bytes != fail_once.freed_bytes) {
            std.debug.print(
                "qsgate: memory leak in run {d}: allocated_bytes={d} freed_bytes={d}\n",
                .{ i, fail_once.allocated_bytes, fail_once.freed_bytes },
            );
            if (fail_once.induced) {
                const st = fail_once.getStackTrace();
                std.debug.dumpStackTrace(&st);
            }
            return error.MemoryLeakDetected;
        }
        if (body_err) |err| {
            if (!fail_once.induced or isTestAssertionError(err)) {
                return err;
            }
        }
        if (!fail_once.induced) {
            if (i == 0) return error.GateNoAllocation;
            return i + 1;
        }
    }
}

test "qsgate: leaks on 3rd allocation returns error.MemoryLeakDetected" {
    var leaked: ?[]u8 = null;
    defer if (leaked) |buf| std.testing.allocator.free(buf);

    try std.testing.expectError(error.MemoryLeakDetected, run(struct {
        fn f(a: std.mem.Allocator, out_leak: *?[]u8) !void {
            const p1 = try a.alloc(u8, 16);
            errdefer a.free(p1);
            const p2 = try a.alloc(u8, 24);
            out_leak.* = p2;
            const p3 = try a.alloc(u8, 32);
            defer a.free(p3);
            a.free(p2);
            out_leak.* = null;
            a.free(p1);
        }
    }.f, .{&leaked}));
}

test "qsgate: swallows OOM and returns success passes" {
    const runs = try run(struct {
        fn f(a: std.mem.Allocator) !void {
            const buf = a.alloc(u8, 32) catch return;
            a.free(buf);
        }
    }.f, .{});
    try std.testing.expectEqual(@as(usize, 2), runs);
}

test "qsgate: swallows one OOM then allocates again and detects recovery-path leak" {
    // Clean recovery path passes (proves fail-once lets subsequent allocation succeed).
    var recovery_succeeded = false;
    const runs = try run(struct {
        fn f(a: std.mem.Allocator, recovered: *bool) !void {
            const primary = a.alloc(u8, 32) catch {
                const fallback = try a.alloc(u8, 16);
                recovered.* = true;
                a.free(fallback);
                return;
            };
            a.free(primary);
        }
    }.f, .{&recovery_succeeded});
    try std.testing.expect(recovery_succeeded);
    try std.testing.expectEqual(@as(usize, 2), runs);

    // Planted leak on the recovery path after swallowed OOM returns MemoryLeakDetected.
    var leaked: ?[]u8 = null;
    defer if (leaked) |buf| std.testing.allocator.free(buf);
    try std.testing.expectError(error.MemoryLeakDetected, run(struct {
        fn f(a: std.mem.Allocator, out_leak: *?[]u8) !void {
            const primary = a.alloc(u8, 32) catch {
                const fallback = try a.alloc(u8, 16);
                out_leak.* = fallback;
                return;
            };
            a.free(primary);
        }
    }.f, .{&leaked}));
}

test "qsgate: maps OOM to another error passes" {
    const runs = try run(struct {
        fn f(a: std.mem.Allocator) error{Other}!void {
            const buf = a.alloc(u8, 16) catch return error.Other;
            a.free(buf);
        }
    }.f, .{});
    try std.testing.expectEqual(@as(usize, 2), runs);
}

test "qsgate: retries on OOM until allocation succeeds terminates and returns 2" {
    const runs = try run(struct {
        fn f(a: std.mem.Allocator) !void {
            var p: []u8 = undefined;
            while (true) {
                p = a.alloc(u8, 16) catch continue;
                break;
            }
            a.free(p);
        }
    }.f, .{});
    try std.testing.expectEqual(@as(usize, 2), runs);
}

test "qsgate: ignoring gate allocator with std.testing.allocator returns GateNoAllocation" {
    try std.testing.expectError(error.GateNoAllocation, run(struct {
        fn f(a: std.mem.Allocator) !void {
            _ = a;
            const buf = try std.testing.allocator.alloc(u8, 16);
            std.testing.allocator.free(buf);
        }
    }.f, .{}));
}

test "qsgate: method on object built outside run with std.testing.allocator returns GateNoAllocation" {
    const OutsideHolder = struct {
        allocator: std.mem.Allocator,

        fn work(self: *@This()) !void {
            const buf = try self.allocator.alloc(u8, 16);
            self.allocator.free(buf);
        }
    };
    var holder: OutsideHolder = .{ .allocator = std.testing.allocator };
    try std.testing.expectError(error.GateNoAllocation, run(struct {
        fn f(a: std.mem.Allocator, h: *OutsideHolder) !void {
            _ = a;
            try h.work();
        }
    }.f, .{&holder}));
}

test "qsgate: N allocations with no failure path returns N + 1" {
    const runs = try run(struct {
        fn f(a: std.mem.Allocator) !void {
            const p1 = try a.alloc(u8, 8);
            defer a.free(p1);
            const p2 = try a.alloc(u8, 16);
            defer a.free(p2);
            const p3 = try a.alloc(u8, 24);
            defer a.free(p3);
        }
    }.f, .{});
    try std.testing.expectEqual(@as(usize, 4), runs);
}

test "qsgate: ArrayList growth routes through alloc and gets indexed failure points" {
    const runs = try run(struct {
        fn f(a: std.mem.Allocator) !void {
            var list: std.ArrayListUnmanaged(u8) = .empty;
            defer list.deinit(a);
            try list.ensureTotalCapacityPrecise(a, 8);
            // Growing past 8 bytes must route through alloc (not in-place resize/remap),
            // giving growth its own indexed failure point.
            try list.appendSlice(a, "0123456789abcdef");
            try list.appendSlice(a, "0123456789abcdef0123456789abcdef0123456789abcdef");
        }
    }.f, .{});
    // Initial alloc (8) + growth alloc (covering both appends) + final passing run = 3 runs.
    try std.testing.expectEqual(@as(usize, 3), runs);
}

test "qsgate: failing assertion in clean run fails (#1169)" {
    try std.testing.expectError(error.TestExpectedEqual, run(struct {
        fn f(a: std.mem.Allocator) !void {
            const buf = try a.dupe(u8, "ok");
            defer a.free(buf);
            try std.testing.expectEqualStrings("WRONG", buf);
        }
    }.f, .{}));
}

test "qsgate: failing assertion only after induced allocation failure fails (#1169)" {
    try std.testing.expectError(error.TestUnexpectedResult, run(struct {
        fn f(a: std.mem.Allocator) !void {
            const buf = a.alloc(u8, 16) catch {
                // Assertion triggered only on the induced-OOM recovery path.
                try std.testing.expect(false);
                return;
            };
            a.free(buf);
        }
    }.f, .{}));
}

test "qsgate: unexpected error in clean run fails (#1169)" {
    try std.testing.expectError(error.UnexpectedCleanError, run(struct {
        fn f(a: std.mem.Allocator) error{ OutOfMemory, UnexpectedCleanError }!void {
            const buf = try a.alloc(u8, 16);
            defer a.free(buf);
            return error.UnexpectedCleanError;
        }
    }.f, .{}));
}

test "qsgate: std.testing.expectError failure on induced-OOM path fails (#1169)" {
    try std.testing.expectError(error.TestExpectedError, run(struct {
        fn f(a: std.mem.Allocator) !void {
            const buf = a.alloc(u8, 16) catch {
                const ok_res: error{Boom}!void = {};
                try std.testing.expectError(error.Boom, ok_res);
                return;
            };
            a.free(buf);
        }
    }.f, .{}));
}
