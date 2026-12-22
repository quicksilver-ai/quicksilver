// SPDX-License-Identifier: Apache-2.0

//! Monotonic non-wrapping issued-token counter (`Issuer(T)`) for IDs that are never reused
//! (round tokens, lease IDs, holder tokens, queue IDs).
//!
//! Invariants:
//! - Value `0` is NEVER issued (reserved as invalid/unset).
//! - `maxInt(T)` IS a valid issued token; once `maxInt(T)` is handed out, every subsequent
//!   `next()` fails closed with `error.Exhausted` (never wraps, never reuses).

const std = @import("std");
const builtin = @import("builtin");

pub const Error = error{Exhausted};

pub fn Issuer(comptime T: type) type {
    const info = @typeInfo(T);
    if (info != .int or info.int.signedness != .unsigned or info.int.bits == 0) {
        @compileError("Issuer(T) requires a non-zero-width unsigned integer type");
    }

    return struct {
        const Self = @This();

        next_val: T = 1,
        exhausted: bool = false,

        /// Issue the next strictly monotonic non-zero token, or `error.Exhausted` after `maxInt(T)`.
        pub fn next(self: *Self) Error!T {
            if (self.exhausted) return Error.Exhausted;
            const out = self.next_val;
            if (out == std.math.maxInt(T)) {
                self.exhausted = true;
            } else {
                self.next_val = out + 1;
            }
            return out;
        }

        /// Peek the last issued token (0 if none issued yet).
        pub fn lastIssued(self: *const Self) T {
            if (self.exhausted) return std.math.maxInt(T);
            return self.next_val - 1;
        }

        /// Test-only helper to jump close to exhaustion without iterating 4B+ times.
        pub fn setNextForTest(self: *Self, val: T) void {
            comptime {
                if (!builtin.is_test) @compileError("setNextForTest is test-only");
            }
            std.debug.assert(val != 0);
            self.next_val = val;
            self.exhausted = false;
        }
    };
}

test "Issuer: monotonic non-zero values, maxInt is live, then Exhausted forever" {
    var iss: Issuer(u8) = .{};
    try std.testing.expectEqual(@as(u8, 0), iss.lastIssued());
    try std.testing.expectEqual(@as(u8, 1), try iss.next());
    try std.testing.expectEqual(@as(u8, 2), try iss.next());
    try std.testing.expectEqual(@as(u8, 2), iss.lastIssued());

    iss.setNextForTest(std.math.maxInt(u8) - 1);
    try std.testing.expectEqual(@as(u8, 254), try iss.next());
    try std.testing.expectEqual(@as(u8, 255), try iss.next());
    try std.testing.expectEqual(@as(u8, 255), iss.lastIssued());
    try std.testing.expectError(Error.Exhausted, iss.next());
    try std.testing.expectError(Error.Exhausted, iss.next());

    var u32_iss: Issuer(u32) = .{};
    u32_iss.setNextForTest(std.math.maxInt(u32));
    try std.testing.expectEqual(std.math.maxInt(u32), try u32_iss.next());
    try std.testing.expectError(Error.Exhausted, u32_iss.next());
}
