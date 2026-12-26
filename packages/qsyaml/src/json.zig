// SPDX-License-Identifier: Apache-2.0
//! Single-owner depth-bounded JSON parser for Quicksilver (`JSON-1`, #1708).
//!
//! `std.json.Value` has no container nesting limit while `std.json.Stringify` uses a
//! fixed 256-level `BitStack`. Every production `std.json.parseFromSlice*` call in
//! `src/` and `packages/` routes through this module so deeply nested JSON fails
//! cleanly with `error.NestingTooDeep` instead of panicking or overflowing the stack.

const std = @import("std");

const Allocator = std.mem.Allocator;

/// Default maximum JSON container (`{}` / `[]`) nesting depth accepted across
/// Quicksilver. Strictly below Zig 0.17.1 `std.json.Stringify`'s fixed 256-level
/// `BitStack` (`nesting_stack: [32]u8`), leaving headroom for wrapping or merging
/// parsed values before re-serialization.
pub const MAX_NESTING_DEPTH: usize = 128;

pub const DepthError = error{
    NestingTooDeep,
};

/// O(n), O(1)-stack JSON nesting depth guard over raw JSON bytes.
/// Tracks `{` / `[` nesting outside string literals (honoring `\"` and `\\` escapes)
/// and returns `false` if nesting ever exceeds `max_depth`.
pub fn checkNestingDepth(raw_json: []const u8, max_depth: usize) bool {
    var depth: usize = 0;
    var in_string = false;
    var escape = false;
    for (raw_json) |b| {
        if (in_string) {
            if (escape) {
                escape = false;
            } else if (b == '\\') {
                escape = true;
            } else if (b == '"') {
                in_string = false;
            }
            continue;
        }
        switch (b) {
            '"' => in_string = true,
            '{', '[' => {
                depth += 1;
                if (depth > max_depth) return false;
            },
            '}', ']' => {
                depth -|= 1;
            },
            else => {},
        }
    }
    return true;
}

/// Depth-bounded wrapper around `std.json.parseFromSlice` using an explicit `max_depth`.
pub fn parseFromSliceMaxDepth(
    comptime T: type,
    allocator: Allocator,
    s: []const u8,
    options: std.json.ParseOptions,
    max_depth: usize,
) !std.json.Parsed(T) {
    if (!checkNestingDepth(s, max_depth)) return error.NestingTooDeep;
    return std.json.parseFromSlice(T, allocator, s, options);
}

/// Depth-bounded wrapper around `std.json.parseFromSlice` enforcing `MAX_NESTING_DEPTH`.
pub fn parseFromSlice(
    comptime T: type,
    allocator: Allocator,
    s: []const u8,
    options: std.json.ParseOptions,
) !std.json.Parsed(T) {
    return parseFromSliceMaxDepth(T, allocator, s, options, MAX_NESTING_DEPTH);
}

/// Depth-bounded wrapper around `std.json.parseFromSliceLeaky` using an explicit `max_depth`.
pub fn parseFromSliceLeakyMaxDepth(
    comptime T: type,
    allocator: Allocator,
    s: []const u8,
    options: std.json.ParseOptions,
    max_depth: usize,
) !T {
    if (!checkNestingDepth(s, max_depth)) return error.NestingTooDeep;
    return std.json.parseFromSliceLeaky(T, allocator, s, options);
}

/// Depth-bounded wrapper around `std.json.parseFromSliceLeaky` enforcing `MAX_NESTING_DEPTH`.
pub fn parseFromSliceLeaky(
    comptime T: type,
    allocator: Allocator,
    s: []const u8,
    options: std.json.ParseOptions,
) !T {
    return parseFromSliceLeakyMaxDepth(T, allocator, s, options, MAX_NESTING_DEPTH);
}

test "error-path: parseFromSlice, parseFromSliceMaxDepth, parseFromSliceLeaky, parseFromSliceLeakyMaxDepth" {
    const qsgate = @import("qsgate");
    _ = try qsgate.run(struct {
        fn run(a: Allocator) !void {
            var p1 = try parseFromSlice(std.json.Value, a, "{\"k\":[1,{\"x\":\"y\"}]}", .{});
            defer p1.deinit();
            try std.testing.expect(p1.value == .object);

            var p2 = try parseFromSliceMaxDepth(std.json.Value, a, "{\"k\":[1,2]}", .{}, 4);
            defer p2.deinit();
            try std.testing.expect(p2.value == .object);

            var arena = std.heap.ArenaAllocator.init(a);
            defer arena.deinit();
            const v1 = try parseFromSliceLeaky(std.json.Value, arena.allocator(), "{\"a\":[1,2,3]}", .{});
            try std.testing.expect(v1 == .object);
            const v2 = try parseFromSliceLeakyMaxDepth(std.json.Value, arena.allocator(), "{\"b\":{\"c\":true}}", .{}, 4);
            try std.testing.expect(v2 == .object);
        }
    }.run, .{});
}
