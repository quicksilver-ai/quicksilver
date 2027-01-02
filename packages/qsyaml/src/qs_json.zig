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

pub const ExtractError = error{
    NestingTooDeep,
    NotJsonObject,
    InvalidJson,
    OutOfMemory,
};

/// Single-pass depth-bounded top-level JSON object extractor (`JSON-1`).
///
/// Walks a JSON object once with `std.json.Scanner`:
/// - Enforces `MAX_NESTING_DEPTH` (`128`) before scanning (`error.NestingTooDeep`).
/// - Validates full JSON syntax of the entire document (including skipped unknown fields)
///   and refuses non-object roots (`error.NotJsonObject`).
/// - Refuses duplicate top-level keys (both known and unknown), matching Zig's default
///   `std.json.parseFromSlice(..., .{})` `.duplicate_field_behavior = .@"error"`.
/// - Skips unknown top-level values without building value trees.
/// - Records exact raw JSON value slices `raw_json[start..end]` for keys in `known_keys`.
pub fn extractTopLevelRawValues(
    scratch: Allocator,
    raw_json: []const u8,
    comptime known_keys: []const []const u8,
    out_values: *[known_keys.len]?[]const u8,
) ExtractError!void {
    out_values.* = @splat(null);
    if (!checkNestingDepth(raw_json, MAX_NESTING_DEPTH)) return error.NestingTooDeep;

    var scanner = std.json.Scanner.initCompleteInput(scratch, raw_json);
    defer scanner.deinit();

    var seen_arena = std.heap.ArenaAllocator.init(scratch);
    defer seen_arena.deinit();
    const seen_aa = seen_arena.allocator();
    var seen_unknown: std.StringHashMapUnmanaged(void) = .empty;

    const first = scanner.peekNextTokenType() catch return error.InvalidJson;
    if (first != .object_begin) {
        if (first == .end_of_document) return error.InvalidJson;
        // Validate the non-object value so malformed JSON still returns `InvalidJson` rather than `NotJsonObject`.
        scanner.skipValue() catch |err| return switch (err) {
            error.OutOfMemory => error.OutOfMemory,
            else => error.InvalidJson,
        };
        const tail = scanner.peekNextTokenType() catch return error.InvalidJson;
        if (tail != .end_of_document) return error.InvalidJson;
        return error.NotJsonObject;
    }
    _ = scanner.next() catch |err| return switch (err) {
        error.OutOfMemory => error.OutOfMemory,
        else => error.InvalidJson,
    };

    while (true) {
        const next_t = scanner.peekNextTokenType() catch return error.InvalidJson;
        if (next_t == .object_end) {
            _ = scanner.next() catch |err| return switch (err) {
                error.OutOfMemory => error.OutOfMemory,
                else => error.InvalidJson,
            };
            break;
        }
        if (next_t != .string) return error.InvalidJson;

        var key_dyn: std.ArrayList(u8) = .empty;
        var key_slice: []const u8 = "";
        var key_owned = false;

        while (true) {
            const tok = scanner.next() catch |err| return switch (err) {
                error.OutOfMemory => error.OutOfMemory,
                else => error.InvalidJson,
            };
            switch (tok) {
                .string => |s| {
                    if (!key_owned) {
                        key_slice = s;
                    } else {
                        try key_dyn.appendSlice(seen_aa, s);
                        key_slice = key_dyn.items;
                    }
                    break;
                },
                .partial_string => |s| {
                    key_owned = true;
                    try key_dyn.appendSlice(seen_aa, s);
                },
                .partial_string_escaped_1 => |s| {
                    key_owned = true;
                    try key_dyn.appendSlice(seen_aa, &s);
                },
                .partial_string_escaped_2 => |s| {
                    key_owned = true;
                    try key_dyn.appendSlice(seen_aa, &s);
                },
                .partial_string_escaped_3 => |s| {
                    key_owned = true;
                    try key_dyn.appendSlice(seen_aa, &s);
                },
                .partial_string_escaped_4 => |s| {
                    key_owned = true;
                    try key_dyn.appendSlice(seen_aa, &s);
                },
                else => return error.InvalidJson,
            }
        }

        const val_t = scanner.peekNextTokenType() catch return error.InvalidJson;
        if (val_t == .object_end or val_t == .array_end or val_t == .end_of_document) {
            return error.InvalidJson;
        }
        const val_start = scanner.cursor;
        scanner.skipValue() catch |err| return switch (err) {
            error.OutOfMemory => error.OutOfMemory,
            else => error.InvalidJson,
        };
        const val_end = scanner.cursor;

        var matched_known = false;
        inline for (known_keys, 0..) |known, idx| {
            if (std.mem.eql(u8, key_slice, known)) {
                if (out_values[idx] != null) return error.InvalidJson;
                out_values[idx] = raw_json[val_start..val_end];
                matched_known = true;
            }
        }
        if (!matched_known) {
            const gop = try seen_unknown.getOrPut(seen_aa, key_slice);
            if (gop.found_existing) return error.InvalidJson;
        }
    }

    const end_t = scanner.peekNextTokenType() catch return error.InvalidJson;
    if (end_t != .end_of_document) return error.InvalidJson;
}

pub const TokenIdArrayError = error{
    NotArray,
    EmptyArray,
    NotIntegerArray,
    BadTokenId,
    InvalidJson,
    OutOfMemory,
};

/// Parses a JSON array of non-negative `u32` integers directly via `std.json.Scanner` without
/// building an intermediate `std.json.Value` array.
pub fn parseU32ArrayAlloc(allocator: Allocator, raw_json: []const u8) TokenIdArrayError![]u32 {
    var scanner = std.json.Scanner.initCompleteInput(allocator, raw_json);
    defer scanner.deinit();

    const first = scanner.peekNextTokenType() catch return error.InvalidJson;
    if (first != .array_begin) return error.NotArray;
    _ = scanner.next() catch |err| return switch (err) {
        error.OutOfMemory => error.OutOfMemory,
        else => error.InvalidJson,
    };

    const elem0 = scanner.peekNextTokenType() catch return error.InvalidJson;
    if (elem0 == .array_end) return error.EmptyArray;
    if (elem0 != .number) return error.NotIntegerArray;

    var ids: std.ArrayList(u32) = .empty;
    errdefer ids.deinit(allocator);

    while (true) {
        const nt = scanner.peekNextTokenType() catch return error.InvalidJson;
        if (nt == .array_end) {
            _ = scanner.next() catch |err| return switch (err) {
                error.OutOfMemory => error.OutOfMemory,
                else => error.InvalidJson,
            };
            break;
        }
        if (nt != .number) return error.BadTokenId;

        var num_buf: [32]u8 = undefined;
        var num_len: usize = 0;
        var num_slice: []const u8 = "";
        while (true) {
            const tok = scanner.next() catch |err| return switch (err) {
                error.OutOfMemory => error.OutOfMemory,
                else => error.InvalidJson,
            };
            switch (tok) {
                .number => |s| {
                    if (num_len == 0) {
                        num_slice = s;
                    } else {
                        if (num_len + s.len > num_buf.len) return error.BadTokenId;
                        @memcpy(num_buf[num_len .. num_len + s.len], s);
                        num_len += s.len;
                        num_slice = num_buf[0..num_len];
                    }
                    break;
                },
                .partial_number => |s| {
                    if (num_len + s.len > num_buf.len) return error.BadTokenId;
                    @memcpy(num_buf[num_len .. num_len + s.len], s);
                    num_len += s.len;
                },
                else => return error.InvalidJson,
            }
        }
        if (num_slice.len == 0 or num_slice[0] == '-' or std.mem.indexOfAny(u8, num_slice, ".eE") != null) {
            return error.BadTokenId;
        }
        const id = std.fmt.parseInt(u32, num_slice, 10) catch return error.BadTokenId;
        try ids.append(allocator, id);
    }

    const end_t = scanner.peekNextTokenType() catch return error.InvalidJson;
    if (end_t != .end_of_document) return error.InvalidJson;
    return ids.toOwnedSlice(allocator);
}

test "error-path: parseFromSlice, parseFromSliceMaxDepth, parseFromSliceLeaky, parseFromSliceLeakyMaxDepth, extractTopLevelRawValues, parseU32ArrayAlloc" {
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

            const keys = [_][]const u8{ "model", "prompt" };
            var vals: [keys.len]?[]const u8 = undefined;
            try extractTopLevelRawValues(a, "{\"model\":\"new\",\"unknown\":[1,2,3],\"prompt\":\"hi\"}", &keys, &vals);
            try std.testing.expectEqualStrings("\"new\"", vals[0].?);
            try std.testing.expectEqualStrings("\"hi\"", vals[1].?);
            // Duplicate top-level keys (both known and unknown) are refused identically to std.json.parseFromSlice.
            if (extractTopLevelRawValues(a, "{\"model\":\"a\",\"model\":\"b\"}", &keys, &vals)) {
                return error.TestUnexpectedResult;
            } else |err| switch (err) {
                error.OutOfMemory => return error.OutOfMemory,
                error.InvalidJson => {},
                else => return error.TestUnexpectedResult,
            }
            if (extractTopLevelRawValues(a, "{\"x\":1,\"\\u0078\":2}", &keys, &vals)) {
                return error.TestUnexpectedResult;
            } else |err| switch (err) {
                error.OutOfMemory => return error.OutOfMemory,
                error.InvalidJson => {},
                else => return error.TestUnexpectedResult,
            }

            const ids = try parseU32ArrayAlloc(a, "[10, 20, 30]");
            defer a.free(ids);
            try std.testing.expectEqualSlices(u32, &.{ 10, 20, 30 }, ids);
        }
    }.run, .{});
}
