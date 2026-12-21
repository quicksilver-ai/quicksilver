// SPDX-License-Identifier: Apache-2.0
//! Chip-independent parser and selector for `QPK_SETTING_CUDA_RMS_THREADS`.
//!
//! `RmsFormula.parse` validates the formula syntax and bounds once on the first
//! configuration load (`src/config.zig`) on every chip/OS so malformed formulas
//! fail closed with `Error.InvalidEnvValue` rather than silently succeeding on
//! non-3090 GPUs.

const std = @import("std");
const qsenv = @import("qsenv");

pub const MAX_RULES: usize = 32;
const RMS_THREADS_SPEC = qsenv.specFor(.cuda_rms_threads);

pub const Rule = struct {
    limit: u32,
    threads: u32,
};

pub const RmsFormula = struct {
    rules: [MAX_RULES]Rule = undefined,
    len: usize = 0,

    pub const default: RmsFormula = .{};

    /// Pure chip-independent parser for `<limit>:<threads>,...,max:<threads>`.
    /// Null or empty input yields `.default` (256 threads).
    pub fn parse(formula: ?[]const u8) error{InvalidShape}!RmsFormula {
        const raw = formula orelse return default;
        if (raw.len == 0) return default;
        var out: RmsFormula = .{};
        var parts = std.mem.splitScalar(u8, raw, ',');
        var previous: u32 = 0;
        var complete = false;
        while (parts.next()) |part| {
            if (complete) return error.InvalidShape;
            if (out.len >= MAX_RULES) return error.InvalidShape;
            const colon = std.mem.indexOfScalar(u8, part, ':') orelse return error.InvalidShape;
            complete = std.mem.eql(u8, part[0..colon], "max");
            const limit = if (complete) std.math.maxInt(u32) else std.fmt.parseInt(u32, part[0..colon], 10) catch return error.InvalidShape;
            if (limit <= previous) return error.InvalidShape;
            previous = limit;
            const count = std.fmt.parseInt(u32, part[colon + 1 ..], 10) catch return error.InvalidShape;
            if (count < RMS_THREADS_SPEC.min_uint or count > RMS_THREADS_SPEC.max_uint or count % RMS_THREADS_SPEC.step_uint != 0) return error.InvalidShape;
            out.rules[out.len] = .{ .limit = limit, .threads = count };
            out.len += 1;
        }
        if (!complete or out.len == 0) return error.InvalidShape;
        return out;
    }

    /// Pure chip + width selector over a pre-parsed formula (never parses, never fails).
    pub fn select(self: *const RmsFormula, chip: []const u8, width: u32) u32 {
        if (!std.mem.eql(u8, chip, "NVIDIA GeForce RTX 3090")) return 256;
        if (self.len == 0) return 256;
        for (self.rules[0..self.len]) |r| {
            if (width <= r.limit) return r.threads;
        }
        return 256;
    }
};

pub fn threads(chip: []const u8, width: u32, formula: ?[]const u8) error{InvalidShape}!u32 {
    const parsed = try RmsFormula.parse(formula);
    return parsed.select(chip, width);
}

test "3090 launch formula is exact, bounded, covers tails, and parse rejects bad formulas on every chip" {
    const formula = "128:32,512:64,2048:128,max:256";
    const parsed = try RmsFormula.parse(formula);
    for ([_]u32{ 1, 128, 129, 512, 513, 2048, 2049, 4096 }, [_]u32{ 32, 32, 64, 64, 128, 128, 256, 256 }) |width, expected| {
        try std.testing.expectEqual(expected, parsed.select("NVIDIA GeForce RTX 3090", width));
        try std.testing.expectEqual(expected, try threads("NVIDIA GeForce RTX 3090", width, formula));
    }
    try std.testing.expectEqual(@as(u32, 256), parsed.select("NVIDIA GeForce RTX 3090 Ti", 1));
    try std.testing.expectEqual(@as(u32, 256), try threads("NVIDIA GeForce RTX 3090 Ti", 1, formula));
    try std.testing.expectEqual(@as(u32, 256), try threads("NVIDIA GeForce RTX 3090", 1, null));
    for ([_][]const u8{ "max:33", "max:0", "max:512", "8:32", "max:32,4:64", "4:32,3:64,max:128" }) |bad| {
        try std.testing.expectError(error.InvalidShape, RmsFormula.parse(bad));
        try std.testing.expectError(error.InvalidShape, threads("NVIDIA GeForce RTX 3090", 1, bad));
        try std.testing.expectError(error.InvalidShape, threads("Apple M5 Max", 1, bad));
    }
}
