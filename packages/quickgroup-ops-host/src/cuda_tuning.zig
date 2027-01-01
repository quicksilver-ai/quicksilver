// SPDX-License-Identifier: Apache-2.0
//! Chip-independent thread selector for `QPK_SETTING_CUDA_RMS_THREADS`.
//!
//! `qsenv.RmsFormula` owns the formula grammar and its bounds; `packages/quicksilver-core/config.zig` parses the value
//! once on the first configuration load.

const std = @import("std");
const qsenv = @import("qsenv");
const RmsFormula = qsenv.RmsFormula;

/// Pure width selector over a pre-parsed recipe formula (never inspects chip names, never fails).
/// The matched recipe setting (`QPK_SETTING_CUDA_RMS_THREADS`) alone decides the launch width (#296 D27).
pub fn select(formula: *const RmsFormula, width: u32) u32 {
    if (formula.len == 0) return 256;
    for (formula.rules[0..formula.len]) |r| {
        if (width <= r.limit) return r.threads;
    }
    return 256;
}

pub fn threads(width: u32, formula: ?[]const u8) error{InvalidShape}!u32 {
    const parsed = try RmsFormula.parse(formula);
    return select(&parsed, width);
}

test "CUDA RMSNorm launch formula is purely recipe-driven (no chip-name gate, #296 D27 bug test 4)" {
    const formula = "128:32,512:64,2048:128,max:256";
    const parsed = try RmsFormula.parse(formula);
    for ([_]u32{ 1, 128, 129, 512, 513, 2048, 2049, 4096 }, [_]u32{ 32, 32, 64, 64, 128, 128, 256, 256 }) |width, expected| {
        try std.testing.expectEqual(expected, select(&parsed, width));
        try std.testing.expectEqual(expected, try threads(width, formula));
    }
    // Without a recipe formula, every width uses the default 256 threads.
    try std.testing.expectEqual(@as(u32, 256), select(&RmsFormula.default, 1));
    try std.testing.expectEqual(@as(u32, 256), try threads(1, null));
    for ([_][]const u8{ "max:33", "max:0", "max:512", "8:32", "max:32,4:64", "4:32,3:64,max:128" }) |bad| {
        try std.testing.expectError(error.InvalidShape, RmsFormula.parse(bad));
        try std.testing.expectError(error.InvalidShape, threads(1, bad));
    }
}
