// SPDX-License-Identifier: Apache-2.0
//! Zero-timing 0-ULP bit-exact parity check of `quickgroup-llm` Slices 2, 3, and 4
//! against `origin/main:src/metal/qs_llm.metal`.

const std = @import("std");
const cases = @import("s234_cases.zig");

const ParityRunner = struct {
    pub fn runPair(
        key: []const u8,
        dtype: []const u8,
        ctx: anytype,
        comptime run_ctrl: fn (@TypeOf(ctx)) anyerror!void,
        comptime run_cand: fn (@TypeOf(ctx)) anyerror!void,
        comptime check_last: fn (@TypeOf(ctx)) cases.BitCmp,
    ) !void {
        try run_ctrl(ctx);
        try run_cand(ctx);
        const cmp = check_last(ctx);
        std.debug.print("PARITY key={s} dtype={s} bits={s} diffs={d}\n", .{
            key,
            dtype,
            if (cmp.same) "same" else "differ",
            cmp.diff_count,
        });
        try std.testing.expect(cmp.same);
    }
};

test "quickgroup-llm: Slice 2 0-ULP bit-exact vs main qs_llm.metal" {
    try cases.runSlice2(ParityRunner, std.testing.allocator);
}

test "quickgroup-llm: Slice 3 0-ULP bit-exact vs main qs_llm.metal" {
    try cases.runSlice3(ParityRunner, std.testing.allocator);
}

test "quickgroup-llm: Slice 4 0-ULP bit-exact vs main qs_llm.metal" {
    try cases.runSlice4(ParityRunner, std.testing.allocator);
}
