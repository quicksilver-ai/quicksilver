// SPDX-License-Identifier: Apache-2.0
//! Final-order `#667` MU-2 live GPU dispatch coverage gate for `qwen4-fus-parity`.
//!
//! Imported LAST in `packages/groups/qwen4/parity_root.zig` so every parity and coverage
//! test records its live dispatched `Pipeline.kernel_id` into `qs.encoder` before this gate runs.

const std = @import("std");
const builtin = @import("builtin");
const qs = @import("quicksilver");

const GATE_TEST_SUFFIX = "qwen4_fus: #667 MU-2 live GPU dispatch coverage gate";

test "qwen4_fus: #667 MU-2 live GPU dispatch coverage gate" {
    const last_test = builtin.test_functions[builtin.test_functions.len - 1];
    if (!std.mem.endsWith(u8, last_test.name, GATE_TEST_SUFFIX)) {
        std.debug.print("[MU-2 QWEN4 ORDER ERROR] gate test must be last in binary, found '{s}'\n", .{last_test.name});
        return error.GateTestNotLast;
    }

    const tsv = @embedFile("kernel_gpu_coverage.tsv");
    const total_dispatched = qs.encoder.dispatchedKernelCountForTest();
    try std.testing.expect(total_dispatched > 0);

    var checked: usize = 0;
    var missing: usize = 0;

    var lines = std.mem.splitScalar(u8, tsv, '\n');
    while (lines.next()) |raw| {
        const line = std.mem.trim(u8, raw, " \t\r");
        if (line.len == 0 or line[0] == '#') continue;
        var cols = std.mem.splitScalar(u8, line, '\t');
        const kname = cols.next() orelse continue;
        const uname = cols.next() orelse continue;
        const suite = cols.next() orelse continue;
        _ = cols.next() orelse return error.InvalidCapabilityTag;
        if (!std.mem.eql(u8, suite, "qwen4-fus-parity")) continue;

        checked += 1;
        if (!qs.encoder.wasKernelDispatchedForTest(kname)) {
            std.debug.print("[MU-2 MISSING QWEN4 DISPATCH] {s}\t{s}\t{s}\n", .{ kname, uname, suite });
            missing += 1;
        }
    }

    std.debug.print("[MU-2 QWEN4 GATE] dispatched_unique={d} checked_qwen4_rows={d} missing={d}\n", .{
        total_dispatched,
        checked,
        missing,
    });
    try std.testing.expect(checked > 0);
    try std.testing.expectEqual(@as(usize, 0), missing);
}
