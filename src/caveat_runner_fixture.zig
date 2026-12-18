//! Fixture tests for src/caveat_test_runner.zig (build.zig runs them under that runner and checks
//! the results file): one probe per status the runner can report.
const std = @import("std");

test "gpu: caveat:ok \u{2014} passes" {}

test "gpu: caveat:bad \u{2014} fails" {
    try std.testing.expect(false);
}

test "gpu: caveat:skip \u{2014} is skipped" {
    return error.SkipZigTest;
}

test "gpu: caveat:leak \u{2014} leaks" {
    _ = try std.testing.allocator.alloc(u8, 1);
}

test "gpu: caveat:logs \u{2014} logs an error and returns" {
    std.log.err("a logged error", .{});
}
