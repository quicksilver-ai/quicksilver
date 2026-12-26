//! Real Zig test fixture for `scripts/ci/run-gpu-tests.py` protocol fidelity checks.
//! Compiled with the pinned Zig (`zig test --test-no-exec`) and the runner of the GPU suite
//! (`gpu_test_runner.zig`), so any Zig wire-protocol change in `std.zig.Server` / `TestResults`
//! is caught immediately in CI.

const std = @import("std");

export fn qs_gpu_test_before_each() void {}

test "pass" {
    try std.testing.expectEqual(@as(u32, 42), 42);
}

test "fail" {
    return error.IntentionalFail;
}

test "skip" {
    return error.SkipZigTest;
}

test "leak" {
    _ = try std.testing.allocator.alloc(u8, 64);
}

test "log_err" {
    std.log.err("intentional log error for runner selftest", .{});
}
