//! Only this test executable has fault injection. Production uses main.zig.
const std = @import("std");
pub const main = @import("main.zig").main;

pub fn inject(point: []const u8) !void {
    const value = std.c.getenv("QPK_TEST_FAILPOINT") orelse return;
    if (!std.mem.eql(u8, std.mem.span(value), point)) return;
    if (std.mem.startsWith(u8, point, "crash:")) std.process.exit(86);
    if (std.mem.startsWith(u8, point, "fail:")) return error.SyncFailed;
    return error.NoSpaceLeft;
}

/// Test-only NAX observer stub for CLI integration tests (`QPK_TEST_OBSERVE_NAX=1|0|true|false`).
/// Only `qpk-fault-cli` defines this hook; the shipped `qpk` binary (`main.zig`) has no stub.
pub fn observeNax(_: std.mem.Allocator) !?bool {
    const value = std.c.getenv("QPK_TEST_OBSERVE_NAX") orelse return null;
    const s = std.mem.trim(u8, std.mem.span(value), " \t\r\n");
    if (s.len == 0) return null;
    if (std.mem.eql(u8, s, "1") or std.ascii.eqlIgnoreCase(s, "true")) return true;
    if (std.mem.eql(u8, s, "0") or std.ascii.eqlIgnoreCase(s, "false")) return false;
    return error.InvalidTestStub;
}
