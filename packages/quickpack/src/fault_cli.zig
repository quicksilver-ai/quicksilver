//! Only this test executable has fault injection. Production uses main.zig.
const std = @import("std");
const cpu_level = @import("quickdevice").cpu_level;
pub const main = @import("main.zig").main;

/// The level that `QPK_TEST_X86_LEVEL` names, for the tests of `min_cpu`.
pub fn x86Level() ?cpu_level.X86Level {
    const value = std.c.getenv("QPK_TEST_X86_LEVEL") orelse return cpu_level.host();
    return std.meta.stringToEnum(cpu_level.X86Level, std.mem.span(value)) orelse @panic("QPK_TEST_X86_LEVEL names no level");
}

pub fn inject(point: []const u8) !void {
    // One point, or some with commas between them.
    const value = std.c.getenv("QPK_TEST_FAILPOINT") orelse return;
    var wanted = std.mem.splitScalar(u8, std.mem.span(value), ',');
    while (wanted.next()) |w| {
        if (std.mem.eql(u8, w, point)) break;
    } else return;
    if (std.mem.startsWith(u8, point, "crash:")) std.process.exit(86);
    if (std.mem.startsWith(u8, point, "fail:")) return error.SyncFailed;
    if (std.mem.startsWith(u8, point, "pause:")) {
        // The test runs another command now, and then sends SIGCONT.
        _ = std.c.raise(.STOP);
        return;
    }
    return error.NoSpaceLeft;
}
