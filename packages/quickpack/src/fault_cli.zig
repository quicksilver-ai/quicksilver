//! Only this test executable has fault injection. Production uses main.zig.
const std = @import("std");
pub const main = @import("main.zig").main;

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
