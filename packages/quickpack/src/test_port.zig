// SPDX-License-Identifier: Apache-2.0
//! Shared port-file helper for loopback HTTP test servers.
//!
//! Loopback test servers bind port 0 and publish their chosen TCP port atomically
//! (write `<port_file>.tmp`, then `os.replace` onto `<port_file>`). All Zig tests
//! read that file through `waitForPortFile`, which never accepts an empty or
//! incomplete file.

const std = @import("std");
const fsopen = @import("fsopen");
const qsgate = @import("qsgate");

/// Polls `port_file` until it contains a complete, valid non-zero TCP port (1..=65535).
pub fn waitForPortFile(allocator: std.mem.Allocator, io: std.Io, port_file: []const u8) !u16 {
    return waitForPortFileWithBudget(allocator, io, port_file, 600);
}

pub fn waitForPortFileWithBudget(
    allocator: std.mem.Allocator,
    io: std.Io,
    port_file: []const u8,
    max_attempts: usize,
) !u16 {
    var tries: usize = 0;
    while (tries < max_attempts) : (tries += 1) {
        if (try tryReadPort(allocator, port_file)) |port| {
            return port;
        }
        try std.Io.sleep(io, .fromMilliseconds(25), .awake);
    }
    return error.PortFileTimeout;
}

/// Attempts one non-blocking read of `port_file`. Returns `null` if the file does not
/// exist yet, is empty, or does not yet parse as a valid non-zero `u16` port.
pub fn tryReadPort(allocator: std.mem.Allocator, port_file: []const u8) !?u16 {
    const raw = (try fsopen.readOptional(allocator, fsopen.CWD, port_file, .{
        .source = .typed,
        .max_bytes = 64,
    })) orelse return null;
    defer allocator.free(raw);
    return parsePortText(raw);
}

pub fn parsePortText(raw: []const u8) ?u16 {
    const trimmed = std.mem.trim(u8, raw, " \t\r\n");
    if (trimmed.len == 0 or trimmed.len > 5) return null;
    var value: u32 = 0;
    for (trimmed) |c| {
        if (!std.ascii.isDigit(c)) return null;
        value = value * 10 + (c - '0');
    }
    if (value == 0 or value > std.math.maxInt(u16)) return null;
    return @intCast(value);
}

test "error-path: waitForPortFile, waitForPortFileWithBudget, tryReadPort" {
    const a = std.testing.allocator;
    const io = std.testing.io;

    try std.testing.expectEqual(@as(?u16, null), parsePortText(""));
    try std.testing.expectEqual(@as(?u16, null), parsePortText("   \r\n"));
    try std.testing.expectEqual(@as(?u16, null), parsePortText("0\n"));
    try std.testing.expectEqual(@as(?u16, null), parsePortText("abc"));
    try std.testing.expectEqual(@as(?u16, null), parsePortText("70000"));
    try std.testing.expectEqual(@as(?u16, 18080), parsePortText("18080\n"));
    try std.testing.expectEqual(@as(?u16, 443), parsePortText(" 443 \r\n"));

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root_abs = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(root_abs);
    const port_file = try std.fmt.allocPrint(a, "{s}/port.txt", .{root_abs});
    defer a.free(port_file);

    // Missing file times out cleanly instead of returning garbage.
    try std.testing.expectError(error.PortFileTimeout, waitForPortFileWithBudget(a, io, port_file, 1));

    // Empty file (simulating open-before-write race) must NOT be accepted.
    try tmp.dir.writeFile(io, .{ .sub_path = "port.txt", .data = "" });
    try std.testing.expectEqual(@as(?u16, null), try tryReadPort(a, port_file));
    try std.testing.expectError(error.PortFileTimeout, waitForPortFileWithBudget(a, io, port_file, 2));

    // Complete port file is accepted immediately by all helpers and under OOM injection.
    try tmp.dir.writeFile(io, .{ .sub_path = "port.txt", .data = "54321\n" });
    try std.testing.expectEqual(@as(u16, 54321), try waitForPortFile(a, io, port_file));
    try std.testing.expectEqual(@as(u16, 54321), try waitForPortFileWithBudget(a, io, port_file, 2));

    const runs = try qsgate.run(struct {
        fn body(alloc: std.mem.Allocator, io_arg: std.Io, pf: []const u8) !void {
            const p0 = (try tryReadPort(alloc, pf)).?;
            try std.testing.expectEqual(@as(u16, 54321), p0);
            const p1 = try waitForPortFileWithBudget(alloc, io_arg, pf, 2);
            try std.testing.expectEqual(@as(u16, 54321), p1);
            const p2 = try waitForPortFile(alloc, io_arg, pf);
            try std.testing.expectEqual(@as(u16, 54321), p2);
        }
    }.body, .{ io, port_file });
    try std.testing.expect(runs >= 1);
}
