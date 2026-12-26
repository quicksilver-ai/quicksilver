// SPDX-License-Identifier: Apache-2.0

//! The box checks the shared harness's run1 makes around each server, ported for `qsrv bench` (macOS only):
//! - `emptyBoxWait`: before each server starts, at most 40 tries 3 s apart until no other `qsrv` or `mlx-serve`
//!   process of this user runs (`pgrep -qx -u <uid>`) and `memory_pressure` reports at least 80 % of memory free.
//!   A box that never empties stops the cell ("120 s after ... a server still runs or only N% memory is free").
//! - `usedGib`: the memory guard's reading, `vm_stat` active + wired + compressor pages times the page size, in whole
//!   GiB (run1's `guard`). Null when `vm_stat` gives no reading: the guard is blind and stops the server.

const std = @import("std");

const Allocator = std.mem.Allocator;

pub const EMPTY_TRIES: u32 = 40;
pub const EMPTY_SLEEP_MS: i64 = 3000;
pub const MIN_FREE_PCT: u64 = 80;
pub const SERVER_NAMES = [_][]const u8{ "mlx-serve", "qsrv" };

const ToolResult = struct {
    out: []u8,
    exited: ?u8,
};

/// Runs a system tool and returns its standard output (at most 1 MiB) and its exit code (null: it did not exit).
fn tool(io: std.Io, gpa: Allocator, argv: []const []const u8) !ToolResult {
    var child = try std.process.spawn(io, .{ .argv = argv, .stdin = .ignore, .stdout = .pipe, .stderr = .ignore });
    var rbuf: [4096]u8 = undefined;
    var r = child.stdout.?.reader(io, &rbuf);
    const out = r.interface.allocRemaining(gpa, .limited(1 << 20)) catch |err| {
        child.kill(io);
        return err;
    };
    errdefer gpa.free(out);
    const term = try child.wait(io);
    return .{ .out = out, .exited = switch (term) {
        .exited => |c| c,
        else => null,
    } };
}

/// The other `name` processes of this user (pgrep -x -u <uid> <name>), not counting `self_pid`.
fn othersRunning(io: std.Io, gpa: Allocator, name: []const u8, self_pid: i32) !bool {
    var uid_buf: [16]u8 = undefined;
    const uid = try std.fmt.bufPrint(&uid_buf, "{d}", .{std.c.getuid()});
    const r = try tool(io, gpa, &.{ "/usr/bin/pgrep", "-x", "-u", uid, name });
    defer gpa.free(r.out);
    var it = std.mem.tokenizeAny(u8, r.out, " \r\n");
    while (it.next()) |w| {
        const pid = std.fmt.parseInt(i32, w, 10) catch continue;
        if (pid != self_pid) return true;
    }
    return false;
}

/// `memory_pressure`'s free percentage: the last "N%" on its last line (run1: findall "[0-9]*%" there).
pub fn parseFreePct(text: []const u8) ?u64 {
    const trimmed = std.mem.trimEnd(u8, text, "\r\n");
    const nl = std.mem.lastIndexOfScalar(u8, trimmed, '\n');
    const last = if (nl) |k| trimmed[k + 1 ..] else trimmed;
    const pct = std.mem.lastIndexOfScalar(u8, last, '%') orelse return null;
    var start = pct;
    while (start > 0 and std.ascii.isDigit(last[start - 1])) start -= 1;
    if (start == pct) return null;
    return std.fmt.parseInt(u64, last[start..pct], 10) catch null;
}

pub const BoxState = struct {
    server_running: bool,
    free_pct: ?u64,

    pub fn empty(s: BoxState) bool {
        return !s.server_running and (s.free_pct orelse 0) >= MIN_FREE_PCT;
    }
};

pub fn readBox(io: std.Io, gpa: Allocator, self_pid: i32) !BoxState {
    var running = false;
    for (SERVER_NAMES) |n| running = running or try othersRunning(io, gpa, n, self_pid);
    const mp = try tool(io, gpa, &.{"/usr/bin/memory_pressure"});
    defer gpa.free(mp.out);
    return .{ .server_running = running, .free_pct = parseFreePct(mp.out) };
}

/// Null when the box is empty within the tries; else why not (allocated).
pub fn emptyBoxWait(io: std.Io, gpa: Allocator, self_pid: i32) !?[]u8 {
    var i: u32 = 1;
    while (true) : (i += 1) {
        const s = try readBox(io, gpa, self_pid);
        if (s.empty()) return null;
        if (i == EMPTY_TRIES) {
            if (s.free_pct) |p| return try std.fmt.allocPrint(gpa, "120 s after the start a server still runs or only {d}% memory is free", .{p});
            return try std.fmt.allocPrint(gpa, "120 s after the start a server still runs or memory_pressure gave no free percentage", .{});
        }
        io.sleep(std.Io.Duration.fromMilliseconds(EMPTY_SLEEP_MS), .awake) catch {};
    }
}

/// run1's vm_stat rules: the page size from "page size of N", then the field of the last line each rule matches.
pub fn parseVmStatUsedGib(text: []const u8) ?u64 {
    var page: ?u64 = null;
    var active: ?u64 = null;
    var wired: ?u64 = null;
    var compressor: ?u64 = null;
    var lines = std.mem.splitScalar(u8, text, '\n');
    while (lines.next()) |line| {
        var fields: [8][]const u8 = undefined;
        var n: usize = 0;
        var it = std.mem.tokenizeAny(u8, line, " \t\r");
        while (it.next()) |f| {
            if (n == fields.len) break;
            fields[n] = f;
            n += 1;
        }
        if (std.mem.indexOf(u8, line, "page size of") != null) {
            for (fields[0..n], 0..) |f, k| {
                if (std.mem.eql(u8, f, "of") and k + 1 < n) page = leadingNumber(fields[k + 1]);
            }
        }
        if (std.mem.startsWith(u8, line, "Pages active") and n > 2) active = leadingNumber(fields[2]);
        if (std.mem.startsWith(u8, line, "Pages wired down") and n > 3) wired = leadingNumber(fields[3]);
        if (std.mem.indexOf(u8, line, "occupied by compressor") != null and n > 4) compressor = leadingNumber(fields[4]);
    }
    const pg = page orelse return null;
    if (pg == 0) return null;
    const pages = (active orelse 0) + (wired orelse 0) + (compressor orelse 0);
    return pages * pg / (1 << 30);
}

/// awk's number of a field: its leading digits (0 when it has none).
fn leadingNumber(f: []const u8) u64 {
    var end: usize = 0;
    while (end < f.len and std.ascii.isDigit(f[end])) end += 1;
    return std.fmt.parseInt(u64, f[0..end], 10) catch 0;
}

pub fn usedGib(io: std.Io, gpa: Allocator) ?u64 {
    const r = tool(io, gpa, &.{"/usr/bin/vm_stat"}) catch return null;
    defer gpa.free(r.out);
    return parseVmStatUsedGib(r.out);
}
