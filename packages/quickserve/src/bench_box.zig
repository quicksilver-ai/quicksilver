// SPDX-License-Identifier: Apache-2.0

//! The box checks the shared harness's run1 makes around each server, ported for `qsrv bench` (macOS only):
//! - `emptyBoxWait`: before each server starts, at most 40 tries 3 s apart until no other `qsrv` or `mlx-serve`
//!   process of this user runs (`pgrep -qx -u <uid>`) and `memory_pressure` reports at least 80 % of memory free.
//!   A box that never empties stops the cell ("120 s after ... a server still runs or only N% memory is free").
//! - `usedGib`: the memory guard's reading, `vm_stat` active + wired + compressor pages times the page size, in whole
//!   GiB (run1's `guard`). Null when `vm_stat` gives no reading: the guard is blind and stops the server.
//! - `samplePageouts` / `sampleMem`: the memory timeline's readings (run1's `mem`: `sysctl -n vm.swapusage`, `vm_stat`
//!   and `ioreg -r -d 1 -w 0 -c IOAccelerator`, GB = 1e9 B).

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

/// Runs a system tool and returns its standard output (at most 4 MiB) and its exit code (null: it did not exit).
fn tool(io: std.Io, gpa: Allocator, argv: []const []const u8) !ToolResult {
    var child = try std.process.spawn(io, .{ .argv = argv, .stdin = .ignore, .stdout = .pipe, .stderr = .ignore });
    var rbuf: [4096]u8 = undefined;
    var r = child.stdout.?.reader(io, &rbuf);
    const out = r.interface.allocRemaining(gpa, .limited(4 << 20)) catch |err| {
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

/// Parsed fields from the harness's `vm()` reader across `sysctl -n vm.swapusage`, `vm_stat` and `ioreg`.
pub const MemStats = struct {
    page_size: f64 = 0,
    free: f64 = 0,
    active: f64 = 0,
    inactive: f64 = 0,
    speculative: f64 = 0,
    wired: f64 = 0,
    purgeable: f64 = 0,
    file_backed: f64 = 0,
    anonymous: f64 = 0,
    compressor: f64 = 0,
    pageouts: f64 = 0,
    swap_bytes: f64 = 0,
    gpu_in_use_bytes: f64 = 0,
};

/// One row of the harness's `memory.tsv` (GB = 1e9 B, matching run1's `mem()`).
pub const MemSample = struct {
    used_gb: f64 = 0,
    free_gb: f64 = 0,
    inactive_gb: f64 = 0,
    compressor_gb: f64 = 0,
    swap_gb: f64 = 0,
    pageouts: i64 = 0,
    mlx_gb: f64 = 0,
    physical_gb: f64 = 0,
    file_gb: f64 = 0,
    wired_gb: f64 = 0,

    pub fn fromStats(st: MemStats, pageouts0: f64) MemSample {
        const g = st.page_size / 1e9;
        const po_diff = st.pageouts - pageouts0;
        const po: i64 = if (std.math.isFinite(po_diff)) blk: {
            const tr = @trunc(po_diff);
            const lo: f64 = @floatFromInt(std.math.minInt(i64));
            const hi: f64 = 9.0e18;
            if (tr <= lo) break :blk std.math.minInt(i64);
            if (tr >= hi) break :blk std.math.maxInt(i64);
            break :blk @intFromFloat(tr);
        } else 0;
        return .{
            .used_gb = (st.wired + st.anonymous - st.purgeable + st.compressor) * g,
            .free_gb = st.free * g,
            .inactive_gb = st.inactive * g,
            .compressor_gb = st.compressor * g,
            .swap_gb = st.swap_bytes / 1e9,
            .pageouts = po,
            .mlx_gb = st.gpu_in_use_bytes / 1e9,
            .physical_gb = (st.wired + st.active + st.inactive + st.compressor) * g,
            .file_gb = st.file_backed * g,
            .wired_gb = st.wired * g,
        };
    }
};

/// awk's string-to-number (`anum`): longest leading decimal/scientific number (leading blanks skipped), else 0.
pub fn parseAwkFloat(s: []const u8) f64 {
    var i: usize = 0;
    while (i < s.len and (s[i] == ' ' or s[i] == '\t' or s[i] == '\n')) i += 1;
    const start = i;
    if (i < s.len and (s[i] == '+' or s[i] == '-')) i += 1;
    var has_digits = false;
    while (i < s.len and std.ascii.isDigit(s[i])) : (i += 1) has_digits = true;
    if (i < s.len and s[i] == '.') {
        i += 1;
        while (i < s.len and std.ascii.isDigit(s[i])) : (i += 1) has_digits = true;
    }
    if (!has_digits) return 0;
    var end = i;
    if (i < s.len and (s[i] == 'e' or s[i] == 'E')) {
        var j = i + 1;
        if (j < s.len and (s[j] == '+' or s[j] == '-')) j += 1;
        var exp_digits = false;
        while (j < s.len and std.ascii.isDigit(s[j])) : (j += 1) exp_digits = true;
        if (exp_digits) end = j;
    }
    return std.fmt.parseFloat(f64, s[start..end]) catch 0;
}

/// Parses `sysctl -n vm.swapusage` output using run1's `vm()` rule: last `used = <num><unit>` field on a line,
/// where `G` = 1073741824, `K` = 1024, otherwise (`M`) = 1048576.
pub fn parseSwapUsageBytes(text: []const u8) f64 {
    var out: f64 = 0;
    var lines = std.mem.splitScalar(u8, text, '\n');
    while (lines.next()) |line| {
        const idx = std.mem.lastIndexOf(u8, line, "used = ") orelse continue;
        const rest = line[idx + "used = ".len ..];
        var it = std.mem.tokenizeAny(u8, rest, " \t\r");
        const f1 = it.next() orelse "";
        const u: u8 = if (f1.len > 0) f1[f1.len - 1] else 0;
        const mult: f64 = if (u == 'G') 1073741824.0 else if (u == 'K') 1024.0 else 1048576.0;
        out = parseAwkFloat(f1) * mult;
    }
    return out;
}

/// Parses `ioreg -r -d 1 -w 0 -c IOAccelerator` output using run1's rule: the last `"In use system memory"=<digits>`.
pub fn parseIoregInUseBytes(text: []const u8) f64 {
    const needle = "\"In use system memory\"=";
    var out: f64 = 0;
    var pos: usize = 0;
    while (std.mem.indexOfPos(u8, text, pos, needle)) |at| {
        const start = at + needle.len;
        var end = start;
        while (end < text.len and std.ascii.isDigit(text[end])) end += 1;
        out = parseAwkFloat(text[start..end]);
        pos = end;
    }
    return out;
}

/// run1's `vm()` rules on `vm_stat` output: each key is the field of the last line its rule matches.
pub fn parseVmStat(text: []const u8) MemStats {
    var st: MemStats = .{};
    var lines = std.mem.splitScalar(u8, text, '\n');
    while (lines.next()) |line| {
        var fields: [10][]const u8 = undefined;
        var n: usize = 0;
        var it = std.mem.tokenizeAny(u8, line, " \t\r");
        while (it.next()) |f| {
            if (n == fields.len) break;
            fields[n] = f;
            n += 1;
        }
        if (std.mem.indexOf(u8, line, "page size of") != null) {
            for (fields[0..n], 0..) |f, k| {
                if (std.mem.eql(u8, f, "of") and k + 1 < n) st.page_size = parseAwkFloat(fields[k + 1]);
            }
        }
        if (std.mem.startsWith(u8, line, "Pages free") and n > 2) st.free = parseAwkFloat(fields[2]);
        if (std.mem.startsWith(u8, line, "Pages active") and n > 2) st.active = parseAwkFloat(fields[2]);
        if (std.mem.startsWith(u8, line, "Pages inactive") and n > 2) st.inactive = parseAwkFloat(fields[2]);
        if (std.mem.startsWith(u8, line, "Pages speculative") and n > 2) st.speculative = parseAwkFloat(fields[2]);
        if (std.mem.startsWith(u8, line, "Pages wired down") and n > 3) st.wired = parseAwkFloat(fields[3]);
        if (std.mem.startsWith(u8, line, "Pages purgeable") and n > 2) st.purgeable = parseAwkFloat(fields[2]);
        if (std.mem.startsWith(u8, line, "File-backed pages") and n > 2) st.file_backed = parseAwkFloat(fields[2]);
        if (std.mem.startsWith(u8, line, "Anonymous pages") and n > 2) st.anonymous = parseAwkFloat(fields[2]);
        if (std.mem.indexOf(u8, line, "occupied by compressor") != null and n > 4) st.compressor = parseAwkFloat(fields[4]);
        if (std.mem.startsWith(u8, line, "Pageouts") and n > 1) st.pageouts = parseAwkFloat(fields[1]);
    }
    return st;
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

/// Initial `Pageouts` baseline from `/usr/bin/vm_stat` (run1's `po0`).
pub fn samplePageouts(io: std.Io, gpa: Allocator) f64 {
    const r = tool(io, gpa, &.{"/usr/bin/vm_stat"}) catch return 0;
    defer gpa.free(r.out);
    return parseVmStat(r.out).pageouts;
}

/// One memory timeline tick using run1's exact tools (`sysctl -n vm.swapusage`, `vm_stat`,
/// `ioreg -r -d 1 -w 0 -c IOAccelerator`).
pub fn sampleMem(io: std.Io, gpa: Allocator, pageouts0: f64) MemSample {
    var st: MemStats = .{};
    if (tool(io, gpa, &.{ "/usr/sbin/sysctl", "-n", "vm.swapusage" })) |r| {
        defer gpa.free(r.out);
        st.swap_bytes = parseSwapUsageBytes(r.out);
    } else |_| {}
    if (tool(io, gpa, &.{"/usr/bin/vm_stat"})) |r| {
        defer gpa.free(r.out);
        const vm_st = parseVmStat(r.out);
        st.page_size = vm_st.page_size;
        st.free = vm_st.free;
        st.active = vm_st.active;
        st.inactive = vm_st.inactive;
        st.speculative = vm_st.speculative;
        st.wired = vm_st.wired;
        st.purgeable = vm_st.purgeable;
        st.file_backed = vm_st.file_backed;
        st.anonymous = vm_st.anonymous;
        st.compressor = vm_st.compressor;
        st.pageouts = vm_st.pageouts;
    } else |_| {}
    if (tool(io, gpa, &.{ "/usr/sbin/ioreg", "-r", "-d", "1", "-w", "0", "-c", "IOAccelerator" })) |r| {
        defer gpa.free(r.out);
        st.gpu_in_use_bytes = parseIoregInUseBytes(r.out);
    } else |_| {}
    return MemSample.fromStats(st, pageouts0);
}
