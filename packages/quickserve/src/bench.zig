// SPDX-License-Identifier: Apache-2.0

//! `qsrv bench`: the shared test harness's standard cell, ported, for one model.
//!
//! The prompts are the harness's three standard prompts (embedded from `bench_prompts/`), or a folder of the user's
//! own (`--prompts <dir>`: `order.txt`, `SHA256SUMS`, one JSON request body per prompt). Every run is a fresh `qsrv`
//! server child and one request (bench_run.zig), in a folder of its own that is the server's HOME and keeps its log.
//! First each prompt runs once unmeasured (the pre-warm, no cool gate), then each prompt runs twice measured: the
//! harness's one-arm record (A A A A A A on p01 p01 p14 p14 p21 p21). Each prompt's figure is the mean of its two runs,
//! and the arm's figure is the average of the prompts' figures (the average of 3).
//!
//! As the harness's abba does over run1: a run that run1 would end with a nonzero exit stops the cell; a run that is
//! not valid (the reply rule, the log-line rule) is marked "no" and the cell goes on, reported "incomplete".
//!
//! Output: progress and a `COOL run=<n>` line per run on stderr; the tables, the verdict, its reasons and its flags on
//! stdout; one JSON file with every run.

const std = @import("std");
const fsopen = @import("fsopen");
const qpl = @import("quickpack_lookup");
const bench_stream = @import("bench_stream.zig");
const bench_run = @import("bench_run.zig");
const bench_cool = @import("bench_cool.zig");
const bench_regex = @import("bench_regex.zig");

const Allocator = std.mem.Allocator;

pub const MAX_META_FILE_BYTES: usize = 1024 * 1024;
pub const MAX_BODY_BYTES: usize = 64 * 1024 * 1024;
pub const GIB_F64: f64 = 1024.0 * 1024.0 * 1024.0;
pub const SEED: u64 = 1234;
pub const GREEDY_SAMPLING = "{\"temperature\":0}";

pub const WorkloadItem = struct {
    filename: []u8,
    prompt_id: []u8,
    body: []u8,
    body_sha256: [64]u8,

    pub fn deinit(self: *WorkloadItem, allocator: Allocator) void {
        allocator.free(self.filename);
        allocator.free(self.prompt_id);
        allocator.free(self.body);
    }
};

pub const WorkloadSet = struct {
    items: []WorkloadItem,

    pub fn deinit(self: *WorkloadSet, allocator: Allocator) void {
        for (self.items) |*item| item.deinit(allocator);
        allocator.free(self.items);
    }
};

pub const LoadError = error{
    WorkloadsDirOpenFailed,
    OrderFileReadFailed,
    EmptyOrderFile,
    InvalidWorkloadFilename,
    DuplicateWorkloadEntry,
    ChecksumsFileReadFailed,
    MalformedChecksumsFile,
    ConflictingChecksumEntry,
    MissingChecksum,
    MissingWorkloadFile,
    ChecksumMismatch,
    InvalidWorkloadJson,
    OutOfMemory,
};

pub const LoadDiagnostic = struct {
    detail_buf: [512]u8 = @splat(0),
    detail_len: usize = 0,

    pub fn set(self: *LoadDiagnostic, comptime fmt: []const u8, args: anytype) void {
        var w = std.Io.Writer.fixed(&self.detail_buf);
        if (w.print(fmt, args)) {
            self.detail_len = w.buffered().len;
        } else |_| {
            const n = self.detail_buf.len;
            const keep = @min(w.buffered().len, n - 1);
            self.detail_buf[keep] = '~';
            self.detail_len = keep + 1;
        }
    }

    pub fn message(self: *const LoadDiagnostic) []const u8 {
        return self.detail_buf[0..self.detail_len];
    }
};

/// The built-in prompts: the harness's standard p01, p14 and p21, byte for byte.
pub const BUILTIN_ORDER = @embedFile("bench_prompts/order.txt");
pub const BUILTIN_SUMS = @embedFile("bench_prompts/SHA256SUMS");
pub const BUILTIN_FILES = [_]struct { name: []const u8, body: []const u8 }{
    .{ .name = "p01.json", .body = @embedFile("bench_prompts/p01.json") },
    .{ .name = "p14.json", .body = @embedFile("bench_prompts/p14.json") },
    .{ .name = "p21.json", .body = @embedFile("bench_prompts/p21.json") },
};

fn isSafeSingleFilename(name: []const u8) bool {
    if (name.len == 0) return false;
    if (std.mem.eql(u8, name, ".") or std.mem.eql(u8, name, "..")) return false;
    for (name) |c| {
        if (c == '/' or c == '\\' or c == 0 or c < 0x20 or c == 0x7f) return false;
    }
    return true;
}

fn isHex64(s: []const u8) bool {
    if (s.len != 64) return false;
    for (s) |c| {
        if (!std.ascii.isHex(c)) return false;
    }
    return true;
}

fn sha256LowerHex(bytes: []const u8) [64]u8 {
    var digest: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(bytes, &digest, .{});
    return std.fmt.bytesToHex(digest, .lower);
}

fn promptIdFromFilename(filename: []const u8) []const u8 {
    if (std.mem.endsWith(u8, filename, ".json") and filename.len > 5) return filename[0 .. filename.len - 5];
    return filename;
}

/// Where the workload bytes come from: a folder, or the embedded built-in set.
const Source = union(enum) {
    dir: fsopen.Dir,
    builtin,

    fn read(self: *const Source, allocator: Allocator, name: []const u8, max: usize) ![]u8 {
        switch (self.*) {
            .dir => |d| return fsopen.readAlloc(allocator, d.fd, name, .{ .source = .project, .max_bytes = max }),
            .builtin => {
                if (std.mem.eql(u8, name, "order.txt")) return allocator.dupe(u8, BUILTIN_ORDER);
                if (std.mem.eql(u8, name, "SHA256SUMS")) return allocator.dupe(u8, BUILTIN_SUMS);
                for (BUILTIN_FILES) |f| {
                    if (std.mem.eql(u8, f.name, name)) return allocator.dupe(u8, f.body);
                }
                return error.FileNotFound;
            },
        }
    }
};

/// The built-in prompt set, checked against its own SHA256SUMS.
pub fn loadBuiltinWorkloads(allocator: Allocator, diag_out: ?*LoadDiagnostic) LoadError!WorkloadSet {
    const src: Source = .builtin;
    return loadFrom(allocator, &src, "built-in prompts", MAX_BODY_BYTES, diag_out);
}

/// Load and verify `order.txt`, `SHA256SUMS`, and every listed JSON workload body from `workloads_dir`.
pub fn loadWorkloads(
    allocator: Allocator,
    workloads_dir: []const u8,
    max_body_bytes: usize,
    diag_out: ?*LoadDiagnostic,
) LoadError!WorkloadSet {
    const dir = fsopen.openDir(allocator, fsopen.CWD, workloads_dir, .{
        .source = .typed,
        .max_bytes = 0,
    }) catch |err| {
        if (diag_out) |d| d.set("cannot open prompts folder '{s}': {s}", .{ workloads_dir, @errorName(err) });
        return error.WorkloadsDirOpenFailed;
    };
    var src: Source = .{ .dir = dir };
    defer src.dir.close();
    return loadFrom(allocator, &src, workloads_dir, max_body_bytes, diag_out);
}

fn loadFrom(
    allocator: Allocator,
    src: *const Source,
    label: []const u8,
    max_body_bytes: usize,
    diag_out: ?*LoadDiagnostic,
) LoadError!WorkloadSet {
    const order_bytes = src.read(allocator, "order.txt", MAX_META_FILE_BYTES) catch |err| {
        if (err == error.OutOfMemory) return error.OutOfMemory;
        if (diag_out) |d| d.set("cannot read '{s}/order.txt': {s}", .{ label, @errorName(err) });
        return error.OrderFileReadFailed;
    };
    defer allocator.free(order_bytes);

    const sums_bytes = src.read(allocator, "SHA256SUMS", MAX_META_FILE_BYTES) catch |err| {
        if (err == error.OutOfMemory) return error.OutOfMemory;
        if (diag_out) |d| d.set("cannot read '{s}/SHA256SUMS': {s}", .{ label, @errorName(err) });
        return error.ChecksumsFileReadFailed;
    };
    defer allocator.free(sums_bytes);

    var expected_sums = std.StringHashMap([64]u8).init(allocator);
    defer {
        var it = expected_sums.keyIterator();
        while (it.next()) |k| allocator.free(k.*);
        expected_sums.deinit();
    }

    var sum_lines = std.mem.splitScalar(u8, sums_bytes, '\n');
    while (sum_lines.next()) |raw_line| {
        const line = std.mem.trim(u8, raw_line, " \t\r");
        if (line.len == 0 or line[0] == '#') continue;
        if (line.len < 66) {
            if (diag_out) |d| d.set("malformed SHA256SUMS line", .{});
            return error.MalformedChecksumsFile;
        }
        const hex_part = line[0..64];
        if (!isHex64(hex_part)) {
            if (diag_out) |d| d.set("invalid SHA-256 digest in SHA256SUMS", .{});
            return error.MalformedChecksumsFile;
        }
        if (line[64] != ' ' and line[64] != '\t') {
            if (diag_out) |d| d.set("malformed separator in SHA256SUMS", .{});
            return error.MalformedChecksumsFile;
        }
        var rest = std.mem.trimStart(u8, line[64..], " \t");
        if (rest.len > 0 and rest[0] == '*') rest = rest[1..];
        if (!isSafeSingleFilename(rest)) {
            if (diag_out) |d| d.set("unsafe filename '{s}' in SHA256SUMS", .{rest});
            return error.MalformedChecksumsFile;
        }
        var lower_hex: [64]u8 = undefined;
        for (hex_part, 0..) |c, idx| lower_hex[idx] = std.ascii.toLower(c);
        if (expected_sums.get(rest)) |prev| {
            if (!std.mem.eql(u8, &prev, &lower_hex)) {
                if (diag_out) |d| d.set("conflicting SHA256SUMS entries for '{s}'", .{rest});
                return error.ConflictingChecksumEntry;
            }
            continue;
        }
        const key_copy = try allocator.dupe(u8, rest);
        errdefer allocator.free(key_copy);
        try expected_sums.put(key_copy, lower_hex);
    }

    var seen_order = std.StringHashMap(void).init(allocator);
    defer seen_order.deinit();
    var items: std.ArrayList(WorkloadItem) = .empty;
    errdefer {
        for (items.items) |*item| item.deinit(allocator);
        items.deinit(allocator);
    }

    var order_lines = std.mem.splitScalar(u8, order_bytes, '\n');
    while (order_lines.next()) |raw_line| {
        const name = std.mem.trim(u8, raw_line, " \t\r");
        if (name.len == 0 or name[0] == '#') continue;
        if (!isSafeSingleFilename(name)) {
            if (diag_out) |d| d.set("invalid prompt filename '{s}' in order.txt", .{name});
            return error.InvalidWorkloadFilename;
        }
        if (seen_order.contains(name)) {
            if (diag_out) |d| d.set("duplicate prompt '{s}' in order.txt", .{name});
            return error.DuplicateWorkloadEntry;
        }
        const expected = expected_sums.get(name) orelse {
            if (diag_out) |d| d.set("prompt '{s}' missing from SHA256SUMS", .{name});
            return error.MissingChecksum;
        };
        const body = src.read(allocator, name, max_body_bytes) catch |err| {
            if (err == error.OutOfMemory) return error.OutOfMemory;
            if (diag_out) |d| d.set("cannot read prompt file '{s}': {s}", .{ name, @errorName(err) });
            return error.MissingWorkloadFile;
        };
        errdefer allocator.free(body);
        const actual = sha256LowerHex(body);
        if (!std.mem.eql(u8, &actual, &expected)) {
            if (diag_out) |d| d.set("SHA-256 mismatch for '{s}' (expected {s}, got {s})", .{ name, expected[0..], actual[0..] });
            return error.ChecksumMismatch;
        }
        const fname_copy = try allocator.dupe(u8, name);
        errdefer allocator.free(fname_copy);
        const pid_copy = try allocator.dupe(u8, promptIdFromFilename(name));
        errdefer allocator.free(pid_copy);
        try seen_order.put(fname_copy, {});
        try items.append(allocator, .{ .filename = fname_copy, .prompt_id = pid_copy, .body = body, .body_sha256 = actual });
    }

    if (items.items.len == 0) {
        if (diag_out) |d| d.set("order.txt contains no prompt entries", .{});
        return error.EmptyOrderFile;
    }
    return .{ .items = try items.toOwnedSlice(allocator) };
}

// ---- the cell

/// Steps of the harness's run1 that `qsrv bench` does not take. Printed at the start and kept in the JSON file.
pub const NOT_PORTED = [_][]const u8{
    "LOCK: qsrv bench takes no box lock",
    "WIRED_MB / USER_WIRE_B: the wired-memory limits are not checked",
    "SERVER_CWD: every server starts in this folder",
    "/usr/bin/time -l: the peak column is the server's own peak memory footprint at the end of its request (peak_bytes), the same macOS counter",
};

/// Measured runs of each prompt (the harness's one-arm record: A A A A A A on p01 p01 p14 p14 p21 p21).
pub const MEASURED_PER_PROMPT: usize = 2;

pub const UserEnv = qpl.HomeEnv;

pub const Options = struct {
    /// argv[0] = this executable, then the server flags every run gets.
    server_argv: []const []const u8,
    /// The bench's own environment: a server with its own HOME still uses the packages of this user.
    user: UserEnv,
    sampling_json: []const u8 = GREEDY_SAMPLING,
    /// The harness's SETTINGS (bench_stream.mapSettings), merged into each request's chat_template_kwargs.
    settings_json: ?[]const u8 = null,
    json_path: ?[]const u8 = null,
    /// A new folder for the runs: `<runs_dir>/<run>/` is that server's HOME and keeps its serve.log and memory.tsv. Null:
    /// no folders, and each server keeps the bench's HOME.
    runs_dir: ?[]const u8 = null,
    cool_gate: bool = true,
    box_wait: bool = true,
    guard_gib: ?u64 = null,
    /// The harness's VALID_REQUIRE / VALID_FORBID: one regular expression a line (bench_regex.zig).
    valid_require: ?[]const u8 = null,
    valid_forbid: ?[]const u8 = null,
    /// The arm's declared drafter (arm.env Q4_DRAFTER): its #54 rule joins the log-line rules.
    drafter: bench_run.Drafter = .none,
    timing: bench_run.Timing = .{},
};

pub const Columns = struct {
    prefill_tok_s: ?f64,
    decode_tok_s: ?f64,
    ttft_s: ?f64,
    wall_s: ?f64,
    hit_pct: ?f64,
    peak_gib: ?f64,
};

pub fn columnsOf(m: bench_run.Measured) Columns {
    return .{
        .prefill_tok_s = m.result.prefill_tok_s,
        .decode_tok_s = m.result.decode_tok_s,
        .ttft_s = m.result.ttft_s,
        .wall_s = m.result.wall_s,
        .hit_pct = bench_run.hitPct(m.req),
        .peak_gib = if (m.req.peak_bytes) |b| @as(f64, @floatFromInt(b)) / GIB_F64 else null,
    };
}

fn toArray(c: Columns) [6]?f64 {
    return .{ c.prefill_tok_s, c.decode_tok_s, c.ttft_s, c.wall_s, c.hit_pct, c.peak_gib };
}

fn fromArray(v: [6]?f64) Columns {
    return .{ .prefill_tok_s = v[0], .decode_tok_s = v[1], .ttft_s = v[2], .wall_s = v[3], .hit_pct = v[4], .peak_gib = v[5] };
}

/// A prompt's figure (abba_summary's m()): each column's mean over the runs that have a value; missing when none has.
pub fn promptMean(rows: []const Columns) Columns {
    var out: [6]?f64 = @splat(null);
    for (0..6) |i| {
        var sum: f64 = 0;
        var n: usize = 0;
        for (rows) |r| {
            if (toArray(r)[i]) |x| {
                sum += x;
                n += 1;
            }
        }
        if (n > 0) out[i] = sum / @as(f64, @floatFromInt(n));
    }
    return fromArray(out);
}

/// The average of the prompts' figures (abba_summary's average of 3): a column's mean when every prompt has it, else
/// missing.
pub fn averageOfPrompts(prompts: []const Columns) Columns {
    var out: [6]?f64 = @splat(null);
    if (prompts.len == 0) return fromArray(out);
    for (0..6) |i| {
        var sum: f64 = 0;
        var all = true;
        for (prompts) |p| {
            if (toArray(p)[i]) |x| sum += x else all = false;
        }
        if (all) out[i] = sum / @as(f64, @floatFromInt(prompts.len));
    }
    return fromArray(out);
}

/// abba_summary prints the average only when every measured run is there and every prompt has a decode figure; else
/// "INCOMPLETE ... no average". A run marked "no" is there.
pub fn averageShown(runs_present: usize, runs_expected: usize, prompts: []const Columns) bool {
    if (runs_present != runs_expected) return false;
    for (prompts) |p| if (p.decode_tok_s == null) return false;
    return true;
}

/// What a run's request rendered (the harness's render.py): its thinking setting and its render key, from the last
/// `POST /v1/... (...)` line of the server log. qsrv logs no such line, so both are unrecorded for a qsrv run and the
/// rule below never fires on one; it is kept so that a server that does log the line is checked as the harness checks.
pub const Render = struct {
    thinking: ?bool = null,
    key: ?[]u8 = null,

    pub fn deinit(self: *Render, gpa: Allocator) void {
        if (self.key) |k| gpa.free(k);
    }

    fn sameAs(a: Render, b: Render) bool {
        if (a.thinking != b.thinking) return false;
        if ((a.key == null) != (b.key == null)) return false;
        if (a.key) |ka| return std.mem.eql(u8, ka, b.key.?);
        return true;
    }
};

pub fn renderOf(gpa: Allocator, log: []const u8, prompt_tokens: ?u64) !Render {
    var last: ?[]const u8 = null;
    var it = std.mem.splitScalar(u8, log, '\n');
    while (it.next()) |raw| {
        const l = std.mem.trimEnd(u8, raw, " \t\r");
        if (std.mem.startsWith(u8, l, "POST /v1/") and std.mem.endsWith(u8, l, ")") and std.mem.indexOf(u8, l, " (") != null) last = l;
    }
    const line = last orelse return .{};
    const sp = std.mem.indexOf(u8, line, " (").?;
    const path = line["POST ".len..sp];
    const args = line[sp + 2 .. line.len - 1];
    var key: std.ArrayList(u8) = .empty;
    errdefer key.deinit(gpa);
    try key.appendSlice(gpa, path);
    var msgs_end: usize = 0;
    while (msgs_end < args.len and std.ascii.isDigit(args[msgs_end])) msgs_end += 1;
    if (msgs_end > 0 and std.mem.startsWith(u8, args[msgs_end..], " msgs")) try key.print(gpa, " msgs={s}", .{args[0..msgs_end]});
    var thinking: ?bool = null;
    for ([_][]const u8{ "sys", "user", "tools", "tool_msgs", "thinking" }) |want| {
        var parts = std.mem.splitScalar(u8, args, ',');
        while (parts.next()) |part| {
            const p = std.mem.trim(u8, part, " ");
            const eq = std.mem.indexOfScalar(u8, p, '=') orelse continue;
            if (!std.mem.eql(u8, p[0..eq], want)) continue;
            const v = p[eq + 1 ..];
            if (std.mem.eql(u8, want, "thinking")) {
                thinking = if (std.mem.eql(u8, v, "true")) true else if (std.mem.eql(u8, v, "false")) false else null;
            } else try key.print(gpa, " {s}={s}", .{ want, v });
        }
    }
    if (prompt_tokens) |pt| try key.print(gpa, " prompt_tokens={d}", .{pt}) else try key.appendSlice(gpa, " prompt_tokens=None");
    return .{ .thinking = thinking, .key = try key.toOwnedSlice(gpa) };
}

pub const RunError = error{ CellStopped, OutOfMemory, WriteFailed };

const Progress = struct {
    w: *std.Io.Writer,
    label: []const u8 = "",

    pub fn state(self: Progress, s: []const u8) void {
        self.w.print("qsrv bench: {s}: {s}\n", .{ self.label, s }) catch {};
        self.w.flush() catch {};
    }
};

const RunRec = struct {
    /// 1-based measured run number; 0 for a pre-warm.
    n: usize,
    prompt: usize,
    tag: []u8,
    /// Why the run does not count. `stopped`: it also ended the cell, and `Cell.stop` says why.
    invalid: ?[]u8 = null,
    stopped: bool = false,
    cool: ?bench_cool.GateResult = null,
    mem: bench_run.MemSummary = .{},
    m: ?bench_run.Measured = null,
    spec_mode: ?[]u8 = null,
    render: Render = .{},

    fn deinit(self: *RunRec, gpa: Allocator) void {
        gpa.free(self.tag);
        if (self.invalid) |w| gpa.free(w);
        if (self.spec_mode) |s| gpa.free(s);
        self.render.deinit(gpa);
    }
};

const Cell = struct {
    gpa: Allocator,
    runs: std.ArrayList(RunRec) = .empty,
    stop: ?[]u8 = null,

    fn deinit(self: *Cell) void {
        for (self.runs.items) |*r| r.deinit(self.gpa);
        self.runs.deinit(self.gpa);
        if (self.stop) |s| self.gpa.free(s);
    }

    /// The last run ends the cell. A run without numbers is never recorded as valid.
    fn stopHere(self: *Cell, why: []const u8) Allocator.Error!void {
        const rec = &self.runs.items[self.runs.items.len - 1];
        self.stop = try std.fmt.allocPrint(self.gpa, "{s}: {s}", .{ rec.tag, why });
        rec.invalid = try self.gpa.dupe(u8, why);
        rec.stopped = true;
    }
};

test "error-path: Cell.stopHere" {
    _ = try @import("qsgate").run(struct {
        fn go(a: Allocator) !void {
            var cell: Cell = .{ .gpa = a };
            defer cell.deinit();
            try cell.runs.ensureUnusedCapacity(a, 1);
            cell.runs.appendAssumeCapacity(.{ .n = 1, .prompt = 0, .tag = try a.dupe(u8, "run-1") });
            try cell.stopHere("server died");
            try std.testing.expectEqualStrings("run-1: server died", cell.stop.?);
            try std.testing.expectEqualStrings("server died", cell.runs.items[0].invalid.?);
        }
    }.go, .{});
}

fn compilePatterns(gpa: Allocator, text: ?[]const u8, flag: []const u8, err_w: *std.Io.Writer, out: *std.ArrayList(bench_run.Pattern)) RunError!void {
    const t = text orelse return;
    var lines = std.mem.splitScalar(u8, t, '\n');
    var n: usize = 0;
    while (lines.next()) |raw| {
        n += 1;
        const line = std.mem.trimEnd(u8, raw, "\r");
        if (std.mem.trim(u8, line, " \t").len == 0) continue;
        var diag: bench_regex.Diagnostic = .{};
        const re = bench_regex.compile(gpa, line, &diag) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            else => {
                err_w.print("qsrv bench: {s} line {d}: '{s}' is not read ({s} at offset {d})\n", .{ flag, n, line, diag.reason, diag.offset }) catch {};
                err_w.flush() catch {};
                return error.CellStopped;
            },
        };
        try out.append(gpa, .{ .source = line, .re = re });
    }
}

fn freePatterns(gpa: Allocator, list: *std.ArrayList(bench_run.Pattern)) void {
    for (list.items) |*p| p.re.deinit(gpa);
    list.deinit(gpa);
}

/// Creates `<runs_dir>/<tag>` and returns its absolute path (the server's HOME).
fn makeRunDir(gpa: Allocator, runs_dir: []const u8, tag: []const u8) ![]u8 {
    const rel = try std.fmt.allocPrint(gpa, "{s}/{s}", .{ runs_dir, tag });
    defer gpa.free(rel);
    var d = try fsopen.makeDirBeneath(gpa, fsopen.CWD, rel, .{ .source = .output, .max_bytes = 0 });
    d.close();
    return fsopen.canonicalPath(gpa, rel);
}

fn writeRunFile(gpa: Allocator, home: []const u8, name: []const u8, bytes: []const u8) !void {
    const p = try std.fmt.allocPrint(gpa, "{s}/{s}", .{ home, name });
    defer gpa.free(p);
    try fsopen.replaceFile(gpa, fsopen.CWD, p, bytes, .{ .source = .output, .max_bytes = bytes.len });
}

fn writeRecord(gpa: Allocator, path: []const u8, bytes: []const u8) !void {
    try fsopen.replaceFile(gpa, fsopen.CWD, path, bytes, .{ .source = .output, .max_bytes = bytes.len });
}

/// Runs the cell. Progress goes to `err_w`, the tables to `out_w`. Returns error.CellStopped after printing why (the
/// JSON file is written either way).
pub fn runCell(
    io: std.Io,
    gpa: Allocator,
    workloads: *const WorkloadSet,
    opts: Options,
    out_w: *std.Io.Writer,
    err_w: *std.Io.Writer,
) RunError!void {
    var require: std.ArrayList(bench_run.Pattern) = .empty;
    defer freePatterns(gpa, &require);
    var forbid: std.ArrayList(bench_run.Pattern) = .empty;
    defer freePatterns(gpa, &forbid);
    try compilePatterns(gpa, opts.valid_require, "--valid-require", err_w, &require);
    try compilePatterns(gpa, opts.valid_forbid, "--valid-forbid", err_w, &forbid);
    // The declared drafter's #54 rule (arm.env): a run that breaks it is marked "no".
    const dp = bench_run.drafterPatterns(opts.drafter);
    try compilePatterns(gpa, dp.require, "--drafter", err_w, &require);
    try compilePatterns(gpa, dp.forbid, "--drafter", err_w, &forbid);

    for (NOT_PORTED) |np| err_w.print("qsrv bench: not ported from the harness: {s}\n", .{np}) catch {};
    err_w.flush() catch {};

    if (opts.runs_dir) |rd| {
        const existing = fsopen.openDirOptional(gpa, fsopen.CWD, rd, .{ .source = .output, .max_bytes = 0 }) catch |err| {
            err_w.print("qsrv bench: cannot check the runs folder '{s}' ({s})\n", .{ rd, @errorName(err) }) catch {};
            return error.CellStopped;
        };
        if (existing) |d_const| {
            var d = d_const;
            d.close();
            err_w.print("qsrv bench: the runs folder '{s}' exists: give another --runs folder\n", .{rd}) catch {};
            return error.CellStopped;
        }
    }

    var cell: Cell = .{ .gpa = gpa };
    defer cell.deinit();

    const n_prompts = workloads.items.len;
    const total = n_prompts * (1 + MEASURED_PER_PROMPT);
    var k: usize = 0;
    var measured_n: usize = 0;
    // Pre-warm: each prompt once, unmeasured, no cool gate. Then each prompt MEASURED_PER_PROMPT times, in order.
    outer: for ([_]bool{ false, true }) |measured| {
        for (workloads.items, 0..) |*item, pi| {
            const reps: usize = if (measured) MEASURED_PER_PROMPT else 1;
            for (0..reps) |_| {
                k += 1;
                if (measured) measured_n += 1;
                const stopped = try oneRun(io, gpa, &cell, opts, item, pi, measured, measured_n, k, total, require.items, forbid.items, err_w);
                if (stopped) break :outer;
            }
        }
    }

    var json: std.ArrayList(u8) = .empty;
    defer json.deinit(gpa);
    _ = try report(gpa, &cell, workloads, opts, out_w, &json);
    if (opts.json_path) |p| {
        writeRecord(gpa, p, json.items) catch |err| {
            err_w.print("qsrv bench: could not write '{s}': {s}\n", .{ p, @errorName(err) }) catch {};
            return error.WriteFailed;
        };
        err_w.print("qsrv bench: every run is in {s}\n", .{p}) catch {};
        err_w.flush() catch {};
    }
    if (cell.stop != null) return error.CellStopped;
}

/// One run of the cell. Returns true when the cell stops.
fn oneRun(
    io: std.Io,
    gpa: Allocator,
    cell: *Cell,
    opts: Options,
    item: *const WorkloadItem,
    pi: usize,
    measured: bool,
    measured_n: usize,
    k: usize,
    total: usize,
    require: []const bench_run.Pattern,
    forbid: []const bench_run.Pattern,
    err_w: *std.Io.Writer,
) RunError!bool {
    const tag = if (measured)
        try std.fmt.allocPrint(gpa, "run-{d}", .{measured_n})
    else
        try std.fmt.allocPrint(gpa, "prewarm-{s}", .{item.prompt_id});
    try cell.runs.append(gpa, .{ .n = if (measured) measured_n else 0, .prompt = pi, .tag = tag });
    const rec = &cell.runs.items[cell.runs.items.len - 1];

    var label_buf: [160]u8 = undefined;
    const label = std.fmt.bufPrint(&label_buf, "{d}/{d} {s} {s}", .{ k, total, tag, if (measured) item.prompt_id else "(unmeasured)" }) catch "run";
    const progress: Progress = .{ .w = err_w, .label = label };
    progress.state("starting");

    const body = bench_stream.buildRequestBody(gpa, item.body, opts.sampling_json, opts.settings_json, SEED) catch |err| {
        try cell.stopHere(switch (err) {
            error.UnsupportedSettingsKey => "--settings takes only thinking, enable_thinking and chat_template_kwargs",
            error.InvalidSettings => "--settings must be a JSON object: thinking / enable_thinking booleans, chat_template_kwargs an object",
            else => "the prompt is not a JSON object, or --sampling is not one",
        });
        progress.state(rec.invalid.?);
        return true;
    };
    defer gpa.free(body);

    var home: ?[]u8 = null;
    defer if (home) |h| gpa.free(h);
    if (opts.runs_dir) |rd| {
        home = makeRunDir(gpa, rd, tag) catch |err| {
            const why = try std.fmt.allocPrint(gpa, "cannot make the run folder {s}/{s} ({s})", .{ rd, tag, @errorName(err) });
            defer gpa.free(why);
            try cell.stopHere(why);
            progress.state(rec.invalid.?);
            return true;
        };
    }

    // A wrong QUICKPACK_HOME stays as it is: the server refuses it if it needs it.
    const quickpack_home = qpl.quickpackHomeOptional(gpa, opts.user) catch |err| switch (err) {
        error.InvalidHome => null,
        error.OutOfMemory => return error.OutOfMemory,
    };
    defer if (quickpack_home) |h| gpa.free(h);

    var out = bench_run.runOne(io, gpa, .{
        .server_argv = opts.server_argv,
        .body = body,
        .measured = measured,
        .home = home,
        .quickpack_home = quickpack_home,
        .cool_gate = opts.cool_gate,
        .box_wait = opts.box_wait,
        .guard_gib = opts.guard_gib,
        .valid_require = require,
        .valid_forbid = forbid,
        .timing = opts.timing,
    }, progress) catch return error.OutOfMemory;
    defer out.deinit(gpa);

    if (home) |h| {
        writeRunFile(gpa, h, "serve.log", out.log) catch |err| {
            var b: [256]u8 = undefined;
            progress.state(std.fmt.bufPrint(&b, "could not keep the server log in {s} ({s})", .{ h, @errorName(err) }) catch "could not keep the server log");
        };
        if (out.memory_tsv) |tsv| {
            writeRunFile(gpa, h, "memory.tsv", tsv) catch |err| {
                var b: [256]u8 = undefined;
                progress.state(std.fmt.bufPrint(&b, "could not keep memory.tsv in {s} ({s})", .{ h, @errorName(err) }) catch "could not keep memory.tsv");
            };
        }
    }
    rec.cool = out.cool;
    rec.mem = out.mem_summary;
    if (out.cool) |g| printCoolLine(err_w, measured_n, g);

    if (out.stop) |why| {
        try cell.stopHere(why);
        var buf: [600]u8 = undefined;
        progress.state(std.fmt.bufPrint(&buf, "{s}. The cell stops here.", .{why}) catch why);
        printLogTail(err_w, out.log);
        return true;
    }
    if (out.invalid) |why| rec.invalid = try gpa.dupe(u8, why);
    if (out.measured) |m| {
        rec.m = m;
        if (m.req.spec_mode) |s| rec.spec_mode = try gpa.dupe(u8, s);
        rec.m.?.req.spec_mode = rec.spec_mode;
        rec.render = try renderOf(gpa, out.log, m.result.prompt_tokens);
    }
    var buf: [400]u8 = undefined;
    if (rec.invalid) |why| {
        progress.state(std.fmt.bufPrint(&buf, "not valid: {s} (the cell goes on)", .{why}) catch "not valid (the cell goes on)");
    } else if (measured) {
        const c = columnsOf(rec.m.?);
        progress.state(std.fmt.bufPrint(&buf, "valid: prefill {d:.1} tok/s, decode {d:.2} tok/s, TTFT {d:.2} s, wall {d:.2} s", .{
            c.prefill_tok_s orelse 0, c.decode_tok_s orelse 0, c.ttft_s orelse 0, c.wall_s orelse 0,
        }) catch "valid");
    } else progress.state("valid");
    return false;
}

fn printCoolLine(w: *std.Io.Writer, n: usize, g: bench_cool.GateResult) void {
    const name = switch (g.outcome) {
        .pass => "COOL_PASS",
        .timeout => "COOL_TIMEOUT",
        .noread => "COOL_NOREAD",
    };
    // soc_temp.py's line, so that a reader of the harness's cool lines can read it: the outcome, the target, the wait,
    // then the first and the last reading (max, mean, sensor count and kind).
    w.print("COOL run={d} {s} target={d:.0}C waited={d:.0}s start", .{ n, name, bench_run.COOL_TARGET_C, g.waited_s }) catch {};
    printReading(w, g.start);
    w.writeAll(" now") catch {};
    printReading(w, g.last);
    w.writeAll("\n") catch {};
    w.flush() catch {};
}

fn printReading(w: *std.Io.Writer, r: ?bench_cool.Reading) void {
    const x = r orelse {
        w.writeAll("[none]") catch {};
        return;
    };
    w.print("[max={d:.1}C mean={d:.1}C n={d} ({s})]", .{ x.max_c, x.mean_c, x.count, x.kind }) catch {};
}

pub fn printLogTail(w: *std.Io.Writer, log: []const u8) void {
    const tail = if (log.len > 2000) log[log.len - 2000 ..] else log;
    w.print("--- end of the server log ---\n{s}\n---\n", .{tail}) catch {};
    w.flush() catch {};
}

fn coolName(c: ?bench_cool.GateResult) []const u8 {
    const g = c orelse return "-";
    return switch (g.outcome) {
        .pass => "pass",
        .timeout => "COOL_TIMEOUT",
        .noread => "noread",
    };
}

/// The tables (stdout) and the JSON record. The verdict follows the harness's abba_verdict: "ran" when every run ran
/// and every run and pre-warm is valid, else "incomplete" with one reason each; flags for a COOL_TIMEOUT and for a
/// prompt whose runs rendered differently ("void, rerun").
fn report(gpa: Allocator, cell: *Cell, workloads: *const WorkloadSet, opts: Options, w: *std.Io.Writer, json: *std.ArrayList(u8)) RunError!bool {
    var whys: std.ArrayList([]u8) = .empty;
    defer {
        for (whys.items) |s| gpa.free(s);
        whys.deinit(gpa);
    }
    var flags: std.ArrayList([]u8) = .empty;
    defer {
        for (flags.items) |s| gpa.free(s);
        flags.deinit(gpa);
    }
    if (cell.stop) |s| try whys.append(gpa, try std.fmt.allocPrint(gpa, "the cell stopped: {s}", .{s}));
    const n_measured = workloads.items.len * MEASURED_PER_PROMPT;
    var present: usize = 0;
    var valid: usize = 0;
    for (cell.runs.items) |r| {
        if (r.n > 0 and r.m != null) present += 1;
        if (r.n > 0 and r.m != null and r.invalid == null) valid += 1;
        // The run that stopped the cell has its reason above.
        if (!r.stopped) if (r.invalid) |why| try whys.append(gpa, try std.fmt.allocPrint(gpa, "{s} ({s}): not valid: {s}", .{ r.tag, workloads.items[r.prompt].prompt_id, why }));
        if (r.n > 0) {
            if (r.mem.freeRamDistrusted()) {
                if (r.mem.free_min_gib orelse r.mem.free_min_gb) |fg| {
                    const unit: []const u8 = if (r.mem.free_min_gib != null) "GiB" else "GB";
                    try flags.append(gpa, try std.fmt.allocPrint(
                        gpa,
                        "{s}: the box's free RAM went down to {d:.3} {s} ({d} pageouts) during the request: other memory on the box; distrust this run",
                        .{ r.tag, fg, unit, r.mem.pageouts orelse 0 },
                    ));
                } else {
                    try flags.append(gpa, try std.fmt.allocPrint(
                        gpa,
                        "{s}: {d} pageouts during the request: other memory on the box; distrust this run",
                        .{ r.tag, r.mem.pageouts orelse 0 },
                    ));
                }
            }
            if (r.mem.mlxColdJumpDistrusted()) {
                const use_gib = r.mem.mlx_cold_jump_gib != null;
                const unit: []const u8 = if (use_gib) "GiB" else "GB";
                const p_start = (if (use_gib) r.mem.mlx_prompt_start_gib else r.mem.mlx_prompt_start_gb) orelse 0;
                const d_max = (if (use_gib) r.mem.mlx_decode_max_gib else r.mem.mlx_decode_max_gb) orelse 0;
                const jump = (if (use_gib) r.mem.mlx_cold_jump_gib else r.mem.mlx_cold_jump_gb) orelse 0;
                try flags.append(gpa, try std.fmt.allocPrint(
                    gpa,
                    "{s}: model GPU memory jumped from {d:.3} to {d:.3} {s} (+{d:.3} {s}) during the prompt: weights not resident at load; distrust this run",
                    .{ r.tag, p_start, d_max, unit, jump, unit },
                ));
            } else if (r.mem.mlxPromptDipDistrusted()) {
                const use_gib = r.mem.mlx_prompt_dip_gib != null;
                const unit: []const u8 = if (use_gib) "GiB" else "GB";
                const p_min = (if (use_gib) r.mem.mlx_prompt_min_gib else r.mem.mlx_prompt_min_gb) orelse 0;
                const d_max = (if (use_gib) r.mem.mlx_decode_max_gib else r.mem.mlx_decode_max_gb) orelse 0;
                try flags.append(gpa, try std.fmt.allocPrint(
                    gpa,
                    "{s}: model GPU memory dipped to {d:.3} {s} (vs {d:.3} {s} in decode) during the prompt: residency churn; distrust this run",
                    .{ r.tag, p_min, unit, d_max, unit },
                ));
            }
        }
        if (r.cool) |g| if (g.outcome == .timeout) try flags.append(gpa, try std.fmt.allocPrint(gpa, "{s}: COOL_TIMEOUT, distrust this run", .{r.tag}));
    }
    if (present < n_measured) try whys.append(gpa, try std.fmt.allocPrint(gpa, "{d} of {d} measured runs ran", .{ present, n_measured }));

    // Per prompt: the mean of its measured runs; the render rule; whether its texts agree.
    const PromptRow = struct { cols: Columns, n: usize, same_text: bool };
    const prompts = try gpa.alloc(PromptRow, workloads.items.len);
    defer gpa.free(prompts);
    var prompt_cols: std.ArrayList(Columns) = .empty;
    defer prompt_cols.deinit(gpa);
    for (workloads.items, 0..) |item, pi| {
        var cols: std.ArrayList(Columns) = .empty;
        defer cols.deinit(gpa);
        var first: ?*const RunRec = null;
        var same_text = true;
        var render_differs = false;
        for (cell.runs.items) |*r| {
            if (r.n == 0 or r.prompt != pi or r.m == null) continue;
            try cols.append(gpa, columnsOf(r.m.?));
            if (first) |f| {
                if (!std.mem.eql(u8, &f.m.?.result.text_sha256, &r.m.?.result.text_sha256)) same_text = false;
                if (!f.render.sameAs(r.render)) render_differs = true;
            } else first = r;
        }
        prompts[pi] = .{ .cols = promptMean(cols.items), .n = cols.items.len, .same_text = same_text };
        try prompt_cols.append(gpa, prompts[pi].cols);
        if (render_differs) try flags.append(gpa, try std.fmt.allocPrint(gpa, "STOP {s}: its runs rendered differently (thinking or render key): void, rerun", .{item.prompt_id}));
    }
    // abba_summary's rule: the average only with every run there and a decode figure for every prompt.
    const avg: ?Columns = if (averageShown(present, n_measured, prompt_cols.items)) averageOfPrompts(prompt_cols.items) else null;
    const verdict: []const u8 = if (whys.items.len == 0) "ran" else "incomplete";

    // stdout
    w.writeAll("\nRuns:\n| Run | Prompt | Valid | Cool gate | Prefill tok/s | Decode tok/s | TTFT (s) | Wall time (s) | Spec-decode hit rate (%) | Peak memory (GiB) | Free min (GiB) | Pageouts | Physical max (GiB) | text_sha256 |\n|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|\n") catch return error.WriteFailed;
    for (cell.runs.items) |r| {
        if (r.n == 0) continue;
        const m = r.m orelse continue;
        w.print("| {d} | {s} | {s} | {s} | ", .{ r.n, workloads.items[r.prompt].prompt_id, if (r.invalid == null) "yes" else "no", coolName(r.cool) }) catch return error.WriteFailed;
        writeCols(w, columnsOf(m)) catch return error.WriteFailed;
        w.writeAll(" | ") catch return error.WriteFailed;
        writeOpt(w, r.mem.free_min_gib orelse r.mem.free_min_gb, "{d:.2}") catch return error.WriteFailed;
        w.writeAll(" | ") catch return error.WriteFailed;
        if (r.mem.pageouts) |po| w.print("{d}", .{po}) catch return error.WriteFailed else w.writeByte('-') catch return error.WriteFailed;
        w.writeAll(" | ") catch return error.WriteFailed;
        writeOpt(w, r.mem.physical_max_gib orelse r.mem.physical_max_gb, "{d:.2}") catch return error.WriteFailed;
        w.print(" | {s} |\n", .{m.result.text_sha256[0..16]}) catch return error.WriteFailed;
    }
    w.print("\nPer prompt (the mean of its {d} runs) and the average of {d}:\n| Prompt | Prefill tok/s | Decode tok/s | TTFT (s) | Wall time (s) | Spec-decode hit rate (%) | Peak memory (GiB) | Texts |\n|---|---:|---:|---:|---:|---:|---:|---|\n", .{ MEASURED_PER_PROMPT, prompt_cols.items.len }) catch return error.WriteFailed;
    for (workloads.items, 0..) |item, pi| {
        if (prompts[pi].n == 0) continue;
        w.print("| {s} | ", .{item.prompt_id}) catch return error.WriteFailed;
        writeCols(w, prompts[pi].cols) catch return error.WriteFailed;
        w.print(" | {s} |\n", .{if (prompts[pi].same_text) "same" else "differ"}) catch return error.WriteFailed;
    }
    if (avg) |a| {
        w.print("| Average of {d} | ", .{prompt_cols.items.len}) catch return error.WriteFailed;
        writeCols(w, a) catch return error.WriteFailed;
        w.writeAll(" | |\n\n") catch return error.WriteFailed;
    } else {
        w.print("\nINCOMPLETE: {d} of {d} runs (or a prompt without decode numbers): no average\n\n", .{ present, n_measured }) catch return error.WriteFailed;
    }
    w.print("verdict {s}\nruns {d} of {d}, valid {d}\n", .{ verdict, present, n_measured, valid }) catch return error.WriteFailed;
    for (whys.items) |s| w.print("why {s}\n", .{s}) catch return error.WriteFailed;
    for (flags.items) |s| w.print("flag {s}\n", .{s}) catch return error.WriteFailed;
    w.flush() catch return error.WriteFailed;

    // JSON
    try json.appendSlice(gpa, "{\"tool\":\"qsrv bench\",\"seed\":1234,\"not_ported\":[");
    for (NOT_PORTED, 0..) |np, i| {
        if (i > 0) try json.append(gpa, ',');
        try json.print(gpa, "{f}", .{std.json.fmt(np, .{})});
    }
    try json.print(gpa, "],\"runs_dir\":{f},\"runs\":[", .{std.json.fmt(opts.runs_dir, .{})});
    for (cell.runs.items, 0..) |r, i| {
        if (i > 0) try json.append(gpa, ',');
        try appendRunJson(gpa, json, workloads.items[r.prompt], r);
    }
    try json.appendSlice(gpa, "],\"prompts\":[");
    var first_p = true;
    for (workloads.items, 0..) |item, pi| {
        if (prompts[pi].n == 0) continue;
        if (!first_p) try json.append(gpa, ',');
        first_p = false;
        try json.print(gpa, "{{\"prompt\":{f},\"runs\":{d},\"same_text\":{},\"columns\":", .{ std.json.fmt(item.prompt_id, .{}), prompts[pi].n, prompts[pi].same_text });
        try appendColumnsJson(gpa, json, prompts[pi].cols);
        try json.append(gpa, '}');
    }
    try json.appendSlice(gpa, "],\"average\":");
    if (avg) |a| try appendColumnsJson(gpa, json, a) else try json.appendSlice(gpa, "null");
    try json.print(gpa, ",\"verdict\":{f},\"runs_present\":{d},\"runs_expected\":{d},\"runs_valid\":{d},\"why\":[", .{ std.json.fmt(verdict, .{}), present, n_measured, valid });
    for (whys.items, 0..) |s, i| {
        if (i > 0) try json.append(gpa, ',');
        try json.print(gpa, "{f}", .{std.json.fmt(s, .{})});
    }
    try json.appendSlice(gpa, "],\"flag\":[");
    for (flags.items, 0..) |s, i| {
        if (i > 0) try json.append(gpa, ',');
        try json.print(gpa, "{f}", .{std.json.fmt(s, .{})});
    }
    try json.appendSlice(gpa, "]}\n");
    return whys.items.len == 0;
}

fn writeOpt(w: *std.Io.Writer, v: ?f64, comptime fmt: []const u8) !void {
    if (v) |x| try w.print(fmt, .{x}) else try w.writeByte('-');
}

fn writeCols(w: *std.Io.Writer, c: Columns) !void {
    try writeOpt(w, c.prefill_tok_s, "{d:.1}");
    try w.writeAll(" | ");
    try writeOpt(w, c.decode_tok_s, "{d:.2}");
    try w.writeAll(" | ");
    try writeOpt(w, c.ttft_s, "{d:.2}");
    try w.writeAll(" | ");
    try writeOpt(w, c.wall_s, "{d:.2}");
    try w.writeAll(" | ");
    try writeOpt(w, c.hit_pct, "{d:.1}");
    try w.writeAll(" | ");
    try writeOpt(w, c.peak_gib, "{d:.2}");
}

fn appendOptJson(gpa: Allocator, j: *std.ArrayList(u8), key: []const u8, v: ?f64) !void {
    if (v) |x| {
        try j.print(gpa, "\"{s}\":{d}", .{ key, x });
    } else {
        try j.print(gpa, "\"{s}\":null", .{key});
    }
}

fn appendColumnsJson(gpa: Allocator, j: *std.ArrayList(u8), c: Columns) !void {
    try j.append(gpa, '{');
    try appendOptJson(gpa, j, "prefill_tok_s", c.prefill_tok_s);
    try j.append(gpa, ',');
    try appendOptJson(gpa, j, "decode_tok_s", c.decode_tok_s);
    try j.append(gpa, ',');
    try appendOptJson(gpa, j, "ttft_s", c.ttft_s);
    try j.append(gpa, ',');
    try appendOptJson(gpa, j, "wall_s", c.wall_s);
    try j.append(gpa, ',');
    try appendOptJson(gpa, j, "hit_rate_pct", c.hit_pct);
    try j.append(gpa, ',');
    try appendOptJson(gpa, j, "peak_gib", c.peak_gib);
    try j.append(gpa, '}');
}

fn appendRunJson(gpa: Allocator, j: *std.ArrayList(u8), item: WorkloadItem, r: RunRec) !void {
    try j.print(gpa, "{{\"run\":{d},\"tag\":{f},\"measured\":{},\"prompt\":{f},\"prompt_sha256\":\"{s}\",\"valid\":", .{
        r.n, std.json.fmt(r.tag, .{}), r.n > 0, std.json.fmt(item.prompt_id, .{}), item.body_sha256[0..],
    });
    if (r.invalid) |why| try j.print(gpa, "{f}", .{std.json.fmt(why, .{})}) else try j.appendSlice(gpa, "\"yes\"");
    if (r.cool) |g| {
        try j.print(gpa, ",\"cool\":{{\"outcome\":\"{s}\",\"waited_s\":{d}}}", .{ @tagName(g.outcome), g.waited_s });
    } else try j.appendSlice(gpa, ",\"cool\":null");
    try j.append(gpa, ',');
    try appendOptJson(gpa, j, "free_min_gb", r.mem.free_min_gb);
    try j.append(gpa, ',');
    try appendOptJson(gpa, j, "free_min_gib", r.mem.free_min_gib);
    try j.print(gpa, ",\"pageouts\":{?d},", .{r.mem.pageouts});
    try appendOptJson(gpa, j, "physical_max_gb", r.mem.physical_max_gb);
    try j.append(gpa, ',');
    try appendOptJson(gpa, j, "physical_max_gib", r.mem.physical_max_gib);
    try j.append(gpa, ',');
    try appendOptJson(gpa, j, "mlx_prompt_start_gib", r.mem.mlx_prompt_start_gib);
    try j.append(gpa, ',');
    try appendOptJson(gpa, j, "mlx_prompt_min_gib", r.mem.mlx_prompt_min_gib);
    try j.append(gpa, ',');
    try appendOptJson(gpa, j, "mlx_decode_max_gib", r.mem.mlx_decode_max_gib);
    try j.append(gpa, ',');
    try appendOptJson(gpa, j, "mlx_cold_jump_gib", r.mem.mlx_cold_jump_gib);
    try j.append(gpa, ',');
    try appendOptJson(gpa, j, "mlx_prompt_dip_gib", r.mem.mlx_prompt_dip_gib);
    if (r.m) |m| {
        try j.print(gpa, ",\"load_s\":{d},\"prompt_tokens\":{?d},\"completion_tokens\":{d},\"text_sha256\":\"{s}\",\"spec_mode\":{f},\"rounds\":{?d},\"drafted\":{?d},\"accepted\":{?d},\"peak_bytes\":{?d},\"thinking\":{?},\"render_key\":{f},\"columns\":", .{
            m.load_s,                         m.result.prompt_tokens, m.result.completion_tokens,          m.result.text_sha256[0..],
            std.json.fmt(m.req.spec_mode, .{}), m.req.rounds,         m.req.drafted,                       m.req.accepted,
            m.req.peak_bytes,                 r.render.thinking,      std.json.fmt(r.render.key, .{}),
        });
        try appendColumnsJson(gpa, j, columnsOf(m));
    }
    try j.append(gpa, '}');
}
