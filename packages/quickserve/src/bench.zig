// SPDX-License-Identifier: Apache-2.0

//! `qsrv bench`: the shared test harness's standard cell, ported, for one model.
//!
//! The prompts are the harness's three standard prompts (embedded from `bench_prompts/`), or a folder of the user's
//! own (`--prompts <dir>`: `order.txt`, `SHA256SUMS`, one JSON request body per prompt). Every run is a fresh `qsrv`
//! server child and one request (bench_run.zig). First each prompt runs once unmeasured (the pre-warm, no cool gate),
//! then each prompt runs once measured. The arm's figure is the average of its measured runs. A run that does not
//! count stops the cell with its reason, as the harness does.
//!
//! Output: one progress line per run on stderr; at the end the table of the six columns on stdout, and one JSON file
//! with every run.

const std = @import("std");
const fsopen = @import("fsopen");
const bench_stream = @import("bench_stream.zig");
const bench_run = @import("bench_run.zig");
const bench_cool = @import("bench_cool.zig");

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

pub const Options = struct {
    /// argv[0] = this executable, then the server flags every run gets.
    server_argv: []const []const u8,
    sampling_json: []const u8 = GREEDY_SAMPLING,
    /// The harness's SETTINGS (bench_stream.mapSettings), merged into each request's chat_template_kwargs.
    settings_json: ?[]const u8 = null,
    json_path: ?[]const u8 = null,
    cool_gate: bool = true,
};

pub const Row = struct {
    prompt_id: []const u8,
    measured: bench_run.Measured,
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

/// The arm's figure: the plain mean of each column over its runs (a column with any missing value is missing).
pub fn averageOf(rows: []const Columns) Columns {
    var sums: [6]?f64 = .{ 0, 0, 0, 0, 0, 0 };
    for (rows) |r| {
        const vals = [6]?f64{ r.prefill_tok_s, r.decode_tok_s, r.ttft_s, r.wall_s, r.hit_pct, r.peak_gib };
        for (vals, 0..) |v, i| {
            sums[i] = if (sums[i]) |s| (if (v) |x| s + x else null) else null;
        }
    }
    const n: f64 = @floatFromInt(rows.len);
    var means: [6]?f64 = undefined;
    for (sums, 0..) |s, i| means[i] = if (rows.len == 0) null else if (s) |x| x / n else null;
    return .{
        .prefill_tok_s = means[0],
        .decode_tok_s = means[1],
        .ttft_s = means[2],
        .wall_s = means[3],
        .hit_pct = means[4],
        .peak_gib = means[5],
    };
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

/// Runs the cell. Progress goes to `err_w`, the table to `out_w`. Returns error.CellStopped after printing why.
pub fn runCell(
    io: std.Io,
    gpa: Allocator,
    workloads: *const WorkloadSet,
    opts: Options,
    out_w: *std.Io.Writer,
    err_w: *std.Io.Writer,
) RunError!void {
    var rows: std.ArrayList(Row) = .empty;
    defer rows.deinit(gpa);
    var json: std.ArrayList(u8) = .empty;
    defer json.deinit(gpa);
    try json.appendSlice(gpa, "{\"tool\":\"qsrv bench\",\"seed\":1234,\"runs\":[");

    const n = workloads.items.len;
    const total = 2 * n;
    var k: usize = 0;
    for ([_]bool{ false, true }) |measured| {
        for (workloads.items) |*item| {
            k += 1;
            var label_buf: [128]u8 = undefined;
            const label = std.fmt.bufPrint(&label_buf, "run {d}/{d} {s} {s}", .{ k, total, item.prompt_id, if (measured) "measured" else "pre-warm (unmeasured)" }) catch "run";
            const progress: Progress = .{ .w = err_w, .label = label };
            progress.state("loading");
            const body = bench_stream.buildRequestBody(gpa, item.body, opts.sampling_json, opts.settings_json, SEED) catch |err| {
                progress.state(switch (err) {
                    error.UnsupportedSettingsKey => "--settings takes only thinking, enable_thinking and chat_template_kwargs",
                    error.InvalidSettings => "--settings must be a JSON object: thinking / enable_thinking booleans, chat_template_kwargs an object",
                    else => "the prompt is not a JSON object, or --sampling is not one",
                });
                return error.CellStopped;
            };
            defer gpa.free(body);
            var out = bench_run.runOne(io, gpa, .{
                .server_argv = opts.server_argv,
                .body = body,
                .measured = measured,
                .cool_gate = opts.cool_gate,
            }, progress) catch return error.OutOfMemory;
            defer out.deinit(gpa);
            if (out.why) |why| {
                var buf: [512]u8 = undefined;
                progress.state(std.fmt.bufPrint(&buf, "does not count: {s}. The cell stops here.", .{why}) catch why);
                printLogTail(err_w, out.log);
                return error.CellStopped;
            }
            const m = out.measured.?;
            if (measured) {
                try rows.append(gpa, .{ .prompt_id = item.prompt_id, .measured = m });
                const c = columnsOf(m);
                var buf: [256]u8 = undefined;
                progress.state(std.fmt.bufPrint(&buf, "done: prefill {d:.1} tok/s, decode {d:.2} tok/s, TTFT {d:.2} s, wall {d:.2} s", .{
                    c.prefill_tok_s orelse 0, c.decode_tok_s orelse 0, c.ttft_s orelse 0, c.wall_s orelse 0,
                }) catch "done");
            } else {
                progress.state("done");
            }
            if (json.items[json.items.len - 1] != '[') try json.append(gpa, ',');
            try appendRunJson(gpa, &json, item, measured, m);
        }
    }

    var cols: std.ArrayList(Columns) = .empty;
    defer cols.deinit(gpa);
    for (rows.items) |r| try cols.append(gpa, columnsOf(r.measured));
    const avg = averageOf(cols.items);

    writeTable(out_w, rows.items, avg) catch return error.WriteFailed;
    out_w.flush() catch return error.WriteFailed;

    try json.appendSlice(gpa, "],\"average\":");
    try appendColumnsJson(gpa, &json, avg);
    try json.appendSlice(gpa, "}\n");
    if (opts.json_path) |p| {
        fsopen.replaceFile(gpa, fsopen.CWD, p, json.items, .{ .source = .output, .max_bytes = json.items.len }) catch |err| {
            err_w.print("qsrv bench: could not write '{s}': {s}\n", .{ p, @errorName(err) }) catch {};
            return error.WriteFailed;
        };
        err_w.print("qsrv bench: every run is in {s}\n", .{p}) catch {};
        err_w.flush() catch {};
    }
}

fn printLogTail(w: *std.Io.Writer, log: []const u8) void {
    const tail = if (log.len > 2000) log[log.len - 2000 ..] else log;
    w.print("--- end of the server log ---\n{s}\n---\n", .{tail}) catch {};
    w.flush() catch {};
}

fn writeOpt(w: *std.Io.Writer, v: ?f64, comptime fmt: []const u8) !void {
    if (v) |x| try w.print(fmt, .{x}) else try w.writeByte('-');
}

pub fn writeTable(w: *std.Io.Writer, rows: []const Row, avg: Columns) !void {
    try w.writeAll("| Prompt | Prefill tok/s | Decode tok/s | TTFT (s) | Wall time (s) | Spec-decode hit rate (%) | Peak memory (GiB) | text_sha256 |\n");
    try w.writeAll("|---|---:|---:|---:|---:|---:|---:|---|\n");
    for (rows) |r| {
        try writeRow(w, r.prompt_id, columnsOf(r.measured), r.measured.result.text_sha256[0..16]);
    }
    try writeRow(w, "Average of 3", avg, "");
}

fn writeRow(w: *std.Io.Writer, name: []const u8, c: Columns, sha: []const u8) !void {
    try w.print("| {s} | ", .{name});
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
    try w.print(" | {s} |\n", .{sha});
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

fn appendRunJson(gpa: Allocator, j: *std.ArrayList(u8), item: *const WorkloadItem, measured: bool, m: bench_run.Measured) !void {
    try j.print(gpa, "{{\"prompt\":{f},\"prompt_sha256\":\"{s}\",\"measured\":{},\"load_s\":{d},", .{ std.json.fmt(item.prompt_id, .{}), item.body_sha256[0..], measured, m.load_s });
    try j.print(gpa, "\"prompt_tokens\":{?d},\"completion_tokens\":{d},\"text_sha256\":\"{s}\",\"spec_mode\":{f},\"drafted\":{?d},\"accepted\":{?d},\"peak_bytes\":{?d},", .{
        m.result.prompt_tokens, m.result.completion_tokens, m.result.text_sha256[0..], std.json.fmt(m.req.spec_mode, .{}), m.req.drafted, m.req.accepted, m.req.peak_bytes,
    });
    if (m.cool) |g| {
        try j.print(gpa, "\"cool\":{{\"outcome\":\"{s}\",\"waited_s\":{d}}},", .{ @tagName(g.outcome), g.waited_s });
    } else {
        try j.appendSlice(gpa, "\"cool\":null,");
    }
    try j.appendSlice(gpa, "\"columns\":");
    try appendColumnsJson(gpa, j, columnsOf(m));
    try j.append(gpa, '}');
}
