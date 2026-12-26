// SPDX-License-Identifier: Apache-2.0

//! In-process benchmark subcommand (`qsrv bench --workloads <dir>`) for `quickserve`.
//!
//! Opens a harness-written `--workloads` directory containing `order.txt`, `SHA256SUMS`,
//! and one JSON chat request body per entry; verifies every body's SHA-256 and greedy
//! invariant (`temperature == 0`); optionally runs an unmeasured warm-up pass (D4); then
//! runs each prompt cold (`cache = { cold = true, keep = false }`) through the shared
//! `chat_completions.prepareChat` + `openai.ActiveGeneration` + `openai.collectNonStreaming`
//! path, printing a Markdown table and final peak footprint to stdout.

const std = @import("std");
const qsyaml = @import("qsyaml");
const fsopen = @import("fsopen");
const qe = @import("quickengine");
const diag = @import("diag.zig");
const engine_host = @import("engine_host.zig");
const tokenizer = @import("tokenizer.zig");
const reasoning = @import("reasoning.zig");
const openai = @import("openai.zig");
const chat_completions = @import("chat_completions.zig");

const Allocator = std.mem.Allocator;

pub const MAX_META_FILE_BYTES: usize = 1024 * 1024;
pub const GIB_F64: f64 = 1024.0 * 1024.0 * 1024.0;

pub const WorkloadItem = struct {
    /// Filename as listed in `order.txt` (e.g. `p01.json`).
    filename: []u8,
    /// Display prompt ID (filename without trailing `.json`, e.g. `p01`).
    prompt_id: []u8,
    /// Raw JSON request body verified against `SHA256SUMS`.
    body: []u8,
    /// Lowercase 64-hex SHA-256 of `body`.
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
    NonGreedyWorkload,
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

/// Exact output-hash formula:
/// `sha256(reasoning + "\x00" + content)`.
pub fn outputTextSha256Hex(reasoning_text: []const u8, content: []const u8) [64]u8 {
    var h = std.crypto.hash.sha2.Sha256.init(.{});
    h.update(reasoning_text);
    h.update(&.{0});
    h.update(content);
    var digest: [32]u8 = undefined;
    h.final(&digest);
    return std.fmt.bytesToHex(digest, .lower);
}

fn promptIdFromFilename(filename: []const u8) []const u8 {
    if (std.mem.endsWith(u8, filename, ".json") and filename.len > 5) {
        return filename[0 .. filename.len - 5];
    }
    return filename;
}

/// Require the workload JSON body to be an object with explicit `temperature` equal to 0.
pub fn validateGreedyBody(allocator: Allocator, body: []const u8, diag_out: ?*LoadDiagnostic) LoadError!void {
    var arena_state = std.heap.ArenaAllocator.init(allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();

    const parsed = qsyaml.json.parseFromSlice(std.json.Value, arena, body, .{}) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        error.NestingTooDeep => {
            if (diag_out) |d| d.set("workload body exceeds maximum JSON nesting depth ({d})", .{qsyaml.json.MAX_NESTING_DEPTH});
            return error.InvalidWorkloadJson;
        },
        else => {
            if (diag_out) |d| d.set("workload body is not valid JSON", .{});
            return error.InvalidWorkloadJson;
        },
    };
    if (parsed.value != .object) {
        if (diag_out) |d| d.set("workload body must be a JSON object", .{});
        return error.InvalidWorkloadJson;
    }
    const tv = parsed.value.object.get("temperature") orelse {
        if (diag_out) |d| d.set("workload body must explicitly set temperature=0 for greedy bench", .{});
        return error.NonGreedyWorkload;
    };
    const is_zero = switch (tv) {
        .integer => |n| n == 0,
        .float => |f| std.math.isFinite(f) and f == 0.0,
        else => false,
    };
    if (!is_zero) {
        if (diag_out) |d| d.set("workload body temperature must be 0 for greedy bench", .{});
        return error.NonGreedyWorkload;
    }
}

/// Load and verify `order.txt`, `SHA256SUMS`, and every listed JSON workload body from `workloads_dir`.
pub fn loadWorkloads(
    allocator: Allocator,
    workloads_dir: []const u8,
    max_body_bytes: usize,
    diag_out: ?*LoadDiagnostic,
) LoadError!WorkloadSet {
    var dir = fsopen.openDir(allocator, fsopen.CWD, workloads_dir, .{
        .source = .typed,
        .max_bytes = 0,
    }) catch |err| {
        if (diag_out) |d| d.set("cannot open workloads dir '{s}': {s}", .{ workloads_dir, @errorName(err) });
        return error.WorkloadsDirOpenFailed;
    };
    defer dir.close();

    const order_bytes = fsopen.readAlloc(allocator, dir.fd, "order.txt", .{
        .source = .project,
        .max_bytes = MAX_META_FILE_BYTES,
    }) catch |err| {
        if (err == error.OutOfMemory) return error.OutOfMemory;
        if (diag_out) |d| d.set("cannot read '{s}/order.txt': {s}", .{ workloads_dir, @errorName(err) });
        return error.OrderFileReadFailed;
    };
    defer allocator.free(order_bytes);

    const sums_bytes = fsopen.readAlloc(allocator, dir.fd, "SHA256SUMS", .{
        .source = .project,
        .max_bytes = MAX_META_FILE_BYTES,
    }) catch |err| {
        if (err == error.OutOfMemory) return error.OutOfMemory;
        if (diag_out) |d| d.set("cannot read '{s}/SHA256SUMS': {s}", .{ workloads_dir, @errorName(err) });
        return error.ChecksumsFileReadFailed;
    };
    defer allocator.free(sums_bytes);

    // Parse SHA256SUMS: `<64 hex>[ \t]+[*]?<filename>`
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

    // Parse order.txt and verify each entry.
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
            if (diag_out) |d| d.set("invalid workload filename '{s}' in order.txt", .{name});
            return error.InvalidWorkloadFilename;
        }
        if (seen_order.contains(name)) {
            if (diag_out) |d| d.set("duplicate workload '{s}' in order.txt", .{name});
            return error.DuplicateWorkloadEntry;
        }
        const expected = expected_sums.get(name) orelse {
            if (diag_out) |d| d.set("workload '{s}' missing from SHA256SUMS", .{name});
            return error.MissingChecksum;
        };

        const body = fsopen.readAlloc(allocator, dir.fd, name, .{
            .source = .project,
            .max_bytes = max_body_bytes,
        }) catch |err| {
            if (err == error.OutOfMemory) return error.OutOfMemory;
            if (diag_out) |d| d.set("cannot read workload file '{s}': {s}", .{ name, @errorName(err) });
            return error.MissingWorkloadFile;
        };
        errdefer allocator.free(body);

        const actual = sha256LowerHex(body);
        if (!std.mem.eql(u8, &actual, &expected)) {
            if (diag_out) |d| d.set("SHA-256 mismatch for '{s}' (expected {s}, got {s})", .{ name, expected[0..], actual[0..] });
            return error.ChecksumMismatch;
        }

        try validateGreedyBody(allocator, body, diag_out);

        const fname_copy = try allocator.dupe(u8, name);
        errdefer allocator.free(fname_copy);
        const pid_copy = try allocator.dupe(u8, promptIdFromFilename(name));
        errdefer allocator.free(pid_copy);

        try seen_order.put(fname_copy, {});
        try items.append(allocator, .{
            .filename = fname_copy,
            .prompt_id = pid_copy,
            .body = body,
            .body_sha256 = actual,
        });
    }

    if (items.items.len == 0) {
        if (diag_out) |d| d.set("order.txt contains no workload entries", .{});
        return error.EmptyOrderFile;
    }

    return .{ .items = try items.toOwnedSlice(allocator) };
}

pub const WarmupMode = enum {
    full,
    short,
    none,

    pub fn parse(raw: []const u8) ?WarmupMode {
        if (std.mem.eql(u8, raw, "full")) return .full;
        if (std.mem.eql(u8, raw, "short")) return .short;
        if (std.mem.eql(u8, raw, "none")) return .none;
        return null;
    }
};

/// Maximum completion tokens decoded during `--warmup short` on the first workload.
pub const SHORT_WARMUP_MAX_TOKENS: u32 = 16;

pub const BenchOptions = struct {
    sampling_defaults: qe.Sampling = .{},
    warmup: WarmupMode = .full,
    clock: diag.Clock = diag.Clock.monotonic(),
    footprint: diag.FootprintReader = diag.FootprintReader.system(),
    diag_sink: ?*diag.LogSink = null,
    /// Optional streaming output writer. When non-null, `runBench` writes and flushes
    /// the table header before the measured pass, each completed row immediately as its
    /// prompt finishes, and the `final_peak_bytes=` footer at the end (byte-identical to
    /// `formatBenchTable`).
    out_writer: ?*std.Io.Writer = null,
};

pub const BenchRow = struct {
    prompt_id: []u8,
    prompt_tokens: u32,
    completion_tokens: u32,
    cached_tokens: u32,
    finish: diag.FinishKind,
    columns: diag.Columns,
    text_sha256: [64]u8,

    pub fn deinit(self: *BenchRow, allocator: Allocator) void {
        allocator.free(self.prompt_id);
    }
};

pub const BenchReport = struct {
    rows: []BenchRow,
    final_peak_bytes: ?u64,

    pub fn deinit(self: *BenchReport, allocator: Allocator) void {
        for (self.rows) |*r| r.deinit(allocator);
        allocator.free(self.rows);
    }
};

pub const RunError = error{
    PrepareFailed,
    NonGreedyWorkload,
    SubmitFailed,
    GenerationFailed,
    CacheHitOnColdBench,
    AbnormalFinish,
    WriteFailed,
    OutOfMemory,
};

const COLD_CACHE_HINT: qe.CacheHint = .{
    .history_len = 0,
    .key = 0,
    .keep = false,
    .cold = true,
};

fn runSinglePrompt(
    io: std.Io,
    gpa: Allocator,
    host: *engine_host.EngineHost,
    tok: *const tokenizer.Tokenizer,
    chat_template: *const tokenizer.ChatTemplate,
    item: *const WorkloadItem,
    opts: BenchOptions,
    is_warmup: bool,
    max_tokens_cap: ?u32,
    diag_out: ?*LoadDiagnostic,
) RunError!BenchRow {
    var arena_state = std.heap.ArenaAllocator.init(gpa);
    defer arena_state.deinit();
    const arena = arena_state.allocator();

    const t_start_ns = opts.clock.nowNs(io);
    const prepared = switch (chat_completions.prepareChat(
        io,
        arena,
        host,
        tok,
        chat_template,
        item.body,
        opts.sampling_defaults,
    )) {
        .ok => |p| p,
        .err => |e| {
            if (diag_out) |d| d.set("prompt '{s}' prepare failed: {s}", .{ item.prompt_id, e.message });
            return error.PrepareFailed;
        },
    };

    if (prepared.chat_req.sampling.defaults.temperature != 0.0) {
        if (diag_out) |d| d.set("prompt '{s}' resolved non-zero temperature", .{item.prompt_id});
        return error.NonGreedyWorkload;
    }

    const effective_max_tokens: u32 = if (max_tokens_cap) |cap|
        @min(prepared.max_tokens, cap)
    else
        prepared.max_tokens;

    const req_diag: openai.DiagContext = .{
        .route = .bench,
        .stream = false,
        .t_start_ns = t_start_ns,
        .clock = opts.clock,
        .footprint = opts.footprint,
        .sink = if (is_warmup) null else opts.diag_sink,
    };

    var gen = switch (openai.ActiveGeneration.startWithCache(
        io,
        gpa,
        host,
        null,
        prepared.prompt_tokens,
        effective_max_tokens,
        prepared.chat_req.sampling,
        0,
        COLD_CACHE_HINT,
        req_diag,
    )) {
        .ok => |g| g,
        .err => |e| {
            if (diag_out) |d| d.set("prompt '{s}' submit failed: {s}", .{ item.prompt_id, e.message });
            return error.SubmitFailed;
        },
    };
    defer gen.deinit();

    const think_split = try reasoning.configForPrompt(arena, tok, prepared.prompt_tokens);
    const collected = switch (openai.collectNonStreaming(
        arena,
        &gen,
        tok,
        prepared.chat_req.sampling.stops,
        "",
        think_split,
    )) {
        .ok => |c| c,
        .err => |e| {
            if (diag_out) |d| d.set("prompt '{s}' generation failed: {s}", .{ item.prompt_id, e.message });
            return error.GenerationFailed;
        },
        .disconnected => {
            if (diag_out) |d| d.set("prompt '{s}' generation disconnected", .{item.prompt_id});
            return error.GenerationFailed;
        },
    };

    const t_end_ns = opts.clock.nowNs(io);
    const fp = opts.footprint.read();
    const rec = gen.snapshotRecord(t_end_ns, fp.peak_bytes);
    const cols = diag.computeColumns(.{
        .prompt_tokens = rec.prompt_tokens,
        .cached_tokens = rec.cached_tokens,
        .completion_tokens = rec.completion_tokens,
        .t_start_ns = rec.t_start_ns,
        .t_first_ns = rec.t_first_ns,
        .t_last_ns = rec.t_last_ns,
        .t_end_ns = rec.t_end_ns,
        .stats = rec.stats,
        .peak_bytes = rec.peak_bytes,
    });

    if (rec.cached_tokens > 0) {
        if (diag_out) |d| d.set("prompt '{s}' reported cached_tokens={d} on cold bench request", .{ item.prompt_id, rec.cached_tokens });
        return error.CacheHitOnColdBench;
    }

    if (rec.finish != .stop and rec.finish != .length) {
        if (diag_out) |d| d.set("prompt '{s}' finished with '{s}' (expected stop or length)", .{ item.prompt_id, rec.finish.label() });
        return error.AbnormalFinish;
    }

    return .{
        .prompt_id = try gpa.dupe(u8, item.prompt_id),
        .prompt_tokens = rec.prompt_tokens,
        .completion_tokens = rec.completion_tokens,
        .cached_tokens = rec.cached_tokens,
        .finish = rec.finish,
        .columns = cols,
        .text_sha256 = outputTextSha256Hex(collected.reasoning, collected.text),
    };
}

/// Run the full `qsrv bench` pass (optional unmeasured warm-up + measured cold pass).
pub fn runBench(
    io: std.Io,
    gpa: Allocator,
    host: *engine_host.EngineHost,
    tok: *const tokenizer.Tokenizer,
    chat_template: *const tokenizer.ChatTemplate,
    workloads: *const WorkloadSet,
    opts: BenchOptions,
    diag_out: ?*LoadDiagnostic,
) RunError!BenchReport {
    switch (opts.warmup) {
        .full => {
            for (workloads.items) |*item| {
                var warm_row = try runSinglePrompt(io, gpa, host, tok, chat_template, item, opts, true, null, diag_out);
                warm_row.deinit(gpa);
            }
        },
        .short => {
            if (workloads.items.len > 0) {
                var warm_row = try runSinglePrompt(io, gpa, host, tok, chat_template, &workloads.items[0], opts, true, SHORT_WARMUP_MAX_TOKENS, diag_out);
                warm_row.deinit(gpa);
            }
        },
        .none => {},
    }

    if (opts.out_writer) |w| {
        writeBenchHeader(w) catch |err| {
            if (diag_out) |d| d.set("failed to write bench header ({s})", .{@errorName(err)});
            return error.WriteFailed;
        };
        w.flush() catch |err| {
            if (diag_out) |d| d.set("failed to flush bench header ({s})", .{@errorName(err)});
            return error.WriteFailed;
        };
    }

    var rows: std.ArrayList(BenchRow) = .empty;
    errdefer {
        for (rows.items) |*r| r.deinit(gpa);
        rows.deinit(gpa);
    }

    for (workloads.items) |*item| {
        try rows.ensureUnusedCapacity(gpa, 1);
        const row = try runSinglePrompt(io, gpa, host, tok, chat_template, item, opts, false, null, diag_out);
        rows.appendAssumeCapacity(row);
        if (opts.out_writer) |w| {
            writeBenchRow(w, &rows.items[rows.items.len - 1]) catch |err| {
                if (diag_out) |d| d.set("failed to write bench row for '{s}' ({s})", .{ item.prompt_id, @errorName(err) });
                return error.WriteFailed;
            };
            w.flush() catch |err| {
                if (diag_out) |d| d.set("failed to flush bench row for '{s}' ({s})", .{ item.prompt_id, @errorName(err) });
                return error.WriteFailed;
            };
        }
    }

    const final_fp = opts.footprint.read();
    if (opts.out_writer) |w| {
        writeBenchFooter(w, final_fp.peak_bytes) catch |err| {
            if (diag_out) |d| d.set("failed to write bench footer ({s})", .{@errorName(err)});
            return error.WriteFailed;
        };
        w.flush() catch |err| {
            if (diag_out) |d| d.set("failed to flush bench footer ({s})", .{@errorName(err)});
            return error.WriteFailed;
        };
    }

    return .{
        .rows = try rows.toOwnedSlice(gpa),
        .final_peak_bytes = final_fp.peak_bytes,
    };
}

fn writeOptF2(w: *std.Io.Writer, v: ?f64) !void {
    if (v) |x| {
        try w.print("{d:.2}", .{x});
    } else {
        try w.writeByte('-');
    }
}

fn writeOptF1(w: *std.Io.Writer, v: ?f64) !void {
    if (v) |x| {
        try w.print("{d:.1}", .{x});
    } else {
        try w.writeByte('-');
    }
}

fn writeOptGib(w: *std.Io.Writer, bytes: ?u64) !void {
    if (bytes) |b| {
        try w.print("{d:.2}", .{@as(f64, @floatFromInt(b)) / GIB_F64});
    } else {
        try w.writeByte('-');
    }
}

pub fn writeBenchHeader(w: *std.Io.Writer) !void {
    try w.writeAll("qsrv bench, in-process, one process\n\n");
    try w.writeAll("| Prompt | Prompt tokens | Completion tokens | Prefill tok/s | Decode tok/s | TTFT (s) | Wall time (s) | Spec-decode hit rate (%) | Peak memory so far (GiB) | text_sha256 |\n");
    try w.writeAll("|---|---:|---:|---:|---:|---:|---:|---:|---:|---|\n");
}

pub fn writeBenchRow(w: *std.Io.Writer, row: *const BenchRow) !void {
    try w.print("| {s} | {d} | {d} | ", .{ row.prompt_id, row.prompt_tokens, row.completion_tokens });
    try writeOptF1(w, row.columns.prefill_tok_s);
    try w.writeAll(" | ");
    try writeOptF2(w, row.columns.decode_tok_s);
    try w.writeAll(" | ");
    try writeOptF2(w, row.columns.ttft_s);
    try w.writeAll(" | ");
    try writeOptF2(w, row.columns.wall_s);
    try w.writeAll(" | ");
    try writeOptF2(w, row.columns.hit_pct);
    try w.writeAll(" | ");
    try writeOptGib(w, row.columns.peak_bytes);
    try w.print(" | {s} |\n", .{row.text_sha256[0..]});
}

pub fn writeBenchFooter(w: *std.Io.Writer, final_peak_bytes: ?u64) !void {
    try w.writeAll("\nfinal_peak_bytes=");
    if (final_peak_bytes) |b| {
        try w.print("{d}\n", .{b});
    } else {
        try w.writeAll("-\n");
    }
}

/// Format the stdout Markdown benchmark table and final peak bytes line.
pub fn formatBenchTable(w: *std.Io.Writer, report: *const BenchReport) !void {
    try writeBenchHeader(w);
    for (report.rows) |*row| {
        try writeBenchRow(w, row);
    }
    try writeBenchFooter(w, report.final_peak_bytes);
}
