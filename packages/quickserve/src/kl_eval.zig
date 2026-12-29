// SPDX-License-Identifier: Apache-2.0

//! `qsrv kl-eval`: a quick check of how far a candidate engine or weight pack moves the next-token distributions of a
//! reference, on one short prompt.
//!
//! One `qsrv` child serves the reference and, after it has stopped, another one the candidate: a process runs one model
//! at a time, and the two models never have to fit in memory together. Each child writes the logits of the prompt with
//! `--prompt-logits-dump` (quickengine's logits_dump.zig) into a private temporary folder.
//!
//! The number is not the KLD that is published for the weight packs, which covers a whole test text and the full
//! vocabulary. Here the reference's top K tokens are one cell each and all other tokens together are one more cell.
//! Merging cells can only lower a KL divergence, so the result is a lower bound of the full one.

const std = @import("std");
const fsopen = @import("fsopen");
const qsyaml = @import("qsyaml");
const qe = @import("quickengine");
const bench = @import("bench.zig");
const bench_run = @import("bench_run.zig");
const bench_stream = @import("bench_stream.zig");

const Allocator = std.mem.Allocator;
const RowReader = qe.logits_dump.RowReader;

pub const DEFAULT_TOP_K: u32 = 64;
pub const DEFAULT_TOKENS: u32 = 256;
pub const MIN_TOKENS: u32 = 2;
pub const MAX_TOKENS: u32 = 1024;
pub const MAX_PROMPT_BYTES: usize = 1 << 20;
const MAX_DUMP_BYTES: usize = 8 << 30;
/// A KL divergence is never negative. Between this and 0 it is rounding.
const ROUNDING: f64 = 1e-12;
const WORST_ROWS: usize = 10;

pub const ESTIMATOR = "topk_plus_tail_lower_bound";
pub const NOTE = "a quick check on one short prompt, not the full-vocabulary KLD published for weight packs; do not quote it next to that number";

/// Why there is no result.
pub const Refusal = struct {
    buf: [1024]u8 = undefined,
    len: usize = 0,

    fn refuse(self: *Refusal, comptime fmt: []const u8, args: anytype) error{Refused} {
        var w = std.Io.Writer.fixed(&self.buf);
        w.print(fmt, args) catch {};
        self.len = w.buffered().len;
        return error.Refused;
    }

    pub fn message(self: *const Refusal) []const u8 {
        return self.buf[0..self.len];
    }
};

const Error = error{ Refused, OutOfMemory };

pub const Side = enum { reference, candidate };

pub const RowScore = struct {
    kl: f64,
    ref_top1: u32,
    cand_top1: u32,
    /// The reference's top K tokens that are not in the candidate's top K.
    missing: u32,
};

/// Compares single rows. It owns the buffers that every row needs.
pub const Scorer = struct {
    ref_top: []u32,
    cand_top: []u32,
    in_top: []bool,

    pub fn init(gpa: Allocator, vocab: u32, top_k: u32) Allocator.Error!Scorer {
        const ref_top = try gpa.alloc(u32, top_k);
        errdefer gpa.free(ref_top);
        const cand_top = try gpa.alloc(u32, top_k);
        errdefer gpa.free(cand_top);
        const in_top = try gpa.alloc(bool, vocab);
        @memset(in_top, false);
        return .{ .ref_top = ref_top, .cand_top = cand_top, .in_top = in_top };
    }

    pub fn deinit(self: *Scorer, gpa: Allocator) void {
        gpa.free(self.ref_top);
        gpa.free(self.cand_top);
        gpa.free(self.in_top);
    }

    /// `ref` and `cand` have the scorer's vocabulary size, which is above its top K.
    pub fn score(self: *Scorer, ref: []const f32, cand: []const f32, row: usize, why: *Refusal) error{Refused}!RowScore {
        try checkFinite(ref, .reference, row, why);
        try checkFinite(cand, .candidate, row, why);
        topK(ref, self.ref_top);
        topK(cand, self.cand_top);

        for (self.ref_top) |id| self.in_top[id] = true;
        defer for (self.ref_top) |id| {
            self.in_top[id] = false;
        };
        var shared: u32 = 0;
        for (self.cand_top) |id| shared += @intFromBool(self.in_top[id]);

        const p = Cells.init(ref, self.ref_top, self.in_top);
        const q = Cells.init(cand, self.ref_top, self.in_top);
        // In the log domain no cell of a finite row has probability 0, so no term divides by 0.
        var kl = @exp(p.log_tail) * (p.log_tail - q.log_tail);
        for (self.ref_top) |id| {
            const lp = p.logProb(ref[id]);
            kl += @exp(lp) * (lp - q.logProb(cand[id]));
        }
        if (!std.math.isFinite(kl) or kl < -ROUNDING) return why.refuse("row {d}: the KL divergence is {d}", .{ row, kl });
        return .{
            .kl = @max(kl, 0),
            .ref_top1 = argmax(ref),
            .cand_top1 = argmax(cand),
            .missing = @as(u32, @intCast(self.ref_top.len)) - shared,
        };
    }
};

/// One row's K + 1 cells: the normalizer of the row and the log probability of the tail cell.
const Cells = struct {
    log_z: f64,
    log_tail: f64,

    fn init(logits: []const f32, top: []const u32, in_top: []const bool) Cells {
        var tail_max: f64 = -std.math.inf(f64);
        var max: f64 = -std.math.inf(f64);
        for (logits, in_top) |x, top_cell| {
            max = @max(max, x);
            if (!top_cell) tail_max = @max(tail_max, x);
        }
        var tail_sum: f64 = 0;
        for (logits, in_top) |x, top_cell| {
            if (!top_cell) tail_sum += @exp(@as(f64, x) - tail_max);
        }
        const tail = tail_max + @log(tail_sum);
        var sum = @exp(tail - max);
        for (top) |id| sum += @exp(@as(f64, logits[id]) - max);
        const log_z = max + @log(sum);
        return .{ .log_z = log_z, .log_tail = tail - log_z };
    }

    fn logProb(self: Cells, logit: f32) f64 {
        return @as(f64, logit) - self.log_z;
    }
};

fn checkFinite(logits: []const f32, side: Side, row: usize, why: *Refusal) error{Refused}!void {
    for (logits, 0..) |x, id| {
        if (!std.math.isFinite(x)) return why.refuse("the {t}'s logit of token {d} in row {d} is {d}", .{ side, id, row, x });
    }
}

/// The first maximum.
fn argmax(logits: []const f32) u32 {
    return @intCast(std.mem.indexOfMax(f32, logits));
}

/// Whether token `a` ranks before token `b`: the higher logit, and for equal logits the lower id.
fn ranksBefore(logits: []const f32, a: u32, b: u32) bool {
    return logits[a] > logits[b] or (logits[a] == logits[b] and a < b);
}

/// Fills `out` with the ids of the `out.len` first-ranked tokens, in no order: a heap with the last-ranked at its root.
fn topK(logits: []const f32, out: []u32) void {
    for (out, 0..) |*id, i| id.* = @intCast(i);
    var i = out.len / 2;
    while (i > 0) {
        i -= 1;
        siftDown(logits, out, i);
    }
    for (out.len..logits.len) |id| {
        if (!ranksBefore(logits, @intCast(id), out[0])) continue;
        out[0] = @intCast(id);
        siftDown(logits, out, 0);
    }
}

fn siftDown(logits: []const f32, heap: []u32, start: usize) void {
    var at = start;
    while (true) {
        var last = at;
        for ([_]usize{ 2 * at + 1, 2 * at + 2 }) |child| {
            if (child < heap.len and ranksBefore(logits, heap[last], heap[child])) last = child;
        }
        if (last == at) return;
        std.mem.swap(u32, &heap[at], &heap[last]);
        at = last;
    }
}

pub const Report = struct {
    prompt_tokens: u32,
    vocab: u32,
    top_k: u32,
    /// One entry per row. Row r is the distribution after prompt token r.
    rows: []RowScore,
    /// The prompt's token ids.
    ids: []const u32,
    mean_kl: f64,
    peak_kl: f64,
    p95_kl: f64,
    p99_kl: f64,
    top1_match_rate: f64,
    missing_support_count: u64,
    /// Row numbers, the highest KL first.
    worst: []u32,

    pub fn deinit(self: *Report, gpa: Allocator) void {
        gpa.free(self.rows);
        gpa.free(self.worst);
    }
};

/// Reads both dumps row by row. Each must hold exactly `ids.len - 1` rows of one vocabulary size.
pub fn compareDumps(gpa: Allocator, ref_path: []const u8, cand_path: []const u8, ids: []const u32, top_k: u32, cancel: *const std.atomic.Value(bool), why: *Refusal) Error!Report {
    var ref = try openDump(gpa, ref_path, .reference, why);
    defer ref.close();
    var cand = try openDump(gpa, cand_path, .candidate, why);
    defer cand.close();

    const want = ids.len - 1;
    const rows = try gpa.alloc(RowScore, want);
    errdefer gpa.free(rows);
    var scorer: ?Scorer = null;
    defer if (scorer) |*s| s.deinit(gpa);
    for (rows, 0..) |*out, row| {
        if (cancel.load(.acquire)) return why.refuse("interrupted", .{});
        const p = try nextRow(&ref, .reference, why) orelse return why.refuse("the reference wrote {d} rows of logits, not {d}", .{ row, want });
        const q = try nextRow(&cand, .candidate, why) orelse return why.refuse("the candidate wrote {d} rows of logits, not {d}", .{ row, want });
        if (p.len != q.len) return why.refuse("the vocabulary sizes differ: {d} (reference) and {d} (candidate)", .{ p.len, q.len });
        if (scorer == null) {
            if (top_k >= p.len) return why.refuse("--top-k {d} is not below the vocabulary size {d}", .{ top_k, p.len });
            scorer = try Scorer.init(gpa, ref.vocab, top_k);
        }
        out.* = try scorer.?.score(p, q, row, why);
    }
    if (try nextRow(&ref, .reference, why) != null) return why.refuse("the reference wrote more than {d} rows of logits", .{want});
    if (try nextRow(&cand, .candidate, why) != null) return why.refuse("the candidate wrote more than {d} rows of logits", .{want});
    return summarize(gpa, rows, ids, ref.vocab, top_k);
}

fn openDump(gpa: Allocator, path: []const u8, side: Side, why: *Refusal) Error!RowReader {
    return RowReader.open(gpa, path, MAX_DUMP_BYTES) catch |err| dumpError(err, side, why);
}

fn nextRow(reader: *RowReader, side: Side, why: *Refusal) Error!?[]const f32 {
    return reader.next() catch |err| dumpError(err, side, why);
}

fn dumpError(err: qe.logits_dump.Error, side: Side, why: *Refusal) Error {
    if (err == error.OutOfMemory) return error.OutOfMemory;
    return why.refuse("cannot read the {t}'s logits ({s})", .{ side, @errorName(err) });
}

/// Takes `rows`.
fn summarize(gpa: Allocator, rows: []RowScore, ids: []const u32, vocab: u32, top_k: u32) Allocator.Error!Report {
    const order = try gpa.alloc(u32, rows.len);
    defer gpa.free(order);
    var sum: f64 = 0;
    var same: usize = 0;
    var missing: u64 = 0;
    for (rows, order, 0..) |r, *o, i| {
        o.* = @intCast(i);
        sum += r.kl;
        same += @intFromBool(r.ref_top1 == r.cand_top1);
        missing += r.missing;
    }
    std.mem.sort(u32, order, @as([]const RowScore, rows), struct {
        fn higher(all: []const RowScore, a: u32, b: u32) bool {
            return all[a].kl > all[b].kl;
        }
    }.higher);
    const n: f64 = @floatFromInt(rows.len);
    return .{
        .prompt_tokens = @intCast(ids.len),
        .vocab = vocab,
        .top_k = top_k,
        .rows = rows,
        .ids = ids,
        .mean_kl = sum / n,
        .peak_kl = rows[order[0]].kl,
        .p95_kl = percentile(rows, order, 0.95),
        .p99_kl = percentile(rows, order, 0.99),
        .top1_match_rate = @as(f64, @floatFromInt(same)) / n,
        .missing_support_count = missing,
        .worst = try gpa.dupe(u32, order[0..@min(order.len, WORST_ROWS)]),
    };
}

/// Linear between the two nearest rows. `order` has the highest KL first.
fn percentile(rows: []const RowScore, order: []const u32, fraction: f64) f64 {
    const at = (1 - fraction) * @as(f64, @floatFromInt(order.len - 1));
    const i: usize = @intFromFloat(at);
    const part = at - @floor(at);
    const next = @min(i + 1, order.len - 1);
    return (1 - part) * rows[order[i]].kl + part * rows[order[next]].kl;
}

pub fn writeText(w: *std.Io.Writer, r: *const Report) std.Io.Writer.Error!void {
    try w.print(
        \\qsrv kl-eval: {s}
        \\
        \\Estimator:            {s} (the reference's top {d} tokens plus one cell for all others)
        \\Rows compared:        {d} ({d} prompt tokens, vocabulary {d})
        \\Mean KL:              {e:.6}
        \\95 % / 99 % / peak:   {e:.6} / {e:.6} / {e:.6}
        \\Same top-1:           {d:.3} %
        \\Outside its top {d}:   {d} (tokens of the reference's top {d} that the candidate ranks lower)
        \\
        \\Rows with the highest KL:
        \\| Row | Token | KL | Reference top-1 | Candidate top-1 |
        \\|---:|---:|---:|---:|---:|
        \\
    , .{
        NOTE,
        ESTIMATOR,
        r.top_k,
        r.rows.len,
        r.prompt_tokens,
        r.vocab,
        r.mean_kl,
        r.p95_kl,
        r.p99_kl,
        r.peak_kl,
        100 * r.top1_match_rate,
        r.top_k,
        r.missing_support_count,
        r.top_k,
    });
    for (r.worst) |row| {
        const s = r.rows[row];
        try w.print("| {d} | {d} | {e:.6} | {d} | {d} |\n", .{ row, r.ids[row], s.kl, s.ref_top1, s.cand_top1 });
    }
}

pub fn writeJson(w: *std.Io.Writer, r: *const Report) std.Io.Writer.Error!void {
    try w.print(
        "{{\"tool\":\"qsrv kl-eval\",\"estimator\":\"{s}\",\"full_vocabulary_kld\":false,\"note\":\"{s}\"," ++
            "\"tokens_compared\":{d},\"prompt_tokens\":{d},\"vocab_size\":{d},\"top_k\":{d}," ++
            "\"mean_kl\":{d},\"peak_kl\":{d},\"p95_kl\":{d},\"p99_kl\":{d},\"top1_match_rate\":{d},\"missing_support_count\":{d},\"worst\":[",
        .{ ESTIMATOR, NOTE, r.rows.len, r.prompt_tokens, r.vocab, r.top_k, r.mean_kl, r.peak_kl, r.p95_kl, r.p99_kl, r.top1_match_rate, r.missing_support_count },
    );
    for (r.worst, 0..) |row, i| {
        const s = r.rows[row];
        if (i > 0) try w.writeByte(',');
        try w.print("{{\"row\":{d},\"token\":{d},\"kl\":{d},\"reference_top1\":{d},\"candidate_top1\":{d}}}", .{ row, r.ids[row], s.kl, s.ref_top1, s.cand_top1 });
    }
    try w.writeAll("]}\n");
}

pub const Options = struct {
    /// The executable and the flags of each side.
    ref_argv: []const []const u8,
    cand_argv: []const []const u8,
    /// Null: the start of the built-in bench prompt p01.
    prompt_file: ?[]const u8 = null,
    tokens: u32 = DEFAULT_TOKENS,
    top_k: u32 = DEFAULT_TOP_K,
    json: bool = false,
    out_path: ?[]const u8 = null,
    tmp_parent: []const u8 = "/tmp",
    timing: bench_run.Timing = .{},
};

/// Measures and prints. On error.Refused `why` says why, and nothing is printed to `out_w`. Setting `cancel` stops the
/// running child and ends the run; the temporary folder goes in every case.
pub fn run(io: std.Io, gpa: Allocator, opts: Options, cancel: *const std.atomic.Value(bool), out_w: *std.Io.Writer, err_w: *std.Io.Writer, why: *Refusal) (Error || error{WriteFailed})!void {
    if (opts.out_path) |p| {
        const there = fsopen.statAnyOptional(gpa, fsopen.CWD, p, .{ .source = .output, .max_bytes = 0 }) catch |err| return why.refuse("cannot check --out '{s}' ({s})", .{ p, @errorName(err) });
        if (there != null) return why.refuse("--out '{s}' exists", .{p});
    }
    const text = try loadText(gpa, opts.prompt_file, why);
    defer gpa.free(text);

    const dir = fsopen.makeTempDir(gpa, opts.tmp_parent, "qsrv-kl-eval-") catch |err| return why.refuse("cannot make a temporary folder in {s} ({s})", .{ opts.tmp_parent, @errorName(err) });
    defer gpa.free(dir);
    // Not with `gpa`: the logits must also go when that has no memory left.
    defer fsopen.deleteTreePath(std.heap.page_allocator, dir) catch |err| {
        err_w.print("qsrv kl-eval: could not remove {s} ({s}); it holds the logits of the prompt\n", .{ dir, @errorName(err) }) catch {};
        err_w.flush() catch {};
    };
    const ref_dump = try std.fmt.allocPrint(gpa, "{s}/reference.bin", .{dir});
    defer gpa.free(ref_dump);
    const cand_dump = try std.fmt.allocPrint(gpa, "{s}/candidate.bin", .{dir});
    defer gpa.free(cand_dump);

    const ref_ids = try dumpSide(io, gpa, opts, .reference, ref_dump, text, null, cancel, err_w, why);
    defer gpa.free(ref_ids);
    {
        // Compared with itself, a reference that cannot be used is refused before the candidate loads.
        var checked = try compareDumps(gpa, ref_dump, ref_dump, ref_ids[0..opts.tokens], opts.top_k, cancel, why);
        checked.deinit(gpa);
    }
    const cand_ids = try dumpSide(io, gpa, opts, .candidate, cand_dump, text, ref_ids, cancel, err_w, why);
    defer gpa.free(cand_ids);

    var report = try compareDumps(gpa, ref_dump, cand_dump, ref_ids[0..opts.tokens], opts.top_k, cancel, why);
    defer report.deinit(gpa);

    var json: std.Io.Writer.Allocating = .init(gpa);
    defer json.deinit();
    writeJson(&json.writer, &report) catch return error.OutOfMemory;
    if (opts.out_path) |p| try writeNewFile(gpa, p, json.written(), why);
    if (opts.json) try out_w.writeAll(json.written()) else try writeText(out_w, &report);
    try out_w.flush();
}

fn writeNewFile(gpa: Allocator, path: []const u8, bytes: []const u8, why: *Refusal) Error!void {
    const parent = std.fs.path.dirname(path) orelse ".";
    var dir = fsopen.openDir(gpa, fsopen.CWD, parent, .{ .source = .output, .max_bytes = 0 }) catch |err| return why.refuse("cannot open the folder of --out '{s}' ({s})", .{ path, @errorName(err) });
    defer dir.close();
    const created = fsopen.createNewFile(gpa, dir.fd, std.fs.path.basename(path), bytes) catch |err| return why.refuse("cannot write --out '{s}' ({s})", .{ path, @errorName(err) });
    if (!created) return why.refuse("--out '{s}' exists", .{path});
}

fn loadText(gpa: Allocator, prompt_file: ?[]const u8, why: *Refusal) Error![]u8 {
    if (prompt_file) |path| {
        const text = fsopen.readAlloc(gpa, fsopen.CWD, path, .{ .source = .typed, .max_bytes = MAX_PROMPT_BYTES }) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            else => return why.refuse("cannot read --prompt-file '{s}' ({s})", .{ path, @errorName(err) }),
        };
        errdefer gpa.free(text);
        if (!std.unicode.utf8ValidateSlice(text)) return why.refuse("--prompt-file '{s}' is not UTF-8 text", .{path});
        return text;
    }
    const Body = struct { messages: []const struct { content: []const u8 } };
    const body = qsyaml.json.parseFromSlice(Body, gpa, bench.BUILTIN_FILES[0].body, .{ .ignore_unknown_fields = true }) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        else => return why.refuse("cannot read the built-in prompt ({s})", .{@errorName(err)}),
    };
    defer body.deinit();
    return gpa.dupe(u8, body.value.messages[0].content);
}

/// Serves one side, has it write the logits of the prompt into `dump`, and returns the token ids of the whole text.
/// `ref_ids` are the reference's ids, which the candidate must give too.
fn dumpSide(
    io: std.Io,
    gpa: Allocator,
    opts: Options,
    side: Side,
    dump: []const u8,
    text: []const u8,
    ref_ids: ?[]const u32,
    cancel: *const std.atomic.Value(bool),
    err_w: *std.Io.Writer,
    why: *Refusal,
) Error![]u32 {
    err_w.print("qsrv kl-eval: running the {t}\n", .{side}) catch {};
    err_w.flush() catch {};
    const flags = switch (side) {
        .reference => opts.ref_argv,
        .candidate => opts.cand_argv,
    };
    const argv = try std.mem.concat(gpa, []const u8, &.{ flags, &.{ "--prompt-logits-dump", dump } });
    defer gpa.free(argv);
    var server = switch (try bench_run.Server.start(io, gpa, argv, opts.timing, cancel)) {
        .ok => |s| s,
        .failed => |f| {
            defer gpa.free(f.why);
            defer gpa.free(f.log);
            bench.printLogTail(err_w, f.log);
            return why.refuse("the {t}: {s}", .{ side, f.why });
        },
    };
    const asked = askPrompt(io, gpa, &server, side, text, opts.tokens, ref_ids, why);
    const log = server.stop(io, gpa) catch |err| {
        if (asked) |ids| gpa.free(ids) else |_| {}
        return err;
    };
    defer gpa.free(log);
    const ids = asked catch |err| {
        bench.printLogTail(err_w, log);
        return err;
    };
    errdefer gpa.free(ids);

    const req = bench_run.parseLastReqLine(log) orelse return why.refuse("the {t}'s log has no 'qsrv: req' line", .{side});
    var buf: [160]u8 = undefined;
    if (bench_run.reqLineWhy(req, &buf)) |w| return why.refuse("the {t}: {s}", .{ side, w });
    if (req.prompt_tokens != opts.tokens) return why.refuse("the {t} read {?d} prompt tokens, not the {d} that were sent", .{ side, req.prompt_tokens, opts.tokens });
    return ids;
}

/// Tokenizes the text, then sends its first `tokens` ids, as ids, so that the server adds no token of its own.
fn askPrompt(io: std.Io, gpa: Allocator, server: *const bench_run.Server, side: Side, text: []const u8, tokens: u32, ref_ids: ?[]const u32, why: *Refusal) Error![]u32 {
    var body: std.Io.Writer.Allocating = .init(gpa);
    defer body.deinit();
    const w = &body.writer;
    std.json.Stringify.value(.{ .content = text }, .{}, w) catch return error.OutOfMemory;
    const reply = try post(io, gpa, server, side, "/tokenize", body.written(), why);
    defer gpa.free(reply);
    const parsed = qsyaml.json.parseFromSlice(struct { tokens: []const u32 }, gpa, reply, .{ .ignore_unknown_fields = true }) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        else => return why.refuse("the {t}'s /tokenize reply has no token ids ({s})", .{ side, @errorName(err) }),
    };
    defer parsed.deinit();
    const ids = parsed.value.tokens;
    if (ref_ids) |want| if (!std.mem.eql(u32, want, ids)) return why.refuse("the reference and the candidate give different token ids for the text", .{});
    if (ids.len < tokens) return why.refuse("the text has {d} tokens, below --tokens {d}", .{ ids.len, tokens });

    body.clearRetainingCapacity();
    std.json.Stringify.value(.{
        .model = bench_stream.SERVED_MODEL,
        .prompt = ids[0..tokens],
        .max_tokens = 1,
        .temperature = 0,
        .echo = true,
        .logprobs = 1,
        .stream = false,
    }, .{}, w) catch return error.OutOfMemory;
    gpa.free(try post(io, gpa, server, side, "/v1/completions", body.written(), why));
    return gpa.dupe(u32, ids);
}

fn post(io: std.Io, gpa: Allocator, server: *const bench_run.Server, side: Side, path: []const u8, body: []const u8, why: *Refusal) Error![]u8 {
    switch (server.post(io, gpa, path, body)) {
        .failed => |e| return why.refuse("the {t}'s {s} request failed ({s})", .{ side, path, e }),
        .ok => |r| {
            if (r.status == 200) return r.body;
            defer gpa.free(r.body);
            const shown = std.mem.trim(u8, r.body, " \r\n");
            return why.refuse("the {t}'s {s} request got status {d}: {s}", .{ side, path, r.status, shown[0..@min(shown.len, 600)] });
        },
    }
}

test "error-path: Scorer.init, compareDumps, writeNewFile, loadText" {
    const qsgate = @import("qsgate");
    const gpa = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "prompt.txt", .data = "abc" });
    const dump = try std.fmt.allocPrint(gpa, ".zig-cache/tmp/{s}/dump.bin", .{&tmp.sub_path});
    defer gpa.free(dump);
    try qe.logits_dump.appendRows(gpa, dump, 2, 4, &.{ 1, 2, 3, 4, 4, 3, 2, 1 });
    const prompt = try std.fmt.allocPrint(gpa, ".zig-cache/tmp/{s}/prompt.txt", .{&tmp.sub_path});
    defer gpa.free(prompt);
    const out = try std.fmt.allocPrint(gpa, ".zig-cache/tmp/{s}/report.json", .{&tmp.sub_path});
    defer gpa.free(out);
    _ = try qsgate.run(struct {
        fn go(a: Allocator, dump_path: []const u8, prompt_path: []const u8, out_path: []const u8) !void {
            const never: std.atomic.Value(bool) = .init(false);
            var why: Refusal = .{};
            var scorer = try Scorer.init(a, 4, 2);
            scorer.deinit(a);
            var report = try compareDumps(a, dump_path, dump_path, &.{ 1, 2, 3 }, 2, &never, &why);
            defer report.deinit(a);
            try std.testing.expectEqual(@as(usize, 2), report.rows.len);
            for ([_]?[]const u8{ null, prompt_path }) |path| a.free(try loadText(a, path, &why));
            defer fsopen.deleteRelTreeBestEffort(std.testing.allocator, out_path);
            try writeNewFile(a, out_path, "{}", &why);
        }
    }.go, .{ dump, prompt, out });
}

test "error-path: askPrompt" {
    const qsgate = @import("qsgate");
    const io = std.testing.io;
    const Stub = struct {
        server: std.Io.net.Server,
        done: std.atomic.Value(bool) = .init(false),

        fn serve(self: *@This()) void {
            while (!self.done.load(.acquire)) {
                const conn = self.server.accept(std.testing.io) catch return;
                defer conn.close(std.testing.io);
                answer(conn) catch {};
            }
        }

        fn answer(conn: std.Io.net.Stream) !void {
            var rbuf: [4096]u8 = undefined;
            var r = conn.reader(std.testing.io, &rbuf);
            // Both requests are JSON objects that fit in the buffer.
            while (!std.mem.endsWith(u8, r.interface.buffered(), "}")) try r.interface.fillMore();
            const body = "{\"tokens\":[1,3,5,7]}";
            var wbuf: [256]u8 = undefined;
            var w = conn.writer(std.testing.io, &wbuf);
            try w.interface.print("HTTP/1.1 200 OK\r\nContent-Length: {d}\r\nConnection: close\r\n\r\n{s}", .{ body.len, body });
            try w.interface.flush();
        }
    };
    var addr: std.Io.net.IpAddress = .{ .ip4 = .loopback(0) };
    var stub: Stub = .{ .server = try addr.listen(io, .{}) };
    defer stub.server.deinit(io);
    const port = stub.server.socket.address.getPort();
    const th = try std.Thread.spawn(.{}, Stub.serve, .{&stub});
    defer {
        stub.done.store(true, .release);
        // One connection wakes the accept.
        const wake: std.Io.net.IpAddress = .{ .ip4 = .loopback(port) };
        if (wake.connect(io, .{ .mode = .stream })) |c| c.close(io) else |_| {}
        th.join();
    }
    _ = try qsgate.run(struct {
        fn go(a: Allocator, at: u16) !void {
            const never: std.atomic.Value(bool) = .init(false);
            var why: Refusal = .{};
            // `run` belongs to a child process, which a request does not touch.
            const server: bench_run.Server = .{ .run = undefined, .port = at, .timing = .{ .request_idle_ms = 10_000 }, .cancel = &never };
            const ids = try askPrompt(std.testing.io, a, &server, .reference, "text", 3, null, &why);
            defer a.free(ids);
            try std.testing.expectEqualSlices(u32, &.{ 1, 3, 5, 7 }, ids);
        }
    }.go, .{port});
}

test "error-path: run" {
    const qsgate = @import("qsgate");
    const io = std.testing.io;
    const gpa = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    const parent = try std.fmt.allocPrint(gpa, ".zig-cache/tmp/{s}", .{&tmp.sub_path});
    defer gpa.free(parent);
    var why: Refusal = .{};
    _ = try qsgate.run(struct {
        fn go(a: Allocator, tmp_parent: []const u8, out: *Refusal) !void {
            const never: std.atomic.Value(bool) = .init(false);
            const missing = [_][]const u8{"/nonexistent/qsrv"};
            var buf: [4096]u8 = undefined;
            var w = std.Io.Writer.fixed(&buf);
            run(std.testing.io, a, .{ .ref_argv = &missing, .cand_argv = &missing, .tmp_parent = tmp_parent }, &never, &w, &w, out) catch |err| switch (err) {
                error.Refused => return,
                else => return err,
            };
            return error.TestUnexpectedResult;
        }
    }.go, .{ parent, &why });
    // The last run has no failed allocation: it gets as far as starting the reference.
    try std.testing.expect(std.mem.startsWith(u8, why.message(), "the reference: could not start the server"));
    // No run leaves its folder behind.
    var it = tmp.dir.iterate();
    try std.testing.expect(try it.next(io) == null);
}
