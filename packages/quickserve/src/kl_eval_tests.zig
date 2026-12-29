// SPDX-License-Identifier: Apache-2.0

//! Tests of `qsrv kl-eval`: the K + 1 cell KL divergence against values worked out by hand and against the full one, every
//! refusal, the command line, and whole runs with a `/bin/sh` child in place of each qsrv.

const std = @import("std");
const qs = @import("quickserve");
const qe = @import("quickengine");

const kl = qs.kl_eval;
const Allocator = std.mem.Allocator;
const NEVER: std.atomic.Value(bool) = .init(false);

fn score(top_k: u32, ref: []const f32, cand: []const f32) !kl.RowScore {
    var s = try kl.Scorer.init(std.testing.allocator, @intCast(ref.len), top_k);
    defer s.deinit(std.testing.allocator);
    var why: kl.Refusal = .{};
    return s.score(ref, cand, 0, &why);
}

fn logs(comptime n: usize, p: [n]f64) [n]f32 {
    var out: [n]f32 = undefined;
    for (p, &out) |x, *o| o.* = @floatCast(@log(x));
    return out;
}

fn fullKl(ref: []const f32, cand: []const f32) f64 {
    var zp: f64 = 0;
    var zq: f64 = 0;
    for (ref, cand) |a, b| {
        zp += @exp(@as(f64, a));
        zq += @exp(@as(f64, b));
    }
    var sum: f64 = 0;
    for (ref, cand) |a, b| {
        const lp = @as(f64, a) - @log(zp);
        sum += @exp(lp) * (lp - (@as(f64, b) - @log(zq)));
    }
    return sum;
}

test "kl-eval math: rows worked out by hand" {
    // Cells {0.5}, {0.25} and the tail {0.125 + 0.125}, against {0.25}, {0.5} and {0.25}.
    const r = try score(2, &logs(4, .{ 0.5, 0.25, 0.125, 0.125 }), &logs(4, .{ 0.25, 0.5, 0.125, 0.125 }));
    try std.testing.expectApproxEqAbs(0.5 * @log(2.0) - 0.25 * @log(2.0), r.kl, 1e-7);
    try std.testing.expectEqual(@as(u32, 0), r.ref_top1);
    try std.testing.expectEqual(@as(u32, 1), r.cand_top1);
    try std.testing.expectEqual(@as(u32, 0), r.missing);

    // Most of the mass is in the tail: the one cell is 0.1 against 0.4, the tail 0.9 against 0.6.
    var p: [11]f64 = @splat(0.09);
    p[7] = 0.1;
    var q: [11]f64 = @splat(0.06);
    q[7] = 0.4;
    const tail = try score(1, &logs(11, p), &logs(11, q));
    try std.testing.expectApproxEqAbs(0.1 * @log(0.25) + 0.9 * @log(1.5), tail.kl, 1e-6);

    // Logits need not be normalized: a constant added to one side changes nothing.
    var shifted = logs(4, .{ 0.25, 0.5, 0.125, 0.125 });
    for (&shifted) |*x| x.* += 64;
    const s = try score(2, &logs(4, .{ 0.5, 0.25, 0.125, 0.125 }), &shifted);
    try std.testing.expectApproxEqAbs(r.kl, s.kl, 1e-5);
}

test "kl-eval math: equal rows give exactly 0, and logits far apart stay finite" {
    var prng = std.Random.DefaultPrng.init(7);
    var row: [500]f32 = undefined;
    for (&row) |*x| x.* = prng.random().floatNorm(f32) * 8;
    for ([_]u32{ 1, 64, 499 }) |k| {
        const r = try score(k, &row, &row);
        try std.testing.expectEqual(@as(f64, 0), r.kl);
        try std.testing.expectEqual(r.ref_top1, r.cand_top1);
        try std.testing.expectEqual(@as(u32, 0), r.missing);
    }
    // Each side gives the other's token a probability that is 0 in f64.
    const far = try score(1, &.{ 5000, 0, 0 }, &.{ 0, 5000, 0 });
    try std.testing.expectApproxEqAbs(@as(f64, 5000), far.kl, 1e-6);
    try std.testing.expectEqual(@as(u32, 1), far.missing);
}

test "kl-eval math: never above the full KL, and equal to it with one token in the tail" {
    var prng = std.Random.DefaultPrng.init(2144);
    const rnd = prng.random();
    for (0..200) |_| {
        var ref: [40]f32 = undefined;
        var cand: [40]f32 = undefined;
        for (&ref, &cand) |*a, *b| {
            a.* = rnd.floatNorm(f32) * 4;
            b.* = a.* + rnd.floatNorm(f32);
        }
        const full = fullKl(&ref, &cand);
        var last: f64 = 0;
        for ([_]u32{ 1, 4, 16, 39 }) |k| {
            const r = try score(k, &ref, &cand);
            try std.testing.expect(r.kl <= full + 1e-12);
            // The cells of a larger K split the cells of a smaller one.
            try std.testing.expect(r.kl >= last - 1e-12);
            last = r.kl;
        }
        try std.testing.expectApproxEqAbs(full, last, 1e-12);
    }
}

test "kl-eval math: a tie at place K goes to the lower id" {
    // Ids 1, 2 and 4 tie for the second place, so the cells are {3} and {1}.
    const ref = [_]f32{ 0, 1, 1, 2, 1 };
    var cand = ref;
    cand[1] = 3;
    const picked = try score(2, &ref, &cand);
    cand = ref;
    cand[4] = 3;
    const in_tail = try score(2, &ref, &cand);
    try std.testing.expectApproxEqAbs(fullKl(&.{ 2, 1, @log(@as(f32, 1) + 2 * @exp(@as(f32, 1))) }, &.{ 2, 3, @log(@as(f32, 1) + 2 * @exp(@as(f32, 1))) }), picked.kl, 1e-6);
    try std.testing.expect(@abs(picked.kl - in_tail.kl) > 1e-3);
    // Top-1 is the first maximum.
    const tied = try score(1, &.{ 1, 5, 5 }, &.{ 5, 1, 5 });
    try std.testing.expectEqual(@as(u32, 1), tied.ref_top1);
    try std.testing.expectEqual(@as(u32, 0), tied.cand_top1);
}

test "kl-eval refuses NaN, +Inf and -Inf and names the side, the row and the token" {
    const inf = std.math.inf(f32);
    var s = try kl.Scorer.init(std.testing.allocator, 4, 2);
    defer s.deinit(std.testing.allocator);
    const good = [_]f32{ 1, 2, 3, 4 };
    for ([_]f32{ std.math.nan(f32), inf, -inf }) |bad| {
        var row = good;
        row[2] = bad;
        var why: kl.Refusal = .{};
        try std.testing.expectError(error.Refused, s.score(&row, &good, 5, &why));
        try std.testing.expect(std.mem.startsWith(u8, why.message(), "the reference's logit of token 2 in row 5 is "));
        try std.testing.expectError(error.Refused, s.score(&good, &row, 6, &why));
        try std.testing.expect(std.mem.startsWith(u8, why.message(), "the candidate's logit of token 2 in row 6 is "));
    }
    // A refused row leaves nothing behind for the next one.
    var why: kl.Refusal = .{};
    try std.testing.expectEqual(@as(f64, 0), (try s.score(&good, &good, 7, &why)).kl);
}

/// A folder under the test's own temporary folder, and files in it.
const Dir = struct {
    tmp: std.testing.TmpDir,
    path: []u8,

    fn init() !Dir {
        var tmp = std.testing.tmpDir(.{});
        errdefer tmp.cleanup();
        return .{ .tmp = tmp, .path = try std.fmt.allocPrint(std.testing.allocator, ".zig-cache/tmp/{s}", .{&tmp.sub_path}) };
    }

    fn deinit(self: *Dir) void {
        std.testing.allocator.free(self.path);
        self.tmp.cleanup();
    }

    fn join(self: *const Dir, arena: Allocator, name: []const u8) ![]u8 {
        return std.fmt.allocPrint(arena, "{s}/{s}", .{ self.path, name });
    }

    fn write(self: *const Dir, name: []const u8, data: []const u8) !void {
        try self.tmp.dir.writeFile(std.testing.io, .{ .sub_path = name, .data = data });
    }
};

const VOCAB = 8;

/// `rows` rows that differ from each other; `bump` is added to token 3 of row 2.
fn writeDump(arena: Allocator, path: []const u8, rows: u32, vocab: u32, bump: f32) !void {
    const data = try arena.alloc(f32, rows * vocab);
    for (data, 0..) |*x, i| x.* = @floatFromInt((i * 7) % 11);
    if (rows > 2) data[2 * vocab + 3] += bump;
    // Two records, as an engine that reads the prompt in two chunks writes them.
    const first = rows / 2;
    try qe.logits_dump.appendRows(arena, path, first, vocab, data[0 .. first * vocab]);
    try qe.logits_dump.appendRows(arena, path, rows - first, vocab, data[first * vocab ..]);
}

test "kl-eval compares two dumps: equal, and one changed logit found at its row" {
    var d = try Dir.init();
    defer d.deinit();
    var arena_state = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    const ref = try d.join(arena, "ref.bin");
    const same = try d.join(arena, "same.bin");
    const changed = try d.join(arena, "changed.bin");
    try writeDump(arena, ref, 5, VOCAB, 0);
    try writeDump(arena, same, 5, VOCAB, 0);
    try writeDump(arena, changed, 5, VOCAB, 0.5);
    const ids = [_]u32{ 10, 11, 12, 13, 14, 15 };
    var why: kl.Refusal = .{};

    var equal = try kl.compareDumps(std.testing.allocator, ref, same, &ids, 4, &NEVER, &why);
    defer equal.deinit(std.testing.allocator);
    try std.testing.expectEqual(@as(usize, 5), equal.rows.len);
    try std.testing.expectEqual(@as(f64, 0), equal.mean_kl);
    try std.testing.expectEqual(@as(f64, 0), equal.peak_kl);
    try std.testing.expectEqual(@as(f64, 1), equal.top1_match_rate);
    try std.testing.expectEqual(@as(u64, 0), equal.missing_support_count);

    var r = try kl.compareDumps(std.testing.allocator, ref, changed, &ids, 4, &NEVER, &why);
    defer r.deinit(std.testing.allocator);
    try std.testing.expect(r.peak_kl > 0);
    try std.testing.expectEqual(@as(u32, 2), r.worst[0]);
    try std.testing.expectApproxEqAbs(r.peak_kl / 5, r.mean_kl, 1e-15);
    try std.testing.expectApproxEqAbs(0.8 * r.peak_kl, r.p95_kl, 1e-12);
    try std.testing.expectApproxEqAbs(0.96 * r.peak_kl, r.p99_kl, 1e-12);

    // Both reports say what the number is not.
    var out: std.Io.Writer.Allocating = .init(arena);
    try kl.writeJson(&out.writer, &r);
    const json = try std.json.parseFromSlice(std.json.Value, arena, out.written(), .{});
    const o = json.value.object;
    try std.testing.expectEqualStrings(kl.ESTIMATOR, o.get("estimator").?.string);
    try std.testing.expectEqual(false, o.get("full_vocabulary_kld").?.bool);
    try std.testing.expectEqualStrings(kl.NOTE, o.get("note").?.string);
    try std.testing.expectEqual(@as(i64, 5), o.get("tokens_compared").?.integer);
    try std.testing.expectEqual(@as(i64, 4), o.get("top_k").?.integer);
    try std.testing.expectEqual(r.peak_kl, o.get("peak_kl").?.float);
    const worst = o.get("worst").?.array.items[0].object;
    try std.testing.expectEqual(@as(i64, 2), worst.get("row").?.integer);
    try std.testing.expectEqual(@as(i64, 12), worst.get("token").?.integer);
    out.clearRetainingCapacity();
    try kl.writeText(&out.writer, &r);
    try std.testing.expect(std.mem.indexOf(u8, out.written(), kl.NOTE) != null);
    try std.testing.expect(std.mem.indexOf(u8, qs.cli.USAGE, kl.NOTE) != null);
}

test "kl-eval refuses dumps that cannot be compared" {
    var d = try Dir.init();
    defer d.deinit();
    var arena_state = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    const ref = try d.join(arena, "ref.bin");
    try writeDump(arena, ref, 5, VOCAB, 0);
    const few = try d.join(arena, "few.bin");
    try writeDump(arena, few, 4, VOCAB, 0);
    const many = try d.join(arena, "many.bin");
    try writeDump(arena, many, 6, VOCAB, 0);
    const wide = try d.join(arena, "wide.bin");
    try writeDump(arena, wide, 5, VOCAB + 1, 0);
    const mixed = try d.join(arena, "mixed.bin");
    try writeDump(arena, mixed, 2, VOCAB, 0);
    try writeDump(arena, mixed, 3, VOCAB + 1, 0);
    const empty = try d.join(arena, "empty.bin");
    try d.write("empty.bin", "");
    const whole = try d.tmp.dir.readFileAlloc(std.testing.io, "ref.bin", arena, .limited(1 << 20));
    const cut = try d.join(arena, "cut.bin");
    try d.write("cut.bin", whole[0 .. whole.len - 1]);
    const cut_header = try d.join(arena, "cut-header.bin");
    try d.write("cut-header.bin", whole[0..10]);
    const other = try d.join(arena, "other.bin");
    try d.write("other.bin", "not a dump of any logits");

    const ids = [_]u32{ 1, 2, 3, 4, 5, 6 };
    const cases = [_]struct { path: []const u8, why: []const u8, k: u32 = 4 }{
        .{ .path = few, .why = "wrote 4 rows of logits, not 5" },
        .{ .path = many, .why = "wrote more than 5 rows of logits" },
        .{ .path = wide, .why = "the vocabulary sizes differ: " },
        .{ .path = mixed, .why = "logits (InvalidFormat)" },
        .{ .path = empty, .why = "wrote 0 rows of logits, not 5" },
        .{ .path = cut, .why = "logits (InvalidFormat)" },
        .{ .path = cut_header, .why = "logits (InvalidFormat)" },
        .{ .path = other, .why = "logits (InvalidFormat)" },
        .{ .path = "/nonexistent/dump.bin", .why = "logits (NotFound)" },
        .{ .path = ref, .why = "--top-k 8 is not below the vocabulary size 8", .k = VOCAB },
    };
    for (cases) |c| {
        for ([_][2][]const u8{ .{ ref, c.path }, .{ c.path, ref } }) |pair| {
            var why: kl.Refusal = .{};
            try std.testing.expectError(error.Refused, kl.compareDumps(std.testing.allocator, pair[0], pair[1], &ids, c.k, &NEVER, &why));
            errdefer std.debug.print("got: {s}\n", .{why.message()});
            try std.testing.expect(std.mem.indexOf(u8, why.message(), c.why) != null);
        }
    }
}

test "kl-eval command line" {
    const gpa = std.testing.allocator;
    const cmd = try qs.cli.parseCommand(&.{ "kl-eval", "--model", "m", "--engine", "e", "--ref-model", "r", "--ref-engine-options", "{}", "--tokens", "8", "--json" });
    const k = cmd.kl_eval;
    try std.testing.expectEqual(@as(?u32, 8), k.tokens);
    try std.testing.expect(k.json and k.top_k == null);
    const cand = try k.cand.serverArgv(gpa, "qsrv");
    defer gpa.free(cand);
    try std.testing.expectEqualDeep(@as([]const []const u8, &.{ "qsrv", "--model", "m", "--engine", "e" }), cand);
    // The reference takes the candidate's engine, but not its options.
    const ref = try k.ref.serverArgv(gpa, "qsrv");
    defer gpa.free(ref);
    try std.testing.expectEqualDeep(@as([]const []const u8, &.{ "qsrv", "--model", "r", "--engine", "e", "--engine-options", "{}" }), ref);

    const both = [_][]const u8{ "--model", "m", "--ref-model", "r" };
    const cases = [_]struct { args: []const []const u8, err: anyerror }{
        .{ .args = &.{ "--model", "m" }, .err = error.MissingModel },
        .{ .args = &.{ "--ref-model", "r" }, .err = error.MissingModel },
        .{ .args = &(both ++ [_][]const u8{ "--model", "x" }), .err = error.DuplicateFlag },
        .{ .args = &(both ++ [_][]const u8{ "--json", "--json" }), .err = error.DuplicateFlag },
        .{ .args = &(both ++ [_][]const u8{ "--tokens", "1" }), .err = error.InvalidValue },
        .{ .args = &(both ++ [_][]const u8{ "--tokens", "1025" }), .err = error.InvalidValue },
        .{ .args = &(both ++ [_][]const u8{ "--top-k", "0" }), .err = error.InvalidValue },
        .{ .args = &(both ++ [_][]const u8{ "--out", "" }), .err = error.InvalidValue },
        .{ .args = &(both ++ [_][]const u8{"--out"}), .err = error.MissingValue },
        .{ .args = &(both ++ [_][]const u8{ "--port", "1" }), .err = error.UnknownFlag },
        .{ .args = &(both ++ [_][]const u8{"x"}), .err = error.UnexpectedPositional },
    };
    for (cases) |c| try std.testing.expectError(c.err, qs.cli.parseKlEvalArgs(c.args));
}

const TOKENS = 6;
const REQUEST_LIMIT_MS = 20_000;
const REQ_FMT = "qsrv: req id=1 cached_tokens={d} prompt_tokens={d} completion_tokens=1 drafted=0";

/// The child of one side: it writes its prepared dump where it was told to, logs its port, keeps its pid, and writes the
/// request line on SIGTERM.
const CHILD =
    \\side=$1
    \\while [ $# -gt 0 ]; do [ "$1" = --prompt-logits-dump ] && dump=$2; shift; done
    \\echo $$ > "$side/pid"
    \\cp "$side/dump.bin" "$dump"
    \\trap 'cat "$side/req" >&2; exit 0' TERM
    \\echo "qsrv: start listening=127.0.0.1:$(cat "$side/port")" >&2
    \\while :; do sleep 0.05; done
;

/// The HTTP side of both children: it runs in the test and keeps every request.
const Http = struct {
    server: std.Io.net.Server,
    arena: Allocator,
    /// The replies to /tokenize, in order.
    tokenize: []const []const u8,
    /// The status and body of the reply to /v1/completions; null: no reply until the client leaves.
    completion: ?struct { status: []const u8, body: []const u8 },
    tokenized: usize = 0,
    prompts: std.ArrayList([]const u8) = .empty,
    waiting: std.atomic.Value(bool) = .init(false),
    done: std.atomic.Value(bool) = .init(false),

    fn serve(self: *Http) void {
        while (!self.done.load(.acquire)) {
            const conn = self.server.accept(std.testing.io) catch return;
            defer conn.close(std.testing.io);
            self.answer(conn) catch {};
        }
    }

    fn answer(self: *Http, conn: std.Io.net.Stream) !void {
        const io = std.testing.io;
        var rbuf: [8192]u8 = undefined;
        var r = conn.reader(io, &rbuf);
        var req: std.ArrayList(u8) = .empty;
        var need: usize = std.math.maxInt(usize);
        while (req.items.len < need) {
            try r.interface.fillMore();
            try req.appendSlice(self.arena, r.interface.buffered());
            r.interface.toss(r.interface.buffered().len);
            const sep = std.mem.indexOf(u8, req.items, "\r\n\r\n") orelse continue;
            const key = "Content-Length: ";
            const at = std.mem.indexOf(u8, req.items[0..sep], key);
            const len = if (at) |a| try std.fmt.parseInt(usize, std.mem.sliceTo(req.items[a + key.len ..], '\r'), 10) else 0;
            need = sep + 4 + len;
        }
        var status: []const u8 = "200 OK";
        var body: []const u8 = "{\"status\":\"ok\"}";
        if (std.mem.startsWith(u8, req.items, "POST /tokenize ")) {
            body = self.tokenize[self.tokenized];
            self.tokenized += 1;
        } else if (std.mem.startsWith(u8, req.items, "POST /v1/completions ")) {
            try self.prompts.append(self.arena, req.items[std.mem.indexOf(u8, req.items, "\r\n\r\n").? + 4 ..]);
            const c = self.completion orelse {
                self.waiting.store(true, .release);
                try r.interface.fillMore();
                return;
            };
            status = c.status;
            body = c.body;
        }
        var wbuf: [512]u8 = undefined;
        var w = conn.writer(io, &wbuf);
        try w.interface.print("HTTP/1.1 {s}\r\nContent-Length: {d}\r\nConnection: close\r\n\r\n{s}", .{ status, body.len, body });
        try w.interface.flush();
    }
};

const IDS = "{\"tokens\":[1,3,5,7,9,11,13,15]}";

const Setup = struct {
    ref_bump: f32 = 0,
    cand_bump: f32 = 0,
    top_k: u32 = 4,
    tokenize: []const []const u8 = &.{ IDS, IDS },
    completion: @FieldType(Http, "completion") = .{ .status = "200 OK", .body = "{}" },
    cand_cached: u32 = 0,
    cand_prompt_tokens: u32 = TOKENS,
    script: []const u8 = CHILD,
    tokens: u32 = TOKENS,
    out_name: ?[]const u8 = null,
    json: bool = false,
    /// Sets the cancel flag while the server holds the request.
    interrupt: bool = false,
};

const Result = struct {
    d: Dir,
    arena: std.heap.ArenaAllocator,
    err: ?anyerror,
    why: kl.Refusal = .{},
    out: []const u8,
    prompts: []const []const u8,

    fn deinit(self: *Result) void {
        self.arena.deinit();
        self.d.deinit();
    }
};

fn setCancel(http: *Http, cancel: *std.atomic.Value(bool)) void {
    while (!http.waiting.load(.acquire) and !http.done.load(.acquire)) std.testing.io.sleep(.fromMilliseconds(5), .awake) catch {};
    cancel.store(true, .release);
}

/// One whole run. In every case both children are gone and no temporary folder is left afterwards.
fn runWith(setup: Setup) !Result {
    const io = std.testing.io;
    var d = try Dir.init();
    errdefer d.deinit();
    var arena_state = std.heap.ArenaAllocator.init(std.testing.allocator);
    errdefer arena_state.deinit();
    const arena = arena_state.allocator();

    var addr: std.Io.net.IpAddress = .{ .ip4 = .loopback(0) };
    var http: Http = .{ .server = try addr.listen(io, .{}), .arena = arena, .tokenize = setup.tokenize, .completion = setup.completion };
    defer http.server.deinit(io);
    const port = http.server.socket.address.getPort();

    try d.write("child.sh", setup.script);
    const script = try d.join(arena, "child.sh");
    try d.tmp.dir.createDirPath(io, "tmp");
    const tmp_parent = try d.join(arena, "tmp");
    var argvs: [2][]const []const u8 = undefined;
    for ([_][]const u8{ "ref", "cand" }, &argvs) |side, *argv| {
        const cand = std.mem.eql(u8, side, "cand");
        try d.tmp.dir.createDirPath(io, side);
        const side_dir = try d.join(arena, side);
        try writeDump(arena, try std.fmt.allocPrint(arena, "{s}/dump.bin", .{side_dir}), TOKENS - 1, VOCAB, if (cand) setup.cand_bump else setup.ref_bump);
        try d.write(try std.fmt.allocPrint(arena, "{s}/port", .{side}), try std.fmt.allocPrint(arena, "{d}", .{port}));
        try d.write(try std.fmt.allocPrint(arena, "{s}/req", .{side}), try std.fmt.allocPrint(arena, REQ_FMT ++ "\n", .{
            if (cand) setup.cand_cached else 0,
            if (cand) setup.cand_prompt_tokens else TOKENS,
        }));
        argv.* = try arena.dupe([]const u8, &.{ "/bin/sh", script, side_dir });
    }

    const th = try std.Thread.spawn(.{}, Http.serve, .{&http});
    var cancel: std.atomic.Value(bool) = .init(false);
    const canceller = if (setup.interrupt) try std.Thread.spawn(.{}, setCancel, .{ &http, &cancel }) else null;
    var out: std.Io.Writer.Allocating = .init(arena);
    var err_out: std.Io.Writer.Allocating = .init(arena);
    var result: Result = .{ .d = d, .arena = undefined, .err = null, .out = "", .prompts = &.{} };
    kl.run(io, std.testing.allocator, .{
        .ref_argv = argvs[0],
        .cand_argv = argvs[1],
        .tokens = setup.tokens,
        .top_k = setup.top_k,
        .json = setup.json,
        .out_path = if (setup.out_name) |n| try d.join(arena, n) else null,
        .tmp_parent = tmp_parent,
        .timing = .{ .health_polls = 40, .health_sleep_ms = 50, .health_poll_ms = 1000, .request_idle_ms = REQUEST_LIMIT_MS, .stop_wait_ms = 3000, .mem_interval_ms = 0 },
    }, &cancel, &out.writer, &err_out.writer, &result.why) catch |err| {
        result.err = err;
    };
    http.done.store(true, .release);
    // One connection wakes the accept.
    const wake: std.Io.net.IpAddress = .{ .ip4 = .loopback(port) };
    if (wake.connect(io, .{ .mode = .stream })) |c| c.close(io) else |_| {}
    th.join();
    if (canceller) |c| c.join();

    var left = try d.tmp.dir.openDir(io, "tmp", .{ .iterate = true });
    defer left.close(io);
    var it = left.iterate();
    try std.testing.expect(try it.next(io) == null);
    for ([_][]const u8{ "ref/pid", "cand/pid" }) |name| {
        const text = d.tmp.dir.readFileAlloc(io, name, arena, .limited(32)) catch |err| switch (err) {
            error.FileNotFound => continue,
            else => return err,
        };
        const pid = try std.fmt.parseInt(std.posix.pid_t, std.mem.trim(u8, text, "\n"), 10);
        try std.testing.expectError(error.ProcessNotFound, std.posix.kill(pid, .CONT));
    }
    result.out = out.written();
    result.prompts = http.prompts.items;
    result.arena = arena_state;
    return result;
}

fn expectRefused(setup: Setup, want: []const u8) !void {
    var r = try runWith(setup);
    defer r.deinit();
    errdefer std.debug.print("got {?}: {s}\n", .{ r.err, r.why.message() });
    try std.testing.expectEqual(@as(?anyerror, error.Refused), r.err);
    try std.testing.expect(std.mem.indexOf(u8, r.why.message(), want) != null);
    try std.testing.expectEqualStrings("", r.out);
}

test "kl-eval run: two equal children give 0, and both get the same ids as their prompt" {
    var r = try runWith(.{ .json = true, .out_name = "report.json" });
    defer r.deinit();
    errdefer std.debug.print("got {?}: {s}\n", .{ r.err, r.why.message() });
    try std.testing.expectEqual(@as(?anyerror, null), r.err);
    const arena = r.arena.allocator();
    const v = try std.json.parseFromSlice(std.json.Value, arena, r.out, .{});
    try std.testing.expectEqual(@as(i64, 0), v.value.object.get("peak_kl").?.integer);
    try std.testing.expectEqual(@as(i64, 1), v.value.object.get("top1_match_rate").?.integer);
    try std.testing.expectEqual(@as(i64, TOKENS - 1), v.value.object.get("tokens_compared").?.integer);
    try std.testing.expectEqualStrings(r.out, try r.d.tmp.dir.readFileAlloc(std.testing.io, "report.json", arena, .limited(1 << 20)));

    try std.testing.expectEqual(@as(usize, 2), r.prompts.len);
    try std.testing.expectEqualStrings(r.prompts[0], r.prompts[1]);
    try std.testing.expect(std.mem.indexOf(u8, r.prompts[0], "\"prompt\":[1,3,5,7,9,11],") != null);
}

test "kl-eval run: a planted change shows at its row" {
    var r = try runWith(.{ .cand_bump = 0.5 });
    defer r.deinit();
    errdefer std.debug.print("got {?}: {s}\n", .{ r.err, r.why.message() });
    try std.testing.expectEqual(@as(?anyerror, null), r.err);
    try std.testing.expect(std.mem.indexOf(u8, r.out, "|---:|---:|---:|---:|---:|\n| 2 | 5 | ") != null);
}

test "kl-eval run: refusals print no numbers and leave no child and no folder" {
    try expectRefused(.{ .tokenize = &.{ IDS, "{\"tokens\":[1,3,5,7,9,11,13,14]}" } }, "different token ids");
    try expectRefused(.{ .tokenize = &.{"{\"tokens\":[1,2]}"} }, "the text has 2 tokens, below --tokens 6");
    try expectRefused(.{ .tokenize = &.{"{}"} }, "the reference's /tokenize reply has no token ids");
    try expectRefused(.{ .cand_cached = 4 }, "the candidate: the cache served 4 prompt tokens");
    try expectRefused(.{ .cand_prompt_tokens = TOKENS + 1 }, "the candidate read 7 prompt tokens, not the 6");
    try expectRefused(.{ .completion = .{ .status = "500 Internal Server Error", .body = "{\"error\":\"returns only the last row\"}" } }, "status 500: {\"error\":\"returns only the last row\"}");
    try expectRefused(.{ .tokens = TOKENS - 1, .cand_prompt_tokens = TOKENS - 1 }, "the reference read 6 prompt tokens, not the 5");
    try expectRefused(.{ .out_name = "child.sh" }, "exists");
}

test "kl-eval run: a reference that cannot be used is refused before the candidate starts" {
    const cases = [_]struct { setup: Setup, why: []const u8 }{
        .{ .setup = .{ .ref_bump = std.math.nan(f32) }, .why = "the reference's logit of token 3 in row 2 is nan" },
        .{ .setup = .{ .top_k = VOCAB }, .why = "--top-k 8 is not below the vocabulary size 8" },
    };
    for (cases) |c| {
        var r = try runWith(c.setup);
        defer r.deinit();
        try std.testing.expectEqual(@as(?anyerror, error.Refused), r.err);
        try std.testing.expectEqualStrings(c.why, r.why.message());
        try r.d.tmp.dir.access(std.testing.io, "ref/pid", .{});
        try std.testing.expectError(error.FileNotFound, r.d.tmp.dir.access(std.testing.io, "cand/pid", .{}));
    }
}

test "kl-eval run: a child that dies, and an interrupt during the request" {
    try expectRefused(.{ .script = "echo 'no model' >&2; exit 3" }, "the reference: server died");
    const io = std.testing.io;
    const start = std.Io.Clock.awake.now(io).nanoseconds;
    try expectRefused(.{ .completion = null, .interrupt = true }, "interrupted");
    // The interrupt ends the request, not the request's own limit.
    try std.testing.expect(std.Io.Clock.awake.now(io).nanoseconds - start < REQUEST_LIMIT_MS * std.time.ns_per_ms);
}
