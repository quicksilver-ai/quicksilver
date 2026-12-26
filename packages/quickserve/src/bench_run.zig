// SPDX-License-Identifier: Apache-2.0

//! One `qsrv bench` run, ported from the shared harness's run1: a fresh `qsrv` server child, one request.
//!
//! 1. Start the child (this same executable, with the bench's server flags, `--served-model-name qsrv --host 127.0.0.1 --port 0`) and read
//!    its log from a pipe.
//! 2. Take the port from its `qsrv: start listening=` line, then poll `GET /health` until it answers `"status":"ok"`
//!    (at most `HEALTH_POLLS` polls, one every `HEALTH_POLL_MS`).
//! 3. Measured runs only: the cool gate (bench_cool.zig).
//! 4. Send the request and time it on the client (bench_stream.zig).
//! 5. Stop the child (SIGTERM) and read its `qsrv: req` line: 0 cached tokens, the draft counts and the peak memory.

const std = @import("std");
const bench_stream = @import("bench_stream.zig");
const bench_cool = @import("bench_cool.zig");

const Allocator = std.mem.Allocator;

pub const HEALTH_POLLS: u32 = 400;
pub const HEALTH_POLL_MS: i64 = 1000;
pub const LISTEN_WAIT_MS: i64 = 600_000;
pub const COOL_TARGET_C: f64 = 40;
pub const COOL_MAX_WAIT_S: f64 = 900;
pub const COOL_INTERVAL_S: f64 = 10;

pub const ReqLine = struct {
    cached_tokens: ?u64 = null,
    prompt_tokens: ?u64 = null,
    completion_tokens: ?u64 = null,
    rounds: ?u64 = null,
    drafted: ?u64 = null,
    accepted: ?u64 = null,
    peak_bytes: ?u64 = null,
    spec_mode: []const u8 = "",
};

/// Parses the last `qsrv: req ` line of a server log (the harness's parse_run.py qsrv branch).
pub fn parseLastReqLine(log: []const u8) ?ReqLine {
    var last: ?[]const u8 = null;
    var it = std.mem.splitScalar(u8, log, '\n');
    while (it.next()) |l| {
        if (std.mem.startsWith(u8, l, "qsrv: req ")) last = l;
    }
    const line = last orelse return null;
    var out: ReqLine = .{};
    var kv_it = std.mem.tokenizeScalar(u8, line["qsrv: req ".len..], ' ');
    while (kv_it.next()) |kv| {
        const eq = std.mem.indexOfScalar(u8, kv, '=') orelse continue;
        const k = kv[0..eq];
        const v = std.mem.trim(u8, kv[eq + 1 ..], "\r");
        const num = std.fmt.parseInt(u64, v, 10) catch null;
        if (std.mem.eql(u8, k, "cached_tokens")) out.cached_tokens = num;
        if (std.mem.eql(u8, k, "prompt_tokens")) out.prompt_tokens = num;
        if (std.mem.eql(u8, k, "completion_tokens")) out.completion_tokens = num;
        if (std.mem.eql(u8, k, "rounds")) out.rounds = num;
        if (std.mem.eql(u8, k, "drafted")) out.drafted = num;
        if (std.mem.eql(u8, k, "accepted")) out.accepted = num;
        if (std.mem.eql(u8, k, "peak_bytes")) out.peak_bytes = num;
        if (std.mem.eql(u8, k, "spec_mode")) out.spec_mode = v;
    }
    return out;
}

/// The harness's hit rate: accepted / drafted, in %, when the server drafted.
pub fn hitPct(r: ReqLine) ?f64 {
    const d = r.drafted orelse return null;
    const a = r.accepted orelse return null;
    if (d == 0) return null;
    return 100.0 * @as(f64, @floatFromInt(a)) / @as(f64, @floatFromInt(d));
}

/// The port of the `qsrv: start listening=<host>:<port>` line, once the log has it.
pub fn parseListenPort(log: []const u8) ?u16 {
    const key = "qsrv: start listening=";
    const at = std.mem.indexOf(u8, log, key) orelse return null;
    const rest = log[at + key.len ..];
    const eol = std.mem.indexOfScalar(u8, rest, '\n') orelse return null;
    const hostport = std.mem.trim(u8, rest[0..eol], "\r ");
    const colon = std.mem.lastIndexOfScalar(u8, hostport, ':') orelse return null;
    return std.fmt.parseInt(u16, hostport[colon + 1 ..], 10) catch null;
}

pub const Measured = struct {
    result: bench_stream.Result,
    req: ReqLine,
    cool: ?bench_cool.GateResult,
    load_s: f64,
};

pub const RunOutcome = struct {
    /// Null when the run counts; else the plain reason it does not.
    why: ?[]u8 = null,
    measured: ?Measured = null,
    log: []u8 = &.{},

    pub fn deinit(self: *RunOutcome, gpa: Allocator) void {
        if (self.why) |w| gpa.free(w);
        gpa.free(self.log);
    }
};

const LogSink = struct {
    gpa: Allocator,
    io: std.Io,
    mu: std.Io.Mutex = .init,
    buf: std.ArrayList(u8) = .empty,
    closed: bool = false,

    fn append(self: *LogSink, bytes: []const u8) void {
        self.mu.lockUncancelable(self.io);
        defer self.mu.unlock(self.io);
        self.buf.appendSlice(self.gpa, bytes) catch {};
    }

    fn snapshot(self: *LogSink, gpa: Allocator) ![]u8 {
        self.mu.lockUncancelable(self.io);
        defer self.mu.unlock(self.io);
        return gpa.dupe(u8, self.buf.items);
    }

    fn isClosed(self: *LogSink) bool {
        self.mu.lockUncancelable(self.io);
        defer self.mu.unlock(self.io);
        return self.closed;
    }
};

fn drainPipe(io: std.Io, file: std.Io.File, sink: *LogSink) void {
    var rbuf: [4096]u8 = undefined;
    var r = file.reader(io, &rbuf);
    var tmp: [4096]u8 = undefined;
    while (true) {
        const n = r.interface.readSliceShort(&tmp) catch break;
        if (n == 0) break;
        sink.append(tmp[0..n]);
    }
    sink.mu.lockUncancelable(io);
    sink.closed = true;
    sink.mu.unlock(io);
}

fn fail(gpa: Allocator, comptime fmt: []const u8, args: anytype) ![]u8 {
    return std.fmt.allocPrint(gpa, fmt, args);
}

fn nowNs(io: std.Io) u64 {
    return @intCast(std.Io.Clock.awake.now(io).nanoseconds);
}

fn sleepMs(io: std.Io, ms: i64) void {
    io.sleep(std.Io.Duration.fromMilliseconds(ms), .awake) catch {};
}

pub const RunSpec = struct {
    /// argv[0] is this executable; the rest are the server flags.
    server_argv: []const []const u8,
    body: []const u8,
    measured: bool,
    cool_gate: bool = true,
};

/// Runs one fresh server and one request. Never returns an error for a run that does not count: that is `why`.
pub fn runOne(io: std.Io, gpa: Allocator, spec: RunSpec, progress: anytype) !RunOutcome {
    var argv: std.ArrayList([]const u8) = .empty;
    defer argv.deinit(gpa);
    try argv.appendSlice(gpa, spec.server_argv);
    try argv.appendSlice(gpa, &.{ "--served-model-name", bench_stream.SERVED_MODEL, "--host", "127.0.0.1", "--port", "0" });

    const t_spawn = nowNs(io);
    var child = std.process.spawn(io, .{
        .argv = argv.items,
        .stdin = .ignore,
        .stdout = .ignore,
        .stderr = .pipe,
    }) catch |err| {
        return .{ .why = try fail(gpa, "could not start the server ({s})", .{@errorName(err)}) };
    };
    var sink: LogSink = .{ .gpa = gpa, .io = io };
    defer sink.buf.deinit(gpa);
    const reader_thread = std.Thread.spawn(.{}, drainPipe, .{ io, child.stderr.?, &sink }) catch |err| {
        child.kill(io);
        return .{ .why = try fail(gpa, "could not read the server log ({s})", .{@errorName(err)}) };
    };
    var stopped = false;
    defer if (!stopped) {
        child.kill(io);
        reader_thread.join();
    };

    var out: RunOutcome = .{};
    errdefer out.deinit(gpa);

    // 2. Port, then /health.
    const port: u16 = blk: {
        var waited: i64 = 0;
        while (waited < LISTEN_WAIT_MS) : (waited += 100) {
            const snap = try sink.snapshot(gpa);
            defer gpa.free(snap);
            if (parseListenPort(snap)) |p| break :blk p;
            if (sink.isClosed()) {
                out.why = try fail(gpa, "the server exited before it listened (see its log)", .{});
                return finishRun(io, gpa, &child, reader_thread, &sink, &stopped, out);
            }
            sleepMs(io, 100);
        }
        out.why = try fail(gpa, "the server did not listen within {d} s", .{@divTrunc(LISTEN_WAIT_MS, 1000)});
        return finishRun(io, gpa, &child, reader_thread, &sink, &stopped, out);
    };
    var polls: u32 = 0;
    while (true) : (polls += 1) {
        if (polls >= HEALTH_POLLS) {
            out.why = try fail(gpa, "/health did not answer ok within {d} polls", .{HEALTH_POLLS});
            return finishRun(io, gpa, &child, reader_thread, &sink, &stopped, out);
        }
        if (healthOk(io, gpa, port)) break;
        sleepMs(io, HEALTH_POLL_MS);
    }
    const load_s = @as(f64, @floatFromInt(nowNs(io) - t_spawn)) / 1e9;

    // 3. Cool gate (measured runs).
    var cool: ?bench_cool.GateResult = null;
    if (spec.measured and spec.cool_gate) {
        progress.state("cooling to 40 C");
        const g = bench_cool.gate(io, COOL_TARGET_C, COOL_MAX_WAIT_S, COOL_INTERVAL_S) catch {
            out.why = try fail(gpa, "the cool gate has no temperature reader on this system", .{});
            return finishRun(io, gpa, &child, reader_thread, &sink, &stopped, out);
        };
        if (g.outcome == .noread) {
            out.why = try fail(gpa, "the cool gate did not run: no sensor gave a reading", .{});
            return finishRun(io, gpa, &child, reader_thread, &sink, &stopped, out);
        }
        cool = g;
    }

    // 4. The request.
    progress.state("measuring");
    var stream = bench_stream.Stream.init(gpa, 0);
    defer stream.deinit();
    const req_err = sendChat(io, gpa, port, spec.body, &stream);
    const t_end = nowNs(io);
    if (req_err) |e| {
        out.why = try fail(gpa, "the request failed ({s})", .{@errorName(e)});
        return finishRun(io, gpa, &child, reader_thread, &sink, &stopped, out);
    }
    var why_buf: [320]u8 = undefined;
    if (stream.why(&why_buf)) |w| {
        out.why = try gpa.dupe(u8, w);
        return finishRun(io, gpa, &child, reader_thread, &sink, &stopped, out);
    }
    const result = stream.finish(t_end);

    // 5. Stop the server, then read its request line.
    var finished = try finishRun(io, gpa, &child, reader_thread, &sink, &stopped, out);
    errdefer finished.deinit(gpa);
    const req = parseLastReqLine(finished.log) orelse {
        finished.why = try fail(gpa, "the server log has no 'qsrv: req' line", .{});
        return finished;
    };
    if (req.cached_tokens) |c| {
        if (c != 0) {
            finished.why = try fail(gpa, "the cache served {d} prompt tokens (must be 0)", .{c});
            return finished;
        }
    } else {
        finished.why = try fail(gpa, "the 'qsrv: req' line has no cached_tokens", .{});
        return finished;
    }
    finished.measured = .{ .result = result, .req = req, .cool = cool, .load_s = load_s };
    return finished;
}

fn finishRun(
    io: std.Io,
    gpa: Allocator,
    child: *std.process.Child,
    reader_thread: std.Thread,
    sink: *LogSink,
    stopped: *bool,
    out: RunOutcome,
) !RunOutcome {
    var o = out;
    if (child.id) |pid| std.posix.kill(pid, .TERM) catch {};
    _ = child.wait(io) catch {};
    reader_thread.join();
    stopped.* = true;
    o.log = try sink.snapshot(gpa);
    return o;
}

fn healthOk(io: std.Io, gpa: Allocator, port: u16) bool {
    const addr = std.Io.net.IpAddress{ .ip4 = .loopback(port) };
    const s = addr.connect(io, .{ .mode = .stream }) catch return false;
    defer s.close(io);
    var wbuf: [256]u8 = undefined;
    var w = s.writer(io, &wbuf);
    w.interface.print("GET /health HTTP/1.1\r\nHost: 127.0.0.1:{d}\r\nConnection: close\r\n\r\n", .{port}) catch return false;
    w.interface.flush() catch return false;
    var rbuf: [1024]u8 = undefined;
    var r = s.reader(io, &rbuf);
    var all: std.ArrayList(u8) = .empty;
    defer all.deinit(gpa);
    var tmp: [512]u8 = undefined;
    while (all.items.len < 8192) {
        const n = r.interface.readSliceShort(&tmp) catch break;
        if (n == 0) break;
        all.appendSlice(gpa, tmp[0..n]) catch return false;
    }
    if (!std.mem.startsWith(u8, all.items, "HTTP/1.1 200")) return false;
    return healthBodyOk(all.items);
}

/// The harness's ready rule: the body holds `"status":"ok"` (spaces allowed around the colon).
pub fn healthBodyOk(resp: []const u8) bool {
    const at = std.mem.indexOf(u8, resp, "\"status\"") orelse return false;
    var rest = resp[at + "\"status\"".len ..];
    rest = std.mem.trimStart(u8, rest, " \t");
    if (rest.len == 0 or rest[0] != ':') return false;
    rest = std.mem.trimStart(u8, rest[1..], " \t");
    return std.mem.startsWith(u8, rest, "\"ok\"");
}

/// Sends the chat request and feeds the decoded event stream into `stream`, with arrival times relative to the
/// moment the request is sent.
fn sendChat(io: std.Io, gpa: Allocator, port: u16, body: []const u8, stream: *bench_stream.Stream) ?anyerror {
    const addr = std.Io.net.IpAddress{ .ip4 = .loopback(port) };
    const s = addr.connect(io, .{ .mode = .stream }) catch |e| return e;
    defer s.close(io);
    var wbuf: [4096]u8 = undefined;
    var w = s.writer(io, &wbuf);
    const t0 = nowNs(io);
    stream.t0_ns = t0;
    w.interface.print(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1:{d}\r\nConnection: close\r\nContent-Type: application/json\r\nContent-Length: {d}\r\n\r\n",
        .{ port, body.len },
    ) catch |e| return e;
    w.interface.writeAll(body) catch |e| return e;
    w.interface.flush() catch |e| return e;

    var rbuf: [16384]u8 = undefined;
    var r = s.reader(io, &rbuf);
    var dec: ChunkedDecoder = .{};
    var head: std.ArrayList(u8) = .empty;
    defer head.deinit(gpa);
    var in_body = false;
    var tmp: [8192]u8 = undefined;
    var out_buf: [8192]u8 = undefined;
    while (!stream.done) {
        const n = r.interface.readSliceShort(&tmp) catch break;
        if (n == 0) break;
        const now = nowNs(io);
        var chunk: []const u8 = tmp[0..n];
        if (!in_body) {
            head.appendSlice(gpa, chunk) catch |e| return e;
            const sep = std.mem.indexOf(u8, head.items, "\r\n\r\n") orelse continue;
            const hdrs = head.items[0..sep];
            if (!std.mem.startsWith(u8, hdrs, "HTTP/1.1 200")) {
                const eol = std.mem.indexOf(u8, hdrs, "\r\n") orelse hdrs.len;
                stream.error_message = std.fmt.allocPrint(gpa, "HTTP status: {s}", .{hdrs[0..eol]}) catch null;
                return null;
            }
            dec.chunked = containsIgnoreCase(hdrs, "transfer-encoding: chunked");
            in_body = true;
            chunk = head.items[sep + 4 ..];
        }
        var off: usize = 0;
        while (off < chunk.len) {
            const step = dec.decode(chunk[off..], &out_buf);
            off += step.consumed;
            stream.feed(out_buf[0..step.produced], now) catch |e| return e;
            if (step.consumed == 0 and step.produced == 0) break;
        }
    }
    return null;
}

fn containsIgnoreCase(hay: []const u8, needle: []const u8) bool {
    if (needle.len > hay.len) return false;
    var i: usize = 0;
    while (i + needle.len <= hay.len) : (i += 1) {
        if (std.ascii.eqlIgnoreCase(hay[i .. i + needle.len], needle)) return true;
    }
    return false;
}

/// Incremental HTTP/1.1 chunked-transfer decoder (identity when `chunked` is false).
pub const ChunkedDecoder = struct {
    chunked: bool = false,
    state: enum { size, size_ext, size_lf, data, data_cr, data_lf, trailer, done } = .size,
    remaining: usize = 0,

    pub const Step = struct { consumed: usize, produced: usize };

    pub fn decode(self: *ChunkedDecoder, in: []const u8, out: []u8) Step {
        if (!self.chunked) {
            const n = @min(in.len, out.len);
            @memcpy(out[0..n], in[0..n]);
            return .{ .consumed = n, .produced = n };
        }
        var i: usize = 0;
        var o: usize = 0;
        while (i < in.len and o < out.len) {
            const b = in[i];
            switch (self.state) {
                .size => {
                    if (std.fmt.charToDigit(b, 16)) |d| {
                        self.remaining = self.remaining * 16 + d;
                    } else |_| {
                        self.state = if (b == '\r') .size_lf else .size_ext;
                    }
                    i += 1;
                },
                .size_ext => {
                    if (b == '\r') self.state = .size_lf;
                    i += 1;
                },
                .size_lf => {
                    i += 1;
                    self.state = if (self.remaining == 0) .trailer else .data;
                },
                .data => {
                    const n = @min(self.remaining, in.len - i, out.len - o);
                    @memcpy(out[o .. o + n], in[i .. i + n]);
                    i += n;
                    o += n;
                    self.remaining -= n;
                    if (self.remaining == 0) self.state = .data_cr;
                },
                .data_cr => {
                    i += 1;
                    self.state = .data_lf;
                },
                .data_lf => {
                    i += 1;
                    self.state = .size;
                },
                .trailer, .done => {
                    i = in.len;
                    self.state = .done;
                },
            }
        }
        return .{ .consumed = i, .produced = o };
    }
};
