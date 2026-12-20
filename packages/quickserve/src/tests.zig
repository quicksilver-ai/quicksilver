//! Headless CPU unit and loopback HTTP integration tests for `quickserve` (QS-1).
//! Zero GPU calls, zero model weights, zero external network access.

const std = @import("std");
const qe = @import("quickengine");
const qst = @import("quickstream");
const qs = @import("quickserve");

const testing = std.testing;
const Allocator = std.mem.Allocator;

// ── Deterministic Fake `quickengine.Engine` (Threading.own_thread) ──────────

const FakeEngineMode = enum {
    normal,
    split_utf8,
    stop_seq,
    busy,
    slow_stream,
    fail_midstream,
    overflow_burst,
};

const FakeJob = struct {
    id: u64,
    prompt_len: u32,
    max_tokens: u32,
    logprobs: u8,
    sink: qe.Sink,
    cancelled: bool = false,
};

const FakeEngineState = struct {
    gpa: Allocator,
    io: std.Io,
    caps: qe.Caps = .{
        .penalties = true,
        .logit_bias = true,
        .logprobs = true,
        .owns_tokenizer = true,
        .batches = true,
    },
    context_window: u32 = 128,
    vocab_size: u32 = 256,
    mode: FakeEngineMode = .normal,
    model_name: []const u8 = "fake-llm",

    // Last observed request sampling parameters (for assertion in tests).
    last_temp: f32 = -1,
    last_top_p: f32 = -1,
    last_top_k: u32 = 0,
    last_min_p: f32 = -1,
    last_seed: u64 = 0,
    last_seeded: bool = false,
    last_repeat_penalty: f32 = 0,
    last_freq_penalty: f32 = 0,
    last_pres_penalty: f32 = 0,
    last_bias_count: usize = 0,
    last_eos_count: usize = 0,
    last_max_tokens: u32 = 0,
    cancel_count: std.atomic.Value(u32) = .init(0),
    running_cancel_observed: std.atomic.Value(u32) = .init(0),
    finished_count: std.atomic.Value(u32) = .init(0),

    mu: std.Io.Mutex = .init,
    cond: std.Io.Condition = .init,
    closing: bool = false,
    running_job_id: ?u64 = null,
    running_cancelled: bool = false,
    jobs: std.ArrayList(FakeJob) = .empty,
    worker: ?std.Thread = null,

    // Token table:
    //   0..127 -> single ASCII byte
    //   200 -> "Hello"
    //   201 -> ", "
    //   202 -> "world"
    //   203 -> "!"
    //   204 -> first 2 bytes of 4-byte UTF-8 emoji U+1F600 (0xF0, 0x9F)
    //   205 -> last 2 bytes of 4-byte UTF-8 emoji U+1F600 (0x98, 0x80)
    //   206 -> "END"
    //   207 -> "TAIL"
    const emoji_hi = [_]u8{ 0xF0, 0x9F };
    const emoji_lo = [_]u8{ 0x98, 0x80 };
    const ascii_table: [128][1]u8 = blk: {
        var t: [128][1]u8 = undefined;
        for (0..128) |i| t[i] = .{@intCast(i)};
        break :blk t;
    };

    fn tokenBytesLookup(tok: u32) []const u8 {
        if (tok < 128) return &ascii_table[tok];
        return switch (tok) {
            200 => "Hello",
            201 => ", ",
            202 => "world",
            203 => "!",
            204 => &emoji_hi,
            205 => &emoji_lo,
            206 => "END",
            207 => "TAIL",
            else => "?",
        };
    }

    fn workerMain(self: *FakeEngineState) void {
        while (true) {
            self.mu.lockUncancelable(self.io);
            while (self.jobs.items.len == 0 and !self.closing) {
                self.cond.waitUncancelable(self.io, &self.mu);
            }
            if (self.jobs.items.len == 0 and self.closing) {
                self.mu.unlock(self.io);
                return;
            }
            const job = self.jobs.orderedRemove(0);
            self.running_job_id = job.id;
            self.running_cancelled = job.cancelled;
            self.mu.unlock(self.io);

            self.runJob(job);

            self.mu.lockUncancelable(self.io);
            self.running_job_id = null;
            self.running_cancelled = false;
            self.mu.unlock(self.io);
        }
    }

    fn isJobCancelled(self: *FakeEngineState, id: u64) bool {
        self.mu.lockUncancelable(self.io);
        defer self.mu.unlock(self.io);
        if (self.closing) return true;
        if (self.running_job_id == id and self.running_cancelled) return true;
        for (self.jobs.items) |j| {
            if (j.id == id and j.cancelled) return true;
        }
        return false;
    }

    fn runJob(self: *FakeEngineState, job: FakeJob) void {
        if (job.cancelled) {
            const fin: qe.Event = .{
                .kind = .finished,
                .reason = .cancelled,
                .prompt_tokens = job.prompt_len,
            };
            _ = job.sink.event(job.sink.ctx, job.id, &fin);
            _ = self.finished_count.fetchAdd(1, .acq_rel);
            return;
        }

        const pre: qe.Event = .{
            .kind = .prefilled,
            .prompt_tokens = job.prompt_len,
        };
        if (job.sink.event(job.sink.ctx, job.id, &pre) == .stop) {
            const fin: qe.Event = .{
                .kind = .finished,
                .reason = .stop,
                .prompt_tokens = job.prompt_len,
            };
            _ = job.sink.event(job.sink.ctx, job.id, &fin);
            _ = self.finished_count.fetchAdd(1, .acq_rel);
            return;
        }

        if (self.mode == .fail_midstream) {
            const fin: qe.Event = .{
                .kind = .finished,
                .reason = .failed,
                .verdict = qe.Verdict.refuse(.failed, "simulated engine fault"),
                .prompt_tokens = job.prompt_len,
            };
            _ = job.sink.event(job.sink.ctx, job.id, &fin);
            _ = self.finished_count.fetchAdd(1, .acq_rel);
            return;
        }

        if (self.mode == .overflow_burst) {
            var burst: [qs.stream_bridge.RING_CAPACITY + 76]u32 = @splat(200);
            const ev: qe.Event = .{
                .kind = .tokens,
                .tokens = qe.span(u32, &burst),
            };
            _ = job.sink.event(job.sink.ctx, job.id, &ev);
            const fin: qe.Event = .{
                .kind = .finished,
                .reason = .stop,
                .prompt_tokens = job.prompt_len,
            };
            _ = job.sink.event(job.sink.ctx, job.id, &fin);
            _ = self.finished_count.fetchAdd(1, .acq_rel);
            return;
        }

        const seq: []const u32 = switch (self.mode) {
            .normal => &.{ 200, 201, 202, 203 },
            .split_utf8 => &.{ 200, 204, 205, 203 },
            .stop_seq => &.{ 200, 201, 206, 207, 207, 207, 207, 207, 207, 207, 207, 207, 207, 207, 207 },
            .slow_stream => &.{ 200, 201, 202, 203, 200, 201, 202, 203, 200, 201, 202, 203 },
            else => &.{ 200, 203 },
        };

        var emitted: u32 = 0;
        var reason: qe.Reason = .stop;
        for (seq) |tok| {
            if (emitted >= job.max_tokens) {
                reason = .length;
                break;
            }
            if (self.mode == .slow_stream) {
                self.io.sleep(std.Io.Duration.fromMilliseconds(10), .awake) catch {};
            } else if (self.mode == .stop_seq and emitted >= 3) {
                self.io.sleep(std.Io.Duration.fromMilliseconds(5), .awake) catch {};
            }
            if (self.isJobCancelled(job.id)) {
                _ = self.running_cancel_observed.fetchAdd(1, .acq_rel);
                reason = .cancelled;
                break;
            }
            const t_arr = [_]u32{tok};
            const top_arr = [_]qe.Bias{.{ .token = tok, .bias = -0.25 }};
            const lp_arr = [_]qe.Logprob{.{
                .token = tok,
                .logprob = -0.25,
                .top = qe.span(qe.Bias, &top_arr),
            }};
            const ev: qe.Event = .{
                .kind = .tokens,
                .tokens = qe.span(u32, &t_arr),
                .logprobs = if (job.logprobs > 0) qe.span(qe.Logprob, &lp_arr) else .{},
            };
            emitted += 1;
            if (job.sink.event(job.sink.ctx, job.id, &ev) == .stop) {
                _ = self.running_cancel_observed.fetchAdd(1, .acq_rel);
                reason = .stop;
                break;
            }
        }
        if (emitted >= job.max_tokens and emitted < seq.len) {
            reason = .length;
        }

        const fin: qe.Event = .{
            .kind = .finished,
            .reason = reason,
            .prompt_tokens = job.prompt_len,
        };
        _ = job.sink.event(job.sink.ctx, job.id, &fin);
        _ = self.finished_count.fetchAdd(1, .acq_rel);
    }
};

// Thread-local/global pointer for fake engine open hook in single-test invocations.
var g_fake_state: ?*FakeEngineState = null;

fn fakeProbe(_: qe.Str, _: qe.Str, _: *qe.Verdict) callconv(.c) bool {
    return true;
}

fn fakeLoadBytes(_: *const qe.Open, bytes: *u64) callconv(.c) qe.Verdict {
    bytes.* = 1024;
    return qe.Verdict.ok;
}

fn fakeOpen(_: *const qe.Open, info: *qe.Info, out: *qe.Verdict) callconv(.c) ?*anyopaque {
    const st = g_fake_state orelse {
        out.* = qe.Verdict.refuse(.failed, "fake state not configured");
        return null;
    };
    st.worker = std.Thread.spawn(.{}, FakeEngineState.workerMain, .{st}) catch {
        out.* = qe.Verdict.refuse(.failed, "spawn failed");
        return null;
    };
    const fake_eos = [_]u32{255};
    info.* = .{
        .name = qe.Str.of(st.model_name),
        .version = qe.Str.of("0.1.0"),
        .caps = st.caps,
        .threading = .own_thread,
        .context_window = st.context_window,
        .max_concurrent = 8,
        .embedding_dims = 0,
        .eos = qe.span(u32, &fake_eos),
        .startup = qe.Str.of("fake"),
        .vocab_size = st.vocab_size,
    };
    out.* = qe.Verdict.ok;
    return @ptrCast(st);
}

fn fakeClose(e: *anyopaque) callconv(.c) void {
    const st: *FakeEngineState = @ptrCast(@alignCast(e));
    st.mu.lockUncancelable(st.io);
    st.closing = true;
    st.cond.broadcast(st.io);
    st.mu.unlock(st.io);
    if (st.worker) |w| {
        w.join();
        st.worker = null;
    }
    st.jobs.deinit(st.gpa);
}

fn fakeSubmit(e: *anyopaque, id: u64, r: *const qe.Request, sink: qe.Sink) callconv(.c) qe.Verdict {
    const st: *FakeEngineState = @ptrCast(@alignCast(e));
    if (st.mode == .busy) {
        return qe.Verdict.refuse(.busy, "fake engine busy");
    }
    st.mu.lockUncancelable(st.io);
    defer st.mu.unlock(st.io);

    st.last_temp = r.sampling.temperature;
    st.last_top_p = r.sampling.top_p;
    st.last_top_k = r.sampling.top_k;
    st.last_min_p = r.sampling.min_p;
    st.last_seed = r.sampling.seed;
    st.last_seeded = r.sampling.seeded;
    st.last_repeat_penalty = r.sampling.repeat_penalty;
    st.last_freq_penalty = r.sampling.frequency_penalty;
    st.last_pres_penalty = r.sampling.presence_penalty;
    st.last_bias_count = r.sampling.logit_bias.len;
    st.last_eos_count = r.eos.len;
    st.last_max_tokens = r.max_tokens;

    st.jobs.append(st.gpa, .{
        .id = id,
        .prompt_len = @intCast(r.prompt.len),
        .max_tokens = r.max_tokens,
        .logprobs = r.logprobs,
        .sink = sink,
    }) catch return qe.Verdict.refuse(.failed, "oom");
    st.cond.signal(st.io);
    return qe.Verdict.ok;
}

fn fakeCancel(e: *anyopaque, id: u64) callconv(.c) void {
    const st: *FakeEngineState = @ptrCast(@alignCast(e));
    _ = st.cancel_count.fetchAdd(1, .acq_rel);
    st.mu.lockUncancelable(st.io);
    defer st.mu.unlock(st.io);
    if (st.running_job_id == id) {
        st.running_cancelled = true;
    }
    for (st.jobs.items) |*j| {
        if (j.id == id) j.cancelled = true;
    }
}

fn fakeStatus(_: *anyopaque, out: *qe.Status) callconv(.c) void {
    out.* = .{};
}

fn fakeMemory(_: *anyopaque, out: *qe.Memory) callconv(.c) void {
    out.* = .{};
}

fn fakeTokenize(_: *anyopaque, text: qe.Str, _: bool, out: [*]u32, cap: usize) callconv(.c) usize {
    const bytes = qe.items(u8, text);
    const n = bytes.len;
    if (n <= cap) {
        for (bytes, 0..) |b, i| {
            out[i] = @as(u32, b & 0x7f);
        }
    }
    return n;
}

fn fakeTokenBytes(_: *anyopaque, token: u32) callconv(.c) qe.Str {
    return qe.Str.of(FakeEngineState.tokenBytesLookup(token));
}

const fake_engine_table: qe.Engine = .{
    .probe = fakeProbe,
    .load_bytes = fakeLoadBytes,
    .open = fakeOpen,
    .close = fakeClose,
    .submit = fakeSubmit,
    .cancel = fakeCancel,
    .step = null,
    .status = fakeStatus,
    .memory = fakeMemory,
    .report_json = null,
    .trim = null,
    .media_rows = null,
    .embed = null,
    .decide = null,
    .tokenize = fakeTokenize,
    .token_bytes = fakeTokenBytes,
    .chat_template = null,
    .render = null,
    .admission = null,
    .context_for = null,
};

// ── Minimal HTTP/1.1 Loopback Client Helper for Tests ───────────────────────

const RawHttpResponse = struct {
    status: u16,
    headers: []u8,
    body: []u8,

    fn deinit(self: *RawHttpResponse, gpa: Allocator) void {
        gpa.free(self.headers);
        gpa.free(self.body);
    }
};

fn decodeChunkedBody(gpa: Allocator, raw: []const u8) ![]u8 {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(gpa);
    var pos: usize = 0;
    while (pos < raw.len) {
        const line_end = std.mem.indexOfPos(u8, raw, pos, "\r\n") orelse break;
        const size_str = std.mem.trim(u8, raw[pos..line_end], " \t");
        const chunk_len = try std.fmt.parseInt(usize, size_str, 16);
        pos = line_end + 2;
        if (chunk_len == 0) break;
        if (pos + chunk_len > raw.len) return error.TruncatedChunk;
        try out.appendSlice(gpa, raw[pos .. pos + chunk_len]);
        pos += chunk_len + 2; // skip trailing \r\n
    }
    return out.toOwnedSlice(gpa);
}

fn containsIgnoreCase(haystack: []const u8, needle: []const u8) bool {
    if (needle.len == 0) return true;
    if (needle.len > haystack.len) return false;
    var i: usize = 0;
    while (i + needle.len <= haystack.len) : (i += 1) {
        if (std.ascii.eqlIgnoreCase(haystack[i .. i + needle.len], needle)) return true;
    }
    return false;
}

fn sendRawHttp(
    gpa: Allocator,
    io: std.Io,
    port: u16,
    method: []const u8,
    path: []const u8,
    body: ?[]const u8,
    auth_bearer: ?[]const u8,
) !RawHttpResponse {
    const addr = std.Io.net.IpAddress{ .ip4 = .loopback(port) };
    const stream = try addr.connect(io, .{ .mode = .stream });
    defer stream.close(io);

    var wbuf: [4096]u8 = undefined;
    var sw = stream.writer(io, &wbuf);
    try sw.interface.print("{s} {s} HTTP/1.1\r\nHost: 127.0.0.1:{d}\r\nConnection: close\r\n", .{ method, path, port });
    if (auth_bearer) |tok| {
        try sw.interface.print("Authorization: Bearer {s}\r\n", .{tok});
    }
    if (body) |b| {
        try sw.interface.print("Content-Type: application/json\r\nContent-Length: {d}\r\n\r\n", .{b.len});
        try sw.interface.writeAll(b);
    } else {
        try sw.interface.writeAll("\r\n");
    }
    try sw.interface.flush();

    var rbuf: [4096]u8 = undefined;
    var sr = stream.reader(io, &rbuf);
    var all: std.ArrayList(u8) = .empty;
    defer all.deinit(gpa);
    var tmp: [2048]u8 = undefined;
    while (true) {
        const n = sr.interface.readSliceShort(&tmp) catch break;
        if (n == 0) break;
        try all.appendSlice(gpa, tmp[0..n]);
    }

    const sep = std.mem.indexOf(u8, all.items, "\r\n\r\n") orelse return error.MalformedResponse;
    const hdrs = all.items[0..sep];
    const raw_body = all.items[sep + 4 ..];

    const first_line_end = std.mem.indexOf(u8, hdrs, "\r\n") orelse hdrs.len;
    const status_line = hdrs[0..first_line_end];
    var sp = std.mem.splitScalar(u8, status_line, ' ');
    _ = sp.next();
    const code_str = sp.next() orelse return error.MalformedResponse;
    const status = try std.fmt.parseInt(u16, code_str, 10);

    const is_chunked = containsIgnoreCase(hdrs, "transfer-encoding: chunked");
    const decoded_body = if (is_chunked)
        try decodeChunkedBody(gpa, raw_body)
    else
        try gpa.dupe(u8, raw_body);

    return .{
        .status = status,
        .headers = try gpa.dupe(u8, hdrs),
        .body = decoded_body,
    };
}

// ── Unit Tests ───────────────────────────────────────────────────────────────

test "cli: parses valid flags and rejects invalid/duplicate/missing flags" {
    const ok = try qs.cli.parseArgs(&.{
        "--model",             "/tmp/m",
        "--engine",            "builtin",
        "--host",              "0.0.0.0",
        "--port",              "9090",
        "--served-model-name", "demo",
        "--context",           "4096",
        "--max-concurrent",    "4",
        "--max-connections",   "16",
        "--max-body-bytes",    "1048576",
        "--api-key",           "secret",
    });
    try testing.expect(!ok.help);
    try testing.expectEqualStrings("/tmp/m", ok.model_dir);
    try testing.expectEqual(@as(u16, 9090), ok.port);
    try testing.expectEqualStrings("demo", ok.served_model_name.?);
    try testing.expectEqual(@as(u32, 4096), ok.context);
    try testing.expectEqual(@as(u32, 16), ok.max_connections);
    try testing.expectEqual(@as(usize, 1048576), ok.max_body_bytes);
    try testing.expectEqualStrings("secret", ok.api_key.?);

    const help = try qs.cli.parseArgs(&.{"--help"});
    try testing.expect(help.help);

    try testing.expectError(error.MissingModel, qs.cli.parseArgs(&.{}));
    try testing.expectError(error.UnknownFlag, qs.cli.parseArgs(&.{ "--model", "m", "--bogus", "1" }));
    try testing.expectError(error.MissingValue, qs.cli.parseArgs(&.{"--model"}));
    try testing.expectError(error.InvalidValue, qs.cli.parseArgs(&.{ "--model", "m", "--port", "abc" }));
    try testing.expectError(error.InvalidValue, qs.cli.parseArgs(&.{ "--model", "m", "--max-connections", "0" }));
    try testing.expectError(error.DuplicateFlag, qs.cli.parseArgs(&.{ "--model", "a", "--model", "b" }));
    try testing.expectError(error.UnexpectedPositional, qs.cli.parseArgs(&.{"pos"}));
}

test "engine_host: rejects invalid ABI version and size" {
    var bad_ver = fake_engine_table;
    bad_ver.version = 99;
    try testing.expectError(
        error.InvalidEngineAbi,
        qs.EngineHost.open(testing.allocator, &bad_ver, .{ .model_dir = "x" }, 0, null),
    );

    var bad_sz = fake_engine_table;
    bad_sz.size = 8;
    try testing.expectError(
        error.InvalidEngineAbi,
        qs.EngineHost.open(testing.allocator, &bad_sz, .{ .model_dir = "x" }, 0, null),
    );
}

test "stream_bridge: ring overflow returns Action.stop without blocking" {
    var bridge = qs.RequestBridge.init(testing.io, null);
    const s = bridge.sink();

    // Fill the ring past RING_CAPACITY without popping -> must return .stop and set overflowed.
    var stopped = false;
    var i: usize = 0;
    while (i < qs.stream_bridge.RING_CAPACITY + 4) : (i += 1) {
        const tok = [_]u32{@intCast(i & 0x7f)};
        const ev: qe.Event = .{ .kind = .tokens, .tokens = qe.span(u32, &tok) };
        if (s.event(s.ctx, 1, &ev) == .stop) {
            stopped = true;
            break;
        }
    }
    try testing.expect(stopped);
    try testing.expect(bridge.overflowed.load(.acquire));

    const fin: qe.Event = .{ .kind = .finished, .reason = .stop };
    _ = s.event(s.ctx, 1, &fin);
    const term = bridge.waitFinished();
    try testing.expect(term.overflowed);
}

// ── Loopback HTTP Integration Tests ──────────────────────────────────────────

test "http: /health, /v1/models, /v1/completions non-streaming, sampling params, echo, logprobs" {
    const gpa = testing.allocator;
    const io = testing.io;

    var fake: FakeEngineState = .{ .gpa = gpa, .io = io, .mode = .normal };
    g_fake_state = &fake;
    defer g_fake_state = null;

    var host = try qs.EngineHost.open(gpa, &fake_engine_table, .{
        .model_dir = "synthetic-model",
        .served_model_name = "test-model",
    }, 1700000000, null);
    defer host.close();

    var tok = try qs.Tokenizer.init(gpa, &host, "nonexistent-dir-never-opened");
    defer tok.deinit();

    var srv = try qs.HttpServer.bind(gpa, io, &host, &tok, .{
        .host = "127.0.0.1",
        .port = 0,
        .max_body_bytes = 2048,
    });
    const port = srv.boundPort();

    const srv_thread = try std.Thread.spawn(.{}, qs.HttpServer.serve, .{&srv});
    defer {
        srv.stop();
        srv_thread.join();
        srv.deinit();
    }

    // 1. GET /health
    {
        var r = try sendRawHttp(gpa, io, port, "GET", "/health", null, null);
        defer r.deinit(gpa);
        try testing.expectEqual(@as(u16, 200), r.status);
        try testing.expect(std.mem.indexOf(u8, r.body, "\"status\":\"ok\"") != null);
    }

    // 2. GET /v1/models and /v1/models/{id}
    {
        var r = try sendRawHttp(gpa, io, port, "GET", "/v1/models", null, null);
        defer r.deinit(gpa);
        try testing.expectEqual(@as(u16, 200), r.status);
        try testing.expect(std.mem.indexOf(u8, r.body, "\"id\":\"test-model\"") != null);

        var r2 = try sendRawHttp(gpa, io, port, "GET", "/v1/models/test-model", null, null);
        defer r2.deinit(gpa);
        try testing.expectEqual(@as(u16, 200), r2.status);
        try testing.expect(std.mem.indexOf(u8, r2.body, "\"object\":\"model\"") != null);

        var r3 = try sendRawHttp(gpa, io, port, "GET", "/v1/models/missing", null, null);
        defer r3.deinit(gpa);
        try testing.expectEqual(@as(u16, 404), r3.status);
    }

    // 3. POST /v1/completions with sampling settings, echo, and logprobs
    {
        const req_json =
            \\{"model":"test-model","prompt":"Hi:","max_tokens":10,"temperature":0.25,"top_p":0.9,"top_k":40,"min_p":0.05,"seed":42,"presence_penalty":0.5,"frequency_penalty":0.25,"repetition_penalty":1.1,"logit_bias":{"200":1.5},"logprobs":1,"echo":true}
        ;
        var r = try sendRawHttp(gpa, io, port, "POST", "/v1/completions", req_json, null);
        defer r.deinit(gpa);
        try testing.expectEqual(@as(u16, 200), r.status);
        try testing.expect(std.mem.indexOf(u8, r.body, "\"text\":\"Hi:Hello, world!\"") != null);
        try testing.expect(std.mem.indexOf(u8, r.body, "\"finish_reason\":\"stop\"") != null);
        try testing.expect(std.mem.indexOf(u8, r.body, "\"token_logprobs\":[-0.25") != null);
        try testing.expect(std.mem.indexOf(u8, r.body, "\"prompt_tokens\":3") != null);
        try testing.expect(std.mem.indexOf(u8, r.body, "\"completion_tokens\":4") != null);

        // Confirm parameters crossed the ABI accurately.
        try testing.expectApproxEqAbs(@as(f32, 0.25), fake.last_temp, 1e-5);
        try testing.expectApproxEqAbs(@as(f32, 0.9), fake.last_top_p, 1e-5);
        try testing.expectEqual(@as(u32, 40), fake.last_top_k);
        try testing.expectApproxEqAbs(@as(f32, 0.05), fake.last_min_p, 1e-5);
        try testing.expect(fake.last_seeded);
        try testing.expectEqual(@as(u64, 42), fake.last_seed);
        try testing.expectApproxEqAbs(@as(f32, 0.5), fake.last_pres_penalty, 1e-5);
        try testing.expectApproxEqAbs(@as(f32, 0.25), fake.last_freq_penalty, 1e-5);
        try testing.expectApproxEqAbs(@as(f32, 1.1), fake.last_repeat_penalty, 1e-5);
        try testing.expectEqual(@as(usize, 1), fake.last_bias_count);
        try testing.expectEqual(@as(usize, 1), fake.last_eos_count);
    }

    // 4. Validation & fail-closed error paths
    {
        // Wrong model -> 404
        var r = try sendRawHttp(gpa, io, port, "POST", "/v1/completions", "{\"model\":\"wrong\",\"prompt\":\"a\"}", null);
        defer r.deinit(gpa);
        try testing.expectEqual(@as(u16, 404), r.status);

        // Invalid temperature -> 400
        var r2 = try sendRawHttp(gpa, io, port, "POST", "/v1/completions", "{\"model\":\"test-model\",\"prompt\":\"a\",\"temperature\":-0.1}", null);
        defer r2.deinit(gpa);
        try testing.expectEqual(@as(u16, 400), r2.status);

        // n != 1 -> 400
        var r3 = try sendRawHttp(gpa, io, port, "POST", "/v1/completions", "{\"model\":\"test-model\",\"prompt\":\"a\",\"n\":2}", null);
        defer r3.deinit(gpa);
        try testing.expectEqual(@as(u16, 400), r3.status);

        // Context length exceeded -> 400 context_length_exceeded
        var r4 = try sendRawHttp(gpa, io, port, "POST", "/v1/completions", "{\"model\":\"test-model\",\"prompt\":\"abcd\",\"max_tokens\":200}", null);
        defer r4.deinit(gpa);
        try testing.expectEqual(@as(u16, 400), r4.status);
        try testing.expect(std.mem.indexOf(u8, r4.body, "context_length_exceeded") != null);

        // Oversized body (> 2048 bytes) via Content-Length -> 413
        const big_body = try gpa.alloc(u8, 3000);
        defer gpa.free(big_body);
        @memset(big_body, 'a');
        var r5 = try sendRawHttp(gpa, io, port, "POST", "/v1/completions", big_body, null);
        defer r5.deinit(gpa);
        try testing.expectEqual(@as(u16, 413), r5.status);

        // Oversized chunked body (> 2048 bytes) without Content-Length -> 413
        {
            const addr = std.Io.net.IpAddress{ .ip4 = .loopback(port) };
            const cs = try addr.connect(io, .{ .mode = .stream });
            defer cs.close(io);
            var cwbuf: [4096]u8 = undefined;
            var csw = cs.writer(io, &cwbuf);
            csw.interface.print(
                "POST /v1/completions HTTP/1.1\r\nHost: 127.0.0.1:{d}\r\nConnection: close\r\nTransfer-Encoding: chunked\r\nContent-Type: application/json\r\n\r\nbb8\r\n{s}\r\n0\r\n\r\n",
                .{ port, big_body },
            ) catch {};
            csw.interface.flush() catch {};

            var crbuf: [1024]u8 = undefined;
            var csr = cs.reader(io, &crbuf);
            var resp_bytes: std.ArrayList(u8) = .empty;
            defer resp_bytes.deinit(gpa);
            var tmp_chunk: [512]u8 = undefined;
            while (true) {
                const rn = csr.interface.readSliceShort(&tmp_chunk) catch break;
                if (rn == 0) break;
                try resp_bytes.appendSlice(gpa, tmp_chunk[0..rn]);
            }
            try testing.expect(std.mem.indexOf(u8, resp_bytes.items, "413 Payload Too Large") != null);
        }

        // Stop sequence bounds: >4 stops and empty stop strings -> 400
        var r_stop_many = try sendRawHttp(gpa, io, port, "POST", "/v1/completions", "{\"model\":\"test-model\",\"prompt\":\"a\",\"stop\":[\"1\",\"2\",\"3\",\"4\",\"5\"]}", null);
        defer r_stop_many.deinit(gpa);
        try testing.expectEqual(@as(u16, 400), r_stop_many.status);

        var r_stop_empty_str = try sendRawHttp(gpa, io, port, "POST", "/v1/completions", "{\"model\":\"test-model\",\"prompt\":\"a\",\"stop\":\"\"}", null);
        defer r_stop_empty_str.deinit(gpa);
        try testing.expectEqual(@as(u16, 400), r_stop_empty_str.status);

        var r_stop_empty_arr = try sendRawHttp(gpa, io, port, "POST", "/v1/completions", "{\"model\":\"test-model\",\"prompt\":\"a\",\"stop\":[\"\"]}", null);
        defer r_stop_empty_arr.deinit(gpa);
        try testing.expectEqual(@as(u16, 400), r_stop_empty_arr.status);

        // Unknown route -> 404, wrong method -> 405
        var r6 = try sendRawHttp(gpa, io, port, "GET", "/v1/nope", null, null);
        defer r6.deinit(gpa);
        try testing.expectEqual(@as(u16, 404), r6.status);

        var r7 = try sendRawHttp(gpa, io, port, "GET", "/v1/completions", null, null);
        defer r7.deinit(gpa);
        try testing.expectEqual(@as(u16, 405), r7.status);

        // /v1/chat/completions fails closed in QS-1 -> 501
        var r8 = try sendRawHttp(gpa, io, port, "POST", "/v1/chat/completions", "{}", null);
        defer r8.deinit(gpa);
        try testing.expectEqual(@as(u16, 501), r8.status);
    }
}

test "http: SSE streaming with split UTF-8, stop sequence, and stream_options.include_usage" {
    const gpa = testing.allocator;
    const io = testing.io;

    var fake: FakeEngineState = .{ .gpa = gpa, .io = io, .mode = .split_utf8 };
    g_fake_state = &fake;
    defer g_fake_state = null;

    var host = try qs.EngineHost.open(gpa, &fake_engine_table, .{
        .model_dir = "m",
        .served_model_name = "utf8-model",
    }, 1700000000, null);
    defer host.close();

    var tok = try qs.Tokenizer.init(gpa, &host, "nonexistent-dir-never-opened");
    defer tok.deinit();

    var srv = try qs.HttpServer.bind(gpa, io, &host, &tok, .{ .host = "127.0.0.1", .port = 0 });
    const port = srv.boundPort();
    const srv_thread = try std.Thread.spawn(.{}, qs.HttpServer.serve, .{&srv});
    defer {
        srv.stop();
        srv_thread.join();
        srv.deinit();
    }

    // 1. Split 4-byte emoji across two tokens in SSE stream + include_usage
    {
        const req_json =
            \\{"model":"utf8-model","prompt":"go","stream":true,"stream_options":{"include_usage":true}}
        ;
        var r = try sendRawHttp(gpa, io, port, "POST", "/v1/completions", req_json, null);
        defer r.deinit(gpa);
        try testing.expectEqual(@as(u16, 200), r.status);
        try testing.expect(containsIgnoreCase(r.headers, "text/event-stream"));
        // Must contain intact UTF-8 emoji U+1F600 and zero replacement chars.
        try testing.expect(std.mem.indexOf(u8, r.body, "\xF0\x9F\x98\x80") != null);
        try testing.expect(std.mem.indexOf(u8, r.body, "\xEF\xBF\xBD") == null);
        try testing.expect(std.mem.indexOf(u8, r.body, "\"completion_tokens\":4") != null);
        try testing.expect(std.mem.indexOf(u8, r.body, "data: [DONE]\n\n") != null);
    }

    // 2. Stop sequence halts output cleanly before "END", omits "TAIL", and cancels the engine (SSE + non-streaming)
    fake.mode = .stop_seq;
    {
        const cancel_before = fake.running_cancel_observed.load(.acquire);
        const req_json =
            \\{"model":"utf8-model","prompt":"go","stream":true,"stop":["END"]}
        ;
        var r = try sendRawHttp(gpa, io, port, "POST", "/v1/completions", req_json, null);
        defer r.deinit(gpa);
        try testing.expectEqual(@as(u16, 200), r.status);
        try testing.expect(std.mem.indexOf(u8, r.body, "Hello") != null);
        try testing.expect(std.mem.indexOf(u8, r.body, "END") == null);
        try testing.expect(std.mem.indexOf(u8, r.body, "TAIL") == null);
        try testing.expect(std.mem.indexOf(u8, r.body, "\"finish_reason\":\"stop\"") != null);
        try testing.expect(std.mem.indexOf(u8, r.body, "data: [DONE]\n\n") != null);
        try testing.expect(fake.running_cancel_observed.load(.acquire) > cancel_before);
    }
    {
        const cancel_before = fake.running_cancel_observed.load(.acquire);
        const req_json =
            \\{"model":"utf8-model","prompt":"go","stream":false,"stop":["END"]}
        ;
        var r = try sendRawHttp(gpa, io, port, "POST", "/v1/completions", req_json, null);
        defer r.deinit(gpa);
        try testing.expectEqual(@as(u16, 200), r.status);
        try testing.expect(std.mem.indexOf(u8, r.body, "\"text\":\"Hello, \"") != null);
        try testing.expect(std.mem.indexOf(u8, r.body, "END") == null);
        try testing.expect(std.mem.indexOf(u8, r.body, "TAIL") == null);
        try testing.expect(std.mem.indexOf(u8, r.body, "\"finish_reason\":\"stop\"") != null);
        try testing.expect(fake.running_cancel_observed.load(.acquire) > cancel_before);
    }
}

test "http: capability refusal, busy 429, and Bearer api-key auth" {
    const gpa = testing.allocator;
    const io = testing.io;

    var fake: FakeEngineState = .{
        .gpa = gpa,
        .io = io,
        .caps = .{ .owns_tokenizer = true }, // penalties, logit_bias, logprobs all FALSE
    };
    g_fake_state = &fake;
    defer g_fake_state = null;

    var host = try qs.EngineHost.open(gpa, &fake_engine_table, .{
        .model_dir = "m",
        .served_model_name = "gated-model",
    }, 1700000000, null);
    defer host.close();

    var tok = try qs.Tokenizer.init(gpa, &host, "nonexistent-dir-never-opened");
    defer tok.deinit();

    var srv = try qs.HttpServer.bind(gpa, io, &host, &tok, .{
        .host = "127.0.0.1",
        .port = 0,
        .api_key = "top-secret-key",
    });
    const port = srv.boundPort();
    const srv_thread = try std.Thread.spawn(.{}, qs.HttpServer.serve, .{&srv});
    defer {
        srv.stop();
        srv_thread.join();
        srv.deinit();
    }

    // /health works without auth
    {
        var r = try sendRawHttp(gpa, io, port, "GET", "/health", null, null);
        defer r.deinit(gpa);
        try testing.expectEqual(@as(u16, 200), r.status);
    }
    // /v1/models requires auth
    {
        var r = try sendRawHttp(gpa, io, port, "GET", "/v1/models", null, null);
        defer r.deinit(gpa);
        try testing.expectEqual(@as(u16, 401), r.status);

        var r_bad = try sendRawHttp(gpa, io, port, "GET", "/v1/models", null, "wrong-key");
        defer r_bad.deinit(gpa);
        try testing.expectEqual(@as(u16, 401), r_bad.status);

        var r_ok = try sendRawHttp(gpa, io, port, "GET", "/v1/models", null, "top-secret-key");
        defer r_ok.deinit(gpa);
        try testing.expectEqual(@as(u16, 200), r_ok.status);
    }

    // Capability refusal: penalties unsupported -> 400
    {
        var r = try sendRawHttp(gpa, io, port, "POST", "/v1/completions", "{\"model\":\"gated-model\",\"prompt\":\"hi\",\"presence_penalty\":0.5}", "top-secret-key");
        defer r.deinit(gpa);
        try testing.expectEqual(@as(u16, 400), r.status);
        try testing.expect(std.mem.indexOf(u8, r.body, "unsupported_capability") != null);
    }

    // Capability refusal: logprobs unsupported -> 400
    {
        var r = try sendRawHttp(gpa, io, port, "POST", "/v1/completions", "{\"model\":\"gated-model\",\"prompt\":\"hi\",\"logprobs\":1}", "top-secret-key");
        defer r.deinit(gpa);
        try testing.expectEqual(@as(u16, 400), r.status);
        try testing.expect(std.mem.indexOf(u8, r.body, "unsupported_capability") != null);
    }

    // Engine busy -> 429
    fake.mode = .busy;
    {
        var r = try sendRawHttp(gpa, io, port, "POST", "/v1/completions", "{\"model\":\"gated-model\",\"prompt\":\"hi\"}", "top-secret-key");
        defer r.deinit(gpa);
        try testing.expectEqual(@as(u16, 429), r.status);
        try testing.expect(std.mem.indexOf(u8, r.body, "engine_busy") != null);
    }

    // Engine mid-stream failure -> 500 on non-streaming
    fake.mode = .fail_midstream;
    {
        var r = try sendRawHttp(gpa, io, port, "POST", "/v1/completions", "{\"model\":\"gated-model\",\"prompt\":\"hi\"}", "top-secret-key");
        defer r.deinit(gpa);
        try testing.expectEqual(@as(u16, 500), r.status);
        try testing.expect(std.mem.indexOf(u8, r.body, "engine_failed") != null);
    }

    // max_tokens truncation -> finish_reason == "length"
    fake.mode = .normal;
    {
        var r = try sendRawHttp(gpa, io, port, "POST", "/v1/completions", "{\"model\":\"gated-model\",\"prompt\":\"hi\",\"max_tokens\":2}", "top-secret-key");
        defer r.deinit(gpa);
        try testing.expectEqual(@as(u16, 200), r.status);
        try testing.expect(std.mem.indexOf(u8, r.body, "\"text\":\"Hello, \"") != null);
        try testing.expect(std.mem.indexOf(u8, r.body, "\"finish_reason\":\"length\"") != null);
    }
}

test "http: concurrent streaming requests and mid-stream disconnect cancellation (TSan-safe)" {
    const gpa = testing.allocator;
    const io = testing.io;

    var fake: FakeEngineState = .{ .gpa = gpa, .io = io, .mode = .slow_stream };
    g_fake_state = &fake;
    defer g_fake_state = null;

    var host = try qs.EngineHost.open(gpa, &fake_engine_table, .{
        .model_dir = "m",
        .served_model_name = "conc-model",
    }, 1700000000, null);
    defer host.close();

    var tok = try qs.Tokenizer.init(gpa, &host, "nonexistent-dir-never-opened");
    defer tok.deinit();

    var srv = try qs.HttpServer.bind(gpa, io, &host, &tok, .{
        .host = "127.0.0.1",
        .port = 0,
        .max_connections = 16,
    });
    const port = srv.boundPort();
    const srv_thread = try std.Thread.spawn(.{}, qs.HttpServer.serve, .{&srv});

    const ClientWorker = struct {
        fn runFull(alloc: Allocator, io_arg: std.Io, p: u16, ok_out: *std.atomic.Value(u32)) void {
            var r = sendRawHttp(alloc, io_arg, p, "POST", "/v1/completions", "{\"model\":\"conc-model\",\"prompt\":\"a\",\"stream\":true}", null) catch return;
            defer r.deinit(alloc);
            if (r.status == 200 and std.mem.indexOf(u8, r.body, "data: [DONE]\n\n") != null) {
                _ = ok_out.fetchAdd(1, .acq_rel);
            }
        }

        fn runDisconnect(io_arg: std.Io, p: u16) void {
            const addr = std.Io.net.IpAddress{ .ip4 = .loopback(p) };
            const stream = addr.connect(io_arg, .{ .mode = .stream }) catch return;
            var wbuf: [512]u8 = undefined;
            var sw = stream.writer(io_arg, &wbuf);
            const body = "{\"model\":\"conc-model\",\"prompt\":\"a\",\"stream\":true}";
            sw.interface.print(
                "POST /v1/completions HTTP/1.1\r\nHost: 127.0.0.1:{d}\r\nConnection: close\r\nContent-Type: application/json\r\nContent-Length: {d}\r\n\r\n{s}",
                .{ p, body.len, body },
            ) catch {
                stream.close(io_arg);
                return;
            };
            sw.interface.flush() catch {
                stream.close(io_arg);
                return;
            };
            // Read just enough to get response headers / first chunk, then abruptly drop TCP!
            var rbuf: [256]u8 = undefined;
            var sr = stream.reader(io_arg, &rbuf);
            _ = sr.interface.peekGreedy(1) catch {};
            stream.close(io_arg);
        }
    };

    var ok_count: std.atomic.Value(u32) = .init(0);
    var threads: [4]std.Thread = undefined;
    threads[0] = try std.Thread.spawn(.{}, ClientWorker.runFull, .{ gpa, io, port, &ok_count });
    threads[1] = try std.Thread.spawn(.{}, ClientWorker.runFull, .{ gpa, io, port, &ok_count });
    threads[2] = try std.Thread.spawn(.{}, ClientWorker.runDisconnect, .{ io, port });
    threads[3] = try std.Thread.spawn(.{}, ClientWorker.runDisconnect, .{ io, port });

    for (&threads) |t| t.join();

    srv.stop();
    srv_thread.join();
    srv.deinit();

    try testing.expectEqual(@as(u32, 2), ok_count.load(.acquire));
    // All 4 submitted jobs must deliver `finished`, and disconnect paths must invoke cancel.
    try testing.expectEqual(@as(u32, 4), fake.finished_count.load(.acquire));
    try testing.expect(fake.cancel_count.load(.acquire) >= 4);
}

test "http: ring overflow fails closed (500 non-streaming, error finish_reason on SSE)" {
    const gpa = testing.allocator;
    const io = testing.io;

    var fake: FakeEngineState = .{
        .gpa = gpa,
        .io = io,
        .mode = .overflow_burst,
        .context_window = 4096,
    };
    g_fake_state = &fake;
    defer g_fake_state = null;

    var host = try qs.EngineHost.open(gpa, &fake_engine_table, .{
        .model_dir = "m",
        .served_model_name = "ovf-model",
    }, 1700000000, null);
    defer host.close();

    var tok = try qs.Tokenizer.init(gpa, &host, "nonexistent");
    defer tok.deinit();

    var srv = try qs.HttpServer.bind(gpa, io, &host, &tok, .{ .host = "127.0.0.1", .port = 0 });
    const port = srv.boundPort();
    const srv_thread = try std.Thread.spawn(.{}, qs.HttpServer.serve, .{&srv});
    defer {
        srv.stop();
        srv_thread.join();
        srv.deinit();
    }

    // Non-streaming must return 500 stream_overflow (never 200 stop).
    {
        var r = try sendRawHttp(gpa, io, port, "POST", "/v1/completions", "{\"model\":\"ovf-model\",\"prompt\":\"go\",\"max_tokens\":2000}", null);
        defer r.deinit(gpa);
        try testing.expectEqual(@as(u16, 500), r.status);
        try testing.expect(std.mem.indexOf(u8, r.body, "stream_overflow") != null);
    }

    // Streaming SSE must emit finish_reason:"error" (never finish_reason:"stop").
    {
        var r = try sendRawHttp(gpa, io, port, "POST", "/v1/completions", "{\"model\":\"ovf-model\",\"prompt\":\"go\",\"max_tokens\":2000,\"stream\":true}", null);
        defer r.deinit(gpa);
        try testing.expectEqual(@as(u16, 200), r.status);
        try testing.expect(std.mem.indexOf(u8, r.body, "\"finish_reason\":\"error\"") != null);
        try testing.expect(std.mem.indexOf(u8, r.body, "\"finish_reason\":\"stop\"") == null);
    }
}

test "http: SSE streaming with logprobs emits token_logprobs and top_logprobs" {
    const gpa = testing.allocator;
    const io = testing.io;

    var fake: FakeEngineState = .{ .gpa = gpa, .io = io, .mode = .normal };
    g_fake_state = &fake;
    defer g_fake_state = null;

    var host = try qs.EngineHost.open(gpa, &fake_engine_table, .{
        .model_dir = "m",
        .served_model_name = "lp-model",
    }, 1700000000, null);
    defer host.close();

    var tok = try qs.Tokenizer.init(gpa, &host, "nonexistent");
    defer tok.deinit();

    var srv = try qs.HttpServer.bind(gpa, io, &host, &tok, .{ .host = "127.0.0.1", .port = 0 });
    const port = srv.boundPort();
    const srv_thread = try std.Thread.spawn(.{}, qs.HttpServer.serve, .{&srv});
    defer {
        srv.stop();
        srv_thread.join();
        srv.deinit();
    }

    var r = try sendRawHttp(gpa, io, port, "POST", "/v1/completions", "{\"model\":\"lp-model\",\"prompt\":\"hi\",\"stream\":true,\"logprobs\":2}", null);
    defer r.deinit(gpa);
    try testing.expectEqual(@as(u16, 200), r.status);
    try testing.expect(std.mem.indexOf(u8, r.body, "\"token_logprobs\":[-0.25]") != null);
    try testing.expect(std.mem.indexOf(u8, r.body, "\"top_logprobs\":[{\"Hello\":-0.25}]") != null);
}

test "http: max_connections returns 503, idle keep-alive and in-flight shutdown drain cleanly, 431 valid JSON" {
    const gpa = testing.allocator;
    const io = testing.io;

    var fake: FakeEngineState = .{ .gpa = gpa, .io = io, .mode = .slow_stream };
    g_fake_state = &fake;
    defer g_fake_state = null;

    var host = try qs.EngineHost.open(gpa, &fake_engine_table, .{
        .model_dir = "m",
        .served_model_name = "drain-model",
    }, 1700000000, null);
    defer host.close();

    var tok = try qs.Tokenizer.init(gpa, &host, "nonexistent");
    defer tok.deinit();

    // 1. max_connections=1 rejects 2nd connection with 503 AND idle keep-alive unblocks on stop()
    {
        var srv = try qs.HttpServer.bind(gpa, io, &host, &tok, .{
            .host = "127.0.0.1",
            .port = 0,
            .max_connections = 1,
        });
        const port = srv.boundPort();
        const srv_thread = try std.Thread.spawn(.{}, qs.HttpServer.serve, .{&srv});
        var srv_cleaned = false;
        defer if (!srv_cleaned) {
            srv.stop();
            srv_thread.join();
            srv.deinit();
        };

        // Client 1: open keep-alive connection, read 200 OK, and hold socket open idle.
        const addr = std.Io.net.IpAddress{ .ip4 = .loopback(port) };
        const ka_stream = try addr.connect(io, .{ .mode = .stream });
        defer ka_stream.close(io);
        var wbuf: [256]u8 = undefined;
        var sw = ka_stream.writer(io, &wbuf);
        try sw.interface.print("GET /health HTTP/1.1\r\nHost: 127.0.0.1:{d}\r\nConnection: keep-alive\r\n\r\n", .{port});
        try sw.interface.flush();

        var rbuf: [512]u8 = undefined;
        var sr = ka_stream.reader(io, &rbuf);
        const got = try sr.interface.peekGreedy(12);
        try testing.expect(std.mem.indexOf(u8, got, "200 OK") != null);

        // Client 2 while Client 1 holds the sole slot -> must receive 503 server_busy.
        var r503 = try sendRawHttp(gpa, io, port, "GET", "/health", null, null);
        defer r503.deinit(gpa);
        try testing.expectEqual(@as(u16, 503), r503.status);
        try testing.expect(std.mem.indexOf(u8, r503.body, "server_busy") != null);

        // Explicitly stop and drain BEFORE `ka_stream.close(io)` runs, proving an open
        // idle keep-alive socket unblocks promptly on shutdown.
        srv.stop();
        srv_thread.join();
        srv.deinit();
        srv_cleaned = true;
    }

    // 2. Shutdown with an in-flight slow streaming request cancels and drains cleanly, plus 431 JSON test.
    {
        var srv = try qs.HttpServer.bind(gpa, io, &host, &tok, .{
            .host = "127.0.0.1",
            .port = 0,
            .max_connections = 4,
        });
        const port = srv.boundPort();
        const srv_thread = try std.Thread.spawn(.{}, qs.HttpServer.serve, .{&srv});
        var srv2_cleaned = false;
        defer if (!srv2_cleaned) {
            srv.stop();
            srv_thread.join();
            srv.deinit();
        };

        // 431 oversized header returns valid complete JSON with exact Content-Length.
        {
            const addr = std.Io.net.IpAddress{ .ip4 = .loopback(port) };
            const s431 = try addr.connect(io, .{ .mode = .stream });
            defer s431.close(io);
            var w431_buf: [1024]u8 = undefined;
            var sw = s431.writer(io, &w431_buf);
            try sw.interface.print("GET /health HTTP/1.1\r\nHost: 127.0.0.1:{d}\r\nX-Big: ", .{port});
            const pad: [1024]u8 = @splat('A');
            for (0..20) |_| {
                sw.interface.writeAll(&pad) catch break;
            }
            sw.interface.writeAll("\r\n\r\n") catch {};
            sw.interface.flush() catch {};

            var r431_buf: [1024]u8 = undefined;
            var sr = s431.reader(io, &r431_buf);
            var all: std.ArrayList(u8) = .empty;
            defer all.deinit(gpa);
            var chunk: [512]u8 = undefined;
            while (true) {
                const rn = sr.interface.readSliceShort(&chunk) catch break;
                if (rn == 0) break;
                try all.appendSlice(gpa, chunk[0..rn]);
            }
            try testing.expect(std.mem.indexOf(u8, all.items, "431 Request Header Fields Too Large") != null);
            const sep = std.mem.indexOf(u8, all.items, "\r\n\r\n") orelse return error.MalformedResponse;
            const hdrs_431 = all.items[0..sep];
            const json_body = all.items[sep + 4 ..];
            var expected_cl_buf: [64]u8 = undefined;
            const expected_cl = try std.fmt.bufPrint(&expected_cl_buf, "content-length: {d}", .{json_body.len});
            try testing.expect(std.mem.endsWith(u8, hdrs_431, expected_cl));
            const parsed = try std.json.parseFromSlice(std.json.Value, gpa, json_body, .{});
            defer parsed.deinit();
            try testing.expect(parsed.value == .object);
        }

        // Start in-flight slow streaming request, read initial bytes, then call srv.stop().
        const addr = std.Io.net.IpAddress{ .ip4 = .loopback(port) };
        const st = try addr.connect(io, .{ .mode = .stream });
        defer st.close(io);
        var wbuf: [512]u8 = undefined;
        var sw = st.writer(io, &wbuf);
        const body = "{\"model\":\"drain-model\",\"prompt\":\"go\",\"stream\":true}";
        try sw.interface.print(
            "POST /v1/completions HTTP/1.1\r\nHost: 127.0.0.1:{d}\r\nConnection: close\r\nContent-Type: application/json\r\nContent-Length: {d}\r\n\r\n{s}",
            .{ port, body.len, body },
        );
        try sw.interface.flush();

        var rbuf: [512]u8 = undefined;
        var sr = st.reader(io, &rbuf);
        const first = try sr.interface.peekGreedy(1);
        try testing.expect(first.len > 0);

        srv.stop();
        srv_thread.join();
        srv.deinit();
        srv2_cleaned = true;
        try testing.expectEqual(@as(u32, 1), fake.finished_count.load(.acquire));
        try testing.expect(fake.running_cancel_observed.load(.acquire) >= 1);
    }
}

test "engine_host: tokenizeAlloc returns TokenizerOverflow cleanly without double-free" {
    const gpa = testing.allocator;
    const io = testing.io;

    var fake: FakeEngineState = .{ .gpa = gpa, .io = io, .context_window = 128 };
    g_fake_state = &fake;
    defer g_fake_state = null;

    var host = try qs.EngineHost.open(gpa, &fake_engine_table, .{ .model_dir = "m" }, 0, null);
    defer host.close();

    const oversized = try gpa.alloc(u8, 70_000);
    defer gpa.free(oversized);
    @memset(oversized, 'a');

    try testing.expectError(error.TokenizerOverflow, host.tokenizeAlloc(gpa, oversized, false));
}

test "stream_bridge: requestCancel causes Sink.event to return .stop" {
    var bridge = qs.stream_bridge.RequestBridge.init(testing.io, null);
    bridge.requestCancel();
    const s = bridge.sink();
    const toks = [_]u32{200};
    const ev: qe.Event = .{ .kind = .tokens, .tokens = qe.span(u32, &toks) };
    try testing.expectEqual(qe.Action.stop, s.event(s.ctx, 1, &ev));
}

// ── QS-2 Tokenizer Bridge Tests ──────────────────────────────────────────────

test "tokenizer: Caps.owns_tokenizer delegates to engine and never opens tokenizer.json" {
    const gpa = testing.allocator;
    const io = testing.io;

    var fake: FakeEngineState = .{ .gpa = gpa, .io = io, .caps = .{ .owns_tokenizer = true } };
    g_fake_state = &fake;
    defer g_fake_state = null;

    var host = try qs.EngineHost.open(gpa, &fake_engine_table, .{ .model_dir = "/definitely/missing/dir" }, 0, null);
    defer host.close();

    var tok = try qs.Tokenizer.init(gpa, &host, "/definitely/missing/dir");
    defer tok.deinit();
    try testing.expect(tok == .engine);

    const ids = try tok.encodeAlloc(gpa, "Hi", true);
    defer gpa.free(ids);
    try testing.expectEqualSlices(u32, &.{ 'H', 'i' }, ids);
    try testing.expectEqualStrings("Hello", tok.tokenBytes(200).?);
}

test "tokenizer: HF ByteLevel BPE round-trip, array merges, and special added tokens" {
    const gpa = testing.allocator;

    // Synthetic HF tokenizer.json covering ByteLevel ('Ġ' = U+0120 for space),
    // both string ("h e") and pair-array (["he", "ll"]) merges, and special added tokens.
    const fixture_full =
        \\{
        \\  "added_tokens": [
        \\    {"id": 100, "content": "<|im_start|>", "special": true, "lstrip": false, "rstrip": false},
        \\    {"id": 101, "content": "<|im_end|>", "special": true, "lstrip": true, "rstrip": false}
        \\  ],
        \\  "pre_tokenizer": {
        \\    "type": "Sequence",
        \\    "pretokenizers": [
        \\      {"type": "ByteLevel", "add_prefix_space": false, "use_regex": true}
        \\    ]
        \\  },
        \\  "decoder": {"type": "ByteLevel"},
        \\  "model": {
        \\    "type": "BPE",
        \\    "vocab": {
        \\      "h": 1, "e": 2, "l": 3, "o": 4, "w": 5, "r": 6, "d": 7,
        \\      "Ġ": 8, "<": 9, "|": 10, "i": 11, "m": 12, "_": 13, "s": 14, "t": 15, "a": 16, ">": 17, "n": 18,
        \\      "he": 20, "ll": 21, "hell": 22, "hello": 23,
        \\      "Ġw": 24, "Ġwo": 25, "Ġwor": 26, "Ġworl": 27, "Ġworld": 28
        \\    },
        \\    "merges": [
        \\      "h e",
        \\      "l l",
        \\      ["he", "ll"],
        \\      ["hell", "o"],
        \\      "Ġ w",
        \\      "Ġw o",
        \\      "Ġwo r",
        \\      "Ġwor l",
        \\      "Ġworl d"
        \\    ]
        \\  }
        \\}
    ;
    var hf = try qs.HfTokenizer.parseFromSlice(gpa, fixture_full);
    defer hf.deinit();

    // 1. With specials=true: added tokens matched, lstrip removes space before <|im_end|>
    const ids = try hf.encodeAlloc(gpa, "<|im_start|>hello world <|im_end|>", true);
    defer gpa.free(ids);
    try testing.expectEqualSlices(u32, &.{ 100, 23, 28, 101 }, ids);

    // 2. Decode round-trip via O(1) tokenBytes
    var decoded: std.ArrayList(u8) = .empty;
    defer decoded.deinit(gpa);
    for (ids) |id| {
        try decoded.appendSlice(gpa, hf.tokenBytes(id).?);
    }
    try testing.expectEqualStrings("<|im_start|>hello world<|im_end|>", decoded.items);

    // 3. With specials=false: "<|im_start|>" is NOT matched as special ID 100
    const no_spec = try hf.encodeAlloc(gpa, "<|im_start|>", false);
    defer gpa.free(no_spec);
    for (no_spec) |id| {
        try testing.expect(id != 100);
    }

    // 4. Exact Llama 3 Split + ByteLevel(use_regex=false) keeps "(foo" as one pre-token (Probe C),
    //    while arbitrary unrecognized Split regexes fail closed with UnsupportedPreTokenizer.
    const llama3_split =
        \\{
        \\  "pre_tokenizer": {
        \\    "type": "Sequence",
        \\    "pretokenizers": [
        \\      {"type": "Split", "pattern": {"Regex": "(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}{1,3}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+"}, "behavior": "Isolated", "invert": false},
        \\      {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true, "use_regex": false}
        \\    ]
        \\  },
        \\  "decoder": {"type": "ByteLevel"},
        \\  "model": {
        \\    "type": "BPE",
        \\    "ignore_merges": true,
        \\    "vocab": {"(": 1, "f": 2, "o": 3, "(f": 4, "(fo": 5, "(foo": 6, "fo": 7, "foo": 8},
        \\    "merges": ["( f", "(f o", "(fo o", "f o", "fo o"]
        \\  }
        \\}
    ;
    var hf_llama3 = try qs.HfTokenizer.parseFromSlice(gpa, llama3_split);
    defer hf_llama3.deinit();
    const l3_ids = try hf_llama3.encodeAlloc(gpa, "(foo", false);
    defer gpa.free(l3_ids);
    try testing.expectEqualSlices(u32, &.{6}, l3_ids);

    // Arbitrary Split regex fails closed.
    try testing.expectError(
        error.UnsupportedPreTokenizer,
        qs.HfTokenizer.parseFromSlice(gpa, "{\"pre_tokenizer\":{\"type\":\"Split\",\"pattern\":{\"Regex\":\".*\"},\"behavior\":\"Isolated\"},\"model\":{\"type\":\"BPE\",\"vocab\":{\"a\":1},\"merges\":[]}}"),
    );

    // ignore_merges=false (default) runs BPE merges rather than taking direct vocab shortcut.
    const no_ignore_merges =
        \\{"model":{"type":"BPE","ignore_merges":false,"vocab":{"a":1,"b":2,"ab":3},"merges":[]}}
    ;
    var hf_no_im = try qs.HfTokenizer.parseFromSlice(gpa, no_ignore_merges);
    defer hf_no_im.deinit();
    const nim_ids = try hf_no_im.encodeAlloc(gpa, "ab", false);
    defer gpa.free(nim_ids);
    try testing.expectEqualSlices(u32, &.{ 1, 2 }, nim_ids);
}

test "tokenizer: HF Metaspace + ByteFallback decodes UTF-8 multi-byte bytes cleanly" {
    const gpa = testing.allocator;

    const fixture =
        \\{
        \\  "pre_tokenizer": {"type": "Metaspace", "replacement": "▁", "prepend_scheme": "always"},
        \\  "decoder": {
        \\    "type": "Sequence",
        \\    "decoders": [
        \\      {"type": "ByteFallback"},
        \\      {"type": "Metaspace", "replacement": "▁"}
        \\    ]
        \\  },
        \\  "model": {
        \\    "type": "BPE",
        \\    "byte_fallback": true,
        \\    "vocab": {
        \\      "▁": 1, "h": 2, "i": 3, "▁h": 4, "▁hi": 5,
        \\      "<0xF0>": 10, "<0x9F>": 11, "<0x98>": 12, "<0x80>": 13
        \\    },
        \\    "merges": ["▁ h", "▁h i"]
        \\  }
        \\}
    ;

    var hf = try qs.HfTokenizer.parseFromSlice(gpa, fixture);
    defer hf.deinit();

    // Encode "hi" + U+1F600 emoji (falls back to <0xF0><0x9F><0x98><0x80>)
    const ids = try hf.encodeAlloc(gpa, "hi\xF0\x9F\x98\x80", true);
    defer gpa.free(ids);
    try testing.expectEqualSlices(u32, &.{ 5, 10, 11, 12, 13 }, ids);

    // Probe A: Metaspace prepend_scheme=always with leading space must NOT emit double U+2581.
    const lead_space = try hf.encodeAlloc(gpa, " hi", false);
    defer gpa.free(lead_space);
    try testing.expectEqualSlices(u32, &.{5}, lead_space);

    // Metaspace split=true (default MergedWithNext) splits on replacement boundaries.
    const two_words = try hf.encodeAlloc(gpa, "hi hi", false);
    defer gpa.free(two_words);
    try testing.expectEqualSlices(u32, &.{ 5, 5 }, two_words);

    // Probe B: Llama-2-style normalizer (Sequence([Prepend("▁"), Replace(" ", "▁")])) with pre_tokenizer=null.
    const llama2_norm =
        \\{
        \\  "normalizer": {"type": "Sequence", "normalizers": [
        \\    {"type": "Prepend", "prepend": "▁"},
        \\    {"type": "Replace", "pattern": {"String": " "}, "content": "▁"}
        \\  ]},
        \\  "pre_tokenizer": null,
        \\  "decoder": {"type": "Sequence", "decoders": [
        \\    {"type": "Replace", "pattern": {"String": "▁"}, "content": " "},
        \\    {"type": "ByteFallback"},
        \\    {"type": "Fuse"},
        \\    {"type": "Strip", "content": " ", "start": 1, "stop": 0}
        \\  ]},
        \\  "model": {"type": "BPE", "byte_fallback": true, "vocab": {"▁": 1, "h": 2, "i": 3, "▁h": 4, "▁hi": 5, "<0x20>": 6}, "merges": ["▁ h", "▁h i"]}
        \\}
    ;
    var hf_l2 = try qs.HfTokenizer.parseFromSlice(gpa, llama2_norm);
    defer hf_l2.deinit();
    const l2_ids = try hf_l2.encodeAlloc(gpa, "hi", false);
    defer gpa.free(l2_ids);
    try testing.expectEqualSlices(u32, &.{5}, l2_ids);

    var utf8 = qst.Utf8StreamBuffer.init(gpa);
    defer utf8.deinit();
    var out: std.ArrayList(u8) = .empty;
    defer out.deinit(gpa);
    for (ids) |id| {
        const piece = try utf8.push(hf.tokenBytes(id).?);
        defer gpa.free(piece);
        try out.appendSlice(gpa, piece);
    }
    try testing.expectEqualStrings(" hi\xF0\x9F\x98\x80", out.items);
}

test "tokenizer: fail-closed on missing, malformed, unsupported model, and unknown token" {
    const gpa = testing.allocator;

    try testing.expectError(error.TokenizerNotFound, qs.HfTokenizer.loadFromDir(gpa, "/nonexistent/model/dir"));
    try testing.expectError(error.InvalidTokenizerJson, qs.HfTokenizer.parseFromSlice(gpa, "{not json"));
    try testing.expectError(error.InvalidTokenizerJson, qs.HfTokenizer.parseFromSlice(gpa, "{}"));
    try testing.expectError(
        error.UnsupportedTokenizerModel,
        qs.HfTokenizer.parseFromSlice(gpa, "{\"model\":{\"type\":\"WordLevel\",\"vocab\":{\"a\":1}}}"),
    );
    try testing.expectError(
        error.UnsupportedPreTokenizer,
        qs.HfTokenizer.parseFromSlice(gpa, "{\"pre_tokenizer\":{\"type\":\"CustomUnknown\"},\"model\":{\"type\":\"BPE\",\"vocab\":{\"a\":1},\"merges\":[]}}"),
    );
    try testing.expectError(
        error.UnsupportedPreTokenizer,
        qs.HfTokenizer.parseFromSlice(gpa, "{\"pre_tokenizer\":{\"type\":\"Digits\",\"individual_digits\":true},\"model\":{\"type\":\"BPE\",\"vocab\":{\"a\":1},\"merges\":[]}}"),
    );
    // Missing model.type fails closed (never silently defaults to BPE).
    try testing.expectError(
        error.InvalidTokenizerJson,
        qs.HfTokenizer.parseFromSlice(gpa, "{\"model\":{\"vocab\":{\"a\":1},\"merges\":[]}}"),
    );
    // Unsupported normalizer (NFC, Regex Replace) fails closed.
    try testing.expectError(
        error.UnsupportedNormalizer,
        qs.HfTokenizer.parseFromSlice(gpa, "{\"normalizer\":{\"type\":\"NFC\"},\"model\":{\"type\":\"BPE\",\"vocab\":{\"a\":1},\"merges\":[]}}"),
    );
    try testing.expectError(
        error.UnsupportedNormalizer,
        qs.HfTokenizer.parseFromSlice(gpa, "{\"normalizer\":{\"type\":\"Replace\",\"pattern\":{\"Regex\":\"a+\"},\"content\":\"b\"},\"model\":{\"type\":\"BPE\",\"vocab\":{\"a\":1},\"merges\":[]}}"),
    );
    // Probe D: unknown decoder type and Regex Replace decoder fail closed.
    try testing.expectError(
        error.UnsupportedDecoder,
        qs.HfTokenizer.parseFromSlice(gpa, "{\"decoder\":{\"type\":\"WordPiece\",\"prefix\":\"##\"},\"model\":{\"type\":\"BPE\",\"vocab\":{\"a\":1},\"merges\":[]}}"),
    );
    try testing.expectError(
        error.UnsupportedDecoder,
        qs.HfTokenizer.parseFromSlice(gpa, "{\"decoder\":{\"type\":\"Replace\",\"pattern\":{\"Regex\":\"a+\"},\"content\":\"b\"},\"model\":{\"type\":\"BPE\",\"vocab\":{\"a\":1},\"merges\":[]}}"),
    );
    // Probe E: unsupported BPE model options fail closed.
    try testing.expectError(
        error.UnsupportedModelOption,
        qs.HfTokenizer.parseFromSlice(gpa, "{\"model\":{\"type\":\"BPE\",\"end_of_word_suffix\":\"</w>\",\"vocab\":{\"a</w>\":1,\"a\":2},\"merges\":[]}}"),
    );
    try testing.expectError(
        error.UnsupportedModelOption,
        qs.HfTokenizer.parseFromSlice(gpa, "{\"model\":{\"type\":\"BPE\",\"continuing_subword_prefix\":\"##\",\"vocab\":{\"a\":1},\"merges\":[]}}"),
    );
    try testing.expectError(
        error.UnsupportedModelOption,
        qs.HfTokenizer.parseFromSlice(gpa, "{\"model\":{\"type\":\"BPE\",\"dropout\":0.1,\"vocab\":{\"a\":1},\"merges\":[]}}"),
    );
    // Unsupported post_processor (TemplateProcessing) fails closed; ByteLevel post_processor allowed.
    try testing.expectError(
        error.UnsupportedPostProcessor,
        qs.HfTokenizer.parseFromSlice(gpa, "{\"post_processor\":{\"type\":\"TemplateProcessing\"},\"model\":{\"type\":\"BPE\",\"vocab\":{\"a\":1},\"merges\":[]}}"),
    );
    // unk_token missing from vocab fails closed.
    try testing.expectError(
        error.InvalidTokenizerJson,
        qs.HfTokenizer.parseFromSlice(gpa, "{\"model\":{\"type\":\"BPE\",\"unk_token\":\"<unk>\",\"vocab\":{\"a\":1},\"merges\":[]}}"),
    );

    var minimal = try qs.HfTokenizer.parseFromSlice(gpa, "{\"post_processor\":{\"type\":\"ByteLevel\"},\"model\":{\"type\":\"BPE\",\"vocab\":{\"a\":1},\"merges\":[]}}");
    defer minimal.deinit();
    try testing.expectError(error.UnknownToken, minimal.encodeAlloc(gpa, "z", true));

    // Oversized BPE piece fails closed with PieceTooLong (guards against O(n^2) DoS).
    const huge_piece = try gpa.alloc(u8, qs.tokenizer.MAX_BPE_PIECE_BYTES + 1);
    defer gpa.free(huge_piece);
    @memset(huge_piece, 'a');
    try testing.expectError(error.PieceTooLong, minimal.encodeAlloc(gpa, huge_piece, false));
}

test "http: /v1/completions with Caps.owns_tokenizer=false uses HfTokenizer fallback end-to-end" {
    const gpa = testing.allocator;
    const io = testing.io;

    // Write a temporary tokenizer.json inside testing tmpDir and load via fsopen.
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();

    const tok_json =
        \\{
        \\  "pre_tokenizer": {"type": "ByteLevel", "add_prefix_space": false, "use_regex": false},
        \\  "decoder": {"type": "ByteLevel"},
        \\  "model": {
        \\    "type": "BPE",
        \\    "vocab": {
        \\      "H": 1, "i": 2, "Hi": 3,
        \\      "Hello": 200, ",Ġ": 201, "world": 202, "!": 203
        \\    },
        \\    "merges": ["H i"]
        \\  }
        \\}
    ;
    try tmp.dir.writeFile(io, .{ .sub_path = "tokenizer.json", .data = tok_json });
    const tmp_path = try tmp.dir.realPathFileAlloc(io, ".", gpa);
    defer gpa.free(tmp_path);

    var fake: FakeEngineState = .{
        .gpa = gpa,
        .io = io,
        .mode = .normal,
        .caps = .{ .owns_tokenizer = false },
    };
    g_fake_state = &fake;
    defer g_fake_state = null;

    var host = try qs.EngineHost.open(gpa, &fake_engine_table, .{
        .model_dir = tmp_path,
        .served_model_name = "hf-fallback-model",
    }, 1700000000, null);
    defer host.close();

    var tok = try qs.Tokenizer.init(gpa, &host, tmp_path);
    defer tok.deinit();
    try testing.expect(tok == .hf);

    var srv = try qs.HttpServer.bind(gpa, io, &host, &tok, .{ .host = "127.0.0.1", .port = 0 });
    const port = srv.boundPort();
    const srv_thread = try std.Thread.spawn(.{}, qs.HttpServer.serve, .{&srv});
    defer {
        srv.stop();
        srv_thread.join();
        srv.deinit();
    }

    var r = try sendRawHttp(gpa, io, port, "POST", "/v1/completions", "{\"model\":\"hf-fallback-model\",\"prompt\":\"Hi\"}", null);
    defer r.deinit(gpa);
    try testing.expectEqual(@as(u16, 200), r.status);
    try testing.expect(std.mem.indexOf(u8, r.body, "\"text\":\"Hello, world!\"") != null);
    try testing.expect(std.mem.indexOf(u8, r.body, "\"prompt_tokens\":1") != null);
}

test "http: L1 edge cases (short Content-Length, Expect 417, duplicate Auth, seed u64, bounds, TokenizerOverflow 400)" {
    const gpa = testing.allocator;
    const io = testing.io;

    var fake: FakeEngineState = .{
        .gpa = gpa,
        .io = io,
        .mode = .normal,
        .context_window = 128,
        .vocab_size = 512,
    };
    g_fake_state = &fake;
    defer g_fake_state = null;

    var host = try qs.EngineHost.open(gpa, &fake_engine_table, .{
        .model_dir = "m",
        .served_model_name = "l1-model",
    }, 1700000000, null);
    defer host.close();

    var tok = try qs.Tokenizer.init(gpa, &host, "nonexistent");
    defer tok.deinit();

    var srv = try qs.HttpServer.bind(gpa, io, &host, &tok, .{
        .host = "127.0.0.1",
        .port = 0,
        .api_key = "secret-k",
        .max_body_bytes = 128 * 1024,
    });
    const port = srv.boundPort();
    const srv_thread = try std.Thread.spawn(.{}, qs.HttpServer.serve, .{&srv});
    defer {
        srv.stop();
        srv_thread.join();
        srv.deinit();
    }

    // 1. Short body vs Content-Length -> 400 (and engine never runs)
    {
        const before_fin = fake.finished_count.load(.acquire);
        const addr = std.Io.net.IpAddress{ .ip4 = .loopback(port) };
        const st = try addr.connect(io, .{ .mode = .stream });
        defer st.close(io);
        var wbuf: [512]u8 = undefined;
        var sw = st.writer(io, &wbuf);
        const short_json = "{\"model\":\"l1-model\",\"prompt\":\"a\"}";
        try sw.interface.print(
            "POST /v1/completions HTTP/1.1\r\nHost: 127.0.0.1:{d}\r\nAuthorization: Bearer secret-k\r\nConnection: close\r\nContent-Type: application/json\r\nContent-Length: 100\r\n\r\n{s}",
            .{ port, short_json },
        );
        try sw.interface.flush();
        _ = std.c.shutdown(st.socket.handle, std.posix.SHUT.WR);

        var rbuf: [1024]u8 = undefined;
        var sr = st.reader(io, &rbuf);
        var all: std.ArrayList(u8) = .empty;
        defer all.deinit(gpa);
        var ch: [512]u8 = undefined;
        while (true) {
            const rn = sr.interface.readSliceShort(&ch) catch break;
            if (rn == 0) break;
            try all.appendSlice(gpa, ch[0..rn]);
        }
        try testing.expect(std.mem.indexOf(u8, all.items, "400 Bad Request") != null);
        try testing.expectEqual(before_fin, fake.finished_count.load(.acquire));
    }

    // 2. Expect: bogus -> 417 Expectation Failed (non-empty JSON body)
    {
        const addr = std.Io.net.IpAddress{ .ip4 = .loopback(port) };
        const st = try addr.connect(io, .{ .mode = .stream });
        defer st.close(io);
        var wbuf: [512]u8 = undefined;
        var sw = st.writer(io, &wbuf);
        const body = "{\"model\":\"l1-model\",\"prompt\":\"a\"}";
        try sw.interface.print(
            "POST /v1/completions HTTP/1.1\r\nHost: 127.0.0.1:{d}\r\nAuthorization: Bearer secret-k\r\nExpect: bogus\r\nConnection: close\r\nContent-Type: application/json\r\nContent-Length: {d}\r\n\r\n{s}",
            .{ port, body.len, body },
        );
        try sw.interface.flush();

        var rbuf: [1024]u8 = undefined;
        var sr = st.reader(io, &rbuf);
        var all: std.ArrayList(u8) = .empty;
        defer all.deinit(gpa);
        var ch: [512]u8 = undefined;
        while (true) {
            const rn = sr.interface.readSliceShort(&ch) catch break;
            if (rn == 0) break;
            try all.appendSlice(gpa, ch[0..rn]);
        }
        try testing.expect(std.mem.indexOf(u8, all.items, "417 Expectation Failed") != null);
        try testing.expect(std.mem.indexOf(u8, all.items, "unsupported Expect header") != null);
    }

    // 3. Duplicate Authorization headers -> 401 (both good-first AND bad-first orders)
    for ([_][2][]const u8{
        .{ "Bearer secret-k", "Bearer wrong" },
        .{ "Bearer wrong", "Bearer secret-k" },
    }) |pair| {
        const addr = std.Io.net.IpAddress{ .ip4 = .loopback(port) };
        const st = try addr.connect(io, .{ .mode = .stream });
        defer st.close(io);
        var wbuf: [512]u8 = undefined;
        var sw = st.writer(io, &wbuf);
        try sw.interface.print(
            "GET /v1/models HTTP/1.1\r\nHost: 127.0.0.1:{d}\r\nAuthorization: {s}\r\nAuthorization: {s}\r\nConnection: close\r\n\r\n",
            .{ port, pair[0], pair[1] },
        );
        try sw.interface.flush();

        var rbuf: [1024]u8 = undefined;
        var sr = st.reader(io, &rbuf);
        var all: std.ArrayList(u8) = .empty;
        defer all.deinit(gpa);
        var ch: [512]u8 = undefined;
        while (true) {
            const rn = sr.interface.readSliceShort(&ch) catch break;
            if (rn == 0) break;
            try all.appendSlice(gpa, ch[0..rn]);
        }
        try testing.expect(std.mem.indexOf(u8, all.items, "401 Unauthorized") != null);
    }

    // 4. Seed: -1 rejected (400), maxInt(u64) accepted (200) with exact value
    {
        var r_neg = try sendRawHttp(gpa, io, port, "POST", "/v1/completions", "{\"model\":\"l1-model\",\"prompt\":\"a\",\"seed\":-1}", "secret-k");
        defer r_neg.deinit(gpa);
        try testing.expectEqual(@as(u16, 400), r_neg.status);

        var r_max = try sendRawHttp(gpa, io, port, "POST", "/v1/completions", "{\"model\":\"l1-model\",\"prompt\":\"a\",\"seed\":18446744073709551615}", "secret-k");
        defer r_max.deinit(gpa);
        try testing.expectEqual(@as(u16, 200), r_max.status);
        try testing.expectEqual(std.math.maxInt(u64), fake.last_seed);
    }

    // 5. Bounds: top_k > vocab_size -> 400, repetition_penalty > 100 -> 400
    {
        var r_tk = try sendRawHttp(gpa, io, port, "POST", "/v1/completions", "{\"model\":\"l1-model\",\"prompt\":\"a\",\"top_k\":513}", "secret-k");
        defer r_tk.deinit(gpa);
        try testing.expectEqual(@as(u16, 400), r_tk.status);

        var r_rp = try sendRawHttp(gpa, io, port, "POST", "/v1/completions", "{\"model\":\"l1-model\",\"prompt\":\"a\",\"repetition_penalty\":100.5}", "secret-k");
        defer r_rp.deinit(gpa);
        try testing.expectEqual(@as(u16, 400), r_rp.status);
    }

    // 6. TokenizerOverflow -> 400 context_length_exceeded (never 500)
    {
        var big_req: std.ArrayList(u8) = .empty;
        defer big_req.deinit(gpa);
        try big_req.appendSlice(gpa, "{\"model\":\"l1-model\",\"prompt\":\"");
        const chunk_a: [1000]u8 = @splat('a');
        for (0..70) |_| try big_req.appendSlice(gpa, &chunk_a);
        try big_req.appendSlice(gpa, "\"}");
        var r_ovf = try sendRawHttp(gpa, io, port, "POST", "/v1/completions", big_req.items, "secret-k");
        defer r_ovf.deinit(gpa);
        try testing.expectEqual(@as(u16, 400), r_ovf.status);
        try testing.expect(std.mem.indexOf(u8, r_ovf.body, "context_length_exceeded") != null);
    }

    // 7. Parser-level checks: vocab_size==0 rejects logit_bias & enforces MAX_TOP_K_FALLBACK
    {
        var pa = std.heap.ArenaAllocator.init(gpa);
        defer pa.deinit();
        const res = try qs.openai.parseCompletionRequest(pa.allocator(), "{\"model\":\"m\",\"prompt\":\"a\",\"logit_bias\":{\"1\":1.0}}", "m", 0);
        try testing.expect(res == .err);
        try testing.expectEqual(std.http.Status.bad_request, res.err.status);

        const res_tk = try qs.openai.parseCompletionRequest(pa.allocator(), "{\"model\":\"m\",\"prompt\":\"a\",\"top_k\":1000001}", "m", 0);
        try testing.expect(res_tk == .err);
        try testing.expectEqual(std.http.Status.bad_request, res_tk.err.status);
    }

    // 8. context_window == 0 enforces MAX_UNBOUNDED_TOKENS on HTTP /v1/completions
    {
        var fake0: FakeEngineState = .{ .gpa = gpa, .io = io, .mode = .normal, .context_window = 0, .vocab_size = 512 };
        const prev = g_fake_state;
        g_fake_state = &fake0;
        defer g_fake_state = prev;

        var host0 = try qs.EngineHost.open(gpa, &fake_engine_table, .{ .model_dir = "m", .served_model_name = "ctx0-model" }, 1700000000, null);
        defer host0.close();
        var tok0 = try qs.Tokenizer.init(gpa, &host0, "nonexistent");
        defer tok0.deinit();
        var srv0 = try qs.HttpServer.bind(gpa, io, &host0, &tok0, .{ .host = "127.0.0.1", .port = 0 });
        const port0 = srv0.boundPort();
        const t0 = try std.Thread.spawn(.{}, qs.HttpServer.serve, .{&srv0});
        defer {
            srv0.stop();
            t0.join();
            srv0.deinit();
        }
        var r_big = try sendRawHttp(gpa, io, port0, "POST", "/v1/completions", "{\"model\":\"ctx0-model\",\"prompt\":\"a\",\"max_tokens\":2000000}", null);
        defer r_big.deinit(gpa);
        try testing.expectEqual(@as(u16, 400), r_big.status);
        try testing.expect(std.mem.indexOf(u8, r_big.body, "context_length_exceeded") != null);
    }
}
