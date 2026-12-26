// SPDX-License-Identifier: Apache-2.0

//! Tests of `qsrv bench`'s port of the shared harness: the reply rule (the harness's outcome_test cases), the client's
//! timing of a streamed reply, the request rewrite, the server log lines, the cool gate's loop and the built-in prompts.

const std = @import("std");
const qs = @import("quickserve");

const bs = qs.bench_stream;
const br = qs.bench_run;
const bc = qs.bench_cool;

fn ev(comptime json: []const u8) *const [json.len + 8]u8 {
    return "data: " ++ json ++ "\n\n";
}

/// The harness's outcome_test `stream()` fixture: content words, a finish chunk, a usage chunk, then [DONE].
fn feedAll(s: *bs.Stream, bytes: []const u8) !void {
    try s.feed(bytes, 0);
}

/// The reason outlives the stream: it is formatted into this buffer (or is a literal).
var why_buf: [320]u8 = undefined;

fn whyOf(stream_text: []const u8) !?[]const u8 {
    var s = bs.Stream.init(std.testing.allocator, 0);
    defer s.deinit();
    try feedAll(&s, stream_text);
    return s.why(&why_buf);
}

const GOOD = ev("{\"choices\":[{\"delta\":{\"content\":\"Four.\"},\"finish_reason\":null}]}") ++
    ev("{\"choices\":[{\"delta\":{},\"finish_reason\":\"stop\"}]}") ++
    ev("{\"choices\":[],\"usage\":{\"prompt_tokens\":9,\"completion_tokens\":2}}") ++
    "data: [DONE]\n\n";

test "bench reply rule: the harness's outcome_test cases" {
    try std.testing.expect(try whyOf(GOOD) == null);

    const err_reply = ev("{\"choices\":[{\"delta\":{\"content\":\"Four.\"},\"finish_reason\":null}]}") ++
        ev("{\"error\":{\"message\":\"boom\"}}") ++
        ev("{\"choices\":[{\"delta\":{},\"finish_reason\":\"stop\"}]}") ++ "data: [DONE]\n\n";
    try std.testing.expect(std.mem.indexOf(u8, (try whyOf(err_reply)).?, "error: boom") != null);

    const zero_tokens = ev("{\"choices\":[{\"delta\":{},\"finish_reason\":\"stop\"}]}") ++
        ev("{\"choices\":[],\"usage\":{\"prompt_tokens\":9,\"completion_tokens\":0}}") ++ "data: [DONE]\n\n";
    try std.testing.expectEqualStrings("0 completion tokens", (try whyOf(zero_tokens)).?);

    const finish_error = ev("{\"choices\":[{\"delta\":{\"content\":\"x\"},\"finish_reason\":\"error\"}]}") ++ "data: [DONE]\n\n";
    try std.testing.expectEqualStrings("finish_reason error", (try whyOf(finish_error)).?);

    const no_done = ev("{\"choices\":[{\"delta\":{\"content\":\"Four.\"},\"finish_reason\":\"stop\"}]}");
    try std.testing.expectEqualStrings("the stream ended without its final event (data: [DONE])", (try whyOf(no_done)).?);

    const no_finish = ev("{\"choices\":[{\"delta\":{\"content\":\"Four.\"}}]}") ++ "data: [DONE]\n\n";
    try std.testing.expectEqualStrings("no finish_reason", (try whyOf(no_finish)).?);

    // Ticket 1906's client row: HTTP 200, finish_reason error, 0 tokens.
    const t1906 = ev("{\"choices\":[{\"delta\":{},\"finish_reason\":\"error\"}]}") ++
        ev("{\"choices\":[],\"usage\":{\"completion_tokens\":0}}") ++ "data: [DONE]\n\n";
    try std.testing.expectEqualStrings("finish_reason error", (try whyOf(t1906)).?);

    for ([_][]const u8{ "stop", "length", "tool_calls" }) |f| {
        var buf: [64]u8 = undefined;
        try std.testing.expect(bs.replyWhy(.{ .done = true, .finish = f, .tokens = 1 }, &buf) == null);
    }
    const not_json = "data: {nope\n\n" ++ "data: [DONE]\n\n";
    try std.testing.expect(std.mem.startsWith(u8, (try whyOf(not_json)).?, "an event that is not JSON"));
}

test "bench client timing: TTFT, decode window, wall time, usage count and text hash (the harness client's rules)" {
    var s = bs.Stream.init(std.testing.allocator, 1_000_000_000);
    defer s.deinit();
    // A role-only chunk carries no token and does not start the clock.
    try s.feed(ev("{\"choices\":[{\"delta\":{\"role\":\"assistant\"},\"finish_reason\":null}]}"), 1_100_000_000);
    try s.feed(ev("{\"choices\":[{\"delta\":{\"reasoning_content\":\"plan\"},\"finish_reason\":null}]}"), 3_000_000_000);
    try s.feed(ev("{\"choices\":[{\"delta\":{\"content\":\"Paris\"},\"finish_reason\":null}]}"), 4_000_000_000);
    try s.feed(ev("{\"choices\":[{\"delta\":{\"content\":\" is nice\"},\"finish_reason\":\"stop\"}]}"), 5_000_000_000);
    try s.feed(ev("{\"choices\":[],\"usage\":{\"prompt_tokens\":1000,\"completion_tokens\":5}}"), 5_000_000_000);
    try s.feed("data: [DONE]\n\n", 5_500_000_000);
    // Bytes after [DONE] are ignored.
    try s.feed(ev("{\"error\":\"late\"}"), 6_000_000_000);
    var buf: [64]u8 = undefined;
    try std.testing.expect(s.why(&buf) == null);

    const r = s.finish(5_500_000_000);
    try std.testing.expectEqual(@as(?u64, 1000), r.prompt_tokens);
    try std.testing.expectEqual(@as(u64, 5), r.completion_tokens);
    try std.testing.expectApproxEqAbs(@as(f64, 2.0), r.ttft_s.?, 1e-12); // 3.0 s - 1.0 s
    try std.testing.expectApproxEqAbs(@as(f64, 500.0), r.prefill_tok_s.?, 1e-9); // 1000 / 2.0
    try std.testing.expectApproxEqAbs(@as(f64, 2.0), r.decode_tok_s.?, 1e-12); // (5 - 1) / (5.0 - 3.0)
    try std.testing.expectApproxEqAbs(@as(f64, 4.5), r.wall_s, 1e-12);
    const want = bs.textSha256("plan", "Paris is nice");
    try std.testing.expectEqualStrings(&want, &r.text_sha256);

    // Without a usage chunk the count is one per token chunk.
    var s2 = bs.Stream.init(std.testing.allocator, 0);
    defer s2.deinit();
    try s2.feed(ev("{\"choices\":[{\"delta\":{\"content\":\"a\"},\"finish_reason\":null}]}") ++ ev("{\"choices\":[{\"delta\":{\"content\":\"b\"},\"finish_reason\":\"length\"}]}"), 10);
    try std.testing.expectEqual(@as(u64, 2), s2.completionTokens());
    // One token: no decode window.
    var s3 = bs.Stream.init(std.testing.allocator, 0);
    defer s3.deinit();
    try s3.feed(ev("{\"choices\":[{\"delta\":{\"content\":\"a\"},\"finish_reason\":\"length\"}]}"), 10);
    try std.testing.expect(s3.finish(20).decode_tok_s == null);
}

test "bench request body: the harness's rewrite drops the prompt's sampling, merges the arm's and sets the seed" {
    const gpa = std.testing.allocator;
    const wl = "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"temperature\":1.0,\"top_p\":0.95,\"top_k\":20,\"min_p\":0.1,\"max_tokens\":1024,\"stream\":true,\"stream_options\":{\"include_usage\":true},\"chat_template_kwargs\":{\"clear_thinking\":true}}";
    const out = try bs.buildRequestBody(gpa, wl, qs.bench.GREEDY_SAMPLING, "{\"enable_thinking\":true}", 1234);
    defer gpa.free(out);
    const parsed = try std.json.parseFromSlice(std.json.Value, gpa, out, .{});
    defer parsed.deinit();
    const o = parsed.value.object;
    try std.testing.expectEqual(@as(i64, 0), o.get("temperature").?.integer);
    try std.testing.expect(o.get("top_p") == null and o.get("top_k") == null and o.get("min_p") == null);
    try std.testing.expectEqual(@as(i64, 1234), o.get("seed").?.integer);
    try std.testing.expectEqualStrings("qsrv", o.get("model").?.string);
    try std.testing.expectEqual(@as(i64, 1024), o.get("max_tokens").?.integer);
    try std.testing.expect(o.get("stream").?.bool);
    // The settings merge over the prompt's own chat_template_kwargs (run1's D5 mapping).
    const ctk = o.get("chat_template_kwargs").?.object;
    try std.testing.expect(ctk.get("clear_thinking").?.bool);
    try std.testing.expect(ctk.get("enable_thinking").?.bool);
    try std.testing.expectError(error.InvalidSampling, bs.buildRequestBody(gpa, wl, "[1]", null, 1));
    try std.testing.expectError(error.InvalidWorkloadJson, bs.buildRequestBody(gpa, "[1]", "{}", null, 1));
    // map_qsrv_settings' refusals: a non-boolean thinking, a non-object chat_template_kwargs, any other key.
    try std.testing.expectError(error.InvalidSettings, bs.buildRequestBody(gpa, wl, "{}", "{\"thinking\":1}", 1));
    try std.testing.expectError(error.InvalidSettings, bs.buildRequestBody(gpa, wl, "{}", "{\"chat_template_kwargs\":[]}", 1));
    try std.testing.expectError(error.UnsupportedSettingsKey, bs.buildRequestBody(gpa, wl, "{}", "{\"max_kv\":1}", 1));
    // `thinking` is the same key as enable_thinking; chat_template_kwargs entries pass through.
    const out2 = try bs.buildRequestBody(gpa, "{\"messages\":[]}", "{}", "{\"thinking\":false,\"chat_template_kwargs\":{\"x\":1}}", 1);
    defer gpa.free(out2);
    const p2 = try std.json.parseFromSlice(std.json.Value, gpa, out2, .{});
    defer p2.deinit();
    const ctk2 = p2.value.object.get("chat_template_kwargs").?.object;
    try std.testing.expect(!ctk2.get("enable_thinking").?.bool);
    try std.testing.expectEqual(@as(i64, 1), ctk2.get("x").?.integer);
}

test "bench server log: listening port, last request line, cached tokens and hit rate" {
    const log =
        "qsrv: start engine=builtin sha256=00 abi=3 name=x version=1\n" ++
        "qsrv: start listening=127.0.0.1:53111\n" ++
        "qsrv: req id=1 route=chat stream=1 prompt_tokens=10 cached_tokens=4 completion_tokens=2 finish=stop ttft_s=0.10 prefill_tok_s=100.0 decode_tok_s=5.00 wall_s=0.30 spec_mode=none rounds=0 drafted=0 accepted=0 hit_pct=- peak_bytes=-\n" ++
        "qsrv: req id=2 route=chat stream=1 prompt_tokens=1000 cached_tokens=0 completion_tokens=11 finish=length ttft_s=2.00 prefill_tok_s=500.0 decode_tok_s=5.00 wall_s=4.00 spec_mode=speculative rounds=42 drafted=100 accepted=47 hit_pct=47.00 peak_bytes=123456789\n";
    try std.testing.expectEqual(@as(?u16, 53111), br.parseListenPort(log));
    try std.testing.expectEqual(@as(?u16, null), br.parseListenPort("qsrv: start listening=127.0.0.1:"));
    const r = br.parseLastReqLine(log).?;
    try std.testing.expectEqual(@as(?u64, 0), r.cached_tokens);
    try std.testing.expectEqual(@as(?u64, 100), r.drafted);
    try std.testing.expectEqual(@as(?u64, 47), r.accepted);
    try std.testing.expectEqual(@as(?u64, 123456789), r.peak_bytes);
    try std.testing.expectEqualStrings("speculative", r.spec_mode);
    try std.testing.expectApproxEqAbs(@as(f64, 47.0), br.hitPct(r).?, 1e-12);
    const first = br.parseLastReqLine(log[0 .. std.mem.indexOf(u8, log, "qsrv: req id=2").?]).?;
    try std.testing.expectEqual(@as(?u64, 4), first.cached_tokens);
    try std.testing.expect(br.hitPct(first) == null);
    try std.testing.expect(br.parseLastReqLine("no request\n") == null);
}

test "bench health: the harness's ready rule accepts only status ok" {
    try std.testing.expect(br.healthBodyOk("HTTP/1.1 200 OK\r\n\r\n{\"status\":\"ok\"}"));
    try std.testing.expect(br.healthBodyOk("{\"status\" : \"ok\"}"));
    try std.testing.expect(!br.healthBodyOk("{\"status\":\"loading\"}"));
    try std.testing.expect(!br.healthBodyOk("{\"status\":\"warming\"}"));
    try std.testing.expect(!br.healthBodyOk("{}"));
}

test "bench chunked decoder: sizes, extensions and split input" {
    const wire = "5\r\nhello\r\n6;ext=1\r\n world\r\n0\r\n\r\n";
    var d: br.ChunkedDecoder = .{ .chunked = true };
    var out: [64]u8 = undefined;
    var got: std.ArrayList(u8) = .empty;
    defer got.deinit(std.testing.allocator);
    // Feed one byte at a time: every state must survive a split.
    for (wire) |b| {
        const step = d.decode(&.{b}, &out);
        try got.appendSlice(std.testing.allocator, out[0..step.produced]);
    }
    try std.testing.expectEqualStrings("hello world", got.items);
    var plain: br.ChunkedDecoder = .{};
    const step = plain.decode("abc", &out);
    try std.testing.expectEqualStrings("abc", out[0..step.produced]);
}

const FakeGate = struct {
    t: f64 = 0,
    readings: []const ?f64,
    i: usize = 0,

    fn read(self: *FakeGate) ?bc.Reading {
        const v = self.readings[@min(self.i, self.readings.len - 1)];
        self.i += 1;
        const c = v orelse return null;
        return .{ .max_c = c, .mean_c = c, .count = 1, .kind = "tdie" };
    }
    fn now(self: *FakeGate) f64 {
        return self.t;
    }
    fn sleep(self: *FakeGate, s: f64) void {
        self.t += s;
    }
};

test "bench cool gate: pass, timeout (flagged) and no reading (stops), as soc_temp.py decides" {
    var cooling: FakeGate = .{ .readings = &.{ 55, 48, 41, 40 } };
    const pass = bc.waitBelow(&cooling, FakeGate.read, FakeGate.now, FakeGate.sleep, 40, 900, 10);
    try std.testing.expectEqual(bc.Outcome.pass, pass.outcome);
    try std.testing.expectApproxEqAbs(@as(f64, 30), pass.waited_s, 1e-9);
    try std.testing.expectApproxEqAbs(@as(f64, 55), pass.start.?.max_c, 1e-9);

    var hot: FakeGate = .{ .readings = &.{ 60, 59 } };
    const to = bc.waitBelow(&hot, FakeGate.read, FakeGate.now, FakeGate.sleep, 40, 900, 10);
    try std.testing.expectEqual(bc.Outcome.timeout, to.outcome);
    try std.testing.expect(to.waited_s >= 900);

    var blind: FakeGate = .{ .readings = &.{null} };
    const nr = bc.waitBelow(&blind, FakeGate.read, FakeGate.now, FakeGate.sleep, 40, 900, 10);
    try std.testing.expectEqual(bc.Outcome.noread, nr.outcome);

    // The die sensors win over the rest; without any, every sensor counts.
    const mixed = [_]bc.Sample{ .{ .name = "PMU tdie1", .celsius = 41 }, .{ .name = "PMU tdie2", .celsius = 39 }, .{ .name = "NAND", .celsius = 70 } };
    const s = bc.summarize(&mixed).?;
    try std.testing.expectApproxEqAbs(@as(f64, 41), s.max_c, 1e-9);
    try std.testing.expectEqual(@as(usize, 2), s.count);
    const others = [_]bc.Sample{.{ .name = "NAND", .celsius = 70 }};
    try std.testing.expectEqualStrings("all sensors", bc.summarize(&others).?.kind);
    try std.testing.expect(bc.summarize(&.{}) == null);
}

test "bench built-in prompts: the harness's p01, p14 and p21, checked against their sums" {
    const gpa = std.testing.allocator;
    var d: qs.bench.LoadDiagnostic = .{};
    var ws = try qs.bench.loadBuiltinWorkloads(gpa, &d);
    defer ws.deinit(gpa);
    try std.testing.expectEqual(@as(usize, 3), ws.items.len);
    try std.testing.expectEqualStrings("p01", ws.items[0].prompt_id);
    try std.testing.expectEqualStrings("p14", ws.items[1].prompt_id);
    try std.testing.expectEqualStrings("p21", ws.items[2].prompt_id);
    try std.testing.expectEqualStrings("b40e30740d7e0724423889d895df4750568416d6232d2931e3e6d23203e401f7", &ws.items[0].body_sha256);
}

test "bench average: the arm's figure is the mean of its runs; a missing value stays missing" {
    const rows = [_]qs.bench.Columns{
        .{ .prefill_tok_s = 100, .decode_tok_s = 10, .ttft_s = 1, .wall_s = 3, .hit_pct = null, .peak_gib = 2 },
        .{ .prefill_tok_s = 200, .decode_tok_s = 20, .ttft_s = 2, .wall_s = 5, .hit_pct = 50, .peak_gib = 2 },
        .{ .prefill_tok_s = 300, .decode_tok_s = 30, .ttft_s = 3, .wall_s = 7, .hit_pct = 70, .peak_gib = 2 },
    };
    const a = qs.bench.averageOf(&rows);
    try std.testing.expectApproxEqAbs(@as(f64, 200), a.prefill_tok_s.?, 1e-9);
    try std.testing.expectApproxEqAbs(@as(f64, 20), a.decode_tok_s.?, 1e-9);
    try std.testing.expectApproxEqAbs(@as(f64, 5), a.wall_s.?, 1e-9);
    try std.testing.expect(a.hit_pct == null);
}
