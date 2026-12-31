// SPDX-License-Identifier: Apache-2.0

//! Tests of `qsrv bench`'s port of the shared harness: the reply rule (the harness's outcome_test inputs), the ready
//! rule (health_ready_test's bodies), the client's timing of a streamed reply, the request rewrite, the server log lines
//! and the drafted-tokens rule (#54), the log-line patterns, the box readings, the cool gate's loop, the built-in
//! prompts, and whole runs against a stub server child.

const std = @import("std");
const builtin = @import("builtin");
const qs = @import("quickserve");

const bs = qs.bench_stream;
const br = qs.bench_run;
const bc = qs.bench_cool;
const bx = qs.bench_box;
const rx = qs.bench_regex;

fn ev(comptime json: []const u8) *const [json.len + 8]u8 {
    return "data: " ++ json ++ "\n\n";
}

/// The harness's outcome_test `stream()`: one content chunk per word, an error event if any, a finish chunk, a usage
/// chunk, then `data: [DONE]` unless `done` is false.
fn outcomeStream(comptime content: []const u8, comptime finish: []const u8, comptime tokens: []const u8, comptime done: bool, comptime err: ?[]const u8) []const u8 {
    comptime var s: []const u8 = "";
    comptime {
        var it = std.mem.tokenizeScalar(u8, content, ' ');
        while (it.next()) |w| s = s ++ ev("{\"choices\": [{\"delta\": {\"content\": \"" ++ w ++ "\"}, \"finish_reason\": null}]}");
        if (err) |e| s = s ++ ev("{\"error\": {\"message\": \"" ++ e ++ "\"}}");
        s = s ++ ev("{\"choices\": [{\"delta\": {}, \"finish_reason\": \"" ++ finish ++ "\"}]}");
        s = s ++ ev("{\"choices\": [], \"usage\": {\"prompt_tokens\": 9, \"completion_tokens\": " ++ tokens ++ "}}");
        if (done) s = s ++ "data: [DONE]\n\n";
    }
    return s;
}

/// The reason outlives the stream: it is formatted into this buffer (or is a literal).
var why_buf: [320]u8 = undefined;

fn whyOf(stream_text: []const u8) !?[]const u8 {
    var s = bs.Stream.init(std.testing.allocator, 0);
    defer s.deinit();
    try s.feed(stream_text, 0);
    return s.why(&why_buf);
}

test "bench reply rule: the harness's outcome_test inputs and reasons" {
    // ok-stream, error-event, zero, finish-error, no-final (outcome_test.py, the same bytes).
    try std.testing.expect(try whyOf(outcomeStream("Four.", "stop", "2", true, null)) == null);
    try std.testing.expectEqualStrings("error: StreamedCallTooWide", (try whyOf(outcomeStream("", "error", "0", true, "StreamedCallTooWide"))).?);
    try std.testing.expectEqualStrings("0 completion tokens", (try whyOf(outcomeStream("", "stop", "0", true, null))).?);
    try std.testing.expectEqualStrings("finish_reason error", (try whyOf(outcomeStream("Four.", "error", "2", true, null))).?);
    try std.testing.expectEqualStrings("the stream ended without its final event (data: [DONE])", (try whyOf(outcomeStream("Four.", "stop", "2", false, null))).?);
    // Ticket 1906's client row: HTTP 200, finish_reason error, 0 tokens.
    try std.testing.expectEqualStrings("finish_reason error", (try whyOf(outcomeStream("", "error", "0", true, null))).?);
    // No finish at all; the accepted finish reasons.
    try std.testing.expectEqualStrings("no finish_reason", (try whyOf(ev("{\"choices\":[{\"delta\":{\"content\":\"a\"}}]}") ++ "data: [DONE]\n\n")).?);
    for ([_][]const u8{ "stop", "length", "tool_calls" }) |f| {
        var buf: [64]u8 = undefined;
        try std.testing.expect(bs.replyWhy(.{ .done = true, .finish = f, .tokens = 1 }, &buf) == null);
    }
    // An event that is not JSON is recorded (runOne stops the cell on it, as the harness's client exits on it).
    var s = bs.Stream.init(std.testing.allocator, 0);
    defer s.deinit();
    try s.feed("data: {nope\n\ndata: [DONE]\n\n", 0);
    try std.testing.expect(s.bad_event != null);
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

/// The request line of the harness's fixture tests/fixtures/qsrv/oq4e-no-drafter.log (an oQ4e run without a drafter):
/// rounds 1024, drafted 0.
const NO_DRAFTER_REQ = "qsrv: req id=1 route=chat stream=1 prompt_tokens=17725 cached_tokens=0 completion_tokens=1024 finish=length ttft_s=2.22 prefill_tok_s=8000.7 decode_tok_s=145.28 wall_s=9.26 spec_mode=none rounds=1024 drafted=0 accepted=0 hit_pct=- peak_bytes=39470311488 body_ms=0.02 parse_ms=0.17 template_ms=0.78 tok_ms=1.15 submit_ms=0.02 engine_ttft_ms=2213.30";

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
    try std.testing.expectEqualStrings("speculative", r.spec_mode.?);
    try std.testing.expectApproxEqAbs(@as(f64, 47.0), br.hitPct(r).?, 1e-12);
    const first = br.parseLastReqLine(log[0 .. std.mem.indexOf(u8, log, "qsrv: req id=2").?]).?;
    try std.testing.expectEqual(@as(?u64, 4), first.cached_tokens);
    try std.testing.expect(br.hitPct(first) == null);
    try std.testing.expect(br.parseLastReqLine("no request\n") == null);
    // parse_run.py's rules: cached_tokens must be a number and 0.
    var buf: [128]u8 = undefined;
    try std.testing.expectEqualStrings("the cache served 4 prompt tokens (must be 0)", br.reqLineWhy(first, &buf).?);
    try std.testing.expect(br.reqLineWhy(br.parseLastReqLine("qsrv: req cached_tokens=x").?, &buf) != null);
    try std.testing.expect(br.reqLineWhy(r, &buf) == null);
}

/// The declared drafter's #54 rule on one log: null when the run is valid, else why it is not (arm.env's patterns).
fn drafterWhy(d: br.Drafter, log: []const u8) !?[]u8 {
    const gpa = std.testing.allocator;
    const dp = br.drafterPatterns(d);
    var diag: rx.Diagnostic = .{};
    var req: [1]br.Pattern = undefined;
    var forb: [1]br.Pattern = undefined;
    var n_req: usize = 0;
    var n_forb: usize = 0;
    if (dp.require) |p| {
        req[0] = .{ .source = p, .re = try rx.compile(gpa, p, &diag) };
        n_req = 1;
    }
    defer if (n_req == 1) req[0].re.deinit(gpa);
    if (dp.forbid) |p| {
        forb[0] = .{ .source = p, .re = try rx.compile(gpa, p, &diag) };
        n_forb = 1;
    }
    defer if (n_forb == 1) forb[0].re.deinit(gpa);
    return br.logLinesWhy(gpa, log, req[0..n_req], forb[0..n_forb]);
}

test "bench drafted rule (#54): the arm's declared drafter decides, by drafted tokens, not rounds" {
    const gpa = std.testing.allocator;
    // The fixture (no drafter, 1024 rounds, 0 drafted) is valid with the default declaration.
    try std.testing.expect(try drafterWhy(.none, NO_DRAFTER_REQ) == null);
    // The same line when the arm declares mtp: a drafter that did not load or draft is "no".
    const no_mtp = (try drafterWhy(.mtp, NO_DRAFTER_REQ)).?;
    defer gpa.free(no_mtp);
    try std.testing.expect(std.mem.startsWith(u8, no_mtp, "the server log has no line matching the required '^qsrv: req .* spec_mode=mtp"));
    // Drafted tokens with no drafter declared: "no".
    const drafted = (try drafterWhy(.none, "qsrv: req id=1 cached_tokens=0 spec_mode=none rounds=10 drafted=3 accepted=1")).?;
    defer gpa.free(drafted);
    try std.testing.expect(std.mem.startsWith(u8, drafted, "the server log has a forbidden line"));
    // A declared drafter that drafted: valid; rounds alone never makes a run "drafted".
    try std.testing.expect(try drafterWhy(.mtp, "qsrv: req id=1 cached_tokens=0 spec_mode=mtp rounds=300 drafted=600 accepted=400") == null);
    try std.testing.expect(try drafterWhy(.dflash2, "qsrv: req id=1 cached_tokens=0 spec_mode=dflash2 rounds=9 drafted=1 accepted=1") == null);
    // The builtin engine drafted: valid only when the arm declares `speculative`.
    const builtin_line = "qsrv: req id=1 cached_tokens=0 spec_mode=speculative rounds=4 drafted=3 accepted=1";
    for (std.enums.values(br.Drafter)) |d| {
        const why = try drafterWhy(d, builtin_line);
        defer if (why) |w| gpa.free(w);
        try std.testing.expectEqual(d == .speculative, why == null);
    }
    const idle = (try drafterWhy(.speculative, "qsrv: req id=1 cached_tokens=0 spec_mode=speculative rounds=4 drafted=0 accepted=0")).?;
    gpa.free(idle);
    // A request line without a numeric drafted= cannot be judged: it stops the cell.
    try std.testing.expectEqualStrings("the 'qsrv: req' line has no numeric drafted=", br.draftedLineWhy(br.parseLastReqLine("qsrv: req cached_tokens=0 spec_mode=none rounds=10").?).?);
    try std.testing.expect(br.draftedLineWhy(br.parseLastReqLine(NO_DRAFTER_REQ).?) == null);
}

test "bench health: the harness's ready rule (health_ready_test's bodies)" {
    const gpa = std.testing.allocator;
    try std.testing.expect(br.healthBodyOk(gpa, "{\"status\":\"ok\"}"));
    try std.testing.expect(br.healthBodyOk(gpa, "{\"status\" : \"ok\"}"));
    for ([_][]const u8{ "{\"status\":\"warming\"}", "{\"status\":\"loading\"}", "{\"status\":\"gpu context lost\"}", "ok", "", "[1]", "{}", "{\"status\":1}" }) |body| {
        try std.testing.expect(!br.healthBodyOk(gpa, body));
    }
}

test "bench chunked decoder: sizes, extensions, split input and an overflowing size" {
    const wire = "5\r\nhello\r\n6;ext=1\r\n world\r\n0\r\n\r\n";
    var d: br.ChunkedDecoder = .{ .chunked = true };
    var out: [64]u8 = undefined;
    var got: std.ArrayList(u8) = .empty;
    defer got.deinit(std.testing.allocator);
    // Feed one byte at a time: every state must survive a split.
    for (wire) |b| {
        const step = try d.decode(&.{b}, &out);
        try got.appendSlice(std.testing.allocator, out[0..step.produced]);
    }
    try std.testing.expectEqualStrings("hello world", got.items);
    var plain: br.ChunkedDecoder = .{};
    const step = try plain.decode("abc", &out);
    try std.testing.expectEqualStrings("abc", out[0..step.produced]);
    var big: br.ChunkedDecoder = .{ .chunked = true };
    try std.testing.expectError(error.BadChunk, big.decode("fffffffffffffffffffff\r\n", &out));
}

fn searchOne(pattern: []const u8, line: []const u8) !bool {
    const gpa = std.testing.allocator;
    var diag: rx.Diagnostic = .{};
    var re = try rx.compile(gpa, pattern, &diag);
    defer re.deinit(gpa);
    return re.search(gpa, line);
}

test "bench log patterns: the qwen4 lane's VALID rules on its fixture lines, and refusals" {
    const route = "qwen4[route_audit]: route=oq4e prefill_chunk=18432 trunk_moe=q4_g64 mtp_moe=q4_g64_fast_dec dflash2=off lm_head=affine q2_lm_head=off fallback_debug=warn rt_jit=0";
    // lanes/qwen4-35b/qsrv/arm.env, as bash leaves them.
    try std.testing.expect(try searchOne("^qwen4\\[route_audit\\]: route=oq4e (.* )?prefill_chunk=18432 .* fallback_debug=(warn|strict) rt_jit=0( |$)", route));
    try std.testing.expect(!try searchOne("^qwen4\\[route_audit\\]: route=hint8 (.* )?prefill_chunk=18432 .* fallback_debug=(warn|strict) rt_jit=0( |$)", route));
    try std.testing.expect(try searchOne("^qsrv: start engine=.* sha256=19f2c8ef ", "qsrv: start engine=/x/lib/libqwen4.dylib sha256=19f2c8ef abi=2"));
    // The no-drafter FORBID rule: a request line that is not "spec_mode=none rounds=N drafted=0 " is forbidden.
    const forbid = "^qsrv: req (?!.* spec_mode=none rounds=[0-9]+ drafted=0 )";
    try std.testing.expect(!try searchOne(forbid, NO_DRAFTER_REQ));
    try std.testing.expect(try searchOne(forbid, "qsrv: req id=1 spec_mode=none rounds=9 drafted=3 accepted=1"));
    try std.testing.expect(try searchOne("^qwen4\\[route_audit\\]: .* dflash2=dflash2\\(", "qwen4[route_audit]: route=x dflash2=dflash2(on)"));
    try std.testing.expect(try searchOne("qwen4\\[SLOW_FALLBACK", "warn qwen4[SLOW_FALLBACK op=x"));
    try std.testing.expect(try searchOne("drafted=[1-9]", "drafted=12"));
    try std.testing.expect(!try searchOne("drafted=[1-9]", "drafted=0"));
    // Classes, counts, lazy repeats, \d \s, $ and alternation.
    try std.testing.expect(try searchOne("^a{2,3}b$", "aab"));
    try std.testing.expect(!try searchOne("^a{2,3}b$", "aaaab"));
    try std.testing.expect(try searchOne("x\\d+\\sy", "x12 y"));
    try std.testing.expect(try searchOne("[^a-c]z", "dz"));
    try std.testing.expect(!try searchOne("^[^a-c]z", "bz"));
    try std.testing.expect(try searchOne("(cat|dog)s?$", "hotdogs"));
    try std.testing.expect(try searchOne("a.*?b", "axxb"));
    // Python syntax outside the subset is refused, not read another way.
    const gpa = std.testing.allocator;
    for ([_][]const u8{ "\\bword", "(?P<x>a)", "(?<=a)b", "(a)\\1", "(?i)abc", "a**", "[a-", "(ab", "ab)", "\xc3\xa9" }) |p| {
        var diag: rx.Diagnostic = .{};
        try std.testing.expectError(error.UnsupportedPattern, rx.compile(gpa, p, &diag));
        try std.testing.expect(diag.reason.len > 0);
    }
    // An empty loop is stopped by the step budget, not run for ever.
    var diag: rx.Diagnostic = .{};
    var re = try rx.compile(gpa, "(a*)*b", &diag);
    defer re.deinit(gpa);
    const many_a: [200]u8 = @splat('a');
    try std.testing.expectError(error.TooSlow, re.search(gpa, &many_a));
}

test "bench log-line rule: outcome.log_lines_why's reasons" {
    const gpa = std.testing.allocator;
    var diag: rx.Diagnostic = .{};
    const req_p: br.Pattern = .{ .source = "^qsrv: start listening=", .re = try rx.compile(gpa, "^qsrv: start listening=", &diag) };
    var req_re = req_p.re;
    defer req_re.deinit(gpa);
    const forb_p: br.Pattern = .{ .source = "SLOW_FALLBACK", .re = try rx.compile(gpa, "SLOW_FALLBACK", &diag) };
    var forb_re = forb_p.re;
    defer forb_re.deinit(gpa);
    const good = "qsrv: start listening=127.0.0.1:1\n" ++ NO_DRAFTER_REQ ++ "\n";
    try std.testing.expect(try br.logLinesWhy(gpa, good, &.{req_p}, &.{forb_p}) == null);
    const missing = (try br.logLinesWhy(gpa, NO_DRAFTER_REQ, &.{req_p}, &.{})).?;
    defer gpa.free(missing);
    try std.testing.expectEqualStrings("the server log has no line matching the required '^qsrv: start listening='", missing);
    const hit = (try br.logLinesWhy(gpa, good ++ "  qwen4[SLOW_FALLBACK op=x \n", &.{}, &.{forb_p})).?;
    defer gpa.free(hit);
    try std.testing.expectEqualStrings("the server log has a forbidden line ('SLOW_FALLBACK'): qwen4[SLOW_FALLBACK op=x", hit);
}

test "bench box readings: memory_pressure's free percentage and vm_stat's used GiB" {
    const mp = "The system has 549755813888 (33554432 pages with a page size of 16384).\n\nStats:\nPages free: 1.\n\nSystem-wide memory free percentage: 85%\n";
    try std.testing.expectEqual(@as(?u64, 85), bx.parseFreePct(mp));
    try std.testing.expectEqual(@as(?u64, null), bx.parseFreePct("no number here\n"));
    const st: bx.BoxState = .{ .server_running = false, .free_pct = 80 };
    try std.testing.expect(st.empty());
    try std.testing.expect(!(bx.BoxState{ .server_running = true, .free_pct = 99 }).empty());
    try std.testing.expect(!(bx.BoxState{ .server_running = false, .free_pct = 79 }).empty());
    const vm = "Mach Virtual Memory Statistics: (page size of 16384 bytes)\n" ++
        "Pages free:                               1000.\n" ++
        "Pages active:                           131072.\n" ++
        "Pages inactive:                          50000.\n" ++
        "Pages wired down:                        65536.\n" ++
        "Pages occupied by compressor:            65536.\n";
    // (131072 + 65536 + 65536) pages x 16 KiB = 4 GiB.
    try std.testing.expectEqual(@as(?u64, 4), bx.parseVmStatUsedGib(vm));
    try std.testing.expectEqual(@as(?u64, null), bx.parseVmStatUsedGib("Pages active: 5.\n"));
}

test "bench memory timeline: swapusage, vm_stat, ioreg parsing, formulas, TSV formatting and summary" {
    // sysctl -n vm.swapusage: M / G / K units (matching run1's vm() rule).
    try std.testing.expectApproxEqAbs(1024.5 * 1048576.0, bx.parseSwapUsageBytes("total = 2048.00M  used = 1024.50M  free = 1023.50M  (encrypted)\n"), 1e-3);
    try std.testing.expectApproxEqAbs(2.5 * 1073741824.0, bx.parseSwapUsageBytes("total = 4.00G  used = 2.50G  free = 1.50G\n"), 1e-3);
    try std.testing.expectApproxEqAbs(512.0 * 1024.0, bx.parseSwapUsageBytes("total = 1024.00K  used = 512.00K  free = 512.00K\n"), 1e-3);

    // ioreg -r -d 1 -w 0 -c IOAccelerator: last `"In use system memory"=<digits>` wins.
    const ioreg =
        "  |   \"PerformanceStatistics\" = {\"In use system memory\"=123456,\"Alloc system memory\"=999}\n" ++
        "  |   \"PerformanceStatistics\" = {\"In use system memory\"=38500000000,\"foo\"=1}\n";
    try std.testing.expectApproxEqAbs(@as(f64, 38_500_000_000.0), bx.parseIoregInUseBytes(ioreg), 1e-3);
    try std.testing.expectApproxEqAbs(@as(f64, 0.0), bx.parseIoregInUseBytes("no match here"), 1e-9);

    // vm_stat: full field extraction and run1.py GB (1e9 B) formulas.
    const vm_text =
        "Mach Virtual Memory Statistics: (page size of 16384 bytes)\n" ++
        "Pages free:                             1000000.\n" ++
        "Pages active:                            500000.\n" ++
        "Pages inactive:                          250000.\n" ++
        "Pages speculative:                        10000.\n" ++
        "Pages wired down:                        300000.\n" ++
        "Pages purgeable:                          50000.\n" ++
        "File-backed pages:                       400000.\n" ++
        "Anonymous pages:                         600000.\n" ++
        "Pages occupied by compressor:            100000.\n" ++
        "Pageouts:                                   125.\n";
    var st = bx.parseVmStat(vm_text);
    st.swap_bytes = 2_000_000_000.0;
    st.gpu_in_use_bytes = 38_500_000_000.0;
    const s = bx.MemSample.fromStats(st, 120.0);
    const g: f64 = 16384.0 / 1e9;
    try std.testing.expectApproxEqAbs((300000.0 + 600000.0 - 50000.0 + 100000.0) * g, s.used_gb, 1e-9);
    try std.testing.expectApproxEqAbs(1000000.0 * g, s.free_gb, 1e-9);
    try std.testing.expectApproxEqAbs(250000.0 * g, s.inactive_gb, 1e-9);
    try std.testing.expectApproxEqAbs(100000.0 * g, s.compressor_gb, 1e-9);
    try std.testing.expectApproxEqAbs(@as(f64, 2.0), s.swap_gb, 1e-9);
    try std.testing.expectEqual(@as(i64, 5), s.pageouts);
    try std.testing.expectApproxEqAbs(@as(f64, 38.5), s.mlx_gb, 1e-9);
    try std.testing.expectApproxEqAbs((300000.0 + 500000.0 + 250000.0 + 100000.0) * g, s.physical_gb, 1e-9);
    try std.testing.expectApproxEqAbs(400000.0 * g, s.file_gb, 1e-9);
    try std.testing.expectApproxEqAbs(300000.0 * g, s.wired_gb, 1e-9);

    // Row format matches run1.py's 13-column TSV (target_gb stays empty, wired_gb last).
    var row_buf: [256]u8 = undefined;
    const row = try br.formatMemRow(&row_buf, "12:34:56", .decode, s);
    try std.testing.expect(std.mem.startsWith(u8, row, "12:34:56\tdecode\t"));
    try std.testing.expect(std.mem.indexOf(u8, row, "\t\t") != null);
    var col_count: usize = 0;
    var cit = std.mem.splitScalar(u8, std.mem.trimEnd(u8, row, "\n"), '\t');
    while (cit.next()) |_| col_count += 1;
    try std.testing.expectEqual(@as(usize, 13), col_count);

    // summarizeMemoryTsv: considers only prompt and decode rows (ignores load and end), matching parse_run.py.
    const tsv = br.MEM_TSV_HEADER ++
        "00:00:00\tload\t10.000\t\t1.000\t1.000\t0.100\t0.000\t9\t0.000\t99.000\t2.000\t5.000\n" ++
        "00:00:05\tprompt\t40.000\t\t12.500\t1.000\t0.100\t0.000\t0\t36.000\t45.250\t2.000\t35.000\n" ++
        "00:00:10\tdecode\t42.000\t\t8.250\t1.000\t0.100\t0.000\t0\t37.000\t47.750\t2.000\t36.000\n" ++
        "00:00:15\tend\t5.000\t\t0.500\t1.000\t0.100\t0.000\t4\t0.000\t120.000\t2.000\t5.000\n";
    const clean = br.summarizeMemoryTsv(tsv);
    try std.testing.expectApproxEqAbs(@as(f64, 8.25), clean.free_min_gb.?, 1e-9);
    try std.testing.expectApproxEqAbs(@as(f64, 7.683), clean.free_min_gib.?, 1e-3);
    try std.testing.expectEqual(@as(?i64, 0), clean.pageouts);
    try std.testing.expectApproxEqAbs(@as(f64, 47.75), clean.physical_max_gb.?, 1e-9);
    try std.testing.expectApproxEqAbs(@as(f64, 44.471), clean.physical_max_gib.?, 1e-3);
    try std.testing.expectApproxEqAbs(@as(f64, 0.931), clean.mlx_cold_jump_gib.?, 1e-3);
    try std.testing.expectApproxEqAbs(@as(f64, 0.931), clean.mlx_prompt_dip_gib.?, 1e-3);
    try std.testing.expect(!clean.distrusted());

    // Free-RAM GiB boundary & nonzero pageouts (matching abba_summary.py: free_min_gib < 5 or pageouts != 0):
    // 5.2 GB = 4.843 GiB (< 5 GiB -> distrusted), 5.0 GB = 4.657 GiB (distrusted), 5.5 GB = 5.122 GiB (clean).
    const tsv_52 = br.MEM_TSV_HEADER ++ "00:00:05\tprompt\t40.000\t\t5.200\t1.000\t0.100\t0.000\t0\t36.000\t45.000\t2.000\t35.000\n";
    const s52 = br.summarizeMemoryTsv(tsv_52);
    try std.testing.expect(s52.free_min_gib.? < 5.0);
    try std.testing.expect(s52.freeRamDistrusted());
    try std.testing.expect(s52.distrusted());

    const tsv_50 = br.MEM_TSV_HEADER ++ "00:00:05\tprompt\t40.000\t\t5.000\t1.000\t0.100\t0.000\t0\t36.000\t45.000\t2.000\t35.000\n";
    const s50 = br.summarizeMemoryTsv(tsv_50);
    try std.testing.expect(s50.freeRamDistrusted());

    const tsv_55 = br.MEM_TSV_HEADER ++ "00:00:05\tprompt\t40.000\t\t5.500\t1.000\t0.100\t0.000\t0\t36.000\t45.000\t2.000\t35.000\n";
    const s55 = br.summarizeMemoryTsv(tsv_55);
    try std.testing.expect(s55.free_min_gib.? > 5.0);
    try std.testing.expect(!s55.freeRamDistrusted());
    try std.testing.expect(!s55.distrusted());
    // Single prompt row with no decode rows: model-memory jump/dip do not apply.
    try std.testing.expect(s55.mlx_cold_jump_gib == null);
    try std.testing.expect(s55.mlx_prompt_dip_gib == null);

    // Nonzero pageouts (positive or negative from a failed vm_stat read) -> distrusted.
    try std.testing.expect((br.MemSummary{ .free_min_gib = 50.0, .pageouts = 1 }).freeRamDistrusted());
    try std.testing.expect((br.MemSummary{ .free_min_gib = 50.0, .pageouts = -3 }).freeRamDistrusted());
    try std.testing.expect(!(br.MemSummary{}).distrusted());

    // Model-memory cold jump >= 20 GiB ("weights not resident at load").
    const tsv_jump = br.MEM_TSV_HEADER ++
        "00:00:05\tprompt\t12.000\t\t50.000\t1.000\t0.100\t0.000\t0\t10.000\t20.000\t2.000\t10.000\n" ++
        "00:00:10\tdecode\t42.000\t\t40.000\t1.000\t0.100\t0.000\t0\t35.000\t45.000\t2.000\t35.000\n";
    const s_jump = br.summarizeMemoryTsv(tsv_jump);
    try std.testing.expect(s_jump.mlx_cold_jump_gib.? >= 20.0);
    try std.testing.expect(s_jump.mlxColdJumpDistrusted());
    try std.testing.expect(!s_jump.mlxPromptDipDistrusted());
    try std.testing.expect(s_jump.distrusted());

    // Model-memory prompt dip >= 50 GiB without >= 20 GiB cold jump ("residency churn").
    const tsv_dip = br.MEM_TSV_HEADER ++
        "00:00:05\tprompt\t110.000\t\t50.000\t1.000\t0.100\t0.000\t0\t100.000\t120.000\t2.000\t100.000\n" ++
        "00:00:10\tprompt\t50.000\t\t50.000\t1.000\t0.100\t0.000\t0\t40.000\t60.000\t2.000\t40.000\n" ++
        "00:00:15\tdecode\t115.000\t\t50.000\t1.000\t0.100\t0.000\t0\t105.000\t125.000\t2.000\t105.000\n";
    const s_dip = br.summarizeMemoryTsv(tsv_dip);
    try std.testing.expect(!s_dip.mlxColdJumpDistrusted());
    try std.testing.expect(s_dip.mlx_prompt_dip_gib.? >= 50.0);
    try std.testing.expect(s_dip.mlxPromptDipDistrusted());
    try std.testing.expect(s_dip.distrusted());

    // Prompt rows only (len >= 2, no decode rows): uses max(p_vals) as d_max.
    const tsv_ponly = br.MEM_TSV_HEADER ++
        "00:00:05\tprompt\t12.000\t\t50.000\t1.000\t0.100\t0.000\t0\t10.000\t20.000\t2.000\t10.000\n" ++
        "00:00:10\tprompt\t42.000\t\t50.000\t1.000\t0.100\t0.000\t0\t40.000\t45.000\t2.000\t35.000\n";
    const s_ponly = br.summarizeMemoryTsv(tsv_ponly);
    try std.testing.expectApproxEqAbs(@as(f64, 40.0), s_ponly.mlx_decode_max_gb.?, 1e-9);
    try std.testing.expect(s_ponly.mlxColdJumpDistrusted());

    // Decode rows only (no prompt rows): model-memory jump/dip do not apply.
    const tsv_donly = br.MEM_TSV_HEADER ++
        "00:00:05\tdecode\t42.000\t\t50.000\t1.000\t0.100\t0.000\t0\t35.000\t45.000\t2.000\t35.000\n" ++
        "00:00:10\tdecode\t42.000\t\t50.000\t1.000\t0.100\t0.000\t0\t80.000\t85.000\t2.000\t80.000\n";
    const s_donly = br.summarizeMemoryTsv(tsv_donly);
    try std.testing.expect(s_donly.mlx_cold_jump_gib == null);
    try std.testing.expect(s_donly.mlx_prompt_dip_gib == null);
    try std.testing.expect(!s_donly.distrusted());

    for (qs.bench.NOT_PORTED) |np| {
        try std.testing.expect(!std.mem.startsWith(u8, np, "MEM:"));
    }
}

test "bench render rule: a qsrv log has no request line, so its runs are unrecorded and alike" {
    const gpa = std.testing.allocator;
    var none = try qs.bench.renderOf(gpa, NO_DRAFTER_REQ, 17725);
    defer none.deinit(gpa);
    try std.testing.expect(none.thinking == null and none.key == null);
    var a = try qs.bench.renderOf(gpa, "POST /v1/chat/completions (1 msgs, max_tokens=16384, temp=0.00, thinking=false, sys=0b, user=59285b, tools=0b, tool_msgs=0)\n", 16384);
    defer a.deinit(gpa);
    try std.testing.expectEqual(@as(?bool, false), a.thinking);
    try std.testing.expectEqualStrings("/v1/chat/completions msgs=1 sys=0b user=59285b tools=0b tool_msgs=0 prompt_tokens=16384", a.key.?);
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

test "bench average: abba_summary's rule (prompt means skip a missing value; the average needs every run and every prompt's decode)" {
    const B = qs.bench;
    // A prompt's figure: each column's mean over the runs that have it (m()).
    const p01 = B.promptMean(&.{
        .{ .prefill_tok_s = 100, .decode_tok_s = 10, .ttft_s = 1, .wall_s = 3, .hit_pct = null, .peak_gib = 2 },
        .{ .prefill_tok_s = 300, .decode_tok_s = 30, .ttft_s = 3, .wall_s = 7, .hit_pct = 50, .peak_gib = 4 },
    });
    try std.testing.expectApproxEqAbs(@as(f64, 200), p01.prefill_tok_s.?, 1e-9);
    try std.testing.expectApproxEqAbs(@as(f64, 50), p01.hit_pct.?, 1e-9); // the one run that has it
    const none = B.promptMean(&.{.{ .prefill_tok_s = 1, .decode_tok_s = null, .ttft_s = 1, .wall_s = 1, .hit_pct = null, .peak_gib = 1 }});
    try std.testing.expect(none.hit_pct == null and none.decode_tok_s == null);
    // The average of the prompts: a column only when every prompt has it.
    const p14: B.Columns = .{ .prefill_tok_s = 400, .decode_tok_s = 40, .ttft_s = 2, .wall_s = 6, .hit_pct = null, .peak_gib = 4 };
    const avg = B.averageOfPrompts(&.{ p01, p14 });
    try std.testing.expectApproxEqAbs(@as(f64, 300), avg.prefill_tok_s.?, 1e-9);
    try std.testing.expectApproxEqAbs(@as(f64, 30), avg.decode_tok_s.?, 1e-9);
    try std.testing.expect(avg.hit_pct == null);
    // Shown only with every run there (a run marked "no" is there) and a decode figure for every prompt.
    try std.testing.expect(B.averageShown(4, 4, &.{ p01, p14 }));
    try std.testing.expect(!B.averageShown(3, 4, &.{ p01, p14 }));
    try std.testing.expect(!B.averageShown(4, 4, &.{ p01, none }));
}

// ---- whole runs against a stub server child

/// The test's own HTTP server on loopback: /health answers ok; the chat request gets the mode's reply. In mode `ok` each
/// token waits until the run has reached its phase, so no test depends on how fast the computer is.
const Stub = struct {
    io: std.Io,
    server: std.Io.net.Server,
    mode: Mode,
    /// Chat requests to answer before it ends.
    chats: usize,
    /// The run writes it, through `Timing.phase` or `Timing.mem_row`.
    phase: std.atomic.Value(br.MemPhase) = .init(.load),
    times: Times = .{},
    thread: std.Thread,

    /// When the stub got the last chat request, sent its tokens, and saw that the client had read the first one.
    const Times = struct { request_ns: u64 = 0, first_ns: u64 = 0, read_ns: u64 = 0, last_ns: u64 = 0 };

    const Mode = enum { ok, http500, error_event };

    fn start(self: *Stub, io: std.Io, mode: Mode, chats: usize) !void {
        var addr: std.Io.net.IpAddress = .{ .ip4 = .loopback(0) };
        const server = try addr.listen(io, .{});
        self.* = .{ .io = io, .server = server, .mode = mode, .chats = chats, .thread = undefined };
        errdefer self.server.deinit(io);
        self.thread = try std.Thread.spawn(.{}, serve, .{self});
    }

    fn port(self: *const Stub) u16 {
        return self.server.socket.address.getPort();
    }

    /// If a run never sent its request, the stub still waits: one connection ends it.
    fn end(self: *Stub) !void {
        const io = self.io;
        const addr: std.Io.net.IpAddress = .{ .ip4 = .loopback(self.port()) };
        if (std.Io.net.IpAddress.connect(&addr, io, .{ .mode = .stream })) |c| {
            var cc = c;
            cc.close(io);
        } else |_| {}
        // Every wait has a limit: a stub that does not finish fails the test instead of hanging it.
        var done: std.atomic.Value(bool) = .init(false);
        const limit = try std.Thread.spawn(.{}, stubLimit, .{ io, &done });
        self.thread.join();
        done.store(true, .release);
        limit.join();
        self.server.deinit(io);
    }

    fn contentLength(head: []const u8) usize {
        var it = std.mem.splitSequence(u8, head, "\r\n");
        while (it.next()) |l| {
            if (std.ascii.startsWithIgnoreCase(l, "content-length:")) return std.fmt.parseInt(usize, std.mem.trim(u8, l["content-length:".len..], " "), 10) catch 0;
        }
        return 0;
    }

    fn send(w: *std.Io.Writer, bytes: []const u8) void {
        w.writeAll(bytes) catch {};
        w.flush() catch {};
    }

    /// A later phase counts too: the phase `end` of a failed request frees the stub.
    fn waitPhase(self: *Stub, phase: br.MemPhase) void {
        while (@intFromEnum(self.phase.load(.acquire)) < @intFromEnum(phase)) self.pause();
    }

    fn pause(self: *Stub) void {
        self.io.sleep(std.Io.Duration.fromMilliseconds(5), .awake) catch {};
    }

    fn serve(self: *Stub) void {
        const gpa = std.heap.page_allocator;
        while (true) {
            const conn = self.server.accept(self.io) catch return;
            defer conn.close(self.io);
            var rbuf: [8192]u8 = undefined;
            var r = conn.reader(self.io, &rbuf);
            var req: std.ArrayList(u8) = .empty;
            defer req.deinit(gpa);
            var need: ?usize = null;
            while (need == null or req.items.len < need.?) {
                r.interface.fillMore() catch break;
                const b = r.interface.buffered();
                req.appendSlice(gpa, b) catch return;
                r.interface.toss(b.len);
                if (need == null) {
                    if (std.mem.indexOf(u8, req.items, "\r\n\r\n")) |sep| need = sep + 4 + contentLength(req.items[0..sep]);
                }
            }
            // The test's wake-up connection sends nothing: no reply, no write to a closed socket.
            if (need == null) return;
            var wbuf: [4096]u8 = undefined;
            var w = conn.writer(self.io, &wbuf);
            if (std.mem.startsWith(u8, req.items, "GET /health")) {
                send(&w.interface, "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: 15\r\nConnection: close\r\n\r\n{\"status\":\"ok\"}");
                continue;
            }
            switch (self.mode) {
                .http500 => send(&w.interface, "HTTP/1.1 500 Internal Server Error\r\nContent-Length: 4\r\nConnection: close\r\n\r\nboom"),
                .error_event => send(&w.interface, comptime "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n" ++
                    outcomeStream("", "error", "0", true, "StreamedCallTooWide")),
                .ok => {
                    self.times.request_ns = awakeNs(self.io);
                    send(&w.interface, "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n");
                    self.waitPhase(.prompt);
                    self.pause();
                    self.times.first_ns = awakeNs(self.io);
                    send(&w.interface, ev("{\"choices\":[{\"delta\":{\"content\":\"a\"},\"finish_reason\":null}]}"));
                    self.waitPhase(.decode);
                    self.times.read_ns = awakeNs(self.io);
                    self.pause();
                    self.times.last_ns = awakeNs(self.io);
                    send(&w.interface, ev("{\"choices\":[{\"delta\":{\"content\":\"b\"},\"finish_reason\":\"stop\"}]}") ++
                        ev("{\"choices\":[],\"usage\":{\"prompt_tokens\":9,\"completion_tokens\":3}}") ++ "data: [DONE]\n\n");
                },
            }
            self.chats -= 1;
            if (self.chats == 0) return;
        }
    }
};

fn awakeNs(io: std.Io) u64 {
    return @intCast(std.Io.Clock.awake.now(io).nanoseconds);
}

const Quiet = struct {
    pub fn state(_: Quiet, _: []const u8) void {}
};

const STUB_TIMING: br.Timing = .{
    .health_polls = 40,
    .health_sleep_ms = 50,
    .health_poll_ms = 1000,
    .request_idle_ms = 30_000,
    .stop_wait_ms = 30_000,
    .mem_interval_ms = 0,
};

/// One run of `runOne` with a `/bin/sh` child standing in for qsrv: it logs `listen_line` (and the request line when it
/// gets SIGTERM, if `req_line` is set) and the test's own server answers the requests.
fn stubRun(mode: Stub.Mode, comptime script_fmt: []const u8, req_line: []const u8, extra: struct { forbid: []const br.Pattern = &.{}, sample_mem: bool = false, times: ?*Stub.Times = null }) !br.RunOutcome {
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    var stub: Stub = undefined;
    try stub.start(io, mode, 1);
    const script = try std.fmt.allocPrint(gpa, script_fmt, .{ stub.port(), req_line });
    defer gpa.free(script);
    var timing = STUB_TIMING;
    if (extra.sample_mem) {
        timing.mem_interval_ms = 100;
        timing.mem_row = &stub.phase;
    } else timing.phase = &stub.phase;
    const out = br.runOne(io, gpa, .{
        .server_argv = &.{ "/bin/sh", "-c", script },
        .body = "{\"messages\":[],\"stream\":true}",
        .measured = true,
        .cool_gate = false,
        .box_wait = false,
        .valid_forbid = extra.forbid,
        .timing = timing,
    }, Quiet{});
    try stub.end();
    if (extra.times) |t| t.* = stub.times;
    return out;
}

const STUB_LIMIT_MS: i64 = 15_000;

fn stubLimit(io: std.Io, done: *std.atomic.Value(bool)) void {
    var waited: i64 = 0;
    while (!done.load(.acquire)) : (waited += 50) {
        if (waited > STUB_LIMIT_MS) @panic("bench_tests: the stub server did not finish within 15 s after the run");
        io.sleep(std.Io.Duration.fromMilliseconds(50), .awake) catch {};
    }
}

const SERVE_SCRIPT = "echo 'qsrv: start listening=127.0.0.1:{d}' >&2; trap 'echo \"{s}\" >&2; exit 0' TERM; while :; do sleep 0.05; done";
const GOOD_REQ = "qsrv: req id=1 cached_tokens=0 prompt_tokens=9 completion_tokens=3 spec_mode=none rounds=3 drafted=0 accepted=0 peak_bytes=1073741824";

test "bench run: a stub child: TTFT and the decode window as sent, the request line read" {
    const gpa = std.testing.allocator;
    var times: Stub.Times = .{};
    const start_ns = awakeNs(std.testing.io);
    var out = try stubRun(.ok, SERVE_SCRIPT, GOOD_REQ, .{ .times = &times });
    const end_ns = awakeNs(std.testing.io);
    defer out.deinit(gpa);
    if (out.stop) |s| std.debug.print("stop: {s}\nlog: {s}\n", .{ s, out.log });
    try std.testing.expect(out.stop == null);
    try std.testing.expect(out.invalid == null);
    const m = out.measured.?;
    // The client read token 1 between first_ns and read_ns, and token 2 after last_ns.
    const ttft_ns = m.result.ttft_s.? * 1e9;
    const window_ns = 2.0 / m.result.decode_tok_s.? * 1e9; // (3 - 1) tokens over the window
    try expectBetween(times.first_ns - times.request_ns, ttft_ns, times.read_ns - start_ns);
    try expectBetween(times.last_ns - times.read_ns, window_ns, end_ns - times.first_ns);
    try std.testing.expectEqual(@as(u64, 3), m.result.completion_tokens);
    try std.testing.expectEqual(@as(?u64, 1073741824), m.req.peak_bytes);
    try std.testing.expect(std.mem.indexOf(u8, out.log, "qsrv: req id=1") != null);
}

fn expectBetween(low: u64, got: f64, high: u64) !void {
    errdefer std.debug.print("{d} ns is not between {d} and {d}\n", .{ got, low, high });
    const rounding = 1000;
    try std.testing.expect(got + rounding >= @as(f64, @floatFromInt(low)) and got - rounding <= @as(f64, @floatFromInt(high)));
}

test "bench run: an HTTP error stops the cell; an error event marks the run not valid and the cell goes on" {
    const gpa = std.testing.allocator;
    var e500 = try stubRun(.http500, SERVE_SCRIPT, GOOD_REQ, .{});
    defer e500.deinit(gpa);
    try std.testing.expect(std.mem.indexOf(u8, e500.stop.?, "HTTP/1.1 500 Internal Server Error: boom") != null);

    var err_ev = try stubRun(.error_event, SERVE_SCRIPT, GOOD_REQ, .{});
    defer err_ev.deinit(gpa);
    try std.testing.expect(err_ev.stop == null);
    try std.testing.expectEqualStrings("error: StreamedCallTooWide", err_ev.invalid.?);
}

test "bench cell: a run that stops the cell is not valid in the JSON record (#2090)" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const json_path = try std.fmt.allocPrint(gpa, ".zig-cache/tmp/{s}/bench.json", .{&tmp.sub_path});
    defer gpa.free(json_path);
    var workloads = try qs.bench.loadBuiltinWorkloads(gpa, null);
    defer workloads.deinit(gpa);

    // A link to nothing: the runs folder does not exist yet, and cannot be made.
    const link = try std.fmt.allocPrint(gpa, ".zig-cache/tmp/{s}/runs", .{&tmp.sub_path});
    defer gpa.free(link);
    try tmp.dir.symLink(io, "nothing", "runs", .{});

    for ([_]struct { settings: ?[]const u8 = null, runs: ?[]const u8 = null, why: []const u8 }{
        // The server ends at once.
        .{ .why = "server died" },
        // No server is started.
        .{ .settings = "{\"other\":1}", .why = "--settings takes only" },
        .{ .runs = link, .why = "cannot make the run folder" },
    }) |row| {
        errdefer std.debug.print("row {s}\n", .{row.why});
        var out: std.Io.Writer.Allocating = .init(gpa);
        defer out.deinit();
        var progress: std.Io.Writer.Allocating = .init(gpa);
        defer progress.deinit();
        try std.testing.expectError(error.CellStopped, qs.bench.runCell(io, gpa, &workloads, .{
            .server_argv = &.{ "/bin/sh", "-c", "exit 3" },
            .user = .{},
            .settings_json = row.settings,
            .runs_dir = row.runs,
            .json_path = json_path,
            .cool_gate = false,
            .box_wait = false,
            .timing = STUB_TIMING,
        }, &out.writer, &progress.writer));

        const bytes = try tmp.dir.readFileAlloc(io, "bench.json", gpa, .limited(1 << 20));
        defer gpa.free(bytes);
        const parsed = try std.json.parseFromSlice(std.json.Value, gpa, bytes, .{});
        defer parsed.deinit();
        const record = parsed.value.object;
        const runs = record.get("runs").?.array.items;
        try std.testing.expectEqual(@as(usize, 1), runs.len);
        try std.testing.expect(std.mem.startsWith(u8, runs[0].object.get("valid").?.string, row.why));
        // The reason of the run is not given twice.
        const whys = record.get("why").?.array.items;
        try std.testing.expectEqual(@as(usize, 2), whys.len);
        try std.testing.expect(std.mem.startsWith(u8, whys[0].string, "the cell stopped: "));
        try std.testing.expect(std.mem.endsWith(u8, whys[1].string, " measured runs ran"));
        try std.testing.expectEqualStrings("incomplete", record.get("verdict").?.string);
    }
}

test "bench cell: a server with its own HOME uses the packages of the user (#2090)" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.createDirPath(io, "home/.quickpack/global");
    try tmp.dir.writeFile(io, .{ .sub_path = "home/.quickpack/global/engine", .data = "" });
    const root = try tmp.dir.realPathFileAlloc(io, ".", gpa);
    defer gpa.free(root);
    const home = try std.fs.path.join(gpa, &.{ root, "home" });
    defer gpa.free(home);
    const quickpack_home = try std.fs.path.join(gpa, &.{ home, ".quickpack" });
    defer gpa.free(quickpack_home);
    var all = try qs.bench.loadBuiltinWorkloads(gpa, null);
    defer all.deinit(gpa);
    var one = all;
    one.items = all.items[0..1];
    const n_runs = 1 + qs.bench.MEASURED_PER_PROMPT;

    for ([_]struct { name: []const u8, user: qs.bench.UserEnv }{
        .{ .name = "home", .user = .{ .home = home } },
        .{ .name = "quickpack-home", .user = .{ .quickpack_home = quickpack_home, .home = "/not/used" } },
    }) |row| {
        const runs_dir = try std.fmt.allocPrint(gpa, "{s}/runs-{s}", .{ root, row.name });
        defer gpa.free(runs_dir);
        var stub: Stub = undefined;
        try stub.start(io, .ok, n_runs);
        var timing = STUB_TIMING;
        timing.phase = &stub.phase;
        // The stand-in looks for its engine where qsrv does, and its HOME must be the folder of the run.
        const script = try std.fmt.allocPrint(gpa, "case \"$HOME\" in */runs-{s}/*) ;; *) exit 4;; esac; " ++
            "[ -f \"${{QUICKPACK_HOME:-$HOME/.quickpack}}/global/engine\" ] || exit 3; " ++ SERVE_SCRIPT, .{ row.name, stub.port(), GOOD_REQ });
        defer gpa.free(script);
        var out: std.Io.Writer.Allocating = .init(gpa);
        defer out.deinit();
        var progress: std.Io.Writer.Allocating = .init(gpa);
        defer progress.deinit();
        const ran = qs.bench.runCell(io, gpa, &one, .{
            .server_argv = &.{ "/bin/sh", "-c", script },
            .user = row.user,
            .runs_dir = runs_dir,
            .cool_gate = false,
            .box_wait = false,
            .timing = timing,
        }, &out.writer, &progress.writer);
        try stub.end();
        errdefer std.debug.print("row {s}\n{s}\n", .{ row.name, progress.written() });
        try ran;
        try std.testing.expect(std.mem.indexOf(u8, progress.written(), "not valid") == null);
        try std.testing.expectEqual(n_runs, std.mem.count(u8, progress.written(), " valid"));
    }
}

test "bench run: a server that dies, no request line, no drafted count, and a forbidden log line" {
    const gpa = std.testing.allocator;
    var died = try stubRun(.ok, "echo 'loading {d} {s}' >&2; exit 3", "", .{});
    defer died.deinit(gpa);
    try std.testing.expectEqualStrings("server died", died.stop.?);

    var no_req = try stubRun(.ok, "echo 'qsrv: start listening=127.0.0.1:{d}' >&2; trap 'exit 0' TERM; while :; do sleep 0.05; done # {s}", "", .{});
    defer no_req.deinit(gpa);
    try std.testing.expectEqualStrings("the server log has no 'qsrv: req' line", no_req.stop.?);

    var bare = try stubRun(.ok, SERVE_SCRIPT, "qsrv: req id=1 cached_tokens=0 spec_mode=none rounds=3", .{});
    defer bare.deinit(gpa);
    try std.testing.expectEqualStrings("the 'qsrv: req' line has no numeric drafted=", bare.stop.?);

    var diag: rx.Diagnostic = .{};
    var re = try rx.compile(gpa, "^qsrv: req .* peak_bytes=1073741824", &diag);
    defer re.deinit(gpa);
    var forbidden = try stubRun(.ok, SERVE_SCRIPT, GOOD_REQ, .{ .forbid = &.{.{ .source = "^qsrv: req .* peak_bytes=1073741824", .re = re }} });
    defer forbidden.deinit(gpa);
    try std.testing.expect(forbidden.stop == null);
    try std.testing.expect(std.mem.startsWith(u8, forbidden.invalid.?, "the server log has a forbidden line"));
}

test "bench run: macOS memory timeline sampler writes memory.tsv and summarizes prompt/decode rows" {
    if (builtin.os.tag != .macos) return;
    const gpa = std.testing.allocator;
    var out = try stubRun(.ok, SERVE_SCRIPT, GOOD_REQ, .{ .sample_mem = true });
    defer out.deinit(gpa);
    try std.testing.expect(out.stop == null);
    try std.testing.expect(out.invalid == null);
    const tsv = out.memory_tsv orelse return error.TestExpectedMemoryTsv;
    try std.testing.expect(std.mem.startsWith(u8, tsv, br.MEM_TSV_HEADER));
    // The stub sends each token after the sampler has written a row of that phase.
    try std.testing.expect(std.mem.indexOf(u8, tsv, "\tprompt\t") != null);
    try std.testing.expect(std.mem.indexOf(u8, tsv, "\tdecode\t") != null);
    try std.testing.expect(out.mem_summary.free_min_gb != null);
    try std.testing.expect(out.mem_summary.pageouts != null);
    try std.testing.expect(out.mem_summary.physical_max_gb != null);
    try std.testing.expect(out.mem_summary.physical_max_gb.? > 0);
}
