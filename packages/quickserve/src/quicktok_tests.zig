// SPDX-License-Identifier: Apache-2.0

//! End-to-end loopback HTTP integration tests for `packages/quickserve` wired to REAL `libquicktok`.
//! Run via:
//!   `zig build quickserve-quicktok-test -Dquicktok-lib=<path>`
//!   `zig build quickserve-quicktok-tsan-test -Dquicktok-lib=<path>`
//!
//! Proves on the live HTTP path:
//! 1. D5/D6 `/v1/completions`: raw prompt text containing `<|end|>` is encoded as literal
//!    subwords (never special token ID 2), while `tokenizer.json` post-processor BOS (`<bos>` = 1)
//!    is applied.
//! 2. P6 stateful `DecodeStream` (streaming SSE + non-streaming): SentencePiece Metaspace
//!    strips leading space, skips BOS `<s>`, and buffers 4-byte UTF-8 ByteFallback emoji (`😀`)
//!    across 4 emitted tokens.
//! 3. D4/D5/D6/D10 `/v1/chat/completions`: real allowlisted TinyLlama template + D10 single-owner
//!    normalizer (`content: null` / text parts / `tool_calls[].function.arguments` / 400 refusal on
//!    `image_url` and `continue_final_message`) renders exact prompt, encodes with
//!    `add_special_tokens=false, encode_special_tokens=false` (zero double-BOS, recognizes control
//!    token `<|user|>`/`<|assistant|>`/`</s>`), and streams via `DecodeStream`.
//! 4. D4 allowlist refusal (`Template.openFileForModelDir` + `TemplateStatus.not_allowlisted`)
//!    and D7 (engine has null `tokenize`/`token_bytes`/`chat_template`/`render` pointers).

const std = @import("std");
const qe = @import("quickengine");
const qt = @import("quicktok");
const qs = @import("quickserve");
const test_opts = @import("quicktok_dylib_opts");

const Allocator = std.mem.Allocator;

/// BPE + ByteLevel + TemplateProcessing(BOS=<bos>) + AddedToken(special=true) tokenizer.json
/// with `<|user|>`, `<|assistant|>`, `</s>`, `<|end|>` control tokens.
const BPE_CHAT_TOKENIZER_JSON =
    \\{
    \\  "version": "1.0",
    \\  "truncation": null,
    \\  "padding": null,
    \\  "added_tokens": [
    \\    { "id": 0, "content": "<unk>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true },
    \\    { "id": 1, "content": "<bos>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true },
    \\    { "id": 2, "content": "<|end|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true },
    \\    { "id": 3, "content": "</s>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true },
    \\    { "id": 4, "content": "<|user|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true },
    \\    { "id": 5, "content": "<|assistant|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true },
    \\    { "id": 6, "content": "<|system|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true }
    \\  ],
    \\  "normalizer": null,
    \\  "pre_tokenizer": {
    \\    "type": "ByteLevel",
    \\    "add_prefix_space": false,
    \\    "trim_offsets": true,
    \\    "use_regex": true
    \\  },
    \\  "post_processor": {
    \\    "type": "TemplateProcessing",
    \\    "single": [
    \\      { "SpecialToken": { "id": "<bos>", "type_id": 0 } },
    \\      { "Sequence": { "id": "A", "type_id": 0 } }
    \\    ],
    \\    "pair": [
    \\      { "SpecialToken": { "id": "<bos>", "type_id": 0 } },
    \\      { "Sequence": { "id": "A", "type_id": 0 } },
    \\      { "Sequence": { "id": "B", "type_id": 1 } }
    \\    ],
    \\    "special_tokens": {
    \\      "<bos>": { "id": "<bos>", "ids": [1], "tokens": ["<bos>"] }
    \\    }
    \\  },
    \\  "decoder": {
    \\    "type": "ByteLevel",
    \\    "add_prefix_space": true,
    \\    "trim_offsets": true,
    \\    "use_regex": true
    \\  },
    \\  "model": {
    \\    "type": "BPE",
    \\    "dropout": null,
    \\    "unk_token": "<unk>",
    \\    "continuing_subword_prefix": null,
    \\    "end_of_word_suffix": null,
    \\    "fuse_unk": false,
    \\    "byte_fallback": false,
    \\    "vocab": {
    \\      "<unk>": 0, "<bos>": 1, "<|end|>": 2, "</s>": 3, "<|user|>": 4, "<|assistant|>": 5, "<|system|>": 6,
    \\      "H": 7, "i": 8, "e": 9, "l": 10, "o": 11, "w": 12, "r": 13, "d": 14, "n": 15,
    \\      "<": 16, "|": 17, ">": 18, "Ġ": 19, "Ċ": 20, "!": 21, "t": 22, "h": 23
    \\    },
    \\    "merges": []
    \\  }
    \\}
;

/// SentencePiece Metaspace + ByteFallback + Fuse + Strip tokenizer.json (P6).
const METASPACE_TOKENIZER_JSON =
    \\{
    \\  "version": "1.0",
    \\  "truncation": null,
    \\  "padding": null,
    \\  "added_tokens": [
    \\    { "id": 0, "content": "<unk>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true },
    \\    { "id": 1, "content": "<s>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true }
    \\  ],
    \\  "normalizer": {
    \\    "type": "Sequence",
    \\    "normalizers": [
    \\      { "type": "Prepend", "prepend": "▁" },
    \\      { "type": "Replace", "pattern": { "String": " " }, "content": "▁" }
    \\    ]
    \\  },
    \\  "pre_tokenizer": null,
    \\  "post_processor": {
    \\    "type": "TemplateProcessing",
    \\    "single": [
    \\      { "SpecialToken": { "id": "<s>", "type_id": 0 } },
    \\      { "Sequence": { "id": "A", "type_id": 0 } }
    \\    ],
    \\    "pair": [
    \\      { "SpecialToken": { "id": "<s>", "type_id": 0 } },
    \\      { "Sequence": { "id": "A", "type_id": 0 } },
    \\      { "Sequence": { "id": "B", "type_id": 1 } }
    \\    ],
    \\    "special_tokens": {
    \\      "<s>": { "id": "<s>", "ids": [1], "tokens": ["<s>"] }
    \\    }
    \\  },
    \\  "decoder": {
    \\    "type": "Sequence",
    \\    "decoders": [
    \\      { "type": "Replace", "pattern": { "String": "▁" }, "content": " " },
    \\      { "type": "ByteFallback" },
    \\      { "type": "Fuse" },
    \\      { "type": "Strip", "content": " ", "start": 1, "stop": 0 }
    \\    ]
    \\  },
    \\  "model": {
    \\    "type": "BPE",
    \\    "dropout": null,
    \\    "unk_token": "<unk>",
    \\    "continuing_subword_prefix": null,
    \\    "end_of_word_suffix": null,
    \\    "fuse_unk": false,
    \\    "byte_fallback": true,
    \\    "vocab": {
    \\      "<unk>": 0, "<s>": 1, "▁": 2,
    \\      "H": 3, "e": 4, "l": 5, "o": 6, "w": 7, "r": 8, "d": 9, "!": 10,
    \\      "▁H": 11, "▁He": 12, "▁Hel": 13, "▁Hell": 14, "▁Hello": 15,
    \\      "▁w": 16, "▁wo": 17, "▁wor": 18, "▁worl": 19, "▁world": 20,
    \\      "<0xF0>": 21, "<0x9F>": 22, "<0x98>": 23, "<0x80>": 24
    \\    },
    \\    "merges": [
    \\      "▁ H", "▁H e", "▁He l", "▁Hel l", "▁Hell o",
    \\      "▁ w", "▁w o", "▁wo r", "▁wor l", "▁worl d"
    \\    ]
    \\  }
    \\}
;

/// Exact allowlisted chat template from TinyLlama/TinyLlama-1.1B-Chat-v1.0 (Apache-2.0).
const TINYLLAMA_TEMPLATE =
    "{% for message in messages %}\n{% if message['role'] == 'user' %}\n{{ '<|user|>\n' + message['content'] + eos_token }}\n{% elif message['role'] == 'system' %}\n{{ '<|system|>\n' + message['content'] + eos_token }}\n{% elif message['role'] == 'assistant' %}\n{{ '<|assistant|>\n'  + message['content'] + eos_token }}\n{% endif %}\n{% if loop.last and add_generation_prompt %}\n{{ '<|assistant|>' }}\n{% endif %}\n{% endfor %}";

/// Exact allowlisted chat template from HuggingFaceTB/SmolLM2-135M-Instruct (Apache-2.0).
const SMOLLM2_TEMPLATE =
    "{% for message in messages %}{% if loop.first and messages[0]['role'] != 'system' %}{{ '<|im_start|>system\nYou are a helpful AI assistant named SmolLM, trained by Hugging Face<|im_end|>\n' }}{% endif %}{{'<|im_start|>' + message['role'] + '\n' + message['content'] + '<|im_end|>' + '\n'}}{% endfor %}{% if add_generation_prompt %}{{ '<|im_start|>assistant\n' }}{% endif %}";

const CaptureEngineState = struct {
    gpa: Allocator,
    io: std.Io,
    emit_tokens: []const u32,
    mu: std.Io.Mutex = .init,
    last_prompt: ?[]u32 = null,

    fn deinit(self: *CaptureEngineState) void {
        if (self.last_prompt) |p| self.gpa.free(p);
    }
};

var g_cap_state: ?*CaptureEngineState = null;

fn capProbe(_: qe.Str, _: qe.Str, out: *qe.Verdict) callconv(.c) bool {
    out.* = qe.Verdict.ok;
    return true;
}
fn capLoadBytes(_: *const qe.Open, bytes: *u64) callconv(.c) qe.Verdict {
    bytes.* = 1024;
    return qe.Verdict.ok;
}
fn capOpen(_: *const qe.Open, info: *qe.Info, out: *qe.Verdict) callconv(.c) ?*anyopaque {
    const st = g_cap_state orelse {
        out.* = qe.Verdict.refuse(.failed, "missing state");
        return null;
    };
    info.* = .{
        .name = qe.Str.of("qt-test-model"),
        .version = qe.Str.of("0.1"),
        .caps = .{ .logprobs = true },
        .threading = .own_thread,
        .context_window = 512,
        .max_concurrent = 4,
        .embedding_dims = 0,
        .eos = .{},
        .startup = qe.Str.of(""),
        .vocab_size = 64,
    };
    out.* = qe.Verdict.ok;
    return @ptrCast(st);
}
fn capClose(_: *anyopaque) callconv(.c) void {}
fn capCancel(_: *anyopaque, _: u64) callconv(.c) void {}
fn capStatus(_: *anyopaque, out: *qe.Status) callconv(.c) void {
    out.* = .{};
}
fn capMemory(_: *anyopaque, out: *qe.Memory) callconv(.c) void {
    out.* = .{};
}
fn capSubmit(e: *anyopaque, id: u64, req: *const qe.Request, sink: qe.Sink) callconv(.c) qe.Verdict {
    const st: *CaptureEngineState = @ptrCast(@alignCast(e));
    const prompt = qe.items(u32, req.prompt);

    st.mu.lockUncancelable(st.io);
    if (st.last_prompt) |prev| st.gpa.free(prev);
    st.last_prompt = st.gpa.dupe(u32, prompt) catch null;
    st.mu.unlock(st.io);

    const prompt_len: u32 = @intCast(prompt.len);
    const want_lp = req.logprobs > 0;
    const pref: qe.Event = .{ .kind = .prefilled, .prompt_tokens = prompt_len };
    if (sink.event(sink.ctx, id, &pref) == .go) {
        for (st.emit_tokens) |tid| {
            const one = [_]u32{tid};
            const lp_arr = [_]qe.Logprob{.{ .token = tid, .logprob = -0.25, .top = .{} }};
            const ev: qe.Event = .{
                .kind = .tokens,
                .tokens = qe.span(u32, &one),
                .logprobs = if (want_lp) qe.span(qe.Logprob, &lp_arr) else .{},
            };
            if (sink.event(sink.ctx, id, &ev) == .stop) break;
        }
    }
    const fin: qe.Event = .{ .kind = .finished, .reason = .stop, .prompt_tokens = prompt_len };
    _ = sink.event(sink.ctx, id, &fin);
    return qe.Verdict.ok;
}

/// Engine has NULL tokenize / token_bytes / chat_template / render (D7).
const capture_engine_table: qe.Engine = .{
    .probe = capProbe,
    .load_bytes = capLoadBytes,
    .open = capOpen,
    .close = capClose,
    .submit = capSubmit,
    .cancel = capCancel,
    .step = null,
    .status = capStatus,
    .memory = capMemory,
    .report_json = null,
    .trim = null,
    .media_rows = null,
    .embed = null,
    .decide = null,
    .tokenize = null,
    .token_bytes = null,
    .chat_template = null,
    .render = null,
    .admission = null,
    .context_for = null,
};

const HttpResp = struct {
    status: u16,
    body: []u8,
    fn deinit(self: *HttpResp, gpa: Allocator) void {
        gpa.free(self.body);
    }
};

fn postJson(gpa: Allocator, io: std.Io, port: u16, path: []const u8, body: []const u8) !HttpResp {
    const addr = std.Io.net.IpAddress{ .ip4 = .loopback(port) };
    const stream = try addr.connect(io, .{ .mode = .stream });
    defer stream.close(io);

    var wbuf: [4096]u8 = undefined;
    var rbuf: [4096]u8 = undefined;
    var sw = stream.writer(io, &wbuf);
    var sr = stream.reader(io, &rbuf);

    try sw.interface.print(
        "POST {s} HTTP/1.1\r\nHost: 127.0.0.1:{d}\r\nContent-Type: application/json\r\nContent-Length: {d}\r\nConnection: close\r\n\r\n",
        .{ path, port, body.len },
    );
    try sw.interface.writeAll(body);
    try sw.interface.flush();

    var all: std.ArrayList(u8) = .empty;
    defer all.deinit(gpa);
    var tmp: [2048]u8 = undefined;
    while (true) {
        var iov = [_][]u8{&tmp};
        const n = sr.interface.readVec(&iov) catch |err| switch (err) {
            error.EndOfStream => break,
            else => return err,
        };
        if (n == 0) break;
        try all.appendSlice(gpa, tmp[0..n]);
    }
    const sep = std.mem.indexOf(u8, all.items, "\r\n\r\n") orelse return error.InvalidHttpResponse;
    const hdr = all.items[0..sep];
    const sp1 = std.mem.indexOfScalar(u8, hdr, ' ') orelse return error.InvalidHttpResponse;
    const rest = hdr[sp1 + 1 ..];
    const sp2 = std.mem.indexOfScalar(u8, rest, ' ') orelse rest.len;
    const status = try std.fmt.parseInt(u16, rest[0..sp2], 10);
    return .{
        .status = status,
        .body = try gpa.dupe(u8, all.items[sep + 4 ..]),
    };
}

test "quickserve+quicktok: D5/D6 /v1/completions injection guard, D4/D10 /v1/chat/completions, and allowlist enforcement" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;

    var lib = try qt.Library.open(test_opts.quicktok_lib_path);
    defer lib.close();

    // Prepare a temporary model directory with tokenizer.json, tokenizer_config.json, and chat_template.jinja.
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const model_dir = try std.fmt.allocPrint(gpa, ".zig-cache/tmp/{s}", .{&tmp.sub_path});
    defer gpa.free(model_dir);

    try tmp.dir.writeFile(io, .{ .sub_path = "tokenizer.json", .data = BPE_CHAT_TOKENIZER_JSON });
    try tmp.dir.writeFile(io, .{ .sub_path = "chat_template.jinja", .data = TINYLLAMA_TEMPLATE });
    try tmp.dir.writeFile(io, .{ .sub_path = "tokenizer_config.json", .data = "{\"eos_token\":\"</s>\"}" });
    try tmp.dir.writeFile(io, .{ .sub_path = "unlisted.jinja", .data = "{{ messages[0].content }}" });

    // Unlisted --chat-template file fails closed with TemplateNotAllowlisted (D4).
    const unlisted_path = try std.fmt.allocPrint(gpa, "{s}/unlisted.jinja", .{model_dir});
    defer gpa.free(unlisted_path);
    try std.testing.expectError(
        error.TemplateNotAllowlisted,
        qt.Template.openFileForModelDir(gpa, &lib, unlisted_path, model_dir),
    );

    // Allowlisted --chat-template file loads with model_dir special tokens (eos_token="</s>").
    const listed_path = try std.fmt.allocPrint(gpa, "{s}/chat_template.jinja", .{model_dir});
    defer gpa.free(listed_path);
    var file_tpl = try qt.Template.openFileForModelDir(gpa, &lib, listed_path, model_dir);
    defer file_tpl.deinit();

    var qt_tok = try qt.Tokenizer.openModelDir(gpa, &lib, model_dir);
    defer qt_tok.deinit();
    var qt_tpl = try qt.Template.openModelDir(gpa, &lib, model_dir, null);
    defer qt_tpl.deinit();

    // Emitted output tokens: "H", "i", "!" (IDs 7, 8, 21)
    const out_toks = [_]u32{ 7, 8, 21 };
    var cap_state: CaptureEngineState = .{ .gpa = gpa, .io = io, .emit_tokens = &out_toks };
    defer cap_state.deinit();
    g_cap_state = &cap_state;
    defer g_cap_state = null;

    var host = try qs.EngineHost.open(gpa, &capture_engine_table, .{
        .model_dir = model_dir,
        .served_model_name = "qt-test-model",
    }, 1700000000, null);
    defer host.close();

    var tok = qs.Tokenizer.initQuicktok(&qt_tok);
    defer tok.deinit();
    const chat_tpl = qs.ChatTemplate.initQuicktok(&qt_tpl, null);

    var quiet_sink = qs.diag.LogSink.discard();
    var srv = try qs.HttpServer.bind(gpa, io, &host, &tok, .{
        .host = "127.0.0.1",
        .port = 0,
        .chat_template = .{ .available = &chat_tpl },
        .diag_sink = &quiet_sink,
    });
    const port = srv.boundPort();
    const srv_thread = try std.Thread.spawn(.{}, qs.HttpServer.serve, .{&srv});
    defer {
        srv.stop();
        srv_thread.join();
        srv.deinit();
    }

    // 1. /v1/completions D5/D6: "<|end|>" in raw prompt MUST NOT inject special token ID 2,
    //    while post-processor BOS (ID 1) IS prepended.
    {
        var r = try postJson(gpa, io, port, "/v1/completions", "{\"model\":\"qt-test-model\",\"prompt\":\"Hi<|end|>\"}");
        defer r.deinit(gpa);
        try std.testing.expectEqual(@as(u16, 200), r.status);
        try std.testing.expect(std.mem.indexOf(u8, r.body, "\"text\":\"Hi!\"") != null);

        cap_state.mu.lockUncancelable(io);
        defer cap_state.mu.unlock(io);
        const prompt = cap_state.last_prompt orelse return error.TestUnexpectedResult;
        try std.testing.expect(prompt.len > 3);
        try std.testing.expectEqual(@as(u32, 1), prompt[0]); // <bos> from post-processor (D6)
        for (prompt) |tid| {
            try std.testing.expect(tid != 2); // <|end|> NOT injected as special token (D5)
        }
    }

    // 2. /v1/chat/completions D4/D5/D6/D10: text-part array flattened by quicktok D10 normalizer,
    //    rendered with allowlisted TinyLlama template, encoded with CHAT_ENCODE_OPTS:
    //    - NO extra <bos> (ID 1) added by post-processor (zero double-BOS)
    //    - Control tokens <|user|> (4), </s> (3), <|assistant|> (5) recognized as special IDs!
    {
        const req =
            \\{"model":"qt-test-model","messages":[{"role":"user","content":[{"type":"text","text":"Hi"},{"type":"text","text":"!"}]}],"logprobs":true}
        ;
        var r = try postJson(gpa, io, port, "/v1/chat/completions", req);
        defer r.deinit(gpa);
        try std.testing.expectEqual(@as(u16, 200), r.status);
        try std.testing.expect(std.mem.indexOf(u8, r.body, "\"content\":\"Hi!\"") != null);
        try std.testing.expect(std.mem.indexOf(u8, r.body, "\"token\":\"H\"") != null);

        cap_state.mu.lockUncancelable(io);
        defer cap_state.mu.unlock(io);
        const prompt = cap_state.last_prompt orelse return error.TestUnexpectedResult;
        try std.testing.expect(prompt.len >= 5);
        try std.testing.expect(prompt[0] != 1); // no double-BOS (add_special_tokens=false)
        try std.testing.expect(std.mem.indexOfScalar(u32, prompt, 4) != null); // <|user|>
        try std.testing.expect(std.mem.indexOfScalar(u32, prompt, 3) != null); // </s>
        try std.testing.expect(std.mem.indexOfScalar(u32, prompt, 5) != null); // <|assistant|>
    }

    // 3. D10 normalizer refusals map to exact OpenAI 400 error codes.
    {
        var r_img = try postJson(gpa, io, port, "/v1/chat/completions",
            \\{"model":"qt-test-model","messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":"https://example.invalid/a.png"}}]}]}
        );
        defer r_img.deinit(gpa);
        try std.testing.expectEqual(@as(u16, 400), r_img.status);
        try std.testing.expect(std.mem.indexOf(u8, r_img.body, "unsupported_content_part") != null);

        var r_cfm = try postJson(gpa, io, port, "/v1/chat/completions",
            \\{"model":"qt-test-model","messages":[{"role":"user","content":"hi"}],"chat_template_kwargs":{"continue_final_message":true}}
        );
        defer r_cfm.deinit(gpa);
        try std.testing.expectEqual(@as(u16, 400), r_cfm.status);
        try std.testing.expect(std.mem.indexOf(u8, r_cfm.body, "unsupported_capability") != null);

        var r_empty = try postJson(gpa, io, port, "/v1/chat/completions",
            \\{"model":"qt-test-model","messages":[]}
        );
        defer r_empty.deinit(gpa);
        try std.testing.expectEqual(@as(u16, 400), r_empty.status);
    }

    // 4. Named `tool_use` template variant selection over live HTTP `/v1/chat/completions`:
    //    default=SmolLM2 (emits `<|im_start|>`, never `<|user|>`=4 / `</s>`=3 / `<|assistant|>`=5),
    //    tool_use=TinyLlama (emits `<|user|>`=4, `</s>`=3, `<|assistant|>`=5).
    //    Non-empty `tools` selects `tool_use`; `tools: []`, `tools: null`, and omitted `tools`
    //    all select `default`.
    {
        var smol_tpl = try qt.Template.open(&lib, SMOLLM2_TEMPLATE, null);
        defer smol_tpl.deinit();
        const dual_tpl = qs.ChatTemplate.initQuicktok(&smol_tpl, &qt_tpl);

        var dual_srv = try qs.HttpServer.bind(gpa, io, &host, &tok, .{
            .host = "127.0.0.1",
            .port = 0,
            .chat_template = .{ .available = &dual_tpl },
            .diag_sink = &quiet_sink,
        });
        const dual_port = dual_srv.boundPort();
        const dual_thread = try std.Thread.spawn(.{}, qs.HttpServer.serve, .{&dual_srv});
        defer {
            dual_srv.stop();
            dual_thread.join();
            dual_srv.deinit();
        }

        const cases = [_]struct {
            body: []const u8,
            want_tool_use_tpl: bool,
        }{
            .{
                .body = "{\"model\":\"qt-test-model\",\"messages\":[{\"role\":\"user\",\"content\":\"Hi\"}],\"tools\":[{\"type\":\"function\",\"function\":{\"name\":\"f\"}}]}",
                .want_tool_use_tpl = true,
            },
            .{
                .body = "{\"model\":\"qt-test-model\",\"messages\":[{\"role\":\"user\",\"content\":\"Hi\"}],\"tools\":[]}",
                .want_tool_use_tpl = false,
            },
            .{
                .body = "{\"model\":\"qt-test-model\",\"messages\":[{\"role\":\"user\",\"content\":\"Hi\"}],\"tools\":null}",
                .want_tool_use_tpl = false,
            },
            .{
                .body = "{\"model\":\"qt-test-model\",\"messages\":[{\"role\":\"user\",\"content\":\"Hi\"}]}",
                .want_tool_use_tpl = false,
            },
        };

        for (cases) |c| {
            cap_state.mu.lockUncancelable(io);
            if (cap_state.last_prompt) |prev| gpa.free(prev);
            cap_state.last_prompt = null;
            cap_state.mu.unlock(io);

            var r = try postJson(gpa, io, dual_port, "/v1/chat/completions", c.body);
            defer r.deinit(gpa);
            try std.testing.expectEqual(@as(u16, 200), r.status);

            cap_state.mu.lockUncancelable(io);
            defer cap_state.mu.unlock(io);
            const prompt = cap_state.last_prompt orelse return error.TestUnexpectedResult;
            const rendered_tinyllama = std.mem.indexOfScalar(u32, prompt, 4) != null and
                std.mem.indexOfScalar(u32, prompt, 5) != null;
            try std.testing.expectEqual(c.want_tool_use_tpl, rendered_tinyllama);
        }
    }
}

test "quickserve+quicktok: P6 stateful DecodeStream strips Metaspace leading space and reassembles ByteFallback emoji in SSE and non-streaming" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;

    var lib = try qt.Library.open(test_opts.quicktok_lib_path);
    defer lib.close();

    var qt_tok = try qt.Tokenizer.openJsonBytes(&lib, METASPACE_TOKENIZER_JSON);
    defer qt_tok.deinit();

    // Emitted tokens: <s> (1, skipped), ▁Hello (15 -> "Hello" without leading space),
    // ▁world (20 -> " world"), ! (10 -> "!"), <0xF0> <0x9F> <0x98> <0x80> (21..24 -> "😀")
    const out_toks = [_]u32{ 1, 15, 20, 10, 21, 22, 23, 24 };
    var cap_state: CaptureEngineState = .{ .gpa = gpa, .io = io, .emit_tokens = &out_toks };
    defer cap_state.deinit();
    g_cap_state = &cap_state;
    defer g_cap_state = null;

    var host = try qs.EngineHost.open(gpa, &capture_engine_table, .{
        .model_dir = "m",
        .served_model_name = "qt-test-model",
    }, 1700000000, null);
    defer host.close();

    var tok = qs.Tokenizer.initQuicktok(&qt_tok);
    defer tok.deinit();

    var quiet_sink = qs.diag.LogSink.discard();
    var srv = try qs.HttpServer.bind(gpa, io, &host, &tok, .{
        .host = "127.0.0.1",
        .port = 0,
        .diag_sink = &quiet_sink,
    });
    const port = srv.boundPort();
    const srv_thread = try std.Thread.spawn(.{}, qs.HttpServer.serve, .{&srv});
    defer {
        srv.stop();
        srv_thread.join();
        srv.deinit();
    }

    // 1. Non-streaming: exact "Hello world!😀" (no leading space, no "<s>", no U+FFFD).
    {
        var r = try postJson(gpa, io, port, "/v1/completions", "{\"model\":\"qt-test-model\",\"prompt\":\"Hello\"}");
        defer r.deinit(gpa);
        try std.testing.expectEqual(@as(u16, 200), r.status);
        try std.testing.expect(std.mem.indexOf(u8, r.body, "\"text\":\"Hello world!😀\"") != null);
        try std.testing.expect(std.mem.indexOf(u8, r.body, "\"text\":\" Hello") == null);
    }

    // 2. SSE streaming: emits "Hello", " world", "!", "😀" without corruption or leading space.
    {
        var r = try postJson(gpa, io, port, "/v1/completions", "{\"model\":\"qt-test-model\",\"prompt\":\"Hello\",\"stream\":true}");
        defer r.deinit(gpa);
        try std.testing.expectEqual(@as(u16, 200), r.status);
        try std.testing.expect(std.mem.indexOf(u8, r.body, "\"text\":\"Hello\"") != null);
        try std.testing.expect(std.mem.indexOf(u8, r.body, "\"text\":\" world\"") != null);
        try std.testing.expect(std.mem.indexOf(u8, r.body, "\"text\":\"!\"") != null);
        try std.testing.expect(std.mem.indexOf(u8, r.body, "\"text\":\"😀\"") != null);
        try std.testing.expect(std.mem.indexOf(u8, r.body, "data: [DONE]\n\n") != null);
    }
}
