// SPDX-License-Identifier: Apache-2.0

//! OpenAI-compatible `POST /v1/chat/completions` handler for `quickserve` (Part of #783 / #784 / #780).
//!
//! Routes chat prompt normalization (D10) and Jinja2 template rendering strictly
//! through the host-owned `tokenizer.ChatTemplate` (`packages/quicktok`), then encodes the
//! rendered prompt with `tokenizer.CHAT_ENCODE_OPTS` (`add_special_tokens=false`,
//! `encode_special_tokens=false` — D5/D6, preventing double-BOS while recognizing control tokens).
//! Shares parameter parsing, generation lifecycle, and stateful `DecodeStream` draining with
//! `openai.zig`. Never invokes engine text hooks (D7).

const std = @import("std");
const qe = @import("quickengine");
const quickgrammar = @import("quickgrammar");
const quicktok = @import("quicktok");
const engine_host = @import("engine_host.zig");
const stream_bridge = @import("stream_bridge.zig");
const tokenizer = @import("tokenizer.zig");
const reasoning = @import("reasoning.zig");
const diag = @import("diag.zig");
const media_mod = @import("media.zig");
const request_memory = @import("request_memory.zig");
const openai = @import("openai.zig");

const Allocator = std.mem.Allocator;

pub const MAX_CHAT_TOP_LOGPROBS: u8 = 20;

pub const ChatRequest = struct {
    model: []const u8,
    has_tools: bool = false,
    tools_json: ?[]const u8 = null,
    forced_tool: ?tokenizer.ForcedTool = null,
    allow_parallel_tools: bool = true,
    stream: bool = false,
    include_usage: bool = false,
    max_tokens: ?u32 = null,
    max_tokens_field: openai.MaxTokensField = .max_tokens,
    logprobs: bool = false,
    top_logprobs: u8 = 0,
    sampling: openai.SamplingParams = .{},
    /// What the answer must be; null for plain text. Its text lives as long as the prepare-phase memory.
    json: ?JsonOutput = null,
    slices: quicktok.ChatRawSlices = .{},
};

/// The engine reads `text` with the same `quickgrammar.Schema.parse` that checked it here.
pub const JsonOutput = struct {
    kind: qe.GrammarKind,
    text: []const u8 = "",
};

pub const ParseChatResult = union(enum) {
    ok: ChatRequest,
    err: openai.ErrorResponse,
};

const ParseFormatResult = union(enum) {
    ok: ?JsonOutput,
    err: openai.ErrorResponse,
};

fn badResponseFormat(message: []const u8) openai.ErrorResponse {
    return .{
        .status = .bad_request,
        .message = message,
        .err_type = "invalid_request_error",
        .param = "response_format",
    };
}

fn parseResponseFormat(arena: Allocator, value: std.json.Value) Allocator.Error!ParseFormatResult {
    if (value == .null) return .{ .ok = null };
    if (value != .object) return .{ .err = badResponseFormat("'response_format' must be an object") };
    const kind = value.object.get("type") orelse return .{ .err = badResponseFormat("'response_format' missing 'type'") };
    if (kind != .string) return .{ .err = badResponseFormat("'response_format.type' must be a string") };
    if (std.mem.eql(u8, kind.string, "text")) return .{ .ok = null };
    if (std.mem.eql(u8, kind.string, "json_object")) return .{ .ok = .{ .kind = .json_object } };
    if (!std.mem.eql(u8, kind.string, "json_schema"))
        return .{ .err = badResponseFormat("'response_format.type' must be 'text', 'json_object' or 'json_schema'") };

    const format = value.object.get("json_schema") orelse return .{ .err = badResponseFormat("'response_format' missing 'json_schema'") };
    if (format != .object) return .{ .err = badResponseFormat("'response_format.json_schema' must be an object") };
    const schema = format.object.get("schema") orelse return .{ .err = badResponseFormat("'response_format.json_schema' missing 'schema'") };
    const text = try std.json.Stringify.valueAlloc(arena, schema, .{});

    var detail: quickgrammar.Detail = .{};
    var parsed = quickgrammar.Schema.parse(arena, text, &detail) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        error.SchemaRefused => return .{ .err = badResponseFormat(
            try std.fmt.allocPrint(arena, "'response_format.json_schema.schema': {s}", .{detail.text()}),
        ) },
    };
    parsed.deinit();
    return .{ .ok = .{ .kind = .json_schema, .text = text } };
}

test "error-path: parseResponseFormat" {
    const qsgate = @import("qsgate");
    const formats = try @import("qsyaml").json.parseFromSlice(std.json.Value, std.testing.allocator,
        \\[{"type":"json_schema","json_schema":{"schema":{"type":"array","items":{"type":["string","null"]}}}},
        \\ {"type":"json_schema","json_schema":{"schema":{"type":"integer","minimum":1}}}]
    , .{});
    defer formats.deinit();
    const runs = try qsgate.run(struct {
        fn body(a: Allocator, values: []const std.json.Value) !void {
            var arena: std.heap.ArenaAllocator = .init(a);
            defer arena.deinit();
            try std.testing.expect(try parseResponseFormat(arena.allocator(), values[0]) == .ok);
            try std.testing.expect(try parseResponseFormat(arena.allocator(), values[1]) == .err);
        }
    }.body, .{formats.value.array.items});
    try std.testing.expect(runs >= 2);
}

const CHAT_KNOWN_KEYS = [_][]const u8{
    "model",
    "messages",
    "n",
    "stream",
    "stream_options",
    "tools",
    "tool_choice",
    "parallel_tool_calls",
    "chat_template_kwargs",
    "response_format",
    "max_tokens",
    "max_completion_tokens",
    "temperature",
    "top_p",
    "top_k",
    "min_p",
    "presence_penalty",
    "frequency_penalty",
    "repetition_penalty",
    "seed",
    "stop",
    "logit_bias",
    "logprobs",
    "top_logprobs",
    "continue_final_message",
    "documents",
    "add_generation_prompt",
    "enable_thinking",
    "reasoning_effort",
};

fn chatKeyIdx(comptime name: []const u8) usize {
    inline for (CHAT_KNOWN_KEYS, 0..) |k, i| {
        if (std.mem.eql(u8, k, name)) return i;
    }
    @compileError("unknown chat key: " ++ name);
}

/// Parse and validate serving/sampling parameters for `POST /v1/chat/completions`.
/// Message/tools/kwargs normalization is owned exclusively by `quicktok` (D10) during render;
/// only basic presence/type checks needed for template-variant selection (`has_tools`) and
/// serving parameters are performed here.
pub fn parseChatRequest(
    arena: Allocator,
    body: []const u8,
    served_model: []const u8,
    vocab_size: u32,
    defaults: qe.Sampling,
) Allocator.Error!ParseChatResult {
    return parseChatRequestWithWork(arena, arena, body, served_model, vocab_size, defaults);
}

/// Single-pass top-level scanner variant of `parseChatRequest`: skips unknown top-level keys
/// without allocating value trees, avoids parsing `messages` here (parsed once by `quicktok`),
/// and validates `tools` / `tool_choice` / `chat_template_kwargs` inside a temporary arena
/// backed by `work_alloc` that is released before returning.
pub fn parseChatRequestWithWork(
    work_alloc: Allocator,
    out_arena: Allocator,
    body: []const u8,
    served_model: []const u8,
    vocab_size: u32,
    defaults: qe.Sampling,
) Allocator.Error!ParseChatResult {
    var vals: [CHAT_KNOWN_KEYS.len]?[]const u8 = undefined;
    if (try openai.extractKnownRawFields(work_alloc, body, &CHAT_KNOWN_KEYS, &vals)) |e| {
        return .{ .err = e };
    }

    // Parse only the small serving/sampling top-level fields into `out_arena`.
    // `messages`, `continue_final_message`, `documents`, `add_generation_prompt`,
    // `enable_thinking`, and `reasoning_effort` are handed as raw slices to `quicktok`;
    // `tools`, `tool_choice`, and `chat_template_kwargs` are validated in a temporary arena below.
    var root: std.json.ObjectMap = .empty;
    inline for (CHAT_KNOWN_KEYS, 0..) |k, idx| {
        const skip_here = comptime (std.mem.eql(u8, k, "messages") or
            std.mem.eql(u8, k, "tools") or
            std.mem.eql(u8, k, "tool_choice") or
            std.mem.eql(u8, k, "chat_template_kwargs") or
            std.mem.eql(u8, k, "continue_final_message") or
            std.mem.eql(u8, k, "documents") or
            std.mem.eql(u8, k, "add_generation_prompt") or
            std.mem.eql(u8, k, "enable_thinking") or
            std.mem.eql(u8, k, "reasoning_effort"));
        if (skip_here) continue;
        if (vals[idx]) |raw| {
            const v = openai.parseRawFieldValue(out_arena, raw) catch |err| switch (err) {
                error.OutOfMemory => return error.OutOfMemory,
                error.InvalidJson => return .{ .err = .{
                    .status = .bad_request,
                    .message = "malformed JSON request body",
                    .err_type = "invalid_request_error",
                } },
            };
            try root.put(out_arena, k, v);
        }
    }

    const model = switch (openai.parseModel(root, served_model)) {
        .ok => |m| m,
        .err => |e| return .{ .err = e },
    };

    const messages_raw = vals[comptime chatKeyIdx("messages")] orelse {
        return .{ .err = .{
            .status = .bad_request,
            .message = "missing required parameter 'messages'",
            .err_type = "invalid_request_error",
            .param = "messages",
        } };
    };

    if (openai.parseNOne(root)) |e| return .{ .err = e };

    const stream_opts = switch (openai.parseStreamOptions(root)) {
        .ok => |s| s,
        .err => |e| return .{ .err = e },
    };

    const tools_raw = vals[comptime chatKeyIdx("tools")];
    const tool_choice_raw = vals[comptime chatKeyIdx("tool_choice")];
    const kwargs_raw = vals[comptime chatKeyIdx("chat_template_kwargs")];

    var out: ChatRequest = .{
        .model = model,
        .stream = stream_opts.stream,
        .include_usage = stream_opts.include_usage,
        .slices = .{
            .messages = messages_raw,
            .tools = tools_raw,
            .tool_choice = tool_choice_raw,
            .chat_template_kwargs = kwargs_raw,
            .continue_final_message = vals[comptime chatKeyIdx("continue_final_message")],
            .documents = vals[comptime chatKeyIdx("documents")],
            .add_generation_prompt = vals[comptime chatKeyIdx("add_generation_prompt")],
            .enable_thinking = vals[comptime chatKeyIdx("enable_thinking")],
            .reasoning_effort = vals[comptime chatKeyIdx("reasoning_effort")],
        },
    };

    // Validate `tools`, `tool_choice`, and `chat_template_kwargs` inside a temporary arena backed
    // by `work_alloc` so their parsed JSON trees are freed immediately before template rendering.
    if (tools_raw != null or tool_choice_raw != null or kwargs_raw != null) {
        var tmp_arena_impl = std.heap.ArenaAllocator.init(work_alloc);
        defer tmp_arena_impl.deinit();
        const tmp_arena = tmp_arena_impl.allocator();

        var tools_opt: ?std.json.Value = null;
        if (tools_raw) |raw| {
            const tv = openai.parseRawFieldValue(tmp_arena, raw) catch |err| switch (err) {
                error.OutOfMemory => return error.OutOfMemory,
                error.InvalidJson => return .{ .err = .{
                    .status = .bad_request,
                    .message = "malformed JSON request body",
                    .err_type = "invalid_request_error",
                } },
            };
            tokenizer.validateTools(tv) catch {
                const detail = try tokenizer.lastQuicktokErrorAlloc(out_arena);
                return .{ .err = .{
                    .status = .bad_request,
                    .message = detail orelse "invalid 'tools'",
                    .err_type = "invalid_request_error",
                    .param = "tools",
                } };
            };
            out.has_tools = tv == .array and tv.array.items.len > 0;
            tools_opt = tv;
        }

        if (tool_choice_raw) |raw| {
            const tc = openai.parseRawFieldValue(tmp_arena, raw) catch |err| switch (err) {
                error.OutOfMemory => return error.OutOfMemory,
                error.InvalidJson => return .{ .err = .{
                    .status = .bad_request,
                    .message = "malformed JSON request body",
                    .err_type = "invalid_request_error",
                } },
            };
            const choice = tokenizer.validateToolChoice(tc) catch |err| {
                const detail = try tokenizer.lastQuicktokErrorAlloc(out_arena);
                return .{ .err = switch (err) {
                    error.UnsupportedFeature => .{
                        .status = .bad_request,
                        .message = detail orelse "requested 'tool_choice' is not supported",
                        .err_type = "invalid_request_error",
                        .param = "tool_choice",
                        .code = "unsupported_capability",
                    },
                    else => .{
                        .status = .bad_request,
                        .message = detail orelse "invalid 'tool_choice'",
                        .err_type = "invalid_request_error",
                        .param = "tool_choice",
                    },
                } };
            };
            if (choice == .none) {
                out.has_tools = false;
            } else {
                const resolved_ft = tokenizer.resolveForcedTool(choice, tools_opt) catch {
                    const detail = try tokenizer.lastQuicktokErrorAlloc(out_arena);
                    return .{ .err = .{
                        .status = .bad_request,
                        .message = detail orelse "invalid 'tool_choice'",
                        .err_type = "invalid_request_error",
                        .param = "tool_choice",
                    } };
                };
                if (resolved_ft) |ft| {
                    out.forced_tool = switch (ft) {
                        .any => .any,
                        .name => |n| .{ .name = try out_arena.dupe(u8, n) },
                    };
                }
            }
        }

        if (kwargs_raw) |raw| {
            const kv = openai.parseRawFieldValue(tmp_arena, raw) catch |err| switch (err) {
                error.OutOfMemory => return error.OutOfMemory,
                error.InvalidJson => return .{ .err = .{
                    .status = .bad_request,
                    .message = "malformed JSON request body",
                    .err_type = "invalid_request_error",
                } },
            };
            tokenizer.validateTemplateKwargs(kv) catch {
                const detail = try tokenizer.lastQuicktokErrorAlloc(out_arena);
                return .{ .err = .{
                    .status = .bad_request,
                    .message = detail orelse "invalid 'chat_template_kwargs'",
                    .err_type = "invalid_request_error",
                    .param = "chat_template_kwargs",
                } };
            };
        }
    }

    if (root.get("parallel_tool_calls")) |ptc| {
        switch (ptc) {
            .null => {},
            .bool => |b| out.allow_parallel_tools = b,
            else => return .{ .err = .{
                .status = .bad_request,
                .message = "'parallel_tool_calls' must be a boolean",
                .err_type = "invalid_request_error",
                .param = "parallel_tool_calls",
            } },
        }
    }

    if (out.has_tools) {
        out.tools_json = tools_raw;
    }

    if (root.get("response_format")) |rf| {
        switch (try parseResponseFormat(out_arena, rf)) {
            .ok => |json| out.json = json,
            .err => |e| return .{ .err = e },
        }
        if (out.json != null and out.has_tools) return .{ .err = badResponseFormat("JSON output together with 'tools' is not supported") };
    }

    // max_tokens / max_completion_tokens (`max_completion_tokens` takes precedence)
    out.max_tokens = switch (openai.parsePositiveMaxTokens(root, "max_tokens")) {
        .ok => |mt| mt,
        .err => |e| return .{ .err = e },
    };
    switch (openai.parsePositiveMaxTokens(root, "max_completion_tokens")) {
        .ok => |mct| if (mct) |v| {
            out.max_tokens = v;
            out.max_tokens_field = .max_completion_tokens;
        },
        .err => |e| return .{ .err = e },
    }

    out.sampling = switch (try openai.parseSamplingParams(out_arena, root, vocab_size, defaults)) {
        .ok => |sp| sp,
        .err => |e| return .{ .err = e },
    };

    // logprobs (bool) & top_logprobs (0..20)
    if (root.get("logprobs")) |v| {
        switch (v) {
            .bool => |b| out.logprobs = b,
            .null => {},
            else => return .{ .err = .{
                .status = .bad_request,
                .message = "'logprobs' must be a boolean",
                .err_type = "invalid_request_error",
                .param = "logprobs",
            } },
        }
    }
    if (root.get("top_logprobs")) |v| {
        if (v != .null) {
            const tl = openai.parseU32(v) orelse return .{ .err = .{
                .status = .bad_request,
                .message = std.fmt.comptimePrint("'top_logprobs' must be an integer in [0, {d}]", .{MAX_CHAT_TOP_LOGPROBS}),
                .err_type = "invalid_request_error",
                .param = "top_logprobs",
            } };
            if (tl > MAX_CHAT_TOP_LOGPROBS) return .{ .err = .{
                .status = .bad_request,
                .message = std.fmt.comptimePrint("'top_logprobs' must be <= {d}", .{MAX_CHAT_TOP_LOGPROBS}),
                .err_type = "invalid_request_error",
                .param = "top_logprobs",
            } };
            if (!out.logprobs) return .{ .err = .{
                .status = .bad_request,
                .message = "'top_logprobs' requires 'logprobs': true",
                .err_type = "invalid_request_error",
                .param = "top_logprobs",
            } };
            out.top_logprobs = @intCast(tl);
        }
    }

    return .{ .ok = out };
}

fn writeChatLogprobsContent(
    arena: Allocator,
    w: *std.Io.Writer,
    tok: *const tokenizer.Tokenizer,
    snaps: []const stream_bridge.LogprobSnapshot,
    top_logprobs_limit: u8,
) !void {
    try w.writeAll("{\"content\":[");
    for (snaps, 0..) |s, i| {
        if (i > 0) try w.writeByte(',');
        const piece = try tok.tokenBytesAlloc(arena, s.token);
        const token_str = try tokenizer.formatLogprobTokenAlloc(arena, piece);
        try w.writeAll("{\"token\":");
        try std.json.Stringify.encodeJsonString(token_str, .{}, w);
        try w.writeAll(",\"logprob\":");
        try openai.writeLogprob(w, s.logprob);
        try w.writeAll(",\"bytes\":[");
        for (piece, 0..) |b, bi| {
            if (bi > 0) try w.writeByte(',');
            try w.print("{d}", .{b});
        }
        try w.writeAll("],\"top_logprobs\":[");
        const emit_top = @min(@as(usize, s.top_count), @as(usize, top_logprobs_limit));
        for (0..emit_top) |j| {
            if (j > 0) try w.writeByte(',');
            const tp = try tok.tokenBytesAlloc(arena, s.top[j].token);
            const tp_str = try tokenizer.formatLogprobTokenAlloc(arena, tp);
            try w.writeAll("{\"token\":");
            try std.json.Stringify.encodeJsonString(tp_str, .{}, w);
            try w.writeAll(",\"logprob\":");
            try openai.writeLogprob(w, s.top[j].logprob);
            try w.writeAll(",\"bytes\":[");
            for (tp, 0..) |b, bi| {
                if (bi > 0) try w.writeByte(',');
                try w.print("{d}", .{b});
            }
            try w.writeAll("]}");
        }
        try w.writeAll("]}");
    }
    try w.writeAll("]}");
}

fn formatChatSseChunk(
    scratch: Allocator,
    w: *std.Io.Writer,
    tok: *const tokenizer.Tokenizer,
    id: []const u8,
    created: i64,
    model: []const u8,
    role: ?[]const u8,
    reasoning_content: ?[]const u8,
    content: ?[]const u8,
    logprob: ?stream_bridge.LogprobSnapshot,
    top_logprobs_limit: u8,
    finish_reason: ?[]const u8,
) !void {
    try w.writeAll("data: {\"id\":");
    try std.json.Stringify.encodeJsonString(id, .{}, w);
    try w.print(",\"object\":\"chat.completion.chunk\",\"created\":{d},\"model\":", .{created});
    try std.json.Stringify.encodeJsonString(model, .{}, w);
    try w.writeAll(",\"choices\":[{\"index\":0,\"delta\":{");
    var need_comma = false;
    if (role) |r| {
        try w.writeAll("\"role\":");
        try std.json.Stringify.encodeJsonString(r, .{}, w);
        need_comma = true;
    }
    if (reasoning_content) |rc| {
        if (need_comma) try w.writeByte(',');
        try w.writeAll("\"reasoning_content\":");
        try std.json.Stringify.encodeJsonString(rc, .{}, w);
        need_comma = true;
    }
    if (content) |c| {
        if (need_comma) try w.writeByte(',');
        try w.writeAll("\"content\":");
        try std.json.Stringify.encodeJsonString(c, .{}, w);
    }
    try w.writeAll("},\"logprobs\":");
    if (logprob) |lp| {
        const snaps = [_]stream_bridge.LogprobSnapshot{lp};
        try writeChatLogprobsContent(scratch, w, tok, &snaps, top_logprobs_limit);
    } else {
        try w.writeAll("null");
    }
    try w.writeAll(",\"finish_reason\":");
    if (finish_reason) |fr| {
        try std.json.Stringify.encodeJsonString(fr, .{}, w);
    } else {
        try w.writeAll("null");
    }
    try w.writeAll("}]}\n\n");
}

pub fn emitChatDelta(
    stream: *openai.SseStream,
    tok: *const tokenizer.Tokenizer,
    role: ?[]const u8,
    reasoning_content: ?[]const u8,
    content: ?[]const u8,
    logprob: ?stream_bridge.LogprobSnapshot,
    top_logprobs_limit: u8,
) openai.EmitError!void {
    const f = stream.beginFrame();
    formatChatSseChunk(f.scratch, f.writer, tok, stream.id, stream.created, stream.model, role, reasoning_content, content, logprob, top_logprobs_limit, null) catch |err| {
        stream.abortFrame();
        return switch (err) {
            error.OutOfMemory, error.WriteFailed => error.OutOfMemory,
        };
    };
    try stream.flushFrame();
}

const TOOL_CALL_ID_RANDOM_BYTES = 12;

/// Clients match tool results by this id in saved conversations, so it is random: a counter
/// starts again after a restart and is the same on a second server.
fn newToolCallId(io: std.Io) ["call_".len + 2 * TOOL_CALL_ID_RANDOM_BYTES]u8 {
    var raw: [TOOL_CALL_ID_RANDOM_BYTES]u8 = undefined;
    io.random(&raw);
    return "call_".* ++ std.fmt.bytesToHex(raw, .lower);
}

fn writeToolCallObject(
    w: *std.Io.Writer,
    index: ?usize,
    call_id: []const u8,
    tc: tokenizer.ParsedToolCall,
) !void {
    try w.writeByte('{');
    if (index) |idx| {
        try w.print("\"index\":{d},", .{idx});
    }
    try w.writeAll("\"id\":");
    try std.json.Stringify.encodeJsonString(call_id, .{}, w);
    try w.writeAll(",\"type\":\"function\",\"function\":{\"name\":");
    try std.json.Stringify.encodeJsonString(tc.name, .{}, w);
    try w.writeAll(",\"arguments\":");
    try std.json.Stringify.encodeJsonString(tc.arguments, .{}, w);
    try w.writeAll("}}");
}

fn emitChatToolCallDelta(
    stream: *openai.SseStream,
    index: usize,
    call_id: []const u8,
    tc: tokenizer.ParsedToolCall,
) openai.EmitError!void {
    const f = stream.beginFrame();
    const ok = blk: {
        f.writer.writeAll("data: {\"id\":") catch break :blk false;
        std.json.Stringify.encodeJsonString(stream.id, .{}, f.writer) catch break :blk false;
        f.writer.print(",\"object\":\"chat.completion.chunk\",\"created\":{d},\"model\":", .{stream.created}) catch break :blk false;
        std.json.Stringify.encodeJsonString(stream.model, .{}, f.writer) catch break :blk false;
        f.writer.writeAll(",\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[") catch break :blk false;
        writeToolCallObject(f.writer, index, call_id, tc) catch break :blk false;
        f.writer.writeAll("]},\"logprobs\":null,\"finish_reason\":null}]}\n\n") catch break :blk false;
        break :blk true;
    };
    if (!ok) {
        stream.abortFrame();
        return error.OutOfMemory;
    }
    try stream.flushFrame();
}

const ChatSseEmitter = struct {
    stream: *openai.SseStream,
    tok: *const tokenizer.Tokenizer,
    has_think_split: bool,
    top_logprobs_limit: u8,

    pub fn emitDelta(
        self: @This(),
        reasoning_text: []const u8,
        content_text: []const u8,
        logprob: ?stream_bridge.LogprobSnapshot,
        _: usize,
    ) openai.EmitError!void {
        const rc_opt: ?[]const u8 = if (reasoning_text.len > 0) reasoning_text else null;
        // Preserve `"delta":{"content":""}` on held logprob chunks for models without a
        // `<think>`/`</think>` pair; emit `"delta":{}` for think-pair models so boundary
        // and held-reasoning tokens never inject an empty `"content"` field.
        const c_opt: ?[]const u8 = if (content_text.len > 0)
            content_text
        else if (!self.has_think_split and rc_opt == null)
            ""
        else
            null;
        try emitChatDelta(self.stream, self.tok, null, rc_opt, c_opt, logprob, self.top_logprobs_limit);
    }
};

/// The reply ended normally without the call that `tool_choice` requires. A reply that was cut or
/// cancelled is no such failure: it keeps its own finish reason.
fn forcedToolMissing(forced: ?tokenizer.ForcedTool, finish_reason: []const u8, parsed: ?tokenizer.ParsedToolResult) bool {
    const calls = if (parsed) |result| result.calls.len else 0;
    return forced != null and calls == 0 and std.mem.eql(u8, finish_reason, "stop");
}

/// Leaves out the calls that the request does not allow: calls to other tools when `tool_choice` names
/// one, then all but the first without `parallel_tool_calls`. The result can have no calls; its content
/// is still the text of the reply, because the raw text has the calls left out. `parsed` is in the
/// request arena, which also frees those calls.
fn keepAllowedCalls(chat_req: *const ChatRequest, parsed: ?tokenizer.ParsedToolResult) ?tokenizer.ParsedToolResult {
    var result = parsed orelse return null;
    if (chat_req.forced_tool) |forced| switch (forced) {
        .any => {},
        .name => |want| {
            var kept: usize = 0;
            for (result.calls) |call| {
                if (!std.mem.eql(u8, call.name, want)) continue;
                result.calls[kept] = call;
                kept += 1;
            }
            result.calls = result.calls[0..kept];
        },
    };
    if (!chat_req.allow_parallel_tools and result.calls.len > 1) result.calls = result.calls[0..1];
    return result;
}

fn resolveDialectPassthrough(
    tok: *const tokenizer.Tokenizer,
    dialect: tokenizer.ToolDialect,
    out_buf: *[reasoning.MAX_PASSTHROUGH_TOKENS]reasoning.PassthroughToken,
) []const reasoning.PassthroughToken {
    if (dialect == .none) return &.{};
    var count: usize = 0;
    for (tokenizer.dialectPassthroughMarkers(dialect)) |marker| {
        if (count >= out_buf.len) break;
        const id = tok.tokenToId(marker) orelse continue;
        if (!tok.isSpecialToken(id)) continue;
        out_buf[count] = .{ .id = id, .text = marker };
        count += 1;
    }
    return out_buf[0..count];
}

fn cleanNonToolFallbackAlloc(
    arena: Allocator,
    dialect: tokenizer.ToolDialect,
    text: []const u8,
    passthrough: []const reasoning.PassthroughToken,
) Allocator.Error![]const u8 {
    const channel_cleaned: []const u8 = if (dialect == .muse or dialect == .inkling)
        try tokenizer.cleanNonToolTextAlloc(arena, dialect, text)
    else
        text;
    return stripPassthroughMarkersAlloc(arena, channel_cleaned, passthrough);
}

fn stripPassthroughMarkersAlloc(
    arena: Allocator,
    text: []const u8,
    passthrough: []const reasoning.PassthroughToken,
) Allocator.Error![]const u8 {
    if (passthrough.len == 0 or text.len == 0) return text;
    var marker_buf: [reasoning.MAX_PASSTHROUGH_TOKENS][]const u8 = undefined;
    const count = @min(passthrough.len, marker_buf.len);
    for (passthrough[0..count], 0..) |pt, i| marker_buf[i] = pt.text;
    return tokenizer.stripMarkersAlloc(arena, text, marker_buf[0..count]);
}

fn textEndFrom(finish_reason: []const u8, stopped_by_seq: bool) tokenizer.TextEnd {
    if (stopped_by_seq) return .stop_string;
    if (std.mem.eql(u8, finish_reason, "stop")) return .model_stop;
    if (std.mem.eql(u8, finish_reason, "length")) return .length;
    return .aborted;
}

const HeldToolDelta = struct {
    text_len: usize,
    logprob: ?stream_bridge.LogprobSnapshot,
    offset: usize,
};

/// Tool-aware SSE emitter used strictly when `chat_req.has_tools == true` and the active
/// chat template supports a recognized tool dialect (`dialect != .none`).
/// Streams `reasoning_content` incrementally with zero delay and forwards safe content prefixes
/// immediately while holding back potential tool-call markup via incremental `ToolScan.holds`
/// (O(n) total scan). Also holds pure leading whitespace before any content is emitted so
/// `\n<tool_call>...` matches non-streaming (`content: null`), and holds Muse `<|message|>` /
/// Inkling `<|content_thinking|>` channel blocks so channel headers/thinking never leak.
/// Keeps the content of the whole reply, also the part it sent, because the parser at the end reads the
/// same text as without streaming (#1907).
const ToolChatSseEmitter = struct {
    arena: Allocator,
    base: ChatSseEmitter,
    dialect: tokenizer.ToolDialect = .qwen,
    passthrough: []const reasoning.PassthroughToken = &.{},
    /// The content of the reply so far. `whole[0..sent_len]` went out; `held` describes the rest.
    whole: std.ArrayList(u8) = .empty,
    sent_len: usize = 0,
    held: std.ArrayList(HeldToolDelta) = .empty,
    scan: tokenizer.ToolScan = .{},
    holding: bool = false,
    emitted_any_content: bool = false,

    fn pending(self: *const @This()) []const u8 {
        return self.whole.items[self.sent_len..];
    }

    pub fn flushHeldAsContent(self: *@This()) openai.EmitError!void {
        var at = self.sent_len;
        for (self.held.items) |h| {
            if (h.text_len > 0) self.emitted_any_content = true;
            try self.base.emitDelta("", self.whole.items[at..][0..h.text_len], h.logprob, h.offset);
            at += h.text_len;
        }
        self.clearHeld();
    }

    fn clearHeld(self: *@This()) void {
        self.held.clearRetainingCapacity();
        self.sent_len = self.whole.items.len;
        self.scan.reset();
        self.holding = false;
    }

    /// Sends the logprobs of the held tokens without their text, one chunk each, for text that
    /// goes out as a tool call or cleaned. The answer without streaming has them too.
    pub fn emitHeldLogprobs(self: *@This()) openai.EmitError!void {
        for (self.held.items) |h| {
            if (h.logprob) |lp| try emitChatDelta(self.base.stream, self.base.tok, null, null, null, lp, self.base.top_logprobs_limit);
        }
    }

    /// Flush held deltas at end-of-stream when no tool calls parsed, stripping any
    /// passed-through special tokens and Muse/Inkling channel framing so special tokens
    /// never leak into `content`.
    pub fn flushHeldAtEof(self: *@This()) openai.EmitError!void {
        if (self.dialect == .muse or self.dialect == .inkling or self.passthrough.len > 0) {
            const cleaned = try cleanNonToolFallbackAlloc(self.arena, self.dialect, self.pending(), self.passthrough);
            if (std.mem.eql(u8, cleaned, self.pending())) {
                try self.flushHeldAsContent();
                return;
            }
            try self.emitHeldLogprobs();
            if (cleaned.len > 0) {
                self.emitted_any_content = true;
                try self.base.emitDelta("", cleaned, null, 0);
            }
            self.clearHeld();
            return;
        }
        try self.flushHeldAsContent();
    }

    fn isInklingBareNamePrefix(buf: []const u8) bool {
        const t = std.mem.trimStart(u8, buf, " \t\r\n");
        if (t.len == 0 or t.len > 64) return false;
        for (t) |c| {
            const ok = (c >= 'a' and c <= 'z') or (c >= 'A' and c <= 'Z') or
                (c >= '0' and c <= '9') or c == '_' or c == '-' or c == '.';
            if (!ok) return false;
        }
        return true;
    }

    fn channelForcesHold(self: *const @This()) bool {
        // Hold whenever any passed-through special token appears (including stray closing
        // markers such as `</tool_call>` or `[ARGS]` before any opener) so `flushHeldAtEof`
        // strips it cleanly and streamed content never leaks special tokens.
        for (self.passthrough) |pt| {
            if (std.mem.indexOf(u8, self.pending(), pt.text) != null) return true;
        }
        return switch (self.dialect) {
            .muse => std.mem.indexOf(u8, self.pending(), "<|message|>") != null or
                std.mem.indexOf(u8, self.pending(), "<|start|>") != null or
                std.mem.indexOf(u8, self.pending(), "<|eom|>") != null or
                std.mem.indexOf(u8, self.pending(), "<|eot|>") != null,
            .inkling => std.mem.indexOf(u8, self.pending(), "<|content_thinking|>") != null or
                std.mem.indexOf(u8, self.pending(), "<|message_model|>") != null or
                std.mem.indexOf(u8, self.pending(), "<|content_text|>") != null or
                std.mem.indexOf(u8, self.pending(), "<|end_message|>") != null or
                (!self.emitted_any_content and isInklingBareNamePrefix(self.pending())),
            else => false,
        };
    }

    pub fn emitDelta(
        self: *@This(),
        reasoning_text: []const u8,
        content_text: []const u8,
        logprob: ?stream_bridge.LogprobSnapshot,
        offset: usize,
    ) openai.EmitError!void {
        if (content_text.len == 0) {
            if (reasoning_text.len > 0 or (!self.holding and logprob != null)) {
                try self.base.emitDelta(reasoning_text, "", logprob, offset);
            } else if (self.holding and logprob != null) {
                try self.held.append(self.arena, .{ .text_len = 0, .logprob = logprob, .offset = offset });
            }
            return;
        }
        if (reasoning_text.len > 0) {
            try self.base.emitDelta(reasoning_text, "", null, offset);
        }
        try self.whole.appendSlice(self.arena, content_text);
        try self.held.append(self.arena, .{ .text_len = content_text.len, .logprob = logprob, .offset = offset });
        if (!self.emitted_any_content and std.mem.trim(u8, self.pending(), " \t\r\n").len == 0) {
            self.holding = true;
            return;
        }
        if (self.channelForcesHold() or self.scan.holds(self.pending())) {
            self.holding = true;
        } else {
            try self.flushHeldAsContent();
        }
    }
};

pub const PreparedMedia = struct {
    images: []media_mod.DecodedImage = &.{},
    media: []qe.Media = &.{},

    pub fn deinit(self: *PreparedMedia, gpa: Allocator) void {
        for (self.images) |*img| img.deinit(gpa);
        if (self.images.len > 0) gpa.free(self.images);
        if (self.media.len > 0) gpa.free(self.media);
        self.* = undefined;
    }
};

pub const PreparedChat = struct {
    chat_req: ChatRequest,
    created: i64,
    prompt_tokens: []const u32,
    /// Decoded image buffers owned by `gpa` (and holding global media-budget reservations).
    /// Caller MUST call `prepared_media.deinit(gpa)` immediately after `Engine.submit()` returns
    /// (the engine deep-copies `Request.media` during `submit`).
    prepared_media: PreparedMedia = .{},
    /// How many of them the next turn repeats, for `CacheHint.history_len`. 0 if unknown, or if the
    /// engine has no prefix cache.
    history_len: u32,
    max_tokens: u32,
    parse_ms: f64 = 0.0,
    template_ms: f64 = 0.0,
    tok_ms: f64 = 0.0,
};

fn tokLookupForMedia(ctx: *const anyopaque, text: []const u8) ?u32 {
    const tok: *const tokenizer.Tokenizer = @ptrCast(@alignCast(ctx));
    return tok.tokenToId(text);
}

fn hostMediaRowsForMedia(ctx: *const anyopaque, m: *const qe.Media) u32 {
    const host: *const engine_host.EngineHost = @ptrCast(@alignCast(ctx));
    return host.mediaRows(m);
}

pub const PrepareChatResult = union(enum) {
    ok: PreparedChat,
    err: openai.ErrorResponse,
};

/// Single-owner chat prompt preparation shared by `POST /v1/chat/completions` and `qsrv bench`:
/// parses parameters, runs D10 normalization + Jinja2 rendering via `quicktok`,
/// encodes with `tokenizer.CHAT_ENCODE_OPTS`, and resolves `max_tokens`.
pub fn prepareChat(
    io: std.Io,
    arena: Allocator,
    gpa: Allocator,
    host: *const engine_host.EngineHost,
    tok: *const tokenizer.Tokenizer,
    chat_template: *const tokenizer.ChatTemplate,
    body: []const u8,
    defaults: qe.Sampling,
) PrepareChatResult {
    return prepareChatWithClock(io, arena, gpa, host, tok, chat_template, body, defaults, diag.Clock.monotonic());
}

pub fn prepareChatWithClock(
    io: std.Io,
    arena: Allocator,
    gpa: Allocator,
    host: *const engine_host.EngineHost,
    tok: *const tokenizer.Tokenizer,
    chat_template: *const tokenizer.ChatTemplate,
    body: []const u8,
    defaults: qe.Sampling,
    clock: diag.Clock,
) PrepareChatResult {
    return prepareChatWithBudget(io, arena, arena, gpa, null, host, tok, chat_template, body, defaults, clock);
}

pub fn prepareChatWithBudget(
    io: std.Io,
    prep_arena: Allocator,
    err_arena: Allocator,
    work_alloc: Allocator,
    req_alloc: ?*const request_memory.RequestAllocator,
    host: *const engine_host.EngineHost,
    tok: *const tokenizer.Tokenizer,
    chat_template: *const tokenizer.ChatTemplate,
    body: []const u8,
    defaults: qe.Sampling,
    clock: diag.Clock,
) PrepareChatResult {
    const t0 = clock.nowNs(io);
    const parsed_res = parseChatRequestWithWork(work_alloc, prep_arena, body, host.servedModelName(), host.info.vocab_size, defaults) catch {
        return .{ .err = openai.oomErrorResponse(req_alloc, "out of memory parsing chat request") };
    };
    const t_after_parse = clock.nowNs(io);
    const chat_req = switch (parsed_res) {
        .ok => |r| r,
        .err => |e| return .{ .err = e },
    };

    const created: i64 = @intCast(@divTrunc(std.Io.Clock.real.now(io).nanoseconds, std.time.ns_per_s));

    // Single-owner D10 normalization + Origin-preserving Jinja2 template render (#1617).
    // Accept multimodal image parts only when the loaded engine declares `Caps.images`.
    const rendered_chat = chat_template.renderSlicesAlloc(work_alloc, prep_arena, chat_req.slices, body, created, chat_req.has_tools, .{
        .find_generation_prompt = host.info.caps.prefix_cache,
        .allow_images = host.info.caps.images,
    }) catch |err| {
        const detail = (chat_template.lastErrorAlloc(err_arena) catch null);
        return .{ .err = switch (err) {
            error.OutOfMemory => openai.oomErrorResponse(req_alloc, "out of memory rendering chat messages"),
            error.UnsupportedContentPart => .{
                .status = .bad_request,
                .message = detail orelse "only text content parts are supported in v1",
                .err_type = "invalid_request_error",
                .param = "messages",
                .code = "unsupported_content_part",
            },
            error.UnsupportedFeature => .{
                .status = .bad_request,
                .message = detail orelse "requested chat feature is not supported",
                .err_type = "invalid_request_error",
                .code = "unsupported_capability",
            },
            error.InvalidArg, error.InvalidUtf8 => .{
                .status = .bad_request,
                .message = detail orelse "invalid chat completion request",
                .err_type = "invalid_request_error",
                .param = "messages",
            },
            error.TemplateError => .{
                .status = .bad_request,
                .message = detail orelse "chat template render error",
                .err_type = "invalid_request_error",
                .param = "messages",
                .code = "template_error",
            },
        } };
    };
    const t_after_template = clock.nowNs(io);

    // Encode rendered chat prompt with explicit D5/D6 policy + Origin enforcement (#1617):
    // control tokens are recognized ONLY in `.template`-origin spans; untrusted input encodes as plain text.
    var prompt_tokens = tok.encodeChatAlloc(prep_arena, &rendered_chat) catch |err| {
        return .{ .err = switch (err) {
            error.OutOfMemory => openai.oomErrorResponse(req_alloc, "out of memory encoding chat prompt"),
            error.TokenizerOverflow => .{
                .status = .bad_request,
                .message = "rendered messages exceed maximum token length",
                .err_type = "invalid_request_error",
                .param = "messages",
                .code = "context_length_exceeded",
            },
            else => .{
                .status = .internal_server_error,
                .message = "failed to encode rendered chat prompt",
                .err_type = "server_error",
            },
        } };
    };
    var history_len = tok.historyLen(prep_arena, &rendered_chat, prompt_tokens) catch {
        return .{ .err = openai.oomErrorResponse(req_alloc, "out of memory encoding chat prompt") };
    };
    const t_after_tok = clock.nowNs(io);

    var prepared_media: PreparedMedia = .{};
    var keep_media = false;
    defer if (!keep_media) prepared_media.deinit(work_alloc);

    const image_urls = rendered_chat.imageUrls();
    if (image_urls.len > 0) {
        if (!host.info.caps.images or !host.hasMediaRows()) {
            return .{ .err = .{
                .status = .bad_request,
                .message = "loaded engine does not support image inputs (missing Caps.images or media_rows hook)",
                .err_type = "invalid_request_error",
                .param = "messages",
                .code = "unsupported_capability",
            } };
        }
        if (image_urls.len > media_mod.MAX_IMAGES_PER_REQUEST) {
            return .{ .err = .{
                .status = .bad_request,
                .message = "too many images in request (maximum 8 images per request)",
                .err_type = "invalid_request_error",
                .param = "messages",
                .code = "image_too_large",
            } };
        }

        const placeholder_id = media_mod.findImagePlaceholderToken(
            prompt_tokens,
            image_urls.len,
            tok,
            tokLookupForMedia,
        ) catch |err| {
            return .{ .err = switch (err) {
                error.MissingImagePlaceholder => .{
                    .status = .bad_request,
                    .message = "chat template did not emit an image placeholder token supported by this tokenizer",
                    .err_type = "invalid_request_error",
                    .param = "messages",
                    .code = "unsupported_capability",
                },
                else => .{
                    .status = .bad_request,
                    .message = "chat template image placeholder count does not match the number of images in 'messages'",
                    .err_type = "invalid_request_error",
                    .param = "messages",
                },
            } };
        };

        const decoded_imgs = work_alloc.alloc(media_mod.DecodedImage, image_urls.len) catch {
            return .{ .err = openai.oomErrorResponse(req_alloc, "out of memory preparing request media") };
        };
        const decoded_media = work_alloc.alloc(qe.Media, image_urls.len) catch {
            work_alloc.free(decoded_imgs);
            return .{ .err = openai.oomErrorResponse(req_alloc, "out of memory preparing request media") };
        };
        var decoded_count: usize = 0;
        var transferred_to_prepared = false;
        defer if (!transferred_to_prepared) {
            for (decoded_imgs[0..decoded_count]) |*img| img.deinit(work_alloc);
            work_alloc.free(decoded_imgs);
            work_alloc.free(decoded_media);
        };

        var remaining_pixels: u64 = media_mod.MAX_REQUEST_PIXELS;
        for (image_urls, 0..) |uri, idx| {
            var mdiag: media_mod.Diagnostic = .{};
            const img = media_mod.decodeDataUriImageWithOptionsAlloc(work_alloc, uri, .{
                .max_remaining_pixels = remaining_pixels,
            }, &mdiag) catch |err| {
                const msg = if (mdiag.len > 0)
                    (err_arena.dupe(u8, mdiag.message()) catch "invalid image payload")
                else
                    "invalid image payload";
                return .{ .err = switch (err) {
                    error.OutOfMemory => openai.oomErrorResponse(req_alloc, "out of memory decoding image"),
                    error.UnsupportedImageUri => .{
                        .status = .bad_request,
                        .message = msg,
                        .err_type = "invalid_request_error",
                        .param = "messages",
                        .code = "unsupported_image_uri",
                    },
                    error.UnsupportedImageFormat => .{
                        .status = .bad_request,
                        .message = msg,
                        .err_type = "invalid_request_error",
                        .param = "messages",
                        .code = "unsupported_image_format",
                    },
                    error.ImageTooLarge => .{
                        .status = .bad_request,
                        .message = msg,
                        .err_type = "invalid_request_error",
                        .param = "messages",
                        .code = "image_too_large",
                    },
                    error.InvalidImageData => .{
                        .status = .bad_request,
                        .message = msg,
                        .err_type = "invalid_request_error",
                        .param = "messages",
                        .code = "invalid_image",
                    },
                } };
            };
            remaining_pixels -= @as(u64, img.width) * @as(u64, img.height);
            decoded_imgs[idx] = img;
            decoded_count = idx + 1;
            decoded_media[idx] = .{
                .kind = .image,
                .at = 0,
                .width = img.width,
                .height = img.height,
                .data = qe.span(u8, img.rgb),
                .hash = img.hash64,
            };
        }

        prompt_tokens = media_mod.expandImagePlaceholdersAlloc(
            prep_arena,
            prompt_tokens,
            placeholder_id,
            decoded_media,
            host,
            hostMediaRowsForMedia,
        ) catch |err| {
            return .{ .err = switch (err) {
                error.OutOfMemory => openai.oomErrorResponse(req_alloc, "out of memory expanding image placeholders"),
                error.PromptTooLong => .{
                    .status = .bad_request,
                    .message = "expanded image prompt exceeds maximum token length",
                    .err_type = "invalid_request_error",
                    .param = "messages",
                    .code = "context_length_exceeded",
                },
                error.InvalidMediaRows => .{
                    .status = .bad_request,
                    .message = "loaded engine refused image dimensions (media_rows returned 0)",
                    .err_type = "invalid_request_error",
                    .param = "messages",
                    .code = "invalid_image",
                },
                error.MissingImagePlaceholder, error.PlaceholderCountMismatch => .{
                    .status = .bad_request,
                    .message = "chat template image placeholder count does not match the number of images in 'messages'",
                    .err_type = "invalid_request_error",
                    .param = "messages",
                },
            } };
        };
        prepared_media = .{
            .images = decoded_imgs,
            .media = decoded_media,
        };
        transferred_to_prepared = true;
        // Multimodal requests never read or fill the prefix cache in v1 (prevents 64-bit
        // hash collision or same-sized-image prefix bleed across users).
        history_len = 0;
    }

    if (prompt_tokens.len == 0) {
        return .{ .err = .{
            .status = .bad_request,
            .message = "rendered chat prompt tokenized to zero tokens",
            .err_type = "invalid_request_error",
            .param = "messages",
        } };
    }

    const prompt_len_u32: u32 = std.math.cast(u32, prompt_tokens.len) orelse {
        return .{ .err = .{
            .status = .bad_request,
            .message = "prompt exceeds maximum token length",
            .err_type = "invalid_request_error",
            .param = "messages",
            .code = "context_length_exceeded",
        } };
    };

    const max_tokens = switch (openai.resolveMaxTokens(host.info.context_window, prompt_len_u32, chat_req.max_tokens, chat_req.max_tokens_field, "messages")) {
        .ok => |mt| mt,
        .err => |e| return .{ .err = e },
    };

    keep_media = true;
    return .{ .ok = .{
        .chat_req = chat_req,
        .created = created,
        .prompt_tokens = prompt_tokens,
        .prepared_media = prepared_media,
        .history_len = history_len,
        .max_tokens = max_tokens,
        .parse_ms = diag.elapsedMsNs(t0, t_after_parse),
        .template_ms = diag.elapsedMsNs(t_after_parse, t_after_template),
        .tok_ms = diag.elapsedMsNs(t_after_template, t_after_tok),
    } };
}

/// Handle `POST /v1/chat/completions` end-to-end.
/// Caller (`http_server.zig`) gates `chat_template` availability before reading the request body.
pub fn handleChatCompletions(
    req: *std.http.Server.Request,
    io: std.Io,
    arena: Allocator,
    gpa: Allocator,
    host: *engine_host.EngineHost,
    tok: *const tokenizer.Tokenizer,
    chat_template: *const tokenizer.ChatTemplate,
    body: []const u8,
    defaults: qe.Sampling,
    tracker: ?openai.InflightTracker,
    diag_ctx: openai.DiagContext,
) void {
    handleChatCompletionsWithBudget(req, io, arena, gpa, null, null, host, tok, chat_template, body, defaults, tracker, diag_ctx);
}

/// Handle `POST /v1/chat/completions` with two-phase memory accounting: all prepare-phase memory
/// (`body_owned`, `prep_arena`, and decoded `prepared_media`, all backed by `req_alloc`) is freed
/// immediately after `ActiveGeneration.startConstrained` returns, before waiting or
/// streaming.
pub fn handleChatCompletionsWithBudget(
    req: *std.http.Server.Request,
    io: std.Io,
    resp_arena: Allocator,
    gpa: Allocator,
    req_alloc: ?*request_memory.RequestAllocator,
    body_owned: ?*std.ArrayList(u8),
    host: *engine_host.EngineHost,
    tok: *const tokenizer.Tokenizer,
    chat_template: *const tokenizer.ChatTemplate,
    body: []const u8,
    defaults: qe.Sampling,
    tracker: ?openai.InflightTracker,
    diag_ctx: openai.DiagContext,
) void {
    const work_alloc = if (req_alloc) |ra| ra.allocator() else gpa;
    var prep_arena_impl = std.heap.ArenaAllocator.init(work_alloc);
    var prep_released = false;
    defer if (!prep_released) prep_arena_impl.deinit();
    const prep_arena = prep_arena_impl.allocator();

    var prepared = switch (prepareChatWithBudget(io, prep_arena, resp_arena, work_alloc, req_alloc, host, tok, chat_template, body, defaults, diag.Clock.monotonic())) {
        .ok => |p| p,
        .err => |e| {
            openai.respondError(req, resp_arena, e);
            return;
        },
    };
    var media_released = false;
    defer if (!media_released) prepared.prepared_media.deinit(work_alloc);
    const prep_req = prepared.chat_req;
    const created = prepared.created;
    const prompt_tokens = prepared.prompt_tokens;
    const max_tokens = prepared.max_tokens;

    const think_split = reasoning.configForPrompt(prep_arena, tok, prompt_tokens) catch {
        openai.respondError(req, resp_arena, openai.oomErrorResponse(req_alloc, "out of memory inspecting chat prompt tokens"));
        return;
    };

    // Single dialect owner for this request: shared by forced tool_choice, passthrough
    // special-token selection, SSE holdback, and post-generation tool-call parsing.
    // Unknown templates resolve to `.none` so tool-call parsing stays off (plain text).
    const active_dialect: tokenizer.ToolDialect = if (prep_req.has_tools)
        chat_template.toolDialect(true)
    else
        .none;

    // Decode-time tool opener enforcement for `tool_choice: "required"` / named function (#1668).
    // Only required/named choices ever request `tool_gate`; `tool_choice: "auto"` works on every
    // engine without `tool_gate`. Fail closed with 400 `unsupported_capability` whenever the active
    // chat template has no known tool-call opener, the opener cannot be encoded, or the loaded
    // engine does not advertise `Caps.tool_gate`.
    // `no_token` when thinking is disabled or `</think>` is already closed in the prompt: the forced opener or the
    // JSON then starts at token 0.
    const think_end: u32 = if (think_split) |ts|
        (if (ts.prompt_opened_think) ts.pair.close_id else qe.no_token)
    else
        qe.no_token;
    const grammar: ?qe.Grammar = if (prep_req.json) |json| .{ .kind = json.kind, .text = .of(json.text), .after = think_end } else null;
    var tool_gate_val: qe.ToolGate = undefined;
    var tool_gate_ptr: ?*const qe.ToolGate = null;
    if (prep_req.forced_tool) |ft| {
        const tpl_src = if (active_dialect != .none) chat_template.sourceBytes(prep_req.has_tools) else null;
        const src_bytes = tpl_src orelse {
            openai.respondError(req, resp_arena, .{
                .status = .bad_request,
                .message = "active chat template has no known tool-call opener to enforce 'tool_choice'; tool_choice=\"auto\" works",
                .err_type = "invalid_request_error",
                .param = "tool_choice",
                .code = "unsupported_capability",
            });
            return;
        };
        const opener_spans = (tokenizer.forcedToolOpenerSpansAlloc(prep_arena, src_bytes, ft) catch {
            openai.respondError(req, resp_arena, openai.oomErrorResponse(req_alloc, "out of memory building forced tool opener"));
            return;
        }) orelse {
            openai.respondError(req, resp_arena, .{
                .status = .bad_request,
                .message = "active chat template has no known tool-call opener to enforce 'tool_choice'; tool_choice=\"auto\" works",
                .err_type = "invalid_request_error",
                .param = "tool_choice",
                .code = "unsupported_capability",
            });
            return;
        };
        if (!host.info.caps.tool_gate) {
            openai.respondError(req, resp_arena, .{
                .status = .bad_request,
                .message = "loaded engine does not support decode-time 'tool_gate' required to enforce 'tool_choice'",
                .err_type = "invalid_request_error",
                .param = "tool_choice",
                .code = "unsupported_capability",
            });
            return;
        }
        const rendered_opener: tokenizer.RenderedChat = .{ .spans = opener_spans };
        const opener_ids = tok.encodeChatAlloc(prep_arena, &rendered_opener) catch |err| {
            if (err == error.OutOfMemory) {
                openai.respondError(req, resp_arena, openai.oomErrorResponse(req_alloc, "out of memory tokenizing forced tool opener"));
            } else {
                openai.respondError(req, resp_arena, .{
                    .status = .bad_request,
                    .message = "active chat template has no known tool-call opener that could be tokenized to enforce 'tool_choice'; tool_choice=\"auto\" works",
                    .err_type = "invalid_request_error",
                    .param = "tool_choice",
                    .code = "unsupported_capability",
                });
            }
            return;
        };
        if (opener_ids.len == 0) {
            openai.respondError(req, resp_arena, .{
                .status = .bad_request,
                .message = "active chat template has no known tool-call opener that tokenized to non-empty IDs to enforce 'tool_choice'; tool_choice=\"auto\" works",
                .err_type = "invalid_request_error",
                .param = "tool_choice",
                .code = "unsupported_capability",
            });
            return;
        }
        if (opener_ids.len > max_tokens) {
            const message = std.fmt.allocPrint(resp_arena, "'max_tokens' is {d}, but the tool call that 'tool_choice' requires takes {d} tokens to open; raise max_tokens", .{ max_tokens, opener_ids.len }) catch {
                openai.respondError(req, resp_arena, .{
                    .status = .internal_server_error,
                    .message = "out of memory describing the max_tokens refusal",
                    .err_type = "server_error",
                });
                return;
            };
            openai.respondError(req, resp_arena, .{
                .status = .bad_request,
                .message = message,
                .err_type = "invalid_request_error",
                .param = "max_tokens",
            });
            return;
        }
        tool_gate_val = .{
            .opener = qe.span(u32, opener_ids),
            .names = .{},
            .think_end = think_end,
        };
        tool_gate_ptr = &tool_gate_val;
    }

    // Copy only the small post-submit fields into `resp_arena` so `prepared_media`, `prep_arena`,
    // and `body_owned` can be destroyed immediately after `submit`.
    var chat_req: ChatRequest = .{
        .model = resp_arena.dupe(u8, prep_req.model) catch {
            openai.respondError(req, resp_arena, .{ .status = .internal_server_error, .message = "out of memory", .err_type = "server_error" });
            return;
        },
        .has_tools = prep_req.has_tools,
        .tools_json = if (active_dialect != .none and prep_req.tools_json != null)
            (resp_arena.dupe(u8, prep_req.tools_json.?) catch {
                openai.respondError(req, resp_arena, .{ .status = .internal_server_error, .message = "out of memory", .err_type = "server_error" });
                return;
            })
        else
            null,
        .forced_tool = if (prep_req.forced_tool) |ft| switch (ft) {
            .any => .any,
            .name => |n| .{ .name = resp_arena.dupe(u8, n) catch {
                openai.respondError(req, resp_arena, .{ .status = .internal_server_error, .message = "out of memory", .err_type = "server_error" });
                return;
            } },
        } else null,
        .allow_parallel_tools = prep_req.allow_parallel_tools,
        .stream = prep_req.stream,
        .include_usage = prep_req.include_usage,
        .max_tokens = prep_req.max_tokens,
        .max_tokens_field = prep_req.max_tokens_field,
        .logprobs = prep_req.logprobs,
        .top_logprobs = prep_req.top_logprobs,
        .sampling = .{
            .stops = openai.dupeStopsAlloc(resp_arena, prep_req.sampling.stops) catch {
                openai.respondError(req, resp_arena, .{ .status = .internal_server_error, .message = "out of memory", .err_type = "server_error" });
                return;
            },
        },
    };

    const req_logprobs: u8 = if (chat_req.logprobs) @max(chat_req.top_logprobs, 1) else 0;
    var req_diag = diag_ctx;
    req_diag.route = .chat;
    req_diag.stream = chat_req.stream;
    req_diag.timing = .{
        .body_ms = if (diag_ctx.t_start_wall_ns) |tsw|
            (if (diag_ctx.t_after_body_wall_ns) |tbw| diag.elapsedMsNs(tsw, tbw) else 0.0)
        else
            0.0,
        .parse_ms = prepared.parse_ms,
        .template_ms = prepared.template_ms,
        .tok_ms = prepared.tok_ms,
    };
    const req_cache: qe.CacheHint = if (prepared.prepared_media.media.len > 0)
        .{ .history_len = 0, .keep = false, .cold = true }
    else
        .{ .history_len = prepared.history_len };
    const start_res = openai.ActiveGeneration.startConstrained(
        io,
        gpa,
        resp_arena,
        host,
        tracker,
        prompt_tokens,
        max_tokens,
        prep_req.sampling,
        req_logprobs,
        req_cache,
        tool_gate_ptr,
        if (grammar) |*g| g else null,
        prepared.prepared_media.media,
        req_diag,
    );
    // Engine deep-copies prompt tokens, tool gate, grammar, and media during `submit`; release all
    // prepare-phase memory (media buffers, parse/render/tokenize arena, and raw body) now.
    prepared.prepared_media.deinit(work_alloc);
    media_released = true;
    prep_arena_impl.deinit();
    prep_released = true;
    if (body_owned) |b| {
        b.deinit(work_alloc);
        b.* = .empty;
    }
    var gen = switch (start_res) {
        .ok => |g| g,
        .err => |e| {
            openai.respondError(req, resp_arena, e);
            return;
        },
    };
    defer gen.deinit();
    const arena = resp_arena;

    var id_buf: [40]u8 = undefined;
    const chat_id = std.fmt.bufPrint(&id_buf, "chatcmpl-{d}", .{gen.req_id}) catch "chatcmpl-0";

    const parse_tools_active = active_dialect != .none;
    var pt_buf: [reasoning.MAX_PASSTHROUGH_TOKENS]reasoning.PassthroughToken = undefined;
    const passthrough = resolveDialectPassthrough(tok, active_dialect, &pt_buf);

    if (chat_req.stream) {
        var stream_buf: [4096]u8 = undefined;
        var stream = openai.SseStream.begin(
            req,
            &gen,
            gpa,
            &stream_buf,
            .chat,
            chat_id,
            created,
            chat_req.model,
            chat_req.include_usage,
        ) orelse return;
        defer stream.deinit();

        // OpenAI chat SSE begins with an assistant role delta chunk.
        emitChatDelta(&stream, tok, "assistant", null, "", null, chat_req.top_logprobs) catch |err| {
            stream.finish(if (err == error.WriteFailed)
                .{ .disconnected = null }
            else
                .{ .failed = .{ .diag_kind = .failed } });
            return;
        };

        const base_emitter: ChatSseEmitter = .{
            .stream = &stream,
            .tok = tok,
            .has_think_split = think_split != null,
            .top_logprobs_limit = chat_req.top_logprobs,
        };

        if (!parse_tools_active) {
            // Zero-overhead fast path when no tools are active (or template dialect is unknown):
            // no buffering, no text scanning, byte-identical output.
            switch (openai.drainStream(arena, &gen, tok, chat_req.sampling.stops, 0, think_split, &stream, base_emitter)) {
                .ok => |res| {
                    if (std.mem.eql(u8, res.summary.finish_reason, "error")) {
                        stream.finish(.{ .failed = .{
                            .diag_kind = res.diag_kind,
                            .terminal = res.terminal,
                        } });
                    } else {
                        stream.finish(.{ .completed = .{
                            .finish_reason = res.summary.finish_reason,
                            .diag_kind = res.diag_kind,
                            .terminal = res.terminal,
                            .prompt_tokens = res.summary.prompt_tokens,
                            .completion_tokens = res.summary.completion_tokens,
                        } });
                    }
                },
                .server_error => |term| stream.finish(.{ .failed = .{
                    .diag_kind = .failed,
                    .terminal = term,
                } }),
                .disconnected => |term| stream.finish(.{ .disconnected = term }),
            }
            return;
        }

        var tool_emitter: ToolChatSseEmitter = .{
            .arena = arena,
            .base = base_emitter,
            .dialect = active_dialect,
            .passthrough = passthrough,
        };
        const drained = switch (openai.drainStreamWithPassthrough(arena, &gen, tok, chat_req.sampling.stops, 0, think_split, passthrough, &stream, &tool_emitter)) {
            .ok => |res| res,
            .server_error => |term| {
                stream.finish(.{ .failed = .{ .diag_kind = .failed, .terminal = term } });
                return;
            },
            .disconnected => |term| {
                stream.finish(.{ .disconnected = term });
                return;
            },
        };

        if (std.mem.eql(u8, drained.summary.finish_reason, "error")) {
            stream.finish(.{ .failed = .{
                .diag_kind = drained.diag_kind,
                .terminal = drained.terminal,
            } });
            return;
        }

        const all_calls: ?tokenizer.ParsedToolResult = if (tool_emitter.whole.items.len > 0 and
            tokenizer.shouldParseToolCalls(drained.summary.finish_details))
            tokenizer.parseToolCallsFromContentAlloc(
                arena,
                tool_emitter.whole.items,
                chat_req.tools_json,
                textEndFrom(drained.summary.finish_reason, drained.summary.stopped_by_seq),
            ) catch {
                stream.finish(.{ .failed = .{
                    .diag_kind = .failed,
                    .terminal = drained.terminal,
                } });
                return;
            }
        else
            null;
        const parsed_opt = keepAllowedCalls(&chat_req, all_calls);

        if (forcedToolMissing(chat_req.forced_tool, drained.summary.finish_reason, parsed_opt)) {
            stream.finish(.{ .failed = .{
                .diag_kind = .failed,
                .terminal = drained.terminal,
            } });
            return;
        }

        var final_finish_reason = drained.summary.finish_reason;
        if (parsed_opt) |pr| {
            const content = stripPassthroughMarkersAlloc(arena, pr.content, passthrough) catch {
                stream.finish(.{ .failed = .{ .diag_kind = .failed, .terminal = drained.terminal } });
                return;
            };
            const visible = tokenizer.unsentContent(content, tool_emitter.whole.items[0..tool_emitter.sent_len]);
            tool_emitter.emitHeldLogprobs() catch |err| {
                stream.finish(if (err == error.WriteFailed)
                    .{ .disconnected = drained.terminal }
                else
                    .{ .failed = .{ .diag_kind = .failed, .terminal = drained.terminal } });
                return;
            };
            if (visible.len > 0) {
                emitChatDelta(&stream, tok, null, null, visible, null, chat_req.top_logprobs) catch |err| {
                    stream.finish(if (err == error.WriteFailed)
                        .{ .disconnected = drained.terminal }
                    else
                        .{ .failed = .{ .diag_kind = .failed, .terminal = drained.terminal } });
                    return;
                };
            }
            for (pr.calls, 0..) |tc, idx| {
                const call_id = newToolCallId(io);
                emitChatToolCallDelta(&stream, idx, &call_id, tc) catch |err| {
                    stream.finish(if (err == error.WriteFailed)
                        .{ .disconnected = drained.terminal }
                    else
                        .{ .failed = .{ .diag_kind = .failed, .terminal = drained.terminal } });
                    return;
                };
            }
            final_finish_reason = tokenizer.toolCallFinishReason(drained.summary.finish_reason);
        } else if (tool_emitter.held.items.len > 0) {
            tool_emitter.flushHeldAtEof() catch |err| {
                stream.finish(if (err == error.WriteFailed)
                    .{ .disconnected = drained.terminal }
                else
                    .{ .failed = .{ .diag_kind = .failed, .terminal = drained.terminal } });
                return;
            };
        }

        stream.finish(.{ .completed = .{
            .finish_reason = final_finish_reason,
            .diag_kind = drained.diag_kind,
            .terminal = drained.terminal,
            .prompt_tokens = drained.summary.prompt_tokens,
            .completion_tokens = drained.summary.completion_tokens,
        } });
        return;
    }

    const collected = switch (if (!parse_tools_active)
        openai.collectNonStreaming(arena, &gen, tok, chat_req.sampling.stops, "", think_split)
    else
        openai.collectNonStreamingWithPassthrough(arena, &gen, tok, chat_req.sampling.stops, "", think_split, passthrough)) {
        .ok => |c| c,
        .err => |e| {
            openai.respondError(req, arena, e);
            return;
        },
        .disconnected => {
            gen.leaveIncomplete(req);
            return;
        },
    };

    const all_calls: ?tokenizer.ParsedToolResult = if (parse_tools_active and
        collected.text.len > 0 and
        tokenizer.shouldParseToolCalls(collected.finish_details))
        tokenizer.parseToolCallsFromContentAlloc(
            arena,
            collected.text,
            chat_req.tools_json,
            textEndFrom(collected.finish_reason, collected.stopped_by_seq),
        ) catch {
            openai.respondError(req, arena, .{ .status = .internal_server_error, .message = "out of memory parsing tool calls", .err_type = "server_error" });
            return;
        }
    else
        null;
    const parsed_tool_result = keepAllowedCalls(&chat_req, all_calls);

    if (forcedToolMissing(chat_req.forced_tool, collected.finish_reason, parsed_tool_result)) {
        openai.respondError(req, arena, .{
            .status = .internal_server_error,
            .message = "model did not produce the required tool call for 'tool_choice'",
            .err_type = "server_error",
            .code = "tool_choice_unfulfilled",
        });
        return;
    }

    const final_finish_reason: []const u8 = if (parsed_tool_result != null)
        tokenizer.toolCallFinishReason(collected.finish_reason)
    else
        collected.finish_reason;

    var aw: std.Io.Writer.Allocating = .init(arena);
    const w = &aw.writer;
    const ok = blk: {
        w.writeAll("{\"id\":") catch break :blk false;
        std.json.Stringify.encodeJsonString(chat_id, .{}, w) catch break :blk false;
        w.print(",\"object\":\"chat.completion\",\"created\":{d},\"model\":", .{created}) catch break :blk false;
        std.json.Stringify.encodeJsonString(chat_req.model, .{}, w) catch break :blk false;
        w.writeAll(",\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":") catch break :blk false;
        if (parsed_tool_result) |pr| {
            const visible = stripPassthroughMarkersAlloc(arena, pr.content, passthrough) catch break :blk false;
            if (visible.len > 0 or pr.calls.len == 0) {
                std.json.Stringify.encodeJsonString(visible, .{}, w) catch break :blk false;
            } else {
                w.writeAll("null") catch break :blk false;
            }
            if (collected.reasoning.len > 0) {
                w.writeAll(",\"reasoning_content\":") catch break :blk false;
                std.json.Stringify.encodeJsonString(collected.reasoning, .{}, w) catch break :blk false;
            }
            if (pr.calls.len > 0) {
                w.writeAll(",\"tool_calls\":[") catch break :blk false;
                for (pr.calls, 0..) |tc, idx| {
                    if (idx > 0) w.writeByte(',') catch break :blk false;
                    const call_id = newToolCallId(io);
                    writeToolCallObject(w, null, &call_id, tc) catch break :blk false;
                }
                w.writeByte(']') catch break :blk false;
            }
        } else {
            const plain_text = cleanNonToolFallbackAlloc(arena, active_dialect, collected.text, passthrough) catch break :blk false;
            std.json.Stringify.encodeJsonString(plain_text, .{}, w) catch break :blk false;
            if (collected.reasoning.len > 0) {
                w.writeAll(",\"reasoning_content\":") catch break :blk false;
                std.json.Stringify.encodeJsonString(collected.reasoning, .{}, w) catch break :blk false;
            }
        }
        w.writeAll("},\"logprobs\":") catch break :blk false;
        if (chat_req.logprobs) {
            writeChatLogprobsContent(arena, w, tok, collected.logprobs, chat_req.top_logprobs) catch break :blk false;
        } else {
            w.writeAll("null") catch break :blk false;
        }
        w.writeAll(",\"finish_reason\":") catch break :blk false;
        std.json.Stringify.encodeJsonString(final_finish_reason, .{}, w) catch break :blk false;
        w.print(
            "}}],\"usage\":{{\"prompt_tokens\":{d},\"completion_tokens\":{d},\"total_tokens\":{d}}}}}\n",
            .{ collected.prompt_tokens, collected.completion_tokens, @as(u64, collected.prompt_tokens) + collected.completion_tokens },
        ) catch break :blk false;
        break :blk true;
    };
    if (!ok) {
        openai.respondError(req, arena, .{ .status = .internal_server_error, .message = "out of memory formatting response", .err_type = "server_error" });
        return;
    }

    const payload = aw.toOwnedSlice() catch {
        openai.respondError(req, arena, .{ .status = .internal_server_error, .message = "out of memory formatting response", .err_type = "server_error" });
        return;
    };
    openai.respondJson(req, .ok, payload) catch {};
}

test "error-path: parseChatRequestWithWork" {
    const qsgate = @import("qsgate");
    const runs = try qsgate.run(struct {
        fn go(a: Allocator) !void {
            var out_arena = std.heap.ArenaAllocator.init(a);
            defer out_arena.deinit();
            const res = try parseChatRequestWithWork(
                a,
                out_arena.allocator(),
                \\{"model":"m","unknown_blob":[1,2,3],"messages":[{"role":"user","content":"hi"}],"tools":[{"type":"function","function":{"name":"f","parameters":{}}}],"tool_choice":{"type":"function","function":{"name":"f"}},"chat_template_kwargs":{"x":1},"stop":["END"]}
            ,
                "m",
                1000,
                .{},
            );
            try std.testing.expect(res == .ok);
            try std.testing.expectEqualStrings("m", res.ok.model);
            try std.testing.expect(res.ok.has_tools);
            try std.testing.expect(res.ok.forced_tool != null);
            try std.testing.expectEqualStrings("f", res.ok.forced_tool.?.name);
        }
    }.go, .{});
    try std.testing.expect(runs >= 2);
}
