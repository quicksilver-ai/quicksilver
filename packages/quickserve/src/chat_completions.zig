//! OpenAI-compatible `POST /v1/chat/completions` handler for `quickserve` (Part of #784 / #780).
//!
//! Delegates chat prompt rendering strictly to an engine-owned renderer when `host.ownsTemplate()`
//! (`Caps.owns_template` + `Engine.render != null`), passing the normalized
//! `{"messages":...,"add_generation_prompt":true,"tools"?:...,"chat_template_kwargs"?:...}`
//! JSON object defined on `quickengine.Engine.render`.
//! Shares parameter parsing, generation lifecycle, and token draining with `openai.zig`,
//! and routes all token byte lookups through `tokenizer.Tokenizer`.

const std = @import("std");
const qe = @import("quickengine");
const engine_host = @import("engine_host.zig");
const stream_bridge = @import("stream_bridge.zig");
const tokenizer = @import("tokenizer.zig");
const openai = @import("openai.zig");

const Allocator = std.mem.Allocator;

pub const MAX_CHAT_TOP_LOGPROBS: u8 = 20;

pub const ChatRequest = struct {
    model: []const u8,
    messages: std.json.Value,
    tools: ?std.json.Value = null,
    chat_template_kwargs: ?std.json.Value = null,
    stream: bool = false,
    include_usage: bool = false,
    max_tokens: ?u32 = null,
    logprobs: bool = false,
    top_logprobs: u8 = 0,
    sampling: openai.SamplingParams = .{},
};

pub const ParseChatResult = union(enum) {
    ok: ChatRequest,
    err: openai.ErrorResponse,
};

/// Validate OpenAI `messages` (string, null, or array of `{"type":"text","text":...}` parts),
/// flattening text-part arrays to a single string, defaulting omitted `content` to `""`,
/// and failing closed on unsupported multimodal parts.
fn validateMessages(arena: Allocator, msgs_val: std.json.Value) Allocator.Error!union(enum) { ok: std.json.Value, err: openai.ErrorResponse } {
    const arr = switch (msgs_val) {
        .array => |a| a,
        else => return .{ .err = .{
            .status = .bad_request,
            .message = "'messages' must be a non-empty array",
            .err_type = "invalid_request_error",
            .param = "messages",
        } },
    };
    if (arr.items.len == 0) {
        return .{ .err = .{
            .status = .bad_request,
            .message = "'messages' must not be empty",
            .err_type = "invalid_request_error",
            .param = "messages",
        } };
    }

    var norm_arr = std.json.Array.init(arena);
    try norm_arr.ensureTotalCapacity(arr.items.len);

    for (arr.items) |item| {
        const obj = switch (item) {
            .object => |o| o,
            else => return .{ .err = .{
                .status = .bad_request,
                .message = "every element of 'messages' must be an object",
                .err_type = "invalid_request_error",
                .param = "messages",
            } },
        };

        const role_v = obj.get("role") orelse return .{ .err = .{
            .status = .bad_request,
            .message = "every message must include a string 'role'",
            .err_type = "invalid_request_error",
            .param = "messages",
        } };
        switch (role_v) {
            .string => |s| if (s.len == 0) return .{ .err = .{
                .status = .bad_request,
                .message = "message 'role' must not be empty",
                .err_type = "invalid_request_error",
                .param = "messages",
            } },
            else => return .{ .err = .{
                .status = .bad_request,
                .message = "message 'role' must be a string",
                .err_type = "invalid_request_error",
                .param = "messages",
            } },
        }

        var copy: std.json.ObjectMap = .empty;
        var it = obj.iterator();
        while (it.next()) |e| {
            if (std.mem.eql(u8, e.key_ptr.*, "content")) {
                switch (e.value_ptr.*) {
                    .string, .null => try copy.put(arena, e.key_ptr.*, e.value_ptr.*),
                    .array => |parts| {
                        var joined: std.ArrayList(u8) = .empty;
                        for (parts.items) |part| {
                            const po = switch (part) {
                                .object => |o| o,
                                else => return .{ .err = .{
                                    .status = .bad_request,
                                    .message = "message 'content' array parts must be objects",
                                    .err_type = "invalid_request_error",
                                    .param = "messages",
                                } },
                            };
                            const pt_v = po.get("type") orelse return .{ .err = .{
                                .status = .bad_request,
                                .message = "message content part missing 'type'",
                                .err_type = "invalid_request_error",
                                .param = "messages",
                            } };
                            const pt_s = switch (pt_v) {
                                .string => |s| s,
                                else => return .{ .err = .{
                                    .status = .bad_request,
                                    .message = "message content part 'type' must be a string",
                                    .err_type = "invalid_request_error",
                                    .param = "messages",
                                } },
                            };
                            if (!std.mem.eql(u8, pt_s, "text")) {
                                return .{ .err = .{
                                    .status = .bad_request,
                                    .message = "only text content parts are supported in v1",
                                    .err_type = "invalid_request_error",
                                    .param = "messages",
                                    .code = "unsupported_content_part",
                                } };
                            }
                            const txt_v = po.get("text") orelse return .{ .err = .{
                                .status = .bad_request,
                                .message = "text content part missing 'text'",
                                .err_type = "invalid_request_error",
                                .param = "messages",
                            } };
                            switch (txt_v) {
                                .string => |s| try joined.appendSlice(arena, s),
                                else => return .{ .err = .{
                                    .status = .bad_request,
                                    .message = "text content part 'text' must be a string",
                                    .err_type = "invalid_request_error",
                                    .param = "messages",
                                } },
                            }
                        }
                        try copy.put(arena, "content", .{ .string = try joined.toOwnedSlice(arena) });
                    },
                    else => return .{ .err = .{
                        .status = .bad_request,
                        .message = "message 'content' must be a string, null, or array of text parts",
                        .err_type = "invalid_request_error",
                        .param = "messages",
                    } },
                }
            } else {
                try copy.put(arena, e.key_ptr.*, e.value_ptr.*);
            }
        }
        if (!copy.contains("content")) {
            try copy.put(arena, "content", .{ .string = "" });
        }
        norm_arr.appendAssumeCapacity(.{ .object = copy });
    }

    return .{ .ok = .{ .array = norm_arr } };
}

pub fn parseChatRequest(
    arena: Allocator,
    body: []const u8,
    served_model: []const u8,
    vocab_size: u32,
    defaults: openai.SamplingDefaults,
) Allocator.Error!ParseChatResult {
    const root = switch (openai.parseJsonObject(arena, body)) {
        .ok => |obj| obj,
        .err => |e| return .{ .err = e },
    };

    const model = switch (openai.parseModel(root, served_model)) {
        .ok => |m| m,
        .err => |e| return .{ .err = e },
    };

    // messages (required)
    const msgs_val = root.get("messages") orelse return .{ .err = .{
        .status = .bad_request,
        .message = "missing required parameter 'messages'",
        .err_type = "invalid_request_error",
        .param = "messages",
    } };
    const norm_msgs = switch (try validateMessages(arena, msgs_val)) {
        .ok => |m| m,
        .err => |e| return .{ .err = e },
    };

    if (openai.parseNOne(root)) |e| return .{ .err = e };

    const stream_opts = switch (openai.parseStreamOptions(root)) {
        .ok => |s| s,
        .err => |e| return .{ .err = e },
    };

    var out: ChatRequest = .{
        .model = model,
        .messages = norm_msgs,
        .stream = stream_opts.stream,
        .include_usage = stream_opts.include_usage,
    };

    // tools (optional array passed through to engine renderer)
    if (root.get("tools")) |tv| {
        switch (tv) {
            .null => {},
            .array => out.tools = tv,
            else => return .{ .err = .{
                .status = .bad_request,
                .message = "'tools' must be an array",
                .err_type = "invalid_request_error",
                .param = "tools",
            } },
        }
    }

    // chat_template_kwargs (optional object passed through to engine renderer)
    if (root.get("chat_template_kwargs")) |kv| {
        switch (kv) {
            .null => {},
            .object => out.chat_template_kwargs = kv,
            else => return .{ .err = .{
                .status = .bad_request,
                .message = "'chat_template_kwargs' must be an object",
                .err_type = "invalid_request_error",
                .param = "chat_template_kwargs",
            } },
        }
    }

    // response_format (fail closed in v1 unless {"type":"text"})
    if (root.get("response_format")) |rf| {
        switch (rf) {
            .null => {},
            .object => |obj| {
                const tv = obj.get("type") orelse return .{ .err = .{
                    .status = .bad_request,
                    .message = "'response_format' missing 'type'",
                    .err_type = "invalid_request_error",
                    .param = "response_format",
                } };
                if (tv != .string or !std.mem.eql(u8, tv.string, "text")) {
                    return .{ .err = .{
                        .status = .bad_request,
                        .message = "structured 'response_format' is not supported in v1",
                        .err_type = "invalid_request_error",
                        .param = "response_format",
                        .code = "unsupported_capability",
                    } };
                }
            },
            else => return .{ .err = .{
                .status = .bad_request,
                .message = "'response_format' must be an object",
                .err_type = "invalid_request_error",
                .param = "response_format",
            } },
        }
    }

    // max_tokens / max_completion_tokens (`max_completion_tokens` takes precedence)
    out.max_tokens = switch (openai.parsePositiveMaxTokens(root, "max_tokens")) {
        .ok => |mt| mt,
        .err => |e| return .{ .err = e },
    };
    switch (openai.parsePositiveMaxTokens(root, "max_completion_tokens")) {
        .ok => |mct| if (mct) |v| {
            out.max_tokens = v;
        },
        .err => |e| return .{ .err = e },
    }

    out.sampling = switch (try openai.parseSamplingParams(arena, root, vocab_size, defaults)) {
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
                .message = "'top_logprobs' must be an integer in [0, 20]",
                .err_type = "invalid_request_error",
                .param = "top_logprobs",
            } };
            if (tl > MAX_CHAT_TOP_LOGPROBS) return .{ .err = .{
                .status = .bad_request,
                .message = "'top_logprobs' must be <= 20",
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

/// Serialize the normalized `Engine.render` input JSON object:
/// `{"messages":...,"add_generation_prompt":true,"tools"?:...,"chat_template_kwargs"?:...}`.
fn serializeRenderInputJson(arena: Allocator, chat_req: ChatRequest) Allocator.Error![]u8 {
    var aw: std.Io.Writer.Allocating = .init(arena);
    errdefer aw.deinit();
    const w = &aw.writer;

    w.writeAll("{\"messages\":") catch return error.OutOfMemory;
    std.json.Stringify.value(chat_req.messages, .{}, w) catch return error.OutOfMemory;
    w.writeAll(",\"add_generation_prompt\":true") catch return error.OutOfMemory;
    if (chat_req.tools) |tools| {
        w.writeAll(",\"tools\":") catch return error.OutOfMemory;
        std.json.Stringify.value(tools, .{}, w) catch return error.OutOfMemory;
    }
    if (chat_req.chat_template_kwargs) |kwargs| {
        w.writeAll(",\"chat_template_kwargs\":") catch return error.OutOfMemory;
        std.json.Stringify.value(kwargs, .{}, w) catch return error.OutOfMemory;
    }
    w.writeByte('}') catch return error.OutOfMemory;
    return aw.toOwnedSlice();
}

fn writeChatLogprobsContent(
    w: *std.Io.Writer,
    tok: *const tokenizer.Tokenizer,
    snaps: []const stream_bridge.LogprobSnapshot,
) !void {
    try w.writeAll("{\"content\":[");
    for (snaps, 0..) |s, i| {
        if (i > 0) try w.writeByte(',');
        const piece = tok.tokenBytes(s.token) orelse "";
        try w.writeAll("{\"token\":");
        try std.json.Stringify.encodeJsonString(piece, .{}, w);
        try w.print(",\"logprob\":{d},\"bytes\":[", .{s.logprob});
        for (piece, 0..) |b, bi| {
            if (bi > 0) try w.writeByte(',');
            try w.print("{d}", .{b});
        }
        try w.writeAll("],\"top_logprobs\":[");
        for (0..s.top_count) |j| {
            if (j > 0) try w.writeByte(',');
            const tp = tok.tokenBytes(s.top[j].token) orelse "";
            try w.writeAll("{\"token\":");
            try std.json.Stringify.encodeJsonString(tp, .{}, w);
            try w.print(",\"logprob\":{d},\"bytes\":[", .{s.top[j].logprob});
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

fn writeChatSseChunk(
    bw: *std.http.BodyWriter,
    tok: *const tokenizer.Tokenizer,
    id: []const u8,
    created: i64,
    model: []const u8,
    role: ?[]const u8,
    content: ?[]const u8,
    logprob: ?stream_bridge.LogprobSnapshot,
    finish_reason: ?[]const u8,
) !void {
    const w = &bw.writer;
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
    if (content) |c| {
        if (need_comma) try w.writeByte(',');
        try w.writeAll("\"content\":");
        try std.json.Stringify.encodeJsonString(c, .{}, w);
    }
    try w.writeAll("},\"logprobs\":");
    if (logprob) |lp| {
        const snaps = [_]stream_bridge.LogprobSnapshot{lp};
        try writeChatLogprobsContent(w, tok, &snaps);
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
    try bw.writer.flush();
    try bw.flush();
}

fn writeChatUsageSseChunk(
    bw: *std.http.BodyWriter,
    id: []const u8,
    created: i64,
    model: []const u8,
    prompt_tokens: u32,
    completion_tokens: u32,
) !void {
    const w = &bw.writer;
    try w.writeAll("data: {\"id\":");
    try std.json.Stringify.encodeJsonString(id, .{}, w);
    try w.print(",\"object\":\"chat.completion.chunk\",\"created\":{d},\"model\":", .{created});
    try std.json.Stringify.encodeJsonString(model, .{}, w);
    try w.print(
        ",\"choices\":[],\"usage\":{{\"prompt_tokens\":{d},\"completion_tokens\":{d},\"total_tokens\":{d}}}}}\n\n",
        .{ prompt_tokens, completion_tokens, @as(u64, prompt_tokens) + completion_tokens },
    );
    try bw.writer.flush();
    try bw.flush();
}

const ChatSseEmitter = struct {
    bw: *std.http.BodyWriter,
    tok: *const tokenizer.Tokenizer,
    id: []const u8,
    created: i64,
    model: []const u8,

    pub fn emit(
        self: @This(),
        text: []const u8,
        logprob: ?stream_bridge.LogprobSnapshot,
        _: usize,
    ) !void {
        try writeChatSseChunk(self.bw, self.tok, self.id, self.created, self.model, null, text, logprob, null);
    }
};

fn renderEngineTokens(host: *const engine_host.EngineHost, arena: Allocator, chat_json: []const u8) ![]u32 {
    const render_fn = host.table.render orelse return error.TemplateEngineUnavailable;
    var cap: usize = @max(chat_json.len + 64, 256);
    const max_cap: usize = @max(@as(usize, host.info.context_window) + 1, 65536);
    while (true) {
        const buf = try arena.alloc(u32, cap);
        const n = render_fn(host.handle, qe.Str.of(chat_json), buf.ptr, buf.len);
        if (n < buf.len) return buf[0..n];
        if (n >= max_cap or cap >= max_cap) return error.TokenizerOverflow;
        const next_cap = @max(n + 1, cap * 2);
        cap = @min(next_cap, max_cap);
    }
}

/// Handle `POST /v1/chat/completions` end-to-end.
/// Caller (`http_server.zig`) gates `host.ownsTemplate()` before reading the request body.
pub fn handleChatCompletions(
    req: *std.http.Server.Request,
    io: std.Io,
    arena: Allocator,
    gpa: Allocator,
    host: *engine_host.EngineHost,
    tok: *const tokenizer.Tokenizer,
    body: []const u8,
    defaults: openai.SamplingDefaults,
    tracker: ?openai.InflightTracker,
) void {
    const parsed_res = parseChatRequest(arena, body, host.servedModelName(), host.info.vocab_size, defaults) catch {
        openai.respondError(req, arena, .{
            .status = .internal_server_error,
            .message = "out of memory parsing chat request",
            .err_type = "server_error",
        });
        return;
    };
    const chat_req = switch (parsed_res) {
        .ok => |r| r,
        .err => |e| {
            openai.respondError(req, arena, e);
            return;
        },
    };

    const render_json = serializeRenderInputJson(arena, chat_req) catch {
        openai.respondError(req, arena, .{
            .status = .internal_server_error,
            .message = "out of memory serializing chat render input",
            .err_type = "server_error",
        });
        return;
    };

    const prompt_tokens = renderEngineTokens(host, arena, render_json) catch |err| {
        switch (err) {
            error.OutOfMemory => openai.respondError(req, arena, .{
                .status = .internal_server_error,
                .message = "out of memory rendering chat messages",
                .err_type = "server_error",
            }),
            error.TemplateEngineUnavailable => openai.respondError(req, arena, .{
                .status = .not_implemented,
                .message = "engine does not own a chat template renderer (Caps.owns_template=false); use /v1/completions",
                .err_type = "invalid_request_error",
                .code = "template_engine_unavailable",
            }),
            error.TokenizerOverflow => openai.respondError(req, arena, .{
                .status = .bad_request,
                .message = "rendered messages exceed maximum token length",
                .err_type = "invalid_request_error",
                .param = "messages",
                .code = "context_length_exceeded",
            }),
        }
        return;
    };

    if (prompt_tokens.len == 0) {
        openai.respondError(req, arena, .{
            .status = .bad_request,
            .message = "rendered chat prompt tokenized to zero tokens",
            .err_type = "invalid_request_error",
            .param = "messages",
        });
        return;
    }

    const prompt_len_u32: u32 = std.math.cast(u32, prompt_tokens.len) orelse {
        openai.respondError(req, arena, .{
            .status = .bad_request,
            .message = "prompt exceeds maximum token length",
            .err_type = "invalid_request_error",
            .param = "messages",
            .code = "context_length_exceeded",
        });
        return;
    };

    const max_tokens = switch (openai.resolveMaxTokens(host.info.context_window, prompt_len_u32, chat_req.max_tokens, "messages")) {
        .ok => |mt| mt,
        .err => |e| {
            openai.respondError(req, arena, e);
            return;
        },
    };

    const req_logprobs: u8 = if (chat_req.logprobs) @max(chat_req.top_logprobs, 1) else 0;
    var gen = switch (openai.ActiveGeneration.start(
        io,
        gpa,
        host,
        tracker,
        prompt_tokens,
        max_tokens,
        chat_req.sampling,
        req_logprobs,
    )) {
        .ok => |g| g,
        .err => |e| {
            openai.respondError(req, arena, e);
            return;
        },
    };
    defer gen.deinit();

    var id_buf: [40]u8 = undefined;
    const chat_id = std.fmt.bufPrint(&id_buf, "chatcmpl-{d}", .{gen.req_id}) catch "chatcmpl-0";
    const created: i64 = @intCast(@divTrunc(std.Io.Clock.real.now(io).nanoseconds, std.time.ns_per_s));

    if (chat_req.stream) {
        var stream_buf: [4096]u8 = undefined;
        var bw = req.respondStreaming(&stream_buf, .{
            .respond_options = .{
                .status = .ok,
                .extra_headers = &.{
                    .{ .name = "content-type", .value = "text/event-stream; charset=utf-8" },
                    .{ .name = "cache-control", .value = "no-cache" },
                    .{ .name = "x-accel-buffering", .value = "no" },
                },
            },
        }) catch return;

        // OpenAI chat SSE begins with an assistant role delta chunk.
        writeChatSseChunk(&bw, tok, chat_id, created, chat_req.model, "assistant", "", null, null) catch return;

        const emitter: ChatSseEmitter = .{
            .bw = &bw,
            .tok = tok,
            .id = chat_id,
            .created = created,
            .model = chat_req.model,
        };
        const summary = openai.drainStream(arena, &gen, tok, chat_req.sampling.stops, 0, emitter) catch return;

        writeChatSseChunk(&bw, tok, chat_id, created, chat_req.model, null, null, null, summary.finish_reason) catch return;
        if (chat_req.include_usage) {
            writeChatUsageSseChunk(&bw, chat_id, created, chat_req.model, summary.prompt_tokens, summary.completion_tokens) catch return;
        }
        bw.writer.writeAll("data: [DONE]\n\n") catch return;
        bw.end() catch return;
        return;
    }

    const collected = switch (openai.collectNonStreaming(arena, &gen, tok, chat_req.sampling.stops, "")) {
        .ok => |c| c,
        .err => |e| {
            openai.respondError(req, arena, e);
            return;
        },
    };

    var aw: std.Io.Writer.Allocating = .init(arena);
    const w = &aw.writer;
    const ok = blk: {
        w.writeAll("{\"id\":") catch break :blk false;
        std.json.Stringify.encodeJsonString(chat_id, .{}, w) catch break :blk false;
        w.print(",\"object\":\"chat.completion\",\"created\":{d},\"model\":", .{created}) catch break :blk false;
        std.json.Stringify.encodeJsonString(chat_req.model, .{}, w) catch break :blk false;
        w.writeAll(",\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":") catch break :blk false;
        std.json.Stringify.encodeJsonString(collected.text, .{}, w) catch break :blk false;
        w.writeAll("},\"logprobs\":") catch break :blk false;
        if (chat_req.logprobs) {
            writeChatLogprobsContent(w, tok, collected.logprobs) catch break :blk false;
        } else {
            w.writeAll("null") catch break :blk false;
        }
        w.writeAll(",\"finish_reason\":") catch break :blk false;
        std.json.Stringify.encodeJsonString(collected.finish_reason, .{}, w) catch break :blk false;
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
