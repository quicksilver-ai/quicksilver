//! OpenAI-compatible HTTP request/response handling for `quickserve`.
//!
//! QS-1 implements:
//! - `GET /health`
//! - `GET /v1/models` and `GET /v1/models/{id}`
//! - `POST /v1/completions` (non-streaming JSON and SSE streaming)
//! - Fail-closed OpenAI error envelopes, strict parameter validation, and capability gating
//!   via `quickengine.refusal`.

const std = @import("std");
const qe = @import("quickengine");
const qst = @import("quickstream");
const engine_host = @import("engine_host.zig");
const stream_bridge = @import("stream_bridge.zig");
const tokenizer = @import("tokenizer.zig");

const Allocator = std.mem.Allocator;

pub const MAX_STOP_SEQUENCES: usize = 4;
pub const MAX_COMPLETION_LOGPROBS: u8 = 5;

pub const ErrorResponse = struct {
    status: std.http.Status,
    message: []const u8,
    err_type: []const u8,
    param: ?[]const u8 = null,
    code: ?[]const u8 = null,
};

pub const CompletionRequest = struct {
    model: []const u8,
    prompt: []const u8,
    stream: bool = false,
    include_usage: bool = false,
    echo: bool = false,
    max_tokens: ?u32 = null,
    temperature: f32 = 1.0,
    top_p: f32 = 1.0,
    top_k: u32 = 0,
    min_p: f32 = 0.0,
    seed: ?u64 = null,
    presence_penalty: f32 = 0.0,
    frequency_penalty: f32 = 0.0,
    repetition_penalty: f32 = 1.0,
    logprobs: u8 = 0,
    stops: []const []const u8 = &.{},
    logit_bias: []const qe.Bias = &.{},
};

pub const InflightTracker = struct {
    ctx: *anyopaque,
    register_fn: *const fn (ctx: *anyopaque, req_id: u64, bridge: *stream_bridge.RequestBridge) Allocator.Error!void,
    unregister_fn: *const fn (ctx: *anyopaque, req_id: u64) void,

    pub fn register(self: InflightTracker, req_id: u64, bridge: *stream_bridge.RequestBridge) Allocator.Error!void {
        return self.register_fn(self.ctx, req_id, bridge);
    }

    pub fn unregister(self: InflightTracker, req_id: u64) void {
        self.unregister_fn(self.ctx, req_id);
    }
};

pub fn writeErrorJson(allocator: Allocator, err: ErrorResponse) Allocator.Error![]u8 {
    var aw: std.Io.Writer.Allocating = .init(allocator);
    errdefer aw.deinit();
    const w = &aw.writer;

    w.writeAll("{\"error\":{\"message\":") catch return error.OutOfMemory;
    std.json.Stringify.encodeJsonString(err.message, .{}, w) catch return error.OutOfMemory;
    w.writeAll(",\"type\":") catch return error.OutOfMemory;
    std.json.Stringify.encodeJsonString(err.err_type, .{}, w) catch return error.OutOfMemory;
    w.writeAll(",\"param\":") catch return error.OutOfMemory;
    if (err.param) |p| {
        std.json.Stringify.encodeJsonString(p, .{}, w) catch return error.OutOfMemory;
    } else {
        w.writeAll("null") catch return error.OutOfMemory;
    }
    w.writeAll(",\"code\":") catch return error.OutOfMemory;
    if (err.code) |c| {
        std.json.Stringify.encodeJsonString(c, .{}, w) catch return error.OutOfMemory;
    } else {
        w.writeAll("null") catch return error.OutOfMemory;
    }
    w.writeAll("}}\n") catch return error.OutOfMemory;
    return aw.toOwnedSlice();
}

pub fn respondError(req: *std.http.Server.Request, allocator: Allocator, err: ErrorResponse) void {
    const body = writeErrorJson(allocator, err) catch "{\"error\":{\"message\":\"out of memory\",\"type\":\"server_error\",\"param\":null,\"code\":null}}\n";
    // Close the connection on error responses so `std.http.Server.discardBody` never drains
    // arbitrary unauthenticated or oversized request bodies off the wire.
    req.head.keep_alive = false;
    req.respond(body, .{
        .status = err.status,
        .keep_alive = false,
        .extra_headers = &.{
            .{ .name = "content-type", .value = "application/json" },
        },
    }) catch {};
}

pub fn respondJson(req: *std.http.Server.Request, status: std.http.Status, body: []const u8) !void {
    try req.respond(body, .{
        .status = status,
        .extra_headers = &.{
            .{ .name = "content-type", .value = "application/json" },
        },
    });
}

pub fn formatModelsListJson(allocator: Allocator, model_id: []const u8, created: i64) Allocator.Error![]u8 {
    var aw: std.Io.Writer.Allocating = .init(allocator);
    errdefer aw.deinit();
    const w = &aw.writer;

    w.writeAll("{\"object\":\"list\",\"data\":[{\"id\":") catch return error.OutOfMemory;
    std.json.Stringify.encodeJsonString(model_id, .{}, w) catch return error.OutOfMemory;
    w.print(",\"object\":\"model\",\"created\":{d},\"owned_by\":\"quicksilver\"}}]}}\n", .{created}) catch return error.OutOfMemory;
    return aw.toOwnedSlice();
}

pub fn formatSingleModelJson(allocator: Allocator, model_id: []const u8, created: i64) Allocator.Error![]u8 {
    var aw: std.Io.Writer.Allocating = .init(allocator);
    errdefer aw.deinit();
    const w = &aw.writer;

    w.writeAll("{\"id\":") catch return error.OutOfMemory;
    std.json.Stringify.encodeJsonString(model_id, .{}, w) catch return error.OutOfMemory;
    w.print(",\"object\":\"model\",\"created\":{d},\"owned_by\":\"quicksilver\"}}\n", .{created}) catch return error.OutOfMemory;
    return aw.toOwnedSlice();
}

fn parseF32(val: std.json.Value) ?f32 {
    const f: f64 = switch (val) {
        .float => |v| v,
        .integer => |v| @floatFromInt(v),
        else => return null,
    };
    if (!std.math.isFinite(f)) return null;
    const out: f32 = @floatCast(f);
    if (!std.math.isFinite(out)) return null;
    return out;
}

fn parseU32(val: std.json.Value) ?u32 {
    return switch (val) {
        .integer => |v| if (v >= 0 and v <= std.math.maxInt(u32)) @intCast(v) else null,
        else => null,
    };
}

pub const MAX_UNBOUNDED_TOKENS: u32 = 1_048_576;
pub const MAX_TOP_K_FALLBACK: u32 = 1_000_000;
pub const MAX_REPETITION_PENALTY: f32 = 100.0;

fn parseSeedU64(val: std.json.Value) ?u64 {
    return switch (val) {
        .integer => |v| if (v >= 0) @intCast(v) else null,
        .number_string => |s| std.fmt.parseInt(u64, s, 10) catch null,
        else => null,
    };
}

pub const ParseCompletionResult = union(enum) {
    ok: CompletionRequest,
    err: ErrorResponse,
};

/// Parse and strictly validate a `POST /v1/completions` JSON payload using `arena`.
pub fn parseCompletionRequest(
    arena: Allocator,
    body: []const u8,
    served_model: []const u8,
    vocab_size: u32,
) Allocator.Error!ParseCompletionResult {
    const parsed = std.json.parseFromSlice(std.json.Value, arena, body, .{}) catch {
        return .{ .err = .{
            .status = .bad_request,
            .message = "malformed JSON request body",
            .err_type = "invalid_request_error",
        } };
    };
    const root = switch (parsed.value) {
        .object => |obj| obj,
        else => return .{ .err = .{
            .status = .bad_request,
            .message = "request body must be a JSON object",
            .err_type = "invalid_request_error",
        } },
    };

    var out: CompletionRequest = .{
        .model = "",
        .prompt = "",
    };

    // model (required)
    const model_val = root.get("model") orelse return .{ .err = .{
        .status = .bad_request,
        .message = "missing required parameter 'model'",
        .err_type = "invalid_request_error",
        .param = "model",
    } };
    switch (model_val) {
        .string => |s| {
            if (s.len == 0) {
                return .{ .err = .{
                    .status = .bad_request,
                    .message = "'model' must be a non-empty string",
                    .err_type = "invalid_request_error",
                    .param = "model",
                } };
            }
            if (!std.mem.eql(u8, s, served_model)) {
                return .{ .err = .{
                    .status = .not_found,
                    .message = "requested model is not loaded",
                    .err_type = "invalid_request_error",
                    .param = "model",
                    .code = "model_not_found",
                } };
            }
            out.model = s;
        },
        else => return .{ .err = .{
            .status = .bad_request,
            .message = "'model' must be a string",
            .err_type = "invalid_request_error",
            .param = "model",
        } },
    }

    // prompt (required: non-empty string or 1-element string array)
    const prompt_val = root.get("prompt") orelse return .{ .err = .{
        .status = .bad_request,
        .message = "missing required parameter 'prompt'",
        .err_type = "invalid_request_error",
        .param = "prompt",
    } };
    switch (prompt_val) {
        .string => |s| {
            if (s.len == 0) {
                return .{ .err = .{
                    .status = .bad_request,
                    .message = "'prompt' must not be empty",
                    .err_type = "invalid_request_error",
                    .param = "prompt",
                } };
            }
            out.prompt = s;
        },
        .array => |arr| {
            if (arr.items.len != 1) {
                return .{ .err = .{
                    .status = .bad_request,
                    .message = "'prompt' array must contain exactly 1 string in v1",
                    .err_type = "invalid_request_error",
                    .param = "prompt",
                } };
            }
            switch (arr.items[0]) {
                .string => |s| {
                    if (s.len == 0) {
                        return .{ .err = .{
                            .status = .bad_request,
                            .message = "'prompt' must not be empty",
                            .err_type = "invalid_request_error",
                            .param = "prompt",
                        } };
                    }
                    out.prompt = s;
                },
                else => return .{ .err = .{
                    .status = .bad_request,
                    .message = "'prompt' array element must be a string",
                    .err_type = "invalid_request_error",
                    .param = "prompt",
                } },
            }
        },
        else => return .{ .err = .{
            .status = .bad_request,
            .message = "'prompt' must be a string or single-element string array",
            .err_type = "invalid_request_error",
            .param = "prompt",
        } },
    }

    // n (must be 1)
    if (root.get("n")) |v| {
        if (v != .null) {
            const n = parseU32(v) orelse return .{ .err = .{
                .status = .bad_request,
                .message = "'n' must be an integer equal to 1",
                .err_type = "invalid_request_error",
                .param = "n",
            } };
            if (n != 1) {
                return .{ .err = .{
                    .status = .bad_request,
                    .message = "only n=1 is supported in v1",
                    .err_type = "invalid_request_error",
                    .param = "n",
                } };
            }
        }
    }

    // best_of (must be 1 if set)
    if (root.get("best_of")) |v| {
        if (v != .null) {
            const bo = parseU32(v) orelse return .{ .err = .{
                .status = .bad_request,
                .message = "'best_of' must be an integer equal to 1",
                .err_type = "invalid_request_error",
                .param = "best_of",
            } };
            if (bo != 1) {
                return .{ .err = .{
                    .status = .bad_request,
                    .message = "best_of > 1 is not supported in v1",
                    .err_type = "invalid_request_error",
                    .param = "best_of",
                } };
            }
        }
    }

    // suffix (unsupported in v1)
    if (root.get("suffix")) |v| {
        if (v != .null) {
            return .{ .err = .{
                .status = .bad_request,
                .message = "'suffix' is not supported in v1",
                .err_type = "invalid_request_error",
                .param = "suffix",
            } };
        }
    }

    // stream
    if (root.get("stream")) |v| {
        switch (v) {
            .bool => |b| out.stream = b,
            .null => {},
            else => return .{ .err = .{
                .status = .bad_request,
                .message = "'stream' must be a boolean",
                .err_type = "invalid_request_error",
                .param = "stream",
            } },
        }
    }

    // stream_options
    if (root.get("stream_options")) |v| {
        switch (v) {
            .null => {},
            .object => |obj| {
                if (!out.stream) {
                    return .{ .err = .{
                        .status = .bad_request,
                        .message = "'stream_options' is only allowed when 'stream' is true",
                        .err_type = "invalid_request_error",
                        .param = "stream_options",
                    } };
                }
                if (obj.get("include_usage")) |iu| {
                    switch (iu) {
                        .bool => |b| out.include_usage = b,
                        .null => {},
                        else => return .{ .err = .{
                            .status = .bad_request,
                            .message = "'stream_options.include_usage' must be a boolean",
                            .err_type = "invalid_request_error",
                            .param = "stream_options",
                        } },
                    }
                }
            },
            else => return .{ .err = .{
                .status = .bad_request,
                .message = "'stream_options' must be an object",
                .err_type = "invalid_request_error",
                .param = "stream_options",
            } },
        }
    }

    // echo
    if (root.get("echo")) |v| {
        switch (v) {
            .bool => |b| out.echo = b,
            .null => {},
            else => return .{ .err = .{
                .status = .bad_request,
                .message = "'echo' must be a boolean",
                .err_type = "invalid_request_error",
                .param = "echo",
            } },
        }
    }

    // max_tokens
    if (root.get("max_tokens")) |v| {
        if (v != .null) {
            const mt = parseU32(v) orelse return .{ .err = .{
                .status = .bad_request,
                .message = "'max_tokens' must be a positive integer",
                .err_type = "invalid_request_error",
                .param = "max_tokens",
            } };
            if (mt == 0) {
                return .{ .err = .{
                    .status = .bad_request,
                    .message = "'max_tokens' must be >= 1",
                    .err_type = "invalid_request_error",
                    .param = "max_tokens",
                } };
            }
            out.max_tokens = mt;
        }
    }

    // temperature
    if (root.get("temperature")) |v| {
        if (v != .null) {
            const t = parseF32(v) orelse return .{ .err = .{
                .status = .bad_request,
                .message = "'temperature' must be a finite number >= 0",
                .err_type = "invalid_request_error",
                .param = "temperature",
            } };
            if (t < 0.0) {
                return .{ .err = .{
                    .status = .bad_request,
                    .message = "'temperature' must be >= 0",
                    .err_type = "invalid_request_error",
                    .param = "temperature",
                } };
            }
            out.temperature = t;
        }
    }

    // top_p
    if (root.get("top_p")) |v| {
        if (v != .null) {
            const tp = parseF32(v) orelse return .{ .err = .{
                .status = .bad_request,
                .message = "'top_p' must be a finite number in (0, 1]",
                .err_type = "invalid_request_error",
                .param = "top_p",
            } };
            if (tp <= 0.0 or tp > 1.0) {
                return .{ .err = .{
                    .status = .bad_request,
                    .message = "'top_p' must be in (0, 1]",
                    .err_type = "invalid_request_error",
                    .param = "top_p",
                } };
            }
            out.top_p = tp;
        }
    }

    // top_k
    if (root.get("top_k")) |v| {
        if (v != .null) {
            const tk = parseU32(v) orelse return .{ .err = .{
                .status = .bad_request,
                .message = "'top_k' must be a non-negative integer",
                .err_type = "invalid_request_error",
                .param = "top_k",
            } };
            const max_tk: u32 = if (vocab_size > 0) vocab_size else MAX_TOP_K_FALLBACK;
            if (tk > max_tk) {
                return .{ .err = .{
                    .status = .bad_request,
                    .message = "'top_k' exceeds maximum allowed value",
                    .err_type = "invalid_request_error",
                    .param = "top_k",
                } };
            }
            out.top_k = tk;
        }
    }

    // min_p
    if (root.get("min_p")) |v| {
        if (v != .null) {
            const mp = parseF32(v) orelse return .{ .err = .{
                .status = .bad_request,
                .message = "'min_p' must be a finite number in [0, 1]",
                .err_type = "invalid_request_error",
                .param = "min_p",
            } };
            if (mp < 0.0 or mp > 1.0) {
                return .{ .err = .{
                    .status = .bad_request,
                    .message = "'min_p' must be in [0, 1]",
                    .err_type = "invalid_request_error",
                    .param = "min_p",
                } };
            }
            out.min_p = mp;
        }
    }

    // seed
    if (root.get("seed")) |v| {
        if (v != .null) {
            out.seed = parseSeedU64(v) orelse return .{ .err = .{
                .status = .bad_request,
                .message = "'seed' must be an integer",
                .err_type = "invalid_request_error",
                .param = "seed",
            } };
        }
    }

    // penalties
    if (root.get("presence_penalty")) |v| {
        if (v != .null) {
            const p = parseF32(v) orelse return .{ .err = .{
                .status = .bad_request,
                .message = "'presence_penalty' must be a number in [-2, 2]",
                .err_type = "invalid_request_error",
                .param = "presence_penalty",
            } };
            if (p < -2.0 or p > 2.0) {
                return .{ .err = .{
                    .status = .bad_request,
                    .message = "'presence_penalty' must be in [-2, 2]",
                    .err_type = "invalid_request_error",
                    .param = "presence_penalty",
                } };
            }
            out.presence_penalty = p;
        }
    }
    if (root.get("frequency_penalty")) |v| {
        if (v != .null) {
            const p = parseF32(v) orelse return .{ .err = .{
                .status = .bad_request,
                .message = "'frequency_penalty' must be a number in [-2, 2]",
                .err_type = "invalid_request_error",
                .param = "frequency_penalty",
            } };
            if (p < -2.0 or p > 2.0) {
                return .{ .err = .{
                    .status = .bad_request,
                    .message = "'frequency_penalty' must be in [-2, 2]",
                    .err_type = "invalid_request_error",
                    .param = "frequency_penalty",
                } };
            }
            out.frequency_penalty = p;
        }
    }
    if (root.get("repetition_penalty")) |v| {
        if (v != .null) {
            const p = parseF32(v) orelse return .{ .err = .{
                .status = .bad_request,
                .message = "'repetition_penalty' must be a positive number",
                .err_type = "invalid_request_error",
                .param = "repetition_penalty",
            } };
            if (p <= 0.0 or p > MAX_REPETITION_PENALTY) {
                return .{ .err = .{
                    .status = .bad_request,
                    .message = "'repetition_penalty' must be in (0, 100]",
                    .err_type = "invalid_request_error",
                    .param = "repetition_penalty",
                } };
            }
            out.repetition_penalty = p;
        }
    }

    // logprobs (0..5)
    if (root.get("logprobs")) |v| {
        if (v != .null) {
            const lp = parseU32(v) orelse return .{ .err = .{
                .status = .bad_request,
                .message = "'logprobs' must be an integer in [0, 5]",
                .err_type = "invalid_request_error",
                .param = "logprobs",
            } };
            if (lp > MAX_COMPLETION_LOGPROBS) {
                return .{ .err = .{
                    .status = .bad_request,
                    .message = "'logprobs' must be <= 5",
                    .err_type = "invalid_request_error",
                    .param = "logprobs",
                } };
            }
            out.logprobs = @intCast(lp);
        }
    }

    // stop (string or array of up to 4 non-empty strings)
    if (root.get("stop")) |v| {
        switch (v) {
            .null => {},
            .string => |s| {
                if (s.len == 0) {
                    return .{ .err = .{
                        .status = .bad_request,
                        .message = "'stop' sequence must not be empty",
                        .err_type = "invalid_request_error",
                        .param = "stop",
                    } };
                }
                const arr = try arena.alloc([]const u8, 1);
                arr[0] = s;
                out.stops = arr;
            },
            .array => |arr| {
                if (arr.items.len > MAX_STOP_SEQUENCES) {
                    return .{ .err = .{
                        .status = .bad_request,
                        .message = "'stop' supports at most 4 sequences",
                        .err_type = "invalid_request_error",
                        .param = "stop",
                    } };
                }
                const stops = try arena.alloc([]const u8, arr.items.len);
                for (arr.items, 0..) |item, i| {
                    switch (item) {
                        .string => |s| {
                            if (s.len == 0) {
                                return .{ .err = .{
                                    .status = .bad_request,
                                    .message = "'stop' sequence must not be empty",
                                    .err_type = "invalid_request_error",
                                    .param = "stop",
                                } };
                            }
                            stops[i] = s;
                        },
                        else => return .{ .err = .{
                            .status = .bad_request,
                            .message = "'stop' array elements must be strings",
                            .err_type = "invalid_request_error",
                            .param = "stop",
                        } },
                    }
                }
                out.stops = stops;
            },
            else => return .{ .err = .{
                .status = .bad_request,
                .message = "'stop' must be a string or array of strings",
                .err_type = "invalid_request_error",
                .param = "stop",
            } },
        }
    }

    // logit_bias (object mapping token-id string -> bias in [-100, 100])
    if (root.get("logit_bias")) |v| {
        switch (v) {
            .null => {},
            .object => |obj| {
                if (obj.count() > 0 and vocab_size == 0) {
                    return .{ .err = .{
                        .status = .bad_request,
                        .message = "'logit_bias' cannot be validated when model vocab_size is 0",
                        .err_type = "invalid_request_error",
                        .param = "logit_bias",
                    } };
                }
                var biases: std.ArrayList(qe.Bias) = .empty;
                var it = obj.iterator();
                while (it.next()) |entry| {
                    const tok_id = std.fmt.parseInt(u32, entry.key_ptr.*, 10) catch {
                        return .{ .err = .{
                            .status = .bad_request,
                            .message = "'logit_bias' keys must be non-negative integer token IDs",
                            .err_type = "invalid_request_error",
                            .param = "logit_bias",
                        } };
                    };
                    if (tok_id >= vocab_size) {
                        return .{ .err = .{
                            .status = .bad_request,
                            .message = "'logit_bias' token ID exceeds model vocab_size",
                            .err_type = "invalid_request_error",
                            .param = "logit_bias",
                        } };
                    }
                    const bias = parseF32(entry.value_ptr.*) orelse return .{ .err = .{
                        .status = .bad_request,
                        .message = "'logit_bias' values must be finite numbers in [-100, 100]",
                        .err_type = "invalid_request_error",
                        .param = "logit_bias",
                    } };
                    if (bias < -100.0 or bias > 100.0) {
                        return .{ .err = .{
                            .status = .bad_request,
                            .message = "'logit_bias' values must be in [-100, 100]",
                            .err_type = "invalid_request_error",
                            .param = "logit_bias",
                        } };
                    }
                    try biases.append(arena, .{ .token = tok_id, .bias = bias });
                }
                out.logit_bias = biases.items;
            },
            else => return .{ .err = .{
                .status = .bad_request,
                .message = "'logit_bias' must be an object",
                .err_type = "invalid_request_error",
                .param = "logit_bias",
            } },
        }
    }

    return .{ .ok = out };
}

pub fn mapVerdictError(verdict: qe.Verdict) ErrorResponse {
    const why = qe.items(u8, verdict.why);
    const msg = if (why.len > 0) why else switch (verdict.code) {
        .ok => "ok",
        .unsupported => "unsupported capability or option",
        .too_large => "request exceeds model context window",
        .busy => "engine queue is full; retry later",
        .failed => "engine execution failed",
    };
    return switch (verdict.code) {
        .ok => .{ .status = .ok, .message = msg, .err_type = "ok" },
        .unsupported => .{ .status = .bad_request, .message = msg, .err_type = "invalid_request_error", .code = "unsupported_capability" },
        .too_large => .{ .status = .bad_request, .message = msg, .err_type = "invalid_request_error", .code = "context_length_exceeded" },
        .busy => .{ .status = .too_many_requests, .message = msg, .err_type = "rate_limit_error", .code = "engine_busy" },
        .failed => .{ .status = .internal_server_error, .message = msg, .err_type = "server_error", .code = "engine_failed" },
    };
}

fn finishReasonToString(reason: qe.Reason, stopped_by_sequence: bool, overflowed: bool) []const u8 {
    if (stopped_by_sequence) return qst.FinishReason.stop.toOpenAiString().?;
    if (overflowed) return qst.FinishReason.error_.toOpenAiString().?;
    const mapped: qst.FinishReason = switch (reason) {
        .stop => .stop,
        .length => .length,
        .cancelled => .cancelled,
        .failed => .error_,
    };
    return mapped.toOpenAiString().?;
}

fn writeCompletionLogprobsJson(
    w: *std.Io.Writer,
    tok: *const tokenizer.Tokenizer,
    snaps: []const stream_bridge.LogprobSnapshot,
    offsets: []const usize,
) !void {
    try w.writeAll("{\"tokens\":[");
    for (snaps, 0..) |s, i| {
        if (i > 0) try w.writeByte(',');
        const piece = tok.tokenBytes(s.token) orelse "";
        try std.json.Stringify.encodeJsonString(piece, .{}, w);
    }
    try w.writeAll("],\"token_logprobs\":[");
    for (snaps, 0..) |s, i| {
        if (i > 0) try w.writeByte(',');
        try w.print("{d}", .{s.logprob});
    }
    try w.writeAll("],\"top_logprobs\":[");
    for (snaps, 0..) |s, i| {
        if (i > 0) try w.writeByte(',');
        try w.writeByte('{');
        for (0..s.top_count) |j| {
            if (j > 0) try w.writeByte(',');
            const piece = tok.tokenBytes(s.top[j].token) orelse "";
            try std.json.Stringify.encodeJsonString(piece, .{}, w);
            try w.print(":{d}", .{s.top[j].logprob});
        }
        try w.writeByte('}');
    }
    try w.writeAll("],\"text_offset\":[");
    for (offsets, 0..) |off, i| {
        if (i > 0) try w.writeByte(',');
        try w.print("{d}", .{off});
    }
    try w.writeAll("]}");
}

fn writeCompletionSseChunk(
    bw: *std.http.BodyWriter,
    tok: *const tokenizer.Tokenizer,
    id: []const u8,
    created: i64,
    model: []const u8,
    text: []const u8,
    logprob: ?stream_bridge.LogprobSnapshot,
    text_offset: usize,
    finish_reason: ?[]const u8,
) !void {
    const w = &bw.writer;
    try w.writeAll("data: {\"id\":");
    try std.json.Stringify.encodeJsonString(id, .{}, w);
    try w.print(",\"object\":\"text_completion\",\"created\":{d},\"model\":", .{created});
    try std.json.Stringify.encodeJsonString(model, .{}, w);
    try w.writeAll(",\"choices\":[{\"text\":");
    try std.json.Stringify.encodeJsonString(text, .{}, w);
    try w.writeAll(",\"index\":0,\"logprobs\":");
    if (logprob) |lp| {
        const snaps = [_]stream_bridge.LogprobSnapshot{lp};
        const offs = [_]usize{text_offset};
        try writeCompletionLogprobsJson(w, tok, &snaps, &offs);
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

fn writeCompletionUsageSseChunk(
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
    try w.print(",\"object\":\"text_completion\",\"created\":{d},\"model\":", .{created});
    try std.json.Stringify.encodeJsonString(model, .{}, w);
    try w.print(
        ",\"choices\":[],\"usage\":{{\"prompt_tokens\":{d},\"completion_tokens\":{d},\"total_tokens\":{d}}}}}\n\n",
        .{ prompt_tokens, completion_tokens, prompt_tokens + completion_tokens },
    );
    try bw.writer.flush();
    try bw.flush();
}

/// Handle `POST /v1/completions` end-to-end for one HTTP request.
pub fn handleCompletions(
    req: *std.http.Server.Request,
    io: std.Io,
    arena: Allocator,
    gpa: Allocator,
    host: *engine_host.EngineHost,
    tok: *const tokenizer.Tokenizer,
    body: []const u8,
    tracker: ?InflightTracker,
) void {
    const parsed_res = parseCompletionRequest(arena, body, host.servedModelName(), host.info.vocab_size) catch {
        respondError(req, arena, .{
            .status = .internal_server_error,
            .message = "out of memory parsing request",
            .err_type = "server_error",
        });
        return;
    };
    const comp_req = switch (parsed_res) {
        .ok => |r| r,
        .err => |e| {
            respondError(req, arena, e);
            return;
        },
    };

    // Tokenize raw completion prompt without special-token parsing (specials=false).
    const prompt_tokens = tok.encodeAlloc(arena, comp_req.prompt, false) catch |err| {
        switch (err) {
            error.TokenizerOverflow, error.PieceTooLong => respondError(req, arena, .{
                .status = .bad_request,
                .message = "prompt exceeds maximum token length",
                .err_type = "invalid_request_error",
                .param = "prompt",
                .code = "context_length_exceeded",
            }),
            error.TokenizerUnavailable, error.UnknownToken => respondError(req, arena, .{
                .status = .bad_request,
                .message = "failed to tokenize prompt with active tokenizer",
                .err_type = "invalid_request_error",
                .code = "tokenizer_error",
            }),
            else => respondError(req, arena, .{
                .status = .internal_server_error,
                .message = "tokenization failed",
                .err_type = "server_error",
            }),
        }
        return;
    };

    if (prompt_tokens.len == 0) {
        respondError(req, arena, .{
            .status = .bad_request,
            .message = "prompt tokenized to zero tokens",
            .err_type = "invalid_request_error",
            .param = "prompt",
        });
        return;
    }

    const ctx_win = host.info.context_window;
    const prompt_len_u32: u32 = std.math.cast(u32, prompt_tokens.len) orelse {
        respondError(req, arena, .{
            .status = .bad_request,
            .message = "prompt exceeds maximum token length",
            .err_type = "invalid_request_error",
            .param = "prompt",
            .code = "context_length_exceeded",
        });
        return;
    };

    const max_tokens: u32 = blk: {
        if (ctx_win > 0) {
            if (prompt_len_u32 >= ctx_win) {
                respondError(req, arena, .{
                    .status = .bad_request,
                    .message = "prompt exceeds model context window",
                    .err_type = "invalid_request_error",
                    .param = "prompt",
                    .code = "context_length_exceeded",
                });
                return;
            }
            const remaining = ctx_win - prompt_len_u32;
            if (comp_req.max_tokens) |mt| {
                if (mt > remaining) {
                    respondError(req, arena, .{
                        .status = .bad_request,
                        .message = "prompt_tokens + max_tokens exceeds model context window",
                        .err_type = "invalid_request_error",
                        .param = "max_tokens",
                        .code = "context_length_exceeded",
                    });
                    return;
                }
                break :blk mt;
            }
            break :blk remaining;
        } else {
            const mt = comp_req.max_tokens orelse 256;
            if (mt > MAX_UNBOUNDED_TOKENS) {
                respondError(req, arena, .{
                    .status = .bad_request,
                    .message = "'max_tokens' exceeds server maximum when context window is unreported",
                    .err_type = "invalid_request_error",
                    .param = "max_tokens",
                    .code = "context_length_exceeded",
                });
                return;
            }
            break :blk mt;
        }
    };

    const qe_req: qe.Request = .{
        .prompt = qe.span(u32, prompt_tokens),
        .max_tokens = max_tokens,
        .sampling = .{
            .temperature = comp_req.temperature,
            .top_p = comp_req.top_p,
            .top_k = comp_req.top_k,
            .min_p = comp_req.min_p,
            .seed = comp_req.seed orelse 0,
            .seeded = comp_req.seed != null,
            .repeat_penalty = comp_req.repetition_penalty,
            .frequency_penalty = comp_req.frequency_penalty,
            .presence_penalty = comp_req.presence_penalty,
            .logit_bias = qe.span(qe.Bias, comp_req.logit_bias),
        },
        .eos = host.info.eos,
        .logprobs = comp_req.logprobs,
    };

    // Capability gate before submitting to engine.
    if (qe.refusal(host.info.caps, qe.needs(&qe_req))) |cap_verdict| {
        respondError(req, arena, mapVerdictError(cap_verdict));
        return;
    }

    var lp_ring_opt: ?*stream_bridge.SpscLogprobRing(stream_bridge.RING_CAPACITY) = null;
    if (comp_req.logprobs > 0) {
        lp_ring_opt = gpa.create(stream_bridge.SpscLogprobRing(stream_bridge.RING_CAPACITY)) catch {
            respondError(req, arena, .{
                .status = .internal_server_error,
                .message = "out of memory allocating logprob ring",
                .err_type = "server_error",
            });
            return;
        };
        lp_ring_opt.?.* = .{};
    }
    defer if (lp_ring_opt) |r| gpa.destroy(r);

    // Allocate bridge on heap so its address is stable as Sink.ctx until `waitFinished()`.
    const bridge = gpa.create(stream_bridge.RequestBridge) catch {
        respondError(req, arena, .{
            .status = .internal_server_error,
            .message = "out of memory allocating request bridge",
            .err_type = "server_error",
        });
        return;
    };
    bridge.* = stream_bridge.RequestBridge.init(io, lp_ring_opt);

    const req_id = host.allocRequestId();
    if (tracker) |t| {
        t.register(req_id, bridge) catch {
            gpa.destroy(bridge);
            respondError(req, arena, .{
                .status = .internal_server_error,
                .message = "out of memory registering request",
                .err_type = "server_error",
            });
            return;
        };
    }

    const submit_verdict = host.submit(req_id, &qe_req, bridge.sink());
    if (!submit_verdict.isOk()) {
        if (tracker) |t| t.unregister(req_id);
        gpa.destroy(bridge);
        respondError(req, arena, mapVerdictError(submit_verdict));
        return;
    }

    // From this point on, `submit` succeeded: the engine holds `bridge` as `Sink.ctx` until
    // `finished` is delivered. Always drain `waitFinished()` before destroying `bridge`.
    defer {
        bridge.requestCancel();
        host.cancel(req_id);
        _ = bridge.waitFinished();
        if (tracker) |t| t.unregister(req_id);
        gpa.destroy(bridge);
    }

    var utf8_buf = qst.Utf8StreamBuffer.init(arena);
    var stop_matcher = qst.StopSequenceMatcher.init(arena, comp_req.stops) catch {
        respondError(req, arena, .{
            .status = .internal_server_error,
            .message = "out of memory initializing stop matcher",
            .err_type = "server_error",
        });
        return;
    };

    var id_buf: [32]u8 = undefined;
    const cmpl_id = std.fmt.bufPrint(&id_buf, "cmpl-{d}", .{req_id}) catch "cmpl-0";
    const created: i64 = @intCast(@divTrunc(std.Io.Clock.real.now(io).nanoseconds, std.time.ns_per_s));

    if (comp_req.stream) {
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

        var emitted_bytes: usize = 0;
        if (comp_req.echo) {
            writeCompletionSseChunk(&bw, tok, cmpl_id, created, comp_req.model, comp_req.prompt, null, 0, null) catch return;
            emitted_bytes += comp_req.prompt.len;
        }

        var completion_tokens: u32 = 0;
        var stopped_by_seq = false;
        var terminal: stream_bridge.TerminalState = .{};

        while (true) {
            switch (bridge.next()) {
                .token => |tok_ev| {
                    completion_tokens += 1;
                    const raw = tok.tokenBytes(tok_ev.ev.token_id) orelse "";
                    if (raw.len == 0) {
                        if (tok_ev.logprob) |lp| {
                            writeCompletionSseChunk(&bw, tok, cmpl_id, created, comp_req.model, "", lp, emitted_bytes, null) catch return;
                        }
                        continue;
                    }

                    const valid_utf8 = utf8_buf.push(raw) catch return;
                    if (valid_utf8.len == 0) {
                        if (tok_ev.logprob) |lp| {
                            writeCompletionSseChunk(&bw, tok, cmpl_id, created, comp_req.model, "", lp, emitted_bytes, null) catch return;
                        }
                        continue;
                    }

                    var chk = stop_matcher.checkAndHold(valid_utf8) catch return;
                    defer chk.deinit();

                    if (chk.emit.len > 0 or tok_ev.logprob != null) {
                        writeCompletionSseChunk(&bw, tok, cmpl_id, created, comp_req.model, chk.emit, tok_ev.logprob, emitted_bytes, null) catch return;
                        emitted_bytes += chk.emit.len;
                    }
                    if (chk.matched_stop != null) {
                        stopped_by_seq = true;
                        bridge.requestCancel();
                        host.cancel(req_id);
                        terminal = bridge.waitFinished();
                        break;
                    }
                },
                .finished => |term| {
                    terminal = term;
                    break;
                },
            }
        }

        if (!stopped_by_seq and !terminal.overflowed) {
            const rem_utf8 = utf8_buf.flushRemainder() catch return;
            if (rem_utf8.len > 0) {
                var chk = stop_matcher.checkAndHold(rem_utf8) catch return;
                defer chk.deinit();
                if (chk.emit.len > 0) {
                    writeCompletionSseChunk(&bw, tok, cmpl_id, created, comp_req.model, chk.emit, null, emitted_bytes, null) catch return;
                    emitted_bytes += chk.emit.len;
                }
                if (chk.matched_stop != null) stopped_by_seq = true;
            }
            if (!stopped_by_seq) {
                const rem_stop = stop_matcher.flush() catch return;
                if (rem_stop.len > 0) {
                    writeCompletionSseChunk(&bw, tok, cmpl_id, created, comp_req.model, rem_stop, null, emitted_bytes, null) catch return;
                    emitted_bytes += rem_stop.len;
                }
            }
        }

        const fr = finishReasonToString(terminal.reason, stopped_by_seq, terminal.overflowed);
        writeCompletionSseChunk(&bw, tok, cmpl_id, created, comp_req.model, "", null, emitted_bytes, fr) catch return;

        if (comp_req.include_usage) {
            const pt = if (terminal.prompt_tokens > 0) terminal.prompt_tokens else prompt_len_u32;
            writeCompletionUsageSseChunk(&bw, cmpl_id, created, comp_req.model, pt, completion_tokens) catch return;
        }

        bw.writer.writeAll("data: [DONE]\n\n") catch return;
        bw.end() catch return;
        return;
    }

    // Non-streaming JSON response
    var out_text: std.ArrayList(u8) = .empty;
    if (comp_req.echo) {
        out_text.appendSlice(arena, comp_req.prompt) catch {
            respondError(req, arena, .{ .status = .internal_server_error, .message = "out of memory", .err_type = "server_error" });
            return;
        };
    }

    var lp_snaps: std.ArrayList(stream_bridge.LogprobSnapshot) = .empty;
    var lp_offsets: std.ArrayList(usize) = .empty;
    var completion_tokens: u32 = 0;
    var stopped_by_seq = false;
    var terminal: stream_bridge.TerminalState = .{};

    while (true) {
        switch (bridge.next()) {
            .token => |tok_ev| {
                completion_tokens += 1;
                if (tok_ev.logprob) |lp| {
                    lp_offsets.append(arena, out_text.items.len) catch {
                        respondError(req, arena, .{ .status = .internal_server_error, .message = "out of memory", .err_type = "server_error" });
                        return;
                    };
                    lp_snaps.append(arena, lp) catch {
                        respondError(req, arena, .{ .status = .internal_server_error, .message = "out of memory", .err_type = "server_error" });
                        return;
                    };
                }
                const raw = tok.tokenBytes(tok_ev.ev.token_id) orelse "";
                if (raw.len == 0) continue;

                const valid_utf8 = utf8_buf.push(raw) catch {
                    respondError(req, arena, .{ .status = .internal_server_error, .message = "out of memory", .err_type = "server_error" });
                    return;
                };
                if (valid_utf8.len == 0) continue;

                var chk = stop_matcher.checkAndHold(valid_utf8) catch {
                    respondError(req, arena, .{ .status = .internal_server_error, .message = "out of memory", .err_type = "server_error" });
                    return;
                };
                defer chk.deinit();

                if (chk.emit.len > 0) {
                    out_text.appendSlice(arena, chk.emit) catch {
                        respondError(req, arena, .{ .status = .internal_server_error, .message = "out of memory", .err_type = "server_error" });
                        return;
                    };
                }
                if (chk.matched_stop != null) {
                    stopped_by_seq = true;
                    bridge.requestCancel();
                    host.cancel(req_id);
                    terminal = bridge.waitFinished();
                    break;
                }
            },
            .finished => |term| {
                terminal = term;
                break;
            },
        }
    }

    if (terminal.overflowed and !stopped_by_seq) {
        respondError(req, arena, .{
            .status = .internal_server_error,
            .message = "output stream buffer overflowed",
            .err_type = "server_error",
            .code = "stream_overflow",
        });
        return;
    }

    if (terminal.reason == .failed and !stopped_by_seq) {
        respondError(req, arena, mapVerdictError(terminal.verdict));
        return;
    }

    if (!stopped_by_seq) {
        const rem_utf8 = utf8_buf.flushRemainder() catch {
            respondError(req, arena, .{ .status = .internal_server_error, .message = "out of memory", .err_type = "server_error" });
            return;
        };
        if (rem_utf8.len > 0) {
            var chk = stop_matcher.checkAndHold(rem_utf8) catch {
                respondError(req, arena, .{ .status = .internal_server_error, .message = "out of memory", .err_type = "server_error" });
                return;
            };
            defer chk.deinit();
            if (chk.emit.len > 0) {
                out_text.appendSlice(arena, chk.emit) catch {
                    respondError(req, arena, .{ .status = .internal_server_error, .message = "out of memory", .err_type = "server_error" });
                    return;
                };
            }
            if (chk.matched_stop != null) stopped_by_seq = true;
        }
        if (!stopped_by_seq) {
            const rem_stop = stop_matcher.flush() catch {
                respondError(req, arena, .{ .status = .internal_server_error, .message = "out of memory", .err_type = "server_error" });
                return;
            };
            if (rem_stop.len > 0) {
                out_text.appendSlice(arena, rem_stop) catch {
                    respondError(req, arena, .{ .status = .internal_server_error, .message = "out of memory", .err_type = "server_error" });
                    return;
                };
            }
        }
    }

    const pt = if (terminal.prompt_tokens > 0) terminal.prompt_tokens else prompt_len_u32;
    const fr = finishReasonToString(terminal.reason, stopped_by_seq, terminal.overflowed);

    var aw: std.Io.Writer.Allocating = .init(arena);
    const w = &aw.writer;
    const json_ok = blk: {
        w.writeAll("{\"id\":") catch break :blk false;
        std.json.Stringify.encodeJsonString(cmpl_id, .{}, w) catch break :blk false;
        w.print(",\"object\":\"text_completion\",\"created\":{d},\"model\":", .{created}) catch break :blk false;
        std.json.Stringify.encodeJsonString(comp_req.model, .{}, w) catch break :blk false;
        w.writeAll(",\"choices\":[{\"text\":") catch break :blk false;
        std.json.Stringify.encodeJsonString(out_text.items, .{}, w) catch break :blk false;
        w.writeAll(",\"index\":0,\"logprobs\":") catch break :blk false;
        if (comp_req.logprobs > 0) {
            writeCompletionLogprobsJson(w, tok, lp_snaps.items, lp_offsets.items) catch break :blk false;
        } else {
            w.writeAll("null") catch break :blk false;
        }
        w.writeAll(",\"finish_reason\":") catch break :blk false;
        std.json.Stringify.encodeJsonString(fr, .{}, w) catch break :blk false;
        w.print(
            "}}],\"usage\":{{\"prompt_tokens\":{d},\"completion_tokens\":{d},\"total_tokens\":{d}}}}}\n",
            .{ pt, completion_tokens, pt + completion_tokens },
        ) catch break :blk false;
        break :blk true;
    };
    if (!json_ok) {
        respondError(req, arena, .{ .status = .internal_server_error, .message = "out of memory formatting response", .err_type = "server_error" });
        return;
    }

    const payload = aw.toOwnedSlice() catch {
        respondError(req, arena, .{ .status = .internal_server_error, .message = "out of memory formatting response", .err_type = "server_error" });
        return;
    };
    respondJson(req, .ok, payload) catch {};
}
