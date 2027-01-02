//! OpenAI-compatible HTTP request/response handling for `quickserve`.
//!
//! Single owner of:
//! - OpenAI error envelopes, JSON response helpers, and `/v1/models` formatters
//! - Shared OpenAI parameter validation (`model`, `n`, `stream`/`stream_options`,
//!   `max_tokens`, sampling parameters, `stop`, `logit_bias`, context-window bounds)
//! - Single-owner `ActiveGeneration` submit/cancel/drain lifecycle and non-streaming / SSE
//!   token drain loops (using `tokenizer.Tokenizer` for token byte decoding)
//! - `POST /v1/completions` handler

const std = @import("std");
const qsyaml = @import("qsyaml");
const fsopen = @import("fsopen");
const qe = @import("quickengine");
const quicktok = @import("quicktok");
const engine_host = @import("engine_host.zig");
const stream_bridge = @import("stream_bridge.zig");
const diag = @import("diag.zig");
const request_memory = @import("request_memory.zig");
const tokenizer = @import("tokenizer.zig");
const reasoning_mod = @import("reasoning.zig");
const Connection = @import("connection.zig").Connection;

const Allocator = std.mem.Allocator;

pub const MAX_STOP_SEQUENCES: usize = 4;
pub const MAX_COMPLETION_LOGPROBS: u8 = 5;
pub const MAX_UNBOUNDED_TOKENS: u32 = 1_048_576;
pub const MAX_TOP_K_FALLBACK: u32 = 1_000_000;
pub const MAX_REPETITION_PENALTY: f32 = 100.0;
pub const MAX_GEN_CONFIG_BYTES: usize = 256 * 1024;

pub const ErrorResponse = struct {
    status: std.http.Status,
    message: []const u8,
    err_type: []const u8,
    param: ?[]const u8 = null,
    code: ?[]const u8 = null,
};

pub const StreamOptions = struct {
    stream: bool = false,
    include_usage: bool = false,
};

pub const GenConfigError = error{
    InvalidJson,
    InvalidValue,
};

pub const SamplingParams = struct {
    defaults: qe.Sampling = .{},
    seed: ?u64 = null,
    stops: []const []const u8 = &.{},
    logit_bias: []const qe.Bias = &.{},
};

pub const CompletionPrompt = union(enum) {
    text: []const u8,
    tokens: []const u32,
};

pub const CompletionRequest = struct {
    model: []const u8,
    prompt: CompletionPrompt,
    stream: bool = false,
    include_usage: bool = false,
    echo: bool = false,
    max_tokens: ?u32 = null,
    logprobs: u8 = 0,
    sampling: SamplingParams = .{},
};

pub const InflightTracker = struct {
    pub const RegisterError = Allocator.Error || error{ServerShuttingDown};

    ctx: *anyopaque,
    register_fn: *const fn (ctx: *anyopaque, req_id: u64) RegisterError!void,
    confirm_submitted_fn: ?*const fn (ctx: *anyopaque, req_id: u64) void = null,
    unregister_fn: *const fn (ctx: *anyopaque, req_id: u64) void,
    client: ?*Connection = null,

    pub fn register(self: InflightTracker, req_id: u64) RegisterError!void {
        return self.register_fn(self.ctx, req_id);
    }

    pub fn confirmSubmitted(self: InflightTracker, req_id: u64) void {
        if (self.confirm_submitted_fn) |f| {
            f(self.ctx, req_id);
        }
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
    // Close the connection on error responses and clear any pending Expect header so
    // `std.http.Server` never emits `100 Continue` or calls `discardBody` on unread bodies.
    req.head.expect = null;
    req.head.keep_alive = false;
    const headers_plain = [_]std.http.Header{
        .{ .name = "content-type", .value = "application/json" },
    };
    const headers_retry = [_]std.http.Header{
        .{ .name = "content-type", .value = "application/json" },
        .{ .name = "retry-after", .value = "1" },
    };
    req.respond(body, .{
        .status = err.status,
        .keep_alive = false,
        .extra_headers = if (err.status == .too_many_requests) &headers_retry else &headers_plain,
    }) catch {};
}

pub fn respondJson(req: *std.http.Server.Request, status: std.http.Status, body: []const u8) !void {
    req.respond(body, .{
        .status = status,
        .extra_headers = &.{
            .{ .name = "content-type", .value = "application/json" },
        },
    }) catch |err| {
        req.head.keep_alive = false;
        return err;
    };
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

// ── Shared JSON Primitive & OpenAI Parameter Parsers (Single Owner) ─────────

pub fn parseF32(val: std.json.Value) ?f32 {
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

pub fn parseU32(val: std.json.Value) ?u32 {
    return switch (val) {
        .integer => |v| if (v >= 0 and v <= std.math.maxInt(u32)) @intCast(v) else null,
        else => null,
    };
}

pub fn parseSeedU64(val: std.json.Value) ?u64 {
    return switch (val) {
        .integer => |v| if (v >= 0) @intCast(v) else null,
        .number_string => |s| std.fmt.parseInt(u64, s, 10) catch null,
        else => null,
    };
}

pub const ParseRootResult = union(enum) {
    ok: std.json.ObjectMap,
    err: ErrorResponse,
};

/// Maps an allocation failure during request read/parse/render/media preparation to HTTP 413
/// (per-request memory limit exceeded), HTTP 429 (process-wide request memory limit exceeded),
/// or HTTP 500 (backing allocator OOM).
pub fn oomErrorResponse(req_alloc: ?*const request_memory.RequestAllocator, fallback_msg: []const u8) ErrorResponse {
    if (req_alloc) |ra| {
        if (ra.limitHit()) |hit| {
            return switch (hit) {
                .per_request => .{
                    .status = .payload_too_large,
                    .message = "request exceeds per-request memory limit",
                    .err_type = "invalid_request_error",
                    .code = "request_memory_limit",
                },
                .total => .{
                    .status = .too_many_requests,
                    .message = "server request memory limit reached; retry later",
                    .err_type = "server_error",
                    .code = "server_busy",
                },
            };
        }
    }
    return .{
        .status = .internal_server_error,
        .message = fallback_msg,
        .err_type = "server_error",
    };
}

/// Copies stop sequences into `dst` so post-submit streaming/collection never reads from a
/// freed prepare-phase arena.
pub fn dupeStopsAlloc(dst: Allocator, stops: []const []const u8) Allocator.Error![]const []const u8 {
    if (stops.len == 0) return &.{};
    const out = try dst.alloc([]const u8, stops.len);
    for (stops, 0..) |s, i| {
        out[i] = try dst.dupe(u8, s);
    }
    return out;
}

/// Extracts exact raw JSON value slices for `known_keys` in one pass via `qsyaml.json`,
/// skipping unknown top-level keys without allocating value trees.
pub fn extractKnownRawFields(
    scratch: Allocator,
    body: []const u8,
    comptime known_keys: []const []const u8,
    out_values: *[known_keys.len]?[]const u8,
) Allocator.Error!?ErrorResponse {
    qsyaml.json.extractTopLevelRawValues(scratch, body, known_keys, out_values) catch |err| return switch (err) {
        error.NestingTooDeep => .{
            .status = .bad_request,
            .message = "JSON request body exceeds maximum nesting depth (128)",
            .err_type = "invalid_request_error",
        },
        error.NotJsonObject => .{
            .status = .bad_request,
            .message = "request body must be a JSON object",
            .err_type = "invalid_request_error",
        },
        error.OutOfMemory => return error.OutOfMemory,
        error.InvalidJson => .{
            .status = .bad_request,
            .message = "malformed JSON request body",
            .err_type = "invalid_request_error",
        },
    };
    return null;
}

/// Parses a single pre-sliced raw JSON field into `std.json.Value` inside `arena`.
pub fn parseRawFieldValue(arena: Allocator, raw: []const u8) (Allocator.Error || error{InvalidJson})!std.json.Value {
    return qsyaml.json.parseFromSliceLeaky(std.json.Value, arena, raw, .{}) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        else => return error.InvalidJson,
    };
}

pub fn parseJsonObject(arena: Allocator, body: []const u8) ParseRootResult {
    const parsed = qsyaml.json.parseFromSlice(std.json.Value, arena, body, .{}) catch |err| switch (err) {
        error.NestingTooDeep => return .{ .err = .{
            .status = .bad_request,
            .message = "JSON request body exceeds maximum nesting depth (128)",
            .err_type = "invalid_request_error",
        } },
        error.OutOfMemory => return .{ .err = .{
            .status = .internal_server_error,
            .message = "out of memory parsing request",
            .err_type = "server_error",
        } },
        else => return .{ .err = .{
            .status = .bad_request,
            .message = "malformed JSON request body",
            .err_type = "invalid_request_error",
        } },
    };
    return switch (parsed.value) {
        .object => |obj| .{ .ok = obj },
        else => .{ .err = .{
            .status = .bad_request,
            .message = "request body must be a JSON object",
            .err_type = "invalid_request_error",
        } },
    };
}

pub const ParseModelResult = union(enum) {
    ok: []const u8,
    err: ErrorResponse,
};

pub fn parseModel(root: std.json.ObjectMap, served_model: []const u8) ParseModelResult {
    const model_val = root.get("model") orelse return .{ .err = .{
        .status = .bad_request,
        .message = "missing required parameter 'model'",
        .err_type = "invalid_request_error",
        .param = "model",
    } };
    return switch (model_val) {
        .string => |s| blk: {
            if (s.len == 0) break :blk .{ .err = .{
                .status = .bad_request,
                .message = "'model' must be a non-empty string",
                .err_type = "invalid_request_error",
                .param = "model",
            } };
            if (!std.mem.eql(u8, s, served_model)) break :blk .{ .err = .{
                .status = .not_found,
                .message = "requested model is not loaded",
                .err_type = "invalid_request_error",
                .param = "model",
                .code = "model_not_found",
            } };
            break :blk .{ .ok = s };
        },
        else => .{ .err = .{
            .status = .bad_request,
            .message = "'model' must be a string",
            .err_type = "invalid_request_error",
            .param = "model",
        } },
    };
}

pub fn parseNOne(root: std.json.ObjectMap) ?ErrorResponse {
    const v = root.get("n") orelse return null;
    if (v == .null) return null;
    const n = parseU32(v) orelse return .{
        .status = .bad_request,
        .message = "'n' must be an integer equal to 1",
        .err_type = "invalid_request_error",
        .param = "n",
    };
    if (n != 1) return .{
        .status = .bad_request,
        .message = "only n=1 is supported in v1",
        .err_type = "invalid_request_error",
        .param = "n",
    };
    return null;
}

pub const ParseStreamOptionsResult = union(enum) {
    ok: StreamOptions,
    err: ErrorResponse,
};

pub fn parseStreamOptions(root: std.json.ObjectMap) ParseStreamOptionsResult {
    var out: StreamOptions = .{};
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
    return .{ .ok = out };
}

pub const ParseOptionalU32Result = union(enum) {
    ok: ?u32,
    err: ErrorResponse,
};

pub fn parsePositiveMaxTokens(root: std.json.ObjectMap, comptime field_name: []const u8) ParseOptionalU32Result {
    const v = root.get(field_name) orelse return .{ .ok = null };
    if (v == .null) return .{ .ok = null };
    const mt = parseU32(v) orelse return .{ .err = .{
        .status = .bad_request,
        .message = "'" ++ field_name ++ "' must be a positive integer",
        .err_type = "invalid_request_error",
        .param = field_name,
    } };
    if (mt == 0) return .{ .err = .{
        .status = .bad_request,
        .message = "'" ++ field_name ++ "' must be >= 1",
        .err_type = "invalid_request_error",
        .param = field_name,
    } };
    return .{ .ok = mt };
}

/// Single-owner validation for the 7 defaultable sampling fields shared by both HTTP
/// request parsing (`parseSamplingParams`) and `<model_dir>/generation_config.json`.
pub fn parseSamplingDefaultsFields(
    root: std.json.ObjectMap,
    vocab_size: u32,
    out: *qe.Sampling,
) ?ErrorResponse {
    // temperature
    if (root.get("temperature")) |v| {
        if (v != .null) {
            const t = parseF32(v) orelse return .{
                .status = .bad_request,
                .message = "'temperature' must be a finite number >= 0",
                .err_type = "invalid_request_error",
                .param = "temperature",
            };
            if (t < 0.0) return .{
                .status = .bad_request,
                .message = "'temperature' must be >= 0",
                .err_type = "invalid_request_error",
                .param = "temperature",
            };
            out.temperature = t;
        }
    }

    // top_p
    if (root.get("top_p")) |v| {
        if (v != .null) {
            const tp = parseF32(v) orelse return .{
                .status = .bad_request,
                .message = "'top_p' must be a finite number in (0, 1]",
                .err_type = "invalid_request_error",
                .param = "top_p",
            };
            if (tp <= 0.0 or tp > 1.0) return .{
                .status = .bad_request,
                .message = "'top_p' must be in (0, 1]",
                .err_type = "invalid_request_error",
                .param = "top_p",
            };
            out.top_p = tp;
        }
    }

    // top_k
    if (root.get("top_k")) |v| {
        if (v != .null) {
            const tk = parseU32(v) orelse return .{
                .status = .bad_request,
                .message = "'top_k' must be a non-negative integer",
                .err_type = "invalid_request_error",
                .param = "top_k",
            };
            const max_tk: u32 = if (vocab_size > 0) vocab_size else MAX_TOP_K_FALLBACK;
            if (tk > max_tk) return .{
                .status = .bad_request,
                .message = "'top_k' exceeds maximum allowed value",
                .err_type = "invalid_request_error",
                .param = "top_k",
            };
            out.top_k = tk;
        }
    }

    // min_p
    if (root.get("min_p")) |v| {
        if (v != .null) {
            const mp = parseF32(v) orelse return .{
                .status = .bad_request,
                .message = "'min_p' must be a finite number in [0, 1]",
                .err_type = "invalid_request_error",
                .param = "min_p",
            };
            if (mp < 0.0 or mp > 1.0) return .{
                .status = .bad_request,
                .message = "'min_p' must be in [0, 1]",
                .err_type = "invalid_request_error",
                .param = "min_p",
            };
            out.min_p = mp;
        }
    }

    // penalties
    if (root.get("presence_penalty")) |v| {
        if (v != .null) {
            const p = parseF32(v) orelse return .{
                .status = .bad_request,
                .message = "'presence_penalty' must be a number in [-2, 2]",
                .err_type = "invalid_request_error",
                .param = "presence_penalty",
            };
            if (p < -2.0 or p > 2.0) return .{
                .status = .bad_request,
                .message = "'presence_penalty' must be in [-2, 2]",
                .err_type = "invalid_request_error",
                .param = "presence_penalty",
            };
            out.presence_penalty = p;
        }
    }
    if (root.get("frequency_penalty")) |v| {
        if (v != .null) {
            const p = parseF32(v) orelse return .{
                .status = .bad_request,
                .message = "'frequency_penalty' must be a number in [-2, 2]",
                .err_type = "invalid_request_error",
                .param = "frequency_penalty",
            };
            if (p < -2.0 or p > 2.0) return .{
                .status = .bad_request,
                .message = "'frequency_penalty' must be in [-2, 2]",
                .err_type = "invalid_request_error",
                .param = "frequency_penalty",
            };
            out.frequency_penalty = p;
        }
    }
    if (root.get("repetition_penalty")) |v| {
        if (v != .null) {
            const p = parseF32(v) orelse return .{
                .status = .bad_request,
                .message = "'repetition_penalty' must be a positive number",
                .err_type = "invalid_request_error",
                .param = "repetition_penalty",
            };
            if (p <= 0.0 or p > MAX_REPETITION_PENALTY) return .{
                .status = .bad_request,
                .message = std.fmt.comptimePrint("'repetition_penalty' must be in (0, {d}]", .{@as(u32, @intFromFloat(MAX_REPETITION_PENALTY))}),
                .err_type = "invalid_request_error",
                .param = "repetition_penalty",
            };
            out.repeat_penalty = p;
        }
    }
    return null;
}

/// Check whether startup sampling defaults (`qe.Sampling`) require a capability not
/// declared by `caps` (e.g. non-neutral penalties on an engine without `Caps.penalties`).
/// The message is the one that a request with the same values gets.
pub fn checkDefaultsAgainstCaps(caps: qe.Caps, defaults: qe.Sampling) ?ErrorResponse {
    const probe_req: qe.Request = .{
        .prompt = .{},
        .max_tokens = 1,
        .sampling = defaults,
    };
    return capabilityRefusal(caps, &probe_req);
}

/// The 400 for a request that needs a capability the engine does not declare for the model. `param` names
/// the request field, and the message says to leave it out or to set its neutral value.
pub fn capabilityRefusal(caps: qe.Caps, req: *const qe.Request) ?ErrorResponse {
    const name = qe.missing(caps, qe.needs(req)) orelse return null;
    const s = req.sampling;
    const Field = struct { param: ?[]const u8, message: []const u8 };
    const field: Field = if (std.mem.eql(u8, name, "penalties"))
        (if (s.presence_penalty != 0)
            .{ .param = "presence_penalty", .message = "the loaded model does not support presence_penalty; leave it out or set it to 0" }
        else if (s.frequency_penalty != 0)
            .{ .param = "frequency_penalty", .message = "the loaded model does not support frequency_penalty; leave it out or set it to 0" }
        else
            .{ .param = "repetition_penalty", .message = "the loaded model does not support repetition_penalty; leave it out or set it to 1" })
    else if (std.mem.eql(u8, name, "logit_bias"))
        .{ .param = "logit_bias", .message = "the loaded model does not support logit_bias; leave it out or set every bias to 0" }
    else if (std.mem.eql(u8, name, "logprobs"))
        .{ .param = "logprobs", .message = "the loaded model does not support logprobs; leave it out" }
    else if (std.mem.eql(u8, name, "prompt_logprobs"))
        .{ .param = "echo", .message = "the loaded model does not support logprobs of the prompt; leave out echo or logprobs" }
    else if (std.mem.eql(u8, name, "tool_gate"))
        .{ .param = "tool_choice", .message = "the loaded model does not support a forced tool call; leave out tool_choice or set it to \"auto\"" }
    else
        .{ .param = null, .message = "the loaded model does not support a feature that this request needs" };
    return .{
        .status = .bad_request,
        .message = field.message,
        .err_type = "invalid_request_error",
        .param = field.param,
        .code = "unsupported_capability",
    };
}

pub const PartialSamplingDefaults = struct {
    temperature: ?f32 = null,
    top_p: ?f32 = null,
    top_k: ?u32 = null,
    min_p: ?f32 = null,
    presence_penalty: ?f32 = null,
    frequency_penalty: ?f32 = null,
    repetition_penalty: ?f32 = null,

    pub fn applyTo(self: PartialSamplingDefaults, out: *qe.Sampling) void {
        if (self.temperature) |v| out.temperature = v;
        if (self.top_p) |v| out.top_p = v;
        if (self.top_k) |v| out.top_k = v;
        if (self.min_p) |v| out.min_p = v;
        if (self.presence_penalty) |v| out.presence_penalty = v;
        if (self.frequency_penalty) |v| out.frequency_penalty = v;
        if (self.repetition_penalty) |v| out.repeat_penalty = v;
    }
};

/// Parse HuggingFace `generation_config.json` bytes into validated per-field `PartialSamplingDefaults`
/// (populating only fields explicitly present and non-null, plus `temperature = 0.0` when `do_sample: false`).
/// Applies the exact same bounds as HTTP request validation and fails closed on malformed JSON or invalid values.
pub fn parseGenerationConfigPartialJson(
    arena: Allocator,
    json_bytes: []const u8,
    vocab_size: u32,
    bad_param_out: ?*?[]const u8,
) (GenConfigError || Allocator.Error)!PartialSamplingDefaults {
    if (bad_param_out) |p| p.* = null;
    const parsed = qsyaml.json.parseFromSlice(std.json.Value, arena, json_bytes, .{}) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        else => return error.InvalidJson,
    };
    const root = switch (parsed.value) {
        .object => |obj| obj,
        else => return error.InvalidJson,
    };

    var validated: qe.Sampling = .{};
    if (parseSamplingDefaultsFields(root, vocab_size, &validated)) |err_resp| {
        if (bad_param_out) |p| p.* = err_resp.param;
        return error.InvalidValue;
    }

    var out: PartialSamplingDefaults = .{};
    if (root.get("temperature")) |v| if (v != .null) {
        out.temperature = validated.temperature;
    };
    if (root.get("top_p")) |v| if (v != .null) {
        out.top_p = validated.top_p;
    };
    if (root.get("top_k")) |v| if (v != .null) {
        out.top_k = validated.top_k;
    };
    if (root.get("min_p")) |v| if (v != .null) {
        out.min_p = validated.min_p;
    };
    if (root.get("presence_penalty")) |v| if (v != .null) {
        out.presence_penalty = validated.presence_penalty;
    };
    if (root.get("frequency_penalty")) |v| if (v != .null) {
        out.frequency_penalty = validated.frequency_penalty;
    };
    if (root.get("repetition_penalty")) |v| if (v != .null) {
        out.repetition_penalty = validated.repeat_penalty;
    };

    if (root.get("do_sample")) |v| {
        switch (v) {
            .bool => |b| if (!b) {
                out.temperature = 0.0;
            },
            .null => {},
            else => {
                if (bad_param_out) |p| p.* = "do_sample";
                return error.InvalidValue;
            },
        }
    }
    return out;
}

/// Parse HuggingFace `generation_config.json` bytes into validated `qe.Sampling`.
pub fn parseGenerationConfigJson(
    arena: Allocator,
    json_bytes: []const u8,
    vocab_size: u32,
    bad_param_out: ?*?[]const u8,
) (GenConfigError || Allocator.Error)!qe.Sampling {
    const partial = try parseGenerationConfigPartialJson(arena, json_bytes, vocab_size, bad_param_out);
    var out: qe.Sampling = .{};
    partial.applyTo(&out);
    return out;
}

/// Load and validate `<model_dir>/generation_config.json` into per-field `PartialSamplingDefaults`
/// via `fsopen` (`--use-generation-config`) so callers can layer `generation_config < recipe < flag`.
pub fn loadGenerationConfigPartial(
    allocator: Allocator,
    model_dir: []const u8,
    vocab_size: u32,
    bad_param_out: ?*?[]const u8,
) !PartialSamplingDefaults {
    if (bad_param_out) |p| p.* = null;
    var dir = try fsopen.openDir(allocator, fsopen.CWD, model_dir, .{
        .source = .typed,
        .max_bytes = 0,
    });
    defer dir.close();

    const raw = try fsopen.readAlloc(allocator, dir.fd, "generation_config.json", .{
        .source = .entry,
        .max_bytes = MAX_GEN_CONFIG_BYTES,
    });
    defer allocator.free(raw);

    var arena_state = std.heap.ArenaAllocator.init(allocator);
    defer arena_state.deinit();
    return parseGenerationConfigPartialJson(arena_state.allocator(), raw, vocab_size, bad_param_out);
}

/// Load and validate `<model_dir>/generation_config.json` via `fsopen` (`--use-generation-config`).
/// Follows a single-component symlink inside `model_dir` (for HuggingFace Hub snapshot caches)
/// and fails closed on a missing file, a dangling symlink, a file exceeding `MAX_GEN_CONFIG_BYTES`,
/// malformed JSON, or invalid sampling values.
pub fn loadGenerationConfig(
    allocator: Allocator,
    model_dir: []const u8,
    vocab_size: u32,
    bad_param_out: ?*?[]const u8,
) !qe.Sampling {
    const partial = try loadGenerationConfigPartial(allocator, model_dir, vocab_size, bad_param_out);
    var out: qe.Sampling = .{};
    partial.applyTo(&out);
    return out;
}

pub const ParseSamplingResult = union(enum) {
    ok: SamplingParams,
    err: ErrorResponse,
};

pub fn parseSamplingParams(
    arena: Allocator,
    root: std.json.ObjectMap,
    vocab_size: u32,
    defaults: qe.Sampling,
) Allocator.Error!ParseSamplingResult {
    var out: SamplingParams = .{ .defaults = defaults };
    if (parseSamplingDefaultsFields(root, vocab_size, &out.defaults)) |err| {
        return .{ .err = err };
    }

    // seed
    if (root.get("seed")) |v| {
        if (v != .null) {
            out.seed = parseSeedU64(v) orelse return .{ .err = .{
                .status = .bad_request,
                .message = "'seed' must be a non-negative 64-bit integer",
                .err_type = "invalid_request_error",
                .param = "seed",
            } };
        }
    }

    // stop (string or array of up to 4 non-empty strings)
    if (root.get("stop")) |v| {
        switch (v) {
            .null => {},
            .string => |s| {
                if (s.len == 0) return .{ .err = .{
                    .status = .bad_request,
                    .message = "'stop' sequence must not be empty",
                    .err_type = "invalid_request_error",
                    .param = "stop",
                } };
                const arr = try arena.alloc([]const u8, 1);
                arr[0] = s;
                out.stops = arr;
            },
            .array => |arr| {
                if (arr.items.len > MAX_STOP_SEQUENCES) return .{ .err = .{
                    .status = .bad_request,
                    .message = "'stop' supports at most 4 sequences",
                    .err_type = "invalid_request_error",
                    .param = "stop",
                } };
                const stops = try arena.alloc([]const u8, arr.items.len);
                for (arr.items, 0..) |item, i| {
                    switch (item) {
                        .string => |s| {
                            if (s.len == 0) return .{ .err = .{
                                .status = .bad_request,
                                .message = "'stop' sequence must not be empty",
                                .err_type = "invalid_request_error",
                                .param = "stop",
                            } };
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
                    const tok_id = std.fmt.parseInt(u32, entry.key_ptr.*, 10) catch return .{ .err = .{
                        .status = .bad_request,
                        .message = "'logit_bias' keys must be non-negative integer token IDs",
                        .err_type = "invalid_request_error",
                        .param = "logit_bias",
                    } };
                    if (tok_id >= vocab_size) return .{ .err = .{
                        .status = .bad_request,
                        .message = "'logit_bias' token ID exceeds model vocab_size",
                        .err_type = "invalid_request_error",
                        .param = "logit_bias",
                    } };
                    const bias = parseF32(entry.value_ptr.*) orelse return .{ .err = .{
                        .status = .bad_request,
                        .message = "'logit_bias' values must be finite numbers in [-100, 100]",
                        .err_type = "invalid_request_error",
                        .param = "logit_bias",
                    } };
                    if (bias < -100.0 or bias > 100.0) return .{ .err = .{
                        .status = .bad_request,
                        .message = "'logit_bias' values must be in [-100, 100]",
                        .err_type = "invalid_request_error",
                        .param = "logit_bias",
                    } };
                    // A bias of 0 changes nothing, so it needs no `Caps.logit_bias`.
                    if (bias != 0) try biases.append(arena, .{ .token = tok_id, .bias = bias });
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

pub const ResolveMaxTokensResult = union(enum) {
    ok: u32,
    err: ErrorResponse,
};

/// The field in which the client sent its token limit.
pub const MaxTokensField = enum { max_tokens, max_completion_tokens };

pub fn resolveMaxTokens(
    ctx_win: u32,
    prompt_len: u32,
    requested: ?u32,
    field: MaxTokensField,
    prompt_param: []const u8,
) ResolveMaxTokensResult {
    if (ctx_win > 0) {
        if (prompt_len >= ctx_win) {
            return .{ .err = .{
                .status = .bad_request,
                .message = "prompt exceeds model context window",
                .err_type = "invalid_request_error",
                .param = prompt_param,
                .code = "context_length_exceeded",
            } };
        }
        const remaining = ctx_win - prompt_len;
        if (requested) |mt| {
            if (mt > remaining) {
                return .{ .err = .{
                    .status = .bad_request,
                    .message = switch (field) {
                        inline else => |f| "prompt_tokens + " ++ @tagName(f) ++ " exceeds model context window",
                    },
                    .err_type = "invalid_request_error",
                    .param = @tagName(field),
                    .code = "context_length_exceeded",
                } };
            }
            return .{ .ok = mt };
        }
        return .{ .ok = remaining };
    }
    const mt = requested orelse 256;
    if (mt > MAX_UNBOUNDED_TOKENS) {
        return .{ .err = .{
            .status = .bad_request,
            .message = switch (field) {
                inline else => |f| "'" ++ @tagName(f) ++ "' exceeds server maximum when context window is unreported",
            },
            .err_type = "invalid_request_error",
            .param = @tagName(field),
            .code = "context_length_exceeded",
        } };
    }
    return .{ .ok = mt };
}

pub const ParseCompletionResult = union(enum) {
    ok: CompletionRequest,
    err: ErrorResponse,
};

const COMPLETION_KNOWN_KEYS = [_][]const u8{
    "model",
    "prompt",
    "n",
    "best_of",
    "suffix",
    "stream",
    "stream_options",
    "echo",
    "max_tokens",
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
};

fn parsePromptRaw(
    arena: Allocator,
    prompt_raw: []const u8,
    vocab_size: u32,
) Allocator.Error!union(enum) { ok: CompletionPrompt, err: ErrorResponse } {
    if (prompt_raw.len == 0) {
        return .{ .err = .{
            .status = .bad_request,
            .message = "malformed JSON request body",
            .err_type = "invalid_request_error",
        } };
    }
    if (prompt_raw[0] == '"') {
        const s = qsyaml.json.parseFromSliceLeaky([]const u8, arena, prompt_raw, .{}) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            else => return .{ .err = .{
                .status = .bad_request,
                .message = "malformed JSON request body",
                .err_type = "invalid_request_error",
            } },
        };
        if (s.len == 0) return .{ .err = .{
            .status = .bad_request,
            .message = "'prompt' must not be empty",
            .err_type = "invalid_request_error",
            .param = "prompt",
        } };
        return .{ .ok = .{ .text = s } };
    }
    if (prompt_raw[0] == '[') {
        if (qsyaml.json.parseU32ArrayAlloc(arena, prompt_raw)) |ids| {
            if (vocab_size > 0) {
                for (ids) |id| {
                    if (id >= vocab_size) return .{ .err = .{
                        .status = .bad_request,
                        .message = "'prompt' token id out of range for model vocabulary",
                        .err_type = "invalid_request_error",
                        .param = "prompt",
                    } };
                }
            }
            return .{ .ok = .{ .tokens = ids } };
        } else |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            error.EmptyArray => return .{ .err = .{
                .status = .bad_request,
                .message = "'prompt' must not be empty",
                .err_type = "invalid_request_error",
                .param = "prompt",
            } },
            error.BadTokenId => return .{ .err = .{
                .status = .bad_request,
                .message = "'prompt' token array elements must be non-negative integers",
                .err_type = "invalid_request_error",
                .param = "prompt",
            } },
            error.InvalidJson => return .{ .err = .{
                .status = .bad_request,
                .message = "malformed JSON request body",
                .err_type = "invalid_request_error",
            } },
            error.NotArray, error.NotIntegerArray => {
                // Fall back to Value for 1-element string arrays (e.g. `["hello"]`) or
                // non-integer array error diagnostics.
                const pv = parseRawFieldValue(arena, prompt_raw) catch |perr| switch (perr) {
                    error.OutOfMemory => return error.OutOfMemory,
                    error.InvalidJson => return .{ .err = .{
                        .status = .bad_request,
                        .message = "malformed JSON request body",
                        .err_type = "invalid_request_error",
                    } },
                };
                if (pv != .array or pv.array.items.len == 0) return .{ .err = .{
                    .status = .bad_request,
                    .message = "'prompt' must not be empty",
                    .err_type = "invalid_request_error",
                    .param = "prompt",
                } };
                switch (pv.array.items[0]) {
                    .string => |s| {
                        if (pv.array.items.len != 1) return .{ .err = .{
                            .status = .bad_request,
                            .message = "'prompt' string array must contain exactly 1 string in v1",
                            .err_type = "invalid_request_error",
                            .param = "prompt",
                        } };
                        if (s.len == 0) return .{ .err = .{
                            .status = .bad_request,
                            .message = "'prompt' must not be empty",
                            .err_type = "invalid_request_error",
                            .param = "prompt",
                        } };
                        return .{ .ok = .{ .text = s } };
                    },
                    else => return .{ .err = .{
                        .status = .bad_request,
                        .message = "'prompt' array must be a 1-element string array or non-empty token-ID array",
                        .err_type = "invalid_request_error",
                        .param = "prompt",
                    } },
                }
            },
        }
    }
    return .{ .err = .{
        .status = .bad_request,
        .message = "'prompt' must be a string, single-element string array, or token-ID array",
        .err_type = "invalid_request_error",
        .param = "prompt",
    } };
}

/// Parse and strictly validate a `POST /v1/completions` JSON payload using `arena` in one pass,
/// skipping unknown top-level fields without allocating value trees.
pub fn parseCompletionRequest(
    arena: Allocator,
    body: []const u8,
    served_model: []const u8,
    vocab_size: u32,
    defaults: qe.Sampling,
) Allocator.Error!ParseCompletionResult {
    var vals: [COMPLETION_KNOWN_KEYS.len]?[]const u8 = undefined;
    if (try extractKnownRawFields(arena, body, &COMPLETION_KNOWN_KEYS, &vals)) |e| {
        return .{ .err = e };
    }

    var root: std.json.ObjectMap = .empty;
    inline for (COMPLETION_KNOWN_KEYS, 0..) |k, idx| {
        if (comptime std.mem.eql(u8, k, "prompt")) continue;
        if (vals[idx]) |raw| {
            const v = parseRawFieldValue(arena, raw) catch |err| switch (err) {
                error.OutOfMemory => return error.OutOfMemory,
                error.InvalidJson => return .{ .err = .{
                    .status = .bad_request,
                    .message = "malformed JSON request body",
                    .err_type = "invalid_request_error",
                } },
            };
            try root.put(arena, k, v);
        }
    }

    const model = switch (parseModel(root, served_model)) {
        .ok => |m| m,
        .err => |e| return .{ .err = e },
    };

    const prompt_raw = vals[1] orelse return .{ .err = .{
        .status = .bad_request,
        .message = "missing required parameter 'prompt'",
        .err_type = "invalid_request_error",
        .param = "prompt",
    } };
    const prompt: CompletionPrompt = switch (try parsePromptRaw(arena, prompt_raw, vocab_size)) {
        .ok => |p| p,
        .err => |e| return .{ .err = e },
    };

    if (parseNOne(root)) |e| return .{ .err = e };

    // best_of (must be 1 if set)
    if (root.get("best_of")) |v| {
        if (v != .null) {
            const bo = parseU32(v) orelse return .{ .err = .{
                .status = .bad_request,
                .message = "'best_of' must be an integer equal to 1",
                .err_type = "invalid_request_error",
                .param = "best_of",
            } };
            if (bo != 1) return .{ .err = .{
                .status = .bad_request,
                .message = if (bo == 0) "'best_of' must be an integer equal to 1" else "best_of > 1 is not supported in v1",
                .err_type = "invalid_request_error",
                .param = "best_of",
            } };
        }
    }

    // suffix (unsupported in v1)
    if (root.get("suffix")) |v| {
        if (v != .null) return .{ .err = .{
            .status = .bad_request,
            .message = "'suffix' is not supported in v1",
            .err_type = "invalid_request_error",
            .param = "suffix",
        } };
    }

    const stream_opts = switch (parseStreamOptions(root)) {
        .ok => |s| s,
        .err => |e| return .{ .err = e },
    };

    var out: CompletionRequest = .{
        .model = model,
        .prompt = prompt,
        .stream = stream_opts.stream,
        .include_usage = stream_opts.include_usage,
    };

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

    out.max_tokens = switch (parsePositiveMaxTokens(root, "max_tokens")) {
        .ok => |mt| mt,
        .err => |e| return .{ .err = e },
    };

    out.sampling = switch (try parseSamplingParams(arena, root, vocab_size, defaults)) {
        .ok => |sp| sp,
        .err => |e| return .{ .err = e },
    };

    // logprobs (0..5)
    if (root.get("logprobs")) |v| {
        if (v != .null) {
            const lp = parseU32(v) orelse return .{ .err = .{
                .status = .bad_request,
                .message = std.fmt.comptimePrint("'logprobs' must be an integer in [0, {d}]", .{MAX_COMPLETION_LOGPROBS}),
                .err_type = "invalid_request_error",
                .param = "logprobs",
            } };
            if (lp > MAX_COMPLETION_LOGPROBS) return .{ .err = .{
                .status = .bad_request,
                .message = std.fmt.comptimePrint("'logprobs' must be <= {d}", .{MAX_COMPLETION_LOGPROBS}),
                .err_type = "invalid_request_error",
                .param = "logprobs",
            } };
            out.logprobs = @intCast(lp);
        }
    }

    return .{ .ok = out };
}

/// The message is a copy of the reason text in `arena`, because `verdict` is often a local of the caller.
/// Without memory for the copy it is the text of the verdict's code.
pub fn mapVerdictError(arena: Allocator, verdict: *const qe.Verdict) ErrorResponse {
    const by_code: []const u8 = switch (verdict.code) {
        .ok => "ok",
        .unsupported => "unsupported capability or option",
        .too_large => "request exceeds model context window",
        .busy => "engine queue is full; retry later",
        .failed => "engine execution failed",
    };
    const why = verdict.whySlice();
    const msg = if (why.len > 0) arena.dupe(u8, why) catch by_code else by_code;
    return switch (verdict.code) {
        .ok => .{ .status = .ok, .message = msg, .err_type = "ok" },
        .unsupported => .{ .status = .bad_request, .message = msg, .err_type = "invalid_request_error", .code = "unsupported_capability" },
        .too_large => .{ .status = .bad_request, .message = msg, .err_type = "invalid_request_error", .code = "context_length_exceeded" },
        .busy => .{ .status = .too_many_requests, .message = msg, .err_type = "rate_limit_error", .code = "engine_busy" },
        .failed => .{ .status = .internal_server_error, .message = msg, .err_type = "server_error", .code = "engine_failed" },
    };
}

pub fn finishReasonToString(reason: qe.Reason, stopped_by_sequence: bool, overflowed: bool) []const u8 {
    if (stopped_by_sequence) return qe.Reason.stop.toOpenAiString();
    if (overflowed) return qe.Reason.failed.toOpenAiString();
    return reason.toOpenAiString();
}

// ── Shared Generation Lifecycle & Drain Helpers (Single Owner) ──────────────

pub const DiagContext = struct {
    route: diag.Route = .completions,
    stream: bool = false,
    t_start_ns: i128 = 0,
    t_start_wall_ns: ?i128 = null,
    t_after_body_wall_ns: ?i128 = null,
    timing: ?diag.RequestTiming = null,
    clock: diag.Clock = diag.Clock.monotonic(),
    footprint: diag.FootprintReader = diag.FootprintReader.system(),
    sink: ?*diag.LogSink = null,
    sse_keep_alive_ms: u32 = DEFAULT_SSE_KEEP_ALIVE_MS,
};

/// Longest silence of an SSE stream. Proxies close a silent connection, nginx after 60 s by default.
pub const DEFAULT_SSE_KEEP_ALIVE_MS: u32 = 15_000;

fn finishKindFromTerminal(term: stream_bridge.TerminalState, stopped_by_seq: bool) diag.FinishKind {
    if (term.overflowed and !stopped_by_seq) return .overflow;
    if (stopped_by_seq) return .stop;
    return switch (term.reason) {
        .stop => .stop,
        .length => .length,
        .cancelled => .cancelled,
        .failed => .failed,
    };
}

/// Owns one submitted `quickengine` request's `RequestBridge`, optional logprob ring,
/// `InflightTracker` registration, and per-request diagnostic timing/counters.
/// `deinit()` always cancels, drains `waitFinished()`, emits one `qsrv: req` line,
/// unregisters, and frees in strict order so the engine never touches freed `Sink.ctx`.
pub const ActiveGeneration = struct {
    io: std.Io,
    gpa: Allocator,
    host: *engine_host.EngineHost,
    tracker: ?InflightTracker,
    req_id: u64,
    bridge: *stream_bridge.RequestBridge,
    lp_ring: ?*stream_bridge.SpscLogprobRing(stream_bridge.RING_CAPACITY),
    prompt_lp_buf: []stream_bridge.LogprobSnapshot = &.{},
    prompt_len: u32,
    diag_ctx: DiagContext = .{},
    t_after_submit_wall_ns: ?i128 = null,
    t_first_wall_ns: ?i128 = null,
    t_first_ns: ?i128 = null,
    t_last_ns: ?i128 = null,
    completion_tokens: u32 = 0,
    finish: diag.FinishKind = .disconnected,
    final_terminal: ?stream_bridge.TerminalState = null,

    pub const StartResult = union(enum) {
        ok: ActiveGeneration,
        err: ErrorResponse,
    };

    /// `arena` holds the message of an `.err` result, so it must live until the answer is written.
    pub fn start(
        io: std.Io,
        gpa: Allocator,
        arena: Allocator,
        host: *engine_host.EngineHost,
        tracker: ?InflightTracker,
        prompt_tokens: []const u32,
        max_tokens: u32,
        sampling: SamplingParams,
        req_logprobs: u8,
        diag_ctx: DiagContext,
    ) StartResult {
        return startWithToolGate(io, gpa, arena, host, tracker, prompt_tokens, max_tokens, sampling, req_logprobs, .{}, null, diag_ctx);
    }

    pub fn startWithToolGate(
        io: std.Io,
        gpa: Allocator,
        arena: Allocator,
        host: *engine_host.EngineHost,
        tracker: ?InflightTracker,
        prompt_tokens: []const u32,
        max_tokens: u32,
        sampling: SamplingParams,
        req_logprobs: u8,
        cache: qe.CacheHint,
        tool_gate: ?*const qe.ToolGate,
        diag_ctx: DiagContext,
    ) StartResult {
        return startFull(io, gpa, arena, host, tracker, prompt_tokens, max_tokens, sampling, req_logprobs, false, cache, tool_gate, &.{}, diag_ctx);
    }

    pub fn startWithToolGateAndMedia(
        io: std.Io,
        gpa: Allocator,
        arena: Allocator,
        host: *engine_host.EngineHost,
        tracker: ?InflightTracker,
        prompt_tokens: []const u32,
        max_tokens: u32,
        sampling: SamplingParams,
        req_logprobs: u8,
        cache: qe.CacheHint,
        tool_gate: ?*const qe.ToolGate,
        media: []const qe.Media,
        diag_ctx: DiagContext,
    ) StartResult {
        return startFull(io, gpa, arena, host, tracker, prompt_tokens, max_tokens, sampling, req_logprobs, false, cache, tool_gate, media, diag_ctx);
    }

    pub fn startWithCache(
        io: std.Io,
        gpa: Allocator,
        arena: Allocator,
        host: *engine_host.EngineHost,
        tracker: ?InflightTracker,
        prompt_tokens: []const u32,
        max_tokens: u32,
        sampling: SamplingParams,
        req_logprobs: u8,
        cache: qe.CacheHint,
        diag_ctx: DiagContext,
    ) StartResult {
        return startFull(io, gpa, arena, host, tracker, prompt_tokens, max_tokens, sampling, req_logprobs, false, cache, null, &.{}, diag_ctx);
    }

    pub fn startWithCacheAndPromptLogprobs(
        io: std.Io,
        gpa: Allocator,
        arena: Allocator,
        host: *engine_host.EngineHost,
        tracker: ?InflightTracker,
        prompt_tokens: []const u32,
        max_tokens: u32,
        sampling: SamplingParams,
        req_logprobs: u8,
        prompt_logprobs: bool,
        cache: qe.CacheHint,
        diag_ctx: DiagContext,
    ) StartResult {
        return startFull(io, gpa, arena, host, tracker, prompt_tokens, max_tokens, sampling, req_logprobs, prompt_logprobs, cache, null, &.{}, diag_ctx);
    }

    fn startFull(
        io: std.Io,
        gpa: Allocator,
        arena: Allocator,
        host: *engine_host.EngineHost,
        tracker: ?InflightTracker,
        prompt_tokens: []const u32,
        max_tokens: u32,
        sampling: SamplingParams,
        req_logprobs: u8,
        prompt_logprobs: bool,
        cache: qe.CacheHint,
        tool_gate: ?*const qe.ToolGate,
        media: []const qe.Media,
        diag_ctx: DiagContext,
    ) StartResult {
        const prompt_len: u32 = std.math.cast(u32, prompt_tokens.len) orelse return .{ .err = .{
            .status = .bad_request,
            .message = "prompt exceeds maximum token length",
            .err_type = "invalid_request_error",
            .code = "context_length_exceeded",
        } };

        var qe_sampling = sampling.defaults;
        qe_sampling.seed = sampling.seed orelse 0;
        qe_sampling.seeded = sampling.seed != null;
        qe_sampling.logit_bias = qe.span(qe.Bias, sampling.logit_bias);

        const qe_req: qe.Request = .{
            .prompt = qe.span(u32, prompt_tokens),
            .media = qe.span(qe.Media, media),
            .max_tokens = max_tokens,
            .sampling = qe_sampling,
            .eos = qe.span(u32, host.info.eosSlice()),
            .logprobs = req_logprobs,
            .tool_gate = tool_gate,
            .cache = cache,
            .prompt_logprobs = prompt_logprobs,
        };

        if (capabilityRefusal(host.info.caps, &qe_req)) |refused| return .{ .err = refused };

        var lp_ring_opt: ?*stream_bridge.SpscLogprobRing(stream_bridge.RING_CAPACITY) = null;
        if (req_logprobs > 0) {
            lp_ring_opt = gpa.create(stream_bridge.SpscLogprobRing(stream_bridge.RING_CAPACITY)) catch {
                return .{ .err = .{
                    .status = .internal_server_error,
                    .message = "out of memory allocating logprob ring",
                    .err_type = "server_error",
                } };
            };
            lp_ring_opt.?.* = .{};
        }

        const prompt_lp_buf: []stream_bridge.LogprobSnapshot = if (prompt_logprobs and prompt_tokens.len > 1)
            gpa.alloc(stream_bridge.LogprobSnapshot, prompt_tokens.len - 1) catch {
                if (lp_ring_opt) |r| gpa.destroy(r);
                return .{ .err = .{
                    .status = .internal_server_error,
                    .message = "out of memory allocating prompt logprob buffer",
                    .err_type = "server_error",
                } };
            }
        else
            &.{};

        const bridge = gpa.create(stream_bridge.RequestBridge) catch {
            if (prompt_lp_buf.len > 0) gpa.free(prompt_lp_buf);
            if (lp_ring_opt) |r| gpa.destroy(r);
            return .{ .err = .{
                .status = .internal_server_error,
                .message = "out of memory allocating request bridge",
                .err_type = "server_error",
            } };
        };
        bridge.* = stream_bridge.RequestBridge.initWithPromptLogprobs(io, lp_ring_opt, prompt_lp_buf);
        if (tracker) |t| bridge.client = t.client;

        const req_id = host.allocRequestId();
        if (tracker) |t| {
            t.register(req_id) catch |err| {
                gpa.destroy(bridge);
                if (prompt_lp_buf.len > 0) gpa.free(prompt_lp_buf);
                if (lp_ring_opt) |r| gpa.destroy(r);
                return switch (err) {
                    error.ServerShuttingDown => blk: {
                        if (diag_ctx.sink) |sink| {
                            sink.writeRefusal(io, diag_ctx.clock.nowNs(io), 503, "server_shutting_down", host);
                        }
                        break :blk .{ .err = .{
                            .status = .service_unavailable,
                            .message = "server is shutting down",
                            .err_type = "server_error",
                            .code = "server_shutting_down",
                        } };
                    },
                    error.OutOfMemory => .{ .err = .{
                        .status = .internal_server_error,
                        .message = "out of memory registering request",
                        .err_type = "server_error",
                    } },
                };
            };
        }

        const t_before_submit_wall_ns = std.Io.Clock.awake.now(io).nanoseconds;
        const submit_verdict = host.submit(req_id, &qe_req, bridge.sink());
        const t_after_submit_wall_ns = std.Io.Clock.awake.now(io).nanoseconds;
        if (!submit_verdict.isOk()) {
            if (tracker) |t| t.unregister(req_id);
            gpa.destroy(bridge);
            if (prompt_lp_buf.len > 0) gpa.free(prompt_lp_buf);
            if (lp_ring_opt) |r| gpa.destroy(r);
            if (submit_verdict.code == .busy) {
                if (diag_ctx.sink) |sink| {
                    sink.writeRefusal(io, diag_ctx.clock.nowNs(io), 429, "engine_busy", host);
                }
            }
            return .{ .err = mapVerdictError(arena, &submit_verdict) };
        }
        if (tracker) |t| {
            t.confirmSubmitted(req_id);
        }

        var final_diag = diag_ctx;
        if (final_diag.timing) |*tm| {
            tm.submit_ms = diag.elapsedMsNs(t_before_submit_wall_ns, t_after_submit_wall_ns);
        }

        return .{ .ok = .{
            .io = io,
            .gpa = gpa,
            .host = host,
            .tracker = tracker,
            .req_id = req_id,
            .bridge = bridge,
            .lp_ring = lp_ring_opt,
            .prompt_lp_buf = prompt_lp_buf,
            .prompt_len = prompt_len,
            .diag_ctx = final_diag,
            .t_after_submit_wall_ns = t_after_submit_wall_ns,
        } };
    }

    pub fn recordToken(self: *ActiveGeneration) void {
        const now = self.diag_ctx.clock.nowNs(self.io);
        if (self.t_first_ns == null) {
            self.t_first_ns = now;
            self.t_first_wall_ns = std.Io.Clock.awake.now(self.io).nanoseconds;
        }
        self.t_last_ns = now;
        self.completion_tokens += 1;
    }

    pub fn setFinish(self: *ActiveGeneration, kind: diag.FinishKind, term: stream_bridge.TerminalState) void {
        self.finish = kind;
        self.final_terminal = term;
    }

    /// The answer to `req` stays incomplete, so nothing may follow it on the connection. If the client is gone, its
    /// `Connection` knows and decides alone. `keep_alive` is for a client that is still there, after a cancelled wait.
    pub fn leaveIncomplete(self: *const ActiveGeneration, req: *std.http.Server.Request) void {
        if (self.bridge.client) |client| {
            if (client.client_gone) return;
        }
        req.head.keep_alive = false;
    }

    pub fn cancelAndDrain(self: *ActiveGeneration) stream_bridge.TerminalState {
        self.host.cancel(self.req_id);
        return self.bridge.waitFinished();
    }

    /// Ends the request after a matched stop sequence. This is a normal end and not a cancel, so the engine may keep
    /// the prefix for the next turn. The engine learns of it when it delivers its next tokens.
    pub fn stopAndDrain(self: *ActiveGeneration) stream_bridge.TerminalState {
        self.bridge.requestStop();
        return self.bridge.waitFinished();
    }

    /// Snapshot the diagnostic request record using the current terminal state (shared by
    /// `deinit` and `qsrv bench`).
    pub fn snapshotRecord(self: *const ActiveGeneration, t_end_ns: i128, peak_bytes: ?u64) diag.RequestRecord {
        const term = self.final_terminal orelse stream_bridge.TerminalState{};
        const pt = if (term.prompt_tokens > 0) term.prompt_tokens else self.prompt_len;
        var timing_opt = self.diag_ctx.timing;
        if (timing_opt) |*tm| {
            if (self.t_first_wall_ns) |tfw| {
                if (self.t_after_submit_wall_ns) |tsw| {
                    tm.engine_ttft_ms = diag.elapsedMsNs(tsw, tfw);
                }
            }
        }
        const st = self.host.status();
        return .{
            .id = self.req_id,
            .route = self.diag_ctx.route,
            .stream = self.diag_ctx.stream,
            .prompt_tokens = pt,
            .cached_tokens = term.cached_tokens,
            .completion_tokens = self.completion_tokens,
            .finish = self.finish,
            .t_start_ns = self.diag_ctx.t_start_ns,
            .t_first_ns = self.t_first_ns,
            .t_last_ns = self.t_last_ns,
            .t_end_ns = t_end_ns,
            .stats = term.stats,
            .peak_bytes = peak_bytes,
            .running = st.running,
            .waiting = st.waiting,
            .timing = timing_opt,
        };
    }

    pub fn promptLogprobs(self: *const ActiveGeneration) []const stream_bridge.LogprobSnapshot {
        return self.bridge.promptLogprobs();
    }

    pub fn deinit(self: *ActiveGeneration) void {
        self.host.cancel(self.req_id);
        const drained = self.bridge.waitFinished();
        if (self.final_terminal == null) self.final_terminal = drained;
        if (self.diag_ctx.sink) |sink| {
            const t_end_ns = self.diag_ctx.clock.nowNs(self.io);
            const fp = self.diag_ctx.footprint.read();
            sink.writeRequestLine(self.io, self.snapshotRecord(t_end_ns, fp.peak_bytes));
        }
        if (self.tracker) |t| t.unregister(self.req_id);
        self.gpa.destroy(self.bridge);
        if (self.prompt_lp_buf.len > 0) self.gpa.free(self.prompt_lp_buf);
        if (self.lp_ring) |r| self.gpa.destroy(r);
    }
};

pub const CollectedGeneration = struct {
    reasoning: []const u8,
    text: []const u8,
    logprobs: []const stream_bridge.LogprobSnapshot,
    offsets: []const usize,
    prompt_tokens: u32,
    completion_tokens: u32,
    finish_reason: []const u8,
    finish_details: ?[]const u8 = null,
    stopped_by_seq: bool = false,
};

pub const CollectResult = union(enum) {
    ok: CollectedGeneration,
    err: ErrorResponse,
    disconnected,
};

/// The logprob entries of tokens whose text a stop sequence can still remove (#1880). An entry leaves with the first
/// byte of its text. If a stop removes the text, the entry is dropped.
const HeldLogprobs = struct {
    const Entry = struct {
        snap: stream_bridge.LogprobSnapshot,
        /// Where the text of the token starts.
        offset: usize,
    };

    entries: std.ArrayList(Entry) = .empty,
    released: usize = 0,

    /// `offset` counts the text sent so far and the text still held.
    fn push(self: *HeldLogprobs, arena: Allocator, snap: stream_bridge.LogprobSnapshot, offset: usize) Allocator.Error!void {
        if (self.released == self.entries.items.len) {
            self.entries.clearRetainingCapacity();
            self.released = 0;
        }
        try self.entries.append(arena, .{ .snap = snap, .offset = offset });
    }

    /// The entries that leave now, valid until the next `push`. `sent` is the length of the text including this step.
    /// With `removable`, only tokens leave of which text was sent.
    fn release(self: *HeldLogprobs, sent: usize, removable: bool) []const Entry {
        const waiting = self.entries.items[self.released..];
        var n: usize = 0;
        while (n < waiting.len and (!removable or waiting[n].offset < sent)) n += 1;
        self.released += n;
        return waiting[0..n];
    }
};

/// Single-owner non-streaming drain loop: decodes tokens via `reasoning_mod.ChatReasoningSplitter`
/// (stateful `DecodeStream`, optional `<think>`/`</think>` token-ID split, UTF-8 framing, and
/// stop-sequence matching with engine stop+drain), and fails closed on ring overflow, decode
/// failure, or engine failure.
pub fn collectNonStreaming(
    arena: Allocator,
    gen: *ActiveGeneration,
    tok: *const tokenizer.Tokenizer,
    stops: []const []const u8,
    prefix_text: []const u8,
    think_split: ?reasoning_mod.ThinkSplitConfig,
) CollectResult {
    return collectNonStreamingWithPassthrough(arena, gen, tok, stops, prefix_text, think_split, &.{});
}

pub fn collectNonStreamingWithPassthrough(
    arena: Allocator,
    gen: *ActiveGeneration,
    tok: *const tokenizer.Tokenizer,
    stops: []const []const u8,
    prefix_text: []const u8,
    think_split: ?reasoning_mod.ThinkSplitConfig,
    passthrough_tokens: []const reasoning_mod.PassthroughToken,
) CollectResult {
    // A non-streamed request cannot detect client disconnect during generation; every early
    // server-side error (decode init, stop-matcher init, OOM) logs `finish=failed`.
    gen.finish = .failed;

    const oom_err: ErrorResponse = .{
        .status = .internal_server_error,
        .message = "out of memory",
        .err_type = "server_error",
    };

    var splitter = reasoning_mod.ChatReasoningSplitter.initWithPassthrough(arena, tok, stops, think_split, passthrough_tokens) catch |err| switch (err) {
        error.OutOfMemory => return .{ .err = oom_err },
        else => return .{ .err = .{
            .status = .internal_server_error,
            .message = "failed to initialize decode stream",
            .err_type = "server_error",
        } },
    };
    defer splitter.deinit();

    var out_reasoning: std.ArrayList(u8) = .empty;
    var out_text: std.ArrayList(u8) = .empty;
    if (prefix_text.len > 0) {
        out_text.appendSlice(arena, prefix_text) catch return .{ .err = oom_err };
    }

    var lp_snaps: std.ArrayList(stream_bridge.LogprobSnapshot) = .empty;
    var lp_offsets: std.ArrayList(usize) = .empty;
    var held: HeldLogprobs = .{};
    var completion_tokens: u32 = 0;
    var stopped_by_seq = false;
    var decode_failed = false;
    var terminal: stream_bridge.TerminalState = .{};

    while (true) {
        switch (gen.bridge.next()) {
            .token => |tok_ev| {
                gen.recordToken();
                completion_tokens += 1;
                if (tok_ev.logprob) |lp| {
                    held.push(arena, lp, out_text.items.len + splitter.heldContentLen()) catch return .{ .err = oom_err };
                }
                const delta = splitter.stepToken(tok_ev.ev.token_id) catch |err| switch (err) {
                    error.OutOfMemory => return .{ .err = oom_err },
                    else => {
                        decode_failed = true;
                        terminal = gen.cancelAndDrain();
                        break;
                    },
                };
                if (delta.reasoning.len > 0) {
                    out_reasoning.appendSlice(arena, delta.reasoning) catch return .{ .err = oom_err };
                }
                if (delta.content.len > 0) {
                    out_text.appendSlice(arena, delta.content) catch return .{ .err = oom_err };
                }
                for (held.release(out_text.items.len, delta.stop_matched or splitter.stopCanRemoveText())) |e| {
                    lp_snaps.append(arena, e.snap) catch return .{ .err = oom_err };
                    lp_offsets.append(arena, e.offset) catch return .{ .err = oom_err };
                }
                if (delta.stop_matched) {
                    stopped_by_seq = true;
                    terminal = gen.stopAndDrain();
                    break;
                }
            },
            .finished => |term| {
                terminal = term;
                break;
            },
            .client_disconnected => {
                terminal = gen.cancelAndDrain();
                gen.setFinish(.disconnected, terminal);
                return .disconnected;
            },
        }
    }

    if (decode_failed) {
        gen.setFinish(.failed, terminal);
        return .{ .err = .{
            .status = .internal_server_error,
            .message = "failed to decode output token",
            .err_type = "server_error",
            .code = "decode_error",
        } };
    }

    if (terminal.overflowed and !stopped_by_seq) {
        gen.setFinish(.overflow, terminal);
        return .{ .err = .{
            .status = .internal_server_error,
            .message = "output stream buffer overflowed",
            .err_type = "server_error",
            .code = "stream_overflow",
        } };
    }

    if (terminal.reason == .failed and !stopped_by_seq) {
        gen.setFinish(.failed, terminal);
        return .{ .err = mapVerdictError(arena, &terminal.verdict) };
    }

    if (!stopped_by_seq) {
        const tail = splitter.finish() catch |err| switch (err) {
            error.OutOfMemory => return .{ .err = oom_err },
            else => {
                gen.setFinish(.failed, terminal);
                return .{ .err = .{
                    .status = .internal_server_error,
                    .message = "failed to decode output token",
                    .err_type = "server_error",
                    .code = "decode_error",
                } };
            },
        };
        if (tail.reasoning.len > 0) {
            out_reasoning.appendSlice(arena, tail.reasoning) catch return .{ .err = oom_err };
        }
        if (tail.content.len > 0) {
            out_text.appendSlice(arena, tail.content) catch return .{ .err = oom_err };
        }
        for (held.release(out_text.items.len, tail.stop_matched)) |e| {
            lp_snaps.append(arena, e.snap) catch return .{ .err = oom_err };
            lp_offsets.append(arena, e.offset) catch return .{ .err = oom_err };
        }
        if (tail.stop_matched) stopped_by_seq = true;
    }

    gen.setFinish(finishKindFromTerminal(terminal, stopped_by_seq), terminal);
    const pt = if (terminal.prompt_tokens > 0) terminal.prompt_tokens else gen.prompt_len;
    const fr = finishReasonToString(terminal.reason, stopped_by_seq, terminal.overflowed);
    const fd: ?[]const u8 = if (terminal.finishDetailsSlice()) |s|
        (arena.dupe(u8, s) catch return .{ .err = oom_err })
    else
        null;
    return .{ .ok = .{
        .reasoning = out_reasoning.items,
        .text = out_text.items,
        .logprobs = lp_snaps.items,
        .offsets = lp_offsets.items,
        .prompt_tokens = pt,
        .completion_tokens = completion_tokens,
        .finish_reason = fr,
        .finish_details = fd,
        .stopped_by_seq = stopped_by_seq,
    } };
}

pub const StreamSummary = struct {
    prompt_tokens: u32,
    completion_tokens: u32,
    emitted_bytes: usize,
    finish_reason: []const u8,
    finish_details: ?[]const u8 = null,
    stopped_by_seq: bool = false,
};

pub const SseKind = enum {
    completions,
    chat,
};

pub const EmitError = error{
    OutOfMemory,
    WriteFailed,
};

pub const StreamEnd = union(enum) {
    completed: struct {
        finish_reason: []const u8,
        diag_kind: diag.FinishKind,
        terminal: stream_bridge.TerminalState,
        prompt_tokens: u32,
        completion_tokens: u32,
    },
    failed: struct {
        diag_kind: diag.FinishKind,
        terminal: ?stream_bridge.TerminalState = null,
    },
    disconnected: ?stream_bridge.TerminalState,
};

pub const DrainOutcome = union(enum) {
    ok: struct {
        summary: StreamSummary,
        diag_kind: diag.FinishKind,
        terminal: stream_bridge.TerminalState,
    },
    server_error: stream_bridge.TerminalState,
    disconnected: stream_bridge.TerminalState,
};

/// Single owner for the full lifecycle of one HTTP SSE stream across both
/// `/v1/completions` and `/v1/chat/completions` (#1826):
/// - Owns one reusable `frame_buf` + per-event `scratch` arena so long streams use O(1) memory
///   and every SSE event is formatted completely before its first byte reaches `bw` (no half-written
///   JSON lines on OOM).
/// - Owns every stream end (normal completion, failure, or client disconnect) via `finish()`,
///   running at most once, and is the sole writer of `gen.finish` on the SSE path.
/// - `deinit()` fails closed (`finish(.{ .failed = .{ .diag_kind = .failed } })`) if a caller
///   returns early without calling `finish()`, and uses zero heap allocation on the error path.
/// - Writes a comment line when the stream was silent for `sse_keep_alive_ms` (#1796). So after `begin()` a handler waits
///   for the engine only in `waitPrefilled()` and `drainStream()`, which both do that.
/// - Strictly single-threaded (handler thread only).
pub const SseStream = struct {
    req: *std.http.Server.Request,
    gen: *ActiveGeneration,
    bw: std.http.BodyWriter,
    frame_buf: std.Io.Writer.Allocating,
    scratch: std.heap.ArenaAllocator,
    kind: SseKind,
    id: []const u8,
    created: i64,
    model: []const u8,
    include_usage: bool,
    ended: bool = false,
    last_write_ns: i128,

    pub const FrameCtx = struct {
        writer: *std.Io.Writer,
        scratch: Allocator,
    };

    pub fn begin(
        req: *std.http.Server.Request,
        gen: *ActiveGeneration,
        frame_alloc: Allocator,
        stream_buf: []u8,
        kind: SseKind,
        id: []const u8,
        created: i64,
        model: []const u8,
        include_usage: bool,
    ) ?SseStream {
        // HTTP/1.0 has no chunks: there the close of the connection ends the answer.
        const http_1_0 = req.head.version == .@"HTTP/1.0";
        if (http_1_0) req.head.keep_alive = false;
        const bw = req.respondStreaming(stream_buf, .{
            .respond_options = .{
                .status = .ok,
                .transfer_encoding = if (http_1_0) .none else null,
                .extra_headers = &.{
                    .{ .name = "content-type", .value = "text/event-stream; charset=utf-8" },
                    .{ .name = "cache-control", .value = "no-cache" },
                    .{ .name = "x-accel-buffering", .value = "no" },
                },
            },
        }) catch {
            gen.leaveIncomplete(req);
            gen.finish = .disconnected;
            return null;
        };
        return .{
            .req = req,
            .gen = gen,
            .bw = bw,
            .frame_buf = .init(frame_alloc),
            .scratch = .init(frame_alloc),
            .kind = kind,
            .id = id,
            .created = created,
            .model = model,
            .include_usage = include_usage,
            .last_write_ns = std.Io.Clock.awake.now(gen.io).nanoseconds,
        };
    }

    fn keepAliveDeadline(self: *const SseStream) i128 {
        return self.last_write_ns + @as(i128, self.gen.diag_ctx.sse_keep_alive_ms) * std.time.ns_per_ms;
    }

    fn keepAliveIfDue(self: *SseStream) error{WriteFailed}!void {
        if (std.Io.Clock.awake.now(self.gen.io).nanoseconds < self.keepAliveDeadline()) return;
        try self.writeEvent(": keep-alive\n\n");
    }

    /// Waits until the engine has read the whole prompt. A comment that cannot be written means that the client is gone.
    pub fn waitPrefilled(self: *SseStream) stream_bridge.RequestBridge.PrefillWaitResult {
        while (true) {
            self.keepAliveIfDue() catch return .client_disconnected;
            return self.gen.bridge.waitPrefilledUntil(self.keepAliveDeadline()) orelse continue;
        }
    }

    pub fn beginFrame(self: *SseStream) FrameCtx {
        self.frame_buf.clearRetainingCapacity();
        _ = self.scratch.reset(.retain_capacity);
        return .{
            .writer = &self.frame_buf.writer,
            .scratch = self.scratch.allocator(),
        };
    }

    pub fn abortFrame(self: *SseStream) void {
        self.frame_buf.clearRetainingCapacity();
        _ = self.scratch.reset(.retain_capacity);
    }

    /// Write one complete pre-formatted SSE frame (e.g. `data: {...}\n\n` or a comment line)
    /// to the underlying `BodyWriter` and flush once.
    pub fn writeEvent(self: *SseStream, frame: []const u8) error{WriteFailed}!void {
        self.bw.writer.writeAll(frame) catch return error.WriteFailed;
        self.bw.writer.flush() catch return error.WriteFailed;
        self.bw.flush() catch return error.WriteFailed;
        self.last_write_ns = std.Io.Clock.awake.now(self.gen.io).nanoseconds;
    }

    /// Flush the completed event currently buffered in `frame_buf` and reset both reusable buffers.
    pub fn flushFrame(self: *SseStream) error{WriteFailed}!void {
        defer self.abortFrame();
        try self.writeEvent(self.frame_buf.written());
    }

    /// Terminate the SSE stream exactly once according to `end` and record `gen.finish`.
    pub fn finish(self: *SseStream, end: StreamEnd) void {
        if (self.ended) return;
        self.ended = true;
        switch (end) {
            .completed => |c| {
                self.gen.setFinish(c.diag_kind, c.terminal);
                writeTerminalChunkDirect(&self.bw, self.kind, self.id, self.created, self.model, c.finish_reason) catch {
                    self.gen.leaveIncomplete(self.req);
                    self.gen.setFinish(.disconnected, c.terminal);
                    return;
                };
                if (self.include_usage) {
                    writeUsageChunkDirect(&self.bw, self.kind, self.id, self.created, self.model, c.prompt_tokens, c.completion_tokens) catch {
                        self.gen.leaveIncomplete(self.req);
                        self.gen.setFinish(.disconnected, c.terminal);
                        return;
                    };
                }
                self.bw.writer.writeAll("data: [DONE]\n\n") catch {
                    self.gen.leaveIncomplete(self.req);
                    self.gen.setFinish(.disconnected, c.terminal);
                    return;
                };
                self.bw.end() catch {
                    self.gen.leaveIncomplete(self.req);
                    self.gen.setFinish(.disconnected, c.terminal);
                    return;
                };
            },
            .failed => |f| {
                self.req.head.keep_alive = false;
                if (f.terminal) |term| {
                    self.gen.setFinish(f.diag_kind, term);
                } else {
                    self.gen.finish = f.diag_kind;
                }
                // Zero-allocation error termination: works even after OutOfMemory.
                writeTerminalChunkDirect(&self.bw, self.kind, self.id, self.created, self.model, "error") catch {
                    if (f.terminal) |term| {
                        self.gen.setFinish(.disconnected, term);
                    } else {
                        self.gen.finish = .disconnected;
                    }
                    return;
                };
                self.bw.end() catch {
                    if (f.terminal) |term| {
                        self.gen.setFinish(.disconnected, term);
                    } else {
                        self.gen.finish = .disconnected;
                    }
                    return;
                };
            },
            .disconnected => |term_opt| {
                self.gen.leaveIncomplete(self.req);
                if (term_opt) |term| {
                    self.gen.setFinish(.disconnected, term);
                } else {
                    self.gen.finish = .disconnected;
                }
            },
        }
    }

    pub fn deinit(self: *SseStream) void {
        if (!self.ended) {
            self.finish(.{ .failed = .{ .diag_kind = .failed } });
        }
        self.frame_buf.deinit();
        self.scratch.deinit();
    }

    fn writeTerminalChunkDirect(
        bw: *std.http.BodyWriter,
        kind: SseKind,
        id: []const u8,
        created: i64,
        model: []const u8,
        finish_reason: []const u8,
    ) !void {
        const w = &bw.writer;
        try w.writeAll("data: {\"id\":");
        try std.json.Stringify.encodeJsonString(id, .{}, w);
        switch (kind) {
            .completions => {
                try w.print(",\"object\":\"text_completion\",\"created\":{d},\"model\":", .{created});
                try std.json.Stringify.encodeJsonString(model, .{}, w);
                try w.writeAll(",\"choices\":[{\"text\":\"\",\"index\":0,\"logprobs\":null,\"finish_reason\":");
            },
            .chat => {
                try w.print(",\"object\":\"chat.completion.chunk\",\"created\":{d},\"model\":", .{created});
                try std.json.Stringify.encodeJsonString(model, .{}, w);
                try w.writeAll(",\"choices\":[{\"index\":0,\"delta\":{},\"logprobs\":null,\"finish_reason\":");
            },
        }
        try std.json.Stringify.encodeJsonString(finish_reason, .{}, w);
        try w.writeAll("}]}\n\n");
        try bw.writer.flush();
        try bw.flush();
    }

    fn writeUsageChunkDirect(
        bw: *std.http.BodyWriter,
        kind: SseKind,
        id: []const u8,
        created: i64,
        model: []const u8,
        prompt_tokens: u32,
        completion_tokens: u32,
    ) !void {
        const w = &bw.writer;
        const obj_name: []const u8 = switch (kind) {
            .completions => "text_completion",
            .chat => "chat.completion.chunk",
        };
        try w.writeAll("data: {\"id\":");
        try std.json.Stringify.encodeJsonString(id, .{}, w);
        try w.print(",\"object\":\"{s}\",\"created\":{d},\"model\":", .{ obj_name, created });
        try std.json.Stringify.encodeJsonString(model, .{}, w);
        try w.print(
            ",\"choices\":[],\"usage\":{{\"prompt_tokens\":{d},\"completion_tokens\":{d},\"total_tokens\":{d}}}}}\n\n",
            .{ prompt_tokens, completion_tokens, @as(u64, prompt_tokens) + completion_tokens },
        );
        try bw.writer.flush();
        try bw.flush();
    }
};

/// Single-owner SSE streaming drain loop driven by the same `ChatReasoningSplitter` as
/// `collectNonStreaming`. Never writes `gen.finish`; returns a typed `DrainOutcome` carrying
/// `TerminalState` so `SseStream.finish()` is the sole writer of `gen.finish` (#1826).
/// `stream` gets the keep-alive comments; null if there is no HTTP stream.
pub fn drainStream(
    arena: Allocator,
    gen: *ActiveGeneration,
    tok: *const tokenizer.Tokenizer,
    stops: []const []const u8,
    initial_emitted_bytes: usize,
    think_split: ?reasoning_mod.ThinkSplitConfig,
    stream: ?*SseStream,
    emitter: anytype,
) DrainOutcome {
    return drainStreamWithPassthrough(arena, gen, tok, stops, initial_emitted_bytes, think_split, &.{}, stream, emitter);
}

/// Sends the text of one step with the entries that leave with it: the first one with the text, the others in chunks of
/// their own, because a chunk takes one entry.
fn emitWithLogprobs(emitter: anytype, delta: reasoning_mod.SplitDelta, entries: []const HeldLogprobs.Entry, sent_before: usize) !void {
    if (entries.len == 0) {
        if (delta.reasoning.len > 0 or delta.content.len > 0) try emitter.emitDelta(delta.reasoning, delta.content, null, sent_before);
        return;
    }
    try emitter.emitDelta(delta.reasoning, delta.content, entries[0].snap, entries[0].offset);
    for (entries[1..]) |e| try emitter.emitDelta("", "", e.snap, e.offset);
}

pub fn drainStreamWithPassthrough(
    arena: Allocator,
    gen: *ActiveGeneration,
    tok: *const tokenizer.Tokenizer,
    stops: []const []const u8,
    initial_emitted_bytes: usize,
    think_split: ?reasoning_mod.ThinkSplitConfig,
    passthrough_tokens: []const reasoning_mod.PassthroughToken,
    stream: ?*SseStream,
    emitter: anytype,
) DrainOutcome {
    var splitter = reasoning_mod.ChatReasoningSplitter.initWithPassthrough(arena, tok, stops, think_split, passthrough_tokens) catch {
        return .{ .server_error = gen.cancelAndDrain() };
    };
    defer splitter.deinit();

    var emitted_bytes = initial_emitted_bytes;
    var held: HeldLogprobs = .{};
    var completion_tokens: u32 = 0;
    var stopped_by_seq = false;
    var terminal: stream_bridge.TerminalState = .{};

    while (true) {
        // Checked on every turn: tokens can arrive for minutes while the emitter holds their text.
        if (stream) |s| s.keepAliveIfDue() catch return .{ .disconnected = gen.cancelAndDrain() };
        const popped = gen.bridge.nextUntil(if (stream) |s| s.keepAliveDeadline() else null) orelse continue;
        switch (popped) {
            .token => |tok_ev| {
                gen.recordToken();
                completion_tokens += 1;
                if (tok_ev.logprob) |lp| held.push(arena, lp, emitted_bytes + splitter.heldContentLen()) catch {
                    return .{ .server_error = gen.cancelAndDrain() };
                };
                const delta = splitter.stepToken(tok_ev.ev.token_id) catch {
                    return .{ .server_error = gen.cancelAndDrain() };
                };
                const sent_before = emitted_bytes;
                emitted_bytes += delta.content.len;
                const entries = held.release(emitted_bytes, delta.stop_matched or splitter.stopCanRemoveText());
                emitWithLogprobs(emitter, delta, entries, sent_before) catch |err| {
                    const term = gen.cancelAndDrain();
                    return if (err == error.WriteFailed)
                        .{ .disconnected = term }
                    else
                        .{ .server_error = term };
                };
                if (delta.stop_matched) {
                    stopped_by_seq = true;
                    terminal = gen.stopAndDrain();
                    break;
                }
            },
            .finished => |term| {
                terminal = term;
                break;
            },
            .client_disconnected => {
                return .{ .disconnected = gen.cancelAndDrain() };
            },
        }
    }

    if (!stopped_by_seq and !terminal.overflowed) {
        const tail = splitter.finish() catch {
            return .{ .server_error = terminal };
        };
        const sent_before = emitted_bytes;
        emitted_bytes += tail.content.len;
        emitWithLogprobs(emitter, tail, held.release(emitted_bytes, tail.stop_matched), sent_before) catch |err| {
            return if (err == error.WriteFailed)
                .{ .disconnected = terminal }
            else
                .{ .server_error = terminal };
        };
        if (tail.stop_matched) stopped_by_seq = true;
    }

    const pt = if (terminal.prompt_tokens > 0) terminal.prompt_tokens else gen.prompt_len;
    const fr = finishReasonToString(terminal.reason, stopped_by_seq, terminal.overflowed);
    const fd: ?[]const u8 = if (terminal.finishDetailsSlice()) |s|
        (arena.dupe(u8, s) catch return .{ .server_error = terminal })
    else
        null;
    return .{ .ok = .{
        .summary = .{
            .prompt_tokens = pt,
            .completion_tokens = completion_tokens,
            .emitted_bytes = emitted_bytes,
            .finish_reason = fr,
            .finish_details = fd,
            .stopped_by_seq = stopped_by_seq,
        },
        .diag_kind = finishKindFromTerminal(terminal, stopped_by_seq),
        .terminal = terminal,
    } };
}

// ── POST /tokenize Handler ──────────────────────────────────────────────────

const TOKENIZE_KNOWN_KEYS = [_][]const u8{ "content", "add_special" };

/// Handle `POST /tokenize` (`{"content": string, "add_special": bool?}` -> `{"tokens": [u32...]}`).
/// Empty `content` is permitted (used by KLD harnesses to probe BOS insertion).
pub fn handleTokenize(
    req: *std.http.Server.Request,
    arena: Allocator,
    tok: *const tokenizer.Tokenizer,
    body: []const u8,
) void {
    handleTokenizeWithBudget(req, arena, null, tok, body);
}

pub fn handleTokenizeWithBudget(
    req: *std.http.Server.Request,
    resp_arena: Allocator,
    req_alloc: ?*request_memory.RequestAllocator,
    tok: *const tokenizer.Tokenizer,
    body: []const u8,
) void {
    var prep_impl = if (req_alloc) |ra| std.heap.ArenaAllocator.init(ra.allocator()) else null;
    defer if (prep_impl) |*p| p.deinit();
    const prep_arena = if (prep_impl) |*p| p.allocator() else resp_arena;

    var vals: [TOKENIZE_KNOWN_KEYS.len]?[]const u8 = undefined;
    const extract_err = extractKnownRawFields(prep_arena, body, &TOKENIZE_KNOWN_KEYS, &vals) catch {
        respondError(req, resp_arena, oomErrorResponse(req_alloc, "out of memory parsing request"));
        return;
    };
    if (extract_err) |e| {
        respondError(req, resp_arena, e);
        return;
    }

    const content_raw = vals[0] orelse {
        respondError(req, resp_arena, .{
            .status = .bad_request,
            .message = "missing required parameter 'content'",
            .err_type = "invalid_request_error",
            .param = "content",
        });
        return;
    };
    if (content_raw.len == 0 or content_raw[0] != '"') {
        respondError(req, resp_arena, .{
            .status = .bad_request,
            .message = "'content' must be a string",
            .err_type = "invalid_request_error",
            .param = "content",
        });
        return;
    }
    const content = qsyaml.json.parseFromSliceLeaky([]const u8, prep_arena, content_raw, .{}) catch |err| {
        if (err == error.OutOfMemory) {
            respondError(req, resp_arena, oomErrorResponse(req_alloc, "out of memory parsing request"));
        } else {
            respondError(req, resp_arena, .{
                .status = .bad_request,
                .message = "malformed JSON request body",
                .err_type = "invalid_request_error",
            });
        }
        return;
    };

    var add_special = true;
    if (vals[1]) |as_raw| {
        const v = parseRawFieldValue(prep_arena, as_raw) catch |err| {
            if (err == error.OutOfMemory) {
                respondError(req, resp_arena, oomErrorResponse(req_alloc, "out of memory parsing request"));
            } else {
                respondError(req, resp_arena, .{
                    .status = .bad_request,
                    .message = "malformed JSON request body",
                    .err_type = "invalid_request_error",
                });
            }
            return;
        };
        switch (v) {
            .bool => |b| add_special = b,
            .null => {},
            else => {
                respondError(req, resp_arena, .{
                    .status = .bad_request,
                    .message = "'add_special' must be a boolean",
                    .err_type = "invalid_request_error",
                    .param = "add_special",
                });
                return;
            },
        }
    }

    const ids = tok.encodePlainAlloc(prep_arena, content, add_special) catch |err| {
        switch (err) {
            error.OutOfMemory => respondError(req, resp_arena, oomErrorResponse(req_alloc, "tokenization failed")),
            error.TokenizerOverflow => respondError(req, resp_arena, .{
                .status = .bad_request,
                .message = "content exceeds maximum token length",
                .err_type = "invalid_request_error",
                .param = "content",
                .code = "context_length_exceeded",
            }),
            error.InvalidUtf8 => respondError(req, resp_arena, .{
                .status = .bad_request,
                .message = "content must be valid UTF-8",
                .err_type = "invalid_request_error",
                .param = "content",
            }),
            error.TokenizerUnavailable => respondError(req, resp_arena, .{
                .status = .bad_request,
                .message = "failed to tokenize content with active tokenizer",
                .err_type = "invalid_request_error",
                .code = "tokenizer_error",
            }),
            else => respondError(req, resp_arena, .{
                .status = .internal_server_error,
                .message = "tokenization failed",
                .err_type = "server_error",
            }),
        }
        return;
    };

    var aw: std.Io.Writer.Allocating = .init(resp_arena);
    const w = &aw.writer;
    const ok = blk: {
        w.writeAll("{\"tokens\":[") catch break :blk false;
        for (ids, 0..) |id, i| {
            if (i > 0) w.writeByte(',') catch break :blk false;
            w.print("{d}", .{id}) catch break :blk false;
        }
        w.writeAll("]}\n") catch break :blk false;
        break :blk true;
    };
    if (!ok) {
        respondError(req, resp_arena, .{
            .status = .internal_server_error,
            .message = "out of memory formatting response",
            .err_type = "server_error",
        });
        return;
    }
    const payload = aw.toOwnedSlice() catch {
        respondError(req, resp_arena, .{
            .status = .internal_server_error,
            .message = "out of memory formatting response",
            .err_type = "server_error",
        });
        return;
    };
    respondJson(req, .ok, payload) catch {};
}

// ── POST /v1/completions Formatting & Handler ───────────────────────────────

/// Writes one log probability for every endpoint. JSON has no NaN and no infinity, so NaN is `null` and -inf is -9999,
/// as in mlx-serve (#1880).
pub fn writeLogprob(w: *std.Io.Writer, logprob: f32) std.Io.Writer.Error!void {
    if (std.math.isNegativeInf(logprob)) return w.writeAll("-9999");
    if (!std.math.isFinite(logprob)) return w.writeAll("null");
    try w.print("{d}", .{logprob});
}

fn writeCompletionLogprobsJson(
    arena: Allocator,
    w: *std.Io.Writer,
    tok: *const tokenizer.Tokenizer,
    echo_prompt_tokens: []const u32,
    prompt_logprobs: []const stream_bridge.LogprobSnapshot,
    snaps: []const stream_bridge.LogprobSnapshot,
    offsets: []const usize,
) !void {
    const prompt_offsets = try arena.alloc(usize, echo_prompt_tokens.len);
    const prompt_strs = try arena.alloc([]const u8, echo_prompt_tokens.len);
    var cur_off: usize = 0;
    for (echo_prompt_tokens, 0..) |tid, i| {
        prompt_offsets[i] = cur_off;
        const piece = try tok.tokenBytesAlloc(arena, tid);
        prompt_strs[i] = try tokenizer.formatLogprobTokenAlloc(arena, piece);
        cur_off += piece.len;
    }

    try w.writeAll("{\"tokens\":[");
    var idx: usize = 0;
    for (prompt_strs) |token_str| {
        if (idx > 0) try w.writeByte(',');
        try std.json.Stringify.encodeJsonString(token_str, .{}, w);
        idx += 1;
    }
    for (snaps) |s| {
        if (idx > 0) try w.writeByte(',');
        const piece = try tok.tokenBytesAlloc(arena, s.token);
        const token_str = try tokenizer.formatLogprobTokenAlloc(arena, piece);
        try std.json.Stringify.encodeJsonString(token_str, .{}, w);
        idx += 1;
    }
    try w.writeAll("],\"token_logprobs\":[");
    idx = 0;
    for (echo_prompt_tokens, 0..) |_, pi| {
        if (idx > 0) try w.writeByte(',');
        if (pi > 0 and (pi - 1) < prompt_logprobs.len) {
            try writeLogprob(w, prompt_logprobs[pi - 1].logprob);
        } else {
            try w.writeAll("null");
        }
        idx += 1;
    }
    for (snaps) |s| {
        if (idx > 0) try w.writeByte(',');
        try writeLogprob(w, s.logprob);
        idx += 1;
    }
    try w.writeAll("],\"top_logprobs\":[");
    idx = 0;
    for (echo_prompt_tokens, 0..) |_, pi| {
        if (idx > 0) try w.writeByte(',');
        if (pi > 0 and (pi - 1) < prompt_logprobs.len) {
            const s = prompt_logprobs[pi - 1];
            try w.writeByte('{');
            for (0..s.top_count) |j| {
                if (j > 0) try w.writeByte(',');
                const piece = try tok.tokenBytesAlloc(arena, s.top[j].token);
                const token_str = try tokenizer.formatLogprobTokenAlloc(arena, piece);
                try std.json.Stringify.encodeJsonString(token_str, .{}, w);
                try w.writeByte(':');
                try writeLogprob(w, s.top[j].logprob);
            }
            try w.writeByte('}');
        } else {
            try w.writeAll("null");
        }
        idx += 1;
    }
    for (snaps) |s| {
        if (idx > 0) try w.writeByte(',');
        try w.writeByte('{');
        for (0..s.top_count) |j| {
            if (j > 0) try w.writeByte(',');
            const piece = try tok.tokenBytesAlloc(arena, s.top[j].token);
            const token_str = try tokenizer.formatLogprobTokenAlloc(arena, piece);
            try std.json.Stringify.encodeJsonString(token_str, .{}, w);
            try w.writeByte(':');
            try writeLogprob(w, s.top[j].logprob);
        }
        try w.writeByte('}');
        idx += 1;
    }
    try w.writeAll("],\"text_offset\":[");
    idx = 0;
    for (prompt_offsets) |off| {
        if (idx > 0) try w.writeByte(',');
        try w.print("{d}", .{off});
        idx += 1;
    }
    for (offsets) |off| {
        if (idx > 0) try w.writeByte(',');
        try w.print("{d}", .{off});
        idx += 1;
    }
    try w.writeAll("]}");
}

fn decodeEchoPromptAlloc(
    arena: Allocator,
    tok: *const tokenizer.Tokenizer,
    prompt_tokens: []const u32,
) ![]u8 {
    var ds = try tok.newDecodeStream(false);
    defer ds.deinit();
    var out: std.ArrayList(u8) = .empty;
    for (prompt_tokens) |tid| {
        if (try ds.step(tid)) |s| {
            try out.appendSlice(arena, s);
        }
    }
    if (try ds.flush()) |s| {
        try out.appendSlice(arena, s);
    }
    return out.toOwnedSlice(arena);
}

fn formatCompletionSseChunk(
    scratch: Allocator,
    w: *std.Io.Writer,
    tok: *const tokenizer.Tokenizer,
    id: []const u8,
    created: i64,
    model: []const u8,
    text: []const u8,
    echo_prompt_tokens: []const u32,
    prompt_logprobs: []const stream_bridge.LogprobSnapshot,
    logprob: ?stream_bridge.LogprobSnapshot,
    text_offset: usize,
    finish_reason: ?[]const u8,
) !void {
    try w.writeAll("data: {\"id\":");
    try std.json.Stringify.encodeJsonString(id, .{}, w);
    try w.print(",\"object\":\"text_completion\",\"created\":{d},\"model\":", .{created});
    try std.json.Stringify.encodeJsonString(model, .{}, w);
    try w.writeAll(",\"choices\":[{\"text\":");
    try std.json.Stringify.encodeJsonString(text, .{}, w);
    try w.writeAll(",\"index\":0,\"logprobs\":");
    if (echo_prompt_tokens.len > 0) {
        try writeCompletionLogprobsJson(scratch, w, tok, echo_prompt_tokens, prompt_logprobs, &.{}, &.{});
    } else if (logprob) |lp| {
        const snaps = [_]stream_bridge.LogprobSnapshot{lp};
        const offs = [_]usize{text_offset};
        try writeCompletionLogprobsJson(scratch, w, tok, &.{}, &.{}, &snaps, &offs);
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

pub fn emitCompletionDelta(
    stream: *SseStream,
    tok: *const tokenizer.Tokenizer,
    text: []const u8,
    logprob: ?stream_bridge.LogprobSnapshot,
    text_offset: usize,
) EmitError!void {
    const f = stream.beginFrame();
    formatCompletionSseChunk(f.scratch, f.writer, tok, stream.id, stream.created, stream.model, text, &.{}, &.{}, logprob, text_offset, null) catch |err| {
        stream.abortFrame();
        // `f.writer` is in-memory `std.Io.Writer.Allocating`: its `WriteFailed` means OOM, never socket disconnect.
        return switch (err) {
            error.OutOfMemory, error.WriteFailed => error.OutOfMemory,
        };
    };
    try stream.flushFrame();
}

fn emitCompletionEchoDelta(
    stream: *SseStream,
    tok: *const tokenizer.Tokenizer,
    text: []const u8,
    echo_prompt_tokens: []const u32,
    prompt_logprobs: []const stream_bridge.LogprobSnapshot,
) EmitError!void {
    const f = stream.beginFrame();
    formatCompletionSseChunk(f.scratch, f.writer, tok, stream.id, stream.created, stream.model, text, echo_prompt_tokens, prompt_logprobs, null, 0, null) catch |err| {
        stream.abortFrame();
        return switch (err) {
            error.OutOfMemory, error.WriteFailed => error.OutOfMemory,
        };
    };
    try stream.flushFrame();
}

const CompletionSseEmitter = struct {
    stream: *SseStream,
    tok: *const tokenizer.Tokenizer,

    pub fn emitDelta(
        self: @This(),
        _: []const u8,
        content_text: []const u8,
        logprob: ?stream_bridge.LogprobSnapshot,
        text_offset: usize,
    ) EmitError!void {
        try emitCompletionDelta(self.stream, self.tok, content_text, logprob, text_offset);
    }
};

/// Handle `POST /v1/completions` end-to-end for one HTTP request.
pub fn handleCompletions(
    req: *std.http.Server.Request,
    io: std.Io,
    arena: Allocator,
    gpa: Allocator,
    host: *engine_host.EngineHost,
    tok: *const tokenizer.Tokenizer,
    body: []const u8,
    defaults: qe.Sampling,
    tracker: ?InflightTracker,
    diag_ctx: DiagContext,
    prompt_logits_dump_enabled: bool,
) void {
    handleCompletionsWithBudget(req, io, arena, gpa, null, null, host, tok, body, defaults, tracker, diag_ctx, prompt_logits_dump_enabled);
}

/// Handle `POST /v1/completions` with two-phase memory accounting: all prepare-phase memory
/// (`body_owned` and `prepare_arena` backed by `req_alloc`) is freed immediately after
/// `ActiveGeneration.startWithCacheAndPromptLogprobs` returns, before waiting or streaming.
pub fn handleCompletionsWithBudget(
    req: *std.http.Server.Request,
    io: std.Io,
    resp_arena: Allocator,
    gpa: Allocator,
    req_alloc: ?*request_memory.RequestAllocator,
    body_owned: ?*std.ArrayList(u8),
    host: *engine_host.EngineHost,
    tok: *const tokenizer.Tokenizer,
    body: []const u8,
    defaults: qe.Sampling,
    tracker: ?InflightTracker,
    diag_ctx: DiagContext,
    prompt_logits_dump_enabled: bool,
) void {
    const work_alloc = if (req_alloc) |ra| ra.allocator() else gpa;
    var prep_arena_impl = std.heap.ArenaAllocator.init(work_alloc);
    var prep_released = false;
    defer if (!prep_released) prep_arena_impl.deinit();
    const prep_arena = prep_arena_impl.allocator();

    const t_parse_start = std.Io.Clock.awake.now(io).nanoseconds;
    const parsed_res = parseCompletionRequest(prep_arena, body, host.servedModelName(), host.info.vocab_size, defaults) catch {
        respondError(req, resp_arena, oomErrorResponse(req_alloc, "out of memory parsing request"));
        return;
    };
    const t_after_parse = std.Io.Clock.awake.now(io).nanoseconds;
    const comp_req = switch (parsed_res) {
        .ok => |r| r,
        .err => |e| {
            respondError(req, resp_arena, e);
            return;
        },
    };

    if (prompt_logits_dump_enabled and comp_req.echo) {
        if (comp_req.logprobs == 0) {
            respondError(req, resp_arena, .{
                .status = .bad_request,
                .message = "'echo' without 'logprobs' is refused when --prompt-logits-dump is enabled",
                .err_type = "invalid_request_error",
                .param = "logprobs",
            });
            return;
        }
        if (comp_req.stream) {
            respondError(req, resp_arena, .{
                .status = .bad_request,
                .message = "'stream=true' with 'echo' and 'logprobs' is refused when --prompt-logits-dump is enabled",
                .err_type = "invalid_request_error",
                .param = "stream",
            });
            return;
        }
    }

    // Tokenize raw completion prompt as plain text (add_special_tokens=true, never recognizing control tokens).
    const prompt_tokens: []const u32 = switch (comp_req.prompt) {
        .text => |prompt_str| tok.encodePlainAlloc(prep_arena, prompt_str, true) catch |err| {
            switch (err) {
                error.OutOfMemory => respondError(req, resp_arena, oomErrorResponse(req_alloc, "tokenization failed")),
                error.TokenizerOverflow => respondError(req, resp_arena, .{
                    .status = .bad_request,
                    .message = "prompt exceeds maximum token length",
                    .err_type = "invalid_request_error",
                    .param = "prompt",
                    .code = "context_length_exceeded",
                }),
                error.InvalidUtf8 => respondError(req, resp_arena, .{
                    .status = .bad_request,
                    .message = "prompt must be valid UTF-8",
                    .err_type = "invalid_request_error",
                    .param = "prompt",
                }),
                error.TokenizerUnavailable => respondError(req, resp_arena, .{
                    .status = .bad_request,
                    .message = "failed to tokenize prompt with active tokenizer",
                    .err_type = "invalid_request_error",
                    .code = "tokenizer_error",
                }),
                else => respondError(req, resp_arena, .{
                    .status = .internal_server_error,
                    .message = "tokenization failed",
                    .err_type = "server_error",
                }),
            }
            return;
        },
        .tokens => |ids| ids,
    };
    const t_after_tok = std.Io.Clock.awake.now(io).nanoseconds;

    if (prompt_tokens.len == 0) {
        respondError(req, resp_arena, .{
            .status = .bad_request,
            .message = "prompt tokenized to zero tokens",
            .err_type = "invalid_request_error",
            .param = "prompt",
        });
        return;
    }

    const prompt_len_u32: u32 = std.math.cast(u32, prompt_tokens.len) orelse {
        respondError(req, resp_arena, .{
            .status = .bad_request,
            .message = "prompt exceeds maximum token length",
            .err_type = "invalid_request_error",
            .param = "prompt",
            .code = "context_length_exceeded",
        });
        return;
    };

    const max_tokens = switch (resolveMaxTokens(host.info.context_window, prompt_len_u32, comp_req.max_tokens, .max_tokens, "prompt")) {
        .ok => |mt| mt,
        .err => |e| {
            respondError(req, resp_arena, e);
            return;
        },
    };

    // Copy only the small post-submit fields needed during response formatting into `resp_arena`
    // so `prep_arena` and `body_owned` can be destroyed immediately after `submit`.
    const resp_model = resp_arena.dupe(u8, comp_req.model) catch {
        respondError(req, resp_arena, .{ .status = .internal_server_error, .message = "out of memory", .err_type = "server_error" });
        return;
    };
    const resp_stops = dupeStopsAlloc(resp_arena, comp_req.sampling.stops) catch {
        respondError(req, resp_arena, .{ .status = .internal_server_error, .message = "out of memory", .err_type = "server_error" });
        return;
    };
    const echo_text: []const u8 = if (comp_req.echo) switch (comp_req.prompt) {
        .text => |s| resp_arena.dupe(u8, s) catch {
            respondError(req, resp_arena, .{ .status = .internal_server_error, .message = "out of memory", .err_type = "server_error" });
            return;
        },
        .tokens => |ids| decodeEchoPromptAlloc(resp_arena, tok, ids) catch {
            respondError(req, resp_arena, .{
                .status = .internal_server_error,
                .message = "failed to decode echoed prompt tokens",
                .err_type = "server_error",
            });
            return;
        },
    } else "";
    const echo_lp_tokens: []const u32 = if (comp_req.echo and comp_req.logprobs > 0)
        (resp_arena.dupe(u32, prompt_tokens) catch {
            respondError(req, resp_arena, .{ .status = .internal_server_error, .message = "out of memory", .err_type = "server_error" });
            return;
        })
    else
        &.{};
    const req_stream = comp_req.stream;
    const req_include_usage = comp_req.include_usage;
    const req_echo = comp_req.echo;
    const req_logprobs = comp_req.logprobs;

    const want_prompt_logprobs = req_echo and req_logprobs > 0 and host.info.caps.prompt_logprobs;
    const req_cache: qe.CacheHint = if (want_prompt_logprobs)
        .{ .cold = true, .keep = false }
    else
        .{};

    var req_diag = diag_ctx;
    req_diag.route = .completions;
    req_diag.stream = req_stream;
    req_diag.timing = .{
        .body_ms = if (diag_ctx.t_start_wall_ns) |tsw|
            (if (diag_ctx.t_after_body_wall_ns) |tbw| diag.elapsedMsNs(tsw, tbw) else 0.0)
        else
            0.0,
        .parse_ms = diag.elapsedMsNs(t_parse_start, t_after_parse),
        .template_ms = 0.0,
        .tok_ms = diag.elapsedMsNs(t_after_parse, t_after_tok),
    };
    const start_res = ActiveGeneration.startWithCacheAndPromptLogprobs(
        io,
        gpa,
        resp_arena,
        host,
        tracker,
        prompt_tokens,
        max_tokens,
        comp_req.sampling,
        req_logprobs,
        want_prompt_logprobs,
        req_cache,
        req_diag,
    );
    // Free all prepare-phase allocations (body, parse state, prompt tokens) immediately after submit.
    prep_arena_impl.deinit();
    prep_released = true;
    if (body_owned) |b| {
        b.deinit(work_alloc);
        b.* = .empty;
    }

    var gen = switch (start_res) {
        .ok => |g| g,
        .err => |e| {
            respondError(req, resp_arena, e);
            return;
        },
    };
    defer gen.deinit();

    var id_buf: [32]u8 = undefined;
    const cmpl_id = std.fmt.bufPrint(&id_buf, "cmpl-{d}", .{gen.req_id}) catch "cmpl-0";
    const created: i64 = @intCast(@divTrunc(std.Io.Clock.real.now(io).nanoseconds, std.time.ns_per_s));

    if (req_stream) {
        var stream_buf: [4096]u8 = undefined;
        var stream = SseStream.begin(
            req,
            &gen,
            gpa,
            &stream_buf,
            .completions,
            cmpl_id,
            created,
            resp_model,
            req_include_usage,
        ) orelse return;
        defer stream.deinit();

        var initial_emitted: usize = 0;
        if (req_echo) {
            if (want_prompt_logprobs) {
                switch (stream.waitPrefilled()) {
                    .ready => {},
                    .finished => |term| {
                        if (term.reason == .failed) {
                            stream.finish(.{ .failed = .{
                                .diag_kind = .failed,
                                .terminal = term,
                            } });
                            return;
                        }
                    },
                    .client_disconnected => {
                        const term = gen.cancelAndDrain();
                        stream.finish(.{ .disconnected = term });
                        return;
                    },
                }
                const echo_prompt_lps = gen.promptLogprobs();
                if (echo_lp_tokens.len > 1 and echo_prompt_lps.len != echo_lp_tokens.len - 1) {
                    const term = gen.cancelAndDrain();
                    stream.finish(.{ .failed = .{
                        .diag_kind = .failed,
                        .terminal = term,
                    } });
                    return;
                }
                emitCompletionEchoDelta(&stream, tok, echo_text, echo_lp_tokens, echo_prompt_lps) catch |err| {
                    stream.finish(if (err == error.WriteFailed)
                        .{ .disconnected = null }
                    else
                        .{ .failed = .{ .diag_kind = .failed } });
                    return;
                };
            } else {
                emitCompletionDelta(&stream, tok, echo_text, null, 0) catch |err| {
                    stream.finish(if (err == error.WriteFailed)
                        .{ .disconnected = null }
                    else
                        .{ .failed = .{ .diag_kind = .failed } });
                    return;
                };
            }
            initial_emitted += echo_text.len;
        }

        const emitter: CompletionSseEmitter = .{
            .stream = &stream,
            .tok = tok,
        };
        switch (drainStream(resp_arena, &gen, tok, resp_stops, initial_emitted, null, &stream, emitter)) {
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

    const prefix = if (req_echo) echo_text else "";
    const collected = switch (collectNonStreaming(resp_arena, &gen, tok, resp_stops, prefix, null)) {
        .ok => |c| c,
        .err => |e| {
            respondError(req, resp_arena, e);
            return;
        },
        .disconnected => {
            gen.leaveIncomplete(req);
            return;
        },
    };

    if (want_prompt_logprobs and echo_lp_tokens.len > 1) {
        const got_plps = gen.promptLogprobs().len;
        // Legacy dump-only engines (e.g. --prompt-logits-dump without inline .prefilled logprobs)
        // emit 0 prompt logprobs; keep 200 + null prompt entries in dump mode, while still failing
        // closed on any partial count (and on 0 when dump mode is off).
        const allow_zero_dump_only = prompt_logits_dump_enabled and got_plps == 0;
        if (!allow_zero_dump_only and got_plps != echo_lp_tokens.len - 1) {
            respondError(req, resp_arena, .{
                .status = .internal_server_error,
                .message = "engine returned incomplete prompt logprobs",
                .err_type = "server_error",
            });
            return;
        }
    }

    var aw: std.Io.Writer.Allocating = .init(resp_arena);
    const w = &aw.writer;
    const json_ok = blk: {
        w.writeAll("{\"id\":") catch break :blk false;
        std.json.Stringify.encodeJsonString(cmpl_id, .{}, w) catch break :blk false;
        w.print(",\"object\":\"text_completion\",\"created\":{d},\"model\":", .{created}) catch break :blk false;
        std.json.Stringify.encodeJsonString(resp_model, .{}, w) catch break :blk false;
        w.writeAll(",\"choices\":[{\"text\":") catch break :blk false;
        std.json.Stringify.encodeJsonString(collected.text, .{}, w) catch break :blk false;
        w.writeAll(",\"index\":0,\"logprobs\":") catch break :blk false;
        if (req_logprobs > 0) {
            const echo_prompt_lps: []const stream_bridge.LogprobSnapshot = if (req_echo) gen.promptLogprobs() else &.{};
            writeCompletionLogprobsJson(resp_arena, w, tok, echo_lp_tokens, echo_prompt_lps, collected.logprobs, collected.offsets) catch break :blk false;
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
    if (!json_ok) {
        respondError(req, resp_arena, .{ .status = .internal_server_error, .message = "out of memory formatting response", .err_type = "server_error" });
        return;
    }

    const payload = aw.toOwnedSlice() catch {
        respondError(req, resp_arena, .{ .status = .internal_server_error, .message = "out of memory formatting response", .err_type = "server_error" });
        return;
    };
    respondJson(req, .ok, payload) catch {};
}

test "error-path: dupeStopsAlloc, extractKnownRawFields, parseRawFieldValue, parsePromptRaw" {
    const qsgate = @import("qsgate");
    const runs = try qsgate.run(struct {
        fn go(a: Allocator) !void {
            var arena = std.heap.ArenaAllocator.init(a);
            defer arena.deinit();
            const aa = arena.allocator();

            const stops = try dupeStopsAlloc(aa, &.{ "a", "b" });
            try std.testing.expectEqual(@as(usize, 2), stops.len);

            const keys = [_][]const u8{ "model", "prompt" };
            var vals: [keys.len]?[]const u8 = undefined;
            const err = try extractKnownRawFields(aa, "{\"model\":\"m\",\"extra\":[1,2],\"prompt\":[1,2,3]}", &keys, &vals);
            try std.testing.expect(err == null);

            const mv = try parseRawFieldValue(aa, vals[0].?);
            try std.testing.expectEqualStrings("m", mv.string);

            const pr = try parsePromptRaw(aa, vals[1].?, 100);
            try std.testing.expect(pr == .ok);
            try std.testing.expectEqualSlices(u32, &.{ 1, 2, 3 }, pr.ok.tokens);
        }
    }.go, .{});
    try std.testing.expect(runs >= 2);
}
