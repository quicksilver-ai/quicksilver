// SPDX-License-Identifier: Apache-2.0

//! Single-owner tool-call dialect detection, parsing, schema coercion, and streaming gate
//! for `POST /v1/chat/completions` (#1668).
//!
//! Supported dialects (derived from the loaded chat template):
//! - `.qwen`: Qwen XML (`<tool_call><function=NAME><parameter=K>V</parameter></function></tool_call>`)
//!   and Hermes JSON (`<tool_call>{"name":...,"arguments":...}</tool_call>`).
//! - `.muse`: Muse ATEM (`<atem:function_calls><atem:invoke name="..."><atem:parameter name="...">V</atem:parameter></atem:invoke></atem:function_calls>`).
//! - `.inkling`: Inkling (`NAME<|content_invoke_tool_json|>{"name":...,"args":{...}}<|end_message|>`).
//! - `.none`: Unknown template — tool-call parsing stays off and model output remains plain text.
//!
//! Streaming and non-streaming both drive `ChatToolStreamGate` + `parseToolCallsForRequest`
//! so both surfaces produce identical `(content, tool_calls, finish_reason)` results while
//! holding normal prose only from a real dialect opener prefix on (bounded by opener length).

const std = @import("std");

const Allocator = std.mem.Allocator;

pub const INKLING_INVOKE_TAG = "<|content_invoke_tool_json|>";
pub const INKLING_END_TAG = "<|end_message|>";
pub const INKLING_MODEL_TAG = "<|message_model|>";
pub const INKLING_TEXT_TAG = "<|content_text|>";
pub const INKLING_THINKING_TAG = "<|content_thinking|>";

pub const MUSE_START_TAG = "<|start|>";
pub const MUSE_MSG_TAG = "<|message|>";
pub const MUSE_EOM_TAG = "<|eom|>";
pub const MUSE_EOT_TAG = "<|eot|>";

pub const ATEM_FUNC_CALLS_OPEN = "<atem:function_calls>";
pub const ATEM_INVOKE_OPEN = "<atem:invoke";
pub const ATEM_INVOKE_CLOSE = "</atem:invoke>";
pub const ATEM_PARAM_OPEN = "<atem:parameter";
pub const ATEM_PARAM_CLOSE = "</atem:parameter>";

pub const ToolDialect = enum {
    none,
    qwen,
    muse,
    inkling,

    pub fn label(self: ToolDialect) []const u8 {
        return switch (self) {
            .none => "off",
            .qwen => "qwen",
            .muse => "muse",
            .inkling => "inkling",
        };
    }

    /// Startup report value (`qsrv: start tool_calls=...`).
    pub fn startupLabel(self: ToolDialect, has_template: bool) []const u8 {
        if (!has_template) return "off (no template)";
        return switch (self) {
            .none => "off (unknown template)",
            .qwen => "qwen",
            .muse => "muse",
            .inkling => "inkling",
        };
    }

    /// Maximum opener prefix length held by `ChatToolStreamGate` on ordinary prose containing
    /// `<` or `[` (used to pin streaming latency bounds in unit tests).
    pub fn maxProseOpenerHold(self: ToolDialect) usize {
        return switch (self) {
            .none => 0,
            .qwen => "<tool_call>".len, // 11 bytes (also covers "<function=")
            .muse => MUSE_MSG_TAG.len, // 11 bytes (covers "<atem:" and Muse markers)
            .inkling => INKLING_INVOKE_TAG.len, // 28 bytes (covers Inkling markers)
        };
    }
};

/// Detect the tool-call dialect directly from the loaded Jinja chat template source.
/// Unknown templates return `.none` so tool-call parsing stays off (fail-closed).
pub fn detectDialect(template_source: []const u8) ToolDialect {
    if (std.mem.indexOf(u8, template_source, INKLING_INVOKE_TAG) != null) return .inkling;
    if (std.mem.indexOf(u8, template_source, ATEM_INVOKE_OPEN) != null or
        std.mem.indexOf(u8, template_source, ATEM_FUNC_CALLS_OPEN) != null)
    {
        return .muse;
    }
    if (std.mem.indexOf(u8, template_source, "<tool_call>") != null) return .qwen;
    return .none;
}

/// Special-token strings that must pass through `ChatReasoningSplitter` when `has_tools == true`
/// and `dialect != .none`, even if `tokenizer.json` marks them `special: true`.
pub fn dialectPassthroughMarkers(dialect: ToolDialect) []const []const u8 {
    return switch (dialect) {
        .none => &.{},
        .qwen => &.{ "<tool_call>", "</tool_call>" },
        .muse => &.{ MUSE_START_TAG, MUSE_MSG_TAG, MUSE_EOM_TAG, MUSE_EOT_TAG },
        .inkling => &.{
            INKLING_INVOKE_TAG,
            INKLING_END_TAG,
            INKLING_MODEL_TAG,
            INKLING_TEXT_TAG,
            INKLING_THINKING_TAG,
        },
    };
}

pub const ParsedToolCall = struct {
    name: []const u8,
    arguments: []const u8,
    inferred: bool = false,
};

pub const FormattedToolCall = struct {
    id: []const u8,
    name: []const u8,
    arguments: []const u8,
};

/// Preserve `"length"` when a generation was truncated by `max_tokens`, even if a partial
/// tool call was salvaged (`NAME + {}`); otherwise return `"tool_calls"`.
pub fn toolCallFinishReason(pre_parse: []const u8) []const u8 {
    return if (std.mem.eql(u8, pre_parse, "length")) "length" else "tool_calls";
}

/// Format OpenAI non-streaming `"tool_calls":[...]` array JSON (without the leading key).
pub fn writeToolCallsArrayJson(w: *std.Io.Writer, calls: []const FormattedToolCall) !void {
    try w.writeByte('[');
    for (calls, 0..) |tc, i| {
        if (i > 0) try w.writeByte(',');
        try w.writeAll("{\"id\":");
        try std.json.Stringify.encodeJsonString(tc.id, .{}, w);
        try w.writeAll(",\"type\":\"function\",\"function\":{\"name\":");
        try std.json.Stringify.encodeJsonString(tc.name, .{}, w);
        try w.writeAll(",\"arguments\":");
        try std.json.Stringify.encodeJsonString(tc.arguments, .{}, w);
        try w.writeAll("}}");
    }
    try w.writeByte(']');
}

/// Format OpenAI streaming `"delta":{"tool_calls":[...]}` array JSON for a single tool call.
pub fn writeStreamToolCallDeltaJson(w: *std.Io.Writer, index: usize, tc: FormattedToolCall) !void {
    try w.print("[{{\"index\":{d},\"id\":", .{index});
    try std.json.Stringify.encodeJsonString(tc.id, .{}, w);
    try w.writeAll(",\"type\":\"function\",\"function\":{\"name\":");
    try std.json.Stringify.encodeJsonString(tc.name, .{}, w);
    try w.writeAll(",\"arguments\":");
    try std.json.Stringify.encodeJsonString(tc.arguments, .{}, w);
    try w.writeAll("}}]");
}

// ── Shared JSON & Identifier Helpers ────────────────────────────────────────

fn isPlausibleParamName(name: []const u8) bool {
    if (name.len == 0 or name.len > 128) return false;
    for (name) |c| {
        if (c <= ' ' or c == 0x7f or c == '<' or c == '>' or c == '=' or c == '"' or c == '\'' or c == '\\') {
            return false;
        }
    }
    return true;
}

/// Strict RFC 8259 JSON literal check (`true`, `false`, `null`, or JSON number grammar).
/// Rejects `Infinity`, `nan`, `+1`, `0755`, `.5`, `5.`.
pub fn isJsonLiteral(s: []const u8) bool {
    if (s.len == 0) return false;
    if (std.mem.eql(u8, s, "true") or std.mem.eql(u8, s, "false") or std.mem.eql(u8, s, "null")) {
        return true;
    }
    var i: usize = 0;
    if (s[i] == '-') {
        i += 1;
        if (i >= s.len) return false;
    }
    if (s[i] == '0') {
        i += 1;
        if (i < s.len and s[i] >= '0' and s[i] <= '9') return false; // no leading zeros (e.g. 0755)
    } else if (s[i] >= '1' and s[i] <= '9') {
        i += 1;
        while (i < s.len and s[i] >= '0' and s[i] <= '9') i += 1;
    } else {
        return false;
    }
    if (i < s.len and s[i] == '.') {
        i += 1;
        if (i >= s.len or s[i] < '0' or s[i] > '9') return false;
        while (i < s.len and s[i] >= '0' and s[i] <= '9') i += 1;
    }
    if (i < s.len and (s[i] == 'e' or s[i] == 'E')) {
        i += 1;
        if (i < s.len and (s[i] == '+' or s[i] == '-')) i += 1;
        if (i >= s.len or s[i] < '0' or s[i] > '9') return false;
        while (i < s.len and s[i] >= '0' and s[i] <= '9') i += 1;
    }
    return i == s.len;
}

fn appendJsonString(allocator: Allocator, out: *std.ArrayList(u8), s: []const u8) Allocator.Error!void {
    var aw: std.Io.Writer.Allocating = .init(allocator);
    defer aw.deinit();
    std.json.Stringify.encodeJsonString(s, .{}, &aw.writer) catch return error.OutOfMemory;
    try out.appendSlice(allocator, aw.written());
}

pub fn inklingIsNameChar(c: u8) bool {
    return std.ascii.isAlphanumeric(c) or c == '_' or c == '.' or c == '-';
}

pub fn inklingTrailingNameRun(text: []const u8, end: usize) []const u8 {
    var start = end;
    while (start > 0 and inklingIsNameChar(text[start - 1])) start -= 1;
    return text[start..end];
}

fn museIsRecipientChar(c: u8) bool {
    return std.ascii.isAlphanumeric(c) or c == '_' or c == '-' or c == '.';
}

/// Extract an XML attribute `attr="val"` or `attr='val'` from an opening tag slice.
fn xmlAttr(seg: []const u8, attr: []const u8) ?[]const u8 {
    var pos: usize = 0;
    while (std.mem.indexOfPos(u8, seg, pos, attr)) |at| {
        const after_name = at + attr.len;
        if (at > 0 and !std.ascii.isWhitespace(seg[at - 1])) {
            pos = after_name;
            continue;
        }
        var i = after_name;
        while (i < seg.len and (seg[i] == ' ' or seg[i] == '\t')) i += 1;
        if (i >= seg.len or seg[i] != '=') {
            pos = after_name;
            continue;
        }
        i += 1;
        while (i < seg.len and (seg[i] == ' ' or seg[i] == '\t')) i += 1;
        if (i >= seg.len) return null;
        const quote = seg[i];
        if (quote != '"' and quote != '\'') {
            pos = i;
            continue;
        }
        const val_start = i + 1;
        const val_end = std.mem.indexOfScalarPos(u8, seg, val_start, quote) orelse return null;
        return seg[val_start..val_end];
    }
    return null;
}

/// Return the substring covering the first string/escape-aware balanced `{...}` object.
pub fn balancedJsonObject(content: []const u8) ?[]const u8 {
    const start = std.mem.indexOfScalar(u8, content, '{') orelse return null;
    var depth: i32 = 0;
    var in_string = false;
    var escape = false;
    var i: usize = start;
    while (i < content.len) : (i += 1) {
        const c = content[i];
        if (escape) {
            escape = false;
            continue;
        }
        if (in_string) {
            if (c == '\\') {
                escape = true;
            } else if (c == '"') {
                in_string = false;
            }
            continue;
        }
        switch (c) {
            '"' => in_string = true,
            '{' => depth += 1,
            '}' => {
                depth -= 1;
                if (depth == 0) return content[start .. i + 1];
                if (depth < 0) return null;
            },
            else => {},
        }
    }
    return null;
}

fn balancedJsonArray(content: []const u8) ?[]const u8 {
    const trimmed = std.mem.trim(u8, content, " \t\n\r");
    if (trimmed.len == 0 or trimmed[0] != '[') return null;
    var depth: i32 = 0;
    var in_string = false;
    var escape = false;
    for (trimmed, 0..) |c, i| {
        if (escape) {
            escape = false;
            continue;
        }
        if (in_string) {
            if (c == '\\') {
                escape = true;
            } else if (c == '"') {
                in_string = false;
            }
            continue;
        }
        switch (c) {
            '"' => in_string = true,
            '[', '{' => depth += 1,
            ']', '}' => {
                depth -= 1;
                if (depth == 0) return trimmed[0 .. i + 1];
                if (depth < 0) return null;
            },
            else => {},
        }
    }
    return null;
}

fn unwrapDoubleBraces(s: []const u8) []const u8 {
    if (s.len >= 4 and std.mem.startsWith(u8, s, "{{") and std.mem.endsWith(u8, s, "}}")) {
        return s[1 .. s.len - 1];
    }
    return s;
}

/// Extract a depth-1 `"name"` string value from an unbalanced JSON object (truncated mid-body).
fn truncatedJsonCallName(content: []const u8) ?[]const u8 {
    const t = std.mem.trimStart(u8, content, " \t\n\r");
    if (t.len == 0 or t[0] != '{') return null;
    var depth: usize = 0;
    var i: usize = 0;
    while (i < t.len) {
        const c = t[i];
        switch (c) {
            '{' => {
                depth += 1;
                i += 1;
            },
            '}' => {
                if (depth == 0) return null;
                depth -= 1;
                i += 1;
                if (depth == 0) return null;
            },
            '"' => {
                const str_start = i + 1;
                i += 1;
                var esc = false;
                while (i < t.len) : (i += 1) {
                    if (esc) {
                        esc = false;
                        continue;
                    }
                    if (t[i] == '\\') {
                        esc = true;
                        continue;
                    }
                    if (t[i] == '"') break;
                }
                if (i >= t.len) return null;
                const key = t[str_start..i];
                i += 1;
                if (depth == 1 and std.mem.eql(u8, key, "name")) {
                    var j = i;
                    while (j < t.len and (t[j] == ' ' or t[j] == '\t' or t[j] == '\n' or t[j] == '\r')) j += 1;
                    if (j < t.len and t[j] == ':') {
                        j += 1;
                        while (j < t.len and (t[j] == ' ' or t[j] == '\t' or t[j] == '\n' or t[j] == '\r')) j += 1;
                        if (j < t.len and t[j] == '"') {
                            const v_start = j + 1;
                            var k = v_start;
                            var vesc = false;
                            while (k < t.len) : (k += 1) {
                                if (vesc) {
                                    vesc = false;
                                    continue;
                                }
                                if (t[k] == '\\') {
                                    vesc = true;
                                    continue;
                                }
                                if (t[k] == '"') {
                                    const name = t[v_start..k];
                                    return if (name.len > 0) name else null;
                                }
                            }
                            return null;
                        }
                    }
                }
            },
            else => i += 1,
        }
    }
    return null;
}

// ── Loose JSON Repair (matching mlx-serve@22aff56d) ─────────────────────────

const LooseStringCtx = enum { key, object_value, array_value };
const LooseError = error{ Malformed, OutOfMemory };
const LOOSE_MAX_DEPTH: usize = 32;

fn looseSkipWs(body: []const u8, start: usize) usize {
    var i = start;
    while (i < body.len) : (i += 1) {
        switch (body[i]) {
            ' ', '\t', '\n', '\r' => {},
            else => break,
        }
    }
    return i;
}

fn looseSkipWsCommas(body: []const u8, start: usize) usize {
    var i = start;
    while (i < body.len) : (i += 1) {
        switch (body[i]) {
            ' ', '\t', '\n', '\r', ',' => {},
            else => break,
        }
    }
    return i;
}

fn looseIsHex4(s: []const u8) bool {
    if (s.len != 4) return false;
    for (s) |c| {
        const ok = (c >= '0' and c <= '9') or (c >= 'a' and c <= 'f') or (c >= 'A' and c <= 'F');
        if (!ok) return false;
    }
    return true;
}

fn looseEmitObject(
    allocator: Allocator,
    out: *std.ArrayList(u8),
    body: []const u8,
    start: usize,
    depth: usize,
) LooseError!usize {
    if (depth > LOOSE_MAX_DEPTH) return error.Malformed;
    var i = looseSkipWs(body, start);
    if (i >= body.len or body[i] != '{') return error.Malformed;
    i += 1;
    try out.append(allocator, '{');
    var first = true;
    while (true) {
        i = looseSkipWsCommas(body, i);
        if (i >= body.len) return error.Malformed;
        if (body[i] == '}') {
            try out.append(allocator, '}');
            return i + 1;
        }
        if (body[i] != '"') return error.Malformed;
        if (!first) try out.append(allocator, ',');
        first = false;
        i = try looseEmitString(allocator, out, body, i, .key);
        i = looseSkipWs(body, i);
        if (i >= body.len or body[i] != ':') return error.Malformed;
        i += 1;
        try out.append(allocator, ':');
        i = try looseEmitValue(allocator, out, body, i, depth, .object_value);
    }
}

fn looseEmitArray(
    allocator: Allocator,
    out: *std.ArrayList(u8),
    body: []const u8,
    start: usize,
    depth: usize,
) LooseError!usize {
    if (depth > LOOSE_MAX_DEPTH) return error.Malformed;
    var i = looseSkipWs(body, start);
    if (i >= body.len or body[i] != '[') return error.Malformed;
    i += 1;
    try out.append(allocator, '[');
    var first = true;
    while (true) {
        i = looseSkipWsCommas(body, i);
        if (i >= body.len) return error.Malformed;
        if (body[i] == ']') {
            try out.append(allocator, ']');
            return i + 1;
        }
        if (!first) try out.append(allocator, ',');
        first = false;
        i = try looseEmitValue(allocator, out, body, i, depth, .array_value);
    }
}

fn looseEmitValue(
    allocator: Allocator,
    out: *std.ArrayList(u8),
    body: []const u8,
    start: usize,
    depth: usize,
    str_ctx: LooseStringCtx,
) LooseError!usize {
    const i = looseSkipWs(body, start);
    if (i >= body.len) return error.Malformed;
    return switch (body[i]) {
        '"' => try looseEmitString(allocator, out, body, i, str_ctx),
        '{' => try looseEmitObject(allocator, out, body, i, depth + 1),
        '[' => try looseEmitArray(allocator, out, body, i, depth + 1),
        else => try looseEmitScalar(allocator, out, body, i),
    };
}

fn looseEmitScalar(
    allocator: Allocator,
    out: *std.ArrayList(u8),
    body: []const u8,
    start: usize,
) LooseError!usize {
    var i = start;
    while (i < body.len) : (i += 1) {
        switch (body[i]) {
            ',', '}', ']', ' ', '\t', '\n', '\r' => break,
            else => try out.append(allocator, body[i]),
        }
    }
    if (i == start) return error.Malformed;
    return i;
}

fn looseEmitString(
    allocator: Allocator,
    out: *std.ArrayList(u8),
    body: []const u8,
    start: usize,
    ctx: LooseStringCtx,
) LooseError!usize {
    try out.append(allocator, '"');
    var i = start + 1;
    while (i < body.len) {
        const c = body[i];
        if (c == '\\') {
            if (i + 1 >= body.len) {
                try out.appendSlice(allocator, "\\\\");
                i += 1;
                continue;
            }
            const n = body[i + 1];
            switch (n) {
                '"', '\\', '/', 'b', 'f', 'n', 'r', 't' => {
                    try out.append(allocator, '\\');
                    try out.append(allocator, n);
                    i += 2;
                },
                'u' => {
                    if (i + 6 <= body.len and looseIsHex4(body[i + 2 .. i + 6])) {
                        try out.appendSlice(allocator, body[i .. i + 6]);
                        i += 6;
                    } else {
                        try out.appendSlice(allocator, "\\\\");
                        i += 1;
                    }
                },
                else => {
                    try out.appendSlice(allocator, "\\\\");
                    i += 1;
                },
            }
            continue;
        }
        if (c == '"') {
            const j = looseSkipWs(body, i + 1);
            const is_close = switch (ctx) {
                .key => j < body.len and body[j] == ':',
                .object_value => j >= body.len or body[j] == ',' or body[j] == '}',
                .array_value => j >= body.len or body[j] == ',' or body[j] == ']',
            };
            if (is_close) {
                try out.append(allocator, '"');
                return i + 1;
            }
            try out.appendSlice(allocator, "\\\"");
            i += 1;
            continue;
        }
        if (c < 0x20) {
            switch (c) {
                '\n' => try out.appendSlice(allocator, "\\n"),
                '\t' => try out.appendSlice(allocator, "\\t"),
                '\r' => try out.appendSlice(allocator, "\\r"),
                0x08 => try out.appendSlice(allocator, "\\b"),
                0x0c => try out.appendSlice(allocator, "\\f"),
                else => {
                    var buf: [6]u8 = undefined;
                    const esc = std.fmt.bufPrint(&buf, "\\u{x:0>4}", .{c}) catch unreachable;
                    try out.appendSlice(allocator, esc);
                },
            }
            i += 1;
            continue;
        }
        try out.append(allocator, c);
        i += 1;
    }
    try out.append(allocator, '"');
    return i;
}

fn looseRepairToolCallJson(allocator: Allocator, text: []const u8) Allocator.Error!?[]u8 {
    const trimmed = std.mem.trim(u8, text, " \t\r\n");
    const obj_start = std.mem.indexOfScalar(u8, trimmed, '{') orelse return null;
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(allocator);
    _ = looseEmitObject(allocator, &out, trimmed, obj_start, 0) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        error.Malformed => {
            out.deinit(allocator);
            return null;
        },
    };
    return try out.toOwnedSlice(allocator);
}

fn looseRepairContainer(allocator: Allocator, text: []const u8) Allocator.Error!?[]u8 {
    const trimmed = std.mem.trim(u8, text, " \t\r\n");
    if (trimmed.len == 0 or (trimmed[0] != '[' and trimmed[0] != '{')) return null;
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(allocator);
    _ = looseEmitValue(allocator, &out, trimmed, 0, 0, .object_value) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        error.Malformed => {
            out.deinit(allocator);
            return null;
        },
    };
    return try out.toOwnedSlice(allocator);
}

fn parseLooseJsonObject(allocator: Allocator, text: []const u8) Allocator.Error!?std.json.Parsed(std.json.Value) {
    const repaired = (try looseRepairToolCallJson(allocator, text)) orelse return null;
    defer allocator.free(repaired);
    const reparsed = std.json.parseFromSlice(std.json.Value, allocator, repaired, .{}) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        else => return null,
    };
    if (reparsed.value != .object) {
        reparsed.deinit();
        return null;
    }
    return reparsed;
}

fn completeUnbalancedJsonObject(allocator: Allocator, content: []const u8) Allocator.Error!?[]u8 {
    const trimmed = std.mem.trim(u8, content, " \t\n\r");
    if (trimmed.len == 0 or trimmed[0] != '{') return null;
    var stack: [16]u8 = undefined;
    var depth: usize = 0;
    var in_string = false;
    var escape = false;
    for (trimmed) |c| {
        if (escape) {
            escape = false;
            continue;
        }
        if (in_string) {
            if (c == '\\') {
                escape = true;
            } else if (c == '"') {
                in_string = false;
            }
            continue;
        }
        switch (c) {
            '"' => in_string = true,
            '{' => {
                if (depth == stack.len) return null;
                stack[depth] = '}';
                depth += 1;
            },
            '[' => {
                if (depth == stack.len) return null;
                stack[depth] = ']';
                depth += 1;
            },
            '}', ']' => {
                if (depth == 0 or stack[depth - 1] != c) return null;
                depth -= 1;
                if (depth == 0) return null;
            },
            else => {},
        }
    }
    if (in_string or depth == 0) return null;
    const out = try allocator.alloc(u8, trimmed.len + depth);
    @memcpy(out[0..trimmed.len], trimmed);
    var i: usize = 0;
    while (i < depth) : (i += 1) {
        out[trimmed.len + i] = stack[depth - 1 - i];
    }
    return out;
}

fn repairFlatBraceToolCallJson(allocator: Allocator, text: []const u8) Allocator.Error!?[]u8 {
    const trimmed = std.mem.trim(u8, text, " \t\n\r");
    if (trimmed.len < 4 or trimmed[0] != '{') return null;
    const name_at = std.mem.indexOf(u8, trimmed, "\"name\"") orelse return null;
    var p = name_at + 6;
    while (p < trimmed.len and (trimmed[p] == ' ' or trimmed[p] == '\t')) p += 1;
    if (p >= trimmed.len or trimmed[p] != ':') return null;
    p += 1;
    while (p < trimmed.len and (trimmed[p] == ' ' or trimmed[p] == '\t')) p += 1;
    if (p >= trimmed.len or trimmed[p] != '"') return null;
    p += 1;
    while (p < trimmed.len and trimmed[p] != '"') {
        if (trimmed[p] == '\\' and p + 1 < trimmed.len) p += 2 else p += 1;
    }
    if (p >= trimmed.len) return null;
    p += 1;
    while (p < trimmed.len and (trimmed[p] == ' ' or trimmed[p] == '\t' or trimmed[p] == '\n')) p += 1;
    if (p >= trimmed.len or trimmed[p] != ',') return null;
    p += 1;
    while (p < trimmed.len and (trimmed[p] == ' ' or trimmed[p] == '\t' or trimmed[p] == '\n')) p += 1;
    if (p >= trimmed.len or trimmed[p] != '{') return null;
    return try std.fmt.allocPrint(allocator, "{s}\"arguments\":{s}", .{ trimmed[0..p], trimmed[p..] });
}

fn repairUnquotedArgsKey(allocator: Allocator, text: []const u8) Allocator.Error!?[]u8 {
    const trimmed = std.mem.trim(u8, text, " \t\n\r");
    const candidates = [_][]const u8{ ", arguments\":", ",arguments\":", ", parameters\":", ",parameters\":" };
    for (candidates) |needle| {
        if (std.mem.indexOf(u8, trimmed, needle)) |at| {
            var p = at + 1;
            while (p < trimmed.len and (trimmed[p] == ' ' or trimmed[p] == '\t')) p += 1;
            return try std.fmt.allocPrint(allocator, "{s}\"{s}", .{ trimmed[0..p], trimmed[p..] });
        }
    }
    return null;
}

fn repairBrokenToolCallJson(allocator: Allocator, text: []const u8) Allocator.Error!?[]u8 {
    if (try repairFlatBraceToolCallJson(allocator, text)) |s| return s;
    if (try repairUnquotedArgsKey(allocator, text)) |s| return s;
    return null;
}

fn tryParseJsonToolCall(allocator: Allocator, text: []const u8) Allocator.Error!?ParsedToolCall {
    var parsed = std.json.parseFromSlice(std.json.Value, allocator, text, .{}) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        else => blk: {
            if (try repairBrokenToolCallJson(allocator, text)) |repaired| {
                defer allocator.free(repaired);
                if (std.json.parseFromSlice(std.json.Value, allocator, repaired, .{})) |reparsed| {
                    break :blk reparsed;
                } else |rerr| switch (rerr) {
                    error.OutOfMemory => return error.OutOfMemory,
                    else => {},
                }
            }
            if (try looseRepairToolCallJson(allocator, text)) |repaired| {
                defer allocator.free(repaired);
                if (std.json.parseFromSlice(std.json.Value, allocator, repaired, .{})) |reparsed| {
                    break :blk reparsed;
                } else |rerr| switch (rerr) {
                    error.OutOfMemory => return error.OutOfMemory,
                    else => {},
                }
            }
            const completed = (try completeUnbalancedJsonObject(allocator, text)) orelse return null;
            defer allocator.free(completed);
            const reparsed = std.json.parseFromSlice(std.json.Value, allocator, completed, .{}) catch |rerr| switch (rerr) {
                error.OutOfMemory => return error.OutOfMemory,
                else => return null,
            };
            break :blk reparsed;
        },
    };
    defer parsed.deinit();

    if (parsed.value != .object) return null;
    var obj = parsed.value.object;

    var depth: u8 = 0;
    while (depth < 4) : (depth += 1) {
        const nv = obj.get("name") orelse return null;
        switch (nv) {
            .string => break,
            .object => |inner| obj = inner,
            else => return null,
        }
    }

    const name_val = obj.get("name") orelse return null;
    if (name_val != .string or name_val.string.len == 0) return null;

    const args_str: []u8 = blk: {
        if (obj.get("arguments") orelse obj.get("parameters")) |args_val| {
            break :blk switch (args_val) {
                .object => try std.json.Stringify.valueAlloc(allocator, args_val, .{}),
                .string => |s| try allocator.dupe(u8, s),
                else => return null,
            };
        }
        var flat_map: std.json.ObjectMap = .empty;
        defer flat_map.deinit(allocator);
        var it = obj.iterator();
        while (it.next()) |entry| {
            const k = entry.key_ptr.*;
            if (std.mem.eql(u8, k, "name") or std.mem.eql(u8, k, "id") or std.mem.eql(u8, k, "type")) {
                continue;
            }
            try flat_map.put(allocator, k, entry.value_ptr.*);
        }
        if (flat_map.count() == 0) return null;
        break :blk try std.json.Stringify.valueAlloc(allocator, std.json.Value{ .object = flat_map }, .{});
    };
    errdefer allocator.free(args_str);

    const name_owned = try allocator.dupe(u8, name_val.string);
    return .{
        .name = name_owned,
        .arguments = args_str,
    };
}

fn appendJsonToolCallArray(
    allocator: Allocator,
    arr_text: []const u8,
    calls: *std.ArrayList(ParsedToolCall),
) Allocator.Error!bool {
    const parsed = std.json.parseFromSlice(std.json.Value, allocator, arr_text, .{}) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        else => return false,
    };
    defer parsed.deinit();
    if (parsed.value != .array or parsed.value.array.items.len == 0) return false;

    var pending: std.ArrayList(ParsedToolCall) = .empty;
    defer {
        for (pending.items) |tc| {
            allocator.free(tc.name);
            allocator.free(tc.arguments);
        }
        pending.deinit(allocator);
    }

    for (parsed.value.array.items) |item| {
        if (item != .object) return false;
        const item_text = try std.json.Stringify.valueAlloc(allocator, item, .{});
        defer allocator.free(item_text);
        const tc = (try tryParseJsonToolCall(allocator, item_text)) orelse return false;
        errdefer {
            allocator.free(tc.name);
            allocator.free(tc.arguments);
        }
        try pending.append(allocator, tc);
    }
    try calls.appendSlice(allocator, pending.items);
    pending.clearRetainingCapacity();
    return true;
}

// ── Dialect 1: Qwen (XML <function=...> + Hermes JSON <tool_call>{...}) ─────

/// Strip at most ONE framing newline (`\r\n` or `\n`) on each side of a Hermes/Qwen XML
/// parameter value, preserving all inner indentation, trailing spaces, and extra blank lines.
pub fn stripHermesValueFraming(raw: []const u8) []const u8 {
    var v = raw;
    if (std.mem.startsWith(u8, v, "\r\n")) {
        v = v[2..];
    } else if (std.mem.startsWith(u8, v, "\n")) {
        v = v[1..];
    }
    if (std.mem.endsWith(u8, v, "\r\n")) {
        v = v[0 .. v.len - 2];
    } else if (std.mem.endsWith(u8, v, "\n")) {
        v = v[0 .. v.len - 1];
    }
    return v;
}

fn hermesValueEnd(body: []const u8, val_start: usize) ?usize {
    const bound = std.mem.indexOfPos(u8, body, val_start, "<parameter=") orelse body.len;
    var best: ?usize = null;
    var i = val_start;
    while (std.mem.indexOfPos(u8, body, i, "</parameter>")) |at| {
        if (at >= bound) break;
        best = at;
        i = at + 1;
    }
    return best orelse std.mem.indexOfPos(u8, body, val_start, "</parameter>");
}

fn hermesParamSpanEnclosing(body: []const u8, at: usize) ?usize {
    const open = std.mem.lastIndexOf(u8, body[0..at], "<parameter=") orelse return null;
    const gt = std.mem.indexOfScalarPos(u8, body, open, '>') orelse return null;
    if (gt >= at) return null;
    const end = hermesValueEnd(body, gt + 1) orelse return null;
    if (end <= at) return null;
    return end + "</parameter>".len;
}

fn hermesSpecialOpenerRepair(allocator: Allocator, body: []const u8) Allocator.Error!?[]u8 {
    if (std.mem.indexOf(u8, body, "<function=") != null) return null;
    const fn_at = std.mem.indexOf(u8, body, "function=") orelse return null;
    if (fn_at < 4 or !std.mem.endsWith(u8, body[0..fn_at], "|>")) return null;
    const open = std.mem.lastIndexOf(u8, body[0..fn_at], "<|") orelse return null;
    if (std.mem.indexOfAny(u8, body[open + 2 .. fn_at - 2], " \t\r\n<>") != null) return null;
    const out = try allocator.alloc(u8, body.len - (fn_at - open) + 1);
    @memcpy(out[0..open], body[0..open]);
    out[open] = '<';
    @memcpy(out[open + 1 ..], body[fn_at..]);
    return out;
}

fn hermesCollapsedOpenerRepair(allocator: Allocator, body: []const u8) Allocator.Error!?[]u8 {
    const tag = "<parameter=";
    if (std.mem.indexOf(u8, body, "<function=") != null) return null;
    const lead = std.mem.trimStart(u8, body, " \t\r\n");
    if (!std.mem.startsWith(u8, lead, tag)) return null;
    const open = body.len - lead.len;
    const gt = std.mem.indexOfAnyPos(u8, body, open + tag.len, ">\n\r<") orelse return null;
    if (body[gt] != '>') return null;
    if (!std.mem.startsWith(u8, std.mem.trimStart(u8, body[gt + 1 ..], " \t\r\n"), tag)) return null;
    return try std.mem.concat(allocator, u8, &.{ body[0..open], "<function=", body[open + tag.len ..] });
}

const HermesOpener = union(enum) {
    unresolved,
    empty: usize,
    named: struct { name: []const u8, body_start: usize },
};

fn classifyHermesOpener(text: []const u8, after_eq: usize) HermesOpener {
    var name_start = after_eq;
    while (name_start < text.len and std.ascii.isWhitespace(text[name_start])) name_start += 1;
    const name_end = std.mem.indexOfAnyPos(u8, text, name_start, ">\n\r<") orelse return .unresolved;
    const fn_name = std.mem.trim(u8, text[name_start..name_end], " \t");
    if (fn_name.len == 0) return .{ .empty = name_end };
    return .{ .named = .{
        .name = fn_name,
        .body_start = if (text[name_end] == '>') name_end + 1 else name_end,
    } };
}

fn parseHermesXmlToolCall(allocator: Allocator, block: []const u8) Allocator.Error!?ParsedToolCall {
    const fn_start_tag = "<function=";
    const fn_start = std.mem.indexOf(u8, block, fn_start_tag) orelse return null;
    const fn_info = switch (classifyHermesOpener(block, fn_start + fn_start_tag.len)) {
        .named => |n| n,
        .unresolved, .empty => return null,
    };

    var args_map: std.ArrayList(u8) = .empty;
    defer args_map.deinit(allocator);
    try args_map.append(allocator, '{');

    const fn_body_start = fn_info.body_start;
    const fn_end = blk: {
        var from = fn_body_start;
        while (std.mem.indexOfPos(u8, block, from, "</function>")) |found| {
            if (hermesParamSpanEnclosing(block, found)) |past| {
                from = past;
                continue;
            }
            break :blk found - fn_body_start;
        }
        break :blk block.len - fn_body_start;
    };
    const fn_body = block[fn_body_start .. fn_body_start + fn_end];

    var seen_names: std.ArrayList([]const u8) = .empty;
    defer seen_names.deinit(allocator);

    var param_search: usize = 0;
    var first_param = true;
    while (std.mem.indexOf(u8, fn_body[param_search..], "<parameter=")) |ps| {
        const p_name_start = param_search + ps + "<parameter=".len;
        const p_name_end = std.mem.indexOfScalar(u8, fn_body[p_name_start..], '>') orelse break;
        const p_name = std.mem.trim(u8, fn_body[p_name_start .. p_name_start + p_name_end], " \n");

        if (!isPlausibleParamName(p_name)) {
            param_search = p_name_start;
            continue;
        }

        const p_val_start = p_name_start + p_name_end + 1;
        const p_val_end = (hermesValueEnd(fn_body, p_val_start) orelse break) - p_val_start;
        const p_val = stripHermesValueFraming(fn_body[p_val_start .. p_val_start + p_val_end]);

        var dup = false;
        for (seen_names.items) |seen| {
            if (std.mem.eql(u8, seen, p_name)) {
                dup = true;
                break;
            }
        }
        if (dup) {
            param_search = p_val_start + p_val_end + "</parameter>".len;
            continue;
        }
        try seen_names.append(allocator, p_name);

        if (!first_param) try args_map.append(allocator, ',');
        first_param = false;

        try appendJsonString(allocator, &args_map, p_name);
        try args_map.append(allocator, ':');

        const literal_val = std.mem.trim(u8, p_val, " \t\r\n");
        if (isJsonLiteral(literal_val)) {
            try args_map.appendSlice(allocator, literal_val);
        } else {
            try appendJsonString(allocator, &args_map, p_val);
        }

        param_search = p_val_start + p_val_end + "</parameter>".len;
    }

    try args_map.append(allocator, '}');
    const name_owned = try allocator.dupe(u8, fn_info.name);
    errdefer allocator.free(name_owned);
    const args_owned = try allocator.dupe(u8, args_map.items);
    return .{
        .name = name_owned,
        .arguments = args_owned,
    };
}

/// Strip an explicit text-level `<think>...</think>` prefix if present (defense-in-depth
/// when the tokenizer does not define dedicated `<think>`/`</think>` tokens). Returns `null`
/// if `<think>` was opened and never closed (tool calls inside an unclosed think block never fire).
fn stripTextThinkPrefix(text: []const u8) ?[]const u8 {
    const trimmed = std.mem.trimStart(u8, text, " \t\r\n");
    if (!std.mem.startsWith(u8, trimmed, "<think>")) return text;
    const close = std.mem.indexOf(u8, trimmed["<think>".len..], "</think>") orelse return null;
    return trimmed["<think>".len + close + "</think>".len ..];
}

fn parseQwenToolCalls(
    allocator: Allocator,
    raw_text: []const u8,
    calls: *std.ArrayList(ParsedToolCall),
) Allocator.Error!void {
    const text = stripTextThinkPrefix(raw_text) orelse return;

    var search_pos: usize = 0;
    while (search_pos < text.len) {
        const rel = std.mem.indexOf(u8, text[search_pos..], "<tool_call") orelse break;
        const tag_origin = search_pos + rel;
        const after_prefix = tag_origin + "<tool_call".len;
        if (after_prefix >= text.len) break;

        // Accept `<tool_call>` or `<tool_calls>` (or with whitespace/attributes), never `<tool_called>`.
        var name_end = after_prefix;
        if (text[name_end] == 's') name_end += 1;
        if (name_end >= text.len) break;
        const term = text[name_end];
        if (term != '>' and term != ' ' and term != '\t' and term != '\n' and term != '\r') {
            search_pos = after_prefix;
            continue;
        }
        const gt_rel = std.mem.indexOfScalar(u8, text[name_end..@min(text.len, name_end + 256)], '>') orelse {
            search_pos = after_prefix;
            continue;
        };
        const content_start = name_end + gt_rel + 1;
        const open_name = text[tag_origin + 1 .. name_end];

        var exact_buf: [24]u8 = undefined;
        const exact_close = std.fmt.bufPrint(&exact_buf, "</{s}>", .{open_name}) catch unreachable;

        var close_rel: ?usize = null;
        var close_len: usize = 0;
        {
            const hay = text[content_start..];
            var from: usize = 0;
            while (std.mem.indexOfPos(u8, hay, from, exact_close)) |found| {
                if (hermesParamSpanEnclosing(hay, found)) |past| {
                    from = past;
                    continue;
                }
                close_rel = found;
                close_len = exact_close.len;
                break;
            }
            if (close_rel == null) {
                const alt_close = if (std.mem.eql(u8, open_name, "tool_call")) "</tool_calls>" else "</tool_call>";
                var alt_from: usize = 0;
                while (std.mem.indexOfPos(u8, hay, alt_from, alt_close)) |found| {
                    if (hermesParamSpanEnclosing(hay, found)) |past| {
                        alt_from = past;
                        continue;
                    }
                    close_rel = found;
                    close_len = alt_close.len;
                    break;
                }
            }
        }

        if (close_rel == null) {
            // Unclosed `<tool_call>` (EOS before close tag or max_tokens truncation).
            const tail = text[content_start..];
            const has_fn_tag = std.mem.indexOf(u8, tail, "<function=") != null;
            if (!has_fn_tag) {
                if (balancedJsonObject(tail)) |json_body| {
                    const json_off = @intFromPtr(json_body.ptr) - @intFromPtr(tail.ptr);
                    if (try tryParseJsonToolCall(allocator, json_body)) |tc| {
                        errdefer {
                            allocator.free(tc.name);
                            allocator.free(tc.arguments);
                        }
                        try calls.append(allocator, tc);
                        search_pos = content_start + json_off + json_body.len;
                        continue;
                    }
                }
            }
            if (try parseHermesXmlToolCall(allocator, tail)) |tc| {
                errdefer {
                    allocator.free(tc.name);
                    allocator.free(tc.arguments);
                }
                try calls.append(allocator, tc);
                search_pos = text.len;
                continue;
            }
            if (truncatedJsonCallName(tail)) |name| {
                const name_owned = try allocator.dupe(u8, name);
                errdefer allocator.free(name_owned);
                const args_owned = try allocator.dupe(u8, "{}");
                errdefer allocator.free(args_owned);
                try calls.append(allocator, .{ .name = name_owned, .arguments = args_owned });
                search_pos = text.len;
                continue;
            }
            break;
        }

        const content = std.mem.trim(u8, text[content_start .. content_start + close_rel.?], " \t\n\r");
        const repaired_opener = try hermesSpecialOpenerRepair(allocator, content);
        defer if (repaired_opener) |r| allocator.free(r);
        const collapsed_opener = if (repaired_opener == null) try hermesCollapsedOpenerRepair(allocator, content) else null;
        defer if (collapsed_opener) |r| allocator.free(r);
        const xml_body = repaired_opener orelse collapsed_opener orelse content;

        var parsed_ok = false;
        if (std.mem.indexOf(u8, xml_body, "<function=") != null) {
            if (try parseHermesXmlToolCall(allocator, xml_body)) |tc_val| {
                var tc = tc_val;
                tc.inferred = collapsed_opener != null;
                errdefer {
                    allocator.free(tc.name);
                    allocator.free(tc.arguments);
                }
                try calls.append(allocator, tc);
                parsed_ok = true;
            }
        }
        if (!parsed_ok) {
            if (balancedJsonArray(content)) |arr_slice| {
                if (try appendJsonToolCallArray(allocator, arr_slice, calls)) {
                    parsed_ok = true;
                }
            }
        }
        if (!parsed_ok) {
            const balanced = unwrapDoubleBraces(balancedJsonObject(content) orelse content);
            if (try tryParseJsonToolCall(allocator, balanced)) |tc| {
                errdefer {
                    allocator.free(tc.name);
                    allocator.free(tc.arguments);
                }
                try calls.append(allocator, tc);
                parsed_ok = true;
            }
        }
        if (!parsed_ok) {
            if (try parseHermesXmlToolCall(allocator, content)) |tc| {
                errdefer {
                    allocator.free(tc.name);
                    allocator.free(tc.arguments);
                }
                try calls.append(allocator, tc);
                parsed_ok = true;
            }
        }

        if (parsed_ok) {
            search_pos = content_start + close_rel.? + close_len;
        } else {
            search_pos = content_start;
        }
    }

    // Bare Hermes XML call when the model dropped the opening `<tool_call>` tag.
    if (calls.items.len == 0 and
        std.mem.indexOf(u8, text, "<function=") != null and
        std.mem.indexOf(u8, text, "<parameter=") != null)
    {
        if (try parseHermesXmlToolCall(allocator, text)) |tc| {
            errdefer {
                allocator.free(tc.name);
                allocator.free(tc.arguments);
            }
            try calls.append(allocator, tc);
        }
    }
}

// ── Dialect 2: Muse (ATEM <atem:invoke ...>) ────────────────────────────────

const MuseSegment = struct {
    recipient: []const u8,
    body: []const u8,
};

fn museSegmentAt(text: []const u8, seg_start: usize, seg_end: usize) ?MuseSegment {
    const seg = text[seg_start..seg_end];
    const msg_rel = std.mem.indexOf(u8, seg, MUSE_MSG_TAG) orelse return null;
    const header = seg[0..msg_rel];
    const recipient: []const u8 = if (std.mem.indexOf(u8, header, "to=")) |t|
        std.mem.trim(u8, header[t + 3 ..], " \n")
    else
        "";
    var body = seg[msg_rel + MUSE_MSG_TAG.len ..];
    if (std.mem.indexOf(u8, body, MUSE_EOM_TAG)) |e| body = body[0..e];
    if (std.mem.indexOf(u8, body, MUSE_EOT_TAG)) |e| body = body[0..e];
    return .{ .recipient = recipient, .body = body };
}

/// Remove `to=self` reasoning segments before parsing Muse ATEM tool calls so an `<atem:invoke>`
/// drafted inside private reasoning never executes.
fn withoutMuseReasoning(allocator: Allocator, text: []const u8) Allocator.Error!?[]u8 {
    if (std.mem.indexOf(u8, text, MUSE_MSG_TAG) == null) return null;
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(allocator);
    var dropped = false;
    var seg_start: usize = 0;
    while (seg_start < text.len) {
        const next = std.mem.indexOfPos(u8, text, seg_start + 1, MUSE_START_TAG) orelse text.len;
        const seg = museSegmentAt(text, seg_start, next);
        if (seg != null and std.mem.eql(u8, seg.?.recipient, "self")) {
            dropped = true;
        } else {
            try out.appendSlice(allocator, text[seg_start..next]);
        }
        seg_start = next;
    }
    if (!dropped) {
        out.deinit(allocator);
        return null;
    }
    return try out.toOwnedSlice(allocator);
}

fn atemParamsToJson(allocator: Allocator, body: []const u8) Allocator.Error!?[]u8 {
    var arena = std.heap.ArenaAllocator.init(allocator);
    defer arena.deinit();
    const aa = arena.allocator();
    var map: std.json.ObjectMap = .empty;
    var pos: usize = 0;
    var found = false;
    while (std.mem.indexOfPos(u8, body, pos, ATEM_PARAM_OPEN)) |p| {
        const after = p + ATEM_PARAM_OPEN.len;
        const seg = body[after..];
        const te = std.mem.indexOfScalar(u8, seg, '>') orelse break;
        const pname = xmlAttr(seg[0 .. te + 1], "name") orelse {
            pos = after;
            continue;
        };
        const vstart = after + te + 1;
        const vend_rel = std.mem.indexOf(u8, body[vstart..], ATEM_PARAM_CLOSE) orelse break;
        const raw = body[vstart .. vstart + vend_rel];
        const v: std.json.Value = std.json.parseFromSliceLeaky(std.json.Value, aa, raw, .{}) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            else => std.json.Value{ .string = raw },
        };
        try map.put(aa, pname, v);
        found = true;
        pos = vstart + vend_rel + ATEM_PARAM_CLOSE.len;
    }
    if (!found) return null;
    return try std.json.Stringify.valueAlloc(allocator, std.json.Value{ .object = map }, .{});
}

fn parseMuseToolCalls(
    allocator: Allocator,
    raw_text: []const u8,
    calls: *std.ArrayList(ParsedToolCall),
) Allocator.Error!void {
    const stripped = try withoutMuseReasoning(allocator, raw_text);
    defer if (stripped) |s| allocator.free(s);
    const text = stripped orelse raw_text;

    var pos: usize = 0;
    while (std.mem.indexOfPos(u8, text, pos, ATEM_INVOKE_OPEN)) |inv| {
        const after_tag = inv + ATEM_INVOKE_OPEN.len;
        const seg = text[after_tag..];
        if (seg.len > 0 and !std.ascii.isWhitespace(seg[0])) {
            pos = after_tag;
            continue;
        }
        const raw_name = xmlAttr(seg[0..@min(seg.len, 512)], "name") orelse {
            pos = after_tag;
            continue;
        };
        var name_slice = raw_name;
        if (std.mem.indexOf(u8, name_slice, "<|") != null) {
            name_slice = inklingTrailingNameRun(name_slice, name_slice.len);
        }
        if (name_slice.len == 0) {
            pos = after_tag;
            continue;
        }

        var args_json: ?[]u8 = null;
        errdefer if (args_json) |a| allocator.free(a);
        if (std.mem.indexOfScalar(u8, seg, '>')) |te| {
            const body_all = seg[te + 1 ..];
            const body_end = std.mem.indexOf(u8, body_all, ATEM_INVOKE_CLOSE) orelse body_all.len;
            args_json = try atemParamsToJson(allocator, body_all[0..body_end]);
            pos = if (body_end < body_all.len)
                after_tag + te + 1 + body_end + ATEM_INVOKE_CLOSE.len
            else
                text.len;
        } else {
            pos = text.len;
        }

        const name_owned = try allocator.dupe(u8, name_slice);
        errdefer allocator.free(name_owned);
        const arguments = args_json orelse try allocator.dupe(u8, "{}");
        args_json = null;
        errdefer allocator.free(arguments);
        try calls.append(allocator, .{ .name = name_owned, .arguments = arguments });
    }
}

// ── Dialect 3: Inkling (`NAME<|content_invoke_tool_json|>{...}`) ────────────

fn withoutInklingThinking(allocator: Allocator, text: []const u8) Allocator.Error!?[]u8 {
    if (std.mem.indexOf(u8, text, INKLING_THINKING_TAG) == null) return null;
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(allocator);
    var pos: usize = 0;
    while (pos < text.len) {
        const t_pos = std.mem.indexOfPos(u8, text, pos, INKLING_THINKING_TAG) orelse {
            try out.appendSlice(allocator, text[pos..]);
            break;
        };
        try out.appendSlice(allocator, text[pos..t_pos]);
        const body_start = t_pos + INKLING_THINKING_TAG.len;
        const end_pos = std.mem.indexOfPos(u8, text, body_start, INKLING_END_TAG) orelse {
            // Unclosed thinking block: nothing after it is executable work.
            break;
        };
        pos = end_pos + INKLING_END_TAG.len;
    }
    return try out.toOwnedSlice(allocator);
}

const ExtractedInkling = struct {
    name: []u8,
    args_json: ?[]u8,
};

fn isInklingCleanBodyEnd(after_body: []const u8) bool {
    const rest = std.mem.trimStart(u8, after_body, " \t\r\n");
    if (rest.len == 0 or std.mem.startsWith(u8, rest, INKLING_END_TAG)) return true;
    var i: usize = 0;
    while (i < rest.len and inklingIsNameChar(rest[i])) i += 1;
    return std.mem.startsWith(u8, rest[i..], INKLING_INVOKE_TAG);
}

fn extractInklingFields(
    allocator: Allocator,
    val: std.json.Value,
    prefix_name: []const u8,
) Allocator.Error!ExtractedInkling {
    var name: []const u8 = prefix_name;
    var args_json: ?[]u8 = null;
    errdefer if (args_json) |a| allocator.free(a);
    if (val == .object) {
        if (val.object.get("name")) |nv| {
            if (nv == .string and nv.string.len > 0) {
                name = nv.string;
                if (std.mem.indexOf(u8, name, "<|") != null) {
                    name = inklingTrailingNameRun(name, name.len);
                    if (name.len == 0) name = prefix_name;
                }
            }
        }
        if (val.object.get("args")) |av| {
            if (av == .object) {
                args_json = try std.json.Stringify.valueAlloc(allocator, av, .{});
            }
        }
    }
    return .{
        .name = try allocator.dupe(u8, name),
        .args_json = args_json,
    };
}

fn salvageInklingArgs(allocator: Allocator, body: []const u8) Allocator.Error!?[]u8 {
    var from: usize = 0;
    while (std.mem.indexOfPos(u8, body, from, "args\"")) |k| {
        from = k + 1;
        const rest = std.mem.trimStart(u8, body[k + "args\"".len ..], " \t\r\n");
        if (rest.len == 0 or rest[0] != ':') continue;
        const value = std.mem.trimStart(u8, rest[1..], " \t\r\n");
        if (!std.mem.startsWith(u8, value, "{")) continue;
        const obj = balancedJsonObject(value) orelse return null;
        if (std.json.parseFromSlice(std.json.Value, allocator, obj, .{})) |parsed| {
            defer parsed.deinit();
            if (parsed.value == .object) {
                return try std.json.Stringify.valueAlloc(allocator, parsed.value, .{});
            }
        } else |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            else => {},
        }
        const after_obj = std.mem.trim(u8, value[obj.len..], " \t\r\n");
        if (after_obj.len == 0 or std.mem.eql(u8, after_obj, "}")) {
            if (try parseLooseJsonObject(allocator, obj)) |reparsed| {
                defer reparsed.deinit();
                return try std.json.Stringify.valueAlloc(allocator, reparsed.value, .{});
            }
        }
    }
    return null;
}

fn parseInklingToolCalls(
    allocator: Allocator,
    raw_text: []const u8,
    calls: *std.ArrayList(ParsedToolCall),
) Allocator.Error!void {
    const stripped = try withoutInklingThinking(allocator, raw_text);
    defer if (stripped) |s| allocator.free(s);
    const text = stripped orelse raw_text;

    var pos: usize = 0;
    while (std.mem.indexOfPos(u8, text, pos, INKLING_INVOKE_TAG)) |inv| {
        const prefix_name = inklingTrailingNameRun(text, inv);
        const body_start = inv + INKLING_INVOKE_TAG.len;
        var body: []const u8 = "";
        var balanced = false;
        const after = std.mem.trimStart(u8, text[body_start..], "\n ");
        if (std.mem.startsWith(u8, after, "{")) {
            if (balancedJsonObject(after)) |obj| {
                body = obj;
                balanced = true;
                pos = (body_start + (text.len - body_start - after.len)) + obj.len;
            } else {
                const end_tag = std.mem.indexOfPos(u8, text, body_start, INKLING_END_TAG) orelse text.len;
                const next_call = std.mem.indexOfPos(u8, text, body_start, INKLING_INVOKE_TAG) orelse text.len;
                pos = @min(end_tag, next_call);
                body = std.mem.trim(u8, text[body_start..pos], "\n ");
            }
        } else {
            const body_end = std.mem.indexOfPos(u8, text, body_start, INKLING_END_TAG) orelse text.len;
            body = std.mem.trim(u8, text[body_start..body_end], "\n ");
            pos = body_end;
        }

        var name: []u8 = undefined;
        var args_json: ?[]u8 = null;
        if (std.json.parseFromSlice(std.json.Value, allocator, body, .{})) |parsed| {
            defer parsed.deinit();
            const extracted = try extractInklingFields(allocator, parsed.value, prefix_name);
            name = extracted.name;
            args_json = extracted.args_json;
        } else |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            else => {
                var recovered = false;
                if (balanced and isInklingCleanBodyEnd(text[pos..])) {
                    if (try parseLooseJsonObject(allocator, body)) |reparsed| {
                        defer reparsed.deinit();
                        const extracted = try extractInklingFields(allocator, reparsed.value, prefix_name);
                        if (extracted.args_json != null) {
                            name = extracted.name;
                            args_json = extracted.args_json;
                            recovered = true;
                        } else {
                            allocator.free(extracted.name);
                        }
                    }
                }
                if (!recovered) {
                    args_json = try salvageInklingArgs(allocator, body);
                    errdefer if (args_json) |a| allocator.free(a);
                    name = try allocator.dupe(u8, prefix_name);
                }
            },
        }
        errdefer {
            allocator.free(name);
            if (args_json) |a| allocator.free(a);
        }
        if (name.len == 0) {
            allocator.free(name);
            if (args_json) |a| allocator.free(a);
            continue;
        }
        const arguments = args_json orelse try allocator.dupe(u8, "{}");
        args_json = null;
        errdefer allocator.free(arguments);
        try calls.append(allocator, .{ .name = name, .arguments = arguments });
    }
}

// ── Schema Coercion & Buried-Param Hoist (matching mlx-serve@22aff56d) ──────

fn toolParametersFor(tools: std.json.Value, name: []const u8) ?std.json.ObjectMap {
    if (tools != .array) return null;
    for (tools.array.items) |tool_val| {
        if (tool_val != .object) continue;
        const func = blk: {
            if (tool_val.object.get("function")) |f| {
                if (f == .object) break :blk f.object;
            }
            break :blk tool_val.object;
        };
        const nv = func.get("name") orelse continue;
        if (nv != .string or !std.mem.eql(u8, nv.string, name)) continue;
        const params = func.get("parameters") orelse func.get("input_schema") orelse return null;
        if (params != .object) return null;
        return params.object;
    }
    return null;
}

fn toolPropertiesFor(tools: std.json.Value, name: []const u8) ?std.json.ObjectMap {
    const params = toolParametersFor(tools, name) orelse return null;
    const props = params.get("properties") orelse return null;
    if (props != .object) return null;
    return props.object;
}

fn isScalarJsonType(want: []const u8) bool {
    return std.mem.eql(u8, want, "string") or std.mem.eql(u8, want, "integer") or
        std.mem.eql(u8, want, "number") or std.mem.eql(u8, want, "boolean");
}

fn declaredJsonType(prop: std.json.Value) ?[]const u8 {
    if (prop != .object) return null;
    const t = prop.object.get("type") orelse return unionJsonType(prop.object);
    switch (t) {
        .string => |s| return s,
        .array => |arr| {
            for (arr.items) |item| {
                if (item != .string) continue;
                if (std.mem.eql(u8, item.string, "null")) continue;
                return item.string;
            }
            return null;
        },
        else => return null,
    }
}

fn unionJsonType(prop: std.json.ObjectMap) ?[]const u8 {
    const branches = prop.get("oneOf") orelse prop.get("anyOf") orelse return null;
    if (branches != .array) return null;
    var agreed: ?[]const u8 = null;
    for (branches.array.items) |b| {
        const bt = declaredJsonType(b) orelse return null;
        if (std.mem.eql(u8, bt, "null")) continue;
        if (agreed) |a| {
            if (!std.mem.eql(u8, a, bt)) return null;
        } else agreed = bt;
    }
    return agreed;
}

fn looseBoolSpelling(raw: []const u8) ?bool {
    const s = std.mem.trim(u8, raw, " \t\r\n,");
    if (s.len == 0 or s.len > 5) return null;
    var buf: [5]u8 = undefined;
    const lower = std.ascii.lowerString(buf[0..s.len], s);
    if (std.mem.eql(u8, lower, "true") or std.mem.eql(u8, lower, "yes") or
        std.mem.eql(u8, lower, "on") or std.mem.eql(u8, lower, "1")) return true;
    if (std.mem.eql(u8, lower, "false") or std.mem.eql(u8, lower, "no") or
        std.mem.eql(u8, lower, "off") or std.mem.eql(u8, lower, "0")) return false;
    return null;
}

fn parseContainerAllowingRepeats(allocator: Allocator, text: []const u8) Allocator.Error!?std.json.Parsed(std.json.Value) {
    var first = std.json.parseFromSlice(std.json.Value, allocator, text, .{ .duplicate_field_behavior = .use_first }) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        else => return null,
    };
    errdefer first.deinit();
    var last = std.json.parseFromSlice(std.json.Value, allocator, text, .{ .duplicate_field_behavior = .use_last }) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        else => {
            first.deinit();
            return null;
        },
    };
    defer last.deinit();
    const a = try std.json.Stringify.valueAlloc(allocator, first.value, .{});
    defer allocator.free(a);
    const b = try std.json.Stringify.valueAlloc(allocator, last.value, .{});
    defer allocator.free(b);
    if (!std.mem.eql(u8, a, b)) {
        first.deinit();
        return null;
    }
    return first;
}

fn coerceValueToType(
    allocator: Allocator,
    v: std.json.Value,
    want: []const u8,
    docs: *std.ArrayList(std.json.Parsed(std.json.Value)),
) Allocator.Error!?std.json.Value {
    if (std.mem.eql(u8, want, "array") or std.mem.eql(u8, want, "object")) {
        if (v != .string) return null;
        const t = std.mem.trim(u8, v.string, " \t\r\n");
        const want_array = want[0] == 'a';
        if (t.len == 0 or t[0] != (if (want_array) @as(u8, '[') else @as(u8, '{'))) return null;

        if (try parseContainerAllowingRepeats(allocator, t)) |doc| {
            const kind_ok = if (want_array) doc.value == .array else doc.value == .object;
            if (kind_ok) {
                try docs.append(allocator, doc);
                return doc.value;
            }
            var d = doc;
            d.deinit();
            return null;
        }
        const repaired = (try looseRepairContainer(allocator, t)) orelse return null;
        defer allocator.free(repaired);
        var rdoc = (try parseContainerAllowingRepeats(allocator, repaired)) orelse return null;
        const rkind_ok = if (want_array) rdoc.value == .array else rdoc.value == .object;
        if (!rkind_ok) {
            rdoc.deinit();
            return null;
        }
        try docs.append(allocator, rdoc);
        return rdoc.value;
    }
    if (std.mem.eql(u8, want, "boolean")) {
        return switch (v) {
            .bool => null,
            .string => |s| if (looseBoolSpelling(s)) |b| std.json.Value{ .bool = b } else null,
            .number_string => |s| if (std.mem.eql(u8, s, "0") or std.mem.eql(u8, s, "1")) std.json.Value{ .bool = s[0] == '1' } else null,
            else => null,
        };
    }
    if (std.mem.eql(u8, want, "integer")) {
        return switch (v) {
            .string => |s| blk: {
                const n = std.fmt.parseInt(i64, std.mem.trim(u8, s, " \t\r\n"), 10) catch break :blk null;
                break :blk std.json.Value{ .integer = n };
            },
            else => null,
        };
    }
    if (std.mem.eql(u8, want, "number")) {
        return switch (v) {
            .string => |s| blk: {
                const t = std.mem.trim(u8, s, " \t\r\n");
                if (std.fmt.parseInt(i64, t, 10)) |n| break :blk std.json.Value{ .integer = n } else |_| {}
                const f = std.fmt.parseFloat(f64, t) catch break :blk null;
                if (std.math.isNan(f) or std.math.isInf(f)) break :blk null;
                break :blk std.json.Value{ .float = f };
            },
            else => null,
        };
    }
    if (std.mem.eql(u8, want, "string")) {
        return switch (v) {
            .bool => |b| std.json.Value{ .string = if (b) "true" else "false" },
            .number_string => |s| std.json.Value{ .string = s },
            else => null,
        };
    }
    return null;
}

fn jsonTypeMatches(v: std.json.Value, want: []const u8) bool {
    if (v == .null) return true;
    if (std.mem.eql(u8, want, "boolean")) return v == .bool;
    if (std.mem.eql(u8, want, "integer")) return v == .integer or v == .number_string;
    if (std.mem.eql(u8, want, "number")) return v == .integer or v == .float or v == .number_string;
    if (std.mem.eql(u8, want, "string")) return v == .string;
    if (std.mem.eql(u8, want, "array")) return v == .array;
    if (std.mem.eql(u8, want, "object")) return v == .object;
    return true;
}

fn containerItemDeclares(prop: std.json.Value, name: []const u8) bool {
    if (prop != .object) return false;
    const inner = if (prop.object.get("items")) |items| items else prop;
    if (inner != .object) return false;
    const props = inner.object.get("properties") orelse return false;
    if (props != .object) return false;
    return props.object.get(name) != null;
}

fn jsonScalarEql(a: std.json.Value, b: std.json.Value) bool {
    return switch (a) {
        .string => |s| b == .string and std.mem.eql(u8, s, b.string),
        .integer => |i| b == .integer and i == b.integer,
        .bool => |x| b == .bool and x == b.bool,
        else => false,
    };
}

fn buriedParamIn(
    container: *std.json.Value,
    name: []const u8,
    want: []const u8,
    remove: bool,
) ?std.json.Value {
    switch (container.*) {
        .array => |*arr| {
            if (arr.items.len == 0) return null;
            var found: ?std.json.Value = null;
            for (arr.items) |*item| {
                if (item.* != .object) return null;
                const v = item.object.get(name) orelse return null;
                if (v == .null or !jsonTypeMatches(v, want)) return null;
                if (found) |f| {
                    if (!jsonScalarEql(f, v)) return null;
                } else found = v;
            }
            if (remove) {
                for (arr.items) |*item| _ = item.object.orderedRemove(name);
            }
            return found;
        },
        .object => |*obj| {
            const v = obj.get(name) orelse return null;
            if (v == .null or !jsonTypeMatches(v, want)) return null;
            if (remove) _ = obj.orderedRemove(name);
            return v;
        },
        else => return null,
    }
}

fn hoistMisplacedRequiredParams(
    allocator: Allocator,
    calls: []ParsedToolCall,
    tools_val: std.json.Value,
) Allocator.Error!void {
    if (tools_val != .array) return;
    for (calls) |*call| {
        const params = toolParametersFor(tools_val, call.name) orelse continue;
        const props_v = params.get("properties") orelse continue;
        const required_v = params.get("required") orelse continue;
        if (props_v != .object or required_v != .array) continue;
        const props = props_v.object;

        var parsed = std.json.parseFromSlice(std.json.Value, allocator, call.arguments, .{}) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            else => continue,
        };
        defer parsed.deinit();
        if (parsed.value != .object) continue;

        var changed = false;
        for (required_v.array.items) |req_v| {
            if (req_v != .string) continue;
            const name = req_v.string;
            if (parsed.value.object.get(name) != null) continue;
            const want = declaredJsonType(props.get(name) orelse continue) orelse continue;
            if (!isScalarJsonType(want)) continue;

            var found: ?std.json.Value = null;
            var ambiguous = false;
            var it = parsed.value.object.iterator();
            while (it.next()) |e| {
                const prop = props.get(e.key_ptr.*) orelse continue;
                if (containerItemDeclares(prop, name)) continue;
                const v = buriedParamIn(e.value_ptr, name, want, false) orelse continue;
                if (found) |f| {
                    if (!jsonScalarEql(f, v)) {
                        ambiguous = true;
                        break;
                    }
                } else found = v;
            }
            if (ambiguous or found == null) continue;

            it = parsed.value.object.iterator();
            while (it.next()) |e| {
                const prop = props.get(e.key_ptr.*) orelse continue;
                if (containerItemDeclares(prop, name)) continue;
                _ = buriedParamIn(e.value_ptr, name, want, true);
            }
            try parsed.value.object.put(parsed.arena.allocator(), name, found.?);
            changed = true;
        }
        if (!changed) continue;
        const rewritten = try std.json.Stringify.valueAlloc(allocator, parsed.value, .{});
        allocator.free(call.arguments);
        call.arguments = rewritten;
    }
}

fn coerceToolArgsToSchema(
    allocator: Allocator,
    calls: []ParsedToolCall,
    tools_val: std.json.Value,
) Allocator.Error!void {
    if (tools_val != .array) return;
    for (calls) |*call| {
        const props = toolPropertiesFor(tools_val, call.name) orelse continue;
        var parsed = std.json.parseFromSlice(std.json.Value, allocator, call.arguments, .{ .parse_numbers = false }) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            else => continue,
        };
        defer parsed.deinit();
        if (parsed.value != .object) continue;

        var docs: std.ArrayList(std.json.Parsed(std.json.Value)) = .empty;
        defer {
            for (docs.items) |*d| d.deinit();
            docs.deinit(allocator);
        }

        var changed = false;
        var it = parsed.value.object.iterator();
        while (it.next()) |entry| {
            const prop = props.get(entry.key_ptr.*) orelse continue;
            const want = declaredJsonType(prop) orelse continue;
            const new_val = (try coerceValueToType(allocator, entry.value_ptr.*, want, &docs)) orelse continue;
            entry.value_ptr.* = new_val;
            changed = true;
        }
        if (!changed) continue;
        const rewritten = try std.json.Stringify.valueAlloc(allocator, parsed.value, .{});
        allocator.free(call.arguments);
        call.arguments = rewritten;
    }
}

fn toolNameIsDeclared(tools_val: std.json.Value, name: []const u8) bool {
    if (tools_val != .array) return true;
    for (tools_val.array.items) |tool_val| {
        if (tool_val != .object) continue;
        const func = blk: {
            if (tool_val.object.get("function")) |f| {
                if (f == .object) break :blk f.object;
            }
            break :blk tool_val.object;
        };
        const nv = func.get("name") orelse continue;
        if (nv == .string and std.mem.eql(u8, nv.string, name)) return true;
    }
    return false;
}

/// Single-owner request chokepoint: parse calls for `dialect`, filter inferred calls against
/// declared tools, clamp on `parallel_tool_calls: false`, hoist buried required params, coerce
/// values to the declared JSON schema, and assign deterministic `call_<req_id>_<idx>` IDs.
/// Returned slices are allocated from `arena`.
pub fn parseToolCallsForRequest(
    arena: Allocator,
    dialect: ToolDialect,
    text: []const u8,
    tools_json: ?[]const u8,
    allow_parallel: bool,
    req_id: u64,
) Allocator.Error![]FormattedToolCall {
    if (dialect == .none or text.len == 0) return &.{};

    var calls: std.ArrayList(ParsedToolCall) = .empty;
    defer {
        for (calls.items) |tc| {
            arena.free(tc.name);
            arena.free(tc.arguments);
        }
        calls.deinit(arena);
    }

    switch (dialect) {
        .none => return &.{},
        .qwen => try parseQwenToolCalls(arena, text, &calls),
        .muse => try parseMuseToolCalls(arena, text, &calls),
        .inkling => try parseInklingToolCalls(arena, text, &calls),
    }

    if (calls.items.len == 0) return &.{};

    var parsed_tools: ?std.json.Parsed(std.json.Value) = null;
    defer if (parsed_tools) |*pt| pt.deinit();
    if (tools_json) |tj| {
        parsed_tools = std.json.parseFromSlice(std.json.Value, arena, tj, .{}) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            else => null,
        };
    }

    if (parsed_tools) |pt| {
        var write_idx: usize = 0;
        for (calls.items) |tc| {
            if (tc.inferred and !toolNameIsDeclared(pt.value, tc.name)) {
                arena.free(tc.name);
                arena.free(tc.arguments);
                continue;
            }
            calls.items[write_idx] = tc;
            write_idx += 1;
        }
        calls.items.len = write_idx;
        if (calls.items.len == 0) return &.{};
    }

    if (!allow_parallel and calls.items.len > 1) {
        for (calls.items[1..]) |tc| {
            arena.free(tc.name);
            arena.free(tc.arguments);
        }
        calls.items.len = 1;
    }

    if (parsed_tools) |pt| {
        try hoistMisplacedRequiredParams(arena, calls.items, pt.value);
        try coerceToolArgsToSchema(arena, calls.items, pt.value);
        // Re-run hoist after schema coercion so container args decoded from XML/tag strings
        // (e.g. `<parameter=edits>[{...,"path":...}]</parameter>`) also hoist buried required scalars.
        try hoistMisplacedRequiredParams(arena, calls.items, pt.value);
    }

    const out = try arena.alloc(FormattedToolCall, calls.items.len);
    for (calls.items, 0..) |tc, i| {
        out[i] = .{
            .id = try std.fmt.allocPrint(arena, "call_{d}_{d}", .{ req_id, i }),
            .name = try arena.dupe(u8, tc.name),
            .arguments = try arena.dupe(u8, tc.arguments),
        };
    }
    return out;
}

// ── Single-Owner Streaming & Non-Streaming Tool Gate ────────────────────────

fn trailingPrefixLenAny(buf: []const u8, markers: []const []const u8) usize {
    var best: usize = 0;
    for (markers) |marker| {
        const max_k = @min(buf.len, marker.len - 1);
        var k: usize = max_k;
        while (k > best) : (k -= 1) {
            if (std.mem.endsWith(u8, buf, marker[0..k])) {
                best = k;
                break;
            }
        }
    }
    return best;
}

fn findQwenOpener(buf: []const u8) ?usize {
    var best: ?usize = null;
    // `<tool_call` followed by a confirmed tag terminator (`>`, `s`, whitespace).
    // When `after >= buf.len` (`<tool_call` at buffer end), hold as a partial prefix
    // instead of latching so `<tool_called>` flushes immediately on the next char.
    var scan: usize = 0;
    while (std.mem.indexOfPos(u8, buf, scan, "<tool_call")) |p| {
        const after = p + "<tool_call".len;
        if (after >= buf.len) break;
        const c = buf[after];
        if (c == '>' or c == 's' or c == ' ' or c == '\t' or c == '\n' or c == '\r') {
            best = p;
            break;
        }
        scan = after;
    }
    // Bare `<function=` with non-empty or still-arriving name (never `<function=>`).
    var fscan: usize = 0;
    while (std.mem.indexOfPos(u8, buf, fscan, "<function=")) |p| {
        switch (classifyHermesOpener(buf, p + "<function=".len)) {
            .unresolved, .named => {
                if (best == null or p < best.?) best = p;
                break;
            },
            .empty => |end_pos| fscan = end_pos,
        }
    }
    return best;
}

fn findMuseOpener(buf: []const u8, emitted_any_content: bool) ?usize {
    var best: ?usize = std.mem.indexOf(u8, buf, "<atem:");
    for ([_][]const u8{ MUSE_START_TAG, MUSE_MSG_TAG, MUSE_EOM_TAG, MUSE_EOT_TAG }) |m| {
        if (std.mem.indexOf(u8, buf, m)) |p| {
            const start: usize = if (std.mem.eql(u8, m, MUSE_MSG_TAG) and !emitted_any_content) blk: {
                const lead = std.mem.trimStart(u8, buf[0..p], " \n");
                if (std.mem.startsWith(u8, lead, "to=")) break :blk 0;
                break :blk p;
            } else p;
            if (best == null or start < best.?) best = start;
        }
    }
    return best;
}

fn findInklingOpener(buf: []const u8) ?usize {
    var best: ?usize = null;
    if (std.mem.indexOf(u8, buf, INKLING_INVOKE_TAG)) |inv| {
        // Include the immediately preceding tool name run so the bare name never leaks as text.
        var start = inv;
        while (start > 0 and inklingIsNameChar(buf[start - 1])) start -= 1;
        best = start;
    }
    for ([_][]const u8{ INKLING_MODEL_TAG, INKLING_TEXT_TAG, INKLING_THINKING_TAG, INKLING_END_TAG }) |m| {
        if (std.mem.indexOf(u8, buf, m)) |p| {
            if (best == null or p < best.?) best = p;
        }
    }
    return best;
}

fn stripChannelMarkers(arena: Allocator, dialect: ToolDialect, text: []const u8) Allocator.Error![]const u8 {
    return switch (dialect) {
        .none, .qwen => text,
        .muse => blk: {
            // If Muse channel markers are present, extract visible `to=user` text (dropping `to=self`).
            if (std.mem.indexOf(u8, text, MUSE_MSG_TAG) != null) {
                var out: std.ArrayList(u8) = .empty;
                var seg_start: usize = 0;
                while (seg_start < text.len) {
                    const next = std.mem.indexOfPos(u8, text, seg_start + 1, MUSE_START_TAG) orelse text.len;
                    if (museSegmentAt(text, seg_start, next)) |seg| {
                        if (seg.recipient.len == 0 or std.mem.eql(u8, seg.recipient, "user")) {
                            try out.appendSlice(arena, seg.body);
                        }
                    }
                    seg_start = next;
                }
                break :blk out.items;
            }
            break :blk try removeMarkersAlloc(arena, text, &.{ MUSE_START_TAG, MUSE_MSG_TAG, MUSE_EOM_TAG, MUSE_EOT_TAG });
        },
        .inkling => blk: {
            const no_think = (try withoutInklingThinking(arena, text)) orelse text;
            break :blk try removeMarkersAlloc(arena, no_think, &.{ INKLING_MODEL_TAG, INKLING_TEXT_TAG, INKLING_THINKING_TAG, INKLING_END_TAG });
        },
    };
}

fn removeMarkersAlloc(arena: Allocator, text: []const u8, markers: []const []const u8) Allocator.Error![]const u8 {
    var has_any = false;
    for (markers) |m| {
        if (std.mem.indexOf(u8, text, m) != null) {
            has_any = true;
            break;
        }
    }
    if (!has_any) return text;
    var out: std.ArrayList(u8) = .empty;
    var i: usize = 0;
    while (i < text.len) {
        var matched: ?usize = null;
        for (markers) |m| {
            if (std.mem.startsWith(u8, text[i..], m)) {
                matched = m.len;
                break;
            }
        }
        if (matched) |mlen| {
            i += mlen;
        } else {
            try out.append(arena, text[i]);
            i += 1;
        }
    }
    return out.items;
}

/// Extract clean visible prose that preceded a latched Muse/Inkling tool call inside `pending`.
fn extractLatchedPreamble(arena: Allocator, dialect: ToolDialect, latched_buf: []const u8) Allocator.Error![]const u8 {
    return switch (dialect) {
        .none, .qwen => "",
        .muse => blk: {
            // In Muse, only a `to=user` segment before the tool segment carries visible prose.
            if (std.mem.indexOf(u8, latched_buf, MUSE_MSG_TAG) != null) {
                var out: std.ArrayList(u8) = .empty;
                var seg_start: usize = 0;
                while (seg_start < latched_buf.len) {
                    const next = std.mem.indexOfPos(u8, latched_buf, seg_start + 1, MUSE_START_TAG) orelse latched_buf.len;
                    if (museSegmentAt(latched_buf, seg_start, next)) |seg| {
                        if (seg.recipient.len == 0 or std.mem.eql(u8, seg.recipient, "user")) {
                            if (std.mem.indexOf(u8, seg.body, "<atem:") == null) {
                                try out.appendSlice(arena, seg.body);
                            }
                        }
                    }
                    seg_start = next;
                }
                break :blk out.items;
            }
            break :blk "";
        },
        .inkling => blk: {
            const no_think = (try withoutInklingThinking(arena, latched_buf)) orelse latched_buf;
            const inv = std.mem.indexOf(u8, no_think, INKLING_INVOKE_TAG) orelse break :blk "";
            var cut = inv;
            while (cut > 0 and inklingIsNameChar(no_think[cut - 1])) cut -= 1;
            const cleaned = try removeMarkersAlloc(arena, no_think[0..cut], &.{ INKLING_MODEL_TAG, INKLING_TEXT_TAG, INKLING_THINKING_TAG, INKLING_END_TAG });
            break :blk std.mem.trim(u8, cleaned, " \t\r\n");
        },
    };
}

pub const GateFinish = struct {
    trailing_content: []const u8 = "",
    tool_calls: []const FormattedToolCall = &.{},
    finish_reason: []const u8,
};

/// Single-owner content/tool-call gate shared by streaming and non-streaming `/v1/chat/completions`.
///
/// Guarantees:
/// - Normal prose is delayed ONLY when `pending` ends in a genuine prefix of the active dialect's
///   opener (never more than `dialect.maxProseOpenerHold()` bytes on `<` or `[`).
/// - Streaming (any chunk split) and non-streaming produce identical `(content, tool_calls, finish_reason)`.
/// - Unparseable text stays visible as plain text.
pub const ChatToolStreamGate = struct {
    arena: Allocator,
    dialect: ToolDialect,
    pending: std.ArrayList(u8) = .empty,
    latched: bool = false,
    emitted_any_content: bool = false,

    pub fn init(arena: Allocator, dialect: ToolDialect) ChatToolStreamGate {
        return .{
            .arena = arena,
            .dialect = dialect,
        };
    }

    /// Feed a decoded content slice and return the safe-to-emit prose prefix (arena-allocated).
    pub fn pushContent(self: *ChatToolStreamGate, chunk: []const u8) Allocator.Error![]const u8 {
        if (chunk.len == 0) return "";
        if (self.dialect == .none) {
            self.emitted_any_content = true;
            return chunk;
        }
        try self.pending.appendSlice(self.arena, chunk);
        if (self.latched) return "";

        const buf = self.pending.items;

        // Hold pure leading whitespace until the first real byte arrives so `\n<tool_call>`
        // never streams a stray newline before a tool call.
        if (!self.emitted_any_content and std.mem.trim(u8, buf, " \t\r\n").len == 0) {
            return "";
        }

        // Check for a confirmed dialect opener.
        const opener_pos: ?usize = switch (self.dialect) {
            .none => null,
            .qwen => findQwenOpener(buf),
            .muse => findMuseOpener(buf, self.emitted_any_content),
            .inkling => findInklingOpener(buf),
        };
        if (opener_pos) |pos| {
            self.latched = true;
            const before = buf[0..pos];
            // If nothing was emitted yet and only whitespace precedes the opener, keep it inside
            // `pending` (becomes `content: null` if tool calls parse, or flushes if unparseable).
            if (!self.emitted_any_content and std.mem.trim(u8, before, " \t\r\n").len == 0) {
                return "";
            }
            if (before.len == 0) return "";
            const emit = try self.arena.dupe(u8, before);
            const rem = buf.len - pos;
            std.mem.copyForwards(u8, self.pending.items[0..rem], self.pending.items[pos..]);
            self.pending.items.len = rem;
            self.emitted_any_content = true;
            return emit;
        }

        // No opener yet: compute minimum tail hold needed for partial opener prefixes.
        var hold: usize = switch (self.dialect) {
            .none => 0,
            .qwen => trailingPrefixLenAny(buf, &.{ "<tool_call>", "<function=" }),
            .muse => blk: {
                var h = trailingPrefixLenAny(buf, &.{ "<atem:", MUSE_START_TAG, MUSE_MSG_TAG, MUSE_EOM_TAG, MUSE_EOT_TAG });
                if (!self.emitted_any_content) {
                    const lead = std.mem.trimStart(u8, buf, " \n");
                    if (lead.len > 0 and lead.len < "to=".len and std.mem.startsWith(u8, "to=", lead)) {
                        h = buf.len;
                    } else if (std.mem.startsWith(u8, lead, "to=")) {
                        const rest = lead["to=".len..];
                        const pfx = trailingPrefixLenAny(rest, &.{MUSE_MSG_TAG});
                        var all_recip = true;
                        for (rest[0 .. rest.len - pfx]) |c| {
                            if (!museIsRecipientChar(c)) {
                                all_recip = false;
                                break;
                            }
                        }
                        if (all_recip and rest.len <= 64 + MUSE_MSG_TAG.len) h = buf.len;
                    }
                }
                break :blk h;
            },
            .inkling => blk: {
                // At message start (`!emitted_any_content`), hold a bare leading identifier run
                // (up to 64 bytes) in case `<|content_invoke_tool_json|>` follows immediately.
                if (!self.emitted_any_content) {
                    const lead = std.mem.trimStart(u8, buf, " \t\r\n");
                    var all_name = lead.len > 0 and lead.len <= 64;
                    if (all_name) {
                        for (lead) |c| {
                            if (!inklingIsNameChar(c)) {
                                all_name = false;
                                break;
                            }
                        }
                    }
                    if (all_name) break :blk buf.len;
                    // Also hold `NAME` + partial prefix of `<|content_invoke_tool_json|>`.
                    const pfx = trailingPrefixLenAny(buf, &.{
                        INKLING_INVOKE_TAG,
                        INKLING_MODEL_TAG,
                        INKLING_TEXT_TAG,
                        INKLING_THINKING_TAG,
                        INKLING_END_TAG,
                    });
                    if (pfx > 0 and pfx < buf.len) {
                        const name_before = std.mem.trimStart(u8, buf[0 .. buf.len - pfx], " \t\r\n");
                        var prefix_is_name = name_before.len > 0 and name_before.len <= 64;
                        if (prefix_is_name) {
                            for (name_before) |c| {
                                if (!inklingIsNameChar(c)) {
                                    prefix_is_name = false;
                                    break;
                                }
                            }
                        }
                        if (prefix_is_name) break :blk buf.len;
                    }
                }
                break :blk trailingPrefixLenAny(buf, &.{
                    INKLING_INVOKE_TAG,
                    INKLING_MODEL_TAG,
                    INKLING_TEXT_TAG,
                    INKLING_THINKING_TAG,
                    INKLING_END_TAG,
                });
            },
        };
        if (hold > buf.len) hold = buf.len;
        const safe_len = buf.len - hold;
        if (safe_len == 0) return "";
        // If nothing has been emitted yet and only whitespace precedes a held opener prefix,
        // keep holding until the opener confirms (becomes `content: null`) or diverges.
        if (!self.emitted_any_content and hold > 0 and std.mem.trim(u8, buf[0..safe_len], " \t\r\n").len == 0) {
            return "";
        }

        const emit = try self.arena.dupe(u8, buf[0..safe_len]);
        std.mem.copyForwards(u8, self.pending.items[0..hold], self.pending.items[safe_len..]);
        self.pending.items.len = hold;
        self.emitted_any_content = true;
        return emit;
    }

    /// Finalize at EOS / `length` / client stop: parse any latched tool calls, or flush held
    /// text as plain content if nothing parsed.
    pub fn finish(
        self: *ChatToolStreamGate,
        tools_json: ?[]const u8,
        allow_parallel: bool,
        req_id: u64,
        raw_finish_reason: []const u8,
    ) Allocator.Error!GateFinish {
        if (self.dialect == .none or self.pending.items.len == 0) {
            return .{ .finish_reason = raw_finish_reason };
        }
        const buf = self.pending.items;
        if (self.latched) {
            const calls = try parseToolCallsForRequest(self.arena, self.dialect, buf, tools_json, allow_parallel, req_id);
            if (calls.len > 0) {
                const preamble_raw = try extractLatchedPreamble(self.arena, self.dialect, buf);
                const preamble = if (preamble_raw.len > 0) try self.arena.dupe(u8, preamble_raw) else "";
                if (preamble.len > 0) self.emitted_any_content = true;
                self.pending.clearRetainingCapacity();
                return .{
                    .trailing_content = preamble,
                    .tool_calls = calls,
                    .finish_reason = toolCallFinishReason(raw_finish_reason),
                };
            }
        }
        // Unparseable markup or benign trailing prefix stays visible as text.
        // Duplicate before clearing `self.pending` because `stripChannelMarkers` may borrow `buf`.
        const visible_raw = try stripChannelMarkers(self.arena, self.dialect, buf);
        const visible = if (visible_raw.len > 0) try self.arena.dupe(u8, visible_raw) else "";
        self.pending.clearRetainingCapacity();
        if (visible.len > 0) self.emitted_any_content = true;
        return .{
            .trailing_content = visible,
            .tool_calls = &.{},
            .finish_reason = raw_finish_reason,
        };
    }
};
