// SPDX-License-Identifier: Apache-2.0

//! Single-owner tool-call extraction, streaming hold-back gate, and `tool_choice`
//! opener helpers backed directly by the pinned `mlx_serve_text` vendor adapter (#1668).

const std = @import("std");
const mlx_serve_text = @import("mlx_serve_text");
const root = @import("root.zig");

const Allocator = std.mem.Allocator;

pub const ParsedToolCall = mlx_serve_text.tools_parse.ParsedToolCall;
pub const ReadStatus = mlx_serve_text.tools_parse.ReadStatus;
pub const CallSpan = mlx_serve_text.tools_parse.CallSpan;
pub const ForcedTool = mlx_serve_text.tools_choice.ForcedTool;
pub const ToolScan = mlx_serve_text.stream_gate.ToolScan;

/// How the model reply text ended, used by the single post-parser owner to decide
/// whether an `.open` parameter-list call (every parameter complete, closing tag absent)
/// may execute.
pub const TextEnd = enum {
    /// Model ended generation naturally (EOS or its own generation-config stop token).
    model_stop,
    /// Generation stopped due to `max_tokens` (`finish_reason == "length"`).
    length,
    /// Generation was stopped by a client-supplied `stop` string.
    stop_string,
    /// Any other end, such as a cancelled request.
    aborted,
};

/// Result of `parseToolCallsFromContentAlloc`: accepted calls plus any visible text that
/// must still be delivered to the client in `content` (leading prose and any cut or
/// unreadable calls preserved in order).
pub const ParsedToolResult = struct {
    calls: []ParsedToolCall,
    content: []u8,

    pub fn deinit(self: *ParsedToolResult, allocator: Allocator) void {
        freeParsedToolCalls(allocator, self.calls);
        allocator.free(self.content);
        self.* = undefined;
    }
};

/// The part of `content` that a stream still has to send after it sent `sent`. `content` is the visible text of the
/// whole reply. It can end before `sent` does: at a call, or at trailing whitespace. If it does not continue `sent`
/// (the parser took a later message), all of it is still to send.
pub fn unsentContent(content: []const u8, sent: []const u8) []const u8 {
    if (sent.len == 0) return content;
    const ws = " \t\r\n";
    const all = std.mem.trimStart(u8, content, ws);
    const out = std.mem.trimStart(u8, sent, ws);
    if (std.mem.startsWith(u8, out, all)) return "";
    // The parser can replace the whitespace between two parts.
    for ([_][]const u8{ out, std.mem.trimEnd(u8, out, ws) }) |head| {
        if (std.mem.startsWith(u8, all, head)) return all[head.len..];
    }
    return content;
}

const muse_mod = mlx_serve_text.muse;
const inkling_mod = mlx_serve_text.inkling;

/// Tool-call dialect detected from the loaded chat template source.
/// Unknown templates resolve to `.none` so tool-call parsing stays off (plain text).
pub const ToolDialect = enum {
    none,
    qwen,
    muse,
    inkling,
    mistral,
    gemma,
    dsml,
    ctrl,
    pythonic,
    minicpm,

    pub fn label(self: ToolDialect) []const u8 {
        return switch (self) {
            .none => "off",
            .qwen => "qwen",
            .muse => "muse",
            .inkling => "inkling",
            .mistral => "mistral",
            .gemma => "gemma",
            .dsml => "dsml",
            .ctrl => "ctrl",
            .pythonic => "pythonic",
            .minicpm => "minicpm",
        };
    }

    /// Startup report value (`qsrv: start tool_calls=...`).
    pub fn startupLabel(self: ToolDialect, has_template: bool) []const u8 {
        if (!has_template) return "off (no template)";
        return switch (self) {
            .none => "off (unknown template)",
            else => self.label(),
        };
    }
};

/// Detect the active tool-call dialect strictly from the chat template source text.
/// Unknown templates return `.none` (fail-closed: tool-call parsing stays off).
pub fn detectToolDialect(source_bytes: ?[]const u8) ToolDialect {
    const src = source_bytes orelse return .none;
    if (std.mem.indexOf(u8, src, inkling_mod.INKLING_INVOKE_TAG) != null) return .inkling;
    if (std.mem.indexOf(u8, src, "<atem:invoke") != null or
        std.mem.indexOf(u8, src, "<atem:function_calls>") != null)
    {
        return .muse;
    }
    if (std.mem.indexOf(u8, src, "<tool_call>") != null) return .qwen;
    if (std.mem.indexOf(u8, src, "[TOOL_CALLS]") != null) return .mistral;
    if (std.mem.indexOf(u8, src, "<|tool_call>") != null) return .gemma;
    if (std.mem.indexOf(u8, src, "<｜DSML｜") != null) return .dsml;
    if (std.mem.indexOf(u8, src, "<ctrl3>") != null and std.mem.indexOf(u8, src, "<ctrl4>") != null) return .ctrl;
    if (std.mem.indexOf(u8, src, "<|tool_call_start|>") != null) return .pythonic;
    if (std.mem.indexOf(u8, src, "<function name=") != null) return .minicpm;
    return .none;
}

/// Special-token delimiter strings that must pass through `ChatReasoningSplitter` when
/// `has_tools == true` and `dialect != .none`, even if `tokenizer.json` flags them `special: true`.
pub fn dialectPassthroughMarkers(dialect: ToolDialect) []const []const u8 {
    return switch (dialect) {
        .none, .dsml, .minicpm => &.{},
        .qwen => &.{ "<tool_call>", "</tool_call>" },
        .muse => &.{
            muse_mod.MUSE_START_TAG,
            muse_mod.MUSE_MSG_TAG,
            muse_mod.MUSE_EOM_TAG,
            muse_mod.MUSE_EOT_TAG,
        },
        .inkling => &.{
            inkling_mod.INKLING_INVOKE_TAG,
            inkling_mod.INKLING_END_TAG,
            inkling_mod.INKLING_MODEL_TAG,
            inkling_mod.INKLING_TEXT_TAG,
            inkling_mod.INKLING_THINKING_TAG,
        },
        .mistral => &.{ "[TOOL_CALLS]", "[ARGS]" },
        .gemma => &.{ "<|tool_call>", "<tool_call|>" },
        .ctrl => &.{ "<ctrl3>", "<ctrl4>" },
        .pythonic => &.{ "<|tool_call_start|>", "<|tool_call_end|>" },
    };
}

pub fn freeParsedToolCalls(allocator: Allocator, calls: []ParsedToolCall) void {
    for (calls) |tc| {
        allocator.free(tc.name);
        allocator.free(tc.arguments);
    }
    allocator.free(calls);
}

/// Strip Inkling `<|content_thinking|>...<|end_message|>` segments before tool parsing.
/// An unclosed `<|content_thinking|>` truncates the remainder so a call drafted mid-thought
/// never executes. Returns `null` when no Inkling thinking tag is present.
fn withoutInklingThinking(allocator: Allocator, text: []const u8) Allocator.Error!?[]u8 {
    if (std.mem.indexOf(u8, text, inkling_mod.INKLING_THINKING_TAG) == null) return null;
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(allocator);
    var pos: usize = 0;
    while (pos < text.len) {
        const t_pos = std.mem.indexOfPos(u8, text, pos, inkling_mod.INKLING_THINKING_TAG) orelse {
            try out.appendSlice(allocator, text[pos..]);
            break;
        };
        try out.appendSlice(allocator, text[pos..t_pos]);
        const body_start = t_pos + inkling_mod.INKLING_THINKING_TAG.len;
        const end_pos = std.mem.indexOfPos(u8, text, body_start, inkling_mod.INKLING_END_TAG) orelse break;
        pos = end_pos + inkling_mod.INKLING_END_TAG.len;
    }
    return try out.toOwnedSlice(allocator);
}

/// Single completeness decision rule (#1796): `.whole` and `.repaired` calls always
/// execute; `.open` executes only when the model ended generation naturally; `.cut` and
/// `.unreadable` never execute.
fn isAcceptedRead(read: ReadStatus, text_end: TextEnd) bool {
    return switch (read) {
        .whole, .repaired => true,
        .open => text_end == .model_stop,
        .cut, .unreadable => false,
    };
}

/// Strip empty `<atem:function_calls>...</atem:function_calls>` wrappers left behind
/// after an accepted call's `<atem:invoke>` span is removed.
fn stripEmptyAtemWrappersAlloc(allocator: Allocator, text: []const u8) Allocator.Error![]u8 {
    const open = "<atem:function_calls>";
    const close = "</atem:function_calls>";
    if (std.mem.indexOf(u8, text, open) == null) return allocator.dupe(u8, text);
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(allocator);
    var pos: usize = 0;
    while (pos < text.len) {
        const op = std.mem.indexOfPos(u8, text, pos, open) orelse {
            try out.appendSlice(allocator, text[pos..]);
            break;
        };
        const after_op = op + open.len;
        if (std.mem.indexOfPos(u8, text, after_op, close)) |cl| {
            if (std.mem.trim(u8, text[after_op..cl], " \t\r\n").len == 0) {
                try out.appendSlice(allocator, text[pos..op]);
                pos = cl + close.len;
                continue;
            }
        }
        try out.appendSlice(allocator, text[pos..after_op]);
        pos = after_op;
    }
    return out.toOwnedSlice(allocator);
}

/// Length of the Muse header (`[<|start|>][assistant] to=<recipient><|message|>`) that `seg`
/// starts with; 0 when it starts with none.
fn museHeaderLen(seg: []const u8) usize {
    return switch (muse_mod.museThinkOpenerAt(seg)) {
        .self_opened, .direct => |len| len,
        .not_muse, .growing => 0,
    };
}

fn hasMuseHeader(text: []const u8) bool {
    var seg_start: usize = 0;
    while (true) {
        if (museHeaderLen(text[seg_start..]) > 0) return true;
        seg_start = std.mem.indexOfPos(u8, text, seg_start + 1, muse_mod.MUSE_START_TAG) orelse return false;
    }
}

/// Remove Inkling message framing from the text around accepted calls, one line per message.
/// Text with no Inkling call marker is returned unchanged.
fn stripInklingChannelFramingAlloc(allocator: Allocator, text: []const u8) Allocator.Error![]u8 {
    if (std.mem.indexOf(u8, text, inkling_mod.INKLING_INVOKE_TAG) == null) return allocator.dupe(u8, text);
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(allocator);
    var messages = std.mem.splitSequence(u8, text, inkling_mod.INKLING_MODEL_TAG);
    while (messages.next()) |message| {
        const body = try stripMarkersAlloc(allocator, message, &.{
            inkling_mod.INKLING_TEXT_TAG,
            inkling_mod.INKLING_INVOKE_TAG,
            inkling_mod.INKLING_END_TAG,
        });
        defer allocator.free(body);
        const trimmed = std.mem.trim(u8, body, " \t\r\n");
        if (trimmed.len == 0) continue;
        if (out.items.len > 0) try out.append(allocator, '\n');
        try out.appendSlice(allocator, trimmed);
    }
    return out.toOwnedSlice(allocator);
}

/// Remove Muse channel headers (`<|start|>...<|message|>` / leading `to=...<|message|>`)
/// and end markers (`<|eom|>`, `<|eot|>`) from remaining non-call content so channel
/// headers never leak when a Muse reply mixes a whole call and a cut/unreadable call.
/// Text with no Muse segment header is returned unchanged: its markers are the model's own text.
fn stripMuseChannelFramingAlloc(allocator: Allocator, text: []const u8) Allocator.Error![]u8 {
    if (!hasMuseHeader(text) or std.mem.indexOf(u8, text, "<|channel|>") != null) {
        return allocator.dupe(u8, text);
    }
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(allocator);
    var seg_start: usize = 0;
    while (seg_start < text.len) {
        const next = std.mem.indexOfPos(u8, text, seg_start + 1, muse_mod.MUSE_START_TAG) orelse text.len;
        const seg = text[seg_start..next];
        const body_raw = seg[museHeaderLen(seg)..];
        const no_marks = try stripMarkersAlloc(allocator, body_raw, &.{
            muse_mod.MUSE_START_TAG,
            muse_mod.MUSE_MSG_TAG,
            muse_mod.MUSE_EOM_TAG,
            muse_mod.MUSE_EOT_TAG,
        });
        defer allocator.free(no_marks);
        const no_empty = try stripEmptyAtemWrappersAlloc(allocator, no_marks);
        defer allocator.free(no_empty);
        const trimmed = std.mem.trim(u8, no_empty, " \t\r\n");
        if (trimmed.len > 0) {
            if (out.items.len > 0) try out.append(allocator, '\n');
            try out.appendSlice(allocator, trimmed);
        }
        seg_start = next;
    }
    return out.toOwnedSlice(allocator);
}

/// Remove the byte spans of accepted calls from `src`, preserving prose and any rejected
/// (cut/unreadable) calls in exact source order. Handles identical/overlapping spans
/// (such as bare JSON arrays whose elements share one span) by removing each span once,
/// and strips Muse and Inkling channel framing so message headers never leak.
fn buildRemainingContentAlloc(
    allocator: Allocator,
    src: []const u8,
    accepted_spans: []CallSpan,
) Allocator.Error![]u8 {
    // Insertion-sort spans by start offset (typically 1..8 calls).
    var i: usize = 1;
    while (i < accepted_spans.len) : (i += 1) {
        const key = accepted_spans[i];
        var j: usize = i;
        while (j > 0 and accepted_spans[j - 1].start > key.start) : (j -= 1) {
            accepted_spans[j] = accepted_spans[j - 1];
        }
        accepted_spans[j] = key;
    }

    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(allocator);
    var cursor: usize = 0;
    for (accepted_spans) |sp| {
        const s = @min(sp.start, src.len);
        const e = @min(sp.end, src.len);
        if (s > cursor) {
            try out.appendSlice(allocator, src[cursor..s]);
        }
        if (e > cursor) cursor = e;
    }
    if (cursor < src.len) {
        try out.appendSlice(allocator, src[cursor..]);
    }
    const muse_clean = try stripMuseChannelFramingAlloc(allocator, out.items);
    defer allocator.free(muse_clean);
    const clean = try stripInklingChannelFramingAlloc(allocator, muse_clean);
    defer allocator.free(clean);
    const content = try allocator.dupe(u8, std.mem.trim(u8, clean, " \t\r\n"));
    out.deinit(allocator);
    return content;
}

/// Single extraction and completeness chokepoint for both non-streaming and streaming
/// `/v1/chat/completions` (#1668, #1742, #1796):
/// 1. Strips Muse `to=self` reasoning (`withoutMuseReasoning`) and Inkling `<|content_thinking|>`.
/// 2. Runs dialect dispatch (`parseToolCallsFor`, which gives tag text its declared type), filters inferred raw-JSON calls,
///    and falls back to bare-JSON inference when no structured calls were proposed.
/// 3. Applies the single `ReadStatus` + `TextEnd` completeness gate BEFORE hoisting or schema
///    coercion. The caller applies `parallel_tool_calls` and forced `tool_choice` to the result.
/// 4. Returns `null` when zero calls pass (so the caller delivers the text and true finish_reason),
///    or `ParsedToolResult{ .calls, .content }` keeping good calls and placing any rejected calls'
///    text into `content` in order.
/// Caller owns returned `ParsedToolResult` (`deinit`).
pub fn parseToolCallsFromContentAlloc(
    allocator: Allocator,
    content_text: []const u8,
    tools_json: ?[]const u8,
    text_end: TextEnd,
) Allocator.Error!?ParsedToolResult {
    if (content_text.len == 0) return null;

    const no_muse = try muse_mod.withoutMuseReasoning(allocator, content_text);
    defer if (no_muse) |s| allocator.free(s);
    const after_muse = no_muse orelse content_text;

    const no_inkling = try withoutInklingThinking(allocator, after_muse);
    defer if (no_inkling) |s| allocator.free(s);
    const src = no_inkling orelse after_muse;
    if (src.len == 0) return null;

    var parsed_calls = try mlx_serve_text.tools_parse.parseToolCallsFor(allocator, src, false, tools_json);
    if (parsed_calls) |c| {
        if (tools_json) |tj| {
            parsed_calls = try mlx_serve_text.tools_schema.filterInferredBySchema(allocator, c, tj);
        }
    }
    const raw_calls = parsed_calls orelse
        (if (tools_json) |tj|
            try mlx_serve_text.tools_json_infer.inferBareJsonToolCallsFromContent(allocator, src, tj)
        else
            null) orelse
        return null;
    return takeToolCallsAlloc(allocator, raw_calls, content_text, src, tools_json, text_end);
}

/// Steps 2 (rejection) to 4 of `parseToolCallsFromContentAlloc`. Takes ownership of `raw_calls`, also when it fails.
/// `src` is the text that the call spans refer to.
fn takeToolCallsAlloc(
    allocator: Allocator,
    raw_calls: []ParsedToolCall,
    content_text: []const u8,
    src: []const u8,
    tools_json: ?[]const u8,
    text_end: TextEnd,
) Allocator.Error!?ParsedToolResult {
    // Partition proposals via the single completeness rule before any downstream mutation.
    var good: std.ArrayList(ParsedToolCall) = .empty;
    errdefer {
        for (good.items) |tc| {
            allocator.free(tc.name);
            allocator.free(tc.arguments);
        }
        good.deinit(allocator);
    }
    var accepted_spans: std.ArrayList(CallSpan) = .empty;
    defer accepted_spans.deinit(allocator);
    var rejected_count: usize = 0;

    // `raw_calls` owns every call until both lists have room. The loop then cannot fail: it moves each call to `good`
    // or frees it (#1912).
    {
        errdefer freeParsedToolCalls(allocator, raw_calls);
        try good.ensureTotalCapacityPrecise(allocator, raw_calls.len);
        try accepted_spans.ensureTotalCapacityPrecise(allocator, raw_calls.len);
    }
    for (raw_calls) |tc| {
        if (isAcceptedRead(tc.read, text_end)) {
            good.appendAssumeCapacity(tc);
            accepted_spans.appendAssumeCapacity(tc.span);
        } else {
            allocator.free(tc.name);
            allocator.free(tc.arguments);
            rejected_count += 1;
        }
    }
    allocator.free(raw_calls);

    if (good.items.len == 0) {
        good.deinit(allocator);
        return null;
    }

    const remaining_content = if (rejected_count == 0)
        try allocator.dupe(u8, visibleToolPreamble(content_text))
    else
        try buildRemainingContentAlloc(allocator, src, accepted_spans.items);
    errdefer allocator.free(remaining_content);

    const calls = try good.toOwnedSlice(allocator);
    errdefer freeParsedToolCalls(allocator, calls);

    if (tools_json) |tj| {
        try mlx_serve_text.tools_schema.hoistMisplacedRequiredParams(allocator, calls, tj);
        try mlx_serve_text.tools_schema.coerceToolArgsToSchema(allocator, calls, tj);
    }
    return .{
        .calls = calls,
        .content = remaining_content,
    };
}

/// Leading visible prose before the first tool-call markup opener (empty slice when the
/// reply starts directly with a tool call). Strips Muse (`to=self` / `to=<tool><|message|>`)
/// and Inkling (`<|content_thinking|>...<|end_message|>`, `<|message_model|>`, `<|content_text|>`)
/// channel framing so channel headers never leak into `message.content`.
pub fn visibleToolPreamble(content_text: []const u8) []const u8 {
    if (muse_mod.splitMuseChannels(content_text)) |ms| {
        return std.mem.trimEnd(u8, mlx_serve_text.tools_markup_trim.trimLeakedToolMarkup(ms.content), " \t\r\n");
    }
    var work = content_text;
    // Strip leading Inkling message/thinking headers before trimming at `<|content_invoke_tool_json|>`.
    while (true) {
        const t = inkling_mod.inklingStripMessageHead(work);
        if (std.mem.startsWith(u8, t, inkling_mod.INKLING_THINKING_TAG)) {
            const body = t[inkling_mod.INKLING_THINKING_TAG.len..];
            const em = std.mem.indexOf(u8, body, inkling_mod.INKLING_END_TAG) orelse return "";
            work = body[em + inkling_mod.INKLING_END_TAG.len ..];
            continue;
        }
        if (std.mem.startsWith(u8, t, inkling_mod.INKLING_TEXT_TAG)) {
            work = t[inkling_mod.INKLING_TEXT_TAG.len..];
            continue;
        }
        work = t;
        break;
    }
    if (std.mem.indexOf(u8, work, inkling_mod.INKLING_END_TAG)) |em| {
        if (std.mem.indexOf(u8, work[0..em], inkling_mod.INKLING_INVOKE_TAG) == null) {
            work = work[0..em];
        }
    }
    return std.mem.trimEnd(u8, mlx_serve_text.tools_markup_trim.trimLeakedToolMarkup(work), " \t\r\n");
}

/// Remove every occurrence of any marker in `markers` from `text`. Caller owns returned slice.
pub fn stripMarkersAlloc(allocator: Allocator, text: []const u8, markers: []const []const u8) Allocator.Error![]u8 {
    if (markers.len == 0 or text.len == 0) return allocator.dupe(u8, text);
    var any = false;
    for (markers) |m| {
        if (m.len > 0 and std.mem.indexOf(u8, text, m) != null) {
            any = true;
            break;
        }
    }
    if (!any) return allocator.dupe(u8, text);
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(allocator);
    var i: usize = 0;
    while (i < text.len) {
        var matched: ?usize = null;
        for (markers) |m| {
            if (m.len > 0 and std.mem.startsWith(u8, text[i..], m)) {
                matched = m.len;
                break;
            }
        }
        if (matched) |mlen| {
            i += mlen;
        } else {
            try out.append(allocator, text[i]);
            i += 1;
        }
    }
    return out.toOwnedSlice(allocator);
}

/// Clean passed-through Muse/Inkling channel special tokens from a plain-text reply that yielded
/// no tool calls, while leaving unparseable tool markup (e.g. `<tool_call>garbage</tool_call>`)
/// visible as text. Caller owns returned slice.
pub fn cleanNonToolTextAlloc(allocator: Allocator, dialect: ToolDialect, text: []const u8) Allocator.Error![]u8 {
    switch (dialect) {
        .muse => {
            if (muse_mod.splitMuseChannels(text)) |ms| {
                return allocator.dupe(u8, ms.content);
            }
            return stripMarkersAlloc(allocator, text, &.{
                muse_mod.MUSE_START_TAG,
                muse_mod.MUSE_MSG_TAG,
                muse_mod.MUSE_EOM_TAG,
                muse_mod.MUSE_EOT_TAG,
            });
        },
        .inkling => {
            if (inkling_mod.splitInklingChannels(text)) |is| {
                return allocator.dupe(u8, is.content);
            }
            const no_think = try withoutInklingThinking(allocator, text);
            defer if (no_think) |s| allocator.free(s);
            return stripMarkersAlloc(allocator, no_think orelse text, &.{
                inkling_mod.INKLING_MODEL_TAG,
                inkling_mod.INKLING_TEXT_TAG,
                inkling_mod.INKLING_THINKING_TAG,
                inkling_mod.INKLING_INVOKE_TAG,
                inkling_mod.INKLING_END_TAG,
            });
        },
        else => return allocator.dupe(u8, text),
    }
}

/// Streaming hold-back predicate: returns `true` as soon as `content_buf` contains any
/// tool-call opener or partial opener prefix so streaming never leaks raw tool markup into
/// `delta.content`.
pub fn streamShouldBufferForTools(content_buf: []const u8) bool {
    return mlx_serve_text.stream_gate.streamShouldBufferForTools(content_buf);
}

/// Finish reason of a reply with tool calls: `"tool_calls"` after a normal stop. Any other reason, such as
/// `"length"` or `"cancelled"`, stays, so the client sees that the reply was cut (#1888).
pub fn toolCallFinishReason(pre_parse: []const u8) []const u8 {
    return if (std.mem.eql(u8, pre_parse, "stop")) "tool_calls" else pre_parse;
}

/// Returns `false` when generation stopped due to a repetition loop (never execute a loop cut).
pub fn shouldParseToolCalls(finish_details: ?[]const u8) bool {
    const d = finish_details orelse return true;
    return !std.mem.eql(u8, d, "repetition_loop");
}

pub const narrowForced = mlx_serve_text.tools_choice.narrowForced;
pub const toolsDeclare = mlx_serve_text.tools_choice.toolsDeclare;
pub const declaresTools = mlx_serve_text.tools_choice.declaresTools;
pub const toolChoiceInstructionAlloc = mlx_serve_text.tools_choice.toolChoiceInstruction;
/// Forced tool-call opener gated by the single `detectToolDialect` owner: unknown
/// templates return `null` so the parser, forced opener, and startup report never disagree.
pub fn forcedToolOpenerAlloc(
    allocator: Allocator,
    template_src: []const u8,
    forced: ForcedTool,
) Allocator.Error!?[]u8 {
    if (detectToolDialect(template_src) == .none) return null;
    return mlx_serve_text.tools_choice.forcedToolOpener(allocator, template_src, forced);
}

/// Origin-tagged forced tool-call opener spans for `Tokenizer.encodeSpansAlloc`:
/// fixed dialect boilerplate is marked `.template` and any request-supplied tool name
/// is marked `.input` so control tokens inside a tool name never become special token IDs.
/// Fails closed (`null`) if the dialect opener cannot be split unambiguously into
/// `prefix ++ name ++ suffix`, never falling back to flat text.
pub fn forcedToolOpenerSpansAlloc(
    allocator: Allocator,
    template_src: []const u8,
    forced: ForcedTool,
) Allocator.Error!?root.RenderedSpans {
    if (detectToolDialect(template_src) == .none) return null;
    switch (forced) {
        .any => {
            const bytes = (try mlx_serve_text.tools_choice.forcedToolOpener(allocator, template_src, .any)) orelse return null;
            return .{
                .bytes = bytes,
                .origin = .template,
                .runs = &.{},
            };
        },
        .name => |name| {
            // Probe the exact insertion offset with two distinct 1-byte sentinels so even
            // names sharing boundary bytes with the dialect suffix (e.g. `a=` or `>`) split
            // at the exact single boundary without suffix growth into `name`.
            const probe0 = (try mlx_serve_text.tools_choice.forcedToolOpener(allocator, template_src, .{ .name = "\x00" })) orelse return null;
            defer allocator.free(probe0);
            const probe1 = (try mlx_serve_text.tools_choice.forcedToolOpener(allocator, template_src, .{ .name = "\x01" })) orelse return null;
            defer allocator.free(probe1);
            if (probe0.len == 0 or probe0.len != probe1.len) return null;

            var prefix_len: usize = 0;
            while (prefix_len < probe0.len and probe0[prefix_len] == probe1[prefix_len]) : (prefix_len += 1) {}
            if (prefix_len >= probe0.len) return null;
            if (probe0[prefix_len] != 0 or probe1[prefix_len] != 1) return null;
            const suffix = probe0[prefix_len + 1 ..];
            if (!std.mem.eql(u8, suffix, probe1[prefix_len + 1 ..])) return null;
            const prefix = probe0[0..prefix_len];

            const full = (try mlx_serve_text.tools_choice.forcedToolOpener(allocator, template_src, .{ .name = name })) orelse return null;
            errdefer allocator.free(full);

            const expected_len = std.math.add(usize, prefix.len + suffix.len, name.len) catch {
                allocator.free(full);
                return null;
            };
            if (full.len != expected_len or
                !std.mem.eql(u8, full[0..prefix.len], prefix) or
                !std.mem.eql(u8, full[prefix.len .. prefix.len + name.len], name) or
                !std.mem.eql(u8, full[prefix.len + name.len ..], suffix))
            {
                allocator.free(full);
                return null;
            }

            if (name.len == 0) {
                return .{
                    .bytes = full,
                    .origin = .template,
                    .runs = &.{},
                };
            }

            var run_count: usize = 1; // `.input` run for `name`
            if (prefix.len > 0) run_count += 1;
            if (suffix.len > 0) run_count += 1;
            const runs = try allocator.alloc(root.SpanRun, run_count);
            var idx: usize = 0;
            if (prefix.len > 0) {
                runs[idx] = .{ .end = prefix.len, .origin = .template };
                idx += 1;
            }
            runs[idx] = .{ .end = prefix.len + name.len, .origin = .input };
            idx += 1;
            if (suffix.len > 0) {
                runs[idx] = .{ .end = full.len, .origin = .template };
            }
            return .{
                .bytes = full,
                .origin = .input,
                .runs = runs,
            };
        },
    }
}

test "forcedToolOpenerSpansAlloc: marks dialect tags .template and tool name .input across boundary cases" {
    const gpa = std.testing.allocator;
    const qwen_tpl = "{% if tools %}<tool_call>\n<function={{ name }}>\n</tool_call>{% endif %}";
    const gemma_tpl = "{% if tools %}<ctrl3>{\"name\":\"x\"}<ctrl4>{% endif %}";
    const mistral_tpl = "{% if tools %}[TOOL_CALLS]x[ARGS]{}{% endif %}";

    // `.any` is pure `.template`.
    {
        var sp = (try forcedToolOpenerSpansAlloc(gpa, qwen_tpl, .any)).?;
        defer sp.deinit(gpa);
        try std.testing.expectEqualStrings("<tool_call>\n<function", sp.bytes);
        try std.testing.expectEqual(root.Origin.template, sp.origin);
        try std.testing.expectEqual(@as(usize, 0), sp.runs.len);
    }

    // Named cases including suffix-colliding boundary names (`a=`, `>`) and control-token text.
    const cases = [_]struct { tpl: []const u8, name: []const u8, prefix: []const u8, suffix: []const u8 }{
        .{ .tpl = qwen_tpl, .name = "get_weather", .prefix = "<tool_call>\n<function=", .suffix = ">\n" },
        .{ .tpl = qwen_tpl, .name = "a=", .prefix = "<tool_call>\n<function=", .suffix = ">\n" },
        .{ .tpl = qwen_tpl, .name = ">", .prefix = "<tool_call>\n<function=", .suffix = ">\n" },
        .{ .tpl = qwen_tpl, .name = "get<|im_start|>x", .prefix = "<tool_call>\n<function=", .suffix = ">\n" },
        .{ .tpl = gemma_tpl, .name = "get<|im_end|>x", .prefix = "<ctrl3>{\"name\":\"", .suffix = "\",\"arguments\":" },
        .{ .tpl = mistral_tpl, .name = "get[TOOL_CALLS]x", .prefix = "[TOOL_CALLS]", .suffix = "[ARGS]{" },
    };
    for (cases) |c| {
        var sp = (try forcedToolOpenerSpansAlloc(gpa, c.tpl, .{ .name = c.name })).?;
        defer sp.deinit(gpa);
        try std.testing.expectEqual(@as(usize, 3), sp.runs.len);
        try std.testing.expectEqual(root.Origin.template, sp.runs[0].origin);
        try std.testing.expectEqual(c.prefix.len, sp.runs[0].end);
        try std.testing.expectEqualStrings(c.prefix, sp.bytes[0..sp.runs[0].end]);
        try std.testing.expectEqual(root.Origin.input, sp.runs[1].origin);
        try std.testing.expectEqual(c.prefix.len + c.name.len, sp.runs[1].end);
        try std.testing.expectEqualStrings(c.name, sp.bytes[sp.runs[0].end..sp.runs[1].end]);
        try std.testing.expectEqual(root.Origin.template, sp.runs[2].origin);
        try std.testing.expectEqual(sp.bytes.len, sp.runs[2].end);
        try std.testing.expectEqualStrings(c.suffix, sp.bytes[sp.runs[1].end..sp.runs[2].end]);
    }

    // Unknown template fails closed (`null`).
    try std.testing.expect((try forcedToolOpenerSpansAlloc(gpa, "{{ messages[0].content }}", .{ .name = "x" })) == null);
}

test "error-path: forcedToolOpenerSpansAlloc" {
    const qsgate = @import("qsgate");
    const qwen_tpl = "{% if tools %}<tool_call>\n<function={{ name }}>\n</tool_call>{% endif %}";
    const runs = try qsgate.run(struct {
        fn body(a: Allocator, tpl: []const u8) !void {
            var sp_any = (try forcedToolOpenerSpansAlloc(a, tpl, .any)).?;
            defer sp_any.deinit(a);
            var sp_named = (try forcedToolOpenerSpansAlloc(a, tpl, .{ .name = "get<|im_start|>x" })).?;
            defer sp_named.deinit(a);
            try std.testing.expectEqual(@as(usize, 3), sp_named.runs.len);
        }
    }.body, .{qwen_tpl});
    try std.testing.expect(runs >= 2);
}

test "unsentContent: only the text after the sent part" {
    for ([_][3][]const u8{
        .{ "{\"a\":1}", "", "{\"a\":1}" },
        .{ "{\"a\":1}", "{\"a\"", ":1}" },
        // The visible text ends before the sent text does.
        .{ "Sure.", "Sure.\n", "" },
        // The parser trimmed the start that was sent.
        .{ "Hi <cut>", "\n\nHi ", "<cut>" },
        .{ "Hi\n<cut>", "Hi ", "\n<cut>" },
        // The visible text is a later message.
        .{ "Hello.", "Hot ", "Hello." },
    }) |c| try std.testing.expectEqualStrings(c[2], unsentContent(c[0], c[1]));
}

test "error-path: takeToolCallsAlloc" {
    const qsgate = @import("qsgate");
    _ = try qsgate.run(struct {
        const src = "Hi. <1><2>";
        const tools_json =
            \\[{"type":"function","function":{"name":"get","parameters":{"type":"object","properties":{"n":{"type":"integer"}},"required":["n"]}}}]
        ;

        fn go(a: Allocator) !void {
            // Two good calls, a good call before a cut one, and no good call.
            for ([_]struct { reads: [2]ReadStatus, calls: usize }{
                .{ .reads = .{ .whole, .whole }, .calls = 2 },
                .{ .reads = .{ .whole, .cut }, .calls = 1 },
                .{ .reads = .{ .cut, .cut }, .calls = 0 },
            }) |c| {
                const raw = try rawCalls(a, c.reads);
                var res = (try takeToolCallsAlloc(a, raw, src, src, tools_json, .length)) orelse {
                    try std.testing.expectEqual(c.calls, 0);
                    continue;
                };
                defer res.deinit(a);
                try std.testing.expectEqual(c.calls, res.calls.len);
            }
        }

        fn rawCalls(a: Allocator, reads: [2]ReadStatus) ![]ParsedToolCall {
            const calls = try a.alloc(ParsedToolCall, reads.len);
            var made: usize = 0;
            errdefer {
                for (calls[0..made]) |tc| {
                    a.free(tc.name);
                    a.free(tc.arguments);
                }
                a.free(calls);
            }
            for (reads, 0..) |read, i| {
                const name = try a.dupe(u8, "get");
                errdefer a.free(name);
                const start = 4 + 3 * i;
                calls[i] = .{ .name = name, .arguments = try a.dupe(u8, "{\"n\":\"1\"}"), .read = read, .span = .{ .start = start, .end = start + 3 } };
                made += 1;
            }
            return calls;
        }
    }.go, .{});
}
