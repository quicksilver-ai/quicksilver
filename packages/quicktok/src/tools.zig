// SPDX-License-Identifier: Apache-2.0

//! Single-owner tool-call extraction, streaming hold-back gate, and `tool_choice`
//! opener helpers backed directly by the pinned `mlx_serve_text` vendor adapter (#1668).

const std = @import("std");
const mlx_serve_text = @import("mlx_serve_text");
const normalize = @import("normalize.zig");

const Allocator = std.mem.Allocator;

pub const ParsedToolCall = mlx_serve_text.tools_parse.ParsedToolCall;
pub const ForcedTool = mlx_serve_text.tools_choice.ForcedTool;
pub const ToolScan = mlx_serve_text.stream_gate.ToolScan;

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

fn withinRawBracketDepth(text: []const u8, max_depth: usize) bool {
    var depth: usize = 0;
    for (text) |b| {
        switch (b) {
            '{', '[' => {
                depth += 1;
                if (depth > max_depth) return false;
            },
            '}', ']' => depth -|= 1,
            else => {},
        }
    }
    return true;
}

/// Single extraction chokepoint for both non-streaming and streaming `/v1/chat/completions`:
/// strips Muse `to=self` reasoning (`withoutMuseReasoning`) and Inkling `<|content_thinking|>`,
/// enforces the JSON nesting-depth guard before any parser runs (preventing `std.json.Stringify`
/// panics past 256 levels), runs dialect dispatch (`parseToolCallsFromContent`), filters
/// inferred raw-JSON calls, falls back to bare-JSON inference against declared `tools_json`,
/// enforces `parallel_tool_calls: false`, hoists misplaced required params, and coerces
/// argument types (matching `mlx-serve` pipeline order).
/// Caller owns returned slice and each call's `name` and `arguments` (`freeParsedToolCalls`).
pub fn parseToolCallsFromContentAlloc(
    allocator: Allocator,
    content_text: []const u8,
    tools_json: ?[]const u8,
    allow_parallel: bool,
) Allocator.Error!?[]ParsedToolCall {
    if (content_text.len == 0) return null;

    const no_muse = try muse_mod.withoutMuseReasoning(allocator, content_text);
    defer if (no_muse) |s| allocator.free(s);
    const after_muse = no_muse orelse content_text;

    const no_inkling = try withoutInklingThinking(allocator, after_muse);
    defer if (no_inkling) |s| allocator.free(s);
    const src = no_inkling orelse after_muse;
    if (src.len == 0) return null;

    // Fail-closed JSON nesting guard before any model-output parser runs (#1616/#1668):
    // guards raw nesting, lone-quote XML preambles, and string-encoded JSON arguments.
    // Too-deep replies return `null` (stay visible as text, no call made, never panic).
    if (!normalize.checkJsonNestingDepth(src, normalize.MAX_JSON_NESTING_DEPTH) or
        !withinRawBracketDepth(src, normalize.MAX_JSON_NESTING_DEPTH))
    {
        return null;
    }
    if (tools_json) |tj| {
        if (!normalize.checkJsonNestingDepth(tj, normalize.MAX_JSON_NESTING_DEPTH)) return null;
    }

    var parsed_calls = try mlx_serve_text.tools_parse.parseToolCallsFromContent(allocator, src);
    if (parsed_calls) |c| {
        if (tools_json) |tj| {
            parsed_calls = try mlx_serve_text.tools_schema.filterInferredBySchema(allocator, c, tj);
        }
    }
    var calls = parsed_calls orelse
        (if (tools_json) |tj|
            try mlx_serve_text.tools_json_infer.inferBareJsonToolCallsFromContent(allocator, src, tj)
        else
            null) orelse
        return null;

    if (!allow_parallel and calls.len > 1) {
        for (calls[1..]) |tc| {
            allocator.free(tc.name);
            allocator.free(tc.arguments);
        }
        const kept = calls[0];
        allocator.free(calls);
        const one = try allocator.alloc(ParsedToolCall, 1);
        one[0] = kept;
        calls = one;
    }

    if (tools_json) |tj| {
        try mlx_serve_text.tools_schema.hoistMisplacedRequiredParams(allocator, calls, tj);
        try mlx_serve_text.tools_schema.coerceToolArgsToSchema(allocator, calls, tj);
    }
    return calls;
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

/// Finish reason when tool calls were extracted: preserves `"length"` on truncated outputs
/// so clients can detect and recover from max_tokens cutoffs instead of executing half-args.
pub fn toolCallFinishReason(pre_parse: []const u8) []const u8 {
    return if (std.mem.eql(u8, pre_parse, "length")) "length" else "tool_calls";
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
