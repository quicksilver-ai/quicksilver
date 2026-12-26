// SPDX-License-Identifier: Apache-2.0

//! Single-owner tool-call extraction, streaming hold-back gate, and `tool_choice`
//! opener helpers backed directly by the pinned `mlx_serve_text` vendor adapter (#1668).

const std = @import("std");
const mlx_serve_text = @import("mlx_serve_text");

const Allocator = std.mem.Allocator;

pub const ParsedToolCall = mlx_serve_text.tools_parse.ParsedToolCall;
pub const ForcedTool = mlx_serve_text.tools_choice.ForcedTool;
pub const ToolScan = mlx_serve_text.stream_gate.ToolScan;

pub fn freeParsedToolCalls(allocator: Allocator, calls: []ParsedToolCall) void {
    for (calls) |tc| {
        allocator.free(tc.name);
        allocator.free(tc.arguments);
    }
    allocator.free(calls);
}

/// Single extraction chokepoint for both non-streaming and streaming `/v1/chat/completions`:
/// dialect dispatch (`parseToolCallsFromContent`), schema filtering of heuristically inferred
/// raw-JSON calls, bare-JSON fallback against declared `tools_json`, `parallel_tool_calls: false`
/// clamping to the first call, misplaced required-param hoisting, and JSON-schema type coercion.
/// Caller owns returned slice and each call's `name` and `arguments` (`freeParsedToolCalls`).
pub fn parseToolCallsFromContentAlloc(
    allocator: Allocator,
    content_text: []const u8,
    tools_json: ?[]const u8,
    allow_parallel: bool,
) Allocator.Error!?[]ParsedToolCall {
    if (content_text.len == 0) return null;

    var parsed_calls = try mlx_serve_text.tools_parse.parseToolCallsFromContent(allocator, content_text);
    if (parsed_calls) |c| {
        if (tools_json) |tj| {
            parsed_calls = try mlx_serve_text.tools_schema.filterInferredBySchema(allocator, c, tj);
        }
    }
    var calls = parsed_calls orelse
        (if (tools_json) |tj|
            try mlx_serve_text.tools_json_infer.inferBareJsonToolCallsFromContent(allocator, content_text, tj)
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
/// reply starts directly with a tool call). Identical across streaming and non-streaming.
pub fn visibleToolPreamble(content_text: []const u8) []const u8 {
    return std.mem.trimEnd(u8, mlx_serve_text.tools_markup_trim.trimLeakedToolMarkup(content_text), " \t\r\n");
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
pub const forcedToolOpenerAlloc = mlx_serve_text.tools_choice.forcedToolOpener;
