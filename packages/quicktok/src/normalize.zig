// SPDX-License-Identifier: Apache-2.0

//! Single-owner OpenAI chat request normalizer (D10).
//!
//! Both `quickserve` and `gen_golden.py` route requests through
//! `normalizeChatRequestAlloc` so the template step receives the exact same
//! normalized `messages`, `tools`, `add_generation_prompt`, and
//! `chat_template_kwargs` payload.
//!
//! Rules:
//! - Refuses `continue_final_message: true` and non-null `documents` (`UnsupportedFeature`).
//! - Validates `messages` is a non-empty array of objects, each with a non-empty string `role`.
//! - `content`: string kept, `null` kept as JSON `null`, array flattened from
//!   `{"type":"text","text":"..."}` parts (any other part -> `UnsupportedContentPart`).
//! - `tool_calls`: parses JSON-string `arguments` into key-order-preserving JSON objects.
//! - Keeps the top-level `enable_thinking` and `reasoning_effort`; `fitTemplate` gives them to the template.
//! - Strips non-template OpenAI fields (`model`, `temperature`, `max_tokens`, `stream`, ...).
//! - Keeps the role `developer`, as transformers does. A server that wants another role changes the request (`canonicalRole`).

const std = @import("std");
const qsyaml = @import("qsyaml");
const diag = @import("diag.zig");
const mlx_serve_text = @import("mlx_serve_text");
const family = @import("template_family.zig");

const Allocator = std.mem.Allocator;

pub const NormalizeError = error{
    InvalidArg,
    InvalidUtf8,
    UnsupportedFeature,
    UnsupportedContentPart,
    OutOfMemory,
};

/// Maximum JSON container (`{}` / `[]`) nesting depth accepted across `quicktok` and
/// `quickserve` (#1616). Owned by `qsyaml.json` (`JSON-1`, #1708).
pub const MAX_JSON_NESTING_DEPTH: usize = qsyaml.json.MAX_NESTING_DEPTH;

/// Nesting limit for string-encoded `tool_calls[].function.arguments` JSON parsed and
/// embedded inside `messages[i].tool_calls[j].function.arguments` (depth 7 after
/// normalization), keeping the serialized output strictly within `MAX_JSON_NESTING_DEPTH`.
pub const MAX_TOOL_ARGS_NESTING_DEPTH: usize = MAX_JSON_NESTING_DEPTH - 8;

/// Re-export of the single-owner JSON nesting depth guard in `qsyaml.json` (`JSON-1`).
pub const checkJsonNestingDepth = qsyaml.json.checkNestingDepth;

/// OpenAI's other name for the role `system` is `developer`. Every other role is itself.
pub fn canonicalRole(role: []const u8) []const u8 {
    return if (std.mem.eql(u8, role, "developer")) "system" else role;
}

/// Checks the type of `chat_template_kwargs` and refuses `tools` in it: tool calls are parsed only for the
/// top-level `tools` (#1880).
pub fn validateTemplateKwargs(val: std.json.Value) error{InvalidArg}!void {
    switch (val) {
        .null => {},
        .object => |obj| if ((obj.get("tools") orelse std.json.Value.null) != .null) {
            diag.set("'tools' is not allowed in 'chat_template_kwargs'; use the top-level field 'tools'");
            return error.InvalidArg;
        },
        else => {
            diag.set("'chat_template_kwargs' must be an object");
            return error.InvalidArg;
        },
    }
}

/// Checks that `tools` is null or an array of objects, and names the entry that is not one (#2090).
pub fn validateTools(val: std.json.Value) error{InvalidArg}!void {
    switch (val) {
        .null => {},
        .array => |arr| for (arr.items, 0..) |tool, i| if (tool != .object) {
            diag.setFmt("'tools[{d}]' must be an object", .{i});
            return error.InvalidArg;
        },
        else => {
            diag.set("'tools' must be an array");
            return error.InvalidArg;
        },
    }
}

fn normalizeArguments(aa: Allocator, v: std.json.Value) NormalizeError!std.json.Value {
    return switch (v) {
        .object => v,
        .string => |s| {
            // A streamed call without arguments ends with an empty string.
            if (std.mem.trim(u8, s, " \t\r\n").len == 0) return .{ .object = .empty };
            const parsed = qsyaml.json.parseFromSliceLeakyMaxDepth(std.json.Value, aa, s, .{}, MAX_TOOL_ARGS_NESTING_DEPTH) catch |err| switch (err) {
                error.OutOfMemory => return error.OutOfMemory,
                error.NestingTooDeep => {
                    diag.set("tool_call 'arguments' JSON exceeds maximum nesting depth (120)");
                    return error.InvalidArg;
                },
                else => {
                    diag.set("tool_call 'arguments' string is not valid JSON");
                    return error.InvalidArg;
                },
            };
            if (parsed != .object) {
                diag.set("tool_call 'arguments' JSON must be an object");
                return error.InvalidArg;
            }
            return parsed;
        },
        else => {
            diag.set("tool_call 'arguments' must be a JSON string or object");
            return error.InvalidArg;
        },
    };
}

fn normalizeToolCalls(aa: Allocator, arr: []const std.json.Value) NormalizeError!std.json.Value {
    var out_calls = std.json.Array.init(aa);
    try out_calls.ensureTotalCapacity(arr.len);

    for (arr) |item| {
        if (item != .object) {
            diag.set("every element of 'tool_calls' must be an object");
            return error.InvalidArg;
        }
        var copy: std.json.ObjectMap = .empty;
        var it = item.object.iterator();
        while (it.next()) |entry| {
            const k = entry.key_ptr.*;
            const v = entry.value_ptr.*;
            if (std.mem.eql(u8, k, "function")) {
                if (v != .object) {
                    diag.set("'tool_calls[].function' must be an object");
                    return error.InvalidArg;
                }
                var fcopy: std.json.ObjectMap = .empty;
                var fit = v.object.iterator();
                while (fit.next()) |fe| {
                    const fk = fe.key_ptr.*;
                    const fv = fe.value_ptr.*;
                    if (std.mem.eql(u8, fk, "arguments")) {
                        try fcopy.put(aa, fk, try normalizeArguments(aa, fv));
                    } else {
                        try fcopy.put(aa, fk, fv);
                    }
                }
                try copy.put(aa, k, .{ .object = fcopy });
            } else if (std.mem.eql(u8, k, "arguments")) {
                try copy.put(aa, k, try normalizeArguments(aa, v));
            } else {
                try copy.put(aa, k, v);
            }
        }
        out_calls.appendAssumeCapacity(.{ .object = copy });
    }
    return .{ .array = out_calls };
}

fn normalizeMessage(aa: Allocator, item: std.json.Value) NormalizeError!std.json.Value {
    if (item != .object) {
        diag.set("every element of 'messages' must be an object");
        return error.InvalidArg;
    }
    const role_val = item.object.get("role") orelse {
        diag.set("every message must include a string 'role'");
        return error.InvalidArg;
    };
    if (role_val != .string) {
        diag.set("every message must include a string 'role'");
        return error.InvalidArg;
    }
    if (role_val.string.len == 0) {
        diag.set("message 'role' must not be empty");
        return error.InvalidArg;
    }

    const is_assistant = std.mem.eql(u8, role_val.string, "assistant");
    var reasoning_content: ?[]const u8 = null;
    var reasoning_fallback: ?[]const u8 = null;

    var copy: std.json.ObjectMap = .empty;
    var it = item.object.iterator();
    while (it.next()) |entry| {
        const k = entry.key_ptr.*;
        const v = entry.value_ptr.*;
        if (std.mem.eql(u8, k, "content")) {
            switch (v) {
                .string, .null => try copy.put(aa, k, v),
                .array => |parts| {
                    var joined: std.ArrayList(u8) = .empty;
                    for (parts.items) |part| {
                        if (part != .object) {
                            diag.set("message 'content' array parts must be objects");
                            return error.InvalidArg;
                        }
                        const ptype_val = part.object.get("type") orelse {
                            diag.set("message content part must have a string 'type'");
                            return error.InvalidArg;
                        };
                        if (ptype_val != .string) {
                            diag.set("message content part must have a string 'type'");
                            return error.InvalidArg;
                        }
                        if (!std.mem.eql(u8, ptype_val.string, "text")) {
                            diag.setFmt("only text content parts are supported (got '{s}')", .{ptype_val.string});
                            return error.UnsupportedContentPart;
                        }
                        const text_val = part.object.get("text") orelse {
                            diag.set("text content part must have a string 'text'");
                            return error.InvalidArg;
                        };
                        if (text_val != .string) {
                            diag.set("text content part must have a string 'text'");
                            return error.InvalidArg;
                        }
                        try joined.appendSlice(aa, text_val.string);
                    }
                    try copy.put(aa, k, .{ .string = joined.items });
                },
                else => {
                    diag.set("message 'content' must be a string, null, or array of text parts");
                    return error.InvalidArg;
                },
            }
        } else if (std.mem.eql(u8, k, "tool_calls")) {
            switch (v) {
                .null => try copy.put(aa, k, .null),
                .array => |arr| try copy.put(aa, k, try normalizeToolCalls(aa, arr.items)),
                else => {
                    diag.set("message 'tool_calls' must be an array");
                    return error.InvalidArg;
                },
            }
        } else if (std.mem.eql(u8, k, "reasoning_content")) {
            switch (v) {
                .null => {},
                .string => |s| if (is_assistant and s.len > 0) {
                    reasoning_content = s;
                },
                else => {
                    diag.set("message 'reasoning_content' must be a string or null");
                    return error.InvalidArg;
                },
            }
        } else if (std.mem.eql(u8, k, "reasoning")) {
            switch (v) {
                .null => {},
                .string => |s| if (is_assistant and s.len > 0) {
                    reasoning_fallback = s;
                },
                else => {
                    diag.set("message 'reasoning' must be a string or null");
                    return error.InvalidArg;
                },
            }
        } else {
            try copy.put(aa, k, v);
        }
    }

    // Match mlx-serve multi-turn serialization: emit `reasoning_content` on assistant
    // messages only when non-empty (falling back to `reasoning`); omit both keys when
    // absent, null, empty, or on non-assistant roles so templates checking
    // `'reasoning_content' in message` behave identically.
    if (reasoning_content orelse reasoning_fallback) |rc| {
        try copy.put(aa, "reasoning_content", .{ .string = rc });
    }
    return .{ .object = copy };
}

fn checkContinueFinalMessage(val: std.json.Value) NormalizeError!void {
    switch (val) {
        .null => {},
        .bool => |b| if (b) {
            diag.set("'continue_final_message' is not supported");
            return error.UnsupportedFeature;
        },
        else => {
            diag.set("'continue_final_message' must be a boolean");
            return error.InvalidArg;
        },
    }
}

pub const ToolChoice = union(enum) {
    auto,
    none,
    required,
    function: []const u8,
};

/// Single-owner OpenAI `tool_choice` validator shared by `quicktok` and `quickserve` (#1619, #1668).
/// - `null` or `"auto"` -> `.auto` (keep `tools`)
/// - `"none"` -> `.none` (suppress `tools` from template rendering)
/// - `"required"` -> `.required` (require calling one of the declared tools)
/// - `{"type":"function","function":{"name":"..."}}` -> `.function` (require calling that named tool)
/// - any other type, string, or malformed object -> `error.InvalidArg`
pub fn validateToolChoice(val: std.json.Value) NormalizeError!ToolChoice {
    switch (val) {
        .null => return .auto,
        .string => |s| {
            if (std.mem.eql(u8, s, "auto")) return .auto;
            if (std.mem.eql(u8, s, "none")) return .none;
            if (std.mem.eql(u8, s, "required")) return .required;
            diag.set("'tool_choice' must be \"auto\", \"none\", \"required\", or a function object");
            return error.InvalidArg;
        },
        .object => |obj| {
            const tv = obj.get("type") orelse {
                diag.set("'tool_choice' object missing string 'type'");
                return error.InvalidArg;
            };
            if (tv != .string or !std.mem.eql(u8, tv.string, "function")) {
                diag.set("'tool_choice' object 'type' must be \"function\"");
                return error.InvalidArg;
            }
            const fv = obj.get("function") orelse {
                diag.set("'tool_choice' function object missing 'function'");
                return error.InvalidArg;
            };
            if (fv != .object) {
                diag.set("'tool_choice.function' must be an object");
                return error.InvalidArg;
            }
            const nv = fv.object.get("name") orelse {
                diag.set("'tool_choice.function' missing non-empty string 'name'");
                return error.InvalidArg;
            };
            if (nv != .string or nv.string.len == 0) {
                diag.set("'tool_choice.function.name' must be a non-empty string");
                return error.InvalidArg;
            }
            return .{ .function = nv.string };
        },
        else => {
            diag.set("'tool_choice' must be a string or object");
            return error.InvalidArg;
        },
    }
}

/// Validates a parsed `ToolChoice` against the request's optional `tools` JSON value and returns
/// the narrowed `ForcedTool` (or `null` for `.auto` / `.none`).
pub fn resolveForcedTool(choice: ToolChoice, tools_val: ?std.json.Value) NormalizeError!?mlx_serve_text.tools_choice.ForcedTool {
    const raw_forced: mlx_serve_text.tools_choice.ForcedTool = switch (choice) {
        .auto, .none => return null,
        .required => .any,
        .function => |name| .{ .name = name },
    };
    if (!mlx_serve_text.tools_choice.declaresTools(tools_val)) {
        diag.set("'tool_choice' requires a non-empty 'tools' array");
        return error.InvalidArg;
    }
    const forced = mlx_serve_text.tools_choice.narrowForced(raw_forced, tools_val);
    if (forced == .name and !mlx_serve_text.tools_choice.toolsDeclare(tools_val, forced.name)) {
        diag.setFmt("tool_choice names function \"{s}\", which is not in tools", .{forced.name});
        return error.InvalidArg;
    }
    return forced;
}

pub fn normalizeChatRequestAlloc(allocator: Allocator, raw_json: []const u8) NormalizeError![]u8 {
    diag.clear();
    if (!std.unicode.utf8ValidateSlice(raw_json)) {
        diag.set("request JSON is not valid UTF-8");
        return error.InvalidUtf8;
    }
    var arena = std.heap.ArenaAllocator.init(allocator);
    defer arena.deinit();
    const aa = arena.allocator();

    const parsed = qsyaml.json.parseFromSliceLeaky(std.json.Value, aa, raw_json, .{}) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        error.NestingTooDeep => {
            diag.set("request JSON exceeds maximum nesting depth (128)");
            return error.InvalidArg;
        },
        else => {
            diag.set("malformed JSON request");
            return error.InvalidArg;
        },
    };
    if (parsed != .object) {
        diag.set("request body must be a JSON object");
        return error.InvalidArg;
    }
    const root = parsed.object;

    if (root.get("continue_final_message")) |cfm| {
        try checkContinueFinalMessage(cfm);
    }
    if (root.get("documents")) |docs| {
        if (docs != .null) {
            diag.set("'documents' is not supported");
            return error.UnsupportedFeature;
        }
    }
    const tool_choice: ToolChoice = if (root.get("tool_choice")) |tc|
        try validateToolChoice(tc)
    else
        .auto;

    const tools_opt = root.get("tools");
    if (tools_opt) |tools| try validateTools(tools);

    const forced_tool = try resolveForcedTool(tool_choice, tools_opt);

    const msgs_val = root.get("messages") orelse {
        diag.set("'messages' must be a non-empty array");
        return error.InvalidArg;
    };
    if (msgs_val != .array) {
        diag.set("'messages' must be a non-empty array");
        return error.InvalidArg;
    }
    if (msgs_val.array.items.len == 0) {
        diag.set("'messages' must not be empty");
        return error.InvalidArg;
    }

    var norm_msgs = std.json.Array.init(aa);
    try norm_msgs.ensureTotalCapacity(msgs_val.array.items.len + 1);
    for (msgs_val.array.items) |m| {
        norm_msgs.appendAssumeCapacity(try normalizeMessage(aa, m));
    }

    if (forced_tool) |ft| {
        const instr = std.mem.trim(u8, try mlx_serve_text.tools_choice.toolChoiceInstruction(aa, ft), "\n");
        const first_is_system = norm_msgs.items.len > 0 and
            norm_msgs.items[0] == .object and
            if (norm_msgs.items[0].object.get("role")) |rv|
                (rv == .string and std.mem.eql(u8, canonicalRole(rv.string), "system"))
            else
                false;
        if (first_is_system) {
            var sys_obj = &norm_msgs.items[0].object;
            if (sys_obj.get("content")) |cv| {
                if (cv == .string and cv.string.len > 0) {
                    const merged = try std.mem.concat(aa, u8, &.{ cv.string, "\n\n", instr });
                    try sys_obj.put(aa, "content", .{ .string = merged });
                } else {
                    try sys_obj.put(aa, "content", .{ .string = instr });
                }
            } else {
                try sys_obj.put(aa, "content", .{ .string = instr });
            }
        } else {
            var sys_obj: std.json.ObjectMap = .empty;
            try sys_obj.put(aa, "role", .{ .string = "system" });
            try sys_obj.put(aa, "content", .{ .string = instr });
            try norm_msgs.insert(0, .{ .object = sys_obj });
        }
    }

    const add_generation_prompt: bool = if (root.get("add_generation_prompt")) |agp| switch (agp) {
        .null => true,
        .bool => |b| b,
        else => {
            diag.set("'add_generation_prompt' must be a boolean");
            return error.InvalidArg;
        },
    } else true;

    var out: std.json.ObjectMap = .empty;
    try out.put(aa, "messages", .{ .array = norm_msgs });
    try out.put(aa, "add_generation_prompt", .{ .bool = add_generation_prompt });

    if (tools_opt) |tools| {
        if (tools == .array and tool_choice != .none) {
            try out.put(aa, "tools", tools);
        }
    }

    // A value of another type counts as absent, as in mlx-serve.
    if (root.get("enable_thinking")) |v| if (v == .bool) try out.put(aa, "enable_thinking", v);
    if (root.get("reasoning_effort")) |v| if (v == .string) try out.put(aa, "reasoning_effort", v);

    if (root.get("chat_template_kwargs")) |kwargs| {
        try validateTemplateKwargs(kwargs);
        if (kwargs == .object) {
            if (kwargs.object.get("continue_final_message")) |cfm| {
                try checkContinueFinalMessage(cfm);
            }
            if (kwargs.object.get("documents")) |docs| {
                if (docs != .null) {
                    diag.set("'documents' is not supported");
                    return error.UnsupportedFeature;
                }
            }
            try out.put(aa, "chat_template_kwargs", kwargs);
        }
    }

    return std.json.Stringify.valueAlloc(allocator, std.json.Value{ .object = out }, .{});
}

/// Changes a normalized request to what the template `tpl` can read, as mlx-serve does. `aa` keeps what is added.
pub fn fitTemplate(aa: Allocator, request: *std.json.ObjectMap, tpl: []const u8) Allocator.Error!void {
    const string_content = family.requiresStringContent(tpl);
    const reasoning_field = family.requiresReasoningField(tpl);
    if (string_content or reasoning_field) for (request.get("messages").?.array.items) |*m| {
        const message = &m.object;
        if (string_content and (message.get("content") orelse .null) == .null) {
            try message.put(aa, "content", .{ .string = "" });
        }
        if (reasoning_field and std.mem.eql(u8, message.get("role").?.string, "assistant") and !message.contains("reasoning_content")) {
            try message.put(aa, "reasoning_content", .{ .string = "" });
        }
    };
    if (family.requiresToolKeys(tpl)) if (request.get("tools")) |tools| for (tools.array.items) |*tool| {
        if (tool.* != .object) continue;
        const function = tool.object.getPtr("function") orelse continue;
        if (function.* != .object) continue;
        if (!function.object.contains("description")) try function.object.put(aa, "description", .{ .string = "" });
        if (!function.object.contains("parameters")) {
            var parameters: std.json.ObjectMap = .empty;
            try parameters.put(aa, "type", .{ .string = "object" });
            try parameters.put(aa, "properties", .{ .object = .empty });
            try function.object.put(aa, "parameters", .{ .object = parameters });
        }
    };
    try fitThinking(aa, request, tpl);
}

/// Puts the top-level `enable_thinking` and `reasoning_effort` among the globals of the template, in the words that it
/// knows. They win over `chat_template_kwargs`. A request without them keeps its kwargs and the template's defaults.
fn fitThinking(aa: Allocator, request: *std.json.ObjectMap, tpl: []const u8) Allocator.Error!void {
    if (!request.contains("enable_thinking") and !request.contains("reasoning_effort")) return;
    var globals: std.json.ObjectMap = if (request.get("chat_template_kwargs")) |kwargs| kwargs.object else .empty;
    const enable = request.get("enable_thinking") orelse globals.get("enable_thinking") orelse .null;
    const effort_value = request.get("reasoning_effort") orelse globals.get("reasoning_effort") orelse .null;
    const effort: ?[]const u8 = if (effort_value == .string) effort_value.string else null;
    const thinking = (enable == .bool and enable.bool) or (effort != null and !std.mem.eql(u8, effort.?, "none"));

    try globals.put(aa, "enable_thinking", .{ .bool = thinking or family.refusesThinkingOff(tpl) });
    if (family.readsThinkingMode(tpl)) {
        try globals.put(aa, "thinking_mode", .{ .string = if (thinking) "thinking" else "chat" });
    }
    // Some templates turn thinking off only by the effort.
    if (effort != null or !thinking) {
        try globals.put(aa, "reasoning_effort", .{ .string = family.effortWord(tpl, effort, thinking) });
        if (family.readsStrength(tpl)) {
            try globals.put(aa, "reasoning_strength", .{ .string = family.strengthWord(effort, thinking) });
        }
    }
    try request.put(aa, "chat_template_kwargs", .{ .object = globals });
}

test "error-path: fitTemplate, fitThinking" {
    const qsgate = @import("qsgate");
    const runs = try qsgate.run(struct {
        fn body(a: Allocator) !void {
            var arena = std.heap.ArenaAllocator.init(a);
            defer arena.deinit();
            const aa = arena.allocator();
            var request = (try std.json.parseFromSliceLeaky(std.json.Value, aa,
                \\{"messages":[{"role":"assistant"}],"tools":[{"function":{"name":"f"}}],"reasoning_effort":"low"}
            , .{})).object;
            try fitTemplate(aa, &request, "<|channel|> 'ifm|think' fn.description | tojson thinking_mode reasoning_strength");
            try std.testing.expectEqual(4, request.get("chat_template_kwargs").?.object.count());

            var bare = (try std.json.parseFromSliceLeaky(std.json.Value, aa, "{\"enable_thinking\":false}", .{})).object;
            try fitThinking(aa, &bare, "");
            try std.testing.expectEqualStrings("no_think", bare.get("chat_template_kwargs").?.object.get("reasoning_effort").?.string);
        }
    }.body, .{});
    try std.testing.expect(runs >= 2);
}
