// SPDX-License-Identifier: MIT

//! What one family of chat templates needs that others do not: its words for `reasoning_effort`, and fields that it
//! raises without. Copied from `src/host/chat/{effort,serialize,render}.zig` of mlx-serve (Copyright (c) 2026 David
//! Dalcu), which import too much of their host to be in the adapter. `SOURCE_COMMIT` is the commit that this file was
//! compared with; a test fails when `quickpack.yaml` pins another one. Then compare again.

const std = @import("std");
const mlx_serve_text = @import("mlx_serve_text");

pub const SOURCE_COMMIT = "e45223b83778aacd67d76ff76902c55cf9a2e864";

fn has(tpl: []const u8, text: []const u8) bool {
    return std.mem.indexOf(u8, tpl, text) != null;
}

fn oneOf(word: []const u8, words: []const []const u8) bool {
    for (words) |w| if (std.mem.eql(u8, word, w)) return true;
    return false;
}

fn isLow(e: []const u8) bool {
    return oneOf(e, &.{ "none", "minimal", "low" });
}

fn isMax(e: []const u8) bool {
    return oneOf(e, &.{ "xhigh", "max", "ultra" });
}

/// K2-Horizon raises on an assistant message without a reasoning field.
pub fn requiresReasoningField(tpl: []const u8) bool {
    return has(tpl, "'ifm|think'");
}

/// gpt-oss looks for text in `message.content` when the key is there, and LFM2 turns content that is not a string
/// into JSON: null content gives an error in one and the text "null" in the other.
pub fn requiresStringContent(tpl: []const u8) bool {
    return has(tpl, "<|channel|>") or has(tpl, "if content is not string");
}

/// Muse 1.0 raises on a tool without a description or parameters.
pub fn requiresToolKeys(tpl: []const u8) bool {
    return has(tpl, "fn.description | tojson");
}

fn isKolibri(tpl: []const u8) bool {
    return has(tpl, "_sv_reasoning_effort");
}

fn isQwen4(tpl: []const u8) bool {
    return has(tpl, "'xhigh'") and has(tpl, "'off'") and !isKolibri(tpl);
}

fn isQwen38(tpl: []const u8) bool {
    return has(tpl, "'xhigh'") and !isKolibri(tpl) and !isQwen4(tpl);
}

fn qwen4(effort: ?[]const u8, thinking: bool) []const u8 {
    if (!thinking) return "off";
    const e = effort orelse return "high";
    if (isMax(e)) return "xhigh";
    return if (isLow(e)) "low" else "high";
}

fn dsv4(effort: ?[]const u8) []const u8 {
    const e = effort orelse return "low";
    if (std.mem.eql(u8, e, "high")) return "high";
    return if (isMax(e)) "max" else "low";
}

fn dsv41(effort: ?[]const u8) []const u8 {
    const e = effort orelse return "high";
    if (isLow(e)) return "low";
    if (std.mem.eql(u8, e, "medium")) return "medium";
    return if (isMax(e)) "max" else "high";
}

fn mistral(effort: ?[]const u8, thinking: bool) []const u8 {
    if (!thinking) return "none";
    const e = effort orelse return "high";
    if (std.mem.eql(u8, e, "none")) return "none";
    if (isLow(e)) return "low";
    return if (isMax(e)) "max" else "high";
}

fn glm5(effort: ?[]const u8) []const u8 {
    const e = effort orelse return "max";
    if (isLow(e)) return "low";
    return if (oneOf(e, &.{ "medium", "high" })) "high" else "max";
}

fn qwen38(effort: ?[]const u8, thinking: bool) []const u8 {
    if (!thinking) return "low";
    const e = effort orelse return "low";
    if (std.mem.eql(u8, e, "medium")) return "medium";
    return if (isLow(e)) "low" else "xhigh";
}

fn muse15(effort: ?[]const u8, thinking: bool) []const u8 {
    if (!thinking) return "low";
    const e = effort orelse return "high";
    if (isLow(e)) return "low";
    if (std.mem.eql(u8, e, "medium")) return "medium";
    return if (isMax(e)) "xhigh" else "high";
}

fn k2(effort: ?[]const u8) []const u8 {
    const e = effort orelse return "high";
    if (std.mem.eql(u8, e, "medium")) return "medium";
    return if (isLow(e)) "low" else "high";
}

const LEVELS = [_][]const u8{ "minimal", "low", "medium", "high", "xhigh", "max" };

fn kolibri(effort: ?[]const u8, thinking: bool) []const u8 {
    if (!thinking) return "none";
    const e = effort orelse return "high";
    for (LEVELS) |w| if (std.mem.eql(u8, e, w)) return w;
    return "high";
}

/// Inkling raises on a word that its own map does not have.
fn inkling(tpl: []const u8, effort: ?[]const u8, thinking: bool) []const u8 {
    if (!thinking) return "none";
    const e = effort orelse return "high";
    inline for (LEVELS) |w| if (std.mem.eql(u8, e, w)) {
        if (has(tpl, "\"" ++ w ++ "\":")) return w;
        return if (comptime std.mem.eql(u8, w, "xhigh")) "max" else "high";
    };
    return "high";
}

/// The word for `effort`, which is the client's or null. The order of the families matters: more than one
/// of them has 'xhigh'.
pub fn effortWord(tpl: []const u8, effort: ?[]const u8, thinking: bool) []const u8 {
    if (requiresReasoningField(tpl)) return k2(effort);
    if (readsThinkingMode(tpl)) return if (has(tpl, "(range 1-100")) dsv41(effort) else dsv4(effort);
    if (isQwen4(tpl)) return qwen4(effort, thinking);
    if (mlx_serve_text.muse.isMuseEffortTemplate(tpl)) return muse15(effort, thinking);
    if (isQwen38(tpl)) return qwen38(effort, thinking);
    if (has(tpl, "[MODEL_SETTINGS]")) return mistral(effort, thinking);
    if (has(tpl, "reasoning_effort in ['low', 'high']")) return glm5(effort);
    if (isKolibri(tpl)) return kolibri(effort, thinking);
    if (has(tpl, "Thinking effort level")) return inkling(tpl, effort, thinking);
    if (has(tpl, "\"Reasoning: \" + reasoning_effort")) return if (thinking) k2(effort) else "low";
    // Hy3's pair. A template that reads neither ignores the word.
    return if (thinking) "high" else "no_think";
}

/// The word for `reasoning_strength` of Muse 1.0.
pub fn strengthWord(effort: ?[]const u8, thinking: bool) []const u8 {
    if (!thinking) return "low";
    const e = effort orelse return "high";
    if (isLow(e)) return "low";
    return if (std.mem.eql(u8, e, "medium")) "medium" else "high";
}

/// Some templates raise when thinking is turned off. They get the lowest effort instead.
pub fn refusesThinkingOff(tpl: []const u8) bool {
    return has(tpl, "Disabling thinking is not supported");
}

pub fn readsThinkingMode(tpl: []const u8) bool {
    return has(tpl, "thinking_mode");
}

pub fn readsStrength(tpl: []const u8) bool {
    return has(tpl, "reasoning_strength");
}
