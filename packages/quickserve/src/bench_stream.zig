// SPDX-License-Identifier: Apache-2.0

//! Client side of one `qsrv bench` request: the shared harness's streaming client and reply rule, ported.
//!
//! `Stream` reads the server-sent events of one streamed chat completion. A chunk that carries `content`,
//! `reasoning_content` or `text` counts as a token: the first and the last of them time the reply. `finish` turns the
//! times into the client's columns: TTFT (request sent to the first token chunk), prefill (prompt tokens / TTFT),
//! decode ((completion tokens - 1) / (last token chunk - first token chunk)) and wall time (request sent to the end of
//! the stream). Completion tokens come from the usage chunk, else one per token chunk. `text_sha256` is
//! sha256(reasoning, NUL, content).
//!
//! `replyWhy` is the harness's reply rule: a run counts only with no error event, the final `data: [DONE]` event, a
//! finish reason of `stop`, `length` or `tool_calls`, and at least one completion token.

const std = @import("std");
const qsyaml = @import("qsyaml");

const Allocator = std.mem.Allocator;

pub const FINISH_OK = [_][]const u8{ "stop", "length", "tool_calls" };

pub const Stream = struct {
    gpa: Allocator,
    t0_ns: u64,
    line: std.ArrayList(u8) = .empty,
    reasoning: std.ArrayList(u8) = .empty,
    content: std.ArrayList(u8) = .empty,
    first_ns: ?u64 = null,
    last_ns: ?u64 = null,
    chunks: u64 = 0,
    prompt_tokens: ?u64 = null,
    usage_completion_tokens: ?u64 = null,
    finish_reason: ?[]u8 = null,
    error_message: ?[]u8 = null,
    done: bool = false,
    bad_event: ?[]u8 = null,
    /// When the last byte of the response arrived (the client's end of the stream, for wall time).
    last_byte_ns: ?u64 = null,

    pub fn init(gpa: Allocator, t0_ns: u64) Stream {
        return .{ .gpa = gpa, .t0_ns = t0_ns };
    }

    pub fn deinit(self: *Stream) void {
        self.line.deinit(self.gpa);
        self.reasoning.deinit(self.gpa);
        self.content.deinit(self.gpa);
        if (self.finish_reason) |s| self.gpa.free(s);
        if (self.error_message) |s| self.gpa.free(s);
        if (self.bad_event) |s| self.gpa.free(s);
    }

    /// Feed body bytes that arrived at `now_ns`. Bytes after `data: [DONE]` are ignored.
    pub fn feed(self: *Stream, bytes: []const u8, now_ns: u64) Allocator.Error!void {
        for (bytes) |b| {
            if (self.done) return;
            if (b == '\n') {
                try self.onLine(now_ns);
                self.line.clearRetainingCapacity();
            } else {
                try self.line.append(self.gpa, b);
            }
        }
    }

    fn onLine(self: *Stream, now_ns: u64) Allocator.Error!void {
        const raw = std.mem.trim(u8, self.line.items, " \t\r");
        if (!std.mem.startsWith(u8, raw, "data:")) return;
        const data = std.mem.trim(u8, raw[5..], " \t");
        if (std.mem.eql(u8, data, "[DONE]")) {
            self.done = true;
            return;
        }
        var arena_state = std.heap.ArenaAllocator.init(self.gpa);
        defer arena_state.deinit();
        const arena = arena_state.allocator();
        const parsed = qsyaml.json.parseFromSliceLeaky(std.json.Value, arena, data, .{}) catch {
            if (self.bad_event == null) self.bad_event = try self.gpa.dupe(u8, data[0..@min(data.len, 80)]);
            return;
        };
        if (parsed != .object) return;
        const ev = parsed.object;
        if (ev.get("error")) |e| {
            if (e != .null) try self.setError(e);
        }
        if (ev.get("usage")) |u| {
            if (u == .object) {
                if (intField(u.object, "completion_tokens")) |n| self.usage_completion_tokens = n;
                if (intField(u.object, "prompt_tokens")) |n| self.prompt_tokens = n;
            }
        }
        const choices = ev.get("choices") orelse return;
        if (choices != .array) return;
        for (choices.array.items) |c| {
            if (c != .object) continue;
            if (c.object.get("finish_reason")) |f| {
                if (f == .string) {
                    if (self.finish_reason) |old| self.gpa.free(old);
                    self.finish_reason = try self.gpa.dupe(u8, f.string);
                }
            }
            const text = stringField(c.object, "text");
            var content = text;
            var reasoning: []const u8 = "";
            if (c.object.get("delta")) |d| {
                if (d == .object) {
                    if (stringField(d.object, "content").len > 0) content = stringField(d.object, "content");
                    reasoning = stringField(d.object, "reasoning_content");
                }
            }
            if (content.len > 0 or reasoning.len > 0) {
                if (self.first_ns == null) self.first_ns = now_ns;
                self.last_ns = now_ns;
                self.chunks += 1;
            }
            try self.reasoning.appendSlice(self.gpa, reasoning);
            try self.content.appendSlice(self.gpa, content);
        }
    }

    fn setError(self: *Stream, e: std.json.Value) Allocator.Error!void {
        var msg: []const u8 = "";
        var buf: [256]u8 = undefined;
        switch (e) {
            .string => |s| msg = s,
            .object => |o| {
                const m = stringField(o, "message");
                msg = if (m.len > 0) m else "error event";
            },
            else => msg = std.fmt.bufPrint(&buf, "{f}", .{std.json.fmt(e, .{})}) catch "error event",
        }
        if (self.error_message) |old| self.gpa.free(old);
        self.error_message = try self.gpa.dupe(u8, msg[0..@min(msg.len, 200)]);
    }

    pub fn completionTokens(self: *const Stream) u64 {
        return self.usage_completion_tokens orelse self.chunks;
    }

    pub fn finish(self: *const Stream, end_ns: u64) Result {
        const ct = self.completionTokens();
        const ttft_s: ?f64 = if (self.first_ns) |f| nsToS(f -| self.t0_ns) else null;
        const decode: ?f64 = blk: {
            const f = self.first_ns orelse break :blk null;
            const l = self.last_ns orelse break :blk null;
            if (l <= f or ct <= 1) break :blk null;
            break :blk @as(f64, @floatFromInt(ct - 1)) / nsToS(l - f);
        };
        const prefill: ?f64 = blk: {
            const pt = self.prompt_tokens orelse break :blk null;
            const t = ttft_s orelse break :blk null;
            if (pt == 0 or t <= 0) break :blk null;
            break :blk @as(f64, @floatFromInt(pt)) / t;
        };
        return .{
            .prompt_tokens = self.prompt_tokens,
            .completion_tokens = ct,
            .ttft_s = ttft_s,
            .prefill_tok_s = prefill,
            .decode_tok_s = decode,
            .wall_s = nsToS(end_ns -| self.t0_ns),
            .text_sha256 = textSha256(self.reasoning.items, self.content.items),
        };
    }

    pub fn why(self: *const Stream, buf: []u8) ?[]const u8 {
        return replyWhy(.{
            .bad_event = self.bad_event,
            .error_message = self.error_message,
            .done = self.done,
            .finish = self.finish_reason,
            .tokens = self.completionTokens(),
        }, buf);
    }
};

pub const Result = struct {
    prompt_tokens: ?u64,
    completion_tokens: u64,
    ttft_s: ?f64,
    prefill_tok_s: ?f64,
    decode_tok_s: ?f64,
    wall_s: f64,
    text_sha256: [64]u8,
};

pub const Reply = struct {
    bad_event: ?[]const u8 = null,
    error_message: ?[]const u8 = null,
    done: bool,
    finish: ?[]const u8,
    tokens: u64,
};

/// The harness's reply rule. Returns null when the run counts, else why it does not (formatted into `buf`).
pub fn replyWhy(r: Reply, buf: []u8) ?[]const u8 {
    if (r.bad_event) |e| return std.fmt.bufPrint(buf, "an event that is not JSON: {s}", .{e}) catch "an event that is not JSON";
    if (r.error_message) |e| return std.fmt.bufPrint(buf, "error: {s}", .{e}) catch "error";
    if (!r.done) return "the stream ended without its final event (data: [DONE])";
    const f = r.finish orelse return "no finish_reason";
    var ok = false;
    for (FINISH_OK) |want| ok = ok or std.mem.eql(u8, f, want);
    if (!ok) return std.fmt.bufPrint(buf, "finish_reason {s}", .{f}) catch "finish_reason not accepted";
    if (r.tokens < 1) return "0 completion tokens";
    return null;
}

pub fn textSha256(reasoning: []const u8, content: []const u8) [64]u8 {
    var h = std.crypto.hash.sha2.Sha256.init(.{});
    h.update(reasoning);
    h.update(&.{0});
    h.update(content);
    var digest: [32]u8 = undefined;
    h.final(&digest);
    return std.fmt.bytesToHex(digest, .lower);
}

fn nsToS(ns: u64) f64 {
    return @as(f64, @floatFromInt(ns)) / 1_000_000_000.0;
}

fn stringField(o: std.json.ObjectMap, key: []const u8) []const u8 {
    const v = o.get(key) orelse return "";
    return if (v == .string) v.string else "";
}

fn intField(o: std.json.ObjectMap, key: []const u8) ?u64 {
    const v = o.get(key) orelse return null;
    return switch (v) {
        .integer => |n| if (n >= 0) @intCast(n) else null,
        else => null,
    };
}

/// The harness's SETTINGS for a qsrv arm (run1 `map_qsrv_settings`): `thinking` / `enable_thinking` (a boolean) become
/// `enable_thinking`, a `chat_template_kwargs` object is merged as it is, and any other key is refused, so that no
/// engine setting is dropped without a word.
pub fn mapSettings(arena: Allocator, settings_json: []const u8) !std.json.ObjectMap {
    const v = qsyaml.json.parseFromSliceLeaky(std.json.Value, arena, settings_json, .{}) catch return error.InvalidSettings;
    if (v != .object) return error.InvalidSettings;
    var out: std.json.ObjectMap = .empty;
    var it = v.object.iterator();
    while (it.next()) |kv| {
        const k = kv.key_ptr.*;
        if (std.mem.eql(u8, k, "thinking") or std.mem.eql(u8, k, "enable_thinking")) {
            if (kv.value_ptr.* != .bool) return error.InvalidSettings;
            try out.put(arena, "enable_thinking", kv.value_ptr.*);
        } else if (std.mem.eql(u8, k, "chat_template_kwargs")) {
            if (kv.value_ptr.* != .object) return error.InvalidSettings;
            var kit = kv.value_ptr.object.iterator();
            while (kit.next()) |e| try out.put(arena, e.key_ptr.*, e.value_ptr.*);
        } else {
            return error.UnsupportedSettingsKey;
        }
    }
    return out;
}

/// The name each run's server serves the model under (`--served-model-name`) and each request names, as the
/// harness does: the server refuses a request without a `model` that matches it.
pub const SERVED_MODEL = "qsrv";

/// Rewrite one workload body as the harness does: drop the workload's own temperature, top_p, top_k and min_p,
/// merge the arm's sampling object, set the seed and `model`, and merge the mapped settings into `chat_template_kwargs`.
/// Everything else (`stream`, `stream_options`, `max_tokens`) stays as the workload has it.
pub fn buildRequestBody(gpa: Allocator, workload: []const u8, sampling_json: []const u8, settings_json: ?[]const u8, seed: u64) ![]u8 {
    var arena_state = std.heap.ArenaAllocator.init(gpa);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    var body = qsyaml.json.parseFromSliceLeaky(std.json.Value, arena, workload, .{}) catch return error.InvalidWorkloadJson;
    if (body != .object) return error.InvalidWorkloadJson;
    for ([_][]const u8{ "temperature", "top_p", "top_k", "min_p" }) |k| _ = body.object.orderedRemove(k);
    const sampling = qsyaml.json.parseFromSliceLeaky(std.json.Value, arena, sampling_json, .{}) catch return error.InvalidSampling;
    if (sampling != .object) return error.InvalidSampling;
    var it = sampling.object.iterator();
    while (it.next()) |kv| try body.object.put(arena, kv.key_ptr.*, kv.value_ptr.*);
    try body.object.put(arena, "seed", .{ .integer = @intCast(seed) });
    try body.object.put(arena, "model", .{ .string = SERVED_MODEL });
    if (settings_json) |sj| {
        const mapped = try mapSettings(arena, sj);
        if (mapped.count() > 0) {
            var merged: std.json.ObjectMap = .empty;
            if (body.object.get("chat_template_kwargs")) |old| {
                if (old == .object) {
                    var oit = old.object.iterator();
                    while (oit.next()) |kv| try merged.put(arena, kv.key_ptr.*, kv.value_ptr.*);
                }
            }
            var mit = mapped.iterator();
            while (mit.next()) |kv| try merged.put(arena, kv.key_ptr.*, kv.value_ptr.*);
            try body.object.put(arena, "chat_template_kwargs", .{ .object = merged });
        }
    }
    return std.fmt.allocPrint(gpa, "{f}", .{std.json.fmt(body, .{})});
}
