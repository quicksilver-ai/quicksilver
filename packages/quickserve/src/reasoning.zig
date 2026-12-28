// SPDX-License-Identifier: Apache-2.0

//! Single-owner token-ID reasoning splitter for `POST /v1/chat/completions` and `qsrv bench` (#1163).
//!
//! Driven identically by both `openai.collectNonStreaming` and `openai.drainStream`:
//! - `<think>` / `</think>` token IDs are resolved once when the tokenizer loads
//!   (`tokenizer.Tokenizer.thinkTokens`); models without both distinct IDs bypass splitting.
//! - Start state is derived strictly from the encoded `prompt_ids` tail (never from
//!   `enable_thinking`): inside `.reasoning` iff the prompt ends with `open_id` followed only
//!   by optional ASCII whitespace tokens; otherwise `.undecided`.
//! - Matches `mlx-serve`'s `AtomicThinkRouter` one-way transition graph:
//!   - `.reasoning`: closes on `close_id` -> `.content` (`closed = true`), flushing any
//!     buffered trailing bytes into reasoning, skipping the tag, dropping trailing `\n`/` `,
//!     and resetting `DecodeStream`.
//!     A redundant `open_id` at token 0 is skipped. Ordinary BPE subwords spelling `"</think>"`
//!     stay inside `.reasoning`. Client `stop` sequences are ignored inside `.reasoning`.
//!   - `.undecided`: if the model emits `open_id` at token 0 or after leading whitespace
//!     (` \t\r\n`), discards buffered leading whitespace and enters `.reasoning`, skipping the tag.
//!     On any non-whitespace token (or incomplete UTF-8 carry), transitions `.undecided -> .content`
//!     (`closed = false`) and flushes any held leading whitespace verbatim ahead of the token.
//!   - `.content`: one-way — never re-enters `.reasoning` on subsequent `<think>` / `</think>`
//!     tokens. When `closed == true`, trims leading `\n`/` ` before the first visible content byte
//!     and before stop-sequence matching so streaming and non-streaming produce identical bytes.

const std = @import("std");
const qst = @import("quickstream");
const tokenizer = @import("tokenizer.zig");

const Allocator = std.mem.Allocator;

pub const ThinkTokenPair = tokenizer.ThinkTokenPair;

pub const ThinkSplitConfig = struct {
    pair: ThinkTokenPair,
    prompt_opened_think: bool,
};

pub const Phase = enum {
    undecided,
    reasoning,
    content,
};

pub const SplitDelta = struct {
    reasoning: []const u8 = "",
    content: []const u8 = "",
    stop_matched: bool = false,
};

pub const InitError = tokenizer.TokenizerError || Allocator.Error;
pub const StepError = tokenizer.TokenizerError || Allocator.Error;

/// Determine whether the rendered chat prompt opens a `<think>` block strictly from the
/// encoded `prompt_ids` tail (never from `enable_thinking`).
///
/// Scans backwards from the end of `prompt_ids`, skipping trailing ASCII whitespace tokens
/// (` \t\r\n`). Returns `true` iff `pair.open_id` is reached before `pair.close_id` or any
/// non-whitespace token (so `...<think>\n` -> `true`, `...<think>\n</think>\n\n` -> `false`,
/// and a user message containing `<think>` followed by `<|im_end|>\n<|im_start|>assistant\n`
/// -> `false`).
pub fn promptOpensThink(
    arena: Allocator,
    tok: *const tokenizer.Tokenizer,
    prompt_ids: []const u32,
    pair: ThinkTokenPair,
) Allocator.Error!bool {
    var i = prompt_ids.len;
    while (i > 0) {
        i -= 1;
        const id = prompt_ids[i];
        if (id == pair.open_id) return true;
        if (id == pair.close_id) return false;
        const bytes = try tok.tokenBytesAlloc(arena, id);
        if (bytes.len == 0 or std.mem.trim(u8, bytes, " \t\r\n").len != 0) {
            return false;
        }
    }
    return false;
}

/// Build the per-request chat reasoning split config from the loaded tokenizer and encoded
/// prompt IDs. Returns `null` when the tokenizer does not define both `<think>` and `</think>`
/// as distinct tokens.
pub fn configForPrompt(
    arena: Allocator,
    tok: *const tokenizer.Tokenizer,
    prompt_ids: []const u32,
) Allocator.Error!?ThinkSplitConfig {
    const pair = tok.thinkTokens() orelse return null;
    return .{
        .pair = pair,
        .prompt_opened_think = try promptOpensThink(arena, tok, prompt_ids, pair),
    };
}

pub const MAX_PASSTHROUGH_TOKENS: usize = 8;

/// Special token that should pass through verbatim as its literal marker text even when
/// `DecodeStream` runs with `skip_special_tokens = true` (used only for active tool dialects).
pub const PassthroughToken = struct {
    id: u32,
    text: []const u8,
};

/// Single-owner per-request token decoder + reasoning splitter + UTF-8 framer + stop matcher.
/// All scratch/output slices are arena-allocated; `deinit` releases only the `DecodeStream`.
pub const ChatReasoningSplitter = struct {
    arena: Allocator,
    decode_stream: tokenizer.DecodeStream,
    utf8_buf: qst.Utf8StreamBuffer,
    stop_matcher: qst.StopSequenceMatcher,
    pair: ?ThinkTokenPair,
    phase: Phase,
    closed: bool = false,
    seen_any_token: bool = false,
    reasoning_started: bool = false,
    content_started: bool = false,
    stopped_by_seq: bool = false,
    trail_ws_buf: std.ArrayList(u8) = .empty,
    lead_ws_buf: std.ArrayList(u8) = .empty,
    passthrough_buf: [MAX_PASSTHROUGH_TOKENS]PassthroughToken = undefined,
    passthrough_len: u8 = 0,

    pub fn init(
        arena: Allocator,
        tok: *const tokenizer.Tokenizer,
        stops: []const []const u8,
        think_split: ?ThinkSplitConfig,
    ) InitError!ChatReasoningSplitter {
        return initWithPassthrough(arena, tok, stops, think_split, &.{});
    }

    pub fn initWithPassthrough(
        arena: Allocator,
        tok: *const tokenizer.Tokenizer,
        stops: []const []const u8,
        think_split: ?ThinkSplitConfig,
        passthrough_tokens: []const PassthroughToken,
    ) InitError!ChatReasoningSplitter {
        var decode_stream = try tok.newDecodeStream(true);
        errdefer decode_stream.deinit();

        const stop_matcher = try qst.StopSequenceMatcher.init(arena, stops);
        const phase: Phase = if (think_split) |cfg|
            (if (cfg.prompt_opened_think) .reasoning else .undecided)
        else
            .content;

        var self: ChatReasoningSplitter = .{
            .arena = arena,
            .decode_stream = decode_stream,
            .utf8_buf = qst.Utf8StreamBuffer.init(arena),
            .stop_matcher = stop_matcher,
            .pair = if (think_split) |cfg| cfg.pair else null,
            .phase = phase,
        };
        const n = @min(passthrough_tokens.len, MAX_PASSTHROUGH_TOKENS);
        if (n > 0) {
            @memcpy(self.passthrough_buf[0..n], passthrough_tokens[0..n]);
            self.passthrough_len = @intCast(n);
        }
        return self;
    }

    fn findPassthrough(self: *const ChatReasoningSplitter, token_id: u32) ?[]const u8 {
        for (self.passthrough_buf[0..self.passthrough_len]) |pt| {
            if (pt.id == token_id) return pt.text;
        }
        return null;
    }

    pub fn deinit(self: *ChatReasoningSplitter) void {
        self.decode_stream.deinit();
        self.* = undefined;
    }

    /// Bytes of content that are decoded but not returned yet.
    pub fn heldContentLen(self: *const ChatReasoningSplitter) usize {
        return self.lead_ws_buf.items.len + self.stop_matcher.pendingLen();
    }

    /// Whether a stop sequence can still remove text of the tokens fed so far. Reasoning text has no stops.
    pub fn stopCanRemoveText(self: *const ChatReasoningSplitter) bool {
        if (self.stop_matcher.stops.items.len == 0 or self.phase == .reasoning) return false;
        return self.heldContentLen() > 0 or self.utf8_buf.pendingLen() > 0 or self.decode_stream.holdsText();
    }

    fn feedReasoning(self: *ChatReasoningSplitter, valid_utf8: []const u8) Allocator.Error!SplitDelta {
        const r_chunk = if (!self.reasoning_started)
            std.mem.trimStart(u8, valid_utf8, "\n ")
        else
            valid_utf8;
        if (r_chunk.len == 0) return .{};
        self.reasoning_started = true;

        const vis = std.mem.trimEnd(u8, r_chunk, "\n ");
        const tail = r_chunk[vis.len..];
        if (vis.len == 0) {
            try self.trail_ws_buf.appendSlice(self.arena, tail);
            return .{};
        }
        if (self.trail_ws_buf.items.len > 0) {
            var combined: std.ArrayList(u8) = .empty;
            try combined.ensureTotalCapacity(self.arena, self.trail_ws_buf.items.len + vis.len);
            combined.appendSliceAssumeCapacity(self.trail_ws_buf.items);
            combined.appendSliceAssumeCapacity(vis);
            self.trail_ws_buf.clearRetainingCapacity();
            if (tail.len > 0) try self.trail_ws_buf.appendSlice(self.arena, tail);
            return .{ .reasoning = combined.items };
        }
        if (tail.len > 0) try self.trail_ws_buf.appendSlice(self.arena, tail);
        return .{ .reasoning = vis };
    }

    fn feedContent(self: *ChatReasoningSplitter, valid_utf8: []const u8) Allocator.Error!SplitDelta {
        var work = valid_utf8;
        if (self.closed and !self.content_started) {
            work = std.mem.trimStart(u8, work, "\n ");
            if (work.len == 0) return .{};
        }
        self.content_started = true;

        const chk = try self.stop_matcher.checkAndHold(work);
        if (chk.matched_stop != null) {
            self.stopped_by_seq = true;
            return .{ .content = chk.emit, .stop_matched = true };
        }
        return .{ .content = chk.emit };
    }

    fn prependLeadWsAndFeedContent(self: *ChatReasoningSplitter, valid_utf8: []const u8) Allocator.Error!SplitDelta {
        if (self.lead_ws_buf.items.len == 0) {
            if (valid_utf8.len == 0) return .{};
            return self.feedContent(valid_utf8);
        }
        var combined: std.ArrayList(u8) = .empty;
        try combined.ensureTotalCapacity(self.arena, self.lead_ws_buf.items.len + valid_utf8.len);
        combined.appendSliceAssumeCapacity(self.lead_ws_buf.items);
        combined.appendSliceAssumeCapacity(valid_utf8);
        self.lead_ws_buf.clearRetainingCapacity();
        return self.feedContent(combined.items);
    }

    fn flushDecoders(self: *ChatReasoningSplitter) StepError![]const u8 {
        const ds_tail = (try self.decode_stream.flush()) orelse "";
        const from_ds: []const u8 = if (ds_tail.len > 0) try self.utf8_buf.push(ds_tail) else "";
        const rem_utf8 = try self.utf8_buf.flushRemainder();
        if (from_ds.len == 0) return rem_utf8;
        if (rem_utf8.len == 0) return from_ds;
        var joined: std.ArrayList(u8) = .empty;
        try joined.ensureTotalCapacity(self.arena, from_ds.len + rem_utf8.len);
        joined.appendSliceAssumeCapacity(from_ds);
        joined.appendSliceAssumeCapacity(rem_utf8);
        return joined.items;
    }

    /// Advance by one generated token ID. Returned slices are arena-allocated.
    pub fn stepToken(self: *ChatReasoningSplitter, token_id: u32) StepError!SplitDelta {
        const is_first = !self.seen_any_token;
        self.seen_any_token = true;

        if (self.pair) |pair| {
            switch (self.phase) {
                .reasoning => {
                    if (token_id == pair.close_id) {
                        const flushed = try self.flushDecoders();
                        const out: SplitDelta = if (flushed.len > 0) try self.feedReasoning(flushed) else .{};
                        self.phase = .content;
                        self.closed = true;
                        self.trail_ws_buf.clearRetainingCapacity();
                        self.decode_stream.reset();
                        self.utf8_buf.reset();
                        return out;
                    }
                    if (is_first and token_id == pair.open_id) {
                        self.decode_stream.reset();
                        self.utf8_buf.reset();
                        return .{};
                    }
                },
                .undecided => {
                    if (token_id == pair.open_id) {
                        self.lead_ws_buf.clearRetainingCapacity();
                        self.decode_stream.reset();
                        self.utf8_buf.reset();
                        self.phase = .reasoning;
                        return .{};
                    }
                },
                .content => {},
            }
        }

        const valid_utf8: []const u8 = if (self.passthrough_len > 0 and self.phase != .reasoning) blk: {
            if (self.findPassthrough(token_id)) |marker_text| {
                const flushed = try self.flushDecoders();
                self.decode_stream.reset();
                self.utf8_buf.reset();
                if (flushed.len == 0) break :blk marker_text;
                var joined: std.ArrayList(u8) = .empty;
                try joined.ensureTotalCapacity(self.arena, flushed.len + marker_text.len);
                joined.appendSliceAssumeCapacity(flushed);
                joined.appendSliceAssumeCapacity(marker_text);
                break :blk joined.items;
            }
            const raw = (try self.decode_stream.step(token_id)) orelse "";
            break :blk if (raw.len > 0) try self.utf8_buf.push(raw) else "";
        } else blk: {
            const raw = (try self.decode_stream.step(token_id)) orelse "";
            break :blk if (raw.len > 0) try self.utf8_buf.push(raw) else "";
        };

        switch (self.phase) {
            .reasoning => {
                if (valid_utf8.len == 0) return .{};
                return self.feedReasoning(valid_utf8);
            },
            .undecided => {
                if (valid_utf8.len == 0) {
                    // Carry token (incomplete multi-byte UTF-8 / ByteFallback) or non-opener
                    // skipped special token commits the stream to `.content` (matching
                    // `mlx-serve` `AtomicThinkRouter.noteCarryToken`).
                    self.phase = .content;
                    return self.prependLeadWsAndFeedContent("");
                }
                if (std.mem.trim(u8, valid_utf8, " \t\r\n").len == 0) {
                    try self.lead_ws_buf.appendSlice(self.arena, valid_utf8);
                    return .{};
                }
                self.phase = .content;
                return self.prependLeadWsAndFeedContent(valid_utf8);
            },
            .content => {
                if (valid_utf8.len == 0) return .{};
                return self.feedContent(valid_utf8);
            },
        }
    }

    /// Flush buffered `DecodeStream` / UTF-8 / stop-matcher / leading-whitespace remainders
    /// at EOS or `length`. Must not be called after `stepToken` already returned `stop_matched == true`.
    pub fn finish(self: *ChatReasoningSplitter) StepError!SplitDelta {
        if (self.stopped_by_seq) return .{};

        switch (self.phase) {
            .reasoning => {
                const rem_utf8 = try self.flushDecoders();
                if (rem_utf8.len > 0) {
                    const out = try self.feedReasoning(rem_utf8);
                    self.trail_ws_buf.clearRetainingCapacity();
                    return out;
                }
                self.trail_ws_buf.clearRetainingCapacity();
                return .{};
            },
            .undecided => {
                self.phase = .content;
                const rem_utf8 = try self.flushDecoders();
                const d1 = try self.prependLeadWsAndFeedContent(rem_utf8);
                if (self.stopped_by_seq) return d1;
                const rem_stop = try self.stop_matcher.flush();
                if (rem_stop.len == 0) return d1;
                if (d1.content.len == 0) return .{ .content = rem_stop };
                var joined: std.ArrayList(u8) = .empty;
                try joined.ensureTotalCapacity(self.arena, d1.content.len + rem_stop.len);
                joined.appendSliceAssumeCapacity(d1.content);
                joined.appendSliceAssumeCapacity(rem_stop);
                return .{ .content = joined.items };
            },
            .content => {
                const rem_utf8 = try self.flushDecoders();
                const d1: SplitDelta = if (rem_utf8.len > 0) try self.feedContent(rem_utf8) else .{};
                if (self.stopped_by_seq) return d1;
                const rem_stop = try self.stop_matcher.flush();
                if (rem_stop.len == 0) return d1;
                if (d1.content.len == 0) return .{ .content = rem_stop };
                var joined: std.ArrayList(u8) = .empty;
                try joined.ensureTotalCapacity(self.arena, d1.content.len + rem_stop.len);
                joined.appendSliceAssumeCapacity(d1.content);
                joined.appendSliceAssumeCapacity(rem_stop);
                return .{ .content = joined.items };
            },
        }
    }
};
