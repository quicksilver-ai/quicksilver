// SPDX-License-Identifier: Apache-2.0

//! Stateful rolling-window `DecodeStream` matching HF `tokenizers-0.22.1`
//! (`src/tokenizer/decode_stream.rs`).
//!
//! Buffers incomplete UTF-8 sequences and SentencePiece/ByteFallback runs so
//! multi-byte codepoints emit clean UTF-8 deltas without premature U+FFFD,
//! while preserving exact leading-space `Strip` semantics at index 0.

const std = @import("std");
const diag = @import("diag.zig");

const Allocator = std.mem.Allocator;

const REPLACEMENT_CHAR = "\u{FFFD}";

pub fn DecodeStreamImpl(comptime TokenizerType: type, comptime DecodeError: type) type {
    return struct {
        const Self = @This();

        allocator: Allocator,
        tok: *const TokenizerType,
        skip_special_tokens: bool,
        ids: std.ArrayList(u32) = .empty,
        prefix_index: usize = 0,
        read_index: usize = 0,
        last_emitted_start: usize = 0,
        has_emitted: bool = false,
        last_delta: []u8 = &.{},
        /// The last tokens have text that is not returned yet, because it ends in an incomplete character.
        /// False for a skipped special token, which has no text.
        holds_text: bool = false,

        pub fn init(allocator: Allocator, tok: *const TokenizerType, skip_special_tokens: bool) Self {
            return .{
                .allocator = allocator,
                .tok = tok,
                .skip_special_tokens = skip_special_tokens,
            };
        }

        pub fn deinit(self: *Self) void {
            self.ids.deinit(self.allocator);
            if (self.last_delta.len > 0) self.allocator.free(self.last_delta);
            self.* = undefined;
        }

        /// Reset the rolling decode window and discard any buffered incomplete UTF-8 or
        /// ByteFallback prefix (used when crossing a control-token channel boundary).
        pub fn reset(self: *Self) void {
            self.ids.clearRetainingCapacity();
            self.prefix_index = 0;
            self.read_index = 0;
            self.last_emitted_start = 0;
            self.has_emitted = false;
            self.holds_text = false;
            if (self.last_delta.len > 0) {
                self.allocator.free(self.last_delta);
                self.last_delta = &.{};
            }
        }

        /// Feed one token ID and return the newly completed UTF-8 text delta (or `null`
        /// if buffered waiting for continuation bytes). The returned slice is owned by
        /// this stream and remains valid until the next `step` or `deinit` call.
        pub fn step(self: *Self, token_id: u32) (DecodeError || Allocator.Error)!?[]const u8 {
            if (self.last_delta.len > 0) {
                self.allocator.free(self.last_delta);
                self.last_delta = &.{};
            }

            try self.ids.append(self.allocator, token_id);

            const prefix_text = try self.tok.decodeAlloc(
                self.allocator,
                self.ids.items[self.prefix_index..self.read_index],
                self.skip_special_tokens,
            );
            defer self.allocator.free(prefix_text);

            const new_text = try self.tok.decodeAlloc(
                self.allocator,
                self.ids.items[self.prefix_index..],
                self.skip_special_tokens,
            );
            defer self.allocator.free(new_text);

            // Match `tokenizers-0.22.1/src/tokenizer/mod.rs:1109-1116` (`step_decode_stream`):
            // - Wait (`null`) while `new_text` is not longer than `prefix_text` (e.g. skipped
            //   special token) or ends in U+FFFD (incomplete multi-byte UTF-8 / ByteFallback run).
            // - If `new_text` is longer than `prefix_text` and does not end in U+FFFD, it MUST
            //   start with `prefix_text`; otherwise fail closed with `error.DecodeFailed`
            //   (`DecodeStreamError::InvalidPrefix`) instead of stalling on a stale prefix.
            self.holds_text = new_text.len > prefix_text.len and std.mem.endsWith(u8, new_text, REPLACEMENT_CHAR);
            if (new_text.len > prefix_text.len) {
                if (self.holds_text) {
                    return null;
                }
                if (!std.mem.startsWith(u8, new_text, prefix_text)) {
                    diag.setFmt(
                        "decode stream prefix mismatch (InvalidPrefix): expected prefix '{s}', got '{s}'",
                        .{ prefix_text, new_text },
                    );
                    return error.DecodeFailed;
                }
                const delta = new_text[prefix_text.len..];
                const out = try self.allocator.dupe(u8, delta);
                self.last_delta = out;

                // Slide the rolling window while keeping at least one non-empty emitted
                // prefix token in `ids[0..read_index]` so index-0 decoders (e.g. SentencePiece
                // `Strip(" ", start=1, stop=0)`) never strip a leading space mid-stream.
                const prev_read = self.read_index;
                self.read_index = self.ids.items.len;
                if (self.has_emitted and self.last_emitted_start < prev_read and self.ids.items.len > 16) {
                    const keep_from = self.last_emitted_start;
                    const rem = self.ids.items.len - keep_from;
                    std.mem.copyForwards(u32, self.ids.items[0..rem], self.ids.items[keep_from..]);
                    self.ids.items.len = rem;
                    self.prefix_index = 0;
                    self.read_index = rem;
                    self.last_emitted_start = prev_read - keep_from;
                } else {
                    self.last_emitted_start = prev_read;
                }
                self.has_emitted = true;
                return out;
            }

            return null;
        }

        /// Flush any buffered trailing tokens (e.g. an ASCII prefix followed by an incomplete
        /// UTF-8 lead byte, a dangling partial multi-byte sequence, or a literal U+FFFD token)
        /// at end-of-stream or before a channel reset (#1619). Idempotent once drained.
        /// Returned slice is owned by this stream until the next `step`/`flush`/`reset`/`deinit`.
        pub fn flush(self: *Self) (DecodeError || Allocator.Error)!?[]const u8 {
            self.holds_text = false;
            if (self.last_delta.len > 0) {
                self.allocator.free(self.last_delta);
                self.last_delta = &.{};
            }

            if (self.read_index >= self.ids.items.len) return null;

            const prefix_text = try self.tok.decodeAlloc(
                self.allocator,
                self.ids.items[self.prefix_index..self.read_index],
                self.skip_special_tokens,
            );
            defer self.allocator.free(prefix_text);

            const new_text = try self.tok.decodeAlloc(
                self.allocator,
                self.ids.items[self.prefix_index..],
                self.skip_special_tokens,
            );
            defer self.allocator.free(new_text);

            const prev_read = self.read_index;
            if (new_text.len > prefix_text.len) {
                if (!std.mem.startsWith(u8, new_text, prefix_text)) {
                    diag.setFmt(
                        "decode stream prefix mismatch on flush (InvalidPrefix): expected prefix '{s}', got '{s}'",
                        .{ prefix_text, new_text },
                    );
                    return error.DecodeFailed;
                }
                const delta = new_text[prefix_text.len..];
                const out = try self.allocator.dupe(u8, delta);
                self.last_delta = out;
                self.read_index = self.ids.items.len;
                self.last_emitted_start = prev_read;
                self.has_emitted = true;
                return out;
            }

            self.read_index = self.ids.items.len;
            return null;
        }
    };
}
