// SPDX-License-Identifier: Apache-2.0

//! `DecodeStream`: turns tokens into text, one token at a time.
//!
//! Text that a stream returned never changes when more tokens follow (#2102). So a stream returns only what is
//! final, and keeps the rest:
//! - Byte tokens (SentencePiece `ByteFallback`): each complete character is returned at once. The start of a
//!   character waits, at most 3 bytes. A byte that can not be part of a character is one U+FFFD.
//! - ByteLevel: the text of a token waits while its last character is not complete.
//!
//! The parts together are the text of `Tokenizer.decodeAlloc`, with one exception on purpose: in a row of byte
//! tokens with a broken byte, `decodeAlloc` replaces every byte of the row, as Hugging Face does. The stream
//! keeps the complete characters of the row, because it already returned them.

const std = @import("std");
const root = @import("root.zig");

const Allocator = std.mem.Allocator;

pub const DecodeStream = struct {
    allocator: Allocator,
    tok: *const root.Tokenizer,
    skip_special_tokens: bool,
    /// Bytes of the last tokens that are not returned yet, because their last character is not complete.
    held: std.ArrayList(u8) = .empty,
    /// The text that the last call returned.
    out: std.ArrayList(u8) = .empty,
    /// The text has started, so a space is no longer its first one.
    started: bool = false,
    /// `held` is not empty. False for a skipped special token, which has no text.
    holds_text: bool = false,

    pub fn init(allocator: Allocator, tok: *const root.Tokenizer, skip_special_tokens: bool) DecodeStream {
        return .{ .allocator = allocator, .tok = tok, .skip_special_tokens = skip_special_tokens };
    }

    pub fn deinit(self: *DecodeStream) void {
        self.held.deinit(self.allocator);
        self.out.deinit(self.allocator);
        self.* = undefined;
    }

    /// Drops what is held and starts a new text (at a control token that ends a channel).
    pub fn reset(self: *DecodeStream) void {
        self.held.clearRetainingCapacity();
        self.out.clearRetainingCapacity();
        self.started = false;
        self.holds_text = false;
    }

    /// Takes one token and returns the text that is final now, or null if there is none. The text belongs to the
    /// stream and is valid until the next call. A token that is skipped or unknown changes nothing.
    pub fn step(self: *DecodeStream, token_id: u32) Allocator.Error!?[]const u8 {
        self.out.clearRetainingCapacity();
        const before = self.held.items.len;
        switch (try self.tok.appendTokenText(self.allocator, &self.held, token_id, self.skip_special_tokens)) {
            .none => return null,
            .byte => try self.takeCharacters(),
            .text => switch (self.tok.meta.decoder_kind) {
                .byte_level => if (!endsInsideCharacter(self.held.items)) {
                    try root.appendUtf8Lossy(self.allocator, &self.out, self.held.items);
                    self.held.clearRetainingCapacity();
                },
                .sentencepiece => {
                    // The token ends the row of byte tokens before it.
                    try self.appendReplacements(before);
                    try self.out.appendSlice(self.allocator, self.held.items[before..]);
                    self.held.clearRetainingCapacity();
                },
            },
        }
        self.holds_text = self.held.items.len > 0;
        return self.finalText();
    }

    /// Returns the text of an incomplete character at the end of the tokens, or null if nothing is held. The next
    /// token starts a new character.
    pub fn flush(self: *DecodeStream) Allocator.Error!?[]const u8 {
        self.out.clearRetainingCapacity();
        switch (self.tok.meta.decoder_kind) {
            .byte_level => try root.appendUtf8Lossy(self.allocator, &self.out, self.held.items),
            .sentencepiece => try self.appendReplacements(self.held.items.len),
        }
        self.held.clearRetainingCapacity();
        self.holds_text = false;
        return self.finalText();
    }

    /// Moves the held bytes that are decided to `out`. Only the start of a character stays.
    fn takeCharacters(self: *DecodeStream) Allocator.Error!void {
        const bytes = self.held.items;
        var at: usize = 0;
        while (at < bytes.len) {
            const first = root.firstUtf8(bytes[at..]);
            switch (first.state) {
                .open => break,
                .complete => try self.out.appendSlice(self.allocator, bytes[at..][0..first.len]),
                .broken => try self.appendReplacements(first.len),
            }
            at += first.len;
        }
        const rest = bytes[at..];
        std.mem.copyForwards(u8, bytes[0..rest.len], rest);
        self.held.shrinkRetainingCapacity(rest.len);
    }

    /// One U+FFFD for each of `n` broken bytes, as Hugging Face `ByteFallback` does.
    fn appendReplacements(self: *DecodeStream, n: usize) Allocator.Error!void {
        for (0..n) |_| try self.out.appendSlice(self.allocator, root.REPLACEMENT_UTF8);
    }

    /// `out` without the space at the start of the whole text, which the SentencePiece `Strip` removes.
    fn finalText(self: *DecodeStream) ?[]const u8 {
        var text: []const u8 = self.out.items;
        if (text.len == 0) return null;
        if (!self.started and self.tok.meta.decoder_strip_leading_space and text[0] == ' ') text = text[1..];
        self.started = true;
        return if (text.len > 0) text else null;
    }
};

/// Whether `bytes` ends in the start of a character that the next bytes can complete.
fn endsInsideCharacter(bytes: []const u8) bool {
    // A character starts at the last byte that is not a continuation byte. At most 3 bytes of it can wait.
    var start = bytes.len;
    while (start > 0 and bytes.len - start < 3) {
        start -= 1;
        if (bytes[start] & 0xC0 != 0x80) return root.firstUtf8(bytes[start..]).state == .open;
    }
    return false;
}

test "error-path: DecodeStream.step, DecodeStream.flush, DecodeStream.takeCharacters, DecodeStream.appendReplacements" {
    const qsgate = @import("qsgate");
    const sentencepiece =
        \\{"version":"1.0","added_tokens":[],"normalizer":{"type":"Sequence","normalizers":[
        \\ {"type":"Prepend","prepend":"▁"},{"type":"Replace","pattern":{"String":" "},"content":"▁"}]},
        \\ "pre_tokenizer":null,"post_processor":null,
        \\ "decoder":{"type":"Sequence","decoders":[{"type":"Replace","pattern":{"String":"▁"},"content":" "},
        \\  {"type":"ByteFallback"},{"type":"Fuse"},{"type":"Strip","content":" ","start":1,"stop":0}]},
        \\ "model":{"type":"BPE","unk_token":null,"byte_fallback":true,"merges":[],
        \\  "vocab":{"▁a":0,"<0x0A>":1,"<0xF0>":2,"<0xFF>":3}}}
    ;
    const byte_level =
        \\{"version":"1.0","added_tokens":[],"normalizer":null,
        \\ "pre_tokenizer":{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":true,"use_regex":true},
        \\ "post_processor":null,
        \\ "decoder":{"type":"ByteLevel","add_prefix_space":true,"trim_offsets":true,"use_regex":true},
        \\ "model":{"type":"BPE","unk_token":null,"merges":[],"vocab":{"a":0,"Ċ":1,"ð":2,"ÿ":3}}}
    ;
    var toks: [2]root.Tokenizer = undefined;
    toks[0] = try root.Tokenizer.openJsonBytes(std.testing.io, std.testing.allocator, sentencepiece);
    defer toks[0].deinit();
    toks[1] = try root.Tokenizer.openJsonBytes(std.testing.io, std.testing.allocator, byte_level);
    defer toks[1].deinit();
    _ = try qsgate.run(struct {
        fn go(a: Allocator, all: []const root.Tokenizer) !void {
            for (all) |*tok| {
                var ds = DecodeStream.init(a, tok, true);
                defer ds.deinit();
                var text: std.ArrayList(u8) = .empty;
                defer text.deinit(a);
                for ([_]u32{ 0, 1, 2, 3, 2 }) |id| if (try ds.step(id)) |s| try text.appendSlice(a, s);
                if (try ds.flush()) |s| try text.appendSlice(a, s);
                try std.testing.expectEqualStrings("a\n\u{FFFD}\u{FFFD}\u{FFFD}", text.items);

                ds.reset();
                try ds.held.appendSlice(a, "\xF0\xFF");
                try ds.takeCharacters();
                try ds.appendReplacements(1);
                try std.testing.expectEqualStrings("\u{FFFD}\u{FFFD}\u{FFFD}", ds.out.items);
            }
        }
    }.go, .{@as([]const root.Tokenizer, &toks)});
}
