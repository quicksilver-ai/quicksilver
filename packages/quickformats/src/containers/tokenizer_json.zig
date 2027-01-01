// SPDX-License-Identifier: Apache-2.0

//! The text of each token, from the vocabulary of a `tokenizer.json` (#2414). It does not split or encode text: quicktok
//! does, and gives the same texts. This is for a model engine, which cannot use quicktok because quicktok needs the
//! downloaded adapter `mlx_serve_text`. With `tiktoken.tokenizerJsonAlloc` it covers `tiktoken.model` too.

const std = @import("std");
const json = @import("qsyaml").json;
const tiktoken = @import("tiktoken.zig");
const Allocator = std.mem.Allocator;

pub const Error = Allocator.Error || error{
    /// Not a `tokenizer.json` with a BPE vocabulary and the decoder ByteLevel. Only those are supported.
    UnsupportedTokenizer,
};

/// Read-only. Any thread can use it.
pub const TokenTexts = struct {
    /// Null: no token has this id, or an added token has it. The text of an added token, such as `<think>`, is a mark and
    /// not a part of the answer. A text can begin or end inside a character.
    by_id: []const ?[]const u8,
    bytes: []const u8,

    pub fn deinit(self: TokenTexts, allocator: Allocator) void {
        allocator.free(self.by_id);
        allocator.free(self.bytes);
    }
};

/// `rows` is the length of `by_id`: the number of logits of the model. Tokens with a larger id are left out. Keeps nothing
/// of `text`.
pub fn tokenTextsAlloc(allocator: Allocator, text: []const u8, rows: usize) Error!TokenTexts {
    const File = struct {
        decoder: struct { type: []const u8 },
        model: struct { type: []const u8 = "BPE", vocab: std.json.Value },
        added_tokens: []const struct { id: u32 } = &.{},
    };
    const parsed = json.parseFromSlice(File, allocator, text, .{ .ignore_unknown_fields = true, .duplicate_field_behavior = .use_last }) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        else => return error.UnsupportedTokenizer,
    };
    defer parsed.deinit();
    const file = parsed.value;
    if (!std.mem.eql(u8, file.decoder.type, "ByteLevel") or !std.mem.eql(u8, file.model.type, "BPE")) return error.UnsupportedTokenizer;
    const vocab = switch (file.model.vocab) {
        .object => |o| o,
        else => return error.UnsupportedTokenizer,
    };

    // No text is longer than its name in the file.
    var room: usize = 0;
    for (vocab.keys()) |name| room += name.len;
    const bytes = try allocator.alloc(u8, room);
    errdefer allocator.free(bytes);
    const by_id = try allocator.alloc(?[]const u8, rows);
    errdefer allocator.free(by_id);
    @memset(by_id, null);

    const byte_of = tiktoken.unicodeToByte();
    var used: usize = 0;
    for (vocab.keys(), vocab.values()) |name, value| {
        if (value != .integer) return error.UnsupportedTokenizer;
        const id = std.math.cast(u32, value.integer) orelse return error.UnsupportedTokenizer;
        if (id >= rows) continue;
        const start = used;
        const view = std.unicode.Utf8View.init(name) catch return error.UnsupportedTokenizer;
        var it = view.iterator();
        while (it.nextCodepointSlice()) |char| {
            const code = std.unicode.utf8Decode(char) catch unreachable; // `view` has checked it
            if (if (code < byte_of.len) byte_of[code] else null) |byte| {
                bytes[used] = byte;
                used += 1;
            } else {
                // A character that stands for no byte stands for itself, as in quicktok.
                @memcpy(bytes[used..][0..char.len], char);
                used += char.len;
            }
        }
        by_id[id] = bytes[start..used];
    }
    for (file.added_tokens) |t| {
        if (t.id < rows) by_id[t.id] = null;
    }
    return .{ .by_id = by_id, .bytes = bytes };
}

test "tokenizer_json: every byte comes back, added tokens and empty rows have no text" {
    const a = std.testing.allocator;
    // One token for each byte, then two longer ones.
    var ranks: std.ArrayList(u8) = .empty;
    defer ranks.deinit(a);
    var words: [258][]const u8 = undefined;
    var singles: [256]u8 = undefined;
    for (&singles, words[0..256], 0..) |*b, *w, i| {
        b.* = @intCast(i);
        w.* = b[0..1];
    }
    words[256] = " \"\\\n";
    words[257] = "\xE2\x82"; // the first two bytes of a character of three
    for (words, 0..) |w, i| {
        var buf: [16]u8 = undefined;
        try ranks.print(a, "{s} {d}\n", .{ std.base64.standard.Encoder.encode(&buf, w), i });
    }
    const config = try json.parseFromSlice(std.json.Value, a,
        \\{"pretokenize_regex":"\\s+","added_tokens_decoder":{"260":{"content":"<end>"},"9":{"content":"<tab>"}}}
    , .{});
    defer config.deinit();
    var diag: tiktoken.Diag = .{};
    const text = try tiktoken.tokenizerJsonAlloc(a, ranks.items, config.value.object, &diag);
    defer a.free(text);

    const texts = try tokenTextsAlloc(a, text, 300);
    defer texts.deinit(a);
    try std.testing.expectEqual(@as(usize, 300), texts.by_id.len);
    for (texts.by_id, 0..) |got, id| {
        errdefer std.debug.print("id {d}\n", .{id});
        // 9 is in the vocabulary and an added token, 258 to 299 are no tokens, but for the added token 260.
        if (id == 9 or id >= words.len) {
            try std.testing.expectEqual(@as(?[]const u8, null), got);
        } else try std.testing.expectEqualStrings(words[id], got.?);
    }

    // Fewer rows than tokens.
    const few = try tokenTextsAlloc(a, text, 2);
    defer few.deinit(a);
    try std.testing.expectEqualStrings("\x01", few.by_id[1].?);
}

test "tokenizer_json: what it reads and what it refuses" {
    const a = std.testing.allocator;
    const byte_level = "\"decoder\":{\"type\":\"ByteLevel\",\"trim_offsets\":true}";
    // Escapes, a character that stands for no byte, and fields that do not matter.
    const good = try tokenTextsAlloc(a, "{\"version\":\"1.0\",\"model\":{\"vocab\":{\"\\u0120a\":1,\"\\\"\":0,\"\u{4E2D}\":2},\"merges\":[[\"a\",\"b\"]]}," ++ byte_level ++ "}", 4);
    defer good.deinit(a);
    try std.testing.expectEqualStrings("\"", good.by_id[0].?);
    try std.testing.expectEqualStrings(" a", good.by_id[1].?);
    try std.testing.expectEqualStrings("\u{4E2D}", good.by_id[2].?);
    try std.testing.expectEqual(@as(?[]const u8, null), good.by_id[3]);

    for ([_][]const u8{
        "",
        "[]",
        "{\"model\":{\"vocab\":{\"a\":0}}}", // no decoder
        "{\"model\":{\"vocab\":{\"a\":0}},\"decoder\":null}",
        "{\"model\":{\"vocab\":{\"a\":0}},\"decoder\":{\"type\":\"Sequence\",\"decoders\":[]}}", // SentencePiece
        "{\"model\":{\"type\":\"WordPiece\",\"vocab\":{\"a\":0}}," ++ byte_level ++ "}",
        "{\"model\":{\"type\":\"Unigram\",\"vocab\":[[\"a\",0.5]]}," ++ byte_level ++ "}",
        "{\"model\":{}," ++ byte_level ++ "}",
        "{\"model\":{\"vocab\":{\"a\":-1}}," ++ byte_level ++ "}",
        "{\"model\":{\"vocab\":{\"a\":\"x\"}}," ++ byte_level ++ "}",
        "{\"model\":{\"vocab\":{\"a\":0}}," ++ byte_level ++ ",\"added_tokens\":[{\"content\":\"b\"}]}",
        "{\"model\":{\"vocab\":{\"a\":0}}," ++ byte_level, // cut off
    }) |bad| {
        errdefer std.debug.print("{s}\n", .{bad});
        try std.testing.expectError(error.UnsupportedTokenizer, tokenTextsAlloc(a, bad, 4));
    }
    const deep = try a.alloc(u8, 2 * json.MAX_NESTING_DEPTH);
    defer a.free(deep);
    @memset(deep, '[');
    try std.testing.expectError(error.UnsupportedTokenizer, tokenTextsAlloc(a, deep, 4));
}

test "error-path: tokenTextsAlloc" {
    const qsgate = @import("qsgate");
    const runs = try qsgate.run(struct {
        fn go(a: Allocator) !void {
            const texts = try tokenTextsAlloc(a, "{\"model\":{\"vocab\":{\"a\":0,\"\\u0120b\":1}},\"decoder\":{\"type\":\"ByteLevel\"},\"added_tokens\":[{\"id\":0}]}", 3);
            defer texts.deinit(a);
            try std.testing.expectEqualStrings(" b", texts.by_id[1].?);
        }
    }.go, .{});
    try std.testing.expect(runs >= 2);
}
