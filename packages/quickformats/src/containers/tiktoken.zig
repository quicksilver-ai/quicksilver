// SPDX-License-Identifier: Apache-2.0

//! `tiktoken.model`, the rank file of OpenAI's tiktoken: the one reader of this format in Quicksilver (#2079).
//!
//! quicktok (for `qsrv`) and model engines both use it, so they accept and refuse the same files and see the same
//! tokens. It gives the text of the `tokenizer.json` that means the same, and their code for that file does the rest.
//!
//! `appendModel` is a port of `tiktokenToTokenizerJsonWith` in `src/sdk/tokenizer/load.zig` of mlx-serve
//! (e45223b83778aacd67d76ff76902c55cf9a2e864), with the same rules for lines and the same output, byte for byte.
//! See NOTICE.

const std = @import("std");
const Allocator = std.mem.Allocator;

/// The largest `tiktoken.model` that a caller should read.
pub const MAX_BYTES: usize = 32 * 1024 * 1024;

pub const Error = Allocator.Error || error{
    /// `tokenizer_config.json` has no string `pretokenize_regex`. A guessed one would give wrong token ids without an error.
    MissingPretokenizeRegex,
    /// `tokenizer_config.json` has no object `added_tokens_decoder`.
    MissingAddedTokens,
    /// An entry of `added_tokens_decoder` is not a token id with an object. `Diag.entry` has its key.
    InvalidAddedToken,
    /// A line is not a base64 token and its rank, or the ranks do not count up from 0.
    MalformedRanks,
};

pub const Diag = struct {
    /// Points into the config of the caller.
    entry: []const u8 = "",
};

/// The text of `tokenizer.json` for `ranks`, the bytes of a `tiktoken.model`. What the ranks do not say comes from
/// `config`, the parsed `tokenizer_config.json` (null if there is none): the split regex and the special tokens.
/// tiktoken encodes the text as it is, so there is no normalizer. The caller owns the result.
pub fn tokenizerJsonAlloc(allocator: Allocator, ranks: []const u8, config: ?std.json.ObjectMap, diag: *Diag) Error![]u8 {
    const regex = (if (config) |c| c.get("pretokenize_regex") else null) orelse return error.MissingPretokenizeRegex;
    if (regex != .string) return error.MissingPretokenizeRegex;
    const specials = config.?.get("added_tokens_decoder") orelse return error.MissingAddedTokens;
    if (specials != .object) return error.MissingAddedTokens;

    var arena_state = std.heap.ArenaAllocator.init(allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();

    const added_tokens = try addedTokensAlloc(arena, specials.object, diag);
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(allocator);
    try out.print(
        allocator,
        "{{\"normalizer\":null,\"decoder\":{{\"type\":\"ByteLevel\"}},\"pre_tokenizer\":{{\"type\":\"Sequence\",\"pretokenizers\":[{{\"type\":\"Split\",\"pattern\":{{\"Regex\":{s}}},\"behavior\":\"Isolated\",\"invert\":false}}," ++
            "{{\"type\":\"ByteLevel\",\"add_prefix_space\":false,\"trim_offsets\":false,\"use_regex\":false}}]}},",
        .{try std.json.Stringify.valueAlloc(arena, regex.string, .{})},
    );
    try appendModel(allocator, arena, &out, ranks);
    try out.print(allocator, ",\"added_tokens\":{s}}}", .{added_tokens});
    return out.toOwnedSlice(allocator);
}

/// `added_tokens_decoder` as the `added_tokens` array of `tokenizer.json`, with every flag, so that the reader of
/// `tokenizer.json` refuses the flags that it does not support.
fn addedTokensAlloc(arena: Allocator, decoder: std.json.ObjectMap, diag: *Diag) Error![]const u8 {
    var list = std.json.Array.init(arena);
    var it = decoder.iterator();
    while (it.next()) |entry| {
        const id = std.fmt.parseInt(u32, entry.key_ptr.*, 10) catch null;
        if (id == null or entry.value_ptr.* != .object) {
            diag.entry = entry.key_ptr.*;
            return error.InvalidAddedToken;
        }
        var token = try entry.value_ptr.object.clone(arena);
        try token.put(arena, "id", .{ .integer = id.? });
        try list.append(.{ .object = token });
    }
    return std.json.Stringify.valueAlloc(arena, std.json.Value{ .array = list }, .{});
}

/// Appends `"model":{...}`. Every split of a token whose halves are both tokens is a merge, ordered by the rank of the
/// merged token, then by those of its halves. `ignore_merges`: a piece of text that is a token stays one.
fn appendModel(allocator: Allocator, arena: Allocator, out: *std.ArrayList(u8), ranks_file: []const u8) Error!void {
    var tokens: std.ArrayList([]const u8) = .empty;
    var ranks: std.StringHashMapUnmanaged(u32) = .empty;
    var lines = std.mem.splitScalar(u8, ranks_file, '\n');
    while (lines.next()) |raw| {
        const line = std.mem.trim(u8, raw, " \t\r");
        if (line.len == 0) continue;
        const space = std.mem.indexOfScalar(u8, line, ' ') orelse return error.MalformedRanks;
        const bytes = try arena.alloc(u8, std.base64.standard.Decoder.calcSizeForSlice(line[0..space]) catch return error.MalformedRanks);
        std.base64.standard.Decoder.decode(bytes, line[0..space]) catch return error.MalformedRanks;
        const rank = std.fmt.parseInt(u32, line[space + 1 ..], 10) catch return error.MalformedRanks;
        if (rank != tokens.items.len) return error.MalformedRanks;
        try tokens.append(arena, bytes);
        try ranks.put(arena, bytes, rank);
    }

    const map = bytesToUnicode();
    try out.appendSlice(allocator, "\"model\":{\"type\":\"BPE\",\"ignore_merges\":true,\"vocab\":{");
    for (tokens.items, 0..) |token, rank| {
        if (rank > 0) try out.append(allocator, ',');
        try out.append(allocator, '"');
        try appendToken(allocator, out, &map, token);
        try out.print(allocator, "\":{d}", .{rank});
    }
    try out.appendSlice(allocator, "},\"merges\":[");
    const Split = struct {
        left: u32,
        right: u32,
        at: usize,

        fn lessThan(_: void, a: @This(), b: @This()) bool {
            return if (a.left != b.left) a.left < b.left else a.right < b.right;
        }
    };
    var splits: std.ArrayList(Split) = .empty;
    var first = true;
    for (tokens.items) |token| {
        splits.clearRetainingCapacity();
        for (1..token.len) |at| {
            const left = ranks.get(token[0..at]) orelse continue;
            const right = ranks.get(token[at..]) orelse continue;
            try splits.append(arena, .{ .left = left, .right = right, .at = at });
        }
        std.mem.sort(Split, splits.items, {}, Split.lessThan);
        for (splits.items) |s| {
            if (!first) try out.append(allocator, ',');
            first = false;
            try out.append(allocator, '"');
            try appendToken(allocator, out, &map, token[0..s.at]);
            try out.append(allocator, ' ');
            try appendToken(allocator, out, &map, token[s.at..]);
            try out.append(allocator, '"');
        }
    }
    try out.appendSlice(allocator, "]}");
}

/// The bytes of a token as the characters of GPT-2, escaped for JSON. No character of the map is a control character.
fn appendToken(allocator: Allocator, out: *std.ArrayList(u8), map: *const [256]u21, bytes: []const u8) Allocator.Error!void {
    for (bytes) |byte| {
        if (byte == '"' or byte == '\\') try out.append(allocator, '\\');
        var utf8: [4]u8 = undefined;
        const len = std.unicode.utf8Encode(map[byte], &utf8) catch unreachable;
        try out.appendSlice(allocator, utf8[0..len]);
    }
}

/// The byte table of GPT-2: a visible Latin-1 character stands for itself, the others follow from U+0100 on.
fn bytesToUnicode() [256]u21 {
    var map: [256]u21 = undefined;
    var next: u21 = 256;
    for (&map, 0..) |*m, byte| {
        switch (byte) {
            '!'...'~', 0xA1...0xAC, 0xAE...0xFF => m.* = @intCast(byte),
            else => {
                m.* = next;
                next += 1;
            },
        }
    }
    return map;
}

/// The same table the other way round: the byte that a character stands for, by its code point. Null: none.
pub fn unicodeToByte() [256 + 68]?u8 {
    var byte_of: [256 + 68]?u8 = @splat(null);
    for (bytesToUnicode(), 0..) |code, byte| byte_of[code] = @intCast(byte);
    return byte_of;
}

const TEST_CONFIG =
    \\{"pretokenize_regex":"\\s+","added_tokens_decoder":{"3":{"content":"<end>","lstrip":true,"special":true}}}
;

const test_json = @import("qsyaml").json;

test "tiktoken: the text of tokenizer.json, byte for byte" {
    const config = try test_json.parseFromSlice(std.json.Value, std.testing.allocator, TEST_CONFIG, .{});
    defer config.deinit();
    var diag: Diag = .{};
    // "a", a line feed, "a\n" (a merge of the two), and a quote.
    const text = try tokenizerJsonAlloc(std.testing.allocator, "YQ== 0\nCg== 1\nYQo= 2\nIg== 3\n", config.value.object, &diag);
    defer std.testing.allocator.free(text);
    try std.testing.expectEqualStrings(
        \\{"normalizer":null,"decoder":{"type":"ByteLevel"},"pre_tokenizer":{"type":"Sequence","pretokenizers":[{"type":"Split","pattern":{"Regex":"\\s+"},"behavior":"Isolated","invert":false},{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":false,"use_regex":false}]},"model":{"type":"BPE","ignore_merges":true,"vocab":{"a":0,"Ċ":1,"aĊ":2,"\"":3},"merges":["a Ċ"]},"added_tokens":[{"content":"<end>","lstrip":true,"special":true,"id":3}]}
    , text);
}

test "tiktoken: which rank files are read and which are refused" {
    const config = try test_json.parseFromSlice(std.json.Value, std.testing.allocator, TEST_CONFIG, .{});
    defer config.deinit();
    var diag: Diag = .{};
    const good = try tokenizerJsonAlloc(std.testing.allocator, "YQ== 0\nYg== 1\n", config.value.object, &diag);
    defer std.testing.allocator.free(good);
    // Empty lines anywhere, line ends of Windows, spaces and tabs around a line, no last line end: all the same file.
    for ([_][]const u8{
        "\n\nYQ== 0\nYg== 1\n",
        "YQ== 0\n\nYg== 1\n",
        "YQ== 0\nYg== 1\n\n \n",
        "YQ== 0\r\nYg== 1\r\n",
        " YQ== 0\t\n\tYg== 1 ",
        "YQ== 0\nYg== 1",
    }) |ranks| {
        errdefer std.debug.print("ranks: '{s}'\n", .{ranks});
        const text = try tokenizerJsonAlloc(std.testing.allocator, ranks, config.value.object, &diag);
        defer std.testing.allocator.free(text);
        try std.testing.expectEqualStrings(good, text);
    }
    for ([_][]const u8{
        "YQ== 0\nYg== 2\n", // a rank is missing
        "YQ== 0\nYg== 0\n", // a rank twice
        "YQ== 1\n", // not from 0
        "YQ== 0\nYg==\n", // no rank
        "YQ== 0\nYg== x\n",
        "YQ== 0\nYg==  1\n", // two spaces
        "YQ==\t0\n", // a tab in place of the space
        "YQ= 0\n", // bad base64
        "!!!! 0\n",
    }) |ranks| {
        errdefer std.debug.print("ranks: '{s}'\n", .{ranks});
        try std.testing.expectError(error.MalformedRanks, tokenizerJsonAlloc(std.testing.allocator, ranks, config.value.object, &diag));
    }
    // An empty file is a vocabulary without tokens. The reader of `tokenizer.json` judges it.
    const empty = try tokenizerJsonAlloc(std.testing.allocator, "", config.value.object, &diag);
    defer std.testing.allocator.free(empty);
    try std.testing.expect(std.mem.indexOf(u8, empty, "\"vocab\":{},\"merges\":[]") != null);
}

test "error-path: tokenizerJsonAlloc, addedTokensAlloc, appendModel, appendToken" {
    const qsgate = @import("qsgate");
    var diag: Diag = .{};
    for ([_]struct { config: ?[]const u8, err: Error, entry: []const u8 = "" }{
        .{ .config = null, .err = error.MissingPretokenizeRegex },
        .{ .config = "{\"added_tokens_decoder\":{}}", .err = error.MissingPretokenizeRegex },
        .{ .config = "{\"pretokenize_regex\":1,\"added_tokens_decoder\":{}}", .err = error.MissingPretokenizeRegex },
        .{ .config = "{\"pretokenize_regex\":\"x\"}", .err = error.MissingAddedTokens },
        .{ .config = "{\"pretokenize_regex\":\"x\",\"added_tokens_decoder\":[]}", .err = error.MissingAddedTokens },
        .{ .config = "{\"pretokenize_regex\":\"x\",\"added_tokens_decoder\":{\"y\":{}}}", .err = error.InvalidAddedToken, .entry = "y" },
        .{ .config = "{\"pretokenize_regex\":\"x\",\"added_tokens_decoder\":{\"7\":\"a\"}}", .err = error.InvalidAddedToken, .entry = "7" },
    }) |c| {
        const config = try test_json.parseFromSlice(std.json.Value, std.testing.allocator, c.config orelse "{}", .{});
        defer config.deinit();
        diag = .{};
        try std.testing.expectError(c.err, tokenizerJsonAlloc(std.testing.allocator, "", if (c.config == null) null else config.value.object, &diag));
        try std.testing.expectEqualStrings(c.entry, diag.entry);
    }
    const config = try test_json.parseFromSlice(std.json.Value, std.testing.allocator, TEST_CONFIG, .{});
    defer config.deinit();
    const runs = try qsgate.run(struct {
        fn go(a: Allocator, cfg: std.json.ObjectMap) !void {
            var d: Diag = .{};
            const ranks = "YQ== 0\nYg== 1\nYWI= 2\n";
            const text = try tokenizerJsonAlloc(a, ranks, cfg, &d);
            defer a.free(text);
            try std.testing.expect(std.mem.indexOf(u8, text, "\"merges\":[\"a b\"]") != null);

            var arena = std.heap.ArenaAllocator.init(a);
            defer arena.deinit();
            const tokens = try addedTokensAlloc(arena.allocator(), cfg.get("added_tokens_decoder").?.object, &d);
            // Every flag stays, so that the reader of `tokenizer.json` sees it.
            try std.testing.expectEqualStrings(
                \\[{"content":"<end>","lstrip":true,"special":true,"id":3}]
            , tokens);
            var out: std.ArrayList(u8) = .empty;
            defer out.deinit(a);
            try appendModel(a, arena.allocator(), &out, ranks);
            out.clearRetainingCapacity();
            const map = bytesToUnicode();
            try appendToken(a, &out, &map, "a\"\n");
            try std.testing.expectEqualStrings("a\\\"Ċ", out.items);
        }
    }.go, .{config.value.object});
    try std.testing.expect(runs >= 2);
}
