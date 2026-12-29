// SPDX-License-Identifier: Apache-2.0

//! A model directory whose tokenizer is `tiktoken.model` (#2079).
//!
//! The pinned mlx-serve adapter reads the rank file. This file adds what the ranks do not say, from
//! `tokenizer_config.json`: the split regex (`pretokenize_regex`) and the special tokens (`added_tokens_decoder`).
//! The result is `tokenizer.json` text for `Tokenizer.openJsonBytes`, which checks it like any other. tiktoken
//! encodes the text as it is, so there is no normalizer.

const std = @import("std");
const mlx_serve_text = @import("mlx_serve_text");
const diag = @import("diag.zig");

const Allocator = std.mem.Allocator;

pub const MAX_TIKTOKEN_BYTES: usize = 32 * 1024 * 1024;

pub const LoadError = Allocator.Error || error{ LoadFailed, UnsupportedFeature };

/// The caller owns the result. `config` is the parsed `tokenizer_config.json`, or null if there is none.
pub fn tokenizerJsonAlloc(allocator: Allocator, ranks: []const u8, config: ?std.json.ObjectMap) LoadError![]u8 {
    // A guessed regex would give wrong token ids without an error.
    const regex = if (config) |c| c.get("pretokenize_regex") else null;
    if (regex == null or regex.? != .string) {
        diag.set("tiktoken.model needs the split regex 'pretokenize_regex' in tokenizer_config.json");
        return error.UnsupportedFeature;
    }
    const specials = config.?.get("added_tokens_decoder") orelse .null;
    if (specials != .object) {
        diag.set("tiktoken.model needs the special tokens 'added_tokens_decoder' in tokenizer_config.json");
        return error.UnsupportedFeature;
    }

    var arena_state = std.heap.ArenaAllocator.init(allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();

    const pre_tokenizer = try std.fmt.allocPrint(
        arena,
        "{{\"type\":\"Sequence\",\"pretokenizers\":[{{\"type\":\"Split\",\"pattern\":{{\"Regex\":{s}}},\"behavior\":\"Isolated\",\"invert\":false}}," ++
            "{{\"type\":\"ByteLevel\",\"add_prefix_space\":false,\"trim_offsets\":false,\"use_regex\":false}}]}}",
        .{try std.json.Stringify.valueAlloc(arena, regex.?.string, .{})},
    );
    const text = mlx_serve_text.load.tiktokenToTokenizerJsonWith(arena, ranks, .{
        .pre_tokenizer = pre_tokenizer,
        .ignore_merges = true,
        .added_tokens = try addedTokensAlloc(arena, specials.object),
    }) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        else => {
            diag.set("tiktoken.model is malformed: each line must be a base64 token and its rank, and the ranks must count up from 0");
            return error.LoadFailed;
        },
    };
    std.debug.assert(text[0] == '{');
    return std.mem.concat(allocator, u8, &.{ "{\"normalizer\":null,\"decoder\":{\"type\":\"ByteLevel\"},", text[1..] });
}

/// `added_tokens_decoder` as the `added_tokens` array of `tokenizer.json`, with every flag, so that
/// `Tokenizer.openJsonBytes` refuses the flags that it does not support.
fn addedTokensAlloc(arena: Allocator, decoder: std.json.ObjectMap) LoadError![]const u8 {
    var list = std.json.Array.init(arena);
    var it = decoder.iterator();
    while (it.next()) |entry| {
        const id = std.fmt.parseInt(u32, entry.key_ptr.*, 10) catch null;
        if (id == null or entry.value_ptr.* != .object) {
            diag.setFmt("tokenizer_config.json: 'added_tokens_decoder' entry '{s}' must be a token id with an object", .{entry.key_ptr.*});
            return error.LoadFailed;
        }
        var token = try entry.value_ptr.object.clone(arena);
        try token.put(arena, "id", .{ .integer = id.? });
        try list.append(.{ .object = token });
    }
    return std.json.Stringify.valueAlloc(arena, std.json.Value{ .array = list }, .{});
}

test "error-path: tokenizerJsonAlloc, addedTokensAlloc" {
    const qsgate = @import("qsgate");
    const config_json =
        \\{"pretokenize_regex":"\\s+","added_tokens_decoder":{"2":{"content":"<end>","lstrip":true,"special":true}}}
    ;
    const config = try std.json.parseFromSlice(std.json.Value, std.testing.allocator, config_json, .{});
    defer config.deinit();
    const runs = try qsgate.run(struct {
        fn go(a: Allocator, cfg: std.json.ObjectMap) !void {
            const text = try tokenizerJsonAlloc(a, "YQ== 0\nYWE= 1\n", cfg);
            defer a.free(text);
            const parsed = try std.json.parseFromSlice(std.json.Value, std.testing.allocator, text, .{});
            defer parsed.deinit();
            const model = parsed.value.object.get("model").?.object;
            try std.testing.expect(model.get("ignore_merges").?.bool);
            try std.testing.expectEqual(@as(i64, 1), model.get("vocab").?.object.get("aa").?.integer);

            var arena = std.heap.ArenaAllocator.init(a);
            defer arena.deinit();
            const tokens = try addedTokensAlloc(arena.allocator(), cfg.get("added_tokens_decoder").?.object);
            // Every flag stays, so that the check of `tokenizer.json` sees it.
            try std.testing.expectEqualStrings(
                \\[{"content":"<end>","lstrip":true,"special":true,"id":2}]
            , tokens);
        }
    }.go, .{config.value.object});
    try std.testing.expect(runs >= 2);
}
