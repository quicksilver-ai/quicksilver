// SPDX-License-Identifier: Apache-2.0

//! A model directory whose tokenizer is `tiktoken.model` (#2079).
//!
//! `quickformats.tiktoken` is the only reader of the format: quicktok does not call the converter of mlx-serve. It
//! gives `tokenizer.json` text for `Tokenizer.openJsonBytes`, which checks it like any other. This file has the
//! messages.

const std = @import("std");
const tiktoken = @import("quickformats").tiktoken;
const diag = @import("diag.zig");

const Allocator = std.mem.Allocator;

pub const LoadError = Allocator.Error || error{ LoadFailed, UnsupportedFeature };

/// The caller owns the result. `config` is the parsed `tokenizer_config.json`, or null if there is none.
pub fn tokenizerJsonAlloc(allocator: Allocator, ranks: []const u8, config: ?std.json.ObjectMap) LoadError![]u8 {
    var d: tiktoken.Diag = .{};
    return tiktoken.tokenizerJsonAlloc(allocator, ranks, config, &d) catch |err| {
        switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            error.MissingPretokenizeRegex => diag.set("tiktoken.model needs the split regex 'pretokenize_regex' in tokenizer_config.json"),
            error.MissingAddedTokens => diag.set("tiktoken.model needs the special tokens 'added_tokens_decoder' in tokenizer_config.json"),
            error.InvalidAddedToken => {
                diag.setFmt("tokenizer_config.json: 'added_tokens_decoder' entry '{s}' must be a token id with an object", .{d.entry});
                return error.LoadFailed;
            },
            error.MalformedRanks => {
                diag.set("tiktoken.model is malformed: each line must be a base64 token and its rank, and the ranks must count up from 0");
                return error.LoadFailed;
            },
        }
        return error.UnsupportedFeature;
    };
}

test "error-path: tokenizerJsonAlloc" {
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
        }
    }.go, .{config.value.object});
    try std.testing.expect(runs >= 2);
}
