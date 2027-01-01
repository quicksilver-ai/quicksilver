// SPDX-License-Identifier: Apache-2.0
//! Row family `qs_enc` (QS-ENC-1: single prompt-encoder owner in `packages/quickserve/src/tokenizer.zig`) and its tests.

const root = @import("../root.zig");
const Row = root.Row;

pub const rows = [_]Row{
    .{
        // Only `packages/quickserve/src/tokenizer.zig` may call `quicktok`'s `encodeAlloc` or
        // `encodeSpansAlloc` in non-test `quickserve` code; every other caller goes through
        // `Tokenizer.encodePlainAlloc` (plain text) or `Tokenizer.encodeChatAlloc` (origin-tagged spans).
        .id = "QS-ENC-1",
        .added_by = "one-prompt-encoder",
        .scope = &.{"packages/quickserve/src/"},
        .owners = &.{
            .{ .path = "packages/quickserve/src/tokenizer.zig" },
        },
        .except = &.{
            .{
                .path = "packages/quickserve/src/quicktok_tests.zig",
                .names = &.{"encodeAlloc"},
                .reason = root.Except.consumer_test,
            },
        },
        .allow = &.{},
        .include_tests = false,
        .rule = .{
            .names_only_in_owners = .{
                .names = &.{
                    .{ .exact = "encodeAlloc" },
                    .{ .exact = "encodeSpansAlloc" },
                },
            },
        },
    },
};

test "live row QS-ENC-1: refuses encodeAlloc and encodeSpansAlloc outside quickserve/src/tokenizer.zig" {
    const std = @import("std");
    const zc = @import("../root.zig");
    const th = @import("../tests.zig");
    const NO_ALLOW = th.NO_ALLOW;
    const expectCleanParse = th.expectCleanParse;
    const hasFindingId = th.hasFindingId;
    const findLiveRow = th.findLiveRow;
    const a = std.testing.allocator;

    const row = findLiveRow("QS-ENC-1") orelse return error.MissingQsEnc1Row;
    const rows_one = [_]zc.Row{row};

    // Negative check: planting one encodeAlloc or encodeSpansAlloc call outside tokenizer.zig fires QS-ENC-1.
    const bad = [_]struct { path: []const u8, src: []const u8 }{
        .{ .path = "packages/quickserve/src/chat_completions.zig", .src = "pub fn f(tok: anytype) void { _ = tok.encodeAlloc(undefined, \"x\", .{}); }\n" },
        .{ .path = "packages/quickserve/src/openai.zig", .src = "pub fn f(tok: anytype) void { _ = tok.encodeSpansAlloc(undefined, undefined, .{}); }\n" },
    };
    for (bad) |c| {
        try expectCleanParse(a, c.src);
        var rep = try zc.checkSource(a, c.path, c.src, &rows_one, NO_ALLOW);
        defer rep.deinit(a);
        try std.testing.expect(hasFindingId(&rep, "QS-ENC-1"));
    }

    // Green: tokenizer.zig owns encodeAlloc/encodeSpansAlloc; other files use encodePlainAlloc/encodeChatAlloc.
    const ok_owner = "pub fn f(tok: anytype) void { _ = tok.encodeAlloc(undefined, \"x\", .{}); _ = tok.encodeSpansAlloc(undefined, undefined, .{}); }\n";
    try expectCleanParse(a, ok_owner);
    {
        var rep = try zc.checkSource(a, "packages/quickserve/src/tokenizer.zig", ok_owner, &rows_one, NO_ALLOW);
        defer rep.deinit(a);
        try std.testing.expectEqual(@as(usize, 0), rep.findings.items.len);
    }

    const ok_caller = "pub fn f(tok: anytype) void { _ = tok.encodePlainAlloc(undefined, \"x\", true); _ = tok.encodeChatAlloc(undefined, undefined); }\n";
    try expectCleanParse(a, ok_caller);
    {
        var rep = try zc.checkSource(a, "packages/quickserve/src/chat_completions.zig", ok_caller, &rows_one, NO_ALLOW);
        defer rep.deinit(a);
        try std.testing.expect(!hasFindingId(&rep, "QS-ENC-1"));
    }
}
