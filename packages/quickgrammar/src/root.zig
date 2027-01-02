// SPDX-License-Identifier: Apache-2.0

//! JSON output: which tokens a model may choose next, so that its answer is JSON of a given schema.

const std = @import("std");
// Private: a grammar of a schema that `Schema.parse` did not check can recurse without end.
const token_mask = @import("sushi/token_mask.zig");
const constraint = @import("constraint.zig");

pub const Detail = constraint.Detail;
pub const Schema = constraint.Schema;
pub const Constraint = constraint.Constraint;

const Allocator = std.mem.Allocator;

pub const TableError = error{ UnsupportedTokenizer, OutOfMemory };

/// The text of every token of a model. Read-only after `create`: all requests share it, from any thread.
pub const TokenTable = struct {
    tokens: token_mask.TokenBytes,

    /// `texts` has the bytes of each token by its id, and null for a token that is no text of an answer, such as a
    /// special or an added one. `rows` is the number of logits of the model; a row without a text stays forbidden.
    /// Does not keep `texts`.
    pub fn create(gpa: Allocator, texts: []const ?[]const u8, rows: usize) TableError!*TokenTable {
        // With a token for each of these characters, the model can always go on with the JSON.
        var singles: [256]bool = @splat(false);
        for (texts[0..@min(texts.len, rows)]) |text| if (text) |t| if (t.len == 1) {
            singles[t[0]] = true;
        };
        for (singles[0x20..0x7f]) |has| if (!has) return error.UnsupportedTokenizer;

        const self = try gpa.create(TokenTable);
        errdefer gpa.destroy(self);
        var arena: std.heap.ArenaAllocator = .init(gpa);
        const own = copyTexts(arena.allocator(), texts, rows) catch |err| {
            arena.deinit();
            return err;
        };
        try token_mask.TokenBytes.initInto(&self.tokens, arena, own, null);
        return self;
    }

    pub fn destroy(self: *TokenTable, gpa: Allocator) void {
        self.tokens.deinit();
        gpa.destroy(self);
    }

    fn copyTexts(a: Allocator, texts: []const ?[]const u8, rows: usize) Allocator.Error![]?[]const u8 {
        const own = try a.alloc(?[]const u8, rows);
        for (own, 0..) |*slot, id| {
            const text = if (id < texts.len) texts[id] else null;
            slot.* = if (text) |t| try a.dupe(u8, t) else null;
        }
        return own;
    }
};

test {
    _ = @import("constraint.zig");
    _ = @import("sushi/json_grammar.zig");
    _ = @import("sushi/json_schema.zig");
    _ = @import("sushi/token_mask.zig");
    _ = @import("sushi/utf8_seq.zig");
}

/// Ids 0 to 255 are the single bytes, 256 is `{"`, 257 is a token without text.
const test_texts: [258]?[]const u8 = blk: {
    var texts: [258]?[]const u8 = @splat(null);
    for (0..256) |b| texts[b] = &[1]u8{b};
    texts[256] = "{\"";
    break :blk texts;
};

test "TokenTable: the texts of the tokens, and rows without a text" {
    const gpa = std.testing.allocator;
    const table = try TokenTable.create(gpa, &test_texts, 300);
    defer table.destroy(gpa);

    const bytes = table.tokens.bytes;
    try std.testing.expectEqual(300, bytes.len);
    for (test_texts[0..257], bytes[0..257]) |want, got| {
        try std.testing.expectEqualStrings(want.?, got.?);
        try std.testing.expect(want.?.ptr != got.?.ptr);
    }
    for (bytes[257..]) |b| try std.testing.expectEqual(null, b);

    var detail: Detail = .{};
    var schema = try Schema.parse(gpa, null, &detail);
    defer schema.deinit();
    // The second stop token is one of a model with more logits.
    var c: Constraint = try .init(gpa, &table.tokens, &schema, null, &.{ 257, 248044 });
    defer c.deinit();
    var out: [300]bool = undefined;
    try c.suppress(&out);
    for (out, 0..) |forbidden, id| try std.testing.expectEqual(id != '{' and id != 256, forbidden);
    try c.advance('{');
    try c.advance('}');
    try c.suppress(&out);
    for (out, 0..) |forbidden, id| try std.testing.expectEqual(id != 257, forbidden);

    var only_outside: Constraint = try .init(gpa, &table.tokens, &schema, null, &.{248044});
    defer only_outside.deinit();
    try only_outside.advance('{');
    try only_outside.advance('}');
    try std.testing.expectError(error.NoTokenFits, only_outside.suppress(&out));
}

test "TokenTable: fewer logits than tokens" {
    const gpa = std.testing.allocator;
    const table = try TokenTable.create(gpa, &test_texts, 128);
    defer table.destroy(gpa);
    try std.testing.expectEqual(128, table.tokens.bytes.len);
}

test "error-path: TokenTable.create" {
    const gpa = std.testing.allocator;
    var partial = test_texts;
    partial['~'] = null;
    try std.testing.expectError(error.UnsupportedTokenizer, TokenTable.create(gpa, &partial, 300));
    try std.testing.expectError(error.UnsupportedTokenizer, TokenTable.create(gpa, &test_texts, 100));
    try std.testing.checkAllAllocationFailures(gpa, struct {
        fn run(a: Allocator) !void {
            const table = try TokenTable.create(a, &test_texts, 300);
            table.destroy(a);
        }
    }.run, .{});
}
