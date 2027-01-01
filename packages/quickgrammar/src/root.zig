// SPDX-License-Identifier: Apache-2.0

//! JSON output: which tokens a model may choose next, so that its answer is JSON of a given schema.

const std = @import("std");
const quicktok = @import("quicktok");
pub const token_mask = @import("sushi/token_mask.zig");
pub const json_schema = @import("sushi/json_schema.zig");
const constraint = @import("constraint.zig");

pub const Detail = constraint.Detail;
pub const Schema = constraint.Schema;
pub const Constraint = constraint.Constraint;

const Allocator = std.mem.Allocator;

pub const TableError = error{ UnsupportedTokenizer, OutOfMemory };

/// The bytes of every token of a model. Read-only after `create`: all requests share it, from any thread.
pub const TokenTable = struct {
    tokens: token_mask.TokenBytes,

    /// `rows` is the number of logits of the model. A row without a token stays forbidden. Does not keep `tok`.
    pub fn create(gpa: Allocator, tok: *const quicktok.Tokenizer, rows: usize) TableError!*TokenTable {
        const self = try gpa.create(TokenTable);
        errdefer gpa.destroy(self);

        var arena: std.heap.ArenaAllocator = .init(gpa);
        const bytes = fillBytes(gpa, arena.allocator(), tok, rows) catch |err| {
            arena.deinit();
            return err;
        };
        try token_mask.TokenBytes.initInto(&self.tokens, arena, bytes, null);
        return self;
    }

    pub fn destroy(self: *TokenTable, gpa: Allocator) void {
        self.tokens.deinit();
        gpa.destroy(self);
    }

    /// An added token is never JSON text, also when its content looks like it.
    fn fillBytes(gpa: Allocator, a: Allocator, tok: *const quicktok.Tokenizer, rows: usize) TableError![]?[]const u8 {
        const bytes = try a.alloc(?[]const u8, rows);
        @memset(bytes, null);
        var text: std.ArrayList(u8) = .empty;
        defer text.deinit(gpa);
        for (bytes, 0..) |*slot, id| {
            text.clearRetainingCapacity();
            if (try tok.appendTokenText(gpa, &text, @intCast(id), true) == .none) continue;
            slot.* = try a.dupe(u8, text.items);
        }
        const added = try tok.addedTokensAlloc(gpa);
        defer gpa.free(added);
        for (added) |t| if (t.id < rows) {
            bytes[t.id] = null;
        };
        // With a token for each of these characters, the model can always go on with the JSON.
        var singles: [256]bool = @splat(false);
        for (bytes) |slot| if (slot) |b| if (b.len == 1) {
            singles[b[0]] = true;
        };
        for (singles[0x20..0x7f]) |has| if (!has) return error.UnsupportedTokenizer;
        return bytes;
    }
};

test {
    _ = @import("constraint.zig");
    _ = @import("sushi/json_grammar.zig");
    _ = @import("sushi/json_schema.zig");
    _ = @import("sushi/token_mask.zig");
    _ = @import("sushi/utf8_seq.zig");
}

/// A ByteLevel tokenizer: ids 0 to 255 are the bytes from `first` on, 256 is `{"`, 257 a special token, 258 an added
/// token that looks like JSON.
fn testTokenizer(gpa: Allocator, first: usize) !quicktok.Tokenizer {
    var json: std.ArrayList(u8) = .empty;
    defer json.deinit(gpa);
    try json.appendSlice(gpa,
        \\{"version":"1.0","truncation":null,"padding":null,"added_tokens":[
        \\{"id":257,"content":"<|end|>","single_word":false,"lstrip":false,"rstrip":false,"normalized":false,"special":true},
        \\{"id":258,"content":"{}","single_word":false,"lstrip":false,"rstrip":false,"normalized":false,"special":false}],
        \\"normalizer":null,"post_processor":null,
        \\"pre_tokenizer":{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":true,"use_regex":true},
        \\"decoder":{"type":"ByteLevel","add_prefix_space":true,"trim_offsets":true,"use_regex":true},
        \\"model":{"type":"BPE","dropout":null,"unk_token":null,"continuing_subword_prefix":null,"end_of_word_suffix":null,
        \\"fuse_unk":false,"byte_fallback":false,"ignore_merges":false,"merges":[["{","\""]],"vocab":{"{\"":256
    );
    // GPT-2 writes a byte that is no printable character as the next free character from 256 on.
    var next: u21 = 256;
    for (0..256) |b| {
        const plain = (b >= 33 and b <= 126) or (b >= 161 and b <= 172) or b >= 174;
        var utf8: [4]u8 = undefined;
        const n = try std.unicode.utf8Encode(if (plain) @intCast(b) else next, &utf8);
        if (!plain) next += 1;
        if (b >= first or b == '{' or b == '"') try json.print(gpa, ",{f}:{d}", .{ std.json.fmt(utf8[0..n], .{}), b });
    }
    try json.appendSlice(gpa, "}}}");
    return quicktok.Tokenizer.openJsonBytes(std.testing.io, gpa, json.items);
}

test "TokenTable: the bytes of the tokens, no added token, and rows without a token" {
    const gpa = std.testing.allocator;
    var tok = try testTokenizer(gpa, 0);
    const table = blk: {
        defer tok.deinit();
        break :blk try TokenTable.create(gpa, &tok, 300);
    };
    defer table.destroy(gpa);

    const bytes = table.tokens.bytes;
    try std.testing.expectEqual(300, bytes.len);
    for (bytes[0..256], 0..) |b, i| try std.testing.expectEqualStrings(&.{@intCast(i)}, b.?);
    try std.testing.expectEqualStrings("{\"", bytes[256].?);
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

test "error-path: TokenTable.create" {
    const gpa = std.testing.allocator;
    var partial = try testTokenizer(gpa, 0x21);
    defer partial.deinit();
    try std.testing.expectError(error.UnsupportedTokenizer, TokenTable.create(gpa, &partial, 300));

    var tok = try testTokenizer(gpa, 0);
    defer tok.deinit();
    try std.testing.expectError(error.UnsupportedTokenizer, TokenTable.create(gpa, &tok, 100));
    try std.testing.checkAllAllocationFailures(gpa, struct {
        fn run(a: Allocator, t: *const quicktok.Tokenizer) !void {
            const table = try TokenTable.create(a, t, 300);
            table.destroy(a);
        }
    }.run, .{&tok});
}
