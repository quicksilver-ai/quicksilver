// SPDX-License-Identifier: Apache-2.0

//! JSON output: which tokens a model may choose next, so that its answer is JSON of a given schema.

const std = @import("std");
const quicktok = @import("quicktok");
pub const token_mask = @import("sushi/token_mask.zig");
pub const json_schema = @import("sushi/json_schema.zig");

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
