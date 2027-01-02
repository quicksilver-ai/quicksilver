//! The part of Sushi's `src/text/tokenizer_types.zig` that `json_schema.zig` uses.
const std = @import("std");

/// Deepest schema-within-schema nesting `json_schema.parse` accepts.
pub const max_schema_depth: usize = 64;
/// Maximum total schema nodes visited in one parse.
pub const max_schema_visits: usize = 4096;
/// Maximum raw entries accepted in a `"type": [...]` list before deduplication.
pub const max_type_list_len: usize = 16;

/// Shared node-visit budget for one JSON Schema traversal.
pub const SchemaVisitBudget = struct {
    visited: usize = 0,
    limit: usize = max_schema_visits,

    pub fn consume(self: *SchemaVisitBudget) bool {
        if (self.visited >= self.limit) return false;
        self.visited += 1;
        return true;
    }

    pub fn exhausted(self: *const SchemaVisitBudget) bool {
        return self.visited >= self.limit;
    }
};

/// What `json_schema.parseExplained` could not enforce, in words a client can act on.
pub const SchemaDetail = struct {
    buf: [128]u8 = undefined,
    len: usize = 0,

    pub fn text(self: *const SchemaDetail) []const u8 {
        return self.buf[0..self.len];
    }

    pub fn set(self: *SchemaDetail, comptime fmt: []const u8, args: anytype) void {
        self.len = if (std.fmt.bufPrint(&self.buf, fmt, args)) |written| written.len else |_| self.buf.len;
    }
};
