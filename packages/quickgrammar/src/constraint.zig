// SPDX-License-Identifier: Apache-2.0

//! The state of one request with JSON output. Sushi's files do the work; this file adds what is ours: the strict
//! check of the schema, the start after the thinking, the stop tokens, and an error where Sushi drops the mask.

const std = @import("std");
const qsyaml = @import("qsyaml");
const json_schema = @import("sushi/json_schema.zig");
const token_mask = @import("sushi/token_mask.zig");
const schema_check = @import("schema_check.zig");

const Allocator = std.mem.Allocator;
const TokenBytes = token_mask.TokenBytes;

pub const Detail = schema_check.Detail;

/// Longest schema text that is read.
pub const MAX_SCHEMA_BYTES: usize = 64 * 1024;

/// A schema that the grammar enforces completely.
pub const Schema = struct {
    parsed: json_schema.Schema,

    pub const Error = error{ SchemaRefused, OutOfMemory };

    /// `text` is the JSON text of a schema; null means any JSON object. On `SchemaRefused`, `detail` says why.
    pub fn parse(gpa: Allocator, text: ?[]const u8, detail: *Detail) Error!Schema {
        const source = text orelse "{\"type\":\"object\",\"additionalProperties\":true}";
        if (source.len > MAX_SCHEMA_BYTES) {
            detail.set("the schema is longer than {d} bytes", .{MAX_SCHEMA_BYTES});
            return error.SchemaRefused;
        }
        const json = qsyaml.json.parseFromSlice(std.json.Value, gpa, source, .{}) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            else => {
                detail.set("the schema is not valid JSON", .{});
                return error.SchemaRefused;
            },
        };
        defer json.deinit();
        detail.set("the schema is not valid", .{});
        var parsed = json_schema.parseChecked(gpa, json.value, detail, schema_check.checkKeywords) catch |err| return switch (err) {
            error.OutOfMemory => error.OutOfMemory,
            error.InvalidSchema, error.UnsupportedConstruct => error.SchemaRefused,
        };
        errdefer parsed.deinit();
        if (parsed.relaxed) |why| {
            detail.set("{s}", .{why});
            return error.SchemaRefused;
        }
        try schema_check.checkUnions(gpa, parsed.root, detail);
        return .{ .parsed = parsed };
    }

    pub fn deinit(self: *Schema) void {
        self.parsed.deinit();
    }
};

pub const Constraint = struct {
    gpa: Allocator,
    tokens: *const TokenBytes,
    grammar: token_mask.Grammar,
    stops: []const u32,
    /// The token that ends the thinking, until it was committed.
    after: ?u32,

    pub const Error = error{ NoTokenFits, TokenNotAllowed };

    /// Borrows `tokens` and `schema`. `after`: the JSON starts behind this token; null if it starts at once.
    pub fn init(gpa: Allocator, tokens: *const TokenBytes, schema: *const Schema, after: ?u32, stops: []const u32) Allocator.Error!Constraint {
        const own_stops = try gpa.dupe(u32, stops);
        errdefer gpa.free(own_stops);
        return .{
            .gpa = gpa,
            .tokens = tokens,
            .grammar = try .init(gpa, &schema.parsed),
            .stops = own_stops,
            .after = after,
        };
    }

    pub fn deinit(self: *Constraint) void {
        self.grammar.deinit();
        self.gpa.free(self.stops);
    }

    /// Whether the thinking is over, so that the next token belongs to the JSON.
    pub fn inJson(self: *const Constraint) bool {
        return self.after == null;
    }

    /// Writes for every logit whether the next token may NOT be it. `out` has one entry per row of the token table.
    /// On an error the request must end: there is no answer that fits.
    pub fn suppress(self: *Constraint, out: []bool) Error!void {
        std.debug.assert(out.len == self.tokens.bytes.len);
        if (!self.inJson()) {
            @memset(out, false);
            for (self.stops) |id| if (id < out.len) {
                out[id] = true;
            };
            return;
        }
        var allowed = token_mask.buildMask(&self.grammar, self.tokens, out).allowed;
        for (out) |*o| o.* = !o.*;
        const may_stop = self.grammar.isComplete();
        for (self.stops) |id| if (id < out.len) {
            if (!out[id]) allowed -= 1;
            out[id] = !may_stop;
            allowed += @intFromBool(may_stop);
        };
        if (allowed == 0) return error.NoTokenFits;
    }

    /// Takes the next committed token. After an error the state is of no use.
    pub fn advance(self: *Constraint, token: u32) Error!void {
        const is_stop = std.mem.indexOfScalar(u32, self.stops, token) != null;
        if (self.after) |after| {
            if (is_stop) return error.TokenNotAllowed;
            if (token == after) self.after = null;
            return;
        }
        if (is_stop) return if (self.grammar.isComplete()) {} else error.TokenNotAllowed;
        if (token >= self.tokens.bytes.len) return error.TokenNotAllowed;
        const bytes = self.tokens.bytes[token] orelse return error.TokenNotAllowed;
        if (bytes.len == 0) return error.TokenNotAllowed;
        for (bytes) |b| if (!self.grammar.acceptByte(b)) return error.TokenNotAllowed;
    }
};

const words = [_]?[]const u8{ "{", "}", "\"", "a", ":", "true", "null", "{\"a\":", "x", null, null, null };
const stop_a = 9;
const stop_b = 10;
const think_end = 11;

fn expectFree(out: []const bool, want: []const u32) !void {
    var n: usize = 0;
    for (out, 0..) |forbidden, id| if (!forbidden) {
        try std.testing.expect(std.mem.indexOfScalar(u32, want, @intCast(id)) != null);
        n += 1;
    };
    try std.testing.expectEqual(want.len, n);
}

fn expectRefused(text: []const u8, want: []const u8) !void {
    var detail: Detail = .{};
    try std.testing.expectError(error.SchemaRefused, Schema.parse(std.testing.allocator, text, &detail));
    std.testing.expect(std.mem.indexOf(u8, detail.text(), want) != null) catch |err| {
        std.debug.print("schema {s}\n  says: {s}\n  want: {s}\n", .{ text, detail.text(), want });
        return err;
    };
}

test "a request: thinking, the JSON, the stop token" {
    const gpa = std.testing.allocator;
    var tokens: TokenBytes = try .init(.init(gpa), &words, null);
    defer tokens.deinit();
    var detail: Detail = .{};
    var schema = try Schema.parse(gpa,
        \\{"type":"object","properties":{"a":{"anyOf":[{"type":"boolean"},{"type":"null"}]}},"required":["a"],"additionalProperties":false}
    , &detail);
    defer schema.deinit();
    var c: Constraint = try .init(gpa, &tokens, &schema, think_end, &.{ stop_a, stop_b });
    defer c.deinit();

    var out: [words.len]bool = undefined;
    try c.suppress(&out);
    try expectFree(&out, &.{ 0, 1, 2, 3, 4, 5, 6, 7, 8, think_end });
    try c.advance(8);
    try std.testing.expect(!c.inJson());
    try c.advance(think_end);
    try std.testing.expect(c.inJson());

    try c.suppress(&out);
    try expectFree(&out, &.{ 0, 7 });
    try c.advance(7);
    try c.suppress(&out);
    try expectFree(&out, &.{ 5, 6 });
    try c.advance(6);
    try c.suppress(&out);
    try expectFree(&out, &.{1});
    try c.advance(1);
    try c.suppress(&out);
    try expectFree(&out, &.{ stop_a, stop_b });
    try c.advance(stop_b);
}

test "a token that is not allowed, and a state that no token fits, are errors" {
    const gpa = std.testing.allocator;
    var tokens: TokenBytes = try .init(.init(gpa), &words, null);
    defer tokens.deinit();
    var detail: Detail = .{};
    var schema = try Schema.parse(gpa, "{\"type\":\"integer\"}", &detail);
    defer schema.deinit();

    var out: [words.len]bool = undefined;
    for ([_]u32{ 0, stop_a, think_end, words.len, std.math.maxInt(u32) }) |token| {
        var c: Constraint = try .init(gpa, &tokens, &schema, null, &.{stop_a});
        defer c.deinit();
        try std.testing.expectError(error.NoTokenFits, c.suppress(&out));
        try std.testing.expectError(error.TokenNotAllowed, c.advance(token));
    }
    var c: Constraint = try .init(gpa, &tokens, &schema, think_end, &.{stop_a});
    defer c.deinit();
    try std.testing.expectError(error.TokenNotAllowed, c.advance(stop_a));
}

test "json_object takes any object and nothing else" {
    const gpa = std.testing.allocator;
    var detail: Detail = .{};
    var schema = try Schema.parse(gpa, null, &detail);
    defer schema.deinit();
    var g = try token_mask.Grammar.init(gpa, &schema.parsed);
    defer g.deinit();
    try std.testing.expect(!g.allowedBytes().contains('['));
    for ("{\"a\": [1, {\"b\": null}]}") |b| try std.testing.expect(g.acceptByte(b));
    try std.testing.expect(g.isComplete());
}

test "a part that is not enforced is refused by name" {
    const cases = [_][2][]const u8{
        .{ "{\"type\":\"string\",\"pattern\":\"a+\"}", "'pattern' is not supported" },
        .{ "{\"type\":\"integer\",\"minimum\":1}", "'minimum' is not supported" },
        .{ "{\"type\":\"number\",\"exclusiveMaximum\":1}", "'exclusiveMaximum' is not supported" },
        .{ "{\"type\":\"string\",\"format\":\"date\"}", "'format' is not supported" },
        .{ "{\"allOf\":[{\"type\":\"string\"}]}", "'allOf' is not supported" },
        .{ "{\"type\":\"array\",\"uniqueItems\":true}", "'uniqueItems' is not supported" },
        .{ "{\"type\":\"object\",\"properties\":{\"a\":{\"type\":\"array\",\"items\":{\"not\":{}}}}}", "'not' is not supported" },
        .{ "{\"$defs\":{\"A\":{\"multipleOf\":2}},\"$ref\":\"#/$defs/A\"}", "'multipleOf' is not supported" },
        .{ "{\"$ref\":5}", "'$ref' must be a string" },
        .{ "{\"$ref\":{},\"$defs\":{\"A\":{\"type\":\"string\"}}}", "'$ref' must be a string" },
        // A `$ref` can lead to a place that is no schema by itself, and through several places.
        .{ "{\"$ref\":\"#/default\",\"default\":{\"type\":\"string\",\"pattern\":\"a+\"}}", "'pattern' is not supported" },
        .{ "{\"$ref\":\"#/default\",\"default\":{\"$ref\":5}}", "'$ref' must be a string" },
        .{ "{\"$ref\":\"#/default\",\"default\":{\"$ref\":\"#/examples\",\"minLength\":3},\"examples\":{\"type\":\"string\"}}", "'minLength' beside '$ref' is not supported" },
        .{ "{\"type\":\"object\",\"properties\":{\"a\":{\"$ref\":\"#/properties\"}}}", "'a' is not supported" },
        .{ "{\"$ref\":\"#/$defs/A\",\"maxLength\":3,\"$defs\":{\"A\":{\"type\":\"string\"}}}", "'maxLength' beside '$ref' is not supported" },
        .{ "{\"anyOf\":[{\"type\":\"null\"}],\"type\":\"string\"}", "'type' beside 'anyOf' is not supported" },
        .{ "{\"properties\":{\"a\":{\"type\":\"string\"}}}", "'properties' without 'type' is not supported" },
        .{ "{\"type\":\"object\"}", "an object needs 'properties'" },
        .{ "{\"type\":[\"object\",\"null\"]}", "an object needs 'properties'" },
        .{ "{\"$ref\":\"https://example.com/a.json\"}", "does not resolve to a local schema" },
        .{ "{\"anyOf\":[{\"type\":\"integer\"},{\"type\":\"number\"}]}", "begin with the same character" },
        .{ "{\"oneOf\":[{\"type\":\"object\",\"properties\":{}},{\"type\":\"object\",\"properties\":{}}]}", "begin with the same character" },
        .{ "{\"anyOf\":[{},{\"type\":\"null\"}]}", "begin with the same character" },
        .{ "{\"anyOf\":[{\"anyOf\":[{\"type\":\"null\"}]},{\"type\":\"string\"}]}", "a union inside a union" },
        .{ "{\"$defs\":{\"A\":{\"anyOf\":[{\"$ref\":\"#/$defs/A\"}]}},\"$ref\":\"#/$defs/A\"}", "nesting deeper than 64" },
        .{ "{\"$defs\":{\"A\":{\"anyOf\":[{\"$ref\":\"#/$defs/A\"},{\"type\":\"null\"}]}},\"$ref\":\"#/$defs/A\"}", "a union inside a union" },
        .{ "{\"type\":\"array\",\"items\":[{\"type\":\"string\"}]}", "tuple form" },
        .{ "{\"type\":\"object\",\"properties\":{\"a\":5}}", "a schema must be an object or a boolean" },
        .{ "{\"type\":\"text\"}", "type 'text' is not supported" },
        .{ "false", "no value conforms" },
        .{ "{\"type\":", "not valid JSON" },
    };
    for (cases) |case| try expectRefused(case[0], case[1]);
}

test "a definition that no $ref reads does not count, and a $ref may name any schema of the text" {
    try parseAndFree(std.testing.allocator, "{\"$defs\":{\"A\":{\"multipleOf\":2}},\"type\":\"string\"}");
    try parseAndFree(std.testing.allocator,
        \\{"type":"object","properties":{"a":{"type":"string","maxLength":3},"b":{"$ref":"#/properties/a"}}}
    );
}

test "a schema of a hostile client is refused within the limits" {
    const gpa = std.testing.allocator;
    const long = try gpa.alloc(u8, MAX_SCHEMA_BYTES + 1);
    defer gpa.free(long);
    @memset(long, ' ');
    try expectRefused(long, "longer than 65536 bytes");

    var deep: std.ArrayList(u8) = .empty;
    defer deep.deinit(gpa);
    for (0..3000) |_| try deep.appendSlice(gpa, "{\"type\":\"array\",\"items\":");
    try deep.appendSlice(gpa, "true");
    try deep.appendNTimes(gpa, '}', 3000);
    deep.shrinkRetainingCapacity(@min(deep.items.len, MAX_SCHEMA_BYTES));
    try std.testing.expectError(error.SchemaRefused, blk: {
        var detail: Detail = .{};
        break :blk Schema.parse(gpa, deep.items, &detail);
    });

    var nested: std.ArrayList(u8) = .empty;
    defer nested.deinit(gpa);
    for (0..100) |_| try nested.appendSlice(gpa, "{\"type\":\"array\",\"items\":");
    try nested.appendSlice(gpa, "true");
    try nested.appendNTimes(gpa, '}', 100);
    try expectRefused(nested.items, "deeper than 64");

    var wide: std.ArrayList(u8) = .empty;
    defer wide.deinit(gpa);
    try wide.appendSlice(gpa, "{\"type\":\"object\",\"properties\":{\"p\":true");
    for (0..4100) |i| try wide.print(gpa, ",\"{d}\":true", .{i});
    try wide.appendSlice(gpa, "}}");
    try expectRefused(wide.items, "budget");
}

fn parseAndFree(gpa: Allocator, text: []const u8) !void {
    var detail: Detail = .{};
    var schema = try Schema.parse(gpa, text, &detail);
    schema.deinit();
}

test "error-path: Schema.parse, Constraint.init" {
    const text =
        \\{"type":"object","properties":{"a":{"anyOf":[{"$ref":"#/$defs/N"},{"type":"null"}]},"b":{"enum":["x",1]}},
        \\ "required":["a"],"additionalProperties":false,"$defs":{"N":{"type":"array","items":{"type":"string"},"maxItems":3}}}
    ;
    try std.testing.checkAllAllocationFailures(std.testing.allocator, parseAndFree, .{text});

    var tokens: TokenBytes = try .init(.init(std.testing.allocator), &words, null);
    defer tokens.deinit();
    var detail: Detail = .{};
    var schema = try Schema.parse(std.testing.allocator, text, &detail);
    defer schema.deinit();
    try std.testing.checkAllAllocationFailures(std.testing.allocator, struct {
        fn run(gpa: Allocator, t: *const TokenBytes, s: *const Schema) !void {
            var c: Constraint = try .init(gpa, t, s, null, &.{stop_a});
            c.deinit();
        }
    }.run, .{ &tokens, &schema });
}
