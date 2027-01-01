// SPDX-License-Identifier: Apache-2.0

//! Refuses, by name, every part of a JSON Schema that the grammar does not enforce. Nothing is ignored in silence.

const std = @import("std");
const json_schema = @import("sushi/json_schema.zig");
const json_grammar = @import("sushi/json_grammar.zig");

const Allocator = std.mem.Allocator;
const Value = std.json.Value;
const Node = json_schema.Node;

pub const Detail = json_schema.Detail;
pub const Error = error{ SchemaRefused, OutOfMemory };

/// What a keyword holds, or why it may stand in a schema.
const Use = enum {
    /// The grammar enforces it.
    enforced,
    /// It says nothing about the value.
    note,
    schema,
    schema_or_bool,
    schema_list,
    schema_map,
    /// Names of schemas that only a `$ref` uses.
    definitions,
};

const keywords = std.StaticStringMap(Use).initComptime(.{
    .{ "type", .enforced },
    .{ "enum", .enforced },
    .{ "const", .enforced },
    .{ "$ref", .enforced },
    .{ "required", .enforced },
    .{ "minLength", .enforced },
    .{ "maxLength", .enforced },
    .{ "minItems", .enforced },
    .{ "maxItems", .enforced },
    .{ "items", .schema },
    .{ "additionalProperties", .schema_or_bool },
    .{ "anyOf", .schema_list },
    .{ "oneOf", .schema_list },
    .{ "properties", .schema_map },
    .{ "$defs", .definitions },
    .{ "definitions", .definitions },
    .{ "title", .note },
    .{ "description", .note },
    .{ "default", .note },
    .{ "examples", .note },
    .{ "deprecated", .note },
    .{ "readOnly", .note },
    .{ "writeOnly", .note },
    .{ "$comment", .note },
    .{ "$schema", .note },
});

/// Checks the text form. `json_schema.parse` must still accept the schema, and `checkUnions` what it makes of it.
pub fn checkKeywords(value: Value, detail: *Detail) Error!void {
    return checkSchema(value, 0, detail);
}

fn refuse(detail: *Detail, comptime fmt: []const u8, args: anytype) Error {
    detail.set(fmt, args);
    return error.SchemaRefused;
}

/// A name of the client, cut to what a message can carry.
fn clip(name: []const u8) []const u8 {
    return name[0..@min(name.len, 40)];
}

fn checkSchema(value: Value, depth: usize, detail: *Detail) Error!void {
    if (depth > json_schema.max_schema_depth) return refuse(detail, "schema nesting is deeper than {d}", .{json_schema.max_schema_depth});
    if (value == .bool) return;
    if (value != .object) return refuse(detail, "a schema must be an object or a boolean", .{});
    const obj = value.object;

    // The parser reads only the first of these and drops what stands beside it.
    const alone: ?[]const u8 = for ([_][]const u8{ "$ref", "anyOf", "oneOf" }) |k| {
        if (obj.contains(k)) break k;
    } else null;
    const typed = obj.contains("type") or obj.contains("enum") or obj.contains("const");

    var it = obj.iterator();
    while (it.next()) |entry| {
        const name = entry.key_ptr.*;
        const use = keywords.get(name) orelse return refuse(detail, "'{s}' is not supported", .{clip(name)});
        switch (use) {
            .note, .definitions => {},
            else => {
                if (alone) |k| if (!std.mem.eql(u8, k, name)) return refuse(detail, "'{s}' beside '{s}' is not supported", .{ name, k });
                if (alone == null and !typed) return refuse(detail, "'{s}' without 'type' is not supported", .{name});
            },
        }
        const child = entry.value_ptr.*;
        switch (use) {
            .enforced, .note => {},
            .schema, .schema_or_bool => try checkSchema(child, depth + 1, detail),
            .schema_list => {
                if (child != .array) return refuse(detail, "'{s}' must be an array", .{name});
                for (child.array.items) |option| try checkSchema(option, depth + 1, detail);
            },
            .schema_map, .definitions => {
                if (child != .object) return refuse(detail, "'{s}' must be an object", .{name});
                for (child.object.values()) |v| try checkSchema(v, depth + 1, detail);
            },
        }
    }

    if (obj.get("type")) |t| {
        const is_object = switch (t) {
            .string => |s| std.mem.eql(u8, s, "object"),
            .array => |list| for (list.items) |item| {
                if (item == .string and std.mem.eql(u8, item.string, "object")) break true;
            } else false,
            else => false,
        };
        // The parser takes such an object as closed, so the only answer would be `{}`.
        if (is_object and !obj.contains("enum") and !obj.contains("const") and
            !obj.contains("properties") and !obj.contains("additionalProperties"))
            return refuse(detail, "an object needs 'properties' or 'additionalProperties'", .{});
    }
}

/// The grammar follows one option of a union, and the first byte of the value must decide which.
pub fn checkUnions(gpa: Allocator, root: *const Node, detail: *Detail) Error!void {
    var seen: std.AutoHashMapUnmanaged(*const Node, void) = .empty;
    defer seen.deinit(gpa);
    var todo: std.ArrayList(*const Node) = .empty;
    defer todo.deinit(gpa);
    try todo.append(gpa, root);
    while (todo.pop()) |node| {
        if ((try seen.getOrPut(gpa, node)).found_existing) continue;
        if (node.kind == .any_of) {
            var taken: json_grammar.ByteMask = .empty();
            for (node.any_of_options) |option| {
                if (option.kind == .any_of) return refuse(detail, "a union inside a union is not supported", .{});
                const start = json_grammar.startBytes(option);
                for (start.bits, taken.bits) |a, b| if (a & b != 0)
                    return refuse(detail, "'anyOf', 'oneOf' or a 'type' list with two options that begin with the same character is not supported", .{});
                taken.merge(start);
                try todo.append(gpa, option);
            }
        }
        for (node.obj_properties) |p| try todo.append(gpa, p.schema);
        if (node.obj_additional_schema) |s| try todo.append(gpa, s);
        if (node.arr_items) |s| try todo.append(gpa, s);
    }
}
