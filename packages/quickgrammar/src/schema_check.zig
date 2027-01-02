// SPDX-License-Identifier: Apache-2.0

//! Refuses, by name, every part of a JSON Schema that the grammar does not enforce. Nothing is ignored in silence.
//!
//! The parser calls `checkKeywords` on each object that it reads as a schema, also on the way through a `$ref`. So there
//! is no second walk that could miss a place: what was not checked was not read.

const std = @import("std");
const json_schema = @import("sushi/json_schema.zig");
const json_grammar = @import("sushi/json_grammar.zig");

const Allocator = std.mem.Allocator;
const Node = json_schema.Node;

pub const Detail = json_schema.Detail;
pub const Error = error{ SchemaRefused, OutOfMemory };

/// Why a keyword may stand in a schema.
const Use = enum {
    /// The grammar enforces it.
    enforced,
    /// It says nothing about the value. A definition counts only where a `$ref` reads it.
    note,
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
    .{ "items", .enforced },
    .{ "additionalProperties", .enforced },
    .{ "anyOf", .enforced },
    .{ "oneOf", .enforced },
    .{ "properties", .enforced },
    .{ "$defs", .note },
    .{ "definitions", .note },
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

fn refuse(detail: *Detail, comptime fmt: []const u8, args: anytype) error{SchemaRefused} {
    detail.set(fmt, args);
    return error.SchemaRefused;
}

/// A name of the client, cut to what a message can carry.
fn clip(name: []const u8) []const u8 {
    return name[0..@min(name.len, 40)];
}

/// Checks the keywords of one schema object, not of the schemas inside it: the parser brings each of them here.
pub fn checkKeywords(obj: std.json.ObjectMap, detail: *Detail) error{SchemaRefused}!void {
    // The parser reads only the first of these and drops what stands beside it.
    const alone: ?[]const u8 = for ([_][]const u8{ "$ref", "anyOf", "oneOf" }) |k| {
        if (obj.contains(k)) break k;
    } else null;
    const typed = obj.contains("type") or obj.contains("enum") or obj.contains("const");

    for (obj.keys()) |name| {
        const use = keywords.get(name) orelse return refuse(detail, "'{s}' is not supported", .{clip(name)});
        if (use == .note) continue;
        if (alone) |k| if (!std.mem.eql(u8, k, name)) return refuse(detail, "'{s}' beside '{s}' is not supported", .{ name, k });
        if (alone == null and !typed) return refuse(detail, "'{s}' without 'type' is not supported", .{name});
    }

    // The parser passes over any other value.
    if (obj.get("$ref")) |ref| if (ref != .string) return refuse(detail, "'$ref' must be a string", .{});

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
