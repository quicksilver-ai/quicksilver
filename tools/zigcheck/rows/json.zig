// SPDX-License-Identifier: Apache-2.0
//! Row family `json` (JSON-1) and its tests (#1708).
//!
//! Enforces that all non-test JSON parsing (`std.json.parseFromSlice*`,
//! `std.json.parseFromTokenSource*`, `std.json.Value.jsonParse*`, and nesting-depth
//! helpers) goes through the single depth-bounded owner `packages/qsyaml/src/qs_json.zig`.

const root = @import("../root.zig");
const Row = root.Row;

pub const rows = [_]Row{
    .{
        .id = "JSON-1",
        .added_by = "#1708",
        .scope = &.{""},
        .owners = &.{
            .{ .path = "packages/qsyaml/src/qs_json.zig" },
        },
        .allow = &.{},
        .include_tests = false,
        .rule = .{
            .names_only_in_owners = .{
                .fn_decls_only = true,
                .names = &.{
                    .{ .exact = "checkJsonNestingDepth" },
                    .{ .exact = "checkNestingDepth" },
                },
            },
        },
    },
};

test "JSON-1 (#1708): std.json.parseFromSlice* and depth guards confined to packages/qsyaml/src/qs_json.zig" {
    const std = @import("std");
    const zc = @import("../root.zig");
    const th = @import("../tests.zig");
    const NO_ALLOW = th.NO_ALLOW;
    const expectCleanParse = th.expectCleanParse;
    const hasFindingId = th.hasFindingId;
    const findLiveRow = th.findLiveRow;
    const a = std.testing.allocator;

    var fsn = findLiveRow("FS-N") orelse return error.MissingFsNRow;
    fsn.allow = &.{};
    const json1 = findLiveRow("JSON-1") orelse return error.MissingJson1Row;
    try std.testing.expectEqual(@as(usize, 0), json1.allow.len);
    const pair = [_]zc.Row{ fsn, json1 };

    const bad_cases = [_][]const u8{
        "const std = @import(\"std\");\npub fn f(al: std.mem.Allocator, s: []const u8) !void { _ = try std.json.parseFromSlice(std.json.Value, al, s, .{}); }\n",
        "const std = @import(\"std\");\npub fn f(al: std.mem.Allocator, s: []const u8) !void { _ = try std.json.parseFromSliceLeaky(std.json.Value, al, s, .{}); }\n",
        "const std = @import(\"std\");\npub fn f(al: std.mem.Allocator, src: anytype) !void { _ = try std.json.parseFromTokenSource(std.json.Value, al, src, .{}); }\n",
        "const std = @import(\"std\");\npub fn f(al: std.mem.Allocator, src: anytype) !void { _ = try std.json.parseFromTokenSourceLeaky(std.json.Value, al, src, .{}); }\n",
        "const std = @import(\"std\");\npub fn f(al: std.mem.Allocator, src: anytype) !void { _ = try std.json.Value.jsonParse(al, src, .{}); }\n",
        "const std = @import(\"std\");\npub fn f(al: std.mem.Allocator, v: std.json.Value) !void { _ = try std.json.Value.jsonParseFromValue(al, v, .{}); }\n",
        "const std = @import(\"std\");\npub fn f(al: std.mem.Allocator, s: []const u8) void { var sc = std.json.Scanner.initCompleteInput(al, s); sc.deinit(); }\n",
        "pub fn checkJsonNestingDepth(raw: []const u8, max: usize) bool { _ = raw; _ = max; return true; }\n",
        "pub fn checkNestingDepth(raw: []const u8, max: usize) bool { _ = raw; _ = max; return true; }\n",
    };

    for (bad_cases) |src| {
        try expectCleanParse(a, src);
        var r_bad = try zc.checkSource(a, "packages/quickserve/src/bad_json.zig", src, &pair, NO_ALLOW);
        defer r_bad.deinit(a);
        try std.testing.expect(hasFindingId(&r_bad, "JSON-1"));

        var r_owner = try zc.checkSource(a, "packages/qsyaml/src/qs_json.zig", src, &pair, NO_ALLOW);
        defer r_owner.deinit(a);
        try std.testing.expect(!hasFindingId(&r_owner, "JSON-1"));
    }

    // Binding `std.json` as an alias value is denied by FS-N so aliases cannot bypass JSON-1.
    const alias_src = "const std = @import(\"std\");\nconst j = std.json;\npub fn f(al: std.mem.Allocator, s: []const u8) !void { _ = try j.parseFromSlice(std.json.Value, al, s, .{}); }\n";
    try expectCleanParse(a, alias_src);
    var r_alias = try zc.checkSource(a, "packages/quickserve/src/bad_alias.zig", alias_src, &pair, NO_ALLOW);
    defer r_alias.deinit(a);
    try std.testing.expect(hasFindingId(&r_alias, "FS-N"));

    // Positive controls: callers using qsyaml.json, std.json.Stringify, or re-exporting checkJsonNestingDepth pass.
    const ok_src =
        \\const std = @import("std");
        \\const qsyaml = @import("qsyaml");
        \\pub const checkJsonNestingDepth = qsyaml.json.checkNestingDepth;
        \\pub fn f(al: std.mem.Allocator, s: []const u8) ![]u8 {
        \\    var p = try qsyaml.json.parseFromSlice(std.json.Value, al, s, .{});
        \\    defer p.deinit();
        \\    return std.json.Stringify.valueAlloc(al, p.value, .{});
        \\}
        \\
    ;
    try expectCleanParse(a, ok_src);
    var r_ok = try zc.checkSource(a, "packages/quickserve/src/ok_json.zig", ok_src, &pair, NO_ALLOW);
    defer r_ok.deinit(a);
    try std.testing.expect(!hasFindingId(&r_ok, "JSON-1"));
    try std.testing.expect(!hasFindingId(&r_ok, "FS-N"));
}
