// SPDX-License-Identifier: Apache-2.0
//! Row family `stdio` (STDIO-1) and its tests.

const root = @import("../root.zig");
const Row = root.Row;

pub const rows = [_]Row{
    .{
        .id = "STDIO-1",
        .added_by = "issue-1075",
        .scope = &.{ "src/", "packages/", "tools/zigcheck/", "tests/abi_facts_tests.zig" },
        .owners = &.{},
        .allow = &.{},
        .include_tests = true,
        .rule = .{
            .no_method_on_call_result = .{
                .factory_callees = &.{ "stdout", "stderr" },
                .forbidden_methods = &.{ "writer", "writePositional", "writePositionalAll" },
            },
        },
    },
};

test "STDIO-1: refuses positional writers on stdout/stderr (direct, aliased, @field) and allows writerStreaming and non-stdio writers (#1075)" {
    const std = @import("std");
    const zc = @import("../root.zig");
    const th = @import("../tests.zig");
    const NO_ALLOW = th.NO_ALLOW;
    const expectCleanParse = th.expectCleanParse;
    const findLiveRow = th.findLiveRow;
    const a = std.testing.allocator;
    const stdio_row = findLiveRow("STDIO-1") orelse return error.MissingStdio1Row;
    try std.testing.expect(stdio_row.include_tests);
    const single = [_]zc.Row{stdio_row};

    // Red cases: every positional write form on stdout/stderr must fire STDIO-1.
    const red_cases = [_][]const u8{
        "const std = @import(\"std\");\npub fn f(io: std.Io, buf: []u8) void { _ = std.Io.File.stdout().writer(io, buf); }\n",
        "const std = @import(\"std\");\npub fn f(io: std.Io, buf: []u8) void { _ = std.Io.File.stderr().writer(io, buf); }\n",
        "const std = @import(\"std\");\npub fn f(io: std.Io) !void { try std.Io.File.stdout().writePositionalAll(io, \"hi\", 0); }\n",
        "const std = @import(\"std\");\npub fn f(io: std.Io) !void { _ = try std.Io.File.stderr().writePositional(io, &.{\"hi\"}, 0); }\n",
        "const std = @import(\"std\");\npub fn f(io: std.Io, buf: []u8) void { const out = std.Io.File.stdout(); _ = out.writer(io, buf); }\n",
        "const std = @import(\"std\");\npub fn f(io: std.Io, buf: []u8) void { const e1 = std.Io.File.stderr(); const e2 = e1; _ = e2.writer(io, buf); }\n",
        "const std = @import(\"std\");\npub fn f(io: std.Io, buf: []u8) void { _ = (std.Io.File.stderr()).writer(io, buf); }\n",
        "const std = @import(\"std\");\npub fn f() void { _ = @field(std.Io.File.stdout(), \"writer\"); }\n",
        "const std = @import(\"std\");\ntest \"t\" { var buf: [8]u8 = undefined; _ = std.Io.File.stderr().writer(undefined, &buf); }\n",
    };
    for (red_cases) |src| {
        try expectCleanParse(a, src);
        var rep = try zc.checkSource(a, "packages/quickserve/src/fixture.zig", src, &single, NO_ALLOW);
        defer rep.deinit(a);
        try std.testing.expectEqual(@as(usize, 1), rep.findings.items.len);
        try std.testing.expectEqualStrings("STDIO-1", rep.findings.items[0].row_id);
    }

    // Green cases: writerStreaming, writeStreamingAll, network stream.writer, and shadowed locals.
    const green_cases = [_][]const u8{
        "const std = @import(\"std\");\npub fn f(io: std.Io, buf: []u8) void { _ = std.Io.File.stdout().writerStreaming(io, buf); }\n",
        "const std = @import(\"std\");\npub fn f(io: std.Io, buf: []u8) void { _ = std.Io.File.stderr().writerStreaming(io, buf); }\n",
        "const std = @import(\"std\");\npub fn f(io: std.Io) !void { try std.Io.File.stdout().writeStreamingAll(io, \"ok\"); }\n",
        "const std = @import(\"std\");\npub fn f(io: std.Io, stream: anytype, buf: []u8) void { _ = stream.writer(io, buf); }\n",
        "const std = @import(\"std\");\npub fn f(io: std.Io, other: anytype, buf: []u8) void {\n    const out = std.Io.File.stdout();\n    _ = out.writeStreamingAll(io, \"a\") catch {};\n    {\n        const out2 = other;\n        _ = out2.writer(io, buf);\n    }\n}\n",
        "const std = @import(\"std\");\npub fn f(io: std.Io, other: anytype, buf: []u8) void {\n    const out = std.Io.File.stdout();\n    _ = out;\n    const S = struct { fn g(out: anytype, io2: std.Io, b2: []u8) void { _ = out.writer(io2, b2); } };\n    S.g(other, io, buf);\n}\n",
    };
    for (green_cases) |src| {
        try expectCleanParse(a, src);
        var rep = try zc.checkSource(a, "packages/quickserve/src/fixture.zig", src, &single, NO_ALLOW);
        defer rep.deinit(a);
        try std.testing.expectEqual(@as(usize, 0), rep.findings.items.len);
    }
}
