// SPDX-License-Identifier: Apache-2.0
//! Row family `qe` (QE-1a, QE-1b: quickengine append-only ModelRegistry lifecycle guards, #339 Test 5) and its tests.

const root = @import("../root.zig");
const Row = root.Row;

pub const rows = [_]Row{
    .{
        // #339 Test 5: `quickengine` uses an append-only copy-on-register `ModelRegistry` with no
        // removal, reset hooks, or library unloading in production code.
        .id = "QE-1a",
        .added_by = "issue-339-test5",
        .scope = &.{"packages/quickengine/src/"},
        .owners = &.{},
        .allow = &.{},
        .include_tests = false,
        .rule = .{
            .names_only_in_owners = .{
                .names = &.{
                    .{ .exact = "unregister" },
                    .{ .exact = "clear" },
                    .{ .exact = "dlclose" },
                    .{ .exact = "qs_engine_unregister_model" },
                    .{ .suffix = "ForTest" },
                },
            },
        },
    },
    .{
        // #339 Test 5: `ModelRegistry` slot storage (`slots`, `name_bufs`, `version_bufs`) may be
        // accessed only inside `ModelRegistry` in `packages/quickengine/src/model_vtable.zig`.
        .id = "QE-1b",
        .added_by = "issue-339-test5",
        .scope = &.{"packages/quickengine/src/"},
        .owners = &.{
            .{ .path = "packages/quickengine/src/model_vtable.zig", .decl = "ModelRegistry" },
        },
        .allow = &.{},
        .include_tests = false,
        .rule = .{
            .names_only_in_owners = .{
                .names = &.{
                    .{ .exact = "slots" },
                    .{ .exact = "name_bufs" },
                    .{ .exact = "version_bufs" },
                },
            },
        },
    },
};

test "live rows QE-1a and QE-1b (#339 Test 5): quickengine ModelRegistry append-only and storage guards" {
    const std = @import("std");
    const zc = @import("../root.zig");
    const th = @import("../tests.zig");
    const NO_ALLOW = th.NO_ALLOW;
    const expectCleanParse = th.expectCleanParse;
    const hasFindingId = th.hasFindingId;
    const findLiveRow = th.findLiveRow;
    const a = std.testing.allocator;

    const qe1a = findLiveRow("QE-1a") orelse return error.MissingQe1aRow;
    const qe1b = findLiveRow("QE-1b") orelse return error.MissingQe1bRow;
    const rows_a = [_]zc.Row{qe1a};
    const rows_b = [_]zc.Row{qe1b};

    const bad_a = [_]struct { path: []const u8, src: []const u8 }{
        .{ .path = "packages/quickengine/src/model_vtable.zig", .src = "pub fn unregister() void {}\n" },
        .{ .path = "packages/quickengine/src/model_vtable.zig", .src = "pub fn clear() void {}\n" },
        .{ .path = "packages/quickengine/src/root.zig", .src = "pub export fn qs_engine_unregister_model() callconv(.c) c_int { return 0; }\n" },
        .{ .path = "packages/quickengine/src/runtime.zig", .src = "extern \"c\" fn dlclose(*anyopaque) c_int;\npub fn f(p: *anyopaque) c_int { return dlclose(p); }\n" },
        .{ .path = "packages/quickengine/src/model_vtable.zig", .src = "pub fn resetRegistryForTest() void {}\n" },
    };
    for (bad_a) |c| {
        try expectCleanParse(a, c.src);
        var rep = try zc.checkSource(a, c.path, c.src, &rows_a, NO_ALLOW);
        defer rep.deinit(a);
        try std.testing.expect(hasFindingId(&rep, "QE-1a"));
    }

    // Test blocks remain exempt for `QE-1a` (`include_tests = false`), and `clearLaneProgress`
    // does not collide with exact `clear`.
    const ok_a =
        \\pub fn clearLaneProgress() void {}
        \\test "helper" { const clear: usize = 0; _ = clear; }
        \\
    ;
    try expectCleanParse(a, ok_a);
    {
        var rep = try zc.checkSource(a, "packages/quickengine/src/runtime.zig", ok_a, &rows_a, NO_ALLOW);
        defer rep.deinit(a);
        try std.testing.expectEqual(@as(usize, 0), rep.findings.items.len);
    }

    // QE-1b: direct slot/buffer access outside `ModelRegistry` fails closed; inside `ModelRegistry` passes.
    const bad_b = [_]struct { path: []const u8, src: []const u8 }{
        .{ .path = "packages/quickengine/src/root.zig", .src = "pub fn f(r: anytype) void { _ = r.slots; }\n" },
        .{ .path = "packages/quickengine/src/runtime.zig", .src = "pub fn f(r: anytype) void { _ = r.name_bufs; }\n" },
        .{ .path = "packages/quickengine/src/model_vtable.zig", .src = "pub fn leak(r: anytype) void { _ = r.version_bufs; }\n" },
    };
    for (bad_b) |c| {
        try expectCleanParse(a, c.src);
        var rep = try zc.checkSource(a, c.path, c.src, &rows_b, NO_ALLOW);
        defer rep.deinit(a);
        try std.testing.expect(hasFindingId(&rep, "QE-1b"));
    }

    const ok_b =
        \\pub const ModelRegistry = struct {
        \\    slots: [1]u8 = .{0},
        \\    name_bufs: [1]u8 = .{0},
        \\    version_bufs: [1]u8 = .{0},
        \\    pub fn touch(self: *ModelRegistry) u8 { return self.slots[0] + self.name_bufs[0] + self.version_bufs[0]; }
        \\};
        \\
    ;
    try expectCleanParse(a, ok_b);
    {
        var rep = try zc.checkSource(a, "packages/quickengine/src/model_vtable.zig", ok_b, &rows_b, NO_ALLOW);
        defer rep.deinit(a);
        try std.testing.expectEqual(@as(usize, 0), rep.findings.items.len);
    }
}
