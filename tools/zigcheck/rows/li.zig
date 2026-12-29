// SPDX-License-Identifier: Apache-2.0
//! Row family `li` (LI-1, LI-2) and its tests: a lock entry's source identity
//! (`source_sha256`, `prepared_sha256`, `adapter`) comes only from `LockIdentity`,
//! so a lock never depends on which release archive a machine installed.

const root = @import("../root.zig");
const Row = root.Row;

const FETCHER = "packages/quickpack/src/fetcher.zig";

pub const rows = [_]Row{
    .{
        .id = "LI-1",
        .added_by = "lock-identity",
        .scope = &.{"packages/quickpack/"},
        .owners = &.{.{ .path = FETCHER, .decl = "LockIdentity" }},
        .include_tests = false,
        .rule = .{ .names_only_in_owners = .{
            .names = &.{
                .{ .exact = "id_source" },
                .{ .exact = "id_prepared" },
                .{ .exact = "id_adapter" },
            },
        } },
    },
    // One file: the rule names a function of it, and fails if that function is gone.
    .{
        .id = "LI-2",
        .added_by = "lock-identity",
        .scope = &.{FETCHER},
        .include_tests = false,
        .rule = .{ .forbid_names_in_decls = .{
            .decls = &.{"installDepWithOptions"},
            .names = &.{
                // The only maker of a lock digest string.
                .{ .exact = "formatTreeDigestV2" },
                .{ .exact = "Pins" },
            },
        } },
    },
};

test "LI-1 and LI-2 keep the lock identity fields inside LockIdentity" {
    const std = @import("std");
    const zc = @import("../root.zig");
    const th = @import("../tests.zig");
    const NO_ALLOW = th.NO_ALLOW;
    const a = std.testing.allocator;

    const owner =
        \\const LockIdentity = struct { id_source: u8, id_prepared: u8, id_adapter: u8 };
        \\
    ;
    for ([_]struct { id: []const u8, bad: []const u8, col: u32 }{
        .{ .id = "LI-1", .bad = "fn installDepWithOptions() void { use(.{ .id_prepared = 1 }); }\n", .col = 43 },
        .{ .id = "LI-2", .bad = "fn installDepWithOptions() void { m.formatTreeDigestV2(); }\n", .col = 37 },
    }) |c| {
        const row = for (zc.table.rows) |r| {
            if (std.mem.eql(u8, r.id, c.id)) break r;
        } else unreachable;
        const test_rows = [_]zc.Row{row};
        var st = try zc.rules.RunState.init(a, &test_rows, NO_ALLOW);
        defer st.deinit(a);
        var r: zc.Report = .{};
        defer r.deinit(a);
        const text = try std.mem.concat(a, u8, &.{ owner, c.bad });
        defer a.free(text);
        try zc.rules.checkBytes(a, FETCHER, text, &test_rows, NO_ALLOW, &st, &r);
        try st.finalize(a, &test_rows, NO_ALLOW, &r);
        try th.expectSingleFinding(&r, c.id, 2, c.col, "installDepWithOptions");
    }
}
