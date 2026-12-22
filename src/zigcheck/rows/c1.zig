// SPDX-License-Identifier: Apache-2.0
//! Row family `c1` (C1) and its tests.

const root = @import("../root.zig");
const Row = root.Row;

pub const rows = [_]Row{
    .{
        .id = "C1",
        .added_by = "ZC1",
        .scope = &.{""},
        .include_tests = true,
        .rule = .{ .no_builtin = &.{"@" ++ "cImport"} },
    },
};
