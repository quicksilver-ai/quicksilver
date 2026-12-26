// SPDX-License-Identifier: Apache-2.0
//! Row family `tp` (TP-1) and its tests.

const root = @import("../root.zig");
const Row = root.Row;

pub const rows = [_]Row{
    .{
        .id = "TP-1",
        .added_by = "#681",
        .scope = &.{ "src/", "packages/", "tools/zigcheck/", "tests/abi_facts_tests.zig" },
        .owners = &.{
            .{ .path = "src/backend/metal.zig" },
        },
        .include_tests = true,
        .rule = .{
            .names_only_in_owners = .{
                .names = &.{
                    .{ .exact = "has_test_probes" },
                    .{ .exact = "has_is_precompiled" },
                },
            },
        },
    },
};
