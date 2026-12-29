// SPDX-License-Identifier: Apache-2.0
//! Row family `a4a` (A4A-7, A4A-8) and its tests.

const root = @import("../root.zig");
const Row = root.Row;

pub const rows = [_]Row{
    .{
        .id = "A4A-7",
        .added_by = "area4-slice-a",
        .scope = &.{"packages/quickmlx/"},
        .owners = &.{
            .{ .path = "packages/quickmlx/src/mlx.zig", .decl = "ActiveStream.initInPlace" },
            .{ .path = "packages/quickmlx/src/mlx.zig", .decl = "ActiveStream.nextEpoch" },
            .{ .path = "packages/quickmlx/src/mlx.zig", .decl = "ActiveStream.setOpenSlotLocked" },
            .{ .path = "packages/quickmlx/src/mlx.zig", .decl = "ActiveStream.clearOpenSlotLocked" },
            .{ .path = "packages/quickmlx/src/mlx.zig", .decl = "ActiveStream.currentOpenEpochFast" },
            .{ .path = "packages/quickmlx/src/mlx.zig", .decl = "ActiveStream.advanceCompletedEpoch" },
            .{ .path = "packages/quickmlx/src/mlx.zig", .decl = "ActiveStream.completedEpochFast" },
            .{ .path = "packages/quickmlx/src/mlx.zig", .decl = "ActiveStream.effectiveCompletedEpoch" },
            .{ .path = "packages/quickmlx/src/mlx.zig", .decl = "ActiveStream.signalEventCpuOwner" },
            .{ .path = "packages/quickmlx/src/mlx.zig", .decl = "ActiveStream.encodeSignalEventOwner" },
            .{ .path = "packages/quickmlx/src/mlx.zig", .decl = "ActiveStream.openEagerLocked" },
            .{ .path = "packages/quickmlx/src/mlx.zig", .decl = "ActiveStream.openExternalLocked" },
            .{ .path = "packages/quickmlx/src/mlx.zig", .decl = "ActiveStream.replaceExternalLocked" },
        },
        .allow = &.{
            .{
                .site = .{ .path = "packages/quickmlx/src/mlx.zig", .decl = "ActiveStream" },
                .name = "open_epoch",
                .count = 1,
                .reason = "ActiveStream struct field declaration for single atomic open_epoch",
                .remover = "none: ActiveStream owner field declaration",
            },
            .{
                .site = .{ .path = "packages/quickmlx/src/mlx.zig", .decl = "ActiveStream" },
                .name = "completed_epoch",
                .count = 1,
                .reason = "ActiveStream struct field declaration for single atomic completed_epoch",
                .remover = "none: ActiveStream owner field declaration",
            },
        },
        .include_tests = false,
        .lint = true,
        .rule = .{
            .names_only_in_owners = .{
                .names = &.{
                    .{ .exact = "nextEpoch" },
                    .{ .exact = "completed_epoch" },
                    .{ .exact = "open_epoch" },
                    .{ .exact = "signalCpu" },
                    .{ .exact = "signalSharedEvent" },
                },
            },
        },
    },
    // Only mlx.zig: `open` is a normal name elsewhere. A4A-7 covers the whole package.
    .{
        .id = "A4A-8",
        .added_by = "area4-slice-a",
        .scope = &.{"packages/quickmlx/src/mlx.zig"},
        .owners = &.{
            .{ .path = "packages/quickmlx/src/mlx.zig", .decl = "ActiveStream" },
            .{ .path = "packages/quickmlx/src/mlx.zig", .decl = "OpenHolder" },
            .{ .path = "packages/quickmlx/src/mlx.zig", .decl = "HandlerCtx" },
            .{ .path = "packages/quickmlx/src/mlx.zig", .decl = "InflightCb" },
            .{ .path = "packages/quickmlx/src/mlx.zig", .decl = "slice_a_test" },
        },
        .include_tests = false,
        .lint = true,
        .rule = .{
            .names_only_in_owners = .{
                .names = &.{
                    .{ .exact = "epoch" },
                    .{ .exact = "open" },
                },
            },
        },
    },
};
