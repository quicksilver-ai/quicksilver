// SPDX-License-Identifier: Apache-2.0
//! Row family `a4a` (A4A-7, A4A-8) and its tests.

const root = @import("../root.zig");
const Row = root.Row;

pub const rows = [_]Row{
    .{
        .id = "A4A-7",
        .added_by = "area4-slice-a",
        .scope = &.{"src/mlx_compat/mlx.zig"},
        .owners = &.{
            .{ .path = "src/mlx_compat/mlx.zig", .decl = "ActiveStream.initInPlace" },
            .{ .path = "src/mlx_compat/mlx.zig", .decl = "ActiveStream.nextEpoch" },
            .{ .path = "src/mlx_compat/mlx.zig", .decl = "ActiveStream.setOpenSlotLocked" },
            .{ .path = "src/mlx_compat/mlx.zig", .decl = "ActiveStream.clearOpenSlotLocked" },
            .{ .path = "src/mlx_compat/mlx.zig", .decl = "ActiveStream.currentOpenEpochFast" },
            .{ .path = "src/mlx_compat/mlx.zig", .decl = "ActiveStream.advanceCompletedEpoch" },
            .{ .path = "src/mlx_compat/mlx.zig", .decl = "ActiveStream.completedEpochFast" },
            .{ .path = "src/mlx_compat/mlx.zig", .decl = "ActiveStream.effectiveCompletedEpoch" },
            .{ .path = "src/mlx_compat/mlx.zig", .decl = "ActiveStream.signalEventCpuOwner" },
            .{ .path = "src/mlx_compat/mlx.zig", .decl = "ActiveStream.encodeSignalEventOwner" },
            .{ .path = "src/mlx_compat/mlx.zig", .decl = "ActiveStream.openEagerLocked" },
            .{ .path = "src/mlx_compat/mlx.zig", .decl = "ActiveStream.openExternalLocked" },
            .{ .path = "src/mlx_compat/mlx.zig", .decl = "ActiveStream.replaceExternalLocked" },
        },
        .allow = &.{
            .{
                .site = .{ .path = "src/mlx_compat/mlx.zig", .decl = "ActiveStream" },
                .name = "open_epoch",
                .count = 1,
                .reason = "ActiveStream struct field declaration for single atomic open_epoch",
                .remover = "none: ActiveStream owner field declaration",
            },
            .{
                .site = .{ .path = "src/mlx_compat/mlx.zig", .decl = "ActiveStream" },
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
    .{
        .id = "A4A-8",
        .added_by = "area4-slice-a",
        .scope = &.{"src/mlx_compat/mlx.zig"},
        .owners = &.{
            .{ .path = "src/mlx_compat/mlx.zig", .decl = "ActiveStream" },
            .{ .path = "src/mlx_compat/mlx.zig", .decl = "OpenHolder" },
            .{ .path = "src/mlx_compat/mlx.zig", .decl = "HandlerCtx" },
            .{ .path = "src/mlx_compat/mlx.zig", .decl = "InflightCb" },
            .{ .path = "src/mlx_compat/mlx.zig", .decl = "slice_a_test" },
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
