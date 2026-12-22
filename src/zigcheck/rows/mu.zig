// SPDX-License-Identifier: Apache-2.0
//! Row family `mu` (MU-1) and its tests.

const metal_units = @import("metal_units");
const root = @import("../root.zig");
const Row = root.Row;

pub const rows = [_]Row{
    .{
        .id = "MU-1",
        .added_by = "kg-precompile-b2",
        .scope = &.{"src/"},
        .owners = &.{
            .{ .path = "src/metal_units.zig" },
        },
        .allow = &.{
            .{
                .site = .{ .path = "src/custom_kernel.zig", .decl = "PRELUDE_MSL" },
                .name = "@" ++ "embedFile",
                .count = 1,
                .reason = "N01 custom-kernel user-template prelude header (JIT by design)",
                .remover = "none: N01 custom-kernel prelude",
            },
        },
        .rule = .{ .no_embed_suffixes = &metal_units.METAL_SOURCE_SUFFIXES },
    },
};

test "live row MU-1: rejects Metal/kernel source embeds in src/ while allowing non-Metal .tsv/.cu embeds" {
    const std = @import("std");
    const zc = @import("../root.zig");
    const th = @import("../tests.zig");
    const NO_ALLOW = th.NO_ALLOW;
    const expectSingleFinding = th.expectSingleFinding;
    const findLiveRow = th.findLiveRow;
    const a = std.testing.allocator;
    var mu1 = findLiveRow("MU-1") orelse return error.MissingMu1Row;
    mu1.allow = &.{};
    const single = [_]zc.Row{mu1};

    var st = try zc.rules.RunState.init(a, &single, NO_ALLOW);
    defer st.deinit(a);
    var r: zc.Report = .{};
    defer r.deinit(a);

    // Owner (`src/metal_units.zig`) passes for `.metal`.
    try zc.rules.checkBytes(
        a,
        "src/metal_units.zig",
        "pub const OK = @" ++ "embedFile(\"unit.metal\");\n",
        &single,
        NO_ALLOW,
        &st,
        &r,
    );
    // Non-Metal data (`.tsv`) and CUDA (`.cu`) pass outside `metal_units.zig`.
    try zc.rules.checkBytes(
        a,
        "src/mlx_compat/dtype_rules.zig",
        "const table = @" ++ "embedFile(\"dtype_rules.tsv\");\n",
        &single,
        NO_ALLOW,
        &st,
        &r,
    );
    try zc.rules.checkBytes(
        a,
        "src/ops.zig",
        "pub const CUDA_SRC = @" ++ "embedFile(\"cuda/rmsnorm.cu\");\n",
        &single,
        NO_ALLOW,
        &st,
        &r,
    );
    // Metal source (`.metal`) outside `metal_units.zig` fails `MU-1`.
    try zc.rules.checkBytes(
        a,
        "src/ops.zig",
        "pub const BAD = @" ++ "embedFile(\"rogue.metal\");\n",
        &single,
        NO_ALLOW,
        &st,
        &r,
    );
    try st.finalize(a, &single, NO_ALLOW, &r);
    try expectSingleFinding(&r, "MU-1", 1, 17, "BAD");
}
