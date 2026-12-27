// SPDX-License-Identifier: Apache-2.0
//! Row family `codec` (CODEC-1) and its tests.

const root = @import("../root.zig");
const Row = root.Row;

pub const rows = [_]Row{
    .{
        .id = "CODEC-1",
        .added_by = "device-codec-pr0",
        .scope = &.{ "src/", "packages/", "tools/zigcheck/", "tests/abi_facts_tests.zig" },
        .owners = &.{
            .{ .path = "packages/quickmlx/src/mlx.zig" },
            .{ .path = "packages/quickformats/src/codecs/ocp_mx.zig" },
            .{ .path = "packages/quickformats/src/codecs/float_fp8.zig" },
            .{ .path = "packages/quickformats/src/codecs/common.zig" },
        },
        .include_tests = true,
        .rule = .{
            .names_only_in_owners = .{
                .fn_decls_only = true,
                .names = &.{
                    .{ .exact = "floatToSortKey" },
                    .{ .exact = "encodeE2M1" },
                    .{ .exact = "encodeFp8E4M3" },
                    .{ .exact = "decodeE8M0" },
                    .{ .exact = "chooseE8M0" },
                    .{ .exact = "ftzF32" },
                    .{ .exact = "f32ToBf16" },
                },
            },
        },
    },
};

test "CODEC-1: fn_decls_only confines CPU codec twin declarations to their owners while allowing callers and re-exports" {
    const std = @import("std");
    const zc = @import("../root.zig");
    const th = @import("../tests.zig");
    const NO_ALLOW = th.NO_ALLOW;
    const hasFindingId = th.hasFindingId;
    const findLiveRow = th.findLiveRow;
    const a = std.testing.allocator;
    const codec1 = findLiveRow("CODEC-1") orelse return error.MissingRow;
    const single = [_]zc.Row{codec1};

    // Duplicate `fn` outside owner is rejected.
    var r_bad = try zc.checkSource(
        a,
        "packages/groups/ops/src/ops.zig",
        "fn encodeE2M1(v: f32) u4 { _ = v; return 0; }\n",
        &single,
        NO_ALLOW,
    );
    defer r_bad.deinit(a);
    try std.testing.expect(hasFindingId(&r_bad, "CODEC-1"));

    // Calling or re-exporting from a non-owner is allowed.
    var r_call = try zc.checkSource(
        a,
        "packages/groups/ops/src/ops.zig",
        "pub const f32ToBf16 = @import(\"quickformats\").f32ToBf16;\n" ++
            "pub fn ok(x: f32) u16 { return f32ToBf16(x); }\n",
        &single,
        NO_ALLOW,
    );
    defer r_call.deinit(a);
    try std.testing.expect(!hasFindingId(&r_call, "CODEC-1"));

    // Defining inside the owner file is allowed.
    var r_own = try zc.checkSource(
        a,
        "packages/quickformats/src/codecs/common.zig",
        "pub inline fn ftzF32(v: f32) f32 { return v; }\n",
        &single,
        NO_ALLOW,
    );
    defer r_own.deinit(a);
    try std.testing.expect(!hasFindingId(&r_own, "CODEC-1"));
}
