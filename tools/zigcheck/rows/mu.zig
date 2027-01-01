// SPDX-License-Identifier: Apache-2.0
//! Row family `mu` (MU-1, MU-3) and its tests.

const metal_units = @import("metal_units");
const root = @import("../root.zig");
const Row = root.Row;

pub const rows = [_]Row{
    .{
        .id = "MU-1",
        .added_by = "kg-precompile-b2",
        .scope = &.{""},
        .owners = &.{
            .{ .path = "packages/quickgroup-catalog/src/metal_units.zig" },
            // Each kernel package embeds its own sources here, and two build files the two shared headers.
            .{ .path = "packages/quickgroup-common/build.zig" },
            .{ .path = "packages/qs_nonfinite/build.zig" },
            .{ .path = "packages/quickgroup-common/header.zig" },
            .{ .path = "packages/quickgroup-common/smoke_msl.zig" },
            .{ .path = "packages/quickgroup-formats/msl.zig" },
            .{ .path = "packages/quickgroup-fusion/msl.zig" },
            .{ .path = "packages/quickgroup-llm/root.zig" },
            .{ .path = "packages/quickgroup-nax/root.zig" },
            .{ .path = "packages/quickgroup-nax-bf16/src/root.zig" },
            .{ .path = "packages/quickgroup-nax-int8/src/root.zig" },
            .{ .path = "packages/quickgroup-ops/root.zig" },
            .{ .path = "packages/mlx_stock_metal/root.zig" },
        },
        .allow = &.{},
        .rule = .{ .no_embed_suffixes = &metal_units.METAL_SOURCE_SUFFIXES },
    },
    .{
        .id = "MU-3",
        .added_by = "1644-pr2",
        .scope = &.{""},
        .owners = &.{
            .{ .path = "packages/quickgroup-catalog/src/precompiled_catalog.zig" },
            .{ .path = "packages/quicksilver-core/device.zig" },
        },
        .allow = &.{
            .{
                .site = .{ .path = "packages/quicksilver-core/tests.zig", .decl = "test:PipelineCache: getOrCompileBundleFc isolates distinct model constants and fails red without fc in cache key" },
                .name = "getOrCompileBundleFc",
                .count = 4,
                .reason = "PipelineCache unit test on mock backend exercising getOrCompileBundleFc directly",
                .remover = "none: PipelineCache self-test",
            },
            .{
                .site = .{ .path = "packages/quicksilver-core/tests.zig", .decl = "test:PipelineCache: getOrCompileBundleFc isolates distinct model constants and fails red without fc in cache key" },
                .name = "getOrCompileBundle",
                .count = 1,
                .reason = "PipelineCache unit test on mock backend exercising getOrCompileBundle directly",
                .remover = "none: PipelineCache self-test",
            },
            .{
                .site = .{ .path = "packages/quicksilver-core/tests.zig", .decl = "test:PipelineCache single-flight: stampede, distinct keys, failure wakeup, fg-on-bg QoS boost, and error-path OOM.BgCtx.run" },
                .name = "getOrCompileStaticFcBackground",
                .count = 1,
                .reason = "PipelineCache single-flight unit test on mock backend",
                .remover = "none: PipelineCache self-test",
            },
            .{
                .site = .{ .path = "packages/quicksilver-core/tests.zig", .decl = "test:PipelineCache single-flight: stampede, distinct keys, failure wakeup, fg-on-bg QoS boost, and error-path OOM.FgCtx.run" },
                .name = "getOrCompileStaticFc",
                .count = 1,
                .reason = "PipelineCache single-flight unit test on mock backend",
                .remover = "none: PipelineCache self-test",
            },
            .{
                .site = .{ .path = "packages/quickgroup-ops/test/gpu/device_nax.zig", .decl = "test:gpu: fresh-process first plain PipelineCache.getOrCompileBundle hits AOT with zero runtime compiles (#1644)" },
                .name = "getOrCompileBundle",
                .count = 1,
                .reason = "red-first regression test verifying Device.init registers AOT before any precompiled_catalog call (#1644)",
                .remover = "none: #1644 order-independence regression test",
            },
        },
        .include_tests = true,
        .rule = .{ .names_only_in_owners = .{
            .names = &.{},
            .method_calls = &.{
                "getOrCompileStatic",
                "getOrCompileStaticFc",
                "getOrCompileStaticFcBackground",
                "getOrCompileBundle",
                "getOrCompileBundleFc",
                "getOrCompileBundleFcBackground",
            },
        } },
    },
    .{
        .id = "MU-4",
        .added_by = "1644-pr12",
        .scope = &.{""},
        .except = &.{
            .{ .path = "packages/quicksilver-core/build.zig", .names = &.{"aot_hook_impl"}, .reason = "it wires the module; everybody else calls setKernelCatalog" },
            .{ .path = "tools/package_deps_check.zig", .names = &.{"aot_hook_impl"}, .reason = "A5 lets packages/quicksilver-core/aot_hook.zig import it (CORE_HOOKS)" },
        },
        .owners = &.{
            .{ .path = "packages/quicksilver-core/aot_hook.zig" },
            .{ .path = "tools/zigcheck/rows/mu.zig" },
        },
        .allow = &.{
            .{
                .site = .{ .path = "packages/quickgroup-catalog/src/root.zig", .decl = "precompiled_catalog" },
                .name = "precompiled_catalog.zig",
                .count = 1,
                .reason = "quickgroup_catalog package root re-export of precompiled_catalog.zig (#1644 PR 12)",
                .remover = "none: package root re-export",
            },
        },
        .include_tests = true,
        .rule = .{ .strings_match_only_in_owners = .{
            .exact = &.{"aot_hook_impl"},
            .suffixes = &.{"precompiled_catalog.zig"},
        } },
    },
    .{
        // Only the backends: the rest of `packages/quicksilver-core/` reaches the catalog through `packages/quicksilver-core/aot_hook.zig` (MU-4).
        .id = "MU-5",
        .added_by = "1644-pr2",
        .scope = &.{"packages/quicksilver-core/backend/"},
        .owners = &.{},
        .allow = &.{},
        .include_tests = true,
        .rule = .{ .strings_match_only_in_owners = .{
            .exact = &.{ "metal_units", "precompiled_metallibs", "precompiled_catalog", "quickgroup_catalog", "aot_hook_impl" },
            .suffixes = &.{ "precompiled_catalog.zig", "metal_units.zig" },
        } },
    },
};

test "live row MU-3: rejects direct static/bundle PipelineCache calls outside precompiled_catalog and device" {
    const std = @import("std");
    const zc = @import("../root.zig");
    const th = @import("../tests.zig");
    const NO_ALLOW = th.NO_ALLOW;
    const expectSingleFinding = th.expectSingleFinding;
    const findLiveRow = th.findLiveRow;
    const a = std.testing.allocator;
    var mu3 = findLiveRow("MU-3") orelse return error.MissingMu3Row;
    mu3.allow = &.{};
    const single = [_]zc.Row{mu3};

    var st = try zc.rules.RunState.init(a, &single, NO_ALLOW);
    defer st.deinit(a);
    var r: zc.Report = .{};
    defer r.deinit(a);

    // Owners pass.
    try zc.rules.checkBytes(
        a,
        "packages/quickgroup-catalog/src/precompiled_catalog.zig",
        "fn ok(c: anytype, d: anytype, s: []const u8) !void { _ = try c.getOrCompileStaticFc(d, .msl, s, \"k\", .precise, &.none); }\n",
        &single,
        NO_ALLOW,
        &st,
        &r,
    );
    try zc.rules.checkBytes(
        a,
        "packages/quicksilver-core/device.zig",
        "fn ok(c: anytype, d: anytype, b: anytype) !void { _ = try c.getOrCompileBundle(d, b); }\n",
        &single,
        NO_ALLOW,
        &st,
        &r,
    );
    // Callers using precompiled_catalog pass.
    try zc.rules.checkBytes(
        a,
        "packages/quickgroup-ops-host/src/ops.zig",
        "fn ok(c: anytype, d: anytype, b: anytype) !void { _ = try precompiled_catalog.compileUnitBundle(c, d, b); }\n",
        &single,
        NO_ALLOW,
        &st,
        &r,
    );
    // Red-first: source passed via struct field `key.source` to `getOrCompileStatic` outside owner fails MU-3.
    try zc.rules.checkBytes(
        a,
        "packages/quickmlx/src/stock_fused_qmm.zig",
        "fn bad(ctx: anytype, key: anytype) !void { _ = try ctx.pipelines.getOrCompileStatic(ctx.dev, .msl, key.source, key.name, key.math_mode); }\n",
        &single,
        NO_ALLOW,
        &st,
        &r,
    );
    try st.finalize(a, &single, NO_ALLOW, &r);
    try expectSingleFinding(&r, "MU-3", 1, 66, "bad");
}

test "live rows MU-4 and MU-5: pin aot_hook_impl to packages/quicksilver-core/aot_hook.zig and forbid catalog/hook imports in packages/quicksilver-core/backend/" {
    const std = @import("std");
    const zc = @import("../root.zig");
    const th = @import("../tests.zig");
    const NO_ALLOW = th.NO_ALLOW;
    const expectSingleFinding = th.expectSingleFinding;
    const findLiveRow = th.findLiveRow;
    const a = std.testing.allocator;

    var mu4 = findLiveRow("MU-4") orelse return error.MissingMu4Row;
    mu4.owners = &.{.{ .path = "packages/quicksilver-core/aot_hook.zig" }};
    mu4.allow = &.{};
    const mu5 = findLiveRow("MU-5") orelse return error.MissingMu5Row;

    {
        const single = [_]zc.Row{mu4};
        var st = try zc.rules.RunState.init(a, &single, NO_ALLOW);
        defer st.deinit(a);
        var r: zc.Report = .{};
        defer r.deinit(a);
        try zc.rules.checkBytes(a, "packages/quicksilver-core/aot_hook.zig", "const impl = @import(\"aot_hook_impl\");\n", &single, NO_ALLOW, &st, &r);
        try zc.rules.checkBytes(a, "packages/quicksilver-core/device.zig", "const impl = @import(\"aot_hook_impl\");\n", &single, NO_ALLOW, &st, &r);
        try st.finalize(a, &single, NO_ALLOW, &r);
        try expectSingleFinding(&r, "MU-4", 1, 22, "impl");
    }

    {
        const single = [_]zc.Row{mu4};
        var st = try zc.rules.RunState.init(a, &single, NO_ALLOW);
        defer st.deinit(a);
        var r: zc.Report = .{};
        defer r.deinit(a);
        try zc.rules.checkBytes(a, "packages/quicksilver-core/aot_hook.zig", "const impl = @import(\"aot_hook_impl\");\n", &single, NO_ALLOW, &st, &r);
        try zc.rules.checkBytes(a, "packages/quickgroup-catalog/src/compiled_kernels.zig", "const pc = @import(\"precompiled_catalog.zig\");\n", &single, NO_ALLOW, &st, &r);
        try st.finalize(a, &single, NO_ALLOW, &r);
        try expectSingleFinding(&r, "MU-4", 1, 20, "pc");
    }

    {
        const single = [_]zc.Row{mu5};
        var st = try zc.rules.RunState.init(a, &single, NO_ALLOW);
        defer st.deinit(a);
        var r: zc.Report = .{};
        defer r.deinit(a);
        try zc.rules.checkBytes(a, "packages/quicksilver-core/backend/metal.zig", "const mu = @import(\"metal_units\");\n", &single, NO_ALLOW, &st, &r);
        try st.finalize(a, &single, NO_ALLOW, &r);
        try expectSingleFinding(&r, "MU-5", 1, 20, "mu");
    }

    {
        const single = [_]zc.Row{mu5};
        var st = try zc.rules.RunState.init(a, &single, NO_ALLOW);
        defer st.deinit(a);
        var r: zc.Report = .{};
        defer r.deinit(a);
        try zc.rules.checkBytes(a, "packages/quicksilver-core/backend/metal.zig", "const ah = @import(\"aot_hook_impl\");\n", &single, NO_ALLOW, &st, &r);
        try st.finalize(a, &single, NO_ALLOW, &r);
        try expectSingleFinding(&r, "MU-5", 1, 20, "ah");
    }
}

test "live row MU-1: rejects Metal/kernel source embeds in packages/quicksilver-core/ while allowing non-Metal .tsv/.cu embeds" {
    const std = @import("std");
    const zc = @import("../root.zig");
    const th = @import("../tests.zig");
    const NO_ALLOW = th.NO_ALLOW;
    const expectSingleFinding = th.expectSingleFinding;
    const findLiveRow = th.findLiveRow;
    const a = std.testing.allocator;
    var mu1 = findLiveRow("MU-1") orelse return error.MissingMu1Row;
    mu1.allow = &.{};
    mu1.owners = &.{.{ .path = "packages/quickgroup-catalog/src/metal_units.zig" }};
    const single = [_]zc.Row{mu1};

    var st = try zc.rules.RunState.init(a, &single, NO_ALLOW);
    defer st.deinit(a);
    var r: zc.Report = .{};
    defer r.deinit(a);

    // Owner (`packages/quickgroup-catalog/src/metal_units.zig`) passes for `.metal`.
    try zc.rules.checkBytes(
        a,
        "packages/quickgroup-catalog/src/metal_units.zig",
        "pub const OK = @" ++ "embedFile(\"unit.metal\");\n",
        &single,
        NO_ALLOW,
        &st,
        &r,
    );
    // Non-Metal data (`.tsv`) and CUDA (`.cu`) pass outside `metal_units.zig`.
    try zc.rules.checkBytes(
        a,
        "packages/quickmlx/src/dtype_rules.zig",
        "const table = @" ++ "embedFile(\"dtype_rules.tsv\");\n",
        &single,
        NO_ALLOW,
        &st,
        &r,
    );
    try zc.rules.checkBytes(
        a,
        "packages/quickgroup-ops-host/src/ops.zig",
        "pub const CUDA_SRC = @" ++ "embedFile(\"rmsnorm.cu\");\n",
        &single,
        NO_ALLOW,
        &st,
        &r,
    );
    // Metal source (`.metal`) outside `metal_units.zig` fails `MU-1`.
    try zc.rules.checkBytes(
        a,
        "packages/quickgroup-ops-host/src/ops.zig",
        "pub const BAD = @" ++ "embedFile(\"rogue.metal\");\n",
        &single,
        NO_ALLOW,
        &st,
        &r,
    );
    try st.finalize(a, &single, NO_ALLOW, &r);
    try expectSingleFinding(&r, "MU-1", 1, 17, "BAD");
}
