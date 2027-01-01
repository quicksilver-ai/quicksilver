// SPDX-License-Identifier: Apache-2.0
//! Row family `ver` (VER-1) and its tests.

const root = @import("../root.zig");
const Row = root.Row;

pub const rows = [_]Row{
    .{
        .id = "VER-1",
        .added_by = "ZC1b",
        .scope = &.{""},
        .owners = &.{
            .{ .path = "packages/quicksilver-core/version.zig" },
            .{ .path = "packages/backends/quickcuda/src/version.zig" },
            .{ .path = "packages/backends/quickhip/src/version.zig" },
            .{ .path = "packages/backends/quickmetal/src/version.zig" },
            .{ .path = "packages/backends/quickrdna4/src/version.zig" },
            .{ .path = "packages/quickbatch/src/c_abi.zig" },
            .{ .path = "packages/quickdevice/src/version.zig" },
            .{ .path = "packages/quickdraft/src/c_abi.zig" },
            .{ .path = "packages/quickpack/src/version.zig" },
            .{ .path = "packages/quickquant/src/version.zig" },
        },
        .allow = &.{
            .{
                .site = .{ .path = "packages/quicksilver-core/c_abi.zig", .decl = "QUICKSILVER_VERSION_STRING" },
                .name = "QUICKSILVER_VERSION_STRING",
                .count = 1,
                .reason = "re-exports root version.VERSION as C ABI version string",
                .remover = "none: public C ABI re-export",
            },
            .{
                .site = .{ .path = "packages/quicksilver-core/c_abi.zig", .decl = "QUICKSILVER_VERSION_STRING" },
                .name = "VERSION",
                .count = 1,
                .reason = "reads root version.VERSION from single packages/quicksilver-core/version.zig owner",
                .remover = "none: consumer of packages/quicksilver-core/version.zig (ZC-STALE guards against literal copy)",
            },
            .{
                .site = .{ .path = "packages/quicksilver-core/c_abi.zig", .decl = "implVersionString" },
                .name = "QUICKSILVER_VERSION_STRING",
                .count = 1,
                .reason = "returns C ABI version string derived from packages/quicksilver-core/version.zig",
                .remover = "none: public C ABI getter",
            },
            .{
                .site = .{ .path = "packages/quickmlx/src/mlx.zig", .decl = "mlx_version" },
                .name = "VERSION",
                .count = 1,
                .reason = "reads root version.VERSION from single packages/quicksilver-core/version.zig owner",
                .remover = "none: consumer of packages/quicksilver-core/version.zig (ZC-STALE guards against literal copy)",
            },
            .{
                .site = .{ .path = "packages/backends/quickcuda/src/plugin.zig", .decl = "c_vtable" },
                .name = "VERSION",
                .count = 1,
                .reason = "reads package version.VERSION from single version.zig owner",
                .remover = "none: consumer of version.zig (ZC-STALE guards against literal copy)",
            },
            .{
                .site = .{ .path = "packages/backends/quickhip/src/plugin.zig", .decl = "c_vtable" },
                .name = "VERSION",
                .count = 1,
                .reason = "reads package version.VERSION from single version.zig owner",
                .remover = "none: consumer of version.zig (ZC-STALE guards against literal copy)",
            },
            .{
                .site = .{ .path = "packages/backends/quickmetal/src/plugin.zig", .decl = "c_vtable" },
                .name = "VERSION",
                .count = 1,
                .reason = "reads package version.VERSION from single version.zig owner",
                .remover = "none: consumer of version.zig (ZC-STALE guards against literal copy)",
            },
            .{
                .site = .{ .path = "packages/backends/quickrdna4/src/plugin.zig", .decl = "c_vtable" },
                .name = "VERSION",
                .count = 1,
                .reason = "reads package version.VERSION from single version.zig owner",
                .remover = "none: consumer of version.zig (ZC-STALE guards against literal copy)",
            },
            .{
                .site = .{ .path = "packages/quickdevice/src/main.zig", .decl = "main" },
                .name = "VERSION",
                .count = 1,
                .reason = "reads package version.VERSION from single version.zig owner",
                .remover = "none: consumer of version.zig (ZC-STALE guards against literal copy)",
            },
            .{
                .site = .{ .path = "packages/quickpack/src/main.zig", .decl = "cmdVersion" },
                .name = "VERSION",
                .count = 1,
                .reason = "reads package version.VERSION from single version.zig owner",
                .remover = "none: consumer of version.zig (ZC-STALE guards against literal copy)",
            },
            .{
                .site = .{ .path = "packages/quickquant/src/main.zig", .decl = "main" },
                .name = "VERSION",
                .count = 1,
                .reason = "reads package version.VERSION from single version.zig owner",
                .remover = "none: consumer of version.zig (ZC-STALE guards against literal copy)",
            },
        },
        .include_tests = false,
        .rule = .{
            .names_only_in_owners = .{
                .names = &.{
                    .{ .exact = "VERSION" },
                    .{ .exact = "VERSION_STR" },
                    .{ .exact = "VERSION_STRING" },
                    .{ .exact = "VERSION_PACKED" },
                    .{ .exact = "VERSION_MAJOR" },
                    .{ .exact = "VERSION_MINOR" },
                    .{ .exact = "VERSION_PATCH" },
                    .{ .suffix = "_VERSION" },
                    .{ .suffix = "_VERSION_STR" },
                    .{ .suffix = "_VERSION_STRING" },
                    .{ .suffix = "_VERSION_PACKED" },
                    .{ .suffix = "_VERSION_MAJOR" },
                    .{ .suffix = "_VERSION_MINOR" },
                    .{ .suffix = "_VERSION_PATCH" },
                },
                .exclude = &.{
                    // Exact non-package-semver ABI/schema/lock constants (never wildcard suffixes).
                    .{ .exact = "ABI_VERSION" }, // packages/quickdevice/src/c_abi.zig
                    .{ .exact = "QB_ABI_VERSION" }, // packages/quickbatch/src/c_abi.zig
                    .{ .exact = "QD_ABI_VERSION" }, // packages/quickdraft/src/c_abi.zig
                    .{ .exact = "QUICKSILVER_ABI_VERSION" }, // packages/quicksilver-core/c_abi.zig
                    .{ .exact = "QS_PLUGIN_ABI_VERSION" }, // packages/quicksilver-core/ext/plugin_registry.zig
                    .{ .exact = "QS_BACKEND_ABI_VERSION" }, // packages/quicksilver-core/backend/registry.zig & packages/backends/*/src/plugin.zig
                    .{ .exact = "LLM_CONTRACT_VERSION" }, // packages/quickllm/src/{llm_preflight,llm}.zig
                    .{ .exact = "CURRENT_SCHEMA_VERSION" }, // packages/quickdevice/src/{profile,probe,yaml,devmatch,c_abi,root}.zig
                    .{ .exact = "MANIFEST_SCHEMA_VERSION" }, // packages/quickpack/src/manifest.zig
                    .{ .exact = "RECIPE_SCHEMA_VERSION" }, // packages/quickdevice/src/recipes.zig
                    .{ .exact = "ADAPTER_SCHEMA_VERSION" }, // packages/quickpack/src/adapter.zig
                    .{ .exact = "LOCK_MAX_VERSION" }, // packages/quickpack/src/manifest.zig
                    .{ .exact = "QPK_MIN_VERSION" }, // packages/quickserve/src/recipes.zig: the oldest qpk that qsrv runs, not a version of qsrv
                },
            },
        },
    },
};

test "live row VER-1: kill version constant bypasses" {
    const std = @import("std");
    const zc = @import("../root.zig");
    const th = @import("../tests.zig");
    const NO_ALLOW = th.NO_ALLOW;
    const hasFindingId = th.hasFindingId;
    const findLiveRow = th.findLiveRow;
    const a = std.testing.allocator;
    const ver = findLiveRow("VER-1") orelse return error.MissingVerRow;
    // VER-1: replacing `version.VERSION` with a literal triggers ZC-STALE; re-adding `VERSION`,
    // bare `VERSION_STR`/`VERSION_STRING`, prefixed `PKG_VERSION`/`QPK_VERSION`/`*_VERSION_STRING`,
    // or non-listed `FOO_ABI_VERSION`/`FOO_SCHEMA_VERSION` triggers VER-1 (exact count = 1 each),
    // while exact non-semver constants remain allowed (exact VER-1 count = 0).
    {
        const ver_rows = [_]zc.Row{ver};
        const qpk_no_ref = "pub fn main() void { _ = \"0.1.0\"; }\n";
        var r_stale = try zc.checkSource(a, "packages/quickpack/src/main.zig", qpk_no_ref, &ver_rows, NO_ALLOW);
        defer r_stale.deinit(a);
        try std.testing.expect(hasFindingId(&r_stale, "ZC-STALE"));

        const bad_decls = [_][]const u8{
            "const VERSION = \"0.1.0\";\n",
            "pub const VERSION_STR = \"0.1.0\";\n",
            "pub const VERSION_STRING = \"0.1.0\";\n",
            "pub const PKG_VERSION = \"0.1.0\";\n",
            "pub const QPK_VERSION = \"0.1.0\";\n",
            "pub const ENGINE_VERSION_STRING = \"0.2.0\";\n",
            "pub const FOO_ABI_VERSION = \"0.3.1\";\n",
            "pub const FOO_SCHEMA_VERSION = \"0.3.1\";\n",
        };
        for (bad_decls) |decl_src| {
            var state = try zc.rules.RunState.init(a, &ver_rows, NO_ALLOW);
            defer state.deinit(a);
            var report: zc.Report = .{};
            defer report.deinit(a);
            try zc.rules.checkBytes(a, "packages/quickengine/src/root.zig", decl_src, &ver_rows, NO_ALLOW, &state, &report);
            try std.testing.expectEqual(@as(usize, 1), report.findings.items.len);
            try std.testing.expectEqualStrings("VER-1", report.findings.items[0].row_id);
        }

        // The core is also in scope (#337 C7 #4): a second VERSION constant there fails VER-1.
        {
            var state_src = try zc.rules.RunState.init(a, &ver_rows, NO_ALLOW);
            defer state_src.deinit(a);
            var report_src: zc.Report = .{};
            defer report_src.deinit(a);
            try zc.rules.checkBytes(a, "packages/quicksilver-core/device.zig", "const VERSION = \"0.1.0\";\n", &ver_rows, NO_ALLOW, &state_src, &report_src);
            try std.testing.expectEqual(@as(usize, 1), report_src.findings.items.len);
            try std.testing.expectEqualStrings("VER-1", report_src.findings.items[0].row_id);
        }

        const ok_schema =
            "pub const CURRENT_SCHEMA_VERSION: u32 = 1;\n" ++
            "pub const ABI_VERSION: u32 = 2;\n" ++
            "pub const QS_BACKEND_ABI_VERSION: u32 = 1;\n" ++
            "pub const LOCK_MAX_VERSION: i64 = 2;\n";
        var state_ok = try zc.rules.RunState.init(a, &ver_rows, NO_ALLOW);
        defer state_ok.deinit(a);
        var report_ok: zc.Report = .{};
        defer report_ok.deinit(a);
        try zc.rules.checkBytes(a, "packages/quickengine/src/root.zig", ok_schema, &ver_rows, NO_ALLOW, &state_ok, &report_ok);
        try std.testing.expectEqual(@as(usize, 0), report_ok.findings.items.len);
    }
}
