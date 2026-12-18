// SPDX-License-Identifier: Apache-2.0
//! Owner-rule table and shrink-only `ZC-COMPUTED` allowlist seed for `src/zigcheck/`.
//!
//! Rows are sorted by `id` (one block per row) to keep rebases mechanical across owner PRs.

const root = @import("root.zig");
const Row = root.Row;
const Allow = root.Allow;

/// Shrink-only allowlist of computed `@field(obj, expr)` sites in the tree, sorted by file path.
/// Every entry is keyed by file and declaration path (never line numbers) with an exact count;
/// reducing or deleting a site fails with `ZC-STALE` until its count is lowered or removed.
pub const computed_allow = [_]Allow{
    .{
        .site = .{ .path = "packages/groups/fusion/src/root.zig", .decl = "assertModuleZeroDefaults" },
        .name = "@field",
        .count = 1,
        .reason = "comptime module decl reflection for zero-default contract invariant check",
        .remover = "none: fusion zero-default comptime reflection",
    },
    .{
        .site = .{ .path = "packages/groups/fusion/src/root.zig", .decl = "assertTypeZeroDefaults" },
        .name = "@field",
        .count = 3,
        .reason = "comptime nested decl reflection for zero-default contract invariant check",
        .remover = "none: fusion zero-default comptime reflection",
    },
    .{
        .site = .{ .path = "packages/groups/fusion/src/tree.zig", .decl = "" },
        .name = "@field",
        .count = 1,
        .reason = "file-scope comptime proof mapping Root union variants to RootTag",
        .remover = "none: fusion traversal owner comptime reflection",
    },
    .{
        .site = .{ .path = "packages/groups/fusion/src/tree.zig", .decl = "visitorHasErrorReturn" },
        .name = "@field",
        .count = 1,
        .reason = "comptime visitor hook return-type inspection in single traversal owner",
        .remover = "none: fusion traversal owner comptime reflection",
    },
    .{
        .site = .{ .path = "packages/groups/fusion/src/tree.zig", .decl = "walk" },
        .name = "@field",
        .count = 2,
        .reason = "comptime core slot and slot_contract dispatch in single traversal owner",
        .remover = "none: fusion traversal owner comptime reflection",
    },
    .{
        .site = .{ .path = "packages/quickdevice/src/c_abi.zig", .decl = "forceExports" },
        .name = "@field",
        .count = 1,
        .reason = "comptime symbol retention over exported_symbols",
        .remover = "ZC2 / c_abi_symbols",
    },
    .{
        .site = .{ .path = "packages/quickdevice/src/cabi_error.zig", .decl = "Slot.callStatus" },
        .name = "@field",
        .count = 1,
        .reason = "generic error-set dispatch in shared C-ABI slot",
        .remover = "Class B cabi_error PR",
    },
    .{
        .site = .{ .path = "packages/quickdevice/src/probe.zig", .decl = "applyCatalogEntry" },
        .name = "@field",
        .count = 5,
        .reason = "comptime field-table copy from catalog entry into DeviceProfile",
        .remover = "quickdevice Slice A",
    },
    .{
        .site = .{ .path = "packages/quickdevice/src/probe.zig", .decl = "probeHost" },
        .name = "@field",
        .count = 6,
        .reason = "comptime field-table provenance stamp on host probe",
        .remover = "quickdevice Slice A",
    },
    .{
        .site = .{ .path = "packages/quickdevice/src/yaml.zig", .decl = "parseOverlayYaml" },
        .name = "@field",
        .count = 1,
        .reason = "comptime field dispatch in overlay parser",
        .remover = "overrides PR 1 (qsyaml)",
    },
    .{
        .site = .{ .path = "packages/quickdevice/src/yaml.zig", .decl = "mergeFrom" },
        .name = "@field",
        .count = 2,
        .reason = "comptime provenance merge over declared fields",
        .remover = "overrides PR 1 (qsyaml)",
    },
    .{
        .site = .{ .path = "packages/quickdevice/src/yaml.zig", .decl = "toJson" },
        .name = "@field",
        .count = 3,
        .reason = "comptime provenance/origins JSON serialization",
        .remover = "overrides PR 1 (qsyaml)",
    },
    .{
        .site = .{ .path = "packages/quickengine/src/engine_abi.zig", .decl = "missing" },
        .name = "@field",
        .count = 2,
        .reason = "comptime capability bit comparison",
        .remover = "quickengine refactor",
    },
    .{
        .site = .{ .path = "packages/quickengine/src/engine_abi.zig", .decl = "refusal" },
        .name = "@field",
        .count = 2,
        .reason = "comptime capability refusal bit comparison",
        .remover = "quickengine refactor",
    },
    .{
        .site = .{ .path = "packages/quickengine/src/engine_abi.zig", .decl = "assertLayoutComptime" },
        .name = "@field",
        .count = 1,
        .reason = "comptime ABI offset verification against expected table",
        .remover = "quickengine refactor",
    },
    .{
        .site = .{ .path = "packages/quickengine/src/engine_abi.zig", .decl = "expectLayout" },
        .name = "@field",
        .count = 1,
        .reason = "test-only ABI offset verification against expected table",
        .remover = "quickengine refactor",
    },
    .{
        .site = .{ .path = "packages/quickpack/src/recipe.zig", .decl = "ingestDeviceMap" },
        .name = "@field",
        .count = 2,
        .reason = "comptime target field ingestion",
        .remover = "overrides PR 2",
    },
    .{
        .site = .{ .path = "packages/quickpack/src/recipe.zig", .decl = "AppliedRecipes.deinit" },
        .name = "@field",
        .count = 1,
        .reason = "comptime map teardown over recipe slots",
        .remover = "overrides PR 2",
    },
    .{
        .site = .{ .path = "src/backend/cuda_api.zig", .decl = "bind" },
        .name = "@field",
        .count = 1,
        .reason = "comptime dlsym struct field binder",
        .remover = "cuda-rdna track",
    },
    .{
        .site = .{ .path = "src/llm.zig", .decl = "Step.groupedLinear" },
        .name = "@field",
        .count = 2,
        .reason = "comptime tensor bank field slicing",
        .remover = "native LLM v1",
    },
    .{
        .site = .{ .path = "src/mlx_compat/c_abi.zig", .decl = "" },
        .name = "@field",
        .count = 1,
        .reason = "comptime mlx_* @export loop in file-scope root comptime block (decl \"\" keys root comptime only)",
        .remover = "ZC2 / c_abi_symbols",
    },
};

/// Active Zig source owner rules, sorted by `id`.
pub const rows = [_]Row{
    .{
        .id = "C1",
        .added_by = "ZC1",
        .scope = &.{""},
        .include_tests = true,
        .rule = .{ .no_builtin = &.{"@" ++ "cImport"} },
    },
    .{
        .id = "FUS-1",
        .added_by = "ZC1b",
        .scope = &.{"packages/groups/fusion/src/"},
        .owners = &.{
            .{ .path = "packages/groups/fusion/src/tree.zig" },
            .{ .path = "packages/groups/fusion/src/graphs.zig" },
        },
        .include_tests = false,
        .rule = .{ .names_only_in_owners = &.{
            .{ .exact = "prologue" },
            .{ .exact = "epilogue" },
            .{ .exact = "slots" },
            .{ .exact = "slot_contracts" },
            .{ .exact = "walkNode" },
        } },
    },
    .{
        .id = "VER-1",
        .added_by = "ZC1b",
        .scope = &.{"packages/"},
        .owners = &.{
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
                .site = .{ .path = "packages/quickpack/src/main.zig", .decl = "main" },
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
        .rule = .{ .names_only_in_owners = &.{
            .{ .exact = "VERSION" },
            .{ .suffix = "_VERSION_STR" },
            .{ .suffix = "_VERSION_STRING" },
            .{ .suffix = "_VERSION_PACKED" },
            .{ .suffix = "_VERSION_MAJOR" },
            .{ .suffix = "_VERSION_MINOR" },
            .{ .suffix = "_VERSION_PATCH" },
        } },
    },
};
