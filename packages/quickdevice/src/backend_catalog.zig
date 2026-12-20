// SPDX-License-Identifier: Apache-2.0
//! Single-owner catalog of Quicksilver's modular dynamic GPU backend extensions (#787).
//!
//! Imports nothing (not even `std`) so root `build.zig`, `src/backend/registry.zig`,
//! `src/abi_facts_tests.zig`, `packages/backends/*/src/plugin.zig`, and `packages/quickpack`
//! all share one source of truth without pulling in `quickdevice`'s probe or C runtime.

pub const Kind = enum(u8) {
    metal = 0,
    cuda = 1,
    hip = 2,
    rdna4_hsa = 3,
};

pub const Entry = struct {
    kind: Kind,
    /// Short backend token used in `backend:<shorthand>` and legacy `libquicksilver_backend_<shorthand>`.
    shorthand: []const u8,
    /// Canonical library / Zig build step / quickpack package name (`quickmetal`, `quickcuda`, ...).
    lib_name: [:0]const u8,
    /// Canonical shared library filename stem (`libquickmetal`, `libquickcuda`, ...).
    lib_stem: []const u8,
    /// Legacy shared library filename stem (`libquicksilver_backend_<shorthand>`).
    legacy_stem: []const u8,
    /// Repo-relative plugin entry source file for root `build.zig`.
    plugin_src: []const u8,
    /// Repo-relative `quickpack.yaml` manifest path.
    manifest_rel: []const u8,
    /// Build step description in root `build.zig`.
    desc: []const u8,
    /// Whether `qpk add backend:<shorthand>` is enabled in this release.
    qpk_shorthand_supported: bool,
};

pub const ENTRIES = [_]Entry{
    .{
        .kind = .metal,
        .shorthand = "metal",
        .lib_name = "quickmetal",
        .lib_stem = "libquickmetal",
        .legacy_stem = "libquicksilver_backend_metal",
        .plugin_src = "packages/backends/quickmetal/src/plugin.zig",
        .manifest_rel = "packages/backends/quickmetal/quickpack.yaml",
        .desc = "Build the standalone Apple Metal + NAX backend extension (libquickmetal)",
        .qpk_shorthand_supported = true,
    },
    .{
        .kind = .cuda,
        .shorthand = "cuda",
        .lib_name = "quickcuda",
        .lib_stem = "libquickcuda",
        .legacy_stem = "libquicksilver_backend_cuda",
        .plugin_src = "packages/backends/quickcuda/src/plugin.zig",
        .manifest_rel = "packages/backends/quickcuda/quickpack.yaml",
        .desc = "Build the standalone NVIDIA CUDA backend extension (libquickcuda)",
        .qpk_shorthand_supported = true,
    },
    .{
        .kind = .rdna4_hsa,
        .shorthand = "rdna4",
        .lib_name = "quickrdna4",
        .lib_stem = "libquickrdna4",
        .legacy_stem = "libquicksilver_backend_rdna4",
        .plugin_src = "packages/backends/quickrdna4/src/plugin.zig",
        .manifest_rel = "packages/backends/quickrdna4/quickpack.yaml",
        .desc = "Build the standalone Direct AMD RDNA 4 (GFX12) HSA-AQL backend extension (libquickrdna4)",
        .qpk_shorthand_supported = false,
    },
    .{
        .kind = .hip,
        .shorthand = "hip",
        .lib_name = "quickhip",
        .lib_stem = "libquickhip",
        .legacy_stem = "libquicksilver_backend_hip",
        .plugin_src = "packages/backends/quickhip/src/plugin.zig",
        .manifest_rel = "packages/backends/quickhip/quickpack.yaml",
        .desc = "Build the standalone AMD ROCm/HIP backend extension (libquickhip)",
        .qpk_shorthand_supported = false,
    },
};

fn eql(a: []const u8, b: []const u8) bool {
    if (a.len != b.len) return false;
    for (a, b) |ca, cb| {
        if (ca != cb) return false;
    }
    return true;
}

pub fn byKind(kind: Kind) Entry {
    inline for (ENTRIES) |e| {
        if (e.kind == kind) return e;
    }
    unreachable;
}

pub fn byShorthand(shorthand: []const u8) ?Entry {
    for (ENTRIES) |e| {
        if (eql(e.shorthand, shorthand)) return e;
    }
    return null;
}

/// Maps a recognized shared-library filename stem (`libquick<name>`, `quick<name>`, or
/// `libquicksilver_backend_<shorthand>`) to its catalog entry.
pub fn byLibStem(stem: []const u8) ?Entry {
    for (ENTRIES) |e| {
        if (eql(stem, e.lib_stem) or eql(stem, e.lib_name) or eql(stem, e.legacy_stem)) {
            return e;
        }
    }
    return null;
}
