// SPDX-License-Identifier: Apache-2.0
//! `quickgroup-ops` — Single-owner foundation compute kernels migrated from `src/metal/qs_ops.metal`.

const std = @import("std");

pub const COPY_MSL: []const u8 = @embedFile("kernels/qs_ops_copy.qk.hpp");
pub const BACKENDS_MANIFEST: []const u8 = @embedFile("backends.tsv");
pub const PACKAGE_MANIFEST: []const u8 = @embedFile("quickpack.yaml");

/// Per-unit Metal math mode declared by `backends.tsv` (single owner for AOT and runtime).
pub const UnitMathMode = enum {
    precise,
    mlx_safe,
};

pub const ManifestError = error{
    MalformedManifest,
    UnknownMathMode,
    NonMetalMlxSafe,
    DuplicateManifestEntry,
    MissingManifestEntry,
};

/// Parses a `backends.tsv` manifest (`<rel_path>\t<backends>\t<math_mode>`) and returns the
/// declared `UnitMathMode` for `target_rel_path`. Fails closed on malformed rows, duplicate
/// entries, unknown modes, or `mlx_safe` paired with any non-Metal backend.
pub fn lookupManifestMathMode(manifest: []const u8, target_rel_path: []const u8) ManifestError!UnitMathMode {
    var found: ?UnitMathMode = null;
    var lines = std.mem.splitScalar(u8, manifest, '\n');
    while (lines.next()) |raw_line| {
        const line = std.mem.trim(u8, raw_line, " \t\r");
        if (line.len == 0 or line[0] == '#') continue;
        const tab1 = std.mem.indexOfScalar(u8, line, '\t') orelse return error.MalformedManifest;
        const rel = line[0..tab1];
        const rest = line[tab1 + 1 ..];
        const tab2 = std.mem.indexOfScalar(u8, rest, '\t') orelse return error.MalformedManifest;
        const bes = rest[0..tab2];
        const mm_str = rest[tab2 + 1 ..];
        if (rel.len == 0 or bes.len == 0 or mm_str.len == 0) return error.MalformedManifest;
        if (std.mem.indexOfScalar(u8, mm_str, '\t') != null) return error.MalformedManifest;
        const mode: UnitMathMode = if (std.mem.eql(u8, mm_str, "precise"))
            .precise
        else if (std.mem.eql(u8, mm_str, "mlx_safe"))
            .mlx_safe
        else
            return error.UnknownMathMode;
        if (mode == .mlx_safe and !std.mem.eql(u8, bes, "metal")) return error.NonMetalMlxSafe;
        if (std.mem.eql(u8, rel, target_rel_path)) {
            if (found != null) return error.DuplicateManifestEntry;
            found = mode;
        }
    }
    return found orelse error.MissingManifestEntry;
}

pub const COPY_MATH_MODE: UnitMathMode = lookupManifestMathMode(
    BACKENDS_MANIFEST,
    "kernels/qs_ops_copy.qk.hpp",
) catch |err| @compileError("backends.tsv copy math_mode error: " ++ @errorName(err));

pub const COPY_ENTRIES = [_][:0]const u8{
    "qs_embed_take_bf16",
    "qs_embed_take_f32",
    "qs_take_axis_vec16_bf16",
    "qs_strided_slice_copy_bf16",
    "qs_concat2_bf16",
    "qs_concat2_f32",
    "qs_concat2_u16",
    "qs_concat2_u32",
    "qs_concat2_u8",
    "qs_concat2_vec16",
    "qs_fill_bf16",
    "qs_fill_u32",
    "qs_fill_f32",
    "qs_fill_bf16_vec8",
    "qs_fill_u32_vec4",
    "qs_fill_u32_vec16",
    "qs_fill_f32_vec4",
    "qs_cast_bf16_to_f32",
    "qs_cast_f32_to_bf16",
    "qs_cast_u32_to_u32",
    "qs_cast_i32_to_f32",
    "qs_cast_f32_to_i32",
    "qs_cast_i32_to_bf16",
    "qs_cast_bf16_to_i32",
    "qs_tile_bf16",
    "qs_copy_strided_bf16",
    "qs_copy_strided_f32",
    "qs_copy_strided_u16",
    "qs_copy_strided_u32",
    "qs_copy_strided_u8",
};
