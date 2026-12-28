// SPDX-License-Identifier: Apache-2.0
//! Single owner of first-party Quicksilver package short names (e.g. `qpk install qsrv`).
//!
//! Only first-party packages hosted in `quicksilver-ai/quicksilver` belong here.
//! Any unknown short name lists every entry in `TABLE`.

const std = @import("std");
const manifest = @import("manifest.zig");
const manifest_schema = @import("manifest_schema.zig");

pub const Entry = struct {
    short_name: []const u8,
    package_name: []const u8,
    subdir: []const u8,
    kind: manifest.DepKind,
    requires_zig: bool,
    description: []const u8,
    /// Every path of this repository that a build of the package from source reads.
    closure_files: []const []const u8 = &.{},
    /// Section of `scripts/qpk-paths.tsv` with that list. An install reads it from its own commit.
    closure_section: ?[]const u8 = null,
    /// For a package with its own signed releases: the versions that the short name stands for.
    /// Without it, the short name stands for the commit that qpk was built from.
    release_range: ?[]const u8 = null,
};

/// The version of `packages/quickserve/quickpack.yaml`. It is written here because the source archive of
/// qpk does not hold that file. `zig build qpk-short-names-scan` compares the two.
const QUICKSERVE_RANGE = "^0.1.0";

comptime {
    for (TABLE) |entry| {
        if ((entry.closure_files.len > 0) != (entry.closure_section != null)) {
            @compileError("short name '" ++ entry.short_name ++ "': set closure_files and closure_section together");
        }
    }
}

pub const TABLE = [_]Entry{
    .{
        .short_name = "qsrv",
        .package_name = "quickserve",
        .subdir = "packages/quickserve",
        .kind = .lib,
        .requires_zig = true,
        .description = "OpenAI-compatible HTTP model server CLI (`qsrv`)",
        .closure_files = &manifest.qsrv_files,
        .closure_section = "qsrv_files",
        .release_range = QUICKSERVE_RANGE,
    },
    .{
        .short_name = "qslv",
        .package_name = "quickserve",
        .subdir = "packages/quickserve",
        .kind = .lib,
        .requires_zig = true,
        .description = "Second name of `qsrv`",
        .release_range = QUICKSERVE_RANGE,
    },
    .{
        .short_name = "quickserve",
        .package_name = "quickserve",
        .subdir = "packages/quickserve",
        .kind = .lib,
        .requires_zig = true,
        .description = "OpenAI-compatible HTTP model server CLI (`qsrv`)",
        .closure_files = &manifest.qsrv_files,
        .closure_section = "qsrv_files",
        .release_range = QUICKSERVE_RANGE,
    },
    .{
        .short_name = "quickdevice",
        .package_name = "quickdevice",
        .subdir = "packages/quickdevice",
        .kind = .lib,
        .requires_zig = true,
        .description = "Hardware capability profile and matcher CLI (`quickdevice`)",
        .closure_files = &manifest.quickdevice_files,
        .closure_section = "quickdevice_files",
    },
};

/// The first-party package with a closure that `dep` takes from this repository, or null.
pub fn closureEntryFor(dep: *const manifest.DepSpec) ?*const Entry {
    if (dep.source != .github) return null;
    return closureEntryAt(dep.repo orelse return null, dep.subdir orelse return null);
}

/// The first-party package with a closure in folder `raw_subdir` of the GitHub repository `repo`, or null.
pub fn closureEntryAt(repo: []const u8, raw_subdir: []const u8) ?*const Entry {
    if (!std.ascii.eqlIgnoreCase(repo, manifest_schema.QUICKSILVER_GITHUB_SLUG)) return null;
    const subdir = manifest.normalizeRelativeSubdir(raw_subdir) orelse return null;
    for (&TABLE) |*entry| {
        if (entry.closure_section != null and std.mem.eql(u8, entry.subdir, subdir)) return entry;
    }
    return null;
}

/// The first-party package with its own releases that `dep` takes by version, or null.
pub fn releasedEntryFor(dep: *const manifest.DepSpec) ?*const Entry {
    if (dep.version == null) return null;
    const entry = closureEntryFor(dep) orelse return null;
    return if (entry.release_range != null) entry else null;
}

/// True when `dep` takes `folder` of this repository.
pub fn isFirstPartyFolder(dep: *const manifest.DepSpec, folder: []const u8) bool {
    if (dep.source != .github) return false;
    if (!std.ascii.eqlIgnoreCase(dep.repo orelse return false, manifest_schema.QUICKSILVER_GITHUB_SLUG)) return false;
    return std.mem.eql(u8, manifest.normalizeRelativeSubdir(dep.subdir orelse return false) orelse return false, folder);
}

test "isFirstPartyFolder" {
    var dep: manifest.DepSpec = .{ .name = @constCast("q"), .repo = @constCast("Quicksilver-AI/quicksilver"), .subdir = @constCast("./packages/quickpack/") };
    try std.testing.expect(isFirstPartyFolder(&dep, "packages/quickpack"));
    try std.testing.expect(!isFirstPartyFolder(&dep, "packages/quickserve"));
    dep.repo = @constCast("someone/quicksilver");
    try std.testing.expect(!isFirstPartyFolder(&dep, "packages/quickpack"));
}

pub fn printUnknownShortName(name: []const u8) void {
    std.debug.print("qpk: unknown package short name '{s}'\n", .{name});
    std.debug.print("Available Quicksilver package short names:\n", .{});
    for (TABLE) |entry| {
        std.debug.print("  {s:<12} {s}\n", .{ entry.short_name, entry.description });
    }
    std.debug.print(
        "Or pass a full package spec (e.g. github:<owner>/<repo>, path:<dir>, hf://<org>/<repo>).\n",
        .{},
    );
}
