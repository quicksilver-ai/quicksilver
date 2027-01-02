// SPDX-License-Identifier: Apache-2.0
//! Single owner of first-party Quicksilver package short names (e.g. `qpk install qsrv`).
//!
//! Only packages of `quicksilver-ai/quicksilver` that must fit this qpk belong here. The registry has
//! all other plain names (`package_arg.askRegistry`), and is never asked for a name in `TABLE`.

const std = @import("std");
const backend_catalog = @import("backend_catalog");
const manifest = @import("manifest.zig");
const manifest_schema = @import("manifest_schema.zig");

pub const Entry = struct {
    short_name: []const u8,
    package_name: []const u8,
    subdir: []const u8,
    kind: manifest.DepKind,
    requires_zig: bool,
    description: []const u8,
    /// For a package with its own signed releases: the versions that the short name stands for.
    /// Without it, the short name stands for the commit that qpk was built from.
    release_range: ?[]const u8 = null,
};

/// The version of `packages/quickserve/quickpack.yaml`. It is written here because the source archive of
/// qpk does not hold that file. `zig build qpk-short-names-scan` compares the two.
const QUICKSERVE_RANGE = "^0.1.8";

pub const TABLE = [_]Entry{
    .{
        .short_name = "qsrv",
        .package_name = "quickserve",
        .subdir = "packages/quickserve",
        .kind = .lib,
        .requires_zig = true,
        .description = "OpenAI-compatible HTTP model server CLI (`qsrv`)",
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
        .release_range = QUICKSERVE_RANGE,
    },
    .{
        .short_name = "quickdevice",
        .package_name = "quickdevice",
        .subdir = "packages/quickdevice",
        .kind = .lib,
        .requires_zig = true,
        .description = "Hardware capability profile and matcher CLI (`quickdevice`)",
    },
};

/// The list of paths that a commit of this repository has for one package.
pub const OwnList = struct {
    /// Section of `packages/quickpack/qpk-paths.tsv`.
    section: []const u8,
    /// The same list in the commit that qpk was built from.
    compiled: []const []const u8,
    /// Paths that the list must hold.
    required: []const []const u8,
    /// Set for a backend, whose folder may differ between commits: the package that one of the listed
    /// folders must declare.
    package: ?[]const u8 = null,
};

/// The one rule for which dependencies take their paths from the fetched commit, or null.
/// `--name` can rename a backend, so the entrypoint that `backend:<name>` writes decides.
pub fn ownListFor(dep: *const manifest.DepSpec) ?OwnList {
    if (dep.source != .github or dep.kind != .backend or dep.subdir != null) return null;
    if (!std.ascii.eqlIgnoreCase(dep.repo orelse return null, manifest_schema.QUICKSILVER_GITHUB_SLUG)) return null;
    if (dep.entrypoints.count() != 1) return null;
    const entry = backend_catalog.byShorthand(dep.entrypoints.keys()[0]) orelse return null;
    if (!std.mem.eql(u8, dep.entrypoints.values()[0].library, entry.built_library)) return null;
    return .{
        .section = entry.paths_section,
        .compiled = manifest.backendFilesForKind(entry.kind),
        .required = &.{ "build.zig", "build.zig.zon" },
        .package = entry.lib_name,
    };
}

test "ownListFor" {
    const a = std.testing.allocator;
    for (backend_catalog.ENTRIES) |entry| {
        if (!entry.qpk_shorthand_supported) continue;
        const spec = try std.fmt.allocPrint(a, "backend:{s}@v1.0.0", .{entry.shorthand});
        defer a.free(spec);
        var dep = try manifest.parseShorthandSpec(a, spec, "renamed", null);
        defer dep.deinit(a);
        const own = ownListFor(&dep).?;
        try std.testing.expectEqualStrings(entry.paths_section, own.section);
        try std.testing.expectEqualStrings(entry.lib_name, own.package.?);
        try std.testing.expectEqual(dep.files.items.len, own.compiled.len);
    }

    const Change = enum { none, library, subdir, kind, repo, source };
    for (std.enums.values(Change)) |change| {
        var dep = try manifest.parseShorthandSpec(a, "backend:cuda@v1.0.0", null, null);
        defer dep.deinit(a);
        const entrypoint = &dep.entrypoints.values()[0];
        const library = entrypoint.library;
        defer entrypoint.library = library;
        var other = dep;
        switch (change) {
            .none => {},
            .library => entrypoint.library = @constCast("zig-out/lib/libother{ext}"),
            .subdir => other.subdir = @constCast("packages/x"),
            .kind => other.kind = .lib,
            .repo => other.repo = @constCast("someone/quicksilver"),
            .source => other.source = .git,
        }
        try std.testing.expectEqual(change == .none, ownListFor(&other) != null);
    }
}

/// Every path that the public qpk 0.7.0 to 0.7.3 wrote under `files:` for `packages/quickdevice`. These
/// lists stay in the quickpack.yaml of users. The table never changes.
const OLD_QUICKDEVICE_FILES = [_][]const u8{
    "LICENSE",
    "THIRD-PARTY-MLX.txt",
    "packages/fsopen",
    "packages/qsenv",
    "packages/qsgate",
    "packages/qsyaml",
    "packages/quickdevice",
};

/// The same for `packages/quickserve`.
const OLD_QUICKSERVE_FILES = [_][]const u8{
    "LICENSE",
    "THIRD-PARTY-MLX.txt",
    "packages/fsopen",
    "packages/qsenv",
    "packages/qsgate",
    "packages/qslifecycle",
    "packages/qsyaml",
    "packages/quickcache",
    "packages/quickdevice",
    "packages/quickengine",
    "packages/quickformats",
    "packages/quickpack/build.zig",
    "packages/quickpack/build.zig.zon",
    "packages/quickpack/quickpack.yaml",
    "packages/quickpack/release-keys.pub",
    "packages/quickpack/src/adapter.zig",
    "packages/quickpack/src/bin_links.zig",
    "packages/quickpack/src/cli_args.zig",
    "packages/quickpack/src/command_text.zig",
    "packages/quickpack/src/declaration.zig",
    "packages/quickpack/src/dep_manifest.zig",
    "packages/quickpack/src/home_env.zig",
    "packages/quickpack/src/license.zig",
    "packages/quickpack/src/lock_reader.zig",
    "packages/quickpack/src/lookup.zig",
    "packages/quickpack/src/manifest.zig",
    "packages/quickpack/src/manifest_schema.zig",
    "packages/quickpack/src/patchsrc.zig",
    "packages/quickpack/src/program.zig",
    "packages/quickpack/src/project_lock.zig",
    "packages/quickpack/src/security_policy.zig",
    "packages/quickpack/src/semver.zig",
    "packages/quickpack/src/store.zig",
    "packages/quickpack/src/target_triple.zig",
    "packages/quickpack/src/toml.zig",
    "packages/quickpack/src/tree_walk.zig",
    "packages/quickplan",
    "packages/quickserve",
    "packages/quickstream",
    "packages/quickterm",
    "packages/quicktok",
    "recipes",
    "scripts/qpk-paths.tsv",
};

/// True when an older qpk, and not the user, wrote `path` under the `files:` of `dep`.
pub fn olderQpkWrote(dep: *const manifest.DepSpec, path: []const u8) bool {
    const list: []const []const u8 = if (isFirstPartyFolder(dep, "packages/quickserve"))
        &OLD_QUICKSERVE_FILES
    else if (isFirstPartyFolder(dep, "packages/quickdevice"))
        &OLD_QUICKDEVICE_FILES
    else
        return false;
    for (list) |known| if (std.mem.eql(u8, known, path)) return true;
    return false;
}

test "olderQpkWrote: each package has its own list" {
    const gpa = std.testing.allocator;
    for ([_]struct { spec: []const u8, path: []const u8, want: bool }{
        .{ .spec = "github:quicksilver-ai/quicksilver//packages/quickserve@main", .path = "packages/quicktok", .want = true },
        .{ .spec = "github:quicksilver-ai/quicksilver//packages/quickdevice@main", .path = "packages/qsyaml", .want = true },
        // qpk wrote this path only for quickserve. In the list of quickdevice it comes from the user.
        .{ .spec = "github:quicksilver-ai/quicksilver//packages/quickdevice@main", .path = "packages/quicktok", .want = false },
        .{ .spec = "github:quicksilver-ai/quicksilver//packages/quickserve@main", .path = "docs/extra", .want = false },
        .{ .spec = "github:someone/quicksilver//packages/quickserve@main", .path = "packages/quicktok", .want = false },
    }) |case| {
        var dep = try manifest.parseShorthandSpec(gpa, case.spec, null, null);
        defer dep.deinit(gpa);
        try std.testing.expectEqual(case.want, olderQpkWrote(&dep, case.path));
    }
}

/// The first-party package with its own releases that `dep` takes by version, or null.
pub fn releasedEntryFor(dep: *const manifest.DepSpec) ?*const Entry {
    if (dep.version == null) return null;
    for (&TABLE) |*entry| {
        if (entry.release_range != null and isFirstPartyFolder(dep, entry.subdir)) return entry;
    }
    return null;
}

/// The line about a release that `range` leaves out. A newer qpk helps only when the range is the one of
/// this qpk; every other range stands in the user's own quickpack.yaml.
pub const NewerRelease = struct {
    entry: *const Entry,
    newer: []const u8,
    range: []const u8,

    pub fn format(self: NewerRelease, w: *std.Io.Writer) std.Io.Writer.Error!void {
        try w.print("{s} {s} is out, but not in the range '{s}'; ", .{ self.entry.package_name, self.newer, self.range });
        if (std.mem.eql(u8, self.range, self.entry.release_range orelse "")) {
            try w.print("upgrade qpk to install it as '{s}'", .{self.entry.short_name});
        } else try w.print("to install it, change `version:` of '{s}' in quickpack.yaml", .{self.entry.package_name});
    }
};

test "a newer release asks for a newer qpk only when the range is the one of this qpk" {
    for ([_]struct { range: []const u8, want: []const u8 }{
        .{ .range = TABLE[0].release_range.?, .want = "upgrade qpk to install it as 'qsrv'" },
        .{ .range = "0.0.1", .want = "change `version:` of 'quickserve' in quickpack.yaml" },
    }) |case| {
        var buf: [256]u8 = undefined;
        const text = try std.fmt.bufPrint(&buf, "{f}", .{NewerRelease{ .entry = &TABLE[0], .newer = "9.0.0", .range = case.range }});
        try std.testing.expect(std.mem.endsWith(u8, text, case.want));
    }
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

/// `registry_names` are the plain names that the registry gives out beside `TABLE`.
pub fn printUnknownPackage(name: []const u8, registry_names: []const []const u8) void {
    std.debug.print("qpk: unknown package '{s}'\nKnown names:", .{name});
    for (registry_names) |known| std.debug.print(" {s}", .{known});
    for (TABLE) |entry| std.debug.print(" {s}", .{entry.short_name});
    std.debug.print("\nEvery other package needs its address: <owner>/<repo>, path:<dir> or hf://<org>/<repo>.\n", .{});
}
