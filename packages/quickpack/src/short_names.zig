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
    /// Every path of this repository that a build of the package from source reads.
    closure_files: []const []const u8 = &.{},
    /// Section of `packages/quickpack/qpk-paths.tsv` with that list. An install reads it from its own commit.
    closure_section: ?[]const u8 = null,
    /// For a package with its own signed releases: the versions that the short name stands for.
    /// Without it, the short name stands for the commit that qpk was built from.
    release_range: ?[]const u8 = null,
};

/// The version of `packages/quickserve/quickpack.yaml`. It is written here because the source archive of
/// qpk does not hold that file. `zig build qpk-short-names-scan` compares the two.
const QUICKSERVE_RANGE = "^0.1.3";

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
    if (closureEntryFor(dep)) |entry| return .{
        .section = entry.closure_section.?,
        .compiled = entry.closure_files,
        .required = (&entry.subdir)[0..1],
    };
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

    const closure: manifest.DepSpec = .{
        .name = @constCast("q"),
        .repo = @constCast(manifest_schema.QUICKSILVER_GITHUB_SLUG),
        .subdir = @constCast("packages/quickserve"),
    };
    const own = ownListFor(&closure).?;
    try std.testing.expectEqualStrings("qsrv_files", own.section);
    try std.testing.expectEqualStrings("packages/quickserve", own.required[0]);
    try std.testing.expect(own.package == null);
}

/// The first-party package with its own releases that `dep` takes by version, or null.
pub fn releasedEntryFor(dep: *const manifest.DepSpec) ?*const Entry {
    if (dep.version == null) return null;
    const entry = closureEntryFor(dep) orelse return null;
    return if (entry.release_range != null) entry else null;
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
