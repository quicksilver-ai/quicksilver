// SPDX-License-Identifier: Apache-2.0
//! The top-level folders of the repository and their kinds, read from `roots.tsv` at compile time (#1644).
//! Every check that looks for code or packages takes its folders from here, so a new root is one table row.

const std = @import("std");

pub const Kind = enum { package, source, other };

pub const Root = struct {
    name: []const u8,
    kind: Kind,
};

pub const all: []const Root = parse(@embedFile("roots.tsv"));

/// Folders whose children are packages.
pub const package_roots: []const []const u8 = names(&.{.package});

/// Folders that hold code, the package roots included.
pub const source_roots: []const []const u8 = names(&.{ .package, .source });

pub fn kindOf(name: []const u8) ?Kind {
    for (all) |r| {
        if (std.mem.eql(u8, r.name, name)) return r.kind;
    }
    return null;
}

/// The package root that `rel_path` lies directly below, as in `packages/quickpack`, or null.
pub fn packageRootOf(rel_path: []const u8) ?[]const u8 {
    for (package_roots) |r| {
        if (rel_path.len > r.len and std.mem.startsWith(u8, rel_path, r) and rel_path[r.len] == '/') return r;
    }
    return null;
}

fn parse(comptime text: []const u8) []const Root {
    @setEvalBranchQuota(100_000);
    var out: []const Root = &.{};
    var lines = std.mem.splitScalar(u8, text, '\n');
    while (lines.next()) |line| {
        if (line.len == 0 or line[0] == '#') continue;
        var cols = std.mem.splitScalar(u8, line, '\t');
        const name = cols.next().?;
        const kind_text = cols.next() orelse @compileError("roots.tsv: no kind in row '" ++ line ++ "'");
        if (cols.next() != null) @compileError("roots.tsv: more than two columns in row '" ++ line ++ "'");
        if (name.len == 0 or std.mem.indexOfScalar(u8, name, '/') != null) @compileError("roots.tsv: '" ++ name ++ "' is not one top-level folder");
        const kind = std.meta.stringToEnum(Kind, kind_text) orelse @compileError("roots.tsv: unknown kind '" ++ kind_text ++ "'");
        for (out) |r| {
            if (std.mem.eql(u8, r.name, name)) @compileError("roots.tsv: '" ++ name ++ "' is listed twice");
        }
        out = out ++ [_]Root{.{ .name = name, .kind = kind }};
    }
    return out;
}

fn names(comptime kinds: []const Kind) []const []const u8 {
    var out: []const []const u8 = &.{};
    for (all) |r| {
        if (std.mem.indexOfScalar(Kind, kinds, r.kind) != null) out = out ++ [_][]const u8{r.name};
    }
    return out;
}

test "roots: packages is the package root, and every package root is a source root" {
    try std.testing.expectEqual(Kind.package, kindOf("packages").?);
    try std.testing.expectEqual(@as(?Kind, null), kindOf("packages/quickpack"));
    for (package_roots) |p| {
        for (source_roots) |s| {
            if (std.mem.eql(u8, s, p)) break;
        } else return error.PackageRootIsNotASourceRoot;
    }
    try std.testing.expectEqualStrings("packages", packageRootOf("packages/quickpack").?);
    try std.testing.expectEqual(@as(?[]const u8, null), packageRootOf("packages"));
    try std.testing.expectEqual(@as(?[]const u8, null), packageRootOf("packagesx/a"));
}
