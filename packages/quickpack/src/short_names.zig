// SPDX-License-Identifier: Apache-2.0
//! Single owner of first-party Quicksilver package short names (e.g. `qpk install qsrv`).
//!
//! Only first-party packages hosted in `quicksilver-ai/quicksilver` belong here.
//! Any unknown short name lists every entry in `TABLE`.

const std = @import("std");
const qsgate = @import("qsgate");
const manifest = @import("manifest.zig");
const manifest_schema = @import("manifest_schema.zig");
const Allocator = std.mem.Allocator;

pub const Entry = struct {
    short_name: []const u8,
    package_name: []const u8,
    subdir: []const u8,
    kind: manifest.DepKind,
    requires_zig: bool,
    description: []const u8,
    closure_files: []const []const u8 = &.{},
};

pub const LookupMatch = struct {
    entry: Entry,
    explicit_ref: ?[]const u8 = null,
};

pub const TABLE = [_]Entry{
    .{
        .short_name = "qsrv",
        .package_name = "quickserve",
        .subdir = "packages/quickserve",
        .kind = .lib,
        .requires_zig = true,
        .description = "OpenAI-compatible HTTP model server CLI (`qsrv`)",
        .closure_files = &manifest.qsrv_files,
    },
    .{
        .short_name = "quickserve",
        .package_name = "quickserve",
        .subdir = "packages/quickserve",
        .kind = .lib,
        .requires_zig = true,
        .description = "OpenAI-compatible HTTP model server CLI (`qsrv`)",
        .closure_files = &manifest.qsrv_files,
    },
    .{
        .short_name = "quickdevice",
        .package_name = "quickdevice",
        .subdir = "packages/quickdevice",
        .kind = .lib,
        .requires_zig = true,
        .description = "Hardware capability profile and matcher CLI (`quickdevice`)",
        .closure_files = &manifest.quickdevice_files,
    },
};

pub fn lookup(name: []const u8) ?Entry {
    for (TABLE) |entry| {
        if (std.mem.eql(u8, entry.short_name, name)) return entry;
    }
    return null;
}

/// Looks up a short name with optional `@<ref>` suffix (e.g. `qsrv`, `qsrv@<sha>`, `quickdevice@main`).
pub fn lookupWithRef(raw: []const u8) ?LookupMatch {
    if (std.mem.indexOfScalar(u8, raw, '@')) |at| {
        const base = raw[0..at];
        const ref = raw[at + 1 ..];
        if (ref.len == 0) return null;
        const entry = lookup(base) orelse return null;
        return .{ .entry = entry, .explicit_ref = ref };
    }
    const entry = lookup(raw) orelse return null;
    return .{ .entry = entry, .explicit_ref = null };
}

/// Expands a first-party short name to a pinned `github:` shorthand spec targeting
/// `explicit_ref` (when supplied) or the host commit compiled into this `qpk` binary.
pub fn expandSpecWithRefAlloc(allocator: Allocator, entry: Entry, explicit_ref: ?[]const u8) Allocator.Error![]u8 {
    return std.fmt.allocPrint(
        allocator,
        "github:{s}//{s}@{s}",
        .{ manifest_schema.QUICKSILVER_GITHUB_SLUG, entry.subdir, explicit_ref orelse manifest.defaultHostRev() },
    );
}

/// Expands a first-party short name to a pinned `github:` shorthand spec targeting
/// the host commit compiled into this `qpk` binary (`qpk_build_opts.host_metal_backend_rev`).
pub fn expandSpecAlloc(allocator: Allocator, entry: Entry) Allocator.Error![]u8 {
    return expandSpecWithRefAlloc(allocator, entry, null);
}

/// Populates the generator-derived same-commit monorepo file closure (`scripts/qpk-paths.tsv`)
/// on first-party Quicksilver CLI packages (`packages/quickserve` always; `packages/quickdevice`
/// when `include_quickdevice` is true, preserving single-subdir `qpk add --kind lib` for Zig
/// library consumers).
pub fn applyFirstPartyClosure(allocator: Allocator, dep: *manifest.DepSpec, include_quickdevice: bool) Allocator.Error!void {
    if (dep.files.items.len > 0) return;
    if (dep.source != .github) return;
    const repo = dep.repo orelse return;
    const subdir = dep.subdir orelse return;
    if (!std.ascii.eqlIgnoreCase(repo, manifest_schema.QUICKSILVER_GITHUB_SLUG)) return;

    const files: []const []const u8 = if (std.mem.eql(u8, subdir, "packages/quickserve"))
        &manifest.qsrv_files
    else if (include_quickdevice and std.mem.eql(u8, subdir, "packages/quickdevice"))
        &manifest.quickdevice_files
    else
        return;

    for (files) |path| {
        const copy = try allocator.dupe(u8, path);
        errdefer allocator.free(copy);
        try dep.files.append(allocator, copy);
    }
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

test "error-path: expandSpecAlloc, expandSpecWithRefAlloc, applyFirstPartyClosure" {
    const a = std.testing.allocator;
    const qsrv = lookup("qsrv") orelse return error.TestUnexpectedResult;
    try std.testing.expectEqualStrings("quickserve", qsrv.package_name);
    try std.testing.expectEqualStrings("packages/quickserve", qsrv.subdir);
    try std.testing.expect(qsrv.requires_zig);
    try std.testing.expect(qsrv.closure_files.len > 0);
    try std.testing.expect(lookup("nonexistent_short_name") == null);

    const m_ref = lookupWithRef("qsrv@deadbeef") orelse return error.TestUnexpectedResult;
    try std.testing.expectEqualStrings("deadbeef", m_ref.explicit_ref.?);
    try std.testing.expect(lookupWithRef("qsrv@") == null);

    const spec = try expandSpecAlloc(a, qsrv);
    defer a.free(spec);
    try std.testing.expect(std.mem.startsWith(u8, spec, "github:quicksilver-ai/quicksilver//packages/quickserve@"));

    const spec_ref = try expandSpecWithRefAlloc(a, qsrv, "main");
    defer a.free(spec_ref);
    try std.testing.expectEqualStrings("github:quicksilver-ai/quicksilver//packages/quickserve@main", spec_ref);

    var dep_qsrv = try manifest.parseShorthandSpec(a, spec_ref, null, null);
    defer dep_qsrv.deinit(a);
    try applyFirstPartyClosure(a, &dep_qsrv, false);
    try std.testing.expectEqual(manifest.qsrv_files.len, dep_qsrv.files.items.len);

    var dep_qdev_lib = try manifest.parseShorthandSpec(a, "github:quicksilver-ai/quicksilver//packages/quickdevice@main", null, .lib);
    defer dep_qdev_lib.deinit(a);
    try applyFirstPartyClosure(a, &dep_qdev_lib, false);
    try std.testing.expectEqual(@as(usize, 0), dep_qdev_lib.files.items.len);
    try applyFirstPartyClosure(a, &dep_qdev_lib, true);
    try std.testing.expectEqual(manifest.quickdevice_files.len, dep_qdev_lib.files.items.len);

    const runs = try qsgate.run(struct {
        fn body(alloc: Allocator, entry: Entry) !void {
            const s = try expandSpecAlloc(alloc, entry);
            defer alloc.free(s);
            const s2 = try expandSpecWithRefAlloc(alloc, entry, "main");
            defer alloc.free(s2);
            var d = try manifest.parseShorthandSpec(alloc, s2, null, null);
            defer d.deinit(alloc);
            try applyFirstPartyClosure(alloc, &d, true);
        }
    }.body, .{qsrv});
    try std.testing.expect(runs >= 2);
}
