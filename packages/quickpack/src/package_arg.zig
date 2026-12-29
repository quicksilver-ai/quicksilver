// SPDX-License-Identifier: Apache-2.0
//! Single owner of what a package argument on the command line means (#1891).
//!
//! `resolve` says whether an argument names a declared dependency, is a package spec, or is
//! neither. `parseSpec` and `applyDeclaredKind` turn a spec into a dependency. Commands use the
//! answer and never look at short names or shorthand specs themselves.

const std = @import("std");
const qsgate = @import("qsgate");
const activation = @import("activation.zig");
const dep_manifest = @import("dep_manifest.zig");
const fetcher = @import("fetcher.zig");
const manifest = @import("manifest.zig");
const manifest_schema = @import("manifest_schema.zig");
const short_names = @import("short_names.zig");
const store = @import("store.zig");
const Allocator = std.mem.Allocator;

pub const Spec = struct {
    text: []const u8,
    /// Set when `text` is a first-party short name such as `qsrv`.
    short: ?short_names.Entry = null,

    /// True for a package on GitHub: a short name, `github:owner/name` or `owner/name`.
    pub fn isGithub(self: Spec) bool {
        return self.short != null or std.mem.startsWith(u8, self.text, "github:") or isOwnerAndName(self.text);
    }

    pub fn isBackend(self: Spec) bool {
        return std.mem.startsWith(u8, self.text, "backend:");
    }

    pub fn requiresZig(self: Spec) bool {
        return if (self.short) |entry| entry.requires_zig else self.isBackend();
    }
};

pub const PackageArg = union(enum) {
    /// Name of a dependency in the manifest: the argument itself, or the package behind a short name.
    declared: []const u8,
    spec: Spec,
    unknown,
};

fn lookup(name: []const u8) ?short_names.Entry {
    for (short_names.TABLE) |entry| {
        if (std.mem.eql(u8, entry.short_name, name)) return entry;
    }
    return null;
}

/// `owner/name`, with an optional `//folder` and `@version`, stands for the same text after `github:`.
/// A local folder needs `./`, so the two cannot be mixed up.
fn isOwnerAndName(arg: []const u8) bool {
    if (manifest.looksLikeShorthandSpec(arg)) return false;
    const address = arg[0 .. std.mem.indexOfScalar(u8, arg, '@') orelse arg.len];
    const repo = address[0 .. std.mem.indexOf(u8, address, "//") orelse address.len];
    const slash = std.mem.indexOfScalar(u8, repo, '/') orelse return false;
    return manifest.isSafeName(repo[0..slash]) and manifest.isSafeName(repo[slash + 1 ..]);
}

/// Expands a first-party short name to a `github:` shorthand spec: with its `release_range`, or else
/// with the host commit compiled into this `qpk` binary (`qpk_build_opts.host_metal_backend_rev`).
fn expandSpecAlloc(allocator: Allocator, entry: short_names.Entry) Allocator.Error![]u8 {
    return std.fmt.allocPrint(
        allocator,
        "github:{s}//{s}@{s}",
        .{ manifest_schema.QUICKSILVER_GITHUB_SLUG, entry.subdir, entry.release_range orelse manifest.defaultHostRev() },
    );
}

/// A declared dependency always wins: first by its literal name, then by a short name for it.
/// `m` is the manifest of the scope in use, or null when there is none.
pub fn resolve(m: ?*const manifest.Manifest, arg: []const u8) PackageArg {
    const short = lookup(arg);
    if (m) |man| {
        if (man.findDepConst(arg) != null) return .{ .declared = arg };
        if (short) |entry| {
            if (man.findDepConst(entry.package_name) != null) return .{ .declared = entry.package_name };
        }
    }
    if (short != null or manifest.looksLikeShorthandSpec(arg) or isOwnerAndName(arg)) return .{ .spec = .{ .text = arg, .short = short } };
    return .unknown;
}

/// For commands that take only names: the declared name behind `arg`, or `arg` itself.
pub fn declaredName(m: ?*const manifest.Manifest, arg: []const u8) []const u8 {
    return switch (resolve(m, arg)) {
        .declared => |name| name,
        .spec, .unknown => arg,
    };
}

/// Parses a spec. Without `explicit_kind`, the kind is only a first guess: `applyDeclaredKind`
/// replaces it with the kind that the package declares. `explicit_subdir` replaces the folder of the
/// spec. A first-party package whose build reads its neighbours also gets their paths in `files:`,
/// so all of them come from one commit.
pub fn parseSpec(
    a: Allocator,
    spec: Spec,
    explicit_name: ?[]const u8,
    explicit_kind: ?manifest.DepKind,
    explicit_subdir: ?[]const u8,
) !manifest.DepSpec {
    var dep = if (spec.short) |entry| blk: {
        const text = try expandSpecAlloc(a, entry);
        defer a.free(text);
        break :blk try manifest.parseShorthandSpec(a, text, explicit_name, explicit_kind orelse entry.kind);
    } else if (isOwnerAndName(spec.text)) blk: {
        const text = try std.mem.concat(a, u8, &.{ "github:", spec.text });
        defer a.free(text);
        break :blk try manifest.parseShorthandSpec(a, text, explicit_name, explicit_kind);
    } else try manifest.parseShorthandSpec(a, spec.text, explicit_name, explicit_kind);
    errdefer dep.deinit(a);

    if (explicit_subdir) |sd| {
        if (!manifest.isSafeSubdir(sd)) return error.InvalidSubdir;
        const dup = try a.dupe(u8, sd);
        if (dep.subdir) |old| a.free(old);
        dep.subdir = dup;
    }
    if (dep.files.items.len == 0) {
        if (short_names.closureEntryFor(&dep)) |entry| {
            try dep.files.ensureTotalCapacity(a, entry.closure_files.len);
            for (entry.closure_files) |rel| dep.files.appendAssumeCapacity(try a.dupe(u8, rel));
        }
    }
    return dep;
}

/// True when only a download can tell the kind of the package.
pub fn kindNeedsFetch(dep: *const manifest.DepSpec) bool {
    return (dep.source == .git or dep.source == .github) and dep.kind != .backend;
}

/// Reads the kind of a local `path` package, with its optional `dep.subdir`. No-op for other sources.
fn applyDeclaredPathKind(a: Allocator, io: std.Io, dep: *manifest.DepSpec) !void {
    if (dep.source != .path) return;
    const raw_path = dep.path orelse return;
    const probe_dir = if (dep.subdir) |sd|
        try std.fmt.allocPrint(a, "{s}/{s}", .{ raw_path, sd })
    else
        try a.dupe(u8, raw_path);
    defer a.free(probe_dir);
    if (try dep_manifest.probeLocalPackageKindAt(a, io, probe_dir)) |declared_kind| {
        dep.kind = declared_kind;
    }
}

/// Sets `dep.kind` to the `package.kind` that the package declares, and keeps it when the package
/// declares none. A git package is fetched into an unfinished folder of `gen` with `fetch_options`, which are
/// those of the install that follows; null means no download, so its kind stays as it is.
/// A package manifest that cannot be read is an error.
pub fn applyDeclaredKind(
    a: Allocator,
    io: std.Io,
    gen: *const activation.Generation,
    dep: *manifest.DepSpec,
    fetch_options: ?fetcher.InstallOptions,
) !void {
    if (!kindNeedsFetch(dep)) return applyDeclaredPathKind(a, io, dep);
    const options = fetch_options orelse return;

    const probe_root = try gen.makeTemp(a);
    defer a.free(probe_root);
    defer gen.discardTemp(a, probe_root);

    var probe = options;
    probe.store_root = probe_root;
    probe.run_builds = false;
    probe.enforce_approval = false;
    var entry = try fetcher.installDepWithOptions(a, io, dep, options.target_triple.backend, probe);
    defer entry.deinit(a);
    try activation.checkpoint("crash:lookup");
    const pkg_path = try store.packagePath(a, probe_root, dep.kind, dep.name);
    defer a.free(pkg_path);
    // An adapted package (a closure of this repository, for example) declares its kind in the
    // manifest that the adapter wrote, not in the root file of the archive.
    var pkg_opt = dep_manifest.installedManifestAt(a, pkg_path, &entry) catch |err| {
        std.debug.print("qpk: cannot read the manifest of '{s}' to find its kind ({s})\n", .{ dep.name, @errorName(err) });
        return err;
    };
    defer if (pkg_opt) |*pkg| pkg.deinit();
    if (pkg_opt) |*pkg| {
        if (pkg.package_kind) |kind| dep.kind = kind;
    }
}

test "package_arg (#1891): a declared package wins, first by its literal name" {
    const a = std.testing.allocator;
    var pinned = try manifest.Manifest.parseFromYaml(a, "package:\n  name: app\nlibs:\n  quickserve:\n    source: path\n    path: ../local\n");
    defer pinned.deinit();
    var literal = try manifest.Manifest.parseFromYaml(a, "package:\n  name: app\nlibs:\n  quickserve:\n    source: path\n    path: ../local\n  qsrv:\n    source: path\n    path: ../other\n");
    defer literal.deinit();

    try std.testing.expectEqualStrings("quickserve", resolve(&pinned, "qsrv").declared);
    try std.testing.expectEqualStrings("qsrv", resolve(&literal, "qsrv").declared);
    try std.testing.expectEqualStrings("quickserve", resolve(null, "qsrv").spec.short.?.package_name);
    try std.testing.expect(resolve(&pinned, "quickdevice").spec.requiresZig());
    try std.testing.expect(resolve(&pinned, "backend:metal").spec.requiresZig());
    try std.testing.expect(!resolve(&pinned, "path:../quickserve").spec.requiresZig());
    try std.testing.expect(resolve(&pinned, "typo") == .unknown);
    try std.testing.expectEqualStrings("quickserve", declaredName(&pinned, "qsrv"));
    try std.testing.expectEqualStrings("qsrv", declaredName(null, "qsrv"));
}

test "package_arg (#1891): a short name stands for the releases of its package, or for the commit of this qpk" {
    const a = std.testing.allocator;
    const repo = "github:quicksilver-ai/quicksilver//packages/";
    const released = repo ++ "quickserve@" ++ comptime short_names.TABLE[0].release_range.?;
    const commit = repo ++ "quickdevice@" ++ comptime manifest.defaultHostRev();
    const rows = [_]struct { []const u8, []const u8 }{
        .{ "qsrv", released },
        .{ "qslv", released },
        .{ "quickserve", released },
        .{ "quickdevice", commit },
    };
    try std.testing.expectEqual(short_names.TABLE.len, rows.len);
    for (rows) |row| {
        const spec = try expandSpecAlloc(a, lookup(row[0]).?);
        defer a.free(spec);
        try std.testing.expectEqualStrings(row[1], spec);
    }
}

test "package_arg: owner/name is a package on GitHub" {
    const a = std.testing.allocator;
    const Case = struct { arg: []const u8, repo: []const u8, subdir: ?[]const u8 = null, rev: ?[]const u8 = "main", version: ?[]const u8 = null };
    for ([_]Case{
        .{ .arg = "acme/tool", .repo = "acme/tool" },
        .{ .arg = "acme/tool@v1", .repo = "acme/tool", .rev = "v1" },
        .{ .arg = "acme/tool@feature/x", .repo = "acme/tool", .rev = "feature/x" },
        .{ .arg = "acme/tool//packages/one@^1.2.0", .repo = "acme/tool", .subdir = "packages/one", .rev = null, .version = "^1.2.0" },
    }) |case| {
        errdefer std.debug.print("case: {s}\n", .{case.arg});
        const spec = resolve(null, case.arg).spec;
        try std.testing.expect(spec.isGithub());
        var dep = try parseSpec(a, spec, null, null, null);
        defer dep.deinit(a);
        try std.testing.expectEqual(manifest.SourceKind.github, dep.source);
        try std.testing.expectEqualStrings(case.repo, dep.repo.?);
        try std.testing.expectEqualDeep(case.subdir, @as(?[]const u8, dep.subdir));
        try std.testing.expectEqualDeep(case.rev, @as(?[]const u8, dep.rev));
        try std.testing.expectEqualDeep(case.version, @as(?[]const u8, dep.version));
    }
    for ([_][]const u8{ "tool", "a/b/c", "/tool", "acme/", "acme/..", "../tool", "-x/tool", "acme//tool", "acme/tool name", "tool@a/b" }) |arg| {
        errdefer std.debug.print("case: {s}\n", .{arg});
        try std.testing.expect(!isOwnerAndName(arg));
    }
    try std.testing.expect(!resolve(null, "./acme/tool").spec.isGithub());
}

test "package_arg (#1784): every way to name a first-party package takes its neighbours too" {
    const a = std.testing.allocator;
    const repo = "github:quicksilver-ai/quicksilver";
    const Case = struct { arg: []const u8, subdir: ?[]const u8 = null, want: []const []const u8 = &.{} };
    for ([_]Case{
        .{ .arg = "quickdevice", .want = &manifest.quickdevice_files },
        .{ .arg = repo ++ "//packages/quickdevice@main", .want = &manifest.quickdevice_files },
        .{ .arg = repo ++ "@main", .subdir = "packages/quickdevice", .want = &manifest.quickdevice_files },
        .{ .arg = "qsrv", .want = &manifest.qsrv_files },
        .{ .arg = "quickserve", .want = &manifest.qsrv_files },
        .{ .arg = repo ++ "//packages/quickserve@main", .want = &manifest.qsrv_files },
        .{ .arg = "quickdevice", .subdir = "packages/fsopen" },
        .{ .arg = repo ++ "//packages/fsopen@main" },
        .{ .arg = "github:someone/quicksilver//packages/quickdevice@main" },
        .{ .arg = "path:../quicksilver//packages/quickdevice" },
    }) |case| {
        errdefer std.debug.print("case: {s} subdir={s}\n", .{ case.arg, case.subdir orelse "-" });
        var dep = try parseSpec(a, resolve(null, case.arg).spec, null, null, case.subdir);
        defer dep.deinit(a);
        try std.testing.expectEqual(case.want.len, dep.files.items.len);
        for (case.want, dep.files.items) |w, got| try std.testing.expectEqualStrings(w, got);
    }
    try std.testing.expectError(error.InvalidSubdir, parseSpec(a, resolve(null, "quickdevice").spec, null, null, "../x"));
}

test "error-path: parseSpec, applyDeclaredKind" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(io, .{ .sub_path = "quickpack.yaml", .data = "package:\n  name: demo\n  version: 0.1.0\n  kind: model\n" });
    const text = try std.fmt.allocPrint(a, "path:.zig-cache/tmp/{s}", .{tmp.sub_path});
    defer a.free(text);

    const runs = try qsgate.run(struct {
        fn body(alloc: Allocator, io_h: std.Io, path_spec: []const u8) !void {
            var closure = try parseSpec(alloc, resolve(null, "quickdevice").spec, null, null, "packages/quickdevice");
            closure.deinit(alloc);
            var short = try parseSpec(alloc, resolve(null, "qsrv").spec, null, null, null);
            defer short.deinit(alloc);
            if (short.kind != .lib or !kindNeedsFetch(&short)) return error.TestUnexpectedResult;
            var hub = try parseSpec(alloc, resolve(null, "acme/tool").spec, null, null, null);
            hub.deinit(alloc);
            var local = try parseSpec(alloc, .{ .text = path_spec }, "demo", null, null);
            defer local.deinit(alloc);
            // A path package needs no folder of the generation.
            const gen: activation.Generation = .{ .allocator = alloc, .io = io_h, .cfg = fetcher.pkg_journal_cfg };
            try applyDeclaredKind(alloc, io_h, &gen, &local, null);
            if (local.kind != .model) return error.TestUnexpectedResult;
        }
    }.body, .{ io, text });
    try std.testing.expect(runs >= 2);
}
