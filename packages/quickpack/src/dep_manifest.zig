//! Loads an installed dependency's manifest and entrypoints through a handle
//! (store.Dir for lock packages, or an open source directory for installs).

const std = @import("std");
const fsopen = @import("fsopen");
const adapter = @import("adapter.zig");
const manifest = @import("manifest.zig");
const store = @import("store.zig");

const Allocator = std.mem.Allocator;

/// Returns true when `adapter_kind` indicates a non-native adapter synthesized
/// `.quickpack-adapted.yaml`, which takes precedence over any upstream `quickpack.yaml` (#466 P20).
/// Delegates native-spelling recognition to `adapter.AdapterKind.fromString`.
pub fn prefersAdapted(adapter_kind: ?[]const u8) bool {
    const k = adapter_kind orelse return false;
    if (k.len == 0) return false;
    if (adapter.AdapterKind.fromString(k)) |parsed| {
        return parsed != .native_quickpack;
    }
    return true;
}

/// Single owner for deciding a dependency's effective `adapter_kind` from the active
/// lockfile section (falling back to legacy lock entries and manifest adapter declarations).
pub fn adapterKindForEntry(
    lf_opt: ?*const manifest.Lockfile,
    section_key: ?[]const u8,
    dep_opt: ?*const manifest.DepSpec,
    name: []const u8,
) ?[]const u8 {
    if (lf_opt) |lf| {
        if (section_key) |sk| {
            if (lf.findSection(sk)) |sec| {
                if (sec.findEntry(name)) |le| {
                    if (le.adapter) |ak| return ak;
                }
            }
        } else {
            for (lf.sections.items) |*sec| {
                if (sec.findEntry(name)) |le| {
                    if (le.adapter) |ak| return ak;
                }
            }
        }
        if (lf.findEntry(name)) |le| {
            if (le.adapter) |ak| return ak;
        }
    }
    if (dep_opt) |dep| {
        if (dep.effectiveAdapter() != .none) return "overlay";
    }
    return null;
}

/// Single owner of the effective manifest rule for an installed package directory (#466 P20).
/// When `prefersAdapted(adapter_kind)` is true, `.quickpack-adapted.yaml` takes precedence over
/// any upstream `quickpack.yaml`; otherwise `quickpack.yaml` takes precedence, falling back to
/// `.quickpack-adapted.yaml`. Both files are opened no-follow regular via `store.Dir`.
pub fn effectiveManifestNoIo(
    a: Allocator,
    dir: *const store.Dir,
    adapter_kind: ?[]const u8,
) !?manifest.Manifest {
    const order: [2][]const u8 = if (prefersAdapted(adapter_kind))
        .{ manifest.ADAPTED_MANIFEST_FILE, manifest.MANIFEST_FILE }
    else
        .{ manifest.MANIFEST_FILE, manifest.ADAPTED_MANIFEST_FILE };
    for (order) |name| {
        if (dir.readRegular(name, 4 * 1024 * 1024)) |text| {
            defer a.free(text);
            return try manifest.Manifest.parseFromYaml(a, text);
        } else |err| switch (err) {
            error.NotInstalled => continue,
            else => return err,
        }
    }
    return null;
}

pub fn effectiveManifest(
    a: Allocator,
    io: std.Io,
    dir: *const store.Dir,
    adapter_kind: ?[]const u8,
) !?manifest.Manifest {
    _ = io;
    return effectiveManifestNoIo(a, dir, adapter_kind);
}

/// Path-string form of `effectiveManifest` for caller-named directories (install sources, tests).
pub fn effectiveManifestAt(
    a: Allocator,
    io: std.Io,
    dep_dir: []const u8,
    adapter_kind: ?[]const u8,
) !?manifest.Manifest {
    var dir = try store.Dir.openPath(a, dep_dir);
    defer dir.close();
    return effectiveManifest(a, io, &dir, adapter_kind);
}

/// Where an installed package comes from, as far as its own `path:` dependencies need it.
pub const PackageOrigin = struct {
    source: manifest.SourceKind,
    /// The local folder, for `source == .path`.
    path: ?[]const u8 = null,
    subdir: ?[]const u8 = null,
    adapter_kind: ?[]const u8 = null,

    pub fn ofEntry(e: *const manifest.LockEntry) PackageOrigin {
        const prefix = "path:";
        return .{
            .source = e.source,
            .path = if (e.source == .path and std.mem.startsWith(u8, e.resolved, prefix)) e.resolved[prefix.len..] else null,
            .subdir = e.subdir,
            .adapter_kind = e.adapter,
        };
    }
};

/// The one rule for local folders that a package names in its manifest `m`: only a package that is
/// itself a local folder may do that, and the names start at its own folder. They are rewritten
/// here to start at the project. Every reader of an installed package's dependencies calls this
/// right after loading, and `checkDeclaredByPackage` before it uses a dependency.
pub fn anchorPaths(a: Allocator, m: *manifest.Manifest, origin: PackageOrigin) Allocator.Error!void {
    // qpk wrote this manifest from the adapter of whoever declared the package. Its paths are
    // already checked and start at the project.
    const from_adapter = prefersAdapted(origin.adapter_kind) and
        adapter.AdapterKind.fromString(origin.adapter_kind.?) != .monorepo_closure;
    if (from_adapter) {
        for (m.deps.items) |*dep| dep.path_anchored = true;
        return;
    }
    if (origin.source != .path) return;
    const root = origin.path orelse return;
    const folder = try std.fs.path.resolvePosix(a, &.{ root, origin.subdir orelse "." });
    defer a.free(folder);
    for (m.deps.items) |*dep| {
        if (dep.source == .path) try anchorPath(a, folder, &dep.path);
        if (dep.adapter_overlay) |*ov| for (ov.extra_deps.items) |*extra| {
            if (extra.source == .path) try anchorPath(a, folder, &extra.path);
        };
        dep.path_anchored = true;
    }
}

fn anchorPath(a: Allocator, folder: []const u8, slot: *?[]u8) Allocator.Error!void {
    const own = slot.* orelse return;
    // The installer refuses these two as they are.
    if (own.len == 0 or own[0] == '-') return;
    const from_project = try std.fs.path.resolvePosix(a, &.{ folder, own });
    a.free(own);
    slot.* = from_project;
}

/// The one check of what a package asks for its dependency `dep`, after `anchorPaths`. The graph walk
/// and the frozen replay call it for every edge, also when the dependency is already installed.
pub fn checkDeclaredByPackage(dep: *const manifest.DepSpec, name: []const u8) error{PathEscape}!void {
    const local_folder = dep.source == .path or if (dep.adapter_overlay) |*ov| ov.namesLocalFolder() else false;
    if (!local_folder or dep.path_anchored) return;
    std.debug.print("qpk: refusing '{s}': only your own project, or a package that is itself a local folder, may use a local folder as a dependency\n", .{name});
    return error.PathEscape;
}

test "error-path: anchorPaths, anchorPath, checkDeclaredByPackage" {
    const qsgate = @import("qsgate");
    const gpa = std.testing.allocator;
    const yaml = "package:\n  name: pkg\nlibs:\n" ++
        "  near:\n    source: path\n    path: ../near\n" ++
        "  far:\n    source: path\n    path: /abs/far\n" ++
        "  other:\n    source: github\n    repo: acme/other\n    adapter:\n      build: make\n" ++
        "      extra_deps:\n        helper:\n          source: path\n          path: helper\n";
    const cases = [_]struct { origin: PackageOrigin, near: []const u8, helper: []const u8, ok: bool }{
        .{ .origin = .{ .source = .path, .path = "../work/pkg" }, .near = "../work/near", .helper = "../work/pkg/helper", .ok = true },
        .{ .origin = .{ .source = .path, .path = "/work", .subdir = "sub/pkg" }, .near = "/work/sub/near", .helper = "/work/sub/pkg/helper", .ok = true },
        .{ .origin = .{ .source = .github, .adapter_kind = "overlay" }, .near = "../near", .helper = "helper", .ok = true },
        .{ .origin = .{ .source = .github }, .near = "../near", .helper = "helper", .ok = false },
        .{ .origin = .{ .source = .github, .adapter_kind = "monorepo_closure" }, .near = "../near", .helper = "helper", .ok = false },
    };
    for (cases) |case| {
        var m = try manifest.Manifest.parseFromYaml(gpa, yaml);
        defer m.deinit();
        try anchorPaths(gpa, &m, case.origin);
        for (m.deps.items) |*dep| {
            const checked = checkDeclaredByPackage(dep, dep.name);
            if (case.ok) try checked else try std.testing.expectError(error.PathEscape, checked);
        }
        try std.testing.expectEqualStrings(case.near, m.findDepConst("near").?.path.?);
        try std.testing.expectEqualStrings("/abs/far", m.findDepConst("far").?.path.?);
        try std.testing.expectEqualStrings(case.helper, m.findDepConst("other").?.adapter_overlay.?.extra_deps.items[0].path.?);
    }

    const runs = try qsgate.run(struct {
        fn body(a: Allocator, text: []const u8) !void {
            var m = try manifest.Manifest.parseFromYaml(a, text);
            defer m.deinit();
            try anchorPaths(a, &m, .{ .source = .path, .path = "../work/pkg" });
            for (m.deps.items) |*dep| try checkDeclaredByPackage(dep, dep.name);
            try anchorPath(a, "x", &m.findDep("near").?.path);
        }
    }.body, .{yaml});
    try std.testing.expect(runs >= 2);
}

/// Loads `<dir>/quickpack.yaml`, falling back to `<dir>/.quickpack-adapted.yaml`,
/// or `null` if neither exists.
pub fn loadDepManifestNoIo(a: Allocator, dir: *const store.Dir) !?manifest.Manifest {
    return effectiveManifestNoIo(a, dir, null);
}

pub fn loadDepManifest(a: Allocator, io: std.Io, dir: *const store.Dir) !?manifest.Manifest {
    _ = io;
    return loadDepManifestNoIo(a, dir);
}

/// Loads a dependency manifest from a filesystem directory the caller named
/// (tests, install sources). For lock-named packages use `store.Dir`.
pub fn loadDepManifestAt(a: Allocator, io: std.Io, dep_dir: []const u8) !?manifest.Manifest {
    var dir = try store.Dir.openPath(a, dep_dir);
    defer dir.close();
    return loadDepManifest(a, io, &dir);
}

/// Inspects a local `path` dependency's `quickpack.yaml` when `dep_dir` is an existing
/// directory and returns its declared `package.kind`, or `null` when `dep_dir` is absent,
/// not a directory (e.g. a single file asset), or declares no `package.kind`.
pub fn probeLocalPackageKindAt(a: Allocator, io: std.Io, dep_dir: []const u8) !?manifest.DepKind {
    const trimmed = std.mem.trimEnd(u8, dep_dir, "/");
    const use_path = if (trimmed.len == 0) "/" else trimmed;
    const st_opt = try fsopen.statAnyOptional(a, fsopen.CWD, use_path, .{
        .source = .typed,
        .max_bytes = 0,
    });
    const st = st_opt orelse return null;
    if (st.kind != .directory) return null;
    var pm_opt = try loadDepManifestAt(a, io, use_path);
    defer if (pm_opt) |*pm| pm.deinit();
    if (pm_opt) |pm| return pm.package_kind;
    return null;
}

/// Single owner for inferring `dep.kind` from a local `path` dependency's `quickpack.yaml`
/// (combining optional `dep.subdir`). No-op for non-path sources or when `package.kind` is absent.
pub fn applyDeclaredPathKind(a: Allocator, io: std.Io, dep: *manifest.DepSpec) !void {
    if (dep.source != .path) return;
    const raw_path = dep.path orelse return;
    const probe_dir = if (dep.subdir) |sd|
        try std.fmt.allocPrint(a, "{s}/{s}", .{ raw_path, sd })
    else
        try a.dupe(u8, raw_path);
    defer a.free(probe_dir);
    if (try probeLocalPackageKindAt(a, io, probe_dir)) |declared_kind| {
        dep.kind = declared_kind;
    }
}

/// Resolves an entrypoint for a dependency on `endpoint` using the canonical
/// `manifest.resolveDepEntrypoint` precedence:
/// 1. Consumer-side specific match (exact or prefix, excluding fallback `default`)
/// 2. Installed dependency's effective manifest specific match
/// 3. Consumer-side `default` fallback
/// 4. Installed dependency's `default` fallback
/// Expands `{ext}` in `library` for required target `os_name` (no host default).
/// Returns an owned `EntrypointSpec` clone (caller must call `deinit(allocator)`), or `null` if none matched.
pub fn loadDepEntrypoint(
    allocator: Allocator,
    io: std.Io,
    dep_opt: ?*const manifest.DepSpec,
    dir: ?*const store.Dir,
    endpoint: []const u8,
    os_name: []const u8,
    adapter_kind: ?[]const u8,
) !?manifest.EntrypointSpec {
    if (manifest.resolveDepEntrypointWithSource(dep_opt, null, endpoint)) |resolved| {
        if (resolved.source == .consumer_specific) {
            return try resolved.spec.cloneResolved(allocator, os_name);
        }
    }
    var pkg_m_opt = if (dir) |d_h| try effectiveManifest(allocator, io, d_h, adapter_kind) else null;
    defer if (pkg_m_opt) |*pm| pm.deinit();
    const pkg_ptr: ?*const manifest.Manifest = if (pkg_m_opt) |*pm| pm else null;
    const resolved = manifest.resolveDepEntrypoint(dep_opt, pkg_ptr, endpoint) orelse return null;
    return try resolved.cloneResolved(allocator, os_name);
}

/// Path-string form used by tests and by non-store source directories.
pub fn loadDepEntrypointAt(
    allocator: Allocator,
    io: std.Io,
    dep_opt: ?*const manifest.DepSpec,
    dep_dir: []const u8,
    endpoint: []const u8,
    os_name: []const u8,
    adapter_kind: ?[]const u8,
) !?manifest.EntrypointSpec {
    var dir = try store.Dir.openPath(allocator, dep_dir);
    defer dir.close();
    return loadDepEntrypoint(allocator, io, dep_opt, &dir, endpoint, os_name, adapter_kind);
}

test "error-path: loadDepManifestAt, effectiveManifestAt, loadDepEntrypointAt, probeLocalPackageKindAt, applyDeclaredPathKind" {
    const qsgate = @import("qsgate");
    const gpa = std.testing.allocator;
    const io = std.testing.io;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(io, .{
        .sub_path = "quickpack.yaml",
        .data =
        \\package:
        \\  name: dual
        \\  version: 0.1.0
        \\entrypoints:
        \\  cpu:
        \\    library: libnative.so
        \\    symbol: native_init
        \\
        ,
    });
    try tmp.dir.writeFile(io, .{
        .sub_path = ".quickpack-adapted.yaml",
        .data =
        \\package:
        \\  name: dual
        \\  version: 0.1.0
        \\entrypoints:
        \\  cpu:
        \\    library: libadapted.so
        \\    symbol: adapted_init
        \\
        ,
    });

    const root = try std.fmt.allocPrint(gpa, ".zig-cache/tmp/{s}", .{&tmp.sub_path});
    defer gpa.free(root);

    // P20: non-native adapter_kind selects `.quickpack-adapted.yaml` over `quickpack.yaml`;
    // null / "native_quickpack" selects `quickpack.yaml`.
    {
        var ep_adapted = (try loadDepEntrypointAt(gpa, io, null, root, "cpu", "linux", "raw_asset")).?;
        defer ep_adapted.deinit(gpa);
        try std.testing.expectEqualStrings("libadapted.so", ep_adapted.library);
        try std.testing.expectEqualStrings("adapted_init", ep_adapted.symbol.?);

        var ep_native = (try loadDepEntrypointAt(gpa, io, null, root, "cpu", "linux", null)).?;
        defer ep_native.deinit(gpa);
        try std.testing.expectEqualStrings("libnative.so", ep_native.library);

        var ep_native_kind = (try loadDepEntrypointAt(gpa, io, null, root, "cpu", "linux", "native_quickpack")).?;
        defer ep_native_kind.deinit(gpa);
        try std.testing.expectEqualStrings("libnative.so", ep_native_kind.library);
    }

    const runs_m = try qsgate.run(struct {
        fn runManifest(a: Allocator, io_h: std.Io, path: []const u8) !void {
            if (try loadDepManifestAt(a, io_h, path)) |m_val| {
                var m = m_val;
                m.deinit();
            }
            if (try effectiveManifestAt(a, io_h, path, "raw_asset")) |m_val| {
                var m = m_val;
                m.deinit();
            }
        }
    }.runManifest, .{ io, root });
    try std.testing.expect(runs_m >= 2);

    const runs_ep = try qsgate.run(struct {
        fn runEp(a: Allocator, io_h: std.Io, path: []const u8) !void {
            if (try loadDepEntrypointAt(a, io_h, null, path, "cpu", "linux", "raw_asset")) |ep_val| {
                var ep = ep_val;
                ep.deinit(a);
            }
        }
    }.runEp, .{ io, root });
    try std.testing.expect(runs_ep >= 2);

    const missing_dir = try std.fmt.allocPrint(gpa, "{s}/does-not-exist", .{root});
    defer gpa.free(missing_dir);
    try std.testing.expectEqual(@as(?manifest.DepKind, null), try probeLocalPackageKindAt(gpa, io, missing_dir));

    const runs_probe = try qsgate.run(struct {
        fn runProbe(a: Allocator, io_h: std.Io, path: []const u8) !void {
            _ = try probeLocalPackageKindAt(a, io_h, path);
            var dep: manifest.DepSpec = .{
                .name = try a.dupe(u8, "dual"),
                .kind = .lib,
                .source = .path,
            };
            defer dep.deinit(a);
            dep.path = try a.dupe(u8, path);
            try applyDeclaredPathKind(a, io_h, &dep);
        }
    }.runProbe, .{ io, root });
    try std.testing.expect(runs_probe >= 1);
}
