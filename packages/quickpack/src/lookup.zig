// SPDX-License-Identifier: Apache-2.0
//! Read-only lookup module (`quickpack_lookup`) for `.quickpack/` installs and Lock v4 sections.
//!
//! Designed for read-only consumers such as `quickserve` (`qsrv`):
//! - Depends only on `fsopen`, `qsyaml`, `quickdevice`, `backend_catalog`, and quickpack's
//!   read-only manifest/store modules — zero network, git, build-tool, process-spawning,
//!   approval, or store-mutating code.
//! - Uses `store.Store` and `store.Dir` (`fsopen` containment) so symlink escapes out of
//!   `.quickpack/` or the project directory fail closed, and never reads process CWD.
//! - Delegates entrypoint selection to the single canonical selector in `manifest.zig` (#786/#839).
//! - Delegates Lock v4 section-key, section selection, and `qpk-resolution-v4` fingerprint
//!   checks to the single owner in `manifest.zig` (#822).

const std = @import("std");
const builtin = @import("builtin");
const backend_catalog = @import("backend_catalog");
const fsopen = @import("fsopen");
const command_text = @import("command_text.zig");
const declaration = @import("declaration.zig");
const home_env = @import("home_env.zig");
const lock_reader = @import("lock_reader.zig");
const manifest = @import("manifest.zig");
const project_lock = @import("project_lock.zig");
const store = @import("store.zig");
const dep_manifest = @import("dep_manifest.zig");
const target_triple = @import("target_triple.zig");

const Allocator = std.mem.Allocator;

/// Which packages apply in a folder: the answer that `qpk` uses too (#2168).
pub const projectFolder = home_env.projectFolder;
pub const HomeEnv = home_env.HomeEnv;
pub const quickpackHomeOptional = home_env.quickpackHomeOptional;
pub const HOME_VAR = declaration.HOME_VAR;
pub const QUICKPACK_HOME_VAR = declaration.QUICKPACK_HOME_VAR;
pub const hasManifest = home_env.hasManifest;
/// A `qpk` command in a message (#2090).
pub const Scope = command_text.Scope;
pub const commandText = command_text.text;

pub const DepKind = manifest.DepKind;
pub const isSafeName = manifest.isSafeName;
pub const Dir = store.Dir;
pub const TargetTriple = manifest.TargetTriple;

/// Builds a `TargetTriple` from caller-supplied `(backend, os_opt, arch_opt)`, delegating
/// to the single host OS/arch owner in `target_triple.zig` (#953 R5).
pub const tripleFor = target_triple.tripleFor;

pub const MAX_MANIFEST_BYTES: usize = 4 * 1024 * 1024;
pub const MAX_LOCKFILE_BYTES: usize = manifest.lock_max_bytes;

pub const LookupError = error{
    /// `<project_dir>/.quickpack/` does not exist -> run `qpk install`.
    StoreMissing,
    /// Package or its resolved library file is missing from `.quickpack/` -> run `qpk install`.
    NotInstalled,
    /// No entrypoint matches `endpoint` for the package -> run `qpk install`.
    EntrypointNotFound,
    /// Symlink, directory, absolute path, or `..` traversal attempted to escape containment.
    PathEscape,
    /// Invalid package or endpoint identifier.
    InvalidName,
    /// `quickpack.lock` does not exist -> run `qpk lock && qpk install`.
    LockfileMissing,
    /// `quickpack.lock` is legacy v1/v2/v3 -> run `qpk lock && qpk install`.
    LegacyLockfile,
    /// `quickpack.lock` was written by an earlier per-device v4 qpk -> run `qpk lock`.
    LockFromEarlierQpk,
    /// `quickpack.lock` is unreadable, non-regular, or malformed YAML.
    LockfileMalformed,
    /// `quickpack.yaml` is missing, unreadable, non-regular, or malformed YAML.
    ManifestMalformed,
    /// `quickpack.lock` v4 has no section matching the resolved `(backend, os, arch)` triple -> run `qpk lock && qpk install`.
    LockSectionMissing,
    /// Project manifest (`quickpack.yaml`, patches, or adapters) drifted from lock -> run `qpk lock && qpk install`.
    ResolutionDrift,
    /// Interrupted `qpk` transaction (`pending`/`journal`) detected -> run `qpk recover`.
    RecoveryRequired,
    IoFailed,
    FileTooBig,
    OutOfMemory,
};

pub const InstalledPackage = struct {
    kind: DepKind,
    name: []u8,
    root_path: []u8,
    dir: store.Dir,

    pub fn deinit(self: *InstalledPackage, a: Allocator) void {
        self.dir.close();
        a.free(self.name);
        a.free(self.root_path);
        self.* = undefined;
    }
};

pub const ResolvedEntrypoint = struct {
    kind: DepKind,
    /// Owning package root directory (`<project_dir>/.quickpack/<kind>/<name>`),
    /// e.g. for locating `<package_dir>/recipes/` in one call.
    package_dir: []u8,
    /// Contained regular library path (`<package_dir>/<rel_library>`).
    library_path: []u8,
    symbol: ?[]u8 = null,
    shutdown_symbol: ?[]u8 = null,

    pub fn deinit(self: *ResolvedEntrypoint, a: Allocator) void {
        a.free(self.package_dir);
        a.free(self.library_path);
        if (self.symbol) |s| a.free(s);
        if (self.shutdown_symbol) |s| a.free(s);
        self.* = undefined;
    }
};

pub const LockCheckResult = struct {
    section_key: []u8,
    backend: []u8,
    /// The number of packages in the section: with none, a project needs no `.quickpack/`.
    packages: usize,

    pub fn deinit(self: *LockCheckResult, a: Allocator) void {
        a.free(self.section_key);
        a.free(self.backend);
        self.* = undefined;
    }
};

pub const OptionalWeight = struct {
    name: []u8,
    source: []u8,
    size: ?[]u8 = null,
    /// Declared size in bytes, from integer `size:` or parsed from human-readable `size:`.
    size_bytes: ?u64 = null,
    /// `null` when declared in root `quickpack.yaml`, or `<model_pkg_name>` when declared
    /// in an installed model package's `quickpack.yaml`.
    declared_by: ?[]u8 = null,
    installed: bool = false,
    matches_endpoint: bool = true,

    pub fn deinit(self: *OptionalWeight, a: Allocator) void {
        a.free(self.name);
        a.free(self.source);
        if (self.size) |s| a.free(s);
        if (self.declared_by) |d| a.free(d);
        self.* = undefined;
    }
};

/// Frees a slice of `OptionalWeight` returned by `listOptionalWeights`.
pub fn freeOptionalWeights(a: Allocator, items: []OptionalWeight) void {
    for (items) |*item| item.deinit(a);
    a.free(items);
}

/// What to do about an error. Prints with `{f}`.
pub const Hint = union(enum) {
    run: command_text.Text,
    text: []const u8,

    pub fn format(self: Hint, w: *std.Io.Writer) std.Io.Writer.Error!void {
        switch (self) {
            .run => |commands| try w.print("run {f}", .{commands}),
            .text => |words| try w.writeAll(words),
        }
    }
};

/// The hint for a `LookupError`, for the packages of the project or for the user's own.
pub fn errorHintFor(err: anyerror, scope: Scope) Hint {
    return switch (err) {
        error.StoreMissing,
        error.NotInstalled,
        error.EntrypointNotFound,
        => .{ .run = command_text.text(scope, &.{.{ .id = .install }}) },
        error.LockFromEarlierQpk => .{ .run = command_text.text(scope, &.{.{ .id = .lock }}) },
        error.LockfileMissing,
        error.LegacyLockfile,
        error.LockSectionMissing,
        error.ResolutionDrift,
        => .{ .run = command_text.text(scope, &.{ .{ .id = .lock }, .{ .id = .install } }) },
        error.RecoveryRequired => .{ .run = command_text.text(scope, &.{.{ .id = .recover }}) },
        else => .{ .text = "check project manifest and `.quickpack/` integrity" },
    };
}

/// Frees a slice of owned strings returned by lookup helpers such as `projectBackends`.
pub fn freeStringSlice(a: Allocator, items: [][]u8) void {
    for (items) |s| a.free(s);
    a.free(items);
}

fn normalizedProjectDir(a: Allocator, project_dir: []const u8) Allocator.Error![]u8 {
    const trimmed = std.mem.trimEnd(u8, project_dir, "/");
    if (trimmed.len == 0) {
        if (project_dir.len > 0 and project_dir[0] == '/') return a.dupe(u8, "/");
        return a.dupe(u8, ".");
    }
    return a.dupe(u8, trimmed);
}

fn normalizedStoreRoot(a: Allocator, project_dir: []const u8) Allocator.Error![]u8 {
    const trimmed = std.mem.trimEnd(u8, project_dir, "/");
    if (trimmed.len == 0) {
        if (project_dir.len > 0 and project_dir[0] == '/') {
            return std.fmt.allocPrint(a, "/{s}", .{manifest.STORE_DIR});
        }
        return a.dupe(u8, manifest.STORE_DIR);
    }
    if (std.mem.eql(u8, trimmed, ".")) {
        return a.dupe(u8, manifest.STORE_DIR);
    }
    return std.fmt.allocPrint(a, "{s}/{s}", .{ trimmed, manifest.STORE_DIR });
}

fn lessThanOwnedStr(_: void, lhs: []u8, rhs: []u8) bool {
    return std.mem.order(u8, lhs, rhs) == .lt;
}

fn mapStoreOpenErr(err: store.OpenError) LookupError {
    return switch (err) {
        error.NotInstalled => error.NotInstalled,
        error.PathEscape => error.PathEscape,
        error.IoFailed => error.IoFailed,
    };
}

fn openProjectDir(a: Allocator, project_dir: []const u8, missing_err: LookupError) LookupError!store.Dir {
    const trimmed = std.mem.trimEnd(u8, project_dir, "/");
    const use_path: []const u8 = if (trimmed.len == 0)
        (if (project_dir.len > 0 and project_dir[0] == '/') "/" else ".")
    else
        trimmed;
    return store.Dir.openPath(a, use_path) catch |err| switch (err) {
        error.NotInstalled => missing_err,
        error.PathEscape => error.PathEscape,
        error.IoFailed => error.IoFailed,
    };
}

/// Single thin adapter delegating all `lookup.zig` read-locking, pending-recovery checks,
/// and unlocked mid-read retries (on both ok and error results) to `project_lock.readScoped`.
fn readProjectScoped(
    comptime T: type,
    a: Allocator,
    project_dir: []const u8,
    missing_err: LookupError,
    ctx: anytype,
    comptime readFn: fn (@TypeOf(ctx), Allocator, *const store.Dir) LookupError!T,
    comptime deinitFn: ?fn (*T, Allocator) void,
) LookupError!T {
    var proj_dir = try openProjectDir(a, project_dir, missing_err);
    defer proj_dir.close();

    const Adapter = struct {
        proj_dir: *const store.Dir,
        inner: @TypeOf(ctx),

        fn call(self: @This(), alloc: Allocator) LookupError!T {
            return readFn(self.inner, alloc, self.proj_dir);
        }
    };
    return project_lock.readScoped(
        T,
        LookupError,
        a,
        proj_dir.fd,
        project_lock.DEFAULT_HISTORY_REL,
        project_lock.DEFAULT_HISTORY_REL,
        null,
        // `errorHintFor` names it, with the scope.
        null,
        Adapter{ .proj_dir = &proj_dir, .inner = ctx },
        Adapter.call,
        deinitFn,
    );
}

fn deinitStringSlicePtr(s: *[][]u8, a: Allocator) void {
    freeStringSlice(a, s.*);
}

fn deinitOptionalEntrypointPtr(ep: *?ResolvedEntrypoint, a: Allocator) void {
    if (ep.*) |*v| v.deinit(a);
}

fn deinitOptionalWeightsPtr(ws: *[]OptionalWeight, a: Allocator) void {
    freeOptionalWeights(a, ws.*);
}

fn readOptionalProjectManifest(a: Allocator, proj_dir: *const store.Dir) LookupError!?manifest.Manifest {
    const text = proj_dir.readRegular(manifest.MANIFEST_FILE, MAX_MANIFEST_BYTES) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        error.NotInstalled => return null,
        error.FileTooBig => return error.FileTooBig,
        error.PathEscape => return error.PathEscape,
        error.IoFailed => return error.IoFailed,
    };
    defer a.free(text);
    return manifest.Manifest.parseFromYaml(a, text) catch |err| switch (err) {
        error.OutOfMemory => error.OutOfMemory,
        else => error.ManifestMalformed,
    };
}

fn readLockfileV5(a: Allocator, proj_dir: *const store.Dir) LookupError!manifest.Lockfile {
    const text = proj_dir.readRegular(manifest.LOCK_FILE, MAX_LOCKFILE_BYTES) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        error.NotInstalled => return error.LockfileMissing,
        error.FileTooBig => return error.FileTooBig,
        error.PathEscape => return error.PathEscape,
        error.IoFailed => return error.IoFailed,
    };
    defer a.free(text);

    return lock_reader.parseBytes(a, text, .{
        .command = "",
        .scope = null,
        .missing = .refuse,
        .legacy_v1 = .refuse,
        .earlier_v4 = .refuse,
        .v4 = .refuse,
    }) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        error.LegacyLockfile => return error.LegacyLockfile,
        error.LockFromEarlierQpk => return error.LockFromEarlierQpk,
        else => return error.LockfileMalformed,
    };
}

/// The lock of the project, or an empty one if there is no file.
fn readLockIfPresent(a: Allocator, proj_dir: *const store.Dir) LookupError!lock_reader.Read {
    return lock_reader.read(a, proj_dir.fd, manifest.LOCK_FILE, manifest.LOCK_FILE, .{
        .command = "",
        .scope = null,
        .missing = .empty,
        .legacy_v1 = .refuse,
        .earlier_v4 = .refuse,
        .v4 = .refuse,
    }) catch |err| switch (err) {
        error.OutOfMemory => error.OutOfMemory,
        error.LegacyLockfile => error.LegacyLockfile,
        error.LockFromEarlierQpk => error.LockFromEarlierQpk,
        error.LockfileMalformed => error.LockfileMalformed,
        else => error.IoFailed,
    };
}

fn validateLibraryRelPath(rel: []const u8) LookupError!void {
    if (rel.len == 0) return error.PathEscape;
    if (rel[0] == '/' or rel[rel.len - 1] == '/') return error.PathEscape;
    var it = std.mem.splitScalar(u8, rel, '/');
    while (it.next()) |seg| {
        if (seg.len == 0 or std.mem.eql(u8, seg, ".") or std.mem.eql(u8, seg, "..")) {
            return error.PathEscape;
        }
    }
}

/// Returns `<project_dir>/.quickpack/backends` through `store.kindPath` (single path owner).
pub fn backendSearchDir(a: Allocator, project_dir: []const u8) Allocator.Error![]u8 {
    const store_root = try normalizedStoreRoot(a, project_dir);
    defer a.free(store_root);
    return store.kindPath(a, store_root, .backend);
}

/// Opens an installed package `<project_dir>/.quickpack/<kind>/<name>` read-only through
/// `store.Store` (`fsopen` containment rejects symlink escapes fail-closed).
pub fn resolvePackage(
    a: Allocator,
    io: std.Io,
    project_dir: []const u8,
    kind: DepKind,
    name: []const u8,
) LookupError!InstalledPackage {
    _ = io;
    if (!manifest.isSafeName(name)) return error.InvalidName;
    const Ctx = struct { project_dir: []const u8, kind: DepKind, name: []const u8 };
    return readProjectScoped(
        InstalledPackage,
        a,
        project_dir,
        error.StoreMissing,
        Ctx{ .project_dir = project_dir, .kind = kind, .name = name },
        struct {
            fn read(ctx: Ctx, alloc: Allocator, _: *const store.Dir) LookupError!InstalledPackage {
                var opened_st = try store.Store.openOptional(alloc, ctx.project_dir, .live);
                defer opened_st.deinit(alloc);
                const st = switch (opened_st) {
                    .ok => |*s| s,
                    .missing => return error.StoreMissing,
                    .wrong_type => return error.PathEscape,
                    .unreadable => return error.IoFailed,
                };

                var opened_dir = try st.openPackage(ctx.kind, ctx.name);
                var dir = switch (opened_dir) {
                    .ok => |d| d,
                    .missing => |*issue| {
                        issue.deinit(alloc);
                        return error.NotInstalled;
                    },
                    .wrong_type => |*issue| {
                        issue.deinit(alloc);
                        return error.PathEscape;
                    },
                    .unreadable => |*issue| {
                        issue.deinit(alloc);
                        return error.IoFailed;
                    },
                };
                errdefer dir.close();

                const owned_name = try alloc.dupe(u8, ctx.name);
                errdefer alloc.free(owned_name);
                const root_path = try store.packagePath(alloc, st.root_path, ctx.kind, ctx.name);
                errdefer alloc.free(root_path);
                return .{
                    .kind = ctx.kind,
                    .name = owned_name,
                    .root_path = root_path,
                    .dir = dir,
                };
            }
        }.read,
        InstalledPackage.deinit,
    );
}

fn listPackagesUnlocked(
    a: Allocator,
    project_dir: []const u8,
    kind: DepKind,
) LookupError![][]u8 {
    var opened_st = try store.Store.openOptional(a, project_dir, .live);
    defer opened_st.deinit(a);
    const st = switch (opened_st) {
        .ok => |*s| s,
        .missing => return error.StoreMissing,
        .wrong_type => return error.PathEscape,
        .unreadable => return error.IoFailed,
    };

    var opened_kind = try st.openKind(kind);
    defer opened_kind.deinit(a);
    const kind_dir = switch (opened_kind) {
        .ok => |*d| d,
        .missing => return a.alloc([]u8, 0),
        .wrong_type => return error.PathEscape,
        .unreadable => return error.IoFailed,
    };

    var names: std.ArrayListUnmanaged([]u8) = .empty;
    errdefer {
        for (names.items) |s| a.free(s);
        names.deinit(a);
    }

    var it = kind_dir.iterate() catch |err| return mapStoreOpenErr(err);
    defer it.deinit();
    while (it.next() catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        else => return error.IoFailed,
    }) |ent| {
        const meta = kind_dir.statChild(ent.name) catch |err| return mapStoreOpenErr(err);
        if (meta.ftype == std.c.S.IFLNK) return error.PathEscape;
        if (meta.ftype != std.c.S.IFDIR) continue;
        if (!manifest.isSafeName(ent.name)) return error.InvalidName;

        var opened_pkg = try st.openPackage(kind, ent.name);
        switch (opened_pkg) {
            .ok => |*d| d.close(),
            .missing => |*issue| {
                issue.deinit(a);
                continue;
            },
            .wrong_type => |*issue| {
                issue.deinit(a);
                return error.PathEscape;
            },
            .unreadable => |*issue| {
                issue.deinit(a);
                return error.IoFailed;
            },
        }
        const dup = try a.dupe(u8, ent.name);
        errdefer a.free(dup);
        try names.append(a, dup);
    }

    std.mem.sort([]u8, names.items, {}, lessThanOwnedStr);
    return names.toOwnedSlice(a);
}

pub fn listPackages(
    a: Allocator,
    io: std.Io,
    project_dir: []const u8,
    kind: DepKind,
) LookupError![][]u8 {
    _ = io;
    const Ctx = struct { project_dir: []const u8, kind: DepKind };
    return readProjectScoped(
        [][]u8,
        a,
        project_dir,
        error.StoreMissing,
        Ctx{ .project_dir = project_dir, .kind = kind },
        struct {
            fn read(ctx: Ctx, alloc: Allocator, _: *const store.Dir) LookupError![][]u8 {
                return listPackagesUnlocked(alloc, ctx.project_dir, ctx.kind);
            }
        }.read,
        deinitStringSlicePtr,
    );
}

/// Lists the installed weight packs that can be a model of their own, in sorted order. A weight that
/// another installed weight pack names as its dependency is a part of that pack, so it is left out.
/// Caller frees with `freeStringSlice`.
pub fn listModelWeights(a: Allocator, project_dir: []const u8) LookupError![][]u8 {
    const Ctx = struct { project_dir: []const u8 };
    return readProjectScoped(
        [][]u8,
        a,
        project_dir,
        error.StoreMissing,
        Ctx{ .project_dir = project_dir },
        struct {
            fn read(ctx: Ctx, alloc: Allocator, proj_dir: *const store.Dir) LookupError![][]u8 {
                const all = try listPackagesUnlocked(alloc, ctx.project_dir, .weight);
                defer freeStringSlice(alloc, all);
                var lf_read = try readLockIfPresent(alloc, proj_dir);
                defer lf_read.deinit(alloc);

                var models: std.ArrayListUnmanaged([]u8) = .empty;
                errdefer {
                    for (models.items) |s| alloc.free(s);
                    models.deinit(alloc);
                }
                next: for (all) |name| {
                    for (lf_read.lock.sections.items) |*sec| {
                        if (sec.weightPackThatNeeds(name) != null) continue :next;
                    }
                    const dup = try alloc.dupe(u8, name);
                    errdefer alloc.free(dup);
                    try models.append(alloc, dup);
                }
                return models.toOwnedSlice(alloc);
            }
        }.read,
        deinitStringSlicePtr,
    );
}

/// Lists installed packages under `<project_dir>/.quickpack/<kind>/` whose effective manifest
/// (or consumer `quickpack.yaml` override) declares a matching entrypoint for `endpoint`, in
/// sorted order. Packages with no matching entrypoint for `endpoint` are skipped; symlink
/// escapes and malformed manifests fail closed. A package whose entrypoint library has not
/// been built yet stays in the returned list so selecting it reports `error.NotInstalled`
/// instead of silently falling back. `arch` is the architecture of the lock section that
/// `checkLock` checks. Caller frees with `freeStringSlice`.
pub fn listEntrypointPackages(
    a: Allocator,
    io: std.Io,
    project_dir: []const u8,
    kind: DepKind,
    endpoint: []const u8,
    arch: []const u8,
) LookupError![][]u8 {
    if (!manifest.isSafeEndpointName(endpoint)) return error.InvalidName;
    const Ctx = struct { io: std.Io, project_dir: []const u8, kind: DepKind, endpoint: []const u8, arch: []const u8 };
    return readProjectScoped(
        [][]u8,
        a,
        project_dir,
        error.StoreMissing,
        Ctx{ .io = io, .project_dir = project_dir, .kind = kind, .endpoint = endpoint, .arch = arch },
        struct {
            fn read(ctx: Ctx, alloc: Allocator, proj_dir: *const store.Dir) LookupError![][]u8 {
                return listEntrypointPackagesInScope(alloc, ctx.io, ctx.project_dir, proj_dir, ctx.kind, ctx.endpoint, ctx.arch);
            }
        }.read,
        deinitStringSlicePtr,
    );
}

fn listEntrypointPackagesInScope(
    a: Allocator,
    io: std.Io,
    project_dir: []const u8,
    proj_dir: *const store.Dir,
    kind: DepKind,
    endpoint: []const u8,
    arch: []const u8,
) LookupError![][]u8 {
    const all_names = try listPackagesUnlocked(a, project_dir, kind);
    defer freeStringSlice(a, all_names);
    if (all_names.len == 0) return a.alloc([]u8, 0);

    var proj_manifest_opt = try readOptionalProjectManifest(a, proj_dir);
    defer if (proj_manifest_opt) |*pm| pm.deinit();

    var lf_read = try readLockIfPresent(a, proj_dir);
    defer lf_read.deinit(a);
    const lf_ptr: ?*const manifest.Lockfile = if (lf_read.wasPresent()) &lf_read.lock else null;

    var opened_st = try store.Store.openOptional(a, project_dir, .live);
    defer opened_st.deinit(a);
    const st = switch (opened_st) {
        .ok => |*s| s,
        .missing => return error.StoreMissing,
        .wrong_type => return error.PathEscape,
        .unreadable => return error.IoFailed,
    };

    const os_name = backend_catalog.osNameFromTag(builtin.os.tag);
    const section_key = dep_manifest.sectionKeyForBackend(lf_ptr, endpoint, os_name, arch);
    var matched: std.ArrayListUnmanaged([]u8) = .empty;
    errdefer {
        for (matched.items) |s| a.free(s);
        matched.deinit(a);
    }

    for (all_names) |name| {
        var opened_pkg = try st.openPackage(kind, name);
        var pkg_dir = switch (opened_pkg) {
            .ok => |d| d,
            .missing => |*issue| {
                issue.deinit(a);
                continue;
            },
            .wrong_type => |*issue| {
                issue.deinit(a);
                return error.PathEscape;
            },
            .unreadable => |*issue| {
                issue.deinit(a);
                return error.IoFailed;
            },
        };
        defer pkg_dir.close();

        const dep_opt: ?*const manifest.DepSpec = if (proj_manifest_opt) |*pm| pm.findDepConst(name) else null;
        const ref = dep_manifest.findPackageRef(lf_ptr, section_key, dep_opt, name);
        var ep_opt = dep_manifest.loadDepEntrypoint(a, io, dep_opt, &pkg_dir, endpoint, os_name, ref) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            error.FileTooBig => return error.FileTooBig,
            error.PathEscape => return error.PathEscape,
            error.IoFailed => return error.IoFailed,
            else => return error.ManifestMalformed,
        };
        if (ep_opt) |*ep| {
            ep.deinit(a);
            const dup = try a.dupe(u8, name);
            errdefer a.free(dup);
            try matched.append(a, dup);
        }
    }

    return matched.toOwnedSlice(a);
}

/// Resolves an entrypoint declared directly in `<project_dir>/quickpack.yaml` (the root
/// package itself, e.g. when running `qsrv` inside a checked-out `kind: model` package).
/// - Returns `null` when `quickpack.yaml` is absent, does not match `required_kind` /
///   `expected_name`, or declares no entrypoint matching `endpoint`.
/// - When an entrypoint matches, validates `spec.library` as a contained regular file under
///   `project_dir` (`error.NotInstalled` if absent, `error.PathEscape` on symlink/traversal/dir).
pub fn resolveRootEntrypoint(
    a: Allocator,
    io: std.Io,
    project_dir: []const u8,
    required_kind: ?DepKind,
    expected_name: ?[]const u8,
    endpoint: []const u8,
) LookupError!?ResolvedEntrypoint {
    _ = io;
    if (!manifest.isSafeEndpointName(endpoint)) return error.InvalidName;
    if (expected_name) |n| {
        if (!manifest.isSafeName(n)) return error.InvalidName;
    }
    const Ctx = struct {
        project_dir: []const u8,
        required_kind: ?DepKind,
        expected_name: ?[]const u8,
        endpoint: []const u8,
    };
    return readProjectScoped(
        ?ResolvedEntrypoint,
        a,
        project_dir,
        error.StoreMissing,
        Ctx{
            .project_dir = project_dir,
            .required_kind = required_kind,
            .expected_name = expected_name,
            .endpoint = endpoint,
        },
        struct {
            fn read(ctx: Ctx, alloc: Allocator, proj_dir: *const store.Dir) LookupError!?ResolvedEntrypoint {
                return resolveRootEntrypointInScope(alloc, ctx.project_dir, proj_dir, ctx.required_kind, ctx.expected_name, ctx.endpoint);
            }
        }.read,
        deinitOptionalEntrypointPtr,
    );
}

fn resolveRootEntrypointInScope(
    a: Allocator,
    project_dir: []const u8,
    proj_dir: *const store.Dir,
    required_kind: ?DepKind,
    expected_name: ?[]const u8,
    endpoint: []const u8,
) LookupError!?ResolvedEntrypoint {
    var m = (try readOptionalProjectManifest(a, proj_dir)) orelse return null;
    defer m.deinit();

    if (required_kind) |rk| {
        if (m.package_kind != rk) return null;
    }
    if (expected_name) |want| {
        if (m.name.len == 0 or !std.mem.eql(u8, m.name, want)) return null;
    }

    const spec = manifest.resolveDepEntrypoint(null, &m, endpoint) orelse return null;
    var ep = spec.cloneResolved(a, backend_catalog.osNameFromTag(builtin.os.tag)) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        else => return error.ManifestMalformed,
    };
    defer ep.deinit(a);

    try validateLibraryRelPath(ep.library);
    const lib_fd = proj_dir.openTreeFile(ep.library) catch |err| return mapStoreOpenErr(err);
    _ = std.c.close(lib_fd);

    const package_dir = try normalizedProjectDir(a, project_dir);
    errdefer a.free(package_dir);
    const library_path = if (std.mem.eql(u8, package_dir, "/"))
        try std.fmt.allocPrint(a, "/{s}", .{ep.library})
    else
        try std.fmt.allocPrint(a, "{s}/{s}", .{ package_dir, ep.library });
    errdefer a.free(library_path);
    const symbol = if (ep.symbol) |s| try a.dupe(u8, s) else null;
    errdefer if (symbol) |s| a.free(s);
    const shutdown_symbol = if (ep.shutdown_symbol) |s| try a.dupe(u8, s) else null;

    return .{
        .kind = m.package_kind orelse .model,
        .package_dir = package_dir,
        .library_path = library_path,
        .symbol = symbol,
        .shutdown_symbol = shutdown_symbol,
    };
}

/// Resolves an installed package's active entrypoint for `endpoint` to load into this process.
/// - Checks `<project_dir>/quickpack.yaml` first when its `package.name` equals `name` and
///   it declares a matching entrypoint.
/// - Otherwise reads optional `<project_dir>/quickpack.yaml` for consumer overrides and
///   declared `DepKind`, and opens `<project_dir>/.quickpack/<kind>/<name>` under `fsopen`
///   containment.
/// - Delegates entrypoint selection to the canonical selector (`dep_manifest.loadDepEntrypoint` ->
///   `manifest.resolveDepEntrypointWithSource` / `manifest.resolveDepEntrypoint`, #786/#839).
/// - Requires `spec.library` to exist as a regular file contained under `package_dir` with no
///   symlink escape (`error.NotInstalled` if absent, `error.PathEscape` on symlink/traversal/dir).
/// - `arch` is the architecture of the lock section that `checkLock` checks.
pub fn resolveEntrypoint(
    a: Allocator,
    io: std.Io,
    project_dir: []const u8,
    name: []const u8,
    endpoint: []const u8,
    arch: []const u8,
) LookupError!ResolvedEntrypoint {
    if (!manifest.isSafeName(name)) return error.InvalidName;
    if (!manifest.isSafeEndpointName(endpoint)) return error.InvalidName;
    const Ctx = struct { io: std.Io, project_dir: []const u8, name: []const u8, endpoint: []const u8, arch: []const u8 };
    return readProjectScoped(
        ResolvedEntrypoint,
        a,
        project_dir,
        error.StoreMissing,
        Ctx{ .io = io, .project_dir = project_dir, .name = name, .endpoint = endpoint, .arch = arch },
        struct {
            fn read(ctx: Ctx, alloc: Allocator, proj_dir: *const store.Dir) LookupError!ResolvedEntrypoint {
                var proj_manifest_opt = try readOptionalProjectManifest(alloc, proj_dir);
                defer if (proj_manifest_opt) |*pm| pm.deinit();

                var root_matched_without_endpoint = false;
                if (proj_manifest_opt) |*pm| {
                    if (pm.name.len > 0 and std.mem.eql(u8, pm.name, ctx.name) and pm.entrypoints.count() > 0) {
                        if (try resolveRootEntrypointInScope(alloc, ctx.project_dir, proj_dir, null, ctx.name, ctx.endpoint)) |root_ep| {
                            return root_ep;
                        }
                        root_matched_without_endpoint = true;
                    }
                }

                const dep_opt: ?*const manifest.DepSpec = if (proj_manifest_opt) |*pm| pm.findDepConst(ctx.name) else null;

                var opened_st = try store.Store.openOptional(alloc, ctx.project_dir, .live);
                defer opened_st.deinit(alloc);
                const st = switch (opened_st) {
                    .ok => |*s| s,
                    .missing => return if (root_matched_without_endpoint) error.EntrypointNotFound else error.StoreMissing,
                    .wrong_type => return error.PathEscape,
                    .unreadable => return error.IoFailed,
                };

                var found_kind: DepKind = undefined;
                var pkg_dir: store.Dir = undefined;
                if (dep_opt) |dep| {
                    found_kind = dep.kind;
                    var opened_pkg = try st.openPackage(dep.kind, ctx.name);
                    pkg_dir = switch (opened_pkg) {
                        .ok => |d| d,
                        .missing => |*issue| {
                            issue.deinit(alloc);
                            return error.NotInstalled;
                        },
                        .wrong_type => |*issue| {
                            issue.deinit(alloc);
                            return error.PathEscape;
                        },
                        .unreadable => |*issue| {
                            issue.deinit(alloc);
                            return error.IoFailed;
                        },
                    };
                } else {
                    var opened = false;
                    for (DepKind.ALL) |k| {
                        var opened_pkg = try st.openPackage(k, ctx.name);
                        switch (opened_pkg) {
                            .ok => |d| {
                                found_kind = k;
                                pkg_dir = d;
                                opened = true;
                                break;
                            },
                            .missing => |*issue| {
                                issue.deinit(alloc);
                                continue;
                            },
                            .wrong_type => |*issue| {
                                issue.deinit(alloc);
                                return error.PathEscape;
                            },
                            .unreadable => |*issue| {
                                issue.deinit(alloc);
                                return error.IoFailed;
                            },
                        }
                    }
                    if (!opened) return error.NotInstalled;
                }
                defer pkg_dir.close();

                var lf_read = try readLockIfPresent(alloc, proj_dir);
                defer lf_read.deinit(alloc);
                const lf_ptr: ?*const manifest.Lockfile = if (lf_read.wasPresent()) &lf_read.lock else null;

                const os_name = backend_catalog.osNameFromTag(builtin.os.tag);
                const section_key = dep_manifest.sectionKeyForBackend(lf_ptr, ctx.endpoint, os_name, ctx.arch);
                const ref = dep_manifest.findPackageRef(lf_ptr, section_key, dep_opt, ctx.name);
                var ep = (dep_manifest.loadDepEntrypoint(alloc, ctx.io, dep_opt, &pkg_dir, ctx.endpoint, os_name, ref) catch |err| switch (err) {
                    error.OutOfMemory => return error.OutOfMemory,
                    error.FileTooBig => return error.FileTooBig,
                    error.PathEscape => return error.PathEscape,
                    error.NotInstalled => return error.NotInstalled,
                    error.IoFailed => return error.IoFailed,
                    else => return error.ManifestMalformed,
                }) orelse return error.EntrypointNotFound;
                defer ep.deinit(alloc);

                try validateLibraryRelPath(ep.library);
                const lib_fd = pkg_dir.openTreeFile(ep.library) catch |err| return mapStoreOpenErr(err);
                _ = std.c.close(lib_fd);

                const package_dir = try store.packagePath(alloc, st.root_path, found_kind, ctx.name);
                errdefer alloc.free(package_dir);
                const library_path = try std.fmt.allocPrint(alloc, "{s}/{s}", .{ package_dir, ep.library });
                errdefer alloc.free(library_path);
                const symbol = if (ep.symbol) |s| try alloc.dupe(u8, s) else null;
                errdefer if (symbol) |s| alloc.free(s);
                const shutdown_symbol = if (ep.shutdown_symbol) |s| try alloc.dupe(u8, s) else null;

                return .{
                    .kind = found_kind,
                    .package_dir = package_dir,
                    .library_path = library_path,
                    .symbol = symbol,
                    .shutdown_symbol = shutdown_symbol,
                };
            }
        }.read,
        ResolvedEntrypoint.deinit,
    );
}

/// The backends that `<project_dir>/quickpack.yaml` names, for a project that has a readable lock.
/// The lock lists them too, but no fingerprint covers that list (#2077).
/// Caller frees with `freeStringSlice`.
pub fn projectBackends(
    a: Allocator,
    io: std.Io,
    project_dir: []const u8,
) LookupError![][]u8 {
    _ = io;
    return readProjectScoped(
        [][]u8,
        a,
        project_dir,
        error.LockfileMissing,
        {},
        struct {
            fn read(_: void, alloc: Allocator, proj_dir: *const store.Dir) LookupError![][]u8 {
                var lf = try readLockfileV5(alloc, proj_dir);
                lf.deinit();
                var m = (try readOptionalProjectManifest(alloc, proj_dir)) orelse return error.ManifestMalformed;
                defer m.deinit();
                return m.providedBackendsAlloc(alloc);
            }
        }.read,
        deinitStringSlicePtr,
    );
}

/// Validates `<project_dir>/quickpack.lock` (v4) against `<project_dir>/quickpack.yaml`
/// and `triple` (`backend/os/arch`) without mutating disk, reading `.quickpack/`, or
/// consulting process CWD (#953):
/// - Refuses missing (`LockfileMissing`), legacy v1/v2/v3 (`LegacyLockfile`), earlier
///   per-device v4 (`LockFromEarlierQpk`), and malformed (`LockfileMalformed`) lockfiles.
/// - Selects the active section via the single owner `manifest.Lockfile.sectionFor(triple)`.
/// - Verifies the per-section `"qpk-resolution-v4"` fingerprint via `LockSection.checkFingerprintInDir`
///   anchored on `proj_dir.fd`.
pub fn checkLock(
    a: Allocator,
    io: std.Io,
    project_dir: []const u8,
    triple: TargetTriple,
) LookupError!LockCheckResult {
    _ = io;
    if (!manifest.isSafeEndpointName(triple.backend)) return error.InvalidName;
    if (triple.os.len == 0 or triple.arch.len == 0) return error.InvalidName;
    const Ctx = struct { triple: TargetTriple };
    return readProjectScoped(
        LockCheckResult,
        a,
        project_dir,
        error.LockfileMissing,
        Ctx{ .triple = triple },
        struct {
            fn read(ctx: Ctx, alloc: Allocator, proj_dir: *const store.Dir) LookupError!LockCheckResult {
                var lf = try readLockfileV5(alloc, proj_dir);
                defer lf.deinit();

                var m = (try readOptionalProjectManifest(alloc, proj_dir)) orelse return error.ManifestMalformed;
                defer m.deinit();

                const sec = lf.sectionFor(ctx.triple) orelse return error.LockSectionMissing;

                if (sec.resolution == null) return error.ResolutionDrift;
                for (sec.entries.items) |*e| {
                    _ = lock_reader.requirePin(e, null) catch return error.LockfileMalformed;
                }

                const match_opt = sec.checkFingerprintInDir(alloc, &m, proj_dir.fd, null) catch |err| switch (err) {
                    error.OutOfMemory => return error.OutOfMemory,
                    error.IncompleteResolution => return error.ResolutionDrift,
                    error.PathEscape => return error.PathEscape,
                    error.TooLarge => return error.FileTooBig,
                    error.NotFound, error.NotRegular, error.InvalidAdapter, error.DuplicateDependency => return error.ResolutionDrift,
                    else => return error.IoFailed,
                };
                if (match_opt == null) return error.ResolutionDrift;

                const section_key = try alloc.dupe(u8, sec.key);
                errdefer alloc.free(section_key);
                return .{ .section_key = section_key, .backend = try alloc.dupe(u8, sec.backend), .packages = sec.entries.items.len };
            }
        }.read,
        LockCheckResult.deinit,
    );
}

fn checkWeightInstalled(
    a: Allocator,
    st_opt: ?*const store.Store,
    name: []const u8,
) LookupError!bool {
    const st = st_opt orelse return false;
    var opened = try st.openPackage(.weight, name);
    defer opened.deinit(a);
    return switch (opened) {
        .ok => true,
        .missing => false,
        .wrong_type => error.PathEscape,
        .unreadable => error.IoFailed,
    };
}

fn appendWeightsFromManifest(
    a: Allocator,
    m: *const manifest.Manifest,
    declared_by: ?[]const u8,
    optional_only: bool,
    filter_name: ?[]const u8,
    active_endpoint: ?[]const u8,
    st_opt: ?*const store.Store,
    seen_names: *std.ArrayListUnmanaged([]u8),
    out: *std.ArrayListUnmanaged(OptionalWeight),
) LookupError!void {
    for (m.deps.items) |*dep| {
        if (dep.kind != .weight) continue;
        if (filter_name) |want| {
            if (!std.mem.eql(u8, dep.name, want)) continue;
        }
        // Deduplicate by name FIRST so earlier sources (root quickpack.yaml, then sorted models)
        // win even when the winning declaration is filtered out by optional_only or active_endpoint.
        var duplicate = false;
        for (seen_names.items) |existing| {
            if (std.mem.eql(u8, existing, dep.name)) {
                duplicate = true;
                break;
            }
        }
        if (duplicate) continue;

        {
            const seen_dup = try a.dupe(u8, dep.name);
            errdefer a.free(seen_dup);
            try seen_names.append(a, seen_dup);
        }

        if (optional_only and !dep.optional) continue;
        const matches_ep = if (active_endpoint) |ep| dep.matchesEndpoint(ep) else true;
        if (optional_only and !matches_ep) continue;

        const is_installed = try checkWeightInstalled(a, st_opt, dep.name);
        const name_d = try a.dupe(u8, dep.name);
        errdefer a.free(name_d);
        const src_d = try dep.formatSourceDisplayAlloc(a);
        errdefer a.free(src_d);
        const sz_d = if (dep.size) |s| try a.dupe(u8, s) else null;
        errdefer if (sz_d) |s| a.free(s);
        const sz_bytes = dep.size_bytes orelse if (dep.size) |s| manifest.parseHumanSizeBytes(s) else null;
        const decl_d = if (declared_by) |d| try a.dupe(u8, d) else null;
        errdefer if (decl_d) |d| a.free(d);
        try out.append(a, .{
            .name = name_d,
            .source = src_d,
            .size = sz_d,
            .size_bytes = sz_bytes,
            .declared_by = decl_d,
            .installed = is_installed,
            .matches_endpoint = matches_ep,
        });
    }
}

fn collectDeclaredWeights(
    a: Allocator,
    project_dir: []const u8,
    engine_pkg_dir: ?[]const u8,
    optional_only: bool,
    filter_name: ?[]const u8,
    active_endpoint: ?[]const u8,
) LookupError![]OptionalWeight {
    const Ctx = struct {
        project_dir: []const u8,
        engine_pkg_dir: ?[]const u8,
        optional_only: bool,
        filter_name: ?[]const u8,
        active_endpoint: ?[]const u8,
    };
    return readProjectScoped(
        []OptionalWeight,
        a,
        project_dir,
        error.StoreMissing,
        Ctx{
            .project_dir = project_dir,
            .engine_pkg_dir = engine_pkg_dir,
            .optional_only = optional_only,
            .filter_name = filter_name,
            .active_endpoint = active_endpoint,
        },
        struct {
            fn read(ctx: Ctx, alloc: Allocator, proj_dir: *const store.Dir) LookupError![]OptionalWeight {
                return collectDeclaredWeightsInScope(alloc, ctx.project_dir, proj_dir, ctx.engine_pkg_dir, ctx.optional_only, ctx.filter_name, ctx.active_endpoint);
            }
        }.read,
        deinitOptionalWeightsPtr,
    );
}

fn collectDeclaredWeightsInScope(
    a: Allocator,
    project_dir: []const u8,
    proj_dir: *const store.Dir,
    engine_pkg_dir: ?[]const u8,
    optional_only: bool,
    filter_name: ?[]const u8,
    active_endpoint: ?[]const u8,
) LookupError![]OptionalWeight {
    var opened_st = try store.Store.openOptional(a, project_dir, .live);
    defer opened_st.deinit(a);
    const st_opt: ?*const store.Store = switch (opened_st) {
        .ok => |*s| s,
        .missing => null,
        .wrong_type => return error.PathEscape,
        .unreadable => return error.IoFailed,
    };

    var seen_names: std.ArrayListUnmanaged([]u8) = .empty;
    defer {
        for (seen_names.items) |n| a.free(n);
        seen_names.deinit(a);
    }

    var out: std.ArrayListUnmanaged(OptionalWeight) = .empty;
    errdefer {
        for (out.items) |*item| item.deinit(a);
        out.deinit(a);
    }

    // 1. Root `<project_dir>/quickpack.yaml` always takes precedence on name ties.
    var root_m_opt = try readOptionalProjectManifest(a, proj_dir);
    defer if (root_m_opt) |*rm| rm.deinit();
    if (root_m_opt) |*rm| {
        try appendWeightsFromManifest(a, rm, null, optional_only, filter_name, active_endpoint, st_opt, &seen_names, &out);
    }

    // 2. Explicit `engine_pkg_dir` if provided, otherwise every installed model under `.quickpack/models/`.
    if (engine_pkg_dir) |epd| {
        const trimmed = std.mem.trimEnd(u8, epd, "/");
        var eng_dir = store.Dir.openPath(a, if (trimmed.len == 0) epd else trimmed) catch |err| return mapStoreOpenErr(err);
        defer eng_dir.close();
        var eng_m_opt = try readOptionalProjectManifest(a, &eng_dir);
        defer if (eng_m_opt) |*em| em.deinit();
        if (eng_m_opt) |*em| {
            const base = std.fs.path.basename(trimmed);
            const label: ?[]const u8 = if (base.len > 0 and !std.mem.eql(u8, base, ".")) base else em.name;
            try appendWeightsFromManifest(a, em, label, optional_only, filter_name, active_endpoint, st_opt, &seen_names, &out);
        }
    } else if (st_opt) |st| {
        var opened_kind = try st.openKind(.model);
        defer opened_kind.deinit(a);
        switch (opened_kind) {
            .ok => |*kind_dir| {
                var model_names: std.ArrayListUnmanaged([]u8) = .empty;
                defer {
                    for (model_names.items) |n| a.free(n);
                    model_names.deinit(a);
                }
                {
                    var it = kind_dir.iterate() catch return error.IoFailed;
                    defer it.deinit();
                    while (it.next() catch |err| switch (err) {
                        error.OutOfMemory => return error.OutOfMemory,
                        else => return error.IoFailed,
                    }) |ent| {
                        if (ent.kind != .directory) continue;
                        if (!manifest.isSafeName(ent.name)) continue;
                        const dup_name = try a.dupe(u8, ent.name);
                        errdefer a.free(dup_name);
                        try model_names.append(a, dup_name);
                    }
                }
                std.mem.sort([]u8, model_names.items, {}, struct {
                    fn lessThan(_: void, lhs: []u8, rhs: []u8) bool {
                        return std.mem.lessThan(u8, lhs, rhs);
                    }
                }.lessThan);

                for (model_names.items) |slot_name| {
                    var opened_pkg = try st.openPackage(.model, slot_name);
                    defer opened_pkg.deinit(a);
                    const pkg_dir = switch (opened_pkg) {
                        .ok => |*d| d,
                        .missing => continue,
                        .wrong_type => return error.PathEscape,
                        .unreadable => return error.IoFailed,
                    };
                    var pkg_m_opt = try readOptionalProjectManifest(a, pkg_dir);
                    defer if (pkg_m_opt) |*pm| pm.deinit();
                    if (pkg_m_opt) |*pm| {
                        try appendWeightsFromManifest(a, pm, slot_name, optional_only, filter_name, active_endpoint, st_opt, &seen_names, &out);
                    }
                }
            },
            .missing => {},
            .wrong_type => return error.PathEscape,
            .unreadable => return error.IoFailed,
        }
    }

    std.mem.sort(OptionalWeight, out.items, {}, struct {
        fn lessThan(_: void, lhs: OptionalWeight, rhs: OptionalWeight) bool {
            return std.mem.lessThan(u8, lhs.name, rhs.name);
        }
    }.lessThan);
    return out.toOwnedSlice(a);
}

/// Lists all `optional: true` weight packs declared in `<project_dir>/quickpack.yaml` and
/// `engine_pkg_dir` (or every installed model package under `<project_dir>/.quickpack/models/`
/// when `engine_pkg_dir` is `null`), strictly read-only with zero network access.
/// Deduplicates by name (root manifest wins) and returns entries sorted by `name`.
/// Caller frees with `freeOptionalWeights`.
pub fn listOptionalWeights(
    a: Allocator,
    io: std.Io,
    project_dir: []const u8,
    engine_pkg_dir: ?[]const u8,
    active_endpoint: ?[]const u8,
) LookupError![]OptionalWeight {
    _ = io;
    return collectDeclaredWeights(a, project_dir, engine_pkg_dir, true, null, active_endpoint);
}

/// Finds metadata (`source`, `size`, `declared_by`, `installed`, `matches_endpoint`) for a
/// declared weight pack named `name` (optional or required) in `<project_dir>/quickpack.yaml`
/// and `engine_pkg_dir` (or installed `.quickpack/models/*` when `engine_pkg_dir` is `null`),
/// strictly read-only. Returns `null` if no weight named `name` is declared.
pub fn findDeclaredWeight(
    a: Allocator,
    io: std.Io,
    project_dir: []const u8,
    engine_pkg_dir: ?[]const u8,
    name: []const u8,
    active_endpoint: ?[]const u8,
) LookupError!?OptionalWeight {
    _ = io;
    if (!manifest.isSafeName(name)) return error.InvalidName;
    const found = try collectDeclaredWeights(a, project_dir, engine_pkg_dir, false, name, active_endpoint);
    defer a.free(found);
    if (found.len == 0) return null;
    for (found[1..]) |*extra| extra.deinit(a);
    return found[0];
}

// ============================================================================
// Isolated unit tests proving `quickpack_lookup` compiles & runs with zero
// fetcher/tools/runner/approval/network/write imports.
// ============================================================================

fn testMakeSection(
    a: Allocator,
    m: *manifest.Manifest,
    proj_dir_fd: @import("fsopen").Fd,
    backend: []const u8,
    os_str: []const u8,
    arch_str: []const u8,
    provided: []const []const u8,
    entries: []const manifest.LockEntry,
    set_resolution: bool,
) !manifest.LockSection {
    var sec = try manifest.LockSection.initCopy(a, "", backend, os_str, arch_str);
    errdefer sec.deinit(a);
    for (provided) |p| try sec.provided_backends.append(a, try a.dupe(u8, p));
    for (entries) |*e| try sec.entries.append(a, try e.clone(a));
    const new_key = try manifest.formatSectionKeyAlloc(a, backend, os_str, arch_str);
    a.free(sec.key);
    sec.key = new_key;
    if (set_resolution) {
        const inputs = try manifest.LockSection.prepareInputsInDir(m, proj_dir_fd);
        sec.resolution = try sec.fingerprintOrder(a, m, false, inputs, true);
    }
    return sec;
}

fn testMakePathEntry(
    a: Allocator,
    kind: DepKind,
    name: []const u8,
    path: []const u8,
    from: []const u8,
    base_id: []const u8,
) !manifest.LockEntry {
    var e: manifest.LockEntry = .{
        .name = try a.dupe(u8, name),
        .kind = kind,
        .source = .path,
        .resolved = try a.dupe(u8, path),
        .sha256 = try a.dupe(u8, "sha256-tree-v2:0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"),
        .base_identity_sha256 = try a.dupe(u8, base_id),
    };
    errdefer e.deinit(a);
    try e.addEdge(a, .{
        .from = try a.dupe(u8, from),
        .want = try a.dupe(u8, "*"),
    });
    return e;
}

test "quickpack_lookup: backendSearchDir normalizes project_dir and delegates to store.kindPath" {
    const a = std.testing.allocator;
    const p1 = try backendSearchDir(a, "/tmp/demo-proj/");
    defer a.free(p1);
    try std.testing.expectEqualStrings("/tmp/demo-proj/.quickpack/backends", p1);

    const p2 = try backendSearchDir(a, ".");
    defer a.free(p2);
    try std.testing.expectEqualStrings(".quickpack/backends", p2);

    const p3 = try backendSearchDir(a, "relative/proj");
    defer a.free(p3);
    try std.testing.expectEqualStrings("relative/proj/.quickpack/backends", p3);
}

test "quickpack_lookup: the hint of each error, for the project and for the user" {
    for ([_]struct { anyerror, []const u8, []const u8 }{
        .{ error.StoreMissing, "run `qpk install`", "run `qpk install -g`" },
        .{ error.NotInstalled, "run `qpk install`", "run `qpk install -g`" },
        .{ error.EntrypointNotFound, "run `qpk install`", "run `qpk install -g`" },
        .{ error.LockFromEarlierQpk, "run `qpk lock`", "run `qpk lock -g`" },
        .{ error.LockfileMissing, "run `qpk lock && qpk install`", "run `qpk lock -g && qpk install -g`" },
        .{ error.LegacyLockfile, "run `qpk lock && qpk install`", "run `qpk lock -g && qpk install -g`" },
        .{ error.LockSectionMissing, "run `qpk lock && qpk install`", "run `qpk lock -g && qpk install -g`" },
        .{ error.ResolutionDrift, "run `qpk lock && qpk install`", "run `qpk lock -g && qpk install -g`" },
        .{ error.RecoveryRequired, "run `qpk recover`", "run `qpk recover -g`" },
        .{ error.PathEscape, "check project manifest and `.quickpack/` integrity", "check project manifest and `.quickpack/` integrity" },
    }) |row| {
        try std.testing.expectFmt(row[1], "{f}", .{errorHintFor(row[0], .project)});
        try std.testing.expectFmt(row[2], "{f}", .{errorHintFor(row[0], .user)});
    }
}

test "quickpack_lookup: resolvePackage missing store, missing package, happy path, and symlink escape" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const proj = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}/proj", .{&tmp.sub_path});
    defer a.free(proj);
    try tmp.dir.createDirPath(io, "proj");

    // 1) Missing .quickpack/ -> StoreMissing
    try std.testing.expectError(error.StoreMissing, resolvePackage(a, io, proj, .backend, "quickmetal"));

    // 2) Store present, package absent -> NotInstalled
    try tmp.dir.createDirPath(io, "proj/.quickpack/backends/quickmetal");
    try tmp.dir.writeFile(io, .{ .sub_path = "proj/.quickpack/backends/quickmetal/marker.txt", .data = "ok\n" });
    try std.testing.expectError(error.NotInstalled, resolvePackage(a, io, proj, .backend, "missing_pkg"));

    // 3) Invalid package name -> InvalidName
    try std.testing.expectError(error.InvalidName, resolvePackage(a, io, proj, .backend, "../escape"));

    // 4) Happy path opens package dir with fsopen handle
    var pkg = try resolvePackage(a, io, proj, .backend, "quickmetal");
    defer pkg.deinit(a);
    try std.testing.expectEqual(DepKind.backend, pkg.kind);
    try std.testing.expectEqualStrings("quickmetal", pkg.name);
    const exp_root = try std.fmt.allocPrint(a, "{s}/.quickpack/backends/quickmetal", .{proj});
    defer a.free(exp_root);
    try std.testing.expectEqualStrings(exp_root, pkg.root_path);
    const marker = try pkg.dir.readRegular("marker.txt", 64);
    defer a.free(marker);
    try std.testing.expectEqualStrings("ok\n", marker);

    // 5) Symlink package dir -> PathEscape
    try tmp.dir.createDirPath(io, "outside");
    try tmp.dir.symLink(io, "../../../outside", "proj/.quickpack/backends/escaped", .{ .is_directory = true });
    try std.testing.expectError(error.PathEscape, resolvePackage(a, io, proj, .backend, "escaped"));
}

test "quickpack_lookup: resolveEntrypoint #839 precedence, missing library, directory, and symlink escape" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const proj = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}/proj", .{&tmp.sub_path});
    defer a.free(proj);
    try tmp.dir.createDirPath(io, "proj/.quickpack/libs/my_engine/zig-out/lib/dir_as_lib");
    try tmp.dir.createDirPath(io, "outside");
    try tmp.dir.writeFile(io, .{ .sub_path = "outside/evil.dylib", .data = "evil" });

    // Package manifest declares metal-specific, cuda (missing lib), hip (file symlink),
    // rdna4 (intermediate dir symlink), rdna4-dir (directory instead of regular file), and default.
    const pkg_yaml =
        \\package:
        \\  name: my_engine
        \\  version: 0.1.0
        \\entrypoints:
        \\  metal:
        \\    library: zig-out/lib/libmy_metal.dylib
        \\    symbol: qs_engine_metal
        \\    shutdown_symbol: qs_engine_shutdown
        \\  cuda:
        \\    library: zig-out/lib/libmissing_cuda.so
        \\    symbol: qs_engine_cuda
        \\  hip:
        \\    library: zig-out/lib/liblink_hip.so
        \\    symbol: qs_engine_hip
        \\  rdna4:
        \\    library: linkdir/evil.dylib
        \\    symbol: qs_engine_rdna4
        \\  rdna4-dir:
        \\    library: zig-out/lib/dir_as_lib
        \\    symbol: qs_engine_dir
        \\  default:
        \\    library: zig-out/lib/libdefault.so
        \\    symbol: qs_engine_default
        \\
    ;
    try tmp.dir.writeFile(io, .{ .sub_path = "proj/.quickpack/libs/my_engine/quickpack.yaml", .data = pkg_yaml });
    try tmp.dir.writeFile(io, .{ .sub_path = "proj/.quickpack/libs/my_engine/zig-out/lib/libmy_metal.dylib", .data = "macho" });
    try tmp.dir.writeFile(io, .{ .sub_path = "proj/.quickpack/libs/my_engine/zig-out/lib/libdefault.so", .data = "elf" });
    try tmp.dir.symLink(io, "../../../../../../outside/evil.dylib", "proj/.quickpack/libs/my_engine/zig-out/lib/liblink_hip.so", .{});
    try tmp.dir.symLink(io, "../../../../outside", "proj/.quickpack/libs/my_engine/linkdir", .{ .is_directory = true });

    // Consumer manifest overrides `default` ONLY (must NOT shadow package's `metal` specific entrypoint per #839).
    const consumer_yaml =
        \\package:
        \\  name: app
        \\  version: 0.1.0
        \\libs:
        \\  my_engine:
        \\    source: path
        \\    path: ./vendor/my_engine
        \\    endpoint_overrides:
        \\      default:
        \\        library: zig-out/lib/libdefault.so
        \\        symbol: consumer_default_sym
        \\
    ;
    try tmp.dir.writeFile(io, .{ .sub_path = "proj/quickpack.yaml", .data = consumer_yaml });

    // 1) Happy path: package metal-specific wins over consumer default; returns package_dir + library_path + symbols.
    var ep = try resolveEntrypoint(a, io, proj, "my_engine", "metal", "arm64");
    defer ep.deinit(a);
    try std.testing.expectEqual(DepKind.lib, ep.kind);
    const exp_pkg_dir = try std.fmt.allocPrint(a, "{s}/.quickpack/libs/my_engine", .{proj});
    defer a.free(exp_pkg_dir);
    const exp_lib = try std.fmt.allocPrint(a, "{s}/zig-out/lib/libmy_metal.dylib", .{exp_pkg_dir});
    defer a.free(exp_lib);
    try std.testing.expectEqualStrings(exp_pkg_dir, ep.package_dir);
    try std.testing.expectEqualStrings(exp_lib, ep.library_path);
    try std.testing.expectEqualStrings("qs_engine_metal", ep.symbol.?);
    try std.testing.expectEqualStrings("qs_engine_shutdown", ep.shutdown_symbol.?);

    // 2) Consumer default fallback works when endpoint has no specific match.
    var ep_cpu = try resolveEntrypoint(a, io, proj, "my_engine", "cpu", "arm64");
    defer ep_cpu.deinit(a);
    try std.testing.expectEqualStrings("consumer_default_sym", ep_cpu.symbol.?);

    // 3) Missing compiled library file -> error.NotInstalled (hint: run `qpk install`).
    try std.testing.expectError(error.NotInstalled, resolveEntrypoint(a, io, proj, "my_engine", "cuda", "arm64"));

    // 4) File symlink library escaping package_dir -> error.PathEscape.
    try std.testing.expectError(error.PathEscape, resolveEntrypoint(a, io, proj, "my_engine", "hip", "arm64"));

    // 5) Intermediate directory symlink escaping package_dir -> error.PathEscape.
    try std.testing.expectError(error.PathEscape, resolveEntrypoint(a, io, proj, "my_engine", "rdna4", "arm64"));

    // 6) Directory at library path (non-regular) -> error.PathEscape.
    try std.testing.expectError(error.PathEscape, resolveEntrypoint(a, io, proj, "my_engine", "rdna4-dir", "arm64"));

    // 7) validateLibraryRelPath rejects absolute and `..` paths directly.
    try std.testing.expectError(error.PathEscape, validateLibraryRelPath("/etc/passwd"));
    try std.testing.expectError(error.PathEscape, validateLibraryRelPath("../outside.dylib"));
    try std.testing.expectError(error.PathEscape, validateLibraryRelPath("zig-out/../../outside.dylib"));
    try std.testing.expectError(error.PathEscape, validateLibraryRelPath("zig-out/lib/"));

    // 8) Unmatched endpoint with no consumer/package default -> EntrypointNotFound; missing store -> StoreMissing.
    try tmp.dir.createDirPath(io, "proj_nodefault/.quickpack/backends/metal_only/lib");
    try tmp.dir.writeFile(io, .{
        .sub_path = "proj_nodefault/.quickpack/backends/metal_only/quickpack.yaml",
        .data =
        \\package:
        \\  name: metal_only
        \\  version: 0.1.0
        \\entrypoints:
        \\  metal:
        \\    library: lib/libm.dylib
        \\    symbol: m_init
        \\
        ,
    });
    try tmp.dir.writeFile(io, .{ .sub_path = "proj_nodefault/.quickpack/backends/metal_only/lib/libm.dylib", .data = "macho" });
    const proj_nd = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}/proj_nodefault", .{&tmp.sub_path});
    defer a.free(proj_nd);
    // Works with NO project quickpack.yaml (scans DepKind.ALL -> finds .backend).
    var ep_nd = try resolveEntrypoint(a, io, proj_nd, "metal_only", "metal", "arm64");
    defer ep_nd.deinit(a);
    try std.testing.expectEqual(DepKind.backend, ep_nd.kind);
    try std.testing.expectEqualStrings("m_init", ep_nd.symbol.?);
    try std.testing.expectError(error.EntrypointNotFound, resolveEntrypoint(a, io, proj_nd, "metal_only", "cuda", "arm64"));
    const proj_empty = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}/proj_nostore", .{&tmp.sub_path});
    defer a.free(proj_empty);
    try tmp.dir.createDirPath(io, "proj_nostore");
    try std.testing.expectError(error.StoreMissing, resolveEntrypoint(a, io, proj_empty, "metal_only", "metal", "arm64"));
}

test "quickpack_lookup: projectBackends and checkLock multi-section v4, drift, legacy, earlier-v4, and CWD isolation" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const proj = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}/proj_v4", .{&tmp.sub_path});
    defer a.free(proj);
    try tmp.dir.createDirPath(io, "proj_v4/adapters");

    const metal_triple = try tripleFor("metal", "macos", "arm64");
    const cuda_triple = try tripleFor("cuda", "linux", "x86_64");
    const rdna_triple = try tripleFor("rdna4", "linux", "x86_64");

    // Total tripleFor refuses empty or "unknown" components (no host fallback).
    try std.testing.expectError(error.UnknownTargetTriple, tripleFor("cuda", "unknown", "x86_64"));
    try std.testing.expectError(error.UnknownTargetTriple, tripleFor("cuda", "linux", "unknown"));
    try std.testing.expectError(error.UnknownTargetTriple, tripleFor("cuda", "", "x86_64"));
    try std.testing.expectError(error.UnknownTargetTriple, tripleFor("", "linux", "x86_64"));

    // 1) Missing lockfile -> LockfileMissing.
    try std.testing.expectError(error.LockfileMissing, projectBackends(a, io, proj));
    try std.testing.expectError(error.LockfileMissing, checkLock(a, io, proj, metal_triple));

    // 2) Legacy v3 lockfile -> LegacyLockfile.
    try tmp.dir.writeFile(io, .{
        .sub_path = "proj_v4/quickpack.lock",
        .data = "version: 3\nresolution: null\npackages: {}\n",
    });
    try std.testing.expectError(error.LegacyLockfile, projectBackends(a, io, proj));
    try std.testing.expectError(error.LegacyLockfile, checkLock(a, io, proj, metal_triple));

    // 3) Malformed Lock v4 (including forbidden legacy `license:` field per D2(a)) -> LockfileMalformed.
    try tmp.dir.writeFile(io, .{
        .sub_path = "proj_v4/quickpack.lock",
        .data =
        \\version: 4
        \\sections:
        \\  metal/macos/arm64:
        \\    backend: metal
        \\    os: macos
        \\    arch: arm64
        \\    packages:
        \\      demo:
        \\        kind: lib
        \\        source: path
        \\        path: ./demo
        \\        license: MIT
        \\        sha256: sha256-tree-v2:0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef
        \\        base_identity_sha256: qpk-base-inputs-v1:1111111111111111111111111111111111111111111111111111111111111111
        \\        from:
        \\          - from: root:app
        \\            want: path
        \\
        ,
    });
    try std.testing.expectError(error.LockfileMalformed, projectBackends(a, io, proj));
    try std.testing.expectError(error.LockfileMalformed, checkLock(a, io, proj, metal_triple));

    // 4) Build a real multi-section Lock v4 with an adapter_recipe relative to `proj_v4` (NOT process CWD),
    //    with NO `.quickpack/` directory present (#953 §7 test 4).
    const adapter_yaml =
        \\schema: 1
        \\adapter:
        \\  name: demo-adapter
        \\  version: 0.1.0
        \\package:
        \\  name: base_lib
        \\  version: 0.1.0
        \\  license: MIT
        \\
    ;
    try tmp.dir.writeFile(io, .{ .sub_path = "proj_v4/adapters/base.yaml", .data = adapter_yaml });

    const manifest_yaml =
        \\package:
        \\  name: app_v4
        \\  version: 0.1.0
        \\libs:
        \\  base_lib:
        \\    source: path
        \\    path: ./vendor/base_lib
        \\    adapter: adapters/base.yaml
        \\  nax_kern:
        \\    source: path
        \\    path: ./vendor/nax_kern
        \\    endpoints: [metal]
        \\
    ;
    try tmp.dir.writeFile(io, .{ .sub_path = "proj_v4/quickpack.yaml", .data = manifest_yaml });

    var m = try manifest.Manifest.parseFromYaml(a, manifest_yaml);
    defer m.deinit();
    const base_dep = m.findDepConst("base_lib").?;
    const nax_dep = m.findDepConst("nax_kern").?;
    const base_id = try manifest.baseIdentitySha256(a, base_dep);
    defer a.free(base_id);
    const nax_id = try manifest.baseIdentitySha256(a, nax_dep);
    defer a.free(nax_id);

    var e_base = try testMakePathEntry(a, .lib, "base_lib", "path:./vendor/base_lib", "root:app_v4", base_id);
    defer e_base.deinit(a);
    var e_nax = try testMakePathEntry(a, .lib, "nax_kern", "path:./vendor/nax_kern", "root:app_v4", nax_id);
    defer e_nax.deinit(a);

    var proj_dir = try store.Dir.openPath(a, proj);
    defer proj_dir.close();

    var lf = manifest.Lockfile.init(a);
    defer lf.deinit();
    const sec_metal = try testMakeSection(
        a,
        &m,
        proj_dir.fd,
        "metal",
        "macos",
        "arm64",
        &.{ "metal", "cpu" },
        &.{ e_base, e_nax },
        true,
    );
    try lf.upsertSection(sec_metal);
    const sec_cuda = try testMakeSection(
        a,
        &m,
        proj_dir.fd,
        "cuda",
        "linux",
        "x86_64",
        &.{ "cuda", "cpu" },
        &.{e_base},
        true,
    );
    try lf.upsertSection(sec_cuda);

    const lock_yaml = try lf.serialize(a);
    defer a.free(lock_yaml);
    try tmp.dir.writeFile(io, .{ .sub_path = "proj_v4/quickpack.lock", .data = lock_yaml });

    // 4a) A manifest that names no backend gives an empty list, whatever the lock lists.
    const prov = try projectBackends(a, io, proj);
    defer freeStringSlice(a, prov);
    try std.testing.expectEqual(@as(usize, 0), prov.len);

    // 4b) Metal triple selects metal/macos/arm64 without .quickpack/ and passes fingerprint check.
    var res_metal = try checkLock(a, io, proj, metal_triple);
    defer res_metal.deinit(a);
    try std.testing.expectEqualStrings("metal/macos/arm64", res_metal.section_key);
    try std.testing.expectEqualStrings("metal", res_metal.backend);
    try std.testing.expectEqual(@as(usize, 2), res_metal.packages);

    // 4c) CUDA triple selects cuda/linux/x86_64 without .quickpack/.
    var res_cuda = try checkLock(a, io, proj, cuda_triple);
    defer res_cuda.deinit(a);
    try std.testing.expectEqualStrings("cuda/linux/x86_64", res_cuda.section_key);
    try std.testing.expectEqualStrings("cuda", res_cuda.backend);
    try std.testing.expectEqual(@as(usize, 1), res_cuda.packages);

    // 4d) Unmatched triple -> LockSectionMissing.
    try std.testing.expectError(error.LockSectionMissing, checkLock(a, io, proj, rdna_triple));
    try std.testing.expectError(error.LockSectionMissing, checkLock(a, io, proj, try tripleFor("metal", "macos", "x86_64")));

    // 4e) Adapter edit (without re-locking) -> ResolutionDrift.
    try tmp.dir.writeFile(io, .{ .sub_path = "proj_v4/adapters/base.yaml", .data = adapter_yaml ++ "# drift\n" });
    try std.testing.expectError(error.ResolutionDrift, checkLock(a, io, proj, metal_triple));
    try tmp.dir.writeFile(io, .{ .sub_path = "proj_v4/adapters/base.yaml", .data = adapter_yaml });

    // 4f) Manifest edit (without re-locking) -> ResolutionDrift.
    const drifted_manifest =
        \\package:
        \\  name: app_v4
        \\  version: 0.1.1
        \\libs:
        \\  base_lib:
        \\    source: path
        \\    path: ./vendor/base_lib
        \\    adapter: adapters/base.yaml
        \\  nax_kern:
        \\    source: path
        \\    path: ./vendor/nax_kern
        \\    endpoints: [metal]
        \\
    ;
    try tmp.dir.writeFile(io, .{ .sub_path = "proj_v4/quickpack.yaml", .data = drifted_manifest });
    try std.testing.expectError(error.ResolutionDrift, checkLock(a, io, proj, metal_triple));
    try tmp.dir.writeFile(io, .{ .sub_path = "proj_v4/quickpack.yaml", .data = manifest_yaml });

    // 4g) Incomplete section (`resolution: null`) -> ResolutionDrift.
    {
        var lf_inc = manifest.Lockfile.init(a);
        defer lf_inc.deinit();
        try lf_inc.upsertSection(try testMakeSection(
            a,
            &m,
            proj_dir.fd,
            "metal",
            "macos",
            "arm64",
            &.{"metal"},
            &.{e_base},
            false,
        ));
        const inc_yaml = try lf_inc.serialize(a);
        defer a.free(inc_yaml);
        try tmp.dir.writeFile(io, .{ .sub_path = "proj_v4/quickpack.lock", .data = inc_yaml });
        try std.testing.expectError(error.ResolutionDrift, checkLock(a, io, proj, metal_triple));
    }
}

test "quickpack_lookup: the backends of a project come from quickpack.yaml, not from the lock (#2077)" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const proj = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}", .{&tmp.sub_path});
    defer a.free(proj);
    try tmp.dir.writeFile(io, .{ .sub_path = "quickpack.yaml", .data = "package:\n  name: app\n  version: 0.1.0\nentrypoints:\n  metal:\n    library: libapp.dylib\n" });
    try tmp.dir.writeFile(io, .{
        .sub_path = "quickpack.lock",
        .data =
        \\version: 5
        \\sections:
        \\  cpu/macos/arm64:
        \\    backend: cpu
        \\    os: macos
        \\    arch: arm64
        \\    provided_backends: [cpu]
        \\    build_mode: no-build
        \\    resolution: null
        \\    packages: {}
        \\
        ,
    });
    const backends = try projectBackends(a, io, proj);
    defer freeStringSlice(a, backends);
    try std.testing.expectEqual(@as(usize, 1), backends.len);
    try std.testing.expectEqualStrings("metal", backends[0]);
}

test "quickpack_lookup: checkLock and projectBackends refuse earlier-v4 per-device locks with LockFromEarlierQpk" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const proj = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}/proj_earlier", .{&tmp.sub_path});
    defer a.free(proj);
    try tmp.dir.createDirPath(io, "proj_earlier");

    const cases = [_][]const u8{
        // `+` target suffix in section key
        \\version: 4
        \\sections:
        \\  metal/macos/arm64+libs:nax_kern@111111111111:
        \\    backend: metal
        \\    os: macos
        \\    arch: arm64
        \\    packages: {}
        \\
        ,
        // `gpu_family` field
        \\version: 4
        \\sections:
        \\  metal/macos/arm64:
        \\    backend: metal
        \\    os: macos
        \\    arch: arm64
        \\    gpu_family: apple10
        \\    packages: {}
        \\
        ,
        // `chip` field
        \\version: 4
        \\sections:
        \\  metal/macos/arm64:
        \\    backend: metal
        \\    os: macos
        \\    arch: arm64
        \\    chip: Apple M5
        \\    packages: {}
        \\
        ,
        // `attested_features` field
        \\version: 4
        \\sections:
        \\  metal/macos/arm64:
        \\    backend: metal
        \\    os: macos
        \\    arch: arm64
        \\    attested_features: [nax_int8]
        \\    packages: {}
        \\
        ,
        // `matched_targets` field
        \\version: 4
        \\sections:
        \\  metal/macos/arm64:
        \\    backend: metal
        \\    os: macos
        \\    arch: arm64
        \\    matched_targets: []
        \\    packages: {}
        \\
        ,
    };

    const metal_triple = try tripleFor("metal", "macos", "arm64");
    for (cases) |lock_text| {
        try tmp.dir.writeFile(io, .{ .sub_path = "proj_earlier/quickpack.lock", .data = lock_text });
        try std.testing.expectError(error.LockFromEarlierQpk, projectBackends(a, io, proj));
        try std.testing.expectError(error.LockFromEarlierQpk, checkLock(a, io, proj, metal_triple));
    }
}

test "quickpack_lookup: resolveEntrypoint #466 P20 honors lock adapter overlay for package absent from root manifest" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const proj = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}/proj_p20", .{&tmp.sub_path});
    defer a.free(proj);
    try tmp.dir.createDirPath(io, "proj_p20/.quickpack/libs/trans_pkg");

    // Root manifest does NOT list `trans_pkg`; its overlay comes only from quickpack.lock (`adapter: overlay`).
    try tmp.dir.writeFile(io, .{
        .sub_path = "proj_p20/quickpack.yaml",
        .data =
        \\package:
        \\  name: root_app
        \\  version: 0.1.0
        \\
        ,
    });
    const fake_sha = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
    try tmp.dir.writeFile(io, .{
        .sub_path = "proj_p20/quickpack.lock",
        .data =
        \\version: 5
        \\sections:
        \\  cpu/macos/arm64:
        \\    backend: cpu
        \\    os: macos
        \\    arch: arm64
        \\    build_mode: no-build
        \\    resolution: null
        \\    packages:
        \\      trans_pkg:
        \\        kind: libs
        \\        source: path
        \\        resolved: path:upstream
        \\        base_identity_sha256: "qpk-base-inputs-v1:
        ++ fake_sha ++
            \\"
            \\        install_path: .quickpack/libs/trans_pkg
            \\        adapter: overlay
            \\        prepared_sha256: "sha256-tree-v2:
        ++ fake_sha ++
            \\"
            \\        edges:
            \\          - from: "root:root_app"
            \\            want: head
            \\
        ,
    });
    try tmp.dir.writeFile(io, .{
        .sub_path = "proj_p20/.quickpack/libs/trans_pkg/quickpack.yaml",
        .data =
        \\package:
        \\  name: trans_pkg
        \\  version: 1.0.0
        \\entrypoints:
        \\  default:
        \\    library: libnative.so
        \\    symbol: native_init
        \\
        ,
    });
    try tmp.dir.writeFile(io, .{
        .sub_path = "proj_p20/.quickpack/libs/trans_pkg/.quickpack-adapted.yaml",
        .data =
        \\package:
        \\  name: trans_pkg
        \\  version: 2.0.0
        \\entrypoints:
        \\  default:
        \\    library: liboverlay.so
        \\    symbol: overlay_init
        \\
        ,
    });
    try tmp.dir.writeFile(io, .{ .sub_path = "proj_p20/.quickpack/libs/trans_pkg/libnative.so", .data = "native" });
    try tmp.dir.writeFile(io, .{ .sub_path = "proj_p20/.quickpack/libs/trans_pkg/liboverlay.so", .data = "overlay" });

    var ep = try resolveEntrypoint(a, io, proj, "trans_pkg", "cpu", "arm64");
    defer ep.deinit(a);
    try std.testing.expect(std.mem.endsWith(u8, ep.library_path, "/.quickpack/libs/trans_pkg/liboverlay.so"));
    try std.testing.expectEqualStrings("overlay_init", ep.symbol.?);
}

test "quickpack_lookup: the lock section of the endpoint says which manifest of a package counts (#2061)" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const proj = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}/proj", .{&tmp.sub_path});
    defer a.free(proj);
    try tmp.dir.createDirPath(io, "proj/.quickpack/libs/two");
    try tmp.dir.writeFile(io, .{ .sub_path = "proj/quickpack.yaml", .data = "package:\n  name: app\n  version: 0.1.0\n" });

    // Only the CUDA section uses an adapter for the package.
    const os = backend_catalog.osNameFromTag(builtin.os.tag);
    const arch = if (builtin.cpu.arch == .aarch64) "arm64" else @tagName(builtin.cpu.arch);
    const sha = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
    const entry =
        \\      two:
        \\        kind: libs
        \\        source: path
        \\        resolved: path:upstream
        \\        base_identity_sha256: "qpk-base-inputs-v1:
    ++ sha ++
        \\"
        \\        install_path: .quickpack/libs/two
        \\        prepared_sha256: "sha256-tree-v2:
    ++ sha ++
        \\"
        \\        edges:
        \\          - from: "root:app"
        \\            want: head
        \\
    ;
    const lock = try std.fmt.allocPrint(a,
        \\version: 5
        \\sections:
        \\  cpu/{s}/{s}:
        \\    backend: cpu
        \\    os: {s}
        \\    arch: {s}
        \\    build_mode: no-build
        \\    resolution: null
        \\    packages:
        \\{s}  cuda/linux/x86_64:
        \\    backend: cuda
        \\    os: linux
        \\    arch: x86_64
        \\    build_mode: no-build
        \\    resolution: null
        \\    packages:
        \\{s}        adapter: overlay
        \\
    , .{ os, arch, os, arch, entry, entry });
    defer a.free(lock);
    try tmp.dir.writeFile(io, .{ .sub_path = "proj/quickpack.lock", .data = lock });
    for ([_][2][]const u8{ .{ "quickpack.yaml", "native" }, .{ ".quickpack-adapted.yaml", "overlay" } }) |row| {
        const path = try std.fmt.allocPrint(a, "proj/.quickpack/libs/two/{s}", .{row[0]});
        defer a.free(path);
        const text = try std.fmt.allocPrint(a, "package:\n  name: two\n  version: 1.0.0\nentrypoints:\n  default:\n    library: lib{s}.so\n    symbol: {s}_init\n", .{ row[1], row[1] });
        defer a.free(text);
        try tmp.dir.writeFile(io, .{ .sub_path = path, .data = text });
        const lib = try std.fmt.allocPrint(a, "proj/.quickpack/libs/two/lib{s}.so", .{row[1]});
        defer a.free(lib);
        try tmp.dir.writeFile(io, .{ .sub_path = lib, .data = "x" });
    }

    var ep = try resolveEntrypoint(a, io, proj, "two", "cpu", arch);
    defer ep.deinit(a);
    try std.testing.expectEqualStrings("native_init", ep.symbol.?);
}

test "quickpack_lookup: the adapter of a package comes from the lock section of the caller's architecture (#2077)" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const proj = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}/proj", .{&tmp.sub_path});
    defer a.free(proj);
    try tmp.dir.createDirPath(io, "proj/.quickpack/libs/two");
    try tmp.dir.writeFile(io, .{ .sub_path = "proj/quickpack.yaml", .data = "package:\n  name: app\n  version: 0.1.0\n" });

    // The x86_64 section comes first and names an adapter that has no cpu entrypoint; the arm64 section names no adapter.
    const os = backend_catalog.osNameFromTag(builtin.os.tag);
    const sha = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
    const entry =
        \\      two:
        \\        kind: libs
        \\        source: path
        \\        resolved: path:upstream
        \\        base_identity_sha256: "qpk-base-inputs-v1:
    ++ sha ++
        \\"
        \\        install_path: .quickpack/libs/two
        \\        prepared_sha256: "sha256-tree-v2:
    ++ sha ++
        \\"
        \\        edges:
        \\          - from: "root:app"
        \\            want: head
        \\
    ;
    const lock = try std.fmt.allocPrint(a,
        \\version: 5
        \\sections:
        \\  cpu/{s}/x86_64:
        \\    backend: cpu
        \\    os: {s}
        \\    arch: x86_64
        \\    build_mode: no-build
        \\    resolution: null
        \\    packages:
        \\{s}        adapter: overlay
        \\  cpu/{s}/arm64:
        \\    backend: cpu
        \\    os: {s}
        \\    arch: arm64
        \\    build_mode: no-build
        \\    resolution: null
        \\    packages:
        \\{s}
    , .{ os, os, entry, os, os, entry });
    defer a.free(lock);
    try tmp.dir.writeFile(io, .{ .sub_path = "proj/quickpack.lock", .data = lock });
    try tmp.dir.writeFile(io, .{ .sub_path = "proj/.quickpack/libs/two/quickpack.yaml", .data = "package:\n  name: two\n  version: 1.0.0\nentrypoints:\n  default:\n    library: libnative.so\n    symbol: native_init\n" });
    try tmp.dir.writeFile(io, .{ .sub_path = "proj/.quickpack/libs/two/.quickpack-adapted.yaml", .data = "package:\n  name: two\n  version: 1.0.0\nentrypoints:\n  cuda:\n    library: liboverlay.so\n    symbol: overlay_init\n" });
    try tmp.dir.writeFile(io, .{ .sub_path = "proj/.quickpack/libs/two/libnative.so", .data = "x" });

    var ep = try resolveEntrypoint(a, io, proj, "two", "cpu", "arm64");
    defer ep.deinit(a);
    try std.testing.expectEqualStrings("native_init", ep.symbol.?);
    const listed = try listEntrypointPackages(a, io, proj, .lib, "cpu", "arm64");
    defer freeStringSlice(a, listed);
    try std.testing.expectEqual(@as(usize, 1), listed.len);
    try std.testing.expectEqualStrings("two", listed[0]);

    try std.testing.expectError(error.EntrypointNotFound, resolveEntrypoint(a, io, proj, "two", "cpu", "x86_64"));
    const listed_x86 = try listEntrypointPackages(a, io, proj, .lib, "cpu", "x86_64");
    defer freeStringSlice(a, listed_x86);
    try std.testing.expectEqual(@as(usize, 0), listed_x86.len);
}

test "quickpack_lookup: listOptionalWeights and findDeclaredWeight (#1456)" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const proj = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}/proj_optw", .{&tmp.sub_path});
    defer a.free(proj);
    try tmp.dir.createDirPath(io, "proj_optw/.quickpack/models/qwen4");
    try tmp.dir.createDirPath(io, "proj_optw/.quickpack/weights/qwen4-hint8");

    try tmp.dir.writeFile(io, .{
        .sub_path = "proj_optw/quickpack.yaml",
        .data =
        \\package:
        \\  name: app
        \\  version: 0.1.0
        \\weights:
        \\  root-opt:
        \\    source: hf://org/root-opt@rev0
        \\    optional: true
        \\    size: 10737418240
        \\  root-req:
        \\    source: hf://org/root-req@rev1
        \\    size: 2 GiB
        \\  qwen4-hint8:
        \\    source: hf://org/root-override@rev9
        \\    optional: true
        \\    size: 25 GiB
        \\
        ,
    });
    try tmp.dir.writeFile(io, .{
        .sub_path = "proj_optw/.quickpack/models/qwen4/quickpack.yaml",
        .data =
        \\package:
        \\  name: qwen4
        \\  kind: model
        \\  version: 0.1.0
        \\weights:
        \\  qwen4-hint8:
        \\    source: hf://org/qwen4-hint8@rev2
        \\    optional: true
        \\    size: 24 GiB
        \\  qwen4-oq4e:
        \\    source: hf://org/qwen4-oq4e@rev3
        \\    optional: true
        \\    endpoints: [metal]
        \\    size: 16 GiB
        \\  cuda-only:
        \\    source: hf://org/cuda-only@rev4
        \\    optional: true
        \\    endpoints: [cuda]
        \\    size: 12 GiB
        \\
        ,
    });

    const list = try listOptionalWeights(a, io, proj, null, "metal");
    defer freeOptionalWeights(a, list);
    try std.testing.expectEqual(@as(usize, 3), list.len);

    // Sorted by name: qwen4-hint8 (root override wins, installed=true), qwen4-oq4e (model, installed=false), root-opt (root, 10 GiB); cuda-only filtered out on metal.
    try std.testing.expectEqualStrings("qwen4-hint8", list[0].name);
    try std.testing.expectEqualStrings("hf://org/root-override@rev9", list[0].source);
    try std.testing.expectEqualStrings("25 GiB", list[0].size.?);
    try std.testing.expect(list[0].declared_by == null);
    try std.testing.expect(list[0].installed);
    try std.testing.expect(list[0].matches_endpoint);

    try std.testing.expectEqualStrings("qwen4-oq4e", list[1].name);
    try std.testing.expectEqualStrings("hf://org/qwen4-oq4e@rev3", list[1].source);
    try std.testing.expectEqualStrings("16 GiB", list[1].size.?);
    try std.testing.expectEqualStrings("qwen4", list[1].declared_by.?);
    try std.testing.expect(!list[1].installed);
    try std.testing.expect(list[1].matches_endpoint);

    try std.testing.expectEqualStrings("root-opt", list[2].name);
    try std.testing.expectEqualStrings("hf://org/root-opt@rev0", list[2].source);
    try std.testing.expectEqualStrings("10 GiB", list[2].size.?);
    try std.testing.expect(list[2].declared_by == null);
    try std.testing.expect(!list[2].installed);

    // findDeclaredWeight finds both optional and non-optional weights, reports endpoint compatibility, and returns null on unknown.
    var req_w = (try findDeclaredWeight(a, io, proj, null, "root-req", "metal")).?;
    defer req_w.deinit(a);
    try std.testing.expectEqualStrings("hf://org/root-req@rev1", req_w.source);
    try std.testing.expectEqualStrings("2 GiB", req_w.size.?);
    try std.testing.expect(!req_w.installed);
    try std.testing.expect(req_w.matches_endpoint);

    var mod_w = (try findDeclaredWeight(a, io, proj, null, "qwen4-oq4e", "metal")).?;
    defer mod_w.deinit(a);
    try std.testing.expectEqualStrings("qwen4", mod_w.declared_by.?);
    try std.testing.expect(mod_w.matches_endpoint);

    var cuda_w = (try findDeclaredWeight(a, io, proj, null, "cuda-only", "metal")).?;
    defer cuda_w.deinit(a);
    try std.testing.expect(!cuda_w.matches_endpoint);

    try std.testing.expect((try findDeclaredWeight(a, io, proj, null, "does-not-exist", "metal")) == null);
    try std.testing.expectError(error.InvalidName, findDeclaredWeight(a, io, proj, null, "../bad", "metal"));

    // Symlinked weight directory fails closed with PathEscape.
    try tmp.dir.symLink(io, "/tmp", "proj_optw/.quickpack/weights/qwen4-oq4e", .{});
    try std.testing.expectError(error.PathEscape, listOptionalWeights(a, io, proj, null, "metal"));
}

test "error-path: projectBackends" {
    const qsgate = @import("qsgate");
    const a0 = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const proj = try std.fmt.allocPrint(a0, ".zig-cache/tmp/{s}", .{&tmp.sub_path});
    defer a0.free(proj);
    try tmp.dir.writeFile(io, .{ .sub_path = "quickpack.lock", .data = "version: 5\nsections: {}\n" });
    try std.testing.expectError(error.ManifestMalformed, projectBackends(a0, io, proj));

    try tmp.dir.writeFile(io, .{ .sub_path = "quickpack.yaml", .data = "package:\n  name: app\nentrypoints:\n  cuda: {library: l.so}\n  metal: {library: l.dylib}\n" });
    const runs = try qsgate.run(struct {
        fn runBackends(a: Allocator, io_in: std.Io, p: []const u8) !void {
            freeStringSlice(a, try projectBackends(a, io_in, p));
        }
    }.runBackends, .{ io, proj });
    try std.testing.expect(runs >= 2);
}

test "error-path: listOptionalWeights, findDeclaredWeight" {
    const qsgate = @import("qsgate");
    const a0 = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const proj = try std.fmt.allocPrint(a0, ".zig-cache/tmp/{s}/proj_ep", .{&tmp.sub_path});
    defer a0.free(proj);
    try tmp.dir.createDirPath(io, "proj_ep/.quickpack/models/m1");
    try tmp.dir.writeFile(io, .{
        .sub_path = "proj_ep/quickpack.yaml",
        .data = "package:\n  name: ep\n  version: 0.1.0\n",
    });
    try tmp.dir.writeFile(io, .{
        .sub_path = "proj_ep/.quickpack/models/m1/quickpack.yaml",
        .data =
        \\package:
        \\  name: m1
        \\  version: 0.1.0
        \\weights:
        \\  w1:
        \\    source: hf://org/w1@abc
        \\    optional: true
        \\    size: 4 GiB
        \\
        ,
    });

    const runs = try qsgate.run(struct {
        fn runCheck(a: Allocator, io_in: std.Io, p: []const u8) !void {
            const list = try listOptionalWeights(a, io_in, p, null, "metal");
            freeOptionalWeights(a, list);
            if (try findDeclaredWeight(a, io_in, p, null, "w1", "metal")) |w_val| {
                var w = w_val;
                w.deinit(a);
            }
        }
    }.runCheck, .{ io, proj });
    try std.testing.expect(runs >= 2);
}

test "quickpack_lookup: listPackages handles missing store, 0/1/>1 sorted entries, non-dir files, and symlink escape (#1455)" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const proj = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}/proj_list", .{&tmp.sub_path});
    defer a.free(proj);
    try tmp.dir.createDirPath(io, "proj_list");

    // Missing .quickpack/ -> StoreMissing.
    try std.testing.expectError(error.StoreMissing, listPackages(a, io, proj, .weight));

    // Empty .quickpack/ (no weights/ subdir yet) -> 0 entries.
    try tmp.dir.createDirPath(io, "proj_list/.quickpack");
    {
        const empty = try listPackages(a, io, proj, .weight);
        defer freeStringSlice(a, empty);
        try std.testing.expectEqual(@as(usize, 0), empty.len);
    }

    // 1 package + stray regular file (.DS_Store) -> [zebra].
    try tmp.dir.createDirPath(io, "proj_list/.quickpack/weights/zebra");
    try tmp.dir.writeFile(io, .{ .sub_path = "proj_list/.quickpack/weights/.DS_Store", .data = "junk" });
    {
        const one = try listPackages(a, io, proj, .weight);
        defer freeStringSlice(a, one);
        try std.testing.expectEqual(@as(usize, 1), one.len);
        try std.testing.expectEqualStrings("zebra", one[0]);
    }

    // >1 packages -> sorted lexicographically.
    try tmp.dir.createDirPath(io, "proj_list/.quickpack/weights/alpha");
    try tmp.dir.createDirPath(io, "proj_list/.quickpack/weights/mid");
    {
        const many = try listPackages(a, io, proj, .weight);
        defer freeStringSlice(a, many);
        try std.testing.expectEqual(@as(usize, 3), many.len);
        try std.testing.expectEqualStrings("alpha", many[0]);
        try std.testing.expectEqualStrings("mid", many[1]);
        try std.testing.expectEqualStrings("zebra", many[2]);
    }

    // Symlink inside .quickpack/weights/ -> PathEscape (fail closed).
    try tmp.dir.createDirPath(io, "outside_w");
    try tmp.dir.symLink(io, "../../../outside_w", "proj_list/.quickpack/weights/escaped", .{ .is_directory = true });
    try std.testing.expectError(error.PathEscape, listPackages(a, io, proj, .weight));
}

test "error-path: listModelWeights" {
    const qsgate = @import("qsgate");
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const proj = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}", .{&tmp.sub_path});
    defer a.free(proj);
    try std.testing.expectError(error.StoreMissing, listModelWeights(a, proj));

    // `table` belongs to `pack`. The engine `engine` asks for `other`, which is a model.
    const packages = [_]struct { kind: DepKind, name: []const u8, from: []const u8 }{
        .{ .kind = .model, .name = "engine", .from = "root:app" },
        .{ .kind = .weight, .name = "other", .from = "engine" },
        .{ .kind = .weight, .name = "pack", .from = "root:app" },
        .{ .kind = .weight, .name = "table", .from = "pack" },
    };
    const base_id = "qpk-base-inputs-v1:1111111111111111111111111111111111111111111111111111111111111111";
    var sec = try manifest.LockSection.initCopy(a, "cpu/macos/arm64", "cpu", "macos", "arm64");
    var lf = manifest.Lockfile.init(a);
    defer lf.deinit();
    {
        errdefer sec.deinit(a);
        for (packages) |p| {
            const dir = try std.fmt.allocPrint(a, ".quickpack/{s}/{s}", .{ p.kind.sectionPrefix(), p.name });
            defer a.free(dir);
            try tmp.dir.createDirPath(io, dir);
            const path = try std.fmt.allocPrint(a, "path:./{s}", .{p.name});
            defer a.free(path);
            var entry = try testMakePathEntry(a, p.kind, p.name, path, p.from, base_id);
            errdefer entry.deinit(a);
            try sec.entries.append(a, entry);
        }
        try lf.upsertSection(sec);
    }

    // Without a lock nothing says what belongs together.
    {
        const all = try listModelWeights(a, proj);
        defer freeStringSlice(a, all);
        try std.testing.expectEqual(@as(usize, 3), all.len);
    }
    const lock = try lf.serialize(a);
    defer a.free(lock);
    try tmp.dir.writeFile(io, .{ .sub_path = manifest.LOCK_FILE, .data = lock });
    const runs = try qsgate.run(struct {
        fn run(alloc: Allocator, path: []const u8) !void {
            const names = try listModelWeights(alloc, path);
            defer freeStringSlice(alloc, names);
            try std.testing.expectEqual(@as(usize, 2), names.len);
            try std.testing.expectEqualStrings("other", names[0]);
            try std.testing.expectEqualStrings("pack", names[1]);
        }
    }.run, .{proj});
    try std.testing.expect(runs >= 2);

    try tmp.dir.writeFile(io, .{ .sub_path = manifest.LOCK_FILE, .data = "sections: [" });
    try std.testing.expectError(error.LockfileMalformed, listModelWeights(a, proj));
}

test "quickpack_lookup: resolveRootEntrypoint, resolveEntrypoint on root model, and listEntrypointPackages (#1455)" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const proj = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}/root_model", .{&tmp.sub_path});
    defer a.free(proj);
    try tmp.dir.createDirPath(io, "root_model/zig-out/lib");

    // No quickpack.yaml -> null.
    try std.testing.expect((try resolveRootEntrypoint(a, io, proj, .model, null, "metal")) == null);

    // Root manifest with kind: model and metal entrypoint; dylib missing -> NotInstalled.
    try tmp.dir.writeFile(io, .{
        .sub_path = "root_model/quickpack.yaml",
        .data =
        \\package:
        \\  name: qwen4
        \\  version: 0.1.0
        \\  kind: model
        \\entrypoints:
        \\  metal:
        \\    library: zig-out/lib/libqwen4.dylib
        \\    symbol: qs_engine_v1
        \\
        ,
    });
    try std.testing.expectError(error.NotInstalled, resolveRootEntrypoint(a, io, proj, .model, null, "metal"));
    // Non-matching required_kind / expected_name / endpoint -> null.
    try std.testing.expect((try resolveRootEntrypoint(a, io, proj, .lib, null, "metal")) == null);
    try std.testing.expect((try resolveRootEntrypoint(a, io, proj, .model, "other", "metal")) == null);
    try std.testing.expect((try resolveRootEntrypoint(a, io, proj, .model, null, "cuda")) == null);
    // resolveEntrypoint with root package name on missing endpoint -> EntrypointNotFound (not StoreMissing).
    try std.testing.expectError(error.EntrypointNotFound, resolveEntrypoint(a, io, proj, "qwen4", "cuda", "arm64"));

    // Create the built dylib -> both resolveRootEntrypoint and resolveEntrypoint("qwen4") succeed.
    try tmp.dir.writeFile(io, .{ .sub_path = "root_model/zig-out/lib/libqwen4.dylib", .data = "macho" });
    {
        var ep = (try resolveRootEntrypoint(a, io, proj, .model, null, "metal")).?;
        defer ep.deinit(a);
        try std.testing.expectEqual(DepKind.model, ep.kind);
        try std.testing.expectEqualStrings(proj, ep.package_dir);
        const exp_lib = try std.fmt.allocPrint(a, "{s}/zig-out/lib/libqwen4.dylib", .{proj});
        defer a.free(exp_lib);
        try std.testing.expectEqualStrings(exp_lib, ep.library_path);
        try std.testing.expectEqualStrings("qs_engine_v1", ep.symbol.?);
    }
    {
        var ep = try resolveEntrypoint(a, io, proj, "qwen4", "metal", "arm64");
        defer ep.deinit(a);
        try std.testing.expectEqualStrings(proj, ep.package_dir);
        try std.testing.expectEqualStrings("qs_engine_v1", ep.symbol.?);
    }

    // listEntrypointPackages filters .quickpack/models/ by endpoint, keeps unbuilt matching package, skips non-matching.
    const consumer = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}/consumer", .{&tmp.sub_path});
    defer a.free(consumer);
    try tmp.dir.createDirPath(io, "consumer/.quickpack/models/cuda_only");
    try tmp.dir.createDirPath(io, "consumer/.quickpack/models/metal_ready/zig-out/lib");
    try tmp.dir.createDirPath(io, "consumer/.quickpack/models/metal_unbuilt");
    try tmp.dir.writeFile(io, .{
        .sub_path = "consumer/.quickpack/models/cuda_only/quickpack.yaml",
        .data = "package:\n  name: cuda_only\n  version: 0.1.0\n  kind: model\nentrypoints:\n  cuda:\n    library: libcuda.so\n",
    });
    try tmp.dir.writeFile(io, .{
        .sub_path = "consumer/.quickpack/models/metal_ready/quickpack.yaml",
        .data = "package:\n  name: metal_ready\n  version: 0.1.0\n  kind: model\nentrypoints:\n  metal:\n    library: zig-out/lib/libm.dylib\n",
    });
    try tmp.dir.writeFile(io, .{
        .sub_path = "consumer/.quickpack/models/metal_ready/zig-out/lib/libm.dylib",
        .data = "macho",
    });
    try tmp.dir.writeFile(io, .{
        .sub_path = "consumer/.quickpack/models/metal_unbuilt/quickpack.yaml",
        .data = "package:\n  name: metal_unbuilt\n  version: 0.1.0\n  kind: model\nentrypoints:\n  metal:\n    library: zig-out/lib/libu.dylib\n",
    });

    const metal_models = try listEntrypointPackages(a, io, consumer, .model, "metal", "arm64");
    defer freeStringSlice(a, metal_models);
    try std.testing.expectEqual(@as(usize, 2), metal_models.len);
    try std.testing.expectEqualStrings("metal_ready", metal_models[0]);
    try std.testing.expectEqualStrings("metal_unbuilt", metal_models[1]);

    const cuda_models = try listEntrypointPackages(a, io, consumer, .model, "cuda", "arm64");
    defer freeStringSlice(a, cuda_models);
    try std.testing.expectEqual(@as(usize, 1), cuda_models.len);
    try std.testing.expectEqualStrings("cuda_only", cuda_models[0]);
}

test "error-path: normalizedProjectDir, listPackages, listEntrypointPackages, resolveRootEntrypoint" {
    const qsgate = @import("qsgate");
    const a = std.testing.allocator;
    const io = std.testing.io;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const proj = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}/ep_proj", .{&tmp.sub_path});
    defer a.free(proj);
    try tmp.dir.createDirPath(io, "ep_proj/zig-out/lib");
    try tmp.dir.createDirPath(io, "ep_proj/.quickpack/weights/demo_w");
    try tmp.dir.createDirPath(io, "ep_proj/.quickpack/models/demo_m/zig-out/lib");
    try tmp.dir.writeFile(io, .{
        .sub_path = "ep_proj/quickpack.yaml",
        .data = "package:\n  name: root_m\n  version: 0.1.0\n  kind: model\nentrypoints:\n  metal:\n    library: zig-out/lib/libroot.dylib\n    symbol: qs_engine_v1\n",
    });
    try tmp.dir.writeFile(io, .{ .sub_path = "ep_proj/zig-out/lib/libroot.dylib", .data = "macho" });
    try tmp.dir.writeFile(io, .{
        .sub_path = "ep_proj/.quickpack/models/demo_m/quickpack.yaml",
        .data = "package:\n  name: demo_m\n  version: 0.1.0\n  kind: model\nentrypoints:\n  metal:\n    library: zig-out/lib/libm.dylib\n",
    });
    try tmp.dir.writeFile(io, .{ .sub_path = "ep_proj/.quickpack/models/demo_m/zig-out/lib/libm.dylib", .data = "macho" });

    const r_norm = try qsgate.run(struct {
        fn run(alloc: Allocator, path: []const u8) !void {
            const p = try normalizedProjectDir(alloc, path);
            alloc.free(p);
        }
    }.run, .{proj});
    try std.testing.expect(r_norm >= 1);

    const r_list = try qsgate.run(struct {
        fn run(alloc: Allocator, io_h: std.Io, path: []const u8) !void {
            const items = try listPackages(alloc, io_h, path, .weight);
            freeStringSlice(alloc, items);
        }
    }.run, .{ io, proj });
    try std.testing.expect(r_list >= 2);

    const r_ep_list = try qsgate.run(struct {
        fn run(alloc: Allocator, io_h: std.Io, path: []const u8) !void {
            const items = try listEntrypointPackages(alloc, io_h, path, .model, "metal", "arm64");
            freeStringSlice(alloc, items);
        }
    }.run, .{ io, proj });
    try std.testing.expect(r_ep_list >= 2);

    const r_root = try qsgate.run(struct {
        fn run(alloc: Allocator, io_h: std.Io, path: []const u8) !void {
            if (try resolveRootEntrypoint(alloc, io_h, path, .model, "root_m", "metal")) |ep_val| {
                var ep = ep_val;
                ep.deinit(alloc);
            }
        }
    }.run, .{ io, proj });
    try std.testing.expect(r_root >= 2);
}

test "#1522: lookup fails closed with RecoveryRequired on legacy pending/journal without .lock and creates nothing" {
    const a = std.testing.allocator;
    const io = std.testing.io;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root_abs = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(root_abs);

    try tmp.dir.createDirPath(io, ".quickpack/models/m");
    try tmp.dir.createDirPath(io, ".qpk-history");
    const j_body = "v1\nstage=.qpk-history/qpk-legacy\ninode=1\nprior=\n";
    try tmp.dir.writeFile(io, .{ .sub_path = ".qpk-history/journal", .data = j_body });

    try std.testing.expectError(error.RecoveryRequired, listPackages(a, io, root_abs, .model));
    try std.testing.expectError(error.RecoveryRequired, resolvePackage(a, io, root_abs, .model, "m"));

    // Must not have modified journal or created `.lock`.
    const after_j = try tmp.dir.readFileAlloc(io, ".qpk-history/journal", a, .limited(1024));
    defer a.free(after_j);
    try std.testing.expectEqualStrings(j_body, after_j);
    try std.testing.expectError(error.FileNotFound, tmp.dir.statFile(io, ".qpk-history/.lock", .{}));
}

test "lookup: root weight overrides model weight before optional/endpoint filtering" {
    const a = std.testing.allocator;
    const io = std.testing.io;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root_abs = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(root_abs);

    try tmp.dir.createDirPath(io, ".quickpack/models/demo");
    try tmp.dir.writeFile(io, .{
        .sub_path = "quickpack.yaml",
        .data =
        \\package:
        \\  name: app
        \\  version: 0.1.0
        \\weights:
        \\  X:
        \\    source: hf
        \\    repo: org/root-x
        \\    optional: true
        \\    endpoints: [cuda]
        \\  req-w:
        \\    source: hf
        \\    repo: org/root-req-w
        \\    optional: false
        \\
        ,
    });
    try tmp.dir.writeFile(io, .{
        .sub_path = ".quickpack/models/demo/quickpack.yaml",
        .data =
        \\package:
        \\  name: demo
        \\  version: 0.1.0
        \\  kind: model
        \\weights:
        \\  X:
        \\    source: hf
        \\    repo: org/model-x
        \\    optional: true
        \\  req-w:
        \\    source: hf
        \\    repo: org/model-req-w-opt
        \\    optional: true
        \\  Z:
        \\    source: hf
        \\    repo: org/model-z
        \\    optional: true
        \\
        ,
    });

    // On metal: root X is cuda-only and root req-w is required; neither may fall through to model's X/req-w.
    const opts = try listOptionalWeights(a, io, root_abs, null, "metal");
    defer freeOptionalWeights(a, opts);
    try std.testing.expectEqual(@as(usize, 1), opts.len);
    try std.testing.expectEqualStrings("Z", opts[0].name);

    // findDeclaredWeight("X", "metal") must return the root entry with matches_endpoint=false.
    const found_x = (try findDeclaredWeight(a, io, root_abs, null, "X", "metal")).?;
    var fx = found_x;
    defer fx.deinit(a);
    try std.testing.expect(fx.declared_by == null);
    try std.testing.expect(!fx.matches_endpoint);
    try std.testing.expect(std.mem.indexOf(u8, fx.source, "org/root-x") != null);
}
