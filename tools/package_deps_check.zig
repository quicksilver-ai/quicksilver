// SPDX-License-Identifier: Apache-2.0
//! Repo-wide package-graph static checker (A1 + A2, #905 rev 5).
//!
//! Invoked by `tools/kernel_groups_check.zig` (`zig build package-deps-check`)
//! with the configured build-graph import map (`--imports <imports.tsv>` produced by
//! `scripts/build_graph_audit.zig` `package-graph-imports`).
//!
//! Enforces:
//! - A1: Global Zig `@import` name -> single owning package resolution (fail closed on
//!       conflicts except group-local `units`, and on unknown names); asymmetric test-ness
//!       rule across every `packages/**/quickpack.yaml` (missing checks non-test imports;
//!       unused checks all imports + kernel-group `#include`/`.cpp_header` refs); no-manifest
//!       target refusal; SemVer range satisfaction via `packages/quickpack/src/semver.zig`;
//!       root `quickpack.yaml` in-tree refusal (D4(b), exempting `files:`-staged entries);
//!       and `build.zig.zon` unused `.dependencies` check via `std.zig.Ast`. An import of a module of the
//!       core needs no entry in `quickpack.yaml`, but it makes an entry for the core count as used.
//! - A2: Build command step resolution via cached `zig build -l`:
//!       `scripts:` resolves against the nearest upward `build.zig`;
//!       `entrypoints.*.build` and dep `build:` resolve against the package's own `build.zig`
//!       (or root `build.zig` when a dep has `files:`), with a stale-checked D8 allow table.
//! - A3: A `packages/**/build.zig` that builds a module from another package's source
//!       (`.root_source_file = b.path("../x/src/root.zig")`) gives that module exactly the named
//!       imports of the files that its root reaches. The sources decide, so there is no list to
//!       keep, and a package without its own `build.zig` is covered too.
//! - A4: The GPU test root `gpu_tests.zig` imports only modules, `packages/quicksilver-core/gpu_tests/**` and
//!       `packages/**/test/gpu/**`. A file under `packages/**/test/gpu/` imports only modules, and the
//!       root imports it (otherwise its tests never run). A file under `packages/quicksilver-core/gpu_tests/` imports by path
//!       only inside `packages/quicksilver-core/`, and the root reaches it, or `build.zig` makes it the root of its own binary.
//! - A5: A file of the core (`packages/quicksilver-core/`) imports only the core, the packages below it (`CORE_DEPS`) and its own
//!       build hook (`CORE_HOOKS`). This covers its tests too; `CORE_TEST_HELPERS` names the exceptions. Outside their tests, the
//!       `CORE_DEPS` import only each other and are of kind `lib`, so no import leads from the core to a package that depends on it.
//!       The core holds no Metal kernel source (`.metal`) (#1644).

const std = @import("std");
const fsopen = @import("fsopen");
const qsyaml = @import("qsyaml");
const semver = @import("semver");
const manifest_schema = @import("manifest_schema");
const repo_roots = @import("repo_roots");

/// The folder of the core package.
pub const CORE = "packages/quicksilver-core";

const GROUP_FOLDER_PREFIX = "quickgroup-";

/// The name of a kernel group, which has `_` where its folder has `-`: `nax_int8` for `quickgroup-nax-int8`.
pub const GroupName = struct {
    buf: [1024]u8,
    len: usize,

    /// Lives as long as `self`.
    pub fn name(self: *const GroupName) []const u8 {
        return self.buf[0..self.len];
    }
};

/// The kernel group of a folder directly below `packages/`. Each `quickgroup-*` is one, except the catalog and the host code
/// (`*-host`), so a new folder is checked without a list. Null: no kernel group. `groupDir` is the way back.
pub fn groupOfFolder(folder: []const u8) ?GroupName {
    if (!std.mem.startsWith(u8, folder, GROUP_FOLDER_PREFIX) or std.mem.indexOfScalar(u8, folder, '/') != null) return null;
    if (std.mem.eql(u8, folder, "quickgroup-catalog") or std.mem.endsWith(u8, folder, "-host")) return null;
    const dashed = folder[GROUP_FOLDER_PREFIX.len..];
    var out: GroupName = .{ .buf = undefined, .len = dashed.len };
    // Longer than any folder name of a file system.
    if (dashed.len > out.buf.len) return null;
    for (dashed, out.buf[0..dashed.len]) |c, *o| o.* = if (c == '-') '_' else c;
    return out;
}

/// `groupOfFolder` for a path from the repository root, as in `packages/quickgroup-nax-int8`.
pub fn groupOfDir(dir_rel: []const u8) ?GroupName {
    if (!std.mem.startsWith(u8, dir_rel, "packages/")) return null;
    return groupOfFolder(dir_rel["packages/".len..]);
}

/// Prints with `{f}` the folder of a kernel group, as in `packages/quickgroup-nax-int8`.
pub const GroupDir = struct {
    group: []const u8,

    pub fn format(self: GroupDir, w: *std.Io.Writer) std.Io.Writer.Error!void {
        try w.writeAll("packages/" ++ GROUP_FOLDER_PREFIX);
        for (self.group) |c| try w.writeByte(if (c == '_') '-' else c);
    }
};

pub fn groupDir(group: []const u8) GroupDir {
    return .{ .group = group };
}

pub const OwnedAuxModule = struct {
    mod: []const u8,
    pkg: []const u8,
};

pub const D8AllowEntry = struct {
    manifest_rel: []const u8,
    entry_key: []const u8,
    issue: []const u8,
};

/// Multi-package generated modules whose producing step reads inputs spanning more than one
/// package. Single-package generated modules (like `qd_observe_c`) resolve automatically from
/// `imports.tsv` and must NOT appear here (stale entries fail closed).
pub const OWNED_AUX_MODULES = [_]OwnedAuxModule{
    .{ .mod = "qs_fusion_generated", .pkg = "quickgroup-fusion" },
    // The precompiler also reads the toolchain script of quickgroup-common, but only where it runs: a row wins over `imports.tsv`.
    .{ .mod = "precompiled_metallibs", .pkg = "quickgroup-catalog" },
    .{ .mod = "fc_probe_metallib", .pkg = "quickgroup-catalog" },
    .{ .mod = "generated_metal_units", .pkg = "quickgroup-catalog" },
    .{ .mod = "quickgroup_fusion_msl", .pkg = "quickgroup-catalog" },
};

/// D8 allowlist for A2 store-model entries pending user decision. Empty on clean main after
/// D8 cleanups; any stale row fails closed with `error.StaleAllowlistEntry`.
pub const D8_BUILD_ALLOWLIST = [_]D8AllowEntry{};

/// What the `build.zig` of a package reads from outside its folder although its `build.zig.zon` does not declare the neighbour.
pub const OutsideRead = struct {
    build_rel: []const u8,
    /// The path as `build.zig` writes it.
    path: []const u8,
};

/// Known outside reads. A neighbour does not belong here: declare it and use it with `b.dependency`. A stale row fails.
pub const OUTSIDE_READS = [_]OutsideRead{
    // Source of another repository without a `build.zig`. `quickpack.yaml` names it, and qpk puts it there.
    .{ .build_rel = "packages/quicktok/build.zig", .path = "../mlx_serve_text" },
    .{ .build_rel = "packages/quicktok/build.zig", .path = "../../.quickpack/libs/mlx_serve_text" },
};

/// A5 (#1644): the folders below the core, the only other ones that a file of the core may import. Outside its tests, each imports
/// only its own folder and other rows, and none is a package of another kind than `lib`, so no import leads from the core back up to it.
/// A row that neither the core nor another row imports is stale and fails.
pub const CORE_DEPS = [_][]const u8{
    "packages/fsopen",
    "packages/op_contract",
    "packages/qs_nonfinite",
    "packages/qsenv",
    "packages/qslifecycle",
    "packages/qsyaml",
    "packages/quickdevice",
    "packages/quickformats",
    "packages/quickplan",
};

/// A module that `build.zig` gives one core file from outside the core. That file declares what the module must provide.
pub const CoreHook = struct {
    name: []const u8,
    file: []const u8,
};

pub const CORE_HOOKS = [_]CoreHook{
    .{ .name = "aot_hook_impl", .file = "packages/quicksilver-core/aot_hook.zig" },
};

fn isCoreHook(name: []const u8) bool {
    for (CORE_HOOKS) |h| {
        if (std.mem.eql(u8, h.name, name)) return true;
    }
    return false;
}

/// Whether a row of `hooks` lets `file` import `name`.
fn isHookOfFile(hooks: []const CoreHook, name: []const u8, file: []const u8) bool {
    for (hooks) |h| {
        if (std.mem.eql(u8, h.name, name) and std.mem.eql(u8, h.file, file)) return true;
    }
    return false;
}

/// The core tests that use the shared helpers in `packages/qs_test_support`. Some helpers there import `quickmlx`, so a new test of
/// the core does not get a row: move it to the package that it needs. The rows go when the helpers that need only the core are apart (#1644).
pub const CORE_TEST_HELPERS = [_]CoreHook{
    // `gpu_common`: the residency-set gate.
    .{ .name = "qs_test_support", .file = "packages/quicksilver-core/gpu_tests/residency.zig" },
    // `gpu_common`: skip or fail without a Metal device. The file must run last in the GPU test binary, after the tests of all packages.
    .{ .name = "qs_test_support", .file = "packages/quicksilver-core/gpu_tests/kernel_coverage_gate.zig" },
    // `counting_mock`: needs only the core.
    .{ .name = "qs_test_support", .file = "packages/quicksilver-core/op_contract_tests.zig" },
    // `fake_backend.zig` as a module of its own: needs only the core.
    .{ .name = "fake_backend", .file = "packages/quicksilver-core/residency_hold_tests.zig" },
};

pub const PackageDepsError = error{
    InvalidImportsTsv,
    ImportNameConflict,
    InvalidManifest,
    InvalidZigSource,
    UnknownZigImport,
    MissingManifestDependency,
    UnusedManifestDependency,
    MissingModuleImport,
    UnusedModuleImport,
    DepTargetMissingManifest,
    DepVersionRangeMismatch,
    RootInTreeDep,
    UnusedZonDependency,
    UndeclaredNeighbour,
    MissingStoreBuildZig,
    UnknownBuildStep,
    BuildListFailed,
    StaleAllowlistEntry,
    UpwardCoreImport,
    MetalSourceInCore,
    CoreDepNotLib,
    OutOfMemory,
};

pub const StepLookupOverride = struct {
    /// Map from repo-relative build dir (`"."`, `"packages/quickterm"`, ...) to allowed step names.
    entries: []const Entry,

    pub const Entry = struct {
        dir_rel: []const u8,
        steps: []const []const u8,
    };

    pub fn find(self: StepLookupOverride, dir_rel: []const u8) ?[]const []const u8 {
        for (self.entries) |e| {
            if (std.mem.eql(u8, e.dir_rel, dir_rel)) return e.steps;
        }
        return null;
    }
};

pub const GroupExtraRef = struct {
    pkg_name: []const u8,
    target_pkg: []const u8,
};

pub const CheckOptions = struct {
    owned_aux_modules: []const OwnedAuxModule = &OWNED_AUX_MODULES,
    d8_allowlist: []const D8AllowEntry = &D8_BUILD_ALLOWLIST,
    outside_reads: []const OutsideRead = &OUTSIDE_READS,
    core_deps: []const []const u8 = &CORE_DEPS,
    core_hooks: []const CoreHook = &(CORE_HOOKS ++ CORE_TEST_HELPERS),
    /// The files that `build.zig` does not build for this target or configuration (`unconfigured_test_paths` there; an entry that ends
    /// with `/` is a folder). The import map may lack their module names, so A1 and A5 accept an unknown name in those of the core, and
    /// nothing else.
    unconfigured_paths: []const []const u8 = &.{},
    /// Additional target package names referenced by non-Zig channels (e.g., kernel-group
    /// C++ `#include` / `.cpp_header` refs already verified by R4) so A1's unused check
    /// recognizes them as live dependencies.
    extra_used_refs: []const GroupExtraRef = &.{},
    /// Composable kernel-group directory names (e.g., `"nax_int8"`, `"nax_bf16"`) where
    /// `@import("units")` is group-local.
    tabled_group_dirs: []const []const u8 = &.{},
    /// Path to `zig` executable for running `zig build -l` in A2.
    zig_exe: ?[]const u8 = null,
    /// Scratch cache dir for `zig build -l` (managed by build.zig so package dirs stay clean).
    zig_cache_dir: ?[]const u8 = null,
    /// Absolute path to repo root (required when running real `zig build -l`).
    repo_abs_path: ?[]const u8 = null,
    /// The step names of the root `build.zig`, one on each line. The build that starts this check knows them, so it does not have to
    /// run `zig build -l` on the root a second time. Null: ask `zig`, as for a package.
    root_steps: ?[]const u8 = null,
    /// Optional deterministic step-list override for unit tests (skips spawning `zig build -l`).
    step_override: ?StepLookupOverride = null,
    check_stale: bool = true,
    quiet: bool = false,
    /// The import map of `imports_tsv_bytes`, if the caller has parsed it already.
    import_map: ?*const ImportMap = null,
};

fn logFail(quiet: bool, comptime fmt: []const u8, args: anytype) void {
    if (!quiet) std.debug.print(fmt, args);
}

fn recordErr(first: *?anyerror, err: anyerror) void {
    if (first.* == null) first.* = err;
}

fn fileExistsBeneath(a: std.mem.Allocator, root_fd: fsopen.Fd, dir_rel: []const u8, file_name: []const u8) bool {
    const joined = if (std.mem.eql(u8, dir_rel, ".") or dir_rel.len == 0)
        a.dupe(u8, file_name) catch return false
    else
        std.fmt.allocPrint(a, "{s}/{s}", .{ dir_rel, file_name }) catch return false;
    defer a.free(joined);
    var h = fsopen.openFile(a, root_fd, joined, .{ .source = .project, .max_bytes = std.math.maxInt(u64) }) catch return false;
    h.close();
    return true;
}

fn dirHasSha256Sidecar(a: std.mem.Allocator, dir_fd: fsopen.Fd) bool {
    var it = fsopen.iterate(a, dir_fd) catch return false;
    defer it.deinit();
    while (it.next() catch return false) |ent| {
        if (shouldSkipWalkDir(ent.name)) continue;
        if (ent.kind == .file and std.mem.endsWith(u8, ent.name, ".sha256") and
            !std.mem.eql(u8, ent.name, "MANIFEST.sha256"))
        {
            return true;
        }
        if (ent.kind == .directory) {
            var sub = fsopen.openDirBeneath(a, dir_fd, ent.name) catch continue;
            defer sub.close();
            if (fileExistsBeneath(a, sub.fd, ".", "quickpack.yaml")) continue;
            if (dirHasSha256Sidecar(a, sub.fd)) return true;
        }
    }
    return false;
}

fn hasSha256SidecarBeneath(a: std.mem.Allocator, root_fd: fsopen.Fd, dir_rel: []const u8) bool {
    var dh = fsopen.openDirBeneath(a, root_fd, dir_rel) catch return false;
    defer dh.close();
    return dirHasSha256Sidecar(a, dh.fd);
}

fn isDirBeneath(a: std.mem.Allocator, root_fd: fsopen.Fd, rel: []const u8) bool {
    if (std.mem.eql(u8, rel, ".") or rel.len == 0) return true;
    var dh = fsopen.openDirBeneath(a, root_fd, rel) catch return false;
    dh.close();
    return true;
}

fn isPackageBoundaryDir(a: std.mem.Allocator, repo_fd: fsopen.Fd, dir_rel: []const u8) bool {
    if (std.mem.eql(u8, dir_rel, ".") or dir_rel.len == 0) return false;
    return fileExistsBeneath(a, repo_fd, dir_rel, "quickpack.yaml") or
        fileExistsBeneath(a, repo_fd, dir_rel, "build.zig.zon") or
        fileExistsBeneath(a, repo_fd, dir_rel, "build.zig");
}

/// Finds the package directory that owns a repo-relative path: the nearest one with `quickpack.yaml`, `build.zig.zon` or
/// `build.zig`, or `"."` for root-owned files. The import map has over a thousand targets in a few hundred directories, and
/// each question opens every directory on the way, so an answer is kept for the time of one run.
pub const PackageOwners = struct {
    owners: std.StringHashMapUnmanaged([]u8) = .empty,

    pub fn deinit(self: *PackageOwners, a: std.mem.Allocator) void {
        var it = self.owners.iterator();
        while (it.next()) |kv| {
            a.free(kv.key_ptr.*);
            a.free(kv.value_ptr.*);
        }
        self.owners.deinit(a);
    }

    /// The owner of a file or directory. The result lives as long as `self`.
    pub fn of(self: *PackageOwners, a: std.mem.Allocator, repo_fd: fsopen.Fd, rel_path: []const u8) ![]const u8 {
        // The targets are source files and a few directories. A name with a dot in it is a file, so only the others are looked up.
        const is_file = std.mem.indexOfScalar(u8, std.fs.path.basename(rel_path), '.') != null and !std.mem.eql(u8, rel_path, ".");
        const dir = if (!is_file and isDirBeneath(a, repo_fd, rel_path)) rel_path else (std.fs.path.dirname(rel_path) orelse ".");
        return self.ofDir(a, repo_fd, dir);
    }

    fn ofDir(self: *PackageOwners, a: std.mem.Allocator, repo_fd: fsopen.Fd, dir: []const u8) ![]const u8 {
        if (dir.len == 0 or std.mem.eql(u8, dir, ".")) return ".";
        if (self.owners.get(dir)) |known| return known;
        const found = if (isPackageBoundaryDir(a, repo_fd, dir)) dir else try self.ofDir(a, repo_fd, std.fs.path.dirname(dir) orelse ".");
        const key = try a.dupe(u8, dir);
        errdefer a.free(key);
        const value = try a.dupe(u8, found);
        errdefer a.free(value);
        try self.owners.put(a, key, value);
        return value;
    }
};

pub const ResolvedImportEntry = union(enum) {
    options,
    external,
    single_dir: []u8,
    multi_generated,
};

pub const ImportMap = struct {
    entries: std.StringHashMapUnmanaged(ResolvedImportEntry) = .empty,
    /// Every target path of a name as `imports.tsv` lists it, `<options>` and `<external>` included.
    targets: std.StringHashMapUnmanaged(std.ArrayListUnmanaged([]u8)) = .empty,

    pub fn deinit(self: *ImportMap, a: std.mem.Allocator) void {
        var it = self.entries.iterator();
        while (it.next()) |kv| {
            a.free(kv.key_ptr.*);
            switch (kv.value_ptr.*) {
                .single_dir => |d| a.free(d),
                else => {},
            }
        }
        self.entries.deinit(a);
        var tit = self.targets.iterator();
        while (tit.next()) |kv| {
            a.free(kv.key_ptr.*);
            for (kv.value_ptr.items) |t| a.free(t);
            kv.value_ptr.deinit(a);
        }
        self.targets.deinit(a);
    }

    fn addTarget(self: *ImportMap, a: std.mem.Allocator, name: []const u8, target: []const u8) !void {
        const gop = try self.targets.getOrPut(a, name);
        if (!gop.found_existing) {
            gop.key_ptr.* = a.dupe(u8, name) catch |err| {
                self.targets.removeByPtr(gop.key_ptr);
                return err;
            };
            gop.value_ptr.* = .empty;
        }
        for (gop.value_ptr.items) |t| {
            if (std.mem.eql(u8, t, target)) return;
        }
        const owned = try a.dupe(u8, target);
        errdefer a.free(owned);
        try gop.value_ptr.append(a, owned);
    }

    pub fn parseAndValidate(
        a: std.mem.Allocator,
        repo_fd: fsopen.Fd,
        tsv_bytes: []const u8,
        quiet: bool,
    ) !ImportMap {
        const Accum = struct {
            has_options: bool = false,
            has_external: bool = false,
            has_non_generated: bool = false,
            dirs: std.ArrayListUnmanaged([]u8) = .empty,

            fn addDir(self: *@This(), alloc: std.mem.Allocator, d: []const u8) !void {
                for (self.dirs.items) |existing| {
                    if (std.mem.eql(u8, existing, d)) return;
                }
                try self.dirs.append(alloc, try alloc.dupe(u8, d));
            }

            fn deinit(self: *@This(), alloc: std.mem.Allocator) void {
                for (self.dirs.items) |d| alloc.free(d);
                self.dirs.deinit(alloc);
            }
        };

        var accums: std.StringHashMapUnmanaged(Accum) = .empty;
        defer {
            var it = accums.iterator();
            while (it.next()) |kv| {
                a.free(kv.key_ptr.*);
                kv.value_ptr.deinit(a);
            }
            accums.deinit(a);
        }

        var map: ImportMap = .{};
        errdefer map.deinit(a);

        var owners: PackageOwners = .{};
        defer owners.deinit(a);
        var line_it = std.mem.splitScalar(u8, tsv_bytes, '\n');
        while (line_it.next()) |raw_line| {
            const line = std.mem.trimEnd(u8, raw_line, "\r");
            if (line.len == 0 or line[0] == '#') continue;
            var cols = std.mem.splitScalar(u8, line, '\t');
            const name = cols.next() orelse return error.InvalidImportsTsv;
            const target = cols.next() orelse return error.InvalidImportsTsv;
            const gen_s = cols.next() orelse return error.InvalidImportsTsv;
            if (cols.next() != null or name.len == 0 or target.len == 0) return error.InvalidImportsTsv;
            const from_gen = if (std.mem.eql(u8, gen_s, "1"))
                true
            else if (std.mem.eql(u8, gen_s, "0"))
                false
            else
                return error.InvalidImportsTsv;

            const gop = try accums.getOrPut(a, name);
            if (!gop.found_existing) {
                gop.key_ptr.* = try a.dupe(u8, name);
                gop.value_ptr.* = .{};
            }
            if (!from_gen) gop.value_ptr.has_non_generated = true;
            try map.addTarget(a, name, target);
            if (std.mem.eql(u8, target, "<options>")) {
                gop.value_ptr.has_options = true;
            } else if (std.mem.eql(u8, target, "<external>")) {
                gop.value_ptr.has_external = true;
            } else {
                try gop.value_ptr.addDir(a, try owners.of(a, repo_fd, target));
            }
        }

        var first_err: ?anyerror = null;
        var it = accums.iterator();
        while (it.next()) |kv| {
            const name = kv.key_ptr.*;
            const acc = kv.value_ptr.*;
            // `units` keeps R4's group-local rule.
            if (std.mem.eql(u8, name, "units")) continue;
            // The module of a core hook comes from the core or from the package above it; A5 checks who imports it.
            if (isCoreHook(name)) continue;

            const distinct_targets: usize = acc.dirs.items.len +
                @as(usize, if (acc.has_options) 1 else 0) +
                @as(usize, if (acc.has_external) 1 else 0);

            if (!acc.has_non_generated) {
                const val: ResolvedImportEntry = if (acc.has_options and distinct_targets == 1)
                    .options
                else if (acc.has_external and distinct_targets == 1)
                    .external
                else if (acc.dirs.items.len == 1 and distinct_targets == 1)
                    .{ .single_dir = try a.dupe(u8, acc.dirs.items[0]) }
                else
                    .multi_generated;
                const k = try a.dupe(u8, name);
                errdefer a.free(k);
                try map.entries.put(a, k, val);
            } else {
                if (distinct_targets > 1) {
                    logFail(
                        quiet,
                        "[package-deps-check] A1 FAIL import name conflict: '{s}' maps to {d} owners (first='{s}', second='{s}')\n",
                        .{
                            name,
                            distinct_targets,
                            if (acc.dirs.items.len > 0) acc.dirs.items[0] else "<special>",
                            if (acc.dirs.items.len > 1) acc.dirs.items[1] else "<special>",
                        },
                    );
                    recordErr(&first_err, error.ImportNameConflict);
                    continue;
                }
                if (acc.dirs.items.len == 1) {
                    const k = try a.dupe(u8, name);
                    errdefer a.free(k);
                    try map.entries.put(a, k, .{ .single_dir = try a.dupe(u8, acc.dirs.items[0]) });
                } else if (acc.has_external) {
                    const k = try a.dupe(u8, name);
                    errdefer a.free(k);
                    try map.entries.put(a, k, .external);
                } else if (acc.has_options) {
                    const k = try a.dupe(u8, name);
                    errdefer a.free(k);
                    try map.entries.put(a, k, .options);
                }
            }
        }
        if (first_err) |e| return e;
        return map;
    }
};

pub fn isTestRelPath(pkg_rel_file: []const u8) bool {
    if (std.mem.startsWith(u8, pkg_rel_file, "test/") or
        std.mem.indexOf(u8, pkg_rel_file, "/test/") != null)
    {
        return true;
    }
    if (std.mem.endsWith(u8, pkg_rel_file, "_test.zig") or
        std.mem.endsWith(u8, pkg_rel_file, "_tests.zig") or
        std.mem.eql(u8, pkg_rel_file, "tests.zig") or
        std.mem.endsWith(u8, pkg_rel_file, "/tests.zig"))
    {
        return true;
    }
    return false;
}

const DepEntry = struct {
    section: []u8,
    key: []u8,
    repo: ?[]u8 = null,
    url: ?[]u8 = null,
    subdir: ?[]u8 = null,
    path: ?[]u8 = null,
    version: ?[]u8 = null,
    build_cmd: ?[]u8 = null,
    has_files: bool = false,

    fn deinit(self: *DepEntry, a: std.mem.Allocator) void {
        a.free(self.section);
        a.free(self.key);
        if (self.repo) |s| a.free(s);
        if (self.url) |s| a.free(s);
        if (self.subdir) |s| a.free(s);
        if (self.path) |s| a.free(s);
        if (self.version) |s| a.free(s);
        if (self.build_cmd) |s| a.free(s);
    }

    fn isInTree(self: *const DepEntry) bool {
        if (self.repo) |r| {
            return manifest_schema.isQuicksilverRepo(r);
        }
        if (self.url) |u| {
            return manifest_schema.isQuicksilverRepo(u);
        }
        if (self.path) |p| {
            return !std.mem.startsWith(u8, p, "/") and !std.mem.startsWith(u8, p, "..");
        }
        if (self.subdir != null) return true;
        return false;
    }

    fn inTreeTargetDir(self: *const DepEntry) ?[]const u8 {
        if (!self.isInTree()) return null;
        if (self.subdir) |sub| return sub;
        if (self.path) |p| {
            var s = p;
            if (std.mem.startsWith(u8, s, "./")) s = s[2..];
            return std.mem.trimEnd(u8, s, "/");
        }
        return null;
    }
};

const NamedCmd = struct {
    key: []u8,
    cmd: []u8,

    fn deinit(self: *NamedCmd, a: std.mem.Allocator) void {
        a.free(self.key);
        a.free(self.cmd);
    }
};

const ManifestRecord = struct {
    dir_rel: []u8, // "." for root, else "packages/..."
    manifest_rel: []u8, // "quickpack.yaml" or "packages/.../quickpack.yaml"
    pkg_name: []u8,
    pkg_version: []u8,
    /// `package.kind`, empty when the manifest has none.
    pkg_kind: []u8,
    deps: std.ArrayListUnmanaged(DepEntry) = .empty,
    scripts: std.ArrayListUnmanaged(NamedCmd) = .empty,
    entrypoint_builds: std.ArrayListUnmanaged(NamedCmd) = .empty,
    non_test_refs: std.StringHashMapUnmanaged([]u8) = .empty, // target_pkg_name -> example file
    all_refs: std.StringHashMapUnmanaged(void) = .empty, // target_pkg_name (includes test + extra)

    fn deinit(self: *ManifestRecord, a: std.mem.Allocator) void {
        a.free(self.dir_rel);
        a.free(self.manifest_rel);
        a.free(self.pkg_name);
        a.free(self.pkg_version);
        a.free(self.pkg_kind);
        for (self.deps.items) |*d| d.deinit(a);
        self.deps.deinit(a);
        for (self.scripts.items) |*s| s.deinit(a);
        self.scripts.deinit(a);
        for (self.entrypoint_builds.items) |*e| e.deinit(a);
        self.entrypoint_builds.deinit(a);
        {
            var it = self.non_test_refs.iterator();
            while (it.next()) |kv| {
                a.free(kv.key_ptr.*);
                a.free(kv.value_ptr.*);
            }
            self.non_test_refs.deinit(a);
        }
        {
            var it = self.all_refs.keyIterator();
            while (it.next()) |k| a.free(k.*);
            self.all_refs.deinit(a);
        }
    }

    fn recordRef(self: *ManifestRecord, a: std.mem.Allocator, target_pkg: []const u8, file: []const u8, is_test: bool) !void {
        if (std.mem.eql(u8, target_pkg, self.pkg_name)) return;
        const gop_all = try self.all_refs.getOrPut(a, target_pkg);
        if (!gop_all.found_existing) {
            gop_all.key_ptr.* = try a.dupe(u8, target_pkg);
        }
        if (!is_test) {
            const gop_nt = try self.non_test_refs.getOrPut(a, target_pkg);
            if (!gop_nt.found_existing) {
                gop_nt.key_ptr.* = try a.dupe(u8, target_pkg);
                gop_nt.value_ptr.* = try a.dupe(u8, file);
            }
        }
    }

    fn hasDeclaredDepName(self: *const ManifestRecord, target_pkg: []const u8) bool {
        for (self.deps.items) |d| {
            if (std.mem.eql(u8, d.key, target_pkg)) return true;
        }
        return false;
    }
};

fn parseManifestRecord(
    a: std.mem.Allocator,
    dir_rel: []const u8,
    manifest_rel: []const u8,
    yaml_bytes: []const u8,
) !ManifestRecord {
    var doc = qsyaml.parse(a, yaml_bytes, .{}) catch return error.InvalidManifest;
    defer doc.deinit();

    const root_map = doc.asMap(null) catch return error.InvalidManifest;
    const pkg_map = (root_map.getOptionalMap("package", null) catch return error.InvalidManifest) orelse
        return error.InvalidManifest;
    const pkg_name = (pkg_map.getOptionalString("name", null) catch return error.InvalidManifest) orelse
        return error.InvalidManifest;
    const pkg_version = (pkg_map.getOptionalString("version", null) catch return error.InvalidManifest) orelse
        "0.0.0";
    const pkg_kind = (pkg_map.getOptionalString("kind", null) catch return error.InvalidManifest) orelse "";

    var rec: ManifestRecord = .{
        .dir_rel = try a.dupe(u8, dir_rel),
        .manifest_rel = try a.dupe(u8, manifest_rel),
        .pkg_name = try a.dupe(u8, pkg_name),
        .pkg_version = try a.dupe(u8, pkg_version),
        .pkg_kind = try a.dupe(u8, pkg_kind),
    };
    errdefer rec.deinit(a);

    for (manifest_schema.DEP_SECTION_KEYS) |sec_name| {
        if (root_map.entries.get(sec_name)) |sec_node| {
            if (sec_node.isNull()) continue;
            const sec_map = switch (sec_node) {
                .map => |m| m,
                else => return error.InvalidManifest,
            };
            var it = sec_map.entries.iterator();
            while (it.next()) |kv| {
                var dep: DepEntry = .{
                    .section = try a.dupe(u8, sec_name),
                    .key = try a.dupe(u8, kv.key_ptr.*),
                };
                errdefer dep.deinit(a);

                if (kv.value_ptr.* == .map) {
                    const dm = kv.value_ptr.map;
                    if (dm.getOptionalString("repo", null) catch return error.InvalidManifest) |s| {
                        dep.repo = try a.dupe(u8, s);
                    }
                    if (dm.getOptionalString("url", null) catch return error.InvalidManifest) |s| {
                        dep.url = try a.dupe(u8, s);
                    }
                    if (dm.getOptionalString("subdir", null) catch return error.InvalidManifest) |s| {
                        dep.subdir = try a.dupe(u8, s);
                    }
                    if (dm.getOptionalString("path", null) catch return error.InvalidManifest) |s| {
                        dep.path = try a.dupe(u8, s);
                    }
                    if (dm.getOptionalString("version", null) catch return error.InvalidManifest) |s| {
                        dep.version = try a.dupe(u8, s);
                    }
                    if (dm.getOptionalString("build", null) catch return error.InvalidManifest) |s| {
                        dep.build_cmd = try a.dupe(u8, s);
                    }
                    if (dm.getOptionalList("files", null) catch null) |flist| {
                        if (flist.len > 0) dep.has_files = true;
                    }
                } else if (kv.value_ptr.* == .scalar) {
                    if (kv.value_ptr.asString(kv.key_ptr.*, null) catch null) |shorthand| {
                        if (manifest_schema.isQuicksilverRepo(shorthand)) {
                            dep.repo = try a.dupe(u8, shorthand);
                            if (std.mem.indexOf(u8, shorthand, "//")) |dbl| {
                                var sub = shorthand[dbl + 2 ..];
                                if (std.mem.indexOfScalar(u8, sub, '@')) |at| {
                                    const ver_part = sub[at + 1 ..];
                                    if (ver_part.len > 0 and (ver_part[0] == '^' or ver_part[0] == '~' or std.ascii.isDigit(ver_part[0]))) {
                                        dep.version = try a.dupe(u8, ver_part);
                                    }
                                    sub = sub[0..at];
                                }
                                if (sub.len > 0) dep.subdir = try a.dupe(u8, sub);
                            }
                        } else if (std.mem.startsWith(u8, shorthand, "path:")) {
                            dep.path = try a.dupe(u8, shorthand["path:".len..]);
                        }
                    }
                }
                try rec.deps.append(a, dep);
            }
        }
    }

    if (root_map.entries.get("scripts")) |snode| {
        if (!snode.isNull()) {
            const smap = switch (snode) {
                .map => |m| m,
                else => return error.InvalidManifest,
            };
            var it = smap.entries.iterator();
            while (it.next()) |kv| {
                const cmd = kv.value_ptr.asString(kv.key_ptr.*, null) catch continue;
                try rec.scripts.append(a, .{
                    .key = try a.dupe(u8, kv.key_ptr.*),
                    .cmd = try a.dupe(u8, cmd),
                });
            }
        }
    }

    if (root_map.entries.get("entrypoints")) |enode| {
        if (!enode.isNull()) {
            const emap = switch (enode) {
                .map => |m| m,
                else => return error.InvalidManifest,
            };
            var it = emap.entries.iterator();
            while (it.next()) |kv| {
                if (kv.value_ptr.* != .map) continue;
                const em = kv.value_ptr.map;
                if (em.getOptionalString("build", null) catch return error.InvalidManifest) |bcmd| {
                    try rec.entrypoint_builds.append(a, .{
                        .key = try a.dupe(u8, kv.key_ptr.*),
                        .cmd = try a.dupe(u8, bcmd),
                    });
                }
            }
        }
    }

    return rec;
}

fn shouldSkipWalkDir(name: []const u8) bool {
    return std.mem.eql(u8, name, ".git") or
        std.mem.eql(u8, name, ".zig-cache") or
        std.mem.eql(u8, name, "zig-out") or
        std.mem.eql(u8, name, ".quickpack") or
        std.mem.eql(u8, name, "zig-pkg");
}

fn discoverFiles(
    a: std.mem.Allocator,
    dir_fd: fsopen.Fd,
    prefix: []const u8,
    target_filename: []const u8,
    out_dirs: *std.ArrayListUnmanaged([]u8),
) !void {
    var it = try fsopen.iterate(a, dir_fd);
    defer it.deinit();
    while (try it.next()) |ent| {
        if (shouldSkipWalkDir(ent.name)) continue;
        if (ent.kind == .file and std.mem.eql(u8, ent.name, target_filename)) {
            const dir_str = if (prefix.len == 0) "." else prefix;
            try out_dirs.append(a, try a.dupe(u8, dir_str));
        } else if (ent.kind == .directory) {
            const child_rel = if (prefix.len == 0)
                try a.dupe(u8, ent.name)
            else
                try std.fmt.allocPrint(a, "{s}/{s}", .{ prefix, ent.name });
            defer a.free(child_rel);
            var sub = fsopen.openDirBeneath(a, dir_fd, ent.name) catch continue;
            defer sub.close();
            try discoverFiles(a, sub.fd, child_rel, target_filename, out_dirs);
        }
    }
}

/// The tokens of a Zig file and its `test` blocks. A1, A3 and R4 all read a file through this, so they agree on what only a test
/// uses.
pub const ParsedZig = struct {
    src_z: [:0]u8,
    tree: std.zig.Ast,
    /// First and last token of every `test` block.
    tests: std.ArrayListUnmanaged([2]u32),

    pub fn parse(a: std.mem.Allocator, bytes: []const u8) !ParsedZig {
        const src_z = try a.allocSentinel(u8, bytes.len, 0);
        errdefer a.free(src_z);
        @memcpy(src_z, bytes);
        var tree = try std.zig.Ast.parse(a, src_z, .{ .mode = .zig });
        errdefer tree.deinit(a);
        if (tree.errors.len != 0) return error.InvalidZigSource;
        return .{ .src_z = src_z, .tree = tree, .tests = try testBlocks(a, &tree) };
    }

    pub fn deinit(self: *ParsedZig, a: std.mem.Allocator) void {
        self.tests.deinit(a);
        self.tree.deinit(a);
        a.free(self.src_z);
    }

    pub fn inTest(self: *const ParsedZig, tok: usize) bool {
        for (self.tests.items) |t| {
            if (tok >= t[0] and tok <= t[1]) return true;
        }
        return false;
    }

    /// `@import("...")` at token `ti`: the name, which the caller frees. Null if there is none.
    pub fn importAt(self: *const ParsedZig, a: std.mem.Allocator, ti: usize) !?[]u8 {
        const tree = &self.tree;
        const n = tree.tokens.len;
        const tok: u32 = @intCast(ti);
        if (tree.tokenTag(tok) != .builtin or ti + 3 >= n or !std.mem.eql(u8, tree.tokenSlice(tok), "@import")) return null;
        if (tree.tokenTag(tok + 1) != .l_paren or tree.tokenTag(tok + 2) != .string_literal) return null;
        if (tree.tokenTag(tok + 3) != .r_paren and
            !(ti + 4 < n and tree.tokenTag(tok + 3) == .comma and tree.tokenTag(tok + 4) == .r_paren)) return null;
        return std.zig.string_literal.parseAlloc(a, tree.tokenSlice(tok + 2)) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            else => return error.InvalidZigSource,
        };
    }
};

fn testBlocks(a: std.mem.Allocator, tree: *const std.zig.Ast) !std.ArrayListUnmanaged([2]u32) {
    var blocks: std.ArrayListUnmanaged([2]u32) = .empty;
    errdefer blocks.deinit(a);
    const n_toks = tree.tokens.len;
    var ti: usize = 0;
    while (ti < n_toks) : (ti += 1) {
        const tok: u32 = @intCast(ti);
        if (tree.tokenTag(tok) != .keyword_test) continue;
        var j: usize = ti + 1;
        while (j < n_toks and tree.tokenTag(@intCast(j)) != .l_brace) : (j += 1) {}
        if (j >= n_toks) break;
        var depth: usize = 1;
        j += 1;
        while (j < n_toks and depth > 0) : (j += 1) {
            const jt = tree.tokenTag(@intCast(j));
            if (jt == .l_brace) depth += 1 else if (jt == .r_brace) depth -= 1;
        }
        const end_tok: u32 = @intCast(j - 1);
        try blocks.append(a, .{ tok, end_tok });
        ti = end_tok;
    }
    return blocks;
}

fn scanPackageZigFiles(
    a: std.mem.Allocator,
    dir_fd: fsopen.Fd,
    pkg_rel_prefix: []const u8,
    rec: *ManifestRecord,
    dir_to_pkg_name: *const std.StringHashMapUnmanaged([]const u8),
    import_map: *const ImportMap,
    opts: CheckOptions,
    aux_hits: []usize,
    first_err: *?anyerror,
) !void {
    const is_core = std.mem.eql(u8, rec.dir_rel, CORE);
    var it = try fsopen.iterate(a, dir_fd);
    defer it.deinit();
    while (try it.next()) |ent| {
        if (shouldSkipWalkDir(ent.name)) continue;
        const rel = if (pkg_rel_prefix.len == 0)
            try a.dupe(u8, ent.name)
        else
            try std.fmt.allocPrint(a, "{s}/{s}", .{ pkg_rel_prefix, ent.name });
        defer a.free(rel);

        if (ent.kind == .directory) {
            var sub = fsopen.openDirBeneath(a, dir_fd, ent.name) catch continue;
            defer sub.close();
            // Do not descend into nested packages that have their own quickpack.yaml.
            if (fileExistsBeneath(a, sub.fd, ".", "quickpack.yaml")) continue;
            try scanPackageZigFiles(a, sub.fd, rel, rec, dir_to_pkg_name, import_map, opts, aux_hits, first_err);
            continue;
        }
        if (ent.kind != .file or !std.mem.endsWith(u8, ent.name, ".zig")) continue;
        // Skip package's own `build.zig` (checked separately by A1 zon-unused).
        if (std.mem.eql(u8, rel, "build.zig")) continue;

        const bytes = try fsopen.readAlloc(a, dir_fd, ent.name, .{ .source = .project, .max_bytes = 4 * 1024 * 1024 });
        defer a.free(bytes);

        var parsed = ParsedZig.parse(a, bytes) catch |err| {
            logFail(opts.quiet, "[package-deps-check] A1 FAIL {s}/{s}: invalid Zig syntax\n", .{ rec.dir_rel, rel });
            recordErr(first_err, err);
            continue;
        };
        defer parsed.deinit(a);

        const file_is_test = isTestRelPath(rel);
        var ti: usize = 0;
        while (ti < parsed.tree.tokens.len) : (ti += 1) {
            const found = parsed.importAt(a, ti) catch |err| {
                if (err == error.OutOfMemory) return err;
                recordErr(first_err, err);
                continue;
            };
            const mod_name = found orelse continue;
            defer a.free(mod_name);

            const is_test_import = file_is_test or parsed.inTest(ti);
            const full_rel = try std.fmt.allocPrint(a, "{s}/{s}", .{ rec.dir_rel, rel });
            defer a.free(full_rel);

            // Builtins and relative `.zig` files.
            if (std.mem.eql(u8, mod_name, "std") or
                std.mem.eql(u8, mod_name, "builtin") or
                std.mem.eql(u8, mod_name, "root") or
                std.mem.endsWith(u8, mod_name, ".zig"))
            {
                ti += 3;
                continue;
            }
            if (std.mem.eql(u8, mod_name, "quicksilver")) {
                if (dir_to_pkg_name.get(CORE)) |core_name| try rec.recordRef(a, core_name, full_rel, true);
                ti += 3;
                continue;
            }
            // A5 checks the modules that the core gets from above.
            if (is_core and isHookOfFile(opts.core_hooks, mod_name, full_rel)) {
                ti += 3;
                continue;
            }
            // Group-local `units`.
            if (std.mem.eql(u8, mod_name, "units")) {
                var is_tabled = false;
                if (groupOfDir(rec.dir_rel)) |group| {
                    for (opts.tabled_group_dirs) |tg| {
                        if (std.mem.eql(u8, group.name(), tg)) {
                            is_tabled = true;
                            break;
                        }
                    }
                }
                if (is_tabled) {
                    ti += 3;
                    continue;
                }
            }

            const aux_row: ?usize = for (opts.owned_aux_modules, 0..) |aux, ai| {
                if (std.mem.eql(u8, mod_name, aux.mod)) break ai;
            } else null;
            if (aux_row) |ai| {
                aux_hits[ai] += 1;
                try rec.recordRef(a, opts.owned_aux_modules[ai].pkg, full_rel, is_test_import);
            } else if (import_map.entries.get(mod_name)) |resolved| {
                switch (resolved) {
                    .options => {},
                    .external => {
                        try rec.recordRef(a, mod_name, full_rel, is_test_import);
                    },
                    .single_dir => |owner_dir| {
                        if (std.mem.eql(u8, owner_dir, ".") or std.mem.eql(u8, owner_dir, rec.dir_rel)) {
                            // Root-owned or self-import.
                        } else if (dir_to_pkg_name.get(owner_dir)) |target_pkg_name| {
                            // As for `quicksilver`, a module of the core needs no manifest entry.
                            try rec.recordRef(a, target_pkg_name, full_rel, is_test_import or std.mem.eql(u8, owner_dir, CORE));
                        } else {
                            // Owned by a Zig-only package with no quickpack.yaml (e.g. fsopen, qsenv, qsyaml).
                        }
                    },
                    .multi_generated => {
                        logFail(
                            opts.quiet,
                            "[package-deps-check] A1 FAIL {s}: multi-package generated @import(\"{s}\") has no OWNED_AUX_MODULES row\n",
                            .{ full_rel, mod_name },
                        );
                        recordErr(first_err, error.UnknownZigImport);
                    },
                }
            } else if (!(is_core and isUnconfigured(opts.unconfigured_paths, full_rel))) {
                logFail(
                    opts.quiet,
                    "[package-deps-check] A1 FAIL {s}: unknown @import(\"{s}\") not in configured build graph\n",
                    .{ full_rel, mod_name },
                );
                recordErr(first_err, error.UnknownZigImport);
            }
            ti += 3;
        }
    }
}

/// Parse `.dependencies = .{ .<name> = ... }` keys from a `build.zig.zon` file using `std.zig.Ast`.
pub fn parseZonDepKeys(a: std.mem.Allocator, zon_bytes: []const u8) ![][]u8 {
    const src_z = try a.allocSentinel(u8, zon_bytes.len, 0);
    defer a.free(src_z);
    @memcpy(src_z, zon_bytes);
    var tree = try std.zig.Ast.parse(a, src_z, .{ .mode = .zon });
    defer tree.deinit(a);
    if (tree.errors.len != 0) return error.InvalidZigSource;

    var keys: std.ArrayListUnmanaged([]u8) = .empty;
    errdefer {
        for (keys.items) |k| a.free(k);
        keys.deinit(a);
    }

    const n_toks = tree.tokens.len;
    var ti: usize = 0;
    while (ti + 4 < n_toks) : (ti += 1) {
        const tok: u32 = @intCast(ti);
        if (tree.tokenTag(tok) == .period and
            tree.tokenTag(tok + 1) == .identifier and
            std.mem.eql(u8, tree.tokenSlice(tok + 1), "dependencies") and
            tree.tokenTag(tok + 2) == .equal and
            tree.tokenTag(tok + 3) == .period and
            tree.tokenTag(tok + 4) == .l_brace)
        {
            var j: usize = ti + 5;
            var depth: usize = 1;
            while (j < n_toks and depth > 0) : (j += 1) {
                const jt = tree.tokenTag(@intCast(j));
                if (jt == .l_brace) {
                    depth += 1;
                } else if (jt == .r_brace) {
                    depth -= 1;
                } else if (depth == 1 and jt == .period and j + 2 < n_toks and
                    tree.tokenTag(@intCast(j + 1)) == .identifier and
                    tree.tokenTag(@intCast(j + 2)) == .equal)
                {
                    const raw_ident = tree.tokenSlice(@intCast(j + 1));
                    const unquoted = if (std.mem.startsWith(u8, raw_ident, "@\"") and raw_ident.len >= 3)
                        std.zig.string_literal.parseAlloc(a, raw_ident[1..]) catch return error.InvalidZigSource
                    else
                        try a.dupe(u8, raw_ident);
                    try keys.append(a, unquoted);
                }
            }
            break;
        }
    }
    return keys.toOwnedSlice(a);
}

/// A1: a package with a `build.zig.zon` says there which neighbours it reads. A `"../..."` path in its `build.zig` must lead into a declared
/// `.path` dependency or stand in `OUTSIDE_READS`. Otherwise the package looks as if it built alone, and `check-package-graph.sh` E2 tries that.
fn checkOutsideReads(
    a: std.mem.Allocator,
    dir_rel: []const u8,
    build_rel: []const u8,
    zon_bytes: []const u8,
    build_bytes: []const u8,
    opts: CheckOptions,
    hits: []usize,
    first_err: *?anyerror,
) !void {
    var arena_state = std.heap.ArenaAllocator.init(a);
    defer arena_state.deinit();
    const arena = arena_state.allocator();

    var declared: std.ArrayListUnmanaged([]const u8) = .empty;
    const zon = try std.zig.Ast.parse(arena, try std.mem.concatWithSentinel(arena, u8, &.{zon_bytes}, 0), .{ .mode = .zon });
    if (zon.errors.len != 0) return error.InvalidZigSource;
    for (0..zon.tokens.len -| 3) |ti| {
        const tok: u32 = @intCast(ti);
        if (zon.tokenTag(tok) != .period or zon.tokenTag(tok + 1) != .identifier or zon.tokenTag(tok + 2) != .equal or
            zon.tokenTag(tok + 3) != .string_literal or !std.mem.eql(u8, zon.tokenSlice(tok + 1), "path")) continue;
        const path = std.zig.string_literal.parseAlloc(arena, zon.tokenSlice(tok + 3)) catch return error.InvalidZigSource;
        try declared.append(arena, try std.fs.path.resolvePosix(arena, &.{ "/", dir_rel, path }));
    }

    const build = try std.zig.Ast.parse(arena, try std.mem.concatWithSentinel(arena, u8, &.{build_bytes}, 0), .{ .mode = .zig });
    if (build.errors.len != 0) return error.InvalidZigSource;
    next: for (0..build.tokens.len) |ti| {
        const tok: u32 = @intCast(ti);
        if (build.tokenTag(tok) != .string_literal) continue;
        const path = std.zig.string_literal.parseAlloc(arena, build.tokenSlice(tok)) catch return error.InvalidZigSource;
        if (!std.mem.startsWith(u8, path, "../")) continue;
        const target = try std.fs.path.resolvePosix(arena, &.{ "/", dir_rel, path });
        for (declared.items) |d| {
            if (std.mem.eql(u8, target, d) or (std.mem.startsWith(u8, target, d) and target[d.len] == '/')) continue :next;
        }
        for (opts.outside_reads, hits) |row, *hit| {
            if (std.mem.eql(u8, row.build_rel, build_rel) and std.mem.eql(u8, row.path, path)) {
                hit.* += 1;
                continue :next;
            }
        }
        logFail(
            opts.quiet,
            "[package-deps-check] A1 FAIL {s}: reads '{s}', which its build.zig.zon does not declare (declare the neighbour and use b.dependency)\n",
            .{ build_rel, path },
        );
        recordErr(first_err, error.UndeclaredNeighbour);
    }
}

/// Scan a `build.zig` file via `std.zig.Ast` for dependency names used in
/// `*.dependency("name", ...)`, `*.lazyDependency("name", ...)`, or `@import("name")`.
pub fn collectBuildZigUsedDeps(a: std.mem.Allocator, build_bytes: []const u8) !std.StringHashMapUnmanaged(void) {
    var parsed = try ParsedZig.parse(a, build_bytes);
    defer parsed.deinit(a);
    const tree = &parsed.tree;
    const n_toks = tree.tokens.len;

    var used: std.StringHashMapUnmanaged(void) = .empty;
    errdefer {
        var it = used.keyIterator();
        while (it.next()) |k| a.free(k.*);
        used.deinit(a);
    }

    var ti: usize = 0;
    while (ti + 3 < n_toks) : (ti += 1) {
        const tok: u32 = @intCast(ti);
        const tag = tree.tokenTag(tok);
        const is_dep_call = (tag == .period and
            tree.tokenTag(tok + 1) == .identifier and
            (std.mem.eql(u8, tree.tokenSlice(tok + 1), "dependency") or
                std.mem.eql(u8, tree.tokenSlice(tok + 1), "lazyDependency")) and
            ti + 4 < n_toks and
            tree.tokenTag(tok + 2) == .l_paren and
            tree.tokenTag(tok + 3) == .string_literal);

        if (is_dep_call) {
            const name = std.zig.string_literal.parseAlloc(a, tree.tokenSlice(tok + 3)) catch continue;
            const gop = try used.getOrPut(a, name);
            if (gop.found_existing) a.free(name) else gop.key_ptr.* = name;
            ti += 3;
            continue;
        }

        const is_import = (tag == .builtin and
            std.mem.eql(u8, tree.tokenSlice(tok), "@import") and
            tree.tokenTag(tok + 1) == .l_paren and
            tree.tokenTag(tok + 2) == .string_literal);
        if (is_import) {
            const name = std.zig.string_literal.parseAlloc(a, tree.tokenSlice(tok + 2)) catch continue;
            const gop = try used.getOrPut(a, name);
            if (gop.found_existing) a.free(name) else gop.key_ptr.* = name;
            ti += 2;
        }
    }
    return used;
}

/// Whether two names of a package are equal: `quickpack.yaml` has `-` where `build.zig.zon` has `_`.
fn samePackageName(a: []const u8, b: []const u8) bool {
    if (a.len != b.len) return false;
    for (a, b) |x, y| {
        if ((if (x == '-') '_' else x) != (if (y == '-') '_' else y)) return false;
    }
    return true;
}

/// Whether the `build.zig` of the package imports the `build.zig` of `dep_name`, or takes its builder
/// (`b.dependency("name", .{}).builder`) to read its files. Only to ask for the module of a package does not count: then a
/// source file must import the module.
fn buildZigUses(a: std.mem.Allocator, repo_fd: fsopen.Fd, dir_rel: []const u8, dep_name: []const u8) !bool {
    if (!fileExistsBeneath(a, repo_fd, dir_rel, "build.zig")) return false;
    const build_rel = try std.fmt.allocPrint(a, "{s}/build.zig", .{dir_rel});
    defer a.free(build_rel);
    const bytes = try fsopen.readAlloc(a, repo_fd, build_rel, .{ .source = .project, .max_bytes = 4 * 1024 * 1024 });
    defer a.free(bytes);
    var parsed = try ParsedZig.parse(a, bytes);
    defer parsed.deinit(a);
    const tree = &parsed.tree;
    for (0..tree.tokens.len -| 2) |ti| {
        const tok: u32 = @intCast(ti);
        if (tree.tokenTag(tok + 2) != .string_literal) continue;
        const name = tree.tokenSlice(tok + 2);
        if (!samePackageName(name[1 .. name.len - 1], dep_name)) continue;
        if (tokensAre(tree, ti, &.{"@import"})) return true;
        if (tokensAre(tree, ti, &.{ "dependency", "(" }) and
            tokensAre(tree, ti + 3, &.{ ",", ".", "{", "}", ")", ".", "builder" })) return true;
    }
    return false;
}

/// A module that a `build.zig` makes from a source file of another package.
pub const ForeignModule = struct {
    /// The path as written, for example `../quickengine/src/root.zig`.
    root: []u8,
    imports: std.StringHashMapUnmanaged(void) = .empty,

    fn deinit(self: *ForeignModule, a: std.mem.Allocator) void {
        a.free(self.root);
        freeNames(a, &self.imports);
    }
};

fn freeNames(a: std.mem.Allocator, names: *std.StringHashMapUnmanaged(void)) void {
    var it = names.keyIterator();
    while (it.next()) |k| a.free(k.*);
    names.deinit(a);
}

fn putName(a: std.mem.Allocator, names: *std.StringHashMapUnmanaged(void), name: []const u8) !void {
    const gop = try names.getOrPut(a, name);
    if (gop.found_existing) return;
    gop.key_ptr.* = a.dupe(u8, name) catch |err| {
        _ = names.remove(name);
        return err;
    };
}

/// True if the tokens from `first` on spell `want`, for example `&.{ ".", "imports", "=" }`.
fn tokensAre(tree: *const std.zig.Ast, first: usize, want: []const []const u8) bool {
    if (first + want.len > tree.tokens.len) return false;
    for (want, first..) |w, i| {
        if (!std.mem.eql(u8, tree.tokenSlice(@intCast(i)), w)) return false;
    }
    return true;
}

/// A3: every module options literal whose root is `b.path("../<package>/....zig")`, with the names of its `.imports` literal and
/// of later `<module>.addImport("name", ...)` calls in the same block. What cannot be read from the file is refused: a root or an
/// `.imports` that is no literal, and a module name that the block declares twice.
pub fn collectForeignModules(a: std.mem.Allocator, build_bytes: []const u8) !std.ArrayListUnmanaged(ForeignModule) {
    var parsed = try ParsedZig.parse(a, build_bytes);
    defer parsed.deinit(a);
    const tree = &parsed.tree;
    const n = tree.tokens.len;
    var out: std.ArrayListUnmanaged(ForeignModule) = .empty;
    errdefer {
        for (out.items) |*m| m.deinit(a);
        out.deinit(a);
    }
    var ti: usize = 0;
    while (ti < n) : (ti += 1) {
        if (!tokensAre(tree, ti, &.{ ".", "root_source_file", "=", "b", ".", "path", "(" })) continue;
        if (!tokensAre(tree, ti + 8, &.{")"}) or tree.tokenTag(@intCast(ti + 7)) != .string_literal) return error.InvalidZigSource;
        const root = std.zig.string_literal.parseAlloc(a, tree.tokenSlice(@intCast(ti + 7))) catch return error.InvalidZigSource;
        if (!std.mem.startsWith(u8, root, "../") or !std.mem.endsWith(u8, root, ".zig")) {
            a.free(root);
            continue;
        }
        var m: ForeignModule = .{ .root = root };
        errdefer m.deinit(a);

        var open = ti; // the brace of this literal
        var depth: usize = 1;
        while (depth > 0) {
            if (open == 0) return error.InvalidZigSource;
            open -= 1;
            switch (tree.tokenTag(@intCast(open))) {
                .r_brace => depth += 1,
                .l_brace => depth -= 1,
                else => {},
            }
        }
        depth = 1;
        var j = open + 1;
        var in_imports = false;
        while (j < n and depth > 0) : (j += 1) {
            switch (tree.tokenTag(@intCast(j))) {
                .l_brace => depth += 1,
                .r_brace => {
                    depth -= 1;
                    if (depth == 1) in_imports = false;
                },
                .period => if (depth == 1 and tokensAre(tree, j, &.{ ".", "imports", "=" })) {
                    if (!tokensAre(tree, j + 3, &.{ "&", ".", "{" })) return error.InvalidZigSource;
                    in_imports = true;
                } else if (in_imports and tokensAre(tree, j, &.{ ".", "name", "=" })) {
                    if (j + 3 >= n or tree.tokenTag(@intCast(j + 3)) != .string_literal) return error.InvalidZigSource;
                    const name = std.zig.string_literal.parseAlloc(a, tree.tokenSlice(@intCast(j + 3))) catch return error.InvalidZigSource;
                    defer a.free(name);
                    try putName(a, &m.imports, name);
                },
                else => {},
            }
        }
        // `const v = b.createModule(.{` or `const v = b.addModule("name", .{`: v's own block, for v.addImport().
        const call = open - @min(open, @as(usize, if (tokensAre(tree, open - @min(open, 2), &.{ ",", "." })) 5 else 3));
        const makes = tokensAre(tree, call, &.{ "createModule", "(" }) or tokensAre(tree, call, &.{ "addModule", "(" });
        if (makes and call >= 4 and tokensAre(tree, call - 3, &.{ "=", "b", "." }) and tree.tokenTag(@intCast(call - 4)) == .identifier) {
            const v = tree.tokenSlice(@intCast(call - 4));
            const block = blockAround(tree, call - 4);
            var declared: usize = 0;
            var k = block.start;
            while (k < block.end) : (k += 1) {
                if (tokensAre(tree, k, &.{ "const", v }) or tokensAre(tree, k, &.{ "var", v })) declared += 1;
                if (k < j or !tokensAre(tree, k, &.{ v, ".", "addImport", "(" })) continue;
                if (tree.tokenTag(@intCast(k + 4)) != .string_literal) return error.InvalidZigSource;
                const name = std.zig.string_literal.parseAlloc(a, tree.tokenSlice(@intCast(k + 4))) catch return error.InvalidZigSource;
                defer a.free(name);
                try putName(a, &m.imports, name);
            }
            if (declared != 1) return error.InvalidZigSource;
        }
        try out.append(a, m);
    }
    return out;
}

/// The tokens of the innermost `{ ... }` around token `at`.
fn blockAround(tree: *const std.zig.Ast, at: usize) struct { start: usize, end: usize } {
    var start = at;
    var depth: usize = 1;
    while (start > 0 and depth > 0) {
        start -= 1;
        switch (tree.tokenTag(@intCast(start))) {
            .r_brace => depth += 1,
            .l_brace => depth -= 1,
            else => {},
        }
    }
    var end = at;
    depth = 1;
    while (end < tree.tokens.len and depth > 0) : (end += 1) {
        switch (tree.tokenTag(@intCast(end))) {
            .l_brace => depth += 1,
            .r_brace => depth -= 1,
            else => {},
        }
    }
    return .{ .start = start, .end = end };
}

/// `<dir>/<rel>` without `.` and `..`. Null if it leaves the repository.
fn joinRel(a: std.mem.Allocator, dir: []const u8, rel: []const u8) !?[]u8 {
    var parts: std.ArrayListUnmanaged([]const u8) = .empty;
    defer parts.deinit(a);
    for ([_][]const u8{ dir, rel }) |p| {
        var it = std.mem.tokenizeScalar(u8, p, '/');
        while (it.next()) |x| {
            if (std.mem.eql(u8, x, ".")) continue;
            if (std.mem.eql(u8, x, "..")) {
                if (parts.pop() == null) return null;
            } else try parts.append(a, x);
        }
    }
    return try std.mem.join(a, "/", parts.items);
}

/// The named imports of a module: of `file` and of every file that it reaches by `@import("x.zig")`. `needed`: used outside `test`
/// blocks. `known`: used anywhere, also in tests. A file that only a test reaches adds to `known` only.
fn collectModuleImports(
    a: std.mem.Allocator,
    repo_fd: fsopen.Fd,
    file: []const u8,
    from_test: bool,
    seen: *[2]std.StringHashMapUnmanaged(void),
    needed: *std.StringHashMapUnmanaged(void),
    known: *std.StringHashMapUnmanaged(void),
) !void {
    const mine = &seen[@intFromBool(from_test)];
    if (mine.contains(file)) return;
    try putName(a, mine, file);
    const bytes = try fsopen.readAlloc(a, repo_fd, file, .{ .source = .project, .max_bytes = 16 * 1024 * 1024 });
    defer a.free(bytes);
    var parsed = try ParsedZig.parse(a, bytes);
    defer parsed.deinit(a);
    for (0..parsed.tree.tokens.len) |ti| {
        const name = try parsed.importAt(a, ti) orelse continue;
        defer a.free(name);
        const in_test = from_test or parsed.inTest(ti);
        if (std.mem.endsWith(u8, name, ".zig")) {
            const next = try joinRel(a, std.fs.path.dirname(file) orelse "", name) orelse return error.InvalidZigSource;
            defer a.free(next);
            try collectModuleImports(a, repo_fd, next, in_test, seen, needed, known);
        } else if (!std.mem.endsWith(u8, name, ".zon") and !std.mem.eql(u8, name, "std") and !std.mem.eql(u8, name, "builtin") and !std.mem.eql(u8, name, "root")) {
            try putName(a, known, name);
            if (!in_test) try putName(a, needed, name);
        }
    }
}

/// Every folder below a package root of `roots.tsv` that holds a file called `name`.
fn discoverInPackageRoots(a: std.mem.Allocator, repo_fd: fsopen.Fd, name: []const u8, out: *std.ArrayListUnmanaged([]u8)) !void {
    for (repo_roots.package_roots) |r| {
        if (!isDirBeneath(a, repo_fd, r)) continue;
        var dir = try fsopen.openDirBeneath(a, repo_fd, r);
        defer dir.close();
        try discoverFiles(a, dir.fd, r, name, out);
    }
}

/// A3 for every `build.zig` below a package root.
fn checkForeignModules(a: std.mem.Allocator, repo_fd: fsopen.Fd, quiet: bool, first_err: *?anyerror) !void {
    var dirs: std.ArrayListUnmanaged([]u8) = .empty;
    defer {
        for (dirs.items) |d| a.free(d);
        dirs.deinit(a);
    }
    try discoverInPackageRoots(a, repo_fd, "build.zig", &dirs);
    for (dirs.items) |dir| {
        const build_rel = try std.fmt.allocPrint(a, "{s}/build.zig", .{dir});
        defer a.free(build_rel);
        const bytes = try fsopen.readAlloc(a, repo_fd, build_rel, .{ .source = .project, .max_bytes = 4 * 1024 * 1024 });
        defer a.free(bytes);
        var mods = collectForeignModules(a, bytes) catch |err| {
            logFail(quiet, "[package-deps-check] A3 FAIL {s}: cannot read its modules ({s}); write .imports and names as literals\n", .{ build_rel, @errorName(err) });
            return err;
        };
        defer {
            for (mods.items) |*m| m.deinit(a);
            mods.deinit(a);
        }
        for (mods.items) |*m| {
            var seen: [2]std.StringHashMapUnmanaged(void) = .{ .empty, .empty };
            defer for (&seen) |*x| freeNames(a, x);
            var needed: std.StringHashMapUnmanaged(void) = .empty;
            defer freeNames(a, &needed);
            var known: std.StringHashMapUnmanaged(void) = .empty;
            defer freeNames(a, &known);
            const file = try joinRel(a, dir, m.root) orelse return error.InvalidZigSource;
            defer a.free(file);
            collectModuleImports(a, repo_fd, file, false, &seen, &needed, &known) catch |err| {
                logFail(quiet, "[package-deps-check] A3 FAIL {s}: cannot read the sources of '{s}' ({s})\n", .{ build_rel, m.root, @errorName(err) });
                return err;
            };
            var it = needed.keyIterator();
            while (it.next()) |k| if (!m.imports.contains(k.*)) {
                logFail(quiet, "[package-deps-check] A3 FAIL {s}: the module of '{s}' lacks the import '{s}', which its source uses\n", .{ build_rel, m.root, k.* });
                recordErr(first_err, error.MissingModuleImport);
            };
            it = m.imports.keyIterator();
            while (it.next()) |k| if (!known.contains(k.*)) {
                logFail(quiet, "[package-deps-check] A3 FAIL {s}: the module of '{s}' has the import '{s}', which its source does not use\n", .{ build_rel, m.root, k.* });
                recordErr(first_err, error.UnusedModuleImport);
            };
        }
    }
}

const GPU_TEST_ROOT = "gpu_tests.zig";
const CORE_GPU_TESTS = CORE ++ "/gpu_tests";

/// `<package root>/<package>/test/gpu/...`
fn isPackageGpuTest(path: []const u8) bool {
    return repo_roots.packageRootOf(path) != null and std.mem.indexOf(u8, path, "/test/gpu/") != null;
}

/// A4: the folder of the GPU test root is the whole repository, so Zig itself lets it, and every file that it imports, reach any file.
fn checkGpuTestImports(a: std.mem.Allocator, repo_fd: fsopen.Fd, quiet: bool, first_err: *?anyerror) !void {
    var listed: std.StringHashMapUnmanaged(void) = .empty;
    defer freeNames(a, &listed);
    if (fileExistsBeneath(a, repo_fd, ".", GPU_TEST_ROOT)) {
        var paths: std.ArrayListUnmanaged([]u8) = .empty;
        defer {
            for (paths.items) |p| a.free(p);
            paths.deinit(a);
        }
        try collectPathImports(a, repo_fd, GPU_TEST_ROOT, &paths);
        for (paths.items) |p| {
            const plain = try joinRel(a, "", p);
            defer if (plain) |x| a.free(x);
            const allowed = plain != null and std.mem.eql(u8, plain.?, p) and
                (isUnder(p, CORE_GPU_TESTS) or isPackageGpuTest(p));
            if (!allowed) {
                logFail(quiet, "[package-deps-check] A4 FAIL {s}: @import(\"{s}\"); it may import modules, " ++ CORE_GPU_TESTS ++ "/ and packages/*/test/gpu/ only\n", .{ GPU_TEST_ROOT, p });
                recordErr(first_err, error.ForbiddenGpuTestImport);
            }
            try putName(a, &listed, p);
        }
        for (paths.items) |p| try addReachedGpuTests(a, repo_fd, p, &listed);
    }
    if (isDirBeneath(a, repo_fd, CORE_GPU_TESTS)) {
        const build_bytes = if (fileExistsBeneath(a, repo_fd, ".", "build.zig"))
            try fsopen.readAlloc(a, repo_fd, "build.zig", .{ .source = .project, .max_bytes = 4 * 1024 * 1024 })
        else
            try a.dupe(u8, "");
        defer a.free(build_bytes);
        var core = try fsopen.openDirBeneath(a, repo_fd, CORE_GPU_TESTS);
        defer core.close();
        try checkCoreGpuTests(a, repo_fd, core.fd, CORE_GPU_TESTS, build_bytes, &listed, quiet, first_err);
    }
    for (repo_roots.package_roots) |r| {
        if (!isDirBeneath(a, repo_fd, r)) continue;
        var dir = try fsopen.openDirBeneath(a, repo_fd, r);
        defer dir.close();
        try checkPackageGpuTests(a, repo_fd, dir.fd, r, &listed, quiet, first_err);
    }
}

/// Adds to `reached` the files under `CORE_GPU_TESTS` that `file` imports by path, and what those import.
fn addReachedGpuTests(a: std.mem.Allocator, repo_fd: fsopen.Fd, file: []const u8, reached: *std.StringHashMapUnmanaged(void)) !void {
    if (!std.mem.startsWith(u8, file, CORE_GPU_TESTS ++ "/")) return;
    // A missing file is a compile error of the test binary.
    if (!fileExistsBeneath(a, repo_fd, std.fs.path.dirname(file).?, std.fs.path.basename(file))) return;
    var paths: std.ArrayListUnmanaged([]u8) = .empty;
    defer {
        for (paths.items) |p| a.free(p);
        paths.deinit(a);
    }
    try collectPathImports(a, repo_fd, file, &paths);
    for (paths.items) |p| {
        const next = try joinRel(a, std.fs.path.dirname(file).?, p) orelse continue;
        defer a.free(next);
        if (reached.contains(next)) continue;
        try putName(a, reached, next);
        try addReachedGpuTests(a, repo_fd, next, reached);
    }
}

fn checkCoreGpuTests(
    a: std.mem.Allocator,
    repo_fd: fsopen.Fd,
    dir_fd: fsopen.Fd,
    prefix: []const u8,
    build_bytes: []const u8,
    reached: *const std.StringHashMapUnmanaged(void),
    quiet: bool,
    first_err: *?anyerror,
) !void {
    var it = try fsopen.iterate(a, dir_fd);
    defer it.deinit();
    while (try it.next()) |ent| {
        const rel = try std.fmt.allocPrint(a, "{s}/{s}", .{ prefix, ent.name });
        defer a.free(rel);
        if (ent.kind == .directory) {
            var sub = try fsopen.openDirBeneath(a, dir_fd, ent.name);
            defer sub.close();
            try checkCoreGpuTests(a, repo_fd, sub.fd, rel, build_bytes, reached, quiet, first_err);
            continue;
        }
        if (ent.kind != .file or !std.mem.endsWith(u8, rel, ".zig")) continue;
        if (!reached.contains(rel)) {
            // A file that build.zig names is the root of its own test binary.
            const as_root = try std.fmt.allocPrint(a, ".root_source_file = b.path(\"{s}\")", .{rel});
            defer a.free(as_root);
            if (std.mem.indexOf(u8, build_bytes, as_root) == null) {
                logFail(quiet, "[package-deps-check] A4 FAIL {s}: {s} does not reach it, so its tests never run\n", .{ rel, GPU_TEST_ROOT });
                recordErr(first_err, error.UnlistedGpuTest);
            }
        }
        var paths: std.ArrayListUnmanaged([]u8) = .empty;
        defer {
            for (paths.items) |p| a.free(p);
            paths.deinit(a);
        }
        try collectPathImports(a, repo_fd, rel, &paths);
        for (paths.items) |p| {
            const target = try joinRel(a, prefix, p);
            defer if (target) |t| a.free(t);
            if (target == null or !isUnder(target.?, CORE)) {
                logFail(quiet, "[package-deps-check] A4 FAIL {s}: @import(\"{s}\"); a path import of a core GPU test stays inside " ++ CORE ++ "/\n", .{ rel, p });
                recordErr(first_err, error.ForbiddenGpuTestImport);
            }
        }
    }
}

fn checkPackageGpuTests(
    a: std.mem.Allocator,
    repo_fd: fsopen.Fd,
    dir_fd: fsopen.Fd,
    prefix: []const u8,
    listed: *const std.StringHashMapUnmanaged(void),
    quiet: bool,
    first_err: *?anyerror,
) !void {
    var it = try fsopen.iterate(a, dir_fd);
    defer it.deinit();
    while (try it.next()) |ent| {
        if (shouldSkipWalkDir(ent.name)) continue;
        const rel = try std.fmt.allocPrint(a, "{s}/{s}", .{ prefix, ent.name });
        defer a.free(rel);
        if (ent.kind == .directory) {
            var sub = try fsopen.openDirBeneath(a, dir_fd, ent.name);
            defer sub.close();
            try checkPackageGpuTests(a, repo_fd, sub.fd, rel, listed, quiet, first_err);
            continue;
        }
        if (ent.kind != .file or !std.mem.endsWith(u8, rel, ".zig") or !isPackageGpuTest(rel)) continue;
        if (!listed.contains(rel)) {
            logFail(quiet, "[package-deps-check] A4 FAIL {s}: {s} does not import it, so its tests never run\n", .{ rel, GPU_TEST_ROOT });
            recordErr(first_err, error.UnlistedGpuTest);
        }
        var paths: std.ArrayListUnmanaged([]u8) = .empty;
        defer {
            for (paths.items) |p| a.free(p);
            paths.deinit(a);
        }
        try collectPathImports(a, repo_fd, rel, &paths);
        for (paths.items) |p| {
            logFail(quiet, "[package-deps-check] A4 FAIL {s}: @import(\"{s}\"); a GPU test of a package may import modules only\n", .{ rel, p });
            recordErr(first_err, error.ForbiddenGpuTestImport);
        }
    }
}

fn isUnder(path: []const u8, dir: []const u8) bool {
    return path.len > dir.len and std.mem.startsWith(u8, path, dir) and path[dir.len] == '/';
}

fn coreDepOf(core_deps: []const []const u8, path: []const u8) ?usize {
    for (core_deps, 0..) |d, i| {
        if (isUnder(path, d)) return i;
    }
    return null;
}

fn isUnconfigured(paths: []const []const u8, file: []const u8) bool {
    for (paths) |p| {
        if (std.mem.eql(u8, file, p) or (std.mem.endsWith(u8, p, "/") and std.mem.startsWith(u8, file, p))) return true;
    }
    return false;
}

/// The files below `dir_rel` that end with `suffix`, without build scripts.
fn collectFiles(a: std.mem.Allocator, dir_fd: fsopen.Fd, dir_rel: []const u8, suffix: []const u8, out: *std.ArrayListUnmanaged([]u8)) !void {
    var it = try fsopen.iterate(a, dir_fd);
    defer it.deinit();
    while (try it.next()) |ent| {
        if (shouldSkipWalkDir(ent.name)) continue;
        const rel = try std.fmt.allocPrint(a, "{s}/{s}", .{ dir_rel, ent.name });
        if (ent.kind == .directory) {
            defer a.free(rel);
            var sub = try fsopen.openDirBeneath(a, dir_fd, ent.name);
            defer sub.close();
            try collectFiles(a, sub.fd, rel, suffix, out);
        } else if (ent.kind == .file and std.mem.endsWith(u8, ent.name, suffix) and !std.mem.eql(u8, ent.name, "build.zig")) {
            errdefer a.free(rel);
            try out.append(a, rel);
        } else a.free(rel);
    }
}

const NamedImport = struct {
    name: []u8,
    in_test: bool,
};

/// The imports of `file` that name a module, without `std`, `builtin` and `root`.
fn collectNamedImports(a: std.mem.Allocator, repo_fd: fsopen.Fd, file: []const u8, out: *std.ArrayListUnmanaged(NamedImport)) !void {
    const bytes = try fsopen.readAlloc(a, repo_fd, file, .{ .source = .project, .max_bytes = 16 * 1024 * 1024 });
    defer a.free(bytes);
    var parsed = try ParsedZig.parse(a, bytes);
    defer parsed.deinit(a);
    for (0..parsed.tree.tokens.len) |ti| {
        const name = try parsed.importAt(a, ti) orelse continue;
        errdefer a.free(name);
        if (std.mem.endsWith(u8, name, ".zig") or std.mem.endsWith(u8, name, ".zon") or std.mem.eql(u8, name, "std") or
            std.mem.eql(u8, name, "builtin") or std.mem.eql(u8, name, "root"))
        {
            a.free(name);
            continue;
        }
        try out.append(a, .{ .name = name, .in_test = parsed.inTest(ti) });
    }
}

fn freeLists(a: std.mem.Allocator, files: *std.ArrayListUnmanaged([]u8), imports: *std.ArrayListUnmanaged(NamedImport)) void {
    for (files.items) |f| a.free(f);
    files.deinit(a);
    for (imports.items) |im| a.free(im.name);
    imports.deinit(a);
}

/// The first target of `name` that is not `<options>`, below `home`, or in a row of `core_deps` (whose hit it counts). Null: all are.
fn targetAbove(
    import_map: *const ImportMap,
    name: []const u8,
    home: []const u8,
    core_deps: []const []const u8,
    dep_hits: []usize,
) error{UnknownZigImport}!?[]const u8 {
    const targets = import_map.targets.get(name) orelse return error.UnknownZigImport;
    for (targets.items) |t| {
        if (std.mem.eql(u8, t, "<options>") or isUnder(t, home)) continue;
        const i = coreDepOf(core_deps, t) orelse return t;
        dep_hits[i] += 1;
    }
    return null;
}

/// A5: a file of the core, tests included, imports other files of the core, the rows of `CORE_DEPS` and its row of `CORE_HOOKS` or
/// `CORE_TEST_HELPERS` only. Outside its tests, a row of `CORE_DEPS` imports only its own folder and other rows, so no import leads from
/// the core to a package that depends on it.
fn checkCoreImports(
    a: std.mem.Allocator,
    repo_fd: fsopen.Fd,
    import_map: *const ImportMap,
    manifests: []const ManifestRecord,
    opts: CheckOptions,
    first_err: *?anyerror,
) !void {
    const dep_hits = try a.alloc(usize, opts.core_deps.len);
    defer a.free(dep_hits);
    @memset(dep_hits, 0);
    const hook_hits = try a.alloc(usize, opts.core_hooks.len);
    defer a.free(hook_hits);
    @memset(hook_hits, 0);

    for (opts.core_deps) |dep| {
        for (manifests) |m| {
            if (std.mem.eql(u8, m.dir_rel, dep) and !std.mem.eql(u8, m.pkg_kind, "lib")) {
                logFail(opts.quiet, "[package-deps-check] A5 FAIL CORE_DEPS row {s}: its kind is '{s}'; the core imports lib packages only\n", .{ dep, m.pkg_kind });
                recordErr(first_err, error.CoreDepNotLib);
            }
        }
    }

    var files: std.ArrayListUnmanaged([]u8) = .empty;
    var imports: std.ArrayListUnmanaged(NamedImport) = .empty;
    defer freeLists(a, &files, &imports);
    for (0..opts.core_deps.len + 1) |hi| {
        // The core must exist; a row whose folder is gone is stale.
        const home = if (hi == 0) CORE else opts.core_deps[hi - 1];
        if (hi > 0 and !isDirBeneath(a, repo_fd, home)) continue;
        for (files.items) |f| a.free(f);
        files.clearRetainingCapacity();
        {
            var dir = try fsopen.openDirBeneath(a, repo_fd, home);
            defer dir.close();
            try collectFiles(a, dir.fd, home, ".zig", &files);
            if (hi == 0) {
                var metal: std.ArrayListUnmanaged([]u8) = .empty;
                defer {
                    for (metal.items) |f| a.free(f);
                    metal.deinit(a);
                }
                try collectFiles(a, dir.fd, home, ".metal", &metal);
                for (metal.items) |file| {
                    logFail(opts.quiet, "[package-deps-check] A5 FAIL {s}: Metal kernel source in the core; move it to the package that owns the kernel\n", .{file});
                    recordErr(first_err, error.MetalSourceInCore);
                }
            }
        }
        for (files.items) |file| {
            if (hi > 0 and isTestRelPath(file[home.len + 1 ..])) continue;
            for (imports.items) |im| a.free(im.name);
            imports.clearRetainingCapacity();
            try collectNamedImports(a, repo_fd, file, &imports);
            next_import: for (imports.items) |im| {
                if (hi > 0 and im.in_test) continue;
                for (opts.core_hooks, hook_hits) |h, *n| {
                    if (std.mem.eql(u8, h.name, im.name) and std.mem.eql(u8, h.file, file)) {
                        n.* += 1;
                        continue :next_import;
                    }
                }
                const above = targetAbove(import_map, im.name, home, opts.core_deps, dep_hits) catch |err| {
                    if (isUnconfigured(opts.unconfigured_paths, file)) continue;
                    logFail(opts.quiet, "[package-deps-check] A5 FAIL {s}: unknown @import(\"{s}\") not in configured build graph\n", .{ file, im.name });
                    recordErr(first_err, err);
                    continue;
                } orelse continue;
                logFail(
                    opts.quiet,
                    "[package-deps-check] A5 FAIL {s}: @import(\"{s}\") reaches {s}, which is neither in {s} nor in CORE_DEPS\n",
                    .{ file, im.name, above, home },
                );
                recordErr(first_err, error.UpwardCoreImport);
            }
        }
    }

    if (!opts.check_stale) return;
    for (opts.core_deps, dep_hits) |dep, n| {
        if (n == 0) {
            logFail(opts.quiet, "[package-deps-check] A5 FAIL stale CORE_DEPS row '{s}': neither " ++ CORE ++ "/ nor another row imports it\n", .{dep});
            recordErr(first_err, error.StaleAllowlistEntry);
        }
    }
    for (opts.core_hooks, hook_hits) |h, n| {
        if (n == 0) {
            logFail(opts.quiet, "[package-deps-check] A5 FAIL stale CORE_HOOKS or CORE_TEST_HELPERS row '{s}' '{s}'\n", .{ h.name, h.file });
            recordErr(first_err, error.StaleAllowlistEntry);
        }
    }
}

/// The imports of `file` that name a file, not a module.
fn collectPathImports(a: std.mem.Allocator, repo_fd: fsopen.Fd, file: []const u8, out: *std.ArrayListUnmanaged([]u8)) !void {
    const bytes = try fsopen.readAlloc(a, repo_fd, file, .{ .source = .project, .max_bytes = 16 * 1024 * 1024 });
    defer a.free(bytes);
    var parsed = try ParsedZig.parse(a, bytes);
    defer parsed.deinit(a);
    for (0..parsed.tree.tokens.len) |ti| {
        const name = try parsed.importAt(a, ti) orelse continue;
        errdefer a.free(name);
        if (std.mem.endsWith(u8, name, ".zig") or std.mem.endsWith(u8, name, ".zon")) try out.append(a, name) else a.free(name);
    }
}

/// Extract step names from a `zig build ...` command string.
/// Returns `null` if `cmd` does not invoke `zig build`.
/// Returns an empty slice when `zig build` targets only the default `install` step.
pub fn extractZigBuildSteps(a: std.mem.Allocator, cmd: []const u8) !?[][]u8 {
    var it = std.mem.tokenizeAny(u8, cmd, " \t");
    const first = it.next() orelse return null;
    if (!std.mem.eql(u8, first, "zig")) return null;
    const second = it.next() orelse return null;
    if (!std.mem.eql(u8, second, "build")) return null;

    var steps: std.ArrayListUnmanaged([]u8) = .empty;
    errdefer {
        for (steps.items) |s| a.free(s);
        steps.deinit(a);
    }

    var skip_next = false;
    while (it.next()) |tok| {
        if (skip_next) {
            skip_next = false;
            continue;
        }
        if (std.mem.eql(u8, tok, "--") or
            std.mem.eql(u8, tok, "&&") or
            std.mem.eql(u8, tok, "||") or
            std.mem.eql(u8, tok, ";") or
            std.mem.eql(u8, tok, "|"))
        {
            break;
        }
        if (tok.len > 0 and tok[0] == '-') {
            // Options taking a separate following argument.
            if (std.mem.eql(u8, tok, "--cache-dir") or
                std.mem.eql(u8, tok, "--global-cache-dir") or
                std.mem.eql(u8, tok, "--prefix") or
                std.mem.eql(u8, tok, "--build-file") or
                std.mem.eql(u8, tok, "--summary") or
                std.mem.eql(u8, tok, "-p"))
            {
                skip_next = true;
            }
            continue;
        }
        try steps.append(a, try a.dupe(u8, tok));
    }
    return try steps.toOwnedSlice(a);
}

/// Parse the output of `zig build -l` into a list of step names.
pub fn parseZigBuildListOutput(a: std.mem.Allocator, stdout: []const u8) ![][]u8 {
    var steps: std.ArrayListUnmanaged([]u8) = .empty;
    errdefer {
        for (steps.items) |s| a.free(s);
        steps.deinit(a);
    }
    var it = std.mem.splitScalar(u8, stdout, '\n');
    while (it.next()) |raw| {
        const line = std.mem.trimEnd(u8, raw, "\r");
        if (line.len < 3) continue;
        // `zig build -l` indents every step line with two leading spaces:
        //   install (default)            Copy build artifacts to prefix path
        //   test                         Run unit tests
        if (line[0] != ' ' or line[1] != ' ' or line[2] == ' ') continue;
        const rest = line[2..];
        const end = std.mem.indexOfAny(u8, rest, " \t") orelse rest.len;
        if (end == 0) continue;
        try steps.append(a, try a.dupe(u8, rest[0..end]));
    }
    return steps.toOwnedSlice(a);
}

const StepCache = struct {
    map: std.StringHashMapUnmanaged([][]u8) = .empty,

    fn deinit(self: *StepCache, a: std.mem.Allocator) void {
        var it = self.map.iterator();
        while (it.next()) |kv| {
            a.free(kv.key_ptr.*);
            for (kv.value_ptr.*) |s| a.free(s);
            a.free(kv.value_ptr.*);
        }
        self.map.deinit(a);
    }

    fn hasStep(
        self: *StepCache,
        a: std.mem.Allocator,
        io: std.Io,
        dir_rel: []const u8,
        step_name: []const u8,
        opts: CheckOptions,
    ) !bool {
        if (opts.step_override) |ov| {
            const list = ov.find(dir_rel) orelse return false;
            for (list) |s| {
                if (std.mem.eql(u8, s, step_name)) return true;
            }
            return false;
        }

        if (opts.root_steps) |names| if (std.mem.eql(u8, dir_rel, ".")) {
            var it = std.mem.tokenizeScalar(u8, names, '\n');
            while (it.next()) |s| {
                if (std.mem.eql(u8, s, step_name)) return true;
            }
            return false;
        };

        const cached = self.map.get(dir_rel) orelse blk: {
            const zig_exe = opts.zig_exe orelse "zig";
            const repo_abs = opts.repo_abs_path orelse ".";
            const target_dir = if (std.mem.eql(u8, dir_rel, "."))
                try a.dupe(u8, repo_abs)
            else
                try std.fmt.allocPrint(a, "{s}/{s}", .{ repo_abs, dir_rel });
            defer a.free(target_dir);

            const build_file = try std.fmt.allocPrint(a, "{s}/build.zig", .{target_dir});
            defer a.free(build_file);

            var cmd_args: std.ArrayListUnmanaged([]const u8) = .empty;
            defer cmd_args.deinit(a);
            try cmd_args.appendSlice(a, &.{ zig_exe, "build", "--build-file", build_file });
            if (opts.zig_cache_dir) |cdir| {
                try cmd_args.appendSlice(a, &.{ "--cache-dir", cdir });
            }
            try cmd_args.append(a, "-l");
            if (std.mem.eql(u8, dir_rel, ".")) {
                try cmd_args.append(a, "-Dprecompile-metal=false");
            }

            const res = std.process.run(a, io, .{
                .argv = cmd_args.items,
                .stdout_limit = .limited(2 * 1024 * 1024),
                .stderr_limit = .limited(1024 * 1024),
            }) catch return error.BuildListFailed;
            defer a.free(res.stdout);
            defer a.free(res.stderr);

            if (res.term != .exited or res.term.exited != 0) {
                logFail(
                    opts.quiet,
                    "[package-deps-check] A2 FAIL `zig build -l` in '{s}' failed:\n{s}\n",
                    .{ dir_rel, res.stderr },
                );
                return error.BuildListFailed;
            }
            const parsed = try parseZigBuildListOutput(a, res.stdout);
            errdefer {
                for (parsed) |s| a.free(s);
                a.free(parsed);
            }
            const k = try a.dupe(u8, dir_rel);
            errdefer a.free(k);
            try self.map.put(a, k, parsed);
            break :blk parsed;
        };

        for (cached) |s| {
            if (std.mem.eql(u8, s, step_name)) return true;
        }
        return false;
    }
};

fn nearestUpwardBuildDir(a: std.mem.Allocator, repo_fd: fsopen.Fd, start_dir_rel: []const u8) !?[]u8 {
    var cur: []const u8 = start_dir_rel;
    while (true) {
        if (fileExistsBeneath(a, repo_fd, cur, "build.zig")) {
            return try a.dupe(u8, cur);
        }
        if (std.mem.eql(u8, cur, ".") or cur.len == 0) break;
        cur = std.fs.path.dirname(cur) orelse ".";
    }
    return null;
}

fn matchD8Allow(d8: []const D8AllowEntry, hits: []usize, manifest_rel: []const u8, entry_key: []const u8) bool {
    for (d8, 0..) |row, i| {
        if (std.mem.eql(u8, row.manifest_rel, manifest_rel) and std.mem.eql(u8, row.entry_key, entry_key)) {
            hits[i] += 1;
            return true;
        }
    }
    return false;
}

pub fn checkRepoPackageDeps(
    a: std.mem.Allocator,
    io: std.Io,
    repo_fd: fsopen.Fd,
    imports_tsv_bytes: []const u8,
    opts: CheckOptions,
) !void {
    var first_err: ?anyerror = null;

    // 1. Parse and validate global import map (including global conflict check).
    var own_map: ImportMap = .{};
    defer own_map.deinit(a);
    if (opts.import_map == null) own_map = try ImportMap.parseAndValidate(a, repo_fd, imports_tsv_bytes, opts.quiet);
    const import_map = opts.import_map orelse &own_map;

    // 2. Discover root + all `packages/**/quickpack.yaml`.
    var manifest_dirs: std.ArrayListUnmanaged([]u8) = .empty;
    defer {
        for (manifest_dirs.items) |d| a.free(d);
        manifest_dirs.deinit(a);
    }
    if (fileExistsBeneath(a, repo_fd, ".", "quickpack.yaml")) {
        try manifest_dirs.append(a, try a.dupe(u8, "."));
    }
    try discoverInPackageRoots(a, repo_fd, "quickpack.yaml", &manifest_dirs);

    std.mem.sort([]u8, manifest_dirs.items, {}, struct {
        fn less(_: void, x: []u8, y: []u8) bool {
            return std.mem.order(u8, x, y) == .lt;
        }
    }.less);

    var manifests: std.ArrayListUnmanaged(ManifestRecord) = .empty;
    defer {
        for (manifests.items) |*m| m.deinit(a);
        manifests.deinit(a);
    }
    var dir_to_pkg_name: std.StringHashMapUnmanaged([]const u8) = .empty;
    defer dir_to_pkg_name.deinit(a);
    var pkg_name_to_idx: std.StringHashMapUnmanaged(usize) = .empty;
    defer pkg_name_to_idx.deinit(a);

    for (manifest_dirs.items) |dir_rel| {
        const m_rel = if (std.mem.eql(u8, dir_rel, "."))
            try a.dupe(u8, "quickpack.yaml")
        else
            try std.fmt.allocPrint(a, "{s}/quickpack.yaml", .{dir_rel});
        defer a.free(m_rel);

        const yaml_bytes = try fsopen.readAlloc(a, repo_fd, m_rel, .{ .source = .project, .max_bytes = 1024 * 1024 });
        defer a.free(yaml_bytes);

        const rec = parseManifestRecord(a, dir_rel, m_rel, yaml_bytes) catch |err| {
            logFail(opts.quiet, "[package-deps-check] A1 FAIL {s}: invalid quickpack.yaml ({s})\n", .{ m_rel, @errorName(err) });
            return err;
        };
        const idx = manifests.items.len;
        try manifests.append(a, rec);
        try dir_to_pkg_name.put(a, manifests.items[idx].dir_rel, manifests.items[idx].pkg_name);
        try pkg_name_to_idx.put(a, manifests.items[idx].pkg_name, idx);
    }

    // Seed extra non-Zig refs (e.g. R4 C++ `#include` and `.cpp_header` refs for kernel groups).
    for (opts.extra_used_refs) |er| {
        if (pkg_name_to_idx.get(er.pkg_name)) |idx| {
            try manifests.items[idx].recordRef(a, er.target_pkg, "<r4-non-zig>", false);
        }
    }

    const aux_hits = try a.alloc(usize, opts.owned_aux_modules.len);
    defer a.free(aux_hits);
    @memset(aux_hits, 0);

    const d8_hits = try a.alloc(usize, opts.d8_allowlist.len);
    defer a.free(d8_hits);
    @memset(d8_hits, 0);

    const outside_hits = try a.alloc(usize, opts.outside_reads.len);
    defer a.free(outside_hits);
    @memset(outside_hits, 0);

    // 3. A1 scan of Zig sources inside every package under `packages/` that has `quickpack.yaml`.
    for (manifests.items) |*rec| {
        if (std.mem.eql(u8, rec.dir_rel, ".")) continue;
        var pdir = try fsopen.openDirBeneath(a, repo_fd, rec.dir_rel);
        defer pdir.close();
        try scanPackageZigFiles(a, pdir.fd, "", rec, &dir_to_pkg_name, import_map, opts, aux_hits, &first_err);
    }

    // 4. A1 manifest edge validation (root rule, no-manifest, semver range, missing, unused).
    for (manifests.items) |*rec| {
        const is_root = std.mem.eql(u8, rec.dir_rel, ".");

        for (rec.deps.items) |dep| {
            // 4a. Root in-tree rule (D4(b)).
            if (is_root) {
                if (dep.isInTree()) {
                    if (dep.has_files) {
                        // Staged in-tree dep (`files:`), covered by E4.
                    } else if (matchD8Allow(opts.d8_allowlist, d8_hits, rec.manifest_rel, dep.key)) {
                        // Waived by D8 allow row.
                    } else {
                        logFail(
                            opts.quiet,
                            "[package-deps-check] A1 FAIL {s}: root in-tree dependency '{s}.{s}' is forbidden under D4(b) (add files: stage or remove)\n",
                            .{ rec.manifest_rel, dep.section, dep.key },
                        );
                        recordErr(&first_err, error.RootInTreeDep);
                    }
                }
                continue;
            }

            // 4b. Target manifest existence & SemVer range check for in-tree deps.
            if (dep.inTreeTargetDir()) |target_dir| {
                const target_pkg_name = dir_to_pkg_name.get(target_dir);
                if (target_pkg_name == null) {
                    logFail(
                        opts.quiet,
                        "[package-deps-check] A1 FAIL {s}: dependency '{s}.{s}' targets '{s}' which has no quickpack.yaml (no-manifest)\n",
                        .{ rec.manifest_rel, dep.section, dep.key, target_dir },
                    );
                    recordErr(&first_err, error.DepTargetMissingManifest);
                } else if (dep.version) |ver_range| {
                    const target_idx = pkg_name_to_idx.get(target_pkg_name.?).?;
                    const target_ver = manifests.items[target_idx].pkg_version;
                    const ok = semver.satisfies(a, target_ver, ver_range) catch false;
                    if (!ok) {
                        logFail(
                            opts.quiet,
                            "[package-deps-check] A1 FAIL {s}: dependency '{s}.{s}' range '{s}' excludes target version '{s}'\n",
                            .{ rec.manifest_rel, dep.section, dep.key, ver_range, target_ver },
                        );
                        recordErr(&first_err, error.DepVersionRangeMismatch);
                    }
                }
            }

            // 4c. Unused check (must match at least one import, test imports included, or R4 ref).
            // An outside `kernels:` pin of a package that commits its copy (per-file `*.sha256` sidecars) has no import to find.
            const committed_pin = std.mem.eql(u8, dep.section, "kernels") and !dep.isInTree() and
                hasSha256SidecarBeneath(a, repo_fd, rec.dir_rel);
            if (!committed_pin and !rec.all_refs.contains(dep.key) and !try buildZigUses(a, repo_fd, rec.dir_rel, dep.key)) {
                logFail(
                    opts.quiet,
                    "[package-deps-check] A1 FAIL {s}: unused dependency '{s}.{s}' (never imported or included by package)\n",
                    .{ rec.manifest_rel, dep.section, dep.key },
                );
                recordErr(&first_err, error.UnusedManifestDependency);
            }
        }

        // 4d. Missing check (non-test imports only).
        if (!is_root) {
            var it = rec.non_test_refs.iterator();
            while (it.next()) |kv| {
                const target_pkg = kv.key_ptr.*;
                const src_file = kv.value_ptr.*;
                if (!rec.hasDeclaredDepName(target_pkg)) {
                    logFail(
                        opts.quiet,
                        "[package-deps-check] A1 FAIL {s}: missing dependency '{s}' imported by non-test source {s}\n",
                        .{ rec.manifest_rel, target_pkg, src_file },
                    );
                    recordErr(&first_err, error.MissingManifestDependency);
                }
            }
        }
    }

    // 5. A1 `build.zig.zon` unused dependency check (root + all packages/**).
    {
        var zon_dirs: std.ArrayListUnmanaged([]u8) = .empty;
        defer {
            for (zon_dirs.items) |d| a.free(d);
            zon_dirs.deinit(a);
        }
        if (fileExistsBeneath(a, repo_fd, ".", "build.zig.zon")) {
            try zon_dirs.append(a, try a.dupe(u8, "."));
        }
        try discoverInPackageRoots(a, repo_fd, "build.zig.zon", &zon_dirs);
        for (zon_dirs.items) |zdir| {
            const zon_rel = if (std.mem.eql(u8, zdir, "."))
                try a.dupe(u8, "build.zig.zon")
            else
                try std.fmt.allocPrint(a, "{s}/build.zig.zon", .{zdir});
            defer a.free(zon_rel);
            const build_rel = if (std.mem.eql(u8, zdir, "."))
                try a.dupe(u8, "build.zig")
            else
                try std.fmt.allocPrint(a, "{s}/build.zig", .{zdir});
            defer a.free(build_rel);

            const zon_bytes = try fsopen.readAlloc(a, repo_fd, zon_rel, .{ .source = .project, .max_bytes = 1024 * 1024 });
            defer a.free(zon_bytes);
            if (!std.mem.eql(u8, zdir, ".") and fileExistsBeneath(a, repo_fd, zdir, "build.zig")) {
                const own_build = try fsopen.readAlloc(a, repo_fd, build_rel, .{ .source = .project, .max_bytes = 4 * 1024 * 1024 });
                defer a.free(own_build);
                checkOutsideReads(a, zdir, build_rel, zon_bytes, own_build, opts, outside_hits, &first_err) catch |err| {
                    logFail(opts.quiet, "[package-deps-check] A1 FAIL {s}: cannot read the paths ({s})\n", .{ build_rel, @errorName(err) });
                    recordErr(&first_err, err);
                };
            }
            const dep_keys = parseZonDepKeys(a, zon_bytes) catch |err| {
                logFail(opts.quiet, "[package-deps-check] A1 FAIL {s}: invalid zon ({s})\n", .{ zon_rel, @errorName(err) });
                recordErr(&first_err, err);
                continue;
            };
            defer {
                for (dep_keys) |k| a.free(k);
                a.free(dep_keys);
            }
            if (dep_keys.len == 0) continue;

            const build_bytes = fsopen.readAlloc(a, repo_fd, build_rel, .{ .source = .project, .max_bytes = 4 * 1024 * 1024 }) catch {
                logFail(opts.quiet, "[package-deps-check] A1 FAIL {s}: declares dependencies but sibling {s} is missing\n", .{ zon_rel, build_rel });
                recordErr(&first_err, error.UnusedZonDependency);
                continue;
            };
            defer a.free(build_bytes);

            var used = collectBuildZigUsedDeps(a, build_bytes) catch |err| {
                recordErr(&first_err, err);
                continue;
            };
            defer {
                var kit = used.keyIterator();
                while (kit.next()) |k| a.free(k.*);
                used.deinit(a);
            }

            for (dep_keys) |dk| {
                if (!used.contains(dk)) {
                    logFail(
                        opts.quiet,
                        "[package-deps-check] A1 FAIL {s}: unused build.zig.zon dependency '{s}' (not referenced in {s})\n",
                        .{ zon_rel, dk, build_rel },
                    );
                    recordErr(&first_err, error.UnusedZonDependency);
                }
            }
        }
    }

    // 6. A2 Build command resolution (`scripts:` upward model + `entrypoints.build` / dep `build:` store model).
    {
        var step_cache: StepCache = .{};
        defer step_cache.deinit(a);

        for (manifests.items) |*rec| {
            // 6a. `scripts:` -> nearest upward `build.zig`.
            if (rec.scripts.items.len > 0) {
                const build_dir_opt = try nearestUpwardBuildDir(a, repo_fd, rec.dir_rel);
                defer if (build_dir_opt) |d| a.free(d);

                for (rec.scripts.items) |sc| {
                    const steps_opt = try extractZigBuildSteps(a, sc.cmd);
                    defer if (steps_opt) |ss| {
                        for (ss) |s| a.free(s);
                        a.free(ss);
                    };
                    const steps = steps_opt orelse continue;
                    const build_dir = build_dir_opt orelse {
                        logFail(
                            opts.quiet,
                            "[package-deps-check] A2 FAIL {s} scripts.{s}: no upward build.zig found\n",
                            .{ rec.manifest_rel, sc.key },
                        );
                        recordErr(&first_err, error.MissingStoreBuildZig);
                        continue;
                    };
                    for (steps) |st| {
                        const ok = step_cache.hasStep(a, io, build_dir, st, opts) catch |err| {
                            recordErr(&first_err, err);
                            continue;
                        };
                        if (!ok) {
                            logFail(
                                opts.quiet,
                                "[package-deps-check] A2 FAIL {s} scripts.{s}: step '{s}' not found in '{s}/build.zig'\n",
                                .{ rec.manifest_rel, sc.key, st, build_dir },
                            );
                            recordErr(&first_err, error.UnknownBuildStep);
                        }
                    }
                }
            }

            // 6b. `entrypoints.<ep>.build` -> store cwd model (package's OWN `build.zig`).
            for (rec.entrypoint_builds.items) |ep| {
                const steps_opt = try extractZigBuildSteps(a, ep.cmd);
                defer if (steps_opt) |ss| {
                    for (ss) |s| a.free(s);
                    a.free(ss);
                };
                const steps = steps_opt orelse continue;
                const entry_label = try std.fmt.allocPrint(a, "entrypoints.{s}.build", .{ep.key});
                defer a.free(entry_label);

                if (!fileExistsBeneath(a, repo_fd, rec.dir_rel, "build.zig")) {
                    if (!matchD8Allow(opts.d8_allowlist, d8_hits, rec.manifest_rel, entry_label)) {
                        logFail(
                            opts.quiet,
                            "[package-deps-check] A2 FAIL {s} {s}: store model requires '{s}/build.zig' (not found)\n",
                            .{ rec.manifest_rel, entry_label, rec.dir_rel },
                        );
                        recordErr(&first_err, error.MissingStoreBuildZig);
                    }
                    continue;
                }
                for (steps) |st| {
                    const ok = step_cache.hasStep(a, io, rec.dir_rel, st, opts) catch |err| {
                        recordErr(&first_err, err);
                        continue;
                    };
                    if (!ok) {
                        if (!matchD8Allow(opts.d8_allowlist, d8_hits, rec.manifest_rel, entry_label)) {
                            logFail(
                                opts.quiet,
                                "[package-deps-check] A2 FAIL {s} {s}: step '{s}' not found in '{s}/build.zig' (store model)\n",
                                .{ rec.manifest_rel, entry_label, st, rec.dir_rel },
                            );
                            recordErr(&first_err, error.UnknownBuildStep);
                        }
                    }
                }
            }

            // 6c. Dependency `build:` -> staged root when `files:` present, else target subdir's own `build.zig`.
            for (rec.deps.items) |dep| {
                const bcmd = dep.build_cmd orelse continue;
                const steps_opt = try extractZigBuildSteps(a, bcmd);
                defer if (steps_opt) |ss| {
                    for (ss) |s| a.free(s);
                    a.free(ss);
                };
                const steps = steps_opt orelse continue;
                if (!dep.isInTree()) continue;

                const target_dir = if (dep.has_files) "." else (dep.inTreeTargetDir() orelse continue);
                const entry_label = try std.fmt.allocPrint(a, "{s}.{s}.build", .{ dep.section, dep.key });
                defer a.free(entry_label);

                if (!fileExistsBeneath(a, repo_fd, target_dir, "build.zig")) {
                    if (!matchD8Allow(opts.d8_allowlist, d8_hits, rec.manifest_rel, entry_label)) {
                        logFail(
                            opts.quiet,
                            "[package-deps-check] A2 FAIL {s} {s}: store model requires '{s}/build.zig' (not found)\n",
                            .{ rec.manifest_rel, entry_label, target_dir },
                        );
                        recordErr(&first_err, error.MissingStoreBuildZig);
                    }
                    continue;
                }
                for (steps) |st| {
                    const ok = step_cache.hasStep(a, io, target_dir, st, opts) catch |err| {
                        recordErr(&first_err, err);
                        continue;
                    };
                    if (!ok) {
                        if (!matchD8Allow(opts.d8_allowlist, d8_hits, rec.manifest_rel, entry_label)) {
                            logFail(
                                opts.quiet,
                                "[package-deps-check] A2 FAIL {s} {s}: step '{s}' not found in '{s}/build.zig'\n",
                                .{ rec.manifest_rel, entry_label, st, target_dir },
                            );
                            recordErr(&first_err, error.UnknownBuildStep);
                        }
                    }
                }
            }
        }
    }

    // 7. A3: modules that a package builds from another package's source.
    try checkForeignModules(a, repo_fd, opts.quiet, &first_err);

    // 8. A4: what the GPU test root and the GPU tests of the packages import.
    try checkGpuTestImports(a, repo_fd, opts.quiet, &first_err);

    // 9. A5: what the core imports.
    try checkCoreImports(a, repo_fd, import_map, manifests.items, opts, &first_err);

    // 10. Stale allowlist checks (Cases 11b & 11c).
    if (opts.check_stale) {
        for (opts.owned_aux_modules, 0..) |aux, i| {
            if (aux_hits[i] == 0) {
                logFail(
                    opts.quiet,
                    "[package-deps-check] A1 FAIL stale OWNED_AUX_MODULES entry '{s}' ({s})\n",
                    .{ aux.mod, aux.pkg },
                );
                recordErr(&first_err, error.StaleAllowlistEntry);
            }
        }
        for (opts.outside_reads, outside_hits) |row, n| {
            if (n == 0) {
                logFail(opts.quiet, "[package-deps-check] A1 FAIL stale OUTSIDE_READS row '{s}' '{s}'\n", .{ row.build_rel, row.path });
                recordErr(&first_err, error.StaleAllowlistEntry);
            }
        }
        for (opts.d8_allowlist, 0..) |row, i| {
            if (d8_hits[i] == 0) {
                logFail(
                    opts.quiet,
                    "[package-deps-check] A2 FAIL stale D8 allow row '{s}' '{s}' ({s})\n",
                    .{ row.manifest_rel, row.entry_key, row.issue },
                );
                recordErr(&first_err, error.StaleAllowlistEntry);
            }
        }
    }

    if (first_err) |e| return e;
}

// ============================================================================
// Unit tests covering EVERY A1 / A2 rule and design.md §7 mutant case
// ============================================================================

fn writeFixture(a: std.mem.Allocator, root_fd: fsopen.Fd, sub_path: []const u8, data: []const u8) !void {
    if (std.mem.lastIndexOfScalar(u8, sub_path, '/')) |slash| {
        var d = try fsopen.makeDirBeneath(a, root_fd, sub_path[0..slash], .{ .source = .project, .max_bytes = 0 });
        d.close();
    }
    try fsopen.replaceFile(a, root_fd, sub_path, data, .{ .source = .project, .max_bytes = 0 });
}

fn seedA1A2Fixture(a: std.mem.Allocator, root_fd: fsopen.Fd) !void {
    try writeFixture(a, root_fd, "repo/build.zig",
        \\const std = @import("std");
        \\pub fn build(b: *std.Build) void {
        \\    _ = b.dependency("fsopen", .{});
        \\}
        \\
    );
    try writeFixture(a, root_fd, "repo/build.zig.zon",
        \\.{
        \\    .name = .quicksilver,
        \\    .version = "0.1.0",
        \\    .dependencies = .{
        \\        .fsopen = .{ .path = "packages/fsopen" },
        \\    },
        \\}
        \\
    );
    try writeFixture(a, root_fd, "repo/quickpack.yaml",
        \\package:
        \\  name: quicksilver
        \\  version: 0.1.0
        \\scripts:
        \\  test: zig build test
        \\kernels:
        \\  ext_k:
        \\    source: github
        \\    repo: example/ext-k
        \\    rev: abc
        \\
    );
    try writeFixture(a, root_fd, "repo/packages/quicksilver-core/root.zig", "pub const core = true;\n");
    try writeFixture(a, root_fd, "repo/packages/fsopen/build.zig", "pub fn build(_: anytype) void {}\n");
    try writeFixture(a, root_fd, "repo/packages/fsopen/src/fsopen.zig", "pub const ok = true;\n");

    try writeFixture(a, root_fd, "repo/packages/quickformats/quickpack.yaml",
        \\package:
        \\  name: quickformats
        \\  version: 0.1.0
        \\scripts:
        \\  test: zig build test
        \\
    );
    try writeFixture(a, root_fd, "repo/packages/quickformats/src/root.zig",
        \\const fsopen = @import("fsopen");
        \\pub const x = fsopen.ok;
        \\
    );

    try writeFixture(a, root_fd, "repo/packages/quickterm/build.zig", "pub fn build(_: anytype) void {}\n");
    try writeFixture(a, root_fd, "repo/packages/quickterm/quickpack.yaml",
        \\package:
        \\  name: quickterm
        \\  version: 0.2.0
        \\scripts:
        \\  test: zig build test
        \\
    );
    try writeFixture(a, root_fd, "repo/packages/quickterm/src/root.zig", "pub const y = 1;\n");

    try writeFixture(a, root_fd, "repo/packages/quickquant/quickpack.yaml",
        \\package:
        \\  name: quickquant
        \\  version: 0.1.0
        \\scripts:
        \\  test: zig build test
        \\libs:
        \\  quickformats:
        \\    source: github
        \\    repo: quicksilver-ai/quicksilver
        \\    subdir: packages/quickformats
        \\    version: "^0.1.0"
        \\
    );
    try writeFixture(a, root_fd, "repo/packages/quickquant/src/root.zig",
        \\const qf = @import("quickformats");
        \\const root_mod = @import("root");
        \\pub const z = qf.x;
        \\pub const r = root_mod;
        \\
    );

    try writeFixture(a, root_fd, "repo/packages/quickgroup-common/quickpack.yaml",
        \\package:
        \\  name: quickgroup-common
        \\  version: 0.1.0
        \\
    );
    try writeFixture(a, root_fd, "repo/packages/quickgroup-common/src/root.zig", "pub const c = 1;\n");

    try writeFixture(a, root_fd, "repo/packages/quickgroup-attn/quickpack.yaml",
        \\package:
        \\  name: quickgroup-attn
        \\  version: 0.1.0
        \\scripts:
        \\  test: zig build quickgroup-attn-test
        \\dependencies:
        \\  quickgroup-common:
        \\    source: github
        \\    repo: quicksilver-ai/quicksilver
        \\    subdir: packages/quickgroup-common
        \\    version: "^0.1.0"
        \\
    );
    try writeFixture(a, root_fd, "repo/packages/quickgroup-attn/src/root.zig", "pub const a = 1;\n");
    try writeFixture(a, root_fd, "repo/packages/quickgroup-attn/test/conformance_tests.zig",
        \\const c = @import("quickgroup_common");
        \\test "t" { _ = c; }
        \\
    );
}

const FIXTURE_IMPORTS_TSV =
    "# import_name\ttarget_path\tfrom_generated\n" ++
    "fsopen\tpackages/fsopen/src/fsopen.zig\t0\n" ++
    "quickformats\tpackages/quickformats/src/root.zig\t0\n" ++
    "quickterm\tpackages/quickterm/src/root.zig\t0\n" ++
    "quickquant\tpackages/quickquant/src/root.zig\t0\n" ++
    "quickgroup_common\tpackages/quickgroup-common/src/root.zig\t0\n" ++
    "quickgroup_attn\tpackages/quickgroup-attn/src/root.zig\t0\n";

const FIXTURE_STEPS = StepLookupOverride{
    .entries = &.{
        .{ .dir_rel = ".", .steps = &.{ "install", "test", "quickgroup-attn-test" } },
        .{ .dir_rel = "packages/quickterm", .steps = &.{ "install", "test" } },
    },
};

test "package-deps-check: baseline fixture passes (case 17)" {
    const a = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try seedA1A2Fixture(a, tmp.dir.handle);
    var repo = try fsopen.openDirBeneath(a, tmp.dir.handle, "repo");
    defer repo.close();
    try checkRepoPackageDeps(a, std.testing.io, repo.fd, FIXTURE_IMPORTS_TSV, .{
        .owned_aux_modules = &.{},
        .d8_allowlist = &.{},
        .outside_reads = &.{},
        .core_deps = &.{},
        .core_hooks = &.{},
        .step_override = FIXTURE_STEPS,
        .quiet = true,
    });
}

test "package-deps-check: A1 missing, unused, no-manifest, range, zon-unused (cases 3b, 7a, 7b, 8, 9)" {
    const a = std.testing.allocator;
    const base_opts: CheckOptions = .{
        .owned_aux_modules = &.{},
        .d8_allowlist = &.{},
        .outside_reads = &.{},
        .core_deps = &.{},
        .core_hooks = &.{},
        .step_override = FIXTURE_STEPS,
        .quiet = true,
    };

    // Case 8: missing dependency.
    {
        var tmp = std.testing.tmpDir(.{});
        defer tmp.cleanup();
        try seedA1A2Fixture(a, tmp.dir.handle);
        try writeFixture(a, tmp.dir.handle, "repo/packages/quickquant/quickpack.yaml",
            \\package:
            \\  name: quickquant
            \\  version: 0.1.0
            \\
        );
        var repo = try fsopen.openDirBeneath(a, tmp.dir.handle, "repo");
        defer repo.close();
        try std.testing.expectError(error.MissingManifestDependency, checkRepoPackageDeps(a, std.testing.io, repo.fd, FIXTURE_IMPORTS_TSV, base_opts));
    }

    // Case 7a-0: an outside kernels pin is unused without a committed copy, and fine with one.
    for ([_]bool{ false, true }) |committed| {
        var tmp = std.testing.tmpDir(.{});
        defer tmp.cleanup();
        try seedA1A2Fixture(a, tmp.dir.handle);
        try writeFixture(a, tmp.dir.handle, "repo/packages/quickterm/quickpack.yaml",
            \\package:
            \\  name: quickterm
            \\  version: 0.2.0
            \\kernels:
            \\  ext_k:
            \\    source: github
            \\    repo: example/ext-k
            \\    rev: abc
            \\
        );
        if (committed) try writeFixture(a, tmp.dir.handle, "repo/packages/quickterm/vendor/k.h.sha256", "");
        var repo = try fsopen.openDirBeneath(a, tmp.dir.handle, "repo");
        defer repo.close();
        const got = checkRepoPackageDeps(a, std.testing.io, repo.fd, FIXTURE_IMPORTS_TSV, base_opts);
        if (committed) try got else try std.testing.expectError(error.UnusedManifestDependency, got);
    }

    // Case 7a: unused dependency. An import of its build.zig or its builder uses it; a call of b.dependency alone does not.
    for ([_]struct { build: []const u8, used: bool }{
        .{ .build = "pub fn build(b: anytype) void {\n    _ = b.dependency(\"quickformats\", .{}).builder.path(\"kernels\");\n}\n", .used = true },
        .{ .build = "pub fn build(b: anytype) void {\n    _ = b.dependency(\"quickterm\", .{}).builder;\n}\n", .used = false },
        .{ .build = "pub fn build(_: anytype) void {}\n", .used = false },
        .{ .build = "pub fn build(b: anytype) void {\n    _ = b.dependency(\"quickformats\", .{});\n}\n", .used = false },
        .{ .build = "const qf = @import(\"quickformats\");\npub fn build(_: anytype) void {\n    _ = qf;\n}\n", .used = true },
    }) |case| {
        var tmp = std.testing.tmpDir(.{});
        defer tmp.cleanup();
        try seedA1A2Fixture(a, tmp.dir.handle);
        try writeFixture(a, tmp.dir.handle, "repo/packages/quickterm/quickpack.yaml",
            \\package:
            \\  name: quickterm
            \\  version: 0.2.0
            \\libs:
            \\  quickformats:
            \\    source: github
            \\    repo: quicksilver-ai/quicksilver
            \\    subdir: packages/quickformats
            \\    version: "^0.1.0"
            \\
        );
        try writeFixture(a, tmp.dir.handle, "repo/packages/quickterm/build.zig", case.build);
        var repo = try fsopen.openDirBeneath(a, tmp.dir.handle, "repo");
        defer repo.close();
        const got = checkRepoPackageDeps(a, std.testing.io, repo.fd, FIXTURE_IMPORTS_TSV, base_opts);
        if (case.used) try got else try std.testing.expectError(error.UnusedManifestDependency, got);
    }

    // Case 7b: no-manifest target.
    {
        var tmp = std.testing.tmpDir(.{});
        defer tmp.cleanup();
        try seedA1A2Fixture(a, tmp.dir.handle);
        try writeFixture(a, tmp.dir.handle, "repo/packages/quickformats/quickpack.yaml",
            \\package:
            \\  name: quickformats
            \\  version: 0.1.0
            \\libs:
            \\  fsopen:
            \\    source: github
            \\    repo: quicksilver-ai/quicksilver
            \\    subdir: packages/fsopen
            \\    version: "^0.1.0"
            \\
        );
        var repo = try fsopen.openDirBeneath(a, tmp.dir.handle, "repo");
        defer repo.close();
        try std.testing.expectError(error.DepTargetMissingManifest, checkRepoPackageDeps(a, std.testing.io, repo.fd, FIXTURE_IMPORTS_TSV, base_opts));
    }

    // Case 9: version range excludes target version.
    {
        var tmp = std.testing.tmpDir(.{});
        defer tmp.cleanup();
        try seedA1A2Fixture(a, tmp.dir.handle);
        try writeFixture(a, tmp.dir.handle, "repo/packages/quickquant/quickpack.yaml",
            \\package:
            \\  name: quickquant
            \\  version: 0.1.0
            \\libs:
            \\  quickformats:
            \\    source: github
            \\    repo: quicksilver-ai/quicksilver
            \\    subdir: packages/quickformats
            \\    version: "^0.2.0"
            \\
        );
        var repo = try fsopen.openDirBeneath(a, tmp.dir.handle, "repo");
        defer repo.close();
        try std.testing.expectError(error.DepVersionRangeMismatch, checkRepoPackageDeps(a, std.testing.io, repo.fd, FIXTURE_IMPORTS_TSV, base_opts));
    }

    // Case 3b: unused zon dependency.
    {
        var tmp = std.testing.tmpDir(.{});
        defer tmp.cleanup();
        try seedA1A2Fixture(a, tmp.dir.handle);
        try writeFixture(a, tmp.dir.handle, "repo/build.zig.zon",
            \\.{
            \\    .name = .quicksilver,
            \\    .version = "0.1.0",
            \\    .dependencies = .{
            \\        .fsopen = .{ .path = "packages/fsopen" },
            \\        .unused_dep = .{ .path = "packages/quickterm" },
            \\    },
            \\}
            \\
        );
        var repo = try fsopen.openDirBeneath(a, tmp.dir.handle, "repo");
        defer repo.close();
        try std.testing.expectError(error.UnusedZonDependency, checkRepoPackageDeps(a, std.testing.io, repo.fd, FIXTURE_IMPORTS_TSV, base_opts));
    }
}

test "package-deps-check: A1 a package with a build.zig.zon declares the neighbours that its build.zig reads" {
    const a = std.testing.allocator;
    const zon = "packages/quickterm/build.zig.zon";
    const alone = ".{ .name = .quickterm, .version = \"0.1.0\", .paths = .{\"src\"}, .dependencies = .{} }";
    const declares = ".{ .name = .quickterm, .version = \"0.1.0\", .dependencies = .{ .fsopen = .{ .path = \"../fsopen\" } } }";
    const uses = "pub fn build(b: *@import(\"std\").Build) void { _ = b.dependency(\"fsopen\", .{}); _ = b.path(\"src/x.zig\"); }";
    const reads = "pub fn build(b: *@import(\"std\").Build) void { _ = b.path(\"../fsopen/src/fsopen.zig\"); }";
    const both = "pub fn build(b: *@import(\"std\").Build) void { _ = b.dependency(\"fsopen\", .{}); _ = b.path(\"../fsopen/src/fsopen.zig\"); }";
    const similar = "pub fn build(b: *@import(\"std\").Build) void { _ = b.dependency(\"fsopen\", .{}); _ = b.path(\"../fsopen2/a.zig\"); }";
    const known = [_]OutsideRead{.{ .build_rel = "packages/quickterm/build.zig", .path = "../fsopen/src/fsopen.zig" }};
    const cases = [_]struct { zon: ?[]const u8, build: []const u8, allow: []const OutsideRead = &.{}, want: ?anyerror = null }{
        // quicktok, 2026-12-26: a new build.zig.zon without dependencies, beside "../" paths.
        .{ .zon = alone, .build = reads, .want = error.UndeclaredNeighbour },
        .{ .zon = declares, .build = similar, .want = error.UndeclaredNeighbour },
        .{ .zon = declares, .build = uses },
        .{ .zon = declares, .build = both },
        .{ .zon = null, .build = reads },
        .{ .zon = alone, .build = reads, .allow = &known },
        .{ .zon = declares, .build = uses, .allow = &known, .want = error.StaleAllowlistEntry },
    };
    for (cases, 0..) |c, n| {
        errdefer std.debug.print("case {d}\n", .{n});
        var tmp = std.testing.tmpDir(.{});
        defer tmp.cleanup();
        try seedA1A2Fixture(a, tmp.dir.handle);
        if (c.zon) |text| try writeFixture(a, tmp.dir.handle, "repo/" ++ zon, text);
        try writeFixture(a, tmp.dir.handle, "repo/packages/quickterm/build.zig", c.build);
        var repo = try fsopen.openDirBeneath(a, tmp.dir.handle, "repo");
        defer repo.close();
        const got = checkRepoPackageDeps(a, std.testing.io, repo.fd, FIXTURE_IMPORTS_TSV, .{
            .owned_aux_modules = &.{},
            .d8_allowlist = &.{},
            .outside_reads = c.allow,
            .core_deps = &.{},
            .core_hooks = &.{},
            .step_override = FIXTURE_STEPS,
            .quiet = true,
        });
        if (c.want) |e| try std.testing.expectError(e, got) else try got;
    }
}

test "package-deps-check: groupOfFolder and groupDir are inverse, and only the catalog and the host code are no kernel groups" {
    for ([_][2][]const u8{
        .{ "quickgroup-common", "common" },
        .{ "quickgroup-nax-int8", "nax_int8" },
        .{ "quickgroup-new-one", "new_one" },
        .{ "quickgroup-hosts", "hosts" },
    }) |row| {
        const group = groupOfFolder(row[0]) orelse return error.NoKernelGroup;
        try std.testing.expectEqualStrings(row[1], group.name());
        var buf: [64]u8 = undefined;
        const dir = try std.fmt.bufPrint(&buf, "{f}", .{groupDir(row[1])});
        try std.testing.expectEqualStrings("packages/", dir[0.."packages/".len]);
        try std.testing.expectEqualStrings(row[0], dir["packages/".len..]);
        const same = groupOfDir(dir) orelse return error.NoKernelGroup;
        try std.testing.expectEqualStrings(row[1], same.name());
    }
    for ([_][]const u8{ "quickgroup-catalog", "quickgroup-nax-int8-host", "quickgroups", "quickllm", "quickgroup-nax/src" }) |folder| {
        try std.testing.expect(groupOfFolder(folder) == null);
    }
    try std.testing.expect(groupOfDir("quickgroup-nax") == null);
    try std.testing.expect(groupOfDir("packages/backends/quickgroup-nax") == null);
}

test "package-deps-check: A1 the core is a package: an entry for it is checked, but its modules need none" {
    const a = std.testing.allocator;
    const core_up = [_]CoreHook{.{ .name = "aot_hook_impl", .file = "packages/quicksilver-core/aot_hook.zig" }};
    const unconfigured = [_][]const u8{ "packages/quicksilver-core/mac_test.zig", "packages/quickterm/src/mac_test.zig" };
    const uses_core = "const qs = @import(\"quicksilver\");\n";
    const nowhere = "const n = @import(\"nowhere\");\n";
    const cases = [_]struct {
        /// The version range of the entry for the core in the manifest of quickterm.
        declares: ?[]const u8 = null,
        /// One more file: its path and text.
        file: ?[2][]const u8 = null,
        hooks: []const CoreHook = &.{},
        want: ?anyerror = null,
    }{
        .{},
        .{ .file = .{ "packages/quickterm/src/a.zig", uses_core } },
        .{ .file = .{ "packages/quickterm/src/a.zig", "const e = @import(\"raw_enc\");\n" } },
        .{ .file = .{ "packages/quickterm/src/a.zig", uses_core }, .declares = "^0.1.0" },
        .{ .file = .{ "packages/quickterm/src/a.zig", "const e = @import(\"raw_enc\");\n" }, .declares = "^0.1.0" },
        .{ .declares = "^0.1.0", .want = error.UnusedManifestDependency },
        .{ .file = .{ "packages/quickterm/src/a.zig", uses_core }, .declares = "^9.0.0", .want = error.DepVersionRangeMismatch },
        .{ .file = .{ "packages/quicksilver-core/aot_hook.zig", "const i = @import(\"aot_hook_impl\");\n" }, .hooks = &core_up },
        .{ .file = .{ "packages/quickterm/src/a.zig", "const i = @import(\"aot_hook_impl\");\n" }, .want = error.UnknownZigImport },
        .{ .file = .{ "packages/quicksilver-core/a.zig", "const t = @import(\"quickterm\");\n" }, .want = error.MissingManifestDependency },
        .{ .file = .{ "packages/quicksilver-core/mac_test.zig", nowhere } },
        .{ .file = .{ "packages/quicksilver-core/a.zig", nowhere }, .want = error.UnknownZigImport },
        .{ .file = .{ "packages/quickterm/src/mac_test.zig", nowhere }, .want = error.UnknownZigImport },
    };
    for (cases, 0..) |c, n| {
        errdefer std.debug.print("case {d}\n", .{n});
        var tmp = std.testing.tmpDir(.{});
        defer tmp.cleanup();
        try seedA1A2Fixture(a, tmp.dir.handle);
        try writeFixture(a, tmp.dir.handle, "repo/packages/quicksilver-core/quickpack.yaml", "package:\n  name: quicksilver-core\n  version: 0.1.0\n  kind: lib\n");
        if (c.declares) |range| {
            const yaml = try std.fmt.allocPrint(a,
                \\package:
                \\  name: quickterm
                \\  version: 0.2.0
                \\libs:
                \\  quicksilver-core:
                \\    source: github
                \\    repo: quicksilver-ai/quicksilver
                \\    subdir: packages/quicksilver-core
                \\    version: "{s}"
                \\
            , .{range});
            defer a.free(yaml);
            try writeFixture(a, tmp.dir.handle, "repo/packages/quickterm/quickpack.yaml", yaml);
        }
        var repo = try fsopen.openDirBeneath(a, tmp.dir.handle, "repo");
        defer repo.close();
        if (c.file) |f| try writeFixture(a, repo.fd, f[0], f[1]);
        const tsv = FIXTURE_IMPORTS_TSV ++
            "quicksilver\tpackages/quicksilver-core/root.zig\t0\n" ++
            "raw_enc\tpackages/quicksilver-core/raw.zig\t0\n" ++
            "aot_hook_impl\tpackages/quickgroup-attn/src/root.zig\t0\n";
        const got = checkRepoPackageDeps(a, std.testing.io, repo.fd, tsv, .{
            .owned_aux_modules = &.{},
            .d8_allowlist = &.{},
            .outside_reads = &.{},
            .core_deps = &.{},
            .core_hooks = c.hooks,
            .unconfigured_paths = &unconfigured,
            .step_override = FIXTURE_STEPS,
            .quiet = true,
        });
        if (c.want) |e| try std.testing.expectError(e, got) else try got;
    }
}

test "package-deps-check: A4 the GPU test root and the GPU tests of packages import only what they may" {
    const a = std.testing.allocator;
    const lists = "comptime { _ = @import(\"packages/quicksilver-core/gpu_tests/a.zig\"); _ = @import(\"packages/quickterm/test/gpu/b.zig\"); }\n";
    const modules = "const std = @import(\"std\");\nconst qs = @import(\"quicksilver\");\n";
    const cases = [_]struct { root: ?[]const u8 = lists, gpu_test: ?[]const u8 = modules, want: ?anyerror = null }{
        .{},
        .{ .root = null, .gpu_test = null },
        .{ .root = "comptime { _ = @import(\"packages/quicksilver-core/root.zig\"); }\n", .gpu_test = null, .want = error.ForbiddenGpuTestImport },
        .{ .root = "comptime { _ = @import(\"packages/quicksilver-core/gpu_tests/../root.zig\"); }\n", .gpu_test = null, .want = error.ForbiddenGpuTestImport },
        .{ .root = "comptime { _ = @import(\"packages/quickterm/src/root.zig\"); }\n", .gpu_test = null, .want = error.ForbiddenGpuTestImport },
        .{ .gpu_test = "const core = @import(\"../../../quicksilver-core/root.zig\");\n", .want = error.ForbiddenGpuTestImport },
        .{ .gpu_test = "test \"x\" { _ = @import(\"../../src/root.zig\"); }\n", .want = error.ForbiddenGpuTestImport },
        .{ .root = "comptime { _ = @import(\"packages/quicksilver-core/gpu_tests/a.zig\"); }\n", .want = error.UnlistedGpuTest },
        .{ .root = null, .want = error.UnlistedGpuTest },
    };
    for (cases, 0..) |c, n| {
        errdefer std.debug.print("case {d}\n", .{n});
        var tmp = std.testing.tmpDir(.{});
        defer tmp.cleanup();
        try seedA1A2Fixture(a, tmp.dir.handle);
        if (c.root) |text| try writeFixture(a, tmp.dir.handle, "repo/gpu_tests.zig", text);
        if (c.gpu_test) |text| try writeFixture(a, tmp.dir.handle, "repo/packages/quickterm/test/gpu/b.zig", text);
        var repo = try fsopen.openDirBeneath(a, tmp.dir.handle, "repo");
        defer repo.close();
        const got = checkRepoPackageDeps(a, std.testing.io, repo.fd, FIXTURE_IMPORTS_TSV, .{
            .owned_aux_modules = &.{},
            .d8_allowlist = &.{},
            .outside_reads = &.{},
            .core_deps = &.{},
            .core_hooks = &.{},
            .step_override = FIXTURE_STEPS,
            .quiet = true,
        });
        if (c.want) |e| try std.testing.expectError(e, got) else try got;
    }
}

test "package-deps-check: A4 a core GPU test stays inside packages/quicksilver-core/ and the GPU test root reaches it" {
    const a = std.testing.allocator;
    const modules = "const std = @import(\"std\");\n";
    const own_binary =
        "pub fn build(b: *@import(\"std\").Build) void { _ = b.dependency(\"fsopen\", .{}); " ++
        "_ = b.createModule(.{ .root_source_file = b.path(\"packages/quicksilver-core/gpu_tests/b.zig\") }); }\n";
    // `a.zig` is the file that the root imports.
    const cases = [_]struct { a_zig: []const u8 = modules, b_zig: ?[]const u8 = null, build: ?[]const u8 = null, want: ?anyerror = null }{
        .{},
        .{ .a_zig = "test \"x\" { _ = @import(\"../reference.zig\"); }\n" },
        .{ .a_zig = "const x = @import(\"../../quickterm/src/root.zig\");\n", .want = error.ForbiddenGpuTestImport },
        .{ .a_zig = "const x = @import(\"../../../../x.zig\");\n", .want = error.ForbiddenGpuTestImport },
        .{ .b_zig = modules, .want = error.UnlistedGpuTest },
        .{ .a_zig = "comptime { _ = @import(\"b.zig\"); }\n", .b_zig = modules },
        .{ .b_zig = modules, .build = own_binary },
    };
    for (cases, 0..) |c, n| {
        errdefer std.debug.print("case {d}\n", .{n});
        var tmp = std.testing.tmpDir(.{});
        defer tmp.cleanup();
        try seedA1A2Fixture(a, tmp.dir.handle);
        try writeFixture(a, tmp.dir.handle, "repo/gpu_tests.zig", "comptime { _ = @import(\"packages/quicksilver-core/gpu_tests/a.zig\"); }\n");
        try writeFixture(a, tmp.dir.handle, "repo/packages/quicksilver-core/gpu_tests/a.zig", c.a_zig);
        if (c.b_zig) |text| try writeFixture(a, tmp.dir.handle, "repo/packages/quicksilver-core/gpu_tests/b.zig", text);
        if (c.build) |text| try writeFixture(a, tmp.dir.handle, "repo/build.zig", text);
        var repo = try fsopen.openDirBeneath(a, tmp.dir.handle, "repo");
        defer repo.close();
        const got = checkRepoPackageDeps(a, std.testing.io, repo.fd, FIXTURE_IMPORTS_TSV, .{
            .owned_aux_modules = &.{},
            .d8_allowlist = &.{},
            .outside_reads = &.{},
            .core_deps = &.{},
            .core_hooks = &.{},
            .step_override = FIXTURE_STEPS,
            .quiet = true,
        });
        if (c.want) |e| try std.testing.expectError(e, got) else try got;
    }
}

test "package-deps-check: A1 root rule, unknown name, conflict, files exemption, test-only import (cases 13, 14, 15, 15b, 16)" {
    const a = std.testing.allocator;
    const base_opts: CheckOptions = .{
        .owned_aux_modules = &.{},
        .d8_allowlist = &.{},
        .outside_reads = &.{},
        .core_deps = &.{},
        .core_hooks = &.{},
        .step_override = FIXTURE_STEPS,
        .quiet = true,
    };

    // Case 13: root in-tree dep forbidden.
    {
        var tmp = std.testing.tmpDir(.{});
        defer tmp.cleanup();
        try seedA1A2Fixture(a, tmp.dir.handle);
        try writeFixture(a, tmp.dir.handle, "repo/quickpack.yaml",
            \\package:
            \\  name: quicksilver
            \\  version: 0.1.0
            \\libs:
            \\  quickterm:
            \\    source: github
            \\    repo: quicksilver-ai/quicksilver
            \\    subdir: packages/quickterm
            \\    version: "^0.2.0"
            \\
        );
        var repo = try fsopen.openDirBeneath(a, tmp.dir.handle, "repo");
        defer repo.close();
        try std.testing.expectError(error.RootInTreeDep, checkRepoPackageDeps(a, std.testing.io, repo.fd, FIXTURE_IMPORTS_TSV, base_opts));
    }

    // Case 15b: root in-tree dep with `files:` stage passes.
    {
        var tmp = std.testing.tmpDir(.{});
        defer tmp.cleanup();
        try seedA1A2Fixture(a, tmp.dir.handle);
        try writeFixture(a, tmp.dir.handle, "repo/quickpack.yaml",
            \\package:
            \\  name: quicksilver
            \\  version: 0.1.0
            \\backends:
            \\  quickmetal:
            \\    source: github
            \\    repo: quicksilver-ai/quicksilver
            \\    files:
            \\      - build.zig
            \\    build: zig build test
            \\
        );
        var repo = try fsopen.openDirBeneath(a, tmp.dir.handle, "repo");
        defer repo.close();
        try checkRepoPackageDeps(a, std.testing.io, repo.fd, FIXTURE_IMPORTS_TSV, base_opts);
    }

    // Case 14: unknown @import name fails closed.
    {
        var tmp = std.testing.tmpDir(.{});
        defer tmp.cleanup();
        try seedA1A2Fixture(a, tmp.dir.handle);
        try writeFixture(a, tmp.dir.handle, "repo/packages/quickterm/src/root.zig",
            \\const x = @import("no_such_module");
            \\pub const y = x;
            \\
        );
        var repo = try fsopen.openDirBeneath(a, tmp.dir.handle, "repo");
        defer repo.close();
        try std.testing.expectError(error.UnknownZigImport, checkRepoPackageDeps(a, std.testing.io, repo.fd, FIXTURE_IMPORTS_TSV, base_opts));
    }

    // Case 15: global name conflict fails closed.
    {
        var tmp = std.testing.tmpDir(.{});
        defer tmp.cleanup();
        try seedA1A2Fixture(a, tmp.dir.handle);
        var repo = try fsopen.openDirBeneath(a, tmp.dir.handle, "repo");
        defer repo.close();
        const conflict_tsv = FIXTURE_IMPORTS_TSV ++ "fsopen\tpackages/quickterm/src/root.zig\t0\n";
        try std.testing.expectError(error.ImportNameConflict, checkRepoPackageDeps(a, std.testing.io, repo.fd, conflict_tsv, base_opts));
    }

    // Case 16: test-only import with no declared edge passes (missing ignores test imports).
    {
        var tmp = std.testing.tmpDir(.{});
        defer tmp.cleanup();
        try seedA1A2Fixture(a, tmp.dir.handle);
        try writeFixture(a, tmp.dir.handle, "repo/packages/quickgroup-attn/quickpack.yaml",
            \\package:
            \\  name: quickgroup-attn
            \\  version: 0.1.0
            \\scripts:
            \\  test: zig build quickgroup-attn-test
            \\
        );
        var repo = try fsopen.openDirBeneath(a, tmp.dir.handle, "repo");
        defer repo.close();
        try checkRepoPackageDeps(a, std.testing.io, repo.fd, FIXTURE_IMPORTS_TSV, base_opts);
    }
}

test "package-deps-check: A2 store/scripts lookup and stale allowlists (cases 10a, 10b, 11b, 11c)" {
    const a = std.testing.allocator;
    const base_opts: CheckOptions = .{
        .owned_aux_modules = &.{},
        .d8_allowlist = &.{},
        .outside_reads = &.{},
        .core_deps = &.{},
        .core_hooks = &.{},
        .step_override = FIXTURE_STEPS,
        .quiet = true,
    };

    // Case 10a: store model entrypoint build step missing in package's own build.zig.
    {
        var tmp = std.testing.tmpDir(.{});
        defer tmp.cleanup();
        try seedA1A2Fixture(a, tmp.dir.handle);
        try writeFixture(a, tmp.dir.handle, "repo/packages/quickterm/quickpack.yaml",
            \\package:
            \\  name: quickterm
            \\  version: 0.2.0
            \\entrypoints:
            \\  default:
            \\    library: zig-out/lib/libquickterm{ext}
            \\    build: zig build no_such_step
            \\
        );
        var repo = try fsopen.openDirBeneath(a, tmp.dir.handle, "repo");
        defer repo.close();
        try std.testing.expectError(error.UnknownBuildStep, checkRepoPackageDeps(a, std.testing.io, repo.fd, FIXTURE_IMPORTS_TSV, base_opts));
    }

    // Case 10b: scripts model step missing in nearest upward build.zig.
    {
        var tmp = std.testing.tmpDir(.{});
        defer tmp.cleanup();
        try seedA1A2Fixture(a, tmp.dir.handle);
        try writeFixture(a, tmp.dir.handle, "repo/packages/quickgroup-attn/quickpack.yaml",
            \\package:
            \\  name: quickgroup-attn
            \\  version: 0.1.0
            \\scripts:
            \\  test: zig build no_such_group_step
            \\
        );
        var repo = try fsopen.openDirBeneath(a, tmp.dir.handle, "repo");
        defer repo.close();
        try std.testing.expectError(error.UnknownBuildStep, checkRepoPackageDeps(a, std.testing.io, repo.fd, FIXTURE_IMPORTS_TSV, base_opts));
    }

    // Case 11b: stale D8 allow row fails closed.
    {
        var tmp = std.testing.tmpDir(.{});
        defer tmp.cleanup();
        try seedA1A2Fixture(a, tmp.dir.handle);
        var repo = try fsopen.openDirBeneath(a, tmp.dir.handle, "repo");
        defer repo.close();
        const opts_stale_d8: CheckOptions = .{
            .owned_aux_modules = &.{},
            .d8_allowlist = &.{.{ .manifest_rel = "packages/quickterm/quickpack.yaml", .entry_key = "entrypoints.default.build", .issue = "#905" }},
            .core_deps = &.{},
            .core_hooks = &.{},
            .step_override = FIXTURE_STEPS,
            .check_stale = true,
            .quiet = true,
        };
        try std.testing.expectError(error.StaleAllowlistEntry, checkRepoPackageDeps(a, std.testing.io, repo.fd, FIXTURE_IMPORTS_TSV, opts_stale_d8));
    }

    // Case 11c: stale OWNED_AUX_MODULES row fails closed.
    {
        var tmp = std.testing.tmpDir(.{});
        defer tmp.cleanup();
        try seedA1A2Fixture(a, tmp.dir.handle);
        var repo = try fsopen.openDirBeneath(a, tmp.dir.handle, "repo");
        defer repo.close();
        const opts_stale_aux: CheckOptions = .{
            .owned_aux_modules = &.{.{ .mod = "unused_aux_mod", .pkg = "quickgroup-attn" }},
            .d8_allowlist = &.{},
            .outside_reads = &.{},
            .core_deps = &.{},
            .core_hooks = &.{},
            .step_override = FIXTURE_STEPS,
            .check_stale = true,
            .quiet = true,
        };
        try std.testing.expectError(error.StaleAllowlistEntry, checkRepoPackageDeps(a, std.testing.io, repo.fd, FIXTURE_IMPORTS_TSV, opts_stale_aux));
    }
}

test "package-deps-check: qpk schema sections, https repo normalization, and multi-owner generated import without aux row" {
    const a = std.testing.allocator;
    const base_opts: CheckOptions = .{
        .owned_aux_modules = &.{},
        .d8_allowlist = &.{},
        .outside_reads = &.{},
        .core_deps = &.{},
        .core_hooks = &.{},
        .step_override = FIXTURE_STEPS,
        .quiet = true,
    };

    // 1. HTTPS-form in-tree repo (and url:) with unused dep or wrong range must NOT bypass A1.
    {
        var tmp = std.testing.tmpDir(.{});
        defer tmp.cleanup();
        try seedA1A2Fixture(a, tmp.dir.handle);
        try writeFixture(a, tmp.dir.handle, "repo/packages/quickquant/quickpack.yaml",
            \\package:
            \\  name: quickquant
            \\  version: 0.1.0
            \\libs:
            \\  quickformats:
            \\    source: github
            \\    repo: https://github.com/quicksilver-ai/quicksilver
            \\    subdir: packages/quickformats
            \\    version: "^9.0.0"
            \\  quickterm:
            \\    source: git
            \\    url: https://github.com/Quicksilver-AI/QuickSilver.git
            \\    subdir: packages/quickterm
            \\    version: "^0.2.0"
            \\
        );
        var repo = try fsopen.openDirBeneath(a, tmp.dir.handle, "repo");
        defer repo.close();
        try std.testing.expectError(error.DepVersionRangeMismatch, checkRepoPackageDeps(a, std.testing.io, repo.fd, FIXTURE_IMPORTS_TSV, base_opts));
    }
    {
        var tmp = std.testing.tmpDir(.{});
        defer tmp.cleanup();
        try seedA1A2Fixture(a, tmp.dir.handle);
        try writeFixture(a, tmp.dir.handle, "repo/packages/quickquant/quickpack.yaml",
            \\package:
            \\  name: quickquant
            \\  version: 0.1.0
            \\libs:
            \\  quickformats:
            \\    source: github
            \\    repo: https://github.com/quicksilver-ai/quicksilver
            \\    subdir: packages/quickformats
            \\    version: "^0.1.0"
            \\  quickterm:
            \\    source: github
            \\    repo: https://github.com/quicksilver-ai/quicksilver.git
            \\    subdir: packages/quickterm
            \\    version: "^0.2.0"
            \\
        );
        var repo = try fsopen.openDirBeneath(a, tmp.dir.handle, "repo");
        defer repo.close();
        try std.testing.expectError(error.UnusedManifestDependency, checkRepoPackageDeps(a, std.testing.io, repo.fd, FIXTURE_IMPORTS_TSV, base_opts));
    }

    // 2. All qpk DepKind.SECTION_KEYS (weights, models, assets) are enforced for root in-tree and package checks.
    for ([_][]const u8{ "weights", "models", "assets" }) |sec| {
        var tmp = std.testing.tmpDir(.{});
        defer tmp.cleanup();
        try seedA1A2Fixture(a, tmp.dir.handle);
        const yaml = try std.fmt.allocPrint(a,
            \\package:
            \\  name: quicksilver
            \\  version: 0.1.0
            \\{s}:
            \\  quickterm:
            \\    source: github
            \\    repo: https://github.com/quicksilver-ai/quicksilver
            \\    subdir: packages/quickterm
            \\    version: "^0.2.0"
            \\
        , .{sec});
        defer a.free(yaml);
        try writeFixture(a, tmp.dir.handle, "repo/quickpack.yaml", yaml);
        var repo = try fsopen.openDirBeneath(a, tmp.dir.handle, "repo");
        defer repo.close();
        try std.testing.expectError(error.RootInTreeDep, checkRepoPackageDeps(a, std.testing.io, repo.fd, FIXTURE_IMPORTS_TSV, base_opts));
    }

    // 3. Multi-owner generated import (`from_generated=1`, two owner dirs) with no OWNED_AUX_MODULES row -> UnknownZigImport.
    {
        var tmp = std.testing.tmpDir(.{});
        defer tmp.cleanup();
        try seedA1A2Fixture(a, tmp.dir.handle);
        try writeFixture(a, tmp.dir.handle, "repo/packages/quickterm/src/root.zig",
            \\const gen = @import("multi_gen_mod");
            \\pub const y = gen;
            \\
        );
        var repo = try fsopen.openDirBeneath(a, tmp.dir.handle, "repo");
        defer repo.close();
        const multi_gen_tsv = FIXTURE_IMPORTS_TSV ++
            "multi_gen_mod\tpackages/quickformats/src/root.zig\t1\n" ++
            "multi_gen_mod\tpackages/quickquant/src/root.zig\t1\n";
        try std.testing.expectError(error.UnknownZigImport, checkRepoPackageDeps(a, std.testing.io, repo.fd, multi_gen_tsv, base_opts));
    }
}

test "package-deps-check: A3 a module built from another package's source has exactly the imports of that source" {
    const a = std.testing.allocator;
    const Case = struct { imports: []const u8, more: []const u8 = "", root: []const u8 = A3_ROOT, want: ?anyerror = null };
    const cases = [_]Case{
        .{ .imports = ".{ .name = \"fsopen\", .module = f }, .{ .name = \"qsyaml\", .module = y }" },
        .{ .imports = ".{ .name = \"qsyaml\", .module = y }", .want = error.MissingModuleImport }, // batch 20 (#1684): a new file imports fsopen
        .{ .imports = ".{ .name = \"qsyaml\", .module = y }", .more = "    m.addImport(\"fsopen\", f);\n" },
        .{ .imports = ".{ .name = \"fsopen\", .module = f }, .{ .name = \"qsyaml\", .module = y }, .{ .name = \"qsenv\", .module = f }", .want = error.UnusedModuleImport },
        .{ .imports = ".{ .name = \"fsopen\", .module = f }, .{ .name = \"qsyaml\", .module = y }, .{ .name = \"qsgate\", .module = f }" }, // only its test uses it: allowed
        .{ .imports = ".{ .name = \"fsopen\", .module = f }", .root = "const std = @import(\"std\");\n" ++ A3_ROOT, .want = error.MissingModuleImport },
    };
    for (cases) |c| {
        var tmp = std.testing.tmpDir(.{});
        defer tmp.cleanup();
        const root = tmp.dir.handle;
        try writeFixture(a, root, "repo/packages/x/src/root.zig", c.root);
        try writeFixture(a, root, "repo/packages/x/src/deep/dump.zig", "const fsopen = @import(\"fsopen\");\nconst up = @import(\"../root.zig\");\n");
        try writeFixture(a, root, "repo/packages/x/src/only_test.zig", "const qsgate = @import(\"qsgate\");\n");
        const build = try std.mem.concat(a, u8, &.{
            "pub fn build(b: *std.Build) void {\n    const m = b.createModule(.{\n        .root_source_file = b.path(\"../x/src/root.zig\"),\n        .imports = &.{ ", c.imports,
            " },\n    });\n",                                                                                                                                           c.more,
            "    const own = b.createModule(.{ .root_source_file = b.path(\"src/root.zig\") });\n}\n",
        });
        defer a.free(build);
        try writeFixture(a, root, "repo/packages/y/build.zig", build);
        var repo = try fsopen.openDirBeneath(a, root, "repo");
        defer repo.close();
        var first: ?anyerror = null;
        try checkForeignModules(a, repo.fd, true, &first);
        try std.testing.expectEqual(c.want, first);
    }
    // What nobody can read from the file is refused: a list or a root that is no literal, and a name declared twice in one block.
    const open = "pub fn build(b: *std.Build) void {\n";
    const lit = "const mod = b.createModule(.{ .root_source_file = b.path(\"../x/src/root.zig\") });\n";
    for ([_][]const u8{
        open ++ "const m = b.createModule(.{ .root_source_file = b.path(\"../x/src/root.zig\"), .imports = list });\n}\n",
        open ++ "const m = b.createModule(.{ .root_source_file = b.path(dir ++ \"/root.zig\") });\n}\n",
        open ++ "const m = b.createModule(.{ .root_source_file = b.path(root) });\n}\n",
        open ++ lit ++ "{\nconst mod = b.createModule(.{});\nmod.addImport(\"fsopen\", f);\n}\n}\n",
    }) |text| try std.testing.expectError(error.InvalidZigSource, collectForeignModules(a, text));

    // Two functions that both call their module `mod`: the second one's addImport does not count for the first.
    var mods = try collectForeignModules(a, open ++ lit ++ "}\nfn other(b: *std.Build) void {\nconst mod = b.addModule(\"y\", .{ .root_source_file = b.path(\"../y/src/root.zig\") });\nmod.addImport(\"fsopen\", f);\n}\n");
    defer {
        for (mods.items) |*m| m.deinit(a);
        mods.deinit(a);
    }
    try std.testing.expectEqual(@as(usize, 2), mods.items.len);
    try std.testing.expectEqual(@as(u32, 0), mods.items[0].imports.count());
    try std.testing.expect(mods.items[1].imports.contains("fsopen"));
}

const A3_ROOT =
    \\const y = @import("qsyaml");
    \\pub const dump = @import("deep/dump.zig");
    \\test {
    \\    _ = @import("only_test.zig");
    \\}
    \\
;

const CORE_FIXTURE_TSV =
    "# import_name\ttarget_path\tfrom_generated\n" ++
    "quicksilver\tpackages/quicksilver-core/root.zig\t0\n" ++
    "build_opts\t<options>\t1\n" ++
    "fsopen\tpackages/fsopen/src/fsopen.zig\t0\n" ++
    "qsyaml\tpackages/qsyaml/src/root.zig\t0\n" ++
    "quickgroup_common\tpackages/quickgroup-common/src/root.zig\t0\n" ++
    "quickweights\tpackages/quickweights/src/root.zig\t0\n" ++
    "qs_test_support\tpackages/qs_test_support/src/root.zig\t0\n" ++
    "core_hook_impl\tpackages/quicksilver-core/hook_default.zig\t0\n" ++
    "core_hook_impl\tpackages/quickgroup-catalog/src/hook.zig\t0\n";

const CORE_FIXTURE_FILES = [_][2][]const u8{
    .{ "repo/packages/quicksilver-core/root.zig", "const std = @import(\"std\");\nconst self = @import(\"quicksilver\");\nconst opts = @import(\"build_opts\");\nconst f = @import(\"fsopen\");\n" },
    .{ "repo/packages/quicksilver-core/hook.zig", "const impl = @import(\"core_hook_impl\");\n" },
    .{ "repo/packages/quicksilver-core/hook_default.zig", "pub const enabled = false;\n" },
    // Below the core, a test may import what it likes: a `test` block and a test file. A build script is no module source.
    .{ "repo/packages/fsopen/src/fsopen.zig", "const y = @import(\"qsyaml\");\ntest {\n    _ = @import(\"quicksilver\");\n}\n" },
    .{ "repo/packages/fsopen/src/tests.zig", "const c = @import(\"quickgroup_common\");\n" },
    .{ "repo/packages/fsopen/build.zig", "const q = @import(\"quickgroup_common\");\n" },
    .{ "repo/packages/qsyaml/src/root.zig", "pub const ok = 1;\n" },
    .{ "repo/packages/quickgroup-common/src/root.zig", "pub const c = 1;\n" },
    .{ "repo/packages/quickweights/src/root.zig", "const qs = @import(\"quicksilver\");\n" },
    .{ "repo/packages/qs_test_support/src/root.zig", "const w = @import(\"quickweights\");\n" },
};

const CoreCase = struct {
    name: []const u8,
    /// One more file of the fixture: its path and text.
    file: ?[2][]const u8 = null,
    core_deps: []const []const u8 = &.{ "packages/fsopen", "packages/qsyaml" },
    core_hooks: []const CoreHook = &.{.{ .name = "core_hook_impl", .file = "packages/quicksilver-core/hook.zig" }},
    unconfigured_paths: []const []const u8 = &.{},
    want: ?anyerror,
};

fn runCoreCase(a: std.mem.Allocator, root_fd: fsopen.Fd, c: CoreCase) !void {
    for (CORE_FIXTURE_FILES) |f| try writeFixture(a, root_fd, f[0], f[1]);
    if (c.file) |f| try writeFixture(a, root_fd, f[0], f[1]);
    var repo = try fsopen.openDirBeneath(a, root_fd, "repo");
    defer repo.close();
    var map = try ImportMap.parseAndValidate(a, repo.fd, CORE_FIXTURE_TSV, true);
    defer map.deinit(a);
    var kernel = try parseManifestRecord(a, "packages/quickgroup-common", "packages/quickgroup-common/quickpack.yaml", "package:\n  name: quickgroup-common\n  kind: kernel\n");
    defer kernel.deinit(a);
    var lib = try parseManifestRecord(a, "packages/quickweights", "packages/quickweights/quickpack.yaml", "package:\n  name: quickweights\n  kind: lib\n");
    defer lib.deinit(a);
    var first_err: ?anyerror = null;
    try checkCoreImports(a, repo.fd, &map, &.{ kernel, lib }, .{
        .core_deps = c.core_deps,
        .core_hooks = c.core_hooks,
        .unconfigured_paths = c.unconfigured_paths,
        .quiet = true,
    }, &first_err);
    if (c.want) |want| {
        std.testing.expectEqual(want, first_err orelse error.NoFailure) catch |err| {
            std.debug.print("A5 case '{s}'\n", .{c.name});
            return err;
        };
    } else if (first_err) |err| {
        std.debug.print("A5 case '{s}' fails with {s}\n", .{ c.name, @errorName(err) });
        return err;
    }
}

test "package-deps-check: A5 the core and its tests import packages/quicksilver-core/, CORE_DEPS and their listed modules only, and CORE_DEPS never reach back" {
    const a = std.testing.allocator;
    const cases = [_]CoreCase{
        // No file of packages/quicksilver-core/ imports qsyaml; the import of fsopen keeps its row alive.
        .{ .name = "baseline", .want = null },
        .{ .name = "kernel package", .file = .{ "repo/packages/quicksilver-core/bad.zig", "const c = @import(\"quickgroup_common\");\n" }, .want = error.UpwardCoreImport },
        .{ .name = "lib package that is no row", .file = .{ "repo/packages/quicksilver-core/sub/bad.zig", "const w = @import(\"quickweights\");\n" }, .want = error.UpwardCoreImport },
        .{ .name = "kernel package in a test block", .file = .{ "repo/packages/quicksilver-core/bad.zig", "test {\n    _ = @import(\"quickgroup_common\");\n}\n" }, .want = error.UpwardCoreImport },
        .{ .name = "kernel package in a test file", .file = .{ "repo/packages/quicksilver-core/bad_test.zig", "const c = @import(\"quickgroup_common\");\n" }, .want = error.UpwardCoreImport },
        .{ .name = "kernel package in a core GPU test", .file = .{ "repo/packages/quicksilver-core/gpu_tests/k.zig", "const c = @import(\"quickgroup_common\");\n" }, .want = error.UpwardCoreImport },
        .{ .name = "test helpers in an unlisted test file", .file = .{ "repo/packages/quicksilver-core/bad_test.zig", "const s = @import(\"qs_test_support\");\n" }, .want = error.UpwardCoreImport },
        .{
            .name = "test helpers in a listed test file",
            .file = .{ "repo/packages/quicksilver-core/ok_test.zig", "const s = @import(\"qs_test_support\");\n" },
            .core_hooks = &.{ .{ .name = "core_hook_impl", .file = "packages/quicksilver-core/hook.zig" }, .{ .name = "qs_test_support", .file = "packages/quicksilver-core/ok_test.zig" } },
            .want = null,
        },
        .{ .name = "hook outside its file", .file = .{ "repo/packages/quicksilver-core/device.zig", "const impl = @import(\"core_hook_impl\");\n" }, .want = error.UpwardCoreImport },
        .{
            .name = "stale hook",
            .core_hooks = &.{ .{ .name = "core_hook_impl", .file = "packages/quicksilver-core/hook.zig" }, .{ .name = "gone_impl", .file = "packages/quicksilver-core/hook.zig" } },
            .want = error.StaleAllowlistEntry,
        },
        .{
            .name = "row that imports the core",
            .file = .{ "repo/packages/quicksilver-core/w.zig", "const w = @import(\"quickweights\");\n" },
            .core_deps = &.{ "packages/fsopen", "packages/qsyaml", "packages/quickweights" },
            .want = error.UpwardCoreImport,
        },
        .{
            .name = "row of a kernel package",
            .file = .{ "repo/packages/quicksilver-core/k.zig", "const c = @import(\"quickgroup_common\");\n" },
            .core_deps = &.{ "packages/fsopen", "packages/qsyaml", "packages/quickgroup-common" },
            .want = error.CoreDepNotLib,
        },
        .{ .name = "stale row", .core_deps = &.{ "packages/fsopen", "packages/qsyaml", "packages/gone" }, .want = error.StaleAllowlistEntry },
        .{ .name = "row that imports no row", .core_deps = &.{"packages/fsopen"}, .want = error.UpwardCoreImport },
        .{ .name = "Metal source", .file = .{ "repo/packages/quicksilver-core/sub/k.metal", "" }, .want = error.MetalSourceInCore },
        .{ .name = "unknown import", .file = .{ "repo/packages/quicksilver-core/u.zig", "const u = @import(\"nowhere\");\n" }, .want = error.UnknownZigImport },
        .{
            .name = "unknown import beside an unconfigured file",
            .file = .{ "repo/packages/quicksilver-core/u.zig", "const u = @import(\"nowhere\");\n" },
            .unconfigured_paths = &.{ "packages/quicksilver-core/u", "packages/quicksilver-core/mac_test.zig" },
            .want = error.UnknownZigImport,
        },
        .{
            .name = "unknown import in an unconfigured file",
            .file = .{ "repo/packages/quicksilver-core/mac_test.zig", "const u = @import(\"nowhere\");\n" },
            .unconfigured_paths = &.{"packages/quicksilver-core/mac_test.zig"},
            .want = null,
        },
        .{
            .name = "kernel package in an unconfigured folder",
            .file = .{ "repo/packages/quicksilver-core/mac/a_test.zig", "const u = @import(\"nowhere\");\nconst c = @import(\"quickgroup_common\");\n" },
            .unconfigured_paths = &.{"packages/quicksilver-core/mac/"},
            .want = error.UpwardCoreImport,
        },
    };
    for (cases) |c| {
        var tmp = std.testing.tmpDir(.{});
        defer tmp.cleanup();
        try runCoreCase(a, tmp.dir.handle, c);
    }
}
