//! Loads an installed dependency's manifest and entrypoints through a handle
//! (store.Dir for lock packages, or an open source directory for installs).

const std = @import("std");
const fsopen = @import("fsopen");
const adapter = @import("adapter.zig");
const manifest = @import("manifest.zig");
const patchsrc = @import("patchsrc.zig");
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

/// What says which manifest of a package folder counts.
pub const PackageRef = union(enum) {
    /// The package is installed, and this is its lock entry.
    locked: *const manifest.LockEntry,
    /// No lock names the package, but this dependency declares it.
    declared: *const manifest.DepSpec,
    /// A folder as its author wrote it, or a package that nothing names.
    source,

    fn adapterKind(self: PackageRef) ?[]const u8 {
        return switch (self) {
            .locked => |e| e.adapter,
            .declared => |dep| if (dep.effectiveAdapter() != .none) "overlay" else null,
            .source => null,
        };
    }
};

/// Finds the lock entry of the package `name`: in the section `section_key`, which the caller works
/// on, else in a lock without sections, else in the first section that names it.
pub fn findPackageRef(
    lf_opt: ?*const manifest.Lockfile,
    section_key: ?[]const u8,
    dep_opt: ?*const manifest.DepSpec,
    name: []const u8,
) PackageRef {
    if (lf_opt) |lf| {
        if (section_key) |key| if (lf.findSection(key)) |sec| if (sec.findEntry(name)) |e| return .{ .locked = e };
        if (lf.findEntry(name)) |e| return .{ .locked = e };
        for (lf.sections.items) |*sec| if (sec.findEntry(name)) |e| return .{ .locked = e };
    }
    return if (dep_opt) |dep| .{ .declared = dep } else .source;
}

/// The key of the lock section for `backend` on `os_name`, for a caller that knows no architecture:
/// the installed files are those of one machine.
pub fn sectionKeyForBackend(lf_opt: ?*const manifest.Lockfile, backend: []const u8, os_name: []const u8) ?[]const u8 {
    const lf = lf_opt orelse return null;
    var other_os: ?[]const u8 = null;
    for (lf.sections.items) |*sec| {
        if (!std.ascii.eqlIgnoreCase(sec.backend, backend)) continue;
        if (std.mem.eql(u8, sec.os, os_name)) return sec.key;
        if (other_os == null) other_os = sec.key;
    }
    return other_os;
}

/// The one reader of the manifest in a package folder (#466 P20, #2061). For an adapted package the
/// generated file counts, for any other the author's file; the second file is read only if the
/// first is not there. Both are opened no-follow regular via `store.Dir`.
fn readByAdapterKind(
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
            const generated = std.mem.eql(u8, name, manifest.ADAPTED_MANIFEST_FILE);
            return if (generated) try manifest.Manifest.parseGenerated(a, text) else try manifest.Manifest.parseFromYaml(a, text);
        } else |err| switch (err) {
            error.NotInstalled => continue,
            else => return err,
        }
    }
    return null;
}

/// The manifest of the installed package that `entry` locks, or null if its folder has none.
pub fn installedManifest(a: Allocator, dir: *const store.Dir, entry: *const manifest.LockEntry) !?manifest.Manifest {
    return packageManifest(a, dir, .{ .locked = entry });
}

pub fn installedManifestAt(a: Allocator, dir_path: []const u8, entry: *const manifest.LockEntry) !?manifest.Manifest {
    var dir = try store.Dir.openPath(a, dir_path);
    defer dir.close();
    return installedManifest(a, &dir, entry);
}

/// `installedManifest` for a caller that looked for the lock entry with `findPackageRef`.
pub fn packageManifest(a: Allocator, dir: *const store.Dir, ref: PackageRef) !?manifest.Manifest {
    return readByAdapterKind(a, dir, ref.adapterKind());
}

/// The manifest in a folder that is not an installed package: the project itself, or a source
/// before or during its install.
pub fn sourceManifest(a: Allocator, dir: *const store.Dir) !?manifest.Manifest {
    return packageManifest(a, dir, .source);
}

pub fn sourceManifestAt(a: Allocator, dir_path: []const u8) !?manifest.Manifest {
    var dir = try store.Dir.openPath(a, dir_path);
    defer dir.close();
    return sourceManifest(a, &dir);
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

/// Total size of the files that one package may name for its dependencies.
const MAX_BOUND_BYTES: usize = 64 * 1024 * 1024;

/// The one rule for files and folders that a package names in its manifest `m`: they belong to that
/// package. Patches, adapter files and shims are read here from its tree `pkg_fd`, and travel with
/// the dependency. Local folders are anchored by `anchorPaths`. Every reader of an installed
/// package's dependencies calls this right after loading. A file that is missing or that qpk cannot
/// use is no error yet: a ready-built package may leave out what only its build needs, and this
/// machine may not install that dependency. `checkDeclaredByPackage` refuses it.
pub fn bindToPackage(a: Allocator, m: *manifest.Manifest, origin: PackageOrigin, pkg_fd: fsopen.Fd) Allocator.Error!void {
    // Only the generated manifest of a closure may say in which folder the files are.
    const of_closure = if (origin.adapter_kind) |kind| adapter.AdapterKind.fromString(kind) == .monorepo_closure else false;
    if (!of_closure) for (m.deps.items) |*dep| if (dep.files_from) |folder| try setUnusable(a, dep, folder, error.PathEscape);
    try anchorPaths(a, m, origin);
    var left: usize = MAX_BOUND_BYTES;
    for (m.deps.items) |*dep| try bindFiles(a, dep, &left, pkg_fd);
}

/// Reads the adapter file, the patches and the shim of `dep`, at most `left` bytes.
fn bindFiles(a: Allocator, dep: *manifest.DepSpec, left: *usize, pkg_fd: fsopen.Fd) Allocator.Error!void {
    try inlineAdapterFile(a, dep, pkg_fd);
    for (dep.patches.items) |*p| try bindFile(a, dep, p.path, patchsrc.MAX_PATCH_BYTES, left, pkg_fd);
    if (dep.adapter_overlay) |*ov| if (ov.shim) |shim| try bindFile(a, dep, shim, patchsrc.MAX_SHIM_BYTES, left, pkg_fd);
}

/// `dep` comes from the manifest of the package in `folder` of a closure. The generated manifest is
/// at the root of the closure, the files are not: records the folder, and reads the files, so that
/// the identity of `dep` has their content.
pub fn bindToClosureFolder(a: Allocator, dep: *manifest.DepSpec, folder: []const u8, closure_fd: fsopen.Fd) Allocator.Error!void {
    if (!dep.namesLocalFiles()) return;
    const own_folder = try a.dupe(u8, folder);
    if (dep.files_from) |old| a.free(old);
    dep.files_from = own_folder;
    var left: usize = MAX_BOUND_BYTES;
    try bindFiles(a, dep, &left, closure_fd);
}

/// Replaces an `adapter:` file of `dep` by its content, so that no later step reads the file.
fn inlineAdapterFile(a: Allocator, dep: *manifest.DepSpec, pkg_fd: fsopen.Fd) Allocator.Error!void {
    const path = switch (dep.effectiveAdapter()) {
        .recipe_path => |path| path,
        else => return,
    };
    var src = (try readOwn(a, dep, path, adapter.adapter_max_bytes, pkg_fd)) orelse return;
    defer src.deinit(a);
    if (adapter.AdapterOverlay.parseFromYamlAt(a, src.bytes, path)) |overlay| {
        dep.adapter_overlay = overlay;
        a.free(dep.adapter_recipe.?);
        dep.adapter_recipe = null;
    } else |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        else => try setUnusable(a, dep, path, err),
    }
}

fn bindFile(a: Allocator, dep: *manifest.DepSpec, path: []const u8, max_bytes: usize, left: *usize, pkg_fd: fsopen.Fd) Allocator.Error!void {
    if (dep.findLocalFile(path) != null) return;
    var src = (try readOwn(a, dep, path, @min(max_bytes, left.*), pkg_fd)) orelse return;
    defer src.deinit(a);
    left.* -= src.bytes.len;
    var file = try manifest.LocalFile.init(a, path, src.bytes);
    errdefer file.deinit(a);
    try dep.local_files.append(a, file);
}

/// Null if the package has no such file, or if qpk cannot use it.
fn readOwn(a: Allocator, dep: *manifest.DepSpec, path: []const u8, max_bytes: usize, pkg_fd: fsopen.Fd) Allocator.Error!?patchsrc.Result {
    const from_root = try std.fmt.allocPrint(a, "{s}{s}{s}", .{ dep.files_from orelse "", if (dep.files_from != null) "/" else "", path });
    defer a.free(from_root);
    if (patchsrc.readOptional(a, pkg_fd, from_root, max_bytes)) |file| {
        return file;
    } else |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        else => try setUnusable(a, dep, path, err),
    }
    return null;
}

/// Keeps the first one.
fn setUnusable(a: Allocator, dep: *manifest.DepSpec, path: []const u8, why: anyerror) Allocator.Error!void {
    if (dep.unusable_file == null) dep.unusable_file = try .init(a, path, why);
}

/// Variables that decide which programs, libraries and caches a build uses.
const RESERVED_ENV = [_][]const u8{
    "PATH",                    "HOME",              "TMPDIR",       "SHELL",         "ENV",                  "BASH_ENV",          "IFS",               "XDG_CACHE_HOME",
    "XDG_CONFIG_HOME",         "DEVELOPER_DIR",     "SDKROOT",      "TOOLCHAINS",    "CARGO_HOME",           "RUSTUP_HOME",       "RUSTC",             "RUSTC_WRAPPER",
    "RUSTC_WORKSPACE_WRAPPER", "PYTHONPATH",        "PYTHONHOME",   "PYTHONSTARTUP", "PERL5LIB",             "PERL5OPT",          "RUBYLIB",           "RUBYOPT",
    "NODE_PATH",               "NODE_OPTIONS",
    // Tools that a build starts, and their settings.
         "CC",           "CXX",           "CPP",                  "LD",                "AR",                "MAKEFLAGS",
    "MFLAGS",                  "GNUMAKEFLAGS",      "MAKEFILES",    "CONFIG_SITE",   "CMAKE_TOOLCHAIN_FILE", "CMAKE_PREFIX_PATH", "JAVA_TOOL_OPTIONS", "_JAVA_OPTIONS",
    "JDK_JAVA_OPTIONS",        "GOROOT",            "GOTOOLCHAIN",  "GOFLAGS",
    // Where compilers look for programs, headers and libraries.
          "COMPILER_PATH",        "GCC_EXEC_PREFIX",   "CPATH",             "C_INCLUDE_PATH",
    "CPLUS_INCLUDE_PATH",      "OBJC_INCLUDE_PATH", "LIBRARY_PATH", "TMP",           "TEMP",
};
const RESERVED_ENV_PREFIXES = [_][]const u8{
    "GIT_", "SSH_", "ZIG_", "LD_", "DYLD_", "CCACHE_", "SCCACHE_", "CARGO_BUILD_", "CARGO_TARGET_", "PKG_CONFIG_",
};
const RESERVED_ENV_SUFFIXES = [_][]const u8{"_COMPILER_LAUNCHER"};

/// Whether the adapter of a package's dependency may not set the variable `key`. The project's own
/// adapters may set it.
fn isReservedEnv(key: []const u8) bool {
    for (RESERVED_ENV) |name| if (std.ascii.eqlIgnoreCase(key, name)) return true;
    for (RESERVED_ENV_PREFIXES) |prefix| if (std.ascii.startsWithIgnoreCase(key, prefix)) return true;
    for (RESERVED_ENV_SUFFIXES) |suffix| if (std.ascii.endsWithIgnoreCase(key, suffix)) return true;
    return false;
}

/// The one check of what a package asks for its dependency `dep`, after `bindToPackage`. The graph
/// walk and the frozen replay call it for every edge, also when the dependency is already installed,
/// and `qpk publish` calls it for the package itself. `package` is the name of the one that asks.
pub fn checkDeclaredByPackage(dep: *const manifest.DepSpec, package: []const u8) error{ PathEscape, InvalidTransitiveManifest, ReservedEnvKey }!void {
    const local_folder = dep.source == .path or if (dep.adapter_overlay) |*ov| ov.namesLocalFolder() else false;
    if (local_folder and !dep.path_anchored) {
        std.debug.print("qpk: refusing '{s}': only your own project, or a package that is itself a local folder, may use a local folder as a dependency\n", .{dep.name});
        return error.PathEscape;
    }
    if (dep.unusable_file) |file| {
        std.debug.print(
            "qpk: refusing '{s}': qpk cannot use the file '{s}' that the package '{s}' names for it ({s})\n",
            .{ dep.name, file.path, package, @errorName(file.why) },
        );
        return error.InvalidTransitiveManifest;
    }
    if (dep.missingLocalFile()) |path| {
        std.debug.print(
            "qpk: refusing '{s}': the package '{s}' names the file '{s}' for it, but does not have the file; if a `files:` list limits what is installed of '{s}', the list must hold it\n",
            .{ dep.name, package, path, package },
        );
        return error.InvalidTransitiveManifest;
    }
    if (dep.adapter_overlay) |*ov| for (ov.env.keys()) |key| if (isReservedEnv(key)) {
        std.debug.print("qpk: refusing '{s}': the adapter that the package '{s}' gives it may not set '{s}'\n", .{ dep.name, package, key });
        return error.ReservedEnvKey;
    };
}

/// The one rule for local folders that a package names in its manifest `m`: only a package that is
/// itself a local folder may do that, and the names start at its own folder. They are rewritten
/// here to start at the project; `checkDeclaredByPackage` refuses the others.
fn anchorPaths(a: Allocator, m: *manifest.Manifest, origin: PackageOrigin) Allocator.Error!void {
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

test "error-path: anchorPaths, anchorPath" {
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
            const checked = checkDeclaredByPackage(dep, "pkg");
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
            for (m.deps.items) |*dep| try checkDeclaredByPackage(dep, "pkg");
            try anchorPath(a, "x", &m.findDep("near").?.path);
        }
    }.body, .{yaml});
    try std.testing.expect(runs >= 2);
}

test "isReservedEnv" {
    const refused = [_][]const u8{
        "PATH",                    "path",              "HOME",                 "TMPDIR",            "TMP",                       "TEMP",                        "SHELL",      "ENV",               "BASH_ENV",           "IFS",               "XDG_CACHE_HOME", "XDG_CONFIG_HOME",
        "DEVELOPER_DIR",           "SDKROOT",           "TOOLCHAINS",           "CC",                "Cc",                        "CXX",                         "CPP",        "LD",                "AR",                 "MAKEFLAGS",         "MFLAGS",         "GNUMAKEFLAGS",
        "MAKEFILES",               "CONFIG_SITE",       "CMAKE_TOOLCHAIN_FILE", "CMAKE_PREFIX_PATH", "CMAKE_C_COMPILER_LAUNCHER", "CMAKE_CXX_COMPILER_LAUNCHER", "CARGO_HOME", "CARGO_BUILD_RUSTC", "CARGO_TARGET_DIR",   "RUSTUP_HOME",       "RUSTC",          "RUSTC_WRAPPER",
        "RUSTC_WORKSPACE_WRAPPER", "JAVA_TOOL_OPTIONS", "_JAVA_OPTIONS",        "JDK_JAVA_OPTIONS",  "GOROOT",                    "GOTOOLCHAIN",                 "GOFLAGS",    "PYTHONPATH",        "PYTHONHOME",         "PYTHONSTARTUP",     "PERL5LIB",       "PERL5OPT",
        "RUBYLIB",                 "RUBYOPT",           "NODE_PATH",            "NODE_OPTIONS",      "COMPILER_PATH",             "GCC_EXEC_PREFIX",             "CPATH",      "C_INCLUDE_PATH",    "CPLUS_INCLUDE_PATH", "OBJC_INCLUDE_PATH", "LIBRARY_PATH",   "PKG_CONFIG_PATH",
        "PKG_CONFIG_LIBDIR",       "GIT_DIR",           "SSH_AUTH_SOCK",        "ZIG_LIB_DIR",       "LD_LIBRARY_PATH",           "DYLD_LIBRARY_PATH",           "CCACHE_DIR", "SCCACHE_DIR",
    };
    for (refused) |key| std.testing.expect(isReservedEnv(key)) catch |err| {
        std.debug.print("not refused: {s}\n", .{key});
        return err;
    };
    // Each name of the list is in the table above.
    for (RESERVED_ENV) |name| {
        for (refused) |key| {
            if (std.mem.eql(u8, name, key)) break;
        } else return error.TestUnexpectedResult;
    }
    for ([_][]const u8{ "MODE", "CFLAGS", "CXXFLAGS", "LDFLAGS", "CCX", "ARCH", "CMAKE_BUILD_TYPE", "CARGO_PROFILE", "TMPX" }) |key| {
        try std.testing.expect(!isReservedEnv(key));
    }
}

test "error-path: bindToPackage, bindFiles, bindToClosureFolder, inlineAdapterFile, bindFile, readOwn, setUnusable, checkDeclaredByPackage" {
    const qsgate = @import("qsgate");
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(io, .{ .sub_path = "fix.patch", .data = "one\n" });
    try tmp.dir.writeFile(io, .{ .sub_path = "shim.c", .data = "int shim;\n" });
    try tmp.dir.writeFile(io, .{ .sub_path = "adapter.yaml", .data = "kind: make\nshim: shim.c\nenv:\n  MODE: fast\n" });
    try tmp.dir.symLink(io, "fix.patch", "link.patch", .{});
    const yaml = "package:\n  name: pkg\nlibs:\n" ++
        "  whole:\n    source: github\n    repo: acme/whole\n    patches: [fix.patch]\n    adapter: adapter.yaml\n" ++
        "  lacks:\n    source: github\n    repo: acme/lacks\n    patches: [none.patch]\n" ++
        "  recipe:\n    source: github\n    repo: acme/recipe\n    adapter: none.yaml\n" ++
        "  env:\n    source: github\n    repo: acme/env\n    adapter:\n      build: make\n      env:\n        Path: x\n";
    const origin: PackageOrigin = .{ .source = .github };

    var m = try manifest.Manifest.parseFromYaml(gpa, yaml);
    defer m.deinit();
    const whole = m.findDep("whole").?;
    const unbound = try manifest.baseIdentityDigest(gpa, whole);
    try bindToPackage(gpa, &m, origin, tmp.dir.handle);
    try std.testing.expectEqual(@as(?[]u8, null), whole.adapter_recipe);
    try std.testing.expectEqualStrings("fast", whole.adapter_overlay.?.env.get("MODE").?);
    try std.testing.expectEqualStrings("one\n", whole.findLocalFile("fix.patch").?.bytes);
    try std.testing.expectEqualStrings("int shim;\n", whole.findLocalFile("shim.c").?.bytes);
    try checkDeclaredByPackage(whole, "pkg");
    try std.testing.expectError(error.InvalidTransitiveManifest, checkDeclaredByPackage(m.findDep("lacks").?, "pkg"));
    try std.testing.expectError(error.InvalidTransitiveManifest, checkDeclaredByPackage(m.findDep("recipe").?, "pkg"));
    try std.testing.expectError(error.ReservedEnvKey, checkDeclaredByPackage(m.findDep("env").?, "pkg"));

    // The content is part of the identity: with another patch it is another dependency.
    const bound = try manifest.baseIdentityDigest(gpa, whole);
    try std.testing.expect(!std.mem.eql(u8, &unbound, &bound));
    try tmp.dir.writeFile(io, .{ .sub_path = "fix.patch", .data = "two\n" });
    var other = try manifest.Manifest.parseFromYaml(gpa, yaml);
    defer other.deinit();
    try bindToPackage(gpa, &other, origin, tmp.dir.handle);
    try std.testing.expect(!std.mem.eql(u8, &bound, &try manifest.baseIdentityDigest(gpa, other.findDep("whole").?)));

    var linked = try manifest.Manifest.parseFromYaml(gpa, "package:\n  name: pkg\nlibs:\n  dep:\n    source: github\n    repo: acme/dep\n    patches: [link.patch]\n");
    defer linked.deinit();
    // An unusable file is an error of the one dependency, and only if it is installed.
    try bindToPackage(gpa, &linked, origin, tmp.dir.handle);
    const dep = linked.findDep("dep").?;
    try std.testing.expectEqual(error.PathEscape, dep.unusable_file.?.why);
    try std.testing.expectError(error.InvalidTransitiveManifest, checkDeclaredByPackage(dep, "pkg"));
    const small = m.findDep("lacks").?;
    var left: usize = 2;
    try bindFile(gpa, small, "fix.patch", 100, &left, tmp.dir.handle);
    try std.testing.expectEqual(error.TooLarge, small.unusable_file.?.why);

    // Only qpk writes `files_from`, and only for a closure.
    const with_folder = "package:\n  name: pkg\nlibs:\n  dep:\n    source: github\n    repo: acme/dep\n    files_from: sub\n    patches: [fix.patch]\n";
    try std.testing.expectError(error.InvalidManifest, manifest.Manifest.parseFromYaml(gpa, with_folder));
    for ([_]?[]const u8{ null, "overlay" }) |kind| {
        var copied = try manifest.Manifest.parseGenerated(gpa, with_folder);
        defer copied.deinit();
        try bindToPackage(gpa, &copied, .{ .source = .github, .adapter_kind = kind }, tmp.dir.handle);
        try std.testing.expectError(error.InvalidTransitiveManifest, checkDeclaredByPackage(copied.findDep("dep").?, "pkg"));
    }

    // Without memory for the path the field stays null: `deinit` would free a path that was never written.
    var blank: manifest.DepSpec = .{ .name = &.{} };
    try std.testing.expectError(error.OutOfMemory, setUnusable(std.testing.failing_allocator, &blank, "link.patch", error.PathEscape));
    try std.testing.expect(blank.unusable_file == null);

    const runs = try qsgate.run(struct {
        fn body(a: Allocator, text: []const u8, fd: fsopen.Fd) !void {
            var one = try manifest.Manifest.parseFromYaml(a, text);
            defer one.deinit();
            const d = one.findDep("whole").?;
            var with_link = try manifest.Manifest.parseGenerated(a, "package:\n  name: pkg\nlibs:\n  dep:\n    source: github\n    repo: acme/dep\n    patches: [link.patch]\n");
            defer with_link.deinit();
            const linked_dep = &with_link.deps.items[0];
            try bindToClosureFolder(a, linked_dep, "none", fd);
            try setUnusable(a, linked_dep, "link.patch", error.PathEscape);
            var bad = try linked_dep.clone(a);
            defer bad.deinit(a);
            try std.testing.expectEqualStrings("link.patch", bad.unusable_file.?.path);

            try inlineAdapterFile(a, d, fd);
            var room: usize = 100;
            try bindFile(a, d, "fix.patch", 100, &room, fd);
            var src = (try readOwn(a, d, "shim.c", 100, fd)).?;
            defer src.deinit(a);
            var budget: usize = 100;
            try bindFiles(a, d, &budget, fd);
            try bindToPackage(a, &one, .{ .source = .github }, fd);
            try checkDeclaredByPackage(d, "pkg");
        }
    }.body, .{ yaml, tmp.dir.handle });
    try std.testing.expect(runs >= 2);
}

/// Inspects a local `path` dependency's `quickpack.yaml` when `dep_dir` is an existing
/// directory and returns its declared `package.kind`, or `null` when `dep_dir` is absent,
/// not a directory (e.g. a single file asset), or declares no `package.kind`.
pub fn probeLocalPackageKindAt(a: Allocator, io: std.Io, dep_dir: []const u8) !?manifest.DepKind {
    _ = io;
    const trimmed = std.mem.trimEnd(u8, dep_dir, "/");
    const use_path = if (trimmed.len == 0) "/" else trimmed;
    const st_opt = try fsopen.statAnyOptional(a, fsopen.CWD, use_path, .{
        .source = .typed,
        .max_bytes = 0,
    });
    const st = st_opt orelse return null;
    if (st.kind != .directory) return null;
    var pm_opt = try sourceManifestAt(a, use_path);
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
    ref: PackageRef,
) !?manifest.EntrypointSpec {
    _ = io;
    if (manifest.resolveDepEntrypointWithSource(dep_opt, null, endpoint)) |resolved| {
        if (resolved.source == .consumer_specific) {
            return try resolved.spec.cloneResolved(allocator, os_name);
        }
    }
    var pkg_m_opt = if (dir) |d_h| try packageManifest(allocator, d_h, ref) else null;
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
    ref: PackageRef,
) !?manifest.EntrypointSpec {
    var dir = try store.Dir.openPath(allocator, dep_dir);
    defer dir.close();
    return loadDepEntrypoint(allocator, io, dep_opt, &dir, endpoint, os_name, ref);
}

fn testEntry(adapter_kind: ?[]const u8) manifest.LockEntry {
    return .{
        .name = @constCast("dual"),
        .kind = .lib,
        .source = .path,
        .resolved = @constCast("path:dual"),
        .sha256 = @constCast(""),
        .adapter = if (adapter_kind) |k| @constCast(k) else null,
    };
}

test "dep_manifest: findPackageRef takes the entry of the caller's section (#2061)" {
    const gpa = std.testing.allocator;
    var lf = manifest.Lockfile.init(gpa);
    defer {
        for (lf.sections.items) |*sec| sec.entries.clearAndFree(gpa);
        lf.deinit();
    }
    for ([_][3][]const u8{ .{ "cpu/linux/x86_64", "cpu", "" }, .{ "cuda/linux/x86_64", "cuda", "overlay" } }) |row| {
        var sec = try manifest.LockSection.initCopy(gpa, row[0], row[1], "linux", "x86_64");
        errdefer sec.deinit(gpa);
        try sec.entries.append(gpa, testEntry(if (row[2].len > 0) row[2] else null));
        try lf.sections.append(gpa, sec);
    }
    try std.testing.expect(findPackageRef(&lf, "cpu/linux/x86_64", null, "dual").locked.adapter == null);
    try std.testing.expectEqualStrings("overlay", findPackageRef(&lf, "cuda/linux/x86_64", null, "dual").locked.adapter.?);
    // The lock has no section for this machine: any section that names the package.
    try std.testing.expect(findPackageRef(&lf, "metal/macos/arm64", null, "dual") == .locked);
    try std.testing.expectEqualStrings("cuda/linux/x86_64", sectionKeyForBackend(&lf, "cuda", "linux").?);
    try std.testing.expectEqualStrings("cpu/linux/x86_64", sectionKeyForBackend(&lf, "cpu", "macos").?);
    try std.testing.expect(sectionKeyForBackend(&lf, "metal", "macos") == null);
    try std.testing.expect(findPackageRef(&lf, null, null, "other") == .source);
    const dep: manifest.DepSpec = .{ .name = @constCast("other"), .kind = .lib, .source = .path };
    try std.testing.expect(findPackageRef(null, null, &dep, "other") == .declared);
}

test "error-path: sourceManifest, sourceManifestAt, installedManifest, installedManifestAt, packageManifest, readByAdapterKind, loadDepEntrypoint, loadDepEntrypointAt, probeLocalPackageKindAt, applyDeclaredPathKind" {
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

    // P20: a lock entry with an adapter selects `.quickpack-adapted.yaml` over `quickpack.yaml`;
    // one without, or with "native_quickpack", selects `quickpack.yaml`.
    const adapted_entry = testEntry("raw_asset");
    const native_entry = testEntry("native_quickpack");
    {
        var ep_adapted = (try loadDepEntrypointAt(gpa, io, null, root, "cpu", "linux", .{ .locked = &adapted_entry })).?;
        defer ep_adapted.deinit(gpa);
        try std.testing.expectEqualStrings("libadapted.so", ep_adapted.library);
        try std.testing.expectEqualStrings("adapted_init", ep_adapted.symbol.?);

        var ep_native = (try loadDepEntrypointAt(gpa, io, null, root, "cpu", "linux", .source)).?;
        defer ep_native.deinit(gpa);
        try std.testing.expectEqualStrings("libnative.so", ep_native.library);

        var ep_native_kind = (try loadDepEntrypointAt(gpa, io, null, root, "cpu", "linux", .{ .locked = &native_entry })).?;
        defer ep_native_kind.deinit(gpa);
        try std.testing.expectEqualStrings("libnative.so", ep_native_kind.library);
    }

    const runs_m = try qsgate.run(struct {
        fn runManifest(a: Allocator, path: []const u8, entry: *const manifest.LockEntry) !void {
            if (try sourceManifestAt(a, path)) |m_val| {
                var m = m_val;
                m.deinit();
            }
            if (try installedManifestAt(a, path, entry)) |m_val| {
                var m = m_val;
                m.deinit();
            }
            var dir = try store.Dir.openPath(a, path);
            defer dir.close();
            if (try sourceManifest(a, &dir)) |m_val| {
                var m = m_val;
                m.deinit();
            }
            if (try installedManifest(a, &dir, entry)) |m_val| {
                var m = m_val;
                m.deinit();
            }
            if (try packageManifest(a, &dir, .source)) |m_val| {
                var m = m_val;
                m.deinit();
            }
            if (try readByAdapterKind(a, &dir, null)) |m_val| {
                var m = m_val;
                m.deinit();
            }
        }
    }.runManifest, .{ root, &adapted_entry });
    try std.testing.expect(runs_m >= 2);

    const runs_ep = try qsgate.run(struct {
        fn runEp(a: Allocator, io_h: std.Io, path: []const u8, entry: *const manifest.LockEntry) !void {
            if (try loadDepEntrypointAt(a, io_h, null, path, "cpu", "linux", .{ .locked = entry })) |ep_val| {
                var ep = ep_val;
                ep.deinit(a);
            }
            var dir = try store.Dir.openPath(a, path);
            defer dir.close();
            if (try loadDepEntrypoint(a, io_h, null, &dir, "cpu", "linux", .source)) |ep_val| {
                var ep = ep_val;
                ep.deinit(a);
            }
        }
    }.runEp, .{ io, root, &adapted_entry });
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
