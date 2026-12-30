// SPDX-License-Identifier: Apache-2.0
//! Single owner of Quickpack home (`QUICKPACK_HOME` or `$HOME/.quickpack`) and
//! user command bin directory (`QPK_INSTALL_DIR` or `$HOME/.local/bin`) resolution.

const std = @import("std");
const fsopen = @import("fsopen");
const qsgate = @import("qsgate");
const manifest = @import("manifest.zig");
const store = @import("store.zig");
const Allocator = std.mem.Allocator;

/// Typed home/path environment resolved once at CLI startup via `qsenv`.
pub const HomeEnv = struct {
    quickpack_home: ?[]const u8 = null,
    home: ?[]const u8 = null,
    install_dir: ?[]const u8 = null,
    no_modify_path: ?[]const u8 = null,
    shell: ?[]const u8 = null,
    zdotdir: ?[]const u8 = null,
    xdg_config_home: ?[]const u8 = null,
    /// The user's own `PATH`. Builds can get another one (`zig_preflight.buildPathWithFallback`).
    path: ?[]const u8 = null,
};

pub fn shouldSkipPathModify(env: HomeEnv, cli_no_modify_path: bool) bool {
    if (cli_no_modify_path) return true;
    const raw = env.no_modify_path orelse return false;
    const trimmed = std.mem.trim(u8, raw, " \t\r\n");
    if (trimmed.len == 0) return false;
    if (std.ascii.eqlIgnoreCase(trimmed, "0") or
        std.ascii.eqlIgnoreCase(trimmed, "false") or
        std.ascii.eqlIgnoreCase(trimmed, "no"))
    {
        return false;
    }
    return true;
}
/// The one spelling of the home that every reader and writer uses. `..` is refused: behind a link or a
/// missing folder it can mean another place later than now.
pub fn quickpackHomeOptional(allocator: Allocator, env: HomeEnv) error{ InvalidHome, OutOfMemory }!?[]u8 {
    if (env.quickpack_home) |h| {
        if (h.len > 0) return try cleanHomePath(allocator, h);
    }
    const home = env.home orelse return null;
    if (home.len == 0) return null;
    return try store.storeRootPath(allocator, home);
}

/// `path` without `//`, `.` and a slash at the end.
fn cleanHomePath(allocator: Allocator, path: []const u8) error{ InvalidHome, OutOfMemory }![]u8 {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(allocator);
    if (path[0] == '/') try out.append(allocator, '/');
    var parts = std.mem.tokenizeScalar(u8, path, '/');
    while (parts.next()) |part| {
        if (std.mem.eql(u8, part, ".")) continue;
        if (std.mem.eql(u8, part, "..")) {
            std.debug.print("qpk: QUICKPACK_HOME is '{s}'; write this path without '..'\n", .{path});
            return error.InvalidHome;
        }
        if (out.items.len > 0 and out.items[out.items.len - 1] != '/') try out.append(allocator, '/');
        try out.appendSlice(allocator, part);
    }
    if (out.items.len == 0) try out.append(allocator, '.');
    return out.toOwnedSlice(allocator);
}

pub fn quickpackHome(allocator: Allocator, env: HomeEnv) error{ HomeNotSet, InvalidHome, OutOfMemory }![]u8 {
    return (try quickpackHomeOptional(allocator, env)) orelse return error.HomeNotSet;
}

/// The folder in the Quickpack home that holds the user's own packages.
pub const GLOBAL_DIR = "global";

pub const ProjectFolder = union(enum) {
    /// The folder itself is a project.
    here,
    /// The folder of the user's own packages applies. It may not exist yet. Null if no home is set.
    user: ?[]u8,

    pub fn deinit(self: *ProjectFolder, allocator: Allocator) void {
        switch (self.*) {
            .here => {},
            .user => |path| if (path) |p| allocator.free(p),
        }
        self.* = undefined;
    }
};

/// The one answer for `qpk` and `qsrv` to the question which packages apply in the folder `dir`: its
/// own if it has a `quickpack.yaml`, else those of the user (#2168). The folders above do not count.
/// A `quickpack.lock` or a `.quickpack` alone is no project: in the home folder, `.quickpack` is qpk's.
pub fn projectFolder(allocator: Allocator, env: HomeEnv, dir: []const u8) !ProjectFolder {
    if (try hasManifest(allocator, dir)) return .here;
    const home = (try quickpackHomeOptional(allocator, env)) orelse return .{ .user = null };
    defer allocator.free(home);
    if (!std.fs.path.isAbsolute(home)) {
        std.debug.print("qpk: the folder of qpk is '{s}'; set QUICKPACK_HOME to a full path\n", .{home});
        return error.InvalidHome;
    }
    return .{ .user = try std.fmt.allocPrint(allocator, "{s}/" ++ GLOBAL_DIR, .{home}) };
}

/// True if the folder `dir` has a `quickpack.yaml`.
pub fn hasManifest(allocator: Allocator, dir: []const u8) !bool {
    var folder = try fsopen.openDir(allocator, fsopen.CWD, dir, .{ .source = .typed, .max_bytes = 0 });
    defer folder.close();
    return try fsopen.statOptional(allocator, folder.fd, manifest.MANIFEST_FILE, .{ .source = .project, .max_bytes = 0 }, .file) != null;
}

const MAX_LINKS = 32;

/// `path` without links, also without a link to a folder that does not exist yet. The part that does
/// not exist yet stays as it is.
fn realPathOfMaybeNew(a: Allocator, path: []const u8) ![]const u8 {
    var whole = std.mem.trimEnd(u8, path, "/");
    var head = whole;
    var links: usize = 0;
    while (head.len > 0) {
        const parent = std.fs.path.dirname(head) orelse "";
        if (try fsopen.canonicalPathBestEffort(a, head)) |real| {
            const rest = std.mem.trimStart(u8, whole[head.len..], "/");
            if (rest.len == 0) return real;
            return std.fmt.allocPrint(a, "{s}/{s}", .{ std.mem.trimEnd(u8, real, "/"), rest });
        }
        const st = try fsopen.statAnyOptional(a, fsopen.CWD, head, .{ .source = .typed, .max_bytes = 0 });
        if (st == null or st.?.kind != .symlink) {
            head = parent;
            continue;
        }
        links += 1;
        if (links > MAX_LINKS) return error.InvalidHome;
        const target = try fsopen.readLinkAt(a, fsopen.CWD, head);
        const from = if (std.fs.path.isAbsolute(target)) "" else try std.fmt.allocPrint(a, "{s}/", .{parent});
        whole = try std.fmt.allocPrint(a, "{s}{s}{s}", .{ from, std.mem.trimEnd(u8, target, "/"), whole[head.len..] });
        head = whole;
    }
    return whole;
}

pub const ProjectStore = union(enum) {
    existing: fsopen.Stat,
    /// The absolute path of a store that does not exist yet.
    missing: []const u8,
};

/// True if the home of `env` is the folder `project_store`, or lies in it. It compares the folders
/// themselves. For a store that does not exist yet it compares the parent folder, and the name without
/// regard to letter case, because the disk may do the same.
pub fn homeIsIn(allocator: Allocator, env: HomeEnv, project_store: ProjectStore) !bool {
    var arena = std.heap.ArenaAllocator.init(allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const home = (try quickpackHomeOptional(a, env)) orelse return false;
    if (!std.fs.path.isAbsolute(home)) return false;

    var at: ?[]const u8 = try realPathOfMaybeNew(a, home);
    while (at) |dir| : (at = std.fs.path.dirname(dir)) {
        if (dir.len <= 1) break;
        const st = try statFolder(a, dir);
        switch (project_store) {
            .existing => |want| if (st) |have| {
                if (sameFolder(have, want)) return true;
            },
            .missing => |path| if (st == null and std.ascii.eqlIgnoreCase(std.fs.path.basename(dir), std.fs.path.basename(path))) {
                const have = try statFolder(a, std.fs.path.dirname(dir) orelse "/") orelse continue;
                const want = try statFolder(a, std.fs.path.dirname(path) orelse "/") orelse continue;
                if (sameFolder(have, want)) return true;
            },
        }
    }
    return false;
}

fn statFolder(a: Allocator, path: []const u8) !?fsopen.Stat {
    // The root has no parent to look it up in.
    if (std.mem.eql(u8, path, "/")) return try fsopen.statNoFollow(a, fsopen.CWD, path);
    return fsopen.statAnyOptional(a, fsopen.CWD, path, .{ .source = .typed, .max_bytes = 0 });
}

fn sameFolder(x: fsopen.Stat, y: fsopen.Stat) bool {
    return x.dev == y.dev and x.ino == y.ino;
}

/// The full path of the current folder. Says why if there is none.
pub fn currentFolder(a: Allocator) error{ PathTooLong, IoFailed, OutOfMemory }![]u8 {
    return fsopen.canonicalPath(a, ".") catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        error.PathTooLong => {
            sayPathTooLong(".");
            return error.PathTooLong;
        },
        else => {
            std.debug.print("qpk: cannot read the path of the current folder ({s})\n", .{@errorName(err)});
            return error.IoFailed;
        },
    };
}

pub fn sayPathTooLong(path: []const u8) void {
    const what = if (std.mem.eql(u8, path, ".")) "this folder" else path;
    std.debug.print("qpk: the full path of {s} is longer than this system allows ({d} bytes); move the project to a folder with a shorter path\n", .{ what, std.fs.max_path_bytes });
}

/// Refuses the current folder as a project if its `.quickpack` is the qpk home or holds it, before any
/// work (#1992). `activation.refuseHomeFolder` looks again when `.quickpack` is replaced or removed.
pub fn refuseQpkHomeAsProject(allocator: Allocator, env: HomeEnv) !void {
    var arena = std.heap.ArenaAllocator.init(allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const cwd = try currentFolder(a);
    const live = try store.storeRootPath(a, cwd);
    const project_store: ProjectStore = if (try statFolder(a, live)) |st| .{ .existing = st } else .{ .missing = live };
    if (!try homeIsIn(a, env, project_store)) return;
    std.debug.print(
        "qpk: '{s}' is the folder of qpk itself, or holds it (QUICKPACK_HOME is '{s}'), so this folder cannot be a project; go to your project's folder\n",
        .{ live, (try quickpackHomeOptional(a, env)) orelse "" },
    );
    return error.QpkHomeInProject;
}

/// Single owner for "where user commands go" (shared rule with `scripts/install-qpk.sh`):
/// `QPK_INSTALL_DIR` if non-empty, otherwise `$HOME/.local/bin`.
pub fn commandBinDirOptional(allocator: Allocator, env: HomeEnv) Allocator.Error!?[]u8 {
    if (env.install_dir) |d| {
        const trimmed = std.mem.trimEnd(u8, d, "/");
        if (trimmed.len > 0) return try allocator.dupe(u8, trimmed);
        if (d.len > 0) return try allocator.dupe(u8, d);
    }
    const home = env.home orelse return null;
    if (home.len == 0) return null;
    const trimmed_home = std.mem.trimEnd(u8, home, "/");
    return try std.fmt.allocPrint(allocator, "{s}/.local/bin", .{trimmed_home});
}

pub fn commandBinDir(allocator: Allocator, env: HomeEnv) error{ HomeNotSet, OutOfMemory }![]u8 {
    return (try commandBinDirOptional(allocator, env)) orelse return error.HomeNotSet;
}

/// Single owner for the per-user Quickpack config directory (`$XDG_CONFIG_HOME/qpk` when
/// `XDG_CONFIG_HOME` is an absolute non-empty path, otherwise `$HOME/.config/qpk`).
pub fn qpkConfigDirOptional(allocator: Allocator, env: HomeEnv) Allocator.Error!?[]u8 {
    if (env.xdg_config_home) |xdg| {
        const t = std.mem.trimEnd(u8, xdg, "/");
        if (t.len > 0 and std.fs.path.isAbsolute(t)) {
            return try std.fmt.allocPrint(allocator, "{s}/qpk", .{t});
        }
    }
    const home = env.home orelse return null;
    const trimmed_home = std.mem.trimEnd(u8, home, "/");
    if (trimmed_home.len == 0) return null;
    return try std.fmt.allocPrint(allocator, "{s}/.config/qpk", .{trimmed_home});
}

pub fn qpkConfigDir(allocator: Allocator, env: HomeEnv) error{ HomeNotSet, OutOfMemory }![]u8 {
    return (try qpkConfigDirOptional(allocator, env)) orelse return error.HomeNotSet;
}

test "error-path: cleanHomePath, realPathOfMaybeNew, homeIsIn, statFolder, refuseQpkHomeAsProject" {
    const a = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const cwd = (try fsopen.canonicalPathBestEffort(a, ".")).?;
    defer a.free(cwd);
    const live = try store.storeRootPath(a, cwd);
    defer a.free(live);
    const inside = try std.fmt.allocPrint(a, "{s}/not/made/yet", .{live});
    defer a.free(inside);
    const outside = try std.fmt.allocPrint(a, "{s}/.zig-cache/tmp/{s}/home/", .{ cwd, &tmp.sub_path });
    defer a.free(outside);

    try std.testing.expectError(error.QpkHomeInProject, refuseQpkHomeAsProject(a, .{ .home = cwd }));
    try std.testing.expectError(error.QpkHomeInProject, refuseQpkHomeAsProject(a, .{ .quickpack_home = inside }));
    try refuseQpkHomeAsProject(a, .{});
    for ([_][2][]const u8{ .{ "//a/./b//", "/a/b" }, .{ "a/b", "a/b" }, .{ "./", "." }, .{ "/", "/" }, .{ "/a..b/...", "/a..b/..." } }) |row| {
        const clean = try cleanHomePath(a, row[0]);
        defer a.free(clean);
        try std.testing.expectEqualStrings(row[1], clean);
    }
    try std.testing.expectError(error.InvalidHome, cleanHomePath(a, "/a/../b"));

    // Links that never end.
    try fsopen.createSymlinkAtZ(tmp.dir.handle, "loop", "loop");
    const loop = try std.fmt.allocPrint(a, "{s}/.zig-cache/tmp/{s}/loop", .{ cwd, &tmp.sub_path });
    defer a.free(loop);
    try std.testing.expectError(error.InvalidHome, homeIsIn(a, .{ .quickpack_home = loop }, .{ .missing = live }));
    // A project in the root folder.
    try std.testing.expect(try homeIsIn(a, .{ .quickpack_home = "/.Quickpack-of-a-test/sub" }, .{ .missing = "/.quickpack-of-a-test" }));
    const runs = try qsgate.run(struct {
        fn body(gate: Allocator, home: []const u8) !void {
            var arena = std.heap.ArenaAllocator.init(gate);
            defer arena.deinit();
            const real = try realPathOfMaybeNew(arena.allocator(), home);
            try std.testing.expectEqualStrings(std.mem.trimEnd(u8, home, "/"), real);
            try std.testing.expectEqualStrings(real, try cleanHomePath(arena.allocator(), home));
            const root = (try statFolder(arena.allocator(), "/")).?;
            try std.testing.expect(!try homeIsIn(gate, .{ .quickpack_home = home }, .{ .existing = root }));
            try std.testing.expect(!try homeIsIn(gate, .{ .quickpack_home = home }, .{ .missing = "/.quickpack" }));
            try refuseQpkHomeAsProject(gate, .{ .quickpack_home = home });
        }
    }.body, .{outside});
    try std.testing.expect(runs >= 2);
}

test "error-path: currentFolder" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    const start = try currentFolder(a);
    defer a.free(start);
    const runs = try qsgate.run(struct {
        fn body(gate: Allocator) !void {
            gate.free(try currentFolder(gate));
        }
    }.body, .{});
    try std.testing.expect(runs >= 1);

    // A folder whose full path is too long. Each step down is short.
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var orig = try fsopen.openDir(a, fsopen.CWD, ".", .{ .source = .typed, .max_bytes = 0 });
    defer orig.close();
    defer fsopen.changeDirFd(orig.fd) catch @panic("cannot go back to the first folder");
    try fsopen.changeDirFd(tmp.dir.handle);
    const step: [200]u8 = @splat('d');
    for (0..std.fs.max_path_bytes / step.len + 1) |_| {
        try std.Io.Dir.cwd().createDir(io, &step, .default_dir);
        try fsopen.changeDirPath(a, &step);
    }
    try std.testing.expectError(error.PathTooLong, currentFolder(a));
    try std.testing.expectError(error.PathTooLong, refuseQpkHomeAsProject(a, .{}));
    try std.testing.expectError(error.PathTooLong, @import("project_init.zig").resolvePackageNameAlloc(a, null));
    try std.testing.expectError(error.PathTooLong, @import("target_context.zig").resolveTargetContext(a, io, .{}, null, "cpu", null));
}

test "error-path: projectFolder, hasManifest" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try tmp.dir.realPathFileAlloc(io, ".", gpa);
    defer gpa.free(root);
    try tmp.dir.createDirPath(io, "project/below");
    try tmp.dir.createDirPath(io, "home/.quickpack/global");
    try tmp.dir.createDirPath(io, "lock_only");
    try tmp.dir.createDirPath(io, "link");
    try tmp.dir.writeFile(io, .{ .sub_path = "project/quickpack.yaml", .data = "package:\n  name: app\n" });
    try tmp.dir.writeFile(io, .{ .sub_path = "lock_only/quickpack.lock", .data = "version: 5\n" });
    try tmp.dir.symLink(io, "../project/quickpack.yaml", "link/quickpack.yaml", .{});
    const home = try std.fmt.allocPrint(gpa, "{s}/home", .{root});
    defer gpa.free(home);
    const user = try std.fmt.allocPrint(gpa, "{s}/.quickpack/global", .{home});
    defer gpa.free(user);

    // The home folder with qpk's own `.quickpack`, a lock alone, and a folder in a project.
    for ([_][]const u8{ "home", "lock_only", "project/below" }) |name| {
        const dir = try std.fmt.allocPrint(gpa, "{s}/{s}", .{ root, name });
        defer gpa.free(dir);
        var found = try projectFolder(gpa, .{ .home = home }, dir);
        defer found.deinit(gpa);
        try std.testing.expectEqualStrings(user, found.user.?);
        var none = try projectFolder(gpa, .{}, dir);
        defer none.deinit(gpa);
        try std.testing.expectEqual(@as(?[]u8, null), none.user);
        for ([_][]const u8{ "/a/../b", "relative/home" }) |bad|
            try std.testing.expectError(error.InvalidHome, projectFolder(gpa, .{ .quickpack_home = bad, .home = home }, dir));
    }
    const project = try std.fmt.allocPrint(gpa, "{s}/project", .{root});
    defer gpa.free(project);
    // In a project, the home does not matter.
    try std.testing.expect(try projectFolder(gpa, .{ .quickpack_home = "relative/home" }, project) == .here);
    const link = try std.fmt.allocPrint(gpa, "{s}/link", .{root});
    defer gpa.free(link);
    try std.testing.expectError(error.IsSymlink, projectFolder(gpa, .{ .home = home }, link));

    const runs = try qsgate.run(struct {
        fn body(a: Allocator, home_path: []const u8, project_path: []const u8) !void {
            try std.testing.expect(try hasManifest(a, project_path));
            var found = try projectFolder(a, .{ .home = home_path }, home_path);
            defer found.deinit(a);
            try std.testing.expect(found.user != null);
        }
    }.body, .{ home, project });
    try std.testing.expect(runs >= 2);
}

test "home: a missing folder in the root folder is not looked up in the current folder (#2036)" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    // The current folder has a `.zig-cache`, the root folder has none.
    const here = (try statFolder(a, ".zig-cache")).?;
    try std.testing.expect(try statFolder(a, "/.zig-cache") == null);
    try std.testing.expect(!try homeIsIn(a, .{ .quickpack_home = "/.zig-cache" }, .{ .existing = here }));
    try std.testing.expect(!try homeIsIn(a, .{ .quickpack_home = "/.zig-cache/sub" }, .{ .existing = here }));
}

test "error-path: quickpackHomeOptional, quickpackHome, commandBinDirOptional, commandBinDir, qpkConfigDirOptional, qpkConfigDir" {
    const a = std.testing.allocator;
    {
        const p = try quickpackHome(a, .{ .quickpack_home = "/tmp/qp", .home = "/tmp/h" });
        defer a.free(p);
        try std.testing.expectEqualStrings("/tmp/qp", p);
    }
    {
        const p = try quickpackHome(a, .{ .quickpack_home = null, .home = "/tmp/h" });
        defer a.free(p);
        try std.testing.expectEqualStrings("/tmp/h/.quickpack", p);
    }
    {
        const b = try commandBinDir(a, .{ .install_dir = "/opt/qpk-bin/", .home = "/tmp/h" });
        defer a.free(b);
        try std.testing.expectEqualStrings("/opt/qpk-bin", b);
    }
    {
        const b = try commandBinDir(a, .{ .home = "/tmp/h" });
        defer a.free(b);
        try std.testing.expectEqualStrings("/tmp/h/.local/bin", b);
    }
    try std.testing.expect(!shouldSkipPathModify(.{}, false));
    try std.testing.expect(shouldSkipPathModify(.{}, true));
    try std.testing.expect(shouldSkipPathModify(.{ .no_modify_path = "1" }, false));
    try std.testing.expect(!shouldSkipPathModify(.{ .no_modify_path = "0" }, false));
    try std.testing.expect(!shouldSkipPathModify(.{ .no_modify_path = "false" }, false));
    try std.testing.expectEqual(@as(?[]u8, null), try quickpackHomeOptional(a, .{}));
    try std.testing.expectError(error.HomeNotSet, quickpackHome(a, .{}));
    try std.testing.expectEqual(@as(?[]u8, null), try commandBinDirOptional(a, .{}));
    try std.testing.expectError(error.HomeNotSet, commandBinDir(a, .{}));
    {
        const c = try qpkConfigDir(a, .{ .xdg_config_home = "/tmp/xdg/", .home = "/tmp/h" });
        defer a.free(c);
        try std.testing.expectEqualStrings("/tmp/xdg/qpk", c);
    }
    {
        const c = try qpkConfigDir(a, .{ .xdg_config_home = "relative/xdg", .home = "/tmp/h/" });
        defer a.free(c);
        try std.testing.expectEqualStrings("/tmp/h/.config/qpk", c);
    }
    try std.testing.expectEqual(@as(?[]u8, null), try qpkConfigDirOptional(a, .{}));
    try std.testing.expectError(error.HomeNotSet, qpkConfigDir(a, .{}));

    const runs = try qsgate.run(struct {
        fn body(alloc: Allocator) !void {
            if (try quickpackHomeOptional(alloc, .{ .quickpack_home = "/tmp/qp" })) |p| alloc.free(p);
            const p2 = try quickpackHome(alloc, .{ .home = "/tmp/h" });
            alloc.free(p2);
            if (try commandBinDirOptional(alloc, .{ .install_dir = "/tmp/bin" })) |b| alloc.free(b);
            const b2 = try commandBinDir(alloc, .{ .home = "/tmp/h" });
            alloc.free(b2);
            if (try qpkConfigDirOptional(alloc, .{ .xdg_config_home = "/tmp/xdg" })) |c| alloc.free(c);
            const c2 = try qpkConfigDir(alloc, .{ .home = "/tmp/h" });
            alloc.free(c2);
        }
    }.body, .{});
    try std.testing.expect(runs >= 4);
}
