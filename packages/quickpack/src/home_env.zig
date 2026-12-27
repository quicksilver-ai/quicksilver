// SPDX-License-Identifier: Apache-2.0
//! Single owner of Quickpack home (`QUICKPACK_HOME` or `$HOME/.quickpack`) and
//! user command bin directory (`QPK_INSTALL_DIR` or `$HOME/.local/bin`) resolution.

const std = @import("std");
const fsopen = @import("fsopen");
const qsgate = @import("qsgate");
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
pub fn quickpackHomeOptional(allocator: Allocator, env: HomeEnv) Allocator.Error!?[]u8 {
    if (env.quickpack_home) |h| {
        if (h.len > 0) return try allocator.dupe(u8, h);
    }
    const home = env.home orelse return null;
    if (home.len == 0) return null;
    return try store.storeRootPath(allocator, home);
}

pub fn quickpackHome(allocator: Allocator, env: HomeEnv) error{ HomeNotSet, OutOfMemory }![]u8 {
    return (try quickpackHomeOptional(allocator, env)) orelse return error.HomeNotSet;
}

/// `path` without links. The part that does not exist yet stays as it is.
fn realPathOfMaybeNew(a: Allocator, path: []const u8) Allocator.Error![]const u8 {
    const whole = std.mem.trimEnd(u8, path, "/");
    var head = whole;
    while (head.len > 0) : (head = std.fs.path.dirname(head) orelse "") {
        const real = (try fsopen.canonicalPathBestEffort(a, head)) orelse continue;
        return std.fmt.allocPrint(a, "{s}{s}", .{ std.mem.trimEnd(u8, real, "/"), whole[head.len..] });
    }
    return whole;
}

/// Every command that changes a project replaces or removes `.quickpack` of the current folder. This
/// refuses the folder if its `.quickpack` is the qpk home or holds it: the shared store, the user's
/// packages and the approvals would be lost (#1992). It compares the folders, so a link does not help.
pub fn refuseQpkHomeAsProject(allocator: Allocator, env: HomeEnv) !void {
    var arena = std.heap.ArenaAllocator.init(allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const home = (try quickpackHomeOptional(a, env)) orelse return;
    if (!std.fs.path.isAbsolute(home)) return;

    const policy: fsopen.Policy = .{ .source = .typed, .max_bytes = 0 };
    const cwd = (try fsopen.canonicalPathBestEffort(a, ".")) orelse return error.IoFailed;
    const live = try store.storeRootPath(a, cwd);
    const live_st = try fsopen.statAnyOptional(a, fsopen.CWD, live, policy);

    var at: ?[]const u8 = try realPathOfMaybeNew(a, home);
    while (at) |dir| : (at = std.fs.path.dirname(dir)) {
        if (dir.len <= 1) break;
        const same = std.mem.eql(u8, dir, live) or blk: {
            const want = live_st orelse break :blk false;
            const st = (try fsopen.statAnyOptional(a, fsopen.CWD, dir, policy)) orelse break :blk false;
            break :blk st.dev == want.dev and st.ino == want.ino;
        };
        if (!same) continue;
        std.debug.print(
            "qpk: '{s}' is the folder of qpk itself, or holds it (QUICKPACK_HOME is '{s}'), so this folder cannot be a project; go to your project's folder\n",
            .{ live, home },
        );
        return error.QpkHomeInProject;
    }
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

test "error-path: realPathOfMaybeNew, refuseQpkHomeAsProject" {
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
    const runs = try qsgate.run(struct {
        fn body(gate: Allocator, home: []const u8) !void {
            var arena = std.heap.ArenaAllocator.init(gate);
            defer arena.deinit();
            const real = try realPathOfMaybeNew(arena.allocator(), home);
            try std.testing.expectEqualStrings(std.mem.trimEnd(u8, home, "/"), real);
            try refuseQpkHomeAsProject(gate, .{ .quickpack_home = home });
        }
    }.body, .{outside});
    try std.testing.expect(runs >= 2);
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
