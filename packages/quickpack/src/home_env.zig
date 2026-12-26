// SPDX-License-Identifier: Apache-2.0
//! Single owner of Quickpack home (`QUICKPACK_HOME` or `$HOME/.quickpack`) and
//! user command bin directory (`QPK_INSTALL_DIR` or `$HOME/.local/bin`) resolution.

const std = @import("std");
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
