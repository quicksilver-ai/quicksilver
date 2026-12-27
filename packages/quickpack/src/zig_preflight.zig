// SPDX-License-Identifier: Apache-2.0
//! Single owner of pre-download Zig toolchain version validation.
//!
//! Reads the required Zig version directly from `qpk_build_opts.required_zig_version`
//! (derived at build time from `packages/quickpack/build.zig.zon`, never duplicated).
//! Checks `PATH` first and falls back to the user command bin directory (`~/.local/bin`
//! / `QPK_INSTALL_DIR`) so Homebrew `qpk` users who unpacked Zig into `~/.local/bin`
//! work in a fresh shell before `~/.local/bin` is on `PATH`.

const std = @import("std");
const builtin = @import("builtin");
const fsopen = @import("fsopen");
const qpk_build_opts = @import("qpk_build_opts");
const qsgate = @import("qsgate");
const tools = @import("tools.zig");

const Allocator = std.mem.Allocator;

pub const PINNED_ZIG: []const u8 = qpk_build_opts.required_zig_version;

pub const Error = error{
    ZigToolchainMissing,
    ZigVersionMismatch,
    OutOfMemory,
};

pub const FoundLocation = enum {
    on_path,
    in_fallback_bin_dir,
};

pub fn commandUsesZig(cmd: []const u8) bool {
    const trimmed = std.mem.trim(u8, cmd, " \t\r\n");
    if (std.mem.eql(u8, trimmed, "zig")) return true;
    if (std.mem.startsWith(u8, trimmed, "zig ")) return true;
    if (std.mem.indexOf(u8, trimmed, " zig ") != null) return true;
    if (std.mem.indexOf(u8, trimmed, "&& zig ") != null) return true;
    if (std.mem.indexOf(u8, trimmed, "; zig ") != null) return true;
    return false;
}

pub fn printInstallHint(found_opt: ?[]const u8) void {
    if (found_opt) |found| {
        std.debug.print(
            "qpk: Zig {s} is required to build this package, but found Zig '{s}'\n",
            .{ PINNED_ZIG, found },
        );
    } else {
        std.debug.print(
            "qpk: Zig {s} is required to build this package, but `zig` was not found on PATH\n",
            .{PINNED_ZIG},
        );
    }
    const archive_platform = switch (builtin.os.tag) {
        .macos => "aarch64-macos",
        .linux => if (builtin.cpu.arch == .aarch64) "aarch64-linux" else "x86_64-linux",
        else => "aarch64-macos",
    };
    std.debug.print(
        \\Install Zig {s} before re-running:
        \\  curl -fsSLO "https://ziglang.org/download/{s}/zig-{s}-{s}.tar.xz"
        \\  tar -xf "zig-{s}-{s}.tar.xz"
        \\  export PATH="$PWD/zig-{s}-{s}:$PATH"
        \\  zig version   # must print {s}
        \\Or via Homebrew only if it provides {s}: brew install zig && zig version
        \\
    , .{
        PINNED_ZIG,
        PINNED_ZIG,
        archive_platform,
        PINNED_ZIG,
        archive_platform,
        PINNED_ZIG,
        archive_platform,
        PINNED_ZIG,
        PINNED_ZIG,
        PINNED_ZIG,
    });
}

fn dirHasExecutableZig(allocator: Allocator, dir: []const u8) Allocator.Error!bool {
    const trimmed = std.mem.trimEnd(u8, dir, "/");
    if (trimmed.len == 0) return false;
    const candidate = try std.fmt.allocPrint(allocator, "{s}/zig", .{trimmed});
    defer allocator.free(candidate);
    return fsopen.isExecutableFile(allocator, candidate);
}

fn pathHasExecutableZig(allocator: Allocator, path_env: []const u8) Allocator.Error!bool {
    var it = std.mem.splitScalar(u8, path_env, ':');
    while (it.next()) |dir| {
        if (try dirHasExecutableZig(allocator, dir)) return true;
    }
    return false;
}

fn checkZigVersionWithEnv(allocator: Allocator, io: std.Io, tool_env: tools.EnvLookup) Error!void {
    var res = tools.run(allocator, io, .zig_version, .{
        .env_lookup = tool_env,
    }) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        else => {
            printInstallHint(null);
            return error.ZigToolchainMissing;
        },
    };
    defer res.deinit(allocator);
    const found = std.mem.trim(u8, res.stdout, " \t\r\n");
    if (!std.mem.eql(u8, found, PINNED_ZIG)) {
        printInstallHint(if (found.len > 0) found else "(empty)");
        return error.ZigVersionMismatch;
    }
}

pub fn fallbackBinDirHasZig(
    allocator: Allocator,
    base_path: []const u8,
    fallback_bin_dir: ?[]const u8,
) Allocator.Error!bool {
    if (try pathHasExecutableZig(allocator, base_path)) return false;
    const fb = fallback_bin_dir orelse return false;
    if (fb.len == 0 or !std.fs.path.isAbsolute(fb)) return false;
    return dirHasExecutableZig(allocator, fb);
}

/// The `PATH` of a build if `zig` is only in `fallback_bin_dir`, else null. The path is part of each
/// build key, so every command that computes a key must take it from here.
pub fn buildPathWithFallback(
    allocator: Allocator,
    base_path: []const u8,
    fallback_bin_dir: ?[]const u8,
) Allocator.Error!?[]u8 {
    if (!try fallbackBinDirHasZig(allocator, base_path, fallback_bin_dir)) return null;
    return try std.fmt.allocPrint(allocator, "{s}:{s}", .{ fallback_bin_dir.?, base_path });
}

/// Checks `zig version` via `tools.zig` on `PATH`, falling back to `fallback_bin_dir`
/// (`$HOME/.local/bin` / `QPK_INSTALL_DIR`) when `zig` is not yet on `PATH`.
/// Fails closed BEFORE any download or build when `zig` is missing or has the wrong version.
pub fn ensurePinnedZig(
    allocator: Allocator,
    io: std.Io,
    tool_env: tools.EnvLookup,
    fallback_bin_dir: ?[]const u8,
) Error!FoundLocation {
    const search_path = tool_env.path_override orelse tool_env.get("PATH") orelse "/usr/bin:/bin";
    if (try pathHasExecutableZig(allocator, search_path)) {
        try checkZigVersionWithEnv(allocator, io, tool_env);
        return .on_path;
    }
    if (fallback_bin_dir) |fb| {
        if (fb.len > 0 and std.fs.path.isAbsolute(fb) and try dirHasExecutableZig(allocator, fb)) {
            var fb_env = tool_env;
            fb_env.path_override = fb;
            try checkZigVersionWithEnv(allocator, io, fb_env);
            return .in_fallback_bin_dir;
        }
    }
    printInstallHint(null);
    return error.ZigToolchainMissing;
}

test "error-path: ensurePinnedZig, checkZigVersionWithEnv, dirHasExecutableZig, pathHasExecutableZig, fallbackBinDirHasZig, buildPathWithFallback" {
    const a = std.testing.allocator;
    const io = std.testing.io;

    try std.testing.expect(commandUsesZig("zig build -Doptimize=ReleaseFast"));
    try std.testing.expect(commandUsesZig("mkdir -p out && zig build"));
    try std.testing.expect(!commandUsesZig("make -j4"));

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root_abs = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(root_abs);

    // 1. Missing zig -> ZigToolchainMissing
    const empty_bin = try std.fmt.allocPrint(a, "{s}/empty", .{root_abs});
    defer a.free(empty_bin);
    try tmp.dir.createDirPath(io, "empty");
    try std.testing.expectError(error.ZigToolchainMissing, ensurePinnedZig(a, io, .{ .path_override = empty_bin }, empty_bin));

    // 2. Wrong zig version -> ZigVersionMismatch
    try tmp.dir.createDirPath(io, "wrong");
    try tmp.dir.writeFile(io, .{ .sub_path = "wrong/zig", .data = "#!/bin/sh\necho 0.14.0\n" });
    const wrong_zig_z = try std.fmt.allocPrintSentinel(a, "{s}/wrong/zig", .{root_abs}, 0);
    defer a.free(wrong_zig_z);
    _ = std.c.chmod(wrong_zig_z.ptr, 0o755);
    const wrong_dir = try std.fmt.allocPrint(a, "{s}/wrong", .{root_abs});
    defer a.free(wrong_dir);
    try std.testing.expectError(error.ZigVersionMismatch, ensurePinnedZig(a, io, .{ .path_override = wrong_dir }, null));

    // 3. Matching zig in fallback_bin_dir when absent from PATH -> in_fallback_bin_dir
    try tmp.dir.createDirPath(io, "good");
    const good_script = try std.fmt.allocPrint(a, "#!/bin/sh\necho {s}\n", .{PINNED_ZIG});
    defer a.free(good_script);
    try tmp.dir.writeFile(io, .{ .sub_path = "good/zig", .data = good_script });
    const good_zig_z = try std.fmt.allocPrintSentinel(a, "{s}/good/zig", .{root_abs}, 0);
    defer a.free(good_zig_z);
    _ = std.c.chmod(good_zig_z.ptr, 0o755);
    const good_dir = try std.fmt.allocPrint(a, "{s}/good", .{root_abs});
    defer a.free(good_dir);
    try std.testing.expectEqual(
        FoundLocation.in_fallback_bin_dir,
        try ensurePinnedZig(a, io, .{ .path_override = empty_bin }, good_dir),
    );

    try std.testing.expect(try buildPathWithFallback(a, good_dir, good_dir) == null);

    // 4. Matching zig version on PATH -> on_path (+ qsgate.run OOM coverage)
    const runs = try qsgate.run(struct {
        fn body(alloc: Allocator, io_arg: std.Io, path_dir: []const u8) !void {
            _ = try dirHasExecutableZig(alloc, path_dir);
            _ = try pathHasExecutableZig(alloc, path_dir);
            _ = try fallbackBinDirHasZig(alloc, path_dir, path_dir);
            const build_path = try buildPathWithFallback(alloc, "/nonexistent-bin", path_dir) orelse return error.OutOfMemory;
            defer alloc.free(build_path);
            try std.testing.expect(std.mem.startsWith(u8, build_path, path_dir) and std.mem.endsWith(u8, build_path, ":/nonexistent-bin"));
            try checkZigVersionWithEnv(alloc, io_arg, .{ .path_override = path_dir });
            const loc = try ensurePinnedZig(alloc, io_arg, .{ .path_override = path_dir }, null);
            try std.testing.expectEqual(FoundLocation.on_path, loc);
        }
    }.body, .{ io, good_dir });
    try std.testing.expect(runs >= 1);
}
