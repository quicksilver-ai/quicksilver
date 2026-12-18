// SPDX-License-Identifier: Apache-2.0
//! Fail-closed directory walker for `src/zigcheck/`.
//!
//! Starts at `root_dir` and skips only `.git`, `zig-out`, `.zig-cache`, and `.quickpack`.
//! - Symlinked directories and symlinked `*.zig` files emit `ZC-SYMLINK` (other symlinks ignored).
//! - Unreadable directories/files or non-regular `*.zig` entries (e.g. FIFOs) emit `ZC-READ`.
//! - Files over 16 MiB, with NUL bytes, or with invalid UTF-8 emit `ZC-BYTES`.

const std = @import("std");
const root = @import("root.zig");

pub const MAX_FILE_BYTES: usize = 16 * 1024 * 1024;

pub const SKIP_DIRS = [_][]const u8{
    ".git",
    "zig-out",
    ".zig-cache",
    ".quickpack",
};

pub const WalkedFile = struct {
    rel_path: []u8,
    bytes: []u8,

    pub fn deinit(self: *WalkedFile, allocator: std.mem.Allocator) void {
        allocator.free(self.rel_path);
        allocator.free(self.bytes);
    }
};

fn isSkippedDir(name: []const u8) bool {
    for (SKIP_DIRS) |skip| {
        if (std.mem.eql(u8, name, skip)) return true;
    }
    return false;
}

fn isZigFilename(name: []const u8) bool {
    return std.mem.endsWith(u8, name, ".zig");
}

fn lessThanWalkedFile(_: void, a: WalkedFile, b: WalkedFile) bool {
    return std.mem.order(u8, a.rel_path, b.rel_path) == .lt;
}

fn walkDir(
    allocator: std.mem.Allocator,
    io: std.Io,
    root_dir: []const u8,
    rel_prefix: []const u8,
    out: *std.ArrayListUnmanaged(WalkedFile),
    report: *root.Report,
) !void {
    const fs_dir = if (rel_prefix.len == 0)
        try allocator.dupe(u8, root_dir)
    else
        try std.fmt.allocPrint(allocator, "{s}/{s}", .{ root_dir, rel_prefix });
    defer allocator.free(fs_dir);

    var dir = std.Io.Dir.cwd().openDir(io, fs_dir, .{ .iterate = true }) catch |err| {
        const msg = try std.fmt.allocPrint(allocator, "cannot open directory: {s}", .{@errorName(err)});
        defer allocator.free(msg);
        try report.addFinding(allocator, if (rel_prefix.len == 0) "." else rel_prefix, 1, 1, "ZC-READ", msg, "");
        return;
    };
    defer dir.close(io);

    var it = dir.iterate();
    while (true) {
        const opt_entry = it.next(io) catch |err| {
            const msg = try std.fmt.allocPrint(allocator, "cannot iterate directory: {s}", .{@errorName(err)});
            defer allocator.free(msg);
            try report.addFinding(allocator, if (rel_prefix.len == 0) "." else rel_prefix, 1, 1, "ZC-READ", msg, "");
            return;
        };
        const entry = opt_entry orelse break;

        if (entry.kind == .directory and isSkippedDir(entry.name)) continue;

        const child_rel = if (rel_prefix.len == 0)
            try allocator.dupe(u8, entry.name)
        else
            try std.fmt.allocPrint(allocator, "{s}/{s}", .{ rel_prefix, entry.name });
        defer allocator.free(child_rel);

        const child_fs = try std.fmt.allocPrint(allocator, "{s}/{s}", .{ root_dir, child_rel });
        defer allocator.free(child_fs);

        switch (entry.kind) {
            .directory => {
                try walkDir(allocator, io, root_dir, child_rel, out, report);
            },
            .sym_link => {
                if (isZigFilename(entry.name)) {
                    try report.addFinding(allocator, child_rel, 1, 1, "ZC-SYMLINK", "symlinked .zig file is forbidden", "");
                    continue;
                }
                // Check whether the symlink targets a directory (fail closed on loops/access errors too).
                if (std.Io.Dir.cwd().openDir(io, child_fs, .{})) |opened_dir| {
                    var d = opened_dir;
                    d.close(io);
                    try report.addFinding(allocator, child_rel, 1, 1, "ZC-SYMLINK", "symlinked directory is forbidden", "");
                } else |err| switch (err) {
                    error.NotDir, error.FileNotFound => {},
                    error.SymLinkLoop => {
                        try report.addFinding(allocator, child_rel, 1, 1, "ZC-SYMLINK", "symlink loop in walked tree", "");
                    },
                    else => {
                        const msg = try std.fmt.allocPrint(allocator, "cannot inspect symlink: {s}", .{@errorName(err)});
                        defer allocator.free(msg);
                        try report.addFinding(allocator, child_rel, 1, 1, "ZC-READ", msg, "");
                    },
                }
            },
            .file => {
                if (!isZigFilename(entry.name)) continue;
                const raw = std.Io.Dir.cwd().readFileAlloc(
                    io,
                    child_fs,
                    allocator,
                    .limited(MAX_FILE_BYTES),
                ) catch |err| switch (err) {
                    error.StreamTooLong => {
                        try report.addFinding(allocator, child_rel, 1, 1, "ZC-BYTES", "file exceeds 16 MiB limit", "");
                        continue;
                    },
                    else => {
                        const msg = try std.fmt.allocPrint(allocator, "cannot read file: {s}", .{@errorName(err)});
                        defer allocator.free(msg);
                        try report.addFinding(allocator, child_rel, 1, 1, "ZC-READ", msg, "");
                        continue;
                    },
                };
                errdefer allocator.free(raw);
                const rel_owned = try allocator.dupe(u8, child_rel);
                errdefer allocator.free(rel_owned);
                try out.append(allocator, .{ .rel_path = rel_owned, .bytes = raw });
            },
            else => {
                if (isZigFilename(entry.name)) {
                    const msg = try std.fmt.allocPrint(allocator, "non-regular .zig entry ({s}) is forbidden", .{@tagName(entry.kind)});
                    defer allocator.free(msg);
                    try report.addFinding(allocator, child_rel, 1, 1, "ZC-READ", msg, "");
                }
            },
        }
    }
}

/// Collects all regular `.zig` files under `root_dir` in deterministic sorted order, recording
/// `ZC-SYMLINK`, `ZC-READ`, and oversize `ZC-BYTES` findings in `report`.
pub fn collectZigFiles(
    allocator: std.mem.Allocator,
    io: std.Io,
    root_dir: []const u8,
    report: *root.Report,
) !std.ArrayListUnmanaged(WalkedFile) {
    var files: std.ArrayListUnmanaged(WalkedFile) = .empty;
    errdefer {
        for (files.items) |*f| f.deinit(allocator);
        files.deinit(allocator);
    }

    try walkDir(allocator, io, root_dir, "", &files, report);
    std.mem.sort(WalkedFile, files.items, {}, lessThanWalkedFile);
    return files;
}
