// SPDX-License-Identifier: Apache-2.0
//! Names the programs that still use a package after a command replaced or removed it (#2386).
//!
//! The installed store is swapped as a whole, at the same path. A program that started before keeps what it
//! has loaded, and takes everything that it opens later from the new version.
const std = @import("std");
const fsopen = @import("fsopen");
const lock_reader = @import("lock_reader.zig");
const manifest = @import("manifest.zig");
const process_scope = @import("process_scope.zig");
const receipt_mod = @import("receipt.zig");
const running = @import("running.zig");
const store = @import("store.zig");

const Allocator = std.mem.Allocator;

/// The store that takes the place of the installed one.
pub const Next = struct {
    root: []const u8,
    /// Null for a lock without sections.
    section_key: ?[]const u8,
    entries: []const manifest.LockEntry,
};

const Package = struct {
    folder: []const u8,
    /// Its name, with its version if that is known.
    text: []const u8,
    is_gone: bool,
};

pub const Users = struct {
    packages: []const Package = &.{},
    found: running.Found = .{},

    /// Call this after the installed store was replaced.
    pub fn print(self: *const Users) void {
        for (self.found.programs) |*program| {
            if (!program.stillRuns()) continue;
            const package = &self.packages[program.folder];
            std.debug.print("qpk: {f} (process {d}) still runs {s}{s}\n", .{
                manifest.ScreenText{ .text = program.name },
                program.pid,
                package.text,
                if (package.is_gone)
                    ", which is removed now. Stop it, or restart it if it has another copy."
                else if (program.sign == .path)
                    ". Restart it: until then it can mix files of both versions."
                else
                    ". Restart it to use the new version.",
            });
        }
        if (!self.found.complete) std.debug.print("qpk: note: could not check all running programs; restart those that use a changed package\n", .{});
    }
};

/// Finds who uses a package of the installed store that `next` changes or lacks. Call this right before the
/// swap: later, nobody can tell them from users of the new version. Null for `next`: all packages go.
/// Only a lack of memory is an error, because the command does not depend on this. `a` is an arena.
pub fn findUsers(a: Allocator, io: std.Io, next: ?Next) Allocator.Error!Users {
    const packages = changed(a, next) catch |err| return if (err == error.OutOfMemory) error.OutOfMemory else .{ .found = .{ .complete = false } };
    if (packages.len == 0) return .{};
    const folders = try a.alloc([]const u8, packages.len);
    for (packages, folders) |*package, *folder| folder.* = package.folder;
    const pids = running.others(a) catch |err| return if (err == error.OutOfMemory) error.OutOfMemory else .{ .found = .{ .complete = false } };
    return .{ .packages = packages, .found = try running.look(a, io, pids, folders, running.LIMIT_MS) };
}

/// The installed packages that `next` changes or lacks, and those that need one of them.
fn changed(a: Allocator, next: ?Next) ![]const Package {
    var opened = try store.Store.openOptional(a, ".", .live);
    defer opened.deinit(a);
    const installed = switch (opened) {
        .ok => |*s| s,
        .missing => return &.{},
        .wrong_type, .unreadable => return error.IoFailed,
    };
    const read = try lock_reader.read(a, installed.fd, store.LOCK_NAME, store.STORE_LOCK_DISPLAY_PATH, .{
        .command = "",
        .invocation = process_scope.invocation(),
        .missing = .empty,
        .legacy_v1 = .allow,
        .v4 = .allow,
        .earlier_v4 = .rewrite,
    });
    const entries: []const manifest.LockEntry = blk: {
        if (read.lock.isLegacy()) break :blk read.lock.entries.items;
        const sections = read.lock.sections.items;
        if (sections.len == 1) break :blk sections[0].entries.items;
        // The lock also has the sections of other targets, whose packages are not in this store. If this
        // command changes the target, nobody knows which section it was. Before the first install there is none.
        if (next) |n| if (read.lock.findSection(n.section_key orelse "")) |sec| break :blk sec.entries.items;
        var all: std.ArrayListUnmanaged(manifest.LockEntry) = .empty;
        for (sections) |*sec| try all.appendSlice(a, sec.entries.items);
        break :blk all.items;
    };
    if (entries.len == 0) return &.{};

    const is_changed = try a.alloc(bool, entries.len);
    const is_gone = try a.alloc(bool, entries.len);
    @memset(is_changed, true);
    @memset(is_gone, true);
    if (next) |n| {
        const old_receipt = try receipt_mod.Receipt.readOptionalFromStoreFd(a, installed.fd);
        var folder = try fsopen.openDir(a, fsopen.CWD, n.root, .{ .source = .project, .max_bytes = 0 });
        defer folder.close();
        const new_receipt = try receipt_mod.Receipt.readOptionalFromStoreFd(a, folder.fd);
        for (entries, is_changed, is_gone) |*old, *differs, *gone| {
            const new = for (n.entries) |*e| {
                if (e.kind == old.kind and std.mem.eql(u8, e.name, old.name)) break e;
            } else continue;
            gone.* = false;
            differs.* = !std.mem.eql(u8, old.sha256, new.sha256) or
                !std.meta.eql(builtFiles(&old_receipt, old), builtFiles(&new_receipt, new));
        }
        var again = true;
        while (again) {
            again = false;
            for (entries, is_changed) |*needed, needed_changed| {
                if (!needed_changed) continue;
                for (entries, is_changed) |*user, *differs| {
                    if (differs.* or !needed.hasRequester(user.name)) continue;
                    differs.* = true;
                    again = true;
                }
            }
        }
    }

    const top = try fsopen.canonicalPath(a, ".");
    var packages: std.ArrayListUnmanaged(Package) = .empty;
    for (entries, is_changed, is_gone) |*entry, differs, gone| {
        if (!differs) continue;
        const name = manifest.packageBaseName(entry.name);
        try packages.append(a, .{
            .folder = try std.fmt.allocPrint(a, "{s}/{s}", .{ top, try store.lockInstallPath(a, entry.kind, entry.name) }),
            .text = if (try entry.displayVersionAlloc(a, installed)) |version| try std.fmt.allocPrint(a, "{s} {s}", .{ name, version }) else name,
            .is_gone = gone,
        });
    }
    return packages.items;
}

/// The digest of the files that a build on this computer made, which the lock does not have.
fn builtFiles(receipt: *const receipt_mod.Receipt, entry: *const manifest.LockEntry) ?[64]u8 {
    return (receipt.find(entry.kind, entry.name) orelse return null).built_tree_sha256;
}

test "error-path: changed, findUsers" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const old_cwd = try std.process.currentPathAlloc(io, gpa);
    defer gpa.free(old_cwd);
    const project = try std.fmt.allocPrintSentinel(gpa, ".zig-cache/tmp/{s}", .{&tmp.sub_path}, 0);
    defer gpa.free(project);
    try std.testing.expectEqual(@as(c_int, 0), std.c.chdir(project.ptr));
    defer _ = std.c.chdir(old_cwd.ptr);

    // `app` needs `base`, and nothing needs `other`.
    const text = comptime blk: {
        const head = "version: 5\nsections:\n  cpu/linux/x86_64:\n    backend: cpu\n    os: linux\n    arch: x86_64\n    build_mode: no-build\n    resolution: null\n    packages:\n";
        var out: []const u8 = head;
        for ([_][3][]const u8{ .{ "app", "1", "root:demo" }, .{ "base", "2", "app" }, .{ "other", "3", "root:demo" } }) |p| {
            const digest: [64]u8 = @splat(p[1][0]);
            out = out ++ "      " ++ p[0] ++ ":\n        kind: libs\n        source: path\n        resolved: path:" ++ p[0] ++
                "\n        base_identity_sha256: \"qpk-base-inputs-v1:" ++ digest ++ "\"\n        install_path: .quickpack/libs/" ++ p[0] ++
                "\n        prepared_sha256: \"" ++ manifest.TREE_DIGEST_PREFIX ++ digest ++ "\"\n        edges:\n          - from: \"" ++ p[2] ++ "\"\n            want: head\n";
        }
        break :blk out;
    };
    try tmp.dir.createDirPath(io, ".quickpack");
    try tmp.dir.createDirPath(io, "next");
    try tmp.dir.writeFile(io, .{ .sub_path = store.STORE_LOCK_DISPLAY_PATH, .data = text });

    const runs = try @import("qsgate").run(struct {
        fn expect(a: Allocator, next: ?Next, want: []const u8) !void {
            var got: std.ArrayListUnmanaged(u8) = .empty;
            for (try changed(a, next)) |p| {
                try std.testing.expect(std.fs.path.isAbsolutePosix(p.folder));
                try std.testing.expect(std.mem.endsWith(u8, p.folder, try std.fmt.allocPrint(a, "/.quickpack/libs/{s}", .{p.text})));
                try got.appendSlice(a, try std.fmt.allocPrint(a, "{s}{s} ", .{ p.text, if (p.is_gone) "(gone)" else "" }));
            }
            try std.testing.expectEqualStrings(want, got.items);
        }

        fn body(gate: Allocator, h: std.Io) !void {
            var arena = std.heap.ArenaAllocator.init(gate);
            defer arena.deinit();
            const a = arena.allocator();
            var fd = try fsopen.openDir(a, fsopen.CWD, ".", .{ .source = .typed, .max_bytes = 0 });
            defer fd.close();
            const read = try lock_reader.read(a, fd.fd, store.STORE_LOCK_DISPLAY_PATH, "", .{ .command = "", .invocation = process_scope.invocation(), .missing = .empty, .legacy_v1 = .refuse });
            const sec = &read.lock.sections.items[0];
            const entries = sec.entries.items;
            try std.testing.expectEqual(@as(usize, 3), entries.len);

            var next: Next = .{ .root = "next", .section_key = sec.key, .entries = entries };
            try expect(a, next, "");
            const same = try findUsers(a, h, next);
            try std.testing.expect(same.found.complete and same.found.programs.len == 0);

            const other = try a.dupe(manifest.LockEntry, entries);
            next.entries = other;
            for (other) |*e| if (std.mem.eql(u8, e.name, "base")) {
                e.sha256 = try a.dupe(u8, "another");
            };
            try expect(a, next, "app base ");
            other[other.len - 1].name = try a.dupe(u8, "new");
            try expect(a, next, "app base other(gone) ");
            try expect(a, null, "app(gone) base(gone) other(gone) ");
        }
    }.body, .{io});
    try std.testing.expect(runs >= 2);

    {
        var arena = std.heap.ArenaAllocator.init(gpa);
        defer arena.deinit();
        // Two targets in the lock, and the command changes to a third one: every package goes.
        var other: []const u8 = text[std.mem.indexOf(u8, text, "  cpu/").?..];
        for ([_][2][]const u8{ .{ "cpu/linux/x86_64", "cpu/macos/arm64" }, .{ "os: linux", "os: macos" }, .{ "arch: x86_64", "arch: arm64" } }) |r| {
            other = try std.mem.replaceOwned(u8, arena.allocator(), other, r[0], r[1]);
        }
        try tmp.dir.writeFile(io, .{ .sub_path = store.STORE_LOCK_DISPLAY_PATH, .data = try std.mem.concat(arena.allocator(), u8, &.{ text, other }) });
        const all = try changed(arena.allocator(), .{ .root = "next", .section_key = "metal/macos/arm64", .entries = &.{} });
        try std.testing.expectEqual(@as(usize, 6), all.len);

        try tmp.dir.deleteFile(io, store.STORE_LOCK_DISPLAY_PATH);
        const first = try findUsers(arena.allocator(), io, .{ .root = "next", .section_key = "cpu/linux/x86_64", .entries = &.{} });
        try std.testing.expect(first.found.complete and first.packages.len == 0);
    }

    // A lock that nobody can read: the command goes on, and the user hears that the check is missing.
    try tmp.dir.writeFile(io, .{ .sub_path = store.STORE_LOCK_DISPLAY_PATH, .data = "version: 5\nsections: 7\n" });
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    try std.testing.expect(!(try findUsers(arena.allocator(), io, null)).found.complete);
}
