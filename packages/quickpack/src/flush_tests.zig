// SPDX-License-Identifier: Apache-2.0
//! The test of the rule that a store, or an entry of the shared store, is on the disk before a move makes it
//! reachable (`fsopen.flushAndMoveTreeAt`, #2314).

const std = @import("std");
const fsopen = @import("fsopen");
const activation = @import("activation.zig");
const fetcher = @import("fetcher.zig");
const home_env_mod = @import("home_env.zig");
const GlobalStore = @import("global_store.zig").GlobalStore;

const Allocator = std.mem.Allocator;
const Generation = activation.Generation;

test "quickpack.flush: a tree is on the disk before it is reachable, and a failed flush changes nothing" {
    const io = std.testing.io;

    // Watches flushes and moves: a tree that gets a name ending in `to` must be on the disk before.
    const Watch = struct {
        const Set = std.AutoHashMapUnmanaged(struct { dev: u64, ino: u64 }, void);

        /// Flushed, but on macOS the drive can still have it in its own cache.
        var flushed: Set = .empty;
        var on_disk: Set = .empty;
        var to: []const u8 = "";
        var moves: usize = 0;
        var missed: usize = 0;
        /// The flush of a file with this many bytes fails.
        var failing_size: ?u64 = null;

        fn start(name_end: []const u8) void {
            flushed.clearRetainingCapacity();
            on_disk.clearRetainingCapacity();
            to = name_end;
            moves = 0;
            missed = 0;
            failing_size = null;
            fsopen.test_flush_hook = onFlush;
            fsopen.test_move_hook = onMove;
        }

        fn stop() void {
            fsopen.test_flush_hook = null;
            fsopen.test_move_hook = null;
            for ([_]*Set{ &flushed, &on_disk }) |set| {
                set.deinit(std.testing.allocator);
                set.* = .empty;
            }
        }

        fn onFlush(fd: fsopen.Fd, reaches_drive: bool) fsopen.Error!void {
            const st = try fsopen.fstatFd(fd);
            if (failing_size) |size| if (st.kind == .file and st.size == size) return fsopen.Error.Io;
            try flushed.put(std.testing.allocator, .{ .dev = st.dev, .ino = st.ino }, {});
            if (!reaches_drive) return;
            var it = flushed.keyIterator();
            while (it.next()) |id| try on_disk.put(std.testing.allocator, id.*, {});
        }

        fn onMove(from_dir: fsopen.Fd, from: [:0]const u8, name: [:0]const u8) void {
            if (!std.mem.endsWith(u8, name, to)) return;
            moves += 1;
            check(from_dir, from) catch {
                missed += 1;
            };
        }

        fn check(dir_fd: fsopen.Fd, name: []const u8) !void {
            const st = try fsopen.statNoFollow(std.testing.allocator, dir_fd, name);
            if (st.kind != .file and st.kind != .directory) return;
            if (!on_disk.contains(.{ .dev = st.dev, .ino = st.ino })) missed += 1;
            if (st.kind != .directory) return;
            var dir = try fsopen.openDir(std.testing.allocator, dir_fd, name, .{ .source = .project, .max_bytes = 0 });
            defer dir.close();
            var it = try fsopen.iterate(std.testing.allocator, dir.fd);
            defer it.deinit();
            while (try it.next()) |ent| try check(dir.fd, ent.name);
        }
    };

    // A project with stores that nothing has flushed yet.
    const Project = struct {
        const Self = @This();

        tmp: std.testing.TmpDir,
        root: []const u8,
        dir: fsopen.Dir,
        verify_fn: activation.VerifyFn = verifyPasses,

        fn init(a: Allocator) !Self {
            var tmp = std.testing.tmpDir(.{});
            errdefer tmp.cleanup();
            const root = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}", .{&tmp.sub_path});
            try tmp.dir.createDirPath(std.testing.io, ".qpk-history");
            return .{ .tmp = tmp, .root = root, .dir = try fsopen.openDir(a, fsopen.CWD, root, .{ .source = .typed, .max_bytes = 0 }) };
        }

        fn deinit(self: *Self) void {
            self.dir.close();
            self.tmp.cleanup();
        }

        fn verifyPasses(_: Allocator, _: std.Io, _: []const u8, _: []const u8) anyerror!void {}

        fn verifyFails(_: Allocator, _: std.Io, _: []const u8, _: []const u8) anyerror!void {
            return error.HashMismatch;
        }

        fn config(self: *const Self) activation.JournalConfig {
            return .{
                .anchor_fd = self.dir.fd,
                .anchor_path = self.root,
                .history_rel = ".qpk-history",
                .live_rel = ".quickpack",
                .marker_name = ".marker",
                .external_target = "quickpack.lock",
                .verify_fn = self.verify_fn,
            };
        }

        /// `marker` is also the text of the lock.
        fn writeStore(self: *Self, a: Allocator, dir: []const u8, marker: []const u8, value: []const u8) !void {
            for ([_][]const u8{ "libs/x/deep/empty", "libs/y" }) |sub| {
                try self.tmp.dir.createDirPath(std.testing.io, try std.fs.path.join(a, &.{ dir, sub }));
            }
            for ([_][2][]const u8{ .{ ".marker", marker }, .{ "libs/x/a", value }, .{ "libs/x/deep/b", value } }) |file| {
                try self.tmp.dir.writeFile(std.testing.io, .{ .sub_path = try std.fs.path.join(a, &.{ dir, file[0] }), .data = file[1] });
            }
        }

        fn publish(self: *Self, a: Allocator, value: []const u8, keep_lock: bool, hooks: activation.PublishHooks) !Generation.PublishResult {
            const stage = try std.fmt.allocPrintSentinel(a, "{s}/.qpk-history/qpk-new/store", .{self.root}, 0);
            try self.writeStore(a, ".qpk-history/qpk-new/store", "the lock", value);
            try self.tmp.dir.symLink(std.testing.io, "a", ".qpk-history/qpk-new/store/libs/x/link", .{});
            var gen = try Generation.openWrite(a, std.testing.io, self.config());
            defer gen.deinit();
            return gen.publishWithHooks(stage, if (keep_lock) .{ .keep = "the lock" } else .{ .replace = .{ .bytes = "the lock" } }, hooks);
        }

        fn expectStore(self: *const Self, a: Allocator, value: []const u8) !void {
            const got = try fsopen.readAlloc(a, self.dir.fd, ".quickpack/libs/x/deep/b", .{ .source = .project, .max_bytes = 64 });
            try std.testing.expectEqualStrings(value, got);
        }

        fn expectJournal(self: *const Self, a: Allocator, there: bool) !void {
            for ([_][]const u8{ ".qpk-history/pending", ".qpk-history/journal" }) |file| {
                const st = try fsopen.statAnyOptional(a, self.dir.fd, file, .{ .source = .project, .max_bytes = 0 });
                try std.testing.expectEqual(there, st != null);
            }
        }

        fn crash() anyerror!void {
            return error.SimulatedCrash;
        }

        fn failCommit() anyerror!void {
            Watch.start(".quickpack");
            return error.SimulatedCrash;
        }

        fn firstInstall(self: *Self, a: Allocator) !void {
            const res = try self.publish(a, "new", false, .{});
            try std.testing.expectEqual(Generation.Outcome.committed, res.outcome);
            try self.expectStore(a, "new");
        }

        fn update(self: *Self, a: Allocator) !void {
            try self.writeStore(a, ".quickpack", "old lock", "old");
            try self.firstInstall(a);
        }

        fn rollback(self: *Self, a: Allocator) !void {
            try self.writeStore(a, ".quickpack", "old lock", "old");
            const res = try self.publish(a, "earlier", true, .{});
            try std.testing.expectEqual(Generation.Outcome.committed, res.outcome);
            try self.expectStore(a, "earlier");
        }

        fn crashAfterTheSwap(self: *Self, a: Allocator) !void {
            try self.writeStore(a, ".quickpack", "old lock", "old");
            const res = try self.publish(a, "new", false, .{ .on_crash_exchanged = crash });
            try std.testing.expectEqual(Generation.Outcome.recovery_required, res.outcome);
        }

        fn recoveryKeepsTheNewStore(self: *Self, a: Allocator) !void {
            try self.crashAfterTheSwap(a);
            _ = try Generation.recover(a, std.testing.io, self.config());
            try self.expectStore(a, "new");
            try self.expectJournal(a, false);
        }

        /// The new store is damaged, so the next command puts the earlier one back.
        fn crashWithADamagedStore(self: *Self, a: Allocator) !void {
            try self.crashAfterTheSwap(a);
            self.verify_fn = verifyFails;
            Watch.start(".quickpack");
        }

        fn recoveryPutsTheEarlierStoreBack(self: *Self, a: Allocator) !void {
            try self.crashWithADamagedStore(a);
            _ = try Generation.recover(a, std.testing.io, self.config());
            try self.expectStore(a, "old");
            try self.expectJournal(a, false);
        }

        fn undoOfAFailedCommit(self: *Self, a: Allocator) !void {
            try self.writeStore(a, ".quickpack", "old lock", "old");
            const res = try self.publish(a, "new", false, .{ .on_enospc_publish = failCommit });
            try std.testing.expectEqual(Generation.Outcome.not_started, res.outcome);
            try self.expectStore(a, "old");
        }

        fn sharedStore(self: *Self, a: Allocator, kind: enum { src, built, refresh }) !void {
            const key: *const [64]u8 = &@as([64]u8, @splat('c'));
            const home: home_env_mod.HomeEnv = .{ .quickpack_home = try self.tmp.dir.realPathFileAlloc(std.testing.io, ".", a) };
            try self.writeStore(a, "tree", "marker", "value");
            var tree = try fsopen.openDirBeneath(a, self.dir.fd, "tree");
            defer tree.close();
            const digest = try fetcher.hashTreeFd(a, tree.fd);
            {
                var gs = try GlobalStore.open(a, home, .shared);
                defer gs.close();
                Watch.start(try a.dupe(u8, if (kind == .src) &digest else key));
                if (kind == .src) try gs.publishSrc(&digest, tree.fd) else _ = try gs.publishBuilt(key, &digest, tree.fd);
            }
            if (kind != .refresh) return;
            Watch.start(try a.dupe(u8, key));
            try GlobalStore.tryRefreshBuiltOnRebuild(a, home, key, &digest, tree.fd);
        }

        fn sharedSource(self: *Self, a: Allocator) !void {
            try self.sharedStore(a, .src);
        }

        fn sharedBuild(self: *Self, a: Allocator) !void {
            try self.sharedStore(a, .built);
        }

        fn sharedBuildAgain(self: *Self, a: Allocator) !void {
            try self.sharedStore(a, .refresh);
        }
    };

    defer Watch.stop();
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();

    var wrong: usize = 0;
    for ([_]struct { name: []const u8, run: *const fn (*Project, Allocator) anyerror!void }{
        .{ .name = "first install", .run = Project.firstInstall },
        .{ .name = "update", .run = Project.update },
        .{ .name = "rollback", .run = Project.rollback },
        .{ .name = "recovery keeps the new store", .run = Project.recoveryKeepsTheNewStore },
        .{ .name = "recovery puts the earlier store back", .run = Project.recoveryPutsTheEarlierStoreBack },
        .{ .name = "undo of a failed commit", .run = Project.undoOfAFailedCommit },
        .{ .name = "shared store: source", .run = Project.sharedSource },
        .{ .name = "shared store: build", .run = Project.sharedBuild },
        .{ .name = "shared store: build again", .run = Project.sharedBuildAgain },
    }) |case| {
        var project = try Project.init(a);
        defer project.deinit();
        Watch.start(".quickpack");
        const err: ?anyerror = if (case.run(&project, a)) |_| null else |e| e;
        if (err == null and Watch.moves > 0 and Watch.missed == 0) continue;
        std.debug.print("{s}: {?}, {d} moves, {d} files and folders not on the disk before\n", .{ case.name, err, Watch.moves, Watch.missed });
        wrong += 1;
    }
    try std.testing.expectEqual(@as(usize, 0), wrong);

    // The flush of an update fails: nothing moves, and nothing is left to recover.
    {
        var project = try Project.init(a);
        defer project.deinit();
        try project.writeStore(a, ".quickpack", "old lock", "old");
        Watch.start(".quickpack");
        // Only the files of the package have this size.
        Watch.failing_size = "new".len;
        const res = try project.publish(a, "new", false, .{});
        try std.testing.expectEqual(Generation.Outcome.not_started, res.outcome);
        try std.testing.expectEqual(@as(?anyerror, error.SwapFailed), res.err);
        try std.testing.expectEqual(@as(usize, 0), Watch.moves);
        try project.expectStore(a, "old");
        try project.expectJournal(a, false);
        Watch.failing_size = null;
    }

    // The flush of a recovery fails: the journal stays, and the next recovery works, also with a pipe in the
    // earlier store.
    var project = try Project.init(a);
    defer project.deinit();
    try project.crashWithADamagedStore(a);
    const pipe = try std.fmt.allocPrintSentinel(a, "{s}/.qpk-history/qpk-new/store/libs/pipe", .{project.root}, 0);
    const c = struct {
        extern "c" fn mkfifo(path: [*:0]const u8, mode: std.c.mode_t) c_int;
    };
    try std.testing.expectEqual(@as(c_int, 0), c.mkfifo(pipe.ptr, 0o600));
    Watch.failing_size = "old".len;
    try std.testing.expectError(error.RecoveryRequired, Generation.recover(a, io, project.config()));
    try project.expectStore(a, "new");
    try project.expectJournal(a, true);
    Watch.failing_size = null;
    _ = try Generation.recover(a, io, project.config());
    try project.expectStore(a, "old");
    try project.expectJournal(a, false);
}
