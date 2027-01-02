// SPDX-License-Identifier: Apache-2.0
//! The older generations of a project, in `.qpk-history/qpk-XXXXXX/` (#1801, #1802).
//!
//! This is the only code that reads or writes `.qpk-previous`, and the only code that removes slots.
//! Rule: `.qpk-previous` of the installed store names a complete older generation, or it does not exist.
//!
//! The pointers form a chain. A missing pointer, or one to a slot that is gone, is its end. A pointer
//! with a bad form is an error. The pointer inside a slot never changes, because the slot's digest covers it.
const std = @import("std");
const fsopen = @import("fsopen");
const command_text = @import("command_text.zig");
const process_scope = @import("process_scope.zig");
const activation = @import("activation.zig");
const fetcher = @import("fetcher.zig");
const home_env_mod = @import("home_env.zig");
const manifest = @import("manifest.zig");
const store_mod = @import("store.zig");

const Allocator = std.mem.Allocator;
const root = fetcher.HISTORY_DIR;
const live = manifest.STORE_DIR;
const pointer_name = store_mod.PREVIOUS_NAME;
const lock_name = store_mod.LOCK_NAME;
const hf_partial_dir_name = fetcher.HF_PARTIAL_DIR_NAME;

pub const Report = struct {
    eligible: usize = 0,
    removed: usize = 0,
    kept: usize = 0,
    partials_removed: usize = 0,
    /// What killed commands left. A dry run counts it; otherwise it is gone when the lock is taken.
    leftovers: usize = 0,
};

const Slot = struct {
    path: [:0]const u8,
    parent: ?[]const u8,
    keep: bool,
    published: bool = false,
    legacy_store_pin: bool = false,
    /// Holds files but no `store/`: not from a finished install, and maybe the user's.
    unknown: bool = false,
};

const Slots = std.StringArrayHashMapUnmanaged(Slot);

fn validId(id: []const u8) bool {
    if (id.len != 10 or !std.mem.startsWith(u8, id, "qpk-")) return false;
    for (id[4..]) |c| if (!std.ascii.isAlphanumeric(c)) return false;
    return true;
}

fn child(a: Allocator, dir: []const u8, name: []const u8) ![:0]u8 {
    return std.fmt.allocPrintSentinel(a, "{s}/{s}", .{ dir, name }, 0);
}

fn kind(a: Allocator, path: []const u8) !?fsopen.Kind {
    const st = try fsopen.statAnyOptional(a, fsopen.CWD, path, .{ .source = .project, .max_bytes = 0 }) orelse return null;
    return st.kind;
}

/// The id in `<store>/.qpk-previous`, or null if there is no pointer.
fn pointer(a: Allocator, store: []const u8) !?[]const u8 {
    const path = try child(a, store, pointer_name);
    const id = fsopen.readOptional(a, fsopen.CWD, path, .{
        .source = .project,
        .max_bytes = 128,
    }) catch |err| {
        if (err == fsopen.Error.OutOfMemory) return error.OutOfMemory;
        std.debug.print("qpk: cannot use '{s}' ({s})\n", .{ path, @errorName(err) });
        return error.InvalidHistory;
    } orelse return null;
    if (!validId(id)) {
        std.debug.print("qpk: '{s}' does not name a folder of {s}\n", .{ path, root });
        return error.InvalidHistory;
    }
    return id;
}

fn isPublished(a: Allocator, id: []const u8) !bool {
    const slot = try child(a, root, id);
    const ty = try kind(a, slot) orelse return false;
    if (ty != .directory) return error.PathEscape;
    const store = try child(a, slot, "store");
    if (try kind(a, store) != .directory) return false;
    return try kind(a, try child(a, store, lock_name)) == .file;
}

/// The pointer of the installed store, if the slot that it names holds a generation. Older versions
/// of qpk wrote a pointer to an empty slot at the first install.
fn head(a: Allocator) !?[]const u8 {
    const id = try pointer(a, live) orelse return null;
    return if (try isPublished(a, id)) id else null;
}

/// Whether the slot `id` is from qpk before 0.7.0. Its digest has the v1 form, so `rollback` cannot restore it.
fn isLegacySlot(a: Allocator, id: []const u8) !bool {
    const digest = try fsopen.readOptional(a, fsopen.CWD, try child(a, try child(a, root, id), "digest"), .{
        .source = .project,
        .max_bytes = manifest.lock_max_bytes,
    }) orelse return false;
    return manifest.isV1TreeDigest(std.mem.trim(u8, digest, " \t\r\n"));
}

/// "Installed" means that the store has a lock of its own.
fn isInstalled(a: Allocator) !bool {
    var opened = try store_mod.Store.open(a, ".", .live);
    defer opened.deinit(a);
    const issue = switch (opened) {
        .ok => |*s| return (try fsopen.statOptional(a, s.fd, lock_name, .{ .source = .project, .max_bytes = 0 }, .file)) != null,
        .missing => return false,
        .wrong_type, .unreadable => |i| i,
    };
    std.debug.print("qpk: store path {s} ({s})\n", .{ issue.reason, issue.path });
    return if (opened == .wrong_type) error.PathEscape else error.IoFailed;
}

/// Records in `stage` which generation comes before it. Call this right before `finishTemp` and the
/// publish that swaps the installed store into the slot. `slot` is still the unfinished folder.
/// - The installed store is complete: `stage` names the slot, as `finishTemp` will name it.
/// - It is damaged: `stage` takes over its pointer, so that the older good generations stay reachable.
/// - Nothing is installed: `stage` has no pointer.
pub fn displaced(gpa: Allocator, io: std.Io, stage: []const u8, slot: []const u8) !void {
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();

    const before: ?[]const u8 = if (try fetcher.completeGenerationDigest(a, live)) |digest| blk: {
        try activation.writeFileDurable(a, io, try child(a, slot, "digest"), try manifest.formatTreeDigestV2(a, &digest));
        break :blk try activation.finishedName(a, slot);
    } else if (head(a) catch |err| switch (err) {
        // A new install repairs a store whose pointer is broken.
        error.InvalidHistory, error.PathEscape => null,
        else => return err,
    }) |id| (if (try isLegacySlot(a, id)) null else id) else null;

    const path = try child(a, stage, pointer_name);
    if (before) |id| {
        try activation.writeFileDurable(a, io, path, id);
    } else {
        // A partial install starts with a copy of the installed store, pointer included.
        _ = try fsopen.unlinkOptionalAtZ(fsopen.CWD, path, false);
    }
}

/// Removes `slot` after a publish if the publish displaced nothing, as a first install does.
pub fn discardIfEmpty(gpa: Allocator, slot: []const u8) !void {
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    {
        const store = try child(a, slot, "store");
        if (try kind(a, store)) |ty| {
            if (ty != .directory) return;
            var dir = try fsopen.openDir(a, fsopen.CWD, store, .{ .source = .project, .max_bytes = 0 });
            defer dir.close();
            var it = try fsopen.iterate(a, dir.fd);
            defer it.deinit();
            if (try it.next() != null) return;
        }
    }
    var dir = try fsopen.openDir(a, fsopen.CWD, root, .{ .source = .project, .max_bytes = 0 });
    defer dir.close();
    try activation.trashSlot(a, dir.fd, std.fs.path.basename(slot), dir.fd);
    sweepTrashNonFatal(a, dir.fd);
}

/// The slot that `rollback` goes back to (`.qpk-history/<id>`), or null if there is none.
pub fn next(a: Allocator) !?[:0]u8 {
    const id = try head(a) orelse return null;
    if (!try isInstalled(a)) return null;
    return try child(a, root, id);
}

/// Removes every slot that holds a copy of the weight `name`, so that its disk space becomes free.
/// Pinned slots stay. The installed store then points to the first slot of its chain that stays.
pub fn drop(gpa: Allocator, io: std.Io, name: []const u8) !usize {
    if (!manifest.isSafeName(name)) return error.InvalidName;
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();

    const ty = try kind(a, root) orelse return 0;
    if (ty != .directory) return error.PathEscape;
    var dir = try fsopen.openDir(a, fsopen.CWD, root, .{ .source = .project, .max_bytes = 0 });
    defer dir.close();

    const weight = try std.fmt.allocPrint(a, "store/{s}/{s}", .{ manifest.DepKind.weight.sectionPrefix(), name });
    var gone: std.StringArrayHashMapUnmanaged(void) = .empty;
    {
        var it = try fsopen.iterate(a, dir.fd);
        defer it.deinit();
        while (try it.next()) |entry| {
            if (entry.kind != .directory or !validId(entry.name)) continue;
            const path = try child(a, root, entry.name);
            if (try kind(a, try child(a, path, weight)) == null) continue;
            if (try kind(a, try child(a, path, ".pin")) != null) {
                std.debug.print("qpk: kept the pinned {s}, which still holds weight '{s}'\n", .{ path, name });
                continue;
            }
            try gone.put(a, try a.dupe(u8, entry.name), {});
        }
    }
    if (gone.count() == 0) return 0;

    // Move the pointer first. A crash after that leaves slots that `gc` removes. Only if the new
    // pointer does not fit on the volume, it is written after the removal.
    var late_pointer: ?[]const u8 = null;
    if (try isInstalled(a)) {
        const first = try head(a);
        var stays = first;
        // A chain has at most one step for each slot, also if it is a circle.
        var steps = gone.count() + 1;
        while (stays) |id| : (steps -= 1) {
            if (!gone.contains(id)) break;
            const parent = if (steps == 0) null else try pointer(a, try child(a, try child(a, root, id), "store"));
            stays = if (parent) |p| (if (try isPublished(a, p)) p else null) else null;
            if (stays == null) break;
        }
        const path = try child(a, live, pointer_name);
        if (stays) |id| {
            if (!std.mem.eql(u8, id, first.?)) movePointerFirst(a, io, path, id) catch |err| switch (err) {
                error.NoSpace => late_pointer = id,
                else => return err,
            };
        } else if (first != null) {
            _ = try fsopen.unlinkOptionalAtZ(fsopen.CWD, path, false);
        }
    }

    for (gone.keys()) |id| try activation.trashSlot(a, dir.fd, id, dir.fd);
    _ = try activation.sweepTrash(a, dir.fd);
    if (late_pointer) |id| {
        try activation.checkpoint("crash:pointer-late");
        try activation.writeFileDurable(a, io, try child(a, live, pointer_name), id);
    }
    return gone.count();
}

fn movePointerFirst(a: Allocator, io: std.Io, path: [:0]const u8, id: []const u8) !void {
    activation.checkpoint("enospc:pointer-first") catch return error.NoSpace;
    try activation.writeFileDurable(a, io, path, id);
}

/// Marks a chain. It ends at a slot without a pointer, or at a slot that is gone.
fn protect(slots: *Slots, start: ?[]const u8) void {
    var at = start;
    while (at) |id| {
        const slot = slots.getPtr(id) orelse return;
        if (slot.keep or !slot.published) return;
        slot.keep = true;
        at = slot.parent;
    }
}

// A slot with unknown metadata or a `<slot>/.pin` marker (outside the hashed
// `store/` tree so pinning never breaks rollback digests) is always retained.
// A killed command leaves its unfinished work under another name, and the next command removes
// that (`activation.sweepTrash`). Versions of qpk up to 0.7 used the name of a slot for it: a slot
// with a `store/` that has no `.qpk-lock`. The caller holds the project lock, so such a slot is
// abandoned, and it is removed (#1522).
// After `qpk rollback` swaps a slot's `store/`, its `<slot>/.pin` stays on the
// slot and protects the generation now in that slot, and the displaced store
// can point to its own slot, so reachability starts exclusively from real
// roots, never from every predecessor reference.
fn inspect(a: Allocator, path: [:0]const u8) !Slot {
    var slot = Slot{ .path = path, .parent = null, .keep = true, .published = false };
    const store = try child(a, path, "store");
    if (try kind(a, store) != .directory) {
        var dir = try fsopen.openDir(a, fsopen.CWD, path, .{ .source = .project, .max_bytes = 0 });
        defer dir.close();
        var it = try fsopen.iterate(a, dir.fd);
        defer it.deinit();
        slot.unknown = try it.next() != null;
        // An empty slot is what a killed command leaves.
        slot.keep = slot.unknown;
        return slot;
    }
    slot.published = (try kind(a, try child(a, store, lock_name))) == .file;
    // The pointer of an unfinished store can be damaged, and it says nothing.
    if (slot.published) slot.parent = try pointer(a, store);
    // Any entry in `<slot>/` other than `store`, `lock`, or `digest` — including
    // `<slot>/.pin` — keeps the slot retained. A killed write of `lock` or `digest` leaves a temp file.
    var dir = try fsopen.openDir(a, fsopen.CWD, path, .{ .source = .project, .max_bytes = 0 });
    defer dir.close();
    var it = try fsopen.iterate(a, dir.fd);
    defer it.deinit();
    while (try it.next()) |entry| {
        if (std.mem.eql(u8, entry.name, "store")) continue;
        if (entry.kind != .file) return slot;
        for ([_][]const u8{ "lock", "digest" }) |own| {
            if (std.mem.eql(u8, entry.name, own) or fsopen.isStaleTempOf(entry.name, own)) break;
        } else return slot;
    }
    slot.legacy_store_pin = (try kind(a, try child(a, store, ".pin"))) != null;
    slot.keep = false;
    return slot;
}

fn sweepTrashNonFatal(a: Allocator, dir_fd: fsopen.Fd) void {
    _ = activation.sweepTrash(a, dir_fd) catch |err| {
        std.debug.print("qpk: warning: failed to sweep trash in '{s}': {s}\n", .{ root, @errorName(err) });
    };
}

/// `qpk gc`: removes every slot that neither the installed store nor a kept slot can reach, and
/// abandoned downloads. If nothing is installed, no pointer says what is still wanted, so all
/// published slots stay.
pub fn collect(
    allocator: Allocator,
    io: std.Io,
    dry_run: bool,
    home_env: home_env_mod.HomeEnv,
    explicit_global_dir: ?[]const u8,
) !Report {
    if (dry_run) {
        var gen = try fetcher.openGenerationRead(allocator, io);
        defer gen.deinit();
        return collectLocked(allocator, true);
    }
    var gen = try fetcher.openGenerationWriteLinksLater(allocator, io, home_env);
    defer gen.deinit();
    if (!gen.holdsWriteLock()) return error.LockRequired;
    var report = try collectLocked(allocator, false);
    report.leftovers += gen.swept;
    // Unlike other commands, first make space: the repair of command links writes files. If the disk
    // is still full, the removal stands, and `.qpk-bins-dirty` stays for the next repair.
    const repaired = fetcher.reconcileUserScopeFromLiveStore(allocator, io, home_env, explicit_global_dir, gen.recovered);
    try fetcher.afterCommit(if (repaired) |_| {} else |err| err, "could not repair the command links", command_text.text(.user, &.{.{ .id = .recover }}));
    return report;
}

/// The caller holds the project lock: exclusive, or shared for a dry run.
fn collectLocked(allocator: Allocator, dry_run: bool) !Report {
    var arena = std.heap.ArenaAllocator.init(allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const ty = try kind(a, root) orelse return .{};
    if (ty != .directory) return error.InvalidHistory;

    var dir = try fsopen.openDir(a, fsopen.CWD, root, .{ .source = .project, .max_bytes = 0 });
    defer dir.close();

    // Sweep what killed commands left before the live-store checks; sweep errors are reported, not fatal.
    var report = Report{};
    if (dry_run) {
        var it = try fsopen.iterate(a, dir.fd);
        defer it.deinit();
        while (try it.next()) |entry| {
            const forgotten = activation.isForgottenStore(a, dir.fd, entry.name) catch |err| blk: {
                if (err == error.OutOfMemory) return err;
                activation.printCannotLook(entry.name, err);
                break :blk false;
            };
            if (activation.isLeftover(entry.name) or forgotten) report.leftovers += 1;
        }
    } else sweepTrashNonFatal(a, dir.fd);

    // Sweep abandoned resumable HF partial download dirs under `.qpk-history/.partial/hf-*`
    // (safe under the exclusive project generation lock; no concurrent install is running).
    const partial_st = try fsopen.statOptional(a, dir.fd, hf_partial_dir_name, .{
        .source = .project,
        .max_bytes = 0,
    }, .directory);
    if (partial_st != null) {
        var remaining_other: usize = 0;
        {
            var pdir = try fsopen.openDirModeTolerantAt(a, dir.fd, hf_partial_dir_name, !dry_run);
            defer pdir.close();
            var stale_partials: std.ArrayListUnmanaged([]u8) = .empty;
            var pit = try fsopen.iterate(a, pdir.fd);
            defer pit.deinit();
            while (try pit.next()) |pentry| {
                if (pentry.kind == .directory and std.mem.startsWith(u8, pentry.name, "hf-")) {
                    try stale_partials.append(a, try a.dupe(u8, pentry.name));
                } else {
                    remaining_other += 1;
                }
            }
            for (stale_partials.items) |pname| {
                report.partials_removed += 1;
                if (!dry_run) {
                    _ = try fsopen.removeTreeAt(a, pdir.fd, pname);
                }
                std.debug.print("qpk gc: {s} {s}/{s}/{s}\n", .{
                    if (dry_run) "would remove" else "removed",
                    root,
                    hf_partial_dir_name,
                    pname,
                });
            }
        }
        if (!dry_run and remaining_other == 0) {
            try fsopen.unlinkWithWritableParentAtZ(dir.fd, hf_partial_dir_name, true);
        }
    }

    var slots: Slots = .empty;
    var published: usize = 0;
    {
        var it = try fsopen.iterate(a, dir.fd);
        defer it.deinit();
        while (try it.next()) |entry| {
            if (entry.kind != .directory or !validId(entry.name)) continue;
            const id = try a.dupe(u8, entry.name);
            const path = try child(a, root, id);
            const inspected = try inspect(a, path);
            if (inspected.published) published += 1;
            try slots.put(a, id, inspected);
        }
    }
    if (slots.count() == 0) return report;

    // Complete all checks and mark every protected chain before unlinking.
    if (try isInstalled(a)) {
        protect(&slots, try head(a));
    } else if (published > 0) {
        std.debug.print("qpk gc: nothing is installed here, so all {d} older version(s) stay; run {f} first to remove them\n", .{ published, process_scope.here(&.{.{ .id = .install }}) });
        for (slots.values()) |*slot| {
            if (slot.published) slot.keep = true;
        }
    }
    var roots = slots.iterator();
    while (roots.next()) |entry| {
        if (entry.value_ptr.keep) protect(&slots, entry.value_ptr.parent);
    }
    var sweep = slots.iterator();
    while (sweep.next()) |entry| {
        const slot = entry.value_ptr.*;
        if (slot.keep) {
            report.kept += 1;
            if (slot.unknown) {
                std.debug.print("qpk gc: kept {s}: it has no store/, so it may hold your own files; delete it yourself if you do not need it\n", .{slot.path});
            }
            continue;
        }
        report.eligible += 1;
        if (slot.legacy_store_pin) {
            std.debug.print("qpk gc: note: ignoring legacy {s}/store/.pin; pins now live at {s}/.pin\n", .{ slot.path, slot.path });
        }
        if (!dry_run) {
            try activation.trashSlot(a, dir.fd, entry.key_ptr.*, dir.fd);
            report.removed += 1;
        }
        std.debug.print("qpk gc: {s} {s}\n", .{ if (dry_run) "would remove" else "removed", slot.path });
    }
    if (!dry_run and report.removed > 0) sweepTrashNonFatal(a, dir.fd);
    return report;
}

test "error-path: isPublished, head, isLegacySlot, isInstalled, displaced, discardIfEmpty, next, drop, movePointerFirst, collectLocked" {
    const qsgate = @import("qsgate");
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    const cwd = std.Io.Dir.cwd();
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const old_cwd = try std.process.currentPathAlloc(io, gpa);
    defer gpa.free(old_cwd);
    const project = try std.fmt.allocPrintSentinel(gpa, ".zig-cache/tmp/{s}", .{&tmp.sub_path}, 0);
    defer gpa.free(project);
    try std.testing.expectEqual(@as(c_int, 0), std.c.chdir(project.ptr));
    defer _ = std.c.chdir(old_cwd.ptr);

    const Project = struct {
        const weights = manifest.DepKind.weight.sectionPrefix();
        const slot = root ++ "/qpk-SLOT01";
        const unfinished = root ++ "/.tmp-SLOT01";

        /// Installed store -> qpk-WEIGHT (holds the weight "w") -> qpk-OLD001.
        fn write(io_in: std.Io, dir: std.Io.Dir) !void {
            const lock = "version: 3\nresolution: null\npackages: {}\n";
            try dir.createDirPath(io_in, live);
            try dir.createDirPath(io_in, "stage");
            try dir.createDirPath(io_in, slot);
            try dir.createDirPath(io_in, unfinished);
            try dir.createDirPath(io_in, root ++ "/qpk-OLD001/store");
            try dir.createDirPath(io_in, root ++ "/qpk-WEIGHT/store/" ++ weights ++ "/w");
            try dir.writeFile(io_in, .{ .sub_path = live ++ "/" ++ lock_name, .data = lock });
            try dir.writeFile(io_in, .{ .sub_path = root ++ "/qpk-OLD001/store/" ++ lock_name, .data = lock });
            try dir.writeFile(io_in, .{ .sub_path = root ++ "/qpk-WEIGHT/store/" ++ lock_name, .data = lock });
            try dir.writeFile(io_in, .{ .sub_path = root ++ "/qpk-WEIGHT/store/" ++ pointer_name, .data = "qpk-OLD001" });
            try dir.writeFile(io_in, .{ .sub_path = live ++ "/" ++ pointer_name, .data = "qpk-WEIGHT" });
        }

        fn expectPointer(io_in: std.Io, dir: std.Io.Dir, path: []const u8, want: ?[]const u8) !void {
            var buf: [32]u8 = undefined;
            const got = dir.readFile(io_in, path, &buf) catch |err| {
                if (err == error.FileNotFound and want == null) return;
                return err;
            };
            try std.testing.expectEqualStrings(want orelse "no pointer", got);
        }
    };

    try std.testing.expectError(error.InvalidName, drop(gpa, io, "../escape"));
    {
        var arena = std.heap.ArenaAllocator.init(gpa);
        defer arena.deinit();
        try Project.write(io, cwd);
        // A pointer that leaves the history folder is an error, not the end of the chain.
        try cwd.writeFile(io, .{ .sub_path = live ++ "/" ++ pointer_name, .data = "../../else" });
        try std.testing.expectError(error.InvalidHistory, next(arena.allocator()));

        // The installed store is damaged, and its pointer is broken: the new store gets no pointer.
        try cwd.createDirPath(io, live ++ "/libs/not_in_lock");
        try cwd.writeFile(io, .{ .sub_path = "stage/" ++ pointer_name, .data = "qpk-SLOT01" });
        try displaced(gpa, io, "stage", Project.unfinished);
        try Project.expectPointer(io, cwd, "stage/" ++ pointer_name, null);
        // The same with a good pointer: the new store takes it over.
        try cwd.writeFile(io, .{ .sub_path = live ++ "/" ++ pointer_name, .data = "qpk-WEIGHT" });
        try displaced(gpa, io, "stage", Project.unfinished);
        try Project.expectPointer(io, cwd, "stage/" ++ pointer_name, "qpk-WEIGHT");
        // A slot of qpk 0.6.0 has a v1 digest, and no rollback restores it: the new store does not point to it.
        try cwd.writeFile(io, .{ .sub_path = root ++ "/qpk-WEIGHT/digest", .data = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef\n" });
        try displaced(gpa, io, "stage", Project.unfinished);
        try Project.expectPointer(io, cwd, "stage/" ++ pointer_name, null);
        try cwd.deleteFile(io, root ++ "/qpk-WEIGHT/digest");
        try cwd.deleteTree(io, live);
    }

    const runs = try qsgate.run(struct {
        fn check(a: Allocator, io_in: std.Io, dir: std.Io.Dir) !void {
            try Project.write(io_in, dir);
            {
                var arena = std.heap.ArenaAllocator.init(a);
                defer arena.deinit();
                try std.testing.expect(try isInstalled(arena.allocator()));
                try std.testing.expect(!try isPublished(arena.allocator(), "qpk-SLOT01"));
                try std.testing.expectEqualStrings("qpk-WEIGHT", (try head(arena.allocator())).?);
                try std.testing.expect(!try isLegacySlot(arena.allocator(), "qpk-WEIGHT"));
                const slot = try next(arena.allocator());
                try std.testing.expectEqualStrings(root ++ "/qpk-WEIGHT", slot.?);
            }
            try displaced(a, io_in, "stage", Project.unfinished);
            try Project.expectPointer(io_in, dir, "stage/" ++ pointer_name, "qpk-SLOT01");
            // An empty slot is a leftover. A slot with files but no store may be the user's. Killed
            // writes of `lock` and an unfinished store with a damaged pointer do not count as such.
            try dir.writeFile(io_in, .{ .sub_path = root ++ "/qpk-OLD001/.lock.fsopen-00000a", .data = "x" });
            try dir.createDirPath(io_in, root ++ "/qpk-HALF01/store");
            try dir.writeFile(io_in, .{ .sub_path = root ++ "/qpk-HALF01/store/" ++ pointer_name, .data = "" });
            try dir.createDirPath(io_in, root ++ "/qpk-EMPTY1");
            try dir.createDirPath(io_in, root ++ "/qpk-USER01");
            try dir.writeFile(io_in, .{ .sub_path = root ++ "/qpk-USER01/mine", .data = "x" });
            const report = try collectLocked(a, true);
            try std.testing.expectEqual(Report{ .eligible = 3, .kept = 3, .leftovers = 1 }, report);
            var old: std.heap.ArenaAllocator = .init(a);
            defer old.deinit();
            try std.testing.expect(!(try inspect(old.allocator(), root ++ "/qpk-OLD001")).keep);
            try discardIfEmpty(a, Project.slot);
            try std.testing.expectEqual(@as(usize, 1), try drop(a, io_in, "w"));
            try Project.expectPointer(io_in, dir, live ++ "/" ++ pointer_name, "qpk-OLD001");
            var arena = std.heap.ArenaAllocator.init(a);
            defer arena.deinit();
            try movePointerFirst(arena.allocator(), io_in, live ++ "/" ++ pointer_name, "qpk-SLOT01");
            try Project.expectPointer(io_in, dir, live ++ "/" ++ pointer_name, "qpk-SLOT01");
        }
    }.check, .{ io, cwd });
    try std.testing.expect(runs >= 2);
}
