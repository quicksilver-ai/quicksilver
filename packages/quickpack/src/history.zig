// SPDX-License-Identifier: Apache-2.0
//! The older generations of a project, in `.qpk-history/qpk-XXXXXX/` (#1801, #1802).
//!
//! This is the only code that reads or writes `.qpk-previous`, and the only code that removes slots.
//! Rule: whoever writes `.qpk-previous` of the installed store asks `slotFit` first, so that it names a
//! slot that `rollback` can go back to, or does not exist.
//!
//! The pointers form a chain. A missing pointer, or one to a slot that is gone, is its end. The pointer inside a slot never changes, because the slot's digest covers it.
const std = @import("std");
const fsopen = @import("fsopen");
const command_text = @import("command_text.zig");
const process_scope = @import("process_scope.zig");
const activation = @import("activation.zig");
const fetcher = @import("fetcher.zig");
const home_env_mod = @import("home_env.zig");
const lock_reader = @import("lock_reader.zig");
const manifest = @import("manifest.zig");
const running = @import("running.zig");
const store_mod = @import("store.zig");

const Allocator = std.mem.Allocator;
const root = fetcher.HISTORY_DIR;
const live = manifest.STORE_DIR;
const pointer_name = store_mod.PREVIOUS_NAME;
const lock_name = store_mod.LOCK_NAME;
/// In a slot whose store has the same files as the installed one.
const discard_name = "discard";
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
    /// Nobody knows which slot comes before this one.
    broken_pointer: bool = false,
    /// Why the slot is too old for `rollback`.
    too_old: ?[]const u8 = null,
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

/// Why `rollback` cannot go back to a store.
const Refusal = error{
    AddressHoldsLogin,
    OutOfMemory,
    PreviousDamaged,
    /// An older qpk wrote it in a form that this one does not check any more.
    PreviousTooOld,
};

/// What `rollback` needs from the slot that it goes back to. The memory is that of the caller's arena.
pub const Target = struct {
    read: lock_reader.Read,
    section: fetcher.InstalledSection,
};

fn damaged(a: Allocator, why: *[]const u8, what: []const u8, err: anyerror) Refusal {
    if (err == error.OutOfMemory) return error.OutOfMemory;
    why.* = try std.fmt.allocPrint(a, "{s} ({s})", .{ what, @errorName(err) });
    return error.PreviousDamaged;
}

/// The lock inside `store`, or null if it has none. With an error other than `OutOfMemory`, `why` is the
/// reason; the same is true for the functions below.
fn ownLock(a: Allocator, store: []const u8, why: *[]const u8) Refusal!?lock_reader.Read {
    const read = lock_reader.read(a, fsopen.CWD, try child(a, store, lock_name), "", lock_reader.policyFor(.rollback, process_scope.invocation())) catch |err| {
        if (err != error.LegacyLockfile and err != error.LockFromEarlierQpk) return damaged(a, why, "its " ++ lock_name ++ " cannot be read", err);
        why.* = "an older qpk wrote its lock";
        return error.PreviousTooOld;
    };
    if (!read.wasPresent()) return null;
    if (hasOldPins(&read.lock)) {
        why.* = "its lock has checksums or commits in the form of an older qpk";
        return error.PreviousTooOld;
    }
    if (read.lock.entryWithLogin()) |entry| {
        why.* = try std.fmt.allocPrint(a, "the address of '{s}' in its lock holds a login", .{entry.name});
        return error.AddressHoldsLogin;
    }
    return read;
}

/// Whether each section of `lf` has a pin that cannot be checked.
fn hasOldPins(lf: *const manifest.Lockfile) bool {
    if (lf.isLegacy()) return !pinsFit(lf.entries.items);
    for (lf.sections.items) |*sec| if (pinsFit(sec.entries.items)) return false;
    return lf.sections.items.len > 0;
}

/// A pin with a bad form does not get here: reading the lock refuses it.
fn pinsFit(entries: []const manifest.LockEntry) bool {
    for (entries) |*e| _ = manifest.validateLockedPin(e) catch return false;
    return true;
}

/// The section of `lock`, which is the one inside `store`, that describes the files there.
fn ownSection(a: Allocator, store: []const u8, lock: *const manifest.Lockfile, why: *[]const u8) Refusal!fetcher.InstalledSection {
    return fetcher.installedSection(a, store, lock, true) catch |err| return damaged(a, why, "its files do not match its lock", err);
}

fn digestOf(a: Allocator, store: []const u8, why: *[]const u8) Refusal![64]u8 {
    return fetcher.sha256Path(a, store) catch |err| return damaged(a, why, "its files cannot be read", err);
}

const Recorded = struct { read: lock_reader.Read, digest: []const u8 };

/// The lock and the digest of `slot`, without a look at its packages. This alone decides what is too old.
fn recorded(a: Allocator, slot: []const u8, why: *[]const u8) Refusal!Recorded {
    const read = try ownLock(a, try child(a, slot, "store"), why) orelse {
        why.* = "it has no " ++ lock_name;
        return error.PreviousDamaged;
    };
    const raw = fsopen.readOptional(a, fsopen.CWD, try child(a, slot, "digest"), .{ .source = .project, .max_bytes = 128 }) catch |err|
        return damaged(a, why, "its digest cannot be read", err);
    const text = raw orelse {
        why.* = if (read.lock.isLegacy()) "an older qpk did not record its digest" else "its digest is missing";
        return if (read.lock.isLegacy()) error.PreviousTooOld else error.PreviousDamaged;
    };
    const digest = manifest.requireTreeDigestV2(std.mem.trim(u8, text, " \t\r\n")) catch |err| {
        if (err != error.LegacyDigest) return damaged(a, why, "its digest is not valid", err);
        why.* = "an older qpk wrote its digest";
        return error.PreviousTooOld;
    };
    return .{ .read = read, .digest = digest };
}

/// The one answer to "can `rollback` go back to this slot?" (`.qpk-history/<id>`). It reads every file
/// of the slot, unless the slot is too old. `a` is an arena.
pub fn slotFit(a: Allocator, slot: []const u8, why: *[]const u8) Refusal!Target {
    const known = try recorded(a, slot, why);
    const store = try child(a, slot, "store");
    const now = try digestOf(a, store, why);
    if (!std.ascii.eqlIgnoreCase(known.digest, &now)) {
        why.* = try std.fmt.allocPrint(a, "its files changed: their digest is {s}, not {s}", .{ &now, known.digest });
        return error.PreviousDamaged;
    }
    return .{ .read = known.read, .section = try ownSection(a, store, &known.read.lock, why) };
}

fn printRefused(what: []const u8, why: []const u8) void {
    std.debug.print("qpk: {f} will not go back to {s}: {s}\n", .{ process_scope.here(&.{.{ .id = .rollback }}), what, why });
}

/// The first slot that `rollback` can go back to, in the chain that starts at the pointer of `store`.
/// The slots in `gone` do not count. A broken pointer ends the chain, as a missing one does.
fn firstFit(a: Allocator, store: []const u8, gone: *const std.StringArrayHashMapUnmanaged(void)) !?[]const u8 {
    var seen: std.StringArrayHashMapUnmanaged(void) = .empty;
    var at = store;
    while (pointer(a, at) catch |err| switch (err) {
        error.InvalidHistory => null,
        else => return err,
    }) |id| {
        if ((try seen.getOrPut(a, id)).found_existing) return null;
        const published = isPublished(a, id) catch |err| switch (err) {
            error.PathEscape => false,
            else => return err,
        };
        if (!published) return null;
        const slot = try child(a, root, id);
        if (!gone.contains(id)) {
            var why: []const u8 = "";
            if (slotFit(a, slot, &why)) |_| return id else |err| switch (err) {
                error.OutOfMemory => return err,
                error.AddressHoldsLogin, error.PreviousDamaged, error.PreviousTooOld => printRefused(slot, why),
            }
        }
        at = try child(a, slot, "store");
    }
    return null;
}

/// The digest of the installed store, if `rollback` can go back to it. Null: nothing is installed.
fn installedDigest(a: Allocator, why: *[]const u8) Refusal!?[64]u8 {
    const read = try ownLock(a, live, why) orelse return null;
    _ = try ownSection(a, live, &read.lock, why);
    return try digestOf(a, live, why);
}

/// Records in `stage` which generation comes before it. Call this right before `finishTemp` and the
/// publish that swaps the installed store into the slot. `slot` is still the unfinished folder.
/// - `rollback` can go back to the installed store: `stage` names the slot, as `finishTemp` will name it.
/// - It cannot: `stage` names the first older generation that fits.
/// - There is none: `stage` has no pointer.
pub fn displaced(gpa: Allocator, io: std.Io, stage: []const u8, slot: []const u8) !void {
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();

    var why: []const u8 = "";
    const installed = installedDigest(a, &why) catch |err| switch (err) {
        error.OutOfMemory => return err,
        error.AddressHoldsLogin, error.PreviousDamaged, error.PreviousTooOld => blk: {
            printRefused("the version that is replaced now", why);
            break :blk null;
        },
    };
    const before: ?[]const u8 = if (installed) |digest| blk: {
        try activation.writeFileDurable(a, io, try child(a, slot, "digest"), try manifest.formatTreeDigestV2(a, &digest));
        break :blk try activation.finishedName(a, slot);
    } else try firstFit(a, live, &.empty);
    try writePointer(a, io, stage, before);
}

/// The same for a publish that replaces the installed store with the same files: the way back stays as it
/// is, and the caller removes the replaced store with `discard`. If the command is killed before that,
/// the marker in `slot` lets `gc` remove it, whatever its lock says.
pub fn passOn(a: Allocator, io: std.Io, stage: []const u8, slot: []const u8) !void {
    try activation.writeFileDurable(a, io, try child(a, slot, discard_name), "");
    try writePointer(a, io, stage, try firstFit(a, live, &.empty));
}

fn writePointer(a: Allocator, io: std.Io, stage: []const u8, before: ?[]const u8) !void {
    const path = try child(a, stage, pointer_name);
    if (before) |id| {
        try activation.writeFileDurable(a, io, path, id);
    } else {
        // `stage` can be a copy of the installed store, pointer included.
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
    try discard(a, slot);
}

/// Removes `slot`, which no pointer names.
pub fn discard(a: Allocator, slot: []const u8) !void {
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
/// Pinned slots stay. If the installed store points to one of them, it then points to the first
/// slot of its chain that stays and that `rollback` can go back to.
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
    const first = if (try isInstalled(a)) try head(a) else null;
    if (first != null and gone.contains(first.?)) {
        const path = try child(a, live, pointer_name);
        if (try firstFit(a, live, &gone)) |id| {
            movePointerFirst(a, io, path, id) catch |err| switch (err) {
                error.NoSpace => late_pointer = id,
                else => return err,
            };
        } else {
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

// A slot that is too old for `rollback` stays, because only the user knows if it is still wanted.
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
    if (try kind(a, try child(a, path, discard_name)) == .file) {
        slot.keep = false;
        return slot;
    }
    slot.published = (try kind(a, try child(a, store, lock_name))) == .file;
    // The pointer of an unfinished store can be damaged, and it says nothing.
    if (slot.published) {
        if (pointer(a, store)) |parent| {
            slot.parent = parent;
        } else |err| switch (err) {
            error.InvalidHistory => slot.broken_pointer = true,
            else => return err,
        }
        var why: []const u8 = "";
        if (recorded(a, path, &why)) |_| {} else |err| switch (err) {
            error.OutOfMemory => return err,
            error.PreviousTooOld => slot.too_old = why,
            error.AddressHoldsLogin, error.PreviousDamaged => {},
        }
    }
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
    slot.keep = slot.too_old != null;
    return slot;
}

fn sweepTrashNonFatal(a: Allocator, dir_fd: fsopen.Fd) void {
    _ = activation.sweepTrash(a, dir_fd) catch |err| {
        std.debug.print("qpk: warning: failed to sweep trash in '{s}': {s}\n", .{ root, @errorName(err) });
    };
}

/// `qpk gc`: removes every slot that neither the installed store nor a kept slot can reach, and
/// abandoned downloads. If nothing is installed, or the pointer in a slot is broken, nobody knows what
/// is still wanted, so all published slots stay.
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
        const pids = try otherPrograms(allocator);
        defer if (pids) |p| allocator.free(p);
        return collectLocked(allocator, io, pids, true);
    }
    var gen = try fetcher.openGenerationWriteLinksLater(allocator, io, home_env);
    defer gen.deinit();
    if (!gen.holdsWriteLock()) return error.LockRequired;
    const pids = try otherPrograms(allocator);
    defer if (pids) |p| allocator.free(p);
    var report = try collectLocked(allocator, io, pids, false);
    report.leftovers += gen.swept;
    // Unlike other commands, first make space: the repair of command links writes files. If the disk
    // is still full, the removal stands, and `.qpk-bins-dirty` stays for the next repair.
    const repaired = fetcher.reconcileUserScopeFromLiveStore(allocator, io, home_env, explicit_global_dir, gen.recovered);
    try fetcher.afterCommit(if (repaired) |_| {} else |err| err, "could not repair the command links", command_text.text(.user, &.{.{ .id = .recover }}));
    return report;
}

/// The most that one search for users of the older versions may take. Without its answer `gc` removes none.
const USERS_LIMIT_MS = 10 * running.LIMIT_MS;

/// Null: the system does not tell.
fn otherPrograms(a: Allocator) Allocator.Error!?[]const i32 {
    return running.others(a) catch |err| {
        if (err == error.OutOfMemory) return error.OutOfMemory;
        return null;
    };
}

/// Keeps each slot that one of `pids` still uses (#2386). A program that holds a folder open, or works in
/// it, still finds the old files there after an update. If not every program was checked, all slots stay.
fn keepUsed(a: Allocator, io: std.Io, slots: *Slots, pids: ?[]const i32, limit_ms: u32) !void {
    const top = try fsopen.canonicalPath(a, ".");
    while (true) {
        var folders: std.ArrayListUnmanaged([]const u8) = .empty;
        var unused: std.ArrayListUnmanaged(*Slot) = .empty;
        for (slots.values()) |*slot| {
            if (slot.keep) continue;
            try folders.append(a, try std.fmt.allocPrint(a, "{s}/{s}", .{ top, slot.path }));
            try unused.append(a, slot);
        }
        if (folders.items.len == 0) return;
        const found: running.Found = if (pids) |p| try running.look(a, io, p, folders.items, limit_ms) else .{ .complete = false };
        for (found.programs) |*program| {
            const slot = unused.items[program.folder];
            if (slot.keep) continue;
            slot.keep = true;
            std.debug.print("qpk gc: kept {s}: {f} (process {d}) still uses it\n", .{ slot.path, manifest.ScreenText{ .text = program.name }, program.pid });
        }
        if (!found.complete) {
            std.debug.print("qpk gc: {s}\n", .{if (pids == null)
                "this system does not show its running programs, so all older versions stay; if no program uses one, you can delete its folder in " ++ root
            else
                "could not check all running programs, so all older versions stay; run it again later"});
            for (unused.items) |slot| slot.keep = true;
            return;
        }
        // `look` names one folder for each program, and it can use more.
        if (found.programs.len == 0) return;
    }
}

/// The caller holds the project lock: exclusive, or shared for a dry run. `pids` are the programs that can
/// use a slot, or null if the system does not tell.
fn collectLocked(allocator: Allocator, io: std.Io, pids: ?[]const i32, dry_run: bool) !Report {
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
    var keep_published = false;
    {
        var it = try fsopen.iterate(a, dir.fd);
        defer it.deinit();
        while (try it.next()) |entry| {
            if (entry.kind != .directory or !validId(entry.name)) continue;
            const id = try a.dupe(u8, entry.name);
            const path = try child(a, root, id);
            const inspected = try inspect(a, path);
            if (inspected.published) published += 1;
            if (inspected.broken_pointer) keep_published = true;
            try slots.put(a, id, inspected);
        }
    }
    if (slots.count() == 0) return report;

    // Complete all checks and mark every protected chain before unlinking.
    if (try isInstalled(a)) {
        protect(&slots, try head(a));
    } else if (published > 0) {
        std.debug.print("qpk gc: nothing is installed here, so all {d} older version(s) stay; run {f} first to remove them\n", .{ published, process_scope.here(&.{.{ .id = .install }}) });
        keep_published = true;
    }
    if (keep_published) for (slots.values()) |*slot| {
        if (slot.published) slot.keep = true;
    };
    var roots = slots.iterator();
    while (roots.next()) |entry| {
        if (entry.value_ptr.keep) protect(&slots, entry.value_ptr.parent);
    }
    try keepUsed(a, io, &slots, pids, USERS_LIMIT_MS);
    var sweep = slots.iterator();
    while (sweep.next()) |entry| {
        const slot = entry.value_ptr.*;
        if (slot.keep) {
            report.kept += 1;
            if (slot.unknown) {
                std.debug.print("qpk gc: kept {s}: it has no store/, so it may hold your own files; delete it yourself if you do not need it\n", .{slot.path});
            }
            if (slot.broken_pointer) {
                std.debug.print("qpk gc: {s} does not say which version comes before it, so all {d} older version(s) stay; delete it yourself if you do not need it\n", .{ slot.path, published });
            }
            if (slot.too_old) |why| {
                std.debug.print("qpk gc: kept {s}: {s}, so {f} cannot go back to it; delete it yourself if you do not need it\n", .{ slot.path, why, process_scope.here(&.{.{ .id = .rollback }}) });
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

test "install, gc and rollback agree on the slots that are too old or damaged" {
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
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();

    const v3 = "version: 3\nresolution: null\npackages: {}\n";
    const v4 = "version: 4\nsections: {}\n";
    const Digest = enum { good, v1, missing, wrong };
    const Want = struct { err: Refusal, why: []const u8 };
    const Case = struct { id: []const u8, lock: []const u8, digest: Digest, parent: ?[]const u8, want: ?Want };
    // The installed store has a v4 lock too. Only the last slot of the chain fits.
    const cases = [_]Case{
        .{ .id = "qpk-V4LOCK", .lock = v4, .digest = .good, .parent = "qpk-V1HASH", .want = .{ .err = error.PreviousTooOld,.why = "an older qpk wrote its lock" } },
        .{ .id = "qpk-V1HASH", .lock = v3, .digest = .v1, .parent = "qpk-NOHASH", .want = .{ .err = error.PreviousTooOld,.why = "an older qpk wrote its digest" } },
        .{ .id = "qpk-NOHASH", .lock = v3, .digest = .missing, .parent = "qpk-CHANGE", .want = .{ .err = error.PreviousTooOld,.why = "an older qpk did not record its digest" } },
        .{ .id = "qpk-CHANGE", .lock = v3, .digest = .wrong, .parent = "qpk-BROKEN", .want = .{ .err = error.PreviousDamaged,.why = "its files changed" } },
        .{ .id = "qpk-BROKEN", .lock = "version: 99\n", .digest = .good, .parent = "qpk-FITS01", .want = .{ .err = error.PreviousDamaged,.why = "its .qpk-lock cannot be read (LockfileMalformed)" } },
        .{ .id = "qpk-FITS01", .lock = v3, .digest = .good, .parent = null, .want = null },
        .{ .id = "qpk-ORPHAN", .lock = v3, .digest = .wrong, .parent = null, .want = .{ .err = error.PreviousDamaged,.why = "its files changed" } },
    };
    for (cases) |case| {
        const slot = try child(a, root, case.id);
        const store = try child(a, slot, "store");
        try cwd.createDirPath(io, store);
        try cwd.writeFile(io, .{ .sub_path = try child(a, store, lock_name), .data = case.lock });
        if (case.parent) |parent| try cwd.writeFile(io, .{ .sub_path = try child(a, store, pointer_name), .data = parent });
        const hex = try fetcher.sha256Path(a, store);
        const digest: []const u8 = switch (case.digest) {
            .good => try manifest.formatTreeDigestV2(a, &hex),
            .v1 => &hex,
            .wrong => try manifest.formatTreeDigestV2(a, &@as([64]u8, @splat('0'))),
            .missing => continue,
        };
        try cwd.writeFile(io, .{ .sub_path = try child(a, slot, "digest"), .data = digest });
    }
    for (cases) |case| {
        var why: []const u8 = "";
        const fit = slotFit(a, try child(a, root, case.id), &why);
        if (case.want) |want| {
            try std.testing.expectError(want.err, fit);
            try std.testing.expectStringStartsWith(why, want.why);
        } else _ = try fit;
    }

    try cwd.createDirPath(io, live);
    try cwd.createDirPath(io, "stage");
    try cwd.createDirPath(io, root ++ "/.tmp-SLOT01");
    try cwd.writeFile(io, .{ .sub_path = live ++ "/" ++ lock_name, .data = v4 });
    try cwd.writeFile(io, .{ .sub_path = live ++ "/" ++ pointer_name, .data = "qpk-V4LOCK" });
    try displaced(gpa, io, "stage", root ++ "/.tmp-SLOT01");
    try std.testing.expectEqualStrings("qpk-FITS01", (try pointer(a, "stage")).?);

    // The pointer now skips the old slots, but gc keeps them with their chain, and removes only the orphan.
    try cwd.writeFile(io, .{ .sub_path = live ++ "/" ++ pointer_name, .data = "qpk-FITS01" });
    try std.testing.expectEqual(Report{ .eligible = 1, .kept = 6, .leftovers = 1 }, try collectLocked(gpa, io, &.{}, true));
    {
        // A program that holds a folder of the orphan open still needs it.
        var held = try fsopen.openDir(a, fsopen.CWD, root ++ "/qpk-ORPHAN/store", .{ .source = .project, .max_bytes = 0 });
        defer held.close();
        const own: i32 = @intCast(std.c.getpid());
        try std.testing.expectEqual(Report{ .kept = 7, .leftovers = 1 }, try collectLocked(gpa, io, &.{own}, true));
    }
    // Nobody knows if a program still needs the orphan.
    try std.testing.expectEqual(Report{ .kept = 7, .leftovers = 1 }, try collectLocked(gpa, io, null, true));
    // With a broken pointer in any slot, nobody knows what is still wanted.
    try cwd.writeFile(io, .{ .sub_path = root ++ "/qpk-FITS01/store/" ++ pointer_name, .data = "../outside" });
    try std.testing.expectEqual(Report{ .kept = 7, .leftovers = 1 }, try collectLocked(gpa, io, &.{}, true));

    // A chain that is a circle ends.
    try cwd.writeFile(io, .{ .sub_path = live ++ "/" ++ pointer_name, .data = "qpk-V4LOCK" });
    try cwd.writeFile(io, .{ .sub_path = root ++ "/qpk-V4LOCK/store/" ++ pointer_name, .data = "qpk-V4LOCK" });
    try std.testing.expectEqual(@as(?[]const u8, null), try firstFit(a, live, &.empty));

    var name = "demo".*;
    var resolved = "path:demo".*;
    var digest: [64]u8 = @splat('a');
    const old_pin: manifest.LockEntry = .{ .name = &name, .kind = .lib, .source = .path, .resolved = &resolved, .sha256 = &digest };
    try std.testing.expect(!pinsFit(&.{old_pin}));
}

test "error-path: isPublished, head, isInstalled, ownLock, ownSection, digestOf, recorded, slotFit, firstFit, installedDigest, displaced, passOn, writePointer, discardIfEmpty, discard, next, drop, movePointerFirst, collectLocked, otherPrograms, keepUsed" {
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
            inline for (.{ "/qpk-OLD001", "/qpk-WEIGHT" }) |id| {
                const hex = try fetcher.sha256Path(std.testing.allocator, root ++ id ++ "/store");
                const digest = try manifest.formatTreeDigestV2(std.testing.allocator, &hex);
                defer std.testing.allocator.free(digest);
                try dir.writeFile(io_in, .{ .sub_path = root ++ id ++ "/digest", .data = digest });
            }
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
        // The same with a good pointer: the lock of qpk-WEIGHT does not name "w", so the one before it fits.
        try cwd.writeFile(io, .{ .sub_path = live ++ "/" ++ pointer_name, .data = "qpk-WEIGHT" });
        try displaced(gpa, io, "stage", Project.unfinished);
        try Project.expectPointer(io, cwd, "stage/" ++ pointer_name, "qpk-OLD001");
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
                const slot = try next(arena.allocator());
                try std.testing.expectEqualStrings(root ++ "/qpk-WEIGHT", slot.?);

                const b = arena.allocator();
                const old_slot = root ++ "/qpk-OLD001";
                var why: []const u8 = "";
                const read = (try ownLock(b, old_slot ++ "/store", &why)).?;
                _ = try ownSection(b, old_slot ++ "/store", &read.lock, &why);
                const digest = try digestOf(b, old_slot ++ "/store", &why);
                try std.testing.expectEqualStrings(&digest, (try recorded(b, old_slot, &why)).digest);
                _ = try slotFit(b, old_slot, &why);
                try std.testing.expect(try installedDigest(b, &why) != null);
                try std.testing.expectEqualStrings("qpk-OLD001", (try firstFit(b, live, &.empty)).?);
                // A run that stopped earlier can have left its marker.
                try dir.deleteTree(io_in, root ++ "/qpk-SAME01");
                try dir.createDirPath(io_in, root ++ "/qpk-SAME01/store");
                try dir.writeFile(io_in, .{ .sub_path = root ++ "/qpk-SAME01/store/" ++ lock_name, .data = "version: 4\nsections: {}\n" });
                try std.testing.expect((try inspect(b, root ++ "/qpk-SAME01")).keep);
                try passOn(b, io_in, "stage", root ++ "/qpk-SAME01");
                try Project.expectPointer(io_in, dir, "stage/" ++ pointer_name, "qpk-OLD001");
                try std.testing.expect(!(try inspect(b, root ++ "/qpk-SAME01")).keep);
                try discard(b, root ++ "/qpk-SAME01");
                try writePointer(b, io_in, "stage", null);
                try Project.expectPointer(io_in, dir, "stage/" ++ pointer_name, null);
                try std.testing.expectEqual(@as(?fsopen.Kind, null), try kind(b, root ++ "/qpk-SAME01"));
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
            const report = try collectLocked(a, io_in, &.{}, true);
            try std.testing.expectEqual(Report{ .eligible = 3, .kept = 3, .leftovers = 1 }, report);
            a.free((try otherPrograms(a)).?);
            {
                var used = std.heap.ArenaAllocator.init(a);
                defer used.deinit();
                const b = used.allocator();
                var held = try fsopen.openDir(b, fsopen.CWD, root ++ "/qpk-HALF01/store", .{ .source = .project, .max_bytes = 0 });
                defer held.close();
                var slots: Slots = .empty;
                for ([_][]const u8{ "qpk-HALF01", "qpk-EMPTY1" }) |id| {
                    try slots.put(b, id, .{ .path = try child(b, root, id), .parent = null, .keep = false, .published = false });
                }
                const own: i32 = @intCast(std.c.getpid());
                try keepUsed(b, io_in, &slots, &.{own}, 60_000);
                try std.testing.expect(slots.get("qpk-HALF01").?.keep);
                try std.testing.expect(!slots.get("qpk-EMPTY1").?.keep);
                // No time to look at every program.
                try keepUsed(b, io_in, &slots, &.{own}, 0);
                try std.testing.expect(slots.get("qpk-EMPTY1").?.keep);
            }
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
