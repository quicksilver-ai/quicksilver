//! Collect unreachable project history in single-process scope.
//! Deletes every slot except those reachable from `.quickpack/.qpk-previous`,
//! pinned slots, and slots with unknown or incomplete metadata.
const std = @import("std");
const fsopen = @import("fsopen");
const activation = @import("activation.zig");
const fetcher = @import("fetcher.zig");
const store_mod = @import("store.zig");
const Allocator = std.mem.Allocator;
const history = fetcher.HISTORY_DIR;
const hf_partial_dir_name = fetcher.HF_PARTIAL_DIR_NAME;

pub const Report = struct {
    eligible: usize = 0,
    removed: usize = 0,
    kept: usize = 0,
    partials_removed: usize = 0,
};

const Slot = struct {
    path: [:0]const u8,
    parent: ?[]const u8,
    keep: bool,
    legacy_store_pin: bool = false,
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
    const st = fsopen.statNoFollow(a, fsopen.CWD, path) catch |err| switch (err) {
        fsopen.Error.NotFound => return null,
        else => return err,
    };
    return st.kind;
}

fn previousAt(a: Allocator, dir_fd: std.posix.fd_t) !?[]const u8 {
    const id_opt = fsopen.readOptional(a, dir_fd, ".qpk-previous", .{
        .source = .project,
        .max_bytes = 128,
    }) catch |err| switch (err) {
        fsopen.Error.OutOfMemory => return error.OutOfMemory,
        else => return error.InvalidHistory,
    };
    const id = id_opt orelse return null;
    if (!validId(id)) return error.InvalidHistory;
    return id;
}

fn previous(a: Allocator, store: []const u8) !?[]const u8 {
    const path = try child(a, store, ".qpk-previous");
    const id = fsopen.readAlloc(a, fsopen.CWD, path, .{
        .source = .project,
        .max_bytes = 128,
    }) catch |err| switch (err) {
        fsopen.Error.NotFound => return null,
        fsopen.Error.OutOfMemory => return error.OutOfMemory,
        else => return error.InvalidHistory,
    };
    if (!validId(id)) return error.InvalidHistory;
    return id;
}

fn protect(slots: *Slots, start: ?[]const u8) !void {
    var next = start;
    while (next) |id| {
        const slot = slots.getPtr(id) orelse return error.BrokenHistory;
        if (slot.keep) return;
        slot.keep = true;
        next = slot.parent;
    }
}

// A slot with unknown metadata, a `<slot>/.pin` marker (outside the hashed
// `store/` tree so pinning never breaks rollback digests), or an incomplete
// staging tree is retained. Only published snapshots have an embedded lock.
// After `qpk rollback` swaps a slot's `store/`, its `<slot>/.pin` stays on the
// slot and protects the generation now in that slot, and the displaced store
// can point to its own slot, so reachability starts exclusively from real
// roots, never from every predecessor reference.
fn inspect(a: Allocator, path: [:0]const u8) !Slot {
    var slot = Slot{ .path = path, .parent = null, .keep = true };
    const store = try child(a, path, "store");
    if (try kind(a, store) != .directory) return slot;
    slot.parent = try previous(a, store);
    if (try kind(a, try child(a, store, ".qpk-lock")) != .file) return slot;
    // Any entry in `<slot>/` other than `store`, `lock`, or `digest` — including
    // `<slot>/.pin` — keeps the slot retained.
    var dir = try fsopen.openDir(a, fsopen.CWD, path, .{ .source = .project, .max_bytes = 0 });
    defer dir.close();
    var it = try fsopen.iterate(a, dir.fd);
    defer it.deinit();
    while (try it.next()) |entry| {
        if (std.mem.eql(u8, entry.name, "store")) continue;
        if (entry.kind != .file or (!std.mem.eql(u8, entry.name, "lock") and
            !std.mem.eql(u8, entry.name, "digest"))) return slot;
    }
    slot.legacy_store_pin = (try kind(a, try child(a, store, ".pin"))) != null;
    slot.keep = false;
    return slot;
}

fn sweepTrashNonFatal(a: Allocator, dir_fd: fsopen.Fd) void {
    _ = activation.sweepTrash(a, dir_fd) catch |err| {
        std.debug.print("qpk gc: warning: failed to sweep trash in '{s}': {s}\n", .{ history, @errorName(err) });
    };
}

pub fn collect(allocator: Allocator, io: std.Io, dry_run: bool) !Report {
    var gen = try fetcher.openGeneration(allocator, io);
    defer gen.deinit();
    var arena = std.heap.ArenaAllocator.init(allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const ty = try kind(a, history) orelse return .{};
    if (ty != .directory) return error.InvalidHistory;

    var dir = try fsopen.openDir(a, fsopen.CWD, history, .{ .source = .project, .max_bytes = 0 });
    defer dir.close();

    // Sweep leftover `.trash-*` entries before live-store checks; sweep errors are reported, not fatal.
    if (!dry_run) sweepTrashNonFatal(a, dir.fd);

    // Sweep abandoned resumable HF partial download dirs under `.qpk-history/.partial/hf-*`
    // (safe under the exclusive project generation lock; no concurrent install is running).
    var report = Report{};
    const partial_st = try fsopen.statOptional(a, dir.fd, hf_partial_dir_name, .{
        .source = .project,
        .max_bytes = 0,
    }, .directory);
    if (partial_st != null) {
        var remaining_other: usize = 0;
        {
            var pdir = try fsopen.openDirBeneath(a, dir.fd, hf_partial_dir_name);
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
                    history,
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
    {
        var it = try fsopen.iterate(a, dir.fd);
        defer it.deinit();
        while (try it.next()) |entry| {
            if (entry.kind != .directory or !validId(entry.name)) continue;
            const id = try a.dupe(u8, entry.name);
            const path = try child(a, history, id);
            try slots.put(a, id, try inspect(a, path));
        }
    }

    // Whenever no valid `qpk-*` slot exists (missing live store or live store with no
    // `.qpk-previous`, e.g. `init` + `runtime use`), return the report with exit 0.
    if (slots.count() == 0) return report;

    // No active pointer, no safe basis for deleting history slots.
    var opened_live = try store_mod.Store.open(a, ".", .live);
    defer opened_live.deinit(a);
    const live_st = switch (opened_live) {
        .ok => |*s| s,
        .missing => |issue| {
            std.debug.print("qpk gc: store path {s} ({s})\n", .{ issue.reason, issue.path });
            return error.MissingActiveStore;
        },
        .wrong_type => |issue| {
            std.debug.print("qpk gc: store path {s} ({s})\n", .{ issue.reason, issue.path });
            return error.PathEscape;
        },
        .unreadable => |issue| {
            std.debug.print("qpk gc: store path {s} ({s})\n", .{ issue.reason, issue.path });
            return error.IoFailed;
        },
    };
    const head = try previousAt(a, live_st.fd) orelse return error.MissingActiveGeneration;
    // Complete all checks and mark every protected chain before unlinking.
    try protect(&slots, head);
    var roots = slots.iterator();
    while (roots.next()) |entry| {
        if (entry.value_ptr.keep) try protect(&slots, entry.value_ptr.parent);
    }
    var sweep = slots.iterator();
    while (sweep.next()) |entry| {
        const slot = entry.value_ptr.*;
        if (slot.keep) {
            report.kept += 1;
            continue;
        }
        report.eligible += 1;
        if (slot.legacy_store_pin) {
            std.debug.print("qpk gc: note: ignoring legacy {s}/store/.pin; pins now live at {s}/.pin\n", .{ slot.path, slot.path });
        }
        if (!dry_run) {
            try activation.checkpoint("enospc:gc-delete");
            try activation.trashSlot(a, dir.fd, entry.key_ptr.*, dir.fd);
            report.removed += 1;
        }
        std.debug.print("qpk gc: {s} {s}\n", .{ if (dry_run) "would remove" else "removed", slot.path });
    }
    if (!dry_run and report.removed > 0) sweepTrashNonFatal(a, dir.fd);
    return report;
}
