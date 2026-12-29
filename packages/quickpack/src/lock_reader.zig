//! Single owner for reading and parsing `quickpack.lock` across every `qpk` command.
//!
//! Enforces one error set, one diagnostic format per error, per-command missing-lock
//! policy (D2), and one legacy v1/v2/v3 lockfile policy table (D1).
const std = @import("std");
const fsopen = @import("fsopen");
const manifest = @import("manifest.zig");
const Allocator = std.mem.Allocator;

pub const Error = error{
    OutOfMemory,
    LockfileNotFound,
    LockfileIsDirectory,
    LockfileUnreadable,
    LockfileMalformed,
    LegacyLockfile,
    LockFromEarlierQpk,
};

pub const MissingPolicy = enum { empty, refuse };
pub const LegacyPolicy = enum { allow, refuse };
pub const EarlierV4Policy = enum { refuse, rewrite };
pub const V4Policy = enum { allow, refuse, rewrite };

pub const Policy = struct {
    command: []const u8,
    missing: MissingPolicy,
    missing_hint: []const u8 = "",
    /// Policy for legacy v1/v2/v3 lockfiles (`lf.isLegacy()`).
    legacy_v1: LegacyPolicy,
    /// Policy for earlier per-device v4 lockfiles (`error.LockFromEarlierQpk`, #953 R1).
    earlier_v4: EarlierV4Policy = .refuse,
    /// Optional custom diagnostic when `earlier_v4 == .refuse` rejects a lockfile.
    earlier_v4_message: ?[]const u8 = null,
    /// Policy for triple-keyed v4 lockfiles migrating to portable v5 (#1272).
    v4: V4Policy = .refuse,
    /// Optional custom diagnostic when `v4 == .refuse` rejects a v4 lockfile.
    v4_message: ?[]const u8 = null,
};

pub const Read = struct {
    lock: manifest.Lockfile,
    bytes: []u8,

    pub fn deinit(self: *Read, a: Allocator) void {
        self.lock.deinit();
        if (self.bytes.len > 0) a.free(self.bytes);
    }

    pub fn wasPresent(self: *const Read) bool {
        return self.bytes.len > 0;
    }
};

pub const GenerationRead = struct {
    lock: manifest.Lockfile,
    bytes: ?[]const u8,

    pub fn deinit(self: *GenerationRead) void {
        self.lock.deinit();
    }
};

pub const Command = enum {
    install,
    install_locked,
    approve,
    lock,
    update,
    add,
    remove,
    verify,
    scan,
    publish,
    resolve,
    run,
    tree,
    why,
    path,
    list,
    licenses,
    notices,
    citations,
    patch_edit,
    rollback,
};

/// Single policy table declaring each command's missing-lock policy (D2),
/// legacy v1/v2/v3 lockfile policy (D1), earlier per-device v4 policy (#953 R1),
/// and triple-keyed v4 -> v5 migration policy (#1272).
pub fn policyFor(cmd: Command) Policy {
    return switch (cmd) {
        .install => .{ .command = "qpk install", .missing = .empty, .legacy_v1 = .refuse, .earlier_v4 = .rewrite, .v4 = .rewrite },
        .install_locked => .{ .command = "qpk install", .missing = .refuse, .legacy_v1 = .refuse, .earlier_v4 = .refuse, .v4 = .refuse },
        .approve => .{ .command = "qpk approve", .missing = .empty, .legacy_v1 = .refuse, .earlier_v4 = .refuse, .v4 = .refuse },
        .lock => .{ .command = "qpk lock", .missing = .empty, .legacy_v1 = .allow, .earlier_v4 = .rewrite, .v4 = .rewrite },
        .update => .{ .command = "qpk update", .missing = .refuse, .legacy_v1 = .allow, .earlier_v4 = .rewrite, .v4 = .rewrite },
        .add => .{ .command = "qpk add", .missing = .empty, .legacy_v1 = .refuse, .earlier_v4 = .rewrite, .v4 = .rewrite },
        .remove => .{ .command = "qpk remove", .missing = .empty, .legacy_v1 = .refuse, .earlier_v4 = .rewrite, .v4 = .rewrite },
        .verify => .{ .command = "qpk verify", .missing = .refuse, .missing_hint = " (run `qpk install` first)", .legacy_v1 = .refuse, .earlier_v4 = .refuse, .v4 = .refuse },
        .scan => .{ .command = "qpk scan", .missing = .empty, .legacy_v1 = .refuse, .earlier_v4 = .refuse, .v4 = .refuse },
        .publish => .{ .command = "qpk publish", .missing = .empty, .legacy_v1 = .refuse, .earlier_v4 = .refuse, .v4 = .refuse },
        .resolve => .{ .command = "qpk resolve", .missing = .empty, .legacy_v1 = .allow, .earlier_v4 = .refuse, .v4 = .allow },
        .run => .{ .command = "qpk run", .missing = .empty, .legacy_v1 = .refuse, .earlier_v4 = .refuse, .v4 = .refuse },
        .tree => .{ .command = "qpk tree", .missing = .empty, .legacy_v1 = .allow, .earlier_v4 = .refuse, .v4 = .allow },
        .why => .{ .command = "qpk why", .missing = .empty, .legacy_v1 = .allow, .earlier_v4 = .refuse, .v4 = .allow },
        .path => .{ .command = "qpk path", .missing = .empty, .legacy_v1 = .allow, .earlier_v4 = .refuse, .v4 = .allow },
        .list => .{ .command = "qpk list", .missing = .empty, .legacy_v1 = .allow, .earlier_v4 = .refuse, .v4 = .allow },
        .licenses => .{ .command = "qpk licenses", .missing = .empty, .legacy_v1 = .allow, .earlier_v4 = .refuse, .v4 = .allow },
        .notices => .{ .command = "qpk notices", .missing = .empty, .legacy_v1 = .allow, .earlier_v4 = .refuse, .v4 = .allow },
        .citations => .{ .command = "qpk citations", .missing = .empty, .legacy_v1 = .allow, .earlier_v4 = .refuse, .v4 = .allow },
        .patch_edit => .{ .command = "qpk patch edit", .missing = .refuse, .missing_hint = " (install the dependency first)", .legacy_v1 = .refuse, .earlier_v4 = .refuse, .v4 = .refuse },
        .rollback => .{
            .command = "qpk rollback",
            .missing = .empty,
            .legacy_v1 = .allow,
            .earlier_v4 = .refuse,
            .earlier_v4_message = "this history slot holds a lock from an earlier qpk (per-device sections); run `qpk lock` instead of rolling back to it",
            .v4 = .refuse,
            .v4_message = "this history slot holds a v4 lockfile; run `qpk lock` or `qpk install` instead of rolling back to it",
        },
    };
}

/// Prints the canonical one-line migration notice when a mutating command rewrites a v4 lockfile to v5 (#1272).
pub fn printV4MigrationNotice(lf: *const manifest.Lockfile) void {
    if (!lf.v4_lock) return;
    std.debug.print("qpk: migrated {s} from v4 to v5\n", .{manifest.LOCK_FILE});
}

/// Prints the canonical R1 rewrite notice when a writer dropped sections written
/// by an earlier per-device qpk (#953 R1).
pub fn printEarlierV4RewriteNotice(lf: *const manifest.Lockfile, current_triple_key: []const u8) void {
    const dropped = lf.earlier_v4_dropped_sections;
    if (dropped == 0) return;
    var other_count: usize = 0;
    for (lf.earlier_v4_dropped_triples.items) |t| {
        if (!std.mem.eql(u8, t, current_triple_key)) other_count += 1;
    }
    if (other_count > 0) {
        std.debug.print("rewrote {s}: dropped {d} sections written by an earlier qpk (including ", .{ manifest.LOCK_FILE, dropped });
        var printed: usize = 0;
        for (lf.earlier_v4_dropped_triples.items) |t| {
            if (std.mem.eql(u8, t, current_triple_key)) continue;
            if (printed > 0) std.debug.print(", ", .{});
            std.debug.print("{s}", .{t});
            printed += 1;
        }
        std.debug.print("); run `qpk lock --device <profile>` for each other backend you use\n", .{});
    } else {
        std.debug.print("rewrote {s}: dropped {d} sections written by an earlier qpk\n", .{ manifest.LOCK_FILE, dropped });
    }
}

/// Refuses a legacy v1/v2/v3 `Lockfile` with `error.LegacyLockfile` and the single
/// canonical diagnostic (silent when `command` is empty).
pub fn requireCurrentVersion(lf: *const manifest.Lockfile, command: []const u8, display: []const u8) error{LegacyLockfile}!void {
    const ver = lf.legacy_version orelse return;
    if (command.len > 0) {
        std.debug.print("{s}: {s}: legacy v{d} lockfile; run `qpk lock` to migrate the v{d} lock\n", .{
            command,
            display,
            ver,
            ver,
        });
    }
    return error.LegacyLockfile;
}

fn mapReadError(
    a: Allocator,
    dir_fd: fsopen.Fd,
    rel_path: []const u8,
    display_path: []const u8,
    command: []const u8,
    err: fsopen.Error,
) Error {
    return switch (err) {
        fsopen.Error.OutOfMemory => error.OutOfMemory,
        fsopen.Error.NotRegular => {
            const is_dir = (fsopen.statOptional(a, dir_fd, rel_path, .{
                .source = .project,
                .max_bytes = 0,
            }, .directory) catch null) != null;
            if (is_dir) {
                if (command.len > 0) {
                    std.debug.print("{s}: cannot read {s} (is a directory, expected a lockfile)\n", .{ command, display_path });
                }
                return error.LockfileIsDirectory;
            }
            if (command.len > 0) {
                std.debug.print("{s}: cannot read {s} (unreadable: unexpected file type)\n", .{ command, display_path });
            }
            return error.LockfileUnreadable;
        },
        else => {
            if (command.len > 0) {
                std.debug.print("{s}: cannot read {s} (unreadable: {s})\n", .{ command, display_path, @errorName(err) });
            }
            return error.LockfileUnreadable;
        },
    };
}

/// The line of the first conflict marker of Git in `bytes`, or null.
fn conflictLine(bytes: []const u8) ?usize {
    var lines = std.mem.splitScalar(u8, bytes, '\n');
    var number: usize = 1;
    while (lines.next()) |line| : (number += 1) {
        if (std.mem.startsWith(u8, line, "<<<<<<< ")) return number;
    }
    return null;
}

/// The end of the message about a lock that qpk cannot read: the place, and what to do.
const Malformed = struct {
    where: *const manifest.LockDiagnostic,
    bytes: []const u8,

    pub fn format(self: Malformed, w: *std.Io.Writer) std.Io.Writer.Error!void {
        if (self.where.newer) return;
        if (conflictLine(self.bytes)) |line| {
            return w.print(": line {d} is a conflict marker of Git; resolve the conflict and try again", .{line});
        }
        const at = &self.where.at;
        if (at.line > 0) {
            try w.print(": line {d}", .{at.line});
        } else if (self.where.entry_line > 0) {
            try w.print(": in the entry at line {d}", .{self.where.entry_line});
        }
        if (at.line > 0) if (at.keyName()) |key| try w.print(", key '{f}'", .{manifest.ScreenText{ .text = key }});
        if (self.where.package()) |name| try w.print(", package '{f}'", .{manifest.ScreenText{ .text = name }});
        if (at.detail.len > 0) try w.print(": {s}", .{at.detail});
        // Every command stops at such a lock, `qpk lock` too.
        try w.print("; restore an earlier version of the file, or remove it and run `qpk lock`, which selects all versions again", .{});
    }
};

fn parseBytesWithDisplay(a: Allocator, bytes: []const u8, display: []const u8, p: Policy) Error!manifest.Lockfile {
    var where: manifest.LockDiagnostic = .{};
    var lf = manifest.Lockfile.decodeForReaderPolicy(a, bytes, p.earlier_v4 == .rewrite, &where) catch |err| {
        if (err == error.OutOfMemory) return error.OutOfMemory;
        if (err == error.LegacyLockfile) {
            if (p.command.len > 0) {
                std.debug.print("{s}: {s}: legacy lockfile encoding; run `qpk lock` to migrate\n", .{ p.command, display });
            }
            return error.LegacyLockfile;
        }
        if (err == error.LockFromEarlierQpk) {
            if (p.command.len > 0) {
                if (p.earlier_v4_message) |msg| {
                    std.debug.print("{s}: {s}\n", .{ p.command, msg });
                } else {
                    std.debug.print("{s}: {s} was written by an earlier qpk (per-device sections); run `qpk lock` to rewrite it\n", .{ p.command, display });
                }
            }
            return error.LockFromEarlierQpk;
        }
        if (p.command.len > 0) {
            std.debug.print("{s}: malformed {s} ({s}){f}\n", .{ p.command, display, @errorName(err), Malformed{ .where = &where, .bytes = bytes } });
        }
        return error.LockfileMalformed;
    };
    errdefer lf.deinit();
    if (p.legacy_v1 == .refuse) {
        try requireCurrentVersion(&lf, p.command, display);
    }
    if (lf.v4_lock and p.v4 == .refuse) {
        if (p.command.len > 0) {
            if (p.v4_message) |msg| {
                std.debug.print("{s}: {s}\n", .{ p.command, msg });
            } else {
                std.debug.print("{s}: {s} is a v4 lockfile; run `qpk lock` or `qpk install` to migrate to v5\n", .{ p.command, display });
            }
        }
        return error.LegacyLockfile;
    }
    return lf;
}

/// Parses lockfile bytes (e.g. recovery or history payloads). Prints no diagnostic
/// when `p.command` is empty.
pub fn parseBytes(a: Allocator, bytes: []const u8, p: Policy) Error!manifest.Lockfile {
    return parseBytesWithDisplay(a, bytes, manifest.LOCK_FILE, p);
}

/// Reads and parses a lockfile relative to `dir_fd` via `fsopen.readOptional`
/// (`.project`, no symlinks below `dir_fd`, non-blocking, regular file only,
/// bounded by `manifest.lock_max_bytes`).
pub fn read(a: Allocator, dir_fd: fsopen.Fd, rel_path: []const u8, display: []const u8, p: Policy) Error!Read {
    const bytes_opt = fsopen.readOptional(a, dir_fd, rel_path, .{
        .source = .project,
        .max_bytes = manifest.lock_max_bytes,
    }) catch |err| {
        return mapReadError(a, dir_fd, rel_path, display, p.command, err);
    };
    const bytes = bytes_opt orelse {
        if (p.missing == .empty) {
            return .{ .lock = manifest.Lockfile.init(a), .bytes = &.{} };
        }
        if (p.command.len > 0) {
            std.debug.print("{s}: '{s}' not found{s}\n", .{ p.command, display, p.missing_hint });
        }
        return error.LockfileNotFound;
    };
    errdefer a.free(bytes);
    const lock = try parseBytesWithDisplay(a, bytes, display, p);
    return .{ .lock = lock, .bytes = bytes };
}

/// Maps an error from opening a lockfile's parent directory (used by `resolution.loadReader`).
pub fn handleParentOpenError(a: Allocator, path: []const u8, p: Policy, err: fsopen.Error) Error!manifest.Lockfile {
    return switch (err) {
        fsopen.Error.OutOfMemory => error.OutOfMemory,
        fsopen.Error.NotFound => {
            if (p.missing == .empty) return manifest.Lockfile.init(a);
            if (p.command.len > 0) {
                std.debug.print("{s}: '{s}' not found{s}\n", .{ p.command, path, p.missing_hint });
            }
            return error.LockfileNotFound;
        },
        else => {
            if (p.command.len > 0) {
                std.debug.print("{s}: cannot read {s} (unreadable: {s})\n", .{ p.command, path, @errorName(err) });
            }
            return error.LockfileUnreadable;
        },
    };
}

/// Parses the project lock bytes already recovered and read by `Generation.open`
/// or `Generation.openScanView`, returning both the parsed `Lockfile` and the
/// borrowed raw bytes slice (`null` when the lockfile was absent).
pub fn readFromGenerationWithBytes(a: Allocator, source: anytype, p: Policy) Error!GenerationRead {
    const path = source.cfg.external_target orelse manifest.LOCK_FILE;
    const bytes_opt = source.lock() catch |err| {
        return mapReadError(a, source.cfg.anchor_fd, path, path, p.command, err);
    };
    const bytes = bytes_opt orelse {
        if (p.missing == .empty) {
            return .{ .lock = manifest.Lockfile.init(a), .bytes = null };
        }
        if (p.command.len > 0) {
            std.debug.print("{s}: '{s}' not found{s}\n", .{ p.command, path, p.missing_hint });
        }
        return error.LockfileNotFound;
    };
    const lock = try parseBytesWithDisplay(a, bytes, path, p);
    return .{ .lock = lock, .bytes = bytes };
}

/// Parses the project lock bytes already recovered and read by `Generation.open`
/// or `Generation.openScanView`.
pub fn readFromGeneration(a: Allocator, source: anytype, p: Policy) Error!manifest.Lockfile {
    const res = try readFromGenerationWithBytes(a, source, p);
    return res.lock;
}

test "lock_reader: a malformed lock names the place" {
    const a = std.testing.allocator;
    const remedy = "; restore an earlier version of the file, or remove it and run `qpk lock`, which selects all versions again";
    const head = "version: 5\nsections:\n  cpu/linux/x86_64:\n    backend: cpu\n    os: linux\n    arch: x86_64\n";
    for ([_][2][]const u8{
        .{ "version: 5\nsections: {}\nextra: 1\n", ": line 3, key 'extra': unknown key" ++ remedy },
        .{ head ++ "    build_mode: wrong\n", ": line 7, key 'build_mode': this value is not allowed" ++ remedy },
        .{ head ++ "    build_mode: build\n    resolution: null\n    packages:\n      a: {}\n", ": line 10, key 'kind', package 'a': missing required key" ++ remedy },
        .{ "version: 5\n<<<<<<< HEAD\nsections: {}\n", ": line 2 is a conflict marker of Git; resolve the conflict and try again" },
        .{ "version: 99\n", "" },
    }) |case| {
        var where: manifest.LockDiagnostic = .{};
        if (manifest.Lockfile.decodeForReaderPolicy(a, case[0], false, &where)) |lf| {
            var got = lf;
            got.deinit();
            return error.TestUnexpectedResult;
        } else |_| {}
        try std.testing.expectFmt(case[1], "{f}", .{Malformed{ .where = &where, .bytes = case[0] }});
    }
}

test "lock_reader: parseBytes respects legacy_v1 policy and silent command" {
    const a = std.testing.allocator;
    const v1 = "version: 1\npackages: {}\n";
    const v2 = "version: 2\nresolution: null\npackages: {}\n";
    const v3 = "version: 3\nresolution: null\npackages: {}\n";
    const v4 = "version: 4\nsections: {}\n";
    const v5 = "version: 5\nsections: {}\n";

    try std.testing.expectError(error.LegacyLockfile, parseBytes(a, v1, .{
        .command = "",
        .missing = .empty,
        .legacy_v1 = .refuse,
    }));
    try std.testing.expectError(error.LegacyLockfile, parseBytes(a, v2, .{
        .command = "",
        .missing = .empty,
        .legacy_v1 = .refuse,
    }));
    try std.testing.expectError(error.LegacyLockfile, parseBytes(a, v3, .{
        .command = "",
        .missing = .empty,
        .legacy_v1 = .refuse,
    }));

    var lf_v1 = try parseBytes(a, v1, .{
        .command = "",
        .missing = .empty,
        .legacy_v1 = .allow,
    });
    defer lf_v1.deinit();
    try std.testing.expectEqual(@as(?u8, 1), lf_v1.legacy_version);

    var lf_v3 = try parseBytes(a, v3, .{
        .command = "",
        .missing = .empty,
        .legacy_v1 = .allow,
    });
    defer lf_v3.deinit();
    try std.testing.expectEqual(@as(?u8, 3), lf_v3.legacy_version);

    try std.testing.expectError(error.LegacyLockfile, parseBytes(a, v4, .{
        .command = "",
        .missing = .empty,
        .legacy_v1 = .refuse,
        .v4 = .refuse,
    }));

    var lf_v4_allow = try parseBytes(a, v4, .{
        .command = "",
        .missing = .empty,
        .legacy_v1 = .refuse,
        .v4 = .allow,
    });
    defer lf_v4_allow.deinit();
    try std.testing.expect(!lf_v4_allow.isLegacy());
    try std.testing.expect(lf_v4_allow.v4_lock);

    var lf_v4_rw = try parseBytes(a, v4, policyFor(.install));
    defer lf_v4_rw.deinit();
    try std.testing.expect(lf_v4_rw.v4_lock);
    try std.testing.expectError(error.LegacyLockfile, parseBytes(a, v4, policyFor(.verify)));
    try std.testing.expectError(error.LegacyLockfile, parseBytes(a, v4, policyFor(.install_locked)));
    try std.testing.expectError(error.LegacyLockfile, parseBytes(a, v4, policyFor(.run)));
    try std.testing.expectError(error.LegacyLockfile, parseBytes(a, v4, policyFor(.rollback)));

    var lf_v5 = try parseBytes(a, v5, .{
        .command = "",
        .missing = .empty,
        .legacy_v1 = .refuse,
        .v4 = .refuse,
    });
    defer lf_v5.deinit();
    try std.testing.expect(!lf_v5.isLegacy());
    try std.testing.expect(!lf_v5.v4_lock);

    try std.testing.expectError(error.LockfileMalformed, parseBytes(a, "version: 99\npackages: {}\n", .{
        .command = "",
        .missing = .empty,
        .legacy_v1 = .allow,
    }));
}
