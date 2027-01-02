//! Single owner for reading and parsing `quickpack.lock` across every `qpk` command.
//!
//! Enforces one error set, one diagnostic format per error, per-command missing-lock
//! policy (D2), and one legacy v1/v2/v3 lockfile policy table (D1).
const std = @import("std");
const fsopen = @import("fsopen");
const command_text = @import("command_text.zig");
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

/// A text with commands in it. The policy table keeps them apart until the invocation is known.
pub const Remedy = struct {
    before: []const u8 = "",
    first: ?command_text.Command = null,
    after: []const u8 = "",
};

const Said = struct {
    remedy: Remedy,
    invocation: command_text.Invocation,

    pub fn format(self: Said, w: *std.Io.Writer) std.Io.Writer.Error!void {
        try w.writeAll(self.remedy.before);
        if (self.remedy.first) |one| try w.print("{f}", .{self.invocation.textOf(&.{one})});
        try w.writeAll(self.remedy.after);
    }
};

pub const Policy = struct {
    /// Starts each message. Empty: no message, because the caller says what is wrong.
    command: []const u8,
    /// Whose lock it is, and the options of the command, for the commands in a message (#2090).
    invocation: command_text.Invocation,
    missing: MissingPolicy,
    missing_hint: Remedy = .{},
    /// Policy for legacy v1/v2/v3 lockfiles (`lf.isLegacy()`).
    legacy_v1: LegacyPolicy,
    /// Policy for earlier per-device v4 lockfiles (`error.LockFromEarlierQpk`, #953 R1).
    earlier_v4: EarlierV4Policy = .refuse,
    /// Policy for triple-keyed v4 lockfiles migrating to portable v5 (#1272).
    v4: V4Policy = .refuse,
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
pub fn policyFor(cmd: Command, invocation: command_text.Invocation) Policy {
    return switch (cmd) {
        .install => .{ .command = "qpk install", .invocation = invocation, .missing = .empty, .legacy_v1 = .refuse, .earlier_v4 = .rewrite, .v4 = .rewrite },
        .install_locked => .{ .command = "qpk install", .invocation = invocation, .missing = .refuse, .legacy_v1 = .refuse, .earlier_v4 = .refuse, .v4 = .refuse },
        .approve => .{ .command = "qpk approve", .invocation = invocation, .missing = .empty, .legacy_v1 = .refuse, .earlier_v4 = .refuse, .v4 = .refuse },
        .lock => .{ .command = "qpk lock", .invocation = invocation, .missing = .empty, .legacy_v1 = .allow, .earlier_v4 = .rewrite, .v4 = .rewrite },
        .update => .{ .command = "qpk update", .invocation = invocation, .missing = .refuse, .legacy_v1 = .allow, .earlier_v4 = .rewrite, .v4 = .rewrite },
        .add => .{ .command = "qpk add", .invocation = invocation, .missing = .empty, .legacy_v1 = .refuse, .earlier_v4 = .rewrite, .v4 = .rewrite },
        .remove => .{ .command = "qpk remove", .invocation = invocation, .missing = .empty, .legacy_v1 = .refuse, .earlier_v4 = .rewrite, .v4 = .rewrite },
        .verify => .{ .command = "qpk verify", .invocation = invocation, .missing = .refuse, .missing_hint = .{ .before = " (run ", .first = .{ .id = .install }, .after = " first)" }, .legacy_v1 = .refuse, .earlier_v4 = .refuse, .v4 = .refuse },
        .scan => .{ .command = "qpk scan", .invocation = invocation, .missing = .empty, .legacy_v1 = .refuse, .earlier_v4 = .refuse, .v4 = .refuse },
        .publish => .{ .command = "qpk publish", .invocation = invocation, .missing = .empty, .legacy_v1 = .refuse, .earlier_v4 = .refuse, .v4 = .refuse },
        .resolve => .{ .command = "qpk resolve", .invocation = invocation, .missing = .empty, .legacy_v1 = .allow, .earlier_v4 = .refuse, .v4 = .allow },
        .run => .{ .command = "qpk run", .invocation = invocation, .missing = .empty, .legacy_v1 = .refuse, .earlier_v4 = .refuse, .v4 = .refuse },
        .tree => .{ .command = "qpk tree", .invocation = invocation, .missing = .empty, .legacy_v1 = .allow, .earlier_v4 = .refuse, .v4 = .allow },
        .why => .{ .command = "qpk why", .invocation = invocation, .missing = .empty, .legacy_v1 = .allow, .earlier_v4 = .refuse, .v4 = .allow },
        .path => .{ .command = "qpk path", .invocation = invocation, .missing = .empty, .legacy_v1 = .allow, .earlier_v4 = .refuse, .v4 = .allow },
        .list => .{ .command = "qpk list", .invocation = invocation, .missing = .empty, .legacy_v1 = .allow, .earlier_v4 = .refuse, .v4 = .allow },
        .licenses => .{ .command = "qpk licenses", .invocation = invocation, .missing = .empty, .legacy_v1 = .allow, .earlier_v4 = .refuse, .v4 = .allow },
        .notices => .{ .command = "qpk notices", .invocation = invocation, .missing = .empty, .legacy_v1 = .allow, .earlier_v4 = .refuse, .v4 = .allow },
        .citations => .{ .command = "qpk citations", .invocation = invocation, .missing = .empty, .legacy_v1 = .allow, .earlier_v4 = .refuse, .v4 = .allow },
        .patch_edit => .{ .command = "qpk patch edit", .invocation = invocation, .missing = .refuse, .missing_hint = .{ .before = " (install the dependency first)" }, .legacy_v1 = .refuse, .earlier_v4 = .refuse, .v4 = .refuse },
        // For the lock of an older version. `history.slotFit` turns each error into a reason.
        .rollback => .{ .command = "", .invocation = invocation, .missing = .empty, .legacy_v1 = .allow, .earlier_v4 = .refuse, .v4 = .refuse },
    };
}

/// Prints the canonical one-line migration notice when a mutating command rewrites a v4 lockfile to v5 (#1272).
pub fn printV4MigrationNotice(lf: *const manifest.Lockfile) void {
    if (!lf.v4_lock) return;
    std.debug.print("qpk: migrated {s} from v4 to v5\n", .{manifest.LOCK_FILE});
}

/// Prints the canonical R1 rewrite notice when a writer dropped sections written
/// by an earlier per-device qpk (#953 R1).
pub fn printEarlierV4RewriteNotice(lf: *const manifest.Lockfile, current_triple_key: []const u8, invocation: command_text.Invocation) void {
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
        std.debug.print("); run {f} for each other backend you use\n", .{invocation.withDevice("<profile>").textOf(&.{.{ .id = .lock }})});
    } else {
        std.debug.print("rewrote {s}: dropped {d} sections written by an earlier qpk\n", .{ manifest.LOCK_FILE, dropped });
    }
}

/// Refuses a legacy v1/v2/v3 `Lockfile` with `error.LegacyLockfile` and the single
/// canonical diagnostic (silent when `command` is empty).
pub fn requireCurrentVersion(lf: *const manifest.Lockfile, command: []const u8, display: []const u8, invocation: command_text.Invocation) error{LegacyLockfile}!void {
    const ver = lf.legacy_version orelse return;
    if (command.len > 0) {
        std.debug.print("{s}: {s}: legacy v{d} lockfile; run {f} to migrate the v{d} lock\n", .{
            command,
            display,
            ver,
            invocation.textOf(&.{.{ .id = .lock }}),
            ver,
        });
    }
    return error.LegacyLockfile;
}

/// What is wrong with the pin of an entry of `quickpack.lock`, and what to do. Nothing for a digest
/// with a bad form: reading the file refuses it before.
const BadPin = struct {
    entry: *const manifest.LockEntry,
    err: manifest.PinError,
    invocation: command_text.Invocation,

    pub fn format(self: BadPin, w: *std.Io.Writer) std.Io.Writer.Error!void {
        const name = self.entry.name;
        switch (self.err) {
            error.LegacyDigest => try w.print("qpk: legacy v1 tree digest for '{s}'", .{name}),
            error.UnpinnedLockEntry => if (self.entry.commit) |commit|
                try w.print("qpk: locked dependency '{s}' has non-immutable commit '{s}'", .{ name, commit })
            else
                try w.print("qpk: locked dependency '{s}' is missing a full commit SHA", .{name}),
            error.UnsupportedDigestAlgorithm, error.InvalidLockfile => return,
        }
        try w.print("; run {f} to refresh {s}\n", .{ self.invocation.textOf(&.{.{ .id = .lock }}), manifest.LOCK_FILE });
    }
};

/// `manifest.validateLockedPin` for an entry of `quickpack.lock`, with the message for that file. Not
/// for a lock inside a store, and not for `qpk lock`, which makes such an entry new.
pub fn requirePin(entry: *const manifest.LockEntry, invocation: command_text.Invocation) manifest.PinError![]const u8 {
    return manifest.validateLockedPin(entry) catch |err| {
        std.debug.print("{f}", .{BadPin{ .entry = entry, .err = err, .invocation = invocation }});
        return err;
    };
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
        try w.print("; restore an earlier version of the file, or remove it and run {f}, which selects all versions again", .{self.where.invocation.textOf(&.{.{ .id = .lock }})});
    }
};

fn parseBytesWithDisplay(a: Allocator, bytes: []const u8, display: []const u8, p: Policy) Error!manifest.Lockfile {
    var where: manifest.LockDiagnostic = .{ .invocation = p.invocation };
    var lf = manifest.Lockfile.decodeForReaderPolicy(a, bytes, p.earlier_v4 == .rewrite, &where) catch |err| {
        if (err == error.OutOfMemory) return error.OutOfMemory;
        if (err == error.LegacyLockfile) {
            if (p.command.len > 0) {
                std.debug.print("{s}: {s}: legacy lockfile encoding; run {f} to migrate\n", .{ p.command, display, p.invocation.textOf(&.{.{ .id = .lock }}) });
            }
            return error.LegacyLockfile;
        }
        if (err == error.LockFromEarlierQpk) {
            if (p.command.len > 0) {
                std.debug.print("{s}: {s} was written by an earlier qpk (per-device sections); run {f} to rewrite it\n", .{ p.command, display, p.invocation.textOf(&.{.{ .id = .lock }}) });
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
        try requireCurrentVersion(&lf, p.command, display, p.invocation);
    }
    if (lf.v4_lock and p.v4 == .refuse) {
        if (p.command.len > 0) {
            std.debug.print("{s}: {s} is a v4 lockfile; run {f} or {f} to migrate to v5\n", .{ p.command, display, p.invocation.textOf(&.{.{ .id = .lock }}), p.invocation.textOf(&.{.{ .id = .install }}) });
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
            std.debug.print("{s}: '{s}' not found{f}\n", .{ p.command, display, Said{ .remedy = p.missing_hint, .invocation = p.invocation } });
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
                std.debug.print("{s}: '{s}' not found{f}\n", .{ p.command, path, Said{ .remedy = p.missing_hint, .invocation = p.invocation } });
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
            std.debug.print("{s}: '{s}' not found{f}\n", .{ p.command, path, Said{ .remedy = p.missing_hint, .invocation = p.invocation } });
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
        var where: manifest.LockDiagnostic = .{ .invocation = .{ .scope = .project } };
        if (manifest.Lockfile.decodeForReaderPolicy(a, case[0], false, &where)) |lf| {
            var got = lf;
            got.deinit();
            return error.TestUnexpectedResult;
        } else |_| {}
        try std.testing.expectFmt(case[1], "{f}", .{Malformed{ .where = &where, .bytes = case[0] }});
    }
}

test "lock_reader: a bad pin of quickpack.lock names the entry and the command" {
    const hex = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
    var digest = hex.*;
    var short = "abc".*;
    var name = "demo".*;
    var resolved = "git+https://github.com/acme/demo.git".*;
    var entry: manifest.LockEntry = .{ .name = &name, .kind = .lib, .source = .github, .resolved = &resolved, .sha256 = &digest };
    const end = "; run `qpk lock` to refresh quickpack.lock\n";
    const project: command_text.Invocation = .{ .scope = .project };
    try std.testing.expectError(error.LegacyDigest, requirePin(&entry, project));
    try std.testing.expectFmt("qpk: legacy v1 tree digest for 'demo'" ++ end, "{f}", .{BadPin{ .entry = &entry, .err = error.LegacyDigest, .invocation = project }});

    var v2 = (manifest.TREE_DIGEST_PREFIX ++ hex).*;
    entry.sha256 = &v2;
    try std.testing.expectError(error.UnpinnedLockEntry, requirePin(&entry, project));
    const pin: BadPin = .{ .entry = &entry, .err = error.UnpinnedLockEntry, .invocation = project };
    try std.testing.expectFmt("qpk: locked dependency 'demo' is missing a full commit SHA" ++ end, "{f}", .{pin});
    entry.commit = &short;
    try std.testing.expectFmt("qpk: locked dependency 'demo' has non-immutable commit 'abc'" ++ end, "{f}", .{pin});

    var commit: [40]u8 = @splat('b');
    entry.commit = &commit;
    try std.testing.expectEqualStrings(hex, try requirePin(&entry, .project));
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
        .invocation = .{ .scope = null },
        .missing = .empty,
        .legacy_v1 = .refuse,
    }));
    try std.testing.expectError(error.LegacyLockfile, parseBytes(a, v2, .{
        .command = "",
        .invocation = .{ .scope = null },
        .missing = .empty,
        .legacy_v1 = .refuse,
    }));
    try std.testing.expectError(error.LegacyLockfile, parseBytes(a, v3, .{
        .command = "",
        .invocation = .{ .scope = null },
        .missing = .empty,
        .legacy_v1 = .refuse,
    }));

    var lf_v1 = try parseBytes(a, v1, .{
        .command = "",
        .invocation = .{ .scope = null },
        .missing = .empty,
        .legacy_v1 = .allow,
    });
    defer lf_v1.deinit();
    try std.testing.expectEqual(@as(?u8, 1), lf_v1.legacy_version);

    var lf_v3 = try parseBytes(a, v3, .{
        .command = "",
        .invocation = .{ .scope = null },
        .missing = .empty,
        .legacy_v1 = .allow,
    });
    defer lf_v3.deinit();
    try std.testing.expectEqual(@as(?u8, 3), lf_v3.legacy_version);

    try std.testing.expectError(error.LegacyLockfile, parseBytes(a, v4, .{
        .command = "",
        .invocation = .{ .scope = null },
        .missing = .empty,
        .legacy_v1 = .refuse,
        .v4 = .refuse,
    }));

    var lf_v4_allow = try parseBytes(a, v4, .{
        .command = "",
        .invocation = .{ .scope = null },
        .missing = .empty,
        .legacy_v1 = .refuse,
        .v4 = .allow,
    });
    defer lf_v4_allow.deinit();
    try std.testing.expect(!lf_v4_allow.isLegacy());
    try std.testing.expect(lf_v4_allow.v4_lock);

    var lf_v4_rw = try parseBytes(a, v4, policyFor(.install, null));
    defer lf_v4_rw.deinit();
    try std.testing.expect(lf_v4_rw.v4_lock);
    try std.testing.expectError(error.LegacyLockfile, parseBytes(a, v4, policyFor(.verify, null)));
    try std.testing.expectError(error.LegacyLockfile, parseBytes(a, v4, policyFor(.install_locked, null)));
    try std.testing.expectError(error.LegacyLockfile, parseBytes(a, v4, policyFor(.run, null)));
    try std.testing.expectError(error.LegacyLockfile, parseBytes(a, v4, policyFor(.rollback, null)));

    var lf_v5 = try parseBytes(a, v5, .{
        .command = "",
        .invocation = .{ .scope = null },
        .missing = .empty,
        .legacy_v1 = .refuse,
        .v4 = .refuse,
    });
    defer lf_v5.deinit();
    try std.testing.expect(!lf_v5.isLegacy());
    try std.testing.expect(!lf_v5.v4_lock);

    try std.testing.expectError(error.LockfileMalformed, parseBytes(a, "version: 99\npackages: {}\n", .{
        .command = "",
        .invocation = .{ .scope = null },
        .missing = .empty,
        .legacy_v1 = .allow,
    }));
}
