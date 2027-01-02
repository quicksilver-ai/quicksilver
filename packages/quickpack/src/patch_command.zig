const std = @import("std");
const fsopen = @import("fsopen");
const process_scope = @import("process_scope.zig");
const activation = @import("activation.zig");
const declaration = @import("declaration.zig");
const lock_reader = @import("lock_reader.zig");
const manifest = @import("manifest.zig");
const patcher = @import("patcher.zig");
const patchsrc = @import("patchsrc.zig");
const fetcher = @import("fetcher.zig");
const receipt_mod = @import("receipt.zig");
const store = @import("store.zig");
const target_context = @import("target_context.zig");
const eq = std.mem.eql;

const CaptureOutcome = enum { created, reused };

fn capture(
    a: std.mem.Allocator,
    io: std.Io,
    gen: *const activation.Generation,
    m: *const manifest.Manifest,
    target_env: declaration.EnvInput,
    name: []const u8,
    target: []const u8,
    path: []const u8,
) !CaptureOutcome {
    const policy = lock_reader.policyFor(.patch_edit, process_scope.invocation());
    var lock = try lock_reader.readFromGeneration(a, gen, policy);
    defer lock.deinit();
    var ot = try target_context.resolveTriple(a, io, target_env, m, null, null);
    defer ot.deinit(a);
    const triple = ot.triple();
    const sec = lock.sectionFor(triple) orelse {
        std.debug.print("{s}: no lock section for {s}/{s}/{s}; run {f}\n", .{
            policy.command,
            triple.backend,
            triple.os,
            triple.arch,
            process_scope.here(&.{.{ .id = .lock }}),
        });
        return error.NoSectionForBackend;
    };
    const entry = sec.findEntry(name) orelse return error.InstallDependencyFirst;
    if (!patcher.isSafePatchTargetRel(target)) return error.InvalidPath;
    var opened_st = try store.Store.open(a, ".", .live);
    defer opened_st.deinit(a);
    const st = switch (opened_st) {
        .ok => |*s| s,
        .missing => return error.InstallDependencyFirst,
        .wrong_type => |issue| {
            std.debug.print("qpk patch: store path {s} ({s})\n", .{ issue.reason, issue.path });
            return error.InvalidPath;
        },
        .unreadable => |issue| {
            std.debug.print("qpk patch: store path {s} ({s})\n", .{ issue.reason, issue.path });
            return error.IoFailed;
        },
    };
    var opened_pkg = try st.openPackage(entry.kind, entry.name);
    defer opened_pkg.deinit(a);
    const pkg = switch (opened_pkg) {
        .ok => |*d| d,
        .missing => return error.InstallDependencyFirst,
        .wrong_type => |issue| {
            std.debug.print("qpk patch: package folder for '{s}' {s} ({s})\n", .{ entry.name, issue.reason, issue.path });
            return error.InvalidPath;
        },
        .unreadable => |issue| {
            std.debug.print("qpk patch: package folder for '{s}' {s} ({s})\n", .{ entry.name, issue.reason, issue.path });
            return error.IoFailed;
        },
    };
    var rec = receipt_mod.Receipt.readOptionalFromStoreFd(a, st.fd) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        error.PathEscape => return error.InvalidPath,
        else => return error.ModifiedInstallation,
    };
    defer rec.deinit();
    _ = try lock_reader.requirePin(entry, process_scope.invocation());
    var digest_out = try fetcher.verifyLockedDigest(a, pkg, entry, sec.key, &rec);
    defer digest_out.deinit(a);
    switch (digest_out) {
        // A patch applies to the source, which is complete without a build.
        .match, .not_built => {},
        .mismatch => return error.ModifiedInstallation,
        .wrong_type => |issue| {
            std.debug.print("qpk patch: package '{s}' {s} ({s})\n", .{ entry.name, issue.reason, issue.path });
            return error.InvalidPath;
        },
        .unreadable => |issue| {
            std.debug.print("qpk patch: package '{s}' {s} ({s})\n", .{ entry.name, issue.reason, issue.path });
            return error.IoFailed;
        },
    }
    // Open the target through the package handle: every intermediate component
    // and the leaf are opened without following symlinks; depth/dot segments
    // are refused by the walker.
    const file_fd = store.openTreeRegular(a, pkg.fd, target) catch |err| switch (err) {
        error.IoFailed => {
            std.debug.print("qpk patch: '{s}/{s}' is not readable\n", .{ pkg.path, target });
            return error.IoFailed;
        },
        else => return error.InvalidPath,
    };
    defer _ = std.c.close(file_fd);
    const content = try store.readFdAlloc(a, file_fd, 16 * 1024 * 1024);
    defer a.free(content);
    const slash = std.mem.lastIndexOfScalar(u8, path, '/') orelse return error.InvalidPath;
    const parent_rel = path[0..slash];
    const leaf = path[slash + 1 ..];
    var parent_dir = fsopen.makeDirBeneath(a, fsopen.CWD, parent_rel, .{
        .source = .project,
        .max_bytes = 0,
    }) catch |err| switch (err) {
        fsopen.Error.OutOfMemory => return error.OutOfMemory,
        fsopen.Error.IsSymlink, fsopen.Error.PathEscape, fsopen.Error.NotDir => return error.InvalidPath,
        else => return error.IoFailed,
    };
    defer parent_dir.close();
    const existing = fsopen.statOptional(a, parent_dir.fd, leaf, .{
        .source = .project,
        .max_bytes = 0,
    }, .file) catch |err| switch (err) {
        fsopen.Error.OutOfMemory => return error.OutOfMemory,
        fsopen.Error.IsSymlink, fsopen.Error.PathEscape, fsopen.Error.NotRegular => return error.InvalidPath,
        else => return error.IoFailed,
    };
    if (existing != null) {
        // Re-register a kept regular patch file (for example after `qpk patch remove`)
        // without overwriting user edits, validating it through `patchsrc.read`.
        var src = try patchsrc.read(a, fsopen.CWD, path);
        src.deinit(a);
        return .reused;
    }
    fsopen.replaceFile(a, parent_dir.fd, leaf, content, .{
        .source = .project,
        .max_bytes = 0,
    }) catch |err| switch (err) {
        fsopen.Error.OutOfMemory => return error.OutOfMemory,
        fsopen.Error.IsSymlink, fsopen.Error.PathEscape, fsopen.Error.NotDir, fsopen.Error.NotRegular => return error.InvalidPath,
        else => return error.IoFailed,
    };
    return .created;
}

pub const Op = enum { list, edit, add, remove };

pub const RunResult = struct {
    mutated: bool = false,
    /// Set only when `patch edit` created a brand-new file on disk so the caller can
    /// remove the orphan if writing `quickpack.yaml` fails (never set for pre-existing files).
    created_path: ?[]u8 = null,

    pub fn deinit(self: *RunResult, a: std.mem.Allocator) void {
        if (self.created_path) |p| a.free(p);
        self.* = .{};
    }
};

// Returns `.mutated = true` only for manifest mutations. Neither the store nor upstream is edited.
pub fn run(a: std.mem.Allocator, io: std.Io, gen: *const activation.Generation, m: *manifest.Manifest, op: Op, name: []const u8, target_or_path: ?[]const u8, target_env: declaration.EnvInput) !RunResult {
    if (!manifest.isSafeName(name)) return error.InvalidArgs;
    const dep = m.findDep(name) orelse return error.UnknownDependency;
    const refs = &dep.patches;
    if (op == .list) {
        for (refs.items) |ref| std.debug.print("{s} -> {s}\n", .{ ref.path, ref.replace orelse "unified diff" });
        return .{ .mutated = false };
    }
    const arg_path = target_or_path orelse return error.InvalidArgs;
    if (!patcher.isSafePatchTargetRel(arg_path)) return error.InvalidArgs;
    const edit = op == .edit;
    const remove = op == .remove;
    const path = if (edit) try std.fmt.allocPrint(a, "patches/{s}/{s}", .{ name, arg_path }) else try a.dupe(u8, arg_path);
    defer a.free(path);
    // The manifest could not be read again with another path.
    if (!remove and !manifest.isSafeSubdir(path)) return error.InvalidArgs;
    for (refs.items, 0..) |ref, i| {
        if (!eq(u8, ref.path, path)) continue;
        if (remove) {
            var old = refs.orderedRemove(i);
            old.deinit(a);
            return .{ .mutated = true };
        }
        std.debug.print("Patch already registered at {s}. Edit it and run {f}\n", .{ path, process_scope.here(&.{.{ .id = .install, .args = &.{name} }}).bare() });
        return .{ .mutated = false };
    }
    if (remove) return error.UnknownPatch;
    try patcher.validateTargetContained(a, ".", path);
    var created_path: ?[]u8 = null;
    errdefer if (created_path) |cp| {
        fsopen.deleteRelTreeBestEffort(a, cp);
        a.free(cp);
    };
    if (edit) {
        const outcome = try capture(a, io, gen, m, target_env, name, arg_path, path);
        switch (outcome) {
            .created => {
                created_path = try a.dupe(u8, path);
                std.debug.print("Edit {s}, then run {f}\n", .{ path, process_scope.here(&.{.{ .id = .install, .args = &.{name} }}).bare() });
            },
            .reused => {
                std.debug.print("Re-registered existing patch at {s}. Edit it and run {f}\n", .{ path, process_scope.here(&.{.{ .id = .install, .args = &.{name} }}).bare() });
            },
        }
    } else {
        var src = try patchsrc.read(a, fsopen.CWD, path);
        src.deinit(a);
    }
    const owned = try a.dupe(u8, path);
    errdefer a.free(owned);
    const replacement = if (edit) try a.dupe(u8, arg_path) else null;
    errdefer if (replacement) |r| a.free(r);
    try refs.append(a, .{ .path = owned, .replace = replacement });
    return .{ .mutated = true, .created_path = created_path };
}
