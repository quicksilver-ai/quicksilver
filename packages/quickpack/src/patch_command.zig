const std = @import("std");
const fsopen = @import("fsopen");
const activation = @import("activation.zig");
const declaration = @import("declaration.zig");
const lock_reader = @import("lock_reader.zig");
const manifest = @import("manifest.zig");
const patcher = @import("patcher.zig");
const patchsrc = @import("patchsrc.zig");
const fetcher = @import("fetcher.zig");
const store = @import("store.zig");
const target_context = @import("target_context.zig");
const eq = std.mem.eql;

fn capture(
    a: std.mem.Allocator,
    io: std.Io,
    gen: *const activation.Generation,
    m: *const manifest.Manifest,
    target_env: declaration.EnvInput,
    name: []const u8,
    target: []const u8,
    path: []const u8,
) !void {
    const policy = lock_reader.policyFor(.patch_edit);
    var lock = try lock_reader.readFromGeneration(a, gen, policy);
    defer lock.deinit();
    var tc = try target_context.resolveTargetContext(a, io, target_env, m, null, null);
    defer tc.deinit(a);
    const triple = tc.triple();
    const sec = lock.sectionFor(triple) orelse {
        std.debug.print("{s}: no lock section for {s}/{s}/{s}; run `qpk lock`\n", .{
            policy.command,
            triple.backend,
            triple.os,
            triple.arch,
        });
        return error.NoSectionForBackend;
    };
    const entry = sec.findEntry(name) orelse return error.InstallDependencyFirst;
    if (!patcher.isSafePatchTargetRel(target)) return error.InvalidPath;
    const expected_hex = try manifest.validateLockedPin(entry);
    var st = store.Store.open(a, ".", .live) catch |err| switch (err) {
        error.NotInstalled => return error.InstallDependencyFirst,
        error.PathEscape => return error.InvalidPath,
        error.IoFailed => return error.IoFailed,
    };
    defer st.close();
    var pkg = st.openPackage(entry.kind, entry.name) catch |err| switch (err) {
        error.NotInstalled => return error.InstallDependencyFirst,
        error.PathEscape => return error.InvalidPath,
        error.IoFailed => return error.IoFailed,
    };
    defer pkg.close();
    // Open the target through the package handle: every intermediate component
    // and the leaf are opened without following symlinks; depth/dot segments
    // are refused by the walker.
    const file_fd = store.openTreeRegular(a, pkg.fd, target) catch return error.InvalidPath;
    defer _ = std.c.close(file_fd);
    const hash = try fetcher.hashTreeFd(a, pkg.fd);
    if (!std.ascii.eqlIgnoreCase(expected_hex, &hash)) return error.ModifiedInstallation;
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
    if (fsopen.statNoFollow(a, parent_dir.fd, leaf)) |_| {
        return error.PathAlreadyExists;
    } else |err| switch (err) {
        fsopen.Error.NotFound => {},
        fsopen.Error.OutOfMemory => return error.OutOfMemory,
        else => return error.InvalidPath,
    }
    fsopen.replaceFile(a, parent_dir.fd, leaf, content, .{
        .source = .project,
        .max_bytes = 0,
    }) catch |err| switch (err) {
        fsopen.Error.OutOfMemory => return error.OutOfMemory,
        fsopen.Error.IsSymlink, fsopen.Error.PathEscape, fsopen.Error.NotDir, fsopen.Error.NotRegular => return error.InvalidPath,
        else => return error.IoFailed,
    };
}

pub const Op = enum { list, edit, add, remove };

// Returns true only for manifest mutations. Neither the store nor upstream is edited.
pub fn run(a: std.mem.Allocator, io: std.Io, gen: *const activation.Generation, m: *manifest.Manifest, op: Op, name: []const u8, target_or_path: ?[]const u8, target_env: declaration.EnvInput) !bool {
    if (!manifest.isSafeName(name)) return error.InvalidArgs;
    const dep = m.findDep(name) orelse return error.UnknownDependency;
    const refs = &dep.patches;
    if (op == .list) {
        for (refs.items) |ref| std.debug.print("{s} -> {s}\n", .{ ref.path, ref.replace orelse "unified diff" });
        return false;
    }
    const arg_path = target_or_path orelse return error.InvalidArgs;
    if (!patcher.isSafePatchTargetRel(arg_path)) return error.InvalidArgs;
    const edit = op == .edit;
    const remove = op == .remove;
    const path = if (edit) try std.fmt.allocPrint(a, "patches/{s}/{s}", .{ name, arg_path }) else try a.dupe(u8, arg_path);
    defer a.free(path);
    for (refs.items, 0..) |ref, i| {
        if (!eq(u8, ref.path, path)) continue;
        if (remove) {
            var old = refs.orderedRemove(i);
            old.deinit(a);
            return true;
        }
        std.debug.print("Patch already registered at {s}. Edit it and run qpk install {s}\n", .{ path, name });
        return false;
    }
    if (remove) return error.UnknownPatch;
    try patcher.validateTargetContained(a, ".", path);
    if (edit) {
        try capture(a, io, gen, m, target_env, name, arg_path, path);
        std.debug.print("Edit {s}, then run qpk install {s}\n", .{ path, name });
    } else {
        var src = try patchsrc.read(a, fsopen.CWD, path);
        src.deinit(a);
    }
    const owned = try a.dupe(u8, path);
    errdefer a.free(owned);
    const replacement = if (edit) try a.dupe(u8, arg_path) else null;
    errdefer if (replacement) |r| a.free(r);
    try refs.append(a, .{ .path = owned, .replace = replacement });
    return true;
}
