const std = @import("std");
const fsopen = @import("fsopen");
const manifest = @import("manifest.zig");
const patcher = @import("patcher.zig");
const fetcher = @import("fetcher.zig");
const store = @import("store.zig");
const eq = std.mem.eql;

fn capture(a: std.mem.Allocator, io: std.Io, name: []const u8, target: []const u8, path: []const u8) !void {
    _ = io;
    const bytes = fsopen.readAlloc(a, fsopen.CWD, manifest.LOCK_FILE, .{
        .source = .project,
        .max_bytes = 4 * 1024 * 1024,
    }) catch |err| switch (err) {
        fsopen.Error.OutOfMemory => return error.OutOfMemory,
        fsopen.Error.NotFound => return error.InstallDependencyFirst,
        fsopen.Error.IsSymlink, fsopen.Error.PathEscape, fsopen.Error.NotDir, fsopen.Error.NotRegular => return error.InvalidPath,
        fsopen.Error.TooLarge => return error.FileTooBig,
        else => return error.IoFailed,
    };
    defer a.free(bytes);
    var lock = try manifest.Lockfile.parseFromYaml(a, bytes);
    defer lock.deinit();
    const entry = lock.findEntry(name) orelse return error.InstallDependencyFirst;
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

// Returns true only for manifest mutations. Neither the store nor upstream is edited.
pub fn run(a: std.mem.Allocator, io: std.Io, m: *manifest.Manifest, args: []const []const u8) !bool {
    if (args.len < 2 or !manifest.isSafeName(args[1])) return error.InvalidArgs;
    const op = args[0];
    const name = args[1];
    const dep = m.findDep(name) orelse return error.UnknownDependency;
    const refs = &dep.patches;
    if (eq(u8, op, "list") and args.len == 2) {
        for (refs.items) |ref| std.debug.print("{s} -> {s}\n", .{ ref.path, ref.replace orelse "unified diff" });
        return false;
    }
    const edit = eq(u8, op, "edit");
    const remove = eq(u8, op, "remove");
    if (!edit and !remove and !eq(u8, op, "add")) return error.InvalidArgs;
    if (args.len != 3 or !patcher.isSafePatchTargetRel(args[2])) return error.InvalidArgs;
    const path = if (edit) try std.fmt.allocPrint(a, "patches/{s}/{s}", .{ name, args[2] }) else try a.dupe(u8, args[2]);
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
        try capture(a, io, name, args[2], path);
        std.debug.print("Edit {s}, then run qpk install {s}\n", .{ path, name });
    } else {
        var file = try fsopen.openFile(a, fsopen.CWD, path, .{
            .source = .field,
            .max_bytes = 16 * 1024 * 1024,
        });
        file.close();
    }
    const owned = try a.dupe(u8, path);
    errdefer a.free(owned);
    const replacement = if (edit) try a.dupe(u8, args[2]) else null;
    errdefer if (replacement) |r| a.free(r);
    try refs.append(a, .{ .path = owned, .replace = replacement });
    return true;
}
