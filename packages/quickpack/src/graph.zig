//! Read only the project lock. Expand each node once, preserving all incoming
//! edges even for diamonds and cycles.
const std = @import("std");
const fsopen = @import("fsopen");
const manifest = @import("manifest.zig");
const fetcher = @import("fetcher.zig");
const store = @import("store.zig");

fn matches(slot: []const u8, name: []const u8) bool {
    return std.mem.eql(u8, slot, name) or
        (std.mem.startsWith(u8, slot, name) and std.mem.startsWith(u8, slot[name.len..], "__qpk_"));
}

pub const Mode = enum { tree, why, path };

pub fn run(a: std.mem.Allocator, io: std.Io, mode: Mode, target_name: ?[]const u8, from_parent: ?[]const u8) !void {
    const tree = mode == .tree;
    const path = mode == .path;
    if ((tree and target_name != null) or (!tree and target_name == null)) return error.InvalidArgs;
    if (!path and from_parent != null) return error.InvalidArgs;
    var gen = try fetcher.openGeneration(a, io);
    defer gen.deinit();
    if (gen.lock_read_err) |rerr| switch (rerr) {
        .is_dir => return error.IsDir,
        .unexpected_type => return error.LockfileUnreadable,
        .io => |err| return err,
    };
    const bytes = gen.lockBytes() orelse return error.FileNotFound;
    var lf = try manifest.Lockfile.parseFromYaml(a, bytes);
    defer lf.deinit();
    var pending: std.StringArrayHashMapUnmanaged(void) = .empty;
    defer pending.deinit(a);
    for (lf.entries.items) |*e| {
        if (!tree and !matches(e.name, target_name.?)) continue;
        if (path) {
            if (from_parent) |parent| {
                if (!e.hasRequesterOrRootProject(parent)) continue;
            }
        }
        try pending.put(a, e.name, {});
    }
    if (!tree and pending.count() == 0) return error.UnknownDependency;
    if (path and pending.count() != 1) {
        std.debug.print("Several versions installed. Use qpk path {s} --from <parent>\n", .{target_name.?});
        return error.AmbiguousDependency;
    }
    // `path` requires the package folder to exist as an in-store directory;
    // `tree` and `why` open the store optionally only for display versions.
    var st_opt: ?store.Store = blk_st: {
        break :blk_st store.Store.openOptional(a, ".", .live) catch |err| switch (err) {
            error.PathEscape => {
                if (path) {
                    std.debug.print("qpk path: store path is a symlink or wrong type\n", .{});
                    return error.PathEscape;
                }
                break :blk_st null;
            },
            error.IoFailed => if (path) return error.IoFailed else break :blk_st null,
            error.NotInstalled => break :blk_st null,
        };
    };
    defer if (st_opt) |*s| s.close();
    var i: usize = 0;
    while (i < pending.count()) : (i += 1) {
        const name = pending.keys()[i];
        const e = lf.findEntry(name) orelse continue;
        const rel_path = try store.lockInstallPath(a, e.kind, e.name);
        defer a.free(rel_path);
        if (path) {
            // Scripts open the printed path: require the folder to exist as an
            // in-store directory opened without following symlinks.
            var pkg = (if (st_opt) |*s| s.openPackage(e.kind, e.name) else error.NotInstalled) catch |err| switch (err) {
                error.NotInstalled => {
                    std.debug.print("qpk path: package '{s}' is not installed\n", .{e.name});
                    return error.NotInstalled;
                },
                error.PathEscape => {
                    std.debug.print("qpk path: package folder for '{s}' is a symlink or wrong type\n", .{e.name});
                    return error.PathEscape;
                },
                error.IoFailed => return error.IoFailed,
            };
            pkg.close();
            try std.Io.File.stdout().writeStreamingAll(io, rel_path);
            try std.Io.File.stdout().writeStreamingAll(io, "\n");
            return;
        }
        const st_ptr: ?*const store.Store = if (st_opt) |*s| s else null;
        const ver_opt = try e.displayVersionAlloc(a, st_ptr);
        defer if (ver_opt) |v| a.free(v);
        var seen_parents: std.StringHashMapUnmanaged(void) = .empty;
        defer seen_parents.deinit(a);
        for (e.edges.items) |edge| {
            const parent = manifest.displayFrom(edge.from);
            if ((try seen_parents.getOrPut(a, parent)).found_existing) continue;
            const origin = if (e.source == .path) " [local snapshot]" else "";
            const line = try std.fmt.allocPrint(a, "{s} -> {s}@{s}  {s}{s}\n", .{
                parent, e.name, ver_opt orelse "unversioned", rel_path, origin,
            });
            defer a.free(line);
            try std.Io.File.stdout().writeStreamingAll(io, line);
            if (!tree and !edge.isRoot()) try pending.put(a, edge.from, {});
        }
    }
}
