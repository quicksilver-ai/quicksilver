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

pub fn run(a: std.mem.Allocator, io: std.Io, cmd: []const u8, args: []const []const u8) !void {
    const tree = std.mem.eql(u8, cmd, "tree");
    const path = std.mem.eql(u8, cmd, "path");
    if ((tree and args.len != 0) or (!tree and args.len != 1 and !(path and args.len == 3 and std.mem.eql(u8, args[1], "--from")))) return error.InvalidArgs;
    var lease = try fetcher.openReaderLease(a, io);
    defer lease.deinit();
    const bytes = try fsopen.readAlloc(a, fsopen.CWD, manifest.LOCK_FILE, .{
        .source = .project,
        .max_bytes = 4 * 1024 * 1024,
    });
    defer a.free(bytes);
    var lf = try manifest.Lockfile.parseFromYaml(a, bytes);
    defer lf.deinit();
    var pending: std.StringArrayHashMapUnmanaged(void) = .empty;
    defer pending.deinit(a);
    for (lf.entries.items) |*e| {
        if (!tree and !matches(e.name, args[0])) continue;
        if (path and args.len == 3 and !e.hasRequester(args[2])) continue;
        try pending.put(a, e.name, {});
    }
    if (!tree and pending.count() == 0) return error.UnknownDependency;
    if (path and pending.count() != 1) {
        std.debug.print("Several versions installed. Use qpk path {s} --from <parent>\n", .{args[0]});
        return error.AmbiguousDependency;
    }
    // `tree` and `why` print lockInstallPath without opening the store; only
    // `path` requires the package folder to exist as an in-store directory.
    var st_opt: ?store.Store = null;
    defer if (st_opt) |*s| s.close();
    if (path) {
        st_opt = store.Store.openOptional(a, ".", .live) catch |err| switch (err) {
            error.PathEscape => {
                std.debug.print("qpk path: store path is a symlink or wrong type\n", .{});
                return error.PathEscape;
            },
            error.IoFailed => return error.IoFailed,
            error.NotInstalled => null,
        };
    }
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
        for (e.required_by.items) |parent| {
            const origin = if (e.source == .path) " [local snapshot]" else "";
            const line = try std.fmt.allocPrint(a, "{s} -> {s}@{s}  {s}{s}\n", .{
                parent, e.name, e.version orelse "unversioned", rel_path, origin,
            });
            defer a.free(line);
            try std.Io.File.stdout().writeStreamingAll(io, line);
            if (!tree) try pending.put(a, parent, {});
        }
    }
}
