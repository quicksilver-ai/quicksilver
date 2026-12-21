//! Read only the project lock. Expand each node once, preserving all incoming
//! edges even for diamonds and cycles.
const std = @import("std");
const fsopen = @import("fsopen");
const lock_reader = @import("lock_reader.zig");
const manifest = @import("manifest.zig");
const fetcher = @import("fetcher.zig");
const recipe = @import("recipe.zig");
const store = @import("store.zig");

fn matches(slot: []const u8, name: []const u8) bool {
    return std.mem.eql(u8, slot, name) or
        (std.mem.startsWith(u8, slot, name) and std.mem.startsWith(u8, slot[name.len..], "__qpk_"));
}

pub const Mode = enum { tree, why, path };

pub fn run(a: std.mem.Allocator, io: std.Io, mode: Mode, target_name: ?[]const u8, from_parent: ?[]const u8, target_env: recipe.TargetEnv) !void {
    const tree = mode == .tree;
    const path = mode == .path;
    if ((tree and target_name != null) or (!tree and target_name == null)) return error.InvalidArgs;
    if (!path and from_parent != null) return error.InvalidArgs;
    var gen = try fetcher.openGeneration(a, io);
    defer gen.deinit();
    const cmd: lock_reader.Command = switch (mode) {
        .tree => .tree,
        .why => .why,
        .path => .path,
    };
    var lf = try lock_reader.readFromGeneration(a, &gen, lock_reader.policyFor(cmd));
    defer lf.deinit();

    const entries: []const manifest.LockEntry = blk_ent: {
        if (lf.isLegacy() or lf.entries.items.len > 0) break :blk_ent lf.entries.items;
        if (lf.sections.items.len == 0) break :blk_ent &.{};
        if (lf.sections.items.len == 1) break :blk_ent lf.sections.items[0].entries.items;
        var m_opt: ?manifest.Manifest = blk_m: {
            const mtxt = fsopen.readAlloc(a, fsopen.CWD, manifest.MANIFEST_FILE, .{
                .source = .project,
                .max_bytes = manifest.manifest_max_bytes,
            }) catch break :blk_m null;
            defer a.free(mtxt);
            break :blk_m manifest.Manifest.parseFromYaml(a, mtxt) catch null;
        };
        defer if (m_opt) |*m| m.deinit();
        if (recipe.detectHostProbeForManifestAlloc(a, io, if (m_opt) |*m| m else null, null, null, target_env)) |probe_val| {
            var probe = probe_val;
            defer probe.deinit(a);
            var sec_st_opt: ?store.Store = store.Store.openOptional(a, ".", .live) catch null;
            defer if (sec_st_opt) |*s| s.close();
            const sec_st_ptr: ?*const store.Store = if (sec_st_opt) |*s| s else null;
            if (try lf.resolveActiveSection(a, if (m_opt) |*m| m else null, sec_st_ptr, probe.endpoint, &probe.device_profile)) |sec| {
                break :blk_ent sec.entries.items;
            }
        } else |_| {}
        break :blk_ent lf.sections.items[0].entries.items;
    };

    var pending: std.StringArrayHashMapUnmanaged(void) = .empty;
    defer pending.deinit(a);
    for (entries) |*e| {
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
        const e: *const manifest.LockEntry = blk_find: {
            for (entries) |*cand| {
                if (std.mem.eql(u8, cand.name, name)) break :blk_find cand;
            }
            continue;
        };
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
