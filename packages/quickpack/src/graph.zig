//! Read only the project lock. Expand each node once, preserving all incoming
//! edges even for diamonds and cycles.
const std = @import("std");
const fsopen = @import("fsopen");
const process_scope = @import("process_scope.zig");
const declaration = @import("declaration.zig");
const lock_reader = @import("lock_reader.zig");
const manifest = @import("manifest.zig");
const fetcher = @import("fetcher.zig");
const store = @import("store.zig");
const target_context = @import("target_context.zig");

fn matches(slot: []const u8, name: []const u8) bool {
    return std.mem.eql(u8, slot, name) or
        (std.mem.startsWith(u8, slot, name) and std.mem.startsWith(u8, slot[name.len..], "__qpk_"));
}

pub const Mode = enum { tree, why, path };

pub fn run(a: std.mem.Allocator, io: std.Io, mode: Mode, target_name: ?[]const u8, from_parent: ?[]const u8, target_env: declaration.EnvInput, path_prefix: ?[]const u8) !void {
    const tree = mode == .tree;
    const path = mode == .path;
    if ((tree and target_name != null) or (!tree and target_name == null)) return error.InvalidArgs;
    if (!path and from_parent != null) return error.InvalidArgs;
    var gen = try fetcher.openGenerationRead(a, io);
    defer gen.deinit();
    const cmd: lock_reader.Command = switch (mode) {
        .tree => .tree,
        .why => .why,
        .path => .path,
    };
    const policy = lock_reader.policyFor(cmd, process_scope.invocation());
    var lf = try lock_reader.readFromGeneration(a, &gen, policy);
    defer lf.deinit();

    const entries: []const manifest.LockEntry = blk_ent: {
        if (lf.isLegacy() or lf.entries.items.len > 0) break :blk_ent lf.entries.items;
        if (lf.sections.items.len == 0) break :blk_ent &.{};
        var m_opt: ?manifest.Manifest = blk_m: {
            const mtxt = fsopen.readAlloc(a, fsopen.CWD, manifest.MANIFEST_FILE, .{
                .source = .project,
                .max_bytes = manifest.manifest_max_bytes,
            }) catch break :blk_m null;
            defer a.free(mtxt);
            break :blk_m manifest.Manifest.parseFromYaml(a, mtxt) catch null;
        };
        defer if (m_opt) |*m| m.deinit();
        var ot = try target_context.resolveTriple(a, io, target_env, if (m_opt) |*m| m else null, null, null);
        defer ot.deinit(a);
        const triple = ot.triple();
        const sec = lf.sectionFor(triple) orelse {
            std.debug.print("{s}: no lock section for {s}/{s}/{s}; run {f}\n", .{
                policy.command,
                triple.backend,
                triple.os,
                triple.arch,
                process_scope.here(&.{.{ .id = .lock }}),
            });
            return error.NoSectionForBackend;
        };
        break :blk_ent sec.entries.items;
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
        std.debug.print("Several versions installed. Use {f}\n", .{process_scope.here(&.{.{ .id = .path, .args = &.{ target_name.?, "--from", "<parent>" } }})});
        return error.AmbiguousDependency;
    }
    // `path` requires the package folder to exist as an in-store directory;
    // `tree` and `why` open the store optionally only for display versions.
    var opened_st = try store.Store.openOptional(a, ".", .live);
    defer opened_st.deinit(a);
    const st_opt: ?*const store.Store = switch (opened_st) {
        .ok => |*s| s,
        .missing => null,
        .wrong_type => |issue| blk_wt: {
            if (path) {
                std.debug.print("qpk path: store path {s} ({s})\n", .{ issue.reason, issue.path });
                return error.PathEscape;
            }
            break :blk_wt null;
        },
        .unreadable => |issue| blk_ur: {
            if (path) {
                std.debug.print("qpk path: store path {s} ({s})\n", .{ issue.reason, issue.path });
                return error.IoFailed;
            }
            break :blk_ur null;
        },
    };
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
            const s = st_opt orelse {
                std.debug.print("qpk path: package '{s}' is not installed\n", .{e.name});
                return error.NotInstalled;
            };
            var opened_pkg = try s.openPackage(e.kind, e.name);
            defer opened_pkg.deinit(a);
            switch (opened_pkg) {
                .ok => {},
                .missing => {
                    std.debug.print("qpk path: package '{s}' is not installed\n", .{e.name});
                    return error.NotInstalled;
                },
                .wrong_type => |issue| {
                    std.debug.print("qpk path: package folder for '{s}' {s} ({s})\n", .{ e.name, issue.reason, issue.path });
                    return error.PathEscape;
                },
                .unreadable => |issue| {
                    std.debug.print("qpk path: package folder for '{s}' {s} ({s})\n", .{ e.name, issue.reason, issue.path });
                    return error.IoFailed;
                },
            }
            if (path_prefix) |prefix| {
                const full = try std.fmt.allocPrint(a, "{s}/{s}\n", .{ std.mem.trimEnd(u8, prefix, "/"), rel_path });
                defer a.free(full);
                try std.Io.File.stdout().writeStreamingAll(io, full);
            } else {
                try std.Io.File.stdout().writeStreamingAll(io, rel_path);
                try std.Io.File.stdout().writeStreamingAll(io, "\n");
            }
            return;
        }
        const ver_opt = try e.displayVersionAlloc(a, st_opt);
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
