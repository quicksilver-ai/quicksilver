// Expand the bundled adapter into ordinary project files. Future installs
// use only the serialized manifest and the project's own patch sources.
const std = @import("std");
const manifest = @import("manifest.zig");
const bundle = @import("quickrdna");
const folder = "quickrdna-adapter";

pub fn endpoint(spec: []const u8) ?[]const u8 {
    if (std.mem.eql(u8, spec, "backend:rdna4")) return "rdna4";
    if (std.mem.eql(u8, spec, "backend:rdna35")) return "rdna35";
    return null;
}

pub fn dependency(a: std.mem.Allocator, spec: []const u8, name: ?[]const u8, kind: ?manifest.DepKind) !manifest.DepSpec {
    const ep = endpoint(spec) orelse return manifest.parseShorthandSpec(a, spec, name, kind);
    if (kind != null and kind.? != .backend) return error.InvalidSpec;
    var template = try manifest.Manifest.parseFromYaml(a, bundle.yaml);
    defer template.deinit();
    for (template.deps.items, 0..) |*item, i| {
        if (!item.matchesEndpoint(ep)) continue;
        if (name) |alias| {
            if (!manifest.isSafeName(alias)) return error.InvalidName;
            const copy = try a.dupe(u8, alias);
            a.free(item.name);
            item.name = copy;
        }
        for (item.patches.items) |*patch| {
            const path = try std.fmt.allocPrint(a, folder ++ "/{s}", .{patch.path});
            a.free(patch.path);
            patch.path = path;
        }
        return template.deps.orderedRemove(i);
    }
    return error.InvalidAdapter;
}

pub fn materialize(a: std.mem.Allocator, io: std.Io) !bool {
    const cwd = std.Io.Dir.cwd();
    const created = try cwd.createDirPathStatus(io, folder, .default_dir) == .created;
    errdefer if (created) rollback(a, io);
    const dir = try cwd.openDir(io, folder, .{ .follow_symlinks = false });
    defer dir.close(io);
    inline for (bundle.files) |name| {
        const data = bundle.content(name);
        if (created) {
            const f = try dir.createFile(io, name, .{ .exclusive = true });
            defer f.close(io);
            errdefer dir.deleteFile(io, name) catch {};
            try f.writeStreamingAll(io, data);
        } else if (!unchanged(a, io, dir, name, data)) {
            std.debug.print("qpk: preserve local changes in " ++ folder ++ "/{s}. Use qpk install to reuse the project adapter.\n", .{name});
            return error.AdapterConflict;
        }
    }
    return created;
}

fn unchanged(a: std.mem.Allocator, io: std.Io, dir: std.Io.Dir, name: []const u8, expected: []const u8) bool {
    const st = dir.statFile(io, name, .{ .follow_symlinks = false }) catch return false;
    if (st.kind != .file or st.size != expected.len) return false;
    const data = dir.readFileAlloc(io, name, a, .limited(expected.len + 1)) catch return false;
    defer a.free(data);
    return std.mem.eql(u8, data, expected);
}

pub fn rollback(a: std.mem.Allocator, io: std.Io) void {
    const cwd = std.Io.Dir.cwd();
    const dir = cwd.openDir(io, folder, .{ .follow_symlinks = false }) catch return;
    defer dir.close(io);
    inline for (bundle.files) |name| {
        if (unchanged(a, io, dir, name, bundle.content(name))) dir.deleteFile(io, name) catch {};
    }
    cwd.deleteDir(io, folder) catch {};
}
