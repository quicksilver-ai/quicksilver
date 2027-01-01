//! Commit-tree extraction from Git's object database (`git ls-tree` + streaming `git cat-file --batch`).
//!
//! Uses `tools.run(..., .git_publish, ...)` and `tools.openBatch(..., .git_publish_batch, ...)` so
//! `.gitattributes` (`export-subst` / `export-ignore`), hooks, and filters cannot alter extracted bytes,
//! and large blobs stream directly to disk with bounded memory.

const std = @import("std");
const fsopen = @import("fsopen");
const manifest = @import("manifest.zig");
const tools = @import("tools.zig");

const Allocator = std.mem.Allocator;

fn isSafeTreeRelPath(path: []const u8) bool {
    if (path.len == 0 or path[0] == '/') return false;
    var parts = std.mem.splitScalar(u8, path, '/');
    while (parts.next()) |seg| {
        if (seg.len == 0 or std.mem.eql(u8, seg, ".") or std.mem.eql(u8, seg, "..") or manifest.isGitMetadataSegment(seg)) {
            return false;
        }
    }
    return true;
}

/// The packages of a repository: its root, every folder under `packages/`, and `folder`, which the user names.
fn isManifestTreePath(path: []const u8, folder: ?[]const u8) bool {
    if (std.mem.eql(u8, path, manifest.MANIFEST_FILE)) return true;
    const dir = std.mem.cutSuffix(u8, path, "/" ++ manifest.MANIFEST_FILE) orelse return false;
    return std.mem.startsWith(u8, path, "packages/") or (folder != null and std.mem.eql(u8, dir, folder.?));
}

test "isManifestTreePath: the root, packages/ and the named folder, and no other manifest" {
    const f = manifest.MANIFEST_FILE;
    for ([_]struct { []const u8, ?[]const u8, bool }{
        .{ f, null, true },
        .{ "packages/a/" ++ f, null, true },
        .{ "packages/groups/a/" ++ f, null, true },
        .{ "src/" ++ f, null, false },
        .{ "src/" ++ f, "src", true },
        .{ "packages/a/" ++ f, "src", true },
        .{ "src/fixture/" ++ f, "src", false },
        .{ "tests/src/" ++ f, "src", false },
        .{ "src/not-" ++ f, "src", false },
    }) |case| try std.testing.expectEqual(case[2], isManifestTreePath(case[0], case[1]));
}

const OdbBlob = struct {
    mode: []const u8,
    oid: []const u8,
    rel_path: []const u8,
};

/// The first gitlink at or below `rel` (`""` is the repository root), or null.
pub fn findGitlinkUnderPath(gitlinks: []const []const u8, rel: []const u8) ?[]const u8 {
    for (gitlinks) |gl| {
        if (rel.len == 0 or std.mem.eql(u8, gl, rel)) return gl;
        if (std.mem.startsWith(u8, gl, rel) and gl[rel.len] == '/') return gl;
    }
    return null;
}

pub fn extractCommitTreeFromOdb(
    allocator: Allocator,
    io: std.Io,
    env_lookup: tools.EnvLookup,
    repo_dir: []const u8,
    commit_sha: []const u8,
    dest_dir: []const u8,
    folder: ?[]const u8,
    discovered_manifests_out: *std.ArrayList([]u8),
    gitlinks_out: *std.ArrayList([]u8),
) !void {
    try std.Io.Dir.cwd().createDirPath(io, dest_dir);
    errdefer fsopen.deleteRelTreeBestEffort(allocator, dest_dir);

    var ls_res = try tools.run(allocator, io, .git_publish, .{
        .git_dir = repo_dir,
        .git_args = &.{ "ls-tree", "-r", "-z", commit_sha },
        .stdout_cap_override = 32 * 1024 * 1024,
        .env_lookup = env_lookup,
    });
    defer ls_res.deinit(allocator);
    if (ls_res.status != .exited or ls_res.status.exited != 0) {
        std.debug.print("qpk publish: git ls-tree failed for commit {s}: {s}\n", .{ commit_sha, std.mem.trim(u8, ls_res.stderr, " \t\r\n") });
        return error.CommandFailed;
    }

    var blobs: std.ArrayList(OdbBlob) = .empty;
    defer blobs.deinit(allocator);

    var records = std.mem.splitScalar(u8, ls_res.stdout, 0);
    while (records.next()) |rec| {
        if (rec.len == 0) continue;
        const tab_idx = std.mem.indexOfScalar(u8, rec, '\t') orelse return error.CommandFailed;
        const meta = rec[0..tab_idx];
        const rel_path = rec[tab_idx + 1 ..];
        if (!isSafeTreeRelPath(rel_path)) {
            std.debug.print("qpk publish: unsafe path in commit {s}\n", .{commit_sha});
            return error.CommandFailed;
        }
        var meta_it = std.mem.splitScalar(u8, meta, ' ');
        const mode = meta_it.next() orelse return error.CommandFailed;
        const obj_type = meta_it.next() orelse return error.CommandFailed;
        const oid = meta_it.next() orelse return error.CommandFailed;
        if (meta_it.next() != null) return error.CommandFailed;
        if (std.mem.eql(u8, obj_type, "commit")) {
            const gl = try allocator.dupe(u8, rel_path);
            errdefer allocator.free(gl);
            try gitlinks_out.append(allocator, gl);
            continue;
        }
        if (!std.mem.eql(u8, obj_type, "blob")) return error.CommandFailed;
        if (!manifest.isFullCommitSha(oid)) return error.CommandFailed;

        if (isManifestTreePath(rel_path, folder)) {
            if (!std.unicode.utf8ValidateSlice(rel_path)) {
                std.debug.print("qpk publish: manifest path is not valid UTF-8\n", .{});
                return error.CommandFailed;
            }
            const pkg_rel = if (std.mem.eql(u8, rel_path, manifest.MANIFEST_FILE))
                "."
            else
                std.fs.path.dirname(rel_path) orelse ".";
            try discovered_manifests_out.append(allocator, try allocator.dupe(u8, pkg_rel));
        }
        try blobs.append(allocator, .{ .mode = mode, .oid = oid, .rel_path = rel_path });
    }

    if (blobs.items.len == 0) return;

    var batch = try tools.openBatch(allocator, io, .git_publish_batch, .{
        .git_dir = repo_dir,
        .env_lookup = env_lookup,
    });
    defer batch.deinit();

    var r_buf: [64 * 1024]u8 = undefined;
    const batch_stdout = try batch.stdoutFile();
    var stdout_r = batch_stdout.readerStreaming(io, &r_buf);
    var copy_buf: [32 * 1024]u8 = undefined;

    for (blobs.items) |b| {
        try batch.writeStdinAll(b.oid);
        try batch.writeStdinAll("\n");
        try batch.awaitReply();

        const hdr = (try stdout_r.interface.takeDelimiter('\n')) orelse return error.CommandFailed;
        var hdr_it = std.mem.splitScalar(u8, hdr, ' ');
        const got_oid = hdr_it.next() orelse return error.CommandFailed;
        const got_type = hdr_it.next() orelse return error.CommandFailed;
        const size_str = hdr_it.next() orelse return error.CommandFailed;
        if (hdr_it.next() != null) return error.CommandFailed;
        if (!std.mem.eql(u8, got_oid, b.oid) or !std.mem.eql(u8, got_type, "blob")) return error.CommandFailed;
        const blob_size = std.fmt.parseInt(u64, size_str, 10) catch return error.CommandFailed;

        const full_path = try std.fmt.allocPrint(allocator, "{s}/{s}", .{ dest_dir, b.rel_path });
        defer allocator.free(full_path);
        if (std.fs.path.dirname(full_path)) |parent| {
            try std.Io.Dir.cwd().createDirPath(io, parent);
        }

        if (std.mem.eql(u8, b.mode, "120000")) {
            if (blob_size > 64 * 1024) return error.CommandFailed;
            const target = try allocator.alloc(u8, @intCast(blob_size));
            defer allocator.free(target);
            try stdout_r.interface.readSliceAll(target);
            try std.Io.Dir.cwd().symLink(io, target, full_path, .{});
        } else {
            const perms: std.Io.File.Permissions = if (std.mem.eql(u8, b.mode, "100755")) .executable_file else .default_file;
            var out_file = try std.Io.Dir.cwd().createFile(io, full_path, .{ .permissions = perms });
            defer out_file.close(io);
            var remaining: u64 = blob_size;
            while (remaining > 0) {
                const n: usize = @intCast(@min(remaining, copy_buf.len));
                try stdout_r.interface.readSliceAll(copy_buf[0..n]);
                try out_file.writeStreamingAll(io, copy_buf[0..n]);
                remaining -= n;
            }
        }

        const trailing_nl = try stdout_r.interface.takeByte();
        if (trailing_nl != '\n') return error.CommandFailed;
    }

    const batch_status = try batch.finish();
    const ok = switch (batch_status) {
        .exited => |code| code == 0,
        else => false,
    };
    if (!ok) return error.CommandFailed;
}
