// SPDX-License-Identifier: Apache-2.0
//! Package-graph E4 check (#905 rev 5): staged `files:` backend builds.
//!
//! Exercises the exact qpk staging pipeline against a `git archive HEAD` snapshot:
//! 1. Reads `manifest.metal_backend_files` (via `manifest.parseShorthandSpec("backend:metal")`)
//!    and scans every `quickpack.yaml` in the archived tree for any in-tree `DepSpec` with
//!    non-empty `files:` and `build_cmd`.
//! 2. Copies each stage's `files:` from the archived tree into a fresh temp store dir using
//!    qpk's own `fetcher.copySelection`.
//! 3. Runs each stage's `build_cmd` verbatim in that staged directory with an isolated scratch
//!    `HOME`, `TMPDIR`, and `ZIG_GLOBAL_CACHE_DIR` (matching `fetcher.zig` build isolation).

const std = @import("std");
const builtin = @import("builtin");
const fsopen = @import("fsopen");
const e4_api = @import("qpk_e4_api");
const e4_opts = @import("qpk_e4_opts");

const manifest = e4_api.manifest;
const fetcher = e4_api.fetcher;

test "E4 (#905): staged backend:metal and all manifest files: stages build from git archive HEAD" {
    if (builtin.os.tag != .macos) return error.SkipZigTest;

    const a = std.testing.allocator;
    const io = std.testing.io;
    const scripts_dir = std.fs.path.dirname(e4_opts.qpk_paths_file) orelse return error.InvalidRepoRoot;
    const repo_root = std.fs.path.dirname(scripts_dir) orelse return error.InvalidRepoRoot;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const tmp_abs = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(tmp_abs);

    const archive_tar = try std.fmt.allocPrint(a, "{s}/head.tar", .{tmp_abs});
    defer a.free(archive_tar);
    const archive_dir = try std.fmt.allocPrint(a, "{s}/archive", .{tmp_abs});
    defer a.free(archive_dir);
    try tmp.dir.createDirPath(io, "archive");

    // 1. Archive committed HEAD (never reads untracked working-tree files).
    {
        const ar = try std.process.run(a, io, .{
            .argv = &.{ "git", "-C", repo_root, "archive", "--format=tar", "-o", archive_tar, "HEAD" },
            .stdout_limit = .limited(256 * 1024),
            .stderr_limit = .limited(256 * 1024),
        });
        defer a.free(ar.stdout);
        defer a.free(ar.stderr);
        if (ar.term != .exited or ar.term.exited != 0) {
            std.debug.print("E4 FAIL: git archive HEAD failed:\n{s}\n", .{ar.stderr});
            return error.GitArchiveFailed;
        }

        const untar = try std.process.run(a, io, .{
            .argv = &.{ "tar", "-xf", archive_tar, "-C", archive_dir },
            .stdout_limit = .limited(256 * 1024),
            .stderr_limit = .limited(256 * 1024),
        });
        defer a.free(untar.stdout);
        defer a.free(untar.stderr);
        if (untar.term != .exited or untar.term.exited != 0) {
            std.debug.print("E4 FAIL: tar extract failed:\n{s}\n", .{untar.stderr});
            return error.TarExtractFailed;
        }
    }

    const StageCase = struct {
        name: []u8,
        files: [][]u8,
        build_cmd: manifest.BuildSpec,
    };

    var cases: std.ArrayListUnmanaged(StageCase) = .empty;
    defer {
        for (cases.items) |*c| {
            a.free(c.name);
            for (c.files) |f| a.free(f);
            a.free(c.files);
            c.build_cmd.deinit(a);
        }
        cases.deinit(a);
    }

    // 2a. Built-in `backend:metal` shorthand (`manifest.metal_backend_files`).
    {
        var metal_dep = try manifest.parseShorthandSpec(a, "backend:metal", null, null);
        defer metal_dep.deinit(a);
        try std.testing.expect(metal_dep.files.items.len > 0);
        try std.testing.expect(metal_dep.build_cmd != null);
        const files_copy = try a.alloc([]u8, metal_dep.files.items.len);
        errdefer a.free(files_copy);
        for (metal_dep.files.items, 0..) |f, i| files_copy[i] = try a.dupe(u8, f);
        try cases.append(a, .{
            .name = try a.dupe(u8, "backend:metal"),
            .files = files_copy,
            .build_cmd = try metal_dep.build_cmd.?.clone(a),
        });
    }

    // 2b. Discover every `quickpack.yaml` in the archived tree iteratively and add any
    //     in-tree DepSpec carrying `files:` + `build_cmd`.
    {
        var arch_h = try fsopen.openDir(a, tmp.dir.handle, "archive", .{ .source = .project, .max_bytes = 0 });
        defer arch_h.close();

        var dir_queue: std.ArrayListUnmanaged([]u8) = .empty;
        defer {
            for (dir_queue.items) |d| a.free(d);
            dir_queue.deinit(a);
        }
        try dir_queue.append(a, try a.dupe(u8, ""));

        var mpaths: std.ArrayListUnmanaged([]u8) = .empty;
        defer {
            for (mpaths.items) |p| a.free(p);
            mpaths.deinit(a);
        }

        var qi: usize = 0;
        while (qi < dir_queue.items.len) : (qi += 1) {
            const rel_dir = dir_queue.items[qi];
            var cur_h = if (rel_dir.len == 0)
                try fsopen.openDir(a, tmp.dir.handle, "archive", .{ .source = .project, .max_bytes = 0 })
            else
                try fsopen.openDirBeneath(a, arch_h.fd, rel_dir);
            defer cur_h.close();

            var it = try fsopen.iterate(a, cur_h.fd);
            defer it.deinit();
            while (try it.next()) |ent| {
                if (std.mem.eql(u8, ent.name, ".git") or
                    std.mem.eql(u8, ent.name, ".zig-cache") or
                    std.mem.eql(u8, ent.name, "zig-out"))
                {
                    continue;
                }
                const child_rel = if (rel_dir.len == 0)
                    try a.dupe(u8, ent.name)
                else
                    try std.fmt.allocPrint(a, "{s}/{s}", .{ rel_dir, ent.name });
                if (ent.kind == .file and std.mem.eql(u8, ent.name, "quickpack.yaml")) {
                    try mpaths.append(a, child_rel);
                } else if (ent.kind == .directory) {
                    try dir_queue.append(a, child_rel);
                } else {
                    a.free(child_rel);
                }
            }
        }

        for (mpaths.items) |mrel| {
            const bytes = try fsopen.readAlloc(a, arch_h.fd, mrel, .{ .source = .project, .max_bytes = 1024 * 1024 });
            defer a.free(bytes);
            var parsed = try manifest.Manifest.parseFromYaml(a, bytes);
            defer parsed.deinit();
            for (parsed.deps.items) |dep| {
                if (dep.files.items.len == 0 or dep.build_cmd == null) continue;
                const is_self_repo = dep.repo != null and std.mem.eql(u8, dep.repo.?, "quicksilver-ai/quicksilver");
                if (!is_self_repo) continue;
                const files_copy = try a.alloc([]u8, dep.files.items.len);
                errdefer a.free(files_copy);
                for (dep.files.items, 0..) |f, i| files_copy[i] = try a.dupe(u8, f);
                try cases.append(a, .{
                    .name = try std.fmt.allocPrint(a, "{s}:{s}", .{ mrel, dep.name }),
                    .files = files_copy,
                    .build_cmd = try dep.build_cmd.?.clone(a),
                });
            }
        }
    }

    try std.testing.expect(cases.items.len >= 1);

    const host_os: []const u8 = switch (builtin.os.tag) {
        .macos => "macos",
        .linux => "linux",
        else => return error.SkipZigTest,
    };

    // 3. Stage each case via qpk's own `fetcher.copySelection` and run `build_cmd` verbatim
    //    with isolated scratch HOME, TMPDIR, and ZIG_GLOBAL_CACHE_DIR.
    for (cases.items, 0..) |*sc, idx| {
        const resolved = sc.build_cmd.resolveForOs(host_os) orelse continue;
        var disp_w = std.Io.Writer.Allocating.init(a);
        defer disp_w.deinit();
        try resolved.writeDisplay(&disp_w.writer);
        const cmd_disp = disp_w.written();

        const stage_dir = try std.fmt.allocPrint(a, "{s}/stage-{d}", .{ tmp_abs, idx });
        defer a.free(stage_dir);
        const home_rel = try std.fmt.allocPrint(a, "home-{d}", .{idx});
        defer a.free(home_rel);
        const tmp_rel = try std.fmt.allocPrint(a, "tmp-{d}", .{idx});
        defer a.free(tmp_rel);
        const gc_rel = try std.fmt.allocPrint(a, "gc-{d}", .{idx});
        defer a.free(gc_rel);

        try tmp.dir.createDirPath(io, home_rel);
        try tmp.dir.createDirPath(io, tmp_rel);
        try tmp.dir.createDirPath(io, gc_rel);

        const scratch_home = try std.fmt.allocPrint(a, "{s}/{s}", .{ tmp_abs, home_rel });
        defer a.free(scratch_home);
        const scratch_tmp = try std.fmt.allocPrint(a, "{s}/{s}", .{ tmp_abs, tmp_rel });
        defer a.free(scratch_tmp);
        const scratch_gc = try std.fmt.allocPrint(a, "{s}/{s}", .{ tmp_abs, gc_rel });
        defer a.free(scratch_gc);

        try fetcher.copySelection(a, io, archive_dir, stage_dir, sc.files);

        var run_args: std.ArrayListUnmanaged([]const u8) = .empty;
        defer run_args.deinit(a);
        switch (resolved) {
            .shell => |cmd_str| {
                const shell_cmd = "cd \"$1\" && HOME=\"$2\" TMPDIR=\"$3\" ZIG_GLOBAL_CACHE_DIR=\"$4\" exec /bin/sh -c \"$5\"";
                try run_args.appendSlice(a, &.{ "/bin/sh", "-c", shell_cmd, "--", stage_dir, scratch_home, scratch_tmp, scratch_gc, cmd_str });
            },
            .exec => |exec_args| {
                const exec_cmd = "cd \"$1\" && export HOME=\"$2\" TMPDIR=\"$3\" ZIG_GLOBAL_CACHE_DIR=\"$4\" && shift 4 && exec \"$@\"";
                try run_args.appendSlice(a, &.{ "/bin/sh", "-c", exec_cmd, "--", stage_dir, scratch_home, scratch_tmp, scratch_gc });
                try run_args.appendSlice(a, exec_args);
            },
        }
        const res = try std.process.run(a, io, .{
            .argv = run_args.items,
            .stdout_limit = .limited(2 * 1024 * 1024),
            .stderr_limit = .limited(2 * 1024 * 1024),
        });
        defer a.free(res.stdout);
        defer a.free(res.stderr);

        if (res.term != .exited or res.term.exited != 0) {
            std.debug.print(
                "E4 FAIL stage '{s}' ({d} files, cmd='{s}'):\nstdout:\n{s}\nstderr:\n{s}\n",
                .{ sc.name, sc.files.len, cmd_disp, res.stdout, res.stderr },
            );
            return error.StagedBuildFailed;
        }
        std.debug.print("PASS E4 stage '{s}' ({d} files, cmd='{s}')\n", .{ sc.name, sc.files.len, cmd_disp });
    }
}
