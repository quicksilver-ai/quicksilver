//! Static probe table (63 cases) for the patcher one-walker model.

const std = @import("std");
const patcher = @import("patcher.zig");
const patcher_cases = @import("patcher_cases.zig");
const Allocator = std.mem.Allocator;

fn setUp(alloc: Allocator, root: []const u8, files: []const patcher_cases.FileSpec) !void {
    const cwd = std.Io.Dir.cwd();
    for (files) |f| {
        const full = try std.fmt.allocPrint(alloc, "{s}/pkg/{s}", .{ root, f.path });
        defer alloc.free(full);
        if (std.mem.lastIndexOfScalar(u8, full, '/')) |slash| {
            try cwd.createDirPath(std.testing.io, full[0..slash]);
        }
        try cwd.writeFile(std.testing.io, .{ .sub_path = full, .data = f.bytes });
        if (f.exec) {
            const full_z = try alloc.dupeSentinel(u8, full, 0);
            defer alloc.free(full_z);
            _ = std.c.chmod(full_z.ptr, 0o755);
        }
    }
}

fn collectTree(alloc: Allocator, pkg_dir: []const u8) ![]patcher_cases.FileSpec {
    const cwd = std.Io.Dir.cwd();
    var file_list: std.ArrayListUnmanaged([]u8) = .empty;
    defer {
        for (file_list.items) |p| alloc.free(p);
        file_list.deinit(alloc);
    }
    var dir_list: std.ArrayListUnmanaged([]u8) = .empty;
    defer {
        for (dir_list.items) |p| alloc.free(p);
        dir_list.deinit(alloc);
    }
    var stack: std.ArrayListUnmanaged([]u8) = .empty;
    defer {
        for (stack.items) |p| alloc.free(p);
        stack.deinit(alloc);
    }
    try stack.ensureUnusedCapacity(alloc, 1);
    stack.appendAssumeCapacity(try alloc.dupe(u8, ""));
    while (stack.pop()) |rel| {
        defer alloc.free(rel);
        const full = if (rel.len == 0)
            try alloc.dupe(u8, pkg_dir)
        else
            try std.fmt.allocPrint(alloc, "{s}/{s}", .{ pkg_dir, rel });
        defer alloc.free(full);
        var d = cwd.openDir(std.testing.io, full, .{ .iterate = true, .follow_symlinks = false }) catch continue;
        defer d.close(std.testing.io);
        var it = d.iterate();
        while (try it.next(std.testing.io)) |ent| {
            if (std.mem.eql(u8, ent.name, ".") or std.mem.eql(u8, ent.name, "..")) continue;
            const child_rel = if (rel.len == 0)
                try alloc.dupe(u8, ent.name)
            else
                try std.fmt.allocPrint(alloc, "{s}/{s}", .{ rel, ent.name });
            switch (ent.kind) {
                .directory => {
                    errdefer alloc.free(child_rel);
                    try dir_list.ensureUnusedCapacity(alloc, 1);
                    try stack.ensureUnusedCapacity(alloc, 1);
                    const stack_dup = try alloc.dupe(u8, child_rel);
                    dir_list.appendAssumeCapacity(child_rel);
                    stack.appendAssumeCapacity(stack_dup);
                },
                .file => {
                    file_list.append(alloc, child_rel) catch |err| {
                        alloc.free(child_rel);
                        return err;
                    };
                },
                else => {
                    alloc.free(child_rel);
                    return error.UnexpectedEntryKind;
                },
            }
        }
    }
    std.mem.sort([]u8, file_list.items, {}, struct {
        fn lt(_: void, a: []u8, b: []u8) bool {
            return std.mem.lessThan(u8, a, b);
        }
    }.lt);
    var out: std.ArrayListUnmanaged(patcher_cases.FileSpec) = .empty;
    errdefer {
        for (out.items) |f| {
            alloc.free(f.path);
            alloc.free(f.bytes);
        }
        out.deinit(alloc);
    }
    try out.ensureTotalCapacity(alloc, file_list.items.len);
    for (file_list.items) |rel| {
        const full = try std.fmt.allocPrint(alloc, "{s}/{s}", .{ pkg_dir, rel });
        defer alloc.free(full);
        const bytes = try cwd.readFileAlloc(std.testing.io, full, alloc, .limited(1024 * 1024));
        errdefer alloc.free(bytes);
        const full_z = try alloc.dupeSentinel(u8, full, 0);
        defer alloc.free(full_z);
        const exec = std.c.access(full_z.ptr, std.c.X_OK) == 0;
        const path_dup = try alloc.dupe(u8, rel);
        out.appendAssumeCapacity(.{ .path = path_dup, .exec = exec, .bytes = bytes });
    }
    return out.toOwnedSlice(alloc);
}

fn dirHasAnyEntry(alloc: Allocator, pkg_dir: []const u8) !bool {
    const cwd = std.Io.Dir.cwd();
    var d = cwd.openDir(std.testing.io, pkg_dir, .{ .iterate = true, .follow_symlinks = false }) catch return false;
    defer d.close(std.testing.io);
    var it = d.iterate();
    const ent = try it.next(std.testing.io);
    _ = alloc;
    return ent != null;
}

fn unusedDirHasAnyEntry(alloc: Allocator, pkg_dir: []const u8) !bool {
    _ = alloc;
    _ = pkg_dir;
    return false;
}

test "quickpack.patcher: 63 probe cases match static git-apply expectations" {
    const alloc = std.testing.allocator;
    const io = std.testing.io;
    const cwd = std.Io.Dir.cwd();

    var failures: usize = 0;
    for (patcher_cases.cases) |c| {
        var tmp = std.testing.tmpDir(.{});
        defer tmp.cleanup();
        const root = try std.fmt.allocPrint(alloc, ".zig-cache/tmp/{s}", .{&tmp.sub_path});
        defer alloc.free(root);
        const pkg_dir = try std.fmt.allocPrint(alloc, "{s}/pkg", .{root});
        defer alloc.free(pkg_dir);
        try cwd.createDirPath(io, pkg_dir);
        try setUp(alloc, root, c.before);

        const res = patcher.applyUnifiedDiffText(alloc, io, pkg_dir, c.patch);
        var ok = true;
        if (c.after == null) {
            if (res) |_| {
                std.debug.print("FAIL {s}: applied, expected refusal ({s})\n", .{ c.id, c.desc });
                ok = false;
            } else |_| {}
        } else {
            if (res) |_| {
                const want = c.after.?;
                const got = collectTree(alloc, pkg_dir) catch |err| {
                    std.debug.print("FAIL {s}: collect tree: {s}\n", .{ c.id, @errorName(err) });
                    failures += 1;
                    continue;
                };
                defer {
                    for (got) |f| {
                        alloc.free(f.path);
                        alloc.free(f.bytes);
                    }
                    alloc.free(got);
                }
                if (got.len != want.len) {
                    std.debug.print("FAIL {s}: file count {d} != {d}\n", .{ c.id, got.len, want.len });
                    ok = false;
                } else {
                    for (want, 0..) |wf, idx| {
                        const gf = got[idx];
                        if (!std.mem.eql(u8, wf.path, gf.path)) {
                            std.debug.print("FAIL {s}: path {s} != {s}\n", .{ c.id, gf.path, wf.path });
                            ok = false;
                        } else if (!std.mem.eql(u8, wf.bytes, gf.bytes)) {
                            std.debug.print("FAIL {s}: {s} bytes {any} != {any}\n", .{ c.id, wf.path, gf.bytes, wf.bytes });
                            ok = false;
                        } else if (wf.exec != gf.exec) {
                            std.debug.print("FAIL {s}: {s} exec {any} != {any}\n", .{ c.id, wf.path, gf.exec, wf.exec });
                            ok = false;
                        }
                    }
                }
                if (want.len == 0 and try dirHasAnyEntry(alloc, pkg_dir)) {
                    std.debug.print("FAIL {s}: expected empty tree, but a folder or file remains\n", .{c.id});
                    ok = false;
                }
            } else |err| {
                std.debug.print("FAIL {s}: refused ({s}), expected apply ({s})\n", .{ c.id, @errorName(err), c.desc });
                ok = false;
            }
        }
        if (!ok) failures += 1;
    }
    try std.testing.expectEqual(@as(usize, 0), failures);
}

test "quickpack.patcher: unified diff preserves added or removed final newline (#338 cases)" {
    const alloc = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try std.fmt.allocPrint(alloc, ".zig-cache/tmp/{s}", .{&tmp.sub_path});
    defer alloc.free(root);

    try tmp.dir.createDirPath(std.testing.io, "add_nl/src");
    try tmp.dir.createDirPath(std.testing.io, "del_nl/src");
    try tmp.dir.createDirPath(std.testing.io, "strip_nl/src");
    try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "add_nl/src/value.txt", .data = "alpha" });
    try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "del_nl/src/f.txt", .data = "one\ntwo" });
    try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "strip_nl/src/g.txt", .data = "alpha\n" });

    const add_nl_dir = try std.fmt.allocPrint(alloc, "{s}/add_nl", .{root});
    defer alloc.free(add_nl_dir);
    const del_nl_dir = try std.fmt.allocPrint(alloc, "{s}/del_nl", .{root});
    defer alloc.free(del_nl_dir);
    const strip_nl_dir = try std.fmt.allocPrint(alloc, "{s}/strip_nl", .{root});
    defer alloc.free(strip_nl_dir);

    const add_nl_diff =
        \\--- a/src/value.txt
        \\+++ b/src/value.txt
        \\@@ -1 +1 @@
        \\-alpha
        \\\ No newline at end of file
        \\+beta
        \\
    ;
    try patcher.applyUnifiedDiffText(alloc, std.testing.io, add_nl_dir, add_nl_diff);
    const add_out = try tmp.dir.readFileAlloc(std.testing.io, "add_nl/src/value.txt", alloc, .limited(4096));
    defer alloc.free(add_out);
    try std.testing.expectEqualStrings("beta\n", add_out);

    const del_nl_diff =
        \\--- a/src/f.txt
        \\+++ b/src/f.txt
        \\@@ -1,2 +1 @@
        \\ one
        \\-two
        \\\ No newline at end of file
        \\
    ;
    try patcher.applyUnifiedDiffText(alloc, std.testing.io, del_nl_dir, del_nl_diff);
    const del_out = try tmp.dir.readFileAlloc(std.testing.io, "del_nl/src/f.txt", alloc, .limited(4096));
    defer alloc.free(del_out);
    try std.testing.expectEqualStrings("one\n", del_out);

    const strip_nl_diff =
        \\--- a/src/g.txt
        \\+++ b/src/g.txt
        \\@@ -1 +1 @@
        \\-alpha
        \\+beta
        \\\ No newline at end of file
        \\
    ;
    try patcher.applyUnifiedDiffText(alloc, std.testing.io, strip_nl_dir, strip_nl_diff);
    const strip_out = try tmp.dir.readFileAlloc(std.testing.io, "strip_nl/src/g.txt", alloc, .limited(4096));
    defer alloc.free(strip_out);
    try std.testing.expectEqualStrings("beta", strip_out);
}

test "quickpack.patcher: deletion hunks verify file content and reject partial deletes (#341 cases)" {
    const alloc = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try std.fmt.allocPrint(alloc, ".zig-cache/tmp/{s}", .{&tmp.sub_path});
    defer alloc.free(root);

    try tmp.dir.createDirPath(std.testing.io, "del/src");
    try tmp.dir.createDirPath(std.testing.io, "empty/src");
    try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "del/src/value.txt", .data = "keep me\n" });
    try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "del/src/full.txt", .data = "one\ntwo\n" });
    try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "empty/src/zero.txt", .data = "" });

    const del_dir = try std.fmt.allocPrint(alloc, "{s}/del", .{root});
    defer alloc.free(del_dir);
    const empty_dir = try std.fmt.allocPrint(alloc, "{s}/empty", .{root});
    defer alloc.free(empty_dir);

    const wrong_context =
        \\--- a/src/value.txt
        \\+++ /dev/null
        \\@@ -1 +0,0 @@
        \\-this line does not match
        \\
    ;
    try std.testing.expectError(
        patcher.PatchError.PatchContextMismatch,
        patcher.applyUnifiedDiffText(alloc, std.testing.io, del_dir, wrong_context),
    );
    const still_there = try tmp.dir.readFileAlloc(std.testing.io, "del/src/value.txt", alloc, .limited(4096));
    defer alloc.free(still_there);
    try std.testing.expectEqualStrings("keep me\n", still_there);

    // Zero-hunk deletion of a non-empty file: git refuses it (no valid patches).
    const zero_hunk =
        \\--- a/src/value.txt
        \\+++ /dev/null
        \\
    ;
    try std.testing.expectError(
        patcher.PatchError.InvalidPatchFormat,
        patcher.applyUnifiedDiffText(alloc, std.testing.io, del_dir, zero_hunk),
    );
    try tmp.dir.access(std.testing.io, "del/src/value.txt", .{});
    // ... while a zero-hunk delete of an empty file uses git's header form.
    const zero_header =
        \\diff --git a/src/zero.txt b/src/zero.txt
        \\deleted file mode 100644
        \\index e69de29..0000000
        \\
    ;
    try patcher.applyUnifiedDiffText(alloc, std.testing.io, empty_dir, zero_header);
    try std.testing.expectError(
        error.FileNotFound,
        tmp.dir.access(std.testing.io, "empty/src/zero.txt", .{}),
    );

    const partial =
        \\--- a/src/full.txt
        \\+++ /dev/null
        \\@@ -1 +0,0 @@
        \\-one
        \\
    ;
    try std.testing.expectError(
        patcher.PatchError.PatchContextMismatch,
        patcher.applyUnifiedDiffText(alloc, std.testing.io, del_dir, partial),
    );
    try tmp.dir.access(std.testing.io, "del/src/full.txt", .{});

    const full =
        \\--- a/src/full.txt
        \\+++ /dev/null
        \\@@ -1,2 +0,0 @@
        \\-one
        \\-two
        \\
    ;
    try patcher.applyUnifiedDiffText(alloc, std.testing.io, del_dir, full);
    try std.testing.expectError(
        error.FileNotFound,
        tmp.dir.access(std.testing.io, "del/src/full.txt", .{}),
    );

    // A deletion hunk that keeps a context line (new_count == 1) must not delete the file:
    // the walk leaves bytes behind, so delete refuses.
    const ctx_hunk =
        \\--- a/src/value.txt
        \\+++ /dev/null
        \\@@ -1 +1 @@
        \\ keep me
        \\
    ;
    try std.testing.expectError(
        patcher.PatchError.PatchContextMismatch,
        patcher.applyUnifiedDiffText(alloc, std.testing.io, del_dir, ctx_hunk),
    );
    const kept = try tmp.dir.readFileAlloc(std.testing.io, "del/src/value.txt", alloc, .limited(4096));
    defer alloc.free(kept);
    try std.testing.expectEqualStrings("keep me\n", kept);

    // Deletion removes empty parent folders up to the package root.
    try tmp.dir.createDirPath(std.testing.io, "gone/deep");
    try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "gone/deep/f", .data = "a\n" });
    const gone_dir = try std.fmt.allocPrint(alloc, "{s}/gone", .{root});
    defer alloc.free(gone_dir);
    const deep_del =
        \\--- a/deep/f
        \\+++ /dev/null
        \\@@ -1 +0,0 @@
        \\-a
        \\
    ;
    try patcher.applyUnifiedDiffText(alloc, std.testing.io, gone_dir, deep_del);
    try tmp.dir.access(std.testing.io, "gone", .{});
    try std.testing.expectError(error.FileNotFound, tmp.dir.access(std.testing.io, "gone/deep", .{}));
}

test "patcher (fsopen): refuses FIFO/symlink targets and sources, preserves mode on modify, resets mode on delete+create" {
    const alloc = std.testing.allocator;
    const io = std.testing.io;
    const c_pos = struct {
        extern "c" fn mkfifo(path: [*:0]const u8, mode: std.c.mode_t) c_int;
        extern "c" fn symlink(target: [*:0]const u8, path: [*:0]const u8) c_int;
        extern "c" fn chmod(path: [*:0]const u8, mode: std.c.mode_t) c_int;
    };

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try std.fmt.allocPrint(alloc, ".zig-cache/tmp/{s}", .{&tmp.sub_path});
    defer alloc.free(root);

    try tmp.dir.createDirPath(io, "pkg");
    try tmp.dir.createDirPath(io, "outside");
    try tmp.dir.writeFile(io, .{ .sub_path = "outside/secret.txt", .data = "old\n" });
    try tmp.dir.writeFile(io, .{ .sub_path = "pkg/exec.sh", .data = "echo old\n" });

    const pkg_dir = try std.fmt.allocPrint(alloc, "{s}/pkg", .{root});
    defer alloc.free(pkg_dir);

    // 1. FIFO target refused without hanging.
    const fifo_z = try std.fmt.allocPrintSentinel(alloc, "{s}/pkg/trap.fifo", .{root}, 0);
    defer alloc.free(fifo_z);
    try std.testing.expectEqual(@as(c_int, 0), c_pos.mkfifo(fifo_z.ptr, 0o600));
    const fifo_diff =
        \\--- a/trap.fifo
        \\+++ b/trap.fifo
        \\@@ -1 +1 @@
        \\-old
        \\+new
        \\
    ;
    try std.testing.expectError(
        patcher.PatchError.PatchTargetEscape,
        patcher.applyUnifiedDiffText(alloc, io, pkg_dir, fifo_diff),
    );

    // 2. Symlink target refused without touching outside file.
    const link_z = try std.fmt.allocPrintSentinel(alloc, "{s}/pkg/link.txt", .{root}, 0);
    defer alloc.free(link_z);
    try std.testing.expectEqual(@as(c_int, 0), c_pos.symlink("../outside/secret.txt", link_z.ptr));
    const link_diff =
        \\--- a/link.txt
        \\+++ b/link.txt
        \\@@ -1 +1 @@
        \\-old
        \\+pwned
        \\
    ;
    try std.testing.expectError(
        patcher.PatchError.PatchTargetEscape,
        patcher.applyUnifiedDiffText(alloc, io, pkg_dir, link_diff),
    );
    const outside_after = try tmp.dir.readFileAlloc(io, "outside/secret.txt", alloc, .limited(64));
    defer alloc.free(outside_after);
    try std.testing.expectEqualStrings("old\n", outside_after);

    // 3. Modify preserves 0o755 mode via `fsopen.replaceFile`.
    const exec_z = try std.fmt.allocPrintSentinel(alloc, "{s}/pkg/exec.sh", .{root}, 0);
    defer alloc.free(exec_z);
    try std.testing.expectEqual(@as(c_int, 0), c_pos.chmod(exec_z.ptr, 0o755));
    const mod_diff =
        \\--- a/exec.sh
        \\+++ b/exec.sh
        \\@@ -1 +1 @@
        \\-echo old
        \\+echo new
        \\
    ;
    try patcher.applyUnifiedDiffText(alloc, io, pkg_dir, mod_diff);
    const fsopen = @import("fsopen");
    var pkg_h = try fsopen.openDir(alloc, fsopen.CWD, pkg_dir, .{ .source = .typed, .max_bytes = 0 });
    defer pkg_h.close();
    const st_mod = try fsopen.statNoFollow(alloc, pkg_h.fd, "exec.sh");
    try std.testing.expectEqual(@as(u32, 0o755), st_mod.mode & 0o777);

    // 4. Delete then recreate in one patch resets mode (no longer executable 0o755).
    const del_create_diff =
        \\--- a/exec.sh
        \\+++ /dev/null
        \\@@ -1 +0,0 @@
        \\-echo new
        \\--- /dev/null
        \\+++ b/exec.sh
        \\@@ -0,0 +1 @@
        \\+recreated
        \\
    ;
    try patcher.applyUnifiedDiffText(alloc, io, pkg_dir, del_create_diff);
    const st_rec = try fsopen.statNoFollow(alloc, pkg_h.fd, "exec.sh");
    try std.testing.expectEqual(@as(u32, 0), st_rec.mode & 0o111);
    const rec_bytes = try fsopen.readAlloc(alloc, pkg_h.fd, "exec.sh", .{ .source = .project, .max_bytes = 64 });
    defer alloc.free(rec_bytes);
    try std.testing.expectEqualStrings("recreated\n", rec_bytes);

    // 5. (n2) Delete + create + modify in one patch still resets mode (not 0o755).
    try tmp.dir.writeFile(io, .{ .sub_path = "pkg/exec2.sh", .data = "v0\n" });
    const exec2_z = try std.fmt.allocPrintSentinel(alloc, "{s}/pkg/exec2.sh", .{root}, 0);
    defer alloc.free(exec2_z);
    try std.testing.expectEqual(@as(c_int, 0), c_pos.chmod(exec2_z.ptr, 0o755));
    const del_create_mod =
        \\--- a/exec2.sh
        \\+++ /dev/null
        \\@@ -1 +0,0 @@
        \\-v0
        \\--- /dev/null
        \\+++ b/exec2.sh
        \\@@ -0,0 +1 @@
        \\+v1
        \\--- a/exec2.sh
        \\+++ b/exec2.sh
        \\@@ -1 +1 @@
        \\-v1
        \\+v2
        \\
    ;
    try patcher.applyUnifiedDiffText(alloc, io, pkg_dir, del_create_mod);
    const st_dcm = try fsopen.statNoFollow(alloc, pkg_h.fd, "exec2.sh");
    try std.testing.expectEqual(@as(u32, 0), st_dcm.mode & 0o111);
    const dcm_bytes = try fsopen.readAlloc(alloc, pkg_h.fd, "exec2.sh", .{ .source = .project, .max_bytes = 64 });
    defer alloc.free(dcm_bytes);
    try std.testing.expectEqualStrings("v2\n", dcm_bytes);

    // 6. (n1) Containment refusal (symlink) sets R7; write IO failure (read-only dir) sets R9.
    var diag_link: patcher.Diagnostic = .{};
    try std.testing.expectError(
        patcher.PatchError.PatchTargetEscape,
        patcher.applyUnifiedDiffTextDiag(alloc, io, pkg_dir, link_diff, &diag_link),
    );
    try std.testing.expectEqualStrings("R7", diag_link.ruleId());

    if (std.c.geteuid() != 0) {
        try tmp.dir.createDirPath(io, "pkg/rodir");
        try tmp.dir.writeFile(io, .{ .sub_path = "pkg/rodir/f.txt", .data = "old\n" });
        const rodir_z = try std.fmt.allocPrintSentinel(alloc, "{s}/pkg/rodir", .{root}, 0);
        defer alloc.free(rodir_z);
        try std.testing.expectEqual(@as(c_int, 0), c_pos.chmod(rodir_z.ptr, 0o555));
        defer _ = c_pos.chmod(rodir_z.ptr, 0o755);
        const ro_diff =
            \\--- a/rodir/f.txt
            \\+++ b/rodir/f.txt
            \\@@ -1 +1 @@
            \\-old
            \\+new
            \\
        ;
        var diag_io: patcher.Diagnostic = .{};
        try std.testing.expectError(
            patcher.PatchError.IoFailed,
            patcher.applyUnifiedDiffTextDiag(alloc, io, pkg_dir, ro_diff, &diag_io),
        );
        try std.testing.expectEqualStrings("R9", diag_io.ruleId());
    }
}

test "patcher (round 2): trailing header space (B1), out-of-order/overlap hunks (R2), missing modify old_count=0 (R8), direct R5" {
    const alloc = std.testing.allocator;
    const io = std.testing.io;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try std.fmt.allocPrint(alloc, ".zig-cache/tmp/{s}", .{&tmp.sub_path});
    defer alloc.free(root);
    try tmp.dir.createDirPath(io, "pkg");
    const pkg_dir = try std.fmt.allocPrint(alloc, "{s}/pkg", .{root});
    defer alloc.free(pkg_dir);

    try tmp.dir.writeFile(io, .{ .sub_path = "pkg/f.txt", .data = "one\ntwo\nthree\nfour\nfive\nsix\n" });

    // B1: trailing space in ---/+++ header path must be refused as R7, leaving f.txt unchanged.
    const trailing_space =
        "--- a/f.txt \n" ++
        "+++ b/f.txt \n" ++
        "@@ -1,2 +1,2 @@\n" ++
        "-one\n" ++
        "+ONE\n" ++
        " two\n";
    var diag_b1: patcher.Diagnostic = .{};
    try std.testing.expectError(
        patcher.PatchError.InvalidPatchFormat,
        patcher.applyUnifiedDiffTextDiag(alloc, io, pkg_dir, trailing_space, &diag_b1),
    );
    try std.testing.expectEqualStrings("R7", diag_b1.ruleId());

    const trailing_space_before_tab =
        "--- a/f.txt \t2026-01-01\n" ++
        "+++ b/f.txt \t2026-01-01\n" ++
        "@@ -1,2 +1,2 @@\n" ++
        "-one\n" ++
        "+ONE\n" ++
        " two\n";
    var diag_b1b: patcher.Diagnostic = .{};
    try std.testing.expectError(
        patcher.PatchError.InvalidPatchFormat,
        patcher.applyUnifiedDiffTextDiag(alloc, io, pkg_dir, trailing_space_before_tab, &diag_b1b),
    );
    try std.testing.expectEqualStrings("R7", diag_b1b.ruleId());

    // T1a: out-of-order hunks (second hunk starts before first hunk ends) refused as R2.
    const out_of_order =
        \\--- a/f.txt
        \\+++ b/f.txt
        \\@@ -4,3 +4,3 @@
        \\ four
        \\-five
        \\+FIVE
        \\ six
        \\@@ -1,2 +1,2 @@
        \\-one
        \\+ONE
        \\ two
        \\
    ;
    var diag_ooo: patcher.Diagnostic = .{};
    try std.testing.expectError(
        patcher.PatchError.PatchContextMismatch,
        patcher.applyUnifiedDiffTextDiag(alloc, io, pkg_dir, out_of_order, &diag_ooo),
    );
    try std.testing.expectEqualStrings("R2", diag_ooo.ruleId());

    // T1b: overlapping hunks refused as R2.
    const overlapping =
        \\--- a/f.txt
        \\+++ b/f.txt
        \\@@ -1,3 +1,3 @@
        \\ one
        \\-two
        \\+TWO
        \\ three
        \\@@ -2,3 +2,3 @@
        \\ two
        \\-three
        \\+THREE
        \\ four
        \\
    ;
    var diag_ovl: patcher.Diagnostic = .{};
    try std.testing.expectError(
        patcher.PatchError.PatchContextMismatch,
        patcher.applyUnifiedDiffTextDiag(alloc, io, pkg_dir, overlapping, &diag_ovl),
    );
    try std.testing.expectEqualStrings("R2", diag_ovl.ruleId());

    // Verify f.txt is still byte-identical after all refusals above.
    const untouched = try tmp.dir.readFileAlloc(io, "pkg/f.txt", alloc, .limited(256));
    defer alloc.free(untouched);
    try std.testing.expectEqualStrings("one\ntwo\nthree\nfour\nfive\nsix\n", untouched);

    // Positive control: tab-separated timestamp after clean path still applies.
    const with_tab_ts =
        "--- a/f.txt\t2026-01-01 00:00:00\n" ++
        "+++ b/f.txt\t2026-01-01 00:00:00\n" ++
        "@@ -1,2 +1,2 @@\n" ++
        "-one\n" ++
        "+ONE\n" ++
        " two\n";
    try patcher.applyUnifiedDiffText(alloc, io, pkg_dir, with_tab_ts);
    const after_ts = try tmp.dir.readFileAlloc(io, "pkg/f.txt", alloc, .limited(256));
    defer alloc.free(after_ts);
    try std.testing.expectEqualStrings("ONE\ntwo\nthree\nfour\nfive\nsix\n", after_ts);

    // T1c: modify section on a missing file with an insert-only hunk (old_count == 0) refused as R8.
    const modify_missing =
        \\--- a/missing.txt
        \\+++ b/missing.txt
        \\@@ -0,0 +1,1 @@
        \\+hello
        \\
    ;
    var diag_r8: patcher.Diagnostic = .{};
    try std.testing.expectError(
        patcher.PatchError.PatchContextMismatch,
        patcher.applyUnifiedDiffTextDiag(alloc, io, pkg_dir, modify_missing, &diag_r8),
    );
    try std.testing.expectEqualStrings("R8", diag_r8.ruleId());
    try std.testing.expectError(error.FileNotFound, tmp.dir.access(io, "pkg/missing.txt", .{}));

    // T1d: direct applyHunks / applyHunksDiag rejects a line lacking '\n' before the final line (R5).
    const r5_lines = [_]patcher.HunkLine{
        .{ .kind = .del, .bytes = "a\n" },
        .{ .kind = .add, .bytes = "no_nl" },
        .{ .kind = .ctx, .bytes = "b\n" },
    };
    const r5_hunks = [_]patcher.Hunk{.{
        .old_start = 1,
        .old_count = 2,
        .new_start = 1,
        .new_count = 2,
        .header_line = 3,
        .lines = &r5_lines,
    }};
    var diag_r5: patcher.Diagnostic = .{};
    try std.testing.expectError(
        patcher.PatchError.InvalidPatchFormat,
        patcher.applyHunksDiag(alloc, "a\nb\n", &r5_hunks, &diag_r5),
    );
    try std.testing.expectEqualStrings("R5", diag_r5.ruleId());
    try std.testing.expectError(
        patcher.PatchError.InvalidPatchFormat,
        patcher.applyHunks(alloc, "a\nb\n", &r5_hunks),
    );
}

test "patcher #697: hunk header starts/counts above i64 max fail closed without panic or wrap" {
    const alloc = std.testing.allocator;
    const io = std.testing.io;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.createDirPath(io, "pkg/src");
    try tmp.dir.writeFile(io, .{ .sub_path = "pkg/src/value.txt", .data = "original\n" });

    var pkg_buf: [std.posix.PATH_MAX]u8 = undefined;
    const pkg_len = try tmp.dir.realPathFile(io, "pkg", &pkg_buf);
    const pkg_dir = pkg_buf[0..pkg_len];

    // Case 1: old_start and new_start == 2^63 (> maxInt(i64)) must refuse cleanly with R2.
    {
        const diff =
            \\--- a/src/value.txt
            \\+++ b/src/value.txt
            \\@@ -9223372036854775808,1 +9223372036854775808,1 @@
            \\-original
            \\+patched
            \\
        ;
        var diag: patcher.Diagnostic = .{};
        try std.testing.expectError(
            patcher.PatchError.PatchContextMismatch,
            patcher.applyUnifiedDiffTextDiag(alloc, io, pkg_dir, diff, &diag),
        );
        try std.testing.expectEqualStrings("R2", diag.ruleId());
    }

    // Case 2: new_start == maxInt(u64) must refuse cleanly with R2a.
    {
        const diff =
            \\--- a/src/value.txt
            \\+++ b/src/value.txt
            \\@@ -1,1 +18446744073709551615,1 @@
            \\-original
            \\+patched
            \\
        ;
        var diag: patcher.Diagnostic = .{};
        try std.testing.expectError(
            patcher.PatchError.InvalidPatchFormat,
            patcher.applyUnifiedDiffTextDiag(alloc, io, pkg_dir, diff, &diag),
        );
        try std.testing.expectEqualStrings("R2a", diag.ruleId());
    }

    // Case 3: insertion hunk with old_count == 0 and old_start == maxInt(u64).
    // With i64 wrapping, (-1) + 1 == 0 would spuriously match new_start == 0 and skip R2a.
    {
        const diff =
            \\--- a/src/value.txt
            \\+++ b/src/value.txt
            \\@@ -18446744073709551615,0 +0,1 @@
            \\+added
            \\
        ;
        var diag: patcher.Diagnostic = .{};
        try std.testing.expectError(
            patcher.PatchError.InvalidPatchFormat,
            patcher.applyUnifiedDiffTextDiag(alloc, io, pkg_dir, diff, &diag),
        );
        try std.testing.expectEqualStrings("R2a", diag.ruleId());
    }

    // Case 4: insertion hunk with old_count == 0 and old_start == maxInt(i64)
    // (old_start + 1 == 2^63 overflows i64 even though old_start fits in i64).
    {
        const diff =
            \\--- a/src/value.txt
            \\+++ b/src/value.txt
            \\@@ -9223372036854775807,0 +9223372036854775808,1 @@
            \\+added
            \\
        ;
        var diag: patcher.Diagnostic = .{};
        try std.testing.expectError(
            patcher.PatchError.PatchContextMismatch,
            patcher.applyUnifiedDiffTextDiag(alloc, io, pkg_dir, diff, &diag),
        );
        try std.testing.expectEqualStrings("R2", diag.ruleId());
    }

    // Case 5: direct applyHunksDiag call with huge old_count must not overflow start_pos + old_count.
    // With a 1-line file and old_start == 2, start_pos == 1 passes R2 position bounds while
    // `start_pos + maxInt(usize)` overflows usize in the old addition check.
    {
        const hunks = [_]patcher.Hunk{.{
            .old_start = 2,
            .old_count = std.math.maxInt(usize),
            .new_start = 2,
            .new_count = 1,
            .header_line = 3,
            .lines = &.{},
        }};
        var diag: patcher.Diagnostic = .{};
        try std.testing.expectError(
            patcher.PatchError.PatchContextMismatch,
            patcher.applyHunksDiag(alloc, "original\n", &hunks, &diag),
        );
        try std.testing.expectEqualStrings("R2", diag.ruleId());
    }

    // Case 6: direct applyHunksDiag call with new_count == maxInt(usize) updates line_delta
    // without @intCast panic/wrap and causes the second hunk to fail R2a cleanly.
    {
        const hunks = [_]patcher.Hunk{
            .{
                .old_start = 1,
                .old_count = 1,
                .new_start = 1,
                .new_count = std.math.maxInt(usize),
                .header_line = 3,
                .lines = &.{.{ .kind = .ctx, .bytes = "a\n" }},
            },
            .{
                .old_start = 2,
                .old_count = 1,
                .new_start = 2,
                .new_count = 1,
                .header_line = 5,
                .lines = &.{.{ .kind = .ctx, .bytes = "b\n" }},
            },
        };
        var diag: patcher.Diagnostic = .{};
        try std.testing.expectError(
            patcher.PatchError.InvalidPatchFormat,
            patcher.applyHunksDiag(alloc, "a\nb\n", &hunks, &diag),
        );
        try std.testing.expectEqualStrings("R2a", diag.ruleId());
    }

    // Target file must remain untouched across all refused patches.
    const unchanged = try tmp.dir.readFileAlloc(io, "pkg/src/value.txt", alloc, .limited(1024));
    defer alloc.free(unchanged);
    try std.testing.expectEqualStrings("original\n", unchanged);
}

test "#962: patcher_table_test collectTree is OOM-safe" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    try tmp.dir.createDirPath(io, "pkg/sub");
    try tmp.dir.writeFile(io, .{ .sub_path = "pkg/a.txt", .data = "alpha\n" });
    try tmp.dir.writeFile(io, .{ .sub_path = "pkg/sub/b.txt", .data = "beta\n" });

    const pkg_dir = try std.fmt.allocPrint(gpa, ".zig-cache/tmp/{s}/pkg", .{&tmp.sub_path});
    defer gpa.free(pkg_dir);

    const Helpers = struct {
        fn call(a: Allocator, dir: []const u8) !void {
            const files = try collectTree(a, dir);
            defer {
                for (files) |f| {
                    a.free(f.path);
                    a.free(f.bytes);
                }
                a.free(files);
            }
            try std.testing.expectEqual(@as(usize, 2), files.len);
        }
    };

    try std.testing.checkAllAllocationFailures(gpa, Helpers.call, .{pkg_dir});
}
