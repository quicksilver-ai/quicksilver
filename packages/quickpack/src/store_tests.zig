//! Tests for the store path owner (#336 PR 1): parser refusals, no-follow
//! store walk, missing-folder policy and handle-based readers.

const std = @import("std");
const builtin = @import("builtin");
const manifest = @import("manifest.zig");
const dep_manifest = @import("dep_manifest.zig");
const fetcher = @import("fetcher.zig");
const license = @import("license.zig");
const store = @import("store.zig");

comptime {
    _ = @import("flush_tests.zig");
}

const posix_c = struct {
    extern "c" fn symlink(target: [*:0]const u8, path: [*:0]const u8) c_int;
};

fn symlinkPath(a: std.mem.Allocator, target: []const u8, path: []const u8) !void {
    const tz = try a.dupeSentinel(u8, target, 0);
    defer a.free(tz);
    const pz = try a.dupeSentinel(u8, path, 0);
    defer a.free(pz);
    try std.testing.expectEqual(@as(c_int, 0), posix_c.symlink(tz.ptr, pz.ptr));
}

fn lockWithInstallPath(a: std.mem.Allocator, kind: []const u8, name: []const u8, install_path: []const u8) ![]u8 {
    return std.fmt.allocPrint(a,
        \\version: 4
        \\sections:
        \\  metal/macos/arm64:
        \\    backend: metal
        \\    os: macos
        \\    arch: arm64
        \\    resolution: null
        \\    packages:
        \\      {s}:
        \\        kind: {s}
        \\        source: path
        \\        resolved: path:upstream
        \\        base_identity_sha256: "qpk-base-inputs-v1:0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"
        \\        install_path: "{s}"
        \\        sha256: "sha256-tree-v2:0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"
        \\        edges:
        \\          - from: "root:app"
        \\            want: head
        \\
    , .{ name, kind, install_path });
}

test "store: parser refuses every non-canonical install_path" {
    const a = std.testing.allocator;
    const bad = [_]struct { kind: []const u8, name: []const u8, path: []const u8, want: anyerror }{
        .{ .kind = "libs", .name = "demo", .path = "/abs/dir/demo", .want = error.InvalidLockfile },
        .{ .kind = "libs", .name = "demo", .path = "../demo", .want = error.InvalidLockfile },
        .{ .kind = "libs", .name = "demo", .path = ".quickpack/../../x/demo", .want = error.InvalidLockfile },
        .{ .kind = "libs", .name = "demo", .path = ".quickpack/demo", .want = error.InvalidLockfile },
        .{ .kind = "libs", .name = "demo", .path = ".quickpack/libs/other/demo", .want = error.InvalidLockfile },
        .{ .kind = "libs", .name = "demo", .path = ".quickpack/kernels/demo", .want = error.InvalidLockfile },
        .{ .kind = "libs", .name = "demo", .path = "demo2", .want = error.InvalidLockfile },
        .{ .kind = "libs", .name = "demo", .path = ".quickpack/libs/Demo", .want = error.InvalidLockfile },
        .{ .kind = "libs", .name = "demo", .path = "./.quickpack/libs/demo", .want = error.InvalidLockfile },
        .{ .kind = "libs", .name = "demo", .path = ".quickpack//libs/demo", .want = error.InvalidLockfile },
        .{ .kind = "libs", .name = "demo", .path = ".quickpack/libs/demo/", .want = error.InvalidLockfile },
        .{ .kind = "libs", .name = "demo", .path = ".quickpack\\libs\\demo", .want = error.InvalidEscape },
        .{ .kind = "libs", .name = "demo", .path = ".quickpack/libs/de\x01mo", .want = error.ForbiddenCharacter },
        .{ .kind = "libs", .name = "demo", .path = "", .want = error.InvalidLockfile },
    };
    for (bad) |b| {
        const text = try lockWithInstallPath(a, b.kind, b.name, b.path);
        defer a.free(text);
        try std.testing.expectError(b.want, manifest.Lockfile.decodeForReader(a, text));
    }
    const good = try lockWithInstallPath(a, "libs", "demo", ".quickpack/libs/demo");
    defer a.free(good);
    var lf = try manifest.Lockfile.decodeForReader(a, good);
    defer lf.deinit();
    try std.testing.expectEqual(@as(usize, 1), lf.sections.items[0].entries.items.len);
    const out = try lf.serialize(a);
    defer a.free(out);
    try std.testing.expect(std.mem.indexOf(u8, out, "        install_path: .quickpack/libs/demo\n") != null);
}

test "store: symlinked store components give PathEscape and no outside text" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    const cwd = std.Io.Dir.cwd();
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}", .{&tmp.sub_path});
    defer a.free(root);
    const proj = try std.fmt.allocPrint(a, "{s}/project", .{root});
    defer a.free(proj);
    const proj_zp = try std.fmt.allocPrint(a, "{s}/project/.quickpack", .{root});
    defer a.free(proj_zp);
    const proj_libs = try std.fmt.allocPrint(a, "{s}/project/.quickpack/libs", .{root});
    defer a.free(proj_libs);
    const proj_pkg = try std.fmt.allocPrint(a, "{s}/project/.quickpack/libs/okpkg", .{root});
    defer a.free(proj_pkg);
    const outside = try std.fmt.allocPrint(a, "{s}/outside", .{root});
    defer a.free(outside);
    const outside_libs = try std.fmt.allocPrint(a, "{s}/outside/libs", .{root});
    defer a.free(outside_libs);
    const outside_pkg = try std.fmt.allocPrint(a, "{s}/outside/libs/okpkg", .{root});
    defer a.free(outside_pkg);

    try tmp.dir.createDirPath(io, "project/.quickpack/libs/okpkg");
    try tmp.dir.writeFile(io, .{
        .sub_path = "project/.quickpack/libs/okpkg/LICENSE",
        .data = "MIT License\nCopyright 2026 Inside\nPermission is hereby granted, free of charge.\n",
    });
    try tmp.dir.createDirPath(io, "outside/libs/okpkg");
    try tmp.dir.writeFile(io, .{
        .sub_path = "outside/libs/okpkg/LICENSE",
        .data = "MIT License\nCopyright 2026 OUTSIDE-MARKER\nPermission is hereby granted, free of charge.\n",
    });

    // 1. `.quickpack/libs` replaced by a symlink to outside/libs.
    try cwd.deleteTree(io, proj_libs);
    try symlinkPath(a, outside_libs, proj_libs);
    {
        var opened_st = try store.Store.open(a, proj, .live);
        defer opened_st.deinit(a);
        const st = &opened_st.ok;
        var op_pkg = try st.openPackage(.lib, "okpkg");
        defer op_pkg.deinit(a);
        try std.testing.expect(op_pkg == .wrong_type);
        try std.testing.expectEqualStrings(".quickpack/libs/okpkg", op_pkg.wrong_type.path);
        var op_kind = try st.openKind(.lib);
        defer op_kind.deinit(a);
        try std.testing.expect(op_kind == .wrong_type);
    }

    // 2. `.quickpack/libs/okpkg` symlinked to outside/libs/okpkg.
    try cwd.deleteTree(io, proj_libs);
    try tmp.dir.createDirPath(io, "project/.quickpack/libs");
    try symlinkPath(a, outside_pkg, proj_pkg);
    {
        var opened_st = try store.Store.open(a, proj, .live);
        defer opened_st.deinit(a);
        const st = &opened_st.ok;
        var op_pkg = try st.openPackage(.lib, "okpkg");
        defer op_pkg.deinit(a);
        try std.testing.expect(op_pkg == .wrong_type);
        try std.testing.expectEqualStrings(".quickpack/libs/okpkg", op_pkg.wrong_type.path);
    }

    // 3. `.quickpack` itself replaced by a symlink to an outside folder.
    try cwd.deleteTree(io, proj_zp);
    try symlinkPath(a, outside, proj_zp);
    {
        var op_st = try store.Store.open(a, proj, .live);
        defer op_st.deinit(a);
        try std.testing.expect(op_st == .wrong_type);
    }

    // 4. Clean store reads the real path and the report never shows outside text.
    try cwd.deleteFile(io, proj_zp);
    try tmp.dir.createDirPath(io, "project/.quickpack/libs/okpkg");
    try tmp.dir.writeFile(io, .{
        .sub_path = "project/.quickpack/libs/okpkg/LICENSE",
        .data = "MIT License\nCopyright 2026 Inside\nPermission is hereby granted, free of charge.\n",
    });
    {
        var opened_st = try store.Store.open(a, proj, .live);
        defer opened_st.deinit(a);
        const st = &opened_st.ok;
        var opened_pkg = try st.openPackage(.lib, "okpkg");
        defer opened_pkg.deinit(a);
        const pkg = &opened_pkg.ok;
        try std.testing.expectEqualStrings(".quickpack/libs/okpkg", pkg.path);
        var rep = try license.checkPackageLicense(a, io, pkg, true, null);
        defer rep.deinit();
        try std.testing.expectEqualStrings("MIT", rep.primary_license.?);
    }
}

test "store: in-package symlink stays legal, escaping symlink refused by verifyGeneration" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    const cwd = std.Io.Dir.cwd();
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}", .{&tmp.sub_path});
    defer a.free(root);
    const proj = try std.fmt.allocPrint(a, "{s}/project", .{root});
    defer a.free(proj);
    const store_root = try std.fmt.allocPrint(a, "{s}/project/.quickpack", .{root});
    defer a.free(store_root);
    const alias = try std.fmt.allocPrint(a, "{s}/project/.quickpack/libs/okpkg/lib/alias.txt", .{root});
    defer a.free(alias);

    try tmp.dir.createDirPath(io, "project/.quickpack/libs/okpkg/lib");
    try tmp.dir.writeFile(io, .{ .sub_path = "project/.quickpack/libs/okpkg/data.txt", .data = "v1\n" });
    try symlinkPath(a, "../data.txt", alias);

    var opened_st = try store.Store.open(a, proj, .live);
    defer opened_st.deinit(a);
    const st = &opened_st.ok;
    var opened_pkg = try st.openPackage(.lib, "okpkg");
    defer opened_pkg.deinit(a);
    const pkg = &opened_pkg.ok;
    const pkg_hex = try fetcher.hashTreeFd(a, pkg.fd);
    const v2 = try manifest.formatTreeDigestV2(a, &pkg_hex);
    defer a.free(v2);

    var lf = manifest.Lockfile.init(a);
    defer lf.deinit();
    try lf.entries.append(a, .{
        .name = try a.dupe(u8, "okpkg"),
        .kind = .lib,
        .source = .path,
        .resolved = try a.dupe(u8, "path:upstream"),
        .sha256 = try a.dupe(u8, v2),
    });
    // Relative in-package symlink is legal and hashed as link text.
    try fetcher.verifyGeneration(a, store_root, &lf);

    // A symlink that escapes the package is refused.
    try cwd.deleteFile(io, alias);
    try symlinkPath(a, "/tmp/evil.dylib", alias);
    try std.testing.expectError(error.PathEscape, fetcher.verifyGeneration(a, store_root, &lf));
}

test "store: missing package folder policy" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}", .{&tmp.sub_path});
    defer a.free(root);
    const proj = try std.fmt.allocPrint(a, "{s}/project", .{root});
    defer a.free(proj);
    try tmp.dir.createDirPath(io, "project/.quickpack/libs");

    var opened_st = try store.Store.open(a, proj, .live);
    defer opened_st.deinit(a);
    const st = &opened_st.ok;
    {
        var op_missing = try st.openPackage(.lib, "missing");
        defer op_missing.deinit(a);
        try std.testing.expect(op_missing == .missing);
        try std.testing.expectEqualStrings(".quickpack/libs/missing", op_missing.missing.path);
    }

    var lf = manifest.Lockfile.init(a);
    defer lf.deinit();
    try lf.entries.append(a, .{
        .name = try a.dupe(u8, "missing"),
        .kind = .lib,
        .source = .path,
        .resolved = try a.dupe(u8, "path:upstream"),
        .sha256 = try a.dupe(u8, "sha256-tree-v2:0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"),
    });
    try std.testing.expectError(error.PackageNotInstalled, lf.generateNotices(a, io, st, "app", "0.1.0"));
}

fn countOpenFds() !usize {
    const dir_path: [*:0]const u8 = if (builtin.os.tag == .macos) "/dev/fd" else "/proc/self/fd";
    const dirp = std.c.opendir(dir_path) orelse return error.OpenFdDirFailed;
    defer _ = std.c.closedir(dirp);
    var count: usize = 0;
    while (std.c.readdir(dirp)) |ent| {
        const name = std.mem.sliceTo(@as([*:0]const u8, @ptrCast(&ent.name)), 0);
        if (std.mem.eql(u8, name, ".") or std.mem.eql(u8, name, "..")) continue;
        count += 1;
    }
    return count;
}

test "store: Store.open closes intermediate project fd (no fd leak)" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}", .{&tmp.sub_path});
    defer a.free(root);
    const proj = try std.fmt.allocPrint(a, "{s}/project", .{root});
    defer a.free(proj);
    try tmp.dir.createDirPath(io, "project/.quickpack/libs");
    try tmp.dir.createDirPath(io, "project/.qpk-history/slot1/store/libs");

    const before = try countOpenFds();
    var i: usize = 0;
    while (i < 32) : (i += 1) {
        var live = try store.Store.open(a, proj, .live);
        try std.testing.expect(live == .ok);
        live.deinit(a);
        var stage = try store.Store.open(a, proj, .{ .stage = "slot1" });
        try std.testing.expect(stage == .ok);
        stage.deinit(a);
        var missing_stage = try store.Store.open(a, proj, .{ .stage = "missing" });
        try std.testing.expect(missing_stage == .missing);
        missing_stage.deinit(a);
    }
    const after = try countOpenFds();
    try std.testing.expectEqual(before, after);
}

test "store: openBeneath refuses dot, dotdot, empty, and empty-segment rel paths" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}", .{&tmp.sub_path});
    defer a.free(root);
    const proj = try std.fmt.allocPrint(a, "{s}/project", .{root});
    defer a.free(proj);
    try tmp.dir.createDirPath(io, "project/.quickpack/a/b");
    try tmp.dir.createDirPath(io, "project/.quickpack/b");

    var opened_st = try store.Store.open(a, proj, .live);
    defer opened_st.deinit(a);
    const st = &opened_st.ok;

    // Positive control: valid nested relative path opens cleanly.
    const ok_fd = try store.openBeneath(a, st.fd, "a/b");
    _ = std.c.close(ok_fd);

    for ([_][]const u8{
        "a/../b",
        ".",
        "..",
        "a/./b",
        "a//b",
        "",
        "/a",
        "a/",
    }) |bad_rel| {
        try std.testing.expectError(error.PathEscape, store.openBeneath(a, st.fd, bad_rel));
    }
}

test "store: readFdAlloc and readRegular refuse oversize at cap+1 without truncation" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}", .{&tmp.sub_path});
    defer a.free(root);

    const exact_len: usize = 65536 + 7;
    const exact_buf = try a.alloc(u8, exact_len);
    defer a.free(exact_buf);
    @memset(exact_buf, 'A');
    exact_buf[exact_len - 1] = 'Z';
    try tmp.dir.writeFile(io, .{ .sub_path = "exact.bin", .data = exact_buf });

    const over_buf = try a.alloc(u8, exact_len + 1);
    defer a.free(over_buf);
    @memset(over_buf, 'B');
    try tmp.dir.writeFile(io, .{ .sub_path = "over.bin", .data = over_buf });

    var dir = try store.Dir.openPath(a, root);
    defer dir.close();

    const got = try dir.readRegular("exact.bin", exact_len);
    defer a.free(got);
    try std.testing.expectEqualSlices(u8, exact_buf, got);
    try std.testing.expectError(error.FileTooBig, dir.readRegular("over.bin", exact_len));
    try std.testing.expectError(error.FileTooBig, dir.readRegular("exact.bin", exact_len - 1));
}

test "store: dep_manifest refuses oversize quickpack.yaml and .quickpack-adapted.yaml at cap+1" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}", .{&tmp.sub_path});
    defer a.free(root);

    const cap: usize = 4 * 1024 * 1024;
    const header = "package:\n  name: bigdep\n  version: 0.1.0\n  license: MIT\n# ";
    const over = try a.alloc(u8, cap + 1);
    defer a.free(over);
    @memcpy(over[0..header.len], header);
    @memset(over[header.len..], 'x');

    try tmp.dir.writeFile(io, .{ .sub_path = manifest.MANIFEST_FILE, .data = over });
    {
        var dir = try store.Dir.openPath(a, root);
        defer dir.close();
        try std.testing.expectError(error.FileTooBig, dep_manifest.sourceManifest(a, &dir));
    }

    try tmp.dir.deleteFile(io, manifest.MANIFEST_FILE);
    try tmp.dir.writeFile(io, .{ .sub_path = manifest.ADAPTED_MANIFEST_FILE, .data = over });
    {
        var dir = try store.Dir.openPath(a, root);
        defer dir.close();
        try std.testing.expectError(error.FileTooBig, dep_manifest.sourceManifest(a, &dir));
        const entry: manifest.LockEntry = .{
            .name = @constCast("big"),
            .kind = .lib,
            .source = .path,
            .resolved = @constCast(""),
            .sha256 = @constCast(""),
            .adapter = @constCast("raw_asset"),
        };
        try std.testing.expectError(error.FileTooBig, dep_manifest.installedManifest(a, &dir, &entry));
    }
}

test "store: preserveMonorepoAttribution refuses oversize LICENSE at cap+1 without copying" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}", .{&tmp.sub_path});
    defer a.free(root);
    const src = try std.fmt.allocPrint(a, "{s}/src", .{root});
    defer a.free(src);
    const dst = try std.fmt.allocPrint(a, "{s}/dst", .{root});
    defer a.free(dst);
    try tmp.dir.createDirPath(io, "src");
    try tmp.dir.createDirPath(io, "dst");

    const over = try a.alloc(u8, 256 * 1024 + 1);
    defer a.free(over);
    @memset(over, 'L');
    try tmp.dir.writeFile(io, .{ .sub_path = "src/LICENSE", .data = over });

    try std.testing.expectError(error.FileTooBig, license.preserveMonorepoAttribution(a, io, src, dst));
    const dst_lic = tmp.dir.openFile(io, "dst/LICENSE", .{});
    if (dst_lic) |f| {
        f.close(io);
        return error.TestUnexpectedResult;
    } else |_| {}
}

test "store: generateNotices refuses oversize LICENSE and NOTICE at cap+1" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}", .{&tmp.sub_path});
    defer a.free(root);
    const proj = try std.fmt.allocPrint(a, "{s}/project", .{root});
    defer a.free(proj);
    try tmp.dir.createDirPath(io, "project/.quickpack/libs/biglic");

    const over = try a.alloc(u8, 128 * 1024 + 1);
    defer a.free(over);
    @memset(over, 'M');
    try tmp.dir.writeFile(io, .{ .sub_path = "project/.quickpack/libs/biglic/LICENSE", .data = over });

    var lf = manifest.Lockfile.init(a);
    defer lf.deinit();
    try lf.entries.append(a, .{
        .name = try a.dupe(u8, "biglic"),
        .kind = .lib,
        .source = .path,
        .resolved = try a.dupe(u8, "path:upstream"),
        .sha256 = try a.dupe(u8, "sha256-tree-v2:0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"),
    });

    var opened_st = try store.Store.open(a, proj, .live);
    defer opened_st.deinit(a);
    const st = &opened_st.ok;
    try std.testing.expectError(error.FileTooBig, lf.generateNotices(a, io, st, "app", "0.1.0"));

    try tmp.dir.writeFile(io, .{ .sub_path = "project/.quickpack/libs/biglic/LICENSE", .data = "MIT License\n" });
    try tmp.dir.writeFile(io, .{ .sub_path = "project/.quickpack/libs/biglic/NOTICE", .data = over });
    try std.testing.expectError(error.FileTooBig, lf.generateNotices(a, io, st, "app", "0.1.0"));
}

test "store: runtimeLibraries and verifyGeneration handle empty lock with absent store and fail closed otherwise" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}", .{&tmp.sub_path});
    defer a.free(root);
    const missing_store = try std.fmt.allocPrint(a, "{s}/absent/.quickpack", .{root});
    defer a.free(missing_store);
    const outside = try std.fmt.allocPrint(a, "{s}/outside", .{root});
    defer a.free(outside);
    const sym_store = try std.fmt.allocPrint(a, "{s}/sym/.quickpack", .{root});
    defer a.free(sym_store);

    try tmp.dir.createDirPath(io, "outside");
    try tmp.dir.createDirPath(io, "sym");
    try symlinkPath(a, outside, sym_store);

    var empty_lf = manifest.Lockfile.init(a);
    defer empty_lf.deinit();

    // Absent store + 0-package lock: no-op.
    try fetcher.runtimeLibraries(a, missing_store, &empty_lf, null);
    try fetcher.verifyGeneration(a, missing_store, &empty_lf);

    // Symlinked store + 0-package lock: still fails closed with PathEscape.
    try std.testing.expectError(error.PathEscape, fetcher.runtimeLibraries(a, sym_store, &empty_lf, null));
    try std.testing.expectError(error.PathEscape, fetcher.verifyGeneration(a, sym_store, &empty_lf));

    // Absent store + expected backend package: HashMismatch.
    var backend_lf = manifest.Lockfile.init(a);
    defer backend_lf.deinit();
    try backend_lf.entries.append(a, .{
        .name = try a.dupe(u8, "mybe"),
        .kind = .backend,
        .source = .path,
        .resolved = try a.dupe(u8, "path:upstream"),
        .sha256 = try a.dupe(u8, "sha256-tree-v2:0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"),
    });
    try std.testing.expectError(error.HashMismatch, fetcher.runtimeLibraries(a, missing_store, &backend_lf, null));
    try std.testing.expectError(error.HashMismatch, fetcher.verifyGeneration(a, missing_store, &backend_lf));
}

test "store (#586): runtimeLibraries write and verify modes preserve exact flat library names across entries" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    const suffix = if (builtin.os.tag == .macos) ".dylib" else ".so";

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}", .{&tmp.sub_path});
    defer a.free(root);
    const store_root = try std.fmt.allocPrint(a, "{s}/.quickpack", .{root});
    defer a.free(store_root);

    const alpha_lib = "libalpha" ++ suffix;
    const beta_lib = "libbeta" ++ suffix;

    try tmp.dir.createDirPath(io, ".quickpack/backends/be_alpha/lib");
    try tmp.dir.createDirPath(io, ".quickpack/backends/be_beta/lib");
    try tmp.dir.writeFile(io, .{ .sub_path = ".quickpack/backends/be_alpha/lib/" ++ alpha_lib, .data = "ALPHA_PAYLOAD\n" });
    try tmp.dir.writeFile(io, .{ .sub_path = ".quickpack/backends/be_beta/lib/" ++ beta_lib, .data = "BETA_PAYLOAD\n" });

    var lf = manifest.Lockfile.init(a);
    defer lf.deinit();
    const dummy_sha = "sha256-tree-v2:0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";
    try lf.entries.append(a, .{
        .name = try a.dupe(u8, "be_alpha"),
        .kind = .backend,
        .source = .path,
        .resolved = try a.dupe(u8, "path:alpha"),
        .sha256 = try a.dupe(u8, dummy_sha),
    });
    try lf.entries.append(a, .{
        .name = try a.dupe(u8, "be_beta"),
        .kind = .backend,
        .source = .path,
        .resolved = try a.dupe(u8, "path:beta"),
        .sha256 = try a.dupe(u8, dummy_sha),
    });

    try fetcher.runtimeLibraries(a, store_root, &lf, io);

    const got_alpha = try tmp.dir.readFileAlloc(io, ".quickpack/backends/" ++ alpha_lib, a, .limited(1024));
    defer a.free(got_alpha);
    try std.testing.expectEqualStrings("ALPHA_PAYLOAD\n", got_alpha);

    const got_beta = try tmp.dir.readFileAlloc(io, ".quickpack/backends/" ++ beta_lib, a, .limited(1024));
    defer a.free(got_beta);
    try std.testing.expectEqualStrings("BETA_PAYLOAD\n", got_beta);

    // Read-verify mode must also succeed against the flat copies.
    try fetcher.runtimeLibraries(a, store_root, &lf, null);
}

test "store (#589): verifySection filters by kind and verifyRuntimeLibrariesTrusted records exact real paths" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    const suffix = if (builtin.os.tag == .macos) ".dylib" else ".so";

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}", .{&tmp.sub_path});
    defer a.free(root);
    const store_root = try std.fmt.allocPrint(a, "{s}/.quickpack", .{root});
    defer a.free(store_root);

    const be_lib = "libwired" ++ suffix;
    try tmp.dir.createDirPath(io, ".quickpack/backends/be_one");
    try tmp.dir.createDirPath(io, ".quickpack/libs/lib_one");
    try tmp.dir.writeFile(io, .{ .sub_path = ".quickpack/backends/be_one/" ++ be_lib, .data = "WIRED_LIB\n" });
    try tmp.dir.writeFile(io, .{ .sub_path = ".quickpack/libs/lib_one/a.txt", .data = "ORIG\n" });

    const be_dir = try std.fmt.allocPrint(a, "{s}/backends/be_one", .{store_root});
    defer a.free(be_dir);
    const be_sha = try fetcher.sha256Path(a, be_dir);
    const lib_dir = try std.fmt.allocPrint(a, "{s}/libs/lib_one", .{store_root});
    defer a.free(lib_dir);
    const lib_sha = try fetcher.sha256Path(a, lib_dir);

    var lf = manifest.Lockfile.init(a);
    defer lf.deinit();
    try lf.entries.append(a, .{
        .name = try a.dupe(u8, "be_one"),
        .kind = .backend,
        .source = .path,
        .resolved = try a.dupe(u8, "path:be"),
        .sha256 = try manifest.formatTreeDigestV2(a, &be_sha),
    });
    try lf.entries.append(a, .{
        .name = try a.dupe(u8, "lib_one"),
        .kind = .lib,
        .source = .path,
        .resolved = try a.dupe(u8, "path:lib"),
        .sha256 = try manifest.formatTreeDigestV2(a, &lib_sha),
    });

    try fetcher.runtimeLibraries(a, store_root, &lf, io);

    // Mutate only the `.lib` entry: full verifyGeneration fails, but backend/kernel filter still passes.
    try tmp.dir.writeFile(io, .{ .sub_path = ".quickpack/libs/lib_one/a.txt", .data = "CHANGED\n" });
    try std.testing.expectError(error.HashMismatch, fetcher.verifyGeneration(a, store_root, &lf));
    const wired_kinds = [_]manifest.DepKind{ .backend, .kernel };
    const os = @tagName(@import("builtin").os.tag);
    try fetcher.verifySection(a, store_root, lf.entries.items, os, .{ .kinds = &wired_kinds }, {});

    var trusted: std.StringHashMapUnmanaged(void) = .empty;
    defer {
        var kit = trusted.keyIterator();
        while (kit.next()) |k| a.free(k.*);
        trusted.deinit(a);
    }
    try fetcher.verifyRuntimeLibrariesTrusted(a, store_root, &lf, &trusted);
    try std.testing.expectEqual(@as(usize, 2), trusted.count());

    const real_store = try fetcher.realpathAlloc(a, store_root);
    defer a.free(real_store);
    const flat_real = try std.fmt.allocPrint(a, "{s}/backends/{s}", .{ real_store, be_lib });
    defer a.free(flat_real);
    const src_real = try std.fmt.allocPrint(a, "{s}/backends/be_one/{s}", .{ real_store, be_lib });
    defer a.free(src_real);
    try std.testing.expect(trusted.contains(flat_real));
    try std.testing.expect(trusted.contains(src_real));

    // Mutating the backend package fails the check of these kinds too.
    try tmp.dir.writeFile(io, .{ .sub_path = ".quickpack/backends/be_one/extra.txt", .data = "TAMPER\n" });
    try std.testing.expectError(error.HashMismatch, fetcher.verifySection(a, store_root, lf.entries.items, os, .{ .kinds = &wired_kinds }, {}));
}

test "store (#1086): Opened outcomes and verifyLockedDigest classify missing, wrong_type, unreadable, mismatch" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}", .{&tmp.sub_path});
    defer a.free(root);
    const proj = try std.fmt.allocPrint(a, "{s}/project", .{root});
    defer a.free(proj);

    try tmp.dir.createDirPath(io, "project/.quickpack/libs/good");
    try tmp.dir.writeFile(io, .{ .sub_path = "project/.quickpack/libs/good/data.txt", .data = "v1\n" });
    try tmp.dir.writeFile(io, .{ .sub_path = "project/.quickpack/libs/regfile", .data = "not-a-dir\n" });

    var opened_st = try store.Store.open(a, proj, .live);
    defer opened_st.deinit(a);
    const st = &opened_st.ok;

    // Unsafe package name -> wrong_type with distinct reason.
    {
        var op_bad = try st.openPackage(.lib, "../escape");
        defer op_bad.deinit(a);
        try std.testing.expect(op_bad == .wrong_type);
        try std.testing.expectEqualStrings("has an unsafe name", op_bad.wrong_type.reason);
    }

    // Regular file at package slot -> wrong_type carrying canonical path.
    {
        var op_file = try st.openPackage(.lib, "regfile");
        defer op_file.deinit(a);
        try std.testing.expect(op_file == .wrong_type);
        try std.testing.expectEqualStrings(".quickpack/libs/regfile", op_file.wrong_type.path);
    }

    // verifyLockedDigest: match, mismatch, and wrong_type (FIFO inside package).
    var opened_good = try st.openPackage(.lib, "good");
    defer opened_good.deinit(a);
    const pkg = &opened_good.ok;
    const good_hex = try fetcher.hashTreeFd(a, pkg.fd);
    const v2 = try manifest.formatTreeDigestV2(a, &good_hex);
    defer a.free(v2);

    var entry = manifest.LockEntry{
        .name = try a.dupe(u8, "good"),
        .kind = .lib,
        .source = .path,
        .resolved = try a.dupe(u8, "path:good"),
        .sha256 = try a.dupe(u8, v2),
    };
    defer entry.deinit(a);

    {
        var d_ok = try fetcher.verifyLockedDigest(a, pkg, &entry, "cpu/macos/arm64", null);
        defer d_ok.deinit(a);
        try std.testing.expect(d_ok == .match);
    }

    try tmp.dir.writeFile(io, .{ .sub_path = "project/.quickpack/libs/good/data.txt", .data = "tampered\n" });
    {
        var d_mm = try fetcher.verifyLockedDigest(a, pkg, &entry, "cpu/macos/arm64", null);
        defer d_mm.deinit(a);
        try std.testing.expect(d_mm == .mismatch);
        try std.testing.expectEqualStrings("cpu/macos/arm64", d_mm.mismatch.section.?);
    }

    // Unreadable file inside package (non-root) -> verifyLockedDigest returns .unreadable.
    if (std.c.geteuid() != 0) {
        const data_z = try std.fmt.allocPrintSentinel(a, "{s}/project/.quickpack/libs/good/data.txt", .{root}, 0);
        defer a.free(data_z);
        try std.testing.expectEqual(@as(c_int, 0), std.c.chmod(data_z.ptr, 0));
        defer _ = std.c.chmod(data_z.ptr, 0o644);
        var d_ur = try fetcher.verifyLockedDigest(a, pkg, &entry, "cpu/macos/arm64", null);
        defer d_ur.deinit(a);
        try std.testing.expect(d_ur == .unreadable);
        try std.testing.expectEqualStrings(".quickpack/libs/good", d_ur.unreadable.path);
    }

    // Unreadable package folder (non-root) -> openPackage returns .unreadable.
    if (std.c.geteuid() != 0) {
        const good_z = try std.fmt.allocPrintSentinel(a, "{s}/project/.quickpack/libs/good", .{root}, 0);
        defer a.free(good_z);
        try std.testing.expectEqual(@as(c_int, 0), std.c.chmod(good_z.ptr, 0));
        defer _ = std.c.chmod(good_z.ptr, 0o755);
        var op_ur = try st.openPackage(.lib, "good");
        defer op_ur.deinit(a);
        try std.testing.expect(op_ur == .unreadable);
        try std.testing.expectEqualStrings(".quickpack/libs/good", op_ur.unreadable.path);
    }
}
