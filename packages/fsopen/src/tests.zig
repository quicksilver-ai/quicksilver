// SPDX-License-Identifier: Apache-2.0
//! Comprehensive unit test suite for `packages/fsopen`.

const std = @import("std");
const builtin = @import("builtin");
const fsopen = @import("fsopen");
const plugin_boundary = @import("plugin_boundary");

comptime {
    _ = plugin_boundary;
}

const c_test = struct {
    extern "c" fn mkfifo(path: [*:0]const u8, mode: std.c.mode_t) c_int;
    extern "c" fn symlink(target: [*:0]const u8, path: [*:0]const u8) c_int;
    extern "c" fn chmod(path: [*:0]const u8, mode: std.c.mode_t) c_int;
    extern "c" fn fcntl(fd: c_int, cmd: c_int, ...) c_int;
    extern "c" fn socket(domain: c_int, sock_type: c_int, protocol: c_int) c_int;
    extern "c" fn bind(sockfd: c_int, addr: *const anyopaque, addrlen: u32) c_int;
    extern "c" fn usleep(usec: u32) c_int;
    extern "c" fn geteuid() u32;
};

fn tmpRoot(a: std.mem.Allocator, tmp: *std.testing.TmpDir) ![]u8 {
    return std.fmt.allocPrint(a, ".zig-cache/tmp/{s}", .{&tmp.sub_path});
}

fn symlinkPath(a: std.mem.Allocator, target: []const u8, path: []const u8) !void {
    const tz = try a.dupeSentinel(u8, target, 0);
    defer a.free(tz);
    const pz = try a.dupeSentinel(u8, path, 0);
    defer a.free(pz);
    try std.testing.expectEqual(@as(c_int, 0), c_test.symlink(tz.ptr, pz.ptr));
}

fn mkfifoPath(a: std.mem.Allocator, path: []const u8) !void {
    const pz = try a.dupeSentinel(u8, path, 0);
    defer a.free(pz);
    try std.testing.expectEqual(@as(c_int, 0), c_test.mkfifo(pz.ptr, 0o600));
}

fn chmodPath(a: std.mem.Allocator, path: []const u8, mode: std.c.mode_t) !void {
    const pz = try a.dupeSentinel(u8, path, 0);
    defer a.free(pz);
    try std.testing.expectEqual(@as(c_int, 0), c_test.chmod(pz.ptr, mode));
}

test "fsopen: isSafePathComponent rejects traversal, separators, NUL, and empty" {
    try std.testing.expect(fsopen.isSafePathComponent("model-00001-of-00002.safetensors"));
    try std.testing.expect(fsopen.isSafePathComponent("libquickmetal.dylib"));
    try std.testing.expect(!fsopen.isSafePathComponent(""));
    try std.testing.expect(!fsopen.isSafePathComponent("."));
    try std.testing.expect(!fsopen.isSafePathComponent(".."));
    try std.testing.expect(!fsopen.isSafePathComponent("../secret"));
    try std.testing.expect(!fsopen.isSafePathComponent("a/b"));
    try std.testing.expect(!fsopen.isSafePathComponent("a\\b"));
    try std.testing.expect(!fsopen.isSafePathComponent("/etc/passwd"));
    try std.testing.expect(!fsopen.isSafePathComponent("a..b"));
    try std.testing.expect(!fsopen.isSafePathComponent("bad\x00name"));
}

test "fsopen: refuses FIFO, /dev/null, /dev/zero, directory, and UNIX socket without blocking" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try tmpRoot(a, &tmp);
    defer a.free(root);

    // 1. FIFO with watchdog writer thread: open must fail immediately without blocking.
    const fifo_path = try std.fmt.allocPrint(a, "{s}/trap.fifo", .{root});
    defer a.free(fifo_path);
    try mkfifoPath(a, fifo_path);

    const WatchdogCtx = struct {
        path: []const u8,
        done: std.atomic.Value(bool) = .init(false),
        rescued: std.atomic.Value(bool) = .init(false),
    };
    var wctx: WatchdogCtx = .{ .path = fifo_path };
    const watchdog = try std.Thread.spawn(.{}, struct {
        fn run(ctx: *WatchdogCtx) void {
            var waited: usize = 0;
            while (waited < 200) : (waited += 1) {
                if (ctx.done.load(.acquire)) return;
                _ = c_test.usleep(10_000);
            }
            if (ctx.done.load(.acquire)) return;
            ctx.rescued.store(true, .release);
            var buf: [std.fs.max_path_bytes]u8 = undefined;
            if (ctx.path.len < buf.len) {
                @memcpy(buf[0..ctx.path.len], ctx.path);
                buf[ctx.path.len] = 0;
                const z: [*:0]const u8 = buf[0..ctx.path.len :0];
                const fd = std.posix.openatZ(std.posix.AT.FDCWD, z, .{ .ACCMODE = .WRONLY, .NONBLOCK = true }, 0) catch return;
                _ = std.c.close(fd);
            }
        }
    }.run, .{&wctx});

    try std.testing.expectError(
        fsopen.Error.NotRegular,
        fsopen.readAlloc(a, fsopen.CWD, fifo_path, .{ .source = .typed, .max_bytes = 4096 }),
    );
    wctx.done.store(true, .release);
    watchdog.join();
    try std.testing.expect(!wctx.rescued.load(.acquire));

    // 2. /dev/null and /dev/zero -> NotRegular
    try std.testing.expectError(
        fsopen.Error.NotRegular,
        fsopen.readAlloc(a, fsopen.CWD, "/dev/null", .{ .source = .typed, .max_bytes = 4096 }),
    );
    try std.testing.expectError(
        fsopen.Error.NotRegular,
        fsopen.readAlloc(a, fsopen.CWD, "/dev/zero", .{ .source = .typed, .max_bytes = 4096 }),
    );

    // 3. Directory -> NotRegular
    try tmp.dir.createDirPath(io, "subdir");
    const sub_path = try std.fmt.allocPrint(a, "{s}/subdir", .{root});
    defer a.free(sub_path);
    try std.testing.expectError(
        fsopen.Error.NotRegular,
        fsopen.readAlloc(a, fsopen.CWD, sub_path, .{ .source = .typed, .max_bytes = 4096 }),
    );

    // 4. UNIX domain socket -> NotRegular
    const sock_path = try std.fmt.allocPrint(a, "{s}/s.sock", .{root});
    defer a.free(sock_path);
    const sfd = c_test.socket(std.posix.AF.UNIX, std.posix.SOCK.STREAM, 0);
    try std.testing.expect(sfd >= 0);
    defer _ = std.c.close(sfd);
    var addr = std.mem.zeroes(std.posix.sockaddr.un);
    addr.family = std.posix.AF.UNIX;
    if (sock_path.len < addr.path.len) {
        @memcpy(addr.path[0..sock_path.len], sock_path);
        try std.testing.expectEqual(@as(c_int, 0), c_test.bind(sfd, &addr, @sizeOf(std.posix.sockaddr.un)));
        try std.testing.expectError(
            fsopen.Error.NotRegular,
            fsopen.readAlloc(a, fsopen.CWD, sock_path, .{ .source = .typed, .max_bytes = 4096 }),
        );
    }
}

test "fsopen: link policy per source, symlink loops, dangling links, parent links, and traversal" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try tmpRoot(a, &tmp);
    defer a.free(root);

    try tmp.dir.createDirPath(io, "anchor/sub");
    try tmp.dir.createDirPath(io, "outside");
    try tmp.dir.writeFile(io, .{ .sub_path = "anchor/real.txt", .data = "real-data" });
    try tmp.dir.writeFile(io, .{ .sub_path = "outside/ext.txt", .data = "outside-data" });

    const anchor_path = try std.fmt.allocPrint(a, "{s}/anchor", .{root});
    defer a.free(anchor_path);
    const leaf_link = try std.fmt.allocPrint(a, "{s}/anchor/leaf-link.txt", .{root});
    defer a.free(leaf_link);
    try symlinkPath(a, "real.txt", leaf_link);

    const parent_link = try std.fmt.allocPrint(a, "{s}/anchor/dir-link", .{root});
    defer a.free(parent_link);
    try symlinkPath(a, "../outside", parent_link);

    const dangling = try std.fmt.allocPrint(a, "{s}/anchor/dangling.txt", .{root});
    defer a.free(dangling);
    try symlinkPath(a, "no-such-target.txt", dangling);

    const loop_a = try std.fmt.allocPrint(a, "{s}/anchor/loop-a", .{root});
    defer a.free(loop_a);
    const loop_b = try std.fmt.allocPrint(a, "{s}/anchor/loop-b", .{root});
    defer a.free(loop_b);
    try symlinkPath(a, "loop-b", loop_a);
    try symlinkPath(a, "loop-a", loop_b);

    var anchor = try fsopen.openDir(a, fsopen.CWD, anchor_path, .{ .source = .typed, .max_bytes = 0 });
    defer anchor.close();

    // `.typed`, `.home_config`, `.entry` follow leaf symlinks.
    for ([_]fsopen.Source{ .typed, .home_config, .entry }) |src| {
        const got = try fsopen.readAlloc(a, anchor.fd, "leaf-link.txt", .{ .source = src, .max_bytes = 1024 });
        defer a.free(got);
        try std.testing.expectEqualStrings("real-data", got);
    }

    // `.project`, `.field`, `.walk` refuse leaf symlinks, parent symlinks, dangling symlinks, absolute paths, and `..`.
    for ([_]fsopen.Source{ .project, .field, .walk }) |src| {
        try std.testing.expectError(fsopen.Error.IsSymlink, fsopen.readAlloc(a, anchor.fd, "leaf-link.txt", .{ .source = src, .max_bytes = 1024 }));
        try std.testing.expectError(fsopen.Error.IsSymlink, fsopen.readAlloc(a, anchor.fd, "dir-link/ext.txt", .{ .source = src, .max_bytes = 1024 }));
        try std.testing.expectError(fsopen.Error.IsSymlink, fsopen.readAlloc(a, anchor.fd, "dangling.txt", .{ .source = src, .max_bytes = 1024 }));
        try std.testing.expectError(fsopen.Error.PathEscape, fsopen.readAlloc(a, anchor.fd, "../outside/ext.txt", .{ .source = src, .max_bytes = 1024 }));
        try std.testing.expectError(fsopen.Error.PathEscape, fsopen.readAlloc(a, anchor.fd, "/etc/hosts", .{ .source = src, .max_bytes = 1024 }));
        try std.testing.expectError(fsopen.Error.PathEscape, fsopen.readAlloc(a, anchor.fd, "", .{ .source = src, .max_bytes = 1024 }));
    }

    // `.entry` refuses multi-component paths and traversal.
    try std.testing.expectError(fsopen.Error.PathEscape, fsopen.readAlloc(a, anchor.fd, "sub/file.txt", .{ .source = .entry, .max_bytes = 1024 }));
    try std.testing.expectError(fsopen.Error.PathEscape, fsopen.readAlloc(a, anchor.fd, "../outside/ext.txt", .{ .source = .entry, .max_bytes = 1024 }));

    // Middle component that is a regular file gives NotDir (not NotFound).
    try std.testing.expectError(fsopen.Error.NotDir, fsopen.readAlloc(a, anchor.fd, "real.txt/child", .{ .source = .project, .max_bytes = 1024 }));
    try std.testing.expectError(fsopen.Error.NotDir, fsopen.readAlloc(a, anchor.fd, "real.txt/child", .{ .source = .typed, .max_bytes = 1024 }));

    // Symlink loop gives IsSymlink; dangling link under `.typed` gives NotFound.
    try std.testing.expectError(fsopen.Error.IsSymlink, fsopen.readAlloc(a, anchor.fd, "loop-a", .{ .source = .typed, .max_bytes = 1024 }));
    try std.testing.expectError(fsopen.Error.NotFound, fsopen.readAlloc(a, anchor.fd, "dangling.txt", .{ .source = .typed, .max_bytes = 1024 }));
}

test "fsopen: exact max_bytes succeeds, max_bytes+1 gives TooLarge, O_NONBLOCK cleared, mapReadOnly refuses size 0" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try tmpRoot(a, &tmp);
    defer a.free(root);

    const exact_len: usize = 65536 + 13;
    const exact = try a.alloc(u8, exact_len);
    defer a.free(exact);
    @memset(exact, 'K');
    exact[exact_len - 1] = 'Q';
    try tmp.dir.writeFile(io, .{ .sub_path = "exact.bin", .data = exact });
    try tmp.dir.writeFile(io, .{ .sub_path = "empty.bin", .data = "" });

    var dir = try fsopen.openDir(a, fsopen.CWD, root, .{ .source = .typed, .max_bytes = 0 });
    defer dir.close();

    // Exact cap succeeds; cap-1 gives TooLarge.
    const got = try fsopen.readAlloc(a, dir.fd, "exact.bin", .{ .source = .project, .max_bytes = exact_len });
    defer a.free(got);
    try std.testing.expectEqualSlices(u8, exact, got);
    try std.testing.expectError(fsopen.Error.TooLarge, fsopen.readAlloc(a, dir.fd, "exact.bin", .{ .source = .project, .max_bytes = exact_len - 1 }));

    // openFile clears O_NONBLOCK before returning File.
    var f = try fsopen.openFile(a, dir.fd, "exact.bin", .{ .source = .project, .max_bytes = exact_len });
    defer f.close();
    const fl = c_test.fcntl(f.fd, std.c.F.GETFL);
    try std.testing.expect(fl >= 0);
    const nonblock_u32: u32 = @bitCast(std.posix.O{ .NONBLOCK = true });
    const nonblock_bit: c_int = @intCast(nonblock_u32);
    try std.testing.expectEqual(@as(c_int, 0), fl & nonblock_bit);

    // sha256Stream matches sha256Bytes, and sha256Fd matches NIST SHA-256("abc").
    const h_stream = try fsopen.sha256StreamHex(&f);
    const h_bytes = fsopen.sha256BytesHex(exact);
    try std.testing.expectEqualStrings(&h_bytes, &h_stream);
    try tmp.dir.writeFile(io, .{ .sub_path = "abc.bin", .data = "abc" });
    var f_abc = try fsopen.openFile(a, dir.fd, "abc.bin", .{ .source = .project, .max_bytes = 16 });
    defer f_abc.close();
    const abc_hex = std.fmt.bytesToHex(try fsopen.sha256Fd(f_abc.fd), .lower);
    try std.testing.expectEqualStrings("ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad", &abc_hex);

    // globMatch semantics (exact byte *, ?, no escapes, O(N*M) pathological input).
    try std.testing.expect(fsopen.globMatch("*.safetensors", "model-00001-of-00010.safetensors"));
    try std.testing.expect(!fsopen.globMatch("*.safetensors", "README.md"));
    try std.testing.expect(fsopen.globMatch("config.json", "config.json"));
    try std.testing.expect(fsopen.globMatch("model-?????.safetensors", "model-00001.safetensors"));
    try std.testing.expect(fsopen.globMatch("*", ""));
    try std.testing.expect(!fsopen.globMatch("?", ""));
    try std.testing.expect(fsopen.globMatch("a*b", "a/x/b"));
    try std.testing.expect(fsopen.globMatch("**", "x"));
    try std.testing.expect(!fsopen.globMatch("a\\*", "a*"));
    try std.testing.expect(fsopen.globMatch("", ""));
    var aaa: [512]u8 = @splat('a');
    try std.testing.expect(!fsopen.globMatch("*a*a*a*b", &aaa));

    // readPrefix explicitly caps without error.
    var f2 = try fsopen.openFile(a, dir.fd, "exact.bin", .{ .source = .project, .max_bytes = std.math.maxInt(usize) });
    defer f2.close();
    const pfx = try fsopen.readPrefix(a, &f2, 32);
    defer a.free(pfx);
    try std.testing.expectEqual(@as(usize, 32), pfx.len);
    try std.testing.expectEqualSlices(u8, exact[0..32], pfx);

    // mapReadOnly works on non-empty regular file and refuses size 0 before mmap.
    var mapped = try fsopen.mapReadOnly(a, dir.fd, "exact.bin", .{ .source = .typed, .max_bytes = std.math.maxInt(usize) });
    defer mapped.close();
    try std.testing.expectEqualSlices(u8, exact, mapped.data);
    try std.testing.expectError(
        fsopen.Error.NotRegular,
        fsopen.mapReadOnly(a, dir.fd, "empty.bin", .{ .source = .typed, .max_bytes = std.math.maxInt(usize) }),
    );

    // On Linux, verify size-0 procfs file reads to EOF through readAlloc.
    if (builtin.os.tag == .linux) {
        const proc_data = try fsopen.readAlloc(a, fsopen.CWD, "/proc/self/stat", .{ .source = .typed, .max_bytes = 64 * 1024 });
        defer a.free(proc_data);
        try std.testing.expect(proc_data.len > 0);
    }
}

test "fsopen: checkLoadable refuses bare names, @-prefixed names, and FIFOs" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try tmpRoot(a, &tmp);
    defer a.free(root);

    try std.testing.expectError(
        fsopen.Error.PathEscape,
        fsopen.checkLoadable(a, "libquickmetal.dylib", .{ .source = .typed, .max_bytes = std.math.maxInt(usize) }),
    );
    try std.testing.expectError(
        fsopen.Error.PathEscape,
        fsopen.checkLoadable(a, "@rpath/libquickmetal.dylib", .{ .source = .typed, .max_bytes = std.math.maxInt(usize) }),
    );

    const fifo_lib = try std.fmt.allocPrint(a, "{s}/libtrap.dylib", .{root});
    defer a.free(fifo_lib);
    try mkfifoPath(a, fifo_lib);
    try std.testing.expectError(
        fsopen.Error.NotRegular,
        fsopen.checkLoadable(a, fifo_lib, .{ .source = .typed, .max_bytes = std.math.maxInt(usize) }),
    );

    try tmp.dir.writeFile(io, .{ .sub_path = "libok.dylib", .data = "stub" });
    const ok_lib = try std.fmt.allocPrint(a, "{s}/libok.dylib", .{root});
    defer a.free(ok_lib);
    try fsopen.checkLoadable(a, ok_lib, .{ .source = .typed, .max_bytes = std.math.maxInt(usize) });
}

test "fsopen: replaceFile preserves mode, refuses project symlinks/FIFOs/dirs, follows typed link once, and cleans stale temps" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try tmpRoot(a, &tmp);
    defer a.free(root);

    try tmp.dir.createDirPath(io, "proj");
    try tmp.dir.createDirPath(io, "outside");
    try tmp.dir.writeFile(io, .{ .sub_path = "outside/victim.txt", .data = "keep-me" });
    try tmp.dir.writeFile(io, .{ .sub_path = "proj/inside_target.txt", .data = "inside-keep" });

    const proj_path = try std.fmt.allocPrint(a, "{s}/proj", .{root});
    defer a.free(proj_path);
    const out_victim = try std.fmt.allocPrint(a, "{s}/outside/victim.txt", .{root});
    defer a.free(out_victim);
    const proj_link = try std.fmt.allocPrint(a, "{s}/proj/link.txt", .{root});
    defer a.free(proj_link);
    try symlinkPath(a, "../outside/victim.txt", proj_link);
    const inside_link = try std.fmt.allocPrint(a, "{s}/proj/inside_link.txt", .{root});
    defer a.free(inside_link);
    try symlinkPath(a, "inside_target.txt", inside_link);
    const proj_dir_link = try std.fmt.allocPrint(a, "{s}/proj/dirlink", .{root});
    defer a.free(proj_dir_link);
    try symlinkPath(a, "../outside", proj_dir_link);
    const proj_fifo = try std.fmt.allocPrint(a, "{s}/proj/out.fifo", .{root});
    defer a.free(proj_fifo);
    try mkfifoPath(a, proj_fifo);
    try tmp.dir.createDirPath(io, "proj/adir");

    var proj = try fsopen.openDir(a, fsopen.CWD, proj_path, .{ .source = .typed, .max_bytes = 0 });
    defer proj.close();

    // 1. Project write creates missing subdirs and writes regular file.
    try fsopen.replaceFile(a, proj.fd, "sub/a.txt", "v1\n", .{ .source = .project, .max_bytes = 0 });
    const a_path = try std.fmt.allocPrint(a, "{s}/proj/sub/a.txt", .{root});
    defer a.free(a_path);
    try chmodPath(a, a_path, 0o640);

    // 2. Replacing preserves mode (0o640) and replaces contents atomically.
    try fsopen.replaceFile(a, proj.fd, "sub/a.txt", "v2\n", .{ .source = .project, .max_bytes = 0 });
    const got_v2 = try fsopen.readAlloc(a, proj.fd, "sub/a.txt", .{ .source = .project, .max_bytes = 1024 });
    defer a.free(got_v2);
    try std.testing.expectEqualStrings("v2\n", got_v2);
    const st_v2 = try fsopen.statNoFollow(a, proj.fd, "sub/a.txt");
    try std.testing.expectEqual(@as(u32, 0o640), st_v2.mode & 0o777);

    // 3. Project write refuses leaf symlinks (both escaping and in-anchor), parent symlink,
    //    FIFO, and directory; keeps targets and symlinks intact.
    try std.testing.expectError(fsopen.Error.IsSymlink, fsopen.replaceFile(a, proj.fd, "link.txt", "bad", .{ .source = .project, .max_bytes = 0 }));
    try std.testing.expectError(fsopen.Error.IsSymlink, fsopen.replaceFile(a, proj.fd, "inside_link.txt", "bad", .{ .source = .project, .max_bytes = 0 }));
    try std.testing.expectError(fsopen.Error.IsSymlink, fsopen.replaceFile(a, proj.fd, "dirlink/new.txt", "bad", .{ .source = .project, .max_bytes = 0 }));
    try std.testing.expectError(fsopen.Error.NotRegular, fsopen.replaceFile(a, proj.fd, "out.fifo", "bad", .{ .source = .project, .max_bytes = 0 }));
    try std.testing.expectError(fsopen.Error.NotRegular, fsopen.replaceFile(a, proj.fd, "adir", "bad", .{ .source = .project, .max_bytes = 0 }));
    const victim_after = try fsopen.readAlloc(a, fsopen.CWD, out_victim, .{ .source = .typed, .max_bytes = 1024 });
    defer a.free(victim_after);
    try std.testing.expectEqualStrings("keep-me", victim_after);
    const inside_link_st = try fsopen.statNoFollow(a, proj.fd, "inside_link.txt");
    try std.testing.expectEqual(fsopen.Kind.symlink, inside_link_st.kind);
    const inside_after = try fsopen.readAlloc(a, proj.fd, "inside_target.txt", .{ .source = .project, .max_bytes = 1024 });
    defer a.free(inside_after);
    try std.testing.expectEqualStrings("inside-keep", inside_after);

    // 4. `.typed` replaceFile resolves a single symlink and replaces target in target's parent dir.
    try fsopen.replaceFile(a, proj.fd, "link.txt", "typed-update", .{ .source = .typed, .max_bytes = 0 });
    const victim_updated = try fsopen.readAlloc(a, fsopen.CWD, out_victim, .{ .source = .typed, .max_bytes = 1024 });
    defer a.free(victim_updated);
    try std.testing.expectEqualStrings("typed-update", victim_updated);
    // The symlink itself is preserved.
    const link_st = try fsopen.statNoFollow(a, proj.fd, "link.txt");
    try std.testing.expectEqual(fsopen.Kind.symlink, link_st.kind);

    // 4b. `.output` replaceFile follows parent symlinks / `..` like `.typed`, but refuses a
    //     symlink leaf with `Error.IsSymlink` and leaves the target untouched (#366 / #687).
    try std.testing.expectError(fsopen.Error.IsSymlink, fsopen.replaceFile(a, proj.fd, "link.txt", "output-bad", .{ .source = .output, .max_bytes = 0 }));
    try std.testing.expectError(fsopen.Error.IsSymlink, fsopen.replaceFile(a, proj.fd, "inside_link.txt", "output-bad", .{ .source = .output, .max_bytes = 0 }));
    const victim_after_out = try fsopen.readAlloc(a, fsopen.CWD, out_victim, .{ .source = .typed, .max_bytes = 1024 });
    defer a.free(victim_after_out);
    try std.testing.expectEqualStrings("typed-update", victim_after_out);
    try fsopen.replaceFile(a, proj.fd, "dirlink/via_output.txt", "output-ok", .{ .source = .output, .max_bytes = 0 });
    const via_out = try fsopen.readAlloc(a, proj.fd, "dirlink/via_output.txt", .{ .source = .typed, .max_bytes = 1024 });
    defer a.free(via_out);
    try std.testing.expectEqualStrings("output-ok", via_out);

    // 4c. `replaceVerifiedFile` changes nothing if the reader refuses the text or it is over the limit (#2362).
    const Reader = struct {
        want: []const u8,
        pub fn verify(self: @This(), _: std.mem.Allocator, text: []const u8) !void {
            if (!std.mem.eql(u8, self.want, text)) return error.OtherMeaning;
        }
    };
    const limit: fsopen.Policy = .{ .source = .project, .max_bytes = 8 };
    try fsopen.replaceVerifiedFile(a, proj.fd, "sub/v.txt", "12345678", limit, Reader{ .want = "12345678" });
    try std.testing.expectError(error.OtherMeaning, fsopen.replaceVerifiedFile(a, proj.fd, "sub/v.txt", "new", limit, Reader{ .want = "old" }));
    try std.testing.expectError(fsopen.Error.TooLarge, fsopen.replaceVerifiedFile(a, proj.fd, "sub/v.txt", "123456789", limit, Reader{ .want = "123456789" }));
    const verified = try fsopen.readAlloc(a, proj.fd, "sub/v.txt", limit);
    defer a.free(verified);
    try std.testing.expectEqualStrings("12345678", verified);

    // 5. removeStaleTemps cleans `.<name>.fsopen-*` without touching other files.
    try tmp.dir.writeFile(io, .{ .sub_path = "proj/.quickpack.yaml.fsopen-123456", .data = "stale" });
    try tmp.dir.writeFile(io, .{ .sub_path = "proj/.other.fsopen-123456", .data = "keep" });
    const removed = try fsopen.removeStaleTemps(a, proj.fd, "quickpack.yaml");
    try std.testing.expectEqual(@as(usize, 1), removed);
    try std.testing.expectError(fsopen.Error.NotFound, fsopen.statNoFollow(a, proj.fd, ".quickpack.yaml.fsopen-123456"));
    _ = try fsopen.statNoFollow(a, proj.fd, ".other.fsopen-123456");

    try std.testing.expect(fsopen.isStaleTempOf(".lock.fsopen-00000a", "lock"));
    for ([_][]const u8{ "", "lock", ".lock", ".lock.fsopen", "xlock.fsopen-00000a", ".lock2.fsopen-00000a", ".digest.fsopen-00000a" }) |other| {
        try std.testing.expect(!fsopen.isStaleTempOf(other, "lock"));
    }
}

test "fsopen: iterate does not consume dir_fd and reports no-follow kinds" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try tmpRoot(a, &tmp);
    defer a.free(root);

    try tmp.dir.createDirPath(io, "walk/sub");
    try tmp.dir.writeFile(io, .{ .sub_path = "walk/a.txt", .data = "hi" });
    const lpath = try std.fmt.allocPrint(a, "{s}/walk/l.txt", .{root});
    defer a.free(lpath);
    try symlinkPath(a, "a.txt", lpath);

    const wpath = try std.fmt.allocPrint(a, "{s}/walk", .{root});
    defer a.free(wpath);
    var d = try fsopen.openDir(a, fsopen.CWD, wpath, .{ .source = .typed, .max_bytes = 0 });
    defer d.close();

    // Iterating twice proves d.fd is not consumed by closedir.
    var pass: usize = 0;
    while (pass < 2) : (pass += 1) {
        var saw_file = false;
        var saw_dir = false;
        var saw_link = false;
        var it = try fsopen.iterate(a, d.fd);
        defer it.deinit();
        while (try it.next()) |ent| {
            if (std.mem.eql(u8, ent.name, "a.txt")) saw_file = ent.kind == .file;
            if (std.mem.eql(u8, ent.name, "sub")) saw_dir = ent.kind == .directory;
            if (std.mem.eql(u8, ent.name, "l.txt")) saw_link = ent.kind == .symlink;
        }
        try std.testing.expect(saw_file and saw_dir and saw_link);
    }

    const link_target = try fsopen.readLinkAt(a, d.fd, "l.txt");
    defer a.free(link_target);
    try std.testing.expectEqualStrings("a.txt", link_target);
}

test "fsopen: replaceFile and removeStaleTemps handle 255-byte leaf names" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try tmpRoot(a, &tmp);
    defer a.free(root);

    try tmp.dir.createDirPath(io, "proj");
    const proj_path = try std.fmt.allocPrint(a, "{s}/proj", .{root});
    defer a.free(proj_path);
    var proj = try fsopen.openDir(a, fsopen.CWD, proj_path, .{ .source = .typed, .max_bytes = 0 });
    defer proj.close();

    const long_leaf: [255]u8 = @splat('a');
    try fsopen.replaceFile(a, proj.fd, &long_leaf, "long-v1", .{ .source = .project, .max_bytes = 0 });
    try fsopen.replaceFile(a, proj.fd, &long_leaf, "long-v2", .{ .source = .project, .max_bytes = 0 });

    const got = try fsopen.readAlloc(a, proj.fd, &long_leaf, .{ .source = .project, .max_bytes = 1024 });
    defer a.free(got);
    try std.testing.expectEqualStrings("long-v2", got);

    // Stale temp uses the same 240-byte capped leaf prefix (total 255 bytes).
    const stale_name = try std.fmt.allocPrint(a, ".{s}.fsopen-abcdef", .{long_leaf[0..240]});
    defer a.free(stale_name);
    try std.testing.expectEqual(@as(usize, 255), stale_name.len);
    const stale_sub = try std.fmt.allocPrint(a, "proj/{s}", .{stale_name});
    defer a.free(stale_sub);
    try tmp.dir.writeFile(io, .{ .sub_path = stale_sub, .data = "stale" });

    const removed = try fsopen.removeStaleTemps(a, proj.fd, &long_leaf);
    try std.testing.expectEqual(@as(usize, 1), removed);
    try std.testing.expectError(fsopen.Error.NotFound, fsopen.statNoFollow(a, proj.fd, stale_name));
    const still_there = try fsopen.readAlloc(a, proj.fd, &long_leaf, .{ .source = .project, .max_bytes = 1024 });
    defer a.free(still_there);
    try std.testing.expectEqualStrings("long-v2", still_there);
}

test "fsopen: canonicalPath resolves symlinks and relative paths and refuses invalid inputs" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try tmpRoot(a, &tmp);
    defer a.free(root);

    try tmp.dir.createDirPath(io, "real_proj");
    const real_path = try std.fmt.allocPrint(a, "{s}/real_proj", .{root});
    defer a.free(real_path);
    const link_path = try std.fmt.allocPrint(a, "{s}/link_proj", .{root});
    defer a.free(link_path);
    try symlinkPath(a, "real_proj", link_path);

    const c_real = try fsopen.canonicalPath(a, real_path);
    defer a.free(c_real);
    const c_link = try fsopen.canonicalPath(a, link_path);
    defer a.free(c_link);
    try std.testing.expectEqualStrings(c_real, c_link);

    const missing = try std.fmt.allocPrint(a, "{s}/does-not-exist", .{root});
    defer a.free(missing);
    try std.testing.expectError(fsopen.Error.NotFound, fsopen.canonicalPath(a, missing));
    try std.testing.expectError(fsopen.Error.PathEscape, fsopen.canonicalPath(a, ""));
    try std.testing.expectError(fsopen.Error.PathEscape, fsopen.canonicalPath(a, "bad\x00path"));
}

test "fsopen: computeMadviseRange and inward MADV_DONTNEED / outward MADV_WILLNEED" {
    const page_sz: usize = 4096;

    // Zero-length range is a no-op for both directions.
    try std.testing.expect((try fsopen.computeMadviseRange(page_sz, 0, page_sz, false)) == null);
    try std.testing.expect((try fsopen.computeMadviseRange(page_sz, 0, page_sz, true)) == null);

    // Outward alignment (MADV_WILLNEED): expands to cover both boundary pages.
    const will = (try fsopen.computeMadviseRange(page_sz + 128, page_sz, page_sz, false)).?;
    try std.testing.expectEqual(page_sz, will.start);
    try std.testing.expectEqual(page_sz * 2, will.len);

    // Inward alignment (MADV_DONTNEED): shrinks strictly inside full pages.
    try std.testing.expect((try fsopen.computeMadviseRange(page_sz + 128, page_sz, page_sz, true)) == null);
    try std.testing.expect((try fsopen.computeMadviseRange(page_sz + 128, page_sz - 256, page_sz, true)) == null);
    const dont = (try fsopen.computeMadviseRange(page_sz + 128, page_sz * 3 - 256, page_sz, true)).?;
    try std.testing.expectEqual(page_sz * 2, dont.start);
    try std.testing.expectEqual(page_sz, dont.len);

    // Overflow fails closed.
    try std.testing.expectError(error.Overflow, fsopen.computeMadviseRange(std.math.maxInt(usize) - 8, 16, page_sz, true));

    // Live 3-page OS buffer: inward MADV_DONTNEED must never disturb boundary pages 0 or 2.
    const os_page = std.heap.pageSize();
    const buf = try std.heap.page_allocator.alloc(u8, os_page * 3);
    defer std.heap.page_allocator.free(buf);
    @memset(buf[0..os_page], 0xA5);
    @memset(buf[os_page .. os_page * 2], 0x3C);
    @memset(buf[os_page * 2 .. os_page * 3], 0x5A);

    try fsopen.adviseWillNeed(buf.ptr, 128, os_page * 3 - 256);
    try fsopen.adviseDontNeed(buf.ptr, 128, os_page * 3 - 256);
    try std.testing.expectEqual(@as(u8, 0xA5), buf[0]);
    try std.testing.expectEqual(@as(u8, 0xA5), buf[os_page - 1]);
    try std.testing.expectEqual(@as(u8, 0x5A), buf[os_page * 2]);
    try std.testing.expectEqual(@as(u8, 0x5A), buf[os_page * 3 - 1]);
}

test "fsopen (#962): removeStaleTemps checkAllAllocationFailures has no leak" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try tmpRoot(a, &tmp);
    defer a.free(root);

    try tmp.dir.createDirPath(io, "stale_dir");
    const dir_path = try std.fmt.allocPrint(a, "{s}/stale_dir", .{root});
    defer a.free(dir_path);
    var dir = try fsopen.openDir(a, fsopen.CWD, dir_path, .{ .source = .typed, .max_bytes = 0 });
    defer dir.close();

    const Scenario = struct {
        fn run(alloc: std.mem.Allocator, io_arg: std.Io, tmp_dir: std.Io.Dir, fd: fsopen.Fd) !void {
            try tmp_dir.writeFile(io_arg, .{ .sub_path = "stale_dir/.target.txt.fsopen-aaa", .data = "1" });
            try tmp_dir.writeFile(io_arg, .{ .sub_path = "stale_dir/.target.txt.fsopen-bbb", .data = "2" });
            _ = try fsopen.removeStaleTemps(alloc, fd, "target.txt");
        }
    };
    try std.testing.checkAllAllocationFailures(a, Scenario.run, .{ io, tmp.dir, dir.fd });
}

test "fsopen: readOptional and statOptional return null only on NotFound and refuse symlinks, wrong kinds, ENOTDIR, and unreadable" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try tmpRoot(a, &tmp);
    defer a.free(root);

    try tmp.dir.createDirPath(io, "anchor/sub");
    try tmp.dir.createDirPath(io, "outside");
    try tmp.dir.writeFile(io, .{ .sub_path = "anchor/real.txt", .data = "hello-opt" });
    try tmp.dir.writeFile(io, .{ .sub_path = "anchor/big.txt", .data = "0123456789abcdef" });
    try tmp.dir.writeFile(io, .{ .sub_path = "anchor/unreadable.txt", .data = "secret" });
    try tmp.dir.writeFile(io, .{ .sub_path = "outside/ext.txt", .data = "ext" });
    try tmp.dir.createDirPath(io, "outside/extdir");

    const anchor_path = try std.fmt.allocPrint(a, "{s}/anchor", .{root});
    defer a.free(anchor_path);
    const leaf_link = try std.fmt.allocPrint(a, "{s}/anchor/leaf-link.txt", .{root});
    defer a.free(leaf_link);
    try symlinkPath(a, "real.txt", leaf_link);
    const dir_link = try std.fmt.allocPrint(a, "{s}/anchor/dir-link", .{root});
    defer a.free(dir_link);
    try symlinkPath(a, "../outside", dir_link);
    const dangling = try std.fmt.allocPrint(a, "{s}/anchor/dangling.txt", .{root});
    defer a.free(dangling);
    try symlinkPath(a, "no-such-target.txt", dangling);
    const fifo = try std.fmt.allocPrint(a, "{s}/anchor/trap.fifo", .{root});
    defer a.free(fifo);
    try mkfifoPath(a, fifo);
    const unread = try std.fmt.allocPrint(a, "{s}/anchor/unreadable.txt", .{root});
    defer a.free(unread);
    try chmodPath(a, unread, 0o000);
    defer chmodPath(a, unread, 0o600) catch {};

    try tmp.dir.createDirPath(io, "anchor/locked_dir");
    const locked_dir = try std.fmt.allocPrint(a, "{s}/anchor/locked_dir", .{root});
    defer a.free(locked_dir);
    try chmodPath(a, locked_dir, 0o000);
    defer chmodPath(a, locked_dir, 0o700) catch {};

    var anchor = try fsopen.openDir(a, fsopen.CWD, anchor_path, .{ .source = .typed, .max_bytes = 0 });
    defer anchor.close();

    // 1. Absent file and missing parent -> null.
    try std.testing.expectEqual(@as(?[]u8, null), try fsopen.readOptional(a, anchor.fd, "missing.txt", .{ .source = .project, .max_bytes = 1024 }));
    try std.testing.expectEqual(@as(?[]u8, null), try fsopen.readOptional(a, anchor.fd, "missing-parent/child.txt", .{ .source = .project, .max_bytes = 1024 }));
    try std.testing.expectEqual(@as(?fsopen.Stat, null), try fsopen.statOptional(a, anchor.fd, "missing.txt", .{ .source = .project, .max_bytes = 0 }, .file));
    try std.testing.expectEqual(@as(?fsopen.Stat, null), try fsopen.statOptional(a, anchor.fd, "missing-parent/child.txt", .{ .source = .project, .max_bytes = 0 }, .file));
    try std.testing.expectEqual(@as(?fsopen.Stat, null), try fsopen.statOptional(a, anchor.fd, "missing-dir", .{ .source = .project, .max_bytes = 0 }, .directory));
    try std.testing.expectEqual(@as(?fsopen.Stat, null), try fsopen.statOptional(a, anchor.fd, "missing-parent/sub", .{ .source = .project, .max_bytes = 0 }, .directory));

    // 2. Present regular file and directory.
    const got = (try fsopen.readOptional(a, anchor.fd, "real.txt", .{ .source = .project, .max_bytes = 1024 })).?;
    defer a.free(got);
    try std.testing.expectEqualStrings("hello-opt", got);
    const fstat = (try fsopen.statOptional(a, anchor.fd, "real.txt", .{ .source = .project, .max_bytes = 0 }, .file)).?;
    try std.testing.expectEqual(fsopen.Kind.file, fstat.kind);
    const dstat = (try fsopen.statOptional(a, anchor.fd, "sub", .{ .source = .project, .max_bytes = 0 }, .directory)).?;
    try std.testing.expectEqual(fsopen.Kind.directory, dstat.kind);

    // 3. Wrong kind is refused (never null).
    try std.testing.expectError(fsopen.Error.NotDir, fsopen.statOptional(a, anchor.fd, "real.txt", .{ .source = .project, .max_bytes = 0 }, .directory));
    try std.testing.expectError(fsopen.Error.NotRegular, fsopen.statOptional(a, anchor.fd, "sub", .{ .source = .project, .max_bytes = 0 }, .file));
    try std.testing.expectError(fsopen.Error.NotRegular, fsopen.readOptional(a, anchor.fd, "sub", .{ .source = .project, .max_bytes = 1024 }));
    try std.testing.expectError(fsopen.Error.NotRegular, fsopen.readOptional(a, anchor.fd, "trap.fifo", .{ .source = .project, .max_bytes = 1024 }));
    try std.testing.expectError(fsopen.Error.NotRegular, fsopen.statOptional(a, anchor.fd, "trap.fifo", .{ .source = .project, .max_bytes = 0 }, .file));
    try std.testing.expectError(fsopen.Error.NotDir, fsopen.statOptional(a, anchor.fd, "trap.fifo", .{ .source = .project, .max_bytes = 0 }, .directory));

    // 4. Symlinks (live, dir, dangling, parent) are refused for .project/.field/.walk.
    for ([_]fsopen.Source{ .project, .field, .walk }) |src| {
        try std.testing.expectError(fsopen.Error.IsSymlink, fsopen.readOptional(a, anchor.fd, "leaf-link.txt", .{ .source = src, .max_bytes = 1024 }));
        try std.testing.expectError(fsopen.Error.IsSymlink, fsopen.readOptional(a, anchor.fd, "dangling.txt", .{ .source = src, .max_bytes = 1024 }));
        try std.testing.expectError(fsopen.Error.IsSymlink, fsopen.readOptional(a, anchor.fd, "dir-link/ext.txt", .{ .source = src, .max_bytes = 1024 }));
        try std.testing.expectError(fsopen.Error.IsSymlink, fsopen.statOptional(a, anchor.fd, "leaf-link.txt", .{ .source = src, .max_bytes = 0 }, .file));
        try std.testing.expectError(fsopen.Error.IsSymlink, fsopen.statOptional(a, anchor.fd, "dangling.txt", .{ .source = src, .max_bytes = 0 }, .file));
        try std.testing.expectError(fsopen.Error.IsSymlink, fsopen.statOptional(a, anchor.fd, "dir-link", .{ .source = src, .max_bytes = 0 }, .directory));
        try std.testing.expectError(fsopen.Error.IsSymlink, fsopen.statOptional(a, anchor.fd, "dir-link/ext.txt", .{ .source = src, .max_bytes = 0 }, .file));
        try std.testing.expectError(fsopen.Error.PathEscape, fsopen.statOptional(a, anchor.fd, "../outside/ext.txt", .{ .source = src, .max_bytes = 0 }, .file));
        try std.testing.expectError(fsopen.Error.PathEscape, fsopen.readOptional(a, anchor.fd, "../outside/ext.txt", .{ .source = src, .max_bytes = 1024 }));
    }

    // 5. statOptional under .typed follows parent symlinks but still refuses leaf symlinks.
    const typed_child = (try fsopen.statOptional(a, anchor.fd, "dir-link/ext.txt", .{ .source = .typed, .max_bytes = 0 }, .file)).?;
    try std.testing.expectEqual(fsopen.Kind.file, typed_child.kind);
    const typed_dir = (try fsopen.statOptional(a, anchor.fd, "dir-link/extdir", .{ .source = .typed, .max_bytes = 0 }, .directory)).?;
    try std.testing.expectEqual(fsopen.Kind.directory, typed_dir.kind);
    try std.testing.expectError(fsopen.Error.IsSymlink, fsopen.statOptional(a, anchor.fd, "leaf-link.txt", .{ .source = .typed, .max_bytes = 0 }, .file));
    try std.testing.expectError(fsopen.Error.IsSymlink, fsopen.statOptional(a, anchor.fd, "dangling.txt", .{ .source = .typed, .max_bytes = 0 }, .file));
    try std.testing.expectError(fsopen.Error.IsSymlink, fsopen.statOptional(a, anchor.fd, "dir-link", .{ .source = .typed, .max_bytes = 0 }, .directory));

    // 5b. statAnyOptional and canonicalPathOptional return null only on NotFound; statAnyOptional reports symlinks.
    try std.testing.expectEqual(@as(?fsopen.Stat, null), try fsopen.statAnyOptional(a, anchor.fd, "missing.txt", .{ .source = .walk, .max_bytes = 0 }));
    try std.testing.expectEqual(fsopen.Kind.symlink, (try fsopen.statAnyOptional(a, anchor.fd, "leaf-link.txt", .{ .source = .walk, .max_bytes = 0 })).?.kind);
    try std.testing.expectEqual(fsopen.Kind.directory, (try fsopen.statAnyOptional(a, anchor.fd, "sub", .{ .source = .walk, .max_bytes = 0 })).?.kind);
    try std.testing.expectEqual(fsopen.Kind.file, (try fsopen.statAnyOptional(a, anchor.fd, "real.txt", .{ .source = .walk, .max_bytes = 0 })).?.kind);
    const missing_canon = try std.fmt.allocPrint(a, "{s}/does-not-exist-opt", .{root});
    defer a.free(missing_canon);
    try std.testing.expectEqual(@as(?[]u8, null), try fsopen.canonicalPathOptional(a, missing_canon));
    const existing_canon = (try fsopen.canonicalPathOptional(a, root)).?;
    defer a.free(existing_canon);
    try std.testing.expect(existing_canon.len > 0 and existing_canon[0] == '/');

    // 6. ENOTDIR (regular file used as parent dir) is refused, never null.
    try std.testing.expectError(fsopen.Error.NotDir, fsopen.readOptional(a, anchor.fd, "real.txt/child", .{ .source = .project, .max_bytes = 1024 }));
    try std.testing.expectError(fsopen.Error.NotDir, fsopen.statOptional(a, anchor.fd, "real.txt/child", .{ .source = .project, .max_bytes = 0 }, .file));
    try std.testing.expectError(fsopen.Error.NotDir, fsopen.statOptional(a, anchor.fd, "real.txt/child", .{ .source = .typed, .max_bytes = 0 }, .file));

    // 7. TooLarge and AccessDenied are refused (never null).
    try std.testing.expectError(fsopen.Error.TooLarge, fsopen.readOptional(a, anchor.fd, "big.txt", .{ .source = .project, .max_bytes = 4 }));
    if (std.c.geteuid() != 0) {
        try std.testing.expectError(fsopen.Error.AccessDenied, fsopen.readOptional(a, anchor.fd, "unreadable.txt", .{ .source = .project, .max_bytes = 1024 }));
        try std.testing.expectError(fsopen.Error.AccessDenied, fsopen.statOptional(a, anchor.fd, "locked_dir/any", .{ .source = .project, .max_bytes = 0 }, .file));
    }
}

test "fsopen: replaceFileChunks writes multiple chunks, skips empty chunks, and atomically replaces" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try tmpRoot(a, &tmp);
    defer a.free(root);

    try tmp.dir.createDirPath(io, "chunks");
    const dir_path = try std.fmt.allocPrint(a, "{s}/chunks", .{root});
    defer a.free(dir_path);
    var dir = try fsopen.openDir(a, fsopen.CWD, dir_path, .{ .source = .typed, .max_bytes = 0 });
    defer dir.close();

    const chunks_v1 = [_][]const u8{ "hello ", "", "world", "", "!" };
    try fsopen.replaceFileChunks(a, dir.fd, "out.bin", &chunks_v1, .{ .source = .project, .max_bytes = 0 });
    const got1 = try fsopen.readAlloc(a, dir.fd, "out.bin", .{ .source = .project, .max_bytes = 1024 });
    defer a.free(got1);
    try std.testing.expectEqualStrings("hello world!", got1);

    const chunks_v2 = [_][]const u8{ "", "v2" };
    try fsopen.replaceFileChunks(a, dir.fd, "out.bin", &chunks_v2, .{ .source = .project, .max_bytes = 0 });
    const got2 = try fsopen.readAlloc(a, dir.fd, "out.bin", .{ .source = .project, .max_bytes = 1024 });
    defer a.free(got2);
    try std.testing.expectEqualStrings("v2", got2);
}

test "fsopen (#909): sync, rename, exchange, makeTempDir, symlink, unlink, chmod, changeDirFd, isExecutableFile" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try tmpRoot(a, &tmp);
    defer a.free(root);

    var root_dir = try fsopen.openDir(a, fsopen.CWD, root, .{ .source = .typed, .max_bytes = 0 });
    defer root_dir.close();

    const expected_sync: fsopen.SyncMethod = if (builtin.os.tag == .macos) .fullfsync else .fsync;

    // makeTempDir + syncDirZ + unlinkAtZ(remove_dir=true)
    const td = try fsopen.makeTempDir(a, root, "t909-");
    defer a.free(td);
    try std.testing.expectEqual(expected_sync, try fsopen.syncDirZ(td));
    try fsopen.unlinkAtZ(fsopen.CWD, td, true);

    // syncFileZ + renameAtZ + exchangeZ
    try fsopen.replaceFile(a, root_dir.fd, "a.txt", "alpha", .{ .source = .project, .max_bytes = 0 });
    try fsopen.replaceFile(a, root_dir.fd, "b.txt", "beta", .{ .source = .project, .max_bytes = 0 });
    const a_path = try std.fmt.allocPrintSentinel(a, "{s}/a.txt", .{root}, 0);
    defer a.free(a_path);
    const b_path = try std.fmt.allocPrintSentinel(a, "{s}/b.txt", .{root}, 0);
    defer a.free(b_path);
    try std.testing.expectEqual(expected_sync, try fsopen.syncFileZ(a_path));
    try fsopen.exchangeZ(a_path, b_path);
    const after_a = try fsopen.readAlloc(a, root_dir.fd, "a.txt", .{ .source = .project, .max_bytes = 64 });
    defer a.free(after_a);
    try std.testing.expectEqualStrings("beta", after_a);

    try fsopen.renameAtZ(root_dir.fd, "b.txt", root_dir.fd, "c.txt");
    const after_c = try fsopen.readAlloc(a, root_dir.fd, "c.txt", .{ .source = .project, .max_bytes = 64 });
    defer a.free(after_c);
    try std.testing.expectEqualStrings("alpha", after_c);

    // createSymlinkAtZ + unlinkAtZ(remove_dir=false)
    try fsopen.createSymlinkAtZ(root_dir.fd, "c.txt", "link.txt");
    const link_abs = try std.fmt.allocPrintSentinel(a, "{s}/link.txt", .{root}, 0);
    defer a.free(link_abs);
    try std.testing.expectError(fsopen.Error.IsSymlink, fsopen.syncFileZ(link_abs));
    try fsopen.unlinkAtZ(root_dir.fd, "link.txt", false);

    // chmodAtZ + chmodFd + isExecutableFile
    const c_abs = try std.fmt.allocPrint(a, "{s}/c.txt", .{root});
    defer a.free(c_abs);
    try fsopen.chmodAtZ(root_dir.fd, "c.txt", 0o600);
    try std.testing.expect(!try fsopen.isExecutableFile(a, c_abs));
    try fsopen.chmodAtZ(root_dir.fd, "c.txt", 0o700);
    try std.testing.expect(try fsopen.isExecutableFile(a, c_abs));
    try std.testing.expect(!try fsopen.isExecutableFile(a, root));
    try std.testing.expectError(error.OutOfMemory, fsopen.isExecutableFile(std.testing.failing_allocator, c_abs));

    var c_file = try fsopen.openFile(a, root_dir.fd, "c.txt", .{ .source = .project, .max_bytes = 64 });
    defer c_file.close();
    try fsopen.chmodFd(c_file.fd, 0o644);
    try std.testing.expect(!try fsopen.isExecutableFile(a, c_abs));

    // changeDirFd round-trip
    const canon_root = try fsopen.canonicalPath(a, root);
    defer a.free(canon_root);
    var orig = try fsopen.openDir(a, fsopen.CWD, ".", .{ .source = .typed, .max_bytes = 0 });
    defer orig.close();
    try fsopen.changeDirFd(root_dir.fd);
    defer fsopen.changeDirFd(orig.fd) catch {};
    const cur = try std.process.currentPathAlloc(io, a);
    defer a.free(cur);
    try std.testing.expectEqualStrings(canon_root, cur);
}

test "fsopen (#909): failure, symlink, read-only-parent, absolute chdir, and OOM paths" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try tmpRoot(a, &tmp);
    defer a.free(root);

    var root_dir = try fsopen.openDir(a, fsopen.CWD, root, .{ .source = .typed, .max_bytes = 0 });
    defer root_dir.close();

    // 1. syncDirZ refuses a symlink to a directory (m03: macOS returns ENOTDIR, Linux returns ELOOP).
    try tmp.dir.createDirPath(io, "real_dir");
    try fsopen.createSymlinkAtZ(root_dir.fd, "real_dir", "dir_link");
    const dir_link_z = try std.fmt.allocPrintSentinel(a, "{s}/dir_link", .{root}, 0);
    defer a.free(dir_link_z);
    if (fsopen.syncDirZ(dir_link_z)) |_| {
        return error.TestUnexpectedResult;
    } else |err| switch (err) {
        fsopen.Error.IsSymlink, fsopen.Error.NotDir => {},
        else => return err,
    }

    // 2. renameAtZ and exchangeZ propagate errors on missing inputs (m04, m07).
    try fsopen.replaceFile(a, root_dir.fd, "present.txt", "ok", .{ .source = .project, .max_bytes = 0 });
    const present_z = try std.fmt.allocPrintSentinel(a, "{s}/present.txt", .{root}, 0);
    defer a.free(present_z);
    const missing_z = try std.fmt.allocPrintSentinel(a, "{s}/missing.txt", .{root}, 0);
    defer a.free(missing_z);
    try std.testing.expectError(fsopen.Error.NotFound, fsopen.renameAtZ(root_dir.fd, "missing.txt", root_dir.fd, "dest.txt"));
    try std.testing.expectError(fsopen.Error.NotFound, fsopen.exchangeZ(present_z, missing_z));

    // 3. unlinkOptionalAtZ returns false on ENOENT, true when removed, and propagates other errors (m10).
    try std.testing.expectEqual(false, try fsopen.unlinkOptionalAtZ(root_dir.fd, "never_existed.txt", false));
    try fsopen.replaceFile(a, root_dir.fd, "opt.txt", "x", .{ .source = .project, .max_bytes = 0 });
    try std.testing.expectEqual(true, try fsopen.unlinkOptionalAtZ(root_dir.fd, "opt.txt", false));
    try std.testing.expectEqual(false, try fsopen.unlinkOptionalAtZ(root_dir.fd, "opt.txt", false));
    try tmp.dir.createDirPath(io, "nonempty");
    try tmp.dir.writeFile(io, .{ .sub_path = "nonempty/child.txt", .data = "c" });
    try std.testing.expect(std.meta.isError(fsopen.unlinkOptionalAtZ(root_dir.fd, "nonempty", true)));

    // 4. unlinkWithWritableParentAtZ retries EACCES by relaxing parent mode with 0o700 and restores it (m12, m13).
    if (c_test.geteuid() != 0) {
        try tmp.dir.createDirPath(io, "ro_parent");
        try tmp.dir.writeFile(io, .{ .sub_path = "ro_parent/locked.txt", .data = "v" });
        var ro_dir = try fsopen.openDir(a, root_dir.fd, "ro_parent", .{ .source = .project, .max_bytes = 0 });
        defer ro_dir.close();
        try fsopen.chmodFd(ro_dir.fd, 0o500);
        defer fsopen.tryChmodFd(ro_dir.fd, 0o700);

        try fsopen.unlinkWithWritableParentAtZ(ro_dir.fd, "locked.txt", false);
        try std.testing.expectError(fsopen.Error.NotFound, fsopen.statNoFollow(a, ro_dir.fd, "locked.txt"));
        const st_after = try fsopen.statNoFollow(a, root_dir.fd, "ro_parent");
        try std.testing.expectEqual(@as(u32, 0o500), st_after.mode & 0o777);
    }

    // 5. canonicalPathBestEffort returns null on missing path, resolves existing path, and propagates OOM (m21b).
    const canon_root = try fsopen.canonicalPath(a, root);
    defer a.free(canon_root);
    const best_ok = (try fsopen.canonicalPathBestEffort(a, root)).?;
    defer a.free(best_ok);
    try std.testing.expectEqualStrings(canon_root, best_ok);
    try std.testing.expectEqual(@as(?[]u8, null), try fsopen.canonicalPathBestEffort(a, missing_z));
    try std.testing.expectError(error.OutOfMemory, fsopen.canonicalPathBestEffort(std.testing.failing_allocator, root));

    // 6. changeDirPath accepts an absolute path (.typed policy, m19).
    try std.testing.expect(canon_root.len > 0 and canon_root[0] == '/');
    var orig = try fsopen.openDir(a, fsopen.CWD, ".", .{ .source = .typed, .max_bytes = 0 });
    defer orig.close();
    try fsopen.changeDirPath(a, canon_root);
    defer fsopen.changeDirFd(orig.fd) catch {};
    const cur = try std.process.currentPathAlloc(io, a);
    defer a.free(cur);
    try std.testing.expectEqualStrings(canon_root, cur);
}

test "fsopen: makeTempDirAt, createUniqueSymlinkAt, and chmodDirNoFollowAtZ" {
    const a = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try tmpRoot(a, &tmp);
    defer a.free(root);

    var root_dir = try fsopen.openDir(a, fsopen.CWD, root, .{ .source = .typed, .max_bytes = 0 });
    defer root_dir.close();

    // makeTempDirAt creates distinct empty directories under root_dir.fd
    const d1 = try fsopen.makeTempDirAt(a, root_dir.fd, ".trash-");
    defer a.free(d1);
    const d2 = try fsopen.makeTempDirAt(a, root_dir.fd, ".trash-");
    defer a.free(d2);
    try std.testing.expect(std.mem.startsWith(u8, d1, ".trash-"));
    try std.testing.expect(std.mem.startsWith(u8, d2, ".trash-"));
    try std.testing.expect(!std.mem.eql(u8, d1, d2));
    const st1 = try fsopen.statNoFollow(a, root_dir.fd, d1);
    try std.testing.expectEqual(fsopen.Kind.directory, st1.kind);

    // Unsafe prefix refused
    try std.testing.expectError(fsopen.Error.PathEscape, fsopen.makeTempDirAt(a, root_dir.fd, "../bad-"));

    // createUniqueSymlinkAt creates distinct symlinks pointing to target
    const l1 = try fsopen.createUniqueSymlinkAt(a, root_dir.fd, ".qpk-tmp-", "/target/v1");
    defer a.free(l1);
    const l2 = try fsopen.createUniqueSymlinkAt(a, root_dir.fd, ".qpk-tmp-", "/target/v2");
    defer a.free(l2);
    try std.testing.expect(std.mem.startsWith(u8, l1, ".qpk-tmp-"));
    try std.testing.expect(!std.mem.eql(u8, l1, l2));
    const t1 = try fsopen.readLinkAt(a, root_dir.fd, l1);
    defer a.free(t1);
    try std.testing.expectEqualStrings("/target/v1", t1);
    try std.testing.expectError(fsopen.Error.PathEscape, fsopen.createUniqueSymlinkAt(a, root_dir.fd, "a/b", "/target"));

    // chmodDirNoFollowAtZ updates mode-000 directory, refuses symlink and regular file
    try fsopen.chmodDirNoFollowAtZ(root_dir.fd, d1, 0o000);
    const st_locked = try fsopen.statNoFollow(a, root_dir.fd, d1);
    try std.testing.expectEqual(@as(u32, 0o000), st_locked.mode & 0o777);
    try fsopen.chmodDirNoFollowAtZ(root_dir.fd, d1, 0o700);
    const st_unlocked = try fsopen.statNoFollow(a, root_dir.fd, d1);
    try std.testing.expectEqual(@as(u32, 0o700), st_unlocked.mode & 0o777);

    // Symlink to directory must be refused with IsSymlink without changing target mode
    try fsopen.chmodDirNoFollowAtZ(root_dir.fd, d2, 0o500);
    try fsopen.createSymlinkAtZ(root_dir.fd, d2, "dir-link");
    try std.testing.expectError(fsopen.Error.IsSymlink, fsopen.chmodDirNoFollowAtZ(root_dir.fd, "dir-link", 0o700));
    const st_d2 = try fsopen.statNoFollow(a, root_dir.fd, d2);
    try std.testing.expectEqual(@as(u32, 0o500), st_d2.mode & 0o777);
    try fsopen.chmodDirNoFollowAtZ(root_dir.fd, d2, 0o700);

    // Regular file must be refused with NotDir
    try fsopen.replaceFile(a, root_dir.fd, "reg.txt", "ok", .{ .source = .project, .max_bytes = 0 });
    try std.testing.expectError(fsopen.Error.NotDir, fsopen.chmodDirNoFollowAtZ(root_dir.fd, "reg.txt", 0o700));

    try fsopen.unlinkAtZ(root_dir.fd, l1, false);
    try fsopen.unlinkAtZ(root_dir.fd, l2, false);
    try fsopen.unlinkAtZ(root_dir.fd, "dir-link", false);
    try fsopen.unlinkAtZ(root_dir.fd, d1, true);
    try fsopen.unlinkAtZ(root_dir.fd, d2, true);
}

test "fsopen: flock shared/exclusive/try_exclusive, renameExclusiveAtZ, read-only chmod, syncTree, cloneOrCopyTreeAt" {
    const a = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try tmpRoot(a, &tmp);
    defer a.free(root);

    var root_dir = try fsopen.openDir(a, fsopen.CWD, root, .{ .source = .typed, .max_bytes = 0 });
    defer root_dir.close();

    // 1. flock: two shared locks coexist; try_exclusive fails while shared is held, succeeds after release.
    var sh1 = (try fsopen.openAndLockAt(a, root_dir.fd, ".lock", .shared)).?;
    var sh2 = (try fsopen.openAndLockAt(a, root_dir.fd, ".lock", .shared)).?;
    try std.testing.expect((try fsopen.openAndLockAt(a, root_dir.fd, ".lock", .try_exclusive)) == null);
    sh1.release();
    try std.testing.expect((try fsopen.openAndLockAt(a, root_dir.fd, ".lock", .try_exclusive)) == null);
    sh2.release();
    var ex = (try fsopen.openAndLockAt(a, root_dir.fd, ".lock", .try_exclusive)).?;
    try std.testing.expect((try fsopen.openAndLockAt(a, root_dir.fd, ".lock", .try_exclusive)) == null);
    ex.release();

    // Blocking `.exclusive` must actually hold LOCK_EX:
    // - `.try_exclusive` returns null while `.exclusive` is held.
    // - A `.shared` lock from another process blocks until `.exclusive` is released.
    {
        const c_proc = struct {
            extern "c" fn fork() std.c.pid_t;
            extern "c" fn _exit(status: c_int) noreturn;
        };
        var ex_blk = (try fsopen.openAndLockAt(a, root_dir.fd, ".lock", .exclusive)).?;
        var ex_blk_held = true;
        defer if (ex_blk_held) ex_blk.release();
        try std.testing.expect((try fsopen.openAndLockAt(a, root_dir.fd, ".lock", .try_exclusive)) == null);

        var pfd: [2]std.posix.fd_t = undefined;
        try std.testing.expectEqual(@as(c_int, 0), std.c.pipe(&pfd));
        const pid = c_proc.fork();
        try std.testing.expect(pid >= 0);
        if (pid == 0) {
            // Close inherited exclusive lock fd so only the parent holds the lock's open file description.
            _ = std.c.close(ex_blk.fd);
            _ = std.c.close(pfd[0]);
            const sh_child = fsopen.openAndLockAt(a, root_dir.fd, ".lock", .shared) catch c_proc._exit(2);
            if (sh_child == null) c_proc._exit(3);
            var held = sh_child.?;
            const byte = [_]u8{'1'};
            _ = std.c.write(pfd[1], &byte, byte.len);
            held.release();
            _ = std.c.close(pfd[1]);
            c_proc._exit(0);
        }
        _ = std.c.close(pfd[1]);
        defer _ = std.c.close(pfd[0]);

        var poll_fds = [_]std.posix.pollfd{.{ .fd = pfd[0], .events = std.posix.POLL.IN, .revents = 0 }};
        const ready_while_held = try std.posix.poll(&poll_fds, 150);
        try std.testing.expectEqual(@as(usize, 0), ready_while_held);

        ex_blk.release();
        ex_blk_held = false;

        const ready_after_release = try std.posix.poll(&poll_fds, 5000);
        try std.testing.expectEqual(@as(usize, 1), ready_after_release);
        var got: [1]u8 = undefined;
        try std.testing.expectEqual(@as(usize, 1), try std.posix.read(pfd[0], &got));
        try std.testing.expectEqual(@as(u8, '1'), got[0]);
        var status: c_int = 0;
        const waited = std.c.waitpid(pid, &status, 0);
        try std.testing.expectEqual(pid, waited);
        try std.testing.expectEqual(@as(c_int, 0), status);
    }

    // Unsafe lock name refused.
    try std.testing.expectError(fsopen.Error.PathEscape, fsopen.openAndLockAt(a, root_dir.fd, "../.lock", .shared));

    // 2. Populate staging tree, chmod read-only, flushAndMoveTreeAt, renameExclusiveAtZ.
    var stg_parent = try fsopen.createAndOpenDirAt(a, root_dir.fd, "staging", 0o700);
    defer stg_parent.close();
    var dst_parent = try fsopen.createAndOpenDirAt(a, root_dir.fd, "final", 0o700);
    defer dst_parent.close();

    var s1 = try fsopen.createAndOpenDirAt(a, stg_parent.fd, "tmp1", 0o755);
    var s1_sub = try fsopen.createAndOpenDirAt(a, s1.fd, "sub", 0o755);
    try fsopen.replaceFile(a, s1.fd, "hello.txt", "hello world\n", .{ .source = .project, .max_bytes = 0 });
    try fsopen.replaceFile(a, s1_sub.fd, "run.sh", "#!/bin/sh\necho ok\n", .{ .source = .project, .max_bytes = 0 });
    try fsopen.replaceFile(a, s1_sub.fd, "private.txt", "secret-mode\n", .{ .source = .project, .max_bytes = 0 });
    try fsopen.chmodAtZ(s1_sub.fd, "private.txt", 0o600);
    try fsopen.chmodAtZ(s1_sub.fd, "run.sh", 0o755);
    s1_sub.close();
    try fsopen.chmodTreeChildrenReadOnlyAt(a, s1.fd);
    s1.close();

    // First exclusive rename publishes; lock down top directory after cross-parent move.
    try std.testing.expectEqual(
        fsopen.RenameExclOutcome.renamed,
        try fsopen.flushAndMoveTreeAt(a, stg_parent.fd, "tmp1", dst_parent.fd, "entryA", .put_new),
    );
    try fsopen.chmodDirNoFollowAtZ(dst_parent.fd, "entryA", 0o555);

    // Second exclusive rename onto existing entry returns .already_exists without overwriting.
    var s2 = try fsopen.createAndOpenDirAt(a, stg_parent.fd, "tmp2", 0o755);
    try fsopen.replaceFile(a, s2.fd, "hello.txt", "loser\n", .{ .source = .project, .max_bytes = 0 });
    s2.close();
    try std.testing.expectEqual(
        fsopen.RenameExclOutcome.already_exists,
        try fsopen.renameExclusiveAtZ(stg_parent.fd, "tmp2", dst_parent.fd, "entryA"),
    );
    try std.testing.expect(try fsopen.removeTreeAt(a, stg_parent.fd, "tmp2"));

    // Winner bytes untouched & read-only, plus native CoW clone and forced copy fallback.
    {
        var winner = try fsopen.openDirBeneath(a, dst_parent.fd, "entryA");
        defer winner.close();
        const w_bytes = try fsopen.readAlloc(a, winner.fd, "hello.txt", .{ .source = .project, .max_bytes = 64 });
        defer a.free(w_bytes);
        try std.testing.expectEqualStrings("hello world\n", w_bytes);
        const w_st = try fsopen.statNoFollow(a, winner.fd, "hello.txt");
        try std.testing.expectEqual(@as(u32, 0o444), w_st.mode & 0o777);
        const w_priv_st = try fsopen.statNoFollow(a, winner.fd, "sub/private.txt");
        try std.testing.expectEqual(@as(u32, 0o400), w_priv_st.mode & 0o777);

        // 3. Clone (native CoW or copy) AND forced copy fallback produce independent writable copies.
        for ([_]bool{ false, true }) |force_copy| {
            const clone_name = if (force_copy) "copy_dst" else "clone_dst";
            var clone_dst = try fsopen.createAndOpenDirAt(a, root_dir.fd, clone_name, 0o755);
            defer clone_dst.close();
            const mode = try fsopen.cloneOrCopyTreeAt(a, winner.fd, clone_dst.fd, .{ .force_copy_fallback = force_copy });
            if (force_copy) {
                try std.testing.expectEqual(fsopen.CloneMode.copy, mode);
            } else if (@import("builtin").os.tag == .macos) {
                try std.testing.expectEqual(fsopen.CloneMode.clonefile, mode);
            }
            const c_st = try fsopen.statNoFollow(a, clone_dst.fd, "hello.txt");
            try std.testing.expect(c_st.ino != w_st.ino); // NEVER a hard link!
            try std.testing.expectEqual(@as(u32, 0o644), c_st.mode & 0o777);
            const exec_st = try fsopen.statNoFollow(a, clone_dst.fd, "sub/run.sh");
            try std.testing.expectEqual(@as(u32, 0o755), exec_st.mode & 0o777);
            const priv_st = try fsopen.statNoFollow(a, clone_dst.fd, "sub/private.txt");
            try std.testing.expectEqual(@as(u32, 0o600), priv_st.mode & 0o777);

            // Mutating the project clone must NOT alter the read-only store entry!
            try fsopen.replaceFile(a, clone_dst.fd, "hello.txt", "project edit\n", .{ .source = .project, .max_bytes = 0 });
            const after_winner = try fsopen.readAlloc(a, winner.fd, "hello.txt", .{ .source = .project, .max_bytes = 64 });
            defer a.free(after_winner);
            try std.testing.expectEqualStrings("hello world\n", after_winner);
        }
    }

    // 4. Symlink inside source tree is refused by cloneOrCopyTreeAt.
    var bad_src = try fsopen.createAndOpenDirAt(a, root_dir.fd, "bad_src", 0o755);
    defer bad_src.close();
    try fsopen.createSymlinkAtZ(bad_src.fd, "/etc/hosts", "escape");
    var bad_dst = try fsopen.createAndOpenDirAt(a, root_dir.fd, "bad_dst", 0o755);
    defer bad_dst.close();
    try std.testing.expectError(fsopen.Error.IsSymlink, fsopen.cloneOrCopyTreeAt(a, bad_src.fd, bad_dst.fd, .{}));

    // 5. removeTreeAt deletes read-only tree cleanly.
    try std.testing.expect(try fsopen.removeTreeAt(a, dst_parent.fd, "entryA"));
    try std.testing.expect(!(try fsopen.removeTreeAt(a, dst_parent.fd, "entryA")));
}

test "error-path: flushAndMoveTreeAt" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try tmpRoot(a, &tmp);
    defer a.free(root);
    var root_dir = try fsopen.openDir(a, fsopen.CWD, root, .{ .source = .typed, .max_bytes = 0 });
    defer root_dir.close();
    const fd = root_dir.fd;

    try tmp.dir.createDirPath(io, "new/sub");
    try tmp.dir.writeFile(io, .{ .sub_path = "new/sub/file", .data = "new" });
    try tmp.dir.createDirPath(io, "old");
    try tmp.dir.symLink(io, "new", "link", .{});

    const Moves = struct {
        fn expectNew(dir: fsopen.Fd, name: []const u8) !void {
            var buf: [32]u8 = undefined;
            try std.testing.expect(try fsopen.existsNoFollowAt(a, dir, try std.fmt.bufPrint(&buf, "{s}/sub", .{name})));
        }
        fn failFlush(_: fsopen.Fd, _: bool) fsopen.Error!void {
            return fsopen.Error.NoSpace;
        }
    };

    // The error of the flush keeps its name, and nothing moves.
    fsopen.test_flush_hook = Moves.failFlush;
    for ([_]fsopen.TreeMove{ .exchange, .put, .put_new }) |how| {
        errdefer fsopen.test_flush_hook = null;
        try std.testing.expectError(fsopen.Error.NoSpace, fsopen.flushAndMoveTreeAt(a, fd, "new", fd, "old", how));
        try Moves.expectNew(fd, "new");
    }
    fsopen.test_flush_hook = null;

    // A link is not followed, and only one name below each folder is taken.
    try std.testing.expect(std.meta.isError(fsopen.flushAndMoveTreeAt(a, fd, "link", fd, "other", .put)));
    try std.testing.expectError(fsopen.Error.PathEscape, fsopen.flushAndMoveTreeAt(a, fd, "new/sub", fd, "other", .put));
    try std.testing.expectError(fsopen.Error.PathEscape, fsopen.flushAndMoveTreeAt(a, fd, "new", fd, "../other", .exchange));
    try std.testing.expectError(fsopen.Error.NotFound, fsopen.flushAndMoveTreeAt(a, fd, "new", fd, "missing", .exchange));
    try std.testing.expectError(error.OutOfMemory, fsopen.flushAndMoveTreeAt(std.testing.failing_allocator, fd, "new", fd, "other", .put));

    try std.testing.expectEqual(fsopen.RenameExclOutcome.already_exists, try fsopen.flushAndMoveTreeAt(a, fd, "new", fd, "old", .put_new));
    try Moves.expectNew(fd, "new");
    _ = try fsopen.flushAndMoveTreeAt(a, fd, "new", fd, "old", .exchange);
    try Moves.expectNew(fd, "old");
    try std.testing.expect(try fsopen.existsNoFollowAt(a, fd, "new"));
    _ = try fsopen.flushAndMoveTreeAt(a, fd, "old", fd, "new", .put);
    try Moves.expectNew(fd, "new");
    try std.testing.expect(!try fsopen.existsNoFollowAt(a, fd, "old"));
}

test "fsopen: deleteTreePath removes read-only folders and accepts a missing path" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try tmpRoot(a, &tmp);
    defer a.free(root);
    const tree = try std.fmt.allocPrint(a, "{s}/tree", .{root});
    defer a.free(tree);
    const no_parent = try std.fmt.allocPrint(a, "{s}/missing/tree", .{root});
    defer a.free(no_parent);

    try tmp.dir.createDirPath(io, "tree/locked/inner");
    try tmp.dir.writeFile(io, .{ .sub_path = "tree/locked/inner/file", .data = "x" });
    {
        var dir = try fsopen.openDir(a, fsopen.CWD, tree, .{ .source = .typed, .max_bytes = 0 });
        defer dir.close();
        try fsopen.chmodTreeReadOnlyAt(a, dir.fd);
    }
    try fsopen.deleteTreePath(a, tree);
    try std.testing.expectError(error.FileNotFound, tmp.dir.access(io, "tree", .{}));
    try fsopen.deleteTreePath(a, tree);
    try fsopen.deleteTreePath(a, no_parent);

    // A link is removed, not followed.
    try tmp.dir.createDirPath(io, "kept");
    try tmp.dir.writeFile(io, .{ .sub_path = "kept/file", .data = "x" });
    try tmp.dir.symLink(io, "kept", "tree", .{});
    try fsopen.deleteTreePath(a, tree);
    try tmp.dir.access(io, "kept/file", .{});
    try std.testing.expectError(fsopen.Error.PathEscape, fsopen.deleteTreePath(a, "/"));
}

test "fsopen: treeMode gives a stored tree the digest of the copy that was stored, for every mode" {
    const tm = fsopen.treeMode;
    for (0..0o10000) |m| {
        const mode: u32 = @intCast(m);
        for ([_]bool{ false, true }) |is_dir| {
            const copy = tm(mode, is_dir, .copy);
            const stored = tm(copy, is_dir, .stored);
            try std.testing.expectEqual(tm(copy, is_dir, .digest), tm(stored, is_dir, .digest_of_stored));
            // Taken out of the store again, it is the same copy.
            try std.testing.expectEqual(copy, tm(stored, is_dir, .copy));
            try std.testing.expectEqual(@as(u32, 0), stored & 0o220);
            try std.testing.expectEqual(@as(u32, if (is_dir) 0o700 else 0o600), copy & @as(u32, if (is_dir) 0o700 else 0o600));
        }
    }
    // Locks hold these digests, so the bits in them must not change.
    try std.testing.expectEqual(@as(u32, 0o7757), tm(0o7777, false, .digest));
    try std.testing.expectEqual(@as(u32, 0o444), tm(0o644, false, .stored));
    try std.testing.expectEqual(@as(u32, 0o555), tm(0o775, true, .stored));
}

test "fsopen: a tree copy with the modes of the digest keeps read-only files and folders" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try tmpRoot(a, &tmp);
    defer a.free(root);
    var root_dir = try fsopen.openDir(a, fsopen.CWD, root, .{ .source = .typed, .max_bytes = 0 });
    defer root_dir.close();
    try tmp.dir.createDirPath(io, "src/locked");
    try tmp.dir.writeFile(io, .{ .sub_path = "src/locked/data", .data = "x" });
    const modes = [_]struct { [:0]const u8, u32 }{ .{ "locked/data", 0o444 }, .{ "locked", 0o555 } };
    var src = try fsopen.openDirBeneath(a, root_dir.fd, "src");
    defer src.close();
    for (modes) |m| try fsopen.chmodAtZ(src.fd, m[0], m[1]);
    defer fsopen.chmodTreeWritableAt(a, src.fd) catch {};

    for ([_]bool{ false, true }) |force_copy| {
        for ([_]fsopen.TreeModeUse{ .digest, .copy }) |use| {
            var dst = try fsopen.createAndOpenDirAt(a, root_dir.fd, "dst", 0o755);
            defer dst.close();
            _ = try fsopen.cloneOrCopyTreeAt(a, src.fd, dst.fd, .{ .force_copy_fallback = force_copy, .mode_use = use });
            for (modes) |m| {
                const st = try fsopen.statNoFollow(a, dst.fd, m[0]);
                try std.testing.expectEqual(fsopen.treeMode(m[1], st.kind == .directory, use), st.mode & 0o7777);
            }
            try fsopen.chmodTreeWritableAt(a, dst.fd);
            try std.testing.expect(try fsopen.removeTreeAt(a, root_dir.fd, "dst"));
        }
    }
}

test "fsopen: tree walkers accept names with two dots inside and refuse a backslash" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try tmpRoot(a, &tmp);
    defer a.free(root);
    var root_dir = try fsopen.openDir(a, fsopen.CWD, root, .{ .source = .typed, .max_bytes = 0 });
    defer root_dir.close();

    try tmp.dir.createDirPath(io, "src/sub..dir");
    try tmp.dir.createDirPath(io, "dst");
    const names = [_][]const u8{ "a..b", "..c", "d..", "...", "sub..dir/e..f" };
    for (names) |name| {
        const path = try std.fmt.allocPrint(a, "src/{s}", .{name});
        defer a.free(path);
        try tmp.dir.writeFile(io, .{ .sub_path = path, .data = name });
    }
    {
        var src = try fsopen.openDirBeneath(a, root_dir.fd, "src");
        defer src.close();
        var dst = try fsopen.openDirBeneath(a, root_dir.fd, "dst");
        defer dst.close();
        _ = try fsopen.cloneOrCopyTreeAt(a, src.fd, dst.fd, .{});
        for (names) |name| {
            const got = try fsopen.readAlloc(a, dst.fd, name, .{ .source = .project, .max_bytes = 64 });
            defer a.free(got);
            try std.testing.expectEqualStrings(name, got);
        }
        try fsopen.chmodTreeReadOnlyAt(a, dst.fd);
        try fsopen.chmodTreeWritableAt(a, dst.fd);
        _ = try fsopen.flushAndMoveTreeAt(a, root_dir.fd, "dst", root_dir.fd, "dst..moved", .put);
        _ = try fsopen.flushAndMoveTreeAt(a, root_dir.fd, "dst..moved", root_dir.fd, "dst", .put);
    }
    try std.testing.expect(try fsopen.removeTreeAt(a, root_dir.fd, "dst"));

    // The entry itself, not only what is in it.
    var staging = try fsopen.createAndOpenDirAt(a, root_dir.fd, "staging", 0o700);
    defer staging.close();
    try tmp.dir.createDirPath(io, "x..y");
    try std.testing.expect(try fsopen.removeTreeViaStagingAt(a, root_dir.fd, "x..y", staging.fd, .any));
    try tmp.dir.createDirPath(io, "x..y");
    try std.testing.expect(try fsopen.removeTreeAt(a, root_dir.fd, "x..y"));
    try std.testing.expectError(fsopen.Error.PathEscape, fsopen.removeTreeAt(a, root_dir.fd, ".."));
    try std.testing.expectError(fsopen.Error.PathEscape, fsopen.removeTreeAt(a, root_dir.fd, "../src"));

    try tmp.dir.writeFile(io, .{ .sub_path = "src/bad\\name", .data = "x" });
    var src = try fsopen.openDirBeneath(a, root_dir.fd, "src");
    defer src.close();
    var dst2 = try fsopen.createAndOpenDirAt(a, root_dir.fd, "dst2", 0o700);
    defer dst2.close();
    try std.testing.expectError(fsopen.Error.PathEscape, fsopen.cloneOrCopyTreeAt(a, src.fd, dst2.fd, .{}));
}

test "fsopen (#1877): removeTreeViaStagingAt removes only the expected entry and leaves nothing in staging" {
    const a = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try tmpRoot(a, &tmp);
    defer a.free(root);
    // Not `tmp.dir`: on Linux it is opened as a path only, and fsync refuses that.
    var parent_dir = try fsopen.openDir(a, fsopen.CWD, root, .{ .source = .typed, .max_bytes = 0 });
    defer parent_dir.close();
    const parent = parent_dir.fd;
    var staging = try fsopen.createAndOpenDirAt(a, parent, "staging", 0o700);
    defer staging.close();

    const Fixture = struct {
        fn make(al: std.mem.Allocator, fd: fsopen.Fd) !fsopen.Dir {
            var d = try fsopen.createAndOpenDirAt(al, fd, "entry", 0o700);
            errdefer d.close();
            var sub = try fsopen.createAndOpenDirAt(al, d.fd, "sub", 0o700);
            defer sub.close();
            try fsopen.replaceFile(al, sub.fd, "f", "x", .{ .source = .project, .max_bytes = 0 });
            // A store entry: read-only down to its root.
            try fsopen.chmodTreeReadOnlyAt(al, d.fd);
            return d;
        }
        fn expectStagingEmpty(al: std.mem.Allocator, fd: fsopen.Fd) !void {
            var it = try fsopen.iterate(al, fd);
            defer it.deinit();
            try std.testing.expect(try it.next() == null);
        }
    };

    try std.testing.expect(!try fsopen.removeTreeViaStagingAt(a, parent, "entry", staging.fd, .any));
    var first = try Fixture.make(a, parent);
    defer first.close();
    // The caller saw something that is not a directory.
    try std.testing.expect(!try fsopen.removeTreeViaStagingAt(a, parent, "entry", staging.fd, .{ .seen = null }));
    try std.testing.expect(try fsopen.removeTreeViaStagingAt(a, parent, "entry", staging.fd, .{ .seen = first.fd }));
    try std.testing.expect(!try fsopen.existsNoFollowAt(a, parent, "entry"));

    // Another process put a new entry under the same name: it stays, with its mode.
    var second = try Fixture.make(a, parent);
    defer second.close();
    try std.testing.expect(!try fsopen.removeTreeViaStagingAt(a, parent, "entry", staging.fd, .{ .seen = first.fd }));
    try std.testing.expectEqual(@as(u32, 0o555), (try fsopen.fstatFd(second.fd)).mode & 0o777);
    try std.testing.expect(try fsopen.existsNoFollowAt(a, second.fd, "sub"));
    try std.testing.expect(try fsopen.removeTreeViaStagingAt(a, parent, "entry", staging.fd, .any));

    try fsopen.replaceFile(a, parent, "entry", "file", .{ .source = .project, .max_bytes = 0 });
    try std.testing.expect(!try fsopen.removeTreeViaStagingAt(a, parent, "entry", staging.fd, .{ .seen = first.fd }));
    try std.testing.expect(try fsopen.removeTreeViaStagingAt(a, parent, "entry", staging.fd, .{ .seen = null }));
    try Fixture.expectStagingEmpty(a, staging.fd);
}

test "error-path: replaceFileTracked reports rename status across refusal and commit (#1402)" {
    const a = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root_rel = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}", .{&tmp.sub_path});
    defer a.free(root_rel);
    var root_dir = try fsopen.openDir(a, fsopen.CWD, root_rel, .{ .source = .typed, .max_bytes = 0 });
    defer root_dir.close();

    // Pre-rename refusal (`IsSymlink`): renamed_out stays false.
    try fsopen.createSymlinkAtZ(root_dir.fd, "target.txt", "link.yaml");
    var renamed = true;
    try std.testing.expectError(
        fsopen.Error.IsSymlink,
        fsopen.replaceFileTracked(a, root_dir.fd, "link.yaml", "nope\n", .{ .source = .project, .max_bytes = 64 }, &renamed),
    );
    try std.testing.expect(!renamed);

    // Pre-rename refusal (`PathEscape`): renamed_out stays false.
    renamed = true;
    try std.testing.expectError(
        fsopen.Error.PathEscape,
        fsopen.replaceFileTracked(a, root_dir.fd, "../escape.yaml", "nope\n", .{ .source = .project, .max_bytes = 64 }, &renamed),
    );
    try std.testing.expect(!renamed);

    // Successful replacement sets renamed_out = true.
    try fsopen.replaceFileTracked(a, root_dir.fd, "ok.yaml", "committed\n", .{ .source = .project, .max_bytes = 64 }, &renamed);
    try std.testing.expect(renamed);
    const got = try fsopen.readAlloc(a, root_dir.fd, "ok.yaml", .{ .source = .project, .max_bytes = 64 });
    defer a.free(got);
    try std.testing.expectEqualStrings("committed\n", got);
}

test "preadExact reads exact offsets, zero-length, and rejects short EOF (#1422)" {
    const a = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root_rel = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}", .{&tmp.sub_path});
    defer a.free(root_rel);
    var root_dir = try fsopen.openDir(a, fsopen.CWD, root_rel, .{ .source = .typed, .max_bytes = 0 });
    defer root_dir.close();

    try fsopen.replaceFile(a, root_dir.fd, "data.bin", "0123456789abcdef", .{ .source = .project, .max_bytes = 64 });
    var f = try fsopen.openFile(a, root_dir.fd, "data.bin", .{ .source = .project, .max_bytes = 64 });
    defer f.close();

    var empty: [0]u8 = .{};
    try fsopen.preadExact(f.fd, 0, &empty);
    try fsopen.preadExact(f.fd, 16, &empty);

    var slice: [6]u8 = undefined;
    try fsopen.preadExact(f.fd, 4, &slice);
    try std.testing.expectEqualStrings("456789", &slice);

    var too_long: [10]u8 = undefined;
    try std.testing.expectError(fsopen.Error.Io, fsopen.preadExact(f.fd, 10, &too_long));
    try std.testing.expectError(fsopen.Error.Io, fsopen.preadExact(f.fd, 16, too_long[0..1]));
}

test "replaceFile writes more than 2 GiB from one buffer (#1669)" {
    // Only macOS refuses a longer write. Linux writes a part, which the loop always continued.
    if (builtin.os.tag != .macos) return error.SkipZigTest;
    const a = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root_rel = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}", .{&tmp.sub_path});
    defer a.free(root_rel);
    var root_dir = try fsopen.openDir(a, fsopen.CWD, root_rel, .{ .source = .typed, .max_bytes = 0 });
    defer root_dir.close();

    // A sparse source: its zeros take neither disk nor memory. Marks at both ends and around the limit.
    const limit: usize = std.math.maxInt(i32);
    const len = limit + 4096;
    const marks = [_]usize{ 0, limit - 1, limit, limit + 1, len - 1 };
    {
        const fd = try std.posix.openat(root_dir.fd, "source.bin", .{ .ACCMODE = .WRONLY, .CREAT = true, .EXCL = true }, 0o600);
        defer _ = std.c.close(fd);
        for (marks, "abcde") |at, byte| {
            try std.testing.expectEqual(@as(isize, 1), std.c.pwrite(fd, &[_]u8{byte}, 1, @intCast(at)));
        }
    }
    const policy: fsopen.Policy = .{ .source = .project, .max_bytes = len };
    var source = try fsopen.mapReadOnly(a, root_dir.fd, "source.bin", policy);
    defer source.close();
    try std.testing.expectEqual(len, source.data.len);

    try fsopen.replaceFile(a, root_dir.fd, "copy.bin", source.data, policy);

    var copy = try fsopen.openFile(a, root_dir.fd, "copy.bin", policy);
    defer copy.close();
    try std.testing.expectEqual(@as(u64, len), copy.size);
    for (marks, "abcde") |at, byte| {
        var got: [1]u8 = undefined;
        try fsopen.preadExact(copy.fd, at, &got);
        try std.testing.expectEqual(byte, got[0]);
    }
}

test "openLockFileAt, flockTry, pid line, openDirOptional, and existsNoFollowAt (#1522)" {
    const a = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root_rel = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}", .{&tmp.sub_path});
    defer a.free(root_rel);
    var root_dir = try fsopen.openDir(a, fsopen.CWD, root_rel, .{ .source = .typed, .max_bytes = 0 });
    defer root_dir.close();

    // Missing dir & missing lock return null without creating anything.
    try std.testing.expect((try fsopen.openDirOptional(a, root_dir.fd, "missing-dir", .{ .source = .project, .max_bytes = 0 })) == null);
    try std.testing.expect(!(try fsopen.existsNoFollowAt(a, root_dir.fd, ".lock")));
    try std.testing.expect((try fsopen.openLockFileAt(a, root_dir.fd, ".lock", false)) == null);

    // Writer creates .lock, acquires LOCK_EX, writes PID; second fd sees contention.
    const w_fd = (try fsopen.openLockFileAt(a, root_dir.fd, ".lock", true)).?;
    defer _ = std.c.close(w_fd);
    try std.testing.expect(try fsopen.existsNoFollowAt(a, root_dir.fd, ".lock"));
    try std.testing.expect(try fsopen.flockTry(w_fd, true));
    fsopen.writePidLine(w_fd);

    const r_fd = (try fsopen.openLockFileAt(a, root_dir.fd, ".lock", false)).?;
    defer _ = std.c.close(r_fd);
    try std.testing.expect(!(try fsopen.flockTry(r_fd, false)));
    try std.testing.expect(!(try fsopen.flockTry(r_fd, true)));

    var pid_buf: [32]u8 = undefined;
    const pid_str = fsopen.preadPidLine(r_fd, &pid_buf);
    try std.testing.expect(pid_str.len > 0);

    // Symlink at .lock must fail closed with IsSymlink.
    try fsopen.createSymlinkAtZ(root_dir.fd, ".lock", ".sym-lock");
    try std.testing.expectError(fsopen.Error.IsSymlink, fsopen.openLockFileAt(a, root_dir.fd, ".sym-lock", false));
    try std.testing.expectError(fsopen.Error.IsSymlink, fsopen.openLockFileAt(a, root_dir.fd, ".sym-lock", true));
}

test "createNewFile: one of several creators wins, and an existing name stays as it is" {
    const a = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root_rel = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}", .{&tmp.sub_path});
    defer a.free(root_rel);
    var root_dir = try fsopen.openDir(a, fsopen.CWD, root_rel, .{ .source = .typed, .max_bytes = 0 });
    defer root_dir.close();

    const creators = 8;
    const Round = struct {
        dir_fd: fsopen.Fd,
        name: []const u8,
        ready: std.atomic.Value(u32) = .init(0),
        winner: std.atomic.Value(u32) = .init(0),
        wins: std.atomic.Value(u32) = .init(0),
        failed: std.atomic.Value(u32) = .init(0),

        fn create(self: *@This(), id: u8) void {
            _ = self.ready.fetchAdd(1, .acq_rel);
            while (self.ready.load(.acquire) < creators) std.atomic.spinLoopHint();
            const created = fsopen.createNewFile(std.heap.c_allocator, self.dir_fd, self.name, &.{id}) catch {
                _ = self.failed.fetchAdd(1, .acq_rel);
                return;
            };
            if (!created) return;
            _ = self.wins.fetchAdd(1, .acq_rel);
            self.winner.store(id, .release);
        }
    };
    // The umask belongs to the whole process. The threads must not leave another one behind, and it counts
    // for their files as for every other new file.
    try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "before", .data = "" });
    for (0..100) |i| {
        var name_buf: [16]u8 = undefined;
        var round: Round = .{ .dir_fd = root_dir.fd, .name = try std.fmt.bufPrint(&name_buf, "new-{d}", .{i}) };
        var threads: [creators]std.Thread = undefined;
        for (&threads, 1..) |*t, id| t.* = try std.Thread.spawn(.{}, Round.create, .{ &round, @as(u8, @intCast(id)) });
        for (threads) |t| t.join();
        try std.testing.expectEqual(@as(u32, 0), round.failed.load(.acquire));
        try std.testing.expectEqual(@as(u32, 1), round.wins.load(.acquire));
        const text = try fsopen.readAlloc(a, root_dir.fd, round.name, .{ .source = .project, .max_bytes = 16 });
        defer a.free(text);
        try std.testing.expectEqualSlices(u8, &.{@as(u8, @intCast(round.winner.load(.acquire)))}, text);
    }
    try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "after", .data = "" });
    const look: fsopen.Policy = .{ .source = .project, .max_bytes = 0 };
    const before = (try fsopen.statAnyOptional(a, root_dir.fd, "before", look)).?;
    const after = (try fsopen.statAnyOptional(a, root_dir.fd, "after", look)).?;
    try std.testing.expectEqual(before.mode, after.mode);
    const made = (try fsopen.statAnyOptional(a, root_dir.fd, "new-0", look)).?;
    try std.testing.expectEqual(before.mode, made.mode);

    // A link is an existing name too, also if it points nowhere.
    try fsopen.createSymlinkAtZ(root_dir.fd, "nowhere", "link");
    try std.testing.expect(!try fsopen.createNewFile(a, root_dir.fd, "link", "x"));
    try std.testing.expect(!try fsopen.existsNoFollowAt(a, root_dir.fd, "nowhere"));

    // No temporary file is left.
    var dir = try std.Io.Dir.cwd().openDir(std.testing.io, root_rel, .{ .iterate = true });
    defer dir.close(std.testing.io);
    var it = dir.iterate();
    while (try it.next(std.testing.io)) |entry| try std.testing.expect(std.mem.indexOf(u8, entry.name, "fsopen-") == null);
}

test "openLockFileAt and openAndLockAt: every opener gets a lock file that several create at once" {
    const a = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root_rel = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}", .{&tmp.sub_path});
    defer a.free(root_rel);
    var root_dir = try fsopen.openDir(a, fsopen.CWD, root_rel, .{ .source = .typed, .max_bytes = 0 });
    defer root_dir.close();

    const openers = 8;
    const Round = struct {
        dir_fd: fsopen.Fd,
        name: []const u8,
        ready: std.atomic.Value(u32) = .init(0),
        opened: std.atomic.Value(u32) = .init(0),

        fn open(self: *@This(), project_lock: bool) void {
            _ = self.ready.fetchAdd(1, .acq_rel);
            while (self.ready.load(.acquire) < openers) std.atomic.spinLoopHint();
            if (project_lock) {
                const fd = (fsopen.openLockFileAt(std.heap.c_allocator, self.dir_fd, self.name, true) catch return).?;
                _ = std.c.close(fd);
            } else {
                var lock = (fsopen.openAndLockAt(std.heap.c_allocator, self.dir_fd, self.name, .shared) catch return).?;
                lock.release();
            }
            _ = self.opened.fetchAdd(1, .acq_rel);
        }
    };
    for (0..200) |i| {
        var name_buf: [16]u8 = undefined;
        var round: Round = .{ .dir_fd = root_dir.fd, .name = try std.fmt.bufPrint(&name_buf, "lock-{d}", .{i}) };
        var threads: [openers]std.Thread = undefined;
        for (&threads) |*t| t.* = try std.Thread.spawn(.{}, Round.open, .{ &round, i % 2 == 0 });
        for (threads) |t| t.join();
        try std.testing.expectEqual(@as(u32, openers), round.opened.load(.acquire));
    }
}

test "plugin_boundary: acceptStr, acceptStruct, acceptLen, and self acceptCode" {
    const pb = plugin_boundary;
    // acceptStr: NUL required inside fixed buffer
    var good = [_]u8{ 'a', 'b', 0, 'x' };
    try std.testing.expectEqualStrings("ab", try pb.acceptStr(&good));
    var empty = [_]u8{ 0, 'x' };
    try std.testing.expectEqualStrings("", try pb.acceptStr(&empty));
    var unterminated = [_]u8{ 'a', 'b', 'c', 'd' };
    try std.testing.expectError(pb.Error.PluginAbiMismatch, pb.acceptStr(&unterminated));

    // acceptStruct
    const Dummy = extern struct { a: u64, b: u32, _pad: u32 };
    try pb.acceptStruct(Dummy, @sizeOf(Dummy), 3, 3);
    try std.testing.expectError(pb.Error.PluginAbiMismatch, pb.acceptStruct(Dummy, @sizeOf(Dummy) - 4, 3, 3));
    try std.testing.expectError(pb.Error.PluginAbiMismatch, pb.acceptStruct(Dummy, @sizeOf(Dummy), 2, 3));

    // acceptLen
    try pb.acceptLen(4096, 4096);
    try std.testing.expectError(pb.Error.PluginAbiMismatch, pb.acceptLen(4096, 2048));
    try std.testing.expectError(pb.Error.PluginAbiMismatch, pb.acceptLen(4096, 8192));

    // imageOf + acceptCode + acceptCodeInResolvedImage on host function vs writable data vs zero
    try std.testing.expectError(pb.Error.PluginAbiMismatch, pb.imageOf(0));
    try std.testing.expectError(pb.Error.PluginAbiMismatch, pb.acceptCodeInResolvedImage(0));
    const Anchor = struct {
        fn probe() callconv(.c) void {}
    };
    const self_fn_addr = @intFromPtr(&Anchor.probe);
    const self_img = try pb.acceptCodeInResolvedImage(self_fn_addr);
    try std.testing.expect(pb.acceptCode(self_img, self_fn_addr));
    try std.testing.expect(!pb.acceptCode(self_img, 0));

    // RTLD_NOLOAD mode must include a binding flag (RTLD_NOW) for POSIX / Linux glibc (#997).
    try std.testing.expect((pb.rtld_noload_mode & pb.RTLD_NOW) != 0);
    try std.testing.expect((pb.rtld_noload_mode & pb.RTLD_NOLOAD) != 0);

    // Writable data variable in our own image MUST be refused by acceptCode.
    const DataHolder = struct {
        var writable_data: [64]u8 align(16) = @splat(0x42);
    };
    try std.testing.expect(!pb.acceptCode(self_img, @intFromPtr(&DataHolder.writable_data)));
    try std.testing.expectError(pb.Error.PluginAbiMismatch, pb.acceptCodeInResolvedImage(@intFromPtr(&DataHolder.writable_data)));
}

test "plugin_boundary (#896): copyIn and copyInExact enforce size-first, zero-fill tail, enum and bool validation" {
    const pb = plugin_boundary;

    const Kind = enum(u8) { alpha = 0, beta = 1 };
    const Inner = extern struct {
        code: Kind = .alpha,
        flag: bool = false,
        _pad: [2]u8 = @splat(0),
    };
    const Wire = extern struct {
        size: u32 = @sizeOf(@This()),
        kind: Kind = .alpha,
        active: bool = false,
        _pad: [2]u8 = @splat(0),
        inner: Inner = .{},
        tail_val: u64 = 0,
    };

    // 1. Null pointer fails closed.
    try std.testing.expectError(pb.Error.PluginAbiMismatch, pb.copyIn(Wire, null, 8));
    try std.testing.expectError(pb.Error.PluginAbiMismatch, pb.copyInExact(Wire, null));

    // 2. Exact copy succeeds.
    const good: Wire = .{
        .size = @sizeOf(Wire),
        .kind = .beta,
        .active = true,
        .inner = .{ .code = .beta, .flag = true },
        .tail_val = 0x1122_3344_5566_7788,
    };
    const copied_exact = try pb.copyInExact(Wire, &good);
    try std.testing.expectEqual(good, copied_exact);

    // 3. Prefix copy (size < @sizeOf(Wire), >= min_size): only `size` bytes read, tail zero-filled.
    var short_buf: [@offsetOf(Wire, "tail_val")]u8 align(8) = @splat(0);
    const short_sz: u32 = @intCast(short_buf.len);
    @memcpy(short_buf[0..4], std.mem.asBytes(&short_sz));
    short_buf[@offsetOf(Wire, "kind")] = 1; // .beta
    short_buf[@offsetOf(Wire, "active")] = 1; // true
    const copied_short = try pb.copyIn(Wire, &short_buf, short_buf.len);
    try std.testing.expectEqual(short_sz, copied_short.size);
    try std.testing.expectEqual(Kind.beta, copied_short.kind);
    try std.testing.expect(copied_short.active);
    try std.testing.expectEqual(@as(u64, 0), copied_short.tail_val);

    // 4. Truncated below min_size refused after reading only 4 bytes (buffer is literally 4 bytes!).
    var tiny_buf: [4]u8 align(4) = undefined;
    const tiny_sz: u32 = 4;
    @memcpy(&tiny_buf, std.mem.asBytes(&tiny_sz));
    try std.testing.expectError(pb.Error.PluginAbiMismatch, pb.copyIn(Wire, &tiny_buf, 12));
    try std.testing.expectError(pb.Error.PluginAbiMismatch, pb.copyInExact(Wire, &tiny_buf));

    // 5. Oversized rejected by copyInExact (catches W2-class layout mismatch).
    var big_bytes: [@sizeOf(Wire)]u8 align(8) = std.mem.asBytes(&good).*;
    const big_sz: u32 = @sizeOf(Wire) + 128;
    @memcpy(big_bytes[0..4], std.mem.asBytes(&big_sz));
    try std.testing.expectError(pb.Error.PluginAbiMismatch, pb.copyInExact(Wire, &big_bytes));
    // copyIn accepts forward-compatible larger size and clamps copy to @sizeOf(Wire).
    const copied_big = try pb.copyIn(Wire, &big_bytes, @sizeOf(Wire));
    try std.testing.expectEqual(big_sz, copied_big.size);
    try std.testing.expectEqual(good.tail_val, copied_big.tail_val);

    // 6. Invalid top-level enum byte refused before constructing Wire.
    var bad_enum: [@sizeOf(Wire)]u8 align(8) = std.mem.asBytes(&good).*;
    bad_enum[@offsetOf(Wire, "kind")] = 99;
    try std.testing.expectError(pb.Error.PluginAbiMismatch, pb.copyInExact(Wire, &bad_enum));

    // 7. Invalid nested enum byte refused before constructing Wire.
    var bad_nested_enum: [@sizeOf(Wire)]u8 align(8) = std.mem.asBytes(&good).*;
    bad_nested_enum[@offsetOf(Wire, "inner") + @offsetOf(Inner, "code")] = 42;
    try std.testing.expectError(pb.Error.PluginAbiMismatch, pb.copyInExact(Wire, &bad_nested_enum));

    // 8. Invalid bool byte (> 1) refused (top-level and nested).
    var bad_bool: [@sizeOf(Wire)]u8 align(8) = std.mem.asBytes(&good).*;
    bad_bool[@offsetOf(Wire, "active")] = 2;
    try std.testing.expectError(pb.Error.PluginAbiMismatch, pb.copyInExact(Wire, &bad_bool));

    var bad_nested_bool: [@sizeOf(Wire)]u8 align(8) = std.mem.asBytes(&good).*;
    bad_nested_bool[@offsetOf(Wire, "inner") + @offsetOf(Inner, "flag")] = 0xff;
    try std.testing.expectError(pb.Error.PluginAbiMismatch, pb.copyInExact(Wire, &bad_nested_bool));
}

test "fsopen: macOS mappings are VM_INHERIT_NONE over their whole length and survive fork+exec" {
    if (comptime builtin.os.tag != .macos) return;

    const vm_test = struct {
        const VM_REGION_BASIC_INFO_64: c_int = 9;
        const VM_INHERIT_COPY: u32 = 1;
        const VM_INHERIT_NONE: u32 = 2;

        extern "c" var mach_task_self_: u32;
        extern "c" fn mach_vm_region(
            target_task: u32,
            address: *u64,
            size: *u64,
            flavor: c_int,
            info: [*]u32,
            info_cnt: *u32,
            object_name: *u32,
        ) c_int;
        extern "c" fn mach_port_deallocate(task: u32, name: u32) c_int;
        extern "c" fn fork() std.c.pid_t;
        extern "c" fn execve(
            path: [*:0]const u8,
            argv: [*:null]const ?[*:0]const u8,
            envp: [*:null]const ?[*:0]const u8,
        ) c_int;
        extern "c" fn waitpid(pid: std.c.pid_t, status: *c_int, options: c_int) std.c.pid_t;
        extern "c" fn _exit(status: c_int) noreturn;

        /// Expects `want` on every VM region that overlaps `[ptr, ptr + len)`.
        fn expectInheritance(want: u32, ptr: [*]const u8, len: usize) !void {
            const end: u64 = @intFromPtr(ptr) + len;
            var next: u64 = @intFromPtr(ptr);
            while (next < end) {
                var addr = next;
                var size: u64 = 0;
                var info: [9]u32 = @splat(0);
                var count: u32 = info.len;
                var obj_name: u32 = 0;
                const kr = mach_vm_region(
                    mach_task_self_,
                    &addr,
                    &size,
                    VM_REGION_BASIC_INFO_64,
                    &info,
                    &count,
                    &obj_name,
                );
                if (obj_name != 0) _ = mach_port_deallocate(mach_task_self_, obj_name);
                try std.testing.expectEqual(@as(c_int, 0), kr);
                try std.testing.expect(addr <= next and addr + size > next);
                try std.testing.expectEqual(want, info[2]);
                next = addr + size;
            }
        }

        fn runForkExecTrue() !void {
            const pid = fork();
            if (pid == 0) {
                const argv = [_:null]?[*:0]const u8{ "/usr/bin/true", null };
                const envp = [_:null]?[*:0]const u8{null};
                _ = execve("/usr/bin/true", &argv, &envp);
                _exit(127);
            }
            try std.testing.expect(pid > 0);
            var status: c_int = 0;
            while (true) {
                const w = waitpid(pid, &status, 0);
                if (w == pid) break;
                try std.testing.expectEqual(std.c.E.INTR, std.posix.errno(w));
            }
            const ustatus: u32 = @bitCast(status);
            try std.testing.expect(std.c.W.IFEXITED(ustatus));
            try std.testing.expectEqual(@as(u32, 0), std.c.W.EXITSTATUS(ustatus));
        }
    };

    const a = std.testing.allocator;
    const io = std.testing.io;
    const page_sz = std.heap.pageSize();

    // Control check: a raw mmap without minherit has VM_INHERIT_COPY, confirming our Mach probe.
    const raw_ctrl = try std.posix.mmap(
        null,
        page_sz,
        .{ .READ = true, .WRITE = true },
        .{ .TYPE = .PRIVATE, .ANONYMOUS = true },
        -1,
        0,
    );
    defer std.posix.munmap(raw_ctrl);
    try vm_test.expectInheritance(vm_test.VM_INHERIT_COPY, raw_ctrl.ptr, raw_ctrl.len);

    // Read-only file mapping (including non-page-multiple length) gets VM_INHERIT_NONE.
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try tmpRoot(a, &tmp);
    defer a.free(root);
    const file_len: usize = page_sz * 4 + 37;
    const file_bytes = try a.alloc(u8, file_len);
    defer a.free(file_bytes);
    for (file_bytes, 0..) |*b, i| b.* = @truncate((i * 131 + 17) ^ (i >> 8));
    try tmp.dir.writeFile(io, .{ .sub_path = "weights.bin", .data = file_bytes });

    var dir = try fsopen.openDir(a, fsopen.CWD, root, .{ .source = .typed, .max_bytes = 0 });
    defer dir.close();
    var mapped_ro = try fsopen.mapReadOnly(a, dir.fd, "weights.bin", .{ .source = .typed, .max_bytes = file_len });
    defer mapped_ro.close();
    try vm_test.expectInheritance(vm_test.VM_INHERIT_NONE, mapped_ro.data.ptr, mapped_ro.data.len);

    const chunk_bytes: usize = 64 * 1024 * 1024;
    const num_chunks: usize = 2;
    var chunks: [num_chunks][]align(std.heap.page_size_min) u8 = undefined;
    var mapped_count: usize = 0;
    defer for (chunks[0..mapped_count]) |c| fsopen.unmapAnonymous(c);

    for (0..num_chunks) |ci| {
        const c = try fsopen.mapAnonymous(chunk_bytes);
        chunks[ci] = c;
        mapped_count += 1;
        try vm_test.expectInheritance(vm_test.VM_INHERIT_NONE, c.ptr, c.len);
        var off: usize = 0;
        var pg: usize = 0;
        while (off < c.len) : ({
            off += page_sz;
            pg += 1;
        }) {
            const tag: u8 = @truncate((ci * 37) ^ (pg * 13) ^ 0xA5);
            c[off] = tag;
            c[off + page_sz - 1] = ~tag;
        }
    }

    try vm_test.runForkExecTrue();

    // The parent still reads what it wrote.
    for (chunks, 0..) |c, ci| {
        var off: usize = 0;
        var pg: usize = 0;
        while (off < c.len) : ({
            off += page_sz;
            pg += 1;
        }) {
            const tag: u8 = @truncate((ci * 37) ^ (pg * 13) ^ 0xA5);
            try std.testing.expectEqual(tag, c[off]);
            try std.testing.expectEqual(~tag, c[off + page_sz - 1]);
        }
    }
    try std.testing.expectEqualSlices(u8, file_bytes, mapped_ro.data);
}

test "fsopen: minherit failure is reported once and does not stop mapAnonymous or mapFileReadOnly" {
    const hook = struct {
        var calls: std.atomic.Value(usize) = .init(0);
        var last_len: std.atomic.Value(usize) = .init(0);
        var last_inherit: std.atomic.Value(c_int) = .init(0);

        fn failMinherit(_: ?*anyopaque, len: usize, inherit: c_int) callconv(.c) c_int {
            _ = calls.fetchAdd(1, .acq_rel);
            last_len.store(len, .release);
            last_inherit.store(inherit, .release);
            return -1;
        }
    };
    hook.calls.store(0, .release);
    hook.last_len.store(0, .release);
    hook.last_inherit.store(0, .release);

    const a = std.testing.allocator;
    const io = std.testing.io;
    const page_sz = std.heap.pageSize();
    var warn_state: fsopen.ForkExcludeWarnState = .{};

    // Direct helper check: non-page-aligned length rounds up, failure is non-fatal and warns once.
    var dummy: [16]u8 = @splat(0);
    try std.testing.expect(!fsopen.excludeRangeFromForkWith(&dummy, 17, hook.failMinherit, &warn_state));
    try std.testing.expectEqual(page_sz, hook.last_len.load(.acquire));
    try std.testing.expectEqual(@as(c_int, 2), hook.last_inherit.load(.acquire));
    try std.testing.expectEqual(@as(usize, 1), warn_state.warn_count.load(.acquire));

    // Subsequent failures must not warn a second time.
    try std.testing.expect(!fsopen.excludeRangeFromForkWith(&dummy, page_sz + 1, hook.failMinherit, &warn_state));
    try std.testing.expectEqual(page_sz * 2, hook.last_len.load(.acquire));
    try std.testing.expectEqual(@as(usize, 1), warn_state.warn_count.load(.acquire));

    // End-to-end mapAnonymous + mapFileReadOnly with failing minherit must still succeed and warn once.
    var e2e_warn: fsopen.ForkExcludeWarnState = .{};
    const m1 = try fsopen.mapAnonymousWithForkExclude(page_sz, hook.failMinherit, &e2e_warn);
    defer fsopen.unmapAnonymous(m1);
    m1[0] = 0x5A;
    m1[page_sz - 1] = 0xA5;
    try std.testing.expectEqual(@as(u8, 0x5A), m1[0]);
    try std.testing.expectEqual(@as(u8, 0xA5), m1[page_sz - 1]);

    const m2 = try fsopen.mapAnonymousWithForkExclude(page_sz, hook.failMinherit, &e2e_warn);
    defer fsopen.unmapAnonymous(m2);
    m2[0] = 0x33;
    try std.testing.expectEqual(@as(u8, 0x33), m2[0]);

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try tmpRoot(a, &tmp);
    defer a.free(root);
    try tmp.dir.writeFile(io, .{ .sub_path = "ro.bin", .data = "hello-weights" });
    var dir = try fsopen.openDir(a, fsopen.CWD, root, .{ .source = .typed, .max_bytes = 0 });
    defer dir.close();
    var f = try fsopen.openFile(a, dir.fd, "ro.bin", .{ .source = .typed, .max_bytes = 64 });
    defer f.close();
    var ro1 = try fsopen.mapFileReadOnlyWithForkExclude(&f, f.size, hook.failMinherit, &e2e_warn);
    defer ro1.close();
    try std.testing.expectEqualStrings("hello-weights", ro1.data);
    var ro2 = try fsopen.mapFileReadOnlyWithForkExclude(&f, f.size, hook.failMinherit, &e2e_warn);
    defer ro2.close();
    try std.testing.expectEqualStrings("hello-weights", ro2.data);

    if (comptime builtin.os.tag == .macos) {
        try std.testing.expectEqual(@as(usize, 1), e2e_warn.warn_count.load(.acquire));
    }
}

test "isUnwritableFs, createAndOpenDirAt existing dir, and openAndLockAt AccessDenied fail-closed (#1628)" {
    // 1. isUnwritableFs / classifyUnwritableFs / classifyStorageResult match ONLY ReadOnlyFs and NoSpace;
    //    AccessDenied is NEVER classified as an unwritable filesystem.
    try std.testing.expect(fsopen.isUnwritableFs(fsopen.Error.ReadOnlyFs));
    try std.testing.expect(fsopen.isUnwritableFs(fsopen.Error.NoSpace));
    try std.testing.expect(!fsopen.isUnwritableFs(fsopen.Error.AccessDenied));
    try std.testing.expect(!fsopen.isUnwritableFs(fsopen.Error.Io));
    try std.testing.expect(!fsopen.isUnwritableFs(fsopen.Error.NotFound));
    try std.testing.expect(!fsopen.isUnwritableFs(fsopen.Error.OutOfMemory));
    try std.testing.expectEqual(@as(?fsopen.StorageBlock, .read_only), fsopen.classifyUnwritableFs(fsopen.Error.ReadOnlyFs));
    try std.testing.expectEqual(@as(?fsopen.StorageBlock, .no_space), fsopen.classifyUnwritableFs(fsopen.Error.NoSpace));
    try std.testing.expectEqual(@as(?fsopen.StorageBlock, null), fsopen.classifyUnwritableFs(fsopen.Error.AccessDenied));
    try std.testing.expectEqual(fsopen.StorageOutcome(u8){ .blocked = .read_only }, try fsopen.classifyStorageResult(u8, fsopen.Error.ReadOnlyFs));
    try std.testing.expectEqual(fsopen.StorageOutcome(u8){ .blocked = .no_space }, try fsopen.classifyStorageResult(u8, fsopen.Error.NoSpace));
    try std.testing.expectEqual(fsopen.StorageOutcome(u8){ .ok = 7 }, try fsopen.classifyStorageResult(u8, @as(fsopen.Error!u8, 7)));
    try std.testing.expectError(fsopen.Error.AccessDenied, fsopen.classifyStorageResult(u8, fsopen.Error.AccessDenied));

    // 2. createAndOpenDirAt opens an already-existing dir and rejects a regular file or symlink.
    const a = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root_rel = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}", .{&tmp.sub_path});
    defer a.free(root_rel);
    var root_dir = try fsopen.openDir(a, fsopen.CWD, root_rel, .{ .source = .typed, .max_bytes = 0 });
    defer root_dir.close();

    var d1 = try fsopen.createAndOpenDirAt(a, root_dir.fd, "sub", 0o700);
    d1.close();
    var d2 = try fsopen.createAndOpenDirAt(a, root_dir.fd, "sub", 0o700);
    d2.close();
    try fsopen.replaceFile(a, root_dir.fd, "reg", "hi", .{ .source = .project, .max_bytes = 0 });
    try std.testing.expectError(fsopen.Error.NotDir, fsopen.createAndOpenDirAt(a, root_dir.fd, "reg", 0o700));
    try fsopen.createSymlinkAtZ(root_dir.fd, "sub", "sym-sub");
    try std.testing.expectError(fsopen.Error.IsSymlink, fsopen.createAndOpenDirAt(a, root_dir.fd, "sym-sub", 0o700));

    // 3. openAndLockAt(.shared) MUST fail closed with AccessDenied when .lock is mode 0000
    //    (unlocked shared open is permitted ONLY on EROFS, never EACCES).
    if (std.c.geteuid() != 0) {
        var lk = (try fsopen.openAndLockAt(a, root_dir.fd, ".lock", .exclusive)).?;
        lk.release();
        const rc = std.c.fchmodat(root_dir.fd, ".lock", 0o000, 0);
        try std.testing.expectEqual(@as(c_int, 0), rc);
        defer _ = std.c.fchmodat(root_dir.fd, ".lock", 0o600, 0);
        try std.testing.expectError(fsopen.Error.AccessDenied, fsopen.openAndLockAt(a, root_dir.fd, ".lock", .shared));
    }
}

test "fsopen: checkNewEntryAllowed wants write and search permission (#2145)" {
    const a = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try tmpRoot(a, &tmp);
    defer a.free(root);
    var dir = try fsopen.openDir(a, fsopen.CWD, root, .{ .source = .typed, .max_bytes = 0 });
    defer dir.close();
    defer fsopen.chmodFd(dir.fd, 0o755) catch {};

    try fsopen.checkNewEntryAllowed(dir.fd);
    try fsopen.checkNewEntryAllowed(fsopen.CWD);
    if (std.c.geteuid() == 0) return;
    for ([_]u32{ 0o555, 0o666, 0o000 }) |mode| {
        try fsopen.chmodFd(dir.fd, mode);
        try std.testing.expectError(fsopen.Error.AccessDenied, fsopen.checkNewEntryAllowed(dir.fd));
    }
    try fsopen.chmodFd(dir.fd, 0o300);
    try fsopen.checkNewEntryAllowed(dir.fd);
}

test "fsopen: appendChunks creates 0600 regular file, appends across truncation, refuses symlink/dir" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try tmpRoot(a, &tmp);
    defer a.free(root);

    const dump_path = try std.fmt.allocPrint(a, "{s}/logits.bin", .{root});
    defer a.free(dump_path);

    const policy: fsopen.Policy = .{ .source = .output, .max_bytes = 0 };
    try fsopen.appendChunks(a, fsopen.CWD, dump_path, &.{ "abc", "def" }, 0o600, policy);

    var dir = try fsopen.openDir(a, fsopen.CWD, root, .{ .source = .typed, .max_bytes = 0 });
    defer dir.close();
    const st = try fsopen.statNoFollow(a, dir.fd, "logits.bin");
    try std.testing.expectEqual(fsopen.Kind.file, st.kind);
    try std.testing.expectEqual(@as(u32, 0o600), st.mode & 0o777);

    // Second append extends file.
    try fsopen.appendChunks(a, fsopen.CWD, dump_path, &.{"ghi"}, 0o600, policy);
    const got1 = try fsopen.readAlloc(a, dir.fd, "logits.bin", .{ .source = .entry, .max_bytes = 64 });
    defer a.free(got1);
    try std.testing.expectEqualStrings("abcdefghi", got1);

    // External truncation followed by append writes from offset 0 (no sparse hole).
    try tmp.dir.writeFile(io, .{ .sub_path = "logits.bin", .data = "" });
    try fsopen.appendChunks(a, fsopen.CWD, dump_path, &.{"xy"}, 0o600, policy);
    const got2 = try fsopen.readAlloc(a, dir.fd, "logits.bin", .{ .source = .entry, .max_bytes = 64 });
    defer a.free(got2);
    try std.testing.expectEqualStrings("xy", got2);

    // Symlink leaf is refused with Error.IsSymlink (target untouched).
    try fsopen.createSymlinkAtZ(dir.fd, "logits.bin", "link.bin");
    const link_path = try std.fmt.allocPrint(a, "{s}/link.bin", .{root});
    defer a.free(link_path);
    try std.testing.expectError(fsopen.Error.IsSymlink, fsopen.appendChunks(a, fsopen.CWD, link_path, &.{"bad"}, 0o600, policy));

    // Directory target is refused with Error.NotRegular.
    try tmp.dir.createDirPath(io, "subdir");
    const sub_path = try std.fmt.allocPrint(a, "{s}/subdir", .{root});
    defer a.free(sub_path);
    try std.testing.expectError(fsopen.Error.NotRegular, fsopen.appendChunks(a, fsopen.CWD, sub_path, &.{"bad"}, 0o600, policy));

    // openOutputEmptyOrCreate, statOutput, and truncateRegular honor O_NOFOLLOW and exact size.
    const st_existing = try fsopen.statOutput(a, fsopen.CWD, dump_path, policy);
    try std.testing.expectEqual(@as(u64, 2), st_existing.size);
    try fsopen.truncateRegular(a, fsopen.CWD, dump_path, 1, policy);
    const st_trunc = try fsopen.statOutput(a, fsopen.CWD, dump_path, policy);
    try std.testing.expectEqual(@as(u64, 1), st_trunc.size);
    const got3 = try fsopen.readAlloc(a, dir.fd, "logits.bin", .{ .source = .entry, .max_bytes = 64 });
    defer a.free(got3);
    try std.testing.expectEqualStrings("x", got3);

    const new_path = try std.fmt.allocPrint(a, "{s}/fresh.bin", .{root});
    defer a.free(new_path);
    const st_new = try fsopen.openOutputEmptyOrCreate(a, fsopen.CWD, new_path, 0o600, policy);
    try std.testing.expectEqual(@as(u64, 0), st_new.size);
    try std.testing.expectEqual(@as(u32, 0o600), st_new.mode & 0o777);

    // Symlink refused across openOutputEmptyOrCreate, statOutput, and truncateRegular.
    try std.testing.expectError(fsopen.Error.IsSymlink, fsopen.openOutputEmptyOrCreate(a, fsopen.CWD, link_path, 0o600, policy));
    try std.testing.expectError(fsopen.Error.IsSymlink, fsopen.statOutput(a, fsopen.CWD, link_path, policy));
    try std.testing.expectError(fsopen.Error.IsSymlink, fsopen.truncateRegular(a, fsopen.CWD, link_path, 0, policy));

    // Directory (non-regular) refused across openOutputEmptyOrCreate, statOutput, and truncateRegular.
    try std.testing.expectError(fsopen.Error.NotRegular, fsopen.openOutputEmptyOrCreate(a, fsopen.CWD, sub_path, 0o600, policy));
    try std.testing.expectError(fsopen.Error.NotRegular, fsopen.statOutput(a, fsopen.CWD, sub_path, policy));
    try std.testing.expectError(fsopen.Error.NotRegular, fsopen.truncateRegular(a, fsopen.CWD, sub_path, 0, policy));

    // truncateRegular clamps to min(current_size, length) and never zero-extends an already-shorter file.
    try fsopen.truncateRegular(a, fsopen.CWD, dump_path, 128, policy);
    const st_clamped = try fsopen.statOutput(a, fsopen.CWD, dump_path, policy);
    try std.testing.expectEqual(@as(u64, 1), st_clamped.size);
}

test "fsopen (#1860): replaceFile sweeps unlocked stale temps while preserving flock-held live temps" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try tmpRoot(a, &tmp);
    defer a.free(root);

    var dir = try fsopen.openDir(a, fsopen.CWD, root, .{ .source = .typed, .max_bytes = 0 });
    defer dir.close();

    // Create one abandoned (unlocked) crash-leftover temp and one actively locked temp.
    try tmp.dir.writeFile(io, .{ .sub_path = ".target.bin.fsopen-dead01", .data = "abandoned" });
    try tmp.dir.writeFile(io, .{ .sub_path = ".target.bin.fsopen-live01", .data = "in-flight" });
    try tmp.dir.writeFile(io, .{ .sub_path = ".other.bin.fsopen-keep01", .data = "other-target" });

    var live_f = try fsopen.openFile(a, dir.fd, ".target.bin.fsopen-live01", .{ .source = .entry, .max_bytes = 64 });
    var live_closed = false;
    defer if (!live_closed) live_f.close();

    const c_lock = struct {
        extern "c" fn flock(fd: c_int, op: c_int) c_int;
    };
    const LOCK_EX: c_int = 2;
    const LOCK_NB: c_int = 4;
    try std.testing.expectEqual(@as(c_int, 0), c_lock.flock(live_f.fd, LOCK_EX | LOCK_NB));

    // replaceFile on target.bin must sweep the abandoned temp, preserve the locked live temp,
    // preserve unrelated target temps, and commit target.bin cleanly.
    try fsopen.replaceFile(a, dir.fd, "target.bin", "fresh-payload", .{ .source = .project, .max_bytes = 0 });
    try std.testing.expectError(fsopen.Error.NotFound, fsopen.statNoFollow(a, dir.fd, ".target.bin.fsopen-dead01"));
    _ = try fsopen.statNoFollow(a, dir.fd, ".target.bin.fsopen-live01");
    _ = try fsopen.statNoFollow(a, dir.fd, ".other.bin.fsopen-keep01");

    // removeStaleTemps must also preserve the locked live temp.
    try std.testing.expectEqual(@as(usize, 0), try fsopen.removeStaleTemps(a, dir.fd, "target.bin"));
    _ = try fsopen.statNoFollow(a, dir.fd, ".target.bin.fsopen-live01");

    // Once the live writer exits / closes its fd, the lock is released and the next replaceFile sweeps it.
    live_f.close();
    live_closed = true;
    try fsopen.replaceFile(a, dir.fd, "target.bin", "second-payload", .{ .source = .project, .max_bytes = 0 });
    try std.testing.expectError(fsopen.Error.NotFound, fsopen.statNoFollow(a, dir.fd, ".target.bin.fsopen-live01"));

    const got = try fsopen.readAlloc(a, dir.fd, "target.bin", .{ .source = .project, .max_bytes = 64 });
    defer a.free(got);
    try std.testing.expectEqualStrings("second-payload", got);

    // FileSizeLimit is a process/file limit, not a read-only or full filesystem.
    try std.testing.expect(!fsopen.isUnwritableFs(fsopen.Error.FileSizeLimit));
    try std.testing.expectEqual(@as(?fsopen.StorageBlock, null), fsopen.classifyUnwritableFs(fsopen.Error.FileSizeLimit));
}
