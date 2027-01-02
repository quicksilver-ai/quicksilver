// SPDX-License-Identifier: Apache-2.0
//! Which programs use files below a folder now (#2386).
//!
//! An empty answer does not mean that there is none: programs of other users, and programs that show none
//! of the signs below, are not found. So no message may say that nothing runs. A command line can hold a
//! password, so it never leaves this file.
const std = @import("std");
const builtin = @import("builtin");
const fsopen = @import("fsopen");

const Allocator = std.mem.Allocator;
const is_macos = builtin.os.tag == .macos;

/// The most that a look may take. The command that asks is doing something else for the user.
pub const LIMIT_MS = 1000;

pub const Sign = enum {
    /// The program holds a folder open, or works in it. After a rename of that folder it still has the old files.
    handle,
    /// Its program file, a library or its command line has the path. What it opens later comes from that path.
    path,
};

pub const Program = struct {
    pid: i32,
    /// With `pid`, this tells the program from a later one with the same number.
    started: u64,
    name: []const u8,
    /// Index of the folder.
    folder: usize,
    sign: Sign,

    pub fn stillRuns(self: *const Program) bool {
        const now = ProcessInfo.of(self.pid) orelse return false;
        return now.started == self.started;
    }
};

pub const Found = struct {
    programs: []const Program = &.{},
    /// False: the time was over before every program was looked at, or the system did not answer.
    complete: bool = true,
};

/// The processes that `look` can look at: those of this user, without this one and the ones that it runs in.
pub fn others(a: Allocator) (Allocator.Error || error{IoFailed})![]const i32 {
    var all: std.ArrayListUnmanaged(i32) = .empty;
    errdefer all.deinit(a);
    if (is_macos) {
        try all.resize(a, 1024);
        while (true) {
            const n = darwin.proc_listallpids(all.items.ptr, @intCast(all.items.len * @sizeOf(i32)));
            if (n <= 0) return error.IoFailed;
            // A full list can lack some.
            if (n < all.items.len) {
                all.items.len = @intCast(n);
                break;
            }
            try all.resize(a, all.items.len * 2);
        }
    } else {
        var proc = fsopen.openDir(a, fsopen.CWD, "/proc", .{ .source = .typed, .max_bytes = 0 }) catch |err| return ioError(err);
        defer proc.close();
        var it = fsopen.iterate(a, proc.fd) catch |err| return ioError(err);
        defer it.deinit();
        while (nextOf(&it) catch |err| return ioError(err)) |entry| {
            if (!std.ascii.isDigit(entry.name[0])) continue;
            try all.append(a, std.fmt.parseInt(i32, entry.name, 10) catch return error.IoFailed);
        }
    }

    var own: [64]i32 = undefined;
    var depth: usize = 0;
    var at: i32 = @intCast(std.c.getpid());
    while (depth < own.len and at > 1) : (depth += 1) {
        own[depth] = at;
        at = (ProcessInfo.of(at) orelse ProcessInfo{}).parent;
    }
    const uid: u32 = @intCast(std.c.geteuid());
    var kept: usize = 0;
    for (all.items) |pid| {
        if (std.mem.indexOfScalar(i32, own[0..depth], pid) != null) continue;
        const info = ProcessInfo.of(pid) orelse continue;
        if (info.uid != uid) continue;
        all.items[kept] = pid;
        kept += 1;
    }
    all.shrinkRetainingCapacity(kept);
    return all.toOwnedSlice(a);
}

fn ioError(err: fsopen.Error) (Allocator.Error || error{IoFailed}) {
    return if (err == error.OutOfMemory) error.OutOfMemory else error.IoFailed;
}

/// The next entry of a folder in `/proc`, where entries go away while it is read.
fn nextOf(it: *fsopen.Iterator) fsopen.Error!?fsopen.Entry {
    while (true) {
        return it.next() catch |err| switch (err) {
            error.NotFound => continue,
            else => return err,
        };
    }
}

fn procPath(buf: *[64]u8, pid: i32, name: []const u8) []const u8 {
    return std.fmt.bufPrint(buf, "/proc/{d}/{s}", .{ pid, name }) catch unreachable;
}

/// Which of `pids` use something in one of `folders`, which are full paths without links. The names and the
/// list belong to the caller.
pub fn look(a: Allocator, io: std.Io, pids: []const i32, folders: []const []const u8, limit_ms: u32) Allocator.Error!Found {
    var programs: std.ArrayListUnmanaged(Program) = .empty;
    errdefer {
        for (programs.items) |p| a.free(p.name);
        programs.deinit(a);
    }
    const end = nowNs(io) + @as(i96, limit_ms) * std.time.ns_per_ms;
    const Candidate = struct { info: ?ProcessInfo, search: Search };
    const candidates = try a.alloc(Candidate, pids.len);
    defer a.free(candidates);
    for (pids, candidates) |pid, *c| c.* = .{
        .info = ProcessInfo.of(pid),
        .search = .{ .io = io, .folders = folders, .end = end },
    };
    // The slow part comes last, so that a busy computer does not hide the programs that the quick one finds.
    const complete = search: for (std.enums.values(Part)) |part| {
        for (pids, candidates) |pid, *c| {
            if (c.info == null) continue;
            try scan(a, pid, part, &c.search);
            if (c.search.late) break :search false;
        }
    } else !is_macos or
        // This program has a file of its own, so no answer means that this macOS does not know the question.
        darwin.ask(darwin.Region, @intCast(std.c.getpid()), .region, 0) != null;
    for (pids, candidates) |pid, *c| {
        const folder = c.search.folder orelse continue;
        const name = try a.dupe(u8, c.info.?.name());
        errdefer a.free(name);
        try programs.append(a, .{ .pid = pid, .started = c.info.?.started, .name = name, .folder = folder, .sign = c.search.sign });
    }
    return .{ .programs = try programs.toOwnedSlice(a), .complete = complete };
}

const Part = enum {
    /// The command line, and the folders that the program has open.
    quick,
    /// The program file and the libraries.
    mapped,
};

fn nowNs(io: std.Io) i96 {
    return std.Io.Timestamp.now(io, .awake).nanoseconds;
}

const Search = struct {
    io: std.Io,
    folders: []const []const u8,
    end: i96,
    late: bool = false,
    folder: ?usize = null,
    sign: Sign = .handle,

    /// Nothing that comes can change the answer.
    fn isOver(self: *Search) bool {
        if (self.folder != null and self.sign == .path) return true;
        if (!self.late) self.late = nowNs(self.io) >= self.end;
        return self.late;
    }

    fn found(self: *Search, folder: usize, sign: Sign) void {
        if (self.folder != null and self.sign == .path) return;
        if (self.folder != null and sign == .handle) return;
        self.folder = folder;
        self.sign = sign;
    }

    fn folderOf(self: *const Search, path: []const u8) ?usize {
        for (self.folders, 0..) |folder, i| {
            if (!std.mem.startsWith(u8, path, folder)) continue;
            if (path.len == folder.len or path[folder.len] == '/') return i;
        }
        return null;
    }

    fn seePath(self: *Search, path: []const u8, sign: Sign) void {
        if (self.folderOf(path)) |folder| self.found(folder, sign);
    }

    /// An argument can have the path inside other text, for example `--root=<path>`.
    fn seeArgument(self: *Search, text: []const u8) void {
        for (self.folders, 0..) |folder, i| {
            var from: usize = 0;
            while (std.mem.indexOfPos(u8, text, from, folder)) |start| {
                from = start + folder.len;
                if (from == text.len) return self.found(i, .path);
                switch (text[from]) {
                    // The name of another package that only starts the same.
                    'a'...'z', 'A'...'Z', '0'...'9', '.', '_', '-' => {},
                    else => return self.found(i, .path),
                }
            }
        }
    }
};

/// Looks for the signs of `pid` until one of them is enough. What the system does not show is not there.
fn scan(a: Allocator, pid: i32, part: Part, search: *Search) Allocator.Error!void {
    if (is_macos) {
        if (part == .mapped) {
            var address: u64 = 0;
            while (!search.isOver()) {
                const region = darwin.ask(darwin.Region, pid, .region, address) orelse return;
                search.seePath(std.mem.sliceTo(&region.node.path, 0), .path);
                const next = region.address +| region.size;
                if (next <= address) return;
                address = next;
            }
            return;
        }
        {
            const bytes = try a.alloc(u8, darwin.ARG_MAX);
            defer a.free(bytes);
            var mib = [_]c_int{ darwin.CTL_KERN, darwin.KERN_PROCARGS2, pid };
            var len = bytes.len;
            if (darwin.sysctl(&mib, mib.len, bytes.ptr, &len, null, 0) == 0 and len > 4) {
                var left: u32 = std.mem.readInt(u32, bytes[0..4], builtin.cpu.arch.endian());
                var texts = std.mem.splitScalar(u8, bytes[4..len], 0);
                search.seePath(texts.first(), .path);
                // Zeros fill the space up to the first argument. The environment comes after the last one.
                while (left > 0) {
                    const text = texts.next() orelse break;
                    if (text.len == 0) continue;
                    search.seeArgument(text);
                    left -= 1;
                }
            }
        }
        if (darwin.ask(darwin.Folders, pid, .folders, 0)) |folders| {
            search.seePath(std.mem.sliceTo(&folders.current.path, 0), .handle);
        }
        const size = darwin.proc_pidinfo(pid, @backingInt(darwin.Flavor.handles), 0, null, 0);
        if (size > 0) {
            const handles = try a.alloc(darwin.Handle, @as(usize, @intCast(size)) / @sizeOf(darwin.Handle));
            defer a.free(handles);
            const got = darwin.proc_pidinfo(pid, @backingInt(darwin.Flavor.handles), 0, handles.ptr, @intCast(handles.len * @sizeOf(darwin.Handle)));
            const n: usize = if (got > 0) @as(usize, @intCast(got)) / @sizeOf(darwin.Handle) else 0;
            for (handles[0..n]) |handle| {
                if (handle.type != darwin.Handle.FILE) continue;
                if (search.isOver()) return;
                var file: darwin.OpenFile = undefined;
                if (darwin.proc_pidfdinfo(pid, handle.fd, darwin.OpenFile.FLAVOR, &file, @sizeOf(darwin.OpenFile)) != @sizeOf(darwin.OpenFile)) continue;
                if (file.node.type == darwin.Node.DIRECTORY) search.seePath(std.mem.sliceTo(&file.node.path, 0), .handle);
            }
        }
        return;
    }

    if (search.isOver()) return;
    const is_maps = part == .mapped;
    var buf: [64]u8 = undefined;
    const text = fsopen.readAlloc(a, fsopen.CWD, procPath(&buf, pid, if (is_maps) "maps" else "cmdline"), .{ .source = .typed, .max_bytes = 64 * 1024 * 1024 }) catch |err| {
        if (err == error.OutOfMemory) return error.OutOfMemory;
        return;
    };
    defer a.free(text);
    var texts = std.mem.splitScalar(u8, text, if (is_maps) '\n' else 0);
    while (texts.next()) |one| {
        if (!is_maps) search.seeArgument(one) else if (std.mem.indexOfScalar(u8, one, '/')) |start| search.seePath(one[start..], .path);
    }
    if (!is_maps and !search.isOver()) seeOpenFolders(pid, search) catch {};
}

/// Linux: the folder that `pid` works in, and those that it holds open.
fn seeOpenFolders(pid: i32, search: *Search) fsopen.Error!void {
    var small: [3 * std.fs.max_path_bytes]u8 = undefined;
    var fba: std.heap.FixedBufferAllocator = .init(&small);
    var buf: [64]u8 = undefined;
    search.seePath(try fsopen.readLinkAt(fba.allocator(), fsopen.CWD, procPath(&buf, pid, "cwd")), .handle);
    fba.reset();
    var handles = try fsopen.openDir(fba.allocator(), fsopen.CWD, procPath(&buf, pid, "fd"), .{ .source = .typed, .max_bytes = 0 });
    defer handles.close();
    var it = try fsopen.iterate(fba.allocator(), handles.fd);
    defer it.deinit();
    while (!search.isOver()) {
        const entry = try nextOf(&it) orelse return;
        fba.reset();
        const path = fsopen.readLinkAt(fba.allocator(), handles.fd, entry.name) catch continue;
        // Only a file of a package is asked for its kind: one on a dead network disk would never answer.
        if (search.folderOf(path) == null) continue;
        const target = fsopen.statFollow(fba.allocator(), handles.fd, entry.name) catch continue;
        if (target.kind == .directory) search.seePath(path, .handle);
    }
}

const ProcessInfo = struct {
    uid: u32 = 0,
    parent: i32 = 0,
    started: u64 = 0,
    name_buf: [64]u8 = @splat(0),

    fn name(self: *const ProcessInfo) []const u8 {
        return std.mem.sliceTo(&self.name_buf, 0);
    }

    fn of(pid: i32) ?ProcessInfo {
        if (!is_macos) return readProc(pid) catch null;
        const got = darwin.ask(darwin.Process, pid, .process, 0) orelse return null;
        var info: ProcessInfo = .{
            .uid = got.uid,
            .parent = @intCast(got.parent),
            .started = got.start_s * std.time.us_per_s + got.start_us,
        };
        const long = std.mem.sliceTo(&got.name, 0);
        const text = if (long.len > 0) long else std.mem.sliceTo(&got.short_name, 0);
        @memcpy(info.name_buf[0..text.len], text);
        return info;
    }

    fn readProc(pid: i32) (fsopen.Error || std.fmt.ParseIntError)!?ProcessInfo {
        var info: ProcessInfo = .{};
        var small: [8 * 1024]u8 = undefined;
        var fba: std.heap.FixedBufferAllocator = .init(&small);
        var buf: [64]u8 = undefined;
        // The folder itself: of a protected program, the files in it belong to root.
        info.uid = (try fsopen.statFollow(fba.allocator(), fsopen.CWD, procPath(&buf, pid, ""))).uid;
        const text = try fsopen.readAlloc(fba.allocator(), fsopen.CWD, procPath(&buf, pid, "stat"), .{ .source = .typed, .max_bytes = 2048 });
        // `<pid> (<name>) <state> <parent> ...`. The name can hold every character.
        const open = std.mem.indexOfScalar(u8, text, '(') orelse return null;
        const close = std.mem.lastIndexOfScalar(u8, text, ')') orelse return null;
        if (close < open) return null;
        const short = text[open + 1 .. close];
        const len = @min(short.len, info.name_buf.len);
        @memcpy(info.name_buf[0..len], short[0..len]);
        var fields = std.mem.tokenizeScalar(u8, text[close + 1 ..], ' ');
        var i: usize = 3;
        while (fields.next()) |field| : (i += 1) switch (i) {
            4 => info.parent = try std.fmt.parseInt(i32, field, 10),
            22 => {
                info.started = try std.fmt.parseInt(u64, field, 10);
                return info;
            },
            else => {},
        };
        return null;
    }
};

/// From `libproc.h`, `sys/proc_info.h` and `sys/sysctl.h`.
const darwin = struct {
    extern "c" fn proc_listallpids(buffer: ?*anyopaque, size: c_int) c_int;
    extern "c" fn proc_pidinfo(pid: c_int, flavor: c_int, arg: u64, buffer: ?*anyopaque, size: c_int) c_int;
    extern "c" fn proc_pidfdinfo(pid: c_int, fd: c_int, flavor: c_int, buffer: ?*anyopaque, size: c_int) c_int;
    extern "c" fn sysctl(name: [*]c_int, name_len: c_uint, old: ?*anyopaque, old_len: ?*usize, new: ?*anyopaque, new_len: usize) c_int;

    const CTL_KERN = 1;
    const KERN_PROCARGS2 = 49;
    const ARG_MAX = 1024 * 1024;

    const Flavor = enum(c_int) {
        handles = 1,
        process = 3,
        folders = 9,
        /// `PROC_PIDREGIONPATHINFO2`: the next region that has a file. It is in the source of XNU, not in the
        /// public header. The public flavor 8 gives every region: 7 s for 958 programs, against 0.3 s.
        /// `look` asks it only about qpk itself, so it does not see if a macOS refuses it for other programs.
        region = 22,
    };

    fn ask(comptime T: type, pid: i32, flavor: Flavor, arg: u64) ?T {
        var out: T = undefined;
        return if (proc_pidinfo(pid, @backingInt(flavor), arg, &out, @sizeOf(T)) == @sizeOf(T)) out else null;
    }

    /// `struct proc_bsdinfo`
    const Process = extern struct {
        unused_1: [4]u32,
        parent: u32,
        uid: u32,
        unused_2: [6]u32,
        short_name: [16]u8,
        name: [32]u8,
        unused_3: [6]u32,
        start_s: u64,
        start_us: u64,
    };

    /// `struct vnode_info_path`
    const Node = extern struct {
        const DIRECTORY = 2;
        stat: [17]u64,
        type: c_int,
        unused: [3]c_int,
        path: [1024]u8,
    };

    /// `struct proc_regionwithpathinfo`
    const Region = extern struct {
        unused: [10]u64,
        address: u64,
        size: u64,
        node: Node,
    };

    /// `struct proc_vnodepathinfo`
    const Folders = extern struct { current: Node, root: Node };

    /// `struct proc_fdinfo`
    const Handle = extern struct {
        const FILE = 1;
        fd: i32,
        type: u32,
    };

    /// `struct vnode_fdinfowithpath`
    const OpenFile = extern struct {
        const FLAVOR = 2;
        unused: [3]u64,
        node: Node,
    };

    comptime {
        std.debug.assert(@sizeOf(Process) == 136);
        std.debug.assert(@sizeOf(Node) == 1176);
        std.debug.assert(@sizeOf(Region) == 1272);
        std.debug.assert(@sizeOf(OpenFile) == 1200);
    }
};

test "Search: a path inside the folder, not one that only starts the same" {
    const folders = [_][]const u8{ "/p/libs/a", "/p/libs/b" };
    for ([_]struct { text: []const u8, folder: ?usize }{
        .{ .text = "/p/libs/a", .folder = 0 },
        .{ .text = "/p/libs/b/bin/x", .folder = 1 },
        .{ .text = "--root=/p/libs/b", .folder = 1 },
        .{ .text = "cd /p/libs/a && ./x", .folder = 0 },
        .{ .text = "/p/libs/a-b/x:/p/libs/b", .folder = 1 },
        .{ .text = "/p/libs/a__qpk_00/x", .folder = null },
        .{ .text = "/p/libs", .folder = null },
    }) |case| {
        errdefer std.debug.print("{s}\n", .{case.text});
        var search: Search = .{ .io = std.testing.io, .folders = &folders, .end = std.math.maxInt(i96) };
        search.seeArgument(case.text);
        try std.testing.expectEqual(case.folder, search.folder);
        if (case.text[0] != '/' or std.mem.indexOfScalar(u8, case.text, ':') != null) continue;
        search.folder = null;
        search.seePath(case.text, .handle);
        try std.testing.expectEqual(case.folder, search.folder);
        // The path says more than the handle.
        search.found(1, .path);
        search.found(0, .handle);
        try std.testing.expectEqual(@as(?usize, 1), search.folder);
        try std.testing.expectEqual(Sign.path, search.sign);
    }
}

test "error-path: others, look, scan" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.createDirPath(io, "mapped");
    try tmp.dir.createDirPath(io, "open");
    try tmp.dir.createDirPath(io, "named");
    try tmp.dir.writeFile(io, .{ .sub_path = "mapped/file", .data = "a library" });
    const top = try tmp.dir.realPathFileAlloc(io, ".", gpa);
    defer gpa.free(top);
    var folders: [3][]u8 = undefined;
    var made: usize = 0;
    defer for (folders[0..made]) |f| gpa.free(f);
    for ([_][]const u8{ "mapped", "open", "named" }) |name| {
        folders[made] = try std.fmt.allocPrint(gpa, "{s}/{s}", .{ top, name });
        made += 1;
    }

    // This process is not in `others`, but `scan` can look at it.
    const own: i32 = @intCast(std.c.getpid());
    const file = try std.fmt.allocPrint(gpa, "{s}/file", .{folders[0]});
    defer gpa.free(file);
    var mapped = try fsopen.mapReadOnly(gpa, fsopen.CWD, file, .{ .source = .typed, .max_bytes = 64 });
    defer mapped.close();
    var open = try fsopen.openDir(gpa, fsopen.CWD, folders[1], .{ .source = .typed, .max_bytes = 0 });
    defer open.close();

    // The secret stands for what must not get out.
    var child = try std.process.spawn(io, .{
        .argv = &.{ "/bin/sh", "-c", "read line", "secret", folders[2] },
        .stdin = .pipe,
        .stdout = .ignore,
        .stderr = .ignore,
    });
    var ended = false;
    defer if (!ended) child.kill(io);
    const pid: i32 = @intCast(child.id.?);

    const runs = try @import("qsgate").run(struct {
        fn body(a: Allocator, h: std.Io, me: i32, shell: i32, dirs: []const []const u8) !void {
            for ([_]Sign{ .path, .handle }, 0..) |want, i| {
                var search: Search = .{ .io = h, .folders = dirs[i .. i + 1], .end = std.math.maxInt(i96) };
                for (std.enums.values(Part)) |part| try scan(a, me, part, &search);
                try std.testing.expectEqual(@as(?usize, 0), search.folder);
                try std.testing.expectEqual(want, search.sign);
            }

            const all = try others(a);
            defer a.free(all);
            try std.testing.expect(std.mem.indexOfScalar(i32, all, shell) != null);
            try std.testing.expect(std.mem.indexOfScalar(i32, all, me) == null);

            const got = try look(a, h, &.{shell}, dirs, 60_000);
            defer {
                for (got.programs) |p| a.free(p.name);
                a.free(got.programs);
            }
            try std.testing.expect(got.complete);
            try std.testing.expectEqual(@as(usize, 1), got.programs.len);
            try std.testing.expectEqual(@as(usize, 2), got.programs[0].folder);
            try std.testing.expectEqual(Sign.path, got.programs[0].sign);
            try std.testing.expect(std.mem.indexOf(u8, got.programs[0].name, "secret") == null);
            try std.testing.expect(got.programs[0].stillRuns());
        }
    }.body, .{ io, own, pid, @as([]const []const u8, &folders) });
    try std.testing.expect(runs >= 2);

    const late = try look(gpa, io, &.{pid}, &.{"/nowhere"}, 0);
    defer gpa.free(late.programs);
    try std.testing.expect(!late.complete);

    const started = (ProcessInfo.of(pid) orelse return error.TestUnexpectedResult).started;
    const program: Program = .{ .pid = pid, .started = started, .name = "sh", .folder = 0, .sign = .path };
    const reused: Program = .{ .pid = pid, .started = started + 1, .name = "sh", .folder = 0, .sign = .path };
    try std.testing.expect(!reused.stillRuns());
    child.kill(io);
    ended = true;
    try std.testing.expect(!program.stillRuns());
}

test "look: the time for all programs of this user" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    const all = try others(gpa);
    defer gpa.free(all);
    const got = try look(gpa, io, all, &.{"/nowhere"}, 60_000);
    defer gpa.free(got.programs);
    try std.testing.expect(got.complete);
    try std.testing.expectEqual(@as(usize, 0), got.programs.len);
    for (std.enums.values(Part)) |part| {
        const start = nowNs(io);
        for (all) |pid| {
            var search: Search = .{ .io = io, .folders = &.{"/nowhere"}, .end = std.math.maxInt(i96) };
            try scan(gpa, pid, part, &search);
        }
        const ms: i64 = @intCast(@divTrunc(nowNs(io) - start, std.time.ns_per_ms));
        std.debug.print("running.look: {t} part of {d} programs in {d} ms\n", .{ part, all.len, ms });
    }
}
