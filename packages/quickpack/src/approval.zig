//! Build permits are local to this user (`$QUICKPACK_HOME/approvals/<sha256>`), keyed on the
//! exact build inputs (version/source/prepared/identity/command/target/patches/overlay/PATH).
//! Never accept permits from a downloaded lockfile, manifest or package.
const std = @import("std");
const fsopen = @import("fsopen");
const quickterm = @import("quickterm");
const Sha = std.crypto.hash.sha2.Sha256;
const Allocator = std.mem.Allocator;
const manifest = @import("manifest.zig");
const home_env_mod = @import("home_env.zig");
const tools = @import("tools.zig");
const zig_preflight = @import("zig_preflight.zig");

pub const Request = struct {
    name: []const u8,
    include_transitive: bool = false,
    digest: ?[64]u8 = null,
    digests: std.ArrayListUnmanaged([64]u8) = .empty,

    pub fn deinit(self: *Request, a: Allocator) void {
        self.digests.deinit(a);
    }

    pub fn record(self: *Request, a: Allocator, token: [64]u8) Allocator.Error!void {
        if (!self.include_transitive) {
            self.digest = token;
            return;
        }
        if (self.digest == null) self.digest = token;
        for (self.digests.items) |existing| {
            if (std.mem.eql(u8, &existing, &token)) return;
        }
        try self.digests.append(a, token);
    }

    /// Forgets the builds of a pass that is started again.
    pub fn clear(self: *Request) void {
        self.digest = null;
        self.digests.clearRetainingCapacity();
    }

    pub fn recordedSlice(self: *const Request) []const [64]u8 {
        if (self.digests.items.len > 0) return self.digests.items;
        if (self.digest) |*d| return @as(*const [1][64]u8, d)[0..];
        return &.{};
    }
};

const field = manifest.hashField;

/// What this machine gives a build besides PATH: the compilers and the settings of the user's shell.
/// The build key covers it and the receipt keeps it. It never holds the value of a git setting, only a
/// hash of the value without its credentials.
pub const Machine = struct {
    /// Sorted by name.
    values: std.StringArrayHashMapUnmanaged([]u8) = .empty,

    pub const XCODE = "Xcode";
    pub const ZIG = "Zig";

    pub fn of(a: Allocator, user: *const tools.BuildShell, chain: *const zig_preflight.Toolchain) Allocator.Error!Machine {
        var out: Machine = .{};
        errdefer out.deinit(a);
        if (chain.zig_sha256) |sha| try out.putFmt(a, ZIG, "sha256 {s}", .{&sha});
        if (chain.xcode) |x| try out.putFmt(a, XCODE, "{s} {s}", .{ x.version, x.dir });
        for (tools.BuildShell.VARS, user.vars) |name, value| {
            // With an Xcode, its folder already stands for DEVELOPER_DIR.
            if (chain.xcode != null and std.mem.eql(u8, name, "DEVELOPER_DIR")) continue;
            if (value) |v| try out.putFmt(a, name, "{s}", .{v});
        }
        for (user.git.items) |setting| {
            const clean = try tools.cleanGitSettingAlloc(a, setting);
            defer clean.deinit(a);
            const name = try std.fmt.allocPrint(a, "git {s}", .{clean.name});
            defer a.free(name);
            // A setting can occur more than once, and then the order counts.
            var hash = Sha.init(.{});
            field(&hash, out.values.get(name) orelse "");
            field(&hash, clean.value orelse "");
            var raw: [32]u8 = undefined;
            hash.final(&raw);
            try out.putFmt(a, name, "{s}", .{&std.fmt.bytesToHex(raw, .lower)});
        }
        out.sort();
        return out;
    }

    pub fn deinit(self: *Machine, a: Allocator) void {
        for (self.values.keys(), self.values.values()) |name, value| {
            a.free(name);
            a.free(value);
        }
        self.values.deinit(a);
    }

    pub fn clone(self: *const Machine, a: Allocator) Allocator.Error!Machine {
        var out: Machine = .{};
        errdefer out.deinit(a);
        for (self.values.keys(), self.values.values()) |name, value| try out.putFmt(a, name, "{s}", .{value});
        return out;
    }

    pub fn putFmt(self: *Machine, a: Allocator, name: []const u8, comptime fmt: []const u8, args: anytype) Allocator.Error!void {
        const value = try std.fmt.allocPrint(a, fmt, args);
        errdefer a.free(value);
        if (self.values.getPtr(name)) |old| {
            a.free(old.*);
            old.* = value;
            return;
        }
        const own_name = try a.dupe(u8, name);
        errdefer a.free(own_name);
        try self.values.put(a, own_name, value);
    }

    fn sort(self: *Machine) void {
        const Order = struct {
            names: []const []const u8,
            pub fn lessThan(ctx: @This(), x: usize, y: usize) bool {
                return std.mem.lessThan(u8, ctx.names[x], ctx.names[y]);
            }
        };
        self.values.sort(Order{ .names = self.values.keys() });
    }

    pub const Change = struct { name: []const u8, old: ?[]const u8, new: ?[]const u8 };

    /// The first value that is not as recorded, or null. A compiler that is gone is no change: the files that
    /// it made stay as they are.
    pub fn changeSince(self: *const Machine, recorded: *const Machine) ?Change {
        const xcode_is_gone = self.lacksXcodeOf(recorded);
        for (self.values.keys(), self.values.values()) |name, new| {
            // DEVELOPER_DIR can still name the folder of the Xcode that is gone.
            if (xcode_is_gone and std.mem.eql(u8, name, "DEVELOPER_DIR")) continue;
            const old = recorded.values.get(name);
            if (old == null or !std.mem.eql(u8, old.?, new)) return .{ .name = name, .old = old, .new = new };
        }
        for (recorded.values.keys(), recorded.values.values()) |name, old| {
            if (std.mem.eql(u8, name, XCODE) or std.mem.eql(u8, name, ZIG)) continue;
            if (!self.values.contains(name)) return .{ .name = name, .old = old, .new = null };
        }
        return null;
    }

    pub fn lacksXcodeOf(self: *const Machine, recorded: *const Machine) bool {
        return recorded.values.contains(XCODE) and !self.values.contains(XCODE);
    }

    /// What goes into the key of a package. `recorded` is what its installed build had: without a change it
    /// counts, so a build is found again after its compiler is gone. Every other key says what is here now.
    pub fn forPackage(self: *const Machine, a: Allocator, recorded: ?*const Machine) Allocator.Error!Machine {
        if (recorded) |old| if (self.changeSince(old) == null) return old.clone(a);
        return self.clone(a);
    }

    fn hashInto(self: *const Machine, hash: *Sha) void {
        for (self.values.keys(), self.values.values()) |name, value| {
            field(hash, name);
            field(hash, value);
        }
    }
};

pub fn digest(
    build_path: []const u8,
    name: []const u8,
    command: []const u8,
    source: []const u8,
    prepared: []const u8,
    identity: []const u8,
    endpoint: []const u8,
    section_key: []const u8,
    overlay: anytype,
    patches: anytype,
) [64]u8 {
    return digestCommand(
        build_path,
        name,
        .{ .shell = command },
        source,
        prepared,
        identity,
        endpoint,
        section_key,
        overlay,
        patches,
        &.{},
    );
}

pub fn digestCommand(
    build_path: []const u8,
    name: []const u8,
    command: manifest.BuildCommandView,
    source: []const u8,
    prepared: []const u8,
    identity: []const u8,
    endpoint: []const u8,
    section_key: []const u8,
    overlay: anytype,
    patches: anytype,
    machine: *const Machine,
) [64]u8 {
    var hash = Sha.init(.{});
    field(&hash, "qpk-build-v5");
    field(&hash, build_path);
    field(&hash, name);
    command.hashApprovalSlot(&hash);
    for ([_][]const u8{ source, prepared, identity, endpoint, section_key }) |v| field(&hash, v);
    for (patches) |patch| {
        field(&hash, patch.path);
        field(&hash, patch.sha256);
    }
    hashOverlayEnv(&hash, overlay);
    field(&hash, "machine");
    machine.hashInto(&hash);
    var raw: [32]u8 = undefined;
    hash.final(&raw);
    return std.fmt.bytesToHex(raw, .lower);
}

/// Hashes the variables of the adapter sorted by name, so that their order in the file does not count.
fn hashOverlayEnv(hash: *Sha, overlay: anytype) void {
    const ov = overlay orelse return;
    var last: ?[]const u8 = null;
    for (0..ov.env.count()) |_| {
        var next: ?[]const u8 = null;
        for (ov.env.keys()) |name| {
            if (last) |l| if (!std.mem.lessThan(u8, l, name)) continue;
            if (next) |n| if (!std.mem.lessThan(u8, name, n)) continue;
            next = name;
        }
        const name = next orelse return;
        field(hash, name);
        field(hash, ov.env.get(name).?);
        last = name;
    }
}

/// The build inputs that neither the prepared files nor the machine give: the command and the
/// variables of the adapter. The receipt keeps this digest, so that `qpk verify` finds files that an
/// older command made. `PATH` is not in it: another `PATH` does not make installed files wrong. What the
/// machine gives is in `Machine`, for the same reason.
pub const Inputs = struct {
    sorted: [64]u8,
    /// With the variables in the order of the file. A receipt without a machine part holds this one.
    in_file_order: [64]u8,

    /// The digest that a receipt entry holds: only an entry with a machine part has the sorted one.
    pub fn forEntry(self: *const Inputs, has_machine: bool) *const [64]u8 {
        return if (has_machine) &self.sorted else &self.in_file_order;
    }
};

pub fn inputsDigest(command: manifest.BuildCommandView, overlay: anytype) Inputs {
    var hash = Sha.init(.{});
    field(&hash, "qpk-build-inputs-v1");
    command.hashApprovalSlot(&hash);
    var by_file = hash;
    hashOverlayEnv(&hash, overlay);
    if (overlay) |ov| for (ov.env.keys(), ov.env.values()) |name, value| {
        field(&by_file, name);
        field(&by_file, value);
    };
    var raw: [2][32]u8 = undefined;
    hash.final(&raw[0]);
    by_file.final(&raw[1]);
    return .{ .sorted = std.fmt.bytesToHex(raw[0], .lower), .in_file_order = std.fmt.bytesToHex(raw[1], .lower) };
}

pub fn check(a: Allocator, io: std.Io, home_env: home_env_mod.HomeEnv, token: [64]u8, grant: bool) !void {
    _ = io;
    const home = try home_env_mod.quickpackHome(a, home_env);
    defer a.free(home);
    if (!std.fs.path.isAbsolute(home)) return error.InvalidHome;
    const dir = try std.fmt.allocPrint(a, "{s}/approvals", .{home});
    defer a.free(dir);
    var dir_h = if (grant)
        try fsopen.makeDirBeneath(a, fsopen.CWD, dir, .{ .source = .typed, .max_bytes = 0 })
    else
        try fsopen.openDir(a, fsopen.CWD, dir, .{ .source = .typed, .max_bytes = 0 });
    defer dir_h.close();
    if (grant) {
        const already_valid = blk: {
            const existing = fsopen.readOptional(a, dir_h.fd, &token, .{ .source = .project, .max_bytes = 65 }) catch |err| switch (err) {
                fsopen.Error.TooLarge => break :blk false,
                else => return err,
            };
            if (existing) |bytes| {
                defer a.free(bytes);
                break :blk std.mem.eql(u8, bytes, &token);
            }
            break :blk false;
        };
        if (!already_valid) {
            try fsopen.replaceFile(a, dir_h.fd, &token, &token, .{ .source = .project, .max_bytes = 0 });
        }
    }
    const got = try fsopen.readAlloc(a, dir_h.fd, &token, .{ .source = .project, .max_bytes = 65 });
    defer a.free(got);
    if (!std.mem.eql(u8, got, &token)) return error.InvalidPermit;
}

pub const PromptInfo = struct {
    name: []const u8,
    section_key: []const u8,
    source_digest: []const u8,
    command: manifest.BuildCommandView,
    /// The variables that the adapter sets for the build. The permit covers them.
    env: ?*const std.StringArrayHashMapUnmanaged([]u8) = null,
};

fn writeEnv(w: *std.Io.Writer, env_opt: ?*const std.StringArrayHashMapUnmanaged([]u8)) !void {
    const env = env_opt orelse return;
    var it = env.iterator();
    while (it.next()) |kv| try w.print("\n  env:     {f}={f}", .{ onScreen(kv.key_ptr.*), onScreen(kv.value_ptr.*) });
}

fn onScreen(text: []const u8) manifest.ScreenText {
    return .{ .text = text };
}

/// What `qpk approve` prints for a build that it approves: the command, the permit, and each
/// variable that the permit covers.
pub fn describeAlloc(a: Allocator, info: PromptInfo, token: *const [64]u8) Allocator.Error![]u8 {
    var aw: std.Io.Writer.Allocating = .init(a);
    defer aw.deinit();
    writeDescription(&aw.writer, info, token) catch return error.OutOfMemory;
    return aw.toOwnedSlice();
}

fn writeDescription(w: *std.Io.Writer, info: PromptInfo, token: *const [64]u8) !void {
    try w.print("qpk: {f} build {f} ({s})", .{ onScreen(info.name), info.command, token });
    try writeEnv(w, info.env);
    try w.writeByte('\n');
}

fn permitState(a: Allocator, home_env: home_env_mod.HomeEnv, token: *const [64]u8) !enum { valid, damaged, missing } {
    const home = try home_env_mod.quickpackHome(a, home_env);
    defer a.free(home);
    if (!std.fs.path.isAbsolute(home)) return error.InvalidHome;
    const path = try std.fmt.allocPrint(a, "{s}/approvals/{s}", .{ home, token });
    defer a.free(path);
    const got = try fsopen.readOptional(a, fsopen.CWD, path, .{ .source = .typed, .max_bytes = 65 }) orelse return .missing;
    defer a.free(got);
    return if (std.mem.eql(u8, got, token)) .valid else .damaged;
}

/// Verifies a valid permit exists for `token`, or (when `prompt_info` is non-null on an
/// interactive TTY) prompts once and persists the permit on approval. Fails closed with
/// `error.BuildApprovalRequired` on non-TTY, decline, or missing permit.
pub fn ensureApproved(
    a: Allocator,
    io: std.Io,
    home_env: home_env_mod.HomeEnv,
    token: [64]u8,
    prompt_info: ?PromptInfo,
) !void {
    switch (try permitState(a, home_env, &token)) {
        .valid => return,
        .damaged => return error.InvalidPermit,
        .missing => {},
    }
    if (prompt_info) |info| {
        if (try promptBuildOnTty(io, info, &token)) {
            try check(a, io, home_env, token, true);
            return;
        }
    }
    return error.BuildApprovalRequired;
}

/// Returns true only for trimmed case-insensitive "y" or "yes". Everything else
/// (including empty Enter, "n", "no", or arbitrary text) fails closed as false.
pub fn parseYesNoAnswer(line: []const u8) bool {
    const trimmed = std.mem.trim(u8, line, " \t\r\n");
    return std.ascii.eqlIgnoreCase(trimmed, "y") or std.ascii.eqlIgnoreCase(trimmed, "yes");
}

/// Prompts once on an interactive TTY for a first-time build permit.
/// Non-TTY callers always fail closed (`false`) without touching `reader`.
pub fn promptBuildApproval(
    reader: ?*std.Io.Reader,
    writer: ?*std.Io.Writer,
    is_tty: bool,
    info: PromptInfo,
    token: *const [64]u8,
) !bool {
    if (!is_tty) return false;
    const r = reader orelse return false;
    const w = writer orelse return false;
    const src_short = info.source_digest[0..@min(info.source_digest.len, 16)];
    const tok_short = token[0..16];
    try w.print("qpk: first-time build for '{f}' (target {f})\n  source:  {f}\n  command: {f}", .{
        onScreen(info.name), onScreen(info.section_key), onScreen(src_short), info.command,
    });
    try writeEnv(w, info.env);
    try w.print("\n  permit:  {f}\nApprove and run this build? [y/N] ", .{onScreen(tok_short)});
    try w.flush();

    const raw_line = (try r.takeDelimiter('\n')) orelse return false;
    return parseYesNoAnswer(raw_line);
}

/// Interactive TTY wrapper requiring both stdin and stderr to be TTYs (via `quickterm`).
pub fn promptBuildOnTty(
    io: std.Io,
    info: PromptInfo,
    token: *const [64]u8,
) !bool {
    if (!quickterm.stdinIsTty() or !quickterm.isTty(std.Io.File.stderr().handle)) return false;
    var in_buf: [256]u8 = undefined;
    var out_buf: [1024]u8 = undefined;
    var stdin_r = std.Io.File.stdin().reader(io, &in_buf);
    var stderr_w = std.Io.File.stderr().writerStreaming(io, &out_buf);
    return promptBuildApproval(&stdin_r.interface, &stderr_w.interface, true, info, token);
}

/// One build of a tree, kept for the question about the whole tree.
pub const Build = struct {
    token: [64]u8,
    name: []u8,
    /// The package, its source and its command with the variables, safe to print.
    text: []u8,

    pub fn of(a: Allocator, info: PromptInfo, token: *const [64]u8) Allocator.Error!Build {
        const name = try a.dupe(u8, info.name);
        errdefer a.free(name);
        var aw: std.Io.Writer.Allocating = .init(a);
        defer aw.deinit();
        writeBuild(&aw.writer, info, token) catch return error.OutOfMemory;
        return .{ .token = token.*, .name = name, .text = try aw.toOwnedSlice() };
    }

    pub fn deinit(self: Build, a: Allocator) void {
        a.free(self.name);
        a.free(self.text);
    }

    fn writeBuild(w: *std.Io.Writer, info: PromptInfo, token: *const [64]u8) !void {
        try w.print("qpk: first-time build for '{f}' (target {f})\n  source:  {f}\n  command: {f}", .{
            onScreen(info.name), onScreen(info.section_key), onScreen(info.source_digest[0..@min(info.source_digest.len, 16)]), info.command,
        });
        try writeEnv(w, info.env);
        try w.print("\n  permit:  {s}\n", .{token[0..16]});
    }
};

/// Asks one question for all of `builds` that have no permit, and saves their permits after a yes.
/// Without a yes, or when `may_ask` is false or there is no terminal, it saves none and names them all.
pub fn ensureAllApproved(a: Allocator, io: std.Io, home_env: home_env_mod.HomeEnv, builds: []const Build, may_ask: bool) !void {
    var missing: std.ArrayListUnmanaged(Build) = .empty;
    defer missing.deinit(a);
    for (builds) |build| {
        // A yes replaces a damaged permit.
        if (try permitState(a, home_env, &build.token) != .valid) try missing.append(a, build);
    }
    if (missing.items.len == 0) return;
    if (may_ask and quickterm.stdinIsTty() and quickterm.isTty(std.Io.File.stderr().handle)) {
        var in_buf: [256]u8 = undefined;
        var out_buf: [1024]u8 = undefined;
        var stdin_r = std.Io.File.stdin().reader(io, &in_buf);
        var stderr_w = std.Io.File.stderr().writerStreaming(io, &out_buf);
        if (try askForBuilds(&stdin_r.interface, &stderr_w.interface, missing.items)) {
            for (missing.items) |build| try check(a, io, home_env, build.token, true);
            return;
        }
    } else for (missing.items) |build| std.debug.print("{s}", .{build.text});
    for (missing.items) |build| std.debug.print("qpk: unapproved build for {f}\n", .{onScreen(build.name)});
    return error.BuildApprovalRequired;
}

fn askForBuilds(r: *std.Io.Reader, w: *std.Io.Writer, builds: []const Build) !bool {
    for (builds) |build| try w.writeAll(build.text);
    if (builds.len == 1)
        try w.writeAll("Approve and run this build? [y/N] ")
    else
        try w.print("Approve and run these {d} builds? [y/N] ", .{builds.len});
    try w.flush();
    return parseYesNoAnswer((try r.takeDelimiter('\n')) orelse return false);
}

test "approval: askForBuilds lists every build and asks once" {
    const a = std.testing.allocator;
    const commands = [_][]const u8{ "make lib", "make app #\r\x1b[2K" };
    var builds: [2]Build = undefined;
    var made: usize = 0;
    defer for (builds[0..made]) |build| build.deinit(a);
    for ([_][]const u8{ "lib", "app" }, commands, &builds) |name, command, *build| {
        build.* = try Build.of(a, .{ .name = name, .section_key = "cpu/linux/x86_64", .source_digest = "abc1234567890def99", .command = .{ .shell = command } }, &@as([64]u8, @splat(name[0])));
        made += 1;
    }
    const lib = "qpk: first-time build for 'lib' (target cpu/linux/x86_64)\n  source:  abc1234567890def\n  command: make lib\n  permit:  llllllllllllllll\n";
    const app = "qpk: first-time build for 'app' (target cpu/linux/x86_64)\n  source:  abc1234567890def\n  command: make app #\\r\\x1b[2K\n  permit:  aaaaaaaaaaaaaaaa\n";
    for ([_]struct { []const u8, usize, bool, []const u8 }{
        .{ "y\n", 2, true, lib ++ app ++ "Approve and run these 2 builds? [y/N] " },
        .{ "y\n", 1, true, lib ++ "Approve and run this build? [y/N] " },
        .{ "\n", 2, false, lib ++ app ++ "Approve and run these 2 builds? [y/N] " },
        .{ "", 2, false, lib ++ app ++ "Approve and run these 2 builds? [y/N] " },
    }) |case| {
        const answer, const count, const yes, const screen = case;
        var r = std.Io.Reader.fixed(answer);
        var buf: [1024]u8 = undefined;
        var w = std.Io.Writer.fixed(&buf);
        try std.testing.expectEqual(yes, try askForBuilds(&r, &w, builds[0..count]));
        try std.testing.expectEqualStrings(screen, w.buffered());
    }
}

test "error-path: ensureAllApproved, permitState, Build.of" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const cwd_path = try std.process.currentPathAlloc(io, gpa);
    defer gpa.free(cwd_path);
    const home = try std.fmt.allocPrint(gpa, "{s}/.zig-cache/tmp/{s}/qpk-home", .{ cwd_path, &tmp.sub_path });
    defer gpa.free(home);
    const env: home_env_mod.HomeEnv = .{ .quickpack_home = home };
    const approved: [64]u8 = @splat('1');
    try check(gpa, io, env, approved, true);

    const runs = try @import("qsgate").run(struct {
        fn body(a: Allocator, io_h: std.Io, home_env: home_env_mod.HomeEnv, ok: *const [64]u8) !void {
            const info: PromptInfo = .{ .name = "dep", .section_key = "cpu/linux/x86_64", .source_digest = "abc", .command = .{ .shell = "make" } };
            const one = try Build.of(a, info, ok);
            defer one.deinit(a);
            const other = try Build.of(a, info, &@splat('2'));
            defer other.deinit(a);
            try std.testing.expect(try permitState(a, home_env, ok) == .valid);
            try std.testing.expect(try permitState(a, home_env, &other.token) == .missing);
            try ensureAllApproved(a, io_h, home_env, &.{}, false);
            try ensureAllApproved(a, io_h, home_env, &.{ one, one }, false);
            ensureAllApproved(a, io_h, home_env, &.{ one, other }, false) catch |err| switch (err) {
                error.BuildApprovalRequired => return,
                else => return err,
            };
            return error.BuildWithoutPermit;
        }
    }.body, .{ io, env, &approved });
    try std.testing.expect(runs >= 2);
    try std.testing.expectError(error.BuildApprovalRequired, ensureApproved(gpa, io, env, @splat('2'), null));
}

test "approval: parseYesNoAnswer and promptBuildApproval fail closed on non-TTY or decline" {
    try std.testing.expect(parseYesNoAnswer("y"));
    try std.testing.expect(parseYesNoAnswer("Y\n"));
    try std.testing.expect(parseYesNoAnswer("  yes \r\n"));
    try std.testing.expect(parseYesNoAnswer("YES"));
    try std.testing.expect(!parseYesNoAnswer(""));
    try std.testing.expect(!parseYesNoAnswer("\n"));
    try std.testing.expect(!parseYesNoAnswer("n"));
    try std.testing.expect(!parseYesNoAnswer("no"));
    try std.testing.expect(!parseYesNoAnswer("yeah"));
    try std.testing.expect(!parseYesNoAnswer("y extra"));

    const tok: [64]u8 = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef".*;

    const info: PromptInfo = .{ .name = "quickmetal", .section_key = "metal/macos/arm64", .source_digest = "abc1234567890def", .command = .{ .shell = "zig build quickmetal" } };

    // Non-TTY must always fail closed even if stdin would say "y\n".
    {
        var r = std.Io.Reader.fixed("y\n");
        var out_buf: [512]u8 = undefined;
        var w = std.Io.Writer.fixed(&out_buf);
        try std.testing.expect(!try promptBuildApproval(&r, &w, false, info, &tok));
        try std.testing.expectEqual(@as(usize, 0), w.end);
    }
    // TTY "y\n" approves and prints command/source/permit.
    {
        var r = std.Io.Reader.fixed("y\n");
        var out_buf: [512]u8 = undefined;
        var w = std.Io.Writer.fixed(&out_buf);
        try std.testing.expect(try promptBuildApproval(&r, &w, true, info, &tok));
        const printed = w.buffered();
        try std.testing.expect(std.mem.indexOf(u8, printed, "quickmetal") != null);
        try std.testing.expect(std.mem.indexOf(u8, printed, "zig build quickmetal") != null);
        try std.testing.expect(std.mem.indexOf(u8, printed, "Approve and run this build? [y/N]") != null);
    }
    // TTY empty Enter / "n\n" / EOF decline.
    for ([_][]const u8{ "\n", "n\n", "" }) |inp| {
        var r = std.Io.Reader.fixed(inp);
        var out_buf: [512]u8 = undefined;
        var w = std.Io.Writer.fixed(&out_buf);
        try std.testing.expect(!try promptBuildApproval(&r, &w, true, info, &tok));
    }
    // Control bytes (\r, \b, ESC, C1, Unicode bidi) must be escaped so a manifest cannot spoof the prompt.
    {
        const spoof_cmd = "printf OWNED > pwned; true #\r  command: true\x08\x1b[2K\xc2\x9b\xe2\x80\xae";
        var r = std.Io.Reader.fixed("n\n");
        var out_buf: [1024]u8 = undefined;
        var w = std.Io.Writer.fixed(&out_buf);
        try std.testing.expect(!try promptBuildApproval(&r, &w, true, .{ .name = "evil", .section_key = "cpu/macos/arm64", .source_digest = "abc1234567890def", .command = .{ .shell = spoof_cmd } }, &tok));
        const printed = w.buffered();
        try std.testing.expect(std.mem.indexOfScalar(u8, printed, '\r') == null);
        try std.testing.expect(std.mem.indexOfScalar(u8, printed, 0x08) == null);
        try std.testing.expect(std.mem.indexOfScalar(u8, printed, 0x1b) == null);
        try std.testing.expect(std.mem.indexOf(u8, printed, "printf OWNED > pwned; true #\\r  command: true\\b\\x1b[2K\\xc2\\x9b\\xe2\\x80\\xae") != null);
    }
}

test "error-path: describeAlloc" {
    const qsgate = @import("qsgate");
    const tok: [64]u8 = @splat('a');
    const runs = try qsgate.run(struct {
        fn body(a: Allocator, token: *const [64]u8) !void {
            var env: std.StringArrayHashMapUnmanaged([]u8) = .empty;
            defer env.deinit(a);
            try env.put(a, "MODE", @constCast("fast\r"));
            const info: PromptInfo = .{ .name = "dep", .section_key = "cpu/linux/x86_64", .source_digest = "abc", .command = .{ .shell = "make\x1b" }, .env = &env };
            const text = try describeAlloc(a, info, token);
            defer a.free(text);
            const want = "qpk: dep build make\\x1b (" ++ @as([64]u8, @splat('a')) ++ ")\n  env:     MODE=fast\\r\n";
            try std.testing.expectEqualStrings(want, text);
            var r = std.Io.Reader.fixed("y\n");
            var out_buf: [512]u8 = undefined;
            var w = std.Io.Writer.fixed(&out_buf);
            try std.testing.expect(try promptBuildApproval(&r, &w, true, info, token));
            try std.testing.expect(std.mem.indexOf(u8, w.buffered(), "\n  env:     MODE=fast\\r\n") != null);
        }
    }.body, .{&tok});
    try std.testing.expect(runs >= 2);
}

test "approval: the build key is stable across projects and revokes on any input change" {
    const no_overlay: ?*const @import("adapter.zig").AdapterOverlay = null;
    const no_patches: []const manifest.LockedPatch = &.{};
    const base = digest("/usr/bin:/bin", "quickmetal", "zig build quickmetal", "src1", "prep1", "id1", "metal", "metal/macos/arm64", no_overlay, no_patches);
    const same = digest("/usr/bin:/bin", "quickmetal", "zig build quickmetal", "src1", "prep1", "id1", "metal", "metal/macos/arm64", no_overlay, no_patches);
    try std.testing.expectEqualSlices(u8, &base, &same);

    const diff_path = digest("/opt/bin:/usr/bin", "quickmetal", "zig build quickmetal", "src1", "prep1", "id1", "metal", "metal/macos/arm64", no_overlay, no_patches);
    const diff_name = digest("/usr/bin:/bin", "otherpkg", "zig build quickmetal", "src1", "prep1", "id1", "metal", "metal/macos/arm64", no_overlay, no_patches);
    const diff_cmd = digest("/usr/bin:/bin", "quickmetal", "zig build quickmetal -Dopt=1", "src1", "prep1", "id1", "metal", "metal/macos/arm64", no_overlay, no_patches);
    const diff_src = digest("/usr/bin:/bin", "quickmetal", "zig build quickmetal", "src2", "prep1", "id1", "metal", "metal/macos/arm64", no_overlay, no_patches);
    const diff_prep = digest("/usr/bin:/bin", "quickmetal", "zig build quickmetal", "src1", "prep2", "id1", "metal", "metal/macos/arm64", no_overlay, no_patches);
    const diff_id = digest("/usr/bin:/bin", "quickmetal", "zig build quickmetal", "src1", "prep1", "id2", "metal", "metal/macos/arm64", no_overlay, no_patches);
    const diff_ep = digest("/usr/bin:/bin", "quickmetal", "zig build quickmetal", "src1", "prep1", "id1", "cuda", "metal/macos/arm64", no_overlay, no_patches);
    const diff_sec = digest("/usr/bin:/bin", "quickmetal", "zig build quickmetal", "src1", "prep1", "id1", "metal", "cuda/linux/x86_64", no_overlay, no_patches);
    for ([_][64]u8{ diff_path, diff_name, diff_cmd, diff_src, diff_prep, diff_id, diff_ep, diff_sec }) |other| {
        try std.testing.expect(!std.mem.eql(u8, &base, &other));
    }
}

test "error-path: Machine.of, Machine.putFmt, Machine.forPackage, Machine.clone" {
    const qsgate = @import("qsgate");
    const runs = try qsgate.run(struct {
        const Setting = tools.ExtraEnvPair;

        fn machine(a: Allocator, chain: zig_preflight.Toolchain, git: []const Setting) !Machine {
            var user: tools.BuildShell = .{ .path = "/bin", .vars = @splat(null) };
            defer user.deinit(a);
            try user.git.appendSlice(a, git);
            return Machine.of(a, &user, &chain);
        }

        fn expectChange(a: Allocator, now: *const Machine, chain: zig_preflight.Toolchain, git: []const Setting, want: ?[]const u8) !void {
            var other = try machine(a, chain, git);
            defer other.deinit(a);
            const change = other.changeSince(now) orelse return std.testing.expect(want == null);
            try std.testing.expectEqualStrings(want orelse return error.UnexpectedChange, change.name);
        }

        fn body(a: Allocator) !void {
            const xcode: zig_preflight.Toolchain.Xcode = .{ .dir = @constCast("/X"), .version = @constCast("17A1") };
            const newer: zig_preflight.Toolchain.Xcode = .{ .dir = @constCast("/X"), .version = @constCast("17B2") };
            const chain: zig_preflight.Toolchain = .{ .xcode = xcode, .zig_sha256 = @splat('a') };
            const git = [_]Setting{
                .{ .key = "url.https://me:SECRET@host/.insteadOf", .value = "https://github.com/" },
                .{ .key = "http.extraHeader", .value = "SECRET" },
            };
            var now = try machine(a, chain, &git);
            defer now.deinit(a);
            for (now.values.keys(), now.values.values()) |name, value| {
                try std.testing.expect(std.mem.indexOf(u8, name, "SECRET") == null);
                try std.testing.expect(std.mem.indexOf(u8, value, "SECRET") == null);
            }

            try expectChange(a, &now, chain, &git, null);
            try expectChange(a, &now, chain, &.{ git[1], git[0] }, null);
            try expectChange(a, &now, chain, &.{ .{ .key = "url.https://me:OTHER@host/.insteadOf", .value = git[0].value }, .{ .key = git[1].key, .value = "OTHER" } }, null);
            try expectChange(a, &now, chain, &.{ .{ .key = git[0].key, .value = "https://gitlab.com/" }, git[1] }, "git url.https://host/.insteadof");
            try expectChange(a, &now, chain, git[0..1], "git http.extraheader");
            try expectChange(a, &now, .{ .xcode = newer, .zig_sha256 = chain.zig_sha256 }, &git, Machine.XCODE);
            try expectChange(a, &now, .{ .xcode = xcode, .zig_sha256 = @splat('b') }, &git, Machine.ZIG);

            var gone = try machine(a, .{}, &git);
            defer gone.deinit(a);
            try gone.putFmt(a, "DEVELOPER_DIR", "/X", .{});
            try std.testing.expect(gone.changeSince(&now) == null);
            try std.testing.expect(gone.lacksXcodeOf(&now) and !now.lacksXcodeOf(&gone));

            // An installed build keeps its key without its compilers. A new build never gets them.
            var installed = try gone.forPackage(a, &now);
            defer installed.deinit(a);
            try std.testing.expectEqualStrings(now.values.get(Machine.XCODE).?, installed.values.get(Machine.XCODE).?);
            var new = try gone.forPackage(a, null);
            defer new.deinit(a);
            try std.testing.expect(!new.values.contains(Machine.XCODE) and !new.values.contains(Machine.ZIG));
            try std.testing.expectEqualStrings("/X", new.values.get("DEVELOPER_DIR").?);

            var copy = try now.clone(a);
            defer copy.deinit(a);
            try std.testing.expect(copy.changeSince(&now) == null);

            var one: Machine = .{};
            defer one.deinit(a);
            try one.putFmt(a, "b", "{d}", .{1});
            try one.putFmt(a, "b", "{d}", .{2});
            try std.testing.expectEqualStrings("2", one.values.get("b").?);
        }
    }.body, .{});
    try std.testing.expect(runs >= 2);
}

test "approval: the order of an adapter's variables changes neither the build key nor the build inputs" {
    const a = std.testing.allocator;
    const Overlay = struct { env: std.StringArrayHashMapUnmanaged([]u8) = .empty };
    const Keys = struct {
        fn key(ov: *const Overlay) [64]u8 {
            const no_patches: []const manifest.LockedPatch = &.{};
            return digest("/usr/bin:/bin", "p", "make", "s", "p", "i", "cpu", "cpu/linux/x86_64", @as(?*const Overlay, ov), no_patches);
        }
        fn inputs(ov: *const Overlay) [64]u8 {
            return inputsDigest(.{ .shell = "make" }, @as(?*const Overlay, ov)).sorted;
        }
    };
    var one: Overlay = .{};
    defer one.env.deinit(a);
    try one.env.put(a, "MODE", @constCast("fast"));
    try one.env.put(a, "ARCH", @constCast("arm64"));
    var other: Overlay = .{};
    defer other.env.deinit(a);
    try other.env.put(a, "ARCH", @constCast("arm64"));
    try other.env.put(a, "MODE", @constCast("fast"));
    var changed: Overlay = .{};
    defer changed.env.deinit(a);
    try changed.env.put(a, "ARCH", @constCast("arm64"));
    try changed.env.put(a, "MODE", @constCast("slow"));

    try std.testing.expect(!std.mem.eql(u8, &Keys.key(&one), &Keys.key(&changed)));
    try std.testing.expect(!std.mem.eql(u8, &Keys.inputs(&one), &Keys.inputs(&changed)));
    try std.testing.expectEqualStrings(&Keys.key(&one), &Keys.key(&other));
    try std.testing.expectEqualStrings(&Keys.inputs(&one), &Keys.inputs(&other));

    // An old receipt entry is compared in the order of the file, a new one only in sorted order.
    const by_file = inputsDigest(.{ .shell = "make" }, @as(?*const Overlay, &one));
    try std.testing.expectEqualStrings(&by_file.in_file_order, by_file.forEntry(false));
    try std.testing.expectEqualStrings(&by_file.sorted, by_file.forEntry(true));
    try std.testing.expect(!std.mem.eql(u8, &by_file.sorted, &by_file.in_file_order));
}

test "approval: what the machine gives a build is in the build key" {
    const a = std.testing.allocator;
    const no_overlay: ?*const @import("adapter.zig").AdapterOverlay = null;
    const no_patches: []const manifest.LockedPatch = &.{};
    var one: Machine = .{};
    defer one.deinit(a);
    try one.putFmt(a, Machine.XCODE, "17A1 /X", .{});
    var other: Machine = .{};
    defer other.deinit(a);
    try other.putFmt(a, Machine.XCODE, "17B2 /X", .{});
    var keys: [3][64]u8 = undefined;
    for ([_]*const Machine{ &.{}, &one, &other }, &keys) |machine, *key| {
        key.* = digestCommand("/bin", "p", .{ .shell = "cd 'packages/part' && make" }, "s", "p", "i", "cpu", "cpu/linux/x86_64", no_overlay, no_patches, machine);
    }
    try std.testing.expect(!std.mem.eql(u8, &keys[0], &keys[1]));
    try std.testing.expect(!std.mem.eql(u8, &keys[1], &keys[2]));
    // Another value here means that every approval is lost: then the version in the digest must change too.
    try std.testing.expectEqualStrings("0f4d3683afa0a25361cf64a4f65b5638204dc0c980d2e43a6f169995de5f046b", &keys[1]);
}

test "error-path: ensureApproved" {
    const qsgate = @import("qsgate");
    const gpa = std.testing.allocator;
    const io = std.testing.io;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const cwd_path = try std.process.currentPathAlloc(io, gpa);
    defer gpa.free(cwd_path);
    const home = try std.fmt.allocPrint(gpa, "{s}/.zig-cache/tmp/{s}/qpk-home", .{ cwd_path, &tmp.sub_path });
    defer gpa.free(home);
    const env: home_env_mod.HomeEnv = .{ .quickpack_home = home };
    const token: [64]u8 = "11223344556677889900aabbccddeeff11223344556677889900aabbccddeeff".*;

    // Relative home must fail closed with InvalidHome.
    try std.testing.expectError(error.InvalidHome, ensureApproved(gpa, io, .{ .quickpack_home = "relative/home" }, token, null));

    // Missing permit fails closed with BuildApprovalRequired (both with null prompt and non-TTY prompt).
    try std.testing.expectError(error.BuildApprovalRequired, ensureApproved(gpa, io, env, token, null));
    try std.testing.expectError(error.BuildApprovalRequired, ensureApproved(gpa, io, env, token, .{
        .name = "quickmetal",
        .section_key = "metal/macos/arm64",
        .source_digest = "abcdef0123456789",
        .command = .{ .shell = "zig build quickmetal" },
    }));

    // Corrupt permit fails closed with InvalidPermit.
    try tmp.dir.createDirPath(io, "qpk-home/approvals");
    const bad_rel = try std.fmt.allocPrint(gpa, "qpk-home/approvals/{s}", .{&token});
    defer gpa.free(bad_rel);
    try tmp.dir.writeFile(io, .{ .sub_path = bad_rel, .data = "bad-permit" });
    try std.testing.expectError(error.InvalidPermit, ensureApproved(gpa, io, env, token, null));

    // Grant valid permit -> ensureApproved succeeds + EP-1 OOM sweep.
    try check(gpa, io, env, token, true);
    try ensureApproved(gpa, io, env, token, null);
    const runs = try qsgate.run(struct {
        fn runEnsure(a: Allocator, io_h: std.Io, home_env: home_env_mod.HomeEnv, tok: [64]u8) !void {
            try ensureApproved(a, io_h, home_env, tok, null);
        }
    }.runEnsure, .{ io, env, token });
    try std.testing.expect(runs >= 2);
}

test "error-path: check" {
    const qsgate = @import("qsgate");
    const gpa = std.testing.allocator;
    const io = std.testing.io;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const cwd_path = try std.process.currentPathAlloc(io, gpa);
    defer gpa.free(cwd_path);
    const home = try std.fmt.allocPrint(gpa, "{s}/.zig-cache/tmp/{s}/qpk-home", .{ cwd_path, &tmp.sub_path });
    defer gpa.free(home);
    const env: home_env_mod.HomeEnv = .{ .quickpack_home = home };
    const token: [64]u8 = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef".*;

    // P16: an empty, truncated, or oversized permit file must be atomically replaced on grant=true.
    try tmp.dir.createDirPath(io, "qpk-home/approvals");
    const empty_rel = try std.fmt.allocPrint(gpa, "qpk-home/approvals/{s}", .{&token});
    defer gpa.free(empty_rel);
    try tmp.dir.writeFile(io, .{ .sub_path = empty_rel, .data = "" });
    try std.testing.expectError(error.InvalidPermit, check(gpa, io, env, token, false));
    try check(gpa, io, env, token, true);
    try check(gpa, io, env, token, false);

    // Truncated / corrupt permit is replaced on grant=true.
    try tmp.dir.writeFile(io, .{ .sub_path = empty_rel, .data = "partial" });
    try std.testing.expectError(error.InvalidPermit, check(gpa, io, env, token, false));
    try check(gpa, io, env, token, true);
    try check(gpa, io, env, token, false);

    // Oversized corrupt permit (>65 bytes) is replaced on grant=true.
    const oversized = "xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx";
    try tmp.dir.writeFile(io, .{ .sub_path = empty_rel, .data = oversized });
    try check(gpa, io, env, token, true);
    try check(gpa, io, env, token, false);

    // Symlink at permit path still fails closed even on grant=true.
    const sym_token: [64]u8 = "fedcba9876543210fedcba9876543210fedcba9876543210fedcba9876543210".*;
    try tmp.dir.writeFile(io, .{ .sub_path = "outside-target", .data = &sym_token });
    const sym_rel = try std.fmt.allocPrint(gpa, "qpk-home/approvals/{s}", .{&sym_token});
    defer gpa.free(sym_rel);
    try tmp.dir.symLink(io, "../../outside-target", sym_rel, .{});
    try std.testing.expectError(fsopen.Error.IsSymlink, check(gpa, io, env, sym_token, true));

    // EP-1 OOM sweep on check(grant=true) and check(grant=false).
    const runs = try qsgate.run(struct {
        fn runCheck(a: Allocator, io_h: std.Io, home_env: home_env_mod.HomeEnv, tok: [64]u8) !void {
            try check(a, io_h, home_env, tok, true);
            try check(a, io_h, home_env, tok, false);
        }
    }.runCheck, .{ io, env, token });
    try std.testing.expect(runs >= 2);
}

test "error-path: Request.record" {
    const qsgate = @import("qsgate");
    const t1: [64]u8 = "1111111111111111111111111111111111111111111111111111111111111111".*;
    const t2: [64]u8 = "2222222222222222222222222222222222222222222222222222222222222222".*;

    const runs = try qsgate.run(struct {
        fn runRecord(a: Allocator, a1: [64]u8, a2: [64]u8) !void {
            var single: Request = .{ .name = "single" };
            defer single.deinit(a);
            try single.record(a, a1);
            try std.testing.expectEqual(@as(usize, 1), single.recordedSlice().len);

            var multi: Request = .{ .name = "root", .include_transitive = true };
            defer multi.deinit(a);
            try multi.record(a, a1);
            try multi.record(a, a1); // deduplicated
            try multi.record(a, a2);
            const slice = multi.recordedSlice();
            try std.testing.expectEqual(@as(usize, 2), slice.len);
            try std.testing.expectEqualSlices(u8, &a1, &slice[0]);
            try std.testing.expectEqualSlices(u8, &a2, &slice[1]);
        }
    }.runRecord, .{ t1, t2 });
    try std.testing.expect(runs >= 1);
}
