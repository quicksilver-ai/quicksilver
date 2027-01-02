// SPDX-License-Identifier: Apache-2.0
//! Single owner of Quickpack publisher configuration (`qpk config`, #1550).
//!
//! Modeled on Git's signing configuration (`user.signingkey` and `commit.gpgsign`):
//! - User-global config: `$XDG_CONFIG_HOME/qpk/config.yaml` (fallback `$HOME/.config/qpk/config.yaml`)
//! - Repo-local config: `<git-common-dir>/qpk-config.yaml` (inside `.git/`, never committed)
//! - Precedence: CLI flag > repo-local > user-global
//!
//! Allowlisted keys:
//! - `publish.signing_key`: path to SSH signing key (supports leading `~/`)
//! - `publish.sign`: `true` | `false` (default `false`)

const std = @import("std");
const qsgate = @import("qsgate");
const qsyaml = @import("qsyaml");
const home_env_mod = @import("home_env.zig");
const tools = @import("tools.zig");
const user_file = @import("user_file.zig");

const Allocator = std.mem.Allocator;

pub const CONFIG_FILE_NAME: []const u8 = "config.yaml";
pub const LOCAL_CONFIG_FILE_NAME: []const u8 = "qpk-config.yaml";
const MAX_CONFIG_BYTES = 64 * 1024;

pub const Error = error{
    OutOfMemory,
    HomeNotSet,
    NotInGitRepo,
    UnknownConfigKey,
    InvalidConfigValue,
    InvalidConfigFile,
    IoFailed,
};

pub const ConfigScope = enum {
    global,
    local,

    pub fn label(self: ConfigScope) []const u8 {
        return switch (self) {
            .global => "global",
            .local => "local",
        };
    }
};

pub const ConfigKey = enum {
    publish_signing_key,
    publish_sign,

    pub fn parse(raw: []const u8) ?ConfigKey {
        if (std.mem.eql(u8, raw, "publish.signing_key")) return .publish_signing_key;
        if (std.mem.eql(u8, raw, "publish.sign")) return .publish_sign;
        return null;
    }

    pub fn name(self: ConfigKey) []const u8 {
        return switch (self) {
            .publish_signing_key => "publish.signing_key",
            .publish_sign => "publish.sign",
        };
    }
};

pub const ConfigData = struct {
    signing_key: ?[]u8 = null,
    sign: ?bool = null,

    pub fn deinit(self: *ConfigData, a: Allocator) void {
        if (self.signing_key) |s| a.free(s);
        self.* = .{};
    }
};

pub const EffectivePublishConfig = struct {
    signing_key_raw: ?[]u8 = null,
    signing_key_expanded: ?[]u8 = null,
    signing_key_scope: ?ConfigScope = null,
    sign: bool = false,
    sign_explicit: bool = false,
    sign_scope: ?ConfigScope = null,

    pub fn deinit(self: *EffectivePublishConfig, a: Allocator) void {
        if (self.signing_key_raw) |s| a.free(s);
        if (self.signing_key_expanded) |s| a.free(s);
        self.* = .{};
    }
};

pub fn expandTildeAlloc(a: Allocator, raw: []const u8, home_env: home_env_mod.HomeEnv) Error![]u8 {
    if (std.mem.eql(u8, raw, "~")) {
        const home = home_env.home orelse return error.HomeNotSet;
        if (home.len == 0) return error.HomeNotSet;
        return try a.dupe(u8, std.mem.trimEnd(u8, home, "/"));
    }
    if (std.mem.startsWith(u8, raw, "~/")) {
        const home = home_env.home orelse return error.HomeNotSet;
        if (home.len == 0) return error.HomeNotSet;
        const trimmed = std.mem.trimEnd(u8, home, "/");
        return try std.fmt.allocPrint(a, "{s}/{s}", .{ trimmed, raw[2..] });
    }
    return try a.dupe(u8, raw);
}

pub fn parseBoolValue(raw: []const u8) ?bool {
    const t = std.mem.trim(u8, raw, " \t\r\n");
    if (std.ascii.eqlIgnoreCase(t, "true") or std.mem.eql(u8, t, "1") or std.ascii.eqlIgnoreCase(t, "yes")) return true;
    if (std.ascii.eqlIgnoreCase(t, "false") or std.mem.eql(u8, t, "0") or std.ascii.eqlIgnoreCase(t, "no")) return false;
    return null;
}

pub fn globalConfigPathAlloc(a: Allocator, home_env: home_env_mod.HomeEnv) Error![]u8 {
    const dir = home_env_mod.qpkConfigDir(a, home_env) catch |err| switch (err) {
        error.HomeNotSet => return error.HomeNotSet,
        error.OutOfMemory => return error.OutOfMemory,
    };
    defer a.free(dir);
    return try std.fmt.allocPrint(a, "{s}/{s}", .{ dir, CONFIG_FILE_NAME });
}

/// Resolves `<git-common-dir>/qpk-config.yaml` for `repo_dir` (never inside the tracked tree).
pub fn localConfigPathOptionalAlloc(
    a: Allocator,
    io: std.Io,
    repo_dir: []const u8,
    tool_env: tools.EnvLookup,
) Error!?[]u8 {
    if (!try tools.isToolAvailable(a, .git_publish, tool_env)) return null;
    var res = tools.run(a, io, .git_publish, .{
        .git_dir = repo_dir,
        .git_args = &.{ "rev-parse", "--path-format=absolute", "--git-common-dir" },
        .env_lookup = tool_env,
    }) catch |err| switch (err) {
        tools.Error.OutOfMemory => return error.OutOfMemory,
        else => return error.IoFailed,
    };
    defer res.deinit(a);
    if (res.status != .exited or res.status.exited != 0) return null;
    const common_dir = std.mem.trim(u8, res.stdout, " \t\r\n");
    if (common_dir.len == 0 or !std.fs.path.isAbsolute(common_dir)) return null;
    return try std.fmt.allocPrint(a, "{s}/{s}", .{ std.mem.trimEnd(u8, common_dir, "/"), LOCAL_CONFIG_FILE_NAME });
}

pub fn parseConfigYaml(a: Allocator, yaml_text: []const u8) Error!ConfigData {
    const trimmed = std.mem.trim(u8, yaml_text, " \t\r\n");
    if (trimmed.len == 0) return .{};
    var doc = qsyaml.parse(a, yaml_text, .{}) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        else => return error.InvalidConfigFile,
    };
    defer doc.deinit();
    if (doc.root.isNull()) return .{};
    const root_map = doc.asMap(null) catch return error.InvalidConfigFile;

    var out: ConfigData = .{};
    errdefer out.deinit(a);

    var root_it = root_map.entries.iterator();
    while (root_it.next()) |kv| {
        const key = kv.key_ptr.*;
        if (!std.mem.eql(u8, key, "publish")) {
            std.debug.print("qpk config: unknown top-level section '{s}'\n", .{key});
            return error.InvalidConfigFile;
        }
        if (kv.value_ptr.isNull()) continue;
        const pub_map = kv.value_ptr.asMap("publish", null) catch return error.InvalidConfigFile;
        var pub_it = pub_map.entries.iterator();
        while (pub_it.next()) |pkv| {
            const pkey = pkv.key_ptr.*;
            if (std.mem.eql(u8, pkey, "signing_key")) {
                const s = pkv.value_ptr.asString("signing_key", null) catch return error.InvalidConfigFile;
                const ts = std.mem.trim(u8, s, " \t\r\n");
                if (ts.len == 0) return error.InvalidConfigFile;
                if (out.signing_key) |old| a.free(old);
                out.signing_key = try a.dupe(u8, ts);
            } else if (std.mem.eql(u8, pkey, "sign")) {
                const b = switch (pkv.value_ptr.*) {
                    .scalar => |sc| parseBoolValue(sc.text) orelse return error.InvalidConfigFile,
                    else => return error.InvalidConfigFile,
                };
                out.sign = b;
            } else {
                std.debug.print("qpk config: unknown key 'publish.{s}'\n", .{pkey});
                return error.InvalidConfigFile;
            }
        }
    }
    return out;
}

pub fn serializeConfigYamlAlloc(a: Allocator, data: *const ConfigData) Allocator.Error![]u8 {
    var buf: std.ArrayListUnmanaged(u8) = .empty;
    errdefer buf.deinit(a);
    if (data.signing_key == null and data.sign == null) {
        return try buf.toOwnedSlice(a);
    }
    try buf.appendSlice(a, "publish:\n");
    if (data.signing_key) |sk| {
        try buf.appendSlice(a, "  signing_key: \"");
        for (sk) |c| {
            if (c == '\\' or c == '"') try buf.append(a, '\\');
            try buf.append(a, c);
        }
        try buf.appendSlice(a, "\"\n");
    }
    if (data.sign) |sv| {
        try buf.appendSlice(a, if (sv) "  sign: true\n" else "  sign: false\n");
    }
    return try buf.toOwnedSlice(a);
}

const ReadsAs = struct {
    want: *const ConfigData,

    pub fn verify(self: ReadsAs, a: Allocator, text: []const u8) user_file.CheckError!void {
        var got = parseConfigYaml(a, text) catch |err| return if (err == error.OutOfMemory) error.OutOfMemory else error.ReadsDifferently;
        defer got.deinit(a);
        const same_key = if (self.want.signing_key) |want|
            got.signing_key != null and std.mem.eql(u8, want, got.signing_key.?)
        else
            got.signing_key == null;
        if (!same_key or !std.meta.eql(self.want.sign, got.sign)) return error.ReadsDifferently;
    }
};

/// `refused` is the error for data that `parseConfigYaml` would not read back.
fn writeConfig(a: Allocator, update: *const user_file.Update, data: *const ConfigData, refused: Error) Error!void {
    const yaml = try serializeConfigYamlAlloc(a, data);
    defer a.free(yaml);
    update.write(a, yaml, ReadsAs{ .want = data }) catch |err| return switch (err) {
        error.OutOfMemory => error.OutOfMemory,
        error.IoFailed => error.IoFailed,
        error.ReadsDifferently, error.TooLarge => refused,
    };
}

pub fn loadConfigFile(a: Allocator, abs_path: []const u8) Error!ConfigData {
    const raw = (try user_file.readAlloc(a, std.fs.path.dirname(abs_path) orelse ".", std.fs.path.basename(abs_path), MAX_CONFIG_BYTES)) orelse return .{};
    defer a.free(raw);
    return try parseConfigYaml(a, raw);
}

pub fn resolveTargetPathAlloc(
    a: Allocator,
    io: std.Io,
    home_env: home_env_mod.HomeEnv,
    repo_dir: []const u8,
    scope: ConfigScope,
    tool_env: tools.EnvLookup,
) Error![]u8 {
    return switch (scope) {
        .global => try globalConfigPathAlloc(a, home_env),
        .local => (try localConfigPathOptionalAlloc(a, io, repo_dir, tool_env)) orelse return error.NotInGitRepo,
    };
}

pub fn setKey(
    a: Allocator,
    io: std.Io,
    home_env: home_env_mod.HomeEnv,
    repo_dir: []const u8,
    scope: ConfigScope,
    key_name: []const u8,
    raw_value: []const u8,
    tool_env: tools.EnvLookup,
) Error!void {
    const key = ConfigKey.parse(key_name) orelse return error.UnknownConfigKey;
    const text = std.mem.trim(u8, raw_value, " \t\r\n");
    switch (key) {
        .publish_signing_key => if (text.len == 0 or std.mem.indexOfAny(u8, text, "\r\n") != null) return error.InvalidConfigValue,
        .publish_sign => if (parseBoolValue(text) == null) return error.InvalidConfigValue,
    }
    const path = try resolveTargetPathAlloc(a, io, home_env, repo_dir, scope, tool_env);
    defer a.free(path);
    var update = try user_file.Update.begin(a, std.fs.path.dirname(path) orelse ".", std.fs.path.basename(path), MAX_CONFIG_BYTES);
    defer update.end();
    const raw = try update.read(a);
    defer if (raw) |r| a.free(r);
    var data = try parseConfigYaml(a, raw orelse "");
    defer data.deinit(a);

    switch (key) {
        .publish_signing_key => {
            const dup = try a.dupe(u8, text);
            if (data.signing_key) |old| a.free(old);
            data.signing_key = dup;
        },
        .publish_sign => data.sign = parseBoolValue(text).?,
    }
    try writeConfig(a, &update, &data, error.InvalidConfigValue);
}

pub fn unsetKey(
    a: Allocator,
    io: std.Io,
    home_env: home_env_mod.HomeEnv,
    repo_dir: []const u8,
    scope: ConfigScope,
    key_name: []const u8,
    tool_env: tools.EnvLookup,
) Error!bool {
    const key = ConfigKey.parse(key_name) orelse return error.UnknownConfigKey;
    const path = try resolveTargetPathAlloc(a, io, home_env, repo_dir, scope, tool_env);
    defer a.free(path);
    var update = try user_file.Update.begin(a, std.fs.path.dirname(path) orelse ".", std.fs.path.basename(path), MAX_CONFIG_BYTES);
    defer update.end();
    const raw = try update.read(a);
    defer if (raw) |r| a.free(r);
    var data = try parseConfigYaml(a, raw orelse "");
    defer data.deinit(a);

    var changed = false;
    switch (key) {
        .publish_signing_key => {
            if (data.signing_key) |old| {
                a.free(old);
                data.signing_key = null;
                changed = true;
            }
        },
        .publish_sign => {
            if (data.sign != null) {
                data.sign = null;
                changed = true;
            }
        },
    }
    if (changed) try writeConfig(a, &update, &data, error.InvalidConfigFile);
    return changed;
}

pub fn resolveEffectivePublishConfig(
    a: Allocator,
    io: std.Io,
    home_env: home_env_mod.HomeEnv,
    repo_dir_opt: ?[]const u8,
    tool_env: tools.EnvLookup,
) Error!EffectivePublishConfig {
    var eff: EffectivePublishConfig = .{};
    errdefer eff.deinit(a);

    // 1. User-global config
    if (home_env_mod.qpkConfigDirOptional(a, home_env) catch |err| return err) |cfg_dir| {
        defer a.free(cfg_dir);
        const gpath = try std.fmt.allocPrint(a, "{s}/{s}", .{ cfg_dir, CONFIG_FILE_NAME });
        defer a.free(gpath);
        var gdata = try loadConfigFile(a, gpath);
        defer gdata.deinit(a);
        if (gdata.signing_key) |sk| {
            eff.signing_key_raw = try a.dupe(u8, sk);
            eff.signing_key_scope = .global;
        }
        if (gdata.sign) |sv| {
            eff.sign = sv;
            eff.sign_explicit = true;
            eff.sign_scope = .global;
        }
    }

    // 2. Repo-local config overrides global
    if (repo_dir_opt) |rdir| {
        if (try localConfigPathOptionalAlloc(a, io, rdir, tool_env)) |lpath| {
            defer a.free(lpath);
            var ldata = try loadConfigFile(a, lpath);
            defer ldata.deinit(a);
            if (ldata.signing_key) |sk| {
                const local_key = try a.dupe(u8, sk);
                if (eff.signing_key_raw) |old| a.free(old);
                eff.signing_key_raw = local_key;
                eff.signing_key_scope = .local;
            }
            if (ldata.sign) |sv| {
                eff.sign = sv;
                eff.sign_explicit = true;
                eff.sign_scope = .local;
            }
        }
    }

    if (eff.signing_key_raw) |raw| {
        eff.signing_key_expanded = try expandTildeAlloc(a, raw, home_env);
    }
    return eff;
}

test "error-path: expandTildeAlloc, globalConfigPathAlloc, localConfigPathOptionalAlloc, parseConfigYaml, ReadsAs.verify, writeConfig, loadConfigFile, resolveTargetPathAlloc, setKey, unsetKey, resolveEffectivePublishConfig" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const tmp_abs = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(tmp_abs);

    const home_env: home_env_mod.HomeEnv = .{ .home = tmp_abs };
    const no_home: home_env_mod.HomeEnv = .{};

    try std.testing.expectError(error.HomeNotSet, expandTildeAlloc(a, "~/.ssh/id_ed25519", no_home));
    try std.testing.expectError(error.HomeNotSet, globalConfigPathAlloc(a, no_home));
    try std.testing.expectError(error.InvalidConfigFile, parseConfigYaml(a, "unknown_section:\n  x: 1\n"));
    try std.testing.expectError(error.InvalidConfigFile, parseConfigYaml(a, "publish:\n  bogus: 1\n"));
    try std.testing.expectError(error.InvalidConfigFile, parseConfigYaml(a, "publish:\n  sign: maybe\n"));
    try std.testing.expectError(error.UnknownConfigKey, setKey(a, io, home_env, tmp_abs, .global, "publish.nope", "x", .{}));
    try std.testing.expectError(error.InvalidConfigValue, setKey(a, io, home_env, tmp_abs, .global, "publish.sign", "maybe", .{}));
    try std.testing.expectError(error.UnknownConfigKey, unsetKey(a, io, home_env, tmp_abs, .global, "publish.nope", .{}));
    try std.testing.expectError(error.NotInGitRepo, resolveTargetPathAlloc(a, io, home_env, tmp_abs, .local, .{ .path_override = "/nonexistent" }));

    // Global set -> resolve -> tilde expansion -> unset
    try setKey(a, io, home_env, tmp_abs, .global, "publish.signing_key", "~/.ssh/id_ed25519", .{});
    try setKey(a, io, home_env, tmp_abs, .global, "publish.sign", "true", .{});
    {
        var eff = try resolveEffectivePublishConfig(a, io, home_env, null, .{});
        defer eff.deinit(a);
        try std.testing.expect(eff.sign);
        try std.testing.expectEqual(ConfigScope.global, eff.sign_scope.?);
        try std.testing.expectEqualStrings("~/.ssh/id_ed25519", eff.signing_key_raw.?);
        const want_exp = try std.fmt.allocPrint(a, "{s}/.ssh/id_ed25519", .{tmp_abs});
        defer a.free(want_exp);
        try std.testing.expectEqualStrings(want_exp, eff.signing_key_expanded.?);
    }
    try std.testing.expect(try unsetKey(a, io, home_env, tmp_abs, .global, "publish.sign", .{}));
    try std.testing.expect(!try unsetKey(a, io, home_env, tmp_abs, .global, "publish.sign", .{}));

    // Repo-local overrides global when inside a git repo.
    const repo_dir = try std.fmt.allocPrint(a, "{s}/repo", .{tmp_abs});
    defer a.free(repo_dir);
    try tmp.dir.createDirPath(io, "repo");
    const tool_env: tools.EnvLookup = .{ .path_override = "/usr/bin:/bin:/opt/homebrew/bin:/usr/local/bin" };
    var g_init = try tools.run(a, io, .git_publish, .{
        .git_dir = repo_dir,
        .git_args = &.{"init"},
        .env_lookup = tool_env,
    });
    defer g_init.deinit(a);
    try std.testing.expect(g_init.status == .exited and g_init.status.exited == 0);

    try setKey(a, io, home_env, repo_dir, .local, "publish.signing_key", "/opt/keys/repo_key", tool_env);
    try setKey(a, io, home_env, repo_dir, .local, "publish.sign", "false", tool_env);
    {
        var eff = try resolveEffectivePublishConfig(a, io, home_env, repo_dir, tool_env);
        defer eff.deinit(a);
        try std.testing.expectEqualStrings("/opt/keys/repo_key", eff.signing_key_expanded.?);
        try std.testing.expectEqual(ConfigScope.local, eff.signing_key_scope.?);
        try std.testing.expect(!eff.sign);
        try std.testing.expectEqual(ConfigScope.local, eff.sign_scope.?);
    }

    const gpath = try globalConfigPathAlloc(a, home_env);
    defer a.free(gpath);
    const runs = try qsgate.run(struct {
        fn body(alloc: Allocator, io_arg: std.Io, he: home_env_mod.HomeEnv, gp: []const u8, rdir: []const u8) !void {
            const e = try expandTildeAlloc(alloc, "~/k", he);
            alloc.free(e);
            const p = try globalConfigPathAlloc(alloc, he);
            alloc.free(p);
            if (try localConfigPathOptionalAlloc(alloc, io_arg, rdir, .{ .path_override = "/nonexistent" })) |lp| alloc.free(lp);
            var d = try parseConfigYaml(alloc, "publish:\n  sign: true\n");
            defer d.deinit(alloc);
            try ReadsAs.verify(.{ .want = &d }, alloc, "publish:\n  sign: true\n");
            {
                var update = try user_file.Update.begin(alloc, std.fs.path.dirname(gp).?, CONFIG_FILE_NAME, MAX_CONFIG_BYTES);
                defer update.end();
                try writeConfig(alloc, &update, &d, error.InvalidConfigFile);
            }
            var d2 = try loadConfigFile(alloc, gp);
            defer d2.deinit(alloc);
            const tp = try resolveTargetPathAlloc(alloc, io_arg, he, rdir, .global, .{ .path_override = "/nonexistent" });
            alloc.free(tp);
            try setKey(alloc, io_arg, he, rdir, .global, "publish.sign", "true", .{ .path_override = "/nonexistent" });
            _ = try unsetKey(alloc, io_arg, he, rdir, .global, "publish.sign", .{ .path_override = "/nonexistent" });
            var eff = try resolveEffectivePublishConfig(alloc, io_arg, he, null, .{ .path_override = "/nonexistent" });
            defer eff.deinit(alloc);
        }
    }.body, .{ io, home_env, gpath, repo_dir });
    try std.testing.expect(runs >= 4);

    // Both files set a signing key, so the key of the repository replaces the global one.
    const both_runs = try qsgate.run(struct {
        fn body(alloc: Allocator, io_arg: std.Io, he: home_env_mod.HomeEnv, rdir: []const u8, env: tools.EnvLookup) !void {
            var eff = try resolveEffectivePublishConfig(alloc, io_arg, he, rdir, env);
            defer eff.deinit(alloc);
            try std.testing.expectEqualStrings("/opt/keys/repo_key", eff.signing_key_raw.?);
        }
    }.body, .{ io, home_env, repo_dir, tool_env });
    try std.testing.expect(both_runs >= 4);
}

test "qpk config set refuses a value that it could not read back, and the file stays (#2362)" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const home = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}", .{&tmp.sub_path});
    defer a.free(home);
    const home_env: home_env_mod.HomeEnv = .{ .home = home };
    const path = try globalConfigPathAlloc(a, home_env);
    defer a.free(path);

    const good = "/keys/\"a\\b\" # \u{00F6}";
    try setKey(a, io, home_env, ".", .global, "publish.signing_key", good, .{});
    const too_long: [MAX_CONFIG_BYTES]u8 = @splat('k');
    for ([_][]const u8{ "/home/j\xF6rg/key", "/a\x01b", "/a\x7Fb", "/a\u{2028}b", &too_long }) |bad| {
        try std.testing.expectError(error.InvalidConfigValue, setKey(a, io, home_env, ".", .global, "publish.signing_key", bad, .{}));
        var data = try loadConfigFile(a, path);
        defer data.deinit(a);
        try std.testing.expectEqualStrings(good, data.signing_key.?);
    }
}

test "qpk config set and unset wait for a command that changes the same file" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const home = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}", .{&tmp.sub_path});
    defer a.free(home);
    const home_env: home_env_mod.HomeEnv = .{ .home = home };
    const path = try globalConfigPathAlloc(a, home_env);
    defer a.free(path);

    const Other = struct {
        he: home_env_mod.HomeEnv,
        io: std.Io,
        value: ?[]const u8,
        done: std.atomic.Value(bool) = .init(false),
        failed: bool = false,

        fn run(self: *@This()) void {
            defer self.done.store(true, .release);
            const wa = std.heap.page_allocator;
            if (self.value) |v| {
                setKey(wa, self.io, self.he, ".", .global, "publish.sign", v, .{}) catch {
                    self.failed = true;
                };
            } else {
                _ = unsetKey(wa, self.io, self.he, ".", .global, "publish.sign", .{}) catch {
                    self.failed = true;
                };
            }
        }
    };
    for ([_]?[]const u8{ "true", null }) |value| {
        var update = try user_file.Update.begin(a, std.fs.path.dirname(path).?, CONFIG_FILE_NAME, MAX_CONFIG_BYTES);
        var other: Other = .{ .he = home_env, .io = io, .value = value };
        const thread = std.Thread.spawn(.{}, Other.run, .{&other}) catch |err| {
            update.end();
            return err;
        };
        std.Io.sleep(io, .fromMilliseconds(100), .awake) catch {};
        const waited = !other.done.load(.acquire);
        const held: ConfigData = .{ .signing_key = @constCast("/k"), .sign = if (value == null) true else null };
        const written = writeConfig(a, &update, &held, error.InvalidConfigFile);
        update.end();
        thread.join();
        try written;
        try std.testing.expect(waited and !other.failed);
        var data = try loadConfigFile(a, path);
        defer data.deinit(a);
        try std.testing.expectEqualStrings("/k", data.signing_key.?);
        try std.testing.expectEqual(@as(?bool, if (value == null) null else true), data.sign);
    }
}
