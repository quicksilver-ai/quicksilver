// SPDX-License-Identifier: Apache-2.0
//! Single owner of local Ed25519 publisher key lifecycle (`qpk key`, #1997).
//!
//! Design invariants:
//! - Managed keys live under `$XDG_CONFIG_HOME/qpk/keys/` (fallback `$HOME/.config/qpk/keys/`)
//!   with directory mode `0700` and private key mode `0600` (enforced by `ssh-keygen`).
//! - Never overwrites an existing key file; rotation always creates a new key beside the old one.
//! - Public key export strips comments (`<keytype> <base64>\n`) for `<org>/.github`'s `qsrv.pub`.
//! - Never logs, prints, or uploads private key bytes.
//! - Reuses `config.zig` (`publish.signing_key`, `publish.sign`), `fsopen`, and `trust.zig`.

const std = @import("std");
const fsopen = @import("fsopen");
const qsgate = @import("qsgate");
const config = @import("config.zig");
const home_env_mod = @import("home_env.zig");
const store = @import("store.zig");
const tools = @import("tools.zig");
const trust = @import("trust.zig");

const Allocator = std.mem.Allocator;

pub const KEYS_DIR_NAME: []const u8 = "keys";
pub const DEFAULT_KEY_NAME: []const u8 = "default";
const MAX_KEY_NAME_LEN: usize = 64;

pub const Error = error{
    OutOfMemory,
    HomeNotSet,
    NotInGitRepo,
    InvalidKeyName,
    KeyAlreadyExists,
    KeyNotFound,
    AmbiguousKey,
    FileAlreadyExists,
    NoSigningKeyConfigured,
    UnsupportedKeyFormat,
    SshKeygenNotFound,
    SshKeygenFailed,
    InvalidSshKey,
    IoFailed,
};

pub const KeyRecord = struct {
    name: []u8,
    path: []u8,
    pub_path: []u8,
    key_type: []u8,
    fingerprint: []u8,
    public_key_line: []u8,
    active_scope: ?config.ConfigScope = null,

    pub fn deinit(self: *KeyRecord, a: Allocator) void {
        a.free(self.name);
        a.free(self.path);
        a.free(self.pub_path);
        a.free(self.key_type);
        a.free(self.fingerprint);
        a.free(self.public_key_line);
        self.* = undefined;
    }
};

pub const ResolvedKey = struct {
    path: []u8,
    source_label: []u8,
    pub_info: trust.SshPublicKeyInfo,

    pub fn deinit(self: *ResolvedKey, a: Allocator) void {
        a.free(self.path);
        a.free(self.source_label);
        self.pub_info.deinit(a);
        self.* = undefined;
    }
};

pub const RotateLocalResult = struct {
    old_path: ?[]u8 = null,
    old_fingerprint: ?[]u8 = null,
    new_key: KeyRecord,
    selected_scope: ?config.ConfigScope = null,

    pub fn deinit(self: *RotateLocalResult, a: Allocator) void {
        if (self.old_path) |p| a.free(p);
        if (self.old_fingerprint) |fp| a.free(fp);
        self.new_key.deinit(a);
        self.* = undefined;
    }
};

pub fn freeKeyRecords(a: Allocator, records: []KeyRecord) void {
    for (records) |*r| r.deinit(a);
    a.free(records);
}

pub fn validateKeyName(name: []const u8) Error!void {
    if (name.len == 0 or name.len > MAX_KEY_NAME_LEN) return error.InvalidKeyName;
    if (name[0] == '.' or name[0] == '-') return error.InvalidKeyName;
    if (std.mem.endsWith(u8, name, ".pub")) return error.InvalidKeyName;
    for (name) |c| {
        const ok = (c >= 'a' and c <= 'z') or
            (c >= 'A' and c <= 'Z') or
            (c >= '0' and c <= '9') or
            c == '.' or c == '_' or c == '-';
        if (!ok) return error.InvalidKeyName;
    }
}

pub fn isValidKeyName(name: []const u8) bool {
    if (name.len == 0 or name.len > MAX_KEY_NAME_LEN) return false;
    if (name[0] == '.' or name[0] == '-') return false;
    if (std.mem.endsWith(u8, name, ".pub")) return false;
    for (name) |c| {
        const ok = (c >= 'a' and c <= 'z') or
            (c >= 'A' and c <= 'Z') or
            (c >= '0' and c <= '9') or
            c == '.' or c == '_' or c == '-';
        if (!ok) return false;
    }
    return true;
}

pub fn keysDirAlloc(a: Allocator, home_env: home_env_mod.HomeEnv) Error![]u8 {
    const cfg_dir = home_env_mod.qpkConfigDir(a, home_env) catch |err| switch (err) {
        error.HomeNotSet => return error.HomeNotSet,
        error.OutOfMemory => return error.OutOfMemory,
    };
    defer a.free(cfg_dir);
    return try std.fmt.allocPrint(a, "{s}/{s}", .{ cfg_dir, KEYS_DIR_NAME });
}

fn mapFsError(err: fsopen.Error) Error {
    return switch (err) {
        fsopen.Error.OutOfMemory => error.OutOfMemory,
        else => error.IoFailed,
    };
}

fn pathExists(a: Allocator, path: []const u8) Error!bool {
    const st_opt = fsopen.statAnyOptional(a, fsopen.CWD, path, .{
        .source = .home_config,
        .max_bytes = 0,
    }) catch |err| return mapFsError(err);
    return st_opt != null;
}

fn ensureDir0700(a: Allocator, dir_path: []const u8) Error!void {
    var d = fsopen.ensureDirLeafNoFollow(a, dir_path) catch |err| return mapFsError(err);
    d.close();
    fsopen.chmodDirPath(a, dir_path, 0o700) catch |err| return mapFsError(err);
}

fn isExplicitPathSpec(raw: []const u8) bool {
    return std.mem.indexOfScalar(u8, raw, '/') != null or
        std.mem.startsWith(u8, raw, "~") or
        std.mem.eql(u8, raw, ".") or
        std.mem.eql(u8, raw, "..");
}

/// Resolves a user-supplied key spec (explicit path, `~/...`, or managed key name).
/// Fails closed with `error.AmbiguousKey` if a bare name matches BOTH a managed key
/// under `$XDG_CONFIG_HOME/qpk/keys/` AND a file in the current working directory.
pub fn resolveKeySpecPathAlloc(
    a: Allocator,
    home_env: home_env_mod.HomeEnv,
    raw_spec: []const u8,
) Error![]u8 {
    if (raw_spec.len == 0) return error.InvalidKeyName;
    if (isExplicitPathSpec(raw_spec)) {
        const expanded = config.expandTildeAlloc(a, raw_spec, home_env) catch |err| switch (err) {
            config.Error.HomeNotSet => return error.HomeNotSet,
            config.Error.OutOfMemory => return error.OutOfMemory,
            else => return error.IoFailed,
        };
        errdefer a.free(expanded);
        if (!try pathExists(a, expanded)) return error.KeyNotFound;
        return expanded;
    }

    const cwd_exists = try pathExists(a, raw_spec);
    var managed_path: ?[]u8 = null;
    errdefer if (managed_path) |p| a.free(p);
    if (isValidKeyName(raw_spec)) {
        const kdir_opt = try home_env_mod.qpkConfigDirOptional(a, home_env);
        if (kdir_opt) |cfg_dir| {
            defer a.free(cfg_dir);
            const candidate = try std.fmt.allocPrint(a, "{s}/{s}/{s}", .{ cfg_dir, KEYS_DIR_NAME, raw_spec });
            if (try pathExists(a, candidate)) {
                managed_path = candidate;
            } else {
                a.free(candidate);
            }
        }
    }

    if (managed_path != null and cwd_exists) {
        return error.AmbiguousKey;
    }
    if (managed_path) |mp| return mp;
    if (cwd_exists) return try a.dupe(u8, raw_spec);
    return error.KeyNotFound;
}

fn ensureOpenSshKeyFile(a: Allocator, key_path: []const u8) Error!void {
    const fmt = trust.detectSigningKeyFormat(a, key_path) catch |err| switch (err) {
        trust.Error.OutOfMemory => return error.OutOfMemory,
        trust.Error.InvalidSshKey => return error.UnsupportedKeyFormat,
        else => return error.IoFailed,
    };
    if (fmt != .ssh) return error.UnsupportedKeyFormat;
}

fn mapTrustError(err: trust.Error) Error {
    return switch (err) {
        trust.Error.OutOfMemory => error.OutOfMemory,
        trust.Error.HomeNotSet => error.HomeNotSet,
        trust.Error.SshKeygenNotFound => error.SshKeygenNotFound,
        trust.Error.SshKeygenFailed => error.SshKeygenFailed,
        trust.Error.InvalidSshKey => error.InvalidSshKey,
        else => error.IoFailed,
    };
}

fn buildKeyRecordAlloc(
    a: Allocator,
    io: std.Io,
    name: []const u8,
    key_path: []const u8,
    active_scope: ?config.ConfigScope,
    tool_env: tools.EnvLookup,
) Error!KeyRecord {
    try ensureOpenSshKeyFile(a, key_path);
    var pub_info = trust.deriveSshPublicKeyFromSigningKeyAlloc(a, io, key_path, tool_env) catch |err| return mapTrustError(err);
    defer pub_info.deinit(a);

    const name_d = try a.dupe(u8, name);
    errdefer a.free(name_d);
    const path_d = try a.dupe(u8, key_path);
    errdefer a.free(path_d);
    const pub_path_d = try std.fmt.allocPrint(a, "{s}.pub", .{key_path});
    errdefer a.free(pub_path_d);
    const kt_d = try a.dupe(u8, pub_info.key_type);
    errdefer a.free(kt_d);
    const fp_d = try a.dupe(u8, pub_info.fingerprint);
    errdefer a.free(fp_d);
    const line_d = try a.dupe(u8, pub_info.canonical_line);
    return .{
        .name = name_d,
        .path = path_d,
        .pub_path = pub_path_d,
        .key_type = kt_d,
        .fingerprint = fp_d,
        .public_key_line = line_d,
        .active_scope = active_scope,
    };
}

/// Generates a new Ed25519 publisher keypair without overwriting any existing key file.
/// Writes a strictly comment-free `<path>.pub` (`<keytype> <base64>\n`).
pub fn generateEd25519Key(
    a: Allocator,
    io: std.Io,
    home_env: home_env_mod.HomeEnv,
    name_opt: ?[]const u8,
    out_path_opt: ?[]const u8,
    tool_env: tools.EnvLookup,
) Error!KeyRecord {
    const target_path: []u8 = blk_tp: {
        if (out_path_opt) |raw_out| {
            if (raw_out.len == 0) return error.InvalidKeyName;
            break :blk_tp config.expandTildeAlloc(a, raw_out, home_env) catch |err| switch (err) {
                config.Error.HomeNotSet => return error.HomeNotSet,
                config.Error.OutOfMemory => return error.OutOfMemory,
                else => return error.IoFailed,
            };
        }
        const key_name = name_opt orelse DEFAULT_KEY_NAME;
        try validateKeyName(key_name);
        const kdir = try keysDirAlloc(a, home_env);
        defer a.free(kdir);
        try ensureDir0700(a, kdir);
        break :blk_tp try std.fmt.allocPrint(a, "{s}/{s}", .{ kdir, key_name });
    };
    defer a.free(target_path);

    const target_pub = try std.fmt.allocPrint(a, "{s}.pub", .{target_path});
    defer a.free(target_pub);

    if (try pathExists(a, target_path) or try pathExists(a, target_pub)) {
        return error.KeyAlreadyExists;
    }

    if (std.fs.path.dirname(target_path)) |parent| {
        if (parent.len > 0) {
            var pd = fsopen.ensureDirLeafNoFollow(a, parent) catch |err| return mapFsError(err);
            pd.close();
        }
    }

    var res = tools.run(a, io, .ssh_keygen_gen, .{
        .tool_args = &.{ "-q", "-t", "ed25519", "-N", "", "-C", "", "-f", target_path },
        .env_lookup = tool_env,
    }) catch |err| switch (err) {
        tools.Error.OutOfMemory => return error.OutOfMemory,
        tools.Error.ToolNotFound => return error.SshKeygenNotFound,
        else => return error.SshKeygenFailed,
    };
    defer res.deinit(a);
    if (res.status != .exited or res.status.exited != 0) {
        return error.SshKeygenFailed;
    }

    // Canonicalize `<target>.pub` to a strictly comment-free single line `<keytype> <base64>\n`.
    var pub_info = trust.deriveSshPublicKeyFromSigningKeyAlloc(a, io, target_path, tool_env) catch |err| return mapTrustError(err);
    defer pub_info.deinit(a);
    const pub_with_nl = try std.fmt.allocPrint(a, "{s}\n", .{pub_info.canonical_line});
    defer a.free(pub_with_nl);
    const pub_parent = std.fs.path.dirname(target_pub) orelse ".";
    const pub_base = std.fs.path.basename(target_pub);
    var dir = store.Dir.openPath(a, pub_parent) catch return error.IoFailed;
    defer dir.close();
    fsopen.replaceFile(a, dir.fd, pub_base, pub_with_nl, .{ .source = .project, .max_bytes = 0 }) catch |err| return mapFsError(err);

    const display_name = name_opt orelse std.fs.path.basename(target_path);
    return try buildKeyRecordAlloc(a, io, display_name, target_path, null, tool_env);
}

/// Resolves the signing key for publishing or registry actions.
/// Precedence: explicit `cli_key_opt` > repo-local `publish.signing_key` > user-global `publish.signing_key`.
/// Never falls back silently to `~/.ssh/id_ed25519` or any other unconfigured key.
pub fn resolveEffectiveSigningKey(
    a: Allocator,
    io: std.Io,
    home_env: home_env_mod.HomeEnv,
    repo_dir: []const u8,
    cli_key_opt: ?[]const u8,
    tool_env: tools.EnvLookup,
) Error!ResolvedKey {
    if (cli_key_opt) |raw_spec| {
        const path = try resolveKeySpecPathAlloc(a, home_env, raw_spec);
        errdefer a.free(path);
        try ensureOpenSshKeyFile(a, path);
        var pub_info = trust.deriveSshPublicKeyFromSigningKeyAlloc(a, io, path, tool_env) catch |err| return mapTrustError(err);
        errdefer pub_info.deinit(a);
        const src = try a.dupe(u8, "cli");
        return .{ .path = path, .source_label = src, .pub_info = pub_info };
    }

    var eff = config.resolveEffectivePublishConfig(a, io, home_env, repo_dir, tool_env) catch |err| switch (err) {
        config.Error.OutOfMemory => return error.OutOfMemory,
        config.Error.HomeNotSet => return error.HomeNotSet,
        else => return error.IoFailed,
    };
    defer eff.deinit(a);

    const raw_cfg = eff.signing_key_raw orelse return error.NoSigningKeyConfigured;
    const path = try resolveKeySpecPathAlloc(a, home_env, raw_cfg);
    errdefer a.free(path);
    try ensureOpenSshKeyFile(a, path);
    var pub_info = trust.deriveSshPublicKeyFromSigningKeyAlloc(a, io, path, tool_env) catch |err| return mapTrustError(err);
    errdefer pub_info.deinit(a);
    const scope_label = if (eff.signing_key_scope) |sc| sc.label() else "config";
    const src = try a.dupe(u8, scope_label);
    return .{ .path = path, .source_label = src, .pub_info = pub_info };
}

/// Validates an existing key (managed name or file path) and saves it to `publish.signing_key`
/// in `config.zig` (optionally also enabling `publish.sign = true`).
pub fn selectSigningKey(
    a: Allocator,
    io: std.Io,
    home_env: home_env_mod.HomeEnv,
    repo_dir: []const u8,
    key_spec: []const u8,
    scope: config.ConfigScope,
    enable_sign: bool,
    tool_env: tools.EnvLookup,
) Error!KeyRecord {
    const resolved_path = try resolveKeySpecPathAlloc(a, home_env, key_spec);
    defer a.free(resolved_path);

    const canon_opt = fsopen.canonicalPathOptional(a, resolved_path) catch |err| return mapFsError(err);
    const canon_path = canon_opt orelse try a.dupe(u8, resolved_path);
    defer a.free(canon_path);

    var rec = try buildKeyRecordAlloc(a, io, std.fs.path.basename(canon_path), canon_path, scope, tool_env);
    errdefer rec.deinit(a);

    config.setKey(a, io, home_env, repo_dir, scope, "publish.signing_key", canon_path, tool_env) catch |err| switch (err) {
        config.Error.OutOfMemory => return error.OutOfMemory,
        config.Error.HomeNotSet => return error.HomeNotSet,
        config.Error.NotInGitRepo => return error.NotInGitRepo,
        else => return error.IoFailed,
    };
    if (enable_sign) {
        config.setKey(a, io, home_env, repo_dir, scope, "publish.sign", "true", tool_env) catch |err| switch (err) {
            config.Error.OutOfMemory => return error.OutOfMemory,
            config.Error.HomeNotSet => return error.HomeNotSet,
            config.Error.NotInGitRepo => return error.NotInGitRepo,
            else => return error.IoFailed,
        };
    }
    return rec;
}

/// Formats a comment-free OpenSSH public key line (`<keytype> <base64>\n`) for `<org>/.github`'s `qsrv.pub`.
pub fn exportPublicKeyAlloc(
    a: Allocator,
    io: std.Io,
    home_env: home_env_mod.HomeEnv,
    repo_dir: []const u8,
    cli_key_opt: ?[]const u8,
    tool_env: tools.EnvLookup,
) Error![]u8 {
    var rk = try resolveEffectiveSigningKey(a, io, home_env, repo_dir, cli_key_opt, tool_env);
    defer rk.deinit(a);
    return try std.fmt.allocPrint(a, "{s}\n", .{rk.pub_info.canonical_line});
}

/// Writes an exported comment-free public key file atomically, refusing to overwrite unless `overwrite` is true.
pub fn writeExportedPublicKey(a: Allocator, out_path: []const u8, pub_line: []const u8, overwrite: bool) Error!void {
    if (!overwrite and try pathExists(a, out_path)) return error.FileAlreadyExists;
    const parent = std.fs.path.dirname(out_path) orelse ".";
    const base = std.fs.path.basename(out_path);
    var dir = fsopen.ensureDirLeafNoFollow(a, parent) catch |err| return mapFsError(err);
    defer dir.close();
    fsopen.replaceFile(a, dir.fd, base, pub_line, .{ .source = .project, .max_bytes = 0 }) catch |err| return mapFsError(err);
}

fn sameResolvedPath(a: Allocator, lhs: []const u8, rhs: []const u8) Error!bool {
    if (std.mem.eql(u8, lhs, rhs)) return true;
    const cl_opt = fsopen.canonicalPathOptional(a, lhs) catch |err| return mapFsError(err);
    const cl = cl_opt orelse return false;
    defer a.free(cl);
    const cr_opt = fsopen.canonicalPathOptional(a, rhs) catch |err| return mapFsError(err);
    const cr = cr_opt orelse return false;
    defer a.free(cr);
    return std.mem.eql(u8, cl, cr);
}

/// Lists all managed keys in `$XDG_CONFIG_HOME/qpk/keys/` plus the currently configured
/// `publish.signing_key` if it points outside the managed directory.
pub fn listManagedKeys(
    a: Allocator,
    io: std.Io,
    home_env: home_env_mod.HomeEnv,
    repo_dir: []const u8,
    tool_env: tools.EnvLookup,
) Error![]KeyRecord {
    var eff = config.resolveEffectivePublishConfig(a, io, home_env, repo_dir, tool_env) catch |err| switch (err) {
        config.Error.OutOfMemory => return error.OutOfMemory,
        config.Error.HomeNotSet => return error.HomeNotSet,
        else => return error.IoFailed,
    };
    defer eff.deinit(a);

    var active_path: ?[]u8 = null;
    defer if (active_path) |p| a.free(p);
    if (eff.signing_key_raw) |raw_sk| {
        const ap = resolveKeySpecPathAlloc(a, home_env, raw_sk) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            else => return err,
        };
        active_path = ap;
    }

    var out: std.ArrayListUnmanaged(KeyRecord) = .empty;
    errdefer {
        for (out.items) |*r| r.deinit(a);
        out.deinit(a);
    }

    var active_seen = false;
    const kdir = try keysDirAlloc(a, home_env);
    defer a.free(kdir);

    const kdir_opt = fsopen.openDirOptional(a, fsopen.CWD, kdir, .{
        .source = .home_config,
        .max_bytes = 0,
    }) catch |err| return mapFsError(err);
    if (kdir_opt) |kd_val| {
        var kd = kd_val;
        defer kd.close();
        var names: std.ArrayListUnmanaged([]u8) = .empty;
        defer {
            for (names.items) |n| a.free(n);
            names.deinit(a);
        }
        var it = fsopen.iterate(a, kd.fd) catch |err| return mapFsError(err);
        defer it.deinit();
        while (it.next() catch |err| return mapFsError(err)) |entry| {
            if (entry.name.len == 0 or entry.name[0] == '.') continue;
            if (std.mem.endsWith(u8, entry.name, ".pub")) continue;
            try names.ensureUnusedCapacity(a, 1);
            names.appendAssumeCapacity(try a.dupe(u8, entry.name));
        }
        std.mem.sort([]u8, names.items, {}, struct {
            fn lt(_: void, x: []u8, y: []u8) bool {
                return std.mem.lessThan(u8, x, y);
            }
        }.lt);
        for (names.items) |name| {
            const full = try std.fmt.allocPrint(a, "{s}/{s}", .{ kdir, name });
            defer a.free(full);
            const is_active = if (active_path) |ap| try sameResolvedPath(a, ap, full) else false;
            if (is_active) active_seen = true;
            const scope: ?config.ConfigScope = if (is_active) eff.signing_key_scope else null;
            var rec = try buildKeyRecordAlloc(a, io, name, full, scope, tool_env);
            errdefer rec.deinit(a);
            try out.append(a, rec);
        }
    }

    if (!active_seen) {
        if (active_path) |ap| {
            var rec = try buildKeyRecordAlloc(a, io, std.fs.path.basename(ap), ap, eff.signing_key_scope, tool_env);
            errdefer rec.deinit(a);
            try out.append(a, rec);
        }
    }

    return try out.toOwnedSlice(a);
}

/// Rotates the local publisher key by generating a fresh Ed25519 key beside any existing key
/// (never overwriting or deleting the old key). Optionally selects the new key in `config.zig`.
pub fn rotateLocalKey(
    a: Allocator,
    io: std.Io,
    home_env: home_env_mod.HomeEnv,
    repo_dir: []const u8,
    new_name_opt: ?[]const u8,
    new_out_opt: ?[]const u8,
    select_scope_opt: ?config.ConfigScope,
    enable_sign: bool,
    tool_env: tools.EnvLookup,
) Error!RotateLocalResult {
    var old_path: ?[]u8 = null;
    errdefer if (old_path) |p| a.free(p);
    var old_fp: ?[]u8 = null;
    errdefer if (old_fp) |fp| a.free(fp);

    var eff = config.resolveEffectivePublishConfig(a, io, home_env, repo_dir, tool_env) catch |err| switch (err) {
        config.Error.OutOfMemory => return error.OutOfMemory,
        config.Error.HomeNotSet => return error.HomeNotSet,
        else => return error.IoFailed,
    };
    defer eff.deinit(a);
    if (eff.signing_key_raw != null) {
        var rk = try resolveEffectiveSigningKey(a, io, home_env, repo_dir, null, tool_env);
        defer rk.deinit(a);
        old_path = try a.dupe(u8, rk.path);
        old_fp = try a.dupe(u8, rk.pub_info.fingerprint);
    }

    var auto_name: ?[]u8 = null;
    defer if (auto_name) |an| a.free(an);
    const effective_name: ?[]const u8 = if (new_name_opt != null or new_out_opt != null)
        new_name_opt
    else blk_an: {
        const now_s: i64 = @intCast(@divTrunc(std.Io.Timestamp.now(io, .real).nanoseconds, std.time.ns_per_s));
        const kdir = try keysDirAlloc(a, home_env);
        defer a.free(kdir);
        var suffix: usize = 0;
        while (suffix < 1000) : (suffix += 1) {
            const cand_name = if (suffix == 0)
                try std.fmt.allocPrint(a, "key-{d}", .{now_s})
            else
                try std.fmt.allocPrint(a, "key-{d}-{d}", .{ now_s, suffix });
            const cand_path = try std.fmt.allocPrint(a, "{s}/{s}", .{ kdir, cand_name });
            defer a.free(cand_path);
            if (!try pathExists(a, cand_path)) {
                auto_name = cand_name;
                break :blk_an cand_name;
            }
            a.free(cand_name);
        }
        return error.KeyAlreadyExists;
    };

    var new_key = try generateEd25519Key(a, io, home_env, effective_name, new_out_opt, tool_env);
    errdefer new_key.deinit(a);

    if (select_scope_opt) |scope| {
        config.setKey(a, io, home_env, repo_dir, scope, "publish.signing_key", new_key.path, tool_env) catch |err| switch (err) {
            config.Error.OutOfMemory => return error.OutOfMemory,
            config.Error.HomeNotSet => return error.HomeNotSet,
            config.Error.NotInGitRepo => return error.NotInGitRepo,
            else => return error.IoFailed,
        };
        if (enable_sign) {
            config.setKey(a, io, home_env, repo_dir, scope, "publish.sign", "true", tool_env) catch |err| switch (err) {
                config.Error.OutOfMemory => return error.OutOfMemory,
                config.Error.HomeNotSet => return error.HomeNotSet,
                config.Error.NotInGitRepo => return error.NotInGitRepo,
                else => return error.IoFailed,
            };
        }
        new_key.active_scope = scope;
    }

    return .{
        .old_path = old_path,
        .old_fingerprint = old_fp,
        .new_key = new_key,
        .selected_scope = select_scope_opt,
    };
}

test "publisher_keys: validateKeyName rejects traversal, hidden, and .pub names" {
    try validateKeyName("default");
    try validateKeyName("ci-release_2026.1");
    try std.testing.expectError(error.InvalidKeyName, validateKeyName(""));
    try std.testing.expectError(error.InvalidKeyName, validateKeyName(".hidden"));
    try std.testing.expectError(error.InvalidKeyName, validateKeyName("-leading"));
    try std.testing.expectError(error.InvalidKeyName, validateKeyName("../escape"));
    try std.testing.expectError(error.InvalidKeyName, validateKeyName("a/b"));
    try std.testing.expectError(error.InvalidKeyName, validateKeyName("id.pub"));
    try std.testing.expectError(error.InvalidKeyName, validateKeyName("has space"));
}

test "publisher_keys: generate, refuse overwrite, export comment-free qsrv.pub, select, and rotate" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var env_map: std.StringHashMapUnmanaged([]const u8) = .empty;
    defer env_map.deinit(a);
    try env_map.put(a, "PATH", "/usr/bin:/bin:/opt/homebrew/bin:/usr/local/bin");
    const tool_env = tools.EnvLookup.fromMap(&env_map);
    if (!try tools.isToolAvailable(a, .ssh_keygen_gen, tool_env)) return;

    const tmp_dir_z = try fsopen.makeTempDir(a, "/tmp", "qpk-keys-test-");
    defer a.free(tmp_dir_z);
    defer fsopen.deleteRelTreeBestEffort(a, tmp_dir_z);

    const home_env: home_env_mod.HomeEnv = .{ .home = tmp_dir_z };

    var rec1 = try generateEd25519Key(a, io, home_env, "maint", null, tool_env);
    defer rec1.deinit(a);
    try std.testing.expectEqualStrings("ssh-ed25519", rec1.key_type);
    try std.testing.expect(std.mem.startsWith(u8, rec1.fingerprint, "SHA256:"));
    var tok_count: usize = 0;
    var it = std.mem.tokenizeAny(u8, rec1.public_key_line, " \t\r\n");
    while (it.next() != null) tok_count += 1;
    try std.testing.expectEqual(@as(usize, 2), tok_count);

    try std.testing.expectError(
        error.KeyAlreadyExists,
        generateEd25519Key(a, io, home_env, "maint", null, tool_env),
    );

    var sel = try selectSigningKey(a, io, home_env, tmp_dir_z, "maint", .global, true, tool_env);
    defer sel.deinit(a);
    try std.testing.expectEqualStrings(rec1.fingerprint, sel.fingerprint);

    const exported = try exportPublicKeyAlloc(a, io, home_env, tmp_dir_z, null, tool_env);
    defer a.free(exported);
    try std.testing.expect(std.mem.endsWith(u8, exported, "\n"));
    try std.testing.expectEqualStrings(rec1.public_key_line, std.mem.trimEnd(u8, exported, "\n"));

    const qsrv_pub_out = try std.fmt.allocPrint(a, "{s}/qsrv.pub", .{tmp_dir_z});
    defer a.free(qsrv_pub_out);
    try writeExportedPublicKey(a, qsrv_pub_out, exported, false);
    try std.testing.expectError(
        error.FileAlreadyExists,
        writeExportedPublicKey(a, qsrv_pub_out, exported, false),
    );

    var rot = try rotateLocalKey(a, io, home_env, tmp_dir_z, "maint-v2", null, .global, false, tool_env);
    defer rot.deinit(a);
    try std.testing.expectEqualStrings(rec1.fingerprint, rot.old_fingerprint.?);
    try std.testing.expect(!std.mem.eql(u8, rec1.fingerprint, rot.new_key.fingerprint));
    try std.testing.expect(try pathExists(a, rec1.path));

    const listed = try listManagedKeys(a, io, home_env, tmp_dir_z, tool_env);
    defer freeKeyRecords(a, listed);
    try std.testing.expectEqual(@as(usize, 2), listed.len);
}

test "error-path: keysDirAlloc, pathExists, ensureDir0700, resolveKeySpecPathAlloc, ensureOpenSshKeyFile, buildKeyRecordAlloc, generateEd25519Key, resolveEffectiveSigningKey, selectSigningKey, exportPublicKeyAlloc, writeExportedPublicKey, sameResolvedPath, listManagedKeys, rotateLocalKey" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    const tmp_dir_z = try fsopen.makeTempDir(a, "/tmp", "qpk-keys-ep-");
    defer a.free(tmp_dir_z);
    defer fsopen.deleteRelTreeBestEffort(a, tmp_dir_z);

    var no_ssh: std.StringHashMapUnmanaged([]const u8) = .empty;
    defer no_ssh.deinit(a);
    try no_ssh.put(a, "PATH", "/nonexistent");
    const no_ssh_env = tools.EnvLookup.fromMap(&no_ssh);
    const home_env: home_env_mod.HomeEnv = .{ .home = tmp_dir_z };

    const sample_pub = try std.fmt.allocPrint(a, "{s}/sample.pub", .{tmp_dir_z});
    defer a.free(sample_pub);
    try writeExportedPublicKey(
        a,
        sample_pub,
        "ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAIOMqqnkVzrm0SdG6UOoqKLsabgH5C9okWi0dh2l9GKJl\n",
        true,
    );

    const runs = try qsgate.run(struct {
        fn body(alloc: Allocator, dir: []const u8, pub_p: []const u8, henv: home_env_mod.HomeEnv, tenv: tools.EnvLookup, io_ctx: std.Io) !void {
            const kd = try keysDirAlloc(alloc, henv);
            defer alloc.free(kd);
            try ensureDir0700(alloc, kd);
            _ = try pathExists(alloc, pub_p);
            const rp = try resolveKeySpecPathAlloc(alloc, henv, pub_p);
            defer alloc.free(rp);
            try ensureOpenSshKeyFile(alloc, pub_p);
            _ = try sameResolvedPath(alloc, pub_p, rp);
            const out_p = try std.fmt.allocPrint(alloc, "{s}/exp.pub", .{dir});
            defer alloc.free(out_p);
            try writeExportedPublicKey(
                alloc,
                out_p,
                "ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAIOMqqnkVzrm0SdG6UOoqKLsabgH5C9okWi0dh2l9GKJl\n",
                true,
            );
            if (buildKeyRecordAlloc(alloc, io_ctx, "sample", pub_p, null, tenv)) |rec_val| {
                var rec = rec_val;
                rec.deinit(alloc);
            } else |err| if (err == error.OutOfMemory) return error.OutOfMemory;
            if (selectSigningKey(alloc, io_ctx, henv, dir, pub_p, .global, false, tenv)) |sel_val| {
                var sel = sel_val;
                sel.deinit(alloc);
            } else |err| if (err == error.OutOfMemory) return error.OutOfMemory;
            if (resolveEffectiveSigningKey(alloc, io_ctx, henv, dir, null, tenv)) |rk_val| {
                var rk = rk_val;
                rk.deinit(alloc);
            } else |err| if (err == error.OutOfMemory) return error.OutOfMemory;
            if (exportPublicKeyAlloc(alloc, io_ctx, henv, dir, null, tenv)) |exp| {
                alloc.free(exp);
            } else |err| if (err == error.OutOfMemory) return error.OutOfMemory;
            if (listManagedKeys(alloc, io_ctx, henv, dir, tenv)) |listed| {
                freeKeyRecords(alloc, listed);
            } else |err| if (err == error.OutOfMemory) return error.OutOfMemory;
            if (generateEd25519Key(alloc, io_ctx, henv, "ep-gen", null, tenv)) |g_val| {
                var gg = g_val;
                gg.deinit(alloc);
            } else |err| if (err == error.OutOfMemory) return error.OutOfMemory;
            if (rotateLocalKey(alloc, io_ctx, henv, dir, "ep-rot", null, null, false, tenv)) |r_val| {
                var rr = r_val;
                rr.deinit(alloc);
            } else |err| if (err == error.OutOfMemory) return error.OutOfMemory;
        }
    }.body, .{ tmp_dir_z, sample_pub, home_env, no_ssh_env, io });
    try std.testing.expect(runs >= 4);
}
