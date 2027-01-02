// SPDX-License-Identifier: Apache-2.0
//! Single owner of Git-style SSH publisher signing and consumer trust (`allowed_signers`, #1550).
//!
//! Design invariants:
//! - Uses OpenSSH `ssh-keygen -Y sign/verify/check-novalidate` and `-lf` (zero custom crypto),
//!   with dedicated namespace `qpk-release` preventing cross-protocol replay from `git` signatures.
//! - `qpk` is the SOLE parser of `~/.config/qpk/allowed_signers`: every non-blank, non-comment
//!   line must be an exact 3-token `<owner> <keytype> <base64>` entry (no patterns `* ? , !`,
//!   no OpenSSH options such as `cert-authority`/`namespaces=`, and never `quicksilver-ai`).
//! - For every verification, `qpk` writes a temporary single-owner `allowed_signers` containing
//!   only the parsed entries for that normalized lowercase owner.
//! - `quicksilver-ai/*` releases go through the same check, but only with the built-in keys of
//!   `packages/quickpack/release-keys.pub`: neither `allowed_signers` nor `--trust-publisher` can add one.

const std = @import("std");
const qpk_trust_opts = @import("qpk_trust_opts");
const fsopen = @import("fsopen");
const qsgate = @import("qsgate");
const quickterm = @import("quickterm");
const process_scope = @import("process_scope.zig");
const home_env_mod = @import("home_env.zig");
const manifest = @import("manifest.zig");
const ssh_key = @import("ssh_key.zig");
const store = @import("store.zig");
const tools = @import("tools.zig");
const user_file = @import("user_file.zig");

const Allocator = std.mem.Allocator;
const b64Val = ssh_key.b64Val;
const isBase64Blob = ssh_key.isBase64Blob;
const isSupportedSshKeyType = ssh_key.isSupportedSshKeyType;
const validateSshPubKeyWireBlob = ssh_key.validateSshPubKeyWireBlob;
const computeSshKeyFingerprintAlloc = ssh_key.computeSshKeyFingerprintAlloc;
pub const isValidSshSha256Fingerprint = ssh_key.isValidSshSha256Fingerprint;

pub const ALLOWED_SIGNERS_FILE_NAME: []const u8 = "allowed_signers";
pub const REVOKED_KEYS_FILE_NAME: []const u8 = "revoked_keys";
pub const MAX_ALLOWED_SIGNERS_BYTES = 512 * 1024;
pub const SSH_SIGN_NAMESPACE: []const u8 = "qpk-release";

pub const Error = error{
    OutOfMemory,
    HomeNotSet,
    InvalidPublisherName,
    OfficialPublisherReserved,
    TrustedKeyNotFound,
    InvalidSshKey,
    KeyFileReadableByOthers,
    InvalidAllowedSigners,
    AllowedSignersFull,
    InvalidTrustOverride,
    InvalidRevokedKeys,
    RevokedKeysFull,
    RevokedKey,
    KeyNotAllowed,
    SshKeygenNotFound,
    SshKeygenFailed,
    IoFailed,
};

pub const SshPublicKeyInfo = struct {
    key_type: []u8,
    key_blob: []u8,
    canonical_line: []u8,
    fingerprint: []u8,

    pub fn deinit(self: *SshPublicKeyInfo, a: Allocator) void {
        a.free(self.key_type);
        a.free(self.key_blob);
        a.free(self.canonical_line);
        a.free(self.fingerprint);
    }
};

pub const AllowedSignerEntry = struct {
    owner: []u8,
    key_type: []u8,
    key_blob: []u8,

    pub fn deinit(self: *AllowedSignerEntry, a: Allocator) void {
        a.free(self.owner);
        a.free(self.key_type);
        a.free(self.key_blob);
    }

    pub fn canonicalKeyAlloc(self: *const AllowedSignerEntry, a: Allocator) Allocator.Error![]u8 {
        return try std.fmt.allocPrint(a, "{s} {s}", .{ self.key_type, self.key_blob });
    }
};

pub const ListedTrustEntry = struct {
    owner: []u8,
    key_type: []u8,
    fingerprint: []u8,

    pub fn deinit(self: *ListedTrustEntry, a: Allocator) void {
        a.free(self.owner);
        a.free(self.key_type);
        a.free(self.fingerprint);
    }
};

pub const TrustPublisherOverride = struct {
    owner: []u8,
    fingerprint: []u8,

    pub fn deinit(self: *TrustPublisherOverride, a: Allocator) void {
        a.free(self.owner);
        a.free(self.fingerprint);
    }
};

pub const AddResult = struct {
    added: bool,
    owner: []u8,
    key_type: []u8,
    fingerprint: []u8,

    pub fn deinit(self: *AddResult, a: Allocator) void {
        a.free(self.owner);
        a.free(self.key_type);
        a.free(self.fingerprint);
    }
};

pub const VerifyOutcome = enum {
    verified,
    untrusted_fallback,
    failed_closed,
};

const OFFICIAL_OWNER: []const u8 = "quicksilver-ai";
const MAX_OFFICIAL_KEYS: usize = 2;

/// True only in a test build (`-Dtest-release-key=<public key>`), which trusts that key instead of
/// the tracked ones. `qpk --version` then says `[test-key]`, and the release scripts refuse it.
pub const HAS_TEST_RELEASE_KEY: bool = qpk_trust_opts.test_release_key.len > 0;

/// The keys that may sign `quicksilver-ai/*` releases.
pub const OFFICIAL_KEYS: []const AllowedSignerEntry = blk: {
    @setEvalBranchQuota(20_000);
    const text = if (HAS_TEST_RELEASE_KEY) qpk_trust_opts.test_release_key else @embedFile("official_release_keys");
    const parsed = parseOfficialKeys(text) orelse
        @compileError("packages/quickpack/release-keys.pub must have one or two lines 'ssh-ed25519 <key> [comment]'");
    const keys = parsed.items[0..parsed.len].*;
    break :blk &keys;
};

const OfficialKeys = struct {
    items: [MAX_OFFICIAL_KEYS]AllowedSignerEntry = undefined,
    len: usize = 0,
};

/// Takes only plain Ed25519 lines, so the file can neither widen the trust with an OpenSSH option
/// (`cert-authority`, `namespaces=`) nor name another publisher. Null for anything else.
fn parseOfficialKeys(text: []const u8) ?OfficialKeys {
    // Base64 of the wire header: "ssh-ed25519" and the length 32. With the key it is 51 bytes.
    const header = "AAAAC3NzaC1lZDI1NTE5AAAAI";
    var out: OfficialKeys = .{};
    var lines = std.mem.splitScalar(u8, text, '\n');
    while (lines.next()) |raw_line| {
        const line = std.mem.trim(u8, raw_line, " \t\r");
        if (line.len == 0 or line[0] == '#') continue;
        var toks = std.mem.tokenizeAny(u8, line, " \t");
        const key_type = toks.next().?;
        const blob = toks.next() orelse return null;
        if (!std.mem.eql(u8, key_type, "ssh-ed25519") or blob.len != 68 or !std.mem.startsWith(u8, blob, header)) return null;
        for (blob) |c| if (b64Val(c) == null) return null;
        // The last two bits of the length are the first two of this character.
        if (b64Val(blob[header.len]).? >> 4 != 0) return null;
        if (out.len == MAX_OFFICIAL_KEYS) return null;
        out.items[out.len] = .{ .owner = @constCast(OFFICIAL_OWNER), .key_type = @constCast(key_type), .key_blob = @constCast(blob) };
        out.len += 1;
    }
    return if (out.len == 0) null else out;
}

/// True if `info` is one of the built-in keys.
pub fn isOfficialKey(info: *const SshPublicKeyInfo) bool {
    for (OFFICIAL_KEYS) |k| {
        if (std.mem.eql(u8, k.key_type, info.key_type) and std.mem.eql(u8, k.key_blob, info.key_blob)) return true;
    }
    return false;
}

pub fn freeEntries(a: Allocator, entries: []AllowedSignerEntry) void {
    for (entries) |*e| e.deinit(a);
    if (entries.len > 0) a.free(entries);
}

pub fn freeListedEntries(a: Allocator, entries: []ListedTrustEntry) void {
    for (entries) |*e| e.deinit(a);
    if (entries.len > 0) a.free(entries);
}

pub fn freeTrustOverrides(a: Allocator, items: []TrustPublisherOverride) void {
    for (items) |*it| it.deinit(a);
    if (items.len > 0) a.free(items);
}

/// Returns true iff `slug` (`owner/repo`) belongs to the official `quicksilver-ai` org.
pub fn isOfficialRepoSlug(slug: []const u8) bool {
    return std.ascii.startsWithIgnoreCase(slug, OFFICIAL_OWNER ++ "/");
}

/// Validates and normalizes a third-party publisher owner name to lowercase ASCII.
/// Rejects whitespace, OpenSSH pattern/option metacharacters (`*`, `?`, `,`, `!`, `=`),
/// unsafe path characters, and the reserved official `quicksilver-ai` owner.
pub fn normalizePublisherAlloc(a: Allocator, raw: []const u8) Error![]u8 {
    if (raw.len == 0) return error.InvalidPublisherName;
    for (raw) |c| {
        if (c == '*' or c == '?' or c == ',' or c == '!' or c == '=' or c == ' ' or c == '\t' or c == '\r' or c == '\n') {
            return error.InvalidPublisherName;
        }
    }
    if (!manifest.isSafeName(raw)) return error.InvalidPublisherName;
    if (std.ascii.eqlIgnoreCase(raw, OFFICIAL_OWNER)) {
        return error.OfficialPublisherReserved;
    }
    const lower = try a.alloc(u8, raw.len);
    for (raw, 0..) |c, i| lower[i] = std.ascii.toLower(c);
    return lower;
}

/// Parses `--trust-publisher <owner>=SHA256:<base64>` (fail-closed on invalid syntax or `quicksilver-ai`).
pub fn parseTrustPublisherOverrideAlloc(a: Allocator, raw: []const u8) Error!TrustPublisherOverride {
    const eq = std.mem.indexOfScalar(u8, raw, '=') orelse return error.InvalidTrustOverride;
    const owner_raw = raw[0..eq];
    const fp_raw = raw[eq + 1 ..];
    const owner = normalizePublisherAlloc(a, owner_raw) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        error.OfficialPublisherReserved => return error.OfficialPublisherReserved,
        else => return error.InvalidTrustOverride,
    };
    errdefer a.free(owner);
    if (!isValidSshSha256Fingerprint(fp_raw)) return error.InvalidTrustOverride;
    const fp = try a.dupe(u8, fp_raw);
    return .{ .owner = owner, .fingerprint = fp };
}

pub fn isSshSignatureArmored(bytes: []const u8) bool {
    return std.mem.indexOf(u8, bytes, "-----BEGIN SSH SIGNATURE-----") != null;
}

pub fn allowedSignersPathAlloc(a: Allocator, home_env: home_env_mod.HomeEnv) Error![]u8 {
    const cfg = home_env_mod.qpkConfigDir(a, home_env) catch |err| switch (err) {
        error.HomeNotSet => return error.HomeNotSet,
        error.OutOfMemory => return error.OutOfMemory,
    };
    defer a.free(cfg);
    return try std.fmt.allocPrint(a, "{s}/{s}", .{ cfg, ALLOWED_SIGNERS_FILE_NAME });
}

/// Strictly parses `allowed_signers` text. Every non-blank, non-comment line MUST have
/// exactly 3 whitespace-separated tokens: `<owner> <keytype> <base64>`.
/// Refuses OpenSSH wildcards/negation (`*`, `?`, `,`, `!`), OpenSSH options (`cert-authority`,
/// `namespaces=`, etc.), comments/extra trailing fields, unsupported key types, and `quicksilver-ai`.
pub fn parseAllowedSigners(a: Allocator, text: []const u8) Error![]AllowedSignerEntry {
    var out: std.ArrayListUnmanaged(AllowedSignerEntry) = .empty;
    errdefer {
        for (out.items) |*e| e.deinit(a);
        out.deinit(a);
    }
    var lines = std.mem.splitScalar(u8, text, '\n');
    var line_no: usize = 0;
    while (lines.next()) |raw_line| {
        line_no += 1;
        const line = std.mem.trim(u8, raw_line, " \t\r");
        if (line.len == 0 or line[0] == '#') continue;

        var toks = std.mem.tokenizeAny(u8, line, " \t");
        const tok0 = toks.next() orelse return error.InvalidAllowedSigners;
        const tok1 = toks.next() orelse {
            std.debug.print("qpk trust: invalid allowed_signers line {d}: expected '<owner> <keytype> <base64>'\n", .{line_no});
            return error.InvalidAllowedSigners;
        };
        const tok2 = toks.next() orelse {
            std.debug.print("qpk trust: invalid allowed_signers line {d}: expected '<owner> <keytype> <base64>'\n", .{line_no});
            return error.InvalidAllowedSigners;
        };
        if (toks.next() != null) {
            std.debug.print("qpk trust: refusing allowed_signers line {d}: options or extra fields are not permitted (expected exact '<owner> <keytype> <base64>')\n", .{line_no});
            return error.InvalidAllowedSigners;
        }
        const owner = normalizePublisherAlloc(a, tok0) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            error.OfficialPublisherReserved => {
                std.debug.print("qpk trust: refusing allowed_signers line {d}: 'quicksilver-ai' is reserved for the built-in keys\n", .{line_no});
                return error.InvalidAllowedSigners;
            },
            else => {
                std.debug.print("qpk trust: refusing allowed_signers line {d}: invalid publisher principal '{s}' (patterns/wildcards/options are forbidden)\n", .{ line_no, tok0 });
                return error.InvalidAllowedSigners;
            },
        };
        errdefer a.free(owner);

        if (!isSupportedSshKeyType(tok1) or !isBase64Blob(tok2)) {
            std.debug.print("qpk trust: refusing allowed_signers line {d}: unsupported or malformed SSH public key\n", .{line_no});
            return error.InvalidAllowedSigners;
        }
        validateSshPubKeyWireBlob(a, tok1, tok2) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            else => {
                std.debug.print("qpk trust: refusing allowed_signers line {d}: undecodable SSH public key for '{s}'\n", .{ line_no, owner });
                return error.InvalidAllowedSigners;
            },
        };
        const kt = try a.dupe(u8, tok1);
        errdefer a.free(kt);
        const kb = try a.dupe(u8, tok2);
        errdefer a.free(kb);
        try out.append(a, .{ .owner = owner, .key_type = kt, .key_blob = kb });
    }
    return try out.toOwnedSlice(a);
}

pub fn serializeAllowedSignersAlloc(a: Allocator, entries: []const AllowedSignerEntry) Allocator.Error![]u8 {
    var buf: std.ArrayListUnmanaged(u8) = .empty;
    errdefer buf.deinit(a);
    for (entries) |e| try appendEntryLine(a, &buf, e);
    return try buf.toOwnedSlice(a);
}

fn appendEntryLine(a: Allocator, buf: *std.ArrayListUnmanaged(u8), e: AllowedSignerEntry) Allocator.Error!void {
    try buf.appendSlice(a, e.owner);
    try buf.append(a, ' ');
    try buf.appendSlice(a, e.key_type);
    try buf.append(a, ' ');
    try buf.appendSlice(a, e.key_blob);
    try buf.append(a, '\n');
}

/// `raw` without the key lines whose entry (in the order of `parseAllowedSigners`) is marked in `removed`,
/// and with `added` at the end. Comment and empty lines stay as they are.
fn rewriteAllowedSignersAlloc(a: Allocator, raw: []const u8, removed: []const bool, added: ?AllowedSignerEntry) Allocator.Error![]u8 {
    var buf: std.ArrayListUnmanaged(u8) = .empty;
    errdefer buf.deinit(a);
    var lines = std.mem.splitScalar(u8, raw, '\n');
    var entry: usize = 0;
    while (lines.next()) |raw_line| {
        if (lines.index == null and raw_line.len == 0) break;
        const line = std.mem.trim(u8, raw_line, " \t\r");
        if (line.len > 0 and line[0] != '#') {
            entry += 1;
            if (entry <= removed.len and removed[entry - 1]) continue;
        }
        try buf.appendSlice(a, raw_line);
        try buf.append(a, '\n');
    }
    if (added) |e| try appendEntryLine(a, &buf, e);
    return try buf.toOwnedSlice(a);
}

/// The entries that a file must have after `rewriteAllowedSignersAlloc`.
const RewrittenSigners = struct {
    existing: []const AllowedSignerEntry,
    removed: []const bool,
    added: ?AllowedSignerEntry,

    pub fn verify(self: RewrittenSigners, a: Allocator, text: []const u8) user_file.CheckError!void {
        const got = parseAllowedSigners(a, text) catch |err| return if (err == error.OutOfMemory) error.OutOfMemory else error.ReadsDifferently;
        defer freeEntries(a, got);
        var n: usize = 0;
        for (self.existing, 0..) |want, i| {
            if (i < self.removed.len and self.removed[i]) continue;
            if (n == got.len or !sameEntry(want, got[n])) return error.ReadsDifferently;
            n += 1;
        }
        if (self.added) |want| {
            if (n == got.len or !sameEntry(want, got[n])) return error.ReadsDifferently;
            n += 1;
        }
        if (n != got.len) return error.ReadsDifferently;
    }
};

fn sameEntry(x: AllowedSignerEntry, y: AllowedSignerEntry) bool {
    return std.mem.eql(u8, x.owner, y.owner) and std.mem.eql(u8, x.key_type, y.key_type) and std.mem.eql(u8, x.key_blob, y.key_blob);
}

fn writeAllowedSigners(a: Allocator, update: *const user_file.Update, raw: []const u8, want: RewrittenSigners) Error!void {
    const text = try rewriteAllowedSignersAlloc(a, raw, want.removed, want.added);
    defer a.free(text);
    update.write(a, text, want) catch |err| return switch (err) {
        error.OutOfMemory => error.OutOfMemory,
        error.IoFailed => error.IoFailed,
        error.ReadsDifferently => error.InvalidAllowedSigners,
        error.TooLarge => error.AllowedSignersFull,
    };
}

pub fn parseTrustPublisherOverridesAlloc(a: Allocator, raw_vals: []const []const u8) Error![]TrustPublisherOverride {
    if (raw_vals.len == 0) return &.{};
    var out: std.ArrayListUnmanaged(TrustPublisherOverride) = .empty;
    errdefer {
        for (out.items) |*it| it.deinit(a);
        out.deinit(a);
    }
    for (raw_vals) |rv| {
        var ov = parseTrustPublisherOverrideAlloc(a, rv) catch |err| {
            switch (err) {
                error.OfficialPublisherReserved => std.debug.print(
                    "qpk: --trust-publisher refuses 'quicksilver-ai'; qpk checks its releases only against the built-in keys\n",
                    .{},
                ),
                error.OutOfMemory => return error.OutOfMemory,
                else => std.debug.print(
                    "qpk: invalid --trust-publisher '{s}' (expected '<owner>=SHA256:<base64>')\n",
                    .{rv},
                ),
            }
            return err;
        };
        errdefer ov.deinit(a);
        try out.append(a, ov);
    }
    return try out.toOwnedSlice(a);
}

pub fn loadAllowedSigners(a: Allocator, home_env: home_env_mod.HomeEnv) Error![]AllowedSignerEntry {
    const path = (home_env_mod.qpkConfigDirOptional(a, home_env) catch |err| return err) orelse return &.{};
    defer a.free(path);
    const raw = (try user_file.readAlloc(a, path, ALLOWED_SIGNERS_FILE_NAME, MAX_ALLOWED_SIGNERS_BYTES)) orelse return &.{};
    defer a.free(raw);
    return try parseAllowedSigners(a, raw);
}

/// `SHA256:` and the digest of a public key, as `ssh-keygen -l` prints it.
pub const Fingerprint = [50]u8;

fn toFingerprint(text: []const u8) Error!Fingerprint {
    if (text.len != @typeInfo(Fingerprint).array.len or !isValidSshSha256Fingerprint(text)) return error.InvalidSshKey;
    return text[0..@typeInfo(Fingerprint).array.len].*;
}

/// The keys that qpk never accepts, whoever names them: the fingerprints in `revoked_keys` beside
/// `allowed_signers`, one on each line. Text after a fingerprint is a note of the user.
pub fn loadRevokedKeys(a: Allocator, home_env: home_env_mod.HomeEnv) Error![]Fingerprint {
    const path = (try home_env_mod.qpkConfigDirOptional(a, home_env)) orelse return &.{};
    defer a.free(path);
    const raw = (try user_file.readAlloc(a, path, REVOKED_KEYS_FILE_NAME, MAX_ALLOWED_SIGNERS_BYTES)) orelse return &.{};
    defer a.free(raw);
    return parseRevokedKeys(a, raw);
}

fn parseRevokedKeys(a: Allocator, text: []const u8) Error![]Fingerprint {
    var out: std.ArrayListUnmanaged(Fingerprint) = .empty;
    errdefer out.deinit(a);
    var lines = std.mem.splitScalar(u8, text, '\n');
    var line_no: usize = 0;
    while (lines.next()) |raw_line| {
        line_no += 1;
        var words = std.mem.tokenizeAny(u8, raw_line, " \t\r");
        const word = words.next() orelse continue;
        if (word[0] == '#') continue;
        const fp = toFingerprint(word) catch {
            std.debug.print("qpk trust: {s} line {d} does not start with the fingerprint of a key (SHA256:...)\n", .{ REVOKED_KEYS_FILE_NAME, line_no });
            return error.InvalidRevokedKeys;
        };
        try out.append(a, fp);
    }
    return out.toOwnedSlice(a);
}

fn holdsKey(keys: []const Fingerprint, fp: *const Fingerprint) bool {
    for (keys) |*key| if (std.mem.eql(u8, key, fp)) return true;
    return false;
}

/// The keys that `revoked_keys` must have after `revokeKey`.
const MoreRevoked = struct {
    old: []const Fingerprint,
    added: *const Fingerprint,

    pub fn verify(self: MoreRevoked, a: Allocator, text: []const u8) user_file.CheckError!void {
        const got = parseRevokedKeys(a, text) catch |err| return if (err == error.OutOfMemory) error.OutOfMemory else error.ReadsDifferently;
        defer a.free(got);
        if (got.len != self.old.len + 1) return error.ReadsDifferently;
        for (self.old, got[0..self.old.len]) |*want, *key| if (!std.mem.eql(u8, want, key)) return error.ReadsDifferently;
        if (!std.mem.eql(u8, self.added, &got[self.old.len])) return error.ReadsDifferently;
    }
};

/// Adds a key to `revoked_keys`. Returns false if it was there.
pub fn revokeKey(a: Allocator, home_env: home_env_mod.HomeEnv, fingerprint: []const u8) Error!bool {
    const fp = toFingerprint(fingerprint) catch return error.InvalidTrustOverride;
    const cfg_dir = try home_env_mod.qpkConfigDir(a, home_env);
    defer a.free(cfg_dir);
    var update = try user_file.Update.begin(a, cfg_dir, REVOKED_KEYS_FILE_NAME, MAX_ALLOWED_SIGNERS_BYTES);
    defer update.end();
    const raw = try update.read(a);
    defer if (raw) |r| a.free(r);
    const old = raw orelse "";
    const keys = try parseRevokedKeys(a, old);
    defer a.free(keys);
    if (holdsKey(keys, &fp)) return false;
    const gap: []const u8 = if (old.len == 0 or old[old.len - 1] == '\n') "" else "\n";
    const text = try std.mem.concat(a, u8, &.{ old, gap, &fp, "\n" });
    defer a.free(text);
    update.write(a, text, MoreRevoked{ .old = keys, .added = &fp }) catch |err| return switch (err) {
        error.OutOfMemory => error.OutOfMemory,
        error.IoFailed => error.IoFailed,
        error.ReadsDifferently => error.InvalidRevokedKeys,
        error.TooLarge => error.RevokedKeysFull,
    };
    return true;
}

/// The keys that one parent names for a dependency with `publisher_key:`. They always restrict: the
/// release must have a signature of one of them.
pub const KeyLine = struct {
    /// The parent, for messages.
    by: []u8,
    keys: []SshPublicKeyInfo,
    /// The file with the line is the user's own, a full commit that the user wrote, or from a release with a
    /// trusted signature. Then no question is needed about a publisher that the user does not know.
    trusted: bool,

    pub fn init(a: Allocator, by: []const u8, keys: []const []const u8, trusted: bool) Error!KeyLine {
        const by_d = try a.dupe(u8, by);
        errdefer a.free(by_d);
        var out: std.ArrayListUnmanaged(SshPublicKeyInfo) = .empty;
        errdefer {
            for (out.items) |*key| key.deinit(a);
            out.deinit(a);
        }
        try out.ensureTotalCapacityPrecise(a, keys.len);
        for (keys) |key| out.appendAssumeCapacity(try keyInfo(a, key));
        return .{ .by = by_d, .keys = try out.toOwnedSlice(a), .trusted = trusted };
    }

    pub fn deinit(self: *KeyLine, a: Allocator) void {
        a.free(self.by);
        for (self.keys) |*key| key.deinit(a);
        a.free(self.keys);
    }

    fn find(self: *const KeyLine, signer: *const Fingerprint) ?*const SshPublicKeyInfo {
        for (self.keys) |*key| if (std.mem.eql(u8, key.fingerprint, signer)) return key;
        return null;
    }

    /// Whether the line has a key with this fingerprint.
    pub fn allows(self: *const KeyLine, signer: *const Fingerprint) bool {
        return self.find(signer) != null;
    }

    pub fn eql(self: *const KeyLine, other: *const KeyLine) bool {
        if (self.trusted != other.trusted or self.keys.len != other.keys.len or !std.mem.eql(u8, self.by, other.by)) return false;
        for (self.keys, other.keys) |*x, *y| if (!std.mem.eql(u8, x.fingerprint, y.fingerprint)) return false;
        return true;
    }
};

/// The GitHub owner whose release `dep` takes, or null if no version chooses a release.
fn releaseOwner(dep: *const manifest.DepSpec) ?[]const u8 {
    if (!dep.takesRelease()) return null;
    const address = (if (dep.source == .git) dep.url else dep.repo) orelse return null;
    const slug = manifest.extractGithubSlug(address) orelse address;
    return slug[0 .. std.mem.indexOfScalar(u8, slug, '/') orelse return null];
}

/// Names for `dep` the keys that the user trusts for its publisher, in place of what it named before. Nothing
/// changes for a publisher that `entries` does not have.
pub fn nameTrustedKeys(a: Allocator, dep: *manifest.DepSpec, entries: []const AllowedSignerEntry) Allocator.Error!void {
    const owner = releaseOwner(dep) orelse return;
    var keys: std.ArrayListUnmanaged([]u8) = .empty;
    errdefer {
        for (keys.items) |key| a.free(key);
        keys.deinit(a);
    }
    for (entries) |*entry| {
        if (!std.ascii.eqlIgnoreCase(entry.owner, owner)) continue;
        try keys.ensureUnusedCapacity(a, 1);
        keys.appendAssumeCapacity(try entry.canonicalKeyAlloc(a));
    }
    if (keys.items.len == 0) return;
    for (dep.publisher_keys.items) |key| a.free(key);
    dep.publisher_keys.deinit(a);
    dep.publisher_keys = keys;
}

/// Whether a release with this dependency leaves it open who signs it: a version chooses a package of another
/// publisher, and no key is named. qpk has the key of `quicksilver-ai` from the start.
pub fn needsNamedKey(dep: *const manifest.DepSpec, own_repo: []const u8) bool {
    if (dep.publisher_keys.items.len > 0) return false;
    const owner = releaseOwner(dep) orelse return false;
    const own = own_repo[0 .. std.mem.indexOfScalar(u8, own_repo, '/') orelse own_repo.len];
    return !std.ascii.eqlIgnoreCase(owner, own) and !std.ascii.eqlIgnoreCase(owner, OFFICIAL_OWNER);
}

/// The parts of `<type> <base64>`.
fn keyInfo(a: Allocator, key: []const u8) Error!SshPublicKeyInfo {
    const space = std.mem.indexOfScalar(u8, key, ' ') orelse return error.InvalidSshKey;
    const fingerprint = try computeSshKeyFingerprintAlloc(a, key[0..space], key[space + 1 ..]);
    errdefer a.free(fingerprint);
    const key_type = try a.dupe(u8, key[0..space]);
    errdefer a.free(key_type);
    const key_blob = try a.dupe(u8, key[space + 1 ..]);
    errdefer a.free(key_blob);
    return .{ .key_type = key_type, .key_blob = key_blob, .canonical_line = try a.dupe(u8, key), .fingerprint = fingerprint };
}

/// Says that the signer of a release does not satisfy every parent, with the keys that each one names.
pub fn printRefusedSigner(repo_slug: []const u8, signer: ?*const Fingerprint, lines: []const KeyLine) void {
    if (signer) |fp| {
        std.debug.print("qpk: refusing the release of '{s}': it is signed with the key {s}, which is not allowed here\n", .{ repo_slug, fp });
    } else std.debug.print("qpk: refusing the release of '{s}': it has no valid signature, and a package asks for one\n", .{repo_slug});
    for (lines) |*line| {
        std.debug.print("  '{s}' allows ", .{manifest.displayFrom(line.by)});
        for (line.keys, 0..) |*key, i| std.debug.print("{s}{s}", .{ if (i > 0) ", " else "", key.fingerprint });
        std.debug.print("\n", .{});
    }
    std.debug.print("  If the publisher has a new key, compare it with an independent source and change `publisher_key:`, or use a newer version of the package that names it.\n", .{});
}

/// Checks the signature of a release against what its parents and the user say about single keys. Null if
/// nobody says anything; what qpk knows about the publisher is then the only rule (`verifyKnownPublisher`).
pub fn checkReleaseSigner(
    a: Allocator,
    io: std.Io,
    owner: []const u8,
    repo_slug: []const u8,
    home_env: home_env_mod.HomeEnv,
    lines: []const KeyLine,
    sums_body: []const u8,
    sig_bytes_opt: ?[]const u8,
    tool_env: tools.EnvLookup,
) Error!?Fingerprint {
    const revoked = try loadRevokedKeys(a, home_env);
    defer a.free(revoked);
    if (lines.len == 0 and (revoked.len == 0 or sig_bytes_opt == null)) return null;

    var signer: ?Fingerprint = null;
    if (sig_bytes_opt) |sig| if (isSshSignatureArmored(sig)) {
        if (!try tools.isToolAvailable(a, .ssh_keygen_verify, tool_env)) {
            std.debug.print("qpk: ssh-keygen (OpenSSH >= 8.2) is required to check who signed the release of '{s}'; install openssh-client\n", .{repo_slug});
            return error.SshKeygenNotFound;
        }
        if (try checkNovalidateFingerprintAlloc(a, io, sums_body, sig, tool_env)) |fp| {
            defer a.free(fp);
            signer = try toFingerprint(fp);
        }
    };
    if (signer) |*fp| if (holdsKey(revoked, fp)) {
        std.debug.print("qpk: refusing the release of '{s}': it is signed with the key {s}, which you revoked ({s}). Use a version that is signed with another key\n", .{ repo_slug, fp, REVOKED_KEYS_FILE_NAME });
        return error.RevokedKey;
    };
    if (lines.len == 0) return signer;

    const fp = signer orelse {
        printRefusedSigner(repo_slug, null, lines);
        return error.KeyNotAllowed;
    };
    for (lines) |*line| {
        const key = line.find(&fp) orelse {
            printRefusedSigner(repo_slug, &fp, lines);
            return error.KeyNotAllowed;
        };
        const only: [1]AllowedSignerEntry = .{.{ .owner = @constCast(owner), .key_type = key.key_type, .key_blob = key.key_blob }};
        if (!try verifyWithSingleOwnerAllowedSigners(a, io, owner, &only, sums_body, sig_bytes_opt.?, tool_env)) {
            printRefusedSigner(repo_slug, null, lines);
            return error.KeyNotAllowed;
        }
    }
    return fp;
}

fn parseFingerprintFromKeygenLine(line: []const u8) ?[]const u8 {
    // `ssh-keygen -lf` prints: `<bits> SHA256:<base64> <comment> (<TYPE>)`
    // `ssh-keygen -Y check-novalidate` prints: `Good "qpk-release" signature with <TYPE> key SHA256:<base64>`
    var toks = std.mem.tokenizeAny(u8, line, " \t\r\n");
    while (toks.next()) |tok| {
        if (isValidSshSha256Fingerprint(tok)) return tok;
    }
    return null;
}

/// Parses a single OpenSSH public key line (`<keytype> <base64>[ <comment>]`), validates it
/// through `ssh-keygen -lf`, and returns canonical `<keytype> <base64>` + `SHA256:<base64>`,
/// or `null` if the input is not a valid supported SSH public key.
pub fn tryParseAndFingerprintSshPubKeyAlloc(
    a: Allocator,
    io: std.Io,
    raw_key_text: []const u8,
    tool_env: tools.EnvLookup,
) Error!?SshPublicKeyInfo {
    var found_line: ?[]const u8 = null;
    var it = std.mem.splitScalar(u8, raw_key_text, '\n');
    while (it.next()) |ln| {
        const t = std.mem.trim(u8, ln, " \t\r");
        if (t.len == 0 or t[0] == '#') continue;
        if (found_line != null) return null;
        found_line = t;
    }
    const line = found_line orelse return null;
    var toks = std.mem.tokenizeAny(u8, line, " \t");
    const kt = toks.next() orelse return null;
    const kb = toks.next() orelse return null;
    if (!isSupportedSshKeyType(kt) or !isBase64Blob(kb)) return null;

    const canonical = try std.fmt.allocPrint(a, "{s} {s}", .{ kt, kb });
    errdefer a.free(canonical);

    const tmp_dir_z = fsopen.makeTempDir(a, "/tmp", "qpk-sshfp-") catch |err| switch (err) {
        fsopen.Error.OutOfMemory => return error.OutOfMemory,
        else => return error.IoFailed,
    };
    defer a.free(tmp_dir_z);
    defer fsopen.deleteRelTreeBestEffort(a, tmp_dir_z);

    var td = store.Dir.openPath(a, tmp_dir_z) catch return error.IoFailed;
    defer td.close();
    const pub_line_nl = try std.fmt.allocPrint(a, "{s}\n", .{canonical});
    defer a.free(pub_line_nl);
    fsopen.replaceFile(a, td.fd, "key.pub", pub_line_nl, .{ .source = .project, .max_bytes = 0 }) catch return error.IoFailed;
    const pub_path = try std.fmt.allocPrint(a, "{s}/key.pub", .{tmp_dir_z});
    defer a.free(pub_path);

    var res = tools.run(a, io, .ssh_keygen_verify, .{
        .tool_args = &.{ "-lf", pub_path },
        .env_lookup = tool_env,
    }) catch |err| switch (err) {
        tools.Error.OutOfMemory => return error.OutOfMemory,
        tools.Error.ToolNotFound => return error.SshKeygenNotFound,
        else => return error.SshKeygenFailed,
    };
    defer res.deinit(a);
    if (res.status != .exited or res.status.exited != 0) {
        a.free(canonical);
        return null;
    }
    const fp_slice = parseFingerprintFromKeygenLine(res.stdout) orelse {
        a.free(canonical);
        return null;
    };

    const kt_dup = try a.dupe(u8, kt);
    errdefer a.free(kt_dup);
    const kb_dup = try a.dupe(u8, kb);
    errdefer a.free(kb_dup);
    const fp_dup = try a.dupe(u8, fp_slice);
    return .{
        .key_type = kt_dup,
        .key_blob = kb_dup,
        .canonical_line = canonical,
        .fingerprint = fp_dup,
    };
}

/// Parses a single OpenSSH public key line (`<keytype> <base64>[ <comment>]`), validates it
/// through `ssh-keygen -lf`, and returns canonical `<keytype> <base64>` + `SHA256:<base64>`.
pub fn canonicalizeAndFingerprintSshPubKeyAlloc(
    a: Allocator,
    io: std.Io,
    raw_key_text: []const u8,
    tool_env: tools.EnvLookup,
) Error!SshPublicKeyInfo {
    return (try tryParseAndFingerprintSshPubKeyAlloc(a, io, raw_key_text, tool_env)) orelse return error.InvalidSshKey;
}

fn readRegularFileAlloc(a: Allocator, path: []const u8, max_bytes: usize) Error![]u8 {
    const parent = std.fs.path.dirname(path) orelse ".";
    const base = std.fs.path.basename(path);
    var pdir = store.Dir.openPath(a, parent) catch return error.IoFailed;
    defer pdir.close();
    return fsopen.readAlloc(a, pdir.fd, base, .{
        .source = .project,
        .max_bytes = max_bytes,
    }) catch |err| switch (err) {
        fsopen.Error.OutOfMemory => return error.OutOfMemory,
        else => return error.IoFailed,
    };
}

/// Refuses a signing key file that is not an OpenSSH key (private or `.pub`), or a private key that
/// other users can read. `ssh-keygen` refuses the latter too, but only when it signs.
pub fn checkSigningKeyFile(a: Allocator, key_path: []const u8) Error!void {
    var parent = store.Dir.openPath(a, std.fs.path.dirname(key_path) orelse ".") catch return error.IoFailed;
    defer parent.close();
    const max_bytes = 64 * 1024;
    var file = fsopen.openFile(a, parent.fd, std.fs.path.basename(key_path), .{
        .source = .project,
        .max_bytes = max_bytes,
    }) catch |err| switch (err) {
        fsopen.Error.OutOfMemory => return error.OutOfMemory,
        else => return error.IoFailed,
    };
    defer file.close();
    const bytes = fsopen.readFdAlloc(a, file.fd, max_bytes) catch |err| switch (err) {
        fsopen.Error.OutOfMemory => return error.OutOfMemory,
        else => return error.IoFailed,
    };
    defer a.free(bytes);
    const trimmed = std.mem.trimStart(u8, bytes, " \t\r\n");
    if (std.mem.startsWith(u8, trimmed, "-----BEGIN OPENSSH PRIVATE KEY-----")) {
        if (file.mode & 0o077 != 0) return error.KeyFileReadableByOthers;
        return;
    }
    var toks = std.mem.tokenizeAny(u8, trimmed, " \t\r\n");
    if (toks.next()) |first| {
        if (isSupportedSshKeyType(first)) return;
    }
    return error.InvalidSshKey;
}

/// Derives the canonical SSH public key (`<keytype> <base64>`) for `key_path` (either a `.pub`
/// file for `ssh-agent` signing or an SSH private key file).
pub fn deriveSshPublicKeyFromSigningKeyAlloc(
    a: Allocator,
    io: std.Io,
    key_path: []const u8,
    tool_env: tools.EnvLookup,
) Error!SshPublicKeyInfo {
    const bytes = try readRegularFileAlloc(a, key_path, 64 * 1024);
    defer a.free(bytes);
    const trimmed = std.mem.trimStart(u8, bytes, " \t\r\n");
    var toks = std.mem.tokenizeAny(u8, trimmed, " \t\r\n");
    if (toks.next()) |first| {
        if (isSupportedSshKeyType(first)) {
            return try canonicalizeAndFingerprintSshPubKeyAlloc(a, io, bytes, tool_env);
        }
    }

    // Private key: prefer `ssh-keygen -y -f <key_path>`; fall back to sibling `<key_path>.pub`
    // (for passphrase-protected keys unlocked in ssh-agent where `-y` would fail non-interactively).
    var res = tools.run(a, io, .ssh_keygen_sign, .{
        .tool_args = &.{ "-y", "-f", key_path },
        .env_lookup = tool_env,
    }) catch |err| switch (err) {
        tools.Error.OutOfMemory => return error.OutOfMemory,
        tools.Error.ToolNotFound => return error.SshKeygenNotFound,
        else => return error.SshKeygenFailed,
    };
    defer res.deinit(a);
    if (res.status == .exited and res.status.exited == 0 and res.stdout.len > 0) {
        return try canonicalizeAndFingerprintSshPubKeyAlloc(a, io, res.stdout, tool_env);
    }

    const sib_pub = try std.fmt.allocPrint(a, "{s}.pub", .{key_path});
    defer a.free(sib_pub);
    const sib_bytes = readRegularFileAlloc(a, sib_pub, 64 * 1024) catch return error.SshKeygenFailed;
    defer a.free(sib_bytes);
    return try canonicalizeAndFingerprintSshPubKeyAlloc(a, io, sib_bytes, tool_env);
}

/// The armored SSH signature of `text`. A signature is valid only in its `namespace`.
pub fn signTextAlloc(
    a: Allocator,
    io: std.Io,
    key_path: []const u8,
    namespace: []const u8,
    text: []const u8,
    tool_env: tools.EnvLookup,
) Error![]u8 {
    var res = tools.run(a, io, .ssh_keygen_sign, .{
        .tool_args = &.{ "-Y", "sign", "-f", key_path, "-n", namespace },
        .stdin_data = text,
        .env_lookup = tool_env,
    }) catch |err| switch (err) {
        tools.Error.OutOfMemory => return error.OutOfMemory,
        tools.Error.ToolNotFound => return error.SshKeygenNotFound,
        else => return error.SshKeygenFailed,
    };
    defer res.deinit(a);
    if (res.status != .exited or res.status.exited != 0 or !isSshSignatureArmored(res.stdout)) {
        std.debug.print("qpk: ssh-keygen -Y sign failed: {s}\n", .{std.mem.trim(u8, res.stderr, " \t\r\n")});
        return error.SshKeygenFailed;
    }
    return a.dupe(u8, res.stdout);
}

/// Signs `sums_body` with `ssh-keygen -Y sign -n qpk-release`, atomically writes the
/// armored SSH signature to `sig_path`, and immediately self-verifies it against `pub_info`.
pub fn signAndSelfVerifySumsSsh(
    a: Allocator,
    io: std.Io,
    key_path: []const u8,
    pub_info: *const SshPublicKeyInfo,
    sums_path: []const u8,
    sums_body: []const u8,
    sig_path: []const u8,
    tool_env: tools.EnvLookup,
) Error!void {
    _ = sums_path;
    const sig = try signTextAlloc(a, io, key_path, SSH_SIGN_NAMESPACE, sums_body, tool_env);
    defer a.free(sig);

    const sig_parent = std.fs.path.dirname(sig_path) orelse ".";
    const sig_base = std.fs.path.basename(sig_path);
    var sig_dir = store.Dir.openPath(a, sig_parent) catch return error.IoFailed;
    defer sig_dir.close();
    fsopen.replaceFile(a, sig_dir.fd, sig_base, sig, .{ .source = .project, .max_bytes = 0 }) catch |err| switch (err) {
        fsopen.Error.OutOfMemory => return error.OutOfMemory,
        else => return error.IoFailed,
    };

    // Self-verify against a temp single-entry allowed_signers containing `release.pub`.
    const tmp_dir_z = fsopen.makeTempDir(a, "/tmp", "qpk-sshself-") catch |err| switch (err) {
        fsopen.Error.OutOfMemory => return error.OutOfMemory,
        else => return error.IoFailed,
    };
    defer a.free(tmp_dir_z);
    defer fsopen.deleteRelTreeBestEffort(a, tmp_dir_z);
    var td = store.Dir.openPath(a, tmp_dir_z) catch return error.IoFailed;
    defer td.close();
    const as_line = try std.fmt.allocPrint(a, "publisher {s}\n", .{pub_info.canonical_line});
    defer a.free(as_line);
    fsopen.replaceFile(a, td.fd, "allowed_signers", as_line, .{ .source = .project, .max_bytes = 0 }) catch return error.IoFailed;
    const as_path = try std.fmt.allocPrint(a, "{s}/allowed_signers", .{tmp_dir_z});
    defer a.free(as_path);

    var ver_res = tools.run(a, io, .ssh_keygen_verify, .{
        .tool_args = &.{ "-Y", "verify", "-f", as_path, "-I", "publisher", "-n", SSH_SIGN_NAMESPACE, "-s", sig_path },
        .stdin_data = sums_body,
        .env_lookup = tool_env,
    }) catch |err| switch (err) {
        tools.Error.OutOfMemory => return error.OutOfMemory,
        tools.Error.ToolNotFound => return error.SshKeygenNotFound,
        else => return error.SshKeygenFailed,
    };
    defer ver_res.deinit(a);
    if (ver_res.status != .exited or ver_res.status.exited != 0) {
        std.debug.print("qpk publish: SSH signature self-verification against release.pub failed: {s}\n", .{std.mem.trim(u8, ver_res.stderr, " \t\r\n")});
        return error.SshKeygenFailed;
    }
}

/// Adds `<publisher> <key>` (file path or inline OpenSSH public key line) to `allowed_signers`.
pub fn addTrustedPublisher(
    a: Allocator,
    io: std.Io,
    home_env: home_env_mod.HomeEnv,
    publisher_raw: []const u8,
    key_input: []const u8,
    tool_env: tools.EnvLookup,
) Error!AddResult {
    const owner = try normalizePublisherAlloc(a, publisher_raw);
    errdefer a.free(owner);

    const key_text: []u8 = blk_k: {
        var toks = std.mem.tokenizeAny(u8, std.mem.trim(u8, key_input, " \t\r\n"), " \t");
        if (toks.next()) |first| {
            if (isSupportedSshKeyType(first)) {
                break :blk_k try a.dupe(u8, key_input);
            }
        }
        break :blk_k try readRegularFileAlloc(a, key_input, 64 * 1024);
    };
    defer a.free(key_text);

    var info = try canonicalizeAndFingerprintSshPubKeyAlloc(a, io, key_text, tool_env);
    defer info.deinit(a);

    const cfg_dir = try home_env_mod.qpkConfigDir(a, home_env);
    defer a.free(cfg_dir);
    var update = try user_file.Update.begin(a, cfg_dir, ALLOWED_SIGNERS_FILE_NAME, MAX_ALLOWED_SIGNERS_BYTES);
    defer update.end();
    const raw = try update.read(a);
    defer if (raw) |r| a.free(r);
    const existing = try parseAllowedSigners(a, raw orelse "");
    defer freeEntries(a, existing);

    const new: AllowedSignerEntry = .{ .owner = owner, .key_type = info.key_type, .key_blob = info.key_blob };
    for (existing) |e| {
        if (sameEntry(e, new)) {
            const kt = try a.dupe(u8, info.key_type);
            errdefer a.free(kt);
            const fp = try a.dupe(u8, info.fingerprint);
            return .{
                .added = false,
                .owner = owner,
                .key_type = kt,
                .fingerprint = fp,
            };
        }
    }

    try writeAllowedSigners(a, &update, raw orelse "", .{ .existing = existing, .removed = &.{}, .added = new });

    const kt = try a.dupe(u8, info.key_type);
    errdefer a.free(kt);
    const fp = try a.dupe(u8, info.fingerprint);
    return .{
        .added = true,
        .owner = owner,
        .key_type = kt,
        .fingerprint = fp,
    };
}

pub fn listTrustedPublishers(
    a: Allocator,
    io: std.Io,
    home_env: home_env_mod.HomeEnv,
    tool_env: tools.EnvLookup,
) Error![]ListedTrustEntry {
    _ = io;
    _ = tool_env;
    const entries = try loadAllowedSigners(a, home_env);
    defer freeEntries(a, entries);

    var out: std.ArrayListUnmanaged(ListedTrustEntry) = .empty;
    errdefer {
        for (out.items) |*e| e.deinit(a);
        out.deinit(a);
    }
    for (entries) |e| {
        const fp_d = try computeSshKeyFingerprintAlloc(a, e.key_type, e.key_blob);
        errdefer a.free(fp_d);
        const owner_d = try a.dupe(u8, e.owner);
        errdefer a.free(owner_d);
        const kt_d = try a.dupe(u8, e.key_type);
        errdefer a.free(kt_d);
        try out.append(a, .{ .owner = owner_d, .key_type = kt_d, .fingerprint = fp_d });
    }
    return try out.toOwnedSlice(a);
}

pub fn removeTrustedPublisher(
    a: Allocator,
    io: std.Io,
    home_env: home_env_mod.HomeEnv,
    publisher_raw: []const u8,
    fingerprint_opt: ?[]const u8,
    tool_env: tools.EnvLookup,
) Error!usize {
    _ = io;
    _ = tool_env;
    const owner = try normalizePublisherAlloc(a, publisher_raw);
    defer a.free(owner);
    if (fingerprint_opt) |fp| {
        if (!isValidSshSha256Fingerprint(fp)) return error.InvalidTrustOverride;
    }

    const cfg_dir = try home_env_mod.qpkConfigDir(a, home_env);
    defer a.free(cfg_dir);
    var update = try user_file.Update.begin(a, cfg_dir, ALLOWED_SIGNERS_FILE_NAME, MAX_ALLOWED_SIGNERS_BYTES);
    defer update.end();
    const raw = try update.read(a);
    defer if (raw) |r| a.free(r);
    const existing = try parseAllowedSigners(a, raw orelse "");
    defer freeEntries(a, existing);

    const drop = try a.alloc(bool, existing.len);
    defer a.free(drop);
    var removed: usize = 0;

    for (existing, drop) |e, *should_remove| {
        should_remove.* = false;
        if (std.mem.eql(u8, e.owner, owner)) {
            if (fingerprint_opt) |want_fp| {
                const fp = try computeSshKeyFingerprintAlloc(a, e.key_type, e.key_blob);
                defer a.free(fp);
                if (std.mem.eql(u8, fp, want_fp)) should_remove.* = true;
            } else {
                should_remove.* = true;
            }
        }
        if (should_remove.*) removed += 1;
    }
    if (fingerprint_opt != null and removed == 0) {
        return error.TrustedKeyNotFound;
    }
    if (removed > 0) try writeAllowedSigners(a, &update, raw orelse "", .{ .existing = existing, .removed = drop, .added = null });
    return removed;
}

pub fn parseYesNoAnswer(raw_line: []const u8) bool {
    const trimmed = std.mem.trim(u8, raw_line, " \t\r\n");
    return std.ascii.eqlIgnoreCase(trimmed, "y") or std.ascii.eqlIgnoreCase(trimmed, "yes");
}

pub fn promptTrustPublisher(
    r: *std.Io.Reader,
    w: *std.Io.Writer,
    is_tty: bool,
    owner: []const u8,
    repo_slug: []const u8,
    key_type: []const u8,
    fingerprint: []const u8,
) !bool {
    if (!is_tty) return false;
    try w.print(
        "\nqpk: unknown third-party publisher '{s}' ({s})\n" ++
            "  key: {s} {s}\n" ++
            "  note: a key shipped with the release does not prove who the publisher is;\n" ++
            "        compare this fingerprint against an independent source.\n" ++
            "        With y, this publisher can also say which keys may sign the packages that its own packages need.\n" ++
            "Trust publisher '{s}' (key {s})? y installs the ready-built package; N builds from source, nothing is lost [y/N] ",
        .{ owner, repo_slug, key_type, fingerprint, owner, fingerprint },
    );
    try w.flush();
    const raw_line = (try r.takeDelimiter('\n')) orelse return false;
    return parseYesNoAnswer(raw_line);
}

fn promptTrustPublisherOnTty(
    io: std.Io,
    owner: []const u8,
    repo_slug: []const u8,
    key_type: []const u8,
    fingerprint: []const u8,
) !bool {
    if (!quickterm.stdinIsTty() or !quickterm.isTty(std.Io.File.stderr().handle)) return false;
    var in_buf: [256]u8 = undefined;
    var out_buf: [1024]u8 = undefined;
    var stdin_r = std.Io.File.stdin().reader(io, &in_buf);
    var stderr_w = std.Io.File.stderr().writerStreaming(io, &out_buf);
    return promptTrustPublisher(&stdin_r.interface, &stderr_w.interface, true, owner, repo_slug, key_type, fingerprint);
}

fn verifyWithSingleOwnerAllowedSigners(
    a: Allocator,
    io: std.Io,
    owner: []const u8,
    owner_entries: []const AllowedSignerEntry,
    sums_body: []const u8,
    sig_bytes: []const u8,
    tool_env: tools.EnvLookup,
) Error!bool {
    const tmp_dir_z = fsopen.makeTempDir(a, "/tmp", "qpk-sshver-") catch |err| switch (err) {
        fsopen.Error.OutOfMemory => return error.OutOfMemory,
        else => return error.IoFailed,
    };
    defer a.free(tmp_dir_z);
    defer fsopen.deleteRelTreeBestEffort(a, tmp_dir_z);
    var td = store.Dir.openPath(a, tmp_dir_z) catch return error.IoFailed;
    defer td.close();

    const as_text = try serializeAllowedSignersAlloc(a, owner_entries);
    defer a.free(as_text);
    fsopen.replaceFile(a, td.fd, "allowed_signers", as_text, .{ .source = .project, .max_bytes = 0 }) catch return error.IoFailed;
    fsopen.replaceFile(a, td.fd, "SHA256SUMS.sig", sig_bytes, .{ .source = .project, .max_bytes = 0 }) catch return error.IoFailed;

    const as_path = try std.fmt.allocPrint(a, "{s}/allowed_signers", .{tmp_dir_z});
    defer a.free(as_path);
    const sig_path = try std.fmt.allocPrint(a, "{s}/SHA256SUMS.sig", .{tmp_dir_z});
    defer a.free(sig_path);

    var res = tools.run(a, io, .ssh_keygen_verify, .{
        .tool_args = &.{ "-Y", "verify", "-f", as_path, "-I", owner, "-n", SSH_SIGN_NAMESPACE, "-s", sig_path },
        .stdin_data = sums_body,
        .env_lookup = tool_env,
    }) catch |err| switch (err) {
        tools.Error.OutOfMemory => return error.OutOfMemory,
        tools.Error.ToolNotFound => return error.SshKeygenNotFound,
        else => return error.SshKeygenFailed,
    };
    defer res.deinit(a);
    return res.status == .exited and res.status.exited == 0;
}

fn checkNovalidateFingerprintAlloc(
    a: Allocator,
    io: std.Io,
    sums_body: []const u8,
    sig_bytes: []const u8,
    tool_env: tools.EnvLookup,
) Error!?[]u8 {
    const tmp_dir_z = fsopen.makeTempDir(a, "/tmp", "qpk-sshchk-") catch |err| switch (err) {
        fsopen.Error.OutOfMemory => return error.OutOfMemory,
        else => return error.IoFailed,
    };
    defer a.free(tmp_dir_z);
    defer fsopen.deleteRelTreeBestEffort(a, tmp_dir_z);
    var td = store.Dir.openPath(a, tmp_dir_z) catch return error.IoFailed;
    defer td.close();
    fsopen.replaceFile(a, td.fd, "SHA256SUMS.sig", sig_bytes, .{ .source = .project, .max_bytes = 0 }) catch return error.IoFailed;
    const sig_path = try std.fmt.allocPrint(a, "{s}/SHA256SUMS.sig", .{tmp_dir_z});
    defer a.free(sig_path);

    var res = tools.run(a, io, .ssh_keygen_verify, .{
        .tool_args = &.{ "-Y", "check-novalidate", "-n", SSH_SIGN_NAMESPACE, "-s", sig_path },
        .stdin_data = sums_body,
        .env_lookup = tool_env,
    }) catch |err| switch (err) {
        tools.Error.OutOfMemory => return error.OutOfMemory,
        tools.Error.ToolNotFound => return error.SshKeygenNotFound,
        else => return error.SshKeygenFailed,
    };
    defer res.deinit(a);
    if (res.status != .exited or res.status.exited != 0) return null;
    const fp = parseFingerprintFromKeygenLine(res.stdout) orelse return null;
    return try a.dupe(u8, fp);
}

fn formatTrustedFingerprintsAlloc(
    a: Allocator,
    io: std.Io,
    owner_entries: []const AllowedSignerEntry,
    tool_env: tools.EnvLookup,
) Error![]u8 {
    _ = io;
    _ = tool_env;
    var buf: std.ArrayListUnmanaged(u8) = .empty;
    errdefer buf.deinit(a);
    for (owner_entries, 0..) |e, idx| {
        if (idx > 0) try buf.appendSlice(a, ", ");
        const fp = try computeSshKeyFingerprintAlloc(a, e.key_type, e.key_blob);
        defer a.free(fp);
        try buf.appendSlice(a, fp);
    }
    return try buf.toOwnedSlice(a);
}

fn hasCliTrustOverrideForOwner(overrides: []const TrustPublisherOverride, owner: []const u8) bool {
    for (overrides) |ov| {
        if (std.mem.eql(u8, ov.owner, owner)) return true;
    }
    return false;
}

fn matchesCliTrustOverride(overrides: []const TrustPublisherOverride, owner: []const u8, fingerprint: []const u8) bool {
    for (overrides) |ov| {
        if (std.mem.eql(u8, ov.owner, owner) and std.mem.eql(u8, ov.fingerprint, fingerprint)) return true;
    }
    return false;
}

fn formatCliTrustOverridesForOwnerAlloc(a: Allocator, overrides: []const TrustPublisherOverride, owner: []const u8) Allocator.Error![]u8 {
    var buf: std.ArrayListUnmanaged(u8) = .empty;
    errdefer buf.deinit(a);
    var count: usize = 0;
    for (overrides) |ov| {
        if (!std.mem.eql(u8, ov.owner, owner)) continue;
        if (count > 0) try buf.appendSlice(a, ", ");
        try buf.appendSlice(a, ov.fingerprint);
        count += 1;
    }
    return try buf.toOwnedSlice(a);
}

/// Verifies `SHA256SUMS.sig` with the keys in `trusted`, which are all of one publisher. A missing or
/// wrong signature always fails closed. `advice` ends every such message.
fn verifyKnownPublisher(
    a: Allocator,
    io: std.Io,
    trusted: []const AllowedSignerEntry,
    repo_slug: []const u8,
    advice: []const u8,
    sums_body: []const u8,
    sums_map: *const std.StringArrayHashMapUnmanaged([64]u8),
    sig_bytes_opt: ?[]const u8,
    rel_pub_bytes_opt: ?[]const u8,
    tool_env: tools.EnvLookup,
) Error!VerifyOutcome {
    const owner = trusted[0].owner;
    if (!try tools.isToolAvailable(a, .ssh_keygen_verify, tool_env)) {
        std.debug.print(
            "qpk: ssh-keygen (OpenSSH >= 8.2) is required to verify signed releases for trusted publisher '{s}'; install openssh-client\n",
            .{owner},
        );
        return .failed_closed;
    }
    const trusted_fps = try formatTrustedFingerprintsAlloc(a, io, trusted, tool_env);
    defer a.free(trusted_fps);

    const sig_bytes = sig_bytes_opt orelse {
        std.debug.print(
            "qpk: refusing release for '{s}': missing SHA256SUMS.sig (trusted publisher '{s}' expects {s}). {s}\n",
            .{ repo_slug, owner, trusted_fps, advice },
        );
        return .failed_closed;
    };
    if (!isSshSignatureArmored(sig_bytes)) {
        std.debug.print(
            "qpk: refusing release for '{s}': SHA256SUMS.sig is not an SSH signature (trusted publisher '{s}' expects {s}). {s}\n",
            .{ repo_slug, owner, trusted_fps, advice },
        );
        return .failed_closed;
    }
    if (try verifyWithSingleOwnerAllowedSigners(a, io, owner, trusted, sums_body, sig_bytes, tool_env)) {
        if (rel_pub_bytes_opt) |rpub| {
            if (sums_map.get("release.pub")) |want_sha| {
                const got_sha = fsopen.sha256BytesHex(rpub);
                if (!std.ascii.eqlIgnoreCase(&got_sha, &want_sha)) {
                    std.debug.print("qpk: refusing release for '{s}': signed release.pub digest mismatch. {s}\n", .{ repo_slug, advice });
                    return .failed_closed;
                }
            }
        }
        return .verified;
    }

    const incoming_fp_opt = try checkNovalidateFingerprintAlloc(a, io, sums_body, sig_bytes, tool_env);
    defer if (incoming_fp_opt) |fp| a.free(fp);
    if (incoming_fp_opt) |inc_fp| {
        std.debug.print(
            "qpk: refusing release for '{s}': publisher '{s}' signed with unrecognized key {s} (trusted: {s}). {s}\n",
            .{ repo_slug, owner, inc_fp, trusted_fps, advice },
        );
    } else {
        std.debug.print(
            "qpk: refusing release for '{s}': SHA256SUMS.sig verification failed for trusted publisher '{s}' (trusted: {s}). {s}\n",
            .{ repo_slug, owner, trusted_fps, advice },
        );
    }
    return .failed_closed;
}

/// Verifies a `quicksilver-ai/*` release with `keys`, which are `OFFICIAL_KEYS` outside unit tests.
/// The releases before qpk 0.7.0 have only an OpenSSL signature (`release.pem`) and are refused.
pub fn verifyOfficialRelease(
    a: Allocator,
    io: std.Io,
    keys: []const AllowedSignerEntry,
    repo_slug: []const u8,
    sums_body: []const u8,
    sums_map: *const std.StringArrayHashMapUnmanaged([64]u8),
    sig_bytes_opt: ?[]const u8,
    tool_env: tools.EnvLookup,
) Error!VerifyOutcome {
    const update = "https://github.com/quicksilver-ai/quicksilver/blob/main/packages/quickpack/README.md#install";
    const advice = if (sig_bytes_opt) |sig|
        (if (isSshSignatureArmored(sig))
            "If quicksilver-ai has a new key, this qpk is too old for it: run the installer again: " ++ update
        else
            "This release has only the old OpenSSL signature (release.pem), which qpk no longer accepts: use a newer release. For qpk itself, run the installer again: " ++ update)
    else
        "Every release of quicksilver-ai is signed, so do not use this one";
    return verifyKnownPublisher(a, io, keys, repo_slug, advice, sums_body, sums_map, sig_bytes_opt, null, tool_env);
}

/// Verifies a third-party GitHub release using Git-style SSH signing (`allowed_signers` +
/// `release.pub` + `SSHSIG` `SHA256SUMS.sig`, namespace `qpk-release`).
///
/// Follows review rules 1–5 strictly:
/// - Known publisher (in `allowed_signers` or `--trust-publisher`): ALWAYS fails closed,
///   naming both trusted and incoming fingerprints plus safe key-rotation commands
///   (`qpk trust add <publisher> <key>`, or `qpk trust remove <publisher> --fingerprint <SHA256:...>`
///   if revoking a compromised key).
/// - Unknown publisher:
///   - Unsigned or unverifiable signature -> notice + `.untrusted_fallback` (no prompt;
///     fails closed only if `--trust-publisher` was explicitly passed for this owner).
///   - Valid SSH signature matching `release.pub`:
///     - `--trust-publisher <owner>=<fp>`: verifies exact fingerprint match (no disk write).
///     - Interactive TTY: prompts with exact wording; `y` stores in `allowed_signers` and
///       verifies; `N` falls back to source.
///     - Non-TTY: prints fingerprint + hint and falls back to source (D3 pinned source archive).
pub fn verifyThirdPartySshRelease(
    a: Allocator,
    io: std.Io,
    owner_raw: []const u8,
    repo_slug: []const u8,
    home_env: home_env_mod.HomeEnv,
    trust_overrides: []const TrustPublisherOverride,
    wants_prebuilt: bool,
    allow_tty_prompt: bool,
    sums_body: []const u8,
    sums_map: *const std.StringArrayHashMapUnmanaged([64]u8),
    sig_bytes_opt: ?[]const u8,
    rel_pub_bytes_opt: ?[]const u8,
    tool_env: tools.EnvLookup,
) Error!VerifyOutcome {
    const owner = try normalizePublisherAlloc(a, owner_raw);
    defer a.free(owner);

    const all_entries = try loadAllowedSigners(a, home_env);
    defer freeEntries(a, all_entries);

    var owner_entries: std.ArrayListUnmanaged(AllowedSignerEntry) = .empty;
    defer owner_entries.deinit(a);
    for (all_entries) |e| {
        if (std.mem.eql(u8, e.owner, owner)) {
            try owner_entries.append(a, e);
        }
    }
    const has_cli_override = hasCliTrustOverrideForOwner(trust_overrides, owner);

    // ── Branch A: KNOWN publisher in allowed_signers -> ALWAYS fail closed (ready-built OR source) ──
    if (owner_entries.items.len > 0) {
        const advice = try std.fmt.allocPrint(
            a,
            "After verifying a key rotation out-of-band, run {f} (keeps earlier keys for older releases; revoke a compromised key with {f})",
            .{ process_scope.here(&.{.{ .id = .trust_add, .args = &.{ owner, "<key>" } }}), process_scope.here(&.{.{ .id = .trust_remove, .args = &.{ owner, "--fingerprint", "<SHA256:...>" } }}) },
        );
        defer a.free(advice);
        return verifyKnownPublisher(a, io, owner_entries.items, repo_slug, advice, sums_body, sums_map, sig_bytes_opt, rel_pub_bytes_opt, tool_env);
    }

    // ── Branch B: UNKNOWN publisher (not in allowed_signers) ──
    // Without a pinned key or explicit `--trust-publisher`, a source-only selection proceeds
    // directly to the source archive (which must contain no ready-built binaries) with no prompt.
    if (!has_cli_override and !wants_prebuilt) {
        return .untrusted_fallback;
    }

    const sig_bytes = sig_bytes_opt orelse {
        if (has_cli_override) {
            std.debug.print("qpk: refusing release for '{s}': --trust-publisher specified for '{s}' but release has no SHA256SUMS.sig\n", .{ repo_slug, owner });
            return .failed_closed;
        }
        return .untrusted_fallback;
    };
    const rel_pub_bytes = rel_pub_bytes_opt orelse {
        if (has_cli_override) {
            std.debug.print("qpk: refusing release for '{s}': --trust-publisher specified for '{s}' but release has no release.pub\n", .{ repo_slug, owner });
            return .failed_closed;
        }
        return .untrusted_fallback;
    };
    if (!isSshSignatureArmored(sig_bytes)) {
        if (has_cli_override) {
            std.debug.print("qpk: refusing release for '{s}': SHA256SUMS.sig is not an SSH signature\n", .{repo_slug});
            return .failed_closed;
        }
        return .untrusted_fallback;
    }

    // Verify signed release.pub digest if listed in SHA256SUMS.
    if (sums_map.get("release.pub")) |want_sha| {
        const got_sha = fsopen.sha256BytesHex(rel_pub_bytes);
        if (!std.ascii.eqlIgnoreCase(&got_sha, &want_sha)) {
            if (has_cli_override) {
                std.debug.print("qpk: refusing release for '{s}': release.pub digest mismatch\n", .{repo_slug});
                return .failed_closed;
            }
            std.debug.print("qpk: release.pub digest mismatch for unknown third-party publisher '{s}'; using the source archive\n", .{owner});
            return .untrusted_fallback;
        }
    }

    if (!try tools.isToolAvailable(a, .ssh_keygen_verify, tool_env)) {
        if (has_cli_override) {
            std.debug.print(
                "qpk: ssh-keygen (OpenSSH >= 8.2) is required to verify --trust-publisher for '{s}'; install openssh-client\n",
                .{owner},
            );
            return .failed_closed;
        }
        std.debug.print("qpk: ssh-keygen not found; cannot verify third-party signature for '{s}', using the source archive\n", .{owner});
        return .untrusted_fallback;
    }

    var pub_info = (try tryParseAndFingerprintSshPubKeyAlloc(a, io, rel_pub_bytes, tool_env)) orelse {
        if (has_cli_override) {
            std.debug.print("qpk: refusing release for '{s}': invalid release.pub\n", .{repo_slug});
            return .failed_closed;
        }
        std.debug.print("qpk: invalid release.pub for unknown third-party publisher '{s}'; using the source archive\n", .{owner});
        return .untrusted_fallback;
    };
    defer pub_info.deinit(a);

    // Cryptographically verify SHA256SUMS.sig against release.pub BEFORE trusting or prompting!
    const single_entry = [_]AllowedSignerEntry{.{
        .owner = owner,
        .key_type = pub_info.key_type,
        .key_blob = pub_info.key_blob,
    }};
    const sig_valid = try verifyWithSingleOwnerAllowedSigners(a, io, owner, &single_entry, sums_body, sig_bytes, tool_env);
    if (!sig_valid) {
        if (has_cli_override) {
            std.debug.print("qpk: refusing release for '{s}': SHA256SUMS.sig does not match release.pub ({s})\n", .{ repo_slug, pub_info.fingerprint });
            return .failed_closed;
        }
        std.debug.print("qpk: unverifiable signature for unknown third-party publisher '{s}'; using the source archive\n", .{owner});
        return .untrusted_fallback;
    }

    // Sub-branch B1: explicit --trust-publisher <owner>=SHA256:... (repeatable for key rotation, no disk write)
    if (has_cli_override) {
        if (matchesCliTrustOverride(trust_overrides, owner, pub_info.fingerprint)) {
            return .verified;
        }
        const want_fps = try formatCliTrustOverridesForOwnerAlloc(a, trust_overrides, owner);
        defer a.free(want_fps);
        std.debug.print(
            "qpk: refusing release for '{s}': publisher '{s}' key {s} does not match --trust-publisher {s}\n",
            .{ repo_slug, owner, pub_info.fingerprint, want_fps },
        );
        return .failed_closed;
    }

    // Sub-branch B2: Interactive TTY prompt (only reached after full cryptographic verification)
    if (allow_tty_prompt) {
        const approved = promptTrustPublisherOnTty(io, owner, repo_slug, pub_info.key_type, pub_info.fingerprint) catch return error.IoFailed;
        if (approved) {
            var add_res = try addTrustedPublisher(a, io, home_env, owner, pub_info.canonical_line, tool_env);
            add_res.deinit(a);
            std.debug.print("qpk: trusted '{s}' for this release; its other packages must be signed from the next run on\n", .{owner});
            return .verified;
        }
    }

    // Sub-branch B3: Non-TTY or declined -> never write allowed_signers, build from source.
    std.debug.print(
        "qpk: third-party publisher '{s}' ({s}, key {s}) is not trusted; run {f} or pass `--trust-publisher {s}={s}` to allow ready-built installs (using the source archive)\n",
        .{ owner, repo_slug, pub_info.fingerprint, process_scope.here(&.{.{ .id = .trust_add, .args = &.{ owner, "<key>" } }}), owner, pub_info.fingerprint },
    );
    return .untrusted_fallback;
}

const TEST_KEYS = [_][]const u8{
    "ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAIAABAgMEBQYHCAkKCwwNDg8QERITFBUWFxgZGhscHR4f",
    "ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAIAECAwQFBgcICQoLDA0ODxAREhMUFRYXGBkaGxwdHh8g",
};

test "needsNamedKey: only a version of another publisher leaves the signer open" {
    const a = std.testing.allocator;
    for ([_]struct { []const u8, bool }{
        .{ "github\n    repo: bob/child\n    version: ^1.0.0", true },
        .{ "git\n    url: https://github.com/bob/child.git\n    version: ^1.0.0", true },
        .{ "github\n    repo: Alice/child\n    version: ^1.0.0", false },
        .{ "github\n    repo: Quicksilver-AI/quicksilver\n    version: ^1.0.0", false },
        .{ "github\n    repo: bob/child\n    rev: 0123456789abcdef0123456789abcdef01234567", false },
        .{ "hf\n    repo: bob/child\n    rev: 0123456789abcdef0123456789abcdef01234567", false },
        .{ "github\n    repo: bob/child\n    version: ^1.0.0\n    publisher_key: " ++ TEST_KEYS[0], false },
    }) |row| {
        errdefer std.debug.print("{s}\n", .{row[0]});
        const text = try std.mem.concat(a, u8, &.{ "schema: 2\npackage:\n  name: app\nlibs:\n  child:\n    source: ", row[0], "\n" });
        defer a.free(text);
        var m = try manifest.Manifest.parseFromYaml(a, text);
        defer m.deinit();
        try std.testing.expectEqual(row[1], needsNamedKey(&m.deps.items[0], "alice/tools"));
    }
}

test "error-path: nameTrustedKeys, KeyLine.init, keyInfo, toFingerprint" {
    const runs = try qsgate.run(struct {
        fn body(a: Allocator) !void {
            var dep: manifest.DepSpec = .{ .name = &.{}, .repo = @constCast("Bob/child"), .version = @constCast("^1.0.0") };
            defer {
                for (dep.publisher_keys.items) |key| a.free(key);
                dep.publisher_keys.deinit(a);
            }
            const blobs = .{ TEST_KEYS[0]["ssh-ed25519 ".len..], TEST_KEYS[1]["ssh-ed25519 ".len..] };
            const old: AllowedSignerEntry = .{ .owner = @constCast("bob"), .key_type = @constCast("ssh-ed25519"), .key_blob = @constCast(blobs[0]) };
            const new: AllowedSignerEntry = .{ .owner = @constCast("bob"), .key_type = @constCast("ssh-ed25519"), .key_blob = @constCast(blobs[1]) };
            const other: AllowedSignerEntry = .{ .owner = @constCast("carol"), .key_type = @constCast("ssh-ed25519"), .key_blob = @constCast(blobs[1]) };
            for ([_]struct { []const AllowedSignerEntry, []const []const u8 }{
                .{ &.{old}, TEST_KEYS[0..1] },
                .{ &.{ old, other, new }, TEST_KEYS[0..2] },
                .{ &.{new}, TEST_KEYS[1..2] },
                .{ &.{other}, TEST_KEYS[1..2] },
            }) |row| {
                try nameTrustedKeys(a, &dep, row[0]);
                try std.testing.expectEqual(row[1].len, dep.publisher_keys.items.len);
                for (row[1], dep.publisher_keys.items) |want, got| try std.testing.expectEqualStrings(want, got);
            }

            var line = try KeyLine.init(a, "root:app", dep.publisher_keys.items, true);
            defer line.deinit(a);
            var key = try keyInfo(a, TEST_KEYS[1]);
            defer key.deinit(a);
            try std.testing.expect(line.allows(&try toFingerprint(key.fingerprint)));
            var first = try keyInfo(a, TEST_KEYS[0]);
            defer first.deinit(a);
            try std.testing.expect(!line.allows(&try toFingerprint(first.fingerprint)));
            try std.testing.expectError(error.InvalidSshKey, toFingerprint("SHA256:abc"));
        }
    }.body, .{});
    try std.testing.expect(runs >= 2);
}

test "error-path: revokeKey, loadRevokedKeys, parseRevokedKeys, MoreRevoked.verify" {
    const a = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const home = try tmp.dir.realPathFileAlloc(std.testing.io, ".", a);
    defer a.free(home);
    const runs = try qsgate.run(struct {
        fn body(alloc: Allocator, home_env: home_env_mod.HomeEnv) !void {
            const one = "SHA256:AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA";
            const two = "SHA256:BBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBB";
            for ([_][]const u8{ one, two, one }) |fp| _ = try revokeKey(alloc, home_env, fp);
            try std.testing.expect(!try revokeKey(alloc, home_env, two));
            const keys = try loadRevokedKeys(alloc, home_env);
            defer alloc.free(keys);
            try std.testing.expectEqual(@as(usize, 2), keys.len);
            try std.testing.expect(holdsKey(keys, one[0..50]) and holdsKey(keys, two[0..50]));

            const noted = try parseRevokedKeys(alloc, "# mine\n\n" ++ one ++ "  stolen 2026\r\n");
            defer alloc.free(noted);
            try std.testing.expectEqual(@as(usize, 1), noted.len);

            const want: MoreRevoked = .{ .old = noted, .added = two[0..50] };
            try MoreRevoked.verify(want, alloc, "# mine\n" ++ one ++ "\n" ++ two ++ "\n");
            for ([_][]const u8{ "", one, two ++ "\n" ++ one, one ++ "\n" ++ one, one ++ "\n" ++ two ++ "\n" ++ two, one ++ "\nbob" }) |other| {
                if (MoreRevoked.verify(want, alloc, other)) |_| {
                    return error.TestUnexpectedResult;
                } else |err| if (err != error.ReadsDifferently) return err;
            }
        }
    }.body, .{home_env_mod.HomeEnv{ .home = home }});
    try std.testing.expect(runs >= 2);

    // A key that makes the file too large for its reader is refused, and the old file stays (#2362).
    const cfg = try home_env_mod.qpkConfigDir(a, .{ .home = home });
    defer a.free(cfg);
    var dir = try fsopen.openDir(a, fsopen.CWD, cfg, .{ .source = .home_config, .max_bytes = 0 });
    defer dir.close();
    const full = try a.alloc(u8, MAX_ALLOWED_SIGNERS_BYTES);
    defer a.free(full);
    @memset(full, '#');
    try fsopen.replaceFile(a, dir.fd, REVOKED_KEYS_FILE_NAME, full, .{ .source = .project, .max_bytes = 0 });
    try std.testing.expectError(error.RevokedKeysFull, revokeKey(a, .{ .home = home }, "SHA256:AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"));
    const kept = try loadRevokedKeys(a, .{ .home = home });
    defer a.free(kept);
    try std.testing.expectEqual(@as(usize, 0), kept.len);
    try std.testing.expectError(error.InvalidRevokedKeys, parseRevokedKeys(a, "bob ssh-ed25519 AAAA\n"));
    try std.testing.expectError(error.InvalidTrustOverride, revokeKey(a, .{ .home = home }, "SHA256:short"));
}

test "error-path: checkReleaseSigner" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(root);
    const tool_env: tools.EnvLookup = .{ .path_override = "/usr/bin:/bin:/opt/homebrew/bin:/usr/local/bin" };
    const sums = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa  demo.tar.gz\n";
    try tmp.dir.writeFile(io, .{ .sub_path = "SHA256SUMS", .data = sums });
    const sums_path = try std.fmt.allocPrint(a, "{s}/SHA256SUMS", .{root});
    defer a.free(sums_path);

    var keys: [2]SshPublicKeyInfo = undefined;
    var sigs: [2][]u8 = undefined;
    var made: usize = 0;
    defer for (0..made) |i| {
        keys[i].deinit(a);
        a.free(sigs[i]);
    };
    for ([_][]const u8{ "k1", "k2" }, 0..) |name, i| {
        const path = try std.fmt.allocPrint(a, "{s}/{s}", .{ root, name });
        defer a.free(path);
        const sig_path = try std.fmt.allocPrint(a, "{s}.sig", .{path});
        defer a.free(sig_path);
        var gen = try tools.run(a, io, .ssh_keygen_sign, .{ .tool_args = &.{ "-t", "ed25519", "-N", "", "-f", path }, .env_lookup = tool_env });
        gen.deinit(a);
        keys[i] = try deriveSshPublicKeyFromSigningKeyAlloc(a, io, path, tool_env);
        errdefer keys[i].deinit(a);
        try signAndSelfVerifySumsSsh(a, io, path, &keys[i], sums_path, sums, sig_path, tool_env);
        const sig_name = try std.fmt.allocPrint(a, "{s}.sig", .{name});
        defer a.free(sig_name);
        sigs[i] = try tmp.dir.readFileAlloc(io, sig_name, a, .limited(64 * 1024));
        made += 1;
    }

    var one = try KeyLine.init(a, "one", &.{keys[0].canonical_line}, false);
    defer one.deinit(a);
    var two = try KeyLine.init(a, "two", &.{keys[1].canonical_line}, true);
    defer two.deinit(a);
    var both = try KeyLine.init(a, "both", &.{ keys[1].canonical_line, keys[0].canonical_line }, true);
    defer both.deinit(a);
    const home: home_env_mod.HomeEnv = .{ .home = root };
    const check = struct {
        fn run(alloc: Allocator, he: home_env_mod.HomeEnv, lines: []const KeyLine, body_text: []const u8, sig: ?[]const u8, env: tools.EnvLookup) Error!?Fingerprint {
            return checkReleaseSigner(alloc, std.testing.io, "bob", "bob/child", he, lines, body_text, sig, env);
        }
    }.run;
    // Nobody asks for a key.
    try std.testing.expectEqual(@as(?Fingerprint, null), try check(a, home, &.{}, sums, sigs[0], tool_env));
    for ([_][]const KeyLine{ &.{one}, &.{both}, &.{ one, both }, &.{ both, one } }) |lines| {
        const got = (try check(a, home, lines, sums, sigs[0], tool_env)).?;
        try std.testing.expectEqualStrings(keys[0].fingerprint, &got);
    }
    // Another key, a parent that is not satisfied in both orders, no signature, one of other text, none that can be read.
    for ([_][]const KeyLine{ &.{two}, &.{ one, two }, &.{ two, one } }) |lines| {
        try std.testing.expectError(error.KeyNotAllowed, check(a, home, lines, sums, sigs[0], tool_env));
    }
    try std.testing.expectError(error.KeyNotAllowed, check(a, home, &.{one}, sums, null, tool_env));
    try std.testing.expectError(error.KeyNotAllowed, check(a, home, &.{one}, sums ++ "x", sigs[0], tool_env));
    try std.testing.expectError(error.KeyNotAllowed, check(a, home, &.{one}, sums, "text", tool_env));
    try std.testing.expectError(error.SshKeygenNotFound, check(a, home, &.{one}, sums, sigs[0], .{ .path_override = "/nonexistent" }));

    const runs = try qsgate.run(struct {
        fn body(alloc: Allocator, he: home_env_mod.HomeEnv, line: KeyLine, sig: []const u8, env: tools.EnvLookup) !void {
            try std.testing.expect(try checkReleaseSigner(alloc, std.testing.io, "bob", "bob/child", he, &.{line}, sums, sig, env) != null);
        }
    }.body, .{ home, one, @as([]const u8, sigs[0]), tool_env });
    try std.testing.expect(runs >= 2);

    // A revoked key is refused with and without a line, and only that key.
    try std.testing.expect(try revokeKey(a, home, keys[0].fingerprint));
    try std.testing.expectError(error.RevokedKey, check(a, home, &.{}, sums, sigs[0], tool_env));
    try std.testing.expectError(error.RevokedKey, check(a, home, &.{both}, sums, sigs[0], tool_env));
    try std.testing.expect(try check(a, home, &.{both}, sums, sigs[1], tool_env) != null);
}

test "error-path: AllowedSignerEntry.canonicalKeyAlloc, normalizePublisherAlloc, parseTrustPublisherOverrideAlloc, parseTrustPublisherOverridesAlloc, allowedSignersPathAlloc, parseAllowedSigners, loadAllowedSigners, tryParseAndFingerprintSshPubKeyAlloc, canonicalizeAndFingerprintSshPubKeyAlloc, readRegularFileAlloc, checkSigningKeyFile, deriveSshPublicKeyFromSigningKeyAlloc, signTextAlloc, signAndSelfVerifySumsSsh, addTrustedPublisher, listTrustedPublishers, removeTrustedPublisher, verifyWithSingleOwnerAllowedSigners, checkNovalidateFingerprintAlloc, formatTrustedFingerprintsAlloc, verifyKnownPublisher, verifyOfficialRelease, verifyThirdPartySshRelease" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const tmp_abs = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(tmp_abs);

    const home_env: home_env_mod.HomeEnv = .{ .home = tmp_abs };
    const no_home: home_env_mod.HomeEnv = .{};
    const tool_env: tools.EnvLookup = .{ .path_override = "/usr/bin:/bin:/opt/homebrew/bin:/usr/local/bin" };
    const no_ssh_env: tools.EnvLookup = .{ .path_override = "/nonexistent" };

    // 1. Publisher normalization & allowed_signers parser hardening (review point 2).
    try std.testing.expectError(error.OfficialPublisherReserved, normalizePublisherAlloc(a, "quicksilver-ai"));
    try std.testing.expectError(error.OfficialPublisherReserved, normalizePublisherAlloc(a, "Quicksilver-AI"));
    try std.testing.expectError(error.InvalidPublisherName, normalizePublisherAlloc(a, "*"));
    try std.testing.expectError(error.InvalidPublisherName, normalizePublisherAlloc(a, "a*,b"));
    try std.testing.expectError(error.InvalidPublisherName, normalizePublisherAlloc(a, "!alice"));
    try std.testing.expectError(error.InvalidPublisherName, normalizePublisherAlloc(a, "alice?"));
    {
        const norm = try normalizePublisherAlloc(a, "AliceOrg");
        defer a.free(norm);
        try std.testing.expectEqualStrings("aliceorg", norm);
    }

    // allowed_signers parser must refuse wildcards, options, extra columns, and quicksilver-ai.
    try std.testing.expectError(error.InvalidAllowedSigners, parseAllowedSigners(a, "* ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAIMockKeyData1234567890\n"));
    try std.testing.expectError(error.InvalidAllowedSigners, parseAllowedSigners(a, "alice cert-authority ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAIMockKeyData1234567890\n"));
    try std.testing.expectError(error.InvalidAllowedSigners, parseAllowedSigners(a, "alice namespaces=\"qpk-release\" ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAIMockKeyData1234567890\n"));
    try std.testing.expectError(error.InvalidAllowedSigners, parseAllowedSigners(a, "quicksilver-ai ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAIMockKeyData1234567890\n"));
    try std.testing.expectError(error.InvalidAllowedSigners, parseAllowedSigners(a, "alice ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAIMockKeyData1234567890 extra\n"));
    try std.testing.expectError(error.HomeNotSet, allowedSignersPathAlloc(a, no_home));
    try std.testing.expectError(error.InvalidTrustOverride, parseTrustPublisherOverrideAlloc(a, "alice=not-a-fp"));
    try std.testing.expectError(error.OfficialPublisherReserved, parseTrustPublisherOverrideAlloc(a, "quicksilver-ai=SHA256:AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"));

    // 2. Generate two real Ed25519 SSH keys with ssh-keygen and verify full lifecycle.
    const k1_path = try std.fmt.allocPrint(a, "{s}/id_alice", .{tmp_abs});
    defer a.free(k1_path);
    const k2_path = try std.fmt.allocPrint(a, "{s}/id_other", .{tmp_abs});
    defer a.free(k2_path);
    for ([_][]const u8{ k1_path, k2_path }) |kp| {
        var g = try tools.run(a, io, .ssh_keygen_sign, .{
            .tool_args = &.{ "-t", "ed25519", "-N", "", "-f", kp },
            .env_lookup = tool_env,
        });
        defer g.deinit(a);
        try std.testing.expect(g.status == .exited and g.status.exited == 0);
    }

    try checkSigningKeyFile(a, k1_path);
    var pub1 = try deriveSshPublicKeyFromSigningKeyAlloc(a, io, k1_path, tool_env);
    defer pub1.deinit(a);
    var pub2 = try deriveSshPublicKeyFromSigningKeyAlloc(a, io, k2_path, tool_env);
    defer pub2.deinit(a);
    try std.testing.expect(!std.mem.eql(u8, pub1.fingerprint, pub2.fingerprint));

    const sums_body = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa  demo.tar.gz\n";
    try tmp.dir.writeFile(io, .{ .sub_path = "SHA256SUMS", .data = sums_body });
    const sums_path = try std.fmt.allocPrint(a, "{s}/SHA256SUMS", .{tmp_abs});
    defer a.free(sums_path);
    const sig_path = try std.fmt.allocPrint(a, "{s}/SHA256SUMS.sig", .{tmp_abs});
    defer a.free(sig_path);

    try signAndSelfVerifySumsSsh(a, io, k1_path, &pub1, sums_path, sums_body, sig_path, tool_env);
    const sig1_bytes = try tmp.dir.readFileAlloc(io, "SHA256SUMS.sig", a, .limited(64 * 1024));
    defer a.free(sig1_bytes);

    var empty_sums: std.StringArrayHashMapUnmanaged([64]u8) = .empty;
    defer empty_sums.deinit(a);

    // Unknown publisher, non-TTY -> untrusted_fallback (never prompts, never writes allowed_signers).
    try std.testing.expectEqual(
        VerifyOutcome.untrusted_fallback,
        try verifyThirdPartySshRelease(a, io, "AliceOrg", "AliceOrg/pkg", home_env, &.{}, true, false, sums_body, &empty_sums, sig1_bytes, pub1.canonical_line, tool_env),
    );
    // Unknown publisher + source-only selection -> untrusted_fallback cleanly without prompting.
    try std.testing.expectEqual(
        VerifyOutcome.untrusted_fallback,
        try verifyThirdPartySshRelease(a, io, "AliceOrg", "AliceOrg/pkg", home_env, &.{}, false, false, sums_body, &empty_sums, null, null, no_ssh_env),
    );
    // Unknown publisher + unverifiable sig against release.pub -> untrusted_fallback (review point 3, no prompt).
    try std.testing.expectEqual(
        VerifyOutcome.untrusted_fallback,
        try verifyThirdPartySshRelease(a, io, "AliceOrg", "AliceOrg/pkg", home_env, &.{}, true, false, sums_body, &empty_sums, sig1_bytes, pub2.canonical_line, tool_env),
    );
    // Unknown publisher + missing ssh-keygen -> untrusted_fallback (source fallback).
    try std.testing.expectEqual(
        VerifyOutcome.untrusted_fallback,
        try verifyThirdPartySshRelease(a, io, "AliceOrg", "AliceOrg/pkg", home_env, &.{}, true, false, sums_body, &empty_sums, sig1_bytes, pub1.canonical_line, no_ssh_env),
    );
    // Unknown publisher + --trust-publisher match -> verified (without persisting).
    const ov_ok_str = try std.fmt.allocPrint(a, "aliceorg={s}", .{pub1.fingerprint});
    defer a.free(ov_ok_str);
    var ov_ok = try parseTrustPublisherOverrideAlloc(a, ov_ok_str);
    defer ov_ok.deinit(a);
    try std.testing.expectEqual(
        VerifyOutcome.verified,
        try verifyThirdPartySshRelease(a, io, "AliceOrg", "AliceOrg/pkg", home_env, &.{ov_ok}, true, false, sums_body, &empty_sums, sig1_bytes, pub1.canonical_line, tool_env),
    );
    // Unknown publisher + --trust-publisher mismatch -> failed_closed (for BOTH prebuilt and source!).
    const ov_bad_str = try std.fmt.allocPrint(a, "aliceorg={s}", .{pub2.fingerprint});
    defer a.free(ov_bad_str);
    var ov_bad = try parseTrustPublisherOverrideAlloc(a, ov_bad_str);
    defer ov_bad.deinit(a);
    try std.testing.expectEqual(
        VerifyOutcome.failed_closed,
        try verifyThirdPartySshRelease(a, io, "AliceOrg", "AliceOrg/pkg", home_env, &.{ov_bad}, true, false, sums_body, &empty_sums, sig1_bytes, pub1.canonical_line, tool_env),
    );
    try std.testing.expectEqual(
        VerifyOutcome.failed_closed,
        try verifyThirdPartySshRelease(a, io, "AliceOrg", "AliceOrg/pkg", home_env, &.{ov_bad}, false, false, sums_body, &empty_sums, sig1_bytes, pub1.canonical_line, tool_env),
    );
    // Repeatable --trust-publisher for the same owner during key rotation (#1867 item 4):
    // second override matches even when the first override does not.
    try std.testing.expectEqual(
        VerifyOutcome.verified,
        try verifyThirdPartySshRelease(a, io, "AliceOrg", "AliceOrg/pkg", home_env, &.{ ov_bad, ov_ok }, true, false, sums_body, &empty_sums, sig1_bytes, pub1.canonical_line, tool_env),
    );

    // Add trusted publisher (idempotent) + list + verify match.
    var add1 = try addTrustedPublisher(a, io, home_env, "AliceOrg", pub1.canonical_line, tool_env);
    defer add1.deinit(a);
    try std.testing.expect(add1.added);
    var add1_dup = try addTrustedPublisher(a, io, home_env, "aliceorg", pub1.canonical_line, tool_env);
    defer add1_dup.deinit(a);
    try std.testing.expect(!add1_dup.added);

    const listed = try listTrustedPublishers(a, io, home_env, tool_env);
    defer freeListedEntries(a, listed);
    try std.testing.expectEqual(@as(usize, 1), listed.len);
    try std.testing.expectEqualStrings("aliceorg", listed[0].owner);
    try std.testing.expectEqualStrings(pub1.fingerprint, listed[0].fingerprint);

    try std.testing.expectEqual(
        VerifyOutcome.verified,
        try verifyThirdPartySshRelease(a, io, "AliceOrg", "AliceOrg/pkg", home_env, &.{}, true, false, sums_body, &empty_sums, sig1_bytes, pub1.canonical_line, tool_env),
    );
    try std.testing.expectEqual(
        VerifyOutcome.verified,
        try verifyThirdPartySshRelease(a, io, "AliceOrg", "AliceOrg/pkg", home_env, &.{}, false, false, sums_body, &empty_sums, sig1_bytes, pub1.canonical_line, tool_env),
    );
    // Known publisher + missing ssh-keygen -> failed_closed (prebuilt AND source!).
    try std.testing.expectEqual(
        VerifyOutcome.failed_closed,
        try verifyThirdPartySshRelease(a, io, "AliceOrg", "AliceOrg/pkg", home_env, &.{}, true, false, sums_body, &empty_sums, sig1_bytes, pub1.canonical_line, no_ssh_env),
    );
    try std.testing.expectEqual(
        VerifyOutcome.failed_closed,
        try verifyThirdPartySshRelease(a, io, "AliceOrg", "AliceOrg/pkg", home_env, &.{}, false, false, sums_body, &empty_sums, sig1_bytes, pub1.canonical_line, no_ssh_env),
    );
    // Known publisher + missing sig -> failed_closed (prebuilt AND source!).
    try std.testing.expectEqual(
        VerifyOutcome.failed_closed,
        try verifyThirdPartySshRelease(a, io, "AliceOrg", "AliceOrg/pkg", home_env, &.{}, true, false, sums_body, &empty_sums, null, pub1.canonical_line, tool_env),
    );
    try std.testing.expectEqual(
        VerifyOutcome.failed_closed,
        try verifyThirdPartySshRelease(a, io, "AliceOrg", "AliceOrg/pkg", home_env, &.{}, false, false, sums_body, &empty_sums, null, pub1.canonical_line, tool_env),
    );
    // Known publisher + different key signature -> failed_closed (prebuilt AND source!).
    try signAndSelfVerifySumsSsh(a, io, k2_path, &pub2, sums_path, sums_body, sig_path, tool_env);
    const sig2_bytes = try tmp.dir.readFileAlloc(io, "SHA256SUMS.sig", a, .limited(64 * 1024));
    defer a.free(sig2_bytes);
    try std.testing.expectEqual(
        VerifyOutcome.failed_closed,
        try verifyThirdPartySshRelease(a, io, "AliceOrg", "AliceOrg/pkg", home_env, &.{}, true, false, sums_body, &empty_sums, sig2_bytes, pub2.canonical_line, tool_env),
    );
    try std.testing.expectEqual(
        VerifyOutcome.failed_closed,
        try verifyThirdPartySshRelease(a, io, "AliceOrg", "AliceOrg/pkg", home_env, &.{}, false, false, sums_body, &empty_sums, sig2_bytes, pub2.canonical_line, tool_env),
    );
    // Unknown publisher + matching --trust-publisher (pub1) + release.pub=pub1 + sig signed by DIFFERENT key k2:
    // MUST fail closed (kills removal of the cryptographic verify against release.pub before --trust-publisher!).
    try std.testing.expectEqual(
        VerifyOutcome.failed_closed,
        try verifyThirdPartySshRelease(a, io, "OtherOrg", "OtherOrg/pkg", home_env, &.{.{ .owner = @constCast("otherorg"), .fingerprint = pub1.fingerprint }}, true, false, sums_body, &empty_sums, sig2_bytes, pub1.canonical_line, tool_env),
    );

    // TTY prompt unit checks (review point 4 exact sentence).
    {
        var r = std.Io.Reader.fixed("y\n");
        var out_buf: [1024]u8 = undefined;
        var w = std.Io.Writer.fixed(&out_buf);
        try std.testing.expect(try promptTrustPublisher(&r, &w, true, "acme", "acme/pkg", "ssh-ed25519", pub1.fingerprint));
        const printed = w.buffered();
        try std.testing.expect(std.mem.indexOf(u8, printed, "N builds from source, nothing is lost") != null);
        try std.testing.expect(std.mem.indexOf(u8, printed, pub1.fingerprint) != null);
    }
    {
        var r = std.Io.Reader.fixed("n\n");
        var out_buf: [1024]u8 = undefined;
        var w = std.Io.Writer.fixed(&out_buf);
        try std.testing.expect(!try promptTrustPublisher(&r, &w, true, "acme", "acme/pkg", "ssh-ed25519", pub1.fingerprint));
    }
    {
        var r = std.Io.Reader.fixed("y\n");
        var out_buf: [256]u8 = undefined;
        var w = std.Io.Writer.fixed(&out_buf);
        try std.testing.expect(!try promptTrustPublisher(&r, &w, false, "acme", "acme/pkg", "ssh-ed25519", pub1.fingerprint));
        try std.testing.expectEqual(@as(usize, 0), w.end);
    }

    // Remove trusted publisher: non-matching --fingerprint fails closed (#1867 item 4) without mutating.
    try std.testing.expectError(
        error.TrustedKeyNotFound,
        removeTrustedPublisher(a, io, home_env, "AliceOrg", pub2.fingerprint, tool_env),
    );
    try std.testing.expectEqual(@as(usize, 1), try removeTrustedPublisher(a, io, home_env, "AliceOrg", pub1.fingerprint, tool_env));
    try std.testing.expectError(
        error.TrustedKeyNotFound,
        removeTrustedPublisher(a, io, home_env, "AliceOrg", pub1.fingerprint, tool_env),
    );
    try std.testing.expectEqual(@as(usize, 0), try removeTrustedPublisher(a, io, home_env, "AliceOrg", null, tool_env));

    // `qpk trust add` and `qpk trust remove` keep the comment and empty lines of the file.
    {
        const keep_home = try std.fmt.allocPrint(a, "{s}/comment-home", .{tmp_abs});
        defer a.free(keep_home);
        const keep_he: home_env_mod.HomeEnv = .{ .home = keep_home };
        const keep_cfg = try std.fmt.allocPrint(a, "{s}/.config/qpk", .{keep_home});
        defer a.free(keep_cfg);
        var kdir = try fsopen.ensureDirLeafNoFollow(a, keep_cfg);
        defer kdir.close();
        const before = try std.fmt.allocPrint(a, "# my keys\n\nalice {s}\n  # rotated in 2026\n", .{pub1.canonical_line});
        defer a.free(before);
        try fsopen.replaceFile(a, kdir.fd, ALLOWED_SIGNERS_FILE_NAME, before, .{ .source = .project, .max_bytes = 0 });
        var added = try addTrustedPublisher(a, io, keep_he, "bob", pub2.canonical_line, tool_env);
        added.deinit(a);
        try std.testing.expectEqual(@as(usize, 1), try removeTrustedPublisher(a, io, keep_he, "alice", null, tool_env));
        const after = (try user_file.readAlloc(a, keep_cfg, ALLOWED_SIGNERS_FILE_NAME, MAX_ALLOWED_SIGNERS_BYTES)).?;
        defer a.free(after);
        const want = try std.fmt.allocPrint(a, "# my keys\n\n  # rotated in 2026\nbob {s}\n", .{pub2.canonical_line});
        defer a.free(want);
        try std.testing.expectEqualStrings(want, after);

        // A key that makes the file too large for its reader is refused, and a publisher can still be removed (#2362).
        const comment = try a.alloc(u8, MAX_ALLOWED_SIGNERS_BYTES - want.len);
        defer a.free(comment);
        @memset(comment, '#');
        comment[comment.len - 1] = '\n';
        const full = try std.mem.concat(a, u8, &.{ comment, want });
        defer a.free(full);
        try fsopen.replaceFile(a, kdir.fd, ALLOWED_SIGNERS_FILE_NAME, full, .{ .source = .project, .max_bytes = 0 });
        try std.testing.expectError(error.AllowedSignersFull, addTrustedPublisher(a, io, keep_he, "alice", pub1.canonical_line, tool_env));
        try std.testing.expectEqual(@as(usize, 1), try removeTrustedPublisher(a, io, keep_he, "bob", null, tool_env));
    }

    // #1865 item 2: pure-Zig wire validation & fingerprint parity with `ssh-keygen -lf`,
    // plus one consistent refusal rule across every reader when allowed_signers has an
    // undecodable base64 blob.
    {
        const computed_fp1 = try computeSshKeyFingerprintAlloc(a, pub1.key_type, pub1.key_blob);
        defer a.free(computed_fp1);
        try std.testing.expectEqualStrings(pub1.fingerprint, computed_fp1);

        // Also check RSA and ECDSA wire formats + fingerprint parity against `ssh-keygen -lf`.
        const rsa_path = try std.fmt.allocPrint(a, "{s}/id_rsa", .{tmp_abs});
        defer a.free(rsa_path);
        var gr = try tools.run(a, io, .ssh_keygen_verify, .{
            .tool_args = &.{ "-q", "-t", "rsa", "-b", "2048", "-N", "", "-f", rsa_path },
            .env_lookup = tool_env,
        });
        defer gr.deinit(a);
        try std.testing.expect(gr.status == .exited and gr.status.exited == 0);
        var rsa_pub = try deriveSshPublicKeyFromSigningKeyAlloc(a, io, rsa_path, tool_env);
        defer rsa_pub.deinit(a);
        const rsa_fp = try computeSshKeyFingerprintAlloc(a, rsa_pub.key_type, rsa_pub.key_blob);
        defer a.free(rsa_fp);
        try std.testing.expectEqualStrings(rsa_pub.fingerprint, rsa_fp);

        const ec_path = try std.fmt.allocPrint(a, "{s}/id_ecdsa", .{tmp_abs});
        defer a.free(ec_path);
        var ge = try tools.run(a, io, .ssh_keygen_verify, .{
            .tool_args = &.{ "-q", "-t", "ecdsa", "-b", "256", "-N", "", "-f", ec_path },
            .env_lookup = tool_env,
        });
        defer ge.deinit(a);
        try std.testing.expect(ge.status == .exited and ge.status.exited == 0);
        var ec_pub = try deriveSshPublicKeyFromSigningKeyAlloc(a, io, ec_path, tool_env);
        defer ec_pub.deinit(a);
        const ec_fp = try computeSshKeyFingerprintAlloc(a, ec_pub.key_type, ec_pub.key_blob);
        defer a.free(ec_fp);
        try std.testing.expectEqualStrings(ec_pub.fingerprint, ec_fp);

        // Valid base64 characters that are NOT a decodable SSH public key must be refused
        // at parse time with error.InvalidAllowedSigners across EVERY reader.
        try std.testing.expectError(error.InvalidSshKey, validateSshPubKeyWireBlob(a, "ssh-ed25519", "AAAAAAAAAAAAAAAAAAAAAAAA"));
        try std.testing.expectError(error.InvalidSshKey, validateSshPubKeyWireBlob(a, "ssh-ed25519", "not!valid!base64!at!all!"));
        try std.testing.expectError(error.InvalidSshKey, validateSshPubKeyWireBlob(a, "ssh-rsa", pub1.key_blob));
        try std.testing.expectError(error.InvalidAllowedSigners, parseAllowedSigners(a, "alice ssh-ed25519 AAAAAAAAAAAAAAAAAAAAAAAA\n"));

        const bad_home = try std.fmt.allocPrint(a, "{s}/bad-key-home", .{tmp_abs});
        defer a.free(bad_home);
        const bad_he: home_env_mod.HomeEnv = .{ .home = bad_home };
        const bad_cfg = try std.fmt.allocPrint(a, "{s}/.config/qpk", .{bad_home});
        defer a.free(bad_cfg);
        var bdir = try fsopen.ensureDirLeafNoFollow(a, bad_cfg);
        defer bdir.close();
        const bad_text = try std.fmt.allocPrint(a, "good {s}\nbad ssh-ed25519 AAAAAAAAAAAAAAAAAAAAAAAA\n", .{pub1.canonical_line});
        defer a.free(bad_text);
        try fsopen.replaceFile(a, bdir.fd, ALLOWED_SIGNERS_FILE_NAME, bad_text, .{ .source = .project, .max_bytes = 0 });
        try std.testing.expectError(error.InvalidAllowedSigners, loadAllowedSigners(a, bad_he));
        try std.testing.expectError(error.InvalidAllowedSigners, listTrustedPublishers(a, io, bad_he, tool_env));
        try std.testing.expectError(error.InvalidAllowedSigners, removeTrustedPublisher(a, io, bad_he, "good", null, tool_env));
        try std.testing.expectError(error.InvalidAllowedSigners, removeTrustedPublisher(a, io, bad_he, "good", pub1.fingerprint, tool_env));
    }

    // #1865 item 1: concurrent writers on allowed_signers must never lose entries or resurrect removed keys.
    {
        const conc_home = try std.fmt.allocPrint(a, "{s}/conc-home", .{tmp_abs});
        defer a.free(conc_home);
        const conc_he: home_env_mod.HomeEnv = .{ .home = conc_home };

        // Pre-seed two publishers to be removed concurrently while new publishers are added.
        var s0 = try addTrustedPublisher(a, io, conc_he, "drop0", pub1.canonical_line, tool_env);
        s0.deinit(a);
        var s1 = try addTrustedPublisher(a, io, conc_he, "drop1", pub2.canonical_line, tool_env);
        s1.deinit(a);

        const WorkerCtx = struct {
            io: std.Io,
            he: home_env_mod.HomeEnv,
            te: tools.EnvLookup,
            key_line: []const u8,
            pub_name: []const u8,
            is_remove: bool,
            failed: std.atomic.Value(bool) = std.atomic.Value(bool).init(false),
        };
        const workerFn = struct {
            fn run(ctx: *WorkerCtx) void {
                const wa = std.heap.page_allocator;
                if (ctx.is_remove) {
                    _ = removeTrustedPublisher(wa, ctx.io, ctx.he, ctx.pub_name, null, ctx.te) catch {
                        ctx.failed.store(true, .release);
                    };
                } else {
                    var res = addTrustedPublisher(wa, ctx.io, ctx.he, ctx.pub_name, ctx.key_line, ctx.te) catch {
                        ctx.failed.store(true, .release);
                        return;
                    };
                    res.deinit(wa);
                }
            }
        }.run;

        const names = [_][]const u8{ "conc0", "conc1", "conc2", "conc3", "drop0", "drop1" };
        var ctxs: [names.len]WorkerCtx = undefined;
        var threads: [names.len]std.Thread = undefined;
        for (names, 0..) |nm, i| {
            ctxs[i] = .{
                .io = io,
                .he = conc_he,
                .te = tool_env,
                .key_line = if (i % 2 == 0) pub1.canonical_line else pub2.canonical_line,
                .pub_name = nm,
                .is_remove = std.mem.startsWith(u8, nm, "drop"),
            };
        }
        for (&threads, 0..) |*t, i| {
            t.* = try std.Thread.spawn(.{}, workerFn, .{&ctxs[i]});
        }
        for (&threads) |*t| t.join();
        for (&ctxs) |*c| try std.testing.expect(!c.failed.load(.acquire));

        const after = try loadAllowedSigners(a, conc_he);
        defer freeEntries(a, after);
        try std.testing.expectEqual(@as(usize, 4), after.len);
        for ([_][]const u8{ "conc0", "conc1", "conc2", "conc3" }) |want_owner| {
            var found = false;
            for (after) |e| {
                if (std.mem.eql(u8, e.owner, want_owner)) found = true;
            }
            try std.testing.expect(found);
        }
        for (after) |e| {
            try std.testing.expect(!std.mem.startsWith(u8, e.owner, "drop"));
        }
    }

    // OOM gate across every error-returning API in trust.zig (EP-1-quickpack).
    const runs_pure = try qsgate.run(struct {
        fn body(
            alloc: Allocator,
            he: home_env_mod.HomeEnv,
            pub_line: []const u8,
            kt: []const u8,
            kb: []const u8,
            fp: []const u8,
            key_path: []const u8,
        ) !void {
            const o = try normalizePublisherAlloc(alloc, "acme");
            alloc.free(o);
            const ov_s = try std.fmt.allocPrint(alloc, "acme={s}", .{fp});
            defer alloc.free(ov_s);
            var ov = try parseTrustPublisherOverrideAlloc(alloc, ov_s);
            ov.deinit(alloc);
            const ovs = try parseTrustPublisherOverridesAlloc(alloc, &.{ov_s});
            freeTrustOverrides(alloc, ovs);
            const p = try allowedSignersPathAlloc(alloc, he);
            alloc.free(p);
            try validateSshPubKeyWireBlob(alloc, kt, kb);
            const cfp = try computeSshKeyFingerprintAlloc(alloc, kt, kb);
            alloc.free(cfp);
            const as_line = try std.fmt.allocPrint(alloc, "acme {s}\n", .{pub_line});
            defer alloc.free(as_line);
            const parsed = try parseAllowedSigners(alloc, as_line);
            defer freeEntries(alloc, parsed);
            const ck = try parsed[0].canonicalKeyAlloc(alloc);
            alloc.free(ck);
            const loaded = try loadAllowedSigners(alloc, he);
            freeEntries(alloc, loaded);
            const raw_key = try readRegularFileAlloc(alloc, key_path, 64 * 1024);
            alloc.free(raw_key);
            try checkSigningKeyFile(alloc, key_path);
        }
    }.body, .{ home_env, pub1.canonical_line, pub1.key_type, pub1.key_blob, pub1.fingerprint, k1_path });
    try std.testing.expect(runs_pure >= 4);

    // Fast OOM gate across ssh-keygen-backed trust APIs (EP-1-quickpack): uses `no_ssh_env`
    // so every pre-spawn allocation and cleanup path is OOM-tested without spawning thousands
    // of child `ssh-keygen` processes (especially under TSan). Full real `ssh-keygen` flows
    // are verified end-to-end immediately above.
    const runs_ssh = try qsgate.run(struct {
        fn body(
            alloc: Allocator,
            io_arg: std.Io,
            he: home_env_mod.HomeEnv,
            kp: []const u8,
            pub_info: *const SshPublicKeyInfo,
            sp: []const u8,
            sb: []const u8,
            sigp: []const u8,
            s1: []const u8,
            te: tools.EnvLookup,
        ) !void {
            if (tryParseAndFingerprintSshPubKeyAlloc(alloc, io_arg, pub_info.canonical_line, te)) |pi_opt| {
                if (pi_opt) |*pi| {
                    var pi_mut = pi.*;
                    pi_mut.deinit(alloc);
                }
            } else |err| if (err == error.OutOfMemory) return error.OutOfMemory;
            if (canonicalizeAndFingerprintSshPubKeyAlloc(alloc, io_arg, pub_info.canonical_line, te)) |pi_val| {
                var pi2 = pi_val;
                pi2.deinit(alloc);
            } else |err| if (err == error.OutOfMemory) return error.OutOfMemory;
            if (deriveSshPublicKeyFromSigningKeyAlloc(alloc, io_arg, kp, te)) |dp_val| {
                var dp = dp_val;
                dp.deinit(alloc);
            } else |err| if (err == error.OutOfMemory) return error.OutOfMemory;
            if (signTextAlloc(alloc, io_arg, kp, SSH_SIGN_NAMESPACE, sb, te)) |sig| alloc.free(sig) else |err| if (err == error.OutOfMemory) return error.OutOfMemory;
            if (signAndSelfVerifySumsSsh(alloc, io_arg, kp, pub_info, sp, sb, sigp, te)) {} else |err| if (err == error.OutOfMemory) return error.OutOfMemory;
            if (addTrustedPublisher(alloc, io_arg, he, "oompub", pub_info.canonical_line, te)) |ar_val| {
                var ar = ar_val;
                ar.deinit(alloc);
            } else |err| if (err == error.OutOfMemory) return error.OutOfMemory;
            if (listTrustedPublishers(alloc, io_arg, he, te)) |ls| {
                freeListedEntries(alloc, ls);
            } else |err| if (err == error.OutOfMemory) return error.OutOfMemory;
            if (removeTrustedPublisher(alloc, io_arg, he, "oompub", null, te)) |_| {} else |err| if (err == error.OutOfMemory) return error.OutOfMemory;
            const single = [_]AllowedSignerEntry{.{
                .owner = @constCast("oompub"),
                .key_type = pub_info.key_type,
                .key_blob = pub_info.key_blob,
            }};
            if (verifyWithSingleOwnerAllowedSigners(alloc, io_arg, "oompub", &single, sb, s1, te)) |_| {} else |err| if (err == error.OutOfMemory) return error.OutOfMemory;
            if (checkNovalidateFingerprintAlloc(alloc, io_arg, sb, s1, te)) |fp_opt| {
                if (fp_opt) |f| alloc.free(f);
            } else |err| if (err == error.OutOfMemory) return error.OutOfMemory;
            if (formatTrustedFingerprintsAlloc(alloc, io_arg, &single, te)) |tf| {
                alloc.free(tf);
            } else |err| if (err == error.OutOfMemory) return error.OutOfMemory;
            var sm: std.StringArrayHashMapUnmanaged([64]u8) = .empty;
            defer sm.deinit(alloc);
            _ = try verifyThirdPartySshRelease(alloc, io_arg, "oompub", "oompub/pkg", he, &.{}, true, false, sb, &sm, s1, pub_info.canonical_line, te);
            _ = try verifyKnownPublisher(alloc, io_arg, &single, "oompub/pkg", "advice", sb, &sm, s1, null, te);
            _ = try verifyOfficialRelease(alloc, io_arg, &single, "quicksilver-ai/pkg", sb, &sm, s1, te);
        }
    }.body, .{ io, home_env, k1_path, &pub1, sums_path, sums_body, sig_path, sig1_bytes, no_ssh_env });
    try std.testing.expect(runs_ssh >= 4);
}

test "error-path: rewriteAllowedSignersAlloc" {
    const runs = try qsgate.run(struct {
        fn body(a: Allocator) !void {
            const added: AllowedSignerEntry = .{ .owner = @constCast("carol"), .key_type = @constCast("ssh-ed25519"), .key_blob = @constCast("CCCC") };
            const raw = "# keys\nalice ssh-ed25519 AAAA\n\n  # old\nbob ssh-ed25519 BBBB";
            const text = try rewriteAllowedSignersAlloc(a, raw, &.{ true, false }, added);
            defer a.free(text);
            try std.testing.expectEqualStrings("# keys\n\n  # old\nbob ssh-ed25519 BBBB\ncarol ssh-ed25519 CCCC\n", text);
            const same = try rewriteAllowedSignersAlloc(a, raw ++ "\n", &.{}, null);
            defer a.free(same);
            try std.testing.expectEqualStrings(raw ++ "\n", same);
        }
    }.body, .{});
    try std.testing.expect(runs >= 2);
}

test "error-path: RewrittenSigners.verify, writeAllowedSigners" {
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try std.fmt.allocPrint(std.testing.allocator, ".zig-cache/tmp/{s}", .{&tmp.sub_path});
    defer std.testing.allocator.free(dir);
    const runs = try qsgate.run(struct {
        fn body(a: Allocator, dir_path: []const u8) !void {
            const blob = "AAAAC3NzaC1lZDI1NTE5AAAAICzOYXa9xiLVIIrMg7TVTrf6qOQjgP+sOxoWqZ8Ovc/u";
            const alice: AllowedSignerEntry = .{ .owner = @constCast("alice"), .key_type = @constCast("ssh-ed25519"), .key_blob = @constCast(blob) };
            const bob: AllowedSignerEntry = .{ .owner = @constCast("bob"), .key_type = alice.key_type, .key_blob = alice.key_blob };
            const want: RewrittenSigners = .{ .existing = &.{alice}, .removed = &.{true}, .added = bob };
            try RewrittenSigners.verify(want, a, "bob ssh-ed25519 " ++ blob ++ "\n");
            for ([_][]const u8{ "", "alice ssh-ed25519 " ++ blob, "bob ssh-ed25519 " ++ blob ++ "\nalice ssh-ed25519 " ++ blob }) |other| {
                if (RewrittenSigners.verify(want, a, other)) |_| {
                    return error.TestUnexpectedResult;
                } else |err| if (err != error.ReadsDifferently) return err;
            }
            var update = try user_file.Update.begin(a, dir_path, ALLOWED_SIGNERS_FILE_NAME, MAX_ALLOWED_SIGNERS_BYTES);
            defer update.end();
            try writeAllowedSigners(a, &update, "# keys\nalice ssh-ed25519 " ++ blob ++ "\n", want);
        }
    }.body, .{dir});
    try std.testing.expect(runs >= 2);
}

test "parseOfficialKeys takes only one or two plain Ed25519 key lines" {
    const good = "ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAICzOYXa9xiLVIIrMg7TVTrf6qOQjgP+sOxoWqZ8Ovc/u";
    const one = parseOfficialKeys("# comment\n\n" ++ good ++ " the comment of the key\n").?;
    try std.testing.expectEqual(@as(usize, 1), one.len);
    try std.testing.expectEqualStrings("quicksilver-ai", one.items[0].owner);
    try std.testing.expectEqualStrings(good["ssh-ed25519 ".len..], one.items[0].key_blob);
    try validateSshPubKeyWireBlob(std.testing.allocator, one.items[0].key_type, one.items[0].key_blob);
    try std.testing.expectEqual(@as(usize, 2), parseOfficialKeys(good ++ "\n" ++ good).?.len);

    for ([_][]const u8{
        "",
        "# only a comment\n",
        good ++ "\n" ++ good ++ "\n" ++ good,
        "ssh-ed25519",
        "ssh-rsa AAAAB3NzaC1yc2EAAAADAQABAAABAQ",
        "cert-authority " ++ good,
        "namespaces=\"git\" " ++ good,
        "quicksilver-ai " ++ good,
        // Too short, too long, not Base64, another type in the wire header, another key length.
        good[0 .. good.len - 1],
        good ++ "A",
        good[0 .. good.len - 1] ++ "=",
        "ssh-ed25519 AAAAB3NzaC1lZDI1NTE5AAAAICzOYXa9xiLVIIrMg7TVTrf6qOQjgP+sOxoWqZ8Ovc/u",
        "ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAIQzOYXa9xiLVIIrMg7TVTrf6qOQjgP+sOxoWqZ8Ovc/u",
    }) |text| try std.testing.expect(parseOfficialKeys(text) == null);
}
