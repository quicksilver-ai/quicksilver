//! Single owner for starting external processes in Quickpack (`qpk`).
//!
//! `spawn` is private to this module. Callers select a `Purpose` enum tag and pass
//! structured `Args`; a comptime `SPEC_TABLE` fixes the executable, hardening flags,
//! environment allowlist, secret stdin channel, output limits, and wall-clock deadline.
//! Call sites never assemble raw curl/git hardening flags or raw child environments.

const std = @import("std");
const builtin = @import("builtin");
const fsopen = @import("fsopen");

const Allocator = std.mem.Allocator;

const c_sys = struct {
    extern "c" fn realpath(path: [*:0]const u8, resolved_path: ?[*]u8) ?[*:0]u8;
    extern "c" fn free(ptr: ?*anyopaque) void;
};

pub const Error = error{
    ToolNotFound,
    Exited,
    Signaled,
    OutputTooLarge,
    TimedOut,
    ArchiveTooLarge,
    InsecureUrl,
    InvalidSecret,
    IoFailed,
    OutOfMemory,
};

pub const Status = union(enum) {
    exited: u8,
    signaled: u32,
    timed_out,
    stopped: u32,
    unknown: u32,
};

pub const RunResult = struct {
    stdout: []u8 = &.{},
    stderr: []u8 = &.{},
    status: Status = .{ .exited = 0 },

    pub fn deinit(self: *RunResult, allocator: Allocator) void {
        if (self.stdout.len > 0) allocator.free(self.stdout);
        if (self.stderr.len > 0) allocator.free(self.stderr);
        self.* = .{};
    }
};

pub const Cwd = union(enum) {
    inherit,
    path: []const u8,
};

pub const TarExtractKind = enum {
    tar_gz,
    tar_xz,
    tar_bz2,
    tar,
};

pub const CopyMode = enum {
    recursive_no_deref,
    no_deref,
    force,
    plain,
};

pub const Purpose = enum {
    hf_api,
    hf_download,
    url_download,
    git_untrusted_fetch,
    git_untrusted_meta,
    tar_list,
    zip_list,
    tar_extract,
    zip_extract,
    copy_fs,
    build_dep,
};

pub const EnvPolicy = enum {
    minimal,
    curl,
    git_fetch,
    build,
};

pub const StdoutMode = union(enum) {
    discard,
    bytes: usize,
    stream_entries,
};

pub const PurposeSpec = struct {
    tool: []const u8,
    env_policy: EnvPolicy,
    uses_hf_secret: bool = false,
    inherit_stdio: bool = false,
    stdout_mode: StdoutMode = .discard,
    deadline_ms: ?u64 = null,
};

pub const DEFAULT_STDOUT_CAP: usize = 16 * 1024 * 1024;
pub const STDERR_TAIL_CAP: usize = 8 * 1024;
pub const MAX_ARCHIVE_LINE_BYTES: usize = 64 * 1024;
pub const NON_DOWNLOAD_DEADLINE_MS: u64 = 120 * 1000;
pub const MAX_HF_TOKEN_BYTES: usize = 4096;
const MAX_PARENT_GIT_CONFIG: usize = 256;

/// Single comptime policy table for every external tool invocation in qpk.
pub const SPEC_TABLE = std.EnumArray(Purpose, PurposeSpec).init(.{
    .hf_api = .{
        .tool = "curl",
        .env_policy = .curl,
        .uses_hf_secret = true,
        .stdout_mode = .{ .bytes = DEFAULT_STDOUT_CAP },
        .deadline_ms = NON_DOWNLOAD_DEADLINE_MS,
    },
    .hf_download = .{
        .tool = "curl",
        .env_policy = .curl,
        .uses_hf_secret = true,
        .stdout_mode = .discard,
        .deadline_ms = null,
    },
    .url_download = .{
        .tool = "curl",
        .env_policy = .curl,
        .uses_hf_secret = false,
        .stdout_mode = .discard,
        .deadline_ms = null,
    },
    .git_untrusted_fetch = .{
        .tool = "git",
        .env_policy = .git_fetch,
        .uses_hf_secret = false,
        .stdout_mode = .discard,
        .deadline_ms = null,
    },
    .git_untrusted_meta = .{
        .tool = "git",
        .env_policy = .git_fetch,
        .uses_hf_secret = false,
        .stdout_mode = .{ .bytes = DEFAULT_STDOUT_CAP },
        .deadline_ms = NON_DOWNLOAD_DEADLINE_MS,
    },
    .tar_list = .{
        .tool = "tar",
        .env_policy = .minimal,
        .uses_hf_secret = false,
        .stdout_mode = .stream_entries,
        .deadline_ms = null,
    },
    .zip_list = .{
        .tool = "unzip",
        .env_policy = .minimal,
        .uses_hf_secret = false,
        .stdout_mode = .stream_entries,
        .deadline_ms = null,
    },
    .tar_extract = .{
        .tool = "tar",
        .env_policy = .minimal,
        .uses_hf_secret = false,
        .stdout_mode = .discard,
        .deadline_ms = null,
    },
    .zip_extract = .{
        .tool = "unzip",
        .env_policy = .minimal,
        .uses_hf_secret = false,
        .stdout_mode = .discard,
        .deadline_ms = null,
    },
    .copy_fs = .{
        .tool = "cp",
        .env_policy = .minimal,
        .uses_hf_secret = false,
        .stdout_mode = .discard,
        .deadline_ms = null,
    },
    .build_dep = .{
        .tool = "/bin/sh",
        .env_policy = .build,
        .uses_hf_secret = false,
        .inherit_stdio = true,
        .stdout_mode = .discard,
        .deadline_ms = null,
    },
});

/// Parent-environment lookup used solely inside `tools.zig`. Defaults to process
/// `getenv` in production; tests inject an explicit map without mutating process env.
pub const EnvLookup = struct {
    ctx: ?*const anyopaque = null,
    getFn: *const fn (ctx: ?*const anyopaque, key: [:0]const u8) ?[]const u8 = defaultGetEnv,

    pub fn get(self: EnvLookup, key: [:0]const u8) ?[]const u8 {
        return self.getFn(self.ctx, key);
    }

    pub fn fromMap(map: *const std.StringHashMapUnmanaged([]const u8)) EnvLookup {
        return .{
            .ctx = @ptrCast(map),
            .getFn = mapGetEnv,
        };
    }

    // TODO(ENV-O): route parent environment reads through packages/qsenv Config once ENV-O lands (#518).
    fn defaultGetEnv(_: ?*const anyopaque, key: [:0]const u8) ?[]const u8 {
        const ptr = std.c.getenv(key.ptr) orelse return null;
        return std.mem.span(ptr);
    }

    fn mapGetEnv(ctx: ?*const anyopaque, key: [:0]const u8) ?[]const u8 {
        const map: *const std.StringHashMapUnmanaged([]const u8) = @ptrCast(@alignCast(ctx.?));
        return map.get(key);
    }
};

pub const ExtraEnvPair = struct {
    key: []const u8,
    value: []const u8,
};

pub const Args = struct {
    cwd: Cwd = .inherit,
    env_lookup: EnvLookup = .{},
    /// Optional status out-param so callers/tests can inspect exit code or signal number.
    out_status: ?*Status = null,
    /// Curl URL (`hf_api`, `hf_download`, `url_download`).
    url: ?[]const u8 = null,
    /// Output file path (`hf_download`, `url_download`).
    out_path: ?[]const u8 = null,
    /// Optional file size from HF tree JSON (`hf_download` `--max-filesize`).
    max_filesize: ?u64 = null,
    /// Optional `-C <dir>` for git rows (`git_untrusted_fetch`, `git_untrusted_meta`).
    git_dir: ?[]const u8 = null,
    /// Git subcommand arguments (`git_untrusted_fetch`, `git_untrusted_meta`).
    git_args: []const []const u8 = &.{},
    /// Parent directory for `GIT_CEILING_DIRECTORIES` (git rows and `build_dep`).
    ceiling_dir: ?[]const u8 = null,
    /// Archive path (`tar_list`, `zip_list`, `tar_extract`, `zip_extract`).
    archive_path: ?[]const u8 = null,
    /// Archive extraction destination (`tar_extract`, `zip_extract`).
    extract_dir: ?[]const u8 = null,
    /// Archive format for `tar_extract`.
    tar_extract_kind: TarExtractKind = .tar_gz,
    /// Verbose listing (`tar -tvf` / `unzip -Z -l`) vs names-only (`tar -tf` / `unzip -Z1`).
    archive_verbose: bool = false,
    /// Maximum archive entries for streaming entry cap (`tar_list`, `zip_list`).
    max_entries: usize = 1_000_000,
    /// Copy arguments (`copy_fs`).
    copy_mode: CopyMode = .plain,
    copy_src: ?[]const u8 = null,
    copy_dst: ?[]const u8 = null,
    /// Shell command string (`build_dep`).
    build_cmd: ?[]const u8 = null,
    /// Scratch HOME/TMPDIR path (`build_dep`).
    build_home: ?[]const u8 = null,
    /// Overlay + recipe extra environment pairs (`build_dep`).
    extra_env: []const ExtraEnvPair = &.{},
    /// Test-only deadline override (ignored in non-test builds).
    test_deadline_ms: ?u64 = null,
};

pub const UrlProto = enum {
    https,
    loopback_http,
};

/// Enforces HTTPS-only for curl, except loopback host `127.0.0.1` (optional valid port)
/// used by local test fixtures. Rejects userinfo (`127.0.0.1@evil`), lookalike hosts
/// (`127.0.0.1.evil`), non-loopback `http://`, and all other schemes.
pub fn classifyCurlUrl(url: []const u8) Error!UrlProto {
    if (std.mem.startsWith(u8, url, "https://")) {
        const rest = url["https://".len..];
        if (rest.len == 0) return Error.InsecureUrl;
        return .https;
    }
    if (std.mem.startsWith(u8, url, "http://")) {
        const after = url["http://".len..];
        const auth_end = std.mem.indexOfAny(u8, after, "/?#") orelse after.len;
        const auth = after[0..auth_end];
        if (std.mem.eql(u8, auth, "127.0.0.1")) return .loopback_http;
        if (std.mem.startsWith(u8, auth, "127.0.0.1:")) {
            const port_str = auth["127.0.0.1:".len..];
            if (port_str.len == 0) return Error.InsecureUrl;
            const port = std.fmt.parseInt(u16, port_str, 10) catch return Error.InsecureUrl;
            if (port == 0) return Error.InsecureUrl;
            return .loopback_http;
        }
        return Error.InsecureUrl;
    }
    return Error.InsecureUrl;
}

/// Formats a curl `-K -` stdin config line (`header = "Authorization: Bearer <escaped>"\n`)
/// for `HF_TOKEN`, refusing control bytes (CR, LF, NUL, <0x20, 0x7f) and oversized tokens.
/// Returns `null` when `raw_token` is empty.
pub fn buildCurlAuthConfig(allocator: Allocator, raw_token: []const u8) Error!?[]u8 {
    if (raw_token.len == 0) return null;
    if (raw_token.len > MAX_HF_TOKEN_BYTES) return Error.InvalidSecret;
    var extra: usize = 0;
    for (raw_token) |c| {
        if (c < 0x20 or c == 0x7f) return Error.InvalidSecret;
        if (c == '"' or c == '\\') extra += 1;
    }
    const prefix = "header = \"Authorization: Bearer ";
    const suffix = "\"\n";
    const out = try allocator.alloc(u8, prefix.len + raw_token.len + extra + suffix.len);
    errdefer allocator.free(out);
    var pos: usize = 0;
    @memcpy(out[pos .. pos + prefix.len], prefix);
    pos += prefix.len;
    for (raw_token) |c| {
        if (c == '"' or c == '\\') {
            out[pos] = '\\';
            pos += 1;
        }
        out[pos] = c;
        pos += 1;
    }
    @memcpy(out[pos .. pos + suffix.len], suffix);
    return out;
}

const MINIMAL_ALLOW_KEYS = [_][:0]const u8{
    "PATH",
    "HOME",
    "TMPDIR",
    "LANG",
    "LC_ALL",
    "LC_CTYPE",
    "LC_MESSAGES",
    "LC_COLLATE",
    "LC_NUMERIC",
    "LC_TIME",
    "LC_MONETARY",
};

const CURL_EXTRA_KEYS = [_][:0]const u8{
    "http_proxy",
    "https_proxy",
    "no_proxy",
    "HTTP_PROXY",
    "HTTPS_PROXY",
    "NO_PROXY",
    "SSL_CERT_FILE",
    "SSL_CERT_DIR",
    "CURL_CA_BUNDLE",
};

const GIT_EXTRA_KEYS = [_][:0]const u8{
    "SSH_AUTH_SOCK",
    "GIT_SSH",
    "GIT_SSH_COMMAND",
    "XDG_CONFIG_HOME",
    "GIT_CONFIG_GLOBAL",
    "GIT_ALLOW_PROTOCOL",
    "GIT_TEMPLATE_DIR",
};

/// The four git-meta I2 hardening keys enforced on every untrusted git and build command.
pub const GIT_HARDENING_KV = [_]ExtraEnvPair{
    .{ .key = "safe.bareRepository", .value = "explicit" },
    .{ .key = "core.fsmonitor", .value = "false" },
    .{ .key = "core.hooksPath", .value = "/dev/null" },
    .{ .key = "submodule.recurse", .value = "false" },
};

const GIT_UNTRUSTED_ARGV_FLAGS = [_][]const u8{
    "-c", "core.hooksPath=/dev/null",
    "-c", "core.fsmonitor=false",
    "-c", "submodule.recurse=false",
    "-c", "safe.bareRepository=explicit",
    "-c", "filter.lfs.process=",
    "-c", "filter.lfs.clean=",
    "-c", "filter.lfs.smudge=",
    "-c", "filter.lfs.required=false",
};

fn resolveCeilingDirAlloc(allocator: Allocator, raw: []const u8) Error![]u8 {
    const raw_z = try allocator.dupeSentinel(u8, raw, 0);
    defer allocator.free(raw_z);
    if (c_sys.realpath(raw_z.ptr, null)) |rp| {
        defer c_sys.free(rp);
        return try allocator.dupe(u8, std.mem.span(rp));
    }
    return try allocator.dupe(u8, raw);
}

fn copyAllowlistedKeys(env: *std.process.Environ.Map, lookup: EnvLookup, keys: []const [:0]const u8) Error!void {
    for (keys) |k| {
        if (lookup.get(k)) |v| {
            try env.put(k, v);
        }
    }
}

fn appendParentGitConfig(
    allocator: Allocator,
    lookup: EnvLookup,
    entries: *std.ArrayListUnmanaged(ExtraEnvPair),
) Error!void {
    const count_raw = lookup.get("GIT_CONFIG_COUNT") orelse return;
    const count = std.fmt.parseInt(usize, std.mem.trim(u8, count_raw, " \t\r\n"), 10) catch return;
    const capped = @min(count, MAX_PARENT_GIT_CONFIG);
    var i: usize = 0;
    while (i < capped) : (i += 1) {
        var kbuf: [48]u8 = undefined;
        var vbuf: [48]u8 = undefined;
        const ks = std.fmt.bufPrint(kbuf[0 .. kbuf.len - 1], "GIT_CONFIG_KEY_{d}", .{i}) catch continue;
        kbuf[ks.len] = 0;
        const kname: [:0]const u8 = kbuf[0..ks.len :0];
        const vs = std.fmt.bufPrint(vbuf[0 .. vbuf.len - 1], "GIT_CONFIG_VALUE_{d}", .{i}) catch continue;
        vbuf[vs.len] = 0;
        const vname: [:0]const u8 = vbuf[0..vs.len :0];
        const key = lookup.get(kname) orelse continue;
        const val = lookup.get(vname) orelse continue;
        try entries.append(allocator, .{ .key = key, .value = val });
    }
}

fn writeGitConfigEntries(env: *std.process.Environ.Map, entries: []const ExtraEnvPair) Error!void {
    if (entries.len == 0) return;
    var cbuf: [32]u8 = undefined;
    const count_str = std.fmt.bufPrint(&cbuf, "{d}", .{entries.len}) catch return Error.IoFailed;
    try env.put("GIT_CONFIG_COUNT", count_str);
    for (entries, 0..) |pair, idx| {
        var kbuf: [48]u8 = undefined;
        var vbuf: [48]u8 = undefined;
        const kname = std.fmt.bufPrint(&kbuf, "GIT_CONFIG_KEY_{d}", .{idx}) catch return Error.IoFailed;
        const vname = std.fmt.bufPrint(&vbuf, "GIT_CONFIG_VALUE_{d}", .{idx}) catch return Error.IoFailed;
        try env.put(kname, pair.key);
        try env.put(vname, pair.value);
    }
}

fn isGitConfigEnvKey(key: []const u8) bool {
    return std.mem.eql(u8, key, "GIT_CONFIG_COUNT") or
        std.mem.startsWith(u8, key, "GIT_CONFIG_KEY_") or
        std.mem.startsWith(u8, key, "GIT_CONFIG_VALUE_");
}

fn buildChildEnv(
    allocator: Allocator,
    spec: PurposeSpec,
    args: Args,
) Error!std.process.Environ.Map {
    var env = std.process.Environ.Map.init(allocator);
    errdefer env.deinit();

    switch (spec.env_policy) {
        .minimal => {
            try copyAllowlistedKeys(&env, args.env_lookup, &MINIMAL_ALLOW_KEYS);
        },
        .curl => {
            try copyAllowlistedKeys(&env, args.env_lookup, &MINIMAL_ALLOW_KEYS);
            try copyAllowlistedKeys(&env, args.env_lookup, &CURL_EXTRA_KEYS);
        },
        .git_fetch => {
            try copyAllowlistedKeys(&env, args.env_lookup, &MINIMAL_ALLOW_KEYS);
            try copyAllowlistedKeys(&env, args.env_lookup, &CURL_EXTRA_KEYS);
            try copyAllowlistedKeys(&env, args.env_lookup, &GIT_EXTRA_KEYS);

            var git_cfg: std.ArrayListUnmanaged(ExtraEnvPair) = .empty;
            defer git_cfg.deinit(allocator);
            try appendParentGitConfig(allocator, args.env_lookup, &git_cfg);
            try writeGitConfigEntries(&env, git_cfg.items);

            try env.put("GIT_TERMINAL_PROMPT", "0");
            try env.put("GIT_HTTP_LOW_SPEED_LIMIT", "1024");
            try env.put("GIT_HTTP_LOW_SPEED_TIME", "60");
            if (args.ceiling_dir) |cdir| {
                const resolved = try resolveCeilingDirAlloc(allocator, cdir);
                defer allocator.free(resolved);
                try env.put("GIT_CEILING_DIRECTORIES", resolved);
            }
        },
        .build => {
            const path_val = args.env_lookup.get("PATH") orelse "/usr/bin:/bin";
            try env.put("PATH", path_val);
            if (args.env_lookup.get("GIT_ALLOW_PROTOCOL")) |proto| {
                try env.put("GIT_ALLOW_PROTOCOL", proto);
            }

            // Collect allowlisted parent GIT_CONFIG_* entries first, then any extra_env
            // GIT_CONFIG_* entries, then append qpk's 4 hardening keys LAST so they win.
            var git_cfg: std.ArrayListUnmanaged(ExtraEnvPair) = .empty;
            defer git_cfg.deinit(allocator);
            try appendParentGitConfig(allocator, args.env_lookup, &git_cfg);

            for (args.extra_env) |pair| {
                if (std.mem.eql(u8, pair.key, "HF_TOKEN")) continue;
                if (std.mem.eql(u8, pair.key, "GIT_CEILING_DIRECTORIES")) continue;
                if (isGitConfigEnvKey(pair.key)) continue;
                try env.put(pair.key, pair.value);
            }

            // If extra_env supplied GIT_CONFIG_* entries, preserve them before qpk's hardening.
            var extra_count: usize = 0;
            for (args.extra_env) |pair| {
                if (std.mem.eql(u8, pair.key, "GIT_CONFIG_COUNT")) {
                    extra_count = std.fmt.parseInt(usize, std.mem.trim(u8, pair.value, " \t\r\n"), 10) catch 0;
                }
            }
            const extra_capped = @min(extra_count, MAX_PARENT_GIT_CONFIG);
            var ei: usize = 0;
            while (ei < extra_capped) : (ei += 1) {
                var kbuf: [48]u8 = undefined;
                var vbuf: [48]u8 = undefined;
                const kname = std.fmt.bufPrint(&kbuf, "GIT_CONFIG_KEY_{d}", .{ei}) catch continue;
                const vname = std.fmt.bufPrint(&vbuf, "GIT_CONFIG_VALUE_{d}", .{ei}) catch continue;
                var found_k: ?[]const u8 = null;
                var found_v: ?[]const u8 = null;
                for (args.extra_env) |pair| {
                    if (std.mem.eql(u8, pair.key, kname)) found_k = pair.value;
                    if (std.mem.eql(u8, pair.key, vname)) found_v = pair.value;
                }
                if (found_k != null and found_v != null) {
                    try git_cfg.append(allocator, .{ .key = found_k.?, .value = found_v.? });
                }
            }

            try git_cfg.appendSlice(allocator, &GIT_HARDENING_KV);
            try writeGitConfigEntries(&env, git_cfg.items);

            if (args.ceiling_dir) |cdir| {
                const resolved = try resolveCeilingDirAlloc(allocator, cdir);
                defer allocator.free(resolved);
                try env.put("GIT_CEILING_DIRECTORIES", resolved);
            }
            if (args.build_home) |h| {
                try env.put("HOME", h);
                try env.put("TMPDIR", h);
            }
        },
    }

    // Ensure PATH always exists when not explicitly stripped to empty in tests.
    if (env.get("PATH") == null) {
        try env.put("PATH", "/usr/bin:/bin");
    }

    return env;
}

fn isExecutableFile(allocator: Allocator, path: []const u8, path_z: [*:0]const u8) bool {
    if (std.c.access(path_z, std.c.X_OK) != 0) return false;
    const st = fsopen.statFollow(allocator, fsopen.CWD, path) catch return false;
    return st.kind == .file;
}

/// Resolves `tool` against `child_env["PATH"]` so `std.process.spawn` honors the
/// allowlisted/test PATH rather than mutating or consulting the ambient process PATH.
fn resolveExecutableAlloc(allocator: Allocator, tool: []const u8, path_env: []const u8) Error![]u8 {
    if (std.mem.indexOfScalar(u8, tool, '/') != null) {
        const z = try allocator.dupeSentinel(u8, tool, 0);
        defer allocator.free(z);
        if (!isExecutableFile(allocator, tool, z.ptr)) return Error.ToolNotFound;
        return try allocator.dupe(u8, tool);
    }
    var it = std.mem.splitScalar(u8, path_env, ':');
    while (it.next()) |dir| {
        if (dir.len == 0) continue;
        const candidate_z = try std.fmt.allocPrintSentinel(allocator, "{s}/{s}", .{ dir, tool }, 0);
        if (isExecutableFile(allocator, candidate_z, candidate_z.ptr)) {
            const out = try allocator.dupe(u8, candidate_z);
            allocator.free(candidate_z);
            return out;
        }
        allocator.free(candidate_z);
    }
    return Error.ToolNotFound;
}

fn setNonBlocking(fd: std.posix.fd_t) void {
    const flags = std.c.fcntl(fd, std.posix.F.GETFL, @as(c_int, 0));
    if (flags < 0) return;
    const OInt = @typeInfo(std.posix.O).@"struct".backing_integer.?;
    const o_nonblock: c_int = @intCast(@as(OInt, @bitCast(std.posix.O{ .NONBLOCK = true })));
    _ = std.c.fcntl(fd, std.posix.F.SETFL, flags | o_nonblock);
}

/// Fixed-size ring buffer retaining the LAST `STDERR_TAIL_CAP` (8 KiB) bytes of stderr
/// so long warning streams cannot crowd out the final error message.
const StderrTail = struct {
    buf: [STDERR_TAIL_CAP]u8 = undefined,
    len: usize = 0,
    head: usize = 0,
    truncated: bool = false,

    fn append(self: *StderrTail, chunk: []const u8) void {
        if (chunk.len == 0) return;
        if (chunk.len >= STDERR_TAIL_CAP) {
            @memcpy(&self.buf, chunk[chunk.len - STDERR_TAIL_CAP ..]);
            self.len = STDERR_TAIL_CAP;
            self.head = 0;
            self.truncated = true;
            return;
        }
        for (chunk) |b| {
            self.buf[self.head] = b;
            self.head = (self.head + 1) % STDERR_TAIL_CAP;
            if (self.len < STDERR_TAIL_CAP) {
                self.len += 1;
            } else {
                self.truncated = true;
            }
        }
    }

    fn toOwnedSlice(self: *const StderrTail, allocator: Allocator) Allocator.Error![]u8 {
        const out = try allocator.alloc(u8, self.len);
        if (self.len == 0) return out;
        if (!self.truncated) {
            @memcpy(out, self.buf[0..self.len]);
        } else {
            const first = STDERR_TAIL_CAP - self.head;
            @memcpy(out[0..first], self.buf[self.head..STDERR_TAIL_CAP]);
            @memcpy(out[first..], self.buf[0..self.head]);
        }
        return out;
    }

    fn printTail(self: *const StderrTail) void {
        if (self.len == 0) return;
        var flat: [STDERR_TAIL_CAP]u8 = undefined;
        if (!self.truncated) {
            @memcpy(flat[0..self.len], self.buf[0..self.len]);
        } else {
            const first = STDERR_TAIL_CAP - self.head;
            @memcpy(flat[0..first], self.buf[self.head..STDERR_TAIL_CAP]);
            @memcpy(flat[first..self.len], self.buf[0..self.head]);
        }
        const trimmed = std.mem.trim(u8, flat[0..self.len], " \t\r\n");
        if (trimmed.len == 0) return;
        if (self.truncated) {
            std.debug.print("... [earlier stderr truncated; showing last {d} bytes]\n", .{trimmed.len});
        }
        std.debug.print("{s}\n", .{trimmed});
    }
};

fn printFailureStderr(tool: []const u8, stderr_tail: *const StderrTail, status: Status) void {
    switch (status) {
        .exited => |code| std.debug.print("qpk: {s} exited with code {d}\n", .{ tool, code }),
        .signaled => |sig| std.debug.print("qpk: {s} terminated by signal {d}\n", .{ tool, sig }),
        .timed_out => std.debug.print("qpk: {s} timed out\n", .{tool}),
        .stopped => |sig| std.debug.print("qpk: {s} stopped by signal {d}\n", .{ tool, sig }),
        .unknown => |raw| std.debug.print("qpk: {s} terminated unexpectedly (status {d})\n", .{ tool, raw }),
    }
    stderr_tail.printTail();
}

fn killHardAndReap(child: *std.process.Child, io: std.Io) void {
    if (child.stdin) |f| {
        f.close(io);
        child.stdin = null;
    }
    if (child.stdout) |f| {
        f.close(io);
        child.stdout = null;
    }
    if (child.stderr) |f| {
        f.close(io);
        child.stderr = null;
    }
    if (child.id) |pid| {
        _ = std.posix.system.kill(pid, .KILL);
        var raw_status: c_int = 0;
        while (true) {
            const w = std.c.waitpid(pid, &raw_status, 0);
            if (w >= 0) break;
            if (std.posix.errno(w) != .INTR) break;
        }
        child.id = null;
    }
}

fn termToStatus(term: std.process.Child.Term) Status {
    return switch (term) {
        .exited => |code| .{ .exited = code },
        .signal => |sig| .{ .signaled = @intFromEnum(sig) },
        .stopped => |sig| .{ .stopped = @intFromEnum(sig) },
        .unknown => |raw| .{ .unknown = raw },
    };
}

fn waitWithDeadline(child: *std.process.Child, io: std.Io, deadline_ns: ?i96) Error!Status {
    if (deadline_ns == null) {
        const term = child.wait(io) catch return Error.IoFailed;
        return termToStatus(term);
    }
    const pid = child.id orelse return Error.IoFailed;
    const dl = deadline_ns.?;
    while (true) {
        var raw_status: c_int = 0;
        const wres = std.c.waitpid(pid, &raw_status, std.posix.W.NOHANG);
        if (wres == pid) {
            // Reaped child ourselves: clear handles so `defer child.kill` is a no-op.
            if (child.stdin) |f| {
                f.close(io);
                child.stdin = null;
            }
            if (child.stdout) |f| {
                f.close(io);
                child.stdout = null;
            }
            if (child.stderr) |f| {
                f.close(io);
                child.stderr = null;
            }
            child.id = null;
            const u_status: u32 = @bitCast(raw_status);
            if (std.posix.W.IFEXITED(u_status)) return .{ .exited = std.posix.W.EXITSTATUS(u_status) };
            if (std.posix.W.IFSIGNALED(u_status)) return .{ .signaled = @intFromEnum(std.posix.W.TERMSIG(u_status)) };
            if (std.posix.W.IFSTOPPED(u_status)) return .{ .stopped = @intFromEnum(std.posix.W.STOPSIG(u_status)) };
            return .{ .unknown = u_status };
        }
        if (wres < 0) {
            if (std.posix.errno(wres) == .INTR) continue;
            return Error.IoFailed;
        }
        const now = std.Io.Timestamp.now(io, .awake).nanoseconds;
        if (now >= dl) {
            killHardAndReap(child, io);
            return Error.TimedOut;
        }
        const rem_ns = dl - now;
        const sleep_ms: i64 = @intCast(@max(@as(i96, 1), @min(@divTrunc(rem_ns, std.time.ns_per_ms) + 1, 20)));
        const req: std.c.timespec = .{ .sec = 0, .nsec = @intCast(sleep_ms * std.time.ns_per_ms) };
        _ = std.c.nanosleep(&req, null);
    }
}

/// Private process spawner: sole call site of `std.process.spawn` in qpk.
fn spawnAndRun(
    allocator: Allocator,
    io: std.Io,
    tool_label: []const u8,
    argv: []const []const u8,
    cwd: Cwd,
    child_env: *const std.process.Environ.Map,
    stdin_data: ?[]const u8,
    inherit_stdio: bool,
    stdout_mode: StdoutMode,
    max_entries: usize,
    deadline_ms: ?u64,
    out_status: ?*Status,
) Error!RunResult {
    const child_cwd: std.process.Child.Cwd = switch (cwd) {
        .inherit => .inherit,
        .path => |p| .{ .path = p },
    };

    var child = std.process.spawn(io, .{
        .argv = argv,
        .environ_map = child_env,
        .cwd = child_cwd,
        .stdin = if (stdin_data != null) .pipe else .ignore,
        .stdout = if (inherit_stdio) .inherit else .pipe,
        .stderr = if (inherit_stdio) .inherit else .pipe,
    }) catch |err| switch (err) {
        error.FileNotFound, error.AccessDenied, error.PermissionDenied, error.InvalidExe, error.IsDir, error.NotDir => return Error.ToolNotFound,
        error.OutOfMemory => return Error.OutOfMemory,
        else => return Error.IoFailed,
    };
    defer killHardAndReap(&child, io);

    if (child.stdin) |f| setNonBlocking(f.handle);
    if (child.stdout) |f| setNonBlocking(f.handle);
    if (child.stderr) |f| setNonBlocking(f.handle);

    const start_ns = std.Io.Timestamp.now(io, .awake).nanoseconds;
    const deadline_ns: ?i96 = if (deadline_ms) |ms|
        start_ns + @as(i96, ms) * std.time.ns_per_ms
    else
        null;

    var stdout_buf: std.ArrayListUnmanaged(u8) = .empty;
    errdefer stdout_buf.deinit(allocator);
    var stderr_tail: StderrTail = .{};

    var stdin_off: usize = 0;
    const stdin_bytes = stdin_data orelse &.{};
    if (child.stdin != null and stdin_bytes.len == 0) {
        child.stdin.?.close(io);
        child.stdin = null;
    }

    var entry_count: usize = 0;
    var cur_line_len: usize = 0;
    var has_partial_line = false;
    var scratch: [16384]u8 = undefined;

    while (child.stdin != null or child.stdout != null or child.stderr != null) {
        var poll_timeout: i32 = -1;
        if (deadline_ns) |dl| {
            const now = std.Io.Timestamp.now(io, .awake).nanoseconds;
            if (now >= dl) {
                killHardAndReap(&child, io);
                if (out_status) |st| st.* = .timed_out;
                printFailureStderr(tool_label, &stderr_tail, .timed_out);
                return Error.TimedOut;
            }
            const rem_ms = @divTrunc(dl - now, std.time.ns_per_ms);
            poll_timeout = @intCast(@max(@as(i96, 1), @min(rem_ms, 500)));
        }

        var fds: [3]std.posix.pollfd = undefined;
        var nfds: usize = 0;
        var stdin_idx: ?usize = null;
        var stdout_idx: ?usize = null;
        var stderr_idx: ?usize = null;

        if (child.stdin) |f| {
            stdin_idx = nfds;
            fds[nfds] = .{ .fd = f.handle, .events = std.posix.POLL.OUT, .revents = 0 };
            nfds += 1;
        }
        if (child.stdout) |f| {
            stdout_idx = nfds;
            fds[nfds] = .{ .fd = f.handle, .events = std.posix.POLL.IN, .revents = 0 };
            nfds += 1;
        }
        if (child.stderr) |f| {
            stderr_idx = nfds;
            fds[nfds] = .{ .fd = f.handle, .events = std.posix.POLL.IN, .revents = 0 };
            nfds += 1;
        }

        _ = std.posix.poll(fds[0..nfds], poll_timeout) catch continue;

        if (stdin_idx) |idx| {
            const rev = fds[idx].revents;
            if (rev != 0) {
                if ((rev & (std.posix.POLL.ERR | std.posix.POLL.HUP | std.posix.POLL.NVAL)) != 0 and (rev & std.posix.POLL.OUT) == 0) {
                    child.stdin.?.close(io);
                    child.stdin = null;
                } else if ((rev & std.posix.POLL.OUT) != 0) {
                    const rem = stdin_bytes[stdin_off..];
                    var old_act: std.posix.Sigaction = undefined;
                    const ign_act: std.posix.Sigaction = .{
                        .handler = .{ .handler = std.posix.SIG.IGN },
                        .mask = std.posix.sigemptyset(),
                        .flags = 0,
                    };
                    std.posix.sigaction(.PIPE, &ign_act, &old_act);
                    const n_rc = std.c.write(child.stdin.?.handle, rem.ptr, rem.len);
                    std.posix.sigaction(.PIPE, &old_act, null);
                    if (n_rc > 0) {
                        stdin_off += @intCast(n_rc);
                        if (stdin_off >= stdin_bytes.len) {
                            child.stdin.?.close(io);
                            child.stdin = null;
                        }
                    } else if (n_rc == 0) {
                        child.stdin.?.close(io);
                        child.stdin = null;
                    } else {
                        const e = std.posix.errno(n_rc);
                        if (e != .AGAIN and e != .INTR) {
                            child.stdin.?.close(io);
                            child.stdin = null;
                        }
                    }
                }
            }
        }

        if (stdout_idx) |idx| {
            const rev = fds[idx].revents;
            if (rev != 0) {
                while (true) {
                    const n_rc = std.c.read(child.stdout.?.handle, &scratch, scratch.len);
                    if (n_rc > 0) {
                        const chunk = scratch[0..@intCast(n_rc)];
                        switch (stdout_mode) {
                            .discard => {},
                            .bytes => |cap| {
                                if (stdout_buf.items.len + chunk.len > cap) {
                                    killHardAndReap(&child, io);
                                    std.debug.print("qpk: {s} stdout exceeded limit of {d} bytes\n", .{ tool_label, cap });
                                    stderr_tail.printTail();
                                    return Error.OutputTooLarge;
                                }
                                try stdout_buf.appendSlice(allocator, chunk);
                            },
                            .stream_entries => {
                                for (chunk) |b| {
                                    if (b == '\n') {
                                        entry_count += 1;
                                        cur_line_len = 0;
                                        has_partial_line = false;
                                        if (entry_count > max_entries) {
                                            killHardAndReap(&child, io);
                                            std.debug.print("qpk: {s} archive listing exceeded {d} entries\n", .{ tool_label, max_entries });
                                            stderr_tail.printTail();
                                            return Error.ArchiveTooLarge;
                                        }
                                    } else {
                                        cur_line_len += 1;
                                        has_partial_line = true;
                                        if (cur_line_len > MAX_ARCHIVE_LINE_BYTES) {
                                            killHardAndReap(&child, io);
                                            std.debug.print("qpk: {s} archive listing line exceeded {d} bytes\n", .{ tool_label, MAX_ARCHIVE_LINE_BYTES });
                                            stderr_tail.printTail();
                                            return Error.OutputTooLarge;
                                        }
                                    }
                                }
                                try stdout_buf.appendSlice(allocator, chunk);
                            },
                        }
                    } else if (n_rc == 0) {
                        if (stdout_mode == .stream_entries and has_partial_line) {
                            entry_count += 1;
                            if (entry_count > max_entries) {
                                killHardAndReap(&child, io);
                                std.debug.print("qpk: {s} archive listing exceeded {d} entries\n", .{ tool_label, max_entries });
                                stderr_tail.printTail();
                                return Error.ArchiveTooLarge;
                            }
                        }
                        child.stdout.?.close(io);
                        child.stdout = null;
                        break;
                    } else {
                        const e = std.posix.errno(n_rc);
                        if (e == .AGAIN) break;
                        if (e == .INTR) continue;
                        child.stdout.?.close(io);
                        child.stdout = null;
                        break;
                    }
                }
            }
        }

        if (stderr_idx) |idx| {
            const rev = fds[idx].revents;
            if (rev != 0) {
                while (true) {
                    const n_rc = std.c.read(child.stderr.?.handle, &scratch, scratch.len);
                    if (n_rc > 0) {
                        stderr_tail.append(scratch[0..@intCast(n_rc)]);
                    } else if (n_rc == 0) {
                        child.stderr.?.close(io);
                        child.stderr = null;
                        break;
                    } else {
                        const e = std.posix.errno(n_rc);
                        if (e == .AGAIN) break;
                        if (e == .INTR) continue;
                        child.stderr.?.close(io);
                        child.stderr = null;
                        break;
                    }
                }
            }
        }
    }

    const status = waitWithDeadline(&child, io, deadline_ns) catch |err| {
        if (err == Error.TimedOut) {
            if (out_status) |st| st.* = .timed_out;
            printFailureStderr(tool_label, &stderr_tail, .timed_out);
        }
        return err;
    };
    if (out_status) |st| st.* = status;

    switch (status) {
        .exited => |code| {
            if (code != 0) {
                printFailureStderr(tool_label, &stderr_tail, status);
                return Error.Exited;
            }
        },
        .signaled => {
            printFailureStderr(tool_label, &stderr_tail, status);
            return Error.Signaled;
        },
        .timed_out => {
            printFailureStderr(tool_label, &stderr_tail, status);
            return Error.TimedOut;
        },
        .stopped, .unknown => {
            printFailureStderr(tool_label, &stderr_tail, status);
            return Error.Signaled;
        },
    }

    return .{
        .stdout = try stdout_buf.toOwnedSlice(allocator),
        .stderr = try stderr_tail.toOwnedSlice(allocator),
        .status = status,
    };
}

/// Runs an external tool according to its comptime `Purpose` policy row.
pub fn run(allocator: Allocator, io: std.Io, purpose: Purpose, args: Args) Error!RunResult {
    const spec = SPEC_TABLE.get(purpose);

    var auth_cfg: ?[]u8 = null;
    defer if (auth_cfg) |cfg| {
        @memset(cfg, 0);
        allocator.free(cfg);
    };
    if (spec.uses_hf_secret) {
        if (args.env_lookup.get("HF_TOKEN")) |tok| {
            auth_cfg = try buildCurlAuthConfig(allocator, tok);
        }
    }

    var child_env = try buildChildEnv(allocator, spec, args);
    defer child_env.deinit();

    const exe_path = try resolveExecutableAlloc(allocator, spec.tool, child_env.get("PATH") orelse "/usr/bin:/bin");
    defer allocator.free(exe_path);

    var argv: std.ArrayListUnmanaged([]const u8) = .empty;
    defer argv.deinit(allocator);
    try argv.append(allocator, exe_path);

    var max_fs_buf: [32]u8 = undefined;
    var effective_max_entries: usize = args.max_entries;

    switch (purpose) {
        .hf_api, .hf_download, .url_download => {
            const url = args.url orelse return Error.InsecureUrl;
            const proto = classifyCurlUrl(url) catch |err| {
                std.debug.print("qpk: refusing non-HTTPS URL '{s}' (only https:// and 127.0.0.1 loopback URLs are permitted)\n", .{url});
                return err;
            };
            // `-q` MUST be first so curl disables ~/.curlrc.
            try argv.appendSlice(allocator, &.{
                "-q",
                "-fsS",
                "-g",
                "-L",
                "--retry",
                "3",
                "--connect-timeout",
                "30",
                "--speed-limit",
                "1024",
                "--speed-time",
                "60",
            });
            switch (proto) {
                .https => try argv.appendSlice(allocator, &.{ "--proto", "=https", "--proto-redir", "=https" }),
                .loopback_http => try argv.appendSlice(allocator, &.{ "--proto", "=http", "--proto-redir", "=http", "--noproxy", "127.0.0.1" }),
            }
            if (purpose == .hf_download) {
                if (args.max_filesize) |sz| {
                    if (sz > 0) {
                        const sz_str = std.fmt.bufPrint(&max_fs_buf, "{d}", .{sz}) catch return Error.IoFailed;
                        try argv.appendSlice(allocator, &.{ "--max-filesize", sz_str });
                    }
                }
            }
            if (purpose == .hf_download or purpose == .url_download) {
                const out_p = args.out_path orelse return Error.IoFailed;
                try argv.appendSlice(allocator, &.{ "-o", out_p });
            }
            if (auth_cfg != null) {
                try argv.appendSlice(allocator, &.{ "-K", "-" });
            }
            try argv.appendSlice(allocator, &.{ "--", url });
        },
        .git_untrusted_fetch, .git_untrusted_meta => {
            try argv.appendSlice(allocator, &GIT_UNTRUSTED_ARGV_FLAGS);
            if (args.git_dir) |gd| {
                try argv.appendSlice(allocator, &.{ "-C", gd });
            }
            try argv.appendSlice(allocator, args.git_args);
        },
        .tar_list => {
            const path = args.archive_path orelse return Error.IoFailed;
            try argv.appendSlice(allocator, &.{ if (args.archive_verbose) "-tvf" else "-tf", path });
        },
        .zip_list => {
            const path = args.archive_path orelse return Error.IoFailed;
            if (args.archive_verbose) {
                // Allow a small slack for zip header/footer summary lines; exact entry check
                // still runs in `validateMembersWithLimits`.
                effective_max_entries = std.math.add(usize, args.max_entries, 16) catch std.math.maxInt(usize);
                try argv.appendSlice(allocator, &.{ "-Z", "-l", path });
            } else {
                try argv.appendSlice(allocator, &.{ "-Z1", path });
            }
        },
        .tar_extract => {
            const path = args.archive_path orelse return Error.IoFailed;
            const dir = args.extract_dir orelse return Error.IoFailed;
            const flag = switch (args.tar_extract_kind) {
                .tar_gz => "-xzf",
                .tar_xz => "-xJf",
                .tar_bz2 => "-xjf",
                .tar => "-xf",
            };
            try argv.appendSlice(allocator, &.{ flag, path, "-C", dir });
        },
        .zip_extract => {
            const path = args.archive_path orelse return Error.IoFailed;
            const dir = args.extract_dir orelse return Error.IoFailed;
            try argv.appendSlice(allocator, &.{ "-q", "-o", path, "-d", dir });
        },
        .copy_fs => {
            const src = args.copy_src orelse return Error.IoFailed;
            const dst = args.copy_dst orelse return Error.IoFailed;
            switch (args.copy_mode) {
                .recursive_no_deref => try argv.appendSlice(allocator, &.{ "-R", "-P", "--", src, dst }),
                .no_deref => try argv.appendSlice(allocator, &.{ "-P", "--", src, dst }),
                .force => try argv.appendSlice(allocator, &.{ "-f", "--", src, dst }),
                .plain => try argv.appendSlice(allocator, &.{ "--", src, dst }),
            }
        },
        .build_dep => {
            const cmd = args.build_cmd orelse return Error.IoFailed;
            try argv.appendSlice(allocator, &.{ "-c", cmd });
        },
    }

    const deadline_ms: ?u64 = if (builtin.is_test and args.test_deadline_ms != null)
        args.test_deadline_ms
    else
        spec.deadline_ms;

    return spawnAndRun(
        allocator,
        io,
        spec.tool,
        argv.items,
        args.cwd,
        &child_env,
        auth_cfg,
        spec.inherit_stdio,
        spec.stdout_mode,
        effective_max_entries,
        deadline_ms,
        args.out_status,
    );
}

/// Runs an external tool and discards captured stdout/stderr on success.
pub fn runVoid(allocator: Allocator, io: std.Io, purpose: Purpose, args: Args) Error!void {
    var res = try run(allocator, io, purpose, args);
    res.deinit(allocator);
}
