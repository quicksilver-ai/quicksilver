//! Single owner for starting external processes in Quickpack (`qpk`).
//!
//! `spawn` is private to this module. Callers select a `Purpose` enum tag and pass
//! structured `Args`; a comptime `SPEC_TABLE` fixes the executable, hardening flags,
//! environment allowlist, secret stdin channel, output limits, and wall-clock deadline.
//! Call sites never assemble raw curl/git hardening flags or raw child environments.

const std = @import("std");
const builtin = @import("builtin");
const fsopen = @import("fsopen");
const declaration = @import("declaration.zig");

const Allocator = std.mem.Allocator;

pub const Error = error{
    ToolNotFound,
    Exited,
    Signaled,
    OutputTooLarge,
    TimedOut,
    /// Git got no data, or got it too slowly, also in a second try if there was one.
    Stalled,
    /// Git, or its ssh, wanted to ask something on the terminal.
    WantsTerminal,
    ArchiveTooLarge,
    InsecureUrl,
    InvalidSecret,
    ReservedEnvKey,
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
    github_api,
    git_untrusted_fetch,
    git_untrusted_meta,
    git_publish,
    git_publish_remote,
    git_publish_batch,
    gh_release,
    tar_create,
    openssl_sign,
    ssh_keygen_sign,
    ssh_keygen_verify,
    tar_list,
    zip_list,
    tar_extract,
    zip_extract,
    copy_fs,
    build_dep,
    build_dep_argv,
    zig_build_runtime,
    zig_version,
    runner_script,
    runner_argv,
};

pub const EnvPolicy = enum {
    minimal,
    curl,
    git_fetch,
    git_publish,
    git_publish_remote,
    gh_release,
    tar_create,
    tar_read,
    ssh_sign,
    ssh_verify,
    build,
    /// Caller-built environment for `qpk run` scripts (`runner.zig` is the sole caller).
    script,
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
    inherit_stdin: bool = false,
    inherit_stdio: bool = false,
    /// When true, normal non-zero exits (and for `.runner_script`, signals) return `RunResult`
    /// with `.status` instead of printing a generic error banner and returning `Error.Exited`.
    return_nonzero_status: bool = false,
    /// When true, spawn the child as leader of its own process group (`pgid = 0`) and kill
    /// the whole process group after the child exits so background grandchildren in the
    /// group cannot outlive the command and write into the staged tree during or after scan.
    isolate_process_group: bool = false,
    stdout_mode: StdoutMode = .discard,
    deadline_ms: ?u64 = null,
    /// For git rows that change a repository: end git when it shows no sign of life for this long,
    /// or when its transfer is too slow (`GIT_LOW_SPEED`), and try once more.
    stall_ms: ?u64 = null,
};

pub const DEFAULT_STDOUT_CAP: usize = 16 * 1024 * 1024;
pub const PUBLISH_STDOUT_CAP: usize = 32 * 1024 * 1024;
/// Every name of a fetched commit must fit; a million files need about this much.
pub const GIT_LISTING_STDOUT_CAP: usize = 64 * 1024 * 1024;
pub const STDERR_TAIL_CAP: usize = 8 * 1024;
pub const MAX_ARCHIVE_LINE_BYTES: usize = 64 * 1024;
/// The most listing text that qpk keeps for one archive, over all listings of that archive.
/// 1,000,000 entries with ordinary names need about half of it.
pub const MAX_ARCHIVE_LISTING_BYTES: usize = 512 * 1024 * 1024;

/// Limits of one `tar_list` / `zip_list` run. `kept_bytes` is the listing text of the same
/// archive that the caller already holds; it counts towards `max_bytes`.
const ListingLimits = struct {
    /// Only for the refusal message.
    archive_path: []const u8 = "",
    max_entries: usize = 0,
    max_bytes: usize = MAX_ARCHIVE_LISTING_BYTES,
    kept_bytes: usize = 0,
};
pub const NON_DOWNLOAD_DEADLINE_MS: u64 = 120 * 1000;
/// The slowest transfer over HTTP that git accepts, in bytes per second over 60 seconds. GitHub
/// sometimes serves one connection at little more than 1 KB/s, where a fetch takes hours and a new
/// connection takes seconds. So the first try of a fetch wants more, and the second try, for a line
/// that really is that slow, does not.
const GIT_LOW_SPEED = "1024";
const GIT_FIRST_LOW_SPEED = "16384";
/// How long git may show no sign of life, for whatever reason. Git hands on data in packets of up to
/// 64 KB, and one packet takes 64 seconds at `GIT_LOW_SPEED`.
pub const GIT_STALL_MS: u64 = 120 * 1000;
pub const MAX_HF_TOKEN_BYTES: usize = 4096;
/// Headroom added to HF tree JSON file sizes for curl's `--max-filesize` because `curl -L`
/// enforces `--max-filesize` against intermediate HTTP 302 redirect response bodies as well as
/// the final payload (e.g. a 116-byte `generation_config.json` fails with curl 56 on a 200-byte
/// Hugging Face 302 redirect body without headroom).
pub const HF_REDIRECT_BODY_HEADROOM: u64 = 64 * 1024;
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
    .github_api = .{
        .tool = "curl",
        .env_policy = .curl,
        .uses_hf_secret = false,
        .return_nonzero_status = true,
        .stdout_mode = .{ .bytes = 16 * 1024 * 1024 },
        .deadline_ms = NON_DOWNLOAD_DEADLINE_MS,
    },
    .git_untrusted_fetch = .{
        .tool = "git",
        .env_policy = .git_fetch,
        .uses_hf_secret = false,
        .stdout_mode = .discard,
        .deadline_ms = null,
        // Git's helper for HTTP does not end with git, and it keeps the connection open.
        .isolate_process_group = true,
        .stall_ms = GIT_STALL_MS,
    },
    .git_untrusted_meta = .{
        .tool = "git",
        .env_policy = .git_fetch,
        .uses_hf_secret = false,
        .stdout_mode = .{ .bytes = GIT_LISTING_STDOUT_CAP },
        .deadline_ms = NON_DOWNLOAD_DEADLINE_MS,
    },
    .git_publish = .{
        .tool = "git",
        .env_policy = .git_publish,
        .uses_hf_secret = false,
        .return_nonzero_status = true,
        .stdout_mode = .{ .bytes = PUBLISH_STDOUT_CAP },
        .deadline_ms = NON_DOWNLOAD_DEADLINE_MS,
    },
    .git_publish_remote = .{
        .tool = "git",
        .env_policy = .git_publish_remote,
        .uses_hf_secret = false,
        .return_nonzero_status = true,
        .stdout_mode = .{ .bytes = DEFAULT_STDOUT_CAP },
        .deadline_ms = NON_DOWNLOAD_DEADLINE_MS,
    },
    .gh_release = .{
        .tool = "gh",
        .env_policy = .gh_release,
        .uses_hf_secret = false,
        .return_nonzero_status = true,
        .stdout_mode = .{ .bytes = PUBLISH_STDOUT_CAP },
        .deadline_ms = NON_DOWNLOAD_DEADLINE_MS,
    },
    .tar_create = .{
        .tool = "tar",
        .env_policy = .tar_create,
        .uses_hf_secret = false,
        .return_nonzero_status = true,
        .stdout_mode = .{ .bytes = 64 * 1024 },
        .deadline_ms = NON_DOWNLOAD_DEADLINE_MS,
    },
    .openssl_sign = .{
        .tool = "openssl",
        .env_policy = .minimal,
        .uses_hf_secret = false,
        .return_nonzero_status = true,
        .stdout_mode = .{ .bytes = 64 * 1024 },
        .deadline_ms = NON_DOWNLOAD_DEADLINE_MS,
    },
    .ssh_keygen_sign = .{
        .tool = "ssh-keygen",
        .env_policy = .ssh_sign,
        .uses_hf_secret = false,
        .return_nonzero_status = true,
        .stdout_mode = .{ .bytes = 64 * 1024 },
        .deadline_ms = NON_DOWNLOAD_DEADLINE_MS,
    },
    .ssh_keygen_verify = .{
        .tool = "ssh-keygen",
        .env_policy = .ssh_verify,
        .uses_hf_secret = false,
        .return_nonzero_status = true,
        .stdout_mode = .{ .bytes = 64 * 1024 },
        .deadline_ms = NON_DOWNLOAD_DEADLINE_MS,
    },
    // Streaming `git cat-file --batch` row for ODB commit extraction (`openBatch` only).
    .git_publish_batch = .{
        .tool = "git",
        .env_policy = .git_publish,
        .uses_hf_secret = false,
        .stdout_mode = .discard,
        .deadline_ms = null,
    },
    .tar_list = .{
        .tool = "tar",
        .env_policy = .tar_read,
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
        .env_policy = .tar_read,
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
        .isolate_process_group = true,
        .stdout_mode = .discard,
        .deadline_ms = null,
    },
    .build_dep_argv = .{
        .tool = "",
        .env_policy = .build,
        .uses_hf_secret = false,
        .inherit_stdio = true,
        .isolate_process_group = true,
        .stdout_mode = .discard,
        .deadline_ms = null,
    },
    .zig_build_runtime = .{
        .tool = "zig",
        .env_policy = .build,
        .uses_hf_secret = false,
        .inherit_stdio = true,
        .stdout_mode = .discard,
        .deadline_ms = null,
    },
    .zig_version = .{
        .tool = "zig",
        .env_policy = .minimal,
        .uses_hf_secret = false,
        .stdout_mode = .{ .bytes = 256 },
        .deadline_ms = 10_000,
    },
    // The rows that take a caller-built env map (`Args.script_env`), because `qpk run` / `qpk build`
    // pass the user's environment plus qpk's exports. `runner.zig` is the sole caller.
    .runner_script = .{
        .tool = "/bin/sh",
        .env_policy = .script,
        .uses_hf_secret = false,
        .inherit_stdin = true,
        .inherit_stdio = true,
        .return_nonzero_status = true,
        .stdout_mode = .discard,
        .deadline_ms = null,
    },
    .runner_argv = .{
        .tool = "",
        .env_policy = .script,
        .uses_hf_secret = false,
        .inherit_stdin = true,
        .inherit_stdio = true,
        .return_nonzero_status = true,
        .stdout_mode = .discard,
        .deadline_ms = null,
    },
});

/// Maps a child process termination status to a POSIX shell exit code (`128 + sig` on signal).
pub fn statusToExitCode(status: Status) u8 {
    return switch (status) {
        .exited => |code| code,
        .signaled => |sig| @intCast(@min(@as(u32, 255), 128 + sig)),
        .stopped => |sig| @intCast(@min(@as(u32, 255), 128 + sig)),
        .timed_out => 124,
        .unknown => 1,
    };
}

/// Parent-environment lookup used solely inside `tools.zig` when constructing child
/// environments. Zero mutable globals and zero `std.c.getenv` calls: production callers
/// pass `fromEnvironMapWithConfig` with `path`, `hf_token`, `gh_token`, and `github_token`
/// resolved once by `qsenv`; tests inject an explicit map without mutating process env.
pub const EnvLookup = struct {
    ctx: ?*const anyopaque = null,
    getFn: *const fn (ctx: ?*const anyopaque, key: [:0]const u8) ?[]const u8 = emptyGetEnv,
    /// `PATH` resolved once by `qsenv` (overrides parent map lookup when set).
    path_override: ?[]const u8 = null,
    /// `HF_TOKEN` resolved once by `qsenv` (overrides parent map lookup when set).
    hf_token_override: ?[]const u8 = null,
    /// `GH_TOKEN` resolved once by `qsenv` (overrides parent map lookup when set).
    gh_token_override: ?[]const u8 = null,
    /// `GITHUB_TOKEN` resolved once by `qsenv` (overrides parent map lookup when set).
    github_token_override: ?[]const u8 = null,

    pub fn get(self: EnvLookup, key: [:0]const u8) ?[]const u8 {
        if (std.mem.eql(u8, key, "PATH")) {
            if (self.path_override) |p| return p;
        } else if (std.mem.eql(u8, key, declaration.HF_TOKEN_VAR)) {
            if (self.hf_token_override) |t| return t;
        } else if (std.mem.eql(u8, key, declaration.GH_TOKEN_VAR)) {
            if (self.gh_token_override) |t| return t;
        } else if (std.mem.eql(u8, key, declaration.GITHUB_TOKEN_VAR)) {
            if (self.github_token_override) |t| return t;
        }
        return self.getFn(self.ctx, key);
    }

    /// Returns the effective non-empty GitHub bearer token (`GH_TOKEN` wins over `GITHUB_TOKEN`;
    /// an empty `GH_TOKEN` falls back to `GITHUB_TOKEN`).
    pub fn effectiveGithubToken(self: EnvLookup) ?[]const u8 {
        if (self.get(declaration.GH_TOKEN_VAR)) |t| {
            if (t.len > 0) return t;
        }
        if (self.get(declaration.GITHUB_TOKEN_VAR)) |t| {
            if (t.len > 0) return t;
        }
        return null;
    }

    pub fn fromMap(map: *const std.StringHashMapUnmanaged([]const u8)) EnvLookup {
        return .{
            .ctx = @ptrCast(map),
            .getFn = mapGetEnv,
        };
    }

    pub fn fromEnvironMap(map: *const std.process.Environ.Map) EnvLookup {
        return .{
            .ctx = @ptrCast(map),
            .getFn = environMapGetEnv,
        };
    }

    pub fn fromEnvironMapWithConfig(
        map: *const std.process.Environ.Map,
        build_path: []const u8,
        hf_token: ?[]const u8,
        gh_token: ?[]const u8,
        github_token: ?[]const u8,
    ) EnvLookup {
        return .{
            .ctx = @ptrCast(map),
            .getFn = environMapGetEnv,
            .path_override = build_path,
            .hf_token_override = hf_token,
            .gh_token_override = gh_token,
            .github_token_override = github_token,
        };
    }

    fn emptyGetEnv(_: ?*const anyopaque, _: [:0]const u8) ?[]const u8 {
        return null;
    }

    fn mapGetEnv(ctx: ?*const anyopaque, key: [:0]const u8) ?[]const u8 {
        const map: *const std.StringHashMapUnmanaged([]const u8) = @ptrCast(@alignCast(ctx.?));
        return map.get(key);
    }

    fn environMapGetEnv(ctx: ?*const anyopaque, key: [:0]const u8) ?[]const u8 {
        const map: *const std.process.Environ.Map = @ptrCast(@alignCast(ctx.?));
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
    /// Put the response headers before the body in stdout (`hf_api`).
    include_headers: bool = false,
    /// Output file path (`hf_download`, `url_download`).
    out_path: ?[]const u8 = null,
    /// Optional file size from HF tree JSON (`hf_download` `--max-filesize`).
    max_filesize: ?u64 = null,
    /// Resume an existing `.part` download via `curl -C -` (`hf_download` only).
    resume_partial: bool = false,
    /// Optional `-C <dir>` for git rows (`git_untrusted_fetch`, `git_untrusted_meta`, `git_publish`, `git_publish_batch`).
    git_dir: ?[]const u8 = null,
    /// Git subcommand arguments (`git_untrusted_fetch`, `git_untrusted_meta`, `git_publish`, `git_publish_remote`).
    git_args: []const []const u8 = &.{},
    /// Subcommand arguments for `gh_release`, `tar_create`, and `openssl_sign`.
    tool_args: []const []const u8 = &.{},
    /// Optional stdin payload (`git_publish` for `mktag` / `update-ref --stdin`).
    stdin_data: ?[]const u8 = null,
    /// Optional stdout byte cap override (must not exceed the row's `SPEC_TABLE` cap).
    stdout_cap_override: ?usize = null,
    /// Parent directory for `GIT_CEILING_DIRECTORIES` (git rows, `build_dep`, `zig_build_runtime`).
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
    /// Maximum listing text for one archive (`tar_list`, `zip_list`), `listing_bytes_kept` included.
    max_listing_bytes: usize = MAX_ARCHIVE_LISTING_BYTES,
    /// Listing text of the same archive that the caller already holds.
    listing_bytes_kept: usize = 0,
    /// Copy arguments (`copy_fs`).
    copy_mode: CopyMode = .plain,
    copy_src: ?[]const u8 = null,
    copy_dst: ?[]const u8 = null,
    /// Shell command string (`build_dep`, `runner_script`).
    build_cmd: ?[]const u8 = null,
    /// Direct executable + arguments vector (`build_dep_argv`, `runner_argv`; zero shell).
    build_argv: []const []const u8 = &.{},
    /// Zig CLI arguments (`zig_build_runtime`).
    zig_args: []const []const u8 = &.{},
    /// Scratch HOME/TMPDIR/ZIG_LOCAL_CACHE_DIR root path (`build_dep`, `zig_build_runtime`).
    build_home: ?[]const u8 = null,
    /// qpk-owned `ZIG_GLOBAL_CACHE_DIR` (`zig_build_runtime`).
    zig_global_cache_dir: ?[]const u8 = null,
    /// Overlay + recipe extra environment pairs (`build_dep`, `zig_build_runtime`).
    extra_env: []const ExtraEnvPair = &.{},
    /// Caller-built environment map, permitted ONLY for `.runner_script` / `.runner_argv` (`runner.zig`).
    script_env: ?*const std.process.Environ.Map = null,
    /// Optional held project lock fd inherited across `exec` ONLY by `.hf_download` (`curl`)
    /// so an orphaned download after `SIGKILL` continues holding `LOCK_EX` until it exits.
    inherit_lock_fd: ?fsopen.Fd = null,
    /// Test-only deadline override (ignored in non-test builds).
    test_deadline_ms: ?u64 = null,
    /// Test-only: arm `test_deadline_ms` after the child writes its first stdout byte
    /// (ignored in non-test builds). Lets timeout tests wait on a child readiness handshake
    /// before the deadline clock begins, eliminating spawn-latency races.
    test_deadline_after_stdout: bool = false,
    /// Test-only override of `stall_ms` (ignored in non-test builds).
    test_stall_ms: ?u64 = null,
    /// Test-only: the limit counts for try N only when this has reached N, so that a slow machine
    /// does not end git before the test server is silent.
    test_stall_gate: ?*const std.atomic.Value(u32) = null,
    /// Test-only override of git's seconds for a slow transfer.
    test_low_speed_time: ?[]const u8 = null,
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

const GIT_PUBLISH_ARGV_FLAGS = [_][]const u8{
    "--no-replace-objects",
    "-c",
    "core.hooksPath=/dev/null",
    "-c",
    "core.attributesFile=/dev/null",
    "-c",
    "init.templateDir=",
    "-c",
    "core.fsmonitor=false",
    "-c",
    "core.autocrlf=false",
    "-c",
    "safe.bareRepository=explicit",
    "-c",
    "filter.lfs.smudge=",
    "-c",
    "filter.lfs.process=",
    "-c",
    "filter.lfs.clean=",
    "-c",
    "filter.lfs.required=false",
    "-c",
    "tag.gpgSign=false",
    "-c",
    "gpg.program=",
};

fn resolveCeilingDirAlloc(allocator: Allocator, raw: []const u8) Error![]u8 {
    return (try fsopen.canonicalPathBestEffort(allocator, raw)) orelse try allocator.dupe(u8, raw);
}

/// Computes a path relative to the child build's working directory for `<base_dir>/<leaf>`.
/// Zig 0.17.1 rejects relative `.path` dependencies inside fetched packages when
/// `ZIG_LOCAL_PKG_DIR` is absolute (#1548), while accepting a path relative to the build root.
pub fn resolveRelativeBuildPathAlloc(
    allocator: Allocator,
    io: std.Io,
    cwd: Cwd,
    base_dir: []const u8,
    leaf: []const u8,
) Error![]u8 {
    const proc_cwd = std.process.currentPathAlloc(io, allocator) catch |err| switch (err) {
        error.OutOfMemory => return Error.OutOfMemory,
        else => return Error.IoFailed,
    };
    defer allocator.free(proc_cwd);
    const proc_canon = (try fsopen.canonicalPathBestEffort(allocator, proc_cwd)) orelse try allocator.dupe(u8, proc_cwd);
    defer allocator.free(proc_canon);

    const cwd_abs: []u8 = switch (cwd) {
        .inherit => try allocator.dupe(u8, proc_canon),
        .path => |p| blk_p: {
            if (try fsopen.canonicalPathBestEffort(allocator, p)) |canon| break :blk_p canon;
            if (std.fs.path.isAbsolute(p)) break :blk_p try allocator.dupe(u8, p);
            break :blk_p try std.fs.path.resolve(allocator, &.{ proc_canon, p });
        },
    };
    defer allocator.free(cwd_abs);

    const base_abs: []u8 = blk_b: {
        if (try fsopen.canonicalPathBestEffort(allocator, base_dir)) |canon| break :blk_b canon;
        if (std.fs.path.isAbsolute(base_dir)) break :blk_b try allocator.dupe(u8, base_dir);
        break :blk_b try std.fs.path.resolve(allocator, &.{ proc_canon, base_dir });
    };
    defer allocator.free(base_abs);

    const target_abs = try std.fmt.allocPrint(allocator, "{s}/{s}", .{ std.mem.trimEnd(u8, base_abs, "/"), leaf });
    defer allocator.free(target_abs);

    const rel = try std.fs.path.relative(allocator, cwd_abs, null, cwd_abs, target_abs);
    if (rel.len == 0) {
        allocator.free(rel);
        return try allocator.dupe(u8, ".");
    }
    return rel;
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

fn isReservedGitConfigEnvKey(key: []const u8) bool {
    return std.mem.startsWith(u8, key, "GIT_CONFIG_");
}

fn buildChildEnv(
    allocator: Allocator,
    io: std.Io,
    spec: PurposeSpec,
    args: Args,
) Error!std.process.Environ.Map {
    if (args.script_env != null and spec.env_policy != .script) {
        return Error.ReservedEnvKey;
    }
    if (spec.env_policy == .script) {
        const senv = args.script_env orelse return Error.IoFailed;
        return try senv.clone(allocator);
    }

    var env = std.process.Environ.Map.init(allocator);
    errdefer env.deinit();

    switch (spec.env_policy) {
        .minimal, .ssh_verify => {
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
            try env.put("GIT_HTTP_LOW_SPEED_LIMIT", if (spec.stall_ms != null) GIT_FIRST_LOW_SPEED else GIT_LOW_SPEED);
            try env.put("GIT_HTTP_LOW_SPEED_TIME", if (builtin.is_test) args.test_low_speed_time orelse "60" else "60");
            if (args.ceiling_dir) |cdir| {
                const resolved = try resolveCeilingDirAlloc(allocator, cdir);
                defer allocator.free(resolved);
                try env.put("GIT_CEILING_DIRECTORIES", resolved);
            }
        },
        .git_publish => {
            // Production callers always supply `PATH` via `EnvLookup.fromEnvironMapWithConfig(env_cfg.get(.path))`;
            // the `"/usr/bin:/bin"` fallback is unreachable in production and exists only for synthetic unit tests.
            const path_val = args.env_lookup.get("PATH") orelse "/usr/bin:/bin";
            try env.put("PATH", if (path_val.len > 0) path_val else "/usr/bin:/bin");
            try env.put("GIT_TERMINAL_PROMPT", "0");
            try env.put("GIT_NO_REPLACE_OBJECTS", "1");
            try env.put("GIT_LITERAL_PATHSPECS", "1");
            try env.put("GIT_CONFIG_NOSYSTEM", "1");
            try env.put("GIT_CONFIG_GLOBAL", "/dev/null");
            try env.put("GIT_TEMPLATE_DIR", "");
            try env.put("HOME", "");
            try env.put("XDG_CONFIG_HOME", "");
            for (args.extra_env) |kv| try env.put(kv.key, kv.value);
        },
        .git_publish_remote => {
            try copyAllowlistedKeys(&env, args.env_lookup, &MINIMAL_ALLOW_KEYS);
            try copyAllowlistedKeys(&env, args.env_lookup, &CURL_EXTRA_KEYS);
            try copyAllowlistedKeys(&env, args.env_lookup, &GIT_EXTRA_KEYS);
            try copyAllowlistedKeys(&env, args.env_lookup, &.{ "HOME", "GNUPGHOME", "GPG_TTY", "USER" });
            for (args.extra_env) |kv| try env.put(kv.key, kv.value);
            try env.put("GIT_TERMINAL_PROMPT", "0");
        },
        .gh_release => {
            // Pass through only `gh`'s standard auth/config variables (never `GH_REPO`, so
            // `--repo` derived from `--remote` is the single repository binding).
            try copyAllowlistedKeys(&env, args.env_lookup, &MINIMAL_ALLOW_KEYS);
            try copyAllowlistedKeys(&env, args.env_lookup, &CURL_EXTRA_KEYS);
            try copyAllowlistedKeys(&env, args.env_lookup, &.{ "HOME", "XDG_CONFIG_HOME", "GH_CONFIG_DIR", "GH_HOST", declaration.GH_TOKEN_VAR, declaration.GITHUB_TOKEN_VAR, "USER" });
            try env.put("GH_PROMPT_DISABLED", "1");
        },
        .tar_create => {
            try copyAllowlistedKeys(&env, args.env_lookup, &MINIMAL_ALLOW_KEYS);
            try env.put("COPYFILE_DISABLE", "1");
        },
        .tar_read => {
            try copyAllowlistedKeys(&env, args.env_lookup, &MINIMAL_ALLOW_KEYS);
            // The tar of a Mac hides members named `._*` and applies them to the file beside them.
            // One archive gives one tree on every machine, so they are files here as well.
            try env.put("TAR_READER_OPTIONS", "tar:!mac-ext");
        },
        .ssh_sign => {
            try copyAllowlistedKeys(&env, args.env_lookup, &MINIMAL_ALLOW_KEYS);
            try copyAllowlistedKeys(&env, args.env_lookup, &.{ "SSH_AUTH_SOCK", "SSH_ASKPASS", "SSH_ASKPASS_REQUIRE", "DISPLAY" });
        },
        .build => {
            // Unreachable fallback in production (`main.zig` always binds `path_override = env_cfg.get(.path)`).
            const path_val = args.env_lookup.get("PATH") orelse "/usr/bin:/bin";
            try env.put("PATH", path_val);
            if (args.env_lookup.get("GIT_ALLOW_PROTOCOL")) |proto| {
                try env.put("GIT_ALLOW_PROTOCOL", proto);
            }
            if (args.env_lookup.get("DEVELOPER_DIR")) |dev_dir| {
                if (dev_dir.len > 0) try env.put("DEVELOPER_DIR", dev_dir);
            }

            // Collect allowlisted parent GIT_CONFIG_* entries first, refuse any GIT_CONFIG_*
            // key from extra_env (recipe/overlay), and append qpk's 4 hardening keys LAST.
            var git_cfg: std.ArrayListUnmanaged(ExtraEnvPair) = .empty;
            defer git_cfg.deinit(allocator);
            try appendParentGitConfig(allocator, args.env_lookup, &git_cfg);

            for (args.extra_env) |pair| {
                if (std.mem.eql(u8, pair.key, declaration.HF_TOKEN_VAR)) continue;
                if (std.mem.eql(u8, pair.key, "GIT_CEILING_DIRECTORIES")) continue;
                if (isReservedGitConfigEnvKey(pair.key)) {
                    std.debug.print("qpk: build environment refuses reserved git config key '{s}'\n", .{pair.key});
                    return Error.ReservedEnvKey;
                }
                try env.put(pair.key, pair.value);
            }

            try git_cfg.appendSlice(allocator, &GIT_HARDENING_KV);
            try writeGitConfigEntries(&env, git_cfg.items);
            try env.put("GIT_TERMINAL_PROMPT", "0");

            if (args.ceiling_dir) |cdir| {
                const resolved = try resolveCeilingDirAlloc(allocator, cdir);
                defer allocator.free(resolved);
                try env.put("GIT_CEILING_DIRECTORIES", resolved);
            }
            if (args.build_home) |h| {
                try env.put("HOME", h);
                try env.put("TMPDIR", h);
                const local_cache = try std.fmt.allocPrint(allocator, "{s}/zig-local-cache", .{h});
                defer allocator.free(local_cache);
                try env.put("ZIG_LOCAL_CACHE_DIR", local_cache);
                const local_pkg = try resolveRelativeBuildPathAlloc(allocator, io, args.cwd, h, "zig-local-pkg");
                defer allocator.free(local_pkg);
                try env.put("ZIG_LOCAL_PKG_DIR", local_pkg);
            }
            if (args.zig_global_cache_dir) |zcache| {
                try env.put("ZIG_GLOBAL_CACHE_DIR", zcache);
            }
        },
        .script => unreachable,
    }

    // Ensure PATH always exists when not explicitly stripped to empty in tests
    // (unreachable in production where `main.zig` supplies `env_cfg.get(.path)`).
    if (env.get("PATH") == null) {
        try env.put("PATH", "/usr/bin:/bin");
    }

    return env;
}

/// Resolves `tool` against `child_env["PATH"]` so `std.process.spawn` honors the
/// allowlisted/test PATH rather than mutating or consulting the ambient process PATH.
fn resolveExecutableAlloc(allocator: Allocator, tool: []const u8, path_env: []const u8) Error![]u8 {
    if (std.mem.indexOfScalar(u8, tool, '/') != null) {
        if (!fsopen.isExecutableFile(allocator, tool)) return Error.ToolNotFound;
        return try allocator.dupe(u8, tool);
    }
    var it = std.mem.splitScalar(u8, path_env, ':');
    while (it.next()) |dir| {
        if (dir.len == 0) continue;
        const candidate = try std.fmt.allocPrint(allocator, "{s}/{s}", .{ dir, tool });
        defer allocator.free(candidate);
        if (fsopen.isExecutableFile(allocator, candidate)) {
            return try allocator.dupe(u8, candidate);
        }
    }
    return Error.ToolNotFound;
}

/// Returns true if the executable for `purpose` exists on `env_lookup`'s PATH
/// (matching `buildChildEnv` + `resolveExecutableAlloc` without spawning a child).
pub fn isToolAvailable(allocator: Allocator, purpose: Purpose, env_lookup: EnvLookup) Allocator.Error!bool {
    const spec = SPEC_TABLE.get(purpose);
    const tool = spec.tool;
    if (tool.len == 0) return false;
    if (std.mem.indexOfScalar(u8, tool, '/') != null) {
        return fsopen.isExecutableFile(allocator, tool);
    }
    const raw_path = env_lookup.get("PATH");
    const path_env: []const u8 = if (spec.env_policy == .git_publish)
        (if (raw_path) |p| (if (p.len > 0) p else "/usr/bin:/bin") else "/usr/bin:/bin")
    else
        (raw_path orelse "/usr/bin:/bin");
    var it = std.mem.splitScalar(u8, path_env, ':');
    while (it.next()) |dir| {
        if (dir.len == 0) continue;
        const candidate = try std.fmt.allocPrint(allocator, "{s}/{s}", .{ dir, tool });
        defer allocator.free(candidate);
        if (fsopen.isExecutableFile(allocator, candidate)) return true;
    }
    return false;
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
        var lines = std.mem.splitScalar(u8, trimmed, '\n');
        while (lines.next()) |line| {
            // Of a progress line that a tool wrote again and again, only the last state.
            const last = std.mem.trimEnd(u8, line, "\r");
            const from = if (std.mem.lastIndexOfScalar(u8, last, '\r')) |i| i + 1 else 0;
            std.debug.print("{s}\n", .{last[from..]});
        }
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

var g_active_pgid: std.atomic.Value(i32) = .init(0);
var g_caught_signal: std.atomic.Value(u8) = .init(0);

fn caughtSignalCode(sig: std.posix.SIG) u8 {
    return switch (sig) {
        .INT => 1,
        .TERM => 2,
        .HUP => 3,
        else => 0,
    };
}

fn caughtSignalFromCode(code: u8) std.posix.SIG {
    return switch (code) {
        1 => .INT,
        2 => .TERM,
        3 => .HUP,
        else => .TERM,
    };
}

fn forwardChildSignalHandler(sig: std.posix.SIG) callconv(.c) void {
    const code = caughtSignalCode(sig);
    if (code != 0) {
        _ = g_caught_signal.cmpxchgStrong(0, code, .release, .monotonic);
    }
    const pgid = g_active_pgid.load(.acquire);
    if (pgid > 0) {
        _ = std.posix.system.kill(-@as(std.posix.pid_t, @intCast(pgid)), sig);
    }
}

const ForwardedSignals = [_]std.posix.SIG{ .INT, .TERM, .HUP };

const ChildSignalGuard = struct {
    active: bool = false,
    installed: [ForwardedSignals.len]bool = .{ false, false, false },
    prev: [ForwardedSignals.len]std.posix.Sigaction = undefined,

    fn install(enable: bool) ChildSignalGuard {
        var guard: ChildSignalGuard = .{};
        if (!enable) return guard;
        g_active_pgid.store(0, .release);
        g_caught_signal.store(0, .release);
        const sa: std.posix.Sigaction = .{
            .handler = .{ .handler = forwardChildSignalHandler },
            .mask = std.posix.sigemptyset(),
            .flags = 0, // no SA_RESTART so poll(2) / waitpid(2) wake immediately on signal
        };
        for (ForwardedSignals, 0..) |sig, i| {
            var old: std.posix.Sigaction = undefined;
            std.posix.sigaction(sig, &sa, &old);
            if (old.handler.handler == std.posix.SIG.IGN) {
                // Respect caller-ignored signals (e.g., nohup SIGHUP).
                std.posix.sigaction(sig, &old, null);
                continue;
            }
            guard.prev[i] = old;
            guard.installed[i] = true;
        }
        guard.active = true;
        return guard;
    }

    fn setPgid(self: *const ChildSignalGuard, pgid: std.posix.pid_t) void {
        if (!self.active) return;
        g_active_pgid.store(@intCast(pgid), .release);
    }

    fn restore(self: *ChildSignalGuard) void {
        if (!self.active) return;
        g_active_pgid.store(0, .release);
        for (ForwardedSignals, 0..) |sig, i| {
            if (self.installed[i]) {
                std.posix.sigaction(sig, &self.prev[i], null);
                self.installed[i] = false;
            }
        }
        self.active = false;
    }
};

fn terminateChildGroupAndExit(
    child: *std.process.Child,
    io: std.Io,
    pgid: ?std.posix.pid_t,
    sig_code: u8,
) noreturn {
    const sig = caughtSignalFromCode(sig_code);
    if (pgid) |p| {
        // Forward the caught signal to the child's process group, wait briefly for a clean
        // exit, then force-kill and reap the leader and drain any surviving descendants.
        _ = std.posix.system.kill(-p, sig);
        var waited: usize = 0;
        while (waited < 400) : (waited += 1) {
            if (child.id) |pid| {
                var raw_status: c_int = 0;
                const w = std.c.waitpid(pid, &raw_status, std.posix.W.NOHANG);
                if (w == pid or (w < 0 and std.posix.errno(w) != .INTR)) {
                    child.id = null;
                }
            }
            if (child.id == null) break;
            const req: std.c.timespec = .{ .sec = 0, .nsec = 5 * std.time.ns_per_ms };
            _ = std.c.nanosleep(&req, null);
        }
        killHardAndReap(child, io, true);
        killProcessGroupAndDrain(p);
    } else {
        killHardAndReap(child, io, false);
    }
    exitBySignal(sig);
}

/// Ends qpk with the signal that it caught.
fn exitBySignal(sig: std.posix.SIG) noreturn {
    g_active_pgid.store(0, .release);
    const dfl: std.posix.Sigaction = .{
        .handler = .{ .handler = std.posix.SIG.DFL },
        .mask = std.posix.sigemptyset(),
        .flags = 0,
    };
    std.posix.sigaction(sig, &dfl, null);
    _ = std.c.pthread_kill(std.c.pthread_self(), sig);
    std.process.exit(@intCast(128 + @backingInt(sig)));
}

fn killProcessGroupAndDrain(pgid: std.posix.pid_t) void {
    // Kill every surviving descendant in the child's process group and poll briefly
    // until ESRCH so no background child in the build's process group can write to
    // the staged directory while `admitTree` / `scanPackage` / tree-hash run.
    var attempt: usize = 0;
    while (attempt < 50) : (attempt += 1) {
        const rc = std.posix.system.kill(-pgid, .KILL);
        if (std.posix.errno(rc) == .SRCH) return;
        const req: std.c.timespec = .{ .sec = 0, .nsec = 5 * std.time.ns_per_ms };
        _ = std.c.nanosleep(&req, null);
    }
}

fn killHardAndReap(child: *std.process.Child, io: std.Io, own_pgid: bool) void {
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
        if (own_pgid) {
            // Child was spawned with pgid=0 (leader of its own process group); kill the whole group
            // so background grandchildren cannot survive a timeout or early abort.
            _ = std.posix.system.kill(-pid, .KILL);
        }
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

/// Whether no process of the group is left. `CONT` does nothing to a process that runs.
fn groupIsGone(pgid: std.posix.pid_t) bool {
    return std.posix.errno(std.posix.system.kill(-pgid, .CONT)) == .SRCH;
}

/// Reads the rest of a pipe of the child. Returns whether every process that held its other end has
/// closed it. In a container whose first process does not collect ended ones, they stay in the group
/// for ever, but their pipes are closed.
fn pipeIsClosed(fd: std.posix.fd_t) bool {
    var buf: [4096]u8 = undefined;
    while (true) {
        const n = std.c.read(fd, &buf, buf.len);
        if (n == 0) return true;
        if (n < 0) return false;
    }
}

/// Asks the group of the child to end, so that git removes its lock files, and ends it hard if it does
/// not do so in time. Git alone is not enough: its helper lives on, and holds the connection and
/// perhaps a lock file. Returns whether the whole group ended without force.
fn endGroupAndReap(child: *std.process.Child, pgid: std.posix.pid_t, io: std.Io, grace_ms: u64) bool {
    _ = std.posix.system.kill(-pgid, .TERM);
    // A process that stands still gets the first signal only when it goes on.
    _ = std.posix.system.kill(-pgid, .CONT);
    var ended = false;
    const end = std.Io.Timestamp.now(io, .awake).nanoseconds + @as(i96, grace_ms) * std.time.ns_per_ms;
    while (!ended and std.Io.Timestamp.now(io, .awake).nanoseconds < end) {
        if (child.id != null) {
            var raw_status: c_int = 0;
            const w = std.c.waitpid(pgid, &raw_status, std.posix.W.NOHANG);
            if (w == pgid) child.id = null;
            if (w < 0 and std.posix.errno(w) != .INTR) break;
        }
        const out_closed = if (child.stdout) |f| pipeIsClosed(f.handle) else true;
        const err_closed = if (child.stderr) |f| pipeIsClosed(f.handle) else true;
        ended = child.id == null and (groupIsGone(pgid) or (out_closed and err_closed));
        const req: std.c.timespec = .{ .sec = 0, .nsec = 5 * std.time.ns_per_ms };
        if (!ended) _ = std.c.nanosleep(&req, null);
    }
    killHardAndReap(child, io, true);
    killProcessGroupAndDrain(pgid);
    return ended;
}

const Stall = struct {
    limit_ms: u64,
    /// The checkout that git works on.
    checkout: []const u8,
    /// Set when git had to be killed. Its lock file or its half-made folder can still be there, so a
    /// second try would fail with a message about them.
    killed: bool = false,
    /// Set when git ended by itself because the transfer was too slow.
    slow: bool = false,
    tries: u32 = 1,
    gate: ?*const std.atomic.Value(u32) = null,

    /// curl's text for a transfer below `GIT_HTTP_LOW_SPEED_LIMIT`. Git hands it on.
    const SLOW_TEXT = "Operation too slow";

    /// Whether the limit counts already. Always, outside tests.
    fn counts(self: *const Stall) bool {
        const gate = self.gate orelse return true;
        return gate.load(.acquire) >= self.tries;
    }

    /// The size of the packs in the checkout, which grows while git receives one, also when git
    /// reports no progress.
    fn packBytes(self: *const Stall, a: Allocator) Allocator.Error!u64 {
        const path = try std.fmt.allocPrint(a, "{s}/.git/objects/pack", .{self.checkout});
        defer a.free(path);
        return readPackBytes(a, path) catch |err| return if (err == error.OutOfMemory) error.OutOfMemory else 0;
    }

    fn readPackBytes(a: Allocator, path: []const u8) fsopen.Error!u64 {
        var dir = (try fsopen.openDirOptional(a, fsopen.CWD, path, .{ .source = .typed, .max_bytes = 0 })) orelse return 0;
        defer dir.close();
        var it = try fsopen.iterate(a, dir.fd);
        defer it.deinit();
        var total: u64 = 0;
        while (try it.next()) |entry| total +|= (try fsopen.statNoFollow(a, dir.fd, entry.name)).size;
        return total;
    }
};

fn termToStatus(term: std.process.Child.Term) Status {
    return switch (term) {
        .exited => |code| .{ .exited = code },
        .signal => |sig| .{ .signaled = @backingInt(sig) },
        .stopped => |sig| .{ .stopped = @backingInt(sig) },
        .unknown => |raw| .{ .unknown = raw },
    };
}

fn rawToStatus(raw_status: c_int) Status {
    const raw: u32 = @bitCast(raw_status);
    if (std.posix.W.IFEXITED(raw)) return .{ .exited = std.posix.W.EXITSTATUS(raw) };
    if (std.posix.W.IFSIGNALED(raw)) return .{ .signaled = @backingInt(std.posix.W.TERMSIG(raw)) };
    if (std.posix.W.IFSTOPPED(raw)) return .{ .stopped = @backingInt(std.posix.W.STOPSIG(raw)) };
    return .{ .unknown = raw };
}

fn waitWithDeadline(child: *std.process.Child, io: std.Io, deadline_ns: ?i96, own_pgid: bool) Error!Status {
    if (deadline_ns == null and !own_pgid) {
        const term = child.wait(io) catch return Error.IoFailed;
        return termToStatus(term);
    }
    const pid = child.id orelse return Error.IoFailed;
    if (deadline_ns == null) {
        // Blocking waitpid without SA_RESTART so a forwarded SIGINT/SIGTERM/SIGHUP breaks out
        // immediately via EINTR instead of being swallowed by std.process.Child.wait.
        while (true) {
            const caught = g_caught_signal.load(.acquire);
            if (caught != 0) terminateChildGroupAndExit(child, io, pid, caught);
            var raw_status: c_int = 0;
            const wres = std.c.waitpid(pid, &raw_status, 0);
            if (wres == pid) {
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
                return rawToStatus(raw_status);
            }
            if (wres < 0) {
                if (std.posix.errno(wres) == .INTR) continue;
                return Error.IoFailed;
            }
        }
    }
    const dl = deadline_ns.?;
    while (true) {
        if (own_pgid) {
            const caught = g_caught_signal.load(.acquire);
            if (caught != 0) terminateChildGroupAndExit(child, io, pid, caught);
        }
        var raw_status: c_int = 0;
        const wres = std.c.waitpid(pid, &raw_status, std.posix.W.NOHANG);
        if (wres == pid) {
            // Reaped child ourselves: clear handles so `defer killHardAndReap` is a no-op.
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
            return rawToStatus(raw_status);
        }
        if (wres < 0) {
            if (std.posix.errno(wres) == .INTR) continue;
            return Error.IoFailed;
        }
        const now = std.Io.Timestamp.now(io, .awake).nanoseconds;
        if (now >= dl) {
            killHardAndReap(child, io, own_pgid);
            return Error.TimedOut;
        }
        const rem_ns = dl - now;
        const sleep_ms: i64 = @intCast(@max(@as(i96, 1), @min(@divTrunc(rem_ns, std.time.ns_per_ms) + 1, 20)));
        const req: std.c.timespec = .{ .sec = 0, .nsec = @intCast(sleep_ms * std.time.ns_per_ms) };
        _ = std.c.nanosleep(&req, null);
    }
}

/// Private process spawner: sole call site of `std.process.spawn` in qpk (shared by `run` and `openBatch`).
fn spawnAndRun(
    allocator: Allocator,
    io: std.Io,
    tool_label: []const u8,
    argv: []const []const u8,
    cwd: Cwd,
    child_env: *const std.process.Environ.Map,
    stdin_data: ?[]const u8,
    inherit_stdin: bool,
    inherit_stdio: bool,
    return_nonzero_status: bool,
    allow_signal_status: bool,
    isolate_process_group: bool,
    inherit_lock_fd: ?fsopen.Fd,
    stdout_mode: StdoutMode,
    listing: ListingLimits,
    deadline_ms: ?u64,
    stall: ?*Stall,
    defer_deadline_until_stdout: bool,
    out_status: ?*Status,
) Error!RunResult {
    const child_cwd: std.process.Child.Cwd = switch (cwd) {
        .inherit => .inherit,
        .path => |p| .{ .path = p },
    };
    const own_pgid = isolate_process_group or deadline_ms != null;
    var sig_guard = ChildSignalGuard.install(own_pgid);
    defer sig_guard.restore();

    var inherit_buf = [_]@TypeOf(fsopen.asInheritFile(0)){undefined};
    const inherit_files = if (inherit_lock_fd) |lfd| blk_if: {
        inherit_buf[0] = fsopen.asInheritFile(lfd);
        break :blk_if inherit_buf[0..1];
    } else inherit_buf[0..0];

    var child = std.process.spawn(io, .{
        .argv = argv,
        .environ_map = child_env,
        .cwd = child_cwd,
        .stdin = if (stdin_data != null) .pipe else if (inherit_stdin) .inherit else .ignore,
        .stdout = if (inherit_stdio) .inherit else .pipe,
        .stderr = if (inherit_stdio) .inherit else .pipe,
        .inherit_files = inherit_files,
        .pgid = if (own_pgid) 0 else null,
    }) catch |err| switch (err) {
        error.FileNotFound, error.AccessDenied, error.PermissionDenied, error.InvalidExe, error.IsDir, error.NotDir => return Error.ToolNotFound,
        error.OutOfMemory => return Error.OutOfMemory,
        else => return Error.IoFailed,
    };
    const child_pgid = child.id;
    // LIFO defer order: killHardAndReap reaps the leader first so killProcessGroupAndDrain
    // immediately observes ESRCH instead of spinning on a zombie leader.
    defer if (isolate_process_group) {
        if (child_pgid) |pgid| killProcessGroupAndDrain(pgid);
    };
    defer killHardAndReap(&child, io, own_pgid);

    if (child_pgid) |pgid| {
        sig_guard.setPgid(pgid);
        if (own_pgid) {
            const caught = g_caught_signal.load(.acquire);
            if (caught != 0) terminateChildGroupAndExit(&child, io, pgid, caught);
        }
    }

    if (child.stdin) |f| setNonBlocking(f.handle);
    if (child.stdout) |f| setNonBlocking(f.handle);
    if (child.stderr) |f| setNonBlocking(f.handle);

    const start_ns = std.Io.Timestamp.now(io, .awake).nanoseconds;
    var waiting_for_stdout_ready = builtin.is_test and defer_deadline_until_stdout and deadline_ms != null;
    // Bounded safety cap while awaiting the child's readiness byte so a wedged test child cannot hang.
    const ready_handshake_cap_ms: u64 = 10_000;
    var deadline_ns: ?i96 = if (deadline_ms) |ms|
        start_ns + @as(i96, if (waiting_for_stdout_ready) @max(ms, ready_handshake_cap_ms) else ms) * std.time.ns_per_ms
    else
        null;

    var last_sign_ns = start_ns;
    var last_look_ns = start_ns;
    var pack_bytes: u64 = 0;
    var ended_status: ?Status = null;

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
        if (own_pgid) {
            const caught = g_caught_signal.load(.acquire);
            if (caught != 0) terminateChildGroupAndExit(&child, io, child_pgid, caught);
        }
        var poll_timeout: i32 = -1;
        if (deadline_ns) |dl| {
            const now = std.Io.Timestamp.now(io, .awake).nanoseconds;
            if (now >= dl) {
                killHardAndReap(&child, io, own_pgid);
                if (out_status) |st| st.* = .timed_out;
                printFailureStderr(tool_label, &stderr_tail, .timed_out);
                return Error.TimedOut;
            }
            const rem_ms = @divTrunc(dl - now, std.time.ns_per_ms);
            poll_timeout = @intCast(@max(@as(i96, 1), @min(rem_ms, 500)));
        }
        if (stall) |s| poll_timeout = @intCast(@max(1, @min(s.limit_ms / 4, 500)));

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

        const ready = std.posix.poll(fds[0..nfds], poll_timeout) catch continue;
        if (stall) |s| {
            const now = std.Io.Timestamp.now(io, .awake).nanoseconds;
            const before = pack_bytes;
            if (ready == 0) pack_bytes = try s.packBytes(allocator);
            if (ready == 0) if (child.id) |pid| {
                var raw_status: c_int = 0;
                if (std.c.waitpid(pid, &raw_status, std.posix.W.NOHANG | std.posix.W.UNTRACED) == pid) {
                    const seen = rawToStatus(raw_status);
                    if (seen == .stopped) {
                        // A group in the background that reads from the terminal is stopped as a whole.
                        _ = endGroupAndReap(&child, child_pgid.?, io, @min(s.limit_ms, 5000));
                        return Error.WantsTerminal;
                    }
                    // Git has ended, and a helper still holds the pipes.
                    ended_status = seen;
                    child.id = null;
                }
            };
            // Much longer than one `poll`: qpk itself was stopped (Ctrl-Z), and git could not be seen.
            const paused = now - last_look_ns > 5 * std.time.ns_per_s;
            last_look_ns = now;
            if (ready > 0 or pack_bytes != before or paused or !s.counts()) {
                last_sign_ns = now;
            } else if (now - last_sign_ns >= @as(i96, s.limit_ms) * std.time.ns_per_ms) {
                s.killed = !endGroupAndReap(&child, child_pgid.?, io, @min(s.limit_ms, 5000));
                if (out_status) |st| st.* = .timed_out;
                return Error.Stalled;
            }
        }
        if (own_pgid) {
            const caught = g_caught_signal.load(.acquire);
            if (caught != 0) terminateChildGroupAndExit(&child, io, child_pgid, caught);
        }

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
                        if (builtin.is_test and waiting_for_stdout_ready) {
                            waiting_for_stdout_ready = false;
                            deadline_ns = std.Io.Timestamp.now(io, .awake).nanoseconds +
                                @as(i96, deadline_ms.?) * std.time.ns_per_ms;
                        }
                        const chunk = scratch[0..@intCast(n_rc)];
                        switch (stdout_mode) {
                            .discard => {},
                            .bytes => |cap| {
                                if (stdout_buf.items.len + chunk.len > cap) {
                                    killHardAndReap(&child, io, own_pgid);
                                    std.debug.print("qpk: {s} stdout exceeded limit of {d} bytes\n", .{ tool_label, cap });
                                    stderr_tail.printTail();
                                    return Error.OutputTooLarge;
                                }
                                try stdout_buf.appendSlice(allocator, chunk);
                            },
                            .stream_entries => {
                                if (listing.kept_bytes +| stdout_buf.items.len +| chunk.len > listing.max_bytes) {
                                    killHardAndReap(&child, io, own_pgid);
                                    std.debug.print("qpk: the listing of archive '{s}' exceeded the limit of {d} bytes\n", .{ listing.archive_path, listing.max_bytes });
                                    stderr_tail.printTail();
                                    return Error.ArchiveTooLarge;
                                }
                                for (chunk) |b| {
                                    if (b == '\n') {
                                        entry_count += 1;
                                        cur_line_len = 0;
                                        has_partial_line = false;
                                        if (entry_count > listing.max_entries) {
                                            killHardAndReap(&child, io, own_pgid);
                                            std.debug.print("qpk: {s} archive listing exceeded {d} entries\n", .{ tool_label, listing.max_entries });
                                            stderr_tail.printTail();
                                            return Error.ArchiveTooLarge;
                                        }
                                    } else {
                                        cur_line_len += 1;
                                        has_partial_line = true;
                                        if (cur_line_len > MAX_ARCHIVE_LINE_BYTES) {
                                            killHardAndReap(&child, io, own_pgid);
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
                            if (entry_count > listing.max_entries) {
                                killHardAndReap(&child, io, own_pgid);
                                std.debug.print("qpk: {s} archive listing exceeded {d} entries\n", .{ tool_label, listing.max_entries });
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
                        if (e == .INTR) {
                            if (own_pgid) {
                                const caught = g_caught_signal.load(.acquire);
                                if (caught != 0) terminateChildGroupAndExit(&child, io, child_pgid, caught);
                            }
                            continue;
                        }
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
                        if (e == .INTR) {
                            if (own_pgid) {
                                const caught = g_caught_signal.load(.acquire);
                                if (caught != 0) terminateChildGroupAndExit(&child, io, child_pgid, caught);
                            }
                            continue;
                        }
                        child.stderr.?.close(io);
                        child.stderr = null;
                        break;
                    }
                }
            }
        }
    }

    const status = ended_status orelse waitWithDeadline(&child, io, deadline_ns, own_pgid) catch |err| {
        if (err == Error.TimedOut) {
            if (out_status) |st| st.* = .timed_out;
            printFailureStderr(tool_label, &stderr_tail, .timed_out);
        }
        return err;
    };
    if (own_pgid) {
        const caught = g_caught_signal.load(.acquire);
        if (caught != 0) terminateChildGroupAndExit(&child, io, child_pgid, caught);
    }
    if (out_status) |st| st.* = status;

    switch (status) {
        .exited => |code| {
            if (code != 0 and !return_nonzero_status) {
                if (stall) |s| {
                    const text = try stderr_tail.toOwnedSlice(allocator);
                    defer allocator.free(text);
                    s.slow = std.mem.indexOf(u8, text, Stall.SLOW_TEXT) != null;
                    if (s.slow) return Error.Stalled;
                }
                printFailureStderr(tool_label, &stderr_tail, status);
                return Error.Exited;
            }
        },
        .signaled => {
            if (!allow_signal_status) {
                printFailureStderr(tool_label, &stderr_tail, status);
                return Error.Signaled;
            }
        },
        .timed_out => {
            printFailureStderr(tool_label, &stderr_tail, status);
            return Error.TimedOut;
        },
        .stopped, .unknown => {
            if (!allow_signal_status) {
                printFailureStderr(tool_label, &stderr_tail, status);
                return Error.Signaled;
            }
        },
    }

    const stdout = try stdout_buf.toOwnedSlice(allocator);
    errdefer allocator.free(stdout);
    const stderr = try stderr_tail.toOwnedSlice(allocator);
    return .{
        .stdout = stdout,
        .stderr = stderr,
        .status = status,
    };
}

/// Streaming bidirectional pipe handle for `.git_publish_batch` (`git cat-file --batch`).
/// The child runs in its own process group (`pgid=0`); `deinit` kills the entire group
/// and reaps the child if `finish` was not already reached cleanly.
pub const BatchPipe = struct {
    child: std.process.Child,
    io: std.Io,

    pub fn writeStdinAll(self: *BatchPipe, bytes: []const u8) Error!void {
        const sin = self.child.stdin orelse return Error.IoFailed;
        var off: usize = 0;
        while (off < bytes.len) {
            var old_act: std.posix.Sigaction = undefined;
            const ign_act: std.posix.Sigaction = .{
                .handler = .{ .handler = std.posix.SIG.IGN },
                .mask = std.posix.sigemptyset(),
                .flags = 0,
            };
            std.posix.sigaction(.PIPE, &ign_act, &old_act);
            const n_rc = std.c.write(sin.handle, bytes[off..].ptr, bytes.len - off);
            std.posix.sigaction(.PIPE, &old_act, null);
            if (n_rc > 0) {
                off += @intCast(n_rc);
            } else if (n_rc == 0) {
                return Error.IoFailed;
            } else {
                const e = std.posix.errno(n_rc);
                if (e == .INTR) continue;
                return Error.IoFailed;
            }
        }
    }

    pub fn stdoutFile(self: *BatchPipe) Error!std.Io.File {
        return self.child.stdout orelse Error.IoFailed;
    }

    pub fn finish(self: *BatchPipe) Error!Status {
        if (self.child.stdin) |f| {
            f.close(self.io);
            self.child.stdin = null;
        }
        const term = self.child.wait(self.io) catch return Error.IoFailed;
        self.child.id = null;
        return termToStatus(term);
    }

    pub fn deinit(self: *BatchPipe) void {
        killHardAndReap(&self.child, self.io, true);
    }
};

/// Opens a purpose-gated streaming pipe. Only `.git_publish_batch` is permitted (comptime enforced).
pub fn openBatch(allocator: Allocator, io: std.Io, comptime purpose: Purpose, args: Args) Error!BatchPipe {
    if (purpose != .git_publish_batch) {
        @compileError("tools.openBatch only supports Purpose.git_publish_batch");
    }
    const spec = SPEC_TABLE.get(purpose);
    var child_env = try buildChildEnv(allocator, io, spec, args);
    defer child_env.deinit();

    const effective_tool = switch (purpose) {
        .build_dep_argv, .runner_argv => blk_t: {
            if (args.build_argv.len == 0 or args.build_argv[0].len == 0) return Error.IoFailed;
            break :blk_t args.build_argv[0];
        },
        else => spec.tool,
    };
    const exe_path = blk_exe: {
        if (std.mem.indexOfScalar(u8, effective_tool, '/') != null and !std.fs.path.isAbsolute(effective_tool)) {
            if (args.cwd == .path) {
                const rel_check = try std.fmt.allocPrint(allocator, "{s}/{s}", .{ args.cwd.path, effective_tool });
                defer allocator.free(rel_check);
                if (!fsopen.isExecutableFile(allocator, rel_check)) return Error.ToolNotFound;
                break :blk_exe try allocator.dupe(u8, effective_tool);
            }
        }
        break :blk_exe try resolveExecutableAlloc(allocator, effective_tool, child_env.get("PATH") orelse "/usr/bin:/bin");
    };
    defer allocator.free(exe_path);

    var argv: std.ArrayListUnmanaged([]const u8) = .empty;
    defer argv.deinit(allocator);
    try argv.append(allocator, exe_path);
    try argv.appendSlice(allocator, &GIT_PUBLISH_ARGV_FLAGS);
    if (args.git_dir) |gd| {
        try argv.appendSlice(allocator, &.{ "-C", gd });
    }
    try argv.appendSlice(allocator, &.{ "cat-file", "--batch" });

    const child_cwd: std.process.Child.Cwd = switch (args.cwd) {
        .inherit => .inherit,
        .path => |p| .{ .path = p },
    };
    const child = std.process.spawn(io, .{
        .argv = argv.items,
        .environ_map = &child_env,
        .cwd = child_cwd,
        .stdin = .pipe,
        .stdout = .pipe,
        .stderr = .ignore,
        .pgid = 0,
    }) catch |err| switch (err) {
        error.FileNotFound, error.AccessDenied, error.PermissionDenied, error.InvalidExe, error.IsDir, error.NotDir => return Error.ToolNotFound,
        error.OutOfMemory => return Error.OutOfMemory,
        else => return Error.IoFailed,
    };
    return .{ .child = child, .io = io };
}

/// Parses a 3-digit HTTP status code emitted by `curl -w %{http_code}`.
pub fn parseDownloadHttpCode(raw: []const u8) ?u16 {
    const trimmed = std.mem.trim(u8, raw, " \t\r\n");
    if (trimmed.len != 3) return null;
    for (trimmed) |c| {
        if (c < '0' or c > '9') return null;
    }
    return @as(u16, trimmed[0] - '0') * 100 + @as(u16, trimmed[1] - '0') * 10 + @as(u16, trimmed[2] - '0');
}

/// Returns true iff `raw` (captured via `curl -w %{http_code}`) is an accepted download
/// HTTP status: `200`, or `206` when resuming (`allow_206`). Everything else (416, 404,
/// 503, 000, empty, malformed) is rejected regardless of curl's process exit code.
pub fn isSuccessfulDownloadHttpCode(raw: []const u8, allow_206: bool) bool {
    const code = parseDownloadHttpCode(raw) orelse return false;
    return code == 200 or (allow_206 and code == 206);
}

const CURL_FLAGS = [_][]const u8{ "-q", "-fsS", "-g", "-L", "--connect-timeout", "30", "--speed-limit", "1024", "--speed-time", "60" };
/// For the response headers in the output. Without the second flag, the answer of an HTTPS proxy comes first and looks
/// like the response.
const CURL_HEADER_FLAGS = [_][]const u8{ "-i", "--suppress-connect-headers" };

/// Runs an external tool according to its comptime `Purpose` policy row.
pub fn run(allocator: Allocator, io: std.Io, purpose: Purpose, args: Args) Error!RunResult {
    if (purpose == .git_publish_batch) return Error.IoFailed;
    const spec = SPEC_TABLE.get(purpose);

    var auth_cfg: ?[]u8 = null;
    defer if (auth_cfg) |cfg| {
        @memset(cfg, 0);
        allocator.free(cfg);
    };
    if (spec.uses_hf_secret) {
        if (args.env_lookup.get(declaration.HF_TOKEN_VAR)) |tok| {
            auth_cfg = try buildCurlAuthConfig(allocator, tok);
        }
    } else if (purpose == .github_api) {
        if (args.env_lookup.effectiveGithubToken()) |tok| {
            auth_cfg = try buildCurlAuthConfig(allocator, tok);
        }
    }

    var child_env = try buildChildEnv(allocator, io, spec, args);
    defer child_env.deinit();

    const effective_tool = switch (purpose) {
        .build_dep_argv, .runner_argv => blk_t: {
            if (args.build_argv.len == 0 or args.build_argv[0].len == 0) return Error.IoFailed;
            break :blk_t args.build_argv[0];
        },
        else => spec.tool,
    };
    const exe_path = blk_exe: {
        if (std.mem.indexOfScalar(u8, effective_tool, '/') != null and !std.fs.path.isAbsolute(effective_tool)) {
            if (args.cwd == .path) {
                const rel_check = try std.fmt.allocPrint(allocator, "{s}/{s}", .{ args.cwd.path, effective_tool });
                defer allocator.free(rel_check);
                if (!fsopen.isExecutableFile(allocator, rel_check)) return Error.ToolNotFound;
                break :blk_exe try allocator.dupe(u8, effective_tool);
            }
        }
        break :blk_exe try resolveExecutableAlloc(allocator, effective_tool, child_env.get("PATH") orelse "/usr/bin:/bin");
    };
    defer allocator.free(exe_path);

    var argv: std.ArrayListUnmanaged([]const u8) = .empty;
    defer argv.deinit(allocator);
    try argv.append(allocator, exe_path);

    var max_fs_buf: [32]u8 = undefined;
    var effective_max_entries: usize = args.max_entries;

    switch (purpose) {
        .hf_api, .hf_download, .url_download, .github_api => {
            const url = args.url orelse return Error.InsecureUrl;
            const proto = classifyCurlUrl(url) catch |err| {
                std.debug.print("qpk: refusing non-HTTPS URL '{s}' (only https:// and 127.0.0.1 loopback URLs are permitted)\n", .{url});
                return err;
            };
            // `-q` MUST be first so curl disables ~/.curlrc.
            // Do NOT pass `--retry` to curl: curl 8.14.1 (macOS 27.3) swallows non-retryable
            // transfer errors (18, 22, 33, 63) and exits 0 whenever `--retry` is enabled.
            // `.github_api` omits `-f` and adds `-i` so `release_fetch.zig` distinguishes HTTP 404
            // from 403/5xx (fail-closed) and follows `Link: <...>; rel="next"` pagination headers.
            const curl_base_flags: []const []const u8 = if (purpose == .github_api)
                &([_][]const u8{ "-q", "-sS" } ++ CURL_HEADER_FLAGS ++ [_][]const u8{
                    "-g",
                    "-L",
                    "-H",
                    "Accept: application/vnd.github+json",
                    "-H",
                    "User-Agent: qpk",
                    "--connect-timeout",
                    "30",
                    "--speed-limit",
                    "1024",
                    "--speed-time",
                    "60",
                })
            else if (args.include_headers)
                &(CURL_FLAGS ++ CURL_HEADER_FLAGS)
            else
                &CURL_FLAGS;
            try argv.appendSlice(allocator, curl_base_flags);
            switch (proto) {
                .https => try argv.appendSlice(allocator, &.{ "--proto", "=https", "--proto-redir", "=https" }),
                .loopback_http => try argv.appendSlice(allocator, &.{ "--proto", "=http", "--proto-redir", "=http", "--noproxy", "127.0.0.1" }),
            }
            if (purpose == .hf_download) {
                if (args.resume_partial) {
                    try argv.appendSlice(allocator, &.{ "-C", "-" });
                }
                if (args.max_filesize) |sz| {
                    if (sz > 0) {
                        const capped = sz +| HF_REDIRECT_BODY_HEADROOM;
                        const sz_str = std.fmt.bufPrint(&max_fs_buf, "{d}", .{capped}) catch return Error.IoFailed;
                        try argv.appendSlice(allocator, &.{ "--max-filesize", sz_str });
                    }
                }
            }
            if (purpose == .hf_download or purpose == .url_download) {
                // Body goes to `-o <out_path>`, so stdout carries ONLY the 3-digit HTTP status
                // code (`-w %{http_code}`), verified independently of curl's exit code.
                const out_p = args.out_path orelse return Error.IoFailed;
                try argv.appendSlice(allocator, &.{ "-w", "%{http_code}", "-o", out_p });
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
            var watched = purpose == .git_untrusted_fetch;
            for (args.git_args) |arg| {
                try argv.append(allocator, arg);
                // The progress of clone, fetch and checkout is a sign of life (`spawnAndRun`).
                if (watched and !std.mem.startsWith(u8, arg, "-")) {
                    try argv.append(allocator, "--progress");
                    watched = false;
                }
            }
        },
        .git_publish => {
            try argv.appendSlice(allocator, &GIT_PUBLISH_ARGV_FLAGS);
            if (args.git_dir) |gd| {
                try argv.appendSlice(allocator, &.{ "-C", gd });
            }
            try argv.appendSlice(allocator, args.git_args);
        },
        .git_publish_remote => {
            if (args.git_dir) |gd| {
                try argv.appendSlice(allocator, &.{ "-C", gd });
            }
            try argv.appendSlice(allocator, args.git_args);
        },
        .gh_release, .tar_create, .openssl_sign, .ssh_keygen_sign, .ssh_keygen_verify => {
            try argv.appendSlice(allocator, args.tool_args);
        },
        .git_publish_batch => unreachable,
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
        .build_dep, .runner_script => {
            const cmd = args.build_cmd orelse return Error.IoFailed;
            try argv.appendSlice(allocator, &.{ "-c", cmd });
        },
        .zig_version => try argv.append(allocator, "version"),
        .zig_build_runtime, .build_dep_argv, .runner_argv => {
            const tail = if (purpose == .zig_build_runtime) args.zig_args else args.build_argv[1..];
            if (purpose == .zig_build_runtime and tail.len == 0) return Error.IoFailed;
            try argv.appendSlice(allocator, tail);
        },
    }

    const deadline_ms: ?u64 = if (builtin.is_test and args.test_deadline_ms != null)
        args.test_deadline_ms
    else
        spec.deadline_ms;

    const effective_stdin: ?[]const u8 = auth_cfg orelse (if (purpose == .git_publish or purpose == .ssh_keygen_sign or purpose == .ssh_keygen_verify) args.stdin_data else null);
    const capture_download_http_code = purpose == .hf_download or purpose == .url_download;
    const effective_stdout_mode: StdoutMode = if (capture_download_http_code)
        .{ .bytes = 32 }
    else switch (spec.stdout_mode) {
        .bytes => |cap| .{ .bytes = if (args.stdout_cap_override) |ov| @min(cap, ov) else cap },
        else => spec.stdout_mode,
    };

    const return_nonzero = spec.return_nonzero_status or (capture_download_http_code and args.out_status != null);

    var stall: ?Stall = if (spec.stall_ms) |ms| .{
        .limit_ms = if (builtin.is_test) args.test_stall_ms orelse ms else ms,
        // `git clone` names its new folder last.
        .checkout = args.git_dir orelse if (args.git_args.len > 0) args.git_args[args.git_args.len - 1] else return Error.IoFailed,
        .gate = if (builtin.is_test) args.test_stall_gate else null,
    } else null;

    var res = while (true) {
        if (spawnAndRun(
            allocator,
            io,
            effective_tool,
            argv.items,
            args.cwd,
            &child_env,
            effective_stdin,
            spec.inherit_stdin,
            spec.inherit_stdio,
            return_nonzero,
            purpose == .runner_script or purpose == .runner_argv,
            spec.isolate_process_group,
            if (purpose == .hf_download) args.inherit_lock_fd else null,
            effective_stdout_mode,
            .{
                .archive_path = args.archive_path orelse "",
                .max_entries = effective_max_entries,
                .max_bytes = args.max_listing_bytes,
                .kept_bytes = args.listing_bytes_kept,
            },
            deadline_ms,
            if (stall) |*s| s else null,
            builtin.is_test and args.test_deadline_after_stdout and args.test_deadline_ms != null,
            args.out_status,
        )) |r| break r else |err| {
            // The handler has passed the signal on to the group, which is gone now.
            const caught = g_caught_signal.load(.acquire);
            if (stall != null and caught != 0) exitBySignal(caughtSignalFromCode(caught));
            if (err == Error.WantsTerminal) std.debug.print(
                "qpk: git wants to ask on the terminal, for example for a passphrase or a new host key, and cannot do so here. Load the key into ssh-agent, or connect to the host once with ssh, and run the command again.\n",
                .{},
            );
            if (err != Error.Stalled) return err;
            const s = &stall.?;
            if (s.tries > 1 or s.killed) return err;
            s.tries += 1;
            try child_env.put("GIT_HTTP_LOW_SPEED_LIMIT", GIT_LOW_SPEED);
            std.debug.print("qpk: the connection of git {s}; trying once more\n", .{if (s.slow) "is very slow" else "brings no data"});
        }
    };

    // Judge download success by HTTP status in addition to curl's exit code: curl 8.14.1
    // exits 0 on HTTP 416 with `-C -`, and any non-200/206 status must fail closed.
    if (capture_download_http_code) {
        const exited_zero = switch (res.status) {
            .exited => |c| c == 0,
            else => false,
        };
        if (exited_zero and !isSuccessfulDownloadHttpCode(res.stdout, purpose == .hf_download and args.resume_partial)) {
            const code_s = std.mem.trim(u8, res.stdout, " \t\r\n");
            res.status = .{ .exited = 22 };
            if (args.out_status) |st_out| st_out.* = res.status;
            if (!return_nonzero) {
                std.debug.print(
                    "qpk: curl download returned unexpected HTTP status {s}\n",
                    .{if (code_s.len > 0) code_s else "000"},
                );
                res.deinit(allocator);
                return Error.Exited;
            }
        }
    }
    return res;
}

/// Runs an external tool and discards captured stdout/stderr on success.
pub fn runVoid(allocator: Allocator, io: std.Io, purpose: Purpose, args: Args) Error!void {
    var res = try run(allocator, io, purpose, args);
    res.deinit(allocator);
}

test "error-path: spawnAndRun" {
    const qsgate = @import("qsgate");
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    var env = std.process.Environ.Map.init(gpa);
    defer env.deinit();
    try env.put("PATH", "/usr/bin:/bin");

    {
        var base = try spawnAndRun(
            gpa,
            io,
            "sh",
            &.{ "sh", "-c", "printf 'out-payload'; printf 'err-payload' >&2" },
            .inherit,
            &env,
            null,
            false,
            false,
            true,
            false,
            false,
            null,
            .{ .bytes = 1024 },
            .{},
            10_000,
            null,
            false,
            null,
        );
        defer base.deinit(gpa);
        try std.testing.expectEqualStrings("out-payload", base.stdout);
        try std.testing.expectEqualStrings("err-payload", base.stderr);
    }

    const runs = try qsgate.run(struct {
        fn runCapture(a: Allocator, io_arg: std.Io, env_map: *const std.process.Environ.Map) !void {
            var res = try spawnAndRun(
                a,
                io_arg,
                "sh",
                &.{ "sh", "-c", "printf 'out-payload'; printf 'err-payload' >&2" },
                .inherit,
                env_map,
                null,
                false,
                false,
                true,
                false,
                false,
                null,
                .{ .bytes = 1024 },
                .{},
                10_000,
                null,
                false,
                null,
            );
            res.deinit(a);
        }
    }.runCapture, .{ io, &env });
    try std.testing.expect(runs >= 2);
}

test "error-path: Stall.packBytes, Stall.readPackBytes" {
    const qsgate = @import("qsgate");
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try tmp.dir.realPathFileAlloc(io, ".", gpa);
    defer gpa.free(root);
    const stall: Stall = .{ .limit_ms = 1, .checkout = root };
    try std.testing.expectEqual(@as(u64, 0), try stall.packBytes(gpa));
    try tmp.dir.createDirPath(io, ".git/objects/pack");
    try tmp.dir.writeFile(io, .{ .sub_path = ".git/objects/pack/a", .data = "123" });
    try tmp.dir.writeFile(io, .{ .sub_path = ".git/objects/pack/b", .data = "4567" });
    const runs = try qsgate.run(struct {
        fn body(a: Allocator, s: *const Stall) !void {
            try std.testing.expectEqual(@as(u64, 7), try s.packBytes(a));
            const path = try std.fmt.allocPrint(a, "{s}/.git/objects/pack", .{s.checkout});
            defer a.free(path);
            try std.testing.expectEqual(@as(u64, 7), try Stall.readPackBytes(a, path));
        }
    }.body, .{&stall});
    try std.testing.expect(runs >= 2);
}

test "error-path: resolveExecutableAlloc" {
    const qsgate = @import("qsgate");
    const gpa = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const empty_dir = try tmp.dir.realPathFileAlloc(std.testing.io, ".", gpa);
    defer gpa.free(empty_dir);
    const path_env = try std.fmt.allocPrint(gpa, "{s}:/bin:/usr/bin", .{empty_dir});
    defer gpa.free(path_env);

    {
        const base = try resolveExecutableAlloc(gpa, "sh", path_env);
        gpa.free(base);
    }

    const runs = try qsgate.run(struct {
        fn call(a: Allocator, pe: []const u8) !void {
            const resolved = try resolveExecutableAlloc(a, "sh", pe);
            a.free(resolved);
        }
    }.call, .{path_env});
    try std.testing.expect(runs >= 2);
}

test "error-path: resolveRelativeBuildPathAlloc" {
    const qsgate = @import("qsgate");
    const a = std.testing.allocator;
    const io = std.testing.io;

    const rel = try resolveRelativeBuildPathAlloc(
        a,
        io,
        .{ .path = "/tmp/a/b/pkg" },
        "/tmp/a/scratch",
        "zig-local-pkg",
    );
    defer a.free(rel);
    try std.testing.expect(!std.fs.path.isAbsolute(rel));
    try std.testing.expectEqualStrings("../../scratch/zig-local-pkg", rel);

    const rel_inherit = try resolveRelativeBuildPathAlloc(a, io, .inherit, ".", "zig-local-pkg");
    defer a.free(rel_inherit);
    try std.testing.expectEqualStrings("zig-local-pkg", rel_inherit);

    const runs = try qsgate.run(struct {
        fn body(alloc: Allocator, io_arg: std.Io) !void {
            const p1 = try resolveRelativeBuildPathAlloc(
                alloc,
                io_arg,
                .{ .path = "/tmp/a/b/pkg" },
                "/tmp/a/scratch",
                "zig-local-pkg",
            );
            alloc.free(p1);
            const p2 = try resolveRelativeBuildPathAlloc(alloc, io_arg, .inherit, ".", "zig-local-pkg");
            alloc.free(p2);
        }
    }.body, .{io});
    try std.testing.expect(runs >= 2);
}

test "error-path: isToolAvailable" {
    const qsgate = @import("qsgate");
    const gpa = std.testing.allocator;
    try std.testing.expect(!try isToolAvailable(gpa, .ssh_keygen_verify, .{ .path_override = "/nonexistent" }));
    try std.testing.expect(!try isToolAvailable(gpa, .ssh_keygen_verify, .{ .path_override = "" }));
    const runs = try qsgate.run(struct {
        fn body(a: Allocator) !void {
            _ = try isToolAvailable(a, .ssh_keygen_verify, .{ .path_override = "/nonexistent:/bin:/usr/bin" });
        }
    }.body, .{});
    try std.testing.expect(runs >= 2);
}
