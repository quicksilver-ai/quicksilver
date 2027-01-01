//! Bounded HTTP/1.1 server for `quickserve` over Zig stdlib (`std.Io.net` + `std.http.Server`).
//!
//! Guarantees:
//! - Bounded active connections (`max_connections`); excess connections receive `503`.
//! - One owner for the socket of a connection, with a limit for every wait on the client (`connection.zig`, #1969).
//! - Bounded request body reads (`max_body_bytes`); oversized payloads receive `413 Payload Too Large`.
//! - Optional constant-time Bearer API key authentication (`--api-key`) on every route except `/health`.
//! - Graceful shutdown drain: stops accepting new connections, closes at once the connections
//!   that wait for client bytes, cancels every in-flight engine request, lets the others write the
//!   end of their answer (at most `shutdown_drain_ms`), and waits under `self.mu` until all worker
//!   threads exit before returning.

const std = @import("std");
const builtin = @import("builtin");
const qe = @import("quickengine");
const engine_host = @import("engine_host.zig");
const diag = @import("diag.zig");
const tokenizer = @import("tokenizer.zig");
const openai = @import("openai.zig");
const chat_completions = @import("chat_completions.zig");
const browser_guard = @import("browser_guard.zig");
const connection = @import("connection.zig");
const request_memory = @import("request_memory.zig");

const Connection = connection.Connection;
const Allocator = std.mem.Allocator;

pub const DEFAULT_HOST: []const u8 = "127.0.0.1";
pub const DEFAULT_PORT: u16 = 8080;
pub const DEFAULT_MAX_BODY_BYTES: usize = 4 * 1024 * 1024;
/// Minimum default connection limit when `--max-connections` is omitted.
pub const DEFAULT_MAX_CONNECTIONS: u32 = 1024;
/// Extra connection headroom above `max_concurrent` when `--max-connections` is omitted
/// (for queued requests, `/health`, and idle keep-alive clients).
pub const DEFAULT_CONNECTION_HEADROOM: u32 = 256;
/// File descriptors reserved for stdio, listener, wake pipe, model files, and refusal threads.
pub const FD_RESERVE: u64 = 128;
/// Maximum `listen()` backlog passed to the OS; Linux clamps to `net.core.somaxconn`
/// and macOS clamps to `kern.ipc.somaxconn`.
pub const LISTEN_BACKLOG: u31 = std.math.maxInt(u31);

/// Raises the process's soft `RLIMIT_NOFILE` up to `target_connections + FD_RESERVE` within
/// the process's existing hard limit (never modifies system settings) and returns the resulting
/// soft limit, or `null` if unavailable.
pub fn raiseNofileForConnections(target_connections: u32) ?u64 {
    if (builtin.os.tag == .windows) return null;
    const lim = std.posix.getrlimit(.NOFILE) catch return null;
    const need: u64 = @as(u64, target_connections) + FD_RESERVE;
    if (lim.cur >= need) return lim.cur;

    // Both Linux (maxInt(u64)) and macOS ((1 << 63) - 1) represent RLIM_INFINITY as a huge
    // positive integer well above `u32 + FD_RESERVE`, so `@min(need, lim.max)` stays within
    // `rlim_max` without changing the hard limit.
    const cap: u64 = @min(need, lim.max);
    if (cap > lim.cur) {
        std.posix.setrlimit(.NOFILE, .{ .cur = cap, .max = lim.max }) catch {
            // macOS `setrlimit(RLIMIT_NOFILE)` with `rlim_max == RLIM_INFINITY` may reject
            // values above `OPEN_MAX` (10240) with `EINVAL`; fall back to 10240.
            if (builtin.os.tag == .macos and cap > 10240 and lim.cur < 10240) {
                std.posix.setrlimit(.NOFILE, .{ .cur = 10240, .max = lim.max }) catch {};
            }
        };
    }
    const after = std.posix.getrlimit(.NOFILE) catch return lim.cur;
    return after.cur;
}

/// Single owner for the default connection limit when `--max-connections` is omitted:
/// at least `DEFAULT_MAX_CONNECTIONS` (1024), or `max_concurrent + DEFAULT_CONNECTION_HEADROOM`
/// when `max_concurrent` is higher, clamped to `nofile_cur - FD_RESERVE` so the server never
/// promises more open sockets than its file-descriptor table can hold.
pub fn defaultMaxConnections(max_concurrent: u32, nofile_cur: ?u64) u32 {
    const desired: u32 = @max(DEFAULT_MAX_CONNECTIONS, max_concurrent +| DEFAULT_CONNECTION_HEADROOM);
    const limit = nofile_cur orelse return desired;
    if (limit <= FD_RESERVE) return @max(@as(u32, 1), @as(u32, @intCast(@min(limit / 2, desired))));
    const avail: u64 = limit - FD_RESERVE;
    return @intCast(@min(@as(u64, desired), @max(@as(u64, 1), avail)));
}

/// Single owner for server startup connection-limit resolution: raises soft `RLIMIT_NOFILE`
/// within the existing hard limit, then returns either the explicit `--max-connections` value
/// or `defaultMaxConnections(max_concurrent, nofile_cur)`.
pub fn resolveMaxConnections(explicit: ?u32, max_concurrent: u32) u32 {
    const target: u32 = explicit orelse @max(DEFAULT_MAX_CONNECTIONS, max_concurrent +| DEFAULT_CONNECTION_HEADROOM);
    const nofile_cur = raiseNofileForConnections(target);
    return explicit orelse defaultMaxConnections(max_concurrent, nofile_cur);
}
pub const DEFAULT_HEAD_READ_TIMEOUT_MS: u32 = 30_000;
pub const DEFAULT_BODY_IDLE_TIMEOUT_MS: u32 = 60_000;
/// Time for a whole request body, also if the client never pauses for `DEFAULT_BODY_IDLE_TIMEOUT_MS`.
pub const DEFAULT_BODY_TOTAL_TIMEOUT_MS: u32 = 600_000;
pub const DEFAULT_KEEP_ALIVE_IDLE_TIMEOUT_MS: u32 = 60_000;
/// Time that a client may take none of the bytes that wait for it.
pub const DEFAULT_WRITE_STALL_TIMEOUT_MS: u32 = 60_000;
/// After the last answer, the socket closes when the client has sent nothing for this time.
pub const DEFAULT_FINISH_IDLE_TIMEOUT_MS: u32 = 2_000;
pub const DEFAULT_FINISH_TOTAL_TIMEOUT_MS: u32 = 10_000;
pub const DEFAULT_FINISH_MAX_BYTES: usize = 64 * 1024 * 1024;
/// Time that a running request has after `stop()` to write the end of its answer.
pub const DEFAULT_SHUTDOWN_DRAIN_MS: u32 = 10_000;
/// Refused connections that may finish at the same time. Beyond that, a refused connection closes at once.
const MAX_FINISHING_REFUSALS: u32 = 8;
/// The reason of a 503 while the server stops. Its code is `server_shutting_down`.
pub const SHUTTING_DOWN_REASON = "server is shutting down";
pub const READ_HEADER_BUF_BYTES: usize = 16 * 1024;
const MAX_CHUNK_LINE_BYTES: usize = 4096;
const MAX_CHUNK_TRAILER_BYTES: usize = READ_HEADER_BUF_BYTES;

pub const ServerConfig = struct {
    host: []const u8 = DEFAULT_HOST,
    port: u16 = DEFAULT_PORT,
    max_connections: u32 = DEFAULT_MAX_CONNECTIONS,
    max_body_bytes: usize = DEFAULT_MAX_BODY_BYTES,
    request_memory_per_mb: ?u64 = null,
    request_memory_total_mb: ?u64 = null,
    /// Exact byte overrides used by tests to exercise tight limits without allocating gigabytes.
    request_memory_per_bytes: ?usize = null,
    request_memory_total_bytes: ?usize = null,
    head_read_timeout_ms: u32 = DEFAULT_HEAD_READ_TIMEOUT_MS,
    body_idle_timeout_ms: u32 = DEFAULT_BODY_IDLE_TIMEOUT_MS,
    body_total_timeout_ms: u32 = DEFAULT_BODY_TOTAL_TIMEOUT_MS,
    keep_alive_idle_timeout_ms: u32 = DEFAULT_KEEP_ALIVE_IDLE_TIMEOUT_MS,
    write_stall_timeout_ms: u32 = DEFAULT_WRITE_STALL_TIMEOUT_MS,
    finish_idle_timeout_ms: u32 = DEFAULT_FINISH_IDLE_TIMEOUT_MS,
    finish_total_timeout_ms: u32 = DEFAULT_FINISH_TOTAL_TIMEOUT_MS,
    finish_max_bytes: usize = DEFAULT_FINISH_MAX_BYTES,
    sse_keep_alive_ms: u32 = openai.DEFAULT_SSE_KEEP_ALIVE_MS,
    shutdown_drain_ms: u32 = DEFAULT_SHUTDOWN_DRAIN_MS,
    api_key: ?[]const u8 = null,
    allow_origins: []const []const u8 = &.{},
    sampling_defaults: qe.Sampling = .{},
    chat_template: tokenizer.TemplateStatus = .unavailable,
    diag_clock: diag.Clock = diag.Clock.monotonic(),
    diag_footprint: diag.FootprintReader = diag.FootprintReader.system(),
    diag_sink: ?*diag.LogSink = null,
    prompt_logits_dump_enabled: bool = false,

    fn resolveRequestMemoryLimits(self: *const ServerConfig) request_memory.Limits {
        const base = request_memory.resolveLimits(self.request_memory_per_mb, self.request_memory_total_mb, self.max_body_bytes);
        if (self.request_memory_per_bytes == null and self.request_memory_total_bytes == null) return base;
        const per = @max(@as(usize, 1), self.request_memory_per_bytes orelse base.per_request_bytes);
        const total = @max(per, self.request_memory_total_bytes orelse @max(base.total_bytes, per));
        const half = total / 2;
        return .{
            .per_request_bytes = per,
            .total_bytes = total,
            .body_bytes = if (half == 0) total else half,
        };
    }

    fn connectionLimits(self: *const ServerConfig) connection.Limits {
        return .{
            .head_ms = self.head_read_timeout_ms,
            .keep_alive_idle_ms = self.keep_alive_idle_timeout_ms,
            .body_idle_ms = self.body_idle_timeout_ms,
            .body_total_ms = self.body_total_timeout_ms,
            .write_stall_ms = self.write_stall_timeout_ms,
            .finish_idle_ms = self.finish_idle_timeout_ms,
            .finish_total_ms = self.finish_total_timeout_ms,
            .finish_max_bytes = self.finish_max_bytes,
        };
    }
};

const LiveConnection = struct {
    fd: std.posix.fd_t,
    /// The connection waits for request bytes, so `stop()` can close it at once. False while it answers.
    reading: bool = true,
};

pub const HttpServer = struct {
    allocator: Allocator,
    io: std.Io,
    host: *engine_host.EngineHost,
    tok: *const tokenizer.Tokenizer,
    config: ServerConfig,
    request_budget: request_memory.RequestMemoryBudget,
    default_diag_sink: diag.LogSink = diag.LogSink.stderr(),
    listener: std.Io.net.Server,
    bound_port: u16,
    wake_fds: [2]std.posix.fd_t,

    shutting_down: std.atomic.Value(bool) = .init(false),
    listener_closed: std.atomic.Value(bool) = .init(false),

    mu: std.Io.Mutex = .init,
    cond: std.Io.Condition = .init,
    active_connections: u32 = 0,
    /// Refused connections whose thread still sends the refusal or finishes.
    active_refusals: u32 = 0,
    live_sockets: std.ArrayList(LiveConnection) = .empty,
    /// Set by `stop()`: when it passes, the sockets that are still open are shut down (`awake` clock).
    drain_deadline_ns: ?i128 = null,
    /// Request ids that `stop()` cancels in the engine.
    inflight: std.ArrayList(u64) = .empty,

    pub fn bind(allocator: Allocator, io: std.Io, host: *engine_host.EngineHost, tok: *const tokenizer.Tokenizer, config: ServerConfig) !HttpServer {
        const addr = try std.Io.net.IpAddress.parse(config.host, config.port);
        // Bind exclusively without SO_REUSEPORT:
        // - In Zig 0.17.1, `addr.listen(io, .{ .reuse_address = true })` sets BOTH SO_REUSEADDR
        //   and SO_REUSEPORT, letting a second unauthenticated server hijack traffic.
        // - On Linux, SO_REUSEADDR alone (without SO_REUSEPORT) still rejects every second live
        //   LISTEN socket on the same port (including 0.0.0.0 vs 127.0.0.1) while allowing
        //   immediate restart over server-side TIME_WAIT sockets.
        // - On macOS, even SO_REUSEADDR alone lets 0.0.0.0:<port> and 127.0.0.1:<port> share a
        //   port, so both options stay off (`.reuse_address = false`).
        const listener = if (builtin.os.tag == .linux)
            try listenExclusiveLinux(addr)
        else
            try addr.listen(io, .{ .reuse_address = false, .kernel_backlog = LISTEN_BACKLOG });
        errdefer listener.socket.close(io);

        setFdNonBlocking(listener.socket.handle, true) catch return error.Unexpected;

        var wake_fds: [2]std.posix.fd_t = .{ -1, -1 };
        if (std.c.pipe(&wake_fds) != 0) return error.SystemResources;
        errdefer {
            _ = std.c.close(wake_fds[0]);
            _ = std.c.close(wake_fds[1]);
        }
        setFdCloexec(wake_fds[0]);
        setFdCloexec(wake_fds[1]);
        setFdNonBlocking(wake_fds[0], true) catch return error.Unexpected;
        setFdNonBlocking(wake_fds[1], true) catch return error.Unexpected;

        const port = switch (listener.socket.address) {
            .ip4 => |a| a.port,
            .ip6 => |a| a.port,
        };
        var server: HttpServer = .{
            .allocator = allocator,
            .io = io,
            .host = host,
            .tok = tok,
            .config = config,
            .request_budget = request_memory.RequestMemoryBudget.init(config.resolveRequestMemoryLimits()),
            .listener = listener,
            .bound_port = port,
            .wake_fds = wake_fds,
        };
        if (browser_guard.hasWildcard(config.allow_origins)) {
            server.logSink().writeAllLocked(io, browser_guard.WILDCARD_WARNING_LINE);
        }
        return server;
    }

    fn setFdCloexec(fd: std.posix.fd_t) void {
        _ = std.c.fcntl(fd, std.posix.F.SETFD, @as(c_int, std.posix.FD_CLOEXEC));
    }

    pub fn setFdNonBlocking(fd: std.posix.fd_t, enable: bool) error{Unexpected}!void {
        const cur = std.c.fcntl(fd, std.posix.F.GETFL, @as(c_int, 0));
        if (cur < 0) return error.Unexpected;
        const mask: c_int = @intCast(@as(usize, 1) << @bitOffsetOf(std.posix.O, "NONBLOCK"));
        const next: c_int = if (enable) (cur | mask) else (cur & ~mask);
        if (std.c.fcntl(fd, std.posix.F.SETFL, next) < 0) return error.Unexpected;
    }

    pub const AcceptAction = enum {
        retry_immediate,
        ignore_connection,
        backoff_transient,
        log_and_backoff,
    };

    /// Pure classifier for `accept(2)` errnos (#1822, #1969). No errno ends the accept loop: only `stop()` does.
    pub fn classifyAcceptErrno(e: anytype) AcceptAction {
        return switch (e) {
            .INTR => .retry_immediate,
            .AGAIN, .CONNABORTED, .PROTO => .ignore_connection,
            .MFILE, .NFILE, .NOBUFS, .NOMEM => .backoff_transient,
            else => .log_and_backoff,
        };
    }

    const ACCEPT_BACKOFF_MS: i32 = 50;
    /// The same error of the accept loop is logged again only after this time.
    const ACCEPT_LOG_INTERVAL_NS: i128 = 60 * std.time.ns_per_s;

    const Accepted = union(enum) {
        client: std.posix.fd_t,
        /// The client left, or another thread took it.
        none,
        /// The error to log, or null if the process is only short of resources.
        failed: ?[]const u8,
    };

    /// The returned client socket is non-blocking, as `Connection` needs it.
    fn acceptNonBlocking(listen_fd: std.posix.fd_t) Accepted {
        while (true) {
            const rc = std.c.accept(listen_fd, null, null);
            if (rc >= 0) {
                const fd: std.posix.fd_t = @intCast(rc);
                setFdCloexec(fd);
                setFdNonBlocking(fd, true) catch {
                    _ = std.c.close(fd);
                    return .none;
                };
                return .{ .client = fd };
            }
            const e = std.posix.errno(rc);
            switch (classifyAcceptErrno(e)) {
                .retry_immediate => continue,
                .ignore_connection => return .none,
                .backoff_transient => return .{ .failed = null },
                .log_and_backoff => return .{ .failed = std.enums.tagName(@TypeOf(e), e) orelse "unknown error" },
            }
        }
    }

    fn closeListenerOnce(self: *HttpServer) void {
        if (!self.listener_closed.swap(true, .acq_rel)) {
            self.listener.socket.close(self.io);
        }
    }

    fn mapSocketErrno(e: anytype) error{
        AccessDenied,
        AddressInUse,
        AddressUnavailable,
        AddressFamilyUnsupported,
        ProcessFdQuotaExceeded,
        SystemFdQuotaExceeded,
        SystemResources,
        Unexpected,
    } {
        return switch (e) {
            .ACCES => error.AccessDenied,
            .ADDRINUSE => error.AddressInUse,
            .ADDRNOTAVAIL => error.AddressUnavailable,
            .AFNOSUPPORT => error.AddressFamilyUnsupported,
            .MFILE => error.ProcessFdQuotaExceeded,
            .NFILE => error.SystemFdQuotaExceeded,
            .NOBUFS, .NOMEM => error.SystemResources,
            else => error.Unexpected,
        };
    }

    fn listenExclusiveLinux(addr: std.Io.net.IpAddress) !std.Io.net.Server {
        const af: c_uint = switch (addr) {
            .ip4 => std.c.AF.INET,
            .ip6 => std.c.AF.INET6,
        };
        const fd = std.c.socket(af, std.c.SOCK.STREAM | std.c.SOCK.CLOEXEC, 0);
        if (fd < 0) return mapSocketErrno(std.c.errno(fd));
        errdefer _ = std.c.close(fd);

        // Set SO_REUSEADDR only (never SO_REUSEPORT).
        const one: c_int = 1;
        const so_rc = std.c.setsockopt(
            fd,
            std.c.SOL.SOCKET,
            std.c.SO.REUSEADDR,
            std.mem.asBytes(&one),
            @sizeOf(c_int),
        );
        if (so_rc != 0) return mapSocketErrno(std.c.errno(so_rc));

        var storage: std.c.sockaddr.storage = std.mem.zeroes(std.c.sockaddr.storage);
        var sa_len: std.c.socklen_t = undefined;
        switch (addr) {
            .ip4 => |a| {
                const sa_in: *std.c.sockaddr.in = @ptrCast(&storage);
                sa_in.* = .{
                    .family = std.c.AF.INET,
                    .port = std.mem.nativeToBig(u16, a.port),
                    .addr = @bitCast(a.bytes),
                };
                sa_len = @sizeOf(std.c.sockaddr.in);
            },
            .ip6 => |a| {
                const sa_in6: *std.c.sockaddr.in6 = @ptrCast(&storage);
                sa_in6.* = .{
                    .family = std.c.AF.INET6,
                    .port = std.mem.nativeToBig(u16, a.port),
                    .flowinfo = std.mem.nativeToBig(u32, a.flow),
                    .addr = a.bytes,
                    .scope_id = a.interface.index,
                };
                sa_len = @sizeOf(std.c.sockaddr.in6);
            },
        }

        const bind_rc = std.c.bind(fd, @ptrCast(&storage), sa_len);
        if (bind_rc != 0) return mapSocketErrno(std.c.errno(bind_rc));

        const listen_rc = std.c.listen(fd, @intCast(LISTEN_BACKLOG));
        if (listen_rc != 0) return mapSocketErrno(std.c.errno(listen_rc));

        var bound_storage: std.c.sockaddr.storage = std.mem.zeroes(std.c.sockaddr.storage);
        var bound_len: std.c.socklen_t = @sizeOf(std.c.sockaddr.storage);
        const gsn_rc = std.c.getsockname(fd, @ptrCast(&bound_storage), &bound_len);
        if (gsn_rc != 0) return mapSocketErrno(std.c.errno(gsn_rc));

        var bound_addr = addr;
        switch (bound_addr) {
            .ip4 => |*a| {
                const sa_in: *const std.c.sockaddr.in = @ptrCast(&bound_storage);
                a.port = std.mem.bigToNative(u16, sa_in.port);
            },
            .ip6 => |*a| {
                const sa_in6: *const std.c.sockaddr.in6 = @ptrCast(&bound_storage);
                a.port = std.mem.bigToNative(u16, sa_in6.port);
            },
        }

        return .{
            .socket = .{
                .handle = fd,
                .address = bound_addr,
            },
            .options = {},
        };
    }

    pub fn formatBindError(buf: []u8, host: []const u8, port: u16, err: anyerror) []const u8 {
        if (err == error.AddressInUse) {
            return std.fmt.bufPrint(
                buf,
                "qsrv: port {d} is already in use ({s}:{d}), or a previous qsrv is still releasing it; stop the other server, pass --port <port>, or retry in ~30 s",
                .{ port, host, port },
            ) catch "qsrv: port is already in use; retry in ~30 s";
        }
        return std.fmt.bufPrint(
            buf,
            "qsrv: failed to bind {s}:{d} ({s})",
            .{ host, port, @errorName(err) },
        ) catch "qsrv: failed to bind";
    }

    pub fn boundPort(self: *const HttpServer) u16 {
        return self.bound_port;
    }

    /// Initiate graceful shutdown: mark draining, wake the accept loop via the self-pipe
    /// (never closing the listener FD from another thread while `accept()` is active),
    /// shut down the client sockets that wait for request bytes, and cancel all in-flight engine
    /// requests. A connection that is answering keeps its socket for its last event (#1913), until
    /// `shutdown_drain_ms` has passed (`waitConnectionsDrained`).
    pub fn stop(self: *HttpServer) void {
        if (self.shutting_down.swap(true, .acq_rel)) return;

        // Wake `serve()`'s `poll()` loop without closing `self.listener` concurrently.
        const wake_byte = [_]u8{1};
        _ = std.c.write(self.wake_fds[1], &wake_byte, 1);

        self.mu.lockUncancelable(self.io);
        for (self.live_sockets.items) |conn| {
            if (conn.reading) _ = std.c.shutdown(conn.fd, std.posix.SHUT.RDWR);
        }
        for (self.inflight.items) |req_id| self.host.cancel(req_id);
        self.drain_deadline_ns = std.Io.Clock.awake.now(self.io).nanoseconds + @as(i128, self.config.shutdown_drain_ms) * std.time.ns_per_ms;
        // A waiter that came before `stop()` has no deadline yet.
        self.cond.broadcast(self.io);
        self.mu.unlock(self.io);
    }

    /// Wait for all active connection threads to finish and release server resources.
    /// Call only after `serve()` has returned, or when `serve()` was never called.
    pub fn deinit(self: *HttpServer) void {
        self.stop();
        self.waitConnectionsDrained();
        self.closeListenerOnce();
        if (self.wake_fds[0] >= 0) _ = std.c.close(self.wake_fds[0]);
        if (self.wake_fds[1] >= 0) _ = std.c.close(self.wake_fds[1]);
        self.live_sockets.deinit(self.allocator);
        self.inflight.deinit(self.allocator);
        self.* = undefined;
    }

    /// Blocks until no connection is left. After `stop()` it also shuts down the sockets that are
    /// still open at the drain deadline, so a client that does not read cannot hold up the shutdown.
    pub fn waitConnectionsDrained(self: *HttpServer) void {
        self.mu.lockUncancelable(self.io);
        defer self.mu.unlock(self.io);
        while (self.active_connections + self.active_refusals > 0) {
            const deadline_ns = self.drain_deadline_ns orelse {
                self.cond.waitUncancelable(self.io, &self.mu);
                continue;
            };
            const left_ns = deadline_ns - std.Io.Clock.awake.now(self.io).nanoseconds;
            if (left_ns <= 0) {
                for (self.live_sockets.items) |conn| _ = std.c.shutdown(conn.fd, std.posix.SHUT.RDWR);
                self.drain_deadline_ns = null;
                continue;
            }
            self.cond.waitTimeout(self.io, &self.mu, .{ .duration = .{
                .raw = std.Io.Duration.fromMilliseconds(@intCast(@divFloor(left_ns, std.time.ns_per_ms) + 1)),
                .clock = .awake,
            } }) catch |err| switch (err) {
                error.Timeout => {},
                error.Canceled => self.drain_deadline_ns = 0,
            };
        }
    }

    /// Accept and dispatch incoming HTTP connections until `stop()` is called.
    /// Single-owner listener lifecycle: closes the listener socket on this thread right after
    /// the accept loop exits, before draining active connections.
    pub fn serve(self: *HttpServer) void {
        const listen_fd = self.listener.socket.handle;
        const wake_rfd = self.wake_fds[0];
        var logged_error: []const u8 = "";
        var logged_ns: i128 = 0;

        while (!self.shutting_down.load(.acquire)) {
            var pfds = [_]std.posix.pollfd{
                .{ .fd = listen_fd, .events = std.posix.POLL.IN, .revents = 0 },
                .{ .fd = wake_rfd, .events = std.posix.POLL.IN, .revents = 0 },
            };
            var batch: [128]std.posix.fd_t = undefined;
            var batch_len: usize = 0;
            var accept_failed: ?[]const u8 = null;
            var had_failure = false;

            if (std.posix.poll(&pfds, -1)) |_| {
                if (self.shutting_down.load(.acquire)) break;
                if (pfds[0].revents == 0) continue;
                // Drain the listener queue in a tight batch before spawning threads so bursts
                // empty a small OS `somaxconn` backlog quickly.
                while (batch_len < batch.len and !self.shutting_down.load(.acquire)) {
                    switch (acceptNonBlocking(listen_fd)) {
                        .client => |fd| {
                            batch[batch_len] = fd;
                            batch_len += 1;
                        },
                        .none => {
                            if (batch_len == 0 and (pfds[0].revents & std.posix.POLL.IN) == 0) {
                                had_failure = true;
                                accept_failed = "listener error";
                            }
                            break;
                        },
                        .failed => |name_opt| {
                            had_failure = true;
                            accept_failed = name_opt;
                            break;
                        },
                    }
                }
            } else |err| {
                had_failure = true;
                accept_failed = if (err == error.SystemResources) null else @errorName(err);
            }

            for (batch[0..batch_len]) |fd| {
                if (self.admit(fd)) |reason| {
                    self.refuse(fd, reason);
                    continue;
                }
                const t = std.Thread.spawn(.{}, connectionThreadMain, .{ self, fd }) catch {
                    self.unregisterSocket(fd);
                    self.releaseConnection();
                    self.refuse(fd, "cannot start a thread for the connection");
                    continue;
                };
                t.detach();
            }

            if (had_failure) {
                if (accept_failed) |name| {
                    const now_ns = std.Io.Clock.awake.now(self.io).nanoseconds;
                    if (!std.mem.eql(u8, name, logged_error) or now_ns - logged_ns >= ACCEPT_LOG_INTERVAL_NS) {
                        logged_error = name;
                        logged_ns = now_ns;
                        self.logSink().writeNote(self.io, "cannot accept a connection ({s}); trying again", .{name});
                    }
                }
                // Back off briefly while polling only `wake_rfd` so the accept loop does not
                // busy-spin on the readable listener socket while still reacting immediately to `stop()`.
                var wake_pfd = [_]std.posix.pollfd{
                    .{ .fd = wake_rfd, .events = std.posix.POLL.IN, .revents = 0 },
                };
                _ = std.posix.poll(&wake_pfd, ACCEPT_BACKOFF_MS) catch {};
            }
        }
        self.closeListenerOnce();
        self.waitConnectionsDrained();
    }

    fn logSink(self: *HttpServer) *diag.LogSink {
        return self.config.diag_sink orelse &self.default_diag_sink;
    }

    /// Takes a slot for the connection, or returns the reason to refuse it.
    fn admit(self: *HttpServer, fd: std.posix.fd_t) ?[]const u8 {
        self.mu.lockUncancelable(self.io);
        defer self.mu.unlock(self.io);
        if (self.shutting_down.load(.acquire)) return SHUTTING_DOWN_REASON;
        if (self.active_connections >= @max(self.config.max_connections, 1)) return "too many concurrent connections";
        self.live_sockets.append(self.allocator, .{ .fd = fd }) catch return "out of memory tracking connection";
        self.active_connections += 1;
        return null;
    }

    /// Answers a connection that has no slot. A thread of its own finishes it, so the accept loop never waits for the
    /// client. Beyond `MAX_FINISHING_REFUSALS` the connection closes right after the answer, as an overload limit.
    /// The log and the answer carry the same code, which follows `reason`.
    pub fn refuse(self: *HttpServer, fd: std.posix.fd_t, reason: []const u8) void {
        const code = if (std.mem.eql(u8, reason, SHUTTING_DOWN_REASON)) "server_shutting_down" else "server_busy";
        self.logSink().writeRefusal(self.io, self.config.diag_clock.nowNs(self.io), 503, code, self.host);
        if (self.admitRefusal(fd)) {
            if (std.Thread.spawn(.{}, refusalThreadMain, .{ self, fd, reason, code })) |t| {
                t.detach();
                return;
            } else |_| {
                self.unregisterSocket(fd);
                self.releaseRefusal();
            }
        }
        var limits = self.config.connectionLimits();
        limits.write_stall_ms = 0;
        var write_buf: [512]u8 = undefined;
        var conn = Connection.init(fd, self.io, limits, null, &.{}, &write_buf);
        writeErrorAnswer(&conn.writer, "503 Service Unavailable", reason, "server_error", code);
        conn.close();
    }

    fn admitRefusal(self: *HttpServer, fd: std.posix.fd_t) bool {
        self.mu.lockUncancelable(self.io);
        defer self.mu.unlock(self.io);
        if (self.active_refusals >= MAX_FINISHING_REFUSALS) return false;
        self.live_sockets.append(self.allocator, .{ .fd = fd, .reading = false }) catch return false;
        self.active_refusals += 1;
        return true;
    }

    fn refusalThreadMain(self: *HttpServer, fd: std.posix.fd_t, reason: []const u8, code: []const u8) void {
        var write_buf: [512]u8 = undefined;
        var conn = Connection.init(fd, self.io, self.config.connectionLimits(), null, &.{}, &write_buf);
        writeErrorAnswer(&conn.writer, "503 Service Unavailable", reason, "server_error", code);
        conn.finish();
        self.unregisterSocket(fd);
        conn.close();
        self.releaseRefusal();
    }

    fn unregisterSocket(self: *HttpServer, fd: std.posix.fd_t) void {
        self.mu.lockUncancelable(self.io);
        for (self.live_sockets.items, 0..) |conn, i| {
            if (conn.fd == fd) {
                _ = self.live_sockets.swapRemove(i);
                break;
            }
        }
        self.mu.unlock(self.io);
    }

    /// Says whether the connection waits for request bytes. A wait that starts after `stop()` ends at once.
    fn setReading(ctx: *anyopaque, fd: std.posix.fd_t, reading: bool) void {
        const self: *HttpServer = @ptrCast(@alignCast(ctx));
        self.mu.lockUncancelable(self.io);
        defer self.mu.unlock(self.io);
        for (self.live_sockets.items) |*conn| {
            if (conn.fd == fd) conn.reading = reading;
        }
        if (reading and self.shutting_down.load(.acquire)) _ = std.c.shutdown(fd, std.posix.SHUT.RDWR);
    }

    /// Decrement `active_connections` and broadcast under `self.mu` so
    /// `waitConnectionsDrained()` cannot return while a worker thread still references `self`.
    fn releaseConnection(self: *HttpServer) void {
        const io = self.io;
        self.mu.lockUncancelable(io);
        self.active_connections -= 1;
        if (self.active_connections + self.active_refusals == 0) {
            self.cond.broadcast(io);
        }
        self.mu.unlock(io);
    }

    /// Like `releaseConnection`, for a refused connection.
    fn releaseRefusal(self: *HttpServer) void {
        const io = self.io;
        self.mu.lockUncancelable(io);
        self.active_refusals -= 1;
        if (self.active_connections + self.active_refusals == 0) {
            self.cond.broadcast(io);
        }
        self.mu.unlock(io);
    }

    fn registerInflight(ctx: *anyopaque, req_id: u64) openai.InflightTracker.RegisterError!void {
        const self: *HttpServer = @ptrCast(@alignCast(ctx));
        self.mu.lockUncancelable(self.io);
        defer self.mu.unlock(self.io);
        if (self.shutting_down.load(.acquire)) {
            return error.ServerShuttingDown;
        }
        try self.inflight.append(self.allocator, req_id);
    }

    fn confirmSubmitted(ctx: *anyopaque, req_id: u64) void {
        const self: *HttpServer = @ptrCast(@alignCast(ctx));
        self.mu.lockUncancelable(self.io);
        const draining = self.shutting_down.load(.acquire);
        self.mu.unlock(self.io);
        if (draining) {
            // `stop()` raced between `registerInflight()` and `host.submit()`; now that `req_id`
            // is registered in the engine, re-deliver cancel so prefill/decode aborts promptly.
            self.host.cancel(req_id);
        }
    }

    fn unregisterInflight(ctx: *anyopaque, req_id: u64) void {
        const self: *HttpServer = @ptrCast(@alignCast(ctx));
        self.mu.lockUncancelable(self.io);
        for (self.inflight.items, 0..) |id, i| {
            if (id == req_id) {
                _ = self.inflight.swapRemove(i);
                break;
            }
        }
        self.mu.unlock(self.io);
    }

    fn tracker(self: *HttpServer, client: *Connection) openai.InflightTracker {
        return .{
            .ctx = @ptrCast(self),
            .register_fn = registerInflight,
            .confirm_submitted_fn = confirmSubmitted,
            .unregister_fn = unregisterInflight,
            .client = client,
        };
    }

    fn connectionThreadMain(self: *HttpServer, fd: std.posix.fd_t) void {
        var read_buf: [READ_HEADER_BUF_BYTES]u8 = undefined;
        var write_buf: [16 * 1024]u8 = undefined;
        const hook: connection.WaitHook = .{ .ctx = @ptrCast(self), .set_waiting_fn = setReading };
        var conn = Connection.init(fd, self.io, self.config.connectionLimits(), hook, &read_buf, &write_buf);
        switch (self.serveRequests(&conn)) {
            .after_last_answer => conn.finish(),
            .without_answer => {},
        }
        self.unregisterSocket(fd);
        conn.close();
        self.releaseConnection();
    }

    const ConnectionEnd = enum {
        /// The last thing on the connection is an answer, which the client must be able to take.
        after_last_answer,
        /// The client left or sent no request in time, so there is nothing to finish.
        without_answer,
    };

    /// Serves the requests of one connection, one after the other. Only says how the connection ends: `finish()` and
    /// the close follow in `connectionThreadMain` for every path.
    fn serveRequests(self: *HttpServer, conn: *Connection) ConnectionEnd {
        var http_srv = std.http.Server.init(&conn.reader, &conn.writer);
        var is_keep_alive = false;
        while (!self.shutting_down.load(.acquire)) {
            conn.beginRequestHead(is_keep_alive);
            const head_result = http_srv.receiveHead();
            // The head is complete or failed: from here a long prefill or stream runs without a read limit.
            conn.beginAnswer();
            var req = head_result catch |err| {
                const status_line: []const u8, const message: []const u8 = switch (err) {
                    error.HttpConnectionClosing => return .without_answer,
                    error.HttpHeadersOversize => .{ "431 Request Header Fields Too Large", "headers too large" },
                    error.HttpHeadersInvalid => .{ "400 Bad Request", "malformed HTTP request" },
                    else => blk: {
                        if (conn.timeout_kind != .head) return .without_answer;
                        break :blk .{ "408 Request Timeout", "request header read timed out" };
                    },
                };
                writeErrorAnswer(&conn.writer, status_line, message, "invalid_request_error", null);
                return .after_last_answer;
            };

            self.handleRequest(&req, conn);
            // The next request may already be in the read buffer, where no wait would refuse it.
            if (conn.client_gone) return .without_answer;
            if (!req.head.keep_alive) return .after_last_answer;
            is_keep_alive = true;
        }
        return if (is_keep_alive) .after_last_answer else .without_answer;
    }

    fn handleRequest(self: *HttpServer, req: *std.http.Server.Request, conn: *Connection) void {
        const t_start_ns = self.config.diag_clock.nowNs(self.io);
        const t_start_wall_ns = std.Io.Clock.awake.now(self.io).nanoseconds;
        var arena_impl = std.heap.ArenaAllocator.init(self.allocator);
        defer arena_impl.deinit();
        const arena = arena_impl.allocator();

        // Copy head metadata BEFORE calling `readerExpectContinue`, because Zig 0.17.1
        // invalidates `req.head` string slices once the body reader is created.
        const method = req.head.method;
        const raw_target = arena.dupe(u8, req.head.target) catch {
            openai.respondError(req, arena, .{ .status = .internal_server_error, .message = "out of memory", .err_type = "server_error" });
            return;
        };
        const path = stripQuery(raw_target);

        // Enforce Origin/Host access rules before Expect, body framing, /health, and auth.
        // Single owner: `checkBrowserAccess` itself skips when `--api-key` is configured.
        switch (browser_guard.checkBrowserAccess(req, self.config.api_key, self.config.allow_origins)) {
            .allow => {},
            .deny => |reason| {
                openai.respondError(req, arena, .{
                    .status = .forbidden,
                    .message = browser_guard.denyMessage(reason),
                    .err_type = "invalid_request_error",
                    .code = "forbidden_origin",
                });
                return;
            },
        }

        // Reject unsupported Expect values across all methods/routes before responding so
        // bodyless GET/HEAD routes return 417 instead of dropping the connection in
        // `std.http.Server.Request.respond`.
        if (req.head.expect) |exp| {
            if (!std.mem.eql(u8, exp, "100-continue")) {
                openai.respondError(req, arena, .{
                    .status = .expectation_failed,
                    .message = "unsupported Expect header",
                    .err_type = "invalid_request_error",
                });
                return;
            }
        }

        // Fail closed on GET/HEAD requests carrying a body (non-zero Content-Length or chunked
        // Transfer-Encoding) BEFORE routing (including unauthenticated GET /health) so
        // `std.http.Server.Request.discardBody` never blocks draining an arbitrary unread body
        // or panics on truncated/aborted keep-alive bodies.
        const request_body = takeRequestBody(req);
        if ((method == .GET or method == .HEAD) and request_body != .none) {
            if (request_body == .length and request_body.length > self.config.max_body_bytes) {
                openai.respondError(req, arena, .{
                    .status = .payload_too_large,
                    .message = "request body exceeds max_body_bytes limit",
                    .err_type = "invalid_request_error",
                });
                return;
            }
            openai.respondError(req, arena, .{
                .status = .bad_request,
                .message = "request body is not allowed for GET/HEAD requests",
                .err_type = "invalid_request_error",
            });
            return;
        }

        var auth_header: ?[]const u8 = null;
        var auth_count: usize = 0;
        var hit = req.iterateHeaders();
        while (hit.next()) |h| {
            if (std.ascii.eqlIgnoreCase(h.name, "authorization")) {
                auth_count += 1;
                if (auth_count == 1) {
                    auth_header = arena.dupe(u8, h.value) catch null;
                }
            }
        }

        // GET /health is always unauthenticated so liveness probes work even with --api-key.
        if (std.mem.eql(u8, path, "/health")) {
            if (method != .GET and method != .HEAD) {
                openai.respondError(req, arena, .{
                    .status = .method_not_allowed,
                    .message = "method not allowed for /health",
                    .err_type = "invalid_request_error",
                });
                return;
            }
            if (self.shutting_down.load(.acquire)) {
                openai.respondJson(req, .service_unavailable, "{\"status\":\"draining\"}\n") catch {};
            } else {
                openai.respondJson(req, .ok, "{\"status\":\"ok\"}\n") catch {};
            }
            return;
        }

        // Optional Bearer auth on every other route (reject duplicate Authorization headers).
        if (self.config.api_key) |expected_key| {
            if (auth_count != 1 or !verifyBearerAuth(auth_header, expected_key)) {
                openai.respondError(req, arena, .{
                    .status = .unauthorized,
                    .message = "invalid or missing API key",
                    .err_type = "authentication_error",
                    .code = "invalid_api_key",
                });
                return;
            }
        }

        if (self.shutting_down.load(.acquire)) {
            self.logSink().writeRefusal(self.io, self.config.diag_clock.nowNs(self.io), 503, "server_shutting_down", self.host);
            openai.respondError(req, arena, .{
                .status = .service_unavailable,
                .message = SHUTTING_DOWN_REASON,
                .err_type = "server_error",
                .code = "server_shutting_down",
            });
            return;
        }

        // GET /v1/models
        if (std.mem.eql(u8, path, "/v1/models")) {
            if (method != .GET and method != .HEAD) {
                openai.respondError(req, arena, .{
                    .status = .method_not_allowed,
                    .message = "method not allowed for /v1/models",
                    .err_type = "invalid_request_error",
                });
                return;
            }
            const payload = openai.formatModelsListJson(arena, self.host.servedModelName(), self.host.created_unix) catch {
                openai.respondError(req, arena, .{ .status = .internal_server_error, .message = "out of memory", .err_type = "server_error" });
                return;
            };
            openai.respondJson(req, .ok, payload) catch {};
            return;
        }

        // GET /v1/models/{id}
        if (std.mem.startsWith(u8, path, "/v1/models/")) {
            if (method != .GET and method != .HEAD) {
                openai.respondError(req, arena, .{
                    .status = .method_not_allowed,
                    .message = "method not allowed for /v1/models/{id}",
                    .err_type = "invalid_request_error",
                });
                return;
            }
            const req_id = path["/v1/models/".len..];
            if (!std.mem.eql(u8, req_id, self.host.servedModelName())) {
                openai.respondError(req, arena, .{
                    .status = .not_found,
                    .message = "model not found",
                    .err_type = "invalid_request_error",
                    .code = "model_not_found",
                });
                return;
            }
            const payload = openai.formatSingleModelJson(arena, self.host.servedModelName(), self.host.created_unix) catch {
                openai.respondError(req, arena, .{ .status = .internal_server_error, .message = "out of memory", .err_type = "server_error" });
                return;
            };
            openai.respondJson(req, .ok, payload) catch {};
            return;
        }

        const diag_ctx: openai.DiagContext = .{
            .t_start_ns = t_start_ns,
            .t_start_wall_ns = t_start_wall_ns,
            .clock = self.config.diag_clock,
            .footprint = self.config.diag_footprint,
            .sink = self.logSink(),
            .sse_keep_alive_ms = self.config.sse_keep_alive_ms,
        };

        var req_alloc = request_memory.RequestAllocator.init(self.allocator, &self.request_budget);
        defer std.debug.assert(req_alloc.used == 0 and req_alloc.body_phase_bytes == 0);

        // POST /tokenize
        if (std.mem.eql(u8, path, "/tokenize")) {
            if (method != .POST) {
                openai.respondError(req, arena, .{
                    .status = .method_not_allowed,
                    .message = "POST required for /tokenize",
                    .err_type = "invalid_request_error",
                });
                return;
            }
            var body_owned = readBodyOrRespond(req, conn, arena, &req_alloc, request_body, self.config.max_body_bytes) orelse return;
            defer body_owned.deinit(req_alloc.allocator());
            openai.handleTokenizeWithBudget(req, arena, &req_alloc, self.tok, body_owned.items);
            return;
        }

        // POST /v1/completions
        if (std.mem.eql(u8, path, "/v1/completions")) {
            if (method != .POST) {
                openai.respondError(req, arena, .{
                    .status = .method_not_allowed,
                    .message = "POST required for /v1/completions",
                    .err_type = "invalid_request_error",
                });
                return;
            }
            var body_owned = readBodyOrRespond(req, conn, arena, &req_alloc, request_body, self.config.max_body_bytes) orelse return;
            defer body_owned.deinit(req_alloc.allocator());
            var comp_diag = diag_ctx;
            comp_diag.t_after_body_wall_ns = std.Io.Clock.awake.now(self.io).nanoseconds;
            openai.handleCompletionsWithBudget(req, self.io, arena, self.allocator, &req_alloc, &body_owned, self.host, self.tok, body_owned.items, self.config.sampling_defaults, self.tracker(conn), comp_diag, self.config.prompt_logits_dump_enabled);
            return;
        }

        // POST /v1/chat/completions (host-owned via packages/quicktok; fails closed with 501 if unavailable)
        if (std.mem.eql(u8, path, "/v1/chat/completions")) {
            if (method != .POST) {
                openai.respondError(req, arena, .{
                    .status = .method_not_allowed,
                    .message = "POST required for /v1/chat/completions",
                    .err_type = "invalid_request_error",
                });
                return;
            }
            const chat_tpl = switch (self.config.chat_template) {
                .available => |tpl| tpl,
                .unavailable => {
                    openai.respondError(req, arena, .{
                        .status = .not_implemented,
                        .message = tokenizer.NO_CHAT_TEMPLATE,
                        .err_type = "invalid_request_error",
                        .code = "template_engine_unavailable",
                    });
                    return;
                },
            };
            var body_owned = readBodyOrRespond(req, conn, arena, &req_alloc, request_body, self.config.max_body_bytes) orelse return;
            defer body_owned.deinit(req_alloc.allocator());
            var chat_diag = diag_ctx;
            chat_diag.t_after_body_wall_ns = std.Io.Clock.awake.now(self.io).nanoseconds;
            chat_completions.handleChatCompletionsWithBudget(req, self.io, arena, self.allocator, &req_alloc, &body_owned, self.host, self.tok, chat_tpl, body_owned.items, self.config.sampling_defaults, self.tracker(conn), chat_diag);
            return;
        }

        openai.respondError(req, arena, .{
            .status = .not_found,
            .message = "unknown endpoint",
            .err_type = "invalid_request_error",
            .code = "unknown_url",
        });
    }
};

fn stripQuery(target: []const u8) []const u8 {
    if (std.mem.indexOfScalar(u8, target, '?')) |idx| {
        return target[0..idx];
    }
    return target;
}

fn verifyBearerAuth(auth_header: ?[]const u8, expected_key: []const u8) bool {
    const hdr = auth_header orelse return false;
    const prefix = "Bearer ";
    if (hdr.len < prefix.len) return false;
    if (!std.ascii.eqlIgnoreCase(hdr[0..prefix.len], prefix)) return false;
    const provided = hdr[prefix.len..];
    if (provided.len != expected_key.len) return false;
    var diff: u8 = 0;
    for (provided, expected_key) |a, b| {
        diff |= a ^ b;
    }
    return diff == 0;
}

const BodyReadError = error{
    PayloadTooLarge,
    BadRequest,
    ExpectationFailed,
    ReadFailed,
    OutOfMemory,
};

/// Writes an error answer for a connection that has no parsed request. `code` is written as a JSON string, or
/// as `null`. A client that does not take it is the business of `Connection`, which remembers that the client is gone.
fn writeErrorAnswer(w: *std.Io.Writer, status_line: []const u8, message: []const u8, err_type: []const u8, code: ?[]const u8) void {
    const body_fmt = "{{\"error\":{{\"message\":\"{s}\",\"type\":\"{s}\",\"param\":null,\"code\":{s}{s}{s}}}}}\n";
    const quote: []const u8 = if (code != null) "\"" else "";
    const body_args = .{ message, err_type, quote, code orelse "null", quote };
    w.print(
        "HTTP/1.1 {s}\r\n" ++
            "content-type: application/json\r\n" ++
            "connection: close\r\n" ++
            "content-length: {d}\r\n\r\n" ++ body_fmt,
        .{ status_line, std.fmt.count(body_fmt, body_args) } ++ body_args,
    ) catch return;
    w.flush() catch return;
}

const RequestBody = union(enum) {
    none,
    length: u64,
    chunked,
};

/// The only place that decides whether a request has a body. For `.none` it also clears the
/// framing fields of `req.head`, so neither qsrv nor std's `respond` makes a body reader or
/// sends `100 Continue`.
fn takeRequestBody(req: *std.http.Server.Request) RequestBody {
    switch (req.head.transfer_encoding) {
        .chunked => return .chunked,
        .none => {},
    }
    const length = req.head.content_length orelse 0;
    if (length > 0) return .{ .length = length };
    req.head.content_length = null;
    req.head.expect = null;
    return .none;
}

fn readBodyOrRespond(
    req: *std.http.Server.Request,
    conn: *Connection,
    arena: Allocator,
    req_alloc: *request_memory.RequestAllocator,
    request_body: RequestBody,
    max_body_bytes: usize,
) ?std.ArrayList(u8) {
    conn.beginRequestBody();
    const body_result = readBodyBounded(req, conn, req_alloc, request_body, max_body_bytes);
    conn.beginAnswer();
    return body_result catch |err| {
        if (err == error.ReadFailed and conn.timeout_kind == .body) {
            openai.respondError(req, arena, .{
                .status = .request_timeout,
                .message = "request body read timed out",
                .err_type = "invalid_request_error",
            });
            return null;
        }
        switch (err) {
            error.PayloadTooLarge => openai.respondError(req, arena, .{
                .status = .payload_too_large,
                .message = "request body exceeds max_body_bytes limit",
                .err_type = "invalid_request_error",
            }),
            error.BadRequest => openai.respondError(req, arena, .{
                .status = .bad_request,
                .message = "malformed HTTP request body",
                .err_type = "invalid_request_error",
            }),
            error.ExpectationFailed => openai.respondError(req, arena, .{
                .status = .expectation_failed,
                .message = "unsupported Expect header",
                .err_type = "invalid_request_error",
            }),
            error.OutOfMemory => openai.respondError(req, arena, openai.oomErrorResponse(req_alloc, "out of memory reading request body")),
            error.ReadFailed => openai.respondError(req, arena, .{
                .status = .bad_request,
                .message = "failed to read request body",
                .err_type = "invalid_request_error",
            }),
        }
        return null;
    };
}

/// Grows `out` incrementally as body bytes arrive without pre-reserving `Content-Length`,
/// capping growth at `exact_total` / `max_body_bytes`.
fn appendBodyBytes(
    work_alloc: Allocator,
    out: *std.ArrayList(u8),
    bytes: []const u8,
    exact_total: ?usize,
    max_body_bytes: usize,
) Allocator.Error!void {
    if (bytes.len == 0) return;
    const cap_limit: usize = if (exact_total) |et| @min(et, max_body_bytes) else max_body_bytes;
    if (out.items.len == 0) {
        const init_cap: usize = if (exact_total != null and exact_total.? == bytes.len)
            bytes.len
        else
            @min(cap_limit, @max(bytes.len, @as(usize, 256)));
        try out.ensureTotalCapacityPrecise(work_alloc, init_cap);
    } else if (out.capacity < out.items.len + bytes.len) {
        const grown = @max(out.items.len + bytes.len, out.capacity *| 2);
        const target = @min(cap_limit, grown);
        try out.ensureTotalCapacityPrecise(work_alloc, target);
    }
    out.appendSliceAssumeCapacity(bytes);
}

/// Single-owner bounded hex chunk-size line reader (RFC 9112 §7.1).
/// Rejects non-hex digits, empty size lines, bare LF, and oversized lines with `BadRequest`,
/// and checks integer overflow and `max_remaining` before any chunk payload is read (`PayloadTooLarge`).
fn readBoundedChunkSize(in: *std.Io.Reader, max_remaining: u64) BodyReadError!u64 {
    const State = enum { digits, ows_or_semi, ext, cr };
    var state: State = .digits;
    var saw_digit = false;
    var overflowed = false;
    var chunk_len: u64 = 0;
    var line_len: usize = 0;

    while (true) {
        const b = in.takeByte() catch |err| switch (err) {
            error.EndOfStream, error.ReadFailed => return error.ReadFailed,
        };
        line_len += 1;
        if (line_len > MAX_CHUNK_LINE_BYTES) return error.BadRequest;

        switch (state) {
            .digits => switch (b) {
                '0'...'9', 'a'...'f', 'A'...'F' => {
                    const digit: u64 = switch (b) {
                        '0'...'9' => b - '0',
                        'a'...'f' => b - 'a' + 10,
                        'A'...'F' => b - 'A' + 10,
                        else => unreachable,
                    };
                    saw_digit = true;
                    if (!overflowed) {
                        if (std.math.mul(u64, chunk_len, 16)) |shifted| {
                            if (std.math.add(u64, shifted, digit)) |sum| {
                                chunk_len = sum;
                            } else |_| overflowed = true;
                        } else |_| overflowed = true;
                    }
                },
                ' ', '\t' => {
                    if (!saw_digit) return error.BadRequest;
                    state = .ows_or_semi;
                },
                ';' => {
                    if (!saw_digit) return error.BadRequest;
                    state = .ext;
                },
                '\r' => {
                    if (!saw_digit) return error.BadRequest;
                    state = .cr;
                },
                else => return error.BadRequest,
            },
            .ows_or_semi => switch (b) {
                ' ', '\t' => {},
                ';' => state = .ext,
                '\r' => state = .cr,
                else => return error.BadRequest,
            },
            .ext => switch (b) {
                '\r' => state = .cr,
                '\n' => return error.BadRequest,
                else => {},
            },
            .cr => {
                if (b != '\n') return error.BadRequest;
                if (overflowed or chunk_len > max_remaining) return error.PayloadTooLarge;
                return chunk_len;
            },
        }
    }
}

fn consumeBoundedTrailers(in: *std.Io.Reader, max_bytes: usize) BodyReadError!void {
    const State = enum { line_start, line_start_cr, in_header, in_header_cr };
    var state: State = .line_start;
    var total: usize = 0;

    while (true) {
        const b = in.takeByte() catch |err| switch (err) {
            error.EndOfStream, error.ReadFailed => return error.ReadFailed,
        };
        total += 1;
        if (total > max_bytes) return error.BadRequest;

        switch (state) {
            .line_start => switch (b) {
                '\r' => state = .line_start_cr,
                '\n' => return error.BadRequest,
                else => state = .in_header,
            },
            .line_start_cr => {
                if (b != '\n') return error.BadRequest;
                return;
            },
            .in_header => switch (b) {
                '\r' => state = .in_header_cr,
                '\n' => return error.BadRequest,
                else => {},
            },
            .in_header_cr => {
                if (b != '\n') return error.BadRequest;
                state = .line_start;
            },
        }
    }
}

fn readChunkedBodyBounded(
    req: *std.http.Server.Request,
    conn: *const Connection,
    req_alloc: *request_memory.RequestAllocator,
    max_body_bytes: usize,
) BodyReadError!std.ArrayList(u8) {
    errdefer {
        req.head.keep_alive = false;
        req.server.reader.state = .closing;
    }

    const flush_expect = req.head.expect != null;
    req.writeExpectContinue() catch |err| switch (err) {
        error.HttpExpectationFailed => {
            req.head.expect = null;
            return error.ExpectationFailed;
        },
        else => return error.ReadFailed,
    };
    if (flush_expect) {
        req.server.out.flush() catch return error.ReadFailed;
    }

    const in = req.server.reader.in;
    const work_alloc = req_alloc.allocator();
    defer req_alloc.endBodyPhase();
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(work_alloc);

    while (true) {
        if (out.items.len > 0 and !req_alloc.in_body_phase and in.bufferedLen() == 0 and !conn.hasImmediateBytes()) {
            if (!req_alloc.enterBodyPhase()) return error.OutOfMemory;
        }
        const remaining_budget: u64 = @intCast(max_body_bytes - out.items.len);
        const chunk_len = try readBoundedChunkSize(in, remaining_budget);
        if (chunk_len == 0) {
            try consumeBoundedTrailers(in, MAX_CHUNK_TRAILER_BYTES);
            req.server.reader.state = .ready;
            return out;
        }

        var rem: usize = @intCast(chunk_len);
        while (rem > 0) {
            if (out.items.len > 0 and !req_alloc.in_body_phase and in.bufferedLen() == 0 and !conn.hasImmediateBytes()) {
                if (!req_alloc.enterBodyPhase()) return error.OutOfMemory;
            }
            const avail = in.peekGreedy(1) catch return error.ReadFailed;
            const take_n = @min(rem, avail.len);
            try appendBodyBytes(work_alloc, &out, avail[0..take_n], null, max_body_bytes);
            in.toss(take_n);
            rem -= take_n;
        }

        const crlf = in.takeArray(2) catch return error.ReadFailed;
        if (crlf[0] != '\r' or crlf[1] != '\n') return error.BadRequest;
    }
}

fn readBodyBounded(
    req: *std.http.Server.Request,
    conn: *const Connection,
    req_alloc: *request_memory.RequestAllocator,
    request_body: RequestBody,
    max_body_bytes: usize,
) BodyReadError!std.ArrayList(u8) {
    const content_length = switch (request_body) {
        .none => return .empty,
        .chunked => {
            if (req.head.content_length != null) {
                req.head.keep_alive = false;
                req.server.reader.state = .closing;
                return error.BadRequest;
            }
            return readChunkedBodyBounded(req, conn, req_alloc, max_body_bytes);
        },
        .length => |n| n,
    };
    if (content_length > max_body_bytes) {
        req.head.keep_alive = false;
        return error.PayloadTooLarge;
    }

    var transfer_buf: [8192]u8 = undefined;
    const body_reader = req.readerExpectContinue(&transfer_buf) catch |err| switch (err) {
        error.HttpExpectationFailed => {
            // Clear `expect` so `respondError` -> `req.respond` does not re-trigger
            // `writeExpectContinue` and swallow the 417 response.
            req.head.expect = null;
            req.head.keep_alive = false;
            return error.ExpectationFailed;
        },
        else => {
            req.head.keep_alive = false;
            return error.ReadFailed;
        },
    };

    const work_alloc = req_alloc.allocator();
    defer req_alloc.endBodyPhase();
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(work_alloc);
    errdefer {
        req.head.keep_alive = false;
        req.server.reader.state = .closing;
    }
    const exact_len: usize = @intCast(content_length);
    while (out.items.len < exact_len) {
        if (out.items.len > 0 and !req_alloc.in_body_phase and body_reader.bufferedLen() == 0 and !conn.hasImmediateBytes()) {
            if (!req_alloc.enterBodyPhase()) return error.OutOfMemory;
        }
        const avail = body_reader.peekGreedy(1) catch |err| switch (err) {
            error.EndOfStream => break,
            error.ReadFailed => return error.ReadFailed,
        };
        const take_n = @min(exact_len - out.items.len, avail.len);
        if (take_n > max_body_bytes - out.items.len) return error.PayloadTooLarge;
        try appendBodyBytes(work_alloc, &out, avail[0..take_n], exact_len, max_body_bytes);
        body_reader.toss(take_n);
    }
    if (out.items.len != content_length) return error.ReadFailed;
    // Drain the 0-byte EOF marker on `std.Io.Reader.Limited` so keep-alive reader state resets cleanly.
    var eof_probe: [1]u8 = undefined;
    _ = body_reader.readSliceShort(&eof_probe) catch return error.ReadFailed;
    return out;
}

test "error-path: appendBodyBytes" {
    const qsgate = @import("qsgate");
    const runs = try qsgate.run(struct {
        fn go(a: Allocator) !void {
            var out: std.ArrayList(u8) = .empty;
            defer out.deinit(a);
            try appendBodyBytes(a, &out, "hello ", 11, 64);
            try appendBodyBytes(a, &out, "world", 11, 64);
            try std.testing.expectEqualStrings("hello world", out.items);
        }
    }.go, .{});
    try std.testing.expect(runs >= 2);
}
