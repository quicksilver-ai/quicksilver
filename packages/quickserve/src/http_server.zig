//! Bounded HTTP/1.1 server for `quickserve` over Zig stdlib (`std.Io.net` + `std.http.Server`).
//!
//! Guarantees:
//! - Bounded active connections (`max_connections`); excess connections receive `503` and close immediately.
//! - Bounded request body reads (`max_body_bytes`); oversized payloads receive `413 Payload Too Large`
//!   with `keep_alive = false` so oversized bodies are never drained.
//! - Optional constant-time Bearer API key authentication (`--api-key`) on `/v1/*` routes.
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

const Allocator = std.mem.Allocator;

pub const DEFAULT_HOST: []const u8 = "127.0.0.1";
pub const DEFAULT_PORT: u16 = 8080;
pub const DEFAULT_MAX_BODY_BYTES: usize = 4 * 1024 * 1024;
pub const DEFAULT_MAX_CONNECTIONS: u32 = 32;
pub const DEFAULT_HEAD_READ_TIMEOUT_MS: u32 = 30_000;
pub const DEFAULT_BODY_IDLE_TIMEOUT_MS: u32 = 60_000;
pub const DEFAULT_KEEP_ALIVE_IDLE_TIMEOUT_MS: u32 = 60_000;
/// Time that a running request has after `stop()` to write the end of its answer.
pub const DEFAULT_SHUTDOWN_DRAIN_MS: u32 = 10_000;
pub const READ_HEADER_BUF_BYTES: usize = 16 * 1024;
const MAX_CHUNK_LINE_BYTES: usize = 4096;
const MAX_CHUNK_TRAILER_BYTES: usize = READ_HEADER_BUF_BYTES;

pub const ServerConfig = struct {
    host: []const u8 = DEFAULT_HOST,
    port: u16 = DEFAULT_PORT,
    max_connections: u32 = DEFAULT_MAX_CONNECTIONS,
    max_body_bytes: usize = DEFAULT_MAX_BODY_BYTES,
    head_read_timeout_ms: u32 = DEFAULT_HEAD_READ_TIMEOUT_MS,
    body_idle_timeout_ms: u32 = DEFAULT_BODY_IDLE_TIMEOUT_MS,
    body_total_timeout_ms: u32 = 600_000,
    keep_alive_idle_timeout_ms: u32 = DEFAULT_KEEP_ALIVE_IDLE_TIMEOUT_MS,
    write_stall_timeout_ms: u32 = 60_000,
    finish_idle_timeout_ms: u32 = 2_000,
    finish_total_timeout_ms: u32 = 10_000,
    finish_max_bytes: usize = 64 * 1024 * 1024,
    sse_keep_alive_ms: u32 = openai.DEFAULT_SSE_KEEP_ALIVE_MS,
    shutdown_drain_ms: u32 = DEFAULT_SHUTDOWN_DRAIN_MS,
    api_key: ?[]const u8 = null,
    sampling_defaults: qe.Sampling = .{},
    chat_template: tokenizer.TemplateStatus = .unavailable,
    diag_clock: diag.Clock = diag.Clock.monotonic(),
    diag_footprint: diag.FootprintReader = diag.FootprintReader.system(),
    diag_sink: ?*diag.LogSink = null,
    prompt_logits_dump_enabled: bool = false,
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
    default_diag_sink: diag.LogSink = diag.LogSink.stderr(),
    listener: std.Io.net.Server,
    bound_port: u16,
    wake_fds: [2]std.posix.fd_t,

    shutting_down: std.atomic.Value(bool) = .init(false),
    listener_closed: std.atomic.Value(bool) = .init(false),

    mu: std.Io.Mutex = .init,
    cond: std.Io.Condition = .init,
    active_connections: u32 = 0,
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
            try addr.listen(io, .{ .reuse_address = false });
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
        return .{
            .allocator = allocator,
            .io = io,
            .host = host,
            .tok = tok,
            .config = config,
            .listener = listener,
            .bound_port = port,
            .wake_fds = wake_fds,
        };
    }

    fn setFdCloexec(fd: std.posix.fd_t) void {
        _ = std.c.fcntl(fd, std.posix.F.SETFD, @as(c_int, std.posix.FD_CLOEXEC));
    }

    fn setFdNonBlocking(fd: std.posix.fd_t, enable: bool) error{Unexpected}!void {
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
        fatal_listener,
    };

    /// Pure classifier for `accept(2)` errnos (#1822): distinguishes transient resource
    /// exhaustion (`EMFILE`/`ENFILE`/`ENOBUFS`/`ENOMEM`) and per-connection aborts from
    /// fatal listener errors so the accept loop never terminates permanently on FD exhaustion.
    pub fn classifyAcceptErrno(e: anytype) AcceptAction {
        return switch (e) {
            .INTR => .retry_immediate,
            .AGAIN, .CONNABORTED, .PROTO => .ignore_connection,
            .MFILE, .NFILE, .NOBUFS, .NOMEM => .backoff_transient,
            else => .fatal_listener,
        };
    }

    const ACCEPT_BACKOFF_MS: i32 = 50;

    fn acceptNonBlocking(listen_fd: std.posix.fd_t) error{ TransientResourceExhausted, AcceptFailed }!?std.Io.net.Stream {
        while (true) {
            var storage: std.c.sockaddr.storage = std.mem.zeroes(std.c.sockaddr.storage);
            var sa_len: std.c.socklen_t = @sizeOf(std.c.sockaddr.storage);
            const rc = std.c.accept(listen_fd, @ptrCast(&storage), &sa_len);
            if (rc >= 0) {
                const fd: std.posix.fd_t = @intCast(rc);
                setFdCloexec(fd);
                // macOS/BSD inherit O_NONBLOCK from the listening socket; restore blocking mode
                // on the accepted client socket for `std.Io.net.Stream.reader/writer`.
                setFdNonBlocking(fd, false) catch {
                    _ = std.c.close(fd);
                    return null;
                };
                const peer_addr: std.Io.net.IpAddress = switch (storage.family) {
                    std.c.AF.INET => blk: {
                        const sa_in: *const std.c.sockaddr.in = @ptrCast(&storage);
                        break :blk .{ .ip4 = .{
                            .bytes = @bitCast(sa_in.addr),
                            .port = std.mem.bigToNative(u16, sa_in.port),
                        } };
                    },
                    std.c.AF.INET6 => blk: {
                        const sa_in6: *const std.c.sockaddr.in6 = @ptrCast(&storage);
                        break :blk .{ .ip6 = .{
                            .bytes = sa_in6.addr,
                            .port = std.mem.bigToNative(u16, sa_in6.port),
                            .flow = std.mem.bigToNative(u32, sa_in6.flowinfo),
                            .interface = .{ .index = sa_in6.scope_id },
                        } };
                    },
                    else => .{ .ip4 = .loopback(0) },
                };
                return .{ .socket = .{
                    .handle = fd,
                    .address = peer_addr,
                } };
            }
            switch (classifyAcceptErrno(std.posix.errno(rc))) {
                .retry_immediate => continue,
                .ignore_connection => return null,
                .backoff_transient => return error.TransientResourceExhausted,
                .fatal_listener => return error.AcceptFailed,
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

        const listen_rc = std.c.listen(fd, 128);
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
        while (self.active_connections > 0) {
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

        while (!self.shutting_down.load(.acquire)) {
            var pfds = [_]std.posix.pollfd{
                .{ .fd = listen_fd, .events = std.posix.POLL.IN, .revents = 0 },
                .{ .fd = wake_rfd, .events = std.posix.POLL.IN, .revents = 0 },
            };
            const ready = std.posix.poll(&pfds, -1) catch |err| switch (err) {
                error.SystemResources => continue,
                else => break,
            };
            if (self.shutting_down.load(.acquire)) break;
            if (ready <= 0) continue;
            if ((pfds[1].revents & (std.posix.POLL.IN | std.posix.POLL.HUP | std.posix.POLL.ERR)) != 0) {
                if (self.shutting_down.load(.acquire)) break;
            }
            if ((pfds[0].revents & (std.posix.POLL.ERR | std.posix.POLL.NVAL)) != 0) break;
            if ((pfds[0].revents & std.posix.POLL.IN) == 0) continue;

            const stream = (acceptNonBlocking(listen_fd) catch |err| switch (err) {
                error.TransientResourceExhausted => {
                    // Back off briefly while polling only `wake_rfd` so the accept loop does not
                    // busy-spin on the readable listener socket while still reacting immediately to `stop()`.
                    var wake_pfd = [_]std.posix.pollfd{
                        .{ .fd = wake_rfd, .events = std.posix.POLL.IN, .revents = 0 },
                    };
                    _ = std.posix.poll(&wake_pfd, ACCEPT_BACKOFF_MS) catch {};
                    continue;
                },
                error.AcceptFailed => break,
            }) orelse continue;

            const max_conn = @max(self.config.max_connections, 1);
            const fd = stream.socket.handle;

            self.mu.lockUncancelable(self.io);
            if (self.shutting_down.load(.acquire)) {
                self.mu.unlock(self.io);
                sendQuick503AndClose(self.io, stream, "server is shutting down");
                continue;
            }
            if (self.active_connections >= max_conn) {
                self.mu.unlock(self.io);
                sendQuick503AndClose(self.io, stream, "too many concurrent connections");
                continue;
            }
            self.live_sockets.append(self.allocator, .{ .fd = fd }) catch {
                self.mu.unlock(self.io);
                sendQuick503AndClose(self.io, stream, "out of memory tracking connection");
                continue;
            };
            self.active_connections += 1;
            self.mu.unlock(self.io);

            const t = std.Thread.spawn(.{}, connectionThreadMain, .{ self, stream }) catch {
                self.unregisterSocket(fd);
                stream.close(self.io);
                self.releaseConnection();
                continue;
            };
            t.detach();
        }
        self.closeListenerOnce();
        self.waitConnectionsDrained();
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
    fn setReading(self: *HttpServer, fd: std.posix.fd_t, reading: bool) void {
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
        if (self.active_connections == 0) {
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

    fn tracker(self: *HttpServer, client_fd: std.posix.fd_t) openai.InflightTracker {
        return .{
            .ctx = @ptrCast(self),
            .register_fn = registerInflight,
            .confirm_submitted_fn = confirmSubmitted,
            .unregister_fn = unregisterInflight,
            .client_fd = client_fd,
        };
    }

    fn connectionThreadMain(self: *HttpServer, stream: std.Io.net.Stream) void {
        const fd = stream.socket.handle;
        defer {
            self.unregisterSocket(fd);
            stream.close(self.io);
            self.releaseConnection();
        }

        var read_buf: [READ_HEADER_BUF_BYTES]u8 = undefined;
        var write_buf: [16 * 1024]u8 = undefined;
        var deadline_reader = ConnectionReadDeadline.init(
            self,
            fd,
            self.io,
            &read_buf,
            self.config.head_read_timeout_ms,
            self.config.body_idle_timeout_ms,
            self.config.keep_alive_idle_timeout_ms,
        );
        var sw = stream.writer(self.io, &write_buf);
        var http_srv = std.http.Server.init(&deadline_reader.interface, &sw.interface);

        var is_keep_alive = false;
        while (!self.shutting_down.load(.acquire)) {
            deadline_reader.beginRequestHead(is_keep_alive);
            var req = http_srv.receiveHead() catch |err| {
                deadline_reader.endRequestRead();
                switch (err) {
                    error.HttpConnectionClosing => return,
                    error.HttpHeadersOversize => {
                        sendHeadErrorAndClose(&sw.interface, fd, "431 Request Header Fields Too Large", "headers too large");
                        return;
                    },
                    error.HttpHeadersInvalid => {
                        sendHeadErrorAndClose(&sw.interface, fd, "400 Bad Request", "malformed HTTP request");
                        return;
                    },
                    else => {
                        if (deadline_reader.timeout_kind == .head) {
                            sendHeadErrorAndClose(&sw.interface, fd, "408 Request Timeout", "request header read timed out");
                        }
                        return;
                    },
                }
            };
            // Head complete: disarm the head deadline immediately so bodyless requests
            // and downstream prefill/decode/streaming run without a read timeout.
            deadline_reader.endRequestRead();

            self.handleRequest(&req, &deadline_reader, fd);
            if (!req.head.keep_alive) return;
            is_keep_alive = true;
        }
    }

    fn handleRequest(
        self: *HttpServer,
        req: *std.http.Server.Request,
        deadline_reader: *ConnectionReadDeadline,
        client_fd: std.posix.fd_t,
    ) void {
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

        // Optional Bearer auth on /v1/* routes (reject duplicate Authorization headers).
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
            openai.respondError(req, arena, .{
                .status = .service_unavailable,
                .message = "server is shutting down",
                .err_type = "server_error",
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
            .sink = self.config.diag_sink orelse &self.default_diag_sink,
            .sse_keep_alive_ms = self.config.sse_keep_alive_ms,
        };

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
            const body = readBodyOrRespond(req, deadline_reader, arena, request_body, self.config.max_body_bytes, client_fd) orelse return;
            openai.handleTokenize(req, arena, self.tok, body);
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
            const body = readBodyOrRespond(req, deadline_reader, arena, request_body, self.config.max_body_bytes, client_fd) orelse return;
            var comp_diag = diag_ctx;
            comp_diag.t_after_body_wall_ns = std.Io.Clock.awake.now(self.io).nanoseconds;
            openai.handleCompletions(req, self.io, arena, self.allocator, self.host, self.tok, body, self.config.sampling_defaults, self.tracker(client_fd), comp_diag, self.config.prompt_logits_dump_enabled);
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
                        .message = "no chat template is available for this model; use /v1/completions",
                        .err_type = "invalid_request_error",
                        .code = "template_engine_unavailable",
                    });
                    return;
                },
            };
            const body = readBodyOrRespond(req, deadline_reader, arena, request_body, self.config.max_body_bytes, client_fd) orelse return;
            var chat_diag = diag_ctx;
            chat_diag.t_after_body_wall_ns = std.Io.Clock.awake.now(self.io).nanoseconds;
            chat_completions.handleChatCompletions(req, self.io, arena, self.allocator, self.host, self.tok, chat_tpl, body, self.config.sampling_defaults, self.tracker(client_fd), chat_diag);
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

fn sendHeadErrorAndClose(w: *std.Io.Writer, fd: std.posix.fd_t, status_line: []const u8, message: []const u8) void {
    var body_buf: [256]u8 = undefined;
    const body = std.fmt.bufPrint(
        &body_buf,
        "{{\"error\":{{\"message\":\"{s}\",\"type\":\"invalid_request_error\",\"param\":null,\"code\":null}}}}\n",
        .{message},
    ) catch return;
    w.print(
        "HTTP/1.1 {s}\r\n" ++
            "content-type: application/json\r\n" ++
            "connection: close\r\n" ++
            "content-length: {d}\r\n\r\n{s}",
        .{ status_line, body.len, body },
    ) catch {};
    w.flush() catch {};
    gracefulHalfClose(fd);
}

const ReaderLimit = @FieldType(std.Io.Reader.Limited, "remaining");

/// Single owner for per-connection HTTP read time limits (#1839):
/// - `awaiting_first_byte`: waits for the first byte of a fresh or idle keep-alive request;
///   timing out before any byte arrives closes silently (`timeout_kind = .idle`).
/// - `head_total`: once >= 1 byte of a request arrives, bounds total time to finish the
///   request head (`DEFAULT_HEAD_READ_TIMEOUT_MS`); timing out sends `408` and closes.
/// - `body_idle`: bounds idle pauses between body bytes (`DEFAULT_BODY_IDLE_TIMEOUT_MS`)
///   for both chunked and `Content-Length` bodies; timing out sends `408` and closes.
/// - `unlimited`: active once the request is completely read so long prefills or slow
///   streaming responses are never interrupted.
/// It also tells the server when the connection waits for request bytes, so that `stop()` closes
/// only those connections at once (#1913).
const ConnectionReadDeadline = struct {
    const Phase = union(enum) {
        awaiting_first_byte: u32,
        head_total: i128,
        body_idle: u32,
        unlimited,
    };

    const TimeoutKind = enum { none, idle, head, body };

    server: *HttpServer,
    fd: std.posix.fd_t,
    io: std.Io,
    head_timeout_ms: u32,
    body_idle_timeout_ms: u32,
    keep_alive_idle_timeout_ms: u32,
    phase: Phase = .unlimited,
    timeout_kind: TimeoutKind = .none,
    interface: std.Io.Reader,

    fn init(
        server: *HttpServer,
        fd: std.posix.fd_t,
        io: std.Io,
        buffer: []u8,
        head_timeout_ms: u32,
        body_idle_timeout_ms: u32,
        keep_alive_idle_timeout_ms: u32,
    ) ConnectionReadDeadline {
        return .{
            .server = server,
            .fd = fd,
            .io = io,
            .head_timeout_ms = head_timeout_ms,
            .body_idle_timeout_ms = body_idle_timeout_ms,
            .keep_alive_idle_timeout_ms = keep_alive_idle_timeout_ms,
            .phase = .unlimited,
            .timeout_kind = .none,
            .interface = .{
                .vtable = &.{ .stream = stream },
                .buffer = buffer,
                .seek = 0,
                .end = 0,
            },
        };
    }

    fn nowNs(self: *const ConnectionReadDeadline) i128 {
        return std.Io.Clock.awake.now(self.io).nanoseconds;
    }

    fn beginRequestHead(self: *ConnectionReadDeadline, is_keep_alive: bool) void {
        self.server.setReading(self.fd, true);
        self.timeout_kind = .none;
        if (self.interface.bufferedLen() > 0) {
            self.phase = .{ .head_total = self.nowNs() + @as(i128, self.head_timeout_ms) * std.time.ns_per_ms };
        } else {
            self.phase = .{ .awaiting_first_byte = if (is_keep_alive) self.keep_alive_idle_timeout_ms else self.head_timeout_ms };
        }
    }

    fn beginRequestBody(self: *ConnectionReadDeadline) void {
        self.server.setReading(self.fd, true);
        self.timeout_kind = .none;
        self.phase = .{ .body_idle = self.body_idle_timeout_ms };
    }

    fn endRequestRead(self: *ConnectionReadDeadline) void {
        self.server.setReading(self.fd, false);
        self.phase = .unlimited;
    }

    fn stream(r: *std.Io.Reader, w: *std.Io.Writer, limit: ReaderLimit) std.Io.Reader.StreamError!usize {
        const self: *ConnectionReadDeadline = @alignCast(@fieldParentPtr("interface", r));
        const dst = limit.slice(try w.writableSliceGreedy(1));
        if (dst.len == 0) return 0;

        while (true) {
            const poll_ms: i32 = switch (self.phase) {
                .unlimited => -1,
                .awaiting_first_byte => |ms| @intCast(@min(ms, @as(u32, std.math.maxInt(i32)))),
                .body_idle => |ms| @intCast(@min(ms, @as(u32, std.math.maxInt(i32)))),
                .head_total => |deadline_ns| blk: {
                    const rem_ns = deadline_ns - self.nowNs();
                    if (rem_ns <= 0) {
                        self.timeout_kind = .head;
                        return error.ReadFailed;
                    }
                    const rem_ms = @divFloor(rem_ns + std.time.ns_per_ms - 1, std.time.ns_per_ms);
                    break :blk @intCast(@min(rem_ms, @as(i128, std.math.maxInt(i32))));
                },
            };

            var pfd = [_]std.posix.pollfd{
                .{ .fd = self.fd, .events = std.posix.POLL.IN, .revents = 0 },
            };
            const ready = std.posix.poll(&pfd, poll_ms) catch return error.ReadFailed;
            if (ready == 0) {
                self.timeout_kind = switch (self.phase) {
                    .awaiting_first_byte => .idle,
                    .head_total => .head,
                    .body_idle => .body,
                    .unlimited => continue,
                };
                return error.ReadFailed;
            }

            const rc = std.c.read(self.fd, dst.ptr, dst.len);
            if (rc > 0) {
                const n: usize = @intCast(rc);
                w.advance(n);
                if (self.phase == .awaiting_first_byte) {
                    self.phase = .{ .head_total = self.nowNs() + @as(i128, self.head_timeout_ms) * std.time.ns_per_ms };
                }
                return n;
            }
            if (rc == 0) return error.EndOfStream;
            if (std.posix.errno(rc) == .INTR) continue;
            return error.ReadFailed;
        }
    }
};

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
    deadline_reader: *ConnectionReadDeadline,
    arena: Allocator,
    request_body: RequestBody,
    max_body_bytes: usize,
    client_fd: std.posix.fd_t,
) ?[]u8 {
    deadline_reader.beginRequestBody();
    defer deadline_reader.endRequestRead();
    return readBodyBounded(req, arena, request_body, max_body_bytes) catch |err| {
        if (err == error.ReadFailed and deadline_reader.timeout_kind == .body) {
            openai.respondError(req, arena, .{
                .status = .request_timeout,
                .message = "request body read timed out",
                .err_type = "invalid_request_error",
            });
            gracefulHalfClose(client_fd);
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
            error.OutOfMemory => openai.respondError(req, arena, .{
                .status = .internal_server_error,
                .message = "out of memory reading request body",
                .err_type = "server_error",
            }),
            error.ReadFailed => openai.respondError(req, arena, .{
                .status = .bad_request,
                .message = "failed to read request body",
                .err_type = "invalid_request_error",
            }),
        }
        gracefulHalfClose(client_fd);
        return null;
    };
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
    arena: Allocator,
    max_body_bytes: usize,
) BodyReadError![]u8 {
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
    var out: std.ArrayList(u8) = .empty;
    var buf: [4096]u8 = undefined;

    while (true) {
        const remaining_budget: u64 = @intCast(max_body_bytes - out.items.len);
        const chunk_len = try readBoundedChunkSize(in, remaining_budget);
        if (chunk_len == 0) {
            try consumeBoundedTrailers(in, MAX_CHUNK_TRAILER_BYTES);
            req.server.reader.state = .ready;
            return out.items;
        }

        var rem: usize = @intCast(chunk_len);
        while (rem > 0) {
            const want = @min(rem, buf.len);
            const n = in.readSliceShort(buf[0..want]) catch return error.ReadFailed;
            if (n == 0) return error.ReadFailed;
            try out.appendSlice(arena, buf[0..n]);
            rem -= n;
        }

        const crlf = in.takeArray(2) catch return error.ReadFailed;
        if (crlf[0] != '\r' or crlf[1] != '\n') return error.BadRequest;
    }
}

fn readBodyBounded(
    req: *std.http.Server.Request,
    arena: Allocator,
    request_body: RequestBody,
    max_body_bytes: usize,
) BodyReadError![]u8 {
    const content_length = switch (request_body) {
        .none => return &.{},
        .chunked => {
            if (req.head.content_length != null) {
                req.head.keep_alive = false;
                req.server.reader.state = .closing;
                return error.BadRequest;
            }
            return readChunkedBodyBounded(req, arena, max_body_bytes);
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

    var out: std.ArrayList(u8) = .empty;
    var chunk: [4096]u8 = undefined;
    while (true) {
        const n = body_reader.readSliceShort(&chunk) catch return error.ReadFailed;
        if (n == 0) break;
        if (n > max_body_bytes - out.items.len) {
            req.head.keep_alive = false;
            return error.PayloadTooLarge;
        }
        try out.appendSlice(arena, chunk[0..n]);
    }
    if (out.items.len != content_length) {
        req.head.keep_alive = false;
        return error.ReadFailed;
    }
    return out.items;
}

fn gracefulHalfClose(fd: std.posix.fd_t) void {
    // Half-close write side (FIN) and briefly drain buffered client bytes so the kernel
    // does not emit TCP RST on close() and discard an in-flight 431/503 response.
    _ = std.c.shutdown(fd, std.posix.SHUT.WR);
    var drain: [4096]u8 = undefined;
    var rounds: usize = 0;
    while (rounds < 8) : (rounds += 1) {
        var pfd = [_]std.posix.pollfd{.{ .fd = fd, .events = std.posix.POLL.IN, .revents = 0 }};
        const ready = std.posix.poll(&pfd, 10) catch break;
        if (ready <= 0) break;
        const n = std.c.read(fd, &drain, drain.len);
        if (n <= 0) break;
    }
}

fn sendQuick503AndClose(io: std.Io, stream: std.Io.net.Stream, reason: []const u8) void {
    defer stream.close(io);
    var wbuf: [512]u8 = undefined;
    var sw = stream.writer(io, &wbuf);
    var body_buf: [256]u8 = undefined;
    const body = std.fmt.bufPrint(
        &body_buf,
        "{{\"error\":{{\"message\":\"{s}\",\"type\":\"server_error\",\"param\":null,\"code\":\"server_busy\"}}}}\n",
        .{reason},
    ) catch return;
    sw.interface.print(
        "HTTP/1.1 503 Service Unavailable\r\ncontent-type: application/json\r\nconnection: close\r\ncontent-length: {d}\r\n\r\n{s}",
        .{ body.len, body },
    ) catch return;
    sw.interface.flush() catch {};
    gracefulHalfClose(stream.socket.handle);
}
