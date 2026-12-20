//! Bounded HTTP/1.1 server for `quickserve` over Zig stdlib (`std.Io.net` + `std.http.Server`).
//!
//! Guarantees:
//! - Bounded active connections (`max_connections`); excess connections receive `503` and close immediately.
//! - Bounded request body reads (`max_body_bytes`); oversized payloads receive `413 Payload Too Large`.
//! - Optional constant-time Bearer API key authentication (`--api-key`) on `/v1/*` routes.
//! - Graceful shutdown drain: stops accepting new connections, cancels every in-flight engine
//!   request, and waits for all worker threads to exit before returning.

const std = @import("std");
const engine_host = @import("engine_host.zig");
const stream_bridge = @import("stream_bridge.zig");
const openai = @import("openai.zig");

const Allocator = std.mem.Allocator;

pub const DEFAULT_MAX_BODY_BYTES: usize = 4 * 1024 * 1024;
pub const DEFAULT_MAX_CONNECTIONS: u32 = 32;
pub const READ_HEADER_BUF_BYTES: usize = 16 * 1024;

pub const ServerConfig = struct {
    host: []const u8 = "127.0.0.1",
    port: u16 = 8080,
    max_connections: u32 = DEFAULT_MAX_CONNECTIONS,
    max_body_bytes: usize = DEFAULT_MAX_BODY_BYTES,
    api_key: ?[]const u8 = null,
};

const InflightEntry = struct {
    req_id: u64,
    bridge: *stream_bridge.RequestBridge,
};

pub const HttpServer = struct {
    allocator: Allocator,
    io: std.Io,
    host: *engine_host.EngineHost,
    config: ServerConfig,
    listener: std.Io.net.Server,
    bound_port: u16,

    shutting_down: std.atomic.Value(bool) = .init(false),
    active_connections: std.atomic.Value(u32) = .init(0),

    mu: std.Io.Mutex = .init,
    cond: std.Io.Condition = .init,
    inflight: std.ArrayList(InflightEntry) = .empty,

    pub fn bind(allocator: Allocator, io: std.Io, host: *engine_host.EngineHost, config: ServerConfig) !HttpServer {
        const addr = try std.Io.net.IpAddress.parse(config.host, config.port);
        const listener = try addr.listen(io, .{ .reuse_address = true });
        const port = switch (listener.socket.address) {
            .ip4 => |a| a.port,
            .ip6 => |a| a.port,
        };
        return .{
            .allocator = allocator,
            .io = io,
            .host = host,
            .config = config,
            .listener = listener,
            .bound_port = port,
        };
    }

    pub fn boundPort(self: *const HttpServer) u16 {
        return self.bound_port;
    }

    /// Initiate graceful shutdown: mark draining, close listening socket to unblock `accept`,
    /// cancel all in-flight engine requests, and wait until all active connection handlers finish.
    pub fn stop(self: *HttpServer) void {
        if (self.shutting_down.swap(true, .acq_rel)) return;

        // Close listener socket to unblock `serve()`'s accept loop.
        self.listener.socket.close(self.io);

        // Cancel every in-flight engine request so active handlers exit promptly.
        self.mu.lockUncancelable(self.io);
        for (self.inflight.items) |entry| {
            entry.bridge.requestCancel();
            self.host.cancel(entry.req_id);
        }
        self.mu.unlock(self.io);
    }

    /// Wait for all active connection threads to finish and release server resources.
    pub fn deinit(self: *HttpServer) void {
        self.stop();
        self.waitConnectionsDrained();
        self.inflight.deinit(self.allocator);
        self.* = undefined;
    }

    pub fn waitConnectionsDrained(self: *HttpServer) void {
        self.mu.lockUncancelable(self.io);
        while (self.active_connections.load(.acquire) > 0) {
            self.cond.waitUncancelable(self.io, &self.mu);
        }
        self.mu.unlock(self.io);
    }

    /// Accept and dispatch incoming HTTP connections until `stop()` is called.
    pub fn serve(self: *HttpServer) void {
        while (!self.shutting_down.load(.acquire)) {
            const stream = self.listener.accept(self.io) catch |err| {
                if (self.shutting_down.load(.acquire)) break;
                switch (err) {
                    error.ConnectionAborted, error.WouldBlock => continue,
                    else => break,
                }
            };

            if (self.shutting_down.load(.acquire)) {
                sendQuick503AndClose(self.io, stream, "server is shutting down");
                continue;
            }

            // Enforce bounded concurrent connections atomically.
            const max_conn = @max(self.config.max_connections, 1);
            var acquired = false;
            var cur = self.active_connections.load(.acquire);
            while (cur < max_conn) {
                if (self.active_connections.cmpxchgWeak(cur, cur + 1, .acq_rel, .acquire)) |actual| {
                    cur = actual;
                } else {
                    acquired = true;
                    break;
                }
            }
            if (!acquired) {
                sendQuick503AndClose(self.io, stream, "too many concurrent connections");
                continue;
            }

            const t = std.Thread.spawn(.{}, connectionThreadMain, .{ self, stream }) catch {
                self.releaseConnection();
                sendQuick503AndClose(self.io, stream, "unable to spawn connection worker");
                continue;
            };
            t.detach();
        }
        self.waitConnectionsDrained();
    }

    fn releaseConnection(self: *HttpServer) void {
        const prev = self.active_connections.fetchSub(1, .acq_rel);
        if (prev == 1) {
            self.mu.lockUncancelable(self.io);
            self.cond.broadcast(self.io);
            self.mu.unlock(self.io);
        }
    }

    fn registerInflight(ctx: *anyopaque, req_id: u64, bridge: *stream_bridge.RequestBridge) Allocator.Error!void {
        const self: *HttpServer = @ptrCast(@alignCast(ctx));
        self.mu.lockUncancelable(self.io);
        self.inflight.append(self.allocator, .{ .req_id = req_id, .bridge = bridge }) catch |err| {
            self.mu.unlock(self.io);
            return err;
        };
        const draining = self.shutting_down.load(.acquire);
        self.mu.unlock(self.io);
        if (draining) {
            bridge.requestCancel();
            self.host.cancel(req_id);
        }
    }

    fn unregisterInflight(ctx: *anyopaque, req_id: u64) void {
        const self: *HttpServer = @ptrCast(@alignCast(ctx));
        self.mu.lockUncancelable(self.io);
        for (self.inflight.items, 0..) |entry, i| {
            if (entry.req_id == req_id) {
                _ = self.inflight.swapRemove(i);
                break;
            }
        }
        self.mu.unlock(self.io);
    }

    fn tracker(self: *HttpServer) openai.InflightTracker {
        return .{
            .ctx = @ptrCast(self),
            .register_fn = registerInflight,
            .unregister_fn = unregisterInflight,
        };
    }

    fn connectionThreadMain(self: *HttpServer, stream: std.Io.net.Stream) void {
        defer {
            stream.close(self.io);
            self.releaseConnection();
        }

        var read_buf: [READ_HEADER_BUF_BYTES]u8 = undefined;
        var write_buf: [16 * 1024]u8 = undefined;
        var sr = stream.reader(self.io, &read_buf);
        var sw = stream.writer(self.io, &write_buf);
        var http_srv = std.http.Server.init(&sr.interface, &sw.interface);

        while (!self.shutting_down.load(.acquire)) {
            var req = http_srv.receiveHead() catch |err| switch (err) {
                error.HttpConnectionClosing => return,
                error.HttpHeadersOversize => {
                    const resp =
                        "HTTP/1.1 431 Request Header Fields Too Large\r\n" ++
                        "content-type: application/json\r\n" ++
                        "connection: close\r\n" ++
                        "content-length: 84\r\n\r\n" ++
                        "{\"error\":{\"message\":\"headers too large\",\"type\":\"invalid_request_error\",\"param\":null}}\n";
                    sw.interface.writeAll(resp) catch {};
                    sw.interface.flush() catch {};
                    return;
                },
                else => return,
            };

            self.handleRequest(&req);
            if (!req.head.keep_alive) return;
        }
    }

    fn handleRequest(self: *HttpServer, req: *std.http.Server.Request) void {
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
        const content_length = req.head.content_length;

        var auth_header: ?[]const u8 = null;
        var hit = req.iterateHeaders();
        while (hit.next()) |h| {
            if (std.ascii.eqlIgnoreCase(h.name, "authorization")) {
                auth_header = arena.dupe(u8, h.value) catch null;
                break;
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

        // Optional Bearer auth on /v1/* routes.
        if (self.config.api_key) |expected_key| {
            if (!verifyBearerAuth(auth_header, expected_key)) {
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
            const body = readBodyBounded(req, arena, content_length, self.config.max_body_bytes) catch |err| {
                switch (err) {
                    error.PayloadTooLarge => openai.respondError(req, arena, .{
                        .status = .payload_too_large,
                        .message = "request body exceeds max_body_bytes limit",
                        .err_type = "invalid_request_error",
                    }),
                    error.ExpectationFailed => openai.respondError(req, arena, .{
                        .status = .expectation_failed,
                        .message = "unsupported Expect header",
                        .err_type = "invalid_request_error",
                    }),
                    else => openai.respondError(req, arena, .{
                        .status = .bad_request,
                        .message = "failed to read request body",
                        .err_type = "invalid_request_error",
                    }),
                }
                return;
            };
            openai.handleCompletions(req, self.io, arena, self.allocator, self.host, body, self.tracker());
            return;
        }

        // POST /v1/chat/completions (enabled in QS-4; fail closed in QS-1)
        if (std.mem.eql(u8, path, "/v1/chat/completions")) {
            if (method != .POST) {
                openai.respondError(req, arena, .{
                    .status = .method_not_allowed,
                    .message = "POST required for /v1/chat/completions",
                    .err_type = "invalid_request_error",
                });
                return;
            }
            openai.respondError(req, arena, .{
                .status = .not_implemented,
                .message = "/v1/chat/completions is not yet enabled in this build",
                .err_type = "invalid_request_error",
                .code = "not_implemented",
            });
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
    ExpectationFailed,
    ReadFailed,
    OutOfMemory,
};

fn readBodyBounded(
    req: *std.http.Server.Request,
    arena: Allocator,
    content_length: ?u64,
    max_body_bytes: usize,
) BodyReadError![]u8 {
    if (content_length) |cl| {
        if (cl > max_body_bytes) {
            // Mark connection non-keep-alive because we refuse to read oversized body.
            req.head.keep_alive = false;
            return error.PayloadTooLarge;
        }
    }

    var transfer_buf: [8192]u8 = undefined;
    const body_reader = req.readerExpectContinue(&transfer_buf) catch |err| switch (err) {
        error.HttpExpectationFailed => return error.ExpectationFailed,
        else => return error.ReadFailed,
    };

    var out: std.ArrayList(u8) = .empty;
    var chunk: [4096]u8 = undefined;
    while (true) {
        const n = body_reader.readSliceShort(&chunk) catch return error.ReadFailed;
        if (n == 0) break;
        if (out.items.len + n > max_body_bytes) {
            req.head.keep_alive = false;
            return error.PayloadTooLarge;
        }
        try out.appendSlice(arena, chunk[0..n]);
    }
    return out.items;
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
}
