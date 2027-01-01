//! The one owner of a client connection's socket, from the first byte to the close (#1969).
//!
//! Invariant: a connection thread never waits on its client without a limit, and the socket is closed only after the
//! client had a bounded chance to take the whole answer.
//!
//! Once the client is gone, nothing waits for it again. Only `Connection` knows this (`client_gone`): a write that
//! failed or reached its limit says so, and so does `isClientGone()`. It is never taken back, and `poll()`, the only wait
//! on the socket, refuses then. `keep_alive = false` says less: no further request, but the answer may still be on its way.
//!
//! All reads and writes of the socket go through `reader` and `writer`, and only `close()` closes it. A caller says
//! which part of the exchange starts (`beginRequestHead`, `beginRequestBody`, `beginAnswer`) and, after the last
//! answer, calls `finish()`:
//!
//! | Part | Limit | At the limit |
//! | --- | --- | --- |
//! | wait for a request | `head_ms` if new, `keep_alive_idle_ms` if kept alive | read fails, `timeout_kind = .idle` |
//! | request head | `head_ms` in total | read fails, `timeout_kind = .head` |
//! | request body | `body_idle_ms` without a byte, `body_total_ms` in total | read fails, `timeout_kind = .body` |
//! | answer | `write_stall_ms` in which a waiting write makes no progress | the client counts as gone |
//! | finish | `finish_idle_ms` without a byte, `finish_total_ms` and `finish_max_bytes` in total | return |
//!
//! One wait has no limit here, because it is not for the client: the end of a request in the engine
//! (`RequestBridge.waitFinished`, after a cancel, a matched stop sequence, and before the request is freed). The engine
//! holds a pointer to the request until then, so the connection stays open that long too.

const std = @import("std");

const ReaderLimit = @FieldType(std.Io.Reader.Limited, "remaining");

pub const Limits = struct {
    head_ms: u32,
    keep_alive_idle_ms: u32,
    body_idle_ms: u32,
    body_total_ms: u32,
    write_stall_ms: u32,
    finish_idle_ms: u32,
    finish_total_ms: u32,
    finish_max_bytes: usize,
};

/// Tells the server when the connection starts and ends to wait for request bytes, so that a stop can end that wait.
pub const WaitHook = struct {
    ctx: *anyopaque,
    set_waiting_fn: *const fn (ctx: *anyopaque, fd: std.posix.fd_t, waiting: bool) void,
};

pub const Connection = struct {
    const Phase = union(enum) {
        awaiting_first_byte: u32,
        head: i128,
        body: struct { idle_ms: u32, deadline_ns: i128 },
        answer,
    };

    pub const TimeoutKind = enum { none, idle, head, body };

    fd: std.posix.fd_t,
    io: std.Io,
    limits: Limits,
    hook: ?WaitHook,
    phase: Phase = .answer,
    timeout_kind: TimeoutKind = .none,
    /// The client left, or did not take the answer in time. Set only in this file, and never taken back.
    client_gone: bool = false,
    reader: std.Io.Reader,
    writer: std.Io.Writer,

    /// `fd` must be non-blocking. `read_buf` must hold a whole request head.
    pub fn init(fd: std.posix.fd_t, io: std.Io, limits: Limits, hook: ?WaitHook, read_buf: []u8, write_buf: []u8) Connection {
        return .{
            .fd = fd,
            .io = io,
            .limits = limits,
            .hook = hook,
            .reader = .{ .vtable = &.{ .stream = stream }, .buffer = read_buf, .seek = 0, .end = 0 },
            .writer = .{ .vtable = &.{ .drain = drain }, .buffer = write_buf },
        };
    }

    pub fn beginRequestHead(self: *Connection, kept_alive: bool) void {
        self.timeout_kind = .none;
        self.phase = if (self.reader.bufferedLen() > 0)
            .{ .head = self.deadlineNs(self.limits.head_ms) }
        else
            .{ .awaiting_first_byte = if (kept_alive) self.limits.keep_alive_idle_ms else self.limits.head_ms };
        self.setWaiting(true);
    }

    pub fn beginRequestBody(self: *Connection) void {
        self.timeout_kind = .none;
        self.phase = .{ .body = .{ .idle_ms = self.limits.body_idle_ms, .deadline_ns = self.deadlineNs(self.limits.body_total_ms) } };
        self.setWaiting(true);
    }

    /// The request is read, or it gets an error answer. From here a stop leaves the socket open until its own limit.
    pub fn beginAnswer(self: *Connection) void {
        self.phase = .answer;
        self.setWaiting(false);
    }

    /// Call after the last answer. Sends the end of the stream, then reads and discards what the client still sends:
    /// a close with unread bytes makes the kernel reset the connection, and the client then loses the answer.
    /// Does nothing if the client is gone.
    pub fn finish(self: *Connection) void {
        if (self.client_gone) return;
        self.writer.flush() catch return;
        _ = std.c.shutdown(self.fd, std.posix.SHUT.WR);
        const deadline_ns = self.deadlineNs(self.limits.finish_total_ms);
        var left_bytes = self.limits.finish_max_bytes;
        var buf: [16 * 1024]u8 = undefined;
        while (left_bytes > 0) {
            const wait_ms = @min(self.leftMs(deadline_ns), pollMs(self.limits.finish_idle_ms));
            if (wait_ms == 0 or !(self.poll(std.posix.POLL.IN, wait_ms) catch return)) return;
            const rc = std.c.read(self.fd, &buf, @min(buf.len, left_bytes));
            if (rc > 0) {
                left_bytes -= @intCast(rc);
                continue;
            }
            if (rc == 0) return;
            switch (std.posix.errno(rc)) {
                .INTR, .AGAIN => {},
                else => return,
            }
        }
    }

    /// Looks, without a wait, if the client has closed or reset the connection, or has closed its sending half. Bytes that
    /// wait to be read, for example the next request, do not count. For the time between a request and its answer, in
    /// which nothing else touches the socket. Only the thread of the connection may call it.
    pub fn isClientGone(self: *Connection) bool {
        if (!self.client_gone) self.client_gone = self.socketIsClosed();
        return self.client_gone;
    }

    /// Returns true when at least one unread byte is already buffered or readable from the socket
    /// without waiting. Used by body readers to enter the body-read budget share only when waiting
    /// on a slow client.
    pub fn hasImmediateBytes(self: *const Connection) bool {
        if (self.reader.bufferedLen() > 0) return true;
        if (self.client_gone) return false;
        var pfd = [_]std.posix.pollfd{.{ .fd = self.fd, .events = std.posix.POLL.IN, .revents = 0 }};
        return (std.posix.poll(&pfd, 0) catch return false) > 0;
    }

    fn socketIsClosed(self: *const Connection) bool {
        const rdhup: i16 = if (@hasDecl(std.posix.POLL, "RDHUP")) std.posix.POLL.RDHUP else 0;
        var pfd = [_]std.posix.pollfd{.{ .fd = self.fd, .events = std.posix.POLL.IN | rdhup, .revents = 0 }};
        if ((std.posix.poll(&pfd, 0) catch return false) == 0) return false;
        const revents = pfd[0].revents;
        if (revents & (std.posix.POLL.ERR | std.posix.POLL.NVAL | rdhup) != 0) return true;
        if (revents & (std.posix.POLL.IN | std.posix.POLL.HUP) == 0) return false;
        var peek_byte: [1]u8 = undefined;
        const rc = std.c.recv(self.fd, &peek_byte, 1, @as(c_int, std.posix.MSG.PEEK | std.posix.MSG.DONTWAIT));
        if (rc >= 0) return rc == 0;
        return switch (std.posix.errno(rc)) {
            .AGAIN, .INTR => revents & std.posix.POLL.HUP != 0,
            else => true,
        };
    }

    /// The only close of the socket. The caller first removes `fd` from every list that another thread uses.
    pub fn close(self: *Connection) void {
        _ = std.c.close(self.fd);
        self.* = undefined;
    }

    fn setWaiting(self: *Connection, waiting: bool) void {
        if (self.hook) |hook| hook.set_waiting_fn(hook.ctx, self.fd, waiting);
    }

    fn nowNs(self: *const Connection) i128 {
        return std.Io.Clock.awake.now(self.io).nanoseconds;
    }

    fn deadlineNs(self: *const Connection, ms: u32) i128 {
        return self.nowNs() + @as(i128, ms) * std.time.ns_per_ms;
    }

    fn pollMs(ms: u32) i32 {
        return std.math.lossyCast(i32, ms);
    }

    /// Milliseconds until `deadline_ns`, rounded up, and 0 when it has passed.
    fn leftMs(self: *const Connection, deadline_ns: i128) i32 {
        const left_ns = deadline_ns - self.nowNs();
        if (left_ns <= 0) return 0;
        return std.math.lossyCast(i32, @divFloor(left_ns + std.time.ns_per_ms - 1, std.time.ns_per_ms));
    }

    /// The only wait on the socket. False when `timeout_ms` has passed first. A client that is gone is an error and not
    /// a timeout, so that no caller answers it with a 408.
    fn poll(self: *const Connection, events: i16, timeout_ms: i32) error{ PollFailed, ClientGone }!bool {
        if (self.client_gone) return error.ClientGone;
        var pfd = [_]std.posix.pollfd{.{ .fd = self.fd, .events = events, .revents = 0 }};
        return (std.posix.poll(&pfd, timeout_ms) catch return error.PollFailed) > 0;
    }

    fn stream(r: *std.Io.Reader, w: *std.Io.Writer, limit: ReaderLimit) std.Io.Reader.StreamError!usize {
        const self: *Connection = @alignCast(@fieldParentPtr("reader", r));
        const dst = limit.slice(try w.writableSliceGreedy(1));
        if (dst.len == 0) return 0;

        while (true) {
            const wait_ms: i32, const at_limit: TimeoutKind = switch (self.phase) {
                .awaiting_first_byte => |ms| .{ pollMs(ms), .idle },
                .head => |deadline_ns| .{ self.leftMs(deadline_ns), .head },
                .body => |body| .{ @min(pollMs(body.idle_ms), self.leftMs(body.deadline_ns)), .body },
                // `std.http.Server` reads only a head or a body, and the server names both before it starts to read.
                .answer => return error.ReadFailed,
            };
            // At 0 the limit has passed. `poll` would still say yes to a client that never stops sending.
            const is_ready = self.poll(std.posix.POLL.IN, wait_ms) catch return error.ReadFailed;
            if (wait_ms == 0 or !is_ready) {
                self.timeout_kind = at_limit;
                return error.ReadFailed;
            }
            const rc = std.c.read(self.fd, dst.ptr, dst.len);
            if (rc > 0) {
                const n: usize = @intCast(rc);
                w.advance(n);
                if (self.phase == .awaiting_first_byte) self.phase = .{ .head = self.deadlineNs(self.limits.head_ms) };
                return n;
            }
            if (rc == 0) return error.EndOfStream;
            switch (std.posix.errno(rc)) {
                .INTR, .AGAIN => {},
                else => return error.ReadFailed,
            }
        }
    }

    fn drain(w: *std.Io.Writer, data: []const []const u8, splat: usize) std.Io.Writer.Error!usize {
        const self: *Connection = @alignCast(@fieldParentPtr("writer", w));
        var iov: [8]std.posix.iovec_const = undefined;
        var n: usize = 0;
        addPart(&iov, &n, w.buffered());
        for (data[0 .. data.len - 1]) |part| addPart(&iov, &n, part);
        for (0..@min(splat, iov.len)) |_| addPart(&iov, &n, data[data.len - 1]);
        if (n == 0) return 0;
        return w.consume(try self.send(iov[0..n]));
    }

    fn addPart(iov: []std.posix.iovec_const, n: *usize, part: []const u8) void {
        if (part.len == 0 or n.* == iov.len) return;
        iov[n.*] = .{ .base = part.ptr, .len = part.len };
        n.* += 1;
    }

    /// Sends at least one byte, or fails after `write_stall_ms` in which the socket took none. The kernel reports what a
    /// slow client has read only in large steps (up to about 440 KB measured on macOS), so a much shorter limit than the
    /// default would also cut clients that do read.
    fn send(self: *Connection, iov: []const std.posix.iovec_const) error{WriteFailed}!usize {
        if (self.client_gone) return error.WriteFailed;
        errdefer self.client_gone = true;
        const msg: std.posix.msghdr_const = .{
            .name = null,
            .namelen = 0,
            .iov = iov.ptr,
            .iovlen = @intCast(iov.len),
            .control = null,
            .controllen = 0,
            .flags = 0,
        };
        const deadline_ns = self.deadlineNs(self.limits.write_stall_ms);
        var was_writable = false;
        while (true) {
            const rc = std.c.sendmsg(self.fd, &msg, std.posix.MSG.NOSIGNAL | std.posix.MSG.DONTWAIT);
            if (rc > 0) return @intCast(rc);
            switch (std.posix.errno(rc)) {
                .INTR => continue,
                .AGAIN, .NOBUFS, .NOMEM => {},
                else => return error.WriteFailed,
            }
            // `poll` said that the socket takes bytes and it took none: do not spin.
            if (was_writable) self.io.sleep(std.Io.Duration.fromMilliseconds(5), .awake) catch {};
            const wait_ms = self.leftMs(deadline_ns);
            if (wait_ms == 0) return error.WriteFailed;
            // At the limit the loop still tries once more: Linux can take bytes before `poll` says so.
            was_writable = self.poll(std.posix.POLL.OUT, wait_ms) catch return error.WriteFailed;
        }
    }
};
