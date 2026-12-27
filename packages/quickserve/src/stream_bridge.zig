//! Non-blocking bridge between `quickengine.Sink.event` (engine worker thread) and
//! an HTTP response writer thread, built on `quickstream.SpscTokenRing`.
//!
//! Threading & lifetime invariants:
//! 1. `Sink.event` runs on the engine's GPU worker thread and MUST NEVER perform socket I/O,
//!    heap allocation, or wait on consumer progress.
//! 2. Generated tokens are pushed into a bounded lock-free `SpscTokenRing`. If a slow client
//!    fills the ring, `Sink.event` records `overflowed = true`, wakes the consumer, and returns
//!    `Action.stop` so only the stalled request terminates without blocking the batch.
//! 3. `Sink.ctx` (`*RequestBridge`) stays alive until `finished` is observed by the consumer
//!    (via `waitFinished()`), guaranteeing zero use-after-free even on mid-stream disconnects.

const std = @import("std");
const pb = @import("plugin_boundary");
const qe = @import("quickengine");
const qst = @import("quickstream");
const diag = @import("diag.zig");
const chat_completions = @import("chat_completions.zig");

pub const RING_CAPACITY: usize = 1024;
pub const MAX_TOP_LOGPROBS: usize = chat_completions.MAX_CHAT_TOP_LOGPROBS;
pub const CLIENT_DISCONNECT_POLL_MS: i64 = 25;

pub const TopLogprobSlot = struct {
    token: u32 = 0,
    logprob: f32 = 0.0,
};

pub const LogprobSnapshot = struct {
    token: u32 = 0,
    logprob: f32 = 0.0,
    top_count: u8 = 0,
    top: [MAX_TOP_LOGPROBS]TopLogprobSlot = @splat(.{}),
};

/// Bounded lock-free SPSC ring for optional per-token logprob snapshots (mirrors `SpscTokenRing`).
pub fn SpscLogprobRing(comptime capacity: usize) type {
    comptime {
        if (capacity == 0 or !std.math.isPowerOfTwo(capacity)) {
            @compileError("SpscLogprobRing capacity must be a non-zero power of two");
        }
    }
    return struct {
        const Self = @This();
        const mask: usize = capacity - 1;

        head: std.atomic.Value(usize) = .init(0),
        tail: std.atomic.Value(usize) = .init(0),
        buf: [capacity]LogprobSnapshot = undefined,

        pub fn tryPush(self: *Self, item: LogprobSnapshot) bool {
            const t = self.tail.load(.monotonic);
            const h = self.head.load(.acquire);
            if ((t -% h) >= capacity) return false;
            self.buf[t & mask] = item;
            self.tail.store(t +% 1, .release);
            return true;
        }

        pub fn tryPop(self: *Self) ?LogprobSnapshot {
            const h = self.head.load(.monotonic);
            const t = self.tail.load(.acquire);
            if (h == t) return null;
            const item = self.buf[h & mask];
            self.head.store(h +% 1, .release);
            return item;
        }
    };
}

pub const PopResult = union(enum) {
    token: struct {
        ev: qst.TokenEvent,
        logprob: ?LogprobSnapshot,
    },
    finished: TerminalState,
    client_disconnected,
};

pub const TerminalState = struct {
    reason: qe.Reason = .stop,
    verdict: qe.Verdict = .{},
    prompt_tokens: u32 = 0,
    cached_tokens: u32 = 0,
    overflowed: bool = false,
    stats: diag.CapturedStats = .{},
    finish_details: [qe.MAX_FINISH_DETAILS_BYTES]u8 = @splat(0),

    pub fn finishDetailsSlice(self: *const TerminalState) ?[]const u8 {
        const s = std.mem.sliceTo(&self.finish_details, 0);
        return if (s.len > 0) s else null;
    }
};

pub const RequestBridge = struct {
    io: std.Io,
    ring: qst.SpscTokenRing(RING_CAPACITY) = .init(),
    logprob_ring: ?*SpscLogprobRing(RING_CAPACITY) = null,
    want_logprobs: bool = false,
    client_fd: ?std.posix.fd_t = null,

    cancel_requested: std.atomic.Value(bool) = .init(false),
    overflowed: std.atomic.Value(bool) = .init(false),
    finished_atomic: std.atomic.Value(bool) = .init(false),

    mu: std.Io.Mutex = .init,
    cond: std.Io.Condition = .init,
    has_update: bool = false,
    prompt_tokens: u32 = 0,
    cached_tokens: u32 = 0,
    invalid_event_failed: bool = false,
    invalid_event_verdict: qe.Verdict = .{},
    finish_reason: qe.Reason = .stop,
    finish_verdict: qe.Verdict = .{},
    finish_stats: diag.CapturedStats = .{},
    finish_details: [qe.MAX_FINISH_DETAILS_BYTES]u8 = @splat(0),

    pub fn init(io: std.Io, logprob_ring: ?*SpscLogprobRing(RING_CAPACITY)) RequestBridge {
        return .{
            .io = io,
            .logprob_ring = logprob_ring,
            .want_logprobs = logprob_ring != null,
        };
    }

    pub fn setClientFd(self: *RequestBridge, fd: ?std.posix.fd_t) void {
        self.client_fd = fd;
    }

    /// Non-blocking check for whether the remote HTTP client has closed or reset its TCP socket.
    /// Buffered pipelined request bytes (`recv(PEEK) > 0`) do NOT count as a disconnect.
    pub fn isClientDisconnected(fd: std.posix.fd_t) bool {
        var events: i16 = std.posix.POLL.IN;
        if (@hasDecl(std.posix.POLL, "RDHUP")) {
            events |= std.posix.POLL.RDHUP;
        }
        var pfd = [_]std.posix.pollfd{.{
            .fd = fd,
            .events = events,
            .revents = 0,
        }};
        const ready = std.posix.poll(&pfd, 0) catch return false;
        if (ready <= 0) return false;
        if ((pfd[0].revents & (std.posix.POLL.ERR | std.posix.POLL.NVAL)) != 0) return true;
        if (@hasDecl(std.posix.POLL, "RDHUP") and (pfd[0].revents & std.posix.POLL.RDHUP) != 0) {
            return true;
        }
        if ((pfd[0].revents & (std.posix.POLL.IN | std.posix.POLL.HUP)) != 0) {
            var peek_byte: [1]u8 = undefined;
            const rc = std.c.recv(fd, &peek_byte, 1, @as(c_int, std.posix.MSG.PEEK | std.posix.MSG.DONTWAIT));
            if (rc == 0) return true;
            if (rc < 0) {
                const e = std.posix.errno(rc);
                if (e != .AGAIN and e != .INTR) return true;
                if ((pfd[0].revents & std.posix.POLL.HUP) != 0) return true;
            }
        }
        return false;
    }

    pub fn sink(self: *RequestBridge) qe.Sink {
        return .{
            .ctx = @ptrCast(self),
            .event = sinkEventCallback,
        };
    }

    /// Signal the engine callback to stop emitting further rounds for this request.
    /// Safe to call from any thread (HTTP writer, shutdown controller).
    pub fn requestCancel(self: *RequestBridge) void {
        self.cancel_requested.store(true, .release);
    }

    fn wakeConsumer(self: *RequestBridge) void {
        self.mu.lockUncancelable(self.io);
        self.has_update = true;
        self.cond.signal(self.io);
        self.mu.unlock(self.io);
    }

    fn sinkEventCallback(ctx: *anyopaque, _: u64, raw_ev: *const qe.Event) callconv(.c) qe.Action {
        const self: *RequestBridge = @ptrCast(@alignCast(ctx));
        return self.onEvent(raw_ev);
    }

    fn failInvalidEvent(self: *RequestBridge) qe.Action {
        // Keep the bridge alive until the engine delivers its valid terminal `.finished` callback
        // (`finished_atomic` is set only there, so ActiveGeneration.deinit never frees the bridge
        // while the engine still holds its Sink.ctx).
        self.mu.lockUncancelable(self.io);
        if (!self.invalid_event_failed) {
            self.invalid_event_failed = true;
            self.invalid_event_verdict = qe.Verdict.refuse(.failed, "engine emitted invalid Event struct");
        }
        self.mu.unlock(self.io);
        return .stop;
    }

    fn onEvent(self: *RequestBridge, raw_ev: *const qe.Event) qe.Action {
        const ev = pb.copyInExact(qe.Event, raw_ev) catch return self.failInvalidEvent();
        if (!ev.validate()) return self.failInvalidEvent();

        switch (ev.kind) {
            .prefilled => {
                self.mu.lockUncancelable(self.io);
                if (self.invalid_event_failed) {
                    self.mu.unlock(self.io);
                    return .stop;
                }
                self.cached_tokens = ev.cached;
                if (ev.prompt_tokens > 0) self.prompt_tokens = ev.prompt_tokens;
                self.has_update = true;
                self.cond.signal(self.io);
                self.mu.unlock(self.io);
                return if (self.cancel_requested.load(.acquire)) .stop else .go;
            },
            .tokens => {
                if (self.cancel_requested.load(.acquire)) {
                    return .stop;
                }
                self.mu.lockUncancelable(self.io);
                const already_failed = self.invalid_event_failed;
                self.mu.unlock(self.io);
                if (already_failed) return .stop;
                const toks = ev.tokensSlice();
                const lps = ev.logprobsSlice();
                for (toks, 0..) |tok_id, i| {
                    var lp_val: f32 = 0.0;
                    if (self.logprob_ring) |lpr| {
                        var snap: LogprobSnapshot = .{ .token = tok_id };
                        if (i < lps.len) {
                            lp_val = lps[i].logprob;
                            snap.logprob = lps[i].logprob;
                            const top_slice = lps[i].topSlice();
                            const n_top = @min(top_slice.len, MAX_TOP_LOGPROBS);
                            snap.top_count = @intCast(n_top);
                            for (0..n_top) |j| {
                                snap.top[j] = .{
                                    .token = top_slice[j].token,
                                    .logprob = top_slice[j].bias,
                                };
                            }
                        }
                        if (!lpr.tryPush(snap)) {
                            self.overflowed.store(true, .release);
                            self.wakeConsumer();
                            return .stop;
                        }
                    } else if (i < lps.len) {
                        lp_val = lps[i].logprob;
                    }

                    const pushed = self.ring.tryPush(.{
                        .token_id = tok_id,
                        .logprob = lp_val,
                        .finish_reason = .none,
                        .timestamp_ns = 0,
                    });
                    if (!pushed) {
                        self.overflowed.store(true, .release);
                        self.wakeConsumer();
                        return .stop;
                    }
                }
                if (toks.len > 0) {
                    self.wakeConsumer();
                }
                return if (self.cancel_requested.load(.acquire)) .stop else .go;
            },
            .finished => {
                self.mu.lockUncancelable(self.io);
                if (self.invalid_event_failed) {
                    self.finish_reason = .failed;
                    self.finish_verdict = self.invalid_event_verdict;
                    self.finish_stats = .{};
                } else {
                    if (ev.prompt_tokens > 0) self.prompt_tokens = ev.prompt_tokens;
                    if (ev.cached > 0 and self.cached_tokens == 0) self.cached_tokens = ev.cached;
                    self.finish_reason = ev.reason;
                    self.finish_verdict = ev.verdict;
                    self.finish_stats = if (ev.hasStats()) diag.CapturedStats.capture(ev.stats) else .{};
                    self.finish_details = ev.finish_details;
                }
                self.finished_atomic.store(true, .release);
                self.has_update = true;
                self.cond.broadcast(self.io);
                self.mu.unlock(self.io);
                return .go;
            },
            .audio => {
                self.mu.lockUncancelable(self.io);
                const already_failed = self.invalid_event_failed;
                self.mu.unlock(self.io);
                if (already_failed) return .stop;
                return if (self.cancel_requested.load(.acquire)) .stop else .go;
            },
        }
    }

    /// Consumer-only: block until the next token is available or the request has finished
    /// and all queued tokens have been drained.
    pub fn next(self: *RequestBridge) PopResult {
        return self.nextUntil(null).?;
    }

    /// Like `next`, but returns null when nothing has arrived by `deadline_ns` (`awake` clock).
    pub fn nextUntil(self: *RequestBridge, deadline_ns: ?i128) ?PopResult {
        while (true) {
            if (self.ring.tryPop()) |ev| {
                const lp = if (self.logprob_ring) |lpr| lpr.tryPop() else null;
                return .{ .token = .{ .ev = ev, .logprob = lp } };
            }

            if (self.finished_atomic.load(.acquire)) {
                // Re-check ring once after observing `finished` with acquire ordering so no
                // token pushed before `finished` can be missed.
                if (self.ring.tryPop()) |ev| {
                    const lp = if (self.logprob_ring) |lpr| lpr.tryPop() else null;
                    return .{ .token = .{ .ev = ev, .logprob = lp } };
                }
                self.mu.lockUncancelable(self.io);
                const term: TerminalState = .{
                    .reason = self.finish_reason,
                    .verdict = self.finish_verdict,
                    .prompt_tokens = self.prompt_tokens,
                    .cached_tokens = self.cached_tokens,
                    .overflowed = self.overflowed.load(.acquire),
                    .stats = self.finish_stats,
                    .finish_details = self.finish_details,
                };
                self.mu.unlock(self.io);
                return .{ .finished = term };
            }

            if (self.client_fd) |fd| {
                if (isClientDisconnected(fd)) {
                    self.requestCancel();
                    return .client_disconnected;
                }
            }

            var wait_ms: ?i64 = if (self.client_fd != null) CLIENT_DISCONNECT_POLL_MS else null;
            if (deadline_ns) |deadline| {
                const left_ns = deadline - std.Io.Clock.awake.now(self.io).nanoseconds;
                if (left_ns <= 0) return null;
                const left_ms: i64 = @intCast(@divFloor(left_ns, std.time.ns_per_ms) + 1);
                wait_ms = @min(wait_ms orelse left_ms, left_ms);
            }

            self.mu.lockUncancelable(self.io);
            if (wait_ms) |ms| {
                while (!self.has_update and !self.finished_atomic.load(.acquire) and self.ring.isEmpty()) {
                    self.cond.waitTimeout(self.io, &self.mu, .{
                        .duration = .{
                            .raw = std.Io.Duration.fromMilliseconds(ms),
                            .clock = .awake,
                        },
                    }) catch |err| switch (err) {
                        error.Timeout => break,
                        error.Canceled => {
                            self.mu.unlock(self.io);
                            self.requestCancel();
                            return .client_disconnected;
                        },
                    };
                }
            } else {
                while (!self.has_update and !self.finished_atomic.load(.acquire) and self.ring.isEmpty()) {
                    self.cond.waitUncancelable(self.io, &self.mu);
                }
            }
            self.has_update = false;
            self.mu.unlock(self.io);
        }
    }

    /// Block until the engine has delivered `finished` so `*RequestBridge` (`Sink.ctx`)
    /// can be safely destroyed.
    pub fn waitFinished(self: *RequestBridge) TerminalState {
        self.mu.lockUncancelable(self.io);
        while (!self.finished_atomic.load(.acquire)) {
            self.cond.waitUncancelable(self.io, &self.mu);
        }
        const term: TerminalState = .{
            .reason = self.finish_reason,
            .verdict = self.finish_verdict,
            .prompt_tokens = self.prompt_tokens,
            .cached_tokens = self.cached_tokens,
            .overflowed = self.overflowed.load(.acquire),
            .stats = self.finish_stats,
        };
        self.mu.unlock(self.io);
        return term;
    }
};
