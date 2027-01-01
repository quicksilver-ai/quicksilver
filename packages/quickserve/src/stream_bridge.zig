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
//! 4. `Action.stop` means a matched stop sequence, a full ring or an invalid event, never a cancel. Only
//!    `EngineHost.cancel` cancels a request: an engine keeps the prefix of a stopped request, but not of a cancelled one.

const std = @import("std");
const pb = @import("plugin_boundary");
const qe = @import("quickengine");
const qst = @import("quickstream");
const diag = @import("diag.zig");
const chat_completions = @import("chat_completions.zig");
const Connection = @import("connection.zig").Connection;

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
    /// Pre-allocated host-owned prompt logprob buffer (sized `prompt_len - 1` when `prompt_logprobs`
    /// is requested; empty otherwise). Engine worker fills it on `.prefilled` with zero heap alloc.
    prompt_logprobs_buf: []LogprobSnapshot = &.{},
    /// The client of the request, if it has one. Only the consumer uses it, which is the thread of that connection.
    client: ?*Connection = null,

    overflowed: std.atomic.Value(bool) = .init(false),
    finished_atomic: std.atomic.Value(bool) = .init(false),
    stop_requested: std.atomic.Value(bool) = .init(false),

    mu: std.Io.Mutex = .init,
    cond: std.Io.Condition = .init,
    has_update: bool = false,
    prefilled_done: bool = false,
    prompt_logprobs_len: usize = 0,
    prompt_tokens: u32 = 0,
    cached_tokens: u32 = 0,
    invalid_event_failed: bool = false,
    invalid_event_verdict: qe.Verdict = .{},
    finish_reason: qe.Reason = .stop,
    finish_verdict: qe.Verdict = .{},
    finish_stats: diag.CapturedStats = .{},
    finish_details: [qe.MAX_FINISH_DETAILS_BYTES]u8 = @splat(0),

    pub fn init(io: std.Io, logprob_ring: ?*SpscLogprobRing(RING_CAPACITY)) RequestBridge {
        return initWithPromptLogprobs(io, logprob_ring, &.{});
    }

    pub fn initWithPromptLogprobs(
        io: std.Io,
        logprob_ring: ?*SpscLogprobRing(RING_CAPACITY),
        prompt_logprobs_buf: []LogprobSnapshot,
    ) RequestBridge {
        return .{
            .io = io,
            .logprob_ring = logprob_ring,
            .want_logprobs = logprob_ring != null,
            .prompt_logprobs_buf = prompt_logprobs_buf,
        };
    }

    pub fn sink(self: *RequestBridge) qe.Sink {
        return .{
            .ctx = @ptrCast(self),
            .event = sinkEventCallback,
        };
    }

    /// Consumer-only: the text is complete. The next tokens are dropped and answered with `.stop`.
    pub fn requestStop(self: *RequestBridge) void {
        self.stop_requested.store(true, .release);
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
                const plps = ev.logprobsSlice();
                if (plps.len > 0 and self.prompt_logprobs_buf.len > 0) {
                    for (plps) |src_lp| {
                        if (self.prompt_logprobs_len >= self.prompt_logprobs_buf.len) {
                            self.invalid_event_failed = true;
                            self.invalid_event_verdict = qe.Verdict.refuse(.failed, "engine emitted more prompt_logprobs than prompt tokens");
                            self.has_update = true;
                            self.cond.signal(self.io);
                            self.mu.unlock(self.io);
                            return .stop;
                        }
                        var snap: LogprobSnapshot = .{
                            .token = src_lp.token,
                            .logprob = src_lp.logprob,
                        };
                        const top_slice = src_lp.topSlice();
                        const n_top = @min(top_slice.len, MAX_TOP_LOGPROBS);
                        snap.top_count = @intCast(n_top);
                        for (0..n_top) |j| {
                            snap.top[j] = .{
                                .token = top_slice[j].token,
                                .logprob = top_slice[j].bias,
                            };
                        }
                        self.prompt_logprobs_buf[self.prompt_logprobs_len] = snap;
                        self.prompt_logprobs_len += 1;
                    }
                }
                if (ev.prompt_tokens > 0 or plps.len == 0) {
                    self.prefilled_done = true;
                }
                self.has_update = true;
                self.cond.signal(self.io);
                self.mu.unlock(self.io);
                return .go;
            },
            .tokens => {
                self.mu.lockUncancelable(self.io);
                const already_failed = self.invalid_event_failed;
                self.mu.unlock(self.io);
                if (already_failed or self.stop_requested.load(.acquire)) return .stop;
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
                return .go;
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
                return .go;
            },
        }
    }

    /// Consumer-only: block until the next token is available or the request has finished
    /// and all queued tokens have been drained. After `.client_disconnected` the caller cancels
    /// the request in the engine (`ActiveGeneration.cancelAndDrain`).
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
                return .{ .finished = self.waitFinished() };
            }

            if (self.client) |client| {
                if (client.isClientGone()) return .client_disconnected;
            }

            var wait_ms: ?i64 = if (self.client != null) CLIENT_DISCONNECT_POLL_MS else null;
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

    pub const PrefillWaitResult = union(enum) {
        ready,
        finished: TerminalState,
        client_disconnected,
    };

    /// Consumer-only: wait until the terminal `.prefilled` event has been delivered (so all
    /// prompt logprobs are populated), or the request finished/client disconnected first.
    pub fn waitPrefilled(self: *RequestBridge) PrefillWaitResult {
        while (true) {
            self.mu.lockUncancelable(self.io);
            if (self.prefilled_done) {
                self.mu.unlock(self.io);
                return .ready;
            }
            if (self.finished_atomic.load(.acquire)) {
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
            if (self.client) |client| {
                self.mu.unlock(self.io);
                if (client.isClientGone()) return .client_disconnected;
                self.mu.lockUncancelable(self.io);
                if (self.prefilled_done) {
                    self.mu.unlock(self.io);
                    return .ready;
                }
                if (self.finished_atomic.load(.acquire)) {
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
                self.cond.waitTimeout(self.io, &self.mu, .{
                    .duration = .{
                        .raw = std.Io.Duration.fromMilliseconds(CLIENT_DISCONNECT_POLL_MS),
                        .clock = .awake,
                    },
                }) catch |err| switch (err) {
                    error.Timeout => {},
                    error.Canceled => {
                        self.mu.unlock(self.io);
                        return .client_disconnected;
                    },
                };
                self.mu.unlock(self.io);
            } else {
                while (!self.prefilled_done and !self.finished_atomic.load(.acquire)) {
                    self.cond.waitUncancelable(self.io, &self.mu);
                }
                self.mu.unlock(self.io);
            }
        }
    }

    /// Consumer-only: slice of captured prompt-token logprobs (`prompt[1..N]`), valid after
    /// `waitPrefilled()` or `waitFinished()` until the bridge is destroyed.
    pub fn promptLogprobs(self: *RequestBridge) []const LogprobSnapshot {
        self.mu.lockUncancelable(self.io);
        defer self.mu.unlock(self.io);
        return self.prompt_logprobs_buf[0..self.prompt_logprobs_len];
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
            .finish_details = self.finish_details,
        };
        self.mu.unlock(self.io);
        return term;
    }
};
