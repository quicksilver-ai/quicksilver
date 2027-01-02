//! Headless CPU unit and loopback HTTP integration tests for `quickserve` (QS-1).
//! Zero GPU calls, zero model weights, zero external network access.

const std = @import("std");
const builtin = @import("builtin");
const qe = @import("quickengine");
const qst = @import("quickstream");
const qd = @import("quickdevice");
const qs = @import("quickserve");

const Allocator = std.mem.Allocator;

// ── Deterministic Fake `quickengine.Engine` (Threading.own_thread) ──────────

const FakeEngineMode = enum {
    normal,
    split_utf8,
    stop_seq,
    busy,
    hold_until_cancel,
    /// Waits for `fakeCancel` BEFORE emitting `prefilled` or any token, modeling a long GPU prefill.
    hold_prefill_until_cancel,
    /// Waits for `releasePrefill` before `prefilled`. Goes on alone after `WAIT_TIMEOUT_MS`, so that a test that never
    /// releases fails and does not hang.
    hold_prefill_until_release,
    /// When `max_tokens > 4`, emits token 0 then waits for `releaseDisconnect()` and steps
    /// 1 token per reader decode until socket disconnect triggers `fakeCancel`. When
    /// `max_tokens <= 4` (used by full-completion workers in mixed concurrent tests), emits
    /// the normal 4-token sequence and completes cleanly.
    disconnect_stream,
    fail_midstream,
    cancel_finish,
    overflow_burst,
};

const FakeJob = struct {
    id: u64,
    mode: FakeEngineMode,
    prompt_len: u32,
    max_tokens: u32,
    logprobs: u8,
    sink: qe.Sink,
    cancelled: bool = false,
};

const FakeEngineState = struct {
    /// Generous deadline for every condition wait in tests: never decides a passing
    /// result, only turns a broken cancel or lost wake into a loud failure naming the wait (#1413).
    const WAIT_TIMEOUT_MS: i64 = 15_000;
    /// Hard upper bound on lockstep tokens emitted during a client-disconnect test (#1413).
    const MAX_DISCONNECT_LOCKSTEP_TOKENS: u32 = 4096;

    const OrderState = struct {
        active_mode: FakeEngineMode = .normal,
        opened_initial_mode: FakeEngineMode = .normal,
        opened: bool = false,
        wait_timeout_label: ?[]const u8 = null,
        timeout_reported: bool = false,
        hold_reader: bool = false,
        reader_parked: bool = false,
        burst_done: bool = false,
        lockstep_active: bool = false,
        reader_tokens_decoded: u64 = 0,
        disconnect_releases: u32 = 0,
        disconnect_consumed: u32 = 0,
        set_mode_waiters: u32 = 0,
        prefill_released: bool = false,
    };

    gpa: Allocator,
    io: std.Io,
    caps: qe.Caps = .{
        .penalties = true,
        .logit_bias = true,
        .logprobs = true,
        .owns_tokenizer = true,
        .batches = true,
    },
    context_window: u32 = 128,
    vocab_size: u32 = 256,
    /// Initial mode copied into `order.active_mode` by `fakeOpen`. Never mutate after open;
    /// always use `setMode(...)` (#1413).
    initial_mode: FakeEngineMode = .normal,
    model_name: []const u8 = "fake-llm",
    /// Sent with every `prefilled` event.
    prompt_logprobs: []const qe.Logprob = &.{},

    // Stress-test-only delay hooks (0 = disabled, used by #1413 slow-engine / slow-reader tests).
    prefill_delay_ns: u64 = 0,
    burst_write_delay_ns: u64 = 0,
    reader_delay_ns: u64 = 0,
    reader_delay_calls: std.atomic.Value(u32) = .init(0),
    status_calls: std.atomic.Value(u32) = .init(0),
    status_running_override: std.atomic.Value(u32) = .init(std.math.maxInt(u32)),
    status_waiting_override: std.atomic.Value(u32) = .init(std.math.maxInt(u32)),

    // Last observed request sampling parameters (for assertion in tests).
    last_temp: f32 = -1,
    last_top_p: f32 = -1,
    last_top_k: u32 = 0,
    last_min_p: f32 = -1,
    last_seed: u64 = 0,
    last_seeded: bool = false,
    last_repeat_penalty: f32 = 0,
    last_freq_penalty: f32 = 0,
    last_pres_penalty: f32 = 0,
    last_bias_count: usize = 0,
    last_eos_count: usize = 0,
    last_max_tokens: u32 = 0,
    last_logprobs: u8 = 0,
    last_cache_keep: bool = true,
    last_cache_cold: bool = false,
    last_prompt_tokens: ?[]u32 = null,
    forced_cached_tokens: u32 = 0,
    submit_count: std.atomic.Value(u32) = .init(0),
    pre_submit_ctx: ?*anyopaque = null,
    pre_submit_fn: ?*const fn (ctx: *anyopaque) void = null,
    on_submit_ctx: ?*anyopaque = null,
    on_submit_fn: ?*const fn (ctx: *anyopaque, submit_idx: u32, prompt_len: u32, max_tokens: u32) ?qe.Verdict = null,
    last_render_json: ?[]u8 = null,
    last_render_has_tools: ?bool = null,
    cancel_count: std.atomic.Value(u32) = .init(0),
    running_cancel_observed: std.atomic.Value(u32) = .init(0),
    stops_observed: std.atomic.Value(u32) = .init(0),
    finished_count: std.atomic.Value(u32) = .init(0),

    mu: std.Io.Mutex = .init,
    cond: std.Io.Condition = .init,
    order: OrderState = .{},
    closing: bool = false,
    running_job_id: ?u64 = null,
    running_cancelled: bool = false,
    jobs: std.ArrayList(FakeJob) = .empty,
    worker: ?std.Thread = null,

    // Token table:
    //   0..127 -> single ASCII byte
    //   200 -> "Hello"
    //   201 -> ", "
    //   202 -> "world"
    //   203 -> "!"
    //   204 -> first 2 bytes of 4-byte UTF-8 emoji U+1F600 (0xF0, 0x9F)
    //   205 -> last 2 bytes of 4-byte UTF-8 emoji U+1F600 (0x98, 0x80)
    //   206 -> "END"
    //   207 -> "TAIL"
    const emoji_hi = [_]u8{ 0xF0, 0x9F };
    const emoji_lo = [_]u8{ 0x98, 0x80 };
    const ascii_table: [128][1]u8 = blk: {
        var t: [128][1]u8 = undefined;
        for (0..128) |i| t[i] = .{@intCast(i)};
        break :blk t;
    };

    fn tokenBytesLookup(tok: u32) []const u8 {
        if (tok < 128) return &ascii_table[tok];
        return switch (tok) {
            200 => "Hello",
            201 => ", ",
            202 => "world",
            203 => "!",
            204 => &emoji_hi,
            205 => &emoji_lo,
            206 => "END",
            207 => "TAIL",
            else => "?",
        };
    }

    fn makeDeadline(self: *const FakeEngineState) std.Io.Clock.Timestamp {
        return std.Io.Clock.Timestamp.fromNow(self.io, .{
            .raw = std.Io.Duration.fromMilliseconds(WAIT_TIMEOUT_MS),
            .clock = .awake,
        });
    }

    fn recordWaitTimeoutLocked(self: *FakeEngineState, label: []const u8) void {
        if (self.order.wait_timeout_label == null) {
            self.order.wait_timeout_label = label;
        }
        std.debug.print("FakeEngineState WAIT TIMEOUT: {s}\n", .{label});
        // Always release any parked reader so the failing test exits loudly instead of deadlocking.
        self.order.hold_reader = false;
        self.order.burst_done = true;
        self.order.lockstep_active = false;
        self.cond.broadcast(self.io);
    }

    fn waitCondLocked(self: *FakeEngineState, deadline: std.Io.Clock.Timestamp, label: []const u8) bool {
        self.cond.waitTimeout(self.io, &self.mu, .{ .deadline = deadline }) catch |err| switch (err) {
            error.Timeout, error.Canceled => {
                self.recordWaitTimeoutLocked(label);
                return false;
            },
        };
        return true;
    }

    fn setMode(self: *FakeEngineState, next: FakeEngineMode) !void {
        self.mu.lockUncancelable(self.io);
        defer self.mu.unlock(self.io);
        self.order.set_mode_waiters += 1;
        defer self.order.set_mode_waiters -= 1;
        self.cond.broadcast(self.io);
        const deadline = self.makeDeadline();
        while ((self.running_job_id != null or self.jobs.items.len > 0) and !self.closing) {
            if (!self.waitCondLocked(deadline, "setMode: wait for worker idle")) {
                return error.FakeEngineWaitTimeout;
            }
        }
        self.order.active_mode = next;
        self.cond.broadcast(self.io);
    }

    fn currentMode(self: *FakeEngineState) FakeEngineMode {
        self.mu.lockUncancelable(self.io);
        defer self.mu.unlock(self.io);
        return self.order.active_mode;
    }

    /// Waits until the worker runs a request. One that is only in the queue ends in another way when it is cancelled.
    fn waitRunning(self: *FakeEngineState) !void {
        self.mu.lockUncancelable(self.io);
        defer self.mu.unlock(self.io);
        const deadline = self.makeDeadline();
        while (self.running_job_id == null) {
            if (!self.waitCondLocked(deadline, "waitRunning: wait for the worker")) return error.FakeEngineWaitTimeout;
        }
    }

    fn waitFinishedCount(self: *FakeEngineState, target: u32) !void {
        self.mu.lockUncancelable(self.io);
        defer self.mu.unlock(self.io);
        const deadline = self.makeDeadline();
        while (self.finished_count.load(.acquire) < target and !self.closing) {
            if (!self.waitCondLocked(deadline, "waitFinishedCount: wait for finished")) {
                return error.FakeEngineWaitTimeout;
            }
        }
        if (self.order.wait_timeout_label != null) {
            return error.FakeEngineWaitTimeout;
        }
    }

    fn releaseDisconnect(self: *FakeEngineState) void {
        self.mu.lockUncancelable(self.io);
        self.order.disconnect_releases += 1;
        self.cond.broadcast(self.io);
        self.mu.unlock(self.io);
    }

    fn releasePrefill(self: *FakeEngineState) void {
        self.mu.lockUncancelable(self.io);
        defer self.mu.unlock(self.io);
        self.order.prefill_released = true;
        self.cond.broadcast(self.io);
    }

    fn expectNoWaitTimeout(self: *FakeEngineState) !void {
        self.mu.lockUncancelable(self.io);
        const lbl = self.order.wait_timeout_label;
        if (lbl != null) self.order.timeout_reported = true;
        self.mu.unlock(self.io);
        if (lbl) |name| {
            std.debug.print("FakeEngineState failed due to wait timeout: {s}\n", .{name});
            return error.FakeEngineWaitTimeout;
        }
    }

    fn onReaderTokenBytes(self: *FakeEngineState) void {
        if (self.reader_delay_ns > 0) {
            const call_idx = self.reader_delay_calls.fetchAdd(1, .acq_rel);
            if (call_idx == 0 or (call_idx % 256 == 0)) {
                self.io.sleep(std.Io.Duration.fromNanoseconds(@intCast(self.reader_delay_ns)), .awake) catch {};
            }
        }
        self.mu.lockUncancelable(self.io);
        defer self.mu.unlock(self.io);
        if (self.order.hold_reader and !self.order.burst_done and !self.closing) {
            self.order.reader_parked = true;
            self.cond.broadcast(self.io);
            const deadline = self.makeDeadline();
            while (self.order.hold_reader and !self.order.burst_done and !self.closing) {
                if (!self.waitCondLocked(deadline, "overflow_burst: reader wait for burst_done")) break;
            }
        }
        if (self.order.lockstep_active) {
            self.order.reader_tokens_decoded += 1;
            self.cond.broadcast(self.io);
        }
    }

    fn workerMain(self: *FakeEngineState) void {
        while (true) {
            self.mu.lockUncancelable(self.io);
            while (self.jobs.items.len == 0 and !self.closing) {
                self.cond.waitUncancelable(self.io, &self.mu);
            }
            if (self.jobs.items.len == 0 and self.closing) {
                self.mu.unlock(self.io);
                return;
            }
            const job = self.jobs.orderedRemove(0);
            self.running_job_id = job.id;
            self.running_cancelled = job.cancelled;
            self.cond.broadcast(self.io);
            self.mu.unlock(self.io);

            self.runJob(job);

            self.mu.lockUncancelable(self.io);
            self.running_job_id = null;
            self.running_cancelled = false;
            self.cond.broadcast(self.io);
            self.mu.unlock(self.io);
        }
    }

    fn isJobCancelledLocked(self: *const FakeEngineState, id: u64) bool {
        if (self.closing) return true;
        if (self.running_job_id == id and self.running_cancelled) return true;
        for (self.jobs.items) |j| {
            if (j.id == id and j.cancelled) return true;
        }
        return false;
    }

    fn isJobCancelled(self: *FakeEngineState, id: u64) bool {
        self.mu.lockUncancelable(self.io);
        defer self.mu.unlock(self.io);
        return self.isJobCancelledLocked(id);
    }

    fn deliverFinished(self: *FakeEngineState, job: FakeJob, fin: *const qe.Event) void {
        // Increment BEFORE delivering `.finished` so `RequestBridge.finished_atomic`'s
        // release/acquire synchronization establishes a happens-before edge to callers
        // that drain via `waitFinished()` / `srv_thread.join()` (#1305).
        _ = self.finished_count.fetchAdd(1, .acq_rel);
        _ = job.sink.event(job.sink.ctx, job.id, fin);
        self.mu.lockUncancelable(self.io);
        self.cond.broadcast(self.io);
        self.mu.unlock(self.io);
    }

    fn runJob(self: *FakeEngineState, job: FakeJob) void {
        if (job.cancelled) {
            const fin: qe.Event = .{
                .kind = .finished,
                .reason = .cancelled,
                .prompt_tokens = job.prompt_len,
            };
            self.deliverFinished(job, &fin);
            return;
        }

        if (job.mode == .hold_prefill_until_cancel) {
            var wait_ok = true;
            {
                self.mu.lockUncancelable(self.io);
                defer self.mu.unlock(self.io);
                const deadline = self.makeDeadline();
                while (!self.isJobCancelledLocked(job.id)) {
                    if (!self.waitCondLocked(deadline, "hold_prefill_until_cancel: wait for cancel")) {
                        wait_ok = false;
                        break;
                    }
                }
            }
            if (!wait_ok) {
                const fail_fin: qe.Event = .{
                    .kind = .finished,
                    .reason = .failed,
                    .verdict = qe.Verdict.refuse(.failed, "hold_prefill_until_cancel: wait for cancel"),
                    .prompt_tokens = job.prompt_len,
                };
                self.deliverFinished(job, &fail_fin);
                return;
            }
            _ = self.running_cancel_observed.fetchAdd(1, .acq_rel);
            const fin: qe.Event = .{
                .kind = .finished,
                .reason = .cancelled,
                .prompt_tokens = job.prompt_len,
            };
            self.deliverFinished(job, &fin);
            return;
        }

        if (self.prefill_delay_ns > 0) {
            self.io.sleep(std.Io.Duration.fromNanoseconds(@intCast(self.prefill_delay_ns)), .awake) catch {};
        }

        if (job.mode == .hold_prefill_until_release) {
            self.mu.lockUncancelable(self.io);
            defer self.mu.unlock(self.io);
            const deadline = self.makeDeadline();
            while (!self.order.prefill_released and !self.isJobCancelledLocked(job.id)) {
                self.cond.waitTimeout(self.io, &self.mu, .{ .deadline = deadline }) catch break;
            }
        }

        var pre: qe.Event = .{
            .kind = .prefilled,
            .prompt_tokens = job.prompt_len,
            .cached = self.forced_cached_tokens,
        };
        pre.setLogprobs(self.prompt_logprobs);
        if (job.sink.event(job.sink.ctx, job.id, &pre) == .stop) {
            const fin: qe.Event = .{
                .kind = .finished,
                .reason = .stop,
                .prompt_tokens = job.prompt_len,
            };
            self.deliverFinished(job, &fin);
            return;
        }

        if (job.mode == .fail_midstream) {
            const fin: qe.Event = .{
                .kind = .finished,
                .reason = .failed,
                .verdict = qe.Verdict.refuse(.failed, "simulated engine fault"),
                .prompt_tokens = job.prompt_len,
            };
            self.deliverFinished(job, &fin);
            return;
        }

        if (job.mode == .overflow_burst) {
            self.mu.lockUncancelable(self.io);
            self.order.hold_reader = true;
            self.order.reader_parked = false;
            self.order.burst_done = false;
            self.mu.unlock(self.io);
            defer {
                self.mu.lockUncancelable(self.io);
                self.order.hold_reader = false;
                self.order.burst_done = true;
                self.cond.broadcast(self.io);
                self.mu.unlock(self.io);
            }

            // 1. Emit 1 trigger token so the HTTP reader enters `onReaderTokenBytes` and parks.
            var trig_ev: qe.Event = .{ .kind = .tokens };
            trig_ev.setTokens(&.{200});
            if (job.sink.event(job.sink.ctx, job.id, &trig_ev) != .stop) {
                var parked_ok = true;
                {
                    self.mu.lockUncancelable(self.io);
                    defer self.mu.unlock(self.io);
                    const deadline = self.makeDeadline();
                    while (!self.order.reader_parked and !self.closing and !self.isJobCancelledLocked(job.id)) {
                        if (!self.waitCondLocked(deadline, "overflow_burst: wait for reader_parked")) {
                            parked_ok = false;
                            break;
                        }
                    }
                }
                if (!parked_ok) {
                    const fail_fin: qe.Event = .{
                        .kind = .finished,
                        .reason = .failed,
                        .verdict = qe.Verdict.refuse(.failed, "overflow_burst: wait for reader_parked"),
                        .prompt_tokens = job.prompt_len,
                    };
                    self.deliverFinished(job, &fail_fin);
                    return;
                }

                // 2. While the reader is parked inside `onReaderTokenBytes`, push `RING_CAPACITY + 1`
                //    tokens so `SpscTokenRing` overflows by construction regardless of engine speed.
                var burst: [qs.stream_bridge.RING_CAPACITY + 1]u32 = @splat(200);
                var off: usize = 0;
                while (off < burst.len) {
                    const n = @min(@as(usize, 64), burst.len - off);
                    var ev: qe.Event = .{ .kind = .tokens };
                    ev.setTokens(burst[off .. off + n]);
                    if (job.sink.event(job.sink.ctx, job.id, &ev) == .stop) break;
                    off += n;
                    if (self.burst_write_delay_ns > 0 and off < burst.len) {
                        self.io.sleep(std.Io.Duration.fromNanoseconds(@intCast(self.burst_write_delay_ns)), .awake) catch {};
                    }
                }
            }

            // 3. Unpark reader after the burst has overflowed the ring, then deliver `.finished`.
            self.mu.lockUncancelable(self.io);
            self.order.hold_reader = false;
            self.order.burst_done = true;
            self.cond.broadcast(self.io);
            self.mu.unlock(self.io);

            const fin: qe.Event = .{
                .kind = .finished,
                .reason = .stop,
                .prompt_tokens = job.prompt_len,
            };
            self.deliverFinished(job, &fin);
            return;
        }

        if (job.mode == .hold_until_cancel) {
            var ev: qe.Event = .{ .kind = .tokens };
            ev.setTokens(&.{200});
            if (job.sink.event(job.sink.ctx, job.id, &ev) == .stop) {
                _ = self.running_cancel_observed.fetchAdd(1, .acq_rel);
                const fin: qe.Event = .{
                    .kind = .finished,
                    .reason = .stop,
                    .prompt_tokens = job.prompt_len,
                };
                self.deliverFinished(job, &fin);
                return;
            }
            var wait_ok = true;
            {
                self.mu.lockUncancelable(self.io);
                defer self.mu.unlock(self.io);
                const deadline = self.makeDeadline();
                while (!self.isJobCancelledLocked(job.id)) {
                    if (!self.waitCondLocked(deadline, "hold_until_cancel: wait for cancel")) {
                        wait_ok = false;
                        break;
                    }
                }
            }
            if (!wait_ok) {
                const fail_fin: qe.Event = .{
                    .kind = .finished,
                    .reason = .failed,
                    .verdict = qe.Verdict.refuse(.failed, "hold_until_cancel: wait for cancel"),
                    .prompt_tokens = job.prompt_len,
                };
                self.deliverFinished(job, &fail_fin);
                return;
            }
            _ = self.running_cancel_observed.fetchAdd(1, .acq_rel);
            const fin: qe.Event = .{
                .kind = .finished,
                .reason = .cancelled,
                .prompt_tokens = job.prompt_len,
            };
            self.deliverFinished(job, &fin);
            return;
        }

        if (job.mode == .disconnect_stream and job.max_tokens > 4) {
            self.mu.lockUncancelable(self.io);
            self.order.lockstep_active = true;
            self.mu.unlock(self.io);
            defer {
                self.mu.lockUncancelable(self.io);
                self.order.lockstep_active = false;
                self.cond.broadcast(self.io);
                self.mu.unlock(self.io);
            }

            // 1. Emit initial token so the client observes HTTP 200 + first SSE chunk.
            var first_ev: qe.Event = .{ .kind = .tokens };
            first_ev.setTokens(&.{200});
            if (job.sink.event(job.sink.ctx, job.id, &first_ev) == .stop) {
                _ = self.running_cancel_observed.fetchAdd(1, .acq_rel);
                const fin: qe.Event = .{
                    .kind = .finished,
                    .reason = .stop,
                    .prompt_tokens = job.prompt_len,
                };
                self.deliverFinished(job, &fin);
                return;
            }

            // 2. Wait for the test client to close its socket and call `releaseDisconnect()`,
            //    or for an early cancel / close.
            var release_ok = true;
            var cancelled_early = false;
            {
                self.mu.lockUncancelable(self.io);
                defer self.mu.unlock(self.io);
                const deadline = self.makeDeadline();
                while (self.order.disconnect_releases == self.order.disconnect_consumed and !self.isJobCancelledLocked(job.id)) {
                    if (!self.waitCondLocked(deadline, "disconnect_stream: wait for releaseDisconnect")) {
                        release_ok = false;
                        break;
                    }
                }
                if (release_ok) {
                    if (self.isJobCancelledLocked(job.id)) {
                        cancelled_early = true;
                    } else {
                        self.order.disconnect_consumed += 1;
                    }
                }
            }
            if (!release_ok) {
                const fail_fin: qe.Event = .{
                    .kind = .finished,
                    .reason = .failed,
                    .verdict = qe.Verdict.refuse(.failed, "disconnect_stream: wait for releaseDisconnect"),
                    .prompt_tokens = job.prompt_len,
                };
                self.deliverFinished(job, &fail_fin);
                return;
            }
            if (cancelled_early) {
                _ = self.running_cancel_observed.fetchAdd(1, .acq_rel);
                const fin: qe.Event = .{
                    .kind = .finished,
                    .reason = .cancelled,
                    .prompt_tokens = job.prompt_len,
                };
                self.deliverFinished(job, &fin);
                return;
            }

            // 3. Emit tokens in 1-token lockstep with `onReaderTokenBytes` until the server's
            //    socket write hits EPIPE/ECONNRESET and invokes `fakeCancel`.
            const cycle = [_]u32{ 200, 201, 202, 203 };
            var step: u32 = 0;
            while (step < MAX_DISCONNECT_LOCKSTEP_TOKENS) : (step += 1) {
                self.mu.lockUncancelable(self.io);
                if (self.isJobCancelledLocked(job.id)) {
                    self.mu.unlock(self.io);
                    _ = self.running_cancel_observed.fetchAdd(1, .acq_rel);
                    const fin: qe.Event = .{
                        .kind = .finished,
                        .reason = .cancelled,
                        .prompt_tokens = job.prompt_len,
                    };
                    self.deliverFinished(job, &fin);
                    return;
                }
                const prev_decoded = self.order.reader_tokens_decoded;
                self.mu.unlock(self.io);

                var ev: qe.Event = .{ .kind = .tokens };
                ev.setTokens(&.{cycle[step % cycle.len]});
                if (job.sink.event(job.sink.ctx, job.id, &ev) == .stop) {
                    _ = self.running_cancel_observed.fetchAdd(1, .acq_rel);
                    const fin: qe.Event = .{
                        .kind = .finished,
                        .reason = .stop,
                        .prompt_tokens = job.prompt_len,
                    };
                    self.deliverFinished(job, &fin);
                    return;
                }

                self.mu.lockUncancelable(self.io);
                const deadline = self.makeDeadline();
                var step_ok = true;
                while (self.order.reader_tokens_decoded == prev_decoded and !self.isJobCancelledLocked(job.id)) {
                    if (!self.waitCondLocked(deadline, "disconnect_stream: lockstep wait for reader or cancel")) {
                        step_ok = false;
                        break;
                    }
                }
                self.mu.unlock(self.io);
                if (!step_ok) {
                    const fail_fin: qe.Event = .{
                        .kind = .finished,
                        .reason = .failed,
                        .verdict = qe.Verdict.refuse(.failed, "disconnect_stream: lockstep wait for reader or cancel"),
                        .prompt_tokens = job.prompt_len,
                    };
                    self.deliverFinished(job, &fail_fin);
                    return;
                }
            }

            self.mu.lockUncancelable(self.io);
            self.recordWaitTimeoutLocked("disconnect_stream: exceeded MAX_DISCONNECT_LOCKSTEP_TOKENS");
            self.mu.unlock(self.io);
            const fail_fin: qe.Event = .{
                .kind = .finished,
                .reason = .failed,
                .verdict = qe.Verdict.refuse(.failed, "disconnect_stream: exceeded MAX_DISCONNECT_LOCKSTEP_TOKENS"),
                .prompt_tokens = job.prompt_len,
            };
            self.deliverFinished(job, &fail_fin);
            return;
        }

        const seq: []const u32 = switch (job.mode) {
            .normal, .disconnect_stream => &.{ 200, 201, 202, 203 },
            .split_utf8 => &.{ 200, 204, 205, 203 },
            .stop_seq => &.{ 200, 201, 206 },
            else => &.{ 200, 203 },
        };

        var emitted: u32 = 0;
        var reason: qe.Reason = .stop;
        var stopped_early = false;
        for (seq) |tok| {
            if (emitted >= job.max_tokens) {
                reason = .length;
                stopped_early = true;
                break;
            }
            if (self.isJobCancelled(job.id)) {
                _ = self.running_cancel_observed.fetchAdd(1, .acq_rel);
                reason = .cancelled;
                stopped_early = true;
                break;
            }
            var ev: qe.Event = .{ .kind = .tokens };
            ev.setTokens(&.{tok});
            if (job.logprobs > 0) {
                var lp: qe.Logprob = .{ .token = tok, .logprob = -0.25 };
                lp.setTop(&.{.{ .token = tok, .bias = -0.25 }});
                ev.setLogprobs(&.{lp});
            }
            emitted += 1;
            if (job.sink.event(job.sink.ctx, job.id, &ev) == .stop) {
                _ = self.running_cancel_observed.fetchAdd(1, .acq_rel);
                reason = .stop;
                stopped_early = true;
                break;
            }
        }
        if (job.mode == .stop_seq and !stopped_early) {
            // Generate on until the reader has matched "END" and the sink answers `.stop`. The tokens fit into the ring,
            // so a full ring cannot be the reason for that answer.
            reason = .length;
            for (0..qs.stream_bridge.RING_CAPACITY - seq.len) |_| {
                if (self.isJobCancelled(job.id)) {
                    reason = .cancelled;
                    break;
                }
                var ev: qe.Event = .{ .kind = .tokens };
                ev.setTokens(&.{207});
                if (job.sink.event(job.sink.ctx, job.id, &ev) == .stop) {
                    _ = self.stops_observed.fetchAdd(1, .acq_rel);
                    reason = .stop;
                    break;
                }
                self.io.sleep(std.Io.Duration.fromMilliseconds(5), .awake) catch {};
            }
        }
        if (emitted >= job.max_tokens and emitted < seq.len) {
            reason = .length;
        }
        if (job.mode == .cancel_finish) {
            reason = .cancelled;
        }

        const fin: qe.Event = .{
            .kind = .finished,
            .reason = reason,
            .prompt_tokens = job.prompt_len,
        };
        self.deliverFinished(job, &fin);
    }
};

// Thread-local/global pointer for fake engine open hook in single-test invocations.
var g_fake_state: ?*FakeEngineState = null;

fn fakeProbe(_: qe.Str, _: qe.Str, _: *qe.Verdict) callconv(.c) bool {
    return true;
}

fn fakeLoadBytes(_: *const qe.Open, bytes: *u64) callconv(.c) qe.Verdict {
    bytes.* = 1024;
    return qe.Verdict.ok;
}

fn fakeOpen(_: *const qe.Open, info: *qe.Info, out: *qe.Verdict) callconv(.c) ?*anyopaque {
    const st = g_fake_state orelse {
        out.* = qe.Verdict.refuse(.failed, "fake state not configured");
        return null;
    };
    st.mu.lockUncancelable(st.io);
    st.order.active_mode = st.initial_mode;
    st.order.opened_initial_mode = st.initial_mode;
    st.order.opened = true;
    st.mu.unlock(st.io);

    st.worker = std.Thread.spawn(.{}, FakeEngineState.workerMain, .{st}) catch {
        out.* = qe.Verdict.refuse(.failed, "spawn failed");
        return null;
    };
    const fake_eos = [_]u32{255};
    info.* = .{
        .name = qe.encodeStrTrunc(qe.MAX_INFO_NAME_BYTES, st.model_name),
        .version = qe.encodeStrTrunc(qe.MAX_INFO_VERSION_BYTES, "0.1.0"),
        .caps = st.caps,
        .threading = .own_thread,
        .context_window = st.context_window,
        .max_concurrent = 8,
        .embedding_dims = 0,
        .startup = qe.encodeStrTrunc(qe.MAX_INFO_STARTUP_BYTES, "fake"),
        .vocab_size = st.vocab_size,
    };
    info.setEos(&fake_eos);
    out.* = qe.Verdict.ok;
    return @ptrCast(st);
}

fn fakeClose(e: *anyopaque) callconv(.c) void {
    const st: *FakeEngineState = @ptrCast(@alignCast(e));
    st.mu.lockUncancelable(st.io);
    if (st.order.opened and st.initial_mode != st.order.opened_initial_mode) {
        st.mu.unlock(st.io);
        @panic("FakeEngineState.initial_mode mutated after open; use setMode()");
    }
    st.closing = true;
    st.cond.broadcast(st.io);
    st.mu.unlock(st.io);
    if (st.worker) |w| {
        w.join();
        st.worker = null;
    }
    if (st.last_render_json) |buf| {
        st.gpa.free(buf);
        st.last_render_json = null;
    }
    if (st.last_prompt_tokens) |buf| {
        st.gpa.free(buf);
        st.last_prompt_tokens = null;
    }
    st.jobs.deinit(st.gpa);
    if (st.order.wait_timeout_label) |lbl| {
        if (!st.order.timeout_reported) {
            std.debug.panic("FakeEngineState WAIT TIMEOUT: {s}", .{lbl});
        }
    }
}

fn fakeSubmit(e: *anyopaque, id: u64, r: *const qe.Request, sink: qe.Sink) callconv(.c) qe.Verdict {
    const st: *FakeEngineState = @ptrCast(@alignCast(e));
    if (st.pre_submit_fn) |pre_cb| {
        pre_cb(st.pre_submit_ctx.?);
    }
    st.mu.lockUncancelable(st.io);
    defer st.mu.unlock(st.io);

    if (st.order.opened and st.initial_mode != st.order.opened_initial_mode) {
        @panic("FakeEngineState.initial_mode mutated after open; use setMode()");
    }
    const mode = st.order.active_mode;
    if (mode == .busy) {
        return qe.Verdict.refuse(.busy, "fake engine busy");
    }

    st.last_temp = r.sampling.temperature;
    st.last_top_p = r.sampling.top_p;
    st.last_top_k = r.sampling.top_k;
    st.last_min_p = r.sampling.min_p;
    st.last_seed = r.sampling.seed;
    st.last_seeded = r.sampling.seeded;
    st.last_repeat_penalty = r.sampling.repeat_penalty;
    st.last_freq_penalty = r.sampling.frequency_penalty;
    st.last_pres_penalty = r.sampling.presence_penalty;
    st.last_bias_count = r.sampling.logit_bias.len;
    st.last_eos_count = r.eos.len;
    st.last_max_tokens = r.max_tokens;
    st.last_logprobs = r.logprobs;
    st.last_cache_keep = r.cache.keep;
    st.last_cache_cold = r.cache.cold;
    if (st.last_prompt_tokens) |prev| st.gpa.free(prev);
    const prompt_slice = qe.items(u32, r.prompt);
    st.last_prompt_tokens = st.gpa.dupe(u32, prompt_slice) catch null;
    const submit_idx = st.submit_count.fetchAdd(1, .acq_rel);
    if (st.on_submit_fn) |cb| {
        if (cb(st.on_submit_ctx.?, submit_idx, @intCast(r.prompt.len), r.max_tokens)) |refusal| {
            return refusal;
        }
    }

    st.jobs.append(st.gpa, .{
        .id = id,
        .mode = mode,
        .prompt_len = @intCast(r.prompt.len),
        .max_tokens = r.max_tokens,
        .logprobs = r.logprobs,
        .sink = sink,
    }) catch return qe.Verdict.refuse(.failed, "oom");
    st.cond.signal(st.io);
    return qe.Verdict.ok;
}

fn fakeCancel(e: *anyopaque, id: u64) callconv(.c) void {
    const st: *FakeEngineState = @ptrCast(@alignCast(e));
    _ = st.cancel_count.fetchAdd(1, .acq_rel);
    st.mu.lockUncancelable(st.io);
    defer st.mu.unlock(st.io);
    if (st.running_job_id == id) {
        st.running_cancelled = true;
    }
    for (st.jobs.items) |*j| {
        if (j.id == id) j.cancelled = true;
    }
    st.cond.broadcast(st.io);
}

fn fakeStatus(e: *anyopaque, out: *qe.Status) callconv(.c) void {
    const st: *FakeEngineState = @ptrCast(@alignCast(e));
    _ = st.status_calls.fetchAdd(1, .acq_rel);
    const ov_r = st.status_running_override.load(.acquire);
    const ov_w = st.status_waiting_override.load(.acquire);
    if (ov_r != std.math.maxInt(u32) or ov_w != std.math.maxInt(u32)) {
        out.* = .{
            .running = if (ov_r != std.math.maxInt(u32)) ov_r else 0,
            .waiting = if (ov_w != std.math.maxInt(u32)) ov_w else 0,
        };
        return;
    }
    st.mu.lockUncancelable(st.io);
    defer st.mu.unlock(st.io);
    out.* = .{
        .running = if (st.running_job_id != null) 1 else 0,
        .waiting = @intCast(st.jobs.items.len),
    };
}

fn fakeMemory(_: *anyopaque, out: *qe.Memory) callconv(.c) void {
    out.* = .{};
}

fn mockEncode(_: ?*anyopaque, allocator: Allocator, text: []const u8, _: qs.EncodeOptions) qs.TokenizerError![]u32 {
    if (text.len >= 65536) return error.TokenizerOverflow;
    const out = try allocator.alloc(u32, text.len);
    for (text, 0..) |b, i| {
        out[i] = @as(u32, b & 0x7f);
    }
    return out;
}

fn mockTokenBytes(_: ?*anyopaque, token: u32) ?[]const u8 {
    return FakeEngineState.tokenBytesLookup(token);
}

fn mockTokenBytesWithState(ctx: ?*anyopaque, token: u32) ?[]const u8 {
    if (ctx) |ptr| {
        const st: *FakeEngineState = @ptrCast(@alignCast(ptr));
        st.onReaderTokenBytes();
    }
    return FakeEngineState.tokenBytesLookup(token);
}

var g_quiet_sink: qs.diag.LogSink = qs.diag.LogSink.discard();

fn makeMockTokenizer() qs.Tokenizer {
    return qs.Tokenizer.initMock(.{
        .encode_fn = mockEncode,
        .token_bytes_fn = mockTokenBytes,
    });
}

fn makeMockTokenizerFor(fake: *FakeEngineState) qs.Tokenizer {
    return qs.Tokenizer.initMock(.{
        .ctx = @ptrCast(fake),
        .encode_fn = mockEncode,
        .token_bytes_fn = mockTokenBytesWithState,
    });
}

fn mockChatRender(ctx: ?*anyopaque, allocator: Allocator, raw_json: []const u8, has_tools: bool) qs.tokenizer.TemplateRenderError![]u8 {
    const st: *FakeEngineState = @ptrCast(@alignCast(ctx.?));

    st.mu.lockUncancelable(st.io);
    if (st.last_render_json) |prev| st.gpa.free(prev);
    st.last_render_json = st.gpa.dupe(u8, raw_json) catch null;
    st.last_render_has_tools = has_tools;
    st.mu.unlock(st.io);

    if (std.mem.indexOf(u8, raw_json, "\"image_url\"") != null) {
        return error.UnsupportedContentPart;
    }
    if (std.mem.indexOf(u8, raw_json, "__FAIL_RENDER__") != null) {
        return allocator.alloc(u8, 0);
    }
    if (std.mem.indexOf(u8, raw_json, "__OVERFLOW_RENDER__") != null) {
        const big = try allocator.alloc(u8, 70_000);
        @memset(big, 'x');
        return big;
    }
    return allocator.dupe(u8, "abc");
}

fn makeMockChatTemplate(fake: *FakeEngineState) qs.ChatTemplate {
    return qs.ChatTemplate.initMock(.{
        .ctx = @ptrCast(fake),
        .render_fn = mockChatRender,
    });
}

/// Fake engine table intentionally leaves `tokenize`, `token_bytes`, `chat_template`, and `render`
/// null to prove `quickserve` never calls engine text hooks (D7).
const fake_engine_table: qe.Engine = .{
    .probe = fakeProbe,
    .load_bytes = fakeLoadBytes,
    .open = fakeOpen,
    .close = fakeClose,
    .submit = fakeSubmit,
    .cancel = fakeCancel,
    .step = null,
    .status = fakeStatus,
    .memory = fakeMemory,
    .report_json = null,
    .trim = null,
    .media_rows = null,
    .embed = null,
    .decide = null,
    .tokenize = null,
    .token_bytes = null,
    .chat_template = null,
    .render = null,
    .context_for = null,
};

// ── Minimal HTTP/1.1 Loopback Client Helper for Tests ───────────────────────

const RawHttpResponse = struct {
    status: u16,
    headers: []u8,
    body: []u8,

    fn deinit(self: *RawHttpResponse, gpa: Allocator) void {
        gpa.free(self.headers);
        gpa.free(self.body);
    }
};

fn decodeChunkedBody(gpa: Allocator, raw: []const u8) ![]u8 {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(gpa);
    var pos: usize = 0;
    while (pos < raw.len) {
        const line_end = std.mem.indexOfPos(u8, raw, pos, "\r\n") orelse break;
        const size_str = std.mem.trim(u8, raw[pos..line_end], " \t");
        const chunk_len = try std.fmt.parseInt(usize, size_str, 16);
        pos = line_end + 2;
        if (chunk_len == 0) break;
        if (pos + chunk_len > raw.len) return error.TruncatedChunk;
        try out.appendSlice(gpa, raw[pos .. pos + chunk_len]);
        pos += chunk_len + 2; // skip trailing \r\n
    }
    return out.toOwnedSlice(gpa);
}

fn containsIgnoreCase(haystack: []const u8, needle: []const u8) bool {
    if (needle.len == 0) return true;
    if (needle.len > haystack.len) return false;
    var i: usize = 0;
    while (i + needle.len <= haystack.len) : (i += 1) {
        if (std.ascii.eqlIgnoreCase(haystack[i .. i + needle.len], needle)) return true;
    }
    return false;
}

fn sendRawHttp(
    gpa: Allocator,
    io: std.Io,
    port: u16,
    method: []const u8,
    path: []const u8,
    body: ?[]const u8,
    auth_bearer: ?[]const u8,
) !RawHttpResponse {
    const addr = std.Io.net.IpAddress{ .ip4 = .loopback(port) };
    const stream = try addr.connect(io, .{ .mode = .stream });
    defer stream.close(io);

    var wbuf: [4096]u8 = undefined;
    var sw = stream.writer(io, &wbuf);
    try sw.interface.print("{s} {s} HTTP/1.1\r\nHost: 127.0.0.1:{d}\r\nConnection: close\r\n", .{ method, path, port });
    if (auth_bearer) |tok| {
        try sw.interface.print("Authorization: Bearer {s}\r\n", .{tok});
    }
    if (body) |b| {
        try sw.interface.print("Content-Type: application/json\r\nContent-Length: {d}\r\n\r\n", .{b.len});
        try sw.interface.writeAll(b);
    } else {
        try sw.interface.writeAll("\r\n");
    }
    try sw.interface.flush();

    var rbuf: [4096]u8 = undefined;
    var sr = stream.reader(io, &rbuf);
    var all: std.ArrayList(u8) = .empty;
    defer all.deinit(gpa);
    var tmp: [2048]u8 = undefined;
    while (true) {
        const n = sr.interface.readSliceShort(&tmp) catch break;
        if (n == 0) break;
        try all.appendSlice(gpa, tmp[0..n]);
    }

    const sep = std.mem.indexOf(u8, all.items, "\r\n\r\n") orelse return error.MalformedResponse;
    const hdrs = all.items[0..sep];
    const raw_body = all.items[sep + 4 ..];

    const first_line_end = std.mem.indexOf(u8, hdrs, "\r\n") orelse hdrs.len;
    const status_line = hdrs[0..first_line_end];
    var sp = std.mem.splitScalar(u8, status_line, ' ');
    _ = sp.next();
    const code_str = sp.next() orelse return error.MalformedResponse;
    const status = try std.fmt.parseInt(u16, code_str, 10);

    const is_chunked = containsIgnoreCase(hdrs, "transfer-encoding: chunked");
    const decoded_body = if (is_chunked)
        try decodeChunkedBody(gpa, raw_body)
    else
        try gpa.dupe(u8, raw_body);
    errdefer gpa.free(decoded_body);

    return .{
        .status = status,
        .headers = try gpa.dupe(u8, hdrs),
        .body = decoded_body,
    };
}

// ── Unit Tests ───────────────────────────────────────────────────────────────

test "cli: parses valid flags and rejects invalid/duplicate/missing flags" {
    const ok = try qs.cli.parseArgs(&.{
        "--model",             "/tmp/m",
        "--engine",            "builtin",
        "--host",              "0.0.0.0",
        "--port",              "9090",
        "--served-model-name", "demo",
        "--context",           "4096",
        "--max-concurrent",    "4",
        "--max-connections",   "16",
        "--max-body-bytes",    "1048576",
        "--chat-template",     "/tmp/chat.jinja",
        "--api-key",           "secret",
    });
    try std.testing.expect(!ok.help);
    try std.testing.expectEqualStrings("/tmp/m", ok.model_dir);
    try std.testing.expectEqual(@as(u16, 9090), ok.port);
    try std.testing.expectEqualStrings("demo", ok.served_model_name.?);
    try std.testing.expectEqual(@as(u32, 4096), ok.context);
    try std.testing.expectEqual(@as(u32, 16), ok.max_connections);
    try std.testing.expectEqual(@as(usize, 1048576), ok.max_body_bytes);
    try std.testing.expectEqualStrings("/tmp/chat.jinja", ok.chat_template_path.?);
    try std.testing.expect(ok.chat_template_variant == null);
    try std.testing.expectEqualStrings("secret", ok.api_key.?);

    const with_variant = try qs.cli.parseArgs(&.{ "--model", "/tmp/m", "--chat-template-variant", "tool_use" });
    try std.testing.expectEqualStrings("tool_use", with_variant.chat_template_variant.?);
    try std.testing.expectError(error.ConflictingFlags, qs.cli.parseArgs(&.{
        "--model",                 "/tmp/m",
        "--chat-template",         "/tmp/chat.jinja",
        "--chat-template-variant", "tool_use",
    }));

    const help = try qs.cli.parseArgs(&.{"--help"});
    try std.testing.expect(help.help);

    // Bare `qsrv` (no --model / --engine) parses cleanly for qpk auto-lookup (#1455).
    const bare = try qs.cli.parseArgs(&.{});
    try std.testing.expect(!bare.model_set);
    try std.testing.expect(!bare.engine_set);
    try std.testing.expectEqualStrings("", bare.model_dir);
    try std.testing.expectEqualStrings("builtin", bare.engine);
    try std.testing.expectError(error.UnknownFlag, qs.cli.parseArgs(&.{ "--model", "m", "--bogus", "1" }));
    try std.testing.expectError(error.MissingValue, qs.cli.parseArgs(&.{"--model"}));
    try std.testing.expectError(error.InvalidValue, qs.cli.parseArgs(&.{ "--model", "m", "--port", "abc" }));
    try std.testing.expectError(error.InvalidValue, qs.cli.parseArgs(&.{ "--model", "m", "--max-connections", "0" }));
    try std.testing.expectError(error.DuplicateFlag, qs.cli.parseArgs(&.{ "--model", "a", "--model", "b" }));

    // `qsrv <engine>` is `qsrv --engine <engine>`, before and after the options.
    for ([_][]const []const u8{ &.{ "qwen4", "--port", "9090" }, &.{ "--port", "9090", "qwen4" }, &.{ "--port", "9090", "--engine", "qwen4" } }) |args| {
        const named = (try qs.cli.parseCommand(args)).serve;
        try std.testing.expect(named.engine_set);
        try std.testing.expectEqualStrings("qwen4", named.engine);
        try std.testing.expectEqual(@as(u16, 9090), named.port);
        try std.testing.expect(!named.model_set);
    }
    for ([_][]const []const u8{
        &.{ "qwen4", "extra" },
        &.{ "--engine", "other", "qwen4" },
        &.{"./local"},
        &.{"a/b"},
        &.{"libx.dylib"},
        &.{"libx.so"},
        &.{"-x"},
        &.{".."},
        &.{""},
    }) |args| {
        errdefer std.debug.print("accepted: {s}\n", .{args[args.len - 1]});
        try std.testing.expectError(error.UnexpectedPositional, qs.cli.parseArgs(args));
    }
    try std.testing.expectError(error.DuplicateFlag, qs.cli.parseArgs(&.{ "qwen4", "--engine", "other" }));
    try std.testing.expectError(error.UnexpectedPositional, qs.cli.parseCommand(&.{ "bench", "qwen4" }));
}

test "engine_host: rejects invalid ABI version and size" {
    var bad_ver = fake_engine_table;
    bad_ver.version = 99;
    var verdict: qe.Verdict = .{};
    try std.testing.expectError(
        error.InvalidEngineAbi,
        qs.EngineHost.open(std.testing.allocator, &bad_ver, .{ .model_dir = "x" }, 0, &verdict),
    );
    try std.testing.expect(std.mem.indexOf(u8, verdict.whySlice(), "wrong size or version") != null);

    var bad_sz = fake_engine_table;
    bad_sz.size = 8;
    try std.testing.expectError(
        error.InvalidEngineAbi,
        qs.EngineHost.open(std.testing.allocator, &bad_sz, .{ .model_dir = "x" }, 0, null),
    );
}

test "stream_bridge: ring overflow returns Action.stop without blocking" {
    var bridge = qs.RequestBridge.init(std.testing.io, null);
    const s = bridge.sink();

    // Fill the ring past RING_CAPACITY without popping -> must return .stop and set overflowed.
    var stopped = false;
    var i: usize = 0;
    while (i < qs.stream_bridge.RING_CAPACITY + 4) : (i += 1) {
        const tok = [_]u32{@intCast(i & 0x7f)};
        var ev: qe.Event = .{ .kind = .tokens };
        ev.setTokens(&tok);
        if (s.event(s.ctx, 1, &ev) == .stop) {
            stopped = true;
            break;
        }
    }
    try std.testing.expect(stopped);
    try std.testing.expect(bridge.overflowed.load(.acquire));

    const fin: qe.Event = .{ .kind = .finished, .reason = .stop };
    _ = s.event(s.ctx, 1, &fin);
    const term = bridge.waitFinished();
    try std.testing.expect(term.overflowed);
}

// ── Loopback HTTP Integration Tests ──────────────────────────────────────────

test "http: /health, /v1/models, /v1/completions non-streaming, sampling params, echo, logprobs" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;

    var fake: FakeEngineState = .{ .gpa = gpa, .io = io, .initial_mode = .normal };
    g_fake_state = &fake;
    defer g_fake_state = null;

    var host = try qs.EngineHost.open(gpa, &fake_engine_table, .{
        .model_dir = "synthetic-model",
        .served_model_name = "test-model",
    }, 1700000000, null);
    defer host.close();

    var tok = makeMockTokenizerFor(&fake);
    defer tok.deinit();

    var srv = try qs.HttpServer.bind(gpa, io, &host, &tok, .{
        .host = "127.0.0.1",
        .port = 0,
        .max_body_bytes = 2048,
        .diag_sink = &g_quiet_sink,
    });
    const port = srv.boundPort();

    const srv_thread = try std.Thread.spawn(.{}, qs.HttpServer.serve, .{&srv});
    defer {
        srv.stop();
        srv_thread.join();
        srv.deinit();
    }

    // 1. GET /health
    {
        var r = try sendRawHttp(gpa, io, port, "GET", "/health", null, null);
        defer r.deinit(gpa);
        try std.testing.expectEqual(@as(u16, 200), r.status);
        try std.testing.expect(std.mem.indexOf(u8, r.body, "\"status\":\"ok\"") != null);
    }

    // 2. GET /v1/models and /v1/models/{id}
    {
        var r = try sendRawHttp(gpa, io, port, "GET", "/v1/models", null, null);
        defer r.deinit(gpa);
        try std.testing.expectEqual(@as(u16, 200), r.status);
        try std.testing.expect(std.mem.indexOf(u8, r.body, "\"id\":\"test-model\"") != null);

        var r2 = try sendRawHttp(gpa, io, port, "GET", "/v1/models/test-model", null, null);
        defer r2.deinit(gpa);
        try std.testing.expectEqual(@as(u16, 200), r2.status);
        try std.testing.expect(std.mem.indexOf(u8, r2.body, "\"object\":\"model\"") != null);

        var r3 = try sendRawHttp(gpa, io, port, "GET", "/v1/models/missing", null, null);
        defer r3.deinit(gpa);
        try std.testing.expectEqual(@as(u16, 404), r3.status);
    }

    // 3. POST /v1/completions with sampling settings, echo, and logprobs
    {
        const req_json =
            \\{"model":"test-model","prompt":"Hi:","max_tokens":10,"temperature":0.25,"top_p":0.9,"top_k":40,"min_p":0.05,"seed":42,"presence_penalty":0.5,"frequency_penalty":0.25,"repetition_penalty":1.1,"logit_bias":{"200":1.5},"logprobs":1,"echo":true}
        ;
        var r = try sendRawHttp(gpa, io, port, "POST", "/v1/completions", req_json, null);
        defer r.deinit(gpa);
        try std.testing.expectEqual(@as(u16, 200), r.status);
        try std.testing.expect(std.mem.indexOf(u8, r.body, "\"text\":\"Hi:Hello, world!\"") != null);
        try std.testing.expect(std.mem.indexOf(u8, r.body, "\"finish_reason\":\"stop\"") != null);
        try std.testing.expect(std.mem.indexOf(u8, r.body, "\"token_logprobs\":[null,null,null,-0.25") != null);
        try std.testing.expect(std.mem.indexOf(u8, r.body, "\"prompt_tokens\":3") != null);
        try std.testing.expect(std.mem.indexOf(u8, r.body, "\"completion_tokens\":4") != null);

        // Confirm parameters crossed the ABI accurately.
        try std.testing.expectApproxEqAbs(@as(f32, 0.25), fake.last_temp, 1e-5);
        try std.testing.expectApproxEqAbs(@as(f32, 0.9), fake.last_top_p, 1e-5);
        try std.testing.expectEqual(@as(u32, 40), fake.last_top_k);
        try std.testing.expectApproxEqAbs(@as(f32, 0.05), fake.last_min_p, 1e-5);
        try std.testing.expect(fake.last_seeded);
        try std.testing.expectEqual(@as(u64, 42), fake.last_seed);
        try std.testing.expectApproxEqAbs(@as(f32, 0.5), fake.last_pres_penalty, 1e-5);
        try std.testing.expectApproxEqAbs(@as(f32, 0.25), fake.last_freq_penalty, 1e-5);
        try std.testing.expectApproxEqAbs(@as(f32, 1.1), fake.last_repeat_penalty, 1e-5);
        try std.testing.expectEqual(@as(usize, 1), fake.last_bias_count);
        try std.testing.expectEqual(@as(usize, 1), fake.last_eos_count);
        try std.testing.expectEqual(@as(u8, 1), fake.last_logprobs);
    }

    // 4. Validation & fail-closed error paths
    {
        // Wrong model -> 404
        var r = try sendRawHttp(gpa, io, port, "POST", "/v1/completions", "{\"model\":\"wrong\",\"prompt\":\"a\"}", null);
        defer r.deinit(gpa);
        try std.testing.expectEqual(@as(u16, 404), r.status);

        // Invalid temperature -> 400
        var r2 = try sendRawHttp(gpa, io, port, "POST", "/v1/completions", "{\"model\":\"test-model\",\"prompt\":\"a\",\"temperature\":-0.1}", null);
        defer r2.deinit(gpa);
        try std.testing.expectEqual(@as(u16, 400), r2.status);

        // n != 1 -> 400
        var r3 = try sendRawHttp(gpa, io, port, "POST", "/v1/completions", "{\"model\":\"test-model\",\"prompt\":\"a\",\"n\":2}", null);
        defer r3.deinit(gpa);
        try std.testing.expectEqual(@as(u16, 400), r3.status);

        // Context length exceeded -> 400 context_length_exceeded
        var r4 = try sendRawHttp(gpa, io, port, "POST", "/v1/completions", "{\"model\":\"test-model\",\"prompt\":\"abcd\",\"max_tokens\":200}", null);
        defer r4.deinit(gpa);
        try std.testing.expectEqual(@as(u16, 400), r4.status);
        try std.testing.expect(std.mem.indexOf(u8, r4.body, "context_length_exceeded") != null);

        // Oversized body (> 2048 bytes) via Content-Length -> 413
        const big_body = try gpa.alloc(u8, 3000);
        defer gpa.free(big_body);
        @memset(big_body, 'a');
        var r5 = try sendRawHttp(gpa, io, port, "POST", "/v1/completions", big_body, null);
        defer r5.deinit(gpa);
        try std.testing.expectEqual(@as(u16, 413), r5.status);

        // Oversized chunked body (> 2048 bytes) without Content-Length -> 413
        {
            const addr = std.Io.net.IpAddress{ .ip4 = .loopback(port) };
            const cs = try addr.connect(io, .{ .mode = .stream });
            defer cs.close(io);
            var cwbuf: [4096]u8 = undefined;
            var csw = cs.writer(io, &cwbuf);
            csw.interface.print(
                "POST /v1/completions HTTP/1.1\r\nHost: 127.0.0.1:{d}\r\nConnection: close\r\nTransfer-Encoding: chunked\r\nContent-Type: application/json\r\n\r\nbb8\r\n{s}\r\n0\r\n\r\n",
                .{ port, big_body },
            ) catch {};
            csw.interface.flush() catch {};

            var crbuf: [1024]u8 = undefined;
            var csr = cs.reader(io, &crbuf);
            var resp_bytes: std.ArrayList(u8) = .empty;
            defer resp_bytes.deinit(gpa);
            var tmp_chunk: [512]u8 = undefined;
            while (true) {
                const rn = csr.interface.readSliceShort(&tmp_chunk) catch break;
                if (rn == 0) break;
                try resp_bytes.appendSlice(gpa, tmp_chunk[0..rn]);
            }
            try std.testing.expect(std.mem.indexOf(u8, resp_bytes.items, "413 Payload Too Large") != null);
        }

        // Stop sequence bounds: >4 stops and empty stop strings -> 400
        var r_stop_many = try sendRawHttp(gpa, io, port, "POST", "/v1/completions", "{\"model\":\"test-model\",\"prompt\":\"a\",\"stop\":[\"1\",\"2\",\"3\",\"4\",\"5\"]}", null);
        defer r_stop_many.deinit(gpa);
        try std.testing.expectEqual(@as(u16, 400), r_stop_many.status);

        var r_stop_empty_str = try sendRawHttp(gpa, io, port, "POST", "/v1/completions", "{\"model\":\"test-model\",\"prompt\":\"a\",\"stop\":\"\"}", null);
        defer r_stop_empty_str.deinit(gpa);
        try std.testing.expectEqual(@as(u16, 400), r_stop_empty_str.status);

        var r_stop_empty_arr = try sendRawHttp(gpa, io, port, "POST", "/v1/completions", "{\"model\":\"test-model\",\"prompt\":\"a\",\"stop\":[\"\"]}", null);
        defer r_stop_empty_arr.deinit(gpa);
        try std.testing.expectEqual(@as(u16, 400), r_stop_empty_arr.status);

        // Unknown route -> 404, wrong method -> 405
        var r6 = try sendRawHttp(gpa, io, port, "GET", "/v1/nope", null, null);
        defer r6.deinit(gpa);
        try std.testing.expectEqual(@as(u16, 404), r6.status);

        var r7 = try sendRawHttp(gpa, io, port, "GET", "/v1/completions", null, null);
        defer r7.deinit(gpa);
        try std.testing.expectEqual(@as(u16, 405), r7.status);

        // /v1/chat/completions fails closed in QS-1 -> 501
        var r8 = try sendRawHttp(gpa, io, port, "POST", "/v1/chat/completions", "{}", null);
        defer r8.deinit(gpa);
        try std.testing.expectEqual(@as(u16, 501), r8.status);
    }
}

test "http: SSE streaming with split UTF-8, stop sequence, and stream_options.include_usage" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;

    var fake: FakeEngineState = .{ .gpa = gpa, .io = io, .initial_mode = .split_utf8 };
    g_fake_state = &fake;
    defer g_fake_state = null;

    var host = try qs.EngineHost.open(gpa, &fake_engine_table, .{
        .model_dir = "m",
        .served_model_name = "utf8-model",
    }, 1700000000, null);
    defer host.close();

    var tok = makeMockTokenizerFor(&fake);
    defer tok.deinit();

    var srv = try qs.HttpServer.bind(gpa, io, &host, &tok, .{ .host = "127.0.0.1", .port = 0, .diag_sink = &g_quiet_sink });
    const port = srv.boundPort();
    const srv_thread = try std.Thread.spawn(.{}, qs.HttpServer.serve, .{&srv});
    defer {
        srv.stop();
        srv_thread.join();
        srv.deinit();
    }

    // 1. Split 4-byte emoji across two tokens in SSE stream + include_usage
    {
        const req_json =
            \\{"model":"utf8-model","prompt":"go","stream":true,"stream_options":{"include_usage":true}}
        ;
        var r = try sendRawHttp(gpa, io, port, "POST", "/v1/completions", req_json, null);
        defer r.deinit(gpa);
        try std.testing.expectEqual(@as(u16, 200), r.status);
        try std.testing.expect(containsIgnoreCase(r.headers, "text/event-stream"));
        // Must contain intact UTF-8 emoji U+1F600 and zero replacement chars.
        try std.testing.expect(std.mem.indexOf(u8, r.body, "\xF0\x9F\x98\x80") != null);
        try std.testing.expect(std.mem.indexOf(u8, r.body, "\xEF\xBF\xBD") == null);
        try std.testing.expect(std.mem.indexOf(u8, r.body, "\"completion_tokens\":4") != null);
        try std.testing.expect(std.mem.indexOf(u8, r.body, "data: [DONE]\n\n") != null);
    }

    // 2. Stop sequence halts output cleanly before "END", omits "TAIL", and stops the engine (SSE + non-streaming)
    try fake.setMode(.stop_seq);
    {
        const stops_before = fake.stops_observed.load(.acquire);
        const req_json =
            \\{"model":"utf8-model","prompt":"go","stream":true,"stop":["END"]}
        ;
        var r = try sendRawHttp(gpa, io, port, "POST", "/v1/completions", req_json, null);
        defer r.deinit(gpa);
        try std.testing.expectEqual(@as(u16, 200), r.status);
        try std.testing.expect(std.mem.indexOf(u8, r.body, "Hello") != null);
        try std.testing.expect(std.mem.indexOf(u8, r.body, "END") == null);
        try std.testing.expect(std.mem.indexOf(u8, r.body, "TAIL") == null);
        try std.testing.expect(std.mem.indexOf(u8, r.body, "\"finish_reason\":\"stop\"") != null);
        try std.testing.expect(std.mem.indexOf(u8, r.body, "data: [DONE]\n\n") != null);
        try std.testing.expect(fake.stops_observed.load(.acquire) > stops_before);
    }
    {
        const stops_before = fake.stops_observed.load(.acquire);
        const req_json =
            \\{"model":"utf8-model","prompt":"go","stream":false,"stop":["END"]}
        ;
        var r = try sendRawHttp(gpa, io, port, "POST", "/v1/completions", req_json, null);
        defer r.deinit(gpa);
        try std.testing.expectEqual(@as(u16, 200), r.status);
        try std.testing.expect(std.mem.indexOf(u8, r.body, "\"text\":\"Hello, \"") != null);
        try std.testing.expect(std.mem.indexOf(u8, r.body, "END") == null);
        try std.testing.expect(std.mem.indexOf(u8, r.body, "TAIL") == null);
        try std.testing.expect(std.mem.indexOf(u8, r.body, "\"finish_reason\":\"stop\"") != null);
        try std.testing.expect(fake.stops_observed.load(.acquire) > stops_before);
    }
    try fake.expectNoWaitTimeout();
}

test "http: capability refusal, busy 429, and Bearer api-key auth" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;

    var fake: FakeEngineState = .{
        .gpa = gpa,
        .io = io,
        .caps = .{ .owns_tokenizer = true }, // penalties, logit_bias, logprobs all FALSE
    };
    g_fake_state = &fake;
    defer g_fake_state = null;

    var host = try qs.EngineHost.open(gpa, &fake_engine_table, .{
        .model_dir = "m",
        .served_model_name = "gated-model",
    }, 1700000000, null);
    defer host.close();

    var tok = makeMockTokenizer();
    defer tok.deinit();

    var srv = try qs.HttpServer.bind(gpa, io, &host, &tok, .{
        .host = "127.0.0.1",
        .port = 0,
        .api_key = "top-secret-key",
        .diag_sink = &g_quiet_sink,
    });
    const port = srv.boundPort();
    const srv_thread = try std.Thread.spawn(.{}, qs.HttpServer.serve, .{&srv});
    defer {
        srv.stop();
        srv_thread.join();
        srv.deinit();
    }

    // /health works without auth
    {
        var r = try sendRawHttp(gpa, io, port, "GET", "/health", null, null);
        defer r.deinit(gpa);
        try std.testing.expectEqual(@as(u16, 200), r.status);
    }
    // /v1/models requires auth
    {
        var r = try sendRawHttp(gpa, io, port, "GET", "/v1/models", null, null);
        defer r.deinit(gpa);
        try std.testing.expectEqual(@as(u16, 401), r.status);

        var r_bad = try sendRawHttp(gpa, io, port, "GET", "/v1/models", null, "wrong-key");
        defer r_bad.deinit(gpa);
        try std.testing.expectEqual(@as(u16, 401), r_bad.status);

        var r_ok = try sendRawHttp(gpa, io, port, "GET", "/v1/models", null, "top-secret-key");
        defer r_ok.deinit(gpa);
        try std.testing.expectEqual(@as(u16, 200), r_ok.status);
    }

    // Capability refusal: penalties unsupported -> 400
    {
        var r = try sendRawHttp(gpa, io, port, "POST", "/v1/completions", "{\"model\":\"gated-model\",\"prompt\":\"hi\",\"presence_penalty\":0.5}", "top-secret-key");
        defer r.deinit(gpa);
        try std.testing.expectEqual(@as(u16, 400), r.status);
        try std.testing.expect(std.mem.indexOf(u8, r.body, "unsupported_capability") != null);
        try std.testing.expect(std.mem.indexOf(u8, r.body, "\"message\":\"the loaded model does not support presence_penalty; leave it out or set it to 0\",\"type\":\"invalid_request_error\",\"param\":\"presence_penalty\"") != null);
    }
    {
        var r = try sendRawHttp(gpa, io, port, "POST", "/v1/completions", "{\"model\":\"gated-model\",\"prompt\":\"hi\",\"repetition_penalty\":1.2}", "top-secret-key");
        defer r.deinit(gpa);
        try std.testing.expectEqual(@as(u16, 400), r.status);
        try std.testing.expect(std.mem.indexOf(u8, r.body, "\"param\":\"repetition_penalty\"") != null);
        try std.testing.expect(std.mem.indexOf(u8, r.body, "set it to 1") != null);
    }
    {
        var r = try sendRawHttp(gpa, io, port, "POST", "/v1/completions", "{\"model\":\"gated-model\",\"prompt\":\"hi\",\"logit_bias\":{\"0\":5}}", "top-secret-key");
        defer r.deinit(gpa);
        try std.testing.expectEqual(@as(u16, 400), r.status);
        try std.testing.expect(std.mem.indexOf(u8, r.body, "\"param\":\"logit_bias\"") != null);
    }
    // A logit_bias whose biases are all 0 is neutral, so it needs no capability.
    {
        var r = try sendRawHttp(gpa, io, port, "POST", "/v1/completions", "{\"model\":\"gated-model\",\"prompt\":\"hi\",\"logit_bias\":{\"0\":0,\"1\":0.0}}", "top-secret-key");
        defer r.deinit(gpa);
        try std.testing.expectEqual(@as(u16, 200), r.status);
    }

    // Capability refusal: logprobs unsupported -> 400
    {
        var r = try sendRawHttp(gpa, io, port, "POST", "/v1/completions", "{\"model\":\"gated-model\",\"prompt\":\"hi\",\"logprobs\":1}", "top-secret-key");
        defer r.deinit(gpa);
        try std.testing.expectEqual(@as(u16, 400), r.status);
        try std.testing.expect(std.mem.indexOf(u8, r.body, "unsupported_capability") != null);
        try std.testing.expect(std.mem.indexOf(u8, r.body, "\"param\":\"logprobs\"") != null);
    }

    // Engine busy -> 429
    try fake.setMode(.busy);
    {
        var r = try sendRawHttp(gpa, io, port, "POST", "/v1/completions", "{\"model\":\"gated-model\",\"prompt\":\"hi\"}", "top-secret-key");
        defer r.deinit(gpa);
        try std.testing.expectEqual(@as(u16, 429), r.status);
        try std.testing.expect(std.mem.indexOf(u8, r.body, "engine_busy") != null);
    }

    // Engine mid-stream failure -> 500 on non-streaming
    try fake.setMode(.fail_midstream);
    {
        var r = try sendRawHttp(gpa, io, port, "POST", "/v1/completions", "{\"model\":\"gated-model\",\"prompt\":\"hi\"}", "top-secret-key");
        defer r.deinit(gpa);
        try std.testing.expectEqual(@as(u16, 500), r.status);
        try std.testing.expect(std.mem.indexOf(u8, r.body, "engine_failed") != null);
    }

    // max_tokens truncation -> finish_reason == "length"
    try fake.setMode(.normal);
    {
        var r = try sendRawHttp(gpa, io, port, "POST", "/v1/completions", "{\"model\":\"gated-model\",\"prompt\":\"hi\",\"max_tokens\":2}", "top-secret-key");
        defer r.deinit(gpa);
        try std.testing.expectEqual(@as(u16, 200), r.status);
        try std.testing.expect(std.mem.indexOf(u8, r.body, "\"text\":\"Hello, \"") != null);
        try std.testing.expect(std.mem.indexOf(u8, r.body, "\"finish_reason\":\"length\"") != null);
    }
}

test "http: concurrent streaming requests and mid-stream disconnect cancellation (TSan-safe)" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;

    var fake: FakeEngineState = .{ .gpa = gpa, .io = io, .initial_mode = .disconnect_stream };
    g_fake_state = &fake;
    defer g_fake_state = null;

    var host = try qs.EngineHost.open(gpa, &fake_engine_table, .{
        .model_dir = "m",
        .served_model_name = "conc-model",
    }, 1700000000, null);
    defer host.close();

    var tok = makeMockTokenizerFor(&fake);
    defer tok.deinit();

    var srv = try qs.HttpServer.bind(gpa, io, &host, &tok, .{
        .host = "127.0.0.1",
        .port = 0,
        .max_connections = 16,
        .diag_sink = &g_quiet_sink,
    });
    const port = srv.boundPort();
    const srv_thread = try std.Thread.spawn(.{}, qs.HttpServer.serve, .{&srv});

    const ClientWorker = struct {
        fn runFull(alloc: Allocator, io_arg: std.Io, p: u16, ok_out: *std.atomic.Value(u32)) void {
            var r = sendRawHttp(alloc, io_arg, p, "POST", "/v1/completions", "{\"model\":\"conc-model\",\"prompt\":\"a\",\"max_tokens\":4,\"stream\":true}", null) catch return;
            defer r.deinit(alloc);
            if (r.status == 200 and std.mem.indexOf(u8, r.body, "data: [DONE]\n\n") != null) {
                _ = ok_out.fetchAdd(1, .acq_rel);
            }
        }

        fn runDisconnect(io_arg: std.Io, p: u16, st_ptr: *FakeEngineState, disc_ok: *std.atomic.Value(u32)) void {
            const addr = std.Io.net.IpAddress{ .ip4 = .loopback(p) };
            const stream = addr.connect(io_arg, .{ .mode = .stream }) catch return;
            var closed = false;
            defer if (!closed) stream.close(io_arg);
            var wbuf: [512]u8 = undefined;
            var sw = stream.writer(io_arg, &wbuf);
            const body = "{\"model\":\"conc-model\",\"prompt\":\"a\",\"max_tokens\":64,\"stream\":true}";
            sw.interface.print(
                "POST /v1/completions HTTP/1.1\r\nHost: 127.0.0.1:{d}\r\nConnection: close\r\nContent-Type: application/json\r\nContent-Length: {d}\r\n\r\n{s}",
                .{ p, body.len, body },
            ) catch return;
            sw.interface.flush() catch return;
            // Read the response status line (proving the server submitted the job and started
            // streaming), then abruptly drop TCP and release the fake engine lockstep gate.
            var rbuf: [256]u8 = undefined;
            var sr = stream.reader(io_arg, &rbuf);
            var line_buf: [64]u8 = undefined;
            var got: usize = 0;
            while (got < line_buf.len) {
                const n = sr.interface.readSliceShort(line_buf[got..]) catch break;
                if (n == 0) break;
                got += n;
                if (std.mem.indexOfScalar(u8, line_buf[0..got], '\n') != null) break;
            }
            if (std.mem.startsWith(u8, line_buf[0..got], "HTTP/1.1 200")) {
                _ = disc_ok.fetchAdd(1, .acq_rel);
            }
            stream.close(io_arg);
            closed = true;
            st_ptr.releaseDisconnect();
        }
    };

    var ok_count: std.atomic.Value(u32) = .init(0);
    var disc_ok: std.atomic.Value(u32) = .init(0);
    var threads: [4]std.Thread = undefined;
    threads[0] = try std.Thread.spawn(.{}, ClientWorker.runFull, .{ gpa, io, port, &ok_count });
    threads[1] = try std.Thread.spawn(.{}, ClientWorker.runFull, .{ gpa, io, port, &ok_count });
    threads[2] = try std.Thread.spawn(.{}, ClientWorker.runDisconnect, .{ io, port, &fake, &disc_ok });
    threads[3] = try std.Thread.spawn(.{}, ClientWorker.runDisconnect, .{ io, port, &fake, &disc_ok });

    for (&threads) |t| t.join();
    try fake.waitFinishedCount(4);
    const submitted_before_stop = fake.submit_count.load(.acquire);

    srv.stop();
    srv_thread.join();
    srv.deinit();

    try std.testing.expectEqual(@as(u32, 2), ok_count.load(.acquire));
    try std.testing.expectEqual(@as(u32, 2), disc_ok.load(.acquire));
    try std.testing.expectEqual(@as(u32, 4), submitted_before_stop);
    // All 4 submitted jobs must deliver `finished`, and both disconnect paths must cancel mid-stream.
    try std.testing.expectEqual(@as(u32, 4), fake.finished_count.load(.acquire));
    try std.testing.expectEqual(@as(u32, 2), fake.running_cancel_observed.load(.acquire));
    try std.testing.expect(fake.cancel_count.load(.acquire) >= 4);
    try fake.expectNoWaitTimeout();
}

test "http: ring overflow fails closed (500 non-streaming, error finish_reason on SSE)" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;

    var fake: FakeEngineState = .{
        .gpa = gpa,
        .io = io,
        .initial_mode = .overflow_burst,
        .context_window = 4096,
    };
    g_fake_state = &fake;
    defer g_fake_state = null;

    var host = try qs.EngineHost.open(gpa, &fake_engine_table, .{
        .model_dir = "m",
        .served_model_name = "ovf-model",
    }, 1700000000, null);
    defer host.close();

    var tok = makeMockTokenizerFor(&fake);
    defer tok.deinit();

    var srv = try qs.HttpServer.bind(gpa, io, &host, &tok, .{ .host = "127.0.0.1", .port = 0, .diag_sink = &g_quiet_sink });
    const port = srv.boundPort();
    const srv_thread = try std.Thread.spawn(.{}, qs.HttpServer.serve, .{&srv});
    defer {
        srv.stop();
        srv_thread.join();
        srv.deinit();
    }

    // Non-streaming must return 500 stream_overflow (never 200 stop).
    {
        var r = try sendRawHttp(gpa, io, port, "POST", "/v1/completions", "{\"model\":\"ovf-model\",\"prompt\":\"go\",\"max_tokens\":2000}", null);
        defer r.deinit(gpa);
        try std.testing.expectEqual(@as(u16, 500), r.status);
        try std.testing.expect(std.mem.indexOf(u8, r.body, "stream_overflow") != null);
    }

    // Streaming SSE must emit finish_reason:"error" (never finish_reason:"stop") without [DONE].
    {
        var r = try sendRawHttp(gpa, io, port, "POST", "/v1/completions", "{\"model\":\"ovf-model\",\"prompt\":\"go\",\"max_tokens\":2000,\"stream\":true}", null);
        defer r.deinit(gpa);
        try std.testing.expectEqual(@as(u16, 200), r.status);
        try std.testing.expect(std.mem.indexOf(u8, r.body, "\"finish_reason\":\"error\"") != null);
        try std.testing.expect(std.mem.indexOf(u8, r.body, "\"finish_reason\":\"stop\"") == null);
        try std.testing.expect(std.mem.indexOf(u8, r.body, "data: [DONE]") == null);
    }
    try fake.expectNoWaitTimeout();
}

test "http: SSE streaming with logprobs emits token_logprobs and top_logprobs" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;

    var fake: FakeEngineState = .{ .gpa = gpa, .io = io, .initial_mode = .normal };
    g_fake_state = &fake;
    defer g_fake_state = null;

    var host = try qs.EngineHost.open(gpa, &fake_engine_table, .{
        .model_dir = "m",
        .served_model_name = "lp-model",
    }, 1700000000, null);
    defer host.close();

    var tok = makeMockTokenizerFor(&fake);
    defer tok.deinit();

    var srv = try qs.HttpServer.bind(gpa, io, &host, &tok, .{ .host = "127.0.0.1", .port = 0, .diag_sink = &g_quiet_sink });
    const port = srv.boundPort();
    const srv_thread = try std.Thread.spawn(.{}, qs.HttpServer.serve, .{&srv});
    defer {
        srv.stop();
        srv_thread.join();
        srv.deinit();
    }

    var r = try sendRawHttp(gpa, io, port, "POST", "/v1/completions", "{\"model\":\"lp-model\",\"prompt\":\"hi\",\"stream\":true,\"logprobs\":2}", null);
    defer r.deinit(gpa);
    try std.testing.expectEqual(@as(u16, 200), r.status);
    try std.testing.expect(std.mem.indexOf(u8, r.body, "\"token_logprobs\":[-0.25]") != null);
    try std.testing.expect(std.mem.indexOf(u8, r.body, "\"top_logprobs\":[{\"Hello\":-0.25}]") != null);
}

test "http: max_connections returns 503, idle keep-alive and in-flight shutdown drain cleanly, 431 valid JSON" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;

    var fake: FakeEngineState = .{ .gpa = gpa, .io = io, .initial_mode = .hold_until_cancel };
    g_fake_state = &fake;
    defer g_fake_state = null;

    var host = try qs.EngineHost.open(gpa, &fake_engine_table, .{
        .model_dir = "m",
        .served_model_name = "drain-model",
    }, 1700000000, null);
    defer host.close();

    var tok = makeMockTokenizerFor(&fake);
    defer tok.deinit();

    // 1. max_connections=1 rejects 2nd connection with 503 AND idle keep-alive unblocks on stop()
    {
        var srv = try qs.HttpServer.bind(gpa, io, &host, &tok, .{
            .host = "127.0.0.1",
            .port = 0,
            .max_connections = 1,
            .diag_sink = &g_quiet_sink,
        });
        const port = srv.boundPort();
        const srv_thread = try std.Thread.spawn(.{}, qs.HttpServer.serve, .{&srv});
        var srv_cleaned = false;
        defer if (!srv_cleaned) {
            srv.stop();
            srv_thread.join();
            srv.deinit();
        };

        // Client 1: open keep-alive connection, read 200 OK, and hold socket open idle.
        const addr = std.Io.net.IpAddress{ .ip4 = .loopback(port) };
        const ka_stream = try addr.connect(io, .{ .mode = .stream });
        defer ka_stream.close(io);
        var wbuf: [256]u8 = undefined;
        var sw = ka_stream.writer(io, &wbuf);
        try sw.interface.print("GET /health HTTP/1.1\r\nHost: 127.0.0.1:{d}\r\nConnection: keep-alive\r\n\r\n", .{port});
        try sw.interface.flush();

        var rbuf: [512]u8 = undefined;
        var sr = ka_stream.reader(io, &rbuf);
        const got = try sr.interface.peekGreedy(12);
        try std.testing.expect(std.mem.indexOf(u8, got, "200 OK") != null);

        // Client 2 while Client 1 holds the sole slot -> must receive 503 server_busy.
        var r503 = try sendRawHttp(gpa, io, port, "GET", "/health", null, null);
        defer r503.deinit(gpa);
        try std.testing.expectEqual(@as(u16, 503), r503.status);
        try std.testing.expect(std.mem.indexOf(u8, r503.body, "server_busy") != null);

        // Explicitly stop and drain BEFORE `ka_stream.close(io)` runs, proving an open
        // idle keep-alive socket unblocks promptly on shutdown.
        srv.stop();
        srv_thread.join();
        srv.deinit();
        srv_cleaned = true;
    }

    // 2. Shutdown with an in-flight slow streaming request cancels and drains cleanly, plus 431 JSON test.
    {
        var srv = try qs.HttpServer.bind(gpa, io, &host, &tok, .{
            .host = "127.0.0.1",
            .port = 0,
            .max_connections = 4,
            .diag_sink = &g_quiet_sink,
        });
        const port = srv.boundPort();
        const srv_thread = try std.Thread.spawn(.{}, qs.HttpServer.serve, .{&srv});
        var srv2_cleaned = false;
        defer if (!srv2_cleaned) {
            srv.stop();
            srv_thread.join();
            srv.deinit();
        };

        // 431 oversized header returns valid complete JSON with exact Content-Length.
        {
            const addr = std.Io.net.IpAddress{ .ip4 = .loopback(port) };
            const s431 = try addr.connect(io, .{ .mode = .stream });
            defer s431.close(io);
            var w431_buf: [1024]u8 = undefined;
            var sw = s431.writer(io, &w431_buf);
            try sw.interface.print("GET /health HTTP/1.1\r\nHost: 127.0.0.1:{d}\r\nX-Big: ", .{port});
            const pad: [1024]u8 = @splat('A');
            for (0..20) |_| {
                sw.interface.writeAll(&pad) catch break;
            }
            sw.interface.writeAll("\r\n\r\n") catch {};
            sw.interface.flush() catch {};

            var r431_buf: [1024]u8 = undefined;
            var sr = s431.reader(io, &r431_buf);
            var all: std.ArrayList(u8) = .empty;
            defer all.deinit(gpa);
            var chunk: [512]u8 = undefined;
            while (true) {
                const rn = sr.interface.readSliceShort(&chunk) catch break;
                if (rn == 0) break;
                try all.appendSlice(gpa, chunk[0..rn]);
            }
            try std.testing.expect(std.mem.indexOf(u8, all.items, "431 Request Header Fields Too Large") != null);
            const sep = std.mem.indexOf(u8, all.items, "\r\n\r\n") orelse return error.MalformedResponse;
            const hdrs_431 = all.items[0..sep];
            const json_body = all.items[sep + 4 ..];
            var expected_cl_buf: [64]u8 = undefined;
            const expected_cl = try std.fmt.bufPrint(&expected_cl_buf, "content-length: {d}", .{json_body.len});
            try std.testing.expect(std.mem.endsWith(u8, hdrs_431, expected_cl));
            const parsed = try std.json.parseFromSlice(std.json.Value, gpa, json_body, .{});
            defer parsed.deinit();
            try std.testing.expect(parsed.value == .object);
        }

        // Start in-flight slow streaming request, read initial bytes, then call srv.stop().
        const addr = std.Io.net.IpAddress{ .ip4 = .loopback(port) };
        const st = try addr.connect(io, .{ .mode = .stream });
        defer st.close(io);
        var wbuf: [512]u8 = undefined;
        var sw = st.writer(io, &wbuf);
        const body = "{\"model\":\"drain-model\",\"prompt\":\"go\",\"stream\":true}";
        try sw.interface.print(
            "POST /v1/completions HTTP/1.1\r\nHost: 127.0.0.1:{d}\r\nConnection: close\r\nContent-Type: application/json\r\nContent-Length: {d}\r\n\r\n{s}",
            .{ port, body.len, body },
        );
        try sw.interface.flush();

        var rbuf: [512]u8 = undefined;
        var sr = st.reader(io, &rbuf);
        const first = try sr.interface.peekGreedy(1);
        try std.testing.expect(first.len > 0);

        srv.stop();
        srv_thread.join();
        srv.deinit();
        srv2_cleaned = true;
        try std.testing.expectEqual(@as(u32, 1), fake.finished_count.load(.acquire));
        try std.testing.expect(fake.running_cancel_observed.load(.acquire) >= 1);
        try fake.expectNoWaitTimeout();
    }
}

test "tokenizer: encodePlainAlloc returns TokenizerOverflow cleanly without double-free" {
    const gpa = std.testing.allocator;

    var tok = makeMockTokenizer();
    defer tok.deinit();

    const oversized = try gpa.alloc(u8, 70_000);
    defer gpa.free(oversized);
    @memset(oversized, 'a');

    try std.testing.expectError(error.TokenizerOverflow, tok.encodePlainAlloc(gpa, oversized, true));
}

test "stream_bridge: waitFinished gives the finish details" {
    var bridge = qs.stream_bridge.RequestBridge.init(std.testing.io, null);
    const s = bridge.sink();
    var fin: qe.Event = .{ .kind = .finished, .reason = .stop };
    fin.finish_details = qe.encodeStrTrunc(qe.MAX_FINISH_DETAILS_BYTES, "repetition_loop");
    _ = s.event(s.ctx, 1, &fin);
    const term = bridge.waitFinished();
    try std.testing.expectEqualStrings("repetition_loop", term.finishDetailsSlice().?);
}

// ── QS-2 Single-Owner Tokenizer Bridge Tests ─────────────────────────────────

test "tokenizer: host owns encode policy (D5/D6), DecodeStream (P6), and EngineHost exposes no text hooks (D7)" {
    const gpa = std.testing.allocator;

    // D7 compile-time check: EngineHost must not expose engine text hooks.
    comptime {
        if (@hasDecl(qs.EngineHost, "ownsTokenizer") or
            @hasDecl(qs.EngineHost, "ownsTemplate") or
            @hasDecl(qs.EngineHost, "tokenizeAlloc") or
            @hasDecl(qs.EngineHost, "tokenBytes") or
            @hasDecl(qs.EngineHost, "chatTemplate"))
        {
            @compileError("EngineHost must not expose engine-owned text hooks under D7");
        }
    }

    // Single-owner prompt encoder invariant: flat encodeAlloc and CHAT_ENCODE_OPTS are not public.
    comptime {
        if (@hasDecl(qs.tokenizer, "CHAT_ENCODE_OPTS") or @hasDecl(qs.Tokenizer, "encodeAlloc")) {
            @compileError("CHAT_ENCODE_OPTS and flat Tokenizer.encodeAlloc must not be public outside tokenizer.zig");
        }
    }

    var tok = makeMockTokenizer();
    defer tok.deinit();

    const ids = try tok.encodePlainAlloc(gpa, "Hi", true);
    defer gpa.free(ids);
    try std.testing.expectEqualSlices(u32, &.{ 'H', 'i' }, ids);

    var ds = try tok.newDecodeStream(true);
    defer ds.deinit();
    try std.testing.expectEqualStrings("Hello", (try ds.step(200)).?);

    const piece = try tok.tokenBytesAlloc(gpa, 200);
    defer gpa.free(piece);
    try std.testing.expectEqualStrings("Hello", piece);
}

test "http: L1 edge cases (short Content-Length, Expect 417, duplicate Auth, seed u64, bounds, TokenizerOverflow 400)" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;

    var fake: FakeEngineState = .{
        .gpa = gpa,
        .io = io,
        .initial_mode = .normal,
        .context_window = 128,
        .vocab_size = 512,
    };
    g_fake_state = &fake;
    defer g_fake_state = null;

    var host = try qs.EngineHost.open(gpa, &fake_engine_table, .{
        .model_dir = "m",
        .served_model_name = "l1-model",
    }, 1700000000, null);
    defer host.close();

    var tok = makeMockTokenizerFor(&fake);
    defer tok.deinit();

    var srv = try qs.HttpServer.bind(gpa, io, &host, &tok, .{
        .host = "127.0.0.1",
        .port = 0,
        .api_key = "secret-k",
        .max_body_bytes = 128 * 1024,
        .diag_sink = &g_quiet_sink,
    });
    const port = srv.boundPort();
    const srv_thread = try std.Thread.spawn(.{}, qs.HttpServer.serve, .{&srv});
    defer {
        srv.stop();
        srv_thread.join();
        srv.deinit();
    }

    // 1. Short body vs Content-Length -> 400 (and engine never runs)
    {
        const before_fin = fake.finished_count.load(.acquire);
        const addr = std.Io.net.IpAddress{ .ip4 = .loopback(port) };
        const st = try addr.connect(io, .{ .mode = .stream });
        defer st.close(io);
        var wbuf: [512]u8 = undefined;
        var sw = st.writer(io, &wbuf);
        const short_json = "{\"model\":\"l1-model\",\"prompt\":\"a\"}";
        try sw.interface.print(
            "POST /v1/completions HTTP/1.1\r\nHost: 127.0.0.1:{d}\r\nAuthorization: Bearer secret-k\r\nConnection: close\r\nContent-Type: application/json\r\nContent-Length: 100\r\n\r\n{s}",
            .{ port, short_json },
        );
        try sw.interface.flush();
        _ = std.c.shutdown(st.socket.handle, std.posix.SHUT.WR);

        var rbuf: [1024]u8 = undefined;
        var sr = st.reader(io, &rbuf);
        var all: std.ArrayList(u8) = .empty;
        defer all.deinit(gpa);
        var ch: [512]u8 = undefined;
        while (true) {
            const rn = sr.interface.readSliceShort(&ch) catch break;
            if (rn == 0) break;
            try all.appendSlice(gpa, ch[0..rn]);
        }
        try std.testing.expect(std.mem.indexOf(u8, all.items, "400 Bad Request") != null);
        try std.testing.expectEqual(before_fin, fake.finished_count.load(.acquire));
    }

    // 2. Expect: bogus -> 417 Expectation Failed (non-empty JSON body)
    {
        const addr = std.Io.net.IpAddress{ .ip4 = .loopback(port) };
        const st = try addr.connect(io, .{ .mode = .stream });
        defer st.close(io);
        var wbuf: [512]u8 = undefined;
        var sw = st.writer(io, &wbuf);
        const body = "{\"model\":\"l1-model\",\"prompt\":\"a\"}";
        try sw.interface.print(
            "POST /v1/completions HTTP/1.1\r\nHost: 127.0.0.1:{d}\r\nAuthorization: Bearer secret-k\r\nExpect: bogus\r\nConnection: close\r\nContent-Type: application/json\r\nContent-Length: {d}\r\n\r\n{s}",
            .{ port, body.len, body },
        );
        try sw.interface.flush();

        var rbuf: [1024]u8 = undefined;
        var sr = st.reader(io, &rbuf);
        var all: std.ArrayList(u8) = .empty;
        defer all.deinit(gpa);
        var ch: [512]u8 = undefined;
        while (true) {
            const rn = sr.interface.readSliceShort(&ch) catch break;
            if (rn == 0) break;
            try all.appendSlice(gpa, ch[0..rn]);
        }
        try std.testing.expect(std.mem.indexOf(u8, all.items, "417 Expectation Failed") != null);
        try std.testing.expect(std.mem.indexOf(u8, all.items, "unsupported Expect header") != null);
    }

    // 3. Duplicate Authorization headers -> 401 (both good-first AND bad-first orders)
    for ([_][2][]const u8{
        .{ "Bearer secret-k", "Bearer wrong" },
        .{ "Bearer wrong", "Bearer secret-k" },
    }) |pair| {
        const addr = std.Io.net.IpAddress{ .ip4 = .loopback(port) };
        const st = try addr.connect(io, .{ .mode = .stream });
        defer st.close(io);
        var wbuf: [512]u8 = undefined;
        var sw = st.writer(io, &wbuf);
        try sw.interface.print(
            "GET /v1/models HTTP/1.1\r\nHost: 127.0.0.1:{d}\r\nAuthorization: {s}\r\nAuthorization: {s}\r\nConnection: close\r\n\r\n",
            .{ port, pair[0], pair[1] },
        );
        try sw.interface.flush();

        var rbuf: [1024]u8 = undefined;
        var sr = st.reader(io, &rbuf);
        var all: std.ArrayList(u8) = .empty;
        defer all.deinit(gpa);
        var ch: [512]u8 = undefined;
        while (true) {
            const rn = sr.interface.readSliceShort(&ch) catch break;
            if (rn == 0) break;
            try all.appendSlice(gpa, ch[0..rn]);
        }
        try std.testing.expect(std.mem.indexOf(u8, all.items, "401 Unauthorized") != null);
    }

    // 4. Seed: -1 rejected (400), maxInt(u64) accepted (200) with exact value
    {
        var r_neg = try sendRawHttp(gpa, io, port, "POST", "/v1/completions", "{\"model\":\"l1-model\",\"prompt\":\"a\",\"seed\":-1}", "secret-k");
        defer r_neg.deinit(gpa);
        try std.testing.expectEqual(@as(u16, 400), r_neg.status);

        var r_max = try sendRawHttp(gpa, io, port, "POST", "/v1/completions", "{\"model\":\"l1-model\",\"prompt\":\"a\",\"seed\":18446744073709551615}", "secret-k");
        defer r_max.deinit(gpa);
        try std.testing.expectEqual(@as(u16, 200), r_max.status);
        try std.testing.expectEqual(std.math.maxInt(u64), fake.last_seed);
    }

    // 5. Bounds: top_k > vocab_size -> 400, repetition_penalty > 100 -> 400
    {
        var r_tk = try sendRawHttp(gpa, io, port, "POST", "/v1/completions", "{\"model\":\"l1-model\",\"prompt\":\"a\",\"top_k\":513}", "secret-k");
        defer r_tk.deinit(gpa);
        try std.testing.expectEqual(@as(u16, 400), r_tk.status);

        var r_rp = try sendRawHttp(gpa, io, port, "POST", "/v1/completions", "{\"model\":\"l1-model\",\"prompt\":\"a\",\"repetition_penalty\":100.5}", "secret-k");
        defer r_rp.deinit(gpa);
        try std.testing.expectEqual(@as(u16, 400), r_rp.status);
    }

    // 6. TokenizerOverflow -> 400 context_length_exceeded (never 500)
    {
        var big_req: std.ArrayList(u8) = .empty;
        defer big_req.deinit(gpa);
        try big_req.appendSlice(gpa, "{\"model\":\"l1-model\",\"prompt\":\"");
        const chunk_a: [1000]u8 = @splat('a');
        for (0..70) |_| try big_req.appendSlice(gpa, &chunk_a);
        try big_req.appendSlice(gpa, "\"}");
        var r_ovf = try sendRawHttp(gpa, io, port, "POST", "/v1/completions", big_req.items, "secret-k");
        defer r_ovf.deinit(gpa);
        try std.testing.expectEqual(@as(u16, 400), r_ovf.status);
        try std.testing.expect(std.mem.indexOf(u8, r_ovf.body, "context_length_exceeded") != null);
    }

    // 7. Parser-level checks: vocab_size==0 rejects logit_bias & enforces MAX_TOP_K_FALLBACK
    {
        var pa = std.heap.ArenaAllocator.init(gpa);
        defer pa.deinit();
        const res = try qs.openai.parseCompletionRequest(pa.allocator(), "{\"model\":\"m\",\"prompt\":\"a\",\"logit_bias\":{\"1\":1.0}}", "m", 0, .{});
        try std.testing.expect(res == .err);
        try std.testing.expectEqual(std.http.Status.bad_request, res.err.status);

        const res_tk = try qs.openai.parseCompletionRequest(pa.allocator(), "{\"model\":\"m\",\"prompt\":\"a\",\"top_k\":1000001}", "m", 0, .{});
        try std.testing.expect(res_tk == .err);
        try std.testing.expectEqual(std.http.Status.bad_request, res_tk.err.status);
    }
}

test "http: context_window == 0 enforces MAX_UNBOUNDED_TOKENS on /v1/completions" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    var fake: FakeEngineState = .{ .gpa = gpa, .io = io, .initial_mode = .normal, .context_window = 0, .vocab_size = 512 };
    g_fake_state = &fake;
    defer g_fake_state = null;

    var host = try qs.EngineHost.open(gpa, &fake_engine_table, .{ .model_dir = "m", .served_model_name = "ctx0-model" }, 1700000000, null);
    defer host.close();
    var tok = makeMockTokenizerFor(&fake);
    defer tok.deinit();
    var srv = try qs.HttpServer.bind(gpa, io, &host, &tok, .{ .host = "127.0.0.1", .port = 0, .diag_sink = &g_quiet_sink });
    const port = srv.boundPort();
    const t = try std.Thread.spawn(.{}, qs.HttpServer.serve, .{&srv});
    defer {
        srv.stop();
        t.join();
        srv.deinit();
    }
    var r_big = try sendRawHttp(gpa, io, port, "POST", "/v1/completions", "{\"model\":\"ctx0-model\",\"prompt\":\"a\",\"max_tokens\":2000000}", null);
    defer r_big.deinit(gpa);
    try std.testing.expectEqual(@as(u16, 400), r_big.status);
    try std.testing.expect(std.mem.indexOf(u8, r_big.body, "context_length_exceeded") != null);
}

test "http: /v1/chat/completions host-owned ChatTemplate (sampling, SSE, non-streaming stop/overflow/fail, 501 unavailable)" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;

    // 1. TemplateStatus.unavailable fails closed with 501 template_engine_unavailable while /v1/completions still works.
    {
        var fake_no_tmpl: FakeEngineState = .{
            .gpa = gpa,
            .io = io,
            .initial_mode = .normal,
        };
        g_fake_state = &fake_no_tmpl;
        defer g_fake_state = null;

        var host = try qs.EngineHost.open(gpa, &fake_engine_table, .{
            .model_dir = "m",
            .served_model_name = "no-tmpl-model",
        }, 1700000000, null);
        defer host.close();
        var tok = makeMockTokenizerFor(&fake_no_tmpl);
        defer tok.deinit();

        var srv = try qs.HttpServer.bind(gpa, io, &host, &tok, .{
            .host = "127.0.0.1",
            .port = 0,
            .chat_template = .unavailable,
            .diag_sink = &g_quiet_sink,
        });
        const port = srv.boundPort();
        const srv_thread = try std.Thread.spawn(.{}, qs.HttpServer.serve, .{&srv});
        defer {
            srv.stop();
            srv_thread.join();
            srv.deinit();
        }

        var r = try sendRawHttp(gpa, io, port, "POST", "/v1/chat/completions", "{\"model\":\"no-tmpl-model\",\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}", null);
        defer r.deinit(gpa);
        try std.testing.expectEqual(@as(u16, 501), r.status);
        try std.testing.expect(std.mem.indexOf(u8, r.body, "template_engine_unavailable") != null);
        try std.testing.expect(std.mem.indexOf(u8, r.body, "pass --chat-template <file>") != null);

        var r_comp = try sendRawHttp(gpa, io, port, "POST", "/v1/completions", "{\"model\":\"no-tmpl-model\",\"prompt\":\"hi\"}", null);
        defer r_comp.deinit(gpa);
        try std.testing.expectEqual(@as(u16, 200), r_comp.status);
    }

    // 2. Host-owned ChatTemplate serves full OpenAI /v1/chat/completions without calling engine text hooks (D7).
    var fake: FakeEngineState = .{
        .gpa = gpa,
        .io = io,
        .initial_mode = .normal,
        .context_window = 128,
        .vocab_size = 512,
        .caps = .{
            .penalties = true,
            .logit_bias = true,
            .logprobs = true,
        },
    };
    g_fake_state = &fake;
    defer g_fake_state = null;

    var host = try qs.EngineHost.open(gpa, &fake_engine_table, .{
        .model_dir = "m",
        .served_model_name = "chat-model",
    }, 1700000000, null);
    defer host.close();
    var tok = makeMockTokenizerFor(&fake);
    defer tok.deinit();
    const chat_tpl = makeMockChatTemplate(&fake);

    var srv = try qs.HttpServer.bind(gpa, io, &host, &tok, .{
        .host = "127.0.0.1",
        .port = 0,
        .chat_template = .{ .available = &chat_tpl },
        .diag_sink = &g_quiet_sink,
    });
    const port = srv.boundPort();
    const srv_thread = try std.Thread.spawn(.{}, qs.HttpServer.serve, .{&srv});
    defer {
        srv.stop();
        srv_thread.join();
        srv.deinit();
    }

    // 2a. Non-streaming chat completion: asserts raw JSON reaches single-owner ChatTemplate,
    // max_completion_tokens precedence over max_tokens, and ALL forwarded sampling parameters.
    {
        const req_json =
            \\{"model":"chat-model","messages":[{"role":"user","content":[{"type":"text","text":"Hi"},{"type":"text","text":" there"}]},{"role":"assistant"}],"tools":[{"type":"function","function":{"name":"ping"}}],"chat_template_kwargs":{"enable_thinking":false},"max_tokens":50,"max_completion_tokens":10,"temperature":0.4,"top_p":0.85,"top_k":32,"min_p":0.05,"presence_penalty":0.3,"frequency_penalty":-0.2,"repetition_penalty":1.15,"logit_bias":{"65":1.5},"seed":18446744073709551615,"logprobs":true,"top_logprobs":3}
        ;
        var r = try sendRawHttp(gpa, io, port, "POST", "/v1/chat/completions", req_json, null);
        defer r.deinit(gpa);
        try std.testing.expectEqual(@as(u16, 200), r.status);
        try std.testing.expect(std.mem.indexOf(u8, r.body, "\"object\":\"chat.completion\"") != null);
        try std.testing.expect(std.mem.indexOf(u8, r.body, "\"role\":\"assistant\"") != null);
        try std.testing.expect(std.mem.indexOf(u8, r.body, "\"content\":\"Hello, world!\"") != null);
        try std.testing.expect(std.mem.indexOf(u8, r.body, "\"finish_reason\":\"stop\"") != null);
        try std.testing.expect(std.mem.indexOf(u8, r.body, "\"prompt_tokens\":3") != null);
        try std.testing.expect(std.mem.indexOf(u8, r.body, "\"completion_tokens\":4") != null);
        try std.testing.expect(std.mem.indexOf(u8, r.body, "\"top_logprobs\":[{\"token\":\"Hello\"") != null);

        // Verify raw JSON passed to single-owner ChatTemplate (D10 normalizer runs inside quicktok)
        fake.mu.lockUncancelable(io);
        defer fake.mu.unlock(io);
        const render_json = fake.last_render_json orelse return error.TestUnexpectedResult;
        try std.testing.expect(std.mem.indexOf(u8, render_json, "\"tools\":[{\"type\":\"function\"") != null);
        try std.testing.expect(std.mem.indexOf(u8, render_json, "\"chat_template_kwargs\":{\"enable_thinking\":false}") != null);

        // Verify max_completion_tokens precedence & ALL sampling parameters forwarded to `qe.Request`
        try std.testing.expectEqual(@as(u32, 10), fake.last_max_tokens);
        try std.testing.expectApproxEqAbs(@as(f32, 0.4), fake.last_temp, 1e-5);
        try std.testing.expectApproxEqAbs(@as(f32, 0.85), fake.last_top_p, 1e-5);
        try std.testing.expectEqual(@as(u32, 32), fake.last_top_k);
        try std.testing.expectApproxEqAbs(@as(f32, 0.05), fake.last_min_p, 1e-5);
        try std.testing.expect(fake.last_seeded);
        try std.testing.expectEqual(std.math.maxInt(u64), fake.last_seed);
        try std.testing.expectApproxEqAbs(@as(f32, 0.3), fake.last_pres_penalty, 1e-5);
        try std.testing.expectApproxEqAbs(@as(f32, -0.2), fake.last_freq_penalty, 1e-5);
        try std.testing.expectApproxEqAbs(@as(f32, 1.15), fake.last_repeat_penalty, 1e-5);
        try std.testing.expectEqual(@as(usize, 1), fake.last_bias_count);
        try std.testing.expectEqual(@as(usize, 1), fake.last_eos_count);
        try std.testing.expectEqual(@as(u8, 3), fake.last_logprobs);
    }

    // 2b. SSE streaming chat completion with initial role delta, logprobs, stream_options.include_usage, [DONE]
    {
        const req_json =
            \\{"model":"chat-model","messages":[{"role":"user","content":"go"}],"stream":true,"stream_options":{"include_usage":true},"logprobs":true,"top_logprobs":1}
        ;
        var r = try sendRawHttp(gpa, io, port, "POST", "/v1/chat/completions", req_json, null);
        defer r.deinit(gpa);
        try std.testing.expectEqual(@as(u16, 200), r.status);
        try std.testing.expect(containsIgnoreCase(r.headers, "text/event-stream"));
        try std.testing.expect(std.mem.indexOf(u8, r.body, "\"object\":\"chat.completion.chunk\"") != null);
        try std.testing.expect(std.mem.indexOf(u8, r.body, "\"delta\":{\"role\":\"assistant\",\"content\":\"\"}") != null);
        try std.testing.expect(std.mem.indexOf(u8, r.body, "\"content\":\"Hello\"") != null);
        try std.testing.expect(std.mem.indexOf(u8, r.body, "\"choices\":[],\"usage\":{\"prompt_tokens\":3,\"completion_tokens\":4,\"total_tokens\":7}") != null);
        try std.testing.expect(std.mem.indexOf(u8, r.body, "data: [DONE]\n\n") != null);
    }

    // 2c. Stop sequence halts BOTH SSE AND non-streaming chat cleanly, omits tail, and stops the engine
    try fake.setMode(.stop_seq);
    {
        const stops_before_sse = fake.stops_observed.load(.acquire);
        const req_sse =
            \\{"model":"chat-model","messages":[{"role":"user","content":"go"}],"stream":true,"stop":["END"]}
        ;
        var r_sse = try sendRawHttp(gpa, io, port, "POST", "/v1/chat/completions", req_sse, null);
        defer r_sse.deinit(gpa);
        try std.testing.expectEqual(@as(u16, 200), r_sse.status);
        try std.testing.expect(std.mem.indexOf(u8, r_sse.body, "Hello") != null);
        try std.testing.expect(std.mem.indexOf(u8, r_sse.body, "END") == null);
        try std.testing.expect(std.mem.indexOf(u8, r_sse.body, "TAIL") == null);
        try std.testing.expect(std.mem.indexOf(u8, r_sse.body, "\"finish_reason\":\"stop\"") != null);
        try std.testing.expect(fake.stops_observed.load(.acquire) > stops_before_sse);

        const stops_before_ns = fake.stops_observed.load(.acquire);
        const req_ns =
            \\{"model":"chat-model","messages":[{"role":"user","content":"go"}],"stream":false,"stop":["END"]}
        ;
        var r_ns = try sendRawHttp(gpa, io, port, "POST", "/v1/chat/completions", req_ns, null);
        defer r_ns.deinit(gpa);
        try std.testing.expectEqual(@as(u16, 200), r_ns.status);
        try std.testing.expect(std.mem.indexOf(u8, r_ns.body, "\"content\":\"Hello, \"") != null);
        try std.testing.expect(std.mem.indexOf(u8, r_ns.body, "END") == null);
        try std.testing.expect(std.mem.indexOf(u8, r_ns.body, "TAIL") == null);
        try std.testing.expect(std.mem.indexOf(u8, r_ns.body, "\"finish_reason\":\"stop\"") != null);
        try std.testing.expect(fake.stops_observed.load(.acquire) > stops_before_ns);
    }

    // 2d. Ring overflow fails closed: non-streaming -> 500 stream_overflow, SSE -> finish_reason:"error"
    try fake.setMode(.overflow_burst);
    {
        var r_ovf_ns = try sendRawHttp(gpa, io, port, "POST", "/v1/chat/completions", "{\"model\":\"chat-model\",\"messages\":[{\"role\":\"user\",\"content\":\"go\"}]}", null);
        defer r_ovf_ns.deinit(gpa);
        try std.testing.expectEqual(@as(u16, 500), r_ovf_ns.status);
        try std.testing.expect(std.mem.indexOf(u8, r_ovf_ns.body, "stream_overflow") != null);

        var r_ovf_sse = try sendRawHttp(gpa, io, port, "POST", "/v1/chat/completions", "{\"model\":\"chat-model\",\"messages\":[{\"role\":\"user\",\"content\":\"go\"}],\"stream\":true}", null);
        defer r_ovf_sse.deinit(gpa);
        try std.testing.expectEqual(@as(u16, 200), r_ovf_sse.status);
        try std.testing.expect(std.mem.indexOf(u8, r_ovf_sse.body, "\"finish_reason\":\"error\"") != null);
        try std.testing.expect(std.mem.indexOf(u8, r_ovf_sse.body, "\"finish_reason\":\"stop\"") == null);
        try std.testing.expect(std.mem.indexOf(u8, r_ovf_sse.body, "data: [DONE]") == null);
    }

    // 2e. Midstream engine failure fails closed: non-streaming -> 500 engine_failed
    try fake.setMode(.fail_midstream);
    {
        var r_fail = try sendRawHttp(gpa, io, port, "POST", "/v1/chat/completions", "{\"model\":\"chat-model\",\"messages\":[{\"role\":\"user\",\"content\":\"go\"}]}", null);
        defer r_fail.deinit(gpa);
        try std.testing.expectEqual(@as(u16, 500), r_fail.status);
        try std.testing.expect(std.mem.indexOf(u8, r_fail.body, "engine_failed") != null);
    }

    // 2f. Validation & fail-closed error paths
    try fake.setMode(.normal);
    {
        // Multimodal content part rejected with 400 unsupported_content_part
        var r1 = try sendRawHttp(gpa, io, port, "POST", "/v1/chat/completions", "{\"model\":\"chat-model\",\"messages\":[{\"role\":\"user\",\"content\":[{\"type\":\"image_url\",\"image_url\":{\"url\":\"https://example.com/a.png\"}}]}]}", null);
        defer r1.deinit(gpa);
        try std.testing.expectEqual(@as(u16, 400), r1.status);
        try std.testing.expect(std.mem.indexOf(u8, r1.body, "unsupported_content_part") != null);

        // An entry of `tools` that is not an object -> 400 with its index, also if the request turns the tools off
        for ([_]struct { fields: []const u8, message: []const u8 }{
            .{ .fields = "\"tools\":[\"x\"]", .message = "'tools[0]' must be an object" },
            .{ .fields = "\"tools\":[{\"type\":\"function\",\"function\":{\"name\":\"ping\"}},null]", .message = "'tools[1]' must be an object" },
            .{ .fields = "\"tools\":[[]],\"tool_choice\":\"none\"", .message = "'tools[0]' must be an object" },
        }) |case| {
            const req = try std.fmt.allocPrint(gpa, "{{\"model\":\"chat-model\",\"messages\":[{{\"role\":\"user\",\"content\":\"hi\"}}],{s}}}", .{case.fields});
            defer gpa.free(req);
            var r = try sendRawHttp(gpa, io, port, "POST", "/v1/chat/completions", req, null);
            defer r.deinit(gpa);
            try std.testing.expectEqual(@as(u16, 400), r.status);
            try std.testing.expect(std.mem.indexOf(u8, r.body, case.message) != null);
            try std.testing.expect(std.mem.indexOf(u8, r.body, "\"param\":\"tools\"") != null);
        }

        // top_logprobs without logprobs:true -> 400
        var r2 = try sendRawHttp(gpa, io, port, "POST", "/v1/chat/completions", "{\"model\":\"chat-model\",\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"top_logprobs\":2}", null);
        defer r2.deinit(gpa);
        try std.testing.expectEqual(@as(u16, 400), r2.status);

        // Shared parameter bounds match /v1/completions (top_k > vocab_size, repetition_penalty > 100)
        var r_tk = try sendRawHttp(gpa, io, port, "POST", "/v1/chat/completions", "{\"model\":\"chat-model\",\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"top_k\":513}", null);
        defer r_tk.deinit(gpa);
        try std.testing.expectEqual(@as(u16, 400), r_tk.status);

        var r_rp = try sendRawHttp(gpa, io, port, "POST", "/v1/chat/completions", "{\"model\":\"chat-model\",\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"repetition_penalty\":100.5}", null);
        defer r_rp.deinit(gpa);
        try std.testing.expectEqual(@as(u16, 400), r_rp.status);

        // Engine render returning 0 tokens -> 400
        var r3 = try sendRawHttp(gpa, io, port, "POST", "/v1/chat/completions", "{\"model\":\"chat-model\",\"messages\":[{\"role\":\"user\",\"content\":\"__FAIL_RENDER__\"}]}", null);
        defer r3.deinit(gpa);
        try std.testing.expectEqual(@as(u16, 400), r3.status);

        // Engine render overflowing max token cap -> 400 context_length_exceeded
        var r4 = try sendRawHttp(gpa, io, port, "POST", "/v1/chat/completions", "{\"model\":\"chat-model\",\"messages\":[{\"role\":\"user\",\"content\":\"__OVERFLOW_RENDER__\"}]}", null);
        defer r4.deinit(gpa);
        try std.testing.expectEqual(@as(u16, 400), r4.status);
        try std.testing.expect(std.mem.indexOf(u8, r4.body, "context_length_exceeded") != null);

        // Structured response_format -> 400 unsupported_capability
        var r5 = try sendRawHttp(gpa, io, port, "POST", "/v1/chat/completions", "{\"model\":\"chat-model\",\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"response_format\":{\"type\":\"json_object\"}}", null);
        defer r5.deinit(gpa);
        try std.testing.expectEqual(@as(u16, 400), r5.status);
        try std.testing.expect(std.mem.indexOf(u8, r5.body, "unsupported_capability") != null);
    }
    try fake.expectNoWaitTimeout();
}

test "stop: collectNonStreaming and drainStream stop and drain engine before ActiveGeneration.deinit" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;

    var fake: FakeEngineState = .{
        .gpa = gpa,
        .io = io,
        .initial_mode = .stop_seq,
        .context_window = 128,
        .vocab_size = 512,
    };
    g_fake_state = &fake;
    defer g_fake_state = null;

    var host = try qs.EngineHost.open(gpa, &fake_engine_table, .{ .model_dir = "m" }, 1700000000, null);
    defer host.close();
    var tok = makeMockTokenizerFor(&fake);
    defer tok.deinit();

    const prompt = [_]u32{ 10, 20 };
    const stops = [_][]const u8{"END"};

    // 1. collectNonStreaming must stop and drain while `gen` is still alive (before `gen.deinit()`).
    {
        var arena_state = std.heap.ArenaAllocator.init(gpa);
        defer arena_state.deinit();

        const before_stop = fake.stops_observed.load(.acquire);
        const before_fin = fake.finished_count.load(.acquire);

        var gen = switch (qs.openai.ActiveGeneration.start(io, gpa, gpa, &host, null, &prompt, 32, .{ .stops = &stops }, 0, .{})) {
            .ok => |g| g,
            .err => return error.TestUnexpectedResult,
        };
        defer gen.deinit();

        const collected = switch (qs.openai.collectNonStreaming(arena_state.allocator(), &gen, &tok, &stops, "", null)) {
            .ok => |c| c,
            .err, .disconnected => return error.TestUnexpectedResult,
        };
        try std.testing.expectEqualStrings("Hello, ", collected.text);
        try std.testing.expectEqualStrings("stop", collected.finish_reason);
        // Assert stop+drain already completed BEFORE `gen.deinit()` runs.
        try std.testing.expect(fake.stops_observed.load(.acquire) > before_stop);
        try std.testing.expect(fake.finished_count.load(.acquire) > before_fin);
    }

    // 2. drainStream must stop and drain while `gen` is still alive (before `gen.deinit()`).
    {
        var arena_state = std.heap.ArenaAllocator.init(gpa);
        defer arena_state.deinit();
        var emitted: std.ArrayList(u8) = .empty;
        const SinkEmitter = struct {
            arena: Allocator,
            buf: *std.ArrayList(u8),
            pub fn emitDelta(self: @This(), _: []const u8, text: []const u8, _: ?qs.stream_bridge.LogprobSnapshot, _: usize) !void {
                try self.buf.appendSlice(self.arena, text);
            }
        };

        const before_stop = fake.stops_observed.load(.acquire);
        const before_fin = fake.finished_count.load(.acquire);

        var gen = switch (qs.openai.ActiveGeneration.start(io, gpa, gpa, &host, null, &prompt, 32, .{ .stops = &stops }, 0, .{})) {
            .ok => |g| g,
            .err => return error.TestUnexpectedResult,
        };
        defer gen.deinit();

        const drained = qs.openai.drainStream(arena_state.allocator(), &gen, &tok, &stops, 0, null, null, SinkEmitter{
            .arena = arena_state.allocator(),
            .buf = &emitted,
        });
        const summary = switch (drained) {
            .ok => |r| r.summary,
            else => return error.TestUnexpectedResult,
        };
        try std.testing.expectEqualStrings("Hello, ", emitted.items);
        try std.testing.expectEqualStrings("stop", summary.finish_reason);
        // Assert stop+drain already completed BEFORE `gen.deinit()` runs.
        try std.testing.expect(fake.stops_observed.load(.acquire) > before_stop);
        try std.testing.expect(fake.finished_count.load(.acquire) > before_fin);
    }
    try fake.expectNoWaitTimeout();
}

test "http: SSE client disconnect cancels active generation on /v1/completions and /v1/chat/completions" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;

    var fake: FakeEngineState = .{
        .gpa = gpa,
        .io = io,
        .initial_mode = .disconnect_stream,
        .context_window = 128,
        .vocab_size = 512,
        .caps = .{
            .owns_tokenizer = true,
            .owns_template = true,
        },
    };
    g_fake_state = &fake;
    defer g_fake_state = null;

    var host = try qs.EngineHost.open(gpa, &fake_engine_table, .{
        .model_dir = "m",
        .served_model_name = "dc-model",
    }, 1700000000, null);
    defer host.close();
    var tok = makeMockTokenizerFor(&fake);
    defer tok.deinit();
    const chat_tpl = makeMockChatTemplate(&fake);

    var srv = try qs.HttpServer.bind(gpa, io, &host, &tok, .{
        .host = "127.0.0.1",
        .port = 0,
        .chat_template = .{ .available = &chat_tpl },
        .diag_sink = &g_quiet_sink,
    });
    const port = srv.boundPort();
    const srv_thread = try std.Thread.spawn(.{}, qs.HttpServer.serve, .{&srv});
    defer {
        srv.stop();
        srv_thread.join();
        srv.deinit();
    }

    const cases = [_]struct { path: []const u8, body: []const u8 }{
        .{ .path = "/v1/completions", .body = "{\"model\":\"dc-model\",\"prompt\":\"go\",\"stream\":true}" },
        .{ .path = "/v1/chat/completions", .body = "{\"model\":\"dc-model\",\"messages\":[{\"role\":\"user\",\"content\":\"go\"}],\"stream\":true}" },
    };

    for (cases) |c| {
        const before_cancel = fake.running_cancel_observed.load(.acquire);
        const before_cancel_calls = fake.cancel_count.load(.acquire);
        const before_fin = fake.finished_count.load(.acquire);

        const addr = std.Io.net.IpAddress{ .ip4 = .loopback(port) };
        const st = try addr.connect(io, .{ .mode = .stream });
        var wbuf: [1024]u8 = undefined;
        var sw = st.writer(io, &wbuf);
        try sw.interface.print(
            "POST {s} HTTP/1.1\r\nHost: 127.0.0.1:{d}\r\nConnection: close\r\nContent-Type: application/json\r\nContent-Length: {d}\r\n\r\n{s}",
            .{ c.path, port, c.body.len, c.body },
        );
        try sw.interface.flush();

        // Read until the first generated token ("Hello", token 200) arrives on the SSE stream.
        // A single `readSliceShort` can return after only HTTP headers or `/v1/chat/completions`'s
        // initial `"role":"assistant"` chunk, closing the socket before `FakeEngineState` enters
        // `.disconnect_stream` (cancelling the job while queued or before `prefilled`).
        var rbuf: [1024]u8 = undefined;
        var sr = st.reader(io, &rbuf);
        var seen: std.ArrayList(u8) = .empty;
        defer seen.deinit(gpa);
        while (std.mem.indexOf(u8, seen.items, "Hello") == null) {
            const avail = try sr.interface.peekGreedy(1);
            try std.testing.expect(avail.len > 0);
            try seen.appendSlice(gpa, avail);
            sr.interface.toss(avail.len);
            try std.testing.expect(seen.items.len < 16384);
        }
        st.close(io);
        fake.releaseDisconnect();

        // Wait deterministically on `FakeEngineState.cond` (bounded) for the server to detect
        // disconnect, cancel the engine, and drain `finished` (#1413).
        try fake.waitFinishedCount(before_fin + 1);
        try std.testing.expect(fake.cancel_count.load(.acquire) > before_cancel_calls);
        try std.testing.expect(fake.running_cancel_observed.load(.acquire) > before_cancel);
        try fake.expectNoWaitTimeout();
    }
}

test "generation_config: --use-generation-config CLI flag, fsopen loader, bounds, do_sample=false, and HTTP defaults/override" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;

    // 1. CLI flag parsing (accepted + duplicate rejected)
    {
        const args_ok = [_][]const u8{ "--model", "/tmp/m", "--use-generation-config" };
        const parsed = try qs.cli.parseArgs(&args_ok);
        try std.testing.expect(parsed.use_generation_config);

        const args_dup = [_][]const u8{ "--model", "/tmp/m", "--use-generation-config", "--use-generation-config" };
        try std.testing.expectError(error.DuplicateFlag, qs.cli.parseArgs(&args_dup));
    }

    // 2. Pure parser: do_sample=false forces temperature=0.0; invalid values fail closed & report field name;
    // startup capability check refuses non-neutral penalties when engine lacks Caps.penalties.
    {
        var pa = std.heap.ArenaAllocator.init(gpa);
        defer pa.deinit();

        var bad_param: ?[]const u8 = null;
        const greedy = try qs.openai.parseGenerationConfigJson(
            pa.allocator(),
            "{\"do_sample\":false,\"temperature\":0.7,\"top_p\":0.9,\"bos_token_id\":1}",
            512,
            &bad_param,
        );
        try std.testing.expectApproxEqAbs(@as(f32, 0.0), greedy.temperature, 1e-6);
        try std.testing.expectApproxEqAbs(@as(f32, 0.9), greedy.top_p, 1e-6);
        try std.testing.expect(bad_param == null);

        try std.testing.expectError(error.InvalidJson, qs.openai.parseGenerationConfigJson(pa.allocator(), "{not-json", 512, &bad_param));
        try std.testing.expectError(error.InvalidValue, qs.openai.parseGenerationConfigJson(pa.allocator(), "{\"temperature\":-0.1}", 512, &bad_param));
        try std.testing.expectEqualStrings("temperature", bad_param.?);
        try std.testing.expectError(error.InvalidValue, qs.openai.parseGenerationConfigJson(pa.allocator(), "{\"top_k\":513}", 512, &bad_param));
        try std.testing.expectEqualStrings("top_k", bad_param.?);
        try std.testing.expectError(error.InvalidValue, qs.openai.parseGenerationConfigJson(pa.allocator(), "{\"repetition_penalty\":101.0}", 512, &bad_param));
        try std.testing.expectEqualStrings("repetition_penalty", bad_param.?);
        try std.testing.expectError(error.InvalidValue, qs.openai.parseGenerationConfigJson(pa.allocator(), "{\"do_sample\":\"yes\"}", 512, &bad_param));
        try std.testing.expectEqualStrings("do_sample", bad_param.?);

        // Capability check against engine Caps
        try std.testing.expect(qs.openai.checkDefaultsAgainstCaps(.{ .penalties = false }, .{ .repeat_penalty = 1.1 }) != null);
        try std.testing.expect(qs.openai.checkDefaultsAgainstCaps(.{ .penalties = true }, .{ .repeat_penalty = 1.1 }) == null);
        try std.testing.expectEqualStrings(
            "the loaded model does not support frequency_penalty; leave it out or set it to 0",
            qs.openai.checkDefaultsAgainstCaps(.{ .penalties = false }, .{ .frequency_penalty = 0.5 }).?.message,
        );
    }

    // 3. fsopen loader from temp model directory (valid, missing, symlink, dangling symlink)
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const dir_path = try std.fmt.allocPrint(gpa, ".zig-cache/tmp/{s}", .{&tmp.sub_path});
    defer gpa.free(dir_path);

    // Missing generation_config.json fails closed.
    try std.testing.expectError(error.NotFound, qs.openai.loadGenerationConfig(gpa, dir_path, 512, null));

    // Symlinked generation_config.json (as in HuggingFace Hub snapshot caches) loads cleanly,
    // while a dangling symlink fails closed.
    try tmp.dir.writeFile(io, .{ .sub_path = "real_gen.json", .data = "{\"temperature\":0.5}\n" });
    try tmp.dir.symLink(io, "real_gen.json", "generation_config.json", .{});
    const sym_defaults = try qs.openai.loadGenerationConfig(gpa, dir_path, 512, null);
    try std.testing.expectApproxEqAbs(@as(f32, 0.5), sym_defaults.temperature, 1e-5);
    try tmp.dir.deleteFile(io, "generation_config.json");

    try tmp.dir.symLink(io, "does_not_exist.json", "generation_config.json", .{});
    try std.testing.expectError(error.NotFound, qs.openai.loadGenerationConfig(gpa, dir_path, 512, null));
    try tmp.dir.deleteFile(io, "generation_config.json");

    // Regular generation_config.json loads cleanly and applies to both /v1/completions and /v1/chat/completions.
    try tmp.dir.writeFile(io, .{
        .sub_path = "generation_config.json",
        .data =
        \\{"do_sample":true,"temperature":0.6,"top_p":0.9,"top_k":40,"min_p":0.05,"repetition_penalty":1.1,"presence_penalty":0.2,"frequency_penalty":-0.1,"eos_token_id":2}
        ,
    });
    const loaded_defaults = try qs.openai.loadGenerationConfig(gpa, dir_path, 512, null);
    try std.testing.expectApproxEqAbs(@as(f32, 0.6), loaded_defaults.temperature, 1e-5);
    try std.testing.expectApproxEqAbs(@as(f32, 0.9), loaded_defaults.top_p, 1e-5);
    try std.testing.expectEqual(@as(u32, 40), loaded_defaults.top_k);
    try std.testing.expectApproxEqAbs(@as(f32, 0.05), loaded_defaults.min_p, 1e-5);
    try std.testing.expectApproxEqAbs(@as(f32, 1.1), loaded_defaults.repeat_penalty, 1e-5);
    try std.testing.expectApproxEqAbs(@as(f32, 0.2), loaded_defaults.presence_penalty, 1e-5);
    try std.testing.expectApproxEqAbs(@as(f32, -0.1), loaded_defaults.frequency_penalty, 1e-5);

    // 4. HTTP server with sampling_defaults: omitted fields inherit defaults, explicit fields override.
    var fake: FakeEngineState = .{
        .gpa = gpa,
        .io = io,
        .initial_mode = .normal,
        .context_window = 128,
        .vocab_size = 512,
        .caps = .{
            .penalties = true,
            .owns_tokenizer = true,
            .owns_template = true,
        },
    };
    g_fake_state = &fake;
    defer g_fake_state = null;

    var host = try qs.EngineHost.open(gpa, &fake_engine_table, .{
        .model_dir = dir_path,
        .served_model_name = "gc-model",
    }, 1700000000, null);
    defer host.close();
    var tok = makeMockTokenizerFor(&fake);
    defer tok.deinit();
    const chat_tpl = makeMockChatTemplate(&fake);

    var srv = try qs.HttpServer.bind(gpa, io, &host, &tok, .{
        .host = "127.0.0.1",
        .port = 0,
        .sampling_defaults = loaded_defaults,
        .chat_template = .{ .available = &chat_tpl },
        .diag_sink = &g_quiet_sink,
    });
    const port = srv.boundPort();
    const srv_thread = try std.Thread.spawn(.{}, qs.HttpServer.serve, .{&srv});
    defer {
        srv.stop();
        srv_thread.join();
        srv.deinit();
    }

    // /v1/completions inherits defaults when omitted
    {
        var r = try sendRawHttp(gpa, io, port, "POST", "/v1/completions", "{\"model\":\"gc-model\",\"prompt\":\"hi\"}", null);
        defer r.deinit(gpa);
        try std.testing.expectEqual(@as(u16, 200), r.status);
        try std.testing.expectApproxEqAbs(@as(f32, 0.6), fake.last_temp, 1e-5);
        try std.testing.expectApproxEqAbs(@as(f32, 0.9), fake.last_top_p, 1e-5);
        try std.testing.expectEqual(@as(u32, 40), fake.last_top_k);
        try std.testing.expectApproxEqAbs(@as(f32, 0.05), fake.last_min_p, 1e-5);
        try std.testing.expectApproxEqAbs(@as(f32, 1.1), fake.last_repeat_penalty, 1e-5);
        try std.testing.expectApproxEqAbs(@as(f32, 0.2), fake.last_pres_penalty, 1e-5);
        try std.testing.expectApproxEqAbs(@as(f32, -0.1), fake.last_freq_penalty, 1e-5);
    }

    // /v1/chat/completions overrides explicit fields while preserving remaining defaults
    {
        var r = try sendRawHttp(gpa, io, port, "POST", "/v1/chat/completions", "{\"model\":\"gc-model\",\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"temperature\":0.25,\"top_k\":8}", null);
        defer r.deinit(gpa);
        try std.testing.expectEqual(@as(u16, 200), r.status);
        try std.testing.expectApproxEqAbs(@as(f32, 0.25), fake.last_temp, 1e-5);
        try std.testing.expectEqual(@as(u32, 8), fake.last_top_k);
        try std.testing.expectApproxEqAbs(@as(f32, 0.9), fake.last_top_p, 1e-5);
        try std.testing.expectApproxEqAbs(@as(f32, 0.05), fake.last_min_p, 1e-5);
    }
}

test "Q05 + engine_host: openDynamic copies verdict.why into host memory, preflights with checkLoadable, and never dlcloses" {
    if (builtin.os.tag != .macos and builtin.os.tag != .linux) return;

    const cc_helper = struct {
        fn compileFakeEngineDylib(
            allocator: Allocator,
            tmp: *std.testing.TmpDir,
            root: []const u8,
            src_rel: []const u8,
            out_rel: []const u8,
            c_src: []const u8,
        ) ![]u8 {
            try tmp.dir.writeFile(std.testing.io, .{ .sub_path = src_rel, .data = c_src });
            const src_path = try std.fmt.allocPrint(allocator, "{s}/{s}", .{ root, src_rel });
            defer allocator.free(src_path);
            const out_path = try std.fmt.allocPrint(allocator, "{s}/{s}", .{ root, out_rel });
            errdefer allocator.free(out_path);

            const res = try std.process.run(allocator, std.testing.io, .{
                .argv = &.{ "cc", "-shared", "-fPIC", "-O2", src_path, "-o", out_path },
            });
            defer allocator.free(res.stdout);
            defer allocator.free(res.stderr);
            const ok = switch (res.term) {
                .exited => |code| code == 0,
                else => false,
            };
            if (!ok) {
                std.debug.print("cc failed compiling {s}:\n{s}\n", .{ src_rel, res.stderr });
                return error.CompileFailed;
            }
            return out_path;
        }
    };

    const gpa = std.testing.allocator;
    const suffix = if (builtin.os.tag == .macos) ".dylib" else ".so";

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try std.fmt.allocPrint(gpa, ".zig-cache/tmp/{s}", .{&tmp.sub_path});
    defer gpa.free(root);
    try tmp.dir.createDirPath(std.testing.io, "fail_dir");
    try tmp.dir.createDirPath(std.testing.io, "ok_dir");
    const fail_dir = try std.fmt.allocPrint(gpa, "{s}/fail_dir", .{root});
    defer gpa.free(fail_dir);
    const ok_dir = try std.fmt.allocPrint(gpa, "{s}/ok_dir", .{root});
    defer gpa.free(ok_dir);

    // 1. #896 copy-out v2 plugin whose open() fails with inline Verdict.why and whose
    //    __attribute__((destructor)) drops a marker if dlclosed.
    const fail_src = try std.fmt.allocPrint(gpa,
        \\#include <stdint.h>
        \\#include <stdio.h>
        \\#include <string.h>
        \\typedef struct {{ const char* ptr; size_t len; }} Str;
        \\typedef struct {{ uint8_t code; uint8_t _p0[3]; uint8_t why[4097]; uint8_t _p1[3]; }} VerdictV2;
        \\typedef struct {{ uint32_t size; uint32_t _pad; Str model_dir; }} OpenHead;
        \\static char g_marker[512] = {{0}};
        \\static int g_armed = 0;
        \\static void* fake_open(const void* o_raw, void* info, VerdictV2* out) {{
        \\    (void)info;
        \\    const OpenHead* o = (const OpenHead*)o_raw;
        \\    if (o && o->model_dir.ptr && o->model_dir.len > 0 && o->model_dir.len < 400) {{
        \\        snprintf(g_marker, sizeof(g_marker), "%.*s/unloaded", (int)o->model_dir.len, o->model_dir.ptr);
        \\        g_armed = 1;
        \\    }}
        \\    if (out) {{
        \\        memset(out, 0, sizeof(*out));
        \\        out->code = 4;
        \\        memcpy(out->why, "fake-engine-refused", 19);
        \\    }}
        \\    return NULL;
        \\}}
        \\static void fake_noop(void) {{}}
        \\__attribute__((destructor)) static void on_unload(void) {{
        \\    if (g_armed && g_marker[0] != 0) {{
        \\        FILE* f = fopen(g_marker, "w");
        \\        if (f) {{ fputs("unloaded", f); fclose(f); }}
        \\    }}
        \\}}
        \\typedef struct {{
        \\    uint32_t size;
        \\    uint32_t version;
        \\    void* slots[19];
        \\}} FakeEngineV2;
        \\int qs_engine_plugin_init_v2(FakeEngineV2* out, uint32_t cap, uint32_t* written) {{
        \\    if (!out || !written || cap < sizeof(FakeEngineV2)) return -1;
        \\    memset(out, 0, sizeof(*out));
        \\    out->size = {d}u;
        \\    out->version = {d}u;
        \\    out->slots[0] = (void*)fake_noop;
        \\    out->slots[1] = (void*)fake_noop;
        \\    out->slots[2] = (void*)fake_open;
        \\    out->slots[3] = (void*)fake_noop;
        \\    out->slots[4] = (void*)fake_noop;
        \\    out->slots[5] = (void*)fake_noop;
        \\    out->slots[6] = NULL;
        \\    out->slots[7] = (void*)fake_noop;
        \\    out->slots[8] = (void*)fake_noop;
        \\    *written = sizeof(FakeEngineV2);
        \\    return 0;
        \\}}
    , .{ @sizeOf(qe.Engine), qe.version });
    defer gpa.free(fail_src);

    const fail_out = try std.fmt.allocPrint(gpa, "libfake_fail_engine{s}", .{suffix});
    defer gpa.free(fail_out);
    const fail_path = try cc_helper.compileFakeEngineDylib(gpa, &tmp, root, "fake_fail_engine.c", fail_out, fail_src);
    defer gpa.free(fail_path);

    var verdict: qe.Verdict = .{};
    try std.testing.expectError(
        error.EngineOpenFailed,
        qs.EngineHost.openDynamic(gpa, fail_path, .{ .model_dir = fail_dir }, 0, &verdict),
    );
    try std.testing.expectEqualStrings("fake-engine-refused", verdict.whySlice());
    // Verify openDynamic did not unload the plugin after running its code.
    try std.testing.expectError(error.FileNotFound, tmp.dir.access(std.testing.io, "fail_dir/unloaded", .{}));

    // 1b. #896 negative checks:
    //   - Legacy `qs_engine_v1`-only plugin is refused by presence-only check (InvalidEngineAbi)
    //     WITHOUT running any plugin function.
    //   - `qs_engine_plugin_init_v2` with wrong ABI version -> InvalidEngineAbi, the verdict names the versions.
    //   - `qs_engine_plugin_init_v2` with a writable-data vtable slot -> InvalidEngineAbi via acceptCode.
    const legacy_qs_src =
        \\#include <stdint.h>
        \\typedef struct { uint32_t size; uint32_t version; void* slots[20]; } LegacyV1;
        \\const LegacyV1 qs_engine_v1 = { .size = 168u, .version = 1u, .slots = {0} };
    ;
    const legacy_qs_out = try std.fmt.allocPrint(gpa, "libfake_legacy_qsv1{s}", .{suffix});
    defer gpa.free(legacy_qs_out);
    const legacy_qs_path = try cc_helper.compileFakeEngineDylib(gpa, &tmp, root, "fake_legacy_qsv1.c", legacy_qs_out, legacy_qs_src);
    defer gpa.free(legacy_qs_path);
    try std.testing.expectError(
        error.InvalidEngineAbi,
        qs.EngineHost.openDynamic(gpa, legacy_qs_path, .{ .model_dir = fail_dir }, 0, &verdict),
    );
    try std.testing.expectEqual(qe.Verdict.Code.unsupported, verdict.code);
    try std.testing.expect(std.mem.indexOf(u8, verdict.whySlice(), "qs_engine_v1") != null);
    try std.testing.expect(std.mem.indexOf(u8, verdict.whySlice(), "qs_engine_plugin_init_v2") != null);

    const bad_abi_src = try std.fmt.allocPrint(gpa,
        \\#include <stdint.h>
        \\#include <string.h>
        \\typedef struct {{ uint32_t size; uint32_t version; void* slots[19]; }} FakeEngineV2;
        \\int qs_engine_plugin_init_v2(FakeEngineV2* out, uint32_t cap, uint32_t* written) {{
        \\    if (!out || !written || cap < sizeof(FakeEngineV2)) return -1;
        \\    memset(out, 0, sizeof(*out));
        \\    out->size = {d}u;
        \\    out->version = {d}u;
        \\    *written = sizeof(FakeEngineV2);
        \\    return 0;
        \\}}
    , .{ @sizeOf(qe.Engine), qe.version + 99 });
    defer gpa.free(bad_abi_src);
    const bad_abi_out = try std.fmt.allocPrint(gpa, "libfake_bad_abi_engine{s}", .{suffix});
    defer gpa.free(bad_abi_out);
    const bad_abi_path = try cc_helper.compileFakeEngineDylib(gpa, &tmp, root, "fake_bad_abi_engine.c", bad_abi_out, bad_abi_src);
    defer gpa.free(bad_abi_path);

    try std.testing.expectError(
        error.EngineOpenFailed,
        qs.EngineHost.openDynamic(gpa, fail_path, .{ .model_dir = fail_dir }, 0, &verdict),
    );
    try std.testing.expectEqualStrings("fake-engine-refused", verdict.whySlice());
    try std.testing.expectError(
        error.InvalidEngineAbi,
        qs.EngineHost.openDynamic(gpa, bad_abi_path, .{ .model_dir = fail_dir }, 0, &verdict),
    );
    try std.testing.expectEqual(qe.Verdict.Code.unsupported, verdict.code);
    const bad_abi_why = try std.fmt.allocPrint(gpa, " and version {d}; qsrv needs ", .{qe.version + 99});
    defer gpa.free(bad_abi_why);
    try std.testing.expect(std.mem.indexOf(u8, verdict.whySlice(), bad_abi_why) != null);

    const data_slot_src = try std.fmt.allocPrint(gpa,
        \\#include <stdint.h>
        \\#include <string.h>
        \\static unsigned char g_fake_code[64] = {{0x42}};
        \\static void fake_noop(void) {{}}
        \\typedef struct {{ uint32_t size; uint32_t version; void* slots[19]; }} FakeEngineV2;
        \\int qs_engine_plugin_init_v2(FakeEngineV2* out, uint32_t cap, uint32_t* written) {{
        \\    if (!out || !written || cap < sizeof(FakeEngineV2)) return -1;
        \\    memset(out, 0, sizeof(*out));
        \\    out->size = {d}u;
        \\    out->version = {d}u;
        \\    out->slots[0] = (void*)fake_noop;
        \\    out->slots[1] = (void*)fake_noop;
        \\    out->slots[2] = (void*)g_fake_code; /* writable data pointer MUST be refused by acceptCode */
        \\    out->slots[3] = (void*)fake_noop;
        \\    out->slots[4] = (void*)fake_noop;
        \\    out->slots[5] = (void*)fake_noop;
        \\    out->slots[7] = (void*)fake_noop;
        \\    out->slots[8] = (void*)fake_noop;
        \\    *written = sizeof(FakeEngineV2);
        \\    return 0;
        \\}}
    , .{ @sizeOf(qe.Engine), qe.version });
    defer gpa.free(data_slot_src);
    const data_slot_out = try std.fmt.allocPrint(gpa, "libfake_data_slot_v2{s}", .{suffix});
    defer gpa.free(data_slot_out);
    const data_slot_path = try cc_helper.compileFakeEngineDylib(gpa, &tmp, root, "fake_data_slot_v2.c", data_slot_out, data_slot_src);
    defer gpa.free(data_slot_path);
    try std.testing.expectError(
        error.InvalidEngineAbi,
        qs.EngineHost.openDynamic(gpa, data_slot_path, .{ .model_dir = fail_dir }, 0, &verdict),
    );

    // Pre-dlopen (EngineLoadFailed) clears the verdict; a missing symbol (EngineSymbolNotFound) names it.
    try std.testing.expectError(
        error.EngineOpenFailed,
        qs.EngineHost.openDynamic(gpa, fail_path, .{ .model_dir = fail_dir }, 0, &verdict),
    );
    try std.testing.expectEqualStrings("fake-engine-refused", verdict.whySlice());
    try std.testing.expectError(
        error.EngineLoadFailed,
        qs.EngineHost.openDynamic(gpa, "@rpath/libfake.dylib", .{ .model_dir = fail_dir }, 0, &verdict),
    );
    try std.testing.expectEqual(qe.Verdict.ok.code, verdict.code);
    try std.testing.expectEqual(@as(usize, 0), verdict.whySlice().len);

    const nosym_out = try std.fmt.allocPrint(gpa, "libfake_nosym_engine{s}", .{suffix});
    defer gpa.free(nosym_out);
    const nosym_path = try cc_helper.compileFakeEngineDylib(gpa, &tmp, root, "fake_nosym_engine.c", nosym_out, "int unrelated_sym(void) { return 0; }\n");
    defer gpa.free(nosym_path);
    try std.testing.expectError(
        error.EngineOpenFailed,
        qs.EngineHost.openDynamic(gpa, fail_path, .{ .model_dir = fail_dir }, 0, &verdict),
    );
    try std.testing.expectEqualStrings("fake-engine-refused", verdict.whySlice());
    try std.testing.expectError(
        error.EngineSymbolNotFound,
        qs.EngineHost.openDynamic(gpa, nosym_path, .{ .model_dir = fail_dir }, 0, &verdict),
    );
    try std.testing.expectEqual(qe.Verdict.Code.unsupported, verdict.code);
    try std.testing.expectEqualStrings("the library does not export " ++ qe.init_symbol, verdict.whySlice());

    // 2. Successful copy-out v2 openDynamic + close() must NOT dlclose the plugin (process-lifetime residency)
    //    and openDynamic must refuse FIFOs / directories / @rpath / bare names via plugin_boundary.open.
    const ok_src = try std.fmt.allocPrint(gpa,
        \\#include <stdint.h>
        \\#include <stdio.h>
        \\#include <string.h>
        \\typedef struct {{ const char* ptr; size_t len; }} Str;
        \\typedef struct {{ uint32_t size; uint32_t _pad; Str model_dir; }} OpenHead;
        \\typedef struct {{ uint32_t size; uint32_t vocab_size; uint64_t caps; uint8_t threading; uint8_t _p[3]; uint32_t ctx; uint32_t conc; uint32_t emb; uint32_t eos_len; uint32_t eos[32]; uint8_t name[64]; uint8_t version[32]; uint8_t startup[256]; uint8_t _p1[4]; }} InfoV2;
        \\static int g_dummy_handle = 1;
        \\static char g_marker[512] = {{0}};
        \\static int g_armed = 0;
        \\static void* fake_open(const void* o_raw, InfoV2* info, void* out) {{
        \\    (void)out;
        \\    const OpenHead* o = (const OpenHead*)o_raw;
        \\    if (o && o->model_dir.ptr && o->model_dir.len > 0 && o->model_dir.len < 400) {{
        \\        snprintf(g_marker, sizeof(g_marker), "%.*s/unloaded", (int)o->model_dir.len, o->model_dir.ptr);
        \\        g_armed = 1;
        \\    }}
        \\    if (info) {{
        \\        memset(info, 0, sizeof(*info));
        \\        info->size = sizeof(InfoV2);
        \\        info->vocab_size = 32;
        \\        info->threading = 0;
        \\        info->ctx = 128;
        \\        info->conc = 1;
        \\        memcpy(info->name, "fake-v2", 7);
        \\        memcpy(info->version, "2.0", 3);
        \\    }}
        \\    return &g_dummy_handle;
        \\}}
        \\static void fake_close(void* h) {{ (void)h; }}
        \\static void fake_noop(void) {{}}
        \\__attribute__((destructor)) static void on_unload(void) {{
        \\    if (g_armed && g_marker[0] != 0) {{
        \\        FILE* f = fopen(g_marker, "w");
        \\        if (f) {{ fputs("unloaded", f); fclose(f); }}
        \\    }}
        \\}}
        \\typedef struct {{ uint32_t size; uint32_t version; void* slots[19]; }} FakeEngineV2;
        \\int qs_engine_plugin_init_v2(FakeEngineV2* out, uint32_t cap, uint32_t* written) {{
        \\    if (!out || !written || cap < sizeof(FakeEngineV2)) return -1;
        \\    memset(out, 0, sizeof(*out));
        \\    out->size = {d}u;
        \\    out->version = {d}u;
        \\    out->slots[0] = (void*)fake_noop;
        \\    out->slots[1] = (void*)fake_noop;
        \\    out->slots[2] = (void*)fake_open;
        \\    out->slots[3] = (void*)fake_close;
        \\    out->slots[4] = (void*)fake_noop;
        \\    out->slots[5] = (void*)fake_noop;
        \\    out->slots[6] = NULL;
        \\    out->slots[7] = (void*)fake_noop;
        \\    out->slots[8] = (void*)fake_noop;
        \\    *written = sizeof(FakeEngineV2);
        \\    return 0;
        \\}}
    , .{ @sizeOf(qe.Engine), qe.version });
    defer gpa.free(ok_src);

    const ok_out = try std.fmt.allocPrint(gpa, "libfake_ok_engine{s}", .{suffix});
    defer gpa.free(ok_out);
    const ok_path = try cc_helper.compileFakeEngineDylib(gpa, &tmp, root, "fake_ok_engine.c", ok_out, ok_src);
    defer gpa.free(ok_path);

    // 3. #896 exception: external comparison plugin exporting ONLY `mlx_serve_engine_v1` loads via
    //    the single-owner copy-out compatibility reader, validates every slot via acceptCode,
    //    copies Info/Verdict/Stats/Event into host memory immediately (even when plugin poisons
    //    its buffers on close), and delivers a full streaming round-trip.
    const v1_compat_src = try std.fmt.allocPrint(gpa,
        \\#include <stdint.h>
        \\#include <stddef.h>
        \\#include <string.h>
        \\typedef struct {{ const char* ptr; size_t len; }} Str;
        \\typedef struct {{ const uint32_t* ptr; size_t len; }} SpanU32;
        \\typedef struct {{ uint8_t code; Str why; }} VerdictV1;
        \\typedef struct {{ uint32_t size; Str name; Str version; uint64_t caps; uint8_t threading; uint32_t ctx; uint32_t conc; uint32_t emb; SpanU32 eos; Str startup; uint32_t vocab; }} InfoV1;
        \\typedef struct {{ uint32_t size; uint64_t rounds; uint64_t drafted; uint64_t accepted; uint64_t prefill_ns; uint64_t decode_ns; Str spec_mode; Str telemetry_json; }} StatsV1;
        \\typedef struct {{
        \\    uint32_t size; uint8_t kind; uint32_t cached; SpanU32 tokens;
        \\    struct {{ const void* ptr; size_t len; }} logprobs;
        \\    uint8_t reason; const StatsV1* stats; VerdictV1 verdict;
        \\    uint32_t prompt_tokens;
        \\    struct {{ const void* ptr; size_t len; }} prompt_logprobs;
        \\    uint32_t constraint_at; uint32_t constraint_offset; Str finish_details;
        \\    uint64_t loop_trim_start; uint64_t refused_needed; uint64_t refused_available;
        \\    SpanU32 codes; struct {{ const float* ptr; size_t len; }} samples; uint32_t sample_rate;
        \\}} EventV1;
        \\typedef struct {{ void* ctx; uint8_t (*event)(void* ctx, uint64_t id, const EventV1* ev); }} SinkV1;
        \\static int g_handle = 7;
        \\static char g_name[32] = "default-mlx-v1";
        \\static char g_ver[16] = "0.33.0";
        \\static char g_startup[32] = "v1-startup";
        \\static uint32_t g_eos[2] = {{ 2, 3 }};
        \\static int fake_probe(Str a, Str b, VerdictV1* out) {{ (void)a; (void)b; if (out) {{ out->code = 0; out->why.ptr = NULL; out->why.len = 0; }} return 1; }}
        \\static VerdictV1 fake_load_bytes(const void* o, uint64_t* bytes) {{ (void)o; if (bytes) *bytes = 0; VerdictV1 v = {{0, {{NULL, 0}}}}; return v; }}
        \\static void* fake_open(const void* o, InfoV1* info, VerdictV1* out) {{
        \\    (void)o;
        \\    if (info) {{
        \\        memset(info, 0, sizeof(*info));
        \\        info->size = sizeof(InfoV1);
        \\        info->name.ptr = g_name; info->name.len = strlen(g_name);
        \\        info->version.ptr = g_ver; info->version.len = strlen(g_ver);
        \\        info->threading = 0;
        \\        info->ctx = 256;
        \\        info->conc = 1;
        \\        info->eos.ptr = g_eos; info->eos.len = 2;
        \\        info->startup.ptr = g_startup; info->startup.len = strlen(g_startup);
        \\        info->vocab = 64;
        \\    }}
        \\    if (out) {{ out->code = 0; out->why.ptr = NULL; out->why.len = 0; }}
        \\    return &g_handle;
        \\}}
        \\static void fake_close(void* h) {{
        \\    (void)h;
        \\    /* Poison plugin buffers to prove host copied everything out at open/event time. */
        \\    memset(g_name, 'Z', sizeof(g_name) - 1);
        \\    memset(g_startup, 'Z', sizeof(g_startup) - 1);
        \\}}
        \\static VerdictV1 fake_submit(void* h, uint64_t id, const void* r, SinkV1 sink) {{
        \\    (void)h; (void)r;
        \\    EventV1 pre; memset(&pre, 0, sizeof(pre)); pre.size = sizeof(pre); pre.kind = 0; pre.prompt_tokens = 3;
        \\    sink.event(sink.ctx, id, &pre);
        \\    uint32_t toks[2] = {{ 200, 203 }};
        \\    EventV1 tev; memset(&tev, 0, sizeof(tev)); tev.size = sizeof(tev); tev.kind = 1;
        \\    tev.tokens.ptr = toks; tev.tokens.len = 2;
        \\    sink.event(sink.ctx, id, &tev);
        \\    char sm[16] = "v1-spec";
        \\    StatsV1 st; memset(&st, 0, sizeof(st)); st.size = sizeof(st); st.rounds = 2; st.drafted = 4; st.accepted = 3;
        \\    st.spec_mode.ptr = sm; st.spec_mode.len = 7;
        \\    EventV1 fin; memset(&fin, 0, sizeof(fin)); fin.size = sizeof(fin); fin.kind = 2; fin.reason = 0; fin.stats = &st;
        \\    sink.event(sink.ctx, id, &fin);
        \\    memset(sm, 'X', 7);
        \\    VerdictV1 ok = {{0, {{NULL, 0}}}};
        \\    return ok;
        \\}}
        \\static void fake_cancel(void* h, uint64_t id) {{ (void)h; (void)id; }}
        \\static void fake_status(void* h, void* out) {{ (void)h; (void)out; }}
        \\static void fake_memory(void* h, void* out) {{ (void)h; (void)out; }}
        \\typedef struct {{ uint32_t size; uint32_t version; void* slots[20]; }} EngineV1;
        \\const EngineV1 mlx_serve_engine_v1 = {{
        \\    .size = {d}u,
        \\    .version = 1u,
        \\    .slots = {{
        \\        (void*)fake_probe,
        \\        (void*)fake_load_bytes,
        \\        (void*)fake_open,
        \\        (void*)fake_close,
        \\        (void*)fake_submit,
        \\        (void*)fake_cancel,
        \\        NULL,
        \\        (void*)fake_status,
        \\        (void*)fake_memory,
        \\    }},
        \\}};
    , .{@sizeOf(qe.v1.Engine)});
    defer gpa.free(v1_compat_src);
    const v1_compat_out = try std.fmt.allocPrint(gpa, "libfake_mlx_v1_compat{s}", .{suffix});
    defer gpa.free(v1_compat_out);
    const v1_compat_path = try cc_helper.compileFakeEngineDylib(gpa, &tmp, root, "fake_mlx_v1_compat.c", v1_compat_out, v1_compat_src);
    defer gpa.free(v1_compat_path);

    var v1_host = try qs.EngineHost.openDynamic(gpa, v1_compat_path, .{ .model_dir = ok_dir }, 0, &verdict);
    try std.testing.expectEqual(@as(u32, 1), v1_host.abiVersion());
    try std.testing.expectEqualStrings("default-mlx-v1", v1_host.info.nameSlice());
    try std.testing.expectEqualStrings("0.33.0", v1_host.info.versionSlice());
    try std.testing.expectEqualStrings("v1-startup", v1_host.info.startupSlice());
    try std.testing.expectEqualSlices(u32, &.{ 2, 3 }, v1_host.info.eosSlice());
    // Run a streaming request through the v1 copy-out bridge and verify tokens + deep-copied stats.
    var bridge = qs.RequestBridge.init(std.testing.io, null);
    const prompt_v1 = [_]u32{ 1, 2, 3 };
    const req_v1: qe.Request = .{ .prompt = qe.span(u32, &prompt_v1), .max_tokens = 4 };
    const sv1 = v1_host.submit(1, &req_v1, bridge.sink());
    try std.testing.expect(sv1.isOk());
    const p1 = bridge.next();
    try std.testing.expectEqual(@as(u32, 200), p1.token.ev.token_id);
    const p2 = bridge.next();
    try std.testing.expectEqual(@as(u32, 203), p2.token.ev.token_id);
    const p3 = bridge.next();
    try std.testing.expectEqual(qe.Reason.stop, p3.finished.reason);
    try std.testing.expectEqualStrings("v1-spec", p3.finished.stats.specMode());
    try std.testing.expectEqual(@as(u64, 4), p3.finished.stats.drafted);
    try std.testing.expectEqual(@as(u64, 3), p3.finished.stats.accepted);
    // Keep a value copy of host.info before closing (which poisons plugin static strings).
    const copied_info = v1_host.info;
    v1_host.close();
    try std.testing.expectEqualStrings("default-mlx-v1", copied_info.nameSlice());
    try std.testing.expectEqualStrings("v1-startup", copied_info.startupSlice());

    // A malformed `mlx_serve_engine_v1` with a data pointer slot MUST be refused by acceptCode.
    const v1_bad_slot_src = try std.fmt.allocPrint(gpa,
        \\#include <stdint.h>
        \\#include <stddef.h>
        \\static unsigned char g_bad_v1_data[64] = {{0x99}};
        \\static void fake_noop(void) {{}}
        \\typedef struct {{ uint32_t size; uint32_t version; void* slots[20]; }} EngineV1;
        \\const EngineV1 mlx_serve_engine_v1 = {{
        \\    .size = {d}u,
        \\    .version = 1u,
        \\    .slots = {{
        \\        (void*)fake_noop,
        \\        (void*)fake_noop,
        \\        (void*)g_bad_v1_data,
        \\        (void*)fake_noop,
        \\        (void*)fake_noop,
        \\        (void*)fake_noop,
        \\        NULL,
        \\        (void*)fake_noop,
        \\        (void*)fake_noop,
        \\    }},
        \\}};
    , .{@sizeOf(qe.v1.Engine)});
    defer gpa.free(v1_bad_slot_src);
    const v1_bad_out = try std.fmt.allocPrint(gpa, "libfake_mlx_v1_badslot{s}", .{suffix});
    defer gpa.free(v1_bad_out);
    const v1_bad_path = try cc_helper.compileFakeEngineDylib(gpa, &tmp, root, "fake_mlx_v1_badslot.c", v1_bad_out, v1_bad_slot_src);
    defer gpa.free(v1_bad_path);
    try std.testing.expectError(
        error.InvalidEngineAbi,
        qs.EngineHost.openDynamic(gpa, v1_bad_path, .{ .model_dir = ok_dir }, 0, &verdict),
    );

    // fsopen.checkLoadable preflight must refuse FIFOs (non-blocking), directories, @rpath, and
    // bare library names (no '/') with EngineLoadFailed BEFORE dlopen (on unpatched main,
    // bare "libSystem.B.dylib" reaches dlopen and returns EngineSymbolNotFound instead).
    const fifo_rel = try std.fmt.allocPrint(gpa, "libfake_fifo{s}", .{suffix});
    defer gpa.free(fifo_rel);
    const fifo_path = try std.fmt.allocPrintSentinel(gpa, "{s}/{s}", .{ root, fifo_rel }, 0);
    defer gpa.free(fifo_path);
    const mkfifo_fn = struct {
        extern "c" fn mkfifo(path: [*:0]const u8, mode: std.c.mode_t) c_int;
    }.mkfifo;
    try std.testing.expectEqual(@as(c_int, 0), mkfifo_fn(fifo_path.ptr, 0o600));
    try std.testing.expectError(error.EngineLoadFailed, qs.EngineHost.openDynamic(gpa, fifo_path, .{ .model_dir = ok_dir }, 0, null));
    try std.testing.expectError(error.EngineLoadFailed, qs.EngineHost.openDynamic(gpa, ok_dir, .{ .model_dir = ok_dir }, 0, null));
    try std.testing.expectError(error.EngineLoadFailed, qs.EngineHost.openDynamic(gpa, "@rpath/libfake.dylib", .{ .model_dir = ok_dir }, 0, null));
    if (builtin.os.tag == .macos) {
        try std.testing.expectError(error.EngineLoadFailed, qs.EngineHost.openDynamic(gpa, "libSystem.B.dylib", .{ .model_dir = ok_dir }, 0, null));
    }

    // Real regular path loads cleanly, and host.close() does NOT unload the library.
    var host = try qs.EngineHost.openDynamic(gpa, ok_path, .{ .model_dir = ok_dir }, 0, null);
    host.close();
    try std.testing.expectError(error.FileNotFound, tmp.dir.access(std.testing.io, "ok_dir/unloaded", .{}));
}

test "quickserve (#962): sendRawHttp checkAllAllocationFailures has no leak" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;

    var fake: FakeEngineState = .{ .gpa = gpa, .io = io, .initial_mode = .normal };
    g_fake_state = &fake;
    defer g_fake_state = null;

    var host = try qs.EngineHost.open(gpa, &fake_engine_table, .{
        .model_dir = "synthetic-model",
        .served_model_name = "test-model",
    }, 1700000000, null);
    defer host.close();

    var tok = makeMockTokenizerFor(&fake);
    defer tok.deinit();

    var srv = try qs.HttpServer.bind(gpa, io, &host, &tok, .{
        .host = "127.0.0.1",
        .port = 0,
        .max_body_bytes = 2048,
        .diag_sink = &g_quiet_sink,
    });
    const port = srv.boundPort();
    const srv_thread = try std.Thread.spawn(.{}, qs.HttpServer.serve, .{&srv});
    defer {
        srv.stop();
        srv_thread.join();
        srv.deinit();
    }

    const Scenario = struct {
        fn run(alloc: Allocator, io_arg: std.Io, p: u16) !void {
            var r = try sendRawHttp(alloc, io_arg, p, "GET", "/health", null, null);
            r.deinit(alloc);
        }
    };
    try std.testing.checkAllAllocationFailures(gpa, Scenario.run, .{ io, port });
}

test "http: /v1/chat/completions maps tools presence to ChatTemplate has_tools" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;

    var fake: FakeEngineState = .{ .gpa = gpa, .io = io, .initial_mode = .normal };
    g_fake_state = &fake;
    defer g_fake_state = null;

    var host = try qs.EngineHost.open(gpa, &fake_engine_table, .{
        .model_dir = "m",
        .served_model_name = "chat-tools-model",
    }, 1700000000, null);
    defer host.close();

    var tok = makeMockTokenizerFor(&fake);
    defer tok.deinit();
    const chat_tpl = makeMockChatTemplate(&fake);

    var srv = try qs.HttpServer.bind(gpa, io, &host, &tok, .{
        .host = "127.0.0.1",
        .port = 0,
        .chat_template = .{ .available = &chat_tpl },
        .diag_sink = &g_quiet_sink,
    });
    const port = srv.boundPort();
    const srv_thread = try std.Thread.spawn(.{}, qs.HttpServer.serve, .{&srv});
    defer {
        srv.stop();
        srv_thread.join();
        srv.deinit();
    }

    const cases = [_]struct {
        body: []const u8,
        want_has_tools: bool,
    }{
        .{
            .body = "{\"model\":\"chat-tools-model\",\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"tools\":[{\"type\":\"function\",\"function\":{\"name\":\"get_weather\"}}]}",
            .want_has_tools = true,
        },
        .{
            .body = "{\"model\":\"chat-tools-model\",\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"tools\":[]}",
            .want_has_tools = false,
        },
        .{
            .body = "{\"model\":\"chat-tools-model\",\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"tools\":null}",
            .want_has_tools = false,
        },
        .{
            .body = "{\"model\":\"chat-tools-model\",\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}",
            .want_has_tools = false,
        },
    };

    for (cases) |c| {
        fake.mu.lockUncancelable(io);
        fake.last_render_has_tools = null;
        fake.mu.unlock(io);

        var r = try sendRawHttp(gpa, io, port, "POST", "/v1/chat/completions", c.body, null);
        defer r.deinit(gpa);
        try std.testing.expectEqual(@as(u16, 200), r.status);

        fake.mu.lockUncancelable(io);
        const got = fake.last_render_has_tools;
        fake.mu.unlock(io);
        try std.testing.expectEqual(@as(?bool, c.want_has_tools), got);
    }
}

comptime {
    _ = @import("recipe_tests.zig");
    _ = @import("bench_tests.zig");
    _ = @import("kl_eval_tests.zig");
    _ = @import("engine_options_tests.zig");
}

// ── qsrv Basic Diagnostics (Startup Report & Per-Request Line) Tests ────────

const CaptureLogBuf = struct {
    gpa: Allocator,
    buf: std.ArrayList(u8) = .empty,

    fn writeCb(ctx: ?*anyopaque, bytes: []const u8) void {
        const self: *CaptureLogBuf = @ptrCast(@alignCast(ctx.?));
        self.buf.appendSlice(self.gpa, bytes) catch {};
    }

    fn sink(self: *CaptureLogBuf) qs.diag.LogSink {
        return .{
            .write_ctx = @ptrCast(self),
            .write_fn = writeCb,
        };
    }

    fn deinit(self: *CaptureLogBuf) void {
        self.buf.deinit(self.gpa);
    }
};

const StepClock = struct {
    times: []const i128,
    idx: std.atomic.Value(usize) = .init(0),

    fn nowNs(ctx: ?*anyopaque, _: std.Io) i128 {
        const self: *StepClock = @ptrCast(@alignCast(ctx.?));
        const i = self.idx.fetchAdd(1, .monotonic);
        if (i < self.times.len) return self.times[i];
        return self.times[self.times.len - 1];
    }

    fn clock(self: *StepClock) qs.diag.Clock {
        return .{
            .ctx = @ptrCast(self),
            .now_ns_fn = nowNs,
        };
    }
};

test "diag: columns math, edge cases (-), copyTruncated (~), startup report, and macOS footprint" {
    const gpa = std.testing.allocator;

    // 1. copyTruncated: short/exact copies whole; overflow marks final byte with '~';
    //    partial overlaps in both directions copy safely via `@memmove` (#918).
    {
        var buf: [8]u8 = undefined;
        try std.testing.expectEqualStrings("hello", qs.diag.copyTruncated(&buf, "hello"));
        try std.testing.expectEqualStrings("12345678", qs.diag.copyTruncated(&buf, "12345678"));
        try std.testing.expectEqualStrings("1234567~", qs.diag.copyTruncated(&buf, "1234567890"));

        // Forward partial overlap (`dst < src`): src = buf[1..6] -> dst = buf[0..8].
        @memcpy(buf[0..8], "abcdefgh");
        try std.testing.expectEqualStrings("bcdef", qs.diag.copyTruncated(&buf, buf[1..6]));

        // Backward partial overlap (`dst > src`): src = buf[0..5] -> dst = buf[1..8].
        @memcpy(buf[0..8], "abcdefgh");
        try std.testing.expectEqualStrings("abcde", qs.diag.copyTruncated(buf[1..8], buf[0..5]));

        // Partial overlap + truncation (`src.len > dst.len`).
        @memcpy(buf[0..8], "abcdefgh");
        try std.testing.expectEqualStrings("bcd~", qs.diag.copyTruncated(buf[0..4], buf[1..7]));
    }

    // 1b. CapturedStats.capture respects `Stats.size` guard for `spec_mode` (Mutant M5).
    {
        const short_stats: qe.Stats = .{
            .size = @offsetOf(qe.Stats, "spec_mode"),
            .rounds = 5,
            .drafted = 10,
            .accepted = 8,
            .prefill_ns = 100,
            .decode_ns = 200,
            .spec_mode = qe.encodeStrTrunc(qe.MAX_SPEC_MODE_BYTES, "dflash2"),
        };
        const cap = qs.diag.CapturedStats.capture(short_stats);
        try std.testing.expect(cap.present);
        try std.testing.expectEqual(@as(u64, 5), cap.rounds);
        try std.testing.expectEqual(@as(u64, 10), cap.drafted);
        try std.testing.expectEqual(@as(u64, 8), cap.accepted);
        try std.testing.expectEqualStrings("none", cap.specMode());
    }

    // 2. Known times + Stats -> exact six columns and all keys in request line,
    //    AND deep copy through RequestBridge.sink().event(.finished) when engine mutates Stats right after callback.
    {
        var raw_stats: qe.Stats = .{
            .rounds = 42,
            .drafted = 100,
            .accepted = 47,
            .prefill_ns = 123,
            .decode_ns = 456,
            .spec_mode = qe.encodeStrTrunc(qe.MAX_SPEC_MODE_BYTES, "speculative"),
        };
        var bridge = qs.RequestBridge.init(std.testing.io, null);
        const s = bridge.sink();
        const fin_ev: qe.Event = .{
            .kind = .finished,
            .reason = .length,
            .prompt_tokens = 1000,
            .has_stats = 1,
            .stats = raw_stats,
        };
        _ = s.event(s.ctx, 7, &fin_ev);
        // Engine immediately overwrites its Stats struct after callback returns.
        raw_stats.rounds = 9999;
        raw_stats.drafted = 1;
        raw_stats.accepted = 0;

        const term = bridge.waitFinished();
        try std.testing.expectEqualStrings("speculative", term.stats.specMode());
        try std.testing.expectEqual(@as(u64, 42), term.stats.rounds);
        try std.testing.expectEqual(@as(u64, 100), term.stats.drafted);
        try std.testing.expectEqual(@as(u64, 47), term.stats.accepted);

        var aw: std.Io.Writer.Allocating = .init(gpa);
        defer aw.deinit();
        try qs.diag.formatRequestLine(&aw.writer, .{
            .id = 7,
            .route = .chat,
            .stream = true,
            .prompt_tokens = term.prompt_tokens,
            .cached_tokens = 0,
            .completion_tokens = 11,
            .finish = .length,
            .t_start_ns = 1_000_000_000,
            .t_first_ns = 3_000_000_000, // ttft_s = 2.00 -> prefill_tok_s = 500.0
            .t_last_ns = 5_000_000_000, // decode = (11-1)/2.0 = 5.00, wall_s = 4.00
            .t_end_ns = 5_500_000_000,
            .stats = term.stats,
            .peak_bytes = 123456789,
        });
        try std.testing.expectEqualStrings(
            "qsrv: req id=7 route=chat stream=1 prompt_tokens=1000 cached_tokens=0 completion_tokens=11 finish=length ttft_s=2.00 prefill_tok_s=500.0 decode_tok_s=5.00 wall_s=4.00 spec_mode=speculative rounds=42 drafted=100 accepted=47 hit_pct=47.00 peak_bytes=123456789 running=0 waiting=0\n",
            aw.written(),
        );
    }

    // 3. Edge cases: drafted=0 / null stats -> hit_pct=-; 1 token -> decode_tok_s=-; cached_tokens>0 -> prefill_tok_s=-; peak_bytes=null -> -.
    {
        var aw: std.Io.Writer.Allocating = .init(gpa);
        defer aw.deinit();
        try qs.diag.formatRequestLine(&aw.writer, .{
            .id = 2,
            .route = .completions,
            .stream = false,
            .prompt_tokens = 50,
            .cached_tokens = 10,
            .completion_tokens = 1,
            .finish = .stop,
            .t_start_ns = 0,
            .t_first_ns = 500_000_000,
            .t_last_ns = 500_000_000,
            .t_end_ns = 600_000_000,
            .stats = .{},
            .peak_bytes = null,
        });
        try std.testing.expectEqualStrings(
            "qsrv: req id=2 route=completions stream=0 prompt_tokens=50 cached_tokens=10 completion_tokens=1 finish=stop ttft_s=0.50 prefill_tok_s=- decode_tok_s=- wall_s=0.50 spec_mode=none rounds=0 drafted=0 accepted=0 hit_pct=- peak_bytes=- running=0 waiting=0\n",
            aw.written(),
        );
    }

    // 4. 40-byte spec_mode prints cut with '~' at byte 32.
    {
        const long_mode = "0123456789012345678901234567890123456789"; // 40 bytes
        const raw_stats: qe.Stats = .{ .rounds = 1, .drafted = 0, .accepted = 0, .spec_mode = qe.encodeStrTrunc(qe.MAX_SPEC_MODE_BYTES, long_mode) };
        const cap = qs.diag.CapturedStats.capture(raw_stats);
        try std.testing.expectEqual(@as(usize, 32), cap.specMode().len);
        try std.testing.expectEqual(@as(u8, '~'), cap.specMode()[31]);
        try std.testing.expectEqualStrings("0123456789012345678901234567890~", cap.specMode());
    }

    // 5. Startup report formatting, key=value sanitization (spaces in model_dir), & listening ready line.
    {
        var aw: std.Io.Writer.Allocating = .init(gpa);
        defer aw.deinit();
        try qs.diag.formatStartupReport(&aw.writer, .{
            .engine = "/path/libengine.dylib",
            .sha256_hex = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef",
            .abi_version = 1,
            .name = "demo",
            .version = "1.0",
            .model_dir = "/models/my demo",
            .context_window = 32768,
            .max_concurrent = 4,
            .max_connections = 1024,
            .caps = .{ .drafts = true, .logprobs = true },
            .load_s = 1.25,
            .footprint_bytes = 4096,
            .tool_calls = "off (unknown template)",
            .engine_says = "loaded\tok\nnext",
        });
        try qs.diag.formatListeningLine(&aw.writer, "127.0.0.1", 8080);
        try std.testing.expect(std.mem.indexOf(u8, aw.written(), "qsrv: start engine=/path/libengine.dylib sha256=0123456789abcdef") != null);
        try std.testing.expect(std.mem.indexOf(u8, aw.written(), "qsrv: start model=/models/my_demo context=32768 max_concurrent=4 max_connections=1024 caps=logprobs,drafts\n") != null);
        try std.testing.expect(std.mem.indexOf(u8, aw.written(), "qsrv: start load_s=1.25 footprint_bytes=4096\n") != null);
        try std.testing.expect(std.mem.indexOf(u8, aw.written(), "qsrv: start tool_calls=off (unknown template)\n") != null);
        try std.testing.expect(std.mem.indexOf(u8, aw.written(), "qsrv: start engine_says=loaded ok next\n") != null);
        try std.testing.expect(std.mem.indexOf(u8, aw.written(), "qsrv: start listening=127.0.0.1:8080\n") != null);
    }

    // 5b. Startup timing breakdown line and per-request timing suffix.
    {
        var aw: std.Io.Writer.Allocating = .init(gpa);
        defer aw.deinit();
        try qs.diag.formatStartupTimingLine(&aw.writer, .{
            .device_ms = 12.34,
            .recipe_ms = 1.50,
            .model_ms = 0.25,
            .tok_ms = 45.67,
            .tpl_ms = 2.10,
            .dlopen_ms = 9.80,
            .open_ms = 2710.00,
            .sha_ms = 18.40,
            .bind_ms = 0.30,
            .ready_ms = 2800.36,
        });
        try std.testing.expectEqualStrings(
            "qsrv: start timing device_ms=12.34 recipe_ms=1.50 model_ms=0.25 tok_ms=45.67 tpl_ms=2.10 dlopen_ms=9.80 open_ms=2710.00 sha_ms=18.40 bind_ms=0.30 ready_ms=2800.36\n",
            aw.written(),
        );
    }
    {
        var aw: std.Io.Writer.Allocating = .init(gpa);
        defer aw.deinit();
        try qs.diag.formatRequestLine(&aw.writer, .{
            .id = 1,
            .route = .chat,
            .stream = true,
            .prompt_tokens = 131,
            .cached_tokens = 0,
            .completion_tokens = 2,
            .finish = .length,
            .t_start_ns = 1_000_000_000,
            .t_first_ns = 1_060_000_000,
            .t_last_ns = 1_065_000_000,
            .t_end_ns = 1_066_000_000,
            .stats = .{},
            .peak_bytes = 4096,
            .timing = .{
                .body_ms = 0.40,
                .parse_ms = 0.15,
                .template_ms = 0.85,
                .tok_ms = 1.20,
                .submit_ms = 0.10,
                .engine_ttft_ms = 57.30,
            },
        });
        try std.testing.expectEqualStrings(
            "qsrv: req id=1 route=chat stream=1 prompt_tokens=131 cached_tokens=0 completion_tokens=2 finish=length ttft_s=0.06 prefill_tok_s=2183.3 decode_tok_s=200.00 wall_s=0.07 spec_mode=none rounds=0 drafted=0 accepted=0 hit_pct=- peak_bytes=4096 running=0 waiting=0 body_ms=0.40 parse_ms=0.15 template_ms=0.85 tok_ms=1.20 submit_ms=0.10 engine_ttft_ms=57.30\n",
            aw.written(),
        );
    }

    // 6. macOS and Linux footprint readers return live non-zero current & lifetime peak bytes.
    if (builtin.os.tag == .macos or builtin.os.tag == .linux) {
        const fp = qs.diag.readFootprint();
        try std.testing.expect(fp.current_bytes != null and fp.current_bytes.? > 0);
        try std.testing.expect(fp.peak_bytes != null and fp.peak_bytes.? >= fp.current_bytes.?);
    }

    // 7. Linux /proc/self/status parser handles VmRSS/VmHWM, CRLF, missing/malformed units, and overflow.
    {
        const sample =
            "Name:\tqsrv\n" ++
            "VmPeak:\t 524288 kB\n" ++
            "VmHWM:\t 131072 kB\r\n" ++
            "VmRSS:\t  65536 kB\n" ++
            "Threads:\t4\n";
        const fp = qs.diag.parseProcStatusFootprint(sample);
        try std.testing.expectEqual(@as(?u64, 65536 * 1024), fp.current_bytes);
        try std.testing.expectEqual(@as(?u64, 131072 * 1024), fp.peak_bytes);

        const partial = "VmRSS:\t1024 kB\n";
        const fp_partial = qs.diag.parseProcStatusFootprint(partial);
        try std.testing.expectEqual(@as(?u64, 1024 * 1024), fp_partial.current_bytes);
        try std.testing.expectEqual(@as(?u64, null), fp_partial.peak_bytes);

        const bad = "VmRSS:\t1024 MB\nVmHWM:\t999999999999999999999 kB\n";
        const fp_bad = qs.diag.parseProcStatusFootprint(bad);
        try std.testing.expectEqual(@as(?u64, null), fp_bad.current_bytes);
        try std.testing.expectEqual(@as(?u64, null), fp_bad.peak_bytes);

        const empty = qs.diag.parseProcStatusFootprint("");
        try std.testing.expectEqual(@as(?u64, null), empty.current_bytes);
        try std.testing.expectEqual(@as(?u64, null), empty.peak_bytes);
    }
}

test "diag: 600-byte open refusal prints whole, 5000-byte refusal prints cut with '~', and D7 open-only info logs" {
    const gpa = std.testing.allocator;

    const LogCapture = struct {
        var open_info_seen: std.atomic.Value(u32) = .init(0);
        var post_info_seen: std.atomic.Value(u32) = .init(0);
        var post_warn_seen: std.atomic.Value(u32) = .init(0);
        var saved_host: ?*const qe.Host = null;
        var refuse_msg: []const u8 = "";

        fn logCb(level: u8, msg: []const u8) void {
            if (level < 2 and std.mem.eql(u8, msg, "during-open-info")) {
                _ = open_info_seen.fetchAdd(1, .monotonic);
            } else if (level < 2 and std.mem.eql(u8, msg, "after-open-info")) {
                _ = post_info_seen.fetchAdd(1, .monotonic);
            } else if (level >= 2 and std.mem.eql(u8, msg, "after-open-warn")) {
                _ = post_warn_seen.fetchAdd(1, .monotonic);
            }
        }

        fn openRefuse(o: *const qe.Open, _: *qe.Info, out: *qe.Verdict) callconv(.c) ?*anyopaque {
            const lm = qe.LogMsg.from(1, "during-open-info");
            o.host.log(o.host.ctx, &lm);
            out.* = qe.Verdict.named(.failed, refuse_msg);
            return null;
        }

        fn openOk(o: *const qe.Open, info: *qe.Info, out: *qe.Verdict) callconv(.c) ?*anyopaque {
            saved_host = o.host;
            const lm = qe.LogMsg.from(1, "during-open-info");
            o.host.log(o.host.ctx, &lm);
            info.* = .{
                .name = qe.encodeStrTrunc(qe.MAX_INFO_NAME_BYTES, "log-test"),
                .version = qe.encodeStrTrunc(qe.MAX_INFO_VERSION_BYTES, "1.0"),
                .caps = .{},
                .threading = .own_thread,
                .context_window = 128,
                .max_concurrent = 1,
                .embedding_dims = 0,
                .vocab_size = 16,
            };
            out.* = qe.Verdict.ok;
            return @ptrCast(&saved_host);
        }
        fn closeNoop(_: *anyopaque) callconv(.c) void {}
    };

    // 1. 600-byte refusal preserved whole (larger than old 512B cap).
    const msg600 = try gpa.alloc(u8, 600);
    defer gpa.free(msg600);
    @memset(msg600, 'A');
    LogCapture.refuse_msg = msg600;
    var tbl_refuse = fake_engine_table;
    tbl_refuse.open = LogCapture.openRefuse;
    var v600: qe.Verdict = .{};
    try std.testing.expectError(error.EngineOpenFailed, qs.EngineHost.open(gpa, &tbl_refuse, .{ .model_dir = "m", .log_fn = LogCapture.logCb }, 0, &v600));
    try std.testing.expectEqualStrings(msg600, v600.whySlice());

    // 2. 5000-byte refusal cut at 4096 bytes with trailing '~'.
    const msg5000 = try gpa.alloc(u8, 5000);
    defer gpa.free(msg5000);
    @memset(msg5000, 'B');
    LogCapture.refuse_msg = msg5000;
    var v5000: qe.Verdict = .{};
    try std.testing.expectError(error.EngineOpenFailed, qs.EngineHost.open(gpa, &tbl_refuse, .{ .model_dir = "m", .log_fn = LogCapture.logCb }, 0, &v5000));
    const why5000 = v5000.whySlice();
    try std.testing.expectEqual(@as(usize, qs.engine_host.MAX_OPEN_WHY_BYTES), why5000.len);
    try std.testing.expectEqual(@as(u8, '~'), why5000[why5000.len - 1]);

    // 3. D7: info log forwarded during open, suppressed after open; warn still forwarded after open.
    LogCapture.open_info_seen.store(0, .monotonic);
    LogCapture.post_info_seen.store(0, .monotonic);
    LogCapture.post_warn_seen.store(0, .monotonic);
    var tbl_ok = fake_engine_table;
    tbl_ok.open = LogCapture.openOk;
    tbl_ok.close = LogCapture.closeNoop;
    var host = try qs.EngineHost.open(gpa, &tbl_ok, .{ .model_dir = "m", .log_fn = LogCapture.logCb }, 0, null);
    defer host.close();
    const hcb = LogCapture.saved_host.?;
    const lm_info = qe.LogMsg.from(1, "after-open-info");
    const lm_warn = qe.LogMsg.from(2, "after-open-warn");
    hcb.log(hcb.ctx, &lm_info);
    hcb.log(hcb.ctx, &lm_warn);
    try std.testing.expectEqual(@as(u32, 1), LogCapture.open_info_seen.load(.monotonic));
    try std.testing.expectEqual(@as(u32, 0), LogCapture.post_info_seen.load(.monotonic));
    try std.testing.expectEqual(@as(u32, 1), LogCapture.post_warn_seen.load(.monotonic));
}

test "diag: HTTP request lines for stop, failed, overflow, disconnected, pre-submit refusal (no line), Stats overwrite, and concurrent writes" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;

    var fake: FakeEngineState = .{
        .gpa = gpa,
        .io = io,
        .initial_mode = .normal,
        .context_window = 128,
        .vocab_size = 512,
    };
    g_fake_state = &fake;
    defer g_fake_state = null;

    var host = try qs.EngineHost.open(gpa, &fake_engine_table, .{
        .model_dir = "m",
        .served_model_name = "diag-model",
    }, 1700000000, null);
    defer host.close();
    var tok = makeMockTokenizerFor(&fake);
    defer tok.deinit();

    var log_buf: CaptureLogBuf = .{ .gpa = gpa };
    defer log_buf.deinit();
    var diag_sink = log_buf.sink();

    const fixed_fp = struct {
        fn read(_: ?*anyopaque) qs.diag.Footprint {
            return .{ .current_bytes = 1024, .peak_bytes = 2048 };
        }
    };
    var srv = try qs.HttpServer.bind(gpa, io, &host, &tok, .{
        .host = "127.0.0.1",
        .port = 0,
        .diag_footprint = .{ .read_fn = fixed_fp.read },
        .diag_sink = &diag_sink,
    });
    const port = srv.boundPort();
    const srv_thread = try std.Thread.spawn(.{}, qs.HttpServer.serve, .{&srv});
    defer {
        srv.stop();
        srv_thread.join();
        srv.deinit();
    }

    const readLogsLocked = struct {
        fn snapshot(a: Allocator, io_arg: std.Io, sink_ptr: *qs.diag.LogSink, lb: *CaptureLogBuf) ![]u8 {
            sink_ptr.mu.lockUncancelable(io_arg);
            defer sink_ptr.mu.unlock(io_arg);
            return a.dupe(u8, lb.buf.items);
        }
        fn clear(io_arg: std.Io, sink_ptr: *qs.diag.LogSink, lb: *CaptureLogBuf) void {
            sink_ptr.mu.lockUncancelable(io_arg);
            defer sink_ptr.mu.unlock(io_arg);
            lb.buf.clearRetainingCapacity();
        }
        fn waitLine(io_arg: std.Io, sink_ptr: *qs.diag.LogSink, lb: *CaptureLogBuf, want_lines: usize) void {
            var tries: usize = 0;
            while (tries < 200) : (tries += 1) {
                sink_ptr.mu.lockUncancelable(io_arg);
                const count = std.mem.count(u8, lb.buf.items, "\n");
                sink_ptr.mu.unlock(io_arg);
                if (count >= want_lines) return;
                io_arg.sleep(std.Io.Duration.fromMilliseconds(10), .awake) catch {};
            }
        }
    };

    // 1. Request refused before submit (bad model) writes NO line.
    {
        var r = try sendRawHttp(gpa, io, port, "POST", "/v1/completions", "{\"model\":\"wrong\",\"prompt\":\"hi\"}", null);
        defer r.deinit(gpa);
        try std.testing.expectEqual(@as(u16, 404), r.status);
        const snap = try readLogsLocked.snapshot(gpa, io, &diag_sink, &log_buf);
        defer gpa.free(snap);
        try std.testing.expectEqual(@as(usize, 0), snap.len);
    }

    // 2. A matched stop sequence writes one line with finish=stop.
    try fake.setMode(.stop_seq);
    {
        var r = try sendRawHttp(gpa, io, port, "POST", "/v1/completions", "{\"model\":\"diag-model\",\"prompt\":\"hi\",\"stop\":[\"END\"]}", null);
        defer r.deinit(gpa);
        try std.testing.expectEqual(@as(u16, 200), r.status);
        readLogsLocked.waitLine(io, &diag_sink, &log_buf, 1);
        const snap = try readLogsLocked.snapshot(gpa, io, &diag_sink, &log_buf);
        defer gpa.free(snap);
        try std.testing.expect(std.mem.indexOf(u8, snap, "finish=stop") != null);
        try std.testing.expect(std.mem.indexOf(u8, snap, "peak_bytes=2048") != null);
    }

    // 3. Midstream failure writes one line with finish=failed.
    readLogsLocked.clear(io, &diag_sink, &log_buf);
    try fake.setMode(.fail_midstream);
    {
        var r = try sendRawHttp(gpa, io, port, "POST", "/v1/completions", "{\"model\":\"diag-model\",\"prompt\":\"hi\"}", null);
        defer r.deinit(gpa);
        try std.testing.expectEqual(@as(u16, 500), r.status);
        readLogsLocked.waitLine(io, &diag_sink, &log_buf, 1);
        const snap = try readLogsLocked.snapshot(gpa, io, &diag_sink, &log_buf);
        defer gpa.free(snap);
        try std.testing.expect(std.mem.indexOf(u8, snap, "finish=failed") != null);
    }

    // 4. Ring overflow writes one line with finish=overflow.
    readLogsLocked.clear(io, &diag_sink, &log_buf);
    try fake.setMode(.overflow_burst);
    {
        var r = try sendRawHttp(gpa, io, port, "POST", "/v1/completions", "{\"model\":\"diag-model\",\"prompt\":\"hi\"}", null);
        defer r.deinit(gpa);
        try std.testing.expectEqual(@as(u16, 500), r.status);
        readLogsLocked.waitLine(io, &diag_sink, &log_buf, 1);
        const snap = try readLogsLocked.snapshot(gpa, io, &diag_sink, &log_buf);
        defer gpa.free(snap);
        try std.testing.expect(std.mem.indexOf(u8, snap, "finish=overflow") != null);
    }

    // 5. Client disconnect mid-SSE writes one line with finish=disconnected.
    readLogsLocked.clear(io, &diag_sink, &log_buf);
    try fake.setMode(.disconnect_stream);
    {
        const addr = std.Io.net.IpAddress{ .ip4 = .loopback(port) };
        const st = try addr.connect(io, .{ .mode = .stream });
        var wbuf: [512]u8 = undefined;
        var sw = st.writer(io, &wbuf);
        const req_body = "{\"model\":\"diag-model\",\"prompt\":\"hi\",\"stream\":true}";
        try sw.interface.print(
            "POST /v1/completions HTTP/1.1\r\nHost: 127.0.0.1:{d}\r\nContent-Type: application/json\r\nContent-Length: {d}\r\nConnection: close\r\n\r\n{s}",
            .{ port, req_body.len, req_body },
        );
        try sw.interface.flush();
        var rbuf: [512]u8 = undefined;
        var sr = st.reader(io, &rbuf);
        var chunk: [128]u8 = undefined;
        var iov = [_][]u8{&chunk};
        _ = sr.interface.readVec(&iov) catch {};
        st.close(io);
        fake.releaseDisconnect();
        readLogsLocked.waitLine(io, &diag_sink, &log_buf, 1);
        const snap = try readLogsLocked.snapshot(gpa, io, &diag_sink, &log_buf);
        defer gpa.free(snap);
        try std.testing.expect(std.mem.indexOf(u8, snap, "finish=disconnected") != null);
    }

    // 6. Two concurrent requests write two whole non-interleaved lines.
    readLogsLocked.clear(io, &diag_sink, &log_buf);
    try fake.setMode(.normal);
    {
        const Worker = struct {
            gpa: Allocator,
            io: std.Io,
            port: u16,
            ok: std.atomic.Value(bool) = .init(false),
            fn run(self: *@This()) void {
                var r = sendRawHttp(self.gpa, self.io, self.port, "POST", "/v1/completions", "{\"model\":\"diag-model\",\"prompt\":\"hi\"}", null) catch return;
                defer r.deinit(self.gpa);
                if (r.status == 200) self.ok.store(true, .release);
            }
        };
        var w1: Worker = .{ .gpa = gpa, .io = io, .port = port };
        var w2: Worker = .{ .gpa = gpa, .io = io, .port = port };
        const t1 = try std.Thread.spawn(.{}, Worker.run, .{&w1});
        const t2 = try std.Thread.spawn(.{}, Worker.run, .{&w2});
        t1.join();
        t2.join();
        try std.testing.expect(w1.ok.load(.acquire));
        try std.testing.expect(w2.ok.load(.acquire));

        readLogsLocked.waitLine(io, &diag_sink, &log_buf, 2);
        const snap = try readLogsLocked.snapshot(gpa, io, &diag_sink, &log_buf);
        defer gpa.free(snap);

        var line_count: usize = 0;
        var lit = std.mem.splitScalar(u8, snap, '\n');
        while (lit.next()) |ln| {
            if (ln.len == 0) continue;
            try std.testing.expect(std.mem.startsWith(u8, ln, "qsrv: req "));
            try std.testing.expect(std.mem.indexOf(u8, ln, "peak_bytes=2048") != null);
            line_count += 1;
        }
        try std.testing.expectEqual(@as(usize, 2), line_count);
    }
    try fake.expectNoWaitTimeout();
}

test "diag: HTTP StepClock verifies exact ttft_s/prefill_tok_s/decode_tok_s/wall_s on non-stream and streamed completion" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;

    var fake: FakeEngineState = .{
        .gpa = gpa,
        .io = io,
        .initial_mode = .normal,
        .context_window = 128,
        .vocab_size = 512,
    };
    g_fake_state = &fake;
    defer g_fake_state = null;

    var host = try qs.EngineHost.open(gpa, &fake_engine_table, .{
        .model_dir = "m",
        .served_model_name = "clock-model",
    }, 1700000000, null);
    defer host.close();
    var tok = makeMockTokenizerFor(&fake);
    defer tok.deinit();

    var log_buf: CaptureLogBuf = .{ .gpa = gpa };
    defer log_buf.deinit();
    var diag_sink = log_buf.sink();

    // Ticks per request (4 emitted tokens in `.normal` mode):
    // 0: t_start=1.0s, 1: tok1=3.0s (ttft=2.00s, prefill=10/2.0=5.0),
    // 2: tok2=4.0s, 3: tok3=5.0s, 4: tok4=6.0s (decode=(4-1)/3.0=1.00, wall=5.00s),
    // 5: t_end=6.5s.
    const ticks = [_]i128{
        1_000_000_000,
        3_000_000_000,
        4_000_000_000,
        5_000_000_000,
        6_000_000_000,
        6_500_000_000,
    };
    var step_clock: StepClock = .{ .times = &ticks };

    const fixed_fp = struct {
        fn read(_: ?*anyopaque) qs.diag.Footprint {
            return .{ .current_bytes = 2048, .peak_bytes = 4096 };
        }
    };

    var srv = try qs.HttpServer.bind(gpa, io, &host, &tok, .{
        .host = "127.0.0.1",
        .port = 0,
        .diag_clock = step_clock.clock(),
        .diag_footprint = .{ .read_fn = fixed_fp.read },
        .diag_sink = &diag_sink,
    });
    const port = srv.boundPort();
    const srv_thread = try std.Thread.spawn(.{}, qs.HttpServer.serve, .{&srv});
    defer {
        srv.stop();
        srv_thread.join();
        srv.deinit();
    }

    const waitAndRead = struct {
        fn run(a: Allocator, io_arg: std.Io, sink_ptr: *qs.diag.LogSink, lb: *CaptureLogBuf) ![]u8 {
            var tries: usize = 0;
            while (tries < 200) : (tries += 1) {
                sink_ptr.mu.lockUncancelable(io_arg);
                const has_nl = std.mem.indexOfScalar(u8, lb.buf.items, '\n') != null;
                if (has_nl) {
                    const out = try a.dupe(u8, lb.buf.items);
                    lb.buf.clearRetainingCapacity();
                    sink_ptr.mu.unlock(io_arg);
                    return out;
                }
                sink_ptr.mu.unlock(io_arg);
                io_arg.sleep(std.Io.Duration.fromMilliseconds(10), .awake) catch {};
            }
            return a.dupe(u8, "");
        }
    };

    // 1. Non-streaming completion: exact timing columns + finish=stop.
    {
        var r = try sendRawHttp(
            gpa,
            io,
            port,
            "POST",
            "/v1/completions",
            "{\"model\":\"clock-model\",\"prompt\":\"abcdefghij\",\"stream\":false}",
            null,
        );
        defer r.deinit(gpa);
        try std.testing.expectEqual(@as(u16, 200), r.status);
        const line = try waitAndRead.run(gpa, io, &diag_sink, &log_buf);
        defer gpa.free(line);
        try std.testing.expect(std.mem.indexOf(u8, line, "route=completions stream=0 prompt_tokens=10 cached_tokens=0 completion_tokens=4 finish=stop ttft_s=2.00 prefill_tok_s=5.0 decode_tok_s=1.00 wall_s=5.00") != null);
        try std.testing.expect(std.mem.indexOf(u8, line, "peak_bytes=4096") != null);
    }

    // 2. Streaming completion to completion (kills Mutant M7): exact timing columns + finish=stop.
    step_clock.idx.store(0, .monotonic);
    {
        var r = try sendRawHttp(
            gpa,
            io,
            port,
            "POST",
            "/v1/completions",
            "{\"model\":\"clock-model\",\"prompt\":\"abcdefghij\",\"stream\":true}",
            null,
        );
        defer r.deinit(gpa);
        try std.testing.expectEqual(@as(u16, 200), r.status);
        const line = try waitAndRead.run(gpa, io, &diag_sink, &log_buf);
        defer gpa.free(line);
        try std.testing.expect(std.mem.indexOf(u8, line, "route=completions stream=1 prompt_tokens=10 cached_tokens=0 completion_tokens=4 finish=stop ttft_s=2.00 prefill_tok_s=5.0 decode_tok_s=1.00 wall_s=5.00") != null);
        try std.testing.expect(std.mem.indexOf(u8, line, "peak_bytes=4096") != null);
    }
}

test "diag: server-side decode errors log finish=failed (never disconnected) for both streamed and non-streamed requests" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;

    var fake: FakeEngineState = .{
        .gpa = gpa,
        .io = io,
        .initial_mode = .normal,
        .context_window = 128,
        .vocab_size = 512,
    };
    g_fake_state = &fake;
    defer g_fake_state = null;

    var host = try qs.EngineHost.open(gpa, &fake_engine_table, .{
        .model_dir = "m",
        .served_model_name = "err-model",
    }, 1700000000, null);
    defer host.close();

    const waitAndRead = struct {
        fn run(a: Allocator, io_arg: std.Io, sink_ptr: *qs.diag.LogSink, lb: *CaptureLogBuf) ![]u8 {
            var tries: usize = 0;
            while (tries < 200) : (tries += 1) {
                sink_ptr.mu.lockUncancelable(io_arg);
                const has_nl = std.mem.indexOfScalar(u8, lb.buf.items, '\n') != null;
                if (has_nl) {
                    const out = try a.dupe(u8, lb.buf.items);
                    lb.buf.clearRetainingCapacity();
                    sink_ptr.mu.unlock(io_arg);
                    return out;
                }
                sink_ptr.mu.unlock(io_arg);
                io_arg.sleep(std.Io.Duration.fromMilliseconds(10), .awake) catch {};
            }
            return a.dupe(u8, "");
        }
    };

    // 1. Streamed request whose token decode step fails must log finish=failed (NOT disconnected).
    {
        const failStep = struct {
            fn step(_: ?*anyopaque, _: u32) qs.TokenizerError!?[]const u8 {
                return error.DecodeFailed;
            }
        };
        var tok = qs.Tokenizer.initMock(.{
            .encode_fn = mockEncode,
            .token_bytes_fn = mockTokenBytes,
            .decode_step_fn = failStep.step,
        });
        defer tok.deinit();

        var log_buf: CaptureLogBuf = .{ .gpa = gpa };
        defer log_buf.deinit();
        var diag_sink = log_buf.sink();

        var srv = try qs.HttpServer.bind(gpa, io, &host, &tok, .{
            .host = "127.0.0.1",
            .port = 0,
            .diag_sink = &diag_sink,
        });
        const port = srv.boundPort();
        const srv_thread = try std.Thread.spawn(.{}, qs.HttpServer.serve, .{&srv});
        defer {
            srv.stop();
            srv_thread.join();
            srv.deinit();
        }

        var r = sendRawHttp(
            gpa,
            io,
            port,
            "POST",
            "/v1/completions",
            "{\"model\":\"err-model\",\"prompt\":\"hi\",\"stream\":true}",
            null,
        ) catch null;
        if (r) |*resp| resp.deinit(gpa);

        const line = try waitAndRead.run(gpa, io, &diag_sink, &log_buf);
        defer gpa.free(line);
        try std.testing.expect(std.mem.indexOf(u8, line, "stream=1") != null);
        try std.testing.expect(std.mem.indexOf(u8, line, "finish=failed") != null);
        try std.testing.expect(std.mem.indexOf(u8, line, "finish=disconnected") == null);
    }

    // 2. Non-streamed request whose decode stream init fails must return 500 and log finish=failed.
    {
        var tok = qs.Tokenizer.initMock(.{
            .encode_fn = mockEncode,
            .token_bytes_fn = mockTokenBytes,
            .new_decode_stream_err = error.DecodeFailed,
        });
        defer tok.deinit();

        var log_buf: CaptureLogBuf = .{ .gpa = gpa };
        defer log_buf.deinit();
        var diag_sink = log_buf.sink();

        var srv = try qs.HttpServer.bind(gpa, io, &host, &tok, .{
            .host = "127.0.0.1",
            .port = 0,
            .diag_sink = &diag_sink,
        });
        const port = srv.boundPort();
        const srv_thread = try std.Thread.spawn(.{}, qs.HttpServer.serve, .{&srv});
        defer {
            srv.stop();
            srv_thread.join();
            srv.deinit();
        }

        var r = try sendRawHttp(
            gpa,
            io,
            port,
            "POST",
            "/v1/completions",
            "{\"model\":\"err-model\",\"prompt\":\"hi\",\"stream\":false}",
            null,
        );
        defer r.deinit(gpa);
        try std.testing.expectEqual(@as(u16, 500), r.status);

        const line = try waitAndRead.run(gpa, io, &diag_sink, &log_buf);
        defer gpa.free(line);
        try std.testing.expect(std.mem.indexOf(u8, line, "stream=0") != null);
        try std.testing.expect(std.mem.indexOf(u8, line, "finish=failed") != null);
        try std.testing.expect(std.mem.indexOf(u8, line, "finish=disconnected") == null);
    }
}

// ── `qsrv bench` Tests (PR 2) ───────────────────────────────────────────────

test "cli: parseCommand dispatches qsrv bench flags and rejects missing/HTTP-only flags" {
    const ok = try qs.cli.parseCommand(&.{
        "bench",
        "--model",
        "/models/qwen",
        "--prompts",
        "/tmp/wl",
        "--json",
        "/tmp/out.json",
        "--sampling",
        "{\"temperature\":0.6}",
        "--engine",
        "/engines/libq.dylib",
        "--context",
        "16384",
        "--max-concurrent",
        "2",
        "--memory-budget-mb",
        "8192",
        "--engine-options",
        "{\"draft\":true}",
        "--defaults",
        "{\"temperature\":0}",
        "--recipe",
        "fast",
        "--variant",
        "int8",
        "--max-body-bytes",
        "2097152",
        "--chat-template",
        "/tpl/chat.jinja",
        "--use-generation-config",
    });
    try std.testing.expect(ok == .bench);
    try std.testing.expectEqualStrings("/models/qwen", ok.bench.serve.model_dir);
    try std.testing.expectEqualStrings("/tmp/wl", ok.bench.prompts_dir.?);
    try std.testing.expectEqualStrings("/tmp/out.json", ok.bench.json_path.?);
    try std.testing.expectEqualStrings("{\"temperature\":0.6}", ok.bench.sampling.?);
    try std.testing.expectEqualStrings("/engines/libq.dylib", ok.bench.serve.engine);
    try std.testing.expectEqual(@as(u32, 16384), ok.bench.serve.context);
    try std.testing.expect(ok.bench.serve.context_set);
    try std.testing.expectEqual(@as(u32, 2), ok.bench.serve.max_concurrent);
    try std.testing.expect(ok.bench.serve.max_concurrent_set);
    try std.testing.expectEqual(@as(?u64, 8192), ok.bench.serve.memory_budget_mb);
    try std.testing.expectEqual(@as(usize, 2097152), ok.bench.serve.max_body_bytes);
    try std.testing.expect(ok.bench.serve.use_generation_config);

    // The bench-only flags: duplicates and empty values refused, unknown on serve; the old flags are gone.
    try std.testing.expectError(error.DuplicateFlag, qs.cli.parseCommand(&.{ "bench", "--prompts", "/a", "--prompts", "/b" }));
    try std.testing.expectError(error.DuplicateFlag, qs.cli.parseCommand(&.{ "bench", "--json", "a", "--json", "b" }));
    try std.testing.expectError(error.InvalidValue, qs.cli.parseCommand(&.{ "bench", "--sampling", "" }));
    try std.testing.expectError(error.MissingValue, qs.cli.parseCommand(&.{ "bench", "--prompts" }));
    try std.testing.expectError(error.UnknownFlag, qs.cli.parseCommand(&.{ "--model", "/m", "--prompts", "/w" }));
    try std.testing.expectError(error.UnknownFlag, qs.cli.parseCommand(&.{ "bench", "--workloads", "/w" }));
    // The harness ports: --runs, --guard-gib, --valid-require, --valid-forbid, --drafter (bench only, each once).
    const ported = try qs.cli.parseCommand(&.{ "bench", "--runs", "r", "--guard-gib", "400", "--valid-require", "^a", "--valid-forbid", "b$", "--drafter", "mtp" });
    try std.testing.expectEqualStrings("r", ported.bench.runs_dir.?);
    try std.testing.expectEqual(@as(?u64, 400), ported.bench.guard_gib);
    try std.testing.expectEqualStrings("^a", ported.bench.valid_require.?);
    try std.testing.expectEqualStrings("b$", ported.bench.valid_forbid.?);
    try std.testing.expectEqual(.mtp, ported.bench.drafter.?);
    const builtin_drafts = try qs.cli.parseCommand(&.{ "bench", "--drafter", "speculative" });
    try std.testing.expectEqual(.speculative, builtin_drafts.bench.drafter.?);
    try std.testing.expectError(error.InvalidValue, qs.cli.parseCommand(&.{ "bench", "--drafter", "eagle" }));
    try std.testing.expectError(error.InvalidValue, qs.cli.parseCommand(&.{ "bench", "--guard-gib", "0" }));
    try std.testing.expectError(error.DuplicateFlag, qs.cli.parseCommand(&.{ "bench", "--drafter", "none", "--drafter", "mtp" }));
    try std.testing.expectError(error.UnknownFlag, qs.cli.parseCommand(&.{ "--model", "/m", "--drafter", "mtp" }));
    const flags_only = try qs.cli.benchServerFlags(std.testing.allocator, &.{ "--model", "/m", "--drafter", "mtp", "--runs", "r", "--guard-gib", "4" });
    defer std.testing.allocator.free(flags_only);
    try std.testing.expectEqual(@as(usize, 2), flags_only.len);
    try std.testing.expectError(error.UnknownFlag, qs.cli.parseCommand(&.{ "bench", "--warmup", "full" }));

    // Each run's server child gets every flag except the bench-only ones, in order.
    const flags = try qs.cli.benchServerFlags(std.testing.allocator, &.{ "--model", "/m", "--prompts", "/w", "--json", "o.json", "--context", "8192", "--sampling", "{}", "--use-generation-config" });
    defer std.testing.allocator.free(flags);
    try std.testing.expectEqual(@as(usize, 5), flags.len);
    try std.testing.expectEqualStrings("--model", flags[0]);
    try std.testing.expectEqualStrings("/m", flags[1]);
    try std.testing.expectEqualStrings("--context", flags[2]);
    try std.testing.expectEqualStrings("8192", flags[3]);
    try std.testing.expectEqualStrings("--use-generation-config", flags[4]);

    // Every serve flag that `qsrv bench` passes on parses identically under both (single parser).
    const shared_flags = [_][]const u8{
        "--model",
        "/models/qwen",
        "--engine",
        "/engines/libq.dylib",
        "--context",
        "16384",
        "--max-concurrent",
        "2",
        "--memory-budget-mb",
        "8192",
        "--engine-options",
        "{\"draft\":true}",
        "--defaults",
        "{\"temperature\":0}",
        "--recipe",
        "fast",
        "--variant",
        "int8",
        "--max-body-bytes",
        "2097152",
        "--chat-template",
        "/tpl/chat.jinja",
        "--use-generation-config",
    };
    const serve_cmd = try qs.cli.parseCommand(&shared_flags);
    try std.testing.expect(serve_cmd == .serve);
    try std.testing.expectEqualDeep(serve_cmd.serve, ok.bench.serve);

    // Also verify --chat-template-variant parses identically under serve and bench.
    const serve_var = try qs.cli.parseCommand(&.{ "--model", "/m", "--chat-template-variant", "tool_use" });
    const bench_var = try qs.cli.parseCommand(&.{ "bench", "--model", "/m", "--chat-template-variant", "tool_use" });
    try std.testing.expectEqualDeep(serve_var.serve, bench_var.bench.serve);

    // Help works without any flag.
    const help = try qs.cli.parseCommand(&.{ "bench", "--help" });
    try std.testing.expect(help == .bench and help.bench.help);

    // No flag is required: the built-in prompts, bench.json and greedy are the defaults.
    const bare = try qs.cli.parseCommand(&.{"bench"});
    try std.testing.expect(bare == .bench and bare.bench.prompts_dir == null and bare.bench.json_path == null and bare.bench.sampling == null);
    try std.testing.expectError(error.ConflictingFlags, qs.cli.parseCommand(&.{
        "bench", "--model", "/m", "--chat-template", "a", "--chat-template-variant", "b",
    }));

    // HTTP-only flags rejected on `qsrv bench`: each run's child gets its own loopback port.
    try std.testing.expectError(error.UnknownFlag, qs.cli.parseCommand(&.{ "bench", "--model", "/m", "--port", "8080" }));
    try std.testing.expectError(error.UnknownFlag, qs.cli.parseCommand(&.{ "bench", "--model", "/m", "--host", "0.0.0.0" }));
    // Each run's server serves under the harness's name "qsrv", which every request names.
    try std.testing.expectError(error.UnknownFlag, qs.cli.parseCommand(&.{ "bench", "--model", "/m", "--served-model-name", "x" }));
    try std.testing.expectError(error.UnknownFlag, qs.cli.parseCommand(&.{ "bench", "--model", "/m", "--api-key", "k" }));
    try std.testing.expectError(error.UnknownFlag, qs.cli.parseCommand(&.{ "bench", "--model", "/m", "--max-connections", "4" }));
}

fn sha256HexForTest(bytes: []const u8) [64]u8 {
    var digest: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(bytes, &digest, .{});
    return std.fmt.bytesToHex(digest, .lower);
}

test "bench.loadWorkloads: enforces SHA256SUMS, missing files and path safety" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const dir_path = try tmp.dir.realPathFileAlloc(io, ".", gpa);
    defer gpa.free(dir_path);

    const body_ok = "{\"model\":\"fake-llm\",\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"temperature\":0,\"max_tokens\":8}\n";
    const sum_ok = sha256HexForTest(body_ok);
    const body_hot = "{\"model\":\"fake-llm\",\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"temperature\":1,\"max_tokens\":8}\n";
    const sum_hot = sha256HexForTest(body_hot);
    const body_no_temp = "{\"model\":\"fake-llm\",\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"max_tokens\":8}\n";
    const sum_no_temp = sha256HexForTest(body_no_temp);

    try tmp.dir.writeFile(io, .{ .sub_path = "p01.json", .data = body_ok });
    try tmp.dir.writeFile(io, .{ .sub_path = "hot.json", .data = body_hot });
    try tmp.dir.writeFile(io, .{ .sub_path = "notemp.json", .data = body_no_temp });

    // 1. Valid order.txt + SHA256SUMS (supports comments, blank lines, and `*` binary marker).
    const sums_valid = try std.fmt.allocPrint(gpa, "# comment\n{s}  p01.json\n{s} *hot.json\n{s}  notemp.json\n", .{
        sum_ok[0..],
        sum_hot[0..],
        sum_no_temp[0..],
    });
    defer gpa.free(sums_valid);
    try tmp.dir.writeFile(io, .{ .sub_path = "SHA256SUMS", .data = sums_valid });
    try tmp.dir.writeFile(io, .{ .sub_path = "order.txt", .data = "# order\np01.json\n" });

    var diag_msg: qs.bench.LoadDiagnostic = .{};
    var ws = try qs.bench.loadWorkloads(gpa, dir_path, 1024 * 1024, &diag_msg);
    defer ws.deinit(gpa);
    try std.testing.expectEqual(@as(usize, 1), ws.items.len);
    try std.testing.expectEqualStrings("p01.json", ws.items[0].filename);
    try std.testing.expectEqualStrings("p01", ws.items[0].prompt_id);
    try std.testing.expectEqualStrings(body_ok, ws.items[0].body);

    // 2-3. A prompt's own sampling fields are accepted: the request rewrite drops them (bench_stream.buildRequestBody).
    try tmp.dir.writeFile(io, .{ .sub_path = "order.txt", .data = "hot.json\nnotemp.json\n" });
    var ws_hot = try qs.bench.loadWorkloads(gpa, dir_path, 1024 * 1024, &diag_msg);
    defer ws_hot.deinit(gpa);
    try std.testing.expectEqual(@as(usize, 2), ws_hot.items.len);

    // 4. Wrong SHA-256 checksum fails closed.
    const bad_sums = "0000000000000000000000000000000000000000000000000000000000000000  p01.json\n";
    try tmp.dir.writeFile(io, .{ .sub_path = "SHA256SUMS", .data = bad_sums });
    try tmp.dir.writeFile(io, .{ .sub_path = "order.txt", .data = "p01.json\n" });
    try std.testing.expectError(error.ChecksumMismatch, qs.bench.loadWorkloads(gpa, dir_path, 1024 * 1024, &diag_msg));

    // 5. Missing workload file fails closed.
    const missing_sums = try std.fmt.allocPrint(gpa, "{s}  missing.json\n", .{sum_ok[0..]});
    defer gpa.free(missing_sums);
    try tmp.dir.writeFile(io, .{ .sub_path = "SHA256SUMS", .data = missing_sums });
    try tmp.dir.writeFile(io, .{ .sub_path = "order.txt", .data = "missing.json\n" });
    try std.testing.expectError(error.MissingWorkloadFile, qs.bench.loadWorkloads(gpa, dir_path, 1024 * 1024, &diag_msg));

    // 6. Missing checksum entry fails closed.
    try tmp.dir.writeFile(io, .{ .sub_path = "SHA256SUMS", .data = "" });
    try tmp.dir.writeFile(io, .{ .sub_path = "order.txt", .data = "p01.json\n" });
    try std.testing.expectError(error.MissingChecksum, qs.bench.loadWorkloads(gpa, dir_path, 1024 * 1024, &diag_msg));

    // 7. Path traversal filename in order.txt fails closed.
    try tmp.dir.writeFile(io, .{ .sub_path = "order.txt", .data = "../p01.json\n" });
    try std.testing.expectError(error.InvalidWorkloadFilename, qs.bench.loadWorkloads(gpa, dir_path, 1024 * 1024, &diag_msg));

    // 8. Empty order.txt fails closed.
    try tmp.dir.writeFile(io, .{ .sub_path = "order.txt", .data = "# empty\n\n" });
    try std.testing.expectError(error.EmptyOrderFile, qs.bench.loadWorkloads(gpa, dir_path, 1024 * 1024, &diag_msg));
}

test "quickserve.constants: USAGE, defaults, top_logprobs cap, and bound error messages stay in sync with owner constants" {
    const gpa = std.testing.allocator;

    // 1. CLI defaults and USAGE text match owner constants.
    const cli_defaults: qs.cli.CliArgs = .{};
    const show_defaults: qs.cli.RecipeShowArgs = .{};
    const srv_defaults: qs.http_server.ServerConfig = .{};
    try std.testing.expectEqualStrings(qs.cli.DEFAULT_ENGINE, cli_defaults.engine);
    try std.testing.expectEqualStrings(qs.cli.DEFAULT_ENGINE, show_defaults.engine);
    try std.testing.expectEqualStrings(qs.http_server.DEFAULT_HOST, cli_defaults.host);
    try std.testing.expectEqualStrings(qs.http_server.DEFAULT_HOST, srv_defaults.host);
    try std.testing.expectEqual(qs.http_server.DEFAULT_PORT, cli_defaults.port);
    try std.testing.expectEqual(qs.http_server.DEFAULT_PORT, srv_defaults.port);
    try std.testing.expectEqual(qs.http_server.DEFAULT_MAX_CONNECTIONS, cli_defaults.max_connections);
    try std.testing.expectEqual(qs.http_server.DEFAULT_MAX_BODY_BYTES, cli_defaults.max_body_bytes);

    const expect_snippets = [_][]const u8{
        std.fmt.comptimePrint("(default: {s}, greedy)", .{qs.bench.GREEDY_SAMPLING}),
        std.fmt.comptimePrint("'{s}' (default)", .{qs.cli.DEFAULT_ENGINE}),
        std.fmt.comptimePrint("(default: {s})", .{qs.http_server.DEFAULT_HOST}),
        std.fmt.comptimePrint("(default: {d})", .{qs.http_server.DEFAULT_PORT}),
        std.fmt.comptimePrint("(default: at least {d}", .{qs.http_server.DEFAULT_MAX_CONNECTIONS}),
        std.fmt.comptimePrint("(default: {d})", .{qs.http_server.DEFAULT_MAX_BODY_BYTES}),
    };
    for (expect_snippets) |snippet| {
        try std.testing.expect(std.mem.indexOf(u8, qs.cli.USAGE, snippet) != null);
    }

    // 2. stream_bridge.MAX_TOP_LOGPROBS reads single owner chat_completions.MAX_CHAT_TOP_LOGPROBS.
    try std.testing.expectEqual(@as(usize, qs.chat_completions.MAX_CHAT_TOP_LOGPROBS), qs.stream_bridge.MAX_TOP_LOGPROBS);

    // 3. Bound error messages reflect owner constants.
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const aa = arena.allocator();

    const chat_bad_type = try qs.chat_completions.parseChatRequest(
        aa,
        "{\"model\":\"m\",\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"logprobs\":true,\"top_logprobs\":\"bad\"}",
        "m",
        1024,
        .{},
    );
    try std.testing.expectEqualStrings(
        std.fmt.comptimePrint("'top_logprobs' must be an integer in [0, {d}]", .{qs.chat_completions.MAX_CHAT_TOP_LOGPROBS}),
        chat_bad_type.err.message,
    );

    const chat_too_high = try qs.chat_completions.parseChatRequest(
        aa,
        std.fmt.comptimePrint(
            "{{\"model\":\"m\",\"messages\":[{{\"role\":\"user\",\"content\":\"hi\"}}],\"logprobs\":true,\"top_logprobs\":{d}}}",
            .{@as(u32, qs.chat_completions.MAX_CHAT_TOP_LOGPROBS) + 1},
        ),
        "m",
        1024,
        .{},
    );
    try std.testing.expectEqualStrings(
        std.fmt.comptimePrint("'top_logprobs' must be <= {d}", .{qs.chat_completions.MAX_CHAT_TOP_LOGPROBS}),
        chat_too_high.err.message,
    );

    const comp_bad_type = try qs.openai.parseCompletionRequest(
        aa,
        "{\"model\":\"m\",\"prompt\":\"hi\",\"logprobs\":\"bad\"}",
        "m",
        1024,
        .{},
    );
    try std.testing.expectEqualStrings(
        std.fmt.comptimePrint("'logprobs' must be an integer in [0, {d}]", .{qs.openai.MAX_COMPLETION_LOGPROBS}),
        comp_bad_type.err.message,
    );

    const comp_too_high = try qs.openai.parseCompletionRequest(
        aa,
        std.fmt.comptimePrint(
            "{{\"model\":\"m\",\"prompt\":\"hi\",\"logprobs\":{d}}}",
            .{@as(u32, qs.openai.MAX_COMPLETION_LOGPROBS) + 1},
        ),
        "m",
        1024,
        .{},
    );
    try std.testing.expectEqualStrings(
        std.fmt.comptimePrint("'logprobs' must be <= {d}", .{qs.openai.MAX_COMPLETION_LOGPROBS}),
        comp_too_high.err.message,
    );

    const rep_too_high = try qs.openai.parseCompletionRequest(
        aa,
        std.fmt.comptimePrint(
            "{{\"model\":\"m\",\"prompt\":\"hi\",\"repetition_penalty\":{d}}}",
            .{@as(u32, @intFromFloat(qs.openai.MAX_REPETITION_PENALTY)) + 1},
        ),
        "m",
        1024,
        .{},
    );
    try std.testing.expectEqualStrings(
        std.fmt.comptimePrint("'repetition_penalty' must be in (0, {d}]", .{@as(u32, @intFromFloat(qs.openai.MAX_REPETITION_PENALTY))}),
        rep_too_high.err.message,
    );
}

test "#1413: overflow_burst passes 100/100 under forced slow engine and 100/100 under forced slow reader" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;

    const Case = struct {
        burst_delay_ns: u64,
        reader_delay_ns: u64,
    };
    const cases = [_]Case{
        // Forced slow engine (delay between burst chunks): fails on main, must pass 100/100 here.
        .{ .burst_delay_ns = 100_000, .reader_delay_ns = 0 },
        // Forced slow reader (delay inside onReaderTokenBytes): must also pass 100/100 here.
        .{ .burst_delay_ns = 0, .reader_delay_ns = 200_000 },
    };

    for (cases) |c| {
        var fake: FakeEngineState = .{
            .gpa = gpa,
            .io = io,
            .initial_mode = .overflow_burst,
            .context_window = 4096,
            .burst_write_delay_ns = c.burst_delay_ns,
            .reader_delay_ns = c.reader_delay_ns,
        };
        g_fake_state = &fake;
        defer g_fake_state = null;

        var host = try qs.EngineHost.open(gpa, &fake_engine_table, .{
            .model_dir = "m",
            .served_model_name = "stress-ovf",
        }, 1700000000, null);
        defer host.close();
        var tok = makeMockTokenizerFor(&fake);
        defer tok.deinit();

        var srv = try qs.HttpServer.bind(gpa, io, &host, &tok, .{
            .host = "127.0.0.1",
            .port = 0,
            .diag_sink = &g_quiet_sink,
        });
        const port = srv.boundPort();
        const srv_thread = try std.Thread.spawn(.{}, qs.HttpServer.serve, .{&srv});
        defer {
            srv.stop();
            srv_thread.join();
            srv.deinit();
        }

        for (0..100) |iter| {
            if (iter % 2 == 0) {
                var r = try sendRawHttp(gpa, io, port, "POST", "/v1/completions", "{\"model\":\"stress-ovf\",\"prompt\":\"go\",\"max_tokens\":2000}", null);
                defer r.deinit(gpa);
                try std.testing.expectEqual(@as(u16, 500), r.status);
                try std.testing.expect(std.mem.indexOf(u8, r.body, "stream_overflow") != null);
            } else {
                var r = try sendRawHttp(gpa, io, port, "POST", "/v1/completions", "{\"model\":\"stress-ovf\",\"prompt\":\"go\",\"max_tokens\":2000,\"stream\":true}", null);
                defer r.deinit(gpa);
                try std.testing.expectEqual(@as(u16, 200), r.status);
                try std.testing.expect(std.mem.indexOf(u8, r.body, "\"finish_reason\":\"error\"") != null);
                try std.testing.expect(std.mem.indexOf(u8, r.body, "\"finish_reason\":\"stop\"") == null);
            }
        }
        try fake.expectNoWaitTimeout();
    }
}

test "#1413: FakeEngineState.setMode blocks until active worker job is idle" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;

    var fake: FakeEngineState = .{
        .gpa = gpa,
        .io = io,
        .initial_mode = .hold_until_cancel,
        .context_window = 128,
        .vocab_size = 512,
    };
    g_fake_state = &fake;
    defer g_fake_state = null;

    var host = try qs.EngineHost.open(gpa, &fake_engine_table, .{ .model_dir = "m" }, 1700000000, null);
    defer host.close();

    const prompt = [_]u32{ 10, 20 };
    var gen = switch (qs.openai.ActiveGeneration.start(io, gpa, gpa, &host, null, &prompt, 32, .{}, 0, .{})) {
        .ok => |g| g,
        .err => return error.TestUnexpectedResult,
    };
    defer gen.deinit();

    // Pop the initial token emitted by `.hold_until_cancel` so we know the worker is active in `runJob`.
    switch (gen.bridge.next()) {
        .token => {},
        .finished, .client_disconnected => return error.TestUnexpectedResult,
    }

    const Setter = struct {
        st: *FakeEngineState,
        done: std.atomic.Value(bool) = .init(false),
        failed: std.atomic.Value(bool) = .init(false),
        fn run(self: *@This()) void {
            self.st.setMode(.normal) catch {
                self.failed.store(true, .release);
            };
            self.done.store(true, .release);
        }
    };
    var setter: Setter = .{ .st = &fake };
    const t = try std.Thread.spawn(.{}, Setter.run, .{&setter});

    // Wait until `setMode` enters its idle wait while the job is still running.
    // A mutant removing the idle wait finishes `setMode` immediately (`done == true` and `set_mode_waiters == 0`).
    var observed_waiting = false;
    {
        fake.mu.lockUncancelable(io);
        defer fake.mu.unlock(io);
        const deadline = fake.makeDeadline();
        while (fake.order.set_mode_waiters == 0 and !setter.done.load(.acquire)) {
            if (!fake.waitCondLocked(deadline, "test setMode: wait for waiter registration")) break;
        }
        observed_waiting = fake.order.set_mode_waiters > 0 and !setter.done.load(.acquire);
    }
    try std.testing.expect(observed_waiting);
    try std.testing.expectEqual(FakeEngineMode.hold_until_cancel, fake.currentMode());

    // Cancelling and draining the active job lets `workerMain` become idle and unblocks `setMode`.
    _ = gen.cancelAndDrain();
    t.join();
    try std.testing.expect(!setter.failed.load(.acquire));
    try std.testing.expect(setter.done.load(.acquire));
    try std.testing.expectEqual(FakeEngineMode.normal, fake.currentMode());
    try fake.expectNoWaitTimeout();
}

test "#1413: source gate forbids bare mode mutations outside FakeEngineState.setMode" {
    const src = @embedFile("tests.zig");
    const forbidden = [_][]const u8{
        "fake." ++ "mode =",
        "st." ++ "mode =",
        "fake." ++ "initial_mode =",
        "st." ++ "initial_mode =",
    };
    for (forbidden) |pat| {
        try std.testing.expect(std.mem.indexOf(u8, src, pat) == null);
    }
    // Active-mode assignment may appear ONLY twice in this file: `fakeOpen` and `setMode`.
    const active_pat = ".active_" ++ "mode =";
    var count: usize = 0;
    var pos: usize = 0;
    while (std.mem.indexOfPos(u8, src, pos, active_pat)) |idx| {
        count += 1;
        pos = idx + active_pat.len;
    }
    try std.testing.expectEqual(@as(usize, 2), count);
}

test "#1028: EngineHost.open refuses over-budget model via load_bytes BEFORE calling table.open" {
    const gpa = std.testing.allocator;

    const Spy = struct {
        var open_calls: usize = 0;

        fn probe(_: qe.Str, _: qe.Str, out: *qe.Verdict) callconv(.c) bool {
            out.* = qe.Verdict.ok;
            return true;
        }
        fn loadBytes(_: *const qe.Open, bytes: *u64) callconv(.c) qe.Verdict {
            bytes.* = 16 * 1024 * 1024;
            return qe.Verdict.ok;
        }
        fn open(_: *const qe.Open, _: *qe.Info, out: *qe.Verdict) callconv(.c) ?*anyopaque {
            open_calls += 1;
            out.* = qe.Verdict.refuse(.failed, "should not be reached");
            return null;
        }
        fn close(_: *anyopaque) callconv(.c) void {}
        fn submit(_: *anyopaque, _: u64, _: *const qe.Request, _: qe.Sink) callconv(.c) qe.Verdict {
            return qe.Verdict.ok;
        }
        fn cancel(_: *anyopaque, _: u64) callconv(.c) void {}
        fn status(_: *anyopaque, out: *qe.Status) callconv(.c) void {
            out.* = .{};
        }
        fn memory(_: *anyopaque, out: *qe.Memory) callconv(.c) void {
            out.* = .{};
        }
        fn reportJson(_: *anyopaque, _: qe.Report, _: ?[*]u8, _: usize) callconv(.c) usize {
            return 0;
        }
        fn trim(_: *anyopaque, _: u64) callconv(.c) u64 {
            return 0;
        }

        const table: qe.Engine = .{
            .size = @sizeOf(qe.Engine),
            .version = qe.version,
            .probe = probe,
            .load_bytes = loadBytes,
            .open = open,
            .close = close,
            .submit = submit,
            .cancel = cancel,
            .step = null,
            .status = status,
            .memory = memory,
            .report_json = reportJson,
            .trim = trim,
            .media_rows = null,
            .embed = null,
            .decide = null,
            .tokenize = null,
            .token_bytes = null,
            .chat_template = null,
            .render = null,
            .context_for = null,
        };
    };
    Spy.open_calls = 0;

    var v: qe.Verdict = .{};
    try std.testing.expectError(
        error.EngineOpenFailed,
        qs.EngineHost.open(gpa, &Spy.table, .{
            .model_dir = "/models/oversized",
            .memory_budget = 8 * 1024 * 1024, // 8 MiB < 16 MiB load_bytes
            .memory_budget_hint = "Use a smaller model.",
        }, 0, &v),
    );
    try std.testing.expectEqual(@as(usize, 0), Spy.open_calls);
    try std.testing.expectEqualStrings("the model needs 0.02 GiB of memory, but the limit is 0.00 GiB. Use a smaller model.", v.whySlice());
}

test "#1869: EngineHost.open closes an engine that reserved more than the budget, its cache included" {
    const gpa = std.testing.allocator;
    const mib = 1024 * 1024;

    const Spy = struct {
        var closes: usize = 0;
        var memory_calls: usize = 0;
        var size_known: bool = true;
        var handle: u8 = 0;

        fn probe(_: qe.Str, _: qe.Str, out: *qe.Verdict) callconv(.c) bool {
            out.* = qe.Verdict.ok;
            return true;
        }
        fn loadBytes(_: *const qe.Open, bytes: *u64) callconv(.c) qe.Verdict {
            if (!size_known) return qe.Verdict.refuse(.failed, "size unknown");
            bytes.* = 4 * mib; // too low: the open engine holds 8 MiB
            return qe.Verdict.ok;
        }
        fn open(_: *const qe.Open, info: *qe.Info, out: *qe.Verdict) callconv(.c) ?*anyopaque {
            info.* = .{ .vocab_size = 256, .context_window = 1024, .max_concurrent = 1, .threading = .own_thread };
            out.* = qe.Verdict.ok;
            return &handle;
        }
        fn close(_: *anyopaque) callconv(.c) void {
            closes += 1;
        }
        fn submit(_: *anyopaque, _: u64, _: *const qe.Request, _: qe.Sink) callconv(.c) qe.Verdict {
            return qe.Verdict.ok;
        }
        fn cancel(_: *anyopaque, _: u64) callconv(.c) void {}
        fn status(_: *anyopaque, out: *qe.Status) callconv(.c) void {
            out.* = .{};
        }
        fn memory(_: *anyopaque, out: *qe.Memory) callconv(.c) void {
            memory_calls += 1;
            out.* = .{ .active = 6 * mib, .cache = 2 * mib, .peak = 8 * mib };
        }
        fn reportJson(_: *anyopaque, _: qe.Report, _: ?[*]u8, _: usize) callconv(.c) usize {
            return 0;
        }
        fn trim(_: *anyopaque, _: u64) callconv(.c) u64 {
            return 0;
        }

        const table: qe.Engine = .{
            .size = @sizeOf(qe.Engine),
            .version = qe.version,
            .probe = probe,
            .load_bytes = loadBytes,
            .open = open,
            .close = close,
            .submit = submit,
            .cancel = cancel,
            .step = null,
            .status = status,
            .memory = memory,
            .report_json = reportJson,
            .trim = trim,
            .media_rows = null,
            .embed = null,
            .decide = null,
            .tokenize = null,
            .token_bytes = null,
            .chat_template = null,
            .render = null,
            .context_for = null,
        };
    };

    // One byte below what the engine holds: refused and closed, also if the engine could not name its size before.
    for ([_]bool{ true, false }) |size_known| {
        Spy.size_known = size_known;
        Spy.closes = 0;
        var v: qe.Verdict = .{};
        try std.testing.expectError(error.EngineOpenFailed, qs.EngineHost.open(gpa, &Spy.table, .{
            .model_dir = "/models/larger-than-it-said",
            .memory_budget = 8 * mib - 1,
        }, 0, &v));
        try std.testing.expectEqual(@as(usize, 1), Spy.closes);
        var msg: qe.quickplan.MessageBuffer = undefined;
        try std.testing.expectEqualStrings(qe.quickplan.overBudget(.after_open, 8 * mib, 8 * mib - 1, &msg).?, v.whySlice());
    }

    // Exactly the budget opens. Without a budget nobody asks. Both also show that a refusal gives the model slot back.
    for ([_]u64{ 8 * mib, 0 }) |budget| {
        Spy.closes = 0;
        Spy.memory_calls = 0;
        var v: qe.Verdict = .{};
        var host = try qs.EngineHost.open(gpa, &Spy.table, .{ .model_dir = "/models/fits", .memory_budget = budget }, 0, &v);
        host.close();
        try std.testing.expect(v.isOk());
        try std.testing.expectEqual(@as(usize, 1), Spy.closes);
        try std.testing.expectEqual(@as(usize, @intFromBool(budget != 0)), Spy.memory_calls);
    }
}

test "#1028: EngineHost.openDynamic narrows qs_ext_set_memory_budget BEFORE table.open and resets on error/close" {
    if (builtin.os.tag != .macos and builtin.os.tag != .linux) return;

    const gpa = std.testing.allocator;
    const suffix = if (builtin.os.tag == .macos) ".dylib" else ".so";

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try std.fmt.allocPrint(gpa, ".zig-cache/tmp/{s}", .{&tmp.sub_path});
    defer gpa.free(root);
    try tmp.dir.createDirPath(std.testing.io, "model");
    const model_dir = try std.fmt.allocPrint(gpa, "{s}/model", .{root});
    defer gpa.free(model_dir);

    const c_src = try std.fmt.allocPrint(gpa,
        \\#include <stdint.h>
        \\#include <stddef.h>
        \\#include <string.h>
        \\typedef struct {{ uint8_t code; uint8_t _p0[3]; uint8_t why[4097]; uint8_t _p1[3]; }} VerdictV2;
        \\typedef struct {{ uint32_t size; uint32_t vocab_size; uint64_t caps; uint8_t threading; uint8_t _p[3]; uint32_t ctx; uint32_t conc; uint32_t emb; uint32_t eos_len; uint32_t eos[32]; uint8_t name[64]; uint8_t version[32]; uint8_t startup[256]; uint8_t _p1[4]; }} InfoV2;
        \\static int g_dummy_handle = 1;
        \\static uint64_t g_cur_budget = 0;
        \\static uint64_t g_seen_in_open = 0;
        \\static uint64_t g_set_calls = 0;
        \\uint64_t qs_ext_set_memory_budget(uint64_t budget) {{
        \\    g_cur_budget = budget;
        \\    g_set_calls += 1;
        \\    return budget;
        \\}}
        \\uint64_t fake_cur_budget(void) {{ return g_cur_budget; }}
        \\uint64_t fake_seen_in_open(void) {{ return g_seen_in_open; }}
        \\uint64_t fake_set_calls(void) {{ return g_set_calls; }}
        \\static VerdictV2 fake_load_bytes(const void* o, uint64_t* out_bytes) {{
        \\    (void)o;
        \\    if (out_bytes) *out_bytes = 0;
        \\    VerdictV2 v; memset(&v, 0, sizeof(v));
        \\    return v;
        \\}}
        \\static void* fake_open(const void* o, InfoV2* info, VerdictV2* out) {{
        \\    (void)o;
        \\    g_seen_in_open = g_cur_budget;
        \\    if (g_cur_budget < (16ull * 1024ull * 1024ull)) {{
        \\        static const char msg[] = "weight alloc exceeds narrowed budget";
        \\        if (out) {{
        \\            memset(out, 0, sizeof(*out));
        \\            out->code = 4;
        \\            memcpy(out->why, msg, sizeof(msg) - 1);
        \\        }}
        \\        return NULL;
        \\    }}
        \\    if (info) {{
        \\        memset(info, 0, sizeof(*info));
        \\        info->size = sizeof(InfoV2);
        \\        info->vocab_size = 32;
        \\        info->threading = 0;
        \\        info->ctx = 128;
        \\        info->conc = 1;
        \\        memcpy(info->name, "budget-v2", 9);
        \\    }}
        \\    return &g_dummy_handle;
        \\}}
        \\static void fake_close(void* h) {{ (void)h; }}
        \\static void fake_noop(void) {{}}
        \\typedef struct {{ uint32_t size; uint32_t version; void* slots[19]; }} FakeEngineV2;
        \\int qs_engine_plugin_init_v2(FakeEngineV2* out, uint32_t cap, uint32_t* written) {{
        \\    if (!out || !written || cap < sizeof(FakeEngineV2)) return -1;
        \\    memset(out, 0, sizeof(*out));
        \\    out->size = {d}u;
        \\    out->version = {d}u;
        \\    out->slots[0] = (void*)fake_noop;
        \\    out->slots[1] = (void*)fake_load_bytes;
        \\    out->slots[2] = (void*)fake_open;
        \\    out->slots[3] = (void*)fake_close;
        \\    out->slots[4] = (void*)fake_noop;
        \\    out->slots[5] = (void*)fake_noop;
        \\    out->slots[6] = NULL;
        \\    out->slots[7] = (void*)fake_noop;
        \\    out->slots[8] = (void*)fake_noop;
        \\    *written = sizeof(FakeEngineV2);
        \\    return 0;
        \\}}
    , .{ @sizeOf(qe.Engine), qe.version });
    defer gpa.free(c_src);

    try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "budget_engine.c", .data = c_src });
    const src_path = try std.fmt.allocPrint(gpa, "{s}/budget_engine.c", .{root});
    defer gpa.free(src_path);
    const lib_path = try std.fmt.allocPrint(gpa, "{s}/libfake_budget_engine{s}", .{ root, suffix });
    defer gpa.free(lib_path);

    const res = try std.process.run(gpa, std.testing.io, .{
        .argv = &.{ "cc", "-shared", "-fPIC", "-O2", src_path, "-o", lib_path },
    });
    defer gpa.free(res.stdout);
    defer gpa.free(res.stderr);
    try std.testing.expect(switch (res.term) {
        .exited => |code| code == 0,
        else => false,
    });

    // 1. Tight budget (8 MiB < 16 MiB): qs_ext_set_memory_budget(8 MiB) runs BEFORE table.open;
    //    table.open refuses and errdefer resets qs_ext_set_memory_budget(0).
    var v: qe.Verdict = .{};
    try std.testing.expectError(
        error.EngineOpenFailed,
        qs.EngineHost.openDynamic(gpa, lib_path, .{
            .model_dir = model_dir,
            .memory_budget = 8 * 1024 * 1024,
        }, 0, &v),
    );
    try std.testing.expect(std.mem.indexOf(u8, v.whySlice(), "narrowed budget") != null);

    var probe_lib = try std.DynLib.open(lib_path);
    const get_cur = probe_lib.lookup(*const fn () callconv(.c) u64, "fake_cur_budget").?;
    const get_seen = probe_lib.lookup(*const fn () callconv(.c) u64, "fake_seen_in_open").?;
    const get_calls = probe_lib.lookup(*const fn () callconv(.c) u64, "fake_set_calls").?;
    try std.testing.expectEqual(@as(u64, 8 * 1024 * 1024), get_seen());
    try std.testing.expectEqual(@as(u64, 0), get_cur());
    try std.testing.expectEqual(@as(u64, 2), get_calls());

    // 2. Fitting budget (16 MiB): openDynamic passes 16 MiB BEFORE table.open, stays armed while
    //    host is open, and host.close() resets budget back to 0.
    var host = try qs.EngineHost.openDynamic(gpa, lib_path, .{
        .model_dir = model_dir,
        .memory_budget = 16 * 1024 * 1024,
    }, 0, &v);
    try std.testing.expectEqual(@as(u64, 16 * 1024 * 1024), get_seen());
    try std.testing.expectEqual(@as(u64, 16 * 1024 * 1024), get_cur());

    // 3. A second model is refused before the setter or the engine's open is called, from the same
    //    library and from another engine, so the first one keeps its budget (#1627).
    const second: qs.engine_host.OpenConfig = .{ .model_dir = model_dir, .memory_budget = 32 * 1024 * 1024 };
    for (0..2) |other_engine| {
        v = .{};
        const res2 = if (other_engine == 0)
            qs.EngineHost.openDynamic(gpa, lib_path, second, 0, &v)
        else
            qs.EngineHost.open(gpa, &fake_engine_table, second, 0, &v);
        if (res2) |h| {
            var opened = h;
            opened.close();
            return error.SecondModelOpened;
        } else |err| try std.testing.expectEqual(error.ModelAlreadyOpen, err);
        try std.testing.expectEqualStrings("this process already runs a model; start another process for the second one", v.whySlice());
    }
    try std.testing.expectEqual(@as(u64, 16 * 1024 * 1024), get_seen());
    try std.testing.expectEqual(@as(u64, 16 * 1024 * 1024), get_cur());
    try std.testing.expectEqual(@as(u64, 3), get_calls());

    host.close();
    try std.testing.expectEqual(@as(u64, 0), get_cur());
    try std.testing.expectEqual(@as(u64, 4), get_calls());

    // 4. After the close the next model opens, with its own budget.
    host = try qs.EngineHost.openDynamic(gpa, lib_path, second, 0, &v);
    try std.testing.expectEqual(@as(u64, 32 * 1024 * 1024), get_seen());
    host.close();
    try std.testing.expectEqual(@as(u64, 0), get_cur());
}

test "recipes.resolveProjectBackend: LegacyLockfile diagnostic names quickpack.lock" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    try tmp.dir.writeFile(io, .{
        .sub_path = "quickpack.yaml",
        .data = "package:\n  name: demo\n  version: 0.1.0\n",
    });
    try tmp.dir.writeFile(io, .{
        .sub_path = "quickpack.lock",
        .data = "version: 4\nsections: {}\n",
    });

    const proj_path = try tmp.dir.realPathFileAlloc(io, ".", gpa);
    defer gpa.free(proj_path);

    var diag_out: qs.recipes.Diagnostic = .{};
    try std.testing.expectError(
        error.LegacyLockfile,
        qs.recipes.resolveProjectBackend(gpa, io, .{
            .project_dir = proj_path,
            .diag = &diag_out,
        }),
    );
    const msg = diag_out.message();
    try std.testing.expect(std.mem.indexOf(u8, msg, "quickpack.lock") != null);
    try std.testing.expect(std.mem.indexOf(u8, msg, "qpk lock") != null);
}

test "recipes.resolveProjectBackend: ManifestMalformed diagnostic names quickpack.yaml (#2077)" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(io, .{ .sub_path = "quickpack.lock", .data = "version: 5\nsections: {}\n" });
    const proj_path = try tmp.dir.realPathFileAlloc(io, ".", gpa);
    defer gpa.free(proj_path);

    for ([_]?[]const u8{ null, "schema: 9\n" }) |yaml| {
        if (yaml) |data| try tmp.dir.writeFile(io, .{ .sub_path = "quickpack.yaml", .data = data });
        var diag_out: qs.recipes.Diagnostic = .{};
        try std.testing.expectError(
            error.ManifestMalformed,
            qs.recipes.resolveProjectBackend(gpa, io, .{ .project_dir = proj_path, .diag = &diag_out }),
        );
        try std.testing.expect(std.mem.indexOf(u8, diag_out.message(), "quickpack.yaml") != null);
    }
}

test "recipes.resolveProjectBackend: bad env endpoint and overlay file name variable and value (#1817)" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const proj_path = try tmp.dir.realPathFileAlloc(io, ".", gpa);
    defer gpa.free(proj_path);

    {
        var diag_out: qs.recipes.Diagnostic = .{};
        try std.testing.expectError(
            error.UnsupportedEndpoint,
            qs.recipes.resolveProjectBackend(gpa, io, .{
                .project_dir = proj_path,
                .env_endpoint = "bogus",
                .probe_options = .{ .overlays = null, .query_metal = false },
                .diag = &diag_out,
            }),
        );
        const msg = diag_out.message();
        try std.testing.expect(std.mem.indexOf(u8, msg, qd.devmatch.endpoint_env_name) != null);
        try std.testing.expect(std.mem.indexOf(u8, msg, "bogus") != null);
        try std.testing.expect(std.mem.indexOf(u8, msg, "metal") != null);
        try std.testing.expect(std.mem.indexOf(u8, msg, "cuda") != null);
        try std.testing.expect(std.mem.indexOf(u8, msg, "cpu") != null);
    }

    {
        var diag_out: qs.recipes.Diagnostic = .{};
        try std.testing.expectError(
            error.FileNotFound,
            qs.recipes.resolveProjectBackend(gpa, io, .{
                .project_dir = proj_path,
                .probe_options = .{ .overlays = .{ .home = null, .env_file = "/nope.yaml" }, .query_metal = false },
                .diag = &diag_out,
            }),
        );
        const msg = diag_out.message();
        try std.testing.expect(std.mem.indexOf(u8, msg, qd.devmatch.quickdevice_file_env_name) != null);
        try std.testing.expect(std.mem.indexOf(u8, msg, "/nope.yaml") != null);
    }
}

test "diag.findSiblingExeAlloc: resolves symlinked Homebrew-style bin dirs and symlinked argv0" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    try tmp.dir.createDirPath(io, "cellar/bin");
    try tmp.dir.createDirPath(io, "brew/bin");
    try tmp.dir.createDirPath(io, "solo/bin");
    try tmp.dir.writeFile(io, .{ .sub_path = "cellar/bin/qsrv", .data = "#!/bin/sh\n" });
    try tmp.dir.writeFile(io, .{ .sub_path = "cellar/bin/qpk", .data = "#!/bin/sh\n" });

    const root = try tmp.dir.realPathFileAlloc(io, ".", gpa);
    defer gpa.free(root);

    const cellar_qsrv = try std.fmt.allocPrint(gpa, "{s}/cellar/bin/qsrv", .{root});
    defer gpa.free(cellar_qsrv);
    const cellar_qpk = try std.fmt.allocPrint(gpa, "{s}/cellar/bin/qpk", .{root});
    defer gpa.free(cellar_qpk);
    const cellar_qsrv_z = try gpa.dupeSentinel(u8, cellar_qsrv, 0);
    defer gpa.free(cellar_qsrv_z);
    const cellar_qpk_z = try gpa.dupeSentinel(u8, cellar_qpk, 0);
    defer gpa.free(cellar_qpk_z);
    try std.testing.expectEqual(@as(c_int, 0), std.c.chmod(cellar_qsrv_z.ptr, 0o755));
    try std.testing.expectEqual(@as(c_int, 0), std.c.chmod(cellar_qpk_z.ptr, 0o755));

    // Case A: Homebrew layout — both brew/bin/qsrv and brew/bin/qpk are symlinks into cellar/bin.
    const brew_qsrv = try std.fmt.allocPrint(gpa, "{s}/brew/bin/qsrv", .{root});
    defer gpa.free(brew_qsrv);
    const brew_qpk = try std.fmt.allocPrint(gpa, "{s}/brew/bin/qpk", .{root});
    defer gpa.free(brew_qpk);
    try tmp.dir.symLink(io, "../../cellar/bin/qsrv", "brew/bin/qsrv", .{});
    try tmp.dir.symLink(io, "../../cellar/bin/qpk", "brew/bin/qpk", .{});
    {
        const got = try qs.diag.findSiblingExeAlloc(gpa, brew_qsrv, "qpk");
        defer gpa.free(got);
        try std.testing.expectEqualStrings(brew_qpk, got);
    }

    // Case B: Solo symlink — only solo/bin/qsrv -> ../../cellar/bin/qsrv exists; qpk sits next to the real binary.
    const solo_qsrv = try std.fmt.allocPrint(gpa, "{s}/solo/bin/qsrv", .{root});
    defer gpa.free(solo_qsrv);
    try tmp.dir.symLink(io, "../../cellar/bin/qsrv", "solo/bin/qsrv", .{});
    {
        const got = try qs.diag.findSiblingExeAlloc(gpa, solo_qsrv, "qpk");
        defer gpa.free(got);
        try std.testing.expectEqualStrings(cellar_qpk, got);
    }

    // Case C: Bare argv0 ("qsrv", found on PATH) must never resolve against CWD even when CWD
    // holds a `qsrv` symlink whose target directory contains an executable `qpk`.
    {
        const orig_cwd = try std.Io.Dir.cwd().realPathFileAlloc(io, ".", gpa);
        defer gpa.free(orig_cwd);
        const orig_cwd_z = try gpa.dupeSentinel(u8, orig_cwd, 0);
        defer gpa.free(orig_cwd_z);
        const solo_bin_z = try std.fmt.allocPrintSentinel(gpa, "{s}/solo/bin", .{root}, 0);
        defer gpa.free(solo_bin_z);
        try std.testing.expectEqual(@as(c_int, 0), std.c.chdir(solo_bin_z.ptr));
        defer _ = std.c.chdir(orig_cwd_z.ptr);

        const got = try qs.diag.findSiblingExeAlloc(gpa, "qsrv", "qpk");
        defer gpa.free(got);
        try std.testing.expectEqualStrings("qpk", got);
    }
}

test "http (#1576): exclusive port binding rejects duplicate and wildcard/loopback listeners and allows immediate restart" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;

    var fake: FakeEngineState = .{ .gpa = gpa, .io = io, .initial_mode = .normal };
    g_fake_state = &fake;
    defer g_fake_state = null;

    var host = try qs.EngineHost.open(gpa, &fake_engine_table, .{
        .model_dir = "synthetic-model",
        .served_model_name = "test-model",
    }, 1700000000, null);
    defer host.close();

    var tok = makeMockTokenizerFor(&fake);
    defer tok.deinit();

    // 1. Two listeners on the same loopback address/port: second must fail with AddressInUse.
    {
        var srv1 = try qs.HttpServer.bind(gpa, io, &host, &tok, .{
            .host = "127.0.0.1",
            .port = 0,
            .diag_sink = &g_quiet_sink,
        });
        const port = srv1.boundPort();
        defer srv1.deinit();

        if (qs.HttpServer.bind(gpa, io, &host, &tok, .{
            .host = "127.0.0.1",
            .port = port,
            .diag_sink = &g_quiet_sink,
        })) |dup| {
            var d = dup;
            d.deinit();
            return error.TestUnexpectedResult;
        } else |err| {
            try std.testing.expectEqual(error.AddressInUse, err);
        }

        // 2. Loopback listener blocks wildcard 0.0.0.0 on the same port.
        if (qs.HttpServer.bind(gpa, io, &host, &tok, .{
            .host = "0.0.0.0",
            .port = port,
            .diag_sink = &g_quiet_sink,
        })) |dup| {
            var d = dup;
            d.deinit();
            return error.TestUnexpectedResult;
        } else |err| {
            try std.testing.expectEqual(error.AddressInUse, err);
        }
    }

    // 3. Wildcard 0.0.0.0 listener blocks both 0.0.0.0 and 127.0.0.1 on the same port.
    {
        var srv_wild = try qs.HttpServer.bind(gpa, io, &host, &tok, .{
            .host = "0.0.0.0",
            .port = 0,
            .diag_sink = &g_quiet_sink,
        });
        const port = srv_wild.boundPort();
        defer srv_wild.deinit();

        if (qs.HttpServer.bind(gpa, io, &host, &tok, .{
            .host = "0.0.0.0",
            .port = port,
            .diag_sink = &g_quiet_sink,
        })) |dup| {
            var d = dup;
            d.deinit();
            return error.TestUnexpectedResult;
        } else |err| {
            try std.testing.expectEqual(error.AddressInUse, err);
        }

        if (qs.HttpServer.bind(gpa, io, &host, &tok, .{
            .host = "127.0.0.1",
            .port = port,
            .diag_sink = &g_quiet_sink,
        })) |dup| {
            var d = dup;
            d.deinit();
            return error.TestUnexpectedResult;
        } else |err| {
            try std.testing.expectEqual(error.AddressInUse, err);
        }
    }

    // 4. Restart straight after stop works on 127.0.0.1 (including after serving an HTTP/1.1 request).
    {
        var srv1 = try qs.HttpServer.bind(gpa, io, &host, &tok, .{
            .host = "127.0.0.1",
            .port = 0,
            .diag_sink = &g_quiet_sink,
        });
        const port = srv1.boundPort();
        const t1 = try std.Thread.spawn(.{}, qs.HttpServer.serve, .{&srv1});

        // Client sends HTTP/1.1 keep-alive GET /health, reads the full response, and closes first.
        {
            const addr = try std.Io.net.IpAddress.parse("127.0.0.1", port);
            var stream = try addr.connect(io, .{ .mode = .stream });
            var wbuf: [256]u8 = undefined;
            var sw = stream.writer(io, &wbuf);
            try sw.interface.print("GET /health HTTP/1.1\r\nHost: 127.0.0.1:{d}\r\n\r\n", .{port});
            try sw.interface.flush();

            var rbuf: [1024]u8 = undefined;
            var sr = stream.reader(io, &rbuf);
            var seen: [1024]u8 = undefined;
            var n: usize = 0;
            while (n < seen.len) {
                const chunk = try sr.interface.peekGreedy(1);
                const take = @min(chunk.len, seen.len - n);
                @memcpy(seen[n .. n + take], chunk[0..take]);
                sr.interface.toss(take);
                n += take;
                if (std.mem.indexOf(u8, seen[0..n], "\"status\":\"ok\"}") != null) break;
            }
            try std.testing.expect(std.mem.startsWith(u8, seen[0..n], "HTTP/1.1 200"));
            stream.close(io);
            // Wait for the server's connection thread to observe EOF and close passively.
            srv1.waitConnectionsDrained();
        }

        srv1.stop();
        t1.join();
        srv1.deinit();

        // Immediately rebind and serve on the exact same port.
        var srv2 = try qs.HttpServer.bind(gpa, io, &host, &tok, .{
            .host = "127.0.0.1",
            .port = port,
            .diag_sink = &g_quiet_sink,
        });
        const t2 = try std.Thread.spawn(.{}, qs.HttpServer.serve, .{&srv2});
        defer {
            srv2.stop();
            t2.join();
            srv2.deinit();
        }
        var r2 = try sendRawHttp(gpa, io, port, "GET", "/health", null, null);
        defer r2.deinit(gpa);
        try std.testing.expectEqual(@as(u16, 200), r2.status);
    }

    // 5. Restart straight after stop works on 0.0.0.0 as well.
    {
        var srv1 = try qs.HttpServer.bind(gpa, io, &host, &tok, .{
            .host = "0.0.0.0",
            .port = 0,
            .diag_sink = &g_quiet_sink,
        });
        const port = srv1.boundPort();
        const t1 = try std.Thread.spawn(.{}, qs.HttpServer.serve, .{&srv1});
        srv1.stop();
        t1.join();
        srv1.deinit();

        var srv2 = try qs.HttpServer.bind(gpa, io, &host, &tok, .{
            .host = "0.0.0.0",
            .port = port,
            .diag_sink = &g_quiet_sink,
        });
        srv2.deinit();
    }

    // 6. Server-first close (`Connection: close` -> server-side TIME_WAIT), stop, immediate rebind:
    //    - On Linux, SO_REUSEADDR (without SO_REUSEPORT) lets immediate restart succeed while
    //      still rejecting all four live duplicate-listener cases above.
    //    - On macOS, SO_REUSEADDR is intentionally off so 0.0.0.0 vs 127.0.0.1 cannot share a
    //      port; the ~30 s TIME_WAIT window returns AddressInUse whose message explains retry.
    {
        var srv1 = try qs.HttpServer.bind(gpa, io, &host, &tok, .{
            .host = "127.0.0.1",
            .port = 0,
            .diag_sink = &g_quiet_sink,
        });
        const port = srv1.boundPort();
        const t1 = try std.Thread.spawn(.{}, qs.HttpServer.serve, .{&srv1});

        // `sendRawHttp` sends `Connection: close`, so the server closes the TCP connection first.
        {
            var r1 = try sendRawHttp(gpa, io, port, "GET", "/health", null, null);
            defer r1.deinit(gpa);
            try std.testing.expectEqual(@as(u16, 200), r1.status);
        }

        srv1.stop();
        t1.join();
        srv1.deinit();

        if (builtin.os.tag == .linux) {
            var srv2 = try qs.HttpServer.bind(gpa, io, &host, &tok, .{
                .host = "127.0.0.1",
                .port = port,
                .diag_sink = &g_quiet_sink,
            });
            const t2 = try std.Thread.spawn(.{}, qs.HttpServer.serve, .{&srv2});
            defer {
                srv2.stop();
                t2.join();
                srv2.deinit();
            }
            var r2 = try sendRawHttp(gpa, io, port, "GET", "/health", null, null);
            defer r2.deinit(gpa);
            try std.testing.expectEqual(@as(u16, 200), r2.status);
        } else if (builtin.os.tag == .macos) {
            if (qs.HttpServer.bind(gpa, io, &host, &tok, .{
                .host = "127.0.0.1",
                .port = port,
                .diag_sink = &g_quiet_sink,
            })) |srv2| {
                var s2 = srv2;
                s2.deinit();
                return error.TestUnexpectedResult;
            } else |err| {
                try std.testing.expectEqual(error.AddressInUse, err);
                var buf: [256]u8 = undefined;
                const msg = qs.HttpServer.formatBindError(&buf, "127.0.0.1", port, err);
                var port_buf: [16]u8 = undefined;
                const port_str = std.fmt.bufPrint(&port_buf, "{d}", .{port}) catch unreachable;
                try std.testing.expect(std.mem.indexOf(u8, msg, port_str) != null);
                try std.testing.expect(std.mem.indexOf(u8, msg, "retry in ~30 s") != null);
            }
        }
    }

    // 7. Bind error message clearly names the port and retry hint on AddressInUse.
    {
        var buf: [256]u8 = undefined;
        const msg = qs.HttpServer.formatBindError(&buf, "127.0.0.1", 8080, error.AddressInUse);
        try std.testing.expect(std.mem.indexOf(u8, msg, "8080") != null);
        try std.testing.expect(std.mem.indexOf(u8, msg, "already in use") != null);
        try std.testing.expect(std.mem.indexOf(u8, msg, "retry in ~30 s") != null);

        const other = qs.HttpServer.formatBindError(&buf, "127.0.0.1", 8080, error.AccessDenied);
        try std.testing.expect(std.mem.indexOf(u8, other, "127.0.0.1:8080") != null);
        try std.testing.expect(std.mem.indexOf(u8, other, "AccessDenied") != null);
    }
}

test "#896: RequestBridge refuses bad Event enum/bool bytes, short events, and oversized events via copyIn" {
    const io = std.testing.io;
    const term_ev: qe.Event = .{ .kind = .finished, .reason = .stop, .verdict = .ok };

    // 1. Bad EventKind byte (99) -> returns .stop without finishing early; valid terminal .finished completes as .failed.
    {
        var bridge = qs.RequestBridge.init(io, null);
        const s = bridge.sink();
        const base_ev: qe.Event = .{};
        var raw_bytes: [@sizeOf(qe.Event)]u8 align(@alignOf(qe.Event)) = std.mem.asBytes(&base_ev).*;
        raw_bytes[@offsetOf(qe.Event, "kind")] = 99;
        const act = s.event(s.ctx, 1, @ptrCast(&raw_bytes));
        try std.testing.expectEqual(qe.Action.stop, act);
        try std.testing.expect(!bridge.finished_atomic.load(.acquire));
        _ = s.event(s.ctx, 1, &term_ev);
        const term = bridge.waitFinished();
        try std.testing.expectEqual(qe.Reason.failed, term.reason);
        try std.testing.expectEqual(qe.Verdict.Code.failed, term.verdict.code);
    }

    // 2. Bad Verdict.Code byte inside Event.verdict -> refused; stays alive until valid .finished.
    {
        var bridge = qs.RequestBridge.init(io, null);
        const s = bridge.sink();
        const base_ev: qe.Event = .{ .kind = .finished };
        var raw_bytes: [@sizeOf(qe.Event)]u8 align(@alignOf(qe.Event)) = std.mem.asBytes(&base_ev).*;
        raw_bytes[@offsetOf(qe.Event, "verdict") + @offsetOf(qe.Verdict, "code")] = 77;
        const act = s.event(s.ctx, 2, @ptrCast(&raw_bytes));
        try std.testing.expectEqual(qe.Action.stop, act);
        try std.testing.expect(!bridge.finished_atomic.load(.acquire));
        _ = s.event(s.ctx, 2, &term_ev);
        const term = bridge.waitFinished();
        try std.testing.expectEqual(qe.Reason.failed, term.reason);
        try std.testing.expectEqual(qe.Verdict.Code.failed, term.verdict.code);
    }

    // 3. Invalid has_stats wire bool byte (2) -> refused; stays alive until valid .finished.
    {
        var bridge = qs.RequestBridge.init(io, null);
        const s = bridge.sink();
        const base_ev: qe.Event = .{ .kind = .finished };
        var raw_bytes: [@sizeOf(qe.Event)]u8 align(@alignOf(qe.Event)) = std.mem.asBytes(&base_ev).*;
        raw_bytes[@offsetOf(qe.Event, "has_stats")] = 2;
        const act = s.event(s.ctx, 3, @ptrCast(&raw_bytes));
        try std.testing.expectEqual(qe.Action.stop, act);
        try std.testing.expect(!bridge.finished_atomic.load(.acquire));
        _ = s.event(s.ctx, 3, &term_ev);
        const term = bridge.waitFinished();
        try std.testing.expectEqual(qe.Reason.failed, term.reason);
    }

    // 4. Short Event (16 bytes right before a PROT_NONE guard page) -> refused after reading 4-byte size.
    {
        const page_sz: usize = 65536;
        const mapping = try std.posix.mmap(
            null,
            page_sz * 2,
            .{ .READ = true, .WRITE = true },
            .{ .TYPE = .PRIVATE, .ANONYMOUS = true },
            -1,
            0,
        );
        defer std.posix.munmap(mapping);
        const guard_slice: []align(std.heap.page_size_min) u8 = @alignCast(mapping[page_sz..][0..page_sz]);
        try std.testing.expectEqual(@as(c_int, 0), std.c.mprotect(@ptrCast(guard_slice.ptr), guard_slice.len, .{}));

        const short_ptr = mapping.ptr + (page_sz - 16);
        const short_sz: u32 = 16;
        @memcpy(short_ptr[0..4], std.mem.asBytes(&short_sz));

        var bridge = qs.RequestBridge.init(io, null);
        const s = bridge.sink();
        const act = s.event(s.ctx, 4, @ptrCast(@alignCast(short_ptr)));
        try std.testing.expectEqual(qe.Action.stop, act);
        try std.testing.expect(!bridge.finished_atomic.load(.acquire));
        _ = s.event(s.ctx, 4, &term_ev);
        const term = bridge.waitFinished();
        try std.testing.expectEqual(qe.Reason.failed, term.reason);
    }

    // 5. Oversized Event (W2-class layout mismatch: size = @sizeOf(Event) + 128) -> refused cleanly.
    {
        var bridge = qs.RequestBridge.init(io, null);
        const s = bridge.sink();
        const base_ev: qe.Event = .{ .kind = .finished };
        var raw_bytes: [@sizeOf(qe.Event)]u8 align(@alignOf(qe.Event)) = std.mem.asBytes(&base_ev).*;
        const big_sz: u32 = @sizeOf(qe.Event) + 128;
        @memcpy(raw_bytes[0..4], std.mem.asBytes(&big_sz));
        const act = s.event(s.ctx, 5, @ptrCast(&raw_bytes));
        try std.testing.expectEqual(qe.Action.stop, act);
        try std.testing.expect(!bridge.finished_atomic.load(.acquire));
        _ = s.event(s.ctx, 5, &term_ev);
        const term = bridge.waitFinished();
        try std.testing.expectEqual(qe.Reason.failed, term.reason);
    }

    // 6. B1 multi-threaded lifetime test (v2 path, TSan + std.testing.allocator):
    //    Producer thread sends bad event -> gets .stop -> sends extra non-terminal event (ignored)
    //    -> delivers valid terminal .finished. Main thread waits on waitFinished() and immediately
    //    frees the heap-allocated RequestBridge before joining the producer (same order as ActiveGeneration.deinit).
    {
        const gpa = std.testing.allocator;
        const bridge = try gpa.create(qs.RequestBridge);
        bridge.* = qs.RequestBridge.init(io, null);
        const s = bridge.sink();

        const Producer = struct {
            fn run(sink: qe.Sink) void {
                const base_ev: qe.Event = .{};
                var bad: [@sizeOf(qe.Event)]u8 align(@alignOf(qe.Event)) = std.mem.asBytes(&base_ev).*;
                bad[@offsetOf(qe.Event, "kind")] = 99;
                const a1 = sink.event(sink.ctx, 6, @ptrCast(&bad));
                std.debug.assert(a1 == .stop);

                // Extra non-terminal event after .stop must be ignored and return .stop.
                var tok_ev: qe.Event = .{ .kind = .tokens };
                tok_ev.setTokens(&.{42});
                const a2 = sink.event(sink.ctx, 6, &tok_ev);
                std.debug.assert(a2 == .stop);

                // Engine delivers valid terminal .finished after .stop (matching real runtime).
                const fin: qe.Event = .{ .kind = .finished, .reason = .stop, .verdict = .ok };
                _ = sink.event(sink.ctx, 6, &fin);
            }
        };
        const t = try std.Thread.spawn(.{}, Producer.run, .{s});
        const term = bridge.waitFinished();
        // Destroy bridge immediately after waitFinished(), BEFORE joining t (mirrors ActiveGeneration.deinit).
        gpa.destroy(bridge);
        t.join();
        try std.testing.expectEqual(qe.Reason.failed, term.reason);
        try std.testing.expectEqual(qe.Verdict.Code.failed, term.verdict.code);
    }
}

test "#896: V1CompatAdapter handles min_size (160B) v1 table, short v1 Event (88B), and bad v1 EventKind without leak" {
    const gpa = std.testing.allocator;
    const suffix = if (builtin.os.tag == .macos) ".dylib" else ".so";

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try tmp.dir.realPathFileAlloc(std.testing.io, ".", gpa);
    defer gpa.free(root);

    // Compile a dynamic plugin exporting a 160-byte (min_size, no context_for) mlx_serve_engine_v1
    // table that emits either a short 88-byte finished Event (prompt[0]==1) or a bad EventKind=99
    // (prompt[0]==2). Using std.testing.allocator proves zero V1SinkBridge leak on bad EventKind.
    const c_src =
        \\#include <stdint.h>
        \\#include <stdbool.h>
        \\#include <stddef.h>
        \\#include <string.h>
        \\typedef struct { const uint8_t* ptr; size_t len; } Str;
        \\typedef struct { const uint32_t* ptr; size_t len; } SpanU32;
        \\typedef struct { uint8_t code; uint8_t _p[7]; Str why; } VerdictV1;
        \\typedef struct { uint32_t size; uint32_t _p; void* ctx; void (*log)(void*, uint8_t, Str); void (*wake)(void*); void (*progress)(void*, uint8_t, int64_t); } HostV1;
        \\typedef struct { uint32_t size; uint32_t _p; Str a; Str b; Str c; uint32_t ctx; uint32_t mc; uint64_t mb; Str s; Str o; const HostV1* host; } OpenV1;
        \\typedef struct { uint32_t size; uint32_t _p; Str name; Str ver; uint64_t caps; uint8_t threading; uint8_t _p2[3]; uint32_t cw; uint32_t mc; uint32_t ed; SpanU32 eos; Str startup; uint32_t vocab; uint32_t _p3; } InfoV1;
        \\typedef struct { uint32_t size; uint32_t _p; SpanU32 prompt; uint8_t rest[184]; } RequestV1;
        \\typedef struct { uint32_t size; uint8_t kind; uint8_t _p0[3]; uint32_t cached; uint32_t _p1; SpanU32 tokens; SpanU32 logprobs; uint8_t reason; uint8_t _p2[7]; const void* stats; VerdictV1 verdict; } ShortEventV1;
        \\_Static_assert(sizeof(ShortEventV1) == 88, "ShortEventV1 must be 88 bytes");
        \\typedef struct { void* ctx; uint8_t (*event)(void*, uint64_t, const void*); } SinkV1;
        \\typedef struct { uint32_t size; uint32_t version; void* slots[19]; } MinEngineV1;
        \\_Static_assert(sizeof(MinEngineV1) == 160, "MinEngineV1 must be 160 bytes");
        \\static int g_dummy = 1;
        \\static bool v1_probe(Str a, Str b, VerdictV1* out) { (void)a; (void)b; (void)out; return true; }
        \\static VerdictV1 v1_load_bytes(const OpenV1* o, uint64_t* b) { (void)o; *b = 1024; VerdictV1 v = {0}; return v; }
        \\static void* v1_open(const OpenV1* o, InfoV1* info, VerdictV1* out) {
        \\    (void)o; (void)out;
        \\    memset(info, 0, sizeof(*info));
        \\    info->size = sizeof(*info);
        \\    info->name.ptr = (const uint8_t*)"v1-short"; info->name.len = 8;
        \\    info->ver.ptr = (const uint8_t*)"1.0"; info->ver.len = 3;
        \\    info->threading = 0; info->cw = 1024; info->mc = 1; info->vocab = 100;
        \\    return &g_dummy;
        \\}
        \\static void v1_close(void* e) { (void)e; }
        \\static VerdictV1 v1_submit(void* e, uint64_t id, const RequestV1* r, SinkV1 sink) {
        \\    (void)e;
        \\    ShortEventV1 ev;
        \\    memset(&ev, 0, sizeof(ev));
        \\    ev.size = sizeof(ev); /* 88 bytes: omits prompt_tokens..sample_rate */
        \\    uint32_t mode = (r->prompt.ptr && r->prompt.len > 0) ? r->prompt.ptr[0] : 1u;
        \\    if (mode == 2u) {
        \\        /* B1: send bad EventKind=99 -> expect .stop (1), then an extra prefilled event
        \\           (ignored, returns .stop), then valid terminal .finished like the real runtime. */
        \\        ev.kind = 99u;
        \\        uint8_t act1 = sink.event(sink.ctx, id, &ev);
        \\        if (act1 != 1u) { VerdictV1 bad = {4u, {0}, {NULL, 0}}; return bad; }
        \\        ev.kind = 0u; /* prefilled */
        \\        uint8_t act2 = sink.event(sink.ctx, id, &ev);
        \\        if (act2 != 1u) { VerdictV1 bad = {4u, {0}, {NULL, 0}}; return bad; }
        \\        ev.kind = 2u; /* finished */
        \\        ev.reason = 0u; /* stop */
        \\        sink.event(sink.ctx, id, &ev);
        \\    } else {
        \\        ev.kind = 2u; /* finished */
        \\        ev.cached = 7u;
        \\        ev.reason = 0u; /* stop */
        \\        sink.event(sink.ctx, id, &ev);
        \\    }
        \\    VerdictV1 v = {0};
        \\    return v;
        \\}
        \\static void v1_cancel(void* e, uint64_t id) { (void)e; (void)id; }
        \\static void v1_status(void* e, void* out) { (void)e; (void)out; }
        \\static void v1_memory(void* e, void* out) { (void)e; (void)out; }
        \\const MinEngineV1 mlx_serve_engine_v1 = {
        \\    .size = 160u,
        \\    .version = 1u,
        \\    .slots = {
        \\        (void*)v1_probe, (void*)v1_load_bytes, (void*)v1_open, (void*)v1_close,
        \\        (void*)v1_submit, (void*)v1_cancel, NULL,
        \\        (void*)v1_status, (void*)v1_memory, NULL, NULL,
        \\        NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL,
        \\    },
        \\};
    ;
    const out_name = try std.fmt.allocPrint(gpa, "libfake_v1_min{s}", .{suffix});
    defer gpa.free(out_name);
    try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "fake_v1_min.c", .data = c_src });
    const src_path = try std.fmt.allocPrint(gpa, "{s}/fake_v1_min.c", .{root});
    defer gpa.free(src_path);
    const lib_path = try std.fmt.allocPrint(gpa, "{s}/{s}", .{ root, out_name });
    defer gpa.free(lib_path);
    {
        const res = try std.process.run(gpa, std.testing.io, .{
            .argv = &.{ "cc", "-shared", "-fPIC", "-O2", src_path, "-o", lib_path },
        });
        defer gpa.free(res.stdout);
        defer gpa.free(res.stderr);
        try std.testing.expect(res.term == .exited and res.term.exited == 0);
    }

    var verdict: qe.Verdict = .{};
    var host = try qs.EngineHost.openDynamic(gpa, lib_path, .{ .model_dir = root }, 0, &verdict);
    defer host.close();
    try std.testing.expectEqual(@as(u32, 1), host.abiVersion());
    try std.testing.expectEqualStrings("v1-short", host.servedModelName());

    // 1. Short 88-byte v1 Event succeeds with safe defaults (loop_trim_start=maxInt, cached=7).
    {
        var bridge = qs.RequestBridge.init(std.testing.io, null);
        const prompt = [_]u32{1};
        const req: qe.Request = .{ .prompt = qe.Span(u32).of(&prompt), .max_tokens = 4 };
        const sv = host.submit(1, &req, bridge.sink());
        try std.testing.expect(sv.isOk());
        const term = bridge.waitFinished();
        try std.testing.expectEqual(qe.Reason.stop, term.reason);
        try std.testing.expectEqual(@as(u32, 7), term.cached_tokens);
    }

    // 2. B1 (v1 path): bad v1 EventKind=99 followed by ignored prefilled + valid terminal .finished
    //    keeps V1SinkBridge alive until terminal callback (no UAF, no leak under std.testing.allocator/TSan)
    //    and delivers a single terminal .failed verdict to RequestBridge.
    {
        var bridge = qs.RequestBridge.init(std.testing.io, null);
        const prompt = [_]u32{2};
        const req: qe.Request = .{ .prompt = qe.Span(u32).of(&prompt), .max_tokens = 4 };
        const sv = host.submit(2, &req, bridge.sink());
        try std.testing.expect(sv.isOk());
        const term = bridge.waitFinished();
        try std.testing.expectEqual(qe.Reason.failed, term.reason);
        try std.testing.expectEqual(qe.Verdict.Code.failed, term.verdict.code);
    }
}

test "#896 B2: v2 plugin returning Verdict with invalid code=77 maps cleanly to engine_failed without panic" {
    const gpa = std.testing.allocator;
    const BadVerdictEngine = struct {
        var dummy: u8 = 1;
        fn probe(_: qe.Str, _: qe.Str, _: *qe.Verdict) callconv(.c) bool {
            return true;
        }
        fn loadBytes(_: *const qe.Open, bytes: *u64) callconv(.c) qe.Verdict {
            bytes.* = 64;
            var raw: [@sizeOf(qe.Verdict)]u8 align(@alignOf(qe.Verdict)) = @splat(0);
            raw[@offsetOf(qe.Verdict, "code")] = 77;
            return @as(*const qe.Verdict, @ptrCast(&raw)).*;
        }
        fn open(_: *const qe.Open, info: *qe.Info, _: *qe.Verdict) callconv(.c) ?*anyopaque {
            info.* = .{
                .vocab_size = 16,
                .context_window = 64,
                .max_concurrent = 1,
                .name = qe.encodeStrTrunc(qe.MAX_INFO_NAME_BYTES, "bad-verdict"),
                .version = qe.encodeStrTrunc(qe.MAX_INFO_VERSION_BYTES, "1.0"),
            };
            return @ptrCast(&dummy);
        }
        fn close(_: *anyopaque) callconv(.c) void {}
        fn submit(_: *anyopaque, _: u64, _: *const qe.Request, _: qe.Sink) callconv(.c) qe.Verdict {
            var raw: [@sizeOf(qe.Verdict)]u8 align(@alignOf(qe.Verdict)) = @splat(0);
            raw[@offsetOf(qe.Verdict, "code")] = 77;
            return @as(*const qe.Verdict, @ptrCast(&raw)).*;
        }
        fn cancel(_: *anyopaque, _: u64) callconv(.c) void {}
        fn status(_: *anyopaque, out: *qe.Status) callconv(.c) void {
            out.* = .{};
        }
        fn memory(_: *anyopaque, out: *qe.Memory) callconv(.c) void {
            out.* = .{};
        }
        const table: qe.Engine = .{
            .probe = probe,
            .load_bytes = loadBytes,
            .open = open,
            .close = close,
            .submit = submit,
            .cancel = cancel,
            .status = status,
            .memory = memory,
        };
    };

    var verdict: qe.Verdict = .{};
    var host = try qs.EngineHost.open(gpa, &BadVerdictEngine.table, .{
        .model_dir = "synthetic",
        .memory_budget = 1024,
    }, 0, &verdict);
    defer host.close();

    var bridge = qs.RequestBridge.init(std.testing.io, null);
    const prompt = [_]u32{1};
    const req: qe.Request = .{ .prompt = qe.Span(u32).of(&prompt), .max_tokens = 4 };
    const sv = host.submit(1, &req, bridge.sink());
    try std.testing.expectEqual(qe.Verdict.Code.failed, sv.code);
    try std.testing.expect(std.mem.indexOf(u8, sv.whySlice(), "invalid Verdict") != null);

    // Must reach mapVerdictError without panicking on an invalid enum tag.
    var arena_state = std.heap.ArenaAllocator.init(gpa);
    defer arena_state.deinit();
    const mapped = qs.openai.mapVerdictError(arena_state.allocator(), &sv);
    try std.testing.expectEqualStrings("engine_failed", mapped.code.?);
    try std.testing.expectEqual(std.http.Status.internal_server_error, mapped.status);
}

test "openai: an error message keeps its own copy of the reason text" {
    var arena_state = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena_state.deinit();
    const mapped = blk: {
        var verdict = qe.Verdict.named(.busy, "queue full: 3 waiting");
        const answer = qs.openai.mapVerdictError(arena_state.allocator(), &verdict);
        verdict = qe.Verdict.named(.failed, "XXXXXXXXXXXXXXXXXXXXX");
        break :blk answer;
    };
    try std.testing.expectEqualStrings("queue full: 3 waiting", mapped.message);
    try std.testing.expectEqualStrings("engine_busy", mapped.code.?);

    var failing = std.testing.FailingAllocator.init(arena_state.allocator(), .{ .fail_index = 0 });
    const busy = qe.Verdict.named(.busy, "queue full");
    const without_memory = qs.openai.mapVerdictError(failing.allocator(), &busy);
    try std.testing.expectEqualStrings("engine queue is full; retry later", without_memory.message);
}

test "http (#1616): rejects deeply nested JSON in /v1/chat/completions with 400 without crashing" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;

    var fake: FakeEngineState = .{ .gpa = gpa, .io = io, .initial_mode = .normal };
    g_fake_state = &fake;
    defer g_fake_state = null;

    var host = try qs.EngineHost.open(gpa, &fake_engine_table, .{
        .model_dir = "m",
        .served_model_name = "depth-test-model",
    }, 1700000000, null);
    defer host.close();

    var tok = makeMockTokenizerFor(&fake);
    defer tok.deinit();
    const chat_tpl = makeMockChatTemplate(&fake);

    var srv = try qs.HttpServer.bind(gpa, io, &host, &tok, .{
        .host = "127.0.0.1",
        .port = 0,
        .chat_template = .{ .available = &chat_tpl },
        .diag_sink = &g_quiet_sink,
    });
    const port = srv.boundPort();
    const srv_thread = try std.Thread.spawn(.{}, qs.HttpServer.serve, .{&srv});
    defer {
        srv.stop();
        srv_thread.join();
        srv.deinit();
    }

    // 1. 260-deep nested array in `tools` -> clean HTTP 400 (no BitStack panic / stack overflow).
    {
        var body: std.ArrayList(u8) = .empty;
        defer body.deinit(gpa);
        try body.appendSlice(gpa, "{\"model\":\"depth-test-model\",\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"tools\":[");
        try body.appendNTimes(gpa, '[', 260);
        try body.appendNTimes(gpa, ']', 260);
        try body.appendSlice(gpa, "]}");

        var r = try sendRawHttp(gpa, io, port, "POST", "/v1/chat/completions", body.items, null);
        defer r.deinit(gpa);
        try std.testing.expectEqual(@as(u16, 400), r.status);
        try std.testing.expect(std.mem.indexOf(u8, r.body, "JSON request body exceeds maximum nesting depth (128)") != null);
    }

    // 2. Server stays alive and healthy after rejecting the nested payload.
    {
        var rh = try sendRawHttp(gpa, io, port, "GET", "/health", "", null);
        defer rh.deinit(gpa);
        try std.testing.expectEqual(@as(u16, 200), rh.status);
    }
}

test "http (#1619): tool_choice validation/honoring and top_logprobs=0 emits empty array" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;

    // 1. parseChatRequest: tool_choice="none" disables has_tools; invalid/unsupported rejected with 400.
    {
        var arena_impl = std.heap.ArenaAllocator.init(gpa);
        defer arena_impl.deinit();
        const a = arena_impl.allocator();

        const res_none = try qs.chat_completions.parseChatRequest(
            a,
            "{\"model\":\"m\",\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"tools\":[{\"type\":\"function\",\"function\":{\"name\":\"f\"}}],\"tool_choice\":\"none\"}",
            "m",
            1000,
            .{},
        );
        switch (res_none) {
            .ok => |cr| try std.testing.expect(!cr.has_tools),
            .err => return error.TestUnexpectedResult,
        }

        const res_auto = try qs.chat_completions.parseChatRequest(
            a,
            "{\"model\":\"m\",\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"tools\":[{\"type\":\"function\",\"function\":{\"name\":\"f\"}}],\"tool_choice\":\"auto\"}",
            "m",
            1000,
            .{},
        );
        switch (res_auto) {
            .ok => |cr| try std.testing.expect(cr.has_tools),
            .err => return error.TestUnexpectedResult,
        }

        const invalid_cases = [_][]const u8{
            "{\"model\":\"m\",\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"tool_choice\":12345}",
            "{\"model\":\"m\",\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"tool_choice\":\"bogus\"}",
            "{\"model\":\"m\",\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"tool_choice\":{\"type\":\"bogus\"}}",
            "{\"model\":\"m\",\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"tool_choice\":{\"type\":\"function\",\"function\":{\"name\":\"\"}}}",
        };
        for (invalid_cases) |body| {
            const res = try qs.chat_completions.parseChatRequest(a, body, "m", 1000, .{});
            switch (res) {
                .ok => return error.TestUnexpectedResult,
                .err => |e| {
                    try std.testing.expectEqual(std.http.Status.bad_request, e.status);
                    try std.testing.expectEqualStrings("tool_choice", e.param.?);
                    try std.testing.expect(e.code == null);
                },
            }
        }

        // Forced tool_choice without tools (or naming an undeclared tool) returns 400 invalid_request_error (#1668).
        const missing_tools_cases = [_][]const u8{
            "{\"model\":\"m\",\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"tool_choice\":\"required\"}",
            "{\"model\":\"m\",\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"tools\":[],\"tool_choice\":\"required\"}",
            "{\"model\":\"m\",\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"tool_choice\":{\"type\":\"function\",\"function\":{\"name\":\"f\"}}}",
            "{\"model\":\"m\",\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"tools\":[{\"type\":\"function\",\"function\":{\"name\":\"other\"}}],\"tool_choice\":{\"type\":\"function\",\"function\":{\"name\":\"f\"}}}",
        };
        for (missing_tools_cases) |body| {
            const res = try qs.chat_completions.parseChatRequest(a, body, "m", 1000, .{});
            switch (res) {
                .ok => return error.TestUnexpectedResult,
                .err => |e| {
                    try std.testing.expectEqual(std.http.Status.bad_request, e.status);
                    try std.testing.expectEqualStrings("tool_choice", e.param.?);
                },
            }
        }

        // Forced tool_choice with declared tools succeeds and narrows single-tool "required" to that function.
        const res_req_one = try qs.chat_completions.parseChatRequest(
            a,
            "{\"model\":\"m\",\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"tools\":[{\"type\":\"function\",\"function\":{\"name\":\"f\"}}],\"tool_choice\":\"required\",\"parallel_tool_calls\":false}",
            "m",
            1000,
            .{},
        );
        switch (res_req_one) {
            .ok => |cr| {
                try std.testing.expect(cr.has_tools);
                try std.testing.expect(!cr.allow_parallel_tools);
                try std.testing.expectEqualStrings("f", cr.forced_tool.?.name);
                try std.testing.expect(cr.tools_json != null);
            },
            .err => return error.TestUnexpectedResult,
        }

        const res_bad_parallel = try qs.chat_completions.parseChatRequest(
            a,
            "{\"model\":\"m\",\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"parallel_tool_calls\":\"no\"}",
            "m",
            1000,
            .{},
        );
        switch (res_bad_parallel) {
            .ok => return error.TestUnexpectedResult,
            .err => |e| {
                try std.testing.expectEqual(std.http.Status.bad_request, e.status);
                try std.testing.expectEqualStrings("parallel_tool_calls", e.param.?);
            },
        }
    }

    // 2. HTTP /v1/chat/completions: logprobs=true with top_logprobs=0 (and omitted) emits `"top_logprobs":[]`.
    var fake: FakeEngineState = .{ .gpa = gpa, .io = io, .initial_mode = .normal };
    g_fake_state = &fake;
    defer g_fake_state = null;

    var host = try qs.EngineHost.open(gpa, &fake_engine_table, .{
        .model_dir = "m",
        .served_model_name = "lp-chat-model",
    }, 1700000000, null);
    defer host.close();

    var tok = makeMockTokenizerFor(&fake);
    defer tok.deinit();

    const chat_tpl = makeMockChatTemplate(&fake);
    var srv = try qs.HttpServer.bind(gpa, io, &host, &tok, .{
        .host = "127.0.0.1",
        .port = 0,
        .chat_template = .{ .available = &chat_tpl },
        .diag_sink = &g_quiet_sink,
    });
    const port = srv.boundPort();
    const srv_thread = try std.Thread.spawn(.{}, qs.HttpServer.serve, .{&srv});
    defer {
        srv.stop();
        srv_thread.join();
        srv.deinit();
    }

    // Non-streaming, top_logprobs omitted (defaults to 0): chosen logprob present, top_logprobs empty.
    {
        var r = try sendRawHttp(gpa, io, port, "POST", "/v1/chat/completions", "{\"model\":\"lp-chat-model\",\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"logprobs\":true}", null);
        defer r.deinit(gpa);
        try std.testing.expectEqual(@as(u16, 200), r.status);
        try std.testing.expect(std.mem.indexOf(u8, r.body, "\"logprob\":-0.25") != null);
        try std.testing.expect(std.mem.indexOf(u8, r.body, "\"top_logprobs\":[]") != null);
    }

    // Streaming, top_logprobs=0
    {
        var r = try sendRawHttp(gpa, io, port, "POST", "/v1/chat/completions", "{\"model\":\"lp-chat-model\",\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"stream\":true,\"logprobs\":true,\"top_logprobs\":0}", null);
        defer r.deinit(gpa);
        try std.testing.expectEqual(@as(u16, 200), r.status);
        try std.testing.expect(std.mem.indexOf(u8, r.body, "\"logprob\":-0.25") != null);
        try std.testing.expect(std.mem.indexOf(u8, r.body, "\"top_logprobs\":[]") != null);
    }

    // Non-streaming, top_logprobs=1 still emits 1 entry
    {
        var r = try sendRawHttp(gpa, io, port, "POST", "/v1/chat/completions", "{\"model\":\"lp-chat-model\",\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"logprobs\":true,\"top_logprobs\":1}", null);
        defer r.deinit(gpa);
        try std.testing.expectEqual(@as(u16, 200), r.status);
        try std.testing.expect(std.mem.indexOf(u8, r.body, "\"top_logprobs\":[{\"token\":") != null);
    }
}

fn readWithPollTimeout(gpa: Allocator, fd: std.posix.fd_t, timeout_ms: i32) ![]u8 {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(gpa);
    var buf: [2048]u8 = undefined;
    const deadline_ms = std.Io.Clock.awake.now(std.testing.io).toMilliseconds() + timeout_ms;
    while (true) {
        const now_ms = std.Io.Clock.awake.now(std.testing.io).toMilliseconds();
        const rem: i32 = @intCast(@max(@as(i64, 0), deadline_ms - now_ms));
        var pfd = [_]std.posix.pollfd{.{ .fd = fd, .events = std.posix.POLL.IN, .revents = 0 }};
        const ready = std.posix.poll(&pfd, rem) catch break;
        if (ready <= 0) break;
        const n = std.c.read(fd, &buf, buf.len);
        if (n <= 0) break;
        try out.appendSlice(gpa, buf[0..@intCast(n)]);
    }
    return out.toOwnedSlice(gpa);
}

test "http (#1618 point 1): early SSE stream error closes keep-alive connection instead of serving pipelined request" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;

    var fake: FakeEngineState = .{ .gpa = gpa, .io = io, .initial_mode = .normal };
    g_fake_state = &fake;
    defer g_fake_state = null;

    var host = try qs.EngineHost.open(gpa, &fake_engine_table, .{
        .model_dir = "m",
        .served_model_name = "sse-err-model",
    }, 1700000000, null);
    defer host.close();

    const FailOnSecondToken = struct {
        fn decodeStep(_: ?*anyopaque, token_id: u32) qs.TokenizerError!?[]const u8 {
            if (token_id == 201) return error.DecodeFailed;
            return FakeEngineState.tokenBytesLookup(token_id);
        }
    };
    var tok = qs.Tokenizer.initMock(.{
        .ctx = @ptrCast(&fake),
        .encode_fn = mockEncode,
        .token_bytes_fn = mockTokenBytesWithState,
        .decode_step_fn = FailOnSecondToken.decodeStep,
    });
    defer tok.deinit();
    const chat_tpl = makeMockChatTemplate(&fake);

    var log_buf: CaptureLogBuf = .{ .gpa = gpa };
    defer log_buf.deinit();
    var log_sink = log_buf.sink();

    var srv = try qs.HttpServer.bind(gpa, io, &host, &tok, .{
        .host = "127.0.0.1",
        .port = 0,
        .chat_template = .{ .available = &chat_tpl },
        .diag_sink = &log_sink,
    });
    const port = srv.boundPort();
    const srv_thread = try std.Thread.spawn(.{}, qs.HttpServer.serve, .{&srv});
    defer {
        srv.stop();
        srv_thread.join();
        srv.deinit();
    }

    const cases = [_]struct { path: []const u8, body: []const u8 }{
        .{
            .path = "/v1/completions",
            .body = "{\"model\":\"sse-err-model\",\"prompt\":\"hi\",\"stream\":true,\"stream_options\":{\"include_usage\":true},\"max_tokens\":4}",
        },
        .{
            .path = "/v1/chat/completions",
            .body = "{\"model\":\"sse-err-model\",\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"stream\":true,\"stream_options\":{\"include_usage\":true},\"max_tokens\":4}",
        },
    };

    for (cases) |tc| {
        log_sink.mu.lockUncancelable(io);
        log_buf.buf.clearRetainingCapacity();
        log_sink.mu.unlock(io);

        const addr = std.Io.net.IpAddress{ .ip4 = .loopback(port) };
        const stream = try addr.connect(io, .{ .mode = .stream });
        defer stream.close(io);

        var wbuf: [4096]u8 = undefined;
        var sw = stream.writer(io, &wbuf);
        try sw.interface.print(
            "POST {s} HTTP/1.1\r\nHost: 127.0.0.1:{d}\r\nContent-Type: application/json\r\nContent-Length: {d}\r\n\r\n{s}" ++
                "GET /health HTTP/1.1\r\nHost: 127.0.0.1:{d}\r\nConnection: close\r\n\r\n",
            .{ tc.path, port, tc.body.len, tc.body, port },
        );
        try sw.interface.flush();

        const raw = try readWithPollTimeout(gpa, stream.socket.handle, 1500);
        defer gpa.free(raw);

        try std.testing.expect(std.mem.startsWith(u8, raw, "HTTP/1.1 200"));
        try std.testing.expect(std.mem.endsWith(u8, raw, "0\r\n\r\n"));
        try std.testing.expect(std.mem.indexOf(u8, raw, "data: [DONE]") == null);
        try std.testing.expect(std.mem.indexOf(u8, raw, "\"usage\":") == null);
        // The server MUST close the connection rather than parsing and serving the pipelined
        // GET /health onto the chunked SSE stream.
        try std.testing.expect(std.mem.indexOf(u8, raw, "\"status\":\"ok\"") == null);

        // Decode chunked body and verify every data: line parses as JSON, ending with finish_reason="error".
        const hdr_end = std.mem.indexOf(u8, raw, "\r\n\r\n") orelse return error.TestUnexpectedResult;
        const decoded = try decodeChunkedBody(gpa, raw[hdr_end + 4 ..]);
        defer gpa.free(decoded);
        var last_fr: ?[]const u8 = null;
        var last_fr_owned: ?[]u8 = null;
        defer if (last_fr_owned) |s| gpa.free(s);
        var lines = std.mem.splitScalar(u8, decoded, '\n');
        while (lines.next()) |line| {
            if (!std.mem.startsWith(u8, line, "data: ")) continue;
            const payload = line["data: ".len..];
            var parsed = try std.json.parseFromSlice(std.json.Value, gpa, payload, .{});
            defer parsed.deinit();
            const choices = parsed.value.object.get("choices").?.array.items;
            if (choices.len > 0) {
                if (choices[0].object.get("finish_reason")) |fr_v| {
                    if (fr_v == .string) {
                        if (last_fr_owned) |old| gpa.free(old);
                        last_fr_owned = try gpa.dupe(u8, fr_v.string);
                        last_fr = last_fr_owned;
                    }
                }
            }
        }
        try std.testing.expect(last_fr != null);
        try std.testing.expectEqualStrings("error", last_fr.?);

        // Wait for qsrv: req diagnostic line and verify finish=failed (never stop/disconnected).
        var tries: usize = 0;
        var saw_failed = false;
        while (tries < 200) : (tries += 1) {
            log_sink.mu.lockUncancelable(io);
            const has_line = std.mem.indexOf(u8, log_buf.buf.items, "qsrv: req") != null;
            const is_failed = std.mem.indexOf(u8, log_buf.buf.items, "finish=failed") != null;
            log_sink.mu.unlock(io);
            if (has_line) {
                saw_failed = is_failed;
                break;
            }
            io.sleep(std.Io.Duration.fromMilliseconds(5), .awake) catch {};
        }
        try std.testing.expect(saw_failed);
    }
}

test "http (#1729): mid-stream engine error emits finish_reason error without usage or [DONE] and closes keep-alive connection" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;

    var fake: FakeEngineState = .{
        .gpa = gpa,
        .io = io,
        .initial_mode = .fail_midstream,
        .context_window = 4096,
    };
    g_fake_state = &fake;
    defer g_fake_state = null;

    var host = try qs.EngineHost.open(gpa, &fake_engine_table, .{
        .model_dir = "m",
        .served_model_name = "err-close-model",
    }, 1700000000, null);
    defer host.close();

    var tok = makeMockTokenizerFor(&fake);
    defer tok.deinit();
    const chat_tpl = makeMockChatTemplate(&fake);

    var srv = try qs.HttpServer.bind(gpa, io, &host, &tok, .{
        .host = "127.0.0.1",
        .port = 0,
        .chat_template = .{ .available = &chat_tpl },
        .diag_sink = &g_quiet_sink,
    });
    const port = srv.boundPort();
    const srv_thread = try std.Thread.spawn(.{}, qs.HttpServer.serve, .{&srv});
    defer {
        srv.stop();
        srv_thread.join();
        srv.deinit();
    }

    const modes = [_]FakeEngineMode{ .fail_midstream, .overflow_burst };
    const cases = [_]struct { path: []const u8, body: []const u8 }{
        .{
            .path = "/v1/completions",
            .body = "{\"model\":\"err-close-model\",\"prompt\":\"hi\",\"stream\":true,\"stream_options\":{\"include_usage\":true},\"max_tokens\":2000}",
        },
        .{
            .path = "/v1/chat/completions",
            .body = "{\"model\":\"err-close-model\",\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"stream\":true,\"stream_options\":{\"include_usage\":true},\"max_tokens\":2000}",
        },
    };

    for (modes) |mode| {
        try fake.setMode(mode);
        for (cases) |tc| {
            const addr = std.Io.net.IpAddress{ .ip4 = .loopback(port) };
            const stream = try addr.connect(io, .{ .mode = .stream });
            defer stream.close(io);

            var wbuf: [4096]u8 = undefined;
            var sw = stream.writer(io, &wbuf);
            // Send HTTP/1.1 keep-alive streaming request followed by a pipelined GET /health.
            try sw.interface.print(
                "POST {s} HTTP/1.1\r\nHost: 127.0.0.1:{d}\r\nConnection: keep-alive\r\nContent-Type: application/json\r\nContent-Length: {d}\r\n\r\n{s}" ++
                    "GET /health HTTP/1.1\r\nHost: 127.0.0.1:{d}\r\nConnection: close\r\n\r\n",
                .{ tc.path, port, tc.body.len, tc.body, port },
            );
            try sw.interface.flush();

            const raw = try readWithPollTimeout(gpa, stream.socket.handle, 1500);
            defer gpa.free(raw);

            try std.testing.expect(std.mem.startsWith(u8, raw, "HTTP/1.1 200"));
            const sep = std.mem.indexOf(u8, raw, "\r\n\r\n") orelse return error.MalformedResponse;
            const raw_body = raw[sep + 4 ..];
            // Chunked framing must end cleanly before EOF, followed by connection close.
            try std.testing.expect(std.mem.endsWith(u8, raw_body, "0\r\n\r\n"));
            const decoded = try decodeChunkedBody(gpa, raw_body);
            defer gpa.free(decoded);

            // Last SSE event must carry finish_reason:"error" with no error message payload.
            const trimmed = std.mem.trimEnd(u8, decoded, "\r\n");
            const last_data = std.mem.lastIndexOf(u8, trimmed, "data: ") orelse return error.MissingSseEvent;
            const last_event = trimmed[last_data..];
            try std.testing.expect(std.mem.indexOf(u8, last_event, "\"finish_reason\":\"error\"") != null);
            try std.testing.expect(std.mem.indexOf(u8, last_event, "\"error\":") == null);

            // No usage chunk (despite include_usage:true) and no data: [DONE].
            try std.testing.expect(std.mem.indexOf(u8, decoded, "\"usage\"") == null);
            try std.testing.expect(std.mem.indexOf(u8, decoded, "data: [DONE]") == null);

            // Connection must close after the error chunk rather than serving pipelined GET /health.
            try std.testing.expect(std.mem.indexOf(u8, raw, "\"status\":\"ok\"") == null);
        }
    }
    try fake.expectNoWaitTimeout();
}

test "http (#1618 point 2): unauthenticated GET /health with huge Content-Length or chunked body never starves connection slots" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;

    var fake: FakeEngineState = .{ .gpa = gpa, .io = io, .initial_mode = .normal };
    g_fake_state = &fake;
    defer g_fake_state = null;

    var host = try qs.EngineHost.open(gpa, &fake_engine_table, .{
        .model_dir = "m",
        .served_model_name = "health-dos-model",
    }, 1700000000, null);
    defer host.close();

    var tok = makeMockTokenizerFor(&fake);
    defer tok.deinit();

    var srv = try qs.HttpServer.bind(gpa, io, &host, &tok, .{
        .host = "127.0.0.1",
        .port = 0,
        .max_connections = 2,
        .max_body_bytes = 4096,
        .finish_idle_timeout_ms = 100,
        .api_key = "secret-key",
        .diag_sink = &g_quiet_sink,
    });
    const port = srv.boundPort();
    const srv_thread = try std.Thread.spawn(.{}, qs.HttpServer.serve, .{&srv});
    defer {
        srv.stop();
        srv_thread.join();
        srv.deinit();
    }

    const addr = std.Io.net.IpAddress{ .ip4 = .loopback(port) };

    // Attacker 1: unauthenticated GET /health with 10 GiB Content-Length (and no body sent).
    const s1 = try addr.connect(io, .{ .mode = .stream });
    defer s1.close(io);
    {
        var wbuf: [512]u8 = undefined;
        var sw = s1.writer(io, &wbuf);
        try sw.interface.print(
            "GET /health HTTP/1.1\r\nHost: 127.0.0.1:{d}\r\nContent-Length: 10737418240\r\n\r\n",
            .{port},
        );
        try sw.interface.flush();
    }

    // Attacker 2: unauthenticated GET /health with Transfer-Encoding: chunked (and no body sent).
    const s2 = try addr.connect(io, .{ .mode = .stream });
    defer s2.close(io);
    {
        var wbuf: [512]u8 = undefined;
        var sw = s2.writer(io, &wbuf);
        try sw.interface.print(
            "GET /health HTTP/1.1\r\nHost: 127.0.0.1:{d}\r\nTransfer-Encoding: chunked\r\n\r\n",
            .{port},
        );
        try sw.interface.flush();
    }

    const r1 = try readWithPollTimeout(gpa, s1.socket.handle, 1000);
    defer gpa.free(r1);
    const r2 = try readWithPollTimeout(gpa, s2.socket.handle, 1000);
    defer gpa.free(r2);

    try std.testing.expect(std.mem.startsWith(u8, r1, "HTTP/1.1 413"));
    try std.testing.expect(containsIgnoreCase(r1, "connection: close"));
    try std.testing.expect(std.mem.startsWith(u8, r2, "HTTP/1.1 400"));
    try std.testing.expect(containsIgnoreCase(r2, "connection: close"));
    // s1 and s2 stay open, but the server gives their slots back after `finish_idle_timeout_ms` (#1969).
    try waitForConnectionCount(&srv, 0);

    // Attacker 3: small non-zero Content-Length on GET /health must also fail closed immediately.
    const s3 = try addr.connect(io, .{ .mode = .stream });
    defer s3.close(io);
    {
        var wbuf: [512]u8 = undefined;
        var sw = s3.writer(io, &wbuf);
        try sw.interface.print(
            "GET /health HTTP/1.1\r\nHost: 127.0.0.1:{d}\r\nContent-Length: 16\r\n\r\n",
            .{port},
        );
        try sw.interface.flush();
        const r3 = try readWithPollTimeout(gpa, s3.socket.handle, 1000);
        defer gpa.free(r3);
        try std.testing.expect(std.mem.startsWith(u8, r3, "HTTP/1.1 400"));
        try std.testing.expect(containsIgnoreCase(r3, "connection: close"));
    }
    // s3 gives its slot back too. Below, a request that has its answer can still hold one slot for a moment.
    try waitForConnectionCount(&srv, 0);

    // With s1, s2 and s3 still open locally, an authenticated client succeeds.
    {
        var r_auth = try sendRawHttp(gpa, io, port, "GET", "/v1/models", null, "secret-key");
        defer r_auth.deinit(gpa);
        try std.testing.expectEqual(@as(u16, 200), r_auth.status);
    }
    // Normal GET /health without a body (and with Content-Length: 0) still succeeds with 200.
    {
        var r_ok = try sendRawHttp(gpa, io, port, "GET", "/health", null, null);
        defer r_ok.deinit(gpa);
        try std.testing.expectEqual(@as(u16, 200), r_ok.status);
        var r_zero = try sendRawHttp(gpa, io, port, "GET", "/health", "", null);
        defer r_zero.deinit(gpa);
        try std.testing.expectEqual(@as(u16, 200), r_zero.status);
    }
}

test "http (#1913): stop() lets a running stream write its cancelled event and closes an idle connection at once" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;

    for ([_]struct { path: []const u8, body: []const u8 }{
        .{ .path = "/v1/completions", .body = "{\"model\":\"stop-model\",\"prompt\":\"go\",\"stream\":true}" },
        .{ .path = "/v1/chat/completions", .body = "{\"model\":\"stop-model\",\"messages\":[{\"role\":\"user\",\"content\":\"go\"}],\"stream\":true}" },
    }) |c| {
        errdefer std.debug.print("{s}\n", .{c.path});
        var fake: FakeEngineState = .{
            .gpa = gpa,
            .io = io,
            .initial_mode = .hold_until_cancel,
            .context_window = 128,
            .vocab_size = 512,
            .caps = .{ .owns_tokenizer = true, .owns_template = true },
        };
        g_fake_state = &fake;
        defer g_fake_state = null;
        var host = try qs.EngineHost.open(gpa, &fake_engine_table, .{ .model_dir = "m", .served_model_name = "stop-model" }, 1700000000, null);
        defer host.close();
        var tok = makeMockTokenizerFor(&fake);
        defer tok.deinit();
        const chat_tpl = makeMockChatTemplate(&fake);
        var log_buf: CaptureLogBuf = .{ .gpa = gpa };
        defer log_buf.deinit();
        var log_sink = log_buf.sink();

        // The drain limit is far away, so only an idle connection that closes at once lets the server end in time.
        var srv = try qs.HttpServer.bind(gpa, io, &host, &tok, .{
            .host = "127.0.0.1",
            .port = 0,
            .chat_template = .{ .available = &chat_tpl },
            .diag_sink = &log_sink,
            .shutdown_drain_ms = 60_000,
        });
        const addr = std.Io.net.IpAddress{ .ip4 = .loopback(srv.boundPort()) };
        const srv_thread = try std.Thread.spawn(.{}, qs.HttpServer.serve, .{&srv});
        var joined = false;
        defer {
            srv.stop();
            if (!joined) srv_thread.join();
            srv.deinit();
        }

        const idle = try addr.connect(io, .{ .mode = .stream });
        defer idle.close(io);
        var idle_wbuf: [128]u8 = undefined;
        var idle_w = idle.writer(io, &idle_wbuf);
        try idle_w.interface.writeAll("GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n");
        try idle_w.interface.flush();
        var idle_rbuf: [512]u8 = undefined;
        var idle_r = idle.reader(io, &idle_rbuf);
        try std.testing.expect(std.mem.indexOf(u8, try idle_r.interface.peekGreedy(12), "200 OK") != null);

        const conn = try addr.connect(io, .{ .mode = .stream });
        defer conn.close(io);
        var wbuf: [1024]u8 = undefined;
        var sw = conn.writer(io, &wbuf);
        try sw.interface.print("POST {s} HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nContent-Length: {d}\r\n\r\n{s}", .{ c.path, c.body.len, c.body });
        try sw.interface.flush();
        var rbuf: [2048]u8 = undefined;
        var sr = conn.reader(io, &rbuf);
        var raw: std.ArrayList(u8) = .empty;
        defer raw.deinit(gpa);
        while (std.mem.indexOf(u8, raw.items, "Hello") == null) {
            const chunk = try sr.interface.peekGreedy(1);
            try raw.appendSlice(gpa, chunk);
            sr.interface.toss(chunk.len);
        }

        const t0_ms = std.Io.Clock.awake.now(io).toMilliseconds();
        srv.stop();
        while (true) {
            const chunk = sr.interface.peekGreedy(1) catch break;
            try raw.appendSlice(gpa, chunk);
            sr.interface.toss(chunk.len);
        }
        srv_thread.join();
        joined = true;
        try std.testing.expect(std.Io.Clock.awake.now(io).toMilliseconds() - t0_ms < 30_000);

        try std.testing.expect(std.mem.endsWith(u8, raw.items, "0\r\n\r\n"));
        const cancelled = std.mem.indexOf(u8, raw.items, "\"finish_reason\":\"cancelled\"") orelse return error.TestUnexpectedResult;
        const done = std.mem.indexOf(u8, raw.items, "data: [DONE]\n\n") orelse return error.TestUnexpectedResult;
        try std.testing.expect(cancelled < done);
        try std.testing.expect(std.mem.indexOf(u8, log_buf.buf.items, "finish=cancelled") != null);
        try fake.expectNoWaitTimeout();
    }
}

test "http (#1913): a client that does not read holds up stop() only for the drain time" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;

    var fake: FakeEngineState = .{ .gpa = gpa, .io = io, .initial_mode = .normal };
    g_fake_state = &fake;
    defer g_fake_state = null;
    var host = try qs.EngineHost.open(gpa, &fake_engine_table, .{ .model_dir = "m", .served_model_name = "slow-model" }, 1700000000, null);
    defer host.close();
    var tok = makeMockTokenizerFor(&fake);
    defer tok.deinit();
    var srv = try qs.HttpServer.bind(gpa, io, &host, &tok, .{
        .host = "127.0.0.1",
        .port = 0,
        .diag_sink = &g_quiet_sink,
        .shutdown_drain_ms = 100,
    });
    const addr = std.Io.net.IpAddress{ .ip4 = .loopback(srv.boundPort()) };
    const srv_thread = try std.Thread.spawn(.{}, qs.HttpServer.serve, .{&srv});
    defer {
        srv.stop();
        srv_thread.join();
        srv.deinit();
    }
    const conn = try addr.connect(io, .{ .mode = .stream });
    defer conn.close(io);

    // Send requests and never read. When the server takes no more bytes, it is blocked in the write of an answer.
    const one = "GET /v1/models HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n";
    const fd = conn.socket.handle;
    var sent: usize = 0;
    while (true) {
        var pfd = [_]std.posix.pollfd{.{ .fd = fd, .events = std.posix.POLL.OUT, .revents = 0 }};
        if (try std.posix.poll(&pfd, 1_000) == 0) break;
        const at = sent % one.len;
        const rc = std.c.send(fd, one[at..].ptr, one.len - at, std.posix.MSG.DONTWAIT);
        if (rc < 0) {
            try std.testing.expectEqual(std.posix.E.AGAIN, std.posix.errno(rc));
            continue;
        }
        sent += @intCast(rc);
        try std.testing.expect(sent < 256 * 1024 * 1024);
    }

    srv.stop();
    const deadline_ms = std.Io.Clock.awake.now(io).toMilliseconds() + 10_000;
    while (true) {
        srv.mu.lockUncancelable(io);
        const left = srv.active_connections;
        srv.mu.unlock(io);
        if (left == 0) break;
        // On failure the client closes first, which ends the blocked write.
        if (std.Io.Clock.awake.now(io).toMilliseconds() >= deadline_ms) return error.TestUnexpectedResult;
        io.sleep(std.Io.Duration.fromMilliseconds(5), .awake) catch {};
    }
}

test "http: a streamed answer to an HTTP/1.0 client is not chunked and ends with the close" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;

    var fake: FakeEngineState = .{ .gpa = gpa, .io = io, .initial_mode = .normal };
    g_fake_state = &fake;
    defer g_fake_state = null;
    var host = try qs.EngineHost.open(gpa, &fake_engine_table, .{ .model_dir = "m", .served_model_name = "old-client-model" }, 1700000000, null);
    defer host.close();
    var tok = makeMockTokenizerFor(&fake);
    defer tok.deinit();
    var srv = try qs.HttpServer.bind(gpa, io, &host, &tok, .{ .host = "127.0.0.1", .port = 0, .diag_sink = &g_quiet_sink });
    const addr = std.Io.net.IpAddress{ .ip4 = .loopback(srv.boundPort()) };
    const srv_thread = try std.Thread.spawn(.{}, qs.HttpServer.serve, .{&srv});
    defer {
        srv.stop();
        srv_thread.join();
        srv.deinit();
    }

    const body = "{\"model\":\"old-client-model\",\"prompt\":\"hello\",\"max_tokens\":3,\"stream\":true}";
    for ([_][]const u8{ "", "Connection: keep-alive\r\n" }) |header| {
        const conn = try addr.connect(io, .{ .mode = .stream });
        defer conn.close(io);
        var wbuf: [512]u8 = undefined;
        var sw = conn.writer(io, &wbuf);
        try sw.interface.print("POST /v1/completions HTTP/1.0\r\n{s}Content-Length: {d}\r\n\r\n{s}", .{ header, body.len, body });
        try sw.interface.flush();

        const raw = try readWithPollTimeout(gpa, conn.socket.handle, 5_000);
        defer gpa.free(raw);
        // Without a length or chunks, only the close tells the client that the answer is complete.
        var pfd = [_]std.posix.pollfd{.{ .fd = conn.socket.handle, .events = std.posix.POLL.IN, .revents = 0 }};
        try std.testing.expectEqual(@as(usize, 1), try std.posix.poll(&pfd, 0));

        const head_end = std.mem.indexOf(u8, raw, "\r\n\r\n") orelse return error.TestUnexpectedResult;
        try std.testing.expect(!containsIgnoreCase(raw[0..head_end], "transfer-encoding"));
        var events = std.mem.splitSequence(u8, raw[head_end + 4 ..], "\n\n");
        var last: []const u8 = "";
        while (events.next()) |event| {
            if (event.len == 0) continue;
            try std.testing.expect(std.mem.startsWith(u8, event, "data: "));
            last = event;
        }
        try std.testing.expectEqualStrings("data: [DONE]", last);
    }
}

test "http (#1618 point 3): rapid bind/serve/stop cycles never race listener close with accept" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;

    var fake: FakeEngineState = .{ .gpa = gpa, .io = io, .initial_mode = .normal };
    g_fake_state = &fake;
    defer g_fake_state = null;

    var host = try qs.EngineHost.open(gpa, &fake_engine_table, .{
        .model_dir = "m",
        .served_model_name = "stop-race-model",
    }, 1700000000, null);
    defer host.close();

    var tok = makeMockTokenizerFor(&fake);
    defer tok.deinit();

    var iter: usize = 0;
    while (iter < 30) : (iter += 1) {
        var srv = try qs.HttpServer.bind(gpa, io, &host, &tok, .{
            .host = "127.0.0.1",
            .port = 0,
            .diag_sink = &g_quiet_sink,
        });
        const port = srv.boundPort();
        const t = try std.Thread.spawn(.{}, qs.HttpServer.serve, .{&srv});
        if (iter % 3 == 0) {
            var r = try sendRawHttp(gpa, io, port, "GET", "/health", null, null);
            defer r.deinit(gpa);
            try std.testing.expectEqual(@as(u16, 200), r.status);
        } else if (iter % 3 == 1) {
            io.sleep(std.Io.Duration.fromMilliseconds(1), .awake) catch {};
        }
        srv.stop();
        t.join();
        srv.deinit();
    }
}

test "http (#1618 point 4): shutdown racing between registerInflight and host.submit still cancels submitted job" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;

    var fake: FakeEngineState = .{ .gpa = gpa, .io = io, .initial_mode = .hold_prefill_until_cancel };
    g_fake_state = &fake;
    defer g_fake_state = null;

    var host = try qs.EngineHost.open(gpa, &fake_engine_table, .{
        .model_dir = "m",
        .served_model_name = "submit-race-model",
    }, 1700000000, null);
    defer host.close();

    var tok = makeMockTokenizerFor(&fake);
    defer tok.deinit();

    var srv = try qs.HttpServer.bind(gpa, io, &host, &tok, .{
        .host = "127.0.0.1",
        .port = 0,
        .diag_sink = &g_quiet_sink,
    });
    const port = srv.boundPort();

    const RaceHook = struct {
        srv: *qs.HttpServer,
        fired: std.atomic.Value(bool) = .init(false),
        fn preSubmit(ctx: *anyopaque) void {
            const self: *@This() = @ptrCast(@alignCast(ctx));
            if (!self.fired.swap(true, .acq_rel)) {
                // Trigger shutdown right in the window after registerInflight() and before
                // fakeSubmit() registers the job inside the engine.
                self.srv.stop();
            }
        }
    };
    var hook: RaceHook = .{ .srv = &srv };
    fake.pre_submit_ctx = @ptrCast(&hook);
    fake.pre_submit_fn = RaceHook.preSubmit;
    defer {
        fake.pre_submit_fn = null;
        fake.pre_submit_ctx = null;
    }

    const srv_thread = try std.Thread.spawn(.{}, qs.HttpServer.serve, .{&srv});

    const ClientArgs = struct { gpa: Allocator, io: std.Io, port: u16 };
    const client_thread = try std.Thread.spawn(.{}, struct {
        fn run(a: ClientArgs) void {
            const body = "{\"model\":\"submit-race-model\",\"prompt\":\"hi\",\"stream\":false,\"max_tokens\":4}";
            if (sendRawHttp(a.gpa, a.io, a.port, "POST", "/v1/completions", body, null)) |resp| {
                var r = resp;
                r.deinit(a.gpa);
            } else |_| {}
        }
    }.run, .{ClientArgs{ .gpa = gpa, .io = io, .port = port }});

    srv_thread.join();
    client_thread.join();
    srv.deinit();

    try std.testing.expect(hook.fired.load(.acquire));
    try fake.expectNoWaitTimeout();
    try std.testing.expect(fake.finished_count.load(.acquire) >= 1);
}

test "http (#1618 point 5): client TCP disconnect during blocked prefill cancels non-streaming and streaming jobs" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;

    var fake: FakeEngineState = .{ .gpa = gpa, .io = io, .initial_mode = .hold_prefill_until_cancel };
    g_fake_state = &fake;
    defer g_fake_state = null;

    var host = try qs.EngineHost.open(gpa, &fake_engine_table, .{
        .model_dir = "m",
        .served_model_name = "prefill-disc-model",
    }, 1700000000, null);
    defer host.close();

    var tok = makeMockTokenizerFor(&fake);
    defer tok.deinit();

    var srv = try qs.HttpServer.bind(gpa, io, &host, &tok, .{
        .host = "127.0.0.1",
        .port = 0,
        .diag_sink = &g_quiet_sink,
    });
    const port = srv.boundPort();
    const srv_thread = try std.Thread.spawn(.{}, qs.HttpServer.serve, .{&srv});
    defer {
        srv.stop();
        srv_thread.join();
        srv.deinit();
    }

    const bodies = [_][]const u8{
        "{\"model\":\"prefill-disc-model\",\"prompt\":\"hi\",\"stream\":false,\"max_tokens\":4}",
        "{\"model\":\"prefill-disc-model\",\"prompt\":\"hi\",\"stream\":true,\"max_tokens\":4}",
    };

    for (bodies, 0..) |body, idx| {
        const expected_submits: u32 = @intCast(idx + 1);
        const expected_finishes: u32 = @intCast(idx + 1);

        const addr = std.Io.net.IpAddress{ .ip4 = .loopback(port) };
        const stream = try addr.connect(io, .{ .mode = .stream });
        {
            var wbuf: [1024]u8 = undefined;
            var sw = stream.writer(io, &wbuf);
            try sw.interface.print(
                "POST /v1/completions HTTP/1.1\r\nHost: 127.0.0.1:{d}\r\nContent-Type: application/json\r\nContent-Length: {d}\r\n\r\n{s}",
                .{ port, body.len, body },
            );
            try sw.interface.flush();
        }

        // Wait until the engine has received the job and is parked in prefill.
        const sub_deadline = std.Io.Clock.awake.now(io).toMilliseconds() + 1500;
        while (fake.submit_count.load(.acquire) < expected_submits) {
            if (std.Io.Clock.awake.now(io).toMilliseconds() >= sub_deadline) {
                stream.close(io);
                return error.TestUnexpectedResult;
            }
            io.sleep(std.Io.Duration.fromMilliseconds(5), .awake) catch {};
        }

        // Drop the client TCP connection while prefill is still blocked (zero tokens emitted).
        stream.close(io);

        // Server MUST notice client disconnect, cancel the engine job, and drain without stop().
        const fin_deadline = std.Io.Clock.awake.now(io).toMilliseconds() + 1500;
        while (fake.finished_count.load(.acquire) < expected_finishes) {
            if (std.Io.Clock.awake.now(io).toMilliseconds() >= fin_deadline) {
                return error.TestUnexpectedResult;
            }
            io.sleep(std.Io.Duration.fromMilliseconds(10), .awake) catch {};
        }
        srv.waitConnectionsDrained();
        try std.testing.expect(fake.running_cancel_observed.load(.acquire) >= expected_finishes);
        try fake.expectNoWaitTimeout();
    }
}

test "cli: the help and the parsers agree on every option of qsrv, bench and recipe show (#2090)" {
    const gpa = std.testing.allocator;
    // The sentences of the help that list options.
    const recipe_part = blk: {
        const start = std.mem.indexOf(u8, qs.cli.USAGE, "The recipe options are").?;
        break :blk qs.cli.USAGE[start..std.mem.indexOfPos(u8, qs.cli.USAGE, start, "\n\n").?];
    };
    const bench_part = blk: {
        const start = std.mem.indexOf(u8, qs.cli.USAGE, "bench takes every option below but these: ").?;
        break :blk qs.cli.USAGE[start..std.mem.indexOfPos(u8, qs.cli.USAGE, start, "\n").?];
    };
    for (qs.cli.OPTIONS) |o| {
        errdefer std.debug.print("option {s}\n", .{o.flag});
        const number = if (o.value) |v| std.mem.startsWith(u8, v, "<u") else false;
        const with_value = [_][]const u8{ o.flag, if (number) "1" else "x" };
        const args: []const []const u8 = if (o.value == null) with_value[0..1] else &with_value;
        for ([_]struct { prefix: []const []const u8, taken: bool }{
            .{ .prefix = &.{}, .taken = true },
            .{ .prefix = &.{"bench"}, .taken = o.bench },
            .{ .prefix = &.{ "recipe", "show" }, .taken = o.recipe },
            .{ .prefix = &.{ "recipe", "help" }, .taken = o.recipe },
        }) |command| {
            const all = try std.mem.concat(gpa, []const u8, &.{ command.prefix, args });
            defer gpa.free(all);
            if (command.taken) _ = try qs.cli.parseCommand(all) else try std.testing.expectError(error.UnknownFlag, qs.cli.parseCommand(all));
        }

        const line = try std.fmt.allocPrint(gpa, "\n  {s} ", .{o.flag});
        defer gpa.free(line);
        try std.testing.expect(std.mem.indexOf(u8, qs.cli.USAGE, line) != null);
        try std.testing.expectEqual(o.recipe, listsFlag(recipe_part, o.flag));
        try std.testing.expectEqual(!o.bench, listsFlag(bench_part, o.flag));
    }
    try std.testing.expect(std.mem.indexOf(u8, qs.cli.USAGE, "every route except /health") != null);
}

fn listsFlag(text: []const u8, flag: []const u8) bool {
    var words = std.mem.tokenizeAny(u8, text, " ,.\n");
    while (words.next()) |word| if (std.mem.eql(u8, word, flag)) return true;
    return false;
}

test "cli: --prompt-logits-dump flag, help text, and option merge" {
    const gpa = std.testing.allocator;

    // Help text includes the required diagnostic warning verbatim.
    try std.testing.expect(std.mem.indexOf(u8, qs.cli.USAGE, "diagnostic: writes the logits of every echoed prompt") != null);

    // Off by default.
    const def_args = try qs.cli.parseArgs(&.{});
    try std.testing.expect(def_args.prompt_logits_dump == null);

    // Parsed on serve.
    const on_args = try qs.cli.parseArgs(&.{ "--prompt-logits-dump", "/tmp/kld.bin" });
    try std.testing.expectEqualStrings("/tmp/kld.bin", on_args.prompt_logits_dump.?);

    // Duplicate & empty rejected; rejected on bench.
    try std.testing.expectError(error.DuplicateFlag, qs.cli.parseArgs(&.{
        "--prompt-logits-dump", "/tmp/a.bin", "--prompt-logits-dump", "/tmp/b.bin",
    }));
    try std.testing.expectError(error.InvalidValue, qs.cli.parseArgs(&.{ "--prompt-logits-dump", "" }));
    try std.testing.expectError(error.UnknownFlag, qs.cli.parseBenchArgs(&.{
        "--prompts", "/tmp/w", "--prompt-logits-dump", "/tmp/a.bin",
    }));

    // Merging into existing options_json preserves existing keys and escapes path.
    const merged = try qs.recipes.mergeEngineOptionStringAlloc(gpa, "{\"route\":\"metal\"}", "prompt_logits_dump", "/tmp/kld.bin");
    defer gpa.free(merged);
    try std.testing.expect(std.mem.indexOf(u8, merged, "\"route\":\"metal\"") != null);
    try std.testing.expect(std.mem.indexOf(u8, merged, "\"prompt_logits_dump\":\"/tmp/kld.bin\"") != null);
}

test "http: POST /tokenize, integer-array prompt, echo N+1 logprobs, and vocab/context validation" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;

    var fake: FakeEngineState = .{ .gpa = gpa, .io = io, .initial_mode = .normal, .context_window = 16, .vocab_size = 512 };
    const prev = g_fake_state;
    g_fake_state = &fake;
    defer g_fake_state = prev;

    var host = try qs.EngineHost.open(gpa, &fake_engine_table, .{ .model_dir = "m", .served_model_name = "kld-model" }, 1700000000, null);
    defer host.close();
    var tok = makeMockTokenizerFor(&fake);

    var quiet_sink = qs.diag.LogSink.discard();
    var srv = try qs.HttpServer.bind(gpa, io, &host, &tok, .{
        .host = "127.0.0.1",
        .port = 0,
        .diag_sink = &quiet_sink,
    });
    defer srv.deinit();
    const port = srv.bound_port;

    const th = try std.Thread.spawn(.{}, qs.HttpServer.serve, .{&srv});
    defer {
        srv.stop();
        th.join();
    }

    // 1. POST /tokenize on non-empty text and empty string (bos_of probe).
    {
        var r = try sendRawHttp(gpa, io, port, "POST", "/tokenize", "{\"content\":\"Hi:\",\"add_special\":true}", null);
        defer r.deinit(gpa);
        try std.testing.expectEqual(@as(u16, 200), r.status);
        try std.testing.expectEqualStrings("{\"tokens\":[72,105,58]}\n", r.body);

        var r_empty = try sendRawHttp(gpa, io, port, "POST", "/tokenize", "{\"content\":\"\",\"add_special\":true}", null);
        defer r_empty.deinit(gpa);
        try std.testing.expectEqual(@as(u16, 200), r_empty.status);
        try std.testing.expectEqualStrings("{\"tokens\":[]}\n", r_empty.body);

        var r_get = try sendRawHttp(gpa, io, port, "GET", "/tokenize", null, null);
        defer r_get.deinit(gpa);
        try std.testing.expectEqual(@as(u16, 405), r_get.status);

        var r_bad = try sendRawHttp(gpa, io, port, "POST", "/tokenize", "{\"add_special\":true}", null);
        defer r_bad.deinit(gpa);
        try std.testing.expectEqual(@as(u16, 400), r_bad.status);

        var r_bad_as = try sendRawHttp(gpa, io, port, "POST", "/tokenize", "{\"content\":\"a\",\"add_special\":\"yes\"}", null);
        defer r_bad_as.deinit(gpa);
        try std.testing.expectEqual(@as(u16, 400), r_bad_as.status);
    }

    // 2. POST /v1/completions with integer-array prompt, echo=true, logprobs=1, max_tokens=1 -> N+1 entries.
    {
        const req_json =
            \\{"model":"kld-model","prompt":[72,105,58],"max_tokens":1,"temperature":0,"echo":true,"logprobs":1,"stream":false}
        ;
        var r = try sendRawHttp(gpa, io, port, "POST", "/v1/completions", req_json, null);
        defer r.deinit(gpa);
        try std.testing.expectEqual(@as(u16, 200), r.status);

        const parsed = try std.json.parseFromSlice(std.json.Value, gpa, r.body, .{});
        defer parsed.deinit();
        const choice0 = parsed.value.object.get("choices").?.array.items[0].object;
        const lps = choice0.get("logprobs").?.object;
        const tokens_arr = lps.get("tokens").?.array.items;
        const tok_lps = lps.get("token_logprobs").?.array.items;
        const top_lps = lps.get("top_logprobs").?.array.items;
        const offsets = lps.get("text_offset").?.array.items;

        // N = 3 echoed prompt tokens + 1 generated token = 4 entries (kld_llamacpp.py checks len - 1 == N).
        try std.testing.expectEqual(@as(usize, 4), tokens_arr.len);
        try std.testing.expectEqual(@as(usize, 4), tok_lps.len);
        try std.testing.expectEqual(@as(usize, 4), top_lps.len);
        try std.testing.expectEqual(@as(usize, 4), offsets.len);
        try std.testing.expect(tok_lps[0] == .null);
        try std.testing.expect(tok_lps[1] == .null);
        try std.testing.expect(tok_lps[2] == .null);
        try std.testing.expect(tok_lps[3] == .float);
        try std.testing.expect(top_lps[0] == .null);
        try std.testing.expect(top_lps[3] == .object);
    }

    // 3. Validation on integer-array prompts and required `model`.
    {
        // Omitted `model` stays required -> 400.
        var r_nomodel = try sendRawHttp(gpa, io, port, "POST", "/v1/completions", "{\"prompt\":[72,105],\"max_tokens\":1}", null);
        defer r_nomodel.deinit(gpa);
        try std.testing.expectEqual(@as(u16, 400), r_nomodel.status);

        // Out-of-range token ID (>= vocab_size 512) -> 400.
        var r_oob = try sendRawHttp(gpa, io, port, "POST", "/v1/completions", "{\"model\":\"kld-model\",\"prompt\":[72,512],\"max_tokens\":1}", null);
        defer r_oob.deinit(gpa);
        try std.testing.expectEqual(@as(u16, 400), r_oob.status);

        // Negative token ID -> 400.
        var r_neg = try sendRawHttp(gpa, io, port, "POST", "/v1/completions", "{\"model\":\"kld-model\",\"prompt\":[72,-1],\"max_tokens\":1}", null);
        defer r_neg.deinit(gpa);
        try std.testing.expectEqual(@as(u16, 400), r_neg.status);

        // Empty array -> 400.
        var r_empty = try sendRawHttp(gpa, io, port, "POST", "/v1/completions", "{\"model\":\"kld-model\",\"prompt\":[],\"max_tokens\":1}", null);
        defer r_empty.deinit(gpa);
        try std.testing.expectEqual(@as(u16, 400), r_empty.status);

        // Exceeds context_window (16) -> 400 context_length_exceeded (same limit as text prompt).
        var r_ctx = try sendRawHttp(gpa, io, port, "POST", "/v1/completions", "{\"model\":\"kld-model\",\"prompt\":[1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16],\"max_tokens\":1}", null);
        defer r_ctx.deinit(gpa);
        try std.testing.expectEqual(@as(u16, 400), r_ctx.status);
        try std.testing.expect(std.mem.indexOf(u8, r_ctx.body, "context_length_exceeded") != null);
    }
}

const HttpDumpMockModel = struct {
    const vocab_size: usize = 16;
    const chunk_size: u32 = 4;

    slot_in_use: bool = false,
    slot_tokens: [128]u32 = @splat(0),
    slot_len: u32 = 0,

    fn fillRow(prefix: []const u32, dst: []f32) void {
        var h: u64 = 0x123456789abcdef0;
        for (prefix) |t| {
            h ^= @as(u64, t) +% 0x9e3779b97f4a7c15;
            h *%= 0x100000001b3;
        }
        for (0..vocab_size) |v| {
            const x: i32 = @as(i32, @intCast((h ^ (@as(u64, v) *% 31)) & 0x1ff)) - 256;
            dst[v] = @as(f32, @floatFromInt(x)) / 32.0;
        }
        // Make argmax token 1 (non-EOS; EOS is 15).
        dst[1] = 16.0;
    }

    fn probe(model_dir: qe.Str, _: qe.Str, out_v: *qe.Verdict) callconv(.c) bool {
        if (std.mem.eql(u8, qe.items(u8, model_dir), "http-kld-dump://model")) {
            out_v.* = qe.Verdict.ok;
            return true;
        }
        return false;
    }

    fn loadBytes(_: *const qe.Open, out_bytes: *u64) callconv(.c) qe.Verdict {
        out_bytes.* = 1024;
        return qe.Verdict.ok;
    }

    fn open(_: *const qe.Open, out_info: *qe.QsModelInfo, out_v: *qe.Verdict) callconv(.c) ?*anyopaque {
        const m = std.heap.smp_allocator.create(HttpDumpMockModel) catch {
            out_v.* = qe.Verdict.refuse(.failed, "oom");
            return null;
        };
        m.* = .{};
        const eos = [_]u32{vocab_size - 1};
        out_info.* = .{
            .vocab_size = vocab_size,
            .context_window = 64,
            .max_concurrent = 2,
            .prefill_chunk_size = chunk_size,
            .name = qe.QsModelVtable.encodeName("http-kld-dump"),
            .version = qe.QsModelVtable.encodeVersion("1.0.0"),
        };
        out_info.setEos(&eos);
        out_v.* = qe.Verdict.ok;
        return @ptrCast(m);
    }

    fn close(raw: *anyopaque) callconv(.c) void {
        const m: *HttpDumpMockModel = @ptrCast(@alignCast(raw));
        std.heap.smp_allocator.destroy(m);
    }

    fn allocSlot(raw: *anyopaque, _: u64, _: qe.Span(u32), _: *const qe.CacheHint, out_slot: *u64, out_cached: *u32) callconv(.c) qe.Verdict {
        const m: *HttpDumpMockModel = @ptrCast(@alignCast(raw));
        if (m.slot_in_use) return qe.Verdict.refuse(.busy, "busy");
        m.slot_in_use = true;
        m.slot_len = 0;
        out_slot.* = 1;
        out_cached.* = 0;
        return qe.Verdict.ok;
    }

    fn freeSlot(raw: *anyopaque, _: u64, _: u32, _: u64) callconv(.c) void {
        const m: *HttpDumpMockModel = @ptrCast(@alignCast(raw));
        m.slot_in_use = false;
        m.slot_len = 0;
    }

    fn rewindSlot(raw: *anyopaque, _: u64, new_len: u32) callconv(.c) qe.Verdict {
        const m: *HttpDumpMockModel = @ptrCast(@alignCast(raw));
        m.slot_len = new_len;
        return qe.Verdict.ok;
    }

    fn prefill(
        raw: *anyopaque,
        _: u64,
        tokens: qe.Span(u32),
        pos_offset: u32,
        is_last_chunk: bool,
        out_logits: ?[*]f32,
        out_logits_cap: usize,
        out_logits_len: *usize,
    ) callconv(.c) qe.Verdict {
        const m: *HttpDumpMockModel = @ptrCast(@alignCast(raw));
        out_logits_len.* = 0;
        const toks = qe.items(u32, tokens);
        for (toks, 0..) |t, i| {
            m.slot_tokens[pos_offset + @as(u32, @intCast(i))] = t;
        }
        m.slot_len = pos_offset + @as(u32, @intCast(toks.len));
        if (out_logits) |dst| {
            if (out_logits_cap >= toks.len * vocab_size and (!is_last_chunk or toks.len > 1)) {
                for (0..toks.len) |i| {
                    fillRow(m.slot_tokens[0 .. pos_offset + @as(u32, @intCast(i)) + 1], dst[i * vocab_size .. (i + 1) * vocab_size]);
                }
                out_logits_len.* = toks.len * vocab_size;
            } else if (is_last_chunk) {
                fillRow(m.slot_tokens[0..m.slot_len], dst[0..vocab_size]);
                out_logits_len.* = vocab_size;
            }
        }
        return qe.Verdict.ok;
    }

    fn decodeStep(raw: *anyopaque, _: qe.Span(u64), tokens: qe.Span(u32), out_logits: [*]f32, _: usize, out_logits_len: *usize) callconv(.c) qe.Verdict {
        const m: *HttpDumpMockModel = @ptrCast(@alignCast(raw));
        const toks = qe.items(u32, tokens);
        m.slot_tokens[m.slot_len] = toks[0];
        m.slot_len += 1;
        fillRow(m.slot_tokens[0..m.slot_len], out_logits[0..vocab_size]);
        out_logits_len.* = vocab_size;
        return qe.Verdict.ok;
    }

    fn memoryStats(_: *anyopaque, out: *qe.Memory) callconv(.c) void {
        out.* = .{ .active = 1024, .cache = 0, .peak = 1024 };
    }

    fn vtable() qe.QsModelVtable {
        return .{
            .name = qe.QsModelVtable.encodeName("http-kld-dump"),
            .model_version = qe.QsModelVtable.encodeVersion("1.0.0"),
            .probe = probe,
            .load_bytes = loadBytes,
            .open = open,
            .close = close,
            .alloc_slot = allocSlot,
            .free_slot = freeSlot,
            .rewind_slot = rewindSlot,
            .prefill = prefill,
            .decode_step = decodeStep,
            .memory_stats = memoryStats,
        };
    }
};

/// `HttpDumpMockModel` on the real runtime, with a gate before each decode step. `cancel` lets the running step give its
/// token to the sink before the runtime learns of the cancel. This is the moment in which a sink that answers a cancel
/// with `.stop` makes the engine finish the request as stopped and keep its prefix.
const CancelGateModel = struct {
    var registered: std.atomic.Value(bool) = .init(false);
    var armed: std.atomic.Value(bool) = .init(false);
    var steps_allowed: std.atomic.Value(u32) = .init(0);
    var steps_entered: std.atomic.Value(u32) = .init(0);
    var freed: std.atomic.Value(u32) = .init(0);
    var keep_len: std.atomic.Value(u32) = .init(0);

    fn arm() void {
        steps_allowed.store(0, .release);
        steps_entered.store(0, .release);
        freed.store(0, .release);
        keep_len.store(std.math.maxInt(u32), .release);
        armed.store(true, .release);
    }

    fn pause() void {
        std.testing.io.sleep(std.Io.Duration.fromMilliseconds(1), .awake) catch {};
    }

    fn probe(model_dir: qe.Str, _: qe.Str, out_v: *qe.Verdict) callconv(.c) bool {
        if (!std.mem.eql(u8, qe.items(u8, model_dir), "cancel-gate://model")) return false;
        out_v.* = qe.Verdict.ok;
        return true;
    }

    fn freeSlot(raw: *anyopaque, seq: u64, keep: u32, key: u64) callconv(.c) void {
        keep_len.store(keep, .release);
        _ = freed.fetchAdd(1, .acq_rel);
        HttpDumpMockModel.freeSlot(raw, seq, keep, key);
    }

    fn decodeStep(raw: *anyopaque, seqs: qe.Span(u64), tokens: qe.Span(u32), out_logits: [*]f32, cap: usize, out_len: *usize) callconv(.c) qe.Verdict {
        const n = steps_entered.fetchAdd(1, .acq_rel) + 1;
        while (steps_allowed.load(.acquire) < n) pause();
        return HttpDumpMockModel.decodeStep(raw, seqs, tokens, out_logits, cap, out_len);
    }

    fn cancel(e: *anyopaque, id: u64) callconv(.c) void {
        const first = armed.swap(false, .acq_rel);
        if (first) {
            steps_allowed.store(1, .release);
            while (steps_entered.load(.acquire) < 2 and freed.load(.acquire) == 0) pause();
        }
        qe.builtin_engine.cancel.?(e, id);
        if (first) steps_allowed.store(std.math.maxInt(u32), .release);
    }

    fn vtable() qe.QsModelVtable {
        var vt = HttpDumpMockModel.vtable();
        vt.name = qe.QsModelVtable.encodeName("cancel-gate");
        vt.probe = probe;
        vt.free_slot = freeSlot;
        vt.decode_step = decodeStep;
        return vt;
    }

    const table: qe.Engine = blk: {
        var t = qe.builtin_engine;
        t.cancel = cancel;
        break :blk t;
    };

    fn openHost(gpa: Allocator) !qs.EngineHost {
        if (!registered.swap(true, .acq_rel)) {
            const vt = vtable();
            try std.testing.expectEqual(qe.QS_ENGINE_OK, qe.qs_engine_register_model(&vt));
        }
        return qs.EngineHost.open(gpa, &table, .{ .model_dir = "cancel-gate://model", .served_model_name = "gate-model" }, 1700000000, null);
    }

    fn startRequest(host: *qs.EngineHost) !qs.openai.ActiveGeneration {
        return switch (qs.openai.ActiveGeneration.start(std.testing.io, std.testing.allocator, std.testing.allocator, host, null, &.{ 2, 5, 3 }, 40, .{ .defaults = .{ .temperature = 0 } }, 0, .{ .sink = &g_quiet_sink })) {
            .ok => |g| g,
            .err => error.TestUnexpectedResult,
        };
    }

    fn encode(_: ?*anyopaque, a: Allocator, text: []const u8, _: qs.EncodeOptions) qs.TokenizerError![]u32 {
        const out = try a.alloc(u32, text.len);
        @memset(out, 2);
        return out;
    }

    fn tokenBytes(_: ?*anyopaque, _: u32) ?[]const u8 {
        return "b";
    }

    fn tokenizer() qs.Tokenizer {
        return qs.Tokenizer.initMock(.{ .encode_fn = encode, .token_bytes_fn = tokenBytes });
    }

    /// Lets the engine decode on once the reader has ended the request, by a stop or by a cancel.
    fn openAfterEnd(bridge: *qs.stream_bridge.RequestBridge) void {
        while (!bridge.stop_requested.load(.acquire)) {
            if (!armed.load(.acquire)) return;
            pause();
        }
        steps_allowed.store(std.math.maxInt(u32), .release);
    }
};

test "stop: a matched stop sequence is a normal end, so the engine keeps the prefix of the request" {
    const gpa = std.testing.allocator;
    var host = try CancelGateModel.openHost(gpa);
    defer host.close();
    var tok = CancelGateModel.tokenizer();
    defer tok.deinit();
    const NullEmitter = struct {
        pub fn emitDelta(_: @This(), _: []const u8, _: []const u8, _: ?qs.stream_bridge.LogprobSnapshot, _: usize) !void {}
    };

    for ([_]bool{ false, true }) |stream| {
        var arena_state = std.heap.ArenaAllocator.init(gpa);
        defer arena_state.deinit();
        CancelGateModel.arm();
        var gen = try CancelGateModel.startRequest(&host);
        defer gen.deinit();
        const opener = try std.Thread.spawn(.{}, CancelGateModel.openAfterEnd, .{gen.bridge});
        if (stream) {
            const out = qs.openai.drainStream(arena_state.allocator(), &gen, &tok, &.{"b"}, 0, null, null, NullEmitter{});
            opener.join();
            try std.testing.expectEqualStrings("stop", out.ok.summary.finish_reason);
            try std.testing.expectEqual(qe.Reason.stop, out.ok.terminal.reason);
        } else {
            const out = qs.openai.collectNonStreaming(arena_state.allocator(), &gen, &tok, &.{"b"}, "", null);
            opener.join();
            try std.testing.expectEqualStrings("stop", out.ok.finish_reason);
            try std.testing.expectEqual(qe.Reason.stop, gen.final_terminal.?.reason);
        }
        // The prompt and the first token. The second token was sampled but not decoded.
        try std.testing.expectEqual(@as(u32, 4), CancelGateModel.keep_len.load(.acquire));
    }
}

test "http: a cancel reaches the engine as a cancel, so it does not keep the prefix of the request" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    var host = try CancelGateModel.openHost(gpa);
    defer host.close();
    var tok = CancelGateModel.tokenizer();
    defer tok.deinit();

    // 1. The server cancels after the first token.
    {
        CancelGateModel.arm();
        var gen = try CancelGateModel.startRequest(&host);
        defer gen.deinit();
        try std.testing.expect(gen.bridge.next() == .token);
        const term = gen.cancelAndDrain();
        try std.testing.expectEqual(qe.Reason.cancelled, term.reason);
        try std.testing.expectEqual(@as(u32, 0), CancelGateModel.keep_len.load(.acquire));
    }

    // 2. The client leaves after the first token.
    {
        CancelGateModel.arm();
        var log_buf: CaptureLogBuf = .{ .gpa = gpa };
        defer log_buf.deinit();
        var log_sink = log_buf.sink();
        var srv = try qs.HttpServer.bind(gpa, io, &host, &tok, .{ .host = "127.0.0.1", .port = 0, .diag_sink = &log_sink });
        const srv_thread = try std.Thread.spawn(.{}, qs.HttpServer.serve, .{&srv});
        defer {
            srv.stop();
            srv_thread.join();
            srv.deinit();
        }
        {
            const addr = std.Io.net.IpAddress{ .ip4 = .loopback(srv.boundPort()) };
            const client = try addr.connect(io, .{ .mode = .stream });
            defer client.close(io);
            const body = "{\"model\":\"gate-model\",\"prompt\":[2,5,3],\"max_tokens\":40,\"temperature\":0,\"stream\":true}";
            var wbuf: [512]u8 = undefined;
            var sw = client.writer(io, &wbuf);
            try sw.interface.print("POST /v1/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nContent-Length: {d}\r\n\r\n{s}", .{ body.len, body });
            try sw.interface.flush();
            var rbuf: [1024]u8 = undefined;
            var sr = client.reader(io, &rbuf);
            var seen: std.ArrayList(u8) = .empty;
            defer seen.deinit(gpa);
            while (std.mem.indexOf(u8, seen.items, "\"text\":\"b\"") == null) {
                const chunk = try sr.interface.peekGreedy(1);
                try seen.appendSlice(gpa, chunk);
                sr.interface.toss(chunk.len);
            }
        }
        srv.waitConnectionsDrained();
        try std.testing.expect(!CancelGateModel.armed.load(.acquire));
        try std.testing.expectEqual(@as(u32, 1), CancelGateModel.freed.load(.acquire));
        try std.testing.expectEqual(@as(u32, 0), CancelGateModel.keep_len.load(.acquire));
        try std.testing.expect(std.mem.indexOf(u8, log_buf.buf.items, "finish=disconnected") != null);
    }
}

var http_dump_model_registered: std.atomic.Value(bool) = .init(false);

test "http: end-to-end /v1/completions echo+logprobs writes MSLGT001 prompt logits dump across chunk border" {
    if (!http_dump_model_registered.swap(true, .acq_rel)) {
        const vt = HttpDumpMockModel.vtable();
        try std.testing.expectEqual(qe.QS_ENGINE_OK, qe.qs_engine_register_model(&vt));
    }

    const gpa = std.testing.allocator;
    const io = std.testing.io;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root_path = try std.fmt.allocPrint(gpa, ".zig-cache/tmp/{s}", .{&tmp.sub_path});
    defer gpa.free(root_path);
    const dump_path = try std.fmt.allocPrint(gpa, "{s}/http_kld.bin", .{root_path});
    defer gpa.free(dump_path);
    const opts_json = try qs.recipes.mergeEngineOptionStringAlloc(gpa, "", "prompt_logits_dump", dump_path);
    defer gpa.free(opts_json);

    var verdict: qe.Verdict = .{};
    var host = try qs.EngineHost.open(gpa, &qe.builtin_engine, .{
        .model_dir = "http-kld-dump://model",
        .served_model_name = "http-kld-model",
        .max_concurrent = 2,
        .options_json = opts_json,
    }, 1700000000, &verdict);
    defer host.close();
    try std.testing.expect(host.info.caps.prompt_logprobs);
    try std.testing.expectEqual(@as(u32, 1), host.info.max_concurrent);

    const SmallTok = struct {
        /// Adds token 14 at the start of every text, as a tokenizer with a BOS token does.
        fn enc(_: ?*anyopaque, a: Allocator, text: []const u8, _: qs.EncodeOptions) qs.TokenizerError![]u32 {
            const out = try a.alloc(u32, text.len + 1);
            out[0] = 14;
            for (text, out[1..]) |c, *id| id.* = c % 15;
            return out;
        }
        fn bytes(_: ?*anyopaque, id: u32) ?[]const u8 {
            const tbl = [_][]const u8{ "a", "b", "c", "d", "e", "f", "g", "h", "i", "j", "k", "l", "m", "n", "o", "<eos>" };
            return if (id < tbl.len) tbl[id] else "";
        }
    };
    var tok = qs.Tokenizer.initMock(.{
        .encode_fn = SmallTok.enc,
        .token_bytes_fn = SmallTok.bytes,
    });

    var quiet_sink = qs.diag.LogSink.discard();
    var srv = try qs.HttpServer.bind(gpa, io, &host, &tok, .{
        .host = "127.0.0.1",
        .port = 0,
        .diag_sink = &quiet_sink,
        .prompt_logits_dump_enabled = true,
    });
    defer srv.deinit();
    const port = srv.bound_port;

    const th = try std.Thread.spawn(.{}, qs.HttpServer.serve, .{&srv});
    defer {
        srv.stop();
        th.join();
    }

    // While --prompt-logits-dump is on:
    // - echo without logprobs is refused (400, param=logprobs)
    // - stream=true with echo and logprobs is refused (400, param=stream)
    {
        var r_nolog = try sendRawHttp(gpa, io, port, "POST", "/v1/completions",
            \\{"model":"http-kld-model","prompt":[2,5,1],"max_tokens":1,"echo":true,"stream":false}
        , null);
        defer r_nolog.deinit(gpa);
        try std.testing.expectEqual(@as(u16, 400), r_nolog.status);
        try std.testing.expect(std.mem.indexOf(u8, r_nolog.body, "\"param\":\"logprobs\"") != null);

        var r_stream = try sendRawHttp(gpa, io, port, "POST", "/v1/completions",
            \\{"model":"http-kld-model","prompt":[2,5,1],"max_tokens":1,"echo":true,"logprobs":1,"stream":true}
        , null);
        defer r_stream.deinit(gpa);
        try std.testing.expectEqual(@as(u16, 400), r_stream.status);
        try std.testing.expect(std.mem.indexOf(u8, r_stream.body, "\"param\":\"stream\"") != null);

        // Dump file stays empty after refused requests.
        try std.testing.expectEqual(@as(u64, 0), try qe.logits_dump.currentSize(gpa, dump_path));
    }

    // The tokenizer adds a BOS token to a text. A prompt of ids gets none: 6 ids give 5 rows below.
    {
        var r_tok = try sendRawHttp(gpa, io, port, "POST", "/tokenize", "{\"content\":\"a\"}", null);
        defer r_tok.deinit(gpa);
        try std.testing.expectEqualStrings("{\"tokens\":[14,7]}", std.mem.trim(u8, r_tok.body, " \r\n"));
    }

    // Send 6-token integer-array prompt across chunk_size=4 -> expect 6+1=7 logprob tokens and 5 dumped rows.
    const prompt_ids = [_]u32{ 2, 5, 1, 9, 4, 7 };
    const req_json =
        \\{"model":"http-kld-model","prompt":[2,5,1,9,4,7],"max_tokens":1,"temperature":0,"echo":true,"logprobs":1,"stream":false}
    ;
    var r = try sendRawHttp(gpa, io, port, "POST", "/v1/completions", req_json, null);
    defer r.deinit(gpa);
    try std.testing.expectEqual(@as(u16, 200), r.status);

    const parsed = try std.json.parseFromSlice(std.json.Value, gpa, r.body, .{});
    defer parsed.deinit();
    const lps = parsed.value.object.get("choices").?.array.items[0].object.get("logprobs").?.object;
    try std.testing.expectEqual(@as(usize, prompt_ids.len + 1), lps.get("tokens").?.array.items.len);

    var loaded = try qe.logits_dump.readAllAlloc(gpa, dump_path, 1024 * 1024);
    defer loaded.deinit(gpa);
    try std.testing.expectEqual(@as(u32, prompt_ids.len - 1), loaded.rows);
    try std.testing.expectEqual(@as(u32, HttpDumpMockModel.vocab_size), loaded.vocab);

    var expected_row: [HttpDumpMockModel.vocab_size]f32 = undefined;
    for (0..prompt_ids.len - 1) |pos| {
        HttpDumpMockModel.fillRow(prompt_ids[0 .. pos + 1], &expected_row);
        const got_row = loaded.logits[pos * HttpDumpMockModel.vocab_size .. (pos + 1) * HttpDumpMockModel.vocab_size];
        for (got_row, expected_row) |g, w| {
            try std.testing.expectEqual(@as(u32, @bitCast(w)), @as(u32, @bitCast(g)));
        }
    }

    // Two concurrent HTTP echo+logprobs requests sent at once give two whole, separate row sets.
    try tmp.dir.writeFile(io, .{ .sub_path = "http_kld.bin", .data = "" });
    const prompt_a = [_]u32{ 1, 2, 3, 4, 5, 6 }; // 6 tokens -> 5 rows
    const prompt_b = [_]u32{ 7, 8, 9, 10, 11, 12, 13 }; // 7 tokens -> 6 rows
    const body_a =
        \\{"model":"http-kld-model","prompt":[1,2,3,4,5,6],"max_tokens":1,"temperature":0,"echo":true,"logprobs":1,"stream":false}
    ;
    const body_b =
        \\{"model":"http-kld-model","prompt":[7,8,9,10,11,12,13],"max_tokens":1,"temperature":0,"echo":true,"logprobs":1,"stream":false}
    ;
    const ClientTask = struct {
        gpa: Allocator,
        io: std.Io,
        port: u16,
        body: []const u8,
        status: u16 = 0,
        tokens_len: usize = 0,
        failed: bool = false,

        fn run(self: *@This()) void {
            var resp = sendRawHttp(self.gpa, self.io, self.port, "POST", "/v1/completions", self.body, null) catch {
                self.failed = true;
                return;
            };
            defer resp.deinit(self.gpa);
            self.status = resp.status;
            const p = std.json.parseFromSlice(std.json.Value, self.gpa, resp.body, .{}) catch {
                self.failed = true;
                return;
            };
            defer p.deinit();
            self.tokens_len = p.value.object.get("choices").?.array.items[0].object.get("logprobs").?.object.get("tokens").?.array.items.len;
        }
    };
    var ca: ClientTask = .{ .gpa = gpa, .io = io, .port = port, .body = body_a };
    var cb: ClientTask = .{ .gpa = gpa, .io = io, .port = port, .body = body_b };
    const ta = try std.Thread.spawn(.{}, ClientTask.run, .{&ca});
    const tb = try std.Thread.spawn(.{}, ClientTask.run, .{&cb});
    ta.join();
    tb.join();
    try std.testing.expect(!ca.failed and !cb.failed);
    try std.testing.expectEqual(@as(u16, 200), ca.status);
    try std.testing.expectEqual(@as(u16, 200), cb.status);
    try std.testing.expectEqual(@as(usize, prompt_a.len + 1), ca.tokens_len);
    try std.testing.expectEqual(@as(usize, prompt_b.len + 1), cb.tokens_len);

    var conc_loaded = try qe.logits_dump.readAllAlloc(gpa, dump_path, 1024 * 1024);
    defer conc_loaded.deinit(gpa);
    try std.testing.expectEqual(@as(u32, 11), conc_loaded.rows);

    var want_a: [5 * HttpDumpMockModel.vocab_size]f32 = undefined;
    for (0..5) |p| HttpDumpMockModel.fillRow(prompt_a[0 .. p + 1], want_a[p * HttpDumpMockModel.vocab_size .. (p + 1) * HttpDumpMockModel.vocab_size]);
    var want_b: [6 * HttpDumpMockModel.vocab_size]f32 = undefined;
    for (0..6) |p| HttpDumpMockModel.fillRow(prompt_b[0 .. p + 1], want_b[p * HttpDumpMockModel.vocab_size .. (p + 1) * HttpDumpMockModel.vocab_size]);

    const ab_ok = std.mem.eql(u8, std.mem.sliceAsBytes(conc_loaded.logits[0..want_a.len]), std.mem.sliceAsBytes(&want_a)) and
        std.mem.eql(u8, std.mem.sliceAsBytes(conc_loaded.logits[want_a.len..]), std.mem.sliceAsBytes(&want_b));
    const ba_ok = std.mem.eql(u8, std.mem.sliceAsBytes(conc_loaded.logits[0..want_b.len]), std.mem.sliceAsBytes(&want_b)) and
        std.mem.eql(u8, std.mem.sliceAsBytes(conc_loaded.logits[want_b.len..]), std.mem.sliceAsBytes(&want_a));
    try std.testing.expect(ab_ok or ba_ok);
}

test "cli: --version / -V / version subcommand and output formatting" {
    try std.testing.expectEqual(qs.cli.Command.version, try qs.cli.parseCommand(&.{"--version"}));
    try std.testing.expectEqual(qs.cli.Command.version, try qs.cli.parseCommand(&.{"-V"}));
    try std.testing.expectEqual(qs.cli.Command.version, try qs.cli.parseCommand(&.{"version"}));
    try std.testing.expectError(error.UnexpectedPositional, qs.cli.parseCommand(&.{ "--version", "--extra" }));

    var buf: [160]u8 = undefined;
    try std.testing.expectEqualStrings("qsrv 0.1.0 (0123456789ab)\n", try qs.cli.formatVersionLine(&buf, "0.1.0", "0123456789ab"));
    try std.testing.expectEqualStrings("qsrv 0.1.0 (unknown)\n", try qs.cli.formatVersionLine(&buf, "0.1.0", "unknown"));
}

test "http (#1825): malformed request heads return 400 JSON error while incomplete EOF stays silent" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    const Raw = struct {
        fn send(a: Allocator, io_in: std.Io, p: u16, raw_request: []const u8, close_write: bool) ![]u8 {
            const addr = std.Io.net.IpAddress{ .ip4 = .loopback(p) };
            const stream = try addr.connect(io_in, .{ .mode = .stream });
            defer stream.close(io_in);
            var wbuf: [4096]u8 = undefined;
            var sw = stream.writer(io_in, &wbuf);
            try sw.interface.writeAll(raw_request);
            try sw.interface.flush();
            if (close_write) _ = std.c.shutdown(stream.socket.handle, std.posix.SHUT.WR);
            return readWithPollTimeout(a, stream.socket.handle, 1500);
        }
    };

    var fake: FakeEngineState = .{ .gpa = gpa, .io = io, .initial_mode = .normal };
    g_fake_state = &fake;
    defer g_fake_state = null;
    var host = try qs.EngineHost.open(gpa, &fake_engine_table, .{
        .model_dir = "synthetic-model",
        .served_model_name = "test-model",
    }, 1700000000, null);
    defer host.close();
    var tok = makeMockTokenizerFor(&fake);
    defer tok.deinit();

    var srv = try qs.HttpServer.bind(gpa, io, &host, &tok, .{
        .host = "127.0.0.1",
        .port = 0,
        .diag_sink = &g_quiet_sink,
    });
    const port = srv.boundPort();
    const srv_thread = try std.Thread.spawn(.{}, qs.HttpServer.serve, .{&srv});
    defer {
        srv.stop();
        srv_thread.join();
        srv.deinit();
    }

    const bad_heads = [_][]const u8{
        "POST /v1/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: abc\r\n\r\n",
        "POST /v1/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: 99999999999999999999999999\r\n\r\n",
        "FOO /health HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n",
        "GET /health HTTP/2.0\r\nHost: 127.0.0.1\r\n\r\n",
        "POST /v1/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: 2\r\nContent-Length: 3\r\n\r\n{}",
    };
    for (bad_heads) |head| {
        const raw = try Raw.send(gpa, io, port, head, false);
        defer gpa.free(raw);
        try std.testing.expect(std.mem.startsWith(u8, raw, "HTTP/1.1 400"));
        try std.testing.expect(std.mem.indexOf(u8, raw, "\"error\"") != null);
    }

    // Incomplete head followed by EOF stays silent and keeps the server alive.
    {
        const raw = try Raw.send(gpa, io, port, "GET /health HTTP/1.1\r\nHost: 127.0.0.1", true);
        defer gpa.free(raw);
        try std.testing.expectEqual(@as(usize, 0), raw.len);
    }

    var ok = try sendRawHttp(gpa, io, port, "GET", "/health", null, null);
    defer ok.deinit(gpa);
    try std.testing.expectEqual(@as(u16, 200), ok.status);
}

test "http (#1824): bounded request body framing rejects invalid and oversize requests" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    const Raw = struct {
        fn send(a: Allocator, io_in: std.Io, p: u16, raw_request: []const u8) ![]u8 {
            const addr = std.Io.net.IpAddress{ .ip4 = .loopback(p) };
            const stream = try addr.connect(io_in, .{ .mode = .stream });
            defer stream.close(io_in);
            var wbuf: [4096]u8 = undefined;
            var sw = stream.writer(io_in, &wbuf);
            try sw.interface.writeAll(raw_request);
            try sw.interface.flush();
            return readWithPollTimeout(a, stream.socket.handle, 1500);
        }
    };

    var fake: FakeEngineState = .{ .gpa = gpa, .io = io, .initial_mode = .normal };
    g_fake_state = &fake;
    defer g_fake_state = null;
    var host = try qs.EngineHost.open(gpa, &fake_engine_table, .{
        .model_dir = "synthetic-model",
        .served_model_name = "test-model",
    }, 1700000000, null);
    defer host.close();
    var tok = makeMockTokenizerFor(&fake);
    defer tok.deinit();

    // Use max_body_bytes = 64 so exact limit / limit+1 / multi-chunk boundary tests are crisp.
    var srv = try qs.HttpServer.bind(gpa, io, &host, &tok, .{
        .host = "127.0.0.1",
        .port = 0,
        .max_body_bytes = 64,
        .diag_sink = &g_quiet_sink,
    });
    const port = srv.boundPort();
    const srv_thread = try std.Thread.spawn(.{}, qs.HttpServer.serve, .{&srv});
    defer {
        srv.stop();
        srv_thread.join();
        srv.deinit();
    }

    // 1. Overflowing and oversize chunk sizes must return 413 (never panic or wrap).
    const oversize_chunks = [_][]const u8{
        "POST /v1/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nTransfer-Encoding: chunked\r\nContent-Type: application/json\r\n\r\nffffffffffffffff\r\n{",
        "POST /v1/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nTransfer-Encoding: chunked\r\nContent-Type: application/json\r\n\r\nfffffffffffffffe\r\n{",
        "POST /v1/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nTransfer-Encoding: chunked\r\nContent-Type: application/json\r\n\r\n10000000000000000\r\n{",
        "POST /v1/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nTransfer-Encoding: chunked\r\nContent-Type: application/json\r\n\r\n2ffffffffffffffff\r\n{",
        // 0x41 == 65 == max_body_bytes + 1
        "POST /v1/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nTransfer-Encoding: chunked\r\nContent-Type: application/json\r\n\r\n41\r\n{",
        // Multi-chunk sum: 32 + 33 = 65 > 64
        "POST /v1/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nTransfer-Encoding: chunked\r\nContent-Type: application/json\r\n\r\n20\r\n01234567890123456789012345678901\r\n21\r\n012345678901234567890123456789012\r\n0\r\n\r\n",
        // Content-Length boundaries: 65 and maxInt(u64)
        "POST /v1/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: 65\r\nContent-Type: application/json\r\n\r\n{",
        "POST /v1/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: 18446744073709551615\r\nContent-Type: application/json\r\n\r\n{",
    };
    for (oversize_chunks) |req_bytes| {
        const raw = try Raw.send(gpa, io, port, req_bytes);
        defer gpa.free(raw);
        try std.testing.expect(std.mem.startsWith(u8, raw, "HTTP/1.1 413"));
        try std.testing.expect(std.mem.indexOf(u8, raw, "\"error\"") != null);
    }

    // 2. Malformed chunk framing and conflicting TE+CL return 400 (never panic or misparse).
    const bad_chunks = [_][]const u8{
        "POST /v1/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nTransfer-Encoding: chunked\r\nContent-Type: application/json\r\n\r\ng\r\n0123456789abcdef\r\n0\r\n\r\n",
        "POST /v1/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nTransfer-Encoding: chunked\r\nContent-Type: application/json\r\n\r\n\r\n",
        "POST /v1/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nTransfer-Encoding: chunked\r\nContent-Type: application/json\r\n\r\nzzzz\r\n",
        "POST /v1/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nTransfer-Encoding: chunked\r\nContent-Type: application/json\r\n\r\nffffffffffffffffz\r\n",
        "POST /v1/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nTransfer-Encoding: chunked\r\nContent-Type: application/json\r\n\r\n2\r\n{}XX0\r\n\r\n",
        "POST /v1/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nTransfer-Encoding: chunked\r\nContent-Length: 2\r\nContent-Type: application/json\r\n\r\n2\r\n{}\r\n0\r\n\r\n",
        "GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\nTransfer-Encoding: chunked\r\n\r\nffffffffffffffff\r\n{",
    };
    for (bad_chunks) |req_bytes| {
        const raw = try Raw.send(gpa, io, port, req_bytes);
        defer gpa.free(raw);
        try std.testing.expect(std.mem.startsWith(u8, raw, "HTTP/1.1 400"));
        try std.testing.expect(std.mem.indexOf(u8, raw, "\"error\"") != null);
    }

    // 3. Valid multi-chunk JSON body (with chunk extension) at <= max_body_bytes succeeds and preserves keep-alive.
    {
        const addr = std.Io.net.IpAddress{ .ip4 = .loopback(port) };
        const stream = try addr.connect(io, .{ .mode = .stream });
        defer stream.close(io);
        var wbuf: [4096]u8 = undefined;
        var sw = stream.writer(io, &wbuf);
        const body_p1 = "{\"model\":\"test-model\",";
        const body_p2 = "\"prompt\":\"hi\",\"max_tokens\":1}";
        try sw.interface.print(
            "POST /v1/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nTransfer-Encoding: chunked\r\nContent-Type: application/json\r\n\r\n{x};ext=1\r\n{s}\r\n{x}\r\n{s}\r\n0\r\n\r\n" ++
                "GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n",
            .{ body_p1.len, body_p1, body_p2.len, body_p2 },
        );
        try sw.interface.flush();
        const raw = try readWithPollTimeout(gpa, stream.socket.handle, 2000);
        defer gpa.free(raw);
        try std.testing.expect(std.mem.startsWith(u8, raw, "HTTP/1.1 200"));
        try std.testing.expect(std.mem.indexOf(u8, raw, "{\"status\":\"ok\"}") != null);
    }

    // 4. Server remains healthy after all adversarial requests.
    var health = try sendRawHttp(gpa, io, port, "GET", "/health", null, null);
    defer health.deinit(gpa);
    try std.testing.expectEqual(@as(u16, 200), health.status);
}

test "http (#1824): 401 auth refusal with chunked request closes safely" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;

    var fake: FakeEngineState = .{ .gpa = gpa, .io = io, .initial_mode = .normal };
    g_fake_state = &fake;
    defer g_fake_state = null;
    var host = try qs.EngineHost.open(gpa, &fake_engine_table, .{
        .model_dir = "synthetic-model",
        .served_model_name = "test-model",
    }, 1700000000, null);
    defer host.close();
    var tok = makeMockTokenizerFor(&fake);
    defer tok.deinit();

    var srv = try qs.HttpServer.bind(gpa, io, &host, &tok, .{
        .host = "127.0.0.1",
        .port = 0,
        .api_key = "secret-key",
        .diag_sink = &g_quiet_sink,
    });
    const port = srv.boundPort();
    const srv_thread = try std.Thread.spawn(.{}, qs.HttpServer.serve, .{&srv});
    defer {
        srv.stop();
        srv_thread.join();
        srv.deinit();
    }

    const addr = std.Io.net.IpAddress{ .ip4 = .loopback(port) };
    const stream = try addr.connect(io, .{ .mode = .stream });
    defer stream.close(io);
    var wbuf: [4096]u8 = undefined;
    var sw = stream.writer(io, &wbuf);
    try sw.interface.writeAll(
        "POST /v1/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nTransfer-Encoding: chunked\r\nContent-Type: application/json\r\n\r\nffffffffffffffff\r\n{",
    );
    try sw.interface.flush();
    const raw = try readWithPollTimeout(gpa, stream.socket.handle, 1500);
    defer gpa.free(raw);
    try std.testing.expect(std.mem.startsWith(u8, raw, "HTTP/1.1 401"));

    var health = try sendRawHttp(gpa, io, port, "GET", "/health", null, null);
    defer health.deinit(gpa);
    try std.testing.expectEqual(@as(u16, 200), health.status);
}

test "http (#1839): read timeouts enforce head total, body pause, silent idle keep-alive, and unlimited replies" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;

    // Verify default timeout constants match the contract (30 s head, 60 s body pause, 60 s keep-alive).
    try std.testing.expectEqual(@as(u32, 30_000), qs.http_server.DEFAULT_HEAD_READ_TIMEOUT_MS);
    try std.testing.expectEqual(@as(u32, 60_000), qs.http_server.DEFAULT_BODY_IDLE_TIMEOUT_MS);
    try std.testing.expectEqual(@as(u32, 60_000), qs.http_server.DEFAULT_KEEP_ALIVE_IDLE_TIMEOUT_MS);

    var fake: FakeEngineState = .{ .gpa = gpa, .io = io, .initial_mode = .normal };
    g_fake_state = &fake;
    defer g_fake_state = null;
    var host = try qs.EngineHost.open(gpa, &fake_engine_table, .{
        .model_dir = "synthetic-model",
        .served_model_name = "test-model",
    }, 1700000000, null);
    defer host.close();
    var tok = makeMockTokenizerFor(&fake);
    defer tok.deinit();

    var srv = try qs.HttpServer.bind(gpa, io, &host, &tok, .{
        .host = "127.0.0.1",
        .port = 0,
        .head_read_timeout_ms = 100,
        .body_idle_timeout_ms = 100,
        .keep_alive_idle_timeout_ms = 100,
        .diag_sink = &g_quiet_sink,
    });
    const port = srv.boundPort();
    const srv_thread = try std.Thread.spawn(.{}, qs.HttpServer.serve, .{&srv});
    defer {
        srv.stop();
        srv_thread.join();
        srv.deinit();
    }

    // 1. Fresh connection that sends 0 bytes closes silently after head timeout (no 408).
    {
        const addr = std.Io.net.IpAddress{ .ip4 = .loopback(port) };
        const stream = try addr.connect(io, .{ .mode = .stream });
        defer stream.close(io);
        const raw = try readWithPollTimeout(gpa, stream.socket.handle, 1500);
        defer gpa.free(raw);
        try std.testing.expectEqual(@as(usize, 0), raw.len);
    }

    // 2. Slow partial head (trickling bytes every 50 ms < 100 ms limit across the 100 ms total deadline) gets 408 and closes.
    {
        const addr = std.Io.net.IpAddress{ .ip4 = .loopback(port) };
        const stream = try addr.connect(io, .{ .mode = .stream });
        defer stream.close(io);
        var wbuf: [256]u8 = undefined;
        var sw = stream.writer(io, &wbuf);
        try sw.interface.writeAll("GET /health HTTP/1.1\r\n");
        try sw.interface.flush();
        for (0..3) |_| {
            io.sleep(std.Io.Duration.fromMilliseconds(50), .awake) catch {};
            sw.interface.writeAll("X-Slow: 1\r\n") catch break;
            sw.interface.flush() catch break;
        }
        const raw = try readWithPollTimeout(gpa, stream.socket.handle, 1500);
        defer gpa.free(raw);
        try std.testing.expect(std.mem.startsWith(u8, raw, "HTTP/1.1 408"));
        try std.testing.expect(std.mem.indexOf(u8, raw, "\"error\"") != null);
    }

    // 3. Slow Content-Length body stalling mid-body gets 408 and closes.
    {
        const addr = std.Io.net.IpAddress{ .ip4 = .loopback(port) };
        const stream = try addr.connect(io, .{ .mode = .stream });
        defer stream.close(io);
        var wbuf: [256]u8 = undefined;
        var sw = stream.writer(io, &wbuf);
        try sw.interface.writeAll(
            "POST /v1/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nContent-Length: 64\r\n\r\n{\"model\":",
        );
        try sw.interface.flush();
        const raw = try readWithPollTimeout(gpa, stream.socket.handle, 1500);
        defer gpa.free(raw);
        try std.testing.expect(std.mem.startsWith(u8, raw, "HTTP/1.1 408"));
        try std.testing.expect(std.mem.indexOf(u8, raw, "\"error\"") != null);
    }

    // 4. Slow chunked body stalling mid-body gets 408 and closes.
    {
        const addr = std.Io.net.IpAddress{ .ip4 = .loopback(port) };
        const stream = try addr.connect(io, .{ .mode = .stream });
        defer stream.close(io);
        var wbuf: [256]u8 = undefined;
        var sw = stream.writer(io, &wbuf);
        try sw.interface.writeAll(
            "POST /v1/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nTransfer-Encoding: chunked\r\n\r\n9\r\n{\"model\":\r\n",
        );
        try sw.interface.flush();
        const raw = try readWithPollTimeout(gpa, stream.socket.handle, 1500);
        defer gpa.free(raw);
        try std.testing.expect(std.mem.startsWith(u8, raw, "HTTP/1.1 408"));
        try std.testing.expect(std.mem.indexOf(u8, raw, "\"error\"") != null);
    }

    // 5. Idle keep-alive connection closes silently after keep_alive_idle_timeout_ms (no 408).
    {
        const addr = std.Io.net.IpAddress{ .ip4 = .loopback(port) };
        const stream = try addr.connect(io, .{ .mode = .stream });
        defer stream.close(io);
        var wbuf: [256]u8 = undefined;
        var sw = stream.writer(io, &wbuf);
        try sw.interface.writeAll("GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n");
        try sw.interface.flush();
        const raw = try readWithPollTimeout(gpa, stream.socket.handle, 1500);
        defer gpa.free(raw);
        try std.testing.expect(std.mem.startsWith(u8, raw, "HTTP/1.1 200"));
        try std.testing.expect(std.mem.indexOf(u8, raw, "408") == null);
    }

    // 6. Request whose engine answer takes longer than every read limit (260 ms > 100 ms) succeeds 200.
    fake.prefill_delay_ns = 260 * std.time.ns_per_ms;
    defer fake.prefill_delay_ns = 0;
    {
        var slow_resp = try sendRawHttp(
            gpa,
            io,
            port,
            "POST",
            "/v1/completions",
            "{\"model\":\"test-model\",\"prompt\":\"hi\",\"max_tokens\":2}",
            null,
        );
        defer slow_resp.deinit(gpa);
        try std.testing.expectEqual(@as(u16, 200), slow_resp.status);
    }
    {
        var slow_stream = try sendRawHttp(
            gpa,
            io,
            port,
            "POST",
            "/v1/completions",
            "{\"model\":\"test-model\",\"prompt\":\"hi\",\"max_tokens\":2,\"stream\":true}",
            null,
        );
        defer slow_stream.deinit(gpa);
        try std.testing.expectEqual(@as(u16, 200), slow_stream.status);
        try std.testing.expect(std.mem.indexOf(u8, slow_stream.body, "[DONE]") != null);
    }
}

test "http (#1822): server keeps accepting connections after transient EMFILE on accept" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;

    var fake: FakeEngineState = .{ .gpa = gpa, .io = io, .initial_mode = .normal };
    g_fake_state = &fake;
    defer g_fake_state = null;
    var host = try qs.EngineHost.open(gpa, &fake_engine_table, .{
        .model_dir = "synthetic-model",
        .served_model_name = "test-model",
    }, 1700000000, null);
    defer host.close();
    var tok = makeMockTokenizerFor(&fake);
    defer tok.deinit();
    var srv = try qs.HttpServer.bind(gpa, io, &host, &tok, .{ .host = "127.0.0.1", .port = 0, .diag_sink = &g_quiet_sink });
    const port = srv.boundPort();
    const srv_thread = try std.Thread.spawn(.{}, qs.HttpServer.serve, .{&srv});
    defer {
        srv.stop();
        srv_thread.join();
        srv.deinit();
    }

    var before = try sendRawHttp(gpa, io, port, "GET", "/health", null, null);
    defer before.deinit(gpa);
    try std.testing.expectEqual(@as(u16, 200), before.status);

    const client = std.c.socket(std.c.AF.INET, std.c.SOCK.STREAM, 0);
    try std.testing.expect(client >= 0);
    defer _ = std.c.close(client);

    const old_limit = try std.posix.getrlimit(.NOFILE);
    const target_cur = @min(@as(@TypeOf(old_limit.cur), 256), old_limit.max);
    try std.posix.setrlimit(.NOFILE, .{ .cur = target_cur, .max = old_limit.max });
    defer std.posix.setrlimit(.NOFILE, old_limit) catch {};

    {
        var fillers: [256]std.c.fd_t = undefined;
        var n: usize = 0;
        defer for (fillers[0..n]) |fd| {
            _ = std.c.close(fd);
        };
        while (n < fillers.len) : (n += 1) {
            const fd = std.c.dup(client);
            if (fd < 0) break;
            fillers[n] = fd;
        }
        // Confirm process FD table is actually exhausted before connecting.
        try std.testing.expect(n < fillers.len);

        const addr: std.c.sockaddr.in = .{
            .port = std.mem.nativeToBig(u16, port),
            .addr = std.mem.nativeToBig(u32, 0x7f000001),
        };
        try std.testing.expectEqual(@as(c_int, 0), std.c.connect(client, @ptrCast(&addr), @sizeOf(std.c.sockaddr.in)));
        var pfd = [_]std.posix.pollfd{.{ .fd = client, .events = std.posix.POLL.IN, .revents = 0 }};
        _ = try std.posix.poll(&pfd, 300);
    }

    var after = try sendRawHttp(gpa, io, port, "GET", "/health", null, null);
    defer after.deinit(gpa);
    try std.testing.expectEqual(@as(u16, 200), after.status);
}

test "openai: out of memory while parsing the request JSON is a server error, malformed JSON is not" {
    var arena_impl = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena_impl.deinit();
    const arena = arena_impl.allocator();

    var fail_index: usize = 0;
    while (true) : (fail_index += 1) {
        var failing = std.testing.FailingAllocator.init(arena, .{ .fail_index = fail_index });
        const res = qs.openai.parseJsonObject(failing.allocator(), "{\"model\":\"m\",\"prompt\":\"a\\nb\",\"stop\":[\"x\",\"y\"]}");
        if (!failing.has_induced_failure) {
            try std.testing.expect(res == .ok);
            break;
        }
        try std.testing.expectEqual(std.http.Status.internal_server_error, res.err.status);
        try std.testing.expectEqualStrings("server_error", res.err.err_type);
    }
    try std.testing.expect(fail_index > 0);

    try std.testing.expectEqual(std.http.Status.bad_request, qs.openai.parseJsonObject(arena, "{\"model\":").err.status);
}

test "http (#1822): classifyAcceptErrno keeps listener alive on transient resource errors" {
    try std.testing.expectEqual(qs.HttpServer.AcceptAction.retry_immediate, qs.HttpServer.classifyAcceptErrno(.INTR));
    try std.testing.expectEqual(qs.HttpServer.AcceptAction.ignore_connection, qs.HttpServer.classifyAcceptErrno(.AGAIN));
    try std.testing.expectEqual(qs.HttpServer.AcceptAction.ignore_connection, qs.HttpServer.classifyAcceptErrno(.CONNABORTED));
    try std.testing.expectEqual(qs.HttpServer.AcceptAction.ignore_connection, qs.HttpServer.classifyAcceptErrno(.PROTO));
    try std.testing.expectEqual(qs.HttpServer.AcceptAction.backoff_transient, qs.HttpServer.classifyAcceptErrno(.MFILE));
    try std.testing.expectEqual(qs.HttpServer.AcceptAction.backoff_transient, qs.HttpServer.classifyAcceptErrno(.NFILE));
    try std.testing.expectEqual(qs.HttpServer.AcceptAction.backoff_transient, qs.HttpServer.classifyAcceptErrno(.NOBUFS));
    try std.testing.expectEqual(qs.HttpServer.AcceptAction.backoff_transient, qs.HttpServer.classifyAcceptErrno(.NOMEM));
    // #1969: an errno that nobody listed is logged and tried again. Linux also reports network errors of the client here.
    for ([_]std.posix.E{ .BADF, .INVAL, .NETDOWN, .HOSTUNREACH, .PERM }) |e| {
        try std.testing.expectEqual(qs.HttpServer.AcceptAction.log_and_backoff, qs.HttpServer.classifyAcceptErrno(e));
    }
}

test "diag (#1821): hashBinaryFileSha256Hex hashes OS executablePathAlloc directly" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;

    const self_exe = try std.process.executablePathAlloc(io, gpa);
    defer gpa.free(self_exe);

    const h1 = qs.diag.hashBinaryFileSha256Hex(gpa, self_exe) orelse return error.TestUnexpectedResult;
    const h2 = qs.diag.hashBinaryFileSha256Hex(gpa, self_exe) orelse return error.TestUnexpectedResult;
    try std.testing.expectEqualStrings(&h1, &h2);
    for (h1) |c| {
        try std.testing.expect((c >= '0' and c <= '9') or (c >= 'a' and c <= 'f'));
    }
}

test "http (#1876): zero-length bodyless requests and Expect headers keep connection reusable across methods" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;

    var fake: FakeEngineState = .{ .gpa = gpa, .io = io, .initial_mode = .normal };
    g_fake_state = &fake;
    defer g_fake_state = null;
    var host = try qs.EngineHost.open(gpa, &fake_engine_table, .{
        .model_dir = "synthetic-model",
        .served_model_name = "test-model",
    }, 1700000000, null);
    defer host.close();
    var tok = makeMockTokenizerFor(&fake);
    defer tok.deinit();

    var srv = try qs.HttpServer.bind(gpa, io, &host, &tok, .{
        .host = "127.0.0.1",
        .port = 0,
        .diag_sink = &g_quiet_sink,
    });
    const port = srv.boundPort();
    const srv_thread = try std.Thread.spawn(.{}, qs.HttpServer.serve, .{&srv});
    defer {
        srv.stop();
        srv_thread.join();
        srv.deinit();
    }

    const Exchange = struct {
        fn runRaw(a: Allocator, io_arg: std.Io, p: u16, wire: []const u8) ![]u8 {
            const addr = std.Io.net.IpAddress{ .ip4 = .loopback(p) };
            const conn = try addr.connect(io_arg, .{ .mode = .stream });
            defer conn.close(io_arg);

            var wbuf: [1024]u8 = undefined;
            var sw = conn.writer(io_arg, &wbuf);
            try sw.interface.writeAll(wire);
            try sw.interface.flush();

            var rbuf: [2048]u8 = undefined;
            var sr = conn.reader(io_arg, &rbuf);
            var out: std.ArrayList(u8) = .empty;
            errdefer out.deinit(a);
            while (true) {
                const chunk = sr.interface.peekGreedy(1) catch break;
                try out.appendSlice(a, chunk);
                sr.interface.toss(chunk.len);
            }
            return out.toOwnedSlice(a);
        }
    };

    // 1. Keep-alive HEAD with Content-Length: 0 on /health, /v1/models, /v1/models/{id}
    //    followed by a second GET on the same connection: both must return 200 OK.
    const keep_alive_cases = [_]struct {
        wire: []const u8,
        second_body_marker: []const u8,
    }{
        .{
            .wire = "HEAD /health HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: 0\r\n\r\n" ++
                "GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n",
            .second_body_marker = "\"status\":\"ok\"",
        },
        .{
            .wire = "HEAD /v1/models HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: 0\r\n\r\n" ++
                "GET /v1/models HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n",
            .second_body_marker = "\"object\":\"list\"",
        },
        .{
            .wire = "HEAD /v1/models/test-model HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: 0\r\n\r\n" ++
                "GET /v1/models/test-model HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n",
            .second_body_marker = "\"id\":\"test-model\"",
        },
        .{
            .wire = "GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: 0\r\nExpect: 100-continue\r\n\r\n" ++
                "GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n",
            .second_body_marker = "\"status\":\"ok\"",
        },
        .{
            .wire = "HEAD /health HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: 0\r\nExpect: 100-continue\r\n\r\n" ++
                "GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n",
            .second_body_marker = "\"status\":\"ok\"",
        },
    };

    for (keep_alive_cases) |c| {
        const raw = try Exchange.runRaw(gpa, io, port, c.wire);
        defer gpa.free(raw);
        // Must never emit a spurious 100 Continue on bodyless GET/HEAD.
        try std.testing.expect(std.mem.indexOf(u8, raw, "100 Continue") == null);
        // Two 200 OK responses on the same connection.
        const first_200 = std.mem.indexOf(u8, raw, "HTTP/1.1 200 OK") orelse return error.TestUnexpectedResult;
        const second_200 = std.mem.indexOfPos(u8, raw, first_200 + 1, "HTTP/1.1 200 OK") orelse return error.TestUnexpectedResult;
        try std.testing.expect(std.mem.indexOfPos(u8, raw, second_200, c.second_body_marker) != null);
    }

    // 2. Unsupported Expect on GET/HEAD must return 417 Expectation Failed (never silent close).
    for ([_][]const u8{
        "GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\nExpect: bogus\r\nConnection: close\r\n\r\n",
        "HEAD /health HTTP/1.1\r\nHost: 127.0.0.1\r\nExpect: bogus\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
    }) |wire| {
        const raw = try Exchange.runRaw(gpa, io, port, wire);
        defer gpa.free(raw);
        try std.testing.expect(std.mem.indexOf(u8, raw, "HTTP/1.1 417 Expectation Failed") != null);
    }

    // 3. POST without a body, with or without Content-Length: 0, answers 400 (invalid JSON).
    for ([_][]const u8{ "Content-Length: 0\r\n", "" }) |header| {
        for ([_][]const u8{ "/v1/completions", "/tokenize" }) |path| {
            const wire = try std.fmt.allocPrint(gpa, "POST {s} HTTP/1.1\r\nHost: 127.0.0.1\r\n{s}Connection: close\r\n\r\n", .{ path, header });
            defer gpa.free(wire);
            const raw = try Exchange.runRaw(gpa, io, port, wire);
            defer gpa.free(raw);
            try std.testing.expect(std.mem.indexOf(u8, raw, "HTTP/1.1 400 Bad Request") != null);
        }
    }
}

test "sse (#1826): SseStream reuses frame and scratch buffers with O(1) memory over 1000 tokens" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;

    const TrackingAlloc = struct {
        backing: Allocator,
        live_bytes: usize = 0,
        peak_bytes: usize = 0,

        fn allocator(self: *@This()) Allocator {
            return .{
                .ptr = self,
                .vtable = &.{
                    .alloc = allocFn,
                    .resize = resizeFn,
                    .remap = remapFn,
                    .free = freeFn,
                },
            };
        }

        fn allocFn(ctx: *anyopaque, len: usize, alignment: std.mem.Alignment, ret_addr: usize) ?[*]u8 {
            const self: *@This() = @ptrCast(@alignCast(ctx));
            const ptr = self.backing.rawAlloc(len, alignment, ret_addr) orelse return null;
            self.live_bytes += len;
            if (self.live_bytes > self.peak_bytes) self.peak_bytes = self.live_bytes;
            return ptr;
        }

        fn resizeFn(ctx: *anyopaque, memory: []u8, alignment: std.mem.Alignment, new_len: usize, ret_addr: usize) bool {
            const self: *@This() = @ptrCast(@alignCast(ctx));
            if (!self.backing.rawResize(memory, alignment, new_len, ret_addr)) return false;
            self.live_bytes = self.live_bytes - memory.len + new_len;
            if (self.live_bytes > self.peak_bytes) self.peak_bytes = self.live_bytes;
            return true;
        }

        fn remapFn(ctx: *anyopaque, memory: []u8, alignment: std.mem.Alignment, new_len: usize, ret_addr: usize) ?[*]u8 {
            const self: *@This() = @ptrCast(@alignCast(ctx));
            const ptr = self.backing.rawRemap(memory, alignment, new_len, ret_addr) orelse return null;
            self.live_bytes = self.live_bytes - memory.len + new_len;
            if (self.live_bytes > self.peak_bytes) self.peak_bytes = self.live_bytes;
            return ptr;
        }

        fn freeFn(ctx: *anyopaque, memory: []u8, alignment: std.mem.Alignment, ret_addr: usize) void {
            const self: *@This() = @ptrCast(@alignCast(ctx));
            self.live_bytes -= memory.len;
            self.backing.rawFree(memory, alignment, ret_addr);
        }
    };

    var fake: FakeEngineState = .{ .gpa = gpa, .io = io, .initial_mode = .normal };
    g_fake_state = &fake;
    defer g_fake_state = null;
    var host = try qs.EngineHost.open(gpa, &fake_engine_table, .{
        .model_dir = "m",
        .served_model_name = "mem-model",
    }, 1700000000, null);
    defer host.close();
    var tok = makeMockTokenizerFor(&fake);
    defer tok.deinit();

    const kinds = [_]qs.openai.SseKind{ .completions, .chat };
    for (kinds) |kind| {
        const head_wire = "POST /v1/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: 0\r\n\r\n";
        var in_r = std.Io.Reader.fixed(head_wire);
        var out_aw: std.Io.Writer.Allocating = .init(gpa);
        defer out_aw.deinit();
        var srv = std.http.Server.init(&in_r, &out_aw.writer);
        var req = try srv.receiveHead();

        const prompt = [_]u32{ 1, 2 };
        var gen = switch (qs.openai.ActiveGeneration.start(io, gpa, gpa, &host, null, &prompt, 4, .{}, 0, .{ .sink = &g_quiet_sink })) {
            .ok => |g| g,
            .err => return error.TestUnexpectedResult,
        };
        defer gen.deinit();

        var tracker: TrackingAlloc = .{ .backing = gpa };
        var stream_buf: [4096]u8 = undefined;
        var sse = qs.openai.SseStream.begin(&req, &gen, tracker.allocator(), &stream_buf, kind, "id-1", 1700000000, "mem-model", false) orelse return error.TestUnexpectedResult;
        defer sse.deinit();

        const lp: qs.stream_bridge.LogprobSnapshot = .{
            .token = 200,
            .logprob = -0.25,
            .top_count = 2,
            .top = .{
                .{ .token = 200, .logprob = -0.25 },
                .{ .token = 201, .logprob = -1.5 },
                .{ .token = 0, .logprob = 0.0 },
                .{ .token = 0, .logprob = 0.0 },
                .{ .token = 0, .logprob = 0.0 },
                .{ .token = 0, .logprob = 0.0 },
                .{ .token = 0, .logprob = 0.0 },
                .{ .token = 0, .logprob = 0.0 },
                .{ .token = 0, .logprob = 0.0 },
                .{ .token = 0, .logprob = 0.0 },
                .{ .token = 0, .logprob = 0.0 },
                .{ .token = 0, .logprob = 0.0 },
                .{ .token = 0, .logprob = 0.0 },
                .{ .token = 0, .logprob = 0.0 },
                .{ .token = 0, .logprob = 0.0 },
                .{ .token = 0, .logprob = 0.0 },
                .{ .token = 0, .logprob = 0.0 },
                .{ .token = 0, .logprob = 0.0 },
                .{ .token = 0, .logprob = 0.0 },
                .{ .token = 0, .logprob = 0.0 },
            },
        };

        var live_at_50: usize = 0;
        var peak_at_50: usize = 0;
        for (0..1000) |i| {
            switch (kind) {
                .completions => try qs.openai.emitCompletionDelta(&sse, &tok, "Hello", lp, i * 5),
                .chat => try qs.chat_completions.emitChatDelta(&sse, &tok, null, null, "Hello", lp, 2),
            }
            if (i == 50) {
                live_at_50 = tracker.live_bytes;
                peak_at_50 = tracker.peak_bytes;
            }
        }
        // Zero per-token memory growth after warmup: frame_buf and scratch arena are reused cleanly.
        try std.testing.expectEqual(live_at_50, tracker.live_bytes);
        try std.testing.expectEqual(peak_at_50, tracker.peak_bytes);
        try std.testing.expect(tracker.peak_bytes < 64 * 1024);

        sse.finish(.{ .completed = .{
            .finish_reason = "stop",
            .diag_kind = .stop,
            .terminal = .{ .reason = .stop, .prompt_tokens = 2 },
            .prompt_tokens = 2,
            .completion_tokens = 1000,
        } });
        try std.testing.expect(std.mem.endsWith(u8, out_aw.written(), "0\r\n\r\n"));
    }
}

test "sse (#1826): SseStream.deinit fails closed with error event and end mark if finish is omitted" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;

    var fake: FakeEngineState = .{ .gpa = gpa, .io = io, .initial_mode = .normal };
    g_fake_state = &fake;
    defer g_fake_state = null;
    var host = try qs.EngineHost.open(gpa, &fake_engine_table, .{
        .model_dir = "m",
        .served_model_name = "deinit-model",
    }, 1700000000, null);
    defer host.close();
    var tok = makeMockTokenizerFor(&fake);
    defer tok.deinit();

    const head_wire = "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: 0\r\n\r\n";
    var in_r = std.Io.Reader.fixed(head_wire);
    var out_aw: std.Io.Writer.Allocating = .init(gpa);
    defer out_aw.deinit();
    var srv = std.http.Server.init(&in_r, &out_aw.writer);
    var req = try srv.receiveHead();

    var log_buf: CaptureLogBuf = .{ .gpa = gpa };
    defer log_buf.deinit();
    var log_sink = log_buf.sink();

    const prompt = [_]u32{ 1, 2 };
    {
        var gen = switch (qs.openai.ActiveGeneration.start(io, gpa, gpa, &host, null, &prompt, 4, .{}, 0, .{ .sink = &log_sink })) {
            .ok => |g| g,
            .err => return error.TestUnexpectedResult,
        };
        defer gen.deinit();

        var stream_buf: [4096]u8 = undefined;
        var sse = qs.openai.SseStream.begin(&req, &gen, gpa, &stream_buf, .chat, "id-deinit", 1700000000, "deinit-model", true) orelse return error.TestUnexpectedResult;
        defer sse.deinit();
        try qs.chat_completions.emitChatDelta(&sse, &tok, "assistant", null, "", null, 0);
        // Intentionally exit scope without calling sse.finish(...)
    }

    const raw = out_aw.written();
    try std.testing.expect(!req.head.keep_alive);
    try std.testing.expect(std.mem.startsWith(u8, raw, "HTTP/1.1 200"));
    try std.testing.expect(std.mem.indexOf(u8, raw, "\"finish_reason\":\"error\"") != null);
    try std.testing.expect(std.mem.endsWith(u8, raw, "0\r\n\r\n"));
    try std.testing.expect(std.mem.indexOf(u8, raw, "data: [DONE]") == null);
    try std.testing.expect(std.mem.indexOf(u8, raw, "\"usage\":") == null);
    try std.testing.expect(std.mem.indexOf(u8, log_buf.buf.items, "finish=failed") != null);
}

test "sse (#1796): a keep-alive comment that cannot be written cancels the engine and ends the request as disconnected" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;

    // The engine is silent until it is cancelled. There is no client socket to poll (no tracker), so only the failed
    // write can end the request.
    var fake: FakeEngineState = .{ .gpa = gpa, .io = io, .initial_mode = .hold_prefill_until_cancel };
    g_fake_state = &fake;
    defer g_fake_state = null;
    var host = try qs.EngineHost.open(gpa, &fake_engine_table, .{ .model_dir = "m" }, 1700000000, null);
    defer host.close();
    var tok = makeMockTokenizerFor(&fake);
    defer tok.deinit();

    var in_r = std.Io.Reader.fixed("POST /v1/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: 0\r\n\r\n");
    // Room for the head and some comments, then every write fails.
    var out_buf: [512]u8 = undefined;
    var out_w = std.Io.Writer.fixed(&out_buf);
    var srv = std.http.Server.init(&in_r, &out_w);
    var req = try srv.receiveHead();

    var log_buf: CaptureLogBuf = .{ .gpa = gpa };
    defer log_buf.deinit();
    var log_sink = log_buf.sink();
    var arena_state = std.heap.ArenaAllocator.init(gpa);
    defer arena_state.deinit();
    const NoEmitter = struct {
        pub fn emitDelta(_: @This(), _: []const u8, _: []const u8, _: ?qs.stream_bridge.LogprobSnapshot, _: usize) !void {}
    };

    {
        var gen = switch (qs.openai.ActiveGeneration.start(io, gpa, gpa, &host, null, &.{ 1, 2 }, 4, .{}, 0, .{ .sink = &log_sink, .sse_keep_alive_ms = 2 })) {
            .ok => |g| g,
            .err => return error.TestUnexpectedResult,
        };
        defer gen.deinit();
        var stream_buf: [256]u8 = undefined;
        var sse = qs.openai.SseStream.begin(&req, &gen, gpa, &stream_buf, .completions, "id-ka", 1700000000, "ka-model", false) orelse return error.TestUnexpectedResult;
        defer sse.deinit();
        switch (qs.openai.drainStream(arena_state.allocator(), &gen, &tok, &.{}, 0, null, &sse, NoEmitter{})) {
            .disconnected => |term| sse.finish(.{ .disconnected = term }),
            else => return error.TestUnexpectedResult,
        }
        // The engine was cancelled and drained before `gen.deinit()`.
        try std.testing.expectEqual(@as(u32, 1), fake.running_cancel_observed.load(.acquire));
        try std.testing.expectEqual(@as(u32, 1), fake.finished_count.load(.acquire));
    }
    try std.testing.expect(std.mem.indexOf(u8, out_w.buffered(), ": keep-alive\n\n") != null);
    try std.testing.expect(std.mem.indexOf(u8, out_w.buffered(), "data: ") == null);
    try std.testing.expect(std.mem.indexOf(u8, log_buf.buf.items, "finish=disconnected") != null);
    try fake.expectNoWaitTimeout();
}

test "http (#1796): a streamed echo with logprobs gets keep-alive comments while the engine reads the prompt" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;

    var fake: FakeEngineState = .{
        .gpa = gpa,
        .io = io,
        .initial_mode = .hold_prefill_until_release,
        .caps = .{ .logprobs = true, .prompt_logprobs = true },
        .prompt_logprobs = &.{ .{ .token = 'b', .logprob = -0.5 }, .{ .token = 'c', .logprob = -0.5 } },
    };
    g_fake_state = &fake;
    defer g_fake_state = null;
    var host = try qs.EngineHost.open(gpa, &fake_engine_table, .{ .model_dir = "m", .served_model_name = "ka-model" }, 1700000000, null);
    defer host.close();
    var tok = makeMockTokenizerFor(&fake);
    defer tok.deinit();
    var srv = try qs.HttpServer.bind(gpa, io, &host, &tok, .{
        .host = "127.0.0.1",
        .port = 0,
        .diag_sink = &g_quiet_sink,
        .sse_keep_alive_ms = 2,
    });
    defer srv.deinit();
    const th = try std.Thread.spawn(.{}, qs.HttpServer.serve, .{&srv});
    defer {
        srv.stop();
        th.join();
    }

    const addr = std.Io.net.IpAddress{ .ip4 = .loopback(srv.bound_port) };
    const client = try addr.connect(io, .{ .mode = .stream });
    defer client.close(io);
    const body =
        \\{"model":"ka-model","prompt":"abc","max_tokens":1,"echo":true,"logprobs":1,"stream":true}
    ;
    var wbuf: [1024]u8 = undefined;
    var sw = client.writer(io, &wbuf);
    try sw.interface.print("POST /v1/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\nContent-Type: application/json\r\nContent-Length: {d}\r\n\r\n{s}", .{ body.len, body });
    try sw.interface.flush();

    var rbuf: [1024]u8 = undefined;
    var sr = client.reader(io, &rbuf);
    var seen: std.ArrayList(u8) = .empty;
    defer seen.deinit(gpa);
    while (std.mem.count(u8, seen.items, ": keep-alive\n\n") < 2) {
        const avail = sr.interface.peekGreedy(1) catch break;
        try seen.appendSlice(gpa, avail);
        sr.interface.toss(avail.len);
    }
    try std.testing.expect(std.mem.count(u8, seen.items, ": keep-alive\n\n") >= 2);
    try std.testing.expect(std.mem.indexOf(u8, seen.items, "data: ") == null);

    fake.releasePrefill();
    while (true) {
        const avail = sr.interface.peekGreedy(1) catch break;
        try seen.appendSlice(gpa, avail);
        sr.interface.toss(avail.len);
    }
    try std.testing.expect(std.mem.indexOf(u8, seen.items, "\"text\":\"abc\"") != null);
    try std.testing.expect(std.mem.indexOf(u8, seen.items, "\"token_logprobs\":[null,-") != null);
    try std.testing.expect(std.mem.indexOf(u8, seen.items, "data: [DONE]") != null);
}

test "sse (#1796): a keep-alive comment that cannot be written ends the wait for the prompt" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;

    var fake: FakeEngineState = .{ .gpa = gpa, .io = io, .initial_mode = .hold_prefill_until_cancel };
    g_fake_state = &fake;
    defer g_fake_state = null;
    var host = try qs.EngineHost.open(gpa, &fake_engine_table, .{ .model_dir = "m" }, 1700000000, null);
    defer host.close();

    var in_r = std.Io.Reader.fixed("POST /v1/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: 0\r\n\r\n");
    // Room for the head and some comments, then every write fails.
    var out_buf: [512]u8 = undefined;
    var out_w = std.Io.Writer.fixed(&out_buf);
    var srv = std.http.Server.init(&in_r, &out_w);
    var req = try srv.receiveHead();

    var gen = switch (qs.openai.ActiveGeneration.start(io, gpa, gpa, &host, null, &.{ 1, 2 }, 4, .{}, 0, .{ .sink = &g_quiet_sink, .sse_keep_alive_ms = 2 })) {
        .ok => |g| g,
        .err => return error.TestUnexpectedResult,
    };
    defer gen.deinit();
    var stream_buf: [256]u8 = undefined;
    var sse = qs.openai.SseStream.begin(&req, &gen, gpa, &stream_buf, .completions, "id-kp", 1700000000, "kp-model", false) orelse return error.TestUnexpectedResult;
    defer sse.deinit();
    try std.testing.expect(sse.waitPrefilled() == .client_disconnected);
    sse.finish(.{ .disconnected = gen.cancelAndDrain() });
    try std.testing.expect(std.mem.indexOf(u8, out_w.buffered(), ": keep-alive\n\n") != null);
    try fake.expectNoWaitTimeout();
}

/// True if a function of `src` uses the engine's bridge or a wait of the generation directly after `SseStream.begin`. No
/// keep-alive comment is sent during such a wait.
fn waitsPastOpenStream(src: []const u8) !bool {
    var pos = std.mem.indexOf(u8, src, "SseStream." ++ "begin(") orelse return error.NoStreamInSource;
    while (true) {
        const end = std.mem.indexOfPos(u8, src, pos, "\n}\n") orelse return error.NoFunctionEnd;
        const rest = src[pos..end];
        for ([_][]const u8{ "gen.wait", "gen.bridge" }) |direct| {
            if (std.mem.indexOf(u8, rest, direct) != null) return true;
        }
        pos = std.mem.indexOfPos(u8, src, end, "SseStream." ++ "begin(") orelse return false;
    }
}

test "sse (#1796): after SseStream.begin a handler waits for the engine only through the stream" {
    try std.testing.expect(!try waitsPastOpenStream(@embedFile("openai.zig")));
    try std.testing.expect(!try waitsPastOpenStream(@embedFile("chat_completions.zig")));

    const open = "fn a() void {\n    gen.waitBefore();\n    var s = SseStream." ++ "begin(req);\n";
    try std.testing.expect(!try waitsPastOpenStream(open ++ "    s.waitPrefilled();\n}\nfn b() void {\n    gen.bridge.next();\n}\n"));
    try std.testing.expect(try waitsPastOpenStream(open ++ "    gen.waitPrefilled();\n}\n"));
    try std.testing.expect(try waitsPastOpenStream(open ++ "}\n" ++ open ++ "    gen.bridge.next();\n}\n"));
}

/// Fails every allocation from the `fail_index`th one on, or from the moment a test sets `armed`.
/// Unlike `std.testing.FailingAllocator` it refuses to grow in place, so whether the backing
/// allocator could do so never moves an index: each growth is one allocation.
const OomAllocator = struct {
    child: Allocator,
    fail_index: usize = std.math.maxInt(usize),
    armed: bool = false,
    count: usize = 0,
    failed: bool = false,

    fn allocator(self: *OomAllocator) Allocator {
        return .{ .ptr = self, .vtable = &.{ .alloc = alloc, .resize = resize, .remap = remap, .free = free } };
    }

    fn alloc(ctx: *anyopaque, len: usize, alignment: std.mem.Alignment, ra: usize) ?[*]u8 {
        const self: *OomAllocator = @ptrCast(@alignCast(ctx));
        if (self.armed or self.count >= self.fail_index) {
            self.failed = true;
            return null;
        }
        self.count += 1;
        return self.child.rawAlloc(len, alignment, ra);
    }

    fn resize(ctx: *anyopaque, memory: []u8, alignment: std.mem.Alignment, new_len: usize, ra: usize) bool {
        const self: *OomAllocator = @ptrCast(@alignCast(ctx));
        return new_len <= memory.len and self.child.rawResize(memory, alignment, new_len, ra);
    }

    fn remap(ctx: *anyopaque, memory: []u8, alignment: std.mem.Alignment, new_len: usize, ra: usize) ?[*]u8 {
        const self: *OomAllocator = @ptrCast(@alignCast(ctx));
        return if (new_len <= memory.len) self.child.rawRemap(memory, alignment, new_len, ra) else null;
    }

    fn free(ctx: *anyopaque, memory: []u8, alignment: std.mem.Alignment, ra: usize) void {
        const self: *OomAllocator = @ptrCast(@alignCast(ctx));
        self.child.rawFree(memory, alignment, ra);
    }
};

test "sse (#1826): rows 10, 11, 12 OOM during echo/role, drain, and logprobs emit valid JSON error event and finish=failed" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;

    const Route = enum { completions, chat };
    const Target = enum { gpa, arena };
    const Trigger = union(enum) {
        /// Fail from the nth allocation on.
        index: usize,
        /// Fail from the engine submit on: the next gpa allocation is the echo/role event.
        submit,
        /// Fail from the first token decode on: the next arena allocation is the splitter's,
        /// the next gpa allocation is the first token's event.
        first_token,
    };
    const Harness = struct {
        host: *qs.EngineHost,
        fake: *FakeEngineState,
        oom: *OomAllocator = undefined,
        trigger: Trigger = undefined,

        fn onSubmit(ctx: *anyopaque, _: u32, _: u32, _: u32) ?qe.Verdict {
            const self: *@This() = @ptrCast(@alignCast(ctx));
            if (self.trigger == .submit) self.oom.armed = true;
            return null;
        }

        fn tokenBytes(ctx: ?*anyopaque, token: u32) ?[]const u8 {
            const self: *@This() = @ptrCast(@alignCast(ctx.?));
            if (self.trigger == .first_token) self.oom.armed = true;
            return FakeEngineState.tokenBytesLookup(token);
        }

        /// Run one streamed request. Returns the number of JSON events of a failed stream, null
        /// for a refusal before HTTP 200, and `error.NoFailure` when no allocation failed.
        fn run(self: *@This(), route: Route, target: Target, trigger: Trigger) !?usize {
            const a = std.testing.allocator;
            var in_r = std.Io.Reader.fixed("POST / HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: 0\r\n\r\n");
            var out_aw: std.Io.Writer.Allocating = .init(a);
            defer out_aw.deinit();
            var srv = std.http.Server.init(&in_r, &out_aw.writer);
            var req = try srv.receiveHead();

            var log_buf: CaptureLogBuf = .{ .gpa = a };
            defer log_buf.deinit();
            var log_sink = log_buf.sink();

            var arena_impl = std.heap.ArenaAllocator.init(a);
            defer arena_impl.deinit();
            var oom: OomAllocator = .{ .child = if (target == .gpa) a else arena_impl.allocator() };
            if (trigger == .index) oom.fail_index = trigger.index;
            self.oom = &oom;
            self.trigger = trigger;

            const use_arena = if (target == .arena) oom.allocator() else arena_impl.allocator();
            const use_gpa = if (target == .gpa) oom.allocator() else a;
            var tok = qs.Tokenizer.initMock(.{ .ctx = self, .encode_fn = mockEncode, .token_bytes_fn = tokenBytes });
            defer tok.deinit();
            switch (route) {
                .completions => {
                    const body = "{\"model\":\"oom-model\",\"prompt\":\"hi\",\"echo\":true,\"logprobs\":2,\"stream\":true,\"stream_options\":{\"include_usage\":true},\"max_tokens\":4}";
                    qs.openai.handleCompletions(&req, std.testing.io, use_arena, use_gpa, self.host, &tok, body, .{}, null, .{ .sink = &log_sink }, false);
                },
                .chat => {
                    const body = "{\"model\":\"oom-model\",\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"logprobs\":true,\"top_logprobs\":2,\"stream\":true,\"stream_options\":{\"include_usage\":true},\"max_tokens\":4}";
                    const tpl = makeMockChatTemplate(self.fake);
                    qs.chat_completions.handleChatCompletions(&req, std.testing.io, use_arena, use_gpa, self.host, &tok, &tpl, body, .{}, null, .{ .sink = &log_sink });
                },
            }

            const raw = out_aw.written();
            const done = std.mem.indexOf(u8, raw, "data: [DONE]") != null;
            if (!oom.failed) {
                try std.testing.expect(done);
                return error.NoFailure;
            }
            errdefer std.debug.print("route={t} target={t} trigger={any} response:\n{s}\n", .{ route, target, trigger, raw });
            // A failed allocation never ends in a normal answer.
            try std.testing.expect(!done);
            if (!std.mem.startsWith(u8, raw, "HTTP/1.1 200")) {
                try std.testing.expect(std.mem.indexOf(u8, raw, "\"error\":{") != null);
                return null;
            }

            try std.testing.expect(!req.head.keep_alive);
            try std.testing.expect(std.mem.endsWith(u8, raw, "0\r\n\r\n"));
            try std.testing.expect(std.mem.indexOf(u8, raw, "\"usage\":") == null);
            try std.testing.expect(std.mem.indexOf(u8, log_buf.buf.items, "finish=failed") != null);

            const hdr_end = std.mem.indexOf(u8, raw, "\r\n\r\n") orelse return error.TestUnexpectedResult;
            const decoded = try decodeChunkedBody(a, raw[hdr_end + 4 ..]);
            defer a.free(decoded);
            var events: usize = 0;
            var last_is_error = false;
            var lines = std.mem.splitScalar(u8, decoded, '\n');
            while (lines.next()) |line| {
                if (!std.mem.startsWith(u8, line, "data: ")) continue;
                events += 1;
                var parsed = try std.json.parseFromSlice(std.json.Value, a, line["data: ".len..], .{});
                defer parsed.deinit();
                const choices = parsed.value.object.get("choices").?.array.items;
                try std.testing.expect(choices.len > 0);
                const reason: std.json.Value = choices[0].object.get("finish_reason") orelse .null;
                last_is_error = reason == .string and std.mem.eql(u8, reason.string, "error");
            }
            try std.testing.expect(last_is_error);
            return events;
        }
    };

    var fake: FakeEngineState = .{ .gpa = gpa, .io = io, .initial_mode = .normal };
    g_fake_state = &fake;
    defer g_fake_state = null;
    var host = try qs.EngineHost.open(gpa, &fake_engine_table, .{
        .model_dir = "m",
        .served_model_name = "oom-model",
    }, 1700000000, null);
    defer host.close();
    var h: Harness = .{ .host = &host, .fake = &fake };
    fake.on_submit_ctx = &h;
    fake.on_submit_fn = Harness.onSubmit;

    for ([_]Route{ .completions, .chat }) |route| {
        // Row 12: the echo/role event fails, so the error event is the only one.
        try std.testing.expectEqual(@as(?usize, 1), try h.run(route, .gpa, .submit));
        // Row 11: the echo/role event went out, the first token's logprobs event fails.
        try std.testing.expectEqual(@as(?usize, 2), try h.run(route, .gpa, .first_token));
        // Row 10: the same point, but the drain loop's own allocation fails.
        try std.testing.expectEqual(@as(?usize, 2), try h.run(route, .arena, .first_token));

        // Every other allocation: `run` checks the answer, up to the first request without a failure.
        for ([_]Target{ .gpa, .arena }) |target| {
            var index: usize = 0;
            while (true) : (index += 1) {
                _ = h.run(route, target, .{ .index = index }) catch |err| switch (err) {
                    error.NoFailure => break,
                    else => return err,
                };
            }
        }
    }
}

test "sse (#1826): rows 11, 13, 14 tool holdback, post-drain tool parse, and flushHeldAtEof OOM emit error event and finish=failed" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;

    const Verify = struct {
        fn assertFailedSse(a: Allocator, raw: []const u8, keep_alive: bool, log_text: []const u8) !void {
            try std.testing.expect(!keep_alive);
            try std.testing.expect(std.mem.startsWith(u8, raw, "HTTP/1.1 200"));
            try std.testing.expect(std.mem.endsWith(u8, raw, "0\r\n\r\n"));
            try std.testing.expect(std.mem.indexOf(u8, raw, "data: [DONE]") == null);
            try std.testing.expect(std.mem.indexOf(u8, raw, "\"usage\":") == null);
            try std.testing.expect(std.mem.indexOf(u8, log_text, "finish=failed") != null);

            const hdr_end = std.mem.indexOf(u8, raw, "\r\n\r\n") orelse return error.TestUnexpectedResult;
            const decoded = try decodeChunkedBody(a, raw[hdr_end + 4 ..]);
            defer a.free(decoded);

            var last_fr: ?[]u8 = null;
            defer if (last_fr) |s| a.free(s);
            var lines = std.mem.splitScalar(u8, decoded, '\n');
            while (lines.next()) |line| {
                if (!std.mem.startsWith(u8, line, "data: ")) continue;
                var parsed = try std.json.parseFromSlice(std.json.Value, a, line["data: ".len..], .{});
                defer parsed.deinit();
                const choices = parsed.value.object.get("choices").?.array.items;
                try std.testing.expect(choices.len > 0);
                if (choices[0].object.get("finish_reason")) |fr_v| {
                    if (fr_v == .string) {
                        if (last_fr) |old| a.free(old);
                        last_fr = try a.dupe(u8, fr_v.string);
                    }
                }
            }
            try std.testing.expect(last_fr != null);
            try std.testing.expectEqualStrings("error", last_fr.?);
        }
    };

    var fake: FakeEngineState = .{ .gpa = gpa, .io = io, .initial_mode = .normal };
    g_fake_state = &fake;
    defer g_fake_state = null;
    var host = try qs.EngineHost.open(gpa, &fake_engine_table, .{
        .model_dir = "m",
        .served_model_name = "tool-oom-model",
    }, 1700000000, null);
    defer host.close();

    // Case A (Rows 11 + 13): Qwen tool-call tokens held during drain, then parsed post-drain.
    {
        const QwenTok = struct {
            fn tokenBytes(_: ?*anyopaque, tid: u32) ?[]const u8 {
                return switch (tid) {
                    200 => "<tool_call>",
                    201 => "{\"name\":\"ping\",\"arguments\":{}}",
                    202 => "</tool_call>",
                    else => "",
                };
            }
        };
        var tok = qs.Tokenizer.initMock(.{
            .ctx = @ptrCast(&fake),
            .encode_fn = mockEncode,
            .token_bytes_fn = QwenTok.tokenBytes,
        });
        defer tok.deinit();
        const qwen_tpl = qs.ChatTemplate.initMock(.{
            .ctx = @ptrCast(&fake),
            .render_fn = mockChatRender,
            .source_bytes = "<tool_call>",
        });

        const body = "{\"model\":\"tool-oom-model\",\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"tools\":[{\"type\":\"function\",\"function\":{\"name\":\"ping\",\"parameters\":{\"type\":\"object\"}}}],\"stream\":true,\"stream_options\":{\"include_usage\":true},\"max_tokens\":4}";
        // The parse after the drain needs `parse_allocs` allocations, so the last failures of the loop are row 13.
        var parse_arena = std.heap.ArenaAllocator.init(gpa);
        defer parse_arena.deinit();
        var parse_count: OomAllocator = .{ .child = parse_arena.allocator() };
        const reply = "<tool_call>{\"name\":\"ping\",\"arguments\":{}}</tool_call>";
        const tools = "[{\"type\":\"function\",\"function\":{\"name\":\"ping\",\"parameters\":{\"type\":\"object\"}}}]";
        try std.testing.expect((try qs.tokenizer.parseToolCallsFromContentAlloc(parse_count.allocator(), reply, tools, .model_stop)) != null);
        const parse_allocs = parse_count.count;
        var first_failed: ?usize = null;
        var last_failed: usize = 0;
        var saw_success = false;
        var fi: usize = 0;
        while (fi < 200) : (fi += 1) {
            const head_wire = "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: 0\r\n\r\n";
            var in_r = std.Io.Reader.fixed(head_wire);
            var out_aw: std.Io.Writer.Allocating = .init(gpa);
            defer out_aw.deinit();
            var srv = std.http.Server.init(&in_r, &out_aw.writer);
            var req = try srv.receiveHead();

            var log_buf: CaptureLogBuf = .{ .gpa = gpa };
            defer log_buf.deinit();
            var log_sink = log_buf.sink();

            var arena_impl = std.heap.ArenaAllocator.init(gpa);
            defer arena_impl.deinit();
            var fail_arena: OomAllocator = .{ .child = arena_impl.allocator(), .fail_index = fi };

            qs.chat_completions.handleChatCompletions(&req, io, fail_arena.allocator(), gpa, &host, &tok, &qwen_tpl, body, .{}, null, .{ .sink = &log_sink });

            const raw = out_aw.written();
            if (std.mem.startsWith(u8, raw, "HTTP/1.1 200")) {
                if (std.mem.indexOf(u8, raw, "\"finish_reason\":\"tool_calls\"") != null) {
                    saw_success = true;
                    break;
                }
                // Also inside the parser: a call must not go out as plain text because memory ran out.
                try Verify.assertFailedSse(gpa, raw, req.head.keep_alive, log_buf.buf.items);
                if (first_failed == null) first_failed = fi;
                last_failed = fi;
            }
        }
        // `fi` is now the number of allocations of the whole request. Must hit both drain/holdback OOM (row 11)
        // and post-drain parseToolCallsFromContentAlloc OOM (row 13) before reaching full tool_calls success.
        try std.testing.expect(saw_success);
        try std.testing.expect(first_failed.? < fi - parse_allocs);
        try std.testing.expect(last_failed >= fi - parse_allocs);
    }

    // Case B (Row 14): Muse channel-framed non-tool text held until EOF, then cleaned in flushHeldAtEof.
    {
        const MuseTok = struct {
            fn tokenBytes(_: ?*anyopaque, tid: u32) ?[]const u8 {
                return switch (tid) {
                    200 => "<|start|>assistant to=user",
                    201 => "<|message|>hello ",
                    202 => "world",
                    else => "<|eot|>",
                };
            }
        };
        var tok = qs.Tokenizer.initMock(.{
            .ctx = @ptrCast(&fake),
            .encode_fn = mockEncode,
            .token_bytes_fn = MuseTok.tokenBytes,
        });
        defer tok.deinit();
        const muse_tpl = qs.ChatTemplate.initMock(.{
            .ctx = @ptrCast(&fake),
            .render_fn = mockChatRender,
            .source_bytes = "<atem:function_calls>",
        });

        const body = "{\"model\":\"tool-oom-model\",\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"tools\":[{\"type\":\"function\",\"function\":{\"name\":\"ping\",\"parameters\":{\"type\":\"object\"}}}],\"stream\":true,\"stream_options\":{\"include_usage\":true},\"max_tokens\":4}";
        var saw_failed_sse: usize = 0;
        var saw_success = false;
        var fi: usize = 0;
        while (fi < 200) : (fi += 1) {
            const head_wire = "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: 0\r\n\r\n";
            var in_r = std.Io.Reader.fixed(head_wire);
            var out_aw: std.Io.Writer.Allocating = .init(gpa);
            defer out_aw.deinit();
            var srv = std.http.Server.init(&in_r, &out_aw.writer);
            var req = try srv.receiveHead();

            var log_buf: CaptureLogBuf = .{ .gpa = gpa };
            defer log_buf.deinit();
            var log_sink = log_buf.sink();

            var arena_impl = std.heap.ArenaAllocator.init(gpa);
            defer arena_impl.deinit();
            var fail_arena: OomAllocator = .{ .child = arena_impl.allocator(), .fail_index = fi };

            qs.chat_completions.handleChatCompletions(&req, io, fail_arena.allocator(), gpa, &host, &tok, &muse_tpl, body, .{}, null, .{ .sink = &log_sink });

            const raw = out_aw.written();
            if (std.mem.startsWith(u8, raw, "HTTP/1.1 200")) {
                if (std.mem.indexOf(u8, raw, "\"finish_reason\":\"stop\"") != null and
                    std.mem.indexOf(u8, raw, "hello world") != null)
                {
                    saw_success = true;
                    break;
                }
                try Verify.assertFailedSse(gpa, raw, req.head.keep_alive, log_buf.buf.items);
                saw_failed_sse += 1;
            }
        }
        try std.testing.expect(saw_success);
        try std.testing.expect(saw_failed_sse >= 4);
    }
}

test "sse (#1826): row 4 engine cancel during stream emits cancelled finish_reason, usage, DONE, and end mark" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;

    const cases = [_]struct {
        path: []const u8,
        body: []const u8,
        template_src: ?[]const u8,
    }{
        .{
            .path = "/v1/completions",
            .body = "{\"model\":\"cancel-model\",\"prompt\":\"hi\",\"stream\":true,\"stream_options\":{\"include_usage\":true},\"max_tokens\":16}",
            .template_src = null,
        },
        .{
            .path = "/v1/chat/completions",
            .body = "{\"model\":\"cancel-model\",\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"stream\":true,\"stream_options\":{\"include_usage\":true},\"max_tokens\":16}",
            .template_src = null,
        },
        .{
            .path = "/v1/chat/completions",
            .body = "{\"model\":\"cancel-model\",\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"tools\":[{\"type\":\"function\",\"function\":{\"name\":\"ping\",\"parameters\":{\"type\":\"object\"}}}],\"stream\":true,\"stream_options\":{\"include_usage\":true},\"max_tokens\":16}",
            .template_src = "<tool_call>",
        },
    };

    for (cases) |c| {
        var fake: FakeEngineState = .{ .gpa = gpa, .io = io, .initial_mode = .cancel_finish };
        g_fake_state = &fake;
        defer g_fake_state = null;

        var host = try qs.EngineHost.open(gpa, &fake_engine_table, .{
            .model_dir = "m",
            .served_model_name = "cancel-model",
        }, 1700000000, null);
        defer host.close();

        var tok = makeMockTokenizerFor(&fake);
        defer tok.deinit();
        const chat_tpl = qs.ChatTemplate.initMock(.{
            .ctx = @ptrCast(&fake),
            .render_fn = mockChatRender,
            .source_bytes = c.template_src,
        });

        var log_buf: CaptureLogBuf = .{ .gpa = gpa };
        defer log_buf.deinit();
        var log_sink = log_buf.sink();

        var srv = try qs.HttpServer.bind(gpa, io, &host, &tok, .{
            .host = "127.0.0.1",
            .port = 0,
            .chat_template = .{ .available = &chat_tpl },
            .diag_sink = &log_sink,
        });
        const port = srv.boundPort();
        const srv_thread = try std.Thread.spawn(.{}, qs.HttpServer.serve, .{&srv});

        var raw: std.ArrayList(u8) = .empty;
        defer raw.deinit(gpa);

        {
            const addr = std.Io.net.IpAddress{ .ip4 = .loopback(port) };
            const conn = try addr.connect(io, .{ .mode = .stream });
            defer conn.close(io);

            var wbuf: [1024]u8 = undefined;
            var sw = conn.writer(io, &wbuf);
            try sw.interface.print(
                "POST {s} HTTP/1.1\r\nHost: 127.0.0.1:{d}\r\nConnection: close\r\nContent-Type: application/json\r\nContent-Length: {d}\r\n\r\n{s}",
                .{ c.path, port, c.body.len, c.body },
            );
            try sw.interface.flush();

            var rbuf: [2048]u8 = undefined;
            var sr = conn.reader(io, &rbuf);
            while (true) {
                const chunk = sr.interface.peekGreedy(1) catch break;
                try raw.appendSlice(gpa, chunk);
                sr.interface.toss(chunk.len);
            }
        }

        srv.stop();
        srv_thread.join();
        srv.deinit();

        try fake.expectNoWaitTimeout();
        try std.testing.expect(std.mem.startsWith(u8, raw.items, "HTTP/1.1 200"));
        try std.testing.expect(std.mem.endsWith(u8, raw.items, "0\r\n\r\n"));

        const hdr_end = std.mem.indexOf(u8, raw.items, "\r\n\r\n") orelse return error.TestUnexpectedResult;
        const decoded = try decodeChunkedBody(gpa, raw.items[hdr_end + 4 ..]);
        defer gpa.free(decoded);

        const pos_cancel = std.mem.indexOf(u8, decoded, "\"finish_reason\":\"cancelled\"") orelse return error.TestUnexpectedResult;
        const pos_usage = std.mem.indexOf(u8, decoded, "\"usage\":") orelse return error.TestUnexpectedResult;
        const pos_done = std.mem.indexOf(u8, decoded, "data: [DONE]\n\n") orelse return error.TestUnexpectedResult;
        try std.testing.expect(pos_cancel < pos_usage);
        try std.testing.expect(pos_usage < pos_done);

        var lines = std.mem.splitScalar(u8, decoded, '\n');
        while (lines.next()) |line| {
            if (!std.mem.startsWith(u8, line, "data: ")) continue;
            const payload = line["data: ".len..];
            if (std.mem.eql(u8, payload, "[DONE]")) continue;
            var parsed = try std.json.parseFromSlice(std.json.Value, gpa, payload, .{});
            parsed.deinit();
        }

        try std.testing.expect(std.mem.indexOf(u8, log_buf.buf.items, "finish=cancelled") != null);
    }
}

// ── The life of a connection (#1969) ────────────────────────────────────────

/// The memory of each `ConnServer` and of the 256 client threads. The run under TSan does not look for leaks, the normal run
/// of the same tests does: threads that wait for memory in `std.testing.allocator` try again without a pause, and with 256
/// connections under TSan that takes all processors for minutes (#2458).
const conn_gpa =if (builtin.sanitize_thread) std.heap.c_allocator else std.testing.allocator;

/// A server with the fake engine, for tests of slow, stopped and normal clients.
const ConnServer = struct {
    fake: FakeEngineState,
    host: qs.EngineHost,
    tok: qs.Tokenizer,
    srv: qs.HttpServer,
    thread: std.Thread,

    fn start(self: *ConnServer, mode: FakeEngineMode, config: qs.ServerConfig) !void {
        return self.startNamed("conn-model", mode, config);
    }

    /// Every event of a stream repeats the model name, so a long name makes a large stream.
    fn startNamed(self: *ConnServer, model_name: []const u8, mode: FakeEngineMode, config: qs.ServerConfig) !void {
        const gpa = conn_gpa;
        const io = std.testing.io;
        self.fake = .{ .gpa = gpa, .io = io, .initial_mode = mode };
        g_fake_state = &self.fake;
        errdefer g_fake_state = null;
        self.host = try qs.EngineHost.open(gpa, &fake_engine_table, .{ .model_dir = "m", .served_model_name = model_name }, 1700000000, null);
        errdefer self.host.close();
        self.tok = makeMockTokenizerFor(&self.fake);
        errdefer self.tok.deinit();
        var cfg = config;
        cfg.port = 0;
        if (cfg.diag_sink == null) cfg.diag_sink = &g_quiet_sink;
        self.srv = try qs.HttpServer.bind(gpa, io, &self.host, &self.tok, cfg);
        errdefer self.srv.deinit();
        self.thread = try std.Thread.spawn(.{}, qs.HttpServer.serve, .{&self.srv});
    }

    fn stop(self: *ConnServer) void {
        self.srv.stop();
        self.thread.join();
        self.srv.deinit();
        self.tok.deinit();
        self.host.close();
        g_fake_state = null;
    }

    fn port(self: *const ConnServer) u16 {
        return self.srv.boundPort();
    }

    fn liveConnections(self: *ConnServer) u32 {
        return connectionCount(&self.srv);
    }

    fn waitForConnections(self: *ConnServer, want: u32) !void {
        return waitForConnectionCountWithin(&self.srv, want, 5_000);
    }

    fn waitForConnectionsWithin(self: *ConnServer, want: u32, limit_ms: i64) !void {
        return waitForConnectionCountWithin(&self.srv, want, limit_ms);
    }

    fn waitHealthy(self: *ConnServer, limit_ms: i64) !void {
        const deadline_ms = testNowMs() + limit_ms;
        while (testNowMs() < deadline_ms) : (testSleepMs(20)) {
            var r = sendRawHttp(std.testing.allocator, std.testing.io, self.port(), "GET", "/health", null, null) catch continue;
            defer r.deinit(std.testing.allocator);
            if (r.status == 200) return;
        }
        return error.TestUnexpectedResult;
    }
};

fn connectionCount(srv: *qs.HttpServer) u32 {
    srv.mu.lockUncancelable(std.testing.io);
    defer srv.mu.unlock(std.testing.io);
    return srv.active_connections;
}

fn waitForConnectionCount(srv: *qs.HttpServer, want: u32) !void {
    return waitForConnectionCountWithin(srv, want, 5_000);
}

fn waitForConnectionCountWithin(srv: *qs.HttpServer, want: u32, limit_ms: i64) !void {
    const deadline_ms = testNowMs() + limit_ms;
    while (connectionCount(srv) != want) {
        if (testNowMs() >= deadline_ms) return error.TestUnexpectedResult;
        testSleepMs(2);
    }
}

fn testNowMs() i64 {
    return std.Io.Clock.awake.now(std.testing.io).toMilliseconds();
}

fn testSleepMs(ms: i64) void {
    std.testing.io.sleep(std.Io.Duration.fromMilliseconds(ms), .awake) catch {};
}

const ConnClient = struct {
    fd: std.c.fd_t,

    fn open(port: u16) !ConnClient {
        const fd = std.c.socket(std.c.AF.INET, std.c.SOCK.STREAM, 0);
        if (fd < 0) return error.TestUnexpectedResult;
        errdefer _ = std.c.close(fd);
        const addr: std.c.sockaddr.in = .{ .port = std.mem.nativeToBig(u16, port), .addr = std.mem.nativeToBig(u32, 0x7f000001) };
        if (std.c.connect(fd, @ptrCast(&addr), @sizeOf(std.c.sockaddr.in)) != 0) return error.TestUnexpectedResult;
        return .{ .fd = fd };
    }

    fn close(self: ConnClient) void {
        _ = std.c.close(self.fd);
    }

    fn sendAll(self: ConnClient, bytes: []const u8) !void {
        var off: usize = 0;
        while (off < bytes.len) {
            const rc = std.c.send(self.fd, bytes[off..].ptr, bytes.len - off, std.posix.MSG.NOSIGNAL);
            if (rc <= 0) return error.ClientSendFailed;
            off += @intCast(rc);
        }
    }

    /// Reads until the server closes or `timeout_ms` has passed.
    fn readAll(self: ConnClient, timeout_ms: i32) ![]u8 {
        return readWithPollTimeout(std.testing.allocator, self.fd, timeout_ms);
    }

    const ReadOutcome = union(enum) {
        eof: []u8,
        timed_out: []u8,
    };

    /// Reads until clean EOF or `timeout_ms`, distinguishing timeouts from empty EOF and read errors. The caller frees the
    /// text with `conn_gpa`.
    fn readAllDetailed(self: ConnClient, timeout_ms: i32) !ReadOutcome {
        const gpa = conn_gpa;
        var out: std.ArrayList(u8) = .empty;
        errdefer out.deinit(gpa);
        var buf: [2048]u8 = undefined;
        const deadline_ms = testNowMs() + timeout_ms;
        while (true) {
            const rem: i32 = @intCast(@max(@as(i64, 0), deadline_ms - testNowMs()));
            var pfd = [_]std.posix.pollfd{.{ .fd = self.fd, .events = std.posix.POLL.IN, .revents = 0 }};
            const ready = std.posix.poll(&pfd, rem) catch return error.ClientReadFailed;
            if (ready == 0) return .{ .timed_out = try out.toOwnedSlice(gpa) };
            const n = std.c.read(self.fd, &buf, buf.len);
            if (n == 0) return .{ .eof = try out.toOwnedSlice(gpa) };
            if (n < 0) {
                if (std.posix.errno(n) == .INTR) continue;
                return error.ClientReadFailed;
            }
            try out.appendSlice(gpa, buf[0..@intCast(n)]);
        }
    }

    /// Reads at most 16 KiB each `pause_ms` until the server closes.
    fn readSlowly(self: ConnClient, pause_ms: i64) ![]u8 {
        var raw: std.ArrayList(u8) = .empty;
        errdefer raw.deinit(std.testing.allocator);
        var chunk: [16 * 1024]u8 = undefined;
        while (true) {
            const rc = std.c.read(self.fd, &chunk, chunk.len);
            if (rc <= 0) return raw.toOwnedSlice(std.testing.allocator);
            try raw.appendSlice(std.testing.allocator, chunk[0..@intCast(rc)]);
            testSleepMs(pause_ms);
        }
    }
};

test "connection (#1969): a client that sends its whole body first gets every refusal" {
    const gpa = std.testing.allocator;
    var server: ConnServer = undefined;
    try server.start(.normal, .{ .api_key = "secret-key" });
    defer server.stop();

    const body = try gpa.alloc(u8, 5 * 1024 * 1024);
    defer gpa.free(body);
    @memset(body, 'x');
    const good_key = "Authorization: Bearer secret-key\r\n";
    const small = 2 * 1024 * 1024;
    for ([_]struct { status: []const u8, target: []const u8, auth: []const u8, len: usize }{
        .{ .status = "401", .target = "/v1/completions", .auth = "", .len = small },
        .{ .status = "404", .target = "/v1/nothing", .auth = good_key, .len = small },
        .{ .status = "405", .target = "/v1/models", .auth = good_key, .len = small },
        .{ .status = "501", .target = "/v1/chat/completions", .auth = good_key, .len = small },
        .{ .status = "413", .target = "/v1/completions", .auth = good_key, .len = body.len },
    }) |c| for (0..3) |_| {
        errdefer std.debug.print("lost the {s}\n", .{c.status});
        const client = try ConnClient.open(server.port());
        defer client.close();
        var head_buf: [256]u8 = undefined;
        try client.sendAll(try std.fmt.bufPrint(&head_buf, "POST {s} HTTP/1.1\r\nHost: 127.0.0.1\r\n{s}Content-Length: {d}\r\n\r\n", .{ c.target, c.auth, c.len }));
        try client.sendAll(body[0..c.len]);
        const raw = try client.readAll(5_000);
        defer gpa.free(raw);
        try std.testing.expect(raw.len > 12);
        try std.testing.expectEqualStrings(c.status, raw["HTTP/1.1 ".len..][0..3]);
        try std.testing.expect(std.mem.endsWith(u8, raw, "}}\n"));
    };
}

test "connection (#1969): a client over the connection limit that sends its whole body first gets the 503" {
    const gpa = std.testing.allocator;
    var server: ConnServer = undefined;
    try server.start(.normal, .{ .max_connections = 1 });
    defer server.stop();
    const holder = try ConnClient.open(server.port());
    defer holder.close();
    try server.waitForConnections(1);

    const body = try gpa.alloc(u8, 2 * 1024 * 1024);
    defer gpa.free(body);
    @memset(body, 'x');
    for (0..3) |_| {
        const client = try ConnClient.open(server.port());
        defer client.close();
        var head_buf: [128]u8 = undefined;
        try client.sendAll(try std.fmt.bufPrint(&head_buf, "POST /v1/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: {d}\r\n\r\n", .{body.len}));
        try client.sendAll(body);
        const raw = try client.readAll(5_000);
        defer gpa.free(raw);
        try std.testing.expect(std.mem.startsWith(u8, raw, "HTTP/1.1 503"));
        try std.testing.expect(std.mem.indexOf(u8, raw, "server_busy") != null);
    }
}

test "connection (#2090): the 503 of a refused connection carries the code of its reason" {
    const gpa = std.testing.allocator;
    var server: ConnServer = undefined;
    try server.start(.normal, .{});
    defer server.stop();

    for ([_]struct { reason: []const u8, code: []const u8 }{
        .{ .reason = "server is shutting down", .code = "\"code\":\"server_shutting_down\"" },
        .{ .reason = "too many concurrent connections", .code = "\"code\":\"server_busy\"" },
    }) |c| {
        const pair = try ConnPair.open();
        const client: ConnClient = .{ .fd = pair.client_fd };
        defer client.close();
        // The server owns and closes its end; the client sends nothing, so the answer ends at once.
        server.srv.refuse(pair.server_fd, c.reason);
        _ = std.c.shutdown(client.fd, std.posix.SHUT.WR);
        const raw = try client.readAll(5_000);
        defer gpa.free(raw);
        try std.testing.expect(std.mem.startsWith(u8, raw, "HTTP/1.1 503"));
        try std.testing.expect(std.mem.indexOf(u8, raw, c.code) != null);
    }
}

test "connection (#1969): a slow HTTP/1.0 client gets its whole stream" {
    const gpa = std.testing.allocator;
    // Larger than the socket buffers, so the end of the stream still waits at the server when qsrv has written it.
    const model_name = try gpa.alloc(u8, 256 * 1024);
    defer gpa.free(model_name);
    @memset(model_name, 'm');
    var server: ConnServer = undefined;
    try server.startNamed(model_name, .normal, .{});
    defer server.stop();
    server.fake.prefill_delay_ns = 200 * std.time.ns_per_ms;

    const client = try ConnClient.open(server.port());
    defer client.close();
    const request = try std.fmt.allocPrint(gpa, "POST /v1/completions HTTP/1.0\r\nContent-Length: {d}\r\n\r\n{{\"model\":\"{s}\",\"prompt\":\"hello\",\"stream\":true}}", .{
        "{\"model\":\"\",\"prompt\":\"hello\",\"stream\":true}".len + model_name.len,
        model_name,
    });
    defer gpa.free(request);
    try client.sendAll(request);
    // Some old clients end the body with an extra line end. It arrives while the request runs, so qsrv does not read it.
    testSleepMs(50);
    try client.sendAll("\r\n");
    const raw = try client.readSlowly(10);
    defer gpa.free(raw);
    try std.testing.expect(std.mem.endsWith(u8, raw, "data: [DONE]\n\n"));
}

test "connection (#1969): a client that does not read loses its slot at the write limit, also if it keeps sending" {
    const gpa = std.testing.allocator;
    // One answer is larger than the socket buffers, so its write waits for the client.
    const model_name = try gpa.alloc(u8, 8 * 1024 * 1024);
    defer gpa.free(model_name);
    @memset(model_name, 'm');
    for ([_]bool{ false, true }) |keeps_sending| {
        errdefer std.debug.print("the slot is still held, keeps_sending={}\n", .{keeps_sending});
        var server: ConnServer = undefined;
        // Only the write limit is short. Any other wait for this client is far longer than the test waits.
        try server.startNamed(model_name, .normal, .{
            .max_connections = 1,
            .write_stall_timeout_ms = 200,
            .finish_idle_timeout_ms = 60_000,
            .finish_total_timeout_ms = 60_000,
            .shutdown_drain_ms = 200,
        });
        defer server.stop();

        const client = try ConnClient.open(server.port());
        defer client.close();
        try server.waitForConnections(1);
        try client.sendAll("GET /v1/models HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n");
        const deadline_ms = testNowMs() + 10_000;
        while (server.liveConnections() != 0) : (testSleepMs(10)) {
            if (testNowMs() >= deadline_ms) return error.TestUnexpectedResult;
            // The server may close the socket at any moment, so a failed send is fine.
            if (keeps_sending) _ = std.c.send(client.fd, "x", 1, std.posix.MSG.DONTWAIT | std.posix.MSG.NOSIGNAL);
        }
        try server.waitHealthy(5_000);
    }
}

test "connection (#1969): the next request in the buffer does not run when its client is gone" {
    inline for (.{ "true", "false" }) |stream| {
        errdefer std.debug.print("stream={s}\n", .{stream});
        var server: ConnServer = undefined;
        try server.start(.hold_prefill_until_cancel, .{ .shutdown_drain_ms = 200 });
        defer server.stop();
        const client = try ConnClient.open(server.port());
        defer client.close();
        try server.waitForConnections(1);
        const body = "{\"model\":\"conn-model\",\"prompt\":\"go\",\"stream\":" ++ stream ++ "}";
        const one = std.fmt.comptimePrint("POST /v1/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: {d}\r\n\r\n{s}", .{ body.len, body });
        // One send, so that the server reads the second request together with the first one.
        try client.sendAll(one ++ one);
        try server.fake.waitRunning();
        try std.testing.expectEqual(@as(c_int, 0), std.c.shutdown(client.fd, std.posix.SHUT.WR));
        try server.waitForConnections(0);
        try std.testing.expectEqual(@as(u32, 1), server.fake.submit_count.load(.acquire));
        try std.testing.expectEqual(@as(u32, 1), server.fake.running_cancel_observed.load(.acquire));
        try server.fake.expectNoWaitTimeout();
    }
}

/// A `Connection` without a server. Every limit is far longer than a test may take, except the one that it names.
const ConnPair = struct {
    const LONG_MS = 30_000;
    const long_limits: qs.connection.Limits = .{
        .head_ms = LONG_MS,
        .keep_alive_idle_ms = LONG_MS,
        .body_idle_ms = LONG_MS,
        .body_total_ms = LONG_MS,
        .write_stall_ms = LONG_MS,
        .finish_idle_ms = LONG_MS,
        .finish_total_ms = LONG_MS,
        .finish_max_bytes = 1024 * 1024,
    };

    server_fd: std.c.fd_t,
    client_fd: std.c.fd_t,
    read_buf: [256]u8 = undefined,
    write_buf: [256]u8 = undefined,

    fn open() !ConnPair {
        var fds: [2]std.c.fd_t = undefined;
        if (std.c.socketpair(std.c.AF.UNIX, std.c.SOCK.STREAM, 0, &fds) != 0) return error.TestUnexpectedResult;
        // As `Connection` needs it.
        try qs.HttpServer.setFdNonBlocking(fds[0], true);
        return .{ .server_fd = fds[0], .client_fd = fds[1] };
    }

    fn connection(self: *ConnPair, limits: qs.connection.Limits) qs.connection.Connection {
        return .init(self.server_fd, std.testing.io, limits, null, &self.read_buf, &self.write_buf);
    }

    /// Sends to the client until its socket takes no more.
    fn fill(self: *const ConnPair) !void {
        const chunk: [4096]u8 = @splat('x');
        var len: usize = chunk.len;
        while (true) {
            const rc = std.c.send(self.server_fd, &chunk, len, std.posix.MSG.NOSIGNAL);
            if (rc > 0) continue;
            switch (std.posix.errno(rc)) {
                .INTR => continue,
                .AGAIN, .NOBUFS => {},
                else => return error.TestUnexpectedResult,
            }
            // A little room can be left that is too small for a whole chunk.
            if (len == 1) return;
            len = 1;
        }
    }
};

test "connection (#1969): nothing waits for a client that is gone, however the connection learned of it" {
    const Trigger = enum { write_at_its_limit, look_of_the_request };
    for ([_]Trigger{ .write_at_its_limit, .look_of_the_request }) |trigger| {
        errdefer std.debug.print("trigger: {s}\n", .{@tagName(trigger)});
        var pair = try ConnPair.open();
        defer _ = std.c.close(pair.client_fd);
        var limits = ConnPair.long_limits;
        if (trigger == .write_at_its_limit) limits.write_stall_ms = 50;
        var conn = pair.connection(limits);
        defer conn.close();
        try pair.fill();
        // As in a stream: the header waits in the buffer for the first token.
        try conn.writer.writeAll("HTTP/1.1 200 OK\r\n\r\n");
        const t0_ms = testNowMs();
        switch (trigger) {
            .write_at_its_limit => try std.testing.expectError(error.WriteFailed, conn.writer.flush()),
            .look_of_the_request => {
                try std.testing.expect(!conn.isClientGone());
                try std.testing.expectEqual(@as(c_int, 0), std.c.shutdown(pair.client_fd, std.posix.SHUT.WR));
                var bridge: qs.stream_bridge.RequestBridge = .init(std.testing.io, null);
                bridge.client = &conn;
                try std.testing.expect(bridge.next() == .client_disconnected);
            },
        }
        try std.testing.expect(conn.client_gone);
        try std.testing.expectError(error.WriteFailed, conn.writer.flush());
        conn.beginRequestHead(true);
        try std.testing.expectError(error.ReadFailed, conn.reader.takeByte());
        // Not a timeout, which would get a 408.
        try std.testing.expectEqual(qs.connection.Connection.TimeoutKind.none, conn.timeout_kind);
        conn.beginAnswer();
        conn.finish();
        try std.testing.expect(testNowMs() - t0_ms < ConnPair.LONG_MS / 2);
    }
}

test "connection (#1969): a client that never stops sending does not outlast the limit of a request body" {
    var pair = try ConnPair.open();
    defer _ = std.c.close(pair.client_fd);
    var limits = ConnPair.long_limits;
    limits.body_total_ms = 1;
    var conn = pair.connection(limits);
    defer conn.close();
    const more: [64]u8 = @splat('x');
    try std.testing.expectEqual(@as(isize, more.len), std.c.write(pair.client_fd, &more, more.len));
    conn.beginRequestBody();
    testSleepMs(20);
    try std.testing.expectError(error.ReadFailed, conn.reader.takeByte());
    try std.testing.expectEqual(qs.connection.Connection.TimeoutKind.body, conn.timeout_kind);
}

test "connection (#1969): a stream that its client does not read is cancelled after the write limit" {
    var log_buf: CaptureLogBuf = .{ .gpa = std.testing.allocator };
    defer log_buf.deinit();
    var log_sink = log_buf.sink();
    const gpa = std.testing.allocator;
    // One event is larger than the socket buffers.
    const model_name = try gpa.alloc(u8, 8 * 1024 * 1024);
    defer gpa.free(model_name);
    @memset(model_name, 'm');
    var server: ConnServer = undefined;
    try server.startNamed(model_name, .hold_until_cancel, .{
        .max_body_bytes = 16 * 1024 * 1024,
        .write_stall_timeout_ms = 200,
        .shutdown_drain_ms = 200,
        .diag_sink = &log_sink,
    });
    var stopped = false;
    defer if (!stopped) server.stop();

    const client = try ConnClient.open(server.port());
    defer client.close();
    const request = try std.fmt.allocPrint(gpa, "POST /v1/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: {d}\r\n\r\n{{\"model\":\"{s}\",\"prompt\":\"go\",\"stream\":true}}", .{
        "{\"model\":\"\",\"prompt\":\"go\",\"stream\":true}".len + model_name.len,
        model_name,
    });
    defer gpa.free(request);
    try client.sendAll(request);
    // The fake engine ends the request only when it is cancelled, or after `WAIT_TIMEOUT_MS`, which is later than this.
    const deadline_ms = testNowMs() + 10_000;
    while (server.liveConnections() != 0) : (testSleepMs(10)) {
        if (testNowMs() >= deadline_ms) return error.TestUnexpectedResult;
    }
    try std.testing.expectEqual(@as(u32, 1), server.fake.running_cancel_observed.load(.acquire));
    try server.fake.expectNoWaitTimeout();
    server.stop();
    stopped = true;
    try std.testing.expect(std.mem.indexOf(u8, log_buf.buf.items, "finish=disconnected") != null);
}

test "connection (#1969): a client that reads slowly for longer than every limit gets the whole answer" {
    const gpa = std.testing.allocator;
    // Larger than the socket buffers, so qsrv waits for the client again and again. One such wait took up to 500 ms on
    // macOS, because the kernel reports what the client has read only in large steps. The limits are well above that.
    const model_name = try gpa.alloc(u8, 4 * 1024 * 1024);
    defer gpa.free(model_name);
    @memset(model_name, 'm');
    var server: ConnServer = undefined;
    try server.startNamed(model_name, .normal, .{
        .head_read_timeout_ms = 2_000,
        .body_idle_timeout_ms = 2_000,
        .body_total_timeout_ms = 2_000,
        .keep_alive_idle_timeout_ms = 2_000,
        .write_stall_timeout_ms = 2_000,
        .finish_idle_timeout_ms = 200,
        .finish_total_timeout_ms = 400,
    });
    defer server.stop();

    const client = try ConnClient.open(server.port());
    defer client.close();
    try client.sendAll("GET /v1/models HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n");
    const t0_ms = testNowMs();
    const raw = try client.readSlowly(15);
    defer gpa.free(raw);
    try std.testing.expect(testNowMs() - t0_ms > 3_000);
    try std.testing.expect(std.mem.indexOf(u8, raw, model_name) != null);
    try std.testing.expect(std.mem.endsWith(u8, raw, "}]}\n"));
}

test "connection (#1969): a stream that is silent for longer than the write limit goes on" {
    const gpa = std.testing.allocator;
    var server: ConnServer = undefined;
    try server.start(.normal, .{ .write_stall_timeout_ms = 100 });
    defer server.stop();
    server.fake.prefill_delay_ns = 500 * std.time.ns_per_ms;

    var r = try sendRawHttp(gpa, std.testing.io, server.port(), "POST", "/v1/completions", "{\"model\":\"conn-model\",\"prompt\":\"hi\",\"stream\":true}", null);
    defer r.deinit(gpa);
    try std.testing.expectEqual(@as(u16, 200), r.status);
    try std.testing.expect(std.mem.indexOf(u8, r.body, "[DONE]") != null);
}

test "connection (#1969): a body that sends one byte before each pause limit ends at the total limit" {
    const gpa = std.testing.allocator;
    var server: ConnServer = undefined;
    try server.start(.normal, .{ .body_idle_timeout_ms = 2_000, .body_total_timeout_ms = 500 });
    defer server.stop();

    const client = try ConnClient.open(server.port());
    defer client.close();
    try client.sendAll("POST /v1/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: 1000\r\n\r\n");
    var answered = false;
    for (0..60) |_| {
        try client.sendAll("x");
        var pfd = [_]std.posix.pollfd{.{ .fd = client.fd, .events = std.posix.POLL.IN, .revents = 0 }};
        if (try std.posix.poll(&pfd, 50) > 0) {
            answered = true;
            break;
        }
    }
    try std.testing.expect(answered);
    const raw = try client.readAll(5_000);
    defer gpa.free(raw);
    try std.testing.expect(std.mem.startsWith(u8, raw, "HTTP/1.1 408"));
}

test "connection (#1969): a log that nobody reads holds up no request and counts the lines it drops" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    const BlockedLog = struct {
        mu: std.Io.Mutex = .init,
        buf: CaptureLogBuf,

        fn write(ctx: ?*anyopaque, bytes: []const u8) void {
            const self: *@This() = @ptrCast(@alignCast(ctx.?));
            self.mu.lockUncancelable(std.testing.io);
            defer self.mu.unlock(std.testing.io);
            CaptureLogBuf.writeCb(@ptrCast(&self.buf), bytes);
        }
    };
    var log: BlockedLog = .{ .buf = .{ .gpa = gpa } };
    defer log.buf.deinit();
    var sink: qs.diag.LogSink = .{ .write_ctx = @ptrCast(&log), .write_fn = BlockedLog.write };
    const queue = try gpa.create(qs.diag.LogQueue);
    defer gpa.destroy(queue);
    queue.* = .{ .io = io };
    try queue.start(&sink);

    const sent = 3 * qs.diag.LogQueue.MAX_LINES;
    log.mu.lockUncancelable(io);
    for (0..sent) |i| sink.writeNote(io, "line {d}", .{i});
    log.mu.unlock(io);
    queue.close(10_000);

    const text = log.buf.buf.items;
    const written = std.mem.count(u8, text, "qsrv: line ");
    try std.testing.expect(written >= qs.diag.LogQueue.MAX_LINES and written < sent);
    var dropped: usize = 0;
    var lines = std.mem.splitScalar(u8, text, '\n');
    while (lines.next()) |line| {
        if (std.mem.indexOf(u8, line, " log lines were dropped") == null) continue;
        const number = line["qsrv: ".len..];
        dropped += try std.fmt.parseInt(usize, number[0..std.mem.indexOfScalar(u8, number, ' ').?], 10);
    }
    try std.testing.expectEqual(sent, written + dropped);
}

test "connection (#1969): stop() during the error answer to a body does not lose the answer" {
    const gpa = std.testing.allocator;
    var server: ConnServer = undefined;
    try server.start(.normal, .{ .max_body_bytes = 1024 });
    defer server.stop();

    const body = try gpa.alloc(u8, 5 * 1024 * 1024);
    defer gpa.free(body);
    @memset(body, 'x');
    const client = try ConnClient.open(server.port());
    defer client.close();
    var head_buf: [128]u8 = undefined;
    try client.sendAll(try std.fmt.bufPrint(&head_buf, "POST /v1/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: {d}\r\n\r\n", .{body.len}));
    var pfd = [_]std.posix.pollfd{.{ .fd = client.fd, .events = std.posix.POLL.IN, .revents = 0 }};
    try std.testing.expectEqual(@as(usize, 1), try std.posix.poll(&pfd, 5_000));
    server.srv.stop();
    try client.sendAll(body);
    const raw = try client.readAll(5_000);
    defer gpa.free(raw);
    try std.testing.expect(std.mem.startsWith(u8, raw, "HTTP/1.1 413"));
    try std.testing.expect(std.mem.endsWith(u8, raw, "}}\n"));
}

test "cli: --allow-origin parses valid entries and rejects malformed values" {
    const ok = try qs.cli.parseArgs(&.{
        "--allow-origin", "https://ui.example.test,host.docker.internal",
        "--allow-origin", "http://[::1]:3000",
        "--allow-origin", "vscode-webview://ext-1",
        "--allow-origin", "null",
        "--allow-origin", "*",
    });
    try std.testing.expectEqual(@as(usize, 5), ok.allowOrigins().len);
    try std.testing.expect(qs.browser_guard.hasWildcard(ok.allowOrigins()));

    // Unused allow_origins_buf slots are initialized (not undefined), so expectEqualDeep is safe.
    for (ok.allow_origins_buf[ok.allow_origins_len..]) |unused_slot| {
        try std.testing.expectEqualStrings("", unused_slot);
    }
    const ok_again = try qs.cli.parseArgs(&.{
        "--allow-origin", "https://ui.example.test,host.docker.internal",
        "--allow-origin", "http://[::1]:3000",
        "--allow-origin", "vscode-webview://ext-1",
        "--allow-origin", "null",
        "--allow-origin", "*",
    });
    try std.testing.expectEqualDeep(ok, ok_again);
    const default_a = try qs.cli.parseArgs(&.{});
    const default_b = qs.cli.CliArgs{};
    try std.testing.expectEqualDeep(default_a, default_b);

    // Subcommands that do not start a public HTTP server refuse --allow-origin.
    try std.testing.expectError(error.UnknownFlag, qs.cli.parseCommand(&.{ "bench", "--allow-origin", "https://ui.example.test" }));
    try std.testing.expectError(error.UnknownFlag, qs.cli.parseCommand(&.{ "recipe", "show", "--allow-origin", "https://ui.example.test" }));

    const bad_values = [_][]const u8{
        "",
        ",https://ui.example.test",
        "https://ui.example.test,",
        "https://a.test,,https://b.test",
        "https://ui.example.test/",
        "https://ui.example.test/v1",
        "https://ui.example.test?a=1",
        "https://ui.example.test#frag",
        "*.example.test",
        "https://*.example.test",
        "https://user@ui.example.test",
        " https://ui.example.test",
        "https://ui.example.test ",
        "localhost.",
        "https://ui.example.test.",
        "https://ui.example.test:0",
        "https://ui.example.test:080",
        "https://ui.example.test:99999",
        "host.docker.internal:8080",
        "2130706433",
        "0x7f.1",
        "http://2130706433",
        "http://0x7f.1",
        "http://[fe80::1%25en0]",
        "http://[fe80::1%en0]",
        "://missing-scheme",
        "1http://bad-scheme.test",
    };
    for (bad_values) |bad| {
        errdefer std.debug.print("unexpectedly accepted --allow-origin '{s}'\n", .{bad});
        try std.testing.expectError(error.InvalidValue, qs.cli.parseArgs(&.{ "--allow-origin", bad }));
    }
}

test "http: keyless origin and host guard returns 403 before body read" {
    const gpa = std.testing.allocator;
    var server: ConnServer = undefined;
    try server.start(.normal, .{});
    defer server.stop();

    const sendRaw = struct {
        fn call(port: u16, wire: []const u8) ![]u8 {
            const client = try ConnClient.open(port);
            defer client.close();
            try client.sendAll(wire);
            return client.readAll(5_000);
        }
    }.call;

    // 1a. Complete valid text/plain POST with unlisted Origin -> 403, Connection: close, 0 submits.
    //     Without the Origin check this request succeeds with 200 and 1 submit.
    {
        const raw = try sendRaw(
            server.port(),
            "POST /v1/completions HTTP/1.1\r\n" ++
                "Host: 127.0.0.1:8080\r\n" ++
                "Origin: https://other.test\r\n" ++
                "Content-Type: text/plain\r\n" ++
                "Content-Length: 36\r\n\r\n" ++
                "{\"model\":\"conn-model\",\"prompt\":\"hi\"}",
        );
        defer gpa.free(raw);
        try std.testing.expect(std.mem.startsWith(u8, raw, "HTTP/1.1 403"));
        try std.testing.expect(containsIgnoreCase(raw, "connection: close"));
        try std.testing.expect(std.mem.indexOf(u8, raw, "--allow-origin") != null);
        try std.testing.expect(!containsIgnoreCase(raw, "access-control-"));
        try std.testing.expectEqual(@as(u32, 0), server.fake.submit_count.load(.acquire));
    }

    // 1b. Unlisted Origin with declared 1 MiB body never sent -> immediate 403 (body never read).
    {
        const raw = try sendRaw(
            server.port(),
            "POST /v1/chat/completions HTTP/1.1\r\n" ++
                "Host: 127.0.0.1:8080\r\n" ++
                "Origin: https://other.test\r\n" ++
                "Content-Type: text/plain\r\n" ++
                "Content-Length: 1048576\r\n\r\n",
        );
        defer gpa.free(raw);
        try std.testing.expect(std.mem.startsWith(u8, raw, "HTTP/1.1 403"));
        try std.testing.expect(containsIgnoreCase(raw, "connection: close"));
        try std.testing.expect(std.mem.indexOf(u8, raw, "--allow-origin") != null);
        try std.testing.expect(!containsIgnoreCase(raw, "access-control-"));
        try std.testing.expectEqual(@as(u32, 0), server.fake.submit_count.load(.acquire));
    }

    // 2. Unlisted DNS Host on GET /v1/models and POST /v1/completions -> 403, 0 submits.
    {
        const get_raw = try sendRaw(server.port(), "GET /v1/models HTTP/1.1\r\nHost: other.test:8080\r\n\r\n");
        defer gpa.free(get_raw);
        try std.testing.expect(std.mem.startsWith(u8, get_raw, "HTTP/1.1 403"));
        try std.testing.expect(std.mem.indexOf(u8, get_raw, "--allow-origin") != null);

        const post_raw = try sendRaw(
            server.port(),
            "POST /v1/completions HTTP/1.1\r\nHost: other.test:8080\r\nContent-Length: 36\r\n\r\n{\"model\":\"conn-model\",\"prompt\":\"hi\"}",
        );
        defer gpa.free(post_raw);
        try std.testing.expect(std.mem.startsWith(u8, post_raw, "HTTP/1.1 403"));
        try std.testing.expectEqual(@as(u32, 0), server.fake.submit_count.load(.acquire));
    }

    // 3. Edge refusals (all 403, Connection: close, no Access-Control headers, 0 submits).
    const refused = [_][]const u8{
        // Missing Host on HTTP/1.1
        "GET /v1/models HTTP/1.1\r\n\r\n",
        // Duplicate Host
        "GET /v1/models HTTP/1.1\r\nHost: 127.0.0.1\r\nHost: 127.0.0.1\r\n\r\n",
        // Duplicate Origin
        "GET /v1/models HTTP/1.1\r\nHost: 127.0.0.1\r\nOrigin: https://a.test\r\nOrigin: https://b.test\r\n\r\n",
        // Origin: null (unlisted)
        "GET /v1/models HTTP/1.1\r\nHost: 127.0.0.1\r\nOrigin: null\r\n\r\n",
        // Strict listed-only: another local port Origin is refused when unlisted
        "POST /v1/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nOrigin: http://localhost:3000\r\nContent-Length: 2\r\n\r\n{}",
        // Substring and trailing-dot traps
        "GET /v1/models HTTP/1.1\r\nHost: 127.0.0.1\r\nOrigin: http://localhost.other.test\r\n\r\n",
        "GET /v1/models HTTP/1.1\r\nHost: 127.0.0.1\r\nOrigin: http://127.0.0.1.nip.io\r\n\r\n",
        "GET /v1/models HTTP/1.1\r\nHost: localhost.\r\n\r\n",
        "GET /v1/models HTTP/1.1\r\nHost: 127.0.0.1.\r\n\r\n",
        // Non-dotted IPv4 and IPv6 zone IDs in Host
        "GET /v1/models HTTP/1.1\r\nHost: 2130706433\r\n\r\n",
        "GET /v1/models HTTP/1.1\r\nHost: 0x7f.1\r\n\r\n",
        "GET /v1/models HTTP/1.1\r\nHost: [fe80::1%25en0]\r\n\r\n",
        "GET /v1/models HTTP/1.1\r\nHost: [fe80::1%en0]\r\n\r\n",
        // Sec-Fetch-Site cross-site and same-site on both GET and POST (no Origin)
        "GET /v1/models HTTP/1.1\r\nHost: 127.0.0.1\r\nSec-Fetch-Site: cross-site\r\n\r\n",
        "GET /v1/models HTTP/1.1\r\nHost: 127.0.0.1\r\nSec-Fetch-Site: same-site\r\n\r\n",
        "POST /v1/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nSec-Fetch-Site: cross-site\r\nContent-Length: 2\r\n\r\n{}",
        "POST /v1/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nSec-Fetch-Site: same-site\r\nContent-Length: 2\r\n\r\n{}",
        // OPTIONS and /health are also gated
        "OPTIONS /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nOrigin: https://other.test\r\n\r\n",
        "GET /health HTTP/1.1\r\nHost: other.test\r\n\r\n",
    };
    for (refused) |wire| {
        errdefer std.debug.print("expected 403 for wire:\n{s}\n", .{wire});
        const raw = try sendRaw(server.port(), wire);
        defer gpa.free(raw);
        try std.testing.expect(std.mem.startsWith(u8, raw, "HTTP/1.1 403"));
        try std.testing.expect(containsIgnoreCase(raw, "connection: close"));
        try std.testing.expect(!containsIgnoreCase(raw, "access-control-"));
    }
    try std.testing.expectEqual(@as(u32, 0), server.fake.submit_count.load(.acquire));

    // 4. Absolute-form target never reaches a handler (404, 0 submits).
    {
        const raw = try sendRaw(
            server.port(),
            "POST http://other.test/v1/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: 2\r\n\r\n{}",
        );
        defer gpa.free(raw);
        try std.testing.expect(std.mem.startsWith(u8, raw, "HTTP/1.1 404"));
        try std.testing.expectEqual(@as(u32, 0), server.fake.submit_count.load(.acquire));
    }

    // 5. Allowed local requests: IPv4, localhost, IPv6, LAN IP literal, and HTTP/1.0 without Host.
    const allowed = [_][]const u8{
        "GET /v1/models HTTP/1.1\r\nHost: 127.0.0.1:8080\r\nConnection: close\r\n\r\n",
        "GET /v1/models HTTP/1.1\r\nHost: LOCALHOST:8080\r\nConnection: close\r\n\r\n",
        "GET /v1/models HTTP/1.1\r\nHost: [::1]:8080\r\nConnection: close\r\n\r\n",
        "GET /v1/models HTTP/1.1\r\nHost: 192.168.1.50:8080\r\nConnection: close\r\n\r\n",
        "GET /v1/models HTTP/1.0\r\n\r\n",
    };
    for (allowed) |wire| {
        errdefer std.debug.print("expected 200 for wire:\n{s}\n", .{wire});
        const raw = try sendRaw(server.port(), wire);
        defer gpa.free(raw);
        try std.testing.expect(std.mem.startsWith(u8, raw, "HTTP/1.1 200") or std.mem.startsWith(u8, raw, "HTTP/1.0 200"));
    }
}

test "http: --allow-origin entries, wildcard startup warning, and --api-key interaction" {
    const gpa = std.testing.allocator;

    const sendRaw = struct {
        fn call(port: u16, wire: []const u8) ![]u8 {
            const client = try ConnClient.open(port);
            defer client.close();
            try client.sendAll(wire);
            return client.readAll(5_000);
        }
    }.call;

    // 1. Explicit allow-list entries (origin, bare host, non-HTTP scheme, null); guard-only (no CORS echo).
    {
        const entries = [_][]const u8{
            "https://ui.example.test,host.docker.internal",
            "vscode-webview://ext-1",
            "null",
        };
        var server: ConnServer = undefined;
        try server.start(.normal, .{ .allow_origins = &entries });
        defer server.stop();

        // Exact origin allowed (even when browser sends Sec-Fetch-Site: cross-site); zero ACAO header.
        const ok_origin = try sendRaw(
            server.port(),
            "GET /v1/models HTTP/1.1\r\nHost: 127.0.0.1\r\nOrigin: https://ui.example.test\r\nSec-Fetch-Site: cross-site\r\nConnection: close\r\n\r\n",
        );
        defer gpa.free(ok_origin);
        try std.testing.expect(std.mem.startsWith(u8, ok_origin, "HTTP/1.1 200"));
        try std.testing.expect(!containsIgnoreCase(ok_origin, "access-control-"));

        // Origin's host also allowed in Host; bare host allowed in Host only (refused as Origin).
        const ok_origin_host = try sendRaw(server.port(), "GET /v1/models HTTP/1.1\r\nHost: ui.example.test:8080\r\nConnection: close\r\n\r\n");
        defer gpa.free(ok_origin_host);
        try std.testing.expect(std.mem.startsWith(u8, ok_origin_host, "HTTP/1.1 200"));

        const ok_bare_host = try sendRaw(server.port(), "GET /v1/models HTTP/1.1\r\nHost: host.docker.internal:8080\r\nConnection: close\r\n\r\n");
        defer gpa.free(ok_bare_host);
        try std.testing.expect(std.mem.startsWith(u8, ok_bare_host, "HTTP/1.1 200"));

        const bad_bare_origin = try sendRaw(
            server.port(),
            "GET /v1/models HTTP/1.1\r\nHost: host.docker.internal:8080\r\nOrigin: http://host.docker.internal\r\nConnection: close\r\n\r\n",
        );
        defer gpa.free(bad_bare_origin);
        try std.testing.expect(std.mem.startsWith(u8, bad_bare_origin, "HTTP/1.1 403"));

        // Non-HTTP scheme and literal null allowed when listed; OPTIONS keeps existing 405 behavior (no 204/ACAO).
        const ok_wv = try sendRaw(server.port(), "GET /v1/models HTTP/1.1\r\nHost: 127.0.0.1\r\nOrigin: vscode-webview://ext-1\r\nConnection: close\r\n\r\n");
        defer gpa.free(ok_wv);
        try std.testing.expect(std.mem.startsWith(u8, ok_wv, "HTTP/1.1 200"));

        const ok_null = try sendRaw(server.port(), "GET /v1/models HTTP/1.1\r\nHost: 127.0.0.1\r\nOrigin: null\r\nConnection: close\r\n\r\n");
        defer gpa.free(ok_null);
        try std.testing.expect(std.mem.startsWith(u8, ok_null, "HTTP/1.1 200"));

        const opt_resp = try sendRaw(
            server.port(),
            "OPTIONS /v1/models HTTP/1.1\r\nHost: 127.0.0.1\r\nOrigin: https://ui.example.test\r\nConnection: close\r\n\r\n",
        );
        defer gpa.free(opt_resp);
        try std.testing.expect(std.mem.startsWith(u8, opt_resp, "HTTP/1.1 405"));
        try std.testing.expect(!containsIgnoreCase(opt_resp, "access-control-"));
    }

    // 2. Wildcard --allow-origin '*' logs startup warning and disables both checks.
    {
        var cap: CaptureLogBuf = .{ .gpa = gpa };
        defer cap.deinit();
        var sink: qs.diag.LogSink = .{ .write_ctx = @ptrCast(&cap), .write_fn = CaptureLogBuf.writeCb };
        const star = [_][]const u8{"*"};
        var server: ConnServer = undefined;
        try server.start(.normal, .{ .allow_origins = &star, .diag_sink = &sink });
        defer server.stop();

        try std.testing.expect(std.mem.indexOf(u8, cap.buf.items, qs.browser_guard.WILDCARD_WARNING_LINE) != null);
        const ok_star = try sendRaw(
            server.port(),
            "GET /v1/models HTTP/1.1\r\nHost: other.test\r\nOrigin: https://other.test\r\nConnection: close\r\n\r\n",
        );
        defer gpa.free(ok_star);
        try std.testing.expect(std.mem.startsWith(u8, ok_star, "HTTP/1.1 200"));
    }

    // 3. Keyed server (--api-key): skips guard inside checkBrowserAccess; valid key serves, missing key gets 401 and 0 submits.
    {
        var server: ConnServer = undefined;
        try server.start(.normal, .{ .api_key = "secret-key" });
        defer server.stop();

        const no_key = try sendRaw(
            server.port(),
            "POST /v1/completions HTTP/1.1\r\nHost: other.test:8080\r\nOrigin: https://other.test\r\nContent-Length: 36\r\n\r\n{\"model\":\"conn-model\",\"prompt\":\"hi\"}",
        );
        defer gpa.free(no_key);
        try std.testing.expect(std.mem.startsWith(u8, no_key, "HTTP/1.1 401"));
        try std.testing.expectEqual(@as(u32, 0), server.fake.submit_count.load(.acquire));

        const with_key = try sendRaw(
            server.port(),
            "GET /v1/models HTTP/1.1\r\nHost: other.test:8080\r\nOrigin: https://other.test\r\nAuthorization: Bearer secret-key\r\nConnection: close\r\n\r\n",
        );
        defer gpa.free(with_key);
        try std.testing.expect(std.mem.startsWith(u8, with_key, "HTTP/1.1 200"));
    }
}

test "browser_guard: GET/HEAD read-only route invariant" {
    const gpa = std.testing.allocator;

    // Route-table invariant: no side-effecting route accepts GET or HEAD.
    var server: ConnServer = undefined;
    try server.start(.normal, .{});
    defer server.stop();

    const routes = [_][]const u8{ "/v1/chat/completions", "/v1/completions", "/tokenize" };
    const methods = [_][]const u8{ "GET", "HEAD" };
    for (routes) |route| {
        for (methods) |method| {
            var r = try sendRawHttp(gpa, std.testing.io, server.port(), method, route, null, null);
            defer r.deinit(gpa);
            try std.testing.expectEqual(@as(u16, 405), r.status);
        }
    }
    try std.testing.expectEqual(@as(u32, 0), server.fake.submit_count.load(.acquire));
}

test "cli and api_key: --api-key-file parses, enforces permissions/type/symlink/empty, and never leaks key bytes" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;

    // 1. CLI parsing & conflict with --api-key.
    {
        const parsed = try qs.cli.parseArgs(&.{ "--api-key-file", "/tmp/qsrv-key" });
        try std.testing.expectEqualStrings("/tmp/qsrv-key", parsed.api_key_file.?);
        try std.testing.expectEqual(@as(?[]const u8, null), parsed.api_key);
        try std.testing.expectError(error.InvalidValue, qs.cli.parseArgs(&.{ "--api-key-file", "" }));
        try std.testing.expectError(error.DuplicateFlag, qs.cli.parseArgs(&.{ "--api-key-file", "a", "--api-key-file", "b" }));
        try std.testing.expectError(error.UnknownFlag, qs.cli.parseCommand(&.{ "bench", "--api-key-file", "a" }));

        const both = [_][]const u8{ "--api-key", "super-secret-inline", "--api-key-file", "/tmp/qsrv-key" };
        try std.testing.expectError(error.ApiKeyAndApiKeyFile, qs.cli.parseArgs(&both));
    }

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const base_dir = try tmp.dir.realPathFileAlloc(io, ".", gpa);
    defer gpa.free(base_dir);

    const chmodPath = struct {
        fn call(a: Allocator, p: []const u8, mode: std.c.mode_t) !void {
            const z = try a.dupeSentinel(u8, p, 0);
            defer a.free(z);
            const c_chmod = struct {
                extern "c" fn chmod(path: [*:0]const u8, m: std.c.mode_t) c_int;
            }.chmod;
            try std.testing.expectEqual(@as(c_int, 0), c_chmod(z.ptr, mode));
        }
    }.call;

    const secret = "qsrv-file-secret-9f8e7d";

    // 2. Valid 0600 file (multi-line), 0400 file (CRLF), and no-newline file.
    {
        const p1 = try std.fmt.allocPrint(gpa, "{s}/k600", .{base_dir});
        defer gpa.free(p1);
        try tmp.dir.writeFile(io, .{ .sub_path = "k600", .data = secret ++ "\nsecond-line-ignored\n" });
        try chmodPath(gpa, p1, 0o600);
        const k1 = try qs.api_key.loadFileAlloc(gpa, p1, null);
        defer gpa.free(k1);
        try std.testing.expectEqualStrings(secret, k1);

        const p2 = try std.fmt.allocPrint(gpa, "{s}/k400", .{base_dir});
        defer gpa.free(p2);
        try tmp.dir.writeFile(io, .{ .sub_path = "k400", .data = secret ++ "\r\n" });
        try chmodPath(gpa, p2, 0o400);
        defer chmodPath(gpa, p2, 0o600) catch {};
        const k2 = try qs.api_key.loadFileAlloc(gpa, p2, null);
        defer gpa.free(k2);
        try std.testing.expectEqualStrings(secret, k2);

        const p3 = try std.fmt.allocPrint(gpa, "{s}/knonl", .{base_dir});
        defer gpa.free(p3);
        try tmp.dir.writeFile(io, .{ .sub_path = "knonl", .data = secret });
        try chmodPath(gpa, p3, 0o600);
        const k3 = try qs.api_key.loadFileAlloc(gpa, p3, null);
        defer gpa.free(k3);
        try std.testing.expectEqualStrings(secret, k3);

        // End-to-end HTTP check with loaded key + log hygiene (key never appears in logs).
        var cap: CaptureLogBuf = .{ .gpa = gpa };
        defer cap.deinit();
        var sink: qs.diag.LogSink = .{ .write_ctx = @ptrCast(&cap), .write_fn = CaptureLogBuf.writeCb };
        var server: ConnServer = undefined;
        try server.start(.normal, .{ .api_key = k1, .diag_sink = &sink });
        defer server.stop();

        var unauth = try sendRawHttp(gpa, io, server.port(), "GET", "/v1/models", null, null);
        defer unauth.deinit(gpa);
        try std.testing.expectEqual(@as(u16, 401), unauth.status);
        try std.testing.expect(std.mem.indexOf(u8, unauth.body, secret) == null);

        var ok_r = try sendRawHttp(gpa, io, server.port(), "GET", "/v1/models", null, k1);
        defer ok_r.deinit(gpa);
        try std.testing.expectEqual(@as(u16, 200), ok_r.status);

        // Key from --api-key-file counts as a key for browser_guard: foreign Origin/Host
        // gets 401 (not 403) without the key and 200 with the key.
        {
            const client = try ConnClient.open(server.port());
            defer client.close();
            try client.sendAll(
                "POST /v1/completions HTTP/1.1\r\n" ++
                    "Host: other.test:8080\r\n" ++
                    "Origin: https://other.test\r\n" ++
                    "Content-Length: 36\r\n\r\n" ++
                    "{\"model\":\"conn-model\",\"prompt\":\"hi\"}",
            );
            const raw_401 = try client.readAll(5_000);
            defer gpa.free(raw_401);
            try std.testing.expect(std.mem.startsWith(u8, raw_401, "HTTP/1.1 401"));
            try std.testing.expect(std.mem.indexOf(u8, raw_401, secret) == null);
            try std.testing.expectEqual(@as(u32, 0), server.fake.submit_count.load(.acquire));
        }
        {
            const client = try ConnClient.open(server.port());
            defer client.close();
            const req = try std.fmt.allocPrint(
                gpa,
                "GET /v1/models HTTP/1.1\r\nHost: other.test:8080\r\nOrigin: https://other.test\r\nAuthorization: Bearer {s}\r\nConnection: close\r\n\r\n",
                .{k1},
            );
            defer gpa.free(req);
            try client.sendAll(req);
            const raw_200 = try client.readAll(5_000);
            defer gpa.free(raw_200);
            try std.testing.expect(std.mem.startsWith(u8, raw_200, "HTTP/1.1 200"));
        }
        try std.testing.expect(std.mem.indexOf(u8, cap.buf.items, secret) == null);
    }

    // 3. Refusal: missing file.
    {
        const missing = try std.fmt.allocPrint(gpa, "{s}/does-not-exist", .{base_dir});
        defer gpa.free(missing);
        var d: qs.api_key.Diagnostic = .{};
        try std.testing.expectError(error.ApiKeyFileMissing, qs.api_key.loadFileAlloc(gpa, missing, &d));
        try std.testing.expect(std.mem.indexOf(u8, d.message(), "does-not-exist") != null);
    }

    // 4. Refusal: directory and FIFO (not regular files).
    {
        try tmp.dir.createDirPath(io, "dir-key");
        const dir_path = try std.fmt.allocPrint(gpa, "{s}/dir-key", .{base_dir});
        defer gpa.free(dir_path);
        var d1: qs.api_key.Diagnostic = .{};
        try std.testing.expectError(error.ApiKeyFileNotRegular, qs.api_key.loadFileAlloc(gpa, dir_path, &d1));
        try std.testing.expect(std.mem.indexOf(u8, d1.message(), "dir-key") != null);

        const fifo_path = try std.fmt.allocPrint(gpa, "{s}/fifo-key", .{base_dir});
        defer gpa.free(fifo_path);
        const fifo_z = try gpa.dupeSentinel(u8, fifo_path, 0);
        defer gpa.free(fifo_z);
        const mkfifo_fn = struct {
            extern "c" fn mkfifo(path: [*:0]const u8, mode: std.c.mode_t) c_int;
        }.mkfifo;
        try std.testing.expectEqual(@as(c_int, 0), mkfifo_fn(fifo_z.ptr, 0o600));
        var d2: qs.api_key.Diagnostic = .{};
        try std.testing.expectError(error.ApiKeyFileNotRegular, qs.api_key.loadFileAlloc(gpa, fifo_path, &d2));
        try std.testing.expect(std.mem.indexOf(u8, d2.message(), "fifo-key") != null);
    }

    // 5. Refusal: symlink leaf (even when pointing at a valid 0600 file).
    {
        const target = try std.fmt.allocPrint(gpa, "{s}/k600", .{base_dir});
        defer gpa.free(target);
        const link = try std.fmt.allocPrint(gpa, "{s}/k-link", .{base_dir});
        defer gpa.free(link);
        const tz = try gpa.dupeSentinel(u8, target, 0);
        defer gpa.free(tz);
        const lz = try gpa.dupeSentinel(u8, link, 0);
        defer gpa.free(lz);
        const symlink_fn = struct {
            extern "c" fn symlink(oldpath: [*:0]const u8, newpath: [*:0]const u8) c_int;
        }.symlink;
        try std.testing.expectEqual(@as(c_int, 0), symlink_fn(tz.ptr, lz.ptr));
        var d: qs.api_key.Diagnostic = .{};
        try std.testing.expectError(error.ApiKeyFileIsSymlink, qs.api_key.loadFileAlloc(gpa, link, &d));
        try std.testing.expect(std.mem.indexOf(u8, d.message(), "k-link") != null);
        try std.testing.expect(std.mem.indexOf(u8, d.message(), secret) == null);
    }

    // 6. Refusal: readable or writable by group (0640, 0620) or others (0604, 0644, 0602, 0622), never leaking key bytes.
    for ([_]struct { name: []const u8, mode: std.c.mode_t }{
        .{ .name = "k640", .mode = 0o640 },
        .{ .name = "k604", .mode = 0o604 },
        .{ .name = "k644", .mode = 0o644 },
        .{ .name = "k620", .mode = 0o620 },
        .{ .name = "k602", .mode = 0o602 },
        .{ .name = "k622", .mode = 0o622 },
    }) |row| {
        const p = try std.fmt.allocPrint(gpa, "{s}/{s}", .{ base_dir, row.name });
        defer gpa.free(p);
        try tmp.dir.writeFile(io, .{ .sub_path = row.name, .data = secret ++ "\n" });
        try chmodPath(gpa, p, row.mode);
        var d: qs.api_key.Diagnostic = .{};
        try std.testing.expectError(error.ApiKeyFileInsecurePermissions, qs.api_key.loadFileAlloc(gpa, p, &d));
        try std.testing.expect(std.mem.indexOf(u8, d.message(), row.name) != null);
        try std.testing.expect(std.mem.indexOf(u8, d.message(), "readable or writable by group or others") != null);
        try std.testing.expect(std.mem.indexOf(u8, d.message(), "chmod 600") != null);
        try std.testing.expect(std.mem.indexOf(u8, d.message(), secret) == null);
    }

    // 7. Refusal: empty file, empty first line, or file exceeding MAX_API_KEY_FILE_BYTES.
    for ([_]struct { name: []const u8, data: []const u8 }{
        .{ .name = "kempty", .data = "" },
        .{ .name = "knl", .data = "\n" ++ secret ++ "\n" },
        .{ .name = "kcrlf", .data = "\r\n" ++ secret ++ "\r\n" },
    }) |row| {
        const p = try std.fmt.allocPrint(gpa, "{s}/{s}", .{ base_dir, row.name });
        defer gpa.free(p);
        try tmp.dir.writeFile(io, .{ .sub_path = row.name, .data = row.data });
        try chmodPath(gpa, p, 0o600);
        var d: qs.api_key.Diagnostic = .{};
        try std.testing.expectError(error.ApiKeyFileEmpty, qs.api_key.loadFileAlloc(gpa, p, &d));
        try std.testing.expect(std.mem.indexOf(u8, d.message(), row.name) != null);
        try std.testing.expect(std.mem.indexOf(u8, d.message(), secret) == null);
    }
    {
        const big = try gpa.alloc(u8, qs.api_key.MAX_API_KEY_FILE_BYTES + 1);
        defer gpa.free(big);
        @memset(big, 'k');
        const p = try std.fmt.allocPrint(gpa, "{s}/kbig", .{base_dir});
        defer gpa.free(p);
        try tmp.dir.writeFile(io, .{ .sub_path = "kbig", .data = big });
        try chmodPath(gpa, p, 0o600);
        var d: qs.api_key.Diagnostic = .{};
        try std.testing.expectError(error.ApiKeyFileTooLarge, qs.api_key.loadFileAlloc(gpa, p, &d));
        try std.testing.expect(std.mem.indexOf(u8, d.message(), "kbig") != null);
    }
}

test "http: defaultMaxConnections scales with max_concurrent and clamps to RLIMIT_NOFILE" {
    const hs = qs.http_server;

    // Without --max-connections: at least 1024, or max_concurrent + 256 if higher.
    try std.testing.expectEqual(@as(u32, 1024), hs.defaultMaxConnections(1, null));
    try std.testing.expectEqual(@as(u32, 1024), hs.defaultMaxConnections(64, null));
    try std.testing.expectEqual(@as(u32, 1024), hs.defaultMaxConnections(768, null));
    try std.testing.expectEqual(@as(u32, 1280), hs.defaultMaxConnections(1024, null));
    try std.testing.expectEqual(@as(u32, 2304), hs.defaultMaxConnections(2048, null));

    // Clamps to RLIMIT_NOFILE - FD_RESERVE so qsrv never promises more open sockets than FDs.
    try std.testing.expectEqual(@as(u32, 1024), hs.defaultMaxConnections(1, 4096));
    try std.testing.expectEqual(@as(u32, 1024), hs.defaultMaxConnections(64, 1024 + hs.FD_RESERVE));
    try std.testing.expectEqual(@as(u32, 384), hs.defaultMaxConnections(64, 512));
    try std.testing.expectEqual(@as(u32, 128), hs.defaultMaxConnections(64, 256));
    try std.testing.expectEqual(@as(u32, 32), hs.defaultMaxConnections(64, 64));
    try std.testing.expectEqual(@as(u32, 1), hs.defaultMaxConnections(64, 1));

    // CLI tracks whether --max-connections was passed explicitly.
    const def_args = try qs.cli.parseArgs(&.{});
    try std.testing.expect(!def_args.max_connections_set);
    const exp_args = try qs.cli.parseArgs(&.{ "--max-connections", "40" });
    try std.testing.expect(exp_args.max_connections_set);
    try std.testing.expectEqual(@as(u32, 40), exp_args.max_connections);
    try std.testing.expectEqual(@as(u32, 40), hs.resolveMaxConnections(40, 256));
}

test "http: idle header and idle keep-alive connections release slots on timeout" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;

    // Two idle clients hold both slots, so the next client gets 503. Free slots give 200. The limits are long here, so a
    // slow computer cannot end a client of this part.
    {
        var server: ConnServer = undefined;
        try server.start(.normal, .{ .max_connections = 2, .finish_idle_timeout_ms = 10_000 });
        defer server.stop();
        {
            const c1 = try ConnClient.open(server.port());
            defer c1.close();
            const c2 = try ConnClient.open(server.port());
            defer c2.close();
            try server.waitForConnections(2);
            var full = try sendRawHttp(gpa, io, server.port(), "GET", "/v1/models", null, null);
            defer full.deinit(gpa);
            try std.testing.expectEqual(@as(u16, 503), full.status);
        }
        try server.waitForConnections(0);
        var free = try sendRawHttp(gpa, io, server.port(), "GET", "/v1/models", null, null);
        defer free.deinit(gpa);
        try std.testing.expectEqual(@as(u16, 200), free.status);
    }

    // The limits give the slots back while the clients stay open. The other limit is longer than all waits below, so that
    // it cannot do it instead.
    const other_ms = 120_000;
    const request_line = "GET /v1/models HTTP/1.1\r\n";
    for ([_]struct { name: []const u8, sent: []const u8, answer: []const u8 = "", limits: qs.ServerConfig }{
        .{ .name = "silent", .sent = "", .limits = .{ .head_read_timeout_ms = 120, .keep_alive_idle_timeout_ms = other_ms } },
        .{ .name = "part of a head", .sent = request_line, .limits = .{ .head_read_timeout_ms = 120, .keep_alive_idle_timeout_ms = other_ms } },
        .{ .name = "kept alive", .sent = request_line ++ "Host: 127.0.0.1\r\n\r\n", .answer = "HTTP/1.1 200", .limits = .{ .head_read_timeout_ms = other_ms, .keep_alive_idle_timeout_ms = 120 } },
    }) |row| {
        errdefer std.debug.print("row {s}\n", .{row.name});
        var config = row.limits;
        config.finish_idle_timeout_ms = 50;
        var server: ConnServer = undefined;
        try server.start(.normal, config);
        defer server.stop();
        const c1 = try ConnClient.open(server.port());
        defer c1.close();
        const c2 = try ConnClient.open(server.port());
        defer c2.close();
        for ([_]ConnClient{ c1, c2 }) |c| {
            // On a slow computer the limit can pass before the client sends. The slot must come back then too.
            c.sendAll(row.sent) catch {};
        }
        for ([_]ConnClient{ c1, c2 }) |c| {
            const raw = try c.readAll(15_000);
            defer gpa.free(raw);
            try std.testing.expect(std.mem.startsWith(u8, raw, row.answer));
        }
        try server.waitForConnections(0);
    }
}

test "http: 256 simultaneous clients connect and complete with zero 503s or resets" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;

    const N: usize = 256;
    // Only for a server that hangs. Under TSan on a small Linux machine the slowest answer took 15.3 s.
    const ANSWER_LIMIT_MS = 120_000;
    // One process holds both client and server sockets (2 * N + reserve FDs); raise soft
    // RLIMIT_NOFILE within the existing hard limit and restore afterwards.
    const old_limit = std.posix.getrlimit(.NOFILE) catch null;
    defer if (old_limit) |lim| {
        std.posix.setrlimit(.NOFILE, lim) catch {};
    };
    const eff_max_conn = qs.http_server.resolveMaxConnections(null, N);
    // Ensure this test process also has room for the 256 client-side sockets.
    _ = qs.http_server.raiseNofileForConnections(@intCast(N * 2 + 64));
    try std.testing.expect(eff_max_conn >= N);

    var server: ConnServer = undefined;
    try server.start(.normal, .{ .max_connections = eff_max_conn, .head_read_timeout_ms = ANSWER_LIMIT_MS });
    defer server.stop();

    // All 256 stay open together. They connect in groups, each after the server has accepted the one before: macOS
    // queues 128 connections by default and resets the rest, which no server can prevent.
    const GROUP = 64;
    var clients: [N]ConnClient = undefined;
    var opened: usize = 0;
    errdefer for (clients[0..opened]) |c| c.close();
    for (0..N) |i| {
        clients[i] = try ConnClient.open(server.port());
        opened += 1;
        if (opened % GROUP == 0) try server.waitForConnectionsWithin(@intCast(opened), ANSWER_LIMIT_MS);
    }

    const Shared = struct {
        io: std.Io,
        clients: []const ConnClient,
        gate_mu: std.Io.Mutex = .init,
        gate_cond: std.Io.Condition = .init,
        ready: usize = 0,
        go: bool = false,
        ok_count: std.atomic.Value(usize) = .init(0),
        status_503: std.atomic.Value(usize) = .init(0),
        other_status: std.atomic.Value(usize) = .init(0),
        send_errors: std.atomic.Value(usize) = .init(0),
        read_errors: std.atomic.Value(usize) = .init(0),
        read_timeouts: std.atomic.Value(usize) = .init(0),
        slowest_ms: std.atomic.Value(i64) = .init(0),
        unexpected_mu: std.Io.Mutex = .init,
        unexpected_set: bool = false,
        unexpected_len: usize = 0,
        unexpected_buf: [160]u8 = @splat(0),

        fn recordUnexpected(self: *@This(), label: []const u8) void {
            self.unexpected_mu.lockUncancelable(self.io);
            defer self.unexpected_mu.unlock(self.io);
            if (self.unexpected_set) return;
            self.unexpected_set = true;
            const n = @min(label.len, self.unexpected_buf.len);
            @memcpy(self.unexpected_buf[0..n], label[0..n]);
            self.unexpected_len = n;
        }

        fn firstLine(raw: []const u8, empty_label: []const u8) []const u8 {
            if (raw.len == 0) return empty_label;
            const end = std.mem.indexOfAny(u8, raw, "\r\n") orelse raw.len;
            return raw[0..end];
        }
    };
    var shared: Shared = .{ .io = io, .clients = &clients };

    const Worker = struct {
        fn run(s: *Shared, idx: usize) void {
            const client = s.clients[idx];
            // Park on the condition variable without burning CPU while the other threads start.
            s.gate_mu.lockUncancelable(s.io);
            s.ready += 1;
            if (s.ready == N) s.gate_cond.broadcast(s.io);
            while (!s.go) {
                s.gate_cond.waitUncancelable(s.io, &s.gate_mu);
            }
            s.gate_mu.unlock(s.io);

            const wire =
                "POST /v1/completions HTTP/1.1\r\n" ++
                "Host: 127.0.0.1\r\n" ++
                "Content-Type: application/json\r\n" ++
                "Connection: close\r\n" ++
                "Content-Length: 36\r\n\r\n" ++
                "{\"model\":\"conn-model\",\"prompt\":\"hi\"}";
            client.sendAll(wire) catch {
                _ = s.send_errors.fetchAdd(1, .acq_rel);
                return;
            };
            const sent_ms = testNowMs();
            const outcome = client.readAllDetailed(ANSWER_LIMIT_MS) catch {
                _ = s.read_errors.fetchAdd(1, .acq_rel);
                return;
            };
            const raw = switch (outcome) {
                .eof => |buf| buf,
                .timed_out => |buf| {
                    defer conn_gpa.free(buf);
                    _ = s.slowest_ms.fetchMax(testNowMs() - sent_ms, .acq_rel);
                    _ = s.read_timeouts.fetchAdd(1, .acq_rel);
                    s.recordUnexpected(Shared.firstLine(buf, "<timed out, 0 bytes>"));
                    return;
                },
            };
            defer conn_gpa.free(raw);
            _ = s.slowest_ms.fetchMax(testNowMs() - sent_ms, .acq_rel);
            if (std.mem.startsWith(u8, raw, "HTTP/1.1 200")) {
                _ = s.ok_count.fetchAdd(1, .acq_rel);
            } else if (std.mem.startsWith(u8, raw, "HTTP/1.1 503")) {
                _ = s.status_503.fetchAdd(1, .acq_rel);
            } else {
                _ = s.other_status.fetchAdd(1, .acq_rel);
                s.recordUnexpected(Shared.firstLine(raw, "<empty EOF>"));
            }
        }
    };

    var threads: [N]std.Thread = undefined;
    var spawned: usize = 0;
    errdefer {
        shared.gate_mu.lockUncancelable(io);
        shared.go = true;
        shared.gate_cond.broadcast(io);
        shared.gate_mu.unlock(io);
        for (threads[0..spawned]) |t| t.join();
    }
    for (0..N) |i| {
        threads[i] = try std.Thread.spawn(.{}, Worker.run, .{ &shared, i });
        spawned += 1;
    }
    // Wait until all 256 worker threads are parked at the starting line, then release them together.
    shared.gate_mu.lockUncancelable(io);
    while (shared.ready < N) {
        shared.gate_cond.waitUncancelable(io, &shared.gate_mu);
    }
    shared.go = true;
    shared.gate_cond.broadcast(io);
    shared.gate_mu.unlock(io);

    // What was done at the end of each 10 s, for a failure: it shows how far the requests came (#2458). A count that
    // stands still is not enough to say that a wake-up was lost, threads that hold each other up look the same.
    const Progress = struct { submitted: u32 = 0, finished: u32 = 0, answered: usize = 0 };
    var progress: [ANSWER_LIMIT_MS / 10_000 + 1]Progress = @splat(.{});
    var progress_len: usize = 0;
    const burst_start_ms = testNowMs();
    while (true) : (testSleepMs(50)) {
        const answered = shared.ok_count.load(.acquire) + shared.status_503.load(.acquire) + shared.other_status.load(.acquire) +
            shared.send_errors.load(.acquire) + shared.read_errors.load(.acquire) + shared.read_timeouts.load(.acquire);
        const slot: usize = @intCast(@divFloor(testNowMs() - burst_start_ms, 10_000));
        if (slot < progress.len) {
            progress[slot] = .{
                .submitted = server.fake.submit_count.load(.acquire),
                .finished = server.fake.finished_count.load(.acquire),
                .answered = answered,
            };
            progress_len = slot + 1;
        }
        if (answered == N) break;
    }

    for (threads[0..spawned]) |t| t.join();
    spawned = 0;
    for (clients[0..opened]) |c| c.close();
    opened = 0;

    errdefer for (progress[0..progress_len], 1..) |p, i| {
        std.debug.print("  after {d} s: {d} sent to the engine, {d} finished in the engine, {d} clients done\n", .{ i * 10, p.submitted, p.finished, p.answered });
    };
    errdefer std.debug.print(
        "256-client burst: ok={d} 503={d} other={d} send_err={d} read_err={d} timeouts={d} submits={d} slowest={d} ms first_unexpected=\"{s}\"\n",
        .{
            shared.ok_count.load(.acquire),
            shared.status_503.load(.acquire),
            shared.other_status.load(.acquire),
            shared.send_errors.load(.acquire),
            shared.read_errors.load(.acquire),
            shared.read_timeouts.load(.acquire),
            server.fake.submit_count.load(.acquire),
            shared.slowest_ms.load(.acquire),
            shared.unexpected_buf[0..shared.unexpected_len],
        },
    );
    try std.testing.expectEqual(@as(usize, 0), shared.send_errors.load(.acquire));
    try std.testing.expectEqual(@as(usize, 0), shared.read_errors.load(.acquire));
    try std.testing.expectEqual(@as(usize, 0), shared.read_timeouts.load(.acquire));
    try std.testing.expectEqual(@as(usize, 0), shared.status_503.load(.acquire));
    try std.testing.expectEqual(@as(usize, 0), shared.other_status.load(.acquire));
    try std.testing.expectEqual(N, shared.ok_count.load(.acquire));
    try std.testing.expectEqual(@as(u32, N), server.fake.submit_count.load(.acquire));
    _ = gpa;
}

test "conc-ux: CLI allows --max-concurrent 0 and refuses --context 0 and --memory-budget-mb 0" {
    const serve_auto = try qs.cli.parseArgs(&.{ "--max-concurrent", "0" });
    try std.testing.expect(serve_auto.max_concurrent_set);
    try std.testing.expectEqual(@as(u32, 0), serve_auto.max_concurrent);

    const bench_auto = try qs.cli.parseCommand(&.{ "bench", "--max-concurrent", "0" });
    try std.testing.expect(bench_auto.bench.serve.max_concurrent_set);
    try std.testing.expectEqual(@as(u32, 0), bench_auto.bench.serve.max_concurrent);

    const show_auto = try qs.cli.parseRecipeShowArgs(&.{ "--max-concurrent", "0" });
    try std.testing.expectEqual(@as(?u32, 0), show_auto.max_concurrent);

    try std.testing.expectError(error.ZeroContext, qs.cli.parseArgs(&.{ "--context", "0" }));
    try std.testing.expectError(error.ZeroMemoryBudget, qs.cli.parseArgs(&.{ "--memory-budget-mb", "0" }));
    try std.testing.expectError(error.ZeroContext, qs.cli.parseCommand(&.{ "bench", "--context", "0" }));
    try std.testing.expectError(error.ZeroMemoryBudget, qs.cli.parseCommand(&.{ "bench", "--memory-budget-mb", "0" }));
    try std.testing.expectError(error.ZeroContext, qs.cli.parseRecipeShowArgs(&.{ "--context", "0" }));
    try std.testing.expectError(error.ZeroMemoryBudget, qs.cli.parseRecipeShowArgs(&.{ "--memory-budget-mb", "0" }));
    try std.testing.expect(std.mem.indexOf(u8, qs.cli.formatParseError(error.ZeroContext), "--context") != null);
    try std.testing.expect(std.mem.indexOf(u8, qs.cli.formatParseError(error.ZeroMemoryBudget), "--memory-budget-mb") != null);
}

test "conc-ux: formatStartupReport notes max_concurrent=0 (auto) running 1 without substring hiding" {
    const gpa = std.testing.allocator;
    // Neutral note emitted whenever auto was requested and engine runs 1, even if engine_says contains "auto".
    {
        var aw: std.Io.Writer.Allocating = .init(gpa);
        defer aw.deinit();
        try qs.diag.formatStartupReport(&aw.writer, .{
            .engine = "ext",
            .abi_version = 2,
            .name = "ext",
            .version = "1.0",
            .model_dir = "/m",
            .context_window = 4096,
            .max_concurrent = 1,
            .max_concurrent_auto_requested = true,
            .caps = .{},
            .load_s = 0.1,
            .footprint_bytes = null,
            .engine_says = "autoregressive model loaded",
        });
        try std.testing.expect(std.mem.indexOf(u8, aw.written(), "qsrv: start note=max_concurrent=0 (auto): the engine runs 1\n") != null);
    }
    // Not emitted when engine runs > 1 or when auto was not requested.
    {
        var aw: std.Io.Writer.Allocating = .init(gpa);
        defer aw.deinit();
        try qs.diag.formatStartupReport(&aw.writer, .{
            .engine = "ext",
            .abi_version = 2,
            .name = "ext",
            .version = "1.0",
            .model_dir = "/m",
            .context_window = 4096,
            .max_concurrent = 4,
            .max_concurrent_auto_requested = true,
            .caps = .{},
            .load_s = 0.1,
            .footprint_bytes = null,
            .engine_says = "loaded 4 slots",
        });
        try std.testing.expect(std.mem.indexOf(u8, aw.written(), "qsrv: start note=") == null);
    }
    {
        var aw: std.Io.Writer.Allocating = .init(gpa);
        defer aw.deinit();
        try qs.diag.formatStartupReport(&aw.writer, .{
            .engine = "ext",
            .abi_version = 2,
            .name = "ext",
            .version = "1.0",
            .model_dir = "/m",
            .context_window = 4096,
            .max_concurrent = 1,
            .max_concurrent_auto_requested = false,
            .caps = .{},
            .load_s = 0.1,
            .footprint_bytes = null,
            .engine_says = "loaded 1 slot",
        });
        try std.testing.expect(std.mem.indexOf(u8, aw.written(), "qsrv: start note=") == null);
    }
}

test "conc-ux: 429 engine_busy sends Retry-After: 1 and logs rate-limited refusal on completions and chat" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;

    var fake: FakeEngineState = .{ .gpa = gpa, .io = io, .initial_mode = .busy };
    fake.status_running_override.store(2, .release);
    fake.status_waiting_override.store(5, .release);
    g_fake_state = &fake;
    defer g_fake_state = null;

    var host = try qs.EngineHost.open(gpa, &fake_engine_table, .{
        .model_dir = "m",
        .served_model_name = "busy-model",
    }, 1700000000, null);
    defer host.close();
    var tok = makeMockTokenizer();
    defer tok.deinit();
    var chat_tpl = makeMockChatTemplate(&fake);

    const ManualClock = struct {
        ns: std.atomic.Value(i64) = .init(1_000_000_000),
        fn now(ctx: ?*anyopaque, _: std.Io) i128 {
            const self: *@This() = @ptrCast(@alignCast(ctx.?));
            return self.ns.load(.acquire);
        }
    };
    var clk: ManualClock = .{};

    const LogCapture = struct {
        gpa: Allocator,
        buf: std.ArrayList(u8) = .empty,
        fn write(ctx: ?*anyopaque, bytes: []const u8) void {
            const self: *@This() = @ptrCast(@alignCast(ctx.?));
            self.buf.appendSlice(self.gpa, bytes) catch {};
        }
    };
    var log_cap: LogCapture = .{ .gpa = gpa };
    defer log_cap.buf.deinit(gpa);
    var sink: qs.diag.LogSink = .{
        .write_ctx = @ptrCast(&log_cap),
        .write_fn = LogCapture.write,
    };

    var srv = try qs.HttpServer.bind(gpa, io, &host, &tok, .{
        .host = "127.0.0.1",
        .port = 0,
        .chat_template = .{ .available = &chat_tpl },
        .diag_clock = .{ .ctx = @ptrCast(&clk), .now_ns_fn = ManualClock.now },
        .diag_sink = &sink,
    });
    const port = srv.boundPort();
    const srv_thread = try std.Thread.spawn(.{}, qs.HttpServer.serve, .{&srv});
    defer {
        srv.stop();
        srv_thread.join();
        srv.deinit();
    }

    // 1. /v1/completions -> 429 with Retry-After: 1 and first refusal log line.
    {
        var r = try sendRawHttp(gpa, io, port, "POST", "/v1/completions", "{\"model\":\"busy-model\",\"prompt\":\"hi\"}", null);
        defer r.deinit(gpa);
        try std.testing.expectEqual(@as(u16, 429), r.status);
        try std.testing.expect(containsIgnoreCase(r.headers, "retry-after: 1"));
    }
    // 2. /v1/chat/completions at same timestamp -> 429 with Retry-After: 1, log suppressed.
    {
        var r = try sendRawHttp(gpa, io, port, "POST", "/v1/chat/completions", "{\"model\":\"busy-model\",\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}", null);
        defer r.deinit(gpa);
        try std.testing.expectEqual(@as(u16, 429), r.status);
        try std.testing.expect(containsIgnoreCase(r.headers, "retry-after: 1"));
    }
    // Snapshot: exactly one refused line so far, and host.status() was called only once (not on suppressed refusal).
    {
        sink.mu.lockUncancelable(io);
        defer sink.mu.unlock(io);
        try std.testing.expect(std.mem.indexOf(u8, log_cap.buf.items, "qsrv: refused status=429 code=engine_busy running=2 waiting=5\n") != null);
        try std.testing.expectEqual(@as(usize, 1), std.mem.count(u8, log_cap.buf.items, "qsrv: refused "));
    }
    try std.testing.expectEqual(@as(u32, 1), fake.status_calls.load(.acquire));
    // 3. Advance clock by 11 s -> next 429 logs again with suppressed=1.
    clk.ns.store(12_000_000_000, .release);
    {
        var r = try sendRawHttp(gpa, io, port, "POST", "/v1/completions", "{\"model\":\"busy-model\",\"prompt\":\"hi\"}", null);
        defer r.deinit(gpa);
        try std.testing.expectEqual(@as(u16, 429), r.status);
        try std.testing.expect(containsIgnoreCase(r.headers, "retry-after: 1"));
    }
    {
        sink.mu.lockUncancelable(io);
        defer sink.mu.unlock(io);
        try std.testing.expectEqual(@as(usize, 2), std.mem.count(u8, log_cap.buf.items, "qsrv: refused "));
        try std.testing.expect(std.mem.indexOf(u8, log_cap.buf.items, "qsrv: refused status=429 code=engine_busy running=2 waiting=5 suppressed=1\n") != null);
    }
    try std.testing.expectEqual(@as(u32, 2), fake.status_calls.load(.acquire));
}

test "conc-ux: 503 overload emits rate-limited refusal log and qsrv: req includes running= and waiting=" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;

    var fake: FakeEngineState = .{ .gpa = gpa, .io = io, .initial_mode = .normal };
    fake.status_running_override.store(3, .release);
    fake.status_waiting_override.store(4, .release);
    g_fake_state = &fake;
    defer g_fake_state = null;

    var host = try qs.EngineHost.open(gpa, &fake_engine_table, .{
        .model_dir = "m",
        .served_model_name = "conc-model",
    }, 1700000000, null);
    defer host.close();
    var tok = makeMockTokenizer();
    defer tok.deinit();

    const ManualClock = struct {
        ns: std.atomic.Value(i64) = .init(2_000_000_000),
        fn now(ctx: ?*anyopaque, _: std.Io) i128 {
            const self: *@This() = @ptrCast(@alignCast(ctx.?));
            return self.ns.load(.acquire);
        }
    };
    var clk: ManualClock = .{};

    const LogCapture = struct {
        gpa: Allocator,
        buf: std.ArrayList(u8) = .empty,
        fn write(ctx: ?*anyopaque, bytes: []const u8) void {
            const self: *@This() = @ptrCast(@alignCast(ctx.?));
            self.buf.appendSlice(self.gpa, bytes) catch {};
        }
    };
    var log_cap: LogCapture = .{ .gpa = gpa };
    defer log_cap.buf.deinit(gpa);
    var sink: qs.diag.LogSink = .{
        .write_ctx = @ptrCast(&log_cap),
        .write_fn = LogCapture.write,
    };

    var srv = try qs.HttpServer.bind(gpa, io, &host, &tok, .{
        .host = "127.0.0.1",
        .port = 0,
        .max_connections = 1,
        .diag_clock = .{ .ctx = @ptrCast(&clk), .now_ns_fn = ManualClock.now },
        .diag_sink = &sink,
    });
    const port = srv.boundPort();
    const srv_thread = try std.Thread.spawn(.{}, qs.HttpServer.serve, .{&srv});
    defer {
        srv.stop();
        srv_thread.join();
        srv.deinit();
    }

    // 1. Normal completion logs `running=3 waiting=4` on `qsrv: req`.
    {
        var r = try sendRawHttp(gpa, io, port, "POST", "/v1/completions", "{\"model\":\"conc-model\",\"prompt\":\"hi\"}", null);
        defer r.deinit(gpa);
        try std.testing.expectEqual(@as(u16, 200), r.status);
    }
    {
        var attempts: usize = 0;
        while (attempts < 200) : (attempts += 1) {
            sink.mu.lockUncancelable(io);
            const has = std.mem.indexOf(u8, log_cap.buf.items, "qsrv: req ") != null;
            sink.mu.unlock(io);
            if (has) break;
            io.sleep(std.Io.Duration.fromMilliseconds(5), .awake) catch {};
        }
        sink.mu.lockUncancelable(io);
        defer sink.mu.unlock(io);
        try std.testing.expect(std.mem.indexOf(u8, log_cap.buf.items, "running=3 waiting=4") != null);
    }

    // 2. Hold the sole connection slot open with keep-alive `/health`, then trigger 503 burst.
    const addr = std.Io.net.IpAddress{ .ip4 = .loopback(port) };
    const ka_stream = try addr.connect(io, .{ .mode = .stream });
    defer ka_stream.close(io);
    var wbuf: [256]u8 = undefined;
    var sw = ka_stream.writer(io, &wbuf);
    try sw.interface.print("GET /health HTTP/1.1\r\nHost: 127.0.0.1:{d}\r\nConnection: keep-alive\r\n\r\n", .{port});
    try sw.interface.flush();
    var rbuf: [512]u8 = undefined;
    var sr = ka_stream.reader(io, &rbuf);
    const got = try sr.interface.peekGreedy(12);
    try std.testing.expect(std.mem.indexOf(u8, got, "200 OK") != null);

    // First 503 logs immediately; second at same clock time is suppressed without calling host.status().
    const status_before_503 = fake.status_calls.load(.acquire);
    {
        var r1 = try sendRawHttp(gpa, io, port, "GET", "/health", null, null);
        defer r1.deinit(gpa);
        try std.testing.expectEqual(@as(u16, 503), r1.status);
        var r2 = try sendRawHttp(gpa, io, port, "GET", "/health", null, null);
        defer r2.deinit(gpa);
        try std.testing.expectEqual(@as(u16, 503), r2.status);
    }
    {
        sink.mu.lockUncancelable(io);
        defer sink.mu.unlock(io);
        try std.testing.expectEqual(@as(usize, 1), std.mem.count(u8, log_cap.buf.items, "qsrv: refused "));
        try std.testing.expect(std.mem.indexOf(u8, log_cap.buf.items, "qsrv: refused status=503 code=server_busy running=3 waiting=4\n") != null);
    }
    try std.testing.expectEqual(status_before_503 + 1, fake.status_calls.load(.acquire));

    // Advance clock by 11 s -> next 503 logs with suppressed=1.
    clk.ns.store(13_000_000_000, .release);
    {
        var r3 = try sendRawHttp(gpa, io, port, "GET", "/health", null, null);
        defer r3.deinit(gpa);
        try std.testing.expectEqual(@as(u16, 503), r3.status);
    }
    {
        sink.mu.lockUncancelable(io);
        defer sink.mu.unlock(io);
        try std.testing.expectEqual(@as(usize, 2), std.mem.count(u8, log_cap.buf.items, "qsrv: refused "));
        try std.testing.expect(std.mem.indexOf(u8, log_cap.buf.items, "qsrv: refused status=503 code=server_busy running=3 waiting=4 suppressed=1\n") != null);
    }
    try std.testing.expectEqual(status_before_503 + 2, fake.status_calls.load(.acquire));
}

test "conc-ux: server_shutting_down refusal logs (ActiveGeneration + HttpServer) and writeRefusal clock rollback" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;

    const LogCapture = struct {
        gpa: Allocator,
        buf: std.ArrayList(u8) = .empty,
        fn write(ctx: ?*anyopaque, bytes: []const u8) void {
            const self: *@This() = @ptrCast(@alignCast(ctx.?));
            self.buf.appendSlice(self.gpa, bytes) catch {};
        }
    };

    // 1. writeRefusal: suppressed call does not invoke host.status(); clock rollback (now_ns < last) logs again.
    {
        const StubHost = struct {
            calls: u32 = 0,
            pub fn status(self: *@This()) qe.Status {
                self.calls += 1;
                return .{ .running = 1, .waiting = 2 };
            }
        };
        var stub: StubHost = .{};
        var log_cap: LogCapture = .{ .gpa = gpa };
        defer log_cap.buf.deinit(gpa);
        var sink: qs.diag.LogSink = .{
            .write_ctx = @ptrCast(&log_cap),
            .write_fn = LogCapture.write,
        };

        sink.writeRefusal(io, 10_000_000_000, 429, "engine_busy", &stub);
        try std.testing.expectEqual(@as(u32, 1), stub.calls);

        // Within interval -> suppressed, status() not called.
        sink.writeRefusal(io, 15_000_000_000, 429, "engine_busy", &stub);
        try std.testing.expectEqual(@as(u32, 1), stub.calls);

        // Clock moves backwards (now_ns < last) -> emits immediately with suppressed=1.
        sink.writeRefusal(io, 5_000_000_000, 429, "engine_busy", &stub);
        try std.testing.expectEqual(@as(u32, 2), stub.calls);
        try std.testing.expectEqual(@as(usize, 2), std.mem.count(u8, log_cap.buf.items, "qsrv: refused "));
        try std.testing.expect(std.mem.indexOf(u8, log_cap.buf.items, "qsrv: refused status=429 code=engine_busy running=1 waiting=2 suppressed=1\n") != null);
    }

    // 2. ActiveGeneration.start logs server_shutting_down when InflightTracker rejects with ServerShuttingDown.
    {
        var fake: FakeEngineState = .{ .gpa = gpa, .io = io, .initial_mode = .normal };
        fake.status_running_override.store(1, .release);
        fake.status_waiting_override.store(3, .release);
        g_fake_state = &fake;
        defer g_fake_state = null;

        var host = try qs.EngineHost.open(gpa, &fake_engine_table, .{ .model_dir = "m" }, 1700000000, null);
        defer host.close();

        var log_cap: LogCapture = .{ .gpa = gpa };
        defer log_cap.buf.deinit(gpa);
        var sink: qs.diag.LogSink = .{
            .write_ctx = @ptrCast(&log_cap),
            .write_fn = LogCapture.write,
        };

        const ShuttingDownTracker = struct {
            var dummy: u8 = 0;
            fn reg(_: *anyopaque, _: u64) qs.openai.InflightTracker.RegisterError!void {
                return error.ServerShuttingDown;
            }
            fn noop(_: *anyopaque, _: u64) void {}
        };
        const tracker: qs.openai.InflightTracker = .{
            .ctx = @ptrCast(&ShuttingDownTracker.dummy),
            .register_fn = ShuttingDownTracker.reg,
            .confirm_submitted_fn = ShuttingDownTracker.noop,
            .unregister_fn = ShuttingDownTracker.noop,
        };
        const prompt = [_]u32{ 1, 2 };
        const res = qs.openai.ActiveGeneration.start(io, gpa, gpa, &host, tracker, &prompt, 4, .{}, 0, .{ .sink = &sink });
        switch (res) {
            .ok => return error.TestUnexpectedResult,
            .err => |e| {
                try std.testing.expectEqual(std.http.Status.service_unavailable, e.status);
                try std.testing.expectEqualStrings("server_shutting_down", e.code orelse "");
            },
        }
        try std.testing.expect(std.mem.indexOf(u8, log_cap.buf.items, "qsrv: refused status=503 code=server_shutting_down running=1 waiting=3\n") != null);
    }

    // 3. HttpServer.handleRequest logs server_shutting_down on non-/health requests arriving during drain.
    {
        var fake: FakeEngineState = .{ .gpa = gpa, .io = io, .initial_mode = .normal };
        fake.status_running_override.store(2, .release);
        fake.status_waiting_override.store(1, .release);
        g_fake_state = &fake;
        defer g_fake_state = null;

        var host = try qs.EngineHost.open(gpa, &fake_engine_table, .{
            .model_dir = "m",
            .served_model_name = "drain-model",
        }, 1700000000, null);
        defer host.close();
        var tok = makeMockTokenizer();
        defer tok.deinit();

        var log_cap: LogCapture = .{ .gpa = gpa };
        defer log_cap.buf.deinit(gpa);
        var sink: qs.diag.LogSink = .{
            .write_ctx = @ptrCast(&log_cap),
            .write_fn = LogCapture.write,
        };

        var srv = try qs.HttpServer.bind(gpa, io, &host, &tok, .{
            .host = "127.0.0.1",
            .port = 0,
            .diag_sink = &sink,
        });
        const port = srv.boundPort();
        const srv_thread = try std.Thread.spawn(.{}, qs.HttpServer.serve, .{&srv});
        defer {
            srv.shutting_down.store(false, .release);
            srv.stop();
            srv_thread.join();
            srv.deinit();
        }

        // Open a keep-alive connection and complete /health so the worker parks in receiveHead().
        const addr = std.Io.net.IpAddress{ .ip4 = .loopback(port) };
        const ka = try addr.connect(io, .{ .mode = .stream });
        defer ka.close(io);
        var wbuf: [256]u8 = undefined;
        var sw = ka.writer(io, &wbuf);
        try sw.interface.print("GET /health HTTP/1.1\r\nHost: 127.0.0.1:{d}\r\nConnection: keep-alive\r\n\r\n", .{port});
        try sw.interface.flush();

        var tmp: [256]u8 = undefined;
        var got_health: std.ArrayList(u8) = .empty;
        defer got_health.deinit(gpa);
        while (std.mem.indexOf(u8, got_health.items, "{\"status\":\"ok\"}\n") == null) {
            const rc = std.c.read(ka.socket.handle, &tmp, tmp.len);
            if (rc < 0 and std.posix.errno(rc) == .INTR) continue;
            if (rc <= 0) return error.TestUnexpectedResult;
            try got_health.appendSlice(gpa, tmp[0..@intCast(rc)]);
        }

        // Wait until the worker loops past the `shutting_down` check and parks in `receiveHead()` (`reading == true`).
        {
            var waited: usize = 0;
            while (waited < 500) : (waited += 1) {
                srv.mu.lockUncancelable(io);
                const parked = srv.live_sockets.items.len == 1 and srv.live_sockets.items[0].reading;
                srv.mu.unlock(io);
                if (parked) break;
                io.sleep(std.Io.Duration.fromMilliseconds(2), .awake) catch {};
            }
        }

        // Enter shutting_down while the worker is already parked in receiveHead(), then send /v1/models.
        srv.shutting_down.store(true, .release);
        try sw.interface.print("GET /v1/models HTTP/1.1\r\nHost: 127.0.0.1:{d}\r\nConnection: close\r\n\r\n", .{port});
        try sw.interface.flush();

        var got_503: std.ArrayList(u8) = .empty;
        defer got_503.deinit(gpa);
        while (true) {
            const rc = std.c.read(ka.socket.handle, &tmp, tmp.len);
            if (rc < 0 and std.posix.errno(rc) == .INTR) continue;
            if (rc <= 0) break;
            try got_503.appendSlice(gpa, tmp[0..@intCast(rc)]);
        }
        try std.testing.expect(std.mem.startsWith(u8, got_503.items, "HTTP/1.1 503"));
        try std.testing.expect(std.mem.indexOf(u8, got_503.items, "\"code\":\"server_shutting_down\"") != null);
        {
            sink.mu.lockUncancelable(io);
            defer sink.mu.unlock(io);
            try std.testing.expect(std.mem.indexOf(u8, log_cap.buf.items, "qsrv: refused status=503 code=server_shutting_down running=2 waiting=1\n") != null);
        }
    }
}

var http_prompt_lp_model_registered: std.atomic.Value(bool) = .init(false);

const HttpPromptLpMockModel = struct {
    const vocab_size: usize = HttpDumpMockModel.vocab_size;
    const chunk_size: u32 = 4;

    slot_tokens: [128]u32 = @splat(0),
    slot_len: u32 = 0,

    fn probe(model_dir: qe.Str, _: qe.Str, out_v: *qe.Verdict) callconv(.c) bool {
        if (std.mem.eql(u8, qe.items(u8, model_dir), "http-prompt-lp://model")) {
            out_v.* = qe.Verdict.ok;
            return true;
        }
        return false;
    }

    fn loadBytes(_: *const qe.Open, out_bytes: *u64) callconv(.c) qe.Verdict {
        out_bytes.* = 1024;
        return qe.Verdict.ok;
    }

    fn open(_: *const qe.Open, out_info: *qe.QsModelInfo, out_v: *qe.Verdict) callconv(.c) ?*anyopaque {
        const m = std.heap.smp_allocator.create(HttpPromptLpMockModel) catch {
            out_v.* = qe.Verdict.refuse(.failed, "oom");
            return null;
        };
        m.* = .{};
        out_info.* = .{
            .vocab_size = vocab_size,
            .context_window = 64,
            .max_concurrent = 2,
            .prefill_chunk_size = chunk_size,
            .supports_prompt_logprobs = 1,
        };
        const eos = [_]u32{vocab_size - 1};
        out_info.setEos(&eos);
        out_v.* = qe.Verdict.ok;
        return @ptrCast(m);
    }

    fn close(h: *anyopaque) callconv(.c) void {
        const m: *HttpPromptLpMockModel = @ptrCast(@alignCast(h));
        std.heap.smp_allocator.destroy(m);
    }

    fn allocSlot(h: *anyopaque, _: u64, _: qe.Span(u32), _: *const qe.CacheHint, out_slot: *u64, out_cached: *u32) callconv(.c) qe.Verdict {
        const m: *HttpPromptLpMockModel = @ptrCast(@alignCast(h));
        m.slot_len = 0;
        out_slot.* = 1;
        out_cached.* = 0;
        return qe.Verdict.ok;
    }

    fn freeSlot(_: *anyopaque, _: u64, _: u32, _: u64) callconv(.c) void {}

    fn rewindSlot(_: *anyopaque, _: u64, _: u32) callconv(.c) qe.Verdict {
        return qe.Verdict.ok;
    }

    fn prefill(
        h: *anyopaque,
        _: u64,
        tokens: qe.Span(u32),
        start_pos: u32,
        last: bool,
        out_logits: ?[*]f32,
        logits_cap: usize,
        out_written: *usize,
    ) callconv(.c) qe.Verdict {
        const m: *HttpPromptLpMockModel = @ptrCast(@alignCast(h));
        const toks = qe.items(u32, tokens);
        for (toks, 0..) |t, i| {
            m.slot_tokens[start_pos + i] = t;
        }
        m.slot_len = start_pos + @as(u32, @intCast(toks.len));
        if (out_logits) |ptr| {
            const want_all = toks.len * vocab_size;
            if (logits_cap >= want_all) {
                for (0..toks.len) |i| {
                    const prefix_end = start_pos + i + 1;
                    HttpDumpMockModel.fillRow(m.slot_tokens[0..prefix_end], ptr[i * vocab_size .. (i + 1) * vocab_size]);
                }
                out_written.* = want_all;
                return qe.Verdict.ok;
            }
            if (last and logits_cap >= vocab_size) {
                HttpDumpMockModel.fillRow(m.slot_tokens[0..m.slot_len], ptr[0..vocab_size]);
                out_written.* = vocab_size;
                return qe.Verdict.ok;
            }
        }
        out_written.* = 0;
        return qe.Verdict.ok;
    }

    fn decodeStep(
        h: *anyopaque,
        _: qe.Span(u64),
        tokens: qe.Span(u32),
        out_logits: [*]f32,
        logits_cap: usize,
        out_written: *usize,
    ) callconv(.c) qe.Verdict {
        const m: *HttpPromptLpMockModel = @ptrCast(@alignCast(h));
        const toks = qe.items(u32, tokens);
        if (logits_cap < toks.len * vocab_size) return qe.Verdict.refuse(.failed, "small");
        m.slot_tokens[m.slot_len] = toks[0];
        m.slot_len += 1;
        HttpDumpMockModel.fillRow(m.slot_tokens[0..m.slot_len], out_logits[0..vocab_size]);
        out_written.* = vocab_size;
        return qe.Verdict.ok;
    }

    fn memoryStats(_: *anyopaque, out: *qe.Memory) callconv(.c) void {
        out.* = .{};
    }

    fn vtable() qe.QsModelVtable {
        return .{
            .name = qe.QsModelVtable.encodeName("http-prompt-lp"),
            .model_version = qe.QsModelVtable.encodeVersion("1.0.0"),
            .probe = probe,
            .load_bytes = loadBytes,
            .open = open,
            .close = close,
            .alloc_slot = allocSlot,
            .free_slot = freeSlot,
            .rewind_slot = rewindSlot,
            .prefill = prefill,
            .decode_step = decodeStep,
            .memory_stats = memoryStats,
        };
    }
};

test "http: /v1/completions echo+logprobs returns real prompt token_logprobs and top_logprobs without --prompt-logits-dump" {
    if (!http_prompt_lp_model_registered.swap(true, .acq_rel)) {
        const vt = HttpPromptLpMockModel.vtable();
        try std.testing.expectEqual(qe.QS_ENGINE_OK, qe.qs_engine_register_model(&vt));
    }

    const gpa = std.testing.allocator;
    const io = std.testing.io;

    const SmallTok = struct {
        fn enc(_: ?*anyopaque, a: Allocator, text: []const u8, _: qs.EncodeOptions) qs.TokenizerError![]u32 {
            const out = try a.alloc(u32, text.len);
            for (text, out) |c, *id| id.* = c % 15;
            return out;
        }
        fn bytes(_: ?*anyopaque, id: u32) ?[]const u8 {
            const tbl = [_][]const u8{ "a", "b", "c", "d", "e", "f", "g", "h", "i", "j", "k", "l", "m", "n", "o", "<eos>" };
            return if (id < tbl.len) tbl[id] else "";
        }
    };
    var tok = qs.Tokenizer.initMock(.{
        .encode_fn = SmallTok.enc,
        .token_bytes_fn = SmallTok.bytes,
    });

    var quiet_sink = qs.diag.LogSink.discard();
    const prompt_ids = [_]u32{ 2, 5, 1, 9, 4, 7 };

    {
        var verdict: qe.Verdict = .{};
        var host = try qs.EngineHost.open(gpa, &qe.builtin_engine, .{
            .model_dir = "http-prompt-lp://model",
            .served_model_name = "prompt-lp-model",
            .max_concurrent = 2,
        }, 1700000000, &verdict);
        defer host.close();
        try std.testing.expect(host.info.caps.prompt_logprobs);
        try std.testing.expectEqual(@as(u32, 2), host.info.max_concurrent);

        var srv = try qs.HttpServer.bind(gpa, io, &host, &tok, .{
            .host = "127.0.0.1",
            .port = 0,
            .diag_sink = &quiet_sink,
            .prompt_logits_dump_enabled = false,
        });
        defer srv.deinit();
        const port = srv.bound_port;

        const th = try std.Thread.spawn(.{}, qs.HttpServer.serve, .{&srv});
        defer {
            srv.stop();
            th.join();
        }

        // 1. Non-streaming echo+logprobs: index 0 is null; indices 1..5 match exact prompt logprobs & top-2.
        {
            var r = try sendRawHttp(gpa, io, port, "POST", "/v1/completions",
                \\{"model":"prompt-lp-model","prompt":[2,5,1,9,4,7],"max_tokens":1,"temperature":0,"echo":true,"logprobs":2,"stream":false}
            , null);
            defer r.deinit(gpa);
            try std.testing.expectEqual(@as(u16, 200), r.status);

            const parsed = try std.json.parseFromSlice(std.json.Value, gpa, r.body, .{});
            defer parsed.deinit();
            const lps = parsed.value.object.get("choices").?.array.items[0].object.get("logprobs").?.object;
            const tok_lps = lps.get("token_logprobs").?.array.items;
            const top_lps = lps.get("top_logprobs").?.array.items;
            try std.testing.expectEqual(@as(usize, prompt_ids.len + 1), tok_lps.len);
            try std.testing.expectEqual(@as(usize, prompt_ids.len + 1), top_lps.len);
            try std.testing.expect(tok_lps[0] == .null);
            try std.testing.expect(top_lps[0] == .null);

            var row_buf: [HttpPromptLpMockModel.vocab_size]f32 = undefined;
            var top_buf: [2]qe.Bias = undefined;
            for (0..prompt_ids.len - 1) |pos| {
                HttpDumpMockModel.fillRow(prompt_ids[0 .. pos + 1], &row_buf);
                const want = qe.sampler.computeLogprob(&row_buf, prompt_ids[pos + 1], &top_buf);
                const got_lp: f64 = switch (tok_lps[pos + 1]) {
                    .float => |f| f,
                    .integer => |iv| @floatFromInt(iv),
                    else => return error.TestUnexpectedResult,
                };
                try std.testing.expectApproxEqAbs(@as(f64, want.logprob), got_lp, 1e-4);

                const top_obj = top_lps[pos + 1].object;
                try std.testing.expectEqual(@as(usize, 2), top_obj.count());
                for (0..2) |j| {
                    const key = SmallTok.bytes(null, want.top[j].token).?;
                    const tv = top_obj.get(key) orelse return error.TestUnexpectedResult;
                    const got_top: f64 = switch (tv) {
                        .float => |f| f,
                        .integer => |iv| @floatFromInt(iv),
                        else => return error.TestUnexpectedResult,
                    };
                    try std.testing.expectApproxEqAbs(@as(f64, want.top[j].bias), got_top, 1e-4);
                }
            }
            // Generated token at index 6 is also populated (non-null).
            try std.testing.expect(tok_lps[prompt_ids.len] != .null);
            try std.testing.expect(top_lps[prompt_ids.len] == .object);
        }

        // 2. Streaming echo+logprobs: echoed prompt SSE chunk carries real prompt logprobs (not all-null).
        {
            var r = try sendRawHttp(gpa, io, port, "POST", "/v1/completions",
                \\{"model":"prompt-lp-model","prompt":[2,5,1,9,4,7],"max_tokens":1,"temperature":0,"echo":true,"logprobs":2,"stream":true}
            , null);
            defer r.deinit(gpa);
            try std.testing.expectEqual(@as(u16, 200), r.status);
            try std.testing.expect(std.mem.indexOf(u8, r.body, "\"token_logprobs\":[null,-") != null);
            try std.testing.expect(std.mem.indexOf(u8, r.body, "\"top_logprobs\":[null,{") != null);
            try std.testing.expect(std.mem.indexOf(u8, r.body, "data: [DONE]") != null);
        }
    }

    // 3. RequestBridge fails closed if an engine emits more prompt_logprobs than prompt_len - 1.
    {
        var plp_buf: [2]qs.stream_bridge.LogprobSnapshot = undefined;
        var bridge = qs.stream_bridge.RequestBridge.initWithPromptLogprobs(io, null, &plp_buf);
        const s = bridge.sink();
        var ev: qe.Event = .{ .kind = .prefilled, .prompt_tokens = 3 };
        const three = [_]qe.Logprob{
            .{ .token = 1, .logprob = -0.1 },
            .{ .token = 2, .logprob = -0.2 },
            .{ .token = 3, .logprob = -0.3 },
        };
        ev.setLogprobs(&three);
        try std.testing.expectEqual(qe.Action.stop, s.event(s.ctx, 99, &ev));
        const fin: qe.Event = .{ .kind = .finished, .reason = .stop };
        _ = s.event(s.ctx, 99, &fin);
        const term = bridge.waitFinished();
        try std.testing.expectEqual(qe.Reason.failed, term.reason);
        try std.testing.expect(std.mem.indexOf(u8, term.verdict.whySlice(), "more prompt_logprobs than prompt tokens") != null);
    }

    // 4. Dump OFF + engine declares Caps.prompt_logprobs=true but emits 0 prompt logprobs -> HTTP 500.
    // 5. Dump ON + engine declares Caps.prompt_logprobs=true and emits 0 prompt logprobs (legacy dump-only engine)
    //    -> HTTP 200 with null prompt logprobs (backwards-compatible with kl-eval and dump-only engines).
    {
        var short_fake: FakeEngineState = .{
            .gpa = gpa,
            .io = io,
            .caps = .{ .logprobs = true, .prompt_logprobs = true },
        };
        g_fake_state = &short_fake;
        defer g_fake_state = null;

        var sv: qe.Verdict = .{};
        var shost = try qs.EngineHost.open(gpa, &fake_engine_table, .{
            .model_dir = "/models/short-plp",
            .served_model_name = "short-plp-model",
        }, 1700000000, &sv);
        defer shost.close();

        // 4: dump OFF -> 500
        {
            var ssrv = try qs.HttpServer.bind(gpa, io, &shost, &tok, .{
                .host = "127.0.0.1",
                .port = 0,
                .diag_sink = &quiet_sink,
                .prompt_logits_dump_enabled = false,
            });
            defer ssrv.deinit();
            const sth = try std.Thread.spawn(.{}, qs.HttpServer.serve, .{&ssrv});
            defer {
                ssrv.stop();
                sth.join();
            }
            var r_short = try sendRawHttp(gpa, io, ssrv.bound_port, "POST", "/v1/completions",
                \\{"model":"short-plp-model","prompt":[2,5,1],"max_tokens":1,"echo":true,"logprobs":1,"stream":false}
            , null);
            defer r_short.deinit(gpa);
            try std.testing.expectEqual(@as(u16, 500), r_short.status);
            try std.testing.expect(std.mem.indexOf(u8, r_short.body, "incomplete prompt logprobs") != null);
        }

        // 5: dump ON + 0 events -> 200 with null prompt entries
        {
            var dsrv = try qs.HttpServer.bind(gpa, io, &shost, &tok, .{
                .host = "127.0.0.1",
                .port = 0,
                .diag_sink = &quiet_sink,
                .prompt_logits_dump_enabled = true,
            });
            defer dsrv.deinit();
            const dth = try std.Thread.spawn(.{}, qs.HttpServer.serve, .{&dsrv});
            defer {
                dsrv.stop();
                dth.join();
            }
            var r_dump = try sendRawHttp(gpa, io, dsrv.bound_port, "POST", "/v1/completions",
                \\{"model":"short-plp-model","prompt":[2,5,1],"max_tokens":1,"echo":true,"logprobs":1,"stream":false}
            , null);
            defer r_dump.deinit(gpa);
            try std.testing.expectEqual(@as(u16, 200), r_dump.status);
            const parsed = try std.json.parseFromSlice(std.json.Value, gpa, r_dump.body, .{});
            defer parsed.deinit();
            const tok_lps = parsed.value.object.get("choices").?.array.items[0].object.get("logprobs").?.object.get("token_logprobs").?.array.items;
            try std.testing.expectEqual(@as(usize, 4), tok_lps.len);
            try std.testing.expect(tok_lps[0] == .null);
            try std.testing.expect(tok_lps[1] == .null);
            try std.testing.expect(tok_lps[2] == .null);
            try std.testing.expect(tok_lps[3] != .null);
        }
    }

    // 6. Partial prompt_logprobs delivery (1 of 2 expected) fails closed with HTTP 500
    //    BOTH with --prompt-logits-dump OFF and with --prompt-logits-dump ON.
    {
        const PartialPlpEngine = struct {
            var dummy: u8 = 0;
            fn probe(_: qe.Str, _: qe.Str, out: *qe.Verdict) callconv(.c) bool {
                out.* = qe.Verdict.ok;
                return true;
            }
            fn loadBytes(_: *const qe.Open, out_bytes: *u64) callconv(.c) qe.Verdict {
                out_bytes.* = 1024;
                return qe.Verdict.ok;
            }
            fn open(_: *const qe.Open, info: *qe.Info, out: *qe.Verdict) callconv(.c) ?*anyopaque {
                info.* = .{
                    .vocab_size = 16,
                    .caps = .{ .logprobs = true, .prompt_logprobs = true },
                    .context_window = 64,
                    .max_concurrent = 1,
                };
                info.setEos(&.{15});
                out.* = qe.Verdict.ok;
                return @ptrCast(&dummy);
            }
            fn close(_: *anyopaque) callconv(.c) void {}
            fn cancel(_: *anyopaque, _: u64) callconv(.c) void {}
            fn status(_: *anyopaque, out: *qe.Status) callconv(.c) void {
                out.* = .{};
            }
            fn memory(_: *anyopaque, out: *qe.Memory) callconv(.c) void {
                out.* = .{};
            }
            fn submit(_: *anyopaque, id: u64, req: *const qe.Request, sink: qe.Sink) callconv(.c) qe.Verdict {
                var pf: qe.Event = .{ .kind = .prefilled, .prompt_tokens = @intCast(req.prompt.len) };
                // Intentionally emit only 1 prompt logprob for a 3-token prompt (expected 2).
                const one = [_]qe.Logprob{.{ .token = 5, .logprob = -0.25 }};
                pf.setLogprobs(&one);
                _ = sink.event(sink.ctx, id, &pf);
                var tk: qe.Event = .{ .kind = .tokens };
                tk.setTokens(&.{4});
                const glp = [_]qe.Logprob{.{ .token = 4, .logprob = -0.1 }};
                tk.setLogprobs(&glp);
                _ = sink.event(sink.ctx, id, &tk);
                const fin: qe.Event = .{ .kind = .finished, .reason = .length, .prompt_tokens = @intCast(req.prompt.len) };
                _ = sink.event(sink.ctx, id, &fin);
                return qe.Verdict.ok;
            }
            const table: qe.Engine = .{
                .probe = probe,
                .load_bytes = loadBytes,
                .open = open,
                .close = close,
                .submit = submit,
                .cancel = cancel,
                .status = status,
                .memory = memory,
            };
        };

        var pv: qe.Verdict = .{};
        var phost = try qs.EngineHost.open(gpa, &PartialPlpEngine.table, .{
            .model_dir = "/models/partial-plp",
            .served_model_name = "partial-plp-model",
        }, 1700000000, &pv);
        defer phost.close();

        for ([_]bool{ false, true }) |dump_on| {
            var psrv = try qs.HttpServer.bind(gpa, io, &phost, &tok, .{
                .host = "127.0.0.1",
                .port = 0,
                .diag_sink = &quiet_sink,
                .prompt_logits_dump_enabled = dump_on,
            });
            defer psrv.deinit();
            const pth = try std.Thread.spawn(.{}, qs.HttpServer.serve, .{&psrv});
            defer {
                psrv.stop();
                pth.join();
            }
            var r_part = try sendRawHttp(gpa, io, psrv.bound_port, "POST", "/v1/completions",
                \\{"model":"partial-plp-model","prompt":[2,5,1],"max_tokens":1,"echo":true,"logprobs":1,"stream":false}
            , null);
            defer r_part.deinit(gpa);
            try std.testing.expectEqual(@as(u16, 500), r_part.status);
            try std.testing.expect(std.mem.indexOf(u8, r_part.body, "incomplete prompt logprobs") != null);
        }
    }
}

test "cli & diag: --request-memory-mb / --request-memory-total-mb validation and startup line" {
    const gpa = std.testing.allocator;

    const ok_args = try qs.cli.parseArgs(&.{ "--request-memory-mb", "64", "--request-memory-total-mb", "128" });
    try std.testing.expectEqual(@as(?u64, 64), ok_args.request_memory_mb);
    try std.testing.expectEqual(@as(?u64, 128), ok_args.request_memory_total_mb);

    try std.testing.expectError(error.InvalidValue, qs.cli.parseArgs(&.{ "--request-memory-mb", "0" }));
    try std.testing.expectError(error.InvalidValue, qs.cli.parseArgs(&.{ "--request-memory-total-mb", "0" }));
    try std.testing.expectError(error.InvalidValue, qs.cli.parseArgs(&.{ "--request-memory-mb", "256", "--request-memory-total-mb", "128" }));
    try std.testing.expectError(error.DuplicateFlag, qs.cli.parseArgs(&.{ "--request-memory-mb", "64", "--request-memory-mb", "64" }));
    try std.testing.expectError(error.DuplicateFlag, qs.cli.parseArgs(&.{ "--request-memory-total-mb", "128", "--request-memory-total-mb", "128" }));

    const def_lim = qs.request_memory.resolveLimits(null, null, qs.http_server.DEFAULT_MAX_BODY_BYTES);
    try std.testing.expectEqual(qs.request_memory.DEFAULT_PER_REQUEST_LIMIT_MB, def_lim.perRequestMb());
    try std.testing.expectEqual(qs.request_memory.DEFAULT_TOTAL_LIMIT_MB, def_lim.totalMb());
    try std.testing.expectEqual(qs.request_memory.DEFAULT_TOTAL_LIMIT_MB / 2, def_lim.bodyMb());

    const tot_only = qs.request_memory.resolveLimits(null, 64, qs.http_server.DEFAULT_MAX_BODY_BYTES);
    try std.testing.expectEqual(@as(u64, 64), tot_only.perRequestMb());
    try std.testing.expectEqual(@as(u64, 64), tot_only.totalMb());
    try std.testing.expectEqual(@as(u64, 32), tot_only.bodyMb());

    var aw: std.Io.Writer.Allocating = .init(gpa);
    defer aw.deinit();
    try qs.diag.formatStartupReport(&aw.writer, .{
        .engine = "builtin",
        .abi_version = 2,
        .name = "test",
        .version = "0.1.0",
        .model_dir = "./m",
        .context_window = 4096,
        .max_concurrent = 2,
        .max_connections = 1024,
        .request_memory_per_mb = def_lim.perRequestMb(),
        .request_memory_total_mb = def_lim.totalMb(),
        .request_memory_body_mb = def_lim.bodyMb(),
        .caps = .{},
        .load_s = 0.10,
        .footprint_bytes = 1024,
    });
    try std.testing.expect(std.mem.indexOf(u8, aw.written(), "qsrv: start request_memory=512MiB/req total=1024MiB body=512MiB\n") != null);
}

const GatedMemEngineState = struct {
    io: std.Io,
    mu: std.Io.Mutex = .init,
    cond: std.Io.Condition = .init,
    gate_enabled: bool = false,
    submitted: bool = false,
    release: bool = false,
    cancelled: bool = false,
    stop_worker: bool = false,
    pending_id: u64 = 0,
    pending_prompt_len: u32 = 0,
    pending_logprobs: u8 = 0,
    pending_sink: qe.Sink = undefined,

    fn open(_: *const qe.Open, out_info: *qe.Info, out_verdict: *qe.Verdict) callconv(.c) ?*anyopaque {
        const st = g_gated_mem_state orelse {
            out_verdict.* = qe.Verdict.refuse(.failed, "missing gated state");
            return null;
        };
        out_info.* = .{
            .caps = .{ .logprobs = true, .batches = true },
            .context_window = 4096,
            .vocab_size = 256,
            .max_concurrent = 4,
        };
        out_verdict.* = qe.Verdict.ok;
        return @ptrCast(st);
    }

    fn close(raw: *anyopaque) callconv(.c) void {
        const st: *GatedMemEngineState = @ptrCast(@alignCast(raw));
        st.mu.lockUncancelable(st.io);
        st.release = true;
        st.stop_worker = true;
        st.cond.broadcast(st.io);
        st.mu.unlock(st.io);
    }

    fn emitCompletion(st: *GatedMemEngineState, id: u64, prompt_len: u32, logprobs: u8, sink: qe.Sink) void {
        _ = st;
        const pf: qe.Event = .{ .kind = .prefilled, .prompt_tokens = prompt_len };
        if (sink.event(sink.ctx, id, &pf) == .go) {
            // Emit "okENDtail" as single-byte ASCII tokens so stop=["END"] cuts cleanly at "ok".
            const bytes = "okENDtail";
            var lp_buf: [2]qe.Logprob = .{
                .{ .token = 'o', .logprob = -0.1 },
                .{ .token = 'x', .logprob = -2.0 },
            };
            for (bytes) |b| {
                var ev: qe.Event = .{ .kind = .tokens };
                ev.setTokens(&.{b});
                if (logprobs > 0) {
                    lp_buf[0].token = b;
                    ev.setLogprobs(lp_buf[0..@min(@as(usize, logprobs), lp_buf.len)]);
                }
                if (sink.event(sink.ctx, id, &ev) != .go) break;
            }
        }
        const fin: qe.Event = .{ .kind = .finished, .reason = .stop, .prompt_tokens = prompt_len };
        _ = sink.event(sink.ctx, id, &fin);
    }

    fn workerMain(st: *GatedMemEngineState) void {
        st.mu.lockUncancelable(st.io);
        while (!st.submitted and !st.stop_worker) {
            st.cond.waitUncancelable(st.io, &st.mu);
        }
        if (st.stop_worker and !st.submitted) {
            st.mu.unlock(st.io);
            return;
        }
        while (!st.release and !st.cancelled and !st.stop_worker) {
            st.cond.waitUncancelable(st.io, &st.mu);
        }
        const id = st.pending_id;
        const plen = st.pending_prompt_len;
        const lps = st.pending_logprobs;
        const sink = st.pending_sink;
        st.mu.unlock(st.io);
        emitCompletion(st, id, plen, lps, sink);
    }

    fn submit(raw: *anyopaque, id: u64, req: *const qe.Request, sink: qe.Sink) callconv(.c) qe.Verdict {
        const st: *GatedMemEngineState = @ptrCast(@alignCast(raw));
        const plen: u32 = @intCast(req.prompt.len);
        st.mu.lockUncancelable(st.io);
        const gated = st.gate_enabled;
        if (gated) {
            st.pending_id = id;
            st.pending_prompt_len = plen;
            st.pending_logprobs = req.logprobs;
            st.pending_sink = sink;
            st.submitted = true;
            st.cancelled = false;
            st.cond.broadcast(st.io);
            st.mu.unlock(st.io);
            return qe.Verdict.ok;
        }
        st.mu.unlock(st.io);
        emitCompletion(st, id, plen, req.logprobs, sink);
        return qe.Verdict.ok;
    }

    fn cancel(raw: *anyopaque, _: u64) callconv(.c) void {
        const st: *GatedMemEngineState = @ptrCast(@alignCast(raw));
        st.mu.lockUncancelable(st.io);
        st.cancelled = true;
        st.cond.broadcast(st.io);
        st.mu.unlock(st.io);
    }

    fn probe(_: qe.Str, _: qe.Str, out: *qe.Verdict) callconv(.c) bool {
        out.* = qe.Verdict.ok;
        return true;
    }
    fn loadBytes(_: *const qe.Open, out: *u64) callconv(.c) qe.Verdict {
        out.* = 0;
        return qe.Verdict.ok;
    }
    fn status(_: *anyopaque, out: *qe.Status) callconv(.c) void {
        out.* = .{};
    }
    fn memory(_: *anyopaque, out: *qe.Memory) callconv(.c) void {
        out.* = .{};
    }
};

var g_gated_mem_state: ?*GatedMemEngineState = null;

const gated_mem_engine_table: qe.Engine = .{
    .probe = GatedMemEngineState.probe,
    .load_bytes = GatedMemEngineState.loadBytes,
    .open = GatedMemEngineState.open,
    .close = GatedMemEngineState.close,
    .submit = GatedMemEngineState.submit,
    .cancel = GatedMemEngineState.cancel,
    .step = null,
    .status = GatedMemEngineState.status,
    .memory = GatedMemEngineState.memory,
    .report_json = null,
    .trim = null,
    .media_rows = null,
    .embed = null,
    .decide = null,
    .tokenize = null,
    .token_bytes = null,
    .chat_template = null,
    .render = null,
    .context_for = null,
};

test "http: request memory limits (413, 429, chunked, header-only + trickling isolation, post-submit free, running untouched)" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    const LocalHttp = struct {
        fn post(a: Allocator, io_in: std.Io, p: u16, path: []const u8, body: []const u8) ![]u8 {
            const addr = std.Io.net.IpAddress{ .ip4 = .loopback(p) };
            const stream = try addr.connect(io_in, .{ .mode = .stream });
            defer stream.close(io_in);
            var wbuf: [1024]u8 = undefined;
            var sw = stream.writer(io_in, &wbuf);
            try sw.interface.print(
                "POST {s} HTTP/1.1\r\nHost: 127.0.0.1:{d}\r\nConnection: close\r\nContent-Type: application/json\r\nContent-Length: {d}\r\n\r\n",
                .{ path, p, body.len },
            );
            try sw.interface.writeAll(body);
            try sw.interface.flush();
            return readWithPollTimeout(a, stream.socket.handle, 5000);
        }
    };

    var st: GatedMemEngineState = .{ .io = io };
    g_gated_mem_state = &st;
    defer g_gated_mem_state = null;

    var host = try qs.EngineHost.open(gpa, &gated_mem_engine_table, .{
        .model_dir = "m",
        .served_model_name = "mem-test",
    }, 1700000000, null);
    defer host.close();

    var tok = makeMockTokenizer();
    defer tok.deinit();

    const MemLogCapture = struct {
        gpa: Allocator,
        buf: std.ArrayList(u8) = .empty,
        fn write(ctx: ?*anyopaque, line: []const u8) void {
            const self: *@This() = @ptrCast(@alignCast(ctx.?));
            self.buf.appendSlice(self.gpa, line) catch {};
        }
    };
    var log_cap: MemLogCapture = .{ .gpa = gpa };
    defer log_cap.buf.deinit(gpa);
    var sink: qs.diag.LogSink = .{
        .write_ctx = @ptrCast(&log_cap),
        .write_fn = MemLogCapture.write,
    };

    // Tight limits: 8 KiB per-request, 16 KiB total, 8 KiB body-read share.
    var srv = try qs.HttpServer.bind(gpa, io, &host, &tok, .{
        .host = "127.0.0.1",
        .port = 0,
        .max_connections = 32,
        .max_body_bytes = qs.http_server.DEFAULT_MAX_BODY_BYTES,
        .request_memory_per_bytes = 8192,
        .request_memory_total_bytes = 16384,
        .body_idle_timeout_ms = 5000,
        .finish_idle_timeout_ms = 50,
        .diag_sink = &sink,
    });
    const port = srv.boundPort();
    const srv_thread = try std.Thread.spawn(.{}, qs.HttpServer.serve, .{&srv});
    defer {
        srv.stop();
        srv_thread.join();
        srv.deinit();
    }

    // 1. One big request (> 8 KiB per-request limit, well under 4 MiB max_body_bytes) -> 413.
    {
        var big: std.ArrayList(u8) = .empty;
        defer big.deinit(gpa);
        try big.appendSlice(gpa, "{\"model\":\"mem-test\",\"prompt\":\"");
        try big.appendNTimes(gpa, 'a', 10_000);
        try big.appendSlice(gpa, "\"}");
        const resp = try LocalHttp.post(gpa, io, port, "/v1/completions", big.items);
        defer gpa.free(resp);
        try std.testing.expect(std.mem.startsWith(u8, resp, "HTTP/1.1 413"));
        try std.testing.expect(std.mem.indexOf(u8, resp, "request_memory_limit") != null);
        try std.testing.expectEqual(@as(usize, 0), srv.request_budget.currentTotalUsed());
    }

    // 2. Slow-growing chunked body hits per-request limit while growing -> 413.
    {
        const addr = std.Io.net.IpAddress{ .ip4 = .loopback(port) };
        const stream = try addr.connect(io, .{ .mode = .stream });
        defer stream.close(io);
        var wbuf: [1024]u8 = undefined;
        var sw = stream.writer(io, &wbuf);
        try sw.interface.print(
            "POST /v1/completions HTTP/1.1\r\nHost: 127.0.0.1:{d}\r\nConnection: close\r\nTransfer-Encoding: chunked\r\n\r\n",
            .{port},
        );
        try sw.interface.flush();
        const chunk_payload: [2048]u8 = @splat('a');
        var sent_chunks: usize = 0;
        while (sent_chunks < 6) : (sent_chunks += 1) {
            sw.interface.print("{x}\r\n{s}\r\n", .{ chunk_payload.len, &chunk_payload }) catch break;
            sw.interface.flush() catch break;
            io.sleep(std.Io.Duration.fromMilliseconds(10), .awake) catch {};
        }
        const resp = try readWithPollTimeout(gpa, stream.socket.handle, 3000);
        defer gpa.free(resp);
        try std.testing.expect(std.mem.startsWith(u8, resp, "HTTP/1.1 413"));
        try std.testing.expect(std.mem.indexOf(u8, resp, "request_memory_limit") != null);
    }

    // 3. N header-only connections (Content-Length: 4 MiB, 0 body bytes) + N trickling connections
    // filling body_limit (8 KiB) while a complete request on another connection STILL gets 200.
    {
        const addr = std.Io.net.IpAddress{ .ip4 = .loopback(port) };
        var hdr_conns: [4]std.Io.net.Stream = undefined;
        var hdr_open: usize = 0;
        defer for (hdr_conns[0..hdr_open]) |c| c.close(io);
        for (&hdr_conns) |*slot| {
            slot.* = try addr.connect(io, .{ .mode = .stream });
            hdr_open += 1;
            var wbuf: [512]u8 = undefined;
            var sw = slot.writer(io, &wbuf);
            try sw.interface.print(
                "POST /v1/completions HTTP/1.1\r\nHost: 127.0.0.1:{d}\r\nContent-Length: 4194304\r\n\r\n",
                .{port},
            );
            try sw.interface.flush();
        }
        // Wait for all 4 header-only connections to enter body wait; verify 0 bytes reserved.
        {
            var waited: usize = 0;
            while (waited < 200) : (waited += 1) {
                srv.mu.lockUncancelable(io);
                const ac = srv.active_connections;
                srv.mu.unlock(io);
                if (ac >= 4) break;
                io.sleep(std.Io.Duration.fromMilliseconds(5), .awake) catch {};
            }
            io.sleep(std.Io.Duration.fromMilliseconds(30), .awake) catch {};
            try std.testing.expectEqual(@as(usize, 0), srv.request_budget.currentTotalUsed());
            try std.testing.expectEqual(@as(usize, 0), srv.request_budget.currentBodyUsed());
        }

        // Open 2 trickling connections, each sending 4096 bytes of a 6000-byte body and pausing.
        // Together they fill body_limit == 8192 (total_limit / 2).
        var trickle_conns: [2]std.Io.net.Stream = undefined;
        var trickle_open: usize = 0;
        defer for (trickle_conns[0..trickle_open]) |c| c.close(io);
        const partial: [4096]u8 = @splat('x');
        for (&trickle_conns) |*slot| {
            slot.* = try addr.connect(io, .{ .mode = .stream });
            trickle_open += 1;
            var wbuf: [512]u8 = undefined;
            var sw = slot.writer(io, &wbuf);
            try sw.interface.print(
                "POST /v1/completions HTTP/1.1\r\nHost: 127.0.0.1:{d}\r\nContent-Length: 6000\r\n\r\n",
                .{port},
            );
            try sw.interface.writeAll(&partial);
            try sw.interface.flush();
        }
        {
            var waited: usize = 0;
            while (waited < 300) : (waited += 1) {
                if (srv.request_budget.currentBodyUsed() >= 8192) break;
                io.sleep(std.Io.Duration.fromMilliseconds(5), .awake) catch {};
            }
            try std.testing.expectEqual(@as(usize, 8192), srv.request_budget.currentBodyUsed());
        }

        // A 3rd trickling connection that pauses while body_limit is full gets 429 server_busy.
        {
            const slow3 = try addr.connect(io, .{ .mode = .stream });
            defer slow3.close(io);
            var wbuf: [512]u8 = undefined;
            var sw = slow3.writer(io, &wbuf);
            try sw.interface.print(
                "POST /v1/completions HTTP/1.1\r\nHost: 127.0.0.1:{d}\r\nConnection: close\r\nContent-Length: 6000\r\n\r\n",
                .{port},
            );
            const slow_partial: [1024]u8 = @splat('y');
            try sw.interface.writeAll(&slow_partial);
            try sw.interface.flush();
            const resp = try readWithPollTimeout(gpa, slow3.socket.handle, 3000);
            defer gpa.free(resp);
            try std.testing.expect(std.mem.startsWith(u8, resp, "HTTP/1.1 429"));
            try std.testing.expect(std.mem.indexOf(u8, resp, "server_busy") != null);
        }

        // Meanwhile, a complete request on another connection STILL succeeds with HTTP 200!
        {
            const resp = try LocalHttp.post(gpa, io, port, "/v1/completions", "{\"model\":\"mem-test\",\"prompt\":\"hi\",\"max_tokens\":4}");
            defer gpa.free(resp);
            try std.testing.expect(std.mem.startsWith(u8, resp, "HTTP/1.1 200"));
            try std.testing.expect(std.mem.indexOf(u8, resp, "\"text\":\"okENDtail\"") != null);
        }
    }

    // Wait for closed header-only and trickling workers to release all budget bytes.
    {
        var waited: usize = 0;
        while (waited < 400) : (waited += 1) {
            if (srv.request_budget.currentTotalUsed() == 0 and srv.request_budget.currentBodyUsed() == 0) break;
            io.sleep(std.Io.Duration.fromMilliseconds(5), .awake) catch {};
        }
        try std.testing.expectEqual(@as(usize, 0), srv.request_budget.currentTotalUsed());
        try std.testing.expectEqual(@as(usize, 0), srv.request_budget.currentBodyUsed());
    }

    // 4. Post-submit free + running request untouched when total budget is full + zero dangling reads.
    {
        st.mu.lockUncancelable(io);
        st.gate_enabled = true;
        st.submitted = false;
        st.release = false;
        st.stop_worker = false;
        st.mu.unlock(io);
        const engine_worker = try std.Thread.spawn(.{}, GatedMemEngineState.workerMain, .{&st});
        defer {
            st.mu.lockUncancelable(io);
            st.release = true;
            st.stop_worker = true;
            st.cond.broadcast(io);
            st.mu.unlock(io);
            engine_worker.join();
        }

        const ClientRes = struct {
            resp: ?[]u8 = null,
            err: ?anyerror = null,
            done: bool = false,
        };
        var cres: ClientRes = .{};
        const client_th = try std.Thread.spawn(.{}, struct {
            fn run(a: Allocator, io_in: std.Io, p: u16, state: *GatedMemEngineState, out: *ClientRes) void {
                defer {
                    state.mu.lockUncancelable(io_in);
                    out.done = true;
                    state.cond.broadcast(io_in);
                    state.mu.unlock(io_in);
                }
                out.resp = LocalHttp.post(
                    a,
                    io_in,
                    p,
                    "/v1/completions",
                    "{\"model\":\"mem-test\",\"prompt\":\"hello\",\"stop\":[\"END\"],\"echo\":true,\"logprobs\":2,\"max_tokens\":16}",
                ) catch |e| {
                    out.err = e;
                    return;
                };
            }
        }.run, .{ gpa, io, port, &st, &cres });

        // Wait until the engine received submit AND the handler freed all prepare-phase memory.
        st.mu.lockUncancelable(io);
        while (!st.submitted and !cres.done) {
            st.cond.waitUncancelable(io, &st.mu);
        }
        const was_submitted = st.submitted;
        st.mu.unlock(io);
        if (!was_submitted) {
            client_th.join();
            if (cres.resp) |r| gpa.free(r);
            return error.TestUnexpectedResult;
        }
        {
            var waited: usize = 0;
            while (waited < 400) : (waited += 1) {
                if (srv.request_budget.currentTotalUsed() == 0) break;
                io.sleep(std.Io.Duration.fromMilliseconds(2), .awake) catch {};
            }
            try std.testing.expectEqual(@as(usize, 0), srv.request_budget.currentTotalUsed());
        }

        // Fill total budget to 100% while the running request is still paused inside the engine.
        var filler = qs.request_memory.RequestAllocator.init(gpa, &srv.request_budget);
        const held1 = try filler.allocator().alloc(u8, 8192);
        defer filler.allocator().free(held1);
        var filler2 = qs.request_memory.RequestAllocator.init(gpa, &srv.request_budget);
        const held2 = try filler2.allocator().alloc(u8, 8192);
        defer filler2.allocator().free(held2);
        try std.testing.expectEqual(@as(usize, 16384), srv.request_budget.currentTotalUsed());

        // New incoming request sees full total budget and gets 429 server_busy.
        {
            const busy_resp = try LocalHttp.post(gpa, io, port, "/v1/completions", "{\"model\":\"mem-test\",\"prompt\":\"new\"}");
            defer gpa.free(busy_resp);
            try std.testing.expect(std.mem.startsWith(u8, busy_resp, "HTTP/1.1 429"));
            try std.testing.expect(std.mem.indexOf(u8, busy_resp, "server_busy") != null);
        }

        // Release the running request while total budget is STILL 100% full: it must finish 200
        // with echoed prompt, stop truncation ("END"), logprobs, model name, and qsrv: req log line.
        st.mu.lockUncancelable(io);
        st.release = true;
        st.cond.broadcast(io);
        st.mu.unlock(io);

        client_th.join();
        if (cres.err) |e| return e;
        const resp = cres.resp orelse return error.TestUnexpectedResult;
        defer gpa.free(resp);

        try std.testing.expect(std.mem.startsWith(u8, resp, "HTTP/1.1 200"));
        try std.testing.expect(std.mem.indexOf(u8, resp, "\"model\":\"mem-test\"") != null);
        try std.testing.expect(std.mem.indexOf(u8, resp, "\"text\":\"hellook\"") != null);
        try std.testing.expect(std.mem.indexOf(u8, resp, "\"finish_reason\":\"stop\"") != null);
        try std.testing.expect(std.mem.indexOf(u8, resp, "\"token_logprobs\":[null,null,null,null,null,") != null);

        var has_req_log = false;
        var log_waits: usize = 0;
        while (log_waits < 200) : (log_waits += 1) {
            sink.mu.lockUncancelable(io);
            has_req_log = std.mem.indexOf(u8, log_cap.buf.items, "qsrv: req id=") != null and
                std.mem.indexOf(u8, log_cap.buf.items, " route=completions ") != null;
            sink.mu.unlock(io);
            if (has_req_log) break;
            io.sleep(std.Io.Duration.fromMilliseconds(5), .awake) catch {};
        }
        try std.testing.expect(has_req_log);
    }
    try std.testing.expectEqual(@as(usize, 0), srv.request_budget.currentTotalUsed());
}
