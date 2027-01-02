//! Own-Thread Continuous-Batching Engine Runtime (`Threading.own_thread`) for `quickengine`.
//!
//! Implements the full `mlx_serve_engine_v1` lifecycle on top of any `QsModelVtable` with:
//! - Lock-protected request & trim inbox (`submit`, `cancel`, `trim`, `close`) with condvar wakeup
//! - Single-thread model ownership: `open`, all slot/execution calls, `trim`, `memory_stats`
//!   refreshes, and `close` run exclusively on the engine worker thread
//! - Chunked prefill with `Host.progress` deltas and `Event{.kind = .prefilled}` emission
//! - Continuous batched decode (`B >= 1`) + speculative `draft_step`/`verify_step` rounds
//!   with KV slot rewinding on rejection and exact committed `keep_len` on `free_slot`
//! - 100% deterministic CPU logit sampling (`sampler.zig`), EOS, `Action.stop`, and loop detection
//! - Lock-free atomic `status()` and `memory()` snapshots safe from any thread (including callbacks)
//! - Guaranteed `finished` delivery for every admitted and queued request on `close()`

const std = @import("std");
const qsyaml = @import("qsyaml");
const pb = @import("plugin_boundary");
const lifecycle = @import("qslifecycle");
const quickplan = @import("quickplan");
const quickcache = @import("quickcache");
const abi = @import("engine_abi.zig");
const mv = @import("model_vtable.zig");
const sampler = @import("sampler.zig");
const ModelSlot = @import("model_slot.zig").ModelSlot;
const logits_dump = @import("logits_dump.zig");
const options_schema = @import("options_schema.zig");

const Allocator = std.mem.Allocator;

/// Held from an open until the end of its close.
var g_model_slot: ModelSlot = .{};

pub const io = std.Io.Threaded.global_single_threaded.io();
pub const max_draft_cap: usize = 64;
pub const max_tool_gate_opener: usize = 256;
/// `Stats.spec_mode` of a request that this runtime drafted for.
pub const SPEC_MODE = "speculative";

pub fn nowNs() u64 {
    return @intCast(std.Io.Clock.awake.now(io).nanoseconds);
}

fn realSeedNs() u64 {
    return @truncate(@as(u128, @bitCast(@as(i128, std.Io.Clock.real.now(io).nanoseconds))));
}

const RequestOptions = struct {
    detect_repetition_loop: bool = false,
    loop_min_period: usize = 1,
    loop_max_period: usize = 64,
    loop_min_repeats: usize = 4,
    loop_min_total_tokens: usize = 16,
};

const REQUEST_OPTION_SPECS = [_]options_schema.OptionSpec{
    .{ .name = "detect_repetition_loop", .kind = .boolean, .default_json = "false", .help = "Stop a request that repeats itself." },
    .{ .name = "loop_min_period", .kind = .integer, .min_int = 0, .default_json = "1", .help = "Shortest repeated part, in tokens." },
    .{ .name = "loop_max_period", .kind = .integer, .min_int = 0, .default_json = "64", .help = "Longest repeated part, in tokens." },
    .{ .name = "loop_min_repeats", .kind = .integer, .min_int = 0, .default_json = "4", .help = "Repeats that make a loop." },
    .{ .name = "loop_min_total_tokens", .kind = .integer, .min_int = 0, .default_json = "16", .help = "Tokens that the repeats must cover." },
};

/// Refuses what it cannot read, so that a request never runs without an option that the caller asked for.
fn parseRequestOptions(gpa: Allocator, raw: []const u8, diag: *options_schema.OptionsDiagnostic) options_schema.OptionsError!RequestOptions {
    if (raw.len == 0) return .{};
    try options_schema.validateOptionsJsonSpecs(gpa, &REQUEST_OPTION_SPECS, raw, diag);
    const parsed = qsyaml.json.parseFromSlice(RequestOptions, gpa, raw, .{}) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        else => {
            diag.set("the request options cannot be read ({s})", .{@errorName(err)});
            return error.InvalidOptions;
        },
    };
    defer parsed.deinit();
    return parsed.value;
}

const ReqState = enum(u8) { waiting, running };

/// Lock-free coherent 3-word atomic snapshot (seqlock over atomic u64 words).
/// Writers must be externally serialized (by `inbox.mu` or single worker thread).
/// Readers never block and never race even on weakly ordered memory models.
const AtomicTriple = struct {
    seq: std.atomic.Value(u64) = .init(0),
    w0: std.atomic.Value(u64) = .init(0),
    w1: std.atomic.Value(u64) = .init(0),
    w2: std.atomic.Value(u64) = .init(0),

    fn publish(self: *AtomicTriple, w0: u64, w1: u64, w2: u64) void {
        const v = self.seq.load(.monotonic);
        self.seq.store(v + 1, .release);
        self.w0.store(w0, .release);
        self.w1.store(w1, .release);
        self.w2.store(w2, .release);
        self.seq.store(v + 2, .release);
    }

    fn read(self: *const AtomicTriple) [3]u64 {
        while (true) {
            const v1 = self.seq.load(.acquire);
            if ((v1 & 1) != 0) {
                std.atomic.spinLoopHint();
                continue;
            }
            const w0 = self.w0.load(.acquire);
            const w1 = self.w1.load(.acquire);
            const w2 = self.w2.load(.acquire);
            const v2 = self.seq.load(.acquire);
            if (v1 == v2) return .{ w0, w1, w2 };
            std.atomic.spinLoopHint();
        }
    }
};

const TrimReq = struct {
    want_bytes: u64,
    freed_bytes: u64 = 0,
    done: bool = false,
    next: ?*TrimReq = null,
};

const OpenHandshake = struct {
    open_args: *const abi.Open,
    mu: std.Io.Mutex = .init,
    cond: std.Io.Condition = .init,
    done: bool = false,
    ok: bool = false,
    verdict: abi.Verdict = .{},
};

const WorkerBuffers = struct {
    logits_work: []f32,
    raw_logits_work: []f32,
    batch_slots: []u64,
    batch_tokens: []u32,
    batch_lane_idx: []usize,
    batch_logits_flat: []f32,
    finish_idx_buf: []usize,
    finish_reason_buf: []abi.Reason,
    finish_verdict_buf: []abi.Verdict,
    verify_logits_flat: []f32,
    /// Allocated only when `prompt_logits_dump` is enabled at open (`chunk_sz * vocab` f32s;
    /// empty slice and zero cost when disabled).
    prefill_logits_flat: []f32,

    fn init(
        gpa: Allocator,
        vocab: usize,
        max_conc: usize,
        max_draft_tokens: u32,
        prefill_dump_chunk_size: u32,
    ) !WorkerBuffers {
        const logits_work = try gpa.alloc(f32, vocab);
        errdefer gpa.free(logits_work);

        const raw_logits_work = try gpa.alloc(f32, vocab);
        errdefer gpa.free(raw_logits_work);

        const batch_slots = try gpa.alloc(u64, max_conc);
        errdefer gpa.free(batch_slots);

        const batch_tokens = try gpa.alloc(u32, max_conc);
        errdefer gpa.free(batch_tokens);

        const batch_lane_idx = try gpa.alloc(usize, max_conc);
        errdefer gpa.free(batch_lane_idx);

        const batch_logits_flat = try gpa.alloc(
            f32,
            std.math.mul(usize, max_conc, vocab) catch return error.OutOfMemory,
        );
        errdefer gpa.free(batch_logits_flat);

        const finish_idx_buf = try gpa.alloc(usize, max_conc);
        errdefer gpa.free(finish_idx_buf);

        const finish_reason_buf = try gpa.alloc(abi.Reason, max_conc);
        errdefer gpa.free(finish_reason_buf);

        const finish_verdict_buf = try gpa.alloc(abi.Verdict, max_conc);
        errdefer gpa.free(finish_verdict_buf);

        const verify_rows_cap: usize = if (max_draft_tokens > 0) @as(usize, max_draft_tokens) + 1 else 0;
        const verify_logits_flat: []f32 = if (verify_rows_cap > 0)
            try gpa.alloc(f32, std.math.mul(usize, verify_rows_cap, vocab) catch return error.OutOfMemory)
        else
            &[_]f32{};
        errdefer if (verify_logits_flat.len > 0) gpa.free(verify_logits_flat);

        const prefill_logits_flat: []f32 = if (prefill_dump_chunk_size > 0)
            try gpa.alloc(f32, std.math.mul(usize, @as(usize, prefill_dump_chunk_size), vocab) catch return error.OutOfMemory)
        else
            &[_]f32{};

        return .{
            .logits_work = logits_work,
            .raw_logits_work = raw_logits_work,
            .batch_slots = batch_slots,
            .batch_tokens = batch_tokens,
            .batch_lane_idx = batch_lane_idx,
            .batch_logits_flat = batch_logits_flat,
            .finish_idx_buf = finish_idx_buf,
            .finish_reason_buf = finish_reason_buf,
            .finish_verdict_buf = finish_verdict_buf,
            .verify_logits_flat = verify_logits_flat,
            .prefill_logits_flat = prefill_logits_flat,
        };
    }

    fn deinit(self: *WorkerBuffers, gpa: Allocator) void {
        if (self.prefill_logits_flat.len > 0) gpa.free(self.prefill_logits_flat);
        if (self.verify_logits_flat.len > 0) gpa.free(self.verify_logits_flat);
        gpa.free(self.finish_verdict_buf);
        gpa.free(self.finish_reason_buf);
        gpa.free(self.finish_idx_buf);
        gpa.free(self.batch_logits_flat);
        gpa.free(self.batch_lane_idx);
        gpa.free(self.batch_tokens);
        gpa.free(self.batch_slots);
        gpa.free(self.raw_logits_work);
        gpa.free(self.logits_work);
    }
};

/// Deep-copied request owned by `RequestInbox` from `submit` until `done`.
const Req = struct {
    id: u64,
    sink: abi.Sink,
    prompt: []u32,
    eos: []u32,
    bias: []abi.Bias,
    tool_gate_opener: []u32 = &.{},
    tool_gate_think_end: u32 = abi.no_token,
    sampling: abi.Sampling,
    cache: abi.CacheHint,
    max_tokens: u32,
    logprobs: u8,
    prompt_logprobs: bool = false,
    no_drafts: bool,
    loop_cfg: sampler.LoopDetectorConfig,

    cancelled: std.atomic.Value(bool) = .init(false),
    state: ReqState = .waiting, // guarded by inbox.mu

    // Worker-thread-only fields:
    emitted: u32 = 0,
    did_prefill: bool = false,
    t0_ns: u64 = 0,
    prefill_end_ns: u64 = 0,
    stats: abi.Stats = .{},
    finish_details: [abi.MAX_FINISH_DETAILS_BYTES]u8 = @splat(0),
    loop_trim_start: u64 = std.math.maxInt(u64),

    fn isCancelled(self: *const Req) bool {
        return self.cancelled.load(.acquire);
    }

    fn effectiveSeed(self: *const Req) u64 {
        if (self.sampling.seeded) return self.sampling.seed;
        return realSeedNs() ^ (self.id *% 0x9e3779b97f4a7c15);
    }

    fn emitFinished(self: *Req, reason: abi.Reason, failure_verdict: abi.Verdict) void {
        const ev: abi.Event = .{
            .kind = .finished,
            .reason = reason,
            .has_stats = 1,
            .stats = self.stats,
            .verdict = if (reason == .failed) failure_verdict else .{},
            .finish_details = self.finish_details,
            .loop_trim_start = self.loop_trim_start,
        };
        _ = self.sink.event(self.sink.ctx, self.id, &ev);
    }
};

const RequestInbox = struct {
    gpa: Allocator,
    max_waiting: u32,
    mu: std.Io.Mutex = .init,
    cond: std.Io.Condition = .init,
    trim_cond: std.Io.Condition = .init,
    reqs: std.ArrayListUnmanaged(*Req) = .empty,
    trim_head: ?*TrimReq = null,
    trim_tail: ?*TrimReq = null,
    deferred_trim_bytes: u64 = 0,
    closing: bool = false,
    decode_tps: f64 = 0.0,
    prefill_tps: f64 = 0.0,
    status_snap: AtomicTriple = .{},

    fn deinit(self: *RequestInbox) void {
        std.debug.assert(self.reqs.items.len == 0);
        std.debug.assert(self.trim_head == null);
        self.reqs.deinit(self.gpa);
    }

    fn publishStatusLocked(self: *RequestInbox) void {
        const waiting = self.waitingCountLocked();
        const total: u32 = @intCast(self.reqs.items.len);
        const running = total - waiting;
        const counts: u64 = (@as(u64, running) << 32) | @as(u64, waiting);
        self.status_snap.publish(counts, @bitCast(self.decode_tps), @bitCast(self.prefill_tps));
    }

    fn enqueueTrimLocked(self: *RequestInbox, req: *TrimReq) void {
        req.next = null;
        if (self.trim_tail) |tail| {
            tail.next = req;
        } else {
            self.trim_head = req;
        }
        self.trim_tail = req;
    }

    fn popTrimLocked(self: *RequestInbox) ?*TrimReq {
        const head = self.trim_head orelse return null;
        self.trim_head = head.next;
        if (self.trim_head == null) {
            self.trim_tail = null;
        }
        head.next = null;
        return head;
    }

    fn hasPendingTrims(self: *RequestInbox) bool {
        self.mu.lockUncancelable(io);
        defer self.mu.unlock(io);
        return self.trim_head != null or self.deferred_trim_bytes > 0;
    }

    fn isClosingAndDrained(self: *RequestInbox) bool {
        self.mu.lockUncancelable(io);
        defer self.mu.unlock(io);
        return self.closing and self.waitingCountLocked() == 0 and self.trim_head == null and self.deferred_trim_bytes == 0;
    }

    fn markWorkerExited(self: *RequestInbox) void {
        self.mu.lockUncancelable(io);
        defer self.mu.unlock(io);
        self.closing = true;
        self.deferred_trim_bytes = 0;
        var woke = false;
        while (self.popTrimLocked()) |t| {
            t.freed_bytes = 0;
            t.done = true;
            woke = true;
        }
        if (woke) self.trim_cond.broadcast(io);
    }

    fn waitingCountLocked(self: *const RequestInbox) u32 {
        var n: u32 = 0;
        for (self.reqs.items) |r| {
            if (r.state == .waiting) n += 1;
        }
        return n;
    }

    fn hasActiveIdLocked(self: *const RequestInbox, id: u64) bool {
        for (self.reqs.items) |r| {
            if (r.id == id) return true;
        }
        return false;
    }

    fn submit(
        self: *RequestInbox,
        caps: abi.Caps,
        vocab_size: u32,
        context_window: u32,
        id: u64,
        r: *const abi.Request,
        sink: abi.Sink,
    ) abi.Verdict {
        const sampling_v = abi.validateSampling(r.sampling);
        if (!sampling_v.isOk()) return sampling_v;

        if (abi.refusal(caps, abi.needs(r))) |v| return v;

        const prompt_slice = abi.items(u32, r.prompt);
        if (prompt_slice.len == 0) {
            return abi.Verdict.refuse(.unsupported, "empty prompt is not supported");
        }
        if (prompt_slice.len > context_window) {
            return abi.Verdict.refuse(.too_large, "prompt exceeds engine context_window");
        }

        if (r.tool_gate) |tg| {
            if (tg.size < @sizeOf(abi.ToolGate)) {
                return abi.Verdict.refuse(.unsupported, "tool_gate struct size is smaller than ToolGate");
            }
            if (tg.names.len > 0) {
                return abi.Verdict.refuse(.unsupported, "tool_gate names is not supported; encode named function in opener");
            }
            if (tg.opener.len == 0 or tg.opener.ptr == null) {
                return abi.Verdict.refuse(.unsupported, "tool_gate opener must be non-empty");
            }
            if (tg.opener.len > max_tool_gate_opener) {
                return abi.Verdict.refuse(.unsupported, "tool_gate opener exceeds maximum length");
            }
            for (abi.items(u32, tg.opener)) |tid| {
                if (tid >= vocab_size) {
                    return abi.Verdict.refuse(.unsupported, "tool_gate opener token out of vocab range");
                }
            }
            if (tg.think_end != abi.no_token and tg.think_end >= vocab_size) {
                return abi.Verdict.refuse(.unsupported, "tool_gate think_end token out of vocab range");
            }
        }

        var diag: options_schema.OptionsDiagnostic = .{};
        const opts = parseRequestOptions(self.gpa, abi.items(u8, r.options_json), &diag) catch |err| return switch (err) {
            error.OutOfMemory => abi.Verdict.refuse(.failed, "out of memory"),
            error.InvalidOptions => abi.Verdict.named(.unsupported, diag.message()),
        };

        const req = self.copyReq(id, r, opts, sink) catch {
            return abi.Verdict.refuse(.failed, "out of memory");
        };

        self.mu.lockUncancelable(io);
        defer self.mu.unlock(io);
        if (self.closing) {
            self.freeReq(req);
            return abi.Verdict.refuse(.busy, "the engine is closing");
        }
        if (self.hasActiveIdLocked(id)) {
            self.freeReq(req);
            return abi.Verdict.refuse(.unsupported, "duplicate active request id");
        }
        if (self.waitingCountLocked() >= self.max_waiting) {
            self.freeReq(req);
            return abi.Verdict.refuse(.busy, "the engine's queue is full");
        }
        self.reqs.append(self.gpa, req) catch {
            self.freeReq(req);
            return abi.Verdict.refuse(.failed, "out of memory");
        };
        self.publishStatusLocked();
        self.cond.broadcast(io);
        return abi.Verdict.ok;
    }

    fn copyReq(self: *RequestInbox, id: u64, r: *const abi.Request, opts: RequestOptions, sink: abi.Sink) !*Req {
        const req = try self.gpa.create(Req);
        errdefer self.gpa.destroy(req);

        const prompt = try self.gpa.dupe(u32, abi.items(u32, r.prompt));
        errdefer self.gpa.free(prompt);

        const eos = try self.gpa.dupe(u32, abi.items(u32, r.eos));
        errdefer self.gpa.free(eos);

        const bias = try self.gpa.dupe(abi.Bias, abi.items(abi.Bias, r.sampling.logit_bias));
        errdefer self.gpa.free(bias);

        const tool_gate_opener: []u32 = if (r.tool_gate) |tg|
            try self.gpa.dupe(u32, abi.items(u32, tg.opener))
        else
            &.{};
        errdefer if (tool_gate_opener.len > 0) self.gpa.free(tool_gate_opener);
        const tool_gate_think_end: u32 = if (r.tool_gate) |tg| tg.think_end else abi.no_token;

        var sampling_cfg = r.sampling;
        sampling_cfg.logit_bias = abi.span(abi.Bias, bias);

        req.* = .{
            .id = id,
            .sink = sink,
            .prompt = prompt,
            .eos = eos,
            .bias = bias,
            .tool_gate_opener = tool_gate_opener,
            .tool_gate_think_end = tool_gate_think_end,
            .sampling = sampling_cfg,
            .cache = r.cache,
            .max_tokens = r.max_tokens,
            .logprobs = r.logprobs,
            .prompt_logprobs = r.prompt_logprobs,
            .no_drafts = r.no_drafts,
            .loop_cfg = .{
                .enabled = opts.detect_repetition_loop,
                .min_period = opts.loop_min_period,
                .max_period = opts.loop_max_period,
                .min_repeats = opts.loop_min_repeats,
                .min_total_tokens = opts.loop_min_total_tokens,
            },
            .t0_ns = nowNs(),
        };
        return req;
    }

    fn freeReq(self: *RequestInbox, req: *Req) void {
        if (req.tool_gate_opener.len > 0) self.gpa.free(req.tool_gate_opener);
        self.gpa.free(req.prompt);
        self.gpa.free(req.eos);
        self.gpa.free(req.bias);
        self.gpa.destroy(req);
    }

    /// Takes the oldest waiting request and marks it `.running`.
    /// When `block` is true, waits until a request arrives, a pending trim arrives, or `closing` becomes true.
    /// After `close()`, still returns any waiting requests (marked cancelled) so each receives `finished`.
    fn nextWaiting(self: *RequestInbox, block: bool) ?*Req {
        self.mu.lockUncancelable(io);
        defer self.mu.unlock(io);
        while (true) {
            for (self.reqs.items) |r| {
                if (r.state == .waiting) {
                    r.state = .running;
                    self.publishStatusLocked();
                    return r;
                }
            }
            if (!block or self.closing or self.trim_head != null or self.deferred_trim_bytes > 0) return null;
            self.cond.waitUncancelable(io, &self.mu);
        }
    }

    fn cancel(self: *RequestInbox, id: u64) void {
        var removed: ?*Req = null;
        {
            self.mu.lockUncancelable(io);
            defer self.mu.unlock(io);
            for (self.reqs.items, 0..) |r, idx| {
                if (r.id == id) {
                    if (r.state == .waiting) {
                        removed = self.reqs.orderedRemove(idx);
                        self.publishStatusLocked();
                    } else {
                        r.cancelled.store(true, .release);
                        self.cond.broadcast(io);
                    }
                    break;
                }
            }
        }
        if (removed) |r| {
            r.emitFinished(.cancelled, abi.Verdict.ok);
            self.freeReq(r);
        }
    }

    fn markClosing(self: *RequestInbox) void {
        self.mu.lockUncancelable(io);
        defer self.mu.unlock(io);
        self.closing = true;
        self.deferred_trim_bytes = 0;
        for (self.reqs.items) |r| {
            r.cancelled.store(true, .release);
        }
        var woke_trim = false;
        while (self.popTrimLocked()) |t| {
            t.freed_bytes = 0;
            t.done = true;
            woke_trim = true;
        }
        if (woke_trim) self.trim_cond.broadcast(io);
        self.cond.broadcast(io);
    }

    /// Records final timing, detaches `req` from the active status counts under the lock,
    /// emits `finished` OUTSIDE the lock, and then frees `req`.
    fn complete(self: *RequestInbox, req: *Req, reason: abi.Reason, failure_verdict: abi.Verdict) void {
        if (req.did_prefill) {
            req.stats.decode_ns = nowNs() -| req.prefill_end_ns;
        }
        {
            self.mu.lockUncancelable(io);
            defer self.mu.unlock(io);
            if (req.stats.prefill_ns > 0) {
                self.prefill_tps = calcTps(req.prompt.len, req.stats.prefill_ns);
            }
            if (req.stats.decode_ns > 0 and req.emitted > 0) {
                self.decode_tps = calcTps(req.emitted, req.stats.decode_ns);
            }
            if (std.mem.indexOfScalar(*Req, self.reqs.items, req)) |idx| {
                _ = self.reqs.orderedRemove(idx);
            }
            self.publishStatusLocked();
        }
        req.emitFinished(reason, failure_verdict);
        self.freeReq(req);
    }

    fn status(self: *const RequestInbox, out: *abi.Status) void {
        const snap = self.status_snap.read();
        out.* = .{
            .running = @intCast(snap[0] >> 32),
            .waiting = @intCast(snap[0] & 0xffff_ffff),
            .decode_tps = @bitCast(snap[1]),
            .prefill_tps = @bitCast(snap[2]),
        };
    }

    fn calcTps(count: usize, ns: u64) f64 {
        return @as(f64, @floatFromInt(count)) * 1e9 / @as(f64, @floatFromInt(ns));
    }
};

const LanePhase = enum(u8) { prefilling, decoding };

/// Hard cap on per-request lazy host scratch for HTTP `prompt_logprobs` without `--prompt-logits-dump`
/// (64 MiB). Larger chunks are automatically sub-chunked to `max(1, cap / (vocab * 4))` rows per
/// prefill call so an API client cannot force unbounded host allocation.
pub const MAX_PROMPT_LOGPROBS_SCRATCH_BYTES: usize = 64 * 1024 * 1024;

const ActiveLane = struct {
    req: *Req,
    slot: u64,
    cached: u32,
    prefill_pos: u32,
    kv_len: u32,
    phase: LanePhase,
    last_token: u32 = 0,
    rng: sampler.Philox4x32,
    history: sampler.TokenHistory = .{},
    top_buf: []abi.Bias = &.{},
    progress_todo: u32 = 0,
    progress_done: u32 = 0,
    dump_active: bool = false,
    dump_start_size: u64 = 0,
    dump_complete: bool = false,
    /// Per-request all-rows prefill buffer allocated lazily ONLY when `req.prompt_logprobs` is
    /// requested without open-time `prompt_logits_dump` (freed as soon as prefill finishes).
    prefill_logits_scratch: []f32 = &.{},
    prefill_scratch_max_rows: u32 = 0,
    tool_gate_pos: usize = 0,
    tool_gate_armed: bool = false,

    fn isForcingToolOpener(self: *const ActiveLane) bool {
        return self.tool_gate_armed and self.tool_gate_pos < self.req.tool_gate_opener.len;
    }

    fn nextForcedToolToken(self: *ActiveLane) ?u32 {
        const opener = self.req.tool_gate_opener;
        if (opener.len == 0 or !self.tool_gate_armed or self.tool_gate_pos >= opener.len) return null;
        const tok = opener[self.tool_gate_pos];
        self.tool_gate_pos += 1;
        if (self.tool_gate_pos >= opener.len) self.tool_gate_armed = false;
        return tok;
    }

    /// The token that starts the forced opener, or `abi.no_token` if the lane does not wait for one.
    fn awaitedThinkEnd(self: *const ActiveLane) u32 {
        if (self.tool_gate_armed or self.tool_gate_pos >= self.req.tool_gate_opener.len) return abi.no_token;
        return self.req.tool_gate_think_end;
    }

    fn observeToolGateToken(self: *ActiveLane, tok: u32) void {
        const think_end = self.awaitedThinkEnd();
        if (think_end != abi.no_token and tok == think_end) self.tool_gate_armed = true;
    }

    fn deinit(self: *ActiveLane, gpa: Allocator) void {
        self.history.deinit(gpa);
        if (self.top_buf.len > 0) gpa.free(self.top_buf);
        if (self.prefill_logits_scratch.len > 0) gpa.free(self.prefill_logits_scratch);
    }
};

pub const EngineRuntime = struct {
    gpa: Allocator,
    vtable: mv.QsModelVtable,
    model_handle: *anyopaque = undefined,
    host: abi.Host,
    caps: abi.Caps = .{},
    vocab_size: u32 = 0,
    context_window: u32 = quickplan.DEFAULT_CONTEXT,
    max_concurrent: u32 = 1,
    prefill_chunk_size: u32 = 1,
    max_draft_tokens: u32 = 0,
    embedding_dims: u32 = 0,
    memory_budget: u64 = 0,
    /// Optional diagnostic KLD prompt-logits dump path (`null` = off, zero cost).
    prompt_logits_dump_path: ?[]u8 = null,
    /// Set if a rollback truncate fails so subsequent dump requests refuse rather than write to an untrusted file.
    dump_poisoned: bool = false,

    eos_owned: []u32 = &.{},
    name_buf: [64]u8 = undefined,
    name_len: usize = 0,
    version_buf: [64]u8 = undefined,
    version_len: usize = 0,
    startup_buf: [256]u8 = undefined,
    startup_len: usize = 0,

    inbox: RequestInbox,
    gate: lifecycle.KillableRef = .{},
    memory_snap: AtomicTriple = .{},
    worker_tid: std.Thread.Id = undefined,
    worker: std.Thread = undefined,
    /// Set by a close inside a callback on the worker, which then finishes the close itself.
    worker_finishes_close: bool = false,
    /// The handle in `EngineHandles`; null for an engine that a Zig program opened directly.
    handle: ?lifecycle.Handle = null,

    const ParsedOpenOptions = struct {
        prompt_logits_dump: ?[]u8 = null,
    };

    const ParseOpenOptionsResult = union(enum) {
        ok: ParsedOpenOptions,
        err: abi.Verdict,
    };

    fn parseOpenOptions(gpa: Allocator, o: *const abi.Open) ParseOpenOptionsResult {
        if (o.settings_json.len > 0) {
            return .{ .err = abi.Verdict.refuse(.unsupported, "qs_engine_v2: Open.settings_json is reserved and must be empty") };
        }
        if (o.options_json.len == 0) {
            return .{ .ok = .{} };
        }
        const raw = abi.items(u8, o.options_json);
        var parsed = qsyaml.json.parseFromSlice(std.json.Value, gpa, raw, .{}) catch |err| switch (err) {
            error.NestingTooDeep => return .{ .err = abi.Verdict.refuse(.unsupported, "qs_engine_v2: Open.options_json exceeds maximum JSON nesting depth (128)") },
            else => return .{ .err = abi.Verdict.refuse(.unsupported, "qs_engine_v2: Open.options_json must be a valid JSON object") },
        };
        defer parsed.deinit();
        if (parsed.value != .object) {
            return .{ .err = abi.Verdict.refuse(.unsupported, "qs_engine_v2: Open.options_json must be a JSON object") };
        }
        var out: ParsedOpenOptions = .{};

        var it = parsed.value.object.iterator();
        while (it.next()) |entry| {
            const key = entry.key_ptr.*;
            if (std.mem.eql(u8, key, "prompt_logits_dump")) {
                if (entry.value_ptr.* != .string or entry.value_ptr.string.len == 0) {
                    if (out.prompt_logits_dump) |p| gpa.free(p);
                    return .{ .err = abi.Verdict.refuse(.unsupported, "qs_engine_v2: Open.options_json 'prompt_logits_dump' must be a non-empty string") };
                }
                if (out.prompt_logits_dump) |p| gpa.free(p);
                out.prompt_logits_dump = gpa.dupe(u8, entry.value_ptr.string) catch {
                    return .{ .err = abi.Verdict.refuse(.failed, "out of memory") };
                };
            } else if (std.mem.eql(u8, key, "cuda_rms_threads")) {
                if (out.prompt_logits_dump) |p| gpa.free(p);
                return .{ .err = abi.Verdict.refuse(.unsupported, "qs_engine_v2: Open.options_json option 'cuda_rms_threads' is not supported") };
            } else {
                if (out.prompt_logits_dump) |p| gpa.free(p);
                return .{ .err = abi.Verdict.refuse(.unsupported, "qs_engine_v2: unsupported Open.options_json key") };
            }
        }
        return .{ .ok = out };
    }

    pub fn validateOpenJsonFields(o: *const abi.Open) abi.Verdict {
        return switch (parseOpenOptions(std.heap.c_allocator, o)) {
            .ok => |opts| blk: {
                if (opts.prompt_logits_dump) |p| std.heap.c_allocator.free(p);
                break :blk abi.Verdict.ok;
            },
            .err => |v| v,
        };
    }

    /// Refused while another model of this engine library is open (#1627).
    pub fn openWithVtable(
        gpa: Allocator,
        vtable: mv.QsModelVtable,
        o: *const abi.Open,
        out_info: *abi.Info,
        out_verdict: *abi.Verdict,
    ) ?*EngineRuntime {
        if (!g_model_slot.claim()) {
            out_verdict.* = abi.Verdict.refuse(.failed, ModelSlot.refusal);
            return null;
        }
        return openInSlot(gpa, vtable, o, out_info, out_verdict) orelse {
            g_model_slot.release();
            return null;
        };
    }

    fn openInSlot(
        gpa: Allocator,
        vtable: mv.QsModelVtable,
        o: *const abi.Open,
        out_info: *abi.Info,
        out_verdict: *abi.Verdict,
    ) ?*EngineRuntime {
        const open_opts = switch (parseOpenOptions(gpa, o)) {
            .ok => |opts| opts,
            .err => |v| {
                out_verdict.* = v;
                return null;
            },
        };
        var dump_path_opt = open_opts.prompt_logits_dump;

        if (dump_path_opt) |dump_path| {
            logits_dump.validatePath(gpa, dump_path) catch |err| {
                gpa.free(dump_path);
                dump_path_opt = null;
                out_verdict.* = switch (err) {
                    error.IsSymlink => abi.Verdict.refuse(.failed, "prompt_logits_dump refuses symlink target"),
                    error.NotRegular => abi.Verdict.refuse(.failed, "prompt_logits_dump target is not a regular file"),
                    error.FileNotEmpty => abi.Verdict.refuse(.failed, "prompt_logits_dump refuses existing non-empty file"),
                    error.ModeTooWide => abi.Verdict.refuse(.failed, "prompt_logits_dump refuses existing file with permissions wider than 0600"),
                    error.AccessDenied => abi.Verdict.refuse(.failed, "prompt_logits_dump access denied"),
                    else => abi.Verdict.refuse(.failed, "failed to open prompt_logits_dump path"),
                };
                return null;
            };
        }

        if (!vtable.validate()) {
            if (dump_path_opt) |p| gpa.free(p);
            out_verdict.* = abi.Verdict.refuse(.failed, "invalid QsModelVtable");
            return null;
        }

        // Preflight check BEFORE spawning worker or calling `vtable.open` (#1028): refuse models
        // whose declared `load_bytes` exceeds `o.memory_budget` without loading weights.
        const budget = quickplan.budgetFromOpen(o.memory_budget);
        if (budget != null) {
            var est_bytes: u64 = 0;
            const lbv = abi.Verdict.accept(vtable.load_bytes.?(o, &est_bytes));
            var msg: quickplan.MessageBuffer = undefined;
            if (lbv.isOk()) if (quickplan.overBudget(.before_open, est_bytes, budget, &msg)) |why| {
                if (dump_path_opt) |p| gpa.free(p);
                out_verdict.* = abi.Verdict.named(.failed, why);
                return null;
            };
        }

        const rt = gpa.create(EngineRuntime) catch {
            if (dump_path_opt) |p| gpa.free(p);
            out_verdict.* = abi.Verdict.refuse(.failed, "out of memory");
            return null;
        };
        rt.* = .{
            .gpa = gpa,
            .vtable = vtable,
            .host = o.host.*,
            .prompt_logits_dump_path = dump_path_opt,
            .inbox = .{
                .gpa = gpa,
                .max_waiting = 16,
            },
        };
        dump_path_opt = null;

        var handshake: OpenHandshake = .{ .open_args = o };
        rt.worker = std.Thread.spawn(.{}, workerEntry, .{ rt, &handshake }) catch {
            if (rt.prompt_logits_dump_path) |p| gpa.free(p);
            rt.inbox.deinit();
            gpa.destroy(rt);
            out_verdict.* = abi.Verdict.refuse(.failed, "failed to spawn quickengine worker thread");
            return null;
        };

        handshake.mu.lockUncancelable(io);
        while (!handshake.done) {
            handshake.cond.waitUncancelable(io, &handshake.mu);
        }
        const ok = handshake.ok;
        const open_verdict = handshake.verdict;
        handshake.mu.unlock(io);

        if (!ok) {
            rt.worker.join();
            rt.inbox.deinit();
            if (rt.eos_owned.len > 0) gpa.free(rt.eos_owned);
            if (rt.prompt_logits_dump_path) |p| gpa.free(p);
            gpa.destroy(rt);
            out_verdict.* = open_verdict;
            return null;
        }

        out_info.* = .{
            .vocab_size = rt.vocab_size,
            .caps = rt.caps,
            .threading = .own_thread,
            .context_window = rt.context_window,
            .max_concurrent = rt.max_concurrent,
            .embedding_dims = rt.embedding_dims,
            .name = abi.encodeStrTrunc(abi.MAX_INFO_NAME_BYTES, rt.name_buf[0..rt.name_len]),
            .version = abi.encodeStrTrunc(abi.MAX_INFO_VERSION_BYTES, rt.version_buf[0..rt.version_len]),
            .startup = abi.encodeStrTrunc(abi.MAX_INFO_STARTUP_BYTES, rt.startup_buf[0..rt.startup_len]),
        };
        out_info.setEos(rt.eos_owned);
        out_verdict.* = abi.Verdict.ok;
        return rt;
    }

    pub fn onWorker(self: *const EngineRuntime) bool {
        return std.Thread.getCurrentId() == self.worker_tid;
    }

    fn workerEntry(self: *EngineRuntime, handshake: *OpenHandshake) void {
        self.workerRun(handshake);
        EngineHandles.workerEnded(self);
    }

    fn workerRun(self: *EngineRuntime, handshake: *OpenHandshake) void {
        self.worker_tid = std.Thread.getCurrentId();
        const o = handshake.open_args;

        var raw_m_info: mv.QsModelInfo = .{};
        var open_v: abi.Verdict = .{};
        const model_handle = self.vtable.open.?(o, &raw_m_info, &open_v) orelse {
            const accepted = abi.Verdict.accept(open_v);
            const v = if (!accepted.isOk()) accepted else abi.Verdict.refuse(.failed, "model open failed");
            self.finishOpenHandshake(handshake, false, v);
            return;
        };

        const m_info = pb.copyInExact(mv.QsModelInfo, &raw_m_info) catch {
            self.vtable.close.?(model_handle);
            self.finishOpenHandshake(handshake, false, abi.Verdict.refuse(.failed, "model returned invalid QsModelInfo"));
            return;
        };
        if (!m_info.validate()) {
            self.vtable.close.?(model_handle);
            self.finishOpenHandshake(handshake, false, abi.Verdict.refuse(.failed, "model returned invalid QsModelInfo"));
            return;
        }

        if (m_info.vocab_size == 0) {
            self.vtable.close.?(model_handle);
            self.finishOpenHandshake(handshake, false, abi.Verdict.refuse(.failed, "model reported vocab_size == 0"));
            return;
        }

        // Enforce Open.memory_budget against what the model reserved, its cache included (#1028, #1869).
        const budget = quickplan.budgetFromOpen(o.memory_budget);
        if (budget != null) {
            var post_open_mem: abi.Memory = .{};
            self.vtable.memory_stats.?(model_handle, &post_open_mem);
            var msg: quickplan.MessageBuffer = undefined;
            if (quickplan.overBudget(.after_open, post_open_mem.active +| post_open_mem.cache, budget, &msg)) |why| {
                self.vtable.close.?(model_handle);
                self.finishOpenHandshake(handshake, false, abi.Verdict.named(.failed, why));
                return;
            }
        }

        // The open model knows its context length. Work it out only for a model that reports none.
        const ctx_win: u32 = if (m_info.context_window > 0) m_info.context_window else quickplan.contextLength(o.context, 0);

        const model_conc: u32 = @max(m_info.max_concurrent, 1);
        const requested_conc: u32 = if (o.max_concurrent > 0) @min(o.max_concurrent, model_conc) else model_conc;
        // Diagnostic prompt-logits dump forces one active request at a time so prefill chunks
        // from concurrent requests never interleave in the dump file.
        const eff_conc: u32 = if (self.prompt_logits_dump_path != null) 1 else requested_conc;
        const chunk_sz: u32 = @max(m_info.prefill_chunk_size, 1);
        const can_draft = self.vtable.draft_step != null and self.vtable.verify_step != null and m_info.max_draft_tokens > 0;
        const draft_cap: u32 = if (can_draft) @min(m_info.max_draft_tokens, @as(u32, max_draft_cap)) else 0;

        const caps: abi.Caps = .{
            .penalties = true,
            .logit_bias = true,
            .logprobs = true,
            .tool_gate = true,
            .owns_tokenizer = m_info.ownsTokenizer() and self.vtable.tokenize != null and self.vtable.token_bytes != null,
            .owns_template = false, // `Engine.render` is null; template still exposed via `chat_template`
            .batches = eff_conc > 1,
            .drafts = can_draft,
            .prefix_cache = m_info.hasPrefixCache(),
            .prompt_logprobs = m_info.supportsPromptLogprobs() or (self.prompt_logits_dump_path != null),
        };

        const eos_owned = self.gpa.dupe(u32, m_info.eosSlice()) catch {
            self.vtable.close.?(model_handle);
            self.finishOpenHandshake(handshake, false, abi.Verdict.refuse(.failed, "out of memory"));
            return;
        };

        // Allocate all worker scratch workspaces BEFORE completing the open handshake so the
        // worker can never exit early and close `model_handle` while an `EngineRuntime` handle
        // is live.
        const dump_chunk_sz: u32 = if (self.prompt_logits_dump_path != null) chunk_sz else 0;
        var bufs = WorkerBuffers.init(self.gpa, m_info.vocab_size, eff_conc, draft_cap, dump_chunk_sz) catch {
            self.gpa.free(eos_owned);
            self.vtable.close.?(model_handle);
            self.finishOpenHandshake(handshake, false, abi.Verdict.refuse(.failed, "out of memory allocating worker workspace"));
            return;
        };

        self.model_handle = model_handle;
        self.caps = caps;
        self.vocab_size = m_info.vocab_size;
        self.context_window = ctx_win;
        self.max_concurrent = eff_conc;
        self.prefill_chunk_size = chunk_sz;
        self.max_draft_tokens = draft_cap;
        self.embedding_dims = m_info.embedding_dims;
        self.memory_budget = o.memory_budget;
        self.eos_owned = eos_owned;
        self.inbox.max_waiting = @max(eff_conc * 4, 16);

        // Copy display metadata into owned buffers from validated inline arrays.
        const raw_name = if (m_info.nameSlice().len > 0) m_info.nameSlice() else self.vtable.nameSlice();
        const name_src = if (raw_name.len > 0) raw_name else "quickengine";
        self.name_len = @min(name_src.len, self.name_buf.len);
        @memcpy(self.name_buf[0..self.name_len], name_src[0..self.name_len]);

        const raw_ver = if (m_info.versionSlice().len > 0) m_info.versionSlice() else self.vtable.versionSlice();
        const ver_src = if (raw_ver.len > 0) raw_ver else "0.1.0";
        self.version_len = @min(ver_src.len, self.version_buf.len);
        @memcpy(self.version_buf[0..self.version_len], ver_src[0..self.version_len]);

        const raw_startup = m_info.startupSlice();
        if (raw_startup.len > 0) {
            self.startup_len = @min(raw_startup.len, self.startup_buf.len);
            @memcpy(self.startup_buf[0..self.startup_len], raw_startup[0..self.startup_len]);
        } else {
            const formatted = std.fmt.bufPrint(
                &self.startup_buf,
                "quickengine({s}): {d} slots x {d} ctx, chunk={d}, draft={d}",
                .{ self.name_buf[0..self.name_len], eff_conc, ctx_win, chunk_sz, draft_cap },
            ) catch "";
            self.startup_len = formatted.len;
        }

        // Publish initial snapshots before unblocking `openWithVtable`.
        self.refreshMemorySnapshot();
        self.inbox.status_snap.publish(0, @bitCast(@as(f64, 0.0)), @bitCast(@as(f64, 0.0)));
        self.finishOpenHandshake(handshake, true, abi.Verdict.ok);

        defer bufs.deinit(self.gpa);
        defer {
            // Drain all concurrent external readers (tokenize, token_bytes, chat_template,
            // report_json, trim, submit, etc.) before closing `model_handle` (#409 E01).
            self.gate.waitDrained(io);
            self.vtable.close.?(self.model_handle);
        }
        self.workerMain(&bufs);
    }

    fn finishOpenHandshake(_: *EngineRuntime, handshake: *OpenHandshake, ok: bool, verdict: abi.Verdict) void {
        handshake.mu.lockUncancelable(io);
        handshake.ok = ok;
        handshake.verdict = verdict;
        handshake.done = true;
        handshake.cond.broadcast(io);
        handshake.mu.unlock(io);
    }

    fn refreshMemorySnapshot(self: *EngineRuntime) void {
        var mem: abi.Memory = .{};
        self.vtable.memory_stats.?(self.model_handle, &mem);
        self.memory_snap.publish(mem.active, mem.cache, mem.peak);
    }

    /// Call it once, after all other calls on this engine have returned: it frees the engine. Inside a callback on the
    /// engine's own thread it returns at once, and the engine closes after the callback. Do not call it inside the
    /// callback of a `cancel`. The engine table (`builtin_engine`) has none of these limits.
    pub fn close(self: *EngineRuntime) void {
        EngineHandles.closeUnregistered(self);
    }

    pub fn refuseNewWork(self: *EngineRuntime) void {
        self.inbox.markClosing();
    }

    pub fn destroy(self: *EngineRuntime) void {
        self.inbox.deinit();
        if (self.eos_owned.len > 0) self.gpa.free(self.eos_owned);
        if (self.prompt_logits_dump_path) |p| self.gpa.free(p);
        self.gpa.destroy(self);
    }

    pub fn submit(self: *EngineRuntime, id: u64, r: *const abi.Request, sink: abi.Sink) abi.Verdict {
        return self.inbox.submit(self.caps, self.vocab_size, self.context_window, id, r, sink);
    }

    pub fn cancel(self: *EngineRuntime, id: u64) void {
        self.inbox.cancel(id);
    }

    pub fn status(self: *const EngineRuntime, out: *abi.Status) void {
        self.inbox.status(out);
    }

    /// Lock-free atomic snapshot of the last worker-published memory counters.
    /// Safe from any thread until `close`, without touching the model or GPU; while the engine is idle,
    /// reflects the last snapshot published by the worker (`open`, admission, step, finish, `trim`).
    pub fn memory(self: *const EngineRuntime, out: *abi.Memory) void {
        const snap = self.memory_snap.read();
        out.* = .{
            .active = snap[0],
            .cache = snap[1],
            .peak = snap[2],
        };
    }

    /// Requests pressure trim of `want_bytes` on the engine worker thread (T01).
    ///
    /// Blocking contract:
    /// - From any non-worker thread, enqueues on the worker inbox and blocks until the worker
    ///   services it between steps (never mid-step; may wait for an in-flight prefill/decode
    ///   chunk). Callers MUST NOT hold locks acquired by `Sink.event`, `Host.progress`,
    ///   `Host.log`, or `Host.wake` when calling `trim()`.
    /// - From a callback running on the worker thread itself, defers `want_bytes` to the top of
    ///   the next worker loop iteration (avoiding both self-deadlock and unsafe mid-step radix
    ///   eviction) and returns `0` immediately.
    pub fn trim(self: *EngineRuntime, want_bytes: u64) u64 {
        if (self.vtable.trim == null or want_bytes == 0) return 0;
        if (self.onWorker()) {
            self.inbox.mu.lockUncancelable(io);
            if (!self.inbox.closing) {
                self.inbox.deferred_trim_bytes +|= want_bytes;
                self.inbox.cond.broadcast(io);
            }
            self.inbox.mu.unlock(io);
            return 0;
        }
        var req: TrimReq = .{ .want_bytes = want_bytes };
        self.inbox.mu.lockUncancelable(io);
        defer self.inbox.mu.unlock(io);
        if (self.inbox.closing) return 0;
        self.inbox.enqueueTrimLocked(&req);
        self.inbox.cond.broadcast(io);
        while (!req.done) {
            self.inbox.trim_cond.waitUncancelable(io, &self.inbox.mu);
        }
        return req.freed_bytes;
    }

    /// Safe from any thread, but it must return before `close` is called: model hooks copy out into host buffers
    /// and return the required length (when `ret > cap`, output was truncated and only `cap`
    /// elements were written; callers MUST check `ret <= cap` before slicing `out_buf`).
    pub fn reportJson(self: *EngineRuntime, what: abi.Report, out_buf: ?[*]u8, cap: usize) usize {
        if (self.vtable.report_json) |f| {
            const req = f(self.model_handle, what, out_buf, cap);
            if (out_buf == null and cap > 0) return 0;
            return req;
        }
        return 0;
    }

    /// Safe from any thread, but it must return before `close` is called: tokenizer hooks copy out into host buffers
    /// and return the required token count (`ret > cap` indicates truncation).
    pub fn tokenize(self: *EngineRuntime, text: abi.Str, specials: bool, out: [*]u32, cap: usize) usize {
        if (self.vtable.tokenize) |f| return f(self.model_handle, text, specials, out, cap);
        return 0;
    }

    /// Safe from any thread, but it must return before `close` is called: copies token bytes into host buffer
    /// and returns the required byte length (`ret > cap` indicates truncation).
    pub fn tokenBytes(self: *EngineRuntime, token: u32, out_buf: ?[*]u8, cap: usize) usize {
        if (self.vtable.token_bytes) |f| {
            const req = f(self.model_handle, token, out_buf, cap);
            if (out_buf == null and cap > 0) return 0;
            return req;
        }
        return 0;
    }

    /// Safe from any thread, but it must return before `close` is called: copies chat template into host buffer
    /// and returns the required byte length (`ret > cap` indicates truncation).
    pub fn chatTemplate(self: *EngineRuntime, out_buf: ?[*]u8, cap: usize) usize {
        if (self.vtable.chat_template) |f| {
            const req = f(self.model_handle, out_buf, cap);
            if (out_buf == null and cap > 0) return 0;
            return req;
        }
        return 0;
    }

    // ── Worker Thread ────────────────────────────────────────────────────────

    fn reportProgress(self: *EngineRuntime, what: abi.Progress, delta: i64) void {
        if (delta == 0) return;
        if (self.host.progress) |cb| {
            cb(self.host.ctx, what, delta);
        }
    }

    fn clearLaneProgress(self: *EngineRuntime, lane: *ActiveLane) void {
        if (lane.progress_todo > 0) {
            self.reportProgress(.prefill_todo, -@as(i64, @intCast(lane.progress_todo)));
            lane.progress_todo = 0;
        }
        if (lane.progress_done > 0) {
            self.reportProgress(.prefill_done, -@as(i64, @intCast(lane.progress_done)));
            lane.progress_done = 0;
        }
    }

    fn finishLane(
        self: *EngineRuntime,
        lanes: *std.ArrayListUnmanaged(ActiveLane),
        idx: usize,
        reason: abi.Reason,
        verdict: abi.Verdict,
    ) void {
        var lane = lanes.orderedRemove(idx);
        self.clearLaneProgress(&lane);
        if (lane.dump_active and !lane.dump_complete) {
            if (self.prompt_logits_dump_path) |dp| {
                logits_dump.truncateTo(self.gpa, dp, lane.dump_start_size) catch |err| {
                    self.dump_poisoned = true;
                    var msg_buf: [256]u8 = undefined;
                    const msg = std.fmt.bufPrint(
                        &msg_buf,
                        "prompt_logits_dump rollback truncate failed ({s}); refusing further dump requests",
                        .{@errorName(err)},
                    ) catch "prompt_logits_dump rollback truncate failed; refusing further dump requests";
                    const lm = abi.LogMsg.from(2, msg);
                    self.host.log(self.host.ctx, &lm);
                };
            }
        }
        const keep_prefix = lane.req.cache.keep and reason != .cancelled and reason != .failed;
        const keep_len: u32 = if (keep_prefix) blk: {
            const prompt_len: u32 = @intCast(lane.req.prompt.len);
            const committed_emitted: u32 = if (lane.req.loop_trim_start < std.math.maxInt(u64))
                @min(lane.req.emitted, @as(u32, @intCast(@min(lane.req.loop_trim_start, std.math.maxInt(u32)))))
            else
                lane.req.emitted;
            break :blk @min(lane.kv_len, prompt_len +| committed_emitted);
        } else 0;
        self.vtable.free_slot.?(self.model_handle, lane.slot, keep_len, lane.req.cache.key);
        self.refreshMemorySnapshot();
        const req = lane.req;
        lane.deinit(self.gpa);
        self.inbox.complete(req, reason, verdict);
    }

    /// Runs the trims that are queued now. Those that arrive meanwhile wait for the next loop of the worker, so they
    /// cannot stop the requests.
    fn processPendingTrims(self: *EngineRuntime) void {
        self.inbox.mu.lockUncancelable(io);
        const deferred = self.inbox.deferred_trim_bytes;
        self.inbox.deferred_trim_bytes = 0;
        const last = self.inbox.trim_tail;
        self.inbox.mu.unlock(io);

        if (deferred > 0) {
            if (self.vtable.trim) |f| _ = f(self.model_handle, deferred);
            self.refreshMemorySnapshot();
        }
        if (last == null) return;
        while (true) {
            self.inbox.mu.lockUncancelable(io);
            const req = self.inbox.popTrimLocked();
            self.inbox.mu.unlock(io);
            const t = req orelse return;

            const freed: u64 = if (self.vtable.trim) |f| f(self.model_handle, t.want_bytes) else 0;
            self.refreshMemorySnapshot();

            self.inbox.mu.lockUncancelable(io);
            t.freed_bytes = freed;
            t.done = true;
            self.inbox.trim_cond.broadcast(io);
            self.inbox.mu.unlock(io);
            // `t` is gone now: the thread that waited for it can go on.
            if (t == last) return;
        }
    }

    fn commitTokens(
        self: *EngineRuntime,
        lane: *ActiveLane,
        toks: []const u32,
        lps: []const abi.Logprob,
    ) !?abi.Reason {
        const req = lane.req;
        if (req.isCancelled()) return .cancelled;

        var n = toks.len;
        var hit_eos = false;
        for (toks, 0..) |t, i| {
            if (sampler.isEos(req.eos, t)) {
                n = i;
                hit_eos = true;
                break;
            }
        }

        const room: usize = req.max_tokens - req.emitted;
        if (n > room) {
            n = room;
            hit_eos = false;
        }

        var hit_loop = false;
        if (n > 0) {
            for (toks[0..n]) |t| {
                try lane.history.record(self.gpa, t);
            }
            if (req.loop_cfg.enabled) {
                const det: sampler.RepetitionLoopDetector = .{ .cfg = req.loop_cfg };
                if (det.detect(lane.history.sequence.items)) |m| {
                    req.finish_details = abi.encodeStrTrunc(abi.MAX_FINISH_DETAILS_BYTES, "repetition_loop");
                    req.loop_trim_start = m.trim_start;
                    hit_loop = true;
                }
            }
        }

        var action: abi.Action = .go;
        if (n > 0) {
            var off: usize = 0;
            while (off < n) {
                const chunk_n = @min(n - off, abi.MAX_EVENT_TOKENS);
                var ev: abi.Event = .{ .kind = .tokens };
                ev.setTokens(toks[off .. off + chunk_n]);
                if (req.logprobs > 0 and lps.len >= off + chunk_n) {
                    ev.setLogprobs(lps[off .. off + chunk_n]);
                }
                action = req.sink.event(req.sink.ctx, req.id, &ev);
                req.emitted += @intCast(chunk_n);
                lane.last_token = toks[off + chunk_n - 1];
                off += chunk_n;
                if (action == .stop) break;
            }
        }

        if (hit_eos or hit_loop or action == .stop) return .stop;
        if (req.emitted >= req.max_tokens) return .length;
        return null;
    }

    fn workerMain(self: *EngineRuntime, bufs: *WorkerBuffers) void {
        defer self.inbox.markWorkerExited();

        const max_conc: usize = self.max_concurrent;

        var lanes: std.ArrayListUnmanaged(ActiveLane) = .empty;
        defer {
            while (lanes.items.len > 0) {
                self.finishLane(&lanes, lanes.items.len - 1, .cancelled, .{});
            }
            lanes.deinit(self.gpa);
        }

        var scratch: sampler.SamplerScratch = .{};
        defer scratch.deinit(self.gpa);

        while (true) {
            // 0. Run any queued trim requests on the worker thread (T01).
            self.processPendingTrims();

            // 1. Admit waiting requests into free lanes (block only when idle).
            while (lanes.items.len < max_conc) {
                const req = self.inbox.nextWaiting(lanes.items.len == 0) orelse break;
                self.admitRequest(&lanes, req);
            }

            if (lanes.items.len == 0) {
                if (self.inbox.hasPendingTrims()) continue;
                if (self.inbox.isClosingAndDrained()) return;
                continue;
            }

            // 2. Prompt cancellation sweep across active lanes.
            var ci: usize = 0;
            while (ci < lanes.items.len) {
                if (lanes.items[ci].req.isCancelled()) {
                    self.finishLane(&lanes, ci, .cancelled, .{});
                } else {
                    ci += 1;
                }
            }
            if (lanes.items.len == 0) continue;

            // 3. Advance one chunk of prefill for each prefilling lane.
            var pi: usize = 0;
            while (pi < lanes.items.len) {
                if (lanes.items[pi].phase != .prefilling) {
                    pi += 1;
                    continue;
                }
                const ended = self.stepPrefillLane(&lanes, pi, bufs.logits_work, bufs.raw_logits_work, bufs.prefill_logits_flat, &scratch);
                if (!ended) pi += 1;
            }
            if (lanes.items.len == 0) continue;

            // 4. Advance decode / speculative verify across all decoding lanes.
            self.stepDecodeLanes(
                &lanes,
                bufs.batch_slots,
                bufs.batch_tokens,
                bufs.batch_lane_idx,
                bufs.batch_logits_flat,
                bufs.finish_idx_buf,
                bufs.finish_reason_buf,
                bufs.finish_verdict_buf,
                bufs.raw_logits_work,
                bufs.verify_logits_flat,
                &scratch,
            );
        }
    }

    fn admitRequest(self: *EngineRuntime, lanes: *std.ArrayListUnmanaged(ActiveLane), req: *Req) void {
        if (req.isCancelled()) {
            self.inbox.complete(req, .cancelled, .{});
            return;
        }

        var slot: u64 = 0;
        var cached: u32 = 0;
        var cache_hint = req.cache;
        if (req.prompt_logprobs) {
            cache_hint.cold = true;
            cache_hint.keep = false;
        }
        const alloc_v = abi.Verdict.accept(self.vtable.alloc_slot.?(
            self.model_handle,
            req.id,
            abi.span(u32, req.prompt),
            &cache_hint,
            &slot,
            &cached,
        ));
        if (!alloc_v.isOk()) {
            self.inbox.complete(req, .failed, alloc_v);
            return;
        }
        if (req.prompt_logprobs and cached != 0) {
            self.vtable.free_slot.?(self.model_handle, slot, 0, req.cache.key);
            self.refreshMemorySnapshot();
            self.inbox.complete(req, .failed, abi.Verdict.refuse(.failed, "prompt_logprobs requires uncached prefill"));
            return;
        }

        const prompt_len: u32 = @intCast(req.prompt.len);
        var eff_cached = @min(cached, prompt_len);
        const max_restore = quickcache.maxRestoreTokens(prompt_len);
        if (eff_cached > max_restore) {
            eff_cached = max_restore;
            const rw_v = abi.Verdict.accept(self.vtable.rewind_slot.?(self.model_handle, slot, eff_cached));
            if (!rw_v.isOk()) {
                self.vtable.free_slot.?(self.model_handle, slot, 0, req.cache.key);
                self.refreshMemorySnapshot();
                self.inbox.complete(req, .failed, rw_v);
                return;
            }
        }

        const dump_active = (self.prompt_logits_dump_path != null and req.prompt_logprobs);
        var dump_start_size: u64 = 0;
        if (dump_active) {
            if (self.dump_poisoned) {
                self.vtable.free_slot.?(self.model_handle, slot, 0, req.cache.key);
                self.refreshMemorySnapshot();
                self.inbox.complete(req, .failed, abi.Verdict.refuse(.failed, "prompt_logits_dump poisoned by prior rollback failure"));
                return;
            }
            dump_start_size = logits_dump.currentSize(self.gpa, self.prompt_logits_dump_path.?) catch {
                self.vtable.free_slot.?(self.model_handle, slot, 0, req.cache.key);
                self.refreshMemorySnapshot();
                self.inbox.complete(req, .failed, abi.Verdict.refuse(.failed, "failed inspecting prompt logits dump file"));
                return;
            };
        }

        const top_buf: []abi.Bias = if (req.logprobs > 0)
            self.gpa.alloc(abi.Bias, @min(@as(usize, req.logprobs), abi.MAX_TOP_LOGPROBS)) catch {
                self.vtable.free_slot.?(self.model_handle, slot, 0, req.cache.key);
                self.refreshMemorySnapshot();
                self.inbox.complete(req, .failed, abi.Verdict.refuse(.failed, "out of memory"));
                return;
            }
        else
            &.{};

        var prefill_scratch_max_rows: u32 = 0;
        const prefill_logits_scratch: []f32 = if (req.prompt_logprobs and !dump_active) blk_pl: {
            const row_bytes = std.math.mul(usize, @as(usize, self.vocab_size), @sizeOf(f32)) catch {
                if (top_buf.len > 0) self.gpa.free(top_buf);
                self.vtable.free_slot.?(self.model_handle, slot, 0, req.cache.key);
                self.refreshMemorySnapshot();
                self.inbox.complete(req, .failed, abi.Verdict.refuse(.failed, "prefill logits buffer overflow"));
                return;
            };
            const cap_rows_usize: usize = @max(@as(usize, 1), MAX_PROMPT_LOGPROBS_SCRATCH_BYTES / @max(row_bytes, 1));
            const cap_rows: u32 = @intCast(@min(cap_rows_usize, std.math.maxInt(u32)));
            const eff_max_rows: u32 = @min(self.prefill_chunk_size, cap_rows);
            prefill_scratch_max_rows = eff_max_rows;
            const need_rows: usize = @min(prompt_len, eff_max_rows);
            const need_elems = std.math.mul(usize, need_rows, @as(usize, self.vocab_size)) catch {
                if (top_buf.len > 0) self.gpa.free(top_buf);
                self.vtable.free_slot.?(self.model_handle, slot, 0, req.cache.key);
                self.refreshMemorySnapshot();
                self.inbox.complete(req, .failed, abi.Verdict.refuse(.failed, "prefill logits buffer overflow"));
                return;
            };
            break :blk_pl self.gpa.alloc(f32, need_elems) catch {
                if (top_buf.len > 0) self.gpa.free(top_buf);
                self.vtable.free_slot.?(self.model_handle, slot, 0, req.cache.key);
                self.refreshMemorySnapshot();
                self.inbox.complete(req, .failed, abi.Verdict.refuse(.failed, "out of memory"));
                return;
            };
        } else &.{};

        const todo = prompt_len - eff_cached;
        var lane: ActiveLane = .{
            .req = req,
            .slot = slot,
            .cached = eff_cached,
            .prefill_pos = eff_cached,
            .kv_len = eff_cached,
            .phase = .prefilling,
            .rng = sampler.Philox4x32.init(req.effectiveSeed()),
            .top_buf = top_buf,
            .progress_todo = todo,
            .dump_active = dump_active,
            .dump_start_size = dump_start_size,
            .prefill_logits_scratch = prefill_logits_scratch,
            .prefill_scratch_max_rows = prefill_scratch_max_rows,
            .tool_gate_armed = req.tool_gate_opener.len > 0 and req.tool_gate_think_end == abi.no_token,
        };
        if (todo > 0) {
            self.reportProgress(.prefill_todo, @intCast(todo));
        }

        lanes.append(self.gpa, lane) catch {
            self.clearLaneProgress(&lane);
            lane.deinit(self.gpa);
            self.vtable.free_slot.?(self.model_handle, slot, 0, req.cache.key);
            self.refreshMemorySnapshot();
            self.inbox.complete(req, .failed, abi.Verdict.refuse(.failed, "out of memory"));
            return;
        };
        self.refreshMemorySnapshot();
    }

    /// Runs one prefill chunk for `lanes.items[idx]`. Returns `true` if the lane was removed.
    fn stepPrefillLane(
        self: *EngineRuntime,
        lanes: *std.ArrayListUnmanaged(ActiveLane),
        idx: usize,
        logits_work: []f32,
        raw_logits_work: []f32,
        prefill_logits_flat: []f32,
        scratch: *sampler.SamplerScratch,
    ) bool {
        const lane = &lanes.items[idx];
        const req = lane.req;
        if (req.isCancelled()) {
            self.finishLane(lanes, idx, .cancelled, .{});
            return true;
        }

        const prompt_len: u32 = @intCast(req.prompt.len);
        const start = lane.prefill_pos;
        const rem = prompt_len - start;
        const row_cap: u32 = if (lane.prefill_scratch_max_rows > 0)
            @min(self.prefill_chunk_size, lane.prefill_scratch_max_rows)
        else
            self.prefill_chunk_size;
        const step_len: u32 = @min(rem, row_cap);
        const is_last = (start + step_len) >= prompt_len;
        const chunk = req.prompt[start .. start + step_len];

        const all_rows_active = req.prompt_logprobs;
        const dump_active = (self.prompt_logits_dump_path != null and req.prompt_logprobs);
        var logits_written: usize = 0;
        var trailing_plp: [abi.MAX_EVENT_TOKENS]abi.Logprob = undefined;
        var trailing_plp_len: usize = 0;

        if (all_rows_active) {
            const all_rows_buf = if (dump_active) prefill_logits_flat else lane.prefill_logits_scratch;
            const want_elems = std.math.mul(usize, @as(usize, step_len), @as(usize, self.vocab_size)) catch {
                self.finishLane(lanes, idx, .failed, abi.Verdict.refuse(.failed, "prefill logits buffer overflow"));
                return true;
            };
            if (want_elems > all_rows_buf.len) {
                self.finishLane(lanes, idx, .failed, abi.Verdict.refuse(.failed, "prefill logits buffer too small"));
                return true;
            }
            const pv = abi.Verdict.accept(self.vtable.prefill.?(
                self.model_handle,
                lane.slot,
                abi.span(u32, chunk),
                start,
                is_last,
                all_rows_buf.ptr,
                want_elems,
                &logits_written,
            ));
            if (!pv.isOk()) {
                self.finishLane(lanes, idx, .failed, pv);
                return true;
            }
            if (logits_written != want_elems) {
                var msg_buf: [256]u8 = undefined;
                const eng_name = self.name_buf[0..self.name_len];
                const mode_name: []const u8 = if (dump_active) "prompt_logits_dump" else "prompt_logprobs";
                const msg = if (logits_written == self.vocab_size or logits_written == 0)
                    std.fmt.bufPrint(
                        &msg_buf,
                        "engine '{s}' prefill returns only the last row (got {d} floats, need {d} for {d} chunk tokens); {s} requires all-rows prefill",
                        .{ eng_name, logits_written, want_elems, step_len, mode_name },
                    ) catch "engine prefill returns only the last row; prompt_logprobs requires all-rows prefill"
                else
                    std.fmt.bufPrint(
                        &msg_buf,
                        "engine '{s}' prefill returned {d} floats (need {d} for {d} chunk tokens); {s} requires all-rows prefill",
                        .{ eng_name, logits_written, want_elems, step_len, mode_name },
                    ) catch "engine prefill did not return all chunk logit rows";
                self.finishLane(lanes, idx, .failed, abi.Verdict.named(.failed, msg));
                return true;
            }
            if (dump_active) {
                _ = logits_dump.appendPrefillChunk(
                    self.gpa,
                    self.prompt_logits_dump_path.?,
                    prompt_len,
                    start,
                    step_len,
                    self.vocab_size,
                    all_rows_buf[0..want_elems],
                ) catch {
                    self.finishLane(lanes, idx, .failed, abi.Verdict.refuse(.failed, "failed writing prompt logits dump"));
                    return true;
                };
            }

            // Compute prompt-token logprobs for every position in this chunk that predicts a next
            // prompt token (`pos + 1 < prompt_len`). Flush full chunks of `MAX_EVENT_TOKENS` via
            // `.prefilled` events (`prompt_tokens = 0`); trailing entries on the final chunk ride
            // on the terminal `.prefilled` event below.
            const vocab: usize = self.vocab_size;
            for (0..step_len) |j| {
                const pos: u32 = start + @as(u32, @intCast(j));
                if (pos + 1 >= prompt_len) break;
                const row_j = all_rows_buf[j * vocab .. (j + 1) * vocab];
                const target_tok = req.prompt[pos + 1];
                trailing_plp[trailing_plp_len] = sampler.computeLogprob(row_j, target_tok, lane.top_buf);
                trailing_plp_len += 1;
                if (trailing_plp_len == abi.MAX_EVENT_TOKENS) {
                    var chunk_ev: abi.Event = .{
                        .kind = .prefilled,
                        .cached = lane.cached,
                        .prompt_tokens = 0,
                    };
                    chunk_ev.setLogprobs(trailing_plp[0..trailing_plp_len]);
                    trailing_plp_len = 0;
                    if (req.sink.event(req.sink.ctx, req.id, &chunk_ev) == .stop) {
                        self.finishLane(lanes, idx, .stop, .{});
                        return true;
                    }
                }
            }

            if (is_last) {
                if (dump_active) lane.dump_complete = true;
                const last_off = (@as(usize, step_len) - 1) * vocab;
                @memcpy(logits_work[0..vocab], all_rows_buf[last_off .. last_off + vocab]);
                logits_written = vocab;
                if (lane.prefill_logits_scratch.len > 0) {
                    self.gpa.free(lane.prefill_logits_scratch);
                    lane.prefill_logits_scratch = &.{};
                }
            } else if (trailing_plp_len > 0) {
                var chunk_ev: abi.Event = .{
                    .kind = .prefilled,
                    .cached = lane.cached,
                    .prompt_tokens = 0,
                };
                chunk_ev.setLogprobs(trailing_plp[0..trailing_plp_len]);
                trailing_plp_len = 0;
                if (req.sink.event(req.sink.ctx, req.id, &chunk_ev) == .stop) {
                    self.finishLane(lanes, idx, .stop, .{});
                    return true;
                }
            }
        } else {
            const pv = abi.Verdict.accept(self.vtable.prefill.?(
                self.model_handle,
                lane.slot,
                abi.span(u32, chunk),
                start,
                is_last,
                if (is_last) logits_work.ptr else null,
                if (is_last) logits_work.len else 0,
                &logits_written,
            ));
            if (!pv.isOk()) {
                self.finishLane(lanes, idx, .failed, pv);
                return true;
            }
        }

        lane.prefill_pos = start + step_len;
        lane.kv_len = lane.prefill_pos;
        lane.progress_done += step_len;
        self.refreshMemorySnapshot();
        self.reportProgress(.prefill_done, @intCast(step_len));

        if (!is_last) return false;

        // Prefill finished.
        self.clearLaneProgress(lane);
        if (req.isCancelled()) {
            self.finishLane(lanes, idx, .cancelled, .{});
            return true;
        }

        req.prefill_end_ns = nowNs();
        req.stats.prefill_ns = req.prefill_end_ns -| req.t0_ns;
        req.did_prefill = true;

        var pre_ev: abi.Event = .{
            .kind = .prefilled,
            .cached = lane.cached,
            .prompt_tokens = prompt_len,
        };
        if (trailing_plp_len > 0) {
            pre_ev.setLogprobs(trailing_plp[0..trailing_plp_len]);
        }
        if (req.sink.event(req.sink.ctx, req.id, &pre_ev) == .stop) {
            self.finishLane(lanes, idx, .stop, .{});
            return true;
        }
        if (req.max_tokens == 0) {
            self.finishLane(lanes, idx, .length, .{});
            return true;
        }

        // Verify copy-out logit count before sampling.
        pb.acceptLen(self.vocab_size, logits_written) catch {
            self.finishLane(lanes, idx, .failed, abi.Verdict.refuse(.failed, "invalid prefill logits"));
            return true;
        };
        const row = logits_work[0..self.vocab_size];

        const shaped = sampler.hasShaping(req.sampling);
        const lp_src: []const f32 = if (req.logprobs > 0 and shaped) blk: {
            @memcpy(raw_logits_work[0..row.len], row);
            break :blk raw_logits_work[0..row.len];
        } else row;

        const tok = if (lane.nextForcedToolToken()) |forced_tok|
            forced_tok
        else blk: {
            const sampled = sampler.sampleShaped(self.gpa, row, req.sampling, &lane.history, &lane.rng, scratch) catch {
                self.finishLane(lanes, idx, .failed, abi.Verdict.refuse(.failed, "sampling failed"));
                return true;
            };
            lane.observeToolGateToken(sampled);
            break :blk sampled;
        };

        var lp_arr: [1]abi.Logprob = undefined;
        const lps: []const abi.Logprob = if (req.logprobs > 0) blk: {
            lp_arr[0] = sampler.computeLogprob(lp_src, tok, lane.top_buf);
            break :blk &lp_arr;
        } else &.{};

        req.stats.rounds += 1;
        const maybe_reason = self.commitTokens(lane, &.{tok}, lps) catch {
            self.finishLane(lanes, idx, .failed, abi.Verdict.refuse(.failed, "out of memory"));
            return true;
        };
        if (maybe_reason) |reason| {
            self.finishLane(lanes, idx, reason, .{});
            return true;
        }

        lane.phase = .decoding;
        return false;
    }

    fn stepDecodeLanes(
        self: *EngineRuntime,
        lanes: *std.ArrayListUnmanaged(ActiveLane),
        batch_slots: []u64,
        batch_tokens: []u32,
        batch_lane_idx: []usize,
        batch_logits_flat: []f32,
        to_finish_idx: []usize,
        to_finish_reason: []abi.Reason,
        to_finish_verdict: []abi.Verdict,
        raw_logits_work: []f32,
        verify_logits_flat: []f32,
        scratch: *sampler.SamplerScratch,
    ) void {
        var b: usize = 0;
        for (lanes.items, 0..) |lane, i| {
            if (lane.phase == .decoding) {
                batch_lane_idx[b] = i;
                batch_slots[b] = lane.slot;
                batch_tokens[b] = lane.last_token;
                b += 1;
            }
        }
        if (b == 0) return;

        // Speculative draft/verify fast path for a solo eligible decoding lane.
        if (b == 1 and self.max_draft_tokens > 0 and verify_logits_flat.len > 0) {
            const idx = batch_lane_idx[0];
            const lane = &lanes.items[idx];
            const req = lane.req;
            const rem = req.max_tokens - req.emitted;
            // Pause speculative drafting strictly while forcing the tool opener tokens;
            // drafting resumes immediately on the next step once the opener completes.
            if (!req.no_drafts and req.logprobs == 0 and rem > 1 and !lane.isForcingToolOpener()) {
                if (self.applyVerdict(lanes, idx, rem, verify_logits_flat, scratch)) {
                    return;
                }
            }
        }

        // Standard continuous-batched decode across all `b` decoding lanes (copy-out f32).
        const vocab: usize = self.vocab_size;
        const expected_floats = b * vocab;
        var written_floats: usize = 0;
        const dv = abi.Verdict.accept(self.vtable.decode_step.?(
            self.model_handle,
            abi.span(u64, batch_slots[0..b]),
            abi.span(u32, batch_tokens[0..b]),
            batch_logits_flat.ptr,
            expected_floats,
            &written_floats,
        ));
        if (!dv.isOk()) {
            var k = b;
            while (k > 0) {
                k -= 1;
                self.finishLane(lanes, batch_lane_idx[k], .failed, dv);
            }
            return;
        }
        self.refreshMemorySnapshot();

        pb.acceptLen(expected_floats, written_floats) catch {
            var k = b;
            while (k > 0) {
                k -= 1;
                self.finishLane(lanes, batch_lane_idx[k], .failed, abi.Verdict.refuse(.failed, "invalid decode logits"));
            }
            return;
        };

        // Sample & commit each lane in deterministic forward order, then remove finished lanes in reverse.
        var n_finish: usize = 0;

        for (0..b) |bi| {
            const idx = batch_lane_idx[bi];
            const lane = &lanes.items[idx];
            const req = lane.req;
            lane.kv_len += 1;
            req.stats.rounds += 1;

            if (req.isCancelled()) {
                to_finish_idx[n_finish] = idx;
                to_finish_reason[n_finish] = .cancelled;
                to_finish_verdict[n_finish] = .{};
                n_finish += 1;
                continue;
            }

            const row = batch_logits_flat[bi * vocab .. (bi + 1) * vocab];

            const shaped = sampler.hasShaping(req.sampling);
            const lp_src: []const f32 = if (req.logprobs > 0 and shaped) blk: {
                @memcpy(raw_logits_work[0..row.len], row);
                break :blk raw_logits_work[0..row.len];
            } else row;

            const tok = if (lane.nextForcedToolToken()) |forced_tok|
                forced_tok
            else blk: {
                const sampled = sampler.sampleShaped(self.gpa, row, req.sampling, &lane.history, &lane.rng, scratch) catch {
                    to_finish_idx[n_finish] = idx;
                    to_finish_reason[n_finish] = .failed;
                    to_finish_verdict[n_finish] = abi.Verdict.refuse(.failed, "sampling failed");
                    n_finish += 1;
                    continue;
                };
                lane.observeToolGateToken(sampled);
                break :blk sampled;
            };

            var lp_arr: [1]abi.Logprob = undefined;
            const lps: []const abi.Logprob = if (req.logprobs > 0) blk: {
                lp_arr[0] = sampler.computeLogprob(lp_src, tok, lane.top_buf);
                break :blk &lp_arr;
            } else &.{};

            const maybe_reason = self.commitTokens(lane, &.{tok}, lps) catch {
                to_finish_idx[n_finish] = idx;
                to_finish_reason[n_finish] = .failed;
                to_finish_verdict[n_finish] = abi.Verdict.refuse(.failed, "out of memory");
                n_finish += 1;
                continue;
            };
            if (maybe_reason) |reason| {
                to_finish_idx[n_finish] = idx;
                to_finish_reason[n_finish] = reason;
                to_finish_verdict[n_finish] = .{};
                n_finish += 1;
            }
        }

        // Remove finished lanes in descending index order so indices remain exact.
        var fi = n_finish;
        while (fi > 0) {
            fi -= 1;
            self.finishLane(lanes, to_finish_idx[fi], to_finish_reason[fi], to_finish_verdict[fi]);
        }
    }

    /// Runs one speculative draft+verify round on `lanes.items[idx]` and commits its verdict
    /// (renamed from `trySpeculativeRound`; returns `true` if handled including completion/failure,
    /// `false` to fall back to plain decode).
    fn applyVerdict(
        self: *EngineRuntime,
        lanes: *std.ArrayListUnmanaged(ActiveLane),
        idx: usize,
        remaining_tokens: u32,
        verify_logits_flat: []f32,
        scratch: *sampler.SamplerScratch,
    ) bool {
        const draft_fn = self.vtable.draft_step orelse return false;
        const verify_fn = self.vtable.verify_step orelse return false;

        const lane = &lanes.items[idx];
        const req = lane.req;

        const draft_budget: u32 = @min(self.max_draft_tokens, remaining_tokens - 1);
        if (draft_budget == 0) return false;

        var draft_toks: [max_draft_cap]u32 = undefined;
        // Ranking metadata buffer passed to v1 `draft_step` (never read by the verifier).
        var draft_rank_meta: [max_draft_cap]f32 = @splat(-1.0);
        var n_draft: u32 = 0;

        const dv = draft_fn(
            self.model_handle,
            lane.slot,
            lane.last_token,
            draft_budget,
            &draft_toks,
            &draft_rank_meta,
            &n_draft,
        );
        if (!dv.isOk()) {
            self.finishLane(lanes, idx, .failed, dv);
            return true;
        }
        const k: usize = @min(n_draft, draft_budget);
        if (k == 0) return false;

        const vocab: usize = self.vocab_size;
        const expected_floats = (k + 1) * vocab;
        var written_floats: usize = 0;
        const vv = verify_fn(
            self.model_handle,
            lane.slot,
            lane.last_token,
            abi.span(u32, draft_toks[0..k]),
            verify_logits_flat.ptr,
            expected_floats,
            &written_floats,
        );
        if (!vv.isOk()) {
            self.finishLane(lanes, idx, .failed, vv);
            return true;
        }
        pb.acceptLen(expected_floats, written_floats) catch {
            self.finishLane(lanes, idx, .failed, abi.Verdict.refuse(.failed, "invalid verify logits"));
            return true;
        };

        var row_slices: [max_draft_cap + 1][]f32 = undefined;
        for (0..k + 1) |ri| {
            row_slices[ri] = verify_logits_flat[ri * vocab .. (ri + 1) * vocab];
        }

        // Sample-and-compare verification via `sampler.sampleShaped`: reads no draft probabilities.
        var out_toks: [max_draft_cap + 1]u32 = undefined;
        const outcome = sampler.verifySpeculative(
            self.gpa,
            draft_toks[0..k],
            row_slices[0 .. k + 1],
            req.sampling,
            &lane.history,
            &lane.rng,
            scratch,
            &out_toks,
            lane.awaitedThinkEnd(),
        ) catch {
            self.finishLane(lanes, idx, .failed, abi.Verdict.refuse(.failed, "speculative verify failed"));
            return true;
        };
        // An awaited `think_end` ends the round, so it can only be the last token.
        lane.observeToolGateToken(out_toks[outcome.emitted - 1]);

        // Rewind KV cache if any draft token was rejected or the round ended at `think_end`.
        const new_kv_len: u32 = lane.kv_len + @as(u32, @intCast(outcome.emitted));
        if (outcome.emitted < k + 1) {
            const rw_v = abi.Verdict.accept(self.vtable.rewind_slot.?(self.model_handle, lane.slot, new_kv_len));
            if (!rw_v.isOk()) {
                self.finishLane(lanes, idx, .failed, rw_v);
                return true;
            }
        }
        lane.kv_len = new_kv_len;
        self.refreshMemorySnapshot();

        req.stats.rounds += 1;
        req.stats.drafted += k;
        req.stats.accepted += outcome.accepted;
        req.stats.spec_mode = abi.encodeStrTrunc(abi.MAX_SPEC_MODE_BYTES, SPEC_MODE);

        const maybe_reason = self.commitTokens(lane, out_toks[0..outcome.emitted], &.{}) catch {
            self.finishLane(lanes, idx, .failed, abi.Verdict.refuse(.failed, "out of memory"));
            return true;
        };
        if (maybe_reason) |reason| {
            self.finishLane(lanes, idx, reason, .{});
        }
        return true;
    }
};

// ── C-ABI `qs_engine_plugin_init_v2` Dispatch Table ──────────────────────────

const EngineHandles = @import("engine_handles.zig").EngineHandles(EngineRuntime, &g_model_slot, io);

fn cProbe(model_dir: abi.Str, config_json: abi.Str, out: *abi.Verdict) callconv(.c) bool {
    return mv.global_registry.findForProbe(model_dir, config_json, out) != null;
}

fn cLoadBytes(o: *const abi.Open, bytes: *u64) callconv(.c) abi.Verdict {
    const json_v = EngineRuntime.validateOpenJsonFields(o);
    if (!json_v.isOk()) return json_v;
    var v: abi.Verdict = .{};
    const vt = mv.global_registry.findForProbe(o.model_dir, o.config_json, &v) orelse return abi.Verdict.accept(v);
    return abi.Verdict.accept(vt.load_bytes.?(o, bytes));
}

fn cContextFor(o: *const abi.Open, out: *u32) callconv(.c) abi.Verdict {
    const json_v = EngineRuntime.validateOpenJsonFields(o);
    if (!json_v.isOk()) return json_v;
    var v: abi.Verdict = .{};
    const vt = mv.global_registry.findForProbe(o.model_dir, o.config_json, &v) orelse {
        out.* = quickplan.contextLength(o.context, 0);
        return abi.Verdict.ok;
    };
    if (vt.context_for) |cf| return abi.Verdict.accept(cf(o, out));
    // This model names no maximum before it is open.
    out.* = quickplan.contextLength(o.context, 0);
    return abi.Verdict.ok;
}

fn cOpen(o: *const abi.Open, info: *abi.Info, out: *abi.Verdict) callconv(.c) ?*anyopaque {
    const vt = mv.global_registry.findForProbe(o.model_dir, o.config_json, out) orelse return null;
    const rt = EngineRuntime.openWithVtable(std.heap.smp_allocator, vt, o, info, out) orelse return null;
    return EngineHandles.register(rt) catch {
        rt.close();
        out.* = abi.Verdict.refuse(.failed, "out of memory");
        return null;
    };
}

fn cClose(e: *anyopaque) callconv(.c) void {
    EngineHandles.closeHandle(e);
}

fn cSubmit(e: *anyopaque, id: u64, r: *const abi.Request, sink: abi.Sink) callconv(.c) abi.Verdict {
    const rt = EngineHandles.acquireLive(e) orelse return abi.Verdict.refuse(.failed, "the engine is closed");
    defer EngineHandles.releaseLive(rt);
    return rt.submit(id, r, sink);
}

fn cCancel(e: *anyopaque, id: u64) callconv(.c) void {
    EngineHandles.cancel(e, id);
}

fn cStatus(e: *anyopaque, out: *abi.Status) callconv(.c) void {
    const rt = EngineHandles.acquireLive(e) orelse {
        out.* = .{};
        return;
    };
    defer EngineHandles.releaseLive(rt);
    rt.status(out);
}

fn cMemory(e: *anyopaque, out: *abi.Memory) callconv(.c) void {
    const rt = EngineHandles.acquireLive(e) orelse {
        out.* = .{};
        return;
    };
    defer EngineHandles.releaseLive(rt);
    rt.memory(out);
}

fn cReportJson(e: *anyopaque, what: abi.Report, out_buf: ?[*]u8, cap: usize) callconv(.c) usize {
    const rt = EngineHandles.acquireLive(e) orelse return 0;
    defer EngineHandles.releaseLive(rt);
    return rt.reportJson(what, out_buf, cap);
}

fn cTrim(e: *anyopaque, want_bytes: u64) callconv(.c) u64 {
    const rt = EngineHandles.acquireLive(e) orelse return 0;
    defer EngineHandles.releaseLive(rt);
    return rt.trim(want_bytes);
}

fn cTokenize(e: *anyopaque, text: abi.Str, specials: bool, out: [*]u32, cap: usize) callconv(.c) usize {
    const rt = EngineHandles.acquireLive(e) orelse return 0;
    defer EngineHandles.releaseLive(rt);
    return rt.tokenize(text, specials, out, cap);
}

fn cTokenBytes(e: *anyopaque, token: u32, out_buf: ?[*]u8, cap: usize) callconv(.c) usize {
    const rt = EngineHandles.acquireLive(e) orelse return 0;
    defer EngineHandles.releaseLive(rt);
    return rt.tokenBytes(token, out_buf, cap);
}

fn cChatTemplate(e: *anyopaque, out_buf: ?[*]u8, cap: usize) callconv(.c) usize {
    const rt = EngineHandles.acquireLive(e) orelse return 0;
    defer EngineHandles.releaseLive(rt);
    return rt.chatTemplate(out_buf, cap);
}

pub fn makeEngineTable() abi.Engine {
    return .{
        .probe = cProbe,
        .load_bytes = cLoadBytes,
        .open = cOpen,
        .close = cClose,
        .submit = cSubmit,
        .cancel = cCancel,
        .step = null, // own_thread engine
        .status = cStatus,
        .memory = cMemory,
        .report_json = cReportJson,
        .trim = cTrim,
        .media_rows = null,
        .embed = null,
        .decide = null,
        .tokenize = cTokenize,
        .token_bytes = cTokenBytes,
        .chat_template = cChatTemplate,
        .render = null,
        .context_for = cContextFor,
    };
}

test "quickengine: EngineHandles.closeHandle frees prompt_logits_dump_path and eos_owned without leak" {
    const DummyModel = struct {
        var instance: u8 = 0;

        fn probe(_: abi.Str, _: abi.Str, out: *abi.Verdict) callconv(.c) bool {
            out.* = abi.Verdict.ok;
            return true;
        }
        fn loadBytes(_: *const abi.Open, bytes: *u64) callconv(.c) abi.Verdict {
            bytes.* = 4096;
            return abi.Verdict.ok;
        }
        fn open(_: *const abi.Open, out_info: *mv.QsModelInfo, out_v: *abi.Verdict) callconv(.c) ?*anyopaque {
            out_info.* = .{
                .vocab_size = 8,
                .context_window = 64,
                .max_concurrent = 1,
                .prefill_chunk_size = 4,
                .name = mv.QsModelVtable.encodeName("close-handle-leak-dummy"),
                .version = mv.QsModelVtable.encodeVersion("1.0.0"),
            };
            out_info.setEos(&[_]u32{7});
            out_v.* = abi.Verdict.ok;
            return &instance;
        }
        fn close(_: *anyopaque) callconv(.c) void {}
        fn allocSlot(_: *anyopaque, _: u64, _: abi.Span(u32), _: *const abi.CacheHint, out_slot: *u64, out_cached: *u32) callconv(.c) abi.Verdict {
            out_slot.* = 1;
            out_cached.* = 0;
            return abi.Verdict.ok;
        }
        fn freeSlot(_: *anyopaque, _: u64, _: u32, _: u64) callconv(.c) void {}
        fn rewindSlot(_: *anyopaque, _: u64, _: u32) callconv(.c) abi.Verdict {
            return abi.Verdict.ok;
        }
        fn prefill(_: *anyopaque, _: u64, _: abi.Span(u32), _: u32, _: bool, _: ?[*]f32, _: usize, out_len: *usize) callconv(.c) abi.Verdict {
            out_len.* = 0;
            return abi.Verdict.ok;
        }
        fn decodeStep(_: *anyopaque, _: abi.Span(u64), _: abi.Span(u32), _: [*]f32, _: usize, out_len: *usize) callconv(.c) abi.Verdict {
            out_len.* = 0;
            return abi.Verdict.ok;
        }
        fn memoryStats(_: *anyopaque, out: *abi.Memory) callconv(.c) void {
            out.* = .{};
        }
        fn vtable() mv.QsModelVtable {
            return .{
                .name = mv.QsModelVtable.encodeName("close-handle-leak-dummy"),
                .model_version = mv.QsModelVtable.encodeVersion("1.0.0"),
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

    const a = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const dump_path = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}/close_handle_dump.bin", .{&tmp.sub_path});
    defer a.free(dump_path);
    const opts_json = try std.fmt.allocPrint(a, "{{\"prompt_logits_dump\":\"{s}\"}}", .{dump_path});
    defer a.free(opts_json);

    const NoopHost = struct {
        fn log(_: *anyopaque, _: *const abi.LogMsg) callconv(.c) void {}
        fn wake(_: *anyopaque) callconv(.c) void {}
    };
    var host_ctx: u8 = 0;
    const host: abi.Host = .{
        .ctx = &host_ctx,
        .log = NoopHost.log,
        .wake = NoopHost.wake,
    };
    const o: abi.Open = .{
        .model_dir = abi.Str.of("dummy://close-handle-leak"),
        .model_type = .{},
        .config_json = .{},
        .context = 64,
        .max_concurrent = 1,
        .memory_budget = 0,
        .settings_json = .{},
        .options_json = abi.Str.of(opts_json),
        .host = &host,
    };
    var info: abi.Info = undefined;
    var v: abi.Verdict = .{};
    const rt = EngineRuntime.openWithVtable(a, DummyModel.vtable(), &o, &info, &v) orelse return error.OpenFailed;
    const h = try EngineHandles.register(rt);
    // Closing via the C-ABI handle path (`cClose` -> `EngineHandles.closeHandle`) must release
    // `prompt_logits_dump_path` and `eos_owned` allocated with `std.testing.allocator`.
    cClose(h);
}
