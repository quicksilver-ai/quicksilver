//! Comprehensive headless unit & end-to-end contract test suite for `quickengine`.
//!
//! Runs 100% on CPU with a deterministic mock `QsModelVtable` (zero GPU/Metal calls,
//! zero `mlx-serve-kit`, zero `libmlx`).

const std = @import("std");
const fsopen = @import("fsopen");
const qe = @import("quickengine");
const abi = qe.engine_abi;
const mv = qe.model_vtable;
const sampler = qe.sampler;
const runtime = qe.runtime;

// ── Deterministic Mock Model Backend (`QsModelVtable`) ───────────────────────

const MockSlot = struct {
    in_use: bool = false,
    retired: bool = false,
    gen: u32 = 1,
    tokens: [512]u32 = @splat(0),
    len: u32 = 0,
    logits: [MockModel.vocab_size]f32 = @splat(0),
};

const MockModel = struct {
    const vocab_size: usize = 32;
    const max_slots: usize = 8;

    mu: std.Io.Mutex = .init,
    kv_slots: [max_slots]MockSlot = @splat(.{}),
    verify_logits: [runtime.max_draft_cap + 1][vocab_size]f32 = undefined,

    // Prefix cache (single saved sequence for testing cache hits, key-based restore & trim)
    cached_prefix: [512]u32 = @splat(0),
    cached_len: u32 = 0,
    cached_key: u64 = 0,
    cache_bytes: std.atomic.Value(u64) = .init(4096),

    // Configuration knobs
    context_window: u32 = 256,
    max_concurrent: u32 = 4,
    prefill_chunk_size: u32 = 3,
    max_draft_tokens: u32 = 3,
    draft_mismatch_pos: u32 = 2, // intentionally mismatch at draft index 2 to exercise rewind_slot
    cycle_mod: u32 = 0, // if > 0, next token cycles mod `cycle_mod` (for repetition-loop test)
    bias_465_mode: bool = false, // target p=[0.3,0.3,0.4] on {0,1,2}, stochastic draft q=[0.1,0.7,0.2]
    draft_rng: sampler.Philox4x32 = sampler.Philox4x32.init(0x465_E2E1),

    // Thread-ownership & v2 handle verification (asserted in tests)
    owner_tid: std.Thread.Id = undefined,
    cross_thread_violations: std.atomic.Value(u32) = .init(0),
    stale_handle_violations: std.atomic.Value(u32) = .init(0),
    trim_calls: std.atomic.Value(u32) = .init(0),
    trim_on_owner_calls: std.atomic.Value(u32) = .init(0),
    /// Each trim asks for the next one, this many times.
    more_trims: std.atomic.Value(u32) = .init(0),
    more_trims_handle: ?*anyopaque = null,
    /// Each trim takes so long that the thread of the last one can queue the next.
    slow_trims: bool = false,
    last_free_keep_len: std.atomic.Value(u32) = .init(0),
    last_free_slot_len: std.atomic.Value(u32) = .init(0),
    last_free_cache_key: std.atomic.Value(u64) = .init(0),
    high_gen_handles_seen: std.atomic.Value(u32) = .init(0),

    // Mid-step prefill gate (for T01 mid-prefill trim test)
    gate_prefill: std.atomic.Value(bool) = .init(false),
    prefill_entered: std.atomic.Value(bool) = .init(false),
    prefill_release: std.atomic.Value(bool) = .init(false),

    // Telemetry counters
    prefill_calls: std.atomic.Value(u32) = .init(0),
    decode_calls: std.atomic.Value(u32) = .init(0),
    max_batch_seen: std.atomic.Value(u32) = .init(0),
    draft_calls: std.atomic.Value(u32) = .init(0),
    verify_calls: std.atomic.Value(u32) = .init(0),
    rewind_calls: std.atomic.Value(u32) = .init(0),
    live_magic: std.atomic.Value(u64) = .init(live_magic_val),

    // Last opened model pointer (for single-threaded test inspection before close)
    const live_magic_val: u64 = 0xE01A_11CE_CAFE_BEEF;
    var last_opened: std.atomic.Value(?*MockModel) = .init(null);
    var last_close_on_owner: std.atomic.Value(bool) = .init(false);
    var last_total_cross_thread: std.atomic.Value(u32) = .init(0);
    var post_close_hook_calls: std.atomic.Value(u32) = .init(0);

    fn checkOwnerThread(self: *MockModel) void {
        if (std.Thread.getCurrentId() != self.owner_tid) {
            _ = self.cross_thread_violations.fetchAdd(1, .monotonic);
        }
    }

    fn makeHandle(idx: usize, gen: u32) u64 {
        return (@as(u64, gen) << 32) | @as(u64, @intCast(idx));
    }

    fn resolveSlot(self: *MockModel, seq: u64) ?*MockSlot {
        const idx: u32 = @truncate(seq);
        const gen: u32 = @truncate(seq >> 32);
        if (gen > 0) _ = self.high_gen_handles_seen.fetchAdd(1, .monotonic);
        if (idx >= max_slots) {
            _ = self.stale_handle_violations.fetchAdd(1, .monotonic);
            return null;
        }
        const slot = &self.kv_slots[idx];
        if (!slot.in_use or slot.gen != gen) {
            _ = self.stale_handle_violations.fetchAdd(1, .monotonic);
            return null;
        }
        return slot;
    }

    fn fillLogits(self: *const MockModel, prev_tok: u32, out: []f32) void {
        if (self.bias_465_mode) {
            @memset(out, -1e9);
            out[0] = @floatCast(@log(@as(f64, 0.3)));
            out[1] = @floatCast(@log(@as(f64, 0.3)));
            out[2] = @floatCast(@log(@as(f64, 0.4)));
            return;
        }
        const primary: u32 = if (self.cycle_mod > 0)
            (prev_tok + 1) % self.cycle_mod
        else
            (prev_tok + 1) % @as(u32, vocab_size);
        const secondary: u32 = (primary + 3) % @as(u32, vocab_size);
        const tertiary: u32 = (primary + 7) % @as(u32, vocab_size);
        for (out, 0..) |*v, i| {
            const idx: u32 = @intCast(i);
            if (idx == primary) {
                v.* = 4.0;
            } else if (idx == secondary) {
                v.* = 3.2;
            } else if (idx == tertiary) {
                v.* = 2.6;
            } else {
                v.* = -2.0;
            }
        }
    }

    fn cast(raw: *anyopaque) *MockModel {
        return @ptrCast(@alignCast(raw));
    }

    fn probe(model_dir: abi.Str, _: abi.Str, out: *abi.Verdict) callconv(.c) bool {
        const dir = abi.items(u8, model_dir);
        if (std.mem.startsWith(u8, dir, "mock://")) {
            out.* = abi.Verdict.ok;
            return true;
        }
        out.* = abi.Verdict.refuse(.unsupported, "not a mock:// model");
        return false;
    }

    fn loadBytes(_: *const abi.Open, bytes: *u64) callconv(.c) abi.Verdict {
        bytes.* = 16 * 1024 * 1024;
        return abi.Verdict.ok;
    }

    fn contextFor(o: *const abi.Open, out: *u32) callconv(.c) abi.Verdict {
        out.* = if (o.context > 0) o.context else 256;
        return abi.Verdict.ok;
    }

    const default_eos = [_]u32{31};

    fn open(o: *const abi.Open, out_info: *mv.QsModelInfo, out_v: *abi.Verdict) callconv(.c) ?*anyopaque {
        const m = std.heap.smp_allocator.create(MockModel) catch {
            out_v.* = abi.Verdict.refuse(.failed, "out of memory");
            return null;
        };
        m.* = .{};
        m.owner_tid = std.Thread.getCurrentId();
        m.context_window = if (o.context > 0) o.context else 256;
        const dir = abi.items(u8, o.model_dir);
        if (std.mem.eql(u8, dir, "mock://loop")) {
            m.cycle_mod = 3; // emits 1, 2, 0, 1, 2, 0, ...
            m.max_draft_tokens = 0;
        } else if (std.mem.eql(u8, dir, "mock://nodraft")) {
            m.max_draft_tokens = 0;
        } else if (std.mem.eql(u8, dir, "mock://e07")) {
            m.max_draft_tokens = 4;
            m.draft_mismatch_pos = std.math.maxInt(u32); // accept all 4 drafts
        } else if (std.mem.eql(u8, dir, "mock://bias-465")) {
            m.bias_465_mode = true;
            m.max_draft_tokens = 1;
        }
        last_close_on_owner.store(false, .release);
        last_total_cross_thread.store(0, .release);
        last_opened.store(m, .release);

        out_info.* = .{
            .name = mv.QsModelVtable.encodeName("mock-qwen"),
            .version = mv.QsModelVtable.encodeVersion("0.1.0"),
            .vocab_size = vocab_size,
            .context_window = m.context_window,
            .max_concurrent = m.max_concurrent,
            .prefill_chunk_size = m.prefill_chunk_size,
            .max_draft_tokens = m.max_draft_tokens,
            .has_prefix_cache = 1,
            .owns_tokenizer = 0,
            .owns_template = 0,
        };
        out_info.setEos(&default_eos);
        out_v.* = abi.Verdict.ok;
        return @ptrCast(m);
    }

    fn close(raw: *anyopaque) callconv(.c) void {
        const m = cast(raw);
        m.checkOwnerThread();
        m.live_magic.store(0xDEAD_DEAD_DEAD_DEAD, .release);
        last_close_on_owner.store(std.Thread.getCurrentId() == m.owner_tid, .release);
        last_total_cross_thread.store(m.cross_thread_violations.load(.monotonic), .release);
        if (last_opened.load(.acquire) == m) {
            last_opened.store(null, .release);
        }
        std.heap.smp_allocator.destroy(m);
    }

    fn allocSlot(
        raw: *anyopaque,
        _: u64,
        prompt: abi.Span(u32),
        hint: *const abi.CacheHint,
        out_slot: *u64,
        out_cached: *u32,
    ) callconv(.c) abi.Verdict {
        const m = cast(raw);
        m.checkOwnerThread();
        const p = abi.items(u32, prompt);
        for (&m.kv_slots, 0..) |*slot, i| {
            if (!slot.in_use and !slot.retired) {
                slot.in_use = true;
                slot.len = 0;
                var cached: u32 = 0;
                if (!hint.cold and m.cached_len > 0) {
                    if (hint.key != 0 and hint.key == m.cached_key) {
                        // Key-based prefix cache (E07 scenario): restores up to min(cached_len, prompt.len)
                        // without re-checking tokens, relying on exact `keep_len` at free_slot.
                        const lim = @min(@as(usize, m.cached_len), p.len);
                        @memcpy(slot.tokens[0..lim], m.cached_prefix[0..lim]);
                        cached = @intCast(lim);
                        slot.len = cached;
                    } else {
                        const lim = @min(@as(usize, m.cached_len), p.len);
                        var k: usize = 0;
                        while (k < lim and m.cached_prefix[k] == p[k]) : (k += 1) {
                            slot.tokens[k] = p[k];
                        }
                        cached = @intCast(k);
                        slot.len = cached;
                    }
                }
                out_slot.* = makeHandle(i, slot.gen);
                out_cached.* = cached;
                return abi.Verdict.ok;
            }
        }
        return abi.Verdict.refuse(.busy, "no mock slots available");
    }

    fn freeSlot(raw: *anyopaque, seq: u64, keep_len: u32, cache_key: u64) callconv(.c) void {
        const m = cast(raw);
        m.checkOwnerThread();
        const slot = m.resolveSlot(seq) orelse return;
        m.last_free_keep_len.store(keep_len, .release);
        m.last_free_slot_len.store(slot.len, .release);
        m.last_free_cache_key.store(cache_key, .release);
        const donate = @min(keep_len, slot.len);
        if (donate > 0) {
            const n = @min(@as(usize, donate), m.cached_prefix.len);
            @memcpy(m.cached_prefix[0..n], slot.tokens[0..n]);
            m.cached_len = @intCast(n);
            m.cached_key = cache_key;
            m.cache_bytes.store(@as(u64, n) * 256, .release);
        }
        slot.in_use = false;
        slot.len = 0;
        if (slot.gen == std.math.maxInt(u32)) {
            slot.retired = true;
        } else {
            slot.gen += 1;
        }
    }

    fn rewindSlot(raw: *anyopaque, seq: u64, new_len: u32) callconv(.c) abi.Verdict {
        const m = cast(raw);
        m.checkOwnerThread();
        const slot = m.resolveSlot(seq) orelse return abi.Verdict.refuse(.failed, "stale slot handle");
        if (new_len > slot.len) return abi.Verdict.refuse(.failed, "invalid rewind length");
        slot.len = new_len;
        _ = m.rewind_calls.fetchAdd(1, .monotonic);
        return abi.Verdict.ok;
    }

    fn prefill(
        raw: *anyopaque,
        seq: u64,
        tokens: abi.Span(u32),
        pos_offset: u32,
        is_last_chunk: bool,
        out_logits: ?[*]f32,
        out_logits_cap: usize,
        out_logits_len: *usize,
    ) callconv(.c) abi.Verdict {
        const m = cast(raw);
        m.checkOwnerThread();
        out_logits_len.* = 0;
        const slot = m.resolveSlot(seq) orelse return abi.Verdict.refuse(.failed, "stale slot handle");
        if (m.gate_prefill.load(.acquire)) {
            m.prefill_entered.store(true, .release);
            while (!m.prefill_release.load(.acquire)) {
                std.atomic.spinLoopHint();
            }
        }
        const toks = abi.items(u32, tokens);
        if (pos_offset != slot.len) return abi.Verdict.refuse(.failed, "prefill offset mismatch");
        var last_tok: u32 = 0;
        for (toks, 0..) |t, i| {
            const idx = pos_offset + @as(u32, @intCast(i));
            if (idx < slot.tokens.len) slot.tokens[idx] = t;
            last_tok = t;
        }
        slot.len = pos_offset + @as(u32, @intCast(toks.len));
        _ = m.prefill_calls.fetchAdd(1, .monotonic);
        if (is_last_chunk and slot.len > 0) {
            const dst = out_logits orelse return abi.Verdict.refuse(.failed, "null out_logits");
            if (out_logits_cap < vocab_size) return abi.Verdict.refuse(.failed, "out_logits too small");
            const seed_tok = if (toks.len > 0) last_tok else slot.tokens[@min(slot.len - 1, @as(u32, @intCast(slot.tokens.len - 1)))];
            m.fillLogits(seed_tok, dst[0..vocab_size]);
            out_logits_len.* = vocab_size;
        }
        return abi.Verdict.ok;
    }

    fn decodeStep(
        raw: *anyopaque,
        seqs_sp: abi.Span(u64),
        tokens_sp: abi.Span(u32),
        out_logits: [*]f32,
        out_logits_cap: usize,
        out_logits_len: *usize,
    ) callconv(.c) abi.Verdict {
        const m = cast(raw);
        m.checkOwnerThread();
        out_logits_len.* = 0;
        const seqs = abi.items(u64, seqs_sp);
        const toks = abi.items(u32, tokens_sp);
        if (out_logits_cap < seqs.len * vocab_size) return abi.Verdict.refuse(.failed, "out_logits too small");
        _ = m.decode_calls.fetchAdd(1, .monotonic);
        const cur_b: u32 = @intCast(seqs.len);
        var prev_max = m.max_batch_seen.load(.monotonic);
        while (cur_b > prev_max) {
            if (m.max_batch_seen.cmpxchgWeak(prev_max, cur_b, .monotonic, .monotonic)) |actual| {
                prev_max = actual;
            } else break;
        }
        for (seqs, toks, 0..) |seq, tok, i| {
            const slot = m.resolveSlot(seq) orelse return abi.Verdict.refuse(.failed, "stale slot handle");
            if (slot.len < slot.tokens.len) slot.tokens[slot.len] = tok;
            slot.len += 1;
            m.fillLogits(tok, out_logits[i * vocab_size .. (i + 1) * vocab_size]);
        }
        out_logits_len.* = seqs.len * vocab_size;
        return abi.Verdict.ok;
    }

    fn draftStep(
        raw: *anyopaque,
        seq: u64,
        last_token: u32,
        max_draft: u32,
        out_draft_tokens: [*]u32,
        out_draft_probs: ?[*]f32,
        out_n_draft: *u32,
    ) callconv(.c) abi.Verdict {
        const m = cast(raw);
        m.checkOwnerThread();
        _ = m.resolveSlot(seq) orelse return abi.Verdict.refuse(.failed, "stale slot handle");
        _ = m.draft_calls.fetchAdd(1, .monotonic);
        if (m.bias_465_mode) {
            if (max_draft == 0) {
                out_n_draft.* = 0;
                return abi.Verdict.ok;
            }
            const q_dist = [3]f32{ 0.1, 0.7, 0.2 };
            const u = m.draft_rng.nextUniformF64();
            const tok: u32 = if (u < 0.1) 0 else if (u < 0.8) 1 else 2;
            out_draft_tokens[0] = tok;
            if (out_draft_probs) |dp| dp[0] = q_dist[tok];
            out_n_draft.* = 1;
            return abi.Verdict.ok;
        }
        var cur = last_token;
        const n = @min(max_draft, m.max_draft_tokens);
        for (0..n) |i| {
            var next = (cur + 1) % @as(u32, vocab_size);
            if (i == m.draft_mismatch_pos) {
                // Deliberately mispredict at `draft_mismatch_pos` so verify rejects & rewinds!
                next = (next + 5) % @as(u32, vocab_size);
            }
            out_draft_tokens[i] = next;
            if (out_draft_probs) |dp| dp[i] = 0.7;
            cur = next;
        }
        out_n_draft.* = n;
        return abi.Verdict.ok;
    }

    fn verifyStep(
        raw: *anyopaque,
        seq: u64,
        root_token: u32,
        draft_sp: abi.Span(u32),
        out_logits: [*]f32,
        out_logits_cap: usize,
        out_logits_len: *usize,
    ) callconv(.c) abi.Verdict {
        const m = cast(raw);
        m.checkOwnerThread();
        out_logits_len.* = 0;
        const slot = m.resolveSlot(seq) orelse return abi.Verdict.refuse(.failed, "stale slot handle");
        const drafts = abi.items(u32, draft_sp);
        const need = (drafts.len + 1) * vocab_size;
        if (out_logits_cap < need) return abi.Verdict.refuse(.failed, "out_logits too small");
        _ = m.verify_calls.fetchAdd(1, .monotonic);

        if (slot.len < slot.tokens.len) slot.tokens[slot.len] = root_token;
        slot.len += 1;
        m.fillLogits(root_token, out_logits[0..vocab_size]);

        for (drafts, 0..) |dt, i| {
            if (slot.len < slot.tokens.len) slot.tokens[slot.len] = dt;
            slot.len += 1;
            m.fillLogits(dt, out_logits[(i + 1) * vocab_size .. (i + 2) * vocab_size]);
        }
        out_logits_len.* = need;
        return abi.Verdict.ok;
    }

    fn memoryStats(raw: *anyopaque, out: *abi.Memory) callconv(.c) void {
        const m = cast(raw);
        m.checkOwnerThread();
        const c = m.cache_bytes.load(.acquire);
        out.* = .{
            .active = 16 * 1024 * 1024,
            .cache = c,
            .peak = 16 * 1024 * 1024 + c,
        };
    }

    fn trim(raw: *anyopaque, want_bytes: u64) callconv(.c) u64 {
        const m = cast(raw);
        m.checkOwnerThread();
        _ = m.trim_calls.fetchAdd(1, .monotonic);
        if (std.Thread.getCurrentId() == m.owner_tid) {
            _ = m.trim_on_owner_calls.fetchAdd(1, .monotonic);
        }
        _ = want_bytes;
        if (m.slow_trims) for (0..200) |_| std.Thread.yield() catch {};
        if (m.more_trims.load(.acquire) > 0) {
            _ = m.more_trims.fetchSub(1, .acq_rel);
            _ = qe.builtin_engine.trim.?(m.more_trims_handle.?, 1);
        }
        const prev = m.cache_bytes.swap(0, .acq_rel);
        m.cached_len = 0;
        m.cached_key = 0;
        return prev;
    }

    fn tokenize(raw: *anyopaque, text: abi.Str, _: bool, out: [*]u32, cap: usize) callconv(.c) usize {
        const m = cast(raw);
        if (m.live_magic.load(.acquire) != live_magic_val) {
            _ = post_close_hook_calls.fetchAdd(1, .monotonic);
            return 0;
        }
        const n = @min(text.len, cap);
        for (0..n) |i| out[i] = @as(u32, @intCast(i + 1));
        return n;
    }

    fn tokenBytes(raw: *anyopaque, _: u32, out_buf: ?[*]u8, cap: usize) callconv(.c) usize {
        const m = cast(raw);
        if (m.live_magic.load(.acquire) != live_magic_val) {
            _ = post_close_hook_calls.fetchAdd(1, .monotonic);
            return 0;
        }
        return abi.copyOutBytes("tok", out_buf, cap);
    }

    fn chatTemplate(raw: *anyopaque, out_buf: ?[*]u8, cap: usize) callconv(.c) usize {
        const m = cast(raw);
        if (m.live_magic.load(.acquire) != live_magic_val) {
            _ = post_close_hook_calls.fetchAdd(1, .monotonic);
            return 0;
        }
        return abi.copyOutBytes("{{ prompt }}", out_buf, cap);
    }

    fn reportJson(raw: *anyopaque, _: abi.Report, out_buf: ?[*]u8, cap: usize) callconv(.c) usize {
        const m = cast(raw);
        if (m.live_magic.load(.acquire) != live_magic_val) {
            _ = post_close_hook_calls.fetchAdd(1, .monotonic);
            return 0;
        }
        return abi.copyOutBytes("{\"ok\":true}", out_buf, cap);
    }

    const vtable: mv.QsModelVtable = .{
        .name = mv.QsModelVtable.encodeName("mock-qwen"),
        .model_version = mv.QsModelVtable.encodeVersion("0.1.0"),
        .probe = probe,
        .load_bytes = loadBytes,
        .context_for = contextFor,
        .open = open,
        .close = close,
        .alloc_slot = allocSlot,
        .free_slot = freeSlot,
        .rewind_slot = rewindSlot,
        .prefill = prefill,
        .decode_step = decodeStep,
        .draft_step = draftStep,
        .verify_step = verifyStep,
        .memory_stats = memoryStats,
        .trim = trim,
        .tokenize = tokenize,
        .token_bytes = tokenBytes,
        .chat_template = chatTemplate,
        .report_json = reportJson,
    };
};

// ── Test Host & Sink Collector ───────────────────────────────────────────────

const TestHost = struct {
    todo_net: std.atomic.Value(i64) = .init(0),
    done_net: std.atomic.Value(i64) = .init(0),
    saw_progress: std.atomic.Value(bool) = .init(false),

    fn host(self: *TestHost) abi.Host {
        return .{
            .ctx = self,
            .log = onLog,
            .wake = onWake,
            .progress = onProgress,
        };
    }

    fn onLog(_: *anyopaque, _: *const abi.LogMsg) callconv(.c) void {}
    fn onWake(_: *anyopaque) callconv(.c) void {}
    fn onProgress(ctx: *anyopaque, what: abi.Progress, delta: i64) callconv(.c) void {
        const h: *TestHost = @ptrCast(@alignCast(ctx));
        h.saw_progress.store(true, .release);
        switch (what) {
            .prefill_todo => _ = h.todo_net.fetchAdd(delta, .monotonic),
            .prefill_done => _ = h.done_net.fetchAdd(delta, .monotonic),
            else => {},
        }
    }
};

const CollectedReq = struct {
    mu: std.Io.Mutex = .init,
    cond: std.Io.Condition = .init,
    kinds: [256]abi.EventKind = undefined,
    n_events: usize = 0,
    tokens: [512]u32 = undefined,
    n_tokens: usize = 0,
    n_logprobs: usize = 0,
    cached: u32 = 0,
    prompt_tokens: u32 = 0,
    prefilled_count: u32 = 0,
    finished_count: u32 = 0,
    reason: abi.Reason = .stop,
    verdict: abi.Verdict = .{},
    stats: abi.Stats = .{},
    finish_details_buf: [64]u8 = undefined,
    finish_details_len: usize = 0,
    loop_trim_start: u64 = std.math.maxInt(u64),
    stop_after_tokens: usize = std.math.maxInt(usize),
    gate_callback: bool = false,
    gate_hit: std.atomic.Value(bool) = .init(false),
    gate_release: std.atomic.Value(bool) = .init(false),
    callback_trim_eng: ?abi.Engine = null,
    callback_trim_handle: ?*anyopaque = null,
    callback_trim_model: ?*MockModel = null,
    callback_trim_done: std.atomic.Value(bool) = .init(false),
    callback_trim_ret: std.atomic.Value(u64) = .init(std.math.maxInt(u64)),
    callback_trim_calls_during: std.atomic.Value(u32) = .init(0),
    /// `trim_calls` of `callback_trim_model` when the request finished. The worker goes on with
    /// trims after that, so a count read after `waitFinished` can be higher.
    trim_calls_at_finish: u32 = 0,

    fn sink(self: *CollectedReq) abi.Sink {
        return .{ .ctx = self, .event = onEvent };
    }

    fn onEvent(ctx: *anyopaque, _: u64, raw_ev: *const abi.Event) callconv(.c) abi.Action {
        const c: *CollectedReq = @ptrCast(@alignCast(ctx));
        const ev = abi.copyInExact(abi.Event, raw_ev) catch return .stop;

        if (c.gate_callback and ev.kind == .tokens) {
            c.gate_hit.store(true, .release);
            while (!c.gate_release.load(.acquire)) {
                std.atomic.spinLoopHint();
            }
        }
        if (ev.kind == .tokens and !c.callback_trim_done.load(.acquire)) {
            if (c.callback_trim_eng) |eng_tbl| {
                if (c.callback_trim_handle) |h| {
                    c.callback_trim_done.store(true, .release);
                    const before = if (c.callback_trim_model) |mm| mm.trim_calls.load(.monotonic) else 0;
                    const ret = eng_tbl.trim.?(h, 1024 * 1024);
                    const after = if (c.callback_trim_model) |mm| mm.trim_calls.load(.monotonic) else 0;
                    c.callback_trim_ret.store(ret, .release);
                    c.callback_trim_calls_during.store(after -| before, .release);
                }
            }
        }

        c.mu.lockUncancelable(runtime.io);
        defer c.mu.unlock(runtime.io);

        if (c.n_events < c.kinds.len) {
            c.kinds[c.n_events] = ev.kind;
            c.n_events += 1;
        }
        switch (ev.kind) {
            .prefilled => {
                c.prefilled_count += 1;
                c.cached = ev.cached;
                c.prompt_tokens = ev.prompt_tokens;
            },
            .tokens => {
                const toks = ev.tokensSlice();
                for (toks) |t| {
                    if (c.n_tokens < c.tokens.len) {
                        c.tokens[c.n_tokens] = t;
                        c.n_tokens += 1;
                    }
                }
                c.n_logprobs += ev.logprobsSlice().len;
            },
            .finished => {
                if (c.callback_trim_model) |mm| {
                    c.trim_calls_at_finish = mm.trim_calls.load(.acquire);
                    // On the worker, as each trim is, so no trim is between its check and its subtraction.
                    mm.more_trims.store(0, .release);
                }
                c.finished_count += 1;
                c.reason = ev.reason;
                c.verdict = ev.verdict;
                if (ev.hasStats()) c.stats = ev.stats;
                const fd = ev.finishDetailsSlice();
                c.finish_details_len = @min(fd.len, c.finish_details_buf.len);
                @memcpy(c.finish_details_buf[0..c.finish_details_len], fd[0..c.finish_details_len]);
                c.loop_trim_start = ev.loop_trim_start;
                c.cond.broadcast(runtime.io);
            },
            .audio => {},
        }
        if (ev.kind == .tokens and c.n_tokens >= c.stop_after_tokens) return .stop;
        return .go;
    }

    fn waitFinished(self: *CollectedReq) void {
        self.mu.lockUncancelable(runtime.io);
        defer self.mu.unlock(runtime.io);
        while (self.finished_count == 0) {
            self.cond.waitUncancelable(runtime.io, &self.mu);
        }
    }

    fn waitStarted(self: *CollectedReq) void {
        while (true) {
            self.mu.lockUncancelable(runtime.io);
            const started = self.prefilled_count > 0 or self.finished_count > 0;
            self.mu.unlock(runtime.io);
            if (started) return;
            std.atomic.spinLoopHint();
        }
    }

    fn emittedTokens(self: *const CollectedReq) []const u32 {
        return self.tokens[0..self.n_tokens];
    }

    fn finishDetails(self: *const CollectedReq) []const u8 {
        return self.finish_details_buf[0..self.finish_details_len];
    }
};

fn ensureMockRegistered() void {
    _ = qe.qs_engine_register_model(&MockModel.vtable);
}

// ── End-to-End Engine Tests ──────────────────────────────────────────────────

test "quickengine e2e: exported symbols, probe, load_bytes, context_for, and Caps contract" {
    ensureMockRegistered();

    var eng_tbl: abi.Engine = undefined;
    var written: u32 = 0;
    try std.testing.expectEqual(qe.QS_ENGINE_OK, qe.qs_engine_plugin_init_v2(&eng_tbl, @sizeOf(abi.Engine), &written));
    try std.testing.expectEqual(@as(u32, @sizeOf(abi.Engine)), written);
    try std.testing.expect(eng_tbl.validate(null));
    try std.testing.expectEqual(qe.QS_ENGINE_ERR_INVALID_ARG, qe.qs_engine_plugin_init_v2(&eng_tbl, @sizeOf(abi.Engine) - 4, &written));
    try std.testing.expectEqual(qe.QS_ENGINE_ERR_INVALID_ARG, qe.qs_engine_plugin_init_v2(null, @sizeOf(abi.Engine), &written));
    try std.testing.expectEqual(qe.QS_ENGINE_ERR_INVALID_ARG, qe.qs_engine_plugin_init_v2(&eng_tbl, @sizeOf(abi.Engine), null));

    const eng: *const abi.Engine = &eng_tbl;
    try std.testing.expectEqual(@as(u32, abi.version), eng.version);
    try std.testing.expectEqual(@as(u32, @sizeOf(abi.Engine)), eng.size);
    try std.testing.expect(eng.step == null);
    try std.testing.expect(eng.contextFor() != null);

    var v: abi.Verdict = .{};
    try std.testing.expect(eng.probe.?(abi.Str.of("mock://default"), .{}, &v));
    try std.testing.expect(!eng.probe.?(abi.Str.of("other://nope"), .{}, &v));
    try std.testing.expectEqual(abi.Verdict.Code.unsupported, v.code);

    var th: TestHost = .{};
    const host = th.host();
    const o: abi.Open = .{
        .model_dir = abi.Str.of("mock://default"),
        .model_type = abi.Str.of("qwen4"),
        .config_json = .{},
        .context = 128,
        .max_concurrent = 4,
        .memory_budget = 0,
        .settings_json = .{},
        .options_json = .{},
        .host = &host,
    };

    var bytes: u64 = 0;
    try std.testing.expect(eng.load_bytes.?(&o, &bytes).isOk());
    try std.testing.expectEqual(@as(u64, 16 * 1024 * 1024), bytes);

    var would_ctx: u32 = 0;
    try std.testing.expect(eng.contextFor().?(&o, &would_ctx).isOk());

    var info: abi.Info = undefined;
    const handle = eng.open.?(&o, &info, &v) orelse return error.OpenFailed;
    defer eng.close.?(handle);

    try std.testing.expectEqual(would_ctx, info.context_window);
    try std.testing.expectEqual(abi.Threading.own_thread, info.threading);
    try std.testing.expectEqual(@as(u32, 4), info.max_concurrent);
    try std.testing.expect(info.caps.penalties and info.caps.logit_bias and info.caps.logprobs);
    try std.testing.expect(info.caps.batches and info.caps.drafts and info.caps.prefix_cache);
    try std.testing.expect(!info.caps.grammar and !info.caps.images and !info.caps.owns_template);
}

test "quickengine e2e: chunked prefill -> tokens* -> finished ordering, progress balance, and logprobs" {
    ensureMockRegistered();

    const eng: *const abi.Engine = &qe.builtin_engine;
    var th: TestHost = .{};
    const host = th.host();
    const o: abi.Open = .{
        .model_dir = abi.Str.of("mock://nodraft"),
        .model_type = .{},
        .config_json = .{},
        .context = 128,
        .max_concurrent = 4,
        .memory_budget = 0,
        .settings_json = .{},
        .options_json = .{},
        .host = &host,
    };
    var info: abi.Info = undefined;
    var v: abi.Verdict = .{};
    const handle = eng.open.?(&o, &info, &v) orelse return error.OpenFailed;
    defer eng.close.?(handle);

    // 7-token prompt with prefill_chunk_size=3 -> 3 prefill chunks.
    const prompt = [_]u32{ 1, 2, 3, 4, 5, 6, 10 };
    var col: CollectedReq = .{};
    const req: abi.Request = .{
        .prompt = abi.span(u32, &prompt),
        .max_tokens = 5,
        .sampling = .{ .temperature = 0.0 },
        .logprobs = 2,
    };
    try std.testing.expect(eng.submit.?(handle, 1, &req, col.sink()).isOk());
    col.waitFinished();

    try std.testing.expectEqual(@as(u32, 1), col.prefilled_count);
    try std.testing.expectEqual(@as(u32, 1), col.finished_count);
    try std.testing.expectEqual(@as(u32, 7), col.prompt_tokens);
    try std.testing.expectEqual(abi.Reason.length, col.reason);
    try std.testing.expectEqual(abi.EventKind.prefilled, col.kinds[0]);
    try std.testing.expectEqual(abi.EventKind.finished, col.kinds[col.n_events - 1]);
    try std.testing.expectEqualSlices(u32, &.{ 11, 12, 13, 14, 15 }, col.emittedTokens());
    try std.testing.expectEqual(@as(usize, 5), col.n_logprobs);
    try std.testing.expectEqual(@as(u64, 5), col.stats.rounds);
    // Progress deltas must net back to 0 when prefill ends.
    try std.testing.expect(th.saw_progress.load(.acquire));
    try std.testing.expectEqual(@as(i64, 0), th.todo_net.load(.monotonic));
    try std.testing.expectEqual(@as(i64, 0), th.done_net.load(.monotonic));
}

test "quickengine e2e: concurrent multi-request batching + status/memory safe during callbacks" {
    ensureMockRegistered();

    const eng: *const abi.Engine = &qe.builtin_engine;
    var th: TestHost = .{};
    const host = th.host();
    const o: abi.Open = .{
        .model_dir = abi.Str.of("mock://nodraft"),
        .model_type = .{},
        .config_json = .{},
        .context = 128,
        .max_concurrent = 4,
        .memory_budget = 0,
        .settings_json = .{},
        .options_json = .{},
        .host = &host,
    };
    var info: abi.Info = undefined;
    var v: abi.Verdict = .{};
    const handle = eng.open.?(&o, &info, &v) orelse return error.OpenFailed;
    defer eng.close.?(handle);

    // 1. Verify status() & memory() never deadlock while a Sink.event callback is blocked.
    {
        var gated: CollectedReq = .{ .gate_callback = true };
        const p = [_]u32{ 2, 3 };
        const req: abi.Request = .{
            .prompt = abi.span(u32, &p),
            .max_tokens = 3,
            .sampling = .{ .temperature = 0.0 },
        };
        try std.testing.expect(eng.submit.?(handle, 99, &req, gated.sink()).isOk());
        while (!gated.gate_hit.load(.acquire)) std.atomic.spinLoopHint();
        var st: abi.Status = .{};
        var mem: abi.Memory = .{};
        eng.status.?(handle, &st);
        eng.memory.?(handle, &mem);
        try std.testing.expect(st.running == 1 and mem.active > 0);
        gated.gate_release.store(true, .release);
        gated.waitFinished();
        try std.testing.expectEqual(abi.Reason.length, gated.reason);
    }

    // 2. Submit 4 concurrent requests simultaneously while polling status/memory.
    var cols: [4]CollectedReq = .{ .{}, .{}, .{}, .{} };
    const prompts = [4][2]u32{
        .{ 1, 2 },
        .{ 1, 6 },
        .{ 1, 10 },
        .{ 1, 14 },
    };
    for (0..4) |i| {
        const req: abi.Request = .{
            .prompt = abi.span(u32, &prompts[i]),
            .max_tokens = @intCast(4 + i),
            .sampling = .{ .temperature = 0.0 },
            .cache = .{ .cold = true, .keep = false },
        };
        try std.testing.expect(eng.submit.?(handle, @intCast(100 + i), &req, cols[i].sink()).isOk());
    }
    var st: abi.Status = .{};
    eng.status.?(handle, &st);
    try std.testing.expect(st.running + st.waiting <= 4);

    for (0..4) |i| {
        cols[i].waitFinished();
        try std.testing.expectEqual(abi.Reason.length, cols[i].reason);
        try std.testing.expectEqual(@as(usize, 4 + i), cols[i].emittedTokens().len);
        try std.testing.expectEqual(prompts[i][1] + 1, cols[i].emittedTokens()[0]);
    }
}

test "quickengine e2e: EOS, Action.stop, cancellation, close guarantees, and cap refusals" {
    ensureMockRegistered();

    const eng: *const abi.Engine = &qe.builtin_engine;
    var th: TestHost = .{};
    const host = th.host();
    const o: abi.Open = .{
        .model_dir = abi.Str.of("mock://nodraft"),
        .model_type = .{},
        .config_json = .{},
        .context = 64,
        .max_concurrent = 2,
        .memory_budget = 0,
        .settings_json = .{},
        .options_json = .{},
        .host = &host,
    };
    var info: abi.Info = undefined;
    var v: abi.Verdict = .{};
    const handle = eng.open.?(&o, &info, &v) orelse return error.OpenFailed;

    // 1. Undeclared cap (`grammar`) refused by name with zero events.
    {
        var col: CollectedReq = .{};
        const p = [_]u32{1};
        const g: abi.Grammar = .{ .kind = .json_object, .text = .{} };
        const req: abi.Request = .{ .prompt = abi.span(u32, &p), .max_tokens = 4, .grammar = &g };
        const rv = eng.submit.?(handle, 1, &req, col.sink());
        try std.testing.expectEqual(abi.Verdict.Code.unsupported, rv.code);
        try std.testing.expect(std.mem.indexOf(u8, rv.whySlice(), "grammar") != null);
        try std.testing.expectEqual(@as(usize, 0), col.n_events);
    }

    // 2. EOS stops cleanly without emitting the EOS token.
    {
        var col: CollectedReq = .{};
        const p = [_]u32{5};
        const eos = [_]u32{8};
        const req: abi.Request = .{
            .prompt = abi.span(u32, &p),
            .max_tokens = 20,
            .sampling = .{ .temperature = 0.0 },
            .eos = abi.span(u32, &eos),
        };
        try std.testing.expect(eng.submit.?(handle, 2, &req, col.sink()).isOk());
        col.waitFinished();
        try std.testing.expectEqual(abi.Reason.stop, col.reason);
        try std.testing.expectEqualSlices(u32, &.{ 6, 7 }, col.emittedTokens());
    }

    // 3. Sink returning Action.stop ends cleanly with Reason.stop.
    {
        var col: CollectedReq = .{ .stop_after_tokens = 2 };
        const p = [_]u32{10};
        const req: abi.Request = .{
            .prompt = abi.span(u32, &p),
            .max_tokens = 50,
            .sampling = .{ .temperature = 0.0 },
        };
        try std.testing.expect(eng.submit.?(handle, 3, &req, col.sink()).isOk());
        col.waitFinished();
        try std.testing.expectEqual(abi.Reason.stop, col.reason);
        try std.testing.expectEqualSlices(u32, &.{ 11, 12 }, col.emittedTokens());
    }

    // 4. Explicit cancel() terminates active request as .cancelled.
    {
        var col: CollectedReq = .{};
        const p = [_]u32{1};
        const req: abi.Request = .{
            .prompt = abi.span(u32, &p),
            .max_tokens = 10_000_000,
            .sampling = .{ .temperature = 0.0 },
        };
        try std.testing.expect(eng.submit.?(handle, 4, &req, col.sink()).isOk());
        col.waitStarted();
        eng.cancel.?(handle, 4);
        col.waitFinished();
        try std.testing.expectEqual(abi.Reason.cancelled, col.reason);
    }

    // 5. close() cancels all in-flight + queued requests and guarantees every one gets finished(.cancelled).
    var close_cols: [4]CollectedReq = .{ .{}, .{}, .{}, .{} };
    const p_long = [_]u32{1};
    for (0..4) |i| {
        const req: abi.Request = .{
            .prompt = abi.span(u32, &p_long),
            .max_tokens = 10_000_000,
            .sampling = .{ .temperature = 0.0 },
        };
        try std.testing.expect(eng.submit.?(handle, @intCast(200 + i), &req, close_cols[i].sink()).isOk());
    }
    close_cols[0].waitStarted();
    eng.close.?(handle);
    for (0..4) |i| {
        try std.testing.expectEqual(@as(u32, 1), close_cols[i].finished_count);
        try std.testing.expectEqual(abi.Reason.cancelled, close_cols[i].reason);
    }
}

test "quickengine e2e: greedy & seeded stochastic determinism + speculative draft/verify exactness" {
    ensureMockRegistered();

    const eng: *const abi.Engine = &qe.builtin_engine;
    var th: TestHost = .{};
    const host = th.host();
    const o: abi.Open = .{
        .model_dir = abi.Str.of("mock://spec"),
        .model_type = .{},
        .config_json = .{},
        .context = 128,
        .max_concurrent = 2,
        .memory_budget = 0,
        .settings_json = .{},
        .options_json = .{},
        .host = &host,
    };
    var info: abi.Info = undefined;
    var v: abi.Verdict = .{};
    const handle = eng.open.?(&o, &info, &v) orelse return error.OpenFailed;
    defer eng.close.?(handle);

    const prompt = [_]u32{ 1, 2, 3, 4 };

    // 1. Greedy plain (no_drafts = true) vs Greedy speculative (no_drafts = false) must match BIT-FOR-BIT!
    var plain: CollectedReq = .{};
    var spec: CollectedReq = .{};
    const req_plain: abi.Request = .{
        .prompt = abi.span(u32, &prompt),
        .max_tokens = 12,
        .sampling = .{ .temperature = 0.0 },
        .no_drafts = true,
        .cache = .{ .cold = true, .keep = false },
    };
    const req_spec: abi.Request = .{
        .prompt = abi.span(u32, &prompt),
        .max_tokens = 12,
        .sampling = .{ .temperature = 0.0 },
        .no_drafts = false,
        .cache = .{ .cold = true, .keep = false },
    };
    try std.testing.expect(eng.submit.?(handle, 1, &req_plain, plain.sink()).isOk());
    plain.waitFinished();
    try std.testing.expect(eng.submit.?(handle, 2, &req_spec, spec.sink()).isOk());
    spec.waitFinished();

    try std.testing.expectEqualSlices(u32, plain.emittedTokens(), spec.emittedTokens());
    try std.testing.expect(spec.stats.drafted > 0);
    try std.testing.expect(spec.stats.accepted > 0);
    try std.testing.expectEqualStrings("speculative", spec.stats.specModeSlice());
    // Verify speculative decoded in strictly fewer rounds than plain!
    try std.testing.expect(spec.stats.rounds < plain.stats.rounds);

    // 2. Seeded stochastic determinism: two runs with identical seed produce identical output.
    var s1: CollectedReq = .{};
    var s2: CollectedReq = .{};
    const req_seeded: abi.Request = .{
        .prompt = abi.span(u32, &prompt),
        .max_tokens = 16,
        .sampling = .{
            .temperature = 0.9,
            .top_k = 3,
            .top_p = 0.95,
            .seed = 0xCAFE_BABE_1337,
            .seeded = true,
            .repeat_penalty = 1.15,
        },
        .no_drafts = true,
        .cache = .{ .cold = true, .keep = false },
    };
    try std.testing.expect(eng.submit.?(handle, 3, &req_seeded, s1.sink()).isOk());
    s1.waitFinished();
    try std.testing.expect(eng.submit.?(handle, 4, &req_seeded, s2.sink()).isOk());
    s2.waitFinished();
    try std.testing.expectEqualSlices(u32, s1.emittedTokens(), s2.emittedTokens());

    // 3. Prefix cache hit + trim().
    var c1: CollectedReq = .{};
    var c2: CollectedReq = .{};
    const req_cache: abi.Request = .{
        .prompt = abi.span(u32, &prompt),
        .max_tokens = 2,
        .sampling = .{ .temperature = 0.0 },
        .no_drafts = true,
        .cache = .{ .cold = false, .keep = true },
    };
    try std.testing.expect(eng.submit.?(handle, 5, &req_cache, c1.sink()).isOk());
    c1.waitFinished();
    try std.testing.expect(eng.submit.?(handle, 6, &req_cache, c2.sink()).isOk());
    c2.waitFinished();
    try std.testing.expect(c2.cached > 0);
    const trimmed = eng.trim.?(handle, 1024 * 1024);
    try std.testing.expect(trimmed > 0);
}

test "quickengine e2e: repetition-loop detector terminates cycling generation cleanly" {
    ensureMockRegistered();

    const eng: *const abi.Engine = &qe.builtin_engine;
    var th: TestHost = .{};
    const host = th.host();
    const o: abi.Open = .{
        .model_dir = abi.Str.of("mock://loop"),
        .model_type = .{},
        .config_json = .{},
        .context = 128,
        .max_concurrent = 1,
        .memory_budget = 0,
        .settings_json = .{},
        .options_json = .{},
        .host = &host,
    };
    var info: abi.Info = undefined;
    var v: abi.Verdict = .{};
    const handle = eng.open.?(&o, &info, &v) orelse return error.OpenFailed;
    defer eng.close.?(handle);

    const prompt = [_]u32{0};
    var col: CollectedReq = .{};
    const req: abi.Request = .{
        .prompt = abi.span(u32, &prompt),
        .max_tokens = 64,
        .sampling = .{ .temperature = 0.0 },
        .options_json = abi.Str.of("{\"detect_repetition_loop\":true,\"loop_min_period\":2,\"loop_max_period\":8,\"loop_min_repeats\":3,\"loop_min_total_tokens\":9}"),
    };
    try std.testing.expect(eng.submit.?(handle, 1, &req, col.sink()).isOk());
    col.waitFinished();

    try std.testing.expectEqual(abi.Reason.stop, col.reason);
    try std.testing.expectEqualStrings("repetition_loop", col.finishDetails());
    try std.testing.expectEqual(@as(u64, 0), col.loop_trim_start);
    try std.testing.expect(col.emittedTokens().len < 64);

    // Options that the engine cannot read are refused, as in `open`, and do not run with the defaults.
    var deep: [600]u8 = @splat('[');
    var accepted: u32 = 0;
    for ([_]struct { json: []const u8, why: []const u8 }{
        .{ .json = "{\"detect_repetition_loop\":true", .why = "valid JSON" },
        .{ .json = "[]", .why = "JSON object" },
        .{ .json = "{\"detect_repetition_loop\":\"yes\"}", .why = "detect_repetition_loop" },
        .{ .json = "{\"loop_min_repeats\":-1}", .why = "loop_min_repeats" },
        .{ .json = "{\"detect_repetiton_loop\":true}", .why = "detect_repetiton_loop" },
        .{ .json = &deep, .why = "nesting depth" },
    }, 0..) |c, i| {
        var bad_col: CollectedReq = .{};
        var bad = req;
        bad.max_tokens = 2;
        bad.options_json = abi.Str.of(c.json);
        const got = eng.submit.?(handle, 100 + i, &bad, bad_col.sink());
        if (got.isOk()) {
            bad_col.waitFinished();
            std.debug.print("OPTIONS accepted: {s}\n", .{c.json[0..@min(c.json.len, 60)]});
            accepted += 1;
            continue;
        }
        try std.testing.expectEqual(abi.Verdict.Code.unsupported, got.code);
        try std.testing.expect(std.mem.indexOf(u8, got.whySlice(), c.why) != null);
    }
    try std.testing.expectEqual(@as(u32, 0), accepted);
}

test "E07: speculative EOS mid-accept and max_tokens truncation donate only committed keep_len" {
    ensureMockRegistered();

    const eng: *const abi.Engine = &qe.builtin_engine;
    var th: TestHost = .{};
    const host = th.host();
    const o: abi.Open = .{
        .model_dir = abi.Str.of("mock://e07"),
        .model_type = .{},
        .config_json = .{},
        .context = 128,
        .max_concurrent = 2,
        .memory_budget = 0,
        .settings_json = .{},
        .options_json = .{},
        .host = &host,
    };
    var info: abi.Info = undefined;
    var v: abi.Verdict = .{};
    const handle = eng.open.?(&o, &info, &v) orelse return error.OpenFailed;
    defer eng.close.?(handle);

    const m = MockModel.last_opened.load(.acquire) orelse return error.TestUnexpectedResult;

    // 1. Speculative round accepts 4 drafts [6, 7, 8, 9], EOS is the 2nd draft (7).
    // Model KV holds 9 positions [1,2,3,4, 5, 6,7,8,9], but client saw only [5, 6].
    // free_slot MUST receive keep_len == 6 (prompt 4 + emitted 2), excluding 7, 8, 9.
    const prompt1 = [_]u32{ 1, 2, 3, 4 };
    const eos1 = [_]u32{7};
    var col1: CollectedReq = .{};
    const req1: abi.Request = .{
        .prompt = abi.span(u32, &prompt1),
        .max_tokens = 20,
        .sampling = .{ .temperature = 0.0 },
        .eos = abi.span(u32, &eos1),
        .no_drafts = false,
        .cache = .{ .cold = true, .keep = true, .key = 0xE07 },
    };
    try std.testing.expect(eng.submit.?(handle, 1, &req1, col1.sink()).isOk());
    col1.waitFinished();

    try std.testing.expectEqual(abi.Reason.stop, col1.reason);
    try std.testing.expectEqualSlices(u32, &.{ 5, 6 }, col1.emittedTokens());
    try std.testing.expectEqual(@as(u32, 9), m.last_free_slot_len.load(.acquire));
    try std.testing.expectEqual(@as(u32, 6), m.last_free_keep_len.load(.acquire));
    try std.testing.expectEqual(@as(u64, 0xE07), m.last_free_cache_key.load(.acquire));

    // Next turn with same cache key but different continuation after [1..6]:
    // MUST reuse only the 6 committed positions, NEVER draft positions 6..8!
    const prompt2 = [_]u32{ 1, 2, 3, 4, 5, 6, 20, 21 };
    var col2: CollectedReq = .{};
    const req2: abi.Request = .{
        .prompt = abi.span(u32, &prompt2),
        .max_tokens = 2,
        .sampling = .{ .temperature = 0.0 },
        .no_drafts = true,
        .cache = .{ .cold = false, .keep = false, .key = 0xE07, .history_len = 9 },
    };
    try std.testing.expect(eng.submit.?(handle, 2, &req2, col2.sink()).isOk());
    col2.waitFinished();

    try std.testing.expectEqual(@as(u32, 6), col2.cached);
    try std.testing.expectEqualSlices(u32, &.{ 22, 23 }, col2.emittedTokens());
    // keep=false must pass keep_len == 0.
    try std.testing.expectEqual(@as(u32, 0), m.last_free_keep_len.load(.acquire));

    // 2. Speculative bonus token at max_tokens boundary:
    // Prefill emits 5 (emitted=1, kv_len=4); remaining=2 -> draft_budget=1 drafts [6];
    // verify appends root=5 + draft=6 (kv_len=6) and emits [6, bonus=7] (emitted=3).
    // Bonus token 7 was never fed to KV, so keep_len MUST clamp to kv_len == 6 (not 4+3=7).
    var col3: CollectedReq = .{};
    const req3: abi.Request = .{
        .prompt = abi.span(u32, &prompt1),
        .max_tokens = 3,
        .sampling = .{ .temperature = 0.0 },
        .no_drafts = false,
        .cache = .{ .cold = true, .keep = true, .key = 0xE072 },
    };
    try std.testing.expect(eng.submit.?(handle, 3, &req3, col3.sink()).isOk());
    col3.waitFinished();

    try std.testing.expectEqual(abi.Reason.length, col3.reason);
    try std.testing.expectEqualSlices(u32, &.{ 5, 6, 7 }, col3.emittedTokens());
    try std.testing.expectEqual(@as(u32, 6), m.last_free_slot_len.load(.acquire));
    try std.testing.expectEqual(@as(u32, 6), m.last_free_keep_len.load(.acquire));

    // Full 64-bit generation-tagged handles were exercised without truncation or staleness.
    try std.testing.expect(m.high_gen_handles_seen.load(.monotonic) > 0);
    try std.testing.expectEqual(@as(u32, 0), m.stale_handle_violations.load(.monotonic));
    try std.testing.expectEqual(@as(u32, 0), m.cross_thread_violations.load(.monotonic));
}

test "T01: trim from another thread runs on the worker thread and updates atomic snapshots" {
    ensureMockRegistered();

    const eng: *const abi.Engine = &qe.builtin_engine;
    var th: TestHost = .{};
    const host = th.host();
    const o: abi.Open = .{
        .model_dir = abi.Str.of("mock://nodraft"),
        .model_type = .{},
        .config_json = .{},
        .context = 128,
        .max_concurrent = 2,
        .memory_budget = 0,
        .settings_json = .{},
        .options_json = .{},
        .host = &host,
    };
    var info: abi.Info = undefined;
    var v: abi.Verdict = .{};
    const handle = eng.open.?(&o, &info, &v) orelse return error.OpenFailed;

    const m = MockModel.last_opened.load(.acquire) orelse return error.TestUnexpectedResult;
    const caller_tid = std.Thread.getCurrentId();
    // open() itself must have run on the engine worker thread, not the caller thread.
    try std.testing.expect(m.owner_tid != caller_tid);

    // 1. Seed prefix cache and verify atomic memory snapshot reflects cached bytes.
    const prompt = [_]u32{ 1, 2, 3, 4 };
    var c1: CollectedReq = .{};
    const req1: abi.Request = .{
        .prompt = abi.span(u32, &prompt),
        .max_tokens = 2,
        .sampling = .{ .temperature = 0.0 },
        .cache = .{ .cold = true, .keep = true },
    };
    try std.testing.expect(eng.submit.?(handle, 1, &req1, c1.sink()).isOk());
    c1.waitFinished();

    var mem_before: abi.Memory = .{};
    eng.memory.?(handle, &mem_before);
    try std.testing.expect(mem_before.cache > 0);

    // 2. Call trim() from this thread while worker is idle -> must execute on worker thread.
    const freed_idle = eng.trim.?(handle, 1024 * 1024);
    try std.testing.expect(freed_idle > 0);
    try std.testing.expectEqual(@as(u32, 1), m.trim_calls.load(.monotonic));
    try std.testing.expectEqual(@as(u32, 1), m.trim_on_owner_calls.load(.monotonic));

    // Atomic memory snapshot must immediately show cache == 0 without calling memory_stats on caller thread.
    var mem_after: abi.Memory = .{};
    eng.memory.?(handle, &mem_after);
    try std.testing.expectEqual(@as(u64, 0), mem_after.cache);

    // 3. Re-seed cache, then call trim() from a separate thread while worker is actively decoding.
    var c2: CollectedReq = .{};
    try std.testing.expect(eng.submit.?(handle, 2, &req1, c2.sink()).isOk());
    c2.waitFinished();

    var long_col: CollectedReq = .{};
    const req_long: abi.Request = .{
        .prompt = abi.span(u32, &prompt),
        .max_tokens = 10_000,
        .sampling = .{ .temperature = 0.0 },
        .cache = .{ .cold = true, .keep = false },
    };
    try std.testing.expect(eng.submit.?(handle, 3, &req_long, long_col.sink()).isOk());
    long_col.waitStarted();

    const TrimWorker = struct {
        eng_tbl: *const abi.Engine,
        h: *anyopaque,
        freed: u64 = 0,
        fn run(ctx: *@This()) void {
            ctx.freed = ctx.eng_tbl.trim.?(ctx.h, 1024 * 1024);
        }
    };
    var tw: TrimWorker = .{ .eng_tbl = eng, .h = handle };
    const t_thread = try std.Thread.spawn(.{}, TrimWorker.run, .{&tw});
    t_thread.join();

    try std.testing.expect(tw.freed > 0);
    try std.testing.expectEqual(@as(u32, 2), m.trim_calls.load(.monotonic));
    try std.testing.expectEqual(@as(u32, 2), m.trim_on_owner_calls.load(.monotonic));

    eng.cancel.?(handle, 3);
    long_col.waitFinished();

    // Zero cross-thread violations across every model callback; close() also runs on worker thread.
    try std.testing.expectEqual(@as(u32, 0), m.cross_thread_violations.load(.monotonic));
    eng.close.?(handle);
    try std.testing.expect(MockModel.last_close_on_owner.load(.acquire));
    try std.testing.expectEqual(@as(u32, 0), MockModel.last_total_cross_thread.load(.acquire));
}

test "T01: trim mid-prefill waits for step boundary and callback-originated trim defers to loop top" {
    ensureMockRegistered();

    const eng: *const abi.Engine = &qe.builtin_engine;
    var th: TestHost = .{};
    const host = th.host();
    const o: abi.Open = .{
        .model_dir = abi.Str.of("mock://nodraft"),
        .model_type = .{},
        .config_json = .{},
        .context = 128,
        .max_concurrent = 2,
        .memory_budget = 0,
        .settings_json = .{},
        .options_json = .{},
        .host = &host,
    };
    var info: abi.Info = undefined;
    var v: abi.Verdict = .{};
    const handle = eng.open.?(&o, &info, &v) orelse return error.OpenFailed;
    defer eng.close.?(handle);

    const m = MockModel.last_opened.load(.acquire) orelse return error.TestUnexpectedResult;
    const prompt = [_]u32{ 1, 2, 3, 4 };

    // 1. Seed cache so trim has bytes to reclaim.
    var seed_col: CollectedReq = .{};
    const seed_req: abi.Request = .{
        .prompt = abi.span(u32, &prompt),
        .max_tokens = 1,
        .sampling = .{ .temperature = 0.0 },
        .cache = .{ .cold = true, .keep = true },
    };
    try std.testing.expect(eng.submit.?(handle, 1, &seed_req, seed_col.sink()).isOk());
    seed_col.waitFinished();

    // Hold the next request inside vtable.prefill and invoke trim() from another thread.
    m.gate_prefill.store(true, .release);
    var gated_col: CollectedReq = .{};
    const gated_req: abi.Request = .{
        .prompt = abi.span(u32, &prompt),
        .max_tokens = 2,
        .sampling = .{ .temperature = 0.0 },
        .cache = .{ .cold = true, .keep = false },
    };
    try std.testing.expect(eng.submit.?(handle, 2, &gated_req, gated_col.sink()).isOk());
    while (!m.prefill_entered.load(.acquire)) std.atomic.spinLoopHint();

    const TrimCtx = struct {
        eng_tbl: *const abi.Engine,
        h: *anyopaque,
        started: std.atomic.Value(bool) = .init(false),
        done: std.atomic.Value(bool) = .init(false),
        freed: u64 = 0,
        fn run(ctx: *@This()) void {
            ctx.started.store(true, .release);
            ctx.freed = ctx.eng_tbl.trim.?(ctx.h, 1024 * 1024);
            ctx.done.store(true, .release);
        }
    };
    var tc: TrimCtx = .{ .eng_tbl = eng, .h = handle };
    const t_thread = try std.Thread.spawn(.{}, TrimCtx.run, .{&tc});
    while (!tc.started.load(.acquire)) std.atomic.spinLoopHint();

    // Yield repeatedly while prefill is held: trim MUST NOT run mid-prefill and MUST stay blocked.
    for (0..64) |_| std.Thread.yield() catch {};
    try std.testing.expectEqual(@as(u32, 0), m.trim_calls.load(.acquire));
    try std.testing.expect(!tc.done.load(.acquire));

    // Release prefill gate: trim must execute on the worker thread at the step boundary.
    m.gate_prefill.store(false, .release);
    m.prefill_release.store(true, .release);
    t_thread.join();
    gated_col.waitFinished();

    try std.testing.expect(tc.freed > 0);
    try std.testing.expectEqual(@as(u32, 1), m.trim_calls.load(.acquire));
    try std.testing.expectEqual(@as(u32, 1), m.trim_on_owner_calls.load(.acquire));

    // 2. Callback-originated trim() on the worker thread: must return 0 immediately without
    // running mid-step and defer execution to the top of the next worker loop iteration.
    var seed2: CollectedReq = .{};
    try std.testing.expect(eng.submit.?(handle, 3, &seed_req, seed2.sink()).isOk());
    seed2.waitFinished();
    var mem_before: abi.Memory = .{};
    eng.memory.?(handle, &mem_before);
    try std.testing.expect(mem_before.cache > 0);

    var cb_col: CollectedReq = .{
        .callback_trim_eng = eng.*,
        .callback_trim_handle = handle,
        .callback_trim_model = m,
    };
    const cb_req: abi.Request = .{
        .prompt = abi.span(u32, &prompt),
        .max_tokens = 3,
        .sampling = .{ .temperature = 0.0 },
        .cache = .{ .cold = true, .keep = false },
    };
    try std.testing.expect(eng.submit.?(handle, 4, &cb_req, cb_col.sink()).isOk());
    cb_col.waitFinished();

    try std.testing.expect(cb_col.callback_trim_done.load(.acquire));
    try std.testing.expectEqual(@as(u64, 0), cb_col.callback_trim_ret.load(.acquire));
    try std.testing.expectEqual(@as(u32, 0), cb_col.callback_trim_calls_during.load(.acquire));
    // Deferred trim must have run on the worker thread by the time the multi-step request finished.
    try std.testing.expectEqual(@as(u32, 2), m.trim_calls.load(.acquire));
    try std.testing.expectEqual(@as(u32, 2), m.trim_on_owner_calls.load(.acquire));
    var mem_after: abi.Memory = .{};
    eng.memory.?(handle, &mem_after);
    try std.testing.expectEqual(@as(u64, 0), mem_after.cache);
    try std.testing.expectEqual(@as(u32, 0), m.cross_thread_violations.load(.monotonic));
}

test "T01: trims that keep arriving do not stop a request" {
    ensureMockRegistered();
    const eng: *const abi.Engine = &qe.builtin_engine;
    var th: TestHost = .{};
    const host = th.host();
    const o: abi.Open = .{
        .model_dir = abi.Str.of("mock://nodraft"),
        .model_type = .{},
        .config_json = .{},
        .context = 128,
        .max_concurrent = 2,
        .memory_budget = 0,
        .settings_json = .{},
        .options_json = .{},
        .host = &host,
    };
    var info: abi.Info = undefined;
    var v: abi.Verdict = .{};
    const handle = eng.open.?(&o, &info, &v) orelse return error.OpenFailed;
    defer eng.close.?(handle);
    const m = MockModel.last_opened.load(.acquire) orelse return error.TestUnexpectedResult;
    m.more_trims_handle = handle;
    m.more_trims.store(1000, .release);

    // The first token of the request starts the trims.
    var col: CollectedReq = .{ .callback_trim_eng = eng.*, .callback_trim_handle = handle, .callback_trim_model = m };
    const prompt = [_]u32{ 1, 2, 3, 4 };
    const req: abi.Request = .{
        .prompt = abi.span(u32, &prompt),
        .max_tokens = 5,
        .sampling = .{ .temperature = 0.0 },
        .cache = .{ .cold = true, .keep = false },
    };
    try std.testing.expect(eng.submit.?(handle, 1, &req, col.sink()).isOk());
    col.waitFinished();
    try std.testing.expect(col.trim_calls_at_finish > 0);
    try std.testing.expect(col.trim_calls_at_finish < 1000);
    try std.testing.expectEqual(@as(usize, 5), col.n_tokens);

    // The same with two other threads that trim without a pause. They start while the first token
    // holds the worker, so no trim runs before the count starts.
    const TrimLoop = struct {
        handle: *anyopaque,
        started: std.atomic.Value(u32) = .init(0),
        stop: std.atomic.Value(bool) = .init(false),
        fn run(self: *@This()) void {
            _ = self.started.fetchAdd(1, .acq_rel);
            for (0..1000) |_| {
                if (self.stop.load(.acquire)) return;
                _ = qe.builtin_engine.trim.?(self.handle, 1);
            }
        }
        fn end(self: *@This(), gate_release: *std.atomic.Value(bool), thread: std.Thread) void {
            self.stop.store(true, .release);
            gate_release.store(true, .release);
            thread.join();
        }
    };
    var col2: CollectedReq = .{ .gate_callback = true, .callback_trim_model = m };
    defer col2.gate_release.store(true, .release);
    try std.testing.expect(eng.submit.?(handle, 2, &req, col2.sink()).isOk());
    while (!col2.gate_hit.load(.acquire)) std.atomic.spinLoopHint();
    const before = m.trim_calls.load(.acquire);
    m.slow_trims = true;

    var loop: TrimLoop = .{ .handle = handle };
    const t1 = try std.Thread.spawn(.{}, TrimLoop.run, .{&loop});
    defer loop.end(&col2.gate_release, t1);
    const t2 = try std.Thread.spawn(.{}, TrimLoop.run, .{&loop});
    defer loop.end(&col2.gate_release, t2);
    while (loop.started.load(.acquire) < 2) std.atomic.spinLoopHint();
    // Time for both to queue their first trim. If one is late, the count is only lower.
    for (0..64) |_| std.Thread.yield() catch {};
    col2.gate_release.store(true, .release);
    col2.waitFinished();

    try std.testing.expectEqual(@as(usize, 5), col2.n_tokens);
    try std.testing.expect(col2.trim_calls_at_finish - before < 100);
}

test "E07: repetition-loop stop donates only keep_len up to loop_trim_start" {
    ensureMockRegistered();

    const eng: *const abi.Engine = &qe.builtin_engine;
    var th: TestHost = .{};
    const host = th.host();
    const o: abi.Open = .{
        .model_dir = abi.Str.of("mock://loop"),
        .model_type = .{},
        .config_json = .{},
        .context = 128,
        .max_concurrent = 1,
        .memory_budget = 0,
        .settings_json = .{},
        .options_json = .{},
        .host = &host,
    };
    var info: abi.Info = undefined;
    var v: abi.Verdict = .{};
    const handle = eng.open.?(&o, &info, &v) orelse return error.OpenFailed;
    defer eng.close.?(handle);

    const m = MockModel.last_opened.load(.acquire) orelse return error.TestUnexpectedResult;

    const prompt = [_]u32{0};
    var col: CollectedReq = .{};
    const req: abi.Request = .{
        .prompt = abi.span(u32, &prompt),
        .max_tokens = 64,
        .sampling = .{ .temperature = 0.0 },
        .cache = .{ .cold = true, .keep = true, .key = 0xE073 },
        .options_json = abi.Str.of("{\"detect_repetition_loop\":true,\"loop_min_period\":2,\"loop_max_period\":8,\"loop_min_repeats\":3,\"loop_min_total_tokens\":9}"),
    };
    try std.testing.expect(eng.submit.?(handle, 1, &req, col.sink()).isOk());
    col.waitFinished();

    try std.testing.expectEqual(abi.Reason.stop, col.reason);
    try std.testing.expectEqualStrings("repetition_loop", col.finishDetails());
    try std.testing.expectEqual(@as(u64, 0), col.loop_trim_start);
    // Several loop tokens were fed into KV, but keep_len MUST clamp to prompt_len + loop_trim_start (1).
    try std.testing.expect(m.last_free_slot_len.load(.acquire) > 1);
    try std.testing.expectEqual(@as(u32, 1), m.last_free_keep_len.load(.acquire));
    try std.testing.expectEqual(@as(u32, 0), m.cross_thread_violations.load(.monotonic));
}

test "quickengine: open OOM during worker workspace allocation fails cleanly without UAF or leaks" {
    var th: TestHost = .{};
    const host = th.host();
    const o: abi.Open = .{
        .model_dir = abi.Str.of("mock://spec"),
        .model_type = .{},
        .config_json = .{},
        .context = 128,
        .max_concurrent = 2,
        .memory_budget = 0,
        .settings_json = .{},
        .options_json = .{},
        .host = &host,
    };

    var succeeded_at: ?usize = null;
    for (0..64) |fail_idx| {
        var fa = std.testing.FailingAllocator.init(std.testing.allocator, .{ .fail_index = fail_idx });
        var info: abi.Info = undefined;
        var v: abi.Verdict = .{};
        if (runtime.EngineRuntime.openWithVtable(fa.allocator(), MockModel.vtable, &o, &info, &v)) |rt| {
            succeeded_at = fail_idx;
            rt.close();
            try std.testing.expect(MockModel.last_close_on_owner.load(.acquire));
            try std.testing.expectEqual(@as(u32, 0), MockModel.last_total_cross_thread.load(.acquire));
            break;
        } else {
            try std.testing.expectEqual(abi.Verdict.Code.failed, v.code);
            // Model must never remain leaked/open on a failed openWithVtable.
            try std.testing.expect(MockModel.last_opened.load(.acquire) == null);
            try std.testing.expectEqual(@as(u32, 0), MockModel.last_total_cross_thread.load(.acquire));
        }
    }
    // Must have exercised EngineRuntime + eos_owned + all WorkerBuffers allocations (at least 11 points).
    try std.testing.expect(succeeded_at != null);
    try std.testing.expect(succeeded_at.? >= 11);
}

test "quickengine: qs_engine_register_model rejects model_abi_version 1 and 2 vtables with clear diagnostic" {
    const before = qe.qs_engine_registered_model_count();
    var v1_vt = MockModel.vtable;
    v1_vt.version = 1;
    v1_vt.name = mv.QsModelVtable.encodeName("mock-v1-rejected");
    try std.testing.expectEqual(qe.QS_ENGINE_ERR_INVALID_ARG, qe.qs_engine_register_model(&v1_vt));
    try std.testing.expect(std.mem.indexOf(u8, qe.lastRegisterError(), "ABI v1") != null);
    try std.testing.expect(std.mem.indexOf(u8, qe.lastRegisterError(), "ABI v3") != null);

    var v2_vt = MockModel.vtable;
    v2_vt.version = 2;
    v2_vt.name = mv.QsModelVtable.encodeName("mock-v2-rejected");
    try std.testing.expectEqual(qe.QS_ENGINE_ERR_INVALID_ARG, qe.qs_engine_register_model(&v2_vt));
    try std.testing.expect(std.mem.indexOf(u8, qe.lastRegisterError(), "ABI v2") != null);
    try std.testing.expect(std.mem.indexOf(u8, qe.lastRegisterError(), "ABI v3") != null);
    try std.testing.expectEqual(before, qe.qs_engine_registered_model_count());

    // Invalid wire bool byte (>1) in QsModelInfo is refused by validate().
    var bad_info: mv.QsModelInfo = .{
        .name = mv.QsModelVtable.encodeName("m"),
        .version = mv.QsModelVtable.encodeVersion("1"),
        .has_prefix_cache = 2,
    };
    try std.testing.expect(!bad_info.validate());

    // Truncated buffer return (`ret > cap`): copyOutBytes returns required length; checkedCopyOutSlice returns null.
    var small_buf: [4]u8 = undefined;
    const req = abi.copyOutBytes("hello-world", &small_buf, small_buf.len);
    try std.testing.expectEqual(@as(usize, 11), req);
    try std.testing.expectEqualStrings("hell", &small_buf);
    try std.testing.expect(abi.checkedCopyOutSlice(u8, &small_buf, req) == null);
    var big_buf: [16]u8 = undefined;
    const req2 = abi.copyOutBytes("hello-world", &big_buf, big_buf.len);
    try std.testing.expectEqualStrings("hello-world", abi.checkedCopyOutSlice(u8, &big_buf, req2).?);
}

// ── ModelRegistry lifecycle tests (#339) ─────────────────────────────────────

test "quickengine registry R02: engine uses the registry copy after the caller frees its vtable" {
    ensureMockRegistered();

    const heap_vt = try std.heap.page_allocator.create(mv.QsModelVtable);
    heap_vt.* = MockModel.vtable;
    heap_vt.name = mv.QsModelVtable.encodeName("heap-r02-model");
    heap_vt.model_version = mv.QsModelVtable.encodeVersion("9.9.9");
    heap_vt.probe = struct {
        fn probe(model_dir: abi.Str, _: abi.Str, out: *abi.Verdict) callconv(.c) bool {
            if (std.mem.eql(u8, abi.items(u8, model_dir), "heap://r02")) {
                out.* = abi.Verdict.ok;
                return true;
            }
            out.* = abi.Verdict.refuse(.unsupported, "not heap r02");
            return false;
        }
    }.probe;

    try std.testing.expectEqual(qe.QS_ENGINE_OK, qe.qs_engine_register_model(heap_vt));

    const eng: *const abi.Engine = &qe.builtin_engine;
    var th: TestHost = .{};
    const host = th.host();
    const o: abi.Open = .{
        .model_dir = abi.Str.of("heap://r02"),
        .model_type = .{},
        .config_json = .{},
        .context = 32,
        .max_concurrent = 1,
        .memory_budget = 0,
        .settings_json = .{},
        .options_json = .{},
        .host = &host,
    };
    var info: abi.Info = undefined;
    var v: abi.Verdict = .{};
    const handle = eng.open.?(&o, &info, &v) orelse return error.OpenFailed;

    // Poison then free the caller's copy: probes and the engine must use the registry slot.
    @memset(std.mem.asBytes(heap_vt), 0x55);
    std.heap.page_allocator.destroy(heap_vt);

    try std.testing.expect(eng.probe.?(abi.Str.of("heap://r02"), .{}, &v));

    const prompt = [_]u32{ 1, 2, 3 };
    var col: CollectedReq = .{};
    const req: abi.Request = .{
        .prompt = abi.span(u32, &prompt),
        .max_tokens = 3,
        .sampling = .{ .temperature = 0.0 },
        .no_drafts = true,
        .cache = .{ .cold = true, .keep = false },
    };
    try std.testing.expect(eng.submit.?(handle, 1, &req, col.sink()).isOk());
    col.waitFinished();
    try std.testing.expectEqual(abi.Reason.length, col.reason);
    try std.testing.expectEqualSlices(u32, &.{ 4, 5, 6 }, col.emittedTokens());
    eng.close.?(handle);
    try std.testing.expect(MockModel.last_close_on_owner.load(.acquire));
    try std.testing.expectEqual(@as(u32, 0), MockModel.last_total_cross_thread.load(.acquire));
}

test "quickengine registry: register_model inline string bounds, NUL checks, and invalid args" {
    ensureMockRegistered();
    const before = qe.qs_engine_registered_model_count();

    try std.testing.expectEqual(qe.QS_ENGINE_ERR_ALREADY_REGISTERED, qe.qs_engine_register_model(&MockModel.vtable));
    try std.testing.expectEqual(qe.QS_ENGINE_ERR_INVALID_ARG, qe.qs_engine_register_model(null));
    try std.testing.expectEqual(before, qe.qs_engine_registered_model_count());

    var nonul_name = MockModel.vtable;
    nonul_name.name = @splat('n');
    try std.testing.expectEqual(qe.QS_ENGINE_ERR_INVALID_ARG, qe.qs_engine_register_model(&nonul_name));
    try std.testing.expectEqual(before, qe.qs_engine_registered_model_count());

    var nonul_version = MockModel.vtable;
    nonul_version.name = mv.QsModelVtable.encodeName("mock-nonul-version");
    nonul_version.model_version = @splat('v');
    try std.testing.expectEqual(qe.QS_ENGINE_ERR_INVALID_ARG, qe.qs_engine_register_model(&nonul_version));
    try std.testing.expectEqual(before, qe.qs_engine_registered_model_count());

    var empty_name = MockModel.vtable;
    empty_name.name = @splat(0);
    try std.testing.expectEqual(qe.QS_ENGINE_ERR_INVALID_ARG, qe.qs_engine_register_model(&empty_name));
    try std.testing.expectEqual(before, qe.qs_engine_registered_model_count());

    var exact_vt = MockModel.vtable;
    exact_vt.name = @splat('e');
    exact_vt.name[mv.MAX_MODEL_NAME_BYTES - 1] = 0;
    exact_vt.model_version = @splat('f');
    exact_vt.model_version[mv.MAX_MODEL_VERSION_BYTES - 1] = 0;
    try std.testing.expectEqual(qe.QS_ENGINE_OK, qe.qs_engine_register_model(&exact_vt));
    try std.testing.expectEqual(before + 1, qe.qs_engine_registered_model_count());
}

const RegistryRace = struct {
    const State = struct {
        start: std.atomic.Value(bool) = .init(false),
        done: std.atomic.Value(bool) = .init(false),
        full_seen: std.atomic.Value(bool) = .init(false),
        reader_errors: std.atomic.Value(u32) = .init(0),
        readers_ready: std.atomic.Value(u32) = .init(0),
        reader_iters: std.atomic.Value(u32) = .init(0),
        opens: std.atomic.Value(u32) = .init(0),
    };

    fn refusingProbe(_: abi.Str, _: abi.Str, out: *abi.Verdict) callconv(.c) bool {
        out.* = abi.Verdict.refuse(.unsupported, "tsan refusing model");
        return false;
    }

    const base_vt: mv.QsModelVtable = blk: {
        var vt = MockModel.vtable;
        vt.probe = refusingProbe;
        break :blk vt;
    };

    fn reader(st: *State) void {
        const e: abi.Engine = qe.builtin_engine;
        while (!st.start.load(.acquire)) std.atomic.spinLoopHint();
        _ = st.readers_ready.fetchAdd(1, .release);
        while (!st.done.load(.acquire)) {
            var v: abi.Verdict = .{};
            if (!e.probe.?(abi.Str.of("mock://default"), .{}, &v)) {
                _ = st.reader_errors.fetchAdd(1, .monotonic);
            }
            if (e.probe.?(abi.Str.of("tsan://unknown"), .{}, &v)) {
                _ = st.reader_errors.fetchAdd(1, .monotonic);
            }
            var th: TestHost = .{};
            const host = th.host();
            const o: abi.Open = .{
                .model_dir = abi.Str.of("mock://nodraft"),
                .model_type = .{},
                .config_json = .{},
                .context = 16,
                .max_concurrent = 1,
                .memory_budget = 0,
                .settings_json = .{},
                .options_json = .{},
                .host = &host,
            };
            var bytes: u64 = 0;
            if (!e.load_bytes.?(&o, &bytes).isOk()) _ = st.reader_errors.fetchAdd(1, .monotonic);
            if (e.contextFor()) |cf| {
                var ctx: u32 = 0;
                if (!cf(&o, &ctx).isOk()) _ = st.reader_errors.fetchAdd(1, .monotonic);
            }
            var info: abi.Info = undefined;
            if (e.open.?(&o, &info, &v)) |h| {
                e.close.?(h);
                _ = st.opens.fetchAdd(1, .monotonic);
            } else if (!std.mem.eql(u8, v.whySlice(), qe.ModelSlot.refusal)) { // another reader has the one model open
                _ = st.reader_errors.fetchAdd(1, .monotonic);
            }
            _ = st.reader_iters.fetchAdd(1, .release);
        }
    }

    fn registrar(st: *State) void {
        while (!st.start.load(.acquire)) std.atomic.spinLoopHint();
        // Wait until every reader has entered and completed at least one iteration so
        // registrations overlap live probes, open/close and engine reads.
        while (st.readers_ready.load(.acquire) < 4 or st.reader_iters.load(.acquire) < 4) {
            std.atomic.spinLoopHint();
        }
        var i: usize = 0;
        var name_buf: [64]u8 = undefined;
        while (true) : (i += 1) {
            const name = std.fmt.bufPrint(&name_buf, "tsan-model-{d}", .{i}) catch break;
            var vt = base_vt;
            vt.name = mv.QsModelVtable.encodeName(name);
            const rc = qe.qs_engine_register_model(&vt);
            if (rc == qe.QS_ENGINE_ERR_REGISTRY_FULL) {
                st.full_seen.store(true, .release);
                break;
            }
            if (rc != qe.QS_ENGINE_OK) {
                _ = st.reader_errors.fetchAdd(1, .monotonic);
                break;
            }
            for (0..20_000) |_| std.atomic.spinLoopHint();
        }
        st.done.store(true, .release);
    }
};

test "quickengine registry R04/R05: probes and engines race register until the registry is full" {
    ensureMockRegistered();

    const eng: *const abi.Engine = &qe.builtin_engine;
    var state: RegistryRace.State = .{};

    var readers: [4]std.Thread = undefined;
    for (&readers) |*t| t.* = try std.Thread.spawn(.{}, RegistryRace.reader, .{&state});
    const registrar = try std.Thread.spawn(.{}, RegistryRace.registrar, .{&state});
    state.start.store(true, .release);
    registrar.join();
    for (readers) |t| t.join();

    try std.testing.expect(state.full_seen.load(.acquire));
    try std.testing.expectEqual(@as(u32, 4), state.readers_ready.load(.acquire));
    try std.testing.expect(state.reader_iters.load(.acquire) > 0);
    try std.testing.expect(state.opens.load(.acquire) > 0);
    try std.testing.expectEqual(@as(u32, 0), state.reader_errors.load(.acquire));

    var v: abi.Verdict = .{};
    try std.testing.expect(eng.probe.?(abi.Str.of("mock://default"), .{}, &v));
    var full_vt = RegistryRace.base_vt;
    full_vt.name = mv.QsModelVtable.encodeName("tsan-model-full");
    try std.testing.expectEqual(qe.QS_ENGINE_ERR_REGISTRY_FULL, qe.qs_engine_register_model(&full_vt));
}

test "quickengine header: quickengine.h compiles cleanly and QS_ENGINE_* codes match Zig constants" {
    const qe_build_options = @import("build_options");
    const header = try std.Io.Dir.cwd().readFileAlloc(
        std.testing.io,
        qe_build_options.quickengine_header,
        std.testing.allocator,
        .limited(1024 * 1024),
    );
    defer std.testing.allocator.free(header);
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "quickengine.h", .data = header });

    const checks = std.fmt.comptimePrint(
        \\#include "quickengine.h"
        \\_Static_assert(QS_ENGINE_OK == {d}, "QS_ENGINE_OK mismatch");
        \\_Static_assert(QS_ENGINE_ERR_INVALID_ARG == {d}, "QS_ENGINE_ERR_INVALID_ARG mismatch");
        \\_Static_assert(QS_ENGINE_ERR_ALREADY_REGISTERED == {d}, "QS_ENGINE_ERR_ALREADY_REGISTERED mismatch");
        \\_Static_assert(QS_ENGINE_ERR_REGISTRY_FULL == {d}, "QS_ENGINE_ERR_REGISTRY_FULL mismatch");
        \\_Static_assert(QS_MODEL_ABI_VERSION == {d}, "QS_MODEL_ABI_VERSION mismatch");
        \\_Static_assert(QS_ENGINE_ABI_VERSION == {d}, "QS_ENGINE_ABI_VERSION mismatch");
        \\_Static_assert(QS_MAX_OPTIONS_SCHEMA_BYTES == {d}, "QS_MAX_OPTIONS_SCHEMA_BYTES mismatch");
        \\_Static_assert(__builtin_strcmp(QS_ENGINE_OPTIONS_SCHEMA_SYMBOL, "{s}") == 0, "QS_ENGINE_OPTIONS_SCHEMA_SYMBOL mismatch");
        \\
    , .{
        qe.QS_ENGINE_OK,
        qe.QS_ENGINE_ERR_INVALID_ARG,
        qe.QS_ENGINE_ERR_ALREADY_REGISTERED,
        qe.QS_ENGINE_ERR_REGISTRY_FULL,
        qe.model_abi_version,
        qe.version,
        qe.MAX_OPTIONS_SCHEMA_BYTES,
        qe.OPTIONS_SCHEMA_SYMBOL,
    });
    try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "check_codes.c", .data = checks });

    const dir_path = try tmp.dir.realPathFileAlloc(std.testing.io, ".", std.testing.allocator);
    defer std.testing.allocator.free(dir_path);

    const header_argv: []const []const u8 = &.{ "cc", "-std=c11", "-Wall", "-Wextra", "-Werror", "-fsyntax-only", "-x", "c", "quickengine.h" };
    const codes_argv: []const []const u8 = &.{ "cc", "-std=c11", "-Wall", "-Wextra", "-Werror", "-fsyntax-only", "-x", "c", "-I.", "check_codes.c" };
    for ([_][]const []const u8{ header_argv, codes_argv }, 0..) |argv, idx| {
        const res = std.process.run(std.testing.allocator, std.testing.io, .{
            .argv = argv,
            .cwd = .{ .path = dir_path },
        }) catch |err| {
            std.debug.print("quickengine header check: cc spawn failed ({t}) at step {d}\n", .{ err, idx });
            return err;
        };
        defer std.testing.allocator.free(res.stdout);
        defer std.testing.allocator.free(res.stderr);
        const ok = switch (res.term) {
            .exited => |code| code == 0,
            else => false,
        };
        if (!ok) {
            std.debug.print("quickengine header check step {d} failed:\n{s}\n", .{ idx, res.stderr });
        }
        try std.testing.expect(ok);
    }
}

test "quickengine e2e (#465): runtime stochastic speculative verify ignores scalar out_draft_probs and matches target p" {
    ensureMockRegistered();

    const eng: *const abi.Engine = &qe.builtin_engine;
    var th: TestHost = .{};
    const host = th.host();
    const o: abi.Open = .{
        .model_dir = abi.Str.of("mock://bias-465"),
        .model_type = .{},
        .config_json = .{},
        .context = 256,
        .max_concurrent = 1,
        .memory_budget = 0,
        .settings_json = .{},
        .options_json = .{},
        .host = &host,
    };
    var info: abi.Info = undefined;
    var v: abi.Verdict = .{};
    const handle = eng.open.?(&o, &info, &v) orelse return error.OpenFailed;
    defer eng.close.?(handle);

    const target_p = [3]f64{ 0.3, 0.3, 0.4 };
    const prompt = [_]u32{0};
    var counts = [_]usize{ 0, 0, 0 };
    var total_spec_tokens: usize = 0;
    const n_reqs: u64 = 200;
    const max_toks: u32 = 129; // 1 prefill token + 128 speculative decode tokens

    for (0..n_reqs) |ri| {
        var col: CollectedReq = .{};
        const req: abi.Request = .{
            .prompt = abi.span(u32, &prompt),
            .max_tokens = max_toks,
            .sampling = .{ .temperature = 1.0, .seed = 0x4650_0000 + ri, .seeded = true },
            .no_drafts = false,
            .cache = .{ .cold = true, .keep = false },
        };
        try std.testing.expect(eng.submit.?(handle, 10_000 + ri, &req, col.sink()).isOk());
        col.waitFinished();
        try std.testing.expect(col.stats.drafted > 0);
        const toks = col.emittedTokens();
        // Skip token 0 (sampled from prefill), count only speculative decode tokens.
        for (toks[1..]) |tok| {
            try std.testing.expect(tok < 3);
            counts[tok] += 1;
            total_spec_tokens += 1;
        }
    }
    try std.testing.expect(total_spec_tokens >= 20_000);
    for (0..3) |t| {
        const emp = @as(f64, @floatFromInt(counts[t])) / @as(f64, @floatFromInt(total_spec_tokens));
        try std.testing.expectApproxEqAbs(target_p[t], emp, 0.010);
    }
}

test "quickengine e2e (#465): worker-path speculative with penalties, bias, and EOS matches plain greedy bit-for-bit" {
    ensureMockRegistered();

    const eng: *const abi.Engine = &qe.builtin_engine;
    var th: TestHost = .{};
    const host = th.host();
    const o: abi.Open = .{
        .model_dir = abi.Str.of("mock://spec"),
        .model_type = .{},
        .config_json = .{},
        .context = 256,
        .max_concurrent = 2,
        .memory_budget = 0,
        .settings_json = .{},
        .options_json = .{},
        .host = &host,
    };
    var info: abi.Info = undefined;
    var v: abi.Verdict = .{};
    const handle = eng.open.?(&o, &info, &v) orelse return error.OpenFailed;
    defer eng.close.?(handle);

    const prompt = [_]u32{ 1, 2, 3, 4 };
    const biases = [_]abi.Bias{
        .{ .token = 7, .bias = 6.0 },
        .{ .token = 9, .bias = -8.0 },
    };
    const greedy_shaped: abi.Sampling = .{
        .temperature = 0.0,
        .repeat_penalty = 1.6,
        .frequency_penalty = 0.3,
        .presence_penalty = 0.2,
        .logit_bias = abi.span(abi.Bias, &biases),
    };

    // 1. Greedy speculative vs plain decode with penalties and bias must match bit-for-bit.
    var plain: CollectedReq = .{};
    var spec: CollectedReq = .{};
    const req_plain: abi.Request = .{
        .prompt = abi.span(u32, &prompt),
        .max_tokens = 24,
        .sampling = greedy_shaped,
        .no_drafts = true,
        .cache = .{ .cold = true, .keep = false },
    };
    const req_spec: abi.Request = .{
        .prompt = abi.span(u32, &prompt),
        .max_tokens = 24,
        .sampling = greedy_shaped,
        .no_drafts = false,
        .cache = .{ .cold = true, .keep = false },
    };
    try std.testing.expect(eng.submit.?(handle, 20_001, &req_plain, plain.sink()).isOk());
    plain.waitFinished();
    try std.testing.expect(eng.submit.?(handle, 20_002, &req_spec, spec.sink()).isOk());
    spec.waitFinished();
    try std.testing.expectEqual(@as(usize, 24), plain.emittedTokens().len);
    try std.testing.expectEqualSlices(u32, plain.emittedTokens(), spec.emittedTokens());
    try std.testing.expect(spec.stats.drafted > 0);

    // 2. Same shaping with custom EOS {8, 12}: both stop with .stop and emit identical prefix.
    const eos_toks = [_]u32{ 8, 12 };
    var plain_eos: CollectedReq = .{};
    var spec_eos: CollectedReq = .{};
    const req_plain_eos: abi.Request = .{
        .prompt = abi.span(u32, &prompt),
        .max_tokens = 24,
        .sampling = greedy_shaped,
        .eos = abi.span(u32, &eos_toks),
        .no_drafts = true,
        .cache = .{ .cold = true, .keep = false },
    };
    const req_spec_eos: abi.Request = .{
        .prompt = abi.span(u32, &prompt),
        .max_tokens = 24,
        .sampling = greedy_shaped,
        .eos = abi.span(u32, &eos_toks),
        .no_drafts = false,
        .cache = .{ .cold = true, .keep = false },
    };
    try std.testing.expect(eng.submit.?(handle, 20_003, &req_plain_eos, plain_eos.sink()).isOk());
    plain_eos.waitFinished();
    try std.testing.expect(eng.submit.?(handle, 20_004, &req_spec_eos, spec_eos.sink()).isOk());
    spec_eos.waitFinished();
    try std.testing.expectEqual(abi.Reason.stop, plain_eos.reason);
    try std.testing.expectEqual(abi.Reason.stop, spec_eos.reason);
    try std.testing.expectEqualSlices(u32, plain_eos.emittedTokens(), spec_eos.emittedTokens());
    try std.testing.expect(spec_eos.stats.drafted > 0);

    // 3. Seeded stochastic with strong negative bias (-1e9 on token 9): never emits token 9.
    const ban_bias = [_]abi.Bias{.{ .token = 9, .bias = -1e9 }};
    var total_toks: usize = 0;
    for (0..80) |ri| {
        var col: CollectedReq = .{};
        const req: abi.Request = .{
            .prompt = abi.span(u32, &prompt),
            .max_tokens = 17,
            .sampling = .{
                .temperature = 1.0,
                .repeat_penalty = 1.6,
                .frequency_penalty = 0.3,
                .presence_penalty = 0.2,
                .logit_bias = abi.span(abi.Bias, &ban_bias),
                .seed = 0x4655_0000 + ri,
                .seeded = true,
            },
            .no_drafts = false,
            .cache = .{ .cold = true, .keep = false },
        };
        try std.testing.expect(eng.submit.?(handle, 21_000 + ri, &req, col.sink()).isOk());
        col.waitFinished();
        try std.testing.expect(col.stats.drafted > 0);
        for (col.emittedTokens()) |tok| {
            try std.testing.expect(tok != 9);
            try std.testing.expect(tok < 32);
            total_toks += 1;
        }
    }
    try std.testing.expect(total_toks > 0);
}

test "quickengine R12: open, load_bytes, and context_for fail closed on non-empty Open.settings_json and Open.options_json" {
    ensureMockRegistered();

    const eng: *const abi.Engine = &qe.builtin_engine;
    var th: TestHost = .{};
    const host = th.host();
    const base_open: abi.Open = .{
        .model_dir = abi.Str.of("mock://r12"),
        .model_type = .{},
        .config_json = .{},
        .context = 256,
        .max_concurrent = 2,
        .memory_budget = 0,
        .settings_json = .{},
        .options_json = .{},
        .host = &host,
    };

    // 1. Both empty -> succeeds.
    {
        var info: abi.Info = undefined;
        var v: abi.Verdict = .{};
        const handle = eng.open.?(&base_open, &info, &v) orelse return error.OpenFailed;
        defer eng.close.?(handle);
        try std.testing.expect(v.isOk());
    }

    // 2. Non-empty settings_json (reserved) -> .unsupported across open, load_bytes, context_for.
    {
        var o = base_open;
        o.settings_json = abi.Str.of("{\"x\":1}");
        var info: abi.Info = undefined;
        var v: abi.Verdict = .{};
        try std.testing.expect(eng.open.?(&o, &info, &v) == null);
        try std.testing.expectEqual(abi.Verdict.Code.unsupported, v.code);

        var bytes: u64 = 0;
        try std.testing.expectEqual(abi.Verdict.Code.unsupported, eng.load_bytes.?(&o, &bytes).code);

        var ctx_out: u32 = 0;
        if (eng.contextFor()) |cf| {
            try std.testing.expectEqual(abi.Verdict.Code.unsupported, cf(&o, &ctx_out).code);
        }
    }

    // 3. Non-empty options_json (unknown keys; no open-time options supported yet) -> .unsupported.
    {
        var o = base_open;
        o.options_json = abi.Str.of("{\"x\":1}");
        var info: abi.Info = undefined;
        var v: abi.Verdict = .{};
        try std.testing.expect(eng.open.?(&o, &info, &v) == null);
        try std.testing.expectEqual(abi.Verdict.Code.unsupported, v.code);

        var bytes: u64 = 0;
        try std.testing.expectEqual(abi.Verdict.Code.unsupported, eng.load_bytes.?(&o, &bytes).code);

        var ctx_out: u32 = 0;
        if (eng.contextFor()) |cf| {
            try std.testing.expectEqual(abi.Verdict.Code.unsupported, cf(&o, &ctx_out).code);
        }
    }

    // 4. S5: cuda_rms_threads in Open.options_json fails closed with .unsupported naming the option.
    {
        var o = base_open;
        o.options_json = abi.Str.of("{\"cuda_rms_threads\":\"128:32,512:64,2048:128,max:256\"}");
        var info: abi.Info = undefined;
        var v: abi.Verdict = .{};
        try std.testing.expect(eng.open.?(&o, &info, &v) == null);
        try std.testing.expectEqual(abi.Verdict.Code.unsupported, v.code);
        try std.testing.expect(std.mem.indexOf(u8, v.whySlice(), "cuda_rms_threads") != null);

        var bytes: u64 = 0;
        const lv = eng.load_bytes.?(&o, &bytes);
        try std.testing.expectEqual(abi.Verdict.Code.unsupported, lv.code);
        try std.testing.expect(std.mem.indexOf(u8, lv.whySlice(), "cuda_rms_threads") != null);

        var ctx_out: u32 = 0;
        if (eng.contextFor()) |cf| {
            const cv = cf(&o, &ctx_out);
            try std.testing.expectEqual(abi.Verdict.Code.unsupported, cv.code);
            try std.testing.expect(std.mem.indexOf(u8, cv.whySlice(), "cuda_rms_threads") != null);
        }
    }

    // 5. #1708: Open.options_json at depth 128 parses cleanly (reaches unknown-key check),
    //    while depth 129 fails closed with an explicit nesting-depth verdict.
    {
        const gpa = std.testing.allocator;
        const makeNested = struct {
            fn f(allocator: std.mem.Allocator, brackets: usize) ![]u8 {
                var aw: std.Io.Writer.Allocating = .init(allocator);
                errdefer aw.deinit();
                try aw.writer.writeAll("{\"x\":");
                for (0..brackets) |_| try aw.writer.writeByte('[');
                try aw.writer.writeByte('0');
                for (0..brackets) |_| try aw.writer.writeByte(']');
                try aw.writer.writeByte('}');
                return aw.toOwnedSlice();
            }
        }.f;

        const d128 = try makeNested(gpa, 127);
        defer gpa.free(d128);
        var o128 = base_open;
        o128.options_json = abi.Str.of(d128);
        var info128: abi.Info = undefined;
        var v128: abi.Verdict = .{};
        try std.testing.expect(eng.open.?(&o128, &info128, &v128) == null);
        try std.testing.expectEqual(abi.Verdict.Code.unsupported, v128.code);
        try std.testing.expect(std.mem.indexOf(u8, v128.whySlice(), "maximum JSON nesting depth") == null);

        const d129 = try makeNested(gpa, 128);
        defer gpa.free(d129);
        var o129 = base_open;
        o129.options_json = abi.Str.of(d129);
        var info129: abi.Info = undefined;
        var v129: abi.Verdict = .{};
        try std.testing.expect(eng.open.?(&o129, &info129, &v129) == null);
        try std.testing.expectEqual(abi.Verdict.Code.unsupported, v129.code);
        try std.testing.expect(std.mem.indexOf(u8, v129.whySlice(), "maximum JSON nesting depth (128)") != null);
    }
}

test "quickengine e2e (#471): submit refuses invalid Sampling at request boundary with zero events" {
    ensureMockRegistered();

    const eng: *const abi.Engine = &qe.builtin_engine;
    var th: TestHost = .{};
    const host = th.host();
    const o: abi.Open = .{
        .model_dir = abi.Str.of("mock://nodraft"),
        .model_type = .{},
        .config_json = .{},
        .context = 64,
        .max_concurrent = 2,
        .memory_budget = 0,
        .settings_json = .{},
        .options_json = .{},
        .host = &host,
    };
    var info: abi.Info = undefined;
    var v: abi.Verdict = .{};
    const handle = eng.open.?(&o, &info, &v) orelse return error.OpenFailed;
    defer eng.close.?(handle);

    const prompt = [_]u32{ 1, 2 };
    const nan = std.math.nan(f32);
    const pos_inf = std.math.inf(f32);
    const neg_inf = -std.math.inf(f32);
    const bad_bias_nan = [_]abi.Bias{ .{ .token = 0, .bias = 1.0 }, .{ .token = 1, .bias = nan } };
    const bad_bias_pos_inf = [_]abi.Bias{ .{ .token = 0, .bias = 1.0 }, .{ .token = 1, .bias = pos_inf } };
    const bad_bias_neg_inf = [_]abi.Bias{ .{ .token = 0, .bias = 1.0 }, .{ .token = 1, .bias = neg_inf } };

    const Case = struct {
        sampling: abi.Sampling,
        expected_field: []const u8,
    };
    const bad_cases = [_]Case{
        // temperature: finite and >= 0
        .{ .sampling = .{ .temperature = nan }, .expected_field = "temperature" },
        .{ .sampling = .{ .temperature = pos_inf }, .expected_field = "temperature" },
        .{ .sampling = .{ .temperature = neg_inf }, .expected_field = "temperature" },
        .{ .sampling = .{ .temperature = -0.1 }, .expected_field = "temperature" },
        // top_p: finite and in (0, 1]
        .{ .sampling = .{ .top_p = nan }, .expected_field = "top_p" },
        .{ .sampling = .{ .top_p = pos_inf }, .expected_field = "top_p" },
        .{ .sampling = .{ .top_p = neg_inf }, .expected_field = "top_p" },
        .{ .sampling = .{ .top_p = 0.0 }, .expected_field = "top_p" },
        .{ .sampling = .{ .top_p = -0.5 }, .expected_field = "top_p" },
        .{ .sampling = .{ .top_p = 1.01 }, .expected_field = "top_p" },
        // Greedy temperature=0 must NOT bypass validation of other fields.
        .{ .sampling = .{ .temperature = 0.0, .top_p = nan }, .expected_field = "top_p" },
        // min_p: finite and in [0, 1]
        .{ .sampling = .{ .min_p = nan }, .expected_field = "min_p" },
        .{ .sampling = .{ .min_p = pos_inf }, .expected_field = "min_p" },
        .{ .sampling = .{ .min_p = neg_inf }, .expected_field = "min_p" },
        .{ .sampling = .{ .min_p = -0.01 }, .expected_field = "min_p" },
        .{ .sampling = .{ .min_p = 1.01 }, .expected_field = "min_p" },
        // repeat_penalty: finite and > 0
        .{ .sampling = .{ .repeat_penalty = nan }, .expected_field = "repeat_penalty" },
        .{ .sampling = .{ .repeat_penalty = pos_inf }, .expected_field = "repeat_penalty" },
        .{ .sampling = .{ .repeat_penalty = neg_inf }, .expected_field = "repeat_penalty" },
        .{ .sampling = .{ .repeat_penalty = 0.0 }, .expected_field = "repeat_penalty" },
        .{ .sampling = .{ .repeat_penalty = -1.0 }, .expected_field = "repeat_penalty" },
        // frequency_penalty & presence_penalty: finite
        .{ .sampling = .{ .frequency_penalty = nan }, .expected_field = "frequency_penalty" },
        .{ .sampling = .{ .frequency_penalty = pos_inf }, .expected_field = "frequency_penalty" },
        .{ .sampling = .{ .frequency_penalty = neg_inf }, .expected_field = "frequency_penalty" },
        .{ .sampling = .{ .presence_penalty = nan }, .expected_field = "presence_penalty" },
        .{ .sampling = .{ .presence_penalty = pos_inf }, .expected_field = "presence_penalty" },
        .{ .sampling = .{ .presence_penalty = neg_inf }, .expected_field = "presence_penalty" },
        // logit_bias: non-null ptr when len > 0, and finite entries
        .{ .sampling = .{ .logit_bias = .{ .ptr = null, .len = 1 } }, .expected_field = "logit_bias" },
        .{ .sampling = .{ .logit_bias = abi.span(abi.Bias, &bad_bias_nan) }, .expected_field = "logit_bias" },
        .{ .sampling = .{ .logit_bias = abi.span(abi.Bias, &bad_bias_pos_inf) }, .expected_field = "logit_bias" },
        .{ .sampling = .{ .logit_bias = abi.span(abi.Bias, &bad_bias_neg_inf) }, .expected_field = "logit_bias" },
    };

    for (bad_cases, 0..) |tc, idx| {
        var col: CollectedReq = .{};
        const req: abi.Request = .{
            .prompt = abi.span(u32, &prompt),
            .max_tokens = 2,
            .sampling = tc.sampling,
        };
        const rv = eng.submit.?(handle, @intCast(500 + idx), &req, col.sink());
        try std.testing.expectEqual(abi.Verdict.Code.unsupported, rv.code);
        try std.testing.expect(std.mem.indexOf(u8, rv.whySlice(), tc.expected_field) != null);
        try std.testing.expectEqual(@as(usize, 0), col.n_events);
    }

    // Valid boundary values (including greedy 0.0, tiny positive 1e-45, min_p=1.0, finite bias) succeed.
    const ok_bias = [_]abi.Bias{.{ .token = 3, .bias = 0.5 }};
    const good_cases = [_]abi.Sampling{
        .{ .temperature = 0.0 },
        .{ .temperature = 1e-45 },
        .{ .temperature = 1.0, .top_p = 1e-6, .min_p = 0.0 },
        .{ .temperature = 1.0, .top_p = 1.0, .min_p = 1.0 },
        .{
            .temperature = 0.8,
            .repeat_penalty = 0.5,
            .frequency_penalty = -2.5,
            .presence_penalty = 2.5,
            .logit_bias = abi.span(abi.Bias, &ok_bias),
        },
    };
    for (good_cases, 0..) |cfg, idx| {
        var col: CollectedReq = .{};
        const req: abi.Request = .{
            .prompt = abi.span(u32, &prompt),
            .max_tokens = 2,
            .sampling = cfg,
            .cache = .{ .cold = true, .keep = false },
        };
        try std.testing.expect(eng.submit.?(handle, @intCast(600 + idx), &req, col.sink()).isOk());
        col.waitFinished();
        try std.testing.expectEqual(abi.Reason.length, col.reason);
        try std.testing.expectEqual(@as(usize, 2), col.emittedTokens().len);
    }
}

test "E04 (#409): submit refuses duplicate active (running or waiting) request IDs; reuse after finished succeeds" {
    ensureMockRegistered();

    const eng: *const abi.Engine = &qe.builtin_engine;
    var th: TestHost = .{};
    const host = th.host();
    const o: abi.Open = .{
        .model_dir = abi.Str.of("mock://e04"),
        .model_type = .{},
        .config_json = .{},
        .context = 128,
        .max_concurrent = 1,
        .memory_budget = 0,
        .settings_json = .{},
        .options_json = .{},
        .host = &host,
    };
    var info: abi.Info = undefined;
    var v: abi.Verdict = .{};
    const handle = eng.open.?(&o, &info, &v) orelse return error.OpenFailed;
    defer eng.close.?(handle);

    const prompt = [_]u32{ 1, 2 };
    const req: abi.Request = .{
        .prompt = abi.span(u32, &prompt),
        .max_tokens = 4,
        .sampling = .{ .temperature = 0.0 },
        .no_drafts = true,
        .cache = .{ .cold = true, .keep = false },
    };

    // 1. Hold request id=7 in `.running` via callback gate.
    var running_col: CollectedReq = .{ .gate_callback = true };
    defer running_col.gate_release.store(true, .release);
    try std.testing.expect(eng.submit.?(handle, 7, &req, running_col.sink()).isOk());
    while (!running_col.gate_hit.load(.acquire)) {
        std.atomic.spinLoopHint();
    }

    // Duplicate id=7 while `.running` MUST be refused with `.unsupported` and zero events delivered.
    var dup_running: CollectedReq = .{};
    const v_dup_run = eng.submit.?(handle, 7, &req, dup_running.sink());
    try std.testing.expectEqual(abi.Verdict.Code.unsupported, v_dup_run.code);
    try std.testing.expect(std.mem.indexOf(u8, v_dup_run.whySlice(), "duplicate") != null);
    try std.testing.expectEqual(@as(usize, 0), dup_running.n_events);

    // 2. Queue request id=8 in `.waiting` (max_concurrent == 1, so id=8 stays waiting behind id=7).
    var waiting_col: CollectedReq = .{};
    try std.testing.expect(eng.submit.?(handle, 8, &req, waiting_col.sink()).isOk());

    // Duplicate id=8 while `.waiting` MUST be refused with `.unsupported` and zero events delivered.
    var dup_waiting: CollectedReq = .{};
    const v_dup_wait = eng.submit.?(handle, 8, &req, dup_waiting.sink());
    try std.testing.expectEqual(abi.Verdict.Code.unsupported, v_dup_wait.code);
    try std.testing.expect(std.mem.indexOf(u8, v_dup_wait.whySlice(), "duplicate") != null);
    try std.testing.expectEqual(@as(usize, 0), dup_waiting.n_events);

    // Cancel id=8 while waiting, then release id=7: id=7 completes normally, id=8 finishes cancelled.
    eng.cancel.?(handle, 8);
    running_col.gate_release.store(true, .release);
    running_col.waitFinished();
    waiting_col.waitFinished();

    try std.testing.expectEqual(abi.Reason.length, running_col.reason);
    try std.testing.expectEqual(@as(usize, 4), running_col.emittedTokens().len);
    try std.testing.expectEqual(abi.Reason.cancelled, waiting_col.reason);
    try std.testing.expectEqual(@as(usize, 0), dup_running.n_events);
    try std.testing.expectEqual(@as(usize, 0), dup_waiting.n_events);

    // 3. Reusing id=7 (after normal finish) and id=8 (after cancel) MUST both succeed cleanly.
    var reused_col: CollectedReq = .{};
    try std.testing.expect(eng.submit.?(handle, 7, &req, reused_col.sink()).isOk());
    reused_col.waitFinished();
    try std.testing.expectEqual(abi.Reason.length, reused_col.reason);
    try std.testing.expectEqual(@as(usize, 4), reused_col.emittedTokens().len);

    var reused_cancelled_col: CollectedReq = .{};
    try std.testing.expect(eng.submit.?(handle, 8, &req, reused_cancelled_col.sink()).isOk());
    reused_cancelled_col.waitFinished();
    try std.testing.expectEqual(abi.Reason.length, reused_cancelled_col.reason);
    try std.testing.expectEqual(@as(usize, 4), reused_cancelled_col.emittedTokens().len);
}

test "#1028: EngineRuntime.open refuses over-budget models BEFORE calling vtable.open" {
    ensureMockRegistered();

    const eng: *const abi.Engine = &qe.builtin_engine;
    var th: TestHost = .{};
    const host = th.host();

    // MockModel reports 16 MiB load_bytes; 8 MiB budget must refuse BEFORE MockModel.open runs!
    MockModel.last_opened.store(null, .release);
    const o_tight: abi.Open = .{
        .model_dir = abi.Str.of("mock://1028-tight"),
        .model_type = .{},
        .config_json = .{},
        .context = 128,
        .max_concurrent = 1,
        .memory_budget = 8 * 1024 * 1024,
        .settings_json = .{},
        .options_json = .{},
        .host = &host,
    };
    var info: abi.Info = undefined;
    var v: abi.Verdict = .{};
    try std.testing.expect(eng.open.?(&o_tight, &info, &v) == null);
    try std.testing.expectEqual(abi.Verdict.Code.failed, v.code);
    try std.testing.expectEqualStrings("the model needs 0.02 GiB of memory, but the limit is 0.00 GiB", v.whySlice());
    try std.testing.expectEqual(@as(?*MockModel, null), MockModel.last_opened.load(.acquire));

    // 16 MiB fits load_bytes, but the open model also holds 4096 bytes of cache. It is closed again (#1869).
    var o_cache = o_tight;
    o_cache.memory_budget = 16 * 1024 * 1024;
    v = .{};
    try std.testing.expect(eng.open.?(&o_cache, &info, &v) == null);
    try std.testing.expectEqualStrings("the loaded model holds 0.02 GiB of memory, but the limit is 0.01 GiB", v.whySlice());
    try std.testing.expectEqual(@as(?*MockModel, null), MockModel.last_opened.load(.acquire));

    // With room for the cache, and with 0 ("no budget"), it opens cleanly.
    for ([_]u64{ 16 * 1024 * 1024 + 4096, 0 }) |budget| {
        var o_fit = o_tight;
        o_fit.memory_budget = budget;
        v = .{};
        const handle = eng.open.?(&o_fit, &info, &v) orelse return error.OpenFailed;
        try std.testing.expect(MockModel.last_opened.load(.acquire) != null);
        eng.close.?(handle);
    }

    // Without a model, a request that names no context gets the default.
    var o_ctx = o_tight;
    o_ctx.model_dir = abi.Str.of("other://nope");
    o_ctx.context = 0;
    var ctx: u32 = 0;
    try std.testing.expect(eng.contextFor().?(&o_ctx, &ctx).isOk());
    try std.testing.expectEqual(qe.quickplan.DEFAULT_CONTEXT, ctx);
}

test "#409 E01: post-close calls, double close, and stale handle after slot reuse fail closed" {
    ensureMockRegistered();
    MockModel.post_close_hook_calls.store(0, .release);

    const eng: *const abi.Engine = &qe.builtin_engine;
    var th: TestHost = .{};
    const host = th.host();
    const o: abi.Open = .{
        .model_dir = abi.Str.of("mock://nodraft"),
        .model_type = .{},
        .config_json = .{},
        .context = 128,
        .max_concurrent = 2,
        .memory_budget = 0,
        .settings_json = .{},
        .options_json = .{},
        .host = &host,
    };
    var info: abi.Info = undefined;
    var v: abi.Verdict = .{};
    const h1 = eng.open.?(&o, &info, &v) orelse return error.OpenFailed;

    // Live calls work before close (copy-out hooks).
    var tok_buf: [8]u32 = @splat(0);
    var str_buf: [64]u8 = @splat(0);
    try std.testing.expectEqual(@as(usize, 4), eng.tokenize.?(h1, abi.Str.of("abcd"), false, &tok_buf, tok_buf.len));
    const tb_len = eng.token_bytes.?(h1, 1, &str_buf, str_buf.len);
    try std.testing.expectEqualStrings("tok", str_buf[0..tb_len]);
    const ct_len = eng.chat_template.?(h1, &str_buf, str_buf.len);
    try std.testing.expectEqualStrings("{{ prompt }}", str_buf[0..ct_len]);
    const rep_len = eng.report_json.?(h1, .props, &str_buf, str_buf.len);
    try std.testing.expectEqualStrings("{\"ok\":true}", str_buf[0..rep_len]);

    // Close once, then double-close: must be an idempotent no-op.
    eng.close.?(h1);
    eng.close.?(h1);

    // Every C-ABI entry on stale `h1` must fail closed without dereferencing freed memory.
    const prompt = [_]u32{ 1, 2, 3 };
    const req: abi.Request = .{
        .prompt = abi.span(u32, &prompt),
        .max_tokens = 2,
        .sampling = .{ .temperature = 0.0 },
    };
    var col: CollectedReq = .{};
    const sv = eng.submit.?(h1, 1, &req, col.sink());
    try std.testing.expectEqual(abi.Verdict.Code.failed, sv.code);
    try std.testing.expect(std.mem.indexOf(u8, sv.whySlice(), "closed") != null);
    try std.testing.expectEqual(@as(usize, 0), col.n_events);

    eng.cancel.?(h1, 1);
    var st: abi.Status = .{ .running = 99, .waiting = 99 };
    eng.status.?(h1, &st);
    try std.testing.expectEqual(@as(u32, 0), st.running);
    try std.testing.expectEqual(@as(u32, 0), st.waiting);

    var mem: abi.Memory = .{ .active = 99, .cache = 99, .peak = 99 };
    eng.memory.?(h1, &mem);
    try std.testing.expectEqual(@as(u64, 0), mem.active);
    try std.testing.expectEqual(@as(u64, 0), mem.cache);
    try std.testing.expectEqual(@as(u64, 0), mem.peak);

    try std.testing.expectEqual(@as(u64, 0), eng.trim.?(h1, 4096));
    try std.testing.expectEqual(@as(usize, 0), eng.tokenize.?(h1, abi.Str.of("abcd"), false, &tok_buf, tok_buf.len));
    try std.testing.expectEqual(@as(usize, 0), eng.token_bytes.?(h1, 1, &str_buf, str_buf.len));
    try std.testing.expectEqual(@as(usize, 0), eng.chat_template.?(h1, &str_buf, str_buf.len));
    try std.testing.expectEqual(@as(usize, 0), eng.report_json.?(h1, .props, &str_buf, str_buf.len));

    // Open a new engine `h2` reusing the freed slot at a bumped generation.
    v = .{};
    const h2 = eng.open.?(&o, &info, &v) orelse return error.OpenFailed;
    defer eng.close.?(h2);
    try std.testing.expect(h2 != h1);

    // Stale `h1` must still fail closed and must NOT close or disturb live `h2`.
    eng.close.?(h1);
    try std.testing.expectEqual(@as(usize, 0), eng.tokenize.?(h1, abi.Str.of("abcd"), false, &tok_buf, tok_buf.len));
    try std.testing.expectEqual(@as(usize, 4), eng.tokenize.?(h2, abi.Str.of("abcd"), false, &tok_buf, tok_buf.len));
    var col2: CollectedReq = .{};
    try std.testing.expect(eng.submit.?(h2, 42, &req, col2.sink()).isOk());
    col2.waitFinished();
    try std.testing.expectEqual(abi.Reason.length, col2.reason);
    try std.testing.expectEqual(@as(u32, 0), MockModel.post_close_hook_calls.load(.acquire));
}

test "one model per process: a second open is refused until the first is closed (#1627)" {
    ensureMockRegistered();

    const eng: *const abi.Engine = &qe.builtin_engine;
    var th: TestHost = .{};
    const host = th.host();
    const o: abi.Open = .{
        .model_dir = abi.Str.of("mock://nodraft"),
        .model_type = .{},
        .config_json = .{},
        .context = 128,
        .max_concurrent = 1,
        .memory_budget = 0,
        .settings_json = .{},
        .options_json = .{},
        .host = &host,
    };
    const Opener = struct {
        open_args: *const abi.Open,
        ready: *std.atomic.Value(u32),
        handle: ?*anyopaque = null,
        why: abi.Verdict = .{},

        fn run(self: *@This()) void {
            _ = self.ready.fetchAdd(1, .acq_rel);
            while (self.ready.load(.acquire) < 2) std.Thread.yield() catch {};
            var info: abi.Info = undefined;
            self.handle = eng.open.?(self.open_args, &info, &self.why);
        }
    };

    for (0..20) |_| {
        // A failed open gives the place back.
        var bad = o;
        bad.settings_json = abi.Str.of("{}");
        var info: abi.Info = undefined;
        var v: abi.Verdict = .{};
        try std.testing.expect(eng.open.?(&bad, &info, &v) == null);

        // Two threads at once: one of them gets it.
        var ready: std.atomic.Value(u32) = .init(0);
        var openers: [2]Opener = @splat(.{ .open_args = &o, .ready = &ready });
        const t = try std.Thread.spawn(.{}, Opener.run, .{&openers[0]});
        openers[1].run();
        t.join();
        defer for (openers) |x| if (x.handle) |h| eng.close.?(h);
        try std.testing.expect((openers[0].handle == null) != (openers[1].handle == null));
        const refused = if (openers[0].handle == null) &openers[0] else &openers[1];
        try std.testing.expectEqualStrings("this process already runs a model; start another process for the second one", refused.why.whySlice());

        v = .{};
        try std.testing.expect(eng.open.?(&o, &info, &v) == null);
    }
}

test "#409 E01 (TSan): concurrent submit/cancel/status/memory/trim/tokenize/report racing with double close" {
    ensureMockRegistered();
    MockModel.post_close_hook_calls.store(0, .release);

    const eng: *const abi.Engine = &qe.builtin_engine;
    var th: TestHost = .{};
    const host = th.host();
    const o: abi.Open = .{
        .model_dir = abi.Str.of("mock://nodraft"),
        .model_type = .{},
        .config_json = .{},
        .context = 128,
        .max_concurrent = 4,
        .memory_budget = 0,
        .settings_json = .{},
        .options_json = .{},
        .host = &host,
    };

    const NoopSink = struct {
        fn onEvent(ctx: *anyopaque, _: u64, ev: *const abi.Event) callconv(.c) abi.Action {
            const done_count: *std.atomic.Value(u32) = @ptrCast(@alignCast(ctx));
            if (ev.kind == .finished) {
                _ = done_count.fetchAdd(1, .release);
            }
            return .go;
        }
    };

    const RaceCtx = struct {
        eng: *const abi.Engine,
        handle: *anyopaque,
        go: std.atomic.Value(bool) = .init(false),
        stop: std.atomic.Value(bool) = .init(false),
        submitted_ok: std.atomic.Value(u32) = .init(0),
        finished_seen: std.atomic.Value(u32) = .init(0),
    };

    const Reader = struct {
        fn run(rc: *RaceCtx, tid: u64) void {
            while (!rc.go.load(.acquire)) std.atomic.spinLoopHint();
            const prompt = [_]u32{ 1, 2, 3, 4 };
            const req: abi.Request = .{
                .prompt = abi.span(u32, &prompt),
                .max_tokens = 2,
                .sampling = .{ .temperature = 0.0 },
            };
            const sink: abi.Sink = .{
                .ctx = @ptrCast(&rc.finished_seen),
                .event = NoopSink.onEvent,
            };
            var tok_buf: [8]u32 = @splat(0);
            var st: abi.Status = .{};
            var mem: abi.Memory = .{};
            var str_buf: [64]u8 = @splat(0);

            var iter: u64 = 0;
            while (!rc.stop.load(.acquire) and iter < 400) : (iter += 1) {
                const req_id = (tid << 32) | (iter + 1);
                if (rc.eng.submit.?(rc.handle, req_id, &req, sink).isOk()) {
                    _ = rc.submitted_ok.fetchAdd(1, .release);
                    if ((iter & 1) == 0) rc.eng.cancel.?(rc.handle, req_id);
                }
                rc.eng.status.?(rc.handle, &st);
                rc.eng.memory.?(rc.handle, &mem);
                _ = rc.eng.trim.?(rc.handle, 1024);
                _ = rc.eng.tokenize.?(rc.handle, abi.Str.of("race"), false, &tok_buf, tok_buf.len);
                _ = rc.eng.token_bytes.?(rc.handle, 1, &str_buf, str_buf.len);
                _ = rc.eng.chat_template.?(rc.handle, &str_buf, str_buf.len);
                _ = rc.eng.report_json.?(rc.handle, .props, &str_buf, str_buf.len);
            }
        }
    };

    const Closer = struct {
        fn run(rc: *RaceCtx) void {
            while (!rc.go.load(.acquire)) std.atomic.spinLoopHint();
            rc.eng.close.?(rc.handle);
        }
    };

    for (0..8) |_| {
        var info: abi.Info = undefined;
        var v: abi.Verdict = .{};
        const h = eng.open.?(&o, &info, &v) orelse return error.OpenFailed;

        var rc: RaceCtx = .{ .eng = eng, .handle = h };
        var readers: [4]std.Thread = undefined;
        for (0..readers.len) |ri| {
            readers[ri] = try std.Thread.spawn(.{}, Reader.run, .{ &rc, @as(u64, ri + 1) });
        }
        var closers: [2]std.Thread = undefined;
        for (0..closers.len) |ci| {
            closers[ci] = try std.Thread.spawn(.{}, Closer.run, .{&rc});
        }

        rc.go.store(true, .release);
        for (&closers) |*c_th| c_th.join();
        rc.stop.store(true, .release);
        for (&readers) |*r_th| r_th.join();

        try std.testing.expectEqual(rc.submitted_ok.load(.acquire), rc.finished_seen.load(.acquire));
    }

    try std.testing.expectEqual(@as(u32, 0), MockModel.post_close_hook_calls.load(.acquire));
}

test "#896 B2: Verdict.accept sanitizes invalid enum code and unterminated why without UB" {
    // 1. Valid verdict passes through unchanged.
    const good = abi.Verdict.refuse(.busy, "queue full");
    const acc_good = abi.Verdict.accept(good);
    try std.testing.expectEqual(abi.Verdict.Code.busy, acc_good.code);
    try std.testing.expectEqualStrings("queue full", acc_good.whySlice());

    // 2. Invalid enum tag byte (77) becomes .failed refusal.
    var bad_code_bytes: [@sizeOf(abi.Verdict)]u8 align(@alignOf(abi.Verdict)) = @splat(0);
    bad_code_bytes[@offsetOf(abi.Verdict, "code")] = 77;
    const raw_bad_code = @as(*const abi.Verdict, @ptrCast(&bad_code_bytes)).*;
    const acc_bad_code = abi.Verdict.accept(raw_bad_code);
    try std.testing.expectEqual(abi.Verdict.Code.failed, acc_bad_code.code);
    try std.testing.expect(std.mem.indexOf(u8, acc_bad_code.whySlice(), "invalid Verdict") != null);

    // 3. Unterminated `why` buffer becomes .failed refusal.
    var bad_why_bytes: [@sizeOf(abi.Verdict)]u8 align(@alignOf(abi.Verdict)) = @splat('X');
    bad_why_bytes[@offsetOf(abi.Verdict, "code")] = @backingInt(abi.Verdict.Code.unsupported);
    const raw_bad_why = @as(*const abi.Verdict, @ptrCast(&bad_why_bytes)).*;
    const acc_bad_why = abi.Verdict.accept(raw_bad_why);
    try std.testing.expectEqual(abi.Verdict.Code.failed, acc_bad_why.code);
    try std.testing.expect(std.mem.indexOf(u8, acc_bad_why.whySlice(), "invalid Verdict") != null);
}

// ── KLD Prompt-Logits Dump Causal Model & Tests ─────────────────────────────

const CausalDumpModel = struct {
    const vocab_size: usize = 16;
    const max_tokens_buf: usize = 256;

    chunk_size: u32,
    drop_last_chunk_row: bool = false,
    last_row_only: bool = false,
    fail_on_pos: u32 = std.math.maxInt(u32),
    slot_in_use: bool = false,
    slot_tokens: [max_tokens_buf]u32 = @splat(0),
    slot_len: u32 = 0,

    var g_chunk_size: std.atomic.Value(u32) = .init(4);
    var g_drop_last_chunk_row: std.atomic.Value(bool) = .init(false);
    var g_last_row_only: std.atomic.Value(bool) = .init(false);
    var g_fail_on_pos: std.atomic.Value(u32) = .init(std.math.maxInt(u32));
    var g_cancel_on_pos: std.atomic.Value(u32) = .init(std.math.maxInt(u32));
    var g_cancel_rt: ?*runtime.EngineRuntime = null;
    var g_cancel_id: u64 = 0;

    /// Deterministic causal logits for position `pos` depending on the full prefix `tokens[0..pos+1]`.
    fn fillCausalLogits(prefix: []const u32, dst: []f32) void {
        std.debug.assert(prefix.len > 0 and dst.len == vocab_size);
        var h: u64 = 0xcbf29ce484222325;
        for (prefix) |t| {
            h ^= @as(u64, t) +% 0x9e3779b97f4a7c15;
            h *%= 0x100000001b3;
        }
        const pos_u32: u32 = @intCast(prefix.len - 1);
        for (0..vocab_size) |v| {
            const mix = h ^ (@as(u64, v) *% 0xbf58476d1ce4e5b9) ^ (@as(u64, pos_u32) *% 0x94d049bb133111eb);
            const scaled: i32 = @as(i32, @intCast(mix & 0x3ff)) - 512;
            dst[v] = @as(f32, @floatFromInt(scaled)) / 64.0;
        }
        // Make argmax strictly deterministic and non-EOS (token 15 is EOS).
        const best: usize = @intCast((h >> 16) % (vocab_size - 1));
        dst[best] = 12.5 + @as(f32, @floatFromInt(pos_u32)) * 0.125;
    }

    fn probe(model_dir: abi.Str, _: abi.Str, out_v: *abi.Verdict) callconv(.c) bool {
        const s = abi.items(u8, model_dir);
        if (std.mem.startsWith(u8, s, "causal-dump://")) {
            out_v.* = abi.Verdict.ok;
            return true;
        }
        return false;
    }

    fn loadBytes(_: *const abi.Open, out_bytes: *u64) callconv(.c) abi.Verdict {
        out_bytes.* = 4096;
        return abi.Verdict.ok;
    }

    fn open(_: *const abi.Open, out_info: *mv.QsModelInfo, out_v: *abi.Verdict) callconv(.c) ?*anyopaque {
        const m = std.heap.smp_allocator.create(CausalDumpModel) catch {
            out_v.* = abi.Verdict.refuse(.failed, "oom");
            return null;
        };
        m.* = .{
            .chunk_size = g_chunk_size.load(.acquire),
            .drop_last_chunk_row = g_drop_last_chunk_row.load(.acquire),
            .last_row_only = g_last_row_only.load(.acquire),
            .fail_on_pos = g_fail_on_pos.load(.acquire),
        };
        const eos = [_]u32{vocab_size - 1};
        out_info.* = .{
            .vocab_size = vocab_size,
            .context_window = 256,
            .max_concurrent = 2,
            .prefill_chunk_size = m.chunk_size,
            .name = mv.QsModelVtable.encodeName("causal-dump-model"),
            .version = mv.QsModelVtable.encodeVersion("1.0.0"),
        };
        out_info.setEos(&eos);
        out_v.* = abi.Verdict.ok;
        return @ptrCast(m);
    }

    fn close(raw: *anyopaque) callconv(.c) void {
        const m: *CausalDumpModel = @ptrCast(@alignCast(raw));
        std.heap.smp_allocator.destroy(m);
    }

    fn allocSlot(
        raw: *anyopaque,
        _: u64,
        _: abi.Span(u32),
        _: *const abi.CacheHint,
        out_slot: *u64,
        out_cached: *u32,
    ) callconv(.c) abi.Verdict {
        const m: *CausalDumpModel = @ptrCast(@alignCast(raw));
        if (m.slot_in_use) return abi.Verdict.refuse(.busy, "busy");
        m.slot_in_use = true;
        m.slot_len = 0;
        out_slot.* = 1;
        out_cached.* = 0;
        return abi.Verdict.ok;
    }

    fn freeSlot(raw: *anyopaque, _: u64, _: u32, _: u64) callconv(.c) void {
        const m: *CausalDumpModel = @ptrCast(@alignCast(raw));
        m.slot_in_use = false;
        m.slot_len = 0;
    }

    fn rewindSlot(raw: *anyopaque, _: u64, new_len: u32) callconv(.c) abi.Verdict {
        const m: *CausalDumpModel = @ptrCast(@alignCast(raw));
        m.slot_len = new_len;
        return abi.Verdict.ok;
    }

    fn prefill(
        raw: *anyopaque,
        _: u64,
        tokens: abi.Span(u32),
        pos_offset: u32,
        is_last_chunk: bool,
        out_logits: ?[*]f32,
        out_logits_cap: usize,
        out_logits_len: *usize,
    ) callconv(.c) abi.Verdict {
        const m: *CausalDumpModel = @ptrCast(@alignCast(raw));
        out_logits_len.* = 0;
        const toks = abi.items(u32, tokens);
        if (pos_offset != m.slot_len) return abi.Verdict.refuse(.failed, "offset mismatch");
        if (pos_offset >= g_fail_on_pos.load(.acquire)) return abi.Verdict.refuse(.failed, "injected chunk failure");
        for (toks, 0..) |t, i| {
            m.slot_tokens[pos_offset + @as(u32, @intCast(i))] = t;
        }
        m.slot_len = pos_offset + @as(u32, @intCast(toks.len));

        if (out_logits) |dst| {
            if (m.last_row_only) {
                if (is_last_chunk and m.slot_len > 0) {
                    fillCausalLogits(m.slot_tokens[0..m.slot_len], dst[0..vocab_size]);
                    out_logits_len.* = vocab_size;
                }
                return abi.Verdict.ok;
            }
            const want_all = out_logits_cap >= toks.len * vocab_size and (!is_last_chunk or toks.len > 1);
            if (want_all) {
                const rows_to_write: usize = if (m.drop_last_chunk_row and toks.len > 1)
                    toks.len - 1
                else
                    toks.len;
                for (0..rows_to_write) |i| {
                    const end_pos = pos_offset + @as(u32, @intCast(i)) + 1;
                    fillCausalLogits(m.slot_tokens[0..end_pos], dst[i * vocab_size .. (i + 1) * vocab_size]);
                }
                out_logits_len.* = rows_to_write * vocab_size;
            } else if (is_last_chunk and m.slot_len > 0) {
                if (out_logits_cap < vocab_size) return abi.Verdict.refuse(.failed, "cap too small");
                fillCausalLogits(m.slot_tokens[0..m.slot_len], dst[0..vocab_size]);
                out_logits_len.* = vocab_size;
            }
        }
        if (pos_offset == g_cancel_on_pos.load(.acquire)) {
            if (g_cancel_rt) |rt_c| rt_c.cancel(g_cancel_id);
        }
        return abi.Verdict.ok;
    }

    fn decodeStep(
        raw: *anyopaque,
        _: abi.Span(u64),
        tokens: abi.Span(u32),
        out_logits: [*]f32,
        out_logits_cap: usize,
        out_logits_len: *usize,
    ) callconv(.c) abi.Verdict {
        const m: *CausalDumpModel = @ptrCast(@alignCast(raw));
        const toks = abi.items(u32, tokens);
        if (toks.len != 1 or out_logits_cap < vocab_size) return abi.Verdict.refuse(.failed, "bad decode");
        m.slot_tokens[m.slot_len] = toks[0];
        m.slot_len += 1;
        fillCausalLogits(m.slot_tokens[0..m.slot_len], out_logits[0..vocab_size]);
        out_logits_len.* = vocab_size;
        return abi.Verdict.ok;
    }

    fn memoryStats(_: *anyopaque, out: *abi.Memory) callconv(.c) void {
        out.* = .{ .active = 4096, .cache = 0, .peak = 4096 };
    }

    fn vtable() mv.QsModelVtable {
        return .{
            .name = mv.QsModelVtable.encodeName("causal-dump-model"),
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

test "quickengine: prompt_logits_dump bit-for-bit across chunk border, 0600, symlink/write fail-closed, and mutant" {
    const a = std.testing.allocator;
    const vt = CausalDumpModel.vtable();

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root_path = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}", .{&tmp.sub_path});
    defer a.free(root_path);

    const dump_path = try std.fmt.allocPrint(a, "{s}/kld_dump.bin", .{root_path});
    defer a.free(dump_path);
    const opts_json = try std.fmt.allocPrint(a, "{{\"prompt_logits_dump\":\"{s}\"}}", .{dump_path});
    defer a.free(opts_json);

    var th: TestHost = .{};
    const host = th.host();

    // 1. Off by default: Caps.prompt_logprobs is false and prompt_logprobs request is refused.
    {
        CausalDumpModel.g_chunk_size.store(4, .release);
        CausalDumpModel.g_drop_last_chunk_row.store(false, .release);
        const o: abi.Open = .{
            .model_dir = abi.Str.of("causal-dump://off"),
            .model_type = .{},
            .config_json = .{},
            .context = 128,
            .max_concurrent = 1,
            .memory_budget = 0,
            .settings_json = .{},
            .options_json = .{},
            .host = &host,
        };
        var info: abi.Info = undefined;
        var v: abi.Verdict = .{};
        const rt = runtime.EngineRuntime.openWithVtable(a, vt, &o, &info, &v) orelse return error.OpenFailed;
        defer rt.close();
        try std.testing.expect(!info.caps.prompt_logprobs);

        const prompt = [_]u32{ 1, 2, 3, 4, 5 };
        var sink = CollectedReq{};
        const req: abi.Request = .{
            .prompt = abi.span(u32, &prompt),
            .max_tokens = 1,
            .sampling = .{ .temperature = 0 },
            .logprobs = 1,
            .prompt_logprobs = true,
        };
        const sv = rt.submit(1, &req, sink.sink());
        try std.testing.expectEqual(abi.Verdict.Code.unsupported, sv.code);
    }

    // 2. Chunked prefill (chunk_size=4) over prompt_len=11 (chunks [0..4), [4..8), [8..11))
    //    matches single-step (chunk_size=1) bit-for-bit across all 10 rows and creates 0600 file.
    const prompt_11 = [_]u32{ 2, 7, 1, 13, 4, 9, 0, 11, 5, 8, 3 };
    var ref_logits: [10 * CausalDumpModel.vocab_size]f32 = undefined;
    {
        // Compute reference via real single-step engine path (chunk_size = 1).
        const ref_path = try std.fmt.allocPrint(a, "{s}/kld_ref_step1.bin", .{root_path});
        defer a.free(ref_path);
        const ref_opts = try std.fmt.allocPrint(a, "{{\"prompt_logits_dump\":\"{s}\"}}", .{ref_path});
        defer a.free(ref_opts);

        CausalDumpModel.g_chunk_size.store(1, .release);
        CausalDumpModel.g_drop_last_chunk_row.store(false, .release);
        const o: abi.Open = .{
            .model_dir = abi.Str.of("causal-dump://step1"),
            .model_type = .{},
            .config_json = .{},
            .context = 128,
            .max_concurrent = 1,
            .memory_budget = 0,
            .settings_json = .{},
            .options_json = abi.Str.of(ref_opts),
            .host = &host,
        };
        var info: abi.Info = undefined;
        var v: abi.Verdict = .{};
        const rt = runtime.EngineRuntime.openWithVtable(a, vt, &o, &info, &v) orelse return error.OpenFailed;
        defer rt.close();
        try std.testing.expect(info.caps.prompt_logprobs);

        var sink = CollectedReq{};
        const req: abi.Request = .{
            .prompt = abi.span(u32, &prompt_11),
            .max_tokens = 1,
            .sampling = .{ .temperature = 0 },
            .logprobs = 1,
            .prompt_logprobs = true,
        };
        try std.testing.expect(rt.submit(10, &req, sink.sink()).isOk());
        sink.waitFinished();
        try std.testing.expectEqual(abi.Reason.length, sink.reason);

        var loaded = try qe.logits_dump.readAllAlloc(a, ref_path, 1024 * 1024);
        defer loaded.deinit(a);
        try std.testing.expectEqual(@as(u32, 10), loaded.rows);
        try std.testing.expectEqual(@as(u32, CausalDumpModel.vocab_size), loaded.vocab);
        @memcpy(&ref_logits, loaded.logits);
    }

    {
        CausalDumpModel.g_chunk_size.store(4, .release);
        CausalDumpModel.g_drop_last_chunk_row.store(false, .release);
        const o: abi.Open = .{
            .model_dir = abi.Str.of("causal-dump://chunk4"),
            .model_type = .{},
            .config_json = .{},
            .context = 128,
            .max_concurrent = 1,
            .memory_budget = 0,
            .settings_json = .{},
            .options_json = abi.Str.of(opts_json),
            .host = &host,
        };
        var info: abi.Info = undefined;
        var v: abi.Verdict = .{};
        const rt = runtime.EngineRuntime.openWithVtable(a, vt, &o, &info, &v) orelse return error.OpenFailed;
        defer rt.close();
        try std.testing.expect(info.caps.prompt_logprobs);

        // File created via fsopen with exact mode 0600.
        var dir = try fsopen.openDir(a, fsopen.CWD, root_path, .{ .source = .typed, .max_bytes = 0 });
        defer dir.close();
        const st = try fsopen.statNoFollow(a, dir.fd, "kld_dump.bin");
        try std.testing.expectEqual(fsopen.Kind.file, st.kind);
        try std.testing.expectEqual(@as(u32, 0o600), st.mode & 0o777);

        var sink = CollectedReq{};
        const req: abi.Request = .{
            .prompt = abi.span(u32, &prompt_11),
            .max_tokens = 1,
            .sampling = .{ .temperature = 0 },
            .logprobs = 1,
            .prompt_logprobs = true,
        };
        try std.testing.expect(rt.submit(11, &req, sink.sink()).isOk());
        sink.waitFinished();
        try std.testing.expectEqual(abi.Reason.length, sink.reason);

        var loaded = try qe.logits_dump.readAllAlloc(a, dump_path, 1024 * 1024);
        defer loaded.deinit(a);
        try std.testing.expectEqual(@as(u32, 10), loaded.rows);
        try std.testing.expectEqual(@as(u32, CausalDumpModel.vocab_size), loaded.vocab);
        for (loaded.logits, ref_logits) |got, want| {
            try std.testing.expectEqual(@as(u32, @bitCast(want)), @as(u32, @bitCast(got)));
        }

        // Also test last-chunk-len=1 boundary (prompt_len=5, chunk_size=4 -> chunks [0..4), [4..5)).
        try tmp.dir.writeFile(runtime.io, .{ .sub_path = "kld_dump.bin", .data = "" });
        var sink5 = CollectedReq{};
        const req5: abi.Request = .{
            .prompt = abi.span(u32, prompt_11[0..5]),
            .max_tokens = 1,
            .sampling = .{ .temperature = 0 },
            .logprobs = 1,
            .prompt_logprobs = true,
        };
        try std.testing.expect(rt.submit(12, &req5, sink5.sink()).isOk());
        sink5.waitFinished();
        try std.testing.expectEqual(abi.Reason.length, sink5.reason);

        var loaded5 = try qe.logits_dump.readAllAlloc(a, dump_path, 1024 * 1024);
        defer loaded5.deinit(a);
        try std.testing.expectEqual(@as(u32, 4), loaded5.rows);
        for (loaded5.logits, ref_logits[0 .. 4 * CausalDumpModel.vocab_size]) |got, want| {
            try std.testing.expectEqual(@as(u32, @bitCast(want)), @as(u32, @bitCast(got)));
        }

        // Write error / symlink swap between requests fails the request closed.
        try fsopen.unlinkAtZ(dir.fd, "kld_dump.bin", false);
        try fsopen.createSymlinkAtZ(dir.fd, "kld_ref_step1.bin", "kld_dump.bin");
        var sink_swap = CollectedReq{};
        try std.testing.expect(rt.submit(13, &req5, sink_swap.sink()).isOk());
        sink_swap.waitFinished();
        try std.testing.expectEqual(abi.Reason.failed, sink_swap.reason);
    }

    // 3. Open-time file refusals: symlink, existing non-empty file, and existing mode wider than 0600;
    //    existing EMPTY file with mode 0600 is accepted.
    {
        const o: abi.Open = .{
            .model_dir = abi.Str.of("causal-dump://symlink"),
            .model_type = .{},
            .config_json = .{},
            .context = 128,
            .max_concurrent = 1,
            .memory_budget = 0,
            .settings_json = .{},
            .options_json = abi.Str.of(opts_json),
            .host = &host,
        };
        var info: abi.Info = undefined;
        var v: abi.Verdict = .{};
        try std.testing.expect(runtime.EngineRuntime.openWithVtable(a, vt, &o, &info, &v) == null);
        try std.testing.expectEqual(abi.Verdict.Code.failed, v.code);
        try std.testing.expect(std.mem.indexOf(u8, v.whySlice(), "symlink") != null);

        var dir = try fsopen.openDir(a, fsopen.CWD, root_path, .{ .source = .typed, .max_bytes = 0 });
        defer dir.close();

        // Existing non-empty 0600 file -> refused at open.
        const nonempty_path = try std.fmt.allocPrint(a, "{s}/kld_nonempty.bin", .{root_path});
        defer a.free(nonempty_path);
        const nonempty_opts = try std.fmt.allocPrint(a, "{{\"prompt_logits_dump\":\"{s}\"}}", .{nonempty_path});
        defer a.free(nonempty_opts);
        try fsopen.appendChunks(a, fsopen.CWD, nonempty_path, &.{"stale"}, 0o600, .{ .source = .output, .max_bytes = 0 });
        var o_ne = o;
        o_ne.options_json = abi.Str.of(nonempty_opts);
        try std.testing.expect(runtime.EngineRuntime.openWithVtable(a, vt, &o_ne, &info, &v) == null);
        try std.testing.expectEqual(abi.Verdict.Code.failed, v.code);
        try std.testing.expect(std.mem.indexOf(u8, v.whySlice(), "non-empty") != null);

        // Existing empty 0644 file -> refused at open (wider than 0600).
        const wide_path = try std.fmt.allocPrint(a, "{s}/kld_wide.bin", .{root_path});
        defer a.free(wide_path);
        const wide_opts = try std.fmt.allocPrint(a, "{{\"prompt_logits_dump\":\"{s}\"}}", .{wide_path});
        defer a.free(wide_opts);
        try tmp.dir.writeFile(runtime.io, .{ .sub_path = "kld_wide.bin", .data = "" });
        try fsopen.chmodAtZ(dir.fd, "kld_wide.bin", 0o644);
        var o_wide = o;
        o_wide.options_json = abi.Str.of(wide_opts);
        try std.testing.expect(runtime.EngineRuntime.openWithVtable(a, vt, &o_wide, &info, &v) == null);
        try std.testing.expectEqual(abi.Verdict.Code.failed, v.code);
        try std.testing.expect(std.mem.indexOf(u8, v.whySlice(), "0600") != null);

        // Existing empty 0600 file -> accepted at open (kld_run.sh pre-created empty file).
        try fsopen.chmodAtZ(dir.fd, "kld_wide.bin", 0o600);
        const rt_empty = runtime.EngineRuntime.openWithVtable(a, vt, &o_wide, &info, &v) orelse return error.OpenFailed;
        rt_empty.close();
    }

    // 3b. Last-row-only engine refuses clearly on the first echoed request, naming the engine
    //     and stating that it returns only the last row.
    {
        const lro_path = try std.fmt.allocPrint(a, "{s}/kld_lastrow_only.bin", .{root_path});
        defer a.free(lro_path);
        const lro_opts = try std.fmt.allocPrint(a, "{{\"prompt_logits_dump\":\"{s}\"}}", .{lro_path});
        defer a.free(lro_opts);

        CausalDumpModel.g_chunk_size.store(4, .release);
        CausalDumpModel.g_last_row_only.store(true, .release);
        defer CausalDumpModel.g_last_row_only.store(false, .release);

        const o: abi.Open = .{
            .model_dir = abi.Str.of("causal-dump://lro"),
            .model_type = .{},
            .config_json = .{},
            .context = 128,
            .max_concurrent = 1,
            .memory_budget = 0,
            .settings_json = .{},
            .options_json = abi.Str.of(lro_opts),
            .host = &host,
        };
        var info: abi.Info = undefined;
        var v: abi.Verdict = .{};
        const rt = runtime.EngineRuntime.openWithVtable(a, vt, &o, &info, &v) orelse return error.OpenFailed;
        defer rt.close();

        var sink = CollectedReq{};
        const req: abi.Request = .{
            .prompt = abi.span(u32, &prompt_11),
            .max_tokens = 1,
            .sampling = .{ .temperature = 0 },
            .logprobs = 1,
            .prompt_logprobs = true,
        };
        try std.testing.expect(rt.submit(130, &req, sink.sink()).isOk());
        sink.waitFinished();
        try std.testing.expectEqual(abi.Reason.failed, sink.reason);
        const why = sink.verdict.whySlice();
        try std.testing.expect(std.mem.indexOf(u8, why, "causal-dump-model") != null);
        try std.testing.expect(std.mem.indexOf(u8, why, "returns only the last row") != null);
    }

    // 3c. Rollback on mid-prompt error: request 1 succeeds, then request 2 writes chunk 0
    //     and fails on chunk 1 -> dump file is truncated back to request 1's exact size.
    {
        const rb2_path = try std.fmt.allocPrint(a, "{s}/kld_rollback.bin", .{root_path});
        defer a.free(rb2_path);
        const rb2_opts = try std.fmt.allocPrint(a, "{{\"prompt_logits_dump\":\"{s}\"}}", .{rb2_path});
        defer a.free(rb2_opts);

        CausalDumpModel.g_chunk_size.store(4, .release);
        CausalDumpModel.g_fail_on_pos.store(4, .release);
        defer CausalDumpModel.g_fail_on_pos.store(std.math.maxInt(u32), .release);

        const o2: abi.Open = .{
            .model_dir = abi.Str.of("causal-dump://rb"),
            .model_type = .{},
            .config_json = .{},
            .context = 128,
            .max_concurrent = 1,
            .memory_budget = 0,
            .settings_json = .{},
            .options_json = abi.Str.of(rb2_opts),
            .host = &host,
        };
        var info: abi.Info = undefined;
        var v: abi.Verdict = .{};
        const rt2 = runtime.EngineRuntime.openWithVtable(a, vt, &o2, &info, &v) orelse return error.OpenFailed;
        defer rt2.close();

        // 4-token prompt succeeds (single chunk pos=0 < 4 -> 3 rows written).
        var sink_ok = CollectedReq{};
        const req_ok: abi.Request = .{
            .prompt = abi.span(u32, prompt_11[0..4]),
            .max_tokens = 1,
            .sampling = .{ .temperature = 0 },
            .logprobs = 1,
            .prompt_logprobs = true,
        };
        try std.testing.expect(rt2.submit(132, &req_ok, sink_ok.sink()).isOk());
        sink_ok.waitFinished();
        try std.testing.expectEqual(abi.Reason.length, sink_ok.reason);
        const wm = try qe.logits_dump.currentSize(a, rb2_path);
        try std.testing.expect(wm > 0);

        // 11-token prompt writes chunk 0 ([0..4)), then fails at chunk 1 (pos=4) -> truncated back to wm!
        var sink_fail = CollectedReq{};
        const req_fail: abi.Request = .{
            .prompt = abi.span(u32, &prompt_11),
            .max_tokens = 1,
            .sampling = .{ .temperature = 0 },
            .logprobs = 1,
            .prompt_logprobs = true,
        };
        try std.testing.expect(rt2.submit(133, &req_fail, sink_fail.sink()).isOk());
        sink_fail.waitFinished();
        try std.testing.expectEqual(abi.Reason.failed, sink_fail.reason);
        try std.testing.expectEqual(wm, try qe.logits_dump.currentSize(a, rb2_path));

        var loaded_rb = try qe.logits_dump.readAllAlloc(a, rb2_path, 1024 * 1024);
        defer loaded_rb.deinit(a);
        try std.testing.expectEqual(@as(u32, 3), loaded_rb.rows);

        // 3d. Cancel during multi-chunk prefill (between chunk 0 and chunk 1) rolls back to wm.
        CausalDumpModel.g_fail_on_pos.store(std.math.maxInt(u32), .release);
        CausalDumpModel.g_cancel_rt = rt2;
        CausalDumpModel.g_cancel_id = 134;
        CausalDumpModel.g_cancel_on_pos.store(0, .release);
        defer {
            CausalDumpModel.g_cancel_on_pos.store(std.math.maxInt(u32), .release);
            CausalDumpModel.g_cancel_rt = null;
            CausalDumpModel.g_cancel_id = 0;
        }
        var sink_cancel_pf = CollectedReq{};
        try std.testing.expect(rt2.submit(134, &req_fail, sink_cancel_pf.sink()).isOk());
        sink_cancel_pf.waitFinished();
        try std.testing.expectEqual(abi.Reason.cancelled, sink_cancel_pf.reason);
        try std.testing.expectEqual(wm, try qe.logits_dump.currentSize(a, rb2_path));

        // 3e. Cancel AFTER prefill completes (e.g., stop-sequence cancel during decode) KEEPS the complete prompt record.
        CausalDumpModel.g_cancel_on_pos.store(std.math.maxInt(u32), .release);
        const CancelAfterPrefillSink = struct {
            rt: *runtime.EngineRuntime,
            done: std.atomic.Value(bool) = .init(false),
            reason: abi.Reason = .stop,

            fn onEvent(raw: *anyopaque, id: u64, ev: *const abi.Event) callconv(.c) abi.Action {
                const self: *@This() = @ptrCast(@alignCast(raw));
                switch (ev.kind) {
                    .tokens => {
                        self.rt.cancel(id);
                        return .stop;
                    },
                    .finished => {
                        self.reason = ev.reason;
                        self.done.store(true, .release);
                    },
                    else => {},
                }
                return .go;
            }
        };
        var post_sink: CancelAfterPrefillSink = .{ .rt = rt2 };
        const req_post_cancel: abi.Request = .{
            .prompt = abi.span(u32, prompt_11[0..6]),
            .max_tokens = 8,
            .sampling = .{ .temperature = 0 },
            .logprobs = 1,
            .prompt_logprobs = true,
        };
        try std.testing.expect(rt2.submit(135, &req_post_cancel, .{
            .ctx = @ptrCast(&post_sink),
            .event = CancelAfterPrefillSink.onEvent,
        }).isOk());
        while (!post_sink.done.load(.acquire)) std.atomic.spinLoopHint();
        try std.testing.expect(post_sink.reason == .cancelled or post_sink.reason == .stop);

        var loaded_kept = try qe.logits_dump.readAllAlloc(a, rb2_path, 1024 * 1024);
        defer loaded_kept.deinit(a);
        try std.testing.expectEqual(@as(u32, 3 + 5), loaded_kept.rows);
    }

    // 4. Mutant test (drops the last row of a chunk):
    //    (a) Model returning chunk_len - 1 rows fails closed inside EngineRuntime.
    {
        const mut_path = try std.fmt.allocPrint(a, "{s}/kld_mutant_model.bin", .{root_path});
        defer a.free(mut_path);
        const mut_opts = try std.fmt.allocPrint(a, "{{\"prompt_logits_dump\":\"{s}\"}}", .{mut_path});
        defer a.free(mut_opts);

        CausalDumpModel.g_chunk_size.store(4, .release);
        CausalDumpModel.g_drop_last_chunk_row.store(true, .release);
        defer CausalDumpModel.g_drop_last_chunk_row.store(false, .release);

        const o: abi.Open = .{
            .model_dir = abi.Str.of("causal-dump://mutant"),
            .model_type = .{},
            .config_json = .{},
            .context = 128,
            .max_concurrent = 1,
            .memory_budget = 0,
            .settings_json = .{},
            .options_json = abi.Str.of(mut_opts),
            .host = &host,
        };
        var info: abi.Info = undefined;
        var v: abi.Verdict = .{};
        const rt = runtime.EngineRuntime.openWithVtable(a, vt, &o, &info, &v) orelse return error.OpenFailed;
        defer rt.close();

        var sink = CollectedReq{};
        const req: abi.Request = .{
            .prompt = abi.span(u32, &prompt_11),
            .max_tokens = 1,
            .sampling = .{ .temperature = 0 },
            .logprobs = 1,
            .prompt_logprobs = true,
        };
        try std.testing.expect(rt.submit(14, &req, sink.sink()).isOk());
        sink.waitFinished();
        try std.testing.expectEqual(abi.Reason.failed, sink.reason);
    }

    //    (b) Mutant writer that drops the last row of a chunk is caught by row-count & parity checks.
    {
        const mut_writer_path = try std.fmt.allocPrint(a, "{s}/kld_mutant_writer.bin", .{root_path});
        defer a.free(mut_writer_path);
        try qe.logits_dump.validatePath(a, mut_writer_path);

        // Chunk 0 ([0..4)) drops its last row (writes 3 instead of 4), chunk 1 ([4..8)) writes 4,
        // chunk 2 ([8..11)) writes 2 -> total 9 != 10 and row 3 diverges from reference!
        try qe.logits_dump.appendRows(a, mut_writer_path, 3, CausalDumpModel.vocab_size, ref_logits[0 .. 3 * CausalDumpModel.vocab_size]);
        try qe.logits_dump.appendRows(a, mut_writer_path, 4, CausalDumpModel.vocab_size, ref_logits[4 * CausalDumpModel.vocab_size .. 8 * CausalDumpModel.vocab_size]);
        try qe.logits_dump.appendRows(a, mut_writer_path, 2, CausalDumpModel.vocab_size, ref_logits[8 * CausalDumpModel.vocab_size .. 10 * CausalDumpModel.vocab_size]);

        var mut_loaded = try qe.logits_dump.readAllAlloc(a, mut_writer_path, 1024 * 1024);
        defer mut_loaded.deinit(a);
        try std.testing.expect(mut_loaded.rows != 10);
        // Row 3 of the mutant dump is actually reference row 4 (shifted), so bit-for-bit check catches it.
        const row3_off = 3 * CausalDumpModel.vocab_size;
        var any_diff = false;
        for (0..CausalDumpModel.vocab_size) |j| {
            if (@as(u32, @bitCast(mut_loaded.logits[row3_off + j])) != @as(u32, @bitCast(ref_logits[row3_off + j]))) {
                any_diff = true;
                break;
            }
        }
        try std.testing.expect(any_diff);
    }

    // 5. Concurrent two-request serialization: opening with max_concurrent=2 + prompt_logits_dump
    //    forces info.max_concurrent == 1, and two requests submitted at once produce two whole,
    //    separate, non-interleaved row sets across chunk borders.
    {
        const conc_path = try std.fmt.allocPrint(a, "{s}/kld_concurrent.bin", .{root_path});
        defer a.free(conc_path);
        const conc_opts = try std.fmt.allocPrint(a, "{{\"prompt_logits_dump\":\"{s}\"}}", .{conc_path});
        defer a.free(conc_opts);

        CausalDumpModel.g_chunk_size.store(4, .release);
        CausalDumpModel.g_drop_last_chunk_row.store(false, .release);

        const o: abi.Open = .{
            .model_dir = abi.Str.of("causal-dump://conc"),
            .model_type = .{},
            .config_json = .{},
            .context = 128,
            .max_concurrent = 2,
            .memory_budget = 0,
            .settings_json = .{},
            .options_json = abi.Str.of(conc_opts),
            .host = &host,
        };
        var info: abi.Info = undefined;
        var v: abi.Verdict = .{};
        const rt = runtime.EngineRuntime.openWithVtable(a, vt, &o, &info, &v) orelse return error.OpenFailed;
        defer rt.close();
        try std.testing.expectEqual(@as(u32, 1), info.max_concurrent);

        const prompt_a = [_]u32{ 1, 3, 5, 7, 9, 11 }; // 6 tokens -> 5 rows across chunk_size=4
        const prompt_b = [_]u32{ 2, 4, 6, 8, 10, 12, 14 }; // 7 tokens -> 6 rows across chunk_size=4

        var sink_a = CollectedReq{};
        var sink_b = CollectedReq{};
        const req_a: abi.Request = .{
            .prompt = abi.span(u32, &prompt_a),
            .max_tokens = 1,
            .sampling = .{ .temperature = 0 },
            .logprobs = 1,
            .prompt_logprobs = true,
        };
        const req_b: abi.Request = .{
            .prompt = abi.span(u32, &prompt_b),
            .max_tokens = 1,
            .sampling = .{ .temperature = 0 },
            .logprobs = 1,
            .prompt_logprobs = true,
        };

        try std.testing.expect(rt.submit(20, &req_a, sink_a.sink()).isOk());
        try std.testing.expect(rt.submit(21, &req_b, sink_b.sink()).isOk());
        sink_a.waitFinished();
        sink_b.waitFinished();
        try std.testing.expectEqual(abi.Reason.length, sink_a.reason);
        try std.testing.expectEqual(abi.Reason.length, sink_b.reason);

        var loaded = try qe.logits_dump.readAllAlloc(a, conc_path, 1024 * 1024);
        defer loaded.deinit(a);
        try std.testing.expectEqual(@as(u32, 11), loaded.rows);
        try std.testing.expectEqual(@as(u32, CausalDumpModel.vocab_size), loaded.vocab);

        var want_a: [5 * CausalDumpModel.vocab_size]f32 = undefined;
        for (0..5) |p| {
            CausalDumpModel.fillCausalLogits(prompt_a[0 .. p + 1], want_a[p * CausalDumpModel.vocab_size .. (p + 1) * CausalDumpModel.vocab_size]);
        }
        var want_b: [6 * CausalDumpModel.vocab_size]f32 = undefined;
        for (0..6) |p| {
            CausalDumpModel.fillCausalLogits(prompt_b[0 .. p + 1], want_b[p * CausalDumpModel.vocab_size .. (p + 1) * CausalDumpModel.vocab_size]);
        }

        const ab_match = std.mem.eql(u8, std.mem.sliceAsBytes(loaded.logits[0..want_a.len]), std.mem.sliceAsBytes(&want_a)) and
            std.mem.eql(u8, std.mem.sliceAsBytes(loaded.logits[want_a.len..]), std.mem.sliceAsBytes(&want_b));
        const ba_match = std.mem.eql(u8, std.mem.sliceAsBytes(loaded.logits[0..want_b.len]), std.mem.sliceAsBytes(&want_b)) and
            std.mem.eql(u8, std.mem.sliceAsBytes(loaded.logits[want_b.len..]), std.mem.sliceAsBytes(&want_a));
        try std.testing.expect(ab_match or ba_match);
    }
}

test "quickengine (#1668): Request.tool_gate forces opener at token 0 and after think_end with speculative resume" {
    const ToolGateSpecModel = struct {
        const vocab_size: u32 = 32;
        const eos_tok: u32 = 31;
        const think_end_tok: u32 = 4;
        const opener_toks = [_]u32{ 5, 6, 7 };

        var g_draft_calls: std.atomic.Value(u32) = .init(0);
        var g_emit_think_end_on_step: std.atomic.Value(u32) = .init(99);
        var g_last_rewind_kv_len: std.atomic.Value(u32) = .init(0);

        step_count: u32 = 0,
        kv_len: u32 = 0,

        fn probe(_: abi.Str, _: abi.Str, out: *abi.Verdict) callconv(.c) bool {
            out.* = abi.Verdict.ok;
            return true;
        }
        fn loadBytes(_: *const abi.Open, out_bytes: *u64) callconv(.c) abi.Verdict {
            out_bytes.* = 4096;
            return abi.Verdict.ok;
        }
        fn open(_: *const abi.Open, out_info: *mv.QsModelInfo, out_v: *abi.Verdict) callconv(.c) ?*anyopaque {
            const m = std.heap.smp_allocator.create(@This()) catch {
                out_v.* = abi.Verdict.refuse(.failed, "oom");
                return null;
            };
            m.* = .{};
            out_info.* = .{
                .vocab_size = vocab_size,
                .context_window = 128,
                .max_concurrent = 1,
                .prefill_chunk_size = 16,
                .max_draft_tokens = 2,
                .name = mv.QsModelVtable.encodeName("tool-gate-spec-model"),
                .version = mv.QsModelVtable.encodeVersion("1.0.0"),
            };
            out_info.setEos(&[_]u32{eos_tok});
            out_v.* = abi.Verdict.ok;
            return @ptrCast(m);
        }
        fn close(raw: *anyopaque) callconv(.c) void {
            const m: *@This() = @ptrCast(@alignCast(raw));
            std.heap.smp_allocator.destroy(m);
        }
        fn allocSlot(raw: *anyopaque, _: u64, _: abi.Span(u32), _: *const abi.CacheHint, out_slot: *u64, out_cached: *u32) callconv(.c) abi.Verdict {
            const m: *@This() = @ptrCast(@alignCast(raw));
            m.step_count = 0;
            m.kv_len = 0;
            out_slot.* = 1;
            out_cached.* = 0;
            return abi.Verdict.ok;
        }
        fn freeSlot(_: *anyopaque, _: u64, _: u32, _: u64) callconv(.c) void {}
        fn rewindSlot(raw: *anyopaque, _: u64, new_len: u32) callconv(.c) abi.Verdict {
            const m: *@This() = @ptrCast(@alignCast(raw));
            if (new_len < m.kv_len) {
                const dropped = m.kv_len - new_len;
                m.step_count -|= dropped;
            }
            m.kv_len = new_len;
            g_last_rewind_kv_len.store(new_len, .release);
            return abi.Verdict.ok;
        }
        fn preferredTok(step: u32) u32 {
            const te_step = g_emit_think_end_on_step.load(.acquire);
            if (step == te_step) return think_end_tok;
            return 10 + (step % 8);
        }
        fn fillLogits(dst: []f32, winner: u32) void {
            @memset(dst, -5.0);
            dst[winner] = 10.0;
        }
        fn prefill(raw: *anyopaque, _: u64, tokens: abi.Span(u32), _: u32, is_last: bool, out_logits: ?[*]f32, out_cap: usize, out_len: *usize) callconv(.c) abi.Verdict {
            const m: *@This() = @ptrCast(@alignCast(raw));
            m.kv_len += @intCast(tokens.len);
            if (is_last and out_logits != null and out_cap >= vocab_size) {
                fillLogits(out_logits.?[0..vocab_size], preferredTok(m.step_count));
                m.step_count += 1;
                out_len.* = vocab_size;
            } else {
                out_len.* = 0;
            }
            return abi.Verdict.ok;
        }
        fn decodeStep(raw: *anyopaque, _: abi.Span(u64), _: abi.Span(u32), out_logits: [*]f32, out_cap: usize, out_len: *usize) callconv(.c) abi.Verdict {
            const m: *@This() = @ptrCast(@alignCast(raw));
            if (out_cap < vocab_size) return abi.Verdict.refuse(.failed, "cap");
            m.kv_len += 1;
            fillLogits(out_logits[0..vocab_size], preferredTok(m.step_count));
            m.step_count += 1;
            out_len.* = vocab_size;
            return abi.Verdict.ok;
        }
        fn draftStep(raw: *anyopaque, _: u64, _: u32, budget: u32, out_drafts: [*]u32, _: ?[*]f32, out_n: *u32) callconv(.c) abi.Verdict {
            const m: *@This() = @ptrCast(@alignCast(raw));
            _ = g_draft_calls.fetchAdd(1, .acq_rel);
            const k = @min(budget, 2);
            for (0..k) |i| {
                out_drafts[i] = preferredTok(m.step_count + @as(u32, @intCast(i)));
            }
            out_n.* = k;
            return abi.Verdict.ok;
        }
        fn verifyStep(raw: *anyopaque, _: u64, _: u32, drafts: abi.Span(u32), out_logits: [*]f32, out_cap: usize, out_len: *usize) callconv(.c) abi.Verdict {
            const m: *@This() = @ptrCast(@alignCast(raw));
            const k = drafts.len;
            if (out_cap < (k + 1) * vocab_size) return abi.Verdict.refuse(.failed, "cap");
            m.kv_len += @intCast(1 + k);
            for (0..k + 1) |ri| {
                fillLogits(out_logits[ri * vocab_size .. (ri + 1) * vocab_size], preferredTok(m.step_count));
                m.step_count += 1;
            }
            out_len.* = (k + 1) * vocab_size;
            return abi.Verdict.ok;
        }
        fn memoryStats(_: *anyopaque, out: *abi.Memory) callconv(.c) void {
            out.* = .{};
        }
        fn vtable() mv.QsModelVtable {
            return .{
                .name = mv.QsModelVtable.encodeName("tool-gate-spec-model"),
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
                .draft_step = draftStep,
                .verify_step = verifyStep,
                .memory_stats = memoryStats,
            };
        }
    };

    const a = std.testing.allocator;
    var th: TestHost = .{};
    const host = th.host();
    const o: abi.Open = .{
        .model_dir = abi.Str.of("tool-gate://test"),
        .model_type = .{},
        .config_json = .{},
        .context = 128,
        .max_concurrent = 1,
        .memory_budget = 0,
        .settings_json = .{},
        .options_json = .{},
        .host = &host,
    };
    var info: abi.Info = undefined;
    var v: abi.Verdict = .{};
    const rt = runtime.EngineRuntime.openWithVtable(a, ToolGateSpecModel.vtable(), &o, &info, &v) orelse return error.OpenFailed;
    defer rt.close();
    try std.testing.expect(info.caps.tool_gate);
    try std.testing.expect(info.caps.drafts);

    const prompt = [_]u32{ 1, 2 };

    // 1. Invalid tool_gate (empty, names, undersized, >256, out-of-vocab opener/think_end) refused on submit.
    {
        var sink = CollectedReq{};
        const empty_tg: abi.ToolGate = .{ .opener = .{}, .names = .{} };
        const bad_req: abi.Request = .{ .prompt = abi.span(u32, &prompt), .max_tokens = 4, .tool_gate = &empty_tg };
        try std.testing.expect(!rt.submit(100, &bad_req, sink.sink()).isOk());

        const oob = [_]u32{ToolGateSpecModel.vocab_size};
        const oob_tg: abi.ToolGate = .{ .opener = abi.span(u32, &oob), .names = .{} };
        const oob_req: abi.Request = .{ .prompt = abi.span(u32, &prompt), .max_tokens = 4, .tool_gate = &oob_tg };
        try std.testing.expect(!rt.submit(101, &oob_req, sink.sink()).isOk());

        const fn_names = [_]abi.Str{abi.Str.of("get_weather")};
        const names_tg: abi.ToolGate = .{ .opener = abi.span(u32, &ToolGateSpecModel.opener_toks), .names = abi.span(abi.Str, &fn_names) };
        const names_v = rt.submit(104, &.{ .prompt = abi.span(u32, &prompt), .max_tokens = 4, .tool_gate = &names_tg }, sink.sink());
        try std.testing.expectEqual(abi.Verdict.Code.unsupported, names_v.code);
        try std.testing.expect(std.mem.indexOf(u8, std.mem.sliceTo(&names_v.why, 0), "names") != null);

        const small_tg: abi.ToolGate = .{ .size = @sizeOf(abi.ToolGate) - 1, .opener = abi.span(u32, &ToolGateSpecModel.opener_toks), .names = .{} };
        try std.testing.expectEqual(
            abi.Verdict.Code.unsupported,
            rt.submit(105, &.{ .prompt = abi.span(u32, &prompt), .max_tokens = 4, .tool_gate = &small_tg }, sink.sink()).code,
        );

        var too_long: [runtime.max_tool_gate_opener + 1]u32 = @splat(5);
        const long_tg: abi.ToolGate = .{ .opener = abi.span(u32, &too_long), .names = .{} };
        try std.testing.expectEqual(
            abi.Verdict.Code.unsupported,
            rt.submit(106, &.{ .prompt = abi.span(u32, &prompt), .max_tokens = 4, .tool_gate = &long_tg }, sink.sink()).code,
        );

        const oob_te_tg: abi.ToolGate = .{ .opener = abi.span(u32, &ToolGateSpecModel.opener_toks), .names = .{}, .think_end = ToolGateSpecModel.vocab_size };
        try std.testing.expectEqual(
            abi.Verdict.Code.unsupported,
            rt.submit(107, &.{ .prompt = abi.span(u32, &prompt), .max_tokens = 4, .tool_gate = &oob_te_tg }, sink.sink()).code,
        );
    }

    // 2. Immediate opener forcing (think_end == no_token): opener[0..3] forced at tokens 0..2,
    //    then speculative drafting immediately resumes for remaining tokens!
    {
        ToolGateSpecModel.g_draft_calls.store(0, .release);
        ToolGateSpecModel.g_emit_think_end_on_step.store(99, .release);
        var sink = CollectedReq{};
        const tg: abi.ToolGate = .{
            .opener = abi.span(u32, &ToolGateSpecModel.opener_toks),
            .names = .{},
            .think_end = abi.no_token,
        };
        const req: abi.Request = .{
            .prompt = abi.span(u32, &prompt),
            .max_tokens = 8,
            .sampling = .{ .temperature = 0 },
            .tool_gate = &tg,
        };
        try std.testing.expect(rt.submit(102, &req, sink.sink()).isOk());
        sink.waitFinished();
        try std.testing.expectEqual(abi.Reason.length, sink.reason);
        try std.testing.expectEqual(@as(usize, 8), sink.n_tokens);
        // First 3 tokens are exact forced opener [5, 6, 7].
        try std.testing.expectEqualSlices(u32, &ToolGateSpecModel.opener_toks, sink.tokens[0..3]);
        // Speculative drafting resumed right after opener completed!
        try std.testing.expect(ToolGateSpecModel.g_draft_calls.load(.acquire) >= 1);
    }

    // 3. Deferred opener forcing after think_end during speculative decoding:
    //    model emits tokens until step 2 == think_end (4), speculative verify truncates/rewinds
    //    right after think_end, forces opener [5, 6, 7], then resumes speculative drafting!
    {
        ToolGateSpecModel.g_draft_calls.store(0, .release);
        ToolGateSpecModel.g_emit_think_end_on_step.store(2, .release);
        var sink = CollectedReq{};
        const tg: abi.ToolGate = .{
            .opener = abi.span(u32, &ToolGateSpecModel.opener_toks),
            .names = .{},
            .think_end = ToolGateSpecModel.think_end_tok,
        };
        const req: abi.Request = .{
            .prompt = abi.span(u32, &prompt),
            .max_tokens = 9,
            .sampling = .{ .temperature = 0 },
            .tool_gate = &tg,
        };
        try std.testing.expect(rt.submit(103, &req, sink.sink()).isOk());
        sink.waitFinished();
        try std.testing.expectEqual(abi.Reason.length, sink.reason);
        try std.testing.expectEqual(@as(usize, 9), sink.n_tokens);
        // Tokens 0..1 are reasoning (10, 11), token 2 is think_end (4), tokens 3..5 are forced opener (5, 6, 7).
        try std.testing.expectEqualSlices(u32, &[_]u32{ 10, 11, 4, 5, 6, 7 }, sink.tokens[0..6]);
        try std.testing.expect(ToolGateSpecModel.g_draft_calls.load(.acquire) >= 2);
        // Rewind placed KV at prompt(2) + verify-committed(token0 + 11 = 2) = 4; `think_end` (4) is fed next.
        try std.testing.expectEqual(@as(u32, 4), ToolGateSpecModel.g_last_rewind_kv_len.load(.acquire));
        // Both accepted drafts up to think_end (11 and 4) plus post-opener accepted drafts are counted.
        try std.testing.expect(sink.stats.accepted >= 2);
    }

    // 4. max_tokens shorter than opener: emits exactly opener[0..max_tokens] and finishes with .length.
    {
        ToolGateSpecModel.g_draft_calls.store(0, .release);
        ToolGateSpecModel.g_emit_think_end_on_step.store(99, .release);
        var sink = CollectedReq{};
        const tg: abi.ToolGate = .{
            .opener = abi.span(u32, &ToolGateSpecModel.opener_toks),
            .names = .{},
            .think_end = abi.no_token,
        };
        try std.testing.expect(rt.submit(108, &.{
            .prompt = abi.span(u32, &prompt),
            .max_tokens = 2,
            .sampling = .{ .temperature = 0 },
            .tool_gate = &tg,
        }, sink.sink()).isOk());
        sink.waitFinished();
        try std.testing.expectEqual(abi.Reason.length, sink.reason);
        try std.testing.expectEqual(@as(usize, 2), sink.n_tokens);
        try std.testing.expectEqualSlices(u32, ToolGateSpecModel.opener_toks[0..2], sink.tokens[0..2]);
        try std.testing.expectEqual(@as(u32, 0), ToolGateSpecModel.g_draft_calls.load(.acquire));
    }

    // 5. Real `rt.cancel(id)` during opener forcing stops immediately without emitting remaining opener tokens.
    {
        ToolGateSpecModel.g_draft_calls.store(0, .release);
        ToolGateSpecModel.g_emit_think_end_on_step.store(99, .release);
        var sink = CollectedReq{ .gate_callback = true };
        const tg: abi.ToolGate = .{
            .opener = abi.span(u32, &ToolGateSpecModel.opener_toks),
            .names = .{},
            .think_end = abi.no_token,
        };
        try std.testing.expect(rt.submit(109, &.{
            .prompt = abi.span(u32, &prompt),
            .max_tokens = 8,
            .sampling = .{ .temperature = 0 },
            .tool_gate = &tg,
        }, sink.sink()).isOk());
        while (!sink.gate_hit.load(.acquire)) {
            std.Thread.yield() catch {};
        }
        rt.cancel(109);
        sink.gate_release.store(true, .release);
        sink.waitFinished();
        try std.testing.expectEqual(abi.Reason.cancelled, sink.reason);
        try std.testing.expectEqual(@as(usize, 1), sink.n_tokens);
        try std.testing.expectEqual(@as(u32, 5), sink.tokens[0]);
        try std.testing.expectEqual(@as(u32, 0), ToolGateSpecModel.g_draft_calls.load(.acquire));
    }

    // 6. A seed gives the same text with and without drafts, also after the forced opener.
    for ([_]u32{ 1, 2 }) |think_end_step| {
        ToolGateSpecModel.g_emit_think_end_on_step.store(think_end_step, .release);
        const tg: abi.ToolGate = .{
            .opener = abi.span(u32, &ToolGateSpecModel.opener_toks),
            .names = .{},
            .think_end = ToolGateSpecModel.think_end_tok,
        };
        var accepted_think_end: usize = 0;
        for (0..32) |seed| {
            var plain = CollectedReq{};
            var drafted = CollectedReq{};
            for ([_]*CollectedReq{ &plain, &drafted }, 0..) |sink, i| {
                try std.testing.expect(rt.submit(110 + i, &.{
                    .prompt = abi.span(u32, &prompt),
                    .max_tokens = 20,
                    .sampling = .{ .temperature = 3, .seed = seed, .seeded = true },
                    .no_drafts = sink == &plain,
                    .tool_gate = &tg,
                }, sink.sink()).isOk());
                sink.waitFinished();
            }
            try std.testing.expectEqualSlices(u32, plain.tokens[0..plain.n_tokens], drafted.tokens[0..drafted.n_tokens]);
            try std.testing.expectEqual(plain.reason, drafted.reason);
            if (drafted.stats.accepted >= think_end_step and drafted.n_tokens > think_end_step and
                drafted.tokens[think_end_step] == ToolGateSpecModel.think_end_tok) accepted_think_end += 1;
        }
        try std.testing.expect(accepted_think_end > 0);
    }
}

test "cancelled waiting requests leave the queue while another request runs" {
    ensureMockRegistered();

    const eng: *const abi.Engine = &qe.builtin_engine;
    var th: TestHost = .{};
    const host = th.host();
    const o: abi.Open = .{
        .model_dir = abi.Str.of("mock://cancel-waiting"),
        .model_type = .{},
        .config_json = .{},
        .context = 128,
        .max_concurrent = 1,
        .memory_budget = 0,
        .settings_json = .{},
        .options_json = .{},
        .host = &host,
    };
    var info: abi.Info = undefined;
    var v: abi.Verdict = .{};
    const handle = eng.open.?(&o, &info, &v) orelse return error.OpenFailed;
    defer eng.close.?(handle);

    const prompt = [_]u32{ 1, 2 };
    const req: abi.Request = .{
        .prompt = abi.span(u32, &prompt),
        .max_tokens = 4,
        .sampling = .{ .temperature = 0.0 },
        .no_drafts = true,
        .cache = .{ .cold = true, .keep = false },
    };

    var running: CollectedReq = .{ .gate_callback = true };
    var waiting: [16]CollectedReq = @splat(.{});
    var next: CollectedReq = .{};
    var reused: CollectedReq = .{};
    var next_ok = false;
    var reused_ok = false;
    var finished_while_held: usize = 0;
    var status_after_cancel: abi.Status = .{};
    var status_after_next: abi.Status = .{};
    {
        defer running.gate_release.store(true, .release);
        try std.testing.expect(eng.submit.?(handle, 7, &req, running.sink()).isOk());
        while (!running.gate_hit.load(.acquire)) std.atomic.spinLoopHint();

        for (&waiting, 100..) |*w, id| {
            try std.testing.expect(eng.submit.?(handle, id, &req, w.sink()).isOk());
        }
        // Queue is now at capacity (16 waiting); cancelling all 16 must finish and remove them at once.
        for (100..116) |id| eng.cancel.?(handle, id);
        // Duplicate cancel of an already-removed waiting request is a no-op (single finish).
        eng.cancel.?(handle, 100);

        for (&waiting) |*w| {
            w.mu.lockUncancelable(std.testing.io);
            const fc = w.finished_count;
            w.mu.unlock(std.testing.io);
            if (fc == 1) finished_while_held += 1;
        }
        eng.status.?(handle, &status_after_cancel);

        next_ok = eng.submit.?(handle, 200, &req, next.sink()).isOk();
        eng.status.?(handle, &status_after_next);
        // Re-submitting an id that was cancelled while waiting must succeed immediately.
        reused_ok = eng.submit.?(handle, 100, &req, reused.sink()).isOk();
    }
    running.waitFinished();
    for (&waiting) |*w| {
        w.waitFinished();
        try std.testing.expectEqual(@as(u32, 1), w.finished_count);
        try std.testing.expectEqual(abi.Reason.cancelled, w.reason);
        try std.testing.expectEqual(@as(usize, 0), w.n_tokens);
    }
    if (next_ok) next.waitFinished();
    if (reused_ok) reused.waitFinished();

    try std.testing.expectEqual(@as(usize, 16), finished_while_held);
    try std.testing.expectEqual(@as(u32, 1), status_after_cancel.running);
    try std.testing.expectEqual(@as(u32, 0), status_after_cancel.waiting);
    try std.testing.expect(next_ok);
    try std.testing.expectEqual(@as(u32, 1), status_after_next.running);
    try std.testing.expectEqual(@as(u32, 1), status_after_next.waiting);
    try std.testing.expect(reused_ok);
}

const CloseTest = @import("close_contract.zig").CloseContract(abi, struct {
    pub const engine: abi.Engine = qe.builtin_engine;
    pub const worker_event: abi.EventKind = .tokens;
    var test_host: TestHost = .{};

    pub fn open() ?*anyopaque {
        ensureMockRegistered();
        const host = test_host.host();
        const o: abi.Open = .{
            .model_dir = abi.Str.of("mock://close"),
            .model_type = .{},
            .config_json = .{},
            .context = 128,
            .max_concurrent = 1,
            .memory_budget = 0,
            .settings_json = .{},
            .options_json = .{},
            .host = &host,
        };
        var info: abi.Info = undefined;
        var v: abi.Verdict = .{};
        return engine.open.?(&o, &info, &v);
    }
});

test "close: a second close waits until the first one has finished" {
    try CloseTest.secondCloseWaits();
}

test "close from the callback of a cancelled waiting request" {
    try CloseTest.closeInCancelCallback();
}

test "close from a callback on the engine's own thread" {
    try CloseTest.closeOnWorker();
}

test "close from a callback on the engine's own thread while other requests wait" {
    try CloseTest.closeOnWorkerWithWaiting();
}

test "cancel of waiting request emits finished outside inbox lock (re-entrant status and submit)" {
    ensureMockRegistered();

    const eng: *const abi.Engine = &qe.builtin_engine;
    var th: TestHost = .{};
    const host = th.host();
    const o: abi.Open = .{
        .model_dir = abi.Str.of("mock://cancel-waiting-reentrant"),
        .model_type = .{},
        .config_json = .{},
        .context = 128,
        .max_concurrent = 1,
        .memory_budget = 0,
        .settings_json = .{},
        .options_json = .{},
        .host = &host,
    };
    var info: abi.Info = undefined;
    var v: abi.Verdict = .{};
    const handle = eng.open.?(&o, &info, &v) orelse return error.OpenFailed;
    defer eng.close.?(handle);

    const prompt = [_]u32{ 1, 2 };
    const req: abi.Request = .{
        .prompt = abi.span(u32, &prompt),
        .max_tokens = 2,
        .sampling = .{ .temperature = 0.0 },
        .no_drafts = true,
        .cache = .{ .cold = true, .keep = false },
    };

    const ReentrantCtx = struct {
        eng: *const abi.Engine,
        handle: *anyopaque,
        req: *const abi.Request,
        followup: *CollectedReq,
        seen_waiting: u32 = 999,
        resubmit_ok: bool = false,
        finished_seen: bool = false,

        fn onEvent(ctx_raw: *anyopaque, _: u64, raw_ev: *const abi.Event) callconv(.c) abi.Action {
            const self: *@This() = @ptrCast(@alignCast(ctx_raw));
            const ev = abi.copyInExact(abi.Event, raw_ev) catch return .stop;
            if (ev.kind == .finished) {
                self.finished_seen = true;
                var st: abi.Status = .{};
                self.eng.status.?(self.handle, &st);
                self.seen_waiting = st.waiting;
                self.resubmit_ok = self.eng.submit.?(self.handle, 301, self.req, self.followup.sink()).isOk();
            }
            return .go;
        }
    };

    var running: CollectedReq = .{ .gate_callback = true };
    var followup: CollectedReq = .{};
    var rctx: ReentrantCtx = .{
        .eng = eng,
        .handle = handle,
        .req = &req,
        .followup = &followup,
    };
    {
        defer running.gate_release.store(true, .release);
        try std.testing.expect(eng.submit.?(handle, 1, &req, running.sink()).isOk());
        while (!running.gate_hit.load(.acquire)) std.atomic.spinLoopHint();

        const rsink: abi.Sink = .{ .ctx = &rctx, .event = ReentrantCtx.onEvent };
        try std.testing.expect(eng.submit.?(handle, 300, &req, rsink).isOk());
        eng.cancel.?(handle, 300);
    }
    running.waitFinished();
    if (rctx.resubmit_ok) followup.waitFinished();

    try std.testing.expect(rctx.finished_seen);
    try std.testing.expectEqual(@as(u32, 0), rctx.seen_waiting);
    try std.testing.expect(rctx.resubmit_ok);
}

test "conc-ux: Open.max_concurrent = 0 uses model-reported max_concurrent (> 1)" {
    ensureMockRegistered();

    const eng: *const abi.Engine = &qe.builtin_engine;
    var th: TestHost = .{};
    const host = th.host();
    const o: abi.Open = .{
        .model_dir = abi.Str.of("mock://nodraft"),
        .model_type = .{},
        .config_json = .{},
        .context = 128,
        .max_concurrent = 0,
        .memory_budget = 0,
        .settings_json = .{},
        .options_json = .{},
        .host = &host,
    };
    var info: abi.Info = undefined;
    var v: abi.Verdict = .{};
    const handle = eng.open.?(&o, &info, &v) orelse return error.OpenFailed;
    defer eng.close.?(handle);

    // Mock model reports QsModelInfo.max_concurrent = 4; Open.max_concurrent = 0 (auto)
    // must preserve the model's auto-chosen slot count rather than clamping it to 1.
    try std.testing.expectEqual(@as(u32, 4), info.max_concurrent);
}

test "quickengine: supports_prompt_logprobs emits exact chunked .prefilled logprobs without prompt_logits_dump" {
    const a = std.testing.allocator;

    // 1. QsModelInfo.validate refuses non-boolean supports_prompt_logprobs (> 1).
    {
        var bad_info: mv.QsModelInfo = .{
            .vocab_size = 16,
            .context_window = 64,
            .supports_prompt_logprobs = 2,
        };
        try std.testing.expect(!bad_info.validate());
    }

    // 2. Model declaring supports_prompt_logprobs=1 exposes Caps.prompt_logprobs without
    //    prompt_logits_dump, preserves max_concurrent, and emits exact log-softmax prompt logprobs
    //    across multiple prefill chunks and MAX_EVENT_TOKENS boundaries.
    const PromptLpModel = struct {
        const vocab_size: usize = CausalDumpModel.vocab_size;
        const chunk_size: u32 = 4;
        const Inner = struct {
            tokens: [128]u32 = @splat(0),
            len: u32 = 0,
        };
        fn probe(model_dir: abi.Str, _: abi.Str, out_v: *abi.Verdict) callconv(.c) bool {
            if (std.mem.eql(u8, abi.items(u8, model_dir), "prompt-lp://model")) {
                out_v.* = abi.Verdict.ok;
                return true;
            }
            return false;
        }
        fn loadBytes(_: *const abi.Open, out_bytes: *u64) callconv(.c) abi.Verdict {
            out_bytes.* = 1024;
            return abi.Verdict.ok;
        }
        fn open(_: *const abi.Open, out_info: *mv.QsModelInfo, out_v: *abi.Verdict) callconv(.c) ?*anyopaque {
            const m = std.heap.smp_allocator.create(Inner) catch {
                out_v.* = abi.Verdict.refuse(.failed, "oom");
                return null;
            };
            m.* = .{};
            out_info.* = .{
                .vocab_size = vocab_size,
                .context_window = 128,
                .max_concurrent = 2,
                .prefill_chunk_size = chunk_size,
                .supports_prompt_logprobs = 1,
            };
            const eos = [_]u32{vocab_size - 1};
            out_info.setEos(&eos);
            out_v.* = abi.Verdict.ok;
            return @ptrCast(m);
        }
        fn close(h: *anyopaque) callconv(.c) void {
            const m: *Inner = @ptrCast(@alignCast(h));
            std.heap.smp_allocator.destroy(m);
        }
        fn allocSlot(h: *anyopaque, _: u64, _: abi.Span(u32), _: *const abi.CacheHint, out_slot: *u64, out_cached: *u32) callconv(.c) abi.Verdict {
            const m: *Inner = @ptrCast(@alignCast(h));
            m.len = 0;
            out_slot.* = 1;
            out_cached.* = 0;
            return abi.Verdict.ok;
        }
        fn freeSlot(_: *anyopaque, _: u64, _: u32, _: u64) callconv(.c) void {}
        fn rewindSlot(_: *anyopaque, _: u64, _: u32) callconv(.c) abi.Verdict {
            return abi.Verdict.ok;
        }
        fn prefill(
            h: *anyopaque,
            _: u64,
            tokens: abi.Span(u32),
            start_pos: u32,
            last: bool,
            out_logits: ?[*]f32,
            logits_cap: usize,
            out_written: *usize,
        ) callconv(.c) abi.Verdict {
            const m: *Inner = @ptrCast(@alignCast(h));
            const toks = abi.items(u32, tokens);
            for (toks, 0..) |t, i| {
                m.tokens[start_pos + i] = t;
            }
            m.len = start_pos + @as(u32, @intCast(toks.len));
            if (out_logits) |ptr| {
                const want_all = toks.len * vocab_size;
                if (logits_cap >= want_all) {
                    for (0..toks.len) |i| {
                        const prefix_end = start_pos + i + 1;
                        CausalDumpModel.fillCausalLogits(m.tokens[0..prefix_end], ptr[i * vocab_size .. (i + 1) * vocab_size]);
                    }
                    out_written.* = want_all;
                    return abi.Verdict.ok;
                }
                if (last and logits_cap >= vocab_size) {
                    CausalDumpModel.fillCausalLogits(m.tokens[0..m.len], ptr[0..vocab_size]);
                    out_written.* = vocab_size;
                    return abi.Verdict.ok;
                }
            }
            out_written.* = 0;
            return abi.Verdict.ok;
        }
        fn decodeStep(
            h: *anyopaque,
            _: abi.Span(u64),
            tokens: abi.Span(u32),
            out_logits: [*]f32,
            logits_cap: usize,
            out_written: *usize,
        ) callconv(.c) abi.Verdict {
            const m: *Inner = @ptrCast(@alignCast(h));
            const toks = abi.items(u32, tokens);
            if (logits_cap < toks.len * vocab_size) return abi.Verdict.refuse(.failed, "small");
            m.tokens[m.len] = toks[0];
            m.len += 1;
            CausalDumpModel.fillCausalLogits(m.tokens[0..m.len], out_logits[0..vocab_size]);
            out_written.* = vocab_size;
            return abi.Verdict.ok;
        }
        fn memoryStats(_: *anyopaque, out: *abi.Memory) callconv(.c) void {
            out.* = .{};
        }
        fn vtable() mv.QsModelVtable {
            return .{
                .name = mv.QsModelVtable.encodeName("prompt-lp-mock"),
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

    var th: TestHost = .{};
    const host = th.host();
    const o: abi.Open = .{
        .model_dir = abi.Str.of("prompt-lp://model"),
        .model_type = .{},
        .config_json = .{},
        .context = 128,
        .max_concurrent = 2,
        .memory_budget = 0,
        .settings_json = .{},
        .options_json = .{},
        .host = &host,
    };
    {
        var info: abi.Info = undefined;
        var v: abi.Verdict = .{};
        const rt = runtime.EngineRuntime.openWithVtable(a, PromptLpModel.vtable(), &o, &info, &v) orelse return error.OpenFailed;
        defer rt.close();

        try std.testing.expect(info.caps.prompt_logprobs);
        try std.testing.expectEqual(@as(u32, 2), info.max_concurrent);

        const PromptLpCollector = struct {
            mu: std.Io.Mutex = .init,
            cond: std.Io.Condition = .init,
            finished: bool = false,
            reason: abi.Reason = .stop,
            terminal_prefill_seen: bool = false,
            prompt_lps: [32]abi.Logprob = undefined,
            prompt_lps_len: usize = 0,

            fn onEvent(ctx: *anyopaque, _: u64, ev: *const abi.Event) callconv(.c) abi.Action {
                const self: *@This() = @ptrCast(@alignCast(ctx));
                self.mu.lockUncancelable(runtime.io);
                defer self.mu.unlock(runtime.io);
                switch (ev.kind) {
                    .prefilled => {
                        for (ev.logprobsSlice()) |lp| {
                            self.prompt_lps[self.prompt_lps_len] = lp;
                            self.prompt_lps_len += 1;
                        }
                        if (ev.prompt_tokens > 0) self.terminal_prefill_seen = true;
                    },
                    .finished => {
                        self.reason = ev.reason;
                        self.finished = true;
                        self.cond.broadcast(runtime.io);
                    },
                    else => {},
                }
                return .go;
            }
            fn sink(self: *@This()) abi.Sink {
                return .{ .ctx = @ptrCast(self), .event = onEvent };
            }
            fn waitFinished(self: *@This()) void {
                self.mu.lockUncancelable(runtime.io);
                defer self.mu.unlock(runtime.io);
                while (!self.finished) self.cond.waitUncancelable(runtime.io, &self.mu);
            }
        };

        // 20-token prompt (> MAX_EVENT_TOKENS=16, across 5 chunks of 4) -> 19 prompt logprobs.
        const prompt_20 = [_]u32{ 2, 7, 1, 13, 4, 9, 0, 11, 5, 8, 3, 6, 10, 12, 14, 1, 4, 2, 8, 5 };
        var col: PromptLpCollector = .{};
        const req: abi.Request = .{
            .prompt = abi.span(u32, &prompt_20),
            .max_tokens = 1,
            .sampling = .{ .temperature = 0 },
            .logprobs = 2,
            .prompt_logprobs = true,
        };
        try std.testing.expect(rt.submit(1, &req, col.sink()).isOk());
        col.waitFinished();
        try std.testing.expectEqual(abi.Reason.length, col.reason);
        try std.testing.expect(col.terminal_prefill_seen);
        try std.testing.expectEqual(@as(usize, prompt_20.len - 1), col.prompt_lps_len);

        var row_buf: [PromptLpModel.vocab_size]f32 = undefined;
        var top_buf: [2]abi.Bias = undefined;
        for (0..prompt_20.len - 1) |pos| {
            CausalDumpModel.fillCausalLogits(prompt_20[0 .. pos + 1], &row_buf);
            const want = qe.sampler.computeLogprob(&row_buf, prompt_20[pos + 1], &top_buf);
            const got = col.prompt_lps[pos];
            try std.testing.expectEqual(want.token, got.token);
            try std.testing.expectEqual(@as(u32, @bitCast(want.logprob)), @as(u32, @bitCast(got.logprob)));
            try std.testing.expectEqual(want.top_len, got.top_len);
            for (0..want.top_len) |j| {
                try std.testing.expectEqual(want.top[j].token, got.top[j].token);
                try std.testing.expectEqual(@as(u32, @bitCast(want.top[j].bias)), @as(u32, @bitCast(got.top[j].bias)));
            }
        }

        // 1-token prompt -> 0 prompt logprobs emitted, still succeeds cleanly.
        const prompt_1 = [_]u32{3};
        var col1: PromptLpCollector = .{};
        const req1: abi.Request = .{
            .prompt = abi.span(u32, &prompt_1),
            .max_tokens = 1,
            .sampling = .{ .temperature = 0 },
            .logprobs = 2,
            .prompt_logprobs = true,
        };
        try std.testing.expect(rt.submit(2, &req1, col1.sink()).isOk());
        col1.waitFinished();
        try std.testing.expectEqual(abi.Reason.length, col1.reason);
        try std.testing.expectEqual(@as(usize, 0), col1.prompt_lps_len);
    }

    // 3. Large vocab + large prefill_chunk_size: scratch stays capped at MAX_PROMPT_LOGPROBS_SCRATCH_BYTES
    //    (sub-chunking each prefill call to <= max_rows) while still emitting exact prompt logprobs.
    const LargeVocabModel = struct {
        const vocab_size: usize = 524_288; // 2 MiB per row -> 64 MiB cap = 32 rows max, < chunk_size 128
        const chunk_size: u32 = 128;
        const max_expected_rows: usize = runtime.MAX_PROMPT_LOGPROBS_SCRATCH_BYTES / (vocab_size * @sizeOf(f32));
        var max_seen_step: std.atomic.Value(usize) = .init(0);
        var max_seen_cap_bytes: std.atomic.Value(usize) = .init(0);

        fn rowValue(prefix_sum: u32, token: usize) f32 {
            if (token == (prefix_sum % 16)) return 10.0;
            if (token == ((prefix_sum + 1) % 16)) return 8.0;
            return 0.0;
        }

        const State = struct {
            sum: u32 = 0,
        };

        fn probe(model_dir: abi.Str, _: abi.Str, out_v: *abi.Verdict) callconv(.c) bool {
            if (std.mem.eql(u8, abi.items(u8, model_dir), "prompt-lp://large-vocab")) {
                out_v.* = abi.Verdict.ok;
                return true;
            }
            return false;
        }
        fn loadBytes(_: *const abi.Open, out_bytes: *u64) callconv(.c) abi.Verdict {
            out_bytes.* = 1024;
            return abi.Verdict.ok;
        }
        fn open(_: *const abi.Open, out_info: *mv.QsModelInfo, out_v: *abi.Verdict) callconv(.c) ?*anyopaque {
            const st = std.heap.smp_allocator.create(State) catch {
                out_v.* = abi.Verdict.refuse(.failed, "oom");
                return null;
            };
            st.* = .{};
            out_info.* = .{
                .vocab_size = vocab_size,
                .context_window = 256,
                .max_concurrent = 1,
                .prefill_chunk_size = chunk_size,
                .supports_prompt_logprobs = 1,
            };
            const eos = [_]u32{vocab_size - 1};
            out_info.setEos(&eos);
            out_v.* = abi.Verdict.ok;
            return @ptrCast(st);
        }
        fn close(h: *anyopaque) callconv(.c) void {
            const st: *State = @ptrCast(@alignCast(h));
            std.heap.smp_allocator.destroy(st);
        }
        fn allocSlot(h: *anyopaque, _: u64, _: abi.Span(u32), _: *const abi.CacheHint, out_slot: *u64, out_cached: *u32) callconv(.c) abi.Verdict {
            const st: *State = @ptrCast(@alignCast(h));
            st.sum = 0;
            out_slot.* = 1;
            out_cached.* = 0;
            return abi.Verdict.ok;
        }
        fn freeSlot(_: *anyopaque, _: u64, _: u32, _: u64) callconv(.c) void {}
        fn rewindSlot(_: *anyopaque, _: u64, _: u32) callconv(.c) abi.Verdict {
            return abi.Verdict.ok;
        }
        fn prefill(
            h: *anyopaque,
            _: u64,
            tokens: abi.Span(u32),
            _: u32,
            _: bool,
            out_logits: ?[*]f32,
            logits_cap: usize,
            out_written: *usize,
        ) callconv(.c) abi.Verdict {
            const st: *State = @ptrCast(@alignCast(h));
            const toks = abi.items(u32, tokens);
            const prev_step = max_seen_step.load(.acquire);
            if (toks.len > prev_step) max_seen_step.store(toks.len, .release);
            const cap_bytes = logits_cap * @sizeOf(f32);
            const prev_cap = max_seen_cap_bytes.load(.acquire);
            if (cap_bytes > prev_cap) max_seen_cap_bytes.store(cap_bytes, .release);

            const ptr = out_logits orelse return abi.Verdict.refuse(.failed, "null logits");
            const want = toks.len * vocab_size;
            if (logits_cap < want) return abi.Verdict.refuse(.failed, "small logits");
            @memset(ptr[0..want], 0.0);
            for (toks, 0..) |t, i| {
                st.sum +%= t;
                const row = ptr[i * vocab_size .. (i + 1) * vocab_size];
                row[st.sum % 16] = 10.0;
                row[(st.sum + 1) % 16] = 8.0;
            }
            out_written.* = want;
            return abi.Verdict.ok;
        }
        fn decodeStep(_: *anyopaque, _: abi.Span(u64), _: abi.Span(u32), out_logits: [*]f32, logits_cap: usize, out_written: *usize) callconv(.c) abi.Verdict {
            if (logits_cap < vocab_size) return abi.Verdict.refuse(.failed, "small");
            @memset(out_logits[0..vocab_size], 0.0);
            out_logits[0] = 10.0;
            out_written.* = vocab_size;
            return abi.Verdict.ok;
        }
        fn memoryStats(_: *anyopaque, out: *abi.Memory) callconv(.c) void {
            out.* = .{};
        }
        fn vtable() mv.QsModelVtable {
            return .{
                .name = mv.QsModelVtable.encodeName("prompt-lp-large-vocab"),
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

    LargeVocabModel.max_seen_step.store(0, .release);
    LargeVocabModel.max_seen_cap_bytes.store(0, .release);
    const o_lg: abi.Open = .{
        .model_dir = abi.Str.of("prompt-lp://large-vocab"),
        .model_type = .{},
        .config_json = .{},
        .context = 256,
        .max_concurrent = 1,
        .memory_budget = 0,
        .settings_json = .{},
        .options_json = .{},
        .host = &host,
    };
    var info_lg: abi.Info = undefined;
    var v_lg: abi.Verdict = .{};
    const rt_lg = runtime.EngineRuntime.openWithVtable(a, LargeVocabModel.vtable(), &o_lg, &info_lg, &v_lg) orelse return error.OpenFailed;
    defer rt_lg.close();

    // 40 tokens > max_expected_rows (32) < chunk_size (128) -> must sub-chunk into 32 + 8!
    var prompt_40: [40]u32 = undefined;
    for (&prompt_40, 0..) |*p, idx| p.* = @intCast(idx % 16);
    const LargeCollector = struct {
        mu: std.Io.Mutex = .init,
        cond: std.Io.Condition = .init,
        finished: bool = false,
        reason: abi.Reason = .stop,
        lps: [48]abi.Logprob = undefined,
        lps_len: usize = 0,
        fn onEvent(ctx: *anyopaque, _: u64, ev: *const abi.Event) callconv(.c) abi.Action {
            const self: *@This() = @ptrCast(@alignCast(ctx));
            self.mu.lockUncancelable(runtime.io);
            defer self.mu.unlock(runtime.io);
            switch (ev.kind) {
                .prefilled => {
                    for (ev.logprobsSlice()) |lp| {
                        self.lps[self.lps_len] = lp;
                        self.lps_len += 1;
                    }
                },
                .finished => {
                    self.reason = ev.reason;
                    self.finished = true;
                    self.cond.broadcast(runtime.io);
                },
                else => {},
            }
            return .go;
        }
        fn sink(self: *@This()) abi.Sink {
            return .{ .ctx = @ptrCast(self), .event = onEvent };
        }
        fn waitFinished(self: *@This()) void {
            self.mu.lockUncancelable(runtime.io);
            defer self.mu.unlock(runtime.io);
            while (!self.finished) self.cond.waitUncancelable(runtime.io, &self.mu);
        }
    };
    var col_lg: LargeCollector = .{};
    const req_lg: abi.Request = .{
        .prompt = abi.span(u32, &prompt_40),
        .max_tokens = 1,
        .sampling = .{ .temperature = 0 },
        .logprobs = 1,
        .prompt_logprobs = true,
    };
    try std.testing.expect(rt_lg.submit(3, &req_lg, col_lg.sink()).isOk());
    col_lg.waitFinished();
    try std.testing.expectEqual(abi.Reason.length, col_lg.reason);
    try std.testing.expectEqual(@as(usize, prompt_40.len - 1), col_lg.lps_len);
    try std.testing.expectEqual(LargeVocabModel.max_expected_rows, LargeVocabModel.max_seen_step.load(.acquire));
    try std.testing.expect(LargeVocabModel.max_seen_cap_bytes.load(.acquire) <= runtime.MAX_PROMPT_LOGPROBS_SCRATCH_BYTES);
    // Verify logprob parity on every position across the 32-row sub-chunk boundary.
    const z: f64 = @exp(@as(f64, 10.0)) + @exp(@as(f64, 8.0)) + @as(f64, @floatFromInt(LargeVocabModel.vocab_size - 2));
    const log_z: f64 = @log(z);
    var psum: u32 = 0;
    for (0..prompt_40.len - 1) |pos| {
        psum +%= prompt_40[pos];
        const expected_logit: f64 = LargeVocabModel.rowValue(psum, prompt_40[pos + 1]);
        try std.testing.expectApproxEqAbs(expected_logit - log_z, @as(f64, col_lg.lps[pos].logprob), 1e-4);
    }
}
