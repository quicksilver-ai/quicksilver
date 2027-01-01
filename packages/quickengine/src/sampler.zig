//! 100% Deterministic CPU Logit Sampler, Philox-4x32-10 PRNG, Speculative Verification,
//! Logprobs, EOS Matching, and Repetition-Loop Detector for `quickengine`.
//!
//! Zero nondeterminism: every tie is broken strictly by ascending `token_id`, all reductions
//! follow a fixed deterministic order in `f64`, and stochastic sampling uses the counter-based
//! Philox-4x32-10 PRNG.

const std = @import("std");
const lifecycle = @import("qslifecycle");
const abi = @import("engine_abi.zig");

const Allocator = std.mem.Allocator;

// ── Philox-4x32-10 Counter-Based PRNG (Salmon et al., SC '11) ────────────────

pub const Philox4x32 = struct {
    const M0: u32 = 0xD2511F53;
    const M1: u32 = 0xCD9E8D57;
    const W0: u32 = 0x9E3779B9;
    const W1: u32 = 0xBB67AE85;

    key: [2]u32,
    counter: [4]u32 = .{ 0, 0, 0, 0 },
    buf: [4]u32 = .{ 0, 0, 0, 0 },
    idx: u8 = 4,

    pub fn init(seed: u64) Philox4x32 {
        return .{
            .key = .{
                @truncate(seed),
                @truncate(seed >> 32),
            },
        };
    }

    pub fn initWithStream(seed: u64, stream_id: u64) Philox4x32 {
        return .{
            .key = .{
                @truncate(seed),
                @truncate(seed >> 32),
            },
            .counter = .{
                0,
                0,
                @truncate(stream_id),
                @truncate(stream_id >> 32),
            },
        };
    }

    pub fn block(ctr: [4]u32, key_in: [2]u32) [4]u32 {
        var c = ctr;
        var k = key_in;
        inline for (0..10) |round| {
            const p0: u64 = @as(u64, M0) * @as(u64, c[0]);
            const p1: u64 = @as(u64, M1) * @as(u64, c[2]);
            const lo0: u32 = @truncate(p0);
            const hi0: u32 = @truncate(p0 >> 32);
            const lo1: u32 = @truncate(p1);
            const hi1: u32 = @truncate(p1 >> 32);
            c = .{
                hi1 ^ c[1] ^ k[0],
                lo1,
                hi0 ^ c[3] ^ k[1],
                lo0,
            };
            if (round < 9) {
                k[0] +%= W0;
                k[1] +%= W1;
            }
        }
        return c;
    }

    fn refill(self: *Philox4x32) void {
        self.buf = block(self.counter, self.key);
        self.idx = 0;
        // Increment 128-bit little-endian counter.
        self.counter[0] +%= 1;
        if (self.counter[0] == 0) {
            self.counter[1] +%= 1;
            if (self.counter[1] == 0) {
                self.counter[2] +%= 1;
                if (self.counter[2] == 0) {
                    self.counter[3] +%= 1;
                }
            }
        }
    }

    pub fn nextU32(self: *Philox4x32) u32 {
        if (self.idx >= 4) self.refill();
        const v = self.buf[self.idx];
        self.idx += 1;
        return v;
    }

    pub fn nextU64(self: *Philox4x32) u64 {
        const lo: u64 = self.nextU32();
        const hi: u64 = self.nextU32();
        return lo | (hi << 32);
    }

    /// Exact 24-bit mantissa uniform `f32` in `[0, 1)`.
    pub fn nextUniformF32(self: *Philox4x32) f32 {
        const bits24: u32 = self.nextU32() >> 8;
        return @as(f32, @floatFromInt(bits24)) * (1.0 / 16777216.0);
    }

    /// Exact 53-bit mantissa uniform `f64` in `[0, 1)`.
    pub fn nextUniformF64(self: *Philox4x32) f64 {
        const bits53: u64 = self.nextU64() >> 11;
        return @as(f64, @floatFromInt(bits53)) * (1.0 / 9007199254740992.0);
    }
};

// ── Token History (Penalties + Generated Sequence) ───────────────────────────

pub const TokenHistory = struct {
    counts: std.AutoHashMapUnmanaged(u32, u32) = .empty,
    sequence: std.ArrayListUnmanaged(u32) = .empty,

    pub fn deinit(self: *TokenHistory, gpa: Allocator) void {
        self.counts.deinit(gpa);
        self.sequence.deinit(gpa);
    }

    pub fn clearRetainingCapacity(self: *TokenHistory) void {
        self.counts.clearRetainingCapacity();
        self.sequence.clearRetainingCapacity();
    }

    pub fn record(self: *TokenHistory, gpa: Allocator, token: u32) !void {
        const gop = try self.counts.getOrPut(gpa, token);
        gop.value_ptr.* = if (gop.found_existing) gop.value_ptr.* + 1 else 1;
        try self.sequence.append(gpa, token);
    }

    pub fn generatedLen(self: *const TokenHistory) usize {
        return self.sequence.items.len;
    }
};

// ── EOS & Repetition-Loop Detection ──────────────────────────────────────────

/// Checks whether `token` is in the request's EOS list (empty list disables EOS).
pub fn isEos(eos_tokens: []const u32, token: u32) bool {
    return std.mem.indexOfScalar(u32, eos_tokens, token) != null;
}

pub const LoopDetectorConfig = struct {
    enabled: bool = false,
    min_period: usize = 1,
    max_period: usize = 64,
    /// Minimum consecutive full repetitions of a period before declaring a loop.
    min_repeats: usize = 4,
    /// Minimum total tokens covered by the repeating tail (e.g. prevents 4 repeats of a single
    /// token like "...." from tripping unless at least `min_total_tokens` repeat).
    min_total_tokens: usize = 16,
};

pub const LoopMatch = struct {
    period: usize,
    repeats: usize,
    /// Index in the generated token stream where the repeating span begins.
    trim_start: u64,
};

pub const RepetitionLoopDetector = struct {
    cfg: LoopDetectorConfig = .{},

    /// Deterministic scan of `tokens` suffix for a repeating cycle of length `p` in
    /// `[min_period .. max_period]`. Returns the smallest matching period if found.
    pub fn detect(self: RepetitionLoopDetector, tokens: []const u32) ?LoopMatch {
        if (!self.cfg.enabled) return null;
        const n = tokens.len;
        if (n < self.cfg.min_total_tokens) return null;

        const min_p = @max(self.cfg.min_period, 1);
        const max_p = @min(self.cfg.max_period, n / @max(self.cfg.min_repeats, 2));
        if (max_p < min_p) return null;

        var p: usize = min_p;
        while (p <= max_p) : (p += 1) {
            const need_repeats = @max(self.cfg.min_repeats, (self.cfg.min_total_tokens + p - 1) / p);
            const need_len = p * need_repeats;
            if (n < need_len) continue;

            // Count how many consecutive periods match the trailing period `tokens[n-p .. n]`.
            const pattern = tokens[n - p .. n];
            var repeats: usize = 1;
            var pos: usize = n - p;
            while (pos >= p) {
                const prev = tokens[pos - p .. pos];
                if (!std.mem.eql(u32, prev, pattern)) break;
                repeats += 1;
                pos -= p;
            }
            if (repeats >= need_repeats) {
                // Keep one copy of the period (`pos + p`) or trim from the start of the loop (`pos`).
                return .{
                    .period = p,
                    .repeats = repeats,
                    .trim_start = @intCast(pos),
                };
            }
        }
        return null;
    }
};

// ── Logit Shaping & Logprobs ─────────────────────────────────────────────────

pub fn hasShaping(s: abi.Sampling) bool {
    return s.repeat_penalty != 1.0 or
        s.frequency_penalty != 0.0 or
        s.presence_penalty != 0.0 or
        s.logit_bias.len > 0;
}

/// Applies `repeat_penalty`, `presence_penalty`, `frequency_penalty`, and `logit_bias`
/// in-place on `logits` using the exact semantics of `mlx-serve`.
pub fn applyPenaltiesAndBias(logits: []f32, s: abi.Sampling, history: *const TokenHistory) void {
    const do_repeat = s.repeat_penalty != 1.0 and s.repeat_penalty > 0.0;
    const do_pf = s.presence_penalty != 0.0 or s.frequency_penalty != 0.0;
    if (do_repeat or do_pf) {
        var it = history.counts.iterator();
        while (it.next()) |entry| {
            const id = entry.key_ptr.*;
            if (id >= logits.len) continue;
            var x = logits[id];
            if (std.math.isNan(x)) continue;
            if (do_repeat) {
                x = if (x > 0.0) x / s.repeat_penalty else x * s.repeat_penalty;
            }
            if (do_pf) {
                x -= s.presence_penalty + s.frequency_penalty * @as(f32, @floatFromInt(entry.value_ptr.*));
            }
            logits[id] = x;
        }
    }
    for (abi.items(abi.Bias, s.logit_bias)) |b| {
        if (b.token < logits.len and !std.math.isNan(b.bias)) {
            logits[b.token] += b.bias;
        }
    }
}

/// Computes `token`'s log-probability under the unshaped raw `logits` row (exact `f64`
/// log-sum-exp) and populates `top_buf` with up to `top_buf.len` highest-probability tokens
/// in strictly deterministic descending order (ties broken by ascending `token_id`).
pub fn computeLogprob(raw_logits: []const f32, token: u32, top_buf: []abi.Bias) abi.Logprob {
    if (raw_logits.len == 0 or token >= raw_logits.len) {
        return .{ .token = token, .logprob = -std.math.inf(f32) };
    }
    var max_v: f32 = -std.math.inf(f32);
    for (raw_logits) |v| {
        if (!std.math.isNan(v) and v > max_v) max_v = v;
    }
    if (!std.math.isFinite(max_v)) {
        return .{ .token = token, .logprob = -std.math.inf(f32) };
    }
    var sum: f64 = 0.0;
    for (raw_logits) |v| {
        if (!std.math.isNan(v)) {
            sum += @exp(@as(f64, v) - @as(f64, max_v));
        }
    }
    const lse: f32 = max_v + @as(f32, @floatCast(@log(sum)));

    var n: usize = 0;
    if (top_buf.len > 0) {
        for (raw_logits, 0..) |v, i| {
            const x: f32 = if (std.math.isNan(v)) -std.math.inf(f32) else v;
            const tok_id: u32 = @intCast(i);
            if (n == top_buf.len) {
                const last = top_buf[n - 1];
                if (x < last.bias or (x == last.bias and tok_id > last.token)) continue;
            }
            var j: usize = if (n < top_buf.len) n else n - 1;
            if (n < top_buf.len) n += 1;
            while (j > 0) : (j -= 1) {
                const prev = top_buf[j - 1];
                const beats = (x > prev.bias) or (x == prev.bias and tok_id < prev.token);
                if (!beats) break;
                top_buf[j] = prev;
            }
            top_buf[j] = .{ .token = tok_id, .bias = x };
        }
        for (top_buf[0..n]) |*t| {
            t.bias -= lse;
        }
    }

    const tok_v = raw_logits[token];
    const tok_lp = if (std.math.isNan(tok_v)) -std.math.inf(f32) else tok_v - lse;
    var out_lp: abi.Logprob = .{
        .token = token,
        .logprob = tok_lp,
    };
    out_lp.setTop(top_buf[0..n]);
    return out_lp;
}

// ── Deterministic Sampler ────────────────────────────────────────────────────

pub const Candidate = struct {
    token: u32,
    val: f32,
};

fn candidateDesc(_: void, a: Candidate, b: Candidate) bool {
    if (a.val != b.val) return a.val > b.val;
    return a.token < b.token;
}

/// Reusable scratch buffers to avoid per-step heap allocations during decode.
pub const SamplerScratch = struct {
    candidates: std.ArrayListUnmanaged(Candidate) = .empty,
    probs: std.ArrayListUnmanaged(f64) = .empty,

    pub fn deinit(self: *SamplerScratch, gpa: Allocator) void {
        self.candidates.deinit(gpa);
        self.probs.deinit(gpa);
    }
};

/// Deterministic greedy argmax over `logits` (ties strictly broken by lowest `token_id`).
pub fn argmaxDeterministic(logits: []const f32) u32 {
    if (logits.len == 0) return 0;
    var best_tok: u32 = 0;
    var best_val: f32 = -std.math.inf(f32);
    var found = false;
    for (logits, 0..) |v, i| {
        if (std.math.isNan(v)) continue;
        if (!found or v > best_val) {
            best_val = v;
            best_tok = @intCast(i);
            found = true;
        }
    }
    return best_tok;
}

const MaxFiniteLogit = struct {
    val: f32,
    token: u32,
};

fn findMaxFiniteLogit(logits: []const f32) ?MaxFiniteLogit {
    var best_val: f32 = -std.math.inf(f32);
    var best_tok: u32 = 0;
    var found = false;
    for (logits, 0..) |v, i| {
        if (!std.math.isFinite(v)) continue;
        if (!found or v > best_val) {
            best_val = v;
            best_tok = @intCast(i);
            found = true;
        }
    }
    if (!found) return null;
    return .{ .val = best_val, .token = best_tok };
}

/// Computes `(v - max_raw) / temp` in `f64`. Every finite `f32` logit difference is bounded
/// by `2 * floatMax(f32)` (~6.8e38) and every positive finite `f32` temperature is at least
/// `floatTrueMin(f32)` (~1.4e-45), so the ratio is bounded in `[-4.9e83, 0.0]` and never
/// overflows to `±inf` or produces `NaN`.
inline fn scaledLogitDiff(v: f32, max_raw: f32, temp: f64) f64 {
    return (@as(f64, v) - @as(f64, max_raw)) / temp;
}

/// Unnormalized softmax weight `exp((v - max_raw) / temp)` in `[0.0, 1.0]`.
inline fn scaledWeight(v: f32, max_raw: f32, temp: f64) f64 {
    return @exp(scaledLogitDiff(v, max_raw, temp));
}

/// How many of the first `weights` stay after top_p and then min_p, in the order of mlx-serve.
/// `weights` is not empty, is sorted from high to low, starts with 1.0, and has top_k applied.
/// `total` is the weight that top_p counts; it includes tokens that the caller left out of `weights`.
pub fn keepCount(weights: []const f64, total: f64, top_p: f32, min_p: f32) usize {
    var keep = weights.len;
    if (top_p < 1.0) {
        var cum: f64 = 0.0;
        for (weights, 1..) |w, n| {
            cum += w / total;
            if (cum >= top_p) {
                keep = n;
                break;
            }
        }
    }
    while (keep > 1 and weights[keep - 1] < min_p) keep -= 1;
    return keep;
}

/// Computes the deterministic filtered probability distribution over `logits` (already shaped
/// with penalties & bias) into `scratch.candidates` and `scratch.probs` (summing to 1.0).
/// Returns the number of active candidates `m >= 1`.
fn buildDistribution(
    gpa: Allocator,
    logits: []const f32,
    s: abi.Sampling,
    scratch: *SamplerScratch,
) !usize {
    scratch.candidates.clearRetainingCapacity();
    scratch.probs.clearRetainingCapacity();

    const max_entry = findMaxFiniteLogit(logits) orelse {
        try scratch.candidates.append(gpa, .{ .token = 0, .val = 0.0 });
        try scratch.probs.append(gpa, 1.0);
        return 1;
    };
    const max_raw = max_entry.val;
    const max_tok = max_entry.token;
    const temp: f64 = @as(f64, s.temperature);

    // If min_p >= 1.0 or top_k == 1, distribution collapses deterministically to argmax.
    if (s.min_p >= 1.0 or s.top_k == 1) {
        try scratch.candidates.append(gpa, .{ .token = max_tok, .val = max_raw });
        try scratch.probs.append(gpa, 1.0);
        return 1;
    }

    // `keepCount` decides which tokens stay. To keep the sort small, tokens that are clearly below
    // the min_p limit are dropped while collecting, and top_p still counts their weight (`dropped`).
    // The margin leaves a token at the limit to `keepCount`. With top_k and top_p nothing is dropped
    // here, because the tokens that top_p counts are known only after the selection.
    const use_top_p = s.top_p < 1.0;
    const use_top_k = s.top_k > 0 and s.top_k < logits.len;
    const drop_below: f64 = if (s.min_p > 0.0 and !(use_top_k and use_top_p))
        @log(@as(f64, s.min_p)) - 1e-9
    else
        -std.math.inf(f64);
    var dropped: f64 = 0.0;

    // Collect surviving finite candidates using raw logits (strictly monotone for temp > 0,
    // so descending raw-logit order is exact without `v * (1 / temp)` f32 overflow).
    if (use_top_k and s.top_k <= 256) {
        // Fast bounded sorted insertion for small top_k: O(V * log K) worst-case, O(V) typical.
        const k: usize = @intCast(s.top_k);
        try scratch.candidates.ensureTotalCapacity(gpa, k);
        for (logits, 0..) |v, i| {
            if (!std.math.isFinite(v)) continue;
            if (scaledLogitDiff(v, max_raw, temp) < drop_below) continue;
            const cand: Candidate = .{ .token = @intCast(i), .val = v };
            const items = scratch.candidates.items;
            if (items.len == k and !candidateDesc({}, cand, items[k - 1])) continue;
            var pos: usize = if (items.len < k) items.len else k - 1;
            if (items.len < k) {
                scratch.candidates.appendAssumeCapacity(cand);
            }
            const cur = scratch.candidates.items;
            while (pos > 0 and candidateDesc({}, cand, cur[pos - 1])) : (pos -= 1) {
                cur[pos] = cur[pos - 1];
            }
            cur[pos] = cand;
        }
    } else {
        for (logits, 0..) |v, i| {
            if (!std.math.isFinite(v)) continue;
            const sd = scaledLogitDiff(v, max_raw, temp);
            // Skip underflowed tail (< exp(-80) ~ 1.8e-35) unless top_k needs it.
            if (!use_top_k and sd < -80.0) continue;
            if (sd < drop_below) {
                if (use_top_p) dropped += @exp(sd);
                continue;
            }
            try scratch.candidates.append(gpa, .{ .token = @intCast(i), .val = v });
        }
        if (scratch.candidates.items.len == 0) {
            try scratch.candidates.append(gpa, .{ .token = max_tok, .val = max_raw });
        }
        std.mem.sort(Candidate, scratch.candidates.items, {}, candidateDesc);
        if (use_top_k and scratch.candidates.items.len > s.top_k) {
            scratch.candidates.shrinkRetainingCapacity(s.top_k);
        }
    }

    if (scratch.candidates.items.len == 0) {
        try scratch.candidates.append(gpa, .{ .token = max_tok, .val = max_raw });
    }

    // Softmax weights in f64 via the shared `scaledWeight` helper.
    const m = scratch.candidates.items.len;
    try scratch.probs.ensureTotalCapacity(gpa, m);
    var sum: f64 = 0.0;
    for (scratch.candidates.items) |c| {
        const w = scaledWeight(c.val, max_raw, temp);
        scratch.probs.appendAssumeCapacity(w);
        sum += w;
    }

    const keep = keepCount(scratch.probs.items, sum + dropped, s.top_p, s.min_p);
    scratch.candidates.shrinkRetainingCapacity(keep);
    scratch.probs.shrinkRetainingCapacity(keep);

    // Renormalize surviving probabilities to sum to 1.0.
    var norm_sum: f64 = 0.0;
    for (scratch.probs.items) |w| norm_sum += w;
    if (norm_sum <= 0.0 or !std.math.isFinite(norm_sum)) {
        scratch.candidates.shrinkRetainingCapacity(1);
        scratch.probs.shrinkRetainingCapacity(1);
        scratch.probs.items[0] = 1.0;
        return 1;
    }
    const inv_norm = 1.0 / norm_sum;
    for (scratch.probs.items) |*w| w.* *= inv_norm;
    return scratch.candidates.items.len;
}

/// Samples one token deterministically from `logits` (already shaped by `applyPenaltiesAndBias`).
pub fn sample(
    gpa: Allocator,
    logits: []const f32,
    s: abi.Sampling,
    rng: *Philox4x32,
    scratch: *SamplerScratch,
) !u32 {
    if (!abi.validateSampling(s).isOk()) return error.InvalidSampling;
    if (logits.len == 0) return error.EmptyLogits;

    // Greedy fast path (negative/non-finite temperatures are refused above).
    if (lifecycle.isGreedyTemperature(s.temperature)) {
        return argmaxDeterministic(logits);
    }

    // O(V) zero-sort fast path when no top_k / top_p / min_p truncation is active,
    // built on the exact same `findMaxFiniteLogit` + `scaledWeight` math as `buildDistribution`.
    if (s.top_k == 0 and s.top_p >= 1.0 and s.min_p <= 0.0) {
        const max_entry = findMaxFiniteLogit(logits) orelse return 0;
        const max_raw = max_entry.val;
        const temp: f64 = @as(f64, s.temperature);

        var sum: f64 = 0.0;
        for (logits) |v| {
            if (!std.math.isFinite(v)) continue;
            sum += scaledWeight(v, max_raw, temp);
        }
        const target = rng.nextUniformF64() * sum;
        var cum: f64 = 0.0;
        var last_nonzero: u32 = max_entry.token;
        for (logits, 0..) |v, i| {
            if (!std.math.isFinite(v)) continue;
            const w = scaledWeight(v, max_raw, temp);
            if (w > 0.0) {
                last_nonzero = @intCast(i);
                cum += w;
                if (cum > target) return last_nonzero;
            }
        }
        return last_nonzero;
    }

    const m = try buildDistribution(gpa, logits, s, scratch);
    if (m == 1) return scratch.candidates.items[0].token;

    const u = rng.nextUniformF64();
    var cum: f64 = 0.0;
    for (scratch.candidates.items, scratch.probs.items) |cand, p| {
        cum += p;
        if (u < cum) return cand.token;
    }
    return scratch.candidates.items[m - 1].token;
}

/// Shapes `logits` in place once (if `hasShaping(s)`) using `history` and samples one token
/// from the target distribution. Shared entry point for prefill, plain decode, and speculative
/// verification so every path uses one shaping and sampling owner.
pub fn sampleShaped(
    gpa: Allocator,
    logits: []f32,
    s: abi.Sampling,
    history: *const TokenHistory,
    rng: *Philox4x32,
    scratch: *SamplerScratch,
) !u32 {
    if (!abi.validateSampling(s).isOk()) return error.InvalidSampling;
    if (hasShaping(s)) applyPenaltiesAndBias(logits, s, history);
    return sample(gpa, logits, s, rng, scratch);
}

// ── Speculative Verification (Sample-and-Compare) ────────────────────────────

pub const SpecVerifyOutcome = struct {
    /// Number of draft tokens accepted in `0..draft_tokens.len`.
    accepted: usize,
    /// Total tokens emitted in this round: accepted drafts + corrected/bonus token (`accepted + 1`),
    /// or only the accepted drafts if the last one is `stop_after`.
    emitted: usize,
};

/// Verifies `draft_tokens[0..k]` against target logits rows `target_logits_rows[0..k+1]` (each row
/// mutable so penalties/bias can be applied once with the prefix history), writing the accepted
/// prefix plus the final corrected/bonus token into `out_tokens[0..emitted]`.
///
/// Uses a single sample-and-compare loop over `sampleShaped` for both greedy and stochastic decoding: draws `x` from the served target distribution at
/// position `i`, emits `x`, accepts and records `x` in the intra-round history if `x == draft_tokens[i]`,
/// or stops immediately on mismatch. After `k` accepts, samples one bonus token from row `k`.
/// The round also ends right after it emits `stop_after` (`abi.no_token` = none). So `rng` advances
/// only for emitted tokens, and a seed gives the same text with and without drafts.
/// Reads no draft probabilities, so emitted tokens follow the exact target distribution `p` for
/// any drafter (deterministic or stochastic) independent of the verifier RNG.
pub fn verifySpeculative(
    gpa: Allocator,
    draft_tokens: []const u32,
    target_logits_rows: []const []f32,
    s: abi.Sampling,
    history: *const TokenHistory,
    rng: *Philox4x32,
    scratch: *SamplerScratch,
    out_tokens: []u32,
    stop_after: u32,
) !SpecVerifyOutcome {
    if (!abi.validateSampling(s).isOk()) return error.InvalidSampling;
    const k = draft_tokens.len;
    if (target_logits_rows.len < k + 1 or out_tokens.len < k + 1) {
        return error.BufferTooSmall;
    }
    for (0..k + 1) |ri| {
        if (target_logits_rows[ri].len == 0) return error.EmptyLogits;
    }

    // Track intra-round history deltas cleanly without mutating caller's history.
    var round_hist: TokenHistory = .{};
    defer round_hist.deinit(gpa);
    const shaped = hasShaping(s);
    if (shaped) {
        var it = history.counts.iterator();
        while (it.next()) |e| {
            try round_hist.counts.put(gpa, e.key_ptr.*, e.value_ptr.*);
        }
    }

    var accepted: usize = 0;
    for (0..k) |i| {
        const x = try sampleShaped(gpa, target_logits_rows[i], s, &round_hist, rng, scratch);
        out_tokens[i] = x;
        if (x == draft_tokens[i]) {
            accepted += 1;
            if (x == stop_after) return .{ .accepted = accepted, .emitted = accepted };
            if (shaped) try round_hist.record(gpa, x);
        } else {
            return .{ .accepted = accepted, .emitted = accepted + 1 };
        }
    }

    // All `k` draft tokens accepted -> sample bonus token from row `k`.
    const bonus_tok = try sampleShaped(gpa, target_logits_rows[k], s, &round_hist, rng, scratch);
    out_tokens[k] = bonus_tok;
    return .{ .accepted = k, .emitted = k + 1 };
}

// ── Unit Tests ───────────────────────────────────────────────────────────────

test "sampler: Philox-4x32-10 is bit-for-bit deterministic and well-distributed" {
    var r1 = Philox4x32.init(0x1234_5678_9abc_def0);
    var r2 = Philox4x32.init(0x1234_5678_9abc_def0);
    var r3 = Philox4x32.init(0x1234_5678_9abc_def1);

    var same_as_diff: usize = 0;
    var mean: f64 = 0.0;
    const n_draws = 4096;
    for (0..n_draws) |_| {
        const a = r1.nextU32();
        const b = r2.nextU32();
        const c = r3.nextU32();
        try std.testing.expectEqual(a, b);
        if (a == c) same_as_diff += 1;
    }
    try std.testing.expect(same_as_diff < 4);

    for (0..n_draws) |_| {
        const u = r1.nextUniformF32();
        try std.testing.expect(u >= 0.0 and u < 1.0);
        mean += @as(f64, u);
    }
    mean /= @as(f64, n_draws);
    try std.testing.expectApproxEqAbs(0.5, mean, 0.03);
}

test "sampler: greedy argmax breaks ties by lowest token_id and ignores NaNs" {
    const logits = [_]f32{ std.math.nan(f32), 2.5, 5.0, 5.0, 1.0 };
    var scratch: SamplerScratch = .{};
    defer scratch.deinit(std.testing.allocator);
    var rng = Philox4x32.init(42);
    const tok = try sample(std.testing.allocator, &logits, .{ .temperature = 0.0 }, &rng, &scratch);
    try std.testing.expectEqual(@as(u32, 2), tok);
}

test "sampler: penalties and logit_bias match mlx-serve semantics" {
    var hist: TokenHistory = .{};
    defer hist.deinit(std.testing.allocator);
    try hist.record(std.testing.allocator, 1);
    try hist.record(std.testing.allocator, 1);
    try hist.record(std.testing.allocator, 2);

    var row = [_]f32{ 1.0, 4.0, -2.0, 3.0 };
    const bias = [_]abi.Bias{ .{ .token = 3, .bias = -10.0 }, .{ .token = 999, .bias = 5.0 } };
    applyPenaltiesAndBias(&row, .{
        .repeat_penalty = 2.0,
        .presence_penalty = 0.5,
        .frequency_penalty = 0.25,
        .logit_bias = abi.span(abi.Bias, &bias),
    }, &hist);

    try std.testing.expectApproxEqAbs(@as(f32, 1.0), row[0], 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 4.0 / 2.0 - 0.5 - 0.5), row[1], 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, -2.0 * 2.0 - 0.5 - 0.25), row[2], 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, -7.0), row[3], 1e-6);
}

test "sampler: top_k, top_p, min_p, and seeded sampling are deterministic" {
    const logits = [_]f32{ 0.1, 3.0, 2.8, 0.2, 2.9, -5.0 };
    var scratch: SamplerScratch = .{};
    defer scratch.deinit(std.testing.allocator);

    // Seeded determinism across two runs.
    var rng_a = Philox4x32.init(9999);
    var rng_b = Philox4x32.init(9999);
    const cfg: abi.Sampling = .{ .temperature = 0.8, .top_k = 3, .top_p = 0.9, .min_p = 0.05 };
    for (0..32) |_| {
        const ta = try sample(std.testing.allocator, &logits, cfg, &rng_a, &scratch);
        const tb = try sample(std.testing.allocator, &logits, cfg, &rng_b, &scratch);
        try std.testing.expectEqual(ta, tb);
        // top_k=3 allows only {1, 4, 2}.
        try std.testing.expect(ta == 1 or ta == 4 or ta == 2);
    }

    // min_p = 0.95 keeps only token 1 (3.0 vs 2.9 -> exp(-0.1) = 0.9048 < 0.95).
    var rng_c = Philox4x32.init(77);
    for (0..16) |_| {
        const tc = try sample(std.testing.allocator, &logits, .{ .temperature = 1.0, .min_p = 0.95 }, &rng_c, &scratch);
        try std.testing.expectEqual(@as(u32, 1), tc);
    }
}

test "sampler (#2237): top_p counts the tokens that min_p drops" {
    const a = std.testing.allocator;
    var scratch: SamplerScratch = .{};
    defer scratch.deinit(a);

    // Probabilities 0.5, 0.3, 0.15, 0.05 in the first four places; the rest cannot be chosen.
    var row: [300]f32 = @splat(-std.math.inf(f32));
    for ([_]f32{ 0.5, 0.3, 0.15, 0.05 }, row[0..4]) |p, *logit| logit.* = @log(p);

    const Case = struct { top_p: f32, min_p: f32, keep: usize };
    for ([_]Case{
        .{ .top_p = 0.82, .min_p = 0.2, .keep = 3 },
        .{ .top_p = 0.7, .min_p = 0.2, .keep = 2 },
        .{ .top_p = 0.99, .min_p = 0.2, .keep = 3 },
        .{ .top_p = 0.82, .min_p = 0.0, .keep = 3 },
        .{ .top_p = 1.0, .min_p = 0.2, .keep = 3 },
    }) |case| {
        // No top_k, the bounded insertion, and the sort followed by a cut.
        for ([_]u32{ 0, 4, 260 }) |top_k| {
            const cfg: abi.Sampling = .{ .temperature = 1.0, .top_k = top_k, .top_p = case.top_p, .min_p = case.min_p };
            try std.testing.expectEqual(case.keep, try buildDistribution(a, &row, cfg, &scratch));
            for (scratch.candidates.items, 0..) |c, i| try std.testing.expectEqual(i, c.token);
            var sum: f64 = 0.0;
            for (scratch.probs.items) |p| sum += p;
            try std.testing.expectApproxEqAbs(1.0, sum, 1e-12);
        }
    }

    // top_p counts only the top_k tokens: 0.5 of 0.8 is 0.625.
    const cut: abi.Sampling = .{ .temperature = 1.0, .top_k = 2, .top_p = 0.6, .min_p = 0.2 };
    try std.testing.expectEqual(1, try buildDistribution(a, &row, cut, &scratch));

    // A token at the min_p limit has the same result when tokens are dropped early and when not.
    for (1..100) |i| {
        const p = @as(f32, @floatFromInt(i)) / 100.0;
        const edge = [_]f32{ 0.0, @log(p), -std.math.inf(f32) };
        const want = keepCount(&.{ 1.0, @exp(@as(f64, edge[1])) }, 1.0, 1.0, p);
        for ([_]u32{ 0, 2 }) |top_k| for ([_]f32{ 0.9999, 1.0 }) |top_p| {
            const cfg: abi.Sampling = .{ .temperature = 1.0, .top_k = top_k, .top_p = top_p, .min_p = p };
            try std.testing.expectEqual(want, try buildDistribution(a, &edge, cfg, &scratch));
        };
    }
}

test "sampler (#2237): keepCount cuts by top_p against the total, then by min_p" {
    const weights = [_]f64{ 1.0, 0.5, 0.25, 0.25 };
    const Case = struct { total: f64 = 2.0, top_p: f32 = 1.0, min_p: f32 = 0.0, keep: usize };
    for ([_]Case{
        .{ .keep = 4 },
        .{ .top_p = 0.5, .keep = 1 },
        .{ .top_p = 0.75, .keep = 2 },
        .{ .top_p = 0.76, .keep = 3 },
        .{ .total = 4.0, .top_p = 0.375, .keep = 2 },
        .{ .total = 4.0, .top_p = 0.9, .keep = 4 },
        .{ .min_p = 0.25, .keep = 4 },
        .{ .min_p = 0.26, .keep = 2 },
        .{ .min_p = 1.0, .keep = 1 },
        .{ .top_p = 0.76, .min_p = 0.5, .keep = 2 },
        .{ .top_p = 0.5, .min_p = 0.25, .keep = 1 },
    }) |c| try std.testing.expectEqual(c.keep, keepCount(&weights, c.total, c.top_p, c.min_p));

    // Probabilities 0.5, 0.3, 0.15, 0.05, with the last token in the list or only in the total.
    const row = [_]f64{ 1.0, 0.6, 0.3, 0.1 };
    try std.testing.expectEqual(3, keepCount(&row, 2.0, 0.82, 0.2));
    try std.testing.expectEqual(3, keepCount(row[0..3], 2.0, 0.82, 0.2));
}

test "sampler: computeLogprob matches log-softmax and orders top-k deterministically" {
    const row = [_]f32{ 0.0, @log(@as(f32, 3.0)), 0.0, @log(@as(f32, 4.0)) }; // probs: 1/9, 3/9, 1/9, 4/9
    var top: [2]abi.Bias = undefined;
    const lp = computeLogprob(&row, 1, &top);
    try std.testing.expectApproxEqAbs(@log(@as(f32, 3.0 / 9.0)), lp.logprob, 1e-5);
    try std.testing.expectEqual(@as(usize, 2), lp.topSlice().len);
    try std.testing.expectEqual(@as(u32, 3), lp.topSlice()[0].token);
    try std.testing.expectApproxEqAbs(@log(@as(f32, 4.0 / 9.0)), lp.topSlice()[0].bias, 1e-5);
    try std.testing.expectEqual(@as(u32, 1), lp.topSlice()[1].token);
}

test "sampler: speculative verification (greedy exact accept/reject, bonus, shaping once, intra-round history)" {
    var r0 = [_]f32{ 0.0, 5.0, 1.0, 0.0 }; // argmax = 1
    var r1 = [_]f32{ 0.0, 1.0, 6.0, 0.0 }; // argmax = 2
    var r2 = [_]f32{ 0.0, 0.0, 0.0, 9.0 }; // argmax = 3
    var r3 = [_]f32{ 7.0, 0.0, 0.0, 0.0 }; // bonus argmax = 0
    const rows = [_][]f32{ &r0, &r1, &r2, &r3 };
    const hist: TokenHistory = .{};
    var scratch: SamplerScratch = .{};
    defer scratch.deinit(std.testing.allocator);
    var rng = Philox4x32.init(1);
    var out: [4]u32 = undefined;

    // All 3 accepted + bonus token 0 (kills compare-false and wrong-bonus-row mutants).
    const all_ok = try verifySpeculative(
        std.testing.allocator,
        &.{ 1, 2, 3 },
        &rows,
        .{ .temperature = 0.0 },
        &hist,
        &rng,
        &scratch,
        &out,
        abi.no_token,
    );
    try std.testing.expectEqual(@as(usize, 3), all_ok.accepted);
    try std.testing.expectEqual(@as(usize, 4), all_ok.emitted);
    try std.testing.expectEqualSlices(u32, &.{ 1, 2, 3, 0 }, out[0..all_ok.emitted]);

    // Reject at draft[1] (drafted 0 instead of 2) -> emit [1, 2] and stop (kills compare-true and no-stop mutants).
    const partial = try verifySpeculative(
        std.testing.allocator,
        &.{ 1, 0, 3 },
        &rows,
        .{ .temperature = 0.0 },
        &hist,
        &rng,
        &scratch,
        &out,
        abi.no_token,
    );
    try std.testing.expectEqual(@as(usize, 1), partial.accepted);
    try std.testing.expectEqual(@as(usize, 2), partial.emitted);
    try std.testing.expectEqualSlices(u32, &.{ 1, 2 }, out[0..partial.emitted]);

    // Intra-round history update on accept (kills skip-round_hist-record mutant):
    // Position 0 accepts token 1; frequency_penalty=2.0 lowers token 1 on position 1 from 5.0 to 3.0
    // so position 1 flips argmax from 1 to 0, and bonus row flips token 0 from 5.0 to 3.0 so bonus picks 2.
    {
        var h0 = [_]f32{ 0.0, 5.0, 0.0 }; // argmax = 1
        var h1 = [_]f32{ 4.0, 5.0, 0.0 }; // after record(1): [4.0, 3.0, 0.0] -> argmax = 0
        var h2 = [_]f32{ 5.0, 0.0, 4.0 }; // after record(1), record(0): [3.0, 0.0, 4.0] -> bonus argmax = 2
        const hrows = [_][]f32{ &h0, &h1, &h2 };
        var hout: [3]u32 = undefined;
        const hres = try verifySpeculative(
            std.testing.allocator,
            &.{ 1, 0 },
            &hrows,
            .{ .temperature = 0.0, .frequency_penalty = 2.0 },
            &hist,
            &rng,
            &scratch,
            &hout,
            abi.no_token,
        );
        try std.testing.expectEqual(@as(usize, 2), hres.accepted);
        try std.testing.expectEqual(@as(usize, 3), hres.emitted);
        try std.testing.expectEqualSlices(u32, &.{ 1, 0, 2 }, hout[0..hres.emitted]);
    }

    // Shaping applied strictly ONCE per row (kills shape-twice mutant):
    // logits [0.0, 2.0] with bias +1.5 on token 0 -> shaped once [1.5, 2.0] picks 1 (accepted);
    // shaping twice would give [3.0, 2.0] and pick 0 (rejected).
    {
        const bias = [_]abi.Bias{.{ .token = 0, .bias = 1.5 }};
        var s0 = [_]f32{ 0.0, 2.0 };
        var s1 = [_]f32{ 0.0, 2.0 };
        const srows = [_][]f32{ &s0, &s1 };
        var sout: [2]u32 = undefined;
        const sres = try verifySpeculative(
            std.testing.allocator,
            &.{1},
            &srows,
            .{ .temperature = 0.0, .logit_bias = abi.span(abi.Bias, &bias) },
            &hist,
            &rng,
            &scratch,
            &sout,
            abi.no_token,
        );
        try std.testing.expectEqual(@as(usize, 1), sres.accepted);
        try std.testing.expectEqual(@as(usize, 2), sres.emitted);
        try std.testing.expectEqualSlices(u32, &.{ 1, 1 }, sout[0..sres.emitted]);
    }
}

test "sampler (#465): sample-and-compare speculative verify matches exact target p and rejects empty rows" {
    // Exact #465 repro: target p = [0.3, 0.3, 0.4], stochastic draft q = [0.1, 0.7, 0.2].
    // The old scalar draft_probs path produced biased ~[0.276, 0.300, 0.425] (>0.024 error).
    const target_p = [_]f64{ 0.3, 0.3, 0.4 };
    const p_logits = [_]f32{
        @floatCast(@log(target_p[0])),
        @floatCast(@log(target_p[1])),
        @floatCast(@log(target_p[2])),
    };
    const hist: TokenHistory = .{};
    var scratch: SamplerScratch = .{};
    defer scratch.deinit(std.testing.allocator);

    const trials: usize = 60_000;
    const tol: f64 = 0.008;

    // 1. Single-step stochastic drafter q = [0.1, 0.7, 0.2]: exact target p, acceptance sum q_i*p_i = 0.32.
    {
        var draft_rng = Philox4x32.init(0x465_0003);
        var verify_rng = Philox4x32.init(0x465_0004);
        var counts = [_]usize{ 0, 0, 0 };
        var accepted_total: usize = 0;

        for (0..trials) |_| {
            const u_q = draft_rng.nextUniformF64();
            const draft_tok: u32 = if (u_q < 0.1) 0 else if (u_q < 0.8) 1 else 2;
            var r0 = p_logits;
            var r1 = p_logits;
            const rows = [_][]f32{ &r0, &r1 };
            var out: [2]u32 = undefined;
            const res = try verifySpeculative(
                std.testing.allocator,
                &.{draft_tok},
                &rows,
                .{ .temperature = 1.0 },
                &hist,
                &verify_rng,
                &scratch,
                &out,
                abi.no_token,
            );
            counts[out[0]] += 1;
            accepted_total += res.accepted;
        }
        for (0..3) |t| {
            const emp = @as(f64, @floatFromInt(counts[t])) / @as(f64, @floatFromInt(trials));
            try std.testing.expectApproxEqAbs(target_p[t], emp, tol);
        }
        // Expected acceptance rate = 0.1*0.3 + 0.7*0.3 + 0.2*0.4 = 0.32.
        const emp_acc = @as(f64, @floatFromInt(accepted_total)) / @as(f64, @floatFromInt(trials));
        try std.testing.expectApproxEqAbs(0.32, emp_acc, tol);
    }

    // 2. Seeded k = 2 statistical test with dependent drafter (d1 = (d0 + 1) % 3):
    //    both pos0 and pos1 (when pos0 accepts) follow exact target p.
    {
        var draft_rng = Philox4x32.init(0x465_000C);
        var verify_rng = Philox4x32.init(0x465_000D);
        var counts0 = [_]usize{ 0, 0, 0 };
        var counts1 = [_]usize{ 0, 0, 0 };
        var pos1_total: usize = 0;

        for (0..trials) |_| {
            const u_d0 = draft_rng.nextUniformF64();
            const d0: u32 = if (u_d0 < 0.1) 0 else if (u_d0 < 0.8) 1 else 2;
            const d1: u32 = (d0 + 1) % 3;
            var r0 = p_logits;
            var r1 = p_logits;
            var r2 = p_logits;
            const rows = [_][]f32{ &r0, &r1, &r2 };
            var out: [3]u32 = undefined;
            const res = try verifySpeculative(
                std.testing.allocator,
                &.{ d0, d1 },
                &rows,
                .{ .temperature = 1.0 },
                &hist,
                &verify_rng,
                &scratch,
                &out,
                abi.no_token,
            );
            counts0[out[0]] += 1;
            if (res.emitted >= 2) {
                counts1[out[1]] += 1;
                pos1_total += 1;
            }
        }
        for (0..3) |t| {
            const emp0 = @as(f64, @floatFromInt(counts0[t])) / @as(f64, @floatFromInt(trials));
            try std.testing.expectApproxEqAbs(target_p[t], emp0, tol);
        }
        try std.testing.expect(pos1_total >= 15_000);
        for (0..3) |t| {
            const emp1 = @as(f64, @floatFromInt(counts1[t])) / @as(f64, @floatFromInt(pos1_total));
            try std.testing.expectApproxEqAbs(target_p[t], emp1, 0.012);
        }
    }

    // 3. Empty target row and empty bonus row -> EmptyLogits (even on mismatch at pos 0).
    {
        var r0 = p_logits;
        var r1 = p_logits;
        var empty_row = [_]f32{};
        var out: [2]u32 = undefined;
        var rng = Philox4x32.init(1);

        const empty_target_rows = [_][]f32{ &empty_row, &r1 };
        try std.testing.expectError(error.EmptyLogits, verifySpeculative(
            std.testing.allocator,
            &.{0},
            &empty_target_rows,
            .{ .temperature = 1.0 },
            &hist,
            &rng,
            &scratch,
            &out,
            abi.no_token,
        ));
        const empty_bonus_rows = [_][]f32{ &r0, &empty_row };
        try std.testing.expectError(error.EmptyLogits, verifySpeculative(
            std.testing.allocator,
            &.{99}, // out-of-vocab mismatch at pos 0 still fails upfront on empty bonus row
            &empty_bonus_rows,
            .{ .temperature = 0.0 },
            &hist,
            &rng,
            &scratch,
            &out,
            abi.no_token,
        ));
    }
}

test "sampler: speculative verify draws once for each emitted token, also when stop_after ends the round" {
    const a = std.testing.allocator;
    const row = [_]f32{ 0.3, 0.1, 0.2, 0.0 };
    const cfg: abi.Sampling = .{ .temperature = 1.0 };
    const hist: TokenHistory = .{};
    var scratch: SamplerScratch = .{};
    defer scratch.deinit(a);

    for (0..64) |seed| {
        // The drafts are the tokens that plain sampling gives, so all of them are accepted.
        var plain_rng = Philox4x32.init(seed);
        var plain: [4]u32 = undefined;
        for (&plain) |*t| t.* = try sample(a, &row, cfg, &plain_rng, &scratch);

        for ([_]u32{ 0, 1, 2, 3, abi.no_token }) |stop_after| {
            const stop = std.mem.indexOfScalar(u32, plain[0..3], stop_after);
            var flat: [4][4]f32 = @splat(row);
            const rows = [_][]f32{ &flat[0], &flat[1], &flat[2], &flat[3] };
            var out: [4]u32 = undefined;
            var rng = Philox4x32.init(seed);
            const res = try verifySpeculative(a, plain[0..3], &rows, cfg, &hist, &rng, &scratch, &out, stop_after);
            try std.testing.expectEqual(if (stop) |i| i + 1 else 3, res.accepted);
            try std.testing.expectEqual(if (stop) |i| i + 1 else 4, res.emitted);
            try std.testing.expectEqualSlices(u32, plain[0..res.emitted], out[0..res.emitted]);

            var want_rng = Philox4x32.init(seed);
            for (0..res.emitted) |_| _ = want_rng.nextUniformF64();
            try std.testing.expectEqual(want_rng.nextUniformF64(), rng.nextUniformF64());
        }
    }
}

test "sampler: repetition loop detector catches periodic cycles and ignores non-loops" {
    const det: RepetitionLoopDetector = .{
        .cfg = .{ .enabled = true, .min_period = 1, .max_period = 16, .min_repeats = 4, .min_total_tokens = 12 },
    };
    const normal = [_]u32{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14 };
    try std.testing.expect(det.detect(&normal) == null);

    // Prefix [99, 98] followed by 4 repeats of [10, 20, 30] (period=3, len=12).
    const looped = [_]u32{ 99, 98, 10, 20, 30, 10, 20, 30, 10, 20, 30, 10, 20, 30 };
    const m = det.detect(&looped).?;
    try std.testing.expectEqual(@as(usize, 3), m.period);
    try std.testing.expectEqual(@as(usize, 4), m.repeats);
    try std.testing.expectEqual(@as(u64, 2), m.trim_start);

    try std.testing.expect(isEos(&.{ 2, 151645 }, 151645));
    try std.testing.expect(!isEos(&.{}, 151645));
}

test "sampler (#2090): a temperature below 0.01 is greedy, also in speculative verify" {
    const a = std.testing.allocator;
    var scratch: SamplerScratch = .{};
    defer scratch.deinit(a);
    const hist: TokenHistory = .{};
    const row = [_]f32{ 1.0, 0.999 };

    for ([_]f32{ 0.005, 0.0099 }) |temperature| {
        for ([_]abi.Sampling{
            .{ .temperature = temperature },
            .{ .temperature = temperature, .top_k = 2, .top_p = 0.99, .min_p = 0.01 },
        }) |cfg| {
            var rng = Philox4x32.init(0x2090);
            for (0..64) |_| {
                try std.testing.expectEqual(0, try sample(a, &row, cfg, &rng, &scratch));

                var r0 = row;
                var r1 = row;
                var out: [2]u32 = undefined;
                const res = try verifySpeculative(a, &.{0}, &.{ &r0, &r1 }, cfg, &hist, &rng, &scratch, &out, abi.no_token);
                try std.testing.expectEqualSlices(u32, &.{ 0, 0 }, out[0..res.emitted]);
            }
        }
    }

    // 0.01 itself samples.
    var rng = Philox4x32.init(0x2090);
    var seen = [_]bool{ false, false };
    for (0..64) |_| seen[try sample(a, &row, .{ .temperature = 0.01 }, &rng, &scratch)] = true;
    try std.testing.expectEqual([_]bool{ true, true }, seen);
}

test "sampler (#471): tiny positive temperatures converge to argmax across fast, filtered, and speculative paths" {
    var scratch: SamplerScratch = .{};
    defer scratch.deinit(std.testing.allocator);
    const hist: TokenHistory = .{};

    // 1. Issue #471 row 1: {3e9, 2e9, 1e9} at temp = 1e-30 (v * (1/temp) overflows f32 -> +inf).
    {
        const logits = [_]f32{ 3e9, 2e9, 1e9 };
        const cfgs = [_]abi.Sampling{
            .{ .temperature = 1e-30 }, // O(V) fast path
            .{ .temperature = 1e-30, .top_k = 3 }, // buildDistribution bounded insertion
            .{ .temperature = 1e-30, .top_p = 0.99 }, // buildDistribution sort + nucleus
            .{ .temperature = 1e-30, .min_p = 0.01 }, // buildDistribution min_p cutoff
        };
        for (cfgs) |cfg| {
            var rng = Philox4x32.init(0x471_0001);
            for (0..8) |_| {
                try std.testing.expectEqual(@as(u32, 0), try sample(std.testing.allocator, &logits, cfg, &rng, &scratch));
            }
        }
        // Speculative verify on the same row: draft [0, 0] accepted=2, draft [2, 2] accepted=0 emitting [0].
        {
            var r0 = logits;
            var r1 = logits;
            var r2 = logits;
            const rows = [_][]f32{ &r0, &r1, &r2 };
            var out: [3]u32 = undefined;
            var rng_ok = Philox4x32.init(0x471_0002);
            const res_ok = try verifySpeculative(std.testing.allocator, &.{ 0, 0 }, &rows, .{ .temperature = 1e-30 }, &hist, &rng_ok, &scratch, &out, abi.no_token);
            try std.testing.expectEqual(@as(usize, 2), res_ok.accepted);
            try std.testing.expectEqualSlices(u32, &.{ 0, 0, 0 }, out[0..res_ok.emitted]);

            var rng_bad = Philox4x32.init(0x471_0002);
            const res_bad = try verifySpeculative(std.testing.allocator, &.{ 2, 2 }, &rows, .{ .temperature = 1e-30 }, &hist, &rng_bad, &scratch, &out, abi.no_token);
            try std.testing.expectEqual(@as(usize, 0), res_bad.accepted);
            try std.testing.expectEqualSlices(u32, &.{0}, out[0..res_bad.emitted]);
        }
    }

    // 2. Issue #471 row 2: {0.5, 1.0, 2.0} at temp = 1e-45 (1/temp itself overflows f32 -> +inf).
    {
        const logits = [_]f32{ 0.5, 1.0, 2.0 };
        const cfgs = [_]abi.Sampling{
            .{ .temperature = 1e-45 },
            .{ .temperature = 1e-45, .top_k = 3 },
            .{ .temperature = 1e-45, .top_p = 0.99 },
            .{ .temperature = 1e-45, .min_p = 0.01 },
        };
        for (cfgs) |cfg| {
            var rng = Philox4x32.init(0x471_0003);
            for (0..8) |_| {
                try std.testing.expectEqual(@as(u32, 2), try sample(std.testing.allocator, &logits, cfg, &rng, &scratch));
            }
        }
        {
            var r0 = logits;
            var r1 = logits;
            var r2 = logits;
            const rows = [_][]f32{ &r0, &r1, &r2 };
            var out: [3]u32 = undefined;
            var rng_ok = Philox4x32.init(0x471_0004);
            const res_ok = try verifySpeculative(std.testing.allocator, &.{ 2, 2 }, &rows, .{ .temperature = 1e-45 }, &hist, &rng_ok, &scratch, &out, abi.no_token);
            try std.testing.expectEqual(@as(usize, 2), res_ok.accepted);
            try std.testing.expectEqualSlices(u32, &.{ 2, 2, 2 }, out[0..res_ok.emitted]);

            var rng_bad = Philox4x32.init(0x471_0004);
            const res_bad = try verifySpeculative(std.testing.allocator, &.{ 0, 0 }, &rows, .{ .temperature = 1e-45 }, &hist, &rng_bad, &scratch, &out, abi.no_token);
            try std.testing.expectEqual(@as(usize, 0), res_bad.accepted);
            try std.testing.expectEqualSlices(u32, &.{2}, out[0..res_bad.emitted]);
        }
    }

    // 3. Argmax in the middle (positive and all-negative) plus extreme floatMax, at floatTrueMin and at 0.01, the lowest
    // temperature that samples (floatMax / 0.01 overflows f32).
    for ([_]f32{ std.math.floatTrueMin(f32), 0.01 }) |tiny_t| {
        const mid_pos = [_]f32{ 0.5, 2.0, 1.0 };
        const mid_neg = [_]f32{ -3.0, -1.0, -2.0 };
        const extreme = [_]f32{ -std.math.floatMax(f32), std.math.floatMax(f32), 0.0 };
        const cfgs = [_]abi.Sampling{
            .{ .temperature = tiny_t },
            .{ .temperature = tiny_t, .top_k = 3 },
            .{ .temperature = tiny_t, .top_p = 0.9 },
            .{ .temperature = tiny_t, .min_p = 0.05 },
        };
        for (cfgs) |cfg| {
            var rng = Philox4x32.init(0x471_0005);
            try std.testing.expectEqual(@as(u32, 1), try sample(std.testing.allocator, &mid_pos, cfg, &rng, &scratch));
            try std.testing.expectEqual(@as(u32, 1), try sample(std.testing.allocator, &mid_neg, cfg, &rng, &scratch));
            try std.testing.expectEqual(@as(u32, 1), try sample(std.testing.allocator, &extreme, cfg, &rng, &scratch));
        }
    }

    // 4. Large-vocab top_k > 256 sort branch at tiny temperature selects true argmax.
    {
        var big: [300]f32 = @splat(-1.0);
        big[173] = 2.5;
        var rng = Philox4x32.init(0x471_0006);
        try std.testing.expectEqual(
            @as(u32, 173),
            try sample(std.testing.allocator, &big, .{ .temperature = 1e-45, .top_k = 260 }, &rng, &scratch),
        );
    }

    // 5. Exact argmax tie: below 0.01 the lowest id wins; at 0.01 the winners share the draws and losers never appear.
    {
        const tied = [_]f32{ 1.0, 2.0, 2.0, 0.5 };
        for ([_]abi.Sampling{
            .{ .temperature = 0.01 },
            .{ .temperature = 0.01, .top_k = 4 },
            .{ .temperature = 0.01, .min_p = 0.1 },
        }) |cfg| {
            var rng = Philox4x32.init(0x471_0007);
            var greedy = cfg;
            greedy.temperature = 1e-45;
            for (0..64) |_| {
                try std.testing.expectEqual(1, try sample(std.testing.allocator, &tied, greedy, &rng, &scratch));
            }
            var seen1 = false;
            var seen2 = false;
            for (0..64) |_| {
                const tok = try sample(std.testing.allocator, &tied, cfg, &rng, &scratch);
                try std.testing.expect(tok == 1 or tok == 2);
                if (tok == 1) seen1 = true;
                if (tok == 2) seen2 = true;
            }
            try std.testing.expect(seen1 and seen2);
        }
    }

    // 6. Seeded single-process agreement: sample() and verifySpeculative() emit identical tokens on the same row.
    {
        const row = [_]f32{ 1.5, 2.2, 2.1, -0.5, 1.8 };
        for ([_]abi.Sampling{
            .{ .temperature = 0.7 },
            .{ .temperature = 0.7, .top_k = 3, .top_p = 0.9, .min_p = 0.05 },
            .{ .temperature = 1e-30 },
            .{ .temperature = 1e-45, .top_p = 0.95 },
        }) |cfg| {
            var rng_plain = Philox4x32.init(0x471_0008);
            var rng_spec = Philox4x32.init(0x471_0008);
            const expected_tok = try sample(std.testing.allocator, &row, cfg, &rng_plain, &scratch);
            var r0 = row;
            var r1 = row;
            const rows = [_][]f32{ &r0, &r1 };
            var out: [2]u32 = undefined;
            const res = try verifySpeculative(std.testing.allocator, &.{expected_tok}, &rows, cfg, &hist, &rng_spec, &scratch, &out, abi.no_token);
            try std.testing.expectEqual(@as(usize, 1), res.accepted);
            try std.testing.expectEqual(expected_tok, out[0]);
        }
    }
}

test "sampler (#471): direct sample, sampleShaped, and verifySpeculative refuse invalid Sampling" {
    var scratch: SamplerScratch = .{};
    defer scratch.deinit(std.testing.allocator);
    var hist: TokenHistory = .{};
    defer hist.deinit(std.testing.allocator);
    try hist.record(std.testing.allocator, 0);
    var rng = Philox4x32.init(0x471_0009);

    const nan = std.math.nan(f32);
    const inf = std.math.inf(f32);
    const bad_bias = [_]abi.Bias{.{ .token = 0, .bias = nan }};

    const bad_cfgs = [_]abi.Sampling{
        .{ .temperature = nan },
        .{ .temperature = inf },
        .{ .temperature = -inf },
        .{ .temperature = -0.1 },
        .{ .top_p = nan },
        .{ .top_p = 0.0 },
        .{ .top_p = 1.5 },
        .{ .min_p = nan },
        .{ .min_p = -0.1 },
        .{ .min_p = 1.5 },
        .{ .repeat_penalty = nan },
        .{ .repeat_penalty = 0.0 },
        .{ .repeat_penalty = -1.0 },
        .{ .frequency_penalty = nan },
        .{ .frequency_penalty = inf },
        .{ .presence_penalty = -inf },
        .{ .logit_bias = .{ .ptr = null, .len = 1 } },
        .{ .logit_bias = abi.span(abi.Bias, &bad_bias) },
    };

    for (bad_cfgs) |cfg| {
        const orig = [_]f32{ 1.0, 2.0, 3.0 };
        var shaped_row = orig;
        var r0 = orig;
        var r1 = orig;
        const rows = [_][]f32{ &r0, &r1 };
        var out: [2]u32 = undefined;

        try std.testing.expectError(error.InvalidSampling, sample(std.testing.allocator, &orig, cfg, &rng, &scratch));
        try std.testing.expectError(error.InvalidSampling, sampleShaped(std.testing.allocator, &shaped_row, cfg, &hist, &rng, &scratch));
        // sampleShaped must fail closed before mutating logits in place.
        try std.testing.expectEqualSlices(f32, &orig, &shaped_row);
        try std.testing.expectError(error.InvalidSampling, verifySpeculative(std.testing.allocator, &.{2}, &rows, cfg, &hist, &rng, &scratch, &out, abi.no_token));
    }

    // verifySpeculative validates Sampling upfront before checking row lengths.
    var empty_row = [_]f32{};
    const empty_rows = [_][]f32{&empty_row};
    var empty_out: [1]u32 = undefined;
    try std.testing.expectError(
        error.InvalidSampling,
        verifySpeculative(std.testing.allocator, &.{}, &empty_rows, .{ .temperature = nan }, &hist, &rng, &scratch, &empty_out, abi.no_token),
    );
}
