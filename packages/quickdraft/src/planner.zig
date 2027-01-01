//! Adaptive Width & Splash-Tree Expected-Value (EV) Planner.
//!
//! Pure-Zig, zero-allocation hot-path speculative width & tree-budget optimizer combining:
//! - Per-slot & per-depth online EMA acceptance tracker (`AcceptanceTracker`) with strict
//!   observed-label eligibility (never poisons unobserved descendants below a rejected parent).
//! - Deterministic online calibration (`VerifyBudget`, `CalibStream`, `CalibParams`) of chains and trees
//!   with separate greedy/sampled 4,096-label rolling histories, a prior for each drafter
//!   (`AcceptancePrior`) and damped Newton fits in `f64`.
//! - Exact-shape `(active_lanes, physical_w)` latency table (`StepCosts`) with 2-sample PSO
//!   warmup filtering, `compiled_or_repacked` guards, `>2.5x` spike rejection, and monotone
//!   linear interpolation/extrapolation.
//! - Hardware compute-knee protection (`ComputeKneeConfig`) for `B=1` linear/tree AND `B=64`
//!   pooled `GROUP_W` regimes (e.g. `W=4..8`).
//! - Bucketed `GroupPlanner`, exact-shape conservative `SplashGroupPlanner`, `W45AdaptPlanner`,
//!   and `AdaptiveWidthPlan` (`E[tokens]/verify_ms` optimizer with 5% hysteresis).
//! - Best-first marginal-EV Splash-Tree fan-out budget allocator (`allocateSplashTreeBudget`).

const std = @import("std");
const lifecycle = @import("qslifecycle");
const tree_mod = @import("tree.zig");

pub const Handle = lifecycle.Handle;

pub const MAX_TREE_NODES = tree_mod.MAX_TREE_NODES;
pub const MAX_TRACKED_DEPTH: usize = 16;
pub const MAX_TRACKED_SLOTS: usize = 64;
pub const MAX_SOLO_WIDTH: u8 = 16;
pub const MAX_GROUP_WIDTH: u8 = 8;

pub const history_cap: usize = 4096;
pub const refit_interval: u32 = 64;
pub const min_fit_labels: usize = 64;
pub const irls_iters: usize = 16;
pub const prob_eps = 1e-6;

pub const step_cost_warmup_samples: u32 = 2;
pub const step_cost_min_trusted: u32 = 3;
pub const step_cost_spike_ratio: f32 = 2.5;
pub const step_cost_ewma_alpha: f32 = 0.25;
pub const step_cost_table_cap: usize = 256;

pub const min_width: u8 = 1;
pub const min_samples: u32 = 3;
pub const ring_len: usize = 5;
pub const ewma_alpha: f32 = 0.25;
pub const default_ema_alpha: f32 = 0.20;
pub const default_fallback_base_ms: f32 = 9.0;
pub const default_fallback_step_ms: f32 = 1.4;
pub const default_hysteresis_margin: f32 = 0.05;
pub const reprobe_interval: u32 = 64;
/// A try that reaches this share of the present rate may have lost by chance, so it is no reason to wait longer.
pub const reprobe_near_miss: f32 = 0.75;
pub const outlier_clamp_ratio: f32 = 2.5;
pub const mad_to_sigma: f32 = 1.4826;
pub const low_n_cushion: f32 = 0.10;
pub const num_buckets: usize = 7;
pub const max_lane_entries: usize = 64;

pub const PlannerError = error{
    InvalidConfig,
    InvalidBudget,
    InvalidShape,
};

pub fn clampProb(raw_p: f32) f32 {
    if (!std.math.isFinite(raw_p)) return prob_eps;
    return std.math.clamp(raw_p, prob_eps, 1.0 - prob_eps);
}

pub fn logitF64(p_val: f64) f64 {
    const pc = std.math.clamp(p_val, prob_eps, 1.0 - prob_eps);
    return @log(pc / (1.0 - pc));
}

pub fn sigmoidF64(x_val: f64) f64 {
    if (!std.math.isFinite(x_val)) return if (x_val > 0.0) 1.0 else 0.0;
    const xc = std.math.clamp(x_val, -30.0, 30.0);
    if (xc >= 0.0) {
        return 1.0 / (1.0 + @exp(-xc));
    }
    const ez = @exp(xc);
    return ez / (1.0 + ez);
}

pub fn logitF32(raw_p: f32) f32 {
    return @floatCast(logitF64(@floatCast(clampProb(raw_p))));
}

pub fn sigmoidF32(x_val: f32) f32 {
    return @floatCast(sigmoidF64(@floatCast(x_val)));
}

// ── Per-Slot & Per-Depth Online EMA Acceptance Tracker ───────────────────────

const SlotStatEntry = struct {
    occupied: bool = false,
    handle: Handle = Handle.invalid,
    ema_accepted: f32 = 0.0,
    rounds: u32 = 0,
    last_seq: u64 = 0,
};

pub const AcceptanceTracker = struct {
    alpha: f32 = default_ema_alpha,
    depth_ema: [MAX_TRACKED_DEPTH]f32 = @splat(0.65),
    depth_samples: [MAX_TRACKED_DEPTH]u32 = @splat(0),
    slot_stats: [MAX_TRACKED_SLOTS]SlotStatEntry = @splat(.{}),
    slot_seq: u64 = 0,

    pub fn init(alpha: f32) AcceptanceTracker {
        const a = if (std.math.isFinite(alpha) and alpha > 0.0 and alpha <= 1.0) alpha else default_ema_alpha;
        return .{ .alpha = a };
    }

    pub fn reset(self: *AcceptanceTracker) void {
        const a = self.alpha;
        self.* = init(a);
    }

    fn findSlotEntryConst(self: *const AcceptanceTracker, slot_handle: Handle) ?*const SlotStatEntry {
        if (!slot_handle.isValid()) return null;
        for (&self.slot_stats) |*e| {
            if (e.occupied and Handle.eql(e.handle, slot_handle)) return e;
        }
        return null;
    }

    fn findOrAllocSlotEntry(self: *AcceptanceTracker, slot_handle: Handle) ?*SlotStatEntry {
        if (!slot_handle.isValid()) return null;
        var free_idx: ?usize = null;
        var lru_idx: usize = 0;
        var lru_seq: u64 = std.math.maxInt(u64);
        for (&self.slot_stats, 0..) |*e, idx| {
            if (e.occupied) {
                if (Handle.eql(e.handle, slot_handle)) return e;
                if (e.last_seq < lru_seq) {
                    lru_seq = e.last_seq;
                    lru_idx = idx;
                }
            } else if (free_idx == null) {
                free_idx = idx;
            }
        }
        const dst = free_idx orelse lru_idx;
        self.slot_stats[dst] = .{
            .occupied = true,
            .handle = slot_handle,
        };
        return &self.slot_stats[dst];
    }

    pub fn resetSlot(self: *AcceptanceTracker, slot_handle: Handle) void {
        if (!slot_handle.isValid()) return;
        for (&self.slot_stats) |*e| {
            if (e.occupied and Handle.eql(e.handle, slot_handle)) {
                e.* = .{};
                return;
            }
        }
    }

    /// Record one verification round for `slot_handle` with `drafted_len` proposed drafts
    /// and `accepted_drafts` accepted drafts.
    ///
    /// Strictly respects observed-label eligibility: only depths `0 .. min(accepted_drafts, drafted_len - 1)`
    /// are observed (`d < accepted_drafts` -> 1.0, `d == accepted_drafts` -> 0.0).
    pub fn observeRound(
        self: *AcceptanceTracker,
        slot_handle: Handle,
        drafted_len: usize,
        accepted_drafts: usize,
    ) void {
        const acc_clamped = @min(accepted_drafts, drafted_len);
        if (self.findOrAllocSlotEntry(slot_handle)) |entry| {
            const acc_f: f32 = @floatFromInt(acc_clamped);
            self.slot_seq +|= 1;
            entry.last_seq = self.slot_seq;
            entry.rounds +|= 1;
            if (entry.rounds == 1) {
                entry.ema_accepted = acc_f;
            } else {
                entry.ema_accepted =
                    (1.0 - self.alpha) * entry.ema_accepted + self.alpha * acc_f;
            }
        }

        if (drafted_len == 0) return;
        const last_eligible = @min(@min(acc_clamped, drafted_len - 1), MAX_TRACKED_DEPTH - 1);
        var d: usize = 0;
        while (d <= last_eligible) : (d += 1) {
            const obs: f32 = if (d < acc_clamped) 1.0 else 0.0;
            self.depth_samples[d] +|= 1;
            if (self.depth_samples[d] == 1) {
                self.depth_ema[d] = obs;
            } else if (self.depth_samples[d] <= min_samples) {
                const n_f: f32 = @floatFromInt(self.depth_samples[d]);
                self.depth_ema[d] += (obs - self.depth_ema[d]) / n_f;
            } else {
                self.depth_ema[d] = (1.0 - self.alpha) * self.depth_ema[d] + self.alpha * obs;
            }
        }
    }

    pub fn depthAcceptRate(self: *const AcceptanceTracker, depth: usize) f32 {
        const idx = @min(depth, MAX_TRACKED_DEPTH - 1);
        return std.math.clamp(self.depth_ema[idx], 0.0, 1.0);
    }

    pub fn slotAcceptedEma(self: *const AcceptanceTracker, slot_handle: Handle) f32 {
        const entry = self.findSlotEntryConst(slot_handle) orelse return 0.0;
        return entry.ema_accepted;
    }

    /// Expected committed tokens `1 + sum_{d=0}^{width-2} prod_{k=0}^{d} p_accept[k]`
    /// for a linear draft block of total verify width `width` (`1` anchor + `width - 1` drafts).
    pub fn expectedLinearTokens(self: *const AcceptanceTracker, width: u8) f32 {
        if (width == 0) return 0.0;
        var expected: f64 = 1.0;
        var reach: f64 = 1.0;
        const n_drafts = @as(usize, width - 1);
        var d: usize = 0;
        while (d < n_drafts) : (d += 1) {
            reach *= @as(f64, @floatCast(self.depthAcceptRate(d)));
            expected += reach;
        }
        return @floatCast(expected);
    }
};

// ── Online Calibrated Acceptance Budget (vendored from Splash `runtime/model/VerifyBudget.cpp`) ─

pub const ObservedLabel = struct {
    raw_logit: f32 = 0.0,
    pos: u8 = 0,
    accepted: u8 = 0,
    /// The bound that the token's siblings left for its chance (`TreeNode.accept_cap`).
    cap: f32 = 1.0,

    /// A label whose cap bounds its chance says nothing about the parameters.
    fn capped(self: *const ObservedLabel, eta: f64) bool {
        return self.cap < 1.0 and eta > logitF64(self.cap);
    }
};

/// `P(accept) = sigmoid(slope * logit(q) + bias[pos])` for a draft probability `q`.
pub const CalibParams = struct {
    fitted: bool = false,
    slope: f32 = 1.0,
    bias: [MAX_TRACKED_DEPTH]f32 = @splat(0.0),

    pub fn calibratedProb(self: *const CalibParams, pos: usize, raw_prob: f32) f32 {
        if (!std.math.isFinite(raw_prob)) return 0.0;
        const p_bounded = std.math.clamp(raw_prob, 0.0, 1.0);
        const bias = self.bias[@min(pos, MAX_TRACKED_DEPTH - 1)];
        if (self.slope == 1.0 and bias == 0.0) return p_bounded;
        return @floatCast(sigmoidF64(@as(f64, self.slope) * logitF64(p_bounded) + bias));
    }
};

/// What a budget assumes before it has labels, and how many labels it takes to move it.
/// The default takes a draft probability as the chance itself. Both precisions must be above 0.
pub const AcceptancePrior = struct {
    slope: f32 = 1.0,
    bias: [MAX_TRACKED_DEPTH]f32 = @splat(0.0),
    slope_precision: f64 = 1.0,
    bias_precision: f64 = 1.0,

    /// Splash's fit for DFlash2 drafters. It has 7 positions; the later ones take the last value.
    pub const dflash2: AcceptancePrior = .{
        .slope = 0.7,
        .bias = [_]f32{ 0.0, -0.35, -0.8, -0.75, -0.75, -0.85 } ++ @as([MAX_TRACKED_DEPTH - 6]f32, @splat(-0.45)),
        .slope_precision = 50.0,
        .bias_precision = 4.0,
    };
};

const Theta = struct {
    slope: f64,
    bias: [MAX_TRACKED_DEPTH]f64,

    fn of(slope: f32, bias: [MAX_TRACKED_DEPTH]f32) Theta {
        var out: Theta = .{ .slope = slope, .bias = undefined };
        for (&out.bias, bias) |*o, b| o.* = b;
        return out;
    }

    fn eta(self: *const Theta, label: *const ObservedLabel) f64 {
        return self.slope * label.raw_logit + self.bias[label.pos];
    }

    /// The negative log posterior, up to a constant.
    fn objective(self: *const Theta, labels: []const ObservedLabel, prior: *const AcceptancePrior) f64 {
        var value: f64 = 0.0;
        for (labels) |*label| {
            const z = @min(self.eta(label), if (label.cap < 1.0) logitF64(label.cap) else std.math.inf(f64));
            const margin = if (label.accepted != 0) z else -z;
            value += if (margin > 0.0) std.math.log1p(@exp(-margin)) else -margin + std.math.log1p(@exp(margin));
        }
        const ds = self.slope - prior.slope;
        value += 0.5 * prior.slope_precision * ds * ds;
        for (self.bias, prior.bias) |b, b0| value += 0.5 * prior.bias_precision * (b - b0) * (b - b0);
        return value;
    }
};

/// The most likely parameters for `labels` under `prior`, by damped Newton steps from `start`.
/// Every label needs a finite `raw_logit` and `pos < MAX_TRACKED_DEPTH`.
pub fn fitAcceptance(labels: []const ObservedLabel, start: CalibParams, prior: AcceptancePrior) CalibParams {
    var theta: Theta = .of(start.slope, start.bias);
    var current = theta.objective(labels, &prior);
    for (0..irls_iters) |_| {
        var g_s = prior.slope_precision * (theta.slope - prior.slope);
        var h_ss = prior.slope_precision;
        var g_b: [MAX_TRACKED_DEPTH]f64 = undefined;
        var h_sb: [MAX_TRACKED_DEPTH]f64 = @splat(0.0);
        var h_bb: [MAX_TRACKED_DEPTH]f64 = @splat(prior.bias_precision);
        for (&g_b, theta.bias, prior.bias) |*g, b, b0| g.* = prior.bias_precision * (b - b0);

        for (labels) |*label| {
            const eta = theta.eta(label);
            if (label.capped(eta)) continue;
            const x: f64 = label.raw_logit;
            const p = sigmoidF64(eta);
            const residual = p - @as(f64, @floatFromInt(label.accepted));
            const weight = p * (1.0 - p);
            g_s += residual * x;
            h_ss += weight * x * x;
            g_b[label.pos] += residual;
            h_sb[label.pos] += weight * x;
            h_bb[label.pos] += weight;
        }

        // The Hessian is an arrowhead: only the slope couples the positions.
        var schur = h_ss;
        var rhs = g_s;
        for (h_sb, h_bb, g_b) |sb, bb, g| {
            schur -= sb * sb / bb;
            rhs -= sb * g / bb;
        }
        const step_s = rhs / schur;

        var scale: f64 = 1.0;
        const next: Theta, const value: f64 = for (0..30) |_| {
            var candidate: Theta = .{ .slope = theta.slope - scale * step_s, .bias = undefined };
            for (&candidate.bias, theta.bias, h_sb, h_bb, g_b) |*o, b, sb, bb, g| {
                o.* = b - scale * (g - sb * step_s) / bb;
            }
            const v = candidate.objective(labels, &prior);
            if (v <= current) break .{ candidate, v };
            scale *= 0.5;
        } else break;

        var largest = @abs(next.slope - theta.slope);
        for (next.bias, theta.bias) |n, b| largest = @max(largest, @abs(n - b));
        theta = next;
        current = value;
        if (largest < 1e-9) break;
    }

    var out: CalibParams = .{ .fitted = true, .slope = @floatCast(theta.slope) };
    for (&out.bias, theta.bias) |*o, b| o.* = @floatCast(b);
    return out;
}

pub const CalibStream = struct {
    labels: [history_cap]ObservedLabel = @splat(.{}),
    head: usize = 0,
    len: usize = 0,
    total_cycles: u64 = 0,
    cycles_since_refit: u32 = 0,
    refit_count: u32 = 0,
    prior: AcceptancePrior = .{},
    params: CalibParams = .{},

    pub fn init(prior: AcceptancePrior) CalibStream {
        return .{ .prior = prior, .params = .{ .slope = prior.slope, .bias = prior.bias } };
    }

    pub fn reset(self: *CalibStream) void {
        self.* = .init(self.prior);
    }

    fn append(self: *CalibStream, label: ObservedLabel) void {
        self.labels[self.head] = label;
        self.head = (self.head + 1) % history_cap;
        if (self.len < history_cap) self.len += 1;
    }

    fn endCycle(self: *CalibStream) void {
        self.total_cycles +|= 1;
        self.cycles_since_refit +|= 1;
        if (self.cycles_since_refit >= refit_interval and self.len >= min_fit_labels) {
            self.refit();
            self.cycles_since_refit = 0;
        }
    }

    /// Label every row of `tree` whose parent the target reached, siblings included: accepted if it holds the
    /// target's token after its parent. `target_tokens` are the target's tokens from the anchor on, as in
    /// `VerifyResult.emittedTokens()`. A row with a cap or a probability outside `[0, 1]` gets no label.
    /// Returns the number of labels.
    pub fn recordTree(self: *CalibStream, tree: *const tree_mod.TreeDraft, target_tokens: []const i32) usize {
        const nodes = tree.slice();
        if (nodes.len == 0) return 0;
        for (nodes, 0..) |*node, row| {
            if (row == 0) {
                if (node.parent != null) return 0;
            } else {
                const parent = node.parent orelse return 0;
                if (parent >= row) return 0;
            }
        }
        var on_path: [MAX_TREE_NODES]bool = @splat(false);
        on_path[0] = true;
        var added: usize = 0;
        for (nodes, 0..) |*node, row| {
            const parent = node.parent orelse continue;
            const at = tree.nodes[parent].depth;
            if (!on_path[parent] or at >= target_tokens.len) continue;
            const accepted = node.token_id == target_tokens[at];
            on_path[row] = accepted;
            if (!(node.accept_cap >= 0.0 and node.accept_cap <= 1.0)) continue;
            if (!(node.draft_prob >= 0.0 and node.draft_prob <= 1.0)) continue;
            self.append(.{
                .raw_logit = @floatCast(logitF64(node.draft_prob)),
                .pos = @intCast(@min(at, MAX_TRACKED_DEPTH - 1)),
                .accepted = @intFromBool(accepted),
                .cap = node.accept_cap,
            });
            added += 1;
        }
        if (added > 0) self.endCycle();
        return added;
    }

    pub fn recordOutcome(self: *CalibStream, raw_probs: []const f32, accepted_drafts: usize) usize {
        if (raw_probs.len == 0) return 0;
        const last_eligible = @min(@min(accepted_drafts, raw_probs.len - 1), MAX_TRACKED_DEPTH - 1);
        var added: usize = 0;
        var p_idx: usize = 0;
        while (p_idx <= last_eligible) : (p_idx += 1) {
            const rp = raw_probs[p_idx];
            if (!std.math.isFinite(rp)) continue;
            self.append(.{
                .raw_logit = @floatCast(logitF64(rp)),
                .pos = @intCast(p_idx),
                .accepted = @intFromBool(p_idx < accepted_drafts),
            });
            added += 1;
        }
        if (added > 0) self.endCycle();
        return added;
    }

    /// Fit the labels from the current parameters.
    pub fn refit(self: *CalibStream) void {
        if (self.len < min_fit_labels) return;
        self.params = fitAcceptance(self.labels[0..self.len], self.params, self.prior);
        self.refit_count +|= 1;
    }
};

pub const VerifyBudget = struct {
    greedy: CalibStream = .{},
    sampled: CalibStream = .{},

    pub fn init() VerifyBudget {
        return .{};
    }

    pub fn initWithPrior(prior: AcceptancePrior) VerifyBudget {
        return .{ .greedy = .init(prior), .sampled = .init(prior) };
    }

    pub fn resetAll(self: *VerifyBudget) void {
        self.greedy.reset();
        self.sampled.reset();
    }

    pub fn streamConst(self: *const VerifyBudget, is_sampled: bool) *const CalibStream {
        return if (is_sampled) &self.sampled else &self.greedy;
    }

    pub fn streamMut(self: *VerifyBudget, is_sampled: bool) *CalibStream {
        return if (is_sampled) &self.sampled else &self.greedy;
    }

    pub fn isFitted(self: *const VerifyBudget, is_sampled: bool) bool {
        return self.streamConst(is_sampled).params.fitted;
    }

    pub fn params(self: *const VerifyBudget, is_sampled: bool) CalibParams {
        return self.streamConst(is_sampled).params;
    }

    pub fn recordOutcome(self: *VerifyBudget, raw_probs: []const f32, accepted_drafts: usize, is_sampled: bool) usize {
        return self.streamMut(is_sampled).recordOutcome(raw_probs, accepted_drafts);
    }

    pub fn recordTree(
        self: *VerifyBudget,
        tree: *const tree_mod.TreeDraft,
        target_tokens: []const i32,
        is_sampled: bool,
    ) usize {
        return self.streamMut(is_sampled).recordTree(tree, target_tokens);
    }

    pub fn calibratedProb(self: *const VerifyBudget, pos: usize, raw_prob: f32, is_sampled: bool) f32 {
        return self.streamConst(is_sampled).params.calibratedProb(pos, raw_prob);
    }

    pub fn expectedCommittedTokens(
        self: *const VerifyBudget,
        raw_probs: []const f32,
        width: u8,
        is_sampled: bool,
    ) f32 {
        if (width == 0) return 0.0;
        var expected: f64 = 1.0;
        var reach: f64 = 1.0;
        const n_drafts = @min(@as(usize, width - 1), raw_probs.len);
        var d_idx: usize = 0;
        while (d_idx < n_drafts) : (d_idx += 1) {
            const p_cal: f64 = @floatCast(self.calibratedProb(d_idx, raw_probs[d_idx], is_sampled));
            reach *= p_cal;
            expected += reach;
        }
        return @floatCast(expected);
    }
};

// ── Exact-Shape Measured Latency Table (`StepCosts`) ─────────────────────────

pub const StepCostEntry = struct {
    occupied: bool = false,
    active_lanes: u16 = 0,
    physical_w: u8 = 0,
    warmup_seen: u32 = 0,
    trusted_count: u32 = 0,
    rejected_spikes: u32 = 0,
    ewma_ms: f32 = 0.0,
    min_ms: f32 = 0.0,
    last_seen_seq: u64 = 0,

    pub fn isTrusted(self: *const StepCostEntry) bool {
        return self.occupied and self.trusted_count >= step_cost_min_trusted and self.ewma_ms > 0.0;
    }
};

pub const StepCosts = struct {
    entries: [step_cost_table_cap]StepCostEntry = @splat(.{}),
    seq: u64 = 0,
    /// The first rounds of each shape that do not count, because its kernels may still be compiled.
    /// `0` is for a caller that compiles them before the first round.
    warmup_samples: u32 = step_cost_warmup_samples,

    pub fn init() StepCosts {
        return .{};
    }

    pub fn reset(self: *StepCosts) void {
        self.* = .{ .warmup_samples = self.warmup_samples };
    }

    pub fn entryFor(self: *const StepCosts, active_lanes: u16, physical_w: u8) ?*const StepCostEntry {
        for (&self.entries) |*ent| {
            if (ent.occupied and ent.active_lanes == active_lanes and ent.physical_w == physical_w) {
                return ent;
            }
        }
        return null;
    }

    fn getOrCreateEntry(self: *StepCosts, active_lanes: u16, physical_w: u8) *StepCostEntry {
        var free_idx: ?usize = null;
        var evict_idx: usize = 0;
        var oldest_seq: u64 = std.math.maxInt(u64);

        for (&self.entries, 0..) |*ent, idx| {
            if (ent.occupied) {
                if (ent.active_lanes == active_lanes and ent.physical_w == physical_w) {
                    return ent;
                }
                if (ent.last_seen_seq < oldest_seq) {
                    oldest_seq = ent.last_seen_seq;
                    evict_idx = idx;
                }
            } else if (free_idx == null) {
                free_idx = idx;
            }
        }

        const dst_idx = free_idx orelse evict_idx;
        self.entries[dst_idx] = .{
            .occupied = true,
            .active_lanes = active_lanes,
            .physical_w = physical_w,
        };
        return &self.entries[dst_idx];
    }

    pub fn hasTrusted(self: *const StepCosts, active_lanes: u16, physical_w: u8) bool {
        const ent = self.entryFor(active_lanes, physical_w) orelse return false;
        return ent.isTrusted();
    }

    pub fn hasAnyTrustedForLanes(self: *const StepCosts, active_lanes: u16) bool {
        for (&self.entries) |*ent| {
            if (ent.isTrusted() and ent.active_lanes == active_lanes) return true;
        }
        return false;
    }

    pub fn observe(
        self: *StepCosts,
        active_lanes: u16,
        physical_w: u8,
        round_ms: f32,
        compiled_or_repacked: bool,
    ) bool {
        if (active_lanes == 0 or physical_w == 0 or !std.math.isFinite(round_ms) or round_ms <= 0.0) {
            return false;
        }

        const ent = self.getOrCreateEntry(active_lanes, physical_w);
        self.seq +|= 1;
        ent.last_seen_seq = self.seq;

        if (compiled_or_repacked) {
            ent.rejected_spikes +|= 1;
            return false;
        }

        if (ent.warmup_seen < self.warmup_samples) {
            ent.warmup_seen += 1;
            return false;
        }

        if (ent.trusted_count >= step_cost_min_trusted and round_ms > step_cost_spike_ratio * ent.ewma_ms) {
            ent.rejected_spikes +|= 1;
            return false;
        }

        if (ent.trusted_count == 0) {
            ent.ewma_ms = round_ms;
            ent.min_ms = round_ms;
            ent.trusted_count = 1;
        } else if (ent.trusted_count < step_cost_min_trusted) {
            const next_n: u32 = ent.trusted_count + 1;
            const n_f: f32 = @floatFromInt(next_n);
            ent.ewma_ms += (round_ms - ent.ewma_ms) / n_f;
            ent.min_ms = @min(ent.min_ms, round_ms);
            ent.trusted_count = next_n;
        } else {
            ent.ewma_ms = (1.0 - step_cost_ewma_alpha) * ent.ewma_ms + step_cost_ewma_alpha * round_ms;
            ent.min_ms = @min(ent.min_ms, round_ms);
            ent.trusted_count +|= 1;
        }
        return true;
    }

    pub fn predictMs(
        self: *const StepCosts,
        active_lanes: u16,
        physical_w: u8,
        fallback_base_ms: f32,
        fallback_step_ms: f32,
    ) f32 {
        const safe_base: f32 = if (std.math.isFinite(fallback_base_ms) and fallback_base_ms > 0.0) fallback_base_ms else 1.0;
        const safe_step: f32 = if (std.math.isFinite(fallback_step_ms) and fallback_step_ms >= 0.0) fallback_step_ms else 0.0;
        const w_eff: u8 = @max(physical_w, 1);

        if (self.entryFor(active_lanes, w_eff)) |exact| {
            if (exact.isTrusted()) return exact.ewma_ms;
        }

        var has_lo1 = false;
        var lo1_w: u8 = 0;
        var lo1_ms: f32 = 0.0;
        var has_lo2 = false;
        var lo2_w: u8 = 0;
        var lo2_ms: f32 = 0.0;

        var has_hi1 = false;
        var hi1_w: u8 = 255;
        var hi1_ms: f32 = 0.0;
        var has_hi2 = false;
        var hi2_w: u8 = 255;
        var hi2_ms: f32 = 0.0;

        for (&self.entries) |*ent| {
            if (!ent.isTrusted() or ent.active_lanes != active_lanes) continue;
            if (ent.physical_w < w_eff) {
                if (!has_lo1 or ent.physical_w > lo1_w) {
                    if (has_lo1) {
                        has_lo2 = true;
                        lo2_w = lo1_w;
                        lo2_ms = lo1_ms;
                    }
                    has_lo1 = true;
                    lo1_w = ent.physical_w;
                    lo1_ms = ent.ewma_ms;
                } else if (!has_lo2 or ent.physical_w > lo2_w) {
                    has_lo2 = true;
                    lo2_w = ent.physical_w;
                    lo2_ms = ent.ewma_ms;
                }
            } else if (ent.physical_w > w_eff) {
                if (!has_hi1 or ent.physical_w < hi1_w) {
                    if (has_hi1) {
                        has_hi2 = true;
                        hi2_w = hi1_w;
                        hi2_ms = hi1_ms;
                    }
                    has_hi1 = true;
                    hi1_w = ent.physical_w;
                    hi1_ms = ent.ewma_ms;
                } else if (!has_hi2 or ent.physical_w < hi2_w) {
                    has_hi2 = true;
                    hi2_w = ent.physical_w;
                    hi2_ms = ent.ewma_ms;
                }
            }
        }

        if (has_lo1 and has_hi1) {
            const hi_mono = @max(hi1_ms, lo1_ms);
            const frac: f32 = @as(f32, @floatFromInt(w_eff - lo1_w)) / @as(f32, @floatFromInt(hi1_w - lo1_w));
            return lo1_ms + frac * (hi_mono - lo1_ms);
        }

        if (has_lo1) {
            const slope_ms: f32 = if (has_lo2 and lo1_w > lo2_w)
                @max(@as(f32, 0.0), (lo1_ms - lo2_ms) / @as(f32, @floatFromInt(lo1_w - lo2_w)))
            else
                safe_step;
            return lo1_ms + slope_ms * @as(f32, @floatFromInt(w_eff - lo1_w));
        }

        if (has_hi1) {
            const slope_ms: f32 = if (has_hi2 and hi2_w > hi1_w)
                @max(@as(f32, 0.0), (hi2_ms - hi1_ms) / @as(f32, @floatFromInt(hi2_w - hi1_w)))
            else
                safe_step;
            const dec = slope_ms * @as(f32, @floatFromInt(hi1_w - w_eff));
            return @max(hi1_ms - dec, 0.1 * hi1_ms);
        }

        return safe_base + safe_step * @as(f32, @floatFromInt(w_eff - 1));
    }
};

// ── Compute-Knee Protection ──────────────────────────────────────────────────

pub const ComputeKneeConfig = struct {
    /// Maximum total packed verification tokens `active_lanes * W` before hitting the
    /// hardware GEMM / NAX compute knee (e.g. `512` permits `B=64 x W=8`, `256` clamps `B=64` to `W=4`).
    /// `0` disables the token-product cap.
    max_batch_tokens_knee: u32 = 512,
    /// Hard cap on per-lane width when `active_lanes > 1` (e.g. `GROUP_W` in `4..8`).
    max_pooled_width: u8 = MAX_GROUP_WIDTH,
    /// Hard cap on verify width for solo `B = 1` requests.
    max_solo_width: u8 = MAX_SOLO_WIDTH,
    /// Maximum allowed relative latency jump `ms(W) / ms(W-1)` before declaring a compute knee.
    /// When exceeded, candidate `W` (and wider) is clamped unless its EV gain exceeds the jump.
    max_step_jump_ratio: f32 = 1.60,

    pub fn effectiveMaxWidth(self: ComputeKneeConfig, active_lanes: u16, requested_max_w: u8) u8 {
        const lanes: u32 = @max(@as(u32, active_lanes), 1);
        const mode_cap: u8 = if (lanes == 1) self.max_solo_width else self.max_pooled_width;
        var cap: u8 = @min(@max(requested_max_w, 1), @max(mode_cap, 1));
        if (self.max_batch_tokens_knee > 0) {
            const knee_w_u32 = @max(self.max_batch_tokens_knee / lanes, 1);
            const knee_w: u8 = @intCast(@min(knee_w_u32, 255));
            cap = @min(cap, knee_w);
        }
        return @max(cap, 1);
    }
};

// ── Adaptive EV Width Optimizer (`E[tokens]/verify_ms`) ──────────────────────

pub const AdaptiveWidthResult = struct {
    chosen_w: u8,
    best_w: u8,
    best_score: f32,
    current_score: f32,
    expected_tokens: f32,
    predicted_ms: f32,
    knee_clamped: bool,
    used_cold_fallback: bool,
    switched: bool,
};

pub const AdaptiveWidthPlan = struct {
    fallback_base_ms: f32 = default_fallback_base_ms,
    fallback_step_ms: f32 = default_fallback_step_ms,
    hysteresis: f32 = default_hysteresis_margin,
    knee: ComputeKneeConfig = .{},

    pub fn select(
        self: AdaptiveWidthPlan,
        lanes: u16,
        min_w: u8,
        max_w: u8,
        current_w: u8,
        raw_probs: []const f32,
        is_sampled: bool,
        budget: *const VerifyBudget,
        costs: *const StepCosts,
    ) AdaptiveWidthResult {
        const safe_lanes: u16 = @max(lanes, 1);
        const knee_cap = self.knee.effectiveMaxWidth(safe_lanes, max_w);
        const knee_clamped = knee_cap < max_w;
        const lo: u8 = @min(@max(min_w, 1), knee_cap);
        const hi: u8 = @max(knee_cap, lo);
        const cur_clamped: u8 = if (current_w >= lo and current_w <= hi) current_w else lo;

        const is_warm = budget.isFitted(is_sampled) or costs.hasAnyTrustedForLanes(safe_lanes);
        if (!is_warm) {
            const cur_ev = budget.expectedCommittedTokens(raw_probs, cur_clamped, is_sampled);
            const cur_ms = costs.predictMs(safe_lanes, cur_clamped, self.fallback_base_ms, self.fallback_step_ms);
            const cur_sc: f32 = if (cur_ms > 0.0 and std.math.isFinite(cur_ms)) cur_ev / cur_ms else 0.0;
            return .{
                .chosen_w = cur_clamped,
                .best_w = cur_clamped,
                .best_score = cur_sc,
                .current_score = cur_sc,
                .expected_tokens = cur_ev,
                .predicted_ms = cur_ms,
                .knee_clamped = knee_clamped,
                .used_cold_fallback = true,
                .switched = false,
            };
        }

        var best_w: u8 = lo;
        var best_score: f32 = -1.0;
        var best_ev: f32 = 1.0;
        var best_ms: f32 = self.fallback_base_ms;
        var current_score: f32 = 0.0;
        var cur_ev_saved: f32 = 1.0;
        var cur_ms_saved: f32 = self.fallback_base_ms;
        var prev_ms: f32 = 0.0;
        var hit_latency_knee = knee_clamped;

        var cand_w: u8 = lo;
        while (cand_w <= hi) : (cand_w += 1) {
            const ev_toks = budget.expectedCommittedTokens(raw_probs, cand_w, is_sampled);
            const pred_ms = costs.predictMs(safe_lanes, cand_w, self.fallback_base_ms, self.fallback_step_ms);
            const sc: f32 = if (pred_ms > 0.0 and std.math.isFinite(pred_ms)) ev_toks / pred_ms else 0.0;

            if (cand_w == cur_clamped) {
                current_score = sc;
                cur_ev_saved = ev_toks;
                cur_ms_saved = pred_ms;
            }

            // Compute-knee latency cliff protection: if adding 1 draft token triggers an abrupt
            // latency cliff (`> max_step_jump_ratio`) without beating the best rate, stop widening.
            if (cand_w > lo and prev_ms > 0.0 and self.knee.max_step_jump_ratio > 1.0) {
                if (pred_ms > prev_ms * self.knee.max_step_jump_ratio and sc <= best_score) {
                    hit_latency_knee = true;
                    break;
                }
            }
            prev_ms = pred_ms;

            if (sc > best_score) {
                best_score = sc;
                best_w = cand_w;
                best_ev = ev_toks;
                best_ms = pred_ms;
            }
            if (cand_w == 255) break;
        }

        var chosen_w: u8 = best_w;
        var chosen_ev: f32 = best_ev;
        var chosen_ms: f32 = best_ms;
        if (current_w >= lo and current_w <= hi and best_w != cur_clamped) {
            if (best_score <= current_score * (1.0 + self.hysteresis)) {
                chosen_w = cur_clamped;
                chosen_ev = cur_ev_saved;
                chosen_ms = cur_ms_saved;
            }
        }

        return .{
            .chosen_w = chosen_w,
            .best_w = best_w,
            .best_score = best_score,
            .current_score = current_score,
            .expected_tokens = chosen_ev,
            .predicted_ms = chosen_ms,
            .knee_clamped = hit_latency_knee,
            .used_cold_fallback = false,
            .switched = (chosen_w != cur_clamped),
        };
    }
};

// ── Group Planners (`GroupPlanner`, `SplashGroupPlanner`, `W45AdaptPlanner`) ─

pub const BatchBucket = enum(usize) {
    b2 = 0, // 2..3 lanes
    b4 = 1, // 4..7 lanes
    b8 = 2, // 8..15 lanes
    b16 = 3, // 16..24 lanes
    b32 = 4, // 25..48 lanes
    b64 = 5, // 49..96 lanes
    b128 = 6, // 97..256 lanes
};

pub fn bucketForLanes(n_lanes: usize) ?BatchBucket {
    if (n_lanes < 2 or n_lanes > 256) return null;
    if (n_lanes <= 3) return .b2;
    if (n_lanes <= 7) return .b4;
    if (n_lanes <= 15) return .b8;
    if (n_lanes <= 24) return .b16;
    if (n_lanes <= 48) return .b32;
    if (n_lanes <= 96) return .b64;
    return .b128;
}

pub fn priorWidth(bucket: BatchBucket, max_allowed_w: u8) u8 {
    const capped = std.math.clamp(max_allowed_w, min_width, MAX_GROUP_WIDTH);
    const raw_prior: u8 = switch (bucket) {
        .b2, .b4, .b8, .b16 => 4,
        .b32, .b64 => 4,
        .b128 => 2,
    };
    return @min(raw_prior, capped);
}

fn insertionSortAsc(buf: []f32) void {
    var i: usize = 1;
    while (i < buf.len) : (i += 1) {
        const key = buf[i];
        var j: usize = i;
        while (j > 0 and buf[j - 1] > key) : (j -= 1) {
            buf[j] = buf[j - 1];
        }
        buf[j] = key;
    }
}

fn medianOfSorted(sorted: []const f32) f32 {
    if (sorted.len == 0) return 0.0;
    const mid = sorted.len / 2;
    if (sorted.len % 2 == 1) return sorted[mid];
    return 0.5 * (sorted[mid - 1] + sorted[mid]);
}

pub const WidthStats = struct {
    sample_count: u32 = 0,
    last_sampled_round: u64 = 0,

    recent_ms: [ring_len]f32 = @splat(0.0),
    recent_len: u8 = 0,
    recent_head: u8 = 0,

    median_ms: f32 = 0.0,
    ewma_ms: f32 = 0.0,
    upper_ms: f32 = 0.0,
    ewma_accepted: f32 = 0.0,

    pub fn isTrusted(self: *const WidthStats) bool {
        return self.sample_count >= min_samples;
    }

    pub fn expectedRate(self: *const WidthStats) f32 {
        if (self.sample_count == 0 or self.ewma_ms <= 0.0) return 0.0;
        return self.ewma_accepted / self.ewma_ms;
    }

    pub fn conservativeRate(self: *const WidthStats) f32 {
        if (self.sample_count == 0 or self.upper_ms <= 0.0) return 0.0;
        return self.ewma_accepted / self.upper_ms;
    }

    fn recomputeWindowMetrics(self: *WidthStats) f32 {
        const len: usize = @intCast(self.recent_len);
        var sorted: [ring_len]f32 = undefined;
        @memcpy(sorted[0..len], self.recent_ms[0..len]);
        insertionSortAsc(sorted[0..len]);
        const med = medianOfSorted(sorted[0..len]);
        self.median_ms = med;

        var devs: [ring_len]f32 = undefined;
        for (0..len) |k| {
            devs[k] = @abs(sorted[k] - med);
        }
        insertionSortAsc(devs[0..len]);
        const mad = medianOfSorted(devs[0..len]);
        return mad_to_sigma * mad;
    }

    fn updateUpperBound(self: *WidthStats, sigma_ms: f32) void {
        const n_f: f32 = @floatFromInt(@max(self.sample_count, 1));
        const se_ms: f32 = sigma_ms / @sqrt(n_f);
        const base_ms: f32 = @max(self.ewma_ms, self.median_ms);
        if (self.sample_count < min_samples) {
            self.upper_ms = base_ms * (1.0 + low_n_cushion / @sqrt(n_f)) + 2.0 * se_ms;
        } else {
            self.upper_ms = base_ms + 2.0 * se_ms;
        }
    }

    pub fn observe(self: *WidthStats, round_ms: f32, accepted_per_lane: f32, round_idx: u64) void {
        self.recent_ms[self.recent_head] = round_ms;
        self.recent_head = @intCast((@as(usize, self.recent_head) + 1) % ring_len);
        if (self.recent_len < ring_len) self.recent_len += 1;

        self.sample_count +|= 1;
        self.last_sampled_round = round_idx;

        const sigma_ms = self.recomputeWindowMetrics();

        if (self.sample_count == 1) {
            self.ewma_ms = round_ms;
            self.ewma_accepted = accepted_per_lane;
        } else if (self.sample_count <= min_samples) {
            self.ewma_ms = self.median_ms;
            const n_f: f32 = @floatFromInt(self.sample_count);
            self.ewma_accepted += (accepted_per_lane - self.ewma_accepted) / n_f;
        } else {
            const clamped_ms = if (self.median_ms > 0.0)
                @min(round_ms, outlier_clamp_ratio * self.median_ms)
            else
                round_ms;
            self.ewma_ms = (1.0 - ewma_alpha) * self.ewma_ms + ewma_alpha * clamped_ms;
            self.ewma_accepted = (1.0 - ewma_alpha) * self.ewma_accepted + ewma_alpha * accepted_per_lane;
        }

        self.updateUpperBound(sigma_ms);
    }

    fn applyConfirmedReprobe(
        self: *WidthStats,
        samples_ms: [min_samples]f32,
        samples_acc: [min_samples]f32,
        round_idx: u64,
    ) void {
        self.recent_ms = @splat(0.0);
        for (0..min_samples) |k| {
            self.recent_ms[k] = samples_ms[k];
        }
        self.recent_len = @intCast(min_samples);
        self.recent_head = @intCast(min_samples % ring_len);
        self.sample_count +|= min_samples;
        self.last_sampled_round = round_idx;

        var sorted_acc: [min_samples]f32 = samples_acc;
        insertionSortAsc(&sorted_acc);
        const med_acc = medianOfSorted(&sorted_acc);

        const sigma_ms = self.recomputeWindowMetrics();
        self.ewma_ms = self.median_ms;
        self.ewma_accepted = med_acc;
        self.updateUpperBound(sigma_ms);
    }
};

pub const ReprobeState = struct {
    active: bool = false,
    target_w: u8 = 0,
    samples: u8 = 0,
    incumbent_rate: f32 = 0.0,
    last_rejected_w: u8 = 0,
    ms_buf: [min_samples]f32 = @splat(0.0),
    acc_buf: [min_samples]f32 = @splat(0.0),
};

pub const SplashLaneState = struct {
    occupied: bool = false,
    active_lanes: u16 = 0,
    last_seen_seq: u64 = 0,
    widths: [MAX_GROUP_WIDTH]WidthStats = @splat(.{}),
    total_rounds: u64 = 0,
    rounds_since_reprobe: u32 = 0,
    /// The rounds to wait before the next try of another width.
    reprobe_wait: u32 = reprobe_interval,
    last_chosen_w: u8 = 0,
    reprobe: ReprobeState = .{},

    /// End the try of `tried_w`, which reached `rate`.
    fn endReprobe(self: *SplashLaneState, tried_w: u8, rate: f32, planner: *const SplashGroupPlanner) void {
        const incumbent_rate = self.reprobe.incumbent_rate;
        self.reprobe = .{ .last_rejected_w = if (planner.wins(rate, incumbent_rate)) 0 else tried_w };
        self.rounds_since_reprobe = 0;
        self.reprobe_wait = if (rate >= incumbent_rate * reprobe_near_miss)
            reprobe_interval
        else
            @min(self.reprobe_wait *| 2, @max(planner.max_reprobe_wait, reprobe_interval));
    }
};

/// Exact-`(active_lanes, realized_w)` conservative group planner supporting `W in 1..8`
/// (`B=2..64` pooled `GROUP_W` with `StepCosts` spike protection and 5% hysteresis).
pub const SplashGroupPlanner = struct {
    lanes: [max_lane_entries]SplashLaneState = @splat(.{}),
    step_costs: StepCosts = StepCosts.init(),
    knee: ComputeKneeConfig = .{},
    hysteresis: f32 = default_hysteresis_margin,
    /// Each try of another width that clearly loses doubles the wait for the next one, from `reprobe_interval` up to
    /// this number of rounds. A win or a near miss (`reprobe_near_miss`) starts at `reprobe_interval` again.
    max_reprobe_wait: u32 = reprobe_interval,
    seq: u64 = 0,

    pub fn init() SplashGroupPlanner {
        return .{};
    }

    pub fn reset(self: *SplashGroupPlanner) void {
        self.lanes = @splat(.{});
        self.step_costs.reset();
        self.seq = 0;
    }

    pub fn laneStateConst(self: *const SplashGroupPlanner, active_lanes: u16) ?*const SplashLaneState {
        for (&self.lanes) |*ls| {
            if (ls.occupied and ls.active_lanes == active_lanes) return ls;
        }
        return null;
    }

    fn getOrCreateLaneState(self: *SplashGroupPlanner, active_lanes: u16) *SplashLaneState {
        var free_idx: ?usize = null;
        var evict_idx: usize = 0;
        var oldest_seq: u64 = std.math.maxInt(u64);

        for (&self.lanes, 0..) |*ls, idx| {
            if (ls.occupied) {
                if (ls.active_lanes == active_lanes) {
                    self.seq +|= 1;
                    ls.last_seen_seq = self.seq;
                    return ls;
                }
                if (ls.last_seen_seq < oldest_seq) {
                    oldest_seq = ls.last_seen_seq;
                    evict_idx = idx;
                }
            } else if (free_idx == null) {
                free_idx = idx;
            }
        }

        const dst_idx = free_idx orelse evict_idx;
        self.seq +|= 1;
        self.lanes[dst_idx] = .{
            .occupied = true,
            .active_lanes = active_lanes,
            .last_seen_seq = self.seq,
        };
        return &self.lanes[dst_idx];
    }

    fn isWidthTrusted(self: *const SplashGroupPlanner, ls: *const SplashLaneState, w: u8) bool {
        if (w < min_width or w > MAX_GROUP_WIDTH) return false;
        const idx = @as(usize, w - min_width);
        return ls.widths[idx].isTrusted() and self.step_costs.hasTrusted(ls.active_lanes, w);
    }

    fn conservativeRateFromState(self: *const SplashGroupPlanner, ls: *const SplashLaneState, idx: usize, w: u8) f32 {
        const ws = &ls.widths[idx];
        if (ws.sample_count == 0) return 0.0;
        const sc_ms = if (self.step_costs.entryFor(ls.active_lanes, w)) |ent|
            (if (ent.isTrusted()) ent.ewma_ms else 0.0)
        else
            0.0;
        const denom = @max(ws.upper_ms, sc_ms);
        if (denom <= 0.0 or !std.math.isFinite(denom)) return 0.0;
        return ws.ewma_accepted / denom;
    }

    fn wins(self: *const SplashGroupPlanner, rate: f32, incumbent_rate: f32) bool {
        return rate > incumbent_rate * (1.0 + self.hysteresis);
    }

    pub fn recordRound(
        self: *SplashGroupPlanner,
        active_lanes: u16,
        realized_w: u8,
        round_ms: f32,
        accepted_toks_sum: u32,
        compiled_or_repacked: bool,
    ) void {
        if (active_lanes == 0 or realized_w < min_width or realized_w > MAX_GROUP_WIDTH) return;
        if (!std.math.isFinite(round_ms) or round_ms <= 0.0) return;

        // First feed StepCosts (handles 2-sample PSO warmup & >2.5x spike filter).
        const cost_ok = self.step_costs.observe(active_lanes, realized_w, round_ms, compiled_or_repacked);
        if (!cost_ok) return;

        const raw_acc: f32 = @as(f32, @floatFromInt(accepted_toks_sum)) / @as(f32, @floatFromInt(active_lanes));
        if (!std.math.isFinite(raw_acc) or raw_acc < 0.0) return;
        const acc_per_lane = @min(raw_acc, @as(f32, @floatFromInt(realized_w)));

        const idx: usize = @as(usize, realized_w - min_width);
        const ls = self.getOrCreateLaneState(active_lanes);
        ls.total_rounds +|= 1;

        if (ls.reprobe.active and ls.reprobe.target_w == realized_w) {
            const rp = &ls.reprobe;
            if (rp.samples == 0) {
                const instant_rate = acc_per_lane / round_ms;
                if (!self.wins(instant_rate, rp.incumbent_rate)) {
                    ls.widths[idx].observe(round_ms, acc_per_lane, ls.total_rounds);
                    ls.endReprobe(realized_w, instant_rate, self);
                    return;
                }
            }

            const slot: usize = @intCast(rp.samples);
            rp.ms_buf[slot] = round_ms;
            rp.acc_buf[slot] = acc_per_lane;
            rp.samples += 1;

            if (rp.samples >= min_samples) {
                ls.widths[idx].applyConfirmedReprobe(rp.ms_buf, rp.acc_buf, ls.total_rounds);
                ls.endReprobe(realized_w, self.conservativeRateFromState(ls, idx, realized_w), self);
            }
            return;
        }

        ls.widths[idx].observe(round_ms, acc_per_lane, ls.total_rounds);
        if (ls.last_chosen_w != 0 and !ls.reprobe.active) {
            ls.rounds_since_reprobe +|= 1;
        }
    }

    pub fn chooseWidthInRange(
        self: *SplashGroupPlanner,
        active_lanes: u16,
        current_w: u8,
        min_allowed_w: u8,
        max_allowed_w: u8,
    ) u8 {
        const knee_cap = self.knee.effectiveMaxWidth(active_lanes, @min(max_allowed_w, MAX_GROUP_WIDTH));
        const hi = std.math.clamp(knee_cap, min_width, MAX_GROUP_WIDTH);
        const lo = @min(std.math.clamp(min_allowed_w, min_width, MAX_GROUP_WIDTH), hi);
        if (active_lanes == 0) return hi;

        const ls = self.getOrCreateLaneState(active_lanes);

        // 1. Warmup: probe sensible prior, then all eligible widths up to `hi`.
        const raw_prior: u8 = if (active_lanes <= 64) 4 else 2;
        const prior = std.math.clamp(raw_prior, lo, hi);
        if (!self.isWidthTrusted(ls, prior)) return prior;

        var cand_w: u8 = lo;
        while (cand_w <= hi) : (cand_w += 1) {
            if (!self.isWidthTrusted(ls, cand_w)) return cand_w;
        }

        // 2. Continue in-progress confirmation re-probe.
        if (ls.reprobe.active) {
            if (ls.reprobe.target_w >= lo and ls.reprobe.target_w <= hi) {
                return ls.reprobe.target_w;
            }
            ls.reprobe.active = false;
            ls.reprobe.target_w = 0;
            ls.reprobe.samples = 0;
        }

        var incumbent_w: u8 = 0;
        if (current_w >= lo and current_w <= hi) {
            if (current_w == ls.reprobe.last_rejected_w and ls.last_chosen_w >= lo and ls.last_chosen_w <= hi) {
                incumbent_w = ls.last_chosen_w;
            } else {
                incumbent_w = current_w;
            }
        } else if (ls.last_chosen_w >= lo and ls.last_chosen_w <= hi) {
            incumbent_w = ls.last_chosen_w;
        }
        ls.reprobe.last_rejected_w = 0;

        // 3. Steady-state argmax on conservative lower-confidence-bound rate + 5% hysteresis.
        var best_w: u8 = lo;
        var best_rate: f32 = -1.0;
        cand_w = lo;
        while (cand_w <= hi) : (cand_w += 1) {
            const idx = @as(usize, cand_w - min_width);
            const rate = self.conservativeRateFromState(ls, idx, cand_w);
            if (rate > best_rate) {
                best_rate = rate;
                best_w = cand_w;
            }
        }

        var chosen_w: u8 = best_w;
        if (incumbent_w != 0 and incumbent_w != best_w) {
            const inc_idx = @as(usize, incumbent_w - min_width);
            const inc_rate = self.conservativeRateFromState(ls, inc_idx, incumbent_w);
            if (best_rate <= inc_rate * (1.0 + self.hysteresis)) {
                chosen_w = incumbent_w;
            }
        }
        ls.last_chosen_w = chosen_w;

        // 4. Periodic re-probe after `reprobe_wait` steady-state rounds.
        if (hi > lo and ls.rounds_since_reprobe >= ls.reprobe_wait) {
            var stale_w: u8 = 0;
            var oldest_round: u64 = std.math.maxInt(u64);
            cand_w = lo;
            while (cand_w <= hi) : (cand_w += 1) {
                if (cand_w == chosen_w) continue;
                const lr = ls.widths[@as(usize, cand_w - min_width)].last_sampled_round;
                if (stale_w == 0 or lr < oldest_round or (lr == oldest_round and cand_w == prior)) {
                    oldest_round = lr;
                    stale_w = cand_w;
                }
            }
            if (stale_w != 0) {
                const chosen_idx = @as(usize, chosen_w - min_width);
                ls.reprobe = .{
                    .active = true,
                    .target_w = stale_w,
                    .samples = 0,
                    .incumbent_rate = self.conservativeRateFromState(ls, chosen_idx, chosen_w),
                    .last_rejected_w = 0,
                    .ms_buf = @splat(0.0),
                    .acc_buf = @splat(0.0),
                };
                return stale_w;
            }
        }

        return chosen_w;
    }
};

// ── Splash-Tree Fan-Out Budget Allocator ─────────────────────────────────────

pub const SplashTreeBudgetConfig = struct {
    /// Total node budget including root (`1..MAX_TREE_NODES`).
    node_budget: u16 = 16,
    /// Maximum depth from root (`1..MAX_TRACKED_DEPTH`).
    max_depth: u16 = 6,
    /// Maximum fan-out children under any single node (`1..16`).
    max_branch_per_node: u16 = 4,
    /// Geometric decay factor for sibling rank `r >= 1` (`p(rank r) = p_top1 * rank_decay^r`).
    /// Models top-k probability decay when only per-depth top-1 acceptance probabilities are given.
    rank_decay: f32 = 0.42,
    /// Minimum marginal expected-token gain required to add a non-root node (`0.0` fills full budget).
    min_marginal_ev: f32 = 0.01,
};

pub const SplashTreeTopology = struct {
    node_count: u16 = 0,
    max_depth_used: u16 = 0,
    /// Expected committed tokens `1 + sum_{i=1}^{node_count-1} reach_prob[i]`.
    expected_tokens: f32 = 1.0,
    /// Number of nodes allocated at each depth `0..MAX_TRACKED_DEPTH-1` (depth 0 = 1 root).
    nodes_per_depth: [MAX_TRACKED_DEPTH]u16 = @splat(0),
    /// Signed parent index for each allocated node (`-1` for root node 0).
    parents: [MAX_TREE_NODES]i32 = @splat(-1),
    /// Depth of each allocated node (`0` for root).
    depths: [MAX_TREE_NODES]u16 = @splat(0),
    /// Candidate rank (`0 = top-1`, `1 = top-2`, ...) among parent's children.
    rank_in_parent: [MAX_TREE_NODES]u16 = @splat(0),
    /// Marginal reach probability `P(reach node)` = contribution to `E[committed_tokens]`.
    reach_prob: [MAX_TREE_NODES]f32 = @splat(0.0),
};

/// Allocate an optimal Splash-Tree fan-out topology using exact best-first marginal-EV growth.
///
/// Every added node maximizes marginal expected tokens `Delta E[tokens] = P(reach parent) * P(accept child | depth, rank)`.
/// Tie-breaking is 100% deterministic: higher reach_prob -> shallower depth -> lower parent -> lower rank.
pub fn allocateSplashTreeBudget(
    cfg: SplashTreeBudgetConfig,
    depth_top1_probs: []const f32,
) PlannerError!SplashTreeTopology {
    if (cfg.node_budget == 0 or cfg.node_budget > MAX_TREE_NODES) return PlannerError.InvalidBudget;
    if (cfg.max_depth == 0 or cfg.max_branch_per_node == 0) return PlannerError.InvalidConfig;
    const decay: f64 = if (std.math.isFinite(cfg.rank_decay))
        std.math.clamp(@as(f64, @floatCast(cfg.rank_decay)), 0.0, 0.99)
    else
        0.42;
    const min_ev: f64 = if (std.math.isFinite(cfg.min_marginal_ev) and cfg.min_marginal_ev >= 0.0)
        @floatCast(cfg.min_marginal_ev)
    else
        0.0;

    const FrontierItem = struct {
        reach: f64,
        parent: u16,
        depth: u16,
        rank: u16,
    };

    var out: SplashTreeTopology = .{};
    out.node_count = 1;
    out.max_depth_used = 0;
    out.nodes_per_depth[0] = 1;
    out.parents[0] = -1;
    out.depths[0] = 0;
    out.rank_in_parent[0] = 0;
    out.reach_prob[0] = 1.0;

    if (cfg.node_budget == 1) {
        out.expected_tokens = 1.0;
        return out;
    }

    var frontier: [MAX_TREE_NODES * 2]FrontierItem = undefined;
    var frontier_len: usize = 0;

    const pushChild = struct {
        fn run(
            f_buf: *[MAX_TREE_NODES * 2]FrontierItem,
            f_len: *usize,
            parent_idx: u16,
            parent_reach: f64,
            child_depth: u16,
            rank: u16,
            probs: []const f32,
            rank_decay: f64,
        ) void {
            if (f_len.* >= f_buf.len) return;
            const d_idx: usize = @as(usize, child_depth - 1);
            const base_p: f64 = if (probs.len == 0)
                0.65
            else if (d_idx < probs.len)
                std.math.clamp(@as(f64, @floatCast(if (std.math.isFinite(probs[d_idx])) probs[d_idx] else 0.0)), 0.0, 1.0)
            else
                std.math.clamp(@as(f64, @floatCast(if (std.math.isFinite(probs[probs.len - 1])) probs[probs.len - 1] else 0.0)), 0.0, 1.0);

            // Normalized remaining probability share for rank `r` so sibling probabilities sum <= 1.0.
            var rank_p: f64 = base_p;
            if (rank > 0) {
                var rem = @max(1.0 - base_p, 0.0);
                var r: u16 = 1;
                while (r < rank) : (r += 1) {
                    const take = rem * rank_decay;
                    rem -= take;
                }
                rank_p = rem * rank_decay;
            }
            const child_reach = parent_reach * rank_p;
            f_buf[f_len.*] = .{
                .reach = child_reach,
                .parent = parent_idx,
                .depth = child_depth,
                .rank = rank,
            };
            f_len.* += 1;
        }
    }.run;

    // Seed frontier with root's rank-0 child.
    pushChild(&frontier, &frontier_len, 0, 1.0, 1, 0, depth_top1_probs, decay);

    var ev_sum: f64 = 1.0;
    while (out.node_count < cfg.node_budget and frontier_len > 0) {
        // Pick best frontier item deterministically.
        var best_i: usize = 0;
        for (1..frontier_len) |i| {
            const a = frontier[i];
            const b = frontier[best_i];
            const better = (a.reach > b.reach) or
                (a.reach == b.reach and a.depth < b.depth) or
                (a.reach == b.reach and a.depth == b.depth and a.parent < b.parent) or
                (a.reach == b.reach and a.depth == b.depth and a.parent == b.parent and a.rank < b.rank);
            if (better) best_i = i;
        }

        const chosen = frontier[best_i];
        frontier_len -= 1;
        frontier[best_i] = frontier[frontier_len];

        if (chosen.reach < min_ev) break;

        const new_idx: u16 = out.node_count;
        out.parents[new_idx] = @intCast(chosen.parent);
        out.depths[new_idx] = chosen.depth;
        out.rank_in_parent[new_idx] = chosen.rank;
        out.reach_prob[new_idx] = @floatCast(chosen.reach);
        out.node_count += 1;
        if (chosen.depth > out.max_depth_used) out.max_depth_used = chosen.depth;
        if (chosen.depth < MAX_TRACKED_DEPTH) {
            out.nodes_per_depth[chosen.depth] += 1;
        }
        ev_sum += chosen.reach;

        // 1. Expand next sibling rank under the same parent if within `max_branch_per_node`.
        if (chosen.rank + 1 < cfg.max_branch_per_node) {
            const p_reach: f64 = @floatCast(out.reach_prob[chosen.parent]);
            pushChild(&frontier, &frontier_len, chosen.parent, p_reach, chosen.depth, chosen.rank + 1, depth_top1_probs, decay);
        }
        // 2. Expand rank-0 child under the newly added node if within `max_depth`.
        if (chosen.depth < cfg.max_depth) {
            pushChild(&frontier, &frontier_len, new_idx, chosen.reach, chosen.depth + 1, 0, depth_top1_probs, decay);
        }
    }

    out.expected_tokens = @floatCast(ev_sum);
    return out;
}

// ── Unified `SpecPlanner` Facade (Zig + C ABI) ───────────────────────────────

pub const SpecPlannerConfig = struct {
    ema_alpha: f32 = default_ema_alpha,
    fallback_base_ms: f32 = default_fallback_base_ms,
    fallback_step_ms: f32 = default_fallback_step_ms,
    hysteresis: f32 = default_hysteresis_margin,
    knee: ComputeKneeConfig = .{},
};

pub const SpecPlanner = struct {
    tracker: AcceptanceTracker,
    budget: VerifyBudget,
    costs: StepCosts,
    group_planner: SplashGroupPlanner,
    width_plan: AdaptiveWidthPlan,

    pub fn init(cfg: SpecPlannerConfig) SpecPlanner {
        var gp = SplashGroupPlanner.init();
        gp.knee = cfg.knee;
        gp.hysteresis = cfg.hysteresis;
        return .{
            .tracker = AcceptanceTracker.init(cfg.ema_alpha),
            .budget = VerifyBudget.init(),
            .costs = StepCosts.init(),
            .group_planner = gp,
            .width_plan = .{
                .fallback_base_ms = cfg.fallback_base_ms,
                .fallback_step_ms = cfg.fallback_step_ms,
                .hysteresis = cfg.hysteresis,
                .knee = cfg.knee,
            },
        };
    }

    pub fn reset(self: *SpecPlanner) void {
        self.tracker.reset();
        self.budget.resetAll();
        self.costs.reset();
        self.group_planner.reset();
    }

    pub fn recordRound(
        self: *SpecPlanner,
        active_lanes: u16,
        width: u8,
        round_ms: f32,
        accepted_tokens_sum: u32,
        compiled_or_repacked: bool,
    ) void {
        _ = self.costs.observe(active_lanes, width, round_ms, compiled_or_repacked);
        if (active_lanes > 1) {
            self.group_planner.recordRound(active_lanes, width, round_ms, accepted_tokens_sum, compiled_or_repacked);
        }
        if (!compiled_or_repacked and active_lanes > 0 and width > 1) {
            const mean_emitted: f32 = @as(f32, @floatFromInt(accepted_tokens_sum)) / @as(f32, @floatFromInt(active_lanes));
            if (std.math.isFinite(mean_emitted)) {
                const clamped_drafts = std.math.clamp(mean_emitted - 1.0, 0.0, @as(f32, @floatFromInt(width - 1)));
                const mean_drafts_acc: usize = @intFromFloat(@round(clamped_drafts));
                self.tracker.observeRound(Handle.invalid, @as(usize, width - 1), mean_drafts_acc);
            }
        }
    }

    pub fn recordDraftOutcome(
        self: *SpecPlanner,
        slot_handle: Handle,
        raw_probs: []const f32,
        accepted_drafts: usize,
        is_sampled: bool,
    ) usize {
        self.tracker.observeRound(slot_handle, raw_probs.len, accepted_drafts);
        return self.budget.recordOutcome(raw_probs, accepted_drafts, is_sampled);
    }

    pub fn recordTreeOutcome(
        self: *SpecPlanner,
        tree: *const tree_mod.TreeDraft,
        target_tokens: []const i32,
        is_sampled: bool,
    ) usize {
        return self.budget.recordTree(tree, target_tokens, is_sampled);
    }

    /// Choose optimal width for `active_lanes` (`B=1` or pooled `B=2..64`).
    pub fn chooseWidth(
        self: *SpecPlanner,
        active_lanes: u16,
        current_w: u8,
        min_w: u8,
        max_w: u8,
        is_sampled: bool,
    ) AdaptiveWidthResult {
        const lanes = @max(active_lanes, 1);
        var depth_probs: [MAX_TRACKED_DEPTH]f32 = undefined;
        for (0..MAX_TRACKED_DEPTH) |d| {
            depth_probs[d] = self.tracker.depthAcceptRate(d);
        }

        if (lanes > 1) {
            const chosen_gp = self.group_planner.chooseWidthInRange(lanes, current_w, min_w, max_w);
            const knee_cap = @min(
                self.width_plan.knee.effectiveMaxWidth(lanes, max_w),
                MAX_GROUP_WIDTH,
            );
            const pred_ms = self.costs.predictMs(lanes, chosen_gp, self.width_plan.fallback_base_ms, self.width_plan.fallback_step_ms);
            const ev = self.budget.expectedCommittedTokens(&depth_probs, chosen_gp, is_sampled);
            const score = if (pred_ms > 0.0) ev / pred_ms else 0.0;
            const cur_ms = self.costs.predictMs(lanes, @max(current_w, 1), self.width_plan.fallback_base_ms, self.width_plan.fallback_step_ms);
            const cur_ev = self.budget.expectedCommittedTokens(&depth_probs, @max(current_w, 1), is_sampled);
            const cur_score = if (cur_ms > 0.0) cur_ev / cur_ms else 0.0;
            return .{
                .chosen_w = chosen_gp,
                .best_w = chosen_gp,
                .best_score = score,
                .current_score = cur_score,
                .expected_tokens = ev,
                .predicted_ms = pred_ms,
                .knee_clamped = knee_cap < max_w,
                .used_cold_fallback = !self.costs.hasAnyTrustedForLanes(lanes),
                .switched = (chosen_gp != current_w),
            };
        }

        return self.width_plan.select(
            lanes,
            min_w,
            max_w,
            current_w,
            &depth_probs,
            is_sampled,
            &self.budget,
            &self.costs,
        );
    }

    pub fn allocateSplashTree(
        self: *const SpecPlanner,
        cfg: SplashTreeBudgetConfig,
        override_depth_probs: ?[]const f32,
        is_sampled: bool,
    ) PlannerError!SplashTreeTopology {
        var probs_buf: [MAX_TRACKED_DEPTH]f32 = undefined;
        if (override_depth_probs) |ov| {
            const n = @min(ov.len, MAX_TRACKED_DEPTH);
            for (0..n) |d| {
                probs_buf[d] = self.budget.calibratedProb(d, ov[d], is_sampled);
            }
            return allocateSplashTreeBudget(cfg, probs_buf[0..n]);
        }
        for (0..MAX_TRACKED_DEPTH) |d| {
            probs_buf[d] = self.budget.calibratedProb(d, self.tracker.depthAcceptRate(d), is_sampled);
        }
        return allocateSplashTreeBudget(cfg, &probs_buf);
    }
};

// ── 9. Grouped Execution `.prime` Barrier, Probing & Recovery (`B = 1..64`) ──

pub const MAX_GROUP_ROWS: usize = 64;
pub const GROUP_MAX_DEPTH: u8 = 16;
pub const GROUP_PROBES_NARROW: u8 = 12;
pub const GROUP_PROBES_DONE: u8 = 16;
pub const GROUP_PROBE_MIN_REMAINING: u32 = 32;
pub const GROUP_RECOVERY_GAP: u32 = 48;

pub const GroupAction = enum(u8) {
    plain = 0,
    prime = 1,
    speculate = 2,
};

/// Map a slot's planned draft width (`0` = plain) and hidden-state staleness to an execution action.
/// Any selected speculative row (`width > 0`) whose conditioning/hidden state is stale MUST `.prime` first.
pub fn groupAction(width: u8, hidden_stale: bool) GroupAction {
    return if (width == 0) .plain else if (hidden_stale) .prime else .speculate;
}

pub const GroupEntry = enum(u8) {
    wait_predraft = 0,
    drain = 1,
    choose = 2,
};

/// Decide whether a grouped scheduler step waits on an in-flight predraft, drains a returning plain
/// pipeline so new speculative rows can regroup, or enters width selection directly.
pub fn groupEntry(pending_pipeline: bool, pending_draft: bool) GroupEntry {
    return if (pending_draft) .wait_predraft else if (pending_pipeline) .drain else .choose;
}

/// Calibration probe width schedule for a grouped request (`1 -> 2 -> 4`, stopping near token budget).
pub fn groupProbeWidth(rounds: u8, remaining: u32, cap: u8) ?u8 {
    if (remaining < GROUP_PROBE_MIN_REMAINING or rounds >= GROUP_PROBES_DONE) return null;
    const width: u8 = if (rounds < 4) 1 else if (rounds < GROUP_PROBES_NARROW) 2 else 4;
    return if (width <= cap) width else null;
}

/// Returns `true` while narrow calibration rounds remain, or if the latest group decision picked all plain (`0`).
pub fn shouldProbeGroup(widths: []const u8, rounds: u8) bool {
    if (rounds < GROUP_PROBES_NARROW) return true;
    for (widths) |w| {
        if (w > 0) return false;
    }
    return true;
}

/// Bounded recovery bursts after a grouped request falls back to plain output:
/// retries narrow depth `min(2, cap)` in 4-round bursts separated by exponential token gaps
/// (`48 -> 384`, hard-capped at `8` total recovery rounds).
pub const GroupRecovery = struct {
    last_spec_tokens: u32 = 0,
    rounds: u8 = 0,
    burst: u8 = 0,

    pub fn width(self: GroupRecovery, completed: u32, remaining: u32, cap: u8, probes: u8) ?u8 {
        if (probes < GROUP_PROBES_NARROW or remaining < 96 or cap == 0 or self.rounds >= 8) return null;
        const shift: u5 = @intCast(3 * (self.rounds / 4));
        const gap: u32 = GROUP_RECOVERY_GAP << shift;
        if (self.burst == 0 and completed -| self.last_spec_tokens < gap) return null;
        return @min(2, cap);
    }

    pub fn observe(self: *GroupRecovery, completed: u32, recovering: bool) void {
        self.last_spec_tokens = completed;
        if (recovering) self.rounds +|= 1;
        self.burst = if (recovering) (self.burst + 1) % 4 else 0;
    }
};

/// Split of a grouped tick into a plain batch and a speculative verify group, enforcing the
/// `.prime` barrier: if ANY selected row (`width > 0`) has stale hidden state, ALL rows execute
/// in one plain tick and every `width > 0` row captures fresh hidden state (`capture[row] == true`)
/// before speculation resumes.
pub const GroupExecution = struct {
    n: usize = 0,
    prime: bool = false,
    plain: [MAX_GROUP_ROWS]usize = @splat(0),
    speculative: [MAX_GROUP_ROWS]usize = @splat(0),
    plain_n: usize = 0,
    speculative_n: usize = 0,
    capture: [MAX_GROUP_ROWS]bool = @splat(false),

    pub fn plainRows(self: *const GroupExecution) []const usize {
        return self.plain[0..self.plain_n];
    }

    pub fn speculativeRows(self: *const GroupExecution) []const usize {
        return self.speculative[0..self.speculative_n];
    }
};

/// Partition `widths[0..n]` (`0` = plain, `1..GROUP_MAX_DEPTH` = speculative drafts) and
/// `stale[0..n]` into a single `GroupExecution` plan. Returns an empty plan (`n == 0`) on
/// invalid inputs (`widths.len == 0`, `widths.len > MAX_GROUP_ROWS`, length mismatch, or
/// any `width > GROUP_MAX_DEPTH`).
pub fn planGroupExecution(widths: []const u8, stale: []const bool) GroupExecution {
    if (widths.len == 0 or widths.len > MAX_GROUP_ROWS or stale.len != widths.len) return .{};
    var result: GroupExecution = .{ .n = widths.len };
    for (widths, stale) |w, hidden_stale| {
        if (w > GROUP_MAX_DEPTH) return .{};
        if (groupAction(w, hidden_stale) == .prime) result.prime = true;
    }
    for (widths, 0..) |w, row| {
        if (result.prime or w == 0) {
            result.plain[result.plain_n] = row;
            result.plain_n += 1;
            result.capture[row] = result.prime and w > 0;
        } else {
            result.speculative[result.speculative_n] = row;
            result.speculative_n += 1;
        }
    }
    return result;
}
