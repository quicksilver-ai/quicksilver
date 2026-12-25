//! Exact Deterministic Speculative Verification.
//!
//! Provides:
//! - Counter-based `Philox4x32` (Philox-4x32-10, Salmon et al. 2011) PRNG deterministically
//!   seeded per `(request_id, round_id)` for 100% bit-exact replay across hosts/languages.
//! - Deterministic target-match verification (`verifyGreedy`, `verifyGreedyWithOptions`) where
//!   each node's target token is either the greedy argmax or one independent sample from
//!   `p_target(. | node)`, for linear chains (DFlash2 / MTP / PLD) and branching trees
//!   (Splash-Tree / EAGLE / Medusa).
//! - Exact distribution-preserving stochastic rejection sampling (Leviathan et al. 2023 /
//!   SpecInfer Algorithm 1, Miao et al. 2024) over full-vocabulary rows with explicit
//!   `ProposalKind` (`.point_mass` vs `.q_rows`) and fail-closed proposal row validation.
//! - One shared EOS termination rule across greedy and stochastic verification.
//! - Batched verification (`B = 1..64`) over ragged or padded packed groups, deriving each
//!   stochastic slot's seed strictly from `(slot_handle, round)` (no zero default).

const std = @import("std");
const lifecycle = @import("qslifecycle");
const tree_mod = @import("tree.zig");

pub const Handle = lifecycle.Handle;

pub const MAX_TREE_NODES = tree_mod.MAX_TREE_NODES;
pub const MAX_BATCH_SLOTS: usize = 64;
pub const RESIDUAL_FLOOR: f64 = 1e-12;
pub const PROPOSAL_NORM_TOL: f64 = 1e-3;
const STACK_VOCAB_LIMIT: usize = 4096;

pub const VerifyError = error{
    EmptyTree,
    InvalidShape,
    EmptyVocab,
    BatchTooLarge,
    ScratchTooSmall,
    TokenOutOfVocab,
    InvalidProposal,
    InvalidSeed,
    ConflictingAcceptanceModes,
    InvalidAcceptanceValue,
};

/// Typical acceptance parameters: keep draft `x` iff `p(x) > min(eps, delta * exp(-H(p)))`.
/// Default `eps = 1.0` leaves the entropy floor uncapped; `eps < 1.0` matches Medusa's cap.
pub const TypicalAcceptance = struct {
    delta: f32,
    eps: f32 = 1.0,
};

/// Acceptance rule for stochastic speculative verification.
/// `.exact` (exact Leviathan/SpecInfer rejection sampling) is ALWAYS the default;
/// `.typical` and `.tokenv3` are strictly opt-in.
pub const AcceptanceMode = union(enum) {
    exact,
    typical: TypicalAcceptance,
    tokenv3: f32,
};

pub const AcceptanceParam = struct {
    value: f32 = 0.0,
    eps: f32 = 1.0,
};

pub const DEFAULT_TYPICAL_DELTA: f32 = 0.2;
pub const DEFAULT_TOKENV3_ALPHA: f32 = 0.95;

pub fn acceptanceParam(mode: AcceptanceMode) AcceptanceParam {
    return switch (mode) {
        .exact => .{},
        .typical => |t| .{ .value = t.delta, .eps = t.eps },
        .tokenv3 => |alpha| .{ .value = alpha },
    };
}

pub fn parseAcceptanceMode(typical_raw: ?[]const u8, tokenv3_raw: ?[]const u8) VerifyError!AcceptanceMode {
    if (typical_raw != null and tokenv3_raw != null) return VerifyError.ConflictingAcceptanceModes;
    if (typical_raw) |raw| {
        const delta = std.fmt.parseFloat(f32, raw) catch return VerifyError.InvalidAcceptanceValue;
        if (!std.math.isFinite(delta) or delta <= 0.0) return VerifyError.InvalidAcceptanceValue;
        return .{ .typical = .{ .delta = delta } };
    }
    if (tokenv3_raw) |raw| {
        const alpha = std.fmt.parseFloat(f32, raw) catch return VerifyError.InvalidAcceptanceValue;
        if (!std.math.isFinite(alpha) or alpha < 0.0 or alpha > 1.0) return VerifyError.InvalidAcceptanceValue;
        return .{ .tokenv3 = alpha };
    }
    return .exact;
}

pub fn acceptanceModeFromName(s: []const u8) ?AcceptanceMode {
    if (std.mem.eql(u8, s, "exact")) return .exact;
    if (std.mem.eql(u8, s, "typical")) return .{ .typical = .{ .delta = DEFAULT_TYPICAL_DELTA } };
    if (std.mem.eql(u8, s, "tokenv3")) return .{ .tokenv3 = DEFAULT_TOKENV3_ALPHA };
    return null;
}

pub fn acceptanceModeName(mode: AcceptanceMode) []const u8 {
    return switch (mode) {
        .exact => "exact",
        .typical => "typical",
        .tokenv3 => "tokenv3",
    };
}

/// Effective acceptance rule for a draft round: copied context drafts ALWAYS stay `.exact`
/// so context echoes cannot self-reinforce under relaxed acceptance rules.
pub fn draftRule(mode: AcceptanceMode, is_copy: bool) AcceptanceMode {
    return if (is_copy) .exact else mode;
}

/// CPU oracle for typical-acceptance floor: `min(eps, delta * exp(-H(p)))`.
pub fn typicalThreshold(p: []const f64, delta: f64, eps: f64) f64 {
    var entropy: f64 = 0.0;
    for (p) |mass| {
        if (mass > 0.0) entropy -= mass * @log(mass);
    }
    return @min(eps, delta * @exp(-entropy));
}

pub fn typicalAccept(p_draft: f32, threshold: f32) bool {
    if (!std.math.isFinite(p_draft) or !std.math.isFinite(threshold)) return false;
    return if (threshold >= 1.0) p_draft >= 1.0 else p_draft > threshold;
}

pub fn tokenV3Deferred(p_draft: f64, peak_p: f64, alpha: f64) bool {
    return p_draft < peak_p * (1.0 - alpha);
}

/// Equation 11 effective target distribution `pi` for TokenV3 verification.
pub fn tokenV3Target(p: []const f64, q: []const f64, alpha: f64, pi: []f64) VerifyError!void {
    if (p.len == 0 or q.len != p.len or pi.len != p.len) return VerifyError.InvalidShape;
    if (!std.math.isFinite(alpha) or alpha < 0.0 or alpha > 1.0) return VerifyError.InvalidAcceptanceValue;
    var peak: f64 = 0.0;
    for (p) |mass| peak = @max(peak, mass);
    var eta: f64 = 0.0;
    for (p, q) |p_mass, q_mass| {
        if (tokenV3Deferred(p_mass, peak, alpha)) eta += q_mass;
    }
    for (p, q, pi) |p_mass, q_mass, *target_mass| {
        target_mass.* = (if (tokenV3Deferred(p_mass, peak, alpha)) @as(f64, 0.0) else q_mass) + p_mass * eta;
    }
}

pub fn specAcceptProb(p_draft: f32, q_draft: f32) f32 {
    if (!std.math.isFinite(p_draft) or p_draft <= 0.0) return 0.0;
    if (!std.math.isFinite(q_draft)) return 0.0;
    return @min(1.0, p_draft / @max(q_draft, 1e-12));
}

/// Explicit proposal contract for `verifyStochasticFullVocab` / `qd_verify_stochastic_vocab`:
/// - `.point_mass`: deterministic / one-hot candidate tokens without replacement (`draft_probs` MUST be null).
/// - `.q_rows`: each child `ci >= 1` was sampled from its proposal row `draft_probs[ci]`
///   (`draft_probs` MUST be non-null; every row is validated finite, non-negative, normalized
///   within `PROPOSAL_NORM_TOL`, and strictly positive at the drafted token).
pub const ProposalKind = enum(u32) {
    point_mass = 0,
    q_rows = 1,

    pub fn fromRaw(raw: u32) ?ProposalKind {
        return switch (raw) {
            0 => .point_mass,
            1 => .q_rows,
            else => null,
        };
    }
};

/// Deterministic per-request, per-round PRNG seed.
pub const VerifySeed = struct {
    request_id: u64 = 0,
    round_id: u64 = 0,
    stream_id: u32 = 0,

    /// Derive a non-zero batch verification seed strictly from `(slot_handle, round)`.
    /// Fails closed with `VerifyError.InvalidSeed` if `slot_handle` is invalid or `round == 0`.
    pub fn fromSlotRound(slot_handle: Handle, round: u32, stream_id: u32) VerifyError!VerifySeed {
        if (!slot_handle.isValid() or round == 0) return VerifyError.InvalidSeed;
        return .{
            .request_id = slot_handle.toU64(),
            .round_id = round,
            .stream_id = stream_id,
        };
    }
};

/// Exact Salmon et al. (2011) Philox-4x32-10 counter-based PRNG.
/// Deterministic, bijection-based, zero mutable global state, identical across CPUs/GPUs.
pub const Philox4x32 = struct {
    const PHILOX_M0: u32 = 0xD2511F53;
    const PHILOX_M1: u32 = 0xCD9E8D57;
    const PHILOX_W0: u32 = 0x9E3779B9;
    const PHILOX_W1: u32 = 0xBB67AE85;

    key: [2]u32,
    base_ctr: [2]u32,
    stream_id: u32 = 0,

    pub fn init(seed: VerifySeed) Philox4x32 {
        return .{
            .key = .{
                @truncate(seed.request_id),
                @truncate(seed.request_id >> 32),
            },
            .base_ctr = .{
                @truncate(seed.round_id),
                @truncate(seed.round_id >> 32),
            },
            .stream_id = seed.stream_id,
        };
    }

    inline fn mulHiLo(a: u32, b: u32) struct { hi: u32, lo: u32 } {
        const prod: u64 = @as(u64, a) * @as(u64, b);
        return .{
            .hi = @truncate(prod >> 32),
            .lo = @truncate(prod),
        };
    }

    /// Generate 4 independent pseudorandom `u32` words for `(sub_counter, lane_or_stream)`.
    pub fn block(self: Philox4x32, sub_counter: u32) [4]u32 {
        var ctr = [4]u32{
            self.base_ctr[0],
            self.base_ctr[1],
            sub_counter,
            self.stream_id,
        };
        var k = self.key;

        var round: usize = 0;
        while (round < 10) : (round += 1) {
            const p0 = mulHiLo(PHILOX_M0, ctr[0]);
            const p1 = mulHiLo(PHILOX_M1, ctr[2]);
            ctr = .{
                p1.hi ^ ctr[1] ^ k[0],
                p1.lo,
                p0.hi ^ ctr[3] ^ k[1],
                p0.lo,
            };
            k[0] +%= PHILOX_W0;
            k[1] +%= PHILOX_W1;
        }
        return ctr;
    }

    /// Return a deterministic `u32` word at linear index `draw_index`.
    pub fn nextU32(self: Philox4x32, draw_index: u32) u32 {
        const blk = self.block(draw_index >> 2);
        return blk[draw_index & 3];
    }

    /// Return a deterministic uniform `f32` in `[0.0, 1.0)` (24-bit mantissa precision, strictly `< 1.0`).
    pub fn uniformF32(self: Philox4x32, draw_index: u32) f32 {
        const word = self.nextU32(draw_index);
        const top24: u32 = word >> 8;
        return @as(f32, @floatFromInt(top24)) * (1.0 / 16777216.0);
    }

    /// Return a deterministic uniform `f32` in `(0.0, 1.0)` (open interval, safe for `log`).
    pub fn uniformF32Open(self: Philox4x32, draw_index: u32) f32 {
        const word = self.nextU32(draw_index);
        const top24: u32 = word >> 8;
        return (@as(f32, @floatFromInt(top24)) + 0.5) * (1.0 / 16777216.0);
    }

    /// Return deterministic Gumbel(0, 1) noise `-log(-log(u))`.
    pub fn gumbelF32(self: Philox4x32, draw_index: u32) f32 {
        const u = self.uniformF32Open(draw_index);
        return -@log(-@log(u));
    }
};

/// Options controlling EOS handling and remaining output token budget.
pub const VerifyOptions = struct {
    eos_tokens: []const i32 = &.{},
    /// Optional cap on total tokens emitted this round (`accepted_drafts + bonus`).
    /// When set, prevents speculative commits from exceeding `max_tokens`.
    max_emit_tokens: ?usize = null,
};

/// Number of accepted draft tokens allowed alongside the guaranteed anchor/bonus token
/// without crossing `max_tokens`.
pub fn capAcceptedForTokenBudget(accepted: u32, completion: u32, max_tokens: u32) u32 {
    const remaining = max_tokens -| completion;
    if (remaining <= 1) return 0;
    return @min(accepted, remaining - 1);
}

pub const VerifyResult = struct {
    /// Accepted node indices along the winning path, starting with root `0`.
    accepted_nodes: [MAX_TREE_NODES]u16 = @splat(0),
    accepted_nodes_len: usize = 0,
    /// Emitted tokens for this round (accepted draft tokens + guaranteed bonus/correction token).
    emitted_tokens: [MAX_TREE_NODES]i32 = @splat(0),
    emitted_len: usize = 0,
    /// Deepest accepted node index in the tree.
    terminal_node: u16 = 0,
    /// Guaranteed bonus/correction token from the target model at `terminal_node`.
    bonus_token: i32 = 0,
    /// True if accepted node indices are non-contiguous (`accepted_nodes[j] != j`), requiring KV compaction.
    kv_compact_needed: bool = false,
    /// True if verification stopped on an EOS token.
    stopped_on_eos: bool = false,

    pub fn acceptedNodes(self: *const VerifyResult) []const u16 {
        return self.accepted_nodes[0..self.accepted_nodes_len];
    }

    pub fn emittedTokens(self: *const VerifyResult) []const i32 {
        return self.emitted_tokens[0..self.emitted_len];
    }

    /// Number of draft tokens accepted (excluding the guaranteed bonus/correction token).
    pub fn draftAcceptedCount(self: *const VerifyResult) usize {
        if (self.accepted_nodes_len == 0) return 0;
        return self.accepted_nodes_len - 1;
    }

    /// Number of KV rows to keep (`1 + draftAcceptedCount()`).
    pub fn kvCommitLen(self: *const VerifyResult) usize {
        return self.accepted_nodes_len;
    }
};

fn isEos(tok: i32, eos_tokens: []const i32) bool {
    for (eos_tokens) |e| {
        if (tok == e) return true;
    }
    return false;
}

/// Single EOS and terminal-emission rule shared by greedy and stochastic verification:
/// emits `tok` as the terminal bonus/correction token, sets `stopped_on_eos` iff `tok` is EOS,
/// and never walks past EOS into a child node.
fn emitTerminalToken(res: *VerifyResult, tok: i32, eos_tokens: []const i32) void {
    res.bonus_token = tok;
    res.emitted_tokens[res.emitted_len] = tok;
    res.emitted_len += 1;
    if (isEos(tok, eos_tokens)) {
        res.stopped_on_eos = true;
    }
}

fn checkCompactNeeded(nodes: []const u16) bool {
    for (nodes, 0..) |idx, j| {
        if (idx != @as(u16, @intCast(j))) return true;
    }
    return false;
}

inline fn sanitizeNonNegF64(v: f32) f64 {
    if (!std.math.isFinite(v) or v <= 0.0) return 0.0;
    return @floatCast(v);
}

/// Normalize a probability slice in-place in deterministic ascending index order.
/// Returns `true` if positive mass existed, `false` if degenerate (falls back to uniform).
fn normalizeProbsInPlace(probs: []f32) bool {
    var sum: f64 = 0.0;
    for (probs) |p| {
        sum += sanitizeNonNegF64(p);
    }
    if (!std.math.isFinite(sum) or sum <= RESIDUAL_FLOOR) {
        const inv: f32 = if (probs.len > 0) @floatCast(1.0 / @as(f64, @floatFromInt(probs.len))) else 0.0;
        for (probs) |*p| p.* = inv;
        return false;
    }
    const inv_sum = 1.0 / sum;
    for (probs) |*p| {
        p.* = @floatCast(sanitizeNonNegF64(p.*) * inv_sum);
    }
    return true;
}

/// Deterministic categorical sampler given a probability vector `probs[0..V]` and `u in [0, 1)`.
/// Uses `f64` cumulative sum in strict ascending order `0..V-1` and guards edge rounding near `1.0`.
pub fn sampleCategorical(probs: []const f32, raw_u: f32) VerifyError!i32 {
    const v = probs.len;
    if (v == 0) return VerifyError.EmptyVocab;

    const u_clean: f64 = if (std.math.isFinite(raw_u))
        std.math.clamp(@as(f64, @floatCast(raw_u)), 0.0, 1.0 - 1e-7)
    else
        0.0;

    var total: f64 = 0.0;
    var last_pos: usize = 0;
    var found_pos = false;
    for (probs, 0..) |p, i| {
        const pf = sanitizeNonNegF64(p);
        if (pf > 0.0) {
            total += pf;
            last_pos = i;
            found_pos = true;
        }
    }

    if (!found_pos or !std.math.isFinite(total) or total <= 0.0) {
        // Degenerate zero/NaN probability vector: deterministically pick index within `[0, V)`.
        const idx: usize = @min(v - 1, @as(usize, @intFromFloat(u_clean * @as(f64, @floatFromInt(v)))));
        return @intCast(idx);
    }

    const threshold = u_clean * total;
    var cdf: f64 = 0.0;
    for (probs, 0..) |p, i| {
        const pf = sanitizeNonNegF64(p);
        if (pf <= 0.0) continue;
        cdf += pf;
        if (cdf > threshold) {
            return @intCast(i);
        }
    }
    return @intCast(last_pos);
}

/// Deterministic target-match verification of a `TreeDraft` (linear or multi-branch).
/// Each entry `target_argmax[i]` is either the target model's greedy argmax at node `i` OR
/// one independent target sample drawn from `p_target(. | node i)` (sample-and-compare rule).
pub fn verifyGreedy(tree: *const tree_mod.TreeDraft, target_argmax: []const i32) VerifyError!VerifyResult {
    return verifyGreedyWithOptions(tree, target_argmax, .{});
}

/// Deterministic target-match verification with EOS termination and output-token budget enforcement.
///
/// `target_argmax[i]` may be either the greedy argmax at node `i` or one independent target sample
/// drawn from `p_target(. | node i)`. Walks from root `0`:
/// - At `cur`, target predicts `want = target_argmax[cur]`.
/// - If `want` is EOS, emits `want` as the terminal bonus token and stops immediately (never walks past EOS).
/// - If `max_emit_tokens` allows another draft accept, advances to the lowest-index child `c`
///   with `parent == cur and token_id == want`.
/// - Otherwise appends `want` as the guaranteed bonus/correction token and finishes.
pub fn verifyGreedyWithOptions(
    tree: *const tree_mod.TreeDraft,
    target_argmax: []const i32,
    opts: VerifyOptions,
) VerifyError!VerifyResult {
    const n: usize = tree.len;
    if (n == 0) return VerifyError.EmptyTree;
    if (target_argmax.len < n) return VerifyError.InvalidShape;

    var res: VerifyResult = .{};
    res.accepted_nodes[0] = 0;
    res.accepted_nodes_len = 1;

    if (opts.max_emit_tokens) |cap| {
        if (cap == 0) return VerifyError.InvalidShape;
    }
    const max_draft_accepts: usize = if (opts.max_emit_tokens) |cap|
        cap - 1
    else
        MAX_TREE_NODES - 1;

    const linear = tree.isLinearChain();
    var cur: u16 = 0;
    while (true) {
        const want = target_argmax[cur];
        if (isEos(want, opts.eos_tokens) or res.emitted_len >= max_draft_accepts) {
            emitTerminalToken(&res, want, opts.eos_tokens);
            break;
        }

        var matched_child: ?u16 = null;
        if (linear) {
            const next_idx: usize = @as(usize, cur) + 1;
            if (next_idx < n and tree.nodes[next_idx].token_id == want) {
                matched_child = @intCast(next_idx);
            }
        } else {
            for (@as(usize, cur) + 1..n) |ci| {
                const node = tree.nodes[ci];
                if (node.parent == cur and node.token_id == want) {
                    matched_child = @intCast(ci);
                    break;
                }
            }
        }

        if (matched_child) |child| {
            res.emitted_tokens[res.emitted_len] = want;
            res.emitted_len += 1;
            res.accepted_nodes[res.accepted_nodes_len] = child;
            res.accepted_nodes_len += 1;
            cur = child;
        } else {
            emitTerminalToken(&res, want, opts.eos_tokens);
            break;
        }
    }

    res.terminal_node = cur;
    res.kv_compact_needed = checkCompactNeeded(res.acceptedNodes());
    return res;
}

fn validateProposalRow(q_row: []const f32, drafted_tok: usize) VerifyError!void {
    var sum: f64 = 0.0;
    for (q_row) |qv| {
        if (!std.math.isFinite(qv) or qv < 0.0) return VerifyError.InvalidProposal;
        sum += @as(f64, @floatCast(qv));
    }
    if (!std.math.isFinite(sum) or @abs(sum - 1.0) > PROPOSAL_NORM_TOL) {
        return VerifyError.InvalidProposal;
    }
    if (!(q_row[drafted_tok] > 0.0)) {
        return VerifyError.InvalidProposal;
    }
}

/// Exact distribution-preserving stochastic verification (Leviathan et al. 2023 + SpecInfer Algorithm 1)
/// over full vocabulary probability rows `[N, vocab_size]`.
///
/// - `target_probs`: row-major `[N, vocab_size]`, where row `node` is `p_target(. | node)`.
/// - `proposal_kind`:
///   - `.point_mass`: `draft_probs` MUST be `null` (passing q rows is refused with `InvalidProposal`).
///     Each candidate child `c` is verified as a deterministic/one-hot proposal at `c.token_id`
///     (`accept_prob = p_cur[tok]`, and on rejection `p_cur[tok] = 0` followed by exact renormalization).
///   - `.q_rows`: `draft_probs` MUST be non-null row-major `[N, vocab_size]`, where each child node
///     `ci >= 1` was sampled from its proposal row `draft_probs[ci]`. Every child's q row is validated
///     before verification (finite, non-negative, normalized within `PROPOSAL_NORM_TOL`, and
///     `q[drafted_token] > 0`); any violation is refused with `InvalidProposal`.
/// - `scratch_p_cur`: optional caller-provided buffer of length `>= vocab_size` (zero heap allocation).
///   When `null`, uses an internal stack buffer for `vocab_size <= 4096` and returns `ScratchTooSmall`
///   for larger vocabularies.
pub fn verifyStochasticFullVocab(
    tree: *const tree_mod.TreeDraft,
    vocab_size: usize,
    target_probs: []const f32,
    draft_probs: ?[]const f32,
    proposal_kind: ProposalKind,
    seed: VerifySeed,
    opts: VerifyOptions,
    scratch_p_cur: ?[]f32,
) VerifyError!VerifyResult {
    const n: usize = tree.len;
    if (n == 0) return VerifyError.EmptyTree;
    if (vocab_size == 0) return VerifyError.EmptyVocab;
    const expected_elems = std.math.mul(usize, n, vocab_size) catch return VerifyError.InvalidShape;
    if (target_probs.len < expected_elems) return VerifyError.InvalidShape;

    const validated_dp: ?[]const f32 = switch (proposal_kind) {
        .point_mass => blk: {
            if (draft_probs != null) return VerifyError.InvalidProposal;
            break :blk null;
        },
        .q_rows => blk: {
            const dp = draft_probs orelse return VerifyError.InvalidProposal;
            if (dp.len < expected_elems) return VerifyError.InvalidShape;
            for (1..n) |ci| {
                const tok_id = tree.nodes[ci].token_id;
                if (tok_id < 0 or @as(usize, @intCast(tok_id)) >= vocab_size) {
                    return VerifyError.TokenOutOfVocab;
                }
                const q_row = dp[ci * vocab_size .. (ci + 1) * vocab_size];
                try validateProposalRow(q_row, @intCast(tok_id));
            }
            break :blk dp;
        },
    };

    var stack_buf: [STACK_VOCAB_LIMIT]f32 = undefined;
    const p_cur: []f32 = if (scratch_p_cur) |sc| blk: {
        if (sc.len < vocab_size) return VerifyError.ScratchTooSmall;
        break :blk sc[0..vocab_size];
    } else blk: {
        if (vocab_size > STACK_VOCAB_LIMIT) return VerifyError.ScratchTooSmall;
        break :blk stack_buf[0..vocab_size];
    };

    var res: VerifyResult = .{};
    res.accepted_nodes[0] = 0;
    res.accepted_nodes_len = 1;

    if (opts.max_emit_tokens) |cap| {
        if (cap == 0) return VerifyError.InvalidShape;
    }
    const max_draft_accepts: usize = if (opts.max_emit_tokens) |cap|
        cap - 1
    else
        MAX_TREE_NODES - 1;

    const rng = Philox4x32.init(seed);
    var draw_idx: u32 = 0;
    var cur: u16 = 0;

    while (true) {
        // Initialize running residual target distribution `p_cur = norm(p_target[cur])`.
        const t_row = target_probs[@as(usize, cur) * vocab_size .. (@as(usize, cur) + 1) * vocab_size];
        for (0..vocab_size) |vi| {
            p_cur[vi] = @floatCast(sanitizeNonNegF64(t_row[vi]));
        }
        _ = normalizeProbsInPlace(p_cur);

        var accepted_child: ?u16 = null;
        if (res.emitted_len < max_draft_accepts) {
            for (@as(usize, cur) + 1..n) |ci| {
                const node = tree.nodes[ci];
                if (node.parent != cur) continue;
                if (node.token_id < 0 or @as(usize, @intCast(node.token_id)) >= vocab_size) {
                    return VerifyError.TokenOutOfVocab;
                }
                const tok_u: usize = @intCast(node.token_id);

                const p_tok = sanitizeNonNegF64(p_cur[tok_u]);
                const u_acc: f64 = @floatCast(rng.uniformF32(draw_idx));
                draw_idx +%= 1;

                if (validated_dp) |dp| {
                    const q_row = dp[ci * vocab_size .. (ci + 1) * vocab_size];
                    const q_tok: f64 = @floatCast(q_row[tok_u]);
                    const accept_prob: f64 = @min(1.0, p_tok / q_tok);

                    if (u_acc < accept_prob) {
                        accepted_child = @intCast(ci);
                        break;
                    }

                    // SpecInfer Algorithm 1 residual update: p_cur <- norm(max(0, p_cur - q_row)).
                    var res_sum: f64 = 0.0;
                    for (0..vocab_size) |vi| {
                        const pv = sanitizeNonNegF64(p_cur[vi]);
                        const qv: f64 = @floatCast(q_row[vi]);
                        res_sum += if (pv > qv) pv - qv else 0.0;
                    }
                    if (std.math.isFinite(res_sum) and res_sum > RESIDUAL_FLOOR) {
                        const inv = 1.0 / res_sum;
                        for (0..vocab_size) |vi| {
                            const pv = sanitizeNonNegF64(p_cur[vi]);
                            const qv: f64 = @floatCast(q_row[vi]);
                            const d = if (pv > qv) pv - qv else 0.0;
                            p_cur[vi] = @floatCast(d * inv);
                        }
                    }
                } else {
                    // Deterministic / one-hot proposal at `tok_u`: accept with prob `p_cur[tok_u]`.
                    if (u_acc < p_tok) {
                        accepted_child = @intCast(ci);
                        break;
                    }
                    // On reject, remove `tok_u` mass and renormalize remaining distribution.
                    const rem = 1.0 - p_tok;
                    if (rem > RESIDUAL_FLOOR) {
                        p_cur[tok_u] = 0.0;
                        const inv = 1.0 / rem;
                        for (p_cur) |*pv| {
                            pv.* = @floatCast(sanitizeNonNegF64(pv.*) * inv);
                        }
                    }
                }
            }
        }

        if (accepted_child) |child| {
            const tok = tree.nodes[child].token_id;
            if (isEos(tok, opts.eos_tokens)) {
                emitTerminalToken(&res, tok, opts.eos_tokens);
                break;
            }
            res.emitted_tokens[res.emitted_len] = tok;
            res.emitted_len += 1;
            res.accepted_nodes[res.accepted_nodes_len] = child;
            res.accepted_nodes_len += 1;
            cur = child;
        } else {
            // Sample guaranteed bonus/correction token from exact residual `p_cur`.
            const u_res = rng.uniformF32(draw_idx);
            draw_idx +%= 1;
            const bonus = try sampleCategorical(p_cur, u_res);
            emitTerminalToken(&res, bonus, opts.eos_tokens);
            break;
        }
    }

    res.terminal_node = cur;
    res.kv_compact_needed = checkCompactNeeded(res.acceptedNodes());
    return res;
}

// ── Batched Verification (`B = 1..64`, Ragged or Padded Groups) ──────────────

pub const BatchVerifySlot = struct {
    slot_handle: Handle = Handle.invalid,
    round: u32 = 0,
    tree: *const tree_mod.TreeDraft,
    /// Starting row offset of this slot's nodes inside the packed batch target buffer
    /// (supports both ragged `sum(len_i)` and uniform padded `slot * W_pad` layouts).
    row_offset: usize = 0,
    max_emit_tokens: ?usize = null,
    /// Optional Philox substream discriminator combined with `(slot_handle, round)`.
    stream_id: u32 = 0,
};

pub const BatchVerifyResult = struct {
    results: [MAX_BATCH_SLOTS]VerifyResult = @splat(.{}),
    slot_handles: [MAX_BATCH_SLOTS]Handle = @splat(Handle.invalid),
    slot_rounds: [MAX_BATCH_SLOTS]u32 = @splat(0),
    count: usize = 0,
    total_accepted_drafts: usize = 0,
    total_emitted_tokens: usize = 0,

    pub fn slice(self: *const BatchVerifyResult) []const VerifyResult {
        return self.results[0..self.count];
    }
};

/// Batched target-match verification over `B = 1..64` ragged or padded slots.
pub fn verifyBatchGreedy(
    slots: []const BatchVerifySlot,
    packed_target_argmax: []const i32,
    eos_tokens: []const i32,
) VerifyError!BatchVerifyResult {
    if (slots.len > MAX_BATCH_SLOTS) return VerifyError.BatchTooLarge;

    var out: BatchVerifyResult = .{};
    out.count = slots.len;

    for (slots, 0..) |slot, i| {
        const n: usize = slot.tree.len;
        if (n == 0) return VerifyError.EmptyTree;
        const end = std.math.add(usize, slot.row_offset, n) catch return VerifyError.InvalidShape;
        if (end > packed_target_argmax.len) return VerifyError.InvalidShape;

        const vr = try verifyGreedyWithOptions(
            slot.tree,
            packed_target_argmax[slot.row_offset..end],
            .{ .eos_tokens = eos_tokens, .max_emit_tokens = slot.max_emit_tokens },
        );
        out.results[i] = vr;
        out.slot_handles[i] = slot.slot_handle;
        out.slot_rounds[i] = slot.round;
        out.total_accepted_drafts += vr.draftAcceptedCount();
        out.total_emitted_tokens += vr.emitted_len;
    }
    return out;
}

/// Batched full-vocabulary SpecInfer stochastic verification over `B = 1..64` ragged or padded slots.
/// Each slot's Philox seed is derived strictly from `(slot.slot_handle, slot.round)` (no zero default).
pub fn verifyBatchStochasticFullVocab(
    slots: []const BatchVerifySlot,
    vocab_size: usize,
    packed_target_probs: []const f32,
    packed_draft_probs: ?[]const f32,
    proposal_kind: ProposalKind,
    eos_tokens: []const i32,
    scratch_p_cur: ?[]f32,
) VerifyError!BatchVerifyResult {
    if (slots.len > MAX_BATCH_SLOTS) return VerifyError.BatchTooLarge;
    if (vocab_size == 0) return VerifyError.EmptyVocab;
    switch (proposal_kind) {
        .point_mass => if (packed_draft_probs != null) return VerifyError.InvalidProposal,
        .q_rows => if (packed_draft_probs == null) return VerifyError.InvalidProposal,
    }

    var out: BatchVerifyResult = .{};
    out.count = slots.len;

    for (slots, 0..) |slot, i| {
        const seed = try VerifySeed.fromSlotRound(slot.slot_handle, slot.round, slot.stream_id);
        const n: usize = slot.tree.len;
        if (n == 0) return VerifyError.EmptyTree;
        const row_end = std.math.add(usize, slot.row_offset, n) catch return VerifyError.InvalidShape;
        const elem_start = std.math.mul(usize, slot.row_offset, vocab_size) catch return VerifyError.InvalidShape;
        const elem_end = std.math.mul(usize, row_end, vocab_size) catch return VerifyError.InvalidShape;
        if (elem_end > packed_target_probs.len) return VerifyError.InvalidShape;
        const dp_slice: ?[]const f32 = if (packed_draft_probs) |dp| blk: {
            if (elem_end > dp.len) return VerifyError.InvalidShape;
            break :blk dp[elem_start..elem_end];
        } else null;

        const vr = try verifyStochasticFullVocab(
            slot.tree,
            vocab_size,
            packed_target_probs[elem_start..elem_end],
            dp_slice,
            proposal_kind,
            seed,
            .{ .eos_tokens = eos_tokens, .max_emit_tokens = slot.max_emit_tokens },
            scratch_p_cur,
        );
        out.results[i] = vr;
        out.slot_handles[i] = slot.slot_handle;
        out.slot_rounds[i] = slot.round;
        out.total_accepted_drafts += vr.draftAcceptedCount();
        out.total_emitted_tokens += vr.emitted_len;
    }
    return out;
}

/// Options for `verifyTreeStochasticLazy` (default `.exact`, opt-in `.typical` / `.tokenv3`).
pub const LazyVerifyOptions = struct {
    eos_tokens: []const i32 = &.{},
    max_emit_tokens: ?usize = null,
    acceptance: AcceptanceMode = .exact,
    /// When `true`, forces `.exact` via `draftRule` regardless of `acceptance`.
    is_copy: bool = false,
};

/// Zero-copy lazy stochastic tree verifier for deterministic (`.point_mass`) candidate trees.
///
/// Only prepares/filters target distributions for tree nodes actually visited along the winning
/// path, enabling callers (e.g. `qwen4` GPU Top-K or full-logits rows) to avoid materializing
/// `[N, vocab_size]` probability arrays up front while sharing `quickdraft`'s exact `Philox4x32`
/// PRNG, residual normalization, EOS rule, and linear-chain fast path.
///
/// `row_provider` must implement:
/// - `prepareRow(node_idx: u16) RowDist`, where `RowDist` implements:
///   - `probOf(token_id: i32) f64` (MUST return probabilities from a normalized target row, `sum == 1`)
///   - `sampleResidual(rejected: []const i32, rem_mass: f64, u: f64) i32`
///   - optionally `sampleFull(u: f64) i32` for `.typical` bonus draws (defaults to `sampleResidual(&.{}, 1.0, u)`)
///   - optionally `typicalThreshold(delta: f64, eps: f64) f64` when using `.typical`
///   - optionally `peakProb() f64` when using `.tokenv3`
///
/// Precision note: `verifyTreeStochasticLazy` tracks `rem_mass` in `f64` while eager
/// `verifyStochasticFullVocab` renormalizes `p_cur` in `f32`; both implement the same exact
/// residual distribution, though a PRNG coin landing within ~1e-7 of a boundary can fall on
/// either side. For `.typical`, Medusa's rule draws the first-reject bonus token from the full
/// target distribution `p` rather than the residual `p \ rejected`. For `.tokenv3` with a
/// point-mass draft `q = e_{tok}`, Eq. 11 gives `pi(x) = p(x)` on deferred positions, matching
/// the residual draw.
pub fn verifyTreeStochasticLazy(
    comptime Provider: type,
    comptime RowDist: type,
    tree: *const tree_mod.TreeDraft,
    row_provider: *Provider,
    seed: VerifySeed,
    opts: LazyVerifyOptions,
) VerifyError!VerifyResult {
    const n: usize = tree.len;
    if (n == 0) return VerifyError.EmptyTree;
    if (opts.max_emit_tokens) |cap| {
        if (cap == 0) return VerifyError.InvalidShape;
    }

    const effective_mode = draftRule(opts.acceptance, opts.is_copy);
    switch (effective_mode) {
        .exact => {},
        .typical => |t| {
            if (!std.math.isFinite(t.delta) or t.delta <= 0.0 or !std.math.isFinite(t.eps) or t.eps <= 0.0) {
                return VerifyError.InvalidAcceptanceValue;
            }
        },
        .tokenv3 => |alpha| {
            if (!std.math.isFinite(alpha) or alpha < 0.0 or alpha > 1.0) {
                return VerifyError.InvalidAcceptanceValue;
            }
        },
    }

    var res: VerifyResult = .{};
    res.accepted_nodes[0] = 0;
    res.accepted_nodes_len = 1;

    const max_draft_accepts: usize = if (opts.max_emit_tokens) |cap|
        cap - 1
    else
        MAX_TREE_NODES - 1;

    const rng = Philox4x32.init(seed);
    var draw_idx: u32 = 0;
    const linear = tree.isLinearChain();
    var cur: u16 = 0;

    while (true) {
        const dist: RowDist = row_provider.prepareRow(cur);

        var rejected: [MAX_TREE_NODES]i32 = @splat(0);
        var n_rej: usize = 0;
        var rem_mass: f64 = 1.0;
        var accepted_child: ?u16 = null;

        if (res.emitted_len < max_draft_accepts) {
            const scan_start: usize = @as(usize, cur) + 1;
            const scan_end: usize = if (linear) @min(scan_start + 1, n) else n;
            const floor_opt: ?f32 = switch (effective_mode) {
                .typical => |t| blk: {
                    if (@hasDecl(RowDist, "typicalThreshold")) {
                        break :blk @floatCast(dist.typicalThreshold(@floatCast(t.delta), @floatCast(t.eps)));
                    }
                    return VerifyError.InvalidAcceptanceValue;
                },
                else => null,
            };
            const peak_opt: ?f64 = switch (effective_mode) {
                .tokenv3 => blk: {
                    if (@hasDecl(RowDist, "peakProb")) {
                        break :blk dist.peakProb();
                    }
                    return VerifyError.InvalidAcceptanceValue;
                },
                else => null,
            };

            for (scan_start..scan_end) |ci| {
                const node = tree.nodes[ci];
                if (!linear and node.parent != cur) continue;
                const tok = node.token_id;

                var dup_rej = false;
                for (rejected[0..n_rej]) |r_tok| {
                    if (r_tok == tok) {
                        dup_rej = true;
                        break;
                    }
                }
                const p_base: f64 = if (dup_rej) 0.0 else blk: {
                    const p = dist.probOf(tok);
                    break :blk if (std.math.isFinite(p) and p > 0.0) p else 0.0;
                };

                const keep = switch (effective_mode) {
                    .exact => blk: {
                        const p_tok: f64 = if (rem_mass > RESIDUAL_FLOOR) @min(1.0, p_base / rem_mass) else 0.0;
                        const u_acc: f64 = @floatCast(rng.uniformF32(draw_idx));
                        draw_idx +%= 1;
                        break :blk u_acc < p_tok;
                    },
                    .typical => typicalAccept(@floatCast(p_base), floor_opt.?),
                    .tokenv3 => |alpha| blk: {
                        if (!tokenV3Deferred(p_base, peak_opt.?, @floatCast(alpha))) {
                            // Non-deferred position accepts without consuming a PRNG coin.
                            break :blk p_base > 0.0;
                        }
                        const p_tok: f64 = if (rem_mass > RESIDUAL_FLOOR) @min(1.0, p_base / rem_mass) else 0.0;
                        const u_acc: f64 = @floatCast(rng.uniformF32(draw_idx));
                        draw_idx +%= 1;
                        break :blk u_acc < p_tok;
                    },
                };

                if (keep) {
                    accepted_child = @intCast(ci);
                    break;
                }
                rem_mass = @max(0.0, rem_mass - p_base);
                if (n_rej < rejected.len) {
                    rejected[n_rej] = tok;
                    n_rej += 1;
                }
            }
        }

        if (accepted_child) |child| {
            const tok = tree.nodes[child].token_id;
            if (isEos(tok, opts.eos_tokens)) {
                emitTerminalToken(&res, tok, opts.eos_tokens);
                break;
            }
            res.emitted_tokens[res.emitted_len] = tok;
            res.emitted_len += 1;
            res.accepted_nodes[res.accepted_nodes_len] = child;
            res.accepted_nodes_len += 1;
            cur = child;
        } else {
            const u_res: f64 = @floatCast(rng.uniformF32(draw_idx));
            draw_idx +%= 1;
            const bonus = switch (effective_mode) {
                .typical => if (@hasDecl(RowDist, "sampleFull"))
                    dist.sampleFull(u_res)
                else
                    dist.sampleResidual(&.{}, 1.0, u_res),
                .exact, .tokenv3 => dist.sampleResidual(rejected[0..n_rej], rem_mass, u_res),
            };
            emitTerminalToken(&res, bonus, opts.eos_tokens);
            break;
        }
    }

    res.terminal_node = cur;
    res.kv_compact_needed = if (linear) false else checkCompactNeeded(res.acceptedNodes());
    return res;
}
