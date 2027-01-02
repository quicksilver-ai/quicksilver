// SPDX-License-Identifier: Apache-2.0

//! Speculative Drafter Backends & Batched Pooled Drafter Coordinator.
//!
//! Single owner for the draft-slot lifecycle (`BatchDraftPool`):
//! - Heap-owned `BatchDraftPool` (`create`/`destroy`) backed by `qslifecycle.SlotTable(PoolSlot)`
//!   with generation-tagged `qslifecycle.Handle`s and an active-controller borrow guard.
//! - Explicit per-slot state machine: `free -> ready -> packed(r) -> ready | finished`,
//!   `packed(r) -> ready` on `abort(handle, r)`, and `ready | packed | finished -> free` on
//!   `removeSlot` / `reset` (ending live generations without zeroing them).
//! - Per-slot monotonic non-wrapping round token (`qslifecycle.Issuer(u32)`), issued by
//!   `packTrees` and verified by `commitSingleSlot`, `unpackAndCommit`, and `abort`.
//! - Strict validate-then-mutate `packTrees` and `unpackAndCommit` (zero partial mutation on any
//!   refusal; results matched by handle and round rather than position).
//! - Controller per-slot state (`DFlash2Ext`, `MtpExt`) folded into `PoolSlot.ext`, updated
//!   exclusively through `BatchDraftPool`'s single commit entry point and controller hooks.

const std = @import("std");
const lifecycle = @import("qslifecycle");
const tree_mod = @import("tree.zig");
const verify_mod = @import("verify.zig");
const planner_mod = @import("planner.zig");
const rounds_mod = @import("rounds.zig");
const drafters_mod = @This();

pub const Handle = lifecycle.Handle;
const SlotTable = lifecycle.SlotTable;
const Issuer = lifecycle.Issuer;

pub const MAX_TREE_NODES = tree_mod.MAX_TREE_NODES;
/// Splash default maximum children per expanded parent (`SPLASH_TREE_CHILDREN` in `Sampling.h`).
pub const SPLASH_TREE_CHILDREN: u16 = 4;
/// Splash default target verify rows per lane (`SPLASH_TARGET_VERIFY_ROWS` in `ExecutionGeometry.h`).
pub const SPLASH_TARGET_VERIFY_ROWS: u16 = 16;
/// The largest `max_slots`, the same as in `quickbatch`. Memory is meant to be the limit, so size no array with it.
pub const MAX_POOL_SLOTS: usize = std.math.maxInt(u16) - 1;

pub const DrafterError = error{
    InvalidConfig,
    InvalidSlot,
    SlotNotFound,
    InvalidState,
    StaleSlot,
    PoolFull,
    BufferTooSmall,
    InvalidShape,
    OutOfMemory,
};

pub const DrafterKind = enum(u8) {
    dflash2 = 0,
    mtp = 1,
    ngram = 2,
};

pub const SlotState = enum(u8) {
    free = 0,
    ready = 1,
    @"packed" = 2,
    finished = 3,
};

pub const DraftRequest = struct {
    slot_handle: Handle = Handle.invalid,
    anchor_token: i32 = 0,
    seq_pos: i32 = 0,
    max_nodes: u16 = 8,
    max_depth: u16 = 7,
    context_tokens: []const i32 = &.{},
};

pub const DrafterVTable = struct {
    kind: *const fn (ptr: *anyopaque) DrafterKind,
    draft: *const fn (ptr: *anyopaque, req: DraftRequest, out_tree: *tree_mod.TreeDraft) anyerror!void,
};

/// Polymorphic fat-pointer interface implemented by all drafter controllers.
/// Commit and reset lifecycle transitions are owned exclusively by `BatchDraftPool`.
pub const Drafter = struct {
    ptr: *anyopaque,
    vtable: *const DrafterVTable,

    pub fn kind(self: Drafter) DrafterKind {
        return self.vtable.kind(self.ptr);
    }

    pub fn draft(self: Drafter, req: DraftRequest, out_tree: *tree_mod.TreeDraft) anyerror!void {
        return self.vtable.draft(self.ptr, req, out_tree);
    }
};

// ── Per-Slot Controller Extension State (Stored Inside `PoolSlot.ext`) ───────

pub const DFlash2Ext = struct {
    cond_window_start: u32 = 0,
    cond_window_len: u32 = 0,
    evicted_cond_tokens: u64 = 0,
    pending_block_len: u16 = 0,
    last_anchor_token: i32 = 0,
    total_accepted_drafts: u64 = 0,
    total_rounds: u64 = 0,
};

pub const MtpExt = struct {
    pending_nodes: u16 = 0,
    total_accepted_drafts: u64 = 0,
    total_rounds: u64 = 0,
};

pub const SlotExt = union(DrafterKind) {
    dflash2: DFlash2Ext,
    mtp: MtpExt,
    ngram: void,
};

pub const ControllerHooks = struct {
    ctx: *anyopaque,
    initExt: *const fn (ctx: *anyopaque, initial_kv_pos: u32, anchor_token: i32) SlotExt,
    commitExt: *const fn (
        ctx: *anyopaque,
        slot: *PoolSlot,
        vr: *const verify_mod.VerifyResult,
        n_commit: u32,
        op: *SlotKvOp,
    ) void,
};

// ── Best-First Marginal-EV Speculative Tree Expansion ────────────────────────

/// Budget and marginal expected-value (EV) pruning controls for `expandBestFirstTree`.
pub const TreeBudget = struct {
    /// Maximum total nodes in the expanded tree including root (`1..MAX_TREE_NODES`).
    max_nodes: u16 = 8,
    /// Maximum direct children allowed per parent node.
    max_children: u16 = 3,
    /// Minimum node count before marginal-EV pruning can stop expansion early.
    min_nodes: u16 = 3,
    /// Marginal target-verification latency per added node in ms (`0.0` disables EV pruning).
    step_cost_ms: f32 = 1.40,
    /// Fixed target-verification latency floor in ms.
    base_cost_ms: f32 = 7.5,

    /// Splash fixed-row tree budget (`16` verify rows, up to `4` children per parent, EV pruning off).
    pub const splash: TreeBudget = .{
        .max_nodes = SPLASH_TARGET_VERIFY_ROWS,
        .max_children = SPLASH_TREE_CHILDREN,
        .min_nodes = 1,
        .step_cost_ms = 0.0,
        .base_cost_ms = 0.0,
    };
};

/// Edge-probability calibration parameters for `expandBestFirstTree`.
pub const EdgeCalibration = struct {
    /// Power-law exponent applied to raw edge probability (`p^slope`; `1.0` = uncalibrated).
    slope: f32 = 1.0,
    /// Multiplicative per-step discount applied at depths `d > 0` (`1.0` = no decay).
    decay: f32 = 1.0,
    /// Caller metadata flag indicating whether `edge_probs` carry full-vocab true mass
    /// rather than top-k renormalized probabilities.
    true_mass: bool = false,
    /// Optional Splash-style logit calibration parameters from `VerifyBudget` (`CalibParams`).
    /// When non-null, `expandBestFirstTree` uses per-child calibrated acceptance
    /// `own = min(calibratedProb(depth, q), cap)` with sibling probability-mass conservation
    /// (`sum(own) <= 1.0` per parent), records `TreeNode.accept_cap` on every node, and breaks
    /// ties by highest reach estimate then earliest pushed (vendored from Splash `0f6074d4`
    /// `sampling.metal:tree_expand` and `draft_select_tree`). When `null`, runs the legacy
    /// uncalibrated/power-law path bit-for-bit identically.
    acceptance: ?planner_mod.CalibParams = null,
};

fn hasChildToken(
    tree: *const tree_mod.TreeDraft,
    first_child_u: u16,
    next_sibling: *const [MAX_TREE_NODES]u16,
    tok: i32,
) bool {
    var ci = first_child_u;
    while (ci != tree_mod.NO_PARENT) : (ci = next_sibling[ci]) {
        if (tree.nodes[ci].token_id == tok) return true;
    }
    return false;
}

fn isCanonicalCandidate(row_cands: []const i32, row_probs: []const f32, j: usize) bool {
    const tok = row_cands[j];
    const pj = row_probs[j];
    for (0..row_cands.len) |k| {
        if (k == j or row_cands[k] != tok) continue;
        const pk = row_probs[k];
        if (!std.math.isFinite(pk) or pk <= 0.0) continue;
        if (pk > pj or (pk == pj and k < j)) return false;
    }
    return true;
}

/// Calibrated mass-conserving best-first expansion (Splash `0f6074d4` `sampling.metal:tree_expand`
/// and `draft_select_tree`). Precondition: all arguments validated and `out_tree` reset to root.
fn expandBestFirstTreeCalibrated(
    cand_tokens: []const i32,
    edge_probs: []const f32,
    depth_cap: usize,
    top_k: usize,
    budget: TreeBudget,
    acc: planner_mod.CalibParams,
    stop_tokens: []const i32,
    out_tree: *tree_mod.TreeDraft,
) void {
    const target_w: u16 = @min(budget.max_nodes, @as(u16, @intCast(MAX_TREE_NODES)));
    const c_max: usize = @min(@as(usize, budget.max_children), top_k);

    var cand_slot: [MAX_TREE_NODES]usize = @splat(0);
    var scores: [MAX_TREE_NODES]f64 = @splat(0.0);
    var left_mass: [MAX_TREE_NODES]f64 = @splat(1.0);
    var child_cnt: [MAX_TREE_NODES]u16 = @splat(0);
    var first_child: [MAX_TREE_NODES]u16 = @splat(tree_mod.NO_PARENT);
    var next_sibling: [MAX_TREE_NODES]u16 = @splat(tree_mod.NO_PARENT);
    var active_parents: [tree_mod.ANCESTOR_WORDS]u64 = @splat(0);

    scores[0] = 1.0;
    left_mass[0] = 1.0;
    active_parents[0] = 1;
    var ev_sum: f64 = 1.0;

    // When `acc.slope >= 0`, `calibratedProb(d, q)` is non-decreasing in `q` and remaining mass
    // `left` is non-increasing across sibling ranks, so `own` is non-increasing in push order
    // and each parent's next unpopped child is always its highest-`q` unused candidate.
    // When `acc.slope < 0`, we evaluate all `c_max` ranks in descending `(q, -j)` push order.
    const monotone_children = acc.slope >= 0.0;

    while (out_tree.len < target_w) {
        var found = false;
        var best_u: u16 = 0;
        var best_j: usize = 0;
        var best_tok: i32 = 0;
        var best_sc: f64 = -1.0;
        var best_raw_p: f32 = 0.0;
        var best_cap: f64 = 1.0;
        var best_own: f64 = 0.0;

        for (0..tree_mod.ANCESTOR_WORDS) |word_idx| {
            var word = active_parents[word_idx];
            while (word != 0) {
                const bit: u6 = @intCast(@ctz(word));
                word &= word - 1;
                const u: u16 = @intCast((word_idx << 6) | @as(usize, bit));
                const d: usize = out_tree.nodes[u].depth;
                const cand_base = d * top_k;
                const row_off = (cand_base + cand_slot[u]) * top_k;
                const row_cands = cand_tokens[cand_base .. cand_base + top_k];
                const row_probs = edge_probs[row_off .. row_off + top_k];
                const parent_score = scores[u];

                if (monotone_children) {
                    var best_j_u: ?usize = null;
                    var best_p_u: f32 = 0.0;
                    for (0..top_k) |j| {
                        const p_raw_f32 = row_probs[j];
                        if (!std.math.isFinite(p_raw_f32) or p_raw_f32 <= 0.0) continue;
                        if (hasChildToken(out_tree, first_child[u], &next_sibling, row_cands[j])) continue;
                        if (best_j_u == null or p_raw_f32 > best_p_u) {
                            best_j_u = j;
                            best_p_u = p_raw_f32;
                        }
                    }

                    if (best_j_u) |j| {
                        const cap = left_mass[u];
                        const cal_p: f64 = @floatCast(acc.calibratedProb(d, best_p_u));
                        const own = @min(cal_p, cap);
                        const sc = parent_score * own;
                        if (!found or sc > best_sc) {
                            found = true;
                            best_u = u;
                            best_j = j;
                            best_tok = row_cands[j];
                            best_sc = sc;
                            best_raw_p = best_p_u;
                            best_cap = cap;
                            best_own = own;
                        }
                    } else {
                        active_parents[word_idx] &= ~(@as(u64, 1) << bit);
                    }
                } else {
                    var left_r: f64 = 1.0;
                    var has_prev = false;
                    var prev_p: f32 = 0.0;
                    var prev_j: usize = 0;
                    var had_open = false;

                    for (0..c_max) |_| {
                        var next_j: ?usize = null;
                        var next_p: f32 = 0.0;
                        for (0..top_k) |j| {
                            const p_j = row_probs[j];
                            if (!std.math.isFinite(p_j) or p_j <= 0.0) continue;
                            if (has_prev and (p_j > prev_p or (p_j == prev_p and j <= prev_j))) continue;
                            if (!isCanonicalCandidate(row_cands, row_probs, j)) continue;
                            if (next_j == null or p_j > next_p) {
                                next_j = j;
                                next_p = p_j;
                            }
                        }
                        const j = next_j orelse break;
                        has_prev = true;
                        prev_p = next_p;
                        prev_j = j;

                        const cap_r = left_r;
                        const cal_p: f64 = @floatCast(acc.calibratedProb(d, next_p));
                        const own_r = @min(cal_p, cap_r);
                        left_r = @max(0.0, left_r - own_r);

                        const tok = row_cands[j];
                        if (hasChildToken(out_tree, first_child[u], &next_sibling, tok)) continue;

                        had_open = true;
                        const sc = parent_score * own_r;
                        if (!found or sc > best_sc) {
                            found = true;
                            best_u = u;
                            best_j = j;
                            best_tok = tok;
                            best_sc = sc;
                            best_raw_p = next_p;
                            best_cap = cap_r;
                            best_own = own_r;
                        }
                    }

                    if (!had_open) {
                        active_parents[word_idx] &= ~(@as(u64, 1) << bit);
                    }
                }
            }
        }

        if (!found) break;

        if (budget.step_cost_ms > 0.0 and out_tree.len >= budget.min_nodes) {
            const cur_cost = @as(f64, budget.base_cost_ms) + @as(f64, @floatFromInt(out_tree.len)) * @as(f64, budget.step_cost_ms);
            const min_gain = (ev_sum * @as(f64, budget.step_cost_ms)) / cur_cost;
            if (best_sc < min_gain) break;
        }

        const idx = out_tree.addChildWithReachProb(best_u, best_tok, best_raw_p, @floatCast(best_sc)) catch unreachable;
        out_tree.nodes[idx].accept_cap = @floatCast(best_cap);
        cand_slot[idx] = best_j;
        scores[idx] = best_sc;
        left_mass[idx] = 1.0;
        child_cnt[idx] = 0;

        if (monotone_children) {
            left_mass[best_u] = @max(0.0, left_mass[best_u] - best_own);
        }

        next_sibling[idx] = first_child[best_u];
        first_child[best_u] = idx;
        child_cnt[best_u] += 1;
        if (child_cnt[best_u] >= budget.max_children) {
            active_parents[@as(usize, best_u) >> 6] &= ~(@as(u64, 1) << @as(u6, @intCast(best_u & 63)));
        }

        const is_stop = (std.mem.indexOfScalar(i32, stop_tokens, best_tok) != null);
        if (!is_stop and @as(usize, out_tree.nodes[idx].depth) < depth_cap) {
            active_parents[@as(usize, idx) >> 6] |= (@as(u64, 1) << @as(u6, @intCast(idx & 63)));
        }

        ev_sum += best_sc;
    }
}

/// Model-agnostic best-first marginal-EV speculative tree expansion from pairwise
/// transition probabilities `(cand_tokens, edge_probs)` into a topologically ordered `TreeDraft`.
///
/// Layout:
/// - `cand_tokens`: `[depth_cap, top_k]` candidate token IDs per depth `d in 0..depth_cap`.
/// - `edge_probs`: `[depth_cap, top_k, top_k]` transition probabilities where
///   `edge_probs[(d * top_k + parent_slot) * top_k + j]` is `P(cand_tokens[d, j] | parent_slot)`
///   (root uses `d = 0, parent_slot = 0`).
///
/// Invariants:
/// - Bit-exact `f64` cumulative score & marginal-EV cutoff parity with `mlx-serve` `buildBestFirstTreeEv`.
/// - Deterministic strict `>` tie-breaking in ascending `(parent_idx, cand_idx)` order.
/// - Per-parent sibling deduplication and stop-token leaf termination.
/// - Topological ordering (`parent < idx`), depths, and 512-bit ancestor masks maintained by `TreeDraft`.
/// - Fail-closed validation leaves `out_tree` untouched on error.
pub fn expandBestFirstTree(
    anchor_token: i32,
    cand_tokens: []const i32,
    edge_probs: []const f32,
    depth_cap: usize,
    top_k: usize,
    budget: TreeBudget,
    calib: EdgeCalibration,
    stop_tokens: []const i32,
    out_tree: *tree_mod.TreeDraft,
) DrafterError!void {
    if (budget.max_nodes == 0 or budget.max_nodes > MAX_TREE_NODES) return DrafterError.InvalidConfig;
    if (!std.math.isFinite(budget.step_cost_ms) or budget.step_cost_ms < 0.0) return DrafterError.InvalidConfig;
    if (!std.math.isFinite(budget.base_cost_ms) or budget.base_cost_ms < 0.0) return DrafterError.InvalidConfig;
    if (!std.math.isFinite(calib.slope) or calib.slope < 0.0) return DrafterError.InvalidConfig;
    if (!std.math.isFinite(calib.decay) or calib.decay < 0.0) return DrafterError.InvalidConfig;
    if (calib.acceptance) |acc| {
        if (!std.math.isFinite(acc.slope)) return DrafterError.InvalidConfig;
        for (acc.bias) |b| {
            if (!std.math.isFinite(b)) return DrafterError.InvalidConfig;
        }
    }

    if (depth_cap > 0 and top_k > 0) {
        const cands_need = std.math.mul(usize, depth_cap, top_k) catch return DrafterError.InvalidShape;
        const probs_need = std.math.mul(usize, cands_need, top_k) catch return DrafterError.InvalidShape;
        if (cand_tokens.len < cands_need or edge_probs.len < probs_need) return DrafterError.InvalidShape;
    }

    out_tree.resetWithProb(anchor_token, 1.0);

    if (depth_cap == 0 or top_k == 0 or budget.max_nodes == 1 or budget.max_children == 0) {
        return;
    }

    if (calib.acceptance) |acc| {
        expandBestFirstTreeCalibrated(
            cand_tokens,
            edge_probs,
            depth_cap,
            top_k,
            budget,
            acc,
            stop_tokens,
            out_tree,
        );
        return;
    }

    const target_w: u16 = @min(budget.max_nodes, @as(u16, @intCast(MAX_TREE_NODES)));

    var cand_slot: [MAX_TREE_NODES]usize = @splat(0);
    var scores: [MAX_TREE_NODES]f64 = @splat(0.0);
    var child_cnt: [MAX_TREE_NODES]u16 = @splat(0);
    var first_child: [MAX_TREE_NODES]u16 = @splat(tree_mod.NO_PARENT);
    var next_sibling: [MAX_TREE_NODES]u16 = @splat(tree_mod.NO_PARENT);
    var active_parents: [tree_mod.ANCESTOR_WORDS]u64 = @splat(0);

    scores[0] = 1.0;
    active_parents[0] = 1;
    var ev_sum: f64 = 1.0;

    const no_calib = (calib.slope == 1.0 and calib.decay == 1.0);
    const slope_f64: f64 = @floatCast(calib.slope);
    const decay_f64: f64 = @floatCast(calib.decay);

    while (out_tree.len < target_w) {
        var found = false;
        var best_u: u16 = 0;
        var best_j: usize = 0;
        var best_tok: i32 = 0;
        var best_sc: f64 = -1.0;
        var best_raw_p: f32 = 0.0;

        for (0..tree_mod.ANCESTOR_WORDS) |word_idx| {
            var word = active_parents[word_idx];
            while (word != 0) {
                const bit: u6 = @intCast(@ctz(word));
                word &= word - 1;
                const u: u16 = @intCast((word_idx << 6) | @as(usize, bit));
                const d: usize = out_tree.nodes[u].depth;
                const cand_base = d * top_k;
                const row_off = (cand_base + cand_slot[u]) * top_k;
                const parent_score = scores[u];
                const depth_decay: f64 = if (d > 0) decay_f64 else 1.0;

                var had_valid_cand = false;
                for (0..top_k) |j| {
                    const tok = cand_tokens[cand_base + j];
                    var dup = false;
                    var ci = first_child[u];
                    while (ci != tree_mod.NO_PARENT) : (ci = next_sibling[ci]) {
                        if (out_tree.nodes[ci].token_id == tok) {
                            dup = true;
                            break;
                        }
                    }
                    if (dup) continue;

                    const p_raw_f32 = edge_probs[row_off + j];
                    const p_raw: f64 = @floatCast(p_raw_f32);
                    if (!std.math.isFinite(p_raw) or p_raw <= 0.0) continue;

                    had_valid_cand = true;
                    const edge_w: f64 = if (no_calib)
                        p_raw
                    else
                        std.math.pow(f64, @max(p_raw, 1e-12), slope_f64) * depth_decay;
                    const sc = parent_score * edge_w;
                    if (!found or sc > best_sc) {
                        found = true;
                        best_u = u;
                        best_j = j;
                        best_tok = tok;
                        best_sc = sc;
                        best_raw_p = p_raw_f32;
                    }
                }

                if (!had_valid_cand) {
                    active_parents[word_idx] &= ~(@as(u64, 1) << bit);
                }
            }
        }

        if (!found) break;

        if (budget.step_cost_ms > 0.0 and out_tree.len >= budget.min_nodes) {
            const cur_cost = @as(f64, budget.base_cost_ms) + @as(f64, @floatFromInt(out_tree.len)) * @as(f64, budget.step_cost_ms);
            const min_gain = (ev_sum * @as(f64, budget.step_cost_ms)) / cur_cost;
            if (best_sc < min_gain) break;
        }

        const idx = out_tree.addChildWithReachProb(best_u, best_tok, best_raw_p, @floatCast(best_sc)) catch unreachable;
        cand_slot[idx] = best_j;
        scores[idx] = best_sc;
        child_cnt[idx] = 0;

        next_sibling[idx] = first_child[best_u];
        first_child[best_u] = idx;
        child_cnt[best_u] += 1;
        if (child_cnt[best_u] >= budget.max_children) {
            active_parents[@as(usize, best_u) >> 6] &= ~(@as(u64, 1) << @as(u6, @intCast(best_u & 63)));
        }

        const is_stop = (std.mem.indexOfScalar(i32, stop_tokens, best_tok) != null);
        if (!is_stop and @as(usize, out_tree.nodes[idx].depth) < depth_cap) {
            active_parents[@as(usize, idx) >> 6] |= (@as(u64, 1) << @as(u6, @intCast(idx & 63)));
        }

        ev_sum += best_sc;
    }
}

// ── 1. DFlash2 Block-Diffusion Drafter Controller ────────────────────────────

pub const DFlash2Config = struct {
    /// Physical block width including anchor (e.g. `4..16`).
    block_size: u16 = 8,
    /// Mask token ID filling slots `1 .. active_width - 1` in the diffusion block.
    mask_token_id: i32 = 0,
    /// Assistant conditioning context sliding window cap (in tokens).
    sliding_window: u32 = 4096,
    /// Block-causal attention inside the drafted block (`true` for Qwen4-DFlash2).
    is_causal: bool = true,
    /// True for DSpark-style exports where anchor row emits draft 0; false for SpecForge DFlash2.
    anchor_row_drafts: bool = false,
    /// Selector top-k per lattice position (`1` = linear chain, `>1` = best-first draft tree).
    selector_top_k: u16 = 1,
    /// Maximum nodes in a best-first draft tree (`<= MAX_TREE_NODES`).
    max_tree_nodes: u16 = 16,
    /// Weight on pairwise transition edges in best-first lattice scoring.
    edge_weight: f32 = 1.0,
    /// Softmax temperature for best-first lattice scoring.
    temperature: f32 = 1.0,
};

pub const DFlash2DraftCallback = *const fn (
    ctx: *anyopaque,
    controller: *DFlash2Controller,
    req: DraftRequest,
    kv_pos: u32,
    out_tree: *tree_mod.TreeDraft,
) anyerror!void;

pub const DFlash2Controller = struct {
    cfg: DFlash2Config,
    pool: ?*BatchDraftPool = null,
    draft_cb: ?DFlash2DraftCallback = null,
    draft_cb_ctx: ?*anyopaque = null,

    pub fn init(cfg: DFlash2Config) DrafterError!DFlash2Controller {
        if (cfg.block_size < 2 or cfg.block_size > MAX_TREE_NODES) return DrafterError.InvalidConfig;
        if (cfg.max_tree_nodes == 0 or cfg.max_tree_nodes > MAX_TREE_NODES) return DrafterError.InvalidConfig;
        if (cfg.sliding_window == 0) return DrafterError.InvalidConfig;
        return .{ .cfg = cfg, .pool = null };
    }

    /// Install an optional model-runner callback invoked by `draftForSlot` / `Drafter.draft`.
    pub fn setDraftCallback(self: *DFlash2Controller, ctx: *anyopaque, cb: DFlash2DraftCallback) void {
        self.draft_cb_ctx = ctx;
        self.draft_cb = cb;
    }

    pub fn clearDraftCallback(self: *DFlash2Controller) void {
        self.draft_cb_ctx = null;
        self.draft_cb = null;
    }

    /// Borrow `pool` and attach DFlash2's `ext` hooks.
    /// Must be paired with `deinit()` before `pool.destroy()`.
    pub fn attach(self: *DFlash2Controller, pool: *BatchDraftPool) DrafterError!void {
        if (self.pool != null) return DrafterError.InvalidState;
        try pool.attachController(.dflash2, .{
            .ctx = @ptrCast(self),
            .initExt = initExtHook,
            .commitExt = commitExtHook,
        });
        self.pool = pool;
    }

    /// Detach from the borrowed `BatchDraftPool` and release its borrow count.
    pub fn deinit(self: *DFlash2Controller) void {
        if (self.pool) |p| {
            p.detachController(.dflash2);
            self.pool = null;
        }
    }

    fn initExtHook(ctx: *anyopaque, initial_kv_pos: u32, anchor_token: i32) SlotExt {
        const self: *const DFlash2Controller = @ptrCast(@alignCast(ctx));
        return .{
            .dflash2 = .{
                .cond_window_start = if (initial_kv_pos > self.cfg.sliding_window)
                    initial_kv_pos - self.cfg.sliding_window
                else
                    0,
                .cond_window_len = @min(initial_kv_pos, self.cfg.sliding_window),
                .last_anchor_token = anchor_token,
            },
        };
    }

    fn commitExtHook(
        ctx: *anyopaque,
        slot: *PoolSlot,
        _: *const verify_mod.VerifyResult,
        n_commit: u32,
        op: *SlotKvOp,
    ) void {
        const self: *const DFlash2Controller = @ptrCast(@alignCast(ctx));
        const ext = &slot.ext.dflash2;
        const next_cond_len = ext.cond_window_len + n_commit;
        if (next_cond_len > self.cfg.sliding_window) {
            const evict = next_cond_len - self.cfg.sliding_window;
            ext.cond_window_start += evict;
            ext.cond_window_len = self.cfg.sliding_window;
            ext.evicted_cond_tokens += evict;
            op.cond_evicted_this_round = evict;
        } else {
            ext.cond_window_len = next_cond_len;
            op.cond_evicted_this_round = 0;
        }
        op.cond_window_start = ext.cond_window_start;
        op.cond_window_len = ext.cond_window_len;
        ext.pending_block_len = 0;
        ext.last_anchor_token = slot.anchor_token;
        ext.total_accepted_drafts += op.accepted_drafts;
        ext.total_rounds += 1;
    }

    /// Construct the DFlash2 diffusion input block `[anchor_token, mask, mask, ...]`
    /// and corresponding logical RoPE positions `[kv_pos, kv_pos + 1, ...]` reading `kv_pos`
    /// directly from the pool's `PoolSlot`. Legal only when the slot is `.ready`.
    pub fn buildMaskBlock(
        self: *DFlash2Controller,
        slot_handle: Handle,
        anchor_token: i32,
        requested_width: u16,
        out_block_tokens: []i32,
        out_positions: []i32,
    ) DrafterError!u16 {
        const pool = self.pool orelse return DrafterError.InvalidState;
        const s = try pool.beginDraft(slot_handle, .dflash2);
        const w: u16 = std.math.clamp(requested_width, 1, self.cfg.block_size);
        if (out_block_tokens.len < w or out_positions.len < w) return DrafterError.BufferTooSmall;
        const end_pos = std.math.add(u32, s.kv_pos, @as(u32, w - 1)) catch return DrafterError.InvalidShape;
        if (end_pos > @as(u32, std.math.maxInt(i32))) return DrafterError.InvalidShape;

        out_block_tokens[0] = anchor_token;
        out_positions[0] = @intCast(s.kv_pos);
        var i: usize = 1;
        while (i < w) : (i += 1) {
            out_block_tokens[i] = self.cfg.mask_token_id;
            out_positions[i] = @intCast(s.kv_pos + @as(u32, @intCast(i)));
        }

        s.ext.dflash2.pending_block_len = w;
        s.ext.dflash2.last_anchor_token = anchor_token;
        return w;
    }

    /// Build a `TreeDraft` from DFlash2 block-diffusion candidate logits/probabilities.
    pub fn buildDraftTreeFromCandidates(
        self: *const DFlash2Controller,
        anchor_token: i32,
        draft_steps: usize,
        top_k: usize,
        cand_tokens: []const i32,
        cand_probs: []const f32,
        edge_scores: ?[]const f32,
        max_nodes: u16,
        out_tree: *tree_mod.TreeDraft,
    ) !void {
        const budget = @min(max_nodes, self.cfg.max_tree_nodes);
        if (budget == 0) return DrafterError.InvalidConfig;
        if (draft_steps == 0 or top_k == 0 or budget == 1) {
            out_tree.reset(anchor_token);
            return;
        }
        const need = std.math.mul(usize, draft_steps, top_k) catch return DrafterError.InvalidShape;
        if (cand_tokens.len < need or cand_probs.len < need) return DrafterError.InvalidShape;
        if (edge_scores) |es| {
            if (draft_steps > 1) {
                const tk2 = std.math.mul(usize, top_k, top_k) catch return DrafterError.InvalidShape;
                const edge_need = std.math.mul(usize, draft_steps - 1, tk2) catch return DrafterError.InvalidShape;
                if (es.len < edge_need) return DrafterError.InvalidShape;
            }
        }

        // Fast linear chain path (top_k == 1).
        if (top_k == 1) {
            out_tree.reset(anchor_token);
            var cur: u16 = 0;
            const steps = @min(draft_steps, @as(usize, budget - 1));
            for (0..steps) |d| {
                cur = try out_tree.addChild(cur, cand_tokens[d], cand_probs[d]);
            }
            return;
        }

        const QueueItem = struct {
            score: f32,
            parent: u16,
            depth: u16,
            cand_rank: u16,
            prob: f32,
        };

        var raw_tree = tree_mod.TreeDraft.initRoot(anchor_token);
        var queue: [MAX_TREE_NODES * 4]QueueItem = undefined;
        var q_len: usize = 0;

        const temp = @max(self.cfg.temperature, 1e-6);
        const edge_w = self.cfg.edge_weight;

        for (0..top_k) |j| {
            if (q_len >= queue.len) break;
            const p_j = if (std.math.isFinite(cand_probs[j])) std.math.clamp(cand_probs[j], 1e-12, 1.0) else 1e-12;
            const sc: f32 = @log(p_j) / temp;
            queue[q_len] = .{
                .score = sc,
                .parent = 0,
                .depth = 0,
                .cand_rank = @intCast(j),
                .prob = p_j,
            };
            q_len += 1;
        }

        while (raw_tree.len < budget and q_len > 0) {
            var best_i: usize = 0;
            for (1..q_len) |i| {
                const a = queue[i];
                const b = queue[best_i];
                const better = (a.score > b.score) or
                    (a.score == b.score and a.depth < b.depth) or
                    (a.score == b.score and a.depth == b.depth and a.parent < b.parent) or
                    (a.score == b.score and a.depth == b.depth and a.parent == b.parent and a.cand_rank < b.cand_rank);
                if (better) best_i = i;
            }
            const item = queue[best_i];
            q_len -= 1;
            queue[best_i] = queue[q_len];

            const tok = cand_tokens[@as(usize, item.depth) * top_k + item.cand_rank];
            const new_idx = try raw_tree.addChildWithScore(item.parent, tok, item.prob, item.score);

            if (@as(usize, item.depth) + 1 < draft_steps) {
                const next_d: usize = @as(usize, item.depth) + 1;
                for (0..top_k) |j| {
                    if (q_len >= queue.len) break;
                    const p_j = if (std.math.isFinite(cand_probs[next_d * top_k + j]))
                        std.math.clamp(cand_probs[next_d * top_k + j], 1e-12, 1.0)
                    else
                        1e-12;
                    var step_sc: f32 = @log(p_j) / temp;
                    if (edge_scores) |es| {
                        const e_val = es[(next_d - 1) * top_k * top_k + @as(usize, item.cand_rank) * top_k + j];
                        if (std.math.isFinite(e_val)) step_sc += (edge_w * e_val) / temp;
                    }
                    queue[q_len] = .{
                        .score = item.score + step_sc,
                        .parent = new_idx,
                        .depth = @intCast(next_d),
                        .cand_rank = @intCast(j),
                        .prob = p_j,
                    };
                    q_len += 1;
                }
            }
        }

        out_tree.* = try raw_tree.preorderFlatten(null);
    }

    /// Expand a best-first marginal-EV speculative tree from `(cand_tokens, edge_probs)`,
    /// capping `budget.max_nodes` at `self.cfg.max_tree_nodes`.
    pub fn expandBestFirstTree(
        self: *const DFlash2Controller,
        anchor_token: i32,
        cand_tokens: []const i32,
        edge_probs: []const f32,
        depth_cap: usize,
        top_k: usize,
        budget: TreeBudget,
        calib: EdgeCalibration,
        stop_tokens: []const i32,
        out_tree: *tree_mod.TreeDraft,
    ) DrafterError!void {
        if (budget.max_nodes == 0 or budget.max_nodes > MAX_TREE_NODES) return DrafterError.InvalidConfig;
        var eff_budget = budget;
        eff_budget.max_nodes = @min(budget.max_nodes, self.cfg.max_tree_nodes);
        return drafters_mod.expandBestFirstTree(
            anchor_token,
            cand_tokens,
            edge_probs,
            depth_cap,
            top_k,
            eff_budget,
            calib,
            stop_tokens,
            out_tree,
        );
    }

    const vtable = DrafterVTable{
        .kind = vtableKind,
        .draft = vtableDraft,
    };

    pub fn drafter(self: *DFlash2Controller) Drafter {
        return .{
            .ptr = @ptrCast(self),
            .vtable = &vtable,
        };
    }

    fn vtableKind(_: *anyopaque) DrafterKind {
        return .dflash2;
    }

    /// Draft a `TreeDraft` for `req.slot_handle`. When a runner callback is installed via
    /// `setDraftCallback`, invokes it and validates the resulting tree root; otherwise emits
    /// the deterministic mask-block linear chain `[anchor, mask, ...]`.
    pub fn draftForSlot(self: *DFlash2Controller, req: DraftRequest, out_tree: *tree_mod.TreeDraft) anyerror!void {
        const pool = self.pool orelse return DrafterError.InvalidState;
        const s = try pool.beginDraft(req.slot_handle, .dflash2);
        if (self.draft_cb) |cb| {
            var candidate: tree_mod.TreeDraft = .{};
            try cb(self.draft_cb_ctx.?, self, req, s.kv_pos, &candidate);
            if (candidate.len == 0 or candidate.len > self.cfg.max_tree_nodes or candidate.len > req.max_nodes) {
                return DrafterError.InvalidShape;
            }
            if (candidate.nodes[0].token_id != req.anchor_token) {
                return DrafterError.InvalidShape;
            }
            out_tree.* = candidate;
            s.ext.dflash2.pending_block_len = out_tree.len;
            s.ext.dflash2.last_anchor_token = req.anchor_token;
            return;
        }
        const w: u16 = std.math.clamp(req.max_nodes, 1, self.cfg.block_size);
        out_tree.reset(req.anchor_token);
        var cur: u16 = 0;
        var i: u16 = 1;
        while (i < w) : (i += 1) {
            cur = try out_tree.addChild(cur, self.cfg.mask_token_id, 1.0);
        }
        s.ext.dflash2.pending_block_len = w;
        s.ext.dflash2.last_anchor_token = req.anchor_token;
    }

    fn vtableDraft(ptr: *anyopaque, req: DraftRequest, out_tree: *tree_mod.TreeDraft) anyerror!void {
        const self: *DFlash2Controller = @ptrCast(@alignCast(ptr));
        return self.draftForSlot(req, out_tree);
    }
};

// ── 2. MTP Sequential / Tree Drafter Controller ──────────────────────────────

pub const MtpConfig = struct {
    num_heads: u16 = 4,
    top_k: u16 = 2,
    max_nodes: u16 = 32,
    /// Minimum conditional token probability to expand a child branch.
    min_branch_prob: f32 = 0.05,
    /// Cumulative path log-probability floor (`sum ln p_head < threshold` prunes the branch).
    log_prob_threshold: f32 = -4.5,
    /// Preorder-flatten resulting trees so likeliest path sits on consecutive KV rows.
    preorder_flatten: bool = true,
    /// Optional operator min/max depth bounds (`DepthBounds`) clamped against `num_heads` and `max_nodes - 1`.
    depth_bounds: rounds_mod.DepthBounds = .{},
};

pub const MtpStepCandidates = struct {
    tokens: []const i32,
    probs: []const f32,
};

pub const MtpDraftCallback = *const fn (
    ctx: *anyopaque,
    controller: *MtpController,
    req: DraftRequest,
    kv_pos: u32,
    max_depth: u32,
    out_tree: *tree_mod.TreeDraft,
) anyerror!void;

pub const MtpController = struct {
    cfg: MtpConfig,
    pool: ?*BatchDraftPool = null,
    draft_cb: ?MtpDraftCallback = null,
    draft_cb_ctx: ?*anyopaque = null,

    pub fn init(cfg: MtpConfig) DrafterError!MtpController {
        if (cfg.num_heads == 0 or cfg.max_nodes == 0 or cfg.max_nodes > MAX_TREE_NODES) {
            return DrafterError.InvalidConfig;
        }
        cfg.depth_bounds.validate() catch return DrafterError.InvalidConfig;
        return .{ .cfg = cfg, .pool = null };
    }

    /// Install an optional model-runner callback invoked by `draftForSlot` / `Drafter.draft`.
    pub fn setDraftCallback(self: *MtpController, ctx: *anyopaque, cb: MtpDraftCallback) void {
        self.draft_cb_ctx = ctx;
        self.draft_cb = cb;
    }

    pub fn clearDraftCallback(self: *MtpController) void {
        self.draft_cb_ctx = null;
        self.draft_cb = null;
    }

    /// Compute the effective MTP draft depth after clamping `requested_depth` to
    /// `num_heads`, `max_nodes - 1`, and configured `depth_bounds`.
    pub fn effectiveDepth(self: *const MtpController, requested_depth: u32) u32 {
        const hw_cap: u32 = @min(@as(u32, self.cfg.num_heads), @as(u32, self.cfg.max_nodes -| 1));
        if (hw_cap == 0) return 0;
        return self.cfg.depth_bounds.plannerWidth(@min(requested_depth, hw_cap), hw_cap);
    }

    /// Borrow `pool` and attach MTP's `ext` hooks.
    /// Must be paired with `deinit()` before `pool.destroy()`.
    pub fn attach(self: *MtpController, pool: *BatchDraftPool) DrafterError!void {
        if (self.pool != null) return DrafterError.InvalidState;
        try pool.attachController(.mtp, .{
            .ctx = @ptrCast(self),
            .initExt = initExtHook,
            .commitExt = commitExtHook,
        });
        self.pool = pool;
    }

    pub fn deinit(self: *MtpController) void {
        if (self.pool) |p| {
            p.detachController(.mtp);
            self.pool = null;
        }
    }

    fn initExtHook(_: *anyopaque, _: u32, _: i32) SlotExt {
        return .{ .mtp = .{} };
    }

    fn commitExtHook(
        _: *anyopaque,
        slot: *PoolSlot,
        _: *const verify_mod.VerifyResult,
        _: u32,
        op: *SlotKvOp,
    ) void {
        const ext = &slot.ext.mtp;
        ext.pending_nodes = 0;
        ext.total_accepted_drafts += op.accepted_drafts;
        ext.total_rounds += 1;
    }

    /// Build a sequential MTP chain with cumulative log-prob pruning.
    pub fn expandSequential(
        self: *const MtpController,
        anchor_token: i32,
        draft_tokens: []const i32,
        draft_probs: []const f32,
        out_tree: *tree_mod.TreeDraft,
    ) !void {
        if (draft_tokens.len != draft_probs.len) return DrafterError.InvalidShape;
        out_tree.reset(anchor_token);

        const max_steps = @min(@min(draft_tokens.len, self.cfg.num_heads), @as(usize, self.cfg.max_nodes - 1));
        var cur: u16 = 0;
        var cum_lp: f32 = 0.0;
        for (0..max_steps) |i| {
            const p_raw = draft_probs[i];
            if (!std.math.isFinite(p_raw) or p_raw < self.cfg.min_branch_prob) break;
            const p = std.math.clamp(p_raw, 1e-12, 1.0);
            const next_lp = cum_lp + @log(p);
            if (next_lp < self.cfg.log_prob_threshold) break;
            cur = try out_tree.addChildWithScore(cur, draft_tokens[i], p, next_lp);
            cum_lp = next_lp;
        }
    }

    /// Build a multi-branch MTP speculative tree via best-first top-k expansion with
    /// `min_branch_prob` and cumulative `log_prob_threshold` pruning.
    pub fn expandTree(
        self: *const MtpController,
        anchor_token: i32,
        step_candidates: []const MtpStepCandidates,
        out_tree: *tree_mod.TreeDraft,
    ) !void {
        var raw_tree = tree_mod.TreeDraft.initRoot(anchor_token);
        const max_depth = @min(step_candidates.len, self.cfg.num_heads);
        if (max_depth == 0 or self.cfg.max_nodes <= 1) {
            out_tree.* = raw_tree;
            return;
        }

        const FrontierItem = struct {
            cum_lp: f32,
            prob: f32,
            token_id: i32,
            parent: u16,
            depth: u16,
            rank: u16,
        };

        var frontier: [MAX_TREE_NODES * 4]FrontierItem = undefined;
        var f_len: usize = 0;

        const pushStep = struct {
            fn run(
                cfg: MtpConfig,
                f_buf: *[MAX_TREE_NODES * 4]FrontierItem,
                len_ptr: *usize,
                parent_idx: u16,
                parent_lp: f32,
                depth_idx: usize,
                cand: MtpStepCandidates,
            ) DrafterError!void {
                if (cand.tokens.len != cand.probs.len) return DrafterError.InvalidShape;
                const k = @min(cand.tokens.len, cfg.top_k);
                for (0..k) |r| {
                    if (len_ptr.* >= f_buf.len) break;
                    const p_raw = cand.probs[r];
                    if (!std.math.isFinite(p_raw) or p_raw < cfg.min_branch_prob) continue;
                    const p = std.math.clamp(p_raw, 1e-12, 1.0);
                    const next_lp = parent_lp + @log(p);
                    if (next_lp < cfg.log_prob_threshold) continue;
                    f_buf[len_ptr.*] = .{
                        .cum_lp = next_lp,
                        .prob = p,
                        .token_id = cand.tokens[r],
                        .parent = parent_idx,
                        .depth = @intCast(depth_idx),
                        .rank = @intCast(r),
                    };
                    len_ptr.* += 1;
                }
            }
        }.run;

        try pushStep(self.cfg, &frontier, &f_len, 0, 0.0, 0, step_candidates[0]);

        while (raw_tree.len < self.cfg.max_nodes and f_len > 0) {
            var best_i: usize = 0;
            for (1..f_len) |i| {
                const a = frontier[i];
                const b = frontier[best_i];
                const better = (a.cum_lp > b.cum_lp) or
                    (a.cum_lp == b.cum_lp and a.depth < b.depth) or
                    (a.cum_lp == b.cum_lp and a.depth == b.depth and a.parent < b.parent) or
                    (a.cum_lp == b.cum_lp and a.depth == b.depth and a.parent == b.parent and a.rank < b.rank);
                if (better) best_i = i;
            }
            const item = frontier[best_i];
            f_len -= 1;
            frontier[best_i] = frontier[f_len];

            const new_idx = try raw_tree.addChildWithScore(item.parent, item.token_id, item.prob, item.cum_lp);
            const next_depth = @as(usize, item.depth) + 1;
            if (next_depth < max_depth) {
                try pushStep(self.cfg, &frontier, &f_len, new_idx, item.cum_lp, next_depth, step_candidates[next_depth]);
            }
        }

        if (self.cfg.preorder_flatten and raw_tree.len > 1) {
            out_tree.* = try raw_tree.preorderFlatten(null);
        } else {
            out_tree.* = raw_tree;
        }
    }

    const vtable = DrafterVTable{
        .kind = vtableKind,
        .draft = vtableDraft,
    };

    pub fn drafter(self: *MtpController) Drafter {
        return .{
            .ptr = @ptrCast(self),
            .vtable = &vtable,
        };
    }

    fn vtableKind(_: *anyopaque) DrafterKind {
        return .mtp;
    }

    /// Draft a `TreeDraft` for `req.slot_handle`. When a runner callback is installed via
    /// `setDraftCallback`, invokes it with the bounded `effectiveDepth` and validates the
    /// resulting tree root and node budget; otherwise emits a 1-node anchor root.
    pub fn draftForSlot(self: *MtpController, req: DraftRequest, out_tree: *tree_mod.TreeDraft) anyerror!void {
        const pool = self.pool orelse return DrafterError.InvalidState;
        const s = try pool.beginDraft(req.slot_handle, .mtp);
        if (self.draft_cb) |cb| {
            const max_d = self.effectiveDepth(req.max_depth);
            var candidate: tree_mod.TreeDraft = .{};
            try cb(self.draft_cb_ctx.?, self, req, s.kv_pos, max_d, &candidate);
            if (candidate.len == 0 or candidate.len > self.cfg.max_nodes or candidate.len > req.max_nodes) {
                return DrafterError.InvalidShape;
            }
            if (candidate.nodes[0].token_id != req.anchor_token) {
                return DrafterError.InvalidShape;
            }
            out_tree.* = candidate;
            s.ext.mtp.pending_nodes = out_tree.len;
            return;
        }
        out_tree.reset(req.anchor_token);
        s.ext.mtp.pending_nodes = out_tree.len;
    }

    fn vtableDraft(ptr: *anyopaque, req: DraftRequest, out_tree: *tree_mod.TreeDraft) anyerror!void {
        const self: *MtpController = @ptrCast(@alignCast(ptr));
        return self.draftForSlot(req, out_tree);
    }
};

// ── 3. Batched Pooled Drafter Coordinator ────────────────────────────────────

pub const PoolSlot = struct {
    state: SlotState = .free,
    round_issuer: Issuer(u32) = .{},
    active_round: u32 = 0,
    kv_pos: u32 = 0,
    max_new_tokens: u32 = 0,
    emitted_total: u32 = 0,
    anchor_token: i32 = 0,
    drafter_kind: DrafterKind = .ngram,
    /// Logical (unpadded) node count of the packed tree for the active round.
    pending_width: u16 = 0,
    /// Physical packed stride for the active round (`uniform_width` when padded, `pending_width` when ragged).
    pending_stride: u16 = 0,
    last_accepted_drafts: u16 = 0,
    ext: SlotExt = .{ .ngram = {} },
};

/// One request in a packed group (pinned C ABI layout). `commitSingleSlot` and `abort` take its handle and round.
pub const PackedSlot = extern struct {
    slot_handle: Handle = Handle.invalid,
    round: u32 = 0,
    /// The first row of its draft in the packed tokens.
    offset: u32 = 0,
    /// Logical (unpadded) node count.
    width: u16 = 0,
    /// Physical packed rows (`uniform_width` when padded, `width` when ragged).
    stride: u16 = 0,
    _pad: u32 = 0,
};

/// `slots` are the first places of the caller's `out_slots`. One step can have several groups packed at the same time,
/// so each group needs its own list until it is committed.
pub const PackedDraftBatch = struct {
    slots: []const PackedSlot = &.{},
    total_tokens: usize = 0,
    /// Non-zero when right-padded to a uniform rectangular width (`B * uniform_width`); `0` for ragged packing.
    uniform_width: u16 = 0,
};

pub const SlotKvOp = struct {
    slot_handle: Handle = Handle.invalid,
    kv_anchor_pos: u32 = 0,
    kv_new_pos: u32 = 0,
    /// Speculative KV end before rewind (`kv_anchor_pos + physical packed stride`).
    kv_rewind_from: u32 = 0,
    /// Post-commit KV length after truncation (`kv_new_pos`).
    kv_rewind_to: u32 = 0,
    /// Number of accepted draft tokens committed to KV (`n_commit - 1` when `n_commit > 0`;
    /// on a final `max_new_tokens`-capped round, counts drafts committed to KV, matching controller
    /// `ext.total_accepted_drafts`).
    accepted_drafts: u16 = 0,
    emitted_len: u16 = 0,
    kv_compact_needed: bool = false,
    finished: bool = false,
    compact_src_rows: [MAX_TREE_NODES]u16 = @splat(0),
    compact_len: u16 = 0,
    /// Conditioning sliding-window metadata populated by attached `DFlash2Controller` hook.
    cond_window_start: u32 = 0,
    cond_window_len: u32 = 0,
    cond_evicted_this_round: u32 = 0,
};

pub const BatchCommitSummary = struct {
    slot_count: usize = 0,
    total_accepted_drafts: usize = 0,
    total_emitted_tokens: usize = 0,
    finished_slots: usize = 0,
    slots_needing_compact: usize = 0,
};

/// Heap-owned pooled speculative coordinator managing up to `max_slots` concurrent decode slots.
/// Single owner of every slot's lifecycle state, generation, round token, `kv_pos`, and controller `ext`.
pub const BatchDraftPool = struct {
    allocator: std.mem.Allocator,
    max_slots: u16,
    slots: SlotTable(PoolSlot) = .{},
    borrow_count: u32 = 0,
    closed: bool = false,
    controllers: [3]?ControllerHooks = @splat(null),

    pub fn create(allocator: std.mem.Allocator, max_slots: u16) DrafterError!*BatchDraftPool {
        if (max_slots == 0 or max_slots > MAX_POOL_SLOTS) return DrafterError.InvalidConfig;
        const pool = allocator.create(BatchDraftPool) catch return DrafterError.OutOfMemory;
        pool.* = .{
            .allocator = allocator,
            .max_slots = max_slots,
        };
        return pool;
    }

    /// Destroy the pool and free its `SlotTable`.
    /// Destroying while a controller still borrows the pool is a programming error: panics in
    /// safe builds and avoids freeing live borrowed memory in release builds.
    pub fn destroy(self: *BatchDraftPool) void {
        if (self.borrow_count > 0) {
            if (std.debug.runtime_safety) {
                @panic("BatchDraftPool.destroy called while a controller still borrows the pool");
            }
            self.closed = true;
            return;
        }
        self.closed = true;
        const a = self.allocator;
        self.slots.deinit(a);
        a.destroy(self);
    }

    pub fn attachController(self: *BatchDraftPool, kind: DrafterKind, hooks: ControllerHooks) DrafterError!void {
        if (self.closed) return DrafterError.InvalidState;
        const idx = @intFromEnum(kind);
        if (self.controllers[idx] != null) return DrafterError.InvalidState;
        self.borrow_count += 1;
        self.controllers[idx] = hooks;
    }

    pub fn detachController(self: *BatchDraftPool, kind: DrafterKind) void {
        const idx = @intFromEnum(kind);
        if (self.controllers[idx] != null) {
            self.controllers[idx] = null;
            std.debug.assert(self.borrow_count > 0);
            self.borrow_count -= 1;
        }
    }

    /// End every live slot's generation without zeroing table generations, so no pre-reset
    /// handle can ever become valid again.
    pub fn reset(self: *BatchDraftPool) void {
        if (self.closed) return;
        var it = self.slots.liveIterator();
        while (it.next()) |entry| {
            _ = self.slots.retire(entry.handle);
        }
    }

    pub fn activeCount(self: *const BatchDraftPool) u16 {
        if (self.closed) return 0;
        var c: u16 = 0;
        var it = self.slots.liveIterator();
        while (it.next()) |entry| {
            if (entry.value.state == .ready or entry.value.state == .@"packed") {
                c += 1;
            }
        }
        return c;
    }

    /// Register a new slot in `.ready` state and return its generation-tagged `Handle`.
    /// Requires an attached controller for `.dflash2` and `.mtp` (`.ngram` needs none).
    pub fn registerSlot(
        self: *BatchDraftPool,
        initial_kv_pos: u32,
        max_new_tokens: u32,
        anchor_token: i32,
        drafter_kind: DrafterKind,
    ) DrafterError!Handle {
        if (self.closed) return DrafterError.InvalidState;
        if (self.slots.live_count >= self.max_slots) return DrafterError.PoolFull;

        const ext: SlotExt = switch (drafter_kind) {
            .ngram => .{ .ngram = {} },
            .dflash2, .mtp => blk: {
                const hooks = self.controllers[@intFromEnum(drafter_kind)] orelse return DrafterError.InvalidState;
                break :blk hooks.initExt(hooks.ctx, initial_kv_pos, anchor_token);
            },
        };

        return self.slots.acquire(self.allocator, .{
            .state = .ready,
            .round_issuer = .{},
            .active_round = 0,
            .kv_pos = initial_kv_pos,
            .max_new_tokens = max_new_tokens,
            .emitted_total = 0,
            .anchor_token = anchor_token,
            .drafter_kind = drafter_kind,
            .pending_width = 0,
            .pending_stride = 0,
            .last_accepted_drafts = 0,
            .ext = ext,
        }) catch return DrafterError.OutOfMemory;
    }

    /// Remove a live slot (legal in `.ready`, `.packed`, or `.finished`), ending its generation.
    pub fn removeSlot(self: *BatchDraftPool, handle: Handle) DrafterError!void {
        if (self.closed) return DrafterError.InvalidState;
        if (!self.slots.retire(handle)) return DrafterError.StaleSlot;
    }

    pub fn slotState(self: *const BatchDraftPool, handle: Handle) ?*const PoolSlot {
        if (self.closed) return null;
        return self.slots.resolve(handle);
    }

    /// Validate that `handle` is live, `.ready`, and matches `expected_kind` before a controller drafts.
    pub fn beginDraft(self: *BatchDraftPool, handle: Handle, expected_kind: DrafterKind) DrafterError!*PoolSlot {
        if (self.closed) return DrafterError.InvalidState;
        const s = self.slots.resolve(handle) orelse return DrafterError.StaleSlot;
        if (s.state != .ready or s.drafter_kind != expected_kind) return DrafterError.InvalidState;
        return s;
    }

    /// Validate-then-mutate pack of active `.ready` slots' draft trees into one contiguous
    /// verification batch, described in `out_slots`. Refuses closed pools, stale, duplicate, non-ready,
    /// anchor-mismatched, or round-exhausted slots with zero mutations to any slot and to `out_slots`.
    pub fn packTrees(
        self: *BatchDraftPool,
        slot_handles: []const Handle,
        trees: []const *const tree_mod.TreeDraft,
        pad_uniform: bool,
        out_tokens: []i32,
        out_positions: []i32,
        out_parents: ?[]i32,
        out_slots: []PackedSlot,
    ) DrafterError!PackedDraftBatch {
        if (self.closed) return DrafterError.InvalidState;
        if (slot_handles.len != trees.len or slot_handles.len > self.max_slots) return DrafterError.InvalidShape;
        if (out_slots.len < slot_handles.len) return DrafterError.BufferTooSmall;

        // ── Phase 1: Pure validation (zero mutations) ────────────────────────
        var max_w: u16 = 0;
        var sum_w: usize = 0;
        for (trees) |t| {
            if (t.len == 0) return DrafterError.InvalidShape;
            if (t.len > max_w) max_w = t.len;
            sum_w += t.len;
        }

        const total_needed = if (pad_uniform) slot_handles.len * @as(usize, max_w) else sum_w;
        if (out_tokens.len < total_needed or out_positions.len < total_needed) return DrafterError.BufferTooSmall;
        if (out_parents) |op| {
            if (op.len < total_needed) return DrafterError.BufferTooSmall;
        }

        for (slot_handles, trees, 0..) |h, t, i| {
            for (slot_handles[0..i]) |prev| {
                if (Handle.eql(prev, h)) return DrafterError.InvalidState;
            }
            const s = self.slots.resolve(h) orelse return DrafterError.StaleSlot;
            if (s.state != .ready) return DrafterError.InvalidState;
            if (s.round_issuer.exhausted) return DrafterError.InvalidState;
            if (t.nodes[0].token_id != s.anchor_token) return DrafterError.InvalidState;
            const base_pos = std.math.cast(i32, s.kv_pos) orelse return DrafterError.InvalidShape;
            _ = std.math.add(i32, base_pos, @as(i32, t.max_depth)) catch return DrafterError.InvalidShape;
            for (t.nodes[0..t.len]) |nd| {
                _ = std.math.add(i32, base_pos, @as(i32, nd.depth)) catch return DrafterError.InvalidShape;
            }
        }

        // ── Phase 2: Commit mutations (cannot fail) ──────────────────────────
        const batch: PackedDraftBatch = .{
            .slots = out_slots[0..slot_handles.len],
            .total_tokens = total_needed,
            .uniform_width = if (pad_uniform) max_w else 0,
        };

        var cursor: usize = 0;
        for (slot_handles, trees, out_slots[0..slot_handles.len]) |h, t, *out| {
            const s = self.slots.resolve(h).?; // phase 1 found it
            const n: usize = t.len;
            const stride: usize = if (pad_uniform) @as(usize, max_w) else n;
            const round = s.round_issuer.next() catch unreachable;

            out.* = .{
                .slot_handle = h,
                .round = round,
                .offset = @intCast(cursor),
                .width = t.len,
                .stride = @intCast(stride),
            };

            const base_pos: i32 = @intCast(s.kv_pos);
            _ = t.fillTokenAndPositions(
                base_pos,
                out_tokens[cursor .. cursor + n],
                out_positions[cursor .. cursor + n],
            ) catch unreachable;

            if (out_parents) |op| {
                for (0..n) |j| {
                    op[cursor + j] = if (t.nodes[j].parent) |p| @as(i32, p) else -1;
                }
            }

            if (pad_uniform and n < stride) {
                const pad_tok = t.nodes[0].token_id;
                const pad_pos = base_pos + @as(i32, t.max_depth);
                for (n..stride) |j| {
                    out_tokens[cursor + j] = pad_tok;
                    out_positions[cursor + j] = pad_pos;
                    if (out_parents) |op| op[cursor + j] = 0;
                }
            }

            s.state = .@"packed";
            s.active_round = round;
            s.pending_width = t.len;
            s.pending_stride = @intCast(stride);
            cursor += stride;
        }

        return batch;
    }

    /// Exit `.packed(round)` back to `.ready` without advancing `kv_pos` or `ext` (used when
    /// a verify forward fails before commit). Refuses closed pools, stale handles, non-packed
    /// slots, or mismatched rounds.
    pub fn abort(self: *BatchDraftPool, handle: Handle, round: u32) DrafterError!void {
        if (self.closed) return DrafterError.InvalidState;
        const s = self.slots.resolve(handle) orelse return DrafterError.StaleSlot;
        if (s.state != .@"packed" or round == 0 or s.active_round != round) return DrafterError.InvalidState;
        s.state = .ready;
        s.pending_width = 0;
        s.pending_stride = 0;
    }

    fn validateVerifyResult(s: *const PoolSlot, vr: *const verify_mod.VerifyResult) DrafterError!void {
        if (vr.emitted_len == 0 or vr.emitted_len > MAX_TREE_NODES) return DrafterError.InvalidShape;
        if (vr.accepted_nodes_len == 0 or vr.accepted_nodes_len > MAX_TREE_NODES) return DrafterError.InvalidShape;
        if (vr.emitted_len != vr.accepted_nodes_len) return DrafterError.InvalidShape;
        if (vr.accepted_nodes_len > s.pending_width) return DrafterError.InvalidShape;
        if (vr.accepted_nodes[0] != 0) return DrafterError.InvalidShape;
        for (1..vr.accepted_nodes_len) |j| {
            const idx = vr.accepted_nodes[j];
            if (idx <= vr.accepted_nodes[j - 1] or idx >= s.pending_width) {
                return DrafterError.InvalidShape;
            }
        }
    }

    fn applyValidatedCommit(
        self: *BatchDraftPool,
        handle: Handle,
        s: *PoolSlot,
        vr: *const verify_mod.VerifyResult,
    ) SlotKvOp {
        const kv_anchor = s.kv_pos;
        const emitted_raw: u32 = @intCast(vr.emitted_len);
        const emitted_capped: u32 = if (s.max_new_tokens > 0)
            @min(emitted_raw, s.max_new_tokens -| s.emitted_total)
        else
            emitted_raw;

        const n_commit_raw: u32 = @intCast(vr.kvCommitLen());
        const n_commit: u32 = if (s.max_new_tokens > 0 and emitted_capped < emitted_raw)
            @min(n_commit_raw, emitted_capped)
        else
            n_commit_raw;
        const accepted_drafts_capped: u16 = if (n_commit > 0) @intCast(n_commit - 1) else 0;
        const pending: u32 = s.pending_stride;
        const kv_new = kv_anchor + n_commit;

        const next_anchor: i32 = if (emitted_capped == 0)
            s.anchor_token
        else if (emitted_capped < emitted_raw)
            vr.emitted_tokens[emitted_capped - 1]
        else
            vr.bonus_token;

        var compact_needed = false;
        for (0..n_commit) |j| {
            if (vr.accepted_nodes[j] != @as(u16, @intCast(j))) {
                compact_needed = true;
                break;
            }
        }

        s.kv_pos = kv_new;
        s.emitted_total += emitted_capped;
        s.anchor_token = next_anchor;
        s.pending_width = 0;
        s.pending_stride = 0;
        s.last_accepted_drafts = accepted_drafts_capped;
        const is_finished = vr.stopped_on_eos or (s.max_new_tokens > 0 and s.emitted_total >= s.max_new_tokens);
        s.state = if (is_finished) .finished else .ready;

        var op: SlotKvOp = .{
            .slot_handle = handle,
            .kv_anchor_pos = kv_anchor,
            .kv_new_pos = kv_new,
            .kv_rewind_from = kv_anchor + pending,
            .kv_rewind_to = kv_new,
            .accepted_drafts = accepted_drafts_capped,
            .emitted_len = @intCast(emitted_capped),
            .kv_compact_needed = compact_needed,
            .finished = is_finished,
            .compact_len = @intCast(n_commit),
        };
        for (0..n_commit) |j| {
            op.compact_src_rows[j] = vr.accepted_nodes[j];
        }

        if (self.controllers[@intFromEnum(s.drafter_kind)]) |hooks| {
            hooks.commitExt(hooks.ctx, s, vr, n_commit, &op);
        }
        return op;
    }

    /// Single commit entry point for one verified slot. Validates closed pool, handle generation,
    /// `.packed` state, exact round token, and `VerifyResult` shape before mutating `kv_pos`,
    /// `state`, and controller `ext`.
    pub fn commitSingleSlot(
        self: *BatchDraftPool,
        handle: Handle,
        round: u32,
        vr: *const verify_mod.VerifyResult,
    ) DrafterError!SlotKvOp {
        if (self.closed) return DrafterError.InvalidState;
        const s = self.slots.resolve(handle) orelse return DrafterError.StaleSlot;
        if (s.state != .@"packed" or round == 0 or s.active_round != round) return DrafterError.InvalidState;
        try validateVerifyResult(s, vr);
        return self.applyValidatedCommit(handle, s, vr);
    }

    /// The entry for `handle`. It is usually at place `i`, but the order does not matter (D07).
    fn findVerified(slots: []const verify_mod.VerifiedSlot, i: usize, handle: Handle) ?*const verify_mod.VerifiedSlot {
        if (Handle.eql(slots[i].slot_handle, handle)) return &slots[i];
        for (slots) |*v| {
            if (Handle.eql(v.slot_handle, handle)) return v;
        }
        return null;
    }

    /// Validate-then-mutate batch commit: pairs each `verify_res` entry to its `packed_batch`
    /// slot by `(Handle, round)`, validates every slot and `VerifyResult` first (zero partial
    /// mutation on failure), and commits all slots into `out_kv_ops` in `packed_batch` order.
    /// If any slot was removed via `removeSlot` between pack and commit, the entire batch fails
    /// with `DrafterError.StaleSlot` and the remaining live slots stay `.packed` so the caller
    /// can commit them individually via `commitSingleSlot`.
    pub fn unpackAndCommit(
        self: *BatchDraftPool,
        packed_batch: *const PackedDraftBatch,
        verify_res: *const verify_mod.BatchVerifyResult,
        out_kv_ops: []SlotKvOp,
    ) DrafterError!BatchCommitSummary {
        if (self.closed) return DrafterError.InvalidState;
        const slots = packed_batch.slots;
        if (slots.len != verify_res.slots.len) return DrafterError.InvalidShape;
        if (out_kv_ops.len < slots.len) return DrafterError.BufferTooSmall;

        // ── Phase 1: Pure validation & handle/round matching ─────────────────
        // The packed handles differ from each other and there are as many results, so each result has one packed slot.
        for (slots, 0..) |p, i| {
            for (slots[0..i]) |prev| {
                if (Handle.eql(prev.slot_handle, p.slot_handle)) return DrafterError.InvalidState;
            }

            const v = findVerified(verify_res.slots, i, p.slot_handle) orelse return DrafterError.InvalidState;
            if (v.round != p.round) return DrafterError.InvalidState;

            const s = self.slots.resolve(p.slot_handle) orelse return DrafterError.StaleSlot;
            if (s.state != .@"packed" or p.round == 0 or s.active_round != p.round) {
                return DrafterError.InvalidState;
            }
            try validateVerifyResult(s, &v.result);
        }

        // ── Phase 2: Commit all validated slots (cannot fail) ────────────────
        var summary: BatchCommitSummary = .{
            .slot_count = slots.len,
        };
        for (slots, 0..) |p, i| {
            // Phase 1 found both.
            const op = self.applyValidatedCommit(
                p.slot_handle,
                self.slots.resolve(p.slot_handle).?,
                &findVerified(verify_res.slots, i, p.slot_handle).?.result,
            );
            out_kv_ops[i] = op;
            summary.total_accepted_drafts += op.accepted_drafts;
            summary.total_emitted_tokens += op.emitted_len;
            if (op.finished) summary.finished_slots += 1;
            if (op.kv_compact_needed) summary.slots_needing_compact += 1;
        }
        return summary;
    }
};
