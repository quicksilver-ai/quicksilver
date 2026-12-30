// SPDX-License-Identifier: Apache-2.0

//! Single-owner per-request speculative decoding session (`RoundSession`) for `quickdraft`.
//!
//! Unifies the host round-state invariants from `mlx-serve` (`sdk/spec/rounds.zig`,
//! `engines/mlx/spec/dspark.zig`, `engines/mlx/plugin_driver.zig`) into one pure-Zig state
//! machine so standalone model engines (`qwen4`, `ds41`, and future runners) own only GPU
//! forward/draft/commit execution:
//! - Single token-count invariant: `completion_tokens` counts committed tokens before the
//!   pending `anchor` token; `streamed == completion_tokens + 1` on every active round after `t1`.
//! - Three-state `Policy` union (`.unconditional_draft`, `.controlled`, `.plain_only`).
//! - `roundBudget()` enforces both `capAcceptedForTokenBudget` and `context_window -| pos -| 1`.
//! - `staysPlain()` runs before `planRound()` using committed-only `lookup.tailAgreement()` and
//!   uncapped `ctl.drafted(native_block).rows == 1`.
//! - `commitPlain` / `commitSpec` clamp sink emission to `max_tokens -| streamed` BEFORE scanning
//!   EOS so an out-of-budget trailing EOS never leaks as `.stop`.
//! - `RoundPlan` is the sole authority for both solo and grouped execution (never bypassed).

const std = @import("std");
const lifecycle = @import("qslifecycle");
const tree_mod = @import("tree.zig");
const verify_mod = @import("verify.zig");
const lookup_mod = @import("lookup.zig");
const rounds_mod = @import("rounds.zig");

pub const SessionError = error{
    OutOfMemory,
    InvalidConfig,
    InvalidState,
    InvalidShape,
    UnsupportedDraftShape,
};

pub const SpecArm = enum {
    off,
    greedy,
    stochastic,
};

/// Pure-data request sampling profile for `selectArm` (exact parity with `mlx-serve` `dsparkArmFor`).
pub const SamplingProfile = struct {
    temperature: f32 = 0.0,
    top_k: u32 = 0,
    /// True when repeat, presence, or frequency penalties are active.
    penalized: bool = false,
    /// True when a grammar / structured-output constraint is active.
    has_constraint: bool = false,
    /// Non-zero when top-logprobs are requested.
    logprobs_n: u32 = 0,
    /// Optional separate temperature used during a thinking phase.
    /// Callers MUST set this only when a thinking-phase bound (`think_bound`) is active.
    thinking_temperature: ?f32 = null,

    /// Decide whether speculative decoding is off, greedy, or stochastic.
    pub fn selectArm(self: SamplingProfile) SpecArm {
        if (self.penalized or self.has_constraint or self.logprobs_n > 0) return .off;
        if (!std.math.isFinite(self.temperature)) return .off;
        if (self.thinking_temperature) |tt| {
            if (!std.math.isFinite(tt)) return .off;
            if (self.top_k != 1 and lifecycle.isGreedyTemperature(self.temperature) != lifecycle.isGreedyTemperature(tt)) return .off;
        }
        return if (lifecycle.isGreedyTemperature(self.temperature) or self.top_k == 1) .greedy else .stochastic;
    }
};

/// Three-state round-selection policy.
pub const SessionPolicy = union(enum) {
    /// Draft every round even without a calibrated ladder (`round_ms = &.{}`).
    unconditional_draft,
    /// Calibrated startup ladder + per-request conditional acceptance + copy-ahead stats.
    controlled: rounds_mod.RoundController,
    /// No ladder and not unconditional: always stays plain.
    plain_only,
};

pub const FinishReason = enum {
    none,
    stop,
    length,
    context_limit,
};

/// Prompt-copy matching and gating rule for `.controlled` `RoundSession` instances.
pub const CopyRule = enum {
    /// Default (preserves C ABI & whole-block drafter behavior unchanged): stateless `matchBest`
    /// with `STRONG_SUFFIX = 16`, `RoundController.choose` (`CopyStats`), and `tailAgreement() >= STRONG_SUFFIX`.
    copy_stats,
    /// `mlx-serve` `mtp_lookup.zig` rule (opt-in for MTP drafters): `Passage` rename tracking via
    /// `copyAfter`, `MIN_SUFFIX = 8` (or configured `copy_min_suffix`), decoupled `copy_max_drafts`
    /// clamped to finite timed `ladder.copies` slots, and `lookup.gate()` (`lookup_ema` vs `mtp_ema`
    /// with `streak` escalation).
    mtp_lookup,
};

/// Shape of `.draft` rounds planned under `CopyRule.mtp_lookup`.
pub const DraftShape = enum {
    /// Default: variable-length linear chain (e.g. MTP), whose draft width is chosen by
    /// `RoundController.drafted(block_cap)` (`RoundAcceptance`).
    chain,
    /// Whole-block tree drafter (e.g. DFlash2): `.draft` keeps the full tree width allowed by
    /// `ladder.block`, `block_cap`, and `depth_bounds` without linear `RoundAcceptance` shrinking
    /// or disabling drafting, while `.copy` gating compares against `ladder.drafts[width]`.
    /// Valid only with `CopyRule.mtp_lookup`; refused by name (`UnsupportedDraftShape`) otherwise.
    tree,
};

/// Authoritative per-round execution plan emitted by `RoundSession.planRound()`.
pub const RoundPlan = union(enum) {
    plain,
    copy: struct {
        drafts: u32,
        suffix: u32,
        tree: tree_mod.TreeDraft,
    },
    draft: struct {
        cap: u32,
        round_ms: []const f32,
    },

    pub fn isCopy(self: *const RoundPlan) bool {
        return self.* == .copy;
    }
};

/// Deterministic sink emission & termination plan returned by `commitPlain` / `commitSpec`.
pub const SinkCommitPlan = struct {
    emitted_tokens: [tree_mod.MAX_TREE_NODES]i32 = @splat(0),
    emitted_len: usize = 0,
    committed_count: u32 = 0,
    accepted_drafts: u32 = 0,
    next_anchor: i32 = 0,
    finish_reason: FinishReason = .none,
    hit_eos: bool = false,

    pub fn emittedTokens(self: *const SinkCommitPlan) []const i32 {
        return self.emitted_tokens[0..self.emitted_len];
    }
};

pub const RoundSessionConfig = struct {
    /// Committed prompt length (KV position before `t1` is forwarded).
    prompt_len: u32,
    /// Maximum completion tokens requested (`0` finishes immediately with `.length`).
    max_tokens: u32,
    /// Hard model context window (`pos + 1 + drafts <= context_window`).
    context_window: u32,
    /// Raw model drafter block size including anchor (e.g., `8` for DFlash2 -> `native_block = 7`).
    /// `0` or `1` means no model drafter (copy-ahead can still run if a ladder is provided).
    raw_block: u32 = 0,
    /// First token `t1` sampled from prompt prefill logits (pending anchor; NOT yet in KV).
    first_token: i32 = 0,
    /// EOS / stop token IDs checked on `first_token` and on every committed round.
    eos_tokens: []const i32 = &.{},
    sampling: SamplingProfile = .{},
    /// Default stays `.exact`; `.typical` and `.tokenv3` are opt-in.
    acceptance_mode: verify_mod.AcceptanceMode = .exact,
    /// Optional calibrated startup ladder (`null` + `!every_round` -> `.plain_only`).
    ladder: ?rounds_mod.RoundLadder = null,
    /// Force drafting every round even when `ladder == null`.
    every_round: bool = false,
    depth_bounds: rounds_mod.DepthBounds = .{},
    /// The draft choice takes the fewest drafts within this fraction of the best rate (`0 <= tie < 1`).
    /// `0` takes the best rate: for a model whose round times follow its served rounds.
    draft_tie: f32 = rounds_mod.ROW_TIE,
    lookup_cfg: lookup_mod.SuffixIndexConfig = .{},
    /// Prompt-copy rule (default `.copy_stats` keeps existing C ABI and whole-block drafters unchanged).
    copy_rule: CopyRule = .copy_stats,
    /// Shape of `.draft` rounds under `.mtp_lookup` (default `.chain`; `.tree` requires `.mtp_lookup`).
    draft_shape: DraftShape = .chain,
    /// Minimum suffix agreement for `.mtp_lookup` `.copy` rounds (`MIN_SUFFIX = 8`).
    /// Ignored under `.copy_stats`, which always requires `STRONG_SUFFIX = 16`.
    copy_min_suffix: u32 = lookup_mod.MIN_SUFFIX,
    /// Maximum copied drafts per `.mtp_lookup` `.copy` round, independent of `raw_block` / `native_block`.
    copy_max_drafts: u32 = lookup_mod.MAX_DRAFT_STRONG,
    /// Optional initial prompt tokens for suffix lookup / copy-ahead.
    prompt_tokens: []const u32 = &.{},
    /// Queue `prompt_tokens` lazily off the TTFT critical path when `true`.
    defer_prompt_index: bool = true,
};

/// Single-owner speculative round-control state machine for one decode request.
pub const RoundSession = struct {
    const PendingPlan = union(enum) {
        plain,
        copy: struct { drafts: u32, suffix: u32 },
        draft: struct { cap: u32 },
    };

    pos: u32,
    completion_tokens: u32,
    streamed: u32,
    max_tokens: u32,
    context_window: u32,
    native_block: u32,
    copy_rule: CopyRule,
    draft_shape: DraftShape,
    copy_min_suffix: u32,
    copy_max_drafts: u32,
    /// Online EMA of accepted drafts per `.copy` round (prior = `MAX_DRAFT`, matches `mlx-serve`).
    lookup_ema: f32 = @floatFromInt(lookup_mod.MAX_DRAFT),
    /// Online EMA of accepted drafts per `.draft` round (prior = `0`, matches `mlx-serve`).
    mtp_ema: f32 = 0.0,
    /// True when the latest `.copy` round accepted every drafted token (`streak` escalates to cap).
    lookup_streak: bool = false,
    anchor: i32,
    arm: SpecArm,
    acceptance_mode: verify_mod.AcceptanceMode,
    policy: SessionPolicy,
    depth_bounds: rounds_mod.DepthBounds,
    lookup: lookup_mod.SuffixIndex,
    pending_plan: ?PendingPlan = null,
    finished: bool,
    finish_reason: FinishReason,
    spec_rounds: u64 = 0,
    copy_rounds: u64 = 0,
    plain_rounds: u64 = 0,

    pub fn init(allocator: std.mem.Allocator, cfg: RoundSessionConfig) SessionError!RoundSession {
        cfg.depth_bounds.validate() catch return SessionError.InvalidConfig;
        if (cfg.draft_shape == .tree and cfg.copy_rule != .mtp_lookup) {
            return SessionError.UnsupportedDraftShape;
        }
        if (cfg.prompt_len > cfg.context_window) return SessionError.InvalidConfig;
        if (!(cfg.draft_tie >= 0 and cfg.draft_tie < 1)) return SessionError.InvalidConfig; // refuses NaN

        const arm = cfg.sampling.selectArm();
        const prior: f32 = if (arm == .greedy)
            rounds_mod.RoundAcceptance.GREEDY
        else
            rounds_mod.RoundAcceptance.SAMPLED;

        const policy: SessionPolicy = if (arm == .off)
            .plain_only
        else if (cfg.every_round)
            .unconditional_draft
        else if (cfg.ladder) |lad|
            .{ .controlled = .{ .ladder = lad, .acc = .{ .prior = prior }, .draft_tie = cfg.draft_tie } }
        else
            .plain_only;

        var idx = lookup_mod.SuffixIndex.initWithConfig(allocator, cfg.lookup_cfg);
        errdefer idx.deinit();
        // Only `.controlled` sessions ever query the suffix index; skip prompt indexing otherwise.
        if (policy == .controlled and cfg.prompt_tokens.len > 0) {
            if (cfg.defer_prompt_index) {
                idx.deferPrompt(cfg.prompt_tokens) catch return SessionError.OutOfMemory;
            } else {
                idx.extend(cfg.prompt_tokens) catch return SessionError.OutOfMemory;
            }
        }

        const native_block: u32 = @min(cfg.raw_block -| 1, rounds_mod.MAX_DRAFTS);
        const copy_max_drafts: u32 = @min(cfg.copy_max_drafts, rounds_mod.MAX_DRAFTS);

        var s: RoundSession = .{
            .pos = cfg.prompt_len,
            .completion_tokens = 0,
            .streamed = 0,
            .max_tokens = cfg.max_tokens,
            .context_window = cfg.context_window,
            .native_block = native_block,
            .copy_rule = cfg.copy_rule,
            .draft_shape = cfg.draft_shape,
            .copy_min_suffix = @max(cfg.copy_min_suffix, lookup_mod.NGRAM),
            .copy_max_drafts = copy_max_drafts,
            .anchor = cfg.first_token,
            .arm = arm,
            .acceptance_mode = cfg.acceptance_mode,
            .policy = policy,
            .depth_bounds = cfg.depth_bounds,
            .lookup = idx,
            .finished = false,
            .finish_reason = .none,
        };

        // Handle boundary terminations immediately on `t1` with zero throwaway forwards:
        if (cfg.max_tokens == 0) {
            s.finished = true;
            s.finish_reason = .length;
        } else if (isEos(cfg.first_token, cfg.eos_tokens)) {
            s.finished = true;
            s.finish_reason = .stop;
        } else {
            // `t1` is emitted to the client sink; `completion_tokens` remains 0 until `t1` is
            // forwarded into KV on the next round (`streamed == completion_tokens + 1`).
            s.streamed = 1;
            if (s.streamed >= s.max_tokens) {
                s.finished = true;
                s.finish_reason = .length;
            } else if (s.pos >= s.context_window) {
                s.finished = true;
                s.finish_reason = .context_limit;
            }
        }
        return s;
    }

    pub fn deinit(self: *RoundSession) void {
        self.lookup.deinit();
    }

    pub fn isActive(self: *const RoundSession) bool {
        return !self.finished and self.streamed < self.max_tokens and self.pos < self.context_window;
    }

    /// Clear any uncommitted plan returned by `planRound()` (e.g. if the caller aborts a
    /// speculative round before GPU execution and chooses to fall back to a plain step).
    pub fn clearPendingPlan(self: *RoundSession) void {
        self.pending_plan = null;
    }

    /// Maximum draft tokens allowed this round alongside the pending `anchor` token,
    /// respecting both remaining sink room (`max_tokens - streamed - 1` via
    /// `capAcceptedForTokenBudget`, avoiding a wasted verify row at the budget boundary)
    /// and `context_window` (`pos + 1 + drafts <= context_window`).
    pub fn roundBudget(self: *const RoundSession) u32 {
        if (!self.isActive()) return 0;
        const tok_budget = verify_mod.capAcceptedForTokenBudget(
            rounds_mod.MAX_DRAFTS,
            self.streamed,
            self.max_tokens,
        );
        const ctx_cap = self.context_window -| self.pos -| 1;
        return @min(tok_budget, ctx_cap);
    }

    /// Single owner of the next `.draft` width in `.tree` mode (bounded by `ladder_block`,
    /// `block_cap`, and `depth_bounds`). Shared identically by `staysPlain`, `lookup.gate`,
    /// and the returned `.draft` plan.
    fn treeDraftWidth(self: *const RoundSession, ladder_block: u32, block_cap: u32) u32 {
        const cap = @min(ladder_block, block_cap);
        if (cap == 0) return 0;
        return self.depth_bounds.plannerWidth(cap, cap);
    }

    /// True when the next step should stay on the plain serial path without querying the index.
    /// Under `.copy_stats`, checks `lookup.tailAgreement() >= STRONG_SUFFIX`; under `.mtp_lookup`,
    /// checks `lookup.copying() or lookup.tailAgreement() >= copy_min_suffix` (and in `.tree`
    /// mode stays active whenever `treeDraftWidth > 0`).
    pub fn staysPlain(self: *const RoundSession) bool {
        if (self.arm == .off or !self.isActive()) return true;
        const budget = self.roundBudget();
        if (budget == 0) return true;
        return switch (self.policy) {
            .plain_only => true,
            .unconditional_draft => self.native_block == 0,
            .controlled => |*ctl| blk: {
                switch (self.copy_rule) {
                    .copy_stats => {
                        if (self.lookup.tailAgreement() >= lookup_mod.STRONG_SUFFIX) break :blk false;
                    },
                    .mtp_lookup => {
                        if (self.copy_max_drafts > 0 and (self.lookup.copying() or self.lookup.tailAgreement() >= self.copy_min_suffix)) {
                            break :blk false;
                        }
                        if (self.draft_shape == .tree and self.treeDraftWidth(ctl.ladder.block, @min(self.native_block, budget)) > 0) {
                            break :blk false;
                        }
                    },
                }
                if (self.depth_bounds.pinned() != null and self.native_block > 0) break :blk false;
                break :blk ctl.drafted(self.native_block).rows == 1;
            },
        };
    }

    /// Effective acceptance rule for `plan` (copied context drafts ALWAYS stay `.exact`).
    pub fn effectiveAcceptanceMode(self: *const RoundSession, plan: *const RoundPlan) verify_mod.AcceptanceMode {
        return verify_mod.draftRule(self.acceptance_mode, plan.isCopy());
    }

    /// Choose the authoritative plan for the next round (`.plain`, `.copy`, or `.draft`).
    /// Flushes any deferred prompt before checking `tailAgreement` / `matchBest` on active spec requests.
    /// Records the returned plan on the session so `commitPlain` / `commitSpec` / `commitVerifyResult`
    /// enforce matching kind and draft bounds.
    pub fn planRound(self: *RoundSession) SessionError!RoundPlan {
        if (!self.isActive()) {
            self.pending_plan = null;
            return .plain;
        }
        const budget = self.roundBudget();
        if (self.arm == .off or budget == 0) {
            self.pending_plan = .plain;
            return .plain;
        }

        // Flush deferred prompt lazily once we enter speculative planning (off TTFT).
        if (self.policy == .controlled and self.lookup.hasDeferredPrompt()) {
            self.lookup.flushDeferredPrompt() catch return SessionError.OutOfMemory;
        }

        if (self.staysPlain()) {
            self.pending_plan = .plain;
            return .plain;
        }

        const plan: RoundPlan = switch (self.policy) {
            .plain_only => .plain,
            .unconditional_draft => blk: {
                const block_cap = @min(self.native_block, budget);
                const w = self.depth_bounds.plannerWidth(block_cap, block_cap);
                if (w == 0) break :blk .plain;
                break :blk .{ .draft = .{ .cap = w, .round_ms = &.{} } };
            },
            .controlled => |*ctl| blk: {
                const block_cap = @min(self.native_block, budget);
                switch (self.copy_rule) {
                    .copy_stats => {
                        const copy_cap = self.depth_bounds.lookupCap(@min(rounds_mod.MAX_DRAFTS, budget));
                        var suffix: u32 = 0;
                        var copy_slice: []const u32 = &.{};
                        if (copy_cap > 0) {
                            if (self.lookup.matchBest(@bitCast(self.anchor), copy_cap)) |m| {
                                if (m.suffix >= lookup_mod.STRONG_SUFFIX and m.draft.len > 0) {
                                    suffix = m.suffix;
                                    copy_slice = m.draft;
                                }
                            }
                        }

                        const chosen = ctl.choose(block_cap, suffix, @intCast(copy_slice.len));
                        switch (chosen.kind) {
                            .copy => {
                                const take: usize = @min(@as(usize, chosen.drafts), copy_slice.len);
                                if (take == 0) break :blk .plain;
                                var draft_i32: [rounds_mod.MAX_DRAFTS]i32 = undefined;
                                for (copy_slice[0..take], 0..) |tok, i| draft_i32[i] = @bitCast(tok);
                                const tree = tree_mod.TreeDraft.fromLinearDraft(self.anchor, draft_i32[0..take]) catch {
                                    return SessionError.InvalidShape;
                                };
                                break :blk .{ .copy = .{
                                    .drafts = @intCast(take),
                                    .suffix = suffix,
                                    .tree = tree,
                                } };
                            },
                            .draft => {
                                const w = self.depth_bounds.plannerWidth(chosen.drafts, block_cap);
                                if (w == 0) break :blk .plain;
                                break :blk .{ .draft = .{
                                    .cap = w,
                                    .round_ms = ctl.ladder.roundMs(),
                                } };
                            },
                            .plain => {
                                if (self.depth_bounds.pinned()) |pin| {
                                    const w = @min(pin, block_cap);
                                    if (w > 0) break :blk .{ .draft = .{
                                        .cap = w,
                                        .round_ms = ctl.ladder.roundMs(),
                                    } };
                                }
                                break :blk .plain;
                            },
                        }
                    },
                    .mtp_lookup => {
                        // Exact `mlx-serve` `mtp/chain.zig:341-354` inputs: `lookup_cap` is clamped only
                        // to what verify can run (`copy_max_drafts`), `budget` is passed as `remaining`,
                        // untimed `ladder.copies[k]` stay `null` so `lookup.gate` uses its `verifyCost`
                        // fit scaled by the measured unit, and `mtp_ema` starts at 0 with no fallback.
                        const lookup_cap = self.depth_bounds.lookupCap(@min(self.copy_max_drafts, lookup_mod.MAX_DRAFT_STRONG));
                        const found: ?lookup_mod.SuffixMatch = if (lookup_cap > 0)
                            self.lookup.copyAfter(@bitCast(self.anchor), lookup_cap, self.copy_min_suffix)
                        else
                            null;

                        const mtp_width: u32 = switch (self.draft_shape) {
                            .chain => width_blk: {
                                const drafted_choice = ctl.drafted(block_cap);
                                break :width_blk if (drafted_choice.rows > 1) drafted_choice.rows - 1 else 0;
                            },
                            .tree => self.treeDraftWidth(ctl.ladder.block, block_cap),
                        };
                        const mtp_ms: ?f32 = if (mtp_width > 0 and std.math.isFinite(ctl.ladder.drafts[mtp_width]) and ctl.ladder.drafts[mtp_width] > 0)
                            ctl.ladder.drafts[mtp_width]
                        else if (std.math.isFinite(ctl.ladder.plain) and ctl.ladder.plain > 0)
                            ctl.ladder.plain
                        else
                            null;
                        var costs: lookup_mod.LookupCosts = .{ .mtp_ms = mtp_ms };
                        for (1..lookup_cap + 1) |k| {
                            const ms = ctl.ladder.copies[k];
                            if (std.math.isFinite(ms) and ms > 0) costs.lookup_ms[k] = ms;
                        }
                        const gated_k = lookup_mod.gate(
                            found,
                            budget,
                            self.lookup_ema,
                            if (mtp_width > 0) self.mtp_ema else 0.0,
                            mtp_width,
                            self.lookup_streak,
                            costs,
                        );
                        if (gated_k > 0 and gated_k >= self.depth_bounds.floorFor(lookup_cap)) {
                            const f = found.?;
                            const take: usize = @min(@as(usize, gated_k), f.draft.len);
                            if (take > 0) {
                                var draft_i32: [rounds_mod.MAX_DRAFTS]i32 = undefined;
                                for (f.draft[0..take], 0..) |tok, i| draft_i32[i] = @bitCast(tok);
                                const tree = tree_mod.TreeDraft.fromLinearDraft(self.anchor, draft_i32[0..take]) catch {
                                    return SessionError.InvalidShape;
                                };
                                break :blk .{ .copy = .{
                                    .drafts = @intCast(take),
                                    .suffix = f.suffix,
                                    .tree = tree,
                                } };
                            }
                        }
                        switch (self.draft_shape) {
                            .tree => {
                                if (mtp_width > 0) break :blk .{ .draft = .{
                                    .cap = mtp_width,
                                    .round_ms = ctl.ladder.roundMs(),
                                } };
                                break :blk .plain;
                            },
                            .chain => {
                                if (mtp_width > 0) {
                                    const w = self.depth_bounds.plannerWidth(mtp_width, block_cap);
                                    if (w > 0) break :blk .{ .draft = .{
                                        .cap = w,
                                        .round_ms = ctl.ladder.roundMs(),
                                    } };
                                }
                                if (self.depth_bounds.pinned()) |pin| {
                                    const w = @min(pin, block_cap);
                                    if (w > 0) break :blk .{ .draft = .{
                                        .cap = w,
                                        .round_ms = ctl.ladder.roundMs(),
                                    } };
                                }
                                break :blk .plain;
                            },
                        }
                    },
                }
            },
        };

        self.pending_plan = switch (plan) {
            .plain => .plain,
            .copy => |cp| .{ .copy = .{ .drafts = cp.drafts, .suffix = cp.suffix } },
            .draft => |dr| .{ .draft = .{ .cap = dr.cap } },
        };
        return plan;
    }

    /// Commit a plain step that forwarded `self.anchor` and sampled `next_token`.
    /// Refuses if an uncommitted speculative plan (`.copy`/`.draft`) is pending (call
    /// `clearPendingPlan()` first to explicitly abort a speculative round).
    /// Indexes committed `self.anchor` (NOT `next_token`), calls `ctl.acc.idle()`, and clamps
    /// sink emission to `max_tokens -| streamed` before checking EOS.
    pub fn commitPlain(
        self: *RoundSession,
        next_token: i32,
        eos_tokens: []const i32,
    ) SessionError!SinkCommitPlan {
        if (self.finished or self.pos >= self.context_window) return SessionError.InvalidState;
        if (self.pending_plan) |pending| {
            if (pending != .plain) return SessionError.InvalidState;
        }
        if (self.policy == .controlled) {
            const anchor_u32 = [_]u32{@bitCast(self.anchor)};
            self.lookup.extend(&anchor_u32) catch return SessionError.OutOfMemory;
        }

        self.pending_plan = null;
        self.pos += 1;
        self.completion_tokens += 1;
        self.plain_rounds += 1;
        switch (self.policy) {
            .controlled => |*ctl| ctl.acc.idle(),
            else => {},
        }

        return self.finalizeSinkEmission(&.{}, next_token, 1, 0, eos_tokens);
    }

    /// Commit a speculative round (`.copy` or `.draft`) that committed `self.anchor` plus
    /// `accepted_tokens` (`k_commit = 1 + accepted_tokens.len`) and produced `next_token`.
    /// Enforces that `plan` matches the uncommitted plan issued by `planRound()`, that
    /// `accepted_tokens.len` and `verified_drafts` stay within the plan's `drafts`/`cap`, and
    /// that `pos + k_commit <= context_window` before mutating session state.
    pub fn commitSpec(
        self: *RoundSession,
        plan: *const RoundPlan,
        accepted_tokens: []const i32,
        next_token: i32,
        verified_drafts: u32,
        eos_tokens: []const i32,
    ) SessionError!SinkCommitPlan {
        if (self.finished) return SessionError.InvalidState;
        if (plan.* == .plain) return SessionError.InvalidState;
        if (accepted_tokens.len + 1 > tree_mod.MAX_TREE_NODES) return SessionError.InvalidShape;

        const pending = self.pending_plan orelse return SessionError.InvalidState;
        const plan_limit: u32 = switch (pending) {
            .plain => return SessionError.InvalidState,
            .copy => |pcp| blk: {
                if (plan.* != .copy) return SessionError.InvalidState;
                if (plan.copy.drafts != pcp.drafts or plan.copy.suffix != pcp.suffix) {
                    return SessionError.InvalidState;
                }
                break :blk pcp.drafts;
            },
            .draft => |pdr| blk: {
                if (plan.* != .draft) return SessionError.InvalidState;
                if (plan.draft.cap != pdr.cap) return SessionError.InvalidState;
                break :blk pdr.cap;
            },
        };

        const acc: u32 = @intCast(accepted_tokens.len);
        if (acc > plan_limit or verified_drafts > plan_limit) return SessionError.InvalidShape;
        const k_commit: u32 = 1 + acc;
        if (self.pos + k_commit > self.context_window) return SessionError.InvalidShape;

        // Index only committed tokens (`[anchor] ++ accepted_tokens`), never `next_token`,
        // and only when the policy can read the index (`.controlled`).
        if (self.policy == .controlled) {
            var committed_u32: [tree_mod.MAX_TREE_NODES]u32 = undefined;
            committed_u32[0] = @bitCast(self.anchor);
            for (accepted_tokens, 0..) |tok, i| committed_u32[1 + i] = @bitCast(tok);
            self.lookup.extend(committed_u32[0..k_commit]) catch return SessionError.OutOfMemory;
        }

        self.pending_plan = null;
        self.pos += k_commit;
        self.completion_tokens += k_commit;
        self.spec_rounds += 1;

        switch (plan.*) {
            .copy => |cp| {
                self.copy_rounds += 1;
                if (verified_drafts > 0) {
                    self.lookup_streak = (acc == verified_drafts);
                    self.lookup_ema = lookup_mod.emaStep(self.lookup_ema, acc);
                }
                switch (self.policy) {
                    .controlled => |*ctl| {
                        if (verified_drafts > 0) ctl.copy.observe(cp.suffix, verified_drafts, acc);
                    },
                    else => {},
                }
            },
            .draft => {
                self.mtp_ema = lookup_mod.emaStep(self.mtp_ema, acc);
                self.lookup_ema = lookup_mod.driftStep(self.lookup_ema);
                switch (self.policy) {
                    .controlled => |*ctl| {
                        if (self.draft_shape == .chain) {
                            ctl.acc.observe(@max(verified_drafts, 1), acc);
                        }
                    },
                    else => {},
                }
            },
            .plain => unreachable,
        }

        return self.finalizeSinkEmission(accepted_tokens, next_token, k_commit, acc, eos_tokens);
    }

    /// Convenience wrapper committing a `quickdraft.VerifyResult` directly against `plan`.
    pub fn commitVerifyResult(
        self: *RoundSession,
        plan: *const RoundPlan,
        vr: *const verify_mod.VerifyResult,
        verified_drafts: u32,
        eos_tokens: []const i32,
    ) SessionError!SinkCommitPlan {
        if (vr.emitted_len == 0 or vr.emitted_len != vr.accepted_nodes_len) {
            return SessionError.InvalidShape;
        }
        const acc = vr.draftAcceptedCount();
        return self.commitSpec(
            plan,
            vr.emitted_tokens[0..acc],
            vr.bonus_token,
            verified_drafts,
            eos_tokens,
        );
    }

    fn finalizeSinkEmission(
        self: *RoundSession,
        accepted_tokens: []const i32,
        next_token: i32,
        k_commit: u32,
        acc: u32,
        eos_tokens: []const i32,
    ) SinkCommitPlan {
        var out: SinkCommitPlan = .{
            .committed_count = k_commit,
            .accepted_drafts = acc,
            .next_anchor = next_token,
        };

        // Clamp total candidate emission `[accepted_tokens..., next_token]` to remaining sink
        // room BEFORE scanning EOS so an out-of-budget `next_token == EOS` ends `.length`.
        const room: usize = self.max_tokens -| self.streamed;
        const total_candidates: usize = accepted_tokens.len + 1;
        const limit: usize = @min(room, total_candidates);

        var emitted: usize = 0;
        var hit_eos = false;
        for (0..limit) |i| {
            const tok = if (i < accepted_tokens.len) accepted_tokens[i] else next_token;
            if (isEos(tok, eos_tokens)) {
                hit_eos = true;
                break;
            }
            out.emitted_tokens[emitted] = tok;
            emitted += 1;
        }

        out.emitted_len = emitted;
        out.hit_eos = hit_eos;
        self.streamed += @intCast(emitted);
        self.anchor = next_token;

        if (hit_eos) {
            self.finished = true;
            self.finish_reason = .stop;
        } else if (self.streamed >= self.max_tokens) {
            self.finished = true;
            self.finish_reason = .length;
        } else if (self.pos >= self.context_window) {
            self.finished = true;
            self.finish_reason = .context_limit;
        }
        out.finish_reason = self.finish_reason;
        return out;
    }

    fn isEos(tok: i32, eos_tokens: []const i32) bool {
        for (eos_tokens) |e| {
            if (tok == e) return true;
        }
        return false;
    }
};
