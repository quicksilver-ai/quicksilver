// SPDX-License-Identifier: Apache-2.0

//! Pinned C ABI v5 for `quickdraft` (`libquickdraft`).
//!
//! Exports deterministic `extern struct` layouts and `callconv(.c)` entrypoints routed through
//! `cabi_error.Slot` so failing calls always leave a non-empty diagnostic readable via
//! `qd_last_error()`, and succeeding calls clear it:
//! - `qd_last_error`, `qd_version`, `qd_abi_version`, `qd_check_abi`, `qd_version_string`
//! - `qd_tree_*` (512-node speculative tree builder, causal masks, paths)
//! - `qd_verify_*` (target-match greedy/sample-and-compare, full-vocab SpecInfer with `QdProposalKind`, Philox PRNG)
//! - `qd_planner_*` (EV width optimizer, IRLS VerifyBudget, StepCosts, Splash-Tree allocator, Handle-keyed stats)
//! - `qd_ngram_*` (variable-order suffix prompt-lookup handle backed by `SuffixIndex.lookupTail`)
//! - `qd_batch_pool_*` (generation-tagged handle + round pack/commit/abort/KV-rewind coordinator)

const std = @import("std");
const cabi_error = @import("cabi_error");
const lifecycle = @import("qslifecycle");
const tree_mod = @import("tree.zig");
const verify_mod = @import("verify.zig");
const planner_mod = @import("planner.zig");
const drafters_mod = @import("drafters.zig");
const lookup_mod = @import("lookup.zig");
const rounds_mod = @import("rounds.zig");
const session_mod = @import("session.zig");

const Handle = lifecycle.Handle;

const QuickdraftErrorTag = struct {};
const Err = cabi_error.Slot(QuickdraftErrorTag, 1024);

pub const QD_ABI_VERSION: u32 = 5;
pub const QD_VERSION_PACKED: u32 = (0 << 16) | (5 << 8) | 0; // 0.5.0
pub const QD_VERSION_STR: [:0]const u8 = "0.5.0";

/// `max_emit` for "no limit". 0 means that no token is left, and the verify calls refuse it.
pub const QD_EMIT_NO_LIMIT: usize = std.math.maxInt(usize);

pub const QD_PROPOSAL_POINT_MASS: u32 = @backingInt(verify_mod.ProposalKind.point_mass);
pub const QD_PROPOSAL_Q_ROWS: u32 = @backingInt(verify_mod.ProposalKind.q_rows);

pub const QD_ACCEPT_EXACT: u8 = 0;
pub const QD_ACCEPT_TYPICAL: u8 = 1;
pub const QD_ACCEPT_TOKENV3: u8 = 2;

pub const QD_ROUND_PLAN_PLAIN: u8 = 0;
pub const QD_ROUND_PLAN_COPY: u8 = 1;
pub const QD_ROUND_PLAN_DRAFT: u8 = 2;

pub const QD_FINISH_NONE: u8 = 0;
pub const QD_FINISH_STOP: u8 = 1;
pub const QD_FINISH_LENGTH: u8 = 2;
pub const QD_FINISH_CONTEXT_LIMIT: u8 = 3;

pub const QD_HANDLE_INVALID: u64 = Handle.invalid.toU64();

pub const QD_OK: c_int = 0;
pub const QD_ERR_INVALID_ARG: c_int = -1;
pub const QD_ERR_FULL: c_int = -2;
pub const QD_ERR_INVALID_SHAPE: c_int = -3;
pub const QD_ERR_EMPTY: c_int = -4;
pub const QD_ERR_ALLOC: c_int = -5;
pub const QD_ERR_NOT_FOUND: c_int = -6;
pub const QD_ERR_INVALID_TREE: c_int = -7;
pub const QD_ERR_INVALID_STATE: c_int = -8;
pub const QD_ERR_STALE_SLOT: c_int = -9;

pub const exported_symbols: []const []const u8 = &.{
    "qd_last_error",
    "qd_version",
    "qd_abi_version",
    "qd_check_abi",
    "qd_version_string",
    "qd_tree_create",
    "qd_tree_destroy",
    "qd_tree_reset",
    "qd_tree_add_child",
    "qd_tree_from_linear",
    "qd_tree_from_parents",
    "qd_tree_len",
    "qd_tree_max_depth",
    "qd_tree_fill_tokens_positions",
    "qd_tree_build_mask_u8",
    "qd_tree_build_mask_bitset",
    "qd_tree_extract_path",
    "qd_tree_is_linear_chain",
    "qd_tree_fill_gdn_table",
    "qd_tree_fill_caps",
    "qd_tree_expand_best_first",
    "qd_verify_philox_uniform",
    "qd_verify_greedy",
    "qd_verify_stochastic_vocab",
    "qd_planner_create",
    "qd_planner_destroy",
    "qd_planner_reset",
    "qd_planner_record_round",
    "qd_planner_record_draft_outcome",
    "qd_planner_choose_width",
    "qd_planner_allocate_splash_tree",
    "qd_planner_set_dflash2_prior",
    "qd_planner_record_tree_outcome",
    "qd_planner_get_calib_params",
    "qd_ngram_create",
    "qd_ngram_destroy",
    "qd_ngram_reset",
    "qd_ngram_ingest",
    "qd_ngram_lookup",
    "qd_batch_pool_create",
    "qd_batch_pool_destroy",
    "qd_batch_pool_register_slot",
    "qd_batch_pool_remove_slot",
    "qd_batch_pool_active_count",
    "qd_batch_pool_pack_trees",
    "qd_batch_pool_commit_slot",
    "qd_batch_pool_abort_slot",
    "qd_batch_pool_reset",
    "qd_dflash2_create",
    "qd_dflash2_destroy",
    "qd_dflash2_attach",
    "qd_mtp_create",
    "qd_mtp_destroy",
    "qd_mtp_attach",
    "qd_suffix_index_create",
    "qd_suffix_index_destroy",
    "qd_suffix_index_reset",
    "qd_suffix_index_defer_prompt",
    "qd_suffix_index_extend",
    "qd_suffix_index_tail_agreement",
    "qd_suffix_index_copy_ahead_tree",
    "qd_round_session_create",
    "qd_round_session_destroy",
    "qd_round_session_is_active",
    "qd_round_session_stays_plain",
    "qd_round_session_round_budget",
    "qd_round_session_plan_round",
    "qd_round_session_commit_plain",
    "qd_round_session_commit_verify",
};

pub const infallible_symbols: []const []const u8 = &.{
    "qd_version",
    "qd_abi_version",
    "qd_version_string",
    "qd_tree_destroy",
    "qd_verify_philox_uniform",
    "qd_planner_destroy",
    "qd_planner_reset",
    "qd_ngram_destroy",
    "qd_ngram_reset",
    "qd_batch_pool_destroy",
    "qd_batch_pool_reset",
    "qd_dflash2_destroy",
    "qd_mtp_destroy",
    "qd_suffix_index_destroy",
    "qd_suffix_index_reset",
    "qd_round_session_destroy",
};

// ── Pinned `extern struct` ABI Layouts ───────────────────────────────────────

pub const QdVerifyResult = extern struct {
    accepted_nodes_len: u32 = 0,
    emitted_len: u32 = 0,
    bonus_token: i32 = 0,
    terminal_node: u16 = 0,
    kv_compact_needed: u8 = 0,
    stopped_on_eos: u8 = 0,
    accepted_nodes: [tree_mod.MAX_TREE_NODES]u16 = @splat(0),
    emitted_tokens: [tree_mod.MAX_TREE_NODES]i32 = @splat(0),
    /// Generation-tagged slot handle copied from `QdPackedSlot.slot_handle`.
    slot_handle: u64 = QD_HANDLE_INVALID,
    /// Per-slot round token copied from `QdPackedSlot.round`.
    round: u32 = 0,
    _pad_end: u32 = 0,
};

const planner_defaults: planner_mod.SpecPlannerConfig = .{};

pub const QdPlannerConfig = extern struct {
    ema_alpha: f32 = planner_defaults.ema_alpha,
    fallback_base_ms: f32 = planner_defaults.fallback_base_ms,
    fallback_step_ms: f32 = planner_defaults.fallback_step_ms,
    hysteresis: f32 = planner_defaults.hysteresis,
    max_batch_tokens_knee: u32 = planner_defaults.knee.max_batch_tokens_knee,
    max_step_jump_ratio: f32 = planner_defaults.knee.max_step_jump_ratio,
    max_pooled_width: u8 = planner_defaults.knee.max_pooled_width,
    max_solo_width: u8 = planner_defaults.knee.max_solo_width,
    _pad: [2]u8 = @splat(0),
    /// Must equal `QD_ABI_VERSION` (5); older or zero versions are refused.
    abi_version: u32 = QD_ABI_VERSION,
};

pub const QdWidthDecision = extern struct {
    chosen_w: u8 = 1,
    best_w: u8 = 1,
    knee_clamped: u8 = 0,
    used_cold_fallback: u8 = 0,
    switched: u8 = 0,
    _pad: [3]u8 = @splat(0),
    best_score: f32 = 0.0,
    current_score: f32 = 0.0,
    expected_tokens: f32 = 1.0,
    predicted_ms: f32 = 0.0,
};

pub const QdSplashBudgetResult = extern struct {
    node_count: u16 = 0,
    max_depth_used: u16 = 0,
    expected_tokens: f32 = 1.0,
    nodes_per_depth: [planner_mod.MAX_TRACKED_DEPTH]u16 = @splat(0),
    parents: [tree_mod.MAX_TREE_NODES]i32 = @splat(-1),
    depths: [tree_mod.MAX_TREE_NODES]u16 = @splat(0),
    rank_in_parent: [tree_mod.MAX_TREE_NODES]u16 = @splat(0),
    reach_prob: [tree_mod.MAX_TREE_NODES]f32 = @splat(0.0),
};

pub const QdSlotConfig = extern struct {
    initial_kv_pos: u32 = 0,
    max_new_tokens: u32 = 0,
    anchor_token: i32 = 0,
    drafter_kind: u8 = @backingInt(drafters_mod.DrafterKind.ngram),
    _pad: [3]u8 = @splat(0),
    /// Must equal `QD_ABI_VERSION` (5); older or zero versions are refused.
    abi_version: u32 = QD_ABI_VERSION,
};

pub const QdPackedSlot = drafters_mod.PackedSlot;

pub const QdPackedBatchInfo = extern struct {
    total_tokens: u32 = 0,
    uniform_width: u16 = 0,
    _pad: [2]u8 = @splat(0),
};

pub const QdSlotKvOp = extern struct {
    slot_handle: u64 = QD_HANDLE_INVALID,
    kv_anchor_pos: u32 = 0,
    kv_new_pos: u32 = 0,
    kv_rewind_from: u32 = 0,
    kv_rewind_to: u32 = 0,
    accepted_drafts: u16 = 0,
    emitted_len: u16 = 0,
    compact_len: u16 = 0,
    kv_compact_needed: u8 = 0,
    finished: u8 = 0,
    compact_src_rows: [tree_mod.MAX_TREE_NODES]u16 = @splat(0),
};

const dflash2_defaults: drafters_mod.DFlash2Config = .{};
const mtp_defaults: drafters_mod.MtpConfig = .{};

pub const QdDFlash2Config = extern struct {
    block_size: u16 = dflash2_defaults.block_size,
    selector_top_k: u16 = dflash2_defaults.selector_top_k,
    max_tree_nodes: u16 = dflash2_defaults.max_tree_nodes,
    is_causal: u8 = if (dflash2_defaults.is_causal) 1 else 0,
    anchor_row_drafts: u8 = if (dflash2_defaults.anchor_row_drafts) 1 else 0,
    mask_token_id: i32 = dflash2_defaults.mask_token_id,
    sliding_window: u32 = dflash2_defaults.sliding_window,
    edge_weight: f32 = dflash2_defaults.edge_weight,
    temperature: f32 = dflash2_defaults.temperature,
    _pad: u32 = 0,
    abi_version: u32 = QD_ABI_VERSION,
};

pub const QdMtpConfig = extern struct {
    num_heads: u16 = mtp_defaults.num_heads,
    top_k: u16 = mtp_defaults.top_k,
    max_nodes: u16 = mtp_defaults.max_nodes,
    preorder_flatten: u8 = if (mtp_defaults.preorder_flatten) 1 else 0,
    _pad0: u8 = 0,
    min_branch_prob: f32 = mtp_defaults.min_branch_prob,
    log_prob_threshold: f32 = mtp_defaults.log_prob_threshold,
    min_depth: u32 = 0,
    max_depth: u32 = 0,
    _pad1: u32 = 0,
    abi_version: u32 = QD_ABI_VERSION,
};

pub const QdRoundSessionConfig = extern struct {
    prompt_len: u32 = 0,
    max_tokens: u32 = 0,
    context_window: u32 = 0,
    raw_block: u32 = 0,
    first_token: i32 = 0,
    temperature: f32 = 0.0,
    top_k: u32 = 0,
    logprobs_n: u32 = 0,
    thinking_temperature: f32 = 0.0,
    acceptance_value: f32 = 0.0,
    acceptance_eps: f32 = 1.0,
    min_depth: u32 = 0,
    max_depth: u32 = 0,
    has_thinking_temperature: u8 = 0,
    penalized: u8 = 0,
    has_constraint: u8 = 0,
    acceptance_mode: u8 = QD_ACCEPT_EXACT,
    every_round: u8 = 0,
    defer_prompt_index: u8 = 1,
    _pad: [2]u8 = @splat(0),
    abi_version: u32 = QD_ABI_VERSION,
};

pub const QdRoundPlan = extern struct {
    kind: u8 = QD_ROUND_PLAN_PLAIN,
    effective_acceptance_mode: u8 = QD_ACCEPT_EXACT,
    _pad: [2]u8 = @splat(0),
    drafts_or_cap: u32 = 0,
    suffix: u32 = 0,
    _pad_end: u32 = 0,
};

pub const QdSinkCommitPlan = extern struct {
    emitted_len: u32 = 0,
    committed_count: u32 = 0,
    accepted_drafts: u32 = 0,
    next_anchor: i32 = 0,
    finish_reason: u8 = QD_FINISH_NONE,
    hit_eos: u8 = 0,
    _pad: [2]u8 = @splat(0),
    emitted_tokens: [tree_mod.MAX_TREE_NODES]i32 = @splat(0),
    _pad_end: u32 = 0,
};

const tree_budget_defaults: drafters_mod.TreeBudget = .{};

pub const QdTreeBudget = extern struct {
    max_nodes: u16 = tree_budget_defaults.max_nodes,
    max_children: u16 = tree_budget_defaults.max_children,
    min_nodes: u16 = tree_budget_defaults.min_nodes,
    _pad: u16 = 0,
    step_cost_ms: f32 = tree_budget_defaults.step_cost_ms,
    base_cost_ms: f32 = tree_budget_defaults.base_cost_ms,
    abi_version: u32 = QD_ABI_VERSION,
};

pub const QdCalibParams = extern struct {
    slope: f32 = 1.0,
    bias: [planner_mod.MAX_TRACKED_DEPTH]f32 = @splat(0.0),
    fitted: u8 = 0,
    _pad: [3]u8 = @splat(0),
    abi_version: u32 = QD_ABI_VERSION,
};

// Compile-time ABI layout pins (must match `include/quickdraft.h` byte-for-byte).
comptime {
    if (QD_HANDLE_INVALID != 0x0000_0000_FFFF_FFFF) @compileError("QD_HANDLE_INVALID mismatch");

    if (@sizeOf(QdVerifyResult) != 3104) @compileError("QdVerifyResult ABI size drift");
    if (@offsetOf(QdVerifyResult, "accepted_nodes") != 16) @compileError("QdVerifyResult.accepted_nodes offset drift");
    if (@offsetOf(QdVerifyResult, "emitted_tokens") != 1040) @compileError("QdVerifyResult.emitted_tokens offset drift");
    if (@offsetOf(QdVerifyResult, "slot_handle") != 3088) @compileError("QdVerifyResult.slot_handle offset drift");
    if (@offsetOf(QdVerifyResult, "round") != 3096) @compileError("QdVerifyResult.round offset drift");

    if (@sizeOf(QdPlannerConfig) != 32) @compileError("QdPlannerConfig ABI size drift");
    if (@offsetOf(QdPlannerConfig, "max_batch_tokens_knee") != 16) @compileError("QdPlannerConfig offset drift");
    if (@offsetOf(QdPlannerConfig, "max_pooled_width") != 24) @compileError("QdPlannerConfig offset drift");
    if (@offsetOf(QdPlannerConfig, "abi_version") != 28) @compileError("QdPlannerConfig.abi_version offset drift");

    if (@sizeOf(QdWidthDecision) != 24) @compileError("QdWidthDecision ABI size drift");
    if (@offsetOf(QdWidthDecision, "best_score") != 8) @compileError("QdWidthDecision.best_score offset drift");
    if (@offsetOf(QdWidthDecision, "predicted_ms") != 20) @compileError("QdWidthDecision.predicted_ms offset drift");

    if (@sizeOf(QdSplashBudgetResult) != 6184) @compileError("QdSplashBudgetResult ABI size drift");
    if (@offsetOf(QdSplashBudgetResult, "parents") != 40) @compileError("QdSplashBudgetResult.parents offset drift");
    if (@offsetOf(QdSplashBudgetResult, "reach_prob") != 4136) @compileError("QdSplashBudgetResult.reach_prob offset drift");

    if (@sizeOf(QdSlotConfig) != 20) @compileError("QdSlotConfig ABI size drift");
    if (@offsetOf(QdSlotConfig, "drafter_kind") != 12) @compileError("QdSlotConfig.drafter_kind offset drift");
    if (@offsetOf(QdSlotConfig, "abi_version") != 16) @compileError("QdSlotConfig.abi_version offset drift");

    if (@sizeOf(QdPackedSlot) != 24) @compileError("QdPackedSlot ABI size drift");
    if (@offsetOf(QdPackedSlot, "round") != 8) @compileError("QdPackedSlot.round offset drift");
    if (@offsetOf(QdPackedSlot, "width") != 16) @compileError("QdPackedSlot.width offset drift");
    if (@sizeOf(QdPackedBatchInfo) != 8) @compileError("QdPackedBatchInfo ABI size drift");
    // `batchPoolPackTreesImpl` reads the caller's `uint64_t` handles in place.
    if (@as(u64, @bitCast(Handle{ .slot = 1, .generation = 2 })) != (Handle{ .slot = 1, .generation = 2 }).toU64()) @compileError("Handle is not its uint64_t");

    if (@sizeOf(QdSlotKvOp) != 1056) @compileError("QdSlotKvOp ABI size drift");
    if (@offsetOf(QdSlotKvOp, "slot_handle") != 0) @compileError("QdSlotKvOp.slot_handle offset drift");
    if (@offsetOf(QdSlotKvOp, "compact_src_rows") != 32) @compileError("QdSlotKvOp.compact_src_rows offset drift");

    if (@sizeOf(QdDFlash2Config) != 32) @compileError("QdDFlash2Config ABI size drift");
    if (@offsetOf(QdDFlash2Config, "mask_token_id") != 8) @compileError("QdDFlash2Config.mask_token_id offset drift");
    if (@offsetOf(QdDFlash2Config, "abi_version") != 28) @compileError("QdDFlash2Config.abi_version offset drift");

    if (@sizeOf(QdMtpConfig) != 32) @compileError("QdMtpConfig ABI size drift");
    if (@offsetOf(QdMtpConfig, "min_branch_prob") != 8) @compileError("QdMtpConfig.min_branch_prob offset drift");
    if (@offsetOf(QdMtpConfig, "abi_version") != 28) @compileError("QdMtpConfig.abi_version offset drift");

    if (@sizeOf(QdRoundSessionConfig) != 64) @compileError("QdRoundSessionConfig ABI size drift");
    if (@offsetOf(QdRoundSessionConfig, "first_token") != 16) @compileError("QdRoundSessionConfig.first_token offset drift");
    if (@offsetOf(QdRoundSessionConfig, "acceptance_mode") != 55) @compileError("QdRoundSessionConfig.acceptance_mode offset drift");
    if (@offsetOf(QdRoundSessionConfig, "abi_version") != 60) @compileError("QdRoundSessionConfig.abi_version offset drift");

    if (@sizeOf(QdRoundPlan) != 16) @compileError("QdRoundPlan ABI size drift");
    if (@offsetOf(QdRoundPlan, "drafts_or_cap") != 4) @compileError("QdRoundPlan.drafts_or_cap offset drift");

    if (@sizeOf(QdSinkCommitPlan) != 2072) @compileError("QdSinkCommitPlan ABI size drift");
    if (@offsetOf(QdSinkCommitPlan, "emitted_tokens") != 20) @compileError("QdSinkCommitPlan.emitted_tokens offset drift");

    if (@sizeOf(QdTreeBudget) != 20) @compileError("QdTreeBudget ABI size drift");
    if (@offsetOf(QdTreeBudget, "step_cost_ms") != 8) @compileError("QdTreeBudget.step_cost_ms offset drift");
    if (@offsetOf(QdTreeBudget, "abi_version") != 16) @compileError("QdTreeBudget.abi_version offset drift");

    if (@sizeOf(QdCalibParams) != 76) @compileError("QdCalibParams ABI size drift");
    if (@offsetOf(QdCalibParams, "bias") != 4) @compileError("QdCalibParams.bias offset drift");
    if (@offsetOf(QdCalibParams, "fitted") != 68) @compileError("QdCalibParams.fitted offset drift");
    if (@offsetOf(QdCalibParams, "abi_version") != 72) @compileError("QdCalibParams.abi_version offset drift");
}

// Opaque C handle types.
pub const QdTree = opaque {};
pub const QdPlanner = opaque {};
pub const QdNgram = opaque {};
pub const QdBatchPool = opaque {};
pub const QdDFlash2 = opaque {};
pub const QdMtp = opaque {};
pub const QdSuffixIndex = opaque {};
pub const QdRoundSession = opaque {};

// ── Unified Error Set & Translation Helpers ──────────────────────────────────

const ApiError = error{
    InvalidArg,
    Full,
    InvalidShape,
    Empty,
    Alloc,
    NotFound,
    InvalidTree,
    InvalidState,
    StaleSlot,
};

fn mapApiErr(err: ApiError) c_int {
    return switch (err) {
        error.InvalidArg => QD_ERR_INVALID_ARG,
        error.Full => QD_ERR_FULL,
        error.InvalidShape => QD_ERR_INVALID_SHAPE,
        error.Empty => QD_ERR_EMPTY,
        error.Alloc => QD_ERR_ALLOC,
        error.NotFound => QD_ERR_NOT_FOUND,
        error.InvalidTree => QD_ERR_INVALID_TREE,
        error.InvalidState => QD_ERR_INVALID_STATE,
        error.StaleSlot => QD_ERR_STALE_SLOT,
    };
}

fn fromTreeErr(err: tree_mod.TreeError) ApiError {
    return switch (err) {
        error.TreeFull => error.Full,
        error.EmptyTree => error.Empty,
        error.InvalidShape => error.InvalidShape,
        error.InvalidParent, error.CycleDetected, error.DisconnectedTree, error.IndexOutOfBounds => error.InvalidTree,
    };
}

fn fromVerifyErr(err: verify_mod.VerifyError) ApiError {
    return switch (err) {
        error.EmptyTree => error.Empty,
        error.InvalidProposal, error.InvalidSeed, error.ConflictingAcceptanceModes, error.InvalidAcceptanceValue => error.InvalidArg,
        error.InvalidShape, error.EmptyVocab, error.BatchTooLarge, error.ScratchTooSmall, error.TokenOutOfVocab => error.InvalidShape,
    };
}

fn checkCallerAbi(fn_name: []const u8, caller_abi_version: u32) ApiError!void {
    if (caller_abi_version != QD_ABI_VERSION) {
        Err.setFmt(
            "{s}: ABI version mismatch (got {d}, expected QD_ABI_VERSION={d}; rebuild caller against quickdraft.h v{d})",
            .{ fn_name, caller_abi_version, QD_ABI_VERSION, QD_ABI_VERSION },
        );
        return error.InvalidArg;
    }
}

fn checkAbiImpl(caller_abi_version: u32) ApiError!c_int {
    try checkCallerAbi("qd_check_abi", caller_abi_version);
    return QD_OK;
}

fn fromDrafterErr(err: drafters_mod.DrafterError) ApiError {
    return switch (err) {
        error.InvalidConfig, error.InvalidSlot => error.InvalidArg,
        error.SlotNotFound => error.NotFound,
        error.InvalidState => error.InvalidState,
        error.StaleSlot => error.StaleSlot,
        error.PoolFull => error.Full,
        error.BufferTooSmall, error.InvalidShape => error.InvalidShape,
        error.OutOfMemory => error.Alloc,
    };
}

fn fromSessionErr(err: session_mod.SessionError) ApiError {
    return switch (err) {
        error.OutOfMemory => error.Alloc,
        error.InvalidConfig, error.UnsupportedDraftShape => error.InvalidArg,
        error.InvalidState => error.InvalidState,
        error.InvalidShape => error.InvalidShape,
    };
}

fn encodeAcceptanceMode(mode: verify_mod.AcceptanceMode) u8 {
    return switch (mode) {
        .exact => QD_ACCEPT_EXACT,
        .typical => QD_ACCEPT_TYPICAL,
        .tokenv3 => QD_ACCEPT_TOKENV3,
    };
}

fn encodeFinishReason(reason: session_mod.FinishReason) u8 {
    return switch (reason) {
        .none => QD_FINISH_NONE,
        .stop => QD_FINISH_STOP,
        .length => QD_FINISH_LENGTH,
        .context_limit => QD_FINISH_CONTEXT_LIMIT,
    };
}

fn copySinkCommitToC(src: *const session_mod.SinkCommitPlan, dst: *QdSinkCommitPlan) void {
    dst.* = .{
        .emitted_len = @intCast(src.emitted_len),
        .committed_count = src.committed_count,
        .accepted_drafts = src.accepted_drafts,
        .next_anchor = src.next_anchor,
        .finish_reason = encodeFinishReason(src.finish_reason),
        .hit_eos = if (src.hit_eos) 1 else 0,
    };
    if (src.emitted_len > 0) {
        @memcpy(dst.emitted_tokens[0..src.emitted_len], src.emitted_tokens[0..src.emitted_len]);
    }
}

fn copyVerifyResultToC(src: *const verify_mod.VerifyResult, dst: *QdVerifyResult) void {
    dst.accepted_nodes_len = @intCast(src.accepted_nodes_len);
    dst.emitted_len = @intCast(src.emitted_len);
    dst.bonus_token = src.bonus_token;
    dst.terminal_node = src.terminal_node;
    dst.kv_compact_needed = if (src.kv_compact_needed) 1 else 0;
    dst.stopped_on_eos = if (src.stopped_on_eos) 1 else 0;
    @memcpy(dst.accepted_nodes[0..src.accepted_nodes_len], src.accepted_nodes[0..src.accepted_nodes_len]);
    @memcpy(dst.emitted_tokens[0..src.emitted_len], src.emitted_tokens[0..src.emitted_len]);
    dst.slot_handle = QD_HANDLE_INVALID;
    dst.round = 0;
    dst._pad_end = 0;
}

// ── Internal Implementations ─────────────────────────────────────────────────

fn versionImpl() u32 {
    return QD_VERSION_PACKED;
}

fn abiVersionImpl() u32 {
    return QD_ABI_VERSION;
}

fn versionStringImpl() [*:0]const u8 {
    return QD_VERSION_STR.ptr;
}

fn treeCreateImpl() ApiError!*QdTree {
    const t = std.heap.c_allocator.create(tree_mod.TreeDraft) catch return error.Alloc;
    t.* = .{};
    return @ptrCast(t);
}

fn treeDestroyImpl(raw: ?*QdTree) void {
    const t: *tree_mod.TreeDraft = @ptrCast(@alignCast(raw orelse return));
    std.heap.c_allocator.destroy(t);
}

fn treeResetImpl(raw: ?*QdTree, root_token: i32) ApiError!c_int {
    const t: *tree_mod.TreeDraft = @ptrCast(@alignCast(raw orelse return error.InvalidArg));
    t.reset(root_token);
    return QD_OK;
}

fn treeAddChildImpl(
    raw: ?*QdTree,
    parent_idx: u16,
    token_id: i32,
    draft_prob: f32,
    out_node_idx: ?*u16,
) ApiError!c_int {
    const t: *tree_mod.TreeDraft = @ptrCast(@alignCast(raw orelse return error.InvalidArg));
    const idx = t.addChild(parent_idx, token_id, draft_prob) catch |err| return fromTreeErr(err);
    if (out_node_idx) |o| o.* = idx;
    return QD_OK;
}

fn treeFromLinearImpl(
    raw: ?*QdTree,
    root_token: i32,
    draft_tokens: ?[*]const i32,
    draft_len: usize,
) ApiError!c_int {
    const t: *tree_mod.TreeDraft = @ptrCast(@alignCast(raw orelse return error.InvalidArg));
    const slice: []const i32 = if (draft_len == 0)
        &.{}
    else if (draft_tokens) |p|
        p[0..draft_len]
    else
        return error.InvalidArg;

    t.* = tree_mod.TreeDraft.fromLinearDraft(root_token, slice) catch |err| return fromTreeErr(err);
    return QD_OK;
}

fn treeFromParentsImpl(
    raw: ?*QdTree,
    tokens: ?[*]const i32,
    parents: ?[*]const i32,
    probs: ?[*]const f32,
    count: usize,
) ApiError!c_int {
    const t: *tree_mod.TreeDraft = @ptrCast(@alignCast(raw orelse return error.InvalidArg));
    if (count == 0) return error.Empty;
    const tok_p = tokens orelse return error.InvalidArg;
    const par_p = parents orelse return error.InvalidArg;
    const prob_slice: ?[]const f32 = if (probs) |p| p[0..count] else null;

    t.* = tree_mod.TreeDraft.fromParentPointers(
        tok_p[0..count],
        par_p[0..count],
        prob_slice,
    ) catch |err| return fromTreeErr(err);
    return QD_OK;
}

fn treeLenImpl(raw: ?*const QdTree) ApiError!u16 {
    const t: *const tree_mod.TreeDraft = @ptrCast(@alignCast(raw orelse return error.InvalidArg));
    return t.len;
}

fn treeMaxDepthImpl(raw: ?*const QdTree) ApiError!u16 {
    const t: *const tree_mod.TreeDraft = @ptrCast(@alignCast(raw orelse return error.InvalidArg));
    return t.max_depth;
}

fn treeFillTokensPositionsImpl(
    raw: ?*const QdTree,
    base_pos: i32,
    out_tokens: ?[*]i32,
    out_positions: ?[*]i32,
    cap: usize,
) ApiError!c_int {
    const t: *const tree_mod.TreeDraft = @ptrCast(@alignCast(raw orelse return error.InvalidArg));
    const tp = out_tokens orelse return error.InvalidArg;
    const pp = out_positions orelse return error.InvalidArg;
    _ = t.fillTokenAndPositions(base_pos, tp[0..cap], pp[0..cap]) catch |err| return fromTreeErr(err);
    return QD_OK;
}

fn treeBuildMaskU8Impl(raw: ?*const QdTree, out_mask: ?[*]u8, cap: usize) ApiError!c_int {
    const t: *const tree_mod.TreeDraft = @ptrCast(@alignCast(raw orelse return error.InvalidArg));
    const mp = out_mask orelse return error.InvalidArg;
    t.buildCausalMaskU8(mp[0..cap]) catch |err| return fromTreeErr(err);
    return QD_OK;
}

fn treeBuildMaskBitsetImpl(
    raw: ?*const QdTree,
    out_words: ?[*]u64,
    words_per_row: usize,
    cap_words: usize,
) ApiError!c_int {
    const t: *const tree_mod.TreeDraft = @ptrCast(@alignCast(raw orelse return error.InvalidArg));
    const wp = out_words orelse return error.InvalidArg;
    t.buildCausalMaskBitset(wp[0..cap_words], words_per_row) catch |err| return fromTreeErr(err);
    return QD_OK;
}

fn treeExtractPathImpl(
    raw: ?*const QdTree,
    leaf_idx: u16,
    out_nodes: ?[*]u16,
    cap: usize,
    out_len: ?*usize,
) ApiError!c_int {
    const t: *const tree_mod.TreeDraft = @ptrCast(@alignCast(raw orelse return error.InvalidArg));
    const np = out_nodes orelse return error.InvalidArg;
    const n = t.extractPath(leaf_idx, np[0..cap]) catch |err| return fromTreeErr(err);
    if (out_len) |ol| ol.* = n;
    return QD_OK;
}

fn treeIsLinearChainImpl(raw: ?*const QdTree) ApiError!bool {
    const t: *const tree_mod.TreeDraft = @ptrCast(@alignCast(raw orelse return error.InvalidArg));
    return t.isLinearChain();
}

fn treeFillGdnTableImpl(raw: ?*const QdTree, out_table: ?[*]i32, cap: usize) ApiError!c_int {
    const t: *const tree_mod.TreeDraft = @ptrCast(@alignCast(raw orelse return error.InvalidArg));
    const tp = out_table orelse return error.InvalidArg;
    t.fillGdnTreeTable(tp[0..cap]) catch |err| return fromTreeErr(err);
    return QD_OK;
}

fn treeFillCapsImpl(raw: ?*const QdTree, out_caps: ?[*]f32, cap: usize) ApiError!c_int {
    const t: *const tree_mod.TreeDraft = @ptrCast(@alignCast(raw orelse return error.InvalidArg));
    const cp = out_caps orelse return error.InvalidArg;
    if (t.len == 0) return error.Empty;
    if (cap < t.len) return error.InvalidShape;
    for (t.slice(), 0..) |node, i| {
        cp[i] = node.accept_cap;
    }
    return QD_OK;
}

fn treeExpandBestFirstImpl(
    anchor_token: i32,
    cand_tokens: ?[*]const i32,
    edge_probs: ?[*]const f32,
    depth_cap: usize,
    top_k: usize,
    budget_opt: ?*const QdTreeBudget,
    calib_opt: ?*const QdCalibParams,
    stop_tokens: ?[*]const i32,
    stop_len: usize,
    out_tree: ?*QdTree,
) ApiError!c_int {
    const dst: *tree_mod.TreeDraft = @ptrCast(@alignCast(out_tree orelse return error.InvalidArg));
    const budget: drafters_mod.TreeBudget = if (budget_opt) |b| blk: {
        try checkCallerAbi("qd_tree_expand_best_first", b.abi_version);
        break :blk .{
            .max_nodes = b.max_nodes,
            .max_children = b.max_children,
            .min_nodes = b.min_nodes,
            .step_cost_ms = b.step_cost_ms,
            .base_cost_ms = b.base_cost_ms,
        };
    } else .{};

    const calib: drafters_mod.EdgeCalibration = if (calib_opt) |c| blk: {
        try checkCallerAbi("qd_tree_expand_best_first", c.abi_version);
        break :blk .{
            .acceptance = .{
                .fitted = c.fitted != 0,
                .slope = c.slope,
                .bias = c.bias,
            },
        };
    } else .{};

    const stop_slice: []const i32 = if (stop_len == 0)
        &.{}
    else if (stop_tokens) |sp|
        sp[0..stop_len]
    else
        return error.InvalidArg;

    var cand_slice: []const i32 = &.{};
    var prob_slice: []const f32 = &.{};
    if (depth_cap > 0 and top_k > 0) {
        const cands_need = std.math.mul(usize, depth_cap, top_k) catch return error.InvalidShape;
        const probs_need = std.math.mul(usize, cands_need, top_k) catch return error.InvalidShape;
        const cp = cand_tokens orelse return error.InvalidArg;
        const pp = edge_probs orelse return error.InvalidArg;
        cand_slice = cp[0..cands_need];
        prob_slice = pp[0..probs_need];
    }

    drafters_mod.expandBestFirstTree(
        anchor_token,
        cand_slice,
        prob_slice,
        depth_cap,
        top_k,
        budget,
        calib,
        stop_slice,
        dst,
    ) catch |err| return fromDrafterErr(err);
    return QD_OK;
}

fn verifyPhiloxUniformImpl(request_id: u64, round_id: u64, sub_index: u32) f32 {
    const rng = verify_mod.Philox4x32.init(.{ .request_id = request_id, .round_id = round_id });
    return rng.uniformF32(sub_index);
}

/// The one place that reads the C value `max_emit`. Null is "no limit" in `VerifyOptions`.
fn emitLimit(max_emit: usize) ApiError!?usize {
    if (max_emit == 0) {
        Err.set("max_emit is 0: no token is left to emit; pass QD_EMIT_NO_LIMIT for no limit");
        return error.InvalidShape;
    }
    return if (max_emit == QD_EMIT_NO_LIMIT) null else max_emit;
}

fn verifyGreedyImpl(
    raw_tree: ?*const QdTree,
    target_argmax: ?[*]const i32,
    target_len: usize,
    eos_tokens: ?[*]const i32,
    eos_len: usize,
    max_emit: usize,
    out_res: ?*QdVerifyResult,
) ApiError!c_int {
    const t: *const tree_mod.TreeDraft = @ptrCast(@alignCast(raw_tree orelse return error.InvalidArg));
    const ta = target_argmax orelse return error.InvalidArg;
    const dst = out_res orelse return error.InvalidArg;

    const eos_slice: []const i32 = if (eos_len == 0)
        &.{}
    else if (eos_tokens) |ep|
        ep[0..eos_len]
    else
        return error.InvalidArg;

    const opts = verify_mod.VerifyOptions{
        .eos_tokens = eos_slice,
        .max_emit_tokens = try emitLimit(max_emit),
    };
    const res = verify_mod.verifyGreedyWithOptions(t, ta[0..target_len], opts) catch |err| return fromVerifyErr(err);
    copyVerifyResultToC(&res, dst);
    return QD_OK;
}

fn verifyStochasticVocabImpl(
    raw_tree: ?*const QdTree,
    vocab_size: usize,
    target_probs: ?[*]const f32,
    draft_probs: ?[*]const f32,
    raw_proposal_kind: u32,
    request_id: u64,
    round_id: u64,
    eos_tokens: ?[*]const i32,
    eos_len: usize,
    max_emit: usize,
    out_res: ?*QdVerifyResult,
) ApiError!c_int {
    const t: *const tree_mod.TreeDraft = @ptrCast(@alignCast(raw_tree orelse return error.InvalidArg));
    const tp = target_probs orelse return error.InvalidArg;
    const dst = out_res orelse return error.InvalidArg;
    const proposal_kind = verify_mod.ProposalKind.fromRaw(raw_proposal_kind) orelse {
        Err.setFmt(
            "qd_verify_stochastic_vocab: unknown proposal_kind ({d}); expected QD_PROPOSAL_POINT_MASS (0) or QD_PROPOSAL_Q_ROWS (1)",
            .{raw_proposal_kind},
        );
        return error.InvalidArg;
    };
    const n: usize = t.len;
    if (n == 0) return error.Empty;
    if (vocab_size == 0) return error.InvalidShape;

    const total = std.math.mul(usize, n, vocab_size) catch return error.InvalidShape;
    const dp_slice: ?[]const f32 = if (draft_probs) |dp| dp[0..total] else null;
    const eos_slice: []const i32 = if (eos_len == 0)
        &.{}
    else if (eos_tokens) |ep|
        ep[0..eos_len]
    else
        return error.InvalidArg;

    var heap_scratch: ?[]f32 = null;
    defer if (heap_scratch) |hs| std.heap.c_allocator.free(hs);
    if (vocab_size > 4096) {
        heap_scratch = std.heap.c_allocator.alloc(f32, vocab_size) catch return error.Alloc;
    }

    const opts = verify_mod.VerifyOptions{
        .eos_tokens = eos_slice,
        .max_emit_tokens = try emitLimit(max_emit),
    };
    const res = verify_mod.verifyStochasticFullVocab(
        t,
        vocab_size,
        tp[0..total],
        dp_slice,
        proposal_kind,
        .{ .request_id = request_id, .round_id = round_id },
        opts,
        heap_scratch,
    ) catch |err| return fromVerifyErr(err);
    copyVerifyResultToC(&res, dst);
    return QD_OK;
}

fn plannerCreateImpl(cfg_opt: ?*const QdPlannerConfig) ApiError!*QdPlanner {
    if (cfg_opt) |c| {
        try checkCallerAbi("qd_planner_create", c.abi_version);
    }
    const p = std.heap.c_allocator.create(planner_mod.SpecPlanner) catch return error.Alloc;
    const cfg: planner_mod.SpecPlannerConfig = if (cfg_opt) |c| .{
        .ema_alpha = c.ema_alpha,
        .fallback_base_ms = c.fallback_base_ms,
        .fallback_step_ms = c.fallback_step_ms,
        .hysteresis = c.hysteresis,
        .knee = .{
            .max_batch_tokens_knee = c.max_batch_tokens_knee,
            .max_pooled_width = c.max_pooled_width,
            .max_solo_width = c.max_solo_width,
            .max_step_jump_ratio = c.max_step_jump_ratio,
        },
    } else .{};
    p.* = planner_mod.SpecPlanner.init(cfg);
    return @ptrCast(p);
}

fn plannerDestroyImpl(raw: ?*QdPlanner) void {
    const p: *planner_mod.SpecPlanner = @ptrCast(@alignCast(raw orelse return));
    std.heap.c_allocator.destroy(p);
}

fn plannerResetImpl(raw: ?*QdPlanner) void {
    const p: *planner_mod.SpecPlanner = @ptrCast(@alignCast(raw orelse return));
    p.reset();
}

fn plannerRecordRoundImpl(
    raw: ?*QdPlanner,
    active_lanes: u16,
    width: u8,
    round_ms: f32,
    accepted_tokens_sum: u32,
    compiled_or_repacked: bool,
) ApiError!c_int {
    const p: *planner_mod.SpecPlanner = @ptrCast(@alignCast(raw orelse return error.InvalidArg));
    p.recordRound(active_lanes, width, round_ms, accepted_tokens_sum, compiled_or_repacked);
    return QD_OK;
}

fn plannerRecordDraftOutcomeImpl(
    raw: ?*QdPlanner,
    slot_handle: u64,
    raw_probs: ?[*]const f32,
    prob_len: usize,
    accepted_drafts: usize,
    is_sampled: bool,
) ApiError!c_int {
    const p: *planner_mod.SpecPlanner = @ptrCast(@alignCast(raw orelse return error.InvalidArg));
    const rp = raw_probs orelse return error.InvalidArg;
    _ = p.recordDraftOutcome(Handle.fromU64(slot_handle), rp[0..prob_len], accepted_drafts, is_sampled);
    return QD_OK;
}

fn plannerChooseWidthImpl(
    raw: ?*QdPlanner,
    active_lanes: u16,
    current_w: u8,
    min_w: u8,
    max_w: u8,
    is_sampled: bool,
    out_dec: ?*QdWidthDecision,
) ApiError!c_int {
    const p: *planner_mod.SpecPlanner = @ptrCast(@alignCast(raw orelse return error.InvalidArg));
    const dst = out_dec orelse return error.InvalidArg;
    const dec = p.chooseWidth(active_lanes, current_w, min_w, max_w, is_sampled);
    dst.* = .{
        .chosen_w = dec.chosen_w,
        .best_w = dec.best_w,
        .knee_clamped = if (dec.knee_clamped) 1 else 0,
        .used_cold_fallback = if (dec.used_cold_fallback) 1 else 0,
        .switched = if (dec.switched) 1 else 0,
        .best_score = dec.best_score,
        .current_score = dec.current_score,
        .expected_tokens = dec.expected_tokens,
        .predicted_ms = dec.predicted_ms,
    };
    return QD_OK;
}

fn plannerAllocateSplashTreeImpl(
    raw: ?*const QdPlanner,
    node_budget: u16,
    max_depth: u16,
    max_branch: u16,
    rank_decay: f32,
    min_marginal_ev: f32,
    depth_probs: ?[*]const f32,
    depth_probs_len: usize,
    is_sampled: bool,
    out_budget: ?*QdSplashBudgetResult,
) ApiError!c_int {
    const p: *const planner_mod.SpecPlanner = @ptrCast(@alignCast(raw orelse return error.InvalidArg));
    const dst = out_budget orelse return error.InvalidArg;

    const ov: ?[]const f32 = if (depth_probs != null and depth_probs_len > 0)
        depth_probs.?[0..depth_probs_len]
    else
        null;

    const topo = p.allocateSplashTree(.{
        .node_budget = node_budget,
        .max_depth = max_depth,
        .max_branch_per_node = max_branch,
        .rank_decay = rank_decay,
        .min_marginal_ev = min_marginal_ev,
    }, ov, is_sampled) catch return error.InvalidShape;

    dst.* = .{
        .node_count = topo.node_count,
        .max_depth_used = topo.max_depth_used,
        .expected_tokens = topo.expected_tokens,
        .nodes_per_depth = topo.nodes_per_depth,
        .parents = topo.parents,
        .depths = topo.depths,
        .rank_in_parent = topo.rank_in_parent,
        .reach_prob = topo.reach_prob,
    };
    return QD_OK;
}

fn plannerSetDflash2PriorImpl(raw: ?*QdPlanner) ApiError!c_int {
    const p: *planner_mod.SpecPlanner = @ptrCast(@alignCast(raw orelse return error.InvalidArg));
    p.budget = planner_mod.VerifyBudget.initWithPrior(.dflash2);
    return QD_OK;
}

fn plannerRecordTreeOutcomeImpl(
    raw: ?*QdPlanner,
    raw_tree: ?*const QdTree,
    target_tokens: ?[*]const i32,
    target_len: usize,
    is_sampled: bool,
) ApiError!c_int {
    const p: *planner_mod.SpecPlanner = @ptrCast(@alignCast(raw orelse return error.InvalidArg));
    const t: *const tree_mod.TreeDraft = @ptrCast(@alignCast(raw_tree orelse return error.InvalidArg));
    if (t.len == 0) return error.Empty;
    for (t.slice(), 0..) |node, row| {
        if (row == 0) {
            if (node.parent != null) return error.InvalidTree;
        } else {
            const parent = node.parent orelse return error.InvalidTree;
            if (parent >= row) return error.InvalidTree;
        }
    }
    const target_slice: []const i32 = if (target_len == 0)
        &.{}
    else if (target_tokens) |tp|
        tp[0..target_len]
    else
        return error.InvalidArg;
    const added = p.recordTreeOutcome(t, target_slice, is_sampled);
    return @intCast(added);
}

fn plannerGetCalibParamsImpl(
    raw: ?*const QdPlanner,
    is_sampled: bool,
    out_params: ?*QdCalibParams,
) ApiError!c_int {
    const p: *const planner_mod.SpecPlanner = @ptrCast(@alignCast(raw orelse return error.InvalidArg));
    const dst = out_params orelse return error.InvalidArg;
    const cp = p.budget.params(is_sampled);
    dst.* = .{
        .slope = cp.slope,
        .bias = cp.bias,
        .fitted = @intFromBool(cp.fitted),
        .abi_version = QD_ABI_VERSION,
    };
    return QD_OK;
}

const NgramHandleState = struct {
    index: lookup_mod.SuffixIndex,
    min_order: u8,
    max_order: u8,
};

fn ngramCreateImpl(min_order: u8, max_order: u8, table_pow2: u8) ApiError!*QdNgram {
    if (min_order == 0 or max_order < min_order or max_order > 16) return error.InvalidArg;
    if (table_pow2 < 6 or table_pow2 > 20) return error.InvalidArg;
    const ng = std.heap.c_allocator.create(NgramHandleState) catch return error.Alloc;
    ng.* = .{
        .index = lookup_mod.SuffixIndex.init(std.heap.c_allocator),
        .min_order = min_order,
        .max_order = max_order,
    };
    return @ptrCast(ng);
}

fn ngramDestroyImpl(raw: ?*QdNgram) void {
    const ng: *NgramHandleState = @ptrCast(@alignCast(raw orelse return));
    ng.index.deinit();
    std.heap.c_allocator.destroy(ng);
}

fn ngramResetImpl(raw: ?*QdNgram) void {
    const ng: *NgramHandleState = @ptrCast(@alignCast(raw orelse return));
    ng.index.reset();
}

fn ngramIngestImpl(raw: ?*QdNgram, tokens: ?[*]const i32, len: usize) ApiError!c_int {
    const ng: *NgramHandleState = @ptrCast(@alignCast(raw orelse return error.InvalidArg));
    if (len == 0) return QD_OK;
    const tp = tokens orelse return error.InvalidArg;
    ng.index.extendI32(tp[0..len]) catch return error.Alloc;
    return QD_OK;
}

fn ngramLookupImpl(
    raw: ?*const QdNgram,
    tail: ?[*]const i32,
    tail_len: usize,
    max_draft: usize,
    out_draft: ?[*]i32,
    out_matched_order: ?*u8,
) ApiError!c_int {
    const ng: *const NgramHandleState = @ptrCast(@alignCast(raw orelse return error.InvalidArg));
    if (max_draft > @as(usize, std.math.maxInt(c_int))) return error.InvalidArg;
    const tp = tail orelse return error.InvalidArg;
    const od = out_draft orelse return error.InvalidArg;
    const m = ng.index.lookupTail(tp[0..tail_len], ng.min_order, ng.max_order, max_draft, od[0..max_draft]);
    if (out_matched_order) |mo| mo.* = m.matched_order;
    return @intCast(m.len);
}

fn batchPoolCreateImpl(max_slots: u16) ApiError!*QdBatchPool {
    const pool = drafters_mod.BatchDraftPool.create(std.heap.c_allocator, max_slots) catch |err| return fromDrafterErr(err);
    return @ptrCast(pool);
}

fn batchPoolDestroyImpl(raw: ?*QdBatchPool) void {
    const pool: *drafters_mod.BatchDraftPool = @ptrCast(@alignCast(raw orelse return));
    pool.destroy();
}

fn batchPoolRegisterSlotImpl(
    raw: ?*QdBatchPool,
    cfg: ?*const QdSlotConfig,
    out_handle: ?*u64,
) ApiError!c_int {
    const pool: *drafters_mod.BatchDraftPool = @ptrCast(@alignCast(raw orelse return error.InvalidArg));
    const c = cfg orelse return error.InvalidArg;
    const out = out_handle orelse return error.InvalidArg;
    try checkCallerAbi("qd_batch_pool_register_slot", c.abi_version);
    const kind: drafters_mod.DrafterKind = switch (c.drafter_kind) {
        0 => .dflash2,
        1 => .mtp,
        2 => .ngram,
        else => return error.InvalidArg,
    };
    const h = pool.registerSlot(c.initial_kv_pos, c.max_new_tokens, c.anchor_token, kind) catch |err| {
        return fromDrafterErr(err);
    };
    out.* = h.toU64();
    return QD_OK;
}

fn batchPoolRemoveSlotImpl(raw: ?*QdBatchPool, slot_handle: u64) ApiError!c_int {
    const pool: *drafters_mod.BatchDraftPool = @ptrCast(@alignCast(raw orelse return error.InvalidArg));
    pool.removeSlot(Handle.fromU64(slot_handle)) catch |err| return fromDrafterErr(err);
    return QD_OK;
}

fn batchPoolActiveCountImpl(raw: ?*const QdBatchPool) ApiError!u16 {
    const pool: *const drafters_mod.BatchDraftPool = @ptrCast(@alignCast(raw orelse return error.InvalidArg));
    return pool.activeCount();
}

fn batchPoolPackTreesImpl(
    raw: ?*QdBatchPool,
    slot_handles: ?[*]const u64,
    trees: ?[*]const ?*const QdTree,
    num_slots: usize,
    pad_uniform: bool,
    out_tokens: ?[*]i32,
    out_positions: ?[*]i32,
    out_parents: ?[*]i32,
    out_cap: usize,
    out_slots: ?[*]QdPackedSlot,
    out_info: ?*QdPackedBatchInfo,
) ApiError!c_int {
    const pool: *drafters_mod.BatchDraftPool = @ptrCast(@alignCast(raw orelse return error.InvalidArg));
    if (num_slots > pool.max_slots) return error.InvalidShape;
    const sh_raw = slot_handles orelse return error.InvalidArg;
    const tptrs = trees orelse return error.InvalidArg;
    const ot = out_tokens orelse return error.InvalidArg;
    const op = out_positions orelse return error.InvalidArg;
    const os = out_slots orelse return error.InvalidArg;

    for (tptrs[0..num_slots]) |t| {
        if (t == null) return error.InvalidArg;
    }
    const handles: [*]const Handle = @ptrCast(sh_raw);
    const tree_refs: [*]const *const tree_mod.TreeDraft = @ptrCast(tptrs); // none is null

    const parents_slice: ?[]i32 = if (out_parents) |par| par[0..out_cap] else null;
    const batch = pool.packTrees(
        handles[0..num_slots],
        tree_refs[0..num_slots],
        pad_uniform,
        ot[0..out_cap],
        op[0..out_cap],
        parents_slice,
        os[0..num_slots],
    ) catch |err| return fromDrafterErr(err);

    if (out_info) |info| {
        info.* = .{
            .total_tokens = @intCast(batch.total_tokens),
            .uniform_width = batch.uniform_width,
        };
    }
    return QD_OK;
}

fn batchPoolCommitSlotImpl(
    raw: ?*QdBatchPool,
    c_verify_res: ?*const QdVerifyResult,
    out_kv_op: ?*QdSlotKvOp,
) ApiError!c_int {
    const pool: *drafters_mod.BatchDraftPool = @ptrCast(@alignCast(raw orelse return error.InvalidArg));
    const cvr = c_verify_res orelse return error.InvalidArg;
    const dst = out_kv_op orelse return error.InvalidArg;

    if (cvr.accepted_nodes_len > tree_mod.MAX_TREE_NODES or cvr.emitted_len > tree_mod.MAX_TREE_NODES) {
        return error.InvalidShape;
    }

    var vr: verify_mod.VerifyResult = .{
        .accepted_nodes_len = cvr.accepted_nodes_len,
        .emitted_len = cvr.emitted_len,
        .terminal_node = cvr.terminal_node,
        .bonus_token = cvr.bonus_token,
        .kv_compact_needed = cvr.kv_compact_needed != 0,
        .stopped_on_eos = cvr.stopped_on_eos != 0,
    };
    @memcpy(vr.accepted_nodes[0..cvr.accepted_nodes_len], cvr.accepted_nodes[0..cvr.accepted_nodes_len]);
    @memcpy(vr.emitted_tokens[0..cvr.emitted_len], cvr.emitted_tokens[0..cvr.emitted_len]);

    const kv_op = pool.commitSingleSlot(Handle.fromU64(cvr.slot_handle), cvr.round, &vr) catch |err| {
        return fromDrafterErr(err);
    };

    dst.* = .{
        .slot_handle = kv_op.slot_handle.toU64(),
        .kv_anchor_pos = kv_op.kv_anchor_pos,
        .kv_new_pos = kv_op.kv_new_pos,
        .kv_rewind_from = kv_op.kv_rewind_from,
        .kv_rewind_to = kv_op.kv_rewind_to,
        .accepted_drafts = kv_op.accepted_drafts,
        .emitted_len = kv_op.emitted_len,
        .compact_len = kv_op.compact_len,
        .kv_compact_needed = if (kv_op.kv_compact_needed) 1 else 0,
        .finished = if (kv_op.finished) 1 else 0,
        .compact_src_rows = kv_op.compact_src_rows,
    };
    return QD_OK;
}

fn batchPoolAbortSlotImpl(raw: ?*QdBatchPool, slot_handle: u64, round: u32) ApiError!c_int {
    const pool: *drafters_mod.BatchDraftPool = @ptrCast(@alignCast(raw orelse return error.InvalidArg));
    pool.abort(Handle.fromU64(slot_handle), round) catch |err| return fromDrafterErr(err);
    return QD_OK;
}

fn batchPoolResetImpl(raw: ?*QdBatchPool) void {
    const pool: *drafters_mod.BatchDraftPool = @ptrCast(@alignCast(raw orelse return));
    pool.reset();
}

fn dflash2CreateImpl(cfg_opt: ?*const QdDFlash2Config) ApiError!*QdDFlash2 {
    if (cfg_opt) |c| {
        try checkCallerAbi("qd_dflash2_create", c.abi_version);
    }
    const cfg: drafters_mod.DFlash2Config = if (cfg_opt) |c| .{
        .block_size = c.block_size,
        .mask_token_id = c.mask_token_id,
        .sliding_window = c.sliding_window,
        .is_causal = c.is_causal != 0,
        .anchor_row_drafts = c.anchor_row_drafts != 0,
        .selector_top_k = c.selector_top_k,
        .max_tree_nodes = c.max_tree_nodes,
        .edge_weight = c.edge_weight,
        .temperature = c.temperature,
    } else .{};
    const ctl = std.heap.c_allocator.create(drafters_mod.DFlash2Controller) catch return error.Alloc;
    errdefer std.heap.c_allocator.destroy(ctl);
    ctl.* = drafters_mod.DFlash2Controller.init(cfg) catch |err| return fromDrafterErr(err);
    return @ptrCast(ctl);
}

fn dflash2DestroyImpl(raw: ?*QdDFlash2) void {
    const ctl: *drafters_mod.DFlash2Controller = @ptrCast(@alignCast(raw orelse return));
    ctl.deinit();
    std.heap.c_allocator.destroy(ctl);
}

fn dflash2AttachImpl(raw: ?*QdDFlash2, raw_pool: ?*QdBatchPool) ApiError!c_int {
    const ctl: *drafters_mod.DFlash2Controller = @ptrCast(@alignCast(raw orelse return error.InvalidArg));
    const pool: *drafters_mod.BatchDraftPool = @ptrCast(@alignCast(raw_pool orelse return error.InvalidArg));
    ctl.attach(pool) catch |err| return fromDrafterErr(err);
    return QD_OK;
}

fn mtpCreateImpl(cfg_opt: ?*const QdMtpConfig) ApiError!*QdMtp {
    if (cfg_opt) |c| {
        try checkCallerAbi("qd_mtp_create", c.abi_version);
    }
    const cfg: drafters_mod.MtpConfig = if (cfg_opt) |c| .{
        .num_heads = c.num_heads,
        .top_k = c.top_k,
        .max_nodes = c.max_nodes,
        .min_branch_prob = c.min_branch_prob,
        .log_prob_threshold = c.log_prob_threshold,
        .preorder_flatten = c.preorder_flatten != 0,
        .depth_bounds = .{
            .min = if (c.min_depth > 0) c.min_depth else 1,
            .max = c.max_depth,
        },
    } else .{};
    const ctl = std.heap.c_allocator.create(drafters_mod.MtpController) catch return error.Alloc;
    errdefer std.heap.c_allocator.destroy(ctl);
    ctl.* = drafters_mod.MtpController.init(cfg) catch |err| return fromDrafterErr(err);
    return @ptrCast(ctl);
}

fn mtpDestroyImpl(raw: ?*QdMtp) void {
    const ctl: *drafters_mod.MtpController = @ptrCast(@alignCast(raw orelse return));
    ctl.deinit();
    std.heap.c_allocator.destroy(ctl);
}

fn mtpAttachImpl(raw: ?*QdMtp, raw_pool: ?*QdBatchPool) ApiError!c_int {
    const ctl: *drafters_mod.MtpController = @ptrCast(@alignCast(raw orelse return error.InvalidArg));
    const pool: *drafters_mod.BatchDraftPool = @ptrCast(@alignCast(raw_pool orelse return error.InvalidArg));
    ctl.attach(pool) catch |err| return fromDrafterErr(err);
    return QD_OK;
}

fn suffixIndexCreateImpl(max_tokens: usize) ApiError!*QdSuffixIndex {
    const idx = std.heap.c_allocator.create(lookup_mod.SuffixIndex) catch return error.Alloc;
    idx.* = lookup_mod.SuffixIndex.initWithConfig(std.heap.c_allocator, .{
        .max_tokens = if (max_tokens > 0) max_tokens else null,
    });
    return @ptrCast(idx);
}

fn suffixIndexDestroyImpl(raw: ?*QdSuffixIndex) void {
    const idx: *lookup_mod.SuffixIndex = @ptrCast(@alignCast(raw orelse return));
    idx.deinit();
    std.heap.c_allocator.destroy(idx);
}

fn suffixIndexResetImpl(raw: ?*QdSuffixIndex) void {
    const idx: *lookup_mod.SuffixIndex = @ptrCast(@alignCast(raw orelse return));
    idx.reset();
}

fn suffixIndexDeferPromptImpl(raw: ?*QdSuffixIndex, tokens: ?[*]const i32, len: usize) ApiError!c_int {
    const idx: *lookup_mod.SuffixIndex = @ptrCast(@alignCast(raw orelse return error.InvalidArg));
    if (len == 0) return QD_OK;
    const tp = tokens orelse return error.InvalidArg;
    const u32_buf = std.heap.c_allocator.alloc(u32, len) catch return error.Alloc;
    defer std.heap.c_allocator.free(u32_buf);
    for (tp[0..len], 0..) |tok, i| u32_buf[i] = @bitCast(tok);
    idx.deferPrompt(u32_buf) catch return error.Alloc;
    return QD_OK;
}

fn suffixIndexExtendImpl(raw: ?*QdSuffixIndex, tokens: ?[*]const i32, len: usize) ApiError!c_int {
    const idx: *lookup_mod.SuffixIndex = @ptrCast(@alignCast(raw orelse return error.InvalidArg));
    if (len == 0) return QD_OK;
    const tp = tokens orelse return error.InvalidArg;
    idx.extendI32(tp[0..len]) catch return error.Alloc;
    return QD_OK;
}

fn suffixIndexTailAgreementImpl(raw: ?*const QdSuffixIndex) ApiError!u32 {
    const idx: *const lookup_mod.SuffixIndex = @ptrCast(@alignCast(raw orelse return error.InvalidArg));
    return idx.tailAgreement();
}

fn suffixIndexCopyAheadTreeImpl(
    raw: ?*QdSuffixIndex,
    anchor_token: i32,
    max_draft: u32,
    min_suffix: u32,
    raw_tree: ?*QdTree,
    out_suffix: ?*u32,
) ApiError!c_int {
    const idx: *lookup_mod.SuffixIndex = @ptrCast(@alignCast(raw orelse return error.InvalidArg));
    const tree: *tree_mod.TreeDraft = @ptrCast(@alignCast(raw_tree orelse return error.InvalidArg));
    const m = idx.copyAheadTree(anchor_token, max_draft, min_suffix, tree) catch |err| switch (err) {
        error.OutOfMemory => return error.Alloc,
        error.InvalidConfig, error.NgramLenTooLarge => return error.InvalidArg,
        else => return error.InvalidTree,
    };
    if (m) |match| {
        if (out_suffix) |os| os.* = match.suffix;
        return @intCast(match.draft.len);
    }
    if (out_suffix) |os| os.* = 0;
    return 0;
}

fn roundSessionCreateImpl(
    cfg_opt: ?*const QdRoundSessionConfig,
    fixed_ladder: ?[*:0]const u8,
    prompt_tokens: ?[*]const i32,
    prompt_tokens_len: usize,
    eos_tokens: ?[*]const i32,
    eos_len: usize,
) ApiError!*QdRoundSession {
    const c = cfg_opt orelse return error.InvalidArg;
    try checkCallerAbi("qd_round_session_create", c.abi_version);

    const acc_mode: verify_mod.AcceptanceMode = switch (c.acceptance_mode) {
        QD_ACCEPT_EXACT => .exact,
        QD_ACCEPT_TYPICAL => blk: {
            const eps = if (c.acceptance_eps == 0.0) @as(f32, 1.0) else c.acceptance_eps;
            if (!std.math.isFinite(c.acceptance_value) or c.acceptance_value <= 0.0 or
                !std.math.isFinite(eps) or eps <= 0.0)
            {
                return error.InvalidArg;
            }
            break :blk .{ .typical = .{ .delta = c.acceptance_value, .eps = eps } };
        },
        QD_ACCEPT_TOKENV3 => blk: {
            if (!std.math.isFinite(c.acceptance_value) or c.acceptance_value < 0.0 or c.acceptance_value > 1.0) {
                return error.InvalidArg;
            }
            break :blk .{ .tokenv3 = c.acceptance_value };
        },
        else => return error.InvalidArg,
    };

    const ladder: ?rounds_mod.RoundLadder = if (fixed_ladder) |fl|
        rounds_mod.RoundLadder.parseFixed(std.mem.span(fl)) catch return error.InvalidArg
    else
        null;

    const eos_slice: []const i32 = if (eos_len == 0)
        &.{}
    else if (eos_tokens) |ep|
        ep[0..eos_len]
    else
        return error.InvalidArg;

    var prompt_u32: ?[]u32 = null;
    defer if (prompt_u32) |buf| std.heap.c_allocator.free(buf);
    if (prompt_tokens_len > 0) {
        const pp = prompt_tokens orelse return error.InvalidArg;
        const buf = std.heap.c_allocator.alloc(u32, prompt_tokens_len) catch return error.Alloc;
        for (pp[0..prompt_tokens_len], 0..) |tok, i| buf[i] = @bitCast(tok);
        prompt_u32 = buf;
    }

    const sess = std.heap.c_allocator.create(session_mod.RoundSession) catch return error.Alloc;
    errdefer std.heap.c_allocator.destroy(sess);
    sess.* = session_mod.RoundSession.init(std.heap.c_allocator, .{
        .prompt_len = c.prompt_len,
        .max_tokens = c.max_tokens,
        .context_window = c.context_window,
        .raw_block = c.raw_block,
        .first_token = c.first_token,
        .eos_tokens = eos_slice,
        .sampling = .{
            .temperature = c.temperature,
            .top_k = c.top_k,
            .penalized = c.penalized != 0,
            .has_constraint = c.has_constraint != 0,
            .logprobs_n = c.logprobs_n,
            .thinking_temperature = if (c.has_thinking_temperature != 0) c.thinking_temperature else null,
        },
        .acceptance_mode = acc_mode,
        .ladder = ladder,
        .every_round = c.every_round != 0,
        .depth_bounds = .{
            .min = if (c.min_depth > 0) c.min_depth else 1,
            .max = c.max_depth,
        },
        .prompt_tokens = prompt_u32 orelse &.{},
        .defer_prompt_index = c.defer_prompt_index != 0,
    }) catch |err| return fromSessionErr(err);
    return @ptrCast(sess);
}

fn roundSessionDestroyImpl(raw: ?*QdRoundSession) void {
    const sess: *session_mod.RoundSession = @ptrCast(@alignCast(raw orelse return));
    sess.deinit();
    std.heap.c_allocator.destroy(sess);
}

fn roundSessionIsActiveImpl(raw: ?*const QdRoundSession) ApiError!bool {
    const sess: *const session_mod.RoundSession = @ptrCast(@alignCast(raw orelse return error.InvalidArg));
    return sess.isActive();
}

fn roundSessionStaysPlainImpl(raw: ?*const QdRoundSession) ApiError!bool {
    const sess: *const session_mod.RoundSession = @ptrCast(@alignCast(raw orelse return error.InvalidArg));
    return sess.staysPlain();
}

fn roundSessionRoundBudgetImpl(raw: ?*const QdRoundSession) ApiError!u32 {
    const sess: *const session_mod.RoundSession = @ptrCast(@alignCast(raw orelse return error.InvalidArg));
    return sess.roundBudget();
}

fn roundSessionPlanRoundImpl(
    raw: ?*QdRoundSession,
    out_plan: ?*QdRoundPlan,
    out_copy_tree: ?*QdTree,
) ApiError!c_int {
    const sess: *session_mod.RoundSession = @ptrCast(@alignCast(raw orelse return error.InvalidArg));
    const dst = out_plan orelse return error.InvalidArg;
    const plan = sess.planRound() catch |err| return fromSessionErr(err);
    const eff_mode = encodeAcceptanceMode(sess.effectiveAcceptanceMode(&plan));
    switch (plan) {
        .plain => dst.* = .{
            .kind = QD_ROUND_PLAN_PLAIN,
            .effective_acceptance_mode = eff_mode,
            .drafts_or_cap = 0,
            .suffix = 0,
        },
        .copy => |cp| {
            if (out_copy_tree) |raw_t| {
                const t: *tree_mod.TreeDraft = @ptrCast(@alignCast(raw_t));
                t.* = cp.tree;
            }
            dst.* = .{
                .kind = QD_ROUND_PLAN_COPY,
                .effective_acceptance_mode = eff_mode,
                .drafts_or_cap = cp.drafts,
                .suffix = cp.suffix,
            };
        },
        .draft => |dr| dst.* = .{
            .kind = QD_ROUND_PLAN_DRAFT,
            .effective_acceptance_mode = eff_mode,
            .drafts_or_cap = dr.cap,
            .suffix = 0,
        },
    }
    return QD_OK;
}

fn roundSessionCommitPlainImpl(
    raw: ?*QdRoundSession,
    next_token: i32,
    eos_tokens: ?[*]const i32,
    eos_len: usize,
    out_commit: ?*QdSinkCommitPlan,
) ApiError!c_int {
    const sess: *session_mod.RoundSession = @ptrCast(@alignCast(raw orelse return error.InvalidArg));
    const dst = out_commit orelse return error.InvalidArg;
    const eos_slice: []const i32 = if (eos_len == 0)
        &.{}
    else if (eos_tokens) |ep|
        ep[0..eos_len]
    else
        return error.InvalidArg;
    const commit = sess.commitPlain(next_token, eos_slice) catch |err| return fromSessionErr(err);
    copySinkCommitToC(&commit, dst);
    return QD_OK;
}

fn roundSessionCommitVerifyImpl(
    raw: ?*QdRoundSession,
    c_plan: ?*const QdRoundPlan,
    c_verify_res: ?*const QdVerifyResult,
    verified_drafts: u32,
    eos_tokens: ?[*]const i32,
    eos_len: usize,
    out_commit: ?*QdSinkCommitPlan,
) ApiError!c_int {
    const sess: *session_mod.RoundSession = @ptrCast(@alignCast(raw orelse return error.InvalidArg));
    const cp = c_plan orelse return error.InvalidArg;
    const cvr = c_verify_res orelse return error.InvalidArg;
    const dst = out_commit orelse return error.InvalidArg;
    const eos_slice: []const i32 = if (eos_len == 0)
        &.{}
    else if (eos_tokens) |ep|
        ep[0..eos_len]
    else
        return error.InvalidArg;

    if (cvr.accepted_nodes_len > tree_mod.MAX_TREE_NODES or cvr.emitted_len > tree_mod.MAX_TREE_NODES) {
        return error.InvalidShape;
    }

    const zig_plan: session_mod.RoundPlan = switch (cp.kind) {
        QD_ROUND_PLAN_PLAIN => return error.InvalidState,
        QD_ROUND_PLAN_COPY => .{ .copy = .{
            .drafts = cp.drafts_or_cap,
            .suffix = cp.suffix,
            .tree = .{},
        } },
        QD_ROUND_PLAN_DRAFT => .{ .draft = .{
            .cap = cp.drafts_or_cap,
            .round_ms = &.{},
        } },
        else => return error.InvalidArg,
    };

    var vr: verify_mod.VerifyResult = .{
        .accepted_nodes_len = cvr.accepted_nodes_len,
        .emitted_len = cvr.emitted_len,
        .terminal_node = cvr.terminal_node,
        .bonus_token = cvr.bonus_token,
        .kv_compact_needed = cvr.kv_compact_needed != 0,
        .stopped_on_eos = cvr.stopped_on_eos != 0,
    };
    @memcpy(vr.accepted_nodes[0..cvr.accepted_nodes_len], cvr.accepted_nodes[0..cvr.accepted_nodes_len]);
    @memcpy(vr.emitted_tokens[0..cvr.emitted_len], cvr.emitted_tokens[0..cvr.emitted_len]);

    const commit = sess.commitVerifyResult(&zig_plan, &vr, verified_drafts, eos_slice) catch |err| {
        return fromSessionErr(err);
    };
    copySinkCommitToC(&commit, dst);
    return QD_OK;
}

// ── Error & Version Exports ──────────────────────────────────────────────────

pub export fn qd_last_error() callconv(.c) [*:0]const u8 {
    return Err.getCString();
}

pub export fn qd_version() callconv(.c) u32 {
    return Err.callValue(u32, versionImpl, .{});
}

pub export fn qd_abi_version() callconv(.c) u32 {
    return Err.callValue(u32, abiVersionImpl, .{});
}

pub export fn qd_check_abi(caller_abi_version: u32) callconv(.c) c_int {
    return Err.callStatus("qd_check_abi", mapApiErr, checkAbiImpl, .{caller_abi_version});
}

pub export fn qd_version_string() callconv(.c) [*:0]const u8 {
    return Err.callValue([*:0]const u8, versionStringImpl, .{});
}

// ── Tree Exports (`qd_tree_*`) ───────────────────────────────────────────────

pub export fn qd_tree_create() callconv(.c) ?*QdTree {
    return Err.callPtr(*QdTree, "qd_tree_create", treeCreateImpl, .{});
}

pub export fn qd_tree_destroy(raw: ?*QdTree) callconv(.c) void {
    Err.callValue(void, treeDestroyImpl, .{raw});
}

pub export fn qd_tree_reset(raw: ?*QdTree, root_token: i32) callconv(.c) c_int {
    return Err.callStatus("qd_tree_reset", mapApiErr, treeResetImpl, .{ raw, root_token });
}

pub export fn qd_tree_add_child(
    raw: ?*QdTree,
    parent_idx: u16,
    token_id: i32,
    draft_prob: f32,
    out_node_idx: ?*u16,
) callconv(.c) c_int {
    return Err.callStatus("qd_tree_add_child", mapApiErr, treeAddChildImpl, .{
        raw,
        parent_idx,
        token_id,
        draft_prob,
        out_node_idx,
    });
}

pub export fn qd_tree_from_linear(
    raw: ?*QdTree,
    root_token: i32,
    draft_tokens: ?[*]const i32,
    draft_len: usize,
) callconv(.c) c_int {
    return Err.callStatus("qd_tree_from_linear", mapApiErr, treeFromLinearImpl, .{
        raw,
        root_token,
        draft_tokens,
        draft_len,
    });
}

pub export fn qd_tree_from_parents(
    raw: ?*QdTree,
    tokens: ?[*]const i32,
    parents: ?[*]const i32,
    probs: ?[*]const f32,
    count: usize,
) callconv(.c) c_int {
    return Err.callStatus("qd_tree_from_parents", mapApiErr, treeFromParentsImpl, .{
        raw,
        tokens,
        parents,
        probs,
        count,
    });
}

pub export fn qd_tree_len(raw: ?*const QdTree) callconv(.c) u16 {
    return Err.callOrDefault(u16, "qd_tree_len", 0, treeLenImpl, .{raw});
}

pub export fn qd_tree_max_depth(raw: ?*const QdTree) callconv(.c) u16 {
    return Err.callOrDefault(u16, "qd_tree_max_depth", 0, treeMaxDepthImpl, .{raw});
}

pub export fn qd_tree_fill_tokens_positions(
    raw: ?*const QdTree,
    base_pos: i32,
    out_tokens: ?[*]i32,
    out_positions: ?[*]i32,
    cap: usize,
) callconv(.c) c_int {
    return Err.callStatus("qd_tree_fill_tokens_positions", mapApiErr, treeFillTokensPositionsImpl, .{
        raw,
        base_pos,
        out_tokens,
        out_positions,
        cap,
    });
}

pub export fn qd_tree_build_mask_u8(
    raw: ?*const QdTree,
    out_mask: ?[*]u8,
    cap: usize,
) callconv(.c) c_int {
    return Err.callStatus("qd_tree_build_mask_u8", mapApiErr, treeBuildMaskU8Impl, .{ raw, out_mask, cap });
}

pub export fn qd_tree_build_mask_bitset(
    raw: ?*const QdTree,
    out_words: ?[*]u64,
    words_per_row: usize,
    cap_words: usize,
) callconv(.c) c_int {
    return Err.callStatus("qd_tree_build_mask_bitset", mapApiErr, treeBuildMaskBitsetImpl, .{
        raw,
        out_words,
        words_per_row,
        cap_words,
    });
}

pub export fn qd_tree_extract_path(
    raw: ?*const QdTree,
    leaf_idx: u16,
    out_nodes: ?[*]u16,
    cap: usize,
    out_len: ?*usize,
) callconv(.c) c_int {
    return Err.callStatus("qd_tree_extract_path", mapApiErr, treeExtractPathImpl, .{
        raw,
        leaf_idx,
        out_nodes,
        cap,
        out_len,
    });
}

pub export fn qd_tree_is_linear_chain(raw: ?*const QdTree) callconv(.c) bool {
    return Err.callOrDefault(bool, "qd_tree_is_linear_chain", false, treeIsLinearChainImpl, .{raw});
}

pub export fn qd_tree_fill_gdn_table(
    raw: ?*const QdTree,
    out_table: ?[*]i32,
    cap: usize,
) callconv(.c) c_int {
    return Err.callStatus("qd_tree_fill_gdn_table", mapApiErr, treeFillGdnTableImpl, .{ raw, out_table, cap });
}

pub export fn qd_tree_fill_caps(
    raw: ?*const QdTree,
    out_caps: ?[*]f32,
    cap: usize,
) callconv(.c) c_int {
    return Err.callStatus("qd_tree_fill_caps", mapApiErr, treeFillCapsImpl, .{ raw, out_caps, cap });
}

pub export fn qd_tree_expand_best_first(
    anchor_token: i32,
    cand_tokens: ?[*]const i32,
    edge_probs: ?[*]const f32,
    depth_cap: usize,
    top_k: usize,
    budget: ?*const QdTreeBudget,
    calib: ?*const QdCalibParams,
    stop_tokens: ?[*]const i32,
    stop_len: usize,
    out_tree: ?*QdTree,
) callconv(.c) c_int {
    return Err.callStatus("qd_tree_expand_best_first", mapApiErr, treeExpandBestFirstImpl, .{
        anchor_token,
        cand_tokens,
        edge_probs,
        depth_cap,
        top_k,
        budget,
        calib,
        stop_tokens,
        stop_len,
        out_tree,
    });
}

// ── Verify Exports (`qd_verify_*`) ───────────────────────────────────────────

pub export fn qd_verify_philox_uniform(request_id: u64, round_id: u64, sub_index: u32) callconv(.c) f32 {
    return Err.callValue(f32, verifyPhiloxUniformImpl, .{ request_id, round_id, sub_index });
}

pub export fn qd_verify_greedy(
    raw_tree: ?*const QdTree,
    target_argmax: ?[*]const i32,
    target_len: usize,
    eos_tokens: ?[*]const i32,
    eos_len: usize,
    max_emit: usize,
    out_res: ?*QdVerifyResult,
) callconv(.c) c_int {
    return Err.callStatus("qd_verify_greedy", mapApiErr, verifyGreedyImpl, .{
        raw_tree,
        target_argmax,
        target_len,
        eos_tokens,
        eos_len,
        max_emit,
        out_res,
    });
}

pub export fn qd_verify_stochastic_vocab(
    raw_tree: ?*const QdTree,
    vocab_size: usize,
    target_probs: ?[*]const f32,
    draft_probs: ?[*]const f32,
    proposal_kind: u32,
    request_id: u64,
    round_id: u64,
    eos_tokens: ?[*]const i32,
    eos_len: usize,
    max_emit: usize,
    out_res: ?*QdVerifyResult,
) callconv(.c) c_int {
    return Err.callStatus("qd_verify_stochastic_vocab", mapApiErr, verifyStochasticVocabImpl, .{
        raw_tree,
        vocab_size,
        target_probs,
        draft_probs,
        proposal_kind,
        request_id,
        round_id,
        eos_tokens,
        eos_len,
        max_emit,
        out_res,
    });
}

// ── Planner Exports (`qd_planner_*`) ─────────────────────────────────────────

pub export fn qd_planner_create(cfg_opt: ?*const QdPlannerConfig) callconv(.c) ?*QdPlanner {
    return Err.callPtr(*QdPlanner, "qd_planner_create", plannerCreateImpl, .{cfg_opt});
}

pub export fn qd_planner_destroy(raw: ?*QdPlanner) callconv(.c) void {
    Err.callValue(void, plannerDestroyImpl, .{raw});
}

pub export fn qd_planner_reset(raw: ?*QdPlanner) callconv(.c) void {
    Err.callValue(void, plannerResetImpl, .{raw});
}

pub export fn qd_planner_record_round(
    raw: ?*QdPlanner,
    active_lanes: u16,
    width: u8,
    round_ms: f32,
    accepted_tokens_sum: u32,
    compiled_or_repacked: bool,
) callconv(.c) c_int {
    return Err.callStatus("qd_planner_record_round", mapApiErr, plannerRecordRoundImpl, .{
        raw,
        active_lanes,
        width,
        round_ms,
        accepted_tokens_sum,
        compiled_or_repacked,
    });
}

pub export fn qd_planner_record_draft_outcome(
    raw: ?*QdPlanner,
    slot_handle: u64,
    raw_probs: ?[*]const f32,
    prob_len: usize,
    accepted_drafts: usize,
    is_sampled: bool,
) callconv(.c) c_int {
    return Err.callStatus("qd_planner_record_draft_outcome", mapApiErr, plannerRecordDraftOutcomeImpl, .{
        raw,
        slot_handle,
        raw_probs,
        prob_len,
        accepted_drafts,
        is_sampled,
    });
}

pub export fn qd_planner_choose_width(
    raw: ?*QdPlanner,
    active_lanes: u16,
    current_w: u8,
    min_w: u8,
    max_w: u8,
    is_sampled: bool,
    out_dec: ?*QdWidthDecision,
) callconv(.c) c_int {
    return Err.callStatus("qd_planner_choose_width", mapApiErr, plannerChooseWidthImpl, .{
        raw,
        active_lanes,
        current_w,
        min_w,
        max_w,
        is_sampled,
        out_dec,
    });
}

pub export fn qd_planner_allocate_splash_tree(
    raw: ?*const QdPlanner,
    node_budget: u16,
    max_depth: u16,
    max_branch: u16,
    rank_decay: f32,
    min_marginal_ev: f32,
    depth_probs: ?[*]const f32,
    depth_probs_len: usize,
    is_sampled: bool,
    out_budget: ?*QdSplashBudgetResult,
) callconv(.c) c_int {
    return Err.callStatus("qd_planner_allocate_splash_tree", mapApiErr, plannerAllocateSplashTreeImpl, .{
        raw,
        node_budget,
        max_depth,
        max_branch,
        rank_decay,
        min_marginal_ev,
        depth_probs,
        depth_probs_len,
        is_sampled,
        out_budget,
    });
}

pub export fn qd_planner_set_dflash2_prior(raw: ?*QdPlanner) callconv(.c) c_int {
    return Err.callStatus("qd_planner_set_dflash2_prior", mapApiErr, plannerSetDflash2PriorImpl, .{raw});
}

pub export fn qd_planner_record_tree_outcome(
    raw: ?*QdPlanner,
    raw_tree: ?*const QdTree,
    target_tokens: ?[*]const i32,
    target_len: usize,
    is_sampled: bool,
) callconv(.c) c_int {
    return Err.callStatus("qd_planner_record_tree_outcome", mapApiErr, plannerRecordTreeOutcomeImpl, .{
        raw,
        raw_tree,
        target_tokens,
        target_len,
        is_sampled,
    });
}

pub export fn qd_planner_get_calib_params(
    raw: ?*const QdPlanner,
    is_sampled: bool,
    out_params: ?*QdCalibParams,
) callconv(.c) c_int {
    return Err.callStatus("qd_planner_get_calib_params", mapApiErr, plannerGetCalibParamsImpl, .{
        raw,
        is_sampled,
        out_params,
    });
}

// ── N-gram Drafter Exports (`qd_ngram_*`) ────────────────────────────────────

pub export fn qd_ngram_create(min_order: u8, max_order: u8, table_pow2: u8) callconv(.c) ?*QdNgram {
    return Err.callPtr(*QdNgram, "qd_ngram_create", ngramCreateImpl, .{ min_order, max_order, table_pow2 });
}

pub export fn qd_ngram_destroy(raw: ?*QdNgram) callconv(.c) void {
    Err.callValue(void, ngramDestroyImpl, .{raw});
}

pub export fn qd_ngram_reset(raw: ?*QdNgram) callconv(.c) void {
    Err.callValue(void, ngramResetImpl, .{raw});
}

pub export fn qd_ngram_ingest(raw: ?*QdNgram, tokens: ?[*]const i32, len: usize) callconv(.c) c_int {
    return Err.callStatus("qd_ngram_ingest", mapApiErr, ngramIngestImpl, .{ raw, tokens, len });
}

pub export fn qd_ngram_lookup(
    raw: ?*const QdNgram,
    tail: ?[*]const i32,
    tail_len: usize,
    max_draft: usize,
    out_draft: ?[*]i32,
    out_matched_order: ?*u8,
) callconv(.c) c_int {
    return Err.callStatus("qd_ngram_lookup", mapApiErr, ngramLookupImpl, .{
        raw,
        tail,
        tail_len,
        max_draft,
        out_draft,
        out_matched_order,
    });
}

// ── Batched Pool Coordinator Exports (`qd_batch_pool_*`) ─────────────────────

pub export fn qd_batch_pool_create(max_slots: u16) callconv(.c) ?*QdBatchPool {
    return Err.callPtr(*QdBatchPool, "qd_batch_pool_create", batchPoolCreateImpl, .{max_slots});
}

pub export fn qd_batch_pool_destroy(raw: ?*QdBatchPool) callconv(.c) void {
    Err.callValue(void, batchPoolDestroyImpl, .{raw});
}

pub export fn qd_batch_pool_register_slot(
    raw: ?*QdBatchPool,
    cfg: ?*const QdSlotConfig,
    out_handle: ?*u64,
) callconv(.c) c_int {
    return Err.callStatus("qd_batch_pool_register_slot", mapApiErr, batchPoolRegisterSlotImpl, .{
        raw,
        cfg,
        out_handle,
    });
}

pub export fn qd_batch_pool_remove_slot(raw: ?*QdBatchPool, slot_handle: u64) callconv(.c) c_int {
    return Err.callStatus("qd_batch_pool_remove_slot", mapApiErr, batchPoolRemoveSlotImpl, .{
        raw,
        slot_handle,
    });
}

pub export fn qd_batch_pool_active_count(raw: ?*const QdBatchPool) callconv(.c) u16 {
    return Err.callOrDefault(u16, "qd_batch_pool_active_count", 0, batchPoolActiveCountImpl, .{raw});
}

pub export fn qd_batch_pool_pack_trees(
    raw: ?*QdBatchPool,
    slot_handles: ?[*]const u64,
    trees: ?[*]const ?*const QdTree,
    num_slots: usize,
    pad_uniform: bool,
    out_tokens: ?[*]i32,
    out_positions: ?[*]i32,
    out_parents: ?[*]i32,
    out_cap: usize,
    out_slots: ?[*]QdPackedSlot,
    out_info: ?*QdPackedBatchInfo,
) callconv(.c) c_int {
    return Err.callStatus("qd_batch_pool_pack_trees", mapApiErr, batchPoolPackTreesImpl, .{
        raw,
        slot_handles,
        trees,
        num_slots,
        pad_uniform,
        out_tokens,
        out_positions,
        out_parents,
        out_cap,
        out_slots,
        out_info,
    });
}

pub export fn qd_batch_pool_commit_slot(
    raw: ?*QdBatchPool,
    c_verify_res: ?*const QdVerifyResult,
    out_kv_op: ?*QdSlotKvOp,
) callconv(.c) c_int {
    return Err.callStatus("qd_batch_pool_commit_slot", mapApiErr, batchPoolCommitSlotImpl, .{
        raw,
        c_verify_res,
        out_kv_op,
    });
}

pub export fn qd_batch_pool_abort_slot(raw: ?*QdBatchPool, slot_handle: u64, round: u32) callconv(.c) c_int {
    return Err.callStatus("qd_batch_pool_abort_slot", mapApiErr, batchPoolAbortSlotImpl, .{
        raw,
        slot_handle,
        round,
    });
}

pub export fn qd_batch_pool_reset(raw: ?*QdBatchPool) callconv(.c) void {
    Err.callValue(void, batchPoolResetImpl, .{raw});
}

// ── DFlash2 & MTP Controller Exports (`qd_dflash2_*`, `qd_mtp_*`) ────────────

pub export fn qd_dflash2_create(cfg_opt: ?*const QdDFlash2Config) callconv(.c) ?*QdDFlash2 {
    return Err.callPtr(*QdDFlash2, "qd_dflash2_create", dflash2CreateImpl, .{cfg_opt});
}

pub export fn qd_dflash2_destroy(raw: ?*QdDFlash2) callconv(.c) void {
    Err.callValue(void, dflash2DestroyImpl, .{raw});
}

pub export fn qd_dflash2_attach(raw: ?*QdDFlash2, raw_pool: ?*QdBatchPool) callconv(.c) c_int {
    return Err.callStatus("qd_dflash2_attach", mapApiErr, dflash2AttachImpl, .{ raw, raw_pool });
}

pub export fn qd_mtp_create(cfg_opt: ?*const QdMtpConfig) callconv(.c) ?*QdMtp {
    return Err.callPtr(*QdMtp, "qd_mtp_create", mtpCreateImpl, .{cfg_opt});
}

pub export fn qd_mtp_destroy(raw: ?*QdMtp) callconv(.c) void {
    Err.callValue(void, mtpDestroyImpl, .{raw});
}

pub export fn qd_mtp_attach(raw: ?*QdMtp, raw_pool: ?*QdBatchPool) callconv(.c) c_int {
    return Err.callStatus("qd_mtp_attach", mapApiErr, mtpAttachImpl, .{ raw, raw_pool });
}

// ── SuffixIndex Exports (`qd_suffix_index_*`) ────────────────────────────────

pub export fn qd_suffix_index_create(max_tokens: usize) callconv(.c) ?*QdSuffixIndex {
    return Err.callPtr(*QdSuffixIndex, "qd_suffix_index_create", suffixIndexCreateImpl, .{max_tokens});
}

pub export fn qd_suffix_index_destroy(raw: ?*QdSuffixIndex) callconv(.c) void {
    Err.callValue(void, suffixIndexDestroyImpl, .{raw});
}

pub export fn qd_suffix_index_reset(raw: ?*QdSuffixIndex) callconv(.c) void {
    Err.callValue(void, suffixIndexResetImpl, .{raw});
}

pub export fn qd_suffix_index_defer_prompt(
    raw: ?*QdSuffixIndex,
    tokens: ?[*]const i32,
    len: usize,
) callconv(.c) c_int {
    return Err.callStatus("qd_suffix_index_defer_prompt", mapApiErr, suffixIndexDeferPromptImpl, .{
        raw,
        tokens,
        len,
    });
}

pub export fn qd_suffix_index_extend(
    raw: ?*QdSuffixIndex,
    tokens: ?[*]const i32,
    len: usize,
) callconv(.c) c_int {
    return Err.callStatus("qd_suffix_index_extend", mapApiErr, suffixIndexExtendImpl, .{
        raw,
        tokens,
        len,
    });
}

pub export fn qd_suffix_index_tail_agreement(raw: ?*const QdSuffixIndex) callconv(.c) u32 {
    return Err.callOrDefault(u32, "qd_suffix_index_tail_agreement", 0, suffixIndexTailAgreementImpl, .{raw});
}

pub export fn qd_suffix_index_copy_ahead_tree(
    raw: ?*QdSuffixIndex,
    anchor_token: i32,
    max_draft: u32,
    min_suffix: u32,
    out_tree: ?*QdTree,
    out_suffix: ?*u32,
) callconv(.c) c_int {
    return Err.callStatus("qd_suffix_index_copy_ahead_tree", mapApiErr, suffixIndexCopyAheadTreeImpl, .{
        raw,
        anchor_token,
        max_draft,
        min_suffix,
        out_tree,
        out_suffix,
    });
}

// ── RoundSession Exports (`qd_round_session_*`) ──────────────────────────────

pub export fn qd_round_session_create(
    cfg_opt: ?*const QdRoundSessionConfig,
    fixed_ladder: ?[*:0]const u8,
    prompt_tokens: ?[*]const i32,
    prompt_tokens_len: usize,
    eos_tokens: ?[*]const i32,
    eos_len: usize,
) callconv(.c) ?*QdRoundSession {
    return Err.callPtr(*QdRoundSession, "qd_round_session_create", roundSessionCreateImpl, .{
        cfg_opt,
        fixed_ladder,
        prompt_tokens,
        prompt_tokens_len,
        eos_tokens,
        eos_len,
    });
}

pub export fn qd_round_session_destroy(raw: ?*QdRoundSession) callconv(.c) void {
    Err.callValue(void, roundSessionDestroyImpl, .{raw});
}

pub export fn qd_round_session_is_active(raw: ?*const QdRoundSession) callconv(.c) bool {
    return Err.callOrDefault(bool, "qd_round_session_is_active", false, roundSessionIsActiveImpl, .{raw});
}

pub export fn qd_round_session_stays_plain(raw: ?*const QdRoundSession) callconv(.c) bool {
    return Err.callOrDefault(bool, "qd_round_session_stays_plain", true, roundSessionStaysPlainImpl, .{raw});
}

pub export fn qd_round_session_round_budget(raw: ?*const QdRoundSession) callconv(.c) u32 {
    return Err.callOrDefault(u32, "qd_round_session_round_budget", 0, roundSessionRoundBudgetImpl, .{raw});
}

pub export fn qd_round_session_plan_round(
    raw: ?*QdRoundSession,
    out_plan: ?*QdRoundPlan,
    out_copy_tree: ?*QdTree,
) callconv(.c) c_int {
    return Err.callStatus("qd_round_session_plan_round", mapApiErr, roundSessionPlanRoundImpl, .{
        raw,
        out_plan,
        out_copy_tree,
    });
}

pub export fn qd_round_session_commit_plain(
    raw: ?*QdRoundSession,
    next_token: i32,
    eos_tokens: ?[*]const i32,
    eos_len: usize,
    out_commit: ?*QdSinkCommitPlan,
) callconv(.c) c_int {
    return Err.callStatus("qd_round_session_commit_plain", mapApiErr, roundSessionCommitPlainImpl, .{
        raw,
        next_token,
        eos_tokens,
        eos_len,
        out_commit,
    });
}

pub export fn qd_round_session_commit_verify(
    raw: ?*QdRoundSession,
    plan: ?*const QdRoundPlan,
    verify_res: ?*const QdVerifyResult,
    verified_drafts: u32,
    eos_tokens: ?[*]const i32,
    eos_len: usize,
    out_commit: ?*QdSinkCommitPlan,
) callconv(.c) c_int {
    return Err.callStatus("qd_round_session_commit_verify", mapApiErr, roundSessionCommitVerifyImpl, .{
        raw,
        plan,
        verify_res,
        verified_drafts,
        eos_tokens,
        eos_len,
        out_commit,
    });
}
