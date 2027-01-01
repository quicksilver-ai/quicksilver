// SPDX-License-Identifier: Apache-2.0
//
// Quickdraft Public C ABI v5 — Speculative Decoding, Tree Drafting, EV Width Planning & Request Pool (`libquickdraft`).
// 100% deterministic, zero-UB, pinned struct layouts usable from C, C++, Zig, Rust, Python (ctypes/cffi), and Swift.
//
// ABI & Handle/Error Contract:
// - ABI v5 (`QD_ABI_VERSION == 5`) is a hard breaking change with no v4
//   compatibility shims. Every dynamically loaded or FFI caller MUST call
//   `qd_check_abi(QD_ABI_VERSION)` and verify `QD_OK` before passing any struct
//   (`QdPlannerConfig`, `QdSlotConfig`, `QdVerifyResult`, ...) or calling any other `qd_*` function.
// - Pool slot handles are opaque generation-tagged `uint64_t` values (`QD_HANDLE_INVALID` = invalid sentinel;
//   generation 0 is always invalid).
// - Every failing C call records a non-empty thread-local diagnostic readable via `qd_last_error()`;
//   every succeeding call clears the calling thread's last-error slot.
#ifndef QUICKDRAFT_H
#define QUICKDRAFT_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define QD_ABI_VERSION               5u
#define QD_MAX_TREE_NODES            512u
#define QD_MAX_TRACKED_DEPTH         16u
#define QD_SPLASH_TREE_CHILDREN      4u
#define QD_SPLASH_TARGET_VERIFY_ROWS 16u
// The largest `max_slots` of a pool. It is no size for an array.
#define QD_MAX_POOL_SLOTS     65534u
#define QD_HANDLE_INVALID     UINT64_C(0x00000000FFFFFFFF)

// `max_emit` of `qd_verify_greedy` and `qd_verify_stochastic_vocab` for "no limit".
#define QD_EMIT_NO_LIMIT      SIZE_MAX

// Status codes returned by `qd_*` functions.
#define QD_OK                 0
#define QD_ERR_INVALID_ARG   (-1)
#define QD_ERR_FULL          (-2)
#define QD_ERR_INVALID_SHAPE (-3)
#define QD_ERR_EMPTY         (-4)
#define QD_ERR_ALLOC         (-5)
#define QD_ERR_NOT_FOUND     (-6)
#define QD_ERR_INVALID_TREE  (-7)
#define QD_ERR_INVALID_STATE (-8)
#define QD_ERR_STALE_SLOT    (-9)

typedef enum QdDrafterKind {
    QD_DRAFTER_DFLASH2 = 0,
    QD_DRAFTER_MTP     = 1,
    QD_DRAFTER_NGRAM   = 2,
} QdDrafterKind;

typedef enum QdProposalKind {
    QD_PROPOSAL_POINT_MASS = 0,
    QD_PROPOSAL_Q_ROWS     = 1,
} QdProposalKind;

typedef enum QdAcceptanceMode {
    QD_ACCEPT_EXACT   = 0,
    QD_ACCEPT_TYPICAL = 1,
    QD_ACCEPT_TOKENV3 = 2,
} QdAcceptanceMode;

typedef enum QdRoundPlanKind {
    QD_ROUND_PLAN_PLAIN = 0,
    QD_ROUND_PLAN_COPY  = 1,
    QD_ROUND_PLAN_DRAFT = 2,
} QdRoundPlanKind;

typedef enum QdFinishReason {
    QD_FINISH_NONE          = 0,
    QD_FINISH_STOP          = 1,
    QD_FINISH_LENGTH        = 2,
    QD_FINISH_CONTEXT_LIMIT = 3,
} QdFinishReason;

// Opaque handles.
typedef struct QdTree QdTree;
typedef struct QdPlanner QdPlanner;
typedef struct QdNgram QdNgram;
typedef struct QdBatchPool QdBatchPool;
typedef struct QdDFlash2 QdDFlash2;
typedef struct QdMtp QdMtp;
typedef struct QdSuffixIndex QdSuffixIndex;
typedef struct QdRoundSession QdRoundSession;

// ── Pinned ABI Struct Layouts (Zero Implicit Padding) ────────────────────────

// Size: 3104 bytes, Align: 8.
typedef struct QdVerifyResult {
    uint32_t accepted_nodes_len;
    uint32_t emitted_len;
    int32_t  bonus_token;
    uint16_t terminal_node;
    uint8_t  kv_compact_needed;
    uint8_t  stopped_on_eos;
    uint16_t accepted_nodes[QD_MAX_TREE_NODES];
    int32_t  emitted_tokens[QD_MAX_TREE_NODES];
    uint64_t slot_handle; // offset 3088 (copied from QdPackedSlot.slot_handle)
    uint32_t round;       // offset 3096 (copied from QdPackedSlot.round)
    uint32_t _pad_end;    // offset 3100
} QdVerifyResult;

// Size: 32 bytes, Align: 4.
typedef struct QdPlannerConfig {
    float    ema_alpha;
    float    fallback_base_ms;
    float    fallback_step_ms;
    float    hysteresis;
    uint32_t max_batch_tokens_knee;
    float    max_step_jump_ratio;
    uint8_t  max_pooled_width;
    uint8_t  max_solo_width;
    uint8_t  _pad[2];
    uint32_t abi_version; // offset 28 (must equal QD_ABI_VERSION=5)
} QdPlannerConfig;

// Size: 24 bytes, Align: 4.
typedef struct QdWidthDecision {
    uint8_t  chosen_w;
    uint8_t  best_w;
    uint8_t  knee_clamped;
    uint8_t  used_cold_fallback;
    uint8_t  switched;
    uint8_t  _pad[3];
    float    best_score;
    float    current_score;
    float    expected_tokens;
    float    predicted_ms;
} QdWidthDecision;

// Size: 6184 bytes, Align: 4.
typedef struct QdSplashBudgetResult {
    uint16_t node_count;
    uint16_t max_depth_used;
    float    expected_tokens;
    uint16_t nodes_per_depth[QD_MAX_TRACKED_DEPTH];
    int32_t  parents[QD_MAX_TREE_NODES];
    uint16_t depths[QD_MAX_TREE_NODES];
    uint16_t rank_in_parent[QD_MAX_TREE_NODES];
    float    reach_prob[QD_MAX_TREE_NODES];
} QdSplashBudgetResult;

// Size: 20 bytes, Align: 4.
typedef struct QdSlotConfig {
    uint32_t initial_kv_pos;
    uint32_t max_new_tokens;
    int32_t  anchor_token;
    uint8_t  drafter_kind;
    uint8_t  _pad[3];
    uint32_t abi_version; // offset 16 (must equal QD_ABI_VERSION=5)
} QdSlotConfig;

// One request in a packed group. Size: 24 bytes.
typedef struct QdPackedSlot {
    uint64_t slot_handle; // offset 0
    uint32_t round;       // offset 8
    uint32_t offset;      // offset 12 (the first row of its draft in the packed tokens)
    uint16_t width;       // offset 16 (nodes of the draft)
    uint16_t stride;      // offset 18 (rows it takes: uniform_width if padded, else width)
    uint32_t _pad;        // offset 20
} QdPackedSlot;

// Size: 8 bytes, Align: 4.
typedef struct QdPackedBatchInfo {
    uint32_t total_tokens;  // offset 0
    uint16_t uniform_width; // offset 4 (0 if the drafts are not padded)
    uint8_t  _pad[2];       // offset 6
} QdPackedBatchInfo;

// Size: 1056 bytes, Align: 8.
typedef struct QdSlotKvOp {
    uint64_t slot_handle;                     // offset 0
    uint32_t kv_anchor_pos;                   // offset 8
    uint32_t kv_new_pos;                      // offset 12
    uint32_t kv_rewind_from;                  // offset 16
    uint32_t kv_rewind_to;                    // offset 20
    uint16_t accepted_drafts;                 // offset 24
    uint16_t emitted_len;                     // offset 26
    uint16_t compact_len;                     // offset 28
    uint8_t  kv_compact_needed;               // offset 30
    uint8_t  finished;                        // offset 31
    uint16_t compact_src_rows[QD_MAX_TREE_NODES]; // offset 32
} QdSlotKvOp;

// Size: 32 bytes, Align: 4 (additive ABI v3).
typedef struct QdDFlash2Config {
    uint16_t block_size;
    uint16_t selector_top_k;
    uint16_t max_tree_nodes;
    uint8_t  is_causal;
    uint8_t  anchor_row_drafts;
    int32_t  mask_token_id;
    uint32_t sliding_window;
    float    edge_weight;
    float    temperature;
    uint32_t _pad;
    uint32_t abi_version; // offset 28 (must equal QD_ABI_VERSION=5)
} QdDFlash2Config;

// Size: 32 bytes, Align: 4 (additive ABI v3).
typedef struct QdMtpConfig {
    uint16_t num_heads;
    uint16_t top_k;
    uint16_t max_nodes;
    uint8_t  preorder_flatten;
    uint8_t  _pad0;
    float    min_branch_prob;
    float    log_prob_threshold;
    uint32_t min_depth;
    uint32_t max_depth;
    uint32_t _pad1;
    uint32_t abi_version; // offset 28 (must equal QD_ABI_VERSION=5)
} QdMtpConfig;

// Size: 64 bytes, Align: 4 (additive ABI v3).
typedef struct QdRoundSessionConfig {
    uint32_t prompt_len;
    uint32_t max_tokens;
    uint32_t context_window;
    uint32_t raw_block;
    int32_t  first_token;
    float    temperature;
    uint32_t top_k;
    uint32_t logprobs_n;
    float    thinking_temperature;
    float    acceptance_value;
    float    acceptance_eps;
    uint32_t min_depth;
    uint32_t max_depth;
    uint8_t  has_thinking_temperature;
    uint8_t  penalized;
    uint8_t  has_constraint;
    uint8_t  acceptance_mode; // QdAcceptanceMode (default 0 = QD_ACCEPT_EXACT)
    uint8_t  every_round;
    uint8_t  defer_prompt_index;
    uint8_t  _pad[2];
    uint32_t abi_version; // offset 60 (must equal QD_ABI_VERSION=5)
} QdRoundSessionConfig;

// Size: 16 bytes, Align: 4 (additive ABI v3).
typedef struct QdRoundPlan {
    uint8_t  kind;                      // QdRoundPlanKind
    uint8_t  effective_acceptance_mode; // QdAcceptanceMode
    uint8_t  _pad[2];
    uint32_t drafts_or_cap;
    uint32_t suffix;
    uint32_t _pad_end;
} QdRoundPlan;

// Size: 2072 bytes, Align: 4 (additive ABI v3).
typedef struct QdSinkCommitPlan {
    uint32_t emitted_len;
    uint32_t committed_count;
    uint32_t accepted_drafts;
    int32_t  next_anchor;
    uint8_t  finish_reason; // QdFinishReason
    uint8_t  hit_eos;
    uint8_t  _pad[2];
    int32_t  emitted_tokens[QD_MAX_TREE_NODES];
    uint32_t _pad_end;
} QdSinkCommitPlan;

// Size: 20 bytes, Align: 4 (additive ABI v5).
typedef struct QdTreeBudget {
    uint16_t max_nodes;
    uint16_t max_children;
    uint16_t min_nodes;
    uint16_t _pad;
    float    step_cost_ms;
    float    base_cost_ms;
    uint32_t abi_version; // offset 16 (must equal QD_ABI_VERSION=5)
} QdTreeBudget;

// Size: 76 bytes, Align: 4 (additive ABI v5).
typedef struct QdCalibParams {
    float    slope;
    float    bias[QD_MAX_TRACKED_DEPTH];
    uint8_t  fitted;
    uint8_t  _pad[3];
    uint32_t abi_version; // offset 72 (must equal QD_ABI_VERSION=5)
} QdCalibParams;

#if defined(__STDC_VERSION__) && __STDC_VERSION__ >= 201112L
_Static_assert(sizeof(QdVerifyResult)       == 3104, "QdVerifyResult ABI size mismatch");
_Static_assert(sizeof(QdPlannerConfig)      == 32,   "QdPlannerConfig ABI size mismatch");
_Static_assert(sizeof(QdWidthDecision)      == 24,   "QdWidthDecision ABI size mismatch");
_Static_assert(sizeof(QdSplashBudgetResult) == 6184, "QdSplashBudgetResult ABI size mismatch");
_Static_assert(sizeof(QdSlotConfig)         == 20,   "QdSlotConfig ABI size mismatch");
_Static_assert(sizeof(QdPackedSlot)         == 24,   "QdPackedSlot ABI size mismatch");
_Static_assert(sizeof(QdPackedBatchInfo)    == 8,    "QdPackedBatchInfo ABI size mismatch");
_Static_assert(sizeof(QdSlotKvOp)           == 1056, "QdSlotKvOp ABI size mismatch");
_Static_assert(sizeof(QdDFlash2Config)      == 32,   "QdDFlash2Config ABI size mismatch");
_Static_assert(sizeof(QdMtpConfig)          == 32,   "QdMtpConfig ABI size mismatch");
_Static_assert(sizeof(QdRoundSessionConfig) == 64,   "QdRoundSessionConfig ABI size mismatch");
_Static_assert(sizeof(QdRoundPlan)          == 16,   "QdRoundPlan ABI size mismatch");
_Static_assert(sizeof(QdSinkCommitPlan)     == 2072, "QdSinkCommitPlan ABI size mismatch");
_Static_assert(sizeof(QdTreeBudget)         == 20,   "QdTreeBudget ABI size mismatch");
_Static_assert(sizeof(QdCalibParams)        == 76,   "QdCalibParams ABI size mismatch");
#elif defined(__cplusplus) && __cplusplus >= 201103L
static_assert(sizeof(QdVerifyResult)       == 3104, "QdVerifyResult ABI size mismatch");
static_assert(sizeof(QdPlannerConfig)      == 32,   "QdPlannerConfig ABI size mismatch");
static_assert(sizeof(QdWidthDecision)      == 24,   "QdWidthDecision ABI size mismatch");
static_assert(sizeof(QdSplashBudgetResult) == 6184, "QdSplashBudgetResult ABI size mismatch");
static_assert(sizeof(QdSlotConfig)         == 20,   "QdSlotConfig ABI size mismatch");
static_assert(sizeof(QdPackedSlot)         == 24,   "QdPackedSlot ABI size mismatch");
static_assert(sizeof(QdPackedBatchInfo)    == 8,    "QdPackedBatchInfo ABI size mismatch");
static_assert(sizeof(QdSlotKvOp)           == 1056, "QdSlotKvOp ABI size mismatch");
static_assert(sizeof(QdDFlash2Config)      == 32,   "QdDFlash2Config ABI size mismatch");
static_assert(sizeof(QdMtpConfig)          == 32,   "QdMtpConfig ABI size mismatch");
static_assert(sizeof(QdRoundSessionConfig) == 64,   "QdRoundSessionConfig ABI size mismatch");
static_assert(sizeof(QdRoundPlan)          == 16,   "QdRoundPlan ABI size mismatch");
static_assert(sizeof(QdSinkCommitPlan)     == 2072, "QdSinkCommitPlan ABI size mismatch");
static_assert(sizeof(QdTreeBudget)         == 20,   "QdTreeBudget ABI size mismatch");
static_assert(sizeof(QdCalibParams)        == 76,   "QdCalibParams ABI size mismatch");
#endif

// ── Error & Version ──────────────────────────────────────────────────────────

const char* qd_last_error(void);
uint32_t    qd_version(void);
uint32_t    qd_abi_version(void);
// Required first call for FFI/dynamic callers: pass `QD_ABI_VERSION` and require `QD_OK` before
// invoking any other `qd_*` entrypoint or passing ABI-versioned structs (ABI v5 is a hard break).
int32_t     qd_check_abi(uint32_t caller_abi_version);
const char* qd_version_string(void);

// ── Speculative Tree (`qd_tree_*`) ───────────────────────────────────────────

QdTree*  qd_tree_create(void);
void     qd_tree_destroy(QdTree* tree);
int32_t  qd_tree_reset(QdTree* tree, int32_t root_token);
int32_t  qd_tree_add_child(QdTree* tree, uint16_t parent_idx, int32_t token_id, float draft_prob, uint16_t* out_node_idx);
int32_t  qd_tree_from_linear(QdTree* tree, int32_t root_token, const int32_t* draft_tokens, size_t draft_len);
int32_t  qd_tree_from_parents(QdTree* tree, const int32_t* tokens, const int32_t* parents, const float* probs, size_t count);
uint16_t qd_tree_len(const QdTree* tree);
uint16_t qd_tree_max_depth(const QdTree* tree);
int32_t  qd_tree_fill_tokens_positions(const QdTree* tree, int32_t base_pos, int32_t* out_tokens, int32_t* out_positions, size_t cap);
int32_t  qd_tree_build_mask_u8(const QdTree* tree, uint8_t* out_mask, size_t cap);
int32_t  qd_tree_build_mask_bitset(const QdTree* tree, uint64_t* out_words, size_t words_per_row, size_t cap_words);
int32_t  qd_tree_extract_path(const QdTree* tree, uint16_t leaf_idx, uint16_t* out_nodes, size_t cap, size_t* out_len);
bool     qd_tree_is_linear_chain(const QdTree* tree);
int32_t  qd_tree_fill_gdn_table(const QdTree* tree, int32_t* out_table, size_t cap);
// Copies each tree node's sibling acceptance cap (`accept_cap` in `[0, 1]`) into `out_caps[0..len]`.
int32_t  qd_tree_fill_caps(const QdTree* tree, float* out_caps, size_t cap);
// Expands a best-first speculative tree from `(cand_tokens, edge_probs)` into `out_tree`.
// Pass `calib == NULL` for legacy uncalibrated expansion, or a `QdCalibParams` from
// `qd_planner_get_calib_params` for Splash calibrated mass-conserving expansion.
// Pass `budget == NULL` for default `TreeBudget`. Leaves `out_tree` untouched on error.
int32_t  qd_tree_expand_best_first(
    int32_t              anchor_token,
    const int32_t*       cand_tokens,
    const float*         edge_probs,
    size_t               depth_cap,
    size_t               top_k,
    const QdTreeBudget*  budget,
    const QdCalibParams* calib,
    const int32_t*       stop_tokens,
    size_t               stop_len,
    QdTree*              out_tree
);

// ── Deterministic Verification (`qd_verify_*`) ───────────────────────────────

// `max_emit` is the most tokens that one call may emit, the bonus token included. 0 means that no
// token is left: the call returns `QD_ERR_INVALID_SHAPE`. Pass `QD_EMIT_NO_LIMIT` for no limit.

float   qd_verify_philox_uniform(uint64_t request_id, uint64_t round_id, uint32_t sub_index);

// Target-match tree verification: each entry `target_argmax[i]` is either the target model's
// greedy argmax at node `i` OR one independent target sample drawn from `p_target(. | node i)`
// (sample-and-compare speculative verification). Stops immediately at EOS without walking past it.
int32_t qd_verify_greedy(
    const QdTree*   tree,
    const int32_t*  target_argmax,
    size_t          target_len,
    const int32_t*  eos_tokens,
    size_t          eos_len,
    size_t          max_emit,
    QdVerifyResult* out_res
);

// Full-vocabulary SpecInfer / Leviathan stochastic verification:
// - `proposal_kind == QD_PROPOSAL_POINT_MASS (0)`: `draft_probs` MUST be NULL (passing q rows is refused).
// - `proposal_kind == QD_PROPOSAL_Q_ROWS (1)`: `draft_probs` MUST be non-NULL `[N, vocab_size]`; each
//   child node `ci >= 1` MUST have been sampled from row `draft_probs[ci]`, and every child's q row is
//   validated finite, non-negative, normalized (|sum - 1| <= 1e-3), and strictly positive at the drafted token.
int32_t qd_verify_stochastic_vocab(
    const QdTree*   tree,
    size_t          vocab_size,
    const float*    target_probs,
    const float*    draft_probs,
    uint32_t        proposal_kind,
    uint64_t        request_id,
    uint64_t        round_id,
    const int32_t*  eos_tokens,
    size_t          eos_len,
    size_t          max_emit,
    QdVerifyResult* out_res
);

// ── Adaptive Width & Splash-Tree EV Planner (`qd_planner_*`) ─────────────────

QdPlanner* qd_planner_create(const QdPlannerConfig* cfg);
void       qd_planner_destroy(QdPlanner* planner);
void       qd_planner_reset(QdPlanner* planner);
int32_t    qd_planner_record_round(
    QdPlanner* planner,
    uint16_t   active_lanes,
    uint8_t    width,
    float      round_ms,
    uint32_t   accepted_tokens_sum,
    bool       compiled_or_repacked
);
int32_t    qd_planner_record_draft_outcome(
    QdPlanner*   planner,
    uint64_t     slot_handle,
    const float* raw_probs,
    size_t       prob_len,
    size_t       accepted_drafts,
    bool         is_sampled
);
int32_t    qd_planner_choose_width(
    QdPlanner*       planner,
    uint16_t         active_lanes,
    uint8_t          current_w,
    uint8_t          min_w,
    uint8_t          max_w,
    bool             is_sampled,
    QdWidthDecision* out_dec
);
int32_t    qd_planner_allocate_splash_tree(
    const QdPlanner*      planner,
    uint16_t              node_budget,
    uint16_t              max_depth,
    uint16_t              max_branch,
    float                 rank_decay,
    float                 min_marginal_ev,
    const float*          depth_probs,
    size_t                depth_probs_len,
    bool                  is_sampled,
    QdSplashBudgetResult* out_budget
);
// Resets the planner's `VerifyBudget` streams to Splash's DFlash2 prior (`AcceptancePrior.dflash2`).
int32_t    qd_planner_set_dflash2_prior(QdPlanner* planner);
// Records observed capped tree labels for every child whose parent lies on the target's accepted path.
// Returns the number of labels recorded (`>= 0`), or `< 0` on error.
int32_t    qd_planner_record_tree_outcome(
    QdPlanner*     planner,
    const QdTree*  tree,
    const int32_t* target_tokens,
    size_t         target_len,
    bool           is_sampled
);
// Reads the current calibrated acceptance parameters for `is_sampled` into `out_params`.
int32_t    qd_planner_get_calib_params(
    const QdPlanner* planner,
    bool             is_sampled,
    QdCalibParams*   out_params
);

// ── N-gram / Suffix Prompt-Lookup Drafter (`qd_ngram_*`) ─────────────────────

QdNgram* qd_ngram_create(uint8_t min_order, uint8_t max_order, uint8_t table_pow2);
void     qd_ngram_destroy(QdNgram* ng);
void     qd_ngram_reset(QdNgram* ng);
int32_t  qd_ngram_ingest(QdNgram* ng, const int32_t* tokens, size_t len);
int32_t  qd_ngram_lookup(
    const QdNgram* ng,
    const int32_t* tail,
    size_t         tail_len,
    size_t         max_draft,
    int32_t*       out_draft,
    uint8_t*       out_matched_order
);

// ── Batched Pooled Drafter Coordinator (`qd_batch_pool_*`) ───────────────────

QdBatchPool* qd_batch_pool_create(uint16_t max_slots);
// Callers MUST destroy any attached controllers (`qd_dflash2_destroy` / `qd_mtp_destroy`)
// before destroying the pool.
void         qd_batch_pool_destroy(QdBatchPool* pool);
int32_t      qd_batch_pool_register_slot(QdBatchPool* pool, const QdSlotConfig* cfg, uint64_t* out_handle);
int32_t      qd_batch_pool_remove_slot(QdBatchPool* pool, uint64_t slot_handle);
uint16_t     qd_batch_pool_active_count(const QdBatchPool* pool);
// Packs the drafts of one group of requests. `out_slots` is yours and has `num_slots` places. One step can have several
// groups packed at the same time: give each group its own list, and keep it until all its requests are committed or
// aborted. If the call fails, nothing has changed.
int32_t      qd_batch_pool_pack_trees(
    QdBatchPool*         pool,
    const uint64_t*      slot_handles,
    const QdTree* const* trees,
    size_t               num_slots,
    bool                 pad_uniform,
    int32_t*             out_tokens,
    int32_t*             out_positions,
    int32_t*             out_parents,
    size_t               out_cap,
    QdPackedSlot*        out_slots,
    QdPackedBatchInfo*   out_info
);
/* Callers must copy slot_handle and round from QdPackedSlot into verify_res before calling. */
int32_t      qd_batch_pool_commit_slot(
    QdBatchPool*          pool,
    const QdVerifyResult* verify_res,
    QdSlotKvOp*           out_kv_op
);
int32_t      qd_batch_pool_abort_slot(QdBatchPool* pool, uint64_t slot_handle, uint32_t round);
void         qd_batch_pool_reset(QdBatchPool* pool);

// ── DFlash2 & MTP Pool Controllers (`qd_dflash2_*`, `qd_mtp_*`) ──────────────
// Lifetime: destroy attached controllers (`qd_dflash2_destroy` / `qd_mtp_destroy`)
// BEFORE calling `qd_batch_pool_destroy` on the pool they are attached to.

QdDFlash2* qd_dflash2_create(const QdDFlash2Config* cfg);
void       qd_dflash2_destroy(QdDFlash2* ctl);
int32_t    qd_dflash2_attach(QdDFlash2* ctl, QdBatchPool* pool);

QdMtp*     qd_mtp_create(const QdMtpConfig* cfg);
void       qd_mtp_destroy(QdMtp* ctl);
int32_t    qd_mtp_attach(QdMtp* ctl, QdBatchPool* pool);

// ── Suffix Lookup & Copy-Ahead Index (`qd_suffix_index_*`) ───────────────────

QdSuffixIndex* qd_suffix_index_create(size_t max_tokens);
void           qd_suffix_index_destroy(QdSuffixIndex* idx);
void           qd_suffix_index_reset(QdSuffixIndex* idx);
int32_t        qd_suffix_index_defer_prompt(QdSuffixIndex* idx, const int32_t* tokens, size_t len);
int32_t        qd_suffix_index_extend(QdSuffixIndex* idx, const int32_t* tokens, size_t len);
uint32_t       qd_suffix_index_tail_agreement(const QdSuffixIndex* idx);
// Emits a linear-chain `QdTree` into `out_tree` (always resets `out_tree` to at least `[anchor_token]`).
// Returns number of drafted tokens appended (`0` when no match cleared `min_suffix`), or `< 0` on error.
int32_t        qd_suffix_index_copy_ahead_tree(
    QdSuffixIndex* idx,
    int32_t        anchor_token,
    uint32_t       max_draft,
    uint32_t       min_suffix,
    QdTree*        out_tree,
    uint32_t*      out_suffix
);

// ── Per-Request Speculative Round Session (`qd_round_session_*`) ─────────────

QdRoundSession* qd_round_session_create(
    const QdRoundSessionConfig* cfg,
    const char*                 fixed_ladder,
    const int32_t*              prompt_tokens,
    size_t                      prompt_tokens_len,
    const int32_t*              eos_tokens,
    size_t                      eos_len
);
void            qd_round_session_destroy(QdRoundSession* sess);
bool            qd_round_session_is_active(const QdRoundSession* sess);
bool            qd_round_session_stays_plain(const QdRoundSession* sess);
uint32_t        qd_round_session_round_budget(const QdRoundSession* sess);
// If `out_plan->kind == QD_ROUND_PLAN_COPY` and `out_copy_tree != NULL`, populates `out_copy_tree`.
int32_t         qd_round_session_plan_round(
    QdRoundSession* sess,
    QdRoundPlan*    out_plan,
    QdTree*         out_copy_tree
);
int32_t         qd_round_session_commit_plain(
    QdRoundSession*   sess,
    int32_t           next_token,
    const int32_t*    eos_tokens,
    size_t            eos_len,
    QdSinkCommitPlan* out_commit
);
int32_t         qd_round_session_commit_verify(
    QdRoundSession*       sess,
    const QdRoundPlan*    plan,
    const QdVerifyResult* verify_res,
    uint32_t              verified_drafts,
    const int32_t*        eos_tokens,
    size_t                eos_len,
    QdSinkCommitPlan*     out_commit
);

#ifdef __cplusplus
}
#endif

#endif // QUICKDRAFT_H
