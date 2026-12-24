// SPDX-License-Identifier: Apache-2.0
//
// Quickdraft Public C ABI v3 — Speculative Decoding, Tree Drafting, EV Width Planning & B=64 Pool (`libquickdraft`).
// 100% deterministic, zero-UB, pinned struct layouts usable from C, C++, Zig, Rust, Python (ctypes/cffi), and Swift.
//
// ABI & Handle/Error Contract:
// - ABI v3 (`QD_ABI_VERSION == 3`, package 0.3.0) is a hard breaking change with no v2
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

#define QD_ABI_VERSION        3u
#define QD_MAX_TREE_NODES     512u
#define QD_MAX_TRACKED_DEPTH  16u
#define QD_MAX_POOL_SLOTS     64u
#define QD_HANDLE_INVALID     UINT64_C(0x00000000FFFFFFFF)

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

// Opaque handles.
typedef struct QdTree QdTree;
typedef struct QdPlanner QdPlanner;
typedef struct QdNgram QdNgram;
typedef struct QdBatchPool QdBatchPool;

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
    uint64_t slot_handle; // offset 3088 (copied from QdPackedBatchInfo.slot_handles[i])
    uint32_t round;       // offset 3096 (copied from QdPackedBatchInfo.slot_rounds[i])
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
    uint32_t abi_version; // offset 28 (must equal QD_ABI_VERSION=3)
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
    uint32_t abi_version; // offset 16 (must equal QD_ABI_VERSION=3)
} QdSlotConfig;

// Size: 784 bytes, Align: 8.
typedef struct QdPackedBatchInfo {
    uint64_t slot_handles[QD_MAX_POOL_SLOTS]; // offset 0
    uint32_t slot_rounds[QD_MAX_POOL_SLOTS];  // offset 512
    uint32_t slot_count;                      // offset 768
    uint32_t total_tokens;                    // offset 772
    uint16_t uniform_width;                   // offset 776
    uint8_t  _pad[6];                         // offset 778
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

#if defined(__STDC_VERSION__) && __STDC_VERSION__ >= 201112L
_Static_assert(sizeof(QdVerifyResult)       == 3104, "QdVerifyResult ABI size mismatch");
_Static_assert(sizeof(QdPlannerConfig)      == 32,   "QdPlannerConfig ABI size mismatch");
_Static_assert(sizeof(QdWidthDecision)      == 24,   "QdWidthDecision ABI size mismatch");
_Static_assert(sizeof(QdSplashBudgetResult) == 6184, "QdSplashBudgetResult ABI size mismatch");
_Static_assert(sizeof(QdSlotConfig)         == 20,   "QdSlotConfig ABI size mismatch");
_Static_assert(sizeof(QdPackedBatchInfo)    == 784,  "QdPackedBatchInfo ABI size mismatch");
_Static_assert(sizeof(QdSlotKvOp)           == 1056, "QdSlotKvOp ABI size mismatch");
#elif defined(__cplusplus) && __cplusplus >= 201103L
static_assert(sizeof(QdVerifyResult)       == 3104, "QdVerifyResult ABI size mismatch");
static_assert(sizeof(QdPlannerConfig)      == 32,   "QdPlannerConfig ABI size mismatch");
static_assert(sizeof(QdWidthDecision)      == 24,   "QdWidthDecision ABI size mismatch");
static_assert(sizeof(QdSplashBudgetResult) == 6184, "QdSplashBudgetResult ABI size mismatch");
static_assert(sizeof(QdSlotConfig)         == 20,   "QdSlotConfig ABI size mismatch");
static_assert(sizeof(QdPackedBatchInfo)    == 784,  "QdPackedBatchInfo ABI size mismatch");
static_assert(sizeof(QdSlotKvOp)           == 1056, "QdSlotKvOp ABI size mismatch");
#endif

// ── Error & Version ──────────────────────────────────────────────────────────

const char* qd_last_error(void);
uint32_t    qd_version(void);
uint32_t    qd_abi_version(void);
// Required first call for FFI/dynamic callers: pass `QD_ABI_VERSION` and require `QD_OK` before
// invoking any other `qd_*` entrypoint or passing ABI-versioned structs (ABI v3 is a hard break).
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

// ── Deterministic Verification (`qd_verify_*`) ───────────────────────────────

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

// ── Batched Pooled Drafter Coordinator (`qd_batch_pool_*`, B = 1..64) ────────

QdBatchPool* qd_batch_pool_create(uint16_t max_slots);
void         qd_batch_pool_destroy(QdBatchPool* pool);
int32_t      qd_batch_pool_register_slot(QdBatchPool* pool, const QdSlotConfig* cfg, uint64_t* out_handle);
int32_t      qd_batch_pool_remove_slot(QdBatchPool* pool, uint64_t slot_handle);
uint16_t     qd_batch_pool_active_count(const QdBatchPool* pool);
int32_t      qd_batch_pool_pack_trees(
    QdBatchPool*         pool,
    const uint64_t*      slot_handles,
    const QdTree* const* trees,
    size_t               num_slots,
    bool                 pad_uniform,
    int32_t*             out_tokens,
    int32_t*             out_positions,
    int32_t*             out_parents,
    uint32_t*            out_slot_offsets,
    uint16_t*            out_slot_widths,
    size_t               out_cap,
    QdPackedBatchInfo*   out_info
);
/* Callers must copy slot_handle and round from QdPackedBatchInfo into verify_res before calling. */
int32_t      qd_batch_pool_commit_slot(
    QdBatchPool*          pool,
    const QdVerifyResult* verify_res,
    QdSlotKvOp*           out_kv_op
);
int32_t      qd_batch_pool_abort_slot(QdBatchPool* pool, uint64_t slot_handle, uint32_t round);

#ifdef __cplusplus
}
#endif

#endif // QUICKDRAFT_H
