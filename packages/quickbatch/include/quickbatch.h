// SPDX-License-Identifier: Apache-2.0
//
// Quickbatch Public C ABI v7 — Continuous Batching Scheduler, KV/SSM Slot Pool & Radix Prefix Cache.
// Pinned `extern "C"` ABI with fixed-width layouts for C, C++, Rust, Swift, Python, and Go FFI.
//
// Handle & Error Contract:
// - Slot handles, radix node handles, and per-holder radix pin handles are opaque generation-tagged
//   `uint64_t` values (`QB_HANDLE_INVALID` = invalid sentinel; generation 0 is always invalid).
// - Every failing C call records a non-empty thread-local diagnostic readable via `qb_last_error()`;
//   every succeeding call clears the calling thread's last-error slot.
#ifndef QUICKBATCH_H
#define QUICKBATCH_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// ── Version, Constants & Status Codes ────────────────────────────────────────

#define QB_ABI_VERSION          7u
// The largest `max_batch_size`. It is no size for an array: memory is meant to be the limit.
#define QB_MAX_BATCH_SIZE       65534u
#define QB_MAX_DECODE_SHARE_BPS 9000u
#define QB_HANDLE_INVALID       UINT64_C(0x00000000FFFFFFFF)

// `QbSchedulerConfig.memory_budget_bytes` for "no budget": only the page pool limits the memory.
// `qb_scheduler_config_default` sets it. 0 means that nothing is left, so every request is refused.
#define QB_MEMORY_BUDGET_NOT_SET UINT64_C(0xFFFFFFFFFFFFFFFF)

// Declared model state kinds (`QbSchedulerConfig.state_kinds`, `qb_radix_create`, `qb_slot_pool_create`).
// There is no default; 0 and any value other than these constants are rejected with invalid-arg.
#define QB_STATE_ATTENTION_ONLY 1u
#define QB_STATE_HYBRID         2u

#define QB_OK                  0
#define QB_ERR_INVALID_ARG    (-1)
#define QB_ERR_OUT_OF_MEMORY  (-2)
#define QB_ERR_NOT_FOUND      (-3)
#define QB_ERR_INVALID_STATE  (-4)
#define QB_ERR_CAPACITY_FULL  (-5)
#define QB_ERR_REFUSED_MEMORY (-6)
#define QB_ERR_STALE_HANDLE   (-7)
#define QB_ERR_DUPLICATE_ID   (-8)

// Priority tiers (`QbSubmitRequest.priority`, `QbStepItem.priority`).
typedef enum QbPriority {
    QB_PRIORITY_BACKGROUND = 0,
    QB_PRIORITY_NORMAL     = 1,
    QB_PRIORITY_HIGH       = 2,
} QbPriority;

// Slot lifecycle phases (`QbSlotInfo.phase`).
typedef enum QbSlotPhase {
    QB_SLOT_FREE       = 0,
    QB_SLOT_PREFILLING = 1,
    QB_SLOT_DECODING   = 2,
    QB_SLOT_FINISHING  = 3,
} QbSlotPhase;

// Step plan kinds (`QbStepPlan.kind`).
typedef enum QbStepKind {
    QB_STEP_IDLE          = 0,
    QB_STEP_PREFILL_CHUNK = 1,
    QB_STEP_DECODE_BATCH  = 2,
} QbStepKind;

// Admission verdicts returned by `qb_scheduler_check_admission` (>= 0; < 0 is error).
typedef enum QbAdmissionVerdict {
    QB_ADMIT           = 0,
    QB_EVICT_AND_ADMIT = 1,
    QB_HOLD_FOR_MEMORY = 2,
    QB_REFUSE          = 3,
} QbAdmissionVerdict;

// Submit flags (`QbSubmitRequest.flags`).
#define QB_SUBMIT_FLAG_EXCLUSIVE         (1u << 0)
#define QB_SUBMIT_FLAG_SKIP_PREFIX_CACHE (1u << 1)
#define QB_SUBMIT_FLAG_SPECULATIVE       (1u << 2)

// Step item flags (`QbStepItem.flags`).
#define QB_STEP_FLAG_PREFIX_RESTORED     (1u << 0)
#define QB_STEP_FLAG_LAST_PREFILL_CHUNK  (1u << 1)
#define QB_STEP_FLAG_SPECULATIVE         (1u << 2)

// ── Opaque Handles ───────────────────────────────────────────────────────────

typedef struct QbLedger     QbLedger;
typedef struct QbRadixCache QbRadixCache;
typedef struct QbSlotPool   QbSlotPool;
typedef struct QbScheduler  QbScheduler;

// ── Pinned ABI Structs (zero implicit padding) ───────────────────────────────

typedef struct QbVersion {
    uint32_t abi_version; // offset 0
    uint32_t major;       // offset 4
    uint32_t minor;       // offset 8
    uint32_t patch;       // offset 12
} QbVersion;              // size 16

typedef struct QbBill {
    uint64_t needed;      // offset 0
    uint64_t available;   // offset 8
    uint64_t evictable;   // offset 16 (total resident cache bytes)
    uint64_t reclaimable; // offset 24 (provably freeable bytes; credit ONLY this)
    uint64_t chunk;       // offset 32
} QbBill;                 // size 40

typedef struct QbPrefixMatch {
    uint64_t leaf_node;           // offset 0  (generation-tagged node handle)
    uint64_t ssm_checkpoint_id;   // offset 8
    uint32_t matched_tokens;      // offset 16
    uint32_t matched_pages;       // offset 20
    uint32_t edge_matched_pages;  // offset 24
    uint8_t  exact_node_boundary; // offset 28
    uint8_t  _pad0[3];            // offset 29
} QbPrefixMatch;                  // size 32

typedef struct QbInsertResult {
    uint64_t leaf_node;      // offset 0  (generation-tagged node handle)
    uint64_t inserted_bytes; // offset 8
    uint32_t inserted_pages; // offset 16
    uint32_t reused_pages;   // offset 20
    uint32_t matched_tokens; // offset 24
    uint32_t _pad0;          // offset 28
} QbInsertResult;            // size 32

typedef struct QbTrimResult {
    uint64_t freed_bytes;   // offset 0
    uint32_t freed_pages;   // offset 8
    uint32_t evicted_nodes; // offset 12
} QbTrimResult;             // size 16

typedef struct QbRadixStats {
    uint64_t evictable_bytes;   // offset 0
    uint64_t reclaimable_bytes; // offset 8
    uint64_t pinned_bytes;      // offset 16
    uint64_t max_bytes;         // offset 24
    uint32_t cached_pages;      // offset 32
    uint32_t alive_nodes;       // offset 36
    uint32_t page_size;         // offset 40
    uint32_t _pad0;             // offset 44
} QbRadixStats;                 // size 48

typedef struct QbRollbackResult {
    uint32_t new_kv_len;          // offset 0
    uint32_t rewound_tokens;      // offset 4
    uint32_t freed_pages;         // offset 8
    uint32_t checkpoint_pos;      // offset 12
    uint64_t restored_ssm_handle; // offset 16
} QbRollbackResult;               // size 24

typedef struct QbSlotInfo {
    uint64_t slot_handle;      // offset 0  (generation-tagged slot handle)
    uint64_t request_id;       // offset 8
    uint64_t ssm_state_handle; // offset 16
    uint32_t prompt_len;       // offset 24
    uint32_t prefilled_tokens; // offset 28
    uint32_t generated_tokens; // offset 32
    uint32_t max_new_tokens;   // offset 36
    uint32_t kv_len;           // offset 40
    uint32_t kv_page_count;    // offset 44
    uint8_t  phase;            // offset 48
    uint8_t  priority;         // offset 49
    uint8_t  _pad0[6];         // offset 50
} QbSlotInfo;                  // size 56

typedef struct QbSlotPoolStats {
    uint32_t max_slots;        // offset 0
    uint32_t active_slots;     // offset 4
    uint32_t prefilling_slots; // offset 8
    uint32_t decoding_slots;   // offset 12
    uint32_t total_pages;      // offset 16
    uint32_t free_pages;       // offset 20
    uint32_t page_size;        // offset 24
    uint32_t _pad0;            // offset 28
} QbSlotPoolStats;             // size 32

typedef struct QbSchedulerConfig {
    uint16_t max_batch_size;                  // offset 0 (most requests at once: 1..QB_MAX_BATCH_SIZE)
    uint16_t max_draft_tokens;                // offset 2
    uint16_t batch_spec_max_slots;            // offset 4
    uint16_t decode_share_bps;                // offset 6
    uint32_t total_kv_pages;                  // offset 8
    uint32_t page_size;                       // offset 12
    uint32_t max_prefill_chunk_tokens;        // offset 16 (the largest prefill chunk; always used if nobody decodes)
    // The smallest prefill chunk while others decode. The others are multiples of it, except the largest one and one with
    // the short rest of a prompt. The scheduler does not go below it to keep `interleave_max_pause_ms`.
    uint32_t interleave_prefill_chunk_tokens; // offset 20
    uint32_t interleave_decode_rounds;        // offset 24 (at most max_interleave_decode_rounds)
    uint32_t max_interleave_decode_rounds;    // offset 28
    uint32_t boundary_max_tail;               // offset 32
    uint32_t priority_max_tail;               // offset 36
    uint64_t bytes_per_page;                  // offset 40 (all memory that comes with a page; see `qb_scheduler_create`)
    uint64_t memory_budget_bytes;             // offset 48 (0 = nothing left; QB_MEMORY_BUDGET_NOT_SET = no budget)
    uint64_t radix_max_bytes;                 // offset 56
    uint32_t state_kinds;                     // offset 64 (QB_STATE_ATTENTION_ONLY=1 or QB_STATE_HYBRID=2; 0 invalid)
    uint32_t abi_version;                     // offset 68 (must equal QB_ABI_VERSION=7)
    // How long a prefill chunk should stop the requests that decode. Many prompts and few that decode: near the longest
    // pause. Few prompts and many that decode: near the shortest one. With 0 for both, every chunk is the smallest.
    // If the smallest chunk takes longer than the longest pause, the pause is that long. For a firm limit, set a smaller
    // `interleave_prefill_chunk_tokens`.
    uint32_t interleave_min_pause_ms;         // offset 72 (default 150)
    uint32_t interleave_max_pause_ms;         // offset 76 (default 1000)
} QbSchedulerConfig;                          // size 80

typedef struct QbSubmitRequest {
    uint64_t       request_id;            // offset 0
    const int32_t* prompt_tokens;         // offset 8
    uint32_t       prompt_len;            // offset 16
    uint32_t       max_new_tokens;        // offset 20
    uint8_t        priority;              // offset 24
    uint8_t        flags;                 // offset 25
    uint8_t        _pad0[6];              // offset 26
    uint64_t       transient_extra_bytes; // offset 32
} QbSubmitRequest;                        // size 40 (64-bit)

typedef struct QbStepItem {
    uint64_t request_id;            // offset 0
    uint64_t slot_handle;           // offset 8  (generation-tagged slot handle)
    uint8_t  priority;              // offset 16
    uint8_t  flags;                 // offset 17
    uint16_t _pad0;                 // offset 18
    uint32_t token_offset;          // offset 20
    uint32_t token_count;           // offset 24
    uint16_t draft_width;           // offset 28
    uint16_t _pad1;                 // offset 30
    uint32_t cache_restore_offset;  // offset 32
    uint32_t kv_len;                // offset 36
    uint64_t ssm_checkpoint_handle; // offset 40
} QbStepItem;                       // size 48

// The first item of a request is always a prefill chunk, also if its whole prompt is cached: the last
// prompt token always runs, because its logits give the first new token.
//
// A decode plan has one item for each request that decodes. If that is more than one GPU step takes, run the items in
// several groups; each request can be committed as soon as its group is done.
// The items belong to the scheduler and stay as they are until the plan after the next one. So you can plan and submit
// step k + 1 before you hand out the tokens of step k. An idle plan counts too.
typedef struct QbStepPlan {
    uint8_t           kind;          // offset 0 (QbStepKind)
    uint8_t           _pad0[3];      // offset 1
    uint32_t          step_id;       // offset 4
    uint32_t          item_count;    // offset 8 (0..max_batch_size)
    uint32_t          total_tokens;  // offset 12
    uint32_t          evicted_pages; // offset 16
    uint32_t          _pad1;         // offset 20
    uint64_t          evicted_bytes; // offset 24
    const QbStepItem* items;         // offset 32 (valid until the plan after the next one, or the destroy)
} QbStepPlan;                        // size 40 (64-bit)

typedef struct QbSchedulerStats {
    uint32_t pending_count;           // offset 0
    uint32_t active_slots;            // offset 4
    uint32_t prefilling_slots;        // offset 8
    uint32_t decoding_slots;          // offset 12
    uint32_t free_pages;              // offset 16
    uint32_t cached_pages;            // offset 20
    uint64_t total_steps;             // offset 24
    uint64_t live_reserved_bytes;     // offset 32
    uint64_t evictable_cache_bytes;   // offset 40
    uint64_t reclaimable_cache_bytes; // offset 48
    uint64_t available_memory_bytes;  // offset 56
} QbSchedulerStats;                   // size 64

#if defined(__STDC_VERSION__) && __STDC_VERSION__ >= 201112L
_Static_assert(sizeof(QbVersion) == 16, "QbVersion ABI size");
_Static_assert(sizeof(QbBill) == 40, "QbBill ABI size");
_Static_assert(sizeof(QbPrefixMatch) == 32, "QbPrefixMatch ABI size");
_Static_assert(sizeof(QbInsertResult) == 32, "QbInsertResult ABI size");
_Static_assert(sizeof(QbTrimResult) == 16, "QbTrimResult ABI size");
_Static_assert(sizeof(QbRadixStats) == 48, "QbRadixStats ABI size");
_Static_assert(sizeof(QbRollbackResult) == 24, "QbRollbackResult ABI size");
_Static_assert(sizeof(QbSlotInfo) == 56, "QbSlotInfo ABI size");
_Static_assert(sizeof(QbSlotPoolStats) == 32, "QbSlotPoolStats ABI size");
_Static_assert(sizeof(QbSchedulerConfig) == 80, "QbSchedulerConfig ABI size");
_Static_assert(sizeof(QbStepItem) == 48, "QbStepItem ABI size");
_Static_assert(sizeof(QbSchedulerStats) == 64, "QbSchedulerStats ABI size");
#endif

// ── Error & Version API ──────────────────────────────────────────────────────

const char* qb_last_error(void);
uint32_t    qb_version(QbVersion* out_ver);
const char* qb_version_string(void);

// ── Shared KV Ledger API (`qb_ledger_*`) ─────────────────────────────────────
// A `QbLedger` is bound to the OS thread that created it (`enforce_owner_thread = true`);
// the C ABI has no thread-handoff call. Every `qb_slot_pool_create_with_ledger`,
// `qb_scheduler_create_with_ledger`, borrower mutation, and `qb_ledger_destroy` call must
// run on that creator thread.
//
// A ledger has at most one `QbScheduler` at a time: `qb_scheduler_create_with_ledger` returns NULL for a second one. Two
// would not see each other's waiting requests. After `qb_scheduler_destroy`, the ledger can get a new one.
//
// Lifetime: all borrowing `QbSlotPool` and `QbScheduler` handles must be destroyed before
// `qb_ledger_destroy`. Calling `qb_ledger_destroy` while borrowers remain live (or from a
// non-owner thread, or while leases are active) returns `QB_ERR_INVALID_STATE`, sets
// `qb_last_error()`, and leaves the ledger alive. Passing `NULL` is a no-op returning `QB_OK`.

QbLedger* qb_ledger_create(
    uint16_t max_slots,
    uint32_t num_pages,
    uint32_t page_size,
    uint64_t bytes_per_page,
    uint32_t state_kinds
);
int32_t qb_ledger_destroy(QbLedger* handle);
// `qb_scheduler_take_released_states` for all users of the ledger together. After `qb_ledger_destroy`, free every copy
// that you did not get back.
uint32_t qb_ledger_take_released_states(QbLedger* handle, uint64_t* out_handles, uint32_t max_handles);

// ── Radix Prefix Cache API (`qb_radix_*`) ────────────────────────────────────

QbRadixCache* qb_radix_create(
    uint32_t page_size,
    uint64_t bytes_per_page,
    uint64_t max_bytes,
    uint32_t state_kinds
);
void          qb_radix_destroy(QbRadixCache* handle);

// `ssm_checkpoint_id` must be 0: a cache on its own could not give the handle back. Use a scheduler for state handles.
int32_t qb_radix_insert(
    QbRadixCache* handle,
    const int32_t* tokens,
    uint32_t num_tokens,
    const uint32_t* page_ids,
    uint32_t num_pages,
    uint64_t ssm_checkpoint_id,
    QbInsertResult* out_result
);

int32_t qb_radix_match(
    QbRadixCache* handle,
    const int32_t* tokens,
    uint32_t num_tokens,
    uint32_t* out_pages,
    uint32_t max_pages,
    QbPrefixMatch* out_match
);

int32_t  qb_radix_pin_match(QbRadixCache* handle, const QbPrefixMatch* match_ptr, uint64_t* out_pin_handle);
int32_t  qb_radix_pin_chain(QbRadixCache* handle, uint64_t leaf_node, uint64_t* out_pin_handle);
int32_t  qb_radix_unpin_chain(QbRadixCache* handle, uint64_t pin_handle);
int32_t  qb_radix_trim(
    QbRadixCache* handle,
    uint64_t want_bytes,
    QbTrimResult* out_trim
);
uint64_t qb_radix_reclaimable_for(const QbRadixCache* handle, const int32_t* tokens, uint32_t num_tokens);
int32_t  qb_radix_stats(const QbRadixCache* handle, QbRadixStats* out_stats);

// ── Slot Pool API (`qb_slot_*`) ──────────────────────────────────────────────

QbSlotPool* qb_slot_pool_create(
    uint16_t max_slots,
    uint32_t total_pages,
    uint32_t page_size,
    uint64_t bytes_per_page,
    uint32_t state_kinds
);
QbSlotPool* qb_slot_pool_create_with_ledger(QbLedger* ledger, uint16_t max_slots);
void qb_slot_pool_destroy(QbSlotPool* handle);

int32_t qb_slot_acquire(
    QbSlotPool* handle,
    uint64_t request_id,
    const int32_t* prompt_tokens,
    uint32_t prompt_len,
    uint32_t max_new_tokens,
    uint8_t priority,
    uint8_t flags,
    uint64_t* out_slot_handle
);

int32_t  qb_slot_transition(QbSlotPool* handle, uint64_t slot_handle, uint8_t new_phase);
// `ssm_handle` (here and in `qb_slot_append_tokens`) follows the rule at `qb_scheduler_commit_prefill`, with
// `qb_ledger_take_released_states`. A pool from `qb_slot_pool_create` could not give it back, so there it must be 0.
int32_t  qb_slot_advance_prefill(QbSlotPool* handle, uint64_t slot_handle, uint32_t tokens_processed, uint64_t ssm_handle);
int32_t  qb_slot_append_tokens(QbSlotPool* handle, uint64_t slot_handle, const int32_t* tokens, uint32_t num_tokens, uint64_t ssm_handle);
int32_t  qb_slot_rollback(QbSlotPool* handle, uint64_t slot_handle, uint32_t target_kv_len, QbRollbackResult* out_rollback);
int32_t  qb_slot_rewind_speculative(QbSlotPool* handle, uint64_t slot_handle, uint32_t rejected_tokens, QbRollbackResult* out_rollback);
int32_t  qb_slot_release(QbSlotPool* handle, uint64_t slot_handle);
int32_t  qb_slot_info(const QbSlotPool* handle, uint64_t slot_handle, QbSlotInfo* out_info);
// Both return how many slots there are, also if that is more than `max_handles`. Then the list is not complete: call again
// with more room. Do not work through it part by part: the order changes when a slot ends, so one can be missing each time.
uint32_t qb_slot_active_handles(const QbSlotPool* handle, uint64_t* out_handles, uint32_t max_handles);
uint32_t qb_slot_decoding_handles(const QbSlotPool* handle, uint64_t* out_handles, uint32_t max_handles);
int32_t  qb_slot_pool_stats(const QbSlotPool* handle, QbSlotPoolStats* out_stats);

// ── Scheduler API (`qb_scheduler_*`) ─────────────────────────────────────────
// `qb_scheduler_config_default` sets `abi_version = QB_ABI_VERSION` and leaves
// `bytes_per_page = 0` and `state_kinds = 0`; callers must populate both before
// `qb_scheduler_create` (passing `NULL`, `abi_version != QB_ABI_VERSION`,
// `bytes_per_page == 0`, or invalid `state_kinds` returns `NULL`).
//
// How many requests run at once: as many as fit into `memory_budget_bytes`, at most `max_batch_size`. The others wait.
// If your engine gives each request one fixed block of memory for its whole context, make that block the page:
// `page_size` = the context, `bytes_per_page` = the whole block with all its state, `total_kv_pages` = `max_batch_size`
// = the budget divided by `bytes_per_page`. Then a request costs exactly one block. A block that already exists when the
// scheduler starts is part of the budget, not of the weights.

void         qb_scheduler_config_default(QbSchedulerConfig* out_cfg);
// Narrow `cfg->memory_budget_bytes` to the post-weight remaining budget:
// `total_budget_bytes -| (weight_bytes +| fixed_scratch_bytes)` (no-op when `total_budget_bytes == 0`, #1028).
void         qb_scheduler_config_apply_post_weight_budget(
    QbSchedulerConfig* cfg,
    uint64_t total_budget_bytes,
    uint64_t weight_bytes,
    uint64_t fixed_scratch_bytes
);
QbScheduler* qb_scheduler_create(const QbSchedulerConfig* cfg);
QbScheduler* qb_scheduler_create_with_ledger(const QbSchedulerConfig* cfg, QbLedger* ledger);
void         qb_scheduler_destroy(QbScheduler* handle);

// The answer for a request that would arrive now (`QbAdmissionVerdict`). It looks only at memory, not at free slots.
// `QB_HOLD_FOR_MEMORY` is also the answer if the request fits, but an old request in the queue needs the memory.
int32_t qb_scheduler_check_admission(
    const QbScheduler* handle,
    const int32_t* prompt_tokens,
    uint32_t prompt_len,
    uint32_t max_new_tokens,
    uint8_t flags,
    uint64_t transient_extra_bytes,
    QbBill* out_bill
);

int32_t qb_scheduler_submit(QbScheduler* handle, const QbSubmitRequest* req);
// The first request of a planned prompt step has had its turn, so plan a step only to run it.
int32_t qb_scheduler_plan_step(QbScheduler* handle, QbStepPlan* out_plan);

// `ssm_handle` (here and in `qb_scheduler_commit_decode`) names your copy of the recurrent state after these tokens; 0 means
// no copy. After a commit that succeeds, keep the copy until `qb_scheduler_take_released_states` returns its handle: a
// rollback can go back to it, and a later request with the same prompt can get it (`QbStepItem.ssm_checkpoint_handle`).
// If the commit fails, the handle is still yours. A handle names one copy at one position. Another copy needs another
// number, and a number that was not returned yet is refused (`QB_ERR_DUPLICATE_ID`), except for the same request at the
// same position.
int32_t qb_scheduler_commit_prefill(
    QbScheduler* handle,
    uint64_t slot_handle,
    uint32_t tokens_processed,
    uint64_t ssm_handle
);

int32_t qb_scheduler_commit_decode(
    QbScheduler* handle,
    uint64_t slot_handle,
    const int32_t* accepted_tokens,
    uint32_t num_accepted,
    bool hit_eos,
    uint64_t ssm_handle,
    bool* out_finished
);

int32_t qb_scheduler_rollback(
    QbScheduler* handle,
    uint64_t slot_handle,
    uint32_t rejected_tokens,
    QbRollbackResult* out_rollback
);

// Tells the scheduler how long a step took. `total_tokens` is the one of its plan. From it come the size of the prefill
// chunks while others decode, and how many decode steps run between two chunks. Before the first prefill step is
// recorded, a chunk beside others that decode has the smallest size. A pause can be a little longer than the plan: the
// time for a token is measured on the chunks before.
int32_t qb_scheduler_record_step(QbScheduler* handle, uint8_t step_kind, uint32_t total_tokens, uint64_t elapsed_ns);
// For an engine that gets the memory of its slots bit by bit: how many requests may run at once now, 0..max_batch_size.
// It is the total, not a difference; after create it is `max_batch_size`. The requests above it wait in the queue as for
// a free slot. The next plan uses the new number.
// A request that was cancelled or is done counts until the last step that uses it has completed in the ledger.
// A lower number ends no request. So lower it before you free the memory of a slot, and free only what no request uses.
// The number of a slot handle does not tell where the memory of the request is: keep your own map.
int32_t qb_scheduler_set_ready_places(QbScheduler* handle, uint32_t places);
int32_t qb_scheduler_cancel(QbScheduler* handle, uint64_t request_id);
int32_t qb_scheduler_evict_cache(QbScheduler* handle, uint64_t want_bytes, QbTrimResult* out_trim);
// Writes up to `max_handles` state handles that nobody needs any more and returns how many. Each one comes out once.
// Free a returned copy only after every GPU command that may read it has completed. After `qb_scheduler_destroy`, free
// every copy that you did not get back; with a shared ledger, take the rest from `qb_ledger_take_released_states`.
// Returns 0 with `qb_last_error()` set if the call fails.
uint32_t qb_scheduler_take_released_states(QbScheduler* handle, uint64_t* out_handles, uint32_t max_handles);
int32_t qb_scheduler_stats(const QbScheduler* handle, QbSchedulerStats* out_stats);

#ifdef __cplusplus
}
#endif

#endif // QUICKBATCH_H
