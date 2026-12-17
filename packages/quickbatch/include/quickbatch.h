// Quickbatch Public C ABI v2 — Continuous Batching Scheduler, KV/SSM Slot Pool, Radix Prefix Cache
// & Shared Single-Owner KV Ledger.
//
// Pinned `extern "C"` ABI with fixed-width layouts for C, C++, Rust, Swift, Python, and Go FFI.
//
// Threading & Ownership Rules (ABI v2):
//   - A `QbLedger` is single-threaded and bound to the thread that created it (or the worker
//     thread after an externally synchronized `qb_ledger_release_owner` -> `qb_ledger_claim_owner`
//     handoff). Mutating calls from any other thread return `QB_ERR_WRONG_THREAD` (when
//     `enforce_owner_thread != 0`).
//   - `qb_ledger_stats` reads lock-free atomic snapshots and is safe from any thread.
//   - `QbRadixCache`, `QbSlotPool`, and `QbScheduler` borrow the `*QbLedger` passed at creation.
//     Destroy all borrowers and complete all active leases before calling `qb_ledger_close` and
//     `qb_ledger_destroy`.
//   - Sequence handles (`uint64_t`) pack slot index in the low 32 bits and generation in the high
//     32 bits (starts at 1; 0 is invalid; permanently retired at `UINT32_MAX`, never wraps).
//   - External executors obtain dispatch tables and copy-on-write plans ONLY via `qb_lease_bind`
//     (with a non-zero `queue_id`) and release pins via `qb_lease_complete` / `qb_lease_cancel`.
//     Because an external executor's GPU queue is opaque to the host ledger, its pins release when
//     it calls `qb_lease_complete`.
#ifndef QUICKBATCH_H
#define QUICKBATCH_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// ── Version, Constants & Status Codes ────────────────────────────────────────

#define QB_ABI_VERSION          2u
#define QB_MAX_BATCH_SIZE       64u
#define QB_MAX_DECODE_SHARE_BPS 9000u

#define QB_OK                    0
#define QB_ERR_INVALID_ARG      (-1)
#define QB_ERR_OUT_OF_MEMORY    (-2)
#define QB_ERR_NOT_FOUND        (-3)
#define QB_ERR_INVALID_STATE    (-4)
#define QB_ERR_CAPACITY_FULL    (-5)
#define QB_ERR_REFUSED_MEMORY   (-6)
#define QB_ERR_STALE_HANDLE     (-7)
#define QB_ERR_DUPLICATE_ID     (-8)
#define QB_ERR_ACTIVE_LEASE     (-9)
#define QB_ERR_WRONG_QUEUE      (-10)
#define QB_ERR_WRONG_THREAD     (-11)
#define QB_ERR_BUFFER_TOO_SMALL (-12)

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

typedef struct QbLedgerConfig {
    uint32_t max_slots;            // offset 0
    uint32_t num_pages;            // offset 4
    uint32_t page_size;            // offset 8
    uint8_t  contiguous_mode;      // offset 12 (0 = paged, 1 = contiguous)
    uint8_t  enforce_owner_thread; // offset 13 (default 1)
    uint8_t  _pad0[2];             // offset 14
    uint64_t bytes_per_page;       // offset 16
} QbLedgerConfig;                  // size 24

typedef struct QbLedgerStats {
    uint32_t max_slots;      // offset 0
    uint32_t live_slots;     // offset 4
    uint32_t failed_slots;   // offset 8
    uint32_t ending_slots;   // offset 12
    uint32_t retired_slots;  // offset 16
    uint32_t num_pages;      // offset 20
    uint32_t free_pages;     // offset 24
    uint32_t draining_pages; // offset 28
    uint32_t pinned_pages;   // offset 32
    uint32_t radix_pages;    // offset 36
    uint32_t active_leases;  // offset 40
    uint32_t page_size;      // offset 44
    uint64_t bytes_per_page; // offset 48
} QbLedgerStats;             // size 56

typedef struct QbBindItem {
    uint64_t       seq_handle; // offset 0
    const int32_t* tokens;     // offset 8 (`append` token IDs when append > 0)
    uint32_t       append;     // offset 16
    uint32_t       _pad0;      // offset 20
} QbBindItem;                  // size 24 (64-bit)

typedef struct QbCowCopy {
    uint32_t src_page;    // offset 0
    uint32_t dst_page;    // offset 4
    uint32_t copy_tokens; // offset 8
    uint32_t _pad0;       // offset 12
} QbCowCopy;              // size 16

typedef struct QbLeaseOut {
    uint64_t lease_id;           // offset 0
    uint32_t max_pages;          // offset 8
    uint32_t block_table_count;  // offset 12 (`item_count * max_pages`)
    uint32_t slot_mapping_count; // offset 16 (total appended tokens)
    uint32_t seq_lens_count;     // offset 20 (`item_count`)
    uint32_t cow_copy_count;     // offset 24
    uint32_t _pad0;              // offset 28
} QbLeaseOut;                    // size 32

typedef struct QbLeaseBuffers {
    int32_t*   block_tables;     // offset 0
    uint32_t   block_tables_cap; // offset 8
    uint32_t   _pad0;            // offset 12
    int32_t*   slot_mapping;     // offset 16
    uint32_t   slot_mapping_cap; // offset 24
    uint32_t   _pad1;            // offset 28
    int32_t*   seq_lens;         // offset 32
    uint32_t   seq_lens_cap;     // offset 40
    uint32_t   _pad2;            // offset 44
    QbCowCopy* cow_copies;       // offset 48
    uint32_t   cow_copies_cap;   // offset 56
    uint32_t   _pad3;            // offset 60
} QbLeaseBuffers;                // size 64 (64-bit)

typedef struct QbBill {
    uint64_t needed;      // offset 0
    uint64_t available;   // offset 8
    uint64_t evictable;   // offset 16 (total resident cache bytes)
    uint64_t reclaimable; // offset 24 (provably freeable bytes; credit ONLY this)
    uint64_t chunk;       // offset 32
} QbBill;                 // size 40

typedef struct QbPrefixMatch {
    uint32_t matched_tokens;      // offset 0
    uint32_t matched_pages;       // offset 4
    uint32_t leaf_node;           // offset 8
    uint32_t edge_matched_pages;  // offset 12
    uint8_t  exact_node_boundary; // offset 16
    uint8_t  _pad0[7];            // offset 17
    uint64_t ssm_checkpoint_id;   // offset 24
} QbPrefixMatch;                  // size 32

typedef struct QbInsertResult {
    uint32_t leaf_node;      // offset 0
    uint32_t inserted_pages; // offset 4
    uint32_t reused_pages;   // offset 8
    uint32_t matched_tokens; // offset 12
    uint64_t inserted_bytes; // offset 16
} QbInsertResult;            // size 24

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
    uint64_t request_id;       // offset 0
    uint64_t seq_handle;       // offset 8  (slot u32 | generation u32 << 32)
    uint64_t ssm_state_handle; // offset 16
    uint8_t  phase;            // offset 24
    uint8_t  priority;         // offset 25
    uint8_t  _pad0[2];         // offset 26
    uint32_t prompt_len;       // offset 28
    uint32_t prefilled_tokens; // offset 32
    uint32_t generated_tokens; // offset 36
    uint32_t max_new_tokens;   // offset 40
    uint32_t kv_len;           // offset 44 (ledger committed len)
    uint32_t kv_page_count;    // offset 48 (ledger page count)
    uint32_t _pad1;            // offset 52
} QbSlotInfo;                  // size 56

typedef struct QbSlotPoolStats {
    uint32_t max_slots;        // offset 0
    uint32_t active_slots;     // offset 4
    uint32_t prefilling_slots; // offset 8
    uint32_t decoding_slots;   // offset 12
    uint32_t total_pages;      // offset 16 (from shared ledger)
    uint32_t free_pages;       // offset 20 (from shared ledger)
    uint32_t page_size;        // offset 24 (from shared ledger)
    uint32_t _pad0;            // offset 28
} QbSlotPoolStats;             // size 32

typedef struct QbSchedulerConfig {
    uint16_t max_batch_size;                  // offset 0
    uint16_t max_draft_tokens;                // offset 2
    uint16_t batch_spec_max_slots;            // offset 4
    uint16_t decode_share_bps;                // offset 6
    uint32_t max_prefill_chunk_tokens;        // offset 8
    uint32_t interleave_prefill_chunk_tokens; // offset 12
    uint32_t interleave_decode_rounds;        // offset 16
    uint32_t max_interleave_decode_rounds;    // offset 20
    uint32_t boundary_max_tail;               // offset 24
    uint32_t priority_max_tail;               // offset 28
    uint64_t bytes_per_page;                  // offset 32 (0 = inherit from ledger)
    uint64_t memory_budget_bytes;             // offset 40 (0 = ledger num_pages * bytes_per_page)
    uint64_t radix_max_bytes;                 // offset 48 (0 = share memory_budget_bytes)
} QbSchedulerConfig;                          // size 56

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
    uint64_t seq_handle;            // offset 8  (slot u32 | generation u32 << 32)
    uint32_t token_offset;          // offset 16
    uint32_t token_count;           // offset 20
    uint32_t cache_restore_offset;  // offset 24
    uint16_t draft_width;           // offset 28
    uint8_t  priority;              // offset 30
    uint8_t  flags;                 // offset 31
    uint64_t ssm_checkpoint_handle; // offset 32
} QbStepItem;                       // size 40

typedef struct QbStepPlan {
    uint8_t    kind;                     // offset 0 (QbStepKind)
    uint8_t    item_count;               // offset 1 (0..64)
    uint8_t    _pad0[2];                 // offset 2
    uint32_t   step_id;                  // offset 4
    uint32_t   total_tokens;             // offset 8
    uint32_t   evicted_pages;            // offset 12
    uint64_t   evicted_bytes;            // offset 16
    QbStepItem items[QB_MAX_BATCH_SIZE]; // offset 24 (64 * 40 = 2560)
} QbStepPlan;                            // size 2584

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

#if (defined(__STDC_VERSION__) && __STDC_VERSION__ >= 201112L) || (defined(__cplusplus) && __cplusplus >= 201103L)
#ifdef __cplusplus
#define QB_STATIC_ASSERT(cond, msg) static_assert(cond, msg)
#else
#define QB_STATIC_ASSERT(cond, msg) _Static_assert(cond, msg)
#endif
QB_STATIC_ASSERT(sizeof(QbVersion) == 16, "QbVersion ABI size");
QB_STATIC_ASSERT(sizeof(QbLedgerConfig) == 24, "QbLedgerConfig ABI size");
QB_STATIC_ASSERT(sizeof(QbLedgerStats) == 56, "QbLedgerStats ABI size");
QB_STATIC_ASSERT(sizeof(QbCowCopy) == 16, "QbCowCopy ABI size");
QB_STATIC_ASSERT(sizeof(QbLeaseOut) == 32, "QbLeaseOut ABI size");
QB_STATIC_ASSERT(sizeof(QbBill) == 40, "QbBill ABI size");
QB_STATIC_ASSERT(sizeof(QbPrefixMatch) == 32, "QbPrefixMatch ABI size");
QB_STATIC_ASSERT(sizeof(QbInsertResult) == 24, "QbInsertResult ABI size");
QB_STATIC_ASSERT(sizeof(QbTrimResult) == 16, "QbTrimResult ABI size");
QB_STATIC_ASSERT(sizeof(QbRadixStats) == 48, "QbRadixStats ABI size");
QB_STATIC_ASSERT(sizeof(QbRollbackResult) == 24, "QbRollbackResult ABI size");
QB_STATIC_ASSERT(sizeof(QbSlotInfo) == 56, "QbSlotInfo ABI size");
QB_STATIC_ASSERT(sizeof(QbSlotPoolStats) == 32, "QbSlotPoolStats ABI size");
QB_STATIC_ASSERT(sizeof(QbSchedulerConfig) == 56, "QbSchedulerConfig ABI size");
QB_STATIC_ASSERT(sizeof(QbStepItem) == 40, "QbStepItem ABI size");
QB_STATIC_ASSERT(sizeof(QbStepPlan) == 2584, "QbStepPlan ABI size");
QB_STATIC_ASSERT(sizeof(QbSchedulerStats) == 64, "QbSchedulerStats ABI size");
#if defined(__LP64__) || defined(_WIN64) || (UINTPTR_MAX == UINT64_MAX)
QB_STATIC_ASSERT(sizeof(QbBindItem) == 24, "QbBindItem ABI size");
QB_STATIC_ASSERT(sizeof(QbLeaseBuffers) == 64, "QbLeaseBuffers ABI size");
QB_STATIC_ASSERT(sizeof(QbSubmitRequest) == 40, "QbSubmitRequest ABI size");
#endif
#undef QB_STATIC_ASSERT
#endif

// ── Version API ──────────────────────────────────────────────────────────────

uint32_t    qb_version(QbVersion* out_ver);
const char* qb_version_string(void);

// ── Ledger API (`qb_ledger_*`) ───────────────────────────────────────────────

void      qb_ledger_config_default(QbLedgerConfig* out_cfg);
QbLedger* qb_ledger_create(const QbLedgerConfig* cfg);
int32_t   qb_ledger_close(QbLedger* handle);
void      qb_ledger_destroy(QbLedger* handle);
int32_t   qb_ledger_bind_queue(QbLedger* handle, uint64_t queue_id);
int32_t   qb_ledger_release_owner(QbLedger* handle);
int32_t   qb_ledger_claim_owner(QbLedger* handle);
int32_t   qb_ledger_open(QbLedger* handle, uint64_t* out_seq_handle);
int32_t   qb_ledger_rewind(QbLedger* handle, uint64_t seq_handle, uint32_t target_len, QbRollbackResult* out_rollback);
int32_t   qb_ledger_end(QbLedger* handle, uint64_t seq_handle);
int32_t   qb_ledger_seq_len(const QbLedger* handle, uint64_t seq_handle, uint32_t* out_len);
int32_t   qb_ledger_stats(const QbLedger* handle, QbLedgerStats* out_stats);

// ── External Executor Lease API (`qb_lease_*`) ───────────────────────────────

int32_t qb_lease_bind(
    QbLedger* handle,
    uint64_t queue_id,
    const QbBindItem* items,
    uint32_t item_count,
    QbLeaseBuffers* out_bufs,
    QbLeaseOut* out_lease
);
int32_t qb_lease_complete(QbLedger* handle, uint64_t lease_id, bool ok);
int32_t qb_lease_cancel(QbLedger* handle, uint64_t lease_id);

// ── Radix Prefix Cache API (`qb_radix_*`) ────────────────────────────────────

QbRadixCache* qb_radix_create(QbLedger* ledger, uint64_t bytes_per_page, uint64_t max_bytes);
void          qb_radix_destroy(QbRadixCache* handle);

int32_t qb_radix_insert(
    QbRadixCache* handle,
    uint64_t seq_handle,
    uint32_t max_tokens,
    uint64_t ssm_checkpoint_id,
    QbInsertResult* out_result
);

int32_t qb_radix_attach(
    QbRadixCache* handle,
    uint64_t seq_handle,
    const int32_t* tokens,
    uint32_t num_tokens,
    QbPrefixMatch* out_match
);

int32_t  qb_radix_pin_chain(QbRadixCache* handle, uint32_t leaf_node);
int32_t  qb_radix_unpin_chain(QbRadixCache* handle, uint32_t leaf_node);
uint64_t qb_radix_trim(QbRadixCache* handle, uint64_t want_bytes, QbTrimResult* out_trim);
uint64_t qb_radix_reclaimable_for(const QbRadixCache* handle, const int32_t* tokens, uint32_t num_tokens);
int32_t  qb_radix_stats(const QbRadixCache* handle, QbRadixStats* out_stats);

// ── Slot Pool API (`qb_slot_*`) ──────────────────────────────────────────────

QbSlotPool* qb_slot_pool_create(QbLedger* ledger, uint32_t max_slots, uint64_t bytes_per_page);
void        qb_slot_pool_destroy(QbSlotPool* handle);

int32_t qb_slot_acquire(
    QbSlotPool* handle,
    uint64_t request_id,
    const int32_t* prompt_tokens,
    uint32_t prompt_len,
    uint32_t max_new_tokens,
    uint8_t priority,
    uint8_t flags,
    uint64_t* out_seq_handle
);

int32_t  qb_slot_transition(QbSlotPool* handle, uint64_t seq_handle, uint8_t new_phase);
int32_t  qb_slot_advance_prefill(QbSlotPool* handle, uint64_t seq_handle, uint32_t tokens_processed, uint64_t ssm_handle);
int32_t  qb_slot_append_tokens(QbSlotPool* handle, uint64_t seq_handle, const int32_t* tokens, uint32_t num_tokens, uint64_t ssm_handle);
int32_t  qb_slot_rollback(QbSlotPool* handle, uint64_t seq_handle, uint32_t target_kv_len, QbRollbackResult* out_rollback);
int32_t  qb_slot_rewind_speculative(QbSlotPool* handle, uint64_t seq_handle, uint32_t rejected_tokens, QbRollbackResult* out_rollback);
int32_t  qb_slot_release(QbSlotPool* handle, uint64_t seq_handle);
int32_t  qb_slot_info(const QbSlotPool* handle, uint64_t seq_handle, QbSlotInfo* out_info);
uint32_t qb_slot_active_handles(const QbSlotPool* handle, uint64_t* out_handles, uint32_t max_handles);
uint32_t qb_slot_decoding_handles(const QbSlotPool* handle, uint64_t* out_handles, uint32_t max_handles);
int32_t  qb_slot_pool_stats(const QbSlotPool* handle, QbSlotPoolStats* out_stats);

// ── Scheduler API (`qb_scheduler_*`) ─────────────────────────────────────────

void         qb_scheduler_config_default(QbSchedulerConfig* out_cfg);
QbScheduler* qb_scheduler_create(QbLedger* ledger, const QbSchedulerConfig* cfg);
void         qb_scheduler_destroy(QbScheduler* handle);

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
int32_t qb_scheduler_plan_step(QbScheduler* handle, QbStepPlan* out_plan);

int32_t qb_scheduler_commit_prefill(
    QbScheduler* handle,
    uint64_t request_id,
    uint32_t tokens_processed,
    uint64_t ssm_handle
);

int32_t qb_scheduler_commit_decode(
    QbScheduler* handle,
    uint64_t request_id,
    const int32_t* accepted_tokens,
    uint32_t num_accepted,
    bool hit_eos,
    uint64_t ssm_handle,
    bool* out_finished
);

int32_t qb_scheduler_rollback(
    QbScheduler* handle,
    uint64_t request_id,
    uint32_t rejected_tokens,
    QbRollbackResult* out_rollback
);

void    qb_scheduler_record_step_ns(QbScheduler* handle, uint8_t step_kind, uint64_t elapsed_ns);
bool    qb_scheduler_cancel(QbScheduler* handle, uint64_t request_id);
int32_t qb_scheduler_evict_cache(QbScheduler* handle, uint64_t want_bytes, QbTrimResult* out_trim);
int32_t qb_scheduler_stats(const QbScheduler* handle, QbSchedulerStats* out_stats);

#ifdef __cplusplus
}
#endif

#endif // QUICKBATCH_H
