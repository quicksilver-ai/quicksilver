/*
 * quickengine.h — Standalone Zero-MLX-Serve `mlx_serve_engine_v1` + `qs_engine_v1` C ABI
 *
 * Binary-compatible C header for loading `libquickengine.{dylib,so,a}` from C, C++,
 * Rust, Python (ctypes/cffi), Swift, Go (cgo), `mlx-serve`, or standalone `quickstream`.
 *
 * Rules:
 *   - Slices (`MlxServeStr`, `MlxServeSpan*`) cross as `{ ptr, len }` (UTF-8, never NUL-terminated).
 *   - Structs with a leading `uint32_t size` field grow only at the end.
 *   - Callbacks (`Sink.event`, `Host.log`, `Host.wake`, `Host.progress`) execute on the engine's
 *     thread, return promptly, and must not re-enter the engine.
 *   - `status()` and `memory()` read lock-free atomic snapshots from any thread and NEVER touch
 *     the GPU (while idle, `memory()` reflects the last snapshot published by the worker).
 *   - `trim()` routes through the worker inbox and BLOCKS non-worker callers until serviced
 *     between steps (may wait for an in-flight chunk; callers must not hold locks acquired by
 *     `Sink.event` or `Host` callbacks). A `trim()` called from a worker callback defers to the
 *     top of the next loop and returns 0.
 *   - `report_json()`, `tokenize()`, `token_bytes()`, and `chat_template()` are callable from
 *     any thread while the engine is open and must read only immutable metadata or atomic stats.
 *   - Zero dependency on `mlx-serve-kit`, `libmlx`, or `libmlxc`.
 */

#ifndef QUICKSILVER_QUICKENGINE_H
#define QUICKSILVER_QUICKENGINE_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define MLX_SERVE_ENGINE_ABI_VERSION 1u
#define MLX_SERVE_NO_TOKEN           0xffffffffu
#define MLX_SERVE_KV_CONFIGURED      0xffu
#define MLX_SERVE_ENGINE_SYMBOL      "mlx_serve_engine_v1"
#define QS_ENGINE_SYMBOL             "qs_engine_v1"
#define QS_MODEL_ABI_VERSION         2u

/* ── Primitive Spans & Verdict ─────────────────────────────────────────────── */

typedef struct MlxServeStr {
    const uint8_t* ptr;
    size_t len;
} MlxServeStr;

typedef struct MlxServeSpanU32 {
    const uint32_t* ptr;
    size_t len;
} MlxServeSpanU32;

typedef struct MlxServeSpanU64 {
    const uint64_t* ptr;
    size_t len;
} MlxServeSpanU64;

typedef struct MlxServeSpanU8 {
    const uint8_t* ptr;
    size_t len;
} MlxServeSpanU8;

typedef struct MlxServeSpanF32 {
    const float* ptr;
    size_t len;
} MlxServeSpanF32;

typedef struct MlxServeSpanStr {
    const MlxServeStr* ptr;
    size_t len;
} MlxServeSpanStr;

typedef struct MlxServeSpanSpanU32 {
    const MlxServeSpanU32* ptr;
    size_t len;
} MlxServeSpanSpanU32;

typedef enum MlxServeVerdictCode {
    MLX_SERVE_OK          = 0,
    MLX_SERVE_UNSUPPORTED = 1,
    MLX_SERVE_TOO_LARGE   = 2,
    MLX_SERVE_BUSY        = 3,
    MLX_SERVE_FAILED      = 4,
} MlxServeVerdictCode;

typedef struct MlxServeVerdict {
    uint8_t code; /* MlxServeVerdictCode */
    MlxServeStr why;
} MlxServeVerdict;

/* ── Capability Bitmask (packed u64) ───────────────────────────────────────── */

typedef uint64_t MlxServeCaps;

#define MLX_SERVE_CAP_PENALTIES       (UINT64_C(1) << 0)
#define MLX_SERVE_CAP_LOGIT_BIAS      (UINT64_C(1) << 1)
#define MLX_SERVE_CAP_LOGPROBS        (UINT64_C(1) << 2)
#define MLX_SERVE_CAP_GRAMMAR         (UINT64_C(1) << 3)
#define MLX_SERVE_CAP_THINK_BUDGET    (UINT64_C(1) << 4)
#define MLX_SERVE_CAP_TOOL_GATE       (UINT64_C(1) << 5)
#define MLX_SERVE_CAP_IMAGES          (UINT64_C(1) << 6)
#define MLX_SERVE_CAP_VIDEO           (UINT64_C(1) << 7)
#define MLX_SERVE_CAP_AUDIO           (UINT64_C(1) << 8)
#define MLX_SERVE_CAP_EMBED           (UINT64_C(1) << 9)
#define MLX_SERVE_CAP_DECIDE          (UINT64_C(1) << 10)
#define MLX_SERVE_CAP_OWNS_TOKENIZER  (UINT64_C(1) << 11)
#define MLX_SERVE_CAP_OWNS_TEMPLATE   (UINT64_C(1) << 12)
#define MLX_SERVE_CAP_BATCHES         (UINT64_C(1) << 13)
#define MLX_SERVE_CAP_DRAFTS          (UINT64_C(1) << 14)
#define MLX_SERVE_CAP_PREFIX_CACHE    (UINT64_C(1) << 15)
#define MLX_SERVE_CAP_DISTRIBUTED     (UINT64_C(1) << 16)
#define MLX_SERVE_CAP_PROMPT_LOGPROBS (UINT64_C(1) << 17)

/* ── Enums (u8 backing) ────────────────────────────────────────────────────── */

typedef enum MlxServeThreading {
    MLX_SERVE_THREADING_OWN_THREAD      = 0,
    MLX_SERVE_THREADING_HOST_GPU_THREAD = 1,
} MlxServeThreading;

typedef enum MlxServeProgress {
    MLX_SERVE_PROGRESS_LOAD_TOTAL   = 0,
    MLX_SERVE_PROGRESS_LOAD_DONE    = 1,
    MLX_SERVE_PROGRESS_LOAD_SLOW    = 2,
    MLX_SERVE_PROGRESS_PREFILL_TODO = 3,
    MLX_SERVE_PROGRESS_PREFILL_DONE = 4,
} MlxServeProgress;

typedef enum MlxServeGrammarKind {
    MLX_SERVE_GRAMMAR_JSON_OBJECT = 0,
    MLX_SERVE_GRAMMAR_JSON_SCHEMA = 1,
    MLX_SERVE_GRAMMAR_REGEX       = 2,
    MLX_SERVE_GRAMMAR_CHOICE      = 3,
    MLX_SERVE_GRAMMAR_EBNF        = 4,
} MlxServeGrammarKind;

typedef enum MlxServeMediaKind {
    MLX_SERVE_MEDIA_IMAGE       = 0,
    MLX_SERVE_MEDIA_VIDEO_FRAME = 1,
    MLX_SERVE_MEDIA_AUDIO       = 2,
} MlxServeMediaKind;

typedef enum MlxServeEventKind {
    MLX_SERVE_EVENT_PREFILLED = 0,
    MLX_SERVE_EVENT_TOKENS    = 1,
    MLX_SERVE_EVENT_FINISHED  = 2,
    MLX_SERVE_EVENT_AUDIO     = 3,
} MlxServeEventKind;

typedef enum MlxServeReason {
    MLX_SERVE_REASON_STOP      = 0,
    MLX_SERVE_REASON_LENGTH    = 1,
    MLX_SERVE_REASON_CANCELLED = 2,
    MLX_SERVE_REASON_FAILED    = 3,
} MlxServeReason;

typedef enum MlxServeReport {
    MLX_SERVE_REPORT_PROPS   = 0,
    MLX_SERVE_REPORT_METRICS = 1,
} MlxServeReport;

typedef enum MlxServeAction {
    MLX_SERVE_ACTION_GO   = 0,
    MLX_SERVE_ACTION_STOP = 1,
} MlxServeAction;

/* ── Pinned `mlx_serve_engine_v1` Extern Structs ───────────────────────────── */

typedef struct MlxServeHost {
    uint32_t size;
    void* ctx;
    void (*log)(void* ctx, uint8_t level, MlxServeStr msg);
    void (*wake)(void* ctx);
    void (*progress)(void* ctx, uint8_t what, int64_t n);
} MlxServeHost;

/*
 * Pinned 112-byte (on 64-bit targets) `mlx_serve_engine_v1` open parameters.
 * There is only ONE active open-time JSON option channel (`options_json`); `settings_json`
 * stays in the struct solely for `mlx_serve_engine_v1` C-ABI binary layout compatibility:
 *   - `settings_json` (offset 72): RESERVED. Hosts (including `qsrv`) pass empty `Str{}`;
 *     `qs_engine_v1` refuses any non-empty value with MLX_SERVE_VERDICT_UNSUPPORTED.
 *   - `options_json` (offset 88): canonical engine-owned open-time tuning options JSON
 *     (targeted by `qsrv` serving recipes' `serve.engine_options` and `--engine-options`).
 *     Each engine owns its schema and must fail closed on unknown keys; `qs_engine_v1`
 *     currently supports zero open-time keys and refuses non-empty values until a reader lands.
 * Distinct from `MlxServeRequest.options_json`, which carries per-request options on submit.
 */
typedef struct MlxServeOpen {
    uint32_t size;
    MlxServeStr model_dir;
    MlxServeStr model_type;
    MlxServeStr config_json;
    uint32_t context;
    uint32_t max_concurrent;
    uint64_t memory_budget;    /* advisory remaining memory budget in bytes (0 = none); hard admission lives in the engine */
    MlxServeStr settings_json; /* offset 72: reserved for ABI layout parity; must be empty */
    MlxServeStr options_json;  /* offset 88: canonical engine-owned open-time options JSON */
    const MlxServeHost* host;
} MlxServeOpen;

typedef struct MlxServeInfo {
    uint32_t size;
    MlxServeStr name;
    MlxServeStr version;
    MlxServeCaps caps;
    uint8_t threading; /* MlxServeThreading */
    uint32_t context_window;
    uint32_t max_concurrent;
    uint32_t embedding_dims;
    MlxServeSpanU32 eos;
    MlxServeStr startup;
    uint32_t vocab_size;
} MlxServeInfo;

typedef struct MlxServeBias {
    uint32_t token;
    float bias;
} MlxServeBias;

typedef struct MlxServeSpanBias {
    const MlxServeBias* ptr;
    size_t len;
} MlxServeSpanBias;

/*
 * Validated at the `submit` request boundary (`MLX_SERVE_UNSUPPORTED` on violation):
 *   - `temperature`: finite and >= 0 (`0` selects deterministic greedy argmax)
 *   - `top_p`: finite and in `(0, 1]`
 *   - `min_p`: finite and in `[0, 1]`
 *   - `repeat_penalty`: finite and > 0 (`1` disables)
 *   - `frequency_penalty`, `presence_penalty`: finite
 *   - `logit_bias`: non-null `ptr` whenever `len > 0`; every entry's `bias` must be finite
 */
typedef struct MlxServeSampling {
    float temperature;
    float top_p;
    uint32_t top_k;
    float min_p;
    uint64_t seed;
    bool seeded;
    float repeat_penalty;
    float frequency_penalty;
    float presence_penalty;
    MlxServeSpanBias logit_bias;
} MlxServeSampling;

typedef struct MlxServeGrammar {
    uint32_t size;
    uint8_t kind; /* MlxServeGrammarKind */
    MlxServeStr text;
    uint32_t after;
} MlxServeGrammar;

typedef struct MlxServeThink {
    uint32_t size;
    uint32_t budget;
    MlxServeSpanU32 open;
    bool opened_in_prompt;
    MlxServeSpanU32 close;
    uint32_t end;
} MlxServeThink;

typedef struct MlxServeToolGate {
    uint32_t size;
    MlxServeSpanU32 opener;
    MlxServeSpanStr names;
    uint32_t think_end;
} MlxServeToolGate;

typedef struct MlxServeMedia {
    uint8_t kind; /* MlxServeMediaKind */
    uint32_t at;
    uint32_t width;
    uint32_t height;
    MlxServeSpanU8 data;
    uint64_t hash;
} MlxServeMedia;

typedef struct MlxServeSpanMedia {
    const MlxServeMedia* ptr;
    size_t len;
} MlxServeSpanMedia;

typedef struct MlxServeCacheHint {
    uint32_t history_len;
    uint64_t key;
    bool keep;
    bool cold;
} MlxServeCacheHint;

typedef struct MlxServeRequest {
    uint32_t size;
    MlxServeSpanU32 prompt;
    MlxServeSpanMedia media;
    uint32_t max_tokens;
    MlxServeSampling sampling;
    MlxServeSpanU32 eos;
    uint8_t logprobs;
    const MlxServeGrammar* grammar;
    const MlxServeThink* think;
    const MlxServeToolGate* tool_gate;
    MlxServeCacheHint cache;
    bool background;
    MlxServeStr options_json;
    bool no_drafts;
    bool prompt_logprobs;
} MlxServeRequest;

typedef struct MlxServeLogprob {
    uint32_t token;
    float logprob;
    MlxServeSpanBias top;
} MlxServeLogprob;

typedef struct MlxServeSpanLogprob {
    const MlxServeLogprob* ptr;
    size_t len;
} MlxServeSpanLogprob;

typedef struct MlxServeStats {
    uint32_t size;
    uint64_t rounds;
    uint64_t drafted;
    uint64_t accepted;
    uint64_t prefill_ns;
    uint64_t decode_ns;
    MlxServeStr spec_mode;
    MlxServeStr telemetry_json;
} MlxServeStats;

typedef struct MlxServeEvent {
    uint32_t size;
    uint8_t kind; /* MlxServeEventKind */
    uint32_t cached;
    MlxServeSpanU32 tokens;
    MlxServeSpanLogprob logprobs;
    uint8_t reason; /* MlxServeReason */
    const MlxServeStats* stats;
    MlxServeVerdict verdict;
    uint32_t prompt_tokens;
    MlxServeSpanLogprob prompt_logprobs;
    uint32_t constraint_at;
    uint32_t constraint_offset;
    MlxServeStr finish_details;
    uint64_t loop_trim_start;
    uint64_t refused_needed;
    uint64_t refused_available;
    MlxServeSpanU32 codes;
    MlxServeSpanF32 samples;
    uint32_t sample_rate;
} MlxServeEvent;

typedef struct MlxServeSink {
    void* ctx;
    uint8_t (*event)(void* ctx, uint64_t id, const MlxServeEvent* ev);
} MlxServeSink;

typedef struct MlxServeStatus {
    uint32_t size;
    uint32_t running;
    uint32_t waiting;
    double decode_tps;
    double prefill_tps;
} MlxServeStatus;

typedef struct MlxServeMemory {
    uint32_t size;
    uint64_t active;
    uint64_t cache;
    uint64_t peak;
} MlxServeMemory;

typedef struct MlxServeBill {
    uint32_t size;
    uint64_t needed;
    uint64_t available;
    uint64_t evictable;
    uint64_t reclaimable;
    uint64_t chunk;
} MlxServeBill;

typedef struct MlxServeAdmission {
    uint32_t size;
    uint32_t (*context)(const void* model);
    uint32_t (*pin_context)(void* model, bool announce);
    uint32_t (*max_safe_context)(const void* model);
    uint64_t (*cache_budget)(void);
    bool (*admit)(const void* model, MlxServeStr keep, MlxServeSpanU32 prompt, uint32_t max_tokens,
                  uint8_t kv_bits, bool mtp, uint64_t media_bytes, MlxServeBill* out);
} MlxServeAdmission;

typedef struct MlxServeEngine {
    uint32_t size;
    uint32_t version;

    /* lifecycle */
    bool (*probe)(MlxServeStr model_dir, MlxServeStr config_json, MlxServeVerdict* out);
    MlxServeVerdict (*load_bytes)(const MlxServeOpen* o, uint64_t* bytes);
    void* (*open)(const MlxServeOpen* o, MlxServeInfo* info, MlxServeVerdict* out);
    void (*close)(void* e);

    /* generation: `id` must be unique among in-flight (waiting or running) requests;
       `submit` refuses a duplicate active `id` with `MLX_SERVE_UNSUPPORTED` and delivers no events.
       An `id` may be reused after its prior request's `MLX_SERVE_EVENT_FINISHED` is delivered. */
    MlxServeVerdict (*submit)(void* e, uint64_t id, const MlxServeRequest* r, MlxServeSink sink);
    void (*cancel)(void* e, uint64_t id);
    bool (*step)(void* e, uint64_t until_ns);

    /* host-observable state & pressure trim (any thread; never touches GPU;
       `status`/`memory` read atomic snapshots; `trim` blocks via worker inbox — see header rules) */
    void (*status)(void* e, MlxServeStatus* out);
    void (*memory)(void* e, MlxServeMemory* out);
    void (*report_json)(void* e, uint8_t what, MlxServeStr* out);
    uint64_t (*trim)(void* e, uint64_t want_bytes);

    /* optional capability-gated entry points */
    uint32_t (*media_rows)(void* e, const MlxServeMedia* m);
    MlxServeVerdict (*embed)(void* e, MlxServeSpanSpanU32 inputs, float* out);
    MlxServeVerdict (*decide)(void* e, MlxServeStr request_json, MlxServeStr* out_json);
    size_t (*tokenize)(void* e, MlxServeStr text, bool specials, uint32_t* out, size_t cap);
    MlxServeStr (*token_bytes)(void* e, uint32_t token);
    MlxServeStr (*chat_template)(void* e);
    /* Render normalized chat input JSON {"messages":[...],"add_generation_prompt":true,
       "tools"?:[...],"chat_template_kwargs"?:{...}} into prompt token IDs (text-part
       arrays flattened to strings, omitted content defaulted to ""). */
    size_t (*render)(void* e, MlxServeStr chat_json, uint32_t* out, size_t cap);

    /* host_gpu_thread admission (NULL for own_thread engines) */
    const MlxServeAdmission* admission;

    /* appended: check size >= offsetof(MlxServeEngine, context_for) + sizeof(void*) */
    MlxServeVerdict (*context_for)(const MlxServeOpen* o, uint32_t* out);
} MlxServeEngine;

/* ── Quicksilver Aliases ───────────────────────────────────────────────────── */

typedef MlxServeStr        QsStr;
typedef MlxServeSpanU32    QsSpanU32;
typedef MlxServeSpanU64    QsSpanU64;
typedef MlxServeVerdict    QsVerdict;
typedef MlxServeCaps       QsCaps;
typedef MlxServeHost       QsHost;
typedef MlxServeOpen       QsOpen;
typedef MlxServeInfo       QsInfo;
typedef MlxServeBias       QsBias;
typedef MlxServeSampling   QsSampling;
typedef MlxServeCacheHint  QsCacheHint;
typedef MlxServeRequest    QsRequest;
typedef MlxServeLogprob    QsLogprob;
typedef MlxServeStats      QsStats;
typedef MlxServeEvent      QsEvent;
typedef MlxServeSink       QsSink;
typedef MlxServeStatus     QsStatus;
typedef MlxServeMemory     QsMemory;
typedef MlxServeBill       QsBill;
typedef MlxServeAdmission  QsAdmission;
typedef MlxServeEngine     QsEngine;

/* ── Pluggable Model Backend Vtable (`QsModelVtable`) ──────────────────────── */

typedef enum QsLogitsDtype {
    QS_LOGITS_F32 = 0,
    QS_LOGITS_F16 = 1,
} QsLogitsDtype;

typedef struct QsLogitsView {
    const void* ptr;
    uint32_t len;
    uint8_t dtype; /* QsLogitsDtype */
} QsLogitsView;

typedef struct QsModelInfo {
    uint32_t size;
    QsStr name;
    QsStr version;
    QsStr startup;
    uint32_t vocab_size;
    uint32_t context_window;
    uint32_t max_concurrent;
    uint32_t prefill_chunk_size;
    uint32_t max_draft_tokens;
    uint32_t embedding_dims;
    QsSpanU32 eos;
    bool has_prefix_cache;
    bool owns_tokenizer;
    bool owns_template;
} QsModelInfo;

typedef struct QsModelVtable {
    uint32_t size;
    uint32_t version;

    QsStr name;
    QsStr model_version;

    /* discovery & lifecycle */
    bool (*probe)(QsStr model_dir, QsStr config_json, QsVerdict* out);
    QsVerdict (*load_bytes)(const QsOpen* o, uint64_t* bytes);
    QsVerdict (*context_for)(const QsOpen* o, uint32_t* out);
    void* (*open)(const QsOpen* o, QsModelInfo* out_info, QsVerdict* out_verdict);
    void (*close)(void* model);

    /* slot lifecycle (engine worker thread only).
       `seq` packs slot index in low 32 bits and generation in high 32 bits (starts at 1; 0 invalid;
       retires permanently at UINT32_MAX, never wraps). `free_slot` donates at most
       min(keep_len, committed_len) positions (`keep_len == 0` donates nothing). */
    QsVerdict (*alloc_slot)(void* model, uint64_t req_id, QsSpanU32 prompt,
                            const QsCacheHint* cache_hint, uint64_t* out_slot, uint32_t* out_cached);
    void (*free_slot)(void* model, uint64_t seq, uint32_t keep_len, uint64_t cache_key);
    QsVerdict (*rewind_slot)(void* model, uint64_t seq, uint32_t new_len);

    /* execution (engine worker thread only) */
    QsVerdict (*prefill)(void* model, uint64_t seq, QsSpanU32 tokens, uint32_t pos_offset,
                         bool is_last_chunk, QsLogitsView* out_logits);
    QsVerdict (*decode_step)(void* model, QsSpanU64 seqs, QsSpanU32 tokens, QsLogitsView* out_logits);

    /* optional speculative drafting & verify (engine worker thread only).
       `out_draft_probs` is optional ranking metadata only and is never read by the verifier:
       verification draws from the target distribution and compares against each drafted token. */
    QsVerdict (*draft_step)(void* model, uint64_t seq, uint32_t last_token, uint32_t max_draft,
                            uint32_t* out_draft_tokens, float* out_draft_probs, uint32_t* out_n_draft);
    QsVerdict (*verify_step)(void* model, uint64_t seq, uint32_t root_token,
                             QsSpanU32 draft_tokens, QsLogitsView* out_logits);

    /* host telemetry & pressure trim (engine worker thread only; runtime serves atomic snapshots
       which may lag external changes while idle) */
    void (*memory_stats)(void* model, QsMemory* out);
    uint64_t (*trim)(void* model, uint64_t want_bytes);

    /* optional tokenizer / chat template / report hooks (any thread while open; read-only
       immutable metadata or atomic snapshots only, never mutating KV/ledger state) */
    size_t (*tokenize)(void* model, QsStr text, bool specials, uint32_t* out, size_t cap);
    QsStr (*token_bytes)(void* model, uint32_t token);
    QsStr (*chat_template)(void* model);
    void (*report_json)(void* model, uint8_t what, QsStr* out);
} QsModelVtable;

/* ── Exported Library Symbols ──────────────────────────────────────────────── */

extern const MlxServeEngine mlx_serve_engine_v1;
extern const MlxServeEngine qs_engine_v1;

const MlxServeEngine* qs_engine_get_v1(void);

/* Return codes for `qs_engine_register_model` (mirrors the constants in src/root.zig). */
#define QS_ENGINE_OK                     0
#define QS_ENGINE_ERR_INVALID_ARG       (-1) /* NULL vtable, failed validate(), or a name / model_version longer than 256 bytes */
#define QS_ENGINE_ERR_ALREADY_REGISTERED (-2) /* duplicate model name */
#define QS_ENGINE_ERR_REGISTRY_FULL     (-3) /* registry full */

/* Registers a model backend into the process-wide quickengine registry.
 *
 * Caller rule: the registry copies the QsModelVtable and its `name` and `model_version`
 * bytes (each at most 256 bytes; longer strings are refused with
 * QS_ENGINE_ERR_INVALID_ARG) into its own append-only slots, so the caller may free its
 * copy after this call returns. The code the function pointers point to must stay resident
 * for the life of the process: never dlclose a library that registered a model.
 *
 * Returns QS_ENGINE_OK on success, or one of the QS_ENGINE_ERR_* codes above.
 * Package 0.2.0: `qs_engine_unregister_model` was removed; registered models live for the
 * life of the process. */
int qs_engine_register_model(const QsModelVtable* vtable);
size_t qs_engine_registered_model_count(void);

/* ── Compile-Time 64-Bit ABI Size Assertions ───────────────────────────────── */

#if (defined(__STDC_VERSION__) && __STDC_VERSION__ >= 201112L) || (defined(__cplusplus) && __cplusplus >= 201103L)
#if defined(__LP64__) || defined(_WIN64) || (UINTPTR_MAX == UINT64_MAX)
#ifdef __cplusplus
#define QS_STATIC_ASSERT(cond, msg) static_assert(cond, msg)
#else
#define QS_STATIC_ASSERT(cond, msg) _Static_assert(cond, msg)
#endif
QS_STATIC_ASSERT(sizeof(MlxServeStr)       == 16,  "MlxServeStr size mismatch");
QS_STATIC_ASSERT(sizeof(MlxServeVerdict)   == 24,  "MlxServeVerdict size mismatch");
QS_STATIC_ASSERT(sizeof(MlxServeHost)      == 40,  "MlxServeHost size mismatch");
QS_STATIC_ASSERT(sizeof(MlxServeOpen)      == 112, "MlxServeOpen size mismatch");
QS_STATIC_ASSERT(sizeof(MlxServeInfo)      == 104, "MlxServeInfo size mismatch");
QS_STATIC_ASSERT(sizeof(MlxServeSampling)  == 56,  "MlxServeSampling size mismatch");
QS_STATIC_ASSERT(sizeof(MlxServeBias)      == 8,   "MlxServeBias size mismatch");
QS_STATIC_ASSERT(sizeof(MlxServeGrammar)   == 32,  "MlxServeGrammar size mismatch");
QS_STATIC_ASSERT(sizeof(MlxServeThink)     == 56,  "MlxServeThink size mismatch");
QS_STATIC_ASSERT(sizeof(MlxServeToolGate)  == 48,  "MlxServeToolGate size mismatch");
QS_STATIC_ASSERT(sizeof(MlxServeMedia)     == 40,  "MlxServeMedia size mismatch");
QS_STATIC_ASSERT(sizeof(MlxServeCacheHint) == 24,  "MlxServeCacheHint size mismatch");
QS_STATIC_ASSERT(sizeof(MlxServeRequest)   == 208, "MlxServeRequest size mismatch");
QS_STATIC_ASSERT(sizeof(MlxServeLogprob)   == 24,  "MlxServeLogprob size mismatch");
QS_STATIC_ASSERT(sizeof(MlxServeStats)     == 80,  "MlxServeStats size mismatch");
QS_STATIC_ASSERT(sizeof(MlxServeEvent)     == 200, "MlxServeEvent size mismatch");
QS_STATIC_ASSERT(sizeof(MlxServeSink)      == 16,  "MlxServeSink size mismatch");
QS_STATIC_ASSERT(sizeof(MlxServeStatus)    == 32,  "MlxServeStatus size mismatch");
QS_STATIC_ASSERT(sizeof(MlxServeMemory)    == 32,  "MlxServeMemory size mismatch");
QS_STATIC_ASSERT(sizeof(MlxServeAdmission) == 48,  "MlxServeAdmission size mismatch");
QS_STATIC_ASSERT(sizeof(MlxServeBill)      == 48,  "MlxServeBill size mismatch");
QS_STATIC_ASSERT(sizeof(MlxServeEngine)    == 168, "MlxServeEngine size mismatch");
QS_STATIC_ASSERT(sizeof(QsModelVtable)     == 184, "QsModelVtable size mismatch");
#undef QS_STATIC_ASSERT
#endif
#endif

#ifdef __cplusplus
}
#endif

#endif /* QUICKSILVER_QUICKENGINE_H */
