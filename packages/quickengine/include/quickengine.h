/*
 * quickengine.h — Standalone Copy-Out Engine ABI v2 & Model ABI v3 (`qs_engine_plugin_init_v2`, #896)
 *
 * Invariant (#896): the host never follows a pointer stored inside data that a plugin supplied.
 * - Engine plugins export `qs_engine_plugin_init_v2(out_table, cap, out_written)` (copy-out).
 * - Plugin-to-host structs (`QsVerdict`, `QsInfo`, `QsStats`, `QsLogprob`, `QsEvent`, `QsLogMsg`,
 *   `QsModelInfo`, `QsModelVtable`) use inline NUL-terminated fixed arrays and bounded arrays with
 *   explicit lengths — zero plugin-owned pointers.
 * - Model execution (`prefill`, `decode_step`, `verify_step`) copies f32 logits into host-owned
 *   buffers `(out_logits, out_logits_cap, out_logits_len)`.
 * - Variable-length queries (`report_json`, `decide`, `token_bytes`, `chat_template`) copy out
 *   into host-owned `(out_buf, cap)` buffers.
 */

#ifndef QUICKSILVER_QUICKENGINE_H
#define QUICKSILVER_QUICKENGINE_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define QS_ENGINE_ABI_VERSION           2u
#define QS_ENGINE_NO_TOKEN              0xffffffffu
#define QS_ENGINE_KV_CONFIGURED         0xffu
#define QS_ENGINE_INIT_SYMBOL           "qs_engine_plugin_init_v2"
#define QS_MODEL_ABI_VERSION            3u

#define QS_MAX_VERDICT_WHY_BYTES        4096u
#define QS_MAX_INFO_NAME_BYTES          64u
#define QS_MAX_INFO_VERSION_BYTES       32u
#define QS_MAX_INFO_STARTUP_BYTES       256u
#define QS_MAX_INFO_EOS                 32u
#define QS_MAX_LOG_MSG_BYTES            512u
#define QS_MAX_SPEC_MODE_BYTES          64u
#define QS_MAX_TELEMETRY_JSON_BYTES     512u
#define QS_MAX_TOP_LOGPROBS             20u
#define QS_MAX_EVENT_TOKENS             68u
#define QS_MAX_FINISH_DETAILS_BYTES     128u

#define QS_MAX_MODEL_NAME_BYTES         64u
#define QS_MAX_MODEL_VERSION_BYTES      32u
#define QS_MAX_MODEL_STARTUP_BYTES      256u
#define QS_MAX_MODEL_EOS                32u

/* ── Host-to-Plugin Input Spans ────────────────────────────────────────────── */

typedef struct QsStr {
    const uint8_t* ptr;
    size_t len;
} QsStr;

typedef struct QsSpanU32 {
    const uint32_t* ptr;
    size_t len;
} QsSpanU32;

typedef struct QsSpanU64 {
    const uint64_t* ptr;
    size_t len;
} QsSpanU64;

typedef struct QsSpanU8 {
    const uint8_t* ptr;
    size_t len;
} QsSpanU8;

typedef struct QsSpanStr {
    const QsStr* ptr;
    size_t len;
} QsSpanStr;

typedef struct QsSpanSpanU32 {
    const QsSpanU32* ptr;
    size_t len;
} QsSpanSpanU32;

/* ── Copy-By-Value Verdict (ZERO pointers) ─────────────────────────────────── */

typedef enum QsVerdictCode {
    QS_VERDICT_OK          = 0,
    QS_VERDICT_UNSUPPORTED = 1,
    QS_VERDICT_TOO_LARGE   = 2,
    QS_VERDICT_BUSY        = 3,
    QS_VERDICT_FAILED      = 4,
} QsVerdictCode;

typedef struct QsVerdict {
    uint8_t code; /* QsVerdictCode */
    uint8_t _pad0[3];
    uint8_t why[QS_MAX_VERDICT_WHY_BYTES + 1];
    uint8_t _pad1[3];
} QsVerdict;

/* ── Capability Bitmask (packed u64) ───────────────────────────────────────── */

typedef uint64_t QsCaps;

#define QS_CAP_PENALTIES       (UINT64_C(1) << 0)
#define QS_CAP_LOGIT_BIAS      (UINT64_C(1) << 1)
#define QS_CAP_LOGPROBS        (UINT64_C(1) << 2)
#define QS_CAP_GRAMMAR         (UINT64_C(1) << 3)
#define QS_CAP_THINK_BUDGET    (UINT64_C(1) << 4)
#define QS_CAP_TOOL_GATE       (UINT64_C(1) << 5)
#define QS_CAP_IMAGES          (UINT64_C(1) << 6)
#define QS_CAP_VIDEO           (UINT64_C(1) << 7)
#define QS_CAP_AUDIO           (UINT64_C(1) << 8)
#define QS_CAP_EMBED           (UINT64_C(1) << 9)
#define QS_CAP_DECIDE          (UINT64_C(1) << 10)
#define QS_CAP_OWNS_TOKENIZER  (UINT64_C(1) << 11)
#define QS_CAP_OWNS_TEMPLATE   (UINT64_C(1) << 12)
#define QS_CAP_BATCHES         (UINT64_C(1) << 13)
#define QS_CAP_DRAFTS          (UINT64_C(1) << 14)
#define QS_CAP_PREFIX_CACHE    (UINT64_C(1) << 15)
#define QS_CAP_DISTRIBUTED     (UINT64_C(1) << 16)
#define QS_CAP_PROMPT_LOGPROBS (UINT64_C(1) << 17)

/* ── Enums (u8 backing) ────────────────────────────────────────────────────── */

typedef enum QsThreading {
    QS_THREADING_OWN_THREAD      = 0,
    QS_THREADING_HOST_GPU_THREAD = 1,
} QsThreading;

typedef enum QsProgress {
    QS_PROGRESS_LOAD_TOTAL   = 0,
    QS_PROGRESS_LOAD_DONE    = 1,
    QS_PROGRESS_LOAD_SLOW    = 2,
    QS_PROGRESS_PREFILL_TODO = 3,
    QS_PROGRESS_PREFILL_DONE = 4,
} QsProgress;

typedef enum QsGrammarKind {
    QS_GRAMMAR_JSON_OBJECT = 0,
    QS_GRAMMAR_JSON_SCHEMA = 1,
    QS_GRAMMAR_REGEX       = 2,
    QS_GRAMMAR_CHOICE      = 3,
    QS_GRAMMAR_EBNF        = 4,
} QsGrammarKind;

typedef enum QsMediaKind {
    QS_MEDIA_IMAGE       = 0,
    QS_MEDIA_VIDEO_FRAME = 1,
    QS_MEDIA_AUDIO       = 2,
} QsMediaKind;

typedef enum QsEventKind {
    QS_EVENT_PREFILLED = 0,
    QS_EVENT_TOKENS    = 1,
    QS_EVENT_FINISHED  = 2,
    QS_EVENT_AUDIO     = 3,
} QsEventKind;

typedef enum QsReason {
    QS_REASON_STOP      = 0,
    QS_REASON_LENGTH    = 1,
    QS_REASON_CANCELLED = 2,
    QS_REASON_FAILED    = 3,
} QsReason;

typedef enum QsReport {
    QS_REPORT_PROPS   = 0,
    QS_REPORT_METRICS = 1,
} QsReport;

typedef enum QsAction {
    QS_ACTION_GO   = 0,
    QS_ACTION_STOP = 1,
} QsAction;

/* ── Engine ABI v2 Structs ─────────────────────────────────────────────────── */

typedef struct QsLogMsg {
    uint32_t size;
    uint8_t level;
    uint8_t _pad[3];
    uint8_t text[QS_MAX_LOG_MSG_BYTES];
} QsLogMsg;

typedef struct QsHost {
    uint32_t size;
    void* ctx;
    void (*log)(void* ctx, const QsLogMsg* msg);
    void (*wake)(void* ctx);
    void (*progress)(void* ctx, uint8_t what, int64_t n);
} QsHost;

typedef struct QsOpen {
    uint32_t size;
    QsStr model_dir;
    QsStr model_type;
    QsStr config_json;
    uint32_t context;
    uint32_t max_concurrent; /* 0 = auto (as many as memory allows); an engine without auto takes 1 and says so in Info.startup. */
    uint64_t memory_budget; /* bytes; 0 = no budget. An engine that needs more must refuse to open. */
    QsStr settings_json;
    QsStr options_json;
    const QsHost* host;
} QsOpen;

typedef struct QsInfo {
    uint32_t size;
    uint32_t vocab_size;
    QsCaps caps;
    uint8_t threading; /* QsThreading */
    uint8_t _pad0[3];
    uint32_t context_window;
    uint32_t max_concurrent;
    uint32_t embedding_dims;
    uint32_t eos_len;
    uint32_t eos[QS_MAX_INFO_EOS];
    uint8_t name[QS_MAX_INFO_NAME_BYTES];
    uint8_t version[QS_MAX_INFO_VERSION_BYTES];
    uint8_t startup[QS_MAX_INFO_STARTUP_BYTES];
    uint8_t _pad1[4];
} QsInfo;

typedef struct QsBias {
    uint32_t token;
    float bias;
} QsBias;

typedef struct QsSpanBias {
    const QsBias* ptr;
    size_t len;
} QsSpanBias;

typedef struct QsSampling {
    float temperature;
    float top_p;
    uint32_t top_k;
    float min_p;
    uint64_t seed;
    bool seeded;
    float repeat_penalty;
    float frequency_penalty;
    float presence_penalty;
    QsSpanBias logit_bias;
} QsSampling;

typedef struct QsGrammar {
    uint32_t size;
    uint8_t kind; /* QsGrammarKind */
    QsStr text;
    uint32_t after;
} QsGrammar;

typedef struct QsThink {
    uint32_t size;
    uint32_t budget;
    QsSpanU32 open;
    bool opened_in_prompt;
    QsSpanU32 close;
    uint32_t end;
} QsThink;

typedef struct QsToolGate {
    uint32_t size;
    QsSpanU32 opener;
    QsSpanStr names;
    uint32_t think_end;
} QsToolGate;

/* Valid only during `submit`: copy any media bytes (`data`) that the engine keeps. */
typedef struct QsMedia {
    uint8_t kind; /* QsMediaKind */
    uint32_t at;
    uint32_t width;
    uint32_t height;
    QsSpanU8 data;
    uint64_t hash;
} QsMedia;

typedef struct QsSpanMedia {
    const QsMedia* ptr;
    size_t len;
} QsSpanMedia;

typedef struct QsCacheHint {
    uint32_t history_len;
    uint64_t key;
    bool keep;
    bool cold;
} QsCacheHint;

/* Valid only during `submit`: the engine must copy any prompt, media, or option data it keeps. */
typedef struct QsRequest {
    uint32_t size;
    QsSpanU32 prompt;
    QsSpanMedia media;
    uint32_t max_tokens;
    QsSampling sampling;
    QsSpanU32 eos;
    uint8_t logprobs;
    const QsGrammar* grammar;
    const QsThink* think;
    const QsToolGate* tool_gate;
    QsCacheHint cache;
    /* No effect in the built-in runtime: it serves all requests in the order of arrival. */
    bool background;
    /* A JSON object, or empty. submit refuses text that is not valid, an unknown name and a wrong type. */
    QsStr options_json;
    bool no_drafts;
    bool prompt_logprobs;
} QsRequest;

typedef struct QsLogprob {
    uint32_t token;
    float logprob;
    uint8_t top_len;
    uint8_t _pad[3];
    QsBias top[QS_MAX_TOP_LOGPROBS];
} QsLogprob;

typedef struct QsStats {
    uint32_t size;
    uint32_t _pad0;
    uint64_t rounds;
    uint64_t drafted;
    uint64_t accepted;
    uint64_t prefill_ns;
    uint64_t decode_ns;
    uint8_t spec_mode[QS_MAX_SPEC_MODE_BYTES];
    uint8_t telemetry_json[QS_MAX_TELEMETRY_JSON_BYTES];
} QsStats;

typedef struct QsEvent {
    uint32_t size;
    uint8_t kind; /* QsEventKind */
    uint8_t reason; /* QsReason */
    uint8_t has_stats; /* 0 or 1 */
    uint8_t _pad0;
    uint32_t cached;
    uint32_t prompt_tokens;
    uint32_t tokens_len;
    uint32_t logprobs_len;
    uint32_t tokens[QS_MAX_EVENT_TOKENS];
    QsLogprob logprobs[QS_MAX_EVENT_TOKENS];
    QsStats stats;
    QsVerdict verdict;
    uint32_t constraint_at;
    uint32_t constraint_offset;
    uint8_t finish_details[QS_MAX_FINISH_DETAILS_BYTES];
    uint64_t loop_trim_start;
    uint64_t refused_needed;
    uint64_t refused_available;
    uint32_t sample_rate;
    uint32_t _pad1;
} QsEvent;

typedef struct QsSink {
    void* ctx;
    uint8_t (*event)(void* ctx, uint64_t id, const QsEvent* ev);
} QsSink;

typedef struct QsStatus {
    uint32_t size;
    uint32_t running;
    uint32_t waiting;
    double decode_tps;
    double prefill_tps;
} QsStatus;

typedef struct QsMemory {
    uint32_t size;
    uint64_t active; /* bytes reserved until close */
    uint64_t cache;  /* bytes that trim can free, while they are allocated */
    uint64_t peak;   /* the most the model reserves; active + cache is below it after a trim */
} QsMemory;

typedef struct QsBill {
    uint32_t size;
    uint64_t needed;
    uint64_t available;
    uint64_t evictable;
    uint64_t reclaimable;
    uint64_t chunk;
} QsBill;

typedef struct QsEngine {
    uint32_t size;
    uint32_t version;

    /* required lifecycle
       A process runs one model at a time (#1627). While a model is open, `open` returns NULL with a refusal in `out` and
       changes nothing; after `close` returns, the next one can open. A drafter that `open` loads is part of the model.
       An engine library sees only its own models, so a program must not open models in two of them at once.
       `close` can be called from any thread, more than once and at the same time as other calls. Every `close` returns
       after the engine has closed. Inside a callback of the engine it returns at once: the engine refuses new work from
       then on and closes after the callback has returned. To wait for the end, call `close` again outside a callback. */
    bool (*probe)(QsStr model_dir, QsStr config_json, QsVerdict* out);
    QsVerdict (*load_bytes)(const QsOpen* o, uint64_t* bytes);
    void* (*open)(const QsOpen* o, QsInfo* info, QsVerdict* out);
    void (*close)(void* e);

    /* required generation */
    QsVerdict (*submit)(void* e, uint64_t id, const QsRequest* r, QsSink sink);
    void (*cancel)(void* e, uint64_t id);
    bool (*step)(void* e, uint64_t until_ns);

    /* host-observable state & pressure trim */
    void (*status)(void* e, QsStatus* out);
    void (*memory)(void* e, QsMemory* out);
    /* Returns required length in bytes; if ret > cap, output was truncated (only cap bytes written). */
    size_t (*report_json)(void* e, uint8_t what, uint8_t* out_buf, size_t cap);
    uint64_t (*trim)(void* e, uint64_t want_bytes);

    /* optional capability-gated entry points (copy-out; size_t hooks return required length,
       and the host treats ret > cap as truncated) */
    uint32_t (*media_rows)(void* e, const QsMedia* m);
    QsVerdict (*embed)(void* e, QsSpanSpanU32 inputs, float* out);
    QsVerdict (*decide)(void* e, QsStr request_json, uint8_t* out_buf, size_t cap, size_t* out_len);
    size_t (*tokenize)(void* e, QsStr text, bool specials, uint32_t* out, size_t cap);
    size_t (*token_bytes)(void* e, uint32_t token, uint8_t* out_buf, size_t cap);
    size_t (*chat_template)(void* e, uint8_t* out_buf, size_t cap);
    size_t (*render)(void* e, QsStr chat_json, uint32_t* out, size_t cap);
    QsVerdict (*context_for)(const QsOpen* o, uint32_t* out);
} QsEngine;

/* ── Pluggable Model Backend Vtable (`QsModelVtable`, ABI v3) ──────────────── */

typedef struct QsModelInfo {
    uint32_t size;
    uint32_t vocab_size;
    uint32_t context_window;
    uint32_t max_concurrent;
    uint32_t prefill_chunk_size;
    uint32_t max_draft_tokens;
    uint32_t embedding_dims;
    uint32_t eos_len;
    uint32_t eos[QS_MAX_MODEL_EOS];
    uint8_t name[QS_MAX_MODEL_NAME_BYTES];
    uint8_t version[QS_MAX_MODEL_VERSION_BYTES];
    uint8_t startup[QS_MAX_MODEL_STARTUP_BYTES];
    uint8_t has_prefix_cache; /* 0 or 1 */
    uint8_t owns_tokenizer; /* 0 or 1 */
    uint8_t owns_template; /* 0 or 1 */
    uint8_t supports_prompt_logprobs; /* 0 or 1 */
    uint8_t _pad[4];
} QsModelInfo;

typedef struct QsModelVtable {
    uint32_t size;
    uint32_t version;

    uint8_t name[QS_MAX_MODEL_NAME_BYTES];
    uint8_t model_version[QS_MAX_MODEL_VERSION_BYTES];

    /* discovery & lifecycle */
    bool (*probe)(QsStr model_dir, QsStr config_json, QsVerdict* out);
    QsVerdict (*load_bytes)(const QsOpen* o, uint64_t* bytes);
    QsVerdict (*context_for)(const QsOpen* o, uint32_t* out);
    void* (*open)(const QsOpen* o, QsModelInfo* out_info, QsVerdict* out_verdict);
    void (*close)(void* model);

    /* slot lifecycle (engine worker thread only) */
    QsVerdict (*alloc_slot)(void* model, uint64_t req_id, QsSpanU32 prompt,
                            const QsCacheHint* cache_hint, uint64_t* out_slot, uint32_t* out_cached);
    void (*free_slot)(void* model, uint64_t seq, uint32_t keep_len, uint64_t cache_key);
    QsVerdict (*rewind_slot)(void* model, uint64_t seq, uint32_t new_len);

    /* execution (engine worker thread only; copy-out f32 logits into host buffer) */
    QsVerdict (*prefill)(void* model, uint64_t seq, QsSpanU32 tokens, uint32_t pos_offset,
                         bool is_last_chunk, float* out_logits, size_t out_logits_cap, size_t* out_logits_len);
    QsVerdict (*decode_step)(void* model, QsSpanU64 seqs, QsSpanU32 tokens,
                             float* out_logits, size_t out_logits_cap, size_t* out_logits_len);

    /* optional speculative drafting & verify (engine worker thread only) */
    QsVerdict (*draft_step)(void* model, uint64_t seq, uint32_t last_token, uint32_t max_draft,
                            uint32_t* out_draft_tokens, float* out_draft_probs, uint32_t* out_n_draft);
    QsVerdict (*verify_step)(void* model, uint64_t seq, uint32_t root_token,
                             QsSpanU32 draft_tokens, float* out_logits, size_t out_logits_cap, size_t* out_logits_len);

    /* host telemetry & pressure trim */
    void (*memory_stats)(void* model, QsMemory* out);
    uint64_t (*trim)(void* model, uint64_t want_bytes);

    /* optional copy-out tokenizer / chat template / report hooks (return required length;
       host treats ret > cap as truncated and only cap elements written) */
    size_t (*tokenize)(void* model, QsStr text, bool specials, uint32_t* out, size_t cap);
    size_t (*token_bytes)(void* model, uint32_t token, uint8_t* out_buf, size_t cap);
    size_t (*chat_template)(void* model, uint8_t* out_buf, size_t cap);
    size_t (*report_json)(void* model, uint8_t what, uint8_t* out_buf, size_t cap);
} QsModelVtable;

/* ── Exported Library Symbols ──────────────────────────────────────────────── */

#define QS_ENGINE_OK                     0
#define QS_ENGINE_ERR_INVALID_ARG       (-1)
#define QS_ENGINE_ERR_ALREADY_REGISTERED (-2)
#define QS_ENGINE_ERR_REGISTRY_FULL     (-3)

/* Copies the engine's table to `out_table`, sets `*out_written` to its size and returns QS_ENGINE_OK. If `cap` is less
   than sizeof(QsEngine), it returns another value and writes nothing past `cap`; `*out_written` is then not defined. */
int qs_engine_plugin_init_v2(QsEngine* out_table, uint32_t cap, uint32_t* out_written);
int qs_engine_register_model(const QsModelVtable* vtable);
size_t qs_engine_registered_model_count(void);

/*
 * Optional symbol of an engine library that has open-time options (#1656). libquickengine itself has
 * none and does not export it. It returns the byte length of the engine's option list, a JSON text of
 * at most QS_MAX_OPTIONS_SCHEMA_BYTES bytes. If out_buf is not NULL and cap is at least that length,
 * it also copies the text to out_buf, without a terminating NUL. Otherwise it writes nothing. It must
 * not open a model or allocate GPU resources.
 */
#define QS_ENGINE_OPTIONS_SCHEMA_SYMBOL "qs_engine_options_schema_v1"
#define QS_MAX_OPTIONS_SCHEMA_BYTES     65536u
typedef size_t (*QsEngineOptionsSchemaV1Fn)(uint8_t* out_buf, size_t cap);

/* ── Compile-Time 64-Bit ABI Size Assertions ───────────────────────────────── */

#if (defined(__STDC_VERSION__) && __STDC_VERSION__ >= 201112L) || (defined(__cplusplus) && __cplusplus >= 201103L)
#if defined(__LP64__) || defined(_WIN64) || (UINTPTR_MAX == UINT64_MAX)
#ifdef __cplusplus
#define QS_STATIC_ASSERT(cond, msg) static_assert(cond, msg)
#else
#define QS_STATIC_ASSERT(cond, msg) _Static_assert(cond, msg)
#endif
QS_STATIC_ASSERT(sizeof(QsStr)         == 16,   "QsStr size mismatch");
QS_STATIC_ASSERT(sizeof(QsVerdict)     == 4104, "QsVerdict size mismatch");
QS_STATIC_ASSERT(sizeof(QsLogMsg)      == 520,  "QsLogMsg size mismatch");
QS_STATIC_ASSERT(sizeof(QsHost)        == 40,   "QsHost size mismatch");
QS_STATIC_ASSERT(sizeof(QsOpen)        == 112,  "QsOpen size mismatch");
QS_STATIC_ASSERT(sizeof(QsInfo)        == 520,  "QsInfo size mismatch");
QS_STATIC_ASSERT(sizeof(QsSampling)    == 56,   "QsSampling size mismatch");
QS_STATIC_ASSERT(sizeof(QsBias)        == 8,    "QsBias size mismatch");
QS_STATIC_ASSERT(sizeof(QsLogprob)     == 172,  "QsLogprob size mismatch");
QS_STATIC_ASSERT(sizeof(QsStats)       == 624,   "QsStats size mismatch");
QS_STATIC_ASSERT(sizeof(QsEvent)       == 16888, "QsEvent size mismatch");
QS_STATIC_ASSERT(sizeof(QsSink)        == 16,    "QsSink size mismatch");
QS_STATIC_ASSERT(sizeof(QsStatus)      == 32,    "QsStatus size mismatch");
QS_STATIC_ASSERT(sizeof(QsMemory)      == 32,    "QsMemory size mismatch");
QS_STATIC_ASSERT(sizeof(QsBill)        == 48,    "QsBill size mismatch");
QS_STATIC_ASSERT(sizeof(QsEngine)      == 160,   "QsEngine size mismatch");
QS_STATIC_ASSERT(sizeof(QsModelInfo)   == 520,   "QsModelInfo size mismatch");
QS_STATIC_ASSERT(sizeof(QsModelVtable) == 248,   "QsModelVtable size mismatch");
QS_STATIC_ASSERT(offsetof(QsStats, spec_mode)           == 48,    "QsStats.spec_mode offset");
QS_STATIC_ASSERT(offsetof(QsStats, telemetry_json)      == 112,   "QsStats.telemetry_json offset");
QS_STATIC_ASSERT(offsetof(QsEvent, has_stats)           == 6,     "QsEvent.has_stats offset");
QS_STATIC_ASSERT(offsetof(QsEvent, stats)               == 11992, "QsEvent.stats offset");
QS_STATIC_ASSERT(offsetof(QsEvent, verdict)             == 12616, "QsEvent.verdict offset");
QS_STATIC_ASSERT(offsetof(QsEvent, finish_details)      == 16728, "QsEvent.finish_details offset");
QS_STATIC_ASSERT(offsetof(QsEvent, loop_trim_start)     == 16856, "QsEvent.loop_trim_start offset");
QS_STATIC_ASSERT(offsetof(QsEvent, sample_rate)         == 16880, "QsEvent.sample_rate offset");
QS_STATIC_ASSERT(offsetof(QsModelInfo, name)            == 160,   "QsModelInfo.name offset");
QS_STATIC_ASSERT(offsetof(QsModelInfo, version)         == 224,   "QsModelInfo.version offset");
QS_STATIC_ASSERT(offsetof(QsModelInfo, startup)         == 256,   "QsModelInfo.startup offset");
QS_STATIC_ASSERT(offsetof(QsModelInfo, has_prefix_cache)== 512,   "QsModelInfo.has_prefix_cache offset");
QS_STATIC_ASSERT(offsetof(QsModelInfo, owns_tokenizer)  == 513,   "QsModelInfo.owns_tokenizer offset");
QS_STATIC_ASSERT(offsetof(QsModelInfo, owns_template)   == 514,   "QsModelInfo.owns_template offset");
QS_STATIC_ASSERT(offsetof(QsModelInfo, supports_prompt_logprobs) == 515, "QsModelInfo.supports_prompt_logprobs offset");
QS_STATIC_ASSERT(offsetof(QsModelVtable, probe)         == 104,   "QsModelVtable.probe offset");
QS_STATIC_ASSERT(offsetof(QsModelVtable, report_json)   == 240,   "QsModelVtable.report_json offset");
#undef QS_STATIC_ASSERT
#endif
#endif

#ifdef __cplusplus
}
#endif

#endif /* QUICKSILVER_QUICKENGINE_H */
