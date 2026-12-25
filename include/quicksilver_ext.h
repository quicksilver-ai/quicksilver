// Quicksilver Public C ABI — `ext.` Extensions, Multi-Backend Selection & Custom Op Registry (`libquicksilver`).
// Drop-in `mlx_*` C ABI symbols are exported alongside `qs_ext_*` when built with `-Dexport-mlx-abi=true`.
// Note: optional `mlx_*` drop-in exports preserve upstream `mlx-c` error-handler semantics
// (`mlx_set_error_handler`) and do not populate `qs_ext_last_error()`. All `qs_*` exports
// (including `qs_mlx_*`) clear `qs_ext_last_error()` on entry and populate it on failure.
#ifndef QUICKSILVER_EXT_H
#define QUICKSILVER_EXT_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#ifndef QS_BACKEND_KIND_DEFINED
#define QS_BACKEND_KIND_DEFINED
typedef enum QsBackendKind {
    QS_BACKEND_METAL = 0,
    QS_BACKEND_CUDA = 1,
    QS_BACKEND_HIP = 2,
    QS_BACKEND_RDNA4_HSA = 3,
} QsBackendKind;
#endif

// Matches `quicksilver.DType` (`QsTensorView.dtype`, distinct from `mlx_dtype` where bfloat16 = 12).
typedef enum QsDType {
    QS_DTYPE_BOOL = 0,
    QS_DTYPE_UINT8 = 1,
    QS_DTYPE_UINT16 = 2,
    QS_DTYPE_UINT32 = 3,
    QS_DTYPE_UINT64 = 4,
    QS_DTYPE_INT8 = 5,
    QS_DTYPE_INT16 = 6,
    QS_DTYPE_INT32 = 7,
    QS_DTYPE_INT64 = 8,
    QS_DTYPE_FLOAT16 = 9,
    QS_DTYPE_FLOAT32 = 10,
    QS_DTYPE_BFLOAT16 = 11,
} QsDType;

typedef enum QsMathOrder {
    QS_MATH_ORDER_FAST_LOSSLESS = 0,
    QS_MATH_ORDER_MLX = 1,
} QsMathOrder;

#define QS_PLUGIN_ABI_VERSION 2u
#define QS_OP_NAME_MAX 256u

#define QS_BACKEND_MASK_METAL (1u << 0)
#define QS_BACKEND_MASK_CUDA  (1u << 1)
#define QS_BACKEND_MASK_HIP   (1u << 2)
#define QS_BACKEND_MASK_RDNA4 (1u << 3)
#define QS_BACKEND_MASK_ALL   (QS_BACKEND_MASK_METAL | QS_BACKEND_MASK_CUDA | QS_BACKEND_MASK_HIP | QS_BACKEND_MASK_RDNA4)

#define QS_OP_FLAG_DETERMINISTIC  (1u << 0)
#define QS_OP_FLAG_INPLACE        (1u << 1)
#define QS_OP_FLAG_REPLAYABLE     (1u << 2)
/* Bit (1u << 3) is reserved and forbidden: ops cannot override an existing name. */

// Select active backend before first op (`QS_BACKEND_METAL`, `QS_BACKEND_CUDA`, `QS_BACKEND_HIP`, `QS_BACKEND_RDNA4_HSA`).
// Existing arrays may be freed after `qs_ext_init_backend` returns (as on main), but an array free
// must not run concurrently with `qs_ext_init_backend`.
int qs_ext_init_backend(int backend_kind);
// Close the global registry first, quiesce the active runtime streams and handlers, run plugin
// `deinit` callbacks, and then destroy the runtime.
// Concurrency contract: `qs_ext_register_op`, `qs_ext_freeze`, and `qs_ext_shutdown` must not
// run concurrently with each other or with `qs_ext_invoke_op`; the caller serializes them
// (normally one thread for setup and teardown). `deinit` runs once per `userdata` under the
// runtime teardown lock (with the runtime already quiesced): `deinit` may only free host memory
// and existing `mlx_array` handles, and must not call `qs_ext_shutdown`, `qs_ext_init_backend`,
// or any `mlx_*` op that re-enters runtime initialization.
// Any caller session invoking plugin ops on a standalone Context—and any standalone ReplayGraph
// (`qs_ext_graph_create` or Zig `ReplayGraph`) that recorded plugin ops—must finish (and be
// cleared or destroyed) before `qs_ext_shutdown`. Arrays may be freed after `qs_ext_shutdown`
// returns, but an array free must not run concurrently with `qs_ext_shutdown`.
// Returns 0 on success; -1 while readers are still live (leaving both the frozen registry and the
// active runtime untouched so the call may be safely retried) or if already shut down.
// On success, the global registry stays permanently Closed; subsequent registry calls
// (`qs_ext_register_op`, `qs_ext_freeze`, `qs_ext_has_op`, `qs_ext_invoke_op`, `qs_ext_list_ops`,
// `qs_ext_op_count`) return -1 with `qs_ext_last_error()` set.
int qs_ext_shutdown(void);
const char* qs_ext_last_error(void);

// Math order of the native API (`QS_MATH_ORDER_FAST_LOSSLESS = 0`, `QS_MATH_ORDER_MLX = 1`, or `-1` to restore the
// `QUICKSILVER_MATH_ORDER` env default). The `mlx_*` ABI ignores it and always runs MLX's order.
// Returns 0 on success, -1 on invalid value.
int qs_ext_set_math_order(int order);
int qs_ext_get_math_order(void);

// Narrow-only external host/server GPU memory budget (e.g. `qsrv --memory-budget-mb`, #1028).
// Applies `budget_bytes` to all joined and future device `MemoryLedger` instances (clamped
// `<= alloc_ceiling`; pass 0 to clear) and trims any active runtime pool. Strictly infallible;
// clears `qs_ext_last_error()` and returns the resulting effective allocation limit in bytes.
uint64_t qs_ext_set_memory_budget(uint64_t budget_bytes);

// Generic MemPool Warmbuffer: pre-allocates, page-faults, and registers Metal residency for a
// balanced slab ladder (`64 KiB .. 64 MiB`) up to `budget_bytes`. Initializes the runtime lazily
// if needed; returns total bytes warmed. When `budget_bytes == 0`, returns 0 and clears
// `qs_ext_last_error()`; when `budget_bytes > 0` and 0 bytes are warmed (runtime init error,
// cache limit 0 / exhausted, budget below minimum 64 KiB slab, or allocation failure), returns 0
// with `qs_ext_last_error()` populated.
size_t qs_mlx_prewarm_pool(size_t budget_bytes);
// Commit any pending Metal residency updates (weights, aligned slabs, warm pool) immediately.
// Strictly infallible (no-op when clean or before runtime initialization); clears `qs_ext_last_error()`.
void qs_mlx_commit_residency(void);
// Tune primary GPU stream eager CB dispatch threshold (0 or 48 restores the default,
// stock MLX's commit rule).
// Returns previous value and clears `qs_ext_last_error()` when the runtime is active; if called
// before runtime initialization, returns default 48 without persisting and sets `qs_ext_last_error()`.
uint32_t qs_mlx_set_stream_cb_dispatches(uint32_t max_dispatches);
// Explicitly declare which input buffer slots (bit `i` = input `i`, `0 <= i < num_inputs`,
// `i < 31`) a custom Metal kernel (`mlx_fast_metal_kernel.ctx`) mutates in place (#875).
// Declared writable inputs are emitted as `device T*` in the generated MSL signature; all
// other inputs default to read-only `const device T*`, and runtime ordering, barriers, and
// write epochs read compiled Metal pipeline reflection (`written_slots`).
// Pass `0` (or legacy `0xFFFFFFFFu`, normalized to `0`) for strictly read-only inputs.
// Refuses any mask with bits set at or above `num_inputs` (or bit 31 when != `0xFFFFFFFFu`),
// and refuses calls after the kernel's first `apply`.
// Returns 0 on success, -1 on invalid arguments or post-apply call (sets `qs_ext_last_error()`).
int qs_mlx_fast_metal_kernel_set_write_mask(void* kernel_ctx, uint32_t write_in_mask);
// Set the Metal compilation math mode for a custom Metal kernel (`mlx_fast_metal_kernel.ctx`)
// before its first `apply` (`0` = safe, `2` = fast; matches MLX `fast::MathMode` enum values).
// Refuses unsupported values (including `1` / relaxed) and post-apply calls.
// Returns 0 on success, -1 on error (sets `qs_ext_last_error()`).
int qs_mlx_fast_metal_kernel_set_math_mode(void* kernel_ctx, int math_mode);
// Gated delta update carrying MLX 0.33.0's optional `state_at` / `intermediate_states` parameters
// (`mlx-c`'s `mlx_fast_gated_delta_update` omits them). `out_vec_ctx` is `&mlx_vector_array.ctx`;
// each input `*_ctx` is the `.ctx` field of an `mlx_array` or `mlx_stream` (`NULL` when omitted).
// Returns 0 on success, -1 on error (sets `qs_ext_last_error()` and invokes the `mlx` error handler).
int qs_mlx_fast_gated_delta_update_states(
    void** out_vec_ctx,
    void* q_ctx,
    void* k_ctx,
    void* v_ctx,
    void* gates_ctx,
    void* beta_ctx,
    void* initial_ctx,
    void* mask_ctx,
    bool has_state_at,
    int state_at,
    bool intermediate_states,
    void* stream_ctx);
// Enable or disable TF32 (NAX) execution for float32 ops in the `mlx_*` ABI
// (`0` = full IEEE-754 float32, `1` = allow TF32, `-1` = restore the `MLX_ENABLE_TF32` env default).
// Returns 0 on success, -1 on invalid value (sets `qs_ext_last_error()`).
int qs_mlx_set_enable_tf32(int enable);
// Query effective TF32 setting (`0` = disabled, `1` = enabled, `-1` on invalid `MLX_ENABLE_TF32`
// env value with `qs_ext_last_error()` set).
int qs_mlx_get_enable_tf32(void);
// Enable or disable opt-in int8-activation NAX affine quantized_matmul (`qmm_int_nax`) in the `mlx_*` ABI
// (`0` = disabled, `1` = enabled, `-1` = restore the `MLX_ENABLE_INT8_QMM` env default).
// Returns 0 on success, -1 on invalid value (sets `qs_ext_last_error()`).
int qs_mlx_set_enable_int8_qmm(int enable);
// Query effective int8 QMM setting (`0` = disabled, `1` = enabled, `-1` on invalid `MLX_ENABLE_INT8_QMM`
// env value with `qs_ext_last_error()` set).
int qs_mlx_get_enable_int8_qmm(void);
// KV cache allocations of the `mlx_*` layer (#1514). `*_bytes` and `*_buffers` are in use now; `n_*` and `alloc_bytes`
// count since the process started, one `n_*` per detection rule. `large_waste` is the part of pool buffers of 1 MiB or
// more in use that nobody asked for: if it stays high while a cache is held, the rules missed that cache.
// `QUICKSILVER_KV_TRACE=1` also writes each allocation to stderr.
typedef struct qs_mlx_kv_alloc_stats_t {
    uint64_t kv_bytes;
    uint64_t kv_buffers;
    uint64_t alloc_bytes;
    uint64_t n_born;
    uint64_t n_grow;
    uint64_t n_rows;
    uint64_t n_pad;
    uint64_t n_copy;
    uint64_t large_bytes;
    uint64_t large_waste;
} qs_mlx_kv_alloc_stats_t;
// Returns 0, or -1 if `out` is null (sets `qs_ext_last_error()`). All zero before the runtime starts.
int qs_mlx_kv_alloc_stats(qs_mlx_kv_alloc_stats_t* out);
// Quantized matmul carrying an optional NVFP4 `global_scale` (`mlx-c`'s `mlx_quantized_matmul`
// omits MLX 0.33.0's `global_scale` parameter). Each `*_ctx` pointer is the `.ctx` field of an
// `mlx_array` or `mlx_stream` (`NULL` when omitted).
// Returns 0 on success, -1 on error (sets `qs_ext_last_error()` and invokes the `mlx` error handler).
int qs_mlx_quantized_matmul_global_scale(
    void** res_ctx,
    void* x_ctx,
    void* w_ctx,
    void* scales_ctx,
    void* biases_ctx,
    bool transpose,
    bool has_group_size,
    int group_size,
    bool has_bits,
    int bits,
    const char* mode,
    void* global_scale_ctx,
    void* stream_ctx);
// Host pointer to an array's first element that the caller may write through. Waits until the GPU
// work submitted so far no longer writes or reads the array's memory (`mlx_array_data_*` waits for
// writes only). It cannot cover work submitted after it returns. `array_ctx` is the `.ctx` field of
// an `mlx_array`; `*out` is NULL for an array without elements.
// Returns 0 on success, -1 on error (null argument, immutable memory; sets `qs_ext_last_error()`).
int qs_mlx_array_writable_data(void** out, void* array_ctx);
// The number of dimensions, shape, `mlx_dtype` and element count of an array in one call: the values of `mlx_array_ndim`,
// `mlx_array_shape`, `mlx_array_dtype` and `mlx_array_size`. Does not evaluate the array. `*shape` stays valid while the
// array is alive. `array_ctx` is the `.ctx` field of an `mlx_array`.
// Returns 0 on success, -1 on error (null argument; sets `qs_ext_last_error()`).
int qs_mlx_array_info(size_t* ndim, const int** shape, int* dtype, size_t* size, void* array_ctx);
// Allocate an uninitialized page-exact GPU array (`UNPOOLED_CLASS`, `PooledBuf.exact = true`,
// 16 KiB page-rounded, demand-bounded same-size reuse on release; `#1514`). Explicit entry into
// the long-lived KV/cache allocation path with full MemoryLedger admission, memory-limit
// backpressure/wait, and residency.
// Must be called outside an active `NativeDirectSession` / capture session.
// `out_array_ctx` is a pointer to an `mlx_array.ctx` slot (existing array released if non-NULL).
// Returns 0 on success, -1 on error (sets `qs_ext_last_error()`).
int qs_mlx_empty_exact(
    void** out_array_ctx,
    const int* shape,
    size_t shape_num,
    int dtype);
// Populate `*keys_ctx` (the `.ctx` field of an `mlx_vector_string`, releasing any previous
// vector if non-NULL) with the metadata keys of `gguf_ctx` (`mlx_io_gguf.ctx`).
// `mlx-c` has no function to list GGUF metadata keys; bindings call this helper instead of
// re-reading the file.
// Returns 0 on success, -1 on error (null argument or out of memory; sets `qs_ext_last_error()`).
int qs_mlx_io_gguf_get_metadata_keys(void** keys_ctx, void* gguf_ctx);

// Stream-0 exclusive session holder contract:
// While a thread holds an open `NativeDirectSession` or `NativeGraph` replay on stream 0,
// other threads' `mlx_*` opens on stream 0 wait until the holder commits or aborts (no timeout).
// A session holder must not wait on another thread's `mlx_*` call while holding stream 0.
// Failed/aborted epochs remain refused per epoch for arrays written in that epoch
// (`mlx_array_eval` and scalar item reads return non-zero, and `mlx_array_data_*` returns NULL);
// `mlx_synchronize` returns non-zero the first time it covers a failed/aborted epoch on the stream.

// Managed payload destructors (`mlx_array_new_data_managed_payload`):
// A payload destructor may run on any thread (including a backend command-buffer completion
// thread) once the last host and GPU reference drops, and must not call `mlx_*` APIs.

// Zero-copy host-writable staging contract (`mlx_empty` + `mlx_array_data_raw`):
// Outside a Zig `tls_session`, `mlx_empty` returns a GPU-idle pooled slab. Host-scatter callers
// must acquire a writable pointer via `mlx_array_data_raw` (never by casting read-only typed
// accessors such as `mlx_array_data_uint8`) and overwrite every byte later read by GPU ops
// (warm pooled slabs have unspecified contents).

// Static bump-pointer scratch Arena (256-byte aligned, zero per-step malloc).
// Lifetime contract:
// - `qs_ext_arena_reset` waits for committed Quicksilver command buffers holding the arena to
//   complete, and refuses (leaving the arena offset unchanged and setting `qs_ext_last_error()`)
//   if an uncommitted Quicksilver command buffer currently holds it, or if the owning context
//   was permanently lost while GPU holds remained elevated (recreate the context to recover).
// - A caller that binds Quicksilver buffers or arenas to its own foreign command buffer (for
//   example via `qs_ext_invoke_op` with a caller-owned `encoder_raw`) must keep those buffers
//   and arenas alive—and must not call `qs_ext_arena_reset` or `qs_ext_arena_destroy`—until
//   that command buffer completes. A command buffer not begun by the active stream pins any
//   pooled slabs it binds until that command buffer completes.
// - A single buffer or arena may be bound to at most 511 concurrently uncommitted Quicksilver
//   command buffers (and at most 511 concurrent non-timeline/foreign command buffers in total);
//   attempting a 512th concurrent bind fails with a busy error (`Error.Busy`) rather than panicking.
// - Returned arenas are not wired; the caller wires them if long-lived residency is required.
void* qs_ext_arena_create(size_t capacity_bytes);
void qs_ext_arena_destroy(void* arena);
void qs_ext_arena_reset(void* arena);
size_t qs_ext_arena_used(void* arena);
size_t qs_ext_arena_high_water(void* arena);

// Zero-allocation ReplayGraph (records all dispatches inside an active session and replays in <0.1 ms).
// Lifetime contract (#265): a ReplayGraph stores raw non-retaining pipeline and buffer handles;
// callers must keep every recorded pipeline, buffer, arena, and plugin op alive until
// `qs_ext_graph_destroy` (or `ReplayGraph.clear`/`deinit`). In particular, any standalone
// ReplayGraph that recorded a plugin op (via `replay_graph_raw` or an attached `encoder_raw`)
// must be cleared or destroyed before `qs_ext_shutdown()`.
void* qs_ext_graph_create(void);
void qs_ext_graph_destroy(void* graph);
size_t qs_ext_graph_cmd_count(void* graph);

// ── Custom Op Registry (`quicksilver.ext.Registry`) ──────────────────────────

typedef struct QsTensorView {
    void* mtl_buf;
    size_t byte_offset;
    uint8_t* host_ptr;
    const void* inline_ptr;
    int32_t shape[8];
    int64_t strides[8];
    uint8_t ndim;
    uint8_t dtype;
    uint8_t _pad[6];
} QsTensorView;

struct QsOpContext;

// Op teardown callback (`QsOpDesc.deinit`):
// - Under the caller-serialized registry lifecycle contract (`qs_ext_register_op`,
//   `qs_ext_freeze`, and `qs_ext_shutdown` must not run concurrently with each other or with
//   `qs_ext_invoke_op`), runs once per distinct non-null `userdata` across all registries when
//   the last op referencing that `userdata` shuts down (including ops registered with
//   `deinit == NULL`).
// - Registering a different non-null `deinit` for an already-held `userdata` is refused.
// - Registering `deinit != NULL` with `userdata == NULL` is refused (`InvalidShape`).
typedef int (*QsOpInvokeFn)(struct QsOpContext* ctx, void* userdata);
typedef void (*QsOpDeinitFn)(void* userdata);

typedef struct QsOpDesc {
    uint32_t struct_size;
    uint32_t abi_version;
    uint32_t backends_mask;
    uint32_t min_inputs;
    uint32_t max_inputs;
    uint32_t num_outputs;
    uint32_t flags;
    uint32_t _pad;
    char name[QS_OP_NAME_MAX];
    void* userdata;
    QsOpInvokeFn invoke;
    QsOpDeinitFn deinit;
} QsOpDesc;

typedef struct QsOpContext {
    uint32_t abi_version;
    int32_t backend_kind;
    void* device_raw;
    // Borrowed from the caller's open command buffer (not guarded by CommandBuffer lifecycle);
    // a plugin op must not end `encoder_raw` or commit/wait/release its parent command buffer.
    // `encoder_raw`, `arena_raw`, and `replay_graph_raw` are host-image-private opaque pointers:
    // foreign or separately core-linked images must treat them strictly as opaque and must never
    // cast or dereference them as internal Zig struct pointers across image boundaries.
    // When `encoder_raw` belongs to a foreign command buffer, the caller must keep all bound
    // Quicksilver buffers and arenas alive (and avoid arena reset/destroy) until it completes.
    void* encoder_raw;
    void* arena_raw;
    void* replay_graph_raw;
    const QsTensorView* inputs;
    size_t num_inputs;
    QsTensorView* outputs;
    size_t num_outputs;
    const void* params_ptr;
    size_t params_len;
    const void* _reserved;
} QsOpContext;

// Register / query / invoke custom ops in the global Quicksilver registry.
// Concurrency contract: `qs_ext_register_op`, `qs_ext_freeze`, and `qs_ext_shutdown` must not
// run concurrently with each other or with `qs_ext_invoke_op`; the caller serializes them
// (normally one thread for setup and teardown). `deinit` runs once per `userdata` under that
// contract.
// Registration is allowed only while building; `qs_ext_freeze` commits the build and is idempotent.
int qs_ext_register_op(const QsOpDesc* desc);
// Freeze the global registry, committing all registered ops. Returns 0 on success, -1 on error.
int qs_ext_freeze(void);
// Query whether an op named `name` is registered.
// Returns 1 if registered, 0 if not registered, or -1 on error (e.g. null name or Closed registry)
// with `qs_ext_last_error()` populated.
int qs_ext_has_op(const char* name);
int qs_ext_invoke_op(const char* name, QsOpContext* ctx);
// Copy NUL-terminated op names back-to-back into `out_buf` (`buf_cap` bytes).
// Writes the number of names written (or total count when `out_buf == NULL` / `buf_cap == 0`)
// to `out_count`, and the total required byte length (including NULs) to `out_required_bytes`.
// Returns 0 on success, or -1 on error (e.g. registry closed/shutting down).
int qs_ext_list_ops(char* out_buf, size_t buf_cap, size_t* out_count, size_t* out_required_bytes);
// Write the number of registered ops to `out_count`.
// Returns 0 on success, or -1 on error (e.g. null `out_count` or Closed registry, setting
// `*out_count = 0` when non-null and populating `qs_ext_last_error()`).
int qs_ext_op_count(size_t* out_count);

#ifdef __cplusplus
}
#endif

#endif // QUICKSILVER_EXT_H
