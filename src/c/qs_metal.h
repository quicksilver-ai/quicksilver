// Quicksilver public-Metal C ABI (hidden visibility when statically linked into plugins).
// All Objective-C ARC memory management lives in qs_metal.m.
#ifndef QUICKSILVER_QS_METAL_H
#define QUICKSILVER_QS_METAL_H

#include <stddef.h>
#include <stdint.h>
#include "../../include/quicksilver_backend.h"

#ifndef QS_HIDDEN
#define QS_HIDDEN __attribute__((visibility("hidden")))
#endif

// Single source of truth for Metal runtime limits; replay codes, barrier modes, math modes
// (`QsMathMode` / `QS_MATH_*`), and descriptor structs are defined once in
// `include/quicksilver_backend.h` and inherited/aliased here.
// Plain C (no ObjC/Metal includes) so Zig imports via `b.addTranslateC` on all targets.
#define QS_METAL_MAX_BUFFERS 31u
#define QS_METAL_MIN_BUFFER_LEN 16u
#define QS_METAL_MAX_INLINE_BYTES 4096u

typedef enum QsMetalReplayRc {
    QS_METAL_RC_OK = QS_BACKEND_RC_OK,
    QS_METAL_RC_BAD_ARG = QS_BACKEND_RC_BAD_ARG,
    QS_METAL_RC_SLOT_OVERFLOW = QS_BACKEND_RC_SLOT_OVERFLOW,
    QS_METAL_RC_BAD_SHAPE = QS_BACKEND_RC_BAD_SHAPE,
} QsMetalReplayRc;

typedef enum QsMetalBarrierMode {
    QS_METAL_BARRIER_SCHEDULED = QS_BACKEND_BARRIER_SCHEDULED,
    QS_METAL_BARRIER_NONE = QS_BACKEND_BARRIER_NONE,
    QS_METAL_BARRIER_ALL = QS_BACKEND_BARRIER_ALL,
} QsMetalBarrierMode;

#ifdef __cplusplus
extern "C" {
#endif

QS_HIDDEN const char* qs_metal_last_error(void);
#ifdef QS_ENABLE_TEST_PROBES
QS_HIDDEN void qs_metal_set_residency_refresh_ms_override(long ms);
QS_HIDDEN void qs_metal_reset_eager_imp_hits(void);
QS_HIDDEN uint64_t qs_metal_eager_imp_hits(void);
QS_HIDDEN void qs_metal_test_autorelease_cfdata(uint32_t tag);
QS_HIDDEN const void* qs_metal_test_unpooled_buffer_contents(void* buf);
QS_HIDDEN int qs_metal_test_is_debug_device(void* dev);
// Counts of qs_cmdbuf_wait since the last reset: status polls, and waits that had to block.
QS_HIDDEN void qs_metal_reset_wait_counts(void);
QS_HIDDEN void qs_metal_wait_counts(uint64_t* out_polls, uint64_t* out_blocks);
#endif

QS_HIDDEN void* qs_device_default(void);
QS_HIDDEN void qs_device_release(void* dev);
QS_HIDDEN int qs_metal_start_capture(void* dev, const char* path);
QS_HIDDEN void qs_metal_stop_capture(void* dev);

QS_HIDDEN void* qs_queue_create(void* dev, int enable_residency_sets);
QS_HIDDEN void qs_queue_release(void* queue);
QS_HIDDEN void qs_queue_make_resident(void* queue, void* buf);
QS_HIDDEN void qs_queue_evict_resident(void* queue, void* buf);
QS_HIDDEN void qs_queue_commit_residency(void* queue);
#ifdef QS_ENABLE_TEST_PROBES
QS_HIDDEN int qs_queue_residency_stats(
    void* queue,
    uint32_t* out_refs,
    uint64_t* out_commits,
    uint64_t* out_timer_fires,
    int* out_dirty);
QS_HIDDEN int qs_queue_residency_contains(void* queue, void* buf);
QS_HIDDEN int qs_buffer_tracking_info(void* buf, int* out_is_untracked, int* out_has_heap);
QS_HIDDEN size_t qs_buffer_retain_count(void* buf);
#endif

QS_HIDDEN void* qs_buffer_alloc(void* dev, size_t length);
QS_HIDDEN void* qs_buffer_wrap_nocopy(void* dev, void* page_aligned_ptr, size_t page_aligned_len);
QS_HIDDEN void* qs_buffer_retain(void* buf);
QS_HIDDEN void qs_buffer_release(void* buf);
QS_HIDDEN void* qs_buffer_contents(void* buf);
QS_HIDDEN size_t qs_buffer_length(void* buf);
QS_HIDDEN int qs_buffer_copy_to_host(void* queue, void* buf, void* dst, size_t len);

QS_HIDDEN int qs_library_register_precompiled(
    const uint8_t source_sha256[32],
    uint32_t lang_ver,
    int math_mode,
    const void* metallib_bytes,
    size_t metallib_len);
QS_HIDDEN int qs_library_precompiled_count(void);
QS_HIDDEN int qs_library_precompiled_loaded_count(void);
/* Read-only cache lookup used by precompile GPU tests and Release loud-miss telemetry (Slice 2). */
QS_HIDDEN int qs_library_is_precompiled(
    void* dev,
    const char* source,
    size_t source_len,
    uint32_t lang_ver,
    int math_mode);
QS_HIDDEN int qs_precompiled_lang_ver_matches(uint32_t entry_lang_ver, uint32_t runtime_lang_ver);
QS_HIDDEN uint64_t qs_library_record_precompiled_miss(void);
QS_HIDDEN uint64_t qs_library_precompiled_miss_count(void);
QS_HIDDEN uint64_t qs_library_runtime_compile_count(void);
QS_HIDDEN size_t qs_library_runtime_compile_name(
    uint64_t index,
    uint64_t* out_total,
    char* out_buf,
    size_t out_cap);

enum {
    QS_MTL_MATH_MODE_SAFE = 0,
    QS_MTL_MATH_MODE_FAST = 2,
};

enum {
    QS_MTL_FP_FUNCTIONS_FAST = 0,
    QS_MTL_FP_FUNCTIONS_PRECISE = 1,
};

enum {
    QS_MACRO_REQUIRE_PRECISE = 1u << 0,
    QS_MACRO_FP_CONTRACT_ON = 1u << 1,
    QS_MACRO_FAST_MATH = 1u << 2,
};

QS_HIDDEN void* qs_pipeline_compile(
    void* dev,
    const char* source,
    size_t source_len,
    const char* fn_name,
    uint32_t lang_ver,
    int math_mode,
    uint32_t mtl_math_mode,
    uint32_t mtl_fp_functions,
    uint32_t macro_mask,
    const QsBackendFnConstant* constants,
    uint32_t n_constants,
    uint32_t* out_max_tg_threads,
    uint32_t* out_simd_width,
    uint32_t* out_written_slots,
    uint8_t* out_has_written_slots);
QS_HIDDEN void* qs_pipeline_compile_with_sha(
    void* dev,
    const char* source,
    size_t source_len,
    const uint8_t* precomputed_sha256,
    const char* fn_name,
    uint32_t lang_ver,
    int math_mode,
    uint32_t mtl_math_mode,
    uint32_t mtl_fp_functions,
    uint32_t macro_mask,
    const QsBackendFnConstant* constants,
    uint32_t n_constants,
    uint32_t* out_max_tg_threads,
    uint32_t* out_simd_width,
    uint32_t* out_written_slots,
    uint8_t* out_has_written_slots,
    uint8_t* out_is_precompiled);
QS_HIDDEN void* qs_pipeline_compile_metallib(
    void* dev,
    const void* metallib_bytes,
    size_t metallib_len,
    const char* fn_name,
    const QsBackendFnConstant* constants,
    uint32_t n_constants,
    uint32_t* out_max_tg_threads,
    uint32_t* out_simd_width,
    uint32_t* out_written_slots,
    uint8_t* out_has_written_slots);
QS_HIDDEN uint32_t qs_pipeline_static_tg_memory_length(void* pso);
QS_HIDDEN void qs_pipeline_release(void* pso);

QS_HIDDEN void* qs_shared_event_create(void* dev);
QS_HIDDEN void qs_shared_event_release(void* ev);
QS_HIDDEN uint64_t qs_shared_event_value(void* ev);
QS_HIDDEN void qs_shared_event_signal_cpu(void* ev, uint64_t value);

QS_HIDDEN void* qs_cmdbuf_begin(void* queue, int unretained);
QS_HIDDEN int qs_cmdbuf_wait_shared_event(void* cb, void* shared_event, uint64_t value);
QS_HIDDEN int qs_cmdbuf_signal_shared_event(void* cb, void* shared_event, uint64_t value);

QS_HIDDEN void* qs_cmdbuf_begin_compute(void* cb);
QS_HIDDEN void* qs_cmdbuf_begin_compute_concurrent(void* cb);
typedef QsBackendReplayCmd QsMetalReplayCmd;
typedef QsBackendReplayBind QsMetalReplayBind;
typedef QsBackendReplayPatchTensor QsMetalPatchTensor;

QS_HIDDEN void qs_encoder_set_pso(void* enc, void* pso);
QS_HIDDEN void qs_encoder_set_buffer(void* enc, void* buf, size_t offset, uint32_t index);
QS_HIDDEN int qs_encoder_set_buffers(void* enc, void* const* bufs, const size_t* offsets, uint32_t start_index, uint32_t count);
QS_HIDDEN int qs_encoder_replay_batch(
    void* enc,
    const QsMetalReplayCmd* cmds,
    uint32_t n_cmds,
    const QsMetalReplayBind* binds,
    uint32_t n_binds,
    const uint8_t* bytes_pool,
    size_t bytes_pool_len,
    const QsMetalPatchTensor* patches,
    uint32_t n_patches,
    uint8_t barrier_mode);
QS_HIDDEN void qs_encoder_set_bytes(void* enc, const void* bytes, size_t length, uint32_t index);
QS_HIDDEN void qs_encoder_set_tgmem(void* enc, size_t length, uint32_t index);
QS_HIDDEN void qs_encoder_barrier_buffers(void* enc);
QS_HIDDEN void qs_encoder_dispatch_threadgroups(
    void* enc,
    uint32_t gx, uint32_t gy, uint32_t gz,
    uint32_t tx, uint32_t ty, uint32_t tz);
QS_HIDDEN void qs_encoder_dispatch_threads(
    void* enc,
    uint32_t gx, uint32_t gy, uint32_t gz,
    uint32_t tx, uint32_t ty, uint32_t tz);
QS_HIDDEN void qs_encoder_end(void* enc);

typedef QsBackendCmdCompletedFn QsCmdBufCompletedFn;

QS_HIDDEN int qs_metal_map_cmdbuf_status(int mtl_status);
QS_HIDDEN int qs_cmdbuf_add_completed_handler(void* cb, QsCmdBufCompletedFn fn, void* ctx);
QS_HIDDEN int qs_cmdbuf_commit(void* cb);
// Spins for at most spin_ns, then blocks. 0 blocks at once.
QS_HIDDEN int qs_cmdbuf_wait(void* cb, uint64_t spin_ns, double* out_gpu_start_s, double* out_gpu_end_s);
QS_HIDDEN int qs_cmdbuf_commit_and_wait(void* cb, uint64_t spin_ns, double* out_gpu_start_s, double* out_gpu_end_s);
QS_HIDDEN void qs_cmdbuf_release(void* cb);

#ifdef __cplusplus
}
#endif

#endif // QUICKSILVER_QS_METAL_H
