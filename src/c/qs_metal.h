// Quicksilver public-Metal C ABI (hidden visibility when statically linked into plugins).
// All Objective-C ARC memory management lives in qs_metal.m.
#ifndef QUICKSILVER_QS_METAL_H
#define QUICKSILVER_QS_METAL_H

#include <stddef.h>
#include <stdint.h>

#ifndef QS_HIDDEN
#define QS_HIDDEN __attribute__((visibility("hidden")))
#endif

// Single source of truth for Metal runtime limits, replay codes, and barrier modes.
// Plain C (no ObjC/Metal includes) so Zig imports via `b.addTranslateC` on all targets.
#define QS_METAL_MAX_BUFFERS 31u
#define QS_METAL_MIN_BUFFER_LEN 16u

typedef enum QsMetalReplayRc {
    QS_METAL_RC_OK = 0,
    QS_METAL_RC_BAD_ARG = -1,
    QS_METAL_RC_SLOT_OVERFLOW = -2,
    QS_METAL_RC_BAD_SHAPE = -3,
} QsMetalReplayRc;

typedef enum QsMetalBarrierMode {
    QS_METAL_BARRIER_SCHEDULED = 0,
    QS_METAL_BARRIER_NONE = 1,
    QS_METAL_BARRIER_ALL = 2,
} QsMetalBarrierMode;

#ifdef __cplusplus
extern "C" {
#endif

typedef struct QsDeviceInfo {
    char name[128];
    uint64_t max_buffer_length;
    uint64_t max_recommended_working_set_size;
    uint32_t max_threadgroup_memory_length;
    uint32_t max_threads_per_threadgroup;
    uint32_t language_version; // major << 16 | minor
    uint8_t has_unified_memory;
    uint8_t supports_nax;      // macOS 26.2+ and observed MTLDevice.architecture.name gen >= 17 (>= 18 for 'p')
} QsDeviceInfo;

enum {
    QS_MATH_FAST = 0,
    QS_MATH_PRECISE = 1,
    QS_MATH_RELAXED = 2,
    QS_MATH_MLX_SAFE = 3,
};

QS_HIDDEN const char* qs_metal_last_error(void);
QS_HIDDEN uint8_t qs_metal_nax_eligible(uint8_t is_macos_26_2_plus, const char* arch_name);
QS_HIDDEN int qs_metal_latch_eager_v2(int enabled);
#ifdef QS_ENABLE_TEST_PROBES
QS_HIDDEN void qs_metal_set_residency_refresh_ms_override(long ms);
QS_HIDDEN void qs_metal_reset_eager_imp_hits(void);
QS_HIDDEN uint64_t qs_metal_eager_imp_hits(void);
#endif

QS_HIDDEN void* qs_device_default(void);
QS_HIDDEN void qs_device_release(void* dev);
QS_HIDDEN int qs_device_info(void* dev, QsDeviceInfo* out_info);
QS_HIDDEN int qs_device_arch_name(void* dev, char* out_buf, size_t cap);

QS_HIDDEN void* qs_queue_create(void* dev);
QS_HIDDEN void* qs_queue_create_sharing_residency(void* dev, void* primary_queue);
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
#endif

QS_HIDDEN void* qs_buffer_alloc(void* dev, size_t length);
QS_HIDDEN void* qs_buffer_wrap_nocopy(void* dev, void* page_aligned_ptr, size_t page_aligned_len);
QS_HIDDEN void* qs_buffer_retain(void* buf);
QS_HIDDEN void qs_buffer_purge(void* buf);
QS_HIDDEN void qs_buffer_release(void* buf);
QS_HIDDEN void* qs_buffer_contents(void* buf);
QS_HIDDEN size_t qs_buffer_length(void* buf);

QS_HIDDEN int qs_library_register_precompiled(
    const uint8_t source_sha256[32],
    uint32_t lang_ver,
    int math_mode,
    const void* metallib_bytes,
    size_t metallib_len);
QS_HIDDEN int qs_library_precompiled_count(void);

QS_HIDDEN void* qs_pipeline_compile(
    void* dev,
    const char* source,
    size_t source_len,
    const char* fn_name,
    int math_mode,
    uint32_t* out_max_tg_threads,
    uint32_t* out_simd_width);
QS_HIDDEN void* qs_pipeline_compile_metallib(
    void* dev,
    const void* metallib_bytes,
    size_t metallib_len,
    const char* fn_name,
    uint32_t* out_max_tg_threads,
    uint32_t* out_simd_width);
QS_HIDDEN void qs_pipeline_release(void* pso);

typedef void (*QsEventNotifyFn)(void* ctx);

QS_HIDDEN void* qs_shared_event_create(void* dev);
QS_HIDDEN void qs_shared_event_release(void* ev);
QS_HIDDEN uint64_t qs_shared_event_value(void* ev);
QS_HIDDEN void qs_shared_event_signal_cpu(void* ev, uint64_t value);
QS_HIDDEN int qs_shared_event_notify(void* ev, uint64_t value, QsEventNotifyFn fn, void* ctx);

QS_HIDDEN void* qs_fence_create(void* dev);
QS_HIDDEN void qs_fence_release(void* fence);
QS_HIDDEN void qs_encoder_wait_fence(void* enc, void* fence);
QS_HIDDEN void qs_encoder_update_fence(void* enc, void* fence);

QS_HIDDEN void* qs_cmdbuf_begin(void* queue, int unretained);
QS_HIDDEN int qs_cmdbuf_wait_shared_event(void* cb, void* shared_event, uint64_t value);
QS_HIDDEN int qs_cmdbuf_signal_shared_event(void* cb, void* shared_event, uint64_t value);

QS_HIDDEN void* qs_cmdbuf_begin_compute(void* cb);
QS_HIDDEN void* qs_cmdbuf_begin_compute_concurrent(void* cb);
typedef struct {
    void*    pso;
    uint32_t binding_start;
    uint8_t  binding_count;
    uint8_t  barrier_before;
    uint8_t  use_threadgroups;
    uint8_t  _pad0;
    uint32_t grid[3];
    uint32_t tg[3];
    size_t   tgmem_len;
    uint32_t tgmem_idx;
    uint32_t _pad1;
} QsMetalReplayCmd;

typedef struct {
    void*    mtl_buf;
    size_t   offset_or_len;
    uint32_t bytes_pool_off;
    uint16_t patch_id;
    uint8_t  slot;
    uint8_t  kind; // 0=buffer, 1=inline_bytes, 2=patch_tensor
} QsMetalReplayBind;

typedef struct {
    void*  mtl_buf;
    size_t byte_offset;
} QsMetalPatchTensor;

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

typedef void (*QsCmdBufCompletedFn)(void* ctx, int status);

QS_HIDDEN int qs_metal_map_cmdbuf_status(int mtl_status);
QS_HIDDEN int qs_cmdbuf_add_completed_handler(void* cb, QsCmdBufCompletedFn fn, void* ctx);
QS_HIDDEN int qs_cmdbuf_commit(void* cb);
QS_HIDDEN int qs_cmdbuf_wait(void* cb, double* out_gpu_start_s, double* out_gpu_end_s);
QS_HIDDEN int qs_cmdbuf_commit_and_wait(void* cb, double* out_gpu_start_s, double* out_gpu_end_s);
QS_HIDDEN void qs_cmdbuf_release(void* cb);

#ifdef __cplusplus
}
#endif

#endif // QUICKSILVER_QS_METAL_H
