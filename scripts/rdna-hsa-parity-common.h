// SPDX-License-Identifier: Apache-2.0
// Shared direct-ROCr HSA parity helpers (HSA setup, OOB canary guards, RNG, FP16/BF16/Q8_1 helpers,
// spread-row selection, and RMS/abs-sum error evaluators) for Quicksilver RDNA kernel parity runners.
#ifndef RDNA_HSA_PARITY_COMMON_H
#define RDNA_HSA_PARITY_COMMON_H

#define _GNU_SOURCE
#include <hsa/hsa.h>
#include <hsa/hsa_ext_amd.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define CHECK_HSA(call)                                                                                \
    do {                                                                                               \
        hsa_status_t _s = (call);                                                                      \
        if (_s != HSA_STATUS_SUCCESS) {                                                                \
            const char *msg = NULL;                                                                    \
            hsa_status_string(_s, &msg);                                                               \
            fprintf(stderr, "HSA ERR %d (%s) at %s:%d\n", (int)_s, msg ? msg : "?", __FILE__, __LINE__); \
            exit(1);                                                                                   \
        }                                                                                              \
    } while (0)

static const uint8_t PARITY_GUARD_BYTE = 0xA5;

static uint64_t qs_rng_state = 1;
static inline void rng_seed(uint64_t s) { qs_rng_state = s ? s : 1; }
static inline uint32_t rng_u32(void) {
    uint64_t x = qs_rng_state;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    qs_rng_state = x;
    return (uint32_t)((x * 2685821657736338717ULL) >> 32);
}
static inline float rng_f(float a, float b) { return a + (b - a) * ((rng_u32() >> 8) * (1.0f / 16777216.0f)); }
static inline double sig_d(double x) { return 1.0 / (1.0 + exp(-x)); }

static inline int pick_spread_rows(int C, int *rows, int max_n) {
    if (C <= max_n) {
        for (int i = 0; i < C; i++) rows[i] = i;
        return C;
    }
    for (int i = 0; i < max_n; i++) {
        rows[i] = (i == max_n - 1) ? (C - 1) : (int)((int64_t)i * (C - 1) / (max_n - 1));
    }
    return max_n;
}

static inline double f16_to_f64(uint16_t h) {
    uint32_t s = (uint32_t)(h >> 15) << 31;
    uint32_t e = (h >> 10) & 31;
    uint32_t m = h & 1023;
    uint32_t f;
    if (e == 0) {
        if (m == 0) f = s;
        else {
            e = 1;
            while ((m & 1024) == 0) { m <<= 1; e--; }
            m &= 1023;
            f = s | ((e + 127 - 15) << 23) | (m << 13);
        }
    } else if (e == 31) {
        f = s | 0x7f800000u | (m << 13);
    } else {
        f = s | ((e + 127 - 15) << 23) | (m << 13);
    }
    float out;
    memcpy(&out, &f, 4);
    return (double)out;
}

static inline uint16_t f32_to_f16(float x) {
    if (x > 65504.0f) x = 65504.0f;
    if (x < -65504.0f) x = -65504.0f;
    uint32_t u;
    memcpy(&u, &x, 4);
    uint16_t s = (uint16_t)((u >> 16) & 0x8000u);
    int e = (int)((u >> 23) & 0xff) - 127 + 15;
    uint32_t m = u & 0x7fffffu;
    if (e <= 0) {
        if (e < -10) return s;
        m |= 0x800000u;
        int sh = 14 - e;
        uint32_t round_bit = 1u << (sh - 1);
        uint32_t rem = m & ((1u << sh) - 1u);
        uint32_t q = m >> sh;
        if (rem > round_bit || (rem == round_bit && (q & 1u))) q++;
        return (uint16_t)(s | q);
    }
    if (e >= 31) return (uint16_t)(s | 0x7bffu);
    uint32_t rem = m & 0x1fffu;
    uint32_t q = m >> 13;
    if (rem > 0x1000u || (rem == 0x1000u && (q & 1u))) {
        q++;
        if (q == 1024) { q = 0; e++; if (e >= 31) return (uint16_t)(s | 0x7bffu); }
    }
    return (uint16_t)(s | ((uint32_t)e << 10) | q);
}

static inline double bf16_to_f64(uint16_t b) {
    uint32_t u = (uint32_t)b << 16;
    float f;
    memcpy(&f, &u, 4);
    return (double)f;
}

static inline void quant_q8_1(const float *x, uint8_t *out, int n) {
    for (int b = 0; b < n; b += 32) {
        float amax = 0.0f;
        for (int i = 0; i < 32; i++) { float a = fabsf(x[b + i]); if (a > amax) amax = a; }
        float d = amax * (1.0f / 127.0f);
        float inv = amax > 0.0f ? (127.0f / amax) : 0.0f;
        uint8_t *dst = out + (size_t)(b / 32) * 40;
        int sum = 0;
        for (int i = 0; i < 32; i++) {
            int q = (int)lrintf(x[b + i] * inv);
            if (q > 127) q = 127;
            if (q < -127) q = -127;
            ((int8_t *)(dst + 8))[i] = (int8_t)q;
            sum += q;
        }
        float s = d * (float)sum;
        memcpy(dst, &d, 4);
        memcpy(dst + 4, &s, 4);
    }
}

static inline void deq_q8_1(const uint8_t *in, double *out, int n) {
    for (int b = 0; b < n; b += 32) {
        const uint8_t *src = in + (size_t)(b / 32) * 40;
        float d; memcpy(&d, src, 4);
        for (int i = 0; i < 32; i++) out[b + i] = (double)d * (double)((const int8_t *)(src + 8))[i];
    }
}

typedef struct {
    hsa_agent_t gpu, cpu;
    hsa_amd_memory_pool_t kernarg_pool, gpu_coarse_pool;
    hsa_queue_t *queue;
    hsa_executable_t exe;
} HsaCtx;

static hsa_status_t qs_find_agents_cb(hsa_agent_t a, void *d) {
    HsaCtx *ctx = (HsaCtx *)d;
    hsa_device_type_t t;
    if (hsa_agent_get_info(a, HSA_AGENT_INFO_DEVICE, &t) == HSA_STATUS_SUCCESS) {
        if (t == HSA_DEVICE_TYPE_GPU && !ctx->gpu.handle) ctx->gpu = a;
        if (t == HSA_DEVICE_TYPE_CPU && !ctx->cpu.handle) ctx->cpu = a;
    }
    return HSA_STATUS_SUCCESS;
}

static hsa_status_t qs_find_karg_cb(hsa_amd_memory_pool_t pool, void *d) {
    HsaCtx *ctx = (HsaCtx *)d;
    hsa_amd_segment_t seg; uint32_t flags = 0;
    if (hsa_amd_memory_pool_get_info(pool, HSA_AMD_MEMORY_POOL_INFO_SEGMENT, &seg) != HSA_STATUS_SUCCESS || seg != HSA_AMD_SEGMENT_GLOBAL) return HSA_STATUS_SUCCESS;
    if (hsa_amd_memory_pool_get_info(pool, HSA_AMD_MEMORY_POOL_INFO_GLOBAL_FLAGS, &flags) != HSA_STATUS_SUCCESS) return HSA_STATUS_SUCCESS;
    if ((flags & HSA_AMD_MEMORY_POOL_GLOBAL_FLAG_KERNARG_INIT) && !ctx->kernarg_pool.handle) ctx->kernarg_pool = pool;
    return HSA_STATUS_SUCCESS;
}

static hsa_status_t qs_find_gpu_pool_cb(hsa_amd_memory_pool_t pool, void *d) {
    HsaCtx *ctx = (HsaCtx *)d;
    hsa_amd_segment_t seg; uint32_t flags = 0;
    if (hsa_amd_memory_pool_get_info(pool, HSA_AMD_MEMORY_POOL_INFO_SEGMENT, &seg) != HSA_STATUS_SUCCESS || seg != HSA_AMD_SEGMENT_GLOBAL) return HSA_STATUS_SUCCESS;
    if (hsa_amd_memory_pool_get_info(pool, HSA_AMD_MEMORY_POOL_INFO_GLOBAL_FLAGS, &flags) != HSA_STATUS_SUCCESS) return HSA_STATUS_SUCCESS;
    if ((flags & HSA_AMD_MEMORY_POOL_GLOBAL_FLAG_COARSE_GRAINED) && !ctx->gpu_coarse_pool.handle) ctx->gpu_coarse_pool = pool;
    return HSA_STATUS_SUCCESS;
}

static inline void hsa_ctx_init(HsaCtx *ctx, const char *hsaco_path) {
    memset(ctx, 0, sizeof(*ctx));
    CHECK_HSA(hsa_init());
    hsa_iterate_agents(qs_find_agents_cb, ctx);
    if (!ctx->gpu.handle) { fprintf(stderr, "No AMD GPU agent found\n"); exit(3); }
    hsa_amd_agent_iterate_memory_pools(ctx->cpu, qs_find_karg_cb, ctx);
    hsa_amd_agent_iterate_memory_pools(ctx->gpu, qs_find_gpu_pool_cb, ctx);
    uint32_t qsz = 0;
    CHECK_HSA(hsa_agent_get_info(ctx->gpu, HSA_AGENT_INFO_QUEUE_MAX_SIZE, &qsz));
    if (qsz > 1024) qsz = 1024;
    CHECK_HSA(hsa_queue_create(ctx->gpu, qsz, HSA_QUEUE_TYPE_SINGLE, NULL, NULL, 0, 0, &ctx->queue));
    FILE *f = fopen(hsaco_path, "rb");
    if (!f) { perror(hsaco_path); exit(1); }
    fseek(f, 0, SEEK_END); size_t sz = (size_t)ftell(f); fseek(f, 0, SEEK_SET);
    void *buf = malloc(sz);
    if (fread(buf, 1, sz, f) != sz) { fprintf(stderr, "HSACO read failed\n"); exit(1); }
    fclose(f);
    hsa_code_object_reader_t rdr;
    CHECK_HSA(hsa_code_object_reader_create_from_memory(buf, sz, &rdr));
    CHECK_HSA(hsa_executable_create_alt(HSA_PROFILE_FULL, HSA_DEFAULT_FLOAT_ROUNDING_MODE_DEFAULT, NULL, &ctx->exe));
    CHECK_HSA(hsa_executable_load_agent_code_object(ctx->exe, ctx->gpu, rdr, NULL, NULL));
    CHECK_HSA(hsa_executable_freeze(ctx->exe, NULL));
    hsa_code_object_reader_destroy(rdr);
    free(buf);
}

static inline void *gpu_alloc(HsaCtx *ctx, size_t n) {
    void *p = NULL;
    if (n < 64) n = 64;
    CHECK_HSA(hsa_amd_memory_pool_allocate(ctx->gpu_coarse_pool, n, 0, &p));
    CHECK_HSA(hsa_amd_agents_allow_access(1, &ctx->cpu, NULL, p));
    memset(p, 0, n);
    return p;
}

static inline void *gpu_alloc_guarded(HsaCtx *ctx, size_t pay, size_t grd) {
    uint8_t *p = (uint8_t *)gpu_alloc(ctx, pay + grd);
    memset(p + pay, PARITY_GUARD_BYTE, grd);
    return p;
}

static inline void check_guard(const char *tag, const void *buf, size_t pay, size_t grd) {
    const uint8_t *g = (const uint8_t *)buf + pay;
    for (size_t i = 0; i < grd; i++) {
        if (g[i] != PARITY_GUARD_BYTE) {
            fprintf(stderr, "FAIL %-44s OOB WRITE at guard+%zu (got 0x%02x expected 0x%02x)\n",
                    tag, i, (unsigned)g[i], (unsigned)PARITY_GUARD_BYTE);
            exit(1);
        }
    }
}

typedef struct { uint64_t obj; uint32_t lds, priv, karg_sz; } KernInfo;

static inline KernInfo get_kern(HsaCtx *ctx, const char *name) {
    char kd[256]; snprintf(kd, sizeof(kd), "%s.kd", name);
    hsa_executable_symbol_t sym;
    CHECK_HSA(hsa_executable_get_symbol_by_name(ctx->exe, kd, &ctx->gpu, &sym));
    KernInfo ki = { 0 };
    CHECK_HSA(hsa_executable_symbol_get_info(sym, HSA_EXECUTABLE_SYMBOL_INFO_KERNEL_OBJECT, &ki.obj));
    CHECK_HSA(hsa_executable_symbol_get_info(sym, HSA_EXECUTABLE_SYMBOL_INFO_KERNEL_GROUP_SEGMENT_SIZE, &ki.lds));
    CHECK_HSA(hsa_executable_symbol_get_info(sym, HSA_EXECUTABLE_SYMBOL_INFO_KERNEL_PRIVATE_SEGMENT_SIZE, &ki.priv));
    CHECK_HSA(hsa_executable_symbol_get_info(sym, HSA_EXECUTABLE_SYMBOL_INFO_KERNEL_KERNARG_SEGMENT_SIZE, &ki.karg_sz));
    if (ki.priv != 0) { fprintf(stderr, "FAIL: %s has nonzero private spill %u\n", name, ki.priv); exit(1); }
    return ki;
}

static inline double dispatch_sync(HsaCtx *ctx, KernInfo ki, uint32_t grid_wg, uint16_t wg_sz, const void *kargs, size_t karg_len) {
    void *ka = NULL;
    CHECK_HSA(hsa_amd_memory_pool_allocate(ctx->kernarg_pool, karg_len < 64 ? 64 : karg_len, 0, &ka));
    CHECK_HSA(hsa_amd_agents_allow_access(1, &ctx->gpu, NULL, ka));
    memcpy(ka, kargs, karg_len);
    hsa_signal_t sig; CHECK_HSA(hsa_signal_create(1, 0, NULL, &sig));
    struct timespec t0, t1; clock_gettime(CLOCK_MONOTONIC, &t0);
    uint64_t idx = hsa_queue_add_write_index_relaxed(ctx->queue, 1);
    hsa_kernel_dispatch_packet_t *pkt = (hsa_kernel_dispatch_packet_t *)ctx->queue->base_address + (idx % ctx->queue->size);
    memset((char *)pkt + 4, 0, sizeof(*pkt) - 4);
    pkt->setup = 1; pkt->workgroup_size_x = wg_sz; pkt->workgroup_size_y = 1; pkt->workgroup_size_z = 1;
    pkt->grid_size_x = grid_wg * wg_sz; pkt->grid_size_y = 1; pkt->grid_size_z = 1;
    pkt->private_segment_size = ki.priv; pkt->group_segment_size = ki.lds;
    pkt->kernel_object = ki.obj; pkt->kernarg_address = ka; pkt->completion_signal = sig;
    uint16_t hdr = (HSA_PACKET_TYPE_KERNEL_DISPATCH << HSA_PACKET_HEADER_TYPE)
                 | (1 << HSA_PACKET_HEADER_BARRIER)
                 | (HSA_FENCE_SCOPE_SYSTEM << HSA_PACKET_HEADER_SCACQUIRE_FENCE_SCOPE)
                 | (HSA_FENCE_SCOPE_SYSTEM << HSA_PACKET_HEADER_SCRELEASE_FENCE_SCOPE);
    __atomic_store_n((uint16_t *)pkt, hdr, __ATOMIC_RELEASE);
    hsa_signal_store_screlease(ctx->queue->doorbell_signal, idx);
    while (hsa_signal_wait_scacquire(sig, HSA_SIGNAL_CONDITION_EQ, 0, UINT64_MAX, HSA_WAIT_STATE_ACTIVE) != 0) {}
    clock_gettime(CLOCK_MONOTONIC, &t1);
    hsa_signal_destroy(sig); hsa_amd_memory_pool_free(ka);
    return (t1.tv_sec - t0.tv_sec) * 1e6 + (t1.tv_nsec - t0.tv_nsec) * 1e-3;
}

static inline double bench_us(HsaCtx *ctx, KernInfo ki, uint32_t grid_wgs, uint32_t wg_x, const void *ka_src, size_t ka_sz, int iters) {
    for (int w = 0; w < 5; w++) (void)dispatch_sync(ctx, ki, grid_wgs, wg_x, ka_src, ka_sz);
    double sum = 0.0;
    for (int i = 0; i < iters; i++) sum += dispatch_sync(ctx, ki, grid_wgs, wg_x, ka_src, ka_sz);
    return sum / (double)iters;
}

// Submit two back-to-back AQL kernel dispatches separated by an AQL barrier in a SINGLE
// queue submission (one doorbell write, one completion signal wait) for fair 1-vs-2 kernel timing.
static inline double dispatch_pair_sync(
    HsaCtx *ctx,
    KernInfo k1, uint32_t grid1, uint16_t wg1, const void *ka1_src, size_t ka1_len,
    KernInfo k2, uint32_t grid2, uint16_t wg2, const void *ka2_src, size_t ka2_len
) {
    void *ka1 = NULL, *ka2 = NULL;
    CHECK_HSA(hsa_amd_memory_pool_allocate(ctx->kernarg_pool, ka1_len < 64 ? 64 : ka1_len, 0, &ka1));
    CHECK_HSA(hsa_amd_memory_pool_allocate(ctx->kernarg_pool, ka2_len < 64 ? 64 : ka2_len, 0, &ka2));
    CHECK_HSA(hsa_amd_agents_allow_access(1, &ctx->gpu, NULL, ka1));
    CHECK_HSA(hsa_amd_agents_allow_access(1, &ctx->gpu, NULL, ka2));
    memcpy(ka1, ka1_src, ka1_len);
    memcpy(ka2, ka2_src, ka2_len);
    hsa_signal_t sig;
    CHECK_HSA(hsa_signal_create(1, 0, NULL, &sig));
    struct timespec t0, t1;
    clock_gettime(CLOCK_MONOTONIC, &t0);
    uint64_t idx = hsa_queue_add_write_index_relaxed(ctx->queue, 2);
    hsa_kernel_dispatch_packet_t *p1 = (hsa_kernel_dispatch_packet_t *)ctx->queue->base_address + (idx % ctx->queue->size);
    hsa_kernel_dispatch_packet_t *p2 = (hsa_kernel_dispatch_packet_t *)ctx->queue->base_address + ((idx + 1) % ctx->queue->size);
    memset((char *)p1 + 4, 0, sizeof(*p1) - 4);
    p1->setup = 1; p1->workgroup_size_x = wg1; p1->workgroup_size_y = 1; p1->workgroup_size_z = 1;
    p1->grid_size_x = grid1 * wg1; p1->grid_size_y = 1; p1->grid_size_z = 1;
    p1->private_segment_size = k1.priv; p1->group_segment_size = k1.lds;
    p1->kernel_object = k1.obj; p1->kernarg_address = ka1; p1->completion_signal.handle = 0;

    memset((char *)p2 + 4, 0, sizeof(*p2) - 4);
    p2->setup = 1; p2->workgroup_size_x = wg2; p2->workgroup_size_y = 1; p2->workgroup_size_z = 1;
    p2->grid_size_x = grid2 * wg2; p2->grid_size_y = 1; p2->grid_size_z = 1;
    p2->private_segment_size = k2.priv; p2->group_segment_size = k2.lds;
    p2->kernel_object = k2.obj; p2->kernarg_address = ka2; p2->completion_signal = sig;

    uint16_t hdr = (HSA_PACKET_TYPE_KERNEL_DISPATCH << HSA_PACKET_HEADER_TYPE)
                 | (1 << HSA_PACKET_HEADER_BARRIER)
                 | (HSA_FENCE_SCOPE_SYSTEM << HSA_PACKET_HEADER_SCACQUIRE_FENCE_SCOPE)
                 | (HSA_FENCE_SCOPE_SYSTEM << HSA_PACKET_HEADER_SCRELEASE_FENCE_SCOPE);
    __atomic_store_n((uint16_t *)p2, hdr, __ATOMIC_RELEASE);
    __atomic_store_n((uint16_t *)p1, hdr, __ATOMIC_RELEASE);
    hsa_signal_store_screlease(ctx->queue->doorbell_signal, idx + 1);
    while (hsa_signal_wait_scacquire(sig, HSA_SIGNAL_CONDITION_EQ, 0, UINT64_MAX, HSA_WAIT_STATE_ACTIVE) != 0) {}
    clock_gettime(CLOCK_MONOTONIC, &t1);
    hsa_signal_destroy(sig);
    hsa_amd_memory_pool_free(ka1);
    hsa_amd_memory_pool_free(ka2);
    return (t1.tv_sec - t0.tv_sec) * 1e6 + (t1.tv_nsec - t0.tv_nsec) * 1e-3;
}

static inline double bench_pair_us(
    HsaCtx *ctx,
    KernInfo k1, uint32_t grid1, uint16_t wg1, const void *ka1_src, size_t ka1_len,
    KernInfo k2, uint32_t grid2, uint16_t wg2, const void *ka2_src, size_t ka2_len,
    int iters
) {
    for (int w = 0; w < 5; w++) (void)dispatch_pair_sync(ctx, k1, grid1, wg1, ka1_src, ka1_len, k2, grid2, wg2, ka2_src, ka2_len);
    double sum = 0.0;
    for (int i = 0; i < iters; i++) sum += dispatch_pair_sync(ctx, k1, grid1, wg1, ka1_src, ka1_len, k2, grid2, wg2, ka2_src, ka2_len);
    return sum / (double)iters;
}

typedef struct { double rms_rel, max_err; size_t bad; } ErrStats;

static inline ErrStats eval_err(const float *got, const double *ref, size_t n, double rms_lim, double atol, double rtol) {
    ErrStats st = { 0 };
    double se2 = 0.0, sr2 = 0.0;
    for (size_t i = 0; i < n; i++) {
        if (!isfinite(got[i])) { st.bad++; continue; }
        double e = fabs((double)got[i] - ref[i]);
        se2 += e * e; sr2 += ref[i] * ref[i];
        if (e > st.max_err) st.max_err = e;
        if (e > atol + rtol * fabs(ref[i])) st.bad++;
    }
    st.rms_rel = sr2 > 0.0 ? sqrt(se2 / sr2) : sqrt(se2);
    if (st.rms_rel > rms_lim) st.bad++;
    return st;
}

static inline void require_pass(const char *tag, ErrStats st, size_t n) {
    if (st.bad) {
        fprintf(stderr, "FAIL %-48s n=%-7zu rms_rel=%.3e max_err=%.3e bad=%zu\n", tag, n, st.rms_rel, st.max_err, st.bad);
        exit(1);
    }
    printf("PASS %-48s n=%-7zu rms_rel=%.3e max_err=%.3e\n", tag, n, st.rms_rel, st.max_err);
}

#endif
