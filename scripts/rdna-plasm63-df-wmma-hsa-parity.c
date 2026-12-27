// SPDX-License-Identifier: Apache-2.0
// Direct-ROCr HSA parity + microbenchmark harness for Wave 2A-1 `k_df_q8_wmma_i8` (gfx1151).
// Tests:
//   - B = 1, 4, 6, 8, 16; split_k = 1, 3, 4; padded y_stride & x_stride; amplitude sweep (0.004, 1.0, 32.0)
//   - Full-vocab output.weight shape (N = 248320, K = 2048, B = 6 -> 540 MB Q8_0 weight offset proof)
//   - 0xA5 OOB output tail + stride-padding guard canaries
//   - Planted late-row (row 248319, tok 5) and dropped split-K slice negative checks
//   - Microbenchmark comparing k_df_q8_wmma_i8 vs legacy k_df_gemv_q8_b8 on [12288, 2048] B=8 + output.weight B=6
// Build: gcc -O2 -Wall -Wextra -Werror -I/opt/rocm/include -L/opt/rocm/lib -Wl,-rpath,/opt/rocm/lib
//        rdna-plasm63-df-wmma-hsa-parity.c -lhsa-runtime64 -lm -o rdna-plasm63-df-wmma-hsa-parity

#define _GNU_SOURCE
#include <hsa/hsa.h>
#include <hsa/hsa_ext_amd.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define CHECK_HSA(expr) do { \
    hsa_status_t _s = (expr); \
    if (_s != HSA_STATUS_SUCCESS) { \
        const char *_m = NULL; hsa_status_string(_s, &_m); \
        fprintf(stderr, "HSA ERROR %d (%s) at %s:%d\n", (int)_s, _m ? _m : "?", __FILE__, __LINE__); \
        exit(1); \
    } \
} while (0)

#define GUARD_BYTE 0xA5u

static uint64_t g_rng = 0x2026122777a5c301ULL;
static inline uint64_t rng_u64(void) {
    uint64_t x = g_rng;
    x ^= x << 13; x ^= x >> 7; x ^= x << 17;
    g_rng = x;
    return x;
}
static inline float rng_f(float lo, float hi) {
    return lo + (hi - lo) * ((float)(rng_u64() >> 40) / 16777216.0f);
}

static inline double f16_to_f64(uint16_t h) {
    uint32_t s = ((uint32_t)h & 0x8000u) << 16;
    int e = (h >> 10) & 31;
    int m = h & 1023;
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
    float out; memcpy(&out, &f, 4);
    return (double)out;
}

static inline uint16_t f32_to_f16(float x) {
    if (x > 65504.0f) x = 65504.0f;
    if (x < -65504.0f) x = -65504.0f;
    uint32_t u; memcpy(&u, &x, 4);
    uint16_t s = (uint16_t)((u >> 16) & 0x8000u);
    int e = (int)((u >> 23) & 0xff) - 127 + 15;
    uint32_t m = u & 0x7fffffu;
    if (e <= 0) {
        if (e < -10) return s;
        m |= 0x800000u;
        int sh = 14 - e;
        uint32_t rb = 1u << (sh - 1), rem = m & ((1u << sh) - 1u), q = m >> sh;
        if (rem > rb || (rem == rb && (q & 1u))) q++;
        return (uint16_t)(s | q);
    }
    if (e >= 31) return (uint16_t)(s | 0x7bffu);
    uint32_t rem = m & 0x1fffu, q = m >> 13;
    if (rem > 0x1000u || (rem == 0x1000u && (q & 1u))) {
        q++;
        if (q == 1024) { q = 0; e++; if (e >= 31) return (uint16_t)(s | 0x7bffu); }
    }
    return (uint16_t)(s | ((uint16_t)e << 10) | (uint16_t)q);
}

typedef struct {
    hsa_agent_t gpu, cpu;
    int has_gpu, has_cpu;
    hsa_amd_memory_pool_t gpu_coarse_pool, kernarg_pool;
    int has_gpu_coarse, has_kernarg;
    hsa_queue_t *queue;
    hsa_executable_t exe;
} HsaCtx;

static hsa_status_t find_agents_cb(hsa_agent_t a, void *d) {
    HsaCtx *c = (HsaCtx *)d;
    hsa_device_type_t t; CHECK_HSA(hsa_agent_get_info(a, HSA_AGENT_INFO_DEVICE, &t));
    if (t == HSA_DEVICE_TYPE_GPU && !c->has_gpu) { c->gpu = a; c->has_gpu = 1; }
    else if (t == HSA_DEVICE_TYPE_CPU && !c->has_cpu) { c->cpu = a; c->has_cpu = 1; }
    return HSA_STATUS_SUCCESS;
}

static hsa_status_t find_gpu_pool_cb(hsa_amd_memory_pool_t p, void *d) {
    HsaCtx *c = (HsaCtx *)d;
    hsa_amd_segment_t seg; uint32_t fl = 0;
    CHECK_HSA(hsa_amd_memory_pool_get_info(p, HSA_AMD_MEMORY_POOL_INFO_SEGMENT, &seg));
    if (seg != HSA_AMD_SEGMENT_GLOBAL) return HSA_STATUS_SUCCESS;
    CHECK_HSA(hsa_amd_memory_pool_get_info(p, HSA_AMD_MEMORY_POOL_INFO_GLOBAL_FLAGS, &fl));
    if ((fl & HSA_AMD_MEMORY_POOL_GLOBAL_FLAG_COARSE_GRAINED) && !c->has_gpu_coarse) {
        c->gpu_coarse_pool = p; c->has_gpu_coarse = 1;
    }
    return HSA_STATUS_SUCCESS;
}

static hsa_status_t find_cpu_pool_cb(hsa_amd_memory_pool_t p, void *d) {
    HsaCtx *c = (HsaCtx *)d;
    hsa_amd_segment_t seg; uint32_t fl = 0;
    CHECK_HSA(hsa_amd_memory_pool_get_info(p, HSA_AMD_MEMORY_POOL_INFO_SEGMENT, &seg));
    if (seg != HSA_AMD_SEGMENT_GLOBAL) return HSA_STATUS_SUCCESS;
    CHECK_HSA(hsa_amd_memory_pool_get_info(p, HSA_AMD_MEMORY_POOL_INFO_GLOBAL_FLAGS, &fl));
    if ((fl & HSA_AMD_MEMORY_POOL_GLOBAL_FLAG_KERNARG_INIT) && !c->has_kernarg) {
        c->kernarg_pool = p; c->has_kernarg = 1;
    }
    return HSA_STATUS_SUCCESS;
}

static void hsa_ctx_init(HsaCtx *ctx, const char *hsaco_path) {
    memset(ctx, 0, sizeof(*ctx));
    CHECK_HSA(hsa_init());
    CHECK_HSA(hsa_iterate_agents(find_agents_cb, ctx));
    if (!ctx->has_gpu || !ctx->has_cpu) { fprintf(stderr, "Missing GPU/CPU agent\n"); exit(1); }
    CHECK_HSA(hsa_amd_agent_iterate_memory_pools(ctx->gpu, find_gpu_pool_cb, ctx));
    CHECK_HSA(hsa_amd_agent_iterate_memory_pools(ctx->cpu, find_cpu_pool_cb, ctx));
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

static void *gpu_alloc(HsaCtx *ctx, size_t n) {
    void *p = NULL;
    if (n < 64) n = 64;
    CHECK_HSA(hsa_amd_memory_pool_allocate(ctx->gpu_coarse_pool, n, 0, &p));
    CHECK_HSA(hsa_amd_agents_allow_access(1, &ctx->cpu, NULL, p));
    memset(p, 0, n);
    return p;
}

static void *gpu_alloc_guarded(HsaCtx *ctx, size_t pay, size_t grd) {
    uint8_t *p = (uint8_t *)gpu_alloc(ctx, pay + grd);
    memset(p + pay, GUARD_BYTE, grd);
    return p;
}

static void check_guard(const char *tag, const void *buf, size_t pay, size_t grd) {
    const uint8_t *g = (const uint8_t *)buf + pay;
    for (size_t i = 0; i < grd; i++) {
        if (g[i] != GUARD_BYTE) {
            fprintf(stderr, "FAIL %-44s OOB WRITE at guard+%zu (got 0x%02x expected 0x%02x)\n",
                    tag, i, (unsigned)g[i], (unsigned)GUARD_BYTE);
            exit(1);
        }
    }
}

typedef struct { uint64_t obj; uint32_t lds, priv, karg_sz; } KernInfo;

static KernInfo get_kern(HsaCtx *ctx, const char *name) {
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

static double dispatch_sync(HsaCtx *ctx, KernInfo ki, uint32_t grid_wg, uint16_t wg_sz, const void *kargs, size_t karg_len) {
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

typedef struct { double rms_rel, max_err; size_t bad; } ErrStats;

static ErrStats eval_err(const float *got, const double *ref, size_t n, double rms_lim, double atol, double rtol) {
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

static void require_pass(const char *tag, ErrStats st, size_t n) {
    if (st.bad) {
        fprintf(stderr, "FAIL %-52s n=%-7zu rms_rel=%.3e max_err=%.3e bad=%zu\n", tag, n, st.rms_rel, st.max_err, st.bad);
        exit(1);
    }
    printf("PASS %-52s n=%-7zu rms_rel=%.3e max_err=%.3e\n", tag, n, st.rms_rel, st.max_err);
}

// Pack Q8_0 (34 B/blk: f16 d + 32 x i8)
static void fill_q8_0(uint8_t *dst, size_t n_rows, size_t k, float amp) {
    size_t nb = k / 32;
    for (size_t r = 0; r < n_rows; r++) {
        for (size_t b = 0; b < nb; b++) {
            uint8_t *blk = dst + (r * nb + b) * 34;
            float d = rng_f(0.002f, 0.02f) * amp;
            if ((rng_u64() & 7) == 0) d = -d;
            uint16_t dh = f32_to_f16(d);
            memcpy(blk, &dh, 2);
            int8_t *qs = (int8_t *)(blk + 2);
            for (int i = 0; i < 32; i++) qs[i] = (int8_t)((int)(rng_u64() % 255) - 127);
        }
    }
}

// Pack Q8_1 (40 B/blk: f32 d + f32 s + 32 x i8) with arbitrary x_stride >= (K/32)*40
static void fill_q8_1(uint8_t *dst, size_t n_tok, size_t k, size_t x_stride, float amp) {
    size_t nb = k / 32;
    for (size_t t = 0; t < n_tok; t++) {
        for (size_t b = 0; b < nb; b++) {
            uint8_t *blk = dst + t * x_stride + b * 40;
            float d = rng_f(0.003f, 0.025f) * amp;
            int8_t *qs = (int8_t *)(blk + 8);
            int sum_q = 0;
            for (int i = 0; i < 32; i++) {
                int8_t q = (int8_t)((int)(rng_u64() % 255) - 127);
                qs[i] = q; sum_q += q;
            }
            float s = d * (float)sum_q;
            memcpy(blk, &d, 4);
            memcpy(blk + 4, &s, 4);
        }
    }
}

// Independent double-precision reference for one split slice [b0 .. b0 + bps)
static double ref_q8_0_q8_1_dot(const uint8_t *w_row, const uint8_t *x_row, size_t b0, size_t bps) {
    double acc = 0.0;
    for (size_t b = b0; b < b0 + bps; b++) {
        const uint8_t *wb = w_row + b * 34;
        const uint8_t *xb = x_row + b * 40;
        uint16_t dwh; memcpy(&dwh, wb, 2);
        float dx; memcpy(&dx, xb, 4);
        double dw = f16_to_f64(dwh);
        const int8_t *wq = (const int8_t *)(wb + 2);
        const int8_t *xq = (const int8_t *)(xb + 8);
        int32_t idot = 0;
        for (int i = 0; i < 32; i++) idot += (int32_t)wq[i] * (int32_t)xq[i];
        acc += (double)idot * (dw * (double)dx);
    }
    return acc;
}

static int pick_spread_rows(uint32_t n, uint32_t *out, int max_k) {
    if ((int)n <= max_k) { for (uint32_t i = 0; i < n; i++) out[i] = i; return (int)n; }
    int c = 0;
    for (int i = 0; i < max_k; i++) {
        uint32_t r = (uint32_t)((uint64_t)i * (n - 1) / (uint64_t)(max_k - 1));
        if (c == 0 || out[c - 1] != r) out[c++] = r;
    }
    return c;
}

typedef struct __attribute__((packed)) {
    uint64_t y_f32, w_q8_0, x_q8_1;
    uint32_t n, k, n_tok, y_stride, x_stride, blk32_per_split, split_stride, n_nb;
    uint8_t reserved[24];
} DfQ8WmmaKa;

static void run_case(
    HsaCtx *ctx,
    KernInfo ki,
    const char *label,
    uint32_t n,
    uint32_t k,
    uint32_t n_tok,
    uint32_t split_k,
    uint32_t y_pad_elems,
    uint32_t x_pad_bytes,
    float amp,
    int plant_late_mutant,
    int plant_split_mutant
) {
    uint32_t nb = k / 32;
    uint32_t bps = nb / split_k;
    uint32_t y_stride = (n + y_pad_elems) * 4u;
    uint32_t x_stride = nb * 40u + x_pad_bytes;
    uint32_t split_stride = split_k > 1 ? n_tok * y_stride : 0u;
    size_t y_pay = (size_t)(split_k > 1 ? split_k : 1) * n_tok * y_stride;
    size_t w_sz = (size_t)n * nb * 34u;
    size_t x_sz = (size_t)n_tok * x_stride;
    size_t grd = 4096;

    uint8_t *w_buf = gpu_alloc(ctx, w_sz);
    uint8_t *x_buf = gpu_alloc(ctx, x_sz);
    uint8_t *y_buf = gpu_alloc_guarded(ctx, y_pay, grd);
    // Pre-fill entire y_buf with GUARD_BYTE so any untouched padding gap stays 0xA5!
    memset(y_buf, GUARD_BYTE, y_pay);

    fill_q8_0(w_buf, n, k, amp);
    fill_q8_1(x_buf, n_tok, k, x_stride, amp);

    DfQ8WmmaKa ka;
    memset(&ka, 0, sizeof(ka));
    ka.y_f32 = (uint64_t)y_buf;
    ka.w_q8_0 = (uint64_t)w_buf;
    ka.x_q8_1 = (uint64_t)x_buf;
    ka.n = n;
    ka.k = k;
    ka.n_tok = n_tok;
    ka.y_stride = y_stride;
    ka.x_stride = x_stride;
    ka.blk32_per_split = bps;
    ka.split_stride = split_stride;
    ka.n_nb = n / 64u;

    uint32_t grid_wg = (n / 64u) * split_k;
    dispatch_sync(ctx, ki, grid_wg, 128, &ka, ki.karg_sz);

    // Verify tail guard AND every row's y_stride padding gap stayed 0xA5!
    check_guard(label, y_buf, y_pay, grd);
    if (y_pad_elems > 0) {
        size_t pad_bytes = (size_t)y_pad_elems * 4u;
        for (uint32_t sp = 0; sp < split_k; sp++) {
            for (uint32_t t = 0; t < n_tok; t++) {
                const uint8_t *gap = y_buf + (size_t)sp * split_stride + (size_t)t * y_stride + (size_t)n * 4u;
                for (size_t i = 0; i < pad_bytes; i++) {
                    if (gap[i] != GUARD_BYTE) {
                        fprintf(stderr, "FAIL %s OOB WRITE into y_stride pad sp=%u tok=%u +%zu\n", label, sp, t, i);
                        exit(1);
                    }
                }
            }
        }
    }

    uint32_t rows[16];
    int n_chk = pick_spread_rows(n, rows, 16);
    size_t total_chk = (size_t)n_tok * (size_t)n_chk;
    float *got_sum = malloc(total_chk * sizeof(float));
    double *ref_sum = malloc(total_chk * sizeof(double));
    double *ref_drop = plant_split_mutant ? malloc(total_chk * sizeof(double)) : NULL;

    for (uint32_t t = 0; t < n_tok; t++) {
        const uint8_t *x_row = x_buf + (size_t)t * x_stride;
        for (int ri = 0; ri < n_chk; ri++) {
            uint32_t r = rows[ri];
            const uint8_t *w_row = w_buf + (size_t)r * nb * 34u;
            double gsum = 0.0, rsum = 0.0, rdrop = 0.0;
            for (uint32_t sp = 0; sp < split_k; sp++) {
                const float *ysp = (const float *)(y_buf + (size_t)sp * split_stride + (size_t)t * y_stride);
                double gv = (double)ysp[r];
                double rv = ref_q8_0_q8_1_dot(w_row, x_row, (size_t)sp * bps, bps);
                // Verify each split slice directly too!
                double slice_tol = 1e-4 * (double)amp * (double)amp + 2e-5 * fabs(rv);
                if (!isfinite(gv) || fabs(gv - rv) > slice_tol) {
                    fprintf(stderr, "FAIL %s split=%u tok=%u row=%u got=%.6e ref=%.6e err=%.3e\n",
                            label, sp, t, r, gv, rv, fabs(gv - rv));
                    exit(1);
                }
                gsum += gv;
                rsum += rv;
                if (sp + 1 < split_k) rdrop += rv;
            }
            size_t idx = (size_t)t * (size_t)n_chk + (size_t)ri;
            got_sum[idx] = (float)gsum;
            ref_sum[idx] = rsum;
            if (ref_drop) ref_drop[idx] = rdrop;
        }
    }

    double atol = 1e-4 * (double)amp * (double)amp;
    require_pass(label, eval_err(got_sum, ref_sum, total_chk, 1e-5, atol, 2e-5), total_chk);

    if (plant_late_mutant) {
        size_t last = total_chk - 1;
        got_sum[last] += 0.5f * amp * amp;
        ErrStats sm = eval_err(got_sum, ref_sum, total_chk, 1e-5, atol, 2e-5);
        if (sm.bad == 0) { fprintf(stderr, "FAIL: planted late-row mutant in %s unexpectedly PASSED!\n", label); exit(1); }
        printf("PASS planted_late_row_rejected[%s] row=%u tok=%u bad=%zu (expected reject)\n",
               label, rows[n_chk - 1], n_tok - 1, sm.bad);
        got_sum[last] -= 0.5f * amp * amp;
    }
    if (plant_split_mutant && split_k > 1) {
        ErrStats sd = eval_err(got_sum, ref_drop, total_chk, 1e-5, atol, 2e-5);
        if (sd.bad == 0) { fprintf(stderr, "FAIL: dropped split_k slice mutant in %s unexpectedly PASSED!\n", label); exit(1); }
        printf("PASS dropped_split_k_slice_rejected[%s] bad=%zu/%zu (expected reject)\n", label, sd.bad, total_chk);
    }

    free(got_sum); free(ref_sum); free(ref_drop);
    hsa_amd_memory_pool_free(w_buf);
    hsa_amd_memory_pool_free(x_buf);
    hsa_amd_memory_pool_free(y_buf);
}

static void bench_compare(HsaCtx *ctx, KernInfo k_wmma, KernInfo k_gemv) {
    printf("=== LIVE STRIX HALO MICROBENCHMARK (k_df_q8_wmma_i8 vs legacy k_df_gemv_q8_b8) ===\n");
    const uint32_t n = 12288, k = 2048, b = 8, nb = k / 32;
    uint8_t *w = gpu_alloc(ctx, (size_t)n * nb * 34u);
    uint8_t *x = gpu_alloc(ctx, (size_t)b * nb * 40u);
    float *y = gpu_alloc(ctx, (size_t)b * n * 4u);
    fill_q8_0(w, n, k, 1.0f);
    fill_q8_1(x, b, k, nb * 40u, 1.0f);

    DfQ8WmmaKa ka_w;
    memset(&ka_w, 0, sizeof(ka_w));
    ka_w.y_f32 = (uint64_t)y; ka_w.w_q8_0 = (uint64_t)w; ka_w.x_q8_1 = (uint64_t)x;
    ka_w.n = n; ka_w.k = k; ka_w.n_tok = b;
    ka_w.y_stride = n * 4u; ka_w.x_stride = nb * 40u;
    ka_w.blk32_per_split = nb; ka_w.split_stride = 0; ka_w.n_nb = n / 64u;

    struct __attribute__((packed)) {
        uint64_t y, w, x; uint32_t m, k, ys, xs; uint8_t pad[8];
    } ka_g = { (uint64_t)y, (uint64_t)w, (uint64_t)x, n, k, n * 4u, nb * 40u, {0} };

    const int WARM = 5, ITERS = 20;
    for (int i = 0; i < WARM; i++) dispatch_sync(ctx, k_wmma, n / 64u, 128, &ka_w, k_wmma.karg_sz);
    double sum_w = 0.0;
    for (int i = 0; i < ITERS; i++) sum_w += dispatch_sync(ctx, k_wmma, n / 64u, 128, &ka_w, k_wmma.karg_sz);

    for (int i = 0; i < WARM; i++) dispatch_sync(ctx, k_gemv, n, 32, &ka_g, k_gemv.karg_sz);
    double sum_g = 0.0;
    for (int i = 0; i < ITERS; i++) sum_g += dispatch_sync(ctx, k_gemv, n, 32, &ka_g, k_gemv.karg_sz);

    double bytes = (double)n * nb * 34.0 + (double)b * nb * 40.0 + (double)b * n * 4.0;
    double us_w = sum_w / ITERS, us_g = sum_g / ITERS;
    printf("BENCH [12288x2048 B=8] k_df_q8_wmma_i8:  %7.1f us (%5.1f GB/s)  vs  k_df_gemv_q8_b8: %7.1f us (%5.1f GB/s)  speedup=%.2fx\n",
           us_w, bytes / (us_w * 1e3), us_g, bytes / (us_g * 1e3), us_g / us_w);

    hsa_amd_memory_pool_free(w); hsa_amd_memory_pool_free(x); hsa_amd_memory_pool_free(y);

    // Full-vocab output.weight [248320, 2048] B=6 (DFlash-2 verify / LM head)
    const uint32_t nv = 248320, bv = 6;
    uint8_t *wv = gpu_alloc(ctx, (size_t)nv * nb * 34u);
    uint8_t *xv = gpu_alloc(ctx, (size_t)bv * nb * 40u);
    float *yv = gpu_alloc(ctx, (size_t)bv * nv * 4u);
    ka_w.y_f32 = (uint64_t)yv; ka_w.w_q8_0 = (uint64_t)wv; ka_w.x_q8_1 = (uint64_t)xv;
    ka_w.n = nv; ka_w.n_tok = bv; ka_w.y_stride = nv * 4u; ka_w.n_nb = nv / 64u;
    for (int i = 0; i < 3; i++) dispatch_sync(ctx, k_wmma, nv / 64u, 128, &ka_w, k_wmma.karg_sz);
    double sum_v = 0.0;
    for (int i = 0; i < 10; i++) sum_v += dispatch_sync(ctx, k_wmma, nv / 64u, 128, &ka_w, k_wmma.karg_sz);
    double us_v = sum_v / 10.0;
    double vbytes = (double)nv * nb * 34.0 + (double)bv * nb * 40.0 + (double)bv * nv * 4.0;
    printf("BENCH [248320x2048 B=6] k_df_q8_wmma_i8: %7.1f us (%5.1f GB/s) [full-vocab Q8_0 output.weight]\n",
           us_v, vbytes / (us_v * 1e3));

    hsa_amd_memory_pool_free(wv); hsa_amd_memory_pool_free(xv); hsa_amd_memory_pool_free(yv);
}

int main(int argc, char **argv) {
    setvbuf(stdout, NULL, _IONBF, 0);
    if (argc < 2) { fprintf(stderr, "Usage: %s <wave2a1_gfx1151.hsaco>\n", argv[0]); return 2; }
    HsaCtx ctx;
    hsa_ctx_init(&ctx, argv[1]);
    KernInfo k_wmma = get_kern(&ctx, "k_df_q8_wmma_i8");
    KernInfo k_gemv = get_kern(&ctx, "k_df_gemv_q8_b8");
    printf("=== WAVE 2A-1 GFX1151 DIRECT-ROCr HSA PARITY (k_df_q8_wmma_i8, B=1..16, SPLIT-K, 540MB FULL VOCAB, OOB GUARDS) ===\n");

    run_case(&ctx, k_wmma, "B=1  2048x2048  sk=1 pad amp=1.0",    2048,  2048,  1, 1, 64, 128,  1.0f, 0, 0);
    run_case(&ctx, k_wmma, "B=4  12288x2048 sk=1 amp=0.004",     12288,  2048,  4, 1,  0,   0, 0.004f, 0, 0);
    run_case(&ctx, k_wmma, "B=6  2048x10240 sk=1 amp=1.0",        2048, 10240,  6, 1,  0,   0,  1.0f, 0, 0);
    run_case(&ctx, k_wmma, "B=6  2048x10240 sk=4 pad amp=1.0",    2048, 10240,  6, 4, 32,  64,  1.0f, 0, 1);
    run_case(&ctx, k_wmma, "B=8  6144x2048  sk=1 amp=32.0",       6144,  2048,  8, 1,  0,   0, 32.0f, 0, 0);
    run_case(&ctx, k_wmma, "B=16 2048x6144  sk=1 amp=1.0",        2048,  6144, 16, 1,  0,   0,  1.0f, 0, 0);
    run_case(&ctx, k_wmma, "B=16 2048x6144  sk=3 pad amp=1.0",    2048,  6144, 16, 3, 16,  40,  1.0f, 0, 1);
    // Real full-vocab output.weight (540 MB W_q8_0, proves 64-bit row offset s_mul_hi_u32 + row 248319)
    run_case(&ctx, k_wmma, "B=6  248320x2048 sk=1 full-vocab",  248320,  2048,  6, 1,  0,   0,  1.0f, 1, 0);

    bench_compare(&ctx, k_wmma, k_gemv);
    printf("WAVE 2A-1 GFX1151 k_df_q8_wmma_i8 PASSED!\n");
    hsa_shut_down();
    return 0;
}
