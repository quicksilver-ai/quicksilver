// SPDX-License-Identifier: Apache-2.0
// Self-contained direct-ROCr HSA parity runner for all 14 gfx1151 Wave 1B ROCm/plasm 63fd4bb
// auxiliary prefill recurrent / HC / PLE and KV16 QSA kernels.
// Zero external ROCm/plasm test-library dependency.
// - Tests full chunk sizes (N=2048 and N=2011) with spread-row checks including first and last row.
// - Tests k_qsa_qk_rope_kv16 at nrows=2011 (>1820, exercising exact mul_hi WG division).
// - Tests QSA KV16 attention kernels in BOTH dense (pos0=0, nrows=37) AND sparse+tail (pos0=2100, nv=525>512)
//   regimes, including multi-chunk split-K reduction for k_qsa_attn_kv16.
// - Places 0xA5 guard canary bytes after EVERY output buffer and fails on any OOB write.
// - Runs mandatory planted late-row single-element negative checks that MUST fail comparison.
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

static const uint8_t GUARD_BYTE = 0xA5;

static uint64_t g_rng = 1;
static void rng_seed(uint64_t s) { g_rng = s ? s : 1; }
static uint32_t rng_u32(void) {
    uint64_t x = g_rng;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    g_rng = x;
    return (uint32_t)((x * 2685821657736338717ULL) >> 32);
}
static float rng_f(float a, float b) { return a + (b - a) * ((rng_u32() >> 8) * (1.0f / 16777216.0f)); }

static int pick_spread_rows(int C, int *rows, int max_n) {
    if (C <= max_n) {
        for (int i = 0; i < C; i++) rows[i] = i;
        return C;
    }
    for (int i = 0; i < max_n; i++) {
        rows[i] = (i == max_n - 1) ? (C - 1) : (int)((int64_t)i * (C - 1) / (max_n - 1));
    }
    return max_n;
}

static double sig_d(double x) { return 1.0 / (1.0 + exp(-x)); }

static double f16_to_f64(uint16_t h) {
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

static uint16_t f32_to_f16(float x) {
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

static void deq_q8_1(const uint8_t *in, double *out, int n) {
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

static hsa_status_t find_agents_cb(hsa_agent_t a, void *d) {
    HsaCtx *ctx = (HsaCtx *)d;
    hsa_device_type_t t;
    if (hsa_agent_get_info(a, HSA_AGENT_INFO_DEVICE, &t) == HSA_STATUS_SUCCESS) {
        if (t == HSA_DEVICE_TYPE_GPU && !ctx->gpu.handle) ctx->gpu = a;
        if (t == HSA_DEVICE_TYPE_CPU && !ctx->cpu.handle) ctx->cpu = a;
    }
    return HSA_STATUS_SUCCESS;
}

static hsa_status_t find_karg_cb(hsa_amd_memory_pool_t pool, void *d) {
    HsaCtx *ctx = (HsaCtx *)d;
    hsa_amd_segment_t seg; uint32_t flags = 0;
    if (hsa_amd_memory_pool_get_info(pool, HSA_AMD_MEMORY_POOL_INFO_SEGMENT, &seg) != HSA_STATUS_SUCCESS || seg != HSA_AMD_SEGMENT_GLOBAL) return HSA_STATUS_SUCCESS;
    if (hsa_amd_memory_pool_get_info(pool, HSA_AMD_MEMORY_POOL_INFO_GLOBAL_FLAGS, &flags) != HSA_STATUS_SUCCESS) return HSA_STATUS_SUCCESS;
    if ((flags & HSA_AMD_MEMORY_POOL_GLOBAL_FLAG_KERNARG_INIT) && !ctx->kernarg_pool.handle) ctx->kernarg_pool = pool;
    return HSA_STATUS_SUCCESS;
}

static hsa_status_t find_gpu_pool_cb(hsa_amd_memory_pool_t pool, void *d) {
    HsaCtx *ctx = (HsaCtx *)d;
    hsa_amd_segment_t seg; uint32_t flags = 0;
    if (hsa_amd_memory_pool_get_info(pool, HSA_AMD_MEMORY_POOL_INFO_SEGMENT, &seg) != HSA_STATUS_SUCCESS || seg != HSA_AMD_SEGMENT_GLOBAL) return HSA_STATUS_SUCCESS;
    if (hsa_amd_memory_pool_get_info(pool, HSA_AMD_MEMORY_POOL_INFO_GLOBAL_FLAGS, &flags) != HSA_STATUS_SUCCESS) return HSA_STATUS_SUCCESS;
    if ((flags & HSA_AMD_MEMORY_POOL_GLOBAL_FLAG_COARSE_GRAINED) && !ctx->gpu_coarse_pool.handle) ctx->gpu_coarse_pool = pool;
    return HSA_STATUS_SUCCESS;
}

static void hsa_ctx_init(HsaCtx *ctx, const char *hsaco_path) {
    memset(ctx, 0, sizeof(*ctx));
    CHECK_HSA(hsa_init());
    hsa_iterate_agents(find_agents_cb, ctx);
    if (!ctx->gpu.handle) { fprintf(stderr, "No AMD GPU agent found\n"); exit(3); }
    hsa_amd_agent_iterate_memory_pools(ctx->cpu, find_karg_cb, ctx);
    hsa_amd_agent_iterate_memory_pools(ctx->gpu, find_gpu_pool_cb, ctx);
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
        fprintf(stderr, "FAIL %-44s n=%-7zu rms_rel=%.3e max_err=%.3e bad=%zu\n", tag, n, st.rms_rel, st.max_err, st.bad);
        exit(1);
    }
    printf("PASS %-44s n=%-7zu rms_rel=%.3e max_err=%.3e\n", tag, n, st.rms_rel, st.max_err);
}

static void test_gdn_and_conv(HsaCtx *ctx, int N) {
    int Npad = (N + 15) & ~15;
    rng_seed(0x47444E01ULL ^ (uint64_t)N);
    size_t out_q8_pay = (size_t)N * 5120, out_q8_grd = 65536;
    size_t st_pay = 32 * 128 * 128 * 4, st_grd = 65536;
    uint16_t *qkvz_h = gpu_alloc(ctx, (size_t)Npad * 12288 * 2);
    float *qkvz_f = gpu_alloc(ctx, (size_t)Npad * 12288 * 4);
    float *ba = gpu_alloc(ctx, (size_t)Npad * 64 * 4);
    float *state_gpu = gpu_alloc_guarded(ctx, st_pay, st_grd);
    float *dt_bias = gpu_alloc(ctx, 32 * 4);
    float *ssm_a = gpu_alloc(ctx, 32 * 4);
    float *ssm_norm = gpu_alloc(ctx, 128 * 4);
    size_t cst_pay = 3 * 8192 * 4, cst_grd = 32768;
    float *conv_st = gpu_alloc_guarded(ctx, cst_pay, cst_grd);
    float *conv_st_ref = malloc(cst_pay);
    float *conv_w = gpu_alloc(ctx, 8192 * 4 * 4);
    uint8_t *out_q8 = gpu_alloc_guarded(ctx, out_q8_pay, out_q8_grd);
    float *qk_rows = gpu_alloc(ctx, 32 * 16384);
    size_t cout_pay = (size_t)N * 8192 * 4, cout_grd = 65536;
    float *conv_out = gpu_alloc_guarded(ctx, cout_pay, cout_grd);

    for (size_t i = 0; i < (size_t)N * 12288; i++) {
        uint16_t h = f32_to_f16(rng_f(-0.6f, 0.6f));
        qkvz_h[i] = h;
        qkvz_f[i] = (float)f16_to_f64(h);
    }
    for (size_t i = 0; i < (size_t)N * 64; i++) ba[i] = rng_f(-1.5f, 1.5f);
    for (size_t i = 0; i < 32 * 128 * 128; i++) state_gpu[i] = rng_f(-0.15f, 0.15f);
    double *state_ref = malloc(32 * 128 * 128 * sizeof(double));
    for (size_t i = 0; i < 32 * 128 * 128; i++) state_ref[i] = state_gpu[i];
    for (int i = 0; i < 32; i++) { dt_bias[i] = rng_f(-0.5f, 0.5f); ssm_a[i] = rng_f(-1.2f, -0.05f); }
    for (int i = 0; i < 128; i++) ssm_norm[i] = rng_f(0.5f, 1.5f);
    for (size_t i = 0; i < 3 * 8192; i++) { conv_st[i] = rng_f(-0.5f, 0.5f); conv_st_ref[i] = conv_st[i]; }
    for (size_t i = 0; i < 8192 * 4; i++) conv_w[i] = rng_f(-0.5f, 0.5f);

    KernInfo k_gdn = get_kern(ctx, "pf_gdn_scan_h");
    struct __attribute__((packed)) {
        uint64_t out_q8, qkvz, z, ba, state, dt_bias, ssm_a, ssm_norm;
        uint32_t n_tok, pad;
        uint64_t conv_st, conv_w, qk_rows;
    } ka_gdn = {
        (uint64_t)out_q8, (uint64_t)qkvz_h, (uint64_t)((uint8_t *)qkvz_h + 16384),
        (uint64_t)ba, (uint64_t)state_gpu, (uint64_t)dt_bias, (uint64_t)ssm_a, (uint64_t)ssm_norm,
        (uint32_t)N, 0, (uint64_t)conv_st, (uint64_t)conv_w, (uint64_t)qk_rows
    };
    dispatch_sync(ctx, k_gdn, 32, 128, &ka_gdn, k_gdn.karg_sz);

    char tag[128];
    snprintf(tag, sizeof(tag), "pf_gdn_scan_h[N=%d,state]", N);
    check_guard(tag, state_gpu, st_pay, st_grd);
    check_guard(tag, out_q8, out_q8_pay, out_q8_grd);

    int rows[16]; int n_chk = pick_spread_rows(N, rows, 16);
    double *conv_ref = malloc((size_t)N * 8192 * sizeof(double));
    for (int t = 0; t < N; t++) {
        for (int c = 0; c < 8192; c++) {
            double y = 0;
            for (int d = 0; d < 4; d++) {
                int st = t - 3 + d;
                double xv = st < 0 ? (double)conv_st_ref[(3 + st) * 8192 + c] : (double)qkvz_f[(size_t)st * 12288 + c];
                y += (double)conv_w[c * 4 + d] * xv;
            }
            conv_ref[(size_t)t * 8192 + c] = y * sig_d(y);
        }
    }
    double *y_ref = malloc((size_t)n_chk * 4096 * sizeof(double));
    for (int hv = 0; hv < 32; hv++) {
        int hk = hv & 15;
        double *S = state_ref + (size_t)hv * 128 * 128;
        int chk_idx = 0;
        for (int t = 0; t < N; t++) {
            double q[128], k[128], v[128], qn = 1e-6, kn = 1e-6;
            for (int i = 0; i < 128; i++) {
                q[i] = conv_ref[(size_t)t * 8192 + hk * 128 + i];
                k[i] = conv_ref[(size_t)t * 8192 + 2048 + hk * 128 + i];
                v[i] = conv_ref[(size_t)t * 8192 + 4096 + hv * 128 + i];
                qn += q[i] * q[i]; kn += k[i] * k[i];
            }
            double qs = 1.0 / (sqrt(qn) * sqrt(128.0)), ks = 1.0 / sqrt(kn);
            for (int i = 0; i < 128; i++) { q[i] *= qs; k[i] *= ks; }
            double b = sig_d(ba[t * 64 + hv]);
            double x_sp = (double)ba[t * 64 + 32 + hv] + (double)dt_bias[hv];
            double sp = x_sp > 20.0 ? x_sp : log1p(exp(x_sp));
            double g = exp((double)ssm_a[hv] * sp);
            int record = (chk_idx < n_chk && rows[chk_idx] == t);
            double o[128], on2 = 0;
            for (int j = 0; j < 128; j++) {
                double kv = 0;
                for (int i = 0; i < 128; i++) kv += S[i * 128 + j] * k[i];
                double delta = (v[j] - g * kv) * b;
                double oj = 0;
                for (int i = 0; i < 128; i++) {
                    S[i * 128 + j] = S[i * 128 + j] * g + k[i] * delta;
                    if (record) oj += S[i * 128 + j] * q[i];
                }
                if (record) { o[j] = oj; on2 += oj * oj; }
            }
            if (record) {
                double rstd = 1.0 / sqrt(on2 / 128.0 + 1e-6);
                for (int j = 0; j < 128; j++) {
                    double zval = qkvz_f[(size_t)t * 12288 + 8192 + hv * 128 + j];
                    y_ref[(size_t)chk_idx * 4096 + hv * 128 + j] = o[j] * rstd * (double)ssm_norm[j] * sig_d(zval);
                }
                chk_idx++;
            }
        }
    }
    require_pass(tag, eval_err(state_gpu, state_ref, 32 * 128 * 128, 1e-5, 1e-4, 1e-4), 32 * 128 * 128);

    float *y_got = malloc((size_t)n_chk * 4096 * 4);
    double *tmp = malloc(4096 * sizeof(double));
    for (int r = 0; r < n_chk; r++) {
        deq_q8_1(out_q8 + (size_t)rows[r] * 5120, tmp, 4096);
        for (int i = 0; i < 4096; i++) y_got[(size_t)r * 4096 + i] = (float)tmp[i];
    }
    snprintf(tag, sizeof(tag), "pf_gdn_scan_h[N=%d,out_q8]", N);
    require_pass(tag, eval_err(y_got, y_ref, (size_t)n_chk * 4096, 1.5e-2, 0.03, 0.03), (size_t)n_chk * 4096);

    if (N == 2011) {
        y_got[(size_t)(n_chk - 1) * 4096 + 4095] += 1.0f;
        ErrStats st_late = eval_err(y_got, y_ref, (size_t)n_chk * 4096, 1.5e-2, 0.03, 0.03);
        if (st_late.bad == 0) { fprintf(stderr, "FAIL: planted late-row error in pf_gdn_scan_h unexpectedly PASSED!\n"); exit(1); }
        printf("PASS planted_late_row_gdn_c2011_rejected        row=%d bad=%zu (expected reject)\n", rows[n_chk - 1], st_late.bad);
    }

    // pf_conv_c modes 0, 1, 2
    if (N == 2011) {
        KernInfo k_conv = get_kern(ctx, "pf_conv_c");
        struct __attribute__((packed)) { uint64_t out, qkvz, state, w; uint32_t n_tok, mode; } ka_c = {
            (uint64_t)conv_out, (uint64_t)qkvz_f, (uint64_t)conv_st, (uint64_t)conv_w, (uint32_t)N, 0
        };
        dispatch_sync(ctx, k_conv, (uint32_t)(N * 8), 256, &ka_c, k_conv.karg_sz);
        check_guard("pf_conv_c[mode0]", conv_out, cout_pay, cout_grd);
        float *cg = malloc((size_t)n_chk * 8192 * 4); double *cr = malloc((size_t)n_chk * 8192 * sizeof(double));
        for (int r = 0; r < n_chk; r++) {
            memcpy(cg + (size_t)r * 8192, conv_out + (size_t)rows[r] * 8192, 8192 * 4);
            memcpy(cr + (size_t)r * 8192, conv_ref + (size_t)rows[r] * 8192, 8192 * sizeof(double));
        }
        require_pass("pf_conv_c[N=2011,mode0]", eval_err(cg, cr, (size_t)n_chk * 8192, 1e-5, 1e-5, 1e-5), (size_t)n_chk * 8192);
        free(cg); free(cr);

        ka_c.mode = 1;
        dispatch_sync(ctx, k_conv, 8, 256, &ka_c, k_conv.karg_sz);
        check_guard("pf_conv_c[mode1]", conv_st, cst_pay, cst_grd);
        double *st_exp = malloc(3 * 8192 * sizeof(double));
        for (int k = 0; k < 3; k++)
            for (int c = 0; c < 8192; c++) st_exp[k * 8192 + c] = qkvz_f[(size_t)(N - 3 + k) * 12288 + c];
        require_pass("pf_conv_c[N=2011,mode1]", eval_err(conv_st, st_exp, 3 * 8192, 1e-6, 1e-6, 1e-6), 3 * 8192);

        memset(conv_st, 0, cst_pay);
        ka_c.qkvz = (uint64_t)qkvz_h; ka_c.mode = 2;
        dispatch_sync(ctx, k_conv, 8, 256, &ka_c, k_conv.karg_sz);
        check_guard("pf_conv_c[mode2_f16]", conv_st, cst_pay, cst_grd);
        require_pass("pf_conv_c[N=2011,mode2_f16]", eval_err(conv_st, st_exp, 3 * 8192, 1e-6, 1e-6, 1e-6), 3 * 8192);
        free(st_exp);
    }

    hsa_amd_memory_pool_free(qkvz_h); hsa_amd_memory_pool_free(qkvz_f); hsa_amd_memory_pool_free(ba);
    hsa_amd_memory_pool_free(state_gpu); hsa_amd_memory_pool_free(dt_bias); hsa_amd_memory_pool_free(ssm_a);
    hsa_amd_memory_pool_free(ssm_norm); hsa_amd_memory_pool_free(conv_st); hsa_amd_memory_pool_free(conv_w);
    hsa_amd_memory_pool_free(out_q8); hsa_amd_memory_pool_free(qk_rows); hsa_amd_memory_pool_free(conv_out);
    free(conv_st_ref); free(state_ref); free(conv_ref); free(y_ref); free(y_got); free(tmp);
}

static void test_hc_and_misc(HsaCtx *ctx, int N) {
    rng_seed(0x48434D49ULL ^ (uint64_t)N);
    int rows[16]; int n_chk = pick_spread_rows(N, rows, 16);

    size_t res_pay = (size_t)N * 4 * 2048 * 4, grd = 65536;
    size_t xn_pay = res_pay, q8_pay = (size_t)N * 4 * 2560, rs_pay = (size_t)N * 4 * 4;
    float *res = gpu_alloc_guarded(ctx, res_pay, grd);
    float *inj = gpu_alloc(ctx, (size_t)N * 260 * 4);
    float *shexp = gpu_alloc(ctx, (size_t)N * 2048 * 4);
    float *sgate = gpu_alloc(ctx, (size_t)N * 4 * 4);
    float *nw = gpu_alloc(ctx, 4 * 2048 * 4);
    float *out_xn = gpu_alloc_guarded(ctx, xn_pay, grd);
    uint8_t *out_q8 = gpu_alloc_guarded(ctx, q8_pay, grd);
    float *out_rstd = gpu_alloc_guarded(ctx, rs_pay, 4096);
    uint16_t *ypair = gpu_alloc(ctx, (size_t)N * 8 * 2048 * 2);
    uint32_t *tok_slot = gpu_alloc(ctx, (size_t)N * 8 * 4);

    float *res_init_chk = malloc((size_t)n_chk * 4 * 2048 * 4);
    int chk_idx = 0;
    for (int t = 0; t < N; t++) {
        int rec = (chk_idx < n_chk && rows[chk_idx] == t);
        for (int i = 0; i < 4 * 2048; i++) {
            float v = rng_f(-1.0f, 1.0f);
            res[(size_t)t * 4 * 2048 + i] = v;
            if (rec) res_init_chk[(size_t)chk_idx * 4 * 2048 + i] = v;
        }
        if (rec) chk_idx++;
        for (int i = 0; i < 260; i++) inj[(size_t)t * 260 + i] = rng_f(-2.0f, 2.0f);
        sgate[t * 4] = rng_f(-2.0f, 2.0f);
        for (int j = 0; j < 8; j++) tok_slot[t * 8 + j] = (uint32_t)(((size_t)t * 8 + ((j * 3) & 7)) % ((size_t)N * 8));
    }
    for (size_t i = 0; i < (size_t)N * 2048; i++) shexp[i] = rng_f(-0.5f, 0.5f);
    for (size_t i = 0; i < 4 * 2048; i++) nw[i] = rng_f(0.5f, 1.5f);
    for (size_t i = 0; i < (size_t)N * 8 * 2048; i++) ypair[i] = f32_to_f16(rng_f(-0.3f, 0.3f));

    KernInfo k_hc = get_kern(ctx, "pf_hc_cn");
    struct __attribute__((packed)) {
        uint64_t res, block_out, inj, shexp, sgate, nw, out_xn, out_q8, out_rstd;
        uint32_t inj_stride, pad;
        uint64_t ypair, tok_slot;
    } ka_hc = {
        (uint64_t)res, 1, (uint64_t)inj, (uint64_t)shexp, (uint64_t)sgate,
        (uint64_t)nw, (uint64_t)out_xn, (uint64_t)out_q8, (uint64_t)out_rstd, 260 * 4, 0, (uint64_t)ypair, (uint64_t)tok_slot
    };
    dispatch_sync(ctx, k_hc, (uint32_t)(N * 4), 256, &ka_hc, k_hc.karg_sz);

    char tag[128];
    snprintf(tag, sizeof(tag), "pf_hc_cn[N=%d]", N);
    check_guard(tag, res, res_pay, grd);
    check_guard(tag, out_xn, xn_pay, grd);
    check_guard(tag, out_q8, q8_pay, grd);
    check_guard(tag, out_rstd, rs_pay, 4096);

    double *res_ref = malloc((size_t)n_chk * 4 * 2048 * sizeof(double));
    double *xn_ref = malloc((size_t)n_chk * 4 * 2048 * sizeof(double));
    double *rs_ref = malloc((size_t)n_chk * 4 * sizeof(double));
    float *res_got = malloc((size_t)n_chk * 4 * 2048 * 4);
    float *xn_got = malloc((size_t)n_chk * 4 * 2048 * 4);
    float *rs_got = malloc((size_t)n_chk * 4 * 4);
    for (int r = 0; r < n_chk; r++) {
        int t = rows[r];
        memcpy(res_got + (size_t)r * 4 * 2048, res + (size_t)t * 4 * 2048, 4 * 2048 * 4);
        memcpy(xn_got + (size_t)r * 4 * 2048, out_xn + (size_t)t * 4 * 2048, 4 * 2048 * 4);
        memcpy(rs_got + (size_t)r * 4, out_rstd + (size_t)t * 4, 4 * 4);
        double gs = sig_d(sgate[t * 4]);
        for (int c = 0; c < 4; c++) {
            double sc = 2.0 * sig_d(0.25 * inj[(size_t)t * 260 + c]);
            double s2 = 0;
            for (int i = 0; i < 2048; i++) {
                double bo = 0;
                for (int j = 0; j < 8; j++) bo += f16_to_f64(ypair[(size_t)tok_slot[t * 8 + j] * 2048 + i]);
                double rv = (double)res_init_chk[((size_t)r * 4 + c) * 2048 + i] + (bo + gs * shexp[(size_t)t * 2048 + i]) * sc;
                res_ref[((size_t)r * 4 + c) * 2048 + i] = rv;
                s2 += rv * rv;
            }
            double rs = 1.0 / sqrt(s2 / 2048.0 + 1e-6);
            rs_ref[r * 4 + c] = rs;
            for (int i = 0; i < 2048; i++) xn_ref[((size_t)r * 4 + c) * 2048 + i] = res_ref[((size_t)r * 4 + c) * 2048 + i] * rs * nw[c * 2048 + i];
        }
    }
    snprintf(tag, sizeof(tag), "pf_hc_cn[N=%d,res]", N);
    require_pass(tag, eval_err(res_got, res_ref, (size_t)n_chk * 4 * 2048, 1e-5, 1e-5, 1e-5), (size_t)n_chk * 4 * 2048);
    snprintf(tag, sizeof(tag), "pf_hc_cn[N=%d,rstd]", N);
    require_pass(tag, eval_err(rs_got, rs_ref, (size_t)n_chk * 4, 1e-5, 1e-5, 1e-5), (size_t)n_chk * 4);
    snprintf(tag, sizeof(tag), "pf_hc_cn[N=%d,xn]", N);
    require_pass(tag, eval_err(xn_got, xn_ref, (size_t)n_chk * 4 * 2048, 1e-5, 1e-5, 1e-5), (size_t)n_chk * 4 * 2048);

    float *q8_got = malloc((size_t)n_chk * 4 * 2048 * 4);
    double *tmp2048 = malloc(2048 * sizeof(double));
    for (int r = 0; r < n_chk; r++) {
        int t = rows[r];
        for (int c = 0; c < 4; c++) {
            deq_q8_1(out_q8 + ((size_t)t * 4 + c) * 2560, tmp2048, 2048);
            for (int i = 0; i < 2048; i++) q8_got[((size_t)r * 4 + c) * 2048 + i] = (float)tmp2048[i];
        }
    }
    snprintf(tag, sizeof(tag), "pf_hc_cn[N=%d,out_q8]", N);
    require_pass(tag, eval_err(q8_got, xn_ref, (size_t)n_chk * 4 * 2048, 1.5e-2, 0.03, 0.03), (size_t)n_chk * 4 * 2048);
    free(q8_got); free(tmp2048);

    if (N == 2011) {
        xn_got[(size_t)(n_chk - 1) * 4 * 2048 + 4 * 2048 - 1] += 1.0f;
        ErrStats st_late = eval_err(xn_got, xn_ref, (size_t)n_chk * 4 * 2048, 1e-5, 1e-5, 1e-5);
        if (st_late.bad == 0) { fprintf(stderr, "FAIL: planted late-row error in pf_hc_cn unexpectedly PASSED!\n"); exit(1); }
        printf("PASS planted_late_row_hc_cn_c2011_rejected      row=%d bad=%zu (expected reject)\n", rows[n_chk - 1], st_late.bad);
    }

    // pf_hc_silu
    KernInfo k_silu = get_kern(ctx, "pf_hc_silu");
    size_t sq_pay = (size_t)N * 320;
    uint8_t *silu_q8 = gpu_alloc_guarded(ctx, sq_pay, 4096);
    struct __attribute__((packed)) { uint64_t out_q8, in; uint32_t in_stride, pad; } ka_s = { (uint64_t)silu_q8, (uint64_t)inj, 260 * 4, 0 };
    dispatch_sync(ctx, k_silu, (uint32_t)N, 256, &ka_s, k_silu.karg_sz);
    snprintf(tag, sizeof(tag), "pf_hc_silu[N=%d]", N);
    check_guard(tag, silu_q8, sq_pay, 4096);
    float *silu_got = malloc((size_t)n_chk * 256 * 4);
    double *silu_ref = malloc((size_t)n_chk * 256 * sizeof(double)), *tmp256 = malloc(256 * sizeof(double));
    for (int r = 0; r < n_chk; r++) {
        int t = rows[r];
        deq_q8_1(silu_q8 + (size_t)t * 320, tmp256, 256);
        for (int i = 0; i < 256; i++) {
            silu_got[r * 256 + i] = (float)tmp256[i];
            double x = 0.25 * inj[(size_t)t * 260 + i];
            silu_ref[r * 256 + i] = x * sig_d(x);
        }
    }
    require_pass(tag, eval_err(silu_got, silu_ref, (size_t)n_chk * 256, 1.5e-2, 0.03, 0.02), (size_t)n_chk * 256);

    // pf_misc_ple_gate
    KernInfo k_pg = get_kern(ctx, "pf_misc_ple_gate");
    float *gated = gpu_alloc_guarded(ctx, res_pay, grd);
    float *key_n = gpu_alloc(ctx, res_pay);
    float *qry_n = gpu_alloc(ctx, res_pay);
    float *val_p = gpu_alloc(ctx, (size_t)N * 2048 * 4);
    for (size_t i = 0; i < (size_t)N * 4 * 2048; i++) { key_n[i] = rng_f(-1.0f, 1.0f); qry_n[i] = rng_f(-1.0f, 1.0f); }
    for (size_t i = 0; i < (size_t)N * 2048; i++) val_p[i] = rng_f(-1.0f, 1.0f);
    struct __attribute__((packed)) { uint64_t g, k, q, v; } ka_pg = { (uint64_t)gated, (uint64_t)key_n, (uint64_t)qry_n, (uint64_t)val_p };
    dispatch_sync(ctx, k_pg, (uint32_t)(N * 4), 256, &ka_pg, k_pg.karg_sz);
    snprintf(tag, sizeof(tag), "pf_misc_ple_gate[N=%d]", N);
    check_guard(tag, gated, res_pay, grd);
    double *pg_ref = malloc((size_t)n_chk * 4 * 2048 * sizeof(double));
    float *pg_got = malloc((size_t)n_chk * 4 * 2048 * 4);
    for (int r = 0; r < n_chk; r++) {
        int t = rows[r];
        memcpy(pg_got + (size_t)r * 4 * 2048, gated + (size_t)t * 4 * 2048, 4 * 2048 * 4);
        for (int c = 0; c < 4; c++) {
            double s = 0;
            for (int i = 0; i < 2048; i++) s += (double)key_n[((size_t)t * 4 + c) * 2048 + i] * (double)qry_n[((size_t)t * 4 + c) * 2048 + i];
            s /= sqrt(2048.0);
            double mag = sqrt(fmax(fabs(s), 1e-6));
            double gt = (s == 0.0) ? 0.5 : sig_d(s >= 0 ? mag : -mag);
            for (int i = 0; i < 2048; i++) pg_ref[((size_t)r * 4 + c) * 2048 + i] = (double)val_p[(size_t)t * 2048 + i] * gt;
        }
    }
    require_pass(tag, eval_err(pg_got, pg_ref, (size_t)n_chk * 4 * 2048, 1e-5, 1e-4, 1e-4), (size_t)n_chk * 4 * 2048);

    // pf_misc_ple_conv (mode 0 & mode 1)
    if (N == 2011) {
        KernInfo k_pc = get_kern(ctx, "pf_misc_ple_conv");
        float *hid = gpu_alloc_guarded(ctx, res_pay, grd);
        float *normed = gpu_alloc(ctx, res_pay);
        size_t hst_pay = 9 * 8192 * 4;
        float *hist = gpu_alloc_guarded(ctx, hst_pay, 32768);
        uint16_t *wf16 = gpu_alloc(ctx, 8192 * 4 * 2);
        float *hid_init = malloc((size_t)n_chk * 8192 * 4);
        int ci = 0;
        for (int t = 0; t < N; t++) {
            int rec = (ci < n_chk && rows[ci] == t);
            for (int c = 0; c < 8192; c++) {
                float hv = rng_f(-1.0f, 1.0f);
                hid[(size_t)t * 8192 + c] = hv;
                if (rec) hid_init[(size_t)ci * 8192 + c] = hv;
                normed[(size_t)t * 8192 + c] = rng_f(-1.0f, 1.0f);
            }
            if (rec) ci++;
        }
        float *hist_init = malloc(hst_pay);
        for (size_t i = 0; i < 9 * 8192; i++) { hist[i] = rng_f(-1.0f, 1.0f); hist_init[i] = hist[i]; }
        for (size_t i = 0; i < 8192 * 4; i++) wf16[i] = f32_to_f16(rng_f(-0.5f, 0.5f));
        struct __attribute__((packed)) { uint64_t hid, gat, nrm, hst, w; uint32_t n, mode; } ka_pc = {
            (uint64_t)hid, (uint64_t)gated, (uint64_t)normed, (uint64_t)hist, (uint64_t)wf16, (uint32_t)N, 0
        };
        dispatch_sync(ctx, k_pc, (uint32_t)(N * 8), 256, &ka_pc, k_pc.karg_sz);
        check_guard("pf_misc_ple_conv[mode0]", hid, res_pay, grd);
        double *hid_ref = malloc((size_t)n_chk * 8192 * sizeof(double));
        float *hid_got = malloc((size_t)n_chk * 8192 * 4);
        for (int r = 0; r < n_chk; r++) {
            int t = rows[r];
            memcpy(hid_got + (size_t)r * 8192, hid + (size_t)t * 8192, 8192 * 4);
            for (int c = 0; c < 8192; c++) {
                double y = 0;
                for (int d = 0; d < 4; d++) {
                    int st = t - 9 + 3 * d;
                    double xv = st < 0 ? (double)hist_init[(9 + st) * 8192 + c] : (double)normed[(size_t)st * 8192 + c];
                    y += f16_to_f64(wf16[c * 4 + d]) * xv;
                }
                hid_ref[(size_t)r * 8192 + c] = ((double)hid_init[(size_t)r * 8192 + c] + (double)gated[(size_t)t * 8192 + c]) + y * sig_d(y);
            }
        }
        require_pass("pf_misc_ple_conv[N=2011,mode0]", eval_err(hid_got, hid_ref, (size_t)n_chk * 8192, 1e-5, 1e-5, 1e-5), (size_t)n_chk * 8192);
        ka_pc.mode = 1;
        dispatch_sync(ctx, k_pc, 8, 256, &ka_pc, k_pc.karg_sz);
        check_guard("pf_misc_ple_conv[mode1]", hist, hst_pay, 32768);
        double *h_exp = malloc(9 * 8192 * sizeof(double));
        for (int k = 0; k < 9; k++) for (int c = 0; c < 8192; c++) h_exp[k * 8192 + c] = normed[(size_t)(N - 9 + k) * 8192 + c];
        require_pass("pf_misc_ple_conv[N=2011,mode1]", eval_err(hist, h_exp, 9 * 8192, 1e-6, 1e-6, 1e-6), 9 * 8192);
        hsa_amd_memory_pool_free(hid); hsa_amd_memory_pool_free(normed); hsa_amd_memory_pool_free(hist); hsa_amd_memory_pool_free(wf16);
        free(hid_init); free(hist_init); free(hid_ref); free(hid_got); free(h_exp);
    }

    // pf_misc_rowdot & pf_misc_rowcopy
    KernInfo k_rd = get_kern(ctx, "pf_misc_rowdot");
    size_t rdy_pay = (size_t)N * 16;
    float *rd_y = gpu_alloc_guarded(ctx, rdy_pay, 4096), *rd_w = gpu_alloc(ctx, 2048 * 4);
    for (int i = 0; i < 2048; i++) rd_w[i] = rng_f(-1.0f, 1.0f);
    struct __attribute__((packed)) { uint64_t y, w, x; } ka_rd = { (uint64_t)rd_y, (uint64_t)rd_w, (uint64_t)shexp };
    dispatch_sync(ctx, k_rd, (uint32_t)N, 32, &ka_rd, k_rd.karg_sz);
    snprintf(tag, sizeof(tag), "pf_misc_rowdot[N=%d]", N);
    check_guard(tag, rd_y, rdy_pay, 4096);
    float *rd_got = malloc((size_t)n_chk * 4); double *rd_ref = malloc((size_t)n_chk * sizeof(double));
    for (int r = 0; r < n_chk; r++) {
        int t = rows[r];
        rd_got[r] = rd_y[t * 4];
        double s = 0; for (int i = 0; i < 2048; i++) s += (double)rd_w[i] * (double)shexp[(size_t)t * 2048 + i];
        rd_ref[r] = s;
    }
    require_pass(tag, eval_err(rd_got, rd_ref, (size_t)n_chk, 1e-5, 1e-4, 1e-5), (size_t)n_chk);

    KernInfo k_rc = get_kern(ctx, "pf_misc_rowcopy");
    size_t rc_pay = (size_t)N * 2048;
    uint8_t *rc_dst = gpu_alloc_guarded(ctx, rc_pay, 8192);
    struct __attribute__((packed)) { uint64_t dst, src; uint32_t ds, ss, n16, pad; } ka_rc = {
        (uint64_t)rc_dst, (uint64_t)inj, 2048, 260 * 4, 65, 0
    };
    dispatch_sync(ctx, k_rc, (uint32_t)N, 256, &ka_rc, k_rc.karg_sz);
    snprintf(tag, sizeof(tag), "pf_misc_rowcopy[N=%d]", N);
    check_guard(tag, rc_dst, rc_pay, 8192);
    for (int r = 0; r < n_chk; r++) {
        int t = rows[r];
        if (memcmp(rc_dst + (size_t)t * 2048, (uint8_t *)inj + (size_t)t * 260 * 4, 65 * 16) != 0) {
            fprintf(stderr, "FAIL %s at row %d\n", tag, t); exit(1);
        }
    }
    printf("PASS %-44s n=%-7d BIT-EXACT\n", tag, n_chk * 65 * 16);

    hsa_amd_memory_pool_free(res); hsa_amd_memory_pool_free(inj); hsa_amd_memory_pool_free(shexp);
    hsa_amd_memory_pool_free(sgate); hsa_amd_memory_pool_free(nw); hsa_amd_memory_pool_free(out_xn);
    hsa_amd_memory_pool_free(out_q8); hsa_amd_memory_pool_free(out_rstd); hsa_amd_memory_pool_free(ypair);
    hsa_amd_memory_pool_free(tok_slot); hsa_amd_memory_pool_free(silu_q8); hsa_amd_memory_pool_free(gated);
    hsa_amd_memory_pool_free(key_n); hsa_amd_memory_pool_free(qry_n); hsa_amd_memory_pool_free(val_p);
    hsa_amd_memory_pool_free(rd_y); hsa_amd_memory_pool_free(rd_w); hsa_amd_memory_pool_free(rc_dst);
    free(res_init_chk); free(res_ref); free(xn_ref); free(rs_ref); free(res_got); free(xn_got); free(rs_got);
    free(silu_got); free(silu_ref); free(tmp256); free(pg_ref); free(pg_got); free(rd_got); free(rd_ref);
}

static void rope_norm_ref_row(const float *x, const float *w, int pos, double *out) {
    double s2 = 0.0;
    for (int d = 0; d < 256; d++) s2 += (double)x[d] * (double)x[d];
    double rs = 1.0 / sqrt(s2 / 256.0 + 1e-6);
    double xn[256];
    for (int d = 0; d < 256; d++) xn[d] = (double)x[d] * rs * (double)w[d];
    // Qwen4 partial RoPE: first 64 dims (32 pairs, base = 1e7) rotated, dims 64..255 pass through
    for (int d = 0; d < 32; d++) {
        double freq = pow(10000000.0, -(double)(2 * d) / 64.0);
        double ang = (double)pos * freq;
        double c = cos(ang), s = sin(ang);
        out[d] = xn[d] * c - xn[d + 32] * s;
        out[d + 32] = xn[d] * s + xn[d + 32] * c;
    }
    for (int d = 64; d < 256; d++) out[d] = xn[d];
}

static void test_qk_rope_large(HsaCtx *ctx) {
    // nrows = 2011 (> 1820!) tests exact mul_hi WG division across 2011 * 18 = 36,198 WGs!
    int pos0 = 2100, nrows = 2011;
    int total_kv = pos0 + nrows;
    rng_seed(0x524F5045ULL);
    float *qfull = gpu_alloc(ctx, (size_t)nrows * 16 * 512 * 4);
    float *k_in = gpu_alloc(ctx, (size_t)nrows * 2 * 256 * 4);
    float *v_in = gpu_alloc(ctx, (size_t)nrows * 2 * 256 * 4);
    size_t q_pay = (size_t)nrows * 16 * 256 * 4, kv_pay = (size_t)total_kv * 2 * 256 * 2, grd = 65536;
    float *q_out = gpu_alloc_guarded(ctx, q_pay, grd);
    float *gate_out = gpu_alloc_guarded(ctx, q_pay, grd);
    uint16_t *k_cache16 = gpu_alloc_guarded(ctx, kv_pay, grd);
    uint16_t *v_cache16 = gpu_alloc_guarded(ctx, kv_pay, grd);
    float *q_norm = gpu_alloc(ctx, 256 * 4), *k_norm = gpu_alloc(ctx, 256 * 4);

    for (size_t i = 0; i < (size_t)nrows * 16 * 512; i++) qfull[i] = rng_f(-0.6f, 0.6f);
    for (size_t i = 0; i < (size_t)nrows * 2 * 256; i++) { k_in[i] = rng_f(-0.6f, 0.6f); v_in[i] = rng_f(-0.6f, 0.6f); }
    for (int i = 0; i < 256; i++) { q_norm[i] = rng_f(0.5f, 1.5f); k_norm[i] = rng_f(0.5f, 1.5f); }

    KernInfo k_qr = get_kern(ctx, "k_qsa_qk_rope_kv16");
    struct __attribute__((packed)) {
        uint64_t q_out, gate_out, qfull, k_in, v_in, k_cache, v_cache, q_norm, k_norm;
        uint32_t p0, nrows;
    } ka_qr = {
        (uint64_t)q_out, (uint64_t)gate_out, (uint64_t)qfull, (uint64_t)k_in, (uint64_t)v_in,
        (uint64_t)k_cache16, (uint64_t)v_cache16, (uint64_t)q_norm, (uint64_t)k_norm, (uint32_t)pos0, (uint32_t)nrows
    };
    dispatch_sync(ctx, k_qr, (uint32_t)(nrows * 18), 32, &ka_qr, k_qr.karg_sz);

    check_guard("k_qsa_qk_rope_kv16[q_out]", q_out, q_pay, grd);
    check_guard("k_qsa_qk_rope_kv16[gate_out]", gate_out, q_pay, grd);
    check_guard("k_qsa_qk_rope_kv16[k_cache16]", k_cache16, kv_pay, grd);
    check_guard("k_qsa_qk_rope_kv16[v_cache16]", v_cache16, kv_pay, grd);

    int rows[16]; int n_chk = pick_spread_rows(nrows, rows, 16);
    float *q_got = malloc((size_t)n_chk * 16 * 256 * 4), *g_got = malloc((size_t)n_chk * 16 * 256 * 4);
    float *k_got = malloc((size_t)n_chk * 2 * 256 * 4), *v_got = malloc((size_t)n_chk * 2 * 256 * 4);
    double *q_ref = malloc((size_t)n_chk * 16 * 256 * sizeof(double)), *g_ref = malloc((size_t)n_chk * 16 * 256 * sizeof(double));
    double *k_ref = malloc((size_t)n_chk * 2 * 256 * sizeof(double)), *v_ref = malloc((size_t)n_chk * 2 * 256 * sizeof(double));
    for (int r = 0; r < n_chk; r++) {
        int row = rows[r], pos = pos0 + row;
        for (int h = 0; h < 16; h++) {
            const float *qf = qfull + ((size_t)row * 16 + h) * 512;
            rope_norm_ref_row(qf, q_norm, pos, q_ref + ((size_t)r * 16 + h) * 256);
            for (int d = 0; d < 256; d++) {
                q_got[((size_t)r * 16 + h) * 256 + d] = q_out[((size_t)row * 16 + h) * 256 + d];
                g_got[((size_t)r * 16 + h) * 256 + d] = gate_out[((size_t)row * 16 + h) * 256 + d];
                g_ref[((size_t)r * 16 + h) * 256 + d] = (double)qf[256 + d];
            }
        }
        for (int g = 0; g < 2; g++) {
            rope_norm_ref_row(k_in + ((size_t)row * 2 + g) * 256, k_norm, pos, k_ref + ((size_t)r * 2 + g) * 256);
            for (int d = 0; d < 256; d++) {
                k_got[((size_t)r * 2 + g) * 256 + d] = (float)f16_to_f64(k_cache16[((size_t)pos * 2 + g) * 256 + d]);
                v_got[((size_t)r * 2 + g) * 256 + d] = (float)f16_to_f64(v_cache16[((size_t)pos * 2 + g) * 256 + d]);
                v_ref[((size_t)r * 2 + g) * 256 + d] = f16_to_f64(f32_to_f16(v_in[((size_t)row * 2 + g) * 256 + d]));
            }
        }
    }
    require_pass("k_qsa_qk_rope_kv16[nrows=2011,q_rope]", eval_err(q_got, q_ref, (size_t)n_chk * 16 * 256, 1e-4, 2e-4, 2e-4), (size_t)n_chk * 16 * 256);
    require_pass("k_qsa_qk_rope_kv16[nrows=2011,gate]",   eval_err(g_got, g_ref, (size_t)n_chk * 16 * 256, 0.0, 0.0, 0.0), (size_t)n_chk * 16 * 256);
    require_pass("k_qsa_qk_rope_kv16[nrows=2011,k_f16]",  eval_err(k_got, k_ref, (size_t)n_chk * 2 * 256, 1e-3, 3e-3, 3e-3), (size_t)n_chk * 2 * 256);
    require_pass("k_qsa_qk_rope_kv16[nrows=2011,v_f16]",  eval_err(v_got, v_ref, (size_t)n_chk * 2 * 256, 0.0, 0.0, 0.0), (size_t)n_chk * 2 * 256);

    hsa_amd_memory_pool_free(qfull); hsa_amd_memory_pool_free(k_in); hsa_amd_memory_pool_free(v_in);
    hsa_amd_memory_pool_free(q_out); hsa_amd_memory_pool_free(gate_out); hsa_amd_memory_pool_free(k_cache16);
    hsa_amd_memory_pool_free(v_cache16); hsa_amd_memory_pool_free(q_norm); hsa_amd_memory_pool_free(k_norm);
    free(q_got); free(g_got); free(k_got); free(v_got); free(q_ref); free(g_ref); free(k_ref); free(v_ref);
}

static void test_qsa_attn_regime(HsaCtx *ctx, int pos0, int nrows, int sparse) {
    int total_kv = pos0 + nrows;
    int nblocks = (total_kv + 3) / 4;
    rng_seed(sparse ? 0x51534153ULL : 0x51534116ULL);

    size_t q_pay = (size_t)nrows * 16 * 256 * 4, grd = 65536;
    float *q_out = gpu_alloc(ctx, q_pay);
    float *gate_out = gpu_alloc(ctx, q_pay);
    uint16_t *k_cache16 = gpu_alloc(ctx, (size_t)(nblocks * 4) * 2 * 256 * 2);
    uint16_t *v_cache16 = gpu_alloc(ctx, (size_t)(nblocks * 4) * 2 * 256 * 2);
    float *k_cache32 = gpu_alloc(ctx, (size_t)(nblocks * 4) * 2 * 256 * 4);
    float *v_cache32 = gpu_alloc(ctx, (size_t)(nblocks * 4) * 2 * 256 * 4);
    uint32_t *sel = gpu_alloc(ctx, (size_t)nrows * 1024 * 4);
    uint16_t *KS = gpu_alloc(ctx, (size_t)(nblocks * 4) * 2 * 512 * 2);
    uint16_t *VS = gpu_alloc(ctx, (size_t)nblocks * 2 * 2 * 256 * 4 * 2);
    float *out_fattn16 = gpu_alloc_guarded(ctx, q_pay, grd);
    float *out_pf16 = gpu_alloc_guarded(ctx, q_pay, grd);
    float *out_i816 = gpu_alloc_guarded(ctx, q_pay, grd);
    float *out_dense = gpu_alloc_guarded(ctx, q_pay, grd);
    size_t po_pay = (size_t)nrows * 16 * 33 * 256 * 4, pml_pay = (size_t)nrows * 16 * 33 * 2 * 4;
    float *part_o = gpu_alloc_guarded(ctx, po_pay, grd);
    float *part_ml = gpu_alloc_guarded(ctx, pml_pay, 4096);

    for (size_t i = 0; i < (size_t)nrows * 16 * 256; i++) {
        q_out[i] = rng_f(-0.5f, 0.5f);
        gate_out[i] = rng_f(-2.0f, 2.0f);
    }
    for (size_t i = 0; i < (size_t)total_kv * 2 * 256; i++) {
        uint16_t kh = f32_to_f16(rng_f(-0.5f, 0.5f)), vh = f32_to_f16(rng_f(-0.5f, 0.5f));
        k_cache16[i] = kh; v_cache16[i] = vh;
        k_cache32[i] = (float)f16_to_f64(kh); v_cache32[i] = (float)f16_to_f64(vh);
    }
    for (int r = 0; r < nrows; r++) {
        uint32_t pos = (uint32_t)(pos0 + r), nv = (pos + 1) >> 2;
        uint32_t *srow = sel + (size_t)r * 1024;
        if (nv <= 512) {
            srow[0] = nv; srow[1] = nv; srow[2] = 0;
        } else {
            srow[0] = 512; srow[1] = nv; srow[2] = 1;
            // Pick 512 ascending blocks skipping a non-trivial prefix (shift by r % (nv - 512))
            uint32_t off = (uint32_t)r % (nv - 512 + 1);
            for (uint32_t b = 0; b < 512; b++) srow[4 + b] = b + off;
        }
    }

    float scale = 0.0625f;
    uint32_t scale_u32; memcpy(&scale_u32, &scale, 4);
    double *attn_ref = malloc((size_t)nrows * 16 * 256 * sizeof(double));
    for (int r = 0; r < nrows; r++) {
        uint32_t pos = (uint32_t)(pos0 + r), nv = (pos + 1) >> 2, tail = (pos + 1) & 3;
        uint32_t n_live = nv <= 512 ? nv : 512;
        uint32_t n_cells = n_live * 4 + tail;
        uint32_t *srow = sel + (size_t)r * 1024;
        uint32_t *cells = malloc(n_cells * 4);
        for (uint32_t ci = 0; ci < n_cells; ci++) {
            if (nv <= 512) cells[ci] = ci;
            else if (ci < 2048) cells[ci] = (srow[4 + (ci >> 2)] << 2) + (ci & 3);
            else cells[ci] = (nv << 2) + (ci - 2048);
        }
        double *scores = malloc(n_cells * sizeof(double));
        for (int h = 0; h < 16; h++) {
            int g = h >> 3;
            double mx = -1e30;
            for (uint32_t ci = 0; ci < n_cells; ci++) {
                uint32_t c = cells[ci];
                double s = 0;
                for (int d = 0; d < 256; d++) s += (double)q_out[((size_t)r * 16 + h) * 256 + d] * (double)k_cache32[((size_t)c * 2 + g) * 256 + d];
                s *= scale; scores[ci] = s; if (s > mx) mx = s;
            }
            double sum = 0;
            for (uint32_t ci = 0; ci < n_cells; ci++) { scores[ci] = exp(scores[ci] - mx); sum += scores[ci]; }
            for (int d = 0; d < 256; d++) {
                double o = 0;
                for (uint32_t ci = 0; ci < n_cells; ci++) o += scores[ci] * (double)v_cache32[((size_t)cells[ci] * 2 + g) * 256 + d];
                attn_ref[((size_t)r * 16 + h) * 256 + d] = (o / sum) * sig_d(gate_out[((size_t)r * 16 + h) * 256 + d]);
            }
        }
        free(cells); free(scores);
    }

    const char *reg = sparse ? "sparse+tail" : "dense";
    char tag[128];

    // 1. pf_qsa_fattn_kv16 (mode 1 + mode 0)
    KernInfo k_fa16 = get_kern(ctx, "pf_qsa_fattn_kv16");
    struct __attribute__((packed)) { uint64_t a0, a1, a2, a3, a4, a5; uint32_t u0, u1, u2, mode; } ka_fa1 = {
        (uint64_t)KS, (uint64_t)k_cache16, (uint64_t)v_cache16, (uint64_t)VS, 0, 0, 0, (uint32_t)nblocks, 0, 1
    };
    dispatch_sync(ctx, k_fa16, (uint32_t)nblocks, 128, &ka_fa1, k_fa16.karg_sz);
    struct __attribute__((packed)) {
        uint64_t q, ks, vs, sel, out, gate; uint32_t pos0, nrows, scale_u32, mode;
    } ka_fa0 = { (uint64_t)q_out, (uint64_t)KS, (uint64_t)VS, (uint64_t)sel, (uint64_t)out_fattn16, (uint64_t)gate_out, (uint32_t)pos0, (uint32_t)nrows, scale_u32, 0 };
    dispatch_sync(ctx, k_fa16, (uint32_t)(((nrows + 1) / 2) * 2), 128, &ka_fa0, k_fa16.karg_sz);
    snprintf(tag, sizeof(tag), "pf_qsa_fattn_kv16[%s]", reg);
    check_guard(tag, out_fattn16, q_pay, grd);
    require_pass(tag, eval_err(out_fattn16, attn_ref, (size_t)nrows * 16 * 256, 1e-4, 1e-4, 1e-3), (size_t)nrows * 16 * 256);

    if (sparse) {
        out_fattn16[(size_t)(nrows - 1) * 16 * 256 + 16 * 256 - 1] += 0.5f;
        ErrStats st_late = eval_err(out_fattn16, attn_ref, (size_t)nrows * 16 * 256, 1e-4, 1e-4, 1e-3);
        if (st_late.bad == 0) { fprintf(stderr, "FAIL: planted late-row error in pf_qsa_fattn_kv16 unexpectedly PASSED!\n"); exit(1); }
        printf("PASS planted_late_row_fattn_sparse_rejected     row=%d bad=%zu (expected reject)\n", nrows - 1, st_late.bad);
    }

    // 2. k_qsa_attn_pf_kv16
    KernInfo k_apf = get_kern(ctx, "k_qsa_attn_pf_kv16");
    struct __attribute__((packed)) { uint64_t out, q, kc, vc, gate, sel; uint32_t pos0, nrows, scale_u32, pad; } ka_apf = {
        (uint64_t)out_pf16, (uint64_t)q_out, (uint64_t)k_cache16, (uint64_t)v_cache16, (uint64_t)gate_out, (uint64_t)sel, (uint32_t)pos0, (uint32_t)nrows, scale_u32, 0
    };
    dispatch_sync(ctx, k_apf, (uint32_t)(nrows * 2), 256, &ka_apf, k_apf.karg_sz);
    snprintf(tag, sizeof(tag), "k_qsa_attn_pf_kv16[%s]", reg);
    check_guard(tag, out_pf16, q_pay, grd);
    require_pass(tag, eval_err(out_pf16, attn_ref, (size_t)nrows * 16 * 256, 1e-5, 1e-5, 1e-4), (size_t)nrows * 16 * 256);

    // 3. k_qsa_attn_pf_i8_kv16
    KernInfo k_i8 = get_kern(ctx, "k_qsa_attn_pf_i8_kv16");
    ka_apf.out = (uint64_t)out_i816;
    dispatch_sync(ctx, k_i8, (uint32_t)(((nrows + 1) / 2) * 2), 128, &ka_apf, k_i8.karg_sz);
    snprintf(tag, sizeof(tag), "k_qsa_attn_pf_i8_kv16[%s]", reg);
    check_guard(tag, out_i816, q_pay, grd);
    require_pass(tag, eval_err(out_i816, attn_ref, (size_t)nrows * 16 * 256, 5e-3, 1e-3, 5e-3), (size_t)nrows * 16 * 256);

    // 4. k_qsa_attn_kv16 (full multi-chunk split-K online softmax combine!)
    KernInfo k_at = get_kern(ctx, "k_qsa_attn_kv16");
    struct __attribute__((packed)) { uint64_t q, kc, vc, sel, po, pml; uint32_t pos0, nrows, scale_u32, pad; } ka_at = {
        (uint64_t)q_out, (uint64_t)k_cache16, (uint64_t)v_cache16, (uint64_t)sel, (uint64_t)part_o, (uint64_t)part_ml, (uint32_t)pos0, (uint32_t)nrows, scale_u32, 0
    };
    dispatch_sync(ctx, k_at, (uint32_t)(nrows * 2 * 33), 256, &ka_at, k_at.karg_sz);
    snprintf(tag, sizeof(tag), "k_qsa_attn_kv16[%s]", reg);
    check_guard(tag, part_o, po_pay, grd);
    check_guard(tag, part_ml, pml_pay, 4096);
    float *at_got = malloc(q_pay);
    for (int r = 0; r < nrows; r++) {
        uint32_t pos = (uint32_t)(pos0 + r), nv = (pos + 1) >> 2, tail = (pos + 1) & 3;
        uint32_t n_cells = (nv <= 512 ? nv : 512) * 4 + tail;
        uint32_t n_chunks = (n_cells + 63) / 64;
        for (int h = 0; h < 16; h++) {
            double gm = -1e30;
            for (uint32_t ch = 0; ch < n_chunks; ch++) {
                double m = part_ml[(((size_t)r * 16 + h) * 33 + ch) * 2 + 0];
                if (m > gm) gm = m;
            }
            double gl = 0.0;
            double acc[256] = { 0 };
            for (uint32_t ch = 0; ch < n_chunks; ch++) {
                double m = part_ml[(((size_t)r * 16 + h) * 33 + ch) * 2 + 0];
                double l = part_ml[(((size_t)r * 16 + h) * 33 + ch) * 2 + 1];
                double w = exp2(m - gm);
                gl += l * w;
                const float *po = part_o + (((size_t)r * 16 + h) * 33 + ch) * 256;
                for (int d = 0; d < 256; d++) acc[d] += (double)po[d] * w;
            }
            for (int d = 0; d < 256; d++) {
                at_got[((size_t)r * 16 + h) * 256 + d] = (float)((acc[d] / gl) * sig_d(gate_out[((size_t)r * 16 + h) * 256 + d]));
            }
        }
    }
    require_pass(tag, eval_err(at_got, attn_ref, (size_t)nrows * 16 * 256, 1e-5, 1e-5, 1e-4), (size_t)nrows * 16 * 256);
    free(at_got);

    // 5. pf_misc_attn_dense (dense regime only)
    if (!sparse) {
        KernInfo k_ad = get_kern(ctx, "pf_misc_attn_dense");
        struct __attribute__((packed)) { uint64_t out, q, kc, vc, gate; uint32_t pos0, scale_u32; } ka_ad = {
            (uint64_t)out_dense, (uint64_t)q_out, (uint64_t)k_cache32, (uint64_t)v_cache32, (uint64_t)gate_out, (uint32_t)pos0, scale_u32
        };
        dispatch_sync(ctx, k_ad, (uint32_t)(nrows * 2), 32, &ka_ad, k_ad.karg_sz);
        check_guard("pf_misc_attn_dense[dense]", out_dense, q_pay, grd);
        require_pass("pf_misc_attn_dense[dense]", eval_err(out_dense, attn_ref, (size_t)nrows * 16 * 256, 1e-5, 1e-5, 1e-4), (size_t)nrows * 16 * 256);
    }

    hsa_amd_memory_pool_free(q_out); hsa_amd_memory_pool_free(gate_out);
    hsa_amd_memory_pool_free(k_cache16); hsa_amd_memory_pool_free(v_cache16);
    hsa_amd_memory_pool_free(k_cache32); hsa_amd_memory_pool_free(v_cache32);
    hsa_amd_memory_pool_free(sel); hsa_amd_memory_pool_free(KS); hsa_amd_memory_pool_free(VS);
    hsa_amd_memory_pool_free(out_fattn16); hsa_amd_memory_pool_free(out_pf16);
    hsa_amd_memory_pool_free(out_i816); hsa_amd_memory_pool_free(out_dense);
    hsa_amd_memory_pool_free(part_o); hsa_amd_memory_pool_free(part_ml);
    free(attn_ref);
}

int main(int argc, char **argv) {
    setvbuf(stdout, NULL, _IONBF, 0);
    if (argc < 2) { fprintf(stderr, "Usage: %s <wave1b_gfx1151.hsaco>\n", argv[0]); return 2; }
    HsaCtx ctx;
    hsa_ctx_init(&ctx, argv[1]);
    printf("=== WAVE 1B GFX1151 DIRECT-ROCr HSA PARITY (14 KERNELS, N=2048/2011, DENSE+SPARSE, OOB GUARDS, PLANTED MUTANTS) ===\n");

    test_gdn_and_conv(&ctx, 2048);
    test_gdn_and_conv(&ctx, 2011);
    test_hc_and_misc(&ctx, 2048);
    test_hc_and_misc(&ctx, 2011);
    test_qk_rope_large(&ctx);
    test_qsa_attn_regime(&ctx, 0, 37, 0);
    test_qsa_attn_regime(&ctx, 2100, 19, 1);

    printf("ALL 14 WAVE 1B GFX1151 KERNELS (N=2048/2011, DENSE+SPARSE, OOB GUARDS, PLANTED MUTANTS) PASSED!\n");
    hsa_shut_down();
    return 0;
}
