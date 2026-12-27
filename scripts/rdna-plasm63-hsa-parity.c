// SPDX-License-Identifier: Apache-2.0
// Direct-ROCr HSA parity runner for all 25 gfx1151 Wave 1A ROCm/plasm 63fd4bb prefill GEMM & MoE kernels.
// Self-contained float64 references (no external ROCm/plasm source dependency).
// - Tests every c2048 kernel at BOTH C=2048 and C=2011 (16 spread rows covering 0..C-1 including first & last).
// - Tests MoE at C=19 and C=8192 (16 spread tokens across 0..8191 including token 0 & token 8191,
//   exercising late per-expert slots).
// - Places a known canary pattern past the end of every output buffer and fails if any guard byte changes.
// - Reports BOTH output RMS relative error (||got - ref||_2 / ||ref||_2) AND max abs-sum relative error
//   (max_i |got_i - ref_i| / sum_k |x_k w_k|), compares i8_* side-by-side with bf16_* on identical input,
//   tests small (0.004), normal (1.0), and large (32.0) input amplitudes, and runs mandatory planted
//   negative checks (both wrong-kernel and single late-row corruption) that MUST fail comparison.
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

enum { FMT_Q4_0 = 2, FMT_Q8_0 = 8, FMT_Q4_K = 12, FMT_Q5_K = 13, FMT_Q6_K = 14, FMT_IQ4_XS = 23, FMT_BF16 = 30 };

static const uint8_t GUARD_BYTE = 0xA5;
static const int8_t KVALUES_IQ4NL[16] = { -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113 };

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

static double bf16_to_f64(uint16_t b) {
    uint32_t u = (uint32_t)b << 16;
    float f;
    memcpy(&f, &u, 4);
    return (double)f;
}

static int blk_vals(int fmt) {
    return (fmt == FMT_Q4_0 || fmt == FMT_Q8_0) ? 32 : (fmt == FMT_BF16 ? 1 : 256);
}
static int blk_bytes(int fmt) {
    switch (fmt) {
    case FMT_Q4_0: return 18;
    case FMT_Q8_0: return 34;
    case FMT_Q4_K: return 144;
    case FMT_Q5_K: return 176;
    case FMT_Q6_K: return 210;
    case FMT_IQ4_XS: return 136;
    case FMT_BF16: return 2;
    default: exit(1);
    }
}
static size_t row_bytes(int fmt, int k) { return (size_t)(k / blk_vals(fmt)) * (size_t)blk_bytes(fmt); }

static void rand_blocks(int fmt, uint8_t *p, size_t nblk) {
    for (size_t b = 0; b < nblk; b++) {
        uint8_t *q = p + b * (size_t)blk_bytes(fmt);
        if (fmt == FMT_Q4_0) {
            uint16_t d = f32_to_f16(rng_f(0.01f, 0.08f));
            memcpy(q, &d, 2);
            for (int i = 0; i < 16; i++) q[2 + i] = (uint8_t)rng_u32();
        } else if (fmt == FMT_Q8_0) {
            uint16_t d = f32_to_f16(rng_f(0.002f, 0.01f));
            memcpy(q, &d, 2);
            for (int i = 0; i < 32; i++) q[2 + i] = (uint8_t)(int8_t)((int)(rng_u32() % 255) - 127);
        } else if (fmt == FMT_Q4_K) {
            uint16_t d = f32_to_f16(rng_f(0.0005f, 0.003f)), dm = f32_to_f16(rng_f(0.0005f, 0.003f));
            memcpy(q, &d, 2); memcpy(q + 2, &dm, 2);
            for (int i = 4; i < 144; i++) q[i] = (uint8_t)rng_u32();
        } else if (fmt == FMT_Q5_K) {
            uint16_t d = f32_to_f16(rng_f(0.0002f, 0.0015f)), dm = f32_to_f16(rng_f(0.0002f, 0.0015f));
            memcpy(q, &d, 2); memcpy(q + 2, &dm, 2);
            for (int i = 4; i < 176; i++) q[i] = (uint8_t)rng_u32();
        } else if (fmt == FMT_Q6_K) {
            for (int i = 0; i < 208; i++) q[i] = (uint8_t)rng_u32();
            uint16_t d = f32_to_f16(rng_f(0.0002f, 0.0015f));
            memcpy(q + 208, &d, 2);
        } else if (fmt == FMT_IQ4_XS) {
            uint16_t d = f32_to_f16(rng_f(0.0002f, 0.0015f));
            memcpy(q, &d, 2);
            for (int i = 2; i < 136; i++) q[i] = (uint8_t)rng_u32();
        } else if (fmt == FMT_BF16) {
            float v = rng_f(-0.3f, 0.3f);
            uint32_t u; memcpy(&u, &v, 4);
            uint16_t bf = (uint16_t)((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
            memcpy(q, &bf, 2);
        }
    }
}

static void dequant_row(int fmt, const uint8_t *row, double *out, int k) {
    int nb = k / blk_vals(fmt);
    for (int b = 0; b < nb; b++) {
        const uint8_t *p = row + (size_t)b * (size_t)blk_bytes(fmt);
        double *o = out + b * blk_vals(fmt);
        if (fmt == FMT_Q4_0) {
            uint16_t dh; memcpy(&dh, p, 2); double d = f16_to_f64(dh);
            for (int i = 0; i < 16; i++) {
                o[i] = d * ((int)(p[2 + i] & 0xf) - 8);
                o[i + 16] = d * ((int)(p[2 + i] >> 4) - 8);
            }
        } else if (fmt == FMT_Q8_0) {
            uint16_t dh; memcpy(&dh, p, 2); double d = f16_to_f64(dh);
            for (int i = 0; i < 32; i++) o[i] = d * (double)(int8_t)p[2 + i];
        } else if (fmt == FMT_Q4_K || fmt == FMT_Q5_K) {
            uint16_t dh, dmh; memcpy(&dh, p, 2); memcpy(&dmh, p + 2, 2);
            double d = f16_to_f64(dh), dmin = f16_to_f64(dmh);
            const uint8_t *sc = p + 4;
            const uint8_t *qh = (fmt == FMT_Q5_K) ? (p + 16) : NULL;
            const uint8_t *qs = (fmt == FMT_Q5_K) ? (p + 48) : (p + 16);
            for (int j = 0; j < 8; j++) {
                uint8_t s, m;
                if (j < 4) { s = sc[j] & 63; m = sc[j + 4] & 63; }
                else { s = (sc[j + 4] & 0xf) | ((sc[j - 4] >> 6) << 4); m = (sc[j + 4] >> 4) | ((sc[j] >> 6) << 4); }
                double ds = d * s, dm = dmin * m;
                const uint8_t *q = qs + (j / 2) * 32;
                int hi = j & 1;
                for (int l = 0; l < 32; l++) {
                    int v = hi ? (q[l] >> 4) : (q[l] & 0xf);
                    if (qh) v |= ((qh[l] >> j) & 1) << 4;
                    o[j * 32 + l] = ds * v - dm;
                }
            }
        } else if (fmt == FMT_Q6_K) {
            const uint8_t *ql = p, *qh = p + 128;
            const int8_t *sc = (const int8_t *)(p + 192);
            uint16_t dh; memcpy(&dh, p + 208, 2); double d = f16_to_f64(dh);
            for (int n = 0; n < 2; n++) {
                const uint8_t *ql_n = ql + n * 64, *qh_n = qh + n * 32;
                const int8_t *sc_n = sc + n * 8;
                double *on = o + n * 128;
                for (int l = 0; l < 32; l++) {
                    int is = l / 16;
                    int q1 = (int)((ql_n[l] & 0xf) | (((qh_n[l] >> 0) & 3) << 4)) - 32;
                    int q2 = (int)((ql_n[l + 32] & 0xf) | (((qh_n[l] >> 2) & 3) << 4)) - 32;
                    int q3 = (int)((ql_n[l] >> 4) | (((qh_n[l] >> 4) & 3) << 4)) - 32;
                    int q4 = (int)((ql_n[l + 32] >> 4) | (((qh_n[l] >> 6) & 3) << 4)) - 32;
                    on[l + 0] = d * sc_n[is + 0] * q1;
                    on[l + 32] = d * sc_n[is + 2] * q2;
                    on[l + 64] = d * sc_n[is + 4] * q3;
                    on[l + 96] = d * sc_n[is + 6] * q4;
                }
            }
        } else if (fmt == FMT_IQ4_XS) {
            uint16_t dh, sh; memcpy(&dh, p, 2); memcpy(&sh, p + 2, 2);
            double d = f16_to_f64(dh);
            const uint8_t *sl = p + 4, *qs = p + 8;
            for (int ib = 0; ib < 8; ib++) {
                int ls = ((sl[ib / 2] >> (4 * (ib & 1))) & 0xf) | (((sh >> (2 * ib)) & 3) << 4);
                double dl = d * (ls - 32);
                const uint8_t *qb = qs + ib * 16;
                for (int l = 0; l < 16; l++) {
                    o[ib * 32 + l] = dl * KVALUES_IQ4NL[qb[l] & 0xf];
                    o[ib * 32 + l + 16] = dl * KVALUES_IQ4NL[qb[l] >> 4];
                }
            }
        } else if (fmt == FMT_BF16) {
            uint16_t bh; memcpy(&bh, p, 2);
            o[0] = bf16_to_f64(bh);
        }
    }
}

static void quant_q8_1(const float *x, uint8_t *out, int n) {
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

static void deq_q8_1(const uint8_t *in, double *out, int n) {
    for (int b = 0; b < n; b += 32) {
        const uint8_t *src = in + (size_t)(b / 32) * 40;
        float d; memcpy(&d, src, 4);
        for (int i = 0; i < 32; i++) out[b + i] = (double)d * (double)((const int8_t *)(src + 8))[i];
    }
}

static int sigma_col(int c) {
    static const int p[4] = { 0, 2, 1, 3 };
    return (c & ~3) + p[c & 3];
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

static void *gpu_alloc_guarded(HsaCtx *ctx, size_t payload_bytes, size_t guard_bytes) {
    uint8_t *p = (uint8_t *)gpu_alloc(ctx, payload_bytes + guard_bytes);
    memset(p + payload_bytes, GUARD_BYTE, guard_bytes);
    return p;
}

static void check_guard(const char *tag, const void *buf, size_t payload_bytes, size_t guard_bytes) {
    const uint8_t *g = (const uint8_t *)buf + payload_bytes;
    for (size_t i = 0; i < guard_bytes; i++) {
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
    if (ki.priv != 0) { fprintf(stderr, "FAIL: %s has nonzero private spill size %u\n", name, ki.priv); exit(1); }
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

typedef struct {
    double max_err;
    double rms_rel;       // ||got - ref||_2 / ||ref||_2
    double max_abs_sum_r; // max_i |got_i - ref_i| / sum_k |x_k w_k|
    size_t bad;
} ErrStats;

static ErrStats eval_err(const float *got, const double *ref, const double *abs_sum, size_t n, double rms_lim, double abs_sum_lim, double atol) {
    ErrStats st = { 0 };
    double sum_e2 = 0.0, sum_r2 = 0.0;
    for (size_t i = 0; i < n; i++) {
        if (!isfinite(got[i])) { st.bad++; continue; }
        double e = fabs((double)got[i] - ref[i]);
        sum_e2 += e * e;
        sum_r2 += ref[i] * ref[i];
        if (e > st.max_err) st.max_err = e;
        double b = abs_sum ? abs_sum[i] : fabs(ref[i]);
        if (b > 1e-12 && e / b > st.max_abs_sum_r) st.max_abs_sum_r = e / b;
        if (e > atol + abs_sum_lim * b) st.bad++;
    }
    st.rms_rel = sum_r2 > 0.0 ? sqrt(sum_e2 / sum_r2) : sqrt(sum_e2);
    if (st.rms_rel > rms_lim) st.bad++;
    return st;
}

static void require_pass(const char *tag, ErrStats st, size_t n) {
    if (st.bad) {
        fprintf(stderr, "FAIL %-48s n=%-7zu rms_rel=%.3e max_abssum_rel=%.3e max_err=%.3e bad=%zu\n",
                tag, n, st.rms_rel, st.max_abs_sum_r, st.max_err, st.bad);
        exit(1);
    }
    printf("PASS %-48s n=%-7zu rms_rel=%.3e max_abssum_rel=%.3e max_err=%.3e\n",
           tag, n, st.rms_rel, st.max_abs_sum_r, st.max_err);
}

static void test_dense(HsaCtx *ctx, const char *name, int C, int K, int wfmt, int nsegs, const int *segN,
                       int out16, int a16, int swiglu, uint32_t grid_wg, float amp, double rms_lim, double abssum_lim) {
    KernInfo ki = get_kern(ctx, name);
    size_t x_rb = a16 ? (size_t)2 * K : (size_t)(K / 32) * 40;
    uint8_t *X = gpu_alloc(ctx, (size_t)C * x_rb);
    int rows[16];
    int n_chk = pick_spread_rows(C, rows, 16);
    double *Xd_chk = malloc((size_t)n_chk * K * sizeof(double));
    float *Xf = malloc((size_t)K * sizeof(float));
    rng_seed(0x12345678ULL ^ (uint64_t)C ^ ((uint64_t)K << 12) ^ (uint64_t)wfmt ^ (uint64_t)(amp * 1000.0f));
    int chk_idx = 0;
    for (int m = 0; m < C; m++) {
        for (int k = 0; k < K; k++) Xf[k] = rng_f(-amp, amp);
        int record = (chk_idx < n_chk && rows[chk_idx] == m);
        if (a16) {
            uint16_t *xr = (uint16_t *)(X + (size_t)m * x_rb);
            for (int k = 0; k < K; k++) {
                uint16_t h = f32_to_f16(Xf[k]);
                xr[sigma_col(k)] = h;
                if (record) Xd_chk[(size_t)chk_idx * K + k] = f16_to_f64(h);
            }
        } else {
            quant_q8_1(Xf, X + (size_t)m * x_rb, K);
            if (record) deq_q8_1(X + (size_t)m * x_rb, Xd_chk + (size_t)chk_idx * K, K);
        }
        if (record) chk_idx++;
    }

    uint8_t *W[3] = { 0 };
    void *Y[3] = { 0 };
    size_t y_pay[3] = { 0 }, y_grd[3] = { 0 };
    size_t w_rb = row_bytes(wfmt, K);
    for (int s = 0; s < nsegs; s++) {
        W[s] = gpu_alloc(ctx, (size_t)segN[s] * w_rb);
        rand_blocks(wfmt, W[s], (size_t)segN[s] * (K / blk_vals(wfmt)));
        size_t y_es = (out16 || swiglu) ? 2 : 4;
        if (swiglu && s == 1) {
            y_pay[s] = 64; y_grd[s] = 0;
            Y[s] = gpu_alloc(ctx, 64);
        } else {
            y_pay[s] = (size_t)C * segN[s] * y_es;
            y_grd[s] = (size_t)32 * segN[s] * y_es;
            if (y_grd[s] < 4096) y_grd[s] = 4096;
            Y[s] = gpu_alloc_guarded(ctx, y_pay[s], y_grd[s]);
        }
    }
    struct __attribute__((packed)) {
        uint64_t X; uint32_t C, pad;
        uint64_t W0, Y0, W1, Y1, W2, Y2;
    } ka = { (uint64_t)X, (uint32_t)C, 0, (uint64_t)W[0], (uint64_t)Y[0], (uint64_t)W[1], (uint64_t)Y[1], (uint64_t)W[2], (uint64_t)Y[2] };
    dispatch_sync(ctx, ki, grid_wg, 128, &ka, ki.karg_sz);

    double *wr = malloc((size_t)K * sizeof(double));
    if (swiglu) {
        int N = segN[0];
        char tag[128]; snprintf(tag, sizeof(tag), "%s[C=%d,amp=%.3g]", name, C, amp);
        check_guard(tag, Y[0], y_pay[0], y_grd[0]);
        double *G = calloc((size_t)n_chk * N, sizeof(double)), *U = calloc((size_t)n_chk * N, sizeof(double));
        double *Gabs = calloc((size_t)n_chk * N, sizeof(double)), *Uabs = calloc((size_t)n_chk * N, sizeof(double));
        for (int n = 0; n < N; n++) {
            dequant_row(wfmt, W[0] + (size_t)n * w_rb, wr, K);
            for (int r = 0; r < n_chk; r++) {
                double s = 0, sa = 0;
                for (int k = 0; k < K; k++) { double p = Xd_chk[(size_t)r * K + k] * wr[k]; s += p; sa += fabs(p); }
                G[(size_t)r * N + n] = s; Gabs[(size_t)r * N + n] = sa;
            }
            dequant_row(wfmt, W[1] + (size_t)n * w_rb, wr, K);
            for (int r = 0; r < n_chk; r++) {
                double s = 0, sa = 0;
                for (int k = 0; k < K; k++) { double p = Xd_chk[(size_t)r * K + k] * wr[k]; s += p; sa += fabs(p); }
                U[(size_t)r * N + n] = s; Uabs[(size_t)r * N + n] = sa;
            }
        }
        double *Href = malloc((size_t)n_chk * N * sizeof(double)), *Habs = malloc((size_t)n_chk * N * sizeof(double));
        float *Hgot = malloc((size_t)n_chk * N * sizeof(float));
        uint16_t *hy = (uint16_t *)Y[0];
        for (int r = 0; r < n_chk; r++) {
            int m = rows[r];
            for (int n = 0; n < N; n++) {
                size_t idx = (size_t)r * N + n;
                double g = G[idx], u = U[idx];
                Href[idx] = (g / (1.0 + exp(-g))) * u;
                Habs[idx] = fabs(Href[idx]) + 0.04 * (fabs(u) * Gabs[idx] + fabs(g) * Uabs[idx]);
                Hgot[idx] = (float)f16_to_f64(hy[(size_t)m * N + sigma_col(n)]);
            }
        }
        require_pass(tag, eval_err(Hgot, Href, Habs, (size_t)n_chk * N, rms_lim, abssum_lim, 0.02 * amp * amp + 1e-4), (size_t)n_chk * N);
        free(G); free(U); free(Gabs); free(Uabs); free(Href); free(Habs); free(Hgot);
    } else {
        for (int s = 0; s < nsegs; s++) {
            int N = segN[s];
            char tag[128]; snprintf(tag, sizeof(tag), "%s[C=%d,s%d,amp=%.3g]", name, C, s, amp);
            check_guard(tag, Y[s], y_pay[s], y_grd[s]);
            double *Yref = malloc((size_t)n_chk * N * sizeof(double)), *Yabs = malloc((size_t)n_chk * N * sizeof(double));
            for (int n = 0; n < N; n++) {
                dequant_row(wfmt, W[s] + (size_t)n * w_rb, wr, K);
                for (int r = 0; r < n_chk; r++) {
                    double acc = 0, ab = 0;
                    for (int k = 0; k < K; k++) { double p = Xd_chk[(size_t)r * K + k] * wr[k]; acc += p; ab += fabs(p); }
                    Yref[(size_t)r * N + n] = acc; Yabs[(size_t)r * N + n] = ab;
                }
            }
            float *Ygot = malloc((size_t)n_chk * N * sizeof(float));
            for (int r = 0; r < n_chk; r++) {
                int m = rows[r];
                if (out16) {
                    const uint16_t *y16 = (const uint16_t *)Y[s] + (size_t)m * N;
                    for (int n = 0; n < N; n++) Ygot[(size_t)r * N + n] = (float)f16_to_f64(y16[n]);
                } else {
                    memcpy(Ygot + (size_t)r * N, (const float *)Y[s] + (size_t)m * N, (size_t)N * sizeof(float));
                }
            }
            require_pass(tag, eval_err(Ygot, Yref, Yabs, (size_t)n_chk * N, rms_lim, abssum_lim, 1e-4 * amp + 1e-5), (size_t)n_chk * N);
            free(Yref); free(Yabs); free(Ygot);
        }
    }
    free(wr);
    hsa_amd_memory_pool_free(X);
    for (int s = 0; s < nsegs; s++) { hsa_amd_memory_pool_free(W[s]); hsa_amd_memory_pool_free(Y[s]); }
    free(Xd_chk); free(Xf);
}

static void test_bf16_vs_i8_pair(HsaCtx *ctx, const char *bf_name, const char *i8_name, int C, int nsegs, const int *segN, uint32_t grid_wg) {
    KernInfo k_bf = get_kern(ctx, bf_name), k_i8 = get_kern(ctx, i8_name);
    int K = 2048;
    float *X = gpu_alloc(ctx, (size_t)C * K * 4);
    rng_seed(0xBF160000ULL ^ (uint64_t)C ^ ((uint64_t)segN[0] << 12));
    for (size_t i = 0; i < (size_t)C * K; i++) X[i] = rng_f(-1.0f, 1.0f);
    uint16_t *W[2] = { 0 };
    float *Ybf[2] = { 0 }, *Yi8[2] = { 0 };
    size_t y_pay[2] = { 0 }, y_grd[2] = { 0 };
    for (int s = 0; s < nsegs; s++) {
        W[s] = gpu_alloc(ctx, (size_t)segN[s] * K * 2);
        rand_blocks(FMT_BF16, (uint8_t *)W[s], (size_t)segN[s] * K);
        y_pay[s] = (size_t)C * segN[s] * 4;
        y_grd[s] = (size_t)32 * segN[s] * 4;
        if (y_grd[s] < 4096) y_grd[s] = 4096;
        Ybf[s] = gpu_alloc_guarded(ctx, y_pay[s], y_grd[s]);
        Yi8[s] = gpu_alloc_guarded(ctx, y_pay[s], y_grd[s]);
    }
    struct __attribute__((packed)) { uint64_t X; uint32_t C, pad; uint64_t W0, Y0, W1, Y1; } ka = {
        (uint64_t)X, (uint32_t)C, 0, (uint64_t)W[0], (uint64_t)Ybf[0], (uint64_t)W[1], (uint64_t)Ybf[1]
    };
    dispatch_sync(ctx, k_bf, grid_wg, 128, &ka, k_bf.karg_sz);
    ka.Y0 = (uint64_t)Yi8[0]; ka.Y1 = (uint64_t)Yi8[1];
    dispatch_sync(ctx, k_i8, grid_wg, 128, &ka, k_i8.karg_sz);

    int rows[16];
    int n_chk = pick_spread_rows(C, rows, 16);
    for (int s = 0; s < nsegs; s++) {
        int N = segN[s];
        char t1[128], t2[128];
        snprintf(t1, sizeof(t1), "%s[C=%d,s%d]", bf_name, C, s);
        snprintf(t2, sizeof(t2), "%s[C=%d,s%d]", i8_name, C, s);
        check_guard(t1, Ybf[s], y_pay[s], y_grd[s]);
        check_guard(t2, Yi8[s], y_pay[s], y_grd[s]);
        double *Yref = malloc((size_t)n_chk * N * sizeof(double)), *Yabs = malloc((size_t)n_chk * N * sizeof(double));
        float *Gbf = malloc((size_t)n_chk * N * 4), *Gi8 = malloc((size_t)n_chk * N * 4);
        for (int n = 0; n < N; n++) {
            for (int r = 0; r < n_chk; r++) {
                int m = rows[r];
                double acc = 0, ab = 0;
                for (int k = 0; k < K; k++) { double p = (double)X[(size_t)m * K + k] * bf16_to_f64(W[s][(size_t)n * K + k]); acc += p; ab += fabs(p); }
                Yref[(size_t)r * N + n] = acc; Yabs[(size_t)r * N + n] = ab;
            }
        }
        for (int r = 0; r < n_chk; r++) {
            int m = rows[r];
            memcpy(Gbf + (size_t)r * N, Ybf[s] + (size_t)m * N, (size_t)N * 4);
            memcpy(Gi8 + (size_t)r * N, Yi8[s] + (size_t)m * N, (size_t)N * 4);
        }
        require_pass(t1, eval_err(Gbf, Yref, Yabs, (size_t)n_chk * N, 1e-4, 1e-4, 1e-4), (size_t)n_chk * N);
        require_pass(t2, eval_err(Gi8, Yref, Yabs, (size_t)n_chk * N, 1.5e-2, 2e-3, 1e-2), (size_t)n_chk * N);
        free(Yref); free(Yabs); free(Gbf); free(Gi8);
    }
    hsa_amd_memory_pool_free(X);
    for (int s = 0; s < nsegs; s++) { hsa_amd_memory_pool_free(W[s]); hsa_amd_memory_pool_free(Ybf[s]); hsa_amd_memory_pool_free(Yi8[s]); }
}

static void test_hc_upmix(HsaCtx *ctx, int C) {
    KernInfo ki = get_kern(ctx, "pf_gemm_hc_upmix_c2048");
    int K = 256, N = 2048;
    size_t x_rb = (K / 32) * 40, w_rb = row_bytes(FMT_Q8_0, K);
    size_t y_pay = (size_t)C * N * 4, y_grd = (size_t)32 * N * 4;
    size_t cq_pay = (size_t)C * (N / 32) * 40, cq_grd = (size_t)32 * (N / 32) * 40;
    uint8_t *X = gpu_alloc(ctx, (size_t)C * x_rb), *W = gpu_alloc(ctx, (size_t)4 * N * w_rb);
    float *Y = gpu_alloc_guarded(ctx, y_pay, y_grd);
    float *RES = gpu_alloc(ctx, (size_t)C * 4 * N * 4);
    float *RSTD = gpu_alloc(ctx, (size_t)C * 4 * 4), *NW = gpu_alloc(ctx, (size_t)4 * N * 4);
    uint8_t *CQ8 = gpu_alloc_guarded(ctx, cq_pay, cq_grd);

    int rows[16];
    int n_chk = pick_spread_rows(C, rows, 16);
    rng_seed(0xCAFEBABEULL ^ (uint64_t)C);
    float *Xf = malloc((size_t)K * 4);
    double *Xd_chk = malloc((size_t)n_chk * K * sizeof(double));
    int chk_idx = 0;
    for (int m = 0; m < C; m++) {
        for (int k = 0; k < K; k++) Xf[k] = rng_f(-1.0f, 1.0f);
        quant_q8_1(Xf, X + (size_t)m * x_rb, K);
        if (chk_idx < n_chk && rows[chk_idx] == m) {
            deq_q8_1(X + (size_t)m * x_rb, Xd_chk + (size_t)chk_idx * K, K);
            chk_idx++;
        }
    }
    rand_blocks(FMT_Q8_0, W, (size_t)4 * N * (K / 32));
    for (size_t i = 0; i < (size_t)C * 4 * N; i++) RES[i] = rng_f(-1.5f, 1.5f);
    for (size_t i = 0; i < (size_t)C * 4; i++) RSTD[i] = rng_f(0.2f, 1.2f);
    for (size_t i = 0; i < (size_t)4 * N; i++) NW[i] = rng_f(0.5f, 1.5f);

    struct __attribute__((packed)) {
        uint64_t X; uint32_t C, pad;
        uint64_t W0, Y0, RES, RSTD, NW, CQ8;
    } ka = { (uint64_t)X, (uint32_t)C, 0, (uint64_t)W, (uint64_t)Y, (uint64_t)RES, (uint64_t)RSTD, (uint64_t)NW, (uint64_t)CQ8 };
    dispatch_sync(ctx, ki, 4096, 128, &ka, ki.karg_sz);

    char t1[128], t2[128];
    snprintf(t1, sizeof(t1), "pf_gemm_hc_upmix_c2048[C=%d,cur]", C);
    snprintf(t2, sizeof(t2), "pf_gemm_hc_upmix_c2048[C=%d,cq8]", C);
    check_guard(t1, Y, y_pay, y_grd);
    check_guard(t2, CQ8, cq_pay, cq_grd);

    double *Yref = malloc((size_t)n_chk * N * sizeof(double)), *Yabs = malloc((size_t)n_chk * N * sizeof(double));
    double *wr = malloc((size_t)K * sizeof(double)), *gate = malloc((size_t)n_chk * 4 * N * sizeof(double));
    for (int c = 0; c < 4; c++) for (int n = 0; n < N; n++) {
        dequant_row(FMT_Q8_0, W + (size_t)(c * N + n) * w_rb, wr, K);
        for (int r = 0; r < n_chk; r++) {
            double acc = 0; for (int k = 0; k < K; k++) acc += Xd_chk[(size_t)r * K + k] * wr[k];
            gate[((size_t)r * 4 + c) * N + n] = acc;
        }
    }
    float *Ygot = malloc((size_t)n_chk * N * 4), *cq8_deq = malloc((size_t)n_chk * N * 4);
    double *tmp = malloc((size_t)N * sizeof(double));
    for (int r = 0; r < n_chk; r++) {
        int m = rows[r];
        memcpy(Ygot + (size_t)r * N, Y + (size_t)m * N, (size_t)N * 4);
        deq_q8_1(CQ8 + (size_t)m * (N / 32) * 40, tmp, N);
        for (int n = 0; n < N; n++) cq8_deq[(size_t)r * N + n] = (float)tmp[n];
        for (int n = 0; n < N; n++) {
            double s = 0, ab = 0;
            for (int c = 0; c < 4; c++) {
                double g = gate[((size_t)r * 4 + c) * N + n], sig = 1.0 / (1.0 + exp(-g));
                double xn = (double)RES[((size_t)m * 4 + c) * N + n] * (double)RSTD[m * 4 + c] * (double)NW[c * N + n];
                s += xn * sig; ab += fabs(xn);
            }
            Yref[(size_t)r * N + n] = 0.25 * s; Yabs[(size_t)r * N + n] = 0.25 * ab;
        }
    }
    require_pass(t1, eval_err(Ygot, Yref, Yabs, (size_t)n_chk * N, 1e-5, 1e-4, 1e-5), (size_t)n_chk * N);
    require_pass(t2, eval_err(cq8_deq, Yref, Yabs, (size_t)n_chk * N, 1.5e-2, 2e-2, 2e-2), (size_t)n_chk * N);

    hsa_amd_memory_pool_free(X); hsa_amd_memory_pool_free(W); hsa_amd_memory_pool_free(Y);
    hsa_amd_memory_pool_free(RES); hsa_amd_memory_pool_free(RSTD); hsa_amd_memory_pool_free(NW); hsa_amd_memory_pool_free(CQ8);
    free(Xf); free(Xd_chk); free(Yref); free(Yabs); free(wr); free(gate); free(Ygot); free(cq8_deq); free(tmp);
}

static void test_moe_h16(HsaCtx *ctx, const char *hgu_name, int gu_fmt, const char *hdn_name, int dn_fmt, int C) {
    KernInfo k_gu = get_kern(ctx, hgu_name), k_dn = get_kern(ctx, hdn_name), k_cb = get_kern(ctx, "pf_gemm_moe_combine_h");
    int K = 2048, FFN = 512, NOUT = 2048, E = 256, slots = C * 8;
    rng_seed(0x4D4F4500ULL ^ (uint64_t)C ^ (uint64_t)gu_fmt ^ ((uint64_t)dn_fmt << 8));
    uint32_t *ids = malloc((size_t)slots * 4); float *wts = malloc((size_t)slots * 4);
    for (int t = 0; t < C; t++) {
        float ws = 0;
        for (int j = 0; j < 8; j++) { ids[t * 8 + j] = (uint32_t)((t * 7 + j * 13) % E); wts[t * 8 + j] = rng_f(0.05f, 1.0f); ws += wts[t * 8 + j]; }
        for (int j = 0; j < 8; j++) wts[t * 8 + j] /= ws;
    }
    uint32_t *einfo = gpu_alloc(ctx, (size_t)E * 8), *slot_tok = gpu_alloc(ctx, (size_t)slots * 4), *tok_slot = gpu_alloc(ctx, (size_t)slots * 4);
    float *slot_w = gpu_alloc(ctx, (size_t)slots * 4);
    uint32_t cnt[256] = { 0 }, fill[256] = { 0 }, acc = 0;
    for (int i = 0; i < slots; i++) cnt[ids[i]]++;
    for (int e = 0; e < E; e++) { einfo[2 * e] = acc; einfo[2 * e + 1] = cnt[e]; acc += cnt[e]; }
    for (int t = 0; t < C; t++) for (int j = 0; j < 8; j++) {
        uint32_t e = ids[t * 8 + j], s = einfo[2 * e] + fill[e]++;
        slot_tok[s] = (uint32_t)t; slot_w[s] = wts[t * 8 + j]; tok_slot[t * 8 + j] = s;
    }

    int rows[16];
    int n_chk = pick_spread_rows(C, rows, 16);
    size_t x_rb = (K / 32) * 40, wg_rb = row_bytes(gu_fmt, K), wd_rb = row_bytes(dn_fmt, FFN);
    uint8_t *X = gpu_alloc(ctx, (size_t)C * x_rb);
    float *Xf = malloc((size_t)K * 4);
    double *Xd_chk = malloc((size_t)n_chk * K * sizeof(double));
    int chk_idx = 0;
    for (int m = 0; m < C; m++) {
        for (int k = 0; k < K; k++) Xf[k] = rng_f(-0.08f, 0.08f);
        quant_q8_1(Xf, X + (size_t)m * x_rb, K);
        if (chk_idx < n_chk && rows[chk_idx] == m) {
            deq_q8_1(X + (size_t)m * x_rb, Xd_chk + (size_t)chk_idx * K, K);
            chk_idx++;
        }
    }
    uint8_t *Wg = gpu_alloc(ctx, (size_t)E * FFN * wg_rb), *Wu = gpu_alloc(ctx, (size_t)E * FFN * wg_rb), *Wd = gpu_alloc(ctx, (size_t)E * NOUT * wd_rb);
    rand_blocks(gu_fmt, Wg, (size_t)E * FFN * (K / blk_vals(gu_fmt)));
    rand_blocks(gu_fmt, Wu, (size_t)E * FFN * (K / blk_vals(gu_fmt)));
    rand_blocks(dn_fmt, Wd, (size_t)E * NOUT * (FFN / blk_vals(dn_fmt)));
    size_t h_pay = (size_t)slots * FFN * 2, h_grd = 65536;
    size_t y_pay = (size_t)slots * NOUT * 2, y_grd = 65536;
    size_t o_pay = (size_t)C * NOUT * 4, o_grd = 65536;
    uint16_t *H = gpu_alloc_guarded(ctx, h_pay, h_grd);
    uint16_t *Ypair = gpu_alloc_guarded(ctx, y_pay, y_grd);
    float *Out = gpu_alloc_guarded(ctx, o_pay, o_grd);

    struct __attribute__((packed)) { uint64_t X; uint32_t C, pad; uint64_t Wg, Wu, H, einfo, slot_tok; } ka_gu = {
        (uint64_t)X, (uint32_t)C, 0, (uint64_t)Wg, (uint64_t)Wu, (uint64_t)H, (uint64_t)einfo, (uint64_t)slot_tok
    };
    dispatch_sync(ctx, k_gu, 2048, 128, &ka_gu, k_gu.karg_sz);
    struct __attribute__((packed)) { uint64_t H; uint32_t C, pad; uint64_t Wd, Ypair, einfo, slot_w; } ka_dn = {
        (uint64_t)H, (uint32_t)C, 0, (uint64_t)Wd, (uint64_t)Ypair, (uint64_t)einfo, (uint64_t)slot_w
    };
    dispatch_sync(ctx, k_dn, 4096, 128, &ka_dn, k_dn.karg_sz);
    struct __attribute__((packed)) { uint64_t out, ypair, tok_slot; } ka_cb = { (uint64_t)Out, (uint64_t)Ypair, (uint64_t)tok_slot };
    dispatch_sync(ctx, k_cb, (uint32_t)C, 256, &ka_cb, k_cb.karg_sz);

    char tag[128]; snprintf(tag, sizeof(tag), "%s+%s[C=%d]", hgu_name, hdn_name, C);
    check_guard(tag, H, h_pay, h_grd);
    check_guard(tag, Ypair, y_pay, y_grd);
    check_guard(tag, Out, o_pay, o_grd);

    double *OutRef = calloc((size_t)n_chk * NOUT, sizeof(double)), *OutAbs = calloc((size_t)n_chk * NOUT, sizeof(double));
    float *OutGot = malloc((size_t)n_chk * NOUT * 4);
    double *wg_r = malloc((size_t)K * sizeof(double)), *wu_r = malloc((size_t)K * sizeof(double)), *wd_r = malloc((size_t)FFN * sizeof(double)), *h_row = malloc((size_t)FFN * sizeof(double));
    for (int r = 0; r < n_chk; r++) {
        int t = rows[r];
        memcpy(OutGot + (size_t)r * NOUT, Out + (size_t)t * NOUT, (size_t)NOUT * 4);
        for (int j = 0; j < 8; j++) {
            int e = (int)ids[t * 8 + j]; double rw = wts[t * 8 + j];
            for (int f = 0; f < FFN; f++) {
                dequant_row(gu_fmt, Wg + ((size_t)e * FFN + f) * wg_rb, wg_r, K);
                dequant_row(gu_fmt, Wu + ((size_t)e * FFN + f) * wg_rb, wu_r, K);
                double g = 0, u = 0;
                for (int k = 0; k < K; k++) { g += Xd_chk[(size_t)r * K + k] * wg_r[k]; u += Xd_chk[(size_t)r * K + k] * wu_r[k]; }
                h_row[f] = (g / (1.0 + exp(-g))) * u;
            }
            for (int n = 0; n < NOUT; n++) {
                dequant_row(dn_fmt, Wd + ((size_t)e * NOUT + n) * wd_rb, wd_r, FFN);
                double d = 0, da = 0;
                for (int f = 0; f < FFN; f++) { double p = h_row[f] * wd_r[f]; d += p; da += fabs(p); }
                OutRef[(size_t)r * NOUT + n] += d * rw;
                OutAbs[(size_t)r * NOUT + n] += da * rw + fabs(d * rw);
            }
        }
    }
    // Tight MoE tolerance (~3-5x measured rms_rel 3.5e-4..9.0e-4)
    require_pass(tag, eval_err(OutGot, OutRef, OutAbs, (size_t)n_chk * NOUT, 3.0e-3, 3.0e-3, 1e-2), (size_t)n_chk * NOUT);

    // For C=8192, also plant a single error in the LAST checked token (token 8191) and prove the checker rejects it!
    if (C == 8192) {
        OutGot[(size_t)(n_chk - 1) * NOUT + (NOUT - 1)] += 5.0f;
        ErrStats st_late = eval_err(OutGot, OutRef, OutAbs, (size_t)n_chk * NOUT, 3.0e-3, 3.0e-3, 1e-2);
        if (st_late.bad == 0) {
            fprintf(stderr, "FAIL: planted late-row error at MoE token 8191 unexpectedly PASSED!\n");
            exit(1);
        }
        printf("PASS planted_late_row_moe_c8192_rejected        row=%d rms_rel=%.3e bad=%zu (expected reject)\n",
               rows[n_chk - 1], st_late.rms_rel, st_late.bad);
    }

    hsa_amd_memory_pool_free(einfo); hsa_amd_memory_pool_free(slot_tok); hsa_amd_memory_pool_free(slot_w);
    hsa_amd_memory_pool_free(tok_slot); hsa_amd_memory_pool_free(X); hsa_amd_memory_pool_free(Wg);
    hsa_amd_memory_pool_free(Wu); hsa_amd_memory_pool_free(Wd); hsa_amd_memory_pool_free(H);
    hsa_amd_memory_pool_free(Ypair); hsa_amd_memory_pool_free(Out);
    free(ids); free(wts); free(Xf); free(Xd_chk); free(OutRef); free(OutAbs); free(OutGot); free(wg_r); free(wu_r); free(wd_r); free(h_row);
}

static void test_planted_mutants(HsaCtx *ctx) {
    // 1. Deliberately dispatch Q4_0 pf_gemm_h16_out_c2048 against native Q8_0 weights: MUST FAIL!
    int C = 2011, K = 4096, N = 2048;
    KernInfo wrong = get_kern(ctx, "pf_gemm_h16_out_c2048");
    KernInfo right = get_kern(ctx, "pf_gemm_h16_out_q8_c2048");
    uint8_t *X = gpu_alloc(ctx, (size_t)C * (K / 32) * 40);
    uint8_t *W = gpu_alloc(ctx, (size_t)N * row_bytes(FMT_Q8_0, K));
    float *Y = gpu_alloc_guarded(ctx, (size_t)C * N * 4, (size_t)32 * N * 4);
    int rows[16]; int n_chk = pick_spread_rows(C, rows, 16);
    float *Xf = malloc((size_t)K * 4); double *Xd_chk = malloc((size_t)n_chk * K * sizeof(double));
    rng_seed(0xBAD0F00DULL);
    int chk_idx = 0;
    for (int m = 0; m < C; m++) {
        for (int k = 0; k < K; k++) Xf[k] = rng_f(-1.0f, 1.0f);
        quant_q8_1(Xf, X + (size_t)m * (K / 32) * 40, K);
        if (chk_idx < n_chk && rows[chk_idx] == m) {
            deq_q8_1(X + (size_t)m * (K / 32) * 40, Xd_chk + (size_t)chk_idx * K, K);
            chk_idx++;
        }
    }
    rand_blocks(FMT_Q8_0, W, (size_t)N * (K / 32));
    struct __attribute__((packed)) { uint64_t X; uint32_t C, pad; uint64_t W0, Y0; } ka = { (uint64_t)X, (uint32_t)C, 0, (uint64_t)W, (uint64_t)Y };
    double *Yref = malloc((size_t)n_chk * N * sizeof(double)), *Yabs = malloc((size_t)n_chk * N * sizeof(double)), *wr = malloc((size_t)K * sizeof(double));
    for (int n = 0; n < N; n++) {
        dequant_row(FMT_Q8_0, W + (size_t)n * row_bytes(FMT_Q8_0, K), wr, K);
        for (int r = 0; r < n_chk; r++) {
            double acc = 0, ab = 0;
            for (int k = 0; k < K; k++) { double p = Xd_chk[(size_t)r * K + k] * wr[k]; acc += p; ab += fabs(p); }
            Yref[(size_t)r * N + n] = acc; Yabs[(size_t)r * N + n] = ab;
        }
    }
    float *Ygot = malloc((size_t)n_chk * N * 4);
    dispatch_sync(ctx, wrong, 256, 128, &ka, wrong.karg_sz);
    for (int r = 0; r < n_chk; r++) memcpy(Ygot + (size_t)r * N, Y + (size_t)rows[r] * N, (size_t)N * 4);
    ErrStats st_wrong = eval_err(Ygot, Yref, Yabs, (size_t)n_chk * N, 5e-3, 1e-3, 1e-3);
    if (st_wrong.bad == 0) {
        fprintf(stderr, "FAIL: planted wrong kernel (Q4_0 kernel on Q8_0 weights) unexpectedly PASSED!\n");
        exit(1);
    }
    printf("PASS planted_wrong_kernel_rejected              rms_rel=%.3e bad=%zu/%zu (expected reject)\n",
           st_wrong.rms_rel, st_wrong.bad, (size_t)n_chk * N);

    // 2. Dispatch the RIGHT kernel at C=2011, corrupt ONE value in the LAST row (2010): MUST FAIL!
    dispatch_sync(ctx, right, 256, 128, &ka, right.karg_sz);
    check_guard("planted_late_row_dense", Y, (size_t)C * N * 4, (size_t)32 * N * 4);
    for (int r = 0; r < n_chk; r++) memcpy(Ygot + (size_t)r * N, Y + (size_t)rows[r] * N, (size_t)N * 4);
    Ygot[(size_t)(n_chk - 1) * N + 0] += 2.0f;
    ErrStats st_late = eval_err(Ygot, Yref, Yabs, (size_t)n_chk * N, 5e-3, 1e-3, 1e-3);
    if (st_late.bad == 0) {
        fprintf(stderr, "FAIL: planted late-row error at dense row 2010 unexpectedly PASSED!\n");
        exit(1);
    }
    printf("PASS planted_late_row_dense_c2011_rejected      row=%d rms_rel=%.3e bad=%zu (expected reject)\n",
           rows[n_chk - 1], st_late.rms_rel, st_late.bad);

    hsa_amd_memory_pool_free(X); hsa_amd_memory_pool_free(W); hsa_amd_memory_pool_free(Y);
    free(Xf); free(Xd_chk); free(Yref); free(Yabs); free(wr); free(Ygot);
}

int main(int argc, char **argv) {
    setvbuf(stdout, NULL, _IONBF, 0);
    if (argc < 2) { fprintf(stderr, "Usage: %s <wave1a_gfx1151.hsaco>\n", argv[0]); return 2; }
    HsaCtx ctx;
    hsa_ctx_init(&ctx, argv[1]);
    printf("=== WAVE 1A GFX1151 DIRECT-ROCr HSA PARITY (25 KERNELS, C=2048 & C=2011, C=8192 MoE, OOB GUARDS, PLANTED MUTANTS) ===\n");

    int n_gdn[] = { 12288 }, n_qsa[] = { 8192, 512, 512 }, n_out[] = { 2048 }, n_shgu[] = { 512, 512 };
    int n_ba[] = { 64 }, n_hcdn[] = { 260 }, n_rtr[] = { 256 }, n_ple[] = { 8192, 2048 }, n_idx[] = { 512, 128 };
    const int cs[2] = { 2048, 2011 };

    // 1. Upstream Q4_0 FP16 WMMA c2048 (5 kernels, C=2048 & C=2011)
    for (int ci = 0; ci < 2; ci++) {
        int C = cs[ci];
        test_dense(&ctx, "pf_gemm_h16o_gdn_in_c2048",   C, 2048, FMT_Q4_0, 1, n_gdn,  1, 0, 0, 1536, 1.0f, 5e-3, 1e-3);
        test_dense(&ctx, "pf_gemm_h16_qsa_in_c2048",    C, 2048, FMT_Q4_0, 3, n_qsa,  0, 0, 0, 1152, 1.0f, 5e-3, 1e-3);
        test_dense(&ctx, "pf_gemm_h16_out_c2048",       C, 4096, FMT_Q4_0, 1, n_out,  0, 0, 0, 256,  1.0f, 5e-3, 1e-3);
        test_dense(&ctx, "pf_gemm_h16_shexp_gu_c2048",  C, 2048, FMT_Q4_0, 2, n_shgu, 0, 0, 1, 128,  1.0f, 1e-2, 5e-3);
        test_dense(&ctx, "pf_gemm_h16a_shexp_dn_c2048", C, 512,  FMT_Q4_0, 1, n_out,  0, 1, 0, 256,  1.0f, 5e-3, 1e-3);
    }

    // 2. Native Q8_0 FP16 WMMA c2048 (5 kernels, C=2048 & C=2011) + small (0.004) & large (32.0) amplitudes
    for (int ci = 0; ci < 2; ci++) {
        int C = cs[ci];
        test_dense(&ctx, "pf_gemm_h16o_gdn_in_q8_c2048",   C, 2048, FMT_Q8_0, 1, n_gdn,  1, 0, 0, 1536, 1.0f, 5e-3, 1e-3);
        test_dense(&ctx, "pf_gemm_h16_qsa_in_q8_c2048",    C, 2048, FMT_Q8_0, 3, n_qsa,  0, 0, 0, 1152, 1.0f, 5e-3, 1e-3);
        test_dense(&ctx, "pf_gemm_h16_out_q8_c2048",       C, 4096, FMT_Q8_0, 1, n_out,  0, 0, 0, 256,  1.0f, 5e-3, 1e-3);
        test_dense(&ctx, "pf_gemm_h16_shexp_gu_q8_c2048",  C, 2048, FMT_Q8_0, 2, n_shgu, 0, 0, 1, 128,  1.0f, 1e-2, 5e-3);
        test_dense(&ctx, "pf_gemm_h16a_shexp_dn_q8_c2048", C, 512,  FMT_Q8_0, 1, n_out,  0, 1, 0, 256,  1.0f, 5e-3, 1e-3);
    }
    test_dense(&ctx, "pf_gemm_h16_out_q8_c2048", 2011, 4096, FMT_Q8_0, 1, n_out, 0, 0, 0, 256, 0.004f, 5e-2, 5e-3);
    test_dense(&ctx, "pf_gemm_h16_out_q8_c2048", 2011, 4096, FMT_Q8_0, 1, n_out, 0, 0, 0, 256, 32.0f,  5e-3, 1e-3);

    // 3. Q8_0 ba / hc_dn / hc_upmix c2048 (3 kernels, C=2048 & C=2011)
    for (int ci = 0; ci < 2; ci++) {
        int C = cs[ci];
        test_dense(&ctx, "pf_gemm_ba_c2048",    C, 2048, FMT_Q8_0, 1, n_ba,   0, 0, 0, 32,  1.0f, 1e-5, 1e-5);
        test_dense(&ctx, "pf_gemm_hc_dn_c2048", C, 8192, FMT_Q8_0, 1, n_hcdn, 0, 0, 0, 640, 1.0f, 1e-5, 1e-5);
        test_hc_upmix(&ctx, C);
    }

    // 4. BF16 vs INT8 WMMA c2048 side-by-side on identical inputs (6 kernels, C=2048 & C=2011)
    for (int ci = 0; ci < 2; ci++) {
        int C = cs[ci];
        test_bf16_vs_i8_pair(&ctx, "pf_gemm_bf16_router_c2048",  "pf_gemm_i8_router_c2048",  C, 1, n_rtr, 256);
        test_bf16_vs_i8_pair(&ctx, "pf_gemm_bf16_ple_c2048",     "pf_gemm_i8_ple_c2048",     C, 2, n_ple, 10240);
        test_bf16_vs_i8_pair(&ctx, "pf_gemm_bf16_indexer_c2048", "pf_gemm_i8_indexer_c2048", C, 2, n_idx, 640);
    }

    // 5. MoE FP16 WMMA c2048 + combine_h (6 kernels, C=19 and C=8192 with spread tokens incl. 0 & 8191)
    test_moe_h16(&ctx, "pf_gemm_moe_hgu_iq4xs_c2048", FMT_IQ4_XS, "pf_gemm_moe_hdn_q5k_y16_c2048", FMT_Q5_K, 19);
    test_moe_h16(&ctx, "pf_gemm_moe_hgu_q4k_c2048",   FMT_Q4_K,   "pf_gemm_moe_hdn_q6k_y16_c2048", FMT_Q6_K, 19);
    test_moe_h16(&ctx, "pf_gemm_moe_hgu_q5k_c2048",   FMT_Q5_K,   "pf_gemm_moe_hdn_q5k_y16_c2048", FMT_Q5_K, 19);
    test_moe_h16(&ctx, "pf_gemm_moe_hgu_q4k_c2048",   FMT_Q4_K,   "pf_gemm_moe_hdn_q5k_y16_c2048", FMT_Q5_K, 8192);

    // 6. Mandatory planted negative checks (wrong kernel + late-row single-element tamper)
    test_planted_mutants(&ctx);

    printf("ALL 25 WAVE 1A GFX1151 KERNELS (C=2048/2011, C=8192 MoE, OOB GUARDS, PLANTED MUTANTS) PASSED!\n");
    hsa_shut_down();
    return 0;
}
