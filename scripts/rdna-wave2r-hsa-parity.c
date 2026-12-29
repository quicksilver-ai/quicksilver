// SPDX-License-Identifier: Apache-2.0
// Comprehensive live Strix Halo (gfx1151) direct-ROCr HSA parity, B=1==B=b batch invariance,
// OOB output guard, planted-mutant, and A B B A timing runner for all 9 kept Wave 2D-2S assembly kernels:
//   rdna_attn (2):      k_qsa_score (nrows=1,9,512), k_qsa_attn_pf_i8_kv16 (dense + sparse crossing 2048)
//   rdna_matmul (4):    k_gemv_bf16_b4_fast, k_gemv_q5k_b4, k_lmhead_q4_0_b4_r128, k_gemv_q8_b4_fast
//   rdna_moe (1):       k_router_dedup_b8 (B=1..8 with ties & repeated experts)
//   rdna_recurrent (2): k_dec_hc_norm, k_delta128_b4_fast (all 4 checkpoints)
#include "rdna-hsa-parity-common.h"

static void rand_f32(float *p, size_t n, float lo, float hi) {
    for (size_t i = 0; i < n; i++) p[i] = rng_f(lo, hi);
}
static void rand_f16(uint16_t *p, size_t n, float lo, float hi) {
    for (size_t i = 0; i < n; i++) p[i] = f32_to_f16(rng_f(lo, hi));
}
static void rand_bf16(uint16_t *p, size_t n) {
    for (size_t i = 0; i < n; i++) {
        float v = rng_f(-0.35f, 0.35f);
        uint32_t u; memcpy(&u, &v, 4);
        p[i] = (uint16_t)((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
    }
}
static void rand_q4_0(uint8_t *p, size_t nblk) {
    for (size_t b = 0; b < nblk; b++) {
        uint8_t *q = p + b * 18;
        uint16_t d = f32_to_f16(rng_f(0.005f, 0.05f));
        memcpy(q, &d, 2);
        for (int i = 2; i < 18; i++) q[i] = (uint8_t)rng_u32();
    }
}
static void rand_q8_0(uint8_t *p, size_t nblk) {
    for (size_t b = 0; b < nblk; b++) {
        uint8_t *q = p + b * 34;
        uint16_t d = f32_to_f16(rng_f(0.005f, 0.05f));
        memcpy(q, &d, 2);
        for (int i = 2; i < 34; i++) q[i] = (uint8_t)(int8_t)((int)(rng_u32() % 255u) - 127);
    }
}
static void rand_q5k(uint8_t *p, size_t nblk) {
    for (size_t b = 0; b < nblk; b++) {
        uint8_t *q = p + b * 176;
        uint16_t d = f32_to_f16(rng_f(0.005f, 0.04f)), dm = f32_to_f16(rng_f(0.002f, 0.02f));
        memcpy(q, &d, 2); memcpy(q + 2, &dm, 2);
        for (int i = 4; i < 176; i++) q[i] = (uint8_t)rng_u32();
    }
}
static void deq_q4_0_row(const uint8_t *w, double *out, int K) {
    for (int b = 0; b < K / 32; b++) {
        const uint8_t *q = w + (size_t)b * 18;
        uint16_t dh; memcpy(&dh, q, 2);
        double d = f16_to_f64(dh);
        for (int j = 0; j < 16; j++) {
            uint8_t byte = q[2 + j];
            out[b * 32 + j]      = d * (double)((int)(byte & 0xFu) - 8);
            out[b * 32 + j + 16] = d * (double)((int)(byte >> 4) - 8);
        }
    }
}
static void deq_q8_0_row(const uint8_t *w, double *out, int K) {
    for (int b = 0; b < K / 32; b++) {
        const uint8_t *q = w + (size_t)b * 34;
        uint16_t dh; memcpy(&dh, q, 2);
        double d = f16_to_f64(dh);
        for (int j = 0; j < 32; j++) out[b * 32 + j] = d * (double)(int8_t)q[2 + j];
    }
}

// Returns 1 on pass, 0 on fail. Fails if ANY element is non-finite OR max_abs > max_abs_tol OR rms_rel > max_rel_tol.
static int eval_f32_close(
    const float *got, const float *ref, size_t n,
    float max_abs_tol, float max_rel_tol,
    double *out_max_abs, double *out_rms_rel, size_t *out_bit_diff, size_t *out_nonfin_idx
) {
    double s_err2 = 0.0, s_ref2 = 0.0, max_abs = 0.0;
    size_t bit_diff = 0;
    *out_nonfin_idx = n;
    for (size_t i = 0; i < n; i++) {
        if (!isfinite(got[i]) || !isfinite(ref[i])) {
            *out_nonfin_idx = i;
            *out_max_abs = INFINITY;
            *out_rms_rel = INFINITY;
            *out_bit_diff = bit_diff;
            return 0;
        }
        uint32_t ua, ub; memcpy(&ua, &got[i], 4); memcpy(&ub, &ref[i], 4);
        if (ua != ub) bit_diff++;
        double d = (double)got[i] - (double)ref[i];
        if (fabs(d) > max_abs) max_abs = fabs(d);
        s_err2 += d * d;
        s_ref2 += (double)ref[i] * (double)ref[i];
    }
    double rms_rel = (s_ref2 > 0.0) ? sqrt(s_err2 / s_ref2) : sqrt(s_err2);
    *out_max_abs = max_abs;
    *out_rms_rel = rms_rel;
    *out_bit_diff = bit_diff;
    return !(max_abs > (double)max_abs_tol || rms_rel > (double)max_rel_tol);
}

static void check_f32_close(const char *tag, const float *got, const float *ref, size_t n, float max_abs_tol, float max_rel_tol) {
    double max_abs = 0.0, rms_rel = 0.0;
    size_t bit_diff = 0, nonfin = n;
    if (!eval_f32_close(got, ref, n, max_abs_tol, max_rel_tol, &max_abs, &rms_rel, &bit_diff, &nonfin)) {
        if (nonfin < n) {
            fprintf(stderr, "FAIL %-48s non-finite at idx=%zu (got=%g ref=%g)\n", tag, nonfin, got[nonfin], ref[nonfin]);
        } else {
            fprintf(stderr, "FAIL %-48s max_abs=%.3e rms_rel=%.3e (tol %.2e || %.2e)\n",
                    tag, max_abs, rms_rel, max_abs_tol, max_rel_tol);
        }
        exit(1);
    }
    printf("PASS %-48s max_abs=%.2e rms_rel=%.2e bit_diff=%zu/%zu\n", tag, max_abs, rms_rel, bit_diff, n);
}

static void test_check_f32_close_mutant(void) {
    enum { N = 4096 };
    float ref[N], got[N];
    for (int i = 0; i < N; i++) { ref[i] = 1.0f; got[i] = 1.0f; }
    double ma = 0.0, rr = 0.0; size_t bd = 0, nf = N;
    if (!eval_f32_close(got, ref, N, 1e-4f, 1e-4f, &ma, &rr, &bd, &nf)) {
        fprintf(stderr, "FAIL check_f32_close self-test: clean input rejected\n");
        exit(1);
    }
    // Plant 1 bad element among 4096 matching elements: rms_rel (~7.8e-3) is far below 1e-1,
    // so an `&&` check would silently pass, while `||` MUST reject on max_abs (0.5 > 1e-3).
    got[1234] = 1.5f;
    if (eval_f32_close(got, ref, N, 1e-3f, 1e-1f, &ma, &rr, &bd, &nf)) {
        fprintf(stderr, "FAIL check_f32_close self-test: planted single-element mutant was NOT rejected\n");
        exit(1);
    }
    printf("PASS %-48s rejected 1-bad-elem mutant (max_abs=%.2e rms_rel=%.2e)\n", "check_f32_close self-test (||)", ma, rr);
}

static void check_q8_close(const char *tag, const uint8_t *got, const uint8_t *ref, size_t n_blocks, int max_q_diff, float max_d_rel) {
    int worst_q = 0;
    double worst_d = 0.0;
    size_t bit_diff = 0;
    for (size_t b = 0; b < n_blocks; b++) {
        const uint8_t *ga = got + b * 40, *rb = ref + b * 40;
        if (memcmp(ga, rb, 40) != 0) bit_diff++;
        float dg, dr; memcpy(&dg, ga, 4); memcpy(&dr, rb, 4);
        double rel = (fabs(dr) > 1e-12) ? fabs((double)dg - (double)dr) / fabs(dr) : fabs((double)dg - (double)dr);
        if (rel > worst_d) worst_d = rel;
        for (int i = 0; i < 32; i++) {
            int dq = abs((int)(int8_t)ga[8 + i] - (int)(int8_t)rb[8 + i]);
            if (dq > worst_q) worst_q = dq;
        }
    }
    if (worst_q > max_q_diff || worst_d > max_d_rel) {
        fprintf(stderr, "FAIL %-48s worst_q=%d worst_d_rel=%.3e\n", tag, worst_q, worst_d);
        exit(1);
    }
    printf("PASS %-48s worst_q=%d worst_d_rel=%.2e blk_diff=%zu/%zu\n", tag, worst_q, worst_d, bit_diff, n_blocks);
}

static void check_bit_exact(const char *tag, const void *a, const void *b, size_t nbytes) {
    if (memcmp(a, b, nbytes) != 0) {
        fprintf(stderr, "FAIL %-48s 0-ULP MISMATCH (%zu B)\n", tag, nbytes);
        exit(1);
    }
    printf("PASS %-48s 0-ULP bit_exact (%zu B)\n", tag, nbytes);
}

static void print_abba(const char *name, double a1, double b1, double b2, double a2, int calls_per_round) {
    double ma = 0.5 * (a1 + a2), mb = 0.5 * (b1 + b2);
    double save_us = (ma - mb) * calls_per_round;
    printf("  ABBA %-42s ref=%7.2fus new=%7.2fus speedup=%5.2fx est_round=%+7.1fus (x%d, single-kernel microbench)\n",
           name, ma, mb, (mb > 0.0 ? ma / mb : 0.0), -save_us, calls_per_round);
}

// ── 1. k_qsa_score batched nrows=9 and nrows=512 vs 1-row-at-a-time flat reference ──
static void test_qsa_score_batched(HsaCtx *ctx) {
    KernInfo k = get_kern(ctx, "k_qsa_score");
    const size_t grd = 4096;
    const uint32_t pos0 = 2400; // > 2048 so nv_max = (pos0+nrows)/4 > 512
    const uint32_t max_rows = 512, stride = 1024;
    const uint32_t max_nv = (pos0 + max_rows) / 4; // 728 blocks
    rng_seed(0x51534153ULL);
    float *iq = gpu_alloc(ctx, (size_t)max_rows * 512 * 4);
    uint16_t *ip = gpu_alloc(ctx, (size_t)max_nv * 128 * 2);
    rand_f32(iq, (size_t)max_rows * 512, -1.0f, 1.0f);
    rand_f16(ip, (size_t)max_nv * 128, -1.0f, 1.0f);

    float *sc_got = gpu_alloc_guarded(ctx, (size_t)max_rows * stride * 4, grd);
    float *sc_ref = gpu_alloc(ctx, (size_t)max_rows * stride * 4);

    const uint32_t test_ns[2] = { 9, 512 };
    for (int ti = 0; ti < 2; ti++) {
        uint32_t nrows = test_ns[ti];
        uint32_t nv_max = (pos0 + nrows) / 4;
        memset(sc_got, 0, (size_t)nrows * stride * 4);
        memset(sc_ref, 0, (size_t)nrows * stride * 4);
        uint32_t col_wgs = (nv_max + 127) / 128;
        struct __attribute__((packed)) { uint64_t iq, ip, sc; uint32_t pos0, nrows, stride, nv_max; } ka = {
            (uint64_t)iq, (uint64_t)ip, (uint64_t)sc_got, pos0, nrows, stride, nv_max
        };
        dispatch_sync(ctx, k, col_wgs * 64, 128, &ka, k.karg_sz);
        check_guard("k_qsa_score batched", sc_got, (size_t)max_rows * stride * 4, grd);
        for (uint32_t r = 0; r < nrows; r++) {
            uint32_t r_nv = (pos0 + r + 1) / 4;
            struct __attribute__((packed)) { uint64_t iq, ip, sc; uint32_t pos0, nrows, stride, nv_max; } kr = {
                (uint64_t)(iq + (size_t)r * 512), (uint64_t)ip, (uint64_t)(sc_ref + (size_t)r * stride),
                pos0 + r, 1, stride, r_nv
            };
            dispatch_sync(ctx, k, (r_nv + 127) / 128, 128, &kr, k.karg_sz);
        }
        for (uint32_t r = 0; r < nrows; r++) {
            uint32_t r_nv = (pos0 + r + 1) / 4;
            if (memcmp(sc_got + (size_t)r * stride, sc_ref + (size_t)r * stride, (size_t)r_nv * 4) != 0) {
                fprintf(stderr, "FAIL k_qsa_score[nrows=%u] row=%u mismatch vs flat nrows=1\n", nrows, r);
                exit(1);
            }
        }
        char tag[64]; snprintf(tag, sizeof(tag), "k_qsa_score[nrows=%u,grid=col*64]", nrows);
        printf("PASS %-48s 0-ULP bit_exact vs flat nrows=1\n", tag);
    }
    hsa_amd_memory_pool_free(iq); hsa_amd_memory_pool_free(ip);
    hsa_amd_memory_pool_free(sc_got); hsa_amd_memory_pool_free(sc_ref);
}

// ── 2. rdna_attn: k_qsa_attn_pf_i8_kv16 ──
static void test_rdna_attn_wave2(HsaCtx *ctx) {
    const size_t grd = 4096;
    // 2c. k_qsa_attn_pf_i8_kv16 vs pf_qsa_fattn_kv16 (D3: dense N=128 + sparse crossing 2048 odd N=19 + random timing with/without split)
    {
        KernInfo k_new = get_kern(ctx, "k_qsa_attn_pf_i8_kv16");
        KernInfo k_ref = get_kern(ctx, "pf_qsa_fattn_kv16");
        const float scale = 1.0f / sqrtf(256.0f);
        rng_seed(0x50464938ULL);

        // Dense parity (N=128, pos0=0)
        {
            const uint32_t N = 128, pos0 = 0;
            float *Q = gpu_alloc(ctx, (size_t)N * 4096 * 4);
            float *G = gpu_alloc(ctx, (size_t)N * 4096 * 4);
            uint16_t *K = gpu_alloc(ctx, (size_t)N * 512 * 2);
            uint16_t *V = gpu_alloc(ctx, (size_t)N * 512 * 2);
            uint16_t *KS = gpu_alloc(ctx, (size_t)N * 1024 * 2);
            uint16_t *VS = gpu_alloc(ctx, (size_t)N * 1024 * 2);
            uint32_t *sel = gpu_alloc(ctx, (size_t)N * 1024 * 4);
            rand_f32(Q, (size_t)N * 4096, -0.5f, 0.5f);
            rand_f32(G, (size_t)N * 4096, -1.0f, 1.0f);
            rand_f16(K, (size_t)N * 512, -0.5f, 0.5f);
            rand_f16(V, (size_t)N * 512, -0.5f, 0.5f);
            float *out_n = gpu_alloc_guarded(ctx, (size_t)N * 4096 * 4, grd);
            float *out_r = gpu_alloc(ctx, (size_t)N * 4096 * 4);

            struct __attribute__((packed)) { uint64_t ks, k, v, vs, r4, r5; uint32_t fb, nb, r8, mode; } ka_sp = {
                (uint64_t)KS, (uint64_t)K, (uint64_t)V, (uint64_t)VS, 0, 0, 0, N / 4, 0, 1
            };
            dispatch_sync(ctx, k_ref, N / 4, 128, &ka_sp, k_ref.karg_sz);
            struct __attribute__((packed)) { uint64_t q, ks, vs, sel, out, g; uint32_t pos0, nr; float sc; uint32_t mode; } ka_r = {
                (uint64_t)Q, (uint64_t)KS, (uint64_t)VS, (uint64_t)sel, (uint64_t)out_r, (uint64_t)G, pos0, N, scale, 0
            };
            dispatch_sync(ctx, k_ref, ((N + 1) / 2) * 2, 128, &ka_r, k_ref.karg_sz);
            struct __attribute__((packed)) { uint64_t out, q, k, v, g, sel; uint32_t pos0, nr; float sc; uint32_t pad; } ka_n = {
                (uint64_t)out_n, (uint64_t)Q, (uint64_t)K, (uint64_t)V, (uint64_t)G, (uint64_t)sel, pos0, N, scale, 0
            };
            dispatch_sync(ctx, k_new, ((N + 1) / 2) * 2, 128, &ka_n, k_new.karg_sz);
            check_guard("k_qsa_attn_pf_i8_kv16 dense", out_n, (size_t)N * 4096 * 4, grd);
            check_f32_close("k_qsa_attn_pf_i8_kv16[dense N=128] vs fattn", out_n, out_r, (size_t)N * 4096, 5e-3f, 2e-3f);
            hsa_amd_memory_pool_free(Q); hsa_amd_memory_pool_free(G); hsa_amd_memory_pool_free(K); hsa_amd_memory_pool_free(V);
            hsa_amd_memory_pool_free(KS); hsa_amd_memory_pool_free(VS); hsa_amd_memory_pool_free(sel);
            hsa_amd_memory_pool_free(out_n); hsa_amd_memory_pool_free(out_r);
        }

        // Sparse parity crossing & past 2048 with odd N=19 (pos0=2040 -> rows 0..10 dense, rows 11..18 sparse with real sel!)
        {
            const uint32_t N = 19, pos0 = 2040;
            const uint32_t total_kv = pos0 + N;           // 2059
            const uint32_t n_kv_blks = (total_kv + 3) / 4; // 515
            const uint32_t kv_alloc_pos = n_kv_blks * 4;   // 2060
            float *Q = gpu_alloc(ctx, (size_t)N * 4096 * 4);
            float *G = gpu_alloc(ctx, (size_t)N * 4096 * 4);
            uint16_t *K = gpu_alloc(ctx, (size_t)kv_alloc_pos * 512 * 2);
            uint16_t *V = gpu_alloc(ctx, (size_t)kv_alloc_pos * 512 * 2);
            uint16_t *KS = gpu_alloc(ctx, (size_t)kv_alloc_pos * 1024 * 2);
            uint16_t *VS = gpu_alloc(ctx, (size_t)kv_alloc_pos * 1024 * 2);
            uint32_t *sel = gpu_alloc(ctx, (size_t)N * 1024 * 4);
            rand_f32(Q, (size_t)N * 4096, -0.5f, 0.5f);
            rand_f32(G, (size_t)N * 4096, -1.0f, 1.0f);
            rand_f16(K, (size_t)kv_alloc_pos * 512, -0.5f, 0.5f);
            rand_f16(V, (size_t)kv_alloc_pos * 512, -0.5f, 0.5f);
            // Populate real distinct ascending selected block IDs per sparse row (with different
            // omissions on even vs odd rows so union_build merges overlapping + disjoint subsets!).
            for (uint32_t r = 0; r < N; r++) {
                uint32_t nv = (pos0 + r + 1) / 4;
                if (nv > 512) {
                    uint32_t *row_sel = sel + (size_t)r * 1024 + 4;
                    uint32_t skip0 = (r & 1u) ? 5u : 11u;
                    uint32_t skip1 = (r & 1u) ? 200u : 350u;
                    uint32_t out_i = 0;
                    for (uint32_t b = 0; b < nv && out_i < 512; b++) {
                        if (b == skip0) continue;
                        if (nv > 513 && b == skip1) continue;
                        row_sel[out_i++] = b;
                    }
                    if (out_i != 512) { fprintf(stderr, "INTERNAL ERR sel count %u\n", out_i); exit(1); }
                }
            }
            float *out_n = gpu_alloc_guarded(ctx, (size_t)N * 4096 * 4, grd);
            float *out_r = gpu_alloc(ctx, (size_t)N * 4096 * 4);

            struct __attribute__((packed)) { uint64_t ks, k, v, vs, r4, r5; uint32_t fb, nb, r8, mode; } ka_sp = {
                (uint64_t)KS, (uint64_t)K, (uint64_t)V, (uint64_t)VS, 0, 0, 0, n_kv_blks, 0, 1
            };
            dispatch_sync(ctx, k_ref, n_kv_blks, 128, &ka_sp, k_ref.karg_sz);
            struct __attribute__((packed)) { uint64_t q, ks, vs, sel, out, g; uint32_t pos0, nr; float sc; uint32_t mode; } ka_r = {
                (uint64_t)Q, (uint64_t)KS, (uint64_t)VS, (uint64_t)sel, (uint64_t)out_r, (uint64_t)G, pos0, N, scale, 0
            };
            dispatch_sync(ctx, k_ref, ((N + 1) / 2) * 2, 128, &ka_r, k_ref.karg_sz);
            struct __attribute__((packed)) { uint64_t out, q, k, v, g, sel; uint32_t pos0, nr; float sc; uint32_t pad; } ka_n = {
                (uint64_t)out_n, (uint64_t)Q, (uint64_t)K, (uint64_t)V, (uint64_t)G, (uint64_t)sel, pos0, N, scale, 0
            };
            dispatch_sync(ctx, k_new, ((N + 1) / 2) * 2, 128, &ka_n, k_new.karg_sz);
            check_guard("k_qsa_attn_pf_i8_kv16 sparse", out_n, (size_t)N * 4096 * 4, grd);
            check_f32_close("k_qsa_attn_pf_i8_kv16[sparse pos0=2040,N=19]", out_n, out_r, (size_t)N * 4096, 5e-3f, 2e-3f);
            hsa_amd_memory_pool_free(Q); hsa_amd_memory_pool_free(G); hsa_amd_memory_pool_free(K); hsa_amd_memory_pool_free(V);
            hsa_amd_memory_pool_free(KS); hsa_amd_memory_pool_free(VS); hsa_amd_memory_pool_free(sel);
            hsa_amd_memory_pool_free(out_n); hsa_amd_memory_pool_free(out_r);
        }

        // Long-prefill timing (N=512, pos0=1024) on real random inputs: report BOTH without and with ref's mode=1 split pass!
        {
            const uint32_t N2 = 512, P0 = 1024;
            float *Q2 = gpu_alloc(ctx, (size_t)N2 * 4096 * 4);
            float *G2 = gpu_alloc(ctx, (size_t)N2 * 4096 * 4);
            uint16_t *K2 = gpu_alloc(ctx, (size_t)(P0 + N2) * 512 * 2);
            uint16_t *V2 = gpu_alloc(ctx, (size_t)(P0 + N2) * 512 * 2);
            uint16_t *KS2 = gpu_alloc(ctx, (size_t)(P0 + N2) * 1024 * 2);
            uint16_t *VS2 = gpu_alloc(ctx, (size_t)(P0 + N2) * 1024 * 2);
            uint32_t *S2 = gpu_alloc(ctx, (size_t)N2 * 1024 * 4);
            float *O2n = gpu_alloc(ctx, (size_t)N2 * 4096 * 4);
            float *O2r = gpu_alloc(ctx, (size_t)N2 * 4096 * 4);
            rand_f32(Q2, (size_t)N2 * 4096, -0.5f, 0.5f);
            rand_f32(G2, (size_t)N2 * 4096, -1.0f, 1.0f);
            rand_f16(K2, (size_t)(P0 + N2) * 512, -0.5f, 0.5f);
            rand_f16(V2, (size_t)(P0 + N2) * 512, -0.5f, 0.5f);
            struct __attribute__((packed)) { uint64_t ks, k, v, vs, r4, r5; uint32_t fb, nb, r8, mode; } ksp_all = {
                (uint64_t)KS2, (uint64_t)K2, (uint64_t)V2, (uint64_t)VS2, 0, 0, 0, (P0 + N2) / 4, 0, 1
            };
            dispatch_sync(ctx, k_ref, (P0 + N2) / 4, 128, &ksp_all, k_ref.karg_sz);
            struct __attribute__((packed)) { uint64_t ks, k, v, vs, r4, r5; uint32_t fb, nb, r8, mode; } ksp_chunk = {
                (uint64_t)KS2, (uint64_t)K2, (uint64_t)V2, (uint64_t)VS2, 0, 0, P0 / 4, N2 / 4, 0, 1
            };
            struct __attribute__((packed)) { uint64_t q, ks, vs, sel, out, g; uint32_t pos0, nr; float sc; uint32_t mode; } kr2 = {
                (uint64_t)Q2, (uint64_t)KS2, (uint64_t)VS2, (uint64_t)S2, (uint64_t)O2r, (uint64_t)G2, P0, N2, scale, 0
            };
            struct __attribute__((packed)) { uint64_t out, q, k, v, g, sel; uint32_t pos0, nr; float sc; uint32_t pad; } kn2 = {
                (uint64_t)O2n, (uint64_t)Q2, (uint64_t)K2, (uint64_t)V2, (uint64_t)G2, (uint64_t)S2, P0, N2, scale, 0
            };
            double pa1 = bench_us(ctx, k_ref, ((N2+1)/2)*2, 128, &kr2, k_ref.karg_sz, 20);
            double pb1 = bench_us(ctx, k_new, ((N2+1)/2)*2, 128, &kn2, k_new.karg_sz, 20);
            double pb2 = bench_us(ctx, k_new, ((N2+1)/2)*2, 128, &kn2, k_new.karg_sz, 20);
            double pa2 = bench_us(ctx, k_ref, ((N2+1)/2)*2, 128, &kr2, k_ref.karg_sz, 20);
            print_abba("k_qsa_attn_pf_i8_kv16 vs fattn(mode=0 only)", pa1, pb1, pb2, pa2, 10);
            double sa1 = bench_pair_us(ctx, k_ref, N2 / 4, 128, &ksp_chunk, k_ref.karg_sz, k_ref, ((N2+1)/2)*2, 128, &kr2, k_ref.karg_sz, 20);
            double sb1 = bench_us(ctx, k_new, ((N2+1)/2)*2, 128, &kn2, k_new.karg_sz, 20);
            double sb2 = bench_us(ctx, k_new, ((N2+1)/2)*2, 128, &kn2, k_new.karg_sz, 20);
            double sa2 = bench_pair_us(ctx, k_ref, N2 / 4, 128, &ksp_chunk, k_ref.karg_sz, k_ref, ((N2+1)/2)*2, 128, &kr2, k_ref.karg_sz, 20);
            print_abba("k_qsa_attn_pf_i8_kv16 vs fattn(split+mode=0)", sa1, sb1, sb2, sa2, 10);
            hsa_amd_memory_pool_free(Q2); hsa_amd_memory_pool_free(G2);
            hsa_amd_memory_pool_free(K2); hsa_amd_memory_pool_free(V2);
            hsa_amd_memory_pool_free(KS2); hsa_amd_memory_pool_free(VS2);
            hsa_amd_memory_pool_free(S2); hsa_amd_memory_pool_free(O2n); hsa_amd_memory_pool_free(O2r);
        }
    }
}

// ── 3. rdna_matmul: k_gemv_bf16_b4_fast, k_gemv_q5k_b4 ──
static void test_rdna_matmul_wave2(HsaCtx *ctx) {
    const size_t grd = 4096;
    // 3a. k_gemv_bf16_b4_fast vs k_gemv_bf16_b8_fast & qs_fusion_gemv_bf16_f32 (M=640, K=2048)
    {
        KernInfo k_b8 = get_kern(ctx, "k_gemv_bf16_b8_fast");
        KernInfo k_b4 = get_kern(ctx, "k_gemv_bf16_b4_fast");
        KernInfo k_rf = get_kern(ctx, "qs_fusion_gemv_bf16_f32");
        const uint32_t M = 640, K = 2048;
        rng_seed(0xBF16B4B8ULL);
        uint16_t *W = gpu_alloc(ctx, (size_t)M * K * 2);
        float *X = gpu_alloc(ctx, (size_t)8 * K * 4);
        rand_bf16(W, (size_t)M * K); rand_f32(X, (size_t)8 * K, -1.0f, 1.0f);
        float *y8 = gpu_alloc(ctx, (size_t)8 * M * 4);
        float *y4 = gpu_alloc_guarded(ctx, (size_t)4 * M * 4, grd);
        float *y1 = gpu_alloc(ctx, M * 4);
        float *yr = gpu_alloc(ctx, (size_t)8 * M * 4);

        struct __attribute__((packed)) { uint64_t y, w, x; uint32_t M, K, ys, xs, ntok, pad; } kb8 = {
            (uint64_t)y8, (uint64_t)W, (uint64_t)X, M, K, M * 4, K * 4, 8, 0
        };
        struct __attribute__((packed)) { uint64_t y, w, x; uint32_t M, K, ys, xs, ntok, pad; } kb4 = {
            (uint64_t)y4, (uint64_t)W, (uint64_t)X, M, K, M * 4, K * 4, 4, 0
        };
        struct __attribute__((packed)) { uint64_t y, w, x; uint32_t B, M, K, ys, xs, p0, p1, p2; } krf = {
            (uint64_t)yr, (uint64_t)W, (uint64_t)X, 8, M, K, M, K, 0, 0, 0
        };
        dispatch_sync(ctx, k_b8, M, 128, &kb8, k_b8.karg_sz);
        dispatch_sync(ctx, k_b4, M, 128, &kb4, k_b4.karg_sz);
        dispatch_sync(ctx, k_rf, M, 64, &krf, k_rf.karg_sz);
        check_guard("k_gemv_bf16_b4_fast", y4, (size_t)4 * M * 4, grd);
        check_f32_close("k_gemv_bf16_b4_fast[B=4] vs qs_fusion", y4, yr, (size_t)4 * M, 1e-4f, 1e-5f);
        check_bit_exact("k_gemv_bf16_b4_fast[B=4] == b8_fast", y4, y8, (size_t)4 * M * 4);
        kb4.y = (uint64_t)y1; kb4.ys = 0; kb4.ntok = 1;
        dispatch_sync(ctx, k_b4, M, 128, &kb4, k_b4.karg_sz);
        check_bit_exact("k_gemv_bf16_b4_fast[B=1 == B=4 row0]", y1, y4, M * 4);
        kb4.y = (uint64_t)y4; kb4.ys = M * 4; kb4.ntok = 4; kb8.ntok = 4;
        double a1 = bench_us(ctx, k_b8, M, 128, &kb8, k_b8.karg_sz, 200);
        double b1 = bench_us(ctx, k_b4, M, 128, &kb4, k_b4.karg_sz, 200);
        double b2 = bench_us(ctx, k_b4, M, 128, &kb4, k_b4.karg_sz, 200);
        double a2 = bench_us(ctx, k_b8, M, 128, &kb8, k_b8.karg_sz, 200);
        print_abba("k_gemv_bf16_b4_fast vs b8_fast (B=4)", a1, b1, b2, a2, 90);
        hsa_amd_memory_pool_free(W); hsa_amd_memory_pool_free(X);
        hsa_amd_memory_pool_free(y8); hsa_amd_memory_pool_free(y4); hsa_amd_memory_pool_free(y1); hsa_amd_memory_pool_free(yr);
    }

    // 3b. k_gemv_q5k_b4 vs 4x k_gemv_q5k (M=2048, K=4096, B=1,4)
    {
        KernInfo k_new = get_kern(ctx, "k_gemv_q5k_b4");
        KernInfo k_ref = get_kern(ctx, "k_gemv_q5k");
        const uint32_t M = 2048, K = 4096, xs = (K / 32) * 40;
        rng_seed(0x51354B34ULL);
        uint8_t *W = gpu_alloc(ctx, (size_t)M * (K / 256) * 176);
        uint8_t *X = gpu_alloc(ctx, (size_t)4 * xs);
        rand_q5k(W, (size_t)M * (K / 256));
        float xf[4096];
        for (int t = 0; t < 4; t++) { rand_f32(xf, K, -1.0f, 1.0f); quant_q8_1(xf, X + t * xs, K); }
        float *yn = gpu_alloc_guarded(ctx, (size_t)4 * M * 4, grd);
        float *y1 = gpu_alloc(ctx, M * 4);
        float *yr = gpu_alloc(ctx, (size_t)4 * M * 4);

        struct __attribute__((packed)) { uint64_t y, w, x; uint32_t M, K, ys, xs, ntok, pad; } ka = {
            (uint64_t)yn, (uint64_t)W, (uint64_t)X, M, K, M * 4, xs, 4, 0
        };
        dispatch_sync(ctx, k_new, M, 32, &ka, k_new.karg_sz);
        check_guard("k_gemv_q5k_b4", yn, (size_t)4 * M * 4, grd);
        for (int t = 0; t < 4; t++) {
            struct __attribute__((packed)) { uint64_t y, w, x; uint32_t M, K; } kr = {
                (uint64_t)(yr + (size_t)t * M), (uint64_t)W, (uint64_t)(X + (size_t)t * xs), M, K
            };
            dispatch_sync(ctx, k_ref, M, 32, &kr, k_ref.karg_sz);
        }
        check_bit_exact("k_gemv_q5k_b4[B=4] == 4x k_gemv_q5k", yn, yr, (size_t)4 * M * 4);
        ka.y = (uint64_t)y1; ka.ntok = 1;
        dispatch_sync(ctx, k_new, M, 32, &ka, k_new.karg_sz);
        check_bit_exact("k_gemv_q5k_b4[B=1 == B=4 row0]", y1, yn, M * 4);
        ka.y = (uint64_t)yn; ka.ntok = 4;
        struct __attribute__((packed)) { uint64_t y, w, x; uint32_t M, K; } kr0 = { (uint64_t)yr, (uint64_t)W, (uint64_t)X, M, K };
        double a1 = 4.0 * bench_us(ctx, k_ref, M, 32, &kr0, k_ref.karg_sz, 100);
        double b1 = bench_us(ctx, k_new, M, 32, &ka, k_new.karg_sz, 100);
        double b2 = bench_us(ctx, k_new, M, 32, &ka, k_new.karg_sz, 100);
        double a2 = 4.0 * bench_us(ctx, k_ref, M, 32, &kr0, k_ref.karg_sz, 100);
        print_abba("k_gemv_q5k_b4 vs 4x q5k (MTP)", a1, b1, b2, a2, 3);
        hsa_amd_memory_pool_free(W); hsa_amd_memory_pool_free(X);
        hsa_amd_memory_pool_free(yn); hsa_amd_memory_pool_free(y1); hsa_amd_memory_pool_free(yr);
    }

    // 3c. k_lmhead_q4_0_b4_r128 vs k_lmhead_q4_0_b8_r128 + f64 CPU ref (exact ties, non-full last chunk, B=1==B=4, OOB guards, planted mutant, ABBA at M=248320)
    {
        KernInfo k_b4 = get_kern(ctx, "k_lmhead_q4_0_b4_r128");
        KernInfo k_b8 = get_kern(ctx, "k_lmhead_q4_0_b8_r128");
        const uint32_t K = 2048, row_bytes = (K / 32) * 18, xs = (K / 32) * 40;
        // Parity on M=517 (non-full last chunk: 4 full 128-row chunks + 5 tail rows, n_chunks=5) with exact ties planted.
        {
            const uint32_t M = 517, n_ch = (M + 127) / 128;
            rng_seed(0x4C4D4834ULL);
            uint8_t *W = gpu_alloc(ctx, (size_t)M * row_bytes);
            uint8_t *X = gpu_alloc(ctx, (size_t)8 * xs);
            rand_q4_0(W, (size_t)M * (K / 32));
            // Plant exact winning ties inside chunk 0 (rows 7, 42, 113 identical) and tail chunk 4 (rows 513, 515 identical)
            // with large positive correlation to X[0] so the tie IS the argmax of its chunk!
            float xf[8][2048];
            for (int t = 0; t < 8; t++) { rand_f32(xf[t], K, -1.0f, 1.0f); quant_q8_1(xf[t], X + (size_t)t * xs, K); }
            for (int b = 0; b < (int)(K / 32); b++) {
                uint8_t *q = W + (size_t)7 * row_bytes + (size_t)b * 18;
                uint16_t d = f32_to_f16(0.5f);
                memcpy(q, &d, 2);
                const int8_t *xq = (const int8_t *)(X + (size_t)b * 40 + 8);
                for (int j = 0; j < 16; j++) {
                    uint8_t lo = (xq[j]      >= 0) ? 15u : 0u;
                    uint8_t hi = (xq[j + 16] >= 0) ? 15u : 0u;
                    q[2 + j] = (uint8_t)(lo | (hi << 4));
                }
            }
            memcpy(W + (size_t)42  * row_bytes, W + (size_t)7 * row_bytes, row_bytes);
            memcpy(W + (size_t)113 * row_bytes, W + (size_t)7 * row_bytes, row_bytes);
            memcpy(W + (size_t)513 * row_bytes, W + (size_t)7 * row_bytes, row_bytes);
            memcpy(W + (size_t)515 * row_bytes, W + (size_t)7 * row_bytes, row_bytes);

            float    *pv4 = gpu_alloc_guarded(ctx, (size_t)4 * n_ch * 4, grd);
            uint32_t *pi4 = gpu_alloc_guarded(ctx, (size_t)4 * n_ch * 4, grd);
            float    *pv1 = gpu_alloc_guarded(ctx, (size_t)4 * n_ch * 4, grd);
            uint32_t *pi1 = gpu_alloc_guarded(ctx, (size_t)4 * n_ch * 4, grd);
            float    *pv8 = gpu_alloc(ctx, (size_t)8 * n_ch * 4);
            uint32_t *pi8 = gpu_alloc(ctx, (size_t)8 * n_ch * 4);

            struct __attribute__((packed)) { uint64_t pv, pi, w, x; uint32_t M, nc, xs, pad; } ka4 = {
                (uint64_t)pv4, (uint64_t)pi4, (uint64_t)W, (uint64_t)X, M, n_ch, xs, 0
            };
            struct __attribute__((packed)) { uint64_t pv, pi, w, x; uint32_t M, nc, xs, pad; } ka8 = {
                (uint64_t)pv8, (uint64_t)pi8, (uint64_t)W, (uint64_t)X, M, n_ch, xs, 0
            };
            dispatch_sync(ctx, k_b4, n_ch, 64, &ka4, k_b4.karg_sz);
            dispatch_sync(ctx, k_b8, n_ch, 64, &ka8, k_b8.karg_sz);
            check_guard("k_lmhead_q4_0_b4_r128 pv", pv4, (size_t)4 * n_ch * 4, grd);
            check_guard("k_lmhead_q4_0_b4_r128 pi", pi4, (size_t)4 * n_ch * 4, grd);
            check_bit_exact("k_lmhead_q4_0_b4_r128[M=517,ties] pv == b8", pv4, pv8, (size_t)4 * n_ch * 4);
            check_bit_exact("k_lmhead_q4_0_b4_r128[M=517,ties] pi == b8", pi4, pi8, (size_t)4 * n_ch * 4);
            if (pi4[0] != 7u || pi4[4] != 513u) {
                fprintf(stderr, "FAIL k_lmhead_q4_0_b4_r128 planted tie did not pick lowest index: got (%u,%u), want (7,513)\n", pi4[0], pi4[4]);
                exit(1);
            }
            // CPU f64 reference (verify pv matches CPU max and chosen pi achieves that exact max value)
            float cpu_pv[4 * 5]; float chosen_cpu_v[4 * 5];
            double xd[4][2048], wd[2048];
            for (int t = 0; t < 4; t++) deq_q8_1(X + (size_t)t * xs, xd[t], K);
            for (uint32_t ch = 0; ch < n_ch; ch++) {
                uint32_t r0 = ch * 128, r1 = (r0 + 128 < M) ? (r0 + 128) : M;
                for (int t = 0; t < 4; t++) {
                    cpu_pv[t * n_ch + ch] = -INFINITY;
                    chosen_cpu_v[t * n_ch + ch] = -INFINITY;
                    if (pi4[t * n_ch + ch] < r0 || pi4[t * n_ch + ch] >= r1) {
                        fprintf(stderr, "FAIL k_lmhead_q4_0_b4_r128 pi out of chunk range: t=%d ch=%u pi=%u [%u,%u)\n",
                                t, ch, pi4[t * n_ch + ch], r0, r1);
                        exit(1);
                    }
                }
                for (uint32_t r = r0; r < r1; r++) {
                    deq_q4_0_row(W + (size_t)r * row_bytes, wd, K);
                    for (int t = 0; t < 4; t++) {
                        double acc = 0.0;
                        for (int k = 0; k < (int)K; k++) acc += wd[k] * xd[t][k];
                        float v = (float)acc;
                        if (v > cpu_pv[t * n_ch + ch]) cpu_pv[t * n_ch + ch] = v;
                        if (r == pi4[t * n_ch + ch]) chosen_cpu_v[t * n_ch + ch] = v;
                    }
                }
            }
            check_f32_close("k_lmhead_q4_0_b4_r128[M=517] pv vs CPU f64", pv4, cpu_pv, 4 * n_ch, 1e-2f, 1e-4f);
            check_f32_close("k_lmhead_q4_0_b4_r128[M=517] pi_val vs CPU max", chosen_cpu_v, cpu_pv, 4 * n_ch, 1e-3f, 1e-4f);
            // B=1 (xs=0) row 0 == B=4 row 0
            struct __attribute__((packed)) { uint64_t pv, pi, w, x; uint32_t M, nc, xs, pad; } ka1 = {
                (uint64_t)pv1, (uint64_t)pi1, (uint64_t)W, (uint64_t)X, M, n_ch, 0, 0
            };
            dispatch_sync(ctx, k_b4, n_ch, 64, &ka1, k_b4.karg_sz);
            check_guard("k_lmhead_q4_0_b4_r128[B=1] pv", pv1, (size_t)4 * n_ch * 4, grd);
            check_guard("k_lmhead_q4_0_b4_r128[B=1] pi", pi1, (size_t)4 * n_ch * 4, grd);
            check_bit_exact("k_lmhead_q4_0_b4_r128[B=1 == B=4 row0 pv]", pv1, pv4, (size_t)n_ch * 4);
            check_bit_exact("k_lmhead_q4_0_b4_r128[B=1 == B=4 row0 pi]", pi1, pi4, (size_t)n_ch * 4);
            // Planted negative mutant (flip 1 index and 1 value; comparator MUST reject)
            uint32_t bad_pi = pi4[4] ^ 1u;
            if (memcmp(&bad_pi, &pi8[4], 4) == 0) { fprintf(stderr, "FAIL lmhead planted index mutant not rejected\n"); exit(1); }
            float bad_pv[4 * 5]; memcpy(bad_pv, pv4, sizeof(bad_pv)); bad_pv[4] += 1.0f;
            double ma = 0, rr = 0; size_t bd = 0, nf = 0;
            if (eval_f32_close(bad_pv, cpu_pv, 4 * n_ch, 1e-2f, 1e-4f, &ma, &rr, &bd, &nf)) {
                fprintf(stderr, "FAIL lmhead planted value mutant not rejected\n"); exit(1);
            }
            printf("PASS %-48s rejected planted index+value mutant\n", "k_lmhead_q4_0_b4_r128 negative check");

            // 5-case winning tie suite across k_lmhead_q4_0_b1_r128, b4, and b8 (incl. adj_137_138 & edge_128_255)
            // plus drafter top-16 exact tie checks (k_df_lmhead_q4_0_b7_topk16_r128 & k_df_topk16_s2_r128).
            {
                KernInfo k_b1 = get_kern(ctx, "k_lmhead_q4_0_b1_r128");
                uint8_t *win_row = (uint8_t *)malloc(row_bytes);
                memcpy(win_row, W + (size_t)7 * row_bytes, row_bytes);
                float    *pv_b1 = gpu_alloc_guarded(ctx, (size_t)n_ch * 4, grd);
                uint32_t *pi_b1 = gpu_alloc_guarded(ctx, (size_t)n_ch * 4, grd);
                static const char *tc_names[5] = {
                    "random_no_tie", "intra_chunk_adj_137_138", "intra_chunk_edge_128_255",
                    "intra_chunk_3way_7_42_113", "cross_chunk_winner_5_509"
                };
                for (int tc = 0; tc < 5; tc++) {
                    rand_q4_0(W, (size_t)M * (K / 32));
                    if (tc == 1) {
                        memcpy(W + 137U * row_bytes, win_row, row_bytes);
                        memcpy(W + 138U * row_bytes, win_row, row_bytes);
                    } else if (tc == 2) {
                        memcpy(W + 128U * row_bytes, win_row, row_bytes);
                        memcpy(W + 255U * row_bytes, win_row, row_bytes);
                    } else if (tc == 3) {
                        memcpy(W + 7U * row_bytes, win_row, row_bytes);
                        memcpy(W + 42U * row_bytes, win_row, row_bytes);
                        memcpy(W + 113U * row_bytes, win_row, row_bytes);
                    } else if (tc == 4) {
                        memcpy(W + 5U * row_bytes, win_row, row_bytes);
                        memcpy(W + 509U * row_bytes, win_row, row_bytes);
                    }
                    struct __attribute__((packed)) { uint64_t pv, pi, w, x; uint32_t M, nc, xs, pad; } ka_b1 = {
                        (uint64_t)pv_b1, (uint64_t)pi_b1, (uint64_t)W, (uint64_t)X, M, n_ch, xs, 0
                    };
                    dispatch_sync(ctx, k_b1, n_ch, 64, &ka_b1, k_b1.karg_sz);
                    dispatch_sync(ctx, k_b4, n_ch, 64, &ka4, k_b4.karg_sz);
                    dispatch_sync(ctx, k_b8, n_ch, 64, &ka8, k_b8.karg_sz);
                    check_guard("k_lmhead_q4_0_b1_r128 pv", pv_b1, (size_t)n_ch * 4, grd);
                    check_guard("k_lmhead_q4_0_b1_r128 pi", pi_b1, (size_t)n_ch * 4, grd);
                    if (tc == 1 && (pi_b1[1] != 137u || pi4[1] != 137u || pi8[1] != 137u)) {
                        fprintf(stderr, "FAIL %s: expected 137, got b1=%u b4=%u b8=%u\n", tc_names[tc], pi_b1[1], pi4[1], pi8[1]);
                        exit(1);
                    }
                    if (tc == 2 && (pi_b1[1] != 128u || pi4[1] != 128u || pi8[1] != 128u)) {
                        fprintf(stderr, "FAIL %s: expected 128, got b1=%u b4=%u b8=%u\n", tc_names[tc], pi_b1[1], pi4[1], pi8[1]);
                        exit(1);
                    }
                    if (tc == 3 && (pi_b1[0] != 7u || pi4[0] != 7u || pi8[0] != 7u)) {
                        fprintf(stderr, "FAIL %s: expected 7, got b1=%u b4=%u b8=%u\n", tc_names[tc], pi_b1[0], pi4[0], pi8[0]);
                        exit(1);
                    }
                    if (tc == 4 && (pi_b1[0] != 5u || pi_b1[3] != 509u || pi4[0] != 5u || pi4[3] != 509u)) {
                        fprintf(stderr, "FAIL %s: expected (5,509), got b1=(%u,%u) b4=(%u,%u)\n", tc_names[tc], pi_b1[0], pi_b1[3], pi4[0], pi4[3]);
                        exit(1);
                    }
                    char tag[96];
                    snprintf(tag, sizeof(tag), "lmhead[%s] b1==b4==b8 row0 pi", tc_names[tc]);
                    check_bit_exact(tag, pi_b1, pi4, (size_t)n_ch * 4);
                    check_bit_exact(tag, pi4, pi8, (size_t)4 * n_ch * 4);
                    snprintf(tag, sizeof(tag), "lmhead[%s] b1==b4==b8 row0 pv", tc_names[tc]);
                    check_bit_exact(tag, pv_b1, pv4, (size_t)n_ch * 4);
                    check_bit_exact(tag, pv4, pv8, (size_t)4 * n_ch * 4);
                }

                // Drafter tie-break checks: k_df_lmhead_q4_0_b7_topk16_r128 + k_df_topk16_s2_r128
                KernInfo k_df1 = get_kern(ctx, "k_df_lmhead_q4_0_b7_topk16_r128");
                KernInfo k_df2 = get_kern(ctx, "k_df_topk16_s2_r128");
                const uint32_t df_V = 256, df_nc = 2;
                rand_q4_0(W, (size_t)df_V * (K / 32));
                memcpy(W + 1U * row_bytes, win_row, row_bytes);
                memcpy(W + 2U * row_bytes, win_row, row_bytes);
                memcpy(W + 65U * row_bytes, win_row, row_bytes);
                memcpy(W + 66U * row_bytes, win_row, row_bytes);
                memcpy(W + 129U * row_bytes, win_row, row_bytes);
                memcpy(W + 130U * row_bytes, win_row, row_bytes);
                float *df_pv = gpu_alloc_guarded(ctx, (size_t)7 * df_nc * 16 * 4, grd);
                uint32_t *df_pi = gpu_alloc_guarded(ctx, (size_t)7 * df_nc * 16 * 4, grd);
                struct __attribute__((packed)) { uint64_t pv, pi, w, x; uint32_t M, nc, xs, pad; } dka = {
                    (uint64_t)df_pv, (uint64_t)df_pi, (uint64_t)W, (uint64_t)X, df_V, df_nc, xs, 0
                };
                dispatch_sync(ctx, k_df1, df_nc, 64, &dka, k_df1.karg_sz);
                check_guard("k_df_lmhead_q4_0_b7_topk16_r128 pv", df_pv, (size_t)7 * df_nc * 16 * 4, grd);
                check_guard("k_df_lmhead_q4_0_b7_topk16_r128 pi", df_pi, (size_t)7 * df_nc * 16 * 4, grd);
                if (df_pi[0] != 1u || df_pi[1] != 2u || df_pi[2] != 65u || df_pi[3] != 66u ||
                    df_pi[16] != 129u || df_pi[17] != 130u) {
                    fprintf(stderr, "FAIL k_df_lmhead_q4_0_b7_topk16_r128 tie order: ch0=[%u,%u,%u,%u] ch1=[%u,%u]\n",
                            df_pi[0], df_pi[1], df_pi[2], df_pi[3], df_pi[16], df_pi[17]);
                    exit(1);
                }
                printf("PASS %-48s exact tie order [1,2,65,66] & [129,130]\n", "k_df_lmhead_q4_0_b7_topk16_r128");

                const uint32_t s2_N = 256;
                float *s2_iv = gpu_alloc(ctx, (size_t)s2_N * 4);
                uint32_t *s2_ii = gpu_alloc(ctx, (size_t)s2_N * 4);
                float *s2_ov = gpu_alloc_guarded(ctx, 16 * 4, grd);
                uint32_t *s2_oi = gpu_alloc_guarded(ctx, 16 * 4, grd);
                for (uint32_t j = 0; j < s2_N; j++) { s2_iv[j] = -10.0f + 0.01f * (float)j; s2_ii[j] = 1000u + j; }
                const uint32_t tied_pos[6] = { 1u, 2u, 33u, 34u, 65u, 129u };
                for (int k = 0; k < 6; k++) s2_iv[tied_pos[k]] = 100.0f;
                struct __attribute__((packed)) { uint64_t ov, oi, iv, ii; uint32_t n, p0, p1, p2; } ska = {
                    (uint64_t)s2_ov, (uint64_t)s2_oi, (uint64_t)s2_iv, (uint64_t)s2_ii, s2_N, 0, 0, 0
                };
                dispatch_sync(ctx, k_df2, 1, 256, &ska, k_df2.karg_sz);
                check_guard("k_df_topk16_s2_r128 ov", s2_ov, 16 * 4, grd);
                check_guard("k_df_topk16_s2_r128 oi", s2_oi, 16 * 4, grd);
                for (int k = 0; k < 6; k++) {
                    if (s2_oi[k] != 1000u + tied_pos[k]) {
                        fprintf(stderr, "FAIL k_df_topk16_s2_r128 tie pos %d: got %u want %u\n", k, s2_oi[k], 1000u + tied_pos[k]);
                        exit(1);
                    }
                }
                printf("PASS %-48s exact cross-wave tie order [1001,1002,1033,1034,1065,1129]\n", "k_df_topk16_s2_r128");
                hsa_amd_memory_pool_free(pv_b1); hsa_amd_memory_pool_free(pi_b1);
                hsa_amd_memory_pool_free(df_pv); hsa_amd_memory_pool_free(df_pi);
                hsa_amd_memory_pool_free(s2_iv); hsa_amd_memory_pool_free(s2_ii);
                hsa_amd_memory_pool_free(s2_ov); hsa_amd_memory_pool_free(s2_oi);
                free(win_row);
            }
            hsa_amd_memory_pool_free(W); hsa_amd_memory_pool_free(X);
            hsa_amd_memory_pool_free(pv4); hsa_amd_memory_pool_free(pi4);
            hsa_amd_memory_pool_free(pv1); hsa_amd_memory_pool_free(pi1);
            hsa_amd_memory_pool_free(pv8); hsa_amd_memory_pool_free(pi8);
        }
        // A B B A timing at full Qwen4 vocab M=248320, K=2048
        {
            const uint32_t M = 248320, n_ch = (M + 127) / 128;
            uint8_t *W = gpu_alloc(ctx, (size_t)M * row_bytes);
            uint8_t *X = gpu_alloc(ctx, (size_t)8 * xs);
            float *pv = gpu_alloc(ctx, (size_t)8 * n_ch * 4);
            uint32_t *pi = gpu_alloc(ctx, (size_t)8 * n_ch * 4);
            memset(W, 0x33, (size_t)M * row_bytes);
            memset(X, 0x11, (size_t)8 * xs);
            struct __attribute__((packed)) { uint64_t pv, pi, w, x; uint32_t M, nc, xs, pad; } ka = {
                (uint64_t)pv, (uint64_t)pi, (uint64_t)W, (uint64_t)X, M, n_ch, xs, 0
            };
            double a1 = bench_us(ctx, k_b8, n_ch, 64, &ka, k_b8.karg_sz, 30);
            double b1 = bench_us(ctx, k_b4, n_ch, 64, &ka, k_b4.karg_sz, 30);
            double b2 = bench_us(ctx, k_b4, n_ch, 64, &ka, k_b4.karg_sz, 30);
            double a2 = bench_us(ctx, k_b8, n_ch, 64, &ka, k_b8.karg_sz, 30);
            print_abba("k_lmhead_q4_0_b4_r128 vs b8_r128 (248K)", a1, b1, b2, a2, 1);
            hsa_amd_memory_pool_free(W); hsa_amd_memory_pool_free(X);
            hsa_amd_memory_pool_free(pv); hsa_amd_memory_pool_free(pi);
        }
    }

    // 3d. k_gemv_q8_b4_fast vs k_gemv_q8_b8_fast + f64 CPU ref for K=2048 and K=4096 (0-ULP, B=1==B=4, OOB guards, mutant, ABBA)
    {
        KernInfo k_b4 = get_kern(ctx, "k_gemv_q8_b4_fast");
        KernInfo k_b8 = get_kern(ctx, "k_gemv_q8_b8_fast");
        const uint32_t Ks[2] = { 2048, 4096 };
        const uint32_t Ms[2] = { 2048, 2048 };
        for (int ki = 0; ki < 2; ki++) {
            const uint32_t M = Ms[ki], K = Ks[ki], row_bytes = (K / 32) * 34, xs = (K / 32) * 40;
            rng_seed(0x51384234ULL + (uint64_t)ki);
            uint8_t *W = gpu_alloc(ctx, (size_t)M * row_bytes);
            uint8_t *X = gpu_alloc(ctx, (size_t)8 * xs);
            rand_q8_0(W, (size_t)M * (K / 32));
            float xf[4096];
            for (int t = 0; t < 8; t++) { rand_f32(xf, K, -1.0f, 1.0f); quant_q8_1(xf, X + (size_t)t * xs, K); }
            float *y4 = gpu_alloc_guarded(ctx, (size_t)4 * M * 4, grd);
            float *y1 = gpu_alloc_guarded(ctx, (size_t)4 * M * 4, grd);
            float *y8 = gpu_alloc(ctx, (size_t)8 * M * 4);

            struct __attribute__((packed)) { uint64_t y, w, x; uint32_t M, K, ys, xs, p0, p1; } ka4 = {
                (uint64_t)y4, (uint64_t)W, (uint64_t)X, M, K, M * 4, xs, 0, 0
            };
            struct __attribute__((packed)) { uint64_t y, w, x; uint32_t M, K, ys, xs, p0, p1; } ka8 = {
                (uint64_t)y8, (uint64_t)W, (uint64_t)X, M, K, M * 4, xs, 0, 0
            };
            dispatch_sync(ctx, k_b4, M, 64, &ka4, k_b4.karg_sz);
            dispatch_sync(ctx, k_b8, M, 64, &ka8, k_b8.karg_sz);
            char tag[80];
            snprintf(tag, sizeof(tag), "k_gemv_q8_b4_fast[K=%u]", K);
            check_guard(tag, y4, (size_t)4 * M * 4, grd);
            snprintf(tag, sizeof(tag), "k_gemv_q8_b4_fast[K=%u] rows 0..3 == b8_fast", K);
            check_bit_exact(tag, y4, y8, (size_t)4 * M * 4);

            // CPU f64 reference (spread sample of 64 rows across all 4 batch rows -> 256 values)
            int srows[64]; int ns = pick_spread_rows((int)M, srows, 64);
            float got_s[4 * 64], cpu_s[4 * 64];
            double xd[4][4096], wd[4096];
            for (int t = 0; t < 4; t++) deq_q8_1(X + (size_t)t * xs, xd[t], K);
            for (int i = 0; i < ns; i++) {
                deq_q8_0_row(W + (size_t)srows[i] * row_bytes, wd, K);
                for (int t = 0; t < 4; t++) {
                    double acc = 0.0;
                    for (int k = 0; k < (int)K; k++) acc += wd[k] * xd[t][k];
                    got_s[t * ns + i] = y4[(size_t)t * M + (size_t)srows[i]];
                    cpu_s[t * ns + i] = (float)acc;
                }
            }
            snprintf(tag, sizeof(tag), "k_gemv_q8_b4_fast[K=%u] vs CPU f64", K);
            check_f32_close(tag, got_s, cpu_s, (size_t)(4 * ns), 2e-3f, 1e-4f);

            // B=1 (xs=0) row 0 == B=4 row 0
            struct __attribute__((packed)) { uint64_t y, w, x; uint32_t M, K, ys, xs, p0, p1; } ka1 = {
                (uint64_t)y1, (uint64_t)W, (uint64_t)X, M, K, M * 4, 0, 0, 0
            };
            dispatch_sync(ctx, k_b4, M, 64, &ka1, k_b4.karg_sz);
            check_guard("k_gemv_q8_b4_fast[B=1]", y1, (size_t)4 * M * 4, grd);
            snprintf(tag, sizeof(tag), "k_gemv_q8_b4_fast[K=%u, B=1 == B=4 row0]", K);
            check_bit_exact(tag, y1, y4, (size_t)M * 4);

            // Planted negative mutant
            float bad_s[4 * 64]; memcpy(bad_s, got_s, sizeof(bad_s)); bad_s[17] += 0.5f;
            double ma = 0, rr = 0; size_t bd = 0, nf = 0;
            if (eval_f32_close(bad_s, cpu_s, (size_t)(4 * ns), 2e-3f, 1e-4f, &ma, &rr, &bd, &nf)) {
                fprintf(stderr, "FAIL q8_b4_fast[K=%u] planted mutant not rejected\n", K); exit(1);
            }
            snprintf(tag, sizeof(tag), "k_gemv_q8_b4_fast[K=%u] negative check", K);
            printf("PASS %-48s rejected planted mutant (max_abs=%.2e)\n", tag, ma);

            // A B B A timing vs k_gemv_q8_b8_fast
            double a1 = bench_us(ctx, k_b8, M, 64, &ka8, k_b8.karg_sz, 200);
            double b1 = bench_us(ctx, k_b4, M, 64, &ka4, k_b4.karg_sz, 200);
            double b2 = bench_us(ctx, k_b4, M, 64, &ka4, k_b4.karg_sz, 200);
            double a2 = bench_us(ctx, k_b8, M, 64, &ka8, k_b8.karg_sz, 200);
            snprintf(tag, sizeof(tag), "k_gemv_q8_b4_fast vs b8_fast (K=%u)", K);
            print_abba(tag, a1, b1, b2, a2, (K == 2048) ? 40 : 40);

            hsa_amd_memory_pool_free(W); hsa_amd_memory_pool_free(X);
            hsa_amd_memory_pool_free(y4); hsa_amd_memory_pool_free(y1); hsa_amd_memory_pool_free(y8);
        }
    }
}

// ── 4. rdna_moe: k_router_dedup_b8 (D4: every B=1..8, planted ties & repeated experts, all 5 guards; D7 pair timing) ──
static void test_rdna_moe_wave2(HsaCtx *ctx) {
    const size_t grd = 4096;
    KernInfo k_new = get_kern(ctx, "k_router_dedup_b8");
    KernInfo k_rt  = get_kern(ctx, "qs_fusion_moe_router_f32");
    KernInfo k_dd  = get_kern(ctx, "qs_fusion_moe_dedup_u32");
    const uint32_t E = 256, K = 8;
    rng_seed(0x52544438ULL);
    float *lg = gpu_alloc(ctx, (size_t)8 * E * 4);
    rand_f32(lg, (size_t)8 * E, -4.0f, 1.0f);
    // Plant exact 4-way ties on token 0 and shared high-logit experts across tokens 0..7 so
    // uniq_mask has multi-token bitmasks and uniq_slots packs multiple 4-bit nibbles.
    const uint32_t tie0[4] = { 5, 17, 130, 250 };
    const uint32_t tie1[4] = { 3, 99, 200, 255 };
    for (int i = 0; i < 4; i++) { lg[tie0[i]] = 4.0f; lg[tie1[i]] = 2.5f; }
    for (uint32_t t = 1; t < 8; t++) {
        lg[t * E + 5]   = 4.0f;            // repeated across ALL 8 tokens
        lg[t * E + 130] = 3.5f;            // repeated across ALL 8 tokens
        lg[t * E + (t * 17) % 256] = 3.5f; // tie with 130
        lg[t * E + 200] = 2.5f;            // shared across even/odd tokens
    }

    uint32_t *id_n = gpu_alloc_guarded(ctx, (size_t)8 * K * 4, grd);
    float    *wt_n = gpu_alloc_guarded(ctx, (size_t)8 * K * 4, grd);
    uint32_t *ui_n = gpu_alloc_guarded(ctx, 64 * 4, grd);
    uint32_t *um_n = gpu_alloc_guarded(ctx, 64 * 4, grd);
    uint32_t *us_n = gpu_alloc_guarded(ctx, 64 * 4, grd);
    uint32_t *id_r = gpu_alloc(ctx, (size_t)8 * K * 4);
    float    *wt_r = gpu_alloc(ctx, (size_t)8 * K * 4);
    uint32_t *ui_r = gpu_alloc(ctx, 64 * 4);
    uint32_t *um_r = gpu_alloc(ctx, 64 * 4);
    uint32_t *us_r = gpu_alloc(ctx, 64 * 4);
    uint32_t *id_1 = gpu_alloc(ctx, K * 4);
    float    *wt_1 = gpu_alloc(ctx, K * 4);
    uint32_t *out_cnt = gpu_alloc(ctx, 16);

    for (uint32_t B = 1; B <= 8; B++) {
        memset(id_n, 0, (size_t)8 * K * 4); memset(wt_n, 0, (size_t)8 * K * 4);
        memset(ui_n, 0, 64 * 4); memset(um_n, 0, 64 * 4); memset(us_n, 0, 64 * 4);
        struct __attribute__((packed)) { uint64_t ids, w, lg, ui, um, us; uint32_t B, pad; } ka_n = {
            (uint64_t)id_n, (uint64_t)wt_n, (uint64_t)lg, (uint64_t)ui_n, (uint64_t)um_n, (uint64_t)us_n, B, 0
        };
        struct __attribute__((packed)) { uint64_t ids, w, lg; uint32_t B, p0, p1, p2; } ka_rt = {
            (uint64_t)id_r, (uint64_t)wt_r, (uint64_t)lg, B, 0, 0, 0
        };
        struct __attribute__((packed)) { uint64_t ids, ui, um, us, cnt; uint32_t B, K, cap, pad; } ka_dd = {
            (uint64_t)id_r, (uint64_t)ui_r, (uint64_t)um_r, (uint64_t)us_r, (uint64_t)out_cnt, B, K, 64, 0
        };
        dispatch_sync(ctx, k_new, 1, 256, &ka_n, k_new.karg_sz);
        dispatch_sync(ctx, k_rt, B, 256, &ka_rt, k_rt.karg_sz);
        dispatch_sync(ctx, k_dd, 1, 64, &ka_dd, k_dd.karg_sz);
        check_guard("k_router_dedup_b8 ids", id_n, (size_t)8 * K * 4, grd);
        check_guard("k_router_dedup_b8 wt",  wt_n, (size_t)8 * K * 4, grd);
        check_guard("k_router_dedup_b8 ui",  ui_n, 64 * 4, grd);
        check_guard("k_router_dedup_b8 um",  um_n, 64 * 4, grd);
        check_guard("k_router_dedup_b8 us",  us_n, 64 * 4, grd);

        char tag[80];
        snprintf(tag, sizeof(tag), "k_router_dedup_b8[B=%u] ids vs qs_fusion", B);
        check_bit_exact(tag, id_n, id_r, (size_t)B * K * 4);
        snprintf(tag, sizeof(tag), "k_router_dedup_b8[B=%u] weights vs qs_fusion", B);
        check_f32_close(tag, wt_n, wt_r, (size_t)B * K, 1e-6f, 1e-6f);

        // Verify exact unique count, contiguous prefix + 0xFFFFFFFF/0/0 sentinels, and exact (expert, mask, slots) map!
        int n_u_n = 0, n_u_r = 0;
        for (int i = 0; i < 64; i++) {
            if (ui_n[i] != 0xffffffffu) n_u_n++;
            if (ui_r[i] != 0xffffffffu) n_u_r++;
        }
        if (n_u_n != n_u_r) { fprintf(stderr, "FAIL k_router_dedup_b8[B=%u] unique count %d != %d\n", B, n_u_n, n_u_r); exit(1); }
        for (int i = 0; i < n_u_n; i++) {
            if (ui_n[i] == 0xffffffffu) { fprintf(stderr, "FAIL k_router_dedup_b8[B=%u] gap at %d\n", B, i); exit(1); }
            int found = 0;
            for (int j = 0; j < n_u_r; j++) {
                if (ui_r[j] == ui_n[i] && um_r[j] == um_n[i] && us_r[j] == us_n[i]) { found = 1; break; }
            }
            if (!found) {
                fprintf(stderr, "FAIL k_router_dedup_b8[B=%u] mismatch expert=%u mask=0x%x slots=0x%x\n",
                        B, ui_n[i], um_n[i], us_n[i]);
                exit(1);
            }
        }
        for (int i = n_u_n; i < 64; i++) {
            if (ui_n[i] != 0xffffffffu || um_n[i] != 0 || us_n[i] != 0) {
                fprintf(stderr, "FAIL k_router_dedup_b8[B=%u] bad sentinel at %d (%x,%x,%x)\n",
                        B, i, ui_n[i], um_n[i], us_n[i]);
                exit(1);
            }
        }
        if (B == 1) { memcpy(id_1, id_n, K * 4); memcpy(wt_1, wt_n, K * 4); }
        if (B == 8) {
            check_bit_exact("k_router_dedup_b8[B=1 == B=8 ids row0]", id_1, id_n, K * 4);
            check_bit_exact("k_router_dedup_b8[B=1 == B=8 wt row0]",  wt_1, wt_n, K * 4);
        }
        printf("PASS k_router_dedup_b8[B=%u] dedup exact (%d unique experts, ties+repeats)\n", B, n_u_n);
    }

    // Timing (D7): single-submit pair (router + dedup) vs k_router_dedup_b8 at B=6
    struct __attribute__((packed)) { uint64_t ids, w, lg, ui, um, us; uint32_t B, pad; } ka_n6 = {
        (uint64_t)id_n, (uint64_t)wt_n, (uint64_t)lg, (uint64_t)ui_n, (uint64_t)um_n, (uint64_t)us_n, 6, 0
    };
    struct __attribute__((packed)) { uint64_t ids, w, lg; uint32_t B, p0, p1, p2; } ka_rt6 = {
        (uint64_t)id_r, (uint64_t)wt_r, (uint64_t)lg, 6, 0, 0, 0
    };
    struct __attribute__((packed)) { uint64_t ids, ui, um, us, cnt; uint32_t B, K, cap, pad; } ka_dd6 = {
        (uint64_t)id_r, (uint64_t)ui_r, (uint64_t)um_r, (uint64_t)us_r, (uint64_t)out_cnt, 6, K, 64, 0
    };
    double a1 = bench_pair_us(ctx, k_rt, 6, 256, &ka_rt6, k_rt.karg_sz, k_dd, 1, 64, &ka_dd6, k_dd.karg_sz, 200);
    double b1 = bench_us(ctx, k_new, 1, 256, &ka_n6, k_new.karg_sz, 200);
    double b2 = bench_us(ctx, k_new, 1, 256, &ka_n6, k_new.karg_sz, 200);
    double a2 = bench_pair_us(ctx, k_rt, 6, 256, &ka_rt6, k_rt.karg_sz, k_dd, 1, 64, &ka_dd6, k_dd.karg_sz, 200);
    print_abba("k_router_dedup_b8 vs router+dedup pair (B=6)", a1, b1, b2, a2, 40);

    hsa_amd_memory_pool_free(lg); hsa_amd_memory_pool_free(id_n); hsa_amd_memory_pool_free(wt_n);
    hsa_amd_memory_pool_free(ui_n); hsa_amd_memory_pool_free(um_n); hsa_amd_memory_pool_free(us_n);
    hsa_amd_memory_pool_free(id_r); hsa_amd_memory_pool_free(wt_r);
    hsa_amd_memory_pool_free(ui_r); hsa_amd_memory_pool_free(um_r); hsa_amd_memory_pool_free(us_r);
    hsa_amd_memory_pool_free(id_1); hsa_amd_memory_pool_free(wt_1); hsa_amd_memory_pool_free(out_cnt);
}

// ── 5. rdna_recurrent: all 2 kept Wave 2D-2R kernels (k_dec_hc_norm, k_delta128_b4_fast) ──
static void test_rdna_recurrent_wave2(HsaCtx *ctx) {
    const size_t grd = 4096;
    const uint32_t B = 8;
    rng_seed(0x52454355ULL);

    // 5a. k_dec_hc_norm vs qs_fusion_hc_norm_q8_f32 (D5: includes B=1 == B=8 row 0 on f32 and q8)
    {
        KernInfo kn = get_kern(ctx, "k_dec_hc_norm"), ko = get_kern(ctx, "qs_fusion_hc_norm_q8_f32");
        const uint32_t G = B * 4, dim = 2048;
        float *x = gpu_alloc(ctx, (size_t)G * dim * 4), *w = gpu_alloc(ctx, 4 * dim * 4);
        rand_f32(x, (size_t)G * dim, -2.0f, 2.0f); rand_f32(w, 4 * dim, 0.5f, 1.5f);
        float *yn = gpu_alloc_guarded(ctx, (size_t)G * dim * 4, grd), *yo = gpu_alloc(ctx, (size_t)G * dim * 4);
        float *y1 = gpu_alloc(ctx, (size_t)4 * dim * 4);
        uint8_t *qn = gpu_alloc_guarded(ctx, (size_t)G * 64 * 40, grd), *qo = gpu_alloc(ctx, (size_t)G * 64 * 40);
        uint8_t *q1 = gpu_alloc(ctx, (size_t)4 * 64 * 40);
        struct __attribute__((packed)) { uint64_t out, x, w; uint32_t dim; float eps; uint64_t oq; } kan = { (uint64_t)yn, (uint64_t)x, (uint64_t)w, dim, 1e-6f, (uint64_t)qn };
        struct __attribute__((packed)) { uint64_t out, x, w, oq; uint32_t B, dim, wq8; float eps; } kao = { (uint64_t)yo, (uint64_t)x, (uint64_t)w, (uint64_t)qo, B, dim, 1, 1e-6f };
        dispatch_sync(ctx, kn, G, 256, &kan, kn.karg_sz);
        dispatch_sync(ctx, ko, G, 256, &kao, ko.karg_sz);
        check_guard("k_dec_hc_norm yn", yn, (size_t)G * dim * 4, grd);
        check_guard("k_dec_hc_norm qn", qn, (size_t)G * 64 * 40, grd);
        check_f32_close("k_dec_hc_norm[B=8] f32 vs qs_fusion", yn, yo, (size_t)G * dim, 2e-5f, 2e-5f);
        check_q8_close("k_dec_hc_norm[B=8] q8 vs qs_fusion", qn, qo, (size_t)G * 64, 1, 1e-5f);
        kan.out = (uint64_t)y1; kan.oq = (uint64_t)q1;
        dispatch_sync(ctx, kn, 4, 256, &kan, kn.karg_sz);
        check_bit_exact("k_dec_hc_norm[B=1 == B=8 tok0 f32]", y1, yn, (size_t)4 * dim * 4);
        check_bit_exact("k_dec_hc_norm[B=1 == B=8 tok0 q8]",  q1, qn, (size_t)4 * 64 * 40);
        kan.out = (uint64_t)yn; kan.oq = (uint64_t)qn;
        double a1 = bench_us(ctx, ko, G, 256, &kao, ko.karg_sz, 200);
        double b1 = bench_us(ctx, kn, G, 256, &kan, kn.karg_sz, 200);
        double b2 = bench_us(ctx, kn, G, 256, &kan, kn.karg_sz, 200);
        double a2 = bench_us(ctx, ko, G, 256, &kao, ko.karg_sz, 200);
        print_abba("k_dec_hc_norm (B=8)", a1, b1, b2, a2, 40);
        hsa_amd_memory_pool_free(x); hsa_amd_memory_pool_free(w);
        hsa_amd_memory_pool_free(yn); hsa_amd_memory_pool_free(yo); hsa_amd_memory_pool_free(y1);
        hsa_amd_memory_pool_free(qn); hsa_amd_memory_pool_free(qo); hsa_amd_memory_pool_free(q1);
    }

    // 5c. k_delta128_b4_fast vs k_delta128_b8_fast (D5: ALL 4 checkpoints ck0..ck3 checked & guarded + B=1 vs B=4 tok0 isolation)
    {
        KernInfo kn = get_kern(ctx, "k_delta128_b4_fast"), ko = get_kern(ctx, "k_delta128_b8_fast");
        const size_t st_elems = 32 * 128 * 128;
        float *qkv_orig = gpu_alloc(ctx, (size_t)8 * 8192 * 4);
        float *qkv_n = gpu_alloc_guarded(ctx, (size_t)8 * 8192 * 4, grd);
        float *qkv_o = gpu_alloc(ctx, (size_t)8 * 8192 * 4);
        float *qkv_1 = gpu_alloc(ctx, (size_t)8 * 8192 * 4);
        float *z     = gpu_alloc(ctx, (size_t)8 * 12288 * 4);
        float *z_1   = gpu_alloc(ctx, (size_t)8 * 12288 * 4);
        float *ba    = gpu_alloc(ctx, (size_t)8 * 64 * 4);
        float *ba_1  = gpu_alloc(ctx, (size_t)8 * 64 * 4);
        float *st    = gpu_alloc(ctx, st_elems * 4);
        float *dt    = gpu_alloc(ctx, 32 * 4), *sa = gpu_alloc(ctx, 32 * 4), *sn = gpu_alloc(ctx, 128 * 4);
        rand_f32(qkv_orig, (size_t)8 * 8192, -0.5f, 0.5f);
        memcpy(qkv_n, qkv_orig, (size_t)8 * 8192 * 4);
        memcpy(qkv_o, qkv_orig, (size_t)8 * 8192 * 4);
        rand_f32(z, (size_t)8 * 12288, -1.0f, 1.0f);
        rand_f32(ba, (size_t)8 * 64, -1.0f, 1.0f);
        rand_f32(st, st_elems, -0.1f, 0.1f);
        rand_f32(dt, 32, -1.0f, 1.0f); rand_f32(sa, 32, -2.0f, -0.2f); rand_f32(sn, 128, 0.5f, 1.5f);
        uint8_t *mn = gpu_alloc_guarded(ctx, (size_t)4 * 128 * 40, grd);
        uint8_t *mo = gpu_alloc(ctx, (size_t)8 * 128 * 40);
        float *ck_n[4], *ck_o[8], *ck_1[4];
        for (int i = 0; i < 4; i++) {
            ck_n[i] = gpu_alloc_guarded(ctx, st_elems * 4, grd);
            ck_1[i] = gpu_alloc(ctx, st_elems * 4);
        }
        for (int i = 0; i < 8; i++) ck_o[i] = gpu_alloc(ctx, st_elems * 4);
        struct __attribute__((packed)) { uint64_t p[16]; } kan = {{
            (uint64_t)mn, (uint64_t)qkv_n, (uint64_t)(z + 8192), (uint64_t)ba, (uint64_t)st, (uint64_t)dt, (uint64_t)sa, (uint64_t)sn,
            (uint64_t)ck_n[0], (uint64_t)ck_n[1], (uint64_t)ck_n[2], (uint64_t)ck_n[3], 0, 0, 0, 0
        }};
        struct __attribute__((packed)) { uint64_t p[16]; } kao = {{
            (uint64_t)mo, (uint64_t)qkv_o, (uint64_t)(z + 8192), (uint64_t)ba, (uint64_t)st, (uint64_t)dt, (uint64_t)sa, (uint64_t)sn,
            (uint64_t)ck_o[0], (uint64_t)ck_o[1], (uint64_t)ck_o[2], (uint64_t)ck_o[3],
            (uint64_t)ck_o[4], (uint64_t)ck_o[5], (uint64_t)ck_o[6], (uint64_t)ck_o[7]
        }};
        dispatch_sync(ctx, kn, 256, 32, &kan, kn.karg_sz);
        dispatch_sync(ctx, ko, 256, 32, &kao, ko.karg_sz);
        check_guard("k_delta128_b4_fast qkv", qkv_n, (size_t)8 * 8192 * 4, grd);
        check_guard("k_delta128_b4_fast mn",  mn, (size_t)4 * 128 * 40, grd);
        for (int i = 0; i < 4; i++) {
            char gtag[48]; snprintf(gtag, sizeof(gtag), "k_delta128_b4_fast ck%d", i);
            check_guard(gtag, ck_n[i], st_elems * 4, grd);
        }
        check_bit_exact("k_delta128_b4_fast[B=4] qkv_out == b8_fast", qkv_n, qkv_o, (size_t)4 * 8192 * 4);
        for (int i = 0; i < 4; i++) {
            char ctag[64]; snprintf(ctag, sizeof(ctag), "k_delta128_b4_fast[B=4] ck%d == b8_fast", i);
            check_bit_exact(ctag, ck_n[i], ck_o[i], st_elems * 4);
        }
        // D5: token-0 batch-invariance (replace tokens 1..3 with unrelated random data -> tok0 qkv & ck0 must be 0-ULP identical)
        memcpy(qkv_1, qkv_orig, 8192 * 4); rand_f32(qkv_1 + 8192, 3 * 8192, -0.5f, 0.5f);
        memcpy(z_1, z, 12288 * 4);         rand_f32(z_1 + 12288, 3 * 12288, -1.0f, 1.0f);
        memcpy(ba_1, ba, 64 * 4);          rand_f32(ba_1 + 64, 3 * 64, -1.0f, 1.0f);
        struct __attribute__((packed)) { uint64_t p[16]; } ka1 = {{
            (uint64_t)mn, (uint64_t)qkv_1, (uint64_t)(z_1 + 8192), (uint64_t)ba_1, (uint64_t)st, (uint64_t)dt, (uint64_t)sa, (uint64_t)sn,
            (uint64_t)ck_1[0], (uint64_t)ck_1[1], (uint64_t)ck_1[2], (uint64_t)ck_1[3], 0, 0, 0, 0
        }};
        dispatch_sync(ctx, kn, 256, 32, &ka1, kn.karg_sz);
        check_bit_exact("k_delta128_b4_fast[tok0 iso] qkv0 == B=4", qkv_1, qkv_n, 8192 * 4);
        check_bit_exact("k_delta128_b4_fast[tok0 iso] ck0 == B=4",  ck_1[0], ck_n[0], st_elems * 4);

        double a1 = bench_us(ctx, ko, 256, 32, &kao, ko.karg_sz, 100);
        double b1 = bench_us(ctx, kn, 256, 32, &kan, kn.karg_sz, 100);
        double b2 = bench_us(ctx, kn, 256, 32, &kan, kn.karg_sz, 100);
        double a2 = bench_us(ctx, ko, 256, 32, &kao, ko.karg_sz, 100);
        print_abba("k_delta128_b4_fast vs b8_fast (B=4)", a1, b1, b2, a2, 30);
        hsa_amd_memory_pool_free(qkv_orig); hsa_amd_memory_pool_free(qkv_n); hsa_amd_memory_pool_free(qkv_o); hsa_amd_memory_pool_free(qkv_1);
        hsa_amd_memory_pool_free(z); hsa_amd_memory_pool_free(z_1); hsa_amd_memory_pool_free(ba); hsa_amd_memory_pool_free(ba_1);
        hsa_amd_memory_pool_free(st); hsa_amd_memory_pool_free(dt); hsa_amd_memory_pool_free(sa); hsa_amd_memory_pool_free(sn);
        hsa_amd_memory_pool_free(mn); hsa_amd_memory_pool_free(mo);
        for (int i = 0; i < 4; i++) { hsa_amd_memory_pool_free(ck_n[i]); hsa_amd_memory_pool_free(ck_1[i]); }
        for (int i = 0; i < 8; i++) hsa_amd_memory_pool_free(ck_o[i]);
    }
}

int main(int argc, char **argv) {
    setvbuf(stdout, NULL, _IONBF, 0);
    if (argc < 2) { fprintf(stderr, "Usage: %s <wave2r_gfx1151.hsaco>\n", argv[0]); return 2; }
    HsaCtx ctx;
    hsa_ctx_init(&ctx, argv[1]);
    printf("=== WAVE 2D-2S GFX1151 DIRECT-ROCr HSA PARITY & A B B A SUITE (ALL 9 KEPT KERNELS) ===\n");
    test_check_f32_close_mutant();
    test_qsa_score_batched(&ctx);
    test_rdna_attn_wave2(&ctx);
    test_rdna_matmul_wave2(&ctx);
    test_rdna_moe_wave2(&ctx);
    test_rdna_recurrent_wave2(&ctx);
    printf("ALL 9 WAVE 2D-2S GFX1151 KERNELS PASSED PARITY, B=1==B=b, GUARDS, MUTANTS & A B B A!\n");
    hsa_shut_down();
    return 0;
}
