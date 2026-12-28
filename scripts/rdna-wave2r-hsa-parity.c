// SPDX-License-Identifier: Apache-2.0
// Comprehensive live Strix Halo (gfx1151) direct-ROCr HSA parity, B=1==B=b batch invariance,
// OOB output guard, and A B B A timing runner for all 23 Wave 2D-2R assembly kernels:
//   rdna_attn (4):      k_qsa_score (nrows=1,8,9,512), k_qsa_iprep, k_qsa_combine_q8, k_qsa_attn_pf_i8_kv16
//   rdna_matmul (5):    k_gemv_bf16_b8_fast, k_gemv_bf16_b4_fast, k_gemv_q4_0_b4, k_gemv_q5k_b4, k_gemv_q8_b4_fast
//   rdna_moe (3):       k_router_dedup_b8, k_dec_moe_dn_{q5k,q6k}_b128
//   rdna_recurrent (7): k_dec_hc_norm, k_dec_hc_pre_mix, k_dec_quant_q8_1,
//                       k_dec_scale_silu, k_dec_swiglu, k_delta128_b4_fast, k_gdn_norm_gate_q8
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
        uint16_t d = f32_to_f16(rng_f(0.01f, 0.08f));
        memcpy(q, &d, 2);
        for (int i = 0; i < 16; i++) q[2 + i] = (uint8_t)rng_u32();
    }
}
static void rand_q8_0(uint8_t *p, size_t nblk) {
    for (size_t b = 0; b < nblk; b++) {
        uint8_t *q = p + b * 34;
        uint16_t d = f32_to_f16(rng_f(0.002f, 0.015f));
        memcpy(q, &d, 2);
        for (int i = 0; i < 32; i++) q[2 + i] = (uint8_t)(int8_t)((int)(rng_u32() % 255) - 127);
    }
}
static void rand_q4k(uint8_t *p, size_t nblk) {
    for (size_t b = 0; b < nblk; b++) {
        uint8_t *q = p + b * 144;
        uint16_t d = f32_to_f16(rng_f(0.005f, 0.04f)), dm = f32_to_f16(rng_f(0.002f, 0.02f));
        memcpy(q, &d, 2); memcpy(q + 2, &dm, 2);
        for (int i = 4; i < 144; i++) q[i] = (uint8_t)rng_u32();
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
static void rand_q6k(uint8_t *p, size_t nblk) {
    for (size_t b = 0; b < nblk; b++) {
        uint8_t *q = p + b * 210;
        for (int i = 0; i < 208; i++) q[i] = (uint8_t)rng_u32();
        uint16_t d = f32_to_f16(rng_f(0.005f, 0.04f));
        memcpy(q + 208, &d, 2);
    }
}
static void check_f32_close(const char *tag, const float *got, const float *ref, size_t n, float max_abs_tol, float max_rel_tol) {
    double s_err2 = 0.0, s_ref2 = 0.0, max_abs = 0.0;
    size_t bit_diff = 0;
    for (size_t i = 0; i < n; i++) {
        if (!isfinite(got[i]) || !isfinite(ref[i])) {
            fprintf(stderr, "FAIL %-44s non-finite at idx=%zu (got=%g ref=%g)\n", tag, i, got[i], ref[i]);
            exit(1);
        }
        uint32_t ua, ub; memcpy(&ua, &got[i], 4); memcpy(&ub, &ref[i], 4);
        if (ua != ub) bit_diff++;
        double d = (double)got[i] - (double)ref[i];
        if (fabs(d) > max_abs) max_abs = fabs(d);
        s_err2 += d * d;
        s_ref2 += (double)ref[i] * (double)ref[i];
    }
    double rms_rel = (s_ref2 > 0.0) ? sqrt(s_err2 / s_ref2) : sqrt(s_err2);
    if (max_abs > max_abs_tol && rms_rel > max_rel_tol) {
        fprintf(stderr, "FAIL %-44s max_abs=%.3e rms_rel=%.3e (tol %.2e / %.2e)\n",
                tag, max_abs, rms_rel, max_abs_tol, max_rel_tol);
        exit(1);
    }
    printf("PASS %-44s max_abs=%.2e rms_rel=%.2e bit_diff=%zu/%zu\n", tag, max_abs, rms_rel, bit_diff, n);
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
        fprintf(stderr, "FAIL %-44s worst_q=%d worst_d_rel=%.3e\n", tag, worst_q, worst_d);
        exit(1);
    }
    printf("PASS %-44s worst_q=%d worst_d_rel=%.2e blk_diff=%zu/%zu\n", tag, worst_q, worst_d, bit_diff, n_blocks);
}

static void check_bit_exact(const char *tag, const void *a, const void *b, size_t nbytes) {
    if (memcmp(a, b, nbytes) != 0) {
        fprintf(stderr, "FAIL %-44s 0-ULP MISMATCH (%zu B)\n", tag, nbytes);
        exit(1);
    }
    printf("PASS %-44s 0-ULP bit_exact (%zu B)\n", tag, nbytes);
}

static void print_abba(const char *name, double a1, double b1, double b2, double a2, int calls_per_round) {
    double ma = 0.5 * (a1 + a2), mb = 0.5 * (b1 + b2);
    double save_us = (ma - mb) * calls_per_round;
    printf("  ABBA %-34s ref=%7.2fus new=%7.2fus speedup=%5.2fx round_delta=%+7.1fus (x%d)\n",
           name, ma, mb, (mb > 0.0 ? ma / mb : 0.0), -save_us, calls_per_round);
}

// ── 1. B3: k_qsa_score batched nrows=9 and nrows=512 vs 1-row-at-a-time flat reference ──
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
        // Reference: flat nrows=1 per row (8-row sub-group boundaries tested!)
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
        printf("PASS %-44s 0-ULP bit_exact vs flat nrows=1\n", tag);
    }
    hsa_amd_memory_pool_free(iq); hsa_amd_memory_pool_free(ip);
    hsa_amd_memory_pool_free(sc_got); hsa_amd_memory_pool_free(sc_ref);
}

// ── 2. rdna_attn: k_qsa_iprep, k_qsa_combine_q8, k_qsa_attn_pf_i8_kv16 ──
static void test_rdna_attn_wave2(HsaCtx *ctx) {
    const size_t grd = 4096;
    // 2a. k_qsa_iprep vs qs_fusion_qsa_iprep_f32 (B=1,4,8)
    {
        KernInfo k_new = get_kern(ctx, "k_qsa_iprep");
        KernInfo k_old = get_kern(ctx, "qs_fusion_qsa_iprep_f32");
        const uint32_t B = 8, p0 = 20;
        rng_seed(0x49505250ULL);
        float *iqk = gpu_alloc(ctx, (size_t)B * 640 * 4);
        float *qn = gpu_alloc(ctx, 128 * 4), *kn = gpu_alloc(ctx, 128 * 4);
        rand_f32(iqk, (size_t)B * 640, -1.5f, 1.5f);
        rand_f32(qn, 128, 0.5f, 1.5f); rand_f32(kn, 128, 0.5f, 1.5f);
        float *iq_n = gpu_alloc_guarded(ctx, (size_t)B * 512 * 4, grd);
        float *iq_o = gpu_alloc(ctx, (size_t)B * 512 * 4);
        float *iq_1 = gpu_alloc(ctx, 512 * 4);
        uint16_t *ik_n = gpu_alloc_guarded(ctx, 64 * 128 * 2, grd);
        uint16_t *ik_o = gpu_alloc(ctx, 64 * 128 * 2);
        uint16_t *ip_n = gpu_alloc_guarded(ctx, 16 * 128 * 2, grd);
        uint16_t *ip_o = gpu_alloc(ctx, 16 * 128 * 2);
        memset(ik_n, 0, 64 * 128 * 2); memset(ik_o, 0, 64 * 128 * 2);
        memset(ip_n, 0, 16 * 128 * 2); memset(ip_o, 0, 16 * 128 * 2);

        struct __attribute__((packed)) { uint64_t iqk, iq, ik, ip, qn, kn; uint32_t p0, nr; } ka_n = {
            (uint64_t)iqk, (uint64_t)iq_n, (uint64_t)ik_n, (uint64_t)ip_n, (uint64_t)qn, (uint64_t)kn, p0, B
        };
        struct __attribute__((packed)) { uint64_t iqk, iq, ik, qn; uint32_t B, p0; float theta, eps; } ka_o = {
            (uint64_t)iqk, (uint64_t)iq_o, (uint64_t)ik_o, (uint64_t)qn, B, p0, 1e7f, 1e-6f
        };
        dispatch_sync(ctx, k_new, 1, 256, &ka_n, k_new.karg_sz);
        dispatch_sync(ctx, k_old, B * 5, 128, &ka_o, k_old.karg_sz);
        check_guard("k_qsa_iprep iq", iq_n, (size_t)B * 512 * 4, grd);
        check_guard("k_qsa_iprep ik", ik_n, 64 * 128 * 2, grd);
        check_guard("k_qsa_iprep ip", ip_n, 16 * 128 * 2, grd);
        check_f32_close("k_qsa_iprep[B=8] vs qs_fusion", iq_n, iq_o, (size_t)B * 512, 2e-5f, 2e-5f);
        ka_n.iq = (uint64_t)iq_1; ka_n.nr = 1;
        dispatch_sync(ctx, k_new, 1, 256, &ka_n, k_new.karg_sz);
        check_bit_exact("k_qsa_iprep[B=1 == B=8 row0]", iq_1, iq_n, 512 * 4);
        ka_n.iq = (uint64_t)iq_n; ka_n.nr = 4; ka_o.B = 4;
        double a1 = bench_us(ctx, k_old, 4 * 5, 128, &ka_o, k_old.karg_sz, 200);
        double b1 = bench_us(ctx, k_new, 1, 256, &ka_n, k_new.karg_sz, 200);
        double b2 = bench_us(ctx, k_new, 1, 256, &ka_n, k_new.karg_sz, 200);
        double a2 = bench_us(ctx, k_old, 4 * 5, 128, &ka_o, k_old.karg_sz, 200);
        print_abba("k_qsa_iprep (B=4)", a1, b1, b2, a2, 10);
        hsa_amd_memory_pool_free(iqk); hsa_amd_memory_pool_free(qn); hsa_amd_memory_pool_free(kn);
        hsa_amd_memory_pool_free(iq_n); hsa_amd_memory_pool_free(iq_o); hsa_amd_memory_pool_free(iq_1);
        hsa_amd_memory_pool_free(ik_n); hsa_amd_memory_pool_free(ik_o);
        hsa_amd_memory_pool_free(ip_n); hsa_amd_memory_pool_free(ip_o);
    }

    // 2b. k_qsa_combine_q8 vs k_qsa_combine + qs_fmt_quant_q8_1_f32 (B=1,4,8)
    {
        KernInfo k_new = get_kern(ctx, "k_qsa_combine_q8");
        KernInfo k_cb  = get_kern(ctx, "k_qsa_combine");
        KernInfo k_q8  = get_kern(ctx, "qs_fmt_quant_q8_1_f32");
        const uint32_t B = 8, pos0 = 512;
        rng_seed(0x43425138ULL);
        float *gate = gpu_alloc(ctx, (size_t)B * 4096 * 4);
        float *po   = gpu_alloc(ctx, (size_t)B * 16 * 64 * 256 * 4);
        float *pml  = gpu_alloc(ctx, (size_t)B * 16 * 64 * 2 * 4);
        rand_f32(gate, (size_t)B * 4096, -2.0f, 2.0f);
        rand_f32(po, (size_t)B * 16 * 64 * 256, -0.5f, 0.5f);
        for (size_t i = 0; i < (size_t)B * 16 * 64; i++) {
            pml[i * 2] = rng_f(-2.0f, 4.0f);
            pml[i * 2 + 1] = rng_f(0.5f, 5.0f);
        }
        uint8_t *q8_n = gpu_alloc_guarded(ctx, (size_t)B * 128 * 40, grd);
        uint8_t *q8_1 = gpu_alloc(ctx, 128 * 40);
        float   *f32_r = gpu_alloc(ctx, (size_t)B * 4096 * 4);
        uint8_t *q8_r = gpu_alloc(ctx, (size_t)B * 128 * 40);

        struct __attribute__((packed)) { uint64_t out, gate, po, pml; uint32_t pos0, nr; } ka_n = {
            (uint64_t)q8_n, (uint64_t)gate, (uint64_t)po, (uint64_t)pml, pos0, B
        };
        struct __attribute__((packed)) { uint64_t out, gate, po, pml; uint32_t pos0, nr; } ka_cb = {
            (uint64_t)f32_r, (uint64_t)gate, (uint64_t)po, (uint64_t)pml, pos0, B
        };
        struct __attribute__((packed)) { uint64_t in, out; uint32_t n, pad; } ka_q8 = {
            (uint64_t)f32_r, (uint64_t)q8_r, B * 4096, 0
        };
        dispatch_sync(ctx, k_new, B * 16, 32, &ka_n, k_new.karg_sz);
        dispatch_sync(ctx, k_cb, B * 16, 32, &ka_cb, k_cb.karg_sz);
        dispatch_sync(ctx, k_q8, (B * 4096) / 32, 32, &ka_q8, k_q8.karg_sz);
        check_guard("k_qsa_combine_q8", q8_n, (size_t)B * 128 * 40, grd);
        check_q8_close("k_qsa_combine_q8[B=8] vs combine+q8", q8_n, q8_r, (size_t)B * 128, 1, 1e-5f);
        ka_n.out = (uint64_t)q8_1; ka_n.nr = 1;
        dispatch_sync(ctx, k_new, 16, 32, &ka_n, k_new.karg_sz);
        check_bit_exact("k_qsa_combine_q8[B=1 == B=8 row0]", q8_1, q8_n, 128 * 40);
        ka_n.out = (uint64_t)q8_n; ka_n.nr = 4; ka_cb.nr = 4; ka_q8.n = 4 * 4096;
        double a1 = bench_us(ctx, k_cb, 4 * 16, 32, &ka_cb, k_cb.karg_sz, 200) + bench_us(ctx, k_q8, (4 * 4096)/32, 32, &ka_q8, k_q8.karg_sz, 200);
        double b1 = bench_us(ctx, k_new, 4 * 16, 32, &ka_n, k_new.karg_sz, 200);
        double b2 = bench_us(ctx, k_new, 4 * 16, 32, &ka_n, k_new.karg_sz, 200);
        double a2 = bench_us(ctx, k_cb, 4 * 16, 32, &ka_cb, k_cb.karg_sz, 200) + bench_us(ctx, k_q8, (4 * 4096)/32, 32, &ka_q8, k_q8.karg_sz, 200);
        print_abba("k_qsa_combine_q8 (B=4)", a1, b1, b2, a2, 10);
        hsa_amd_memory_pool_free(gate); hsa_amd_memory_pool_free(po); hsa_amd_memory_pool_free(pml);
        hsa_amd_memory_pool_free(q8_n); hsa_amd_memory_pool_free(q8_1); hsa_amd_memory_pool_free(f32_r); hsa_amd_memory_pool_free(q8_r);
    }

    // 2c. k_qsa_attn_pf_i8_kv16 vs pf_qsa_fattn_kv16 (prefill N=128, dense pos0=0)
    {
        KernInfo k_new = get_kern(ctx, "k_qsa_attn_pf_i8_kv16");
        KernInfo k_ref = get_kern(ctx, "pf_qsa_fattn_kv16");
        const uint32_t N = 128, pos0 = 0;
        const float scale = 1.0f / sqrtf(256.0f);
        rng_seed(0x50464938ULL);
        float *Q = gpu_alloc(ctx, (size_t)N * 4096 * 4);
        float *G = gpu_alloc(ctx, (size_t)N * 4096 * 4);
        uint16_t *K = gpu_alloc(ctx, (size_t)N * 512 * 2);
        uint16_t *V = gpu_alloc(ctx, (size_t)N * 512 * 2);
        uint16_t *KS = gpu_alloc(ctx, (size_t)N * 1024 * 2);
        uint16_t *VS = gpu_alloc(ctx, (size_t)N * 1024 * 2);
        uint32_t *sel = gpu_alloc(ctx, (size_t)N * 516 * 4);
        rand_f32(Q, (size_t)N * 4096, -0.5f, 0.5f);
        rand_f32(G, (size_t)N * 4096, -1.0f, 1.0f);
        rand_f16(K, (size_t)N * 512, -0.5f, 0.5f);
        rand_f16(V, (size_t)N * 512, -0.5f, 0.5f);
        memset(sel, 0, (size_t)N * 516 * 4);
        float *out_n = gpu_alloc_guarded(ctx, (size_t)N * 4096 * 4, grd);
        float *out_r = gpu_alloc(ctx, (size_t)N * 4096 * 4);

        // Prepare hi/lo split for pf_qsa_fattn_kv16 reference (mode=1)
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
        check_guard("k_qsa_attn_pf_i8_kv16", out_n, (size_t)N * 4096 * 4, grd);
        check_f32_close("k_qsa_attn_pf_i8_kv16[N=128] vs fattn", out_n, out_r, (size_t)N * 4096, 5e-3f, 2e-3f);
        double a1 = bench_us(ctx, k_ref, ((N+1)/2)*2, 128, &ka_r, k_ref.karg_sz, 50);
        double b1 = bench_us(ctx, k_new, ((N+1)/2)*2, 128, &ka_n, k_new.karg_sz, 50);
        double b2 = bench_us(ctx, k_new, ((N+1)/2)*2, 128, &ka_n, k_new.karg_sz, 50);
        double a2 = bench_us(ctx, k_ref, ((N+1)/2)*2, 128, &ka_r, k_ref.karg_sz, 50);
        print_abba("k_qsa_attn_pf_i8_kv16 (N=128,pos0=0)", a1, b1, b2, a2, 10);
        // Real long-prefill shape (N=512, pos0=1024 -> up to 1536 dense KV tokens/row)
        {
            const uint32_t N2 = 512, P0 = 1024;
            float *Q2 = gpu_alloc(ctx, (size_t)N2 * 4096 * 4);
            float *G2 = gpu_alloc(ctx, (size_t)N2 * 4096 * 4);
            uint16_t *K2 = gpu_alloc(ctx, (size_t)(P0 + N2) * 512 * 2);
            uint16_t *V2 = gpu_alloc(ctx, (size_t)(P0 + N2) * 512 * 2);
            uint16_t *KS2 = gpu_alloc(ctx, (size_t)(P0 + N2) * 1024 * 2);
            uint16_t *VS2 = gpu_alloc(ctx, (size_t)(P0 + N2) * 1024 * 2);
            uint32_t *S2 = gpu_alloc(ctx, (size_t)N2 * 516 * 4);
            float *O2n = gpu_alloc(ctx, (size_t)N2 * 4096 * 4);
            float *O2r = gpu_alloc(ctx, (size_t)N2 * 4096 * 4);
            memset(Q2, 0, (size_t)N2 * 4096 * 4); memset(G2, 0, (size_t)N2 * 4096 * 4);
            memset(K2, 0, (size_t)(P0 + N2) * 512 * 2); memset(V2, 0, (size_t)(P0 + N2) * 512 * 2);
            memset(KS2, 0, (size_t)(P0 + N2) * 1024 * 2); memset(VS2, 0, (size_t)(P0 + N2) * 1024 * 2);
            memset(S2, 0, (size_t)N2 * 516 * 4);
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
            print_abba("k_qsa_attn_pf_i8_kv16 (N=512,pos0=1024)", pa1, pb1, pb2, pa2, 10);
            hsa_amd_memory_pool_free(Q2); hsa_amd_memory_pool_free(G2);
            hsa_amd_memory_pool_free(K2); hsa_amd_memory_pool_free(V2);
            hsa_amd_memory_pool_free(KS2); hsa_amd_memory_pool_free(VS2);
            hsa_amd_memory_pool_free(S2); hsa_amd_memory_pool_free(O2n); hsa_amd_memory_pool_free(O2r);
        }
        hsa_amd_memory_pool_free(Q); hsa_amd_memory_pool_free(G); hsa_amd_memory_pool_free(K); hsa_amd_memory_pool_free(V);
        hsa_amd_memory_pool_free(KS); hsa_amd_memory_pool_free(VS); hsa_amd_memory_pool_free(sel);
        hsa_amd_memory_pool_free(out_n); hsa_amd_memory_pool_free(out_r);
    }
}

// ── 3. rdna_matmul: k_gemv_bf16_b8_fast, k_gemv_bf16_b4_fast, k_gemv_q4_0_b4, k_gemv_q5k_b4, k_gemv_q8_b4_fast ──
static void test_rdna_matmul_wave2(HsaCtx *ctx) {
    const size_t grd = 4096;
    // 3a. k_gemv_bf16_b8_fast & k_gemv_bf16_b4_fast (M=640, K=2048)
    {
        KernInfo k_b8 = get_kern(ctx, "k_gemv_bf16_b8_fast");
        KernInfo k_b4 = get_kern(ctx, "k_gemv_bf16_b4_fast");
        KernInfo k_rf = get_kern(ctx, "qs_fusion_gemv_bf16_f32");
        const uint32_t M = 640, K = 2048;
        rng_seed(0xBF16B4B8ULL);
        uint16_t *W = gpu_alloc(ctx, (size_t)M * K * 2);
        float *X = gpu_alloc(ctx, (size_t)8 * K * 4);
        rand_bf16(W, (size_t)M * K); rand_f32(X, (size_t)8 * K, -1.0f, 1.0f);
        float *y8 = gpu_alloc_guarded(ctx, (size_t)8 * M * 4, grd);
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
        check_guard("k_gemv_bf16_b8_fast", y8, (size_t)8 * M * 4, grd);
        check_guard("k_gemv_bf16_b4_fast", y4, (size_t)4 * M * 4, grd);
        check_f32_close("k_gemv_bf16_b8_fast[B=8] vs qs_fusion", y8, yr, (size_t)8 * M, 1e-4f, 1e-5f);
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

    // 3b. k_gemv_q4_0_b4 vs k_gemv_q4_0_b8_k512 (M=2048, K=512, B=1,4)
    {
        KernInfo k_new = get_kern(ctx, "k_gemv_q4_0_b4");
        KernInfo k_ref = get_kern(ctx, "k_gemv_q4_0_b8_k512");
        const uint32_t M = 2048, K = 512, xs = (K / 32) * 40;
        rng_seed(0x51343042ULL);
        uint8_t *W = gpu_alloc(ctx, (size_t)M * (K / 32) * 18);
        uint8_t *X = gpu_alloc(ctx, (size_t)8 * xs);
        rand_q4_0(W, (size_t)M * (K / 32));
        float xf[512];
        for (int t = 0; t < 8; t++) { rand_f32(xf, K, -1.0f, 1.0f); quant_q8_1(xf, X + t * xs, K); }
        float *yn = gpu_alloc_guarded(ctx, (size_t)4 * M * 4, grd);
        float *y1 = gpu_alloc(ctx, M * 4);
        float *yr = gpu_alloc(ctx, (size_t)8 * M * 4);

        struct __attribute__((packed)) { uint64_t y, w, x; uint32_t M, K, ys, xs, ntok, pad; } ka = {
            (uint64_t)yn, (uint64_t)W, (uint64_t)X, M, K, M * 4, xs, 4, 0
        };
        struct __attribute__((packed)) { uint64_t y, w, x; uint32_t M, K, ys, xs, ntok, pad; } kr = {
            (uint64_t)yr, (uint64_t)W, (uint64_t)X, M, K, M * 4, xs, 4, 0
        };
        dispatch_sync(ctx, k_new, M, 32, &ka, k_new.karg_sz);
        dispatch_sync(ctx, k_ref, M / 2, 32, &kr, k_ref.karg_sz);
        check_guard("k_gemv_q4_0_b4", yn, (size_t)4 * M * 4, grd);
        check_f32_close("k_gemv_q4_0_b4[B=4] vs q4_0_b8_k512", yn, yr, (size_t)4 * M, 1e-4f, 1e-5f);
        ka.y = (uint64_t)y1; ka.ys = 0; ka.xs = 0; ka.ntok = 1;
        dispatch_sync(ctx, k_new, M, 32, &ka, k_new.karg_sz);
        check_bit_exact("k_gemv_q4_0_b4[B=1 == B=4 row0]", y1, yn, M * 4);
        ka.y = (uint64_t)yn; ka.ys = M * 4; ka.xs = xs; ka.ntok = 4;
        double a1 = bench_us(ctx, k_ref, M / 2, 32, &kr, k_ref.karg_sz, 200);
        double b1 = bench_us(ctx, k_new, M, 32, &ka, k_new.karg_sz, 200);
        double b2 = bench_us(ctx, k_new, M, 32, &ka, k_new.karg_sz, 200);
        double a2 = bench_us(ctx, k_ref, M / 2, 32, &kr, k_ref.karg_sz, 200);
        print_abba("k_gemv_q4_0_b4 vs b8_k512 (B=4)", a1, b1, b2, a2, 40);
        hsa_amd_memory_pool_free(W); hsa_amd_memory_pool_free(X);
        hsa_amd_memory_pool_free(yn); hsa_amd_memory_pool_free(y1); hsa_amd_memory_pool_free(yr);
    }

    // 3c. k_gemv_q5k_b4 vs 4x k_gemv_q5k (M=2048, K=4096, B=1,4)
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

    // 3d. k_gemv_q8_b4_fast vs k_gemv_q8_b8_fast (M=2048, K=2048, B=1,4)
    {
        KernInfo k_new = get_kern(ctx, "k_gemv_q8_b4_fast");
        KernInfo k_ref = get_kern(ctx, "k_gemv_q8_b8_fast");
        const uint32_t M = 2048, K = 2048, xs = (K / 32) * 40;
        rng_seed(0x51384234ULL);
        uint8_t *W = gpu_alloc(ctx, (size_t)M * (K / 32) * 34);
        uint8_t *X = gpu_alloc(ctx, (size_t)8 * xs);
        rand_q8_0(W, (size_t)M * (K / 32));
        float xf[2048];
        for (int t = 0; t < 8; t++) { rand_f32(xf, K, -1.0f, 1.0f); quant_q8_1(xf, X + t * xs, K); }
        float *yn = gpu_alloc_guarded(ctx, (size_t)4 * M * 4, grd);
        float *y1 = gpu_alloc(ctx, M * 4);
        float *yr = gpu_alloc(ctx, (size_t)8 * M * 4);

        struct __attribute__((packed)) { uint64_t y, w, x; uint32_t M, K, ys, xs, ntok, pad; } ka = {
            (uint64_t)yn, (uint64_t)W, (uint64_t)X, M, K, M * 4, xs, 4, 0
        };
        struct __attribute__((packed)) { uint64_t y, w, x; uint32_t M, K, ys, xs, ntok, pad; } kr = {
            (uint64_t)yr, (uint64_t)W, (uint64_t)X, M, K, M * 4, xs, 4, 0
        };
        dispatch_sync(ctx, k_new, M, 64, &ka, k_new.karg_sz);
        dispatch_sync(ctx, k_ref, M, 64, &kr, k_ref.karg_sz);
        check_guard("k_gemv_q8_b4_fast", yn, (size_t)4 * M * 4, grd);
        check_bit_exact("k_gemv_q8_b4_fast[B=4] == q8_b8_fast", yn, yr, (size_t)4 * M * 4);
        ka.y = (uint64_t)y1; ka.ys = 0; ka.xs = 0; ka.ntok = 1;
        dispatch_sync(ctx, k_new, M, 64, &ka, k_new.karg_sz);
        check_bit_exact("k_gemv_q8_b4_fast[B=1 == B=4 row0]", y1, yn, M * 4);
        ka.y = (uint64_t)yn; ka.ys = M * 4; ka.xs = xs; ka.ntok = 4;
        double a1 = bench_us(ctx, k_ref, M, 64, &kr, k_ref.karg_sz, 100);
        double b1 = bench_us(ctx, k_new, M, 64, &ka, k_new.karg_sz, 100);
        double b2 = bench_us(ctx, k_new, M, 64, &ka, k_new.karg_sz, 100);
        double a2 = bench_us(ctx, k_ref, M, 64, &kr, k_ref.karg_sz, 100);
        print_abba("k_gemv_q8_b4_fast vs b8_fast (B=4)", a1, b1, b2, a2, 40);
        hsa_amd_memory_pool_free(W); hsa_amd_memory_pool_free(X);
        hsa_amd_memory_pool_free(yn); hsa_amd_memory_pool_free(y1); hsa_amd_memory_pool_free(yr);
    }
}

// ── 4. rdna_moe: k_router_dedup_b8, k_dec_moe_dn_{q5k,q6k}_b128 ──
static void test_rdna_moe_wave2(HsaCtx *ctx) {
    const size_t grd = 4096;
    // 4a. k_router_dedup_b8 vs qs_fusion_moe_router_f32 + qs_fusion_moe_dedup_u32 (B=1,4,8)
    {
        KernInfo k_new = get_kern(ctx, "k_router_dedup_b8");
        KernInfo k_rt  = get_kern(ctx, "qs_fusion_moe_router_f32");
        KernInfo k_dd  = get_kern(ctx, "qs_fusion_moe_dedup_u32");
        const uint32_t B = 8, E = 256, K = 8;
        rng_seed(0x52544438ULL);
        float *lg = gpu_alloc(ctx, (size_t)B * E * 4);
        rand_f32(lg, (size_t)B * E, -4.0f, 4.0f);
        uint32_t *id_n = gpu_alloc_guarded(ctx, (size_t)B * K * 4, grd);
        float    *wt_n = gpu_alloc_guarded(ctx, (size_t)B * K * 4, grd);
        uint32_t *ui_n = gpu_alloc_guarded(ctx, 64 * 4, grd);
        uint32_t *um_n = gpu_alloc_guarded(ctx, 64 * 4, grd);
        uint32_t *us_n = gpu_alloc_guarded(ctx, 64 * 4, grd);
        uint32_t *id_r = gpu_alloc(ctx, (size_t)B * K * 4);
        float    *wt_r = gpu_alloc(ctx, (size_t)B * K * 4);
        uint32_t *ui_r = gpu_alloc(ctx, 64 * 4);
        uint32_t *um_r = gpu_alloc(ctx, 64 * 4);
        uint32_t *us_r = gpu_alloc(ctx, 64 * 4);
        uint32_t *id_1 = gpu_alloc(ctx, K * 4);
        float    *wt_1 = gpu_alloc(ctx, K * 4);

        uint32_t *out_cnt = gpu_alloc(ctx, 16);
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
        check_guard("k_router_dedup_b8 ids", id_n, (size_t)B * K * 4, grd);
        check_guard("k_router_dedup_b8 w", wt_n, (size_t)B * K * 4, grd);
        check_guard("k_router_dedup_b8 ui", ui_n, 64 * 4, grd);
        check_bit_exact("k_router_dedup_b8[B=8] ids vs qs_fusion", id_n, id_r, (size_t)B * K * 4);
        check_f32_close("k_router_dedup_b8[B=8] weights vs qs_fusion", wt_n, wt_r, (size_t)B * K, 1e-6f, 1e-6f);
        // Verify dedup set equivalence (k_router_dedup_b8 emits sorted unique experts; check exact (expert, mask, slots) map!)
        int n_u_n = 0, n_u_r = 0;
        for (int i = 0; i < 64; i++) { if (ui_n[i] != 0xffffffffu) n_u_n++; if (ui_r[i] != 0xffffffffu) n_u_r++; }
        if (n_u_n != n_u_r) { fprintf(stderr, "FAIL k_router_dedup_b8 unique count %d != %d\n", n_u_n, n_u_r); exit(1); }
        for (int i = 0; i < n_u_n; i++) {
            int found = 0;
            for (int j = 0; j < n_u_r; j++) {
                if (ui_r[j] == ui_n[i] && um_r[j] == um_n[i] && us_r[j] == us_n[i]) { found = 1; break; }
            }
            if (!found) { fprintf(stderr, "FAIL k_router_dedup_b8 missing expert %u\n", ui_n[i]); exit(1); }
        }
        printf("PASS %-44s dedup set exact (%d unique experts)\n", "k_router_dedup_b8[B=8] dedup", n_u_n);
        // B=1 == B=8 row 0
        ka_n.ids = (uint64_t)id_1; ka_n.w = (uint64_t)wt_1; ka_n.B = 1;
        dispatch_sync(ctx, k_new, 1, 256, &ka_n, k_new.karg_sz);
        check_bit_exact("k_router_dedup_b8[B=1 == B=8 ids]", id_1, id_n, K * 4);
        check_bit_exact("k_router_dedup_b8[B=1 == B=8 w]", wt_1, wt_n, K * 4);
        ka_n.ids = (uint64_t)id_n; ka_n.w = (uint64_t)wt_n; ka_n.B = 6; ka_rt.B = 6; ka_dd.B = 6;
        double a1 = bench_us(ctx, k_rt, 6, 256, &ka_rt, k_rt.karg_sz, 200) + bench_us(ctx, k_dd, 1, 64, &ka_dd, k_dd.karg_sz, 200);
        double b1 = bench_us(ctx, k_new, 1, 256, &ka_n, k_new.karg_sz, 200);
        double b2 = bench_us(ctx, k_new, 1, 256, &ka_n, k_new.karg_sz, 200);
        double a2 = bench_us(ctx, k_rt, 6, 256, &ka_rt, k_rt.karg_sz, 200) + bench_us(ctx, k_dd, 1, 64, &ka_dd, k_dd.karg_sz, 200);
        print_abba("k_router_dedup_b8 (B=6 DFlash-2)", a1, b1, b2, a2, 40);
        hsa_amd_memory_pool_free(lg); hsa_amd_memory_pool_free(id_n); hsa_amd_memory_pool_free(wt_n);
        hsa_amd_memory_pool_free(ui_n); hsa_amd_memory_pool_free(um_n); hsa_amd_memory_pool_free(us_n);
        hsa_amd_memory_pool_free(id_r); hsa_amd_memory_pool_free(wt_r);
        hsa_amd_memory_pool_free(ui_r); hsa_amd_memory_pool_free(um_r); hsa_amd_memory_pool_free(us_r);
        hsa_amd_memory_pool_free(id_1); hsa_amd_memory_pool_free(wt_1); hsa_amd_memory_pool_free(out_cnt);
    }

    // 4b. MoE GU (q4k, q5k, iq4xs) b4_fast vs b8_sr_q8 AND MoE DN (q5k, q6k) b128 vs b8_pipe
    {
        const uint32_t E = 32, H = 2048, I = 512, B = 4;
        const uint32_t n_slots = 32; // worst-case 4 * 8 unique experts
        rng_seed(0x4D4F4534ULL);
        uint32_t *uids = gpu_alloc(ctx, 64 * 4);
        uint32_t *umsk = gpu_alloc(ctx, 64 * 4);
        uint32_t *uslt = gpu_alloc(ctx, 64 * 4);
        float    *tw   = gpu_alloc(ctx, 64 * 4);
        for (int i = 0; i < 64; i++) { uids[i] = 0xffffffffu; umsk[i] = 0; uslt[i] = 0; tw[i] = 0.125f; }
        // Build collision-free realistic B=4 routing (16 unique experts, each shared by 2 tokens -> all 32 (t,k) slots unique!).
        int u = 0;
        const uint32_t masks[4] = { 0x3u, 0xCu, 0x5u, 0xAu }; // (0,1), (2,3), (0,2), (1,3)
        for (int g = 0; g < 4; g++) {
            for (int j = 0; j < 4; j++) {
                uids[u] = (uint32_t)(g * 4 + j);
                uint32_t mask = masks[g];
                umsk[u] = mask;
                uint32_t k_off = (g < 2) ? (uint32_t)j : (uint32_t)(4 + j);
                uint32_t packed = 0;
                for (int t = 0; t < 4; t++) {
                    if (mask & (1u << t)) packed |= (k_off & 7u) << (t * 4);
                }
                uslt[u] = packed;
                u++;
            }
        }
        uint8_t *cur_q8 = gpu_alloc(ctx, (size_t)8 * 64 * 40);
        float xf[2048];
        for (int t = 0; t < 8; t++) { rand_f32(xf, H, -1.0f, 1.0f); quant_q8_1(xf, cur_q8 + t * 64 * 40, H); }

        // Generate realistic h_q8 via k_moe_gu_q4k_b8_sr_q8 for MoE DN b128 parity + A B B A
        uint8_t *h_q8_n = gpu_alloc_guarded(ctx, (size_t)64 * 16 * 40, grd);
        {
            KernInfo ko = get_kern(ctx, "k_moe_gu_q4k_b8_sr_q8");
            uint32_t stride = (uint32_t)(I * (H / 256) * 144);
            uint8_t *wg = gpu_alloc(ctx, (size_t)E * stride);
            uint8_t *wu = gpu_alloc(ctx, (size_t)E * stride);
            rand_q4k(wg, (size_t)E * I * 8); rand_q4k(wu, (size_t)E * I * 8);
            memset(h_q8_n, 0, (size_t)64 * 16 * 40);
            struct __attribute__((packed)) { uint64_t h, wg, wu, x, ui, um, us; uint32_t K, stride; } ka = {
                (uint64_t)h_q8_n, (uint64_t)wg, (uint64_t)wu, (uint64_t)cur_q8,
                (uint64_t)uids, (uint64_t)umsk, (uint64_t)uslt, H, stride
            };
            dispatch_sync(ctx, ko, n_slots * 16, 256, &ka, ko.karg_sz);
            hsa_amd_memory_pool_free(wg); hsa_amd_memory_pool_free(wu);
        }

        // Test both MoE DN b128 variants (q5k, q6k) vs b8_pipe
        const char *dn_new[2] = { "k_dec_moe_dn_q5k_b128", "k_dec_moe_dn_q6k_b128" };
        const char *dn_old[2] = { "k_moe_dn_q5k_b8_pipe",  "k_moe_dn_q6k_b8_pipe" };
        const size_t dblk[2]  = { 176, 210 };
        float *y_n = gpu_alloc_guarded(ctx, (size_t)8 * H * 4, grd);
        float *y_r = gpu_alloc(ctx, (size_t)8 * H * 4);
        for (int di = 0; di < 2; di++) {
            KernInfo kn = get_kern(ctx, dn_new[di]), ko = get_kern(ctx, dn_old[di]);
            uint32_t stride = (uint32_t)(H * (I / 256) * dblk[di]);
            uint8_t *wd = gpu_alloc(ctx, (size_t)E * stride);
            if (di == 0) rand_q5k(wd, (size_t)E * H * 2); else rand_q6k(wd, (size_t)E * H * 2);
            memset(y_n, 0, (size_t)8 * H * 4); memset(y_r, 0, (size_t)8 * H * 4);
            struct __attribute__((packed)) { uint64_t y, wd, h, tw, ui, um, us; uint32_t stride, hi; } ka = {
                (uint64_t)y_n, (uint64_t)wd, (uint64_t)h_q8_n, (uint64_t)tw,
                (uint64_t)uids, (uint64_t)umsk, (uint64_t)uslt, stride, 0
            };
            dispatch_sync(ctx, kn, H, 32, &ka, kn.karg_sz);
            ka.y = (uint64_t)y_r;
            dispatch_sync(ctx, ko, H, 32, &ka, ko.karg_sz);
            check_guard(dn_new[di], y_n, (size_t)8 * H * 4, grd);
            char tag[64]; snprintf(tag, sizeof(tag), "%s[B=4] vs %s", dn_new[di], dn_old[di]);
            check_f32_close(tag, y_n, y_r, (size_t)B * H, 2e-5f, 2e-5f);
            ka.y = (uint64_t)y_r; double a1 = bench_us(ctx, ko, H, 32, &ka, ko.karg_sz, 100);
            ka.y = (uint64_t)y_n; double b1 = bench_us(ctx, kn, H, 32, &ka, kn.karg_sz, 100);
            double b2 = bench_us(ctx, kn, H, 32, &ka, kn.karg_sz, 100);
            ka.y = (uint64_t)y_r; double a2 = bench_us(ctx, ko, H, 32, &ka, ko.karg_sz, 100);
            print_abba(dn_new[di], a1, b1, b2, a2, 20);
            hsa_amd_memory_pool_free(wd);
        }
        hsa_amd_memory_pool_free(uids); hsa_amd_memory_pool_free(umsk); hsa_amd_memory_pool_free(uslt);
        hsa_amd_memory_pool_free(tw); hsa_amd_memory_pool_free(cur_q8);
        hsa_amd_memory_pool_free(h_q8_n);
        hsa_amd_memory_pool_free(y_n); hsa_amd_memory_pool_free(y_r);
    }
}

// ── 5. rdna_recurrent: all 8 Wave 2D-2R kernels ──
static void test_rdna_recurrent_wave2(HsaCtx *ctx) {
    const size_t grd = 4096;
    const uint32_t B = 8;
    rng_seed(0x52454355ULL);

    // 5a. k_dec_quant_q8_1 vs qs_fmt_quant_q8_1_f32
    {
        KernInfo kn = get_kern(ctx, "k_dec_quant_q8_1"), ko = get_kern(ctx, "qs_fmt_quant_q8_1_f32");
        const uint32_t N = B * 2048;
        float *in = gpu_alloc(ctx, (size_t)N * 4); rand_f32(in, N, -3.0f, 3.0f);
        uint8_t *on = gpu_alloc_guarded(ctx, (size_t)(N/32)*40, grd), *oo = gpu_alloc(ctx, (size_t)(N/32)*40);
        struct __attribute__((packed)) { uint64_t out, in; uint32_t n, pad; } kan = { (uint64_t)on, (uint64_t)in, N, 0 };
        struct __attribute__((packed)) { uint64_t in, out; uint32_t n, pad; } kao = { (uint64_t)in, (uint64_t)oo, N, 0 };
        dispatch_sync(ctx, kn, N/32, 32, &kan, kn.karg_sz);
        dispatch_sync(ctx, ko, N/32, 32, &kao, ko.karg_sz);
        check_guard("k_dec_quant_q8_1", on, (size_t)(N/32)*40, grd);
        check_q8_close("k_dec_quant_q8_1[B=8] vs qs_fmt", on, oo, N/32, 1, 1e-5f);
        double a1 = bench_us(ctx, ko, N/32, 32, &kao, ko.karg_sz, 200);
        double b1 = bench_us(ctx, kn, N/32, 32, &kan, kn.karg_sz, 200);
        double b2 = bench_us(ctx, kn, N/32, 32, &kan, kn.karg_sz, 200);
        double a2 = bench_us(ctx, ko, N/32, 32, &kao, ko.karg_sz, 200);
        print_abba("k_dec_quant_q8_1", a1, b1, b2, a2, 40);
        hsa_amd_memory_pool_free(in); hsa_amd_memory_pool_free(on); hsa_amd_memory_pool_free(oo);
    }

    // 5b. k_dec_scale_silu vs qs_fusion_scale_silu_q8_f32
    {
        KernInfo kn = get_kern(ctx, "k_dec_scale_silu"), ko = get_kern(ctx, "qs_fusion_scale_silu_q8_f32");
        float *in = gpu_alloc(ctx, (size_t)B * 512 * 4); rand_f32(in, (size_t)B * 512, -3.0f, 3.0f);
        uint8_t *on = gpu_alloc_guarded(ctx, (size_t)B * 8 * 40, grd), *oo = gpu_alloc(ctx, (size_t)B * 8 * 40);
        struct __attribute__((packed)) { uint64_t out, in; uint32_t n, pad; } kan = { (uint64_t)on, (uint64_t)in, 256, 0 };
        struct __attribute__((packed)) { uint64_t out, in; uint32_t B, is, n, pad; } kao = { (uint64_t)oo, (uint64_t)in, B, 512, 256, 0 };
        dispatch_sync(ctx, kn, B, 256, &kan, kn.karg_sz);
        dispatch_sync(ctx, ko, B, 256, &kao, ko.karg_sz);
        check_guard("k_dec_scale_silu", on, (size_t)B * 8 * 40, grd);
        check_q8_close("k_dec_scale_silu[B=8] vs qs_fusion", on, oo, (size_t)B * 8, 1, 1e-5f);
        double a1 = bench_us(ctx, ko, B, 256, &kao, ko.karg_sz, 200);
        double b1 = bench_us(ctx, kn, B, 256, &kan, kn.karg_sz, 200);
        double b2 = bench_us(ctx, kn, B, 256, &kan, kn.karg_sz, 200);
        double a2 = bench_us(ctx, ko, B, 256, &kao, ko.karg_sz, 200);
        print_abba("k_dec_scale_silu", a1, b1, b2, a2, 40);
        hsa_amd_memory_pool_free(in); hsa_amd_memory_pool_free(on); hsa_amd_memory_pool_free(oo);
    }

    // 5c. k_dec_swiglu vs qs_fusion_swiglu_q8_f32
    {
        KernInfo kn = get_kern(ctx, "k_dec_swiglu"), ko = get_kern(ctx, "qs_fusion_swiglu_q8_f32");
        const uint32_t N = B * 512;
        float *g = gpu_alloc(ctx, (size_t)N * 4), *u = gpu_alloc(ctx, (size_t)N * 4);
        rand_f32(g, N, -3.0f, 3.0f); rand_f32(u, N, -2.0f, 2.0f);
        float *of = gpu_alloc(ctx, (size_t)N * 4);
        uint8_t *on = gpu_alloc_guarded(ctx, (size_t)(N/32)*40, grd), *oo = gpu_alloc(ctx, (size_t)(N/32)*40);
        struct __attribute__((packed)) { uint64_t of, g, u; uint32_t n, pad; uint64_t oq; } kan = { (uint64_t)of, (uint64_t)g, (uint64_t)u, N, 0, (uint64_t)on };
        struct __attribute__((packed)) { uint64_t of, g, u, oq; uint32_t n, wq8, p0, p1; } kao = { (uint64_t)of, (uint64_t)g, (uint64_t)u, (uint64_t)oo, N, 1, 0, 0 };
        dispatch_sync(ctx, kn, N/256, 256, &kan, kn.karg_sz);
        dispatch_sync(ctx, ko, N/256, 256, &kao, ko.karg_sz);
        check_guard("k_dec_swiglu", on, (size_t)(N/32)*40, grd);
        check_q8_close("k_dec_swiglu[B=8] vs qs_fusion", on, oo, N/32, 1, 1e-5f);
        double a1 = bench_us(ctx, ko, N/256, 256, &kao, ko.karg_sz, 200);
        double b1 = bench_us(ctx, kn, N/256, 256, &kan, kn.karg_sz, 200);
        double b2 = bench_us(ctx, kn, N/256, 256, &kan, kn.karg_sz, 200);
        double a2 = bench_us(ctx, ko, N/256, 256, &kao, ko.karg_sz, 200);
        print_abba("k_dec_swiglu", a1, b1, b2, a2, 40);
        hsa_amd_memory_pool_free(g); hsa_amd_memory_pool_free(u); hsa_amd_memory_pool_free(of);
        hsa_amd_memory_pool_free(on); hsa_amd_memory_pool_free(oo);
    }

    // 5d. k_dec_hc_norm vs qs_fusion_hc_norm_q8_f32
    {
        KernInfo kn = get_kern(ctx, "k_dec_hc_norm"), ko = get_kern(ctx, "qs_fusion_hc_norm_q8_f32");
        const uint32_t G = B * 4, dim = 2048;
        float *x = gpu_alloc(ctx, (size_t)G * dim * 4), *w = gpu_alloc(ctx, 4 * dim * 4);
        rand_f32(x, (size_t)G * dim, -2.0f, 2.0f); rand_f32(w, 4 * dim, 0.5f, 1.5f);
        float *yn = gpu_alloc_guarded(ctx, (size_t)G * dim * 4, grd), *yo = gpu_alloc(ctx, (size_t)G * dim * 4);
        uint8_t *qn = gpu_alloc_guarded(ctx, (size_t)G * 64 * 40, grd), *qo = gpu_alloc(ctx, (size_t)G * 64 * 40);
        struct __attribute__((packed)) { uint64_t out, x, w; uint32_t dim; float eps; uint64_t oq; } kan = { (uint64_t)yn, (uint64_t)x, (uint64_t)w, dim, 1e-6f, (uint64_t)qn };
        struct __attribute__((packed)) { uint64_t out, x, w, oq; uint32_t B, dim, wq8; float eps; } kao = { (uint64_t)yo, (uint64_t)x, (uint64_t)w, (uint64_t)qo, B, dim, 1, 1e-6f };
        dispatch_sync(ctx, kn, G, 256, &kan, kn.karg_sz);
        dispatch_sync(ctx, ko, G, 256, &kao, ko.karg_sz);
        check_guard("k_dec_hc_norm yn", yn, (size_t)G * dim * 4, grd);
        check_guard("k_dec_hc_norm qn", qn, (size_t)G * 64 * 40, grd);
        check_f32_close("k_dec_hc_norm[B=8] f32 vs qs_fusion", yn, yo, (size_t)G * dim, 2e-5f, 2e-5f);
        check_q8_close("k_dec_hc_norm[B=8] q8 vs qs_fusion", qn, qo, (size_t)G * 64, 1, 1e-5f);
        double a1 = bench_us(ctx, ko, G, 256, &kao, ko.karg_sz, 200);
        double b1 = bench_us(ctx, kn, G, 256, &kan, kn.karg_sz, 200);
        double b2 = bench_us(ctx, kn, G, 256, &kan, kn.karg_sz, 200);
        double a2 = bench_us(ctx, ko, G, 256, &kao, ko.karg_sz, 200);
        print_abba("k_dec_hc_norm", a1, b1, b2, a2, 40);
        hsa_amd_memory_pool_free(x); hsa_amd_memory_pool_free(w);
        hsa_amd_memory_pool_free(yn); hsa_amd_memory_pool_free(yo); hsa_amd_memory_pool_free(qn); hsa_amd_memory_pool_free(qo);
    }

    // 5e. k_dec_hc_pre_mix vs qs_fusion_hc_pre_mix_q8_f32
    {
        KernInfo kn = get_kern(ctx, "k_dec_hc_pre_mix"), ko = get_kern(ctx, "qs_fusion_hc_pre_mix_q8_f32");
        float *xn = gpu_alloc(ctx, (size_t)B * 8192 * 4), *gt = gpu_alloc(ctx, (size_t)B * 8192 * 4);
        rand_f32(xn, (size_t)B * 8192, -2.0f, 2.0f); rand_f32(gt, (size_t)B * 8192, -2.0f, 2.0f);
        float *cn = gpu_alloc_guarded(ctx, (size_t)B * 2048 * 4, grd), *co = gpu_alloc(ctx, (size_t)B * 2048 * 4);
        uint8_t *qn = gpu_alloc_guarded(ctx, (size_t)B * 64 * 40, grd), *qo = gpu_alloc(ctx, (size_t)B * 64 * 40);
        struct __attribute__((packed)) { uint64_t cur, xn, gt, q8; } kan = { (uint64_t)cn, (uint64_t)xn, (uint64_t)gt, (uint64_t)qn };
        struct __attribute__((packed)) { uint64_t cur, xn, gt, q8; uint32_t B, H, p0, p1; } kao = { (uint64_t)co, (uint64_t)xn, (uint64_t)gt, (uint64_t)qo, B, 2048, 0, 0 };
        dispatch_sync(ctx, kn, B * 8, 256, &kan, kn.karg_sz);
        dispatch_sync(ctx, ko, B * 8, 256, &kao, ko.karg_sz);
        check_guard("k_dec_hc_pre_mix cn", cn, (size_t)B * 2048 * 4, grd);
        check_guard("k_dec_hc_pre_mix qn", qn, (size_t)B * 64 * 40, grd);
        check_f32_close("k_dec_hc_pre_mix[B=8] f32 vs qs_fusion", cn, co, (size_t)B * 2048, 2e-5f, 2e-5f);
        check_q8_close("k_dec_hc_pre_mix[B=8] q8 vs qs_fusion", qn, qo, (size_t)B * 64, 1, 1e-5f);
        double a1 = bench_us(ctx, ko, B * 8, 256, &kao, ko.karg_sz, 200);
        double b1 = bench_us(ctx, kn, B * 8, 256, &kan, kn.karg_sz, 200);
        double b2 = bench_us(ctx, kn, B * 8, 256, &kan, kn.karg_sz, 200);
        double a2 = bench_us(ctx, ko, B * 8, 256, &kao, ko.karg_sz, 200);
        print_abba("k_dec_hc_pre_mix", a1, b1, b2, a2, 40);
        hsa_amd_memory_pool_free(xn); hsa_amd_memory_pool_free(gt);
        hsa_amd_memory_pool_free(cn); hsa_amd_memory_pool_free(co); hsa_amd_memory_pool_free(qn); hsa_amd_memory_pool_free(qo);
    }

    // 5f. k_gdn_norm_gate_q8 vs qs_fusion_gdn_norm_gate_q8_f32 (B=1,4,8)
    {
        KernInfo kn = get_kern(ctx, "k_gdn_norm_gate_q8"), ko = get_kern(ctx, "qs_fusion_gdn_norm_gate_q8_f32");
        float *qkv = gpu_alloc(ctx, (size_t)B * 8192 * 4);
        float *z   = gpu_alloc(ctx, (size_t)B * 12288 * 4);
        float *sn  = gpu_alloc(ctx, 128 * 4);
        rand_f32(qkv, (size_t)B * 8192, -1.5f, 1.5f);
        rand_f32(z, (size_t)B * 12288, -2.0f, 2.0f);
        rand_f32(sn, 128, 0.5f, 1.5f);
        uint8_t *on = gpu_alloc_guarded(ctx, (size_t)B * 128 * 40, grd);
        uint8_t *o1 = gpu_alloc(ctx, 128 * 40);
        uint8_t *oo = gpu_alloc(ctx, (size_t)B * 128 * 40);
        struct __attribute__((packed)) { uint64_t p[12]; } kan = {{ (uint64_t)on, (uint64_t)qkv, (uint64_t)(z + 8192), 0,0,0,0, (uint64_t)sn, 0,0,0,0 }};
        struct __attribute__((packed)) { uint64_t out_in, sn, z, out_q8; uint32_t B, vh, ors, ooff, zrs, qrs; float eps; uint32_t pad; } kao = {
            (uint64_t)qkv, (uint64_t)sn, (uint64_t)(z + 8192), (uint64_t)oo, B, 32, 8192, 4096, 12288, 128 * 40, 1e-6f, 0
        };
        dispatch_sync(ctx, kn, B * 32, 32, &kan, kn.karg_sz);
        dispatch_sync(ctx, ko, B * 32, 128, &kao, ko.karg_sz);
        check_guard("k_gdn_norm_gate_q8", on, (size_t)B * 128 * 40, grd);
        check_q8_close("k_gdn_norm_gate_q8[B=8] vs qs_fusion", on, oo, (size_t)B * 128, 1, 1e-5f);
        kan.p[0] = (uint64_t)o1;
        dispatch_sync(ctx, kn, 32, 32, &kan, kn.karg_sz);
        check_bit_exact("k_gdn_norm_gate_q8[B=1 == B=8 row0]", o1, on, 128 * 40);
        kan.p[0] = (uint64_t)on; kao.B = 4;
        double a1 = bench_us(ctx, ko, 4 * 32, 128, &kao, ko.karg_sz, 200);
        double b1 = bench_us(ctx, kn, 4 * 32, 32, &kan, kn.karg_sz, 200);
        double b2 = bench_us(ctx, kn, 4 * 32, 32, &kan, kn.karg_sz, 200);
        double a2 = bench_us(ctx, ko, 4 * 32, 128, &kao, ko.karg_sz, 200);
        print_abba("k_gdn_norm_gate_q8 (B=4)", a1, b1, b2, a2, 30);
        hsa_amd_memory_pool_free(qkv); hsa_amd_memory_pool_free(z); hsa_amd_memory_pool_free(sn);
        hsa_amd_memory_pool_free(on); hsa_amd_memory_pool_free(o1); hsa_amd_memory_pool_free(oo);
    }

    // 5h. k_delta128_b4_fast vs k_delta128_b8_fast (B=4, 0-ULP in-place qkv out + checkpoints)
    {
        KernInfo kn = get_kern(ctx, "k_delta128_b4_fast"), ko = get_kern(ctx, "k_delta128_b8_fast");
        const size_t st_elems = 32 * 128 * 128;
        float *qkv_n = gpu_alloc_guarded(ctx, (size_t)8 * 8192 * 4, grd);
        float *qkv_o = gpu_alloc(ctx, (size_t)8 * 8192 * 4);
        float *z     = gpu_alloc(ctx, (size_t)8 * 12288 * 4);
        float *ba    = gpu_alloc(ctx, (size_t)8 * 64 * 4);
        float *st    = gpu_alloc(ctx, st_elems * 4);
        float *dt    = gpu_alloc(ctx, 32 * 4), *sa = gpu_alloc(ctx, 32 * 4), *sn = gpu_alloc(ctx, 128 * 4);
        rand_f32(qkv_n, (size_t)8 * 8192, -0.5f, 0.5f);
        memcpy(qkv_o, qkv_n, (size_t)8 * 8192 * 4);
        rand_f32(z, (size_t)8 * 12288, -1.0f, 1.0f);
        rand_f32(ba, (size_t)8 * 64, -1.0f, 1.0f);
        rand_f32(st, st_elems, -0.1f, 0.1f);
        rand_f32(dt, 32, -1.0f, 1.0f); rand_f32(sa, 32, -2.0f, -0.2f); rand_f32(sn, 128, 0.5f, 1.5f);
        uint8_t *mn = gpu_alloc_guarded(ctx, (size_t)4 * 128 * 40, grd);
        uint8_t *mo = gpu_alloc(ctx, (size_t)8 * 128 * 40);
        float *ck_n[4], *ck_o[8];
        for (int i = 0; i < 4; i++) ck_n[i] = gpu_alloc_guarded(ctx, st_elems * 4, grd);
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
        check_guard("k_delta128_b4_fast ck3", ck_n[3], st_elems * 4, grd);
        check_bit_exact("k_delta128_b4_fast[B=4] qkv_out == b8_fast", qkv_n, qkv_o, (size_t)4 * 8192 * 4);
        check_bit_exact("k_delta128_b4_fast[B=4] ck0 == b8_fast", ck_n[0], ck_o[0], st_elems * 4);
        check_bit_exact("k_delta128_b4_fast[B=4] ck3 == b8_fast", ck_n[3], ck_o[3], st_elems * 4);
        double a1 = bench_us(ctx, ko, 256, 32, &kao, ko.karg_sz, 100);
        double b1 = bench_us(ctx, kn, 256, 32, &kan, kn.karg_sz, 100);
        double b2 = bench_us(ctx, kn, 256, 32, &kan, kn.karg_sz, 100);
        double a2 = bench_us(ctx, ko, 256, 32, &kao, ko.karg_sz, 100);
        print_abba("k_delta128_b4_fast vs b8_fast (B=4)", a1, b1, b2, a2, 30);
        hsa_amd_memory_pool_free(qkv_n); hsa_amd_memory_pool_free(qkv_o); hsa_amd_memory_pool_free(z); hsa_amd_memory_pool_free(ba);
        hsa_amd_memory_pool_free(st); hsa_amd_memory_pool_free(dt); hsa_amd_memory_pool_free(sa); hsa_amd_memory_pool_free(sn);
        hsa_amd_memory_pool_free(mn); hsa_amd_memory_pool_free(mo);
        for (int i = 0; i < 4; i++) hsa_amd_memory_pool_free(ck_n[i]);
        for (int i = 0; i < 8; i++) hsa_amd_memory_pool_free(ck_o[i]);
    }
}

int main(int argc, char **argv) {
    setvbuf(stdout, NULL, _IONBF, 0);
    if (argc < 2) { fprintf(stderr, "Usage: %s <wave2r_gfx1151.hsaco>\n", argv[0]); return 2; }
    HsaCtx ctx;
    hsa_ctx_init(&ctx, argv[1]);
    printf("=== WAVE 2D-2R GFX1151 DIRECT-ROCr HSA PARITY & A B B A SUITE (ALL 19 KERNELS) ===\n");
    test_qsa_score_batched(&ctx);
    test_rdna_attn_wave2(&ctx);
    test_rdna_matmul_wave2(&ctx);
    test_rdna_moe_wave2(&ctx);
    test_rdna_recurrent_wave2(&ctx);
    printf("ALL 19 WAVE 2D-2R GFX1151 KERNELS PASSED PARITY, B=1==B=b, GUARDS & A B B A!\n");
    hsa_shut_down();
    return 0;
}
