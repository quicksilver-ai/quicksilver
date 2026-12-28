// SPDX-License-Identifier: Apache-2.0
// Direct-ROCr HSA parity & #204 0-ULP bit-identity runner for all 6 Wave 2A ROCm/plasm 63fd4bb
// gfx1151 decode kernels:
//   1. k_gemv_bf16          (rdna_matmul: B=1,4,8 vs f64 ref + 0-ULP B=1 == B=4 == B=8)
//   2. k_gemv_q8_b4_k256    (rdna_matmul: B=4 fused HC up+mix vs f64 ref + 0-ULP vs k_hc_up_mix_b8)
//   3. k_dec_q8hc_k8192     (rdna_matmul: B=1,4 HC down vs f64 ref + 0-ULP B=1 == B=4)
//   4. k_gemv_q4_0_b4_fast  (rdna_matmul: K=2048 & K=4096 B=4 vs f64 ref + 0-ULP vs k_gemv_q4_0_b8_fast)
//   5. k_dec_hc_comb_norm   (rdna_recurrent: B=1,4,8 shexp=0 & shexp!=0 vs f64 ref + 0-ULP B=1 == B=4 == B=8)
//   6. k_dec_router_dedup   (rdna_moe: B=1..4 ties + dedup[48] bit-exact + 0-ULP B=1 == B=4 + planted reject)
#include "rdna-hsa-parity-common.h"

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
        uint16_t d = f32_to_f16(rng_f(0.002f, 0.012f));
        memcpy(q, &d, 2);
        for (int i = 0; i < 32; i++) q[2 + i] = (uint8_t)(int8_t)((int)(rng_u32() % 255) - 127);
    }
}
static void rand_bf16(uint16_t *p, size_t n) {
    for (size_t i = 0; i < n; i++) {
        float v = rng_f(-0.3f, 0.3f);
        uint32_t u; memcpy(&u, &v, 4);
        p[i] = (uint16_t)((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
    }
}
static void deq_q4_0_row(const uint8_t *row, double *out, int K) {
    for (int b = 0; b < K / 32; b++) {
        const uint8_t *p = row + (size_t)b * 18;
        uint16_t dh; memcpy(&dh, p, 2); double d = f16_to_f64(dh);
        for (int i = 0; i < 16; i++) {
            out[b * 32 + i]      = d * ((int)(p[2 + i] & 0xf) - 8);
            out[b * 32 + i + 16] = d * ((int)(p[2 + i] >> 4) - 8);
        }
    }
}
static void deq_q8_0_row(const uint8_t *row, double *out, int K) {
    for (int b = 0; b < K / 32; b++) {
        const uint8_t *p = row + (size_t)b * 34;
        uint16_t dh; memcpy(&dh, p, 2); double d = f16_to_f64(dh);
        for (int i = 0; i < 32; i++) out[b * 32 + i] = d * (double)(int8_t)p[2 + i];
    }
}
static void require_bit_exact(const char *tag, const void *a, const void *b, size_t nbytes) {
    if (memcmp(a, b, nbytes) != 0) {
        fprintf(stderr, "FAIL %-48s 0-ULP BIT-IDENTITY MISMATCH (%zu B)\n", tag, nbytes);
        exit(1);
    }
    printf("PASS %-48s 0-ULP bit_exact=1 (%zu B)\n", tag, nbytes);
}

static void test_gemv_bf16(HsaCtx *ctx) {
    KernInfo k = get_kern(ctx, "k_gemv_bf16");
    const int ms[2] = { 256, 640 };
    const int K = 2048;
    for (int mi = 0; mi < 2; mi++) {
        int M = ms[mi];
        rng_seed(0xBF160001ULL ^ (uint64_t)M);
        uint16_t *W = gpu_alloc(ctx, (size_t)M * K * 2);
        float *X = gpu_alloc(ctx, (size_t)8 * K * 4);
        rand_bf16(W, (size_t)M * K);
        for (int i = 0; i < 8 * K; i++) X[i] = rng_f(-1.0f, 1.0f);

        size_t grd = 4096;
        float *Y1 = gpu_alloc_guarded(ctx, (size_t)M * 4, grd);
        float *Y4 = gpu_alloc_guarded(ctx, (size_t)4 * M * 4, grd);
        float *Y8 = gpu_alloc_guarded(ctx, (size_t)8 * M * 4, grd);

        struct __attribute__((packed)) { uint64_t y, w, x; uint32_t M, K, ys, xs, ntok, pad; } ka;
        ka = (typeof(ka)){ (uint64_t)Y1, (uint64_t)W, (uint64_t)X, (uint32_t)M, (uint32_t)K, 0, (uint32_t)K * 4, 1, 0 };
        dispatch_sync(ctx, k, (uint32_t)M, 32, &ka, k.karg_sz);
        ka = (typeof(ka)){ (uint64_t)Y4, (uint64_t)W, (uint64_t)X, (uint32_t)M, (uint32_t)K, (uint32_t)M * 4, (uint32_t)K * 4, 4, 0 };
        dispatch_sync(ctx, k, (uint32_t)M, 32, &ka, k.karg_sz);
        ka = (typeof(ka)){ (uint64_t)Y8, (uint64_t)W, (uint64_t)X, (uint32_t)M, (uint32_t)K, (uint32_t)M * 4, (uint32_t)K * 4, 8, 0 };
        dispatch_sync(ctx, k, (uint32_t)M, 32, &ka, k.karg_sz);

        char tag[96];
        snprintf(tag, sizeof(tag), "k_gemv_bf16[M=%d,B=1/4/8]", M);
        check_guard(tag, Y1, (size_t)M * 4, grd);
        check_guard(tag, Y4, (size_t)4 * M * 4, grd);
        check_guard(tag, Y8, (size_t)8 * M * 4, grd);

        double *ref = malloc((size_t)8 * M * sizeof(double));
        for (int t = 0; t < 8; t++) for (int m = 0; m < M; m++) {
            double acc = 0.0;
            for (int ki = 0; ki < K; ki++) acc += bf16_to_f64(W[(size_t)m * K + ki]) * (double)X[(size_t)t * K + ki];
            ref[(size_t)t * M + m] = acc;
        }
        require_pass(tag, eval_err(Y8, ref, (size_t)8 * M, 1e-5, 1e-4, 1e-4), (size_t)8 * M);
        snprintf(tag, sizeof(tag), "k_gemv_bf16[M=%d] #204 B=1 vs B=4 row0", M);
        require_bit_exact(tag, Y1, Y4, (size_t)M * 4);
        snprintf(tag, sizeof(tag), "k_gemv_bf16[M=%d] #204 B=1 vs B=8 row0", M);
        require_bit_exact(tag, Y1, Y8, (size_t)M * 4);

        free(ref);
        hsa_amd_memory_pool_free(W); hsa_amd_memory_pool_free(X);
        hsa_amd_memory_pool_free(Y1); hsa_amd_memory_pool_free(Y4); hsa_amd_memory_pool_free(Y8);
    }
}

static void test_hc_up_mix_b4(HsaCtx *ctx) {
    KernInfo k_new = get_kern(ctx, "k_gemv_q8_b4_k256");
    KernInfo k_ref = get_kern(ctx, "k_hc_up_mix_b8");
    const int M = 8192, K = 256, H = 2048;
    rng_seed(0x48435550ULL);
    uint8_t *W = gpu_alloc(ctx, (size_t)M * (K / 32) * 34);
    float *LO = gpu_alloc(ctx, (size_t)8 * 512 * 4);
    float *XN = gpu_alloc(ctx, (size_t)8 * 4 * H * 4);
    rand_q8_0(W, (size_t)M * (K / 32));
    for (int i = 0; i < 8 * 512; i++) LO[i] = rng_f(-2.0f, 2.0f);
    for (int i = 0; i < 8 * 4 * H; i++) XN[i] = rng_f(-1.0f, 1.0f);

    size_t grd = 4096;
    float *cur_new = gpu_alloc_guarded(ctx, (size_t)4 * H * 4, grd);
    uint8_t *q8_new = gpu_alloc_guarded(ctx, (size_t)4 * (H / 32) * 40, grd);
    float *cur_ref = gpu_alloc(ctx, (size_t)8 * H * 4);
    uint8_t *q8_ref = gpu_alloc(ctx, (size_t)8 * (H / 32) * 40);

    struct __attribute__((packed)) {
        uint64_t uy, W, lo; uint32_t M, K, uys, los, ntok, pad; uint64_t xn, cur, cq8;
    } ka_new = { 0, (uint64_t)W, (uint64_t)LO, M, K, 0, 512 * 4, 4, 0, (uint64_t)XN, (uint64_t)cur_new, (uint64_t)q8_new };
    dispatch_sync(ctx, k_new, 64, 256, &ka_new, k_new.karg_sz);

    struct __attribute__((packed)) { uint64_t cur, cq8, W, lo, xn, pad; } ka_ref = {
        (uint64_t)cur_ref, (uint64_t)q8_ref, (uint64_t)W, (uint64_t)LO, (uint64_t)XN, 0
    };
    dispatch_sync(ctx, k_ref, 64, 1024, &ka_ref, k_ref.karg_sz);

    check_guard("k_gemv_q8_b4_k256[cur]", cur_new, (size_t)4 * H * 4, grd);
    check_guard("k_gemv_q8_b4_k256[q8]", q8_new, (size_t)4 * (H / 32) * 40, grd);

    // CPU float64 oracle
    double *ref_cur = calloc((size_t)4 * H, sizeof(double));
    double *wr = malloc((size_t)K * sizeof(double));
    double lo_deq[4][256];
    for (int t = 0; t < 4; t++) {
        float tmp[256]; uint8_t lq[8 * 40];
        for (int ki = 0; ki < 256; ki++) { double v = 0.25 * (double)LO[t * 512 + ki]; tmp[ki] = (float)(v * sig_d(v)); }
        quant_q8_1(tmp, lq, 256);
        deq_q8_1(lq, lo_deq[t], 256);
    }
    for (int c = 0; c < 4; c++) for (int d = 0; d < H; d++) {
        deq_q8_0_row(W + (size_t)(c * H + d) * (K / 32) * 34, wr, K);
        for (int t = 0; t < 4; t++) {
            double dot = 0.0;
            for (int ki = 0; ki < K; ki++) dot += wr[ki] * lo_deq[t][ki];
            ref_cur[t * H + d] += 0.25 * (double)XN[(t * 4 + c) * H + d] * sig_d(dot);
        }
    }
    require_pass("k_gemv_q8_b4_k256[cur vs f64]", eval_err(cur_new, ref_cur, (size_t)4 * H, 1e-4, 2e-4, 2e-4), (size_t)4 * H);
    require_bit_exact("k_gemv_q8_b4_k256 vs k_hc_up_mix_b8 (cur)", cur_new, cur_ref, (size_t)4 * H * 4);
    require_bit_exact("k_gemv_q8_b4_k256 vs k_hc_up_mix_b8 (q8)", q8_new, q8_ref, (size_t)4 * (H / 32) * 40);

    free(ref_cur); free(wr);
    hsa_amd_memory_pool_free(W); hsa_amd_memory_pool_free(LO); hsa_amd_memory_pool_free(XN);
    hsa_amd_memory_pool_free(cur_new); hsa_amd_memory_pool_free(q8_new);
    hsa_amd_memory_pool_free(cur_ref); hsa_amd_memory_pool_free(q8_ref);
}

static void test_dec_q8hc_k8192(HsaCtx *ctx) {
    KernInfo k = get_kern(ctx, "k_dec_q8hc_k8192");
    const int M = 260, K = 8192, YS = 512, XS = (K / 32) * 40;
    rng_seed(0x51384843ULL);
    uint8_t *W = gpu_alloc(ctx, (size_t)M * (K / 32) * 34);
    uint8_t *X = gpu_alloc(ctx, (size_t)4 * XS);
    rand_q8_0(W, (size_t)M * (K / 32));
    float *xf = malloc((size_t)K * 4);
    double *xd = malloc((size_t)4 * K * sizeof(double));
    for (int t = 0; t < 4; t++) {
        for (int ki = 0; ki < K; ki++) xf[ki] = rng_f(-1.0f, 1.0f);
        quant_q8_1(xf, X + (size_t)t * XS, K);
        deq_q8_1(X + (size_t)t * XS, xd + (size_t)t * K, K);
    }
    size_t grd = 4096;
    float *Y1 = gpu_alloc_guarded(ctx, (size_t)4 * YS * 4, grd);
    float *Y4 = gpu_alloc_guarded(ctx, (size_t)4 * YS * 4, grd);
    struct __attribute__((packed)) { uint64_t y, w, x; uint32_t M, K, ys, xs, pad0, pad1; } ka;
    ka = (typeof(ka)){ (uint64_t)Y1, (uint64_t)W, (uint64_t)X, M, K, YS * 4, 0, 0, 0 };
    dispatch_sync(ctx, k, M, 256, &ka, k.karg_sz);
    ka = (typeof(ka)){ (uint64_t)Y4, (uint64_t)W, (uint64_t)X, M, K, YS * 4, XS, 0, 0 };
    dispatch_sync(ctx, k, M, 256, &ka, k.karg_sz);

    check_guard("k_dec_q8hc_k8192[B=1]", Y1, (size_t)4 * YS * 4, grd);
    check_guard("k_dec_q8hc_k8192[B=4]", Y4, (size_t)4 * YS * 4, grd);

    double *ref = malloc((size_t)4 * M * sizeof(double)), *wr = malloc((size_t)K * sizeof(double));
    float *got = malloc((size_t)4 * M * 4);
    for (int m = 0; m < M; m++) {
        deq_q8_0_row(W + (size_t)m * (K / 32) * 34, wr, K);
        for (int t = 0; t < 4; t++) {
            double acc = 0.0;
            for (int ki = 0; ki < K; ki++) acc += wr[ki] * xd[(size_t)t * K + ki];
            ref[(size_t)t * M + m] = acc;
            got[(size_t)t * M + m] = Y4[(size_t)t * YS + m];
        }
    }
    require_pass("k_dec_q8hc_k8192[B=4 vs f64]", eval_err(got, ref, (size_t)4 * M, 1e-5, 2e-4, 1e-4), (size_t)4 * M);
    require_bit_exact("k_dec_q8hc_k8192 #204 B=1 vs B=4 row0", Y1, Y4, (size_t)M * 4);

    free(xf); free(xd); free(ref); free(wr); free(got);
    hsa_amd_memory_pool_free(W); hsa_amd_memory_pool_free(X);
    hsa_amd_memory_pool_free(Y1); hsa_amd_memory_pool_free(Y4);
}

static void test_gemv_q4_0_b4_fast(HsaCtx *ctx) {
    KernInfo k_new = get_kern(ctx, "k_gemv_q4_0_b4_fast");
    KernInfo k_ref = get_kern(ctx, "k_gemv_q4_0_b8_fast");
    const struct { int M, K, wg; } cfgs[2] = { { 8192, 2048, 8192 / 4 }, { 2048, 4096, 2048 / 2 } };
    for (int ci = 0; ci < 2; ci++) {
        int M = cfgs[ci].M, K = cfgs[ci].K, XS = (K / 32) * 40;
        rng_seed(0x51344234ULL ^ (uint64_t)K);
        uint8_t *W = gpu_alloc(ctx, (size_t)M * (K / 32) * 18);
        uint8_t *X = gpu_alloc(ctx, (size_t)8 * XS);
        rand_q4_0(W, (size_t)M * (K / 32));
        float *xf = malloc((size_t)K * 4);
        double *xd = malloc((size_t)4 * K * sizeof(double));
        for (int t = 0; t < 8; t++) {
            for (int ki = 0; ki < K; ki++) xf[ki] = rng_f(-1.0f, 1.0f);
            quant_q8_1(xf, X + (size_t)t * XS, K);
            if (t < 4) deq_q8_1(X + (size_t)t * XS, xd + (size_t)t * K, K);
        }
        size_t grd = 4096;
        float *Ynew = gpu_alloc_guarded(ctx, (size_t)4 * M * 4, grd);
        float *Yref = gpu_alloc(ctx, (size_t)8 * M * 4);
        struct __attribute__((packed)) { uint64_t y, w, x; uint32_t M, K, ys, xs, p0, p1; } ka;
        ka = (typeof(ka)){ (uint64_t)Ynew, (uint64_t)W, (uint64_t)X, (uint32_t)M, (uint32_t)K, (uint32_t)M * 4, (uint32_t)XS, 0, 0 };
        dispatch_sync(ctx, k_new, (uint32_t)cfgs[ci].wg, 64, &ka, k_new.karg_sz);
        ka.y = (uint64_t)Yref;
        dispatch_sync(ctx, k_ref, (uint32_t)M, 64, &ka, k_ref.karg_sz);

        char tag[96];
        snprintf(tag, sizeof(tag), "k_gemv_q4_0_b4_fast[M=%d,K=%d]", M, K);
        check_guard(tag, Ynew, (size_t)4 * M * 4, grd);

        // Check 16 spread rows against float64 reference AND all 4*M outputs 0-ULP vs k_gemv_q4_0_b8_fast!
        int rows[16]; int nchk = pick_spread_rows(M, rows, 16);
        double *ref = malloc((size_t)4 * nchk * sizeof(double)), *wr = malloc((size_t)K * sizeof(double));
        float *got = malloc((size_t)4 * nchk * 4);
        for (int ri = 0; ri < nchk; ri++) {
            int m = rows[ri];
            deq_q4_0_row(W + (size_t)m * (K / 32) * 18, wr, K);
            for (int t = 0; t < 4; t++) {
                double acc = 0.0;
                for (int ki = 0; ki < K; ki++) acc += wr[ki] * xd[(size_t)t * K + ki];
                ref[(size_t)t * nchk + ri] = acc;
                got[(size_t)t * nchk + ri] = Ynew[(size_t)t * M + m];
            }
        }
        require_pass(tag, eval_err(got, ref, (size_t)4 * nchk, 1e-5, 5e-4, 2e-4), (size_t)4 * nchk);
        snprintf(tag, sizeof(tag), "k_gemv_q4_0_b4_fast[K=%d] vs q4_0_b8_fast", K);
        require_bit_exact(tag, Ynew, Yref, (size_t)4 * M * 4);

        free(xf); free(xd); free(ref); free(wr); free(got);
        hsa_amd_memory_pool_free(W); hsa_amd_memory_pool_free(X);
        hsa_amd_memory_pool_free(Ynew); hsa_amd_memory_pool_free(Yref);
    }
}

static void test_dec_hc_comb_norm(HsaCtx *ctx) {
    KernInfo k = get_kern(ctx, "k_dec_hc_comb_norm");
    const int H = 2048;
    for (int has_sh = 0; has_sh <= 1; has_sh++) {
        rng_seed(0x4843434EULL ^ (uint64_t)has_sh);
        size_t grd = 4096;
        float *res1 = gpu_alloc_guarded(ctx, (size_t)4 * H * 4, grd);
        float *res4 = gpu_alloc_guarded(ctx, (size_t)4 * 4 * H * 4, grd);
        float *res8 = gpu_alloc_guarded(ctx, (size_t)8 * 4 * H * 4, grd);
        float *blk = gpu_alloc(ctx, (size_t)8 * H * 4);
        float *inj = gpu_alloc(ctx, (size_t)8 * 512 * 4);
        float *sh = has_sh ? gpu_alloc(ctx, (size_t)8 * H * 4) : NULL;
        float *sg = has_sh ? gpu_alloc(ctx, (size_t)8 * 4 * 4) : NULL;
        float *nw = gpu_alloc(ctx, (size_t)4 * H * 4);
        for (int i = 0; i < 8 * 4 * H; i++) { float v = rng_f(-1.5f, 1.5f); res8[i] = v; if (i < 4 * 4 * H) res4[i] = v; if (i < 4 * H) res1[i] = v; }
        for (int i = 0; i < 8 * H; i++) blk[i] = rng_f(-1.0f, 1.0f);
        for (int i = 0; i < 8 * 512; i++) inj[i] = rng_f(-2.0f, 2.0f);
        if (has_sh) {
            for (int i = 0; i < 8 * H; i++) sh[i] = rng_f(-1.0f, 1.0f);
            for (int i = 0; i < 8 * 4; i++) sg[i] = rng_f(-2.0f, 2.0f);
        }
        for (int i = 0; i < 4 * H; i++) nw[i] = rng_f(0.5f, 1.5f);

        double *ref_res = malloc((size_t)8 * 4 * H * sizeof(double));
        double *ref_xn = malloc((size_t)8 * 4 * H * sizeof(double));
        for (int t = 0; t < 8; t++) {
            double sgs = has_sh ? sig_d((double)sg[t * 4]) : 0.0;
            for (int c = 0; c < 4; c++) {
                double g = 2.0 * sig_d(0.25 * (double)inj[t * 512 + c]);
                double ss = 0.0;
                for (int d = 0; d < H; d++) {
                    double add = (double)blk[t * H + d] + (has_sh ? sgs * (double)sh[t * H + d] : 0.0);
                    double rv = (double)res8[(t * 4 + c) * H + d] + add * g;
                    ref_res[(t * 4 + c) * H + d] = rv;
                    ss += rv * rv;
                }
                double rstd = 1.0 / sqrt(ss / (double)H + 1e-6);
                for (int d = 0; d < H; d++) ref_xn[(t * 4 + c) * H + d] = ref_res[(t * 4 + c) * H + d] * (double)nw[c * H + d] * rstd;
            }
        }

        float *xn1 = gpu_alloc_guarded(ctx, (size_t)4 * H * 4, grd);
        float *xn4 = gpu_alloc_guarded(ctx, (size_t)4 * 4 * H * 4, grd);
        float *xn8 = gpu_alloc_guarded(ctx, (size_t)8 * 4 * H * 4, grd);
        uint8_t *q1 = gpu_alloc_guarded(ctx, (size_t)4 * (H / 32) * 40, grd);
        uint8_t *q4 = gpu_alloc_guarded(ctx, (size_t)4 * 4 * (H / 32) * 40, grd);
        uint8_t *q8 = gpu_alloc_guarded(ctx, (size_t)8 * 4 * (H / 32) * 40, grd);

        struct __attribute__((packed)) { uint64_t r, b, i, s, g, nw, xn, q; } ka;
        ka = (typeof(ka)){ (uint64_t)res1, (uint64_t)blk, (uint64_t)inj, (uint64_t)sh, (uint64_t)sg, (uint64_t)nw, (uint64_t)xn1, (uint64_t)q1 };
        dispatch_sync(ctx, k, 1 * 4, 256, &ka, k.karg_sz);
        ka = (typeof(ka)){ (uint64_t)res4, (uint64_t)blk, (uint64_t)inj, (uint64_t)sh, (uint64_t)sg, (uint64_t)nw, (uint64_t)xn4, (uint64_t)q4 };
        dispatch_sync(ctx, k, 4 * 4, 256, &ka, k.karg_sz);
        ka = (typeof(ka)){ (uint64_t)res8, (uint64_t)blk, (uint64_t)inj, (uint64_t)sh, (uint64_t)sg, (uint64_t)nw, (uint64_t)xn8, (uint64_t)q8 };
        dispatch_sync(ctx, k, 8 * 4, 256, &ka, k.karg_sz);

        char tag[96];
        snprintf(tag, sizeof(tag), "k_dec_hc_comb_norm[sh=%d,B=8,res]", has_sh);
        check_guard(tag, res8, (size_t)8 * 4 * H * 4, grd);
        check_guard(tag, xn8, (size_t)8 * 4 * H * 4, grd);
        check_guard(tag, q8, (size_t)8 * 4 * (H / 32) * 40, grd);
        require_pass(tag, eval_err(res8, ref_res, (size_t)8 * 4 * H, 1e-5, 1e-5, 1e-5), (size_t)8 * 4 * H);
        snprintf(tag, sizeof(tag), "k_dec_hc_comb_norm[sh=%d,B=8,xn]", has_sh);
        require_pass(tag, eval_err(xn8, ref_xn, (size_t)8 * 4 * H, 1e-5, 1e-5, 1e-5), (size_t)8 * 4 * H);
        snprintf(tag, sizeof(tag), "k_dec_hc_comb_norm[sh=%d] #204 B=1 vs B=4/8", has_sh);
        require_bit_exact(tag, xn1, xn4, (size_t)4 * H * 4);
        require_bit_exact(tag, xn1, xn8, (size_t)4 * H * 4);
        require_bit_exact(tag, q1, q8, (size_t)4 * (H / 32) * 40);

        free(ref_res); free(ref_xn);
        hsa_amd_memory_pool_free(res1); hsa_amd_memory_pool_free(res4); hsa_amd_memory_pool_free(res8);
        hsa_amd_memory_pool_free(blk); hsa_amd_memory_pool_free(inj);
        if (sh) hsa_amd_memory_pool_free(sh);
        if (sg) hsa_amd_memory_pool_free(sg);
        hsa_amd_memory_pool_free(nw);
        hsa_amd_memory_pool_free(xn1); hsa_amd_memory_pool_free(xn4); hsa_amd_memory_pool_free(xn8);
        hsa_amd_memory_pool_free(q1); hsa_amd_memory_pool_free(q4); hsa_amd_memory_pool_free(q8);
    }
}

static void test_dec_router_dedup(HsaCtx *ctx) {
    KernInfo k = get_kern(ctx, "k_dec_router_dedup");
    const int E = 256;
    size_t grd = 4096;
    float *logits = gpu_alloc(ctx, (size_t)4 * E * 4);
    rng_seed(0x52444544ULL);
    for (int i = 0; i < 4 * E; i++) logits[i] = rng_f(-4.0f, 4.0f);
    // Exact 4-way tie on row 0 matching halving-tree order {130, 250, 17, 5, 200, 3, 99, 255}
    for (int e = 0; e < E; e++) logits[e] = -12.0f;
    logits[5] = 4.0f; logits[17] = 4.0f; logits[130] = 4.0f; logits[250] = 4.0f;
    logits[3] = 2.0f; logits[99] = 2.0f; logits[200] = 2.0f; logits[255] = 2.0f;
    // Duplicate row 0 into row 2 to exercise multi-token expert overlap in dedup
    memcpy(logits + 2 * E, logits, (size_t)E * 4);

    uint32_t ids_b1[8]; float w_b1[8];
    for (int B = 1; B <= 4; B++) {
        uint32_t *ids = gpu_alloc_guarded(ctx, (size_t)B * 8 * 4, grd);
        float *w = gpu_alloc_guarded(ctx, (size_t)B * 8 * 4, grd);
        uint32_t *uids = gpu_alloc_guarded(ctx, 48 * 4, grd);
        uint32_t *umask = gpu_alloc_guarded(ctx, 48 * 4, grd);
        uint32_t *uslots = gpu_alloc_guarded(ctx, 48 * 4, grd);
        struct __attribute__((packed)) { uint64_t ids, w, lg, ui, um, us; uint32_t B, pad; } ka = {
            (uint64_t)ids, (uint64_t)w, (uint64_t)logits, (uint64_t)uids, (uint64_t)umask, (uint64_t)uslots, (uint32_t)B, 0
        };
        dispatch_sync(ctx, k, 1, (uint16_t)(B * 32), &ka, k.karg_sz);

        char tag[96]; snprintf(tag, sizeof(tag), "k_dec_router_dedup[B=%d]", B);
        check_guard(tag, ids, (size_t)B * 8 * 4, grd);
        check_guard(tag, w, (size_t)B * 8 * 4, grd);
        check_guard(tag, uids, 48 * 4, grd);
        check_guard(tag, umask, 48 * 4, grd);
        check_guard(tag, uslots, 48 * 4, grd);

        // CPU reference
        uint32_t ref_ids[32], ref_ui[48], ref_um[48], ref_us[48];
        double ref_w[32];
        for (int u = 0; u < 48; u++) { ref_ui[u] = 0xFFFFFFFFu; ref_um[u] = 0; ref_us[u] = 0; }
        int nu = 0;
        for (int t = 0; t < B; t++) {
            const float *lr = logits + (size_t)t * E;
            double mx = lr[0], pr[256], es = 0.0;
            for (int e = 1; e < E; e++) if (lr[e] > mx) mx = lr[e];
            for (int e = 0; e < E; e++) { pr[e] = exp((double)lr[e] - mx); es += pr[e]; }
            for (int e = 0; e < E; e++) pr[e] /= es;
            double tv[256], cw[8], ws = 0.0; uint32_t ti[256];
            for (int j = 0; j < 8; j++) {
                for (int e = 0; e < E; e++) { tv[e] = pr[e]; ti[e] = (uint32_t)e; }
                for (int s = 128; s >= 1; s >>= 1) for (int l = 0; l < s; l++)
                    if (tv[l + s] > tv[l]) { tv[l] = tv[l + s]; ti[l] = ti[l + s]; }
                ref_ids[t * 8 + j] = ti[0]; cw[j] = tv[0]; ws += tv[0]; pr[ti[0]] = -1.0;
                int found = -1;
                for (int u = 0; u < nu; u++) if (ref_ui[u] == ti[0]) { found = u; break; }
                int u = (found >= 0) ? found : (ref_ui[nu] = ti[0], nu++);
                ref_um[u] |= (1u << t);
                ref_us[u] |= ((uint32_t)j << (t * 4));
            }
            for (int j = 0; j < 8; j++) ref_w[t * 8 + j] = cw[j] / ws;
        }
        require_bit_exact(tag, ids, ref_ids, (size_t)B * 8 * 4);
        require_pass(tag, eval_err(w, ref_w, (size_t)B * 8, 1e-6, 2e-6, 2e-6), (size_t)B * 8);
        require_bit_exact("k_dec_router_dedup[uniq_ids]", uids, ref_ui, 48 * 4);
        require_bit_exact("k_dec_router_dedup[uniq_mask]", umask, ref_um, 48 * 4);
        require_bit_exact("k_dec_router_dedup[uniq_slots]", uslots, ref_us, 48 * 4);
        if (B == 1) { memcpy(ids_b1, ids, 32); memcpy(w_b1, w, 32); }
        else {
            require_bit_exact("k_dec_router_dedup #204 B=1 vs B=b ids", ids_b1, ids, 32);
            require_bit_exact("k_dec_router_dedup #204 B=1 vs B=b w", w_b1, w, 32);
        }

        // Planted negative check at B=4: corrupting one logit on token 3 MUST flip dedup!
        if (B == 4) {
            logits[3 * E + 77] = 99.0f;
            dispatch_sync(ctx, k, 1, 128, &ka, k.karg_sz);
            if (memcmp(uids, ref_ui, 48 * 4) == 0) {
                fprintf(stderr, "FAIL: planted logit tamper in k_dec_router_dedup unexpectedly PASSED!\n");
                exit(1);
            }
            printf("PASS planted_k_dec_router_dedup_tamper_rejected   (expected reject)\n");
        }
        hsa_amd_memory_pool_free(ids); hsa_amd_memory_pool_free(w);
        hsa_amd_memory_pool_free(uids); hsa_amd_memory_pool_free(umask); hsa_amd_memory_pool_free(uslots);
    }
    hsa_amd_memory_pool_free(logits);
}

int main(int argc, char **argv) {
    setvbuf(stdout, NULL, _IONBF, 0);
    if (argc < 2) { fprintf(stderr, "Usage: %s <wave2a_gfx1151.hsaco>\n", argv[0]); return 2; }
    HsaCtx ctx;
    hsa_ctx_init(&ctx, argv[1]);
    printf("=== WAVE 2A GFX1151 DIRECT-ROCr HSA PARITY & #204 0-ULP BIT-IDENTITY (6 KERNELS) ===\n");
    test_gemv_bf16(&ctx);
    test_hc_up_mix_b4(&ctx);
    test_dec_q8hc_k8192(&ctx);
    test_gemv_q4_0_b4_fast(&ctx);
    test_dec_hc_comb_norm(&ctx);
    test_dec_router_dedup(&ctx);
    printf("ALL 6 WAVE 2A GFX1151 DECODE KERNELS (CPU REF + #204 0-ULP BIT-IDENTITY + GUARDS + MUTANTS) PASSED!\n");
    hsa_shut_down();
    return 0;
}
