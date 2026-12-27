// SPDX-License-Identifier: Apache-2.0
// Self-contained direct-ROCr HSA parity runner for all 11 gfx1151 Wave 1B ROCm/plasm 63fd4bb
// auxiliary prefill recurrent / HC / PLE and KV16 QSA kernels.
// Uses shared helpers from scripts/rdna-hsa-parity-common.h (no external ROCm/plasm dependency).
// - Full chunk sizes (N=2048 & N=2011) AND very short chunks (N=1 & N=2 for GDN/conv state carry;
//   N=1 & N=8 for PLE conv 9-row state carry).
// - Realistic RMS-normalized Q & K (std ~ 1.0) with sharp winning-key peaks so softmax is peaked.
// - Full 2,048-row dense-to-sparse crossing chunk (pos0=1024, nrows=2048) on pf_qsa_fattn_kv16.
// - Long-context sparse+tail (pos0=16384 > 16,000 tokens) with random ascending gapped 512-block
//   selections on pf_qsa_fattn_kv16, k_qsa_attn_kv16 (max nrows=64, 33-chunk split-K), and
//   k_qsa_qk_rope_kv16 (nrows=2011 > 1820).
// - 0xA5 OOB guard canaries after every output buffer + 3 planted late-row negative checks.
#include "rdna-hsa-parity-common.h"

static void test_gdn_and_conv(HsaCtx *ctx, int N, int run_conv) {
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
    float *conv_st_init = malloc(cst_pay);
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
    for (size_t i = 0; i < 3 * 8192; i++) { conv_st[i] = rng_f(-0.5f, 0.5f); conv_st_init[i] = conv_st[i]; }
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
                double xv = st < 0 ? (double)conv_st_init[(3 + st) * 8192 + c] : (double)qkvz_f[(size_t)st * 12288 + c];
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
        printf("PASS planted_late_row_gdn_c2011_rejected            row=%d bad=%zu (expected reject)\n", rows[n_chk - 1], st_late.bad);
    }

    if (run_conv) {
        KernInfo k_conv = get_kern(ctx, "pf_conv_c");
        struct __attribute__((packed)) { uint64_t out, qkvz, state, w; uint32_t n_tok, mode; } ka_c = {
            (uint64_t)conv_out, (uint64_t)qkvz_f, (uint64_t)conv_st, (uint64_t)conv_w, (uint32_t)N, 0
        };
        dispatch_sync(ctx, k_conv, (uint32_t)(N * 8), 256, &ka_c, k_conv.karg_sz);
        snprintf(tag, sizeof(tag), "pf_conv_c[N=%d,mode0]", N);
        check_guard(tag, conv_out, cout_pay, cout_grd);
        float *cg = malloc((size_t)n_chk * 8192 * 4); double *cr = malloc((size_t)n_chk * 8192 * sizeof(double));
        for (int r = 0; r < n_chk; r++) {
            memcpy(cg + (size_t)r * 8192, conv_out + (size_t)rows[r] * 8192, 8192 * 4);
            memcpy(cr + (size_t)r * 8192, conv_ref + (size_t)rows[r] * 8192, 8192 * sizeof(double));
        }
        require_pass(tag, eval_err(cg, cr, (size_t)n_chk * 8192, 1e-5, 1e-5, 1e-5), (size_t)n_chk * 8192);
        free(cg); free(cr);

        // Expected carried conv state (handles N < 3 by preserving old conv_st_init rows!)
        double *st_exp = malloc(3 * 8192 * sizeof(double));
        for (int k = 0; k < 3; k++) {
            int src_t = N - 3 + k;
            for (int c = 0; c < 8192; c++) {
                st_exp[k * 8192 + c] = src_t < 0 ? (double)conv_st_init[(3 + src_t) * 8192 + c]
                                                 : (double)qkvz_f[(size_t)src_t * 12288 + c];
            }
        }
        ka_c.mode = 1;
        dispatch_sync(ctx, k_conv, 8, 256, &ka_c, k_conv.karg_sz);
        snprintf(tag, sizeof(tag), "pf_conv_c[N=%d,mode1]", N);
        check_guard(tag, conv_st, cst_pay, cst_grd);
        require_pass(tag, eval_err(conv_st, st_exp, 3 * 8192, 1e-6, 1e-6, 1e-6), 3 * 8192);

        // Restore initial conv state before testing mode 2 (f16 QKVZ carry)
        memcpy(conv_st, conv_st_init, cst_pay);
        ka_c.qkvz = (uint64_t)qkvz_h; ka_c.mode = 2;
        dispatch_sync(ctx, k_conv, 8, 256, &ka_c, k_conv.karg_sz);
        snprintf(tag, sizeof(tag), "pf_conv_c[N=%d,mode2_f16]", N);
        check_guard(tag, conv_st, cst_pay, cst_grd);
        require_pass(tag, eval_err(conv_st, st_exp, 3 * 8192, 1e-6, 1e-6, 1e-6), 3 * 8192);
        free(st_exp);
    }

    hsa_amd_memory_pool_free(qkvz_h); hsa_amd_memory_pool_free(qkvz_f); hsa_amd_memory_pool_free(ba);
    hsa_amd_memory_pool_free(state_gpu); hsa_amd_memory_pool_free(dt_bias); hsa_amd_memory_pool_free(ssm_a);
    hsa_amd_memory_pool_free(ssm_norm); hsa_amd_memory_pool_free(conv_st); hsa_amd_memory_pool_free(conv_w);
    hsa_amd_memory_pool_free(out_q8); hsa_amd_memory_pool_free(qk_rows); hsa_amd_memory_pool_free(conv_out);
    free(conv_st_init); free(state_ref); free(conv_ref); free(y_ref); free(y_got); free(tmp);
}

static void test_ple_conv_short_or_long(HsaCtx *ctx, int N) {
    rng_seed(0x504C4543ULL ^ (uint64_t)N);
    int rows[16]; int n_chk = pick_spread_rows(N, rows, 16);
    size_t pay = (size_t)N * 8192 * 4, grd = 65536, hst_pay = 9 * 8192 * 4;
    float *hid = gpu_alloc_guarded(ctx, pay, grd);
    float *gated = gpu_alloc(ctx, pay);
    float *normed = gpu_alloc(ctx, pay);
    float *hist = gpu_alloc_guarded(ctx, hst_pay, 32768);
    uint16_t *wf16 = gpu_alloc(ctx, 8192 * 4 * 2);
    float *hid_init = malloc((size_t)n_chk * 8192 * 4);
    float *hist_init = malloc(hst_pay);
    int ci = 0;
    for (int t = 0; t < N; t++) {
        int rec = (ci < n_chk && rows[ci] == t);
        for (int c = 0; c < 8192; c++) {
            float hv = rng_f(-1.0f, 1.0f);
            hid[(size_t)t * 8192 + c] = hv;
            if (rec) hid_init[(size_t)ci * 8192 + c] = hv;
            gated[(size_t)t * 8192 + c] = rng_f(-1.0f, 1.0f);
            normed[(size_t)t * 8192 + c] = rng_f(-1.0f, 1.0f);
        }
        if (rec) ci++;
    }
    for (size_t i = 0; i < 9 * 8192; i++) { hist[i] = rng_f(-1.0f, 1.0f); hist_init[i] = hist[i]; }
    for (size_t i = 0; i < 8192 * 4; i++) wf16[i] = f32_to_f16(rng_f(-0.5f, 0.5f));

    KernInfo k_pc = get_kern(ctx, "pf_misc_ple_conv");
    struct __attribute__((packed)) { uint64_t hid, gat, nrm, hst, w; uint32_t n, mode; } ka_pc = {
        (uint64_t)hid, (uint64_t)gated, (uint64_t)normed, (uint64_t)hist, (uint64_t)wf16, (uint32_t)N, 0
    };
    dispatch_sync(ctx, k_pc, (uint32_t)(N * 8), 256, &ka_pc, k_pc.karg_sz);
    char tag[128];
    snprintf(tag, sizeof(tag), "pf_misc_ple_conv[N=%d,mode0]", N);
    check_guard(tag, hid, pay, grd);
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
    require_pass(tag, eval_err(hid_got, hid_ref, (size_t)n_chk * 8192, 1e-5, 1e-5, 1e-5), (size_t)n_chk * 8192);

    ka_pc.mode = 1;
    dispatch_sync(ctx, k_pc, 8, 256, &ka_pc, k_pc.karg_sz);
    snprintf(tag, sizeof(tag), "pf_misc_ple_conv[N=%d,mode1]", N);
    check_guard(tag, hist, hst_pay, 32768);
    // Expected 9-row state carry (handles N < 9 by preserving 9 - N old rows!)
    double *h_exp = malloc(9 * 8192 * sizeof(double));
    for (int k = 0; k < 9; k++) {
        int src_t = N - 9 + k;
        for (int c = 0; c < 8192; c++) {
            h_exp[k * 8192 + c] = src_t < 0 ? (double)hist_init[(9 + src_t) * 8192 + c]
                                            : (double)normed[(size_t)src_t * 8192 + c];
        }
    }
    require_pass(tag, eval_err(hist, h_exp, 9 * 8192, 1e-6, 1e-6, 1e-6), 9 * 8192);

    hsa_amd_memory_pool_free(hid); hsa_amd_memory_pool_free(gated); hsa_amd_memory_pool_free(normed);
    hsa_amd_memory_pool_free(hist); hsa_amd_memory_pool_free(wf16);
    free(hid_init); free(hist_init); free(hid_ref); free(hid_got); free(h_exp);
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
        printf("PASS planted_late_row_hc_cn_c2011_rejected          row=%d bad=%zu (expected reject)\n", rows[n_chk - 1], st_late.bad);
    }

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

    KernInfo k_pg = get_kern(ctx, "pf_misc_ple_gate");
    float *gated = gpu_alloc_guarded(ctx, res_pay, grd);
    float *key_n = gpu_alloc(ctx, res_pay), *qry_n = gpu_alloc(ctx, res_pay), *val_p = gpu_alloc(ctx, (size_t)N * 2048 * 4);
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
    printf("PASS %-48s n=%-7d BIT-EXACT\n", tag, n_chk * 65 * 16);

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
    for (int d = 0; d < 32; d++) {
        double freq = pow(10000000.0, -(double)(2 * d) / 64.0);
        double ang = (double)pos * freq;
        double c = cos(ang), s = sin(ang);
        out[d] = xn[d] * c - xn[d + 32] * s;
        out[d + 32] = xn[d] * s + xn[d + 32] * c;
    }
    for (int d = 64; d < 256; d++) out[d] = xn[d];
}

static void test_qk_rope_large(HsaCtx *ctx, int pos0, int nrows) {
    // pos0=16384 (>16K tokens), nrows=2011 (>1820 mul_hi division fix -> 36,198 WGs)
    int total_kv = pos0 + nrows;
    rng_seed(0x524F5045ULL ^ (uint64_t)pos0);
    float *qfull = gpu_alloc(ctx, (size_t)nrows * 16 * 512 * 4);
    float *k_in = gpu_alloc(ctx, (size_t)nrows * 2 * 256 * 4);
    float *v_in = gpu_alloc(ctx, (size_t)nrows * 2 * 256 * 4);
    size_t q_pay = (size_t)nrows * 16 * 256 * 4, kv_pay = (size_t)total_kv * 2 * 256 * 2, grd = 65536;
    float *q_out = gpu_alloc_guarded(ctx, q_pay, grd);
    float *gate_out = gpu_alloc_guarded(ctx, q_pay, grd);
    uint16_t *k_cache16 = gpu_alloc_guarded(ctx, kv_pay, grd);
    uint16_t *v_cache16 = gpu_alloc_guarded(ctx, kv_pay, grd);
    float *q_norm = gpu_alloc(ctx, 256 * 4), *k_norm = gpu_alloc(ctx, 256 * 4);

    for (size_t i = 0; i < (size_t)nrows * 16 * 512; i++) qfull[i] = rng_f(-1.5f, 1.5f);
    for (size_t i = 0; i < (size_t)nrows * 2 * 256; i++) { k_in[i] = rng_f(-1.5f, 1.5f); v_in[i] = rng_f(-1.5f, 1.5f); }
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
    char tag[128];
    snprintf(tag, sizeof(tag), "k_qsa_qk_rope_kv16[p0=%d,n=%d,q_rope]", pos0, nrows);
    require_pass(tag, eval_err(q_got, q_ref, (size_t)n_chk * 16 * 256, 2e-4, 2e-3, 2e-3), (size_t)n_chk * 16 * 256);
    snprintf(tag, sizeof(tag), "k_qsa_qk_rope_kv16[p0=%d,n=%d,gate]", pos0, nrows);
    require_pass(tag, eval_err(g_got, g_ref, (size_t)n_chk * 16 * 256, 0.0, 0.0, 0.0), (size_t)n_chk * 16 * 256);
    snprintf(tag, sizeof(tag), "k_qsa_qk_rope_kv16[p0=%d,n=%d,k_f16]", pos0, nrows);
    require_pass(tag, eval_err(k_got, k_ref, (size_t)n_chk * 2 * 256, 1e-3, 3e-3, 3e-3), (size_t)n_chk * 2 * 256);
    snprintf(tag, sizeof(tag), "k_qsa_qk_rope_kv16[p0=%d,n=%d,v_f16]", pos0, nrows);
    require_pass(tag, eval_err(v_got, v_ref, (size_t)n_chk * 2 * 256, 0.0, 0.0, 0.0), (size_t)n_chk * 2 * 256);

    hsa_amd_memory_pool_free(qfull); hsa_amd_memory_pool_free(k_in); hsa_amd_memory_pool_free(v_in);
    hsa_amd_memory_pool_free(q_out); hsa_amd_memory_pool_free(gate_out); hsa_amd_memory_pool_free(k_cache16);
    hsa_amd_memory_pool_free(v_cache16); hsa_amd_memory_pool_free(q_norm); hsa_amd_memory_pool_free(k_norm);
    free(q_got); free(g_got); free(k_got); free(v_got); free(q_ref); free(g_ref); free(k_ref); free(v_ref);
}

// Fill sel[r] with random ascending 512 block IDs with genuine non-uniform gaps across [0 .. nv-1].
static void fill_random_gapped_sel(uint32_t *srow, uint32_t pos) {
    uint32_t nv = (pos + 1) >> 2;
    if (nv <= 512) {
        srow[0] = nv; srow[1] = nv; srow[2] = 0;
        return;
    }
    srow[0] = 512; srow[1] = nv; srow[2] = 1;
    // Reservoir / Knuth S-algorithm: uniform random ascending 512-subset of [0 .. nv-1] with real gaps!
    uint32_t need = 512, out_i = 0;
    for (uint32_t b = 0; b < nv && need > 0; b++) {
        uint32_t rem = nv - b;
        if ((rng_u32() % rem) < need) {
            srow[4 + out_i++] = b;
            need--;
        }
    }
}

// Normalize a 256-dim vector to realistic RMS = 1.0 (std ~ 1.0 per element, matching Q/K RMSNorm output).
static void rms_unit_256(float *v) {
    double s2 = 0.0;
    for (int d = 0; d < 256; d++) s2 += (double)v[d] * (double)v[d];
    float inv = (float)(1.0 / sqrt(s2 / 256.0 + 1e-6));
    for (int d = 0; d < 256; d++) v[d] *= inv;
}

static void test_qsa_fattn_and_decode(HsaCtx *ctx, int pos0, int nrows, int run_decode_splitk, int plant_mutant, const char *label) {
    int total_kv = pos0 + nrows;
    int nblocks = (total_kv + 3) / 4;
    rng_seed(0x51534199ULL ^ (uint64_t)pos0 ^ ((uint64_t)nrows << 16));

    size_t q_pay = (size_t)nrows * 16 * 256 * 4, grd = 65536;
    float *q_out = gpu_alloc(ctx, q_pay);
    float *gate_out = gpu_alloc(ctx, q_pay);
    uint16_t *k_cache16 = gpu_alloc(ctx, (size_t)(nblocks * 4) * 2 * 256 * 2);
    uint16_t *v_cache16 = gpu_alloc(ctx, (size_t)(nblocks * 4) * 2 * 256 * 2);
    uint32_t *sel = gpu_alloc(ctx, (size_t)nrows * 1024 * 4);
    uint16_t *KS = gpu_alloc(ctx, (size_t)(nblocks * 4) * 2 * 512 * 2);
    uint16_t *VS = gpu_alloc(ctx, (size_t)nblocks * 2 * 2 * 256 * 4 * 2);
    float *out_fattn16 = gpu_alloc_guarded(ctx, q_pay, grd);

    // 1. Realistic RMS-normalized K & V (std ~ 1.0)
    float tmp256[256];
    for (int c = 0; c < total_kv; c++) {
        for (int g = 0; g < 2; g++) {
            for (int d = 0; d < 256; d++) tmp256[d] = rng_f(-1.8f, 1.8f);
            rms_unit_256(tmp256);
            for (int d = 0; d < 256; d++) {
                k_cache16[((size_t)c * 2 + g) * 256 + d] = f32_to_f16(tmp256[d]);
                v_cache16[((size_t)c * 2 + g) * 256 + d] = f32_to_f16(rng_f(-1.2f, 1.2f));
            }
        }
    }
    // 2. Build gapped random sparse selections + RMS-normalized Q with a sharp winning key per checked row!
    for (int r = 0; r < nrows; r++) {
        fill_random_gapped_sel(sel + (size_t)r * 1024, (uint32_t)(pos0 + r));
        for (int h = 0; h < 16; h++) {
            float *qh = q_out + ((size_t)r * 16 + h) * 256;
            float *gh = gate_out + ((size_t)r * 16 + h) * 256;
            for (int d = 0; d < 256; d++) { qh[d] = rng_f(-1.8f, 1.8f); gh[d] = rng_f(-2.0f, 2.0f); }
            rms_unit_256(qh);
        }
    }

    // Choose check rows: spread rows + explicit dense->sparse boundary rows when crossing pos=2048!
    int rows[24];
    int n_chk = pick_spread_rows(nrows, rows, 16);
    if (pos0 <= 2048 && pos0 + nrows > 2056) {
        // Explicitly include dense boundary (pos 2047) and sparse start (pos 2052, 2055)
        int extra[3] = { 2047 - pos0, 2052 - pos0, 2055 - pos0 };
        for (int ei = 0; ei < 3; ei++) {
            if (extra[ei] >= 0 && extra[ei] < nrows) {
                int dup = 0;
                for (int j = 0; j < n_chk; j++) if (rows[j] == extra[ei]) dup = 1;
                if (!dup && n_chk < 24) rows[n_chk++] = extra[ei];
            }
        }
    }

    // Plant a strongly-aligned winning key ONLY on even heads ((h & 1) == 0);
    // leave odd heads ((h & 1) == 1) with normalized random Q so attention is spread out
    // across many keys and any skipped/repeated cell visibly changes the output.
    for (int ri = 0; ri < n_chk; ri++) {
        int r = rows[ri];
        uint32_t pos = (uint32_t)(pos0 + r), nv = (pos + 1) >> 2, tail = (pos + 1) & 3;
        uint32_t n_cells = (nv <= 512 ? nv : 512) * 4 + tail;
        uint32_t *srow = sel + (size_t)r * 1024;
        for (int h = 0; h < 16; h += 2) {
            int g = h >> 3;
            // Pick a winning cell across early/mid/late/tail positions
            uint32_t win_ci = (uint32_t)((r * 131 + h * 97) % n_cells);
            uint32_t win_cell;
            if (nv <= 512) win_cell = win_ci;
            else if (win_ci < 2048) win_cell = (srow[4 + (win_ci >> 2)] << 2) + (win_ci & 3);
            else win_cell = (nv << 2) + (win_ci - 2048);
            float *qh = q_out + ((size_t)r * 16 + h) * 256;
            for (int d = 0; d < 256; d++) {
                float kd = (float)f16_to_f64(k_cache16[((size_t)win_cell * 2 + g) * 256 + d]);
                qh[d] = 0.92f * kd + 0.39f * qh[d];
            }
            rms_unit_256(qh);
        }
    }

    // Independent float64 reference on all checked rows:
    // - even heads: peaked softmax (assert min_even_peak >= 0.70)
    // - odd heads: spread-out softmax (assert max_odd_peak < 0.25)
    float scale = 0.0625f;
    uint32_t scale_u32; memcpy(&scale_u32, &scale, 4);
    double *attn_ref = malloc((size_t)n_chk * 16 * 256 * sizeof(double));
    double min_even_peak = 1.0, max_odd_peak = 0.0;
    for (int ri = 0; ri < n_chk; ri++) {
        int r = rows[ri];
        uint32_t pos = (uint32_t)(pos0 + r), nv = (pos + 1) >> 2, tail = (pos + 1) & 3;
        uint32_t n_cells = (nv <= 512 ? nv : 512) * 4 + tail;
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
                for (int d = 0; d < 256; d++) s += (double)q_out[((size_t)r * 16 + h) * 256 + d] * f16_to_f64(k_cache16[((size_t)c * 2 + g) * 256 + d]);
                s *= scale; scores[ci] = s; if (s > mx) mx = s;
            }
            double sum = 0;
            for (uint32_t ci = 0; ci < n_cells; ci++) { scores[ci] = exp(scores[ci] - mx); sum += scores[ci]; }
            double peak_p = 1.0 / sum;
            if ((h & 1) == 0) {
                if (peak_p < min_even_peak) min_even_peak = peak_p;
            } else {
                if (peak_p > max_odd_peak) max_odd_peak = peak_p;
            }
            for (int d = 0; d < 256; d++) {
                double o = 0;
                for (uint32_t ci = 0; ci < n_cells; ci++) o += scores[ci] * f16_to_f64(v_cache16[((size_t)cells[ci] * 2 + g) * 256 + d]);
                attn_ref[((size_t)ri * 16 + h) * 256 + d] = (o / sum) * sig_d(gate_out[((size_t)r * 16 + h) * 256 + d]);
            }
        }
        free(cells); free(scores);
    }
    if (min_even_peak < 0.70) {
        fprintf(stderr, "FAIL: peaked attention fixture (even heads) too flat (min_even_peak=%.3f < 0.70)\n", min_even_peak);
        exit(1);
    }
    if (max_odd_peak >= 0.25) {
        fprintf(stderr, "FAIL: spread attention fixture (odd heads) unexpectedly peaked (max_odd_peak=%.3f >= 0.25)\n", max_odd_peak);
        exit(1);
    }

    // 1. pf_qsa_fattn_kv16 (mode 1 F16 K/V -> hi/lo split + mode 0 gathered attention)
    //    Test mode 1 in TWO incremental steps with the split border INSIDE a 4-token block!
    //    Step 1 converts blocks [0 .. b_split] while tokens >= split_tok still hold poison values;
    //    Step 2 restores the real K/V tokens [split_tok .. total_kv) and re-converts from non-zero
    //    first_block = b_split (covering the incomplete border block + all remaining blocks).
    KernInfo k_fa16 = get_kern(ctx, "pf_qsa_fattn_kv16");
    // Choose a split border inside a 4-token block (split_tok % 4 == 2):
    // for pos0=1024,nrows=2048 -> split_tok=2050 (b_split=512); for pos0=16384,nrows=64 -> split_tok=16418 (b_split=4104).
    int split_tok = ((pos0 + nrows / 2) & ~3) + 2;
    if (split_tok >= total_kv) split_tok = ((total_kv - 2) & ~3) + 2;
    int b_split = split_tok >> 2;
    int step1_nblocks = b_split + 1;
    int step2_first = b_split;
    int step2_nblocks = nblocks - step2_first;
    // Save real K/V from split_tok onward and poison those rows during Step 1 to prove Step 2 re-converts b_split!
    size_t tail_kv_elems = (size_t)(nblocks * 4 - split_tok) * 2 * 256;
    uint16_t *saved_k = malloc(tail_kv_elems * 2);
    uint16_t *saved_v = malloc(tail_kv_elems * 2);
    memcpy(saved_k, k_cache16 + (size_t)split_tok * 2 * 256, tail_kv_elems * 2);
    memcpy(saved_v, v_cache16 + (size_t)split_tok * 2 * 256, tail_kv_elems * 2);
    uint16_t poison_f16 = f32_to_f16(500.0f);
    for (size_t i = 0; i < tail_kv_elems; i++) {
        k_cache16[(size_t)split_tok * 2 * 256 + i] = poison_f16;
        v_cache16[(size_t)split_tok * 2 * 256 + i] = poison_f16;
    }
    struct __attribute__((packed)) { uint64_t a0, a1, a2, a3, a4, a5; uint32_t u0, u1, u2, mode; } ka_fa1_s1 = {
        (uint64_t)KS, (uint64_t)k_cache16, (uint64_t)v_cache16, (uint64_t)VS, 0, 0, 0, (uint32_t)step1_nblocks, 0, 1
    };
    dispatch_sync(ctx, k_fa16, (uint32_t)step1_nblocks, 128, &ka_fa1_s1, k_fa16.karg_sz);
    // Restore real K/V for the second chunk and run mode 1 from non-zero first_block = b_split!
    memcpy(k_cache16 + (size_t)split_tok * 2 * 256, saved_k, tail_kv_elems * 2);
    memcpy(v_cache16 + (size_t)split_tok * 2 * 256, saved_v, tail_kv_elems * 2);
    free(saved_k); free(saved_v);
    struct __attribute__((packed)) { uint64_t a0, a1, a2, a3, a4, a5; uint32_t u0, u1, u2, mode; } ka_fa1_s2 = {
        (uint64_t)KS, (uint64_t)k_cache16, (uint64_t)v_cache16, (uint64_t)VS, 0, 0, (uint32_t)step2_first, (uint32_t)step2_nblocks, 0, 1
    };
    dispatch_sync(ctx, k_fa16, (uint32_t)step2_nblocks, 128, &ka_fa1_s2, k_fa16.karg_sz);
    struct __attribute__((packed)) {
        uint64_t q, ks, vs, sel, out, gate; uint32_t pos0, nrows, scale_u32, mode;
    } ka_fa0 = { (uint64_t)q_out, (uint64_t)KS, (uint64_t)VS, (uint64_t)sel, (uint64_t)out_fattn16, (uint64_t)gate_out, (uint32_t)pos0, (uint32_t)nrows, scale_u32, 0 };
    dispatch_sync(ctx, k_fa16, (uint32_t)(((nrows + 1) / 2) * 2), 128, &ka_fa0, k_fa16.karg_sz);

    char tag[160];
    snprintf(tag, sizeof(tag), "pf_qsa_fattn_kv16[%s,2step@%d,ev>=%.2f,od<=%.2f]", label, split_tok, min_even_peak, max_odd_peak);
    check_guard(tag, out_fattn16, q_pay, grd);
    float *fa_got = malloc((size_t)n_chk * 16 * 256 * 4);
    for (int ri = 0; ri < n_chk; ri++) memcpy(fa_got + (size_t)ri * 16 * 256, out_fattn16 + (size_t)rows[ri] * 16 * 256, 16 * 256 * 4);
    require_pass(tag, eval_err(fa_got, attn_ref, (size_t)n_chk * 16 * 256, 1e-4, 2e-4, 1e-3), (size_t)n_chk * 16 * 256);

    // Also run one-shot mode 1 from block 0 and verify 0-ULP bit-identity against the two-step incremental result!
    float *out_fattn16_1step = gpu_alloc_guarded(ctx, q_pay, grd);
    struct __attribute__((packed)) { uint64_t a0, a1, a2, a3, a4, a5; uint32_t u0, u1, u2, mode; } ka_fa1_full = {
        (uint64_t)KS, (uint64_t)k_cache16, (uint64_t)v_cache16, (uint64_t)VS, 0, 0, 0, (uint32_t)nblocks, 0, 1
    };
    dispatch_sync(ctx, k_fa16, (uint32_t)nblocks, 128, &ka_fa1_full, k_fa16.karg_sz);
    ka_fa0.out = (uint64_t)out_fattn16_1step;
    dispatch_sync(ctx, k_fa16, (uint32_t)(((nrows + 1) / 2) * 2), 128, &ka_fa0, k_fa16.karg_sz);
    size_t diff_bits = 0;
    for (size_t i = 0; i < (size_t)nrows * 16 * 256; i++) {
        uint32_t a, b; memcpy(&a, &out_fattn16[i], 4); memcpy(&b, &out_fattn16_1step[i], 4);
        if (a != b) diff_bits++;
    }
    if (diff_bits != 0) {
        fprintf(stderr, "FAIL: two-step mode 1 (border tok=%d, blk=%d) differed from single-pass by %zu elements!\n", split_tok, b_split, diff_bits);
        exit(1);
    }
    printf("PASS pf_qsa_fattn_kv16_2step_bitexact[%s] border_tok=%d b_split=%d diff_bits=0\n", label, split_tok, b_split);
    hsa_amd_memory_pool_free(out_fattn16_1step);

    if (plant_mutant) {
        // Negative proof A: leave one selected block out of the CPU reference on a spread-out (odd) head
        // and verify the parity check rejects the mismatch!
        int ri_m = n_chk - 1, r_m = rows[ri_m], h_m = 1, g_m = h_m >> 3;
        uint32_t pos_m = (uint32_t)(pos0 + r_m), nv_m = (pos_m + 1) >> 2, tail_m = (pos_m + 1) & 3;
        uint32_t n_cells_m = (nv_m <= 512 ? nv_m : 512) * 4 + tail_m;
        uint32_t *srow_m = sel + (size_t)r_m * 1024;
        double *scores_m = malloc(n_cells_m * sizeof(double));
        uint32_t *cells_m = malloc(n_cells_m * 4);
        // Omit selected block index 7 (cells 28..31) from the reference!
        uint32_t kept = 0;
        for (uint32_t ci = 0; ci < n_cells_m; ci++) {
            if (ci >= 28 && ci < 32) continue;
            if (nv_m <= 512) cells_m[kept++] = ci;
            else if (ci < 2048) cells_m[kept++] = (srow_m[4 + (ci >> 2)] << 2) + (ci & 3);
            else cells_m[kept++] = (nv_m << 2) + (ci - 2048);
        }
        double mx_m = -1e30;
        for (uint32_t ci = 0; ci < kept; ci++) {
            uint32_t c = cells_m[ci];
            double s = 0;
            for (int d = 0; d < 256; d++) s += (double)q_out[((size_t)r_m * 16 + h_m) * 256 + d] * f16_to_f64(k_cache16[((size_t)c * 2 + g_m) * 256 + d]);
            s *= scale; scores_m[ci] = s; if (s > mx_m) mx_m = s;
        }
        double sum_m = 0;
        for (uint32_t ci = 0; ci < kept; ci++) { scores_m[ci] = exp(scores_m[ci] - mx_m); sum_m += scores_m[ci]; }
        double ref_dropped[256];
        for (int d = 0; d < 256; d++) {
            double o = 0;
            for (uint32_t ci = 0; ci < kept; ci++) o += scores_m[ci] * f16_to_f64(v_cache16[((size_t)cells_m[ci] * 2 + g_m) * 256 + d]);
            ref_dropped[d] = (o / sum_m) * sig_d(gate_out[((size_t)r_m * 16 + h_m) * 256 + d]);
        }
        ErrStats st_drop = eval_err(fa_got + ((size_t)ri_m * 16 + h_m) * 256, ref_dropped, 256, 1e-4, 2e-4, 1e-3);
        if (st_drop.bad == 0) { fprintf(stderr, "FAIL: omitted selected block on spread head %d unexpectedly PASSED!\n", h_m); exit(1); }
        printf("PASS dropped_block_spread_head_rejected         row=%d head=%d bad=%zu/256 max=%.3e (expected reject)\n", r_m, h_m, st_drop.bad, st_drop.max_err);
        free(scores_m); free(cells_m);

        // Negative proof B: planted late-row single-element error
        fa_got[(size_t)(n_chk - 1) * 16 * 256 + 16 * 256 - 1] += 0.5f;
        ErrStats st_late = eval_err(fa_got, attn_ref, (size_t)n_chk * 16 * 256, 1e-4, 2e-4, 1e-3);
        if (st_late.bad == 0) { fprintf(stderr, "FAIL: planted late-row error in pf_qsa_fattn_kv16 unexpectedly PASSED!\n"); exit(1); }
        printf("PASS planted_late_row_fattn_long_rejected         row=%d bad=%zu (expected reject)\n", rows[n_chk - 1], st_late.bad);
    }
    free(fa_got);

    // 2. k_qsa_attn_kv16 (decode split-KV, nrows <= 64, full 33-chunk exp2 online softmax combine!)
    if (run_decode_splitk) {
        size_t po_pay = (size_t)nrows * 16 * 33 * 256 * 4, pml_pay = (size_t)nrows * 16 * 33 * 2 * 4;
        float *part_o = gpu_alloc_guarded(ctx, po_pay, grd);
        float *part_ml = gpu_alloc_guarded(ctx, pml_pay, 4096);
        KernInfo k_at = get_kern(ctx, "k_qsa_attn_kv16");
        struct __attribute__((packed)) { uint64_t q, kc, vc, sel, po, pml; uint32_t pos0, nrows, scale_u32, pad; } ka_at = {
            (uint64_t)q_out, (uint64_t)k_cache16, (uint64_t)v_cache16, (uint64_t)sel, (uint64_t)part_o, (uint64_t)part_ml, (uint32_t)pos0, (uint32_t)nrows, scale_u32, 0
        };
        dispatch_sync(ctx, k_at, (uint32_t)(nrows * 2 * 33), 256, &ka_at, k_at.karg_sz);
        snprintf(tag, sizeof(tag), "k_qsa_attn_kv16[%s,n=%d]", label, nrows);
        check_guard(tag, part_o, po_pay, grd);
        check_guard(tag, part_ml, pml_pay, 4096);
        float *at_got = malloc((size_t)n_chk * 16 * 256 * 4);
        for (int ri = 0; ri < n_chk; ri++) {
            int r = rows[ri];
            uint32_t pos = (uint32_t)(pos0 + r), nv = (pos + 1) >> 2, tail = (pos + 1) & 3;
            uint32_t n_cells = (nv <= 512 ? nv : 512) * 4 + tail;
            uint32_t n_chunks = (n_cells + 63) / 64;
            for (int h = 0; h < 16; h++) {
                double gm = -1e30;
                for (uint32_t ch = 0; ch < n_chunks; ch++) {
                    double m = part_ml[(((size_t)r * 16 + h) * 33 + ch) * 2 + 0];
                    if (m > gm) gm = m;
                }
                double gl = 0.0, acc[256] = { 0 };
                for (uint32_t ch = 0; ch < n_chunks; ch++) {
                    double m = part_ml[(((size_t)r * 16 + h) * 33 + ch) * 2 + 0];
                    double l = part_ml[(((size_t)r * 16 + h) * 33 + ch) * 2 + 1];
                    double w = exp2(m - gm);
                    gl += l * w;
                    const float *po = part_o + (((size_t)r * 16 + h) * 33 + ch) * 256;
                    for (int d = 0; d < 256; d++) acc[d] += (double)po[d] * w;
                }
                for (int d = 0; d < 256; d++) {
                    at_got[((size_t)ri * 16 + h) * 256 + d] = (float)((acc[d] / gl) * sig_d(gate_out[((size_t)r * 16 + h) * 256 + d]));
                }
            }
        }
        require_pass(tag, eval_err(at_got, attn_ref, (size_t)n_chk * 16 * 256, 1e-5, 2e-5, 1e-4), (size_t)n_chk * 16 * 256);
        free(at_got);
        hsa_amd_memory_pool_free(part_o); hsa_amd_memory_pool_free(part_ml);
    }

    hsa_amd_memory_pool_free(q_out); hsa_amd_memory_pool_free(gate_out);
    hsa_amd_memory_pool_free(k_cache16); hsa_amd_memory_pool_free(v_cache16);
    hsa_amd_memory_pool_free(sel); hsa_amd_memory_pool_free(KS); hsa_amd_memory_pool_free(VS);
    hsa_amd_memory_pool_free(out_fattn16);
    free(attn_ref);
}

int main(int argc, char **argv) {
    setvbuf(stdout, NULL, _IONBF, 0);
    if (argc < 2) { fprintf(stderr, "Usage: %s <wave1b_gfx1151.hsaco>\n", argv[0]); return 2; }
    HsaCtx ctx;
    hsa_ctx_init(&ctx, argv[1]);
    printf("=== WAVE 1B GFX1151 DIRECT-ROCr HSA PARITY (11 KERNELS, SHORT+2048 CHUNKS, PEAKED LONG-CTX QSA, OOB GUARDS, PLANTED MUTANTS) ===\n");

    // 1. GDN + conv_c: very short chunks (N=1, N=2 verifying partial old-state carry!) + full N=2048 & N=2011
    test_gdn_and_conv(&ctx, 1, 1);
    test_gdn_and_conv(&ctx, 2, 1);
    test_gdn_and_conv(&ctx, 2048, 1);
    test_gdn_and_conv(&ctx, 2011, 1);

    // 2. PLE conv: very short chunks (N=1, N=8 verifying partial 9-row state carry!) + full N=2048 & N=2011
    test_ple_conv_short_or_long(&ctx, 1);
    test_ple_conv_short_or_long(&ctx, 8);
    test_ple_conv_short_or_long(&ctx, 2048);
    test_ple_conv_short_or_long(&ctx, 2011);

    // 3. HC combine+norm, hc_silu, ple_gate, rowdot, rowcopy at N=2048 & N=2011
    test_hc_and_misc(&ctx, 2048);
    test_hc_and_misc(&ctx, 2011);

    // 4. k_qsa_qk_rope_kv16 at pos0=16384 (>16K) and nrows=2011 (>1820 mul_hi division fix)
    test_qk_rope_large(&ctx, 16384, 2011);

    // 5. QSA KV16 peaked attention:
    //    a) Full 2048-row prefill chunk crossing dense -> sparse (pos0=1024, nrows=2048) on pf_qsa_fattn_kv16
    test_qsa_fattn_and_decode(&ctx, 1024, 2048, 0, 0, "p0=1024,n=2048,cross");
    //    b) Long-context >16K sparse+tail with gapped random 512 blocks on pf_qsa_fattn_kv16 AND
    //       k_qsa_attn_kv16 at max nrows=64 (33-chunk split-K) + planted late-row rejection!
    test_qsa_fattn_and_decode(&ctx, 16384, 64, 1, 1, "p0=16384,gapped");

    printf("ALL 11 WAVE 1B GFX1151 KERNELS PASSED!\n");
    hsa_shut_down();
    return 0;
}
