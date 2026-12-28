// SPDX-License-Identifier: Apache-2.0
// Direct-ROCr HSA parity runner for all 24 gfx1151 Wave 1A + Wave 1.5 ROCm/plasm 63fd4bb prefill GEMM,
// MoE, and MoE-routing (`pf_moe_topk`, `pf_moe_group`) kernels.
// Self-contained float64 references (no external ROCm/plasm source dependency).
// - Tests every c2048 kernel at BOTH C=2048 and C=2011 (16 spread rows covering 0..C-1 including first & last).
// - Tests pf_moe_topk & pf_moe_group across C=1..16384 (ties, skewed experts, identical runs, multi-block
//   1024-token boundaries, bit-exact group check, OOB guards, and planted topk-perturb & group-swap negative checks).
// - Tests MoE expert quant pairs at C=19 (iq4xs+q5k, q4k+q6k, q5k+q5k) and at C=8192 (iq4xs+q5k, q4k+q5k,
//   q5k+q6k), feeding GPU pf_moe_group output directly into hgu -> hdn -> combine_h and verifying 16 spread
//   tokens including 0 and C-1.
// - Places a known canary pattern past the end of every output buffer and fails if any guard byte changes.
// - Reports BOTH output RMS relative error (||got - ref||_2 / ||ref||_2) AND max abs-sum relative error
//   (max_i |got_i - ref_i| / sum_k |x_k w_k|), tests small (0.004), normal (1.0), and large (32.0) input
//   amplitudes, and runs mandatory planted negative checks (both wrong-kernel and single late-row
//   corruption) that MUST fail comparison.
#include "rdna-hsa-parity-common.h"

enum { FMT_Q4_0 = 2, FMT_Q8_0 = 8, FMT_Q4_K = 12, FMT_Q5_K = 13, FMT_Q6_K = 14, FMT_IQ4_XS = 23, FMT_BF16 = 30 };

static const int8_t KVALUES_IQ4NL[16] = { -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113 };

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

static int sigma_col(int c) {
    static const int p[4] = { 0, 2, 1, 3 };
    return (c & ~3) + p[c & 3];
}

typedef struct {
    double max_err;
    double rms_rel;       // ||got - ref||_2 / ||ref||_2
    double max_abs_sum_r; // max_i |got_i - ref_i| / sum_k |x_k w_k|
    size_t bad;
} DenseErrStats;

static DenseErrStats eval_err_abssum(const float *got, const double *ref, const double *abs_sum, size_t n, double rms_lim, double abs_sum_lim, double atol) {
    DenseErrStats st = { 0 };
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

static void require_pass_abssum(const char *tag, DenseErrStats st, size_t n) {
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
        require_pass_abssum(tag, eval_err_abssum(Hgot, Href, Habs, (size_t)n_chk * N, rms_lim, abssum_lim, 0.02 * amp * amp + 1e-4), (size_t)n_chk * N);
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
            require_pass_abssum(tag, eval_err_abssum(Ygot, Yref, Yabs, (size_t)n_chk * N, rms_lim, abssum_lim, 1e-4 * amp + 1e-5), (size_t)n_chk * N);
            free(Yref); free(Yabs); free(Ygot);
        }
    }
    free(wr);
    hsa_amd_memory_pool_free(X);
    for (int s = 0; s < nsegs; s++) { hsa_amd_memory_pool_free(W[s]); hsa_amd_memory_pool_free(Y[s]); }
    free(Xd_chk); free(Xf);
}

static void test_bf16(HsaCtx *ctx, const char *bf_name, int C, int nsegs, const int *segN, uint32_t grid_wg) {
    KernInfo k_bf = get_kern(ctx, bf_name);
    int K = 2048;
    float *X = gpu_alloc(ctx, (size_t)C * K * 4);
    rng_seed(0xBF160000ULL ^ (uint64_t)C ^ ((uint64_t)segN[0] << 12));
    for (size_t i = 0; i < (size_t)C * K; i++) X[i] = rng_f(-1.0f, 1.0f);
    uint16_t *W[2] = { 0 };
    float *Ybf[2] = { 0 };
    size_t y_pay[2] = { 0 }, y_grd[2] = { 0 };
    for (int s = 0; s < nsegs; s++) {
        W[s] = gpu_alloc(ctx, (size_t)segN[s] * K * 2);
        rand_blocks(FMT_BF16, (uint8_t *)W[s], (size_t)segN[s] * K);
        y_pay[s] = (size_t)C * segN[s] * 4;
        y_grd[s] = (size_t)32 * segN[s] * 4;
        if (y_grd[s] < 4096) y_grd[s] = 4096;
        Ybf[s] = gpu_alloc_guarded(ctx, y_pay[s], y_grd[s]);
    }
    struct __attribute__((packed)) { uint64_t X; uint32_t C, pad; uint64_t W0, Y0, W1, Y1; } ka = {
        (uint64_t)X, (uint32_t)C, 0, (uint64_t)W[0], (uint64_t)Ybf[0], (uint64_t)W[1], (uint64_t)Ybf[1]
    };
    dispatch_sync(ctx, k_bf, grid_wg, 128, &ka, k_bf.karg_sz);

    int rows[16];
    int n_chk = pick_spread_rows(C, rows, 16);
    for (int s = 0; s < nsegs; s++) {
        int N = segN[s];
        char t1[128];
        snprintf(t1, sizeof(t1), "%s[C=%d,s%d]", bf_name, C, s);
        check_guard(t1, Ybf[s], y_pay[s], y_grd[s]);
        double *Yref = malloc((size_t)n_chk * N * sizeof(double)), *Yabs = malloc((size_t)n_chk * N * sizeof(double));
        float *Gbf = malloc((size_t)n_chk * N * 4);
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
        }
        require_pass_abssum(t1, eval_err_abssum(Gbf, Yref, Yabs, (size_t)n_chk * N, 1e-4, 1e-4, 1e-4), (size_t)n_chk * N);
        free(Yref); free(Yabs); free(Gbf);
    }
    hsa_amd_memory_pool_free(X);
    for (int s = 0; s < nsegs; s++) { hsa_amd_memory_pool_free(W[s]); hsa_amd_memory_pool_free(Ybf[s]); }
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
    require_pass_abssum(t1, eval_err_abssum(Ygot, Yref, Yabs, (size_t)n_chk * N, 1e-5, 1e-4, 1e-5), (size_t)n_chk * N);
    require_pass_abssum(t2, eval_err_abssum(cq8_deq, Yref, Yabs, (size_t)n_chk * N, 1.5e-2, 2e-2, 2e-2), (size_t)n_chk * N);

    hsa_amd_memory_pool_free(X); hsa_amd_memory_pool_free(W); hsa_amd_memory_pool_free(Y);
    hsa_amd_memory_pool_free(RES); hsa_amd_memory_pool_free(RSTD); hsa_amd_memory_pool_free(NW); hsa_amd_memory_pool_free(CQ8);
    free(Xf); free(Xd_chk); free(Yref); free(Yabs); free(wr); free(gate); free(Ygot); free(cq8_deq); free(tmp);
}

static void test_moe_topk_and_group(HsaCtx *ctx) {
    KernInfo k_topk = get_kern(ctx, "pf_moe_topk");
    KernInfo k_grp = get_kern(ctx, "pf_moe_group");
    if (k_topk.lds != 0 || k_topk.karg_sz != 32) {
        fprintf(stderr, "FAIL pf_moe_topk metadata lds=%u karg=%u\n", k_topk.lds, k_topk.karg_sz);
        exit(1);
    }
    if (k_grp.lds != 53248 || k_grp.karg_sz != 56) {
        fprintf(stderr, "FAIL pf_moe_group metadata lds=%u karg=%u\n", k_grp.lds, k_grp.karg_sz);
        exit(1);
    }

    const int cs[] = { 1, 7, 8, 9, 31, 32, 33, 512, 1023, 1024, 1025, 2011, 2048, 8192, 16384 };
    const int ncs = (int)(sizeof(cs) / sizeof(cs[0]));
    const int E = 256;

    for (int ci = 0; ci < ncs; ci++) {
        int C = cs[ci];
        int slots = C * 8;
        size_t grd = 4096;

        // 1. Test pf_moe_topk (including exact 4-way ties on row 0 and last row).
        float *logits = gpu_alloc(ctx, (size_t)C * E * 4);
        uint32_t *ids_g = gpu_alloc_guarded(ctx, (size_t)slots * 4, grd);
        float *w_g = gpu_alloc_guarded(ctx, (size_t)slots * 4, grd);
        rng_seed(0x544F504BULL ^ (uint64_t)C);
        for (int r = 0; r < C; r++) {
            for (int e = 0; e < E; e++) logits[(size_t)r * E + e] = rng_f(-4.0f, 4.0f);
        }
        // Plant deterministic ties on row 0 and row C-1 (the halving tree decides tie order).
        for (int ti = 0; ti < 2; ti++) {
            int r = (ti == 0) ? 0 : (C - 1);
            for (int e = 0; e < E; e++) logits[(size_t)r * E + e] = -12.0f;
            logits[(size_t)r * E + 5] = 4.0f;
            logits[(size_t)r * E + 17] = 4.0f;
            logits[(size_t)r * E + 130] = 4.0f;
            logits[(size_t)r * E + 250] = 4.0f;
            logits[(size_t)r * E + 3] = 2.0f;
            logits[(size_t)r * E + 99] = 2.0f;
            logits[(size_t)r * E + 200] = 2.0f;
            logits[(size_t)r * E + 255] = 2.0f;
        }
        struct __attribute__((packed)) { uint64_t ids, w, logits; uint32_t C, pad; } ka_tk = {
            (uint64_t)ids_g, (uint64_t)w_g, (uint64_t)logits, (uint32_t)C, 0
        };
        uint32_t grid_tk = (uint32_t)((C + 7) / 8);
        dispatch_sync(ctx, k_topk, grid_tk, 256, &ka_tk, k_topk.karg_sz);

        char t_tk[96]; snprintf(t_tk, sizeof(t_tk), "pf_moe_topk[C=%d]", C);
        check_guard(t_tk, ids_g, (size_t)slots * 4, grd);
        check_guard(t_tk, w_g, (size_t)slots * 4, grd);

        double max_w_err = 0.0;
        for (int r = 0; r < C; r++) {
            const float *lr = logits + (size_t)r * E;
            double maxv = lr[0], probs[256], esum = 0.0;
            for (int e = 1; e < E; e++) if (lr[e] > maxv) maxv = lr[e];
            for (int e = 0; e < E; e++) { probs[e] = exp((double)lr[e] - maxv); esum += probs[e]; }
            for (int e = 0; e < E; e++) probs[e] /= esum;
            uint32_t ref_id[8]; double ref_w[8], wsum = 0.0;
            double tv[256]; uint32_t ti[256];
            for (int k = 0; k < 8; k++) {
                for (int e = 0; e < E; e++) { tv[e] = probs[e]; ti[e] = (uint32_t)e; }
                for (int s = 128; s >= 1; s >>= 1) {
                    for (int l = 0; l < s; l++) {
                        if (tv[l + s] > tv[l]) { tv[l] = tv[l + s]; ti[l] = ti[l + s]; }
                    }
                }
                ref_id[k] = ti[0]; ref_w[k] = tv[0]; wsum += tv[0]; probs[ti[0]] = -1.0;
            }
            for (int k = 0; k < 8; k++) {
                if (ids_g[(size_t)r * 8 + k] != ref_id[k]) {
                    fprintf(stderr, "FAIL %-44s row=%d k=%d id got=%u ref=%u\n",
                            t_tk, r, k, ids_g[(size_t)r * 8 + k], ref_id[k]);
                    exit(1);
                }
                double e = fabs((double)w_g[(size_t)r * 8 + k] - ref_w[k] / wsum);
                if (e > max_w_err) max_w_err = e;
                if (e > 2e-6 || !isfinite(w_g[(size_t)r * 8 + k])) {
                    fprintf(stderr, "FAIL %-44s row=%d k=%d w got=%.8f ref=%.8f err=%.3e\n",
                            t_tk, r, k, w_g[(size_t)r * 8 + k], ref_w[k] / wsum, e);
                    exit(1);
                }
            }
        }
        // Check exact halving-tree tie order on row 0 and last row
        const uint32_t tie_exp[8] = { 130, 250, 17, 5, 200, 3, 99, 255 };
        for (int k = 0; k < 8; k++) {
            if (ids_g[k] != tie_exp[k] || ids_g[(size_t)(C - 1) * 8 + k] != tie_exp[k]) {
                fprintf(stderr, "FAIL %-44s tie break mismatch at k=%d\n", t_tk, k);
                exit(1);
            }
        }
        printf("PASS %-48s rows=%-6d exact_ids=1 max_w_err=%.3e\n", t_tk, C, max_w_err);

        // Planted negative check for pf_moe_topk at C=16384: boosting expert 7 on row C-1 MUST flip top-1!
        if (C == 16384) {
            logits[(size_t)(C - 1) * E + 7] = 10.0f;
            dispatch_sync(ctx, k_topk, grid_tk, 256, &ka_tk, k_topk.karg_sz);
            if (ids_g[(size_t)(C - 1) * 8 + 0] == tie_exp[0]) {
                fprintf(stderr, "FAIL: planted logit boost in pf_moe_topk C=16384 unexpectedly PASSED!\n");
                exit(1);
            }
            printf("PASS planted_pf_moe_topk_c16384_perturb_rejected  got_top0=%u expected_ne=%u (expected reject)\n",
                   ids_g[(size_t)(C - 1) * 8 + 0], tie_exp[0]);
        }

        // 2. Test pf_moe_group on mixed uniform + skewed-12 + identical-row routing (BIT-EXACT!).
        uint32_t *grp_ids = gpu_alloc(ctx, (size_t)slots * 4);
        float *grp_w = gpu_alloc(ctx, (size_t)slots * 4);
        rng_seed(0x47524F55ULL ^ (uint64_t)C);
        for (int t = 0; t < C; t++) {
            uint32_t *r = grp_ids + (size_t)t * 8;
            int kind = (t / 37) % 4;
            if (kind == 3 && t > 0) {
                memcpy(r, r - 8, 32);
            } else {
                for (int j = 0; j < 8; ) {
                    uint32_t e = (kind == 2) ? (rng_u32() % 12u) : (rng_u32() % 256u);
                    int dup = 0;
                    for (int i = 0; i < j; i++) dup |= (r[i] == e);
                    if (!dup) r[j++] = e;
                }
            }
            for (int j = 0; j < 8; j++) grp_w[(size_t)t * 8 + j] = rng_f(0.01f, 0.99f);
        }
        uint32_t *einfo_g = gpu_alloc_guarded(ctx, (size_t)E * 8, grd);
        uint32_t *stok_g = gpu_alloc_guarded(ctx, (size_t)slots * 4, grd);
        float *sw_g = gpu_alloc_guarded(ctx, (size_t)slots * 4, grd);
        uint32_t *tslot_g = gpu_alloc_guarded(ctx, (size_t)slots * 4, grd);
        struct __attribute__((packed)) {
            uint64_t topk_ids, topk_w; uint32_t C, pad;
            uint64_t einfo, slot_tok, slot_w, tok_slot;
        } ka_grp = {
            (uint64_t)grp_ids, (uint64_t)grp_w, (uint32_t)C, 0,
            (uint64_t)einfo_g, (uint64_t)stok_g, (uint64_t)sw_g, (uint64_t)tslot_g
        };
        dispatch_sync(ctx, k_grp, 1, 1024, &ka_grp, k_grp.karg_sz);

        char t_grp[96]; snprintf(t_grp, sizeof(t_grp), "pf_moe_group[C=%d]", C);
        check_guard(t_grp, einfo_g, (size_t)E * 8, grd);
        check_guard(t_grp, stok_g, (size_t)slots * 4, grd);
        check_guard(t_grp, sw_g, (size_t)slots * 4, grd);
        check_guard(t_grp, tslot_g, (size_t)slots * 4, grd);

        uint32_t *einfo_r = calloc((size_t)E * 2, 4);
        uint32_t *stok_r = malloc((size_t)slots * 4);
        float *sw_r = malloc((size_t)slots * 4);
        uint32_t *tslot_r = malloc((size_t)slots * 4);
        uint32_t cnt[256] = { 0 }, fill[256] = { 0 }, acc = 0;
        for (int i = 0; i < slots; i++) cnt[grp_ids[i]]++;
        for (int e = 0; e < E; e++) { einfo_r[2 * e] = acc; einfo_r[2 * e + 1] = cnt[e]; acc += cnt[e]; }
        for (int t = 0; t < C; t++) for (int j = 0; j < 8; j++) {
            uint32_t e = grp_ids[(size_t)t * 8 + j];
            uint32_t s = einfo_r[2 * e] + fill[e]++;
            stok_r[s] = (uint32_t)t;
            sw_r[s] = grp_w[(size_t)t * 8 + j];
            tslot_r[(size_t)t * 8 + j] = s;
        }
        if (memcmp(einfo_g, einfo_r, (size_t)E * 8) != 0 ||
            memcmp(stok_g, stok_r, (size_t)slots * 4) != 0 ||
            memcmp(sw_g, sw_r, (size_t)slots * 4) != 0 ||
            memcmp(tslot_g, tslot_r, (size_t)slots * 4) != 0) {
            fprintf(stderr, "FAIL %-44s bit-exact mismatch against CPU reference\n", t_grp);
            exit(1);
        }
        printf("PASS %-48s slots=%-6d bit_exact=1 (einfo+slot_tok+slot_w+tok_slot)\n", t_grp, slots);

        // Planted negative check at C=16384: swapping two experts on token 16383 MUST be detected!
        if (C == 16384) {
            uint32_t tmp_id = grp_ids[(size_t)(C - 1) * 8 + 0];
            grp_ids[(size_t)(C - 1) * 8 + 0] = grp_ids[(size_t)(C - 1) * 8 + 1];
            grp_ids[(size_t)(C - 1) * 8 + 1] = tmp_id;
            dispatch_sync(ctx, k_grp, 1, 1024, &ka_grp, k_grp.karg_sz);
            if (memcmp(tslot_g, tslot_r, (size_t)slots * 4) == 0) {
                fprintf(stderr, "FAIL: planted expert swap in pf_moe_group C=16384 unexpectedly PASSED!\n");
                exit(1);
            }
            printf("PASS planted_pf_moe_group_c16384_swap_rejected    (expected reject)\n");
        }

        free(einfo_r); free(stok_r); free(sw_r); free(tslot_r);
        hsa_amd_memory_pool_free(logits); hsa_amd_memory_pool_free(ids_g); hsa_amd_memory_pool_free(w_g);
        hsa_amd_memory_pool_free(grp_ids); hsa_amd_memory_pool_free(grp_w);
        hsa_amd_memory_pool_free(einfo_g); hsa_amd_memory_pool_free(stok_g);
        hsa_amd_memory_pool_free(sw_g); hsa_amd_memory_pool_free(tslot_g);
    }
}

static void test_moe_h16(HsaCtx *ctx, const char *hgu_name, int gu_fmt, const char *hdn_name, int dn_fmt, int C) {
    KernInfo k_grp = get_kern(ctx, "pf_moe_group");
    KernInfo k_gu = get_kern(ctx, hgu_name), k_dn = get_kern(ctx, hdn_name), k_cb = get_kern(ctx, "pf_gemm_moe_combine_h");
    int K = 2048, FFN = 512, NOUT = 2048, E = 256, slots = C * 8;
    rng_seed(0x4D4F4500ULL ^ (uint64_t)C ^ (uint64_t)gu_fmt ^ ((uint64_t)dn_fmt << 8));
    uint32_t *ids = gpu_alloc(ctx, (size_t)slots * 4); float *wts = gpu_alloc(ctx, (size_t)slots * 4);
    for (int t = 0; t < C; t++) {
        float ws = 0;
        for (int j = 0; j < 8; j++) { ids[t * 8 + j] = (uint32_t)((t * 7 + j * 13) % E); wts[t * 8 + j] = rng_f(0.05f, 1.0f); ws += wts[t * 8 + j]; }
        for (int j = 0; j < 8; j++) wts[t * 8 + j] /= ws;
    }
    uint32_t *einfo = gpu_alloc(ctx, (size_t)E * 8), *slot_tok = gpu_alloc(ctx, (size_t)slots * 4), *tok_slot = gpu_alloc(ctx, (size_t)slots * 4);
    float *slot_w = gpu_alloc(ctx, (size_t)slots * 4);
    struct __attribute__((packed)) {
        uint64_t topk_ids, topk_w; uint32_t C, pad;
        uint64_t einfo, slot_tok, slot_w, tok_slot;
    } ka_grp = {
        (uint64_t)ids, (uint64_t)wts, (uint32_t)C, 0,
        (uint64_t)einfo, (uint64_t)slot_tok, (uint64_t)slot_w, (uint64_t)tok_slot
    };
    dispatch_sync(ctx, k_grp, 1, 1024, &ka_grp, k_grp.karg_sz);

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
    require_pass_abssum(tag, eval_err_abssum(OutGot, OutRef, OutAbs, (size_t)n_chk * NOUT, 3.0e-3, 3.0e-3, 1e-2), (size_t)n_chk * NOUT);

    // For C=8192, also plant a single error in the LAST checked token (token 8191) and prove the checker rejects it!
    if (C == 8192) {
        OutGot[(size_t)(n_chk - 1) * NOUT + (NOUT - 1)] += 5.0f;
        DenseErrStats st_late = eval_err_abssum(OutGot, OutRef, OutAbs, (size_t)n_chk * NOUT, 3.0e-3, 3.0e-3, 1e-2);
        if (st_late.bad == 0) {
            fprintf(stderr, "FAIL: planted late-row error at MoE token 8191 unexpectedly PASSED!\n");
            exit(1);
        }
        printf("PASS planted_late_row_moe_c8192_rejected        row=%d rms_rel=%.3e bad=%zu (expected reject)\n",
               rows[n_chk - 1], st_late.rms_rel, st_late.bad);
    }

    hsa_amd_memory_pool_free(ids); hsa_amd_memory_pool_free(wts);
    hsa_amd_memory_pool_free(einfo); hsa_amd_memory_pool_free(slot_tok); hsa_amd_memory_pool_free(slot_w);
    hsa_amd_memory_pool_free(tok_slot); hsa_amd_memory_pool_free(X); hsa_amd_memory_pool_free(Wg);
    hsa_amd_memory_pool_free(Wu); hsa_amd_memory_pool_free(Wd); hsa_amd_memory_pool_free(H);
    hsa_amd_memory_pool_free(Ypair); hsa_amd_memory_pool_free(Out);
    free(Xf); free(Xd_chk); free(OutRef); free(OutAbs); free(OutGot); free(wg_r); free(wu_r); free(wd_r); free(h_row);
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
    DenseErrStats st_wrong = eval_err_abssum(Ygot, Yref, Yabs, (size_t)n_chk * N, 5e-3, 1e-3, 1e-3);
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
    DenseErrStats st_late = eval_err_abssum(Ygot, Yref, Yabs, (size_t)n_chk * N, 5e-3, 1e-3, 1e-3);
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
    printf("=== WAVE 1A + 1.5 + 2C GFX1151 DIRECT-ROCr HSA PARITY (28 KERNELS, C=2048/2011, MTP Q5_K, C=1..16384 ROUTE, ALL 3 MOE PAIRS AT C=8192) ===\n");

    int n_gdn[] = { 12288 }, n_qsa[] = { 8192, 512, 512 }, n_out[] = { 2048 }, n_shgu[] = { 512, 512 };
    int n_ba[] = { 64 }, n_hcdn[] = { 260 }, n_hcup[] = { 8192 }, n_mtpkv[] = { 512, 512 };
    int n_rtr[] = { 256 }, n_ple[] = { 8192, 2048 }, n_idx[] = { 512, 128 };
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

    // 4. BF16 WMMA c2048 (3 kernels, C=2048 & C=2011)
    for (int ci = 0; ci < 2; ci++) {
        int C = cs[ci];
        test_bf16(&ctx, "pf_gemm_bf16_router_c2048",  C, 1, n_rtr, 256);
        test_bf16(&ctx, "pf_gemm_bf16_ple_c2048",     C, 2, n_ple, 10240);
        test_bf16(&ctx, "pf_gemm_bf16_indexer_c2048", C, 2, n_idx, 640);
    }

    // 4b. Wave 2C blk.40 MTP Q5_K c2048 (4 kernels, C=2048 & C=2011)
    for (int ci = 0; ci < 2; ci++) {
        int C = cs[ci];
        test_dense(&ctx, "pf_gemm_mtp_eh_c2048",    C, 4096, FMT_Q5_K, 1, n_out,   0, 0, 0, 1024, 1.0f, 1e-4, 1e-4);
        test_dense(&ctx, "pf_gemm_mtp_hc_dn_c2048", C, 8192, FMT_Q5_K, 1, n_hcdn,  0, 0, 0, 320,  1.0f, 1e-4, 1e-4);
        test_dense(&ctx, "pf_gemm_mtp_hc_up_c2048", C, 256,  FMT_Q5_K, 1, n_hcup,  0, 0, 0, 4096, 1.0f, 1e-4, 1e-4);
        test_dense(&ctx, "pf_gemm_mtp_kv_c2048",    C, 2048, FMT_Q5_K, 2, n_mtpkv, 0, 0, 0, 512,  1.0f, 1e-4, 1e-4);
    }

    // 5. Wave 1.5 MoE routing kernels (pf_moe_topk + pf_moe_group, C=1..16384, ties, bit-exact, planted swap)
    test_moe_topk_and_group(&ctx);

    // 6. MoE FP16 WMMA c2048 + combine_h fed by GPU pf_moe_group (C=19 and ALL 3 quant pairs at C=8192)
    test_moe_h16(&ctx, "pf_gemm_moe_hgu_iq4xs_c2048", FMT_IQ4_XS, "pf_gemm_moe_hdn_q5k_y16_c2048", FMT_Q5_K, 19);
    test_moe_h16(&ctx, "pf_gemm_moe_hgu_q4k_c2048",   FMT_Q4_K,   "pf_gemm_moe_hdn_q6k_y16_c2048", FMT_Q6_K, 19);
    test_moe_h16(&ctx, "pf_gemm_moe_hgu_q5k_c2048",   FMT_Q5_K,   "pf_gemm_moe_hdn_q5k_y16_c2048", FMT_Q5_K, 19);
    test_moe_h16(&ctx, "pf_gemm_moe_hgu_iq4xs_c2048", FMT_IQ4_XS, "pf_gemm_moe_hdn_q5k_y16_c2048", FMT_Q5_K, 8192);
    test_moe_h16(&ctx, "pf_gemm_moe_hgu_q4k_c2048",   FMT_Q4_K,   "pf_gemm_moe_hdn_q5k_y16_c2048", FMT_Q5_K, 8192);
    test_moe_h16(&ctx, "pf_gemm_moe_hgu_q5k_c2048",   FMT_Q5_K,   "pf_gemm_moe_hdn_q6k_y16_c2048", FMT_Q6_K, 8192);

    // 7. Mandatory planted negative checks (wrong kernel + late-row single-element tamper)
    test_planted_mutants(&ctx);

    printf("ALL 28 WAVE 1A + 1.5 + 2C GFX1151 KERNELS (C=2048/2011, MTP Q5_K, C=1..16384 ROUTE, ALL 3 MOE PAIRS AT C=8192) PASSED!\n");
    hsa_shut_down();
    return 0;
}
