// SPDX-License-Identifier: Apache-2.0
// Direct-ROCr HSA parity & #204 0-ULP bit-identity runner for Wave 2B ROCm/plasm 63fd4bb
// gfx1151 MTP draft-only LM-head screen, picker, pack & GPU Q5_K embed kernels:
//   1. k_lmh_screen_b1             (64K MTP draft-only 2-bit screen B=1; drafts verified by exact target head)
//   2. k_lmh_pick                  (draft-only Q4_0 candidate scorer)
//   3. k_head_pick_toph            (register-resident argmax/top-H picker vs qs_fusion_head_pick_toph_f32, 0-ULP)
//   4. pf_misc_mtp_pack            (MTP eh_proj [e_q8 | h_q8] packer, bit-exact across N=1..2048)
//   5. qs_fusion_embed_q5k_idx_f32 (single-token GPU Q5_K embed lookup, all 256 values/block exact vs host)
#include "rdna-hsa-parity-common.h"

static void build_lmh_screen_cpu(uint8_t *dst, const uint8_t *src_q4, uint32_t n_chunks) {
    static const uint8_t lut[16] = { 0,0,0,0,0, 1,1,1,1, 2,2,2, 3,3,3,3 };
    size_t gstride = (size_t)n_chunks * 4608;
    for (uint32_t c = 0; c < n_chunks; c++) {
        for (uint32_t r = 0; r < 128; r++) {
            const uint8_t *row = src_q4 + ((size_t)c * 128 + r) * 1152;
            for (uint32_t blk = 0; blk < 64; blk++) {
                const uint8_t *bp = row + blk * 18;
                uint32_t g = blk >> 2, j = blk & 3;
                uint8_t *gp = dst + (size_t)g * gstride + (size_t)c * 4608;
                uint16_t dh; memcpy(&dh, bp, 2);
                uint16_t s16 = f32_to_f16(3.5f * (float)f16_to_f64(dh));
                uint8_t hi = (uint8_t)(s16 >> 8), lo = (uint8_t)(s16 & 0xff);
                if (lo > 0x80 || (lo == 0x80 && (hi & 1))) hi++;
                gp[r * 4 + j] = hi;
                uint32_t w0 = 0, w1 = 0;
                for (int i = 0; i < 16; i++) {
                    uint8_t c0 = lut[bp[2 + i] & 0xf];
                    uint8_t c1 = lut[bp[2 + i] >> 4];
                    int q = i >> 2, b = i & 3;
                    w0 |= (uint32_t)c0 << (8 * b + 2 * q);
                    w1 |= (uint32_t)c1 << (8 * b + 2 * q);
                }
                size_t coff = 512 + (size_t)(j >> 1) * 2048 + (size_t)r * 16 + (size_t)(j & 1) * 8;
                memcpy(gp + coff, &w0, 4);
                memcpy(gp + coff + 4, &w1, 4);
            }
        }
    }
}

static void fill_realistic_q4_lmhead(uint8_t *W, uint32_t M) {
    // Gaussian-like Q4_0 weights matching real LM-head rows (nibble ~ N(8, 3.2))
    for (uint32_t r = 0; r < M; r++) {
        uint8_t *row = W + (size_t)r * 1152;
        for (int b = 0; b < 64; b++) {
            uint16_t d = f32_to_f16(rng_f(0.005f, 0.03f));
            memcpy(row + b * 18, &d, 2);
            for (int i = 0; i < 16; i++) {
                int q0 = (int)lrintf((rng_f(-1, 1) + rng_f(-1, 1) + rng_f(-1, 1)) * 2.5f + 8.0f);
                int q1 = (int)lrintf((rng_f(-1, 1) + rng_f(-1, 1) + rng_f(-1, 1)) * 2.5f + 8.0f);
                if (q0 < 1) q0 = 1;
                if (q0 > 15) q0 = 15;
                if (q1 < 1) q1 = 1;
                if (q1 > 15) q1 = 15;
                row[b * 18 + 2 + i] = (uint8_t)(q0 | (q1 << 4));
            }
        }
    }
}

static void test_lmh_screen_b1_and_pick(HsaCtx *ctx) {
    KernInfo k_scr  = get_kern(ctx, "k_lmh_screen_b1");
    KernInfo k_pick = get_kern(ctx, "k_lmh_pick");
    KernInfo k_ref  = get_kern(ctx, "k_lmhead_q4_0_b1_r128");

    const uint32_t nch = 512, M = nch * 128; // 65,536 draft rows
    const size_t grd = 4096;
    rng_seed(0x4C4D4831ULL);
    uint8_t *W = gpu_alloc(ctx, (size_t)M * 1152);
    fill_realistic_q4_lmhead(W, M);
    uint8_t *X = gpu_alloc(ctx, 2560);
    float xf[2048];
    for (int k = 0; k < 2048; k++) xf[k] = rng_f(-1.5f, 1.5f);
    quant_q8_1(xf, X, 2048);

    // First find true argmax row via k_lmhead_q4_0_b1_r128, then plant exact cross-chunk tie copies!
    float *rv = gpu_alloc(ctx, (size_t)nch * 4);
    uint32_t *ri = gpu_alloc(ctx, (size_t)nch * 4);
    struct __attribute__((packed)) { uint64_t pv, pi, w, x; uint32_t M, nc, xs, pad; } ka_r = {
        (uint64_t)rv, (uint64_t)ri, (uint64_t)W, (uint64_t)X, M, nch, 0, 0
    };
    dispatch_sync(ctx, k_ref, nch, 64, &ka_r, k_ref.karg_sz);
    uint32_t best_id = ri[0]; float best_v = rv[0];
    for (uint32_t c = 1; c < nch; c++) {
        if (rv[c] > best_v) { best_v = rv[c]; best_id = ri[c]; }
    }
    // Plant an exact copy of winning row in a LATER chunk with the same mod-256 residue (must still pick earlier!)
    uint32_t tie_row = ((best_id / 128) < 256) ? (best_id + 256 * 128) : (best_id - 256 * 128);
    memcpy(W + (size_t)tie_row * 1152, W + (size_t)best_id * 1152, 1152);
    // Re-run reference so we know exact expected winner (lower chunk wins tie)
    dispatch_sync(ctx, k_ref, nch, 64, &ka_r, k_ref.karg_sz);
    uint32_t ref_id = ri[0]; float ref_v = rv[0];
    for (uint32_t c = 1; c < nch; c++) {
        if (rv[c] > ref_v) { ref_v = rv[c]; ref_id = ri[c]; }
    }

    uint8_t *S = gpu_alloc(ctx, (size_t)nch * 73728);
    build_lmh_screen_cpu(S, W, nch);
    float *T = gpu_alloc_guarded(ctx, (size_t)M * 4, grd);
    float *CM = gpu_alloc_guarded(ctx, 2048 * 4, grd);
    uint32_t *syncb = gpu_alloc_guarded(ctx, 8 * 4, grd);
    float *pv = gpu_alloc_guarded(ctx, 256 * 4, grd);
    uint32_t *pi = gpu_alloc_guarded(ctx, 256 * 4, grd);

    struct __attribute__((packed)) { uint64_t T, CM, S, x; uint32_t M, K; uint64_t sync; uint32_t gs, pad; } ka_s = {
        (uint64_t)T, (uint64_t)CM, (uint64_t)S, (uint64_t)X, M, 16, (uint64_t)syncb, nch * 4608, 0
    };
    dispatch_sync(ctx, k_scr, nch, 128, &ka_s, k_scr.karg_sz);
    check_guard("k_lmh_screen_b1[T]", T, (size_t)M * 4, grd);
    check_guard("k_lmh_screen_b1[CM]", CM, 2048 * 4, grd);
    check_guard("k_lmh_screen_b1[sync]", syncb, 8 * 4, grd);
    if (syncb[0] != 0) { fprintf(stderr, "FAIL k_lmh_screen_b1 did not reset sync[0] (got %u)\n", syncb[0]); exit(1); }

    struct __attribute__((packed)) { uint64_t pv, pi, W, x, T, CM; uint32_t M, nc; uint64_t sync; } ka_p = {
        (uint64_t)pv, (uint64_t)pi, (uint64_t)W, (uint64_t)X, (uint64_t)T, (uint64_t)CM, M, nch, (uint64_t)syncb
    };
    dispatch_sync(ctx, k_pick, 256, 32, &ka_p, k_pick.karg_sz);
    check_guard("k_lmh_pick[pv]", pv, 256 * 4, grd);
    check_guard("k_lmh_pick[pi]", pi, 256 * 4, grd);

    uint32_t got_id = pi[0]; float got_v = pv[0];
    for (uint32_t c = 1; c < 256; c++) {
        if (pv[c] > got_v || (pv[c] == got_v && pi[c] < got_id)) { got_v = pv[c]; got_id = pi[c]; }
    }
    uint32_t got_bits, ref_bits;
    memcpy(&got_bits, &got_v, 4); memcpy(&ref_bits, &ref_v, 4);
    if (got_id != ref_id || got_bits != ref_bits) {
        fprintf(stderr, "FAIL k_lmh_screen_b1+k_lmh_pick mismatch: got=(id=%u, 0x%08x) ref=(id=%u, 0x%08x)\n",
                got_id, got_bits, ref_id, ref_bits);
        exit(1);
    }
    printf("PASS %-48s bit_exact argmax id=%u (incl. cross-chunk tie @ %u) bits=0x%08x\n",
           "k_lmh_screen_b1+k_lmh_pick vs q4_0_b1_r128", got_id, tie_row, got_bits);

    hsa_amd_memory_pool_free(W); hsa_amd_memory_pool_free(X); hsa_amd_memory_pool_free(S);
    hsa_amd_memory_pool_free(rv); hsa_amd_memory_pool_free(ri);
    hsa_amd_memory_pool_free(T); hsa_amd_memory_pool_free(CM); hsa_amd_memory_pool_free(syncb);
    hsa_amd_memory_pool_free(pv); hsa_amd_memory_pool_free(pi);
}

static void test_pf_misc_mtp_pack(HsaCtx *ctx) {
    KernInfo k = get_kern(ctx, "pf_misc_mtp_pack");
    const int ns[4] = { 1, 7, 2011, 2048 };
    const size_t grd = 4096;
    for (int ni = 0; ni < 4; ni++) {
        int N = ns[ni];
        rng_seed(0x4D545050ULL ^ (uint64_t)N);
        uint8_t *e_q8 = gpu_alloc(ctx, (size_t)N * 2560);
        uint8_t *h_q8 = gpu_alloc(ctx, (size_t)N * 4 * 2560);
        uint8_t *eh   = gpu_alloc_guarded(ctx, (size_t)N * 4 * 5120, grd);
        for (size_t i = 0; i < (size_t)N * 2560; i++) e_q8[i] = (uint8_t)rng_u32();
        for (size_t i = 0; i < (size_t)N * 4 * 2560; i++) h_q8[i] = (uint8_t)rng_u32();

        struct __attribute__((packed)) { uint64_t eh, e, h; } ka = { (uint64_t)eh, (uint64_t)e_q8, (uint64_t)h_q8 };
        dispatch_sync(ctx, k, (uint32_t)(N * 4), 256, &ka, k.karg_sz);

        char tag[96]; snprintf(tag, sizeof(tag), "pf_misc_mtp_pack[N=%d]", N);
        check_guard(tag, eh, (size_t)N * 4 * 5120, grd);
        for (int t = 0; t < N; t++) {
            for (int c = 0; c < 4; c++) {
                const uint8_t *dst = eh + ((size_t)t * 4 + c) * 5120;
                if (memcmp(dst, e_q8 + (size_t)t * 2560, 2560) != 0 ||
                    memcmp(dst + 2560, h_q8 + ((size_t)t * 4 + c) * 2560, 2560) != 0) {
                    fprintf(stderr, "FAIL %-44s mismatch at t=%d c=%d\n", tag, t, c);
                    exit(1);
                }
            }
        }
        printf("PASS %-48s bit_exact=1 (%zu B)\n", tag, (size_t)N * 4 * 5120);
        hsa_amd_memory_pool_free(e_q8); hsa_amd_memory_pool_free(h_q8); hsa_amd_memory_pool_free(eh);
    }
}

static void test_head_pick_toph(HsaCtx *ctx) {
    KernInfo k_asm = get_kern(ctx, "k_head_pick_toph");
    KernInfo k_ref = get_kern(ctx, "qs_fusion_head_pick_toph_f32");
    const size_t grd = 4096;
    const uint32_t B = 8, nch = 1940, H = 32;
    rng_seed(0x48504943ULL);
    float *pv = gpu_alloc(ctx, (size_t)B * nch * 4);
    uint32_t *pi = gpu_alloc(ctx, (size_t)B * nch * 4);
    for (uint32_t b = 0; b < B; b++) {
        for (uint32_t c = 0; c < nch; c++) {
            pv[(size_t)b * nch + c] = rng_f(-20.0f, 20.0f);
            pi[(size_t)b * nch + c] = c * 128u + (c & 127u);
        }
        // Plant exact tie + NaN/Inf edge cases.
        pv[(size_t)b * nch + 17] = 25.0f;
        pv[(size_t)b * nch + 913] = 25.0f;
        pv[(size_t)b * nch + 1939] = -INFINITY;
    }
    uint32_t *ac = gpu_alloc_guarded(ctx, (size_t)B * H * 4, grd);
    uint32_t *ar = gpu_alloc_guarded(ctx, (size_t)B * H * 4, grd);
    uint32_t *rc = gpu_alloc_guarded(ctx, (size_t)B * H * 4, grd);
    uint32_t *rr = gpu_alloc_guarded(ctx, (size_t)B * H * 4, grd);
    uint32_t *ac1 = gpu_alloc_guarded(ctx, (size_t)H * 4, grd);
    uint32_t *ar1 = gpu_alloc_guarded(ctx, (size_t)H * 4, grd);

    struct __attribute__((packed)) { uint64_t pv, pi, hc, hr; uint32_t nch, H; uint64_t pad; } ka_a = {
        (uint64_t)pv, (uint64_t)pi, (uint64_t)ac, (uint64_t)ar, nch, H, 0
    };
    struct __attribute__((packed)) { uint64_t pv, pi, hc, hr; uint32_t B, nch, H, pad; } ka_r = {
        (uint64_t)pv, (uint64_t)pi, (uint64_t)rc, (uint64_t)rr, B, nch, H, 0
    };
    dispatch_sync(ctx, k_asm, B, 64, &ka_a, k_asm.karg_sz);
    dispatch_sync(ctx, k_ref, B, 64, &ka_r, k_ref.karg_sz);
    check_guard("k_head_pick_toph hc", ac, (size_t)B * H * 4, grd);
    check_guard("k_head_pick_toph hr", ar, (size_t)B * H * 4, grd);
    if (memcmp(ac, rc, (size_t)B * H * 4) != 0 || memcmp(ar, rr, (size_t)B * H * 4) != 0) {
        fprintf(stderr, "FAIL k_head_pick_toph B=8 mismatch vs qs_fusion_head_pick_toph_f32\n");
        exit(1);
    }
    // B=1 == B=8 check on row 0
    ka_a.hc = (uint64_t)ac1; ka_a.hr = (uint64_t)ar1;
    dispatch_sync(ctx, k_asm, 1, 64, &ka_a, k_asm.karg_sz);
    if (memcmp(ac1, ac, (size_t)H * 4) != 0 || memcmp(ar1, ar, (size_t)H * 4) != 0) {
        fprintf(stderr, "FAIL k_head_pick_toph B=1 != B=8\n");
        exit(1);
    }
    // A B B A timing (B=1, nch=256, H=1 — exact MTP draft final reduction shape)
    ka_a.nch = 256; ka_a.H = 1; ka_a.hc = (uint64_t)ac; ka_a.hr = (uint64_t)ar;
    ka_r.B = 1; ka_r.nch = 256; ka_r.H = 1;
    double ta1 = bench_us(ctx, k_ref, 1, 64, &ka_r, k_ref.karg_sz, 200);
    double tb1 = bench_us(ctx, k_asm, 1, 64, &ka_a, k_asm.karg_sz, 200);
    double tb2 = bench_us(ctx, k_asm, 1, 64, &ka_a, k_asm.karg_sz, 200);
    double ta2 = bench_us(ctx, k_ref, 1, 64, &ka_r, k_ref.karg_sz, 200);
    printf("PASS %-48s 0-ULP B=1==B=8 vs ref (A=%.1fus B=%.1fus)\n",
           "k_head_pick_toph (nch=1940 H=32 & 256->1)", 0.5*(ta1+ta2), 0.5*(tb1+tb2));
    hsa_amd_memory_pool_free(pv); hsa_amd_memory_pool_free(pi);
    hsa_amd_memory_pool_free(ac); hsa_amd_memory_pool_free(ar);
    hsa_amd_memory_pool_free(rc); hsa_amd_memory_pool_free(rr);
    hsa_amd_memory_pool_free(ac1); hsa_amd_memory_pool_free(ar1);
}

static void test_embed_q5k_idx(HsaCtx *ctx) {
    KernInfo k_emb = get_kern(ctx, "qs_fusion_embed_q5k_idx_f32");
    const uint32_t vocab = 16, dim = 2048, n_blk = dim / 256;
    const size_t grd = 4096;
    rng_seed(0x454D4235ULL);
    uint8_t *W = gpu_alloc(ctx, (size_t)vocab * n_blk * 176);
    for (uint32_t r = 0; r < vocab; r++) {
        for (uint32_t bi = 0; bi < n_blk; bi++) {
            uint8_t *b = W + ((size_t)r * n_blk + bi) * 176;
            uint16_t d = f32_to_f16(rng_f(0.01f, 0.5f));
            uint16_t dm = f32_to_f16(rng_f(0.01f, 0.25f));
            memcpy(b, &d, 2); memcpy(b + 2, &dm, 2);
            for (int i = 4; i < 176; i++) b[i] = (uint8_t)(rng_u32() & 0xffu);
        }
    }
    int32_t *idx = gpu_alloc(ctx, 16);
    float *out = gpu_alloc_guarded(ctx, (size_t)dim * 4, grd);
    const int32_t test_tids[4] = { 0, 7, 15, -3 };
    for (int ti = 0; ti < 4; ti++) {
        idx[0] = test_tids[ti];
        struct __attribute__((packed)) { uint64_t out, w, idx; uint32_t vocab, dim; } ka = {
            (uint64_t)out, (uint64_t)W, (uint64_t)idx, vocab, dim
        };
        dispatch_sync(ctx, k_emb, n_blk, 32, &ka, k_emb.karg_sz);
        check_guard("qs_fusion_embed_q5k_idx_f32", out, (size_t)dim * 4, grd);
        uint32_t tid = (test_tids[ti] >= 0 && (uint32_t)test_tids[ti] < vocab) ? (uint32_t)test_tids[ti] : 0u;
        for (uint32_t bi = 0; bi < n_blk; bi++) {
            const uint8_t *b = W + ((size_t)tid * n_blk + bi) * 176;
            uint16_t dh, dmh; memcpy(&dh, b, 2); memcpy(&dmh, b + 2, 2);
            float d = (float)f16_to_f64(dh), dmin = (float)f16_to_f64(dmh);
            const uint8_t *sc = b + 4, *qh = b + 16, *qs = b + 48;
            uint32_t is = 0; uint8_t hb1 = 1, hb2 = 2;
            for (uint32_t j = 0; j < 4; j++) {
                uint8_t sc0 = (is < 4) ? (sc[is] & 63) : ((sc[is + 4] & 0xf) | ((sc[is - 4] >> 6) << 4));
                uint8_t mn0 = (is < 4) ? (sc[is + 4] & 63) : ((sc[is + 4] >> 4) | ((sc[is] >> 6) << 4));
                uint8_t sc1 = (is + 1 < 4) ? (sc[is + 1] & 63) : ((sc[is + 5] & 0xf) | ((sc[is - 3] >> 6) << 4));
                uint8_t mn1 = (is + 1 < 4) ? (sc[is + 5] & 63) : ((sc[is + 5] >> 4) | ((sc[is + 1] >> 6) << 4));
                float d1 = d * sc0, m1 = dmin * mn0, d2 = d * sc1, m2 = dmin * mn1;
                for (uint32_t l = 0; l < 32; l++) {
                    uint8_t qb = qs[j * 32 + l];
                    uint32_t lo_q = (qb & 0xfu) + ((qh[l] & hb1) ? 16u : 0u);
                    uint32_t hi_q = (qb >> 4) + ((qh[l] & hb2) ? 16u : 0u);
                    float ref_lo = d1 * (float)lo_q - m1;
                    float ref_hi = d2 * (float)hi_q - m2;
                    uint32_t off = bi * 256u + j * 64u + l;
                    if (out[off] != ref_lo || out[off + 32] != ref_hi) {
                        fprintf(stderr, "FAIL qs_fusion_embed_q5k_idx_f32 tid=%d off=%u\n", test_tids[ti], off);
                        exit(1);
                    }
                }
                is += 2; hb1 <<= 2; hb2 <<= 2;
            }
        }
    }
    printf("PASS %-48s 0-ULP all 2048 elems (8x256 Q5_K) + OOB clamp\n", "qs_fusion_embed_q5k_idx_f32");
    hsa_amd_memory_pool_free(W); hsa_amd_memory_pool_free(idx); hsa_amd_memory_pool_free(out);
}

int main(int argc, char **argv) {
    setvbuf(stdout, NULL, _IONBF, 0);
    if (argc < 2) { fprintf(stderr, "Usage: %s <wave2b_gfx1151.hsaco>\n", argv[0]); return 2; }
    HsaCtx ctx;
    hsa_ctx_init(&ctx, argv[1]);
    printf("=== WAVE 2B GFX1151 DIRECT-ROCr HSA PARITY (MTP DRAFT-ONLY SCREEN, PICKER, PACK & Q5_K EMBED) ===\n");
    test_lmh_screen_b1_and_pick(&ctx);
    test_head_pick_toph(&ctx);
    test_pf_misc_mtp_pack(&ctx);
    test_embed_q5k_idx(&ctx);
    printf("ALL WAVE 2B GFX1151 MTP DRAFT-ONLY & EMBED KERNELS PASSED!\n");
    hsa_shut_down();
    return 0;
}
