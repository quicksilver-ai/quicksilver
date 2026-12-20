// SPDX-License-Identifier: Apache-2.0
// Compiles and executes the real `qs_kernel.h` HIP/AMDGCN branch for Wave32 & Wave64.

#include <cstdio>
#include <cstdlib>
#include <cstring>

#include "wave64_sim.hpp"
#include "qs_kernel.h"

#undef device
#undef global
#undef shared

static unsigned int f32_bits(float f) {
    unsigned int u = 0;
    std::memcpy(&u, &f, sizeof(u));
    return u;
}

// Run one butterfly step across all 64 threads synchronously (matching SIMT lockstep).
static void run_butterfly_sum(float cur[64], unsigned int start_mask) {
    for (unsigned int mask = start_mask; mask > 0u; mask >>= 1u) {
        for (unsigned int t = 0; t < 64u; ++t) g_wave_vals[t] = f32_bits(cur[t]);
        float next[64];
        for (unsigned int t = 0; t < 64u; ++t) {
            g_tid_x = t;
            next[t] = cur[t] + QS_SHFL_XOR_F32(cur[t], mask);
        }
        std::memcpy(cur, next, sizeof(next));
    }
}

static void run_butterfly_max(float cur[64], unsigned int start_mask) {
    for (unsigned int mask = start_mask; mask > 0u; mask >>= 1u) {
        for (unsigned int t = 0; t < 64u; ++t) g_wave_vals[t] = f32_bits(cur[t]);
        float next[64];
        for (unsigned int t = 0; t < 64u; ++t) {
            g_tid_x = t;
            next[t] = qs_fmax(cur[t], QS_SHFL_XOR_F32(cur[t], mask));
        }
        std::memcpy(cur, next, sizeof(next));
    }
}

struct SimResult {
    float total_sum;
    float total_max;
    float bcast_lane15;
    float bcast_lane47;
    unsigned int logical_warp_size;
};

static SimResult execute_workgroup(unsigned int hw_wave) {
    g_hw_wave = hw_wave;
    g_bdim_x = 64u;
    g_tid_x = 0u;

    float vals[64];
    float sums[64];
    float maxs[64];
    for (unsigned int t = 0; t < 64u; ++t) {
        vals[t] = (float)(t + 1u) * 0.125f;
        sums[t] = vals[t];
        maxs[t] = vals[t];
    }

    // Exercise actual `QS_WARP_SIZE` macro from `qs_kernel.h`.
    unsigned int wsize = QS_WARP_SIZE;
    run_butterfly_sum(sums, wsize >> 1u);
    run_butterfly_max(maxs, wsize >> 1u);

    // Idiomatic pattern using ACTUAL `QS_LANE_ID()` and `QS_WARP_ID()` macros from `qs_kernel.h`.
    float smem_sum[32];
    float smem_max[32];
    for (unsigned int i = 0; i < 32u; ++i) {
        smem_sum[i] = 0.0f;
        smem_max[i] = 0.0f;
    }
    for (unsigned int t = 0; t < 64u; ++t) {
        g_tid_x = t;
        if (QS_LANE_ID() == 0u) {
            smem_sum[QS_WARP_ID()] = sums[t];
            smem_max[QS_WARP_ID()] = maxs[t];
        }
    }

    // Second stage on logical warp 0 (`QS_WARP_ID() == 0u`).
    float stage2_sum[64];
    float stage2_max[64];
    unsigned int nwarps = (64u + wsize - 1u) / wsize;
    for (unsigned int t = 0; t < 64u; ++t) {
        g_tid_x = t;
        unsigned int lane = QS_LANE_ID();
        stage2_sum[t] = (QS_WARP_ID() == 0u && lane < nwarps) ? smem_sum[lane] : 0.0f;
        stage2_max[t] = (QS_WARP_ID() == 0u && lane < nwarps) ? smem_max[lane] : 0.0f;
    }
    run_butterfly_sum(stage2_sum, wsize >> 1u);
    run_butterfly_max(stage2_max, wsize >> 1u);

    // Exercise actual `QS_SIMD_BROADCAST0(v)` macro from `qs_kernel.h`.
    for (unsigned int t = 0; t < 64u; ++t) g_wave_vals[t] = f32_bits(vals[t]);
    g_tid_x = 15u;
    float b15 = QS_SIMD_BROADCAST0(vals[15]);
    g_tid_x = 47u;
    float b47 = QS_SIMD_BROADCAST0(vals[47]);

    SimResult r;
    r.total_sum = stage2_sum[0];
    r.total_max = stage2_max[0];
    r.bcast_lane15 = b15;
    r.bcast_lane47 = b47;
    r.logical_warp_size = wsize;
    return r;
}

int main() {
    SimResult w32 = execute_workgroup(32u);
    SimResult w64 = execute_workgroup(64u);

    // Sum of (1..64) * 0.125 = 2080 * 0.125 = 260.0 (dropping lanes 32..63 gives 66.0!).
    if (f32_bits(w32.total_sum) != f32_bits(260.0f) || f32_bits(w64.total_sum) != f32_bits(260.0f)) {
        std::fprintf(stderr, "FAIL: sum mismatch w32=%f w64=%f (expected 260.0)\n", w32.total_sum, w64.total_sum);
        return 1;
    }
    if (f32_bits(w32.total_max) != f32_bits(8.0f) || f32_bits(w64.total_max) != f32_bits(8.0f)) {
        std::fprintf(stderr, "FAIL: max mismatch w32=%f w64=%f (expected 8.0)\n", w32.total_max, w64.total_max);
        return 1;
    }
#if !defined(QS_FAST_MATH)
    if (w64.logical_warp_size != 32u) {
        std::fprintf(stderr, "FAIL: precise mode QS_WARP_SIZE on wave64 must be 32, got %u\n", w64.logical_warp_size);
        return 1;
    }
    if (f32_bits(w32.total_sum) != f32_bits(w64.total_sum) || f32_bits(w32.total_max) != f32_bits(w64.total_max)) {
        std::fprintf(stderr, "FAIL: precise mode Wave32 != Wave64 bit-exact\n");
        return 1;
    }
    if (f32_bits(w64.bcast_lane15) != f32_bits(0.125f) || f32_bits(w64.bcast_lane47) != f32_bits(33.0f * 0.125f)) {
        std::fprintf(stderr, "FAIL: precise QS_SIMD_BROADCAST0 on wave64 wrong: b15=%f b47=%f\n", w64.bcast_lane15, w64.bcast_lane47);
        return 1;
    }
#else
    if (w64.logical_warp_size != 64u) {
        std::fprintf(stderr, "FAIL: fast mode QS_WARP_SIZE on wave64 must be 64, got %u\n", w64.logical_warp_size);
        return 1;
    }
    if (f32_bits(w64.bcast_lane15) != f32_bits(0.125f) || f32_bits(w64.bcast_lane47) != f32_bits(0.125f)) {
        std::fprintf(stderr, "FAIL: fast QS_SIMD_BROADCAST0 on wave64 wrong: b15=%f b47=%f\n", w64.bcast_lane15, w64.bcast_lane47);
        return 1;
    }
#endif
    return 0;
}
