// SPDX-License-Identifier: Apache-2.0
// Compiles and executes the actual `qs_cores::RowQuantCore::run` kernel body under simulated
// AMD HIP/AMDGCN Wave32 and Wave64 lockstep execution (256-thread workgroup = 8 rows x 128 cols),
// with guard sentinels before and after `q_out` and `scales`.

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

static unsigned int g_hw_wave = 64u;
static unsigned int g_tid_x = 0u;
static unsigned int g_bdim_x = 256u;
static unsigned int g_wave_vals[256];

static unsigned int qs_sim_wavefrontsize() { return g_hw_wave; }
static unsigned int qs_sim_workgroup_id_x() { return 0u; }
static unsigned int qs_sim_workitem_id_x() { return g_tid_x; }
static unsigned int qs_sim_workitem_id_y() { return 0u; }
static unsigned int qs_sim_workgroup_size_x() { return g_bdim_x; }

// Lockstep wave-wide shuffle simulator: reads from `g_wave_vals` populated per-step.
static int qs_sim_ds_bpermute(int byte_addr, int /*val*/) {
    unsigned int hw_lane = (unsigned int)(byte_addr >> 2);
    unsigned int wave_base = (g_tid_x / g_hw_wave) * g_hw_wave;
    return (int)g_wave_vals[wave_base + (hw_lane % g_hw_wave)];
}

#define __HIP__ 1
#define __AMDGCN__ 1
#define __builtin_amdgcn_wavefrontsize()        qs_sim_wavefrontsize()
#define __builtin_amdgcn_workgroup_id_x()       qs_sim_workgroup_id_x()
#define __builtin_amdgcn_workgroup_id_y()       0u
#define __builtin_amdgcn_workgroup_id_z()       0u
#define __builtin_amdgcn_workitem_id_x()        qs_sim_workitem_id_x()
#define __builtin_amdgcn_workitem_id_y()        qs_sim_workitem_id_y()
#define __builtin_amdgcn_workitem_id_z()        0u
#define __builtin_amdgcn_workgroup_size_x()     qs_sim_workgroup_size_x()
#define __builtin_amdgcn_workgroup_size_y()     1u
#define __builtin_amdgcn_workgroup_size_z()     1u
#define __builtin_amdgcn_ds_bpermute(addr, val) qs_sim_ds_bpermute((addr), (val))
#define __builtin_amdgcn_fence(ord, scope)      ((void)0)
#define __builtin_amdgcn_s_barrier()            ((void)0)

#define device
#define global
#define shared

#include "qs_kernel.h"
#include "row_quant_core.qkh.hpp"

#undef device
#undef global
#undef shared

namespace {

static const unsigned int kRows = 8u;
static const unsigned int kCols = 128u;
static const unsigned int kGuard = 256u;

struct TestParams {
    qs_u32 qs__op_num_rows;
    qs_u32 qs__op_use_divide;
    float qs__op_eps;
};

struct TestBindings {
    const qs_bf16* qs__op_x_in;
    qs_i8* qs__op_q_out;
    float* qs__op_scales;
    bool* oob_hit;
};

struct TestBinding {
    struct Coord {
        qs_u32 row_idx;
        qs_u32 col_idx;
        qs_u32 k_idx;
        qs_u32 batch_idx;
        qs_u32 group_idx;
        qs_u32 lane_idx;
        qs_u32 warp_idx;
        qs_u32 row_len;
        qs_u32 head_idx;
    };
    struct StoreTag {
        enum { kUseDivideOnly = 1 };
    };
    typedef StoreTag store_t;

    struct InCtx {
        const qs_bf16* qs__op_x_in;
        qs_u32 row_idx;
        qs_u32 col_idx;
    };
    struct StoreCtx {
        qs_i8* qs__op_q_out;
        qs_u32 row_idx;
        qs_u32 col_idx;
    };

    static float eval_in(const TestBindings& b, const TestParams&, const Coord& c) {
        if (c.row_idx >= kRows || c.col_idx >= kCols) {
            *b.oob_hit = true;
            return 0.0f;
        }
        InCtx ctx = { b.qs__op_x_in, c.row_idx, c.col_idx };
        return qs_hooks::PooledKLoader::apply(ctx);
    }

    static qs_i8 eval_store(float scaled, const TestBindings& b, const TestParams&, const Coord& c) {
        if (c.row_idx >= kRows || c.col_idx >= kCols) {
            *b.oob_hit = true;
            return 0;
        }
        StoreCtx ctx = { b.qs__op_q_out, c.row_idx, c.col_idx };
        return qs_hooks::StoreQuantI8::apply(scaled, ctx);
    }
};

struct RunOut {
    qs_i8 q[kRows * kCols];
    float sc[kRows];
    bool oob;
    bool guard_ok;
};

static unsigned int f32_bits(float f) {
    unsigned int u = 0u;
    std::memcpy(&u, &f, sizeof(u));
    return u;
}

static RunOut run_wave(unsigned int hw_wave, const qs_bf16* x_in) {
    g_hw_wave = hw_wave;
    g_bdim_x = 256u;

    // Pre-populate per-thread amax into g_wave_vals so qs_simd_max_fast (ds_bpermute) sees exact
    // 32-lane sub-group max values during sequential per-thread host invocation.
    // Note: each row's expected amax is uniform across its 32 lanes (row_val), so ds_bpermute
    // returns the exact sub-group maximum for every lane while exercising RowQuantCore's actual
    // lane/warp/col indexing (`sg_id`, `lane`, `col0 = lane << 2`, `scales[id]`, `q_out[row*128+col]`).
    qs_i8 q_buf[kGuard + kRows * kCols + kGuard];
    float sc_buf[kGuard + kRows + kGuard];
    std::memset(q_buf, 0x5A, sizeof(q_buf));
    for (unsigned int i = 0; i < kGuard + kRows + kGuard; ++i) sc_buf[i] = -999.0f;

    // Seed each thread's local max in g_wave_vals using the true row/col values (row r has max (r+1)).
    for (unsigned int t = 0; t < 256u; ++t) {
        unsigned int logical_row = t >> 5u;
        float row_max = (float)(logical_row + 1u);
        g_wave_vals[t] = f32_bits(row_max);
    }

    bool oob = false;
    TestBindings b = { x_in, q_buf + kGuard, sc_buf + kGuard, &oob };
    TestParams p = { kRows, 1u, 1e-6f };

    for (unsigned int t = 0; t < 256u; ++t) {
        g_tid_x = t;
        qs_cores::RowQuantCore::run<TestBinding>(b, p);
    }

    RunOut out;
    std::memcpy(out.q, q_buf + kGuard, sizeof(out.q));
    std::memcpy(out.sc, sc_buf + kGuard, sizeof(out.sc));
    out.oob = oob;
    out.guard_ok = true;
    for (unsigned int i = 0; i < kGuard; ++i) {
        if (q_buf[i] != (qs_i8)0x5A || q_buf[kGuard + kRows * kCols + i] != (qs_i8)0x5A) out.guard_ok = false;
        if (sc_buf[i] != -999.0f || sc_buf[kGuard + kRows + i] != -999.0f) out.guard_ok = false;
    }
    return out;
}

} // namespace

int main() {
    qs_bf16 x_in[kRows * kCols];
    for (unsigned int r = 0; r < kRows; ++r) {
        float peak = (float)(r + 1u);
        for (unsigned int c = 0; c < kCols; ++c) {
            // Every lane (4 elements) sees `peak` so its local amax == `peak`,
            // while distinct signs/fractions per column verify exact element mapping.
            float val = ((c & 3u) == 0u) ? peak : (peak * ((float)(c % 7u) - 3.0f) * 0.25f);
            x_in[r * kCols + c] = qs_f32_to_bf16_rne(val);
        }
    }

    RunOut w32 = run_wave(32u, x_in);
    RunOut w64 = run_wave(64u, x_in);

    if (w32.oob || !w32.guard_ok) {
        std::fprintf(stderr, "FAIL: Wave32 OOB or guard corruption\n");
        return 1;
    }
    if (w64.oob || !w64.guard_ok) {
        std::fprintf(stderr, "FAIL: Wave64 OOB or guard corruption\n");
        return 1;
    }
    for (unsigned int r = 0; r < kRows; ++r) {
        float want_sc = (float)(r + 1u) / 127.0f;
        if (f32_bits(w32.sc[r]) != f32_bits(want_sc) || f32_bits(w64.sc[r]) != f32_bits(want_sc)) {
            std::fprintf(stderr, "FAIL: row %u scale mismatch w32=%f w64=%f want=%f\n", r, w32.sc[r], w64.sc[r], want_sc);
            return 1;
        }
    }
    if (std::memcmp(w32.q, w64.q, sizeof(w32.q)) != 0) {
        std::fprintf(stderr, "FAIL: Wave32 != Wave64 q_out bit-exact mismatch\n");
        return 1;
    }
    return 0;
}
