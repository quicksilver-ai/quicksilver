// SPDX-License-Identifier: Apache-2.0
// Compiles and executes the actual `qs_cores::RowQuantCore::run` kernel body under simulated
// AMD HIP/AMDGCN Wave32 and Wave64 lockstep execution (256-thread workgroup = 8 sub-groups x 32 lanes),
// feeding each lane's own computed values into `ds_bpermute` across every butterfly step with
// guard sentinels before and after `q_out` and `scales`, for both full and non-multiple `num_rows`.

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#include "wave64_sim.hpp"
#include "qs_kernel.h"
#include "row_quant_core.qkh.hpp"

#undef device
#undef global
#undef shared

namespace {

static const unsigned int kMaxRows = 8u;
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
    qs_u32 num_rows;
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
        if (c.row_idx >= b.num_rows || c.col_idx >= kCols) {
            *b.oob_hit = true;
            return 0.0f;
        }
        InCtx ctx = { b.qs__op_x_in, c.row_idx, c.col_idx };
        return qs_hooks::PooledKLoader::apply(ctx);
    }

    static qs_i8 eval_store(float scaled, const TestBindings& b, const TestParams&, const Coord& c) {
        if (c.row_idx >= b.num_rows || c.col_idx >= kCols) {
            *b.oob_hit = true;
            return 0;
        }
        StoreCtx ctx = { b.qs__op_q_out, c.row_idx, c.col_idx };
        return qs_hooks::StoreQuantI8::apply(scaled, ctx);
    }
};

struct RunOut {
    qs_i8 q[kMaxRows * kCols];
    float sc[kMaxRows];
    bool oob;
    bool guard_ok;
    bool tail_untouched;
};

static unsigned int f32_bits(float f) {
    unsigned int u = 0u;
    std::memcpy(&u, &f, sizeof(u));
    return u;
}

static RunOut run_wave(unsigned int hw_wave, unsigned int num_rows, const qs_bf16* x_in) {
    g_hw_wave = hw_wave;
    g_bdim_x = 256u;
    g_sim_replay_enabled = true;
    g_sim_max_calls = 0u;
    std::memset(g_sim_step_vals, 0, sizeof(g_sim_step_vals));
    std::memset(g_sim_next_vals, 0, sizeof(g_sim_next_vals));

    qs_i8 q_buf[kGuard + kMaxRows * kCols + kGuard];
    float sc_buf[kGuard + kMaxRows + kGuard];

    bool oob = false;
    TestBindings b = { x_in, q_buf + kGuard, sc_buf + kGuard, num_rows, &oob };
    TestParams p = { num_rows, 1u, 1e-6f };

    // Execute in genuine lockstep SIMT passes: pass `step` replays shuffle stages `0..step-1`
    // and records each lane's actual operand into stage `step`, until all shuffle stages are replayed.
    for (unsigned int step = 0u; step <= 6u; ++step) {
        g_sim_step_idx = step;
        std::memset(q_buf, 0x5A, sizeof(q_buf));
        for (unsigned int i = 0; i < kGuard + kMaxRows + kGuard; ++i) sc_buf[i] = -999.0f;
        oob = false;
        std::memset(g_sim_next_vals, 0, sizeof(g_sim_next_vals));

        for (unsigned int t = 0; t < 256u; ++t) {
            g_tid_x = t;
            g_sim_call_count = 0u;
            qs_cores::RowQuantCore::run<TestBinding>(b, p);
        }

        if (step < g_sim_max_calls && step < 8u) {
            std::memcpy(g_sim_step_vals[step], g_sim_next_vals, sizeof(g_sim_next_vals));
        } else {
            break;
        }
    }
    g_sim_replay_enabled = false;

    RunOut out;
    std::memcpy(out.q, q_buf + kGuard, sizeof(out.q));
    std::memcpy(out.sc, sc_buf + kGuard, sizeof(out.sc));
    out.oob = oob;
    out.guard_ok = true;
    for (unsigned int i = 0; i < kGuard; ++i) {
        if (q_buf[i] != (qs_i8)0x5A || q_buf[kGuard + kMaxRows * kCols + i] != (qs_i8)0x5A) out.guard_ok = false;
        if (sc_buf[i] != -999.0f || sc_buf[kGuard + kMaxRows + i] != -999.0f) out.guard_ok = false;
    }
    out.tail_untouched = true;
    for (unsigned int r = num_rows; r < kMaxRows; ++r) {
        if (sc_buf[kGuard + r] != -999.0f) out.tail_untouched = false;
        for (unsigned int c = 0; c < kCols; ++c) {
            if (q_buf[kGuard + r * kCols + c] != (qs_i8)0x5A) out.tail_untouched = false;
        }
    }
    return out;
}

static bool check_case(unsigned int num_rows) {
    qs_bf16 x_in[kMaxRows * kCols];
    float row_peaks[kMaxRows];
    for (unsigned int r = 0; r < kMaxRows; ++r) {
        // Place a single unique spike in ONE lane per row so a genuine 32-lane butterfly reduction
        // is required, and adjacent rows (even/odd halves of a 64-lane wavefront) have distinct peaks
        // so any cross-32-lane bleed immediately corrupts the smaller half's scale.
        float peak = 4.0f * (float)(r + 1u);
        row_peaks[r] = peak;
        unsigned int spike_lane = (r * 7u + 3u) & 31u;
        unsigned int spike_col = spike_lane * 4u + (r & 3u);
        for (unsigned int c = 0; c < kCols; ++c) {
            float val = (c == spike_col)
                ? (((r & 1u) == 0u) ? peak : -peak)
                : (((float)(c % 7u) - 3.0f) * 0.25f);
            x_in[r * kCols + c] = qs_f32_to_bf16_rne(val);
        }
    }

    RunOut w32 = run_wave(32u, num_rows, x_in);
    RunOut w64 = run_wave(64u, num_rows, x_in);

    if (w32.oob || !w32.guard_ok || !w32.tail_untouched) {
        std::fprintf(stderr, "FAIL(num_rows=%u): Wave32 OOB/guard/tail failure\n", num_rows);
        return false;
    }
    if (w64.oob || !w64.guard_ok || !w64.tail_untouched) {
        std::fprintf(stderr, "FAIL(num_rows=%u): Wave64 OOB/guard/tail failure\n", num_rows);
        return false;
    }
    for (unsigned int r = 0; r < num_rows; ++r) {
        float want_sc = row_peaks[r] / 127.0f;
        if (f32_bits(w32.sc[r]) != f32_bits(want_sc) || f32_bits(w64.sc[r]) != f32_bits(want_sc)) {
            std::fprintf(stderr, "FAIL(num_rows=%u): row %u scale mismatch w32=%f w64=%f want=%f\n",
                         num_rows, r, w32.sc[r], w64.sc[r], want_sc);
            return false;
        }
    }
    if (std::memcmp(w32.q, w64.q, num_rows * kCols) != 0) {
        std::fprintf(stderr, "FAIL(num_rows=%u): Wave32 != Wave64 q_out mismatch\n", num_rows);
        return false;
    }
    return true;
}

} // namespace

int main() {
    if (!check_case(8u)) return 1;
    if (!check_case(5u)) return 1;
    return 0;
}
