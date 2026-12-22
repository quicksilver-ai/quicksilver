// SPDX-License-Identifier: Apache-2.0
// Portable C++14 quickformats activation quantize kernels.
// Compiles from one source to Metal MSL, CUDA PTX (sm_86/sm_121), NVRTC, and AMDGPU COv6
// (gfx1151/gfx1201/gfx942) with zero external libcalls and zero unused Metal attributes.
//
// Format covered:
//   - Q8_1 F32 (`QuantFormat.q8_1_f32`): 40-byte block `{ f32 d, f32 s = d * sum(qs), i8 qs[32] }`
//     (8-byte aligned; distinct from GGUF / llama.cpp's 36-byte f16 Q8_1 `{ f16 d, f16 s, i8 qs[32] }`).
//   - 1 threadgroup of 32 threads per 32-element block; wave-size-independent tree reductions in
//     shared memory (identical on Wave32 and Wave64 targets).
#include "qs_kernel.h"

#if defined(__METAL_VERSION__)
#define QS_FMT_Q_TG1_TID1_ATTRS \
    , uint qs_fmt_q_tgid1 [[threadgroup_position_in_grid]] \
    , uint qs_fmt_q_tid1 [[thread_position_in_threadgroup]]
#define QS_FMT_Q_TG1_IDX()  (qs_fmt_q_tgid1)
#define QS_FMT_Q_TID1_IDX() (qs_fmt_q_tid1)
#else
#define QS_FMT_Q_TG1_TID1_ATTRS
#define QS_FMT_Q_TG1_IDX()  (QS_BLOCK_IDX_X())
#define QS_FMT_Q_TID1_IDX() (QS_THREAD_IDX_X())
#endif

// Minimal ABI parameter block for `qs_fmt_quant_q8_1_f32` (zero dead fields).
struct QsQ8_1F32QuantParams {
    qs_u32 num_elems;
};
QS_STATIC_ASSERT(sizeof(QsQ8_1F32QuantParams) == 4, "QsQ8_1F32QuantParams size");
QS_STATIC_ASSERT(QS_OFFSETOF(QsQ8_1F32QuantParams, num_elems) == 0, "QsQ8_1F32QuantParams.num_elems offset");

// Quantize contiguous f32 activations into 40-byte Q8_1 F32 blocks `{ f32 d, f32 s, i8 qs[32] }`.
// Preconditions:
//   - `num_elems % 32 == 0`
//   - `out` buffer binding is at least 4-byte aligned (each 40-byte block is 8-byte aligned)
//   - launched with `tg_x = 32`, `grid_x = num_elems / 32` (threadgroups)
QS_KERNEL qs_fmt_quant_q8_1_f32(
    QS_BUF_IN(float, src, 0),
    QS_BUF_OUT(qs_u8, out, 1),
    QS_PARAM(QsQ8_1F32QuantParams, p, 2)
    QS_FMT_Q_TG1_TID1_ATTRS
) {
    const qs_u32 blk = QS_FMT_Q_TG1_IDX();
    const qs_u32 t = QS_FMT_Q_TID1_IDX();
    const qs_u64 base = (qs_u64)blk << 5u;
    if (base + 32u > (qs_u64)p.num_elems) return;

    QS_SHARED(float, smax, 32);
    QS_SHARED(float, ssum, 32);

    const float raw_x = src[base + t];
    const float xf = qs_isfinite(raw_x) ? raw_x : 0.0f;
    smax[t] = qs_fabs(xf);
    QS_BARRIER_TG();

    // Exact 5-step tree max over 32 elements (wave-size independent).
    for (qs_u32 stride = 16u; stride > 0u; stride >>= 1u) {
        if (t < stride) {
            const float o = smax[t + stride];
            if (o > smax[t]) smax[t] = o;
        }
        QS_BARRIER_TG();
    }
    const float amax = smax[0];

    const float inv_127 = qs_bits_to_f32(0x3C010204u); // 0x1.020408p-7f = (1.0f / 127.0f)
    const float d = amax * inv_127;
    float inv = 0.0f;
    if (amax > 0.0f) {
        const float inv_amax = qs_fwht::precise_div_f32(1.0f, amax);
        if (qs_isfinite(inv_amax)) {
            const float prod = inv_amax * 127.0f;
            if (qs_isfinite(prod)) inv = prod;
        }
    }

    const qs_i8 q_i = qs_round_rne_clamp_i8(xf * inv);
    const float q_f = (float)((int)q_i);

    // Exact 5-step tree sum of 32 integers in [-127, 127] (exact in f32: |sum| <= 4064).
    ssum[t] = q_f;
    QS_BARRIER_TG();
    for (qs_u32 stride = 16u; stride > 0u; stride >>= 1u) {
        if (t < stride) {
            ssum[t] = ssum[t] + ssum[t + stride];
        }
        QS_BARRIER_TG();
    }

    const qs_u64 boff = (qs_u64)blk * 40u;
    if (t == 0u) {
        QS_GLOBAL_PTR(float) hdr = (QS_GLOBAL_PTR(float))&out[boff];
        hdr[0] = d;
        hdr[1] = d * ssum[0];
    }
    out[boff + 8u + (qs_u64)t] = (qs_u8)q_i;
}
