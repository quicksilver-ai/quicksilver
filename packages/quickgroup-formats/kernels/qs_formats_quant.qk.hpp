// SPDX-License-Identifier: Apache-2.0
// Portable C++14 quickformats activation quantize kernels.
// Compiles from one source to Metal MSL, CUDA PTX (sm_86/sm_121), NVRTC, and AMDGPU COv6
// (gfx1151/gfx1201/gfx942) with zero external libcalls and zero unused Metal attributes.
//
// Format covered:
//   - Q8_1 F32 (`QuantFormat.q8_1_f32`): 40-byte block `{ f32 d, f32 s = clamp(d * sum(qs), -FLT_MAX, FLT_MAX), i8 qs[32] }`
//     (8-byte aligned; distinct from GGUF / llama.cpp's 36-byte f16 Q8_1 `{ f16 d, f16 s, i8 qs[32] }`).
//   - Single-owner boundary math and block quantizer live in `qs_kernel.h`
//     (`qs_tg_store_q8_1_f32_block`, `qs_q8_1_f32_sanitize_lane`, `qs_q8_1_f32_compute_scale`,
//     `qs_q8_1_f32_compute_sum`); bit-exact with `quickformats.quantizeQ8_1F32` across all FP32
//     bit patterns on Metal (FTZ/DAZ), CUDA, HIP, and CPU, and bit-exact with ROCm/plasm
//     `pf_quant_q8_1` for blocks with `amax` in `[QS_Q8_1_F32_MIN_NORMAL_AMAX_BITS,
//     QS_Q8_1_F32_MAX_FINITE_SUM_AMAX_BITS]` and no subnormal or non-finite lanes (subnormal
//     and non-finite lanes sanitize to `+0.0f` for Metal DAZ parity).
//   - 1 threadgroup of 32 threads per 32-element block; wave-size-independent tree reductions in
//     shared memory (identical on Wave32 and Wave64 targets).
#include "qs_kernel.h"
#include "qs_formats_abi.h"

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

// Minimal ABI parameter block is generated from `packages/quickgroup-formats/qs_formats_abi.zig` (`qs_formats_abi.h`).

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

    QS_SHARED(float, smem, 32);
    const qs_u64 boff = (qs_u64)blk * (qs_u64)QS_BLOCK_BYTES_Q8_1_F32;
    // Safe: final use of `smem`; kernel exits immediately after return.
    qs_tg_store_q8_1_f32_block_last_use(out, boff, t, src[base + t], smem, true);
}
