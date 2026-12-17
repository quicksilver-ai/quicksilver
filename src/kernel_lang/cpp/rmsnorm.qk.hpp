// SPDX-License-Identifier: Apache-2.0
// Single-source Clang C++ / Metal MSL portable Weighted BF16 & F32 RMSNorm (Phase A baseline).
//
// Compiles unchanged for:
//   - Apple Metal (MSL 3.2, `MTLMathModeSafe`): same source through `qs_kernel.h`
//   - NVIDIA CUDA (`sm_86` PTX): `zig c++ -target nvptx64-cuda -mcpu=sm_86 -O2 -ffp-contract=off -S`
//   - AMD RDNA 4 (`gfx1201` HSACO): `clang++ -x hip --offload-arch=gfx1201 --cuda-device-only --nogpulib --nogpuinc -O2 -ffp-contract=off`
//   - LLVM IR (`llvmlean` #215): `zig c++ -target nvptx64-cuda -mcpu=sm_86 -O1 -gline-tables-only -ffp-contract=off -S -emit-llvm`

#include "qs_kernel.h"

struct QsCppRmsNormParams {
    qs_u32 rows;
    qs_u32 width;
    float epsilon;
    qs_u32 weighted;
};

QS_KERNEL qs_cpp_rms_norm_f32(
    QS_BUF_IN(float, x, 0),
    QS_BUF_IN(float, w, 1),
    QS_BUF_OUT(float, y, 2),
    QS_PARAM(QsCppRmsNormParams, p, 3)
    QS_METAL_ATTRS
) {
    const qs_u32 tgid = QS_BLOCK_IDX_X();
    if (tgid >= p.rows) return;

    const qs_u32 tid = QS_THREAD_IDX_X();
    const qs_u32 lsize = QS_BLOCK_DIM_X();
    const qs_u32 lane = QS_LANE_ID();
    const qs_u32 sgi = QS_WARP_ID();
    const qs_u64 row_base = (qs_u64)tgid * (qs_u64)p.width;

    QS_SHARED(float, shared_sums, 32);
    QS_SHARED(float, shared_inv, 1);

    float acc = 0.0f;
    for (qs_u32 i = tid; i < p.width; i += lsize) {
        const float v = x[row_base + (qs_u64)i];
        acc = acc + v * v;
    }

    acc = QS_SIMD_SUM(acc);
    float inv_rms = 0.0f;
    if (lsize <= 32u) {
        inv_rms = QS_SIMD_BROADCAST0(qs_rsqrt_precise(acc / (float)p.width + p.epsilon));
    } else {
        if (sgi == 0u) shared_sums[lane] = 0.0f;
        QS_BARRIER();
        if (lane == 0u) shared_sums[sgi] = acc;
        QS_BARRIER();
        if (sgi == 0u) {
            const float total = QS_SIMD_SUM(shared_sums[lane]);
            if (lane == 0u) {
                shared_inv[0] = qs_rsqrt_precise(total / (float)p.width + p.epsilon);
            }
        }
        QS_BARRIER();
        inv_rms = shared_inv[0];
    }

    if (p.weighted != 0u) {
        for (qs_u32 j = tid; j < p.width; j += lsize) {
            y[row_base + (qs_u64)j] = x[row_base + (qs_u64)j] * inv_rms * w[j];
        }
    } else {
        for (qs_u32 j = tid; j < p.width; j += lsize) {
            y[row_base + (qs_u64)j] = x[row_base + (qs_u64)j] * inv_rms;
        }
    }
}

QS_KERNEL qs_cpp_rms_norm_bf16(
    QS_BUF_IN(qs_bf16, x, 0),
    QS_BUF_IN(qs_bf16, w, 1),
    QS_BUF_OUT(qs_bf16, y, 2),
    QS_PARAM(QsCppRmsNormParams, p, 3)
    QS_METAL_ATTRS
) {
    const qs_u32 tgid = QS_BLOCK_IDX_X();
    if (tgid >= p.rows) return;

    const qs_u32 tid = QS_THREAD_IDX_X();
    const qs_u32 lsize = QS_BLOCK_DIM_X();
    const qs_u32 lane = QS_LANE_ID();
    const qs_u32 sgi = QS_WARP_ID();
    const qs_u64 row_base = (qs_u64)tgid * (qs_u64)p.width;

    QS_SHARED(float, shared_sums, 32);
    QS_SHARED(float, shared_inv, 1);

    float acc = 0.0f;
    for (qs_u32 i = tid; i < p.width; i += lsize) {
        const float v = qs_bf16_to_f32(x[row_base + (qs_u64)i]);
        acc = acc + v * v;
    }

    acc = QS_SIMD_SUM(acc);
    float inv_rms = 0.0f;
    if (lsize <= 32u) {
        inv_rms = QS_SIMD_BROADCAST0(qs_rsqrt_precise(acc / (float)p.width + p.epsilon));
    } else {
        if (sgi == 0u) shared_sums[lane] = 0.0f;
        QS_BARRIER();
        if (lane == 0u) shared_sums[sgi] = acc;
        QS_BARRIER();
        if (sgi == 0u) {
            const float total = QS_SIMD_SUM(shared_sums[lane]);
            if (lane == 0u) {
                shared_inv[0] = qs_rsqrt_precise(total / (float)p.width + p.epsilon);
            }
        }
        QS_BARRIER();
        inv_rms = shared_inv[0];
    }

    if (p.weighted != 0u) {
        for (qs_u32 j = tid; j < p.width; j += lsize) {
#if defined(QS_LLVMLEAN_EXPLICIT_OPS)
            const float scaled_f = __qs_bf16_round(qs_bf16_to_f32(x[row_base + (qs_u64)j]) * inv_rms);
            y[row_base + (qs_u64)j] = __qs_bf16_store(qs_bf16_to_f32(w[j]) * scaled_f);
#else
            const qs_bf16 scaled = qs_f32_to_bf16(qs_bf16_to_f32(x[row_base + (qs_u64)j]) * inv_rms);
            y[row_base + (qs_u64)j] = qs_bf16_mul(w[j], scaled);
#endif
        }
    } else {
        for (qs_u32 j = tid; j < p.width; j += lsize) {
            y[row_base + (qs_u64)j] = qs_f32_to_bf16(qs_bf16_to_f32(x[row_base + (qs_u64)j]) * inv_rms);
        }
    }
}
