// SPDX-License-Identifier: Apache-2.0
// Portable C++14 smoke kernels verifying `qs_kernel.h` across Metal MSL, CUDA (NVRTC/Clang/NVPTX),
// and AMD HIP (RDNA 4 Wave32, RDNA 4 Wave64, CDNA3 Wave64):
//   - qs_common_smoke_bf16: scaled BF16 + wave-width-independent 32-lane butterfly sum & max
//   - qs_common_smoke_identity_bf16: empty-hook exact BF16 subnormal & NaN payload round-trip
//   - qs_common_smoke_sync_u32: expands QS_FENCE_TG, QS_FENCE_DEV, QS_BARRIER_TG, QS_BARRIER_DEV, atomics
#include "qs_kernel.h"

struct QsSmokeParams {
    qs_u32 rows;
    qs_u32 width;
    float  scale;
    qs_u32 pad;
};
QS_STATIC_ASSERT(sizeof(QsSmokeParams) == 16, "QsSmokeParams ABI size");

struct QsScaleEpilogue {
    struct Params {
        float scale;
    };
    static QS_DEVICE QS_FORCEINLINE float apply(float x, qs_u32, qs_u32, QS_CONST_REF(Params) p) {
        return x * p.scale;
    }
};

template <typename Prologue, typename Epilogue>
QS_FUNC QS_FORCEINLINE void qs_smoke_body(
    QS_GLOBAL_CONST_PTR(qs_bf16) x,
    QS_GLOBAL_PTR(qs_bf16) y,
    QS_GLOBAL_PTR(float) row_max_out,
    QS_GLOBAL_PTR(float) row_sum_out,
    QS_SHARED_PTR(float) smem_max,
    QS_SHARED_PTR(float) smem_sum,
    QS_CONST_REF(QsSmokeParams) p,
    QS_CONST_REF(typename Prologue::Params) pro_p,
    QS_CONST_REF(typename Epilogue::Params) epi_p
    QS_METAL_ATTRS
) {
    qs_u32 row = QS_BLOCK_IDX_X();
    if (row >= p.rows) return;
    qs_u32 tid = QS_THREAD_IDX_FLAT();
    qs_u32 bdim = QS_BLOCK_DIM_X() * QS_BLOCK_DIM_Y();
    qs_u32 lane = QS_LANE_ID();
    qs_u32 warp = QS_WARP_ID();

    qs_u64 base = (qs_u64)row * (qs_u64)p.width;

    float local_max = 0.0f;
    float local_sum = 0.0f;
    for (qs_u32 c = tid; c < p.width; c += bdim) {
        float v = qs_bf16_to_f32(x[base + c]);
        v = Prologue::apply(v, row, c, pro_p);
        v = Epilogue::apply(v, row, c, epi_p);
        if (qs_isfinite(v)) {
            local_max = qs_fmax(local_max, qs_fabs(v));
            local_sum = local_sum + v;
        }
        y[base + c] = qs_f32_to_bf16_rne(v);
    }

    // Mode-coherent warp reduction: 32-lane logical sub-groups in precise mode (Wave32 == Wave64),
    // full hardware wave in fast mode — `QS_LANE_ID()`, `QS_WARP_ID()`, `QS_WARP_SIZE` stay in lockstep.
    float warp_max = QS_SIMD_MAX(local_max);
    float warp_sum = QS_SIMD_SUM(local_sum);
    if (lane == 0u) {
        smem_max[warp] = warp_max;
        smem_sum[warp] = warp_sum;
    }
    QS_BARRIER_TG();

    if (warp == 0u) {
        qs_u32 nwarps = (bdim + QS_WARP_SIZE - 1u) / QS_WARP_SIZE;
        float vmax = (lane < nwarps) ? smem_max[lane] : 0.0f;
        float vsum = (lane < nwarps) ? smem_sum[lane] : 0.0f;
        float total_max = QS_SIMD_MAX(vmax);
        float total_sum = QS_SIMD_SUM(vsum);
        if (lane == 0u) {
            row_max_out[row] = total_max;
            row_sum_out[row] = total_sum;
        }
    }
}

QS_KERNEL qs_common_smoke_bf16(
    QS_BUF_IN(qs_bf16, x, 0),
    QS_BUF_OUT(qs_bf16, y, 1),
    QS_BUF_OUT(float, row_max_out, 2),
    QS_BUF_OUT(float, row_sum_out, 3),
    QS_PARAM(QsSmokeParams, p, 4)
    QS_METAL_ATTRS
) {
    QS_SHARED(float, smem_max, QS_MAX_WARPS_PER_BLOCK);
    QS_SHARED(float, smem_sum, QS_MAX_WARPS_PER_BLOCK);
    QsIdentityPrologue::Params pro_p;
    QsScaleEpilogue::Params epi_p;
    epi_p.scale = p.scale;
    qs_smoke_body<QsIdentityPrologue, QsScaleEpilogue>(
        x, y, row_max_out, row_sum_out, smem_max, smem_sum, p, pro_p, epi_p QS_METAL_PASS_ATTRS
    );
}

QS_KERNEL qs_common_smoke_identity_bf16(
    QS_BUF_IN(qs_bf16, x, 0),
    QS_BUF_OUT(qs_bf16, y, 1),
    QS_BUF_OUT(float, row_max_out, 2),
    QS_BUF_OUT(float, row_sum_out, 3),
    QS_PARAM(QsSmokeParams, p, 4)
    QS_METAL_ATTRS
) {
    QS_SHARED(float, smem_max, QS_MAX_WARPS_PER_BLOCK);
    QS_SHARED(float, smem_sum, QS_MAX_WARPS_PER_BLOCK);
    QsIdentityPrologue::Params pro_p;
    QsIdentityEpilogue::Params epi_p;
    qs_smoke_body<QsIdentityPrologue, QsIdentityEpilogue>(
        x, y, row_max_out, row_sum_out, smem_max, smem_sum, p, pro_p, epi_p QS_METAL_PASS_ATTRS
    );
}

// Exercises QS_FENCE_TG, QS_FENCE_DEV, QS_BARRIER_TG, QS_BARRIER_DEV, and device atomics on every backend.
QS_KERNEL qs_common_smoke_sync_u32(
    QS_BUF_IN(qs_u32, src, 0),
    QS_BUF_OUT(qs_u32, dst, 1),
    QS_BUF_OUT(qs_u32, accum, 2)
    QS_METAL_ATTRS
) {
    QS_SHARED(qs_u32, smem, 32);
    qs_u32 tid = QS_THREAD_IDX_FLAT();
    if (tid < 32u) {
        smem[tid] = src[tid];
    }
    QS_FENCE_TG();
    QS_BARRIER_TG();
    qs_u32 v = (tid < 32u) ? smem[tid] : 0u;
    qs_u32 or_v = qs_simd32_or_u32_precise(v);
    if (tid == 0u) {
        dst[0] = or_v;
        (void)qs_atomic_add_u32(accum, v);
        (void)qs_atomic_or_u32(accum, or_v);
        (void)qs_atomic_max_u32(accum, or_v);
    }
    QS_FENCE_DEV();
    QS_BARRIER_DEV();
}
