// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 David Dalcu (mlx-serve, MIT, see packages/groups/fusion/NOTICE).
// Copyright © 2023-2024 Apple Inc.
// From mlx-serve (https://github.com/ddalcu/mlx-serve, MIT) router kit kernels and MLX v0.33.0 mlx/backend/metal/kernels/softmax.h (MIT, see THIRD-PARTY-MLX.txt). Changes: refactored into portable KGDAG MoeRouterTopK*Core hooks.
// Portable C++14 FUS-2 PR 3b MoE router softmax top-K (+ optional shared gate dot) cores (MOE-02).
// Implements `moeRouterTopK` (`NE=256, NK=8, TG=256, GK=2048, TOUT=bf16`) with exact MLX
// lowest-expert-id tie-break and sequential bf16 renormalization sum.
// Assembled after `qs_kernel.h` and the generated ABI header via `assemblePortableUnits`.

namespace qs_hooks {

struct MoeRouterSoftmaxLoader {
    QS_STATIC_CONSTEXPR qs_u32 kNe = 256u;
    QS_STATIC_CONSTEXPR qs_u32 kNk = 8u;
    QS_STATIC_CONSTEXPR qs_u32 kTg = 256u;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(QS_CONST_REF(CtxT) ctx) {
        return ctx.qs__op_logits[ctx.col_idx];
    }
};

struct MoeRouterSoftmaxGateLoader {
    QS_STATIC_CONSTEXPR qs_u32 kNe = 256u;
    QS_STATIC_CONSTEXPR qs_u32 kNk = 8u;
    QS_STATIC_CONSTEXPR qs_u32 kTg = 256u;
    QS_STATIC_CONSTEXPR qs_u32 kGk = 2048u;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(QS_CONST_REF(CtxT) ctx) {
        return ctx.qs__op_logits[ctx.col_idx];
    }
};

struct MoeRouterStoreInds {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_u32 apply(qs_bf16 v, QS_CONST_REF(CtxT) ctx) {
        const qs_u32 u = static_cast<qs_u32>(v.bits);
        ctx.qs__op_inds[ctx.col_idx] = u;
        return u;
    }
};

struct MoeRouterStore {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(qs_bf16 v, QS_CONST_REF(CtxT) ctx) {
        ctx.qs__op_scores[ctx.col_idx] = v;
        return v;
    }
};

struct MoeRouterGateStore {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(qs_bf16 v, QS_CONST_REF(CtxT) ctx) {
        ctx.qs__op_scores[ctx.col_idx] = v;
        return v;
    }
};

} // namespace qs_hooks

namespace qs_cores {

#if defined(__METAL_VERSION__)

template <qs_u32 NE, qs_u32 NK, qs_u32 TG>
QS_DEVICE QS_FORCEINLINE void qs_moe_router_select_and_store(
    const device bfloat* logits_row,
    device uint* inds_row,
    device bfloat* scores_row,
    threadgroup float* rk,
    threadgroup uint* sel,
    uint lane
) {
    constexpr int VT = int((NE + 3u) / 4u);
    constexpr int SIMDS = (VT + 31) / 32;
    float lane_max = -INFINITY;
    for (int g = 0; g < SIMDS; ++g) {
        const int vt = g * 32 + int(lane);
        float m = -INFINITY;
        for (int i = 0; i < 4; ++i) {
            const int e = vt * 4 + i;
            if (e < int(NE)) m = metal::max(m, rk[e]);
        }
        const float mg = simd_max(m);
        if (int(lane) == g) lane_max = mg;
    }
    const float smax = simd_max(lane_max);
    float lane_sum = 0.0f;
    for (int g = 0; g < SIMDS; ++g) {
        const int vt = g * 32 + int(lane);
        float acc = 0.0f;
        for (int i = 0; i < 4; ++i) {
            const int e = vt * 4 + i;
            acc += (e < int(NE)) ? metal::fast::exp(rk[e] - smax) : 0.0f;
        }
        const float pg = simd_sum(acc);
        if (int(lane) == g) lane_sum = pg;
    }
    const float snorm = 1.0f / simd_sum(lane_sum);

    constexpr uint EPL = (NE + 31u) / 32u;
    float mine[EPL];
    for (uint i = 0u; i < EPL; ++i) {
        const uint e = lane + 32u * i;
        mine[i] = (e < NE) ? rk[e] : -INFINITY;
    }
    for (uint r = 0u; r < NK; ++r) {
        float best = -INFINITY;
        uint bslot = 0xFFFFFFFFu;
        for (uint i = 0u; i < EPL; ++i) {
            if (mine[i] > best) {
                best = mine[i];
                bslot = i;
            }
        }
        const uint gidx = qs_topk_simd32_pick_min_idx(best, lane, bslot, true, NE);
        if ((gidx % 32u) == lane) mine[gidx / 32u] = -INFINITY;
        if (lane == 0u) sel[r] = gidx;
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    float w = 0.0f;
    uint myidx = 0u;
    if (lane < NK) {
        myidx = sel[lane];
        w = float(bfloat(metal::fast::exp(float(logits_row[myidx]) - smax) * snorm));
    }
    float tot = 0.0f;
    for (int j = 0; j < int(NK); ++j) {
        tot = float(bfloat(simd_shuffle(w, ushort(j)) + tot));
    }
    w = w / float(bfloat(tot));

    if (lane < NK) {
        inds_row[lane] = myidx;
        scores_row[lane] = bfloat(w);
    }
}

#endif // __METAL_VERSION__

/// MOE-02 (no gate): Softmax top-K router (`NE=256, NK=8, TG=256`, 1056 B TG mem).
/// Grid: `(1, M, 1)` threadgroups, TG: `(256, 1, 1)`.
struct MoeRouterTopKCore {
    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p,
        QS_SHARED_PTR(qs_u8) smem
        QS_METAL_MIN_ATTRS
    ) {
#if defined(__METAL_VERSION__)
        typedef typename Binding::in_t Loader;
        constexpr qs_u32 NE = Loader::kNe;
        constexpr qs_u32 NK = Loader::kNk;
        constexpr qs_u32 TG = Loader::kTg;

        const uint row = QS_BLOCK_IDX_Y();
        const uint lane = QS_HW_LANE_ID();
        const uint sgi = QS_HW_WARP_ID();
        const uint tid = sgi * 32u + lane;

        threadgroup float* rk = reinterpret_cast<threadgroup float*>(smem);
        threadgroup uint* sel = reinterpret_cast<threadgroup uint*>(smem + NE * sizeof(float));

        const device bfloat* logits_row =
            reinterpret_cast<const device bfloat*>(b.qs__op_logits) + size_t(row) * size_t(NE);
        for (uint e = tid; e < NE; e += TG) {
            rk[e] = float(logits_row[e]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid < 32u) {
            device uint* inds_row =
                reinterpret_cast<device uint*>(b.qs__op_inds) + size_t(row) * size_t(NK);
            device bfloat* scores_row =
                reinterpret_cast<device bfloat*>(b.qs__op_scores) + size_t(row) * size_t(NK);
            qs_moe_router_select_and_store<NE, NK, TG>(logits_row, inds_row, scores_row, rk, sel, lane);
        }
        (void)p;
#else
        (void)b;
        (void)p;
        (void)smem;
#endif
    }
};

/// MOE-02 (with shared gate dot): Softmax top-K router + parallel SG1..7 gate dot (`1088 B` TG mem).
/// Grid: `(1, M, 1)` threadgroups, TG: `(256, 1, 1)`.
struct MoeRouterTopKGateCore {
    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p,
        QS_SHARED_PTR(qs_u8) smem
        QS_METAL_MIN_ATTRS
    ) {
#if defined(__METAL_VERSION__)
        typedef typename Binding::in_t Loader;
        constexpr qs_u32 NE = Loader::kNe;
        constexpr qs_u32 NK = Loader::kNk;
        constexpr qs_u32 TG = Loader::kTg;
        constexpr qs_u32 GK = Loader::kGk;

        const uint row = QS_BLOCK_IDX_Y();
        const uint lane = QS_HW_LANE_ID();
        const uint sgi = QS_HW_WARP_ID();
        const uint tid = sgi * 32u + lane;

        threadgroup float* rk = reinterpret_cast<threadgroup float*>(smem);
        threadgroup uint* sel = reinterpret_cast<threadgroup uint*>(smem + NE * sizeof(float));
        threadgroup float* gp = reinterpret_cast<threadgroup float*>(smem + NE * sizeof(float) + NK * sizeof(uint));

        const device bfloat* logits_row =
            reinterpret_cast<const device bfloat*>(b.qs__op_logits) + size_t(row) * size_t(NE);
        for (uint e = tid; e < NE; e += TG) {
            rk[e] = float(logits_row[e]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid >= 32u) {
            const device bfloat* gx_row =
                reinterpret_cast<const device bfloat*>(b.qs__op_gx) + size_t(row) * size_t(GK);
            const device bfloat* gw = reinterpret_cast<const device bfloat*>(b.qs__op_gw);
            float ga = 0.0f;
            for (uint k = tid - 32u; k < GK; k += TG - 32u) {
                ga += float(gx_row[k]) * float(gw[k]);
            }
            ga = simd_sum(ga);
            if (lane == 0u) gp[tid / 32u] = ga;
        }

        if (tid < 32u) {
            device uint* inds_row =
                reinterpret_cast<device uint*>(b.qs__op_inds) + size_t(row) * size_t(NK);
            device bfloat* scores_row =
                reinterpret_cast<device bfloat*>(b.qs__op_scores) + size_t(row) * size_t(NK);
            qs_moe_router_select_and_store<NE, NK, TG>(logits_row, inds_row, scores_row, rk, sel, lane);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            float gt = 0.0f;
            for (uint g = 1u; g < TG / 32u; ++g) gt += gp[g];
            reinterpret_cast<device bfloat*>(b.qs__op_glogit)[row] = bfloat(gt);
        }
        (void)p;
#else
        (void)b;
        (void)p;
        (void)smem;
#endif
    }
};

} // namespace qs_cores
