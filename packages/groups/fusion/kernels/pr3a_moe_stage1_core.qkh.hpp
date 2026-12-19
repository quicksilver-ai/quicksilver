// SPDX-License-Identifier: Apache-2.0
// Portable C++14 FUS-2 PR 3a MoE Stage-1 HINT8 gather-GEMV core (MOE-06: moeGemvStage1B256).
// High-occupancy NSG=8, ROWS_SG=1, WITH_SHARED=0 gather-GEMV with 0 B SMEM.
// Assembled after `qs_kernel.h` and the generated ABI header via `assemblePortableUnits`.

namespace qs_hooks {

struct MoeStage1N1024K2048Tk8Loader {
    QS_STATIC_CONSTEXPR int kK = 2048;
    QS_STATIC_CONSTEXPR int kNOut = 1024;
    QS_STATIC_CONSTEXPR int kTopK = 8;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(QS_CONST_REF(CtxT) ctx) {
        return ctx.qs__op_x_rot[ctx.col_idx];
    }
};

struct MoeStage1B256Store {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(qs_bf16 v, QS_CONST_REF(CtxT) ctx) {
        ctx.qs__op_y1[ctx.col_idx] = v;
        return v;
    }
};

} // namespace qs_hooks

namespace qs_cores {

/// MOE-06: Stage-1 HINT8 gather-GEMV (`NSG=8, ROWS_SG=1, WITH_SHARED=0`).
/// Grid: `(N_OUT / 8, M * TOPK, 1)` threadgroups, TG: `(256, 1, 1)`, 0 B SMEM.
struct MoeStage1B256Core {
    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p
        QS_METAL_MIN_ATTRS
    ) {
#if defined(__METAL_VERSION__)
        typedef typename Binding::in_t Loader;
        constexpr int K = Loader::kK;
        constexpr int N_OUT = Loader::kNOut;
        constexpr int TOPK = Loader::kTopK;
        constexpr int NSG = 8;
        constexpr int NB = K / 256;
        constexpr int N_PAIRS256 = K / 512;

        const uint sgid = QS_HW_WARP_ID();
        const uint lane = QS_HW_LANE_ID();
        const uint pair = QS_BLOCK_IDX_Y();
        const int n = int(QS_BLOCK_IDX_X()) * NSG + int(sgid);
        if (n >= N_OUT) return;

        const uint x_row = pair / uint(TOPK);
        const device bfloat* x_ptr = reinterpret_cast<const device bfloat*>(b.qs__op_x_rot)
            + size_t(x_row) * size_t(K);
        const uint ex = b.qs__op_inds[pair];
        const size_t en = size_t(ex) * size_t(N_OUT) + size_t(n);
        const device int8_t* w_row = reinterpret_cast<const device int8_t*>(b.qs__op_w_gu)
            + en * size_t(K);
        const device float* ws_row = reinterpret_cast<const device float*>(b.qs__op_ws_gu)
            + en * size_t(NB);

        const uint half_sg = lane >> 4;
        const uint sub = lane & 15u;

        float acc = 0.0f;
        for (int step = 0; step < N_PAIRS256; ++step) {
            const uint k0 = uint(step) * 512u + half_sg * 256u + sub * 16u;
            const uint g = uint(step) * 2u + half_sg;
            const uint4 wq = *(const device uint4*)(w_row + k0);
            const device vec<bfloat, 4>* xp = (const device vec<bfloat, 4>*)(x_ptr + k0);
            const char4 c0 = as_type<char4>(wq.x);
            const char4 c1 = as_type<char4>(wq.y);
            const char4 c2 = as_type<char4>(wq.z);
            const char4 c3 = as_type<char4>(wq.w);
            const float4 w0 = float4(float(c0.x), float(c0.y), float(c0.z), float(c0.w));
            const float4 w1 = float4(float(c1.x), float(c1.y), float(c1.z), float(c1.w));
            const float4 w2 = float4(float(c2.x), float(c2.y), float(c2.z), float(c2.w));
            const float4 w3 = float4(float(c3.x), float(c3.y), float(c3.z), float(c3.w));
            const float dot_val = metal::dot(w0, float4(xp[0])) + metal::dot(w1, float4(xp[1]))
                                + metal::dot(w2, float4(xp[2])) + metal::dot(w3, float4(xp[3]));
            acc = metal::fma(dot_val, ws_row[g], acc);
        }

        const float total = simd_sum(acc);
        if (lane == 0u) {
            reinterpret_cast<device bfloat*>(b.qs__op_y1)[size_t(pair) * size_t(N_OUT) + size_t(n)] =
                bfloat(total);
        }
        (void)p;
#else
        (void)b;
        (void)p;
#endif
    }
};

} // namespace qs_cores
