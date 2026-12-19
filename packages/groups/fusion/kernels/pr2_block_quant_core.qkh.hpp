// SPDX-License-Identifier: Apache-2.0
// Portable C++14 FUS-2 PR 2 HINT8 -> Q2-G64 / Q4-G64 load-time block quantizer core & hooks (HEAD-04).
// Comptime policy tags (`kIsQ2`, `kStaticK = 2048`) eliminate 64-bit integer division (`idx / n_g64`,
// `idx % n_g64` -> `idx >> 5`, `idx & 31`) while preserving exact half-round-before-inv_s math
// (0-ULP bit-exact vs TurboNAX HINT8_STEP 14 & 9).
// Assembled after `qs_kernel.h` and the generated ABI header via `assemblePortableUnits`.

namespace qs_hooks {

struct Hint8Block64Q2K2048Loader {
    QS_STATIC_CONSTEXPR bool kIsQ2 = true;
    QS_STATIC_CONSTEXPR qs_u32 kStaticK = 2048u;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_f16 apply(QS_CONST_REF(CtxT) ctx) {
        return qs_f32_to_f16(float(ctx.qs__op_w_q[ctx.col_idx]) * ctx.qs__op_w_s[ctx.col_idx]);
    }
};

struct Hint8Block64Q4K2048Loader {
    QS_STATIC_CONSTEXPR bool kIsQ2 = false;
    QS_STATIC_CONSTEXPR qs_u32 kStaticK = 2048u;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_f16 apply(QS_CONST_REF(CtxT) ctx) {
        return qs_f32_to_f16(float(ctx.qs__op_w_q[ctx.col_idx]) * ctx.qs__op_w_s[ctx.col_idx]);
    }
};

struct StoreQ2ScalesF16 {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_f16 apply(qs_f16 v, QS_CONST_REF(CtxT) ctx) {
        ctx.qs__op_ws_q2[ctx.col_idx] = v;
        ctx.qs__op_wb_q2[ctx.col_idx] = v;
        return v;
    }
};

struct StoreQ2PackedU8 {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_u8 apply(qs_f16 v, QS_CONST_REF(CtxT) ctx) {
        (void)v;
        ctx.qs__op_wq_q2[ctx.col_idx] = 0u;
        return 0u;
    }
};

struct StoreQ4ScalesF16 {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_f16 apply(qs_f16 v, QS_CONST_REF(CtxT) ctx) {
        ctx.qs__op_ws_q4[ctx.col_idx] = v;
        return v;
    }
};

struct StoreQ4PackedU8 {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_u8 apply(qs_f16 v, QS_CONST_REF(CtxT) ctx) {
        (void)v;
        ctx.qs__op_wq_q4[ctx.col_idx] = 0u;
        return 0u;
    }
};

} // namespace qs_hooks

namespace qs_cores {

#if defined(__METAL_VERSION__)
template <bool IsQ2, qs_u32 StaticK>
struct BlockQuantConvDispatch;

template <qs_u32 StaticK>
struct BlockQuantConvDispatch<true, StaticK> {
    template <typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(QS_CONST_REF(Bindings) b, QS_PARAM_REF(Params) p QS_METAL_ATTRS) {
        const qs_u32 N = p.qs__op_n_dim;
        const qs_u32 K = (StaticK != 0u) ? StaticK : p.qs__op_k_dim;
        const qs_u32 n_g64 = (StaticK != 0u) ? (StaticK >> 6u) : (K >> 6u);
        const size_t total_g = size_t(N) * size_t(n_g64);
        const size_t idx = size_t(QS_BLOCK_IDX_X()) * size_t(QS_BLOCK_DIM_X()) + size_t(QS_THREAD_IDX_X());
        if (idx >= total_g) return;

        const qs_u32 n = (StaticK == 2048u) ? qs_u32(idx >> 5u) : qs_u32(idx / size_t(n_g64));
        const qs_u32 g64 = (StaticK == 2048u) ? qs_u32(idx & 31u) : qs_u32(idx % size_t(n_g64));

        const device int8_t* wq = reinterpret_cast<const device int8_t*>(b.qs__op_w_q);
        const device float* ws = b.qs__op_w_s;
        device half* ws_q2 = reinterpret_cast<device half*>(b.qs__op_ws_q2);
        device half* wb_q2 = reinterpret_cast<device half*>(b.qs__op_wb_q2);
        device uchar* wq_q2 = reinterpret_cast<device uchar*>(b.qs__op_wq_q2);

        const device uint4* win = reinterpret_cast<const device uint4*>(wq + size_t(n) * size_t(K) + size_t(g64) * 64u);
        const uint4 vs[4] = { win[0], win[1], win[2], win[3] };

        int cmin = 127;
        int cmax = -128;
#pragma clang loop unroll(full)
        for (int q = 0; q < 4; ++q) {
            const uint ws_arr[4] = { vs[q].x, vs[q].y, vs[q].z, vs[q].w };
#pragma clang loop unroll(full)
            for (int i = 0; i < 4; ++i) {
                const char4 c = as_type<char4>(ws_arr[i]);
                cmin = metal::min(cmin, metal::min(metal::min(int(c.x), int(c.y)), metal::min(int(c.z), int(c.w))));
                cmax = metal::max(cmax, metal::max(metal::max(int(c.x), int(c.y)), metal::max(int(c.z), int(c.w))));
            }
        }

        const float s_blk = ws[size_t(g64 >> 2u) * size_t(N) + size_t(n)];
        const float w0 = float(cmin) * s_blk;
        const float w1 = float(cmax) * s_blk;
        const float w_min = metal::min(w0, w1);
        const float w_max = metal::max(w0, w1);
        const float span = w_max - w_min;
        const half qs_h = half((span > 0.0f) ? (span / 3.0f) : 0.0f);
        const half qb_h = half(w_min);
        ws_q2[idx] = qs_h;
        wb_q2[idx] = qb_h;

        const float qs_f = float(qs_h);
        const float qb_f = float(qb_h);
        const float inv_s = (qs_f > 0.0f) ? (1.0f / qs_f) : 0.0f;

        uint packed[4];
#pragma clang loop unroll(full)
        for (int q = 0; q < 4; ++q) {
            const uint ws_arr[4] = { vs[q].x, vs[q].y, vs[q].z, vs[q].w };
            uint p_word = 0u;
#pragma clang loop unroll(full)
            for (int i = 0; i < 4; ++i) {
                const char4 c = as_type<char4>(ws_arr[i]);
                const uint q0 = uint(metal::clamp(int(metal::rint((float(c.x) * s_blk - qb_f) * inv_s)), 0, 3));
                const uint q1 = uint(metal::clamp(int(metal::rint((float(c.y) * s_blk - qb_f) * inv_s)), 0, 3));
                const uint q2 = uint(metal::clamp(int(metal::rint((float(c.z) * s_blk - qb_f) * inv_s)), 0, 3));
                const uint q3 = uint(metal::clamp(int(metal::rint((float(c.w) * s_blk - qb_f) * inv_s)), 0, 3));
                const uint byte_v = q0 | (q1 << 2) | (q2 << 4) | (q3 << 6);
                p_word |= (byte_v << (i * 8));
            }
            packed[q] = p_word;
        }
        *reinterpret_cast<device uint4*>(wq_q2 + size_t(n) * size_t(K >> 2u) + size_t(g64) * 16u) =
            uint4(packed[0], packed[1], packed[2], packed[3]);
    }
};

template <qs_u32 StaticK>
struct BlockQuantConvDispatch<false, StaticK> {
    template <typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(QS_CONST_REF(Bindings) b, QS_PARAM_REF(Params) p QS_METAL_ATTRS) {
        const qs_u32 N = p.qs__op_n_dim;
        const qs_u32 K = (StaticK != 0u) ? StaticK : p.qs__op_k_dim;
        const qs_u32 n_g64 = (StaticK != 0u) ? (StaticK >> 6u) : (K >> 6u);
        const size_t total_g = size_t(N) * size_t(n_g64);
        const size_t idx = size_t(QS_BLOCK_IDX_X()) * size_t(QS_BLOCK_DIM_X()) + size_t(QS_THREAD_IDX_X());
        if (idx >= total_g) return;

        const qs_u32 n = (StaticK == 2048u) ? qs_u32(idx >> 5u) : qs_u32(idx / size_t(n_g64));
        const qs_u32 g64 = (StaticK == 2048u) ? qs_u32(idx & 31u) : qs_u32(idx % size_t(n_g64));

        const device int8_t* wq = reinterpret_cast<const device int8_t*>(b.qs__op_w_q);
        const device float* ws = b.qs__op_w_s;
        device half* ws_q4 = reinterpret_cast<device half*>(b.qs__op_ws_q4);
        device uchar* wq_q4 = reinterpret_cast<device uchar*>(b.qs__op_wq_q4);

        const device uint4* win = reinterpret_cast<const device uint4*>(wq + size_t(n) * size_t(K) + size_t(g64) * 64u);
        const uint4 vs[4] = { win[0], win[1], win[2], win[3] };

        int max_abs = 0;
#pragma clang loop unroll(full)
        for (int q = 0; q < 4; ++q) {
            const uint ws_arr[4] = { vs[q].x, vs[q].y, vs[q].z, vs[q].w };
#pragma clang loop unroll(full)
            for (int i = 0; i < 4; ++i) {
                const char4 c = as_type<char4>(ws_arr[i]);
                max_abs = metal::max(max_abs, metal::abs(int(c.x)));
                max_abs = metal::max(max_abs, metal::abs(int(c.y)));
                max_abs = metal::max(max_abs, metal::abs(int(c.z)));
                max_abs = metal::max(max_abs, metal::abs(int(c.w)));
            }
        }

        const float s_blk = ws[size_t(g64 >> 2u) * size_t(N) + size_t(n)];
        const float s_q4 = (max_abs > 0) ? (float(max_abs) / 7.0f) * s_blk : 0.0f;
        const float inv_s = (max_abs > 0) ? (7.0f / float(max_abs)) : 0.0f;
        ws_q4[idx] = half(s_q4);

        uint packed_u32[8];
#pragma clang loop unroll(full)
        for (int q = 0; q < 4; ++q) {
            const uint ws_arr[4] = { vs[q].x, vs[q].y, vs[q].z, vs[q].w };
#pragma clang loop unroll(full)
            for (int half_idx = 0; half_idx < 2; ++half_idx) {
                const char4 ca = as_type<char4>(ws_arr[half_idx * 2 + 0]);
                const char4 cb = as_type<char4>(ws_arr[half_idx * 2 + 1]);
                const uint q0 = uint(metal::clamp(int(metal::rint(float(ca.x) * inv_s)), -7, 7) + 8);
                const uint q1 = uint(metal::clamp(int(metal::rint(float(ca.y) * inv_s)), -7, 7) + 8);
                const uint q2 = uint(metal::clamp(int(metal::rint(float(ca.z) * inv_s)), -7, 7) + 8);
                const uint q3 = uint(metal::clamp(int(metal::rint(float(ca.w) * inv_s)), -7, 7) + 8);
                const uint q4 = uint(metal::clamp(int(metal::rint(float(cb.x) * inv_s)), -7, 7) + 8);
                const uint q5 = uint(metal::clamp(int(metal::rint(float(cb.y) * inv_s)), -7, 7) + 8);
                const uint q6 = uint(metal::clamp(int(metal::rint(float(cb.z) * inv_s)), -7, 7) + 8);
                const uint q7 = uint(metal::clamp(int(metal::rint(float(cb.w) * inv_s)), -7, 7) + 8);
                packed_u32[q * 2 + half_idx] =
                    q0 | (q1 << 4) | (q2 << 8) | (q3 << 12) |
                    (q4 << 16) | (q5 << 20) | (q6 << 24) | (q7 << 28);
            }
        }
        device uint4* wout = reinterpret_cast<device uint4*>(wq_q4 + size_t(n) * size_t(K >> 1u) + size_t(g64) * 32u);
        wout[0] = uint4(packed_u32[0], packed_u32[1], packed_u32[2], packed_u32[3]);
        wout[1] = uint4(packed_u32[4], packed_u32[5], packed_u32[6], packed_u32[7]);
    }
};
#endif

struct BlockQuantConvCore {
    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p
        QS_METAL_ATTRS
    ) {
#if defined(__METAL_VERSION__)
        typedef typename Binding::in_t Loader;
        BlockQuantConvDispatch<Loader::kIsQ2, Loader::kStaticK>::run(b, p QS_METAL_PASS_ATTRS);
#else
        (void)b;
        (void)p;
#endif
    }
};

} // namespace qs_cores
