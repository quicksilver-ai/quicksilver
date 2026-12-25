// SPDX-License-Identifier: Apache-2.0
// Composable deterministic BF16, affine Q4-G64, and affine Q2-G64 GEMM/GEMV KGDAG cores and hooks
// for `quickgroup-ops`.
// Portable C++14 / Metal 3.2+ (`#if defined(__METAL_VERSION__)` guards device bodies so host C++14
// `QS_HOST_ABI_CHECK` verifies all bindings cleanly).
// Requires `qs_kernel.h` to be concatenated/included before this unit.

#ifndef QS_OPS_MATMUL_CORE_QKH_HPP
#define QS_OPS_MATMUL_CORE_QKH_HPP

#if defined(__METAL_VERSION__)
#include <metal_simdgroup_matrix>
#endif

namespace qs_hooks {

/// Dense BF16 activation tile/row loader (`.act` slot, `in_arity = 0`, `bf16 -> bf16`).
struct OpsBf16ActLoader {
#if defined(__METAL_VERSION__)
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE const device bfloat* ptr(QS_CONST_REF(Bindings) b) {
        return reinterpret_cast<const device bfloat*>(b.qs__op_x_in);
    }

    static QS_DEVICE QS_FORCEINLINE float acc8_bf16(
        const device bfloat* x_row,
        uint k,
        bool x_al16,
        float4 w0,
        float4 w1,
        float acc
    ) {
        float4 x0, x1;
        if (x_al16) {
            const uint4 xu = *(const device uint4*)(x_row + k);
            x0 = float4(as_type<vec<bfloat, 4>>(xu.xy));
            x1 = float4(as_type<vec<bfloat, 4>>(xu.zw));
        } else {
            x0 = float4(float(x_row[k + 0u]), float(x_row[k + 1u]), float(x_row[k + 2u]), float(x_row[k + 3u]));
            x1 = float4(float(x_row[k + 4u]), float(x_row[k + 5u]), float(x_row[k + 6u]), float(x_row[k + 7u]));
        }
        float4 dp = x0 * w0;
        dp = metal::fma(x1, w1, dp);
        return acc + ((dp.x + dp.y) + (dp.z + dp.w));
    }

    static QS_DEVICE QS_FORCEINLINE float4 f4_fma8(
        const device bfloat* x_ptr,
        float4 w0,
        float4 w1,
        float4 acc
    ) {
        const uint4 xu = *(const device uint4*)(x_ptr);
        acc = metal::fma(float4(as_type<vec<bfloat, 4>>(xu.xy)), w0, acc);
        return metal::fma(float4(as_type<vec<bfloat, 4>>(xu.zw)), w1, acc);
    }

    static QS_DEVICE QS_FORCEINLINE float4 f4_fma8_unaligned(
        const device bfloat* x_ptr,
        float4 w0,
        float4 w1,
        float4 acc
    ) {
        const float4 x0 = float4(float(x_ptr[0]), float(x_ptr[1]), float(x_ptr[2]), float(x_ptr[3]));
        const float4 x1 = float4(float(x_ptr[4]), float(x_ptr[5]), float(x_ptr[6]), float(x_ptr[7]));
        acc = metal::fma(x0, w0, acc);
        return metal::fma(x1, w1, acc);
    }

    static QS_DEVICE QS_FORCEINLINE float q4_acc_row_al16(
        const device bfloat* x_ptr,
        float4 w0,
        float4 w1,
        float ws,
        float wb,
        float acc
    ) {
        const uint4 xu = *(const device uint4*)(x_ptr);
        const float4 x0 = float4(as_type<vec<bfloat, 4>>(xu.xy));
        const float4 x1 = float4(as_type<vec<bfloat, 4>>(xu.zw));
        float4 dp = metal::fma(x0, w0, float4(0.0f));
        dp = metal::fma(x1, w1, dp);
        const float4 xs = x0 + x1;
        const float d = (dp.x + dp.y) + (dp.z + dp.w);
        const float s_sum = (xs.x + xs.y) + (xs.z + xs.w);
        return metal::fma(d, ws, metal::fma(s_sum, wb, acc));
    }

    static QS_DEVICE QS_FORCEINLINE float q4_acc_row_unaligned(
        const device bfloat* x_ptr,
        float4 w0,
        float4 w1,
        float ws,
        float wb,
        float acc
    ) {
        const float4 x0 = float4(float(x_ptr[0]), float(x_ptr[1]), float(x_ptr[2]), float(x_ptr[3]));
        const float4 x1 = float4(float(x_ptr[4]), float(x_ptr[5]), float(x_ptr[6]), float(x_ptr[7]));
        float4 dp = metal::fma(x0, w0, float4(0.0f));
        dp = metal::fma(x1, w1, dp);
        const float4 xs = x0 + x1;
        const float d = (dp.x + dp.y) + (dp.z + dp.w);
        const float s_sum = (xs.x + xs.y) + (xs.z + xs.w);
        return metal::fma(d, ws, metal::fma(s_sum, wb, acc));
    }

    static QS_DEVICE QS_FORCEINLINE float q2_acc_row(
        const device bfloat* x_row,
        uint k,
        bool x_al16,
        half4 w0,
        half4 w1,
        half4 w2,
        half4 w3,
        float ws,
        float wb,
        float acc
    ) {
        float4 x0, x1, x2, x3;
        if (x_al16) {
            const uint4 xu0 = *(const device uint4*)(x_row + k);
            const uint4 xu1 = *(const device uint4*)(x_row + k + 8u);
            x0 = float4(as_type<vec<bfloat, 4>>(xu0.xy));
            x1 = float4(as_type<vec<bfloat, 4>>(xu0.zw));
            x2 = float4(as_type<vec<bfloat, 4>>(xu1.xy));
            x3 = float4(as_type<vec<bfloat, 4>>(xu1.zw));
        } else {
            x0 = float4(float(x_row[k +  0u]), float(x_row[k +  1u]), float(x_row[k +  2u]), float(x_row[k +  3u]));
            x1 = float4(float(x_row[k +  4u]), float(x_row[k +  5u]), float(x_row[k +  6u]), float(x_row[k +  7u]));
            x2 = float4(float(x_row[k +  8u]), float(x_row[k +  9u]), float(x_row[k + 10u]), float(x_row[k + 11u]));
            x3 = float4(float(x_row[k + 12u]), float(x_row[k + 13u]), float(x_row[k + 14u]), float(x_row[k + 15u]));
        }
        float4 dp = metal::fma(x0, float4(w0), float4(0.0f));
        dp = metal::fma(x1, float4(w1), dp);
        dp = metal::fma(x2, float4(w2), dp);
        dp = metal::fma(x3, float4(w3), dp);
        const float4 xs = (x0 + x1) + (x2 + x3);
        const float d = (dp.x + dp.y) + (dp.z + dp.w);
        const float s_sum = (xs.x + xs.y) + (xs.z + xs.w);
        return metal::fma(d, ws, metal::fma(s_sum, wb, acc));
    }
#endif
};

/// Dense BF16 NT weight loader (`W[N, K]`, `.weight` slot, `in_arity = 0`, `bf16 -> bf16`).
struct OpsBf16NtWeightLoader {
    QS_STATIC_CONSTEXPR qs_u32 kBits = 16u;
    QS_STATIC_CONSTEXPR bool kIsNt = true;

#if defined(__METAL_VERSION__)
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE const device bfloat* ptr(QS_CONST_REF(Bindings) b) {
        return reinterpret_cast<const device bfloat*>(b.qs__op_w_in);
    }
#endif
};

/// Dense BF16 NN weight loader (`W[K, N]`, `.weight` slot, `in_arity = 0`, `bf16 -> bf16`).
struct OpsBf16NnWeightLoader {
    QS_STATIC_CONSTEXPR qs_u32 kBits = 16u;
    QS_STATIC_CONSTEXPR bool kIsNt = false;

#if defined(__METAL_VERSION__)
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE const device bfloat* ptr(QS_CONST_REF(Bindings) b) {
        return reinterpret_cast<const device bfloat*>(b.qs__op_w_in);
    }
#endif
};

/// Affine Q4-G64 weight loader (`W_q[N, K/8]`, `scales[N, K/64]`, `biases[N, K/64]`).
struct OpsAffineQ4G64WeightLoader {
    QS_STATIC_CONSTEXPR qs_u32 kBits = 4u;
    QS_STATIC_CONSTEXPR bool kIsNt = true;

#if defined(__METAL_VERSION__)
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE const device uint* wq_ptr(QS_CONST_REF(Bindings) b) {
        return b.qs__op_w_q;
    }
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE const device bfloat* scales_ptr(QS_CONST_REF(Bindings) b) {
        return reinterpret_cast<const device bfloat*>(b.qs__op_w_scales);
    }
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE const device bfloat* biases_ptr(QS_CONST_REF(Bindings) b) {
        return reinterpret_cast<const device bfloat*>(b.qs__op_w_biases);
    }
#endif
};

/// Affine Q2-G64 weight loader (`W_q[N, K/16]`, `scales[N, K/64]`, `biases[N, K/64]`).
struct OpsAffineQ2G64WeightLoader {
    QS_STATIC_CONSTEXPR qs_u32 kBits = 2u;
    QS_STATIC_CONSTEXPR bool kIsNt = true;

#if defined(__METAL_VERSION__)
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE const device uint* wq_ptr(QS_CONST_REF(Bindings) b) {
        return b.qs__op_w_q;
    }
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE const device bfloat* scales_ptr(QS_CONST_REF(Bindings) b) {
        return reinterpret_cast<const device bfloat*>(b.qs__op_w_scales);
    }
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE const device bfloat* biases_ptr(QS_CONST_REF(Bindings) b) {
        return reinterpret_cast<const device bfloat*>(b.qs__op_w_biases);
    }
#endif
};

/// Plain BF16 output store epilogue (`.store` slot, `f32 -> bf16`).
struct OpsBf16MatmulStore {
#if defined(__METAL_VERSION__)
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE device bfloat* ptr(QS_CONST_REF(Bindings) b) {
        return reinterpret_cast<device bfloat*>(b.qs__op_y_out);
    }

    static QS_DEVICE QS_FORCEINLINE void reduce8_store(float acc, uint lk, device bfloat* dst) {
        acc += simd_shuffle_xor(acc, 4);
        acc += simd_shuffle_xor(acc, 2);
        acc += simd_shuffle_xor(acc, 1);
        if (lk == 0u) *dst = bfloat(acc);
    }

    static QS_DEVICE QS_FORCEINLINE void reduce4_store(float acc, uint lk, device bfloat* dst) {
        acc += simd_shuffle_xor(acc, 2);
        acc += simd_shuffle_xor(acc, 1);
        if (lk == 0u) *dst = bfloat(acc);
    }

    static QS_DEVICE QS_FORCEINLINE void f4_reduce_store(float4 acc, uint lane, device bfloat* dst) {
        const float s = simd_sum((acc.x + acc.y) + (acc.z + acc.w));
        if (lane == 0u) *dst = bfloat(s);
    }
#endif
};

} // namespace qs_hooks

namespace qs_cores {

#if defined(__METAL_VERSION__)

template <typename StoreT>
struct qs_ops_matmul_unwrap_store {
    typedef StoreT type;
};

template <typename Pro, typename Mid, typename Epi>
struct qs_ops_matmul_unwrap_store<::QsChain<Pro, Mid, Epi>> {
    typedef Epi type;
};

// ---------------------------------------------------------------------------
// 1. Base 8-lane butterfly GEMV core (`BM=1, BN=8, TG=64`):
//    Specializes cleanly on (WeightLoader::kBits, WeightLoader::kIsNt) for:
//    - (16, true)  -> `ops_bf16_gemm_nt`
//    - (16, false) -> `ops_bf16_gemm_nn`
//    - (4,  true)  -> `ops_q4_g64_gemm_bf16`
// ---------------------------------------------------------------------------
template <qs_u32 Bits, bool IsNt>
struct OpsGemvBaseImpl;

template <>
struct OpsGemvBaseImpl<16u, true> {
    template <typename ActLoader, typename WeightLoader, typename Store, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p,
        uint2 tgid,
        uint sgi,
        uint lane
    ) {
        const uint m = tgid.x;
        const uint n = tgid.y * 8u + sgi * 4u + (lane >> 3);
        const uint lk = lane & 7u;
        const uint M = p.qs__op_m_dim;
        const uint N = p.qs__op_n_dim;
        const uint K = p.qs__op_k_dim;
        if (m >= M || n >= N) return;

        const device bfloat* x_row = ActLoader::ptr(b) + size_t(m) * size_t(K);
        const device bfloat* w_row = WeightLoader::ptr(b) + size_t(n) * size_t(K);
        device bfloat* y = Store::ptr(b);

        float acc = 0.0f;
        if ((K & 7u) == 0u) {
            const bool x_al16 = (reinterpret_cast<ulong>(x_row) & 15ul) == 0ul;
            const bool w_al16 = (reinterpret_cast<ulong>(w_row) & 15ul) == 0ul;
            for (uint k = lk * 8u; k < K; k += 64u) {
                float4 w0, w1;
                if (w_al16) {
                    const uint4 wu = *(const device uint4*)(w_row + k);
                    w0 = float4(as_type<vec<bfloat, 4>>(wu.xy));
                    w1 = float4(as_type<vec<bfloat, 4>>(wu.zw));
                } else {
                    w0 = float4(float(w_row[k + 0u]), float(w_row[k + 1u]), float(w_row[k + 2u]), float(w_row[k + 3u]));
                    w1 = float4(float(w_row[k + 4u]), float(w_row[k + 5u]), float(w_row[k + 6u]), float(w_row[k + 7u]));
                }
                acc = ActLoader::acc8_bf16(x_row, k, x_al16, w0, w1, acc);
            }
        } else {
            for (uint k = lk; k < K; k += 8u) {
                acc = metal::fma(float(x_row[k]), float(w_row[k]), acc);
            }
        }
        Store::reduce8_store(acc, lk, y + size_t(m) * size_t(N) + size_t(n));
    }
};

template <>
struct OpsGemvBaseImpl<16u, false> {
    template <typename ActLoader, typename WeightLoader, typename Store, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p,
        uint2 tgid,
        uint sgi,
        uint lane
    ) {
        const uint m = tgid.x;
        const uint n = tgid.y * 8u + sgi * 4u + (lane >> 3);
        const uint lk = lane & 7u;
        const uint M = p.qs__op_m_dim;
        const uint N = p.qs__op_n_dim;
        const uint K = p.qs__op_k_dim;
        if (m >= M || n >= N) return;

        const device bfloat* x_row = ActLoader::ptr(b) + size_t(m) * size_t(K);
        const device bfloat* w = WeightLoader::ptr(b);
        device bfloat* y = Store::ptr(b);
        float acc = 0.0f;
        for (uint k = lk; k < K; k += 8u) {
            acc = metal::fma(float(x_row[k]), float(w[size_t(k) * size_t(N) + size_t(n)]), acc);
        }
        Store::reduce8_store(acc, lk, y + size_t(m) * size_t(N) + size_t(n));
    }
};

template <>
struct OpsGemvBaseImpl<4u, true> {
    template <typename ActLoader, typename WeightLoader, typename Store, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p,
        uint2 tgid,
        uint sgi,
        uint lane
    ) {
        const uint m = tgid.x;
        const uint n = tgid.y * 8u + sgi * 4u + (lane >> 3);
        const uint lk = lane & 7u;
        const uint M = p.qs__op_m_dim;
        const uint N = p.qs__op_n_dim;
        const uint K = p.qs__op_k_dim;
        if (m >= M || n >= N) return;

        const uint ng64 = K >> 6;
        const device bfloat* x_row = ActLoader::ptr(b) + size_t(m) * size_t(K);
        const device uint* w_row = WeightLoader::wq_ptr(b) + size_t(n) * size_t(K >> 3);
        const device bfloat* s_row = WeightLoader::scales_ptr(b) + size_t(n) * size_t(ng64);
        const device bfloat* b_row = WeightLoader::biases_ptr(b) + size_t(n) * size_t(ng64);
        device bfloat* y = Store::ptr(b);

        const bool x_al16 = (reinterpret_cast<ulong>(x_row) & 15ul) == 0ul;

        float acc = 0.0f;
        for (uint g = 0u; g < ng64; ++g) {
            const uint k = g * 64u + lk * 8u;
            const uint uv = w_row[g * 8u + lk];
            float4 w0, w1;
            qs_affine_u32_q4_to_f32x4x2(uv, w0, w1);

            float4 x0, x1;
            if (x_al16) {
                const uint4 xu = *(const device uint4*)(x_row + k);
                x0 = float4(as_type<vec<bfloat, 4>>(xu.xy));
                x1 = float4(as_type<vec<bfloat, 4>>(xu.zw));
            } else {
                x0 = float4(float(x_row[k + 0u]), float(x_row[k + 1u]), float(x_row[k + 2u]), float(x_row[k + 3u]));
                x1 = float4(float(x_row[k + 4u]), float(x_row[k + 5u]), float(x_row[k + 6u]), float(x_row[k + 7u]));
            }
            float4 dp = metal::fma(x0, w0, float4(0.0f));
            dp = metal::fma(x1, w1, dp);
            const float4 xs = x0 + x1;
            const float d = (dp.x + dp.y) + (dp.z + dp.w);
            const float s_sum = (xs.x + xs.y) + (xs.z + xs.w);
            const float ws = float(s_row[g]);
            const float wb = float(b_row[g]);
            acc = metal::fma(d, ws, metal::fma(s_sum, wb, acc));
        }
        Store::reduce8_store(acc, lk, y + size_t(m) * size_t(N) + size_t(n));
    }
};

// ---------------------------------------------------------------------------
// 2. Multi-row BM=8 split-half BF16 GEMV core (`BM=8, BN=8, TG=128`):
//    - IsNt == true  -> `ops_bf16_gemm_nt_bm8`
//    - IsNt == false -> `ops_bf16_gemm_nn_bm8`
// ---------------------------------------------------------------------------
template <bool IsNt>
struct OpsGemvBm8SplitImpl;

template <>
struct OpsGemvBm8SplitImpl<true> {
    template <typename ActLoader, typename WeightLoader, typename Store, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p,
        uint2 tgid,
        uint sgi,
        uint lane
    ) {
        const uint m0 = tgid.x * 8u;
        const uint n = tgid.y * 8u + sgi * 2u + (lane >> 4);
        const uint sub = lane & 15u;
        const uint row_half = sub >> 3;
        const uint lk = sub & 7u;
        const uint M = p.qs__op_m_dim;
        const uint N = p.qs__op_n_dim;
        const uint K = p.qs__op_k_dim;
        if (m0 >= M || n >= N) return;

        const uint m_len = min(8u, M - m0);
        const uint r_base = row_half * 4u;
        if (r_base >= m_len) return;
        const uint r_cnt = min(4u, m_len - r_base);
        const uint m_base = m0 + r_base;

        const device bfloat* x = ActLoader::ptr(b);
        const device bfloat* w_row = WeightLoader::ptr(b) + size_t(n) * size_t(K);
        device bfloat* y = Store::ptr(b);

        const device bfloat* x_r0 = x + size_t(m_base) * size_t(K);
        const device bfloat* x_r1 = x + size_t(m_base + ((r_cnt > 1u) ? 1u : 0u)) * size_t(K);
        const device bfloat* x_r2 = x + size_t(m_base + ((r_cnt > 2u) ? 2u : 0u)) * size_t(K);
        const device bfloat* x_r3 = x + size_t(m_base + ((r_cnt > 3u) ? 3u : 0u)) * size_t(K);

        const bool x_al16 = ((reinterpret_cast<ulong>(x) & 15ul) == 0ul) && ((K & 7u) == 0u);
        const bool w_al16 = ((reinterpret_cast<ulong>(w_row) & 15ul) == 0ul);

        float acc0 = 0.0f;
        float acc1 = 0.0f;
        float acc2 = 0.0f;
        float acc3 = 0.0f;

        for (uint k = lk * 8u; k < K; k += 64u) {
            float4 w0, w1;
            if (w_al16) {
                const uint4 wu = *(const device uint4*)(w_row + k);
                w0 = float4(as_type<vec<bfloat, 4>>(wu.xy));
                w1 = float4(as_type<vec<bfloat, 4>>(wu.zw));
            } else {
                w0 = float4(float(w_row[k + 0u]), float(w_row[k + 1u]), float(w_row[k + 2u]), float(w_row[k + 3u]));
                w1 = float4(float(w_row[k + 4u]), float(w_row[k + 5u]), float(w_row[k + 6u]), float(w_row[k + 7u]));
            }

            acc0 = ActLoader::acc8_bf16(x_r0, k, x_al16, w0, w1, acc0);
            if (r_cnt > 1u) acc1 = ActLoader::acc8_bf16(x_r1, k, x_al16, w0, w1, acc1);
            if (r_cnt > 2u) acc2 = ActLoader::acc8_bf16(x_r2, k, x_al16, w0, w1, acc2);
            if (r_cnt > 3u) acc3 = ActLoader::acc8_bf16(x_r3, k, x_al16, w0, w1, acc3);
        }

        Store::reduce8_store(acc0, lk, y + size_t(m_base + 0u) * size_t(N) + size_t(n));
        if (r_cnt > 1u) Store::reduce8_store(acc1, lk, y + size_t(m_base + 1u) * size_t(N) + size_t(n));
        if (r_cnt > 2u) Store::reduce8_store(acc2, lk, y + size_t(m_base + 2u) * size_t(N) + size_t(n));
        if (r_cnt > 3u) Store::reduce8_store(acc3, lk, y + size_t(m_base + 3u) * size_t(N) + size_t(n));
    }
};

template <>
struct OpsGemvBm8SplitImpl<false> {
    template <typename ActLoader, typename WeightLoader, typename Store, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p,
        uint2 tgid,
        uint sgi,
        uint lane
    ) {
        const uint m0 = tgid.x * 8u;
        const uint n = tgid.y * 8u + sgi * 2u + (lane >> 4);
        const uint sub = lane & 15u;
        const uint row_half = sub >> 3;
        const uint lk = sub & 7u;
        const uint M = p.qs__op_m_dim;
        const uint N = p.qs__op_n_dim;
        const uint K = p.qs__op_k_dim;
        if (m0 >= M || n >= N) return;

        const uint m_len = min(8u, M - m0);
        const uint r_base = row_half * 4u;
        if (r_base >= m_len) return;
        const uint r_cnt = min(4u, m_len - r_base);
        const uint m_base = m0 + r_base;

        const device bfloat* x = ActLoader::ptr(b);
        const device bfloat* x_r0 = x + size_t(m_base) * size_t(K);
        const device bfloat* x_r1 = x + size_t(m_base + ((r_cnt > 1u) ? 1u : 0u)) * size_t(K);
        const device bfloat* x_r2 = x + size_t(m_base + ((r_cnt > 2u) ? 2u : 0u)) * size_t(K);
        const device bfloat* x_r3 = x + size_t(m_base + ((r_cnt > 3u) ? 3u : 0u)) * size_t(K);
        const size_t stride_n = size_t(N);
        const device bfloat* w_col = WeightLoader::ptr(b) + size_t(n);
        device bfloat* y = Store::ptr(b);

        float acc0 = 0.0f;
        float acc1 = 0.0f;
        float acc2 = 0.0f;
        float acc3 = 0.0f;

        uint k = lk;
        for (; k + 24u < K; k += 32u) {
            const float wv0 = float(w_col[size_t(k +  0u) * stride_n]);
            const float wv1 = float(w_col[size_t(k +  8u) * stride_n]);
            const float wv2 = float(w_col[size_t(k + 16u) * stride_n]);
            const float wv3 = float(w_col[size_t(k + 24u) * stride_n]);

            acc0 = metal::fma(float(x_r0[k +  0u]), wv0, acc0);
            acc0 = metal::fma(float(x_r0[k +  8u]), wv1, acc0);
            acc0 = metal::fma(float(x_r0[k + 16u]), wv2, acc0);
            acc0 = metal::fma(float(x_r0[k + 24u]), wv3, acc0);
            if (r_cnt > 1u) {
                acc1 = metal::fma(float(x_r1[k +  0u]), wv0, acc1);
                acc1 = metal::fma(float(x_r1[k +  8u]), wv1, acc1);
                acc1 = metal::fma(float(x_r1[k + 16u]), wv2, acc1);
                acc1 = metal::fma(float(x_r1[k + 24u]), wv3, acc1);
            }
            if (r_cnt > 2u) {
                acc2 = metal::fma(float(x_r2[k +  0u]), wv0, acc2);
                acc2 = metal::fma(float(x_r2[k +  8u]), wv1, acc2);
                acc2 = metal::fma(float(x_r2[k + 16u]), wv2, acc2);
                acc2 = metal::fma(float(x_r2[k + 24u]), wv3, acc2);
            }
            if (r_cnt > 3u) {
                acc3 = metal::fma(float(x_r3[k +  0u]), wv0, acc3);
                acc3 = metal::fma(float(x_r3[k +  8u]), wv1, acc3);
                acc3 = metal::fma(float(x_r3[k + 16u]), wv2, acc3);
                acc3 = metal::fma(float(x_r3[k + 24u]), wv3, acc3);
            }
        }
        for (; k < K; k += 8u) {
            const float wv = float(w_col[size_t(k) * stride_n]);
            acc0 = metal::fma(float(x_r0[k]), wv, acc0);
            if (r_cnt > 1u) acc1 = metal::fma(float(x_r1[k]), wv, acc1);
            if (r_cnt > 2u) acc2 = metal::fma(float(x_r2[k]), wv, acc2);
            if (r_cnt > 3u) acc3 = metal::fma(float(x_r3[k]), wv, acc3);
        }

        Store::reduce8_store(acc0, lk, y + size_t(m_base + 0u) * stride_n + size_t(n));
        if (r_cnt > 1u) Store::reduce8_store(acc1, lk, y + size_t(m_base + 1u) * stride_n + size_t(n));
        if (r_cnt > 2u) Store::reduce8_store(acc2, lk, y + size_t(m_base + 2u) * stride_n + size_t(n));
        if (r_cnt > 3u) Store::reduce8_store(acc3, lk, y + size_t(m_base + 3u) * stride_n + size_t(n));
    }
};

// ---------------------------------------------------------------------------
// 3. High-occupancy small-N BF16 GEMV core:
//    - IsNt == true  -> `ops_bf16_gemm_nt_small_n_bm8` (BM=8, BN=1, TG=32)
//    - IsNt == false -> `ops_bf16_gemm_nn_small_n_bm8` (BM=4, BN=4, TG=128)
// ---------------------------------------------------------------------------
template <bool IsNt>
struct OpsGemvSmallNImpl;

template <>
struct OpsGemvSmallNImpl<true> {
    template <typename ActLoader, typename WeightLoader, typename Store, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p,
        uint2 tgid,
        uint,
        uint,
        uint lane
    ) {
        const uint m0 = tgid.x * 8u;
        const uint n = tgid.y;
        const uint M = p.qs__op_m_dim;
        const uint N = p.qs__op_n_dim;
        const uint K = p.qs__op_k_dim;
        if (m0 >= M || n >= N) return;

        const uint m_len = min(8u, M - m0);
        const size_t stride_k = size_t(K);
        const size_t stride_n = size_t(N);
        const device bfloat* x = ActLoader::ptr(b);
        const device bfloat* w_row = WeightLoader::ptr(b) + size_t(n) * stride_k;
        const device bfloat* x_base = x + size_t(m0) * stride_k;
        device bfloat* y_col = Store::ptr(b) + size_t(m0) * stride_n + size_t(n);

        const bool x_al16 = ((reinterpret_cast<ulong>(x) & 15ul) == 0ul) && ((K & 7u) == 0u);
        const bool w_al16 = ((reinterpret_cast<ulong>(w_row) & 15ul) == 0ul) && ((K & 7u) == 0u);
        const uint k_init = lane * 8u;

        if (x_al16 && w_al16 && m_len == 8u) {
            float4 acc0 = float4(0.0f);
            float4 acc1 = float4(0.0f);
            float4 acc2 = float4(0.0f);
            float4 acc3 = float4(0.0f);
            float4 acc4 = float4(0.0f);
            float4 acc5 = float4(0.0f);
            float4 acc6 = float4(0.0f);
            float4 acc7 = float4(0.0f);
            if (k_init < K) {
                uint4 wu = *(const device uint4*)(w_row + k_init);
                #pragma clang loop unroll_count(2)
                for (uint k = k_init; k < K; k += 256u) {
                    const float4 w0 = float4(as_type<vec<bfloat, 4>>(wu.xy));
                    const float4 w1 = float4(as_type<vec<bfloat, 4>>(wu.zw));
                    if (k + 256u < K) {
                        wu = *(const device uint4*)(w_row + k + 256u);
                    }
                    const device bfloat* xk = x_base + size_t(k);
                    acc0 = ActLoader::f4_fma8(xk + 0u * stride_k, w0, w1, acc0);
                    acc1 = ActLoader::f4_fma8(xk + 1u * stride_k, w0, w1, acc1);
                    acc2 = ActLoader::f4_fma8(xk + 2u * stride_k, w0, w1, acc2);
                    acc3 = ActLoader::f4_fma8(xk + 3u * stride_k, w0, w1, acc3);
                    acc4 = ActLoader::f4_fma8(xk + 4u * stride_k, w0, w1, acc4);
                    acc5 = ActLoader::f4_fma8(xk + 5u * stride_k, w0, w1, acc5);
                    acc6 = ActLoader::f4_fma8(xk + 6u * stride_k, w0, w1, acc6);
                    acc7 = ActLoader::f4_fma8(xk + 7u * stride_k, w0, w1, acc7);
                }
            }
            Store::f4_reduce_store(acc0, lane, y_col + 0u * stride_n);
            Store::f4_reduce_store(acc1, lane, y_col + 1u * stride_n);
            Store::f4_reduce_store(acc2, lane, y_col + 2u * stride_n);
            Store::f4_reduce_store(acc3, lane, y_col + 3u * stride_n);
            Store::f4_reduce_store(acc4, lane, y_col + 4u * stride_n);
            Store::f4_reduce_store(acc5, lane, y_col + 5u * stride_n);
            Store::f4_reduce_store(acc6, lane, y_col + 6u * stride_n);
            Store::f4_reduce_store(acc7, lane, y_col + 7u * stride_n);
            return;
        }

        if (x_al16 && w_al16 && m_len == 4u) {
            float4 acc0 = float4(0.0f);
            float4 acc1 = float4(0.0f);
            float4 acc2 = float4(0.0f);
            float4 acc3 = float4(0.0f);
            if (k_init < K) {
                uint4 wu = *(const device uint4*)(w_row + k_init);
                #pragma clang loop unroll_count(2)
                for (uint k = k_init; k < K; k += 256u) {
                    const float4 w0 = float4(as_type<vec<bfloat, 4>>(wu.xy));
                    const float4 w1 = float4(as_type<vec<bfloat, 4>>(wu.zw));
                    if (k + 256u < K) {
                        wu = *(const device uint4*)(w_row + k + 256u);
                    }
                    const device bfloat* xk = x_base + size_t(k);
                    acc0 = ActLoader::f4_fma8(xk + 0u * stride_k, w0, w1, acc0);
                    acc1 = ActLoader::f4_fma8(xk + 1u * stride_k, w0, w1, acc1);
                    acc2 = ActLoader::f4_fma8(xk + 2u * stride_k, w0, w1, acc2);
                    acc3 = ActLoader::f4_fma8(xk + 3u * stride_k, w0, w1, acc3);
                }
            }
            Store::f4_reduce_store(acc0, lane, y_col + 0u * stride_n);
            Store::f4_reduce_store(acc1, lane, y_col + 1u * stride_n);
            Store::f4_reduce_store(acc2, lane, y_col + 2u * stride_n);
            Store::f4_reduce_store(acc3, lane, y_col + 3u * stride_n);
            return;
        }

        float4 acc0 = float4(0.0f);
        float4 acc1 = float4(0.0f);
        float4 acc2 = float4(0.0f);
        float4 acc3 = float4(0.0f);
        float4 acc4 = float4(0.0f);
        float4 acc5 = float4(0.0f);
        float4 acc6 = float4(0.0f);
        float4 acc7 = float4(0.0f);

        if (x_al16 && w_al16) {
            if (k_init < K) {
                uint4 wu = *(const device uint4*)(w_row + k_init);
                for (uint k = k_init; k < K; k += 256u) {
                    const float4 w0 = float4(as_type<vec<bfloat, 4>>(wu.xy));
                    const float4 w1 = float4(as_type<vec<bfloat, 4>>(wu.zw));
                    if (k + 256u < K) {
                        wu = *(const device uint4*)(w_row + k + 256u);
                    }
                    const device bfloat* xk = x_base + size_t(k);
                    acc0 = ActLoader::f4_fma8(xk + 0u * stride_k, w0, w1, acc0);
                    if (m_len > 1u) acc1 = ActLoader::f4_fma8(xk + 1u * stride_k, w0, w1, acc1);
                    if (m_len > 2u) acc2 = ActLoader::f4_fma8(xk + 2u * stride_k, w0, w1, acc2);
                    if (m_len > 3u) acc3 = ActLoader::f4_fma8(xk + 3u * stride_k, w0, w1, acc3);
                    if (m_len > 4u) acc4 = ActLoader::f4_fma8(xk + 4u * stride_k, w0, w1, acc4);
                    if (m_len > 5u) acc5 = ActLoader::f4_fma8(xk + 5u * stride_k, w0, w1, acc5);
                    if (m_len > 6u) acc6 = ActLoader::f4_fma8(xk + 6u * stride_k, w0, w1, acc6);
                    if (m_len > 7u) acc7 = ActLoader::f4_fma8(xk + 7u * stride_k, w0, w1, acc7);
                }
            }
        } else {
            for (uint k = k_init; k < K; k += 256u) {
                const float4 w0 = float4(float(w_row[k + 0u]), float(w_row[k + 1u]), float(w_row[k + 2u]), float(w_row[k + 3u]));
                const float4 w1 = float4(float(w_row[k + 4u]), float(w_row[k + 5u]), float(w_row[k + 6u]), float(w_row[k + 7u]));
                const device bfloat* xk = x_base + size_t(k);
                acc0 = ActLoader::f4_fma8_unaligned(xk + 0u * stride_k, w0, w1, acc0);
                if (m_len > 1u) acc1 = ActLoader::f4_fma8_unaligned(xk + 1u * stride_k, w0, w1, acc1);
                if (m_len > 2u) acc2 = ActLoader::f4_fma8_unaligned(xk + 2u * stride_k, w0, w1, acc2);
                if (m_len > 3u) acc3 = ActLoader::f4_fma8_unaligned(xk + 3u * stride_k, w0, w1, acc3);
                if (m_len > 4u) acc4 = ActLoader::f4_fma8_unaligned(xk + 4u * stride_k, w0, w1, acc4);
                if (m_len > 5u) acc5 = ActLoader::f4_fma8_unaligned(xk + 5u * stride_k, w0, w1, acc5);
                if (m_len > 6u) acc6 = ActLoader::f4_fma8_unaligned(xk + 6u * stride_k, w0, w1, acc6);
                if (m_len > 7u) acc7 = ActLoader::f4_fma8_unaligned(xk + 7u * stride_k, w0, w1, acc7);
            }
        }

        Store::f4_reduce_store(acc0, lane, y_col + 0u * stride_n);
        if (m_len > 1u) Store::f4_reduce_store(acc1, lane, y_col + 1u * stride_n);
        if (m_len > 2u) Store::f4_reduce_store(acc2, lane, y_col + 2u * stride_n);
        if (m_len > 3u) Store::f4_reduce_store(acc3, lane, y_col + 3u * stride_n);
        if (m_len > 4u) Store::f4_reduce_store(acc4, lane, y_col + 4u * stride_n);
        if (m_len > 5u) Store::f4_reduce_store(acc5, lane, y_col + 5u * stride_n);
        if (m_len > 6u) Store::f4_reduce_store(acc6, lane, y_col + 6u * stride_n);
        if (m_len > 7u) Store::f4_reduce_store(acc7, lane, y_col + 7u * stride_n);
    }
};

template <>
struct OpsGemvSmallNImpl<false> {
    template <typename ActLoader, typename WeightLoader, typename Store, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p,
        QS_SHARED_PTR(qs_u8) smem,
        uint2 tgid,
        uint tid,
        uint sgi,
        uint lane
    ) {
        const uint m0 = tgid.x * 4u;
        const uint n0 = tgid.y * 4u;
        const uint M = p.qs__op_m_dim;
        const uint N = p.qs__op_n_dim;
        const uint K = p.qs__op_k_dim;
        if (m0 >= M || n0 >= N) return;

        const uint m_len = min(4u, M - m0);
        const size_t stride_k = size_t(K);
        const size_t stride_n = size_t(N);

        const device bfloat* x = ActLoader::ptr(b);
        const device bfloat* w = WeightLoader::ptr(b);
        device bfloat* y = Store::ptr(b);

        const device bfloat* x_r0 = x + size_t(m0) * stride_k;
        const device bfloat* x_r1 = x + size_t(m0 + ((m_len > 1u) ? 1u : 0u)) * stride_k;
        const device bfloat* x_r2 = x + size_t(m0 + ((m_len > 2u) ? 2u : 0u)) * stride_k;
        const device bfloat* x_r3 = x + size_t(m0 + ((m_len > 3u) ? 3u : 0u)) * stride_k;
        const device bfloat* w_col = w + size_t(n0);

        const bool n_full = (n0 + 4u <= N);
        const bool w_al8 = n_full && ((N & 3u) == 0u) && ((reinterpret_cast<ulong>(w) & 7ul) == 0ul);

        float4 acc0 = float4(0.0f);
        float4 acc1 = float4(0.0f);
        float4 acc2 = float4(0.0f);
        float4 acc3 = float4(0.0f);

        if (w_al8 && m_len == 4u) {
            if (tid < K) {
                uint2 wu = *(const device uint2*)(w_col + size_t(tid) * stride_n);
                #pragma clang loop unroll_count(2)
                for (uint k = tid; k < K; k += 128u) {
                    const float4 w4 = float4(as_type<vec<bfloat, 4>>(wu));
                    if (k + 128u < K) {
                        wu = *(const device uint2*)(w_col + size_t(k + 128u) * stride_n);
                    }
                    const float x0 = float(x_r0[k]);
                    const float x1 = float(x_r1[k]);
                    const float x2 = float(x_r2[k]);
                    const float x3 = float(x_r3[k]);
                    acc0 = metal::fma(float4(x0), w4, acc0);
                    acc1 = metal::fma(float4(x1), w4, acc1);
                    acc2 = metal::fma(float4(x2), w4, acc2);
                    acc3 = metal::fma(float4(x3), w4, acc3);
                }
            }
        } else if (w_al8) {
            if (tid < K) {
                uint2 wu = *(const device uint2*)(w_col + size_t(tid) * stride_n);
                for (uint k = tid; k < K; k += 128u) {
                    const float4 w4 = float4(as_type<vec<bfloat, 4>>(wu));
                    if (k + 128u < K) {
                        wu = *(const device uint2*)(w_col + size_t(k + 128u) * stride_n);
                    }
                    acc0 = metal::fma(float4(float(x_r0[k])), w4, acc0);
                    if (m_len > 1u) acc1 = metal::fma(float4(float(x_r1[k])), w4, acc1);
                    if (m_len > 2u) acc2 = metal::fma(float4(float(x_r2[k])), w4, acc2);
                }
            }
        } else {
            const uint n_len = min(4u, N - n0);
            for (uint k = tid; k < K; k += 128u) {
                const device bfloat* wk = w_col + size_t(k) * stride_n;
                const float4 w4 = float4(
                    float(wk[0]),
                    (n_len > 1u) ? float(wk[1]) : 0.0f,
                    (n_len > 2u) ? float(wk[2]) : 0.0f,
                    (n_len > 3u) ? float(wk[3]) : 0.0f);
                acc0 = metal::fma(float4(float(x_r0[k])), w4, acc0);
                if (m_len > 1u) acc1 = metal::fma(float4(float(x_r1[k])), w4, acc1);
                if (m_len > 2u) acc2 = metal::fma(float4(float(x_r2[k])), w4, acc2);
                if (m_len > 3u) acc3 = metal::fma(float4(float(x_r3[k])), w4, acc3);
            }
        }

        threadgroup float* sg_red = reinterpret_cast<threadgroup float*>(smem);
        {
            const float c0 = simd_sum(acc0.x);
            const float c1 = simd_sum(acc0.y);
            const float c2 = simd_sum(acc0.z);
            const float c3 = simd_sum(acc0.w);
            if (lane == 0u) {
                sg_red[sgi * 16u + 0u] = c0;
                sg_red[sgi * 16u + 1u] = c1;
                sg_red[sgi * 16u + 2u] = c2;
                sg_red[sgi * 16u + 3u] = c3;
            }
        }
        if (m_len > 1u) {
            const float c0 = simd_sum(acc1.x);
            const float c1 = simd_sum(acc1.y);
            const float c2 = simd_sum(acc1.z);
            const float c3 = simd_sum(acc1.w);
            if (lane == 0u) {
                sg_red[sgi * 16u + 4u] = c0;
                sg_red[sgi * 16u + 5u] = c1;
                sg_red[sgi * 16u + 6u] = c2;
                sg_red[sgi * 16u + 7u] = c3;
            }
        }
        if (m_len > 2u) {
            const float c0 = simd_sum(acc2.x);
            const float c1 = simd_sum(acc2.y);
            const float c2 = simd_sum(acc2.z);
            const float c3 = simd_sum(acc2.w);
            if (lane == 0u) {
                sg_red[sgi * 16u + 8u] = c0;
                sg_red[sgi * 16u + 9u] = c1;
                sg_red[sgi * 16u + 10u] = c2;
                sg_red[sgi * 16u + 11u] = c3;
            }
        }
        if (m_len > 3u) {
            const float c0 = simd_sum(acc3.x);
            const float c1 = simd_sum(acc3.y);
            const float c2 = simd_sum(acc3.z);
            const float c3 = simd_sum(acc3.w);
            if (lane == 0u) {
                sg_red[sgi * 16u + 12u] = c0;
                sg_red[sgi * 16u + 13u] = c1;
                sg_red[sgi * 16u + 14u] = c2;
                sg_red[sgi * 16u + 15u] = c3;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid < 16u) {
            const uint r = tid >> 2;
            const uint c = tid & 3u;
            if (r < m_len && (n0 + c) < N) {
                const float sum = (sg_red[0u * 16u + tid] + sg_red[1u * 16u + tid]) +
                                  (sg_red[2u * 16u + tid] + sg_red[3u * 16u + tid]);
                y[size_t(m0 + r) * stride_n + size_t(n0 + c)] = bfloat(sum);
            }
        }
    }
};

// ---------------------------------------------------------------------------
// 4. Multi-row BM=4 affine quantized GEMV core:
//    - Bits == 4 -> `ops_q4_g64_gemm_bm4_bf16` (BM=4, BN=4, TG=32)
//    - Bits == 2 -> `ops_q2_g64_gemm_bm4_bf16` (BM=4, BN=32, TG=128)
// ---------------------------------------------------------------------------
template <qs_u32 Bits>
struct OpsQuantGemvBm4Impl;

template <>
struct OpsQuantGemvBm4Impl<4u> {
    template <typename ActLoader, typename WeightLoader, typename Store, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p,
        uint2 tgid,
        uint,
        uint lane
    ) {
        const uint m0 = tgid.x * 4u;
        const uint n = tgid.y * 4u + (lane >> 3);
        const uint lk = lane & 7u;
        const uint M = p.qs__op_m_dim;
        const uint N = p.qs__op_n_dim;
        const uint K = p.qs__op_k_dim;
        if (m0 >= M || n >= N) return;

        const uint m_len = min(4u, M - m0);
        const uint ng64 = K >> 6;
        const size_t stride_k = size_t(K);
        const device bfloat* x = ActLoader::ptr(b);
        const device uint* w_ptr = WeightLoader::wq_ptr(b) + size_t(n) * size_t(K >> 3) + size_t(lk);
        const device bfloat* s_row = WeightLoader::scales_ptr(b) + size_t(n) * size_t(ng64);
        const device bfloat* b_row = WeightLoader::biases_ptr(b) + size_t(n) * size_t(ng64);
        const device bfloat* x_base = x + size_t(m0) * stride_k + size_t(lk) * 8u;

        const bool x_al16 = ((reinterpret_cast<ulong>(x) & 15ul) == 0ul) && ((K & 7u) == 0u);

        float acc0 = 0.0f;
        float acc1 = 0.0f;
        float acc2 = 0.0f;
        float acc3 = 0.0f;

        if (x_al16 && m_len == 4u) {
            if (ng64 > 0u) {
                uint uv = w_ptr[0];
                float ws = float(s_row[0]);
                float wb = float(b_row[0]);
                const uint ng_m1 = ng64 - 1u;
                #pragma clang loop unroll_count(2)
                for (uint g = 0u; g < ng_m1; ++g) {
                    float4 w0, w1;
                    qs_affine_u32_q4_to_f32x4x2(uv, w0, w1);
                    const float cur_ws = ws;
                    const float cur_wb = wb;

                    uv = w_ptr[size_t(g + 1u) * 8u];
                    ws = float(s_row[g + 1u]);
                    wb = float(b_row[g + 1u]);

                    const device bfloat* x_g = x_base + size_t(g) * 64u;
                    acc0 = ActLoader::q4_acc_row_al16(x_g + 0u * stride_k, w0, w1, cur_ws, cur_wb, acc0);
                    acc1 = ActLoader::q4_acc_row_al16(x_g + 1u * stride_k, w0, w1, cur_ws, cur_wb, acc1);
                    acc2 = ActLoader::q4_acc_row_al16(x_g + 2u * stride_k, w0, w1, cur_ws, cur_wb, acc2);
                    acc3 = ActLoader::q4_acc_row_al16(x_g + 3u * stride_k, w0, w1, cur_ws, cur_wb, acc3);
                }
                {
                    float4 w0, w1;
                    qs_affine_u32_q4_to_f32x4x2(uv, w0, w1);
                    const device bfloat* x_g = x_base + size_t(ng_m1) * 64u;
                    acc0 = ActLoader::q4_acc_row_al16(x_g + 0u * stride_k, w0, w1, ws, wb, acc0);
                    acc1 = ActLoader::q4_acc_row_al16(x_g + 1u * stride_k, w0, w1, ws, wb, acc1);
                    acc2 = ActLoader::q4_acc_row_al16(x_g + 2u * stride_k, w0, w1, ws, wb, acc2);
                    acc3 = ActLoader::q4_acc_row_al16(x_g + 3u * stride_k, w0, w1, ws, wb, acc3);
                }
            }
        } else if (x_al16) {
            if (ng64 > 0u) {
                uint uv = w_ptr[0];
                float ws = float(s_row[0]);
                float wb = float(b_row[0]);
                const uint ng_m1 = ng64 - 1u;
                #pragma clang loop unroll_count(2)
                for (uint g = 0u; g < ng_m1; ++g) {
                    float4 w0, w1;
                    qs_affine_u32_q4_to_f32x4x2(uv, w0, w1);
                    const float cur_ws = ws;
                    const float cur_wb = wb;

                    uv = w_ptr[size_t(g + 1u) * 8u];
                    ws = float(s_row[g + 1u]);
                    wb = float(b_row[g + 1u]);

                    const device bfloat* x_g = x_base + size_t(g) * 64u;
                    acc0 = ActLoader::q4_acc_row_al16(x_g + 0u * stride_k, w0, w1, cur_ws, cur_wb, acc0);
                    if (m_len > 1u) acc1 = ActLoader::q4_acc_row_al16(x_g + 1u * stride_k, w0, w1, cur_ws, cur_wb, acc1);
                    if (m_len > 2u) acc2 = ActLoader::q4_acc_row_al16(x_g + 2u * stride_k, w0, w1, cur_ws, cur_wb, acc2);
                }
                {
                    float4 w0, w1;
                    qs_affine_u32_q4_to_f32x4x2(uv, w0, w1);
                    const device bfloat* x_g = x_base + size_t(ng_m1) * 64u;
                    acc0 = ActLoader::q4_acc_row_al16(x_g + 0u * stride_k, w0, w1, ws, wb, acc0);
                    if (m_len > 1u) acc1 = ActLoader::q4_acc_row_al16(x_g + 1u * stride_k, w0, w1, ws, wb, acc1);
                    if (m_len > 2u) acc2 = ActLoader::q4_acc_row_al16(x_g + 2u * stride_k, w0, w1, ws, wb, acc2);
                }
            }
        } else {
            for (uint g = 0u; g < ng64; ++g) {
                const uint uv = w_ptr[size_t(g) * 8u];
                float4 w0, w1;
                qs_affine_u32_q4_to_f32x4x2(uv, w0, w1);
                const float ws = float(s_row[g]);
                const float wb = float(b_row[g]);

                const device bfloat* x_g = x_base + size_t(g) * 64u;
                acc0 = ActLoader::q4_acc_row_unaligned(x_g + 0u * stride_k, w0, w1, ws, wb, acc0);
                if (m_len > 1u) acc1 = ActLoader::q4_acc_row_unaligned(x_g + 1u * stride_k, w0, w1, ws, wb, acc1);
                if (m_len > 2u) acc2 = ActLoader::q4_acc_row_unaligned(x_g + 2u * stride_k, w0, w1, ws, wb, acc2);
                if (m_len > 3u) acc3 = ActLoader::q4_acc_row_unaligned(x_g + 3u * stride_k, w0, w1, ws, wb, acc3);
            }
        }

        const size_t stride_n = size_t(N);
        device bfloat* y_col = Store::ptr(b) + size_t(m0) * stride_n + size_t(n);
        Store::reduce8_store(acc0, lk, y_col + 0u * stride_n);
        if (m_len > 1u) Store::reduce8_store(acc1, lk, y_col + 1u * stride_n);
        if (m_len > 2u) Store::reduce8_store(acc2, lk, y_col + 2u * stride_n);
        if (m_len > 3u) Store::reduce8_store(acc3, lk, y_col + 3u * stride_n);
    }
};

template <>
struct OpsQuantGemvBm4Impl<2u> {
    template <typename ActLoader, typename WeightLoader, typename Store, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p,
        uint2 tgid,
        uint sgi,
        uint lane
    ) {
        const uint m0 = tgid.x * 4u;
        const uint n = tgid.y * 32u + sgi * 8u + (lane >> 2);
        const uint lk = lane & 3u;
        const uint M = p.qs__op_m_dim;
        const uint N = p.qs__op_n_dim;
        const uint K = p.qs__op_k_dim;
        if (m0 >= M || n >= N) return;

        const uint r_cnt = min(4u, M - m0);
        const uint ng64 = K >> 6;
        const device bfloat* x = ActLoader::ptr(b);
        const device uint* w_row = WeightLoader::wq_ptr(b) + size_t(n) * size_t(K >> 4);
        const device bfloat* s_row = WeightLoader::scales_ptr(b) + size_t(n) * size_t(ng64);
        const device bfloat* b_row = WeightLoader::biases_ptr(b) + size_t(n) * size_t(ng64);
        device bfloat* y = Store::ptr(b);

        const device bfloat* x_r0 = x + size_t(m0) * size_t(K);
        const device bfloat* x_r1 = x + size_t(m0 + ((r_cnt > 1u) ? 1u : 0u)) * size_t(K);
        const device bfloat* x_r2 = x + size_t(m0 + ((r_cnt > 2u) ? 2u : 0u)) * size_t(K);
        const device bfloat* x_r3 = x + size_t(m0 + ((r_cnt > 3u) ? 3u : 0u)) * size_t(K);

        const bool x_al16 = ((reinterpret_cast<ulong>(x) & 15ul) == 0ul) && ((K & 7u) == 0u);

        float acc0 = 0.0f;
        float acc1 = 0.0f;
        float acc2 = 0.0f;
        float acc3 = 0.0f;

        for (uint g = 0u; g < ng64; ++g) {
            const uint k = g * 64u + lk * 16u;
            const uint uv = w_row[g * 4u + lk];
            half4 w0, w1, w2, w3;
            qs_affine_u32_q2_to_half4x4(uv, w0, w1, w2, w3);
            const float ws = float(s_row[g]);
            const float wb = float(b_row[g]);

            acc0 = ActLoader::q2_acc_row(x_r0, k, x_al16, w0, w1, w2, w3, ws, wb, acc0);
            if (r_cnt > 1u) acc1 = ActLoader::q2_acc_row(x_r1, k, x_al16, w0, w1, w2, w3, ws, wb, acc1);
            if (r_cnt > 2u) acc2 = ActLoader::q2_acc_row(x_r2, k, x_al16, w0, w1, w2, w3, ws, wb, acc2);
            if (r_cnt > 3u) acc3 = ActLoader::q2_acc_row(x_r3, k, x_al16, w0, w1, w2, w3, ws, wb, acc3);
        }

        Store::reduce4_store(acc0, lk, y + size_t(m0 + 0u) * size_t(N) + size_t(n));
        if (r_cnt > 1u) Store::reduce4_store(acc1, lk, y + size_t(m0 + 1u) * size_t(N) + size_t(n));
        if (r_cnt > 2u) Store::reduce4_store(acc2, lk, y + size_t(m0 + 2u) * size_t(N) + size_t(n));
        if (r_cnt > 3u) Store::reduce4_store(acc3, lk, y + size_t(m0 + 3u) * size_t(N) + size_t(n));
    }
};

// ---------------------------------------------------------------------------
// 5. Multi-row BM=8 affine quantized GEMV core:
//    - Bits == 4 -> `ops_q4_g64_gemm_bm8_bf16` (BM=8, BN=4, TG=32)
//    - Bits == 2 -> `ops_q2_g64_gemm_bm8_bf16` (BM=8, BN=16, TG=128)
// ---------------------------------------------------------------------------
template <qs_u32 Bits>
struct OpsQuantGemvBm8Impl;

template <>
struct OpsQuantGemvBm8Impl<4u> {
    template <typename ActLoader, typename WeightLoader, typename Store, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p,
        uint2 tgid,
        uint,
        uint lane
    ) {
        const uint m0 = tgid.x * 8u;
        const uint n = tgid.y * 4u + (lane >> 3);
        const uint lk = lane & 7u;
        const uint M = p.qs__op_m_dim;
        const uint N = p.qs__op_n_dim;
        const uint K = p.qs__op_k_dim;
        if (m0 >= M || n >= N) return;

        const uint m_len = min(8u, M - m0);
        const uint ng64 = K >> 6;
        const size_t stride_k = size_t(K);
        const device bfloat* x = ActLoader::ptr(b);
        const device uint* w_ptr = WeightLoader::wq_ptr(b) + size_t(n) * size_t(K >> 3) + size_t(lk);
        const device bfloat* s_row = WeightLoader::scales_ptr(b) + size_t(n) * size_t(ng64);
        const device bfloat* b_row = WeightLoader::biases_ptr(b) + size_t(n) * size_t(ng64);
        const device bfloat* x_base = x + size_t(m0) * stride_k + size_t(lk) * 8u;

        const bool x_al16 = ((reinterpret_cast<ulong>(x) & 15ul) == 0ul) && ((K & 7u) == 0u);

        float acc0 = 0.0f;
        float acc1 = 0.0f;
        float acc2 = 0.0f;
        float acc3 = 0.0f;
        float acc4 = 0.0f;
        float acc5 = 0.0f;
        float acc6 = 0.0f;
        float acc7 = 0.0f;

        if (x_al16 && m_len == 8u) {
            if (ng64 > 0u) {
                uint uv = w_ptr[0];
                float ws = float(s_row[0]);
                float wb = float(b_row[0]);
                const uint ng_m1 = ng64 - 1u;
                #pragma clang loop unroll_count(2)
                for (uint g = 0u; g < ng_m1; ++g) {
                    float4 w0, w1;
                    qs_affine_u32_q4_to_f32x4x2(uv, w0, w1);
                    const float cur_ws = ws;
                    const float cur_wb = wb;

                    uv = w_ptr[size_t(g + 1u) * 8u];
                    ws = float(s_row[g + 1u]);
                    wb = float(b_row[g + 1u]);

                    const device bfloat* x_g = x_base + size_t(g) * 64u;
                    acc0 = ActLoader::q4_acc_row_al16(x_g + 0u * stride_k, w0, w1, cur_ws, cur_wb, acc0);
                    acc1 = ActLoader::q4_acc_row_al16(x_g + 1u * stride_k, w0, w1, cur_ws, cur_wb, acc1);
                    acc2 = ActLoader::q4_acc_row_al16(x_g + 2u * stride_k, w0, w1, cur_ws, cur_wb, acc2);
                    acc3 = ActLoader::q4_acc_row_al16(x_g + 3u * stride_k, w0, w1, cur_ws, cur_wb, acc3);
                    acc4 = ActLoader::q4_acc_row_al16(x_g + 4u * stride_k, w0, w1, cur_ws, cur_wb, acc4);
                    acc5 = ActLoader::q4_acc_row_al16(x_g + 5u * stride_k, w0, w1, cur_ws, cur_wb, acc5);
                    acc6 = ActLoader::q4_acc_row_al16(x_g + 6u * stride_k, w0, w1, cur_ws, cur_wb, acc6);
                    acc7 = ActLoader::q4_acc_row_al16(x_g + 7u * stride_k, w0, w1, cur_ws, cur_wb, acc7);
                }
                {
                    float4 w0, w1;
                    qs_affine_u32_q4_to_f32x4x2(uv, w0, w1);
                    const device bfloat* x_g = x_base + size_t(ng_m1) * 64u;
                    acc0 = ActLoader::q4_acc_row_al16(x_g + 0u * stride_k, w0, w1, ws, wb, acc0);
                    acc1 = ActLoader::q4_acc_row_al16(x_g + 1u * stride_k, w0, w1, ws, wb, acc1);
                    acc2 = ActLoader::q4_acc_row_al16(x_g + 2u * stride_k, w0, w1, ws, wb, acc2);
                    acc3 = ActLoader::q4_acc_row_al16(x_g + 3u * stride_k, w0, w1, ws, wb, acc3);
                    acc4 = ActLoader::q4_acc_row_al16(x_g + 4u * stride_k, w0, w1, ws, wb, acc4);
                    acc5 = ActLoader::q4_acc_row_al16(x_g + 5u * stride_k, w0, w1, ws, wb, acc5);
                    acc6 = ActLoader::q4_acc_row_al16(x_g + 6u * stride_k, w0, w1, ws, wb, acc6);
                    acc7 = ActLoader::q4_acc_row_al16(x_g + 7u * stride_k, w0, w1, ws, wb, acc7);
                }
            }
        } else if (x_al16) {
            if (ng64 > 0u) {
                uint uv = w_ptr[0];
                float ws = float(s_row[0]);
                float wb = float(b_row[0]);
                const uint ng_m1 = ng64 - 1u;
                #pragma clang loop unroll_count(2)
                for (uint g = 0u; g < ng_m1; ++g) {
                    float4 w0, w1;
                    qs_affine_u32_q4_to_f32x4x2(uv, w0, w1);
                    const float cur_ws = ws;
                    const float cur_wb = wb;

                    uv = w_ptr[size_t(g + 1u) * 8u];
                    ws = float(s_row[g + 1u]);
                    wb = float(b_row[g + 1u]);

                    const device bfloat* x_g = x_base + size_t(g) * 64u;
                    acc0 = ActLoader::q4_acc_row_al16(x_g + 0u * stride_k, w0, w1, cur_ws, cur_wb, acc0);
                    if (m_len > 1u) acc1 = ActLoader::q4_acc_row_al16(x_g + 1u * stride_k, w0, w1, cur_ws, cur_wb, acc1);
                    if (m_len > 2u) acc2 = ActLoader::q4_acc_row_al16(x_g + 2u * stride_k, w0, w1, cur_ws, cur_wb, acc2);
                    if (m_len > 3u) acc3 = ActLoader::q4_acc_row_al16(x_g + 3u * stride_k, w0, w1, cur_ws, cur_wb, acc3);
                    if (m_len > 4u) acc4 = ActLoader::q4_acc_row_al16(x_g + 4u * stride_k, w0, w1, cur_ws, cur_wb, acc4);
                    if (m_len > 5u) acc5 = ActLoader::q4_acc_row_al16(x_g + 5u * stride_k, w0, w1, cur_ws, cur_wb, acc5);
                    if (m_len > 6u) acc6 = ActLoader::q4_acc_row_al16(x_g + 6u * stride_k, w0, w1, cur_ws, cur_wb, acc6);
                }
                {
                    float4 w0, w1;
                    qs_affine_u32_q4_to_f32x4x2(uv, w0, w1);
                    const device bfloat* x_g = x_base + size_t(ng_m1) * 64u;
                    acc0 = ActLoader::q4_acc_row_al16(x_g + 0u * stride_k, w0, w1, ws, wb, acc0);
                    if (m_len > 1u) acc1 = ActLoader::q4_acc_row_al16(x_g + 1u * stride_k, w0, w1, ws, wb, acc1);
                    if (m_len > 2u) acc2 = ActLoader::q4_acc_row_al16(x_g + 2u * stride_k, w0, w1, ws, wb, acc2);
                    if (m_len > 3u) acc3 = ActLoader::q4_acc_row_al16(x_g + 3u * stride_k, w0, w1, ws, wb, acc3);
                    if (m_len > 4u) acc4 = ActLoader::q4_acc_row_al16(x_g + 4u * stride_k, w0, w1, ws, wb, acc4);
                    if (m_len > 5u) acc5 = ActLoader::q4_acc_row_al16(x_g + 5u * stride_k, w0, w1, ws, wb, acc5);
                    if (m_len > 6u) acc6 = ActLoader::q4_acc_row_al16(x_g + 6u * stride_k, w0, w1, ws, wb, acc6);
                }
            }
        } else {
            for (uint g = 0u; g < ng64; ++g) {
                const uint uv = w_ptr[size_t(g) * 8u];
                float4 w0, w1;
                qs_affine_u32_q4_to_f32x4x2(uv, w0, w1);
                const float ws = float(s_row[g]);
                const float wb = float(b_row[g]);

                const device bfloat* x_g = x_base + size_t(g) * 64u;
                acc0 = ActLoader::q4_acc_row_unaligned(x_g + 0u * stride_k, w0, w1, ws, wb, acc0);
                if (m_len > 1u) acc1 = ActLoader::q4_acc_row_unaligned(x_g + 1u * stride_k, w0, w1, ws, wb, acc1);
                if (m_len > 2u) acc2 = ActLoader::q4_acc_row_unaligned(x_g + 2u * stride_k, w0, w1, ws, wb, acc2);
                if (m_len > 3u) acc3 = ActLoader::q4_acc_row_unaligned(x_g + 3u * stride_k, w0, w1, ws, wb, acc3);
                if (m_len > 4u) acc4 = ActLoader::q4_acc_row_unaligned(x_g + 4u * stride_k, w0, w1, ws, wb, acc4);
                if (m_len > 5u) acc5 = ActLoader::q4_acc_row_unaligned(x_g + 5u * stride_k, w0, w1, ws, wb, acc5);
                if (m_len > 6u) acc6 = ActLoader::q4_acc_row_unaligned(x_g + 6u * stride_k, w0, w1, ws, wb, acc6);
                if (m_len > 7u) acc7 = ActLoader::q4_acc_row_unaligned(x_g + 7u * stride_k, w0, w1, ws, wb, acc7);
            }
        }

        const size_t stride_n = size_t(N);
        device bfloat* y_col = Store::ptr(b) + size_t(m0) * stride_n + size_t(n);
        Store::reduce8_store(acc0, lk, y_col + 0u * stride_n);
        if (m_len > 1u) Store::reduce8_store(acc1, lk, y_col + 1u * stride_n);
        if (m_len > 2u) Store::reduce8_store(acc2, lk, y_col + 2u * stride_n);
        if (m_len > 3u) Store::reduce8_store(acc3, lk, y_col + 3u * stride_n);
        if (m_len > 4u) Store::reduce8_store(acc4, lk, y_col + 4u * stride_n);
        if (m_len > 5u) Store::reduce8_store(acc5, lk, y_col + 5u * stride_n);
        if (m_len > 6u) Store::reduce8_store(acc6, lk, y_col + 6u * stride_n);
        if (m_len > 7u) Store::reduce8_store(acc7, lk, y_col + 7u * stride_n);
    }
};

template <>
struct OpsQuantGemvBm8Impl<2u> {
    template <typename ActLoader, typename WeightLoader, typename Store, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p,
        uint2 tgid,
        uint sgi,
        uint lane
    ) {
        const uint m0 = tgid.x * 8u;
        const uint n = tgid.y * 16u + sgi * 4u + (lane >> 3);
        const uint sub = lane & 7u;
        const uint row_half = sub >> 2;
        const uint lk = sub & 3u;
        const uint M = p.qs__op_m_dim;
        const uint N = p.qs__op_n_dim;
        const uint K = p.qs__op_k_dim;
        if (m0 >= M || n >= N) return;

        const uint m_len = min(8u, M - m0);
        const uint r_base = row_half * 4u;
        if (r_base >= m_len) return;
        const uint r_cnt = min(4u, m_len - r_base);
        const uint m_base = m0 + r_base;

        const uint ng64 = K >> 6;
        const device bfloat* x = ActLoader::ptr(b);
        const device uint* w_row = WeightLoader::wq_ptr(b) + size_t(n) * size_t(K >> 4);
        const device bfloat* s_row = WeightLoader::scales_ptr(b) + size_t(n) * size_t(ng64);
        const device bfloat* b_row = WeightLoader::biases_ptr(b) + size_t(n) * size_t(ng64);
        device bfloat* y = Store::ptr(b);

        const device bfloat* x_r0 = x + size_t(m_base) * size_t(K);
        const device bfloat* x_r1 = x + size_t(m_base + ((r_cnt > 1u) ? 1u : 0u)) * size_t(K);
        const device bfloat* x_r2 = x + size_t(m_base + ((r_cnt > 2u) ? 2u : 0u)) * size_t(K);
        const device bfloat* x_r3 = x + size_t(m_base + ((r_cnt > 3u) ? 3u : 0u)) * size_t(K);

        const bool x_al16 = ((reinterpret_cast<ulong>(x) & 15ul) == 0ul) && ((K & 7u) == 0u);

        float acc0 = 0.0f;
        float acc1 = 0.0f;
        float acc2 = 0.0f;
        float acc3 = 0.0f;

        for (uint g = 0u; g < ng64; ++g) {
            const uint k = g * 64u + lk * 16u;
            const uint uv = w_row[g * 4u + lk];
            half4 w0, w1, w2, w3;
            qs_affine_u32_q2_to_half4x4(uv, w0, w1, w2, w3);
            const float ws = float(s_row[g]);
            const float wb = float(b_row[g]);

            acc0 = ActLoader::q2_acc_row(x_r0, k, x_al16, w0, w1, w2, w3, ws, wb, acc0);
            if (r_cnt > 1u) acc1 = ActLoader::q2_acc_row(x_r1, k, x_al16, w0, w1, w2, w3, ws, wb, acc1);
            if (r_cnt > 2u) acc2 = ActLoader::q2_acc_row(x_r2, k, x_al16, w0, w1, w2, w3, ws, wb, acc2);
            if (r_cnt > 3u) acc3 = ActLoader::q2_acc_row(x_r3, k, x_al16, w0, w1, w2, w3, ws, wb, acc3);
        }

        Store::reduce4_store(acc0, lk, y + size_t(m_base + 0u) * size_t(N) + size_t(n));
        if (r_cnt > 1u) Store::reduce4_store(acc1, lk, y + size_t(m_base + 1u) * size_t(N) + size_t(n));
        if (r_cnt > 2u) Store::reduce4_store(acc2, lk, y + size_t(m_base + 2u) * size_t(N) + size_t(n));
        if (r_cnt > 3u) Store::reduce4_store(acc3, lk, y + size_t(m_base + 3u) * size_t(N) + size_t(n));
    }
};

#endif // defined(__METAL_VERSION__)

/// Composable 8-lane deterministic GEMV core (`BM=1, BN=8, TG=64`).
struct OpsGemvBaseCore {
    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p
        QS_METAL_ATTRS
    ) {
#if defined(__METAL_VERSION__)
        typedef typename Binding::act_t ActLoader;
        typedef typename Binding::weight_t WeightLoader;
        typedef typename qs_ops_matmul_unwrap_store<typename Binding::store_t>::type Store;
        OpsGemvBaseImpl<WeightLoader::kBits, WeightLoader::kIsNt>::template run<ActLoader, WeightLoader, Store>(
            b, p, uint2(QS_BLOCK_IDX_X(), QS_BLOCK_IDX_Y()), QS_HW_WARP_ID(), QS_HW_LANE_ID()
        );
#else
        (void)b;
        (void)p;
#endif
    }
};

/// Composable BM=8 split-row BF16 GEMV core (`BM=8, BN=8, TG=128`).
struct OpsGemvBm8SplitCore {
    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p
        QS_METAL_ATTRS
    ) {
#if defined(__METAL_VERSION__)
        typedef typename Binding::act_t ActLoader;
        typedef typename Binding::weight_t WeightLoader;
        typedef typename qs_ops_matmul_unwrap_store<typename Binding::store_t>::type Store;
        OpsGemvBm8SplitImpl<WeightLoader::kIsNt>::template run<ActLoader, WeightLoader, Store>(
            b, p, uint2(QS_BLOCK_IDX_X(), QS_BLOCK_IDX_Y()), QS_HW_WARP_ID(), QS_HW_LANE_ID()
        );
#else
        (void)b;
        (void)p;
#endif
    }
};

/// Composable small-N high-occupancy BF16 NT GEMV core (`BM=8, BN=1, TG=32`, 0 B smem).
struct OpsGemvSmallNtCore {
    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p
        QS_METAL_ATTRS
    ) {
#if defined(__METAL_VERSION__)
        typedef typename Binding::act_t ActLoader;
        typedef typename Binding::weight_t WeightLoader;
        typedef typename qs_ops_matmul_unwrap_store<typename Binding::store_t>::type Store;
        OpsGemvSmallNImpl<true>::template run<ActLoader, WeightLoader, Store>(
            b, p, uint2(QS_BLOCK_IDX_X(), QS_BLOCK_IDX_Y()), QS_THREAD_IDX_FLAT(), QS_HW_WARP_ID(), QS_HW_LANE_ID()
        );
#else
        (void)b;
        (void)p;
#endif
    }
};

/// Composable small-N high-occupancy BF16 NN GEMV core (`BM=4, BN=4, TG=128`, 256 B smem).
struct OpsGemvSmallNnCore {
    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p,
        QS_SHARED_PTR(qs_u8) smem
        QS_METAL_ATTRS
    ) {
#if defined(__METAL_VERSION__)
        typedef typename Binding::act_t ActLoader;
        typedef typename Binding::weight_t WeightLoader;
        typedef typename qs_ops_matmul_unwrap_store<typename Binding::store_t>::type Store;
        OpsGemvSmallNImpl<false>::template run<ActLoader, WeightLoader, Store>(
            b, p, smem, uint2(QS_BLOCK_IDX_X(), QS_BLOCK_IDX_Y()), QS_THREAD_IDX_FLAT(), QS_HW_WARP_ID(), QS_HW_LANE_ID()
        );
#else
        (void)b;
        (void)p;
        (void)smem;
#endif
    }
};

/// Composable vectorized N==1 BF16 GEMV core (`TG=256`, 8 simdgroups per row, 32 B smem).
struct OpsBf16GemvN1Core {
    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p,
        QS_SHARED_PTR(qs_u8) smem
        QS_METAL_ATTRS
    ) {
#if defined(__METAL_VERSION__)
        typedef typename Binding::act_t ActLoader;
        typedef typename Binding::weight_t WeightLoader;
        typedef typename qs_ops_matmul_unwrap_store<typename Binding::store_t>::type Store;

        const uint m = QS_BLOCK_IDX_X();
        const uint tid = QS_THREAD_IDX_FLAT();
        const uint lane = QS_HW_LANE_ID();
        const uint sgi = QS_HW_WARP_ID();
        const uint M = p.qs__op_m_dim;
        const uint K = p.qs__op_k_dim;
        if (m >= M) return;

        const device bfloat* x_row = ActLoader::ptr(b) + size_t(m) * size_t(K);
        const device bfloat* w = WeightLoader::ptr(b);
        device bfloat* y = Store::ptr(b);

        threadgroup float* sg_sums = reinterpret_cast<threadgroup float*>(smem);
        float acc = 0.0f;
        const bool vec8 = ((K & 7u) == 0u) &&
                          ((reinterpret_cast<ulong>(x_row) & 15ul) == 0ul) &&
                          ((reinterpret_cast<ulong>(w) & 15ul) == 0ul);
        if (vec8) {
            for (uint k = tid * 8u; k < K; k += 2048u) {
                const uint4 xu = *(const device uint4*)(x_row + k);
                const uint4 wu = *(const device uint4*)(w + k);
                const float4 x0 = float4(as_type<vec<bfloat, 4>>(xu.xy));
                const float4 x1 = float4(as_type<vec<bfloat, 4>>(xu.zw));
                const float4 w0 = float4(as_type<vec<bfloat, 4>>(wu.xy));
                const float4 w1 = float4(as_type<vec<bfloat, 4>>(wu.zw));
                float4 dp = x0 * w0;
                dp = metal::fma(x1, w1, dp);
                acc += (dp.x + dp.y) + (dp.z + dp.w);
            }
        } else {
            for (uint k = tid; k < K; k += 256u) {
                acc = metal::fma(float(x_row[k]), float(w[k]), acc);
            }
        }
        const float sg = simd_sum(acc);
        if (lane == 0u) sg_sums[sgi] = sg;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            float total = 0.0f;
            for (uint s = 0u; s < 8u; ++s) total += sg_sums[s];
            y[m] = bfloat(total);
        }
#else
        (void)b;
        (void)p;
        (void)smem;
#endif
    }
};

/// Composable BM=4 single-dequant affine quantized GEMV core (Q4-G64 and Q2-G64).
struct OpsQuantGemvBm4Core {
    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p
        QS_METAL_ATTRS
    ) {
#if defined(__METAL_VERSION__)
        typedef typename Binding::act_t ActLoader;
        typedef typename Binding::weight_t WeightLoader;
        typedef typename qs_ops_matmul_unwrap_store<typename Binding::store_t>::type Store;
        OpsQuantGemvBm4Impl<WeightLoader::kBits>::template run<ActLoader, WeightLoader, Store>(
            b, p, uint2(QS_BLOCK_IDX_X(), QS_BLOCK_IDX_Y()), QS_HW_WARP_ID(), QS_HW_LANE_ID()
        );
#else
        (void)b;
        (void)p;
#endif
    }
};

/// Composable BM=8 single-dequant affine quantized GEMV core (Q4-G64 and Q2-G64).
struct OpsQuantGemvBm8Core {
    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p
        QS_METAL_ATTRS
    ) {
#if defined(__METAL_VERSION__)
        typedef typename Binding::act_t ActLoader;
        typedef typename Binding::weight_t WeightLoader;
        typedef typename qs_ops_matmul_unwrap_store<typename Binding::store_t>::type Store;
        OpsQuantGemvBm8Impl<WeightLoader::kBits>::template run<ActLoader, WeightLoader, Store>(
            b, p, uint2(QS_BLOCK_IDX_X(), QS_BLOCK_IDX_Y()), QS_HW_WARP_ID(), QS_HW_LANE_ID()
        );
#else
        (void)b;
        (void)p;
#endif
    }
};

/// Composable portable tiled BF16 NN GemvCore (`BM=32, BN=32, BK=32, NSG=4`, `simdgroup_float8x8`, 9216 B smem).
struct OpsBf16TiledNnMatmulCore {
    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p,
        QS_SHARED_PTR(qs_u8) smem
        QS_METAL_ATTRS
    ) {
#if defined(__METAL_VERSION__)
        typedef typename Binding::act_t ActLoader;
        typedef typename Binding::weight_t WeightLoader;
        typedef typename qs_ops_matmul_unwrap_store<typename Binding::store_t>::type Store;

        const uint M = p.qs__op_m_dim;
        const uint N = p.qs__op_n_dim;
        const uint K = p.qs__op_k_dim;
        const uint m0 = QS_BLOCK_IDX_X() * 32u;
        const uint n0 = QS_BLOCK_IDX_Y() * 32u;
        if (m0 >= M || n0 >= N) return;

        const uint tid = QS_THREAD_IDX_FLAT();
        const uint sgi = QS_HW_WARP_ID();

        threadgroup float* smA = reinterpret_cast<threadgroup float*>(smem);
        threadgroup float* smB = smA + 32u * 36u;

        const device bfloat* x = ActLoader::ptr(b);
        const device bfloat* w = WeightLoader::ptr(b);
        device bfloat* y = Store::ptr(b);

        const uint sgr = sgi >> 1;
        const uint sgc = sgi & 1u;

        simdgroup_float8x8 acc[2][2];
        #pragma clang loop unroll(full)
        for (uint r = 0u; r < 2u; ++r) {
            #pragma clang loop unroll(full)
            for (uint c = 0u; c < 2u; ++c) {
                acc[r][c] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            }
        }

        for (uint k0 = 0u; k0 < K; k0 += 32u) {
            for (uint idx = tid; idx < 1024u; idx += 128u) {
                const uint r = idx >> 5;
                const uint c = idx & 31u;
                const uint gm = m0 + r;
                const uint gk = k0 + c;
                smA[r * 36u + c] = (gm < M && gk < K)
                    ? float(x[size_t(gm) * size_t(K) + size_t(gk)])
                    : 0.0f;

                const uint bk = k0 + r;
                const uint gn = n0 + c;
                smB[r * 36u + c] = (bk < K && gn < N)
                    ? float(w[size_t(bk) * size_t(N) + size_t(gn)])
                    : 0.0f;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            #pragma clang loop unroll(full)
            for (uint kk = 0u; kk < 32u; kk += 8u) {
                simdgroup_float8x8 aM[2];
                simdgroup_float8x8 bM[2];
                simdgroup_load(aM[0], &smA[(sgr * 16u + 0u) * 36u + kk], 36);
                simdgroup_load(aM[1], &smA[(sgr * 16u + 8u) * 36u + kk], 36);
                simdgroup_load(bM[0], &smB[kk * 36u + sgc * 16u + 0u], 36);
                simdgroup_load(bM[1], &smB[kk * 36u + sgc * 16u + 8u], 36);
                simdgroup_multiply_accumulate(acc[0][0], aM[0], bM[0], acc[0][0]);
                simdgroup_multiply_accumulate(acc[0][1], aM[0], bM[1], acc[0][1]);
                simdgroup_multiply_accumulate(acc[1][0], aM[1], bM[0], acc[1][0]);
                simdgroup_multiply_accumulate(acc[1][1], aM[1], bM[1], acc[1][1]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        simdgroup_store(acc[0][0], &smA[(sgr * 16u + 0u) * 36u + sgc * 16u + 0u], 36);
        simdgroup_store(acc[0][1], &smA[(sgr * 16u + 0u) * 36u + sgc * 16u + 8u], 36);
        simdgroup_store(acc[1][0], &smA[(sgr * 16u + 8u) * 36u + sgc * 16u + 0u], 36);
        simdgroup_store(acc[1][1], &smA[(sgr * 16u + 8u) * 36u + sgc * 16u + 8u], 36);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint idx = tid; idx < 1024u; idx += 128u) {
            const uint r = idx >> 5;
            const uint c = idx & 31u;
            const uint gm = m0 + r;
            const uint gn = n0 + c;
            if (gm < M && gn < N) {
                y[size_t(gm) * size_t(N) + size_t(gn)] = bfloat(smA[r * 36u + c]);
            }
        }
#else
        (void)b;
        (void)p;
        (void)smem;
#endif
    }
};

} // namespace qs_cores

#endif // QS_OPS_MATMUL_CORE_QKH_HPP
