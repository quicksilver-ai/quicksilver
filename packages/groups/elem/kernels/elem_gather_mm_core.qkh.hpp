// SPDX-License-Identifier: Apache-2.0
// Composable deterministic BF16 and general affine-quantized Gather-MM / QMM KGDAG core and hooks
// for `quickgroup-elem`.
// Portable C++14 / Metal 3.2+ (`#if defined(__METAL_VERSION__)` guards device-only Metal intrinsics
// so host C++14 `QS_HOST_ABI_CHECK` verifies all bindings and hook signatures cleanly).
// Requires `qs_kernel.h` to be concatenated/included before this unit.

#ifndef QS_ELEM_GATHER_MM_CORE_QKH_HPP
#define QS_ELEM_GATHER_MM_CORE_QKH_HPP

namespace qs_hooks {

/// LHS row-gather index map (`.lhs_index` slot, `in_arity = 0`, `u32 -> u32`).
/// Supports:
/// - `has_lhs_idx == 2`: broadcast block division `m / (M / lhs_rows)`
/// - `has_lhs_idx != 0`: indexed gather from `lhs_idx[m]` (signed i32 or unsigned u32)
/// - `has_lhs_idx == 0`: modulo wrap `m % lhs_rows`
struct ElemGatherLhsIndex {
    static QS_DEVICE QS_FORCEINLINE qs_u32 read_idx(
        QS_GLOBAL_CONST_PTR(qs_u32) idx_buf,
        qs_u32 pos,
        qs_u32 axis_len,
        qs_u32 is_u32
    ) {
        if (is_u32 != 0u) {
            const qs_u32 v = idx_buf[pos];
            return (v < axis_len) ? v : 0u;
        } else {
            qs_i32 v = (qs_i32)idx_buf[pos];
            if (v < 0) v += (qs_i32)axis_len;
            return (v >= 0 && (qs_u32)v < axis_len) ? (qs_u32)v : 0u;
        }
    }

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_u32 apply(QS_CONST_REF(CtxT) ctx) {
        const qs_u32 m = ctx.row_idx;
        return (ctx.qs__op_has_lhs_idx == 2u)
            ? (m / (ctx.row_len / ctx.qs__op_lhs_rows))
            : (ctx.qs__op_has_lhs_idx != 0u)
                ? read_idx(ctx.qs__op_lhs_idx, m, ctx.qs__op_lhs_rows, ctx.qs__op_lhs_is_u32)
                : (m % ctx.qs__op_lhs_rows);
    }

    /// Direct `Params` reference keeps `p.qs__op_lhs_rows` loaded inside each branch instead of
    /// hoisting it above the `has_lhs_idx` switch (hoisting cost +0.56% on M5 Ultra, #1756).
    template <typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE qs_u32 resolve(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p,
        qs_u32 m
    ) {
        return (p.qs__op_has_lhs_idx == 2u)
            ? (m / (p.qs__op_m_dim / p.qs__op_lhs_rows))
            : (p.qs__op_has_lhs_idx != 0u)
                ? read_idx(b.qs__op_lhs_idx, m, p.qs__op_lhs_rows, p.qs__op_lhs_is_u32)
                : (m % p.qs__op_lhs_rows);
    }
};

/// RHS expert-gather index map (`.rhs_index` slot, `in_arity = 0`, `u32 -> u32`).
/// Supports indexed gather from `rhs_idx[m]` (signed i32 or unsigned u32) or modulo wrap `m % E`.
struct ElemGatherRhsIndex {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_u32 apply(QS_CONST_REF(CtxT) ctx) {
        const qs_u32 m = ctx.row_idx;
        return (ctx.qs__op_has_rhs_idx != 0u)
            ? ElemGatherLhsIndex::read_idx(ctx.qs__op_rhs_idx, m, ctx.qs__op_num_experts, ctx.qs__op_rhs_is_u32)
            : (m % ctx.qs__op_num_experts);
    }

    template <typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE qs_u32 resolve(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p,
        qs_u32 m
    ) {
        return (p.qs__op_has_rhs_idx != 0u)
            ? ElemGatherLhsIndex::read_idx(b.qs__op_rhs_idx, m, p.qs__op_num_experts, p.qs__op_rhs_is_u32)
            : (m % p.qs__op_num_experts);
    }
};

/// Dense BF16 activation row loader (`.act` slot, `in_arity = 0`, `bf16 -> bf16`).
struct ElemBf16ActLoader {
#if defined(__METAL_VERSION__)
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE const device bfloat* row_ptr(
        QS_CONST_REF(Bindings) b,
        qs_u32 xr,
        qs_u32 K
    ) {
        return reinterpret_cast<const device bfloat*>(b.qs__op_x_in) + (size_t)xr * (size_t)K;
    }
#endif
};

/// Dense BF16 expert weight loader (`W[E, K, N]` or `W[E, N, K]` controlled by `transpose_w`).
struct ElemBf16WeightLoader {
#if defined(__METAL_VERSION__)
    template <typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE float dot_k8(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p,
        const device bfloat* x_row,
        qs_u32 e,
        qs_u32 n,
        qs_u32 lk
    ) {
        const device bfloat* w_e = reinterpret_cast<const device bfloat*>(b.qs__op_w_in)
            + (size_t)e * (size_t)p.qs__op_k_dim * (size_t)p.qs__op_n_dim;
        float acc = 0.0f;
        if (p.qs__op_transpose_w != 0u) {
            const device bfloat* w_row = w_e + (size_t)n * (size_t)p.qs__op_k_dim;
            for (qs_u32 k = lk; k < p.qs__op_k_dim; k += 8u) {
                acc = float(x_row[k]) * float(w_row[k]) + acc;
            }
        } else {
            for (qs_u32 k = lk; k < p.qs__op_k_dim; k += 8u) {
                acc = float(x_row[k]) * float(w_e[(size_t)k * (size_t)p.qs__op_n_dim + (size_t)n]) + acc;
            }
        }
        return acc;
    }
#endif
};

/// General affine quantized weight loader (`transpose_w = true`, `bits` in `{2,3,4,5,6,8}`,
/// `group_size` in `{32,64,128}`).
struct ElemAffineGenWeightLoader {
#if defined(__METAL_VERSION__)
    template <typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE float dot_k8(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p,
        const device bfloat* x_row,
        qs_u32 e,
        qs_u32 n,
        qs_u32 lk
    ) {
        const qs_u32 words_per_row = (p.qs__op_k_dim * p.qs__op_bits) >> 5;
        const qs_u32 ng = p.qs__op_k_dim / p.qs__op_group_size;
        const qs_u32 mask = (1u << p.qs__op_bits) - 1u;

        const size_t en = (size_t)e * (size_t)p.qs__op_n_dim + (size_t)n;
        const device qs_u32* w_row = b.qs__op_w_q + en * (size_t)words_per_row;
        const device bfloat* s_row = reinterpret_cast<const device bfloat*>(b.qs__op_w_scales) + en * (size_t)ng;
        const device bfloat* b_row = reinterpret_cast<const device bfloat*>(b.qs__op_w_biases) + en * (size_t)ng;

        float acc = 0.0f;
        for (qs_u32 k = lk; k < p.qs__op_k_dim; k += 8u) {
            const qs_u32 g = k / p.qs__op_group_size;
            const qs_u32 q = qs_affine_unpack_bits(w_row, k, p.qs__op_bits, mask);
            const float wv = qs_affine_dequant_f32(q, float(s_row[g]), float(b_row[g]));
            acc = float(x_row[k]) * wv + acc;
        }
        return acc;
    }
#endif
};

/// Plain BF16 output store epilogue with exact 8-lane butterfly reduction (`.store` slot).
struct ElemBf16Store {
#if defined(__METAL_VERSION__)
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void reduce8_store(
        QS_CONST_REF(Bindings) b,
        float acc,
        qs_u32 lk,
        qs_u32 m,
        qs_u32 n,
        qs_u32 N
    ) {
        acc += simd_shuffle_xor(acc, 4);
        acc += simd_shuffle_xor(acc, 2);
        acc += simd_shuffle_xor(acc, 1);
        if (lk == 0u) {
            reinterpret_cast<device bfloat*>(b.qs__op_y_out)[(size_t)m * (size_t)N + (size_t)n] = bfloat(acc);
        }
    }
#endif
};

} // namespace qs_hooks

namespace qs_cores {

/// Deterministic 2-simdgroup, 8-lane butterfly Gather-MM / Affine-QMM core (`TG = (64, 1, 1)`).
/// Composes:
/// - `.lhs_index` / `.rhs_index` (`ElemGatherLhsIndex`/`ElemGatherRhsIndex`, or identity for dense QMM)
/// - `.act` (`ElemBf16ActLoader`)
/// - `.weight` (`ElemBf16WeightLoader` or `ElemAffineGenWeightLoader`)
/// - `.store` (`ElemBf16Store`)
struct ElemGatherMmCore {
    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p
        QS_METAL_TG2_LANE_SG_ATTRS
    ) {
#if defined(__METAL_VERSION__)
        const qs_u32 m = QS_TG2_X();
        const qs_u32 sgi = QS_HW_WARP_ID();
        const qs_u32 lane = QS_HW_LANE_ID();
        const qs_u32 n = QS_TG2_Y() * 8u + sgi * 4u + (lane >> 3);
        const qs_u32 lk = lane & 7u;
        if (m >= p.qs__op_m_dim || n >= p.qs__op_n_dim) return;

        const qs_u32 xr = Binding::lhs_index_t::resolve(b, p, m);
        const qs_u32 e = Binding::rhs_index_t::resolve(b, p, m);

        const device bfloat* x_row = Binding::act_t::row_ptr(b, xr, p.qs__op_k_dim);
        const float acc = Binding::weight_t::dot_k8(b, p, x_row, e, n, lk);
        Binding::store_t::reduce8_store(b, acc, lk, m, n, p.qs__op_n_dim);
#else
        (void)b;
        (void)p;
#endif
    }
};

} // namespace qs_cores

#endif // QS_ELEM_GATHER_MM_CORE_QKH_HPP
