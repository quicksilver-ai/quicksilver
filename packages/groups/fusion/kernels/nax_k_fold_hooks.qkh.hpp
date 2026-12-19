// SPDX-License-Identifier: Apache-2.0
// Portable C++14 NAX Matmul weight loader & X6 K-block accumulator fold hooks for quickgroup-fusion.
// Templated on narrowed `CtxT` for strict host `CheckSig` verification; zero-overhead TG scale
// staging and single-FMA cooperative-tensor fold helpers on Apple Metal 4.0 NAX MPP.
// Requires `qs_kernel.h` to be concatenated/included before this unit.

namespace qs_hooks {

struct Int8TileWeightLoader {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_i8 apply(QS_CONST_REF(CtxT) ctx) {
        return ctx.qs__op_w_q[ctx.col_idx];
    }
};

struct W8a16Int8WeightLoader {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) {
        return (float)ctx.qs__op_w_q[ctx.col_idx];
    }
};

struct W8a16B256fScaleFold {
    QS_STATIC_CONSTEXPR bool uses_w_scales = true;
    QS_STATIC_CONSTEXPR bool is_paired = false;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(float c_val, QS_CONST_REF(CtxT) ctx) {
        return qs_fma(c_val, ctx.qs__op_w_s[ctx.col_idx], 0.0f);
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE float load_w_scale(
        QS_CONST_REF(Bindings) b,
        int g,
        int col,
        int N
    ) {
        return (col < N) ? b.qs__op_w_s[(size_t)g * (size_t)N + (size_t)col] : 0.0f;
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE float fold_w8a16(
        float acc,
        float c_val,
        QS_CONST_REF(Bindings) b,
        int g,
        int col,
        int N
    ) {
        return metal::fma(c_val, load_w_scale(b, g, col, N), acc);
    }
#endif
};

struct Int8PairedGateUpLoader {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_i8 apply(QS_CONST_REF(CtxT) ctx) {
        return ctx.qs__op_w_gu[ctx.col_idx];
    }
};

/// X6 K-block fold (WROW=0, B256F): stages per-block activation scales `x_s [K/FG, M]` and
/// weight scales `w_s [K/FG, N]` into threadgroup memory once per `SG_B` K-blocks, then folds
/// `acc = fma(float(c_val), sx[b][r] * sw[b][n], acc)` — zero barriers inside the inner K loop.
struct B256fScaleFold {
    QS_STATIC_CONSTEXPR bool uses_w_scales = true;
    QS_STATIC_CONSTEXPR bool uses_smem = true;
    QS_STATIC_CONSTEXPR bool is_paired = false;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(float c_val, QS_CONST_REF(CtxT) ctx) {
        return qs_fma(c_val, ctx.qs__op_x_s[ctx.row_idx] * ctx.qs__op_w_s[ctx.col_idx], 0.0f);
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <qs_u32 BM, qs_u32 BN, qs_u32 SG_B, qs_u32 NT, typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void stage_scales(
        QS_CONST_REF(Bindings) b,
        int M,
        int N,
        threadgroup float* sx,
        threadgroup float* sw,
        int tid,
        size_t kb0,
        int g0,
        int cnt,
        int m0,
        int n0
    ) {
        const qs_u32 total_m = (qs_u32)cnt * BM;
        for (qs_u32 idx = (qs_u32)tid; idx < total_m; idx += NT) {
            const qs_u32 blk = idx / BM;
            const qs_u32 r = idx % BM;
            const int rr = metal::min(m0 + (int)r, M - 1);
            sx[idx] = b.qs__op_x_s[(kb0 + (size_t)(g0 + (int)blk)) * (size_t)M + (size_t)rr];
        }
        const qs_u32 total_n = (qs_u32)cnt * BN;
        for (qs_u32 idx = (qs_u32)tid; idx < total_n; idx += NT) {
            const qs_u32 blk = idx / BN;
            const qs_u32 col = idx % BN;
            const int cc = metal::min(n0 + (int)col, N - 1);
            sw[idx] = b.qs__op_w_s[(kb0 + (size_t)(g0 + (int)blk)) * (size_t)N + (size_t)cc];
        }
    }

    static QS_DEVICE QS_FORCEINLINE float fold_elem(
        float acc,
        float c_val,
        const threadgroup float* sxb,
        const threadgroup float* swb,
        int r,
        int n
    ) {
        return metal::fma(c_val, sxb[r] * swb[n], acc);
    }

    template <typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE float load_scale_prod(
        QS_CONST_REF(Bindings), QS_PARAM_REF(Params), int, int, size_t, size_t
    ) {
        return 0.0f;
    }

    template <typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE float fold_direct(
        float acc, float, QS_CONST_REF(Bindings), QS_PARAM_REF(Params), int, int, size_t, size_t
    ) {
        return acc;
    }
#endif
};

/// X6 K-block fold (WROW=1, B/R): stages activation scales `x_s [K/FG, M]` only into TG memory;
/// folds `acc = fma(float(c_val), sx[b][r], acc)` and defers per-column `w_s[n]` to epilogue.
struct RowScaleFold {
    QS_STATIC_CONSTEXPR bool uses_w_scales = false;
    QS_STATIC_CONSTEXPR bool uses_smem = true;
    QS_STATIC_CONSTEXPR bool is_paired = false;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(float c_val, QS_CONST_REF(CtxT) ctx) {
        return qs_fma(c_val, ctx.qs__op_x_s[ctx.row_idx], 0.0f);
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <qs_u32 BM, qs_u32 BN, qs_u32 SG_B, qs_u32 NT, typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void stage_scales(
        QS_CONST_REF(Bindings) b,
        int M,
        int /*N*/,
        threadgroup float* sx,
        threadgroup float* /*sw*/,
        int tid,
        size_t kb0,
        int g0,
        int cnt,
        int m0,
        int /*n0*/
    ) {
        const qs_u32 total_m = (qs_u32)cnt * BM;
        for (qs_u32 idx = (qs_u32)tid; idx < total_m; idx += NT) {
            const qs_u32 blk = idx / BM;
            const qs_u32 r = idx % BM;
            const int rr = metal::min(m0 + (int)r, M - 1);
            sx[idx] = b.qs__op_x_s[(kb0 + (size_t)(g0 + (int)blk)) * (size_t)M + (size_t)rr];
        }
    }

    static QS_DEVICE QS_FORCEINLINE float fold_elem(
        float acc,
        float c_val,
        const threadgroup float* sxb,
        const threadgroup float* /*swb*/,
        int r,
        int /*n*/
    ) {
        return metal::fma(c_val, sxb[r], acc);
    }

    template <typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE float load_scale_prod(
        QS_CONST_REF(Bindings), QS_PARAM_REF(Params), int, int, size_t, size_t
    ) {
        return 0.0f;
    }

    template <typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE float fold_direct(
        float acc, float, QS_CONST_REF(Bindings), QS_PARAM_REF(Params), int, int, size_t, size_t
    ) {
        return acc;
    }
#endif
};

/// X6 + X10 paired gate/up K-block fold (`MOE-11`): stages `x_s [K/FG, M]`, gate scales
/// `ws_gu [g, n_base + col]`, and up scales `ws_gu [g, INTER + n_base + col]` into TG memory.
struct B256fPairedScaleFold {
    QS_STATIC_CONSTEXPR bool uses_w_scales = true;
    QS_STATIC_CONSTEXPR bool is_paired = true;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(float c_val, QS_CONST_REF(CtxT) ctx) {
        return qs_fma(c_val, ctx.qs__op_x_s[ctx.row_idx] * ctx.qs__op_ws_gu[ctx.col_idx], 0.0f);
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <qs_u32 BM, qs_u32 BN, qs_u32 NT, typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void stage_paired_scales(
        QS_CONST_REF(Bindings) b,
        int M,
        int INTER,
        threadgroup float* sx,
        threadgroup float* swg,
        threadgroup float* swu,
        int tid,
        int g0,
        int cnt,
        int m0,
        int col_base,
        bool load_x
    ) {
        if (load_x) {
            const qs_u32 total_m = (qs_u32)cnt * BM;
            for (qs_u32 idx = (qs_u32)tid; idx < total_m; idx += NT) {
                const qs_u32 blk = idx / BM;
                const qs_u32 r = idx % BM;
                const int rr = metal::min(m0 + (int)r, M - 1);
                sx[idx] = b.qs__op_x_s[(size_t)(g0 + (int)blk) * (size_t)M + (size_t)rr];
            }
        }
        const qs_u32 total_n = (qs_u32)cnt * BN;
        for (qs_u32 idx = (qs_u32)tid; idx < total_n; idx += NT) {
            const qs_u32 blk = idx / BN;
            const qs_u32 col = idx % BN;
            const size_t w_off = (size_t)(g0 + (int)blk) * (size_t)(2 * INTER) + (size_t)(col_base + (int)col);
            swg[idx] = b.qs__op_ws_gu[w_off];
            swu[idx] = b.qs__op_ws_gu[w_off + (size_t)INTER];
        }
    }

    static QS_DEVICE QS_FORCEINLINE float fold_elem(
        float acc,
        float c_val,
        const threadgroup float* sxb,
        const threadgroup float* swb,
        int r,
        int n
    ) {
        return metal::fma(c_val, sxb[r] * swb[n], acc);
    }
#endif
};

/// X6 K-block fold (`LIN-02` narrow B256F): row-major scale layout `x_s [M, K/FG]` and `w_s [N, K/FG]`.
/// Reads row-major scales directly from L1 (`uses_smem = false`, zero TG SRAM, zero K-loop barriers),
/// matching TurboNAX `hint8_nax_narrow.metal` (`NARROW_OP == 1`, `IS_BLOCK == 1`).
struct B256fRowMajorScaleFold {
    QS_STATIC_CONSTEXPR bool uses_w_scales = true;
    QS_STATIC_CONSTEXPR bool uses_smem = false;
    QS_STATIC_CONSTEXPR bool is_paired = false;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(float c_val, QS_CONST_REF(CtxT) ctx) {
        return qs_fma(c_val, ctx.qs__op_x_s[ctx.row_idx] * ctx.qs__op_w_s[ctx.col_idx], 0.0f);
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <qs_u32 BM, qs_u32 BN, qs_u32 SG_B, qs_u32 NT, typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void stage_scales(
        QS_CONST_REF(Bindings),
        int,
        int,
        threadgroup float*,
        threadgroup float*,
        int,
        size_t,
        int,
        int,
        int,
        int
    ) {}

    static QS_DEVICE QS_FORCEINLINE float fold_elem(
        float acc,
        float,
        const threadgroup float*,
        const threadgroup float*,
        int,
        int
    ) {
        return acc;
    }

    template <typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE float load_scale_prod(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p,
        int m_row,
        int n_col,
        size_t g_abs,
        size_t nb_total
    ) {
        const int M = (int)p.qs__op_m_dim;
        const int N = (int)p.qs__op_n_dim;
        const float xsv = (m_row < M) ? b.qs__op_x_s[(size_t)m_row * nb_total + g_abs] : 0.0f;
        const float wsv = b.qs__op_w_s[(size_t)metal::min(n_col, N - 1) * nb_total + g_abs];
        return xsv * wsv;
    }

    template <typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE float fold_direct(
        float acc,
        float c_val,
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p,
        int m_row,
        int n_col,
        size_t g_abs,
        size_t nb_total
    ) {
        return metal::fma(c_val, load_scale_prod(b, p, m_row, n_col, g_abs, nb_total), acc);
    }
#endif
};

/// X6 K-block fold (served `LIN-02` `gemmI8NarrowB256F`): row-major `x_s [M, K/FG]` and
/// block-major `w_s [K/FG, N]` (`WS_BLK_MAJOR=1, XS_BLK_MAJOR=0`).
struct B256fMixedScaleFold {
    QS_STATIC_CONSTEXPR bool uses_w_scales = true;
    QS_STATIC_CONSTEXPR bool uses_smem = false;
    QS_STATIC_CONSTEXPR bool is_paired = false;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(float c_val, QS_CONST_REF(CtxT) ctx) {
        return qs_fma(c_val, ctx.qs__op_x_s[ctx.row_idx] * ctx.qs__op_w_s[ctx.col_idx], 0.0f);
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <qs_u32 BM, qs_u32 BN, qs_u32 SG_B, qs_u32 NT, typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void stage_scales(
        QS_CONST_REF(Bindings), int, int, threadgroup float*, threadgroup float*, int, size_t, int, int, int, int
    ) {}

    static QS_DEVICE QS_FORCEINLINE float fold_elem(float acc, float, const threadgroup float*, const threadgroup float*, int, int) {
        return acc;
    }

    template <typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE float load_scale_prod(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p,
        int m_row,
        int n_col,
        size_t g_abs,
        size_t nb_total
    ) {
        const int M = (int)p.qs__op_m_dim;
        const int N = (int)p.qs__op_n_dim;
        const float xsv = (m_row < M) ? b.qs__op_x_s[(size_t)m_row * nb_total + g_abs] : 0.0f;
        const float wsv = b.qs__op_w_s[g_abs * (size_t)N + (size_t)n_col];
        return xsv * wsv;
    }

    template <typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE float fold_direct(
        float acc,
        float c_val,
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p,
        int m_row,
        int n_col,
        size_t g_abs,
        size_t nb_total
    ) {
        return metal::fma(c_val, load_scale_prod(b, p, m_row, n_col, g_abs, nb_total), acc);
    }
#endif
};

/// X6 K-block fold (served `LIN-02` `gemmI8NarrowB256FBlkMajorXs`): block-major `x_s [K/FG, M]`
/// and block-major `w_s [K/FG, N]` (`WS_BLK_MAJOR=1, XS_BLK_MAJOR=1`).
struct B256fBlkMajorDirectScaleFold {
    QS_STATIC_CONSTEXPR bool uses_w_scales = true;
    QS_STATIC_CONSTEXPR bool uses_smem = false;
    QS_STATIC_CONSTEXPR bool is_paired = false;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(float c_val, QS_CONST_REF(CtxT) ctx) {
        return qs_fma(c_val, ctx.qs__op_x_s[ctx.row_idx] * ctx.qs__op_w_s[ctx.col_idx], 0.0f);
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <qs_u32 BM, qs_u32 BN, qs_u32 SG_B, qs_u32 NT, typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void stage_scales(
        QS_CONST_REF(Bindings), int, int, threadgroup float*, threadgroup float*, int, size_t, int, int, int, int
    ) {}

    static QS_DEVICE QS_FORCEINLINE float fold_elem(float acc, float, const threadgroup float*, const threadgroup float*, int, int) {
        return acc;
    }

    template <typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE float load_scale_prod(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p,
        int m_row,
        int n_col,
        size_t g_abs,
        size_t /*nb_total*/
    ) {
        const int M = (int)p.qs__op_m_dim;
        const int N = (int)p.qs__op_n_dim;
        const float xsv = (m_row < M) ? b.qs__op_x_s[g_abs * (size_t)M + (size_t)m_row] : 0.0f;
        const float wsv = b.qs__op_w_s[g_abs * (size_t)N + (size_t)n_col];
        return xsv * wsv;
    }

    template <typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE float fold_direct(
        float acc,
        float c_val,
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p,
        int m_row,
        int n_col,
        size_t g_abs,
        size_t nb_total
    ) {
        return metal::fma(c_val, load_scale_prod(b, p, m_row, n_col, g_abs, nb_total), acc);
    }
#endif
};

} // namespace qs_hooks
