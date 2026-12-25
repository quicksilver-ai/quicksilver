// SPDX-License-Identifier: Apache-2.0
// Composable KGDAG split-KV online-softmax merge cores and hooks (`0 B` threadgroup SRAM, Metal 3.2+).
// Lane merge adapted from TensorFold (https://github.com/ashhart/TensorFold, Copyright (c) 2026 TensorFold contributors, MIT).
// See packages/groups/attn/NOTICE.
// Assembled after `qs_kernel.h` and the generated ABI header via `assemblePortableUnits`.

#ifndef QS_ATTN_MERGE_CORE_QKH_HPP
#define QS_ATTN_MERGE_CORE_QKH_HPP

#if defined(__METAL_VERSION__)
#include <metal_stdlib>
#include <metal_simdgroup>
#endif

namespace qs_hooks {

struct AttnLaneMergeD256Loader {
    QS_STATIC_CONSTEXPR int kD = 256;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) {
        return ctx.qs__op_poa[(size_t)ctx.col_idx];
    }

#if defined(__METAL_VERSION__)
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE const device float* poa_ptr(QS_CONST_REF(Bindings) b) {
        return reinterpret_cast<const device float*>(b.qs__op_poa);
    }
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE const device float* pma_ptr(QS_CONST_REF(Bindings) b) {
        return reinterpret_cast<const device float*>(b.qs__op_pma);
    }
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE const device float* pla_ptr(QS_CONST_REF(Bindings) b) {
        return reinterpret_cast<const device float*>(b.qs__op_pla);
    }
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE const device float* pob_ptr(QS_CONST_REF(Bindings) b) {
        return reinterpret_cast<const device float*>(b.qs__op_pob);
    }
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE const device float* pmb_ptr(QS_CONST_REF(Bindings) b) {
        return reinterpret_cast<const device float*>(b.qs__op_pmb);
    }
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE const device float* plb_ptr(QS_CONST_REF(Bindings) b) {
        return reinterpret_cast<const device float*>(b.qs__op_plb);
    }
#endif
};

template <int D_VAL>
struct AttnSplitMergeLoaderBase {
    QS_STATIC_CONSTEXPR int kD = D_VAL;
    QS_STATIC_CONSTEXPR bool kInterleavedPml = false;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) {
        return ctx.qs__op_po[(size_t)ctx.col_idx];
    }

#if defined(__METAL_VERSION__)
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE const device float* po_ptr(QS_CONST_REF(Bindings) b) {
        return reinterpret_cast<const device float*>(b.qs__op_po);
    }
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE float load_m(QS_CONST_REF(Bindings) b, int64_t row) {
        return reinterpret_cast<const device float*>(b.qs__op_pm)[row];
    }
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE float load_l(QS_CONST_REF(Bindings) b, int64_t row) {
        return reinterpret_cast<const device float*>(b.qs__op_pl)[row];
    }
#endif
};

#if defined(__METAL_VERSION__)
#define QS_ATTN_SPLIT_MERGE_METAL_METHODS(D_VAL) \
    template <typename Bindings> \
    static QS_DEVICE QS_FORCEINLINE const device float* po_ptr(QS_CONST_REF(Bindings) b) { \
        return AttnSplitMergeLoaderBase<(D_VAL)>::po_ptr(b); \
    } \
    template <typename Bindings> \
    static QS_DEVICE QS_FORCEINLINE float load_m(QS_CONST_REF(Bindings) b, int64_t row) { \
        return AttnSplitMergeLoaderBase<(D_VAL)>::load_m(b, row); \
    } \
    template <typename Bindings> \
    static QS_DEVICE QS_FORCEINLINE float load_l(QS_CONST_REF(Bindings) b, int64_t row) { \
        return AttnSplitMergeLoaderBase<(D_VAL)>::load_l(b, row); \
    }
#else
#define QS_ATTN_SPLIT_MERGE_METAL_METHODS(D_VAL)
#endif

#define QS_DEFINE_ATTN_SPLIT_MERGE_LOADER(NAME, D_VAL) \
struct NAME { \
    QS_STATIC_CONSTEXPR int kD = (D_VAL); \
    QS_STATIC_CONSTEXPR bool kInterleavedPml = false; \
    template <typename CtxT> \
    static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) { \
        return AttnSplitMergeLoaderBase<(D_VAL)>::apply(ctx); \
    } \
    QS_ATTN_SPLIT_MERGE_METAL_METHODS(D_VAL) \
};

QS_DEFINE_ATTN_SPLIT_MERGE_LOADER(AttnSplitMergeD128Loader, 128)
QS_DEFINE_ATTN_SPLIT_MERGE_LOADER(AttnSplitMergeD256Loader, 256)
#undef QS_DEFINE_ATTN_SPLIT_MERGE_LOADER
#undef QS_ATTN_SPLIT_MERGE_METAL_METHODS

/// Interleaved `(pacc, pml)` split-KV merge loader for PR-10 batched sparse block attention (`D=256`).
/// Reads `pacc [H, M_chunk, NS, 256]` f32 and `pml [H, M_chunk, NS, 2]` f32 where `m` is in log2 domain.
struct AttnPmlSplitMergeD256Loader {
    QS_STATIC_CONSTEXPR int kD = 256;
    QS_STATIC_CONSTEXPR bool kInterleavedPml = true;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) {
        return ctx.qs__op_pacc[(size_t)ctx.col_idx];
    }

#if defined(__METAL_VERSION__)
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE const device float* po_ptr(QS_CONST_REF(Bindings) b) {
        return reinterpret_cast<const device float*>(b.qs__op_pacc);
    }
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE float load_m(QS_CONST_REF(Bindings) b, int64_t row) {
        return reinterpret_cast<const device float*>(b.qs__op_pml)[row * 2];
    }
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE float load_l(QS_CONST_REF(Bindings) b, int64_t row) {
        return reinterpret_cast<const device float*>(b.qs__op_pml)[row * 2 + 1];
    }
#endif
};

struct AttnMergeBf16Store {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(float x, QS_CONST_REF(CtxT) ctx) {
        const qs_bf16 v = qs_f32_to_bf16_rne(x);
        ctx.qs__op_out[(size_t)ctx.col_idx] = v;
        return v;
    }

#if defined(__METAL_VERSION__)
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE device bfloat* out_ptr(QS_CONST_REF(Bindings) b) {
        return reinterpret_cast<device bfloat*>(b.qs__op_out);
    }
#endif
};

} // namespace qs_hooks

namespace qs_cores {

/// Two-tier online-softmax merge for `AttnLanePartial` + `AttnLaneTail` (`0 B` SMEM).
/// Grid: `(hkv, gqa * w, 1)` threadgroups, TG: `(32, 1, 1)`.
struct AttnLaneMergeCore {
    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p
        QS_METAL_MIN_ATTRS
    ) {
#if defined(__METAL_VERSION__)
        typedef typename Binding::in_t Loader;
        typedef typename Binding::store_t Store;
        constexpr int D = Loader::kD;
        constexpr int DP = D / 32;

        const uint lane = QS_HW_LANE_ID();
        const uint hk = QS_BLOCK_IDX_X();
        const uint r = QS_BLOCK_IDX_Y();
        if (int(hk) >= p.qs__op_hkv || int(r) >= p.qs__op_gqa * p.qs__op_w) return;

        const int ct = p.qs__op_pt / p.qs__op_ck;
        const int node = int(r) / p.qs__op_gqa;
        const int g = int(r) % p.qs__op_gqa;

        const device float* poa = Loader::poa_ptr(b);
        const device float* pma = Loader::pma_ptr(b);
        const device float* pla = Loader::pla_ptr(b);
        const device float* pob = Loader::pob_ptr(b);
        const device float* pmb = Loader::pmb_ptr(b);
        const device float* plb = Loader::plb_ptr(b);
        device bfloat* out = Store::out_ptr(b);

        float m = -INFINITY;
        float l = 0.0f;
        float o[DP];
        #pragma clang loop unroll(full)
        for (int i = 0; i < DP; ++i) o[i] = 0.0f;

        for (int c = 0; c < ct; ++c) {
            const int64_t row = (int64_t(hk) * p.qs__op_ca + c) * p.qs__op_rpa + g * p.qs__op_w + node;
            const float mc = pma[row];
            if (mc == -INFINITY) continue;
            const float lc = pla[row];
            const float nm = metal::max(m, mc);
            const float e1 = qs_softmax_rescale_zero_fast_f32(m, nm);
            const float e2 = qs_fast_exp_f32(mc - nm);
            l = l * e1 + lc * e2;
            #pragma clang loop unroll(full)
            for (int i = 0; i < DP; ++i) {
                o[i] = o[i] * e1 + poa[row * D + int(lane) * DP + i] * e2;
            }
            m = nm;
        }

        for (int c = 0; c < p.qs__op_ncb; ++c) {
            const int64_t row = ((int64_t(hk) * p.qs__op_ncb + c) * p.qs__op_w + node) * 16 + g;
            const float mc = pmb[row];
            if (mc == -INFINITY) continue;
            const float lc = plb[row];
            const float nm = metal::max(m, mc);
            const float e1 = qs_softmax_rescale_zero_fast_f32(m, nm);
            const float e2 = qs_fast_exp_f32(mc - nm);
            l = l * e1 + lc * e2;
            #pragma clang loop unroll(full)
            for (int i = 0; i < DP; ++i) {
                o[i] = o[i] * e1 + pob[row * D + int(lane) * DP + i] * e2;
            }
            m = nm;
        }

        const int h = int(hk) * p.qs__op_gqa + g;
        const float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
        #pragma clang loop unroll(full)
        for (int i = 0; i < DP; ++i) {
            out[(int64_t(h) * p.qs__op_w + node) * D + int(lane) * DP + i] = static_cast<bfloat>(o[i] * inv_l);
        }
#else
        (void)b;
        (void)p;
#endif
    }
};

/// Generic split-KV online-softmax merge core (`0 B` SMEM).
/// - When `!Loader::kInterleavedPml`: merges QKV packed-page partials (`po/pm/pl`, natural-exp domain).
///   Grid: `(hkv, gqa * tq, 1)`, TG: `(32, 1, 1)`.
/// - When `Loader::kInterleavedPml`: merges sparse-block batch partials (`pacc/pml`, base-2 log domain).
///   Grid: `(h_total, m_chunk, 1)`, TG: `(32, 1, 1)`.
struct AttnSplitMergeCore {
#if defined(__METAL_VERSION__)
    template <bool Interleaved> struct ModeTag {};

    template <typename Loader, typename Store, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run_mode(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p,
        uint lane,
        uint tgid_x,
        uint tgid_y,
        ModeTag<true>
    ) {
        constexpr int D = Loader::kD;
        constexpr int DP = D / 32;
        const device float* po = Loader::po_ptr(b);
        device bfloat* out = Store::out_ptr(b);

        const int head = int(tgid_x);
        const int s_idx = int(tgid_y);
        if (head >= p.qs__op_h_total || s_idx >= p.qs__op_m_chunk) return;
        const int nsplit = p.qs__op_nsplit;
        const int64_t base_row = (int64_t(head) * int64_t(p.qs__op_m_chunk) + int64_t(s_idx)) * int64_t(nsplit);

        float m = -INFINITY;
        for (int s = 0; s < nsplit; ++s) {
            const float ms = Loader::load_m(b, base_row + s);
            const float ls = Loader::load_l(b, base_row + s);
            if (ls > 0.0f) m = metal::max(m, ms);
        }

        float l = 0.0f;
        float o[DP];
        #pragma clang loop unroll(full)
        for (int i = 0; i < DP; ++i) o[i] = 0.0f;

        if (m > -INFINITY) {
            for (int s = 0; s < nsplit; ++s) {
                const float ms = Loader::load_m(b, base_row + s);
                const float ls = Loader::load_l(b, base_row + s);
                if (ls <= 0.0f) continue;
                const float w = qs_softmax_rescale_zero_exp2_f32(ms, m);
                l += ls * w;
                const device float* src = po + (base_row + s) * D + int(lane) * DP;
                #pragma clang loop unroll(full)
                for (int i = 0; i < DP; ++i) {
                    o[i] = metal::fma(src[i], w, o[i]);
                }
            }
        }

        const float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
        device bfloat* dst = out + (int64_t(head) * int64_t(p.qs__op_m_chunk) + int64_t(s_idx)) * D + int(lane) * DP;
        #pragma clang loop unroll(full)
        for (int i = 0; i < DP; ++i) {
            dst[i] = static_cast<bfloat>(o[i] * inv_l);
        }
    }

    template <typename Loader, typename Store, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run_mode(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p,
        uint lane,
        uint tgid_x,
        uint tgid_y,
        ModeTag<false>
    ) {
        constexpr int D = Loader::kD;
        constexpr int DP = D / 32;
        const device float* po = Loader::po_ptr(b);
        device bfloat* out = Store::out_ptr(b);

        const uint hk = tgid_x;
        const uint row_idx = tgid_y;
        const int mr = p.qs__op_gqa * p.qs__op_tq;
        if (int(hk) >= p.qs__op_hkv || int(row_idx) >= mr) return;

        float m = -INFINITY;
        float l = 0.0f;
        float o[DP];
        #pragma clang loop unroll(full)
        for (int i = 0; i < DP; ++i) o[i] = 0.0f;

        for (int s = 0; s < p.qs__op_nsplit; ++s) {
            const int64_t slot = int64_t(hk) * p.qs__op_nsplit + s;
            const int64_t row = slot * p.qs__op_m_pad + int64_t(row_idx);
            const float ls = Loader::load_l(b, row);
            if (ls <= 0.0f) continue;
            const float ms = Loader::load_m(b, row);
            const float nm = metal::max(m, ms);
            const float e1 = qs_softmax_rescale_zero_mode_f32(m, nm);
            const float e2 = metal::exp(ms - nm);
            l = l * e1 + ls * e2;
            #pragma clang loop unroll(full)
            for (int i = 0; i < DP; ++i) {
                o[i] = o[i] * e1 + po[row * D + int(lane) * DP + i] * e2;
            }
            m = nm;
        }

        const int gh = int(row_idx) / p.qs__op_tq;
        const int qi = int(row_idx) % p.qs__op_tq;
        const int h = int(hk) * p.qs__op_gqa + gh;
        const float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
        #pragma clang loop unroll(full)
        for (int i = 0; i < DP; ++i) {
            out[(int64_t(h) * p.qs__op_tq + qi) * D + int(lane) * DP + i] = static_cast<bfloat>(o[i] * inv_l);
        }
    }
#endif

    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p
        QS_METAL_MIN_ATTRS
    ) {
#if defined(__METAL_VERSION__)
        typedef typename Binding::in_t Loader;
        typedef typename Binding::store_t Store;
        run_mode<Loader, Store>(b, p, QS_HW_LANE_ID(), QS_BLOCK_IDX_X(), QS_BLOCK_IDX_Y(), ModeTag<Loader::kInterleavedPml>{});
#else
        (void)b;
        (void)p;
#endif
    }
};

} // namespace qs_cores

#endif // QS_ATTN_MERGE_CORE_QKH_HPP
