// SPDX-License-Identifier: Apache-2.0
// Composable Apple Metal 4.0 NAX Packed-Page Affine Quantized KV Attention KGDAG core (`BITS in {4, 8}`, `GS=64`).
// Adapted from Inco Splash (https://github.com/incoai/splash, Apache-2.0) and mlx-serve
// (https://github.com/ddalcu/mlx-serve, Copyright (c) 2026 David Dalcu, MIT). See packages/groups/attn/NOTICE.
// Static threadgroup SRAM: D=128 uses N=32 (12,480 B <= 16 KiB); D=256 uses N=16 (10,432 B <= 16 KiB).
// #488 compliant: loads `q0` once into register `cooperative_tensor` `qT` before the page loop so
// `qk.run(qT, t0, page_scores)` has zero mixed device/threadgroup `matmul2d` operands.
// Assembled after `qs_kernel.h` and `attn_tiles.qkh.hpp`.

#ifndef QS_ATTN_QKV_PACKED_BF16_CORE_QKH_HPP
#define QS_ATTN_QKV_PACKED_BF16_CORE_QKH_HPP

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
#include <metal_stdlib>
#include <metal_simdgroup>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#ifndef QS_ATTN_FOR_HELD
#define QS_ATTN_FOR_HELD(c, i, row, col)                                                     \
  for (ushort i = 0, i##_cap = ushort((c).get_capacity()); i < i##_cap; ++i)                 \
    if ((c).is_valid_element(i))                                                             \
      for (bool i##_go = true; i##_go; i##_go = false)                                       \
        for (const auto i##_ids = (c).get_multidimensional_index(i); i##_go; i##_go = false) \
          for (const int col = int(i##_ids[0]), row = int(i##_ids[1]); i##_go; i##_go = false)
#endif
#ifndef QS_ATTN_FOR_HELD_V
#define QS_ATTN_FOR_HELD_V(c, i)                                                \
  for (ushort i = 0, i##_cap = ushort((c).get_capacity()); i < i##_cap; ++i)    \
    if ((c).is_valid_element(i))
#endif
#endif

namespace qs_hooks {

template <int DK_VAL, int BITS_VAL, int GS_VAL, int PAGE_N_VAL, int MPAD_VAL>
struct AttnQkvPackedLoaderBase {
    QS_STATIC_CONSTEXPR int kDK = DK_VAL;
    QS_STATIC_CONSTEXPR int kBITS = BITS_VAL;
    QS_STATIC_CONSTEXPR int kGS = GS_VAL;
    QS_STATIC_CONSTEXPR int kPAGE_N = PAGE_N_VAL;
    QS_STATIC_CONSTEXPR int kMPAD = MPAD_VAL;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(qs_bf16 x, QS_CONST_REF(CtxT) ctx) {
        (void)x;
        return ctx.qs__op_q[(size_t)ctx.col_idx];
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE const device bfloat* q_ptr(QS_CONST_REF(Bindings) b) {
        return reinterpret_cast<const device bfloat*>(b.qs__op_q);
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void dequant_page(
        const device uint* pq,
        const device bfloat* psc,
        const device bfloat* pbi,
        threadgroup bfloat* tile,
        uint tid,
        uint hkv,
        int tok0,
        int tk,
        int64_t q_sh,
        int64_t q_ss,
        int64_t s_sh,
        int64_t s_ss
    ) {
        constexpr int VPW = 32 / kBITS;
        constexpr int NG = kDK / kGS;
        constexpr uint mask_bits = (kBITS == 32) ? 0xffffffffu : ((1u << kBITS) - 1u);
        if (tid < uint(kPAGE_N * NG)) {
            const int n = int(tid) / NG;
            const int g = int(tid) % NG;
            const int64_t r = int64_t(metal::min(tok0 + n, tk - 1));
            const float sj = float(psc[int64_t(hkv) * s_sh + r * s_ss + g]);
            const float bj = float(pbi[int64_t(hkv) * s_sh + r * s_ss + g]);
            const int64_t wb = int64_t(hkv) * q_sh + r * q_ss + (g * kGS) / VPW;
            for (int wi = 0; wi < kGS / VPW; ++wi) {
                const uint w = pq[wb + wi];
                for (int u = 0; u < VPW; ++u) {
                    tile[n * kDK + g * kGS + wi * VPW + u] =
                        qs_affine_kv_dequant_bf16(w, uint(u), uint(kBITS), mask_bits, sj, bj);
                }
            }
        }
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void dequant_k_page(
        QS_CONST_REF(Bindings) b,
        threadgroup bfloat* tile,
        uint tid,
        uint hkv,
        int tok0,
        int tk,
        int64_t kq_sh,
        int64_t kq_ss,
        int64_t ks_sh,
        int64_t ks_ss
    ) {
        dequant_page<Bindings>(
            reinterpret_cast<const device uint*>(b.qs__op_kq),
            reinterpret_cast<const device bfloat*>(b.qs__op_ksc),
            reinterpret_cast<const device bfloat*>(b.qs__op_kbi),
            tile, tid, hkv, tok0, tk, kq_sh, kq_ss, ks_sh, ks_ss);
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void dequant_v_page(
        QS_CONST_REF(Bindings) b,
        threadgroup bfloat* tile,
        uint tid,
        uint hkv,
        int tok0,
        int tk,
        int64_t vq_sh,
        int64_t vq_ss,
        int64_t vs_sh,
        int64_t vs_ss
    ) {
        dequant_page<Bindings>(
            reinterpret_cast<const device uint*>(b.qs__op_vq),
            reinterpret_cast<const device bfloat*>(b.qs__op_vsc),
            reinterpret_cast<const device bfloat*>(b.qs__op_vbi),
            tile, tid, hkv, tok0, tk, vq_sh, vq_ss, vs_sh, vs_ss);
    }
#endif
};

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
#define QS_ATTN_QKV_METAL_METHODS(DKV, BV, GSV, PNV, MPV) \
    template <typename Bindings> \
    static QS_DEVICE QS_FORCEINLINE const device bfloat* q_ptr(QS_CONST_REF(Bindings) b) { \
        return AttnQkvPackedLoaderBase<(DKV), (BV), (GSV), (PNV), (MPV)>::q_ptr(b); \
    } \
    template <typename Bindings> \
    static QS_DEVICE QS_FORCEINLINE void dequant_k_page( \
        QS_CONST_REF(Bindings) b, threadgroup bfloat* tile, uint tid, uint hkv, \
        int tok0, int tk, int64_t kq_sh, int64_t kq_ss, int64_t ks_sh, int64_t ks_ss) { \
        AttnQkvPackedLoaderBase<(DKV), (BV), (GSV), (PNV), (MPV)>::dequant_k_page( \
            b, tile, tid, hkv, tok0, tk, kq_sh, kq_ss, ks_sh, ks_ss); \
    } \
    template <typename Bindings> \
    static QS_DEVICE QS_FORCEINLINE void dequant_v_page( \
        QS_CONST_REF(Bindings) b, threadgroup bfloat* tile, uint tid, uint hkv, \
        int tok0, int tk, int64_t vq_sh, int64_t vq_ss, int64_t vs_sh, int64_t vs_ss) { \
        AttnQkvPackedLoaderBase<(DKV), (BV), (GSV), (PNV), (MPV)>::dequant_v_page( \
            b, tile, tid, hkv, tok0, tk, vq_sh, vq_ss, vs_sh, vs_ss); \
    }
#else
#define QS_ATTN_QKV_METAL_METHODS(DKV, BV, GSV, PNV, MPV)
#endif

#define QS_DEFINE_ATTN_QKV_LOADER(NAME, DKV, BV, GSV, PNV, MPV) \
struct NAME { \
    QS_STATIC_CONSTEXPR int kDK = (DKV); \
    QS_STATIC_CONSTEXPR int kBITS = (BV); \
    QS_STATIC_CONSTEXPR int kGS = (GSV); \
    QS_STATIC_CONSTEXPR int kPAGE_N = (PNV); \
    QS_STATIC_CONSTEXPR int kMPAD = (MPV); \
    template <typename CtxT> \
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(qs_bf16 x, QS_CONST_REF(CtxT) ctx) { \
        return AttnQkvPackedLoaderBase<(DKV), (BV), (GSV), (PNV), (MPV)>::apply(x, ctx); \
    } \
    QS_ATTN_QKV_METAL_METHODS(DKV, BV, GSV, PNV, MPV) \
};

QS_DEFINE_ATTN_QKV_LOADER(AttnQkvPackedD128B4G64Loader, 128, 4, 64, 32, 16)
QS_DEFINE_ATTN_QKV_LOADER(AttnQkvPackedD128B8G64Loader, 128, 8, 64, 32, 16)
QS_DEFINE_ATTN_QKV_LOADER(AttnQkvPackedD256B4G64Loader, 256, 4, 64, 16, 16)
QS_DEFINE_ATTN_QKV_LOADER(AttnQkvPackedD256B8G64Loader, 256, 8, 64, 16, 16)
#undef QS_DEFINE_ATTN_QKV_LOADER
#undef QS_ATTN_QKV_METAL_METHODS

struct AttnQkvPackedPartialStore {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(float v, QS_CONST_REF(CtxT) ctx) {
        (void)ctx;
        return v;
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE device float* o_out_ptr(QS_CONST_REF(Bindings) b) {
        return reinterpret_cast<device float*>(b.qs__op_o_out);
    }
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE device float* m_out_ptr(QS_CONST_REF(Bindings) b) {
        return reinterpret_cast<device float*>(b.qs__op_m_out);
    }
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE device float* l_out_ptr(QS_CONST_REF(Bindings) b) {
        return reinterpret_cast<device float*>(b.qs__op_l_out);
    }
#endif
};

} // namespace qs_hooks

namespace qs_cores {

/// Single composable NAX packed-page affine KV attention core (`BITS in {4, 8}`, `GS=64`).
/// Grid: `(1, hkv, nsplit)`, TG: `(256, 1, 1)`.
struct AttnQkvPackedBf16Core {
    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p,
        QS_SHARED_PTR(qs_u8) smem_raw
        QS_METAL_MIN_TIDX_ATTRS
    ) {
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
        using namespace metal;
        using namespace mpp::tensor_ops;

        typedef typename Binding::in_t::prologue_t TileOps;
        typedef typename Binding::in_t::node_t Loader;
        typedef typename Binding::store_t Store;

        constexpr int DK = Loader::kDK;
        constexpr int PAGE_N = Loader::kPAGE_N;
        constexpr int MPAD = Loader::kMPAD;

        constexpr size_t tile_bytes = size_t(PAGE_N) * size_t(DK) * sizeof(bfloat);
        constexpr size_t scores_bytes = size_t(MPAD) * size_t(PAGE_N) * sizeof(float);
        constexpr size_t vec_bytes = size_t(MPAD) * sizeof(float);
        // Layout: tile | scores | probs | rmax | rsum | pscale
        static_assert(tile_bytes + 2u * scores_bytes + 3u * vec_bytes <= 16384u,
                      "AttnQkvPackedBf16Core static threadgroup SRAM exceeds 16 KiB");

        threadgroup bfloat* tile = reinterpret_cast<threadgroup bfloat*>(smem_raw);
        threadgroup float* scores = reinterpret_cast<threadgroup float*>(smem_raw + tile_bytes);
        threadgroup float* probs = reinterpret_cast<threadgroup float*>(smem_raw + tile_bytes + scores_bytes);
        threadgroup float* rmax = reinterpret_cast<threadgroup float*>(smem_raw + tile_bytes + 2u * scores_bytes);
        threadgroup float* rsum = reinterpret_cast<threadgroup float*>(smem_raw + tile_bytes + 2u * scores_bytes + vec_bytes);
        threadgroup float* pscale = reinterpret_cast<threadgroup float*>(smem_raw + tile_bytes + 2u * scores_bytes + 2u * vec_bytes);

        const uint tid = qs_tflat;
        const uint sg = QS_HW_WARP_ID();
        const uint hkv = qs_tgid3.y;
        const uint split = qs_tgid3.z;
        const uint nsplit = uint(p.qs__op_nsplit);

        const int64_t kq_sh = TileOps::unpack_i64(p.qs__op_kq_sh_lo, p.qs__op_kq_sh_hi);
        const int64_t kq_ss = TileOps::unpack_i64(p.qs__op_kq_ss_lo, p.qs__op_kq_ss_hi);
        const int64_t ks_sh = TileOps::unpack_i64(p.qs__op_ks_sh_lo, p.qs__op_ks_sh_hi);
        const int64_t ks_ss = TileOps::unpack_i64(p.qs__op_ks_ss_lo, p.qs__op_ks_ss_hi);
        const int64_t vq_sh = TileOps::unpack_i64(p.qs__op_vq_sh_lo, p.qs__op_vq_sh_hi);
        const int64_t vq_ss = TileOps::unpack_i64(p.qs__op_vq_ss_lo, p.qs__op_vq_ss_hi);
        const int64_t vs_sh = TileOps::unpack_i64(p.qs__op_vs_sh_lo, p.qs__op_vs_sh_hi);
        const int64_t vs_ss = TileOps::unpack_i64(p.qs__op_vs_ss_lo, p.qs__op_vs_ss_hi);

        const int mr = p.qs__op_gqa * p.qs__op_tq;
        const int pages = (p.qs__op_tk + PAGE_N - 1) / PAGE_N;
        const int per = (pages + int(nsplit) - 1) / int(nsplit);
        const int pb = int(split) * per;
        const int pe = min(pages, pb + per);

        if (tid < uint(MPAD)) {
            rmax[tid] = -INFINITY;
            rsum[tid] = 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // #488: partition along N (16 columns per simdgroup, full DK reduction) and load Q once
        // into a register `cooperative_tensor` (`qT`) via single-simdgroup `matmul2d`. Zero
        // mixed device/threadgroup `matmul2d` operands, zero split-K reassociation, and zero Q reloads.
        constexpr int QK_SG = (PAGE_N >= 32) ? 2 : 1;
        constexpr int SUB_N = PAGE_N / QK_SG;
        constexpr auto qk_desc = matmul2d_descriptor(MPAD, SUB_N, DK, false, true, false, matmul2d_descriptor::mode::multiply);
        constexpr auto pv_desc = matmul2d_descriptor(MPAD, DK, PAGE_N, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
        matmul2d<qk_desc, execution_simdgroup> qk;
        matmul2d<pv_desc, execution_simdgroups<8>> pv;

        auto qt = tensor(const_cast<device bfloat*>(Loader::q_ptr(b)) + int64_t(hkv) * MPAD * DK,
                         dextents<int, 2>{DK, MPAD}, array<int, 2>{1, DK});
        auto tt = tensor(tile, dextents<int, 2>{DK, PAGE_N}, array<int, 2>{1, DK});
        auto st = tensor(scores, dextents<int, 2>{PAGE_N, MPAD}, array<int, 2>{1, PAGE_N});
        auto pt = tensor(probs, dextents<int, 2>{PAGE_N, MPAD}, array<int, 2>{1, PAGE_N});
        auto t0 = tt.template slice<DK, PAGE_N>(0, 0);
        auto p0 = pt.template slice<PAGE_N, MPAD>(0, 0);

        auto qT = qk.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
        if (sg < uint(QK_SG)) {
            qT.load(qt.template slice<DK, MPAD>(0, 0));
        }

        auto running = pv.template get_destination_cooperative_tensor<decltype(p0), decltype(t0), float>();
        QS_ATTN_FOR_HELD_V(running, i) {
            running[i] = 0.0f;
        }

        for (int page = pb; page < pe; ++page) {
            const int tok0 = page * PAGE_N;
            Loader::dequant_k_page(b, tile, tid, hkv, tok0, p.qs__op_tk, kq_sh, kq_ss, ks_sh, ks_ss);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (sg < uint(QK_SG)) {
                auto tk_sub = tt.template slice<DK, SUB_N>(0, int(sg) * SUB_N);
                auto page_scores = qk.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(qT)>, decltype(tk_sub), float>();
                qk.run(qT, tk_sub, page_scores);
                page_scores.store(st.template slice<SUB_N, MPAD>(int(sg) * SUB_N, 0));
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (tid < uint(MPAD)) {
                const int m = int(tid);
                const int lim = (m < mr) ? (p.qs__op_tk - p.qs__op_tq + 1 + (m % p.qs__op_tq)) : p.qs__op_tk;
                float lmax = -INFINITY;
                for (int n = 0; n < PAGE_N; ++n) {
                    if (tok0 + n < lim) lmax = max(lmax, scores[m * PAGE_N + n] * p.qs__op_scale);
                }
                const float prev = rmax[m];
                const float next = max(prev, lmax);
                float lsum = 0.0f;
                for (int n = 0; n < PAGE_N; ++n) {
                    const float pr = (tok0 + n < lim) ? metal::exp(scores[m * PAGE_N + n] * p.qs__op_scale - next) : 0.0f;
                    probs[m * PAGE_N + n] = pr;
                    lsum += pr;
                }
                const float sc = qs_softmax_rescale_one_mode_f32(prev, next);
                pscale[m] = sc;
                rsum[m] = rsum[m] * sc + lsum;
                rmax[m] = next;
            }

            Loader::dequant_v_page(b, tile, tid, hkv, tok0, p.qs__op_tk, vq_sh, vq_ss, vs_sh, vs_ss);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            QS_ATTN_FOR_HELD(running, i, row, col) {
                (void)col;
                running[i] *= pscale[row];
            }
            pv.run(p0, t0, running);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        const int64_t slot = int64_t(hkv) * int64_t(nsplit) + int64_t(split);
        auto target = tensor(Store::o_out_ptr(b) + slot * MPAD * DK,
                             dextents<int, 2>{DK, MPAD}, array<int, 2>{1, DK});
        running.store(target.template slice<DK, MPAD>(0, 0));
        if (tid < uint(MPAD)) {
            Store::m_out_ptr(b)[slot * MPAD + tid] = max(rmax[tid], -1e30f);
            Store::l_out_ptr(b)[slot * MPAD + tid] = rsum[tid];
        }
#else
        (void)b;
        (void)p;
        (void)smem_raw;
#endif
    }
};

} // namespace qs_cores

#endif // QS_ATTN_QKV_PACKED_BF16_CORE_QKH_HPP
