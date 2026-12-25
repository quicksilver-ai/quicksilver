// SPDX-License-Identifier: Apache-2.0
// Composable Apple Metal 4.0 NAX BF16 Split-KV Lane Attention KGDAG cores (`D=256`, `CK=512`, `TK=64`).
// Adapted from TensorFold (https://github.com/ashhart/TensorFold, Copyright (c) 2026 TensorFold contributors, MIT).
// See packages/groups/attn/NOTICE.
// Static threadgroup SRAM: PARTIAL = 0 B; TAIL = myP[16*64] (2 KiB) + KV[16*256] (8 KiB) = 10 KiB <= 16 KiB.
// #488 compliant: `AttnLaneTailBf16Core` loads `tQ` into a register `cooperative_tensor` (`qT`)
// before invoking `opS.run(qT, tK16, S)` — zero mixed device/threadgroup `matmul2d` operands.
// Assembled after `qs_kernel.h`, `attn_tiles.qkh.hpp`, and `attn_score_hooks.qkh.hpp`.

#ifndef QS_ATTN_LANE_BF16_CORE_QKH_HPP
#define QS_ATTN_LANE_BF16_CORE_QKH_HPP

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
#include <metal_stdlib>
#include <metal_simdgroup>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#endif

namespace qs_hooks {

struct AttnLanePartialLoaderD256 {
    QS_STATIC_CONSTEXPR int kD = 256;
    QS_STATIC_CONSTEXPR int kCK = 512;
    QS_STATIC_CONSTEXPR int kTK = 64;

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
    static QS_DEVICE QS_FORCEINLINE const device bfloat* k_ptr(QS_CONST_REF(Bindings) b) {
        return reinterpret_cast<const device bfloat*>(b.qs__op_k);
    }
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE const device bfloat* v_ptr(QS_CONST_REF(Bindings) b) {
        return reinterpret_cast<const device bfloat*>(b.qs__op_v);
    }
#endif
};

struct AttnLaneTailLoaderD256 {
    QS_STATIC_CONSTEXPR int kD = 256;
    QS_STATIC_CONSTEXPR int kCK = 512;
    QS_STATIC_CONSTEXPR int kTK = 64;
    QS_STATIC_CONSTEXPR int kKStageRows = 16;
    QS_STATIC_CONSTEXPR int kVStageRows = 32;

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
    static QS_DEVICE QS_FORCEINLINE const device bfloat* k_ptr(QS_CONST_REF(Bindings) b) {
        return reinterpret_cast<const device bfloat*>(b.qs__op_k);
    }
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE const device bfloat* v_ptr(QS_CONST_REF(Bindings) b) {
        return reinterpret_cast<const device bfloat*>(b.qs__op_v);
    }
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE const device int* paths_ptr(QS_CONST_REF(Bindings) b) {
        return reinterpret_cast<const device int*>(b.qs__op_paths);
    }
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE const device int* depths_ptr(QS_CONST_REF(Bindings) b) {
        return reinterpret_cast<const device int*>(b.qs__op_depths);
    }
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
#endif
};

struct AttnLanePartialStore {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(float v, QS_CONST_REF(CtxT) ctx) {
        (void)ctx;
        return v;
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE device float* po_ptr(QS_CONST_REF(Bindings) b) {
        return reinterpret_cast<device float*>(b.qs__op_po);
    }
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE device float* pm_ptr(QS_CONST_REF(Bindings) b) {
        return reinterpret_cast<device float*>(b.qs__op_pm);
    }
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE device float* pl_ptr(QS_CONST_REF(Bindings) b) {
        return reinterpret_cast<device float*>(b.qs__op_pl);
    }
#endif
};

} // namespace qs_hooks

namespace qs_cores {

/// Lane BF16 prefix partial core (`0 B` SMEM, both `matmul2d` operands in device/register memory,
/// `.minimal_u16` profile so 16-bit lane/sg attrs match AGX hardware registers).
/// Grid: `(hkv, ca, ceilDiv(sga, sg))`, TG: `(sg * 32, 1, 1)`.
struct AttnLanePartialBf16Core {
    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p
        QS_METAL_MIN_U16_ATTRS
    ) {
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
        using namespace metal;
        using namespace mpp::tensor_ops;

        typedef typename Binding::in_t::prologue_t TileOps;
        typedef typename Binding::in_t::node_t Loader;
        typedef typename Binding::store_t Store;

        constexpr int D = Loader::kD;
        constexpr int CK = Loader::kCK;
        constexpr int TK = Loader::kTK;

        const ushort lane = ushort(QS_HW_LANE_ID());
        const ushort sg = ushort(QS_HW_WARP_ID());
        const uint3 tgid = qs_tgid3;

        const int tile = int(tgid.z) * p.qs__op_sg + int(sg);
        if (tile >= p.qs__op_sga) return;
        const uint hk = tgid.x;
        const uint c = tgid.y;
        const int rp = 16 * p.qs__op_sga;

        const int64_t k_sh = TileOps::unpack_i64(p.qs__op_k_sh_lo, p.qs__op_k_sh_hi);
        const int64_t k_ss = TileOps::unpack_i64(p.qs__op_k_ss_lo, p.qs__op_k_ss_hi);
        const int64_t v_sh = TileOps::unpack_i64(p.qs__op_v_sh_lo, p.qs__op_v_sh_hi);
        const int64_t v_ss = TileOps::unpack_i64(p.qs__op_v_ss_lo, p.qs__op_v_ss_hi);

        const short qid = short(lane >> 2);
        const short fm = (qid & 4) | short((lane >> 1) & 3);
        const short fn = ((qid & 2) | short(lane & 1)) * 4;
        const int r0 = tile * 16 + fm;
        const int r1 = r0 + 8;
        const int n0 = (r0 < p.qs__op_gqa * p.qs__op_nq) ? p.qs__op_L : 0;
        const int n1 = (r1 < p.qs__op_gqa * p.qs__op_nq) ? p.qs__op_L : 0;

        tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tQ(
            const_cast<device bfloat*>(Loader::q_ptr(b)) + int64_t(hk) * p.qs__op_gqa * p.qs__op_nq * D,
            dextents<int32_t, 2>(D, p.qs__op_gqa * p.qs__op_nq));
        tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tK(
            const_cast<device bfloat*>(Loader::k_ptr(b)) + int64_t(hk) * k_sh,
            dextents<int32_t, 2>(D, p.qs__op_L),
            array<int32_t, 2>({1, int32_t(k_ss)}));
        tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tV(
            const_cast<device bfloat*>(Loader::v_ptr(b)) + int64_t(hk) * v_sh,
            dextents<int32_t, 2>(D, p.qs__op_L),
            array<int32_t, 2>({1, int32_t(v_ss)}));

        using p_tensor = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>;
        constexpr auto dS = matmul2d_descriptor(16, TK, D, false, true, false, matmul2d_descriptor::mode::multiply);
        constexpr auto dO = matmul2d_descriptor(16, 128, TK, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
        matmul2d<dS, execution_simdgroup> opS;
        matmul2d<dO, execution_simdgroup> opO;

        auto aQ = tQ.slice(0, tile * 16);
        auto bV0 = tV.slice(0, 0);
        auto Olo = opO.template get_destination_cooperative_tensor<p_tensor, decltype(bV0), float>();
        auto Ohi = opO.template get_destination_cooperative_tensor<p_tensor, decltype(bV0), float>();
        for (int i = 0; i < 64; ++i) {
            Olo[i] = 0.0f;
            Ohi[i] = 0.0f;
        }

        float m0 = -INFINITY, m1 = -INFINITY, l0 = 0.0f, l1 = 0.0f;
        const int kbeg = int(c) * CK;
        const int kend = min(kbeg + CK, p.qs__op_L);
        for (int kt = kbeg; kt < kend; kt += TK) {
            auto bK = tK.slice(0, kt);
            auto S = opS.template get_destination_cooperative_tensor<decltype(aQ), decltype(bK), float>();
            opS.run(aQ, bK, S);

            float s[TK / 2];
            for (int i = 0; i < TK / 2; ++i) {
                const int key = kt + (i >> 3) * 16 + fn + (i & 3);
                s[i] = (key < ((i & 4) ? n1 : n0)) ? (S[i] * p.qs__op_scale) : -INFINITY;
            }

            float x0 = -INFINITY, x1 = -INFINITY;
            for (int i = 0; i < TK / 2; ++i) {
                if (i & 4) x1 = max(x1, s[i]);
                else x0 = max(x0, s[i]);
            }
            x0 = max(x0, simd_shuffle_xor(x0, ushort(1)));
            x0 = max(x0, simd_shuffle_xor(x0, ushort(8)));
            x1 = max(x1, simd_shuffle_xor(x1, ushort(1)));
            x1 = max(x1, simd_shuffle_xor(x1, ushort(8)));

            const float nm0 = max(m0, x0), nm1 = max(m1, x1);
            const float f0 = qs_softmax_rescale_tile_fast_f32(x0, m0, nm0);
            const float f1 = qs_softmax_rescale_tile_fast_f32(x1, m1, nm1);

            float prob[TK / 2];
            for (int i = 0; i < TK / 2; ++i) {
                prob[i] = qs_softmax_prob_fast_f32(s[i], (i & 4) ? nm1 : nm0);
            }

            float y0 = 0.0f, y1 = 0.0f;
            for (int blk = 0; blk < TK / 16; ++blk) {
                y0 += (prob[blk * 8] + prob[blk * 8 + 1]) + (prob[blk * 8 + 2] + prob[blk * 8 + 3]);
                y1 += (prob[blk * 8 + 4] + prob[blk * 8 + 5]) + (prob[blk * 8 + 6] + prob[blk * 8 + 7]);
            }
            y0 += simd_shuffle_xor(y0, ushort(1));
            y0 += simd_shuffle_xor(y0, ushort(8));
            y1 += simd_shuffle_xor(y1, ushort(1));
            y1 += simd_shuffle_xor(y1, ushort(8));

            if (x0 != -INFINITY) { l0 = l0 * f0 + y0; m0 = nm0; }
            if (x1 != -INFINITY) { l1 = l1 * f1 + y1; m1 = nm1; }

            auto Pc = opS.template get_destination_cooperative_tensor<decltype(aQ), decltype(bK), half>();
            for (int i = 0; i < TK / 2; ++i) Pc[i] = half(prob[i]);
            auto Pin = opO.template get_left_input_cooperative_tensor<half, bfloat, float>(Pc);
            for (int i = 0; i < 64; ++i) {
                const float f = (i & 4) ? f1 : f0;
                Olo[i] *= f;
                Ohi[i] *= f;
            }

            auto bVlo = tV.slice(0, kt);
            auto bVhi = tV.slice(128, kt);
            opO.run(Pin, bVlo, Olo);
            opO.run(Pin, bVhi, Ohi);
        }

        device float* PO = Store::po_ptr(b);
        device float* PM = Store::pm_ptr(b);
        device float* PL = Store::pl_ptr(b);

        const int64_t base = (int64_t(hk) * p.qs__op_nch + int64_t(c)) * rp;
        for (int q = 0; q < 16; ++q) {
            device float* dst = PO + (base + tile * 16 + fm + (q & 1) * 8) * D + (q >> 1) * 16 + fn;
            *(device float4*)dst = float4(Olo[4 * q], Olo[4 * q + 1], Olo[4 * q + 2], Olo[4 * q + 3]);
            *(device float4*)(dst + 128) = float4(Ohi[4 * q], Ohi[4 * q + 1], Ohi[4 * q + 2], Ohi[4 * q + 3]);
        }
        if ((lane & 9) == 0) {
            PM[base + r0] = m0;
            PL[base + r0] = l0;
            PM[base + r1] = m1;
            PL[base + r1] = l1;
        }
#else
        (void)b;
        (void)p;
#endif
    }
};

/// Lane BF16 verify-tree tail core (`10,240 B <= 16 KiB` SMEM, zero mixed device/threadgroup `matmul2d` per `#488`).
/// `qT` is hoisted once before the `kt` loop (`-11.1%` vs standalone on M5 Ultra).
/// `Binding::in_t` = `QsChain<AttnNaxTilePrologue, AttnLaneTailLoaderD256, TreePathResolverHook>`.
/// Grid: `(hkv, ncb, w)`, TG: `(128, 1, 1)`.
struct AttnLaneTailBf16Core {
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
        typedef typename Binding::in_t::epilogue_t PathResolver;
        typedef typename Binding::store_t Store;

        constexpr int D = Loader::kD;
        constexpr int CK = Loader::kCK;
        constexpr int TK = Loader::kTK;
        constexpr int K_STAGE_ROWS = Loader::kKStageRows;
        constexpr int V_STAGE_ROWS = Loader::kVStageRows;

        const ushort lane = ushort(QS_HW_LANE_ID());
        const ushort tsg = ushort(QS_HW_WARP_ID());
        const uint tid = qs_tflat;
        const uint3 tgid = qs_tgid3;

        const uint hk = tgid.x;
        const uint cb = tgid.y;
        const uint node = tgid.z;

        const device int* paths = Loader::paths_ptr(b);
        const device int* depths = Loader::depths_ptr(b);
        const int depth = clamp(depths[node], 0, p.qs__op_maxd - 1);
        const int nmax = p.qs__op_P + depth + 1;

        const short qid = short(lane >> 2);
        const short fm = (qid & 4) | short((lane >> 1) & 3);
        const short fn = ((qid & 2) | short(lane & 1)) * 4;
        const int r0 = fm;
        const int r1 = fm + 8;
        const int n0 = (r0 < p.qs__op_gqa) ? nmax : 0;
        const int n1 = (r1 < p.qs__op_gqa) ? nmax : 0;

        // Static threadgroup SRAM layout (10,240 B total, 16-byte aligned):
        //   [0 .. 2048):    half myP[16 * 64]
        //   [2048 .. 10240): bfloat KV[16 * 256]
        threadgroup half* myP = reinterpret_cast<threadgroup half*>(smem_raw);
        threadgroup bfloat* KV = reinterpret_cast<threadgroup bfloat*>(smem_raw + 2048u);

        const int64_t k_sh = TileOps::unpack_i64(p.qs__op_k_sh_lo, p.qs__op_k_sh_hi);
        const int64_t k_ss = TileOps::unpack_i64(p.qs__op_k_ss_lo, p.qs__op_k_ss_hi);
        const int64_t v_sh = TileOps::unpack_i64(p.qs__op_v_sh_lo, p.qs__op_v_sh_hi);
        const int64_t v_ss = TileOps::unpack_i64(p.qs__op_v_ss_lo, p.qs__op_v_ss_hi);

        const device bfloat* kbase = Loader::k_ptr(b) + int64_t(hk) * k_sh;
        const device bfloat* vbase = Loader::v_ptr(b) + int64_t(hk) * v_sh;

        tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tQ(
            const_cast<device bfloat*>(Loader::q_ptr(b)) + (int64_t(hk) * p.qs__op_gqa * p.qs__op_W + int64_t(node)) * D,
            dextents<int32_t, 2>(D, p.qs__op_gqa),
            array<int32_t, 2>({1, int32_t(p.qs__op_W * D)}));
        tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tK16(
            KV, dextents<int32_t, 2>(D, K_STAGE_ROWS));
        tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tV32(
            KV, dextents<int32_t, 2>(128, V_STAGE_ROWS));
        tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tP(
            myP, dextents<int32_t, 2>(TK, 16));

        constexpr auto dS = matmul2d_descriptor(16, K_STAGE_ROWS, D, false, true, false, matmul2d_descriptor::mode::multiply);
        constexpr auto dO = matmul2d_descriptor(16, 128, V_STAGE_ROWS, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
        matmul2d<dS, execution_simdgroup> opS;
        matmul2d<dO, execution_simdgroup> opO;

        auto tP0 = tP.slice(0, 0);
        auto Olo = opO.template get_destination_cooperative_tensor<decltype(tP0), decltype(tV32), float>();
        auto Ohi = opO.template get_destination_cooperative_tensor<decltype(tP0), decltype(tV32), float>();
        for (int i = 0; i < 64; ++i) {
            Olo[i] = 0.0f;
            Ohi[i] = 0.0f;
        }

        float m0 = -INFINITY, m1 = -INFINITY, l0 = 0.0f, l1 = 0.0f;
        const int c0 = p.qs__op_PT / CK;
        const int c = c0 + int(cb);
        const int kbeg = max(c * CK, p.qs__op_PT);
        const int kend = min((c + 1) * CK, nmax);

        if (tsg == 0 && cb == 0 && p.qs__op_PT > c0 * CK) {
            const device float* POA = Loader::poa_ptr(b);
            const device float* PMA = Loader::pma_ptr(b);
            const device float* PLA = Loader::pla_ptr(b);
            const int64_t baseA = (int64_t(hk) * p.qs__op_ca + c0) * p.qs__op_rpa + int64_t(node);
            for (int q = 0; q < 16; ++q) {
                const int row = fm + (q & 1) * 8;
                if (row >= p.qs__op_gqa) continue;
                const device float* src = POA + (baseA + int64_t(row) * p.qs__op_W) * D + (q >> 1) * 16 + fn;
                for (int j = 0; j < 4; ++j) {
                    Olo[4 * q + j] = src[j];
                    Ohi[4 * q + j] = src[128 + j];
                }
            }
            if (r0 < p.qs__op_gqa) { m0 = PMA[baseA + int64_t(r0) * p.qs__op_W]; l0 = PLA[baseA + int64_t(r0) * p.qs__op_W]; }
            if (r1 < p.qs__op_gqa) { m1 = PMA[baseA + int64_t(r1) * p.qs__op_W]; l1 = PLA[baseA + int64_t(r1) * p.qs__op_W]; }
        }

        const uint stride_threads = uint(32 * p.qs__op_tsg);
        // #488: hoist Q once into register cooperative_tensor before the kt loop so opS.run(qT, tK16, S)
        // never mixes a device tensor with a threadgroup tensor and avoids reloading Q across kt tiles.
        auto qT = opS.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
        if (tsg == 0) {
            qT.load(tQ);
        }
        for (int kt = kbeg; kt < kend; kt += TK) {
            float sraw[TK / 2];
            for (int h = 0; h < TK / K_STAGE_ROWS; ++h) {
                threadgroup_barrier(mem_flags::mem_threadgroup);
                for (uint e = tid; e < uint(K_STAGE_ROWS * (D / 8)); e += stride_threads) {
                    const int row = int(e) / (D / 8);
                    const int col = (int(e) % (D / 8)) * 8;
                    const int logical_k = kt + h * K_STAGE_ROWS + row;
                    const int phys = PathResolver::resolve(logical_k, p.qs__op_P, nmax, node, p.qs__op_maxd, paths);
                    ((threadgroup vec<bfloat, 8>*)KV)[e] =
                        (phys >= 0) ? *(const device vec<bfloat, 8>*)(kbase + int64_t(phys) * k_ss + col) : vec<bfloat, 8>(0);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (tsg == 0) {
                    auto S = opS.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(qT)>, decltype(tK16), float>();
                    opS.run(qT, tK16, S);
                    for (int i = 0; i < 8; ++i) sraw[h * 8 + i] = S[i];
                }
            }

            if (tsg == 0) {
                float s[TK / 2];
                for (int i = 0; i < TK / 2; ++i) {
                    const int key = kt + (i >> 3) * 16 + fn + (i & 3);
                    s[i] = (key < ((i & 4) ? n1 : n0)) ? (sraw[i] * p.qs__op_scale) : -INFINITY;
                }

                float x0 = -INFINITY, x1 = -INFINITY;
                for (int i = 0; i < TK / 2; ++i) {
                    if (i & 4) x1 = max(x1, s[i]);
                    else x0 = max(x0, s[i]);
                }
                x0 = max(x0, simd_shuffle_xor(x0, ushort(1)));
                x0 = max(x0, simd_shuffle_xor(x0, ushort(8)));
                x1 = max(x1, simd_shuffle_xor(x1, ushort(1)));
                x1 = max(x1, simd_shuffle_xor(x1, ushort(8)));

                const float nm0 = max(m0, x0), nm1 = max(m1, x1);
                const float f0 = qs_softmax_rescale_tile_fast_f32(x0, m0, nm0);
                const float f1 = qs_softmax_rescale_tile_fast_f32(x1, m1, nm1);

                float prob[TK / 2];
                for (int i = 0; i < TK / 2; ++i) {
                    prob[i] = qs_softmax_prob_fast_f32(s[i], (i & 4) ? nm1 : nm0);
                }

                float y0 = 0.0f, y1 = 0.0f;
                for (int blk = 0; blk < TK / 16; ++blk) {
                    y0 += (prob[blk * 8] + prob[blk * 8 + 1]) + (prob[blk * 8 + 2] + prob[blk * 8 + 3]);
                    y1 += (prob[blk * 8 + 4] + prob[blk * 8 + 5]) + (prob[blk * 8 + 6] + prob[blk * 8 + 7]);
                }
                y0 += simd_shuffle_xor(y0, ushort(1));
                y0 += simd_shuffle_xor(y0, ushort(8));
                y1 += simd_shuffle_xor(y1, ushort(1));
                y1 += simd_shuffle_xor(y1, ushort(8));

                if (x0 != -INFINITY) { l0 = l0 * f0 + y0; m0 = nm0; }
                if (x1 != -INFINITY) { l1 = l1 * f1 + y1; m1 = nm1; }

                for (int f = 0; f < TK / 16; ++f) {
                    for (int i = 0; i < 4; ++i) {
                        myP[fm * TK + f * 16 + fn + i] = half(prob[f * 8 + i]);
                        myP[(fm + 8) * TK + f * 16 + fn + i] = half(prob[f * 8 + 4 + i]);
                    }
                }
                for (int i = 0; i < 64; ++i) {
                    const float f = (i & 4) ? f1 : f0;
                    Olo[i] *= f;
                    Ohi[i] *= f;
                }
            }

            for (int kv_half = 0; kv_half < TK / V_STAGE_ROWS; ++kv_half) {
                auto tPh = tP.slice(kv_half * V_STAGE_ROWS, 0);
                for (int hv = 0; hv < 2; ++hv) {
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    for (uint e = tid; e < uint(V_STAGE_ROWS * 16); e += stride_threads) {
                        const int row = int(e) / 16;
                        const int col = hv * 128 + (int(e) % 16) * 8;
                        const int logical_k = kt + kv_half * V_STAGE_ROWS + row;
                        const int phys = PathResolver::resolve(logical_k, p.qs__op_P, nmax, node, p.qs__op_maxd, paths);
                        ((threadgroup vec<bfloat, 8>*)KV)[e] =
                            (phys >= 0) ? *(const device vec<bfloat, 8>*)(vbase + int64_t(phys) * v_ss + col) : vec<bfloat, 8>(0);
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    if (tsg == 0) {
                        if (hv == 0) opO.run(tPh, tV32, Olo);
                        else opO.run(tPh, tV32, Ohi);
                    }
                }
            }
        }

        if (tsg != 0) return;
        device float* PO = Store::po_ptr(b);
        device float* PM = Store::pm_ptr(b);
        device float* PL = Store::pl_ptr(b);

        const int64_t base = ((int64_t(hk) * p.qs__op_ncb + int64_t(cb)) * p.qs__op_W + int64_t(node)) * 16;
        for (int q = 0; q < 16; ++q) {
            device float* dst = PO + (base + fm + (q & 1) * 8) * D + (q >> 1) * 16 + fn;
            *(device float4*)dst = float4(Olo[4 * q], Olo[4 * q + 1], Olo[4 * q + 2], Olo[4 * q + 3]);
            *(device float4*)(dst + 128) = float4(Ohi[4 * q], Ohi[4 * q + 1], Ohi[4 * q + 2], Ohi[4 * q + 3]);
        }
        if ((lane & 9) == 0) {
            PM[base + r0] = m0;
            PL[base + r0] = l0;
            PM[base + r1] = m1;
            PL[base + r1] = l1;
        }
#else
        (void)b;
        (void)p;
        (void)smem_raw;
#endif
    }
};

} // namespace qs_cores

#endif // QS_ATTN_LANE_BF16_CORE_QKH_HPP
