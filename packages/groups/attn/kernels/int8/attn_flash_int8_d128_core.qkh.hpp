// SPDX-License-Identifier: Apache-2.0
// Composable Apple Metal 4.0 NAX General Flash-INT8 Attention KGDAG core (`Int8QuantLayout.q8_qkv`, `D=128`, `0 B` SMEM).
// Ported verbatim from turbonax `src/dit/int8_attn.metal`:
//   - Full INT8 Q (per-row scale), smoothed INT8 K (per-32-key-block scale), INT8 P (per-block row max),
//     and per-channel INT8 V (`vm`). Both Q@K^T (`16x32x128`) and P@V (`16x128x32`) run on the NAX INT8 tensor unit.
//   - Zero threadgroup memory (`0 B <= 16 KiB`), zero mixed device/threadgroup `matmul2d` operands (`#488` compliant:
//     `qT` and `pT` are register cooperative tensors, `ksl`/`vsl` are device tensors).
//   - Swappable store hooks emit token-major `[LQ, H, 128]` in BF16 (`AttnFlashInt8Bf16Store`) or FP16 (`AttnFlashInt8F16Store`).
// Assembled after `qs_kernel.h` and `attn_tiles.qkh.hpp`.

#ifndef QS_ATTN_FLASH_INT8_D128_CORE_QKH_HPP
#define QS_ATTN_FLASH_INT8_D128_CORE_QKH_HPP

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
#include <metal_stdlib>
#include <metal_simdgroup>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#endif

namespace qs_hooks {

struct AttnFlashInt8D128QkvLoader {
    QS_STATIC_CONSTEXPR int kD = 128;
    QS_STATIC_CONSTEXPR int kBK = 32;
    QS_STATIC_CONSTEXPR int kSM = 16;
    QS_STATIC_CONSTEXPR int kNSG = 4;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_i8 apply(qs_i8 x, QS_CONST_REF(CtxT) ctx) {
        (void)x;
        return ctx.qs__op_qi[(size_t)ctx.col_idx];
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE const device int8_t* qi_ptr(QS_CONST_REF(Bindings) b) {
        return reinterpret_cast<const device int8_t*>(b.qs__op_qi);
    }
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE const device int8_t* ki_ptr(QS_CONST_REF(Bindings) b) {
        return reinterpret_cast<const device int8_t*>(b.qs__op_ki);
    }
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE const device int8_t* vi_ptr(QS_CONST_REF(Bindings) b) {
        return reinterpret_cast<const device int8_t*>(b.qs__op_vi);
    }
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE const device float* qs_ptr(QS_CONST_REF(Bindings) b) {
        return reinterpret_cast<const device float*>(b.qs__op_qs);
    }
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE const device float* ks_ptr(QS_CONST_REF(Bindings) b) {
        return reinterpret_cast<const device float*>(b.qs__op_ks);
    }
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE const device float* vm_ptr(QS_CONST_REF(Bindings) b) {
        return reinterpret_cast<const device float*>(b.qs__op_vm);
    }
#endif
};

struct AttnFlashInt8Bf16Store {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(float v, QS_CONST_REF(CtxT) ctx) {
        const qs_bf16 out = qs_f32_to_bf16_rne(v);
        ctx.qs__op_out[(size_t)ctx.col_idx] = out;
        return out;
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void store4(
        QS_CONST_REF(Bindings) b,
        size_t elem_off,
        float4 vals
    ) {
        device bfloat* o = reinterpret_cast<device bfloat*>(b.qs__op_out);
        *(device metal::vec<bfloat, 4>*)(o + elem_off) =
            metal::vec<bfloat, 4>(bfloat(vals.x), bfloat(vals.y), bfloat(vals.z), bfloat(vals.w));
    }
#endif
};

struct AttnFlashInt8F16Store {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_f16 apply(float v, QS_CONST_REF(CtxT) ctx) {
        qs_f16 out;
        out.bits = (qs_u16)(v != 0.0f);
        ctx.qs__op_out[(size_t)ctx.col_idx] = out;
        return out;
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void store4(
        QS_CONST_REF(Bindings) b,
        size_t elem_off,
        float4 vals
    ) {
        device half* o = reinterpret_cast<device half*>(b.qs__op_out);
        *(device metal::vec<half, 4>*)(o + elem_off) =
            metal::vec<half, 4>(half(vals.x), half(vals.y), half(vals.z), half(vals.w));
    }
#endif
};

} // namespace qs_hooks

namespace qs_cores {

/// General Flash-INT8 NAX SDPA core (`D=128`, `SM=16`, `BK=32`, `NSG=4`, `0 B` SMEM).
/// `Binding::in_t` = `QsChain<AttnNaxTileI8Prologue, AttnFlashInt8D128QkvLoader, QsIdentityEpilogue>`.
/// Grid: `(ceilDiv(LQ, 64), H, 1)`, TG: `(128, 1, 1)`.
struct AttnFlashInt8D128Core {
    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p
        QS_METAL_MIN_ATTRS
    ) {
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
        using namespace metal;
        using namespace mpp::tensor_ops;

        typedef typename Binding::in_t::node_t Loader;
        typedef typename Binding::store_t Store;

        constexpr int D = Loader::kD;
        constexpr int BK = Loader::kBK;
        constexpr int SM = Loader::kSM;
        constexpr int NSG = Loader::kNSG;
        constexpr int NS = SM / 8;
        constexpr int SC = SM * BK / 32;
        constexpr int OC = SM * D / 32;

        const int H = p.qs__op_H;
        const int LQ = p.qs__op_LQ;
        const int L = p.qs__op_L;
        const int KVH = p.qs__op_KVH;
        const int NB = (L + BK - 1) / BK;
        const float scale_log2e = p.qs__op_scale_log2e;

        const uint lane = QS_HW_LANE_ID();
        const uint sg = QS_HW_WARP_ID();
        const int head = int(QS_BLOCK_IDX_Y());
        const int kvh = head / (H / KVH);
        const int q0 = int(QS_BLOCK_IDX_X()) * (SM * NSG) + int(sg) * SM;

        tensor<device int8_t, dextents<int, 2>, tensor_inline> Qt(
            const_cast<device int8_t*>(Loader::qi_ptr(b)) + (size_t)head * (size_t)LQ * (size_t)D,
            dextents<int, 2>(D, LQ));
        tensor<device int8_t, dextents<int, 2>, tensor_inline> Kt(
            const_cast<device int8_t*>(Loader::ki_ptr(b)) + (size_t)kvh * (size_t)L * (size_t)D,
            dextents<int, 2>(D, L));
        tensor<device int8_t, dextents<int, 2>, tensor_inline> Vt(
            const_cast<device int8_t*>(Loader::vi_ptr(b)) + (size_t)kvh * (size_t)L * (size_t)D,
            dextents<int, 2>(D, L));

        constexpr auto dS = matmul2d_descriptor(SM, BK, D, false, true, false, matmul2d_descriptor::mode::multiply);
        matmul2d<dS, execution_simdgroup> opS;
        constexpr auto dO = matmul2d_descriptor(SM, D, BK, false, false, false, matmul2d_descriptor::mode::multiply);
        matmul2d<dO, execution_simdgroup> opO;

        auto qsl = Qt.template slice<D, SM>(0, q0);
        auto ks0 = Kt.template slice<D, BK>(0, 0);
        auto vs0 = Vt.template slice<D, BK>(0, 0);
        auto qT = opS.template get_left_input_cooperative_tensor<int8_t, int8_t, int32_t>();
        qT.load(qsl);
        auto sT = opS.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(qT)>, decltype(ks0), int32_t>();
        auto pT = opO.template get_left_input_cooperative_tensor<int8_t, int8_t, int32_t>();
        auto oT = opO.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(pT)>, decltype(vs0), int32_t>();

        const int rb = int((lane >> 1) & 3u) + 4 * int((lane >> 4) & 1u);
        const int cb = 4 * int(lane & 1u) + 8 * int((lane >> 3) & 1u);

        float of[OC];
        #pragma clang loop unroll(full)
        for (int i = 0; i < OC; ++i) of[i] = 0.0f;

        const device float* qs = Loader::qs_ptr(b);
        const device float* ks = Loader::ks_ptr(b);
        const device float* vm = Loader::vm_ptr(b);

        float qsc[NS], m[NS], l[NS];
        #pragma clang loop unroll(full)
        for (int r = 0; r < NS; ++r) {
            const int row = q0 + rb + 8 * r;
            qsc[r] = (row < LQ) ? (qs[(size_t)head * (size_t)LQ + (size_t)row] * scale_log2e) : 0.0f;
            m[r] = -INFINITY;
            l[r] = 0.0f;
        }

        const device float* kbs = ks + (size_t)kvh * (size_t)NB;
        const float LOG127 = 6.98868468677f;

        for (int kb = 0; kb < NB; ++kb) {
            const int k0 = kb * BK;
            auto ksl = Kt.template slice<D, BK>(0, k0);
            opS.run(qT, ksl, sT);
            if (k0 + BK > L) {
                #pragma clang loop unroll(full)
                for (int g = 0; g < SC; g += 4) {
                    const int col = k0 + cb + 16 * ((g >> 3) & 1);
                    #pragma clang loop unroll(full)
                    for (int e = 0; e < 4; ++e) {
                        if (col + e >= L) sT[g + e] = INT_MIN;
                    }
                }
            }

            int imx[NS];
            #pragma clang loop unroll(full)
            for (int r = 0; r < NS; ++r) imx[r] = INT_MIN;
            #pragma clang loop unroll(full)
            for (int g = 0; g < SC; ++g) {
                const int sl = ((g >> 2) & 1) + 2 * (g >> 4);
                imx[sl] = max(imx[sl], sT[g]);
            }

            const float kscale = kbs[kb];
            float c[NS], off[NS], fac[NS], bs[NS];
            int rs[NS];
            #pragma clang loop unroll(full)
            for (int r = 0; r < NS; ++r) {
                int t = max(imx[r], simd_shuffle_xor(imx[r], ushort(1)));
                t = max(t, simd_shuffle_xor(t, ushort(8)));
                c[r] = qsc[r] * kscale;
                const float mb = float(t) * c[r];
                const float mn = max(m[r], mb);
                fac[r] = qs_softmax_rescale_zero_exp2_f32(m[r], mn);
                bs[r] = qs_softmax_rescale_zero_exp2_f32(mb, mn);
                m[r] = mn;
                off[r] = LOG127 - mb;
                rs[r] = 0;
            }

            #pragma clang loop unroll(full)
            for (int g = 0; g < SC; ++g) {
                const int sl = ((g >> 2) & 1) + 2 * (g >> 4);
                const int pv = (sT[g] == INT_MIN) ? 0 : int(rint(qs_softmax_rescale_zero_exp2_f32(fma(float(sT[g]), c[sl], off[sl]), 0.0f)));
                rs[sl] += pv;
                pT[g] = int8_t(pv);
            }

            #pragma clang loop unroll(full)
            for (int r = 0; r < NS; ++r) {
                int t = rs[r] + simd_shuffle_xor(rs[r], ushort(1));
                t += simd_shuffle_xor(t, ushort(8));
                l[r] = fma(l[r], fac[r], float(t) * bs[r]);
            }

            auto vsl = Vt.template slice<D, BK>(0, k0);
            opO.run(pT, vsl, oT);
            #pragma clang loop unroll(full)
            for (int i = 0; i < OC; ++i) {
                const int sl = ((i >> 2) & 1) + 2 * (i >> 6);
                of[i] = fma(of[i], fac[sl], float(oT[i]) * bs[sl]);
            }
        }

        #pragma clang loop unroll(full)
        for (int g = 0; g < OC; g += 4) {
            const int slot = ((g >> 2) & 1) + 2 * (g >> 6);
            const int row = q0 + rb + 8 * slot;
            const int col = cb + 16 * ((g >> 3) & 7);
            if (row < LQ) {
                const float4 vc = max(*(const device float4*)(vm + (size_t)kvh * (size_t)D + (size_t)col), float4(1e-20f)) * (1.0f / (127.0f * l[slot]));
                const size_t out_off = ((size_t)row * (size_t)H + (size_t)head) * (size_t)D + (size_t)col;
                Store::store4(b, out_off, float4(of[g] * vc.x, of[g + 1] * vc.y, of[g + 2] * vc.z, of[g + 3] * vc.w));
            }
        }
#else
        (void)b;
        (void)p;
#endif
    }
};

} // namespace qs_cores

#endif // QS_ATTN_FLASH_INT8_D128_CORE_QKH_HPP
