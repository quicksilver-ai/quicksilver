// SPDX-License-Identifier: Apache-2.0
// Portable C++14 hooks for DRF-04 (DFlash2 SwiGLU on split gate/up BF16 tensor).
// Composes with `qs_cores::MapCore`. Templated on narrowed `CtxT` (zero `#ifdef` guards).
// Assembled after `qs_kernel.h` and the generated ABI header via `assemblePortableUnits`.

namespace qs_hooks {

struct SplitGateUpSwigluLoader {
    enum { kStaticInter = 6144u };
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) {
        const qs_u32 inter = (kStaticInter != 0u) ? (qs_u32)kStaticInter : ctx.qs__op_inter;
        const qs_u32 t = ctx.col_idx / inter;
        const qs_u32 c = ctx.col_idx - t * inter;
        const qs_u64 row_base = (qs_u64)t * (qs_u64)(inter << 1u);
        const float g = qs_f32_from_bf16_hw(ctx.qs__op_gu[row_base + (qs_u64)c]);
        const float u = qs_f32_from_bf16_hw(ctx.qs__op_gu[row_base + (qs_u64)inter + (qs_u64)c]);
        return (g / (1.0f + qs_exp_f32(-g))) * u;
    }
};

struct StoreBf16HwElem {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(float v, QS_CONST_REF(CtxT) ctx) {
        const qs_bf16 out = qs_bf16_from_f32_hw(v);
        ctx.qs__op_act[ctx.col_idx] = out;
        return out;
    }
};

} // namespace qs_hooks
