// SPDX-License-Identifier: Apache-2.0
// Portable C++14 smoke hooks for quickgroup-fusion (Metal MSL, CUDA/NVPTX, AMD HIP, Host).
// Each hook is templated on its narrowed `CtxT` so hooks never vanish when multiple graphs
// share a translation unit, while `CheckSig` still enforces exact value types and Ctx fields.
// Assembled after `qs_kernel.h` and the generated ABI header via `assemblePortableUnits`.

namespace qs_hooks {

struct Bf16ElemLoader {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) {
        return qs_bf16_to_f32(ctx.qs__op_x_in[ctx.col_idx]);
    }
};

struct ScaleF32Hook {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(float x, QS_CONST_REF(CtxT) ctx) {
        return x * ctx.qs__op_scale;
    }
};

struct StoreBf16Elem {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(float v, QS_CONST_REF(CtxT) ctx) {
        const qs_bf16 out = qs_f32_to_bf16_rne(v);
        ctx.qs__op_out_buf[ctx.col_idx] = out;
        return out;
    }
};

} // namespace qs_hooks
