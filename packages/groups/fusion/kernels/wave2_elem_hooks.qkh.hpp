// SPDX-License-Identifier: Apache-2.0
// Portable C++14 Wave 2A Elementwise / Gating hooks for `qs_cores::MapCore` (Metal MSL, CUDA/NVPTX, AMD HIP, Host).
// Zero standalone kernels: every op composes with existing `MapCore` and `smoke_bf16_hooks` (`Bf16ElemLoader`,
// `ScaleF32Hook`, `StoreBf16Elem`) while reusing single-owner `qs_silu_precise_f32`, `qs_sigmoid_precise_f32`, `qs_softplus_thresh20_precise_f32`
// from `qs_kernel.h`.
// Assembled after `qs_kernel.h` and the generated ABI header via `assemblePortableUnits`.

namespace qs_hooks {

struct Wave2SiluF32Hook {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(float x, QS_CONST_REF(CtxT) ctx) {
        (void)ctx;
        return qs_silu_precise_f32(x);
    }
};

struct Wave2TwoSigmoidF32Hook {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(float x, QS_CONST_REF(CtxT) ctx) {
        (void)ctx;
        return 2.0f * qs_sigmoid_precise_f32(x);
    }
};

struct Wave2SwigluSplitLoader {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) {
        const qs_u32 inter = ctx.qs__op_inter;
        const qs_u32 row = ctx.col_idx / inter;
        const qs_u32 col = ctx.col_idx - row * inter;
        const qs_u64 base = (qs_u64)row * (qs_u64)(inter << 1u);
        const float g = qs_bf16_to_f32(ctx.qs__op_gate_up[base + (qs_u64)col]);
        const float u = qs_bf16_to_f32(ctx.qs__op_gate_up[base + (qs_u64)inter + (qs_u64)col]);
        return qs_silu_precise_f32(g) * u;
    }
};

struct Wave2ClampedSwigluLoader {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) {
        float g = qs_bf16_to_f32(ctx.qs__op_gate[ctx.col_idx]);
        float u = qs_bf16_to_f32(ctx.qs__op_up[ctx.col_idx]);
        const float limit = ctx.qs__op_limit;
        if (limit > 0.0f) {
            g = qs_min_f32(g, limit);
            u = qs_clamp_f32(u, -limit, limit);
        }
        return qs_silu_precise_f32(g) * u;
    }
};

struct Wave2SharedExpertGateAddLoader {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) {
        const qs_u32 s = ctx.col_idx / ctx.qs__op_hidden;
        const float g = qs_sigmoid_precise_f32(qs_bf16_to_f32(ctx.qs__op_sg_logit[s]));
        return qs_bf16_to_f32(ctx.qs__op_routed[ctx.col_idx]) + g * qs_bf16_to_f32(ctx.qs__op_shared_down[ctx.col_idx]);
    }
};

struct Wave2BroadcastRowF32Loader {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) {
        return ctx.qs__op_s_row[ctx.col_idx % ctx.qs__op_m_rows];
    }
};

struct Wave2StoreF32Elem {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(float v, QS_CONST_REF(CtxT) ctx) {
        ctx.qs__op_s_blk[ctx.col_idx] = v;
        return v;
    }
};

struct Wave2BroadcastRowBf16Loader {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) {
        return qs_bf16_to_f32(ctx.qs__op_src_row[ctx.col_idx % ctx.qs__op_cols]);
    }
};

struct Wave2GdnCompactALoader {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) {
        const float av = qs_bf16_to_f32(ctx.qs__op_a_raw[ctx.col_idx]);
        return -(qs_softplus_thresh20_precise_f32(av) + 0.05f);
    }
};

struct Wave2GdnCompactTeeStore {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(float g_val, QS_CONST_REF(CtxT) ctx) {
        const float bv = qs_bf16_to_f32(ctx.qs__op_b_raw[ctx.col_idx]);
        ctx.qs__op_g_out[ctx.col_idx] = g_val;
        ctx.qs__op_beta_out[ctx.col_idx] = qs_sigmoid_precise_f32(bv);
        return g_val;
    }
};

struct Wave2GdnHfBetaLoader {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) {
        return qs_bf16_to_f32(ctx.qs__op_b_sep[ctx.col_idx]);
    }
};

struct Wave2GdnHfGatesTeeStore {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(float b_sep_val, QS_CONST_REF(CtxT) ctx) {
        const qs_u32 hv = ctx.qs__op_hv;
        const qs_u32 t = ctx.col_idx / hv;
        const qs_u32 h = ctx.col_idx - t * hv;
        float av;
        float bv;
        if (ctx.qs__op_packed_ba != 0u) {
            const qs_u64 row = (qs_u64)t * (qs_u64)(hv << 1u);
            bv = qs_bf16_to_f32(ctx.qs__op_a_or_ba[row + (qs_u64)h]);
            av = qs_bf16_to_f32(ctx.qs__op_a_or_ba[row + (qs_u64)(hv + h)]);
        } else {
            av = qs_bf16_to_f32(ctx.qs__op_a_or_ba[ctx.col_idx]);
            bv = b_sep_val;
        }
        const float sp = qs_softplus_thresh20_precise_f32(av + qs_bf16_to_f32(ctx.qs__op_dt_bias[h]));
        const float g_val = -qs_exp_precise_f32(ctx.qs__op_a_log[h]) * sp;
        ctx.qs__op_g_out[ctx.col_idx] = g_val;
        ctx.qs__op_beta_out[ctx.col_idx] = qs_sigmoid_precise_f32(bv);
        return g_val;
    }
};

} // namespace qs_hooks
