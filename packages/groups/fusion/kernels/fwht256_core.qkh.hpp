// SPDX-License-Identifier: Apache-2.0
// Portable C++14 Fwht256Core and EPI-01 (attnGateMulRot) hooks.
// 1 simdgroup = 32 lanes x 8 elements = 256 per block; zero threadgroup memory, zero barriers.
// Hooks are templated on narrowed `CtxT` (zero `#ifdef` guards); `Coord` filled by field name.
// Assembled after `qs_kernel.h` and the generated ABI header via `assemblePortableUnits`.

namespace qs_cores {

struct Fwht256Core {
    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p
        QS_METAL_ATTRS
    ) {
        const qs_u32 h = QS_BLOCK_IDX_X();
        const qs_u32 m = QS_BLOCK_IDX_Y();
        const qs_u32 lane = QS_HW_LANE_ID();
        const qs_u32 k_local = lane * 8u;
        const qs_u32 m_rows = p.qs__op_m_rows;
        const qs_u32 h_count = p.qs__op_h_count;

        float v[8];
#if defined(__clang__)
#pragma clang loop unroll(full)
#endif
        for (qs_u32 r = 0u; r < 8u; ++r) {
            typename Binding::Coord coord;
            coord.row_idx = m;
            coord.col_idx = k_local + r;
            coord.k_idx = m_rows;
            coord.batch_idx = 0u;
            coord.group_idx = h_count;
            coord.lane_idx = lane;
            coord.warp_idx = 0u;
            coord.row_len = 256u;
            coord.head_idx = h;
            v[r] = Binding::eval_in(b, p, coord);
        }

        // 3 in-register butterfly stages (strides 1, 2, 4).
#if defined(__clang__)
#pragma clang loop unroll(full)
#endif
        for (qs_u32 bit = 1u; bit < 8u; bit <<= 1u) {
#if defined(__clang__)
#pragma clang loop unroll(full)
#endif
            for (qs_u32 r = 0u; r < 8u; ++r) {
                if ((r & bit) == 0u) {
                    const float p0 = v[r];
                    const float q0 = v[r + bit];
                    v[r] = p0 + q0;
                    v[r + bit] = p0 - q0;
                }
            }
        }

        // 5 warp-shuffle stages (lane masks 1, 2, 4, 8, 16).
#if defined(__clang__)
#pragma clang loop unroll(full)
#endif
        for (qs_u32 lb = 1u; lb < 32u; lb <<= 1u) {
#if defined(__clang__)
#pragma clang loop unroll(full)
#endif
            for (qs_u32 r = 0u; r < 8u; ++r) {
                const float o = QS_SHFL_XOR_F32(v[r], lb);
                v[r] = ((lane & lb) != 0u) ? (o - v[r]) : (v[r] + o);
            }
        }

        // Exact 1 / sqrt(256) = 1/16 = 0x3D800000.
        const float inv_s256 = qs_bits_to_f32(0x3D800000u);
#if defined(__clang__)
#pragma clang loop unroll(full)
#endif
        for (qs_u32 r = 0u; r < 8u; ++r) {
            v[r] *= inv_s256;
        }

#if defined(__clang__)
#pragma clang loop unroll(full)
#endif
        for (qs_u32 r = 0u; r < 8u; ++r) {
            typename Binding::Coord coord;
            coord.row_idx = m;
            coord.col_idx = k_local + r;
            coord.k_idx = m_rows;
            coord.batch_idx = 0u;
            coord.group_idx = h_count;
            coord.lane_idx = lane;
            coord.warp_idx = 0u;
            coord.row_len = 256u;
            coord.head_idx = h;
            (void)Binding::eval_store(v[r], b, p, coord);
        }
    }
};

} // namespace qs_cores

namespace qs_hooks {

struct TransposedAttnGateLoader {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) {
        // ctx.k_idx = m_rows, ctx.head_idx = h, ctx.row_idx = m, ctx.col_idx = k_local + r.
        const qs_u64 a_off = ((qs_u64)ctx.head_idx * (qs_u64)ctx.k_idx + (qs_u64)ctx.row_idx) * 256ull + (qs_u64)ctx.col_idx;
        const qs_u64 q_off = (qs_u64)ctx.row_idx * (qs_u64)ctx.qs__op_q_stride + (qs_u64)ctx.head_idx * 512ull + 256ull + (qs_u64)ctx.col_idx;
        const float a = qs_f32_from_bf16_hw(ctx.qs__op_attn_out[a_off]);
        const float g = qs_f32_from_bf16_hw(ctx.qs__op_q_proj[q_off]);
        const float sig = 1.0f / (1.0f + qs_exp_f32(-g));
        return a * sig;
    }
};

struct SplitmixSignHook {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(float x, QS_CONST_REF(CtxT) ctx) {
        const qs_u64 k_global = (qs_u64)ctx.head_idx * 256ull + (qs_u64)ctx.col_idx;
        qs_u64 z = k_global + 0x9E3779B97F4A7C15ull;
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
        z = z ^ (z >> 31);
        const float sgn = ((z & 1ull) == 0ull) ? 1.0f : -1.0f;
        return x * sgn;
    }
};

struct StoreBf16RowElem {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(float v, QS_CONST_REF(CtxT) ctx) {
        // ctx.group_idx = h_count, ctx.row_idx = m, ctx.head_idx = h, ctx.col_idx = k_local + r.
        const qs_u64 out_off = (qs_u64)ctx.row_idx * (qs_u64)(ctx.group_idx * 256u) + (qs_u64)ctx.head_idx * 256ull + (qs_u64)ctx.col_idx;
        const qs_bf16 out = qs_bf16_from_f32_hw(v);
        ctx.qs__op_x_rot[out_off] = out;
        return out;
    }
};

} // namespace qs_hooks
