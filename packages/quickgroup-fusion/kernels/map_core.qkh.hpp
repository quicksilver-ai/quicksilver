// SPDX-License-Identifier: Apache-2.0
// Portable C++14 MapCore template for quickgroup-fusion (Metal MSL, CUDA/NVPTX, AMD HIP).
// Strictly C++14: zero runtime branches, zero function pointers, zero-overhead empty hooks.
// Assembled after `qs_kernel.h` and the generated ABI header via `assemblePortableUnits`.

namespace qs_cores {

struct MapCore {
    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p
        QS_METAL_ATTRS
    ) {
        const qs_u32 idx = QS_BLOCK_IDX_X() * QS_BLOCK_DIM_X() + QS_THREAD_IDX_X();
        if (idx >= p.qs__op_total_elems) return;
        typename Binding::Coord coord;
        coord.row_idx = 0u;
        coord.col_idx = idx;
        coord.k_idx = 0u;
        coord.batch_idx = 0u;
        coord.group_idx = 0u;
        coord.lane_idx = QS_LANE_ID();
        coord.warp_idx = QS_WARP_ID();
        coord.row_len = p.qs__op_total_elems;
        coord.head_idx = 0u;
        const float v = Binding::eval_in(b, p, coord);
        (void)Binding::eval_store(v, b, p, coord);
    }

    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void runPartitioned(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p,
        qs_u32 local_tg,
        qs_u32 branch_tgs
        QS_METAL_ATTRS
    ) {
        const qs_u32 bdx = QS_BLOCK_DIM_X();
        const qs_u64 stride = (qs_u64)branch_tgs * (qs_u64)bdx;
        if (stride == 0ull) return;
        const qs_u64 total = (qs_u64)p.qs__op_total_elems;
        for (qs_u64 idx64 = (qs_u64)local_tg * (qs_u64)bdx + (qs_u64)QS_THREAD_IDX_X();
             idx64 < total;
             idx64 += stride)
        {
            const qs_u32 idx = (qs_u32)idx64;
            typename Binding::Coord coord;
            coord.row_idx = 0u;
            coord.col_idx = idx;
            coord.k_idx = 0u;
            coord.batch_idx = 0u;
            coord.group_idx = 0u;
            coord.lane_idx = QS_LANE_ID();
            coord.warp_idx = QS_WARP_ID();
            coord.row_len = p.qs__op_total_elems;
            coord.head_idx = 0u;
            const float v = Binding::eval_in(b, p, coord);
            (void)Binding::eval_store(v, b, p, coord);
        }
    }
};

// Portable typed-smem + minimal_tidx MapCore smoke core covering all 9 SmemElemType variants
// across Metal 3.2/4.0, CUDA/NVPTX, AMD HIP, and C++14 host ABI verification.
struct TypedSmemMapCore {
    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p,
        QS_SHARED_PTR(qs_u8) s_u8,
        QS_SHARED_PTR(qs_i8) s_i8,
        QS_SHARED_PTR(qs_u16) s_u16,
        QS_SHARED_PTR(qs_native_f16) s_f16,
        QS_SHARED_PTR(qs_native_bf16) s_bf16,
        QS_SHARED_PTR(qs_u32) s_u32,
        QS_SHARED_PTR(qs_i32) s_i32,
        QS_SHARED_PTR(float) s_f32,
        QS_SHARED_PTR(qs_atomic_u32) s_au32
        QS_METAL_MIN_TIDX_ATTRS
    ) {
        const qs_u32 tid = QS_THREAD_IDX_FLAT();
        const qs_u32 idx = QS_BLOCK_IDX_X() * 32u + tid;
        if (tid < 32u) {
            s_u8[tid] = (qs_u8)tid;
            s_i8[tid] = (qs_i8)tid;
            s_u16[tid] = (qs_u16)tid;
#if defined(__METAL_VERSION__)
            s_f16[tid] = half(tid);
            atomic_store_explicit(&s_au32[tid], tid, memory_order_relaxed);
#else
            s_f16[tid].bits = (qs_u16)tid;
            s_au32[tid] = tid;
#endif
            s_bf16[tid] = qs_f32_to_nbf16((float)tid);
            s_u32[tid] = tid;
            s_i32[tid] = (qs_i32)tid;
            s_f32[tid] = (float)tid;
        }
        QS_BARRIER_TG();
        if (idx >= p.qs__op_total_elems) return;
        const qs_u32 peer = (tid ^ 1u) & 31u;
#if defined(__METAL_VERSION__)
        const float f16_v = float(s_f16[peer]);
        const qs_u32 au_v = atomic_load_explicit(&s_au32[peer], memory_order_relaxed);
#else
        const float f16_v = qs_f16_to_f32(s_f16[peer]);
        const qs_u32 au_v = s_au32[peer];
#endif
        const float mix = (float)s_u8[peer] + (float)s_i8[peer] + (float)s_u16[peer] +
            f16_v + qs_nbf16_to_f32(s_bf16[peer]) + (float)s_u32[peer] + (float)s_i32[peer] +
            s_f32[peer] + (float)au_v;
        typename Binding::Coord coord;
        coord.row_idx = 0u;
        coord.col_idx = idx;
        coord.k_idx = 0u;
        coord.batch_idx = 0u;
        coord.group_idx = 0u;
        coord.lane_idx = QS_HW_LANE_ID();
        coord.warp_idx = QS_HW_WARP_ID();
        coord.row_len = p.qs__op_total_elems;
        coord.head_idx = 0u;
        const float v = Binding::eval_in(b, p, coord) + mix;
        (void)Binding::eval_store(v, b, p, coord);
    }
};

} // namespace qs_cores
