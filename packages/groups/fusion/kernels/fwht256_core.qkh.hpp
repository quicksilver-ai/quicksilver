// SPDX-License-Identifier: Apache-2.0
// Portable C++14 Fwht256Core and Block256MapCore primitives (shared `qs_fwht` helpers live in `qs_kernel.h`).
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

        qs_fwht::fwht256_in_reg(v, lane);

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

// ── X1 Block256MapCore: Register-resident 1-warp (32 lanes x 8 elems) H256 FWHT + in-block absmax quant ──
// Minimal Metal attributes (`QS_METAL_MIN_ATTRS`): 1 warp per 256-element block, zero shared memory.
// SplitMix64 sign flip is an explicit declared input hook (`SplitmixBlockSignHook`);
// in-block absmax reduction computes `sv = max(amax / 127.0f, floor_s)` and writes `out_scales[blk]`.
struct Block256MapCore {
    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p
        QS_METAL_MIN_ATTRS
    ) {
        const qs_u32 blk = QS_BLOCK_IDX_X();
        const qs_u32 lane = QS_HW_LANE_ID();
        if (lane >= 32u) return;
        const qs_u32 blk_base = blk * 256u;
        if (blk_base >= p.qs__op_total_elems) return;

        typename Binding::Coord coord;
        coord.row_idx = blk;
        coord.batch_idx = 0u;
        coord.group_idx = blk;
        coord.lane_idx = lane;
        coord.warp_idx = 0u;
        coord.row_len = 256u;
        coord.head_idx = blk;

        // 1. Load 8 contiguous elements per lane (plus optional declared SplitMix64 sign hook)
        // and track non-finite elements for the served qNaN row-scale policy.
        float v[8];
        bool local_nonfinite = false;
#if defined(__clang__)
#pragma clang loop unroll(full)
#endif
        for (qs_u32 r = 0u; r < 8u; ++r) {
            const qs_u32 idx = blk_base + lane * 8u + r;
            coord.col_idx = idx;
            coord.k_idx = lane * 8u + r;
            const float x_val = (idx < p.qs__op_total_elems) ? Binding::eval_in(b, p, coord) : 0.0f;
            if (!qs_fwht::isfinite_f32(x_val)) local_nonfinite = true;
            v[r] = x_val;
        }
        const bool row_nonfinite = (qs_simd32_or_u32_precise(local_nonfinite ? 1u : 0u) != 0u);

        // 2. Single-owner orthonormal FWHT-256 (exact 1/16 scale).
        qs_fwht::fwht256_in_reg(v, lane);

        // 3. Single-owner served Block-256 absmax scale + reciprocal + non-finite qNaN policy.
        const qs_fwht::Block256QuantScale q = qs_fwht::block256_quant_scale(v, p.qs__op_floor_s, row_nonfinite);
        if (lane == 0u) {
            b.qs__op_out_scales[blk] = q.sv;
        }

        // 4. Multiply by precise reciprocal and store via declared block encoder + RNE int8 store epilogue.
#if defined(__clang__)
#pragma clang loop unroll(full)
#endif
        for (qs_u32 r = 0u; r < 8u; ++r) {
            const qs_u32 idx = blk_base + lane * 8u + r;
            if (idx < p.qs__op_total_elems) {
                coord.col_idx = idx;
                coord.k_idx = lane * 8u + r;
                (void)Binding::eval_store(v[r] * q.inv, b, p, coord);
            }
        }
    }
};

} // namespace qs_cores

namespace qs_hooks {

struct SplitmixSignHook {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(float x, QS_CONST_REF(CtxT) ctx) {
        const qs_u64 k_global = (qs_u64)ctx.head_idx * 256ull + (qs_u64)ctx.col_idx;
        return x * qs_fwht::splitmix64_sign(k_global);
    }
};

/// Declared SplitMix64 sign option for flat block-256 streams (`k_in_row = (blk % blocks_per_row) * 256 + k_idx`).
struct SplitmixBlockSignHook {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(float x, QS_CONST_REF(CtxT) ctx) {
        const qs_u32 blk_in_row = (ctx.qs__op_blocks_per_row != 0u)
            ? (ctx.group_idx % ctx.qs__op_blocks_per_row)
            : 0u;
        const qs_u32 k_in_row = blk_in_row * 256u + ctx.k_idx;
        return x * qs_fwht::splitmix64_sign((qs_u64)k_in_row);
    }
};

/// Block-encoder identity stage chaining Block256MapCore output into `QuantI8Block256Store`.
struct Fwht256BlockEncoder {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(float scaled, QS_CONST_REF(CtxT) ctx) {
        (void)ctx;
        return scaled;
    }
};

/// Round-to-nearest-even symmetric INT8 block-256 store (shares `qs_fwht::quant_i8_elem` with MOE-11).
struct QuantI8Block256Store {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_i8 apply(float scaled, QS_CONST_REF(CtxT) ctx) {
        const qs_i8 q8 = qs_fwht::quant_i8_elem(scaled);
        ctx.qs__op_out_i8[ctx.col_idx] = q8;
        return q8;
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

struct StoreF16RowElem {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_f16 apply(float v, QS_CONST_REF(CtxT) ctx) {
        // ctx.group_idx = h_count, ctx.row_idx = m, ctx.head_idx = h, ctx.col_idx = k_local + r.
        const qs_u64 out_off = (qs_u64)ctx.row_idx * (qs_u64)(ctx.group_idx * 256u) + (qs_u64)ctx.head_idx * 256ull + (qs_u64)ctx.col_idx;
        const qs_f16 out = qs_f16_from_f32_hw(v);
        ctx.qs__op_x_rot[out_off] = out;
        return out;
    }
};

} // namespace qs_hooks
