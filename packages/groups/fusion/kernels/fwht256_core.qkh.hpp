// SPDX-License-Identifier: Apache-2.0
// Single-owner portable C++14 FWHT-256 + SplitMix64 sign + Block256MapCore / Fwht256Core primitives.
// 1 simdgroup = 32 lanes x 8 elements = 256 per block; zero threadgroup memory, zero barriers.
// Hooks are templated on narrowed `CtxT` (zero `#ifdef` guards); `Coord` filled by field name.
// Assembled after `qs_kernel.h` and the generated ABI header via `assemblePortableUnits`.

#ifndef QS_FWHT256_HELPERS_DEFINED
#define QS_FWHT256_HELPERS_DEFINED
namespace qs_fwht {

/// Single-owner SplitMix64 deterministic +/-1 sign generator (matches served HINT8 rotation).
QS_FUNC QS_FORCEINLINE float splitmix64_sign(qs_u64 k_global) {
    qs_u64 z = k_global + 0x9E3779B97F4A7C15ull;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    z = z ^ (z >> 31);
    return ((z & 1ull) == 0ull) ? 1.0f : -1.0f;
}

/// Single-owner 32-lane x 8-elem register-resident orthonormal FWHT-256 (exact 1/16 = 0x3D800000).
#if defined(__METAL_VERSION__)
QS_FUNC QS_FORCEINLINE void fwht256_in_reg(thread float (&v)[8], qs_u32 lane) {
#else
QS_FUNC QS_FORCEINLINE void fwht256_in_reg(float (&v)[8], qs_u32 lane) {
#endif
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
}

} // namespace qs_fwht
#endif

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

        // 1. Load 8 contiguous elements per lane (plus optional declared SplitMix64 sign hook).
        float v[8];
#if defined(__clang__)
#pragma clang loop unroll(full)
#endif
        for (qs_u32 r = 0u; r < 8u; ++r) {
            const qs_u32 idx = blk_base + lane * 8u + r;
            coord.col_idx = idx;
            coord.k_idx = lane * 8u + r;
            v[r] = (idx < p.qs__op_total_elems) ? Binding::eval_in(b, p, coord) : 0.0f;
        }

        // 2. Single-owner orthonormal FWHT-256 (exact 1/16 scale).
        qs_fwht::fwht256_in_reg(v, lane);

        // 3. In-block absmax reduction across all 256 rotated elements (matches served block-256 quant math).
        float local_amax = 0.0f;
#if defined(__clang__)
#pragma clang loop unroll(full)
#endif
        for (qs_u32 r = 0u; r < 8u; ++r) {
            local_amax = qs_fmax(local_amax, qs_fabs(v[r]));
        }
        const float amax = qs_simd32_max_precise(local_amax);
        const float sv = qs_fmax(amax / 127.0f, p.qs__op_floor_s);
        if (lane == 0u) {
            b.qs__op_out_scales[blk] = sv;
        }

        // 4. Scale & store via declared block encoder + RNE int8 store epilogue.
#if defined(__clang__)
#pragma clang loop unroll(full)
#endif
        for (qs_u32 r = 0u; r < 8u; ++r) {
            const qs_u32 idx = blk_base + lane * 8u + r;
            if (idx < p.qs__op_total_elems) {
                coord.col_idx = idx;
                coord.k_idx = lane * 8u + r;
                (void)Binding::eval_store(v[r] / sv, b, p, coord);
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

/// Declared SplitMix64 sign option for flat block-256 streams (`k_global = col_idx % row_stride`).
struct SplitmixBlockSignHook {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(float x, QS_CONST_REF(CtxT) ctx) {
        return x * qs_fwht::splitmix64_sign((qs_u64)ctx.col_idx);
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

/// Round-to-nearest-even symmetric INT8 block-256 store (matches served `StoreQuantI8` RNE math).
struct QuantI8Block256Store {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_i8 apply(float scaled, QS_CONST_REF(CtxT) ctx) {
        const qs_i8 q8 = qs_round_rne_clamp_i8(scaled);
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

} // namespace qs_hooks
