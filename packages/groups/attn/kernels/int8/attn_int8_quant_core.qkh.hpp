// SPDX-License-Identifier: Apache-2.0
// Composable Apple Metal 3.2+ symmetric block INT8 activation/key quantization KGDAG core (`0 B` SMEM).
// Ported verbatim from turbonax `src/dit/int8_attn_quant.metal`:
//   - One simdgroup per `ROWS`-row block of `[B, H, L, D]` BF16 input (with optional per-channel `mean [B, H, D]`),
//     emitting row-contiguous INT8 codes `[B, H, L, D]` and float32 block scales `[B * H * ceilDiv(L, ROWS)]`.
//   - Swappable loader hooks select `(D, ROWS, HAS_MEAN, DIVIDE)` without duplicating core code:
//       - `AttnInt8QuantQ1D128Loader`     (`D=128, ROWS=1,  HAS_MEAN=false, DIVIDE=true`)  -> Flash-INT8 Q
//       - `AttnInt8QuantK32D128MeanLoader`(`D=128, ROWS=32, HAS_MEAN=true,  DIVIDE=true`)  -> Flash-INT8 K
//       - `AttnInt8QuantQ64D256Loader`    (`D=256, ROWS=64, HAS_MEAN=false, DIVIDE=false`) -> 256-Q8 Q (WM=4)
//       - `AttnInt8QuantQ32D256Loader`    (`D=256, ROWS=32, HAS_MEAN=false, DIVIDE=false`) -> 256-Q8 Q (WM=2)
//       - `AttnInt8QuantK32D256MeanLoader`(`D=256, ROWS=32, HAS_MEAN=true,  DIVIDE=false`) -> 256-Q8 K
// Assembled after `qs_kernel.h` and the generated ABI header via `assemblePortableUnits`.

#ifndef QS_ATTN_INT8_QUANT_CORE_QKH_HPP
#define QS_ATTN_INT8_QUANT_CORE_QKH_HPP

#if defined(__METAL_VERSION__)
#include <metal_stdlib>
#include <metal_simdgroup>
#endif

namespace qs_hooks {

#if defined(__METAL_VERSION__)
template <int D_VAL, bool HAS_MEAN_VAL>
struct AttnInt8QuantMeanHelper {
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE float4 load(QS_CONST_REF(Bindings) b, uint bh, uint lane, int c4, int u) {
        (void)b; (void)bh; (void)lane; (void)c4; (void)u;
        return float4(0.0f);
    }
};

template <int D_VAL>
struct AttnInt8QuantMeanHelper<D_VAL, true> {
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE float4 load(QS_CONST_REF(Bindings) b, uint bh, uint lane, int c4, int u) {
        const device bfloat* m = reinterpret_cast<const device bfloat*>(b.qs__op_mean);
        const size_t off = (size_t)bh * (size_t)D_VAL + (size_t)lane * 4ul * (size_t)c4 + (size_t)(4 * u);
        return float4(float(m[off + 0]), float(m[off + 1]), float(m[off + 2]), float(m[off + 3]));
    }
};
#endif

template <int D_VAL, int ROWS_VAL, bool HAS_MEAN_VAL, bool DIVIDE_VAL>
struct AttnInt8QuantLoaderBase {
    QS_STATIC_CONSTEXPR int kD = D_VAL;
    QS_STATIC_CONSTEXPR int kRows = ROWS_VAL;
    QS_STATIC_CONSTEXPR bool kHasMean = HAS_MEAN_VAL;
    QS_STATIC_CONSTEXPR bool kDivide = DIVIDE_VAL;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) {
        return qs_bf16_to_f32(ctx.qs__op_x[(size_t)ctx.col_idx]);
    }

#if defined(__METAL_VERSION__)
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE const device bfloat* x_ptr(QS_CONST_REF(Bindings) b) {
        return reinterpret_cast<const device bfloat*>(b.qs__op_x);
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE float4 load_mean4(QS_CONST_REF(Bindings) b, uint bh, uint lane, int c4, int u) {
        return AttnInt8QuantMeanHelper<D_VAL, HAS_MEAN_VAL>::load(b, bh, lane, c4, u);
    }
#endif
};

#if defined(__METAL_VERSION__)
#define QS_ATTN_I8Q_METAL_METHODS(DV, RV, HM, DIV) \
    template <typename Bindings> \
    static QS_DEVICE QS_FORCEINLINE const device bfloat* x_ptr(QS_CONST_REF(Bindings) b) { \
        return AttnInt8QuantLoaderBase<(DV), (RV), (HM), (DIV)>::x_ptr(b); \
    } \
    template <typename Bindings> \
    static QS_DEVICE QS_FORCEINLINE float4 load_mean4(QS_CONST_REF(Bindings) b, uint bh, uint lane, int c4, int u) { \
        return AttnInt8QuantLoaderBase<(DV), (RV), (HM), (DIV)>::load_mean4(b, bh, lane, c4, u); \
    }
#else
#define QS_ATTN_I8Q_METAL_METHODS(DV, RV, HM, DIV)
#endif

#define QS_DEFINE_ATTN_I8Q_LOADER(NAME, DV, RV, HM, DIV) \
struct NAME { \
    QS_STATIC_CONSTEXPR int kD = (DV); \
    QS_STATIC_CONSTEXPR int kRows = (RV); \
    QS_STATIC_CONSTEXPR bool kHasMean = (HM); \
    QS_STATIC_CONSTEXPR bool kDivide = (DIV); \
    template <typename CtxT> \
    static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) { \
        return AttnInt8QuantLoaderBase<(DV), (RV), (HM), (DIV)>::apply(ctx); \
    } \
    QS_ATTN_I8Q_METAL_METHODS(DV, RV, HM, DIV) \
};

QS_DEFINE_ATTN_I8Q_LOADER(AttnInt8QuantQ1D128Loader, 128, 1, false, true)
QS_DEFINE_ATTN_I8Q_LOADER(AttnInt8QuantK32D128MeanLoader, 128, 32, true, true)
QS_DEFINE_ATTN_I8Q_LOADER(AttnInt8QuantQ64D256Loader, 256, 64, false, false)
QS_DEFINE_ATTN_I8Q_LOADER(AttnInt8QuantQ32D256Loader, 256, 32, false, false)
QS_DEFINE_ATTN_I8Q_LOADER(AttnInt8QuantK32D256MeanLoader, 256, 32, true, false)
#undef QS_DEFINE_ATTN_I8Q_LOADER
#undef QS_ATTN_I8Q_METAL_METHODS

struct AttnInt8QuantStore {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_i8 apply(float v, QS_CONST_REF(CtxT) ctx) {
        const qs_i8 q = (qs_i8)v;
        ctx.qs__op_q[(size_t)ctx.col_idx] = q;
        return q;
    }

#if defined(__METAL_VERSION__)
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE device int8_t* q_ptr(QS_CONST_REF(Bindings) b) {
        return reinterpret_cast<device int8_t*>(b.qs__op_q);
    }
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE device float* scales_ptr(QS_CONST_REF(Bindings) b) {
        return reinterpret_cast<device float*>(b.qs__op_scales);
    }
#endif
};

} // namespace qs_hooks

namespace qs_cores {

/// Symmetric per-block INT8 quantizer (`0 B` SMEM).
/// Grid: `(ceilDiv(B * H * ceilDiv(L, ROWS), sg_per_tg), 1, 1)`, TG: `(sg_per_tg * 32, 1, 1)`.
struct AttnInt8QuantCore {
#if defined(__METAL_VERSION__)
    static QS_DEVICE QS_FORCEINLINE int64_t unpack_i64(qs_u32 lo, qs_u32 hi) {
        return (int64_t)(((uint64_t)hi << 32u) | (uint64_t)lo);
    }
#endif

    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p
        QS_METAL_MIN_ATTRS
    ) {
#if defined(__METAL_VERSION__)
        using namespace metal;

        typedef typename Binding::in_t Loader;
        typedef typename Binding::store_t Store;

        constexpr int D = Loader::kD;
        constexpr int ROWS = Loader::kRows;
        constexpr bool DIVIDE = Loader::kDivide;
        constexpr int C4 = D / 128;
        constexpr bool KEEP = (ROWS * C4) <= 32;

        const uint B = p.qs__op_B;
        const uint Hx = p.qs__op_H;
        const uint L = p.qs__op_L;
        const uint sg_per_tg = p.qs__op_sg_per_tg;
        const uint nb = (L + uint(ROWS) - 1u) / uint(ROWS);
        const uint id = QS_BLOCK_IDX_X() * sg_per_tg + QS_HW_WARP_ID();
        if (id >= B * Hx * nb) return;

        const uint bh = id / nb;
        const uint blk = id % nb;
        const uint lane = QS_HW_LANE_ID();
        const int r0 = int(blk) * ROWS;
        const int nr = (ROWS == 1) ? 1 : min(int(L) - r0, ROWS);

        const int64_t s0 = unpack_i64(p.qs__op_s0_lo, p.qs__op_s0_hi);
        const int64_t s1 = unpack_i64(p.qs__op_s1_lo, p.qs__op_s1_hi);
        const int64_t rs = unpack_i64(p.qs__op_s2_lo, p.qs__op_s2_hi);
        const int64_t cs = unpack_i64(p.qs__op_s3_lo, p.qs__op_s3_hi);
        const bool contig = (p.qs__op_contig != 0u);

        const device bfloat* x = Loader::x_ptr(b);
        const device bfloat* base = contig
            ? (x + ((size_t)bh * (size_t)L + (size_t)r0) * (size_t)D + (size_t)lane * 4ul * (size_t)C4)
            : (x + (int64_t)(bh / Hx) * s0 + (int64_t)(bh % Hx) * s1 + (int64_t)r0 * rs + (int64_t)lane * 4l * (int64_t)C4 * cs);

        auto load4 = [&](int t, int u) __attribute__((always_inline)) -> float4 {
            if (contig) {
                return float4(*(const device vec<bfloat, 4>*)(base + (size_t)t * (size_t)D + (size_t)(4 * u)));
            }
            if (cs == 1) {
                const int64_t off = (int64_t)t * rs + (int64_t)(4 * u);
                return float4(float(base[off + 0]), float(base[off + 1]), float(base[off + 2]), float(base[off + 3]));
            }
            const int64_t off = (int64_t)t * rs;
            return float4(
                float(base[off + (int64_t)(4 * u + 0) * cs]),
                float(base[off + (int64_t)(4 * u + 1) * cs]),
                float(base[off + (int64_t)(4 * u + 2) * cs]),
                float(base[off + (int64_t)(4 * u + 3) * cs]));
        };

        float4 m[C4];
        #pragma clang loop unroll(full)
        for (int u = 0; u < C4; ++u) {
            m[u] = Loader::load_mean4(b, bh, lane, C4, u);
        }

        float4 y[KEEP ? (ROWS * C4) : 1];
        float amax = 0.0f;
        for (int t = 0; t < nr; ++t) {
            #pragma clang loop unroll(full)
            for (int u = 0; u < C4; ++u) {
                const float4 v = load4(t, u) - m[u];
                if (KEEP) y[KEEP ? (t * C4 + u) : 0] = v;
                amax = max(amax, max(max(fabs(v.x), fabs(v.y)), max(fabs(v.z), fabs(v.w))));
            }
        }
        amax = simd_max(amax);
        const float sc = max(amax, p.qs__op_eps) / 127.0f;
        const float inv = 1.0f / sc;

        device int8_t* ob = Store::q_ptr(b) + ((size_t)bh * (size_t)L + (size_t)r0) * (size_t)D + (size_t)lane * 4ul * (size_t)C4;
        for (int t = 0; t < nr; ++t) {
            #pragma clang loop unroll(full)
            for (int u = 0; u < C4; ++u) {
                const float4 v = KEEP ? y[t * C4 + u] : (load4(t, u) - m[u]);
                const float4 scaled = DIVIDE ? (v / sc) : (v * inv);
                *(device char4*)(ob + (size_t)t * (size_t)D + (size_t)(4 * u)) =
                    char4(clamp(int4(rint(scaled)), int4(-127), int4(127)));
            }
        }
        if (lane == 0u) Store::scales_ptr(b)[id] = sc;
#else
        (void)b;
        (void)p;
#endif
    }
};

} // namespace qs_cores

#endif // QS_ATTN_INT8_QUANT_CORE_QKH_HPP
