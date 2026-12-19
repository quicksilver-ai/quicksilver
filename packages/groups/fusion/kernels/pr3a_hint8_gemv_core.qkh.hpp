// SPDX-License-Identifier: Apache-2.0
// Portable C++14 FUS-2 PR 3a HINT8 decode rotate + pre-rotated GEMV cores (LIN-01).
// Implements `rotateH8X` (SplitMix64 + radix-2 FWHT256) and `gemvH8PreRotated` (served FAST=4:
// paired 2-block lookahead for M=1 K>=2048 and standard B256F/RF decode GEMV for M=1..16).
// All served shapes carry comptime (N, K) specialization (zero scalar params, minimal Metal attrs).
// Assembled after `qs_kernel.h` and the generated ABI header via `assemblePortableUnits`.

namespace qs_hooks {

#define QS_PR3A_DEFINE_ROT_LOADER(Name_, StaticK_)                                    \
    struct Name_ {                                                                    \
        QS_STATIC_CONSTEXPR qs_u32 kStaticK = (StaticK_);                             \
        template <typename CtxT>                                                      \
        static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(QS_CONST_REF(CtxT) ctx) {       \
            return ctx.qs__op_x[ctx.col_idx];                                         \
        }                                                                             \
    }

QS_PR3A_DEFINE_ROT_LOADER(Hint8RotateK1024Loader, 1024u);
QS_PR3A_DEFINE_ROT_LOADER(Hint8RotateK2048Loader, 2048u);
QS_PR3A_DEFINE_ROT_LOADER(Hint8RotateK4096Loader, 4096u);
#undef QS_PR3A_DEFINE_ROT_LOADER

struct Hint8RotateStore {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(qs_bf16 v, QS_CONST_REF(CtxT) ctx) {
        ctx.qs__op_x_rot[ctx.col_idx] = v;
        return v;
    }
};

#define QS_PR3A_DEFINE_GEMV_LOADER(Name_, Bm_, StaticN_, StaticK_, BBlk_, IsRow_, UsePair_) \
    struct Name_ {                                                                          \
        QS_STATIC_CONSTEXPR int kBm = (Bm_);                                                \
        QS_STATIC_CONSTEXPR int kN = (StaticN_);                                            \
        QS_STATIC_CONSTEXPR int kK = (StaticK_);                                            \
        QS_STATIC_CONSTEXPR int kBBlk = (BBlk_);                                            \
        QS_STATIC_CONSTEXPR bool kIsRowMode = (IsRow_);                                     \
        QS_STATIC_CONSTEXPR bool kUsePair = (UsePair_);                                     \
        template <typename CtxT>                                                            \
        static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(QS_CONST_REF(CtxT) ctx) {             \
            return ctx.qs__op_x_rot[ctx.col_idx];                                           \
        }                                                                                   \
    }

// qkvi (N=9856, K=2048, b256f)
QS_PR3A_DEFINE_GEMV_LOADER(Hint8GemvQkviM1PairLoader, 1, 9856, 2048, 256, false, true);
QS_PR3A_DEFINE_GEMV_LOADER(Hint8GemvQkviM8BaseLoader, 8, 9856, 2048, 256, false, false);
QS_PR3A_DEFINE_GEMV_LOADER(Hint8GemvQkviM16BaseLoader, 16, 9856, 2048, 256, false, false);
// qkvz (N=12288, K=2048, b256f)
QS_PR3A_DEFINE_GEMV_LOADER(Hint8GemvQkvzM1PairLoader, 1, 12288, 2048, 256, false, true);
QS_PR3A_DEFINE_GEMV_LOADER(Hint8GemvQkvzM8BaseLoader, 8, 12288, 2048, 256, false, false);
QS_PR3A_DEFINE_GEMV_LOADER(Hint8GemvQkvzM16BaseLoader, 16, 12288, 2048, 256, false, false);
// oproj (N=2048, K=4096, b256f + rf)
QS_PR3A_DEFINE_GEMV_LOADER(Hint8GemvOprojM1PairLoader, 1, 2048, 4096, 256, false, true);
QS_PR3A_DEFINE_GEMV_LOADER(Hint8GemvOprojM8BaseLoader, 8, 2048, 4096, 256, false, false);
QS_PR3A_DEFINE_GEMV_LOADER(Hint8GemvOprojM16BaseLoader, 16, 2048, 4096, 256, false, false);
QS_PR3A_DEFINE_GEMV_LOADER(Hint8GemvOprojRfM1PairLoader, 1, 2048, 4096, 256, true, true);
QS_PR3A_DEFINE_GEMV_LOADER(Hint8GemvOprojRfM8B128Loader, 8, 2048, 4096, 128, true, false);
// ple_kv (N=10240, K=1024, b256f)
QS_PR3A_DEFINE_GEMV_LOADER(Hint8GemvPleKvM1BaseLoader, 1, 10240, 1024, 256, false, false);
QS_PR3A_DEFINE_GEMV_LOADER(Hint8GemvPleKvM8BaseLoader, 8, 10240, 1024, 256, false, false);
QS_PR3A_DEFINE_GEMV_LOADER(Hint8GemvPleKvM16BaseLoader, 16, 10240, 1024, 256, false, false);
// mtp_fc (N=2048, K=2048, b256f)
QS_PR3A_DEFINE_GEMV_LOADER(Hint8GemvMtpFcM1PairLoader, 1, 2048, 2048, 256, false, true);
QS_PR3A_DEFINE_GEMV_LOADER(Hint8GemvMtpFcM2BaseLoader, 2, 2048, 2048, 256, false, false);
#undef QS_PR3A_DEFINE_GEMV_LOADER

struct Hint8GemvStore {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(qs_bf16 v, QS_CONST_REF(CtxT) ctx) {
        ctx.qs__op_y[ctx.col_idx] = v;
        return v;
    }
};

} // namespace qs_hooks

namespace qs_cores {

#if defined(__METAL_VERSION__)

template <int Bm, int StaticN, int StaticK, int BBlk, bool IsRowMode, bool UsePair>
struct Hint8GemvImpl;

template <int Bm, int StaticN, int StaticK, int BBlk, bool IsRowMode>
struct Hint8GemvImpl<Bm, StaticN, StaticK, BBlk, IsRowMode, true> {
    static QS_DEVICE QS_FORCEINLINE void run(
        const device bfloat* x_rot,
        const device int8_t* wq,
        const device float* ws,
        device bfloat* y,
        uint tg_x,
        uint sgi,
        uint lane
    ) {
        constexpr int NSG = 4;
        constexpr int LPR = BBlk / 16;
        constexpr int BASE_ROWS_SG = 32 / LPR;
        constexpr int BN = NSG * BASE_ROWS_SG;
        constexpr int N = StaticN;
        constexpr int K = StaticK;
        constexpr int nb = K / BBlk;

        const int row_in_sg = int(lane) / LPR;
        const int lk = int(lane) & (LPR - 1);
        const int n_tg = int(tg_x) * BN;

        const int n_row = n_tg + int(sgi) * BASE_ROWS_SG + row_in_sg;
        const bool live_n = n_row < N;
        const int n_safe = metal::min(n_row, N - 1);
        const device int8_t* w_row = wq + size_t(n_safe) * size_t(K);

        float acc[Bm];
#pragma clang loop unroll(full)
        for (int m = 0; m < Bm; ++m) acc[m] = 0.0f;

        if (nb > 0) {
            uint4 w4_c0 = *(const device uint4*)(w_row + lk * 16);
            float ws_c0 = IsRowMode ? 0.0f : ws[size_t(n_safe)];
            uint4 w4_c1 = uint4(0);
            float ws_c1 = 0.0f;
            if (1 < nb) {
                w4_c1 = *(const device uint4*)(w_row + BBlk + lk * 16);
                if (!IsRowMode) ws_c1 = ws[size_t(N) + size_t(n_safe)];
            }
            for (int b = 0; b < nb; b += 2) {
                uint4 w4_n0 = uint4(0);
                uint4 w4_n1 = uint4(0);
                float ws_n0 = 0.0f;
                float ws_n1 = 0.0f;
                if (b + 2 < nb) {
                    const int k_n0 = (b + 2) * BBlk + lk * 16;
                    w4_n0 = *(const device uint4*)(w_row + k_n0);
                    if (!IsRowMode) ws_n0 = ws[size_t(b + 2) * size_t(N) + size_t(n_safe)];
                }
                if (b + 3 < nb) {
                    const int k_n1 = (b + 3) * BBlk + lk * 16;
                    w4_n1 = *(const device uint4*)(w_row + k_n1);
                    if (!IsRowMode) ws_n1 = ws[size_t(b + 3) * size_t(N) + size_t(n_safe)];
                }
                {
                    const int k = b * BBlk + lk * 16;
                    const float4 w0 = float4(as_type<char4>(w4_c0.x));
                    const float4 w1 = float4(as_type<char4>(w4_c0.y));
                    const float4 w2 = float4(as_type<char4>(w4_c0.z));
                    const float4 w3 = float4(as_type<char4>(w4_c0.w));
#pragma clang loop unroll(full)
                    for (int m = 0; m < Bm; ++m) {
                        const device uint4* xu = (const device uint4*)(x_rot + size_t(m) * size_t(K) + k);
                        const uint4 u0 = xu[0];
                        const uint4 u1 = xu[1];
                        const float4 x0_f = float4(as_type<vec<bfloat, 4>>(u0.xy));
                        const float4 x1_f = float4(as_type<vec<bfloat, 4>>(u0.zw));
                        const float4 x2_f = float4(as_type<vec<bfloat, 4>>(u1.xy));
                        const float4 x3_f = float4(as_type<vec<bfloat, 4>>(u1.zw));
                        const float d = metal::dot(x0_f, w0) + metal::dot(x1_f, w1)
                                      + metal::dot(x2_f, w2) + metal::dot(x3_f, w3);
                        if (IsRowMode) {
                            acc[m] += d;
                        } else {
                            acc[m] = metal::fma(d, ws_c0, acc[m]);
                        }
                    }
                }
                if (b + 1 < nb) {
                    const int k1 = (b + 1) * BBlk + lk * 16;
                    const float4 w0 = float4(as_type<char4>(w4_c1.x));
                    const float4 w1 = float4(as_type<char4>(w4_c1.y));
                    const float4 w2 = float4(as_type<char4>(w4_c1.z));
                    const float4 w3 = float4(as_type<char4>(w4_c1.w));
#pragma clang loop unroll(full)
                    for (int m = 0; m < Bm; ++m) {
                        const device uint4* xu = (const device uint4*)(x_rot + size_t(m) * size_t(K) + k1);
                        const uint4 u0 = xu[0];
                        const uint4 u1 = xu[1];
                        const float4 x0_f = float4(as_type<vec<bfloat, 4>>(u0.xy));
                        const float4 x1_f = float4(as_type<vec<bfloat, 4>>(u0.zw));
                        const float4 x2_f = float4(as_type<vec<bfloat, 4>>(u1.xy));
                        const float4 x3_f = float4(as_type<vec<bfloat, 4>>(u1.zw));
                        const float d = metal::dot(x0_f, w0) + metal::dot(x1_f, w1)
                                      + metal::dot(x2_f, w2) + metal::dot(x3_f, w3);
                        if (IsRowMode) {
                            acc[m] += d;
                        } else {
                            acc[m] = metal::fma(d, ws_c1, acc[m]);
                        }
                    }
                }
                w4_c0 = w4_n0;
                w4_c1 = w4_n1;
                if (!IsRowMode) {
                    ws_c0 = ws_n0;
                    ws_c1 = ws_n1;
                }
            }
        }

#pragma clang loop unroll(full)
        for (int m = 0; m < Bm; ++m) {
#pragma clang loop unroll(full)
            for (ushort off = 1; off < ushort(LPR); off <<= 1) {
                acc[m] += simd_shuffle_xor(acc[m], off);
            }
        }

        if (lk == 0 && live_n) {
            const float w_scale = IsRowMode ? ws[n_row] : 1.0f;
#pragma clang loop unroll(full)
            for (int m = 0; m < Bm; ++m) {
                if (IsRowMode) {
                    y[size_t(m) * size_t(N) + size_t(n_row)] = bfloat(acc[m] * w_scale);
                } else {
                    y[size_t(m) * size_t(N) + size_t(n_row)] = bfloat(acc[m]);
                }
            }
        }
    }
};

template <int Bm, int StaticN, int StaticK, int BBlk, bool IsRowMode>
struct Hint8GemvImpl<Bm, StaticN, StaticK, BBlk, IsRowMode, false> {
    static QS_DEVICE QS_FORCEINLINE void run(
        const device bfloat* x_rot,
        const device int8_t* wq,
        const device float* ws,
        device bfloat* y,
        uint tg_x,
        uint sgi,
        uint lane
    ) {
        constexpr int NSG = 4;
        constexpr int LPR = BBlk / 16;
        constexpr int ROWS_SG = 32 / LPR;
        constexpr int BN = NSG * ROWS_SG;
        constexpr int N = StaticN;
        constexpr int K = StaticK;
        constexpr int nb = K / BBlk;

        const int row_in_sg = int(lane) / LPR;
        const int lk = int(lane) & (LPR - 1);
        const int n_tg = int(tg_x) * BN;

        const int n_row = n_tg + int(sgi) * ROWS_SG + row_in_sg;
        const bool live_n = n_row < N;
        const int n_safe = metal::min(n_row, N - 1);
        const device int8_t* w_row = wq + size_t(n_safe) * size_t(K);

        float acc[Bm];
#pragma clang loop unroll(full)
        for (int m = 0; m < Bm; ++m) acc[m] = 0.0f;

        for (int b = 0; b < nb; ++b) {
            const int k = b * BBlk + lk * 16;
            const uint4 w4 = *(const device uint4*)(w_row + k);
            const float4 w0 = float4(as_type<char4>(w4.x));
            const float4 w1 = float4(as_type<char4>(w4.y));
            const float4 w2 = float4(as_type<char4>(w4.z));
            const float4 w3 = float4(as_type<char4>(w4.w));
            const float w_scale = IsRowMode ? 0.0f : ws[size_t(b) * size_t(N) + size_t(n_safe)];
#pragma clang loop unroll(full)
            for (int m = 0; m < Bm; ++m) {
                const device uint4* xu = (const device uint4*)(x_rot + size_t(m) * size_t(K) + k);
                const uint4 u0 = xu[0];
                const uint4 u1 = xu[1];
                const float4 x0_f = float4(as_type<vec<bfloat, 4>>(u0.xy));
                const float4 x1_f = float4(as_type<vec<bfloat, 4>>(u0.zw));
                const float4 x2_f = float4(as_type<vec<bfloat, 4>>(u1.xy));
                const float4 x3_f = float4(as_type<vec<bfloat, 4>>(u1.zw));
                const float d = metal::dot(x0_f, w0) + metal::dot(x1_f, w1)
                              + metal::dot(x2_f, w2) + metal::dot(x3_f, w3);
                if (IsRowMode) {
                    acc[m] += d;
                } else {
                    acc[m] = metal::fma(d, w_scale, acc[m]);
                }
            }
        }

#pragma clang loop unroll(full)
        for (int m = 0; m < Bm; ++m) {
#pragma clang loop unroll(full)
            for (ushort off = 1; off < ushort(LPR); off <<= 1) {
                acc[m] += simd_shuffle_xor(acc[m], off);
            }
        }

        if (lk == 0 && live_n) {
            const float w_scale = IsRowMode ? ws[n_row] : 1.0f;
#pragma clang loop unroll(full)
            for (int m = 0; m < Bm; ++m) {
                if (IsRowMode) {
                    y[size_t(m) * size_t(N) + size_t(n_row)] = bfloat(acc[m] * w_scale);
                } else {
                    y[size_t(m) * size_t(N) + size_t(n_row)] = bfloat(acc[m]);
                }
            }
        }
    }
};

#endif // __METAL_VERSION__

/// LIN-01 Part A: SplitMix64 sign flip + radix-2 FWHT-256 activation rotation (bf16 -> bf16).
/// Grid: `(K / 1024, M, 1)` threadgroups, TG: `(128, 1, 1)`, 0 B SMEM, minimal Metal attrs.
struct Hint8RotateCore {
    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p
        QS_METAL_NAX_ATTRS
    ) {
#if defined(__METAL_VERSION__)
        typedef typename Binding::in_t Loader;
        constexpr int H_BLK = 256;
        constexpr int NSG = 4;
        constexpr int RR = H_BLK / 32;
        constexpr int K = int(Loader::kStaticK);
        constexpr int NB = K / H_BLK;

        const uint sgi = QS_HW_WARP_ID();
        const uint lane = QS_HW_LANE_ID();
        const int seg = int(QS_BLOCK_IDX_X()) * NSG + int(sgi);
        const int m = int(QS_BLOCK_IDX_Y());
        if (seg >= NB) return;

        const size_t row = size_t(m) * size_t(K);
        const int k0 = seg * H_BLK + int(lane) * RR;
        const device bfloat* x_row = reinterpret_cast<const device bfloat*>(b.qs__op_x) + row;
        device bfloat* out_row = reinterpret_cast<device bfloat*>(b.qs__op_x_rot) + row;

        float v[RR];
#pragma clang loop unroll(full)
        for (int r = 0; r < RR; ++r) {
            const ulong idx = ulong(k0 + r);
            ulong z = idx + 0x9E3779B97F4A7C15ul;
            z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ul;
            z = (z ^ (z >> 27)) * 0x94D049BB133111EBul;
            z = z ^ (z >> 31);
            const float sgn = (z & 1ul) == 0ul ? 1.0f : -1.0f;
            v[r] = float(x_row[size_t(k0 + r)]) * sgn;
        }

#pragma clang loop unroll(full)
        for (int bit = 1; bit < H_BLK; bit <<= 1) {
            if (bit < RR) {
#pragma clang loop unroll(full)
                for (int r = 0; r < RR; ++r) {
                    if ((r & bit) == 0) {
                        const float p_val = v[r];
                        const float q2 = v[r + bit];
                        v[r] = p_val + q2;
                        v[r + bit] = p_val - q2;
                    }
                }
            } else {
                const ushort lb = ushort(bit / RR);
#pragma clang loop unroll(full)
                for (int r = 0; r < RR; ++r) {
                    const float o = simd_shuffle_xor(v[r], lb);
                    v[r] = (lane & lb) != 0 ? o - v[r] : v[r] + o;
                }
            }
        }

        const float c = 0.0625f; // 1.0f / sqrt(256.0f)
#pragma clang loop unroll(full)
        for (int r = 0; r < RR; ++r) v[r] *= c;

#pragma clang loop unroll(full)
        for (int r = 0; r < RR; r += 2) {
            *(device vec<bfloat, 2>*)(out_row + size_t(k0 + r)) = vec<bfloat, 2>(bfloat(v[r]), bfloat(v[r + 1]));
        }
        (void)p;
#else
        (void)b;
        (void)p;
#endif
    }
};

/// LIN-01 Part B: HINT8 pre-rotated decode GEMV (B256F / RF, FAST=4, comptime N/K, zero scalars).
/// Grid: `(ceil(N / BN), 1, 1)` threadgroups, TG: `(128, 1, 1)`, 0 B SMEM, minimal Metal attrs.
struct Hint8GemvCore {
    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p
        QS_METAL_NAX_ATTRS
    ) {
#if defined(__METAL_VERSION__)
        typedef typename Binding::in_t Loader;
        Hint8GemvImpl<Loader::kBm, Loader::kN, Loader::kK, Loader::kBBlk, Loader::kIsRowMode, Loader::kUsePair>::run(
            reinterpret_cast<const device bfloat*>(b.qs__op_x_rot),
            reinterpret_cast<const device int8_t*>(b.qs__op_wq),
            reinterpret_cast<const device float*>(b.qs__op_ws),
            reinterpret_cast<device bfloat*>(b.qs__op_y),
            QS_BLOCK_IDX_X(),
            QS_HW_WARP_ID(),
            QS_HW_LANE_ID()
        );
        (void)p;
#else
        (void)b;
        (void)p;
#endif
    }
};

} // namespace qs_cores
