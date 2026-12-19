// SPDX-License-Identifier: Apache-2.0
// Portable C++14 FUS-2 PR 3a HINT4L grouped MoE GEMV cores (MOE-15: moeGroupedGemvHint4lB256).
// Implements served Stage-1 (N=1024, K=2048, S1_REUSE=0, CNT1_FAST=0) and Stage-2
// (N=2048, K=512, S2_ITERS=2, H4_S2_REUSE=2, APPLY_SCORE=1) with 0 B SMEM.
// Assembled after `qs_kernel.h` and the generated ABI header via `assemblePortableUnits`.

namespace qs_hooks {

struct Hint4lMoeS1N1024K2048Loader {
    QS_STATIC_CONSTEXPR int kN = 1024;
    QS_STATIC_CONSTEXPR int kK = 2048;
    QS_STATIC_CONSTEXPR int kTop = 8;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(QS_CONST_REF(CtxT) ctx) {
        return ctx.qs__op_x_rot[ctx.col_idx];
    }
};

struct Hint4lMoeS2N2048K512I2Loader {
    QS_STATIC_CONSTEXPR int kN = 2048;
    QS_STATIC_CONSTEXPR int kK = 512;
    QS_STATIC_CONSTEXPR int kTop = 8;
    QS_STATIC_CONSTEXPR int kS2Iters = 2;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(QS_CONST_REF(CtxT) ctx) {
        return ctx.qs__op_x_rot[ctx.col_idx];
    }
};

struct Hint4lMoeStore {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(qs_bf16 v, QS_CONST_REF(CtxT) ctx) {
        ctx.qs__op_y[ctx.col_idx] = v;
        return v;
    }
};

} // namespace qs_hooks

namespace qs_cores {

#if defined(__METAL_VERSION__)

constant float QS_PR3A_HINT4_LUT_G16_F32[256] = {
    -36.0f, -27.0f, -21.0f, -16.0f, -12.0f,  -9.0f,  -5.0f,  -2.0f,   2.0f,   5.0f,   9.0f,  12.0f,  16.0f,  21.0f,  27.0f,  36.0f,
    -42.0f, -32.0f, -25.0f, -19.0f, -14.0f, -10.0f,  -6.0f,  -2.0f,   2.0f,   6.0f,  10.0f,  14.0f,  19.0f,  25.0f,  32.0f,  42.0f,
    -48.0f, -36.0f, -28.0f, -22.0f, -16.0f, -11.0f,  -7.0f,  -2.0f,   2.0f,   7.0f,  11.0f,  16.0f,  22.0f,  28.0f,  36.0f,  48.0f,
    -54.0f, -41.0f, -32.0f, -25.0f, -19.0f, -13.0f,  -8.0f,  -3.0f,   3.0f,   8.0f,  13.0f,  19.0f,  25.0f,  32.0f,  41.0f,  54.0f,
    -60.0f, -45.0f, -35.0f, -28.0f, -21.0f, -14.0f,  -9.0f,  -3.0f,   3.0f,   9.0f,  14.0f,  21.0f,  28.0f,  35.0f,  45.0f,  60.0f,
    -66.0f, -50.0f, -39.0f, -30.0f, -23.0f, -16.0f,  -9.0f,  -3.0f,   3.0f,   9.0f,  16.0f,  23.0f,  30.0f,  39.0f,  50.0f,  66.0f,
    -72.0f, -55.0f, -43.0f, -33.0f, -25.0f, -17.0f, -10.0f,  -3.0f,   3.0f,  10.0f,  17.0f,  25.0f,  33.0f,  43.0f,  55.0f,  72.0f,
    -78.0f, -59.0f, -46.0f, -36.0f, -27.0f, -19.0f, -11.0f,  -4.0f,   4.0f,  11.0f,  19.0f,  27.0f,  36.0f,  46.0f,  59.0f,  78.0f,
    -83.0f, -64.0f, -50.0f, -39.0f, -29.0f, -20.0f, -12.0f,  -4.0f,   4.0f,  12.0f,  20.0f,  29.0f,  39.0f,  50.0f,  64.0f,  83.0f,
    -90.0f, -68.0f, -54.0f, -42.0f, -31.0f, -22.0f, -13.0f,  -4.0f,   4.0f,  13.0f,  22.0f,  31.0f,  42.0f,  54.0f,  68.0f,  90.0f,
   -100.0f, -71.0f, -57.0f, -44.0f, -33.0f, -23.0f, -14.0f,  -5.0f,   5.0f,  14.0f,  23.0f,  33.0f,  44.0f,  57.0f,  71.0f, 100.0f,
    -94.0f, -78.0f, -61.0f, -47.0f, -35.0f, -25.0f, -15.0f,  -5.0f,   5.0f,  15.0f,  25.0f,  35.0f,  47.0f,  61.0f,  78.0f,  94.0f,
   -110.0f, -76.0f, -64.0f, -50.0f, -37.0f, -26.0f, -15.0f,  -5.0f,   5.0f,  15.0f,  26.0f,  37.0f,  50.0f,  64.0f,  76.0f, 110.0f,
   -104.0f, -84.0f, -68.0f, -53.0f, -40.0f, -28.0f, -16.0f,  -5.0f,   5.0f,  16.0f,  28.0f,  40.0f,  53.0f,  68.0f,  84.0f, 104.0f,
   -117.0f, -88.0f, -73.0f, -56.0f, -42.0f, -29.0f, -17.0f,  -6.0f,   6.0f,  17.0f,  29.0f,  42.0f,  56.0f,  73.0f,  88.0f, 117.0f,
   -127.0f, -91.0f, -75.0f, -58.0f, -44.0f, -31.0f, -18.0f,  -6.0f,   6.0f,  18.0f,  31.0f,  44.0f,  58.0f,  75.0f,  91.0f, 127.0f
};

QS_DEVICE QS_FORCEINLINE void qs_h4_load_x16_bf16(
    const device bfloat* xp,
    thread float4& x0,
    thread float4& x1,
    thread float4& x2,
    thread float4& x3
) {
    const device uint4* xu = (const device uint4*)xp;
    const uint4 u0 = xu[0];
    const uint4 u1 = xu[1];
    x0 = float4(as_type<vec<bfloat, 4>>(u0.xy));
    x1 = float4(as_type<vec<bfloat, 4>>(u0.zw));
    x2 = float4(as_type<vec<bfloat, 4>>(u1.xy));
    x3 = float4(as_type<vec<bfloat, 4>>(u1.zw));
}

QS_DEVICE QS_FORCEINLINE void qs_h4_decode16_f32(
    uint2 pw,
    uint m4,
    thread float4& w0,
    thread float4& w1,
    thread float4& w2,
    thread float4& w3
) {
    constant float* row = QS_PR3A_HINT4_LUT_G16_F32 + (m4 << 4);
    const uint u0 = pw.x;
    const uint u1 = pw.y;
    w0 = float4(row[u0 & 0xFu], row[(u0 >> 4) & 0xFu], row[(u0 >> 8) & 0xFu], row[(u0 >> 12) & 0xFu]);
    w1 = float4(row[(u0 >> 16) & 0xFu], row[(u0 >> 20) & 0xFu], row[(u0 >> 24) & 0xFu], row[u0 >> 28]);
    w2 = float4(row[u1 & 0xFu], row[(u1 >> 4) & 0xFu], row[(u1 >> 8) & 0xFu], row[(u1 >> 12) & 0xFu]);
    w3 = float4(row[(u1 >> 16) & 0xFu], row[(u1 >> 20) & 0xFu], row[(u1 >> 24) & 0xFu], row[u1 >> 28]);
}

QS_DEVICE QS_FORCEINLINE float qs_h4_dot16_wregs_f32(
    float4 w0, float4 w1, float4 w2, float4 w3,
    float4 x0, float4 x1, float4 x2, float4 x3
) {
    const float d0 = metal::dot(w0, x0) + metal::dot(w1, x1);
    const float d1 = metal::dot(w2, x2) + metal::dot(w3, x3);
    return d0 + d1;
}

QS_DEVICE QS_FORCEINLINE float qs_h4_dot16_const_regs(
    uint2 pw, uint m4,
    float4 x0, float4 x1, float4 x2, float4 x3
) {
    constant float* row = QS_PR3A_HINT4_LUT_G16_F32 + (m4 << 4);
    const uint w0 = pw.x;
    const uint w1 = pw.y;
    const float d0 = metal::dot(float4(row[w0 & 0xFu], row[(w0 >> 4) & 0xFu], row[(w0 >> 8) & 0xFu], row[(w0 >> 12) & 0xFu]), x0)
                   + metal::dot(float4(row[(w0 >> 16) & 0xFu], row[(w0 >> 20) & 0xFu], row[(w0 >> 24) & 0xFu], row[w0 >> 28]), x1);
    const float d1 = metal::dot(float4(row[w1 & 0xFu], row[(w1 >> 4) & 0xFu], row[(w1 >> 8) & 0xFu], row[(w1 >> 12) & 0xFu]), x2)
                   + metal::dot(float4(row[(w1 >> 16) & 0xFu], row[(w1 >> 20) & 0xFu], row[(w1 >> 24) & 0xFu], row[w1 >> 28]), x3);
    return d0 + d1;
}

QS_DEVICE QS_FORCEINLINE float qs_h4_dot16_const_dev_bf16(
    uint2 pw, uint m4, const device bfloat* xp
) {
    constant float* row = QS_PR3A_HINT4_LUT_G16_F32 + (m4 << 4);
    const uint w0 = pw.x;
    const uint w1 = pw.y;
    const device uint4* xu = (const device uint4*)xp;
    const uint4 u0 = xu[0];
    const uint4 u1 = xu[1];
    const float4 x0 = float4(as_type<vec<bfloat, 4>>(u0.xy));
    const float4 x1 = float4(as_type<vec<bfloat, 4>>(u0.zw));
    const float d0 = metal::dot(float4(row[w0 & 0xFu], row[(w0 >> 4) & 0xFu], row[(w0 >> 8) & 0xFu], row[(w0 >> 12) & 0xFu]), x0)
                   + metal::dot(float4(row[(w0 >> 16) & 0xFu], row[(w0 >> 20) & 0xFu], row[(w0 >> 24) & 0xFu], row[w0 >> 28]), x1);
    const float4 x2 = float4(as_type<vec<bfloat, 4>>(u1.xy));
    const float4 x3 = float4(as_type<vec<bfloat, 4>>(u1.zw));
    const float d1 = metal::dot(float4(row[w1 & 0xFu], row[(w1 >> 4) & 0xFu], row[(w1 >> 8) & 0xFu], row[(w1 >> 12) & 0xFu]), x2)
                   + metal::dot(float4(row[(w1 >> 16) & 0xFu], row[(w1 >> 20) & 0xFu], row[(w1 >> 24) & 0xFu], row[w1 >> 28]), x3);
    return d0 + d1;
}

#endif // __METAL_VERSION__

/// MOE-15 Stage-1: HINT4L grouped GEMV (`IS_STAGE1=1, APPLY_SCORE=0, N=1024, K=2048, NB=8`).
/// Grid: `(1, N / 16, max_u)` threadgroups, TG: `(32, 8, 1)`, 0 B SMEM.
struct Hint4lMoeS1Core {
    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p
        QS_METAL_NAX_ATTRS
    ) {
#if defined(__METAL_VERSION__)
        typedef typename Binding::in_t Loader;
        constexpr int N = Loader::kN;
        constexpr int K = Loader::kK;
        constexpr int K_TOP = Loader::kTop;
        constexpr int NB = K / 256;

        const uint lane = QS_HW_LANE_ID();
        const uint u = qs_tgid3.z;
        if (u >= b.qs__op_num_active[0]) return;

        const uint ex = b.qs__op_active_exp[u];
        const uint p_lo = b.qs__op_exp_off[u];
        const uint p_hi = b.qs__op_exp_off[u + 1u];

        const int n0 = int(QS_BLOCK_IDX_Y() * 8u + QS_HW_WARP_ID()) * 2;
        if (n0 >= N) return;

        const device bfloat* X_ROT = reinterpret_cast<const device bfloat*>(b.qs__op_x_rot);
        const device uchar* W = reinterpret_cast<const device uchar*>(b.qs__op_w);
        const device ulong* MS = reinterpret_cast<const device ulong*>(b.qs__op_ms);
        const device float* WS = reinterpret_cast<const device float*>(b.qs__op_ws);
        const device uint* SORTED_PAIR = reinterpret_cast<const device uint*>(b.qs__op_sorted_pair);
        device bfloat* Y = reinterpret_cast<device bfloat*>(b.qs__op_y);

        const size_t row_idx0 = size_t(ex) * size_t(N) + size_t(n0);
        const device uchar* w_row0 = W + row_idx0 * size_t(K / 2);
        const device uchar* w_row1 = w_row0 + size_t(K / 2);
        const size_t ms_base0 = row_idx0 * size_t(NB);
        const size_t ms_base1 = ms_base0 + size_t(NB);

        const uint blk4 = lane >> 3;
        const uint chunk32 = lane & 7u;
        const uint w_lane_off = blk4 * 128u + chunk32 * 16u;
        const uint x_lane_off = blk4 * 256u + chunk32 * 32u;
        const uint m_sh0 = chunk32 * 8u;
        const uint m_sh1 = m_sh0 + 4u;

        if (p_lo + 1u == p_hi) {
            const uint id0 = SORTED_PAIR[p_lo];
            const uint r0 = id0 / uint(K_TOP);
            const device bfloat* x_ptr0 = X_ROT + size_t(r0) * size_t(K);
            float a00 = 0.0f;
            float a01 = 0.0f;
            for (int g0 = 0; g0 < NB; g0 += 4) {
                const size_t g_idx0 = ms_base0 + size_t(g0) + size_t(blk4);
                const size_t g_idx1 = ms_base1 + size_t(g0) + size_t(blk4);
                const uint4 pw0 = *(const device uint4*)(w_row0 + size_t(g0) * 128u + w_lane_off);
                const uint4 pw1 = *(const device uint4*)(w_row1 + size_t(g0) * 128u + w_lane_off);
                const ulong m64_0 = MS[g_idx0];
                const ulong m64_1 = MS[g_idx1];
                const float ws0 = WS[g_idx0];
                const float ws1 = WS[g_idx1];
                const device bfloat* xp = x_ptr0 + size_t(g0) * 256u + x_lane_off;
                float4 x0, x1, x2, x3;
                qs_h4_load_x16_bf16(xp, x0, x1, x2, x3);
                const float d0_0 = qs_h4_dot16_const_regs(pw0.xy, uint((m64_0 >> m_sh0) & 0xFul), x0, x1, x2, x3);
                const float d0_1 = qs_h4_dot16_const_regs(pw1.xy, uint((m64_1 >> m_sh0) & 0xFul), x0, x1, x2, x3);
                qs_h4_load_x16_bf16(xp + 16u, x0, x1, x2, x3);
                const float d1_0 = qs_h4_dot16_const_regs(pw0.zw, uint((m64_0 >> m_sh1) & 0xFul), x0, x1, x2, x3);
                const float d1_1 = qs_h4_dot16_const_regs(pw1.zw, uint((m64_1 >> m_sh1) & 0xFul), x0, x1, x2, x3);
                a00 = metal::fma(d0_0 + d1_0, ws0, a00);
                a01 = metal::fma(d0_1 + d1_1, ws1, a01);
            }
            const float t00 = simd_sum(a00);
            const float t01 = simd_sum(a01);
            if (lane == 0u) {
                const size_t y0 = size_t(id0) * size_t(N) + size_t(n0);
                Y[y0] = bfloat(t00);
                Y[y0 + 1u] = bfloat(t01);
            }
        } else {
            uint p0 = p_lo;
            for (; p0 + 8u <= p_hi; p0 += 8u) {
                const uint id0 = SORTED_PAIR[p0];
                const uint id1 = SORTED_PAIR[p0 + 1u];
                const uint id2 = SORTED_PAIR[p0 + 2u];
                const uint id3 = SORTED_PAIR[p0 + 3u];
                const uint id4 = SORTED_PAIR[p0 + 4u];
                const uint id5 = SORTED_PAIR[p0 + 5u];
                const uint id6 = SORTED_PAIR[p0 + 6u];
                const uint id7 = SORTED_PAIR[p0 + 7u];
                const device bfloat* x_ptr0 = X_ROT + size_t(id0 / uint(K_TOP)) * size_t(K);
                const device bfloat* x_ptr1 = X_ROT + size_t(id1 / uint(K_TOP)) * size_t(K);
                const device bfloat* x_ptr2 = X_ROT + size_t(id2 / uint(K_TOP)) * size_t(K);
                const device bfloat* x_ptr3 = X_ROT + size_t(id3 / uint(K_TOP)) * size_t(K);
                const device bfloat* x_ptr4 = X_ROT + size_t(id4 / uint(K_TOP)) * size_t(K);
                const device bfloat* x_ptr5 = X_ROT + size_t(id5 / uint(K_TOP)) * size_t(K);
                const device bfloat* x_ptr6 = X_ROT + size_t(id6 / uint(K_TOP)) * size_t(K);
                const device bfloat* x_ptr7 = X_ROT + size_t(id7 / uint(K_TOP)) * size_t(K);

                float a00 = 0.0f, a01 = 0.0f;
                float a10 = 0.0f, a11 = 0.0f;
                float a20 = 0.0f, a21 = 0.0f;
                float a30 = 0.0f, a31 = 0.0f;
                float a40 = 0.0f, a41 = 0.0f;
                float a50 = 0.0f, a51 = 0.0f;
                float a60 = 0.0f, a61 = 0.0f;
                float a70 = 0.0f, a71 = 0.0f;

                for (int g0 = 0; g0 < NB; g0 += 4) {
                    const size_t ms_off = size_t(g0) + size_t(blk4);
                    const uint4 pw0 = *(const device uint4*)(w_row0 + size_t(g0) * 128u + w_lane_off);
                    const uint4 pw1 = *(const device uint4*)(w_row1 + size_t(g0) * 128u + w_lane_off);
                    const ulong m64_0 = MS[ms_base0 + ms_off];
                    const ulong m64_1 = MS[ms_base1 + ms_off];
                    const float ws0 = WS[ms_base0 + ms_off];
                    const float ws1 = WS[ms_base1 + ms_off];
                    const uint m00 = uint((m64_0 >> m_sh0) & 0xFul);
                    const uint m01 = uint((m64_1 >> m_sh0) & 0xFul);
                    const uint m10 = uint((m64_0 >> m_sh1) & 0xFul);
                    const uint m11 = uint((m64_1 >> m_sh1) & 0xFul);
                    const size_t xk = size_t(g0) * 256u + size_t(x_lane_off);

                    float4 w0_0, w0_1, w0_2, w0_3;
                    float4 w1_0, w1_1, w1_2, w1_3;
                    qs_h4_decode16_f32(pw0.xy, m00, w0_0, w0_1, w0_2, w0_3);
                    qs_h4_decode16_f32(pw1.xy, m01, w1_0, w1_1, w1_2, w1_3);
                    float4 x0, x1, x2, x3;
                    qs_h4_load_x16_bf16(x_ptr0 + xk, x0, x1, x2, x3);
                    const float d00_0 = qs_h4_dot16_wregs_f32(w0_0, w0_1, w0_2, w0_3, x0, x1, x2, x3);
                    const float d01_0 = qs_h4_dot16_wregs_f32(w1_0, w1_1, w1_2, w1_3, x0, x1, x2, x3);
                    qs_h4_load_x16_bf16(x_ptr1 + xk, x0, x1, x2, x3);
                    const float d10_0 = qs_h4_dot16_wregs_f32(w0_0, w0_1, w0_2, w0_3, x0, x1, x2, x3);
                    const float d11_0 = qs_h4_dot16_wregs_f32(w1_0, w1_1, w1_2, w1_3, x0, x1, x2, x3);
                    qs_h4_load_x16_bf16(x_ptr2 + xk, x0, x1, x2, x3);
                    const float d20_0 = qs_h4_dot16_wregs_f32(w0_0, w0_1, w0_2, w0_3, x0, x1, x2, x3);
                    const float d21_0 = qs_h4_dot16_wregs_f32(w1_0, w1_1, w1_2, w1_3, x0, x1, x2, x3);
                    qs_h4_load_x16_bf16(x_ptr3 + xk, x0, x1, x2, x3);
                    const float d30_0 = qs_h4_dot16_wregs_f32(w0_0, w0_1, w0_2, w0_3, x0, x1, x2, x3);
                    const float d31_0 = qs_h4_dot16_wregs_f32(w1_0, w1_1, w1_2, w1_3, x0, x1, x2, x3);
                    qs_h4_load_x16_bf16(x_ptr4 + xk, x0, x1, x2, x3);
                    const float d40_0 = qs_h4_dot16_wregs_f32(w0_0, w0_1, w0_2, w0_3, x0, x1, x2, x3);
                    const float d41_0 = qs_h4_dot16_wregs_f32(w1_0, w1_1, w1_2, w1_3, x0, x1, x2, x3);
                    qs_h4_load_x16_bf16(x_ptr5 + xk, x0, x1, x2, x3);
                    const float d50_0 = qs_h4_dot16_wregs_f32(w0_0, w0_1, w0_2, w0_3, x0, x1, x2, x3);
                    const float d51_0 = qs_h4_dot16_wregs_f32(w1_0, w1_1, w1_2, w1_3, x0, x1, x2, x3);
                    qs_h4_load_x16_bf16(x_ptr6 + xk, x0, x1, x2, x3);
                    const float d60_0 = qs_h4_dot16_wregs_f32(w0_0, w0_1, w0_2, w0_3, x0, x1, x2, x3);
                    const float d61_0 = qs_h4_dot16_wregs_f32(w1_0, w1_1, w1_2, w1_3, x0, x1, x2, x3);
                    qs_h4_load_x16_bf16(x_ptr7 + xk, x0, x1, x2, x3);
                    const float d70_0 = qs_h4_dot16_wregs_f32(w0_0, w0_1, w0_2, w0_3, x0, x1, x2, x3);
                    const float d71_0 = qs_h4_dot16_wregs_f32(w1_0, w1_1, w1_2, w1_3, x0, x1, x2, x3);

                    qs_h4_decode16_f32(pw0.zw, m10, w0_0, w0_1, w0_2, w0_3);
                    qs_h4_decode16_f32(pw1.zw, m11, w1_0, w1_1, w1_2, w1_3);
                    qs_h4_load_x16_bf16(x_ptr0 + xk + 16u, x0, x1, x2, x3);
                    a00 = metal::fma(d00_0 + qs_h4_dot16_wregs_f32(w0_0, w0_1, w0_2, w0_3, x0, x1, x2, x3), ws0, a00);
                    a01 = metal::fma(d01_0 + qs_h4_dot16_wregs_f32(w1_0, w1_1, w1_2, w1_3, x0, x1, x2, x3), ws1, a01);
                    qs_h4_load_x16_bf16(x_ptr1 + xk + 16u, x0, x1, x2, x3);
                    a10 = metal::fma(d10_0 + qs_h4_dot16_wregs_f32(w0_0, w0_1, w0_2, w0_3, x0, x1, x2, x3), ws0, a10);
                    a11 = metal::fma(d11_0 + qs_h4_dot16_wregs_f32(w1_0, w1_1, w1_2, w1_3, x0, x1, x2, x3), ws1, a11);
                    qs_h4_load_x16_bf16(x_ptr2 + xk + 16u, x0, x1, x2, x3);
                    a20 = metal::fma(d20_0 + qs_h4_dot16_wregs_f32(w0_0, w0_1, w0_2, w0_3, x0, x1, x2, x3), ws0, a20);
                    a21 = metal::fma(d21_0 + qs_h4_dot16_wregs_f32(w1_0, w1_1, w1_2, w1_3, x0, x1, x2, x3), ws1, a21);
                    qs_h4_load_x16_bf16(x_ptr3 + xk + 16u, x0, x1, x2, x3);
                    a30 = metal::fma(d30_0 + qs_h4_dot16_wregs_f32(w0_0, w0_1, w0_2, w0_3, x0, x1, x2, x3), ws0, a30);
                    a31 = metal::fma(d31_0 + qs_h4_dot16_wregs_f32(w1_0, w1_1, w1_2, w1_3, x0, x1, x2, x3), ws1, a31);
                    qs_h4_load_x16_bf16(x_ptr4 + xk + 16u, x0, x1, x2, x3);
                    a40 = metal::fma(d40_0 + qs_h4_dot16_wregs_f32(w0_0, w0_1, w0_2, w0_3, x0, x1, x2, x3), ws0, a40);
                    a41 = metal::fma(d41_0 + qs_h4_dot16_wregs_f32(w1_0, w1_1, w1_2, w1_3, x0, x1, x2, x3), ws1, a41);
                    qs_h4_load_x16_bf16(x_ptr5 + xk + 16u, x0, x1, x2, x3);
                    a50 = metal::fma(d50_0 + qs_h4_dot16_wregs_f32(w0_0, w0_1, w0_2, w0_3, x0, x1, x2, x3), ws0, a50);
                    a51 = metal::fma(d51_0 + qs_h4_dot16_wregs_f32(w1_0, w1_1, w1_2, w1_3, x0, x1, x2, x3), ws1, a51);
                    qs_h4_load_x16_bf16(x_ptr6 + xk + 16u, x0, x1, x2, x3);
                    a60 = metal::fma(d60_0 + qs_h4_dot16_wregs_f32(w0_0, w0_1, w0_2, w0_3, x0, x1, x2, x3), ws0, a60);
                    a61 = metal::fma(d61_0 + qs_h4_dot16_wregs_f32(w1_0, w1_1, w1_2, w1_3, x0, x1, x2, x3), ws1, a61);
                    qs_h4_load_x16_bf16(x_ptr7 + xk + 16u, x0, x1, x2, x3);
                    a70 = metal::fma(d70_0 + qs_h4_dot16_wregs_f32(w0_0, w0_1, w0_2, w0_3, x0, x1, x2, x3), ws0, a70);
                    a71 = metal::fma(d71_0 + qs_h4_dot16_wregs_f32(w1_0, w1_1, w1_2, w1_3, x0, x1, x2, x3), ws1, a71);
                }

                const float t00 = simd_sum(a00), t01 = simd_sum(a01);
                const float t10 = simd_sum(a10), t11 = simd_sum(a11);
                const float t20 = simd_sum(a20), t21 = simd_sum(a21);
                const float t30 = simd_sum(a30), t31 = simd_sum(a31);
                const float t40 = simd_sum(a40), t41 = simd_sum(a41);
                const float t50 = simd_sum(a50), t51 = simd_sum(a51);
                const float t60 = simd_sum(a60), t61 = simd_sum(a61);
                const float t70 = simd_sum(a70), t71 = simd_sum(a71);
                if (lane == 0u) {
                    const uint ids_o[8] = { id0, id1, id2, id3, id4, id5, id6, id7 };
                    const float v0_o[8] = { t00, t10, t20, t30, t40, t50, t60, t70 };
                    const float v1_o[8] = { t01, t11, t21, t31, t41, t51, t61, t71 };
#pragma clang loop unroll(full)
                    for (int oi = 0; oi < 8; ++oi) {
                        const size_t y_out = size_t(ids_o[oi]) * size_t(N) + size_t(n0);
                        Y[y_out] = bfloat(v0_o[oi]);
                        Y[y_out + 1u] = bfloat(v1_o[oi]);
                    }
                }
            }

            for (; p0 < p_hi; p0 += 4u) {
                const uint p_cnt = metal::min(4u, p_hi - p0);
                const uint id0 = SORTED_PAIR[p0];
                const uint id1 = (p_cnt > 1u) ? SORTED_PAIR[p0 + 1u] : id0;
                const uint id2 = (p_cnt > 2u) ? SORTED_PAIR[p0 + 2u] : id0;
                const uint id3 = (p_cnt > 3u) ? SORTED_PAIR[p0 + 3u] : id0;
                const device bfloat* x_ptr0 = X_ROT + size_t(id0 / uint(K_TOP)) * size_t(K);
                const device bfloat* x_ptr1 = X_ROT + size_t(id1 / uint(K_TOP)) * size_t(K);
                const device bfloat* x_ptr2 = X_ROT + size_t(id2 / uint(K_TOP)) * size_t(K);
                const device bfloat* x_ptr3 = X_ROT + size_t(id3 / uint(K_TOP)) * size_t(K);

                float a00 = 0.0f, a01 = 0.0f;
                float a10 = 0.0f, a11 = 0.0f;
                float a20 = 0.0f, a21 = 0.0f;
                float a30 = 0.0f, a31 = 0.0f;

                for (int g0 = 0; g0 < NB; g0 += 4) {
                    const size_t g_idx0 = ms_base0 + size_t(g0) + size_t(blk4);
                    const size_t g_idx1 = ms_base1 + size_t(g0) + size_t(blk4);
                    const uint4 pw0 = *(const device uint4*)(w_row0 + size_t(g0) * 128u + w_lane_off);
                    const uint4 pw1 = *(const device uint4*)(w_row1 + size_t(g0) * 128u + w_lane_off);
                    const ulong m64_0 = MS[g_idx0];
                    const ulong m64_1 = MS[g_idx1];
                    const float ws0 = WS[g_idx0];
                    const float ws1 = WS[g_idx1];
                    const uint m00 = uint((m64_0 >> m_sh0) & 0xFul);
                    const uint m01 = uint((m64_1 >> m_sh0) & 0xFul);
                    const uint m10 = uint((m64_0 >> m_sh1) & 0xFul);
                    const uint m11 = uint((m64_1 >> m_sh1) & 0xFul);
                    const size_t xk = size_t(g0) * 256u + size_t(x_lane_off);
                    float4 x0, x1, x2, x3;

                    qs_h4_load_x16_bf16(x_ptr0 + xk, x0, x1, x2, x3);
                    const float d00_0 = qs_h4_dot16_const_regs(pw0.xy, m00, x0, x1, x2, x3);
                    const float d01_0 = qs_h4_dot16_const_regs(pw1.xy, m01, x0, x1, x2, x3);
                    float d10_0 = 0.0f, d11_0 = 0.0f;
                    if (p_cnt > 1u) {
                        qs_h4_load_x16_bf16(x_ptr1 + xk, x0, x1, x2, x3);
                        d10_0 = qs_h4_dot16_const_regs(pw0.xy, m00, x0, x1, x2, x3);
                        d11_0 = qs_h4_dot16_const_regs(pw1.xy, m01, x0, x1, x2, x3);
                    }
                    float d20_0 = 0.0f, d21_0 = 0.0f;
                    if (p_cnt > 2u) {
                        qs_h4_load_x16_bf16(x_ptr2 + xk, x0, x1, x2, x3);
                        d20_0 = qs_h4_dot16_const_regs(pw0.xy, m00, x0, x1, x2, x3);
                        d21_0 = qs_h4_dot16_const_regs(pw1.xy, m01, x0, x1, x2, x3);
                    }
                    float d30_0 = 0.0f, d31_0 = 0.0f;
                    if (p_cnt > 3u) {
                        qs_h4_load_x16_bf16(x_ptr3 + xk, x0, x1, x2, x3);
                        d30_0 = qs_h4_dot16_const_regs(pw0.xy, m00, x0, x1, x2, x3);
                        d31_0 = qs_h4_dot16_const_regs(pw1.xy, m01, x0, x1, x2, x3);
                    }

                    qs_h4_load_x16_bf16(x_ptr0 + xk + 16u, x0, x1, x2, x3);
                    const float d00_1 = qs_h4_dot16_const_regs(pw0.zw, m10, x0, x1, x2, x3);
                    const float d01_1 = qs_h4_dot16_const_regs(pw1.zw, m11, x0, x1, x2, x3);
                    a00 = metal::fma(d00_0 + d00_1, ws0, a00);
                    a01 = metal::fma(d01_0 + d01_1, ws1, a01);
                    if (p_cnt > 1u) {
                        qs_h4_load_x16_bf16(x_ptr1 + xk + 16u, x0, x1, x2, x3);
                        const float d10_1 = qs_h4_dot16_const_regs(pw0.zw, m10, x0, x1, x2, x3);
                        const float d11_1 = qs_h4_dot16_const_regs(pw1.zw, m11, x0, x1, x2, x3);
                        a10 = metal::fma(d10_0 + d10_1, ws0, a10);
                        a11 = metal::fma(d11_0 + d11_1, ws1, a11);
                    }
                    if (p_cnt > 2u) {
                        qs_h4_load_x16_bf16(x_ptr2 + xk + 16u, x0, x1, x2, x3);
                        const float d20_1 = qs_h4_dot16_const_regs(pw0.zw, m10, x0, x1, x2, x3);
                        const float d21_1 = qs_h4_dot16_const_regs(pw1.zw, m11, x0, x1, x2, x3);
                        a20 = metal::fma(d20_0 + d20_1, ws0, a20);
                        a21 = metal::fma(d21_0 + d21_1, ws1, a21);
                    }
                    if (p_cnt > 3u) {
                        qs_h4_load_x16_bf16(x_ptr3 + xk + 16u, x0, x1, x2, x3);
                        const float d30_1 = qs_h4_dot16_const_regs(pw0.zw, m10, x0, x1, x2, x3);
                        const float d31_1 = qs_h4_dot16_const_regs(pw1.zw, m11, x0, x1, x2, x3);
                        a30 = metal::fma(d30_0 + d30_1, ws0, a30);
                        a31 = metal::fma(d31_0 + d31_1, ws1, a31);
                    }
                }

                const float t00 = simd_sum(a00), t01 = simd_sum(a01);
                const float t10 = (p_cnt > 1u) ? simd_sum(a10) : 0.0f;
                const float t11 = (p_cnt > 1u) ? simd_sum(a11) : 0.0f;
                const float t20 = (p_cnt > 2u) ? simd_sum(a20) : 0.0f;
                const float t21 = (p_cnt > 2u) ? simd_sum(a21) : 0.0f;
                const float t30 = (p_cnt > 3u) ? simd_sum(a30) : 0.0f;
                const float t31 = (p_cnt > 3u) ? simd_sum(a31) : 0.0f;
                if (lane == 0u) {
                    const size_t y0 = size_t(id0) * size_t(N) + size_t(n0);
                    Y[y0] = bfloat(t00);
                    Y[y0 + 1u] = bfloat(t01);
                    if (p_cnt > 1u) {
                        const size_t y1 = size_t(id1) * size_t(N) + size_t(n0);
                        Y[y1] = bfloat(t10);
                        Y[y1 + 1u] = bfloat(t11);
                    }
                    if (p_cnt > 2u) {
                        const size_t y2 = size_t(id2) * size_t(N) + size_t(n0);
                        Y[y2] = bfloat(t20);
                        Y[y2 + 1u] = bfloat(t21);
                    }
                    if (p_cnt > 3u) {
                        const size_t y3 = size_t(id3) * size_t(N) + size_t(n0);
                        Y[y3] = bfloat(t30);
                        Y[y3 + 1u] = bfloat(t31);
                    }
                }
            }
        }
        (void)p;
#else
        (void)b;
        (void)p;
#endif
    }
};

/// MOE-15 Stage-2: HINT4L grouped GEMV with H4_S2_REUSE=2 + S2_ITERS=2 + APPLY_SCORE=1 (N=2048, K=512).
/// Grid: `(1, N / 32, max_u)` threadgroups, TG: `(32, 8, 1)`, 0 B SMEM.
struct Hint4lMoeS2Reuse2Core {
    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p
        QS_METAL_NAX_ATTRS
    ) {
#if defined(__METAL_VERSION__)
        typedef typename Binding::in_t Loader;
        constexpr int N = Loader::kN;
        constexpr int K = Loader::kK;
        constexpr int S2_ITERS = Loader::kS2Iters;

        const uint lane = QS_HW_LANE_ID();
        const uint u = qs_tgid3.z;
        if (u >= b.qs__op_num_active[0]) return;

        const uint ex = b.qs__op_active_exp[u];
        const uint p_lo = b.qs__op_exp_off[u];
        const uint p_hi = b.qs__op_exp_off[u + 1u];

        const int n0_base = int(QS_BLOCK_IDX_Y() * 8u + QS_HW_WARP_ID()) * (2 * S2_ITERS);
        if (n0_base >= N) return;

        const device bfloat* X_ROT = reinterpret_cast<const device bfloat*>(b.qs__op_x_rot);
        const device uchar* W = reinterpret_cast<const device uchar*>(b.qs__op_w);
        const device ulong* MS = reinterpret_cast<const device ulong*>(b.qs__op_ms);
        const device float* WS = reinterpret_cast<const device float*>(b.qs__op_ws);
        const device uint* SORTED_PAIR = reinterpret_cast<const device uint*>(b.qs__op_sorted_pair);
        const device float* SCORES = reinterpret_cast<const device float*>(b.qs__op_scores);
        device bfloat* Y = reinterpret_cast<device bfloat*>(b.qs__op_y);

        const uint half_sg = lane >> 4;
        const uint sub16 = lane & 15u;
        const uint g = sub16 >> 3;
        const uint chunk32 = sub16 & 7u;
        const uint w_off = sub16 * 16u;
        const uint x_off = sub16 * 32u;
        const uint m_sh0 = chunk32 * 8u;
        const uint m_sh1 = m_sh0 + 4u;

        for (int it = 0; it < S2_ITERS; ++it) {
            const int n0 = n0_base + it * 2;
            if (n0 >= N) break;
            const size_t row_my = size_t(ex) * size_t(N) + size_t(n0) + size_t(half_sg);
            const uint4 pw = *(const device uint4*)(W + row_my * 256u + w_off);
            const size_t ms_idx = row_my * 2u + size_t(g);
            const ulong m64 = MS[ms_idx];
            const float ws = WS[ms_idx];
            const uint m0 = uint((m64 >> m_sh0) & 0xFul);
            const uint m1 = uint((m64 >> m_sh1) & 0xFul);

            uint cur_p = p_lo;
            if (p_hi - cur_p >= 2u) {
                float4 wa, wb, wc, wd, we, wf, wg1, wh;
                qs_h4_decode16_f32(pw.xy, m0, wa, wb, wc, wd);
                qs_h4_decode16_f32(pw.zw, m1, we, wf, wg1, wh);

#define QS_PR3A_S2R2_PAIR(P_IDX_)                                                             \
                do {                                                                          \
                    const uint id_ = SORTED_PAIR[(P_IDX_)];                                   \
                    const device bfloat* xp_ = X_ROT + size_t(id_) * size_t(K) + x_off;       \
                    float4 x0_, x1_, x2_, x3_;                                                \
                    qs_h4_load_x16_bf16(xp_, x0_, x1_, x2_, x3_);                             \
                    const float lo_ = qs_h4_dot16_wregs_f32(wa, wb, wc, wd, x0_, x1_, x2_, x3_); \
                    qs_h4_load_x16_bf16(xp_ + 16u, x0_, x1_, x2_, x3_);                       \
                    const float hi_ = qs_h4_dot16_wregs_f32(we, wf, wg1, wh, x0_, x1_, x2_, x3_); \
                    float v_ = (lo_ + hi_) * ws;                                              \
                    v_ += simd_shuffle_xor(v_, ushort(8));                                    \
                    v_ += simd_shuffle_xor(v_, ushort(4));                                    \
                    v_ += simd_shuffle_xor(v_, ushort(2));                                    \
                    v_ += simd_shuffle_xor(v_, ushort(1));                                    \
                    if (sub16 == 0u) {                                                        \
                        v_ *= SCORES[id_];                                                    \
                        Y[size_t(id_) * size_t(N) + size_t(n0) + size_t(half_sg)] = bfloat(v_); \
                    }                                                                         \
                } while (0)

                for (; cur_p + 4u <= p_hi; cur_p += 4u) {
#pragma clang loop unroll(full)
                    for (uint j = 0u; j < 4u; ++j) {
                        QS_PR3A_S2R2_PAIR(cur_p + j);
                    }
                }
                if (cur_p + 2u <= p_hi) {
                    QS_PR3A_S2R2_PAIR(cur_p);
                    QS_PR3A_S2R2_PAIR(cur_p + 1u);
                    cur_p += 2u;
                }
                if (cur_p < p_hi) {
                    QS_PR3A_S2R2_PAIR(cur_p);
                    cur_p += 1u;
                }
#undef QS_PR3A_S2R2_PAIR
            } else if (cur_p < p_hi) {
                const uint id = SORTED_PAIR[cur_p];
                const device bfloat* xp = X_ROT + size_t(id) * size_t(K) + x_off;
                const float d0 = qs_h4_dot16_const_dev_bf16(pw.xy, m0, xp);
                const float d1 = qs_h4_dot16_const_dev_bf16(pw.zw, m1, xp + 16u);
                float tot = (d0 + d1) * ws;
                tot += simd_shuffle_xor(tot, ushort(8));
                tot += simd_shuffle_xor(tot, ushort(4));
                tot += simd_shuffle_xor(tot, ushort(2));
                tot += simd_shuffle_xor(tot, ushort(1));
                if (sub16 == 0u) {
                    tot *= SCORES[id];
                    Y[size_t(id) * size_t(N) + size_t(n0) + size_t(half_sg)] = bfloat(tot);
                }
            }
        }
        (void)p;
#else
        (void)b;
        (void)p;
#endif
    }
};

} // namespace qs_cores
