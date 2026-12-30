// SPDX-License-Identifier: Apache-2.0
// Portable C++14 HINT2–HINT8 H256 activation rotation, B256F INT8 quantizer, and fused HC/GDN kernels.
//
// Zero-overhead optimizations (0-ULP identical SplitMix64 sign LUT, float4 vector loads,
// packed uint32 i8 stores, 4-wave/WG prefill packing, and fused HC-comb+FWHT & GDN-norm+FWHT):
//   - Single-owner `qs_fwht` primitives (`packages/groups/common/include/qs_kernel.h`).
//   - Constant 256-word SplitMix64 sign LUT for K <= 8192 (eliminates 8x 64-bit SplitMix64/lane).
//   - Hardware `v_exp_f32` (`__builtin_amdgcn_exp2f`) on AMDGPU matching ROCm/plasm asm.

#include "qs_kernel.h"

struct QsHintRotParams {
    qs_u32 M;
    qs_u32 K;
    qs_u32 x_row_stride;
    qs_u32 y_row_stride;
};
QS_STATIC_ASSERT(sizeof(QsHintRotParams) == 16, "");

namespace qs_hint_rot_fast {

#if defined(__HIP__) && defined(__AMDGCN__)
typedef float qs_f4 __attribute__((ext_vector_type(4)));
static const qs_u32 k_splitmix_lut[256] = {
    0x0223b88bu, 0xb345d63du, 0x714ba6e7u, 0x58d4c22fu, 0x9496db16u, 0xe8eb43e4u, 0x6edc91bau, 0x68b4d767u,
    0xb7c0bbd1u, 0x7bc502f1u, 0x00af1ce4u, 0x7608539bu, 0x9871cd69u, 0x1eeb53d8u, 0x2a47363bu, 0x5a3c65e8u,
    0xe52d3222u, 0x518ded68u, 0xff00afb8u, 0x8ad7897du, 0x814a9f04u, 0x56bba6cdu, 0xa452943eu, 0xa74176b7u,
    0x7460592fu, 0x9821a7feu, 0x5b9a8cc8u, 0xa6e19b0bu, 0x26c20b81u, 0x5f74852cu, 0x34c7b8c0u, 0xbac4e425u,
    0xc64d06e6u, 0x9ec1d159u, 0x8695c01eu, 0x509881f9u, 0xe7d1103fu, 0x3a9a07b3u, 0x15761ee3u, 0x31061d8eu,
    0xe88dae00u, 0xb7333f1fu, 0x777c78b5u, 0x3d4951c6u, 0xd983e19eu, 0x574e894cu, 0x145ed575u, 0xd4de43f1u,
    0xa5fe70f9u, 0xa6e164c6u, 0x595c5c60u, 0xd717a48bu, 0xfb8484f5u, 0xb0335480u, 0x87559864u, 0x4c9be7c5u,
    0x8a28f137u, 0xa74d1e88u, 0xa319ea39u, 0x190bd0eau, 0xa8fe60a5u, 0x1fc32580u, 0xa1c9ed07u, 0x1e79a7e3u,
    0x090553eeu, 0x4477bdc3u, 0xd363e33fu, 0x0739aec5u, 0x9bcd2298u, 0x7da01fbfu, 0x059b10e5u, 0x3b458dbfu,
    0x55cd63beu, 0xcf8520b0u, 0x4bbd50a8u, 0x44a2f1abu, 0x14557d71u, 0xd25b0d1bu, 0xc35fba0eu, 0xaff0ec14u,
    0xc92d16deu, 0x065f662fu, 0x48cff923u, 0xccfec04du, 0x67a29d3fu, 0xcb123252u, 0xa1f1309bu, 0x9d655bcau,
    0xfebe2f0eu, 0xa7ce524cu, 0xfc53fdd6u, 0x14f7eb58u, 0xf224ec05u, 0xe68464bbu, 0x1e71dc06u, 0x3653c4ceu,
    0xe970b15eu, 0x342dc56eu, 0x519403b4u, 0xe4857a92u, 0x6f90cd42u, 0x4422663fu, 0xd78b67c9u, 0x08b1d0bfu,
    0x74b248c8u, 0xa940173du, 0x7f77839fu, 0xdb3735fdu, 0x5b198e36u, 0x7f320268u, 0x73c57b9cu, 0xaa40daf2u,
    0x964675a7u, 0xfc7cdd97u, 0xf4b7636du, 0x8a7fac8du, 0x1b37d418u, 0x8ea1b0cau, 0x76cae720u, 0xa290965au,
    0x661f1fe1u, 0x29f030bdu, 0xf9c508e8u, 0xf24194c9u, 0x85bd22ddu, 0x22a6d7c2u, 0xe3282858u, 0xfe4451fau,
    0xa3f8303fu, 0x8ba5e971u, 0x38a73a91u, 0xa3e91013u, 0x9ccfbec9u, 0xea5a4ba9u, 0x6d5475ecu, 0x985a240du,
    0x1811fbbau, 0x3ea08a93u, 0x1b917d47u, 0x4a567e78u, 0x0eb6a06cu, 0x77df7662u, 0x5924ee62u, 0x2d99d78du,
    0x92bea232u, 0x460472afu, 0x2ed57b39u, 0x8e3f78bau, 0x91d2032fu, 0x60d473b6u, 0x635b4841u, 0xa0123e14u,
    0x88e2a0f8u, 0xa9e6efa3u, 0x645b302cu, 0x54ff58d2u, 0x005a6250u, 0xe2cf9cd1u, 0xfd582ee3u, 0x413d5debu,
    0x38b468a7u, 0xc161b48bu, 0x1d4fa1ddu, 0xbef2523eu, 0xef888defu, 0x49b6414au, 0xd37691cfu, 0xdfb96946u,
    0x5085568au, 0x7fb1f89fu, 0x17871777u, 0x8f3b41bdu, 0x4f0662f2u, 0x78697469u, 0xacf9f7dfu, 0xac408ce0u,
    0x0d5a77a6u, 0x00e67031u, 0xd08d322fu, 0x67e54f05u, 0x66cc0f3fu, 0x0a9548f1u, 0xeda640d4u, 0xf9899e0eu,
    0xeee0b347u, 0x1cabbeaeu, 0x17af59c2u, 0xca709d92u, 0xc2389598u, 0x2668ddf6u, 0xe3673e3fu, 0x0d260ddeu,
    0x0dafefebu, 0x5d3e5308u, 0xd81890dau, 0xb1808c43u, 0x576a1620u, 0x1ee8fba4u, 0x32c87668u, 0xcaaaf535u,
    0x44466a53u, 0xc166e714u, 0xd372211du, 0x1a8fd2ffu, 0x8e10a473u, 0x5a6d0c39u, 0x381db687u, 0xf0426c21u,
    0xe8c46eb0u, 0xca27e834u, 0xc44815b6u, 0xcdfdbe35u, 0xd8e3fcb4u, 0xe0dbe647u, 0x0b52603du, 0xbf0379d7u,
    0x10984b81u, 0xb4af94edu, 0xfdb580b4u, 0x22bd85f8u, 0x4f563008u, 0xf2aa116cu, 0x84de2fa3u, 0x93749a1bu,
    0x6133f8c4u, 0x376435fbu, 0x8a00c4b2u, 0x5f921a0du, 0x9c839907u, 0xfcd4f7a7u, 0xa7107c54u, 0xe0943375u,
    0xc11ed819u, 0xb8b77fecu, 0x3721f92du, 0x0f02f6f8u, 0xc575ecdbu, 0x746f93b7u, 0x9d16fa84u, 0xf2b7a1d4u,
    0x1b3fc6e7u, 0xb57cf32du, 0x96f4df0fu, 0x950ba83du, 0xf8d5454du, 0x51a58779u, 0x2a1d65a1u, 0x063e5bdfu,
    0x320d3a03u, 0x1a1857d6u, 0x15d98c28u, 0xc439dbe6u, 0x0c53fc9du, 0x6dbea0f4u, 0xa838e96au, 0xc99486aau,
};

QS_FUNC QS_FORCEINLINE qs_u32 sign_mask8(qs_u32 k0) {
    if (k0 < 8192u) {
        return (k_splitmix_lut[k0 >> 5u] >> (k0 & 31u)) & 0xFFu;
    }
    return qs_fwht::splitmix_sign_mask8((qs_u64)k0);
}

QS_FUNC QS_FORCEINLINE void load_f32x8(QS_GLOBAL_CONST_PTR(float) ptr, float (&v)[8]) {
    const qs_f4 a = *reinterpret_cast<const qs_f4*>(ptr);
    const qs_f4 b = *reinterpret_cast<const qs_f4*>(ptr + 4u);
    v[0] = a[0]; v[1] = a[1]; v[2] = a[2]; v[3] = a[3];
    v[4] = b[0]; v[5] = b[1]; v[6] = b[2]; v[7] = b[3];
}

QS_FUNC QS_FORCEINLINE void store_f32x8(QS_GLOBAL_PTR(float) ptr, const float (&v)[8]) {
    const qs_f4 a = { v[0], v[1], v[2], v[3] };
    const qs_f4 b = { v[4], v[5], v[6], v[7] };
    *reinterpret_cast<qs_f4*>(ptr) = a;
    *reinterpret_cast<qs_f4*>(ptr + 4u) = b;
}

QS_FUNC QS_FORCEINLINE void store_i8x8_quant(QS_GLOBAL_PTR(qs_i8) ptr, const float (&v)[8], float inv_s) {
    qs_u32 q[8];
#pragma clang loop unroll(full)
    for (qs_u32 r = 0u; r < 8u; ++r) {
        const float s = v[r] * inv_s;
        const float c = (s > 127.0f) ? 127.0f : ((s < -127.0f) ? -127.0f : s);
        q[r] = (qs_u32)(qs_i32)qs_rint_rne(c);
    }
    const qs_u32 p01 = __builtin_amdgcn_perm(q[1], q[0], 0x00000400u);
    const qs_u32 p23 = __builtin_amdgcn_perm(q[3], q[2], 0x04000000u);
    const qs_u32 p45 = __builtin_amdgcn_perm(q[5], q[4], 0x00000400u);
    const qs_u32 p67 = __builtin_amdgcn_perm(q[7], q[6], 0x04000000u);
    QS_GLOBAL_PTR(qs_u32) dst32 = reinterpret_cast<QS_GLOBAL_PTR(qs_u32)>(ptr);
    dst32[0] = __builtin_amdgcn_perm(p23, p01, 0x07060100u);
    dst32[1] = __builtin_amdgcn_perm(p67, p45, 0x07060100u);
}
#else
QS_FUNC QS_FORCEINLINE qs_u32 sign_mask8(qs_u32 k0) { return qs_fwht::splitmix_sign_mask8((qs_u64)k0); }
QS_FUNC QS_FORCEINLINE void load_f32x8(QS_GLOBAL_CONST_PTR(float) ptr, float (&v)[8]) {
    for (qs_u32 r = 0u; r < 8u; ++r) v[r] = ptr[r];
}
QS_FUNC QS_FORCEINLINE void store_f32x8(QS_GLOBAL_PTR(float) ptr, const float (&v)[8]) {
    for (qs_u32 r = 0u; r < 8u; ++r) ptr[r] = v[r];
}
QS_FUNC QS_FORCEINLINE void store_i8x8_quant(QS_GLOBAL_PTR(qs_i8) ptr, const float (&v)[8], float inv_s) {
    for (qs_u32 r = 0u; r < 8u; ++r) {
        const float s = v[r] * inv_s;
        const float c = (s > 127.0f) ? 127.0f : ((s < -127.0f) ? -127.0f : s);
        ptr[r] = (qs_i8)(qs_i32)qs_rint_rne(c);
    }
}
#endif

QS_FUNC QS_FORCEINLINE bool bit_is_nonfinite(float x) {
    return (qs_f32_to_bits(x) & 0x7F800000u) == 0x7F800000u;
}

QS_FUNC QS_FORCEINLINE void apply_sign8(float (&v)[8], qs_u32 k0) {
    const qs_u32 mask = sign_mask8(k0);
#if defined(__clang__)
#pragma clang loop unroll(full)
#endif
    for (qs_u32 r = 0u; r < 8u; ++r) {
        const qs_u32 flip = ((mask >> r) & 1u) << 31u;
        v[r] = qs_bits_to_f32(qs_f32_to_bits(v[r]) ^ flip);
    }
}

QS_FUNC QS_FORCEINLINE void fwht256_q8_block(
    QS_GLOBAL_CONST_PTR(float) x_in,
    QS_GLOBAL_PTR(qs_i8) x_q,
    QS_GLOBAL_PTR(float) x_s,
    const QsHintRotParams& p,
    qs_u32 blk_idx,
    qs_u32 lane
) {
    const qs_u32 n_blk = p.K >> 8u;
    if (blk_idx >= p.M * n_blk) return;
    const qs_u32 m = blk_idx / n_blk;
    const qs_u32 g = blk_idx - m * n_blk;
    const qs_u32 k0 = (g << 8u) + (lane << 3u);
    const qs_u64 in_base = (qs_u64)m * (qs_u64)p.x_row_stride + (qs_u64)k0;
    const qs_u64 out_base = (qs_u64)m * (qs_u64)p.y_row_stride + (qs_u64)k0;

    float v[8];
    load_f32x8(x_in + in_base, v);
    bool local_nonfinite = false;
#if defined(__clang__)
#pragma clang loop unroll(full)
#endif
    for (qs_u32 r = 0u; r < 8u; ++r) {
        if (!!qs_hint_rot_fast::bit_is_nonfinite(v[r])) local_nonfinite = true;
    }
    const bool row_nonfinite = (qs_simd32_or_u32_precise(local_nonfinite ? 1u : 0u) != 0u);
    apply_sign8(v, k0);
    qs_fwht::fwht256_in_reg(v, lane);
    const qs_fwht::Block256QuantScale q = qs_fwht::block256_quant_scale(v, 1.0e-20f, row_nonfinite);
    if (lane == 0u) {
        x_s[(qs_u64)m * (qs_u64)n_blk + (qs_u64)g] = q.sv;
    }
    store_i8x8_quant(x_q + out_base, v, q.inv);
}

} // namespace qs_hint_rot_fast

// 1. `[M, K]` F32 -> `[M, K]` `i8` + `[M, K/256]` `f32` `x_s` (`I8-H256-B256F`, 4-wave/WG).
QS_KERNEL qs_fmt_hint_fwht256_quant_i8_w4(
    QS_BUF_IN(float, x_in, 0),
    QS_BUF_OUT(qs_i8, x_q, 1),
    QS_BUF_OUT(float, x_s, 2),
    QS_PARAM(QsHintRotParams, p, 3)
    QS_METAL_TG1_TID_ATTRS
) {
    const qs_u32 tid = QS_THREAD_IDX_FLAT();
    if (tid >= 128u || p.M == 0u || p.K == 0u) return;
    qs_hint_rot_fast::fwht256_q8_block(x_in, x_q, x_s, p, QS_TG1_IDX() * 4u + (tid >> 5u), tid & 31u);
}

// 2. `[M, 2*K]` F32 (`gate|up`) -> `silu(gate) * up` -> FWHT-256 + `B256F` quant (4-wave/WG).
QS_KERNEL qs_fmt_hint_swiglu_fwht256_quant_i8_w4(
    QS_BUF_IN(float, gu_in, 0),
    QS_BUF_OUT(qs_i8, x_q, 1),
    QS_BUF_OUT(float, x_s, 2),
    QS_PARAM(QsHintRotParams, p, 3)
    QS_METAL_TG1_TID_ATTRS
) {
    const qs_u32 tid = QS_THREAD_IDX_FLAT();
    if (tid >= 128u || p.M == 0u || p.K == 0u) return;
    const qs_u32 blk_idx = QS_TG1_IDX() * 4u + (tid >> 5u);
    const qs_u32 lane = tid & 31u;
    const qs_u32 n_blk = p.K >> 8u;
    if (blk_idx >= p.M * n_blk) return;
    const qs_u32 m = blk_idx / n_blk;
    const qs_u32 g = blk_idx - m * n_blk;
    const qs_u32 k0 = (g << 8u) + (lane << 3u);
    const qs_u64 gate_base = (qs_u64)m * (qs_u64)p.x_row_stride + (qs_u64)k0;
    const qs_u64 up_base = gate_base + (qs_u64)p.K;
    const qs_u64 out_base = (qs_u64)m * (qs_u64)p.y_row_stride + (qs_u64)k0;

    float gv[8], uv[8], v[8];
    qs_hint_rot_fast::load_f32x8(gu_in + gate_base, gv);
    qs_hint_rot_fast::load_f32x8(gu_in + up_base, uv);
    bool local_nonfinite = false;
#if defined(__clang__)
#pragma clang loop unroll(full)
#endif
    for (qs_u32 r = 0u; r < 8u; ++r) {
        const float act = qs_swiglu_amdgpu_exp2_f32(gv[r], uv[r]);
        if (!!qs_hint_rot_fast::bit_is_nonfinite(act)) local_nonfinite = true;
        v[r] = act;
    }
    const bool row_nonfinite = (qs_simd32_or_u32_precise(local_nonfinite ? 1u : 0u) != 0u);
    qs_hint_rot_fast::apply_sign8(v, k0);
    qs_fwht::fwht256_in_reg(v, lane);
    const qs_fwht::Block256QuantScale q = qs_fwht::block256_quant_scale(v, 1.0e-20f, row_nonfinite);
    if (lane == 0u) {
        x_s[(qs_u64)m * (qs_u64)n_blk + (qs_u64)g] = q.sv;
    }
    qs_hint_rot_fast::store_i8x8_quant(x_q + out_base, v, q.inv);
}

// 2b. 1-wave/WG (`tg_x = 32`, `grid_x = n_blks`) SwiGLU + FWHT-256 + B256F quant for decode/verify (`M <= 8`):
//     Eliminates CU starvation on 40-CU Halo & 64-CU R9700 (`64` WGs at M=4 instead of `16`!).
QS_KERNEL qs_fmt_hint_swiglu_fwht256_quant_i8_w1(
    QS_BUF_IN(float, gu_in, 0),
    QS_BUF_OUT(qs_i8, x_q, 1),
    QS_BUF_OUT(float, x_s, 2),
    QS_PARAM(QsHintRotParams, p, 3)
    QS_METAL_TG1_TID_ATTRS
) {
    const qs_u32 lane = QS_THREAD_IDX_FLAT();
    const qs_u32 blk_idx = QS_TG1_IDX();
    const qs_u32 n_blk = p.K >> 8u;
    if (lane >= 32u || p.M == 0u || p.K == 0u || blk_idx >= p.M * n_blk) return;
    const qs_u32 m = blk_idx / n_blk;
    const qs_u32 g = blk_idx - m * n_blk;
    const qs_u32 k0 = (g << 8u) + (lane << 3u);
    const qs_u64 gate_base = (qs_u64)m * (qs_u64)p.x_row_stride + (qs_u64)k0;
    const qs_u64 up_base = gate_base + (qs_u64)p.K;
    const qs_u64 out_base = (qs_u64)m * (qs_u64)p.y_row_stride + (qs_u64)k0;

    float gv[8], uv[8], v[8];
    qs_hint_rot_fast::load_f32x8(gu_in + gate_base, gv);
    qs_hint_rot_fast::load_f32x8(gu_in + up_base, uv);
    bool local_nonfinite = false;
#if defined(__clang__)
#pragma clang loop unroll(full)
#endif
    for (qs_u32 r = 0u; r < 8u; ++r) {
        const float act = qs_swiglu_amdgpu_exp2_f32(gv[r], uv[r]);
        if (!!qs_hint_rot_fast::bit_is_nonfinite(act)) local_nonfinite = true;
        v[r] = act;
    }
    const bool row_nonfinite = (qs_simd32_or_u32_precise(local_nonfinite ? 1u : 0u) != 0u);
    qs_hint_rot_fast::apply_sign8(v, k0);
    qs_fwht::fwht256_in_reg(v, lane);
    const qs_fwht::Block256QuantScale q = qs_fwht::block256_quant_scale(v, 1.0e-20f, row_nonfinite);
    if (lane == 0u) {
        x_s[(qs_u64)m * (qs_u64)n_blk + (qs_u64)g] = q.sv;
    }
    qs_hint_rot_fast::store_i8x8_quant(x_q + out_base, v, q.inv);
}

// 3. HC Bottleneck `silu(0.25 * x)` -> FWHT-256 + `B256F` quant (`K = 256`, 1 wave32/row).
QS_KERNEL qs_fmt_hint_scale_silu_fwht256_quant_i8(
    QS_BUF_IN(float, x_in, 0),
    QS_BUF_OUT(qs_i8, x_q, 1),
    QS_BUF_OUT(float, x_s, 2),
    QS_PARAM(QsHintRotParams, p, 3)
    QS_METAL_TG1_TID_ATTRS
) {
    const qs_u32 lane = QS_THREAD_IDX_FLAT();
    const qs_u32 m = QS_TG1_IDX();
    if (lane >= 32u || m >= p.M || p.K != 256u) return;

    const qs_u32 k0 = lane << 3u;
    const qs_u64 in_base = (qs_u64)m * (qs_u64)p.x_row_stride + (qs_u64)k0;
    const qs_u64 out_base = (qs_u64)m * (qs_u64)p.y_row_stride + (qs_u64)k0;

    float v[8];
    qs_hint_rot_fast::load_f32x8(x_in + in_base, v);
    bool local_nonfinite = false;
#if defined(__clang__)
#pragma clang loop unroll(full)
#endif
    for (qs_u32 r = 0u; r < 8u; ++r) {
        const float act = qs_silu_amdgpu_exp2_f32(v[r] * 0.25f);
        if (!!qs_hint_rot_fast::bit_is_nonfinite(act)) local_nonfinite = true;
        v[r] = act;
    }
    const bool row_nonfinite = (qs_simd32_or_u32_precise(local_nonfinite ? 1u : 0u) != 0u);
    qs_hint_rot_fast::apply_sign8(v, k0);
    qs_fwht::fwht256_in_reg(v, lane);
    const qs_fwht::Block256QuantScale q = qs_fwht::block256_quant_scale(v, 1.0e-20f, row_nonfinite);
    if (lane == 0u) x_s[(qs_u64)m] = q.sv;
    qs_hint_rot_fast::store_i8x8_quant(x_q + out_base, v, q.inv);
}

// 4. FUSED GDN Output RMSNorm(D=128) * sigmoid(z) + FWHT-256 + B256F quant (`qs_fmt_hint_gdn_norm_gate_fwht256_q8`)
//    Launch: `tg_x = 128` (4 waves/WG, 1 wave32 per 2 adjacent v_heads = 256 elems),
//    `grid_x = ceil(B * (v_heads / 2) / 4)`. Zero LDS (half-wave 16-lane shfl_xor)!
struct QsHintGdnNormGateParams {
    qs_u32 B;
    qs_u32 v_heads;
    qs_u32 out_row_stride_elems;
    qs_u32 out_offset_elems;
    qs_u32 z_row_stride_elems;
    qs_u32 dst_row_stride_elems;
    float eps;
    qs_u32 _pad;
};
QS_STATIC_ASSERT(sizeof(QsHintGdnNormGateParams) == 32, "");

QS_KERNEL qs_fmt_hint_gdn_norm_gate_fwht256_q8(
    QS_BUF_IN(float, out_in, 0),
    QS_BUF_IN(float, ssm_norm, 1),
    QS_BUF_IN(float, z_in, 2),
    QS_BUF_OUT(qs_i8, rot_q, 3),
    QS_BUF_OUT(float, rot_s, 4),
    QS_PARAM(QsHintGdnNormGateParams, p, 5)
    QS_METAL_TG1_TID_ATTRS
) {
    const qs_u32 tid = QS_THREAD_IDX_FLAT();
    if (tid >= 128u || p.B == 0u || p.v_heads == 0u) return;
    const qs_u32 n_blk = p.v_heads >> 1u;
    const qs_u32 blk_idx = QS_TG1_IDX() * 4u + (tid >> 5u);
    if (blk_idx >= p.B * n_blk) return;

    const qs_u32 lane = tid & 31u;
    const qs_u32 tok = blk_idx / n_blk;
    const qs_u32 g = blk_idx - tok * n_blk;
    const qs_u32 k0 = (g << 8u) + (lane << 3u);
    const qs_u32 norm_off = (lane & 15u) << 3u;

    const qs_u64 out_base = (qs_u64)tok * (qs_u64)p.out_row_stride_elems + (qs_u64)p.out_offset_elems + (qs_u64)k0;
    const qs_u64 z_base = (qs_u64)tok * (qs_u64)p.z_row_stride_elems + (qs_u64)k0;
    const qs_u64 dst_base = (qs_u64)tok * (qs_u64)p.dst_row_stride_elems + (qs_u64)k0;

    float v_out[8], v_norm[8], v_z[8];
    qs_hint_rot_fast::load_f32x8(out_in + out_base, v_out);
    qs_hint_rot_fast::load_f32x8(ssm_norm + norm_off, v_norm);
    qs_hint_rot_fast::load_f32x8(z_in + z_base, v_z);

    float sq = 0.0f;
#if defined(__clang__)
#pragma clang loop unroll(full)
#endif
    for (qs_u32 r = 0u; r < 8u; ++r) sq = qs_fma(v_out[r], v_out[r], sq);
    sq += QS_SHFL_XOR_F32(sq, 8u);
    sq += QS_SHFL_XOR_F32(sq, 4u);
    sq += QS_SHFL_XOR_F32(sq, 2u);
    sq += QS_SHFL_XOR_F32(sq, 1u);
    const float inv_rms = qs_rsqrt_precise(sq * (1.0f / 128.0f) + p.eps);

    float v[8];
    bool local_nonfinite = false;
#if defined(__clang__)
#pragma clang loop unroll(full)
#endif
    for (qs_u32 r = 0u; r < 8u; ++r) {
        const float y = v_out[r] * inv_rms * v_norm[r] * qs_sigmoid_amdgpu_exp2_f32(v_z[r]);
        if (!!qs_hint_rot_fast::bit_is_nonfinite(y)) local_nonfinite = true;
        v[r] = y;
    }
    const bool row_nonfinite = (qs_simd32_or_u32_precise(local_nonfinite ? 1u : 0u) != 0u);
    qs_hint_rot_fast::apply_sign8(v, k0);
    qs_fwht::fwht256_in_reg(v, lane);
    const qs_fwht::Block256QuantScale q = qs_fwht::block256_quant_scale(v, 1.0e-20f, row_nonfinite);
    if (lane == 0u) rot_s[(qs_u64)tok * (qs_u64)n_blk + (qs_u64)g] = q.sv;
    qs_hint_rot_fast::store_i8x8_quant(rot_q + dst_base, v, q.inv);
}

// 8. Pure-F32 HC Combine + Next Grouped RMSNorm (`qs_fmt_hint_hc_comb_norm_f32`)
//    AND FUSED HC Combine + Next Grouped RMSNorm + FWHT-256 (`_fwht256_q8` & `_fwht256_f32`)!
//    Each WG (`tg_x = 256` = 8 wave32s) owns one `(tok, stream c)` of 2048 contiguous elements:
//      wave `w = tid >> 5` owns contiguous 256-elem block `w`, lane `l = tid & 31` owns `w*256 + l*8 .. +7`.
//    After 8-wave LDS sum_sq reduction, each wave IMMEDIATELY holds its exact 256-elem FWHT block
//    in registers `v[0..7]` and writes BOTH `out_xn` AND `rot_q/rot_s` (or `rot_f32`) with ZERO extra DRAM read!
struct QsHintHcCombNormParams {
    qs_u32 B;
    qs_u32 dim;
    qs_u32 inject_stride_elems;
    qs_u32 shexp_gate_stride_elems;
    qs_u32 has_shexp;
    qs_u32 write_norm;
    float eps;
    qs_u32 _pad;
};
QS_STATIC_ASSERT(sizeof(QsHintHcCombNormParams) == 32, "");

QS_KERNEL qs_fmt_hint_hc_comb_norm_f32(
    QS_BUF_OUT(float, res_hc, 0),
    QS_BUF_IN(float, block_out, 1),
    QS_BUF_IN(float, inject, 2),
    QS_BUF_IN(float, shexp_out, 3),
    QS_BUF_IN(float, shexp_gate, 4),
    QS_BUF_IN(float, next_norm_w, 5),
    QS_BUF_OUT(float, out_xn, 6),
    QS_PARAM(QsHintHcCombNormParams, p, 7)
    QS_METAL_TG1_TID_ATTRS
) {
    const qs_u32 tgid = QS_TG1_IDX();
    const qs_u32 tid = QS_THREAD_IDX_FLAT();
    if (tid >= 256u || p.B == 0u || p.dim != 2048u) return;
    if (tgid >= p.B * 4u) return;

    const qs_u32 tok = tgid >> 2u;
    const qs_u32 c = tgid & 3u;
    const qs_u32 col0 = tid << 3u;
    const qs_u64 stream_base = (qs_u64)tgid * 2048ull + (qs_u64)col0;
    const qs_u64 tok_base = (qs_u64)tok * 2048ull + (qs_u64)col0;
    const qs_u64 norm_base = (qs_u64)c * 2048ull + (qs_u64)col0;

    const float w_inj = 2.0f * qs_sigmoid_amdgpu_exp2_f32(inject[(qs_u64)tok * (qs_u64)p.inject_stride_elems + (qs_u64)c] * 0.25f);
    const float w_shexp = (p.has_shexp != 0u)
        ? qs_sigmoid_amdgpu_exp2_f32(shexp_gate[(qs_u64)tok * (qs_u64)p.shexp_gate_stride_elems])
        : 0.0f;

    float res[8], bo[8];
    qs_hint_rot_fast::load_f32x8(res_hc + stream_base, res);
    qs_hint_rot_fast::load_f32x8(block_out + tok_base, bo);
    if (p.has_shexp != 0u) {
        float so[8];
        qs_hint_rot_fast::load_f32x8(shexp_out + tok_base, so);
#if defined(__clang__)
#pragma clang loop unroll(full)
#endif
        for (qs_u32 r = 0u; r < 8u; ++r) bo[r] = qs_fma(so[r], w_shexp, bo[r]);
    }
    float local_sq = 0.0f;
#if defined(__clang__)
#pragma clang loop unroll(full)
#endif
    for (qs_u32 r = 0u; r < 8u; ++r) {
        const float u = qs_fma(bo[r], w_inj, res[r]);
        res[r] = u;
        local_sq = qs_fma(u, u, local_sq);
    }
    qs_hint_rot_fast::store_f32x8(res_hc + stream_base, res);
    if (p.write_norm == 0u) return;

    // Fast 2-level wave + 8-float LDS reduction
    local_sq += QS_SHFL_XOR_F32(local_sq, 16u);
    local_sq += QS_SHFL_XOR_F32(local_sq, 8u);
    local_sq += QS_SHFL_XOR_F32(local_sq, 4u);
    local_sq += QS_SHFL_XOR_F32(local_sq, 2u);
    local_sq += QS_SHFL_XOR_F32(local_sq, 1u);
    QS_SHARED(float, w_red, 8);
    if ((tid & 31u) == 0u) w_red[tid >> 5u] = local_sq;
    QS_BARRIER_TG();
    const float sum_sq = ((w_red[0] + w_red[1]) + (w_red[2] + w_red[3])) + ((w_red[4] + w_red[5]) + (w_red[6] + w_red[7]));
    const float inv_rms = qs_rsqrt_precise(sum_sq * (1.0f / 2048.0f) + p.eps);

    float nw[8];
    qs_hint_rot_fast::load_f32x8(next_norm_w + norm_base, nw);
#if defined(__clang__)
#pragma clang loop unroll(full)
#endif
    for (qs_u32 r = 0u; r < 8u; ++r) res[r] = (res[r] * nw[r]) * inv_rms;
    if (p.write_norm == 1u) {
        qs_hint_rot_fast::store_f32x8(out_xn + stream_base, res);
    } else if (p.write_norm == 2u && tid == 0u) {
        out_xn[tgid] = inv_rms;
    }
}

QS_KERNEL qs_fmt_hint_hc_comb_norm_fwht256_q8(
    QS_BUF_OUT(float, res_hc, 0),
    QS_BUF_IN(float, block_out, 1),
    QS_BUF_IN(float, inject, 2),
    QS_BUF_IN(float, shexp_out, 3),
    QS_BUF_IN(float, shexp_gate, 4),
    QS_BUF_IN(float, next_norm_w, 5),
    QS_BUF_OUT(float, out_xn, 6),
    QS_BUF_OUT(qs_i8, rot_q, 7),
    QS_BUF_OUT(float, rot_s, 8),
    QS_PARAM(QsHintHcCombNormParams, p, 9)
    QS_METAL_TG1_TID_ATTRS
) {
    const qs_u32 tgid = QS_TG1_IDX();
    const qs_u32 tid = QS_THREAD_IDX_FLAT();
    if (tid >= 256u || p.B == 0u || p.dim != 2048u) return;
    if (tgid >= p.B * 4u) return;

    const qs_u32 tok = tgid >> 2u;
    const qs_u32 c = tgid & 3u;
    const qs_u32 wave = tid >> 5u;
    const qs_u32 lane = tid & 31u;
    const qs_u32 col0 = tid << 3u; // contiguous within stream [0..2040]
    const qs_u32 k_global = c * 2048u + col0; // exact column in 8192-wide xn row!
    const qs_u64 stream_base = (qs_u64)tgid * 2048ull + (qs_u64)col0;
    const qs_u64 tok_base = (qs_u64)tok * 2048ull + (qs_u64)col0;
    const qs_u64 norm_base = (qs_u64)c * 2048ull + (qs_u64)col0;

    const float w_inj = 2.0f * qs_sigmoid_amdgpu_exp2_f32(inject[(qs_u64)tok * (qs_u64)p.inject_stride_elems + (qs_u64)c] * 0.25f);
    const float w_shexp = (p.has_shexp != 0u)
        ? qs_sigmoid_amdgpu_exp2_f32(shexp_gate[(qs_u64)tok * (qs_u64)p.shexp_gate_stride_elems])
        : 0.0f;

    float res[8], bo[8];
    qs_hint_rot_fast::load_f32x8(res_hc + stream_base, res);
    qs_hint_rot_fast::load_f32x8(block_out + tok_base, bo);
    if (p.has_shexp != 0u) {
        float so[8];
        qs_hint_rot_fast::load_f32x8(shexp_out + tok_base, so);
#if defined(__clang__)
#pragma clang loop unroll(full)
#endif
        for (qs_u32 r = 0u; r < 8u; ++r) bo[r] = qs_fma(so[r], w_shexp, bo[r]);
    }
    float local_sq = 0.0f;
#if defined(__clang__)
#pragma clang loop unroll(full)
#endif
    for (qs_u32 r = 0u; r < 8u; ++r) {
        const float u = qs_fma(bo[r], w_inj, res[r]);
        res[r] = u;
        local_sq = qs_fma(u, u, local_sq);
    }
    qs_hint_rot_fast::store_f32x8(res_hc + stream_base, res);

    local_sq += QS_SHFL_XOR_F32(local_sq, 16u);
    local_sq += QS_SHFL_XOR_F32(local_sq, 8u);
    local_sq += QS_SHFL_XOR_F32(local_sq, 4u);
    local_sq += QS_SHFL_XOR_F32(local_sq, 2u);
    local_sq += QS_SHFL_XOR_F32(local_sq, 1u);
    QS_SHARED(float, w_red, 8);
    if (lane == 0u) w_red[wave] = local_sq;
    QS_BARRIER_TG();
    const float sum_sq = ((w_red[0] + w_red[1]) + (w_red[2] + w_red[3])) + ((w_red[4] + w_red[5]) + (w_red[6] + w_red[7]));
    const float inv_rms = qs_rsqrt_precise(sum_sq * (1.0f / 2048.0f) + p.eps);

    float nw[8];
    qs_hint_rot_fast::load_f32x8(next_norm_w + norm_base, nw);
    bool local_nonfinite = false;
#if defined(__clang__)
#pragma clang loop unroll(full)
#endif
    for (qs_u32 r = 0u; r < 8u; ++r) {
        const float y = (res[r] * nw[r]) * inv_rms;
        res[r] = y;
        if (!!qs_hint_rot_fast::bit_is_nonfinite(y)) local_nonfinite = true;
    }
    qs_hint_rot_fast::store_f32x8(out_xn + stream_base, res);

    // Inline FWHT-256 + B256F quant directly from registers (zero DRAM round-trip!)
    const bool row_nonfinite = (qs_simd32_or_u32_precise(local_nonfinite ? 1u : 0u) != 0u);
    qs_hint_rot_fast::apply_sign8(res, k_global);
    qs_fwht::fwht256_in_reg(res, lane);
    const qs_fwht::Block256QuantScale q = qs_fwht::block256_quant_scale(res, 1.0e-20f, row_nonfinite);
    if (lane == 0u) {
        const qs_u32 g = c * 8u + wave; // 0..31 within 8192-wide row
        rot_s[(qs_u64)tok * 32ull + (qs_u64)g] = q.sv;
    }
    qs_hint_rot_fast::store_i8x8_quant(rot_q + stream_base, res, q.inv);
}

// 8b. FUSED HC Combine + Next Grouped RMSNorm + Next Inject Partials (`[B, 4, 4]`) + FWHT-256 (`i8`)!
//     Eliminates 77/80 standalone `qs_fmt_hint_inject_f32` dispatches & 10.74 GB DRAM reads of `xn`!
//     - Reads `cur_inj_part[tok, 0..3, c]` (when `inject_stride_elems == 16`) OR flat `inject[tok, c]` (stride == 4).
//     - Computes 4 per-stream dot products against `next_inj_w[0..3, c*2048..+2048]` (`F32`) while `xn`
//       is ALREADY in registers `res[0..7]`, writing `next_inj_part[tok * 16 + c * 4 + 0..3]`.
//     - 0-ULP deterministic across all `M = 1..8192`!
QS_KERNEL qs_fmt_hint_hc_comb_norm_fwht256_inj_q8(
    QS_BUF_OUT(float, res_hc, 0),
    QS_BUF_IN(float, block_out, 1),
    QS_BUF_IN(float, inject, 2),
    QS_BUF_IN(float, shexp_out, 3),
    QS_BUF_IN(float, shexp_gate, 4),
    QS_BUF_IN(float, next_norm_w, 5),
    QS_BUF_OUT(float, out_xn, 6),
    QS_BUF_OUT(qs_i8, rot_q, 7),
    QS_BUF_OUT(float, rot_s, 8),
    QS_BUF_IN(float, next_inj_w, 9),
    QS_BUF_OUT(float, next_inj_part, 10),
    QS_PARAM(QsHintHcCombNormParams, p, 11)
    QS_METAL_TG1_TID_ATTRS
) {
    const qs_u32 tgid = QS_TG1_IDX();
    const qs_u32 tid = QS_THREAD_IDX_FLAT();
    if (tid >= 256u || p.B == 0u || p.dim != 2048u) return;
    if (tgid >= p.B * 4u) return;

    const qs_u32 tok = tgid >> 2u;
    const qs_u32 c = tgid & 3u;
    const qs_u32 wave = tid >> 5u;
    const qs_u32 lane = tid & 31u;
    const qs_u32 col0 = tid << 3u;
    const qs_u32 k_global = c * 2048u + col0;
    const qs_u64 stream_base = (qs_u64)tgid * 2048ull + (qs_u64)col0;
    const qs_u64 tok_base = (qs_u64)tok * 2048ull + (qs_u64)col0;
    const qs_u64 norm_base = (qs_u64)c * 2048ull + (qs_u64)col0;

    float inj_raw;
    if (p.inject_stride_elems == 16u) {
        const qs_u64 ib = (qs_u64)tok * 16ull;
        inj_raw = (inject[ib + 0u + c] + inject[ib + 4u + c]) + (inject[ib + 8u + c] + inject[ib + 12u + c]);
    } else {
        inj_raw = inject[(qs_u64)tok * (qs_u64)p.inject_stride_elems + (qs_u64)c];
    }
    const float w_inj = 2.0f * qs_sigmoid_amdgpu_exp2_f32(inj_raw * 0.25f);
    const float w_shexp = (p.has_shexp != 0u)
        ? qs_sigmoid_amdgpu_exp2_f32(shexp_gate[(qs_u64)tok * (qs_u64)p.shexp_gate_stride_elems])
        : 0.0f;

    float res[8], bo[8];
    qs_hint_rot_fast::load_f32x8(res_hc + stream_base, res);
    qs_hint_rot_fast::load_f32x8(block_out + tok_base, bo);
    if (p.has_shexp != 0u) {
        float so[8];
        qs_hint_rot_fast::load_f32x8(shexp_out + tok_base, so);
#if defined(__clang__)
#pragma clang loop unroll(full)
#endif
        for (qs_u32 r = 0u; r < 8u; ++r) bo[r] = qs_fma(so[r], w_shexp, bo[r]);
    }
    float local_sq = 0.0f;
#if defined(__clang__)
#pragma clang loop unroll(full)
#endif
    for (qs_u32 r = 0u; r < 8u; ++r) {
        const float u = qs_fma(bo[r], w_inj, res[r]);
        res[r] = u;
        local_sq = qs_fma(u, u, local_sq);
    }
    qs_hint_rot_fast::store_f32x8(res_hc + stream_base, res);

    local_sq += QS_SHFL_XOR_F32(local_sq, 16u);
    local_sq += QS_SHFL_XOR_F32(local_sq, 8u);
    local_sq += QS_SHFL_XOR_F32(local_sq, 4u);
    local_sq += QS_SHFL_XOR_F32(local_sq, 2u);
    local_sq += QS_SHFL_XOR_F32(local_sq, 1u);
    QS_SHARED(float, w_red, 32); // reused for both RMS sum_sq (8 floats) and inject (32 floats)!
    if (lane == 0u) w_red[wave] = local_sq;
    QS_BARRIER_TG();
    const float sum_sq = ((w_red[0] + w_red[1]) + (w_red[2] + w_red[3])) + ((w_red[4] + w_red[5]) + (w_red[6] + w_red[7]));
    const float inv_rms = qs_rsqrt_precise(sum_sq * (1.0f / 2048.0f) + p.eps);

    float nw[8];
    qs_hint_rot_fast::load_f32x8(next_norm_w + norm_base, nw);
    bool local_nonfinite = false;
#if defined(__clang__)
#pragma clang loop unroll(full)
#endif
    for (qs_u32 r = 0u; r < 8u; ++r) {
        const float y = (res[r] * nw[r]) * inv_rms;
        res[r] = y;
        if (!!qs_hint_rot_fast::bit_is_nonfinite(y)) local_nonfinite = true;
    }
    if (p.write_norm == 1u) {
        qs_hint_rot_fast::store_f32x8(out_xn + stream_base, res);
    } else if (p.write_norm == 2u && tid == 0u) {
        out_xn[tgid] = inv_rms;
    }

    // Fused next-HC inject partial dot products directly from registers `res[0..7]`!
    float inj0 = 0.0f, inj1 = 0.0f, inj2 = 0.0f, inj3 = 0.0f;
    {
        float w0[8], w1[8], w2[8], w3[8];
        qs_hint_rot_fast::load_f32x8(next_inj_w + 0ull * 8192ull + (qs_u64)k_global, w0);
        qs_hint_rot_fast::load_f32x8(next_inj_w + 1ull * 8192ull + (qs_u64)k_global, w1);
        qs_hint_rot_fast::load_f32x8(next_inj_w + 2ull * 8192ull + (qs_u64)k_global, w2);
        qs_hint_rot_fast::load_f32x8(next_inj_w + 3ull * 8192ull + (qs_u64)k_global, w3);
#if defined(__clang__)
#pragma clang loop unroll(full)
#endif
        for (qs_u32 r = 0u; r < 8u; ++r) {
            inj0 = qs_fma(w0[r], res[r], inj0);
            inj1 = qs_fma(w1[r], res[r], inj1);
            inj2 = qs_fma(w2[r], res[r], inj2);
            inj3 = qs_fma(w3[r], res[r], inj3);
        }
    }

    // Inline FWHT-256 + B256F quant directly from registers!
    const bool row_nonfinite = (qs_simd32_or_u32_precise(local_nonfinite ? 1u : 0u) != 0u);
    qs_hint_rot_fast::apply_sign8(res, k_global);
    qs_fwht::fwht256_in_reg(res, lane);
    const qs_fwht::Block256QuantScale q = qs_fwht::block256_quant_scale(res, 1.0e-20f, row_nonfinite);
    if (lane == 0u) {
        const qs_u32 g = c * 8u + wave;
        rot_s[(qs_u64)tok * 32ull + (qs_u64)g] = q.sv;
    }
    qs_hint_rot_fast::store_i8x8_quant(rot_q + stream_base, res, q.inv);

    // Reduce 4 inject partials across the 8 waves of this stream `c` -> `next_inj_part[tok*16 + c*4 + 0..3]`.
    QS_BARRIER_TG();
    float ivals[4] = { inj0, inj1, inj2, inj3 };
#if defined(__clang__)
#pragma clang loop unroll(full)
#endif
    for (qs_u32 ri = 0u; ri < 4u; ++ri) {
        float v = ivals[ri];
        v += QS_SHFL_XOR_F32(v, 16u);
        v += QS_SHFL_XOR_F32(v, 8u);
        v += QS_SHFL_XOR_F32(v, 4u);
        v += QS_SHFL_XOR_F32(v, 2u);
        v += QS_SHFL_XOR_F32(v, 1u);
        if (lane == 0u) w_red[wave * 4u + ri] = v;
    }
    QS_BARRIER_TG();
    if (tid < 4u) {
        const float s0 = (w_red[0u + tid] + w_red[4u + tid]) + (w_red[8u + tid] + w_red[12u + tid]);
        const float s1 = (w_red[16u + tid] + w_red[20u + tid]) + (w_red[24u + tid] + w_red[28u + tid]);
        next_inj_part[(qs_u64)tok * 16ull + (qs_u64)c * 4ull + (qs_u64)tid] = s0 + s1;
    }
}

// 8c. Also allow `qs_fmt_hint_hc_comb_norm_f32` to consume `inject_stride_elems == 16` partials
//     (used on last layer / before PLE layers after a fused-inject layer!).
QS_KERNEL qs_fmt_hint_hc_comb_norm_inj_f32(
    QS_BUF_OUT(float, res_hc, 0),
    QS_BUF_IN(float, block_out, 1),
    QS_BUF_IN(float, inject, 2),
    QS_BUF_IN(float, shexp_out, 3),
    QS_BUF_IN(float, shexp_gate, 4),
    QS_BUF_IN(float, next_norm_w, 5),
    QS_BUF_OUT(float, out_xn, 6),
    QS_PARAM(QsHintHcCombNormParams, p, 7)
    QS_METAL_TG1_TID_ATTRS
) {
    const qs_u32 tgid = QS_TG1_IDX();
    const qs_u32 tid = QS_THREAD_IDX_FLAT();
    if (tid >= 256u || p.B == 0u || p.dim != 2048u) return;
    if (tgid >= p.B * 4u) return;

    const qs_u32 tok = tgid >> 2u;
    const qs_u32 c = tgid & 3u;
    const qs_u32 col0 = tid << 3u;
    const qs_u64 stream_base = (qs_u64)tgid * 2048ull + (qs_u64)col0;
    const qs_u64 tok_base = (qs_u64)tok * 2048ull + (qs_u64)col0;
    const qs_u64 norm_base = (qs_u64)c * 2048ull + (qs_u64)col0;

    float inj_raw;
    if (p.inject_stride_elems == 16u) {
        const qs_u64 ib = (qs_u64)tok * 16ull;
        inj_raw = (inject[ib + 0u + c] + inject[ib + 4u + c]) + (inject[ib + 8u + c] + inject[ib + 12u + c]);
    } else {
        inj_raw = inject[(qs_u64)tok * (qs_u64)p.inject_stride_elems + (qs_u64)c];
    }
    const float w_inj = 2.0f * qs_sigmoid_amdgpu_exp2_f32(inj_raw * 0.25f);
    const float w_shexp = (p.has_shexp != 0u)
        ? qs_sigmoid_amdgpu_exp2_f32(shexp_gate[(qs_u64)tok * (qs_u64)p.shexp_gate_stride_elems])
        : 0.0f;

    float res[8], bo[8];
    qs_hint_rot_fast::load_f32x8(res_hc + stream_base, res);
    qs_hint_rot_fast::load_f32x8(block_out + tok_base, bo);
    if (p.has_shexp != 0u) {
        float so[8];
        qs_hint_rot_fast::load_f32x8(shexp_out + tok_base, so);
#if defined(__clang__)
#pragma clang loop unroll(full)
#endif
        for (qs_u32 r = 0u; r < 8u; ++r) bo[r] = qs_fma(so[r], w_shexp, bo[r]);
    }
    float local_sq = 0.0f;
#if defined(__clang__)
#pragma clang loop unroll(full)
#endif
    for (qs_u32 r = 0u; r < 8u; ++r) {
        const float u = qs_fma(bo[r], w_inj, res[r]);
        res[r] = u;
        local_sq = qs_fma(u, u, local_sq);
    }
    qs_hint_rot_fast::store_f32x8(res_hc + stream_base, res);
    if (p.write_norm == 0u) return;

    local_sq += QS_SHFL_XOR_F32(local_sq, 16u);
    local_sq += QS_SHFL_XOR_F32(local_sq, 8u);
    local_sq += QS_SHFL_XOR_F32(local_sq, 4u);
    local_sq += QS_SHFL_XOR_F32(local_sq, 2u);
    local_sq += QS_SHFL_XOR_F32(local_sq, 1u);
    QS_SHARED(float, w_red, 8);
    if ((tid & 31u) == 0u) w_red[tid >> 5u] = local_sq;
    QS_BARRIER_TG();
    const float sum_sq = ((w_red[0] + w_red[1]) + (w_red[2] + w_red[3])) + ((w_red[4] + w_red[5]) + (w_red[6] + w_red[7]));
    const float inv_rms = qs_rsqrt_precise(sum_sq * (1.0f / 2048.0f) + p.eps);

    float nw[8];
    qs_hint_rot_fast::load_f32x8(next_norm_w + norm_base, nw);
#if defined(__clang__)
#pragma clang loop unroll(full)
#endif
    for (qs_u32 r = 0u; r < 8u; ++r) res[r] = (res[r] * nw[r]) * inv_rms;
    if (p.write_norm == 1u) {
        qs_hint_rot_fast::store_f32x8(out_xn + stream_base, res);
    } else if (p.write_norm == 2u && tid == 0u) {
        out_xn[tgid] = inv_rms;
    }
}

#if defined(__HIP__) && defined(__AMDGCN__)
// 8d. FUSED MoE FP16 Combine (`8` routed experts directly from `moe_ypair_f16[tok_slot]`) +
//     Shared Expert Combine + HC Combine + Next Grouped RMSNorm (`rstd` or `xn`) + Next Inject Partials + FWHT-256!
//     Eliminates `qs_rdna_hint_moe_combine_f16` (`143 ms`) + `block_out` write/read (`~50 ms`) + `out_xn` (`~230 ms`)!
//     100% 0-ULP identical to `qs_rdna_hint_moe_combine_f16` -> `qs_fmt_hint_hc_comb_norm_fwht256_inj_q8`.
QS_KERNEL qs_fmt_hint_hc_comb_moe16_norm_fwht256_inj_q8(
    QS_BUF_OUT(float, res_hc, 0),
    QS_BUF_IN(__fp16, moe_ypair_f16, 1),
    QS_BUF_IN(float, inject, 2),
    QS_BUF_IN(float, shexp_out, 3),
    QS_BUF_IN(float, shexp_gate, 4),
    QS_BUF_IN(float, next_norm_w, 5),
    QS_BUF_OUT(float, out_xn, 6),
    QS_BUF_OUT(qs_i8, rot_q, 7),
    QS_BUF_OUT(float, rot_s, 8),
    QS_BUF_IN(float, next_inj_w, 9),
    QS_BUF_OUT(float, next_inj_part, 10),
    QS_BUF_IN(qs_u32, moe_tok_slot, 11),
    QS_PARAM(QsHintHcCombNormParams, p, 12)
    QS_METAL_TG1_TID_ATTRS
) {
    const qs_u32 tgid = QS_TG1_IDX();
    const qs_u32 tid = QS_THREAD_IDX_FLAT();
    if (tid >= 256u || p.B == 0u || p.dim != 2048u) return;
    if (tgid >= p.B * 4u) return;

    const qs_u32 tok = tgid >> 2u;
    const qs_u32 c = tgid & 3u;
    const qs_u32 wave = tid >> 5u;
    const qs_u32 lane = tid & 31u;
    const qs_u32 col0 = tid << 3u;
    const qs_u32 k_global = c * 2048u + col0;
    const qs_u64 stream_base = (qs_u64)tgid * 2048ull + (qs_u64)col0;
    const qs_u64 tok_base = (qs_u64)tok * 2048ull + (qs_u64)col0;
    const qs_u64 norm_base = (qs_u64)c * 2048ull + (qs_u64)col0;

    float inj_raw;
    if (p.inject_stride_elems == 16u) {
        const qs_u64 ib = (qs_u64)tok * 16ull;
        inj_raw = (inject[ib + 0u + c] + inject[ib + 4u + c]) + (inject[ib + 8u + c] + inject[ib + 12u + c]);
    } else {
        inj_raw = inject[(qs_u64)tok * (qs_u64)p.inject_stride_elems + (qs_u64)c];
    }
    const float w_inj = 2.0f * qs_sigmoid_amdgpu_exp2_f32(inj_raw * 0.25f);
    const float w_shexp = (p.has_shexp != 0u)
        ? qs_sigmoid_amdgpu_exp2_f32(shexp_gate[(qs_u64)tok * (qs_u64)p.shexp_gate_stride_elems])
        : 0.0f;

    float bo[8] = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };
    {
        typedef __fp16 qs_h8 __attribute__((ext_vector_type(8)));
        const qs_u64 sb = (qs_u64)tok * 8ull;
#if defined(__clang__)
#pragma clang loop unroll(full)
#endif
        for (qs_u32 k = 0u; k < 8u; ++k) {
            const qs_u32 slot = moe_tok_slot[sb + (qs_u64)k];
            const qs_h8 hv = *reinterpret_cast<const qs_h8*>(moe_ypair_f16 + (qs_u64)slot * 2048ull + (qs_u64)col0);
            bo[0] += (float)hv[0]; bo[1] += (float)hv[1];
            bo[2] += (float)hv[2]; bo[3] += (float)hv[3];
            bo[4] += (float)hv[4]; bo[5] += (float)hv[5];
            bo[6] += (float)hv[6]; bo[7] += (float)hv[7];
        }
    }
    if (p.has_shexp != 0u) {
        float so[8];
        qs_hint_rot_fast::load_f32x8(shexp_out + tok_base, so);
#if defined(__clang__)
#pragma clang loop unroll(full)
#endif
        for (qs_u32 r = 0u; r < 8u; ++r) bo[r] = qs_fma(so[r], w_shexp, bo[r]);
    }
    float res[8];
    qs_hint_rot_fast::load_f32x8(res_hc + stream_base, res);
    float local_sq = 0.0f;
#if defined(__clang__)
#pragma clang loop unroll(full)
#endif
    for (qs_u32 r = 0u; r < 8u; ++r) {
        const float u = qs_fma(bo[r], w_inj, res[r]);
        res[r] = u;
        local_sq = qs_fma(u, u, local_sq);
    }
    qs_hint_rot_fast::store_f32x8(res_hc + stream_base, res);

    local_sq += QS_SHFL_XOR_F32(local_sq, 16u);
    local_sq += QS_SHFL_XOR_F32(local_sq, 8u);
    local_sq += QS_SHFL_XOR_F32(local_sq, 4u);
    local_sq += QS_SHFL_XOR_F32(local_sq, 2u);
    local_sq += QS_SHFL_XOR_F32(local_sq, 1u);
    QS_SHARED(float, w_red, 32);
    if (lane == 0u) w_red[wave] = local_sq;
    QS_BARRIER_TG();
    const float sum_sq = ((w_red[0] + w_red[1]) + (w_red[2] + w_red[3])) + ((w_red[4] + w_red[5]) + (w_red[6] + w_red[7]));
    const float inv_rms = qs_rsqrt_precise(sum_sq * (1.0f / 2048.0f) + p.eps);

    float nw[8];
    qs_hint_rot_fast::load_f32x8(next_norm_w + norm_base, nw);
    bool local_nonfinite = false;
#if defined(__clang__)
#pragma clang loop unroll(full)
#endif
    for (qs_u32 r = 0u; r < 8u; ++r) {
        const float y = (res[r] * nw[r]) * inv_rms;
        res[r] = y;
        if (!!qs_hint_rot_fast::bit_is_nonfinite(y)) local_nonfinite = true;
    }
    if (p.write_norm == 1u) {
        qs_hint_rot_fast::store_f32x8(out_xn + stream_base, res);
    } else if (p.write_norm == 2u && tid == 0u) {
        out_xn[tgid] = inv_rms;
    }

    float inj0 = 0.0f, inj1 = 0.0f, inj2 = 0.0f, inj3 = 0.0f;
    {
        float w0[8], w1[8], w2[8], w3[8];
        qs_hint_rot_fast::load_f32x8(next_inj_w + 0ull * 8192ull + (qs_u64)k_global, w0);
        qs_hint_rot_fast::load_f32x8(next_inj_w + 1ull * 8192ull + (qs_u64)k_global, w1);
        qs_hint_rot_fast::load_f32x8(next_inj_w + 2ull * 8192ull + (qs_u64)k_global, w2);
        qs_hint_rot_fast::load_f32x8(next_inj_w + 3ull * 8192ull + (qs_u64)k_global, w3);
#if defined(__clang__)
#pragma clang loop unroll(full)
#endif
        for (qs_u32 r = 0u; r < 8u; ++r) {
            inj0 = qs_fma(w0[r], res[r], inj0);
            inj1 = qs_fma(w1[r], res[r], inj1);
            inj2 = qs_fma(w2[r], res[r], inj2);
            inj3 = qs_fma(w3[r], res[r], inj3);
        }
    }

    const bool row_nonfinite = (qs_simd32_or_u32_precise(local_nonfinite ? 1u : 0u) != 0u);
    qs_hint_rot_fast::apply_sign8(res, k_global);
    qs_fwht::fwht256_in_reg(res, lane);
    const qs_fwht::Block256QuantScale q = qs_fwht::block256_quant_scale(res, 1.0e-20f, row_nonfinite);
    if (lane == 0u) {
        const qs_u32 g = c * 8u + wave;
        rot_s[(qs_u64)tok * 32ull + (qs_u64)g] = q.sv;
    }
    qs_hint_rot_fast::store_i8x8_quant(rot_q + stream_base, res, q.inv);

    QS_BARRIER_TG();
    float ivals[4] = { inj0, inj1, inj2, inj3 };
#if defined(__clang__)
#pragma clang loop unroll(full)
#endif
    for (qs_u32 ri = 0u; ri < 4u; ++ri) {
        float v = ivals[ri];
        v += QS_SHFL_XOR_F32(v, 16u);
        v += QS_SHFL_XOR_F32(v, 8u);
        v += QS_SHFL_XOR_F32(v, 4u);
        v += QS_SHFL_XOR_F32(v, 2u);
        v += QS_SHFL_XOR_F32(v, 1u);
        if (lane == 0u) w_red[wave * 4u + ri] = v;
    }
    QS_BARRIER_TG();
    if (tid < 4u) {
        const float s0 = (w_red[0u + tid] + w_red[4u + tid]) + (w_red[8u + tid] + w_red[12u + tid]);
        const float s1 = (w_red[16u + tid] + w_red[20u + tid]) + (w_red[24u + tid] + w_red[28u + tid]);
        next_inj_part[(qs_u64)tok * 16ull + (qs_u64)c * 4ull + (qs_u64)tid] = s0 + s1;
    }
}

// 8e. FUSED MoE FP16 Combine + HC Combine + Optional Norm (no FWHT — before PLE & final layer).
QS_KERNEL qs_fmt_hint_hc_comb_moe16_norm_inj_f32(
    QS_BUF_OUT(float, res_hc, 0),
    QS_BUF_IN(__fp16, moe_ypair_f16, 1),
    QS_BUF_IN(float, inject, 2),
    QS_BUF_IN(float, shexp_out, 3),
    QS_BUF_IN(float, shexp_gate, 4),
    QS_BUF_IN(float, next_norm_w, 5),
    QS_BUF_OUT(float, out_xn, 6),
    QS_BUF_IN(qs_u32, moe_tok_slot, 7),
    QS_PARAM(QsHintHcCombNormParams, p, 8)
    QS_METAL_TG1_TID_ATTRS
) {
    const qs_u32 tgid = QS_TG1_IDX();
    const qs_u32 tid = QS_THREAD_IDX_FLAT();
    if (tid >= 256u || p.B == 0u || p.dim != 2048u) return;
    if (tgid >= p.B * 4u) return;

    const qs_u32 tok = tgid >> 2u;
    const qs_u32 c = tgid & 3u;
    const qs_u32 col0 = tid << 3u;
    const qs_u64 stream_base = (qs_u64)tgid * 2048ull + (qs_u64)col0;
    const qs_u64 tok_base = (qs_u64)tok * 2048ull + (qs_u64)col0;
    const qs_u64 norm_base = (qs_u64)c * 2048ull + (qs_u64)col0;

    float inj_raw;
    if (p.inject_stride_elems == 16u) {
        const qs_u64 ib = (qs_u64)tok * 16ull;
        inj_raw = (inject[ib + 0u + c] + inject[ib + 4u + c]) + (inject[ib + 8u + c] + inject[ib + 12u + c]);
    } else {
        inj_raw = inject[(qs_u64)tok * (qs_u64)p.inject_stride_elems + (qs_u64)c];
    }
    const float w_inj = 2.0f * qs_sigmoid_amdgpu_exp2_f32(inj_raw * 0.25f);
    const float w_shexp = (p.has_shexp != 0u)
        ? qs_sigmoid_amdgpu_exp2_f32(shexp_gate[(qs_u64)tok * (qs_u64)p.shexp_gate_stride_elems])
        : 0.0f;

    float bo[8] = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };
    {
        typedef __fp16 qs_h8 __attribute__((ext_vector_type(8)));
        const qs_u64 sb = (qs_u64)tok * 8ull;
#if defined(__clang__)
#pragma clang loop unroll(full)
#endif
        for (qs_u32 k = 0u; k < 8u; ++k) {
            const qs_u32 slot = moe_tok_slot[sb + (qs_u64)k];
            const qs_h8 hv = *reinterpret_cast<const qs_h8*>(moe_ypair_f16 + (qs_u64)slot * 2048ull + (qs_u64)col0);
            bo[0] += (float)hv[0]; bo[1] += (float)hv[1];
            bo[2] += (float)hv[2]; bo[3] += (float)hv[3];
            bo[4] += (float)hv[4]; bo[5] += (float)hv[5];
            bo[6] += (float)hv[6]; bo[7] += (float)hv[7];
        }
    }
    if (p.has_shexp != 0u) {
        float so[8];
        qs_hint_rot_fast::load_f32x8(shexp_out + tok_base, so);
#if defined(__clang__)
#pragma clang loop unroll(full)
#endif
        for (qs_u32 r = 0u; r < 8u; ++r) bo[r] = qs_fma(so[r], w_shexp, bo[r]);
    }
    float res[8];
    qs_hint_rot_fast::load_f32x8(res_hc + stream_base, res);
    float local_sq = 0.0f;
#if defined(__clang__)
#pragma clang loop unroll(full)
#endif
    for (qs_u32 r = 0u; r < 8u; ++r) {
        const float u = qs_fma(bo[r], w_inj, res[r]);
        res[r] = u;
        local_sq = qs_fma(u, u, local_sq);
    }
    qs_hint_rot_fast::store_f32x8(res_hc + stream_base, res);
    if (p.write_norm == 0u) return;

    local_sq += QS_SHFL_XOR_F32(local_sq, 16u);
    local_sq += QS_SHFL_XOR_F32(local_sq, 8u);
    local_sq += QS_SHFL_XOR_F32(local_sq, 4u);
    local_sq += QS_SHFL_XOR_F32(local_sq, 2u);
    local_sq += QS_SHFL_XOR_F32(local_sq, 1u);
    QS_SHARED(float, w_red, 8);
    if ((tid & 31u) == 0u) w_red[tid >> 5u] = local_sq;
    QS_BARRIER_TG();
    const float sum_sq = ((w_red[0] + w_red[1]) + (w_red[2] + w_red[3])) + ((w_red[4] + w_red[5]) + (w_red[6] + w_red[7]));
    const float inv_rms = qs_rsqrt_precise(sum_sq * (1.0f / 2048.0f) + p.eps);

    float nw[8];
    qs_hint_rot_fast::load_f32x8(next_norm_w + norm_base, nw);
#if defined(__clang__)
#pragma clang loop unroll(full)
#endif
    for (qs_u32 r = 0u; r < 8u; ++r) res[r] = (res[r] * nw[r]) * inv_rms;
    if (p.write_norm == 1u) {
        qs_hint_rot_fast::store_f32x8(out_xn + stream_base, res);
    } else if (p.write_norm == 2u && tid == 0u) {
        out_xn[tgid] = inv_rms;
    }
}
#endif // __HIP__ && __AMDGCN__

// 6. 2D-Parallel F32 GEMM (`qs_fmt_hint_gemm_f32_f32`) for low-M F32 weights
//    (`block_inject_weight [4, 8192]`, `in_proj_ba [64, 2048]`) with float4 loads!
struct QsHintGemmF32Params {
    qs_u32 B;
    qs_u32 M;
    qs_u32 K;
    qs_u32 y_stride_elems;
    qs_u32 x_stride_elems;
    qs_u32 _pad;
};
QS_STATIC_ASSERT(sizeof(QsHintGemmF32Params) == 24, "");

QS_KERNEL qs_fmt_hint_gemm_f32_f32(
    QS_BUF_OUT(float, y_out, 0),
    QS_BUF_IN(float, w_f32, 1),
    QS_BUF_IN(float, x_in, 2),
    QS_PARAM(QsHintGemmF32Params, p, 3)
    QS_METAL_TG1_TID_ATTRS
) {
    const qs_u32 lane = QS_THREAD_IDX_FLAT();
    if (lane >= 32u || p.B == 0u || p.M == 0u || p.K == 0u) return;

    const qs_u32 n_btiles = (p.B + 7u) >> 3u;
    const qs_u32 tgid = QS_TG1_IDX();
    const qs_u32 row = tgid / n_btiles;
    const qs_u32 bt = tgid - row * n_btiles;
    if (row >= p.M) return;

    const qs_u32 b0 = bt << 3u;
    const qs_u32 rem = p.B - b0;
    const qs_u32 bn = (rem < 8u) ? rem : 8u;

    const qs_u64 w_base = (qs_u64)row * (qs_u64)p.K;
    const qs_u64 xs = (qs_u64)p.x_stride_elems;
    const qs_u64 ys = (qs_u64)p.y_stride_elems;

    if (bn == 1u) {
        float acc = 0.0f;
        const qs_u64 x0 = (qs_u64)b0 * xs;
        for (qs_u32 k = lane * 4u; k < p.K; k += 128u) {
#if defined(__HIP__) && defined(__AMDGCN__)
            const qs_hint_rot_fast::qs_f4 wv = *reinterpret_cast<const qs_hint_rot_fast::qs_f4*>(w_f32 + w_base + (qs_u64)k);
            const qs_hint_rot_fast::qs_f4 xv = *reinterpret_cast<const qs_hint_rot_fast::qs_f4*>(x_in + x0 + (qs_u64)k);
            acc = qs_fma(wv[3], xv[3], qs_fma(wv[2], xv[2], qs_fma(wv[1], xv[1], qs_fma(wv[0], xv[0], acc))));
#else
            const qs_u64 wk = w_base + (qs_u64)k;
            const qs_u64 xk = x0 + (qs_u64)k;
            acc = qs_fma(w_f32[wk + 0u], x_in[xk + 0u], acc);
            acc = qs_fma(w_f32[wk + 1u], x_in[xk + 1u], acc);
            acc = qs_fma(w_f32[wk + 2u], x_in[xk + 2u], acc);
            acc = qs_fma(w_f32[wk + 3u], x_in[xk + 3u], acc);
#endif
        }
        acc = acc + QS_SHFL_XOR_F32(acc, 16u);
        acc = acc + QS_SHFL_XOR_F32(acc, 8u);
        acc = acc + QS_SHFL_XOR_F32(acc, 4u);
        acc = acc + QS_SHFL_XOR_F32(acc, 2u);
        acc = acc + QS_SHFL_XOR_F32(acc, 1u);
        if (lane == 0u) y_out[(qs_u64)b0 * ys + (qs_u64)row] = acc;
        return;
    }

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
    const qs_u64 xb0 = (qs_u64)(b0 + 0u) * xs;
    const qs_u64 xb1 = (bn > 1u) ? ((qs_u64)(b0 + 1u) * xs) : xb0;
    const qs_u64 xb2 = (bn > 2u) ? ((qs_u64)(b0 + 2u) * xs) : xb0;
    const qs_u64 xb3 = (bn > 3u) ? ((qs_u64)(b0 + 3u) * xs) : xb0;
    const qs_u64 xb4 = (bn > 4u) ? ((qs_u64)(b0 + 4u) * xs) : xb0;
    const qs_u64 xb5 = (bn > 5u) ? ((qs_u64)(b0 + 5u) * xs) : xb0;
    const qs_u64 xb6 = (bn > 6u) ? ((qs_u64)(b0 + 6u) * xs) : xb0;
    const qs_u64 xb7 = (bn > 7u) ? ((qs_u64)(b0 + 7u) * xs) : xb0;

    for (qs_u32 k = lane * 4u; k < p.K; k += 128u) {
        const qs_u64 wk = w_base + (qs_u64)k;
#if defined(__HIP__) && defined(__AMDGCN__)
        const qs_hint_rot_fast::qs_f4 wv = *reinterpret_cast<const qs_hint_rot_fast::qs_f4*>(w_f32 + wk);
        const float w0 = wv[0], w1 = wv[1], w2 = wv[2], w3 = wv[3];
        #define DOT4_F4(ACC, XB) do { \
            const qs_hint_rot_fast::qs_f4 xv = *reinterpret_cast<const qs_hint_rot_fast::qs_f4*>(x_in + (XB) + (qs_u64)k); \
            (ACC) = qs_fma(w3, xv[3], qs_fma(w2, xv[2], qs_fma(w1, xv[1], qs_fma(w0, xv[0], (ACC))))); \
        } while (0)
        DOT4_F4(a0, xb0);
        if (bn > 1u) DOT4_F4(a1, xb1);
        if (bn > 2u) DOT4_F4(a2, xb2);
        if (bn > 3u) DOT4_F4(a3, xb3);
        if (bn > 4u) DOT4_F4(a4, xb4);
        if (bn > 5u) DOT4_F4(a5, xb5);
        if (bn > 6u) DOT4_F4(a6, xb6);
        if (bn > 7u) DOT4_F4(a7, xb7);
        #undef DOT4_F4
#else
        const float w0 = w_f32[wk + 0u];
        const float w1 = w_f32[wk + 1u];
        const float w2 = w_f32[wk + 2u];
        const float w3 = w_f32[wk + 3u];
        a0 = qs_fma(w3, x_in[xb0 + k + 3u], qs_fma(w2, x_in[xb0 + k + 2u], qs_fma(w1, x_in[xb0 + k + 1u], qs_fma(w0, x_in[xb0 + k + 0u], a0))));
        if (bn > 1u) a1 = qs_fma(w3, x_in[xb1 + k + 3u], qs_fma(w2, x_in[xb1 + k + 2u], qs_fma(w1, x_in[xb1 + k + 1u], qs_fma(w0, x_in[xb1 + k + 0u], a1))));
        if (bn > 2u) a2 = qs_fma(w3, x_in[xb2 + k + 3u], qs_fma(w2, x_in[xb2 + k + 2u], qs_fma(w1, x_in[xb2 + k + 1u], qs_fma(w0, x_in[xb2 + k + 0u], a2))));
        if (bn > 3u) a3 = qs_fma(w3, x_in[xb3 + k + 3u], qs_fma(w2, x_in[xb3 + k + 2u], qs_fma(w1, x_in[xb3 + k + 1u], qs_fma(w0, x_in[xb3 + k + 0u], a3))));
        if (bn > 4u) a4 = qs_fma(w3, x_in[xb4 + k + 3u], qs_fma(w2, x_in[xb4 + k + 2u], qs_fma(w1, x_in[xb4 + k + 1u], qs_fma(w0, x_in[xb4 + k + 0u], a4))));
        if (bn > 5u) a5 = qs_fma(w3, x_in[xb5 + k + 3u], qs_fma(w2, x_in[xb5 + k + 2u], qs_fma(w1, x_in[xb5 + k + 1u], qs_fma(w0, x_in[xb5 + k + 0u], a5))));
        if (bn > 6u) a6 = qs_fma(w3, x_in[xb6 + k + 3u], qs_fma(w2, x_in[xb6 + k + 2u], qs_fma(w1, x_in[xb6 + k + 1u], qs_fma(w0, x_in[xb6 + k + 0u], a6))));
        if (bn > 7u) a7 = qs_fma(w3, x_in[xb7 + k + 3u], qs_fma(w2, x_in[xb7 + k + 2u], qs_fma(w1, x_in[xb7 + k + 1u], qs_fma(w0, x_in[xb7 + k + 0u], a7))));
#endif
    }

    float vals[8] = { a0, a1, a2, a3, a4, a5, a6, a7 };
#if defined(__clang__)
#pragma clang loop unroll(full)
#endif
    for (qs_u32 bi = 0u; bi < 8u; ++bi) {
        if (bi < bn) {
            float v = vals[bi];
            v = v + QS_SHFL_XOR_F32(v, 16u);
            v = v + QS_SHFL_XOR_F32(v, 8u);
            v = v + QS_SHFL_XOR_F32(v, 4u);
            v = v + QS_SHFL_XOR_F32(v, 2u);
            v = v + QS_SHFL_XOR_F32(v, 1u);
            if (lane == 0u) y_out[(qs_u64)(b0 + bi) * ys + (qs_u64)row] = v;
        }
    }
}

// 10. Fused MTP Embedding + Hidden Broadcast Add (`qs_fmt_hint_mtp_eh_add_f32`)
//     Computes `res_hc[m, c, d] = hp[m * 4 + c, d] + ep[m, d]` for `c in 0..3, d in 0..dim-1`.
//     Grid: `ceil((M * 4 * dim) / 1024)`, TG: `256` (each thread processes 4 contiguous floats).
struct QsHintMtpEhAddParams {
    qs_u32 M;
    qs_u32 dim;
};
QS_STATIC_ASSERT(sizeof(QsHintMtpEhAddParams) == 8, "");

QS_KERNEL qs_fmt_hint_mtp_eh_add_f32(
    QS_BUF_IN(float, ep, 0),
    QS_BUF_IN(float, hp, 1),
    QS_BUF_OUT(float, res_hc, 2),
    QS_PARAM(QsHintMtpEhAddParams, p, 3)
    QS_METAL_TG1_TID_ATTRS
) {
    const qs_u32 dim4 = p.dim >> 2u;
    const qs_u32 gid = QS_TG1_IDX() * 256u + QS_THREAD_IDX_FLAT();
    const qs_u32 total4 = p.M * 4u * dim4;
    if (gid >= total4 || dim4 == 0u) return;

    const qs_u32 stream_row = gid / dim4;
    const qs_u32 d4 = gid - stream_row * dim4;
    const qs_u32 m = stream_row >> 2u;
    const qs_u64 ep_off = ((qs_u64)m * (qs_u64)dim4 + (qs_u64)d4) * 4ull;
    const qs_u64 hp_off = (qs_u64)gid * 4ull;
#if defined(__HIP__) && defined(__AMDGCN__)
    const qs_hint_rot_fast::qs_f4 ev = *reinterpret_cast<const qs_hint_rot_fast::qs_f4*>(ep + ep_off);
    const qs_hint_rot_fast::qs_f4 hv = *reinterpret_cast<const qs_hint_rot_fast::qs_f4*>(hp + hp_off);
    qs_hint_rot_fast::qs_f4 ov;
    ov[0] = hv[0] + ev[0];
    ov[1] = hv[1] + ev[1];
    ov[2] = hv[2] + ev[2];
    ov[3] = hv[3] + ev[3];
    *reinterpret_cast<qs_hint_rot_fast::qs_f4*>(res_hc + hp_off) = ov;
#else
    res_hc[hp_off + 0u] = hp[hp_off + 0u] + ep[ep_off + 0u];
    res_hc[hp_off + 1u] = hp[hp_off + 1u] + ep[ep_off + 1u];
    res_hc[hp_off + 2u] = hp[hp_off + 2u] + ep[ep_off + 2u];
    res_hc[hp_off + 3u] = hp[hp_off + 3u] + ep[ep_off + 3u];
#endif
}

// 11. GPU-side 64K BF16 Embedding Gather (`qs_fmt_hint_embed_bf16_idx_f32`)
//     Reads `*tok_id_ptr` (`i32` written by `qs_fus__llm_greedy_argmax_f32`) and gathers row
//     `embed_bf16[tok * dim .. +dim]` -> `out_f32[0..dim]` so all 3 MTP draft steps chain in 1 CB!
//     Grid: `ceil(dim / 256)`, TG: `256`.
struct QsHintEmbedIdxParams {
    qs_u32 vocab_limit;
    qs_u32 dim;
};
QS_STATIC_ASSERT(sizeof(QsHintEmbedIdxParams) == 8, "");

QS_KERNEL qs_fmt_hint_embed_bf16_idx_f32(
    QS_BUF_OUT(float, out_f32, 0),
    QS_BUF_IN(qs_u16, embed_bf16, 1),
    QS_BUF_IN(qs_i32, tok_id_ptr, 2),
    QS_PARAM(QsHintEmbedIdxParams, p, 3)
    QS_METAL_TG1_TID_ATTRS
) {
    const qs_u32 col = QS_TG1_IDX() * 256u + QS_THREAD_IDX_FLAT();
    if (col >= p.dim) return;
    const qs_i32 raw = tok_id_ptr[0];
    const qs_u32 tid = (raw >= 0 && (qs_u32)raw < p.vocab_limit) ? (qs_u32)raw : 0u;
    const qs_u32 b16 = (qs_u32)embed_bf16[(qs_u64)tid * (qs_u64)p.dim + (qs_u64)col];
    out_f32[col] = qs_bits_to_f32(b16 << 16u);
}

// 12. Single-pass 4-row HC Inject GEMV (`qs_fmt_hint_inject_f32`):
//     Computes `y[b, 0..3] = xn[b, 0..K-1] * W[0..3, 0..K-1]^T` reading `xn[b]` ONCE (4x less DRAM!).
//     Grid: `B`, TG: `256` (8 waves/token, vectorized `float4` loads).
QS_KERNEL qs_fmt_hint_inject_f32(
    QS_BUF_OUT(float, y_out, 0),
    QS_BUF_IN(float, w_f32, 1),
    QS_BUF_IN(float, x_in, 2),
    QS_PARAM(QsHintGemmF32Params, p, 3)
    QS_METAL_TG1_TID_ATTRS
) {
    const qs_u32 b = QS_TG1_IDX();
    const qs_u32 tid = QS_THREAD_IDX_FLAT();
    if (b >= p.B || tid >= 256u || p.M != 4u) return;

    const qs_u64 ks = (qs_u64)p.K;
    const qs_u64 xb = (qs_u64)b * (qs_u64)p.x_stride_elems;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;

    for (qs_u32 k = tid * 4u; k < p.K; k += 1024u) {
#if defined(__HIP__) && defined(__AMDGCN__)
        const qs_hint_rot_fast::qs_f4 xv = *reinterpret_cast<const qs_hint_rot_fast::qs_f4*>(x_in + xb + (qs_u64)k);
        const qs_hint_rot_fast::qs_f4 w0 = *reinterpret_cast<const qs_hint_rot_fast::qs_f4*>(w_f32 + 0ull * ks + (qs_u64)k);
        const qs_hint_rot_fast::qs_f4 w1 = *reinterpret_cast<const qs_hint_rot_fast::qs_f4*>(w_f32 + 1ull * ks + (qs_u64)k);
        const qs_hint_rot_fast::qs_f4 w2 = *reinterpret_cast<const qs_hint_rot_fast::qs_f4*>(w_f32 + 2ull * ks + (qs_u64)k);
        const qs_hint_rot_fast::qs_f4 w3 = *reinterpret_cast<const qs_hint_rot_fast::qs_f4*>(w_f32 + 3ull * ks + (qs_u64)k);
        a0 = qs_fma(w0[0], xv[0], qs_fma(w0[1], xv[1], qs_fma(w0[2], xv[2], qs_fma(w0[3], xv[3], a0))));
        a1 = qs_fma(w1[0], xv[0], qs_fma(w1[1], xv[1], qs_fma(w1[2], xv[2], qs_fma(w1[3], xv[3], a1))));
        a2 = qs_fma(w2[0], xv[0], qs_fma(w2[1], xv[1], qs_fma(w2[2], xv[2], qs_fma(w2[3], xv[3], a2))));
        a3 = qs_fma(w3[0], xv[0], qs_fma(w3[1], xv[1], qs_fma(w3[2], xv[2], qs_fma(w3[3], xv[3], a3))));
#else
        for (qs_u32 i = 0u; i < 4u; ++i) {
            const float xv = x_in[xb + (qs_u64)(k + i)];
            a0 = qs_fma(w_f32[0ull * ks + (qs_u64)(k + i)], xv, a0);
            a1 = qs_fma(w_f32[1ull * ks + (qs_u64)(k + i)], xv, a1);
            a2 = qs_fma(w_f32[2ull * ks + (qs_u64)(k + i)], xv, a2);
            a3 = qs_fma(w_f32[3ull * ks + (qs_u64)(k + i)], xv, a3);
        }
#endif
    }

    const qs_u32 wave = tid >> 5u;
    const qs_u32 lane = tid & 31u;
    QS_SHARED(float, smem, 32); // [8 waves][4 rows]
    float vals[4] = { a0, a1, a2, a3 };
#if defined(__clang__)
#pragma clang loop unroll(full)
#endif
    for (qs_u32 c = 0u; c < 4u; ++c) {
        float v = vals[c];
        v = v + QS_SHFL_XOR_F32(v, 16u);
        v = v + QS_SHFL_XOR_F32(v, 8u);
        v = v + QS_SHFL_XOR_F32(v, 4u);
        v = v + QS_SHFL_XOR_F32(v, 2u);
        v = v + QS_SHFL_XOR_F32(v, 1u);
        if (lane == 0u) smem[wave * 4u + c] = v;
    }
    QS_BARRIER_TG();
    if (tid < 4u) {
        const float s0 = (smem[0u + tid] + smem[4u + tid]) + (smem[8u + tid] + smem[12u + tid]);
        const float s1 = (smem[16u + tid] + smem[20u + tid]) + (smem[24u + tid] + smem[28u + tid]);
        y_out[(qs_u64)b * (qs_u64)p.y_stride_elems + (qs_u64)tid] = s0 + s1;
    }
}

// 13. Tiled F32 Tall-Skinny GEMM (`qs_fmt_hint_gemm_f32_tall`) for `in_proj_ba` (`[B, 64] = [B, 2048] * [64, 2048]^T`):
//     Each WG (`tg_x = 256`) computes an `8 x 32` output tile via LDS (`8*33 + 32*33` floats = 5.3 KiB),
//     reading `x_in` 2x instead of 64x (32x less DRAM traffic at `B=4096`!).
//     Grid: `ceil(B / 8) * ceil(M / 32)`, TG: `256`.
QS_KERNEL qs_fmt_hint_gemm_f32_tall(
    QS_BUF_OUT(float, y_out, 0),
    QS_BUF_IN(float, w_f32, 1),
    QS_BUF_IN(float, x_in, 2),
    QS_PARAM(QsHintGemmF32Params, p, 3)
    QS_METAL_TG1_TID_ATTRS
) {
    const qs_u32 tid = QS_THREAD_IDX_FLAT();
    if (tid >= 256u || p.B == 0u || p.M == 0u || p.K == 0u) return;

    const qs_u32 n_tiles = (p.M + 31u) >> 5u;
    const qs_u32 tgid = QS_TG1_IDX();
    const qs_u32 tb = tgid / n_tiles;
    const qs_u32 tn = tgid - tb * n_tiles;
    const qs_u32 b0 = tb * 8u;
    const qs_u32 n0 = tn * 32u;
    if (b0 >= p.B) return;

    const qs_u32 r = tid >> 5u;  // 0..7
    const qs_u32 c = tid & 31u;  // 0..31
    const qs_u32 gb = b0 + r;
    const qs_u32 gn = n0 + c;
    const qs_u64 xs = (qs_u64)p.x_stride_elems;
    const qs_u64 ks = (qs_u64)p.K;

    QS_SHARED(float, lds_x, 8 * 33);
    QS_SHARED(float, lds_w, 32 * 33);

    float acc = 0.0f;
    for (qs_u32 k0 = 0u; k0 < p.K; k0 += 32u) {
        // Load X[8, 32] (1 float per thread)
        lds_x[r * 33u + c] = (gb < p.B && (k0 + c) < p.K) ? x_in[(qs_u64)gb * xs + (qs_u64)(k0 + c)] : 0.0f;
        // Load W[32, 32] (4 floats per thread: 4 rows x 1 col)
#if defined(__clang__)
#pragma clang loop unroll(full)
#endif
        for (qs_u32 wr = 0u; wr < 4u; ++wr) {
            const qs_u32 lr = r + wr * 8u;
            const qs_u32 wrow = n0 + lr;
            lds_w[lr * 33u + c] = (wrow < p.M && (k0 + c) < p.K) ? w_f32[(qs_u64)wrow * ks + (qs_u64)(k0 + c)] : 0.0f;
        }
        QS_BARRIER_TG();

        const qs_u32 xb = r * 33u;
        const qs_u32 wb = c * 33u;
#if defined(__clang__)
#pragma clang loop unroll(full)
#endif
        for (qs_u32 kk = 0u; kk < 32u; ++kk) {
            acc = qs_fma(lds_x[xb + kk], lds_w[wb + kk], acc);
        }
        QS_BARRIER_TG();
    }

    if (gb < p.B && gn < p.M) {
        y_out[(qs_u64)gb * (qs_u64)p.y_stride_elems + (qs_u64)gn] = acc;
    }
}

// 14. Vectorized Zero-LDS BF16 Router GEMV (`qs_fmt_hint_router_bf16_m4`) for `B = 1..4`, `K % 256 == 0`:
//     - 1 wave32 per output row (`grid_x = M = 256`, `tg_x = 32`, `0` LDS, `0` barriers!).
//     - Reads `8` BF16 weights (`16 B` coalesced `uint4`) ONCE across all `B <= 4` tokens per 256-block.
//     - 0-ULP `B=1 == B=2 == B=3 == B=4` row-invariant!
QS_KERNEL qs_fmt_hint_router_bf16_m4(
    QS_BUF_OUT(float, y_out, 0),
    QS_BUF_IN(qs_u16, w_bf16, 1),
    QS_BUF_IN(float, x_in, 2),
    QS_PARAM(QsHintGemmF32Params, p, 3)
    QS_METAL_TG1_TID_ATTRS
) {
    const qs_u32 m = QS_TG1_IDX();
    const qs_u32 lane = QS_THREAD_IDX_FLAT();
    if (m >= p.M || lane >= 32u || p.B == 0u || p.B > 4u || p.K == 0u) return;

    const qs_u64 w_row = (qs_u64)m * (qs_u64)p.K;
    const qs_u64 x0 = 0ull * (qs_u64)p.x_stride_elems;
    const qs_u64 x1 = (p.B > 1u) ? (1ull * (qs_u64)p.x_stride_elems) : x0;
    const qs_u64 x2 = (p.B > 2u) ? (2ull * (qs_u64)p.x_stride_elems) : x0;
    const qs_u64 x3 = (p.B > 3u) ? (3ull * (qs_u64)p.x_stride_elems) : x0;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (qs_u32 k0 = 0u; k0 < p.K; k0 += 256u) {
        const qs_u32 col = k0 + lane * 8u;
        float w[8];
#if defined(__HIP__) && defined(__AMDGCN__)
        typedef qs_u32 qs_u4_loc __attribute__((ext_vector_type(4)));
        const qs_u4_loc wb = *reinterpret_cast<const qs_u4_loc*>(w_bf16 + w_row + (qs_u64)col);
        w[0] = qs_bits_to_f32((wb[0] & 0xFFFFu) << 16u);
        w[1] = qs_bits_to_f32(wb[0] & 0xFFFF0000u);
        w[2] = qs_bits_to_f32((wb[1] & 0xFFFFu) << 16u);
        w[3] = qs_bits_to_f32(wb[1] & 0xFFFF0000u);
        w[4] = qs_bits_to_f32((wb[2] & 0xFFFFu) << 16u);
        w[5] = qs_bits_to_f32(wb[2] & 0xFFFF0000u);
        w[6] = qs_bits_to_f32((wb[3] & 0xFFFFu) << 16u);
        w[7] = qs_bits_to_f32(wb[3] & 0xFFFF0000u);
#else
        for (qs_u32 i = 0u; i < 8u; ++i) {
            w[i] = qs_bits_to_f32(((qs_u32)w_bf16[w_row + (qs_u64)(col + i)]) << 16u);
        }
#endif
        float xv0[8];
        qs_hint_rot_fast::load_f32x8(x_in + x0 + (qs_u64)col, xv0);
#if defined(__clang__)
#pragma clang loop unroll(full)
#endif
        for (qs_u32 i = 0u; i < 8u; ++i) a0 = qs_fma(w[i], xv0[i], a0);

        if (p.B > 1u) {
            float xv1[8];
            qs_hint_rot_fast::load_f32x8(x_in + x1 + (qs_u64)col, xv1);
#if defined(__clang__)
#pragma clang loop unroll(full)
#endif
            for (qs_u32 i = 0u; i < 8u; ++i) a1 = qs_fma(w[i], xv1[i], a1);
        }
        if (p.B > 2u) {
            float xv2[8];
            qs_hint_rot_fast::load_f32x8(x_in + x2 + (qs_u64)col, xv2);
#if defined(__clang__)
#pragma clang loop unroll(full)
#endif
            for (qs_u32 i = 0u; i < 8u; ++i) a2 = qs_fma(w[i], xv2[i], a2);
        }
        if (p.B > 3u) {
            float xv3[8];
            qs_hint_rot_fast::load_f32x8(x_in + x3 + (qs_u64)col, xv3);
#if defined(__clang__)
#pragma clang loop unroll(full)
#endif
            for (qs_u32 i = 0u; i < 8u; ++i) a3 = qs_fma(w[i], xv3[i], a3);
        }
    }

    a0 += QS_SHFL_XOR_F32(a0, 16u); a0 += QS_SHFL_XOR_F32(a0, 8u); a0 += QS_SHFL_XOR_F32(a0, 4u); a0 += QS_SHFL_XOR_F32(a0, 2u); a0 += QS_SHFL_XOR_F32(a0, 1u);
    if (p.B > 1u) { a1 += QS_SHFL_XOR_F32(a1, 16u); a1 += QS_SHFL_XOR_F32(a1, 8u); a1 += QS_SHFL_XOR_F32(a1, 4u); a1 += QS_SHFL_XOR_F32(a1, 2u); a1 += QS_SHFL_XOR_F32(a1, 1u); }
    if (p.B > 2u) { a2 += QS_SHFL_XOR_F32(a2, 16u); a2 += QS_SHFL_XOR_F32(a2, 8u); a2 += QS_SHFL_XOR_F32(a2, 4u); a2 += QS_SHFL_XOR_F32(a2, 2u); a2 += QS_SHFL_XOR_F32(a2, 1u); }
    if (p.B > 3u) { a3 += QS_SHFL_XOR_F32(a3, 16u); a3 += QS_SHFL_XOR_F32(a3, 8u); a3 += QS_SHFL_XOR_F32(a3, 4u); a3 += QS_SHFL_XOR_F32(a3, 2u); a3 += QS_SHFL_XOR_F32(a3, 1u); }

    if (lane == 0u) {
        y_out[0ull * (qs_u64)p.y_stride_elems + (qs_u64)m] = a0;
        if (p.B > 1u) y_out[1ull * (qs_u64)p.y_stride_elems + (qs_u64)m] = a1;
        if (p.B > 2u) y_out[2ull * (qs_u64)p.y_stride_elems + (qs_u64)m] = a2;
        if (p.B > 3u) y_out[3ull * (qs_u64)p.y_stride_elems + (qs_u64)m] = a3;
    }
}

// 15. Tiled BF16 Tall-Skinny Prefill GEMM (`qs_fmt_hint_gemm_bf16_tall`) for `in_proj_ba` (`[B, 64] = [B, 2048] * [64, 2048]^T`):
//     Each WG (`tg_x = 256`) computes a `32 x 32` output tile (4x more work/WG than 8x32 -> 4x less W traffic,
//     2x smaller BF16 weights -> ~5x faster than `qs_fmt_hint_gemm_f32_tall`!).
//     Grid: `ceil(B / 32) * ceil(M / 32)`, TG: `256` (`8` rows x `32` cols -> each thread computes `4` rows).
QS_KERNEL qs_fmt_hint_gemm_bf16_tall(
    QS_BUF_OUT(float, y_out, 0),
    QS_BUF_IN(qs_u16, w_bf16, 1),
    QS_BUF_IN(float, x_in, 2),
    QS_PARAM(QsHintGemmF32Params, p, 3)
    QS_METAL_TG1_TID_ATTRS
) {
    const qs_u32 tid = QS_THREAD_IDX_FLAT();
    if (tid >= 256u || p.B == 0u || p.M == 0u || p.K == 0u) return;

    const qs_u32 n_tiles = (p.M + 31u) >> 5u;
    const qs_u32 tgid = QS_TG1_IDX();
    const qs_u32 tb = tgid / n_tiles;
    const qs_u32 tn = tgid - tb * n_tiles;
    const qs_u32 b0 = tb * 32u;
    const qs_u32 n0 = tn * 32u;
    if (b0 >= p.B) return;

    const qs_u32 r = tid >> 5u;  // 0..7
    const qs_u32 c = tid & 31u;  // 0..31
    const qs_u32 gn = n0 + c;
    const qs_u64 xs = (qs_u64)p.x_stride_elems;
    const qs_u64 ks = (qs_u64)p.K;

    QS_SHARED(float, lds_x, 32 * 33); // 4.2 KiB
    QS_SHARED(float, lds_w, 32 * 33); // 4.2 KiB -> 8.4 KiB total (max occupancy!)

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    for (qs_u32 k0 = 0u; k0 < p.K; k0 += 32u) {
#if defined(__clang__)
#pragma clang loop unroll(full)
#endif
        for (qs_u32 wr = 0u; wr < 4u; ++wr) {
            const qs_u32 lr = r + wr * 8u;
            const qs_u32 gb = b0 + lr;
            lds_x[lr * 33u + c] = (gb < p.B && (k0 + c) < p.K) ? x_in[(qs_u64)gb * xs + (qs_u64)(k0 + c)] : 0.0f;
            const qs_u32 wrow = n0 + lr;
            lds_w[lr * 33u + c] = (wrow < p.M && (k0 + c) < p.K)
                ? qs_bits_to_f32(((qs_u32)w_bf16[(qs_u64)wrow * ks + (qs_u64)(k0 + c)]) << 16u)
                : 0.0f;
        }
        QS_BARRIER_TG();

        const qs_u32 wb = c * 33u;
        const qs_u32 xb0 = (r + 0u) * 33u;
        const qs_u32 xb1 = (r + 8u) * 33u;
        const qs_u32 xb2 = (r + 16u) * 33u;
        const qs_u32 xb3 = (r + 24u) * 33u;
#if defined(__clang__)
#pragma clang loop unroll(full)
#endif
        for (qs_u32 kk = 0u; kk < 32u; ++kk) {
            const float wv = lds_w[wb + kk];
            acc0 = qs_fma(lds_x[xb0 + kk], wv, acc0);
            acc1 = qs_fma(lds_x[xb1 + kk], wv, acc1);
            acc2 = qs_fma(lds_x[xb2 + kk], wv, acc2);
            acc3 = qs_fma(lds_x[xb3 + kk], wv, acc3);
        }
        QS_BARRIER_TG();
    }

    if (gn < p.M) {
        if (b0 + r + 0u < p.B) y_out[(qs_u64)(b0 + r + 0u) * (qs_u64)p.y_stride_elems + (qs_u64)gn] = acc0;
        if (b0 + r + 8u < p.B) y_out[(qs_u64)(b0 + r + 8u) * (qs_u64)p.y_stride_elems + (qs_u64)gn] = acc1;
        if (b0 + r + 16u < p.B) y_out[(qs_u64)(b0 + r + 16u) * (qs_u64)p.y_stride_elems + (qs_u64)gn] = acc2;
        if (b0 + r + 24u < p.B) y_out[(qs_u64)(b0 + r + 24u) * (qs_u64)p.y_stride_elems + (qs_u64)gn] = acc3;
    }
}
