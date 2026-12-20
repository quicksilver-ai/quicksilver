// SPDX-License-Identifier: Apache-2.0
// Quicksilver Hand-Written Metal 3.2 / Metal 4.0 NAX Microscaling FP (MXFP8 / MXFP4 / NVFP4),
// Row-Invariant Affine-8 QMV, and Widening NT GEMM Kernels.
//
// 100% original hand-written MSL using only public Apple `<metal_stdlib>`, `<metal_simdgroup>`,
// `<metal_tensor>`, and `<MetalPerformancePrimitives/MetalPerformancePrimitives.h>`.
// Zero vendored MLX `steel/` code. 100% deterministic: fixed K reduction order, zero float atomics.
// Metal 4.0 NAX MPP kernels are guarded by `__METAL_VERSION__ >= 400` so Metal 3.2 devices
// compile cleanly and run the non-NAX paths.

#include <metal_stdlib>
#include <metal_simdgroup>
#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 400)
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#endif

using namespace metal;
#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 400)
using namespace mpp::tensor_ops;
#endif

typedef bfloat bfloat16_t;

// ============================================================================
// Parameter Structs (exact ABI match with `src/mlx_mxfp.zig`)
// ============================================================================

struct QsMxfpDequantParams {
    uint rows;
    uint K;
    uint out_dtype;        // 0 = f32, 1 = bf16, 2 = f16
    uint has_global_scale; // 0 or 1 (nvfp4)
    uint _pad0;
    uint _pad1;
};

struct QsMxfpQuantParams {
    uint rows;
    uint K;
    uint in_dtype; // 0 = f32, 1 = bf16, 2 = f16
    uint _pad0;
};

struct QsMxfpQmvParams {
    uint B;
    uint M;
    uint N;
    uint K;
    uint io_dtype;         // 0 = f32, 1 = bf16, 2 = f16
    uint group_size;       // 32 (mxfp8/mxfp4), 16 (nvfp4), or affine gs
    uint has_global_scale; // 0 or 1 (nvfp4)
    uint _pad0;
    uint x_batch_stride;   // 0 = contiguous (M * K)
    uint x_row_stride;     // 0 = contiguous (K)
    uint _pad1;
    uint _pad2;
};

struct QsMxfpQmmNaxParams {
    uint B;
    uint M;
    uint N;
    uint K;
    uint swizzle_log;
    uint has_global_scale; // 0 or 1 (nvfp4)
    uint x_batch_stride;   // 0 = contiguous (M * K)
    uint x_row_stride;     // 0 = contiguous (K)
};

struct QsMxfpGatherQmmParams {
    uint M_batch;          // number of output batch entries
    uint R;                // rows per batch entry (x.shape[-2], typically 1)
    uint N;
    uint K;
    uint E;                // expert count (w.shape[0])
    uint lhs_batches;      // number of batch entries in x
    uint has_lhs_idx;      // 0 = direct/mod, 1 = lhs_idx buffer, 2 = broadcast div
    uint has_rhs_idx;      // 0 = mod E, 1 = rhs_idx buffer
    uint lhs_is_u32;       // 0 = int32, 1 = uint32
    uint rhs_is_u32;       // 0 = int32, 1 = uint32
    uint io_dtype;         // 0 = f32, 1 = bf16, 2 = f16
    uint has_global_scale; // 0 or 1 (nvfp4)
};

struct QsGemmNtWidenParams {
    uint M;
    uint N;
    uint K;
    uint kblk;        // 0 = single running sum, >0 = blocked K-reduction block size
    uint a_dtype;     // 0 = f32, 1 = bf16, 2 = f16
    uint b_dtype;     // 0 = f32, 1 = bf16, 2 = f16
    uint swizzle_log;
    uint _pad0;
};

// ============================================================================
// Exact Bit-Level Codec Helpers: FP8 E4M3FN, FP4 E2M1, UE8M0
// ============================================================================

// E4M3FN decode: bit-exact with MLX fp8_e4m3 (0x7F/0xFF -> NaN, subnormals exact, max 448.0).
inline float qs_e4m3_to_float_x2m8(uint b) {
    const uint v = b & 0x7Fu;
    return float(as_type<half>(ushort((v << 7) | (((v + 1u) >> 7) << 14) | ((b & 0x80u) << 8))));
}

inline float qs_e4m3_to_float(uint b) {
    return qs_e4m3_to_float_x2m8(b) * 256.0f;
}

// Pairwise E4M3FN decode from bits [7:0] and [23:16] of `w`, each scaled by 2^-8.
inline half2 qs_e4m3x2_to_half2_x2m8(uint w) {
    const uint v = w & 0x007F007Fu;
    return as_type<half2>((v << 7) | (((v + 0x00010001u) & 0x00800080u) << 7) | ((w & 0x00800080u) << 8));
}

// Decode 4 packed E4M3FN bytes in little-endian uint32 `w` into float4.
inline float4 qs_e4m3x4_to_float4(uint w) {
    const half2 p02 = qs_e4m3x2_to_half2_x2m8(w);
    const half2 p13 = qs_e4m3x2_to_half2_x2m8(w >> 8);
    return float4(float(p02.x), float(p13.x), float(p02.y), float(p13.y)) * 256.0f;
}

// E4M3FN encode: exact RNE, finite saturation at 448.0 (no infinities), subnormals exact, sign of 0 kept.
inline uchar qs_float_to_e4m3(float x) {
    const uint bits = as_type<uint>(x);
    const uint sign = (bits >> 24) & 0x80u;
    const uint mag = bits & 0x7FFFFFFFu;
    if (mag > 0x7F800000u) return uchar(sign | 0x7Fu); // NaN
    if (mag >= 0x43E00000u) return uchar(sign | 0x7Eu); // saturate >= 448.0 (incl. Inf) to 448.0
    if (mag < 0x3C800000u) {
        return uchar(sign | uint(metal::rint(metal::abs(x) * 512.0f)));
    }
    const uint rounded = (mag + 0x7FFFFu + ((mag >> 20) & 1u)) >> 20;
    return uchar(sign | (rounded - 960u));
}

// E2M1 decode: {0, 0.5, 1, 1.5, 2, 3, 4, 6} with sign bit (-0 kept for code 8).
inline float qs_e2m1_to_float(uint c) {
    const float v = float(as_type<half>(ushort((c & 0x7u) << 9))) * 16384.0f;
    return (c & 0x8u) ? -v : v;
}

// Pairwise E2M1 decode of nibbles `j` and `j+4` of `w`, scaled by 2^-14.
inline float2 qs_e2m1x2_x2m14(uint w, int j) {
    const uint v = w >> (4 * j);
    return float2(as_type<half2>(((v & 0x00070007u) << 9) | ((v & 0x00080008u) << 12)));
}

// E2M1 encode: exact RNE to {0, 0.5, 1, 1.5, 2, 3, 4, 6} with sign bit (ties to even code index).
// Matches MLX fp4.h: NaN saturates to max magnitude (0x7) while the block scale encodes NaN (0xFF / 0x7F).
inline uint qs_float_to_e2m1(float x) {
    if (metal::isnan(x)) return 0x7u;
    const uint sign = (as_type<uint>(x) >> 28) & 0x8u;
    const float a = metal::abs(x);
    uint code;
    if (a <= 0.25f) {
        code = 0u;
    } else if (a < 0.75f) {
        code = 1u;
    } else if (a <= 1.25f) {
        code = 2u;
    } else if (a < 1.75f) {
        code = 3u;
    } else if (a <= 2.5f) {
        code = 4u;
    } else if (a < 3.5f) {
        code = 5u;
    } else if (a <= 5.0f) {
        code = 6u;
    } else {
        code = 7u;
    }
    return sign | code;
}

// UE8M0 scale decode: exact MLX convention (0 -> 2^-127 [0x00400000], 255 -> NaN [0x7FC00000], else e << 23).
inline float qs_e8m0_to_float(uint e) {
    return as_type<float>(e == 0u ? 0x00400000u : (e == 0xFFu ? 0x7FC00000u : (e << 23)));
}

// Exact bit-level ceil(log2(raw)) biased by +127 into UE8M0 [0..254], or 0xFF for NaN/Inf.
inline uchar qs_ceil_log2_e8m0(float raw) {
    if (metal::isnan(raw) || metal::isinf(raw)) return 0xFFu;
    const uint bits = as_type<uint>(raw) & 0x7FFFFFFFu;
    if (bits == 0u) return 0u;
    if (bits >= 0x7F000000u) return 254u; // >= 2^127 (finite)
    if (bits < 0x00800000u) {
        return (bits <= 0x00400000u) ? 0u : 1u;
    }
    const uint e = bits >> 23;
    const uint m = bits & 0x7FFFFFu;
    if (m == 0u) return uchar(e);
    return uchar(min(e + 1u, 254u));
}

// Exact division `v / 2^(exp_u8 - 127)` without subnormal flushing across exp_u8 in [0..254].
inline float qs_div_by_e8m0(float v, uint exp_u8) {
    if (exp_u8 == 0xFFu) return NAN;
    if (exp_u8 == 0u) {
        return v * as_type<float>(254u << 23); // * 2^+127
    }
    if (exp_u8 == 254u) {
        return (v * as_type<float>(1u << 23)) * 0.5f; // * 2^-126 * 0.5 = * 2^-127
    }
    return v * as_type<float>((254u - exp_u8) << 23);
}

// Generic typed float load/store helpers (`dtype`: 0 = f32, 1 = bf16, 2 = f16).
inline float qs_load_f(const device uchar* raw, size_t idx, uint dt) {
    if (dt == 1u) {
        return float((reinterpret_cast<const device bfloat16_t*>(raw))[idx]);
    } else if (dt == 2u) {
        return float((reinterpret_cast<const device half*>(raw))[idx]);
    }
    return (reinterpret_cast<const device float*>(raw))[idx];
}

inline void qs_store_f(device uchar* raw, size_t idx, float v, uint dt) {
    if (dt == 1u) {
        (reinterpret_cast<device bfloat16_t*>(raw))[idx] = bfloat16_t(v);
    } else if (dt == 2u) {
        (reinterpret_cast<device half*>(raw))[idx] = half(v);
    } else {
        (reinterpret_cast<device float*>(raw))[idx] = v;
    }
}

inline uint qs_load_u32(const device uchar* p, bool aligned4) {
    if (aligned4) {
        return *(const device uint*)p;
    }
    return uint(p[0]) | (uint(p[1]) << 8) | (uint(p[2]) << 16) | (uint(p[3]) << 24);
}

inline uint qs_read_gather_idx(const device uint* idx, uint pos, uint bound, uint is_u32) {
    if (is_u32 != 0u) {
        return min(idx[pos], bound - 1u);
    }
    int v = (reinterpret_cast<const device int*>(idx))[pos];
    if (v < 0) v += int(bound);
    return uint(clamp(v, 0, int(bound) - 1));
}

// ============================================================================
// 1. Dequantize Kernels: MXFP8, MXFP4, NVFP4 (supports BOTH uint32 & uint8 w)
// ============================================================================

// Grid: (K / 4, rows, 1). Each thread dequantizes 4 consecutive MXFP8 elements.
kernel void qs_dequant_mxfp8(
    const device uchar* w_raw  [[buffer(0)]],
    const device uchar* scales [[buffer(1)]],
    const device float* gscale [[buffer(2)]],
    device uchar* out_raw      [[buffer(3)]],
    constant QsMxfpDequantParams& p [[buffer(4)]],
    uint2 gid                  [[thread_position_in_grid]]) {
    (void)gscale;
    const uint k0 = gid.x * 4u;
    const uint r = gid.y;
    if (r >= p.rows || k0 >= p.K) return;

    const uint ng = p.K >> 5;
    const uint g = k0 >> 5;
    const float sc = qs_e8m0_to_float(uint(scales[size_t(r) * size_t(ng) + size_t(g)]));
    const size_t base = size_t(r) * size_t(p.K) + size_t(k0);
    const bool al4 = ((reinterpret_cast<ulong>(w_raw) & 3ul) == 0ul);
    const uint w32 = qs_load_u32(w_raw + base, al4);
    const float4 v = qs_e4m3x4_to_float4(w32) * sc;

    qs_store_f(out_raw, base + 0u, v.x, p.out_dtype);
    qs_store_f(out_raw, base + 1u, v.y, p.out_dtype);
    qs_store_f(out_raw, base + 2u, v.z, p.out_dtype);
    qs_store_f(out_raw, base + 3u, v.w, p.out_dtype);
}

// Grid: (K / 8, rows, 1). Each thread dequantizes 8 consecutive MXFP4 nibbles.
kernel void qs_dequant_mxfp4(
    const device uchar* w_raw  [[buffer(0)]],
    const device uchar* scales [[buffer(1)]],
    const device float* gscale [[buffer(2)]],
    device uchar* out_raw      [[buffer(3)]],
    constant QsMxfpDequantParams& p [[buffer(4)]],
    uint2 gid                  [[thread_position_in_grid]]) {
    (void)gscale;
    const uint k0 = gid.x * 8u;
    const uint r = gid.y;
    if (r >= p.rows || k0 >= p.K) return;

    const uint ng = p.K >> 5;
    const uint g = k0 >> 5;
    const float sc = qs_e8m0_to_float(uint(scales[size_t(r) * size_t(ng) + size_t(g)]));
    const size_t w_byte = size_t(r) * size_t(p.K >> 1) + size_t(k0 >> 1);
    const bool al4 = ((reinterpret_cast<ulong>(w_raw) & 3ul) == 0ul);
    const uint w32 = qs_load_u32(w_raw + w_byte, al4);

    const size_t out_base = size_t(r) * size_t(p.K) + size_t(k0);
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < 8u; ++i) {
        const float v = qs_e2m1_to_float((w32 >> (4u * i)) & 0xFu) * sc;
        qs_store_f(out_raw, out_base + i, v, p.out_dtype);
    }
}

// Grid: (K / 8, rows, 1). Each thread dequantizes 8 consecutive NVFP4 nibbles (group_size=16, E4M3 scale).
kernel void qs_dequant_nvfp4(
    const device uchar* w_raw  [[buffer(0)]],
    const device uchar* scales [[buffer(1)]],
    const device float* gscale [[buffer(2)]],
    device uchar* out_raw      [[buffer(3)]],
    constant QsMxfpDequantParams& p [[buffer(4)]],
    uint2 gid                  [[thread_position_in_grid]]) {
    const uint k0 = gid.x * 8u;
    const uint r = gid.y;
    if (r >= p.rows || k0 >= p.K) return;

    const uint ng = p.K >> 4;
    const uint g = k0 >> 4;
    float sc = qs_e4m3_to_float(uint(scales[size_t(r) * size_t(ng) + size_t(g)]));
    if (p.has_global_scale != 0u) {
        sc *= gscale[0] / (448.0f * 6.0f);
    }
    const size_t w_byte = size_t(r) * size_t(p.K >> 1) + size_t(k0 >> 1);
    const bool al4 = ((reinterpret_cast<ulong>(w_raw) & 3ul) == 0ul);
    const uint w32 = qs_load_u32(w_raw + w_byte, al4);

    const size_t out_base = size_t(r) * size_t(p.K) + size_t(k0);
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < 8u; ++i) {
        const float v = qs_e2m1_to_float((w32 >> (4u * i)) & 0xFu) * sc;
        qs_store_f(out_raw, out_base + i, v, p.out_dtype);
    }
}

// ============================================================================
// 2. Quantize Kernels: MXFP8, MXFP4, NVFP4
// ============================================================================

// Grid: (K / 32, rows, 1). Each thread quantizes one 32-element MXFP8 group.
kernel void qs_quant_mxfp8(
    const device uchar* x_raw [[buffer(0)]],
    device uint* w_q          [[buffer(1)]],
    device uchar* scales      [[buffer(2)]],
    constant QsMxfpQuantParams& p [[buffer(3)]],
    uint2 gid                 [[thread_position_in_grid]]) {
    const uint ng = p.K >> 5;
    const uint g = gid.x;
    const uint r = gid.y;
    if (r >= p.rows || g >= ng) return;

    const size_t x_base = size_t(r) * size_t(p.K) + size_t(g) * 32ul;
    float vals[32];
    float amax = 0.0f;
    bool has_nan = false;
    for (uint i = 0u; i < 32u; ++i) {
        const float v = qs_load_f(x_raw, x_base + i, p.in_dtype);
        vals[i] = v;
        if (metal::isnan(v)) has_nan = true;
        amax = metal::fmax(amax, metal::abs(v));
    }

    const uchar exp_u8 = has_nan ? 0xFFu : qs_ceil_log2_e8m0(amax / 448.0f);
    scales[size_t(r) * size_t(ng) + size_t(g)] = exp_u8;

    const uint words_per_row = p.K >> 2;
    const size_t q_base = size_t(r) * size_t(words_per_row) + size_t(g) * 8ul;
    for (uint wi = 0u; wi < 8u; ++wi) {
        const uint k = wi * 4u;
        const uchar b0 = qs_float_to_e4m3(qs_div_by_e8m0(vals[k + 0u], uint(exp_u8)));
        const uchar b1 = qs_float_to_e4m3(qs_div_by_e8m0(vals[k + 1u], uint(exp_u8)));
        const uchar b2 = qs_float_to_e4m3(qs_div_by_e8m0(vals[k + 2u], uint(exp_u8)));
        const uchar b3 = qs_float_to_e4m3(qs_div_by_e8m0(vals[k + 3u], uint(exp_u8)));
        w_q[q_base + wi] = uint(b0) | (uint(b1) << 8) | (uint(b2) << 16) | (uint(b3) << 24);
    }
}

// Grid: (K / 32, rows, 1). Each thread quantizes one 32-element MXFP4 group.
kernel void qs_quant_mxfp4(
    const device uchar* x_raw [[buffer(0)]],
    device uint* w_q          [[buffer(1)]],
    device uchar* scales      [[buffer(2)]],
    constant QsMxfpQuantParams& p [[buffer(3)]],
    uint2 gid                 [[thread_position_in_grid]]) {
    const uint ng = p.K >> 5;
    const uint g = gid.x;
    const uint r = gid.y;
    if (r >= p.rows || g >= ng) return;

    const size_t x_base = size_t(r) * size_t(p.K) + size_t(g) * 32ul;
    float vals[32];
    float amax = 0.0f;
    bool has_nan = false;
    for (uint i = 0u; i < 32u; ++i) {
        const float v = qs_load_f(x_raw, x_base + i, p.in_dtype);
        vals[i] = v;
        if (metal::isnan(v)) has_nan = true;
        amax = metal::fmax(amax, metal::abs(v));
    }

    const uchar exp_u8 = has_nan ? 0xFFu : qs_ceil_log2_e8m0(amax / 6.0f);
    scales[size_t(r) * size_t(ng) + size_t(g)] = exp_u8;

    const uint words_per_row = p.K >> 3;
    const size_t q_base = size_t(r) * size_t(words_per_row) + size_t(g) * 4ul;
    for (uint wi = 0u; wi < 4u; ++wi) {
        uint packed = 0u;
        const uint k = wi * 8u;
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 8u; ++j) {
            const uint nib = qs_float_to_e2m1(qs_div_by_e8m0(vals[k + j], uint(exp_u8)));
            packed |= (nib & 0xFu) << (j * 4u);
        }
        w_q[q_base + wi] = packed;
    }
}

// Grid: (K / 16, rows, 1). Each thread quantizes one 16-element NVFP4 group (E4M3 scale).
kernel void qs_quant_nvfp4(
    const device uchar* x_raw [[buffer(0)]],
    device uint* w_q          [[buffer(1)]],
    device uchar* scales      [[buffer(2)]],
    constant QsMxfpQuantParams& p [[buffer(3)]],
    uint2 gid                 [[thread_position_in_grid]]) {
    const uint ng = p.K >> 4;
    const uint g = gid.x;
    const uint r = gid.y;
    if (r >= p.rows || g >= ng) return;

    const size_t x_base = size_t(r) * size_t(p.K) + size_t(g) * 16ul;
    float vals[16];
    float amax = 0.0f;
    bool has_nan = false;
    for (uint i = 0u; i < 16u; ++i) {
        const float v = qs_load_f(x_raw, x_base + i, p.in_dtype);
        vals[i] = v;
        if (metal::isnan(v)) has_nan = true;
        amax = metal::fmax(amax, metal::abs(v));
    }

    const uchar sc_e4 = has_nan ? 0x7Fu : qs_float_to_e4m3(amax / 6.0f);
    scales[size_t(r) * size_t(ng) + size_t(g)] = sc_e4;
    const float sc_f = qs_e4m3_to_float(uint(sc_e4));
    const float inv_sc = (has_nan || metal::isnan(sc_f)) ? NAN : ((sc_f > 0.0f) ? (1.0f / sc_f) : 0.0f);

    const uint words_per_row = p.K >> 3;
    const size_t q_base = size_t(r) * size_t(words_per_row) + size_t(g) * 2ul;
    for (uint wi = 0u; wi < 2u; ++wi) {
        uint packed = 0u;
        const uint k = wi * 8u;
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 8u; ++j) {
            const uint nib = qs_float_to_e2m1(vals[k + j] * inv_sc);
            packed |= (nib & 0xFu) << (j * 4u);
        }
        w_q[q_base + wi] = packed;
    }
}

// ============================================================================
// 3. Row-Invariant SIMD-Parallel GEMV: MXFP8, MXFP4, NVFP4, Affine-8
//    Grid: (M, ceilDiv(N, 8), B), TG: (64, 1, 1) [2 simdgroups x 4 rows/sg].
//    Every row `m` executes the exact same instruction stream & reduction tree
//    regardless of `M` or `B` -> mathematically guaranteed 0-ULP row invariance!
// ============================================================================

kernel void qs_mxfp8_qmv(
    const device uchar* x_raw  [[buffer(0)]],
    const device uchar* w_raw  [[buffer(1)]],
    const device uchar* scales [[buffer(2)]],
    const device float* gscale [[buffer(3)]],
    device uchar* y_raw        [[buffer(4)]],
    constant QsMxfpQmvParams& p [[buffer(5)]],
    uint3 tgid                 [[threadgroup_position_in_grid]],
    uint sgi                   [[simdgroup_index_in_threadgroup]],
    uint lane                  [[thread_index_in_simdgroup]]) {
    (void)gscale;
    const uint m = tgid.x;
    const uint n = tgid.y * 8u + sgi * 4u + (lane >> 3);
    const uint kl = lane & 7u;
    const uint b = tgid.z;
    if (b >= p.B || m >= p.M || n >= p.N) return;

    const uint ng = p.K >> 5;
    const size_t x_bs = (p.x_batch_stride != 0u) ? size_t(p.x_batch_stride) : (size_t(p.M) * size_t(p.K));
    const size_t x_rs = (p.x_row_stride != 0u) ? size_t(p.x_row_stride) : size_t(p.K);
    const size_t x_row_off = size_t(b) * x_bs + size_t(m) * x_rs;
    const size_t bn = size_t(b) * size_t(p.N) + size_t(n);
    const device uchar* w_row = w_raw + bn * size_t(p.K);
    const device uchar* s_row = scales + bn * size_t(ng);
    const bool al4 = ((reinterpret_cast<ulong>(w_row) & 3ul) == 0ul);
    const bool al8 = ((reinterpret_cast<ulong>(w_row) & 7ul) == 0ul);
    const bool al16 = ((reinterpret_cast<ulong>(w_row) & 15ul) == 0ul);

    float acc = 0.0f;
    if (p.io_dtype == 1u) {
        const device bfloat16_t* x_bf = reinterpret_cast<const device bfloat16_t*>(x_raw) + x_row_off;
        const bool x_al8 = ((reinterpret_cast<ulong>(x_bf) & 7ul) == 0ul);
        if (al8 && x_al8) {
            for (uint g = kl; g < ng; g += 8u) {
                const float sc = qs_e8m0_to_float(uint(s_row[g]));
                const device uchar* wg = w_row + size_t(g) * 32ul;
                const device bfloat16_t* xg = x_bf + size_t(g) * 32ul;
                uint w_arr[8];
                if (al16) {
                    const uint4 wv0 = *reinterpret_cast<const device uint4*>(wg);
                    const uint4 wv1 = *reinterpret_cast<const device uint4*>(wg + 16u);
                    w_arr[0] = wv0.x; w_arr[1] = wv0.y; w_arr[2] = wv0.z; w_arr[3] = wv0.w;
                    w_arr[4] = wv1.x; w_arr[5] = wv1.y; w_arr[6] = wv1.z; w_arr[7] = wv1.w;
                } else {
                    const uint2 wv0 = *reinterpret_cast<const device uint2*>(wg);
                    const uint2 wv1 = *reinterpret_cast<const device uint2*>(wg + 8u);
                    const uint2 wv2 = *reinterpret_cast<const device uint2*>(wg + 16u);
                    const uint2 wv3 = *reinterpret_cast<const device uint2*>(wg + 24u);
                    w_arr[0] = wv0.x; w_arr[1] = wv0.y; w_arr[2] = wv1.x; w_arr[3] = wv1.y;
                    w_arr[4] = wv2.x; w_arr[5] = wv2.y; w_arr[6] = wv3.x; w_arr[7] = wv3.y;
                }
                float g_acc = 0.0f;
                #pragma clang loop unroll(full)
                for (uint wi = 0u; wi < 8u; ++wi) {
                    const float4 wv = qs_e4m3x4_to_float4(w_arr[wi]);
                    const vec<bfloat16_t, 4> xv = *reinterpret_cast<const device vec<bfloat16_t, 4>*>(xg + wi * 4u);
                    g_acc += float(xv[0]) * wv.x +
                             float(xv[1]) * wv.y +
                             float(xv[2]) * wv.z +
                             float(xv[3]) * wv.w;
                }
                acc += g_acc * sc;
            }
        } else {
            for (uint g = kl; g < ng; g += 8u) {
                const float sc = qs_e8m0_to_float(uint(s_row[g]));
                const device uchar* wg = w_row + size_t(g) * 32ul;
                const device bfloat16_t* xg = x_bf + size_t(g) * 32ul;
                float g_acc = 0.0f;
                #pragma clang loop unroll(full)
                for (uint wi = 0u; wi < 8u; ++wi) {
                    const uint w32 = qs_load_u32(wg + wi * 4u, al4);
                    const float4 wv = qs_e4m3x4_to_float4(w32);
                    const uint k = wi * 4u;
                    g_acc += float(xg[k + 0u]) * wv.x +
                             float(xg[k + 1u]) * wv.y +
                             float(xg[k + 2u]) * wv.z +
                             float(xg[k + 3u]) * wv.w;
                }
                acc += g_acc * sc;
            }
        }
    } else {
        for (uint g = kl; g < ng; g += 8u) {
            const float sc = qs_e8m0_to_float(uint(s_row[g]));
            const device uchar* wg = w_row + size_t(g) * 32ul;
            const size_t xg_off = x_row_off + size_t(g) * 32ul;
            float g_acc = 0.0f;
            #pragma clang loop unroll(full)
            for (uint wi = 0u; wi < 8u; ++wi) {
                const uint w32 = qs_load_u32(wg + wi * 4u, al4);
                const float4 wv = qs_e4m3x4_to_float4(w32);
                const size_t k = xg_off + wi * 4u;
                g_acc += qs_load_f(x_raw, k + 0u, p.io_dtype) * wv.x +
                         qs_load_f(x_raw, k + 1u, p.io_dtype) * wv.y +
                         qs_load_f(x_raw, k + 2u, p.io_dtype) * wv.z +
                         qs_load_f(x_raw, k + 3u, p.io_dtype) * wv.w;
            }
            acc += g_acc * sc;
        }
    }

    acc += simd_shuffle_down(acc, 4);
    acc += simd_shuffle_down(acc, 2);
    acc += simd_shuffle_down(acc, 1);

    if (kl == 0u) {
        const size_t y_idx = (size_t(b) * size_t(p.M) + size_t(m)) * size_t(p.N) + size_t(n);
        qs_store_f(y_raw, y_idx, acc, p.io_dtype);
    }
}

// Register-blocked multi-row MXFP8 QMV (`M == RM`, RM = 2..10).
// Reads `w_row` and `s_row` ONCE per 8 output columns across all RM rows while preserving the exact
// per-lane K traversal and simd_shuffle_down(4/2/1) reduction order of `qs_mxfp8_qmv` (0-ULP bit-identical to M=1).
template <uint RM>
inline void qs_mxfp8_qmv_multi_impl(
    const device uchar* x_raw,
    const device uchar* w_raw,
    const device uchar* scales,
    device uchar* y_raw,
    constant QsMxfpQmvParams& p,
    uint3 tgid,
    uint sgi,
    uint lane) {
    const uint m_base = tgid.x * RM;
    const uint n = tgid.y * 8u + sgi * 4u + (lane >> 3);
    const uint kl = lane & 7u;
    const uint b = tgid.z;
    if (b >= p.B || m_base >= p.M || n >= p.N) return;

    const uint ng = p.K >> 5;
    const size_t x_bs = (p.x_batch_stride != 0u) ? size_t(p.x_batch_stride) : (size_t(p.M) * size_t(p.K));
    const size_t x_rs = (p.x_row_stride != 0u) ? size_t(p.x_row_stride) : size_t(p.K);
    const size_t x_b_off = size_t(b) * x_bs + size_t(m_base) * x_rs;
    const size_t bn = size_t(b) * size_t(p.N) + size_t(n);
    const device uchar* w_row = w_raw + bn * size_t(p.K);
    const device uchar* s_row = scales + bn * size_t(ng);
    const bool al4 = ((reinterpret_cast<ulong>(w_row) & 3ul) == 0ul);
    const bool al8 = ((reinterpret_cast<ulong>(w_row) & 7ul) == 0ul);
    const bool al16 = ((reinterpret_cast<ulong>(w_row) & 15ul) == 0ul);

    float acc[RM];
    #pragma clang loop unroll(full)
    for (uint rm = 0u; rm < RM; ++rm) acc[rm] = 0.0f;

    if (p.io_dtype == 1u) {
        const device bfloat16_t* x_bf0 = reinterpret_cast<const device bfloat16_t*>(x_raw) + x_b_off;
        const bool x_al8 = ((reinterpret_cast<ulong>(x_bf0) & 7ul) == 0ul) && ((x_rs & 3ul) == 0ul);
        if (al8 && x_al8) {
            for (uint g = kl; g < ng; g += 8u) {
                const float sc = qs_e8m0_to_float(uint(s_row[g]));
                const device uchar* wg = w_row + size_t(g) * 32ul;
                uint w_arr[8];
                if (al16) {
                    const uint4 wv0 = *reinterpret_cast<const device uint4*>(wg);
                    const uint4 wv1 = *reinterpret_cast<const device uint4*>(wg + 16u);
                    w_arr[0] = wv0.x; w_arr[1] = wv0.y; w_arr[2] = wv0.z; w_arr[3] = wv0.w;
                    w_arr[4] = wv1.x; w_arr[5] = wv1.y; w_arr[6] = wv1.z; w_arr[7] = wv1.w;
                } else {
                    const uint2 wv0 = *reinterpret_cast<const device uint2*>(wg);
                    const uint2 wv1 = *reinterpret_cast<const device uint2*>(wg + 8u);
                    const uint2 wv2 = *reinterpret_cast<const device uint2*>(wg + 16u);
                    const uint2 wv3 = *reinterpret_cast<const device uint2*>(wg + 24u);
                    w_arr[0] = wv0.x; w_arr[1] = wv0.y; w_arr[2] = wv1.x; w_arr[3] = wv1.y;
                    w_arr[4] = wv2.x; w_arr[5] = wv2.y; w_arr[6] = wv3.x; w_arr[7] = wv3.y;
                }
                float g_acc[RM];
                #pragma clang loop unroll(full)
                for (uint rm = 0u; rm < RM; ++rm) g_acc[rm] = 0.0f;
                const size_t g_off = size_t(g) * 32ul;
                #pragma clang loop unroll(full)
                for (uint wi = 0u; wi < 8u; ++wi) {
                    const float4 wv = qs_e4m3x4_to_float4(w_arr[wi]);
                    const size_t k_off = g_off + size_t(wi) * 4u;
                    #pragma clang loop unroll(full)
                    for (uint rm = 0u; rm < RM; ++rm) {
                        const vec<bfloat16_t, 4> xv = *reinterpret_cast<const device vec<bfloat16_t, 4>*>(x_bf0 + size_t(rm) * x_rs + k_off);
                        g_acc[rm] += float(xv[0]) * wv.x +
                                     float(xv[1]) * wv.y +
                                     float(xv[2]) * wv.z +
                                     float(xv[3]) * wv.w;
                    }
                }
                #pragma clang loop unroll(full)
                for (uint rm = 0u; rm < RM; ++rm) acc[rm] += g_acc[rm] * sc;
            }
        } else {
            for (uint g = kl; g < ng; g += 8u) {
                const float sc = qs_e8m0_to_float(uint(s_row[g]));
                const device uchar* wg = w_row + size_t(g) * 32ul;
                float g_acc[RM];
                #pragma clang loop unroll(full)
                for (uint rm = 0u; rm < RM; ++rm) g_acc[rm] = 0.0f;
                const size_t g_off = size_t(g) * 32ul;
                #pragma clang loop unroll(full)
                for (uint wi = 0u; wi < 8u; ++wi) {
                    const uint w32 = qs_load_u32(wg + wi * 4u, al4);
                    const float4 wv = qs_e4m3x4_to_float4(w32);
                    const size_t k_off = g_off + size_t(wi) * 4u;
                    #pragma clang loop unroll(full)
                    for (uint rm = 0u; rm < RM; ++rm) {
                        const device bfloat16_t* xk = x_bf0 + size_t(rm) * x_rs + k_off;
                        g_acc[rm] += float(xk[0]) * wv.x +
                                     float(xk[1]) * wv.y +
                                     float(xk[2]) * wv.z +
                                     float(xk[3]) * wv.w;
                    }
                }
                #pragma clang loop unroll(full)
                for (uint rm = 0u; rm < RM; ++rm) acc[rm] += g_acc[rm] * sc;
            }
        }
    } else {
        for (uint g = kl; g < ng; g += 8u) {
            const float sc = qs_e8m0_to_float(uint(s_row[g]));
            const device uchar* wg = w_row + size_t(g) * 32ul;
            float g_acc[RM];
            #pragma clang loop unroll(full)
            for (uint rm = 0u; rm < RM; ++rm) g_acc[rm] = 0.0f;
            const size_t g_off = size_t(g) * 32ul;
            #pragma clang loop unroll(full)
            for (uint wi = 0u; wi < 8u; ++wi) {
                const uint w32 = qs_load_u32(wg + wi * 4u, al4);
                const float4 wv = qs_e4m3x4_to_float4(w32);
                const size_t k_off = g_off + size_t(wi) * 4u;
                #pragma clang loop unroll(full)
                for (uint rm = 0u; rm < RM; ++rm) {
                    const size_t k = x_b_off + size_t(rm) * x_rs + k_off;
                    g_acc[rm] += qs_load_f(x_raw, k + 0u, p.io_dtype) * wv.x +
                                 qs_load_f(x_raw, k + 1u, p.io_dtype) * wv.y +
                                 qs_load_f(x_raw, k + 2u, p.io_dtype) * wv.z +
                                 qs_load_f(x_raw, k + 3u, p.io_dtype) * wv.w;
                }
            }
            #pragma clang loop unroll(full)
            for (uint rm = 0u; rm < RM; ++rm) acc[rm] += g_acc[rm] * sc;
        }
    }

    #pragma clang loop unroll(full)
    for (uint rm = 0u; rm < RM; ++rm) {
        acc[rm] += simd_shuffle_down(acc[rm], 4);
        acc[rm] += simd_shuffle_down(acc[rm], 2);
        acc[rm] += simd_shuffle_down(acc[rm], 1);
        if (kl == 0u) {
            const size_t y_idx = (size_t(b) * size_t(p.M) + size_t(m_base + rm)) * size_t(p.N) + size_t(n);
            qs_store_f(y_raw, y_idx, acc[rm], p.io_dtype);
        }
    }
}

#define DEFINE_QS_MXFP8_QMV_MULTI(RM_VAL)                                         \
kernel void qs_mxfp8_qmv_multi_##RM_VAL(                                          \
    const device uchar* x_raw  [[buffer(0)]],                                     \
    const device uchar* w_raw  [[buffer(1)]],                                     \
    const device uchar* scales [[buffer(2)]],                                     \
    const device float* gscale [[buffer(3)]],                                     \
    device uchar* y_raw        [[buffer(4)]],                                     \
    constant QsMxfpQmvParams& p [[buffer(5)]],                                    \
    uint3 tgid                 [[threadgroup_position_in_grid]],                  \
    uint sgi                   [[simdgroup_index_in_threadgroup]],                \
    uint lane                  [[thread_index_in_simdgroup]]) {                   \
    (void)gscale;                                                                 \
    qs_mxfp8_qmv_multi_impl<RM_VAL>(x_raw, w_raw, scales, y_raw, p, tgid, sgi, lane); \
}

DEFINE_QS_MXFP8_QMV_MULTI(2)
DEFINE_QS_MXFP8_QMV_MULTI(3)
DEFINE_QS_MXFP8_QMV_MULTI(4)
DEFINE_QS_MXFP8_QMV_MULTI(5)
DEFINE_QS_MXFP8_QMV_MULTI(6)
DEFINE_QS_MXFP8_QMV_MULTI(7)
DEFINE_QS_MXFP8_QMV_MULTI(8)
DEFINE_QS_MXFP8_QMV_MULTI(9)
DEFINE_QS_MXFP8_QMV_MULTI(10)
#undef DEFINE_QS_MXFP8_QMV_MULTI

kernel void qs_mxfp4_qmv(
    const device uchar* x_raw  [[buffer(0)]],
    const device uchar* w_raw  [[buffer(1)]],
    const device uchar* scales [[buffer(2)]],
    const device float* gscale [[buffer(3)]],
    device uchar* y_raw        [[buffer(4)]],
    constant QsMxfpQmvParams& p [[buffer(5)]],
    uint3 tgid                 [[threadgroup_position_in_grid]],
    uint sgi                   [[simdgroup_index_in_threadgroup]],
    uint lane                  [[thread_index_in_simdgroup]]) {
    (void)gscale;
    const uint m = tgid.x;
    const uint n = tgid.y * 8u + sgi * 4u + (lane >> 3);
    const uint kl = lane & 7u;
    const uint b = tgid.z;
    if (b >= p.B || m >= p.M || n >= p.N) return;

    const uint ng = p.K >> 5;
    const size_t x_bs = (p.x_batch_stride != 0u) ? size_t(p.x_batch_stride) : (size_t(p.M) * size_t(p.K));
    const size_t x_rs = (p.x_row_stride != 0u) ? size_t(p.x_row_stride) : size_t(p.K);
    const size_t x_row_off = size_t(b) * x_bs + size_t(m) * x_rs;
    const size_t bn = size_t(b) * size_t(p.N) + size_t(n);
    const device uchar* w_row = w_raw + bn * size_t(p.K >> 1);
    const device uchar* s_row = scales + bn * size_t(ng);
    const bool al4 = ((reinterpret_cast<ulong>(w_row) & 3ul) == 0ul);

    float acc = 0.0f;
    if (p.io_dtype == 1u) {
        const device bfloat16_t* x_bf = reinterpret_cast<const device bfloat16_t*>(x_raw) + x_row_off;
        for (uint g = kl; g < ng; g += 8u) {
            const float sc = qs_e8m0_to_float(uint(s_row[g]));
            const device uchar* wg = w_row + size_t(g) * 16ul;
            const device bfloat16_t* xg = x_bf + size_t(g) * 32ul;
            float g_acc = 0.0f;
            #pragma clang loop unroll(full)
            for (uint wi = 0u; wi < 4u; ++wi) {
                const uint w32 = qs_load_u32(wg + wi * 4u, al4);
                const float2 p0 = qs_e2m1x2_x2m14(w32, 0) * 16384.0f;
                const float2 p1 = qs_e2m1x2_x2m14(w32, 1) * 16384.0f;
                const float2 p2 = qs_e2m1x2_x2m14(w32, 2) * 16384.0f;
                const float2 p3 = qs_e2m1x2_x2m14(w32, 3) * 16384.0f;
                const uint k = wi * 8u;
                g_acc += float(xg[k + 0u]) * p0.x + float(xg[k + 1u]) * p1.x +
                         float(xg[k + 2u]) * p2.x + float(xg[k + 3u]) * p3.x +
                         float(xg[k + 4u]) * p0.y + float(xg[k + 5u]) * p1.y +
                         float(xg[k + 6u]) * p2.y + float(xg[k + 7u]) * p3.y;
            }
            acc += g_acc * sc;
        }
    } else {
        for (uint g = kl; g < ng; g += 8u) {
            const float sc = qs_e8m0_to_float(uint(s_row[g]));
            const device uchar* wg = w_row + size_t(g) * 16ul;
            const size_t xg_off = x_row_off + size_t(g) * 32ul;
            float g_acc = 0.0f;
            #pragma clang loop unroll(full)
            for (uint wi = 0u; wi < 4u; ++wi) {
                const uint w32 = qs_load_u32(wg + wi * 4u, al4);
                const float2 p0 = qs_e2m1x2_x2m14(w32, 0) * 16384.0f;
                const float2 p1 = qs_e2m1x2_x2m14(w32, 1) * 16384.0f;
                const float2 p2 = qs_e2m1x2_x2m14(w32, 2) * 16384.0f;
                const float2 p3 = qs_e2m1x2_x2m14(w32, 3) * 16384.0f;
                const size_t k = xg_off + wi * 8u;
                g_acc += qs_load_f(x_raw, k + 0u, p.io_dtype) * p0.x +
                         qs_load_f(x_raw, k + 1u, p.io_dtype) * p1.x +
                         qs_load_f(x_raw, k + 2u, p.io_dtype) * p2.x +
                         qs_load_f(x_raw, k + 3u, p.io_dtype) * p3.x +
                         qs_load_f(x_raw, k + 4u, p.io_dtype) * p0.y +
                         qs_load_f(x_raw, k + 5u, p.io_dtype) * p1.y +
                         qs_load_f(x_raw, k + 6u, p.io_dtype) * p2.y +
                         qs_load_f(x_raw, k + 7u, p.io_dtype) * p3.y;
            }
            acc += g_acc * sc;
        }
    }

    acc += simd_shuffle_down(acc, 4);
    acc += simd_shuffle_down(acc, 2);
    acc += simd_shuffle_down(acc, 1);

    if (kl == 0u) {
        const size_t y_idx = (size_t(b) * size_t(p.M) + size_t(m)) * size_t(p.N) + size_t(n);
        qs_store_f(y_raw, y_idx, acc, p.io_dtype);
    }
}

template <uint RM>
inline void qs_mxfp4_qmv_multi_impl(
    const device uchar* x_raw,
    const device uchar* w_raw,
    const device uchar* scales,
    device uchar* y_raw,
    constant QsMxfpQmvParams& p,
    uint3 tgid,
    uint sgi,
    uint lane) {
    const uint m_base = tgid.x * RM;
    const uint n = tgid.y * 8u + sgi * 4u + (lane >> 3);
    const uint kl = lane & 7u;
    const uint b = tgid.z;
    if (b >= p.B || m_base >= p.M || n >= p.N) return;

    const uint ng = p.K >> 5;
    const size_t x_bs = (p.x_batch_stride != 0u) ? size_t(p.x_batch_stride) : (size_t(p.M) * size_t(p.K));
    const size_t x_rs = (p.x_row_stride != 0u) ? size_t(p.x_row_stride) : size_t(p.K);
    const size_t x_b_off = size_t(b) * x_bs + size_t(m_base) * x_rs;
    const size_t bn = size_t(b) * size_t(p.N) + size_t(n);
    const device uchar* w_row = w_raw + bn * size_t(p.K >> 1);
    const device uchar* s_row = scales + bn * size_t(ng);
    const bool al4 = ((reinterpret_cast<ulong>(w_row) & 3ul) == 0ul);

    float acc[RM];
    #pragma clang loop unroll(full)
    for (uint rm = 0u; rm < RM; ++rm) acc[rm] = 0.0f;

    if (p.io_dtype == 1u) {
        const device bfloat16_t* x_bf0 = reinterpret_cast<const device bfloat16_t*>(x_raw) + x_b_off;
        for (uint g = kl; g < ng; g += 8u) {
            const float sc = qs_e8m0_to_float(uint(s_row[g]));
            const device uchar* wg = w_row + size_t(g) * 16ul;
            float g_acc[RM];
            #pragma clang loop unroll(full)
            for (uint rm = 0u; rm < RM; ++rm) g_acc[rm] = 0.0f;
            const size_t g_off = size_t(g) * 32ul;
            #pragma clang loop unroll(full)
            for (uint wi = 0u; wi < 4u; ++wi) {
                const uint w32 = qs_load_u32(wg + wi * 4u, al4);
                const float2 p0 = qs_e2m1x2_x2m14(w32, 0) * 16384.0f;
                const float2 p1 = qs_e2m1x2_x2m14(w32, 1) * 16384.0f;
                const float2 p2 = qs_e2m1x2_x2m14(w32, 2) * 16384.0f;
                const float2 p3 = qs_e2m1x2_x2m14(w32, 3) * 16384.0f;
                const size_t k_off = g_off + size_t(wi) * 8u;
                #pragma clang loop unroll(full)
                for (uint rm = 0u; rm < RM; ++rm) {
                    const device bfloat16_t* xg = x_bf0 + size_t(rm) * x_rs + k_off;
                    g_acc[rm] += float(xg[0u]) * p0.x + float(xg[1u]) * p1.x +
                                 float(xg[2u]) * p2.x + float(xg[3u]) * p3.x +
                                 float(xg[4u]) * p0.y + float(xg[5u]) * p1.y +
                                 float(xg[6u]) * p2.y + float(xg[7u]) * p3.y;
                }
            }
            #pragma clang loop unroll(full)
            for (uint rm = 0u; rm < RM; ++rm) acc[rm] += g_acc[rm] * sc;
        }
    } else {
        for (uint g = kl; g < ng; g += 8u) {
            const float sc = qs_e8m0_to_float(uint(s_row[g]));
            const device uchar* wg = w_row + size_t(g) * 16ul;
            float g_acc[RM];
            #pragma clang loop unroll(full)
            for (uint rm = 0u; rm < RM; ++rm) g_acc[rm] = 0.0f;
            const size_t g_off = size_t(g) * 32ul;
            #pragma clang loop unroll(full)
            for (uint wi = 0u; wi < 4u; ++wi) {
                const uint w32 = qs_load_u32(wg + wi * 4u, al4);
                const float2 p0 = qs_e2m1x2_x2m14(w32, 0) * 16384.0f;
                const float2 p1 = qs_e2m1x2_x2m14(w32, 1) * 16384.0f;
                const float2 p2 = qs_e2m1x2_x2m14(w32, 2) * 16384.0f;
                const float2 p3 = qs_e2m1x2_x2m14(w32, 3) * 16384.0f;
                const size_t k_off = g_off + size_t(wi) * 8u;
                #pragma clang loop unroll(full)
                for (uint rm = 0u; rm < RM; ++rm) {
                    const size_t k = x_b_off + size_t(rm) * x_rs + k_off;
                    g_acc[rm] += qs_load_f(x_raw, k + 0u, p.io_dtype) * p0.x +
                                 qs_load_f(x_raw, k + 1u, p.io_dtype) * p1.x +
                                 qs_load_f(x_raw, k + 2u, p.io_dtype) * p2.x +
                                 qs_load_f(x_raw, k + 3u, p.io_dtype) * p3.x +
                                 qs_load_f(x_raw, k + 4u, p.io_dtype) * p0.y +
                                 qs_load_f(x_raw, k + 5u, p.io_dtype) * p1.y +
                                 qs_load_f(x_raw, k + 6u, p.io_dtype) * p2.y +
                                 qs_load_f(x_raw, k + 7u, p.io_dtype) * p3.y;
                }
            }
            #pragma clang loop unroll(full)
            for (uint rm = 0u; rm < RM; ++rm) acc[rm] += g_acc[rm] * sc;
        }
    }

    #pragma clang loop unroll(full)
    for (uint rm = 0u; rm < RM; ++rm) {
        acc[rm] += simd_shuffle_down(acc[rm], 4);
        acc[rm] += simd_shuffle_down(acc[rm], 2);
        acc[rm] += simd_shuffle_down(acc[rm], 1);
        if (kl == 0u) {
            const size_t y_idx = (size_t(b) * size_t(p.M) + size_t(m_base + rm)) * size_t(p.N) + size_t(n);
            qs_store_f(y_raw, y_idx, acc[rm], p.io_dtype);
        }
    }
}

#define DEFINE_QS_MXFP4_QMV_MULTI(RM_VAL)                                         \
kernel void qs_mxfp4_qmv_multi_##RM_VAL(                                          \
    const device uchar* x_raw  [[buffer(0)]],                                     \
    const device uchar* w_raw  [[buffer(1)]],                                     \
    const device uchar* scales [[buffer(2)]],                                     \
    const device float* gscale [[buffer(3)]],                                     \
    device uchar* y_raw        [[buffer(4)]],                                     \
    constant QsMxfpQmvParams& p [[buffer(5)]],                                    \
    uint3 tgid                 [[threadgroup_position_in_grid]],                  \
    uint sgi                   [[simdgroup_index_in_threadgroup]],                \
    uint lane                  [[thread_index_in_simdgroup]]) {                   \
    (void)gscale;                                                                 \
    qs_mxfp4_qmv_multi_impl<RM_VAL>(x_raw, w_raw, scales, y_raw, p, tgid, sgi, lane); \
}

DEFINE_QS_MXFP4_QMV_MULTI(2)
DEFINE_QS_MXFP4_QMV_MULTI(3)
DEFINE_QS_MXFP4_QMV_MULTI(4)
DEFINE_QS_MXFP4_QMV_MULTI(5)
DEFINE_QS_MXFP4_QMV_MULTI(6)
DEFINE_QS_MXFP4_QMV_MULTI(7)
DEFINE_QS_MXFP4_QMV_MULTI(8)
#undef DEFINE_QS_MXFP4_QMV_MULTI

kernel void qs_nvfp4_qmv(
    const device uchar* x_raw  [[buffer(0)]],
    const device uchar* w_raw  [[buffer(1)]],
    const device uchar* scales [[buffer(2)]],
    const device float* gscale [[buffer(3)]],
    device uchar* y_raw        [[buffer(4)]],
    constant QsMxfpQmvParams& p [[buffer(5)]],
    uint3 tgid                 [[threadgroup_position_in_grid]],
    uint sgi                   [[simdgroup_index_in_threadgroup]],
    uint lane                  [[thread_index_in_simdgroup]]) {
    const uint m = tgid.x;
    const uint n = tgid.y * 8u + sgi * 4u + (lane >> 3);
    const uint kl = lane & 7u;
    const uint b = tgid.z;
    if (b >= p.B || m >= p.M || n >= p.N) return;

    const uint ng = p.K >> 4;
    const float gsc = (p.has_global_scale != 0u) ? (gscale[0] / (448.0f * 6.0f)) : 1.0f;
    const size_t x_bs = (p.x_batch_stride != 0u) ? size_t(p.x_batch_stride) : (size_t(p.M) * size_t(p.K));
    const size_t x_rs = (p.x_row_stride != 0u) ? size_t(p.x_row_stride) : size_t(p.K);
    const size_t x_row_off = size_t(b) * x_bs + size_t(m) * x_rs;
    const size_t bn = size_t(b) * size_t(p.N) + size_t(n);
    const device uchar* w_row = w_raw + bn * size_t(p.K >> 1);
    const device uchar* s_row = scales + bn * size_t(ng);
    const bool al4 = ((reinterpret_cast<ulong>(w_row) & 3ul) == 0ul);

    float acc = 0.0f;
    for (uint g = kl; g < ng; g += 8u) {
        const float sc = qs_e4m3_to_float(uint(s_row[g])) * gsc;
        const device uchar* wg = w_row + size_t(g) * 8ul;
        const size_t xg_off = x_row_off + size_t(g) * 16ul;
        float g_acc = 0.0f;
        #pragma clang loop unroll(full)
        for (uint wi = 0u; wi < 2u; ++wi) {
            const uint w32 = qs_load_u32(wg + wi * 4u, al4);
            const float2 p0 = qs_e2m1x2_x2m14(w32, 0) * 16384.0f;
            const float2 p1 = qs_e2m1x2_x2m14(w32, 1) * 16384.0f;
            const float2 p2 = qs_e2m1x2_x2m14(w32, 2) * 16384.0f;
            const float2 p3 = qs_e2m1x2_x2m14(w32, 3) * 16384.0f;
            const size_t k = xg_off + wi * 8u;
            g_acc += qs_load_f(x_raw, k + 0u, p.io_dtype) * p0.x +
                     qs_load_f(x_raw, k + 1u, p.io_dtype) * p1.x +
                     qs_load_f(x_raw, k + 2u, p.io_dtype) * p2.x +
                     qs_load_f(x_raw, k + 3u, p.io_dtype) * p3.x +
                     qs_load_f(x_raw, k + 4u, p.io_dtype) * p0.y +
                     qs_load_f(x_raw, k + 5u, p.io_dtype) * p1.y +
                     qs_load_f(x_raw, k + 6u, p.io_dtype) * p2.y +
                     qs_load_f(x_raw, k + 7u, p.io_dtype) * p3.y;
        }
        acc += g_acc * sc;
    }

    acc += simd_shuffle_down(acc, 4);
    acc += simd_shuffle_down(acc, 2);
    acc += simd_shuffle_down(acc, 1);

    if (kl == 0u) {
        const size_t y_idx = (size_t(b) * size_t(p.M) + size_t(m)) * size_t(p.N) + size_t(n);
        qs_store_f(y_raw, y_idx, acc, p.io_dtype);
    }
}

// Row-invariant bits=8 affine QMV supporting 2D [M, K] and 3D [B, M, K] (bf16 input/scales/biases, uint32 packed w).
// Exact same per-lane K traversal and simd_shuffle_xor reduction order as `qs_qmm_affine_gen_bf16`
// so every row `m` of M=1..16 is 0-ULP bit-for-bit identical to solo M=1.
kernel void qs_affine_qmv_row_inv(
    const device bfloat16_t* x      [[buffer(0)]],
    const device uint* w_q          [[buffer(1)]],
    const device bfloat16_t* scales [[buffer(2)]],
    const device bfloat16_t* biases [[buffer(3)]],
    device bfloat16_t* y            [[buffer(4)]],
    constant QsMxfpQmvParams& p     [[buffer(5)]],
    uint3 tgid                      [[threadgroup_position_in_grid]],
    uint sgi                        [[simdgroup_index_in_threadgroup]],
    uint lane                       [[thread_index_in_simdgroup]]) {
    const uint m = tgid.x;
    const uint n = tgid.y * 8u + sgi * 4u + (lane >> 3);
    const uint lk = lane & 7u;
    const uint b = tgid.z;
    if (b >= p.B || m >= p.M || n >= p.N) return;

    const uint gs = p.group_size;
    const uint ng = p.K / gs;
    const uint words_per_row = p.K >> 2;
    const size_t x_bs = (p.x_batch_stride != 0u) ? size_t(p.x_batch_stride) : (size_t(p.M) * size_t(p.K));
    const size_t x_rs = (p.x_row_stride != 0u) ? size_t(p.x_row_stride) : size_t(p.K);
    const device bfloat16_t* x_row = x + size_t(b) * x_bs + size_t(m) * x_rs;
    const size_t bn = size_t(b) * size_t(p.N) + size_t(n);
    const device uint* w_row = w_q + bn * size_t(words_per_row);
    const device bfloat16_t* s_row = scales + bn * size_t(ng);
    const device bfloat16_t* b_row = biases + bn * size_t(ng);

    const uint byte_shift = (lk & 3u) << 3;
    float acc = 0.0f;
    for (uint g = 0u; g < ng; ++g) {
        const float sc = float(s_row[g]);
        const float bi = float(b_row[g]);
        const uint k_end = (g + 1u) * gs;
        for (uint k = g * gs + lk; k < k_end; k += 8u) {
            const uint q = (w_row[k >> 2] >> byte_shift) & 0xFFu;
            const float wv = float(q) * sc + bi;
            acc = float(x_row[k]) * wv + acc;
        }
    }

    acc += simd_shuffle_xor(acc, 4);
    acc += simd_shuffle_xor(acc, 2);
    acc += simd_shuffle_xor(acc, 1);

    if (lk == 0u) {
        y[(size_t(b) * size_t(p.M) + size_t(m)) * size_t(p.N) + size_t(n)] = bfloat16_t(acc);
    }
}

// ============================================================================
// 4. Deterministic Gather Quantized Matmul: MXFP4, MXFP8, NVFP4
//    Grid: (M_batch * R, ceilDiv(N, 8), 1), TG: (64, 1, 1). Zero float atomics.
// ============================================================================

kernel void qs_gather_qmm_mxfp4(
    const device uchar* x_raw  [[buffer(0)]],
    const device uchar* w_raw  [[buffer(1)]],
    const device uchar* scales [[buffer(2)]],
    const device uint* lhs_idx [[buffer(3)]],
    const device uint* rhs_idx [[buffer(4)]],
    const device float* gscale [[buffer(5)]],
    device uchar* y_raw        [[buffer(6)]],
    constant QsMxfpGatherQmmParams& p [[buffer(7)]],
    uint2 tgid                 [[threadgroup_position_in_grid]],
    uint sgi                   [[simdgroup_index_in_threadgroup]],
    uint lane                  [[thread_index_in_simdgroup]]) {
    (void)gscale;
    const uint m_out = tgid.x;
    const uint n = tgid.y * 8u + sgi * 4u + (lane >> 3);
    const uint kl = lane & 7u;
    const uint total_m = p.M_batch * p.R;
    if (m_out >= total_m || n >= p.N) return;

    if (p.R == 0u || p.lhs_batches == 0u || p.E == 0u) return;
    const uint b_idx = m_out / p.R;
    const uint r_idx = m_out - b_idx * p.R;
    const uint factor = (p.lhs_batches > 0u && p.M_batch >= p.lhs_batches) ? (p.M_batch / p.lhs_batches) : 1u;
    const uint l_batch = (p.has_lhs_idx == 2u)
        ? (b_idx / factor)
        : ((p.has_lhs_idx != 0u)
            ? qs_read_gather_idx(lhs_idx, b_idx, p.lhs_batches, p.lhs_is_u32)
            : (b_idx % p.lhs_batches));
    const uint e = (p.has_rhs_idx != 0u)
        ? qs_read_gather_idx(rhs_idx, b_idx, p.E, p.rhs_is_u32)
        : (b_idx % p.E);

    const uint ng = p.K >> 5;
    const size_t x_row_off = (size_t(l_batch) * size_t(p.R) + size_t(r_idx)) * size_t(p.K);
    const size_t en = size_t(e) * size_t(p.N) + size_t(n);
    const device uchar* w_row = w_raw + en * size_t(p.K >> 1);
    const device uchar* s_row = scales + en * size_t(ng);
    const bool al4 = ((reinterpret_cast<ulong>(w_row) & 3ul) == 0ul);

    float acc = 0.0f;
    if (p.io_dtype == 1u) {
        const device bfloat16_t* x_bf = reinterpret_cast<const device bfloat16_t*>(x_raw) + x_row_off;
        for (uint g = kl; g < ng; g += 8u) {
            const float sc = qs_e8m0_to_float(uint(s_row[g]));
            const device uchar* wg = w_row + size_t(g) * 16ul;
            const device bfloat16_t* xg = x_bf + size_t(g) * 32ul;
            float g_acc = 0.0f;
            #pragma clang loop unroll(full)
            for (uint wi = 0u; wi < 4u; ++wi) {
                const uint w32 = qs_load_u32(wg + wi * 4u, al4);
                const float2 p0 = qs_e2m1x2_x2m14(w32, 0) * 16384.0f;
                const float2 p1 = qs_e2m1x2_x2m14(w32, 1) * 16384.0f;
                const float2 p2 = qs_e2m1x2_x2m14(w32, 2) * 16384.0f;
                const float2 p3 = qs_e2m1x2_x2m14(w32, 3) * 16384.0f;
                const uint k = wi * 8u;
                g_acc += float(xg[k + 0u]) * p0.x + float(xg[k + 1u]) * p1.x +
                         float(xg[k + 2u]) * p2.x + float(xg[k + 3u]) * p3.x +
                         float(xg[k + 4u]) * p0.y + float(xg[k + 5u]) * p1.y +
                         float(xg[k + 6u]) * p2.y + float(xg[k + 7u]) * p3.y;
            }
            acc += g_acc * sc;
        }
    } else {
        for (uint g = kl; g < ng; g += 8u) {
            const float sc = qs_e8m0_to_float(uint(s_row[g]));
            const device uchar* wg = w_row + size_t(g) * 16ul;
            const size_t xg_off = x_row_off + size_t(g) * 32ul;
            float g_acc = 0.0f;
            #pragma clang loop unroll(full)
            for (uint wi = 0u; wi < 4u; ++wi) {
                const uint w32 = qs_load_u32(wg + wi * 4u, al4);
                const float2 p0 = qs_e2m1x2_x2m14(w32, 0) * 16384.0f;
                const float2 p1 = qs_e2m1x2_x2m14(w32, 1) * 16384.0f;
                const float2 p2 = qs_e2m1x2_x2m14(w32, 2) * 16384.0f;
                const float2 p3 = qs_e2m1x2_x2m14(w32, 3) * 16384.0f;
                const size_t k = xg_off + wi * 8u;
                g_acc += qs_load_f(x_raw, k + 0u, p.io_dtype) * p0.x +
                         qs_load_f(x_raw, k + 1u, p.io_dtype) * p1.x +
                         qs_load_f(x_raw, k + 2u, p.io_dtype) * p2.x +
                         qs_load_f(x_raw, k + 3u, p.io_dtype) * p3.x +
                         qs_load_f(x_raw, k + 4u, p.io_dtype) * p0.y +
                         qs_load_f(x_raw, k + 5u, p.io_dtype) * p1.y +
                         qs_load_f(x_raw, k + 6u, p.io_dtype) * p2.y +
                         qs_load_f(x_raw, k + 7u, p.io_dtype) * p3.y;
            }
            acc += g_acc * sc;
        }
    }

    acc += simd_shuffle_down(acc, 4);
    acc += simd_shuffle_down(acc, 2);
    acc += simd_shuffle_down(acc, 1);

    if (kl == 0u) {
        qs_store_f(y_raw, size_t(m_out) * size_t(p.N) + size_t(n), acc, p.io_dtype);
    }
}

kernel void qs_gather_qmm_mxfp8(
    const device uchar* x_raw  [[buffer(0)]],
    const device uchar* w_raw  [[buffer(1)]],
    const device uchar* scales [[buffer(2)]],
    const device uint* lhs_idx [[buffer(3)]],
    const device uint* rhs_idx [[buffer(4)]],
    const device float* gscale [[buffer(5)]],
    device uchar* y_raw        [[buffer(6)]],
    constant QsMxfpGatherQmmParams& p [[buffer(7)]],
    uint2 tgid                 [[threadgroup_position_in_grid]],
    uint sgi                   [[simdgroup_index_in_threadgroup]],
    uint lane                  [[thread_index_in_simdgroup]]) {
    (void)gscale;
    const uint m_out = tgid.x;
    const uint n = tgid.y * 8u + sgi * 4u + (lane >> 3);
    const uint kl = lane & 7u;
    const uint total_m = p.M_batch * p.R;
    if (m_out >= total_m || n >= p.N) return;

    if (p.R == 0u || p.lhs_batches == 0u || p.E == 0u) return;
    const uint b_idx = m_out / p.R;
    const uint r_idx = m_out - b_idx * p.R;
    const uint factor = (p.lhs_batches > 0u && p.M_batch >= p.lhs_batches) ? (p.M_batch / p.lhs_batches) : 1u;
    const uint l_batch = (p.has_lhs_idx == 2u)
        ? (b_idx / factor)
        : ((p.has_lhs_idx != 0u)
            ? qs_read_gather_idx(lhs_idx, b_idx, p.lhs_batches, p.lhs_is_u32)
            : (b_idx % p.lhs_batches));
    const uint e = (p.has_rhs_idx != 0u)
        ? qs_read_gather_idx(rhs_idx, b_idx, p.E, p.rhs_is_u32)
        : (b_idx % p.E);

    const uint ng = p.K >> 5;
    const size_t x_row_off = (size_t(l_batch) * size_t(p.R) + size_t(r_idx)) * size_t(p.K);
    const size_t en = size_t(e) * size_t(p.N) + size_t(n);
    const device uchar* w_row = w_raw + en * size_t(p.K);
    const device uchar* s_row = scales + en * size_t(ng);
    const bool al4 = ((reinterpret_cast<ulong>(w_row) & 3ul) == 0ul);

    float acc = 0.0f;
    if (p.io_dtype == 1u) {
        const device bfloat16_t* x_bf = reinterpret_cast<const device bfloat16_t*>(x_raw) + x_row_off;
        for (uint g = kl; g < ng; g += 8u) {
            const float sc = qs_e8m0_to_float(uint(s_row[g]));
            const device uchar* wg = w_row + size_t(g) * 32ul;
            const device bfloat16_t* xg = x_bf + size_t(g) * 32ul;
            float g_acc = 0.0f;
            #pragma clang loop unroll(full)
            for (uint wi = 0u; wi < 8u; ++wi) {
                const uint w32 = qs_load_u32(wg + wi * 4u, al4);
                const float4 wv = qs_e4m3x4_to_float4(w32);
                const uint k = wi * 4u;
                g_acc += float(xg[k + 0u]) * wv.x +
                         float(xg[k + 1u]) * wv.y +
                         float(xg[k + 2u]) * wv.z +
                         float(xg[k + 3u]) * wv.w;
            }
            acc += g_acc * sc;
        }
    } else {
        for (uint g = kl; g < ng; g += 8u) {
            const float sc = qs_e8m0_to_float(uint(s_row[g]));
            const device uchar* wg = w_row + size_t(g) * 32ul;
            const size_t xg_off = x_row_off + size_t(g) * 32ul;
            float g_acc = 0.0f;
            #pragma clang loop unroll(full)
            for (uint wi = 0u; wi < 8u; ++wi) {
                const uint w32 = qs_load_u32(wg + wi * 4u, al4);
                const float4 wv = qs_e4m3x4_to_float4(w32);
                const size_t k = xg_off + wi * 4u;
                g_acc += qs_load_f(x_raw, k + 0u, p.io_dtype) * wv.x +
                         qs_load_f(x_raw, k + 1u, p.io_dtype) * wv.y +
                         qs_load_f(x_raw, k + 2u, p.io_dtype) * wv.z +
                         qs_load_f(x_raw, k + 3u, p.io_dtype) * wv.w;
            }
            acc += g_acc * sc;
        }
    }

    acc += simd_shuffle_down(acc, 4);
    acc += simd_shuffle_down(acc, 2);
    acc += simd_shuffle_down(acc, 1);

    if (kl == 0u) {
        qs_store_f(y_raw, size_t(m_out) * size_t(p.N) + size_t(n), acc, p.io_dtype);
    }
}

kernel void qs_gather_qmm_nvfp4(
    const device uchar* x_raw  [[buffer(0)]],
    const device uchar* w_raw  [[buffer(1)]],
    const device uchar* scales [[buffer(2)]],
    const device uint* lhs_idx [[buffer(3)]],
    const device uint* rhs_idx [[buffer(4)]],
    const device float* gscale [[buffer(5)]],
    device uchar* y_raw        [[buffer(6)]],
    constant QsMxfpGatherQmmParams& p [[buffer(7)]],
    uint2 tgid                 [[threadgroup_position_in_grid]],
    uint sgi                   [[simdgroup_index_in_threadgroup]],
    uint lane                  [[thread_index_in_simdgroup]]) {
    const uint m_out = tgid.x;
    const uint n = tgid.y * 8u + sgi * 4u + (lane >> 3);
    const uint kl = lane & 7u;
    const uint total_m = p.M_batch * p.R;
    if (m_out >= total_m || n >= p.N) return;

    if (p.R == 0u || p.lhs_batches == 0u || p.E == 0u) return;
    const uint b_idx = m_out / p.R;
    const uint r_idx = m_out - b_idx * p.R;
    const uint factor = (p.lhs_batches > 0u && p.M_batch >= p.lhs_batches) ? (p.M_batch / p.lhs_batches) : 1u;
    const uint l_batch = (p.has_lhs_idx == 2u)
        ? (b_idx / factor)
        : ((p.has_lhs_idx != 0u)
            ? qs_read_gather_idx(lhs_idx, b_idx, p.lhs_batches, p.lhs_is_u32)
            : (b_idx % p.lhs_batches));
    const uint e = (p.has_rhs_idx != 0u)
        ? qs_read_gather_idx(rhs_idx, b_idx, p.E, p.rhs_is_u32)
        : (b_idx % p.E);

    const uint ng = p.K >> 4;
    const float gsc = (p.has_global_scale != 0u) ? (gscale[0] / (448.0f * 6.0f)) : 1.0f;
    const size_t x_row_off = (size_t(l_batch) * size_t(p.R) + size_t(r_idx)) * size_t(p.K);
    const size_t en = size_t(e) * size_t(p.N) + size_t(n);
    const device uchar* w_row = w_raw + en * size_t(p.K >> 1);
    const device uchar* s_row = scales + en * size_t(ng);
    const bool al4 = ((reinterpret_cast<ulong>(w_row) & 3ul) == 0ul);

    float acc = 0.0f;
    for (uint g = kl; g < ng; g += 8u) {
        const float sc = qs_e4m3_to_float(uint(s_row[g])) * gsc;
        const device uchar* wg = w_row + size_t(g) * 8ul;
        const size_t xg_off = x_row_off + size_t(g) * 16ul;
        float g_acc = 0.0f;
        #pragma clang loop unroll(full)
        for (uint wi = 0u; wi < 2u; ++wi) {
            const uint w32 = qs_load_u32(wg + wi * 4u, al4);
            const float2 p0 = qs_e2m1x2_x2m14(w32, 0) * 16384.0f;
            const float2 p1 = qs_e2m1x2_x2m14(w32, 1) * 16384.0f;
            const float2 p2 = qs_e2m1x2_x2m14(w32, 2) * 16384.0f;
            const float2 p3 = qs_e2m1x2_x2m14(w32, 3) * 16384.0f;
            const size_t k = xg_off + wi * 8u;
            g_acc += qs_load_f(x_raw, k + 0u, p.io_dtype) * p0.x +
                     qs_load_f(x_raw, k + 1u, p.io_dtype) * p1.x +
                     qs_load_f(x_raw, k + 2u, p.io_dtype) * p2.x +
                     qs_load_f(x_raw, k + 3u, p.io_dtype) * p3.x +
                     qs_load_f(x_raw, k + 4u, p.io_dtype) * p0.y +
                     qs_load_f(x_raw, k + 5u, p.io_dtype) * p1.y +
                     qs_load_f(x_raw, k + 6u, p.io_dtype) * p2.y +
                     qs_load_f(x_raw, k + 7u, p.io_dtype) * p3.y;
        }
        acc += g_acc * sc;
    }

    acc += simd_shuffle_down(acc, 4);
    acc += simd_shuffle_down(acc, 2);
    acc += simd_shuffle_down(acc, 1);

    if (kl == 0u) {
        qs_store_f(y_raw, size_t(m_out) * size_t(p.N) + size_t(n), acc, p.io_dtype);
    }
}

// ============================================================================
// 5. Fallback Non-NAX Widening NT GEMM (Metal 3.2 compatible)
//    y f32 [M, N] = a [M, K] @ b [N, K]^T with optional `kblk` blocked K-sum.
//    Grid: (M, ceilDiv(N, 8), 1), TG: (64, 1, 1).
// ============================================================================

kernel void qs_gemm_nt_widen_fallback(
    const device uchar* a_raw  [[buffer(0)]],
    const device uchar* b_raw  [[buffer(1)]],
    device float* y            [[buffer(2)]],
    constant QsGemmNtWidenParams& p [[buffer(3)]],
    uint2 tgid                 [[threadgroup_position_in_grid]],
    uint sgi                   [[simdgroup_index_in_threadgroup]],
    uint lane                  [[thread_index_in_simdgroup]]) {
    const uint m = tgid.x;
    const uint n = tgid.y * 8u + sgi * 4u + (lane >> 3);
    const uint kl = lane & 7u;
    if (m >= p.M || n >= p.N) return;

    const size_t a_off = size_t(m) * size_t(p.K);
    const size_t b_off = size_t(n) * size_t(p.K);

    float total = 0.0f;
    if (p.kblk == 0u || p.kblk >= p.K) {
        float acc = 0.0f;
        for (uint k = kl; k < p.K; k += 8u) {
            acc += qs_load_f(a_raw, a_off + k, p.a_dtype) *
                   qs_load_f(b_raw, b_off + k, p.b_dtype);
        }
        acc += simd_shuffle_down(acc, 4);
        acc += simd_shuffle_down(acc, 2);
        acc += simd_shuffle_down(acc, 1);
        total = acc;
    } else {
        for (uint kb = 0u; kb < p.K; kb += p.kblk) {
            const uint k_end = min(p.K, kb + p.kblk);
            float blk = 0.0f;
            for (uint k = kb + kl; k < k_end; k += 8u) {
                blk += qs_load_f(a_raw, a_off + k, p.a_dtype) *
                       qs_load_f(b_raw, b_off + k, p.b_dtype);
            }
            blk += simd_shuffle_down(blk, 4);
            blk += simd_shuffle_down(blk, 2);
            blk += simd_shuffle_down(blk, 1);
            total += blk;
        }
    }

    if (kl == 0u) {
        y[size_t(m) * size_t(p.N) + size_t(n)] = total;
    }
}

// ============================================================================
// 6. Metal 4.0 NAX MPP Kernels (`__METAL_VERSION__ >= 400`)
//    Hand-written `metal::mpp::tensor_ops::matmul2d` kernels:
//    - `qs_mxfp8_qmm_nax` (BM=64, BN=64, BK=32, double-buffered TG SRAM, bf16)
//    - `qs_mxfp4_qmm_nax` (BM=64, BN=64, BK=32, double-buffered TG SRAM, bf16)
//    - `qs_nvfp4_qmm_nax` (BM=64, BN=64, BK=32, double-buffered TG SRAM, bf16)
//    - `qs_gemm_nt_widen` (bf16), `_f16`, `_f32`, `_mixed` -> f32 out + kblk
// ============================================================================

#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 400)

// Helper: unpack 16 MXFP8 weights (4 uint32 words) for (row_b, half_idx) into 2 uint4s of bfloat16 in smB.
// Folds the 2^8 E4M3 bias directly into the E8M0 power-of-two exponent when s_code < 247 (bit-exact
// for every finite scale <= 2^119, halving scale multiplies; exact fallback for s_code >= 247 / NaN).
inline void qs_unpack_mxfp8_16_to_sm_code(
    threadgroup uint4* dst_u4,
    const device uchar* w_ptr,
    uint s_code,
    bool valid_n,
    bool al4) {
    if (valid_n) {
        uint w0, w1, w2, w3;
        if (((reinterpret_cast<ulong>(w_ptr) & 15ul) == 0ul)) {
            const uint4 wv = *reinterpret_cast<const device uint4*>(w_ptr);
            w0 = wv.x;
            w1 = wv.y;
            w2 = wv.z;
            w3 = wv.w;
        } else if (((reinterpret_cast<ulong>(w_ptr) & 7ul) == 0ul)) {
            const uint2 wv0 = *reinterpret_cast<const device uint2*>(w_ptr);
            const uint2 wv1 = *reinterpret_cast<const device uint2*>(w_ptr + 8u);
            w0 = wv0.x;
            w1 = wv0.y;
            w2 = wv1.x;
            w3 = wv1.y;
        } else {
            w0 = qs_load_u32(w_ptr + 0u, al4);
            w1 = qs_load_u32(w_ptr + 4u, al4);
            w2 = qs_load_u32(w_ptr + 8u, al4);
            w3 = qs_load_u32(w_ptr + 12u, al4);
        }
        if (s_code < 247u) {
            const float sc256 = as_type<float>((s_code + 8u) << 23);
            const half2 p02_0 = qs_e4m3x2_to_half2_x2m8(w0);
            const half2 p13_0 = qs_e4m3x2_to_half2_x2m8(w0 >> 8);
            const half2 p02_1 = qs_e4m3x2_to_half2_x2m8(w1);
            const half2 p13_1 = qs_e4m3x2_to_half2_x2m8(w1 >> 8);
            const half2 p02_2 = qs_e4m3x2_to_half2_x2m8(w2);
            const half2 p13_2 = qs_e4m3x2_to_half2_x2m8(w2 >> 8);
            const half2 p02_3 = qs_e4m3x2_to_half2_x2m8(w3);
            const half2 p13_3 = qs_e4m3x2_to_half2_x2m8(w3 >> 8);
            const vec<bfloat16_t, 4> b0 = vec<bfloat16_t, 4>(float4(float(p02_0.x), float(p13_0.x), float(p02_0.y), float(p13_0.y)) * sc256);
            const vec<bfloat16_t, 4> b1 = vec<bfloat16_t, 4>(float4(float(p02_1.x), float(p13_1.x), float(p02_1.y), float(p13_1.y)) * sc256);
            const vec<bfloat16_t, 4> b2 = vec<bfloat16_t, 4>(float4(float(p02_2.x), float(p13_2.x), float(p02_2.y), float(p13_2.y)) * sc256);
            const vec<bfloat16_t, 4> b3 = vec<bfloat16_t, 4>(float4(float(p02_3.x), float(p13_3.x), float(p02_3.y), float(p13_3.y)) * sc256);
            dst_u4[0] = uint4(as_type<uint2>(b0), as_type<uint2>(b1));
            dst_u4[1] = uint4(as_type<uint2>(b2), as_type<uint2>(b3));
        } else {
            const float sc = qs_e8m0_to_float(s_code);
            const vec<bfloat16_t, 4> b0 = vec<bfloat16_t, 4>(qs_e4m3x4_to_float4(w0) * sc);
            const vec<bfloat16_t, 4> b1 = vec<bfloat16_t, 4>(qs_e4m3x4_to_float4(w1) * sc);
            const vec<bfloat16_t, 4> b2 = vec<bfloat16_t, 4>(qs_e4m3x4_to_float4(w2) * sc);
            const vec<bfloat16_t, 4> b3 = vec<bfloat16_t, 4>(qs_e4m3x4_to_float4(w3) * sc);
            dst_u4[0] = uint4(as_type<uint2>(b0), as_type<uint2>(b1));
            dst_u4[1] = uint4(as_type<uint2>(b2), as_type<uint2>(b3));
        }
    } else {
        dst_u4[0] = uint4(0u);
        dst_u4[1] = uint4(0u);
    }
}

inline void qs_unpack_mxfp8_16_to_sm(
    threadgroup uint4* dst_u4,
    const device uchar* w_ptr,
    float sc,
    bool valid_n,
    bool al4) {
    if (valid_n) {
        const uint w0 = qs_load_u32(w_ptr + 0u, al4);
        const uint w1 = qs_load_u32(w_ptr + 4u, al4);
        const uint w2 = qs_load_u32(w_ptr + 8u, al4);
        const uint w3 = qs_load_u32(w_ptr + 12u, al4);
        const vec<bfloat16_t, 4> b0 = vec<bfloat16_t, 4>(qs_e4m3x4_to_float4(w0) * sc);
        const vec<bfloat16_t, 4> b1 = vec<bfloat16_t, 4>(qs_e4m3x4_to_float4(w1) * sc);
        const vec<bfloat16_t, 4> b2 = vec<bfloat16_t, 4>(qs_e4m3x4_to_float4(w2) * sc);
        const vec<bfloat16_t, 4> b3 = vec<bfloat16_t, 4>(qs_e4m3x4_to_float4(w3) * sc);
        dst_u4[0] = uint4(as_type<uint2>(b0), as_type<uint2>(b1));
        dst_u4[1] = uint4(as_type<uint2>(b2), as_type<uint2>(b3));
    } else {
        dst_u4[0] = uint4(0u);
        dst_u4[1] = uint4(0u);
    }
}

// Helper: unpack 16 FP4 E2M1 weights (2 uint32 words = 8 bytes) into 2 uint4s of bfloat16 in smB.
inline void qs_unpack_fp4_16_to_sm(
    threadgroup uint4* dst_u4,
    const device uchar* w_ptr,
    float sc,
    bool valid,
    bool al4) {
    if (valid) {
        #pragma clang loop unroll(full)
        for (uint wi = 0u; wi < 2u; ++wi) {
            const uint w32 = qs_load_u32(w_ptr + wi * 4u, al4);
            const float2 p0 = qs_e2m1x2_x2m14(w32, 0) * 16384.0f;
            const float2 p1 = qs_e2m1x2_x2m14(w32, 1) * 16384.0f;
            const float2 p2 = qs_e2m1x2_x2m14(w32, 2) * 16384.0f;
            const float2 p3 = qs_e2m1x2_x2m14(w32, 3) * 16384.0f;
            const float4 q0 = float4(p0.x, p1.x, p2.x, p3.x) * sc;
            const float4 q1 = float4(p0.y, p1.y, p2.y, p3.y) * sc;
            const vec<bfloat16_t, 4> b0 = vec<bfloat16_t, 4>(q0);
            const vec<bfloat16_t, 4> b1 = vec<bfloat16_t, 4>(q1);
            dst_u4[wi] = uint4(as_type<uint2>(b0), as_type<uint2>(b1));
        }
    } else {
        dst_u4[0] = uint4(0u);
        dst_u4[1] = uint4(0u);
    }
}

// MXFP8 NAX Tiled GEMM (`qs_mxfp8_qmm_nax`):
// Y[B, M, N] = X[B, M, K] @ dequant(W[B, N, K], scales[B, N, K/32])^T
// Tile: BM = 64, BN = 64, BK = 32 (exact 1 MXFP8 group per step), 4 simdgroups (128 threads/TG).
// Double-buffered padded TG SRAM (stride 40 bf16 = 5 uint4 -> zero 16-way bank conflicts, 10 KiB total).
kernel void qs_mxfp8_qmm_nax(
    device bfloat16_t* x         [[buffer(0)]],
    const device uchar* w_raw    [[buffer(1)]],
    const device uchar* scales   [[buffer(2)]],
    const device float* gscale   [[buffer(3)]],
    device bfloat16_t* y         [[buffer(4)]],
    constant QsMxfpQmmNaxParams& p [[buffer(5)]],
    uint3 tgid                   [[threadgroup_position_in_grid]],
    uint tid                     [[thread_index_in_threadgroup]]) {
    (void)gscale;
    const int M = int(p.M);
    const int N = int(p.N);
    const int K = int(p.K);
    const uint b = tgid.z;
    if (b >= p.B) return;

    int m_tile = int(tgid.x);
    int n_tile = int(tgid.y);
    if (p.swizzle_log > 0u) {
        const uint s = p.swizzle_log;
        const uint tile = 1u << s;
        n_tile = int(tgid.x >> s);
        m_tile = int((tgid.y << s) + (tgid.x & (tile - 1u)));
    }
    const int m0 = m_tile * 64;
    const int n0 = n_tile * 64;
    if (m0 >= M || n0 >= N) return;

    const int m_len = min(64, M - m0);
    const int n_len = min(64, N - n0);
    const int ng32 = K >> 5;

    constexpr uint SMB_STRIDE = 40u; // 32 + 8 bf16 pad = 5 uint4 (80B, odd banks)
    alignas(16) threadgroup bfloat16_t smB[2][64 * SMB_STRIDE];

    constexpr auto desc = matmul2d_descriptor(
        64,
        64,
        32,
        false,
        true,
        false,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;

    const size_t x_bs = (p.x_batch_stride != 0u) ? size_t(p.x_batch_stride) : (size_t(M) * size_t(K));
    const int x_rs = (p.x_row_stride != 0u) ? int(p.x_row_stride) : K;
    device bfloat16_t* x_b = x + size_t(b) * x_bs;
    device bfloat16_t* y_b = y + size_t(b) * size_t(M) * size_t(N);
    const device uchar* w_b = w_raw + size_t(b) * size_t(N) * size_t(K);
    const device uchar* s_b = scales + size_t(b) * size_t(N) * size_t(ng32);

    device bfloat16_t* x_m0 = x_b + size_t(m0) * size_t(x_rs);
    auto tA0 = tensor<device bfloat16_t, dextents<int32_t, 2>, tensor_inline>(
        x_m0,
        dextents<int32_t, 2>(32, m_len),
        array<int32_t, 2>({1, x_rs}));
    auto tB0 = tensor<threadgroup bfloat16_t, dextents<int32_t, 2>, tensor_inline>(
        smB[0],
        dextents<int32_t, 2>(32, 64),
        array<int32_t, 2>({1, int(SMB_STRIDE)}));
    auto cT = op.get_destination_cooperative_tensor<decltype(tA0), decltype(tB0), float>();
    for (ushort i = 0, cap = ushort(cT.get_capacity()); i < cap; ++i) {
        if (cT.is_valid_element(i)) {
            cT[i] = 0.0f;
        }
    }

    const uint row_b = tid >> 1;    // 0..63
    const uint half_idx = tid & 1u; // 0..1 (16 elements per thread)
    const int gn = n0 + int(row_b);
    const bool valid_n = (gn < N);
    const device uchar* w_row = valid_n ? (w_b + size_t(gn) * size_t(K) + size_t(half_idx) * 16ul) : w_b;
    const device uchar* s_row = valid_n ? (s_b + size_t(gn) * size_t(ng32)) : s_b;
    const bool al4 = ((reinterpret_cast<ulong>(w_row) & 3ul) == 0ul);

    if (ng32 > 0) {
        // Prologue: dequant group 0 into smB[0].
        {
            threadgroup uint4* dst_u4 = (threadgroup uint4*)(smB[0] + row_b * SMB_STRIDE + half_idx * 16u);
            const uint sc0 = valid_n ? uint(s_row[0]) : 127u;
            qs_unpack_mxfp8_16_to_sm_code(dst_u4, w_row, sc0, valid_n, al4);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (int g = 0; g < ng32; ++g) {
            const int cur_buf = g & 1;
            const int nxt_buf = cur_buf ^ 1;
            const bool has_nxt = (g + 1 < ng32);

            if (has_nxt) {
                threadgroup uint4* dst_u4 = (threadgroup uint4*)(smB[nxt_buf] + row_b * SMB_STRIDE + half_idx * 16u);
                const uint sc_nxt = valid_n ? uint(s_row[g + 1]) : 127u;
                qs_unpack_mxfp8_16_to_sm_code(dst_u4, w_row + size_t(g + 1) * 32ul, sc_nxt, valid_n, al4);
            }

            auto tA = tensor<device bfloat16_t, dextents<int32_t, 2>, tensor_inline>(
                x_m0 + size_t(g) * 32ul,
                dextents<int32_t, 2>(32, m_len),
                array<int32_t, 2>({1, x_rs}));
            auto tB = tensor<threadgroup bfloat16_t, dextents<int32_t, 2>, tensor_inline>(
                smB[cur_buf],
                dextents<int32_t, 2>(32, 64),
                array<int32_t, 2>({1, int(SMB_STRIDE)}));
            op.run(tA, tB, cT);

            if (has_nxt) {
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }

    if (m_len == 64 && n_len == 64) {
        auto dT = op.get_destination_cooperative_tensor<decltype(tA0), decltype(tB0), bfloat16_t>();
        for (ushort i = 0, cap = ushort(cT.get_capacity()); i < cap; ++i) {
            if (cT.is_valid_element(i)) {
                dT[i] = bfloat16_t(cT[i]);
            }
        }
        auto tC = tensor<device bfloat16_t, dextents<int32_t, 2>, tensor_inline>(
            y_b + size_t(m0) * size_t(N) + size_t(n0),
            dextents<int32_t, 2>(64, 64),
            array<int32_t, 2>({1, N}));
        dT.store(tC);
    } else {
        for (ushort i = 0, cap = ushort(cT.get_capacity()); i < cap; ++i) {
            if (cT.is_valid_element(i)) {
                const auto ids = cT.get_multidimensional_index(i);
                const int col = int(ids[0]);
                const int row = int(ids[1]);
                if (row < m_len && col < n_len) {
                    y_b[size_t(m0 + row) * size_t(N) + size_t(n0 + col)] = bfloat16_t(cT[i]);
                }
            }
        }
    }
}

// Shape-optimized wide-tile MXFP8 NAX GEMM template (BN=128, BK=32, 8 simdgroups = 256 threads/TG,
// double-buffered bank-conflict-free TG SRAM `2 * 128 * 40 bf16 = 20 KiB`).
// Exact same BK=32 K-reduction order as `qs_mxfp8_qmm_nax` (0-ULP bit-identical).
template <int BM_T>
inline void qs_mxfp8_qmm_nax_bn128_impl(
    device bfloat16_t* x,
    const device uchar* w_raw,
    const device uchar* scales,
    device bfloat16_t* y,
    constant QsMxfpQmmNaxParams& p,
    threadgroup bfloat16_t* smB0,
    threadgroup bfloat16_t* smB1,
    uint3 tgid,
    uint tid) {
    const int M = int(p.M);
    const int N = int(p.N);
    const int K = int(p.K);
    const uint b = tgid.z;
    if (b >= p.B) return;

    int m_tile = int(tgid.x);
    int n_tile = int(tgid.y);
    if (p.swizzle_log > 0u) {
        const uint s = p.swizzle_log;
        const uint tile = 1u << s;
        n_tile = int(tgid.x >> s);
        m_tile = int((tgid.y << s) + (tgid.x & (tile - 1u)));
    }
    const int m0 = m_tile * BM_T;
    const int n0 = n_tile * 128;
    if (m0 >= M || n0 >= N) return;

    const int m_len = min(BM_T, M - m0);
    const int n_len = min(128, N - n0);
    const int ng32 = K >> 5;

    constexpr uint SMB_STRIDE = 40u; // 32 + 8 bf16 pad = 5 uint4 (80B, odd banks)

    constexpr auto desc = matmul2d_descriptor(
        BM_T,
        128,
        32,
        false,
        true,
        false,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<8>> op;

    const size_t x_bs = (p.x_batch_stride != 0u) ? size_t(p.x_batch_stride) : (size_t(M) * size_t(K));
    const int x_rs = (p.x_row_stride != 0u) ? int(p.x_row_stride) : K;
    device bfloat16_t* x_b = x + size_t(b) * x_bs;
    device bfloat16_t* y_b = y + size_t(b) * size_t(M) * size_t(N);
    const device uchar* w_b = w_raw + size_t(b) * size_t(N) * size_t(K);
    const device uchar* s_b = scales + size_t(b) * size_t(N) * size_t(ng32);

    device bfloat16_t* x_m0 = x_b + size_t(m0) * size_t(x_rs);
    auto tA0 = tensor<device bfloat16_t, dextents<int32_t, 2>, tensor_inline>(
        x_m0,
        dextents<int32_t, 2>(32, m_len),
        array<int32_t, 2>({1, x_rs}));
    auto tB0 = tensor<threadgroup bfloat16_t, dextents<int32_t, 2>, tensor_inline>(
        smB0,
        dextents<int32_t, 2>(32, 128),
        array<int32_t, 2>({1, int(SMB_STRIDE)}));
    auto cT = op.template get_destination_cooperative_tensor<decltype(tA0), decltype(tB0), float>();
    for (ushort i = 0, cap = ushort(cT.get_capacity()); i < cap; ++i) {
        if (cT.is_valid_element(i)) {
            cT[i] = 0.0f;
        }
    }

    const uint row_b = tid >> 1;    // 0..127
    const uint half_idx = tid & 1u; // 0..1 (16 elements per thread)
    const int gn = n0 + int(row_b);
    const bool valid_n = (gn < N);
    const device uchar* w_row = valid_n ? (w_b + size_t(gn) * size_t(K) + size_t(half_idx) * 16ul) : w_b;
    const device uchar* s_row = valid_n ? (s_b + size_t(gn) * size_t(ng32)) : s_b;
    const bool al4 = ((reinterpret_cast<ulong>(w_row) & 3ul) == 0ul);

    if (ng32 > 0) {
        {
            threadgroup uint4* dst_u4 = (threadgroup uint4*)(smB0 + row_b * SMB_STRIDE + half_idx * 16u);
            const uint sc0 = valid_n ? uint(s_row[0]) : 127u;
            qs_unpack_mxfp8_16_to_sm_code(dst_u4, w_row, sc0, valid_n, al4);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (int g = 0; g < ng32; ++g) {
            threadgroup bfloat16_t* cur_sm = ((g & 1) == 0) ? smB0 : smB1;
            threadgroup bfloat16_t* nxt_sm = ((g & 1) == 0) ? smB1 : smB0;
            const bool has_nxt = (g + 1 < ng32);

            if (has_nxt) {
                threadgroup uint4* dst_u4 = (threadgroup uint4*)(nxt_sm + row_b * SMB_STRIDE + half_idx * 16u);
                const uint sc_nxt = valid_n ? uint(s_row[g + 1]) : 127u;
                qs_unpack_mxfp8_16_to_sm_code(dst_u4, w_row + size_t(g + 1) * 32ul, sc_nxt, valid_n, al4);
            }

            auto tA = tensor<device bfloat16_t, dextents<int32_t, 2>, tensor_inline>(
                x_m0 + size_t(g) * 32ul,
                dextents<int32_t, 2>(32, m_len),
                array<int32_t, 2>({1, x_rs}));
            auto tB = tensor<threadgroup bfloat16_t, dextents<int32_t, 2>, tensor_inline>(
                cur_sm,
                dextents<int32_t, 2>(32, 128),
                array<int32_t, 2>({1, int(SMB_STRIDE)}));
            op.run(tA, tB, cT);

            if (has_nxt) {
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }

    if (m_len == BM_T && n_len == 128) {
        auto dT = op.template get_destination_cooperative_tensor<decltype(tA0), decltype(tB0), bfloat16_t>();
        for (ushort i = 0, cap = ushort(cT.get_capacity()); i < cap; ++i) {
            if (cT.is_valid_element(i)) {
                dT[i] = bfloat16_t(cT[i]);
            }
        }
        auto tC = tensor<device bfloat16_t, dextents<int32_t, 2>, tensor_inline>(
            y_b + size_t(m0) * size_t(N) + size_t(n0),
            dextents<int32_t, 2>(128, BM_T),
            array<int32_t, 2>({1, N}));
        dT.store(tC);
    } else {
        for (ushort i = 0, cap = ushort(cT.get_capacity()); i < cap; ++i) {
            if (cT.is_valid_element(i)) {
                const auto ids = cT.get_multidimensional_index(i);
                const int col = int(ids[0]);
                const int row = int(ids[1]);
                if (row < m_len && col < n_len) {
                    y_b[size_t(m0 + row) * size_t(N) + size_t(n0 + col)] = bfloat16_t(cT[i]);
                }
            }
        }
    }
}

// Shape-optimized BM=128, BN=64, BK=32 MXFP8 NAX GEMM (4 simdgroups = 128 threads/TG,
// double-buffered bank-conflict-free TG SRAM `2 * 64 * 40 bf16 = 10 KiB` — exact same SRAM footprint
// as 64x64 for full 3-TG/core occupancy, while halving weight DRAM reads and dequant ALU per MMA!).
// Exact same BK=32 K-reduction order as `qs_mxfp8_qmm_nax` (0-ULP bit-identical).
kernel void qs_mxfp8_qmm_nax_128x64(
    device bfloat16_t* x         [[buffer(0)]],
    const device uchar* w_raw    [[buffer(1)]],
    const device uchar* scales   [[buffer(2)]],
    const device float* gscale   [[buffer(3)]],
    device bfloat16_t* y         [[buffer(4)]],
    constant QsMxfpQmmNaxParams& p [[buffer(5)]],
    uint3 tgid                   [[threadgroup_position_in_grid]],
    uint tid                     [[thread_index_in_threadgroup]]) {
    (void)gscale;
    const int M = int(p.M);
    const int N = int(p.N);
    const int K = int(p.K);
    const uint b = tgid.z;
    if (b >= p.B) return;

    int m_tile = int(tgid.x);
    int n_tile = int(tgid.y);
    if (p.swizzle_log > 0u) {
        const uint s = p.swizzle_log;
        const uint tile = 1u << s;
        n_tile = int(tgid.x >> s);
        m_tile = int((tgid.y << s) + (tgid.x & (tile - 1u)));
    }
    const int m0 = m_tile * 128;
    const int n0 = n_tile * 64;
    if (m0 >= M || n0 >= N) return;

    const int m_len = min(128, M - m0);
    const int n_len = min(64, N - n0);
    const int ng32 = K >> 5;

    constexpr uint SMB_STRIDE = 40u; // 32 + 8 bf16 pad = 5 uint4 (80B, odd banks)
    alignas(16) threadgroup bfloat16_t smB[2][64 * SMB_STRIDE];

    constexpr auto desc = matmul2d_descriptor(
        128,
        64,
        32,
        false,
        true,
        false,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;

    const size_t x_bs = (p.x_batch_stride != 0u) ? size_t(p.x_batch_stride) : (size_t(M) * size_t(K));
    const int x_rs = (p.x_row_stride != 0u) ? int(p.x_row_stride) : K;
    device bfloat16_t* x_b = x + size_t(b) * x_bs;
    device bfloat16_t* y_b = y + size_t(b) * size_t(M) * size_t(N);
    const device uchar* w_b = w_raw + size_t(b) * size_t(N) * size_t(K);
    const device uchar* s_b = scales + size_t(b) * size_t(N) * size_t(ng32);

    device bfloat16_t* x_m0 = x_b + size_t(m0) * size_t(x_rs);
    auto tA0 = tensor<device bfloat16_t, dextents<int32_t, 2>, tensor_inline>(
        x_m0,
        dextents<int32_t, 2>(32, m_len),
        array<int32_t, 2>({1, x_rs}));
    auto tB0 = tensor<threadgroup bfloat16_t, dextents<int32_t, 2>, tensor_inline>(
        smB[0],
        dextents<int32_t, 2>(32, 64),
        array<int32_t, 2>({1, int(SMB_STRIDE)}));
    auto cT = op.get_destination_cooperative_tensor<decltype(tA0), decltype(tB0), float>();
    for (ushort i = 0, cap = ushort(cT.get_capacity()); i < cap; ++i) {
        if (cT.is_valid_element(i)) {
            cT[i] = 0.0f;
        }
    }

    const uint row_b = tid >> 1;    // 0..63
    const uint half_idx = tid & 1u; // 0..1 (16 elements per thread)
    const int gn = n0 + int(row_b);
    const bool valid_n = (gn < N);
    const device uchar* w_row = valid_n ? (w_b + size_t(gn) * size_t(K) + size_t(half_idx) * 16ul) : w_b;
    const device uchar* s_row = valid_n ? (s_b + size_t(gn) * size_t(ng32)) : s_b;
    const bool al4 = ((reinterpret_cast<ulong>(w_row) & 3ul) == 0ul);

    if (ng32 > 0) {
        {
            threadgroup uint4* dst_u4 = (threadgroup uint4*)(smB[0] + row_b * SMB_STRIDE + half_idx * 16u);
            const uint sc0 = valid_n ? uint(s_row[0]) : 127u;
            qs_unpack_mxfp8_16_to_sm_code(dst_u4, w_row, sc0, valid_n, al4);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (int g = 0; g < ng32; ++g) {
            const int cur_buf = g & 1;
            const int nxt_buf = cur_buf ^ 1;
            const bool has_nxt = (g + 1 < ng32);

            if (has_nxt) {
                threadgroup uint4* dst_u4 = (threadgroup uint4*)(smB[nxt_buf] + row_b * SMB_STRIDE + half_idx * 16u);
                const uint sc_nxt = valid_n ? uint(s_row[g + 1]) : 127u;
                qs_unpack_mxfp8_16_to_sm_code(dst_u4, w_row + size_t(g + 1) * 32ul, sc_nxt, valid_n, al4);
            }

            auto tA = tensor<device bfloat16_t, dextents<int32_t, 2>, tensor_inline>(
                x_m0 + size_t(g) * 32ul,
                dextents<int32_t, 2>(32, m_len),
                array<int32_t, 2>({1, x_rs}));
            auto tB = tensor<threadgroup bfloat16_t, dextents<int32_t, 2>, tensor_inline>(
                smB[cur_buf],
                dextents<int32_t, 2>(32, 64),
                array<int32_t, 2>({1, int(SMB_STRIDE)}));
            op.run(tA, tB, cT);

            if (has_nxt) {
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }

    if (m_len == 128 && n_len == 64) {
        auto dT = op.get_destination_cooperative_tensor<decltype(tA0), decltype(tB0), bfloat16_t>();
        for (ushort i = 0, cap = ushort(cT.get_capacity()); i < cap; ++i) {
            if (cT.is_valid_element(i)) {
                dT[i] = bfloat16_t(cT[i]);
            }
        }
        auto tC = tensor<device bfloat16_t, dextents<int32_t, 2>, tensor_inline>(
            y_b + size_t(m0) * size_t(N) + size_t(n0),
            dextents<int32_t, 2>(64, 128),
            array<int32_t, 2>({1, N}));
        dT.store(tC);
    } else {
        for (ushort i = 0, cap = ushort(cT.get_capacity()); i < cap; ++i) {
            if (cT.is_valid_element(i)) {
                const auto ids = cT.get_multidimensional_index(i);
                const int col = int(ids[0]);
                const int row = int(ids[1]);
                if (row < m_len && col < n_len) {
                    y_b[size_t(m0 + row) * size_t(N) + size_t(n0 + col)] = bfloat16_t(cT[i]);
                }
            }
        }
    }
}

// Shape-optimized BM=128, BN=64, BK=64 (2 MXFP8 groups per NAX op!), 8 simdgroups (256 threads/TG).
// Single-buffered TG SRAM `64 * 72 bf16 = 9 KiB` -> 2+ TGs/core (16 SGs/core) AND each thread unpacks
// only 16 MXFP8 weights (1 uint4 load) per BK=64 step (2x less dequant ALU per thread vs 4-SG)!
kernel void qs_mxfp8_qmm_nax_128x64_bk64_8sg(
    device bfloat16_t* x         [[buffer(0)]],
    const device uchar* w_raw    [[buffer(1)]],
    const device uchar* scales   [[buffer(2)]],
    const device float* gscale   [[buffer(3)]],
    device bfloat16_t* y         [[buffer(4)]],
    constant QsMxfpQmmNaxParams& p [[buffer(5)]],
    uint3 tgid                   [[threadgroup_position_in_grid]],
    uint tid                     [[thread_index_in_threadgroup]]) {
    (void)gscale;
    const int M = int(p.M);
    const int N = int(p.N);
    const int K = int(p.K);
    const uint b = tgid.z;
    if (b >= p.B) return;

    int m_tile = int(tgid.x);
    int n_tile = int(tgid.y);
    if (p.swizzle_log > 0u) {
        const uint s = p.swizzle_log;
        const uint tile = 1u << s;
        n_tile = int(tgid.x >> s);
        m_tile = int((tgid.y << s) + (tgid.x & (tile - 1u)));
    }
    const int m0 = m_tile * 128;
    const int n0 = n_tile * 64;
    if (m0 >= M || n0 >= N) return;

    const int m_len = min(128, M - m0);
    const int n_len = min(64, N - n0);
    const int ng32 = K >> 5;
    const int nk64 = ng32 >> 1;

    constexpr uint SMB_STRIDE = 72u; // 64 + 8 bf16 pad = 9 uint4 (144B, odd banks)
    alignas(16) threadgroup bfloat16_t smB[64 * SMB_STRIDE];

    constexpr auto desc = matmul2d_descriptor(
        128,
        64,
        64,
        false,
        true,
        false,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<8>> op;

    const size_t x_bs = (p.x_batch_stride != 0u) ? size_t(p.x_batch_stride) : (size_t(M) * size_t(K));
    const int x_rs = (p.x_row_stride != 0u) ? int(p.x_row_stride) : K;
    device bfloat16_t* x_b = x + size_t(b) * x_bs;
    device bfloat16_t* y_b = y + size_t(b) * size_t(M) * size_t(N);
    const device uchar* w_b = w_raw + size_t(b) * size_t(N) * size_t(K);
    const device uchar* s_b = scales + size_t(b) * size_t(N) * size_t(ng32);

    device bfloat16_t* x_m0 = x_b + size_t(m0) * size_t(x_rs);
    const uint row_b = tid >> 2;    // 0..63
    const uint q_idx = tid & 3u;    // 0..3 -> k_local = q_idx * 16 (group_off = q_idx >> 1)
    const uint grp_off = q_idx >> 1;
    const int gn = n0 + int(row_b);
    const bool valid_n = (gn < N);
    const device uchar* w_row = valid_n ? (w_b + size_t(gn) * size_t(K) + size_t(q_idx) * 16ul) : w_b;
    const device uchar* s_row = valid_n ? (s_b + size_t(gn) * size_t(ng32) + size_t(grp_off)) : s_b;
    const bool al4 = ((reinterpret_cast<ulong>(w_row) & 3ul) == 0ul);
    threadgroup uint4* dst_u4 = (threadgroup uint4*)(smB + row_b * SMB_STRIDE + q_idx * 16u);

    if (m_len == 128 && n_len == 64) {
        auto tAs0 = tensor<device bfloat16_t, extents<int32_t, 64, 128>, tensor_inline>(
            x_m0,
            extents<int32_t, 64, 128>{},
            array<int32_t, 2>({1, x_rs}));
        auto tBs0 = tensor<threadgroup bfloat16_t, extents<int32_t, 64, 64>, tensor_inline>(
            smB,
            extents<int32_t, 64, 64>{},
            array<int32_t, 2>({1, int(SMB_STRIDE)}));
        auto cTs = op.get_destination_cooperative_tensor<decltype(tAs0), decltype(tBs0), float>();
        for (ushort i = 0, cap = ushort(cTs.get_capacity()); i < cap; ++i) {
            if (cTs.is_valid_element(i)) {
                cTs[i] = 0.0f;
            }
        }
        for (int s = 0; s < nk64; ++s) {
            const uint sc = uint(s_row[s * 2]);
            qs_unpack_mxfp8_16_to_sm_code(dst_u4, w_row + size_t(s) * 64ul, sc, true, al4);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            auto tA = tensor<device bfloat16_t, extents<int32_t, 64, 128>, tensor_inline>(
                x_m0 + size_t(s) * 64ul,
                extents<int32_t, 64, 128>{},
                array<int32_t, 2>({1, x_rs}));
            auto tB = tensor<threadgroup bfloat16_t, extents<int32_t, 64, 64>, tensor_inline>(
                smB,
                extents<int32_t, 64, 64>{},
                array<int32_t, 2>({1, int(SMB_STRIDE)}));
            op.run(tA, tB, cTs);

            if (s + 1 < nk64) {
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
        auto dT = op.get_destination_cooperative_tensor<decltype(tAs0), decltype(tBs0), bfloat16_t>();
        for (ushort i = 0, cap = ushort(cTs.get_capacity()); i < cap; ++i) {
            if (cTs.is_valid_element(i)) {
                dT[i] = bfloat16_t(cTs[i]);
            }
        }
        auto tC = tensor<device bfloat16_t, extents<int32_t, 64, 128>, tensor_inline>(
            y_b + size_t(m0) * size_t(N) + size_t(n0),
            extents<int32_t, 64, 128>{},
            array<int32_t, 2>({1, N}));
        dT.store(tC);
        return;
    }

    auto tA0 = tensor<device bfloat16_t, dextents<int32_t, 2>, tensor_inline>(
        x_m0,
        dextents<int32_t, 2>(64, m_len),
        array<int32_t, 2>({1, x_rs}));
    auto tB0 = tensor<threadgroup bfloat16_t, dextents<int32_t, 2>, tensor_inline>(
        smB,
        dextents<int32_t, 2>(64, 64),
        array<int32_t, 2>({1, int(SMB_STRIDE)}));
    auto cT = op.get_destination_cooperative_tensor<decltype(tA0), decltype(tB0), float>();
    for (ushort i = 0, cap = ushort(cT.get_capacity()); i < cap; ++i) {
        if (cT.is_valid_element(i)) {
            cT[i] = 0.0f;
        }
    }

    for (int s = 0; s < nk64; ++s) {
        const uint sc = valid_n ? uint(s_row[s * 2]) : 127u;
        qs_unpack_mxfp8_16_to_sm_code(dst_u4, w_row + size_t(s) * 64ul, sc, valid_n, al4);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto tA = tensor<device bfloat16_t, dextents<int32_t, 2>, tensor_inline>(
            x_m0 + size_t(s) * 64ul,
            dextents<int32_t, 2>(64, m_len),
            array<int32_t, 2>({1, x_rs}));
        auto tB = tensor<threadgroup bfloat16_t, dextents<int32_t, 2>, tensor_inline>(
            smB,
            dextents<int32_t, 2>(64, 64),
            array<int32_t, 2>({1, int(SMB_STRIDE)}));
        op.run(tA, tB, cT);

        if (s + 1 < nk64) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    for (ushort i = 0, cap = ushort(cT.get_capacity()); i < cap; ++i) {
        if (cT.is_valid_element(i)) {
            const auto ids = cT.get_multidimensional_index(i);
            const int col = int(ids[0]);
            const int row = int(ids[1]);
            if (row < m_len && col < n_len) {
                y_b[size_t(m0 + row) * size_t(N) + size_t(n0 + col)] = bfloat16_t(cT[i]);
            }
        }
    }
}

// Shape-optimized BM=128, BN=64, BK=64 (2 MXFP8 groups per NAX op!), 8 simdgroups (256 threads/TG),
// double-buffered TG SRAM `2 * 64 * 72 bf16 = 18 KiB` -> 1 barrier per BK=64 step AND overlapped dequant!
kernel void qs_mxfp8_qmm_nax_128x64_bk64_8sg_db(
    device bfloat16_t* x         [[buffer(0)]],
    const device uchar* w_raw    [[buffer(1)]],
    const device uchar* scales   [[buffer(2)]],
    const device float* gscale   [[buffer(3)]],
    device bfloat16_t* y         [[buffer(4)]],
    constant QsMxfpQmmNaxParams& p [[buffer(5)]],
    uint3 tgid                   [[threadgroup_position_in_grid]],
    uint tid                     [[thread_index_in_threadgroup]]) {
    (void)gscale;
    const int M = int(p.M);
    const int N = int(p.N);
    const int K = int(p.K);
    const uint b = tgid.z;
    if (b >= p.B) return;

    int m_tile = int(tgid.x);
    int n_tile = int(tgid.y);
    if (p.swizzle_log > 0u) {
        const uint s = p.swizzle_log;
        const uint tile = 1u << s;
        n_tile = int(tgid.x >> s);
        m_tile = int((tgid.y << s) + (tgid.x & (tile - 1u)));
    }
    const int m0 = m_tile * 128;
    const int n0 = n_tile * 64;
    if (m0 >= M || n0 >= N) return;

    const int m_len = min(128, M - m0);
    const int n_len = min(64, N - n0);
    const int ng32 = K >> 5;
    const int nk64 = ng32 >> 1;

    constexpr uint SMB_STRIDE = 72u; // 64 + 8 bf16 pad = 9 uint4 (144B, odd banks)
    alignas(16) threadgroup bfloat16_t smB[2][64 * SMB_STRIDE];

    constexpr auto desc = matmul2d_descriptor(
        128,
        64,
        64,
        false,
        true,
        false,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<8>> op;

    const size_t x_bs = (p.x_batch_stride != 0u) ? size_t(p.x_batch_stride) : (size_t(M) * size_t(K));
    const int x_rs = (p.x_row_stride != 0u) ? int(p.x_row_stride) : K;
    device bfloat16_t* x_b = x + size_t(b) * x_bs;
    device bfloat16_t* y_b = y + size_t(b) * size_t(M) * size_t(N);
    const device uchar* w_b = w_raw + size_t(b) * size_t(N) * size_t(K);
    const device uchar* s_b = scales + size_t(b) * size_t(N) * size_t(ng32);

    device bfloat16_t* x_m0 = x_b + size_t(m0) * size_t(x_rs);
    auto tA0 = tensor<device bfloat16_t, dextents<int32_t, 2>, tensor_inline>(
        x_m0,
        dextents<int32_t, 2>(64, m_len),
        array<int32_t, 2>({1, x_rs}));
    auto tB0 = tensor<threadgroup bfloat16_t, dextents<int32_t, 2>, tensor_inline>(
        smB[0],
        dextents<int32_t, 2>(64, 64),
        array<int32_t, 2>({1, int(SMB_STRIDE)}));
    auto cT = op.get_destination_cooperative_tensor<decltype(tA0), decltype(tB0), float>();
    for (ushort i = 0, cap = ushort(cT.get_capacity()); i < cap; ++i) {
        if (cT.is_valid_element(i)) {
            cT[i] = 0.0f;
        }
    }

    const uint row_b = tid >> 2;    // 0..63
    const uint q_idx = tid & 3u;    // 0..3
    const uint grp_off = q_idx >> 1;
    const int gn = n0 + int(row_b);
    const bool valid_n = (gn < N);
    const device uchar* w_row = valid_n ? (w_b + size_t(gn) * size_t(K) + size_t(q_idx) * 16ul) : w_b;
    const device uchar* s_row = valid_n ? (s_b + size_t(gn) * size_t(ng32) + size_t(grp_off)) : s_b;
    const bool al4 = ((reinterpret_cast<ulong>(w_row) & 3ul) == 0ul);

    if (nk64 > 0) {
        {
            threadgroup uint4* dst_u4 = (threadgroup uint4*)(smB[0] + row_b * SMB_STRIDE + q_idx * 16u);
            const uint sc0 = valid_n ? uint(s_row[0]) : 127u;
            qs_unpack_mxfp8_16_to_sm_code(dst_u4, w_row, sc0, valid_n, al4);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (int s = 0; s < nk64; ++s) {
            const int cur_buf = s & 1;
            const int nxt_buf = cur_buf ^ 1;
            const bool has_nxt = (s + 1 < nk64);

            if (has_nxt) {
                threadgroup uint4* dst_u4 = (threadgroup uint4*)(smB[nxt_buf] + row_b * SMB_STRIDE + q_idx * 16u);
                const uint sc_nxt = valid_n ? uint(s_row[(s + 1) * 2]) : 127u;
                qs_unpack_mxfp8_16_to_sm_code(dst_u4, w_row + size_t(s + 1) * 64ul, sc_nxt, valid_n, al4);
            }

            auto tA = tensor<device bfloat16_t, dextents<int32_t, 2>, tensor_inline>(
                x_m0 + size_t(s) * 64ul,
                dextents<int32_t, 2>(64, m_len),
                array<int32_t, 2>({1, x_rs}));
            auto tB = tensor<threadgroup bfloat16_t, dextents<int32_t, 2>, tensor_inline>(
                smB[cur_buf],
                dextents<int32_t, 2>(64, 64),
                array<int32_t, 2>({1, int(SMB_STRIDE)}));
            op.run(tA, tB, cT);

            if (has_nxt) {
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }

    if (m_len == 128 && n_len == 64) {
        auto dT = op.get_destination_cooperative_tensor<decltype(tA0), decltype(tB0), bfloat16_t>();
        for (ushort i = 0, cap = ushort(cT.get_capacity()); i < cap; ++i) {
            if (cT.is_valid_element(i)) {
                dT[i] = bfloat16_t(cT[i]);
            }
        }
        auto tC = tensor<device bfloat16_t, dextents<int32_t, 2>, tensor_inline>(
            y_b + size_t(m0) * size_t(N) + size_t(n0),
            dextents<int32_t, 2>(64, 128),
            array<int32_t, 2>({1, N}));
        dT.store(tC);
    } else {
        for (ushort i = 0, cap = ushort(cT.get_capacity()); i < cap; ++i) {
            if (cT.is_valid_element(i)) {
                const auto ids = cT.get_multidimensional_index(i);
                const int col = int(ids[0]);
                const int row = int(ids[1]);
                if (row < m_len && col < n_len) {
                    y_b[size_t(m0 + row) * size_t(N) + size_t(n0 + col)] = bfloat16_t(cT[i]);
                }
            }
        }
    }
}

// Shape-optimized BM=128, BN=64, BK=64 (2 MXFP8 groups per NAX op!) MXFP8 GEMM.
// Double-buffered TG SRAM `2 * 64 * 72 bf16 = 18 KiB`, 4 simdgroups (128 threads/TG),
// 2x fewer TG barriers and 2x larger MMA step than BK=32!
kernel void qs_mxfp8_qmm_nax_128x64_bk64_db(
    device bfloat16_t* x         [[buffer(0)]],
    const device uchar* w_raw    [[buffer(1)]],
    const device uchar* scales   [[buffer(2)]],
    const device float* gscale   [[buffer(3)]],
    device bfloat16_t* y         [[buffer(4)]],
    constant QsMxfpQmmNaxParams& p [[buffer(5)]],
    uint3 tgid                   [[threadgroup_position_in_grid]],
    uint tid                     [[thread_index_in_threadgroup]]) {
    (void)gscale;
    const int M = int(p.M);
    const int N = int(p.N);
    const int K = int(p.K);
    const uint b = tgid.z;
    if (b >= p.B) return;

    int m_tile = int(tgid.x);
    int n_tile = int(tgid.y);
    if (p.swizzle_log > 0u) {
        const uint s = p.swizzle_log;
        const uint tile = 1u << s;
        n_tile = int(tgid.x >> s);
        m_tile = int((tgid.y << s) + (tgid.x & (tile - 1u)));
    }
    const int m0 = m_tile * 128;
    const int n0 = n_tile * 64;
    if (m0 >= M || n0 >= N) return;

    const int m_len = min(128, M - m0);
    const int n_len = min(64, N - n0);
    const int ng32 = K >> 5;
    const int nk64 = ng32 >> 1;

    constexpr uint SMB_STRIDE = 72u; // 64 + 8 bf16 pad = 9 uint4 (144B, odd banks)
    alignas(16) threadgroup bfloat16_t smB[2][64 * SMB_STRIDE];

    constexpr auto desc = matmul2d_descriptor(
        128,
        64,
        64,
        false,
        true,
        false,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;

    const size_t x_bs = (p.x_batch_stride != 0u) ? size_t(p.x_batch_stride) : (size_t(M) * size_t(K));
    const int x_rs = (p.x_row_stride != 0u) ? int(p.x_row_stride) : K;
    device bfloat16_t* x_b = x + size_t(b) * x_bs;
    device bfloat16_t* y_b = y + size_t(b) * size_t(M) * size_t(N);
    const device uchar* w_b = w_raw + size_t(b) * size_t(N) * size_t(K);
    const device uchar* s_b = scales + size_t(b) * size_t(N) * size_t(ng32);

    device bfloat16_t* x_m0 = x_b + size_t(m0) * size_t(x_rs);
    auto tA0 = tensor<device bfloat16_t, dextents<int32_t, 2>, tensor_inline>(
        x_m0,
        dextents<int32_t, 2>(64, m_len),
        array<int32_t, 2>({1, x_rs}));
    auto tB0 = tensor<threadgroup bfloat16_t, dextents<int32_t, 2>, tensor_inline>(
        smB[0],
        dextents<int32_t, 2>(64, 64),
        array<int32_t, 2>({1, int(SMB_STRIDE)}));
    auto cT = op.get_destination_cooperative_tensor<decltype(tA0), decltype(tB0), float>();
    for (ushort i = 0, cap = ushort(cT.get_capacity()); i < cap; ++i) {
        if (cT.is_valid_element(i)) {
            cT[i] = 0.0f;
        }
    }

    const uint row_b = tid >> 1;    // 0..63
    const uint half_idx = tid & 1u; // 0..1
    const int gn = n0 + int(row_b);
    const bool valid_n = (gn < N);
    const device uchar* w_row = valid_n ? (w_b + size_t(gn) * size_t(K) + size_t(half_idx) * 16ul) : w_b;
    const device uchar* s_row = valid_n ? (s_b + size_t(gn) * size_t(ng32)) : s_b;
    const bool al4 = ((reinterpret_cast<ulong>(w_row) & 3ul) == 0ul);

    if (nk64 > 0) {
        {
            threadgroup uint4* dst0 = (threadgroup uint4*)(smB[0] + row_b * SMB_STRIDE + half_idx * 16u);
            threadgroup uint4* dst1 = (threadgroup uint4*)(smB[0] + row_b * SMB_STRIDE + 32u + half_idx * 16u);
            const uint sc0 = valid_n ? uint(s_row[0]) : 127u;
            const uint sc1 = valid_n ? uint(s_row[1]) : 127u;
            qs_unpack_mxfp8_16_to_sm_code(dst0, w_row, sc0, valid_n, al4);
            qs_unpack_mxfp8_16_to_sm_code(dst1, w_row + 32ul, sc1, valid_n, al4);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (int s = 0; s < nk64; ++s) {
            const int cur_buf = s & 1;
            const int nxt_buf = cur_buf ^ 1;
            const bool has_nxt = (s + 1 < nk64);

            if (has_nxt) {
                const int g_nxt = (s + 1) * 2;
                threadgroup uint4* dst0 = (threadgroup uint4*)(smB[nxt_buf] + row_b * SMB_STRIDE + half_idx * 16u);
                threadgroup uint4* dst1 = (threadgroup uint4*)(smB[nxt_buf] + row_b * SMB_STRIDE + 32u + half_idx * 16u);
                const uint sc0 = valid_n ? uint(s_row[g_nxt]) : 127u;
                const uint sc1 = valid_n ? uint(s_row[g_nxt + 1]) : 127u;
                qs_unpack_mxfp8_16_to_sm_code(dst0, w_row + size_t(g_nxt) * 32ul, sc0, valid_n, al4);
                qs_unpack_mxfp8_16_to_sm_code(dst1, w_row + size_t(g_nxt + 1) * 32ul, sc1, valid_n, al4);
            }

            auto tA = tensor<device bfloat16_t, dextents<int32_t, 2>, tensor_inline>(
                x_m0 + size_t(s) * 64ul,
                dextents<int32_t, 2>(64, m_len),
                array<int32_t, 2>({1, x_rs}));
            auto tB = tensor<threadgroup bfloat16_t, dextents<int32_t, 2>, tensor_inline>(
                smB[cur_buf],
                dextents<int32_t, 2>(64, 64),
                array<int32_t, 2>({1, int(SMB_STRIDE)}));
            op.run(tA, tB, cT);

            if (has_nxt) {
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }

    if (m_len == 128 && n_len == 64) {
        auto dT = op.get_destination_cooperative_tensor<decltype(tA0), decltype(tB0), bfloat16_t>();
        for (ushort i = 0, cap = ushort(cT.get_capacity()); i < cap; ++i) {
            if (cT.is_valid_element(i)) {
                dT[i] = bfloat16_t(cT[i]);
            }
        }
        auto tC = tensor<device bfloat16_t, dextents<int32_t, 2>, tensor_inline>(
            y_b + size_t(m0) * size_t(N) + size_t(n0),
            dextents<int32_t, 2>(64, 128),
            array<int32_t, 2>({1, N}));
        dT.store(tC);
    } else {
        for (ushort i = 0, cap = ushort(cT.get_capacity()); i < cap; ++i) {
            if (cT.is_valid_element(i)) {
                const auto ids = cT.get_multidimensional_index(i);
                const int col = int(ids[0]);
                const int row = int(ids[1]);
                if (row < m_len && col < n_len) {
                    y_b[size_t(m0 + row) * size_t(N) + size_t(n0 + col)] = bfloat16_t(cT[i]);
                }
            }
        }
    }
}

// Shape-optimized BM=64, BN=64, BK=64 (2 MXFP8 groups per barrier!) NAX GEMM.
// Single-buffered TG SRAM `64 * 72 bf16 = 9 KiB` -> 3 TGs/core occupancy and 2x fewer TG barriers.
kernel void qs_mxfp8_qmm_nax_64x64_bk64(
    device bfloat16_t* x         [[buffer(0)]],
    const device uchar* w_raw    [[buffer(1)]],
    const device uchar* scales   [[buffer(2)]],
    const device float* gscale   [[buffer(3)]],
    device bfloat16_t* y         [[buffer(4)]],
    constant QsMxfpQmmNaxParams& p [[buffer(5)]],
    uint3 tgid                   [[threadgroup_position_in_grid]],
    uint tid                     [[thread_index_in_threadgroup]]) {
    (void)gscale;
    const int M = int(p.M);
    const int N = int(p.N);
    const int K = int(p.K);
    const uint b = tgid.z;
    if (b >= p.B) return;

    int m_tile = int(tgid.x);
    int n_tile = int(tgid.y);
    if (p.swizzle_log > 0u) {
        const uint s = p.swizzle_log;
        const uint tile = 1u << s;
        n_tile = int(tgid.x >> s);
        m_tile = int((tgid.y << s) + (tgid.x & (tile - 1u)));
    }
    const int m0 = m_tile * 64;
    const int n0 = n_tile * 64;
    if (m0 >= M || n0 >= N) return;

    const int m_len = min(64, M - m0);
    const int n_len = min(64, N - n0);
    const int ng32 = K >> 5;

    constexpr uint SMB_STRIDE = 72u; // 64 + 8 bf16 pad = 9 uint4 (144B, odd banks)
    alignas(16) threadgroup bfloat16_t smB[64 * SMB_STRIDE];

    constexpr auto desc = matmul2d_descriptor(
        64,
        64,
        32,
        false,
        true,
        false,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;

    const size_t x_bs = (p.x_batch_stride != 0u) ? size_t(p.x_batch_stride) : (size_t(M) * size_t(K));
    const int x_rs = (p.x_row_stride != 0u) ? int(p.x_row_stride) : K;
    device bfloat16_t* x_b = x + size_t(b) * x_bs;
    device bfloat16_t* y_b = y + size_t(b) * size_t(M) * size_t(N);
    const device uchar* w_b = w_raw + size_t(b) * size_t(N) * size_t(K);
    const device uchar* s_b = scales + size_t(b) * size_t(N) * size_t(ng32);

    device bfloat16_t* x_m0 = x_b + size_t(m0) * size_t(x_rs);
    auto tA0 = tensor<device bfloat16_t, dextents<int32_t, 2>, tensor_inline>(
        x_m0,
        dextents<int32_t, 2>(32, m_len),
        array<int32_t, 2>({1, x_rs}));
    auto tB0 = tensor<threadgroup bfloat16_t, dextents<int32_t, 2>, tensor_inline>(
        smB,
        dextents<int32_t, 2>(32, 64),
        array<int32_t, 2>({1, int(SMB_STRIDE)}));
    auto cT = op.get_destination_cooperative_tensor<decltype(tA0), decltype(tB0), float>();
    for (ushort i = 0, cap = ushort(cT.get_capacity()); i < cap; ++i) {
        if (cT.is_valid_element(i)) {
            cT[i] = 0.0f;
        }
    }

    const uint row_b = tid >> 1;    // 0..63
    const uint half_idx = tid & 1u; // 0..1
    const int gn = n0 + int(row_b);
    const bool valid_n = (gn < N);
    const device uchar* w_row = valid_n ? (w_b + size_t(gn) * size_t(K) + size_t(half_idx) * 16ul) : w_b;
    const device uchar* s_row = valid_n ? (s_b + size_t(gn) * size_t(ng32)) : s_b;
    const bool al4 = ((reinterpret_cast<ulong>(w_row) & 3ul) == 0ul);

    for (int g = 0; g < ng32; g += 2) {
        const bool has_g1 = (g + 1 < ng32);
        {
            threadgroup uint4* dst0 = (threadgroup uint4*)(smB + row_b * SMB_STRIDE + half_idx * 16u);
            const uint sc0 = valid_n ? uint(s_row[g]) : 127u;
            qs_unpack_mxfp8_16_to_sm_code(dst0, w_row + size_t(g) * 32ul, sc0, valid_n, al4);
        }
        if (has_g1) {
            threadgroup uint4* dst1 = (threadgroup uint4*)(smB + row_b * SMB_STRIDE + 32u + half_idx * 16u);
            const uint sc1 = valid_n ? uint(s_row[g + 1]) : 127u;
            qs_unpack_mxfp8_16_to_sm_code(dst1, w_row + size_t(g + 1) * 32ul, sc1, valid_n, al4);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        {
            auto tA = tensor<device bfloat16_t, dextents<int32_t, 2>, tensor_inline>(
                x_m0 + size_t(g) * 32ul,
                dextents<int32_t, 2>(32, m_len),
                array<int32_t, 2>({1, x_rs}));
            auto tB = tensor<threadgroup bfloat16_t, dextents<int32_t, 2>, tensor_inline>(
                smB,
                dextents<int32_t, 2>(32, 64),
                array<int32_t, 2>({1, int(SMB_STRIDE)}));
            op.run(tA, tB, cT);
        }
        if (has_g1) {
            auto tA = tensor<device bfloat16_t, dextents<int32_t, 2>, tensor_inline>(
                x_m0 + size_t(g + 1) * 32ul,
                dextents<int32_t, 2>(32, m_len),
                array<int32_t, 2>({1, x_rs}));
            auto tB = tensor<threadgroup bfloat16_t, dextents<int32_t, 2>, tensor_inline>(
                smB + 32,
                dextents<int32_t, 2>(32, 64),
                array<int32_t, 2>({1, int(SMB_STRIDE)}));
            op.run(tA, tB, cT);
        }
        if (g + 2 < ng32) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    if (m_len == 64 && n_len == 64) {
        auto dT = op.get_destination_cooperative_tensor<decltype(tA0), decltype(tB0), bfloat16_t>();
        for (ushort i = 0, cap = ushort(cT.get_capacity()); i < cap; ++i) {
            if (cT.is_valid_element(i)) {
                dT[i] = bfloat16_t(cT[i]);
            }
        }
        auto tC = tensor<device bfloat16_t, dextents<int32_t, 2>, tensor_inline>(
            y_b + size_t(m0) * size_t(N) + size_t(n0),
            dextents<int32_t, 2>(64, 64),
            array<int32_t, 2>({1, N}));
        dT.store(tC);
    } else {
        for (ushort i = 0, cap = ushort(cT.get_capacity()); i < cap; ++i) {
            if (cT.is_valid_element(i)) {
                const auto ids = cT.get_multidimensional_index(i);
                const int col = int(ids[0]);
                const int row = int(ids[1]);
                if (row < m_len && col < n_len) {
                    y_b[size_t(m0 + row) * size_t(N) + size_t(n0 + col)] = bfloat16_t(cT[i]);
                }
            }
        }
    }
}

kernel void qs_mxfp8_qmm_nax_64x128(
    device bfloat16_t* x         [[buffer(0)]],
    const device uchar* w_raw    [[buffer(1)]],
    const device uchar* scales   [[buffer(2)]],
    const device float* gscale   [[buffer(3)]],
    device bfloat16_t* y         [[buffer(4)]],
    constant QsMxfpQmmNaxParams& p [[buffer(5)]],
    uint3 tgid                   [[threadgroup_position_in_grid]],
    uint tid                     [[thread_index_in_threadgroup]]) {
    (void)gscale;
    alignas(16) threadgroup bfloat16_t smB0[128 * 40];
    alignas(16) threadgroup bfloat16_t smB1[128 * 40];
    qs_mxfp8_qmm_nax_bn128_impl<64>(x, w_raw, scales, y, p, smB0, smB1, tgid, tid);
}

kernel void qs_mxfp8_qmm_nax_128x128(
    device bfloat16_t* x         [[buffer(0)]],
    const device uchar* w_raw    [[buffer(1)]],
    const device uchar* scales   [[buffer(2)]],
    const device float* gscale   [[buffer(3)]],
    device bfloat16_t* y         [[buffer(4)]],
    constant QsMxfpQmmNaxParams& p [[buffer(5)]],
    uint3 tgid                   [[threadgroup_position_in_grid]],
    uint tid                     [[thread_index_in_threadgroup]]) {
    (void)gscale;
    alignas(16) threadgroup bfloat16_t smB0[128 * 40];
    alignas(16) threadgroup bfloat16_t smB1[128 * 40];
    qs_mxfp8_qmm_nax_bn128_impl<128>(x, w_raw, scales, y, p, smB0, smB1, tgid, tid);
}

// MXFP4 NAX Tiled GEMM (`qs_mxfp4_qmm_nax`):
// Y[B, M, N] = X[B, M, K] @ dequant(W[B, N, K/2], scales[B, N, K/32])^T
// Tile: BM = 64, BN = 64, BK = 32 (exact 1 MXFP4 group per step), 4 simdgroups (128 threads/TG).
kernel void qs_mxfp4_qmm_nax(
    device bfloat16_t* x         [[buffer(0)]],
    const device uchar* w_raw    [[buffer(1)]],
    const device uchar* scales   [[buffer(2)]],
    const device float* gscale   [[buffer(3)]],
    device bfloat16_t* y         [[buffer(4)]],
    constant QsMxfpQmmNaxParams& p [[buffer(5)]],
    uint3 tgid                   [[threadgroup_position_in_grid]],
    uint tid                     [[thread_index_in_threadgroup]]) {
    (void)gscale;
    const int M = int(p.M);
    const int N = int(p.N);
    const int K = int(p.K);
    const uint b = tgid.z;
    if (b >= p.B) return;

    int m_tile = int(tgid.x);
    int n_tile = int(tgid.y);
    if (p.swizzle_log > 0u) {
        const uint s = p.swizzle_log;
        const uint tile = 1u << s;
        n_tile = int(tgid.x >> s);
        m_tile = int((tgid.y << s) + (tgid.x & (tile - 1u)));
    }
    const int m0 = m_tile * 64;
    const int n0 = n_tile * 64;
    if (m0 >= M || n0 >= N) return;

    const int m_len = min(64, M - m0);
    const int n_len = min(64, N - n0);
    const int ng32 = K >> 5;
    const int k_bytes = K >> 1;

    constexpr uint SMB_STRIDE = 40u;
    alignas(16) threadgroup bfloat16_t smB[2][64 * SMB_STRIDE];

    constexpr auto desc = matmul2d_descriptor(
        64,
        64,
        32,
        false,
        true,
        false,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;

    const size_t x_bs = (p.x_batch_stride != 0u) ? size_t(p.x_batch_stride) : (size_t(M) * size_t(K));
    const int x_rs = (p.x_row_stride != 0u) ? int(p.x_row_stride) : K;
    device bfloat16_t* x_b = x + size_t(b) * x_bs;
    device bfloat16_t* y_b = y + size_t(b) * size_t(M) * size_t(N);
    const device uchar* w_b = w_raw + size_t(b) * size_t(N) * size_t(k_bytes);
    const device uchar* s_b = scales + size_t(b) * size_t(N) * size_t(ng32);

    device bfloat16_t* x_m0 = x_b + size_t(m0) * size_t(x_rs);
    auto tA0 = tensor<device bfloat16_t, dextents<int32_t, 2>, tensor_inline>(
        x_m0,
        dextents<int32_t, 2>(32, m_len),
        array<int32_t, 2>({1, x_rs}));
    auto tB0 = tensor<threadgroup bfloat16_t, dextents<int32_t, 2>, tensor_inline>(
        smB[0],
        dextents<int32_t, 2>(32, 64),
        array<int32_t, 2>({1, int(SMB_STRIDE)}));
    auto cT = op.get_destination_cooperative_tensor<decltype(tA0), decltype(tB0), float>();
    for (ushort i = 0, cap = ushort(cT.get_capacity()); i < cap; ++i) {
        if (cT.is_valid_element(i)) {
            cT[i] = 0.0f;
        }
    }

    const uint row_b = tid >> 1;    // 0..63
    const uint half_idx = tid & 1u; // 0..1 (16 nibbles = 8 bytes)
    const int gn = n0 + int(row_b);
    const bool valid_n = (gn < N);
    const device uchar* w_row = valid_n ? (w_b + size_t(gn) * size_t(k_bytes) + size_t(half_idx) * 8ul) : w_b;
    const device uchar* s_row = valid_n ? (s_b + size_t(gn) * size_t(ng32)) : s_b;
    const bool al4 = ((reinterpret_cast<ulong>(w_row) & 3ul) == 0ul);

    if (ng32 > 0) {
        {
            threadgroup uint4* dst_u4 = (threadgroup uint4*)(smB[0] + row_b * SMB_STRIDE + half_idx * 16u);
            const float sc0 = valid_n ? qs_e8m0_to_float(uint(s_row[0])) : 0.0f;
            qs_unpack_fp4_16_to_sm(dst_u4, w_row, sc0, valid_n, al4);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (int g = 0; g < ng32; ++g) {
            const int cur_buf = g & 1;
            const int nxt_buf = cur_buf ^ 1;
            const bool has_nxt = (g + 1 < ng32);

            if (has_nxt) {
                threadgroup uint4* dst_u4 = (threadgroup uint4*)(smB[nxt_buf] + row_b * SMB_STRIDE + half_idx * 16u);
                const float sc_nxt = valid_n ? qs_e8m0_to_float(uint(s_row[g + 1])) : 0.0f;
                qs_unpack_fp4_16_to_sm(dst_u4, w_row + size_t(g + 1) * 16ul, sc_nxt, valid_n, al4);
            }

            auto tA = tensor<device bfloat16_t, dextents<int32_t, 2>, tensor_inline>(
                x_m0 + size_t(g) * 32ul,
                dextents<int32_t, 2>(32, m_len),
                array<int32_t, 2>({1, x_rs}));
            auto tB = tensor<threadgroup bfloat16_t, dextents<int32_t, 2>, tensor_inline>(
                smB[cur_buf],
                dextents<int32_t, 2>(32, 64),
                array<int32_t, 2>({1, int(SMB_STRIDE)}));
            op.run(tA, tB, cT);

            if (has_nxt) {
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }

    if (m_len == 64 && n_len == 64) {
        auto dT = op.get_destination_cooperative_tensor<decltype(tA0), decltype(tB0), bfloat16_t>();
        for (ushort i = 0, cap = ushort(cT.get_capacity()); i < cap; ++i) {
            if (cT.is_valid_element(i)) {
                dT[i] = bfloat16_t(cT[i]);
            }
        }
        auto tC = tensor<device bfloat16_t, dextents<int32_t, 2>, tensor_inline>(
            y_b + size_t(m0) * size_t(N) + size_t(n0),
            dextents<int32_t, 2>(64, 64),
            array<int32_t, 2>({1, N}));
        dT.store(tC);
    } else {
        for (ushort i = 0, cap = ushort(cT.get_capacity()); i < cap; ++i) {
            if (cT.is_valid_element(i)) {
                const auto ids = cT.get_multidimensional_index(i);
                const int col = int(ids[0]);
                const int row = int(ids[1]);
                if (row < m_len && col < n_len) {
                    y_b[size_t(m0 + row) * size_t(N) + size_t(n0 + col)] = bfloat16_t(cT[i]);
                }
            }
        }
    }
}

// NVFP4 NAX Tiled GEMM (`qs_nvfp4_qmm_nax`):
// Y[B, M, N] = X[B, M, K] @ dequant(W[B, N, K/2], scales_e4m3[B, N, K/16])^T
// Handles both K % 32 == 0 and K % 32 == 16 cleanly.
kernel void qs_nvfp4_qmm_nax(
    device bfloat16_t* x         [[buffer(0)]],
    const device uchar* w_raw    [[buffer(1)]],
    const device uchar* scales   [[buffer(2)]],
    const device float* gscale   [[buffer(3)]],
    device bfloat16_t* y         [[buffer(4)]],
    constant QsMxfpQmmNaxParams& p [[buffer(5)]],
    uint3 tgid                   [[threadgroup_position_in_grid]],
    uint tid                     [[thread_index_in_threadgroup]]) {
    const int M = int(p.M);
    const int N = int(p.N);
    const int K = int(p.K);
    const uint b = tgid.z;
    if (b >= p.B) return;

    int m_tile = int(tgid.x);
    int n_tile = int(tgid.y);
    if (p.swizzle_log > 0u) {
        const uint s = p.swizzle_log;
        const uint tile = 1u << s;
        n_tile = int(tgid.x >> s);
        m_tile = int((tgid.y << s) + (tgid.x & (tile - 1u)));
    }
    const int m0 = m_tile * 64;
    const int n0 = n_tile * 64;
    if (m0 >= M || n0 >= N) return;

    const int m_len = min(64, M - m0);
    const int n_len = min(64, N - n0);
    const int ng16 = K >> 4;
    const int k_steps = (K + 31) >> 5;
    const int k_bytes = K >> 1;
    const float gsc = (p.has_global_scale != 0u) ? (gscale[0] / (448.0f * 6.0f)) : 1.0f;

    constexpr uint SMB_STRIDE = 40u;
    alignas(16) threadgroup bfloat16_t smB[2][64 * SMB_STRIDE];

    constexpr auto desc = matmul2d_descriptor(
        64,
        64,
        32,
        false,
        true,
        false,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;

    const size_t x_bs = (p.x_batch_stride != 0u) ? size_t(p.x_batch_stride) : (size_t(M) * size_t(K));
    const int x_rs = (p.x_row_stride != 0u) ? int(p.x_row_stride) : K;
    device bfloat16_t* x_b = x + size_t(b) * x_bs;
    device bfloat16_t* y_b = y + size_t(b) * size_t(M) * size_t(N);
    const device uchar* w_b = w_raw + size_t(b) * size_t(N) * size_t(k_bytes);
    const device uchar* s_b = scales + size_t(b) * size_t(N) * size_t(ng16);

    device bfloat16_t* x_m0 = x_b + size_t(m0) * size_t(x_rs);
    const int k0_init = min(32, K);
    auto tA0 = tensor<device bfloat16_t, dextents<int32_t, 2>, tensor_inline>(
        x_m0,
        dextents<int32_t, 2>(k0_init, m_len),
        array<int32_t, 2>({1, x_rs}));
    auto tB0 = tensor<threadgroup bfloat16_t, dextents<int32_t, 2>, tensor_inline>(
        smB[0],
        dextents<int32_t, 2>(k0_init, 64),
        array<int32_t, 2>({1, int(SMB_STRIDE)}));
    auto cT = op.get_destination_cooperative_tensor<decltype(tA0), decltype(tB0), float>();
    for (ushort i = 0, cap = ushort(cT.get_capacity()); i < cap; ++i) {
        if (cT.is_valid_element(i)) {
            cT[i] = 0.0f;
        }
    }

    const uint row_b = tid >> 1;    // 0..63
    const uint half_idx = tid & 1u; // 0..1 (1 NVFP4 group of 16 per thread)
    const int gn = n0 + int(row_b);
    const bool valid_n = (gn < N);
    const device uchar* w_row = valid_n ? (w_b + size_t(gn) * size_t(k_bytes)) : w_b;
    const device uchar* s_row = valid_n ? (s_b + size_t(gn) * size_t(ng16)) : s_b;
    const bool al4 = ((reinterpret_cast<ulong>(w_row) & 3ul) == 0ul);

    if (k_steps > 0) {
        {
            const int g16 = int(half_idx);
            const bool valid = valid_n && (g16 < ng16);
            threadgroup uint4* dst_u4 = (threadgroup uint4*)(smB[0] + row_b * SMB_STRIDE + half_idx * 16u);
            const float sc0 = valid ? (qs_e4m3_to_float(uint(s_row[g16])) * gsc) : 0.0f;
            qs_unpack_fp4_16_to_sm(dst_u4, w_row + size_t(g16) * 8ul, sc0, valid, al4);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (int ks = 0; ks < k_steps; ++ks) {
            const int cur_buf = ks & 1;
            const int nxt_buf = cur_buf ^ 1;
            const bool has_nxt = (ks + 1 < k_steps);

            if (has_nxt) {
                const int g16 = (ks + 1) * 2 + int(half_idx);
                const bool valid = valid_n && (g16 < ng16);
                threadgroup uint4* dst_u4 = (threadgroup uint4*)(smB[nxt_buf] + row_b * SMB_STRIDE + half_idx * 16u);
                const float sc_nxt = valid ? (qs_e4m3_to_float(uint(s_row[g16])) * gsc) : 0.0f;
                qs_unpack_fp4_16_to_sm(dst_u4, w_row + size_t(g16) * 8ul, sc_nxt, valid, al4);
            }

            const int k0 = ks * 32;
            const int k_len = min(32, K - k0);
            auto tA = tensor<device bfloat16_t, dextents<int32_t, 2>, tensor_inline>(
                x_m0 + size_t(k0),
                dextents<int32_t, 2>(k_len, m_len),
                array<int32_t, 2>({1, x_rs}));
            auto tB = tensor<threadgroup bfloat16_t, dextents<int32_t, 2>, tensor_inline>(
                smB[cur_buf],
                dextents<int32_t, 2>(k_len, 64),
                array<int32_t, 2>({1, int(SMB_STRIDE)}));
            op.run(tA, tB, cT);

            if (has_nxt) {
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }

    if (m_len == 64 && n_len == 64) {
        auto dT = op.get_destination_cooperative_tensor<decltype(tA0), decltype(tB0), bfloat16_t>();
        for (ushort i = 0, cap = ushort(cT.get_capacity()); i < cap; ++i) {
            if (cT.is_valid_element(i)) {
                dT[i] = bfloat16_t(cT[i]);
            }
        }
        auto tC = tensor<device bfloat16_t, dextents<int32_t, 2>, tensor_inline>(
            y_b + size_t(m0) * size_t(N) + size_t(n0),
            dextents<int32_t, 2>(64, 64),
            array<int32_t, 2>({1, N}));
        dT.store(tC);
    } else {
        for (ushort i = 0, cap = ushort(cT.get_capacity()); i < cap; ++i) {
            if (cT.is_valid_element(i)) {
                const auto ids = cT.get_multidimensional_index(i);
                const int col = int(ids[0]);
                const int row = int(ids[1]);
                if (row < m_len && col < n_len) {
                    y_b[size_t(m0 + row) * size_t(N) + size_t(n0 + col)] = bfloat16_t(cT[i]);
                }
            }
        }
    }
}

// ============================================================================
// 7. Hand-Written Metal 4.0 NAX Widening NT GEMM (`qs_gemm_nt_widen*`)
//    y f32 [M, N] = a [M, K] @ b [N, K]^T
//    Supports bf16/f16/f32 inputs (same-dtype direct NAX + mixed-dtype TG widen),
//    f32 output, optional `kblk` blocked K-reduction when `kblk > 0`.
//    100% deterministic, zero vendored MLX steel code, zero float atomics.
// ============================================================================

template <typename T>
inline void qs_gemm_nt_widen_same_impl(
    device T* a,
    device T* b,
    device float* y,
    constant QsGemmNtWidenParams& p,
    uint2 tgid,
    uint tid) {
    const int M = int(p.M);
    const int N = int(p.N);
    const int K = int(p.K);
    int m_tile = int(tgid.x);
    int n_tile = int(tgid.y);
    if (p.swizzle_log > 0u) {
        const uint s = p.swizzle_log;
        const uint tile = 1u << s;
        n_tile = int(tgid.x >> s);
        m_tile = int((tgid.y << s) + (tgid.x & (tile - 1u)));
    }
    const int m0 = m_tile * 64;
    const int n0 = n_tile * 64;
    if (m0 >= M || n0 >= N) return;

    const int m_len = min(64, M - m0);
    const int n_len = min(64, N - n0);

    if (K == 0) {
        for (int idx = int(tid); idx < m_len * n_len; idx += 128) {
            const int r = idx / n_len;
            const int c = idx - r * n_len;
            y[size_t(m0 + r) * size_t(N) + size_t(n0 + c)] = 0.0f;
        }
        return;
    }

    // Use fixed SK=32 multiply_accumulate loop so K-reduction order matches MLX's
    // 16x32x16 NAX MMA schedule (0-ULP bit-exact for both single and kblk-blocked sums).
    constexpr auto desc32 = matmul2d_descriptor(
        64,
        64,
        32,
        false,
        true,
        false,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc32, execution_simdgroups<4>> op32;

    constexpr auto desc_tail = matmul2d_descriptor(
        64,
        64,
        static_cast<int>(dynamic_extent),
        false,
        true,
        false,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc_tail, execution_simdgroups<4>> op_tail;

    auto tA0 = tensor<device T, dextents<int32_t, 2>, tensor_inline>(
        a + size_t(m0) * size_t(K),
        dextents<int32_t, 2>(32, m_len),
        array<int32_t, 2>({1, K}));
    auto tB0 = tensor<device T, dextents<int32_t, 2>, tensor_inline>(
        b + size_t(n0) * size_t(K),
        dextents<int32_t, 2>(32, n_len),
        array<int32_t, 2>({1, K}));

    auto cT = op32.get_destination_cooperative_tensor<decltype(tA0), decltype(tB0), float>();
    for (ushort i = 0, cap = ushort(cT.get_capacity()); i < cap; ++i) {
        if (cT.is_valid_element(i)) {
            cT[i] = 0.0f;
        }
    }

    if (p.kblk == 0u || p.kblk >= uint(K)) {
        const int k_aligned = K & ~31;
        for (int k = 0; k < k_aligned; k += 32) {
            auto tA = tensor<device T, dextents<int32_t, 2>, tensor_inline>(
                a + size_t(m0) * size_t(K) + size_t(k),
                dextents<int32_t, 2>(32, m_len),
                array<int32_t, 2>({1, K}));
            auto tB = tensor<device T, dextents<int32_t, 2>, tensor_inline>(
                b + size_t(n0) * size_t(K) + size_t(k),
                dextents<int32_t, 2>(32, n_len),
                array<int32_t, 2>({1, K}));
            op32.run(tA, tB, cT);
        }
        if (k_aligned < K) {
            const int rem = K - k_aligned;
            auto tA = tensor<device T, dextents<int32_t, 2>, tensor_inline>(
                a + size_t(m0) * size_t(K) + size_t(k_aligned),
                dextents<int32_t, 2>(rem, m_len),
                array<int32_t, 2>({1, K}));
            auto tB = tensor<device T, dextents<int32_t, 2>, tensor_inline>(
                b + size_t(n0) * size_t(K) + size_t(k_aligned),
                dextents<int32_t, 2>(rem, n_len),
                array<int32_t, 2>({1, K}));
            op_tail.run(tA, tB, cT);
        }
    } else {
        auto blkT = op32.get_destination_cooperative_tensor<decltype(tA0), decltype(tB0), float>();
        const int step = int(p.kblk);
        const int n_full = K / step;
        for (int bi = 0; bi < n_full; ++bi) {
            const int kb = bi * step;
            for (ushort i = 0, cap = ushort(blkT.get_capacity()); i < cap; ++i) {
                if (blkT.is_valid_element(i)) {
                    blkT[i] = 0.0f;
                }
            }
            const int b_aligned = step & ~31;
            for (int kk = 0; kk < b_aligned; kk += 32) {
                auto tA = tensor<device T, dextents<int32_t, 2>, tensor_inline>(
                    a + size_t(m0) * size_t(K) + size_t(kb + kk),
                    dextents<int32_t, 2>(32, m_len),
                    array<int32_t, 2>({1, K}));
                auto tB = tensor<device T, dextents<int32_t, 2>, tensor_inline>(
                    b + size_t(n0) * size_t(K) + size_t(kb + kk),
                    dextents<int32_t, 2>(32, n_len),
                    array<int32_t, 2>({1, K}));
                op32.run(tA, tB, blkT);
            }
            if (b_aligned < step) {
                const int rem = step - b_aligned;
                auto tA = tensor<device T, dextents<int32_t, 2>, tensor_inline>(
                    a + size_t(m0) * size_t(K) + size_t(kb + b_aligned),
                    dextents<int32_t, 2>(rem, m_len),
                    array<int32_t, 2>({1, K}));
                auto tB = tensor<device T, dextents<int32_t, 2>, tensor_inline>(
                    b + size_t(n0) * size_t(K) + size_t(kb + b_aligned),
                    dextents<int32_t, 2>(rem, n_len),
                    array<int32_t, 2>({1, K}));
                op_tail.run(tA, tB, blkT);
            }
            for (ushort i = 0, cap = ushort(cT.get_capacity()); i < cap; ++i) {
                if (cT.is_valid_element(i)) {
                    cT[i] += blkT[i];
                }
            }
        }
        const int tail_k0 = n_full * step;
        if (tail_k0 < K) {
            for (ushort i = 0, cap = ushort(blkT.get_capacity()); i < cap; ++i) {
                if (blkT.is_valid_element(i)) blkT[i] = 0.0f;
            }
            const int rem_total = K - tail_k0;
            const int rem_aligned = rem_total & ~31;
            for (int kk = 0; kk < rem_aligned; kk += 32) {
                auto tA = tensor<device T, dextents<int32_t, 2>, tensor_inline>(
                    a + size_t(m0) * size_t(K) + size_t(tail_k0 + kk),
                    dextents<int32_t, 2>(32, m_len),
                    array<int32_t, 2>({1, K}));
                auto tB = tensor<device T, dextents<int32_t, 2>, tensor_inline>(
                    b + size_t(n0) * size_t(K) + size_t(tail_k0 + kk),
                    dextents<int32_t, 2>(32, n_len),
                    array<int32_t, 2>({1, K}));
                op32.run(tA, tB, blkT);
            }
            if (rem_aligned < rem_total) {
                const int rem = rem_total - rem_aligned;
                auto tA = tensor<device T, dextents<int32_t, 2>, tensor_inline>(
                    a + size_t(m0) * size_t(K) + size_t(tail_k0 + rem_aligned),
                    dextents<int32_t, 2>(rem, m_len),
                    array<int32_t, 2>({1, K}));
                auto tB = tensor<device T, dextents<int32_t, 2>, tensor_inline>(
                    b + size_t(n0) * size_t(K) + size_t(tail_k0 + rem_aligned),
                    dextents<int32_t, 2>(rem, n_len),
                    array<int32_t, 2>({1, K}));
                op_tail.run(tA, tB, blkT);
            }
            for (ushort i = 0, cap = ushort(cT.get_capacity()); i < cap; ++i) {
                if (cT.is_valid_element(i)) {
                    cT[i] += blkT[i];
                }
            }
        }
    }

    if (m_len == 64 && n_len == 64) {
        auto tC = tensor<device float, dextents<int32_t, 2>, tensor_inline>(
            y + size_t(m0) * size_t(N) + size_t(n0),
            dextents<int32_t, 2>(64, 64),
            array<int32_t, 2>({1, N}));
        cT.store(tC);
    } else {
        for (ushort i = 0, cap = ushort(cT.get_capacity()); i < cap; ++i) {
            if (cT.is_valid_element(i)) {
                const auto ids = cT.get_multidimensional_index(i);
                const int col = int(ids[0]);
                const int row = int(ids[1]);
                if (row < m_len && col < n_len) {
                    y[size_t(m0 + row) * size_t(N) + size_t(n0 + col)] = cT[i];
                }
            }
        }
    }
}

// Primary BF16 -> F32 NAX widening NT GEMM (`qs_gemm_nt_widen`).
kernel void qs_gemm_nt_widen(
    device bfloat16_t* a            [[buffer(0)]],
    device bfloat16_t* b            [[buffer(1)]],
    device float* y                 [[buffer(2)]],
    constant QsGemmNtWidenParams& p [[buffer(3)]],
    uint2 tgid                      [[threadgroup_position_in_grid]],
    uint tid                        [[thread_index_in_threadgroup]]) {
    qs_gemm_nt_widen_same_impl<bfloat16_t>(a, b, y, p, tgid, tid);
}

// F16 -> F32 NAX widening NT GEMM (`qs_gemm_nt_widen_f16`).
kernel void qs_gemm_nt_widen_f16(
    device half* a                  [[buffer(0)]],
    device half* b                  [[buffer(1)]],
    device float* y                 [[buffer(2)]],
    constant QsGemmNtWidenParams& p [[buffer(3)]],
    uint2 tgid                      [[threadgroup_position_in_grid]],
    uint tid                        [[thread_index_in_threadgroup]]) {
    qs_gemm_nt_widen_same_impl<half>(a, b, y, p, tgid, tid);
}

// F32 -> F32 NAX NT GEMM (`qs_gemm_nt_widen_f32`).
kernel void qs_gemm_nt_widen_f32(
    device float* a                 [[buffer(0)]],
    device float* b                 [[buffer(1)]],
    device float* y                 [[buffer(2)]],
    constant QsGemmNtWidenParams& p [[buffer(3)]],
    uint2 tgid                      [[threadgroup_position_in_grid]],
    uint tid                        [[thread_index_in_threadgroup]]) {
    qs_gemm_nt_widen_same_impl<float>(a, b, y, p, tgid, tid);
}

// Mixed-dtype (e.g. bf16 x f16, bf16 x f32, f16 x f32) -> F32 NAX widening NT GEMM.
// Cooperatively widens BM=64 x BK=32 and BN=64 x BK=32 tiles into padded threadgroup float SRAM
// (18 KiB total, stride 36 floats = 9 x 16B -> zero bank conflicts) and executes NAX matmul2d.
kernel void qs_gemm_nt_widen_mixed(
    const device uchar* a_raw       [[buffer(0)]],
    const device uchar* b_raw       [[buffer(1)]],
    device float* y                 [[buffer(2)]],
    constant QsGemmNtWidenParams& p [[buffer(3)]],
    uint2 tgid                      [[threadgroup_position_in_grid]],
    uint tid                        [[thread_index_in_threadgroup]]) {
    const int M = int(p.M);
    const int N = int(p.N);
    const int K = int(p.K);
    int m_tile = int(tgid.x);
    int n_tile = int(tgid.y);
    if (p.swizzle_log > 0u) {
        const uint s = p.swizzle_log;
        const uint tile = 1u << s;
        n_tile = int(tgid.x >> s);
        m_tile = int((tgid.y << s) + (tgid.x & (tile - 1u)));
    }
    const int m0 = m_tile * 64;
    const int n0 = n_tile * 64;
    if (m0 >= M || n0 >= N) return;

    const int m_len = min(64, M - m0);
    const int n_len = min(64, N - n0);

    if (K == 0) {
        for (int idx = int(tid); idx < m_len * n_len; idx += 128) {
            const int r = idx / n_len;
            const int c = idx - r * n_len;
            y[size_t(m0 + r) * size_t(N) + size_t(n0 + c)] = 0.0f;
        }
        return;
    }

    constexpr uint SM_STRIDE = 36u; // 32 + 4 float pad = 144B = 9 x 16B
    alignas(16) threadgroup float smA[64 * SM_STRIDE];
    alignas(16) threadgroup float smB[64 * SM_STRIDE];

    constexpr auto desc = matmul2d_descriptor(
        64,
        64,
        32,
        false,
        true,
        false,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;

    auto tA = tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>(
        smA,
        dextents<int32_t, 2>(32, 64),
        array<int32_t, 2>({1, int(SM_STRIDE)}));
    auto tB = tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>(
        smB,
        dextents<int32_t, 2>(32, 64),
        array<int32_t, 2>({1, int(SM_STRIDE)}));

    auto cT = op.get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();
    for (ushort i = 0, cap = ushort(cT.get_capacity()); i < cap; ++i) {
        if (cT.is_valid_element(i)) {
            cT[i] = 0.0f;
        }
    }

    const uint row_idx = tid >> 1;    // 0..63
    const uint half_idx = tid & 1u;   // 0..1
    const uint col_base = half_idx * 16u;
    const int gm = m0 + int(row_idx);
    const int gn = n0 + int(row_idx);
    const bool valid_m = (gm < M);
    const bool valid_n = (gn < N);
    const size_t a_row_off = valid_m ? (size_t(gm) * size_t(K)) : 0ul;
    const size_t b_row_off = valid_n ? (size_t(gn) * size_t(K)) : 0ul;

    const int step = (p.kblk == 0u || p.kblk >= uint(K)) ? K : int(p.kblk);
    const bool use_blk = (step < K);
    auto blkT = op.get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();

    for (int kb = 0; kb < K; kb += step) {
        const int kb_end = min(K, kb + step);
        if (use_blk) {
            for (ushort i = 0, cap = ushort(blkT.get_capacity()); i < cap; ++i) {
                if (blkT.is_valid_element(i)) {
                    blkT[i] = 0.0f;
                }
            }
        }
        for (int k0 = kb; k0 < kb_end; k0 += 32) {
            threadgroup float* dstA = smA + row_idx * SM_STRIDE + col_base;
            threadgroup float* dstB = smB + row_idx * SM_STRIDE + col_base;
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 16u; ++j) {
                const int gk = k0 + int(col_base + j);
                const bool vk = (gk < kb_end);
                dstA[j] = (valid_m && vk) ? qs_load_f(a_raw, a_row_off + size_t(gk), p.a_dtype) : 0.0f;
                dstB[j] = (valid_n && vk) ? qs_load_f(b_raw, b_row_off + size_t(gk), p.b_dtype) : 0.0f;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (use_blk) {
                op.run(tA, tB, blkT);
            } else {
                op.run(tA, tB, cT);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (use_blk) {
            for (ushort i = 0, cap = ushort(cT.get_capacity()); i < cap; ++i) {
                if (cT.is_valid_element(i)) {
                    cT[i] += blkT[i];
                }
            }
        }
    }

    if (m_len == 64 && n_len == 64) {
        auto tC = tensor<device float, dextents<int32_t, 2>, tensor_inline>(
            y + size_t(m0) * size_t(N) + size_t(n0),
            dextents<int32_t, 2>(64, 64),
            array<int32_t, 2>({1, N}));
        cT.store(tC);
    } else {
        for (ushort i = 0, cap = ushort(cT.get_capacity()); i < cap; ++i) {
            if (cT.is_valid_element(i)) {
                const auto ids = cT.get_multidimensional_index(i);
                const int col = int(ids[0]);
                const int row = int(ids[1]);
                if (row < m_len && col < n_len) {
                    y[size_t(m0 + row) * size_t(N) + size_t(n0 + col)] = cT[i];
                }
            }
        }
    }
}

#endif // defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 400)
