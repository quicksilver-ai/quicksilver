// SPDX-License-Identifier: Apache-2.0
// quickgroup-elem Slice 1: IsFinite, Cast, CopyStrided Metal kernels.
// Unary and binary ops run Stock MLX 0.33.0 units (qs_mlx_unary.metal, qs_mlx_binary_*.metal).
#include "qs_kernel.h"

typedef bfloat bfloat16_t;
typedef half float16_t;

// ---------------------------------------------------------------------------
// Helpers: coordinate decoding
// ---------------------------------------------------------------------------
inline int64_t qs_elem_offset(uint tid, uint ndim, constant const int* shape, constant const int64_t* strides) {
    uint rem = tid;
    int64_t off = 0;
    for (int d = int(ndim) - 1; d >= 0; --d) {
        const uint dim = uint(shape[d]);
        const uint idx = rem % dim;
        rem /= dim;
        off += int64_t(idx) * strides[d];
    }
    return off;
}

// ---------------------------------------------------------------------------
// 1. IsFinite (bf16, f32, f16; all unary ops run Stock MLX qs_mlx_unary.metal)
// ---------------------------------------------------------------------------
struct QsUnaryParams {
    uint total;
    uint ndim;
    uint op;
    uint is_contig;
    float aux_f;
    int aux_i;
    int shape[8];
    int64_t strides[8];
};

kernel void qs_isfinite_bf16(
    const device bfloat16_t* x [[buffer(0)]],
    device uchar* out          [[buffer(1)]],
    constant QsUnaryParams& p  [[buffer(2)]],
    uint tid                   [[thread_position_in_grid]]) {
    if (tid >= p.total) return;
    const int64_t off = (p.is_contig != 0u) ? int64_t(tid) : qs_elem_offset(tid, p.ndim, p.shape, p.strides);
    out[tid] = uchar(metal::isfinite(float(x[off])));
}

kernel void qs_isfinite_f32(
    const device float* x     [[buffer(0)]],
    device uchar* out         [[buffer(1)]],
    constant QsUnaryParams& p [[buffer(2)]],
    uint tid                  [[thread_position_in_grid]]) {
    if (tid >= p.total) return;
    const int64_t off = (p.is_contig != 0u) ? int64_t(tid) : qs_elem_offset(tid, p.ndim, p.shape, p.strides);
    out[tid] = uchar(metal::isfinite(x[off]));
}

kernel void qs_isfinite_f16(
    const device half* x      [[buffer(0)]],
    device uchar* out         [[buffer(1)]],
    constant QsUnaryParams& p [[buffer(2)]],
    uint tid                  [[thread_position_in_grid]]) {
    if (tid >= p.total) return;
    const int64_t off = (p.is_contig != 0u) ? int64_t(tid) : qs_elem_offset(tid, p.ndim, p.shape, p.strides);
    out[tid] = uchar(metal::isfinite(float(x[off])));
}

// ---------------------------------------------------------------------------
// 4. Universal Strided Type Cast (`qs_cast_any`) covering all 12 QsDTypes
//    DType enum matches `types.zig`:
//    0=bool, 1=u8, 2=u16, 3=u32, 4=u64, 5=i8, 6=i16, 7=i32, 8=i64, 9=f16, 10=f32, 11=bf16
// ---------------------------------------------------------------------------
struct QsCastAnyParams {
    uint total;
    uint ndim;
    uint src_dt;
    uint dst_dt;
    uint is_contig;
    uint _pad;
    int shape[8];
    int64_t strides[8];
};

kernel void qs_cast_any(
    const device uchar* src     [[buffer(0)]],
    device uchar* dst           [[buffer(1)]],
    constant QsCastAnyParams& p [[buffer(2)]],
    uint tid                    [[thread_position_in_grid]]) {
    if (tid >= p.total) return;
    const int64_t off = (p.is_contig != 0u) ? int64_t(tid) : qs_elem_offset(tid, p.ndim, p.shape, p.strides);
    float vf = 0.0f;
    int64_t vi = 0;
    uint64_t vu = 0;
    bool is_signed = false;
    bool is_float = false;

    switch (p.src_dt) {
        case 0u: vu = (src[off] != 0u) ? 1ul : 0ul; vf = float(vu); vi = int64_t(vu); break;
        case 1u: vu = uint64_t(src[off]); vf = float(vu); vi = int64_t(vu); break;
        case 2u: vu = uint64_t((reinterpret_cast<const device ushort*>(src))[off]); vf = float(vu); vi = int64_t(vu); break;
        case 3u: vu = uint64_t((reinterpret_cast<const device uint*>(src))[off]); vf = float(vu); vi = int64_t(vu); break;
        case 4u: vu = (reinterpret_cast<const device uint64_t*>(src))[off]; vf = float(vu); vi = int64_t(vu); break;
        case 5u: vi = int64_t((reinterpret_cast<const device char*>(src))[off]); vf = float(vi); vu = uint64_t(vi); is_signed = true; break;
        case 6u: vi = int64_t((reinterpret_cast<const device short*>(src))[off]); vf = float(vi); vu = uint64_t(vi); is_signed = true; break;
        case 7u: vi = int64_t((reinterpret_cast<const device int*>(src))[off]); vf = float(vi); vu = uint64_t(vi); is_signed = true; break;
        case 8u: vi = (reinterpret_cast<const device int64_t*>(src))[off]; vf = float(vi); vu = uint64_t(vi); is_signed = true; break;
        case 9u: vf = float((reinterpret_cast<const device half*>(src))[off]); vi = int64_t(vf); vu = uint64_t(vi); is_float = true; break;
        case 10u: vf = (reinterpret_cast<const device float*>(src))[off]; vi = int64_t(vf); vu = uint64_t(vi); is_float = true; break;
        case 11u: vf = float((reinterpret_cast<const device bfloat16_t*>(src))[off]); vi = int64_t(vf); vu = uint64_t(vi); is_float = true; break;
        default: break;
    }

    switch (p.dst_dt) {
        case 0u: dst[tid] = uchar(is_float ? (vf != 0.0f) : (is_signed ? (vi != 0) : (vu != 0ul))); break;
        case 1u: dst[tid] = is_float ? uchar(vf) : uchar(vu); break;
        case 2u: (reinterpret_cast<device ushort*>(dst))[tid] = is_float ? ushort(vf) : ushort(vu); break;
        case 3u: (reinterpret_cast<device uint*>(dst))[tid] = is_float ? uint(vf) : uint(vu); break;
        case 4u: (reinterpret_cast<device uint64_t*>(dst))[tid] = is_float ? uint64_t(vf) : vu; break;
        case 5u: (reinterpret_cast<device char*>(dst))[tid] = is_float ? char(vf) : char(vi); break;
        case 6u: (reinterpret_cast<device short*>(dst))[tid] = is_float ? short(vf) : short(vi); break;
        case 7u: (reinterpret_cast<device int*>(dst))[tid] = is_float ? int(vf) : int(vi); break;
        case 8u: (reinterpret_cast<device int64_t*>(dst))[tid] = is_float ? int64_t(vf) : vi; break;
        case 9u: (reinterpret_cast<device half*>(dst))[tid] = half(vf); break;
        case 10u: (reinterpret_cast<device float*>(dst))[tid] = vf; break;
        case 11u: (reinterpret_cast<device bfloat16_t*>(dst))[tid] = bfloat16_t(vf); break;
        default: break;
    }
}

struct QsStrided64Params {
    uint total;
    uint ndim;
    int shape[8];
    int64_t strides[8];
};

kernel void qs_copy_strided_u64(
    const device uint64_t* src       [[buffer(0)]],
    device uint64_t* dst             [[buffer(1)]],
    constant QsStrided64Params& p    [[buffer(2)]],
    uint tid                         [[thread_position_in_grid]]) {
    if (tid >= p.total) return;
    dst[tid] = src[qs_elem_offset(tid, p.ndim, p.shape, p.strides)];
}
