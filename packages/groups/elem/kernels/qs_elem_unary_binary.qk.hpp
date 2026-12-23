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
