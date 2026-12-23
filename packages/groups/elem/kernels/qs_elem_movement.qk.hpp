// SPDX-License-Identifier: Apache-2.0
// quickgroup-elem Slice 2: Fill, Pad, SliceUpdate, DynSliceUpdate Metal kernels.
// Moved verbatim from src/metal/qs_elem_ops.metal.
#include "qs_kernel.h"
#include <metal_stdlib>
#include <metal_math>

using namespace metal;

typedef bfloat bfloat16_t;
typedef half float16_t;

// ---------------------------------------------------------------------------
// 5. Creation & Movement: fill_u8/u16/u64, pad, slice_update,
//    copy_strided_u64, copy_into_slice, tile_general
// ---------------------------------------------------------------------------

struct QsPadParams {
    uint total;
    uint ndim;
    uint mode; // 0=constant, 1=edge
    uint _pad;
    uint64_t pad_bits;
    int out_shape[8];
    int in_shape[8];
    int low_pad[8];
    int64_t in_strides[8];
};

inline bool qs_pad_coord(uint tid, constant QsPadParams& p, thread int64_t& in_off) {
    uint rem = tid;
    in_off = 0;
    for (int d = int(p.ndim) - 1; d >= 0; --d) {
        const uint dim = uint(p.out_shape[d]);
        const int idx = int(rem % dim);
        rem /= dim;
        int src_i = idx - p.low_pad[d];
        if (src_i < 0 || src_i >= p.in_shape[d]) {
            if (p.mode == 1u) {
                src_i = (src_i < 0) ? 0 : (p.in_shape[d] - 1);
            } else {
                return false;
            }
        }
        in_off += int64_t(src_i) * p.in_strides[d];
    }
    return true;
}

kernel void qs_pad_u8(const device uchar* src [[buffer(0)]], device uchar* dst [[buffer(1)]], constant QsPadParams& p [[buffer(2)]], uint tid [[thread_position_in_grid]]) {
    if (tid >= p.total) return;
    int64_t off = 0;
    dst[tid] = qs_pad_coord(tid, p, off) ? src[off] : uchar(p.pad_bits & 0xFFul);
}
kernel void qs_pad_u16(const device ushort* src [[buffer(0)]], device ushort* dst [[buffer(1)]], constant QsPadParams& p [[buffer(2)]], uint tid [[thread_position_in_grid]]) {
    if (tid >= p.total) return;
    int64_t off = 0;
    dst[tid] = qs_pad_coord(tid, p, off) ? src[off] : ushort(p.pad_bits & 0xFFFFul);
}
kernel void qs_pad_u32(const device uint* src [[buffer(0)]], device uint* dst [[buffer(1)]], constant QsPadParams& p [[buffer(2)]], uint tid [[thread_position_in_grid]]) {
    if (tid >= p.total) return;
    int64_t off = 0;
    dst[tid] = qs_pad_coord(tid, p, off) ? src[off] : uint(p.pad_bits & 0xFFFFFFFFul);
}
kernel void qs_pad_u64(const device uint64_t* src [[buffer(0)]], device uint64_t* dst [[buffer(1)]], constant QsPadParams& p [[buffer(2)]], uint tid [[thread_position_in_grid]]) {
    if (tid >= p.total) return;
    int64_t off = 0;
    dst[tid] = qs_pad_coord(tid, p, off) ? src[off] : p.pad_bits;
}

