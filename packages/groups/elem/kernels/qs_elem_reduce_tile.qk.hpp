// SPDX-License-Identifier: Apache-2.0
// quickgroup-elem Slice 3: CopySlice and Tile Metal kernels.
// Moved verbatim from src/metal/qs_elem_ops.metal.
#include "qs_kernel.h"

typedef bfloat bfloat16_t;
typedef half float16_t;

struct QsTileGeneralParams {
    uint total;
    uint ndim;
    int out_shape[8];
    int in_shape[8];
    int64_t in_strides[8];
};

inline int64_t qs_tile_coord(uint tid, constant QsTileGeneralParams& p) {
    uint rem = tid;
    int64_t off = 0;
    for (int d = int(p.ndim) - 1; d >= 0; --d) {
        const uint od = uint(p.out_shape[d]);
        const uint idx = rem % od;
        rem /= od;
        const uint id = uint(p.in_shape[d]);
        off += int64_t(idx % id) * p.in_strides[d];
    }
    return off;
}

kernel void qs_tile_general_u8(const device uchar* src [[buffer(0)]], device uchar* dst [[buffer(1)]], constant QsTileGeneralParams& p [[buffer(2)]], uint tid [[thread_position_in_grid]]) {
    if (tid >= p.total) return;
    dst[tid] = src[qs_tile_coord(tid, p)];
}
kernel void qs_tile_general_u16(const device ushort* src [[buffer(0)]], device ushort* dst [[buffer(1)]], constant QsTileGeneralParams& p [[buffer(2)]], uint tid [[thread_position_in_grid]]) {
    if (tid >= p.total) return;
    dst[tid] = src[qs_tile_coord(tid, p)];
}
kernel void qs_tile_general_u32(const device uint* src [[buffer(0)]], device uint* dst [[buffer(1)]], constant QsTileGeneralParams& p [[buffer(2)]], uint tid [[thread_position_in_grid]]) {
    if (tid >= p.total) return;
    dst[tid] = src[qs_tile_coord(tid, p)];
}
kernel void qs_tile_general_u64(const device uint64_t* src [[buffer(0)]], device uint64_t* dst [[buffer(1)]], constant QsTileGeneralParams& p [[buffer(2)]], uint tid [[thread_position_in_grid]]) {
    if (tid >= p.total) return;
    dst[tid] = src[qs_tile_coord(tid, p)];
}

struct QsTileVec16Params {
    uint out_inner_v4;
    uint outer_rows;
    uint outer_ndim;
    uint in_inner_v4;
    int out_shape[8];
    int in_shape[8];
    int64_t in_strides_v4[8];
};

// 128-bit coalesced tile for row-contiguous 16B-aligned inner axes (`rep[last] >= 1`).
// Bit-exact raw byte copy (0-ULP for all dtypes).
kernel void qs_tile_vec16(
    const device uint4* src [[buffer(0)]],
    device uint4* dst [[buffer(1)]],
    constant QsTileVec16Params& p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]])
{
    const uint col = gid.x;
    const uint row = gid.y;
    if (col >= p.out_inner_v4 || row >= p.outer_rows) return;
    uint rem = row;
    int64_t src_row_v4 = 0;
    for (int d = int(p.outer_ndim) - 1; d >= 0; --d) {
        const uint od = uint(p.out_shape[d]);
        const uint idx = rem % od;
        rem /= od;
        const uint id = uint(p.in_shape[d]);
        src_row_v4 += int64_t(idx % id) * p.in_strides_v4[d];
    }
    const uint src_col = (p.out_inner_v4 == p.in_inner_v4) ? col : (col % p.in_inner_v4);
    dst[uint64_t(row) * uint64_t(p.out_inner_v4) + uint64_t(col)] = src[src_row_v4 + int64_t(src_col)];
}
