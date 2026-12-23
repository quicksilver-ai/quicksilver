// SPDX-License-Identifier: Apache-2.0
// quickgroup-elem Slice 3: CopySlice and Tile Metal kernels.
// Moved verbatim from src/metal/qs_elem_ops.metal.
#include "qs_kernel.h"

typedef bfloat bfloat16_t;
typedef half float16_t;

// Copy strided input tensor into an output slice along `axis` at `axis_offset` (N-way concat / stack).
struct QsCopySliceParams {
    uint total;
    uint ndim;
    uint axis;
    uint axis_offset;
    int in_shape[8];
    int64_t in_strides[8];
    int64_t out_strides[8];
};

inline void qs_copy_slice_coords(uint tid, constant QsCopySliceParams& p, thread int64_t& io, thread int64_t& oo) {
    uint rem = tid;
    io = 0;
    oo = 0;
    for (int d = int(p.ndim) - 1; d >= 0; --d) {
        const uint dim = uint(p.in_shape[d]);
        const uint idx = rem % dim;
        rem /= dim;
        io += int64_t(idx) * p.in_strides[d];
        const uint o_idx = (uint(d) == p.axis) ? (idx + p.axis_offset) : idx;
        oo += int64_t(o_idx) * p.out_strides[d];
    }
}

kernel void qs_copy_into_slice_u8(const device uchar* src [[buffer(0)]], device uchar* dst [[buffer(1)]], constant QsCopySliceParams& p [[buffer(2)]], uint tid [[thread_position_in_grid]]) {
    if (tid >= p.total) return;
    int64_t io, oo;
    qs_copy_slice_coords(tid, p, io, oo);
    dst[oo] = src[io];
}
kernel void qs_copy_into_slice_u16(const device ushort* src [[buffer(0)]], device ushort* dst [[buffer(1)]], constant QsCopySliceParams& p [[buffer(2)]], uint tid [[thread_position_in_grid]]) {
    if (tid >= p.total) return;
    int64_t io, oo;
    qs_copy_slice_coords(tid, p, io, oo);
    dst[oo] = src[io];
}
// Vectorized 64-bit (4 x ushort) strided slice copy when inner dim is contiguous and 4-aligned:
// `p.in_strides[ndim-1] == 1`, `p.out_strides[ndim-1] == 1`, `(p.in_shape[ndim-1] & 3) == 0`,
// `(p.axis != ndim-1 || (p.axis_offset & 3) == 0)`, and `p.total == total_elems >> 2`.
kernel void qs_copy_into_slice_u16x4(const device ushort* src [[buffer(0)]], device ushort* dst [[buffer(1)]], constant QsCopySliceParams& p [[buffer(2)]], uint tid [[thread_position_in_grid]]) {
    if (tid >= p.total) return;
    const uint last = p.ndim - 1u;
    const uint inner_v4 = uint(p.in_shape[last]) >> 2;
    const uint c4 = tid % inner_v4;
    uint rem = tid / inner_v4;
    const uint c_elem = c4 << 2;
    int64_t io = int64_t(c_elem);
    int64_t oo = int64_t((p.axis == last) ? (c_elem + p.axis_offset) : c_elem);
    for (int d = int(last) - 1; d >= 0; --d) {
        const uint dim = uint(p.in_shape[d]);
        const uint idx = rem % dim;
        rem /= dim;
        io += int64_t(idx) * p.in_strides[d];
        const uint o_idx = (uint(d) == p.axis) ? (idx + p.axis_offset) : idx;
        oo += int64_t(o_idx) * p.out_strides[d];
    }
    const device ushort* sp = src + io;
    device ushort* dp = dst + oo;
    if (((reinterpret_cast<ulong>(sp) & 7ul) == 0ul) &&
        ((reinterpret_cast<ulong>(dp) & 7ul) == 0ul)) {
        *(device uint2*)dp = *(const device uint2*)sp;
    } else {
        dp[0] = sp[0];
        dp[1] = sp[1];
        dp[2] = sp[2];
        dp[3] = sp[3];
    }
}
kernel void qs_copy_into_slice_u32(const device uint* src [[buffer(0)]], device uint* dst [[buffer(1)]], constant QsCopySliceParams& p [[buffer(2)]], uint tid [[thread_position_in_grid]]) {
    if (tid >= p.total) return;
    int64_t io, oo;
    qs_copy_slice_coords(tid, p, io, oo);
    dst[oo] = src[io];
}
kernel void qs_copy_into_slice_u64(const device uint64_t* src [[buffer(0)]], device uint64_t* dst [[buffer(1)]], constant QsCopySliceParams& p [[buffer(2)]], uint tid [[thread_position_in_grid]]) {
    if (tid >= p.total) return;
    int64_t io, oo;
    qs_copy_slice_coords(tid, p, io, oo);
    dst[oo] = src[io];
}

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
