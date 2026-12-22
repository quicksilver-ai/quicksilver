// SPDX-License-Identifier: Apache-2.0
// quickgroup-elem Slice 2: Where, Arange, Fill, Pad, SliceUpdate, DynSliceUpdate Metal kernels.
// Moved verbatim from src/metal/qs_elem_ops.metal.
#include "qs_kernel.h"
#include <metal_stdlib>
#include <metal_math>

using namespace metal;

typedef bfloat bfloat16_t;
typedef half float16_t;

// ---------------------------------------------------------------------------
// 3. Broadcasting `where(cond, a, b)`
// ---------------------------------------------------------------------------
struct QsWhereParams {
    uint total;
    uint ndim;
    uint is_contig;
    uint _pad;
    int shape[8];
    int64_t c_strides[8];
    int64_t a_strides[8];
    int64_t b_strides[8];
};

inline void qs_decode_where(
    uint tid,
    constant QsWhereParams& p,
    thread int64_t& oc,
    thread int64_t& oa,
    thread int64_t& ob) {
    if (p.is_contig != 0u) {
        oc = int64_t(tid);
        oa = int64_t(tid);
        ob = int64_t(tid);
        return;
    }
    uint rem = tid;
    oc = 0; oa = 0; ob = 0;
    for (int d = int(p.ndim) - 1; d >= 0; --d) {
        const uint dim = uint(p.shape[d]);
        const uint idx = rem % dim;
        rem /= dim;
        oc += int64_t(idx) * p.c_strides[d];
        oa += int64_t(idx) * p.a_strides[d];
        ob += int64_t(idx) * p.b_strides[d];
    }
}

kernel void qs_where_u8(
    const device uchar* cond  [[buffer(0)]],
    const device uchar* a     [[buffer(1)]],
    const device uchar* b     [[buffer(2)]],
    device uchar* out         [[buffer(3)]],
    constant QsWhereParams& p [[buffer(4)]],
    uint tid                  [[thread_position_in_grid]]) {
    if (tid >= p.total) return;
    int64_t oc, oa, ob;
    qs_decode_where(tid, p, oc, oa, ob);
    out[tid] = (cond[oc] != 0u) ? a[oa] : b[ob];
}

kernel void qs_where_u16(
    const device uchar* cond  [[buffer(0)]],
    const device ushort* a    [[buffer(1)]],
    const device ushort* b    [[buffer(2)]],
    device ushort* out        [[buffer(3)]],
    constant QsWhereParams& p [[buffer(4)]],
    uint tid                  [[thread_position_in_grid]]) {
    if (tid >= p.total) return;
    int64_t oc, oa, ob;
    qs_decode_where(tid, p, oc, oa, ob);
    out[tid] = (cond[oc] != 0u) ? a[oa] : b[ob];
}

kernel void qs_where_u32(
    const device uchar* cond  [[buffer(0)]],
    const device uint* a      [[buffer(1)]],
    const device uint* b      [[buffer(2)]],
    device uint* out          [[buffer(3)]],
    constant QsWhereParams& p [[buffer(4)]],
    uint tid                  [[thread_position_in_grid]]) {
    if (tid >= p.total) return;
    int64_t oc, oa, ob;
    qs_decode_where(tid, p, oc, oa, ob);
    out[tid] = (cond[oc] != 0u) ? a[oa] : b[ob];
}

kernel void qs_where_u64(
    const device uchar* cond    [[buffer(0)]],
    const device uint64_t* a    [[buffer(1)]],
    const device uint64_t* b    [[buffer(2)]],
    device uint64_t* out        [[buffer(3)]],
    constant QsWhereParams& p   [[buffer(4)]],
    uint tid                    [[thread_position_in_grid]]) {
    if (tid >= p.total) return;
    int64_t oc, oa, ob;
    qs_decode_where(tid, p, oc, oa, ob);
    out[tid] = (cond[oc] != 0u) ? a[oa] : b[ob];
}

// ---------------------------------------------------------------------------
// 5. Creation & Movement: arange, fill_u8/u16/u64, pad, slice_update,
//    copy_strided_u64, copy_into_slice, tile_general
// ---------------------------------------------------------------------------
// Stock MLX's arange kernel: start and step arrive in the output dtype and the arithmetic stays in it.
template <typename T>
inline void qs_arange(device T* out, T start, T step, uint count, uint index) {
    if (index < count) out[index] = start + index * step;
}
kernel void qs_arange_f32(device float* out [[buffer(0)]], constant float& start [[buffer(1)]], constant float& step [[buffer(2)]], constant uint& count [[buffer(3)]], uint i [[thread_position_in_grid]]) { qs_arange(out, start, step, count, i); }
kernel void qs_arange_bf16(device bfloat16_t* out [[buffer(0)]], constant bfloat16_t& start [[buffer(1)]], constant bfloat16_t& step [[buffer(2)]], constant uint& count [[buffer(3)]], uint i [[thread_position_in_grid]]) { qs_arange(out, start, step, count, i); }
kernel void qs_arange_f16(device half* out [[buffer(0)]], constant half& start [[buffer(1)]], constant half& step [[buffer(2)]], constant uint& count [[buffer(3)]], uint i [[thread_position_in_grid]]) { qs_arange(out, start, step, count, i); }
kernel void qs_arange_i8(device char* out [[buffer(0)]], constant char& start [[buffer(1)]], constant char& step [[buffer(2)]], constant uint& count [[buffer(3)]], uint i [[thread_position_in_grid]]) { qs_arange(out, start, step, count, i); }
kernel void qs_arange_i16(device short* out [[buffer(0)]], constant short& start [[buffer(1)]], constant short& step [[buffer(2)]], constant uint& count [[buffer(3)]], uint i [[thread_position_in_grid]]) { qs_arange(out, start, step, count, i); }
kernel void qs_arange_i32(device int* out [[buffer(0)]], constant int& start [[buffer(1)]], constant int& step [[buffer(2)]], constant uint& count [[buffer(3)]], uint i [[thread_position_in_grid]]) { qs_arange(out, start, step, count, i); }
kernel void qs_arange_i64(device long* out [[buffer(0)]], constant long& start [[buffer(1)]], constant long& step [[buffer(2)]], constant uint& count [[buffer(3)]], uint i [[thread_position_in_grid]]) { qs_arange(out, start, step, count, i); }
kernel void qs_arange_u8(device uchar* out [[buffer(0)]], constant uchar& start [[buffer(1)]], constant uchar& step [[buffer(2)]], constant uint& count [[buffer(3)]], uint i [[thread_position_in_grid]]) { qs_arange(out, start, step, count, i); }
kernel void qs_arange_u16(device ushort* out [[buffer(0)]], constant ushort& start [[buffer(1)]], constant ushort& step [[buffer(2)]], constant uint& count [[buffer(3)]], uint i [[thread_position_in_grid]]) { qs_arange(out, start, step, count, i); }
kernel void qs_arange_u32(device uint* out [[buffer(0)]], constant uint& start [[buffer(1)]], constant uint& step [[buffer(2)]], constant uint& count [[buffer(3)]], uint i [[thread_position_in_grid]]) { qs_arange(out, start, step, count, i); }
kernel void qs_arange_u64(device ulong* out [[buffer(0)]], constant ulong& start [[buffer(1)]], constant ulong& step [[buffer(2)]], constant uint& count [[buffer(3)]], uint i [[thread_position_in_grid]]) { qs_arange(out, start, step, count, i); }

struct QsFill64Params {
    uint count;
    uint _pad;
    uint64_t val_u64;
};

kernel void qs_fill_u8(device uchar* out [[buffer(0)]], constant QsFill64Params& p [[buffer(1)]], uint tid [[thread_position_in_grid]]) {
    if (tid >= p.count) return;
    out[tid] = uchar(p.val_u64 & 0xFFul);
}
kernel void qs_fill_u16(device ushort* out [[buffer(0)]], constant QsFill64Params& p [[buffer(1)]], uint tid [[thread_position_in_grid]]) {
    if (tid >= p.count) return;
    out[tid] = ushort(p.val_u64 & 0xFFFFul);
}
kernel void qs_fill_u64(device uint64_t* out [[buffer(0)]], constant QsFill64Params& p [[buffer(1)]], uint tid [[thread_position_in_grid]]) {
    if (tid >= p.count) return;
    out[tid] = p.val_u64;
}
kernel void qs_fill_u128x4(device uint4* out [[buffer(0)]], constant QsFill64Params& p [[buffer(1)]], uint tid [[thread_position_in_grid]]) {
    const size_t base = size_t(tid) * 4ul;
    const size_t cnt16 = size_t(p.count);
    if (base >= cnt16) return;
    const uint lo = uint(p.val_u64 & 0xFFFFFFFFul);
    const uint hi = uint(p.val_u64 >> 32);
    const uint4 v = uint4(lo, hi, lo, hi);
    if (base + 4ul <= cnt16) {
        out[base + 0ul] = v;
        out[base + 1ul] = v;
        out[base + 2ul] = v;
        out[base + 3ul] = v;
    } else {
        for (size_t i = base; i < cnt16; ++i) {
            out[i] = v;
        }
    }
}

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

struct QsSliceUpdateParams {
    uint total;
    uint ndim;
    int upd_shape[8];
    int starts[8];
    int steps[8];
    int64_t upd_strides[8];
    int64_t out_strides[8];
};

inline void qs_slice_update_coords(uint tid, constant QsSliceUpdateParams& p, thread int64_t& u_off, thread int64_t& o_off) {
    uint rem = tid;
    u_off = 0;
    o_off = 0;
    for (int d = int(p.ndim) - 1; d >= 0; --d) {
        const uint dim = uint(p.upd_shape[d]);
        const int idx = int(rem % dim);
        rem /= dim;
        u_off += int64_t(idx) * p.upd_strides[d];
        o_off += int64_t(p.starts[d] + idx * p.steps[d]) * p.out_strides[d];
    }
}

kernel void qs_elem_slice_update_u8(const device uchar* upd [[buffer(0)]], device uchar* out [[buffer(1)]], constant QsSliceUpdateParams& p [[buffer(2)]], uint tid [[thread_position_in_grid]]) {
    if (tid >= p.total) return;
    int64_t uo, oo;
    qs_slice_update_coords(tid, p, uo, oo);
    out[oo] = upd[uo];
}
kernel void qs_elem_slice_update_u16(const device ushort* upd [[buffer(0)]], device ushort* out [[buffer(1)]], constant QsSliceUpdateParams& p [[buffer(2)]], uint tid [[thread_position_in_grid]]) {
    if (tid >= p.total) return;
    int64_t uo, oo;
    qs_slice_update_coords(tid, p, uo, oo);
    out[oo] = upd[uo];
}
kernel void qs_elem_slice_update_u32(const device uint* upd [[buffer(0)]], device uint* out [[buffer(1)]], constant QsSliceUpdateParams& p [[buffer(2)]], uint tid [[thread_position_in_grid]]) {
    if (tid >= p.total) return;
    int64_t uo, oo;
    qs_slice_update_coords(tid, p, uo, oo);
    out[oo] = upd[uo];
}
kernel void qs_elem_slice_update_u64(const device uint64_t* upd [[buffer(0)]], device uint64_t* out [[buffer(1)]], constant QsSliceUpdateParams& p [[buffer(2)]], uint tid [[thread_position_in_grid]]) {
    if (tid >= p.total) return;
    int64_t uo, oo;
    qs_slice_update_coords(tid, p, uo, oo);
    out[oo] = upd[uo];
}

// Dynamic slice update reading start indices from GPU buffer `start_buf` (axes_map[d] = index in start_buf, or -1)
struct QsDynSliceUpdateParams {
    uint total;
    uint ndim;
    int upd_shape[8];
    int out_shape[8];
    int axes_map[8];
    int64_t upd_strides[8];
    int64_t out_strides[8];
};

inline void qs_dyn_slice_coords(
    uint tid,
    constant QsDynSliceUpdateParams& p,
    const device int* start_buf,
    thread int64_t& u_off,
    thread int64_t& o_off) {
    uint rem = tid;
    u_off = 0;
    o_off = 0;
    for (int d = int(p.ndim) - 1; d >= 0; --d) {
        const uint dim = uint(p.upd_shape[d]);
        const int idx = int(rem % dim);
        rem /= dim;
        int st = 0;
        if (p.axes_map[d] >= 0) {
            st = start_buf[p.axes_map[d]];
            if (st < 0) st += p.out_shape[d];
            const int max_st = p.out_shape[d] - p.upd_shape[d];
            st = clamp(st, 0, max_st > 0 ? max_st : 0);
        }
        u_off += int64_t(idx) * p.upd_strides[d];
        o_off += int64_t(st + idx) * p.out_strides[d];
    }
}

kernel void qs_dyn_slice_update_u8(const device uchar* upd [[buffer(0)]], const device int* starts [[buffer(1)]], device uchar* out [[buffer(2)]], constant QsDynSliceUpdateParams& p [[buffer(3)]], uint tid [[thread_position_in_grid]]) {
    if (tid >= p.total) return;
    int64_t uo, oo;
    qs_dyn_slice_coords(tid, p, starts, uo, oo);
    out[oo] = upd[uo];
}
kernel void qs_dyn_slice_update_u16(const device ushort* upd [[buffer(0)]], const device int* starts [[buffer(1)]], device ushort* out [[buffer(2)]], constant QsDynSliceUpdateParams& p [[buffer(3)]], uint tid [[thread_position_in_grid]]) {
    if (tid >= p.total) return;
    int64_t uo, oo;
    qs_dyn_slice_coords(tid, p, starts, uo, oo);
    out[oo] = upd[uo];
}
kernel void qs_dyn_slice_update_u32(const device uint* upd [[buffer(0)]], const device int* starts [[buffer(1)]], device uint* out [[buffer(2)]], constant QsDynSliceUpdateParams& p [[buffer(3)]], uint tid [[thread_position_in_grid]]) {
    if (tid >= p.total) return;
    int64_t uo, oo;
    qs_dyn_slice_coords(tid, p, starts, uo, oo);
    out[oo] = upd[uo];
}
kernel void qs_dyn_slice_update_u64(const device uint64_t* upd [[buffer(0)]], const device int* starts [[buffer(1)]], device uint64_t* out [[buffer(2)]], constant QsDynSliceUpdateParams& p [[buffer(3)]], uint tid [[thread_position_in_grid]]) {
    if (tid >= p.total) return;
    int64_t uo, oo;
    qs_dyn_slice_coords(tid, p, starts, uo, oo);
    out[oo] = upd[uo];
}

